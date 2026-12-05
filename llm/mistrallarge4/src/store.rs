//! The routed experts' reads from the model's files (minimaxm3's reader, the same design): every shard open twice,
//! buffered and O_DIRECT; an expert's three matrices read in pieces by a pool of threads, so a drive gets the depth it
//! wants; the warm tier's experts through the page cache, the rest O_DIRECT (a decode's reads through the cache fill
//! free memory and wake reclaim - docs/tricks.md).

use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use nextsycl_llm::{Error, Result};

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// A buffer aligned for O_DIRECT, one a thread
struct Bounce {
    ptr: *mut u8,
    cap: usize,
}

impl Bounce {
    fn grow(&mut self, n: usize) {
        if n > self.cap {
            self.free();
            let cap = n.next_multiple_of(1 << 20);
            // SAFETY: a non-zero size and a power-of-two alignment; freed in `free` with the same layout.
            self.ptr = unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(cap, 4096).unwrap()) };
            self.cap = cap;
        }
    }
    fn free(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated in `grow` with this capacity and alignment.
            unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.cap, 4096).unwrap()) };
            self.ptr = std::ptr::null_mut();
            self.cap = 0;
        }
    }
}

impl Drop for Bounce {
    fn drop(&mut self) {
        self.free();
    }
}

thread_local! {
    static BOUNCE: std::cell::RefCell<Bounce> = const { std::cell::RefCell::new(Bounce { ptr: std::ptr::null_mut(), cap: 0 }) };
}

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

/// The file's pages out of the page cache (POSIX_FADV_DONTNEED): what earlier runs left must not crowd the warm tier out
pub fn drop_cache(f: &std::fs::File, len: i64) {
    use std::os::fd::AsRawFd;
    // SAFETY: a valid descriptor; advice only.
    unsafe { posix_fadvise(f.as_raw_fd(), 0, len, 4) };
}

/// A destination pointer a reader thread may write through (the owner keeps the memory and waits for the thread)
#[derive(Clone, Copy)]
struct SendPtr(*mut u8);
// SAFETY: plain memory the owner hands to exactly one reader and joins before use.
unsafe impl Send for SendPtr {}

/// The model's shards, open twice each: buffered and (when the file system allows) O_DIRECT
pub struct Reader {
    pub files: Vec<(std::fs::File, Option<std::fs::File>)>,
    pub bytes: AtomicU64,
    /// NS_ML4_DIRECT: Some(true) O_DIRECT always, Some(false) the page cache always, None by the expert
    force: Option<bool>,
}

/// O_DIRECT's value on Linux x86-64 / aarch64 (no libc crate in the workspace for one constant)
const O_DIRECT: i32 = 0o40000;

impl Reader {
    pub fn open(paths: &[std::path::PathBuf]) -> Result<Reader> {
        let direct = std::env::var("NS_ML4_DIRECT").map_or(true, |v| v != "0");
        let mut files = Vec::new();
        for p in paths {
            let b = std::fs::File::open(p).map_err(|x| e(format!("{}: {x}", p.display())))?;
            let d = if direct { std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p).ok() } else { None };
            files.push((b, d));
        }
        let force = match std::env::var("NS_ML4_DIRECT").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        };
        Ok(Reader { files, bytes: AtomicU64::new(0), force })
    }

    /// `len` bytes at file offset `off` of shard `shard` into `dst`
    pub fn read(&self, shard: usize, off: u64, dst: *mut u8, len: usize, cached: bool) -> std::io::Result<()> {
        self.bytes.fetch_add(len as u64, Relaxed);
        // SAFETY: the caller owns dst[..len] and no one else touches it until this returns.
        let out = unsafe { std::slice::from_raw_parts_mut(dst, len) };
        let (b, d) = &self.files[shard];
        let Some(d) = d.as_ref().filter(|_| self.force.unwrap_or(!cached)) else { return b.read_exact_at(out, off) };
        let a0 = off & !4095;
        let end = off + len as u64;
        let a1 = end.div_ceil(4096) * 4096;
        let need = (end - a0) as usize;
        let ok = BOUNCE.with(|bb| {
            let mut bb = bb.borrow_mut();
            bb.grow((a1 - a0) as usize);
            // SAFETY: the buffer holds at least a1 - a0 bytes.
            let buf = unsafe { std::slice::from_raw_parts_mut(bb.ptr, (a1 - a0) as usize) };
            let mut got = 0usize;
            while got < need {
                // a read past the end of the file returns what is there; a short unaligned one ends the direct path
                match d.read_at(&mut buf[got..], a0 + got as u64) {
                    Ok(0) | Err(_) => return false,
                    Ok(r) => got += r,
                }
                if got < need && !got.is_multiple_of(4096) {
                    return false;
                }
            }
            out.copy_from_slice(&buf[(off - a0) as usize..(off - a0) as usize + len]);
            true
        });
        if ok {
            Ok(())
        } else {
            b.read_exact_at(out, off)
        }
    }
}

/// Where an expert's three matrices are in the files, and where each goes in a slot: (shard, file offset, bytes, offset in the slot)
#[derive(Clone)]
pub struct Src {
    pub mats: [(usize, u64, usize, usize); 3],
    /// through the page cache (the warm tier's)
    pub cached: bool,
}

impl Src {
    /// The pieces of a read: (shard, file offset, bytes, offset in the slot). A read of an expert always takes the same
    /// pieces, so what the warm tier cached is found again
    pub fn pieces(&self, parts: usize) -> Vec<(usize, u64, usize, usize)> {
        let mut v = Vec::new();
        for &(shard, off, len, at) in &self.mats {
            let n = parts.min(len.div_ceil(1 << 20)).max(1);
            let piece = len.div_ceil(n).next_multiple_of(4096);
            let mut done = 0usize;
            while done < len {
                let l = piece.min(len - done);
                v.push((shard, off + done as u64, l, at + done));
                done += l;
            }
        }
        v
    }
}

/// One piece of a read, done or not: the pool's worker sets it
#[derive(Default)]
struct PieceState {
    done: std::sync::atomic::AtomicBool,
    err: Mutex<Option<String>>,
}

/// a piece's state
pub struct ReadHandle(Arc<PieceState>);

impl ReadHandle {
    pub fn is_finished(&self) -> bool {
        self.0.done.load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn wait(self) -> Result<()> {
        let mut n = 0u32;
        while !self.is_finished() {
            n += 1;
            if n < 2000 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        match self.0.err.lock().unwrap().take() {
            Some(x) => Err(e(format!("expert read: {x}"))),
            None => Ok(()),
        }
    }
}

pub type Reads = Vec<ReadHandle>;

/// The piece reads wait here for a worker
struct ReadPool {
    q: Mutex<std::collections::VecDeque<Box<dyn FnOnce() + Send>>>,
    cv: std::sync::Condvar,
}

/// Reader threads (a drive takes about 8 requests of a megabyte or two at once; several experts' pieces at a time)
const POOL_THREADS: usize = 32;

fn read_pool() -> &'static ReadPool {
    static P: std::sync::OnceLock<&'static ReadPool> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let p: &'static ReadPool = Box::leak(Box::new(ReadPool { q: Mutex::new(Default::default()), cv: std::sync::Condvar::new() }));
        for _ in 0..POOL_THREADS {
            std::thread::spawn(move || loop {
                let job = {
                    let mut q = p.q.lock().unwrap();
                    loop {
                        if let Some(j) = q.pop_front() {
                            break j;
                        }
                        q = p.cv.wait(q).unwrap();
                    }
                };
                job();
            });
        }
        p
    })
}

pub fn join_all(hs: Reads) -> Result<()> {
    let mut first = None;
    for h in hs {
        if let Err(x) = h.wait() {
            first = first.or(Some(x));
        }
    }
    first.map_or(Ok(()), Err)
}

/// The pieces a matrix is read in at once (NS_ML4_SPLITREAD)
pub fn read_parts() -> usize {
    static PARTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PARTS.get_or_init(|| std::env::var("NS_ML4_SPLITREAD").ok().and_then(|v| v.parse().ok()).filter(|v: &usize| *v > 0).unwrap_or(4))
}

/// An expert's pieces queued for the pool, landing at `dst` (a slot of `src`'s layout)
pub fn spawn_reads(r: &Arc<Reader>, src: Src, dst: *mut u8) -> Reads {
    let parts = read_parts();
    let mut hs = Reads::new();
    let pool = read_pool();
    let mut q = pool.q.lock().unwrap();
    let cached = src.cached;
    for (sh, o, l, at) in src.pieces(parts) {
        let r = r.clone();
        // SAFETY: at + l is inside the slot dst points to (the slot sizes are computed from these).
        let p = SendPtr(unsafe { dst.add(at) });
        let st = Arc::new(PieceState::default());
        let st2 = st.clone();
        q.push_back(Box::new(move || {
            let p = p;
            if let Err(x) = r.read(sh, o, p.0, l, cached) {
                *st2.err.lock().unwrap() = Some(x.to_string());
            }
            st2.done.store(true, std::sync::atomic::Ordering::Release);
        }));
        hs.push(ReadHandle(st));
    }
    drop(q);
    pool.cv.notify_all();
    hs
}

/// MemAvailable, bytes
pub fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok()))
        .map_or(0, |kb| kb * 1024)
}
