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

/// Nanoseconds since the first call (the reads' clock for the achieved-bandwidth stats)
pub fn now_ns() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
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

/// Reads straight into the slots still allowed (cleared at the first failure), the first failure said, the reads done so
pub static ZC_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static ZC_OFF_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static ZC_READS: AtomicU64 = AtomicU64::new(0);

/// NS_ML4_DIRECT_ZC=1: expert slots laid out so each matrix sits at its file offset's place in a 4 KiB page with a page
/// of room around it, and O_DIRECT reads land straight in the pinned slot (no bounce buffer, no copy)
pub fn direct_zc() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_ML4_DIRECT_ZC").is_ok_and(|v| v == "1"))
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

    /// `len` bytes at file offset `off` of shard `shard` into `dst`. `pad`: the caller's memory around dst[..len] up
    /// to the 4 KiB pages of the file range is room this read may overwrite (a slot laid out by `direct_zc`), so an
    /// O_DIRECT read lands in place when dst sits at the file offset's place in a page
    pub fn read(&self, shard: usize, off: u64, dst: *mut u8, len: usize, cached: bool, pad: bool) -> std::io::Result<()> {
        self.bytes.fetch_add(len as u64, Relaxed);
        let (b, d) = &self.files[shard];
        let Some(d) = d.as_ref().filter(|_| self.force.unwrap_or(!cached)) else {
            // SAFETY: the caller owns dst[..len] and no one else touches it until this returns.
            return b.read_exact_at(unsafe { std::slice::from_raw_parts_mut(dst, len) }, off);
        };
        let a0 = off & !4095;
        let end = off + len as u64;
        let a1 = end.div_ceil(4096) * 4096;
        let need = (end - a0) as usize;
        let base = (dst as usize).wrapping_sub((off - a0) as usize);
        if pad && base.is_multiple_of(4096) && ZC_OK.load(Relaxed) {
            // SAFETY: the caller's room: [base, base + a1 - a0) is the slot's padded range for this piece (`pad`).
            let buf = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, (a1 - a0) as usize) };
            let mut got = 0usize;
            while got < need {
                match d.read_at(&mut buf[got..], a0 + got as u64) {
                    Ok(0) => break,
                    Ok(r) => got += r,
                    Err(x) => {
                        // memory O_DIRECT cannot target (EFAULT/EINVAL): the bounce buffer from now on
                        if got == 0 && !ZC_OFF_SAID.swap(true, Relaxed) {
                            eprintln!("[mistrallarge4: reads straight into the slots failed ({x}): the bounce buffer from now on]");
                        }
                        ZC_OK.store(false, Relaxed);
                        break;
                    }
                }
                if got < need && !got.is_multiple_of(4096) {
                    break;
                }
            }
            if got >= need {
                ZC_READS.fetch_add(1, Relaxed);
                return Ok(());
            }
        }
        // SAFETY: the caller owns dst[..len] and no one else touches it until this returns.
        let out = unsafe { std::slice::from_raw_parts_mut(dst, len) };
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
    /// the slot has room around each matrix up to its file pages (`direct_zc`'s layout): reads may land in place
    pub pad: bool,
}

impl Src {
    /// The pieces of a read: (shard, file offset, bytes, offset in the slot). A read of an expert always takes the same
    /// pieces, so what the warm tier cached is found again
    pub fn pieces(&self, parts: usize) -> Vec<(usize, u64, usize, usize)> {
        let mut v = Vec::new();
        // in place (`pad`), the cuts fall on the file's pages so no two pieces write one page
        let al = if self.pad { piece_align().max(4096) } else { piece_align() };
        for &(shard, off, len, at) in &self.mats {
            let n = parts.min(len.div_ceil(1 << 20)).max(1);
            if al > 4096 || self.pad {
                // NS_ML4_PIECE_ALIGN: the cuts at multiples of `al` in the file (the first piece starts at the matrix, the last ends at it)
                let end = off + len as u64;
                let mut from = off;
                for k in 1..=n {
                    let ideal = off + (len as u64 * k as u64).div_ceil(n as u64);
                    let lo = (from + 1).div_ceil(al as u64) * al as u64;
                    let to = if k == n { end } else { (ideal / al as u64 * al as u64).max(lo).min(end) };
                    if to > from {
                        v.push((shard, from, (to - from) as usize, at + (from - off) as usize));
                    }
                    from = to;
                }
                continue;
            }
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
    /// when the read ended (now_ns)
    end: AtomicU64,
    /// a guessed read nobody wants any more: a worker that has not started it skips it
    cancel: std::sync::atomic::AtomicBool,
    err: Mutex<Option<String>>,
}

/// a piece's state, and where it lands in its slot: [at, at + len)
pub struct ReadHandle(Arc<PieceState>, pub usize, pub usize);

impl ReadHandle {
    pub fn is_finished(&self) -> bool {
        self.0.done.load(std::sync::atomic::Ordering::Acquire)
    }
    /// a worker that has not started the piece skips it (its wait then ends with an error)
    pub fn cancel(&self) {
        self.0.cancel.store(true, Relaxed);
    }
    /// waits for the piece; when its read ended (now_ns)
    pub fn wait(self) -> Result<u64> {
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
            None => Ok(self.0.end.load(Relaxed)),
        }
    }
}

pub type Reads = Vec<ReadHandle>;

type Job = Box<dyn FnOnce() + Send>;

/// The pool's two queues: the reads a layer waits for, and guessed ones (read ahead), which a worker takes only when no
/// wanted read waits and fewer than `spec_depth()` guessed pieces are in flight - so a guess uses the drive's idle time and
/// never more than a few requests of its depth
#[derive(Default)]
struct Queues {
    want: std::collections::VecDeque<Job>,
    spec: std::collections::VecDeque<(Arc<PieceState>, Job)>,
    spec_active: usize,
}

/// The piece reads wait here for a worker
struct ReadPool {
    q: Mutex<Queues>,
    cv: std::sync::Condvar,
}

/// Reader threads (a drive takes about 8 requests of a megabyte or two at once; several experts' pieces at a time);
/// NS_ML4_READERS
fn pool_threads() -> usize {
    std::env::var("NS_ML4_READERS").ok().and_then(|v| v.parse().ok()).filter(|v: &usize| *v > 0).unwrap_or(32)
}

/// NS_ML4_AHEAD_QD: guessed (read-ahead) pieces in flight at once, at most (default 4; 0: as many as the pool takes)
fn spec_depth() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| match std::env::var("NS_ML4_AHEAD_QD").ok().and_then(|v| v.parse().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => 4,
    })
}

/// NS_ML4_PIECE_ALIGN=BYTES: a matrix's pieces cut at multiples of this in the file (default 0: equal pieces from the matrix's start)
fn piece_align() -> usize {
    static A: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *A.get_or_init(|| std::env::var("NS_ML4_PIECE_ALIGN").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn read_pool() -> &'static ReadPool {
    static P: std::sync::OnceLock<&'static ReadPool> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let p: &'static ReadPool = Box::leak(Box::new(ReadPool { q: Mutex::new(Queues::default()), cv: std::sync::Condvar::new() }));
        for _ in 0..pool_threads() {
            std::thread::spawn(move || loop {
                let (job, spec) = {
                    let mut q = p.q.lock().unwrap();
                    loop {
                        if let Some(j) = q.want.pop_front() {
                            break (j, false);
                        }
                        if q.spec_active < spec_depth() {
                            if let Some((_, j)) = q.spec.pop_front() {
                                q.spec_active += 1;
                                break (j, true);
                            }
                        }
                        q = p.cv.wait(q).unwrap();
                    }
                };
                job();
                if spec {
                    p.q.lock().unwrap().spec_active -= 1;
                    p.cv.notify_one();
                }
            });
        }
        p
    })
}

/// Guessed pieces a layer now wants: those no worker has taken yet move to the front of the wanted reads
pub fn promote(hs: &Reads) {
    let pool = read_pool();
    let mut q = pool.q.lock().unwrap();
    if q.spec.is_empty() {
        return;
    }
    let mine = |st: &Arc<PieceState>| hs.iter().any(|h| Arc::ptr_eq(&h.0, st));
    let (moved, kept): (std::collections::VecDeque<_>, std::collections::VecDeque<_>) = std::mem::take(&mut q.spec).into_iter().partition(|(st, _)| mine(st));
    q.spec = kept;
    let n = moved.len();
    for (_, j) in moved.into_iter().rev() {
        q.want.push_front(j);
    }
    drop(q);
    if n > 0 {
        pool.cv.notify_all();
    }
}

/// Waits for every piece; when the last one's read ended (now_ns)
pub fn join_all(hs: Reads) -> Result<u64> {
    let mut first = None;
    let mut end = 0u64;
    for h in hs {
        match h.wait() {
            Ok(t) => end = end.max(t),
            Err(x) => first = first.or(Some(x)),
        }
    }
    first.map_or(Ok(end), Err)
}

/// The pieces a matrix is read in at once (NS_ML4_SPLITREAD)
pub fn read_parts() -> usize {
    static PARTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PARTS.get_or_init(|| std::env::var("NS_ML4_SPLITREAD").ok().and_then(|v| v.parse().ok()).filter(|v: &usize| *v > 0).unwrap_or(4))
}

/// An expert's pieces queued for the pool, landing at `dst` (a slot of `src`'s layout); `spec`: a guess (read ahead), in
/// the guessed reads' queue
pub fn spawn_reads(r: &Arc<Reader>, src: Src, dst: *mut u8, spec: bool) -> Reads {
    let parts = read_parts();
    let mut hs = Reads::new();
    let pool = read_pool();
    let mut q = pool.q.lock().unwrap();
    let (cached, pad) = (src.cached, src.pad);
    for (sh, o, l, at) in src.pieces(parts) {
        let r = r.clone();
        // SAFETY: at + l is inside the slot dst points to (the slot sizes are computed from these).
        let p = SendPtr(unsafe { dst.add(at) });
        let st = Arc::new(PieceState::default());
        let st2 = st.clone();
        let job: Job = Box::new(move || {
            let p = p;
            let res = if st2.cancel.load(Relaxed) { Err(std::io::Error::other("cancelled")) } else { r.read(sh, o, p.0, l, cached, pad) };
            if let Err(x) = res {
                *st2.err.lock().unwrap() = Some(x.to_string());
            }
            st2.end.store(now_ns(), Relaxed);
            st2.done.store(true, std::sync::atomic::Ordering::Release);
        });
        if spec {
            q.spec.push_back((st.clone(), job));
        } else {
            q.want.push_back(job);
        }
        hs.push(ReadHandle(st, at, l));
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
