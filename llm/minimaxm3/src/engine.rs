//! MiniMax-M3.1-Flash (`minimax-m3`, llama.cpp's src/models/minimax-m3.cpp): 60 pre-norm layers. Attention is GQA
//! (64 query heads, 4 key/value heads of 128), q and k RMS-normed per head, NEOX RoPE on the first 64 values; on
//! every layer but the first three (llama.cpp's reading: docs/ports/minimax-m31.md) MiniMax Sparse Attention picks,
//! per key/value group, the 16 best blocks of 128 positions by an indexer of its own (4 heads of 128, normed and
//! rotated like q and k) and the block holding the query, and attends only those. The feed-forward is a dense
//! swiglu-oai block (layers 0-2) or 4 of 128 experts (sigmoid gate, a bias to choose with, weights renormalized and
//! x2) plus a shared expert, all swiglu-oai (alpha 1.702, limit 7).
//!
//! Float32 activations; decode-width products straight from the stored blocks (mmvq), wider passes dequantize on the
//! GPU into a scratch and multiply by oneMKL. The dense weights stay in their GGUF blocks on the GPUs: the layers are
//! split over the cards (the hidden state hops at the boundary). The routed experts (~110 GiB) do not fit the cards:
//! each card keeps what its VRAM and its share of the pinned host budget hold (placed at load, the hottest first by
//! the expert profile when there is one), the rest are read from the file for the pass - O_DIRECT, many reads in
//! flight, into pinned staging memory the kernels read in place - while the GPU works on the experts it already has.
//!
//! ```text
//!   x = embed(tokens)
//!   per layer:  h = x + attn(attn_norm(x));  x = h + ffn(ffn_norm(h))
//!   logits = output(output_norm(x))
//! ```

use std::collections::HashMap;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{Arena, DevBuf, Gpu, HostBuf};
use nextsycl_gguf::{GType, Gguf};
use nextsycl_llm::{Error, ExpertStats, GpuInfo, Result, Sampler, Tap};

use crate::ffi;
use crate::model::Geometry;
use crate::plan;

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// Tokens a prompt pass takes (NS_MM31_CHUNK)
pub fn prefill_chunk() -> usize {
    std::env::var("NS_MM31_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|v: &usize| *v > 0).unwrap_or(4096)
}

/// NS_MM31_SPARSE_ALL=1: the first three layers take the indexer too (the model's config says every layer is sparse;
/// llama.cpp's graph leaves them dense - the reference this engine is checked against)
fn sparse_all() -> bool {
    std::env::var("NS_MM31_SPARSE_ALL").is_ok_and(|v| v == "1")
}

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok())
}

const GIB: usize = 1 << 30;

/// A matrix [rows (outputs), cols (inputs)] in its stored blocks (or float32), on the GPU
pub struct Mat {
    pub buf: DevBuf,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
}

/// pinned host memory is taken in slabs of this many bytes, device memory for experts in slabs of this many
const SLAB: usize = 1 << 30;

/// Experts a wave of file reads holds (two waves are in the staging ring: one read while the other computes)
const WAVE: usize = 8;
/// VRAM slots a copied expert lands in (the copy lane runs up to LA experts ahead of the products)
const NX: usize = 4;
const LA: usize = 2;

/// NS_MM31_TRACE=FILE: one line a layer of a one-token pass ("layer e e e e"), for the cache studies
fn trace_route(l: usize, per: &[Vec<(i32, f32, i32)>]) {
    use std::io::Write;
    static F: std::sync::OnceLock<Option<Mutex<std::fs::File>>> = std::sync::OnceLock::new();
    let f = F.get_or_init(|| std::env::var("NS_MM31_TRACE").ok().and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new));
    if let Some(f) = f {
        let ex: Vec<String> = per.iter().enumerate().filter(|(_, v)| !v.is_empty()).map(|(i, _)| i.to_string()).collect();
        let _ = writeln!(f.lock().unwrap(), "{l} {}", ex.join(" "));
    }
}

/// NS_MM31_FUSED=0: the decode experts run as the shared kernels' three products each, not the silo's fused pair
fn no_fused() -> bool {
    std::env::var("NS_MM31_FUSED").is_ok_and(|v| v == "0")
}

/// NS_MM31_HALF_PROJ=0: a prompt pass's q, k, v, o and shared-expert products in float, not half
fn half_proj() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_HALF_PROJ").map_or(true, |v| v != "0"))
}

/// NS_MM31_IDX_HALF=0: the indexer's q and k projections in float32 as stored; by default half (half the bytes a token reads and half their VRAM: a token -1.8%, pp +1.5-4%)
fn idx_half() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_IDX_HALF").map_or(true, |v| v != "0"))
}

/// NS_MM31_BELL=0: the router's result comes back by a blocking read, not the doorbell with the shared expert running behind it
fn bell() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_BELL").map_or(true, |v| v != "0"))
}

/// NS_MM31_KCOPY=0: the experts' tables through the runtime's memcpy, not a kernel from a pinned ring
fn kcopy_on() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_KCOPY").map_or(true, |v| v != "0"))
}

/// NS_MM31_DECODE_CACHE=1: decode's reads of experts outside the warm tier through the page cache too (they fill the free memory and wake reclaim)
fn decode_cached() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_DECODE_CACHE").is_ok_and(|v| v == "1"))
}

/// NS_MM31_SILO_HALF=0: a prompt pass's experts dequantize to half on the shared kernel, not the silo's
fn no_silo_half() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_SILO_HALF").is_ok_and(|v| v == "0"))
}

/// NS_MM31_SPLIT_ATTEND=0: the decode passes run the attention kernel of the prompt passes or the shared one
fn no_split() -> bool {
    std::env::var("NS_MM31_SPLIT_ATTEND").is_ok_and(|v| v == "0")
}

/// Which copy lane (0, 1, or 2 = alternating) the expert copies use (NS_MM31_LANE)
fn copy_lane() -> i32 {
    std::env::var("NS_MM31_LANE").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(0, 2)
}

/// The scratch of decode passes (rows < 8)
const DECODE_ARENA: usize = 192 << 20;

/// Pinned host memory for experts by default, at most
const PIN_DEFAULT_GIB: usize = 40;

/// Reads in flight while a card's experts are placed at load
const LOAD_THREADS: usize = 12;

/// Slots for experts read ahead of the layer that will use them
const PF_SLOTS: usize = 12;

/// Layers ahead whose routing is guessed (NS_MM31_AHEAD_LAYERS; each from this layer's stream, on the CPU)
fn ahead_layers() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_AHEAD_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).min(16))
}

/// NS_MM31_PRECOPY=0: a guessed expert in pinned memory waits for its layer instead of being copied into an empty VRAM place ahead
fn precopy() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_PRECOPY").map_or(true, |v| v != "0"))
}

/// NS_MM31_CPU_EXPERTS=N: a one-token pass's experts in pinned memory multiplied on N host threads (AVX-512, cpu.rs) while the card runs the
/// rest, instead of copied to the card first; 0 (the default): none
fn cpu_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_CPU_EXPERTS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// NS_MM31_AHEAD_READS=0: a guessed expert in the file waits for its layer; only those in pinned memory are copied ahead
fn ahead_reads() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_AHEAD_READS").map_or(true, |v| v != "0"))
}

/// What the guessing thread needs of a layer
struct GuessLayer {
    router: Vec<f32>,
    norm: Vec<f32>,
    bias: Vec<f32>,
}

/// A thread that takes a layer's stream (the newest; older ones waiting are dropped) and works out the guessed experts of the layers after it. The main
/// thread acts on the answers: the routers' 3 MB each would otherwise stall it 100 us a layer.
struct Guesser {
    state: Arc<(Mutex<GuessState>, std::sync::Condvar)>,
}

#[derive(Default)]
struct GuessState {
    job: Option<(usize, Vec<f32>)>,
    /// (layer, its guessed experts)
    out: Vec<(usize, Vec<usize>)>,
    stop: bool,
}

impl Guesser {
    fn start(layers: Vec<Option<GuessLayer>>, eps: f32) -> Guesser {
        let state: Arc<(Mutex<GuessState>, std::sync::Condvar)> = Arc::default();
        let st = state.clone();
        std::thread::spawn(move || loop {
            let (l, stream) = {
                let mut g = st.0.lock().unwrap();
                loop {
                    if g.stop {
                        return;
                    }
                    if let Some(j) = g.job.take() {
                        break j;
                    }
                    g = st.1.wait(g).unwrap();
                }
            };
            let c = stream.len();
            let inv = 1.0 / (stream.iter().map(|v| v * v).sum::<f32>() / c as f32 + eps).sqrt();
            let mut xn = vec![0f32; c];
            for (m, gl) in layers.iter().enumerate().take(l + 1 + ahead_layers()).skip(l + 1) {
                let Some(gl) = gl else { continue };
                for i in 0..c {
                    xn[i] = stream[i] * inv * gl.norm[i];
                }
                let mut lg = vec![0f32; gl.bias.len()];
                host_matvec(&gl.router, &xn, &mut lg);
                let mut order: Vec<(f32, usize)> = lg.iter().enumerate().map(|(i, v)| (1.0 / (1.0 + (-v).exp()) + gl.bias[i], i)).collect();
                let k = ahead().min(order.len());
                if k < order.len() {
                    order.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                }
                st.0.lock().unwrap().out.push((m, order[..k].iter().map(|o| o.1).collect()));
            }
        });
        Guesser { state }
    }
    fn post(&self, l: usize, stream: Vec<f32>) {
        self.state.0.lock().unwrap().job = Some((l, stream));
        self.state.1.notify_one();
    }
    fn take(&self) -> Vec<(usize, Vec<usize>)> {
        std::mem::take(&mut self.state.0.lock().unwrap().out)
    }
}

impl Drop for Guesser {
    fn drop(&mut self) {
        self.state.0.lock().unwrap().stop = true;
        self.state.1.notify_one();
    }
}

/// y[r] = row r of m (`rows` rows of `x.len()`) . x: an FMA loop when the CPU has one
fn host_matvec(m: &[f32], x: &[f32], y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: the features were just detected.
        unsafe { host_matvec_fma(m, x, y) };
        return;
    }
    for (r, o) in y.iter_mut().enumerate() {
        *o = m[r * x.len()..(r + 1) * x.len()].iter().zip(x).map(|(a, b)| a * b).sum();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn host_matvec_fma(m: &[f32], x: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let c = x.len();
    for (r, o) in y.iter_mut().enumerate() {
        let row = &m[r * c..(r + 1) * c];
        let (mut a, mut b) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0;
        while i + 16 <= c {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(row.as_ptr().add(i)), _mm256_loadu_ps(x.as_ptr().add(i)), a);
            b = _mm256_fmadd_ps(_mm256_loadu_ps(row.as_ptr().add(i + 8)), _mm256_loadu_ps(x.as_ptr().add(i + 8)), b);
            i += 16;
        }
        let mut t = [0f32; 8];
        _mm256_storeu_ps(t.as_mut_ptr(), _mm256_add_ps(a, b));
        let mut sum: f32 = t.iter().sum();
        while i < c {
            sum += row[i] * x[i];
            i += 1;
        }
        *o = sum;
    }
}

/// Experts of the next layer guessed and read ahead (NS_MM31_AHEAD; 0 = none)
fn ahead() -> usize {
    std::env::var("NS_MM31_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(PF_SLOTS)
}

// ---- the file's reads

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

/// The file's pages out of the page cache (POSIX_FADV_DONTNEED): writing the stream file must not leave 34 GiB there in place of the warm tier
fn drop_cache(f: &std::fs::File, len: i64) {
    use std::os::fd::AsRawFd;
    // SAFETY: a valid descriptor; advice only.
    unsafe { posix_fadvise(f.as_raw_fd(), 0, len, 4) };
}

/// A destination pointer a reader thread may write through (the owner keeps the memory and waits for the thread)
#[derive(Clone, Copy)]
struct SendPtr(*mut u8);
// SAFETY: plain memory the owner hands to exactly one reader and joins before use.
unsafe impl Send for SendPtr {}

/// The model's shards, open twice each: buffered and (when the file system allows) O_DIRECT. Experts are read with
/// O_DIRECT so that 100 GB of them do not churn the page cache and the reads go to the drive at the depth asked for.
struct Reader {
    files: Vec<(std::fs::File, Option<std::fs::File>)>,
    bytes: AtomicU64,
    /// NS_MM31_DIRECT: Some(true) O_DIRECT always, Some(false) the page cache always, None by the expert (the warm tier and decode through the cache, the rest direct)
    force: Option<bool>,
}

/// O_DIRECT's value on Linux x86-64 / aarch64 (no libc crate in the workspace for one constant)
const O_DIRECT: i32 = 0o40000;

impl Reader {
    fn open(paths: &[std::path::PathBuf]) -> Result<Reader> {
        let direct = std::env::var("NS_MM31_DIRECT").map_or(true, |v| v != "0");
        let mut files = Vec::new();
        for p in paths {
            let b = std::fs::File::open(p).map_err(|x| e(format!("{}: {x}", p.display())))?;
            let d = if direct { std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p).ok() } else { None };
            files.push((b, d));
        }
        let force = match std::env::var("NS_MM31_DIRECT").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        };
        Ok(Reader { files, bytes: AtomicU64::new(0), force })
    }

    /// `len` bytes at file offset `off` of shard `shard` into `dst`
    fn read(&self, shard: usize, off: u64, dst: *mut u8, len: usize, cached: bool) -> std::io::Result<()> {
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
struct Src {
    mats: [(usize, u64, usize, usize); 3],
    /// the same expert's other copies, on other drives: (shard, offset of the expert's region there); the pieces of a read go round the drives
    alts: Vec<(usize, u64)>,
    /// through the page cache (the warm tier's, and decode's)
    cached: bool,
}

impl Src {
    /// The pieces of a read: (shard, file offset, bytes, offset in the slot). A read of an expert always takes the same pieces, so what the warm tier cached is found again
    fn pieces(&self, parts: usize) -> Vec<(usize, u64, usize, usize)> {
        let mut v = Vec::new();
        for &(shard, off, len, at) in &self.mats {
            let n = parts.min(len.div_ceil(1 << 20)).max(1);
            let piece = len.div_ceil(n).next_multiple_of(4096);
            let (mut done, mut i) = (0usize, 0usize);
            while done < len {
                let l = piece.min(len - done);
                let (sh, o) = match i % (1 + self.alts.len()) {
                    0 => (shard, off + done as u64),
                    k => (self.alts[k - 1].0, self.alts[k - 1].1 + (at + done) as u64),
                };
                v.push((sh, o, l, at + done));
                done += l;
                i += 1;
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

/// a piece's state, the expert's index in its wave, and the piece's (offset in the slot, bytes)
struct ReadHandle(Arc<PieceState>, usize, usize, usize);

impl ReadHandle {
    fn is_finished(&self) -> bool {
        self.0.done.load(std::sync::atomic::Ordering::Acquire)
    }
    fn wait(self) -> Result<()> {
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

type Reads = Vec<ReadHandle>;

/// The piece reads wait here for a worker (spawning a thread for each of an expert's 24 pieces took a millisecond of the 4)
struct ReadPool {
    q: Mutex<std::collections::VecDeque<Box<dyn FnOnce() + Send>>>,
    cv: std::sync::Condvar,
}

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

/// Reader threads (a drive takes about 8 requests of a megabyte or two at once; two experts of 24 pieces at a time)
const POOL_THREADS: usize = 32;

/// Experts being read ahead: (layer, expert) -> (slot, its reads); the free slots
#[derive(Default)]
struct PfState {
    free: Vec<usize>,
    map: HashMap<(usize, usize), (usize, Reads)>,
}

fn join_all(hs: Reads) -> Result<()> {
    let mut first = None;
    for h in hs {
        if let Err(x) = h.wait() {
            first = first.or(Some(x));
        }
    }
    first.map_or(Ok(()), Err)
}

fn spawn_reads(r: &Arc<Reader>, src: Src, dst: *mut u8, tag: usize) -> Reads {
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
        hs.push(ReadHandle(st, tag, at, l));
    }
    drop(q);
    pool.cv.notify_all();
    hs
}

/// The pieces a matrix is read in at once (NS_MM31_SPLITREAD)
fn read_parts() -> usize {
    static PARTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PARTS.get_or_init(|| std::env::var("NS_MM31_SPLITREAD").ok().and_then(|v| v.parse().ok()).filter(|v: &usize| *v > 0).unwrap_or(8))
}

// ---- the model's parts

/// An expert's [gate | up | down] bytes where a kernel reads them: VRAM, or pinned host memory (read in place over PCIe)
struct Resident {
    buf: DevBuf,
    vram: bool,
}

/// One place for an expert's bytes on a card (VRAM or pinned host memory), and whose they are now
struct CSlot {
    buf: DevBuf,
    vram: bool,
    occ: Option<usize>,
    stamp: u64,
    /// the ticket of the copy last queued onto or out of this place (-1: none): a reader or a writer of it goes after that
    ready: i64,
}

/// A layer's places and where each expert is: the cache the decode passes keep by recency (the most recently used experts in
/// VRAM, the next in pinned memory, the rest in the file)
struct LayerCache {
    slots: Vec<CSlot>,
    of: Vec<Option<usize>>,
    clock: u64,
}

/// VRAM places a layer keeps empty (NS_MM31_FREE, default 2): a pinned or read expert lands in one directly, one copy, and the least
/// recently used experts are demoted to the pinned tier on the other copy lane after the layer, beside the next layer's compute.
fn free_places() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_FREE").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 8))
}

/// NS_MM31_DYNAMIC=0: the experts stay where the load put them
fn dynamic() -> bool {
    std::env::var("NS_MM31_DYNAMIC").is_ok_and(|v| v != "0")
        || std::env::var("NS_MM31_DYNAMIC").is_err()
}

/// One layer's routed experts in the file: [experts][rows][cols] in `ty`
struct Experts {
    ty: GType,
    rows: usize,
    cols: usize,
    /// bytes an expert takes
    stride: usize,
    shard: usize,
    offset: u64,
}

impl Experts {
    /// the room a matrix takes in a slot (256-byte aligned)
    fn slot_bytes(&self) -> usize {
        self.stride.next_multiple_of(256)
    }
}

struct Dense {
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct Moe {
    router: Mat,
    bias: Vec<f32>,
    gate: Experts,
    up: Experts,
    down: Experts,
    shared: Dense,
    /// where an expert's bytes are in the stream file (the second drive's copy of the experts that are not on the cards), or MAX
    stream: Vec<u64>,
    /// experts kept in the page cache (the warm tier)
    warm: Vec<bool>,
    /// the shards of the stream files (one a drive of NS_MM31_STREAM_DIR)
    stream_shards: Vec<usize>,
}

impl Card {
    fn ar(&self) -> &Arena {
        // SAFETY: the pointer is arena_small's or the boxed arena_big's; it changes only between passes (use_arena, under the work lock), and no scratch of a pass outlives it.
        unsafe { &*self.cur_arena.load(Relaxed) }
    }
}

impl Moe {
    /// an expert's slot: [gate | up | down], each 256-aligned: (offset of up, offset of down, total bytes)
    fn layout(&self) -> (usize, usize, usize) {
        let off_up = self.gate.slot_bytes();
        let off_down = off_up + self.up.slot_bytes();
        (off_up, off_down, off_down + self.down.slot_bytes())
    }
    fn src(&self, ex: usize) -> Src {
        let (u, d, _) = self.layout();
        let alts: Vec<(usize, u64)> = match self.stream.get(ex).filter(|b| **b != u64::MAX) {
            Some(&base) => self.stream_shards.iter().map(|&sh| (sh, base)).collect(),
            None => Vec::new(),
        };
        let m = |w: &Experts, at: usize| (w.shard, w.offset + (ex * w.stride) as u64, w.stride, at);
        Src { mats: [m(&self.gate, 0), m(&self.up, u), m(&self.down, d)], alts, cached: self.warm[ex] }
    }
}

enum Ffn {
    Dense(Dense),
    Moe(Box<Moe>),
}

struct Indexer {
    q: Mat,
    k: Mat,
    qn: DevBuf,
    kn: DevBuf,
}

struct Layer {
    attn_norm: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    qn: DevBuf,
    kn: DevBuf,
    idx: Option<Indexer>,
    ffn_norm: DevBuf,
    ffn: Ffn,
}

/// One GPU: its layers, scratch, the experts it keeps and the ring its file reads land in
struct Card {
    gpu: Arc<Gpu>,
    /// the scratch one-token passes take (small)
    arena_small: Box<Arena>,
    /// the scratch of prompt passes, while they run; decode gets its VRAM as expert places (`extra`)
    arena_big: Mutex<Option<Box<Arena>>>,
    /// which of them `ar` gives: changed only under the engine's work lock, between passes
    cur_arena: std::sync::atomic::AtomicPtr<Arena>,
    arena_bytes: usize,
    /// while decoding: the slab of the extra expert places, and how many places a layer had without it
    extra: Mutex<Option<(DevBuf, Vec<usize>)>>,
    layers: std::ops::Range<usize>,
    /// [layer - first][expert]
    res: Vec<Vec<Option<Resident>>>,
    /// the decode-time cache over the same places, a layer each (`res` is the load's table, used while placing)
    cache: Vec<Mutex<LayerCache>>,
    /// staging ring for streamed experts: 2 waves of WAVE slots of `slot` bytes (pinned, read in place by the kernels)
    stage: HostBuf,
    slot: usize,
    /// VRAM scratch of two slots: a pinned expert is copied here (a queued copy, ~20 GB/s) and read from VRAM; products reading
    /// pinned memory in place ran at ~3 GB/s (5.8 ms an expert against 0.30 ms from VRAM)
    xfer: DevBuf,
    pfs: Mutex<PfState>,
    /// tickets of the last layer's copies that read the xfer slots (the next layer's first copies into them wait for these)
    xdeps: Mutex<Vec<i64>>,
    /// the doorbell's word and the router's result (pinned), and the last value rung
    bell: HostBuf,
    /// NS_MM31_CPU_EXPERTS: pinned, the layer's activations, then a ring of 32 output rows
    cpu_io: Option<HostBuf>,
    cpu_at: AtomicUsize,
    ring_at: AtomicUsize,
    bell_seq: std::sync::atomic::AtomicU32,
    /// two hidden states: one token's layers take turns writing one and reading the other (no allocation a layer)
    flip: [DevBuf; 2],
    /// slabs the resident experts live in (kept for their views)
    _vram: Vec<DevBuf>,
    _host: Vec<HostBuf>,
    /// bytes of experts resident in VRAM and in pinned memory
    kept: (usize, usize),
}

/// A conversation: per layer the key / value cache ([position][4][128] fp16) and, on the sparse layers, the indexer's
/// keys ([position][128] fp16)
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    k: Vec<DevBuf>,
    v: Vec<DevBuf>,
    ik: Vec<Option<DevBuf>>,
    /// the drafter's caches, a (k, v) a layer, on the last card: `ds_cap` positions from `ds_st.base` on (a window of the
    /// sequence: its attention reads the last `window` positions only)
    ds: Vec<(DevBuf, DevBuf)>,
    ds_cap: usize,
    ds_st: Mutex<DsState>,
    last_rows: usize,
}

/// A session's drafter state: the position its caches' first slot holds, and the features of the passes not fed to its caches yet
/// (NS_MM31_DRAFT_LAZY: a decode pass leaves them here, the next drafter pass feeds them all at once)
#[derive(Default)]
struct DsState {
    base: usize,
    pend: Option<DevBuf>,
    pend_p0: usize,
    pend_n: usize,
}

/// Rows of features a session keeps waiting at most (then they are fed: two sessions decoding, which take no drafts, feed once in this many passes)
const DS_PEND_ROWS: usize = 64;

/// NS_MM31_DRAFT_LAZY=0: every pass feeds the drafter's caches (default: decode passes leave their features until the next drafter pass)
fn draft_lazy() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_DRAFT_LAZY").map_or(true, |v| v != "0"))
}

/// NS_MM31_DRAFT_RING=0: the drafter's caches hold the whole context (default: a window of 2 x its attention window + a block, moved down as the
/// sequence grows)
fn draft_ring() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_DRAFT_RING").map_or(true, |v| v != "0"))
}

/// The drafter's share of the last card's prompt arena: a pass's features (5 targets x the width) and one first-card capture's upload, `chunk` rows
fn draft_arena(chunk: usize, width: usize) -> usize {
    chunk * width * 4 * 6
}

/// NS_MM31_DRAFT_SCRATCH_MIB: the drafter's reserve beside its caches and the arena (default 128)
fn draft_scratch_mib() -> usize {
    std::env::var("NS_MM31_DRAFT_SCRATCH_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(128)
}

/// The features waiting in a session run on to p0: a rollback cut them short; a session moved elsewhere (a restore, another prompt) drops them
fn ds_trim(st: &mut DsState, p0: usize) {
    if st.pend_n > 0 {
        st.pend_n = if p0 >= st.pend_p0 && p0 <= st.pend_p0 + st.pend_n { p0 - st.pend_p0 } else { 0 };
    }
}

/// The positions a session's drafter caches hold: its context, or with the ring 2 x window + block (a feed writes at most a window of rows; the
/// window before it stays)
fn draft_cap(max_ctx: usize, window: usize, block: usize) -> usize {
    if draft_ring() { (2 * window + block).min(max_ctx + block) } else { max_ctx + block }
}

pub struct Checkpoint {
    pub pos: usize,
    pub bytes: usize,
    /// per layer: k, v, ik (empty where none), the first `pos` positions
    parts: Vec<Vec<u8>>,
}

impl Checkpoint {
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(b"MM31CK1\0")?;
        w.write_all(&(self.pos as u64).to_le_bytes())?;
        w.write_all(&(self.parts.len() as u64).to_le_bytes())?;
        for p in &self.parts {
            w.write_all(&(p.len() as u64).to_le_bytes())?;
            w.write_all(p)?;
        }
        Ok(())
    }
    pub fn read_from(r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"MM31CK1\0" {
            return Err(bad("not a minimaxm3 checkpoint"));
        }
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let pos = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8)?;
        let n = u64::from_le_bytes(b8) as usize;
        if n > 1024 {
            return Err(bad("too many parts"));
        }
        let mut parts = Vec::with_capacity(n);
        let mut bytes = 0;
        for _ in 0..n {
            r.read_exact(&mut b8)?;
            let len = u64::from_le_bytes(b8) as usize;
            let mut p = vec![0u8; len];
            r.read_exact(&mut p)?;
            bytes += len;
            parts.push(p);
        }
        Ok(Checkpoint { pos, bytes, parts })
    }
}

/// Generation from a prompt: either the logits to draw the first token from, or a token committed but not fed
pub struct Decoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    pub drafted: u64,
    pub accepted: u64,
    /// the drafter's backoff: steps left without a drafter pass, and the passes in a row that drafted nothing
    idle: u32,
    empty: u32,
    /// copy drafts (NS_MM31_ECHO): the conversation indexed (its prompt and committed tokens, the pending one last; None:
    /// off, or no context given), the planner's measurements
    echo: Option<crate::echo::Echo>,
    plan: crate::copy::Plan,
}

impl Decoder {
    pub fn new(logits: Vec<f32>) -> Decoder {
        Decoder { logits: Some(logits), next: None, drafted: 0, accepted: 0, idle: 0, empty: 0, echo: None, plan: crate::copy::Plan::default() }
    }
    pub fn after(next: u32) -> Decoder {
        Decoder { logits: None, next: Some(next), ..Decoder::new(Vec::new()) }
    }
    pub fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    /// The conversation so far (its prompt and committed tokens: a pending token is the last), for copy drafts (NS_MM31_ECHO)
    pub fn set_context(&mut self, tokens: &[u32]) {
        if echo_on() {
            self.echo = Some(crate::echo::Echo::new(tokens));
        }
    }
}

/// Whether decoders index their conversation for copy drafts (NS_MM31_ECHO, default 1; 0 off)
fn echo_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_MM31_ECHO").map_or(true, |v| v != "0"))
}

/// the most rows a copy chain's verify pass has (NS_MM31_ECHO_ROWS, default and most 7): passes of 2-7 rows give each row a
/// one-token pass's logits (spec-check: 0 differ), an 8-row pass does not (up to 4.9e-2 of the logits' range)
const ECHO_MAX: usize = 7;

/// Counters of the expert store since load
#[derive(Default)]
struct Counts {
    vram: AtomicU64,
    pinned: AtomicU64,
    file: AtomicU64,
    /// experts read ahead, and those of them the next layer used
    ahead: AtomicU64,
    ahead_used: AtomicU64,
    /// experts the next layer needed that were not on the card (the guess's target)
    ahead_wanted: AtomicU64,
    /// experts moved into VRAM by recency (each demoting the least recent one to pinned memory)
    promoted: AtomicU64,
    /// experts multiplied on the host (NS_MM31_CPU_EXPERTS), and the host's time in them
    cpu_n: AtomicU64,
    cpu_ns: AtomicU64,
    /// the host's time from the doorbell to the layer's VRAM experts queued (what the shared expert behind the router hides), and how many
    route_ns: AtomicU64,
    route_n: AtomicU64,
    /// a decode's file reads by the wait for them: under 1 ms, under 2 ms, longer
    read_wait: [AtomicU64; 3],
    /// the drafter's passes and the nanoseconds of the host in them
    draft_ns: AtomicU64,
    draft_n: AtomicU64,
    /// one-token passes, per card: experts from VRAM, pinned memory and the file
    card_uses: [[AtomicU64; 3]; 2],
    /// nanoseconds the host waited for the router's read-back in one-token passes (the GPU's work up to there)
    rb_ns: AtomicU64,
    /// nanoseconds the host waited for expert reads (all passes) and the layers' final syncs
    join_ns: AtomicU64,
    end_ns: AtomicU64,
}

const NCAT: usize = 8;
const CATS: [&str; NCAT] = ["attn proj", "indexer", "attend", "route", "expert read wait", "expert products", "shared/dense", "other"];

pub struct MiniMax<'g> {
    file: &'g Gguf,
    guesser: Option<Guesser>,
    cards: Vec<Card>,
    /// the card each layer runs on
    owner: Vec<usize>,
    k: &'static ffi::Api,
    pub g: Geometry,
    layers: Vec<Layer>,
    ds: Option<Dspark>,
    /// features of the pass on the last card, and those taken on the first (position -> (target, values)), for the drafter
    route_t0: Mutex<Option<Instant>>,
    /// the features of the pass on the last card, from its arena (the mark to rewind to when inject is done with them)
    ds_f: Mutex<Option<(DevBuf, usize)>>,
    ds_caps: Mutex<HashMap<usize, Captures>>,
    out_norm: DevBuf,
    embd: ConstTensor,
    /// the vision tower (the mmproj file NS_MM31_VISION names), when there is one; it runs on the last card
    pub vision: Option<crate::vision::Vision>,
    head: Mat,
    pub load_seconds: f64,
    pub load_bytes: u64,
    work: Mutex<()>,
    reader: Arc<Reader>,
    counts: Counts,
    /// decode requests per (layer, expert) since load (the expert profile)
    usage: Vec<AtomicU64>,
    /// NS_PROFILE=1: per layer, seconds by category (`CATS`), each timed to the GPU's completion (a sync at every lap);
    /// one table for one-token passes, one for wider ones
    pf: bool,
    /// NS_PROFILE=gpu: device timestamps at six points of every layer of one-token passes (the queues keep them), no syncs
    gpf: bool,
    stamps: Mutex<Vec<(u8, i64, usize)>>,
    gtab: Mutex<[f64; 6]>,
    /// NS_PROFILE=gpu: a one-token attention's steps, stamps (step, ticket, card) and seconds [card][step]: q k v, indexer q k, norms + rope + stores, scores, top-k, attend, o
    astamps: Mutex<Vec<(u8, i64, usize)>>,
    atab: Mutex<[[f64; 8]; 2]>,
    /// NS_PROFILE=gpu: experts' device time by card (seconds, layers) for layers whose experts were all in VRAM, and for the others
    gclean: Mutex<[[(f64, u64); 3]; 2]>,
    /// whether the layer now running had all its experts in VRAM (set by moe, read by the stamps' flush)
    stamp_clean: Mutex<Vec<usize>>,
    /// NS_MM31_TOKLOG=FILE: a line a pass of up to 8 rows: milliseconds, experts from VRAM, pinned memory and the file, rows
    toklog: Option<Mutex<std::fs::File>>,
    lay: Mutex<[Vec<[f64; NCAT]>; 2]>,
    cur_wide: std::sync::atomic::AtomicBool,
    stage_ok: std::sync::atomic::AtomicBool,
    /// profile: one-token expert stages (gate, up, swiglu + quantize, down, scatter), seconds and bytes of weights read
    stage_t: Mutex<[f64; 6]>,
    /// NS_MM31_CPU_EXPERTS: the host's threads for expert products
    cpu_pool: Option<crate::cpu::Pool>,
    /// profile: a wide pass's expert products, seconds in the dequantization to half and in the GEMM
    wide_t: Mutex<(f64, f64)>,
    /// profile: a wide pass's experts by the rows each takes (at most 4, 8, 16, 32, more)
    wide_rows: Mutex<[u64; 5]>,
    /// passes of one token, and the seconds they took (profile)
    pf_tokens: Mutex<(usize, f64)>,
    /// copy drafts (NS_MM31_ECHO): the most rows a copy chain's verify pass has (0 off), the timing aid's fixed rows
    /// (NS_MM31_ECHO_FIX), the steps / drafts / accepted so far, a line a step (NS_MM31_STEPLOG=FILE)
    pub echo_rows: usize,
    echo_fix: Option<usize>,
    echo_count: Mutex<(u64, u64, u64)>,
    steplog: Option<Mutex<std::fs::File>>,
}

/// The DSpark drafter (NS_MM31_DRAFT=its GGUF; llama.cpp's src/models/dflash.cpp, common/speculative.cpp): five dense layers that draft a block at once. The hidden states
/// going into the target layers `targets` of the positions the model passes over go through fc and a norm into each layer's k and v caches. A draft is one pass of
/// [the last token, MASK..] attending to those and to the block (not causal), through the model's embedding and head; the Markov head adds a bias from the token before.
struct Dspark {
    layers: Vec<DLayer>,
    fc: Mat,
    enc_norm: DevBuf,
    norm: DevBuf,
    /// markov_w1: its Q8_0 rows on the host (one row a draft)
    w1: Vec<u8>,
    w1_row: usize,
    w2: Mat,
    targets: Vec<usize>,
    window: usize,
    block: usize,
    mask: u32,
    silu: bool,
    /// the confidence head on the host: weights over [the row's normed output; markov_w1 of the token before], and its bias
    conf: Vec<f32>,
    conf_b: f32,
}

struct DLayer {
    attn_norm: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: DevBuf,
    k_norm: DevBuf,
    ffn_norm: DevBuf,
    gate: Mat,
    up: Mat,
    down: Mat,
}

fn half_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as u32);
    let v = if e == 0 { m as f32 * 2f32.powi(-24) } else if e == 31 { if m == 0 { f32::INFINITY } else { f32::NAN } } else { (1.0 + m as f32 / 1024.0) * 2f32.powi(e - 15) };
    if s == 1 { -v } else { v }
}

/// NS_MM31_DRAFT_PMIN: drafts stop at the first the confidence head rates below this (default 0: none stopped)
fn draft_pmin() -> f32 {
    static N: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_DRAFT_PMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}

/// NS_MM31_PIECE_COPY=0: a file-read expert of a decode pass copied to VRAM when all its pieces are in (default: each piece as it lands)
fn piece_copy() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_PIECE_COPY").map_or(true, |v| v != "0"))
}

/// NS_MM31_DRAFT_BACKOFF=N: the drafter backs off after N passes in a row that drafted nothing (default 2: after 1, code lost the drafts of single quiet steps); 0: a drafter pass every step
fn draft_backoff() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_MM31_DRAFT_BACKOFF").ok().and_then(|v| v.parse().ok()).unwrap_or(2))
}

/// NS_MM31_DRAFTS: tokens drafted a step (default 1; at most the block)
fn draft_tokens(block: usize) -> usize {
    std::env::var("NS_MM31_DRAFTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize).min(block).min(6)
}

/// A pass's features taken on the first card: (target, values)
type Captures = Vec<(usize, Vec<f32>)>;

/// A tensor read from the file a row at a time (the token embedding)
struct ConstTensor {
    name: String,
    ty: GType,
    cols: usize,
}

/// MemAvailable, bytes
fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok()))
        .map_or(0, |kb| kb * 1024)
}

fn gib(n: usize) -> f64 {
    n as f64 / GIB as f64
}

fn mat(f: &Gguf, gpu: &Arc<Gpu>, name: &str, bytes: &mut u64) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name}: missing")))?;
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    let raw = f.read(t).map_err(|x| e(x.0))?;
    // 64 bytes more: the silo's word loads may pass the last block's end
    let buf = DevBuf::new(gpu, raw.len() + 64)?;
    buf.write(0, &raw)?;
    *bytes += raw.len() as u64;
    Ok(Mat { buf, ty: t.ty, rows, cols })
}

/// A float32 matrix of the file kept as half (round to nearest even)
fn mat_half(f: &Gguf, gpu: &Arc<Gpu>, name: &str, bytes: &mut u64) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name}: missing")))?;
    if t.ty != GType::F32 {
        return mat(f, gpu, name, bytes);
    }
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    let raw = f.read(t).map_err(|x| e(x.0))?;
    let half: Vec<u8> = raw.chunks_exact(4).flat_map(|c| f32_to_half(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes()).collect();
    let buf = DevBuf::new(gpu, half.len() + 64)?;
    buf.write(0, &half)?;
    *bytes += half.len() as u64;
    Ok(Mat { buf, ty: GType::F16, rows, cols })
}

/// IQ2_S blocks to floats on the host (ggml's dequantize_row_iq2_s, in the silo kernel's float order): the kernel bench's check
fn dequant_iq2s(raw: &[u8], n: usize) -> Vec<f32> {
    let grid = &nextsycl_gguf::format_tables::IQ2S_GRID;
    let mut out = Vec::with_capacity(n);
    for b in raw.chunks_exact(82).take(n / 256) {
        let d = half_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for g in 0..32 {
            let (ib32, l) = (g >> 2, g & 3);
            let qh = b[66 + ib32] as usize;
            let dl = d * (0.5 + ((b[74 + ib32] >> (4 * (l >> 1))) & 0xf) as f32) * 0.25;
            let e = grid[b[2 + ib32 * 4 + l] as usize | ((qh << (8 - 2 * l)) & 0x300)];
            let signs = b[2 + 32 + ib32 * 4 + l];
            for j in 0..8 {
                let w = dl * ((e >> (8 * j)) & 255) as f32;
                out.push(if (signs >> j) & 1 == 1 { -w } else { w });
            }
        }
    }
    out
}

/// float32 to IEEE half, round to nearest even (overflow to infinity, subnormals kept)
fn f32_to_half(v: f32) -> u16 {
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 255) as i32;
    let m = b & 0x7f_ffff;
    if e == 255 {
        return s | 0x7c00 | if m != 0 { 0x200 } else { 0 };
    }
    let e2 = e - 127 + 15;
    if e2 >= 31 {
        return s | 0x7c00;
    }
    if e2 <= 0 {
        if e2 < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e2) as u32;
        let r = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        let r = if rem > half || (rem == half && r & 1 == 1) { r + 1 } else { r };
        return s | r as u16;
    }
    let r = m >> 13;
    let rem = m & 0x1fff;
    let mut h = ((e2 as u32) << 10) | r;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    s | h as u16
}

fn vecf(f: &Gguf, gpu: &Arc<Gpu>, name: &str, n: usize) -> Result<DevBuf> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name}: missing")))?;
    if t.ty != GType::F32 || t.elements() as usize != n {
        return Err(e(format!("{name}: float32 [{n}] expected")));
    }
    let raw = f.read(t).map_err(|x| e(x.0))?;
    let b = DevBuf::new(gpu, raw.len())?;
    b.write(0, &raw)?;
    Ok(b)
}

fn experts(f: &Gguf, name: String, n_expert: usize) -> Result<Experts> {
    let t = f.tensor(&name).ok_or_else(|| e(format!("{name}: missing")))?;
    // the reader's shape is outermost first: [experts, rows, cols]
    let (ne, rows, cols) = (t.shape[0] as usize, t.shape[1] as usize, t.shape[2] as usize);
    if ne != n_expert {
        return Err(e(format!("{name}: {ne} experts, {n_expert} expected")));
    }
    let stride = t.ty.bytes((rows * cols) as u64).ok_or_else(|| e(format!("{name}: row size")))? as usize;
    Ok(Experts { ty: t.ty, rows, cols, stride, shard: t.shard, offset: t.offset })
}

/// NS_MM31_PROFILE_PROMPTS=1: prompt passes count toward the expert profile too (by default only decode's requests do)
fn profile_prompts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_MM31_PROFILE_PROMPTS").is_ok_and(|v| v == "1"))
}

/// The expert profile (NS_EXPERT_PROFILE: "layer expert weight" lines)
fn read_profile(path: &std::path::Path) -> Option<HashMap<(usize, usize), f64>> {
    Some(parse_profile(&std::fs::read_to_string(path).ok()?))
}

/// The code profile (`profiles/code.txt`): decode's expert requests over a varied set of coding prompts (several
/// languages; completion, edits, explanations, debugging), each prompt's counts normalized, summed. MiniMax-M3.1's
/// routing, so the same for every quant of it
const CODE_PROFILE: &str = include_str!("../profiles/code.txt");

/// NS_MM31_PLACEMENT: which ranking fills VRAM and pinned memory at load and seeds the recency stamps - `learned` (the
/// default: NS_EXPERT_PROFILE, the experts this model's earlier runs asked for) or `code` (the code profile, for a coding
/// card; NS_EXPERT_PROFILE is still written at the end, not read)
fn placement_profile() -> Option<HashMap<(usize, usize), f64>> {
    match std::env::var("NS_MM31_PLACEMENT").as_deref() {
        Ok("code") => Some(parse_profile(CODE_PROFILE)).filter(|m| !m.is_empty()),
        _ => std::env::var("NS_EXPERT_PROFILE").ok().and_then(|p| read_profile(std::path::Path::new(&p))),
    }
}

fn parse_profile(text: &str) -> HashMap<(usize, usize), f64> {
    let mut m = HashMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut it = line.split_whitespace();
        if let (Some(l), Some(x), Some(w)) = (it.next(), it.next(), it.next()) {
            if let (Ok(l), Ok(x), Ok(w)) = (l.parse(), x.parse(), w.parse()) {
                m.insert((l, x), w);
            }
        }
    }
    m
}

/// One card's weights: its layers
struct Part {
    layers: Vec<Layer>,
    bytes: u64,
}

fn load_part(f: &Gguf, g: &Geometry, gpu: &Arc<Gpu>, range: std::ops::Range<usize>, log: &mut dyn FnMut(String)) -> Result<Part> {
    let mut bytes = 0u64;
    let eps_dim = g.n_embd as usize;
    let mut layers = Vec::with_capacity(range.len());
    for l in range.clone() {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let sparse = l as u64 >= g.n_dense || sparse_all();
        let idx = if sparse {
            let kl = g.indexer.key_len as usize;
            Some(Indexer {
                q: if idx_half() { mat_half(f, gpu, &n("indexer.q_proj"), &mut bytes)? } else { mat(f, gpu, &n("indexer.q_proj"), &mut bytes)? },
                k: if idx_half() { mat_half(f, gpu, &n("indexer.k_proj"), &mut bytes)? } else { mat(f, gpu, &n("indexer.k_proj"), &mut bytes)? },
                qn: vecf(f, gpu, &n("indexer.q_norm"), kl)?,
                kn: vecf(f, gpu, &n("indexer.k_norm"), kl)?,
            })
        } else {
            None
        };
        let ffn = if (l as u64) < g.n_dense {
            Ffn::Dense(Dense {
                gate: mat(f, gpu, &n("ffn_gate"), &mut bytes)?,
                up: mat(f, gpu, &n("ffn_up"), &mut bytes)?,
                down: mat(f, gpu, &n("ffn_down"), &mut bytes)?,
            })
        } else {
            let bt = f.tensor(&format!("blk.{l}.exp_probs_b.bias")).ok_or_else(|| e("exp_probs_b missing"))?;
            let braw = f.read(bt).map_err(|x| e(x.0))?;
            let bias: Vec<f32> = braw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let ne = g.n_expert as usize;
            Ffn::Moe(Box::new(Moe {
                router: mat(f, gpu, &n("ffn_gate_inp"), &mut bytes)?,
                bias,
                gate: experts(f, n("ffn_gate_exps"), ne)?,
                up: experts(f, n("ffn_up_exps"), ne)?,
                down: experts(f, n("ffn_down_exps"), ne)?,
                stream: Vec::new(),
                warm: vec![false; ne],
                stream_shards: Vec::new(),
                shared: Dense {
                    gate: mat(f, gpu, &n("ffn_gate_shexp"), &mut bytes)?,
                    up: mat(f, gpu, &n("ffn_up_shexp"), &mut bytes)?,
                    down: mat(f, gpu, &n("ffn_down_shexp"), &mut bytes)?,
                },
            }))
        };
        layers.push(Layer {
            attn_norm: vecf(f, gpu, &n("attn_norm"), eps_dim)?,
            q: mat(f, gpu, &n("attn_q"), &mut bytes)?,
            k: mat(f, gpu, &n("attn_k"), &mut bytes)?,
            v: mat(f, gpu, &n("attn_v"), &mut bytes)?,
            o: mat(f, gpu, &n("attn_output"), &mut bytes)?,
            qn: vecf(f, gpu, &n("attn_q_norm"), g.head_dim as usize)?,
            kn: vecf(f, gpu, &n("attn_k_norm"), g.head_dim as usize)?,
            idx,
            ffn_norm: vecf(f, gpu, &n("ffn_norm"), eps_dim)?,
            ffn,
        });
        if (l + 1) % 10 == 0 || l + 1 == range.end {
            log(format!("{}: layers {}-{l} loaded ({:.1} GiB)", gpu.name, range.start, bytes as f64 / GIB as f64));
        }
    }
    Ok(Part { layers, bytes })
}

/// Where a resident expert goes: slab index and offset, in device or pinned memory
struct Place {
    vram: bool,
    slab: usize,
    off: usize,
    layer: usize,
    ex: usize,
}

impl<'g> MiniMax<'g> {
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &nextsycl_llm::LoadOptions, log: &mut dyn FnMut(String)) -> Result<MiniMax<'g>> {
        let t0 = Instant::now();
        let kv = o.kv;
        let g = Geometry::from_gguf(f).map_err(|x| e(x.0))?;
        g.check(f).map_err(|x| e(x.0))?;
        if gpus.is_empty() {
            return Err(e("no GPU"));
        }
        let k = ffi::api()?;
        let n_layer = g.n_layer as usize;
        let ncard = gpus.len().min(n_layer);
        // the cards as their devices report them (plan.rs plans from these, never from a name)
        let info = |gpu: &Arc<Gpu>| -> Result<plan::CardInfo> {
            let (total, free) = gpu.memory()?;
            let (units, mhz) = nextsycl_core::gpu_units(gpu.index).unwrap_or((0, 0));
            Ok(plan::CardInfo { units, mhz, total: total as usize, free: free.unwrap_or(total) as usize })
        };
        let given: Vec<plan::CardInfo> = gpus[..ncard].iter().map(info).collect::<Result<_>>()?;
        // two cards: the one that computes less takes the first layers, the other the rest and the head (NS_MM31_ORDER=asis: the order given)
        let order = plan::card_order(&given, std::env::var("NS_MM31_ORDER").is_ok_and(|v| v == "asis"));
        let ordered: Vec<Arc<Gpu>> = order.iter().map(|i| gpus[*i].clone()).collect();
        let cards_now: Vec<plan::CardInfo> = order.iter().map(|i| given[*i]).collect();
        let gpus = &ordered[..];
        // layers over the cards: even, 40% on the first of two (NS_MM31_SPLIT=N: N layers on the first of two)
        let bounds = plan::layer_bounds(n_layer, ncard, std::env::var("NS_MM31_SPLIT").ok().and_then(|v| v.parse::<usize>().ok()));
        let mut owner = vec![0usize; n_layer];
        for c in 0..ncard {
            for o in owner.iter_mut().take(bounds[c + 1]).skip(bounds[c]) {
                *o = c;
            }
        }
        for (gpu, c) in gpus.iter().zip(&cards_now) {
            log(format!("{}: {:.1} GiB, {:.1} GiB free", gpu.name, gib(c.total), gib(c.free)));
        }
        let ranges: Vec<std::ops::Range<usize>> = (0..ncard).map(|c| bounds[c]..bounds[c + 1]).collect();
        // what each card keeps beside its layers: the arena, the sessions' caches, the drafter's (the last card) and a spare
        let kv_tokens = if kv.0 > 0 { kv.0 } else { 32768 };
        let n_sparse_of = |r: &std::ops::Range<usize>| r.clone().filter(|l| *l as u64 >= g.n_dense || sparse_all()).count();
        let per_tok = |r: &std::ops::Range<usize>| r.len() * 2 * (g.n_kv_head * g.head_dim) as usize * 2 + n_sparse_of(r) * g.indexer.key_len as usize * 2;
        let draft_on = std::env::var("NS_MM31_DRAFT").is_ok_and(|p| !p.is_empty());
        let reserves: Vec<plan::Reserve> = (0..ncard).map(|c| plan::Reserve {
            arena: plan::arena_bytes(prefill_chunk()) + if c + 1 == ncard && draft_on { draft_arena(prefill_chunk(), g.n_embd as usize) } else { 0 },
            kv: kv.1.max(1) * kv_tokens * per_tok(&ranges[c]),
            // the drafter's layers' caches (each session's: its window with the ring, else its context; 4096 the drafter's window) and the
            // scratch outside the arena (NS_MM31_DRAFT_SCRATCH_MIB, default 128: its pass's features and waiting rows; before the features
            // moved into the prompt arena, 700 MiB: peaks were 250-576 MiB past the sizing without it)
            draft: if c + 1 == ncard && draft_on {
                5 * kv.1.max(1) * draft_cap(kv_tokens, 4096, 8) * 2 * (g.n_kv_head * g.head_dim) as usize * 2 + (draft_scratch_mib() << 20)
            } else {
                0
            },
            // the room left besides the arena and the caches (NS_MM31_SPARE_GIB, default 1.9; never below the floor plus what the driver takes)
            spare: (env_f64("NS_MM31_SPARE_GIB").unwrap_or(1.9).max(1.6) * GIB as f64) as usize,
        }).collect();
        // the weights that stay on each card (all but the routed experts and the token embedding, which stays in the file; the head on the last):
        // a card short of its layers and its reserve refuses the load before anything is placed
        let dense: Vec<usize> = ranges.iter().enumerate().map(|(c, r)| {
            let on = |name: &str| r.clone().any(|l| name.starts_with(&format!("blk.{l}."))) || (c + 1 == ncard && name.starts_with("output"));
            f.tensors.iter().filter(|t| !t.name.contains("_exps") && on(&t.name)).map(|t| t.bytes as usize).sum()
        }).collect();
        plan::check_fit(&cards_now, &dense, &reserves, &gpus.iter().map(|g| format!("GPU {} ({})", g.index, g.name)).collect::<Vec<_>>()).map_err(e)?;
        // each card's weights load at once, a thread each (NS_LOAD_SEQ=1: one after the other)
        let seq = std::env::var("NS_LOAD_SEQ").is_ok_and(|v| v == "1");
        let parts: Vec<Result<(Part, Vec<String>)>> = if seq {
            ranges
                .iter()
                .zip(gpus)
                .map(|(r, gpu)| {
                    let mut ls = Vec::new();
                    load_part(f, &g, gpu, r.clone(), &mut |s| ls.push(s)).map(|p| (p, ls))
                })
                .collect()
        } else {
            std::thread::scope(|sc| {
                let hs: Vec<_> = ranges
                    .iter()
                    .zip(gpus)
                    .map(|(r, gpu)| {
                        let (g, r) = (&g, r.clone());
                        sc.spawn(move || {
                            let mut ls = Vec::new();
                            load_part(f, g, gpu, r, &mut |s| ls.push(s)).map(|p| (p, ls))
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(e("a part's load panicked")))).collect()
            })
        };
        let mut layers = Vec::with_capacity(n_layer);
        let mut bytes = 0u64;
        for p in parts {
            let (p, ls) = p?;
            for l in ls {
                log(l);
            }
            bytes += p.bytes;
            layers.extend(p.layers);
        }
        // the routers on the host, for the guesses (dequantized on the GPU that holds them)
        let mut guess_layers: Vec<Option<GuessLayer>> = Vec::new();
        if ahead() > 0 && ahead_layers() > 0 {
            for (l, ly) in layers.iter().enumerate() {
                let gpu = &gpus[owner[l]];
                let Ffn::Moe(m) = &ly.ffn else {
                    guess_layers.push(None);
                    continue;
                };
                let nm = f.tensor(&format!("blk.{l}.ffn_norm.weight")).ok_or_else(|| e("ffn_norm missing"))?;
                let nraw = f.read(nm).map_err(|x| e(x.0))?;
                let n = m.router.rows * m.router.cols;
                let fl = DevBuf::f32(gpu, n)?;
                // SAFETY: the router holds n values of its type, fl n floats.
                ffi::check(unsafe { (k.dequant)(gpu.raw(), m.router.ty.code() as i32, m.router.buf.ptr().cast_const(), n, fl.fp()) }, "dequant (router)")?;
                gpu.sync()?;
                guess_layers.push(Some(GuessLayer {
                    router: fl.to_f32()?,
                    norm: nraw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                    bias: m.bias.clone(),
                }));
            }
        }
        if let Some(us) = std::env::var("NS_MM31_KEEPALIVE_US").ok().and_then(|v| v.parse::<u64>().ok()).filter(|v| *v > 0) {
            // an empty kernel on a queue of its own, on every card, every `us`: the GT never goes to sleep between a token's layers (for the experiment: it runs as long as the process)
            if let Some(sl) = nextsycl_core::silo(crate::ARCH).ok().flatten() {
                let sym = sl.symbol("ns_mm3s_ping");
                if !sym.is_null() {
                    // SAFETY: the symbol has this signature.
                    let f: unsafe extern "C" fn(*mut std::ffi::c_void) -> i32 = unsafe { std::mem::transmute(sym) };
                    for gpu in gpus.iter() {
                        let g2 = gpu.clone();
                        std::thread::spawn(move || loop {
                            // SAFETY: the card outlives the process's use of it here (the Arc is held).
                            unsafe { f(g2.raw()) };
                            std::thread::sleep(std::time::Duration::from_micros(us));
                        });
                    }
                }
            }
        }
        let guesser = (!guess_layers.is_empty()).then(|| Guesser::start(guess_layers, g.rms_eps as f32));
        let eps_dim = g.n_embd as usize;
        let last = gpus.last().unwrap();
        let ds = match std::env::var("NS_MM31_DRAFT") {
            Ok(path) if !path.is_empty() => {
                let df = Gguf::open(std::path::Path::new(&path)).map_err(|x| e(x.0))?;
                let dn = df.arch_meta("block_count").and_then(|v| v.as_u64()).ok_or_else(|| e("the drafter has no block_count"))? as usize;
                let targets: Vec<usize> = df.arch_meta("target_layers").and_then(|v| v.as_array()).ok_or_else(|| e("the drafter has no target_layers"))?.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect();
                let mut dl = Vec::new();
                for l in 0..dn {
                    let n = |x: &str| format!("blk.{l}.{x}.weight");
                    dl.push(DLayer {
                        attn_norm: vecf(&df, last, &n("attn_norm"), eps_dim)?,
                        q: mat(&df, last, &n("attn_q"), &mut bytes)?,
                        k: mat(&df, last, &n("attn_k"), &mut bytes)?,
                        v: mat(&df, last, &n("attn_v"), &mut bytes)?,
                        o: mat(&df, last, &n("attn_output"), &mut bytes)?,
                        q_norm: vecf(&df, last, &n("attn_q_norm"), g.head_dim as usize)?,
                        k_norm: vecf(&df, last, &n("attn_k_norm"), g.head_dim as usize)?,
                        ffn_norm: vecf(&df, last, &n("ffn_norm"), eps_dim)?,
                        gate: mat(&df, last, &n("ffn_gate"), &mut bytes)?,
                        up: mat(&df, last, &n("ffn_up"), &mut bytes)?,
                        down: mat(&df, last, &n("ffn_down"), &mut bytes)?,
                    });
                }
                let w1t = df.tensor("markov_w1.weight").ok_or_else(|| e("the drafter has no markov_w1"))?;
                let w1_row = w1t.ty.bytes(w1t.shape[1]).ok_or_else(|| e("markov_w1 row"))? as usize;
                let window = df.arch_meta("attention.sliding_window").and_then(|v| v.as_u64()).unwrap_or(4096) as usize;
                let block = df.arch_meta("block_size").and_then(|v| v.as_u64()).unwrap_or(7) as usize;
                let mask = df.meta("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u64()).ok_or_else(|| e("the drafter has no mask token"))? as u32;
                log(format!("the DSpark drafter: {dn} layers, targets {targets:?}, block {block}, window {window}, {} a step", draft_tokens(block)));
                Some(Dspark { layers: dl, fc: mat(&df, last, "fc.weight", &mut bytes)?, enc_norm: vecf(&df, last, "enc.output_norm.weight", eps_dim)?, norm: vecf(&df, last, "output_norm.weight", eps_dim)?,
                              w1: df.read(w1t).map_err(|x| e(x.0))?, w1_row, w2: mat(&df, last, "markov_w2.weight", &mut bytes)?, targets, window, block, mask,
                              silu: std::env::var("NS_MM31_DRAFT_SILU").is_ok_and(|v| v == "1"),
                              conf: df.tensor("conf_proj.weight").and_then(|t| df.read(t).ok()).map_or(Vec::new(), |b| b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
                              conf_b: df.tensor("conf_proj.bias").and_then(|t| df.read(t).ok()).map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])) })
            }
            _ => None,
        };
        let out_norm = vecf(f, last, "output_norm.weight", eps_dim)?;
        let head = mat(f, last, "output.weight", &mut bytes)?;
        let et = f.tensor("token_embd.weight").ok_or_else(|| e("token_embd.weight missing"))?;
        let embd = ConstTensor { name: "token_embd.weight".into(), ty: et.ty, cols: g.n_embd as usize };

        // ---- what each card keeps of the experts
        let reader = Arc::new(Reader::open(&f.paths)?);
        let slot_max = layers.iter().filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m.layout().2) } else { None }).max().unwrap_or(256);
        let arena_bytes = plan::arena_bytes(prefill_chunk());
        let mut vram_left = Vec::new();
        for (c, gpu) in gpus.iter().enumerate() {
            let (total, free) = gpu.memory()?;
            // the reserve as planned before the load (the drafter's part only when one loaded)
            let r = plan::Reserve { draft: if ds.is_some() { reserves[c].draft } else { 0 }, ..reserves[c] };
            let cap = env_f64("NS_MM31_VRAM_GIB").or(o.expert_bytes.map(|b| b as f64 / GIB as f64)).map(|v| (v * GIB as f64) as usize);
            vram_left.push(plan::expert_room(free.unwrap_or(total) as usize, &r, cap));
        }
        // the experts each card could keep: its layers' (for the pinned memory's share)
        let exp_bytes: Vec<usize> = ranges
            .iter()
            .map(|r| layers[r.clone()].iter().map(|l| if let Ffn::Moe(m) = &l.ffn { m.layout().2.next_multiple_of(256) * g.n_expert as usize } else { 0 }).sum())
            .collect();
        let stage_bytes = (2 * WAVE + PF_SLOTS) * slot_max;
        let host_total = match env_f64("NS_MM31_PIN_GIB").or(o.mirror_bytes.map(|b| b as f64 / GIB as f64)) {
            Some(v) => (v * GIB as f64) as usize,
            // what is available less 16 GiB for the system, the page cache and the other programs, at most 32 GiB
            // 40 GiB: the sweep's last clean step (44) backed off one; see docs/ports/minimax-m31.md. Less when production holds memory: 16 GiB stay available at load
            None => mem_available().saturating_sub(16 * GIB + ncard * stage_bytes).min(PIN_DEFAULT_GIB * GIB),
        };
        // pinned memory in proportion to what the cards cannot hold in VRAM
        let short: Vec<usize> = exp_bytes.iter().zip(&vram_left).map(|(a, b)| a.saturating_sub(*b)).collect();
        let short_sum: usize = short.iter().sum::<usize>().max(1);
        let host_left: Vec<usize> = short.iter().map(|s| (host_total as f64 * *s as f64 / short_sum as f64) as usize).map(|h| h / SLAB * SLAB).collect();
        let profile = placement_profile();
        log(format!("experts: {:.1} GiB in all; kept up to {} in VRAM, {:.1} GiB pinned in host memory{}; the rest read from the file ({})",
                    gib(exp_bytes.iter().sum()), vram_left.iter().map(|v| format!("{:.1} GiB", gib(*v))).collect::<Vec<_>>().join(" + "), gib(host_left.iter().sum()),
                    if profile.is_some() { ", hottest first by the expert profile" } else { "" },
                    if reader.files.iter().all(|f| f.1.is_some()) { "O_DIRECT" } else { "buffered" }));

        // the placement: rank the experts of a card's layers (the profile's weight; without one, the same pseudo-random
        // order in every layer, so each layer keeps the same share), VRAM for the first that fit, then pinned memory
        let mut cards: Vec<Card> = Vec::new();
        for (c, gpu) in gpus.iter().enumerate() {
            let range = ranges[c].clone();
            // the last card's prompt arena also holds the drafter's features of a pass
            let arena_bytes = if c + 1 == ncard && ds.is_some() { arena_bytes + draft_arena(prefill_chunk(), g.n_embd as usize) } else { arena_bytes };
            let mut ranked: Vec<(usize, usize, f64)> = Vec::new();
            for l in range.clone() {
                if let Ffn::Moe(_) = &layers[l].ffn {
                    for x in 0..g.n_expert as usize {
                        let w = match &profile {
                            Some(p) => p.get(&(l, x)).copied().unwrap_or(0.0),
                            None => -(((x * 37 + l * 11) % g.n_expert as usize) as f64),
                        };
                        ranked.push((l, x, w));
                    }
                }
            }
            ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
            let (mut vleft, mut hleft) = (vram_left[c], host_left[c]);
            let (mut vslabs, mut hslabs): (Vec<usize>, Vec<usize>) = (vec![0], vec![0]);
            let mut places: Vec<Place> = Vec::new();
            let (mut vk, mut hk) = (0usize, 0usize);
            for &(l, x, _) in &ranked {
                let Ffn::Moe(m) = &layers[l].ffn else { continue };
                let tot = m.layout().2.next_multiple_of(256);
                if vleft >= tot {
                    vleft -= tot;
                    if *vslabs.last().unwrap() + tot > SLAB {
                        vslabs.push(0);
                    }
                    let (si, off) = (vslabs.len() - 1, *vslabs.last().unwrap());
                    *vslabs.last_mut().unwrap() += tot;
                    places.push(Place { vram: true, slab: si, off, layer: l, ex: x });
                    vk += tot;
                } else if hleft >= tot {
                    hleft -= tot;
                    if *hslabs.last().unwrap() + tot > SLAB {
                        hslabs.push(0);
                    }
                    let (si, off) = (hslabs.len() - 1, *hslabs.last().unwrap());
                    *hslabs.last_mut().unwrap() += tot;
                    places.push(Place { vram: false, slab: si, off, layer: l, ex: x });
                    hk += tot;
                }
            }
            let arena_small = Box::new(Arena::new(gpu, DECODE_ARENA)?);
            let cur_arena = std::sync::atomic::AtomicPtr::new(&*arena_small as *const Arena as *mut Arena);
            let dev: Vec<DevBuf> = vslabs.iter().filter(|n| **n > 0).map(|n| DevBuf::new(gpu, *n)).collect::<Result<_>>()?;
            let host: Vec<HostBuf> = hslabs.iter().filter(|n| **n > 0).map(|n| HostBuf::new(gpu, *n)).collect::<Result<_>>()?;
            let stage = HostBuf::new(gpu, stage_bytes)?;
            let mut res: Vec<Vec<Option<Resident>>> = range.clone().map(|_| (0..g.n_expert as usize).map(|_| None).collect()).collect();
            for p in &places {
                let Ffn::Moe(m) = &layers[p.layer].ffn else { continue };
                let tot = m.layout().2;
                let buf = if p.vram { dev[p.slab].view(p.off, tot)? } else { host[p.slab].device_view(p.off, tot)? };
                res[p.layer - range.start][p.ex] = Some(Resident { buf, vram: p.vram });
            }
            let xfer = DevBuf::new(gpu, NX * slot_max)?;
            let cache: Vec<Mutex<LayerCache>> = res
                .iter()
                .enumerate()
                .map(|(li, row)| {
                    let mut slots = Vec::new();
                    let mut of = vec![None; row.len()];
                    // with a profile the hottest count as the most recent, so the first misses push out the coldest
                    let mut order: Vec<usize> = (0..row.len()).collect();
                    if let Some(p) = &profile {
                        order.sort_by(|a, b| p.get(&(range.start + li, *a)).copied().unwrap_or(0.0).total_cmp(&p.get(&(range.start + li, *b)).copied().unwrap_or(0.0)));
                    }
                    let mut rank = vec![0u64; row.len()];
                    for (i, ex) in order.iter().enumerate() {
                        rank[*ex] = i as u64 + 1;
                    }
                    for (ex, r) in row.iter().enumerate() {
                        if let Some(r) = r {
                            of[ex] = Some(slots.len());
                            slots.push(CSlot { buf: r.buf.view(0, r.buf.len).expect("a place's own view"), vram: r.vram, occ: Some(ex), stamp: if profile.is_some() { rank[ex] } else { 0 }, ready: -1 });
                        }
                    }
                    Mutex::new(LayerCache { slots, of, clock: if profile.is_some() { row.len() as u64 + 1 } else { 0 } })
                })
                .collect();
            cards.push(Card { gpu: gpu.clone(), arena_small, arena_big: Mutex::new(None), cur_arena, arena_bytes, extra: Mutex::new(None), layers: range, res, cache, stage, slot: slot_max, xfer, pfs: Mutex::new(PfState { free: (0..PF_SLOTS).collect(), map: HashMap::new() }), xdeps: Mutex::new(Vec::new()), bell: HostBuf::new(gpu, 4096 + 32 * 2048)?, cpu_io: if cpu_threads() > 0 { Some(HostBuf::new(gpu, 33 * g.n_embd as usize * 4)?) } else { None }, cpu_at: AtomicUsize::new(0), ring_at: AtomicUsize::new(0), bell_seq: 0.into(), flip: [DevBuf::f32(gpu, 8 * g.n_embd as usize)?, DevBuf::f32(gpu, 8 * g.n_embd as usize)?], _vram: dev, _host: host, kept: (vk, hk) });
        }

        // the second drive: a copy of the experts the cards do not keep (a share of them), read beside the model's own file,
        // so the misses of a pass are read from two drives at once (NS_MM31_STREAM_DIR on the other drive)
        let mut reader = reader;
        if let Some(dirs) = std::env::var_os("NS_MM31_STREAM_DIR") {
            let dirs: Vec<std::path::PathBuf> = std::env::split_paths(&dirs).collect();
            let share = env_f64("NS_MM31_STREAM_SHARE").unwrap_or(100.0).clamp(0.0, 100.0) as u64;
            let stream_all = std::env::var("NS_MM31_STREAM_ALL").is_ok_and(|v| v == "1");
            let mut list: Vec<(usize, usize)> = Vec::new();
            for c in &cards {
                for l in c.layers.clone() {
                    if let Ffn::Moe(_) = &layers[l].ffn {
                        for x in 0..g.n_expert as usize {
                            // NS_MM31_STREAM_ALL=1: every expert (111 GiB a drive), so whatever falls out of the cards later is read from two drives too
                            if (stream_all || c.res[l - c.layers.start][x].is_none()) && ((l * 2654435761 + x * 40503) >> 3) as u64 % 100 < share {
                                list.push((l, x));
                            }
                        }
                    }
                }
            }
            let region = |l: usize| -> usize { if let Ffn::Moe(m) = &layers[l].ffn { m.layout().2.next_multiple_of(4096) } else { 0 } };
            let mut offs: Vec<u64> = Vec::with_capacity(list.len());
            let mut at = 0u64;
            for &(l, _) in &list {
                offs.push(at);
                at += region(l) as u64;
            }
            // the name carries the list and the model files' sizes: a different placement or model is a different file
            let mut h = 0xcbf29ce484222325u64;
            let mut mix = |v: u64| {
                h ^= v;
                h = h.wrapping_mul(0x100000001b3);
            };
            for p in &f.paths {
                mix(std::fs::metadata(p).map_or(0, |m| m.len()));
            }
            for &(l, x) in &list {
                mix((l * 128 + x) as u64);
            }
            let mut stream_paths = Vec::new();
            for dir in &dirs {
                let path = dir.join(format!("mm31-stream-{h:016x}.bin"));
                let ready = std::fs::metadata(&path).is_ok_and(|m| m.len() == at);
                if !ready {
                    let t_b = Instant::now();
                    log(format!("stream file {}: {:.1} GiB of {} experts, written once", path.display(), gib(at as usize), list.len()));
                    std::fs::create_dir_all(dir).map_err(|x| e(format!("{}: {x}", dir.display())))?;
                    // another placement's copy is of no use now: a stream file a directory (they filled a system drive on 2026-10-30, 36 GiB a placement)
                    if let Ok(rd) = std::fs::read_dir(dir) {
                        for d in rd.flatten() {
                            let n = d.file_name().to_string_lossy().into_owned();
                            if n.starts_with("mm31-stream-") && (n.ends_with(".bin") || n.ends_with(".part")) {
                                let _ = std::fs::remove_file(d.path());
                            }
                        }
                    }
                    let part = path.with_extension("part");
                    let out = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(&part).map_err(|x| e(format!("{}: {x}", part.display())))?;
                    out.set_len(at).map_err(e)?;
                    let next = AtomicUsize::new(0);
                    let errs: Mutex<Vec<Error>> = Mutex::new(Vec::new());
                    std::thread::scope(|sc| {
                        for _ in 0..LOAD_THREADS {
                            sc.spawn(|| {
                                let mut tmp: Vec<u8> = Vec::new();
                                loop {
                                    let i = next.fetch_add(1, Relaxed);
                                    let Some(&(l, x)) = list.get(i) else { break };
                                    let Ffn::Moe(m) = &layers[l].ffn else { continue };
                                    let r = region(l);
                                    tmp.clear();
                                    tmp.resize(r, 0);
                                    let res = (|| -> Result<()> {
                                        for &(shard, off, len, at) in &m.src(x).mats {
                                            reader.read(shard, off, tmp[at..].as_mut_ptr(), len, false).map_err(e)?;
                                        }
                                        out.write_all_at(&tmp, offs[i]).map_err(e)
                                    })();
                                    if let Err(x) = res {
                                        errs.lock().unwrap().push(x);
                                        break;
                                    }
                                }
                            });
                        }
                    });
                    if let Some(x) = errs.into_inner().unwrap().into_iter().next() {
                        return Err(x);
                    }
                    out.sync_all().map_err(e)?;
                    drop_cache(&out, at as i64);
                    std::fs::rename(&part, &path).map_err(e)?;
                    log(format!("stream file written in {:.0} s", t_b.elapsed().as_secs_f64()));
                }
                stream_paths.push(path);
            }
            let mut paths = f.paths.clone();
            paths.extend(stream_paths);
            for (i, &(l, x)) in list.iter().enumerate() {
                if let Ffn::Moe(m) = &mut layers[l].ffn {
                    if m.stream.is_empty() {
                        m.stream = vec![u64::MAX; g.n_expert as usize];
                        m.stream_shards = (0..dirs.len()).map(|i| f.paths.len() + i).collect();
                    }
                    m.stream[x] = offs[i];
                }
            }
            reader = Arc::new(Reader::open(&paths)?);
            log(format!("{} experts off the cards are also read from the stream file on its drive", list.len()));
        }

        // fill them: the cards at once, LOAD_THREADS reads in flight each
        let t_fill = Instant::now();
        let fill = |card: &Card| -> Result<()> {
            let next = AtomicUsize::new(0);
            let items: Vec<(usize, usize)> = card
                .layers
                .clone()
                .flat_map(|l| (0..g.n_expert as usize).map(move |x| (l, x)))
                .filter(|&(l, x)| card.res[l - card.layers.start][x].is_some())
                .collect();
            let errs: Mutex<Vec<Error>> = Mutex::new(Vec::new());
            std::thread::scope(|sc| {
                for _ in 0..LOAD_THREADS {
                    sc.spawn(|| {
                        let mut tmp: Vec<u8> = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            let Some(&(l, x)) = items.get(i) else { break };
                            let Ffn::Moe(m) = &layers[l].ffn else { continue };
                            let r = card.res[l - card.layers.start][x].as_ref().unwrap();
                            let (_, _, tot) = m.layout();
                            let src = m.src(x);
                            let res: Result<()> = (|| {
                                if r.vram {
                                    tmp.resize(tot, 0);
                                    for &(shard, off, len, at) in &src.mats {
                                        reader.read(shard, off, tmp[at..].as_mut_ptr(), len, false).map_err(e)?;
                                    }
                                    r.buf.write(0, &tmp)
                                } else {
                                    for &(shard, off, len, at) in &src.mats {
                                        // SAFETY: at + len is inside this expert's slot, which no one else writes.
                                        reader.read(shard, off, unsafe { r.buf.ptr().cast::<u8>().add(at) }, len, false).map_err(e)?;
                                    }
                                    Ok(())
                                }
                            })();
                            if let Err(x) = res {
                                errs.lock().unwrap().push(x);
                                break;
                            }
                        }
                    });
                }
            });
            let mut errs = errs.into_inner().unwrap();
            if errs.is_empty() {
                Ok(())
            } else {
                Err(errs.remove(0))
            }
        };
        if seq {
            for c in &cards {
                fill(c)?;
            }
        } else {
            let rs: Vec<Result<()>> = std::thread::scope(|sc| {
                let hs: Vec<_> = cards.iter().map(|c| sc.spawn(|| fill(c))).collect();
                hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(e("a fill panicked")))).collect()
            });
            for r in rs {
                r?;
            }
        }
        // the warm tier: the next-ranked experts read once through the page cache, up to what leaves NS_MM31_CACHE_MARGIN_GIB available. Not pinned, not locked: the kernel takes them
        // back when anything needs the memory, and a prompt pass's other experts go O_DIRECT, so they do not push these out
        let margin = (env_f64("NS_MM31_CACHE_MARGIN_GIB").unwrap_or(4.0) * GIB as f64) as usize;
        let mut budget = match env_f64("NS_MM31_CACHE_GIB") {
            Some(v) => ((v * GIB as f64) as usize).min(mem_available().saturating_sub(margin)),
            None => mem_available().saturating_sub(margin),
        };
        let mut cand: Vec<(f64, usize, usize, usize)> = Vec::new();
        for c in &cards {
            for l in c.layers.clone() {
                if let Ffn::Moe(m) = &layers[l].ffn {
                    for x in 0..g.n_expert as usize {
                        if c.res[l - c.layers.start][x].is_none() {
                            let w = profile.as_ref().map_or(0.0, |p| p.get(&(l, x)).copied().unwrap_or(0.0));
                            cand.push((w, (x * 37 + l * 11) % g.n_expert as usize, l, x));
                        }
                    }
                    let _ = m;
                }
            }
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut chosen: Vec<(usize, usize)> = Vec::new();
        let mut warm_bytes = 0usize;
        for &(_, _, l, x) in &cand {
            let Ffn::Moe(m) = &layers[l].ffn else { continue };
            let b = m.layout().2;
            if b > budget {
                break;
            }
            budget -= b;
            warm_bytes += b;
            chosen.push((l, x));
        }
        // what earlier runs left of these files goes first: a stale cache would crowd the warm tier out (MemFree near zero, reclaim during reads) and make runs differ
        if std::env::var("NS_MM31_CACHE_DROP").map_or(true, |v| v != "0") {
            for (b, _) in &reader.files {
                drop_cache(b, 0);
            }
        }
        if !chosen.is_empty() {
            let t_w = Instant::now();
            let next = AtomicUsize::new(0);
            let errs: Mutex<Vec<Error>> = Mutex::new(Vec::new());
            std::thread::scope(|sc| {
                for _ in 0..LOAD_THREADS {
                    sc.spawn(|| {
                        let mut tmp: Vec<u8> = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            let Some(&(l, x)) = chosen.get(i) else { break };
                            let Ffn::Moe(m) = &layers[l].ffn else { continue };
                            let mut src = m.src(x);
                            src.cached = true;
                            // twice: a second read moves the pages to the active list, so the kernel's reclaim takes others first
                            for _ in 0..2 {
                                for &(sh, o, n, _) in &src.pieces(read_parts()) {
                                    tmp.resize(n, 0);
                                    if let Err(x) = reader.read(sh, o, tmp.as_mut_ptr(), n, true) {
                                        errs.lock().unwrap().push(e(x));
                                        return;
                                    }
                                }
                            }
                        }
                    });
                }
            });
            if let Some(x) = errs.into_inner().unwrap().into_iter().next() {
                return Err(x);
            }
            for &(l, x) in &chosen {
                if let Ffn::Moe(m) = &mut layers[l].ffn {
                    m.warm[x] = true;
                }
            }
            log(format!("warm tier: {} experts, {:.1} GiB, through the page cache in {:.1} s; MemAvailable {:.1} GiB", chosen.len(), gib(warm_bytes), t_w.elapsed().as_secs_f64(), gib(mem_available())));
        }
        let kept: usize = cards.iter().map(|c| c.kept.0 + c.kept.1).sum();
        log(format!("experts placed: {:.1} GiB in {:.1} s ({})", gib(kept), t_fill.elapsed().as_secs_f64(),
                    cards.iter().map(|c| format!("{}: {:.1} GiB VRAM + {:.1} GiB pinned", c.gpu.name, gib(c.kept.0), gib(c.kept.1))).collect::<Vec<_>>().join("; ")));
        for (i, c) in cards.iter().enumerate() {
            let (total, free) = c.gpu.memory()?;
            log(format!("memory, card {i} {}: after load {:.2} GiB used, {:.2} GiB free; weights {:.2} GiB, experts VRAM {:.2} GiB, arena {:.2} GiB, stage (pinned) {:.2} GiB, xfer {:.3} GiB, KV reserved for {} tokens {:.2} GiB",
                        c.gpu.name, gib((total - free.unwrap_or(total)) as usize), gib(free.unwrap_or(total) as usize), gib(layers[c.layers.clone()].iter().map(|l| {
                            let m = [&l.q, &l.k, &l.v, &l.o];
                            let mut b: usize = m.iter().map(|w| w.buf.len).sum();
                            if let Some(ix) = &l.idx { b += ix.q.buf.len + ix.k.buf.len; }
                            match &l.ffn {
                                Ffn::Dense(d) => b += d.gate.buf.len + d.up.buf.len + d.down.buf.len,
                                Ffn::Moe(m) => b += m.router.buf.len + m.shared.gate.buf.len + m.shared.up.buf.len + m.shared.down.buf.len,
                            }
                            b
                        }).sum()), gib(c.kept.0), gib(arena_bytes), gib(c.stage.len), gib(c.xfer.len), kv_tokens, gib(kv_tokens * (c.layers.len() * 2 * (g.n_kv_head * g.head_dim) as usize * 2 + layers[c.layers.clone()].iter().filter(|l| l.idx.is_some()).count() * g.indexer.key_len as usize * 2))));
        }
        // the vision tower: its file and settings here, its weights read a block at a time into the last card's prompt
        // arena when a picture comes
        let vision = match crate::vision::sidecar() {
            Some(path) => match crate::vision::Vision::open(&path, f, g.n_embd as usize) {
                Ok(mut v) if crate::vision::work_bytes(&v.cfg, v.cfg.max_pixels as usize / (v.cfg.patch * v.cfg.patch)) <= arena_bytes => {
                    let cd = cards.last().ok_or_else(|| e("no card"))?;
                    // NS_MM31_VISION_PIN=1: its matrices in pinned host memory of the tower's card (the vision card takes them
                    // out of its pinned experts' budget: NS_MM31_PIN_GIB)
                    let pinned = if crate::vision::pin_setting() {
                        let t_p = Instant::now();
                        let b = v.pin(&cd.gpu).map_err(|x| e(x.0))?;
                        format!("; its matrices pinned in host memory, {:.2} GiB in {:.1} s", gib(b), t_p.elapsed().as_secs_f64())
                    } else {
                        String::new()
                    };
                    log(format!("vision tower: {} ({} blocks of {}; pictures of up to {} positions, on {}{pinned})", path.display(), v.cfg.layers, v.cfg.dim,
                                v.cfg.max_pixels as usize / (v.cfg.patch * v.cfg.merge).pow(2), cd.gpu.name));
                    Some(v)
                }
                Ok(_) => {
                    log(format!("vision tower: {} is not read (the prompt arena of {:.2} GiB is too small for its largest picture): no pictures", path.display(), gib(arena_bytes)));
                    None
                }
                Err(x) => {
                    log(format!("vision tower: {} is not read ({}): no pictures", path.display(), x.0));
                    None
                }
            },
            None => None,
        };
        // copy drafts: verify passes of up to NS_MM31_ECHO_ROWS rows (7: the widest whose rows are one-token rows)
        let echo_rows = if echo_on() { std::env::var("NS_MM31_ECHO_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(ECHO_MAX).min(ECHO_MAX) } else { 0 };
        if echo_rows >= 2 {
            log(format!("NS_MM31_ECHO: copy drafts from the conversation, verify passes of up to {echo_rows} rows"));
        }
        Ok(MiniMax {
            file: f,
            guesser,
            cards,
            owner,
            k,
            g,
            layers,
            ds,
            route_t0: Mutex::new(None),
            ds_f: Mutex::new(None),
            ds_caps: Mutex::new(HashMap::new()),
            out_norm,
            embd,
            vision,
            head,
            load_seconds: t0.elapsed().as_secs_f64(),
            load_bytes: bytes + kept as u64,
            work: Mutex::new(()),
            reader,
            counts: Counts::default(),
            usage: (0..64 * 128).map(|_| AtomicU64::new(0)).collect(),
            pf: std::env::var("NS_PROFILE").is_ok_and(|v| v == "1"),
            gpf: std::env::var("NS_PROFILE").is_ok_and(|v| v == "gpu"),
            stamps: Mutex::new(Vec::new()),
            gtab: Mutex::new([0.0; 6]),
            astamps: Mutex::new(Vec::new()),
            atab: Mutex::new([[0.0; 8]; 2]),
            gclean: Mutex::new([[(0.0, 0); 3]; 2]),
            stamp_clean: Mutex::new(Vec::new()),
            toklog: std::env::var("NS_MM31_TOKLOG").ok().and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new),
            lay: Mutex::new([vec![[0.0; NCAT]; 64], vec![[0.0; NCAT]; 64]]),
            cur_wide: false.into(),
            stage_ok: (std::env::var("NS_PROFILE").is_ok_and(|v| v == "1")).into(),
            stage_t: Mutex::new([0.0; 6]),
            cpu_pool: (cpu_threads() > 0).then(|| crate::cpu::Pool::new(cpu_threads())),
            wide_t: Mutex::new((0.0, 0.0)),
            wide_rows: Mutex::new([0; 5]),
            pf_tokens: Mutex::new((0, 0.0)),
            echo_rows,
            echo_fix: std::env::var("NS_MM31_ECHO_FIX").ok().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v >= 2).map(|v| v.min(echo_rows.max(2))),
            echo_count: Mutex::new((0, 0, 0)),
            steplog: std::env::var("NS_MM31_STEPLOG").ok().and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new),
        })
    }

    pub fn gpu_info(&self) -> Vec<GpuInfo> {
        let slot = self.layers.iter().filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m.layout().2) } else { None }).max().unwrap_or(1).max(1);
        self.cards
            .iter()
            .map(|c| {
                let (total, free) = c.gpu.memory().unwrap_or((0, None));
                GpuInfo { index: c.gpu.index, name: c.gpu.name.clone(), pci: c.gpu.pci.clone(), total, free, layers: (c.layers.start as u64, c.layers.end as u64),
                          expert_slots: c.kept.0 / slot, host_slots: c.kept.1 / slot }
            })
            .collect()
    }

    pub fn expert_stats(&self) -> ExpertStats {
        ExpertStats {
            vram_hits: self.counts.vram.load(Relaxed),
            read_direct: self.counts.pinned.load(Relaxed),
            swapped_in: self.counts.file.load(Relaxed),
            from_host: 0,
            prefetched: self.counts.ahead.load(Relaxed),
            prefetch_used: self.counts.ahead_used.load(Relaxed),
        }
    }

    pub fn profile_lines(&self) -> Vec<String> {
        let mut v = Vec::new();
        if self.gpf {
            self.flush_stamps();
            let g = self.gtab.lock().unwrap();
            v.push(format!("[device time of one-token passes by part, seconds in all: attention {:.3}, router {:.3}, host turnaround (router read-back to the shared expert queued) {:.3}, experts {:.3}, adds and layer end {:.3}]", g[1], g[2], g[3], g[4], g[5]));
            let at = self.atab.lock().unwrap();
            for (i, r) in at.iter().enumerate() {
                v.push(format!("[attention on card {i}, seconds in all: q k v {:.3}, indexer q k {:.3}, norms rope stores {:.3}, scores {:.3}, top-k {:.3}, attend {:.3}, o {:.3}]", r[1], r[2], r[3], r[4], r[5], r[6], r[7]));
            }
            let gc = self.gclean.lock().unwrap();
            for (i, card) in gc.iter().enumerate() {
                v.push(format!("[card {i}: experts' device time, all in VRAM {:.3} ms x {} layers; some pinned, none read {:.3} ms x {} layers; some read from the file {:.3} ms x {} layers]", 1e3 * card[0].0 / card[0].1.max(1) as f64, card[0].1, 1e3 * card[1].0 / card[1].1.max(1) as f64, card[1].1, 1e3 * card[2].0 / card[2].1.max(1) as f64, card[2].1));
            }
        }
        for (i, cu) in self.counts.card_uses.iter().enumerate() {
            let (a, b, d) = (cu[0].load(Relaxed), cu[1].load(Relaxed), cu[2].load(Relaxed));
            let n = (a + b + d).max(1) as f64;
            if let Some(cd) = self.cards.get(i) {
                let (total, free) = cd.gpu.memory().unwrap_or((0, None));
                v.push(format!("[one-token uses, card {i} {} layers {}-{}: VRAM {:.1}% pinned {:.1}% file {:.1}% of {}; kept {:.1} GiB VRAM + {:.1} GiB pinned; card {:.2} GiB used, {:.2} GiB free]", cd.gpu.name, cd.layers.start, cd.layers.end - 1,
                               100.0 * a as f64 / n, 100.0 * b as f64 / n, 100.0 * d as f64 / n, a + b + d, gib(cd.kept.0), gib(cd.kept.1), gib((total - free.unwrap_or(total)) as usize), gib(free.unwrap_or(total) as usize)));
            }
        }
        let c = &self.counts;
        v.push(format!("[decode's file reads by the host's wait: {} under 1 ms, {} under 2 ms, {} longer]", c.read_wait[0].load(Relaxed), c.read_wait[1].load(Relaxed), c.read_wait[2].load(Relaxed)));
        if c.route_n.load(Relaxed) > 0 {
            v.push(format!("[host from the doorbell to the VRAM experts queued: {:.1} us a layer]", c.route_ns.load(Relaxed) as f64 * 1e-3 / c.route_n.load(Relaxed) as f64));
        }
        if c.draft_n.load(Relaxed) > 0 {
            v.push(format!("[drafter: {} passes, {:.1} ms each]", c.draft_n.load(Relaxed), c.draft_ns.load(Relaxed) as f64 * 1e-6 / c.draft_n.load(Relaxed) as f64));
        }
        let (a, b, d) = (c.vram.load(Relaxed), c.pinned.load(Relaxed), c.file.load(Relaxed));
        v.push(format!("[experts used: {a} from VRAM, {b} from pinned host memory, {d} read from the file ({:.1}% on the cards); {:.1} GiB read from the file in all; {} moved into VRAM by recency; the host waited {:.2} s for the routers' read-backs in one-token passes, {:.2} s for expert reads and {:.2} s for the layers' final syncs]",
                       100.0 * (a + b) as f64 / (a + b + d).max(1) as f64, self.reader.bytes.load(Relaxed) as f64 / GIB as f64, c.promoted.load(Relaxed), c.rb_ns.load(Relaxed) as f64 * 1e-9, c.join_ns.load(Relaxed) as f64 * 1e-9, c.end_ns.load(Relaxed) as f64 * 1e-9));
        if c.cpu_n.load(Relaxed) > 0 {
            v.push(format!("[experts multiplied on the host's {} threads: {}, {:.3} ms each]", cpu_threads(), c.cpu_n.load(Relaxed), c.cpu_ns.load(Relaxed) as f64 * 1e-6 / c.cpu_n.load(Relaxed) as f64));
        }
        v.push(format!("[read ahead: {} experts guessed and read for the next layer, {} of the {} off-card experts it needed were among them]", c.ahead.load(Relaxed),
                       c.ahead_used.load(Relaxed), c.ahead_wanted.load(Relaxed)));
        if self.pf {
            let sg = self.stage_t.lock().unwrap();
            v.push(format!("[one-token expert stages (fused kernels: gate+up+swiglu, down; VRAM group, then each copied expert with its copy wait), seconds in all: gu {:.3}, down {:.3}; copied gu {:.3}, down {:.3}; gu of the IQ1_M layers {:.3}]", sg[0], sg[1], sg[2], sg[3], sg[4]));
            let wt = self.wide_t.lock().unwrap();
            v.push(format!("[wide passes' expert products: {:.3} s dequantizing to half, {:.3} s in the half GEMM; experts by rows (<=4, <=8, <=16, <=32, more): {:?}]", wt.0, wt.1, self.wide_rows.lock().unwrap()));
            let lay = self.lay.lock().unwrap();
            let (n, secs) = *self.pf_tokens.lock().unwrap();
            for (name, tab) in [("one-token passes", &lay[0]), ("wider passes", &lay[1])] {
                v.push(format!("[profile, {name}{}: seconds by layer and category, each lap waits for the GPU]", if name.starts_with("one") { format!(" ({n} passes, {secs:.2} s)") } else { String::new() }));
                let mut head = String::from("layer");
                for c in CATS {
                    head += &format!(",{c}");
                }
                v.push(head);
                let mut tot = [0.0; NCAT];
                for (l, row) in tab.iter().enumerate().take(self.layers.len()) {
                    let mut line = format!("{l}");
                    for (i, x) in row.iter().enumerate() {
                        line += &format!(",{x:.4}");
                        tot[i] += x;
                    }
                    v.push(line);
                }
                let sum: f64 = tot.iter().sum();
                let mut line = String::from("total");
                for x in tot {
                    line += &format!(",{x:.3} ({:.0}%)", 100.0 * x / sum.max(1e-9));
                }
                v.push(line);
            }
        }
        v
    }

    /// The decode requests per expert since load blended into the profile at `path` (old weights halved)
    pub fn save_expert_profile(&self, path: &std::path::Path) -> std::io::Result<usize> {
        let mut prof: HashMap<(usize, usize), f64> = read_profile(path).unwrap_or_default();
        for v in prof.values_mut() {
            *v *= 0.5;
        }
        let mut n = 0;
        for l in 0..self.layers.len() {
            for x in 0..128 {
                let u = self.usage[l * 128 + x].load(Relaxed);
                if u > 0 {
                    *prof.entry((l, x)).or_insert(0.0) += u as f64;
                    n += 1;
                }
            }
        }
        if n == 0 {
            return Ok(0);
        }
        let mut v: Vec<_> = prof.into_iter().filter(|(_, w)| *w >= 0.5).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut out = String::from("# nextsycl expert profile: layer expert weight (decode requests, older halved each save)\n");
        for ((l, x), w) in &v {
            out += &format!("{l} {x} {w:.1}\n");
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, out)?;
        std::fs::rename(&tmp, path)?;
        Ok(v.len())
    }

    /// Profile lap: waits for the GPU and adds the time since `t` to layer `l`'s category `cat` (no-op unless NS_PROFILE=1)
    fn lap(&self, cd: &Card, l: usize, cat: usize, t: &mut Instant) {
        if self.pf {
            let _ = cd.gpu.sync();
            let w = self.cur_wide.load(Relaxed) as usize;
            self.lay.lock().unwrap()[w][l][cat] += t.elapsed().as_secs_f64();
            *t = Instant::now();
        }
    }

    // ---- kernels

    fn rms(&self, cd: &Card, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize, c: usize) -> Result<()> {
        // SAFETY: x, y hold rows * c floats and w c floats (the callers' sizes).
        let rc = unsafe { (self.k.rms_norm)(cd.gpu.raw(), x.fp(), w.fp(), y.fp(), rows as i64, c as i64, self.g.rms_eps as f32) };
        ffi::check(rc, "rms_norm")
    }

    fn add(&self, cd: &Card, y: &DevBuf, x: &DevBuf, n: usize) -> Result<()> {
        // SAFETY: both hold n floats.
        ffi::check(unsafe { (self.k.add)(cd.gpu.raw(), y.fp(), x.fp(), n as i64) }, "add")
    }

    /// y [t, rows] = x [t, cols] . W^T: the matrix dequantized to float32 a chunk of rows at a time
    fn matmul(&self, cd: &Card, w: &Mat, x: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        if x.floats() < t * w.cols || y.floats() < t * w.rows {
            return Err(e(format!("matmul {}x{}: buffers of {} and {} floats for {t} rows", w.rows, w.cols, x.floats(), y.floats())));
        }
        let raw = cd.gpu.raw();
        if w.ty == GType::F16 {
            // a half matrix (NS_MM31_IDX_HALF): the activations as half, the half GEMM
            let m = cd.ar().mark();
            let x16 = cd.ar().bytes(t * w.cols * 2)?;
            // SAFETY: sizes checked above; x16 holds t * cols halves, w rows * cols halves.
            unsafe {
                ffi::check((self.k.to_f16)(raw, x.fp(), x16.ptr().cast::<u16>(), (t * w.cols) as i64), "to_f16")?;
                ffi::check((self.k.gemm_f16)(raw, t as i64, w.rows as i64, w.cols as i64, x16.ptr().cast::<u16>().cast_const(), w.cols as i64, w.buf.ptr().cast::<u16>().cast_const(), y.fp(), w.rows as i64, 0), "gemm_f16")?;
            }
            cd.ar().rewind(m);
            return Ok(());
        }
        if w.ty == GType::F32 {
            // SAFETY: sizes checked above; w holds rows * cols floats (loaded from a shaped tensor).
            let rc = unsafe { (self.k.gemm)(raw, t as i64, w.rows as i64, w.cols as i64, x.fp(), w.cols as i64, w.buf.fp(), y.fp(), w.rows as i64, 0) };
            return ffi::check(rc, "gemm");
        }
        if t <= 8 && self.mmvq_ok(w.ty, w.cols) {
            // decode width: the products straight from the stored blocks
            let m = cd.ar().mark();
            let xq = self.quantize(cd, x, t, w.cols)?;
            self.mmvq_at(cd, w.ty, w.buf.ptr().cast::<u8>().cast_const(), &xq, w.cols, w.rows, t, y)?;
            cd.ar().rewind(m);
            return Ok(());
        }
        let row_bytes = w.ty.bytes(w.cols as u64).ok_or_else(|| e("row bytes"))? as usize;
        // a prompt pass: the matrix and the activations as half, the half GEMM (the experts' route; a fourth of the float one's time), NS_MM31_HALF_PROJ=0: float
        if let Some(f) = self.k.silo_one.as_ref().filter(|_| t > 8 && half_proj() && self.k.silo_moe.as_ref().is_some_and(|ms| {
            // SAFETY: plain query.
            unsafe { (ms.supported)(w.ty.code() as i32, w.cols as i64) != 0 }
        })) {
            let chunk = (48 << 20) / (w.cols * 2);
            let m = cd.ar().mark();
            let x16 = cd.ar().bytes(t * w.cols * 2)?;
            let tmp = cd.ar().bytes(chunk.min(w.rows) * w.cols * 2)?;
            // SAFETY: x holds t * cols floats, x16 as many halves.
            ffi::check(unsafe { (self.k.to_f16)(raw, x.fp(), x16.ptr().cast::<u16>(), (t * w.cols) as i64) }, "to_f16")?;
            let mut r0 = 0;
            while r0 < w.rows {
                let nr = chunk.min(w.rows - r0);
                // SAFETY: the byte range of rows [r0, r0 + nr) is inside w.buf; tmp holds nr * cols halves; y has the t * rows floats checked above.
                unsafe {
                    let src = w.buf.ptr().cast::<u8>().add(r0 * row_bytes).cast();
                    ffi::check((f.to_half)(raw, w.ty.code() as i32, src, (nr * w.cols) as i64, tmp.ptr().cast::<u16>()), "to_half")?;
                    ffi::check((self.k.gemm_f16)(raw, t as i64, nr as i64, w.cols as i64, x16.ptr().cast::<u16>().cast_const(), w.cols as i64, tmp.ptr().cast::<u16>().cast_const(), y.fp().add(r0), w.rows as i64, 0), "gemm_f16")?;
                }
                r0 += nr;
            }
            cd.ar().rewind(m);
            return Ok(());
        }
        let chunk = (24 << 20) / w.cols;
        let m = cd.ar().mark();
        let tmp = cd.ar().f32(chunk.min(w.rows) * w.cols)?;
        let mut r0 = 0;
        while r0 < w.rows {
            let nr = chunk.min(w.rows - r0);
            // SAFETY: the byte range [r0 * row_bytes, (r0 + nr) * row_bytes) is inside w.buf; tmp holds nr * cols floats;
            // y has the t * rows floats checked above.
            unsafe {
                let src = w.buf.ptr().cast::<u8>().add(r0 * row_bytes).cast();
                ffi::check((self.k.dequant)(raw, w.ty.code() as i32, src, nr * w.cols, tmp.fp()), "dequant")?;
                ffi::check((self.k.gemm)(raw, t as i64, nr as i64, w.cols as i64, x.fp(), w.cols as i64, tmp.fp(), y.fp().add(r0), w.rows as i64, 0), "gemm")?;
            }
            r0 += nr;
        }
        cd.ar().rewind(m);
        Ok(())
    }

    fn embed(&self, cd: &Card, tokens: &[u32]) -> Result<DevBuf> {
        let c = &self.embd;
        let row = c.ty.bytes(c.cols as u64).ok_or_else(|| e("embedding row"))? as usize;
        let t = self.file.tensor(&c.name).ok_or_else(|| e("token_embd missing"))?;
        let mut host = vec![0u8; tokens.len() * row];
        for (i, &tok) in tokens.iter().enumerate() {
            // a picture's position: token 0's row read, the picture's own row written over it below
            let tok = if crate::vision::is_image(tok) { 0 } else { tok };
            if tok as u64 >= self.g.n_vocab {
                return Err(e(format!("token {tok} outside the vocabulary of {}", self.g.n_vocab)));
            }
            self.file.read_into(t, tok as u64 * row as u64, &mut host[i * row..(i + 1) * row]).map_err(|x| e(x.0))?;
        }
        let raw = DevBuf::new(&cd.gpu, host.len())?;
        raw.write(0, &host)?;
        let x = DevBuf::f32(&cd.gpu, tokens.len() * c.cols)?;
        // SAFETY: raw holds tokens * row bytes = tokens * cols values of the type; x tokens * cols floats.
        let rc = unsafe { (self.k.dequant)(cd.gpu.raw(), c.ty.code() as i32, raw.ptr().cast_const(), tokens.len() * c.cols, x.fp()) };
        ffi::check(rc, "dequant (embedding)")?;
        if tokens.iter().any(|t| crate::vision::is_image(*t)) {
            self.vision.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_MM31_VISION)"))?.put(tokens, &x)?;
        }
        cd.gpu.sync()?;
        Ok(x)
    }

    /// The rows of the pictures among `tokens` not made yet, before the passes that read them: the tower on the last card,
    /// in its prompt arena (under the work lock, the prompt passes' arena taken)
    fn image_rows_for(&self, tokens: &[u32]) -> Result<()> {
        if !tokens.iter().any(|t| crate::vision::is_image(*t)) {
            return Ok(());
        }
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_MM31_VISION)"))?;
        let todo = vis.pending(tokens)?;
        if todo.is_empty() {
            return Ok(());
        }
        let _w = self.work.lock().unwrap();
        self.use_arena(8)?;
        let cd = self.cards.last().unwrap();
        for img in todo {
            vis.rows(&cd.gpu, cd.ar(), &img)?;
        }
        Ok(())
    }

    // ---- the layer

    #[allow(clippy::too_many_arguments)]
    fn attention(&self, cd: &Card, l: usize, ly: &Layer, s: &Session, xn: &DevBuf, t: usize, p0: usize, tap: Tap) -> Result<DevBuf> {
        let g = &self.g;
        let (h, kv, hd) = (g.n_head as usize, g.n_kv_head as usize, g.head_dim as usize);
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let mut tm = Instant::now();
        let q = a.f32(t * h * hd)?;
        let k = a.f32(t * kv * hd)?;
        let v = a.f32(t * kv * hd)?;
        // one token, the silo's fused launches: q, k, v at once, then the norms, RoPE and stores at once
        let one = self.one_fns(t).filter(|f| {
            let _ = f;
            self.mmvq_ok(ly.q.ty, ly.q.cols) && self.mmvq_ok(ly.k.ty, ly.k.cols) && self.mmvq_ok(ly.v.ty, ly.v.cols) && self.mmvq_ok(ly.o.ty, ly.o.cols)
                && ly.idx.as_ref().is_none_or(|ix| ix.q.ty == ix.k.ty && matches!(ix.q.ty, GType::F32 | GType::F16))
        });
        let mut iq_done: Option<DevBuf> = None;
        if let Some(f) = one {
            let (kc, vc) = (&s.k[l], &s.v[l]);
            let off = p0 * kv * hd;
            kc.bounds(off * 2, t * kv * hd * 2)?;
            if t == 1 {
                self.astamp(cd, 0);
            }
            self.q_products(cd, xn, t, &[(&ly.q, &q), (&ly.k, &k), (&ly.v, &v)])?;
            if t == 1 {
                self.astamp(cd, 1);
            }
            let n_rot = g.n_rot as i64;
            let (ih, il) = (g.indexer.n_head as usize, g.indexer.key_len as usize);
            let mut ip: Option<(DevBuf, DevBuf)> = None;
            if let (Some(ix), Some(ic)) = (&ly.idx, &s.ik[l]) {
                ic.bounds(p0 * il * 2, t * il * 2)?;
                let (iq, ik) = (a.f32(t * ih * il)?, a.f32(t * il)?);
                for r in 0..t {
                    // SAFETY: row r of xn, iq, ik; F32 matrices of their rows.
                    unsafe {
                        ffi::check((f.mv3)(raw, ix.q.ty.code() as i32, ix.q.buf.ptr().cast_const(), ix.k.buf.ptr().cast_const(), std::ptr::null(), xn.fp().cast_const().add(r * ix.q.cols), iq.fp().add(r * ih * il), ik.fp().add(r * il), std::ptr::null_mut(),
                                           ix.q.rows as i64, ix.k.rows as i64, 0, ix.q.cols as i64), "indexer q k")?;
                    }
                }
                ip = Some((iq, ik));
            }
            if t == 1 {
                self.astamp(cd, 2);
            }
            for r in 0..t {
                let pos = p0 + r;
                // SAFETY: row r of each; the stores at position pos are inside the caches (checked above).
                unsafe {
                    let (qr, kr, vr) = (q.fp().add(r * h * hd), k.fp().add(r * kv * hd), v.fp().add(r * kv * hd));
                    let (kp, vp) = (kc.ptr().cast::<u16>().add(pos * kv * hd), vc.ptr().cast::<u16>().add(pos * kv * hd));
                    match (&ly.idx, &s.ik[l], &ip) {
                        (Some(ix), Some(ic), Some((iq, ik))) => {
                            ffi::check((f.post)(raw, qr, kr, vr.cast_const(), iq.fp().add(r * ih * il), ik.fp().add(r * il), ly.qn.fp().cast_const(), ly.kn.fp().cast_const(), ix.qn.fp().cast_const(), ix.kn.fp().cast_const(),
                                                kp, vp, ic.ptr().cast::<u16>().add(pos * il), h as i64, kv as i64, ih as i64, hd as i64, n_rot, pos as i64, g.rope_base as f32, g.rms_eps as f32), "attn post")?;
                        }
                        _ => ffi::check((f.post)(raw, qr, kr, vr.cast_const(), std::ptr::null_mut(), std::ptr::null_mut(), ly.qn.fp().cast_const(), ly.kn.fp().cast_const(), std::ptr::null(), std::ptr::null(),
                                                 kp, vp, std::ptr::null_mut(), h as i64, kv as i64, 0, hd as i64, n_rot, pos as i64, g.rope_base as f32, g.rms_eps as f32), "attn post")?,
                    }
                }
            }
            if t == 1 {
                self.astamp(cd, 3);
            }
            if let Some((iq, _)) = ip {
                iq_done = Some(iq);
            }
        }
        let n_rot = g.n_rot as i64;
        let (kc, vc) = (&s.k[l], &s.v[l]);
        if one.is_none() {
        self.matmul(cd, &ly.q, xn, t, &q)?;
        self.matmul(cd, &ly.k, xn, t, &k)?;
        self.matmul(cd, &ly.v, xn, t, &v)?;
        self.rms(cd, &q, &ly.qn, &q, t * h, hd)?;
        self.rms(cd, &k, &ly.kn, &k, t * kv, hd)?;
        tap(&format!("Qcur_normed-{l}"), &q)?;
        tap(&format!("Kcur_normed-{l}"), &k)?;
        // SAFETY: q and k hold the rows the extents name.
        unsafe {
            ffi::check((self.k.rope)(raw, q.fp(), t as i64, h as i64, (h * hd) as i64, hd as i64, n_rot, p0 as i64, g.rope_base as f32), "rope q")?;
            ffi::check((self.k.rope)(raw, k.fp(), t as i64, kv as i64, (kv * hd) as i64, hd as i64, n_rot, p0 as i64, g.rope_base as f32), "rope k")?;
        }
        tap(&format!("Qcur-{l}"), &q)?;
        tap(&format!("Kcur-{l}"), &k)?;
        // the caches, fp16
        let off = p0 * kv * hd;
        kc.bounds(off * 2, t * kv * hd * 2)?;
        // SAFETY: the destination ranges are inside the caches (checked above for k; v has the same extent).
        unsafe {
            ffi::check((self.k.to_f16)(raw, k.fp(), kc.ptr().cast::<u16>().add(off), (t * kv * hd) as i64), "cache k")?;
            ffi::check((self.k.to_f16)(raw, v.fp(), vc.ptr().cast::<u16>().add(off), (t * kv * hd) as i64), "cache v")?;
        }
        }
        self.lap(cd, l, 0, &mut tm);
        let out = a.f32(t * h * hd)?;
        let n_pos = p0 + t;
        let scale = 1.0 / (hd as f32).sqrt();
        match (&ly.idx, &s.ik[l]) {
            (Some(ix), Some(ic)) => {
                let (ih, il) = (g.indexer.n_head as usize, g.indexer.key_len as usize);
                let iq = match iq_done {
                    Some(b) => b,
                    None => {
                        let iq = a.f32(t * ih * il)?;
                        let ik = a.f32(t * il)?;
                        self.matmul(cd, &ix.q, xn, t, &iq)?;
                        self.matmul(cd, &ix.k, xn, t, &ik)?;
                        self.rms(cd, &iq, &ix.qn, &iq, t * ih, il)?;
                        self.rms(cd, &ik, &ix.kn, &ik, t, il)?;
                        // SAFETY: iq, ik hold the rows named; the cache range is checked just before the conversion.
                        unsafe {
                            ffi::check((self.k.rope)(raw, iq.fp(), t as i64, ih as i64, (ih * il) as i64, il as i64, n_rot, p0 as i64, g.rope_base as f32), "rope iq")?;
                            ffi::check((self.k.rope)(raw, ik.fp(), t as i64, 1, il as i64, il as i64, n_rot, p0 as i64, g.rope_base as f32), "rope ik")?;
                            ic.bounds(p0 * il * 2, t * il * 2)?;
                            ffi::check((self.k.to_f16)(raw, ik.fp(), ic.ptr().cast::<u16>().add(p0 * il), (t * il) as i64), "cache ik")?;
                        }
                        iq
                    }
                };
                let blk = g.indexer.block_size as usize;
                let nblk = n_pos.div_ceil(blk);
                let kk = (g.indexer.top_k as usize).min(nblk);
                let bs = a.f32(t * ih * nblk)?;
                let sel = a.bytes(t * ih * kk * 4)?;
                // SAFETY: bs holds t * ih * nblk floats, sel t * ih * kk ints, ic the keys of n_pos positions.
                unsafe {
                    ffi::check((self.k.idx_scores)(raw, iq.fp(), ic.ptr().cast::<u16>().cast_const(), bs.fp(), t as i64, ih as i64, nblk as i64, p0 as i64,
                                                   g.indexer.local_blocks as i64), "idx_scores")?;
                    tap(&format!("msa_bs-{l}"), &bs)?;
                    if t == 1 {
                        self.astamp(cd, 4);
                    }
                    ffi::check((self.k.idx_topk)(raw, bs.fp(), sel.ptr().cast::<i32>(), t as i64, ih as i64, nblk as i64, kk as i64), "idx_topk")?;
                    self.lap(cd, l, 1, &mut tm);
                    if t == 1 {
                        self.astamp(cd, 5);
                    }
                    match self.k.silo_attend_split {
                        Some(f) if t < 8 && h == kv * 16 && hd == 128 && !no_split() => {
                            let s = (kk * 128).div_ceil(128);
                            let part = a.f32(t * kv * s * 16 * 130)?;
                            ffi::check(f(raw, q.fp(), kc.ptr().cast::<u16>().cast_const(), vc.ptr().cast::<u16>().cast_const(), sel.ptr().cast::<i32>().cast_const(), kk as i64,
                                         out.fp(), t as i64, h as i64, kv as i64, p0 as i64, scale, s as i64, part.fp()), "attend split")?;
                        }
                        _ => ffi::check((self.attend_fn(t, h, kv, hd))(raw, q.fp(), kc.ptr().cast::<u16>().cast_const(), vc.ptr().cast::<u16>().cast_const(), sel.ptr().cast::<i32>().cast_const(),
                                                   kk as i64, out.fp(), t as i64, h as i64, kv as i64, p0 as i64, scale), "attend")?,
                    }
                }
            }
            _ => {
                // SAFETY: caches hold n_pos positions; out t * h * hd floats.
                unsafe {
                    match self.k.silo_attend_split {
                        Some(f) if t < 8 && h == kv * 16 && hd == 128 && !no_split() => {
                            let s = (p0 + t).div_ceil(128);
                            let part = a.f32(t * kv * s * 16 * 130)?;
                            ffi::check(f(raw, q.fp(), kc.ptr().cast::<u16>().cast_const(), vc.ptr().cast::<u16>().cast_const(), std::ptr::null(), 0, out.fp(), t as i64, h as i64,
                                         kv as i64, p0 as i64, scale, s as i64, part.fp()), "attend split")?;
                        }
                        _ => ffi::check((self.attend_fn(t, h, kv, hd))(raw, q.fp(), kc.ptr().cast::<u16>().cast_const(), vc.ptr().cast::<u16>().cast_const(), std::ptr::null(), 0, out.fp(),
                                                   t as i64, h as i64, kv as i64, p0 as i64, scale), "attend")?,
                    }
                }
            }
        }
        self.lap(cd, l, 2, &mut tm);
        if t == 1 {
            self.astamp(cd, 6);
        }
        tap(&format!("kqv_out-{l}"), &out)?;
        let o = a.f32(t * g.n_embd as usize)?;
        match one {
            Some(_) => {
                self.q_products(cd, &out, t, &[(&ly.o, &o)])?;
                if t == 1 {
                    self.astamp(cd, 7);
                }
            }
            None => self.matmul(cd, &ly.o, &out, t, &o)?,
        }
        self.lap(cd, l, 0, &mut tm);
        Ok(o)
    }

    /// One token's products of matrices with one activation `x`, quantized once to Q8_1 (the silo's tuned kernels, the shared one for a type they do not take)
    fn q_products(&self, cd: &Card, x: &DevBuf, t: usize, mats: &[(&Mat, &DevBuf)]) -> Result<()> {
        let cols = mats[0].0.cols;
        let m = cd.ar().mark();
        // SAFETY: plain size queries.
        let nq = unsafe { (self.k.q8_1_bytes)(cols as i64, t as i64) };
        let q8 = cd.ar().bytes(nq)?;
        match &self.k.silo_q {
            Some(f) => {
                // SAFETY: plain size query.
                let ns = unsafe { (f.split_bytes)(cols as i64, t as i64) };
                let xs = cd.ar().bytes(ns)?;
                // SAFETY: x holds cols floats; q8 and xs their sizes above; each y its matrix's rows.
                unsafe {
                    ffi::check((f.quantize)(cd.gpu.raw(), x.fp().cast_const(), q8.ptr(), xs.ptr(), cols as i64, t as i64), "quantize")?;
                    for (w, y) in mats {
                        if (f.supported)(w.ty.code() as i32, w.cols as i64) != 0 {
                            ffi::check((f.mmvq)(cd.gpu.raw(), w.ty.code() as i32, w.buf.ptr().cast_const(), q8.ptr().cast_const(), xs.ptr().cast_const(), y.fp(), w.cols as i64, w.rows as i64, t as i64), "mmvq")?;
                        } else {
                            self.mmvq_at(cd, w.ty, w.buf.ptr().cast::<u8>().cast_const(), &q8, w.cols, w.rows, t, y)?;
                        }
                    }
                }
            }
            None => {
                // SAFETY: x holds cols floats, q8 the blocks.
                ffi::check(unsafe { (self.k.quantize_q8_1)(cd.gpu.raw(), x.fp(), q8.ptr(), cols as i64, t as i64) }, "quantize_q8_1")?;
                for (w, y) in mats {
                    self.mmvq_at(cd, w.ty, w.buf.ptr().cast::<u8>().cast_const(), &q8, w.cols, w.rows, t, y)?;
                }
            }
        }
        cd.ar().rewind(m);
        Ok(())
    }

    /// The shared expert of one token: gate and up on Q8_1 activations, SwiGLU, down on Q8_1 (444 GB/s on Q6_K against the float product's 76 then, 350 now)
    fn shared_fused(&self, cd: &Card, m: &Moe, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let (a, c) = (cd.ar(), self.g.n_embd as usize);
        let fe = m.shared.gate.rows;
        let h = a.f32(t * fe)?;
        let hu = a.f32(t * fe)?;
        let o = a.f32(t * c)?;
        self.q_products(cd, x, t, &[(&m.shared.gate, &h), (&m.shared.up, &hu)])?;
        // SAFETY: h, hu hold t * fe floats.
        ffi::check(unsafe { (self.k.swiglu_oai)(cd.gpu.raw(), h.fp(), hu.fp(), h.fp(), (t * fe) as i64, 1.702, 7.0) }, "swiglu_oai")?;
        self.q_products(cd, &h, t, &[(&m.shared.down, &o)])?;
        Ok(o)
    }

    /// The silo's fused steps of a one-token pass (NS_MM31_FUSE1=0: the separate launches)
    fn one_fns(&self, t: usize) -> Option<&ffi::OneFns> {
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if t >= 8 || *OFF.get_or_init(|| std::env::var("NS_MM31_FUSE1").is_ok_and(|v| v == "0")) || self.k.silo_moe.is_none() {
            return None;
        }
        self.k.silo_one.as_ref()
    }

    /// The scratch and places a pass of `t` rows wants: prompt passes the big arena (the extra places dropped and their slab freed first), decode the small one and, with the big
    /// one freed, its VRAM as empty expert places in every layer of the card. NS_MM31_EXTRA=0: the big arena stays.
    fn use_arena(&self, t: usize) -> Result<()> {
        let keep_big = std::env::var("NS_MM31_EXTRA").is_ok_and(|v| v == "0");
        for cd in &self.cards {
            let mut big = cd.arena_big.lock().unwrap();
            if t >= 8 || keep_big {
                if big.is_none() {
                    // the extra places first: what they hold is in the file
                    let mut ex = cd.extra.lock().unwrap();
                    if ex.is_some() {
                        // the copies still reading or writing the slab: the compute queue waits for them, the host for the queue
                        for cm in &cd.cache {
                            let c = cm.lock().unwrap();
                            for sl in c.slots.iter().filter(|sl| sl.ready >= 0) {
                                ffi::await_ticket(cd.gpu.raw(), sl.ready)?;
                            }
                        }
                        cd.gpu.sync()?;
                    }
                    if let Some((_slab, base)) = ex.take() {
                        for (li, n) in base.iter().enumerate() {
                            let mut c = cd.cache[li].lock().unwrap();
                            for i in *n..c.slots.len() {
                                if let Some(o) = c.slots[i].occ {
                                    c.of[o] = None;
                                }
                            }
                            c.slots.truncate(*n);
                        }
                    }
                    *big = Some(Box::new(Arena::new(&cd.gpu, cd.arena_bytes)?));
                }
                let bp: *const Arena = &**big.as_ref().unwrap();
                cd.cur_arena.store(bp as *mut Arena, Relaxed);
            } else if big.is_some() || (cd.extra.lock().unwrap().is_none() && !keep_big) {
                cd.gpu.sync()?;
                cd.cur_arena.store(&*cd.arena_small as *const Arena as *mut Arena, Relaxed);
                *big = None;
                // the slab in places, the same share a layer as the kept ones
                let mut ex = cd.extra.lock().unwrap();
                if ex.is_none() {
                    let per_layer: Vec<usize> = cd.layers.clone().map(|l| if let Ffn::Moe(m) = &self.layers[l].ffn { m.layout().2.next_multiple_of(256) } else { 0 }).collect();
                    let moe = per_layer.iter().filter(|b| **b > 0).count().max(1);
                    let bytes = cd.arena_bytes.saturating_sub(DECODE_ARENA);
                    let mut used = 0usize;
                    let mut base = Vec::with_capacity(per_layer.len());
                    let mut each = vec![0usize; per_layer.len()];
                    for (li, b) in per_layer.iter().enumerate() {
                        if let Some(n) = (bytes / moe).checked_div(*b) {
                            each[li] = n;
                            used += n * *b;
                        }
                    }
                    if used > 0 {
                        let slab = DevBuf::new(&cd.gpu, used)?;
                        let mut at = 0usize;
                        for (li, b) in per_layer.iter().enumerate() {
                            let Some(cm) = cd.cache.get(li) else { continue };
                            let mut c = cm.lock().unwrap();
                            base.push(c.slots.len());
                            for _ in 0..each[li] {
                                let buf = slab.view(at, *b)?;
                                c.slots.push(CSlot { buf, vram: true, occ: None, stamp: 0, ready: -1 });
                                at += *b;
                            }
                        }
                        *ex = Some((slab, base));
                    }
                }
            }
        }
        Ok(())
    }

    /// The attention kernel for `t` query rows: the silo's for a prompt pass (its tile loop needs rows to share), else the shared one
    fn attend_fn(&self, t: usize, h: usize, kv: usize, hd: usize) -> ffi::AttendFn {
        match self.k.silo_attend {
            Some(f) if t >= 8 && h == kv * 16 && hd == 128 => f,
            _ => self.k.attend,
        }
    }

    fn dense(&self, cd: &Card, d: &Dense, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let a = cd.ar();
        let f = d.gate.rows;
        let gt = a.f32(t * f)?;
        let up = a.f32(t * f)?;
        self.matmul(cd, &d.gate, x, t, &gt)?;
        self.matmul(cd, &d.up, x, t, &up)?;
        // SAFETY: gt, up hold t * f floats.
        ffi::check(unsafe { (self.k.swiglu_oai)(cd.gpu.raw(), gt.fp(), up.fp(), gt.fp(), (t * f) as i64, 1.702, 7.0) }, "swiglu_oai")?;
        let out = a.f32(t * d.down.rows)?;
        self.matmul(cd, &d.down, &gt, t, &out)?;
        Ok(out)
    }

    /// The one-token form of `expert_compute`: the activation quantized once for the layer (`xq`), the expert's weight and rank
    /// read by the kernel from `meta` (ids, weights and ranks of the layer's picks, one upload), so an expert is five launches
    #[allow(clippy::too_many_arguments)]
    fn expert_compute1(&self, cd: &Card, m: &Moe, base: *const u8, xq: &DevBuf, ys: &DevBuf, plane: usize, meta: &DevBuf, used: usize, rank: usize) -> Result<()> {
        let c = self.g.n_embd as usize;
        let fe = m.gate.rows;
        let (off_up, off_down, _) = m.layout();
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let mk = a.mark();
        let gt = a.f32(fe)?;
        let up = a.f32(fe)?;
        let eo = a.f32(c)?;
        let mut tt = Instant::now();
        let mut lapx = |i: usize| {
            if self.pf && self.stage_ok.load(Relaxed) {
                let _ = cd.gpu.sync();
                self.stage_t.lock().unwrap()[i] += tt.elapsed().as_secs_f64();
                tt = Instant::now();
            }
        };
        self.mmvq_at(cd, m.gate.ty, base, xq, c, fe, 1, &gt)?;
        lapx(0);
        // SAFETY: base + off_up is inside the slot (total bytes).
        self.mmvq_at(cd, m.up.ty, unsafe { base.add(off_up) }, xq, c, fe, 1, &up)?;
        lapx(1);
        // SAFETY: gt, up hold fe floats.
        ffi::check(unsafe { (self.k.swiglu_oai)(raw, gt.fp(), up.fp(), gt.fp(), fe as i64, 1.702, 7.0) }, "swiglu_oai")?;
        let hq = self.quantize(cd, &gt, 1, fe)?;
        lapx(2);
        // SAFETY: base + off_down is inside the slot.
        self.mmvq_at(cd, m.down.ty, unsafe { base.add(off_down) }, &hq, fe, c, 1, &eo)?;
        lapx(3);
        // meta: `used` ids (all 0), `used` weights, `used` ranks; this pick's entry of each
        // SAFETY: the three arrays hold `used` entries each and rank < used; ys holds `used` planes.
        unsafe {
            let p = meta.ptr().cast::<u8>();
            let (ids, ws, rks) = (p.cast::<i32>().cast_const(), p.add(used * 4).cast::<f32>().cast_const(), p.add(used * 8).cast::<i32>().cast_const());
            ffi::check((self.k.scatter_rank)(raw, ys.fp(), eo.fp(), ids, ws.add(rank), rks.add(rank), 1, c as i64, plane as i64), "scatter_rank")?;
        }
        lapx(4);
        a.rewind(mk);
        Ok(())
    }

    /// `dense` for one token whose activation is already quantized (`xq`): the gate and up products straight from it
    fn dense_q(&self, cd: &Card, d: &Dense, x: &DevBuf, xq: &DevBuf) -> Result<DevBuf> {
        let a = cd.ar();
        let f = d.gate.rows;
        let gt = a.f32(f)?;
        let up = a.f32(f)?;
        let c = d.gate.cols;
        self.mmvq_at(cd, d.gate.ty, d.gate.buf.ptr().cast::<u8>().cast_const(), xq, c, f, 1, &gt)?;
        self.mmvq_at(cd, d.up.ty, d.up.buf.ptr().cast::<u8>().cast_const(), xq, c, f, 1, &up)?;
        let _ = x;
        // SAFETY: gt, up hold f floats.
        ffi::check(unsafe { (self.k.swiglu_oai)(cd.gpu.raw(), gt.fp(), up.fp(), gt.fp(), f as i64, 1.702, 7.0) }, "swiglu_oai")?;
        let out = a.f32(d.down.rows)?;
        self.matmul(cd, &d.down, &gt, 1, &out)?;
        Ok(out)
    }

    /// One expert's three products for the `list` of (token, weight), added into `y` (queued on the card; no wait)
    #[allow(clippy::too_many_arguments)]
    fn expert_compute(&self, cd: &Card, m: &Moe, base: *const u8, x: &DevBuf, ys: &DevBuf, plane: usize, list: &[(i32, f32, i32)]) -> Result<()> {
        let c = self.g.n_embd as usize;
        let fe = m.gate.rows;
        let (off_up, off_down, _) = m.layout();
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let n = list.len();
        let mk = a.mark();
        let idx: Vec<u8> = list.iter().flat_map(|(i, _, _)| i.to_le_bytes()).collect();
        let wv: Vec<u8> = list.iter().flat_map(|(_, w, _)| w.to_le_bytes()).collect();
        let rk: Vec<u8> = list.iter().flat_map(|(_, _, r)| r.to_le_bytes()).collect();
        // before the products: the same uploads between the GEMM and the scatter cost a prompt pass 15% (docs/ports/minimax-m31.md)
        let ib = a.bytes(idx.len())?;
        ib.write_async(0, &idx)?;
        let wb = a.bytes(wv.len())?;
        wb.write_async(0, &wv)?;
        let rb = a.bytes(rk.len())?;
        rb.write_async(0, &rk)?;
        let eo = a.f32(n * c)?;
        let mmvq = n <= 8 && [&m.gate, &m.up, &m.down].iter().all(|w| self.mmvq_ok(w.ty, w.cols));
        let gt = a.f32(n * fe)?;
        if mmvq {
            // decode width: the products straight from the stored blocks against Q8_1 activations
            let xe = a.f32(n * c)?;
            // SAFETY: x holds t rows of c floats, the indices are tokens < t; xe holds n * c floats.
            ffi::check(unsafe { (self.k.gather)(raw, x.fp(), ib.ptr().cast::<i32>().cast_const(), xe.fp(), n as i64, c as i64) }, "gather")?;
            let xq = self.quantize(cd, &xe, n, c)?;
            let up = a.f32(n * fe)?;
            self.mmvq_at(cd, m.gate.ty, base, &xq, c, fe, n, &gt)?;
            // SAFETY: base + off_up is inside the slot (total bytes).
            self.mmvq_at(cd, m.up.ty, unsafe { base.add(off_up) }, &xq, c, fe, n, &up)?;
            // SAFETY: gt, up hold n * fe floats.
            ffi::check(unsafe { (self.k.swiglu_oai)(raw, gt.fp(), up.fp(), gt.fp(), (n * fe) as i64, 1.702, 7.0) }, "swiglu_oai")?;
            let hq = self.quantize(cd, &gt, n, fe)?;
            // SAFETY: base + off_down is inside the slot.
            self.mmvq_at(cd, m.down.ty, unsafe { base.add(off_down) }, &hq, fe, c, n, &eo)?;
        } else {
            let xe = a.bytes(n * c * 2)?;
            // SAFETY: x holds t rows of c floats and the indices are tokens < t; xe holds n * c halves.
            ffi::check(unsafe { (self.k.gather_f16)(raw, x.fp(), ib.ptr().cast::<i32>().cast_const(), xe.ptr().cast::<u16>(), n as i64, c as i64) }, "gather_f16")?;
            let up = a.f32(n * fe)?;
            self.half_product(cd, &m.gate, base, &xe, n, &gt)?;
            // SAFETY: inside the slot.
            self.half_product(cd, &m.up, unsafe { base.add(off_up) }, &xe, n, &up)?;
            // SAFETY: gt, up hold n * fe floats.
            ffi::check(unsafe { (self.k.swiglu_oai)(raw, gt.fp(), up.fp(), gt.fp(), (n * fe) as i64, 1.702, 7.0) }, "swiglu_oai")?;
            let h16 = a.bytes(n * fe * 2)?;
            // SAFETY: gt holds n * fe floats, h16 n * fe halves.
            ffi::check(unsafe { (self.k.to_f16)(raw, gt.fp(), h16.ptr().cast::<u16>(), (n * fe) as i64) }, "to_f16")?;
            // SAFETY: inside the slot.
            self.half_product(cd, &m.down, unsafe { base.add(off_down) }, &h16, n, &eo)?;
        }
        // SAFETY: ys holds `used` planes of t rows of c floats; eo n rows; idx, w and rank n entries, ranks below `used`.
        ffi::check(unsafe { (self.k.scatter_rank)(raw, ys.fp(), eo.fp(), ib.ptr().cast::<i32>().cast_const(), wb.fp(), rb.ptr().cast::<i32>().cast_const(), n as i64, c as i64, plane as i64) },
                   "scatter_rank")?;
        // the queue is in order: the scratch is free for the next expert's kernels
        a.rewind(mk);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn moe(&self, cd: &Card, l: usize, m: &Moe, x: &DevBuf, att: &DevBuf, nx: Option<&DevBuf>, t: usize, tap: Tap) -> Result<DevBuf> {
        let g = &self.g;
        let (ne, used, c) = (g.n_expert as usize, g.n_expert_used as usize, g.n_embd as usize);
        let a = cd.ar();
        let mut tm = Instant::now();
        // one token, with the doorbell: the router writes to pinned host memory and rings; the shared expert is queued behind it, so the GPU works through the host's routing
        let bell_on = t == 1 && bell() && self.one_fns(t).is_some();
        let logits = if bell_on { cd.bell.device_view(64, ne * 4)? } else { a.f32(t * ne)? };
        // NS_MM31_CPU_EXPERTS: the activation into pinned memory before the router, so it is there when the bell rings
        let cpu_here = t == 1 && bell_on && self.cpu_pool.is_some() && m.gate.ty == m.up.ty && crate::cpu::supported(m.gate.ty.code() as i32, m.down.ty.code() as i32);
        if cpu_here {
            let (one, io) = (self.one_fns(t).unwrap(), cd.cpu_io.as_ref().unwrap().device_view(0, c * 4)?);
            // SAFETY: x and the pinned buffer hold c floats.
            ffi::check(unsafe { (one.kcopy)(cd.gpu.raw(), io.ptr().cast::<u32>(), x.fp().cast::<u32>().cast_const(), c as i64) }, "kcopy")?;
        }
        let f1 = self.one_fns(t).filter(|_| {
            // SAFETY: plain queries.
            unsafe { self.k.silo_moe.as_ref().is_some_and(|f| (f.supported)(m.router.ty.code() as i32, c as i64) != 0) }
        });
        match f1 {
            // SAFETY: x holds cols floats, logits rows.
            Some(f) => unsafe {
                for r in 0..t {
                    ffi::check((f.mv3)(cd.gpu.raw(), m.router.ty.code() as i32, m.router.buf.ptr().cast_const(), std::ptr::null(), std::ptr::null(), x.fp().cast_const().add(r * c), logits.fp().add(r * ne), std::ptr::null_mut(), std::ptr::null_mut(), m.router.rows as i64, 0, 0, c as i64), "router")?;
                }
            },
            None => self.matmul(cd, &m.router, x, t, &logits)?,
        }
        let mut sh_early: Option<DevBuf> = None;
        let lg_bell: Option<Vec<f32>> = if bell_on {
            let f = self.one_fns(t).unwrap();
            let seq = cd.bell_seq.fetch_add(1, Relaxed) + 1;
            let flag = cd.bell.device_view(0, 64)?.ptr().cast::<u32>();
            // SAFETY: flag points at the card's pinned bell, which lives as long as the card.
            ffi::check(unsafe { (f.doorbell)(cd.gpu.raw(), flag, seq) }, "doorbell")?;
            self.stamp(cd, 2);
            sh_early = Some(self.shared_fused(cd, m, x, 1)?);
            let t0 = Instant::now();
            // SAFETY: the kernel writes the word with system scope; a bound of 10 s, then the queue is drained (a lost ring must not spin forever).
            let af = unsafe { &*flag.cast::<std::sync::atomic::AtomicU32>() };
            let mut spins = 0u64;
            while af.load(std::sync::atomic::Ordering::Acquire) != seq {
                std::hint::spin_loop();
                spins += 1;
                if spins & 0xfff == 0 && t0.elapsed().as_secs() >= 10 {
                    cd.gpu.sync()?;
                    break;
                }
            }
            // SAFETY: ne floats at offset 64 of the bell, written before it rang.
            let v = unsafe { std::slice::from_raw_parts(cd.bell.device_view(64, ne * 4)?.ptr().cast::<f32>(), ne) }.to_vec();
            self.counts.rb_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            *self.route_t0.lock().unwrap() = Some(Instant::now());
            Some(v)
        } else {
            None
        };
        tap(&format!("ffn_moe_logits-{l}"), &logits)?;
        let lg = match lg_bell {
            Some(v) => v,
            None => {
                if t == 1 {
                    self.stamp(cd, 2);
                }
                let tw0 = Instant::now();
                let v = logits.to_f32()?;
                if t == 1 {
                    self.counts.rb_ns.fetch_add(tw0.elapsed().as_nanos() as u64, Relaxed);
                }
                v
            }
        };
        // the stream after this layer's attention: the guesses of the next layers' routing (no GPU time, one more read)
        if let (Some(gs), true) = (&self.guesser, t == 1 && l + 1 < self.layers.len()) {
            gs.post(l, att.to_f32()?);
        }
        // routing on the host: sigmoid probabilities, the bias added to choose, the chosen probabilities renormalized and scaled
        let mut per: Vec<Vec<(i32, f32, i32)>> = vec![Vec::new(); ne];
        let mut wts = Vec::with_capacity(t * used);
        for tok in 0..t {
            let probs: Vec<f32> = lg[tok * ne..(tok + 1) * ne].iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&i, &j| (probs[j] + m.bias[j]).total_cmp(&(probs[i] + m.bias[i])).then(i.cmp(&j)));
            let pick = &order[..used];
            let mut sum: f32 = pick.iter().map(|&i| probs[i]).sum();
            if g.expert_norm {
                sum = sum.max(6.103_515_6e-5);
            } else {
                sum = 1.0;
            }
            for (r, &i) in pick.iter().enumerate() {
                let w = probs[i] / sum * g.expert_scale;
                wts.push(w);
                per[i].push((tok as i32, w, r as i32));
            }
        }
        if t == 1 {
            trace_route(l, &per);
        }
        if t > 1 {
            let wbuf = DevBuf::from_f32(&cd.gpu, &wts)?;
            tap(&format!("ffn_moe_weights_scaled-{l}"), &wbuf)?;
        }
        self.lap(cd, l, 3, &mut tm);
        // one plane a rank: every (rank, token) row is written by exactly one expert, and summed in rank order below
        let plane = t * c;
        let ys = a.f32(used * plane)?;
        let li = l - cd.layers.start;
        let need: Vec<usize> = (0..ne).filter(|&i| !per[i].is_empty()).collect();
        if self.pf && t > 8 {
            let mut wr = self.wide_rows.lock().unwrap();
            for &i in &need {
                let n = per[i].len();
                wr[if n <= 4 { 0 } else if n <= 8 { 1 } else if n <= 16 { 2 } else if n <= 32 { 3 } else { 4 }] += 1;
            }
        }
        let (mut hot, mut miss): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let mut cache = cd.cache[li].lock().unwrap();
        let xprev: Vec<i64> = std::mem::take(&mut *cd.xdeps.lock().unwrap());
        for &ex in &need {
            match cache.of[ex] {
                Some(si) => {
                    hot.push(ex);
                    let ctr = if cache.slots[si].vram { &self.counts.vram } else { &self.counts.pinned };
                    ctr.fetch_add(1, Relaxed);
                }
                None => miss.push(ex),
            }
            if t <= 8 {
                self.usage[l * 128 + ex].fetch_add(1, Relaxed);
            } else if profile_prompts() {
                // NS_MM31_PROFILE_PROMPTS=1: a prompt pass's tokens counted too, each token routed here (a profile of
                // prompts - the vision card's, of pictures)
                self.usage[l * 128 + ex].fetch_add(per[ex].len() as u64, Relaxed);
            }
        }
        self.counts.file.fetch_add(miss.len() as u64, Relaxed);
        if t == 1 {
            let ci = self.owner[l].min(1);
            let cu = &self.counts.card_uses[ci];
            cu[2].fetch_add(miss.len() as u64, Relaxed);
            for &ex in &hot {
                let v = cache.slots[cache.of[ex].unwrap()].vram;
                cu[if v { 0 } else { 1 }].fetch_add(1, Relaxed);
            }
        }
        // experts of this layer read ahead during the one before: taken from the table; the rest wait for their wave
        let mut pre: Vec<(usize, usize, Reads)> = Vec::new();
        {
            let mut pfs = cd.pfs.lock().unwrap();
            let wanted = miss.len();
            miss.retain(|&ex| match pfs.map.remove(&(l, ex)) {
                Some((slot_i, hs)) => {
                    pre.push((ex, slot_i, hs));
                    false
                }
                None => true,
            });
            self.counts.ahead_wanted.fetch_add(wanted as u64, Relaxed);
            self.counts.ahead_used.fetch_add(pre.len() as u64, Relaxed);
        }
        if let (Some(gs), 1) = (&self.guesser, t) {
            self.guess_ahead(l, gs.take())?;
        }
        // one token: the activation quantized once for the shared expert and every pick, the picks' ids / weights / ranks in one upload
        let fused_sh = self.one_fns(t).is_some() && !no_fused() && self.mmvq_ok(m.shared.gate.ty, c) && self.mmvq_ok(m.shared.up.ty, c) && self.k.silo_moe.as_ref().is_some_and(|f| {
            // SAFETY: plain queries.
            unsafe { (f.supported)(m.shared.down.ty.code() as i32, m.shared.gate.rows as i64) != 0 }
        });
        let one = if !fused_sh && t == 1 && [&m.gate, &m.up, &m.down].iter().all(|w| self.mmvq_ok(w.ty, w.cols)) && self.mmvq_ok(m.shared.gate.ty, m.shared.gate.cols)
            && self.mmvq_ok(m.shared.up.ty, m.shared.up.cols) {
            let xq = self.quantize(cd, x, 1, c)?;
            let meta = a.bytes(used * 12)?;
            let mut mb = Vec::with_capacity(used * 12);
            mb.extend(std::iter::repeat_n(0i32, used).flat_map(|v| v.to_le_bytes()));
            mb.extend(wts.iter().flat_map(|w| w.to_le_bytes()));
            mb.extend((0..used as i32).flat_map(|r| r.to_le_bytes()));
            meta.write_async(0, &mb)?;
            Some((xq, meta))
        } else {
            None
        };
        let run = |base: *const u8, ex: usize| -> Result<()> {
            match &one {
                Some((xq, meta)) => self.expert_compute1(cd, m, base, xq, &ys, plane, meta, used, per[ex][0].2 as usize),
                None => self.expert_compute(cd, m, base, x, &ys, plane, &per[ex]),
            }
        };
        let slot = cd.slot;
        let total = m.layout().2;
        let mut used_slots: Vec<usize> = Vec::new();
        // the staging ring: wave k reads into slots [(k % 2) * WAVE, +WAVE)
        let ring = cd.stage.device_view(0, cd.stage.len)?;
        let waves: Vec<&[usize]> = miss.chunks(WAVE).collect();
        let issue = |k: usize| -> Reads {
            let mut hs = Reads::new();
            for (j, &ex) in waves[k].iter().enumerate() {
                // SAFETY: the ring holds 2 * WAVE slots of `slot` >= an expert's bytes.
                let dst = unsafe { ring.ptr().cast::<u8>().add(((k % 2) * WAVE + j) * slot) };
                let mut src = m.src(ex);
                src.cached |= t < 8 && decode_cached();
                hs.extend(spawn_reads(&self.reader, src, dst, j));
            }
            hs
        };
        let tr = Instant::now();
        let mut wait = 0.0;
        let mut inflight: Option<Reads> = (!waves.is_empty()).then(|| issue(0));
        // the shared expert and the experts already in VRAM run while the file is read and the pinned ones are copied
        if t == 1 {
            self.stamp(cd, 3);
        }
        let sh = match (&one, fused_sh) {
            (_, _) if sh_early.is_some() => sh_early.take().unwrap(),
            (_, true) => self.shared_fused(cd, m, x, t)?,
            (Some((xq, _)), _) => self.dense_q(cd, &m.shared, x, xq)?,
            (None, _) => self.dense(cd, &m.shared, x, t)?,
        };
        // the experts that need a copy into VRAM (pinned, read ahead, read in a wave), in the order they run; a copy runs on the
        // copy lane beside the compute queue (tickets order the two on the device), into a ring of NX VRAM slots
        enum Job {
            Pinned(usize, DevBuf),
            Pre(usize, usize, Option<Reads>),
            Wave(usize, usize, usize),
        }
        let mut jobs: Vec<Job> = Vec::new();
        let mut vram_hot: Vec<(usize, DevBuf)> = Vec::new();
        for &ex in &hot {
            let sl = &cache.slots[cache.of[ex].unwrap()];
            if sl.vram {
                vram_hot.push((ex, sl.buf.view(0, total)?));
                if sl.ready >= 0 {
                    // a copy into this place (a guessed expert's) may be running
                    ffi::await_ticket(cd.gpu.raw(), sl.ready)?;
                    let si = cache.of[ex].unwrap();
                    cache.slots[si].ready = -1;
                }
            } else {
                jobs.push(Job::Pinned(ex, sl.buf.view(0, total)?));
            }
        }
        for (ex, slot_i, hs) in pre {
            jobs.push(Job::Pre(ex, slot_i, Some(hs)));
        }
        for (k, w) in waves.iter().enumerate() {
            for (j, &ex) in w.iter().enumerate() {
                jobs.push(Job::Wave(ex, k, j));
            }
        }
        let njobs = jobs.len();
        if t == 1 && self.gpf {
            self.stamp_clean.lock().unwrap().push(if njobs == 0 { 0 } else if jobs.iter().all(|j| matches!(j, Job::Pinned(..))) { 1 } else { 2 });
        }
        // the recency cache: every expert that has to come into VRAM lands directly in an empty VRAM place of the layer; the pinned
        // place it leaves is free after the copy. Without an empty place it runs from the ring and stays where it is.
        // the experts multiplied on the host: those in pinned memory (a promotion still copies one into VRAM for its next use, on the copy lane)
        let cpu_job: Vec<bool> = jobs.iter().map(|j| cpu_here && matches!(j, Job::Pinned(..))).collect();
        let mut land: Vec<Option<(usize, DevBuf, i64)>> = (0..njobs).map(|_| None).collect();
        let mut src_ready: Vec<i64> = vec![-1; njobs];
        cache.clock += 1;
        let clock = cache.clock;
        for (e, _) in &vram_hot {
            let si = cache.of[*e].unwrap();
            cache.slots[si].stamp = clock;
        }
        let mut left: Vec<(usize, usize)> = Vec::new(); // (job, the pinned place it left)
        for (ji, job) in jobs.iter().enumerate() {
            let (ex, own) = match job {
                Job::Pinned(ex, _) => (*ex, cache.of[*ex]),
                Job::Pre(ex, ..) | Job::Wave(ex, ..) => (*ex, None),
            };
            if let Some(p) = own {
                src_ready[ji] = cache.slots[p].ready;
            }
            if t > 8 || !dynamic() {
                continue;
            }
            let Some(v) = cache.slots.iter().position(|sl| sl.vram && sl.occ.is_none()) else {
                // no empty place: it stays where it is, and this pass's copy reads it, so the demotions below must not pick its place
                if let Some(p) = own {
                    cache.slots[p].stamp = clock;
                }
                continue;
            };
            if let Some(p) = own {
                cache.slots[p].occ = None;
                left.push((ji, p));
            }
            cache.slots[v].occ = Some(ex);
            cache.slots[v].stamp = clock;
            cache.of[ex] = Some(v);
            land[ji] = Some((v, cache.slots[v].buf.view(0, total)?, cache.slots[v].ready));
            cache.slots[v].ready = -1; // the compute queue waits for its landing below, in this pass
            self.counts.promoted.fetch_add(1, Relaxed);
        }
        drop(cache);
        // the silo's fused products (decode, one token): the experts of a launch in one kernel pair, their addresses, weights and ranks
        // in one upload; the VRAM-resident ones first (one launch), then each copied one as it lands
        let fe = m.gate.rows;
        let (off_up, off_down, _) = m.layout();
        let fz = match &self.k.silo_moe {
            Some(f) if t < 8 && self.one_fns(t).is_some() && !no_fused() && m.gate.ty == m.up.ty
                // SAFETY: plain queries.
                && unsafe { (f.supported)(m.gate.ty.code() as i32, c as i64) != 0 && (f.supported)(m.down.ty.code() as i32, fe as i64) != 0 } => {
                // an entry an (expert, row): one token, the expert's; a verify pass's rows each run an expert they route to
                let mut ptrs: Vec<u64> = Vec::new();
                let mut info: Vec<(i32, f32, i32)> = Vec::new();
                for (e, b) in &vram_hot {
                    for it in &per[*e] {
                        ptrs.push(b.ptr() as u64);
                        info.push(*it);
                    }
                }
                let nvh = ptrs.len();
                let mut jstart: Vec<(usize, usize)> = Vec::with_capacity(njobs);
                for (i, jb) in jobs.iter().enumerate() {
                    let ex = match jb {
                        Job::Pinned(e, _) | Job::Pre(e, ..) | Job::Wave(e, ..) => *e,
                    };
                    let base = match &land[i] {
                        Some((_, b, _)) => b.ptr() as u64,
                        None => cd.xfer.view((i % NX) * slot, total)?.ptr() as u64,
                    };
                    jstart.push((ptrs.len(), per[ex].len()));
                    for it in &per[ex] {
                        ptrs.push(base);
                        info.push(*it);
                    }
                }
                let nall = ptrs.len();
                let h = a.f32(nall.max(1) * fe)?;
                let meta = a.bytes(nall.max(1) * 20)?;
                let mut mb: Vec<u8> = Vec::with_capacity(nall * 20);
                mb.extend(ptrs.iter().flat_map(|p| p.to_le_bytes()));
                mb.extend(info.iter().flat_map(|i| i.1.to_le_bytes()));
                mb.extend(info.iter().flat_map(|i| i.2.to_le_bytes()));
                mb.extend(info.iter().flat_map(|i| i.0.to_le_bytes()));
                // NS_MM31_KCOPY=0: the runtime's memcpy
                match self.k.silo_one.as_ref().filter(|_| kcopy_on() && mb.len() <= 2048) {
                    Some(one) => {
                        // a slot of the pinned ring (64 KiB from the bell's page on): its bytes are read by the kernel queued now, before the ring comes round (32 layers later, read-backs between)
                        let at = cd.ring_at.fetch_add(1, Relaxed) % 32;
                        let tb = cd.bell.device_view(4096 + at * 2048, 2048)?;
                        // SAFETY: mb.len() <= 2048 bytes into the slot; whole words; meta holds them.
                        unsafe {
                            std::ptr::copy_nonoverlapping(mb.as_ptr(), tb.ptr().cast::<u8>(), mb.len());
                            ffi::check((one.kcopy)(cd.gpu.raw(), meta.ptr().cast::<u32>(), tb.ptr().cast::<u32>().cast_const(), (mb.len() / 4) as i64), "kcopy")?;
                        }
                    }
                    None => meta.write_async(0, &mb)?,
                }
                Some((h, meta, nall, nvh, jstart))
            }
            _ => None,
        };
        let nv = fz.as_ref().map_or(0, |z| z.3);
        let run_group = |start: usize, n: usize| -> Result<()> {
            let (h, meta, nall, _, _) = fz.as_ref().unwrap();
            let f = self.k.silo_moe.as_ref().unwrap();
            let raw = cd.gpu.raw();
            let p = meta.ptr().cast::<u8>().cast_const();
            // SAFETY: the meta upload holds nall addresses, weights, ranks and rows (entries start..start + n among them); h holds nall * fe floats;
            // ys used * plane floats; a row below t.
            unsafe {
                let bases = p.add(start * 8).cast::<u64>();
                let w = p.add(nall * 8 + start * 4).cast::<f32>();
                let rk = p.add(nall * 12 + start * 4).cast::<i32>();
                let tok = p.add(nall * 16 + start * 4).cast::<i32>();
                let prof = self.pf && self.stage_ok.load(Relaxed);
                let kind = if start < nv { 0 } else { 2 };
                let mut tt = Instant::now();
                if prof {
                    cd.gpu.sync()?;
                    tt = Instant::now();
                }
                ffi::check((f.gu)(raw, m.gate.ty.code() as i32, bases, off_up as i64, x.fp().cast_const(), tok, h.fp().add(start * fe), n as i64, fe as i64, c as i64, 1.702, 7.0), "expert gu")?;
                if prof {
                    cd.gpu.sync()?;
                    self.stage_t.lock().unwrap()[if kind == 0 && m.gate.ty.code() == 29 { 4 } else { kind }] += tt.elapsed().as_secs_f64();
                    tt = Instant::now();
                }
                ffi::check((f.down)(raw, m.down.ty.code() as i32, bases, off_down as i64, h.fp().add(start * fe).cast_const(), w, rk, tok, ys.fp(), plane as i64, n as i64, c as i64, fe as i64),
                           "expert down")?;
                if prof {
                    cd.gpu.sync()?;
                    self.stage_t.lock().unwrap()[kind + 1] += tt.elapsed().as_secs_f64();
                }
            }
            Ok(())
        };
        let mut tickets: Vec<i64> = Vec::with_capacity(njobs); // a job's compute ticket, once queued
        let mut copy_t: Vec<i64> = Vec::with_capacity(njobs); // a job's copy ticket
        let mut joined = 0usize; // waves whose reads are joined
        let lane = copy_lane();
        // a pinned place an earlier demotion wrote is read by the host here: the queue waits for those copies and rings when they are done
        if cpu_job.iter().zip(&src_ready).any(|(c, r)| *c && *r >= 0) {
            for (j, r) in src_ready.iter_mut().enumerate() {
                if cpu_job[j] && *r >= 0 {
                    ffi::await_ticket(cd.gpu.raw(), *r)?;
                    *r = -1;
                }
            }
            let f = self.one_fns(t).unwrap();
            let seq = cd.bell_seq.fetch_add(1, Relaxed) + 1;
            let flag = cd.bell.device_view(0, 64)?.ptr().cast::<u32>();
            // SAFETY: as at the router's bell: the card's pinned word, a bound of 10 s.
            ffi::check(unsafe { (f.doorbell)(cd.gpu.raw(), flag, seq) }, "doorbell")?;
            let af = unsafe { &*flag.cast::<std::sync::atomic::AtomicU32>() };
            let t0 = Instant::now();
            while af.load(std::sync::atomic::Ordering::Acquire) != seq {
                std::hint::spin_loop();
                if t0.elapsed().as_secs() >= 10 {
                    cd.gpu.sync()?;
                    break;
                }
            }
        }
        let issue_copy = |jobs: &mut Vec<Job>, j: usize, tickets: &[i64], copy_t: &mut Vec<i64>, joined: &mut usize, inflight: &mut Option<Reads>, wait: &mut f64| -> Result<()> {
            // no copy for a product on the host, unless the expert moves into VRAM for its next use
            if cpu_job[j] && land[j].is_none() {
                copy_t.push(-1);
                return Ok(());
            }
            // where the copy lands, and what it waits for on the device
            let mut after: Vec<i64> = Vec::new();
            if src_ready[j] >= 0 {
                after.push(src_ready[j]);
            }
            let tgt = match &land[j] {
                Some((_, tgt, ready)) => {
                    if *ready >= 0 {
                        after.push(*ready);
                    }
                    tgt.view(0, total)?
                }
                None => {
                    if j >= NX {
                        after.push(tickets[j - NX]);
                    } else {
                        after.extend(&xprev);
                    }
                    cd.xfer.view((j % NX) * slot, total)?
                }
            };
            let ln = if lane == 2 { (j % 2) as i32 } else { lane };
            // a wave's whole join: its reads waited for, the ring half of the wave before it free once the queue is idle, the next wave's reads issued
            let join_wave = |joined: &mut usize, inflight: &mut Option<Reads>, wait: &mut f64, hs: Reads| -> Result<()> {
                let tw = Instant::now();
                join_all(hs)?;
                if t < 8 {
                    let n = waves[*joined].len().max(1) as u64;
                    let per = tw.elapsed().as_secs_f64() / n as f64;
                    self.counts.read_wait[if per < 0.001 { 0 } else if per < 0.002 { 1 } else { 2 }].fetch_add(n, Relaxed);
                }
                *wait += tw.elapsed().as_secs_f64();
                if *joined >= 1 {
                    // wave joined-1's products are done: its half of the ring is free for the reads after
                    cd.gpu.sync()?;
                }
                *joined += 1;
                if *joined < waves.len() {
                    *inflight = Some(issue(*joined));
                }
                Ok(())
            };
            let src: DevBuf = match &mut jobs[j] {
                Job::Pinned(_, b) => b.view(0, total)?,
                Job::Pre(_, slot_i, hs) => {
                    let tw = Instant::now();
                    join_all(hs.take().unwrap())?;
                    *wait += tw.elapsed().as_secs_f64();
                    ring.view((2 * WAVE + *slot_i) * slot, total)?
                }
                Job::Wave(_, k, jj) => {
                    let (k, jj) = (*k, *jj);
                    while *joined < k {
                        let hs = inflight.take().unwrap();
                        join_wave(joined, inflight, wait, hs)?;
                    }
                    let src = ring.view(((k % 2) * WAVE + jj) * slot, total)?;
                    if t < 8 && piece_copy() && *joined == k {
                        // a decode pass: each piece of this expert copied as it lands, so the queue waits for the last piece's copy, not the whole read and then the copy
                        let all = inflight.take().unwrap();
                        let (mine, rest): (Reads, Reads) = all.into_iter().partition(|h| h.1 == jj);
                        let mut ct = -1;
                        let tw = Instant::now();
                        for (i, h) in mine.into_iter().enumerate() {
                            let (at, n) = (h.2, h.3);
                            h.wait()?;
                            ct = ffi::stream_copy(cd.gpu.raw(), &tgt.view(at, n)?, &src.view(at, n)?, n, if i == 0 { &after } else { &[] }, ln)?;
                        }
                        *wait += tw.elapsed().as_secs_f64();
                        if rest.is_empty() {
                            // the wave's last expert: its join, with nothing left to wait for
                            join_wave(joined, inflight, wait, Reads::new())?;
                        } else {
                            *inflight = Some(rest);
                        }
                        copy_t.push(ct);
                        return Ok(());
                    }
                    // the wave's first expert joins it; the rest of the wave find it joined
                    if *joined == k {
                        let hs = inflight.take().unwrap();
                        join_wave(joined, inflight, wait, hs)?;
                    }
                    src
                }
            };
            copy_t.push(ffi::stream_copy(cd.gpu.raw(), &tgt, &src, total, &after, ln)?);
            Ok(())
        };
        let mut issued = 0usize;
        // the first copies go out before the VRAM experts run, so the copy lane is busy during them
        while issued < njobs && issued < LA && !matches!(jobs[issued], Job::Wave(..)) {
            issue_copy(&mut jobs, issued, &tickets, &mut copy_t, &mut joined, &mut inflight, &mut wait)?;
            issued += 1;
        }
        if fz.is_some() {
            if nv > 0 {
                run_group(0, nv)?;
            }
            if let Some(t0) = self.route_t0.lock().unwrap().take() {
                self.counts.route_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                self.counts.route_n.fetch_add(1, Relaxed);
            }
        } else {
            for (ex, b) in &vram_hot {
                run(b.ptr().cast::<u8>().cast_const(), *ex)?;
                // the second half of the ring is free from the start: wave 1 starts as soon as wave 0 is in, while these experts run
                if joined == 0 && waves.len() > 1 && inflight.as_ref().is_some_and(|hs| hs.iter().all(|h| h.is_finished())) {
                    join_all(inflight.take().unwrap())?;
                    joined = 1;
                    inflight = Some(issue(1));
                }
            }
        }
        for i in 0..njobs {
            while issued <= i {
                issue_copy(&mut jobs, issued, &tickets, &mut copy_t, &mut joined, &mut inflight, &mut wait)?;
                issued += 1;
            }
            if cpu_job[i] {
                let Job::Pinned(ex, b) = &jobs[i] else { unreachable!() };
                let t0 = Instant::now();
                let one = self.one_fns(t).unwrap();
                let io = cd.cpu_io.as_ref().unwrap();
                let xh = io.device_view(0, c * 4)?;
                let at = cd.cpu_at.fetch_add(1, Relaxed) % 32;
                let yb = io.device_view((1 + at) * c * 4, c * 4)?;
                let it = per[*ex][0];
                // SAFETY: the activation is in the pinned buffer (the router has rung after its copy); the expert's pinned place is not written by any copy
                // queued or running (waited for above); the output slot is this job's until its copy below has run (32 host products later at the soonest, a bell between).
                unsafe {
                    let xs = std::slice::from_raw_parts(xh.ptr().cast::<f32>().cast_const(), c);
                    let ys_h = std::slice::from_raw_parts_mut(yb.ptr().cast::<f32>(), c);
                    crate::cpu::expert(self.cpu_pool.as_ref().unwrap(), m.gate.ty.code() as i32, m.down.ty.code() as i32, b.ptr().cast::<u8>().cast_const(), off_up, off_down, fe, c, xs, it.1, ys_h);
                    ffi::check((one.kcopy)(cd.gpu.raw(), ys.fp().add(it.2 as usize * plane).cast::<u32>(), yb.ptr().cast::<u32>().cast_const(), c as i64), "kcopy")?;
                }
                self.counts.cpu_n.fetch_add(1, Relaxed);
                self.counts.cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                tickets.push(ffi::mark(cd.gpu.raw())?);
                while issued < njobs && issued <= i + LA {
                    if issued > i + 1 && !matches!(jobs[issued], Job::Pinned(..)) {
                        break;
                    }
                    issue_copy(&mut jobs, issued, &tickets, &mut copy_t, &mut joined, &mut inflight, &mut wait)?;
                    issued += 1;
                }
                continue;
            }
            // the compute queue waits, on the device, for the copy
            ffi::await_ticket(cd.gpu.raw(), copy_t[i])?;
            let (ex, pre_slot) = match &jobs[i] {
                Job::Pinned(ex, _) => (*ex, None),
                Job::Pre(ex, s, _) => (*ex, Some(*s)),
                Job::Wave(ex, ..) => (*ex, None),
            };
            if let Some(z) = &fz {
                let (js, jn) = z.4[i];
                run_group(js, jn)?;
            } else {
                match &land[i] {
                    Some((_, b, _)) => run(b.ptr().cast::<u8>().cast_const(), ex)?,
                    None => run(cd.xfer.view((i % NX) * slot, total)?.ptr().cast::<u8>().cast_const(), ex)?,
                }
            }
            tickets.push(ffi::mark(cd.gpu.raw())?);
            if let Some(s) = pre_slot {
                used_slots.push(s);
            }
            // the copies after this one, while it computes: the next may wait for its reads, the ones after only when no read is due
            while issued < njobs && issued <= i + LA {
                if issued > i + 1 && !matches!(jobs[issued], Job::Pinned(..)) {
                    break;
                }
                issue_copy(&mut jobs, issued, &tickets, &mut copy_t, &mut joined, &mut inflight, &mut wait)?;
                issued += 1;
            }
        }
        if t == 1 {
            self.stamp(cd, 4);
        }
        // the ring is read by queued kernels until they finish: the next layer's reads must not start before
        let te = Instant::now();
        // the tickets the next layer's ring copies wait for
        {
            let mut xd = cd.xdeps.lock().unwrap();
            xd.clear();
            for (j, tk) in tickets.iter().enumerate().rev().take(NX) {
                if land[j].is_none() {
                    xd.push(*tk);
                }
            }
        }
        // the places: the copies' tickets on the pinned places they left, then the least recently used experts of the layer demoted
        // until `free_places` VRAM places are empty; the demotions run on the other copy lane beside whatever the compute queue does next
        if t <= 8 && dynamic() {
            let mut cache = cd.cache[li].lock().unwrap();
            for &(j, p) in &left {
                cache.slots[p].ready = copy_t[j];
            }
            // an expert multiplied on the host and promoted: nothing in this pass waited for its copy into VRAM, so its next use does
            for (j, l) in land.iter().enumerate() {
                if let (true, Some((v, _, _))) = (cpu_job[j], l) {
                    cache.slots[*v].ready = copy_t[j];
                }
            }
            let empty = cache.slots.iter().filter(|sl| sl.vram && sl.occ.is_none()).count();
            for _ in empty..free_places() {
                let Some(w) = cache.slots.iter().enumerate().filter(|(_, sl)| sl.vram && sl.occ.is_some() && sl.stamp < clock).min_by_key(|(_, sl)| sl.stamp).map(|(i, _)| i) else { break };
                let o = cache.slots[w].occ.unwrap();
                let place = cache.slots.iter().enumerate().filter(|(_, sl)| !sl.vram && sl.stamp < clock).min_by_key(|(_, sl)| (sl.occ.is_some(), sl.stamp)).map(|(i, _)| i);
                let mut after: Vec<i64> = Vec::new();
                if cache.slots[w].ready >= 0 {
                    after.push(cache.slots[w].ready);
                }
                cache.slots[w].occ = None;
                cache.of[o] = None;
                if let Some(p) = place {
                    if let Some(y) = cache.slots[p].occ {
                        cache.of[y] = None;
                    }
                    if cache.slots[p].ready >= 0 {
                        after.push(cache.slots[p].ready);
                    }
                    let tk = ffi::stream_copy(cd.gpu.raw(), &cache.slots[p].buf.view(0, total)?, &cache.slots[w].buf.view(0, total)?, total, &after, 0)?;
                    cache.slots[p].occ = Some(o);
                    cache.slots[p].stamp = cache.slots[w].stamp;
                    cache.slots[p].ready = tk;
                    cache.of[o] = Some(p);
                    cache.slots[w].ready = tk;
                }
            }
        }
        // the ring is read by copies the compute queue waits for: the next layer's reads start after its router's read-back, which waits for them
        if self.pf || t >= 8 {
            cd.gpu.sync()?;
        }
        if t == 1 {
            self.counts.end_ns.fetch_add(te.elapsed().as_nanos() as u64, Relaxed);
        }
        {
            // slots of this layer's read-ahead come back; guesses nobody used go back when their reads are done (none waited for)
            let mut pfs = cd.pfs.lock().unwrap();
            pfs.free.extend(used_slots);
            let stale: Vec<(usize, usize)> = pfs.map.iter().filter(|(k, v)| k.0 <= l && v.1.iter().all(|h| h.is_finished())).map(|(k, _)| *k).collect();
            for k in stale {
                if let Some((slot_i, hs)) = pfs.map.remove(&k) {
                    let _ = join_all(hs);
                    pfs.free.push(slot_i);
                }
            }
        }
        if t == 1 {
            self.counts.join_ns.fetch_add((wait * 1e9) as u64, Relaxed);
        }
        if self.pf {
            let w = self.cur_wide.load(Relaxed) as usize;
            let mut lay = self.lay.lock().unwrap();
            lay[w][l][4] += wait;
            lay[w][l][5] += tr.elapsed().as_secs_f64() - wait;
        }
        tm = Instant::now();
        if let (Some(f), Some(nx)) = (self.one_fns(t), nx) {
            // SAFETY: ys holds `used` planes of c floats; sh, att and nx c floats.
            ffi::check(unsafe { (f.finish)(cd.gpu.raw(), ys.fp().cast_const(), used as i64, sh.fp().cast_const(), att.fp().cast_const(), nx.fp(), plane as i64) }, "finish")?;
            return nx.view(0, plane * 4);
        }
        let y = ys.view(0, plane * 4)?;
        for r in 1..used {
            self.add(cd, &y, &ys.view(r * plane * 4, plane * 4)?, plane)?;
        }
        tap(&format!("ffn_moe_out-{l}"), &y)?;
        tap(&format!("ffn_shexp-{l}"), &sh)?;
        self.add(cd, &y, &sh, t * c)?;
        self.lap(cd, l, 6, &mut tm);
        Ok(y)
    }

    /// The guessed experts of the layers ahead (what the guessing thread has finished): those in the file are read ahead, those in pinned
    /// memory are copied into an empty VRAM place of their layer
    fn guess_ahead(&self, l: usize, guesses: Vec<(usize, Vec<usize>)>) -> Result<()> {
        for (m, order) in guesses {
            if m <= l {
                continue;
            }
            let Ffn::Moe(nm) = &self.layers[m].ffn else { continue };
            let cd = &self.cards[self.owner[m]];
            let mli = m - cd.layers.start;
            let total = nm.layout().2;
            let mut cache = cd.cache[mli].lock().unwrap();
            let mut pfs = cd.pfs.lock().unwrap();
            for &ex in &order {
                match cache.of[ex] {
                    Some(si) if cache.slots[si].vram => {}
                    Some(si) => {
                        if !precopy() || !dynamic() {
                            continue;
                        }
                        let Some(v) = cache.slots.iter().position(|sl| sl.vram && sl.occ.is_none()) else { continue };
                        let mut after: Vec<i64> = Vec::new();
                        for r in [cache.slots[si].ready, cache.slots[v].ready] {
                            if r >= 0 {
                                after.push(r);
                            }
                        }
                        let tk = ffi::stream_copy(cd.gpu.raw(), &cache.slots[v].buf.view(0, total)?, &cache.slots[si].buf.view(0, total)?, total, &after, copy_lane().min(1))?;
                        let clock = cache.clock + 1;
                        cache.slots[si].occ = None;
                        cache.slots[si].ready = tk;
                        cache.slots[v].occ = Some(ex);
                        cache.slots[v].stamp = clock;
                        cache.slots[v].ready = tk;
                        cache.of[ex] = Some(v);
                        self.counts.promoted.fetch_add(1, Relaxed);
                    }
                    None => {
                        if !ahead_reads() || pfs.map.contains_key(&(m, ex)) {
                            continue;
                        }
                        let Some(slot_i) = pfs.free.pop() else { break };
                        let ring = cd.stage.device_view(0, cd.stage.len)?;
                        // SAFETY: slot_i of the read-ahead region of the stage, past the 2 * WAVE ring slots.
                        let dst = unsafe { ring.ptr().cast::<u8>().add((2 * WAVE + slot_i) * cd.slot) };
                        pfs.map.insert((m, ex), (slot_i, spawn_reads(&self.reader, Src { cached: true, ..nm.src(ex) }, dst, 0)));
                        self.counts.ahead.fetch_add(1, Relaxed);
                    }
                }
            }
        }
        Ok(())
    }

    /// NS_MM31_KBENCH=1: each decode kernel timed alone on real weights, each card (GB/s of weights read), printed at the first session
    fn kernel_bench(&self) -> Result<()> {
        let (c, used) = (self.g.n_embd as usize, 4usize);
        let bench = |name: String, bytes: usize, cd: &Card, f: &mut dyn FnMut() -> Result<()>| -> Result<()> {
            cd.gpu.sync()?;
            let mut best = f64::MAX;
            for _ in 0..8 {
                let t0 = Instant::now();
                f()?;
                cd.gpu.sync()?;
                best = best.min(t0.elapsed().as_secs_f64());
            }
            // 16 launches back to back, a sync at the end: the kernel's own time without the host's launch and wait
            let mut b16 = f64::MAX;
            for _ in 0..4 {
                let t0 = Instant::now();
                for _ in 0..16 {
                    f()?;
                }
                cd.gpu.sync()?;
                b16 = b16.min(t0.elapsed().as_secs_f64() / 16.0);
            }
            eprintln!("[kbench {} {name}: {:.0} us, {:.0} GB/s; back to back {:.1} us, {:.0} GB/s]", cd.gpu.name.split_whitespace().rev().nth(1).unwrap_or("?"), best * 1e6, bytes as f64 / best * 1e-9, b16 * 1e6, bytes as f64 / b16 * 1e-9);
            Ok(())
        };
        let Some(mf) = self.k.silo_moe.as_ref() else { return Ok(()) };
        let Some(one) = self.k.silo_one.as_ref() else { return Ok(()) };
        for cd in &self.cards {
            let m0 = cd.ar().mark();
            let x = cd.ar().f32(c)?;
            let vals: Vec<u8> = (0..c).flat_map(|i| (((i * 2654435761) % 1000) as f32 * 0.002 - 1.0).to_le_bytes()).collect();
            x.write(0, &vals)?;
            if let Some(sl) = nextsycl_core::silo(crate::ARCH).ok().flatten() {
                let sym = sl.symbol("ns_mm3s_launch_bench");
                if !sym.is_null() {
                    let mut o = [0f64; 5];
                    // SAFETY: the symbol has this signature; o its five values.
                    unsafe {
                        let f: unsafe extern "C" fn(*mut std::ffi::c_void, *mut f64) -> i32 = std::mem::transmute(sym);
                        f(cd.gpu.raw(), o.as_mut_ptr());
                    }
                    eprintln!("[kbench {}: queuing a launch, host us: the queue {:.1}, a plain in-order queue {:.1}, discarded events {:.1}, enqueue functions {:.1}, the queue with a local accessor {:.1}]", cd.gpu.name.split_whitespace().rev().nth(1).unwrap_or("?"), o[0], o[1], o[2], o[3], o[4]);
                }
            }
            // what a launch costs by itself: the host's time to queue one, the device's gap between two empty ones; a small read-back
            if let Ok(api) = nextsycl_core::api() {
                let mut tk = [0i64; 64];
                cd.gpu.sync()?;
                let t0 = Instant::now();
                for t in tk.iter_mut() {
                    // SAFETY: an out-pointer to the array's element.
                    unsafe { (api.stamp)(cd.gpu.raw(), t) };
                }
                let host = t0.elapsed().as_secs_f64() / 64.0;
                cd.gpu.sync()?;
                let mut ns = 0f64;
                // SAFETY: tickets of this queue; an out-pointer to a local.
                unsafe { (api.elapsed)(cd.gpu.raw(), tk[0], tk[63], &mut ns) };
                let rb = cd.ar().f32(128)?;
                let t1 = Instant::now();
                for _ in 0..32 {
                    rb.to_f32()?;
                }
                eprintln!("[kbench {}: an empty launch: {:.1} us of the host to queue, {:.2} us on the device; a 512-byte read-back on an idle queue: {:.1} us]", cd.gpu.name.split_whitespace().rev().nth(1).unwrap_or("?"), host * 1e6, ns * 1e-3 / 63.0, t1.elapsed().as_secs_f64() * 1e6 / 32.0);
            }
            let mut seen: Vec<String> = Vec::new();
            for l in cd.layers.clone() {
                let Ffn::Moe(m) = &self.layers[l].ffn else { continue };
                let ly = &self.layers[l];
                let kinds = format!("{:?}{:?}", m.gate.ty, m.down.ty);
                if !seen.contains(&kinds) {
                    seen.push(kinds);
                    // NS_MM31_CPU_EXPERTS: an expert multiplied on the host from its pinned place, against the same bytes copied to the heap (is pinned memory slow for the CPU?)
                    if let (Some(pool), true) = (&self.cpu_pool, crate::cpu::supported(m.gate.ty.code() as i32, m.down.ty.code() as i32) && m.gate.ty == m.up.ty) {
                        let cache = cd.cache[l - cd.layers.start].lock().unwrap();
                        let pins: Vec<usize> = cache.slots.iter().filter(|s| !s.vram && s.occ.is_some()).take(8).map(|s| s.buf.ptr() as usize).collect();
                        drop(cache);
                        let (off_up, off_down, total) = m.layout();
                        let (fe, xv) = (m.gate.rows, (0..c).map(|i| ((i * 2654435761) % 1000) as f32 * 0.002 - 1.0).collect::<Vec<f32>>());
                        let mut y = vec![0f32; c];
                        let heap: Vec<Vec<u8>> = pins.iter().map(|&p| {
                            // SAFETY: a pinned place holds a whole expert of `total` bytes.
                            unsafe { std::slice::from_raw_parts(p as *const u8, total) }.to_vec()
                        }).collect();
                        let mut tp = Vec::new();
                        let mut th = Vec::new();
                        for _ in 0..3 {
                            for (p, h) in pins.iter().zip(&heap) {
                                let t0 = Instant::now();
                                // SAFETY: whole experts of these types, x and y of their sizes.
                                unsafe { crate::cpu::expert(pool, m.gate.ty.code() as i32, m.down.ty.code() as i32, *p as *const u8, off_up, off_down, fe, c, &xv, 1.0, &mut y) };
                                tp.push(t0.elapsed().as_secs_f64() * 1e3);
                                let t0 = Instant::now();
                                // SAFETY: as above, on the heap copy.
                                unsafe { crate::cpu::expert(pool, m.gate.ty.code() as i32, m.down.ty.code() as i32, h.as_ptr(), off_up, off_down, fe, c, &xv, 1.0, &mut y) };
                                th.push(t0.elapsed().as_secs_f64() * 1e3);
                            }
                        }
                        tp.sort_by(|a, b| a.total_cmp(b));
                        th.sort_by(|a, b| a.total_cmp(b));
                        if !tp.is_empty() {
                            eprintln!("[kbench cpu l{l} {:?}/{:?}: an expert on {} threads from pinned memory {:.3} ms median, from the heap {:.3} ms median (8 experts x 3)]", m.gate.ty, m.down.ty, cpu_threads(), tp[tp.len() / 2], th[th.len() / 2]);
                        }
                    }
                    let cache = cd.cache[l - cd.layers.start].lock().unwrap();
                    let bases: Vec<u64> = cache.slots.iter().filter(|s| s.vram && s.occ.is_some()).take(used).map(|s| s.buf.ptr() as u64).collect();
                    drop(cache);
                    if bases.len() == used {
                        let fe = m.gate.rows;
                        let (off_up, off_down, _) = m.layout();
                        let meta = cd.ar().bytes(used * 20)?;
                        let mut mb: Vec<u8> = bases.iter().flat_map(|b| b.to_le_bytes()).collect();
                        mb.extend((0..used).flat_map(|_| 1f32.to_le_bytes()));
                        mb.extend((0..used as i32).flat_map(|r| r.to_le_bytes()));
                        mb.extend((0..used).flat_map(|_| 0i32.to_le_bytes()));
                        meta.write(0, &mb)?;
                        let h = cd.ar().f32(used * fe)?;
                        let ys = cd.ar().f32(used * c)?;
                        let p = meta.ptr().cast::<u8>().cast_const();
                        let code = m.gate.ty.code() as i32;
                        // SAFETY: meta holds 4 addresses of whole experts, weights and ranks; h and ys their sizes.
                        unsafe {
                            bench(format!("gu 4 {:?} l{l}", m.gate.ty), used * (m.gate.stride + m.up.stride), cd, &mut || ffi::check((mf.gu)(cd.gpu.raw(), code, p.cast::<u64>(), off_up as i64, x.fp().cast_const(), p.add(used * 16).cast::<i32>(), h.fp(), used as i64, fe as i64, c as i64, 1.702, 7.0), "gu"))?;
                            bench(format!("down 4 {:?} l{l}", m.down.ty), used * m.down.stride, cd, &mut || ffi::check((mf.down)(cd.gpu.raw(), m.down.ty.code() as i32, p.cast::<u64>(), off_down as i64, h.fp().cast_const(), p.add(used * 8).cast::<f32>(), p.add(used * 12).cast::<i32>(), p.add(used * 16).cast::<i32>(), ys.fp(), c as i64, used as i64, c as i64, fe as i64), "down"))?;
                            let w16 = cd.ar().bytes(fe * c * 2)?;
                            let base = bases[0] as *const std::ffi::c_void;
                            bench(format!("to_half {:?} l{l} ({:.0} MB out)", m.gate.ty, (fe * c * 2) as f64 / 1e6), m.gate.stride, cd, &mut || ffi::check((one.to_half)(cd.gpu.raw(), code, base, (fe * c) as i64, w16.ptr().cast::<u16>()), "to_half"))?;
                            let x16 = cd.ar().bytes(64 * c * 2)?;
                            let y = cd.ar().f32(64 * fe)?;
                            bench(format!("half GEMM 64 rows {fe}x{c}"), fe * c * 2, cd, &mut || ffi::check((self.k.gemm_f16)(cd.gpu.raw(), 64, fe as i64, c as i64, x16.ptr().cast::<u16>().cast_const(), c as i64, w16.ptr().cast::<u16>().cast_const(), y.fp(), fe as i64, 0), "gemm"))?;
                            // a row type with a host dequantization here (IQ2_S, UD-IQ2_XXS's last layer): the silo's to_half and fused gate+up against it
                            if m.gate.ty == GType::IQ2S {
                                ffi::check((one.to_half)(cd.gpu.raw(), code, base, (fe * c) as i64, w16.ptr().cast::<u16>()), "to_half")?;
                                ffi::check((mf.gu)(cd.gpu.raw(), code, p.cast::<u64>(), off_up as i64, x.fp().cast_const(), p.add(used * 16).cast::<i32>(), h.fp(), used as i64, fe as i64, c as i64, 1.702, 7.0), "gu")?;
                                cd.gpu.sync()?;
                                let ev = cd.cache[l - cd.layers.start].lock().unwrap().slots.iter().find(|s| s.buf.ptr() as u64 == bases[0]).map(|s| s.buf.view(0, s.buf.len)).transpose()?;
                                if let Some(ev) = ev {
                                    let mut raw = vec![0u8; off_up + m.up.stride];
                                    ev.read(0, &mut raw)?;
                                    let gate = dequant_iq2s(&raw[..m.gate.stride], fe * c);
                                    let up = dequant_iq2s(&raw[off_up..off_up + m.up.stride], fe * c);
                                    let mut d16 = vec![0u8; fe * c * 2];
                                    w16.read(0, &mut d16)?;
                                    let half_bad = d16.chunks_exact(2).zip(&gate).filter(|(b, g)| u16::from_le_bytes([b[0], b[1]]) != f32_to_half(**g)).count();
                                    let xs: Vec<f32> = vals.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                                    let hv = h.to_f32()?;
                                    let (mut dot, mut na, mut nb, mut worst) = (0f64, 0f64, 0f64, 0f64);
                                    for r in 0..fe {
                                        let g: f64 = (0..c).map(|i| gate[r * c + i] as f64 * xs[i] as f64).sum();
                                        let u: f64 = (0..c).map(|i| up[r * c + i] as f64 * xs[i] as f64).sum();
                                        let gx = g.min(7.0);
                                        let want = gx / (1.0 + (-1.702 * gx).exp()) * (u.clamp(-7.0, 7.0) + 1.0);
                                        let have = hv[r] as f64;
                                        dot += want * have;
                                        na += want * want;
                                        nb += have * have;
                                        worst = worst.max((want - have).abs() / want.abs().max(1e-3));
                                    }
                                    eprintln!("[kbench IQ2_S l{l}: to_half {} of {} values differ from the host's dequantization; fused gate+up against the host's in f64: cosine {:.8}, worst rel err {:.2e}]",
                                              half_bad, fe * c, dot / (na.sqrt() * nb.sqrt()), worst);
                                }
                            }
                        }
                    }
                    for (nm, w) in [("attn q", &ly.q), ("attn o", &ly.o), ("shared gate", &m.shared.gate), ("shared down", &m.shared.down), ("router", &m.router)] {
                        let xc = cd.ar().f32(w.cols)?;
                        let vc: Vec<u8> = (0..w.cols).flat_map(|i| (((i * 2654435761) % 1000) as f32 * 0.002 - 1.0).to_le_bytes()).collect();
                        xc.write(0, &vc)?;
                        let y = cd.ar().f32(w.rows)?;
                        let bytes = w.ty.bytes((w.rows * w.cols) as u64).unwrap_or(0) as usize;
                        if w.ty != GType::F32 {
                            bench(format!("{nm} {:?} {}x{} Q8", w.ty, w.rows, w.cols), bytes, cd, &mut || self.q_products(cd, &xc, 1, &[(w, &y)]))?;
                        }
                        // SAFETY: sizes as named.
                        let supp = unsafe { (mf.supported)(w.ty.code() as i32, w.cols as i64) != 0 } && w.rows % 8 == 0;
                        if supp {
                            bench(format!("{nm} {:?} float", w.ty), bytes, cd, &mut || unsafe {
                                ffi::check((one.mv3)(cd.gpu.raw(), w.ty.code() as i32, w.buf.ptr().cast_const(), std::ptr::null(), std::ptr::null(), xc.fp().cast_const(), y.fp(), std::ptr::null_mut(), std::ptr::null_mut(), w.rows as i64, 0, 0, w.cols as i64), "mv")
                            })?;
                        }
                    }
                }
                cd.ar().rewind(cd.ar().mark());
            }
            cd.ar().rewind(m0);
        }
        Ok(())
    }

    /// Whether a matrix of this type and width has a decode-width kernel
    fn mmvq_ok(&self, ty: GType, cols: usize) -> bool {
        // SAFETY: plain query.
        cols.is_multiple_of(256) && ty != GType::F32 && unsafe { (self.k.mmvq_supported)(ty.code() as i32) } != 0
    }

    /// x [n, cols] as Q8_1 blocks (n at most 8 columns)
    fn quantize(&self, cd: &Card, x: &DevBuf, n: usize, cols: usize) -> Result<DevBuf> {
        // SAFETY: plain size query.
        let bytes = unsafe { (self.k.q8_1_bytes)(cols as i64, n as i64) };
        let q = cd.ar().bytes(bytes)?;
        // SAFETY: x holds n * cols floats (the callers'), q the blocks.
        ffi::check(unsafe { (self.k.quantize_q8_1)(cd.gpu.raw(), x.fp(), q.ptr(), cols as i64, n as i64) }, "quantize_q8_1")?;
        Ok(q)
    }

    /// y [n, rows] = the matrix at `w` (stored blocks of `ty`, `rows` rows of `cols`) . the n columns of `xq`
    #[allow(clippy::too_many_arguments)]
    fn mmvq_at(&self, cd: &Card, ty: GType, w: *const u8, xq: &DevBuf, cols: usize, rows: usize, n: usize, y: &DevBuf) -> Result<()> {
        y.bounds(0, n * rows * 4)?;
        // SAFETY: w is a device matrix of rows * cols values (the callers' slices), xq the n columns, y checked.
        let rc = unsafe { (self.k.mmvq)(cd.gpu.raw(), ty.code() as i32, w.cast(), xq.ptr().cast_const(), y.fp(), cols as i64, rows as i64, n as i64) };
        ffi::check(rc, "mmvq")
    }

    /// y [n, rows] = x16 [n, cols] . W^T for a matrix of stored blocks at `wp`: dequantized to fp16 on the GPU, multiplied by oneMKL
    fn half_product(&self, cd: &Card, w: &Experts, wp: *const u8, x16: &DevBuf, n: usize, y: &DevBuf) -> Result<()> {
        let m = cd.ar().mark();
        let nv = w.rows * w.cols;
        let w16 = cd.ar().bytes(nv * 2)?;
        // SAFETY: wp holds the matrix's rows * cols values in the type; w16 holds as many halves; x16 n * cols, y n * rows.
        unsafe {
            match self.k.silo_one.as_ref().filter(|_| !no_silo_half()) {
                Some(f) => ffi::check((f.to_half)(cd.gpu.raw(), w.ty.code() as i32, wp.cast(), nv as i64, w16.ptr().cast::<u16>()), "to_half")?,
                None => ffi::check((self.k.dequant_f16)(cd.gpu.raw(), w.ty.code() as i32, wp.cast(), nv as i64, w16.ptr().cast::<u16>()), "dequant_f16")?,
            }
            if self.pf {
                let t0 = Instant::now();
                cd.gpu.sync()?;
                self.wide_t.lock().unwrap().0 += t0.elapsed().as_secs_f64();
            }
            ffi::check((self.k.gemm_f16)(cd.gpu.raw(), n as i64, w.rows as i64, w.cols as i64, x16.ptr().cast::<u16>().cast_const(), w.cols as i64,
                                         w16.ptr().cast::<u16>().cast_const(), y.fp(), w.rows as i64, 0), "gemm_f16")?;
            if self.pf {
                let t0 = Instant::now();
                cd.gpu.sync()?;
                self.wide_t.lock().unwrap().1 += t0.elapsed().as_secs_f64();
            }
        }
        cd.ar().rewind(m);
        Ok(())
    }

    // ---- passes

    /// NS_PROFILE=gpu: a device timestamp tagged `tag` on card `cd` (0 layer start, 1 attention done, 2 router logits done, 3 shared
    /// expert queued, 4 experts queued, 5 layer end)
    fn stamp(&self, cd: &Card, tag: u8) {
        if !self.gpf {
            return;
        }
        if let Ok(api) = nextsycl_core::api() {
            let mut t = 0i64;
            // SAFETY: an out-pointer to a local.
            if unsafe { (api.stamp)(cd.gpu.raw(), &mut t) } == 0 {
                self.stamps.lock().unwrap().push((tag, t, cd.gpu.index));
            }
        }
    }

    /// NS_PROFILE=gpu, one token: a stamp after attention step `step` (0 the start)
    fn astamp(&self, cd: &Card, step: u8) {
        if !self.gpf {
            return;
        }
        if let Ok(api) = nextsycl_core::api() {
            let mut t = 0i64;
            // SAFETY: an out-pointer to a local.
            if unsafe { (api.stamp)(cd.gpu.raw(), &mut t) } == 0 {
                self.astamps.lock().unwrap().push((step, t, cd.gpu.index));
            }
        }
    }

    /// the stamps of the passes before, turned into seconds between the neighbouring tags (their queues are idle: all done)
    fn flush_stamps(&self) {
        {
            let mut st = self.astamps.lock().unwrap();
            if let Ok(api) = nextsycl_core::api() {
                let mut tab = self.atab.lock().unwrap();
                for w in st.windows(2) {
                    let (a, b) = (w[0], w[1]);
                    if a.2 != b.2 || b.0 != a.0 + 1 {
                        continue;
                    }
                    let ci = self.cards.iter().position(|c| c.gpu.index == a.2).unwrap_or(0);
                    let mut ns = 0f64;
                    // SAFETY: tickets of this queue, an out-pointer to a local.
                    if unsafe { (api.elapsed)(self.cards[ci].gpu.raw(), a.1, b.1, &mut ns) } == 0 {
                        tab[ci.min(1)][b.0 as usize] += ns * 1e-9;
                    }
                }
            }
            st.clear();
        }
        let mut st = self.stamps.lock().unwrap();
        if st.is_empty() {
            return;
        }
        if let Ok(api) = nextsycl_core::api() {
            let mut tab = self.gtab.lock().unwrap();
            let cards: Vec<*mut std::ffi::c_void> = self.cards.iter().map(|c| c.gpu.raw()).collect();
            let clean = std::mem::take(&mut *self.stamp_clean.lock().unwrap());
            let mut nth = 0usize;
            let mut gc = self.gclean.lock().unwrap();
            for w in st.windows(2) {
                let (a, b) = (w[0], w[1]);
                if a.2 != b.2 || b.0 != a.0 + 1 {
                    continue;
                }
                let raw = cards[self.cards.iter().position(|c| c.gpu.index == a.2).unwrap_or(0)];
                let mut ns = 0f64;
                // SAFETY: tickets of this card's queue, out-pointer to a local.
                if unsafe { (api.elapsed)(raw, a.1, b.1, &mut ns) } == 0 {
                    tab[b.0 as usize] += ns * 1e-9;
                    if b.0 == 4 {
                        let c = self.cards.iter().position(|c| c.gpu.index == a.2).unwrap_or(0).min(1);
                        let k = clean.get(nth).copied().unwrap_or(2);
                        gc[c][k].0 += ns * 1e-9;
                        gc[c][k].1 += 1;
                        nth += 1;
                    }
                }
            }
        }
        st.clear();
    }

    fn pass(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        if self.gpf {
            self.flush_stamps();
        }
        let t = tokens.len();
        if t == 0 {
            return Err(e("no tokens"));
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!("the context is full ({} of {})", s.pos + t, s.max_ctx)));
        }
        if n_out > t {
            return Err(e("more rows asked than tokens"));
        }
        self.cur_wide.store(t > 1, Relaxed);
        self.use_arena(t)?;
        if let Some(gs) = &self.guesser {
            gs.take(); // the last token's guesses for its last layers
        }
        let p0 = s.pos;
        let pass_t0 = Instant::now();
        let c0 = (self.counts.vram.load(Relaxed), self.counts.pinned.load(Relaxed), self.counts.file.load(Relaxed));
        let j0 = self.counts.join_ns.load(Relaxed);
        let x = self.embed(&self.cards[0], tokens)?;
        tap("inp_embd", &x)?;
        let (x, grave) = self.run_layers(s, x, t, p0, 0..self.layers.len(), &mut *tap)?;
        self.inject(t, p0, s)?;
        let all = self.head_rows(&x, t, n_out, &mut *tap)?;
        drop(grave);
        if self.pf && t == 1 {
            let mut p = self.pf_tokens.lock().unwrap();
            p.0 += 1;
            p.1 += pass_t0.elapsed().as_secs_f64();
        }
        if let (Some(f), true) = (&self.toklog, t <= 8) {
            use std::io::Write;
            let _ = writeln!(f.lock().unwrap(), "{:.2} {} {} {} {t} {:.2}", pass_t0.elapsed().as_secs_f64() * 1e3, self.counts.vram.load(Relaxed) - c0.0, self.counts.pinned.load(Relaxed) - c0.1, self.counts.file.load(Relaxed) - c0.2, (self.counts.join_ns.load(Relaxed) - j0) as f64 * 1e-6);
        }
        s.pos += t;
        s.last_rows = t;
        let v = self.head.rows;
        Ok((0..n_out).map(|i| all[i * v..(i + 1) * v].to_vec()).collect())
    }

    /// The head for the last `n_out` rows of the hidden state `x` (on the last card)
    fn head_rows(&self, x: &DevBuf, t: usize, n_out: usize, tap: Tap) -> Result<Vec<f32>> {
        let c = self.g.n_embd as usize;
        let cd = self.cards.last().unwrap();
        let xr = x.view((t - n_out) * c * 4, n_out * c * 4)?;
        let xn = DevBuf::f32(&cd.gpu, n_out * c)?;
        self.rms(cd, &xr, &self.out_norm, &xn, n_out, c)?;
        tap("result_norm", &xn)?;
        let logits = DevBuf::f32(&cd.gpu, n_out * self.head.rows)?;
        self.matmul(cd, &self.head, &xn, n_out, &logits)?;
        tap("result_output", &logits)?;
        logits.to_f32()
    }

    /// The layers of `range` on the hidden state `x`; the states the queue may still read come back with the result (freed after the pass)
    fn run_layers(&self, s: &Session, mut x: DevBuf, t: usize, p0: usize, range: std::ops::Range<usize>, tap: Tap) -> Result<(DevBuf, Vec<DevBuf>)> {
        let c = self.g.n_embd as usize;
        let mut grave: Vec<DevBuf> = Vec::new();
        let mut cur = self.owner[range.start];
        for (l, ly) in self.layers.iter().enumerate().take(range.end).skip(range.start) {
            let ci = self.owner[l];
            let cd = &self.cards[ci];
            if ci != cur {
                // the hidden state hops to the next card
                let nx = DevBuf::f32(&cd.gpu, t * c)?;
                let mut stage = vec![0u8; t * c * 4];
                nx.copy_from_peer(&x, &mut stage)?;
                x = nx;
                cur = ci;
            }
            self.capture(l, cd, &x, t, p0)?;
            let m0 = cd.ar().mark();
            let mut tm = Instant::now();
            if t == 1 {
                self.stamp(cd, 0);
            }
            let xn = cd.ar().f32(t * c)?;
            self.rms(cd, &x, &ly.attn_norm, &xn, t, c)?;
            tap(&format!("attn_norm-{l}"), &xn)?;
            self.lap(cd, l, 7, &mut tm);
            let att = self.attention(cd, l, ly, s, &xn, t, p0, &mut *tap)?;
            tm = Instant::now();
            let hn = cd.ar().f32(t * c)?;
            match self.one_fns(t) {
                // SAFETY: all hold c floats.
                Some(f) => {
                    for r in 0..t {
                        // SAFETY: row r of each.
                        ffi::check(unsafe { (f.add_norm)(cd.gpu.raw(), att.fp().add(r * c), att.fp().cast_const().add(r * c), x.fp().cast_const().add(r * c), ly.ffn_norm.fp().cast_const(), hn.fp().add(r * c), c as i64, self.g.rms_eps as f32) }, "add norm")?;
                    }
                    if t == 1 {
                        self.stamp(cd, 1);
                    }
                }
                None => {
                    self.add(cd, &att, &x, t * c)?;
                    if t == 1 {
                        self.stamp(cd, 1);
                    }
                    self.rms(cd, &att, &ly.ffn_norm, &hn, t, c)?;
                }
            }
            tap(&format!("ffn_inp-{l}"), &att)?;
            tap(&format!("ffn_norm-{l}"), &hn)?;
            self.lap(cd, l, 7, &mut tm);
            let f = match &ly.ffn {
                Ffn::Dense(d) => {
                    let o = self.dense(cd, d, &hn, t)?;
                    self.lap(cd, l, 6, &mut tm);
                    o
                }
                Ffn::Moe(m) => {
                    let nb = if t < 8 { Some(&cd.flip[l % 2]) } else { None };
                    let o = self.moe(cd, l, m, &hn, &att, nb, t, &mut *tap)?;
                    tm = Instant::now();
                    o
                }
            };
            tap(&format!("ffn_out-{l}"), &f)?;
            let nx = if self.one_fns(t).is_some() && matches!(ly.ffn, Ffn::Moe(_)) {
                // the fused end of the layer wrote the output into the card's flip buffer
                f
            } else {
                self.add(cd, &f, &att, t * c)?;
                tap(&format!("l_out-{l}"), &f)?;
                let nx = if t < 8 { cd.flip[l % 2].view(0, t * c * 4)? } else { DevBuf::f32(&cd.gpu, t * c)? };
                nx.copy_within(0, &f, 0, t * c * 4)?;
                nx
            };
            if t == 1 {
                self.stamp(cd, 5);
            }
            if t >= 8 || self.pf {
                cd.gpu.sync()?;
            }
            // the queue may still read the old hidden state (one-token passes run on without a sync): freed after the pass
            let old = std::mem::replace(&mut x, nx);
            if t < 8 {
                grave.push(old);
            }
            cd.ar().rewind(m0);
            self.lap(cd, l, 7, &mut tm);
            // NS_MM31_FORCE=DIR (Debug): the layer's output replaced by the reference dump's, so the next layer is
            // compared on the reference's own input (exactness per layer, not the noise of 60 layers added up)
            // (wide passes only: at one token the dump's layer 59, one row, would replace the output and the decode line would measure nothing)
            if let Some(dir) = std::env::var_os("NS_MM31_FORCE").filter(|_| t > 1) {
                let path = std::path::Path::new(&dir).join(format!("l_out-{l}.f32"));
                if let Ok(raw) = std::fs::read(&path) {
                    if raw.len() == t * c * 4 {
                        x.write(0, &raw)?;
                    }
                }
            }
        }
        if range.end == self.layers.len() {
            self.capture(range.end, self.cards.last().unwrap(), &x, t, p0)?;
        }
        Ok((x, grave))
    }

    /// The hidden state going into layer `l`, when it is a target of the drafter: into the features on the last card, or read to the host on the first
    fn capture(&self, l: usize, cd: &Card, x: &DevBuf, t: usize, p0: usize) -> Result<()> {
        let Some(d) = &self.ds else { return Ok(()) };
        let Some(k) = d.targets.iter().position(|v| *v == l) else { return Ok(()) };
        let c = self.g.n_embd as usize;
        let last = self.cards.last().unwrap();
        if std::ptr::eq(cd, last) {
            let mut f = self.ds_f.lock().unwrap();
            if f.as_ref().is_none_or(|b| b.0.floats() < t * d.targets.len() * c) {
                // from the arena (a pass's first capture on this card, below the layers' own marks; inject gives it back)
                let m = cd.ar().mark();
                *f = Some((cd.ar().f32(t * d.targets.len() * c)?, m));
            }
            let one = self.k.silo_one.as_ref().ok_or_else(|| e("the drafter needs the silo"))?;
            // SAFETY: x [t, c], the features [t, targets x c].
            ffi::check(unsafe { (one.put_cols)(cd.gpu.raw(), x.fp().cast_const(), f.as_ref().unwrap().0.fp(), t as i64, c as i64, (d.targets.len() * c) as i64, (k * c) as i64) }, "put_cols")?;
        } else {
            let v = x.view(0, t * c * 4)?.to_f32()?;
            self.ds_caps.lock().unwrap().entry(p0).or_default().push((k, v));
        }
        Ok(())
    }

    /// The drafter's caches at positions p0.. from the pass's features (a pass on the last card, after its layers). With NS_MM31_DRAFT_LAZY (default) a
    /// decode pass's features wait in the session, fed by the next drafter pass or once DS_PEND_ROWS wait: a backed-off drafter, or two sessions
    /// decoding (no drafts), feed their caches once in many passes. A prompt pass feeds what waits, then its own rows.
    fn inject(&self, t: usize, p0: usize, s: &Session) -> Result<()> {
        let Some(d) = &self.ds else { return Ok(()) };
        let c = self.g.n_embd as usize;
        let fw = d.targets.len() * c;
        let cd = self.cards.last().unwrap();
        let raw = cd.gpu.raw();
        let one = self.k.silo_one.as_ref().ok_or_else(|| e("the drafter needs the silo"))?;
        let (fbuf, fmark) = self.ds_f.lock().unwrap().take().ok_or_else(|| e("no features"))?;
        let r = self.inject_from(t, p0, s, &fbuf, raw, one, c, fw);
        drop(fbuf);
        cd.ar().rewind(fmark);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn inject_from(&self, t: usize, p0: usize, s: &Session, f: &DevBuf, raw: *mut std::ffi::c_void, one: &ffi::OneFns, c: usize, fw: usize) -> Result<()> {
        let cd = self.cards.last().unwrap();
        if let Some(caps) = self.ds_caps.lock().unwrap().remove(&p0) {
            for (k, v) in caps {
                let m = cd.ar().mark();
                let b = cd.ar().f32(t * c)?;
                // SAFETY: plain floats as bytes.
                b.write(0, unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) })?;
                // SAFETY: as in capture.
                ffi::check(unsafe { (one.put_cols)(raw, b.fp().cast_const(), f.fp(), t as i64, c as i64, fw as i64, (k * c) as i64) }, "put_cols")?;
                cd.gpu.sync()?;
                cd.ar().rewind(m);
            }
        }
        let mut st = s.ds_st.lock().unwrap();
        ds_trim(&mut st, p0);
        if draft_lazy() && t < 8 {
            if st.pend_n + t > DS_PEND_ROWS {
                self.ds_flush(s, &mut st)?;
            }
            if st.pend.is_none() {
                st.pend = Some(DevBuf::f32(&cd.gpu, DS_PEND_ROWS * fw)?);
            }
            if st.pend_n == 0 {
                st.pend_p0 = p0;
            }
            let at = st.pend_n * fw * 4;
            st.pend.as_ref().unwrap().copy_within(at, f, 0, t * fw * 4)?;
            st.pend_n += t;
            return Ok(());
        }
        self.ds_flush(s, &mut st)?;
        self.ds_feed(s, &mut st, f, t, p0)
    }

    /// The features waiting in a session into its drafter caches
    fn ds_flush(&self, s: &Session, st: &mut DsState) -> Result<()> {
        if st.pend_n == 0 {
            return Ok(());
        }
        let (n, p0) = (st.pend_n, st.pend_p0);
        st.pend_n = 0;
        let pend = st.pend.take().ok_or_else(|| e("no waiting features"))?;
        let r = self.ds_feed(s, st, &pend, n, p0);
        st.pend = Some(pend);
        r
    }

    /// Rows [p0, p0 + t) of the drafter's caches from features `f` ([t, targets x c]): fc and its norm, then each layer's k and v. Only the last
    /// `window` rows: the drafter attends to no key further back than that from any later position.
    fn ds_feed(&self, s: &Session, st: &mut DsState, f: &DevBuf, t: usize, p0: usize) -> Result<()> {
        let Some(d) = &self.ds else { return Ok(()) };
        let g = &self.g;
        let (c, kv, hd) = (g.n_embd as usize, g.n_kv_head as usize, g.head_dim as usize);
        let fw = d.targets.len() * c;
        let skip = t.saturating_sub(d.window);
        let (t, p0) = (t - skip, p0 + skip);
        let fv = f.view(skip * fw * 4, t * fw * 4)?;
        self.ds_room(s, st, p0, t)?;
        let at = p0 - st.base;
        let cd = self.cards.last().unwrap();
        let raw = cd.gpu.raw();
        let a = cd.ar();
        let m0 = a.mark();
        let gx = a.f32(t * c)?;
        self.matmul(cd, &d.fc, &fv, t, &gx)?;
        self.rms(cd, &gx, &d.enc_norm, &gx, t, c)?;
        let n_rot = g.n_rot as i64;
        let kd = kv * hd;
        for (dl, (kc, vc)) in d.layers.iter().zip(&s.ds) {
            let mk = a.mark();
            let (kx, vx) = (a.f32(t * kd)?, a.f32(t * kd)?);
            self.matmul(cd, &dl.k, &gx, t, &kx)?;
            self.matmul(cd, &dl.v, &gx, t, &vx)?;
            self.rms(cd, &kx, &dl.k_norm, &kx, t * kv, hd)?;
            // SAFETY: rows as named; the stores inside the caches (slots at..at + t of ds_cap, ds_room checked).
            unsafe {
                ffi::check((self.k.rope)(raw, kx.fp(), t as i64, kv as i64, kd as i64, hd as i64, n_rot, p0 as i64, g.rope_base as f32), "rope k")?;
                ffi::check((self.k.to_f16)(raw, kx.fp(), kc.ptr().cast::<u16>().add(at * kd), (t * kd) as i64), "cache k")?;
                ffi::check((self.k.to_f16)(raw, vx.fp(), vc.ptr().cast::<u16>().add(at * kd), (t * kd) as i64), "cache v")?;
            }
            a.rewind(mk);
        }
        a.rewind(m0);
        Ok(())
    }

    /// Room for positions [p0, p0 + t) in a session's drafter caches: when they run past its window, the `window` positions before p0 move to the
    /// front (the slots now start at p0 - window); a position before the window's start (a rollback or a restore elsewhere) starts it there, its
    /// contents stale until fed (the drafts may be worse; the verify pass keeps the text exact)
    fn ds_room(&self, s: &Session, st: &mut DsState, p0: usize, t: usize) -> Result<()> {
        let Some(d) = &self.ds else { return Ok(()) };
        if p0 >= st.base && p0 + t <= st.base + s.ds_cap {
            return Ok(());
        }
        let nb = p0.saturating_sub(d.window);
        if p0 + t > nb + s.ds_cap {
            return Err(e(format!("the drafter's caches: {t} rows at {p0} do not fit their {} positions", s.ds_cap)));
        }
        if nb > st.base && p0 <= st.base + s.ds_cap {
            let kd = (self.g.n_kv_head * self.g.head_dim) as usize;
            let (from, n) = ((nb - st.base) * kd * 2, (p0 - nb) * kd * 2);
            let cd = self.cards.last().unwrap();
            let a = cd.ar();
            let m = a.mark();
            // through a scratch: the two ranges may overlap
            let tmp = a.bytes(n.max(2))?;
            for (kc, vc) in &s.ds {
                for b in [kc, vc] {
                    tmp.copy_within(0, b, from, n)?;
                    b.copy_within(0, &tmp, 0, n)?;
                }
            }
            a.rewind(m);
        }
        st.base = nb;
        Ok(())
    }

    /// Drafts for the positions after `tail` (committed, fed next at s.pos): one pass of the drafter over [tail, MASK..] at s.pos.., the Markov chain over its rows
    fn draft_in(&self, s: &Session, tail: u32) -> Result<Vec<u32>> {
        let Some(d) = &self.ds else { return Ok(Vec::new()) };
        let rows = draft_tokens(d.block).min(s.max_ctx.saturating_sub(s.pos + 1));
        if rows == 0 || s.pos == 0 {
            return Ok(Vec::new());
        }
        let _w = self.work.lock().unwrap();
        let t_d = Instant::now();
        self.use_arena(1)?;
        let g = &self.g;
        let (c, kv, hd, h) = (g.n_embd as usize, g.n_kv_head as usize, g.head_dim as usize, g.n_head as usize);
        let cd = self.cards.last().unwrap();
        let raw = cd.gpu.raw();
        let one = self.k.silo_one.as_ref().ok_or_else(|| e("the drafter needs the silo"))?;
        let a = cd.ar();
        let m0 = a.mark();
        let n = s.pos;
        let mut st = s.ds_st.lock().unwrap();
        ds_trim(&mut st, n);
        self.ds_flush(s, &mut st)?;
        self.ds_room(s, &mut st, n, rows)?;
        let base = st.base;
        let mut toks = vec![d.mask; rows];
        toks[0] = tail;
        let x = self.embed(cd, &toks)?;
        let (kd, qd) = (kv * hd, h * hd);
        let w0 = (n + rows).saturating_sub(d.window).max(base);
        let keys = n + rows - w0;
        let sp = keys.div_ceil(128);
        for (dl, (kc, vc)) in d.layers.iter().zip(&s.ds) {
            let mk = a.mark();
            let xn = a.f32(rows * c)?;
            self.rms(cd, &x, &dl.attn_norm, &xn, rows, c)?;
            let (q, kx, vx) = (a.f32(rows * qd)?, a.f32(rows * kd)?, a.f32(rows * kd)?);
            self.q_products(cd, &xn, rows, &[(&dl.q, &q), (&dl.k, &kx), (&dl.v, &vx)])?;
            for r in 0..rows {
                let pos = n + r;
                // SAFETY: row r of each, position pos in slot pos - base inside the caches (ds_room checked).
                unsafe {
                    ffi::check((one.post)(raw, q.fp().add(r * qd), kx.fp().add(r * kd), vx.fp().cast_const().add(r * kd), std::ptr::null_mut(), std::ptr::null_mut(), dl.q_norm.fp().cast_const(), dl.k_norm.fp().cast_const(), std::ptr::null(), std::ptr::null(),
                                       kc.ptr().cast::<u16>().add((pos - base) * kd), vc.ptr().cast::<u16>().add((pos - base) * kd), std::ptr::null_mut(), h as i64, kv as i64, 0, hd as i64, g.n_rot as i64, pos as i64, g.rope_base as f32, g.rms_eps as f32), "draft post")?;
                }
            }
            let att = a.f32(rows * qd)?;
            let part = a.f32(rows * kv * sp * 16 * 130)?;
            // SAFETY: the caches hold the keys named (slots from base on); part its size.
            ffi::check(unsafe { (one.attend_block)(raw, q.fp().cast_const(), kc.ptr().cast::<u16>().cast_const(), vc.ptr().cast::<u16>().cast_const(), att.fp(), rows as i64, h as i64, kv as i64, (n - base) as i64, (w0 - base) as i64, sp as i64, part.fp()) }, "draft attention")?;
            let o = a.f32(rows * c)?;
            self.q_products(cd, &att, rows, &[(&dl.o, &o)])?;
            self.add(cd, &x, &o, rows * c)?;
            self.rms(cd, &x, &dl.ffn_norm, &xn, rows, c)?;
            let fe = dl.gate.rows;
            let (gt, up) = (a.f32(rows * fe)?, a.f32(rows * fe)?);
            self.q_products(cd, &xn, rows, &[(&dl.gate, &gt), (&dl.up, &up)])?;
            // SAFETY: rows * fe floats; alpha 1.702 limit 7 (swigluoai); with NS_MM31_DRAFT_SILU=1 a huge limit and alpha 1, the plain silu * (up + 1).
            ffi::check(unsafe { (self.k.swiglu_oai)(raw, gt.fp(), up.fp(), gt.fp(), (rows * fe) as i64, if d.silu { 1.0 } else { 1.702 }, if d.silu { 1e30 } else { 7.0 }) }, "draft swiglu")?;
            self.q_products(cd, &gt, rows, &[(&dl.down, &o)])?;
            self.add(cd, &x, &o, rows * c)?;
            a.rewind(mk);
        }
        // the head, then the Markov chain
        let xn = a.f32(rows * c)?;
        self.rms(cd, &x, &d.norm, &xn, rows, c)?;
        let logits = a.f32(rows * self.head.rows)?;
        self.matmul(cd, &self.head, &xn, rows, &logits)?;
        let v = self.head.rows;
        let (bias, row, best) = (a.f32(v)?, a.f32(d.w2.cols)?, a.bytes(4)?);
        let pmin = draft_pmin();
        let embd = if pmin > 0.0 && !d.conf.is_empty() { Some(xn.to_f32()?) } else { None };
        let mut out = Vec::with_capacity(rows);
        let mut prev = tail as usize;
        for r in 0..rows {
            // markov_w1's row of the token before: Q8_0, 34 bytes (half d, 32 int8) a 32 values
            let bytes = &d.w1[prev * d.w1_row..(prev + 1) * d.w1_row];
            let vals: Vec<u8> = bytes.chunks_exact(34).flat_map(|b| {
                let dd = half_to_f32(u16::from_le_bytes([b[0], b[1]]));
                b[2..].iter().map(move |q| dd * (*q as i8) as f32).collect::<Vec<f32>>()
            }).flat_map(|v| v.to_le_bytes()).collect();
            if let Some(em) = &embd {
                let w1v: Vec<f32> = vals.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let mut z = d.conf_b;
                for (w, x) in d.conf.iter().zip(em[r * c..(r + 1) * c].iter().chain(w1v.iter())) {
                    z += w * x;
                }
                let p = 1.0 / (1.0 + (-z).exp());
                if p < pmin {
                    break;
                }
            }
            row.write(0, &vals)?;
            self.q_products(cd, &row, 1, &[(&d.w2, &bias)])?;
            // SAFETY: logits row r and bias hold v floats, best one int.
            ffi::check(unsafe { (one.argmax_add)(raw, logits.fp().cast_const().add(r * v), bias.fp().cast_const(), v as i64, best.ptr().cast::<i32>()) }, "argmax")?;
            let mut bb = [0u8; 4];
            best.read(0, &mut bb)?;
            prev = i32::from_le_bytes(bb).max(0) as usize;
            out.push(prev as u32);
        }
        a.rewind(m0);
        self.counts.draft_ns.fetch_add(t_d.elapsed().as_nanos() as u64, Relaxed);
        self.counts.draft_n.fetch_add(1, Relaxed);
        Ok(out)
    }

    /// Tokens drafted a step
    pub fn draft_count(&self) -> usize {
        self.ds.as_ref().map_or(0, |d| draft_tokens(d.block))
    }

    /// A long prompt with the two cards working at once: the first card's layers on a chunk while the second card has the chunk before (the host carries the hidden
    /// states between them; each card's chunks stay in order, so its caches fill as in the plain loop). NS_MM31_PIPE=0: chunk after chunk. The stage's taps are not called.
    fn feed_pipe(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync)) -> Result<(usize, Vec<f32>)> {
        let _w = self.work.lock().unwrap();
        let split = self.cards[0].layers.end;
        let n = self.layers.len();
        let c = self.g.n_embd as usize;
        let chunk = prefill_chunk();
        if s.pos + tokens.len() > s.max_ctx {
            return Err(e(format!("the context is full ({} of {})", s.pos + tokens.len(), s.max_ctx)));
        }
        self.cur_wide.store(true, Relaxed);
        self.use_arena(chunk)?;
        let start = s.pos;
        let sess: &Session = s;
        let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<f32>, usize, usize)>(1);
        let (done, logits, last) = std::thread::scope(|sc| -> Result<(usize, Vec<f32>, usize)> {
            let first = sc.spawn(move || -> Result<()> {
                let mut none = |_: &str, _: &DevBuf| -> nextsycl_core::Result<()> { Ok(()) };
                let mut done = 0usize;
                for ch in tokens.chunks(chunk) {
                    if done > 0 && stop(done) {
                        break;
                    }
                    let x = self.embed(&self.cards[0], ch)?;
                    let (x, grave) = self.run_layers(sess, x, ch.len(), start + done, 0..split, &mut none)?;
                    let h = x.to_f32()?;
                    drop(grave);
                    if tx.send((h, ch.len(), start + done)).is_err() {
                        break;
                    }
                    done += ch.len();
                }
                Ok(())
            });
            let mut none = |_: &str, _: &DevBuf| -> nextsycl_core::Result<()> { Ok(()) };
            let cd = &self.cards[1];
            let (mut done, mut logits, mut last) = (0usize, Vec::new(), 0usize);
            let mut res: Result<()> = Ok(());
            for (h, t, p0) in rx.iter() {
                let step = (|| -> Result<Vec<f32>> {
                    let nx = DevBuf::f32(&cd.gpu, t * c)?;
                    // SAFETY: plain floats viewed as their bytes.
                    nx.write(0, unsafe { std::slice::from_raw_parts(h.as_ptr().cast::<u8>(), h.len() * 4) })?;
                    let (x, grave) = self.run_layers(sess, nx, t, p0, split..n, &mut none)?;
                    self.inject(t, p0, sess)?;
                    let r = self.head_rows(&x, t, 1, &mut none)?;
                    drop(grave);
                    Ok(r)
                })();
                match step {
                    Ok(r) => {
                        logits = r;
                        done += t;
                        last = t;
                    }
                    Err(x) => {
                        res = Err(x);
                        break;
                    }
                }
            }
            // the receiver goes first, so a first card blocked on a send after an error ends too
            drop(rx);
            first.join().unwrap_or_else(|_| Err(e("the first card's thread panicked")))?;
            res?;
            Ok((done, logits, last))
        })?;
        s.pos = start + done;
        s.last_rows = last;
        Ok((done, logits))
    }

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        if std::env::var("NS_MM31_KBENCH").is_ok_and(|v| v == "1") {
            self.kernel_bench()?;
        }
        let g = &self.g;
        let (kv, hd) = (g.n_kv_head as usize, g.head_dim as usize);
        let il = g.indexer.key_len as usize;
        for cd in &self.cards {
            let mine = &self.layers[cd.layers.clone()];
            let n_sparse = mine.iter().filter(|l| l.idx.is_some()).count();
            let need = (mine.len() * 2 * max_ctx * kv * hd * 2 + n_sparse * max_ctx * il * 2) as u64;
            let (total, free) = cd.gpu.memory()?;
            let free = free.unwrap_or(total);
            if need + (1536 << 20) > free {
                return Err(e(format!("{}: a session of {max_ctx} tokens needs {:.2} GiB; {:.2} GiB are free (1.5 GiB kept spare)", cd.gpu.name, need as f64 / GIB as f64,
                                     free as f64 / GIB as f64)));
            }
        }
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut ik = Vec::new();
        for (l, ly) in self.layers.iter().enumerate() {
            let gpu = &self.cards[self.owner[l]].gpu;
            k.push(DevBuf::new(gpu, max_ctx * kv * hd * 2)?);
            v.push(DevBuf::new(gpu, max_ctx * kv * hd * 2)?);
            ik.push(if ly.idx.is_some() { Some(DevBuf::new(gpu, max_ctx * il * 2)?) } else { None });
        }
        let mut ds_c = Vec::new();
        let ds_cap = self.ds.as_ref().map_or(0, |d| draft_cap(max_ctx, d.window, d.block));
        if let Some(d) = &self.ds {
            let gpu = &self.cards.last().unwrap().gpu;
            for _ in &d.layers {
                let n = ds_cap * kv * hd * 2;
                ds_c.push((DevBuf::new(gpu, n)?, DevBuf::new(gpu, n)?));
            }
        }
        Ok(Session { pos: 0, max_ctx, k, v, ik, ds: ds_c, ds_cap, ds_st: Mutex::new(DsState::default()), last_rows: 0 })
    }

    pub fn reset_session(&self, s: &mut Session) -> Result<()> {
        s.pos = 0;
        s.last_rows = 0;
        s.ds_st.lock().unwrap().pend_n = 0;
        Ok(())
    }

    pub fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        let g = &self.g;
        let (kv, hd, il) = (g.n_kv_head as usize, g.head_dim as usize, g.indexer.key_len as usize);
        for l in 0..self.layers.len() {
            dst.k[l].copy_within(0, &src.k[l], 0, src.pos * kv * hd * 2)?;
            dst.v[l].copy_within(0, &src.v[l], 0, src.pos * kv * hd * 2)?;
            if let (Some(d), Some(sr)) = (&dst.ik[l], &src.ik[l]) {
                d.copy_within(0, sr, 0, src.pos * il * 2)?;
            }
        }
        for cd in &self.cards {
            cd.gpu.sync()?;
        }
        dst.pos = src.pos;
        dst.last_rows = 0;
        dst.ds_st.lock().unwrap().pend_n = 0;
        Ok(())
    }

    pub fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        self.image_rows_for(tokens)?;
        // NS_MM31_PIPE=0: the chunks one after the other (with the stages' taps, for `check` with a small chunk)
        if self.cards.len() == 2 && tokens.len() > prefill_chunk() && std::env::var("NS_MM31_PIPE").map_or(true, |v| v != "0") {
            return self.feed_pipe(s, tokens, stop);
        }
        let mut logits = Vec::new();
        let mut done = 0;
        for c in tokens.chunks(prefill_chunk()) {
            if done > 0 && stop(done) {
                break;
            }
            logits = self.pass(s, c, 1, &mut *tap)?.pop().unwrap_or_default();
            done += c.len();
        }
        Ok((done, logits))
    }

    pub fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        self.image_rows_for(tokens)?;
        self.pass(s, tokens, n_out, tap)
    }

    pub fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        if keep > s.last_rows {
            return Err(e("rollback past the last pass"));
        }
        s.pos = s.pos - s.last_rows + keep;
        s.last_rows = keep;
        Ok(())
    }

    pub fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(s, &[*t], 1, &mut *tap)?.pop().unwrap_or_default());
        }
        Ok(out)
    }

    /// The next committed token(s): drawn from the prompt's logits, or after feeding the one committed before, with the drafts checked in the same pass (exact: a row after
    /// a draft is kept only when the row before chose that draft)
    pub fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        match (d.logits.take(), d.next.take()) {
            (Some(l), _) => {
                let y = smp.sample(&l);
                if let Some(ec) = d.echo.as_mut() {
                    ec.extend(&[y]);
                }
                d.next = Some(y);
                Ok(vec![y])
            }
            (None, Some(x)) => {
                let step0 = Instant::now();
                let p0 = s.pos;
                // copy drafts (NS_MM31_ECHO): a copy chain from the conversation when the planner expects it to keep more tokens a millisecond
                // than the drafter's steps (or plain decode) - then no drafter pass this step (its features wait in the session: the lazy feed)
                let (copy, chain) = self.plan_copy(s, d);
                let copying = copy.is_some();
                // a drafter pass costs ~9 ms whether its confidence head lets a draft through or not: after NS_MM31_DRAFT_BACKOFF passes in a row that
                // drafted nothing (default 2; 0: a pass every step) the next 1, 3, 7, 15 steps go without one; a pass that drafts ends the backoff
                let drafts = if let Some(c) = copy {
                    c
                } else if d.idle > 0 {
                    d.idle -= 1;
                    Vec::new()
                } else {
                    let v = self.draft_in(s, x)?;
                    if v.is_empty() && self.ds.is_some() && draft_backoff() > 0 {
                        // the passes before backing off, then 1, 3, 7, 15 steps without one
                        d.empty = (d.empty + 1).min(draft_backoff() + 3);
                        d.idle = (1 << (d.empty + 1).saturating_sub(draft_backoff())) - 1;
                    } else {
                        d.empty = 0;
                    }
                    v
                };
                d.drafted += drafts.len() as u64;
                let mut toks = vec![x];
                toks.extend(&drafts);
                let rows = self.pass(s, &toks, toks.len(), tap)?;
                let mut out = Vec::new();
                for (i, l) in rows.iter().enumerate() {
                    let y = smp.sample(l);
                    out.push(y);
                    if drafts.get(i) != Some(&y) {
                        break;
                    }
                    d.accepted += 1;
                }
                let keep = out.len().min(toks.len());
                if keep < toks.len() {
                    self.rollback(s, keep)?;
                }
                if copying {
                    let mut n = self.echo_count.lock().unwrap();
                    n.0 += 1;
                    n.1 += drafts.len() as u64;
                    n.2 += (out.len() - 1).min(drafts.len()) as u64;
                }
                // the planner's measurements (the step: the drafter's pass and the verify pass) and the echo's record: this step's chain against
                // what it committed
                let ms = step0.elapsed().as_secs_f64() * 1e3;
                if let Some(ec) = d.echo.as_mut() {
                    ec.extend(&out);
                    d.plan.record(&chain, &out);
                    d.plan.note(copying, toks.len(), out.len(), ms);
                    if let Some(f) = &self.steplog {
                        use std::io::Write;
                        let kind = if copying { "copy" } else if toks.len() > 1 { "draft" } else { "plain" };
                        let _ = writeln!(f.lock().unwrap(), "{p0} {kind} rows={} kept={} ms={ms:.2} trust={:.2}", toks.len(), out.len(), d.plan.trust());
                    }
                }
                d.next = Some(*out.last().unwrap());
                Ok(out)
            }
            (None, None) => Err(e("a decoder with nothing to draw from")),
        }
    }

    /// The copy chain for this step (None: the drafter's or plain decode) and the echo's chain behind it (the record): the echo's line of
    /// guesses after the conversation cut by the planner (crate::copy)
    fn plan_copy(&self, s: &Session, d: &Decoder) -> (Option<Vec<u32>>, Vec<crate::echo::Vote>) {
        let Some(ec) = d.echo.as_ref().filter(|_| self.echo_rows >= 2) else { return (None, Vec::new()) };
        let depth = (self.echo_rows - 1).min(s.max_ctx.saturating_sub(s.pos + 1));
        if depth == 0 {
            return (None, Vec::new());
        }
        // (a picture's positions are never guessed: a chain stops before one)
        let mut ch = ec.chain(depth);
        if let Some(i) = ch.iter().position(|v| crate::vision::is_image(v.tok)) {
            ch.truncate(i);
        }
        // NS_MM31_ECHO_FIX=N: every chain of at least N - 1 guesses verified at N rows (a timing aid)
        let k = match self.echo_fix {
            Some(fix) => if ch.len() + 1 >= fix { fix - 1 } else { 0 },
            None => d.plan.cut(&ch, depth, false),
        };
        ((k > 0).then(|| ch[..k].iter().map(|v| v.tok).collect()), ch)
    }

    /// Copy drafts' figures: steps, drafts verified, accepted (NS_MM31_ECHO)
    pub fn copy_counts(&self) -> (u64, u64, u64) {
        *self.echo_count.lock().unwrap()
    }

    pub fn save(&self, s: &Session) -> Result<Checkpoint> {
        let g = &self.g;
        let (kv, hd, il) = (g.n_kv_head as usize, g.head_dim as usize, g.indexer.key_len as usize);
        let mut parts = Vec::new();
        let mut bytes = 0;
        for l in 0..self.layers.len() {
            for (b, w) in [(&s.k[l], kv * hd * 2), (&s.v[l], kv * hd * 2)] {
                let mut h = vec![0u8; s.pos * w];
                b.read(0, &mut h)?;
                bytes += h.len();
                parts.push(h);
            }
            let mut h = Vec::new();
            if let Some(b) = &s.ik[l] {
                h = vec![0u8; s.pos * il * 2];
                b.read(0, &mut h)?;
            }
            bytes += h.len();
            parts.push(h);
        }
        Ok(Checkpoint { pos: s.pos, bytes, parts })
    }

    pub fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        if ck.parts.len() != self.layers.len() * 3 {
            return Err(e("a checkpoint of another layout"));
        }
        for l in 0..self.layers.len() {
            s.k[l].write(0, &ck.parts[l * 3])?;
            s.v[l].write(0, &ck.parts[l * 3 + 1])?;
            if let Some(b) = &s.ik[l] {
                b.write(0, &ck.parts[l * 3 + 2])?;
            }
        }
        s.pos = ck.pos;
        s.last_rows = 0;
        s.ds_st.lock().unwrap().pend_n = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{f32_to_half, half_to_f32};

    /// float32 -> half rounds to nearest even and comes back exact for every half value
    #[test]
    fn half_round_trip() {
        for h in 0u16..=0xffff {
            let v = half_to_f32(h);
            if v.is_nan() {
                assert!(half_to_f32(f32_to_half(v)).is_nan());
                continue;
            }
            assert_eq!(f32_to_half(v), h, "{h:#06x} ({v})");
        }
        // ties to even, overflow, underflow
        assert_eq!(f32_to_half(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f32_to_half(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_half(1e6), 0x7c00);
        assert_eq!(f32_to_half(-1e-9), 0x8000);
    }
}
