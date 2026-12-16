//! Measurement traces (default off; nothing changes without their switches):
//!
//! - NS_DS41_TRACE_EXPERTS=path: decode's expert placement, one JSON line an event - each store's state at its first decode
//!   event ("S": its VRAM and host slots' experts and ticks, the free host slots, the usable VRAM slots), each decode
//!   layer's demand on a store ("E": the experts, the tier each was found in - V VRAM, P VRAM by a prefetch, R pinned host,
//!   A the file read ahead, F the file staged here - the slots' moves, the host's time in the ensure and in its file
//!   reads), each prefetch ("P": the guess's wanted list, its limit, the moves) and each read ahead ("A"). An offline replay
//!   (the round-5 harness's replay.py) reruns the stores' policies on the demands.
//! - NS_DS41_BD_DUMP=path (with NS_DS41_BREAKDOWN): the breakdown's segments a token a card, one line a token.
//! - NS_DS41_WAVE_TRACE=1: a prompt pass's waves' blocking on file reads: the host's waits, of them the time other reads of
//!   the layer were done and (NS_PROFILE=gpu) the GPU had run dry - NS_PROFILE reports them.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

fn path_of(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.is_empty() && v != "0")
}

pub fn experts_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| path_of("NS_DS41_TRACE_EXPERTS").is_some())
}

pub fn bd_dump_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| path_of("NS_DS41_BD_DUMP").is_some())
}

pub fn wave_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_WAVE_TRACE").is_ok_and(|v| v != "0"))
}

struct Sink {
    path: String,
    buf: String,
    opened: bool,
}

static XT: Mutex<Option<Sink>> = Mutex::new(None);
static BD: Mutex<Option<Sink>> = Mutex::new(None);

fn put(m: &Mutex<Option<Sink>>, key: &str, line: &str) {
    let mut g = m.lock().unwrap();
    let Some(path) = g.as_ref().map(|s| s.path.clone()).or_else(|| path_of(key)) else { return };
    let s = g.get_or_insert_with(|| Sink { path, buf: String::new(), opened: false });
    s.buf.push_str(line);
    s.buf.push('\n');
    if s.buf.len() > (4 << 20) {
        drain(s);
    }
}

fn drain(s: &mut Sink) {
    use std::io::Write;
    let f = if s.opened { std::fs::OpenOptions::new().append(true).open(&s.path) } else { std::fs::File::create(&s.path) };
    match f {
        Ok(mut f) => {
            let _ = f.write_all(s.buf.as_bytes());
            s.opened = true;
        }
        Err(e) => eprintln!("[trace {}: {e}]", s.path),
    }
    s.buf.clear();
}

/// A line of the expert trace
pub fn experts(line: &str) {
    put(&XT, "NS_DS41_TRACE_EXPERTS", line);
}

/// A line of the breakdown dump
pub fn bd(line: &str) {
    put(&BD, "NS_DS41_BD_DUMP", line);
}

/// Both traces written out (the report's end, and every 32 decode steps)
pub fn flush() {
    for m in [&XT, &BD] {
        if let Some(s) = m.lock().unwrap().as_mut() {
            if !s.buf.is_empty() {
                drain(s);
            }
        }
    }
}

/// NS_DS41_WAVE_TRACE's counters: the waves' blocking waits for a file read (ns, count), of it the time another read of
/// the layer was done, the time the GPU had run dry (NS_PROFILE=gpu), both at once; the waits for a pinned slot's last copy
pub static W_BLOCK_NS: AtomicU64 = AtomicU64::new(0);
pub static W_BLOCK_N: AtomicU64 = AtomicU64::new(0);
pub static W_READY_NS: AtomicU64 = AtomicU64::new(0);
pub static W_IDLE_NS: AtomicU64 = AtomicU64::new(0);
pub static W_BOTH_NS: AtomicU64 = AtomicU64::new(0);
pub static W_IDLE_KNOWN: AtomicU64 = AtomicU64::new(0);
pub static W_SLOT_NS: AtomicU64 = AtomicU64::new(0);
/// of the slot waits, the time the GPU had run dry (NS_PROFILE=gpu), and the waits whose GPU state is known
pub static W_SLOT_IDLE_NS: AtomicU64 = AtomicU64::new(0);
pub static W_SLOT_N: AtomicU64 = AtomicU64::new(0);
/// per GPU (0, 1): the same three times
pub static W_GPU: [[AtomicU64; 4]; 2] = [const { [const { AtomicU64::new(0) }; 4] }; 2];

/// One blocking wait's parts booked: `wait` its length, `ready` / `idle` the ns from its start at which another read was
/// done / the GPU ran dry (None: not during it)
pub fn book(gpu: usize, wait: u64, ready: Option<u64>, idle: Option<u64>, idle_known: bool) {
    let r = Ordering::Relaxed;
    let part = |from: Option<u64>| from.map_or(0, |f| wait.saturating_sub(f));
    let both = match (ready, idle) {
        (Some(a), Some(b)) => wait.saturating_sub(a.max(b)),
        _ => 0,
    };
    W_BLOCK_NS.fetch_add(wait, r);
    W_BLOCK_N.fetch_add(1, r);
    W_READY_NS.fetch_add(part(ready), r);
    W_IDLE_NS.fetch_add(part(idle), r);
    W_BOTH_NS.fetch_add(both, r);
    if idle_known {
        W_IDLE_KNOWN.fetch_add(1, r);
    }
    let g = &W_GPU[gpu.min(1)];
    g[0].fetch_add(wait, r);
    g[1].fetch_add(part(ready), r);
    g[2].fetch_add(part(idle), r);
    g[3].fetch_add(both, r);
}

/// The report's lines (NS_DS41_WAVE_TRACE)
pub fn wave_report() -> Vec<String> {
    let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
    let s = |a: &AtomicU64| ld(a) as f64 * 1e-9;
    let mut v = vec![format!(
        "[prompt waves (NS_DS41_WAVE_TRACE): blocked {:.3} s in {} waits for file reads; of it another read of the layer done {:.3} s, the GPU dry {:.3} s, both {:.3} s (GPU state known for {} waits); waits for a pinned slot's last copy {:.3} s, of it the GPU dry {:.3} s ({} waits stamped)]",
        s(&W_BLOCK_NS), ld(&W_BLOCK_N), s(&W_READY_NS), s(&W_IDLE_NS), s(&W_BOTH_NS), ld(&W_IDLE_KNOWN), s(&W_SLOT_NS), s(&W_SLOT_IDLE_NS), ld(&W_SLOT_N))];
    for (i, g) in W_GPU.iter().enumerate() {
        v.push(format!("[  GPU {i}: blocked {:.3} s, another read done {:.3} s, GPU dry {:.3} s, both {:.3} s]", s(&g[0]), s(&g[1]), s(&g[2]), s(&g[3])));
    }
    v
}

/// A GPU's waves under NS_DS41_WAVE_TRACE: the layer its waves are on, the file experts (their index in the layer's
/// list) already copied up, and its waits whose GPU stamp is still to be read (wait ns, another read done at, stamp)
#[derive(Default)]
struct WaveGpu {
    layer: Option<u64>,
    consumed: std::collections::HashSet<usize>,
    pend: Vec<(u64, Option<u64>, i64)>,
    /// slot waits whose stamp is still to be read (wait ns, stamp)
    slots: Vec<(u64, i64)>,
}

static WS: Mutex<Vec<WaveGpu>> = Mutex::new(Vec::new());

fn with_gpu<T>(gpu: usize, f: impl FnOnce(&mut WaveGpu) -> T) -> T {
    let mut g = WS.lock().unwrap();
    while g.len() <= gpu {
        g.push(WaveGpu::default());
    }
    f(&mut g[gpu])
}

/// The waits whose stamps are pending booked: `times` gives a stamp's (submitted, started, ended) device ns
fn resolve_slots(slots: Vec<(u64, i64)>, times: &dyn Fn(i64) -> Option<(u64, u64, u64)>) {
    for (wait, t) in slots {
        if let Some((sub, start, _)) = times(t) {
            let dry = start.saturating_sub(sub);
            W_SLOT_IDLE_NS.fetch_add(wait.saturating_sub(dry), Ordering::Relaxed);
            W_SLOT_N.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// A wait for a pinned slot's last copy (`stamp`: queued at its start, NS_PROFILE=gpu)
pub fn slot_wait(gpu: usize, wait: u64, stamp: Option<i64>) {
    W_SLOT_NS.fetch_add(wait, Ordering::Relaxed);
    if let Some(t) = stamp {
        with_gpu(gpu, |w| w.slots.push((wait, t)));
    }
}

fn resolve(gpu: usize, pend: Vec<(u64, Option<u64>, i64)>, times: &dyn Fn(i64) -> Option<(u64, u64, u64)>) {
    for (wait, ready, t) in pend {
        match times(t) {
            Some((sub, start, _)) => {
                let dry = start.saturating_sub(sub);
                book(gpu, wait, ready, (dry < wait).then_some(dry), true);
            }
            None => book(gpu, wait, ready, None, false),
        }
    }
}

/// A wave of layer `l` starts on `gpu`: a new layer forgets the last one's copied experts and books its waits (their stamps
/// are done: the routing of this layer read the GPU's results back)
pub fn wave_layer(gpu: usize, l: u64, times: &dyn Fn(i64) -> Option<(u64, u64, u64)>) {
    let (pend, slots) = with_gpu(gpu, |w| {
        if w.layer == Some(l) {
            return (Vec::new(), Vec::new());
        }
        w.layer = Some(l);
        w.consumed.clear();
        (std::mem::take(&mut w.pend), std::mem::take(&mut w.slots))
    });
    resolve(gpu, pend, times);
    resolve_slots(slots, times);
}

/// Every pending wait booked (the report)
pub fn wave_end(gpu: usize, times: &dyn Fn(i64) -> Option<(u64, u64, u64)>) {
    let (pend, slots) = with_gpu(gpu, |w| (std::mem::take(&mut w.pend), std::mem::take(&mut w.slots)));
    resolve(gpu, pend, times);
    resolve_slots(slots, times);
}

pub fn wave_consumed(gpu: usize, k: usize) {
    with_gpu(gpu, |w| w.consumed.insert(k));
}

pub fn wave_is_consumed(gpu: usize, k: usize) -> bool {
    with_gpu(gpu, |w| w.consumed.contains(&k))
}

/// A blocking wait of `wait` ns, another read done `ready` ns into it, and the stamp queued at its start (None: no GPU
/// profiling, the GPU's state unknown)
pub fn wave_block(gpu: usize, wait: u64, ready: Option<u64>, stamp: Option<i64>) {
    match stamp {
        Some(t) => with_gpu(gpu, |w| w.pend.push((wait, ready, t))),
        None => book(gpu, wait, ready, None, false),
    }
}

/// NS_PROFILE=gpu (the queues keep timestamps)
pub fn gpu_profile() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_PROFILE").is_ok_and(|v| v == "gpu"))
}
