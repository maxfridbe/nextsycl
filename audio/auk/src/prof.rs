//! NS_AUK_PROFILE: each timed part run alone (the queue drained before and after it), summed by name, with the
//! floating-point operations its shapes imply, in a table after the request. The drains cost a little: the table is for
//! finding where the time goes, not for the run's own speed.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use nextsycl_core::{Gpu, Result};

#[derive(Default, Clone, Copy)]
struct Stat {
    seconds: f64,
    flops: f64,
    calls: u64,
}

static MODE: AtomicU8 = AtomicU8::new(0);
static STATS: Mutex<BTreeMap<String, Stat>> = Mutex::new(BTreeMap::new());

/// The engine's profile setting (NS_AUK_PROFILE, or the load's): 1 the parts timed alone (tables), steps only the stage and
/// step times (no drains inside)
pub fn init(setting: Option<&str>) {
    let v = setting.map(str::to_string).or_else(|| std::env::var("NS_AUK_PROFILE").ok());
    MODE.store(match v.as_deref() { Some("steps") => 2, Some("0") | Some("") | None => 0, Some(_) => 1 }, Ordering::Relaxed);
}

pub fn on() -> bool {
    MODE.load(Ordering::Relaxed) == 1
}

/// any profile mode: print the stage and step times
pub fn any() -> bool {
    MODE.load(Ordering::Relaxed) != 0
}

/// `f` timed alone as `what` (its FLOPs), when profiling; else just run
pub fn timed<T>(gpu: &Gpu, what: &str, flops: f64, f: impl FnOnce() -> Result<T>) -> Result<T> {
    if !on() {
        return f();
    }
    gpu.sync()?;
    let t0 = Instant::now();
    let r = f()?;
    gpu.sync()?;
    let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let e = s.entry(what.to_string()).or_default();
    e.seconds += t0.elapsed().as_secs_f64();
    e.flops += flops;
    e.calls += 1;
    Ok(r)
}

/// The table since the last one (then cleared)
pub fn table(title: &str) -> Vec<String> {
    let mut s = STATS.lock().unwrap_or_else(|e| e.into_inner());
    if s.is_empty() {
        return Vec::new();
    }
    let total: f64 = s.values().map(|v| v.seconds).sum();
    let mut rows: Vec<(String, Stat)> = s.iter().map(|(k, v)| (k.clone(), *v)).collect();
    rows.sort_by(|a, b| b.1.seconds.total_cmp(&a.1.seconds));
    let mut out = vec![format!("auk profile ({title}): {total:.3} s timed"), format!("  {:<28} {:>6} {:>8} {:>6} {:>8}", "part", "calls", "seconds", "share", "TFLOPS")];
    for (k, v) in rows {
        let tf = if v.flops > 0.0 { format!("{:.1}", v.flops / v.seconds.max(1e-9) / 1e12) } else { "-".into() };
        out.push(format!("  {k:<28} {:>6} {:>8.3} {:>5.1}% {tf:>8}", v.calls, v.seconds, 100.0 * v.seconds / total.max(1e-9)));
    }
    s.clear();
    out
}
