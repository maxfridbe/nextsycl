//! Adapted from model3d/budget3d/src/lib.rs at 2b55de1a.
use super::{Arc, Gpu};
const GIB: f64 = 1073741824.;
/// Watches the card's free memory every 50 ms until dropped: the run's peak (every process's use)
pub(crate) struct Peak {
    stop: Arc<std::sync::atomic::AtomicBool>,
    least: Arc<std::sync::atomic::AtomicU64>,
    total: u64,
    t: Option<std::thread::JoinHandle<()>>,
}

impl Peak {
    pub(crate) fn new(gpu: &Arc<Gpu>) -> Peak {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        let stop = Arc::new(AtomicBool::new(false));
        let least = Arc::new(AtomicU64::new(u64::MAX));
        let total = gpu.memory().map(|m| m.0).unwrap_or(0);
        let (s, l, g) = (stop.clone(), least.clone(), gpu.clone());
        let t = std::thread::spawn(move || {
            while !s.load(Ordering::Relaxed) {
                if let Ok((_, Some(f))) = g.memory() {
                    l.fetch_min(f, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        });
        Peak {
            stop,
            least,
            total,
            t: Some(t),
        }
    }
    pub(crate) fn gib(&self) -> f64 {
        let l = self.least.load(std::sync::atomic::Ordering::Relaxed);
        if l == u64::MAX {
            0.0
        } else {
            self.total.saturating_sub(l) as f64 / GIB
        }
    }
}

impl Drop for Peak {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.t.take() {
            let _ = t.join();
        }
    }
}
