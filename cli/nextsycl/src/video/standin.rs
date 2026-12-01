//! H3's stand-in text encoder's donor (crates/h3/src/standin.rs): a Qwen3.5 / Qwen3.8 GGUF run by the language kind's
//! qwen35 engine as a text encoder (`Qwen35::load_encoder`, `hidden_rows`, `set_lora`). The foundation may not name an
//! engine (CONTRIBUTING rule 4), so the program hands H3 this opener (`install`, before a video engine loads).
//!
//! The video process's kernel library (libnextsycl-video.so) carries the qwen35 engine's kernels and the generic ones
//! it binds (kernels/build.sh), so the engine binds there as it does in the language kind's.

use std::path::Path;

use nextsycl_llm_qwen35::engine::{HostLora, Proj, Qwen35, Session};
use nextsycl_video_h3::standin as si;

/// Installs the opener into H3 (idempotent)
pub fn install() {
    si::install(open);
}

fn proj(p: si::Proj) -> Proj {
    match p {
        si::Proj::Q => Proj::Q,
        si::Proj::K => Proj::K,
        si::Proj::V => Proj::V,
        si::Proj::O => Proj::O,
        si::Proj::Gate => Proj::Gate,
        si::Proj::Up => Proj::Up,
        si::Proj::Down => Proj::Down,
    }
}

fn h3e(e: nextsycl_core::Error) -> nextsycl_video_h3::Error {
    nextsycl_video_h3::Error(e.0)
}

/// The engine as H3's `Donor`: one session, reset for each prompt
struct Donor<'g> {
    m: Qwen35<'g>,
    s: std::cell::RefCell<Session>,
    gpu: std::sync::Arc<nextsycl_core::Gpu>,
}

impl si::Donor for Donor<'_> {
    fn width(&self) -> usize {
        self.m.g.n_embd
    }
    fn layers(&self) -> usize {
        self.m.g.layers
    }
    fn set_lora(&self, adds: Vec<(usize, si::Proj, si::HostLora)>) -> nextsycl_video_h3::Result<u64> {
        let adds = adds.into_iter().map(|(l, p, h)| (l, proj(p), HostLora { a: h.a, b: h.b, rank: h.rank, scale: h.scale })).collect();
        self.m.set_lora(adds).map_err(h3e)
    }
    fn hidden(&self, ids: &[u32], taps: &[String], cancel: &dyn Fn() -> bool) -> nextsycl_video_h3::Result<Vec<Vec<f32>>> {
        let width = self.m.g.n_embd;
        let mut s = self.s.borrow_mut();
        self.m.reset_session(&mut s).map_err(h3e)?;
        let mut at: Vec<Vec<f32>> = taps.iter().map(|_| Vec::with_capacity(ids.len() * width)).collect();
        for c in ids.chunks(self.m.prefill_chunk().max(1)) {
            if cancel() {
                return Err(nextsycl_video_h3::Error("cancelled".into()));
            }
            let mut bad = None;
            let mut tap = |name: &str, b: &nextsycl_core::DevBuf| -> nextsycl_core::Result<()> {
                if let Some(j) = taps.iter().position(|t| t == name) {
                    let v = b.to_f32()?;
                    if v.len() != c.len() * width {
                        bad = Some(format!("{name}: {} values for {} rows", v.len(), c.len()));
                    }
                    at[j].extend(v);
                }
                Ok(())
            };
            self.m.hidden_rows(&mut s, c, &mut tap).map_err(h3e)?;
            if let Some(b) = bad {
                return Err(nextsycl_video_h3::Error(b));
            }
        }
        Ok(at)
    }
    fn card_used(&self) -> Option<u64> {
        self.gpu.memory().ok().and_then(|(t, f)| f.map(|f| t.saturating_sub(f)))
    }
}

/// `standin::OpenDonor`: the GGUF loaded as a text encoder on card `gpu` (its own context), handed to `run`, dropped
fn open(path: &Path, gpu: usize, ctx: usize, log: &mut dyn FnMut(String), run: &mut dyn FnMut(&dyn si::Donor) -> nextsycl_video_h3::Result<()>)
        -> nextsycl_video_h3::Result<()> {
    let f = nextsycl_gguf::Gguf::open(path).map_err(|e| nextsycl_video_h3::Error(e.0))?;
    let g = nextsycl_core::Gpu::open(gpu).map_err(h3e)?;
    let m = Qwen35::load_encoder(&f, &g, ctx, log).map_err(h3e)?;
    let s = m.session(ctx).map_err(h3e)?;
    let d = Donor { m, s: std::cell::RefCell::new(s), gpu: g };
    run(&d)
}
