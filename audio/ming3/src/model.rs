//! The speech model's loop: the Qwen2 language model reads the prompt rows (text tokens, the speaker's rows, the
//! recording's latents) and gives, a step at a time, a hidden state `z`; the flow-matching DiT turns `z` and the last
//! latent into the next latent (Euler steps with guidance); the stop head reads `z`; the aggregator turns the latent into
//! the language model's next input row.
//!
//! ```text
//!   z -> c = c_embedder(z) -> [ t + c, x_embedder(last latent), x_embedder(y) ] (and the same with c = 0) -> 8 blocks of 3 rows
//!     -> final norm, linear on the last row -> v, v_null -> y += dt (v + cfg (v - v_null))     (10 steps over the EPSS times)
//!   latent y -> [cls, x_embedder(y)] -> 8 blocks of 2 rows -> final norm, linear on the first row -> the next input row
//! ```
//! A step is queued whole and read once (the latent and the stop probability).

use std::collections::HashMap;

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::dit::{Blocks, DCache};
use crate::lm::{Cache, Lm};
use crate::ops::{fp, Lin, Ops, Weights};

mod fast;

pub const LATENT: usize = 64;
pub const WIDTH: usize = 1024;
pub const HID: usize = 896;
/// positions the language model keeps (the reference's MAX_CACHE_LEN)
pub const MAX_CTX: usize = 512;
/// recording latents a prompt may hold (the aggregator's rows are two each)
pub const MAX_LAT: usize = 450;
const EMBED: &str = "model.model.embed_tokens.weight";

/// The precision options from the environment's values (NS_MG3_INT8, NS_MG3_XMX, NS_MG3_FAST): (int8 flow weights, matrix-engine products).
/// Both are off unless asked for; int8 weights need the matrix-engine product (so imply it) and the silo's fast path (off with NS_MG3_FAST=0).
fn options(int8: Option<&str>, xmx: Option<&str>, fast: Option<&str>) -> (bool, bool) {
    let int8 = int8 == Some("1") && fast != Some("0");
    (int8, int8 || xmx == Some("1"))
}

fn options_env() -> (bool, bool) {
    let v = |k: &str| std::env::var(k).ok();
    options(v("NS_MG3_INT8").as_deref(), v("NS_MG3_XMX").as_deref(), v("NS_MG3_FAST").as_deref())
}

/// NS_MG3_INT8=1: the flow transformer's weights as per-row int8 (a precision option, off by default; needs the silo and its fast path)
pub fn int8_option() -> bool {
    options_env().0
}

/// NS_MG3_XMX=1: the flow's products on the matrix engines with half activations (a precision option, off by default; int8 implies it)
pub fn xmx_option() -> bool {
    options_env().1
}

/// The sampler's times: the pruned schedule of `steps` evaluations, swayed (t - (cos(pi t / 2) - 1 + t))
pub fn flow_times(steps: usize) -> Vec<f64> {
    let epss: &[u32] = match steps {
        5 => &[0, 2, 4, 8, 16, 32],
        6 => &[0, 2, 4, 6, 8, 16, 32],
        7 => &[0, 2, 4, 6, 8, 16, 24, 32],
        10 => &[0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32],
        12 => &[0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32],
        16 => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
        _ => &[],
    };
    let t: Vec<f64> = if epss.is_empty() { (0..=steps).map(|i| i as f64 / steps as f64).collect() } else { epss.iter().map(|v| *v as f64 / 32.0).collect() };
    t.iter().map(|t| t - ((std::f64::consts::FRAC_PI_2 * t).cos() - 1.0 + t)).collect()
}

/// The sinusoidal features of a time (256: sines then cosines, scale 1000)
pub fn time_features(t: f32) -> Vec<f32> {
    let half = 128;
    let step = (10000f32).ln() / (half - 1) as f32;
    let arg = |j: usize| 1000.0 * t * (-(j as f32) * step).exp();
    (0..half).map(|j| arg(j).sin()).chain((0..half).map(|j| arg(j).cos())).collect()
}

pub struct Model {
    pub lm: Lm,
    dit: Blocks,
    agg: Blocks,
    t1: Lin,
    t2: Lin,
    xe: Lin,
    ce: Lin,
    fnorm: DevBuf,
    fin: Lin,
    axe: Lin,
    cls: DevBuf,
    anorm: DevBuf,
    afin: Lin,
    pub spk: Lin,
    stop: Lin,
    pub weights: Weights,
}

/// What one generation holds on the card
pub struct Session {
    pub lmc: Cache,
    dc: DCache,
    ac: DCache,
    /// the flow's work: the latent being made, the last one, the embeddings, the two branches' outputs
    y: DevBuf,
    hist: DevBuf,
    eh: DevBuf,
    ex: DevBuf,
    cz: DevBuf,
    yc: DevBuf,
    vv: DevBuf,
    nb: DevBuf,
    sp: DevBuf,
    /// the aggregator's work
    ae: DevBuf,
    an: DevBuf,
    af: DevBuf,
    sx: DevBuf,
    st: DevBuf,
    /// the time embeddings per step: t + (c = 0 embedded) for the null branch, t alone (the conditional one adds c)
    tmb: Vec<DevBuf>,
    tyu: Vec<DevBuf>,
    times: Vec<f32>,
    /// the silo path: a frame as fused kernels in command graphs (fast.rs)
    fast: Option<fast::Fast>,
}

/// What a check reads back of a step
#[derive(Default)]
pub struct Trace {
    pub z: Vec<f32>,
    pub lat: Vec<f32>,
    pub stop: Vec<f32>,
    pub agg: Vec<f32>,
}

impl Model {
    pub fn load(ops: &Ops, w: Weights) -> Result<Model> {
        let lm = Lm::load(ops, &w, "model.model.", 1e-6, 1e6, 0)?;
        if (lm.hidden, lm.heads, lm.kv) != (HID, 14, 2) {
            return Err(Error(format!("the language model is {} wide with {} / {} heads: not Ming-3.0-tts-0.5b's 896 / 14 / 2", lm.hidden, lm.heads, lm.kv)));
        }
        let f = "flowloss.cfm.model.";
        let mut dit = Blocks::load(ops, &w, f, 16)?;
        let agg = Blocks::load(ops, &w, "linear_proj_audio.", 16)?;
        if dit.len() != 8 || agg.len() != 8 || dit.hidden != WIDTH {
            return Err(Error(format!("the flow head has {} blocks and the aggregator {}: 8 and 8 expected", dit.len(), agg.len())));
        }
        // NS_MG3_INT8=1: the flow's blocks as int8 (opt-in; the silo's matrix-engine product reads them)
        if int8_option() && ops.silo.is_some() {
            dit.quantize(ops)?;
        }
        let m = Model {
            t1: w.lin(ops, &format!("{f}t_embedder.time_mlp.0"), true)?,
            t2: w.lin(ops, &format!("{f}t_embedder.time_mlp.2"), true)?,
            xe: w.lin(ops, &format!("{f}x_embedder"), true)?,
            ce: w.lin(ops, &format!("{f}c_embedder.cond_embedder"), true)?,
            fnorm: w.dev_f32(ops, &format!("{f}final_layer.norm_final.weight"))?,
            fin: w.lin(ops, &format!("{f}final_layer.linear"), true)?,
            axe: w.lin(ops, "linear_proj_audio.x_embedder", true)?,
            cls: w.dev_f32(ops, "linear_proj_audio.word_embedder.weight")?,
            anorm: w.dev_f32(ops, "linear_proj_audio.final_layer.norm_final.weight")?,
            afin: w.lin(ops, "linear_proj_audio.final_layer.linear", true)?,
            spk: w.lin(ops, "spk_head", true)?,
            stop: w.lin(ops, "stop_head", true)?,
            lm,
            dit,
            agg,
            weights: w,
        };
        ops.gpu.sync()?;
        Ok(m)
    }

    /// Bytes of weights on the card
    pub fn bytes(&self) -> usize {
        self.lm.bytes() + self.dit.bytes() + self.agg.bytes() + [&self.t1, &self.t2, &self.xe, &self.ce, &self.fin, &self.axe, &self.afin, &self.spk, &self.stop].iter().map(|l| l.bytes()).sum::<usize>()
    }

    /// Buffers for one generation of `steps` flow evaluations a latent
    pub fn session(&self, ops: &Ops, nsd: &Nsd, steps: usize) -> Result<Session> {
        let g = &ops.gpu;
        let times: Vec<f32> = flow_times(steps).into_iter().map(|t| t as f32).collect();
        let rows = 2 * MAX_LAT;
        let lmc = self.lm.cache(ops, MAX_CTX, MAX_CTX)?;
        // the pass's extra rows start from zeros, not whatever the card's memory held
        lmc.x.fill(0)?;
        let mut s = Session {
            dc: self.dit.cache(ops, 6)?,
            ac: self.agg.cache(ops, rows)?,
            y: DevBuf::f32(g, LATENT)?,
            hist: DevBuf::f32(g, LATENT)?,
            eh: DevBuf::f32(g, WIDTH)?,
            ex: DevBuf::f32(g, WIDTH)?,
            cz: DevBuf::f32(g, WIDTH)?,
            yc: DevBuf::f32(g, WIDTH)?,
            vv: DevBuf::f32(g, 2 * LATENT)?,
            nb: DevBuf::f32(g, 6 * WIDTH)?,
            sp: DevBuf::f32(g, 2)?,
            ae: DevBuf::f32(g, MAX_LAT * WIDTH)?,
            an: DevBuf::f32(g, rows * WIDTH)?,
            af: DevBuf::f32(g, rows * HID)?,
            sx: DevBuf::new(g, rows * WIDTH * 2)?,
            st: DevBuf::f32(g, rows * WIDTH)?,
            tmb: (0..steps).map(|_| DevBuf::f32(g, WIDTH)).collect::<Result<_>>()?,
            tyu: (0..steps).map(|_| DevBuf::f32(g, WIDTH)).collect::<Result<_>>()?,
            times,
            fast: None,
            lmc,
        };
        // t_embedder(t_i) for every step, and its sum with the null condition (c_embedder's bias)
        let feat = DevBuf::f32(g, 256)?;
        let h1 = DevBuf::f32(g, WIDTH)?;
        for i in 0..steps {
            feat.write(0, &f32_bytes(&time_features(s.times[i])))?;
            self.t1.apply(ops, nsd, feat.fp(), 1, &s.lmc.xh, &s.lmc.tmp, h1.fp(), false)?;
            ops.silu(h1.fp(), WIDTH)?;
            self.t2.apply(ops, nsd, h1.fp(), 1, &s.lmc.xh, &s.lmc.tmp, s.tmb[i].fp(), false)?;
            let cb = self.ce.b.as_ref().ok_or_else(|| Error("c_embedder has no bias".into()))?;
            ops.add_row(s.tmb[i].fp(), cb.fp(), WIDTH, s.tyu[i].fp())?;
        }
        g.sync()?;
        s.fast = fast::Fast::build(self, ops, &s)?;
        Ok(s)
    }

    /// `n` latents [n, 64] (on the card) through the aggregator: their language-model rows go to rows `at..` of `out` [_, 896]
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate(&self, ops: &Ops, nsd: &Nsd, s: &Session, lat: *const f32, n: usize, out: &DevBuf, at: usize) -> Result<()> {
        if n == 0 || n > MAX_LAT {
            return Err(Error(format!("{n} latents: the aggregator takes 1 to {MAX_LAT}")));
        }
        self.axe.apply(ops, nsd, lat, n, &s.sx, &s.st, s.ae.fp(), false)?;
        ops.agg_rows(self.cls.fp(), s.ae.fp(), n, WIDTH, s.ac.x.fp())?;
        self.agg.run(ops, nsd, &s.ac, 2 * n, 2)?;
        nsd.rms_norm_mod(s.ac.x.ptr(), Dt::F32, 2 * n, WIDTH, self.anorm.ptr(), 1e-6, none(), none(), none(), s.an.ptr(), Dt::F32)?;
        // only each group's first row is the embedding
        if n == 1 {
            return self.afin.apply(ops, nsd, s.an.fp(), 1, &s.sx, &s.st, fp(out, at * HID), false);
        }
        self.afin.apply(ops, nsd, s.an.fp(), 2 * n, &s.sx, &s.st, s.af.fp(), false)?;
        for i in 0..n {
            out.copy_within((at + i) * HID * 4, &s.af, 2 * i * HID * 4, HID * 4)?;
        }
        Ok(())
    }

    /// The first row of the language model's input for every prompt row: tokens' embeddings (the checkpoint's rows), the
    /// speaker rows (`spk`: (row, 192 values), none for a zero speaker: zeros) and the recording's latents from `lat_at`
    pub fn fill_prompt(&self, ops: &Ops, nsd: &Nsd, s: &Session, ids: &[u32], speakers: &[(usize, Option<Vec<f32>>)], latents: Option<(usize, &[f32])>) -> Result<()> {
        let l = ids.len();
        if l == 0 || l > MAX_CTX {
            return Err(Error(format!("a prompt of {l} positions: 1 to {MAX_CTX} fit")));
        }
        let mut cache: HashMap<u32, Vec<f32>> = HashMap::new();
        let mut rows = Vec::with_capacity(l * HID);
        for id in ids {
            if !cache.contains_key(id) {
                cache.insert(*id, self.weights.row(EMBED, *id as usize)?);
            }
            rows.extend_from_slice(&cache[id]);
        }
        s.lmc.x.write(0, &f32_bytes(&rows))?;
        let tmp = DevBuf::f32(&ops.gpu, HID)?;
        for (row, e) in speakers {
            match e {
                Some(e) => {
                    let src = DevBuf::from_f32(&ops.gpu, e)?;
                    self.spk.apply(ops, nsd, src.fp(), 1, &s.sx, &s.st, tmp.fp(), false)?;
                    s.lmc.x.copy_within(row * HID * 4, &tmp, 0, HID * 4)?;
                }
                None => s.lmc.x.write(row * HID * 4, &f32_bytes(&[0f32; HID]))?,
            }
        }
        if let Some((at, z)) = latents {
            let n = z.len() / LATENT;
            let src = DevBuf::from_f32(&ops.gpu, z)?;
            self.aggregate(ops, nsd, s, src.fp(), n, &s.lmc.x, at)?;
            // the history the first flow evaluation sees: the recording's last latent
            s.hist.write(0, &f32_bytes(&z[(n - 1) * LATENT..]))?;
        } else {
            s.hist.write(0, &f32_bytes(&[0f32; LATENT]))?;
        }
        ops.gpu.sync()
    }

    /// The prompt rows as filled (a check's)
    pub fn rows(&self, s: &Session, n: usize) -> Result<Vec<f32>> {
        let mut b = vec![0u8; n * HID * 4];
        s.lmc.x.read(0, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// One step: the language model over `n` rows from position `p0` (those in lmc.x), a latent from `noise`, the stop
    /// probability. The latent is the next history, and its aggregation the next input row. `teacher`: the latent fed on
    /// in its place (a check's)
    #[allow(clippy::too_many_arguments)]
    pub fn step(&self, ops: &Ops, nsd: &Nsd, s: &Session, n: usize, p0: usize, noise: &[f32], cfg: f32, teacher: Option<&[f32]>, trace: Option<&mut Trace>)
                -> Result<(Vec<f32>, f32)> {
        if let Some(f) = &s.fast {
            return self.step_fast(ops, nsd, s, f, n, p0, noise, cfg, teacher, trace);
        }
        let g = &ops.gpu;
        self.lm.run(ops, nsd, &s.lmc, pass_rows(n), p0, None)?;
        let z = fp(&s.lmc.out, (n - 1) * HID);
        self.ce.apply(ops, nsd, z, 1, &s.lmc.xh, &s.lmc.tmp, s.cz.fp(), false)?;
        self.xe.apply(ops, nsd, s.hist.fp(), 1, &s.lmc.xh, &s.lmc.tmp, s.eh.fp(), false)?;
        s.y.write_async(0, &f32_bytes(noise))?;
        for i in 0..s.tmb.len() {
            let dt = s.times[i + 1] - s.times[i];
            self.xe.apply(ops, nsd, s.y.fp(), 1, &s.lmc.xh, &s.lmc.tmp, s.ex.fp(), false)?;
            ops.add_row(s.tmb[i].fp(), s.cz.fp(), WIDTH, s.yc.fp())?;
            ops.dit_rows(s.yc.fp(), s.tyu[i].fp(), s.eh.fp(), s.ex.fp(), WIDTH, s.dc.x.fp())?;
            self.dit.run(ops, nsd, &s.dc, 6, 3)?;
            nsd.rms_norm_mod(s.dc.x.ptr(), Dt::F32, 6, WIDTH, self.fnorm.ptr(), 1e-6, none(), none(), none(), s.nb.ptr(), Dt::F32)?;
            self.fin.apply(ops, nsd, fp(&s.nb, 2 * WIDTH), 1, &s.lmc.xh, &s.lmc.tmp, s.vv.fp(), false)?;
            self.fin.apply(ops, nsd, fp(&s.nb, 5 * WIDTH), 1, &s.lmc.xh, &s.lmc.tmp, fp(&s.vv, LATENT), false)?;
            // y += dt (v_null + (cfg + 1) (v - v_null)) = dt (v + cfg (v - v_null))
            ops.cfg_step(s.y.fp(), s.vv.fp(), fp(&s.vv, LATENT), LATENT, cfg + 1.0, dt)?;
        }
        // a check reads the flow's own latent before a teacher's replaces it
        let made = if trace.is_some() {
            g.sync()?;
            Some(s.y.to_f32()?)
        } else {
            None
        };
        if let Some(t) = teacher {
            s.y.write_async(0, &f32_bytes(t))?;
        }
        self.stop.apply(ops, nsd, z, 1, &s.lmc.xh, &s.lmc.tmp, s.sp.fp(), false)?;
        // the next input row, and the history
        self.aggregate(ops, nsd, s, s.y.fp(), 1, &s.lmc.x, 0)?;
        s.hist.copy_within(0, &s.y, 0, LATENT * 4)?;
        g.sync()?;
        let lat = s.y.to_f32()?;
        let sp = s.sp.to_f32()?;
        let p1 = {
            let m = sp[0].max(sp[1]);
            let (a, b) = ((sp[0] - m).exp(), (sp[1] - m).exp());
            b / (a + b)
        };
        if let Some(t) = trace {
            t.z = DevBuf::to_f32(&s.lmc.out)?[(n - 1) * HID..n * HID].to_vec();
            t.lat = made.unwrap_or_else(|| lat.clone());
            t.stop = vec![1.0 - p1, p1];
            t.agg = s.lmc.x.to_f32()?[..HID].to_vec();
        }
        Ok((lat, p1))
    }
}

/// Rows a prompt pass runs: `n` rounded up to a multiple of 32 (at most the cache's), so the half products' primitives
/// (oneDNN makes one per shape, a few ms each) repeat from one fragment to the next. The extra rows are after the real
/// ones and every attention is causal, so they change nothing before them; their cache entries are written over by the
/// decode steps before anything reads them.
pub fn pass_rows(n: usize) -> usize {
    if n > 1 {
        n.next_multiple_of(32).min(MAX_CTX)
    } else {
        n
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_schedule_is_swayed_and_pruned() {
        let t = flow_times(10);
        assert_eq!(t.len(), 11);
        assert!(t[0].abs() < 1e-12 && (t[10] - 1.0).abs() < 1e-12);
        // t - (cos(pi t / 2) - 1 + t) = 1 - cos(pi t / 2)
        assert!((t[1] - (1.0 - (std::f64::consts::FRAC_PI_2 * 2.0 / 32.0).cos())).abs() < 1e-12);
        assert!(t.windows(2).all(|w| w[1] > w[0]));
        // an unlisted count: even steps
        let u = flow_times(4);
        assert_eq!(u.len(), 5);
        assert!((u[2] - (1.0 - (std::f64::consts::FRAC_PI_4).cos())).abs() < 1e-12);
    }

    #[test]
    fn precision_options_are_off_unless_asked_for() {
        assert_eq!(options(None, None, None), (false, false));
        assert_eq!(options(None, Some("1"), None), (false, true));
        assert_eq!(options(Some("1"), None, None), (true, true), "int8 weights imply the matrix-engine product");
        assert_eq!(options(Some("0"), Some("0"), None), (false, false));
        assert_eq!(options(Some("1"), None, Some("0")), (false, false), "no fast path, no int8");
        assert_eq!(options(None, Some("1"), Some("0")), (false, true));
    }

    #[test]
    fn time_features_are_sines_then_cosines() {
        let f = time_features(0.0);
        assert_eq!(f.len(), 256);
        assert!(f[..128].iter().all(|v| *v == 0.0) && f[128..].iter().all(|v| *v == 1.0));
        let g = time_features(0.001);
        assert!((g[0] - 1.0f32.sin()).abs() < 1e-6);
    }
}
