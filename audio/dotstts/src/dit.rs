//! The flow head (dots_tts/modules/backbone/dit.py `DiT`, driven as dit_inference.py's KV-cached solver drives it): 18
//! blocks of 1,024 with adaptive layer norms (shift / scale / gate from the condition c = time embedding + speaker),
//! attention of 16 heads of 64 with RMS-normed q / k and rotary positions in halves (base 10,000), a GELU (tanh) MLP of
//! 4,096; a final adaptive norm and a product to the 128 latent features.
//!
//! The sequence it reads (`fm`) is, per patch, the LLM's row through `hidden_proj` and the patch's 4 latents through
//! `latent_proj`, ending with the row that conditions the patch to make; the patch's 4 noisy latents follow it. Every
//! row before that last one is causal, so its keys and values depend only on the rows before it and the condition -
//! cached once a patch for each Euler step and guidance branch (the condition differs: the step's time, and the
//! speaker or none). The unguided branch's LLM rows are `hidden_proj(0)`. The block - the conditioning row and the 4
//! noisy rows - attends to the whole cache and to itself.

use nextsycl_audio::Result;
use nextsycl_core::DevBuf;

use crate::ops::{fp, nul, Mat, Ops, Proj, Shards};
use crate::pe::EPS32;

pub const HID: usize = 1024;
const HEADS: usize = 16;
const HD: usize = 64;
const FFN: usize = 4096;
const LN_EPS: f32 = 1e-5;
/// rows a block: the conditioning row and the patch's 4 latents
pub const BLOCK: usize = 5;
/// a block's six modulation chunks
const MODS: usize = 6 * HID;

/// NS_DTS_PROFILE=2: the evaluations' parts timed (norms and gates, products, q / k, attention, GELU), seconds
pub static PROF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static TIMES: std::sync::Mutex<[f64; 5]> = std::sync::Mutex::new([0.0; 5]);

struct Block {
    ada: Proj,
    qkv: Mat,
    q_norm: DevBuf,
    k_norm: DevBuf,
    o: Proj,
    fc1: Proj,
    fc2: Proj,
}

pub struct Dit {
    input: Proj,
    t1: Proj,
    t2: Proj,
    blocks: Vec<Block>,
    fin_ada: Proj,
    fin: Proj,
    rope: DevBuf,
    pub latent: usize,
}

/// A request's modulations: per block [conditions, 6 x 1,024], the final layer's [conditions, 2 x 1,024]; condition
/// c = 2 step + branch (0 guided, 1 unguided)
pub struct Mods {
    table: Vec<DevBuf>,
    fin: DevBuf,
    /// the solver's times (steps + 1)
    pub t: Vec<f32>,
}

/// Work buffers for `rows` rows a pass
pub struct Work {
    x: DevBuf,
    h: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    f1: DevBuf,
    tmp: DevBuf,
    xh: DevBuf,
    pub v: DevBuf,
}

impl Work {
    pub fn new(ops: &Ops, rows: usize, latent: usize) -> Result<Work> {
        let g = &ops.gpu;
        let r = rows.max(2);
        Ok(Work {
            x: DevBuf::f32(g, r * HID)?,
            h: DevBuf::f32(g, r * HID)?,
            qkv: DevBuf::f32(g, r * 3 * HID)?,
            att: DevBuf::f32(g, r * HID)?,
            f1: DevBuf::f32(g, r * FFN)?,
            tmp: DevBuf::f32(g, r * HID)?,
            xh: DevBuf::new(g, r * FFN * 2)?,
            v: DevBuf::f32(g, r * latent)?,
        })
    }
}

/// The caches: per block keys and values [conditions, 16, t, 64] half
pub struct Kv {
    k: Vec<DevBuf>,
    v: Vec<DevBuf>,
    pub t: usize,
    pub conds: usize,
}

/// The solver's times as torchdiffeq's fixed-grid Euler makes them: k * (1 / n) in float32, the last 1
pub fn t_grid(n: usize) -> Vec<f32> {
    let step = (1.0f64 / n as f64) as f32;
    let mut t: Vec<f32> = (0..=n).map(|k| k as f32 * step).collect();
    t[n] = 1.0;
    t
}

/// The time embedding's sinusoid (256: cos then sin, max period 10,000)
fn sinusoid(t: f32) -> Vec<f32> {
    let half = 128;
    let freqs: Vec<f32> = (0..half).map(|i| (-(10000f32).ln() * i as f32 / half as f32).exp()).collect();
    let args: Vec<f32> = freqs.iter().map(|f| t * f).collect();
    args.iter().map(|a| a.cos()).chain(args.iter().map(|a| a.sin())).collect()
}

impl Dit {
    pub fn load(ops: &Ops, f: &Shards) -> Result<Dit> {
        let p = "velocity_field_predictor.";
        let mut blocks = Vec::new();
        for l in 0.. {
            let q = format!("{p}blocks.{l}.");
            if !f.has(&format!("{q}attn.q_proj.weight")) {
                break;
            }
            blocks.push(Block {
                ada: Proj::load(ops, f, &format!("{q}adaLN_modulation.1"))?,
                qkv: f.mat(ops, &[&format!("{q}attn.q_proj.weight"), &format!("{q}attn.k_proj.weight"), &format!("{q}attn.v_proj.weight")])?,
                q_norm: f.dev_f32(ops, &format!("{q}attn.q_norm.weight"))?,
                k_norm: f.dev_f32(ops, &format!("{q}attn.k_norm.weight"))?,
                o: Proj::load(ops, f, &format!("{q}attn.o_proj"))?,
                fc1: Proj::load(ops, f, &format!("{q}ffn.fc1"))?,
                fc2: Proj::load(ops, f, &format!("{q}ffn.fc2"))?,
            });
        }
        let fin = Proj::load(ops, f, &format!("{p}output_layer.linear"))?;
        let inv: Vec<f32> = (0..HD / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / HD as f32)).collect();
        Ok(Dit {
            input: Proj::load(ops, f, &format!("{p}input_layer"))?,
            t1: Proj::load(ops, f, &format!("{p}time_embedder.mlp.0"))?,
            t2: Proj::load(ops, f, &format!("{p}time_embedder.mlp.2"))?,
            blocks,
            fin_ada: Proj::load(ops, f, &format!("{p}output_layer.adaLN_modulation.1"))?,
            latent: fin.m.n,
            fin,
            rope: DevBuf::from_f32(&ops.gpu, &inv)?,
        })
    }

    pub fn bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.ada.m.bytes() + b.qkv.bytes() + b.o.m.bytes() + b.fc1.m.bytes() + b.fc2.m.bytes()).sum()
    }

    /// The modulations of `steps` Euler steps, the guided branch conditioned on `g` (the speaker's [1,024], or None:
    /// zeros) and the unguided on zeros
    pub fn mods(&self, ops: &Ops, steps: usize, g: Option<&[f32]>) -> Result<Mods> {
        let gpu = &ops.gpu;
        let t = t_grid(steps);
        let n = 2 * steps;
        let sins: Vec<f32> = (0..steps).flat_map(|s| sinusoid(t[s])).collect();
        let sin = DevBuf::from_f32(gpu, &sins)?;
        let xh = DevBuf::new(gpu, n * HID * 2)?;
        let (a, temb) = (DevBuf::f32(gpu, steps * HID)?, DevBuf::f32(gpu, steps * HID)?);
        self.t1.apply(ops, sin.fp(), steps, &xh, a.fp())?;
        ops.silu(a.fp(), steps * HID)?;
        self.t2.apply(ops, a.fp(), steps, &xh, temb.fp())?;
        let tv = temb.to_f32()?;
        let zero = vec![0f32; HID];
        let g = g.unwrap_or(&zero);
        // c = t_emb + g (guided) / t_emb (unguided), then SiLU
        let mut c = Vec::with_capacity(n * HID);
        for s in 0..steps {
            for b in 0..2 {
                for j in 0..HID {
                    let v = tv[s * HID + j] + if b == 0 { g[j] } else { 0.0 };
                    c.push(v / (1.0 + (-v).exp()));
                }
            }
        }
        let cb = DevBuf::from_f32(gpu, &c)?;
        let mut table = Vec::new();
        for b in &self.blocks {
            let m = DevBuf::f32(gpu, n * MODS)?;
            b.ada.apply(ops, cb.fp(), n, &xh, m.fp())?;
            table.push(m);
        }
        let fin = DevBuf::f32(gpu, n * 2 * HID)?;
        self.fin_ada.apply(ops, cb.fp(), n, &xh, fin.fp())?;
        gpu.sync()?;
        Ok(Mods { table, fin, t })
    }

    /// Caches for `conds` conditions of `t` positions
    pub fn kv(&self, ops: &Ops, conds: usize, t: usize) -> Result<Kv> {
        let g = &ops.gpu;
        let bytes = conds * HEADS * t * HD * 2;
        Ok(Kv {
            k: (0..self.blocks.len()).map(|_| DevBuf::new(g, bytes)).collect::<Result<_>>()?,
            v: (0..self.blocks.len()).map(|_| DevBuf::new(g, bytes)).collect::<Result<_>>()?,
            t,
            conds,
        })
    }

    /// Bytes of caches for `conds` conditions of `t` positions
    pub fn kv_bytes(&self, conds: usize, t: usize) -> usize {
        2 * self.blocks.len() * conds * HEADS * t * HD * 2
    }

    /// The blocks over w.x: `g` groups (conditions c0 .. c0 + g) of `s` rows at positions p0 .. p0 + s, each group's
    /// keys and values stored in its cache; causal (the cached rows) or not (a block, which attends to all of itself).
    /// With `last`, the final layer's velocities of every row into w.v
    #[allow(clippy::too_many_arguments)]
    fn run(&self, ops: &Ops, m: &Mods, kv: &Kv, w: &Work, c0: usize, g: usize, s: usize, p0: usize, causal: bool, last: bool) -> Result<()> {
        let n = g * s;
        let gstride = HEADS * kv.t * HD * 2;
        // NS_DTS_PROFILE=2: the evaluation's parts timed (the queue drained after each)
        let prof = last && PROF.load(std::sync::atomic::Ordering::Relaxed);
        let mut mark = std::time::Instant::now();
        let mut lap = |k: usize| -> Result<()> {
            if prof {
                ops.gpu.sync()?;
                let mut t = TIMES.lock().unwrap_or_else(|e| e.into_inner());
                t[k] += mark.elapsed().as_secs_f64();
                mark = std::time::Instant::now();
            }
            Ok(())
        };
        // the previous block's MLP output and its gate, added by the next norm
        let mut pend: Option<(*const f32, *const f32, usize)> = None;
        for (li, b) in self.blocks.iter().enumerate() {
            let md = fp(&m.table[li], c0 * MODS);
            ops.ln_mod(w.x.fp(), pend, n, HID, s, md, MODS, LN_EPS, w.h.fp())?;
            lap(0)?;
            b.qkv.apply(ops, w.h.fp(), n, &w.xh, nul(), w.qkv.fp())?;
            lap(1)?;
            ops.qk_rope(w.qkv.fp(), 3 * HID, n, s, HEADS, HEADS, HD, Some(&b.q_norm), Some(&b.k_norm), EPS32, &self.rope, p0)?;
            lap(2)?;
            let (kc, vc) = (kv.k[li].view(c0 * gstride, g * gstride)?, kv.v[li].view(c0 * gstride, g * gstride)?);
            ops.kv_store(fp(&w.qkv, HID), fp(&w.qkv, 2 * HID), 3 * HID, g, s, HEADS, HD, kv.t, p0, &kc, &vc)?;
            if !last && li + 1 == self.blocks.len() {
                // the cached rows need only the last block's keys and values
                return Ok(());
            }
            ops.attn(w.qkv.fp(), 3 * HID, &kc, &vc, g, s, HEADS, HEADS, HD, kv.t, p0, causal, w.att.fp())?;
            lap(3)?;
            b.o.apply(ops, w.att.fp(), n, &w.xh, w.tmp.fp())?;
            lap(1)?;
            ops.ln_mod(w.x.fp(), Some((w.tmp.fp(), fp(&m.table[li], c0 * MODS + 2 * HID), MODS)), n, HID, s, fp(&m.table[li], c0 * MODS + 3 * HID), MODS, LN_EPS,
                       w.h.fp())?;
            lap(0)?;
            b.fc1.apply(ops, w.h.fp(), n, &w.xh, w.f1.fp())?;
            lap(1)?;
            ops.nsd.gelu(w.f1.ptr(), nextsycl_diffusion::kernels::Dt::F32, n * FFN, true)?;
            lap(4)?;
            b.fc2.apply(ops, w.f1.fp(), n, &w.xh, w.tmp.fp())?;
            lap(1)?;
            pend = Some((w.tmp.fp(), fp(&m.table[li], c0 * MODS + 5 * HID), MODS));
        }
        ops.ln_mod(w.x.fp(), pend, n, HID, s, fp(&m.fin, c0 * 2 * HID), 2 * HID, 1e-5, w.h.fp())?;
        self.fin.apply(ops, w.h.fp(), n, &w.xh, w.v.fp())
    }

    /// Rows [p0, p0 + s) of the sequence cached for every condition: `rows` holds them per condition, [conds, s, 1,024]
    /// (the input projection's input)
    #[allow(clippy::too_many_arguments)]
    pub fn cache_rows(&self, ops: &Ops, m: &Mods, kv: &Kv, w: &Work, rows: &DevBuf, s: usize, p0: usize) -> Result<()> {
        let n = kv.conds * s;
        self.input.apply(ops, rows.fp(), n, &w.xh, w.x.fp())?;
        self.run(ops, m, kv, w, 0, kv.conds, s, p0, true, false)
    }

    /// One evaluation of step `step`: `x0` holds [2, 5, 1,024] (each branch's conditioning row, then the 4 noisy rows
    /// through `coordinate_proj`), the block at positions p0 .. p0 + 5; the velocities in w.v [2, 5, 128] (rows 1..5 of
    /// each branch are the patch's)
    #[allow(clippy::too_many_arguments)]
    pub fn eval(&self, ops: &Ops, m: &Mods, kv: &Kv, w: &Work, x0: &DevBuf, step: usize, p0: usize) -> Result<()> {
        self.input.apply(ops, x0.fp(), 2 * BLOCK, &w.xh, w.x.fp())?;
        self.run(ops, m, kv, w, 2 * step, 2, BLOCK, p0, false, true)
    }
}
