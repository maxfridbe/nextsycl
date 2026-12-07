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

use crate::ops::{fp, nul, Mat, Ops, Pos, Proj, Shards};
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
    /// MeanFlow's duration embedder (dots.tts-mf), the time embedder's twin over the step's length
    d1: Option<Proj>,
    d2: Option<Proj>,
    blocks: Vec<Block>,
    fin_ada: Proj,
    fin: Proj,
    rope: DevBuf,
    pub latent: usize,
}

/// How a checkpoint turns the flow head's velocities into a patch (the card's sampling contract)
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Solver {
    /// flow matching: Euler steps on torchdiffeq's grid, guided against the unguided branch (SOAR, base; with guidance
    /// 0 the unguided branch is not run: the one-step checkpoint)
    Euler,
    /// MeanFlow (dots.tts-mf): one branch, the step's length embedded beside its time, z += dt v
    MeanFlow,
    /// sCM (dots.tts-mf-2steps): TrigFlow's denoise / re-noise at tau = pi / 2 then `tau_mid`, one branch
    Scm { tau_mid: f32 },
}

/// A solver step: Euler's z += dt (vc + cfg (vc - vu)) (one branch: z += dt vc), or z = a z + b v + d noise
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Update {
    Euler { cfg: f32, dt: f32 },
    Affine { a: f32, b: f32, d: f32 },
}

/// A request's modulations: per block [conditions, 6 x 1,024], the final layer's [conditions, 2 x 1,024]; condition
/// c = branches x step + branch (0 guided, 1 unguided)
pub struct Mods {
    table: Vec<DevBuf>,
    fin: DevBuf,
    /// 2: guided and unguided; 1: one branch
    pub branches: usize,
    /// a step's update less the guidance (Euler: dt; the others whole)
    sched: Vec<Update>,
    /// the starting noise's divisor (sCM: x_tau / scale at pi / 2; 1 otherwise)
    pub scale0: f32,
}

impl Mods {
    /// Step `s`'s update at guidance `cfg`
    pub fn update(&self, s: usize, cfg: f32) -> Update {
        match self.sched[s] {
            Update::Euler { dt, .. } => Update::Euler { cfg: if self.branches == 2 { cfg } else { 0.0 }, dt },
            u => u,
        }
    }

    /// Whether step `s` draws fresh noise (sCM's re-noise)
    pub fn renoise(&self, s: usize) -> bool {
        matches!(self.sched[s], Update::Affine { d, .. } if d != 0.0)
    }
}

/// TrigFlow's coefficients at tau (fm_sigma 0), float32 as the reference's: cos, sin, scale = sin + cos, its derivative
fn trig(tau: f32) -> (f32, f32, f32, f32) {
    let (c, s) = (tau.cos(), tau.sin());
    (c, s, s + c, c - s)
}

/// The steps of a solver: the times embedded, the lengths embedded (MeanFlow), the schedule, the starting noise's divisor
pub fn schedule(solver: Solver, steps: usize) -> (Vec<f32>, Option<Vec<f32>>, Vec<Update>, f32) {
    match solver {
        Solver::Euler => {
            let t = t_grid(steps);
            let sched = (0..steps).map(|s| Update::Euler { cfg: 0.0, dt: t[s + 1] - t[s] }).collect();
            (t[..steps].to_vec(), None, sched, 1.0)
        }
        Solver::MeanFlow => {
            // torch.linspace(0, 1, n + 1) in float32: the first half from 0 up, the second from 1 down
            let n = steps;
            let step = 1.0f32 / n as f32;
            let grid: Vec<f32> = (0..=n).map(|i| if i < n.div_ceil(2) { i as f32 * step } else { 1.0 - (n - i) as f32 * step }).collect();
            let dur: Vec<f32> = (0..n).map(|i| grid[i + 1] - grid[i]).collect();
            let sched = dur.iter().map(|d| Update::Euler { cfg: 0.0, dt: *d }).collect();
            (grid[..n].to_vec(), Some(dur), sched, 1.0)
        }
        Solver::Scm { tau_mid } => {
            let taus = [std::f32::consts::FRAC_PI_2, tau_mid];
            let times: Vec<f32> = taus.iter().map(|t| { let (c, _, sc, _) = trig(*t); c / sc }).collect();
            let mut sched = Vec::new();
            for (i, tau) in taus.iter().enumerate() {
                let (c, s, sc, sd) = trig(*tau);
                // denoised = cos (scale fs) - sin (sd fs - v / scale)
                let (a, b) = (c * sc - s * sd, s / sc);
                match taus.get(i + 1) {
                    None => sched.push(Update::Affine { a, b, d: 0.0 }),
                    // re-noised at the next tau, back to flow matching's state: (cos' den + sin' noise) / scale'
                    Some(nt) => {
                        let (c2, s2, sc2, _) = trig(*nt);
                        sched.push(Update::Affine { a: c2 / sc2 * a, b: c2 / sc2 * b, d: s2 / sc2 });
                    }
                }
            }
            let (_, _, sc0, _) = trig(taus[0]);
            (times, None, sched, sc0)
        }
    }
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
    /// the silo's half inputs: the attention's result, the MLP's hidden rows
    ah: DevBuf,
    fh: DevBuf,
    pub v: DevBuf,
}

impl Work {
    pub fn new(ops: &Ops, rows: usize, latent: usize) -> Result<Work> {
        let g = &ops.gpu;
        let r = rows.max(2);
        let silo = ops.kern.is_some();
        Ok(Work {
            x: DevBuf::f32(g, r * HID)?,
            h: DevBuf::f32(g, r * HID)?,
            qkv: DevBuf::f32(g, r * 3 * HID)?,
            att: DevBuf::f32(g, r * HID)?,
            f1: DevBuf::f32(g, r * FFN)?,
            tmp: DevBuf::f32(g, r * HID)?,
            xh: DevBuf::new(g, r * FFN * 2)?,
            ah: DevBuf::new(g, if silo { r * HID * 2 } else { 2 })?,
            fh: DevBuf::new(g, if silo { r * FFN * 2 } else { 2 })?,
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
        let mf = f.has(&format!("{p}duration_embedder.mlp.0.weight"));
        Ok(Dit {
            input: Proj::load(ops, f, &format!("{p}input_layer"))?,
            t1: Proj::load(ops, f, &format!("{p}time_embedder.mlp.0"))?,
            t2: Proj::load(ops, f, &format!("{p}time_embedder.mlp.2"))?,
            d1: if mf { Some(Proj::load(ops, f, &format!("{p}duration_embedder.mlp.0"))?) } else { None },
            d2: if mf { Some(Proj::load(ops, f, &format!("{p}duration_embedder.mlp.2"))?) } else { None },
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

    /// Whether the checkpoint is a MeanFlow one (a duration embedder)
    pub fn meanflow(&self) -> bool {
        self.d1.is_some()
    }

    /// A time embedder (t1, t2: Linear, SiLU, Linear) over the sinusoids of `t` on the card: [t.len(), 1,024] on the host
    fn embed(&self, ops: &Ops, l1: &Proj, l2: &Proj, t: &[f32]) -> Result<Vec<f32>> {
        let gpu = &ops.gpu;
        let n = t.len();
        let sins: Vec<f32> = t.iter().flat_map(|v| sinusoid(*v)).collect();
        let sin = DevBuf::from_f32(gpu, &sins)?;
        let xh = DevBuf::new(gpu, n.max(8) * HID * 2)?;
        let (a, e) = (DevBuf::f32(gpu, n * HID)?, DevBuf::f32(gpu, n * HID)?);
        l1.apply(ops, sin.fp(), n, &xh, a.fp())?;
        ops.silu(a.fp(), n * HID)?;
        l2.apply(ops, a.fp(), n, &xh, e.fp())?;
        e.to_f32()
    }

    /// The modulations of `steps` steps of `solver` in `branches` branches (2: the guided one conditioned on `g` - the
    /// speaker's [1,024], or None: zeros - and the unguided on zeros; 1: the guided alone)
    pub fn mods(&self, ops: &Ops, solver: Solver, steps: usize, branches: usize, g: Option<&[f32]>) -> Result<Mods> {
        let gpu = &ops.gpu;
        let (emb_t, dur, sched, scale0) = schedule(solver, steps);
        let n = branches * steps;
        let mut tv = self.embed(ops, &self.t1, &self.t2, &emb_t)?;
        if let (Some(d), Some(l1), Some(l2)) = (&dur, &self.d1, &self.d2) {
            for (x, y) in tv.iter_mut().zip(self.embed(ops, l1, l2, d)?) {
                *x += y;
            }
        }
        let xh = DevBuf::new(gpu, n.max(8) * HID * 2)?;
        let zero = vec![0f32; HID];
        let g = g.unwrap_or(&zero);
        // c = t_emb (+ d_emb) + g (guided) / t_emb (unguided), then SiLU
        let mut c = Vec::with_capacity(n * HID);
        for s in 0..steps {
            for b in 0..branches {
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
        Ok(Mods { table, fin, branches, sched, scale0 })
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

    /// One evaluation of step `step`: `x0` holds [branches, 5, 1,024] (each branch's conditioning row, then the 4 noisy
    /// rows through `coordinate_proj`), the block at positions p0 .. p0 + 5; the velocities in w.v [branches, 5, 128]
    /// (rows 1..5 of each branch are the patch's)
    #[allow(clippy::too_many_arguments)]
    pub fn eval(&self, ops: &Ops, m: &Mods, kv: &Kv, w: &Work, x0: &DevBuf, step: usize, p0: usize) -> Result<()> {
        let b = m.branches;
        self.input.apply(ops, x0.fp(), b * BLOCK, &w.xh, w.x.fp())?;
        self.run(ops, m, kv, w, b * step, b, BLOCK, p0, false, true)
    }

    /// The silo's `cache_rows` of the 5 rows at the device position `pos` for every condition: `rowsh` holds them half,
    /// [conds, 5, 1,024] (ns_dtss_stage)
    pub fn cache_fast(&self, ops: &Ops, m: &Mods, kv: &Kv, w: &Work, rowsh: &DevBuf, pos: *const i32) -> Result<()> {
        let k = ops.silo()?;
        k.linear(rowsh.ptr(), kv.conds * BLOCK, &self.input.m, self.input.bias(), w.x.ptr(), false, false)?;
        self.run_fast(ops, m, kv, w, 0, kv.conds, BLOCK, pos, true, false)
    }

    /// The silo's `cache_rows`: `rows` [conds, s, 1,024] float32 at the device position `pos`
    #[allow(clippy::too_many_arguments)]
    pub fn cache_rows_fast(&self, ops: &Ops, m: &Mods, kv: &Kv, w: &Work, rows: &DevBuf, s: usize, pos: *const i32) -> Result<()> {
        let k = ops.silo()?;
        let n = kv.conds * s;
        ops.to_half(rows.fp(), w.fh.ptr(), n * HID)?;
        k.linear(w.fh.ptr(), n, &self.input.m, self.input.bias(), w.x.ptr(), false, false)?;
        self.run_fast(ops, m, kv, w, 0, kv.conds, s, pos, true, false)
    }

    /// The silo's `eval`: `x0h` the block half [branches, 5, 1,024] (ns_dtss_block_in), at the device position `pos`
    #[allow(clippy::too_many_arguments)]
    pub fn eval_fast(&self, ops: &Ops, m: &Mods, kv: &Kv, w: &Work, x0h: &DevBuf, step: usize, pos: *const i32) -> Result<()> {
        let k = ops.silo()?;
        let b = m.branches;
        k.linear(x0h.ptr(), b * BLOCK, &self.input.m, self.input.bias(), w.x.ptr(), false, false)?;
        self.run_fast(ops, m, kv, w, b * step, b, BLOCK, pos, false, true)
    }

    /// `run` on the silo's kernels (positions from *pos): a block is 8 launches - the adaptive norm writing the product's
    /// half input, q k v, q / k norm + rotary + the cache's store, the attention writing half, the output product (f32),
    /// the gated residual + norm, fc1 with its GELU (half), fc2 (f32)
    #[allow(clippy::too_many_arguments)]
    fn run_fast(&self, ops: &Ops, m: &Mods, kv: &Kv, w: &Work, c0: usize, g: usize, s: usize, pos: *const i32, causal: bool, last: bool) -> Result<()> {
        let k = ops.silo()?;
        let n = g * s;
        let gstride = HEADS * kv.t * HD * 2;
        let mut pend: Option<(*const f32, *const f32, usize)> = None;
        for (li, b) in self.blocks.iter().enumerate() {
            let md = fp(&m.table[li], c0 * MODS);
            k.ln_mod(w.x.fp(), pend, n, HID, s, md, MODS, LN_EPS, &w.xh)?;
            k.linear(w.xh.ptr(), n, &b.qkv, nul(), w.qkv.ptr(), false, false)?;
            let (kc, vc) = (kv.k[li].view(c0 * gstride, g * gstride)?, kv.v[li].view(c0 * gstride, g * gstride)?);
            let attend = last || li + 1 < self.blocks.len();
            ops.rope_attend(w.qkv.fp(), 3 * HID, g, s, HEADS, HEADS, HD, Some((&b.q_norm, &b.k_norm)), EPS32, &self.rope, Pos::Dev(pos), &kc, &vc, kv.t, causal, attend,
                            w.att.fp(), Some(&w.ah))?;
            if !attend {
                // the cached rows need only the last block's keys and values
                return Ok(());
            }
            k.linear(w.ah.ptr(), n, &b.o.m, b.o.bias(), w.tmp.ptr(), false, false)?;
            k.ln_mod(w.x.fp(), Some((w.tmp.fp(), fp(&m.table[li], c0 * MODS + 2 * HID), MODS)), n, HID, s, fp(&m.table[li], c0 * MODS + 3 * HID), MODS, LN_EPS, &w.xh)?;
            k.linear(w.xh.ptr(), n, &b.fc1.m, b.fc1.bias(), w.fh.ptr(), true, true)?;
            k.linear(w.fh.ptr(), n, &b.fc2.m, b.fc2.bias(), w.tmp.ptr(), false, false)?;
            pend = Some((w.tmp.fp(), fp(&m.table[li], c0 * MODS + 5 * HID), MODS));
        }
        k.ln_mod(w.x.fp(), pend, n, HID, s, fp(&m.fin, c0 * 2 * HID), 2 * HID, 1e-5, &w.xh)?;
        k.linear(w.xh.ptr(), n, &self.fin.m, self.fin.bias(), w.v.ptr(), false, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_steps_on_torchdiffeqs_grid() {
        let (t, dur, sched, s0) = schedule(Solver::Euler, 10);
        assert_eq!(t.len(), 10);
        assert!(dur.is_none() && s0 == 1.0);
        assert_eq!(t[3], 3.0 * (0.1f64 as f32));
        let total: f32 = sched.iter().map(|u| if let Update::Euler { dt, .. } = u { *dt } else { 0.0 }).sum();
        assert!((total - 1.0).abs() < 1e-6, "{total}");
    }

    #[test]
    fn meanflow_steps_are_torch_linspace() {
        let (t, dur, sched, _) = schedule(Solver::MeanFlow, 4);
        assert_eq!(t, vec![0.0, 0.25, 0.5, 0.75]);
        assert_eq!(dur, Some(vec![0.25; 4]));
        assert_eq!(sched[0], Update::Euler { cfg: 0.0, dt: 0.25 });
        // three steps: torch's halves (0, 1/3 from below; 2/3, 1 from above)
        let (t3, d3, _, _) = schedule(Solver::MeanFlow, 3);
        assert_eq!(t3[2], 1.0 - 1.0f32 / 3.0);
        assert!((d3.unwrap().iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn scm_denoises_then_renoises_as_trigflow() {
        let (t, _, sched, s0) = schedule(Solver::Scm { tau_mid: 1.3 }, 2);
        // tau = pi / 2 is flow matching's time 0 (cos is float32's -4.4e-8 there) and its state the noise itself
        assert!(t[0].abs() < 1e-7 && (s0 - 1.0).abs() < 1e-6);
        assert!((t[1] - 1.3f32.cos() / (1.3f32.sin() + 1.3f32.cos())).abs() < 1e-7);
        // at pi / 2 the denoised patch is fs + v (one Euler step from 0 to 1), then re-noised at 1.3
        let (c2, s2) = (1.3f32.cos(), 1.3f32.sin());
        let Update::Affine { a, b, d } = sched[0] else { panic!("{:?}", sched[0]) };
        assert!((a - c2 / (s2 + c2)).abs() < 1e-6 && (b - c2 / (s2 + c2)).abs() < 1e-6 && (d - s2 / (s2 + c2)).abs() < 1e-6, "{a} {b} {d}");
        // the last: denoised = cos (scale fs) - sin (sd fs - v / scale), no noise
        let Update::Affine { a, b, d } = sched[1] else { panic!() };
        let (sc, sd) = (s2 + c2, c2 - s2);
        assert!((a - (c2 * sc - s2 * sd)).abs() < 1e-6 && (b - s2 / sc).abs() < 1e-6 && d == 0.0);
    }
}
