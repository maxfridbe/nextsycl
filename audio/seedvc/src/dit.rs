//! The converter's core: Seed-VC's F0-conditioned flow-matching transformer (DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan), the 44.1 kHz
//! 128-band mel of a source recording sung in a target voice.
//!
//! ```text
//!   content  Whisper-small encoder frames (50 a second, 768) -> content_in_proj -> nearest to the mel's frame rate (86.13 a second)
//!   pitch    RMVPE F0 (100 a second) -> 256 mel-scale bins -> an embedding added (nearest to the mel's rate)
//!            -> 4 x (Conv1d k3, GroupNorm(1), Mish), Conv1d k1                                      = cond [T, 768]   (the length regulator)
//!   style    CAM++ (192) of the target
//!   noise z [T, 128]; N Euler steps over t = 0 -> 1, guidance r:  v = (1 + r) v_cond - r v_uncond;  x += dt v   (the prompt's rows stay 0)
//!       input row = cond_x_merge_linear([x, prompt mel, cond_projection(cond), style]) (the unconditioned pass: [x, 0, cond_projection(0), 0])
//!       17 layers (U-ViT: layers 0-7 emit a skip, layers 9-16 take theirs last in first out through skip_in_linear): each an RMSNorm whose
//!       scale and shift are projected from the time embedding, 12 heads of 64 with interleaved rotary over the whole sequence (no mask), SwiGLU
//!   output   the transformer's last norm -> Linear, SiLU, Linear -> 128 mel bands; the made mel is the rows after the prompt's
//! ```
//! Half matrices and products, float32 in the residual stream. Both guidance passes run as one batch of 2. The input projection is split
//! by what changes: the part on x runs each step, the rest (prompt mel, content, style, bias) once.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{Dt, Nsd};
use nextsycl_gguf::pth::Pth;

use crate::ops::{fp, hp, Lin, Ops};

pub const DIM: usize = 768;
pub const DEPTH: usize = 17;
pub const HEADS: usize = 12;
pub const HEAD: usize = 64;
pub const MEL: usize = 128;
pub const FF: usize = 2048;
pub const STYLE: usize = 192;
/// the layers that keep their output / take one (the last in first out)
pub const EMIT: usize = 8;
pub const RECEIVE_FROM: usize = 9;
const EPS: f32 = 1e-5;
const F0_BINS: usize = 256;
const F0_MIN: f64 = 50.0;
const F0_MAX: f64 = 1100.0;

/// A checkpoint's tensors by name under a prefix
pub struct Src {
    pub p: Pth,
    pub pre: String,
}

impl Src {
    pub fn open(path: &std::path::Path, probe: &str, extra: &[&str]) -> Result<Src> {
        let p = Pth::open(path).map_err(|e| Error(e.0))?;
        let pre = p.prefix_of(probe).or_else(|| extra.iter().find(|x| p.tensor(&format!("{x}{probe}")).is_some()).map(|x| x.to_string()))
            .ok_or_else(|| Error(format!("{}: no tensor {probe} (a different checkpoint?)", path.display())))?;
        Ok(Src { p, pre })
    }

    pub fn f(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let n = format!("{}{name}", self.pre);
        let v = self.p.f32(&n).map_err(|e| Error(e.0))?;
        if v.len() != len {
            return Err(Error(format!("{}: {n} has {} values, expected {len}", self.p.path.display(), v.len())));
        }
        Ok(v)
    }

    pub fn has(&self, name: &str) -> bool {
        self.p.tensor(&format!("{}{name}", self.pre)).is_some()
    }

    pub fn dev(&self, ops: &Ops, name: &str, len: usize) -> Result<DevBuf> {
        DevBuf::from_f32(&ops.gpu, &self.f(name, len)?).map_err(|e| Error(e.0))
    }

    pub fn lin(&self, ops: &Ops, name: &str, n: usize, k: usize, bias: bool, half: bool) -> Result<Lin> {
        let w = self.f(&format!("{name}.weight"), n * k)?;
        let b = if bias { Some(self.f(&format!("{name}.bias"), n)?) } else { None };
        Lin::from_host(ops, &w, n, k, b.as_deref(), half)
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// torch's nearest-neighbour index of output position `i` of `out` over `inp` input positions
pub fn nearest(i: usize, inp: usize, out: usize) -> usize {
    let scale = inp as f32 / out as f32;
    (((i as f32) * scale).floor() as usize).min(inp - 1)
}

/// The length regulator's pitch bin (`f0_to_coarse`, 256 bins): unvoiced 0 Hz is bin 1, above the range wraps to 0 (as the reference's code does)
pub fn f0_bin(f0: f64) -> usize {
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (lo, hi) = (mel(F0_MIN), mel(F0_MAX));
    let a = (F0_BINS as f64 - 2.0) / (hi - lo);
    let b = lo * a - 1.0;
    let m = mel(f0);
    let m = if m > 0.0 { m * a - b } else { m };
    let mut c = m.round_ties_even() as i64;
    if c <= 0 {
        c = 0;
    }
    if c < 1 {
        c += 1;
    }
    if c >= F0_BINS as i64 {
        c = 0;
    }
    c.clamp(0, F0_BINS as i64 - 1) as usize
}

/// The length regulator (InterpolateRegulator): the content and the pitch to the mel's frame rate
pub struct Regulator {
    proj: Lin,
    f0_emb: Vec<f32>,
    convs: Vec<(DevBuf, DevBuf, DevBuf, DevBuf)>,
    last: (DevBuf, DevBuf),
    scratch: DevBuf,
}

impl Regulator {
    pub fn load(ops: &Ops, s: &Src) -> Result<Regulator> {
        let r = "length_regulator.module";
        let mut convs = Vec::new();
        for i in 0..4 {
            convs.push((
                s.dev(ops, &format!("{r}.model.{}.weight", 3 * i), DIM * DIM * 3)?,
                s.dev(ops, &format!("{r}.model.{}.bias", 3 * i), DIM)?,
                s.dev(ops, &format!("{r}.model.{}.weight", 3 * i + 1), DIM)?,
                s.dev(ops, &format!("{r}.model.{}.bias", 3 * i + 1), DIM)?,
            ));
        }
        Ok(Regulator {
            proj: s.lin(ops, &format!("{r}.content_in_proj"), DIM, DIM, true, false)?,
            f0_emb: s.f(&format!("{r}.f0_embedding.weight"), F0_BINS * DIM)?,
            convs,
            last: (s.dev(ops, &format!("{r}.model.12.weight"), DIM * DIM)?, s.dev(ops, &format!("{r}.model.12.bias"), DIM)?),
            scratch: DevBuf::f32(&ops.gpu, 1024).map_err(|e| Error(e.0))?,
        })
    }

    /// cond [t, 768] (float32 on the card) from content frames `s` [n, 768] and F0 `f0` (Hz per 100th of a second), `t` mel frames
    pub fn run(&self, ops: &Ops, nsd: &Nsd, s: &[f32], n: usize, f0: &[f64], t: usize) -> Result<DevBuf> {
        let e = |x: nextsycl_core::Error| Error(x.0);
        if n == 0 || t == 0 || f0.is_empty() || s.len() != n * DIM {
            return Err(Error(format!("the length regulator: {n} content frames, {} pitch frames, {t} mel frames", f0.len())));
        }
        let mut g = vec![0f32; t * DIM];
        let mut p = vec![0f32; t * DIM];
        for i in 0..t {
            let j = nearest(i, n, t);
            g[i * DIM..(i + 1) * DIM].copy_from_slice(&s[j * DIM..(j + 1) * DIM]);
            let b = f0_bin(f0[nearest(i, f0.len(), t)]);
            p[i * DIM..(i + 1) * DIM].copy_from_slice(&self.f0_emb[b * DIM..(b + 1) * DIM]);
        }
        let gin = DevBuf::from_f32(&ops.gpu, &g).map_err(e)?;
        let pe = DevBuf::from_f32(&ops.gpu, &p).map_err(e)?;
        let x = DevBuf::f32(&ops.gpu, t * DIM).map_err(e)?;
        self.proj.apply(nsd, gin.ptr(), t, x.ptr(), Dt::F32)?;
        ops.add(x.fp(), pe.fp(), t * DIM)?;
        let mut cur = DevBuf::f32(&ops.gpu, t * DIM).map_err(e)?;
        ops.transpose(x.fp(), t, DIM, cur.fp())?;
        for (w, b, gm, bt) in &self.convs {
            let y = DevBuf::f32(&ops.gpu, t * DIM).map_err(e)?;
            ops.conv1d(cur.fp(), 1, DIM, t, w, DIM, 3, Some(b), 1, 1, 1, 1, y.fp())?;
            ops.gn_mish(y.fp(), DIM, t, gm, bt, 1e-5, &self.scratch)?;
            cur = y;
        }
        let y = DevBuf::f32(&ops.gpu, t * DIM).map_err(e)?;
        ops.conv1d(cur.fp(), 1, DIM, t, &self.last.0, DIM, 1, Some(&self.last.1), 1, 1, 0, 0, y.fp())?;
        let out = DevBuf::f32(&ops.gpu, t * DIM).map_err(e)?;
        ops.transpose(y.fp(), DIM, t, out.fp())?;
        ops.gpu.sync().map_err(e)?;
        Ok(out)
    }
}

struct Layer {
    attn_mod: Lin,
    ffn_mod: Lin,
    attn_nw: DevBuf,
    ffn_nw: DevBuf,
    qkv: Lin,
    wo: Lin,
    w13: Lin,
    w2: Lin,
    skip: Lin,
}

pub struct Dit {
    layers: Vec<Layer>,
    final_mod: Lin,
    final_nw: DevBuf,
    t0: (Vec<f32>, Vec<f32>),
    t2: (Vec<f32>, Vec<f32>),
    wx: Lin,
    wrest: Lin,
    cond_proj: Lin,
    unc_row: Vec<f32>,
    mlp1: Lin,
    mlp2: Lin,
    inv_freq: DevBuf,
}

/// What a check reads back from a run
#[derive(Default)]
pub struct DitTrace {
    /// cond_x_merge_linear's output for both passes [2, L, 768]
    pub input: Vec<f32>,
    /// the transformer's output after its last norm [2, L, 768]
    pub res: Vec<f32>,
    /// the first evaluation's velocity [2, L, 128] (time-major rows)
    pub v1: Vec<f32>,
}

impl Dit {
    pub fn load(ops: &Ops, s: &Src) -> Result<Dit> {
        let est = "cfm.module.estimator";
        let tr = format!("{est}.transformer");
        let mut layers = Vec::new();
        for i in 0..DEPTH {
            let l = format!("{tr}.layers.{i}");
            let (w1, w3) = (s.f(&format!("{l}.feed_forward.w1.weight"), FF * DIM)?, s.f(&format!("{l}.feed_forward.w3.weight"), FF * DIM)?);
            let w13: Vec<f32> = w1.into_iter().chain(w3).collect();
            layers.push(Layer {
                attn_mod: s.lin(ops, &format!("{l}.attention_norm.project_layer"), 2 * DIM, DIM, true, true)?,
                ffn_mod: s.lin(ops, &format!("{l}.ffn_norm.project_layer"), 2 * DIM, DIM, true, true)?,
                attn_nw: s.dev(ops, &format!("{l}.attention_norm.norm.weight"), DIM)?,
                ffn_nw: s.dev(ops, &format!("{l}.ffn_norm.norm.weight"), DIM)?,
                qkv: s.lin(ops, &format!("{l}.attention.wqkv"), 3 * DIM, DIM, false, true)?,
                wo: s.lin(ops, &format!("{l}.attention.wo"), DIM, DIM, false, true)?,
                w13: Lin::from_host(ops, &w13, 2 * FF, DIM, None, true)?,
                w2: s.lin(ops, &format!("{l}.feed_forward.w2"), DIM, FF, false, true)?,
                skip: s.lin(ops, &format!("{l}.skip_in_linear"), DIM, 2 * DIM, true, true)?,
            });
        }
        // cond_x_merge_linear [768, 1216] over [x 128, prompt mel 128, cond 768, style 192]: x's columns apart from the rest
        let mw = s.f(&format!("{est}.cond_x_merge_linear.weight"), DIM * (2 * MEL + DIM + STYLE))?;
        let mb = s.f(&format!("{est}.cond_x_merge_linear.bias"), DIM)?;
        let cols = 2 * MEL + DIM + STYLE;
        let (mut wx, mut wr) = (Vec::with_capacity(DIM * MEL), Vec::with_capacity(DIM * (cols - MEL)));
        for r in 0..DIM {
            wx.extend_from_slice(&mw[r * cols..r * cols + MEL]);
            wr.extend_from_slice(&mw[r * cols + MEL..(r + 1) * cols]);
        }
        let cpw = s.f(&format!("{est}.cond_projection.weight"), DIM * DIM)?;
        let cpb = s.f(&format!("{est}.cond_projection.bias"), DIM)?;
        // the unconditioned pass: [x, 0, cond_projection(0) = its bias, 0]
        let unc_row: Vec<f32> = (0..DIM).map(|r| mb[r] + wr[r * (cols - MEL) + MEL..r * (cols - MEL) + MEL + DIM].iter().zip(&cpb).map(|(a, b)| a * b).sum::<f32>()).collect();
        let base = 10000f32;
        let inv: Vec<f32> = (0..HEAD / 2).map(|i| 1.0 / base.powf(2.0 * i as f32 / HEAD as f32)).collect();
        Ok(Dit {
            layers,
            final_mod: s.lin(ops, &format!("{tr}.norm.project_layer"), 2 * DIM, DIM, true, true)?,
            final_nw: s.dev(ops, &format!("{tr}.norm.norm.weight"), DIM)?,
            t0: (s.f(&format!("{est}.t_embedder.mlp.0.weight"), DIM * 256)?, s.f(&format!("{est}.t_embedder.mlp.0.bias"), DIM)?),
            t2: (s.f(&format!("{est}.t_embedder.mlp.2.weight"), DIM * DIM)?, s.f(&format!("{est}.t_embedder.mlp.2.bias"), DIM)?),
            wx: Lin::from_host(ops, &wx, DIM, MEL, None, false)?,
            wrest: Lin::from_host(ops, &wr, DIM, cols - MEL, Some(&mb), false)?,
            cond_proj: Lin::from_host(ops, &cpw, DIM, DIM, Some(&cpb), false)?,
            unc_row,
            mlp1: s.lin(ops, &format!("{est}.final_mlp.0"), DIM, DIM, true, true)?,
            mlp2: s.lin(ops, &format!("{est}.final_mlp.2"), MEL, DIM, true, true)?,
            inv_freq: DevBuf::from_f32(&ops.gpu, &inv).map_err(|e| Error(e.0))?,
        })
    }

    pub fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.attn_mod.bytes() + l.ffn_mod.bytes() + l.qkv.bytes() + l.wo.bytes() + l.w13.bytes() + l.w2.bytes() + l.skip.bytes()).sum::<usize>()
            + self.final_mod.bytes() + self.wx.bytes() + self.wrest.bytes() + self.cond_proj.bytes() + self.mlp1.bytes() + self.mlp2.bytes()
    }

    /// The timestep embedder: sinusoids [cos, sin] of 1000 t, then Linear, SiLU, Linear
    fn time_embedding(&self, t: f32) -> Vec<f32> {
        let half = 128usize;
        let mut e = vec![0f32; 256];
        for i in 0..half {
            let f = (-(10000f32).ln() * i as f32 / half as f32).exp();
            let a = 1000.0 * t * f;
            e[i] = a.cos();
            e[half + i] = a.sin();
        }
        let lin = |w: &[f32], b: &[f32], x: &[f32], n: usize, k: usize| -> Vec<f32> { (0..n).map(|o| b[o] + w[o * k..(o + 1) * k].iter().zip(x).map(|(a, b)| a * b).sum::<f32>()).collect() };
        let h: Vec<f32> = lin(&self.t0.0, &self.t0.1, &e, DIM, 256).into_iter().map(silu).collect();
        lin(&self.t2.0, &self.t2.1, &h, DIM, DIM)
    }

    /// The made mel [128, L - m1] (channel-first, on the card) and its frames. `cond` [L, 768]: the prompt's rows then the source's; `prompt_mel`
    /// the prompt's mel [m1, 128] (time-major); `style` the 192 numbers; `z` the noise [L, 128] (time-major).
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, ops: &Ops, nsd: &Nsd, cond: &DevBuf, prompt_mel: &[f32], style: &[f32], z: &[f32], steps: usize, cfg: f32, mut trace: Option<&mut DitTrace>) -> Result<(DevBuf, usize)> {
        let gpu = &ops.gpu;
        let e = |x: nextsycl_core::Error| Error(x.0);
        let l = cond.len / (4 * DIM);
        let m1 = prompt_mel.len() / MEL;
        if l <= m1 || z.len() != l * MEL || style.len() != STYLE || steps == 0 {
            return Err(Error(format!("the diffusion: {l} rows, a prompt of {m1}, noise for {}, style of {}, {steps} steps", z.len() / MEL, style.len())));
        }
        let rows = 2 * l;
        // what does not change with the step: cond_projection(cond), then the input projection of [prompt mel, that, style] with its bias
        let cp = DevBuf::f32(gpu, l * DIM).map_err(e)?;
        self.cond_proj.apply(nsd, cond.ptr(), l, cp.ptr(), Dt::F32)?;
        let mut pm = vec![0f32; l * MEL];
        pm[..m1 * MEL].copy_from_slice(prompt_mel);
        let pmd = DevBuf::from_f32(gpu, &pm).map_err(e)?;
        let sty = DevBuf::from_f32(gpu, style).map_err(e)?;
        let rest = DevBuf::f32(gpu, l * (MEL + DIM + STYLE)).map_err(e)?;
        ops.cat3_row(pmd.fp(), MEL, cp.fp(), DIM, sty.fp(), STYLE, l, rest.fp())?;
        let ccond = DevBuf::f32(gpu, l * DIM).map_err(e)?;
        self.wrest.apply(nsd, rest.ptr(), l, ccond.ptr(), Dt::F32)?;
        let cn = DevBuf::from_f32(gpu, &self.unc_row).map_err(e)?;
        drop((cp, pmd, rest));

        // the time schedule: t_span = linspace(0, 1, steps + 1); each step's embedding and the modulations it gives every norm
        let t_span: Vec<f32> = (0..=steps).map(|i| i as f32 / steps as f32).collect();
        let mut ts = Vec::with_capacity(steps);
        let mut t = t_span[0];
        for s in 0..steps {
            ts.push(t);
            t += t_span[s + 1] - t_span[s];
        }
        let t1: Vec<f32> = ts.iter().flat_map(|t| self.time_embedding(*t)).collect();
        let t1f = DevBuf::from_f32(gpu, &t1).map_err(e)?;
        let t1h = DevBuf::new(gpu, t1.len() * 2).map_err(e)?;
        ops.to_half(t1f.fp(), t1h.ptr(), t1.len())?;
        // mods[(2 i + {0 attention, 1 ffn}) * steps + s] and the final one at the end, each [1536] (scale then shift)
        let nm = 2 * DEPTH + 1;
        let mods = DevBuf::f32(gpu, nm * steps * 2 * DIM).map_err(e)?;
        for (i, ly) in self.layers.iter().enumerate() {
            ly.attn_mod.apply(nsd, t1h.ptr(), steps, fp(&mods, (2 * i) * steps * 2 * DIM).cast(), Dt::F32)?;
            ly.ffn_mod.apply(nsd, t1h.ptr(), steps, fp(&mods, (2 * i + 1) * steps * 2 * DIM).cast(), Dt::F32)?;
        }
        self.final_mod.apply(nsd, t1h.ptr(), steps, fp(&mods, (nm - 1) * steps * 2 * DIM).cast(), Dt::F32)?;

        let mut lat0 = z.to_vec();
        lat0[..m1 * MEL].iter_mut().for_each(|v| *v = 0.0);
        let lat = DevBuf::from_f32(gpu, &lat0).map_err(e)?;
        let xp = DevBuf::f32(gpu, l * DIM).map_err(e)?;
        let x = DevBuf::f32(gpu, rows * DIM).map_err(e)?;
        let hn = DevBuf::new(gpu, rows * DIM * 2).map_err(e)?;
        let qkv = DevBuf::new(gpu, rows * 3 * DIM * 2).map_err(e)?;
        let att = DevBuf::new(gpu, rows * DIM * 2).map_err(e)?;
        let o = DevBuf::f32(gpu, rows * DIM).map_err(e)?;
        let mid = DevBuf::new(gpu, rows * 2 * FF * 2).map_err(e)?;
        let sw = DevBuf::new(gpu, rows * FF * 2).map_err(e)?;
        let catb = DevBuf::new(gpu, rows * 2 * DIM * 2).map_err(e)?;
        let mlp = DevBuf::f32(gpu, rows * DIM).map_err(e)?;
        let vel = DevBuf::f32(gpu, rows * MEL).map_err(e)?;
        let skips: Vec<DevBuf> = (0..EMIT).map(|_| DevBuf::f32(gpu, rows * DIM).map_err(e)).collect::<Result<_>>()?;
        for s in 0..steps {
            self.wx.apply(nsd, lat.ptr(), l, xp.ptr(), Dt::F32)?;
            ops.step_in(xp.fp(), ccond.fp(), cn.fp(), l, DIM, x.fp())?;
            if s == 0 {
                if let Some(t) = trace.as_deref_mut() {
                    gpu.sync().map_err(e)?;
                    t.input = x.to_f32().map_err(e)?;
                }
            }
            let md = |idx: usize| fp(&mods, (idx * steps + s) * 2 * DIM) as *const f32;
            for (i, ly) in self.layers.iter().enumerate() {
                if i >= RECEIVE_FROM {
                    let sk = &skips[DEPTH - 1 - i];
                    ops.cat2(x.fp(), DIM, sk.fp(), DIM, rows, catb.ptr(), true)?;
                    ly.skip.apply(nsd, catb.ptr(), rows, x.ptr(), Dt::F32)?;
                }
                ops.rms_ada(x.fp(), rows, DIM, &ly.attn_nw, md(2 * i), EPS, hn.ptr())?;
                ly.qkv.apply(nsd, hn.ptr(), rows, qkv.ptr(), Dt::F16)?;
                ops.rope_il(qkv.ptr(), 3 * DIM, rows, l, HEADS, HEAD, &self.inv_freq)?;
                ops.rope_il(hp(&qkv, DIM), 3 * DIM, rows, l, HEADS, HEAD, &self.inv_freq)?;
                nsd.attention_batch(qkv.ptr(), hp(&qkv, DIM) as *const _, hp(&qkv, 2 * DIM) as *const _, Dt::F16, 2, l, HEADS, HEAD, 3 * DIM, att.ptr(), Dt::F16).map_err(e)?;
                ly.wo.apply(nsd, att.ptr(), rows, o.ptr(), Dt::F32)?;
                nsd.gate_add(x.ptr(), Dt::F32, rows, DIM, o.ptr(), Dt::F32, std::ptr::null(), std::ptr::null()).map_err(e)?;
                ops.rms_ada(x.fp(), rows, DIM, &ly.ffn_nw, md(2 * i + 1), EPS, hn.ptr())?;
                ly.w13.apply(nsd, hn.ptr(), rows, mid.ptr(), Dt::F16)?;
                ops.swiglu(mid.ptr(), rows, FF, sw.ptr())?;
                ly.w2.apply(nsd, sw.ptr(), rows, o.ptr(), Dt::F32)?;
                nsd.gate_add(x.ptr(), Dt::F32, rows, DIM, o.ptr(), Dt::F32, std::ptr::null(), std::ptr::null()).map_err(e)?;
                if i < EMIT {
                    skips[i].copy_within(0, &x, 0, rows * DIM * 4).map_err(e)?;
                }
            }
            ops.rms_ada(x.fp(), rows, DIM, &self.final_nw, md(nm - 1), EPS, hn.ptr())?;
            if s == 0 {
                if let Some(t) = trace.as_deref_mut() {
                    gpu.sync().map_err(e)?;
                    let mut h = vec![0u8; hn.len];
                    hn.read(0, &mut h).map_err(e)?;
                    t.res = h.chunks_exact(2).map(|c| nextsycl_gguf::safetensors::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                }
            }
            self.mlp1.apply(nsd, hn.ptr(), rows, mlp.ptr(), Dt::F32)?;
            ops.silu(mlp.fp(), rows * DIM)?;
            ops.to_half(mlp.fp(), hn.ptr(), rows * DIM)?;
            self.mlp2.apply(nsd, hn.ptr(), rows, vel.ptr(), Dt::F32)?;
            if s == 0 {
                if let Some(t) = trace.as_deref_mut() {
                    gpu.sync().map_err(e)?;
                    t.v1 = vel.to_f32().map_err(e)?;
                }
            }
            // the prompt's rows stay 0
            let (n, off) = ((l - m1) * MEL, m1 * MEL);
            ops.cfg_step(fp(&lat, off), fp(&vel, off), fp(&vel, l * MEL + off), n, 1.0 + cfg, t_span[s + 1] - t_span[s])?;
        }
        let ls = l - m1;
        let mel = DevBuf::f32(gpu, MEL * ls).map_err(e)?;
        ops.transpose(fp(&lat, m1 * MEL), ls, MEL, mel.fp())?;
        gpu.sync().map_err(e)?;
        Ok((mel, ls))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_is_torchs_floor_of_the_scaled_index() {
        // 4 -> 7: scale 4/7
        let idx: Vec<usize> = (0..7).map(|i| nearest(i, 4, 7)).collect();
        assert_eq!(idx, vec![0, 0, 1, 1, 2, 2, 3]);
        assert_eq!(nearest(6, 4, 4), 3);
    }

    #[test]
    fn pitch_bins_follow_the_references_quirks() {
        // unvoiced is bin 1; the range 50..1100 Hz spans bins 1..255; above the top the reference's arithmetic wraps to 0
        assert_eq!(f0_bin(0.0), 1);
        assert_eq!(f0_bin(50.0), 1);
        let a = f0_bin(220.0);
        let b = f0_bin(440.0);
        assert!(a > 1 && b > a && b < 256, "{a} {b}");
        assert_eq!(f0_bin(5000.0), 0);
    }
}
