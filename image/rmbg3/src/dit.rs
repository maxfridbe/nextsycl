//! The transformer: Bria's Fibo 2.0 (diffusers' transformer_bria_fibo2.py), Z-Image's single-stream block at 3,584
//! features (28 heads x 128), 44 of them after two refiner blocks, reading the text encoder in two ways: a perceiver
//! squeezes its states into "gist" tokens that stand before the picture's, and five injection blocks cross-attend to
//! them.
//!
//! ```text
//!   x_embedder([noisy matte's patches | picture's patches]) -> 2 refiner blocks
//!   gist = perceiver(latent_queries[:g], text[0])                    (once a picture: no timestep in it)
//!   [gist | noisy | picture] -> 44 blocks -> the noisy rows: layernorm * (1 + scale), linear -> velocity
//!   block: x += tanh(g1) * rmsnorm(attention(rmsnorm(x) * (1 + s1)))
//!          x += tanh(gate) * rmsnorm(cross_attention(rmsnorm(x), text[1 + i]))      (blocks 6, 14, 22, 30, 38; no RoPE)
//!          x += tanh(g2) * rmsnorm(w2(silu(w1 h) * w3 h)),  h = rmsnorm(x) * (1 + s2)
//! ```
//!
//! s1 g1 s2 g2 come from the timestep's embedding for the noisy rows and from timestep 0's for the clean ones (gist and
//! picture): each pass takes both and the noisy rows' range. Positions (frame, row, column): gist token j at (1 + j, 0,
//! 0), the noisy matte on frame 513, the picture on frame 514; the RoPE turns the feature pairs (2i, 2i + 1).
//!
//! Activations: the residual stream float32, the products' inputs half. q | k | v are made half at 1/16 and the gated
//! product at 1/256 (both grow past what half holds well in the deep blocks), folded into the int8 matrices' row scales
//! or the activation; the products after them come float32 into an rms norm, which is blind to the scale but for its
//! epsilon (scaled with it).
//!
//! With the silo (ffi.rs), the pass before each int8 product leaves the product's input itself - rotated, in int8 with a
//! scale a row - instead of half rows the product would turn into that. The attention stays in half: q and k in int8
//! (SageAttention, which other engines use at this length) ruin the matte (docs/ports/rmbg-3.0.md).

use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

use crate::ffi::{self, check, Silo};
use crate::mat::{Mat, Weights};

pub const DIM: usize = 3584;
const HEADS: usize = 28;
const HEAD: usize = 128;
/// a patch: 2 x 2 x 32 latent channels, feature c * 4 + dy * 2 + dx
pub const PATCH_IN: usize = 128;
/// a text bundle's width: three of the encoder's layers side by side
pub const TEXT: usize = 7680;
const EPS: f32 = 1e-5;
const ADALN: usize = 256;
const AXES: [usize; 3] = [32, 48, 48];
const THETA: f64 = 256.0;
/// the blocks that read the text encoder, each its own bundle (1 + its place here; bundle 0 is the perceiver's)
pub const INJECT: [usize; 5] = [6, 14, 22, 30, 38];
/// the picture's frame is the one after the noisy matte's
const MATTE_FRAME: i64 = 513;
/// the scale q | k | v are made half at, and the epsilon of the norms after them
const QKV_SCALE: f32 = 1.0 / 16.0;
const EPS_QKV: f32 = EPS * QKV_SCALE * QKV_SCALE;
/// the scale the gated product is made half at (the silo's stays float32 up to the next product's rounding: none)
const ACT_SCALE: f32 = 1.0 / 256.0;

/// Gist tokens for `text` tokens: 256 at 256 tokens to 512 at 2,048, up to a multiple of 64
pub fn gist_count(text: usize) -> usize {
    let ratio = ((text as f64 - 256.0) / 1792.0).clamp(0.0, 1.0);
    (((256.0 + ratio * 256.0) / 64.0).ceil() as usize * 64).clamp(256, 512)
}

struct Attention {
    /// [q | k | v] of one input (a block's own), or q alone with `kv` of another
    q: Mat,
    kv: Option<Mat>,
    o: Mat,
    norm_q: DevBuf,
    norm_k: DevBuf,
}

struct Ffn {
    w13: Mat,
    w2: Mat,
}

struct Inject {
    att: Attention,
    n1: DevBuf,
    n2: DevBuf,
    /// tanh(cross_attn_gate), once a feature (the residual pass's form)
    gate: DevBuf,
}

struct Block {
    att: Attention,
    ffn: Ffn,
    n1: DevBuf,
    n2: DevBuf,
    f1: DevBuf,
    f2: DevBuf,
    ada: (DevBuf, DevBuf),
    inject: Option<Inject>,
}

struct Perceiver {
    cross: Attention,
    own: Attention,
    ffn: Ffn,
    cn: DevBuf,
    sn: DevBuf,
    fnorm: DevBuf,
}

pub struct Dit {
    gpu: Arc<Gpu>,
    k: &'static ffi::Api,
    /// the silo's passes, when built and this GPU runs them (None: the engine's own kernels and the shared ones)
    silo: Option<&'static Silo>,
    x_w: DevBuf,
    x_b: DevBuf,
    t1: (Vec<f32>, Vec<f32>),
    t2: (Vec<f32>, Vec<f32>),
    refiner: Vec<Block>,
    layers: Vec<Block>,
    queries: Vec<f32>,
    perceiver: Vec<Perceiver>,
    norm_out: DevBuf,
    final_ada: (Vec<f32>, Vec<f32>),
    final_w: DevBuf,
    final_b: DevBuf,
    pub bytes: u64,
}

/// The modulations of every block at a picture's levels and, last, at timestep 0: float32 [levels + 1, 4, DIM] a block
/// (scale1, tanh(gate1), scale2, tanh(gate2)), and the final layer's scale a level
struct Mods {
    refiner: Vec<DevBuf>,
    layers: Vec<DevBuf>,
    final_scale: Vec<DevBuf>,
    clean: usize,
}

/// A block's modulation in one step: its noisy rows' and the others'
#[derive(Clone, Copy)]
struct Mod {
    noisy: *const f32,
    clean: *const f32,
    rows: (usize, usize),
}

impl Mod {
    /// (the noisy rows', the others') part `which`: 0 scale1, 1 gate1, 2 scale2, 3 gate2
    fn part(&self, which: usize) -> (*const f32, *const f32) {
        (self.noisy.wrapping_add(which * DIM), self.clean.wrapping_add(which * DIM))
    }
}

/// What the text encoder gives the transformer, once a picture
pub struct Text {
    pub gist: DevBuf,
    pub gists: usize,
    tokens: usize,
    /// the injection blocks' [k | v], k normed, half at QKV_SCALE
    kv: Vec<DevBuf>,
}

/// A picture's passes: what its steps share
pub struct Pass {
    hw: (usize, usize),
    cs: DevBuf,
    mods: Mods,
    x: DevBuf,
    t: Tmp,
}

/// Intermediates for a check: (name, values)
pub type Grabs = Vec<(String, Vec<f32>)>;

/// (cos, sin) a token and pair for positions (frame, row, column)
pub fn rope_table(idx: &[[i64; 3]]) -> Vec<f32> {
    let inv: Vec<(usize, f64)> = AXES.iter().enumerate()
        .flat_map(|(a, d)| (0..d / 2).map(move |i| (a, 1.0 / THETA.powf(2.0 * i as f64 / *d as f64)))).collect();
    idx.iter().flat_map(|p| inv.iter().flat_map(move |(a, f)| {
        let t = p[*a] as f64 * f;
        [t.cos() as f32, t.sin() as f32]
    })).collect()
}

fn host_linear(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).zip(b).map(|(row, bi)| row.iter().zip(x).map(|(a, c)| *a as f64 * *c as f64).sum::<f64>() as f32 + bi).collect()
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|x| *x /= 1.0 + (-*x).exp());
}

fn half_at(b: &DevBuf, n: usize) -> *mut c_void {
    b.ptr().cast::<u16>().wrapping_add(n).cast()
}

fn f_at(b: &DevBuf, n: usize) -> *mut f32 {
    b.fp().wrapping_add(n)
}

/// A profile in progress: the clock since the last lap, the seconds by part
type Prof = (Instant, Vec<(&'static str, f64)>);

/// Where a product's input is
#[derive(Clone, Copy, PartialEq)]
enum Src {
    /// the last norm's rows
    Row,
    /// the attention's result
    Att,
    /// the gated activation's rows
    Act,
}

/// A pass's buffers, for up to `rows` rows
pub struct Tmp {
    /// when profiling: the clock and the seconds by part
    prof: RefCell<Option<Prof>>,
    /// the silo, in the passes that use it
    silo: Option<&'static Silo>,
    h: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    /// a projection's output before the norm it goes into: float32, or with the silo half without its rows' scales (rs)
    of: DevBuf,
    gp: DevBuf,
    /// the gated activation's rows; with the silo the next product's input in int8, and its scale a row
    act: DevBuf,
    rs: DevBuf,
}

impl Tmp {
    fn new(gpu: &Arc<Gpu>, rows: usize, ffn: usize, silo: Option<&'static Silo>) -> Result<Tmp> {
        Ok(Tmp {
            prof: RefCell::new(None),
            silo,
            h: DevBuf::new(gpu, if silo.is_some() { 1 } else { rows * DIM * 2 })?,
            qkv: DevBuf::new(gpu, rows * 3 * DIM * 2)?,
            att: DevBuf::new(gpu, rows * DIM * 2)?,
            of: DevBuf::new(gpu, rows * DIM * if silo.is_some() { 2 } else { 4 })?,
            gp: DevBuf::new(gpu, rows * 2 * ffn * 2)?,
            act: DevBuf::new(gpu, rows * ffn * if silo.is_some() { 1 } else { 2 })?,
            rs: DevBuf::f32(gpu, rows)?,
        })
    }

    /// When profiling: the GPU waited for, the seconds since the last lap added to `name`'s
    fn lap(&self, nsd: &Nsd, name: &'static str) -> Result<()> {
        if let Some((t0, acc)) = self.prof.borrow_mut().as_mut() {
            nsd.wait()?;
            let s = t0.elapsed().as_secs_f64();
            *t0 = Instant::now();
            match acc.iter_mut().find(|(n, _)| *n == name) {
                Some(e) => e.1 += s,
                None => acc.push((name, s)),
            }
        }
        Ok(())
    }
}

/// Bytes of a picture's passes over `rows` tokens (the memory plan): the buffers of `Tmp`, x, the rotations, the rows the
/// int8 product keeps
pub fn work_bytes(rows: usize) -> u64 {
    (rows * (DIM * (2 + 6 + 2 + 4 + 4) + 9728 * (4 + 2) + HEAD * 4) + 8192 * 9728 * 5 / 4) as u64
}

/// What one pass norms its result to, for the pass after it: the norm's weight and the modulation's part, or none
type Next = Option<(*const f32, Option<(*const f32, *const f32)>)>;

impl Dit {
    pub fn load(st: &SafeTensors, nsd: &Nsd, log: &mut dyn FnMut(String)) -> Result<Dit> {
        let t0 = Instant::now();
        let gpu = nsd.gpu.clone();
        let w = Weights::new(st, &gpu)?;
        let ffn = |p: &str| -> Result<Ffn> {
            let f = Ffn { w13: w.mat(&format!("{p}.w13"), 1.0)?, w2: w.mat(&format!("{p}.w2"), 1.0)? };
            if f.w13.n != 2 * f.w2.k || f.w2.n != DIM || f.w13.k != DIM {
                return Err(Error(format!("{p}: [{}, {}] and [{}, {}] are not a gated MLP of {DIM}", f.w13.n, f.w13.k, f.w2.n, f.w2.k)));
            }
            Ok(f)
        };
        // q alone and the text's (or its own rows') k | v
        let apart = |p: &str| -> Result<Attention> {
            Ok(Attention {
                q: w.mat(&format!("{p}.to_q"), QKV_SCALE)?,
                kv: Some(w.mat(&format!("{p}.to_kv"), QKV_SCALE)?),
                o: w.mat(&format!("{p}.to_out"), 1.0)?,
                norm_q: w.vec(&format!("{p}.norm_q.weight"))?,
                norm_k: w.vec(&format!("{p}.norm_k.weight"))?,
            })
        };
        let block = |p: &str, inject: bool| -> Result<Block> {
            Ok(Block {
                att: Attention {
                    q: w.mat(&format!("{p}.attention.qkv"), QKV_SCALE)?,
                    kv: None,
                    o: w.mat(&format!("{p}.attention.out"), 1.0)?,
                    norm_q: w.vec(&format!("{p}.attention.q_norm.weight"))?,
                    norm_k: w.vec(&format!("{p}.attention.k_norm.weight"))?,
                },
                ffn: ffn(&format!("{p}.feed_forward"))?,
                n1: w.vec(&format!("{p}.attention_norm1.weight"))?,
                n2: w.vec(&format!("{p}.attention_norm2.weight"))?,
                f1: w.vec(&format!("{p}.ffn_norm1.weight"))?,
                f2: w.vec(&format!("{p}.ffn_norm2.weight"))?,
                ada: (w.vec(&format!("{p}.adaLN_modulation.0.weight"))?, w.vec(&format!("{p}.adaLN_modulation.0.bias"))?),
                inject: if inject {
                    let g = w.host(&format!("{p}.cross_attn_gate"))?;
                    let g = g.first().ok_or_else(|| Error(format!("{p}: an empty cross_attn_gate")))?.tanh();
                    Some(Inject {
                        att: apart(&format!("{p}.cross_attention"))?,
                        n1: w.vec(&format!("{p}.cross_attn_norm1.weight"))?,
                        n2: w.vec(&format!("{p}.cross_attn_norm2.weight"))?,
                        gate: DevBuf::from_f32(&gpu, &vec![g; DIM])?,
                    })
                } else {
                    None
                },
            })
        };
        let count = |pre: &str, post: &str| (0..).take_while(|i| st.tensor(&format!("{pre}.{i}.{post}")).is_some()).count();
        let (nl, nr, np) = (count("layers", "attention.qkv.weight"), count("noise_refiner", "attention.qkv.weight"), count("perceiver.layers", "ffn.w2.weight"));
        if (nl, nr, np) != (44, 2, 2) {
            return Err(Error(format!("{}: {nl} blocks, {nr} refiners, {np} perceiver layers, not RMBG-3.0's 44, 2, 2 (rmbg3_int8_convrot.safetensors)", st.path.display())));
        }
        let pair = |n: &str| -> Result<(Vec<f32>, Vec<f32>)> { Ok((w.host(&format!("{n}.weight"))?, w.host(&format!("{n}.bias"))?)) };
        let mut dit = Dit {
            gpu: gpu.clone(),
            k: ffi::api()?,
            // SAFETY: a query of the GPU's sub-group sizes.
            silo: ffi::silo()?.filter(|s| unsafe { (s.supported)(gpu.raw(), DIM as i64) } == 1),
            x_w: w.vec("x_embedder.weight")?,
            x_b: w.vec("x_embedder.bias")?,
            t1: pair("t_embedder.mlp.0")?,
            t2: pair("t_embedder.mlp.2")?,
            refiner: (0..nr).map(|i| block(&format!("noise_refiner.{i}"), false)).collect::<Result<_>>()?,
            layers: (0..nl).map(|i| block(&format!("layers.{i}"), INJECT.contains(&i))).collect::<Result<_>>()?,
            queries: w.host("perceiver.latent_queries")?,
            perceiver: (0..np).map(|i| {
                let p = format!("perceiver.layers.{i}");
                Ok(Perceiver {
                    cross: apart(&format!("{p}.cross_attention"))?,
                    own: apart(&format!("{p}.self_attention"))?,
                    ffn: ffn(&format!("{p}.ffn"))?,
                    cn: w.vec(&format!("{p}.cross_attn_norm.weight"))?,
                    sn: w.vec(&format!("{p}.self_attn_norm.weight"))?,
                    fnorm: w.vec(&format!("{p}.ffn_norm.weight"))?,
                })
            }).collect::<Result<_>>()?,
            norm_out: w.vec("perceiver.norm_out.weight")?,
            final_ada: pair("final_layer.adaLN_modulation.1")?,
            final_w: w.vec("final_layer.linear.weight")?,
            final_b: w.vec("final_layer.linear.bias")?,
            bytes: 0,
        };
        dit.bytes = w.bytes.get();
        log(format!("rmbg3 dit: {nl} blocks ({:.2} GiB, int8) on {} in {:.1} s ({})", dit.bytes as f64 / (1u64 << 30) as f64, gpu.name, t0.elapsed().as_secs_f64(),
                    if dit.silo.is_some() { "the silo's passes" } else { "no silo" }));
        Ok(dit)
    }

    fn ffn_width(&self) -> usize {
        self.layers[0].ffn.w2.k
    }

    /// The modulations at the noise levels `levels` and at timestep 0
    fn mods(&self, levels: &[f32]) -> Result<Mods> {
        let gpu = &self.gpu;
        let ts: Vec<f64> = levels.iter().map(|s| *s as f64 * 1000.0).chain([0.0]).collect();
        let (mut embs, mut finals) = (Vec::new(), Vec::new());
        for t in &ts {
            let mut e = vec![0f32; ADALN];
            for i in 0..ADALN / 2 {
                let a = t * (-(10000f64).ln() * i as f64 / (ADALN / 2) as f64).exp();
                e[i] = a.cos() as f32;
                e[ADALN / 2 + i] = a.sin() as f32;
            }
            let mut h = host_linear(&self.t1.0, &self.t1.1, &e);
            silu(&mut h);
            let mut emb = host_linear(&self.t2.0, &self.t2.1, &h);
            embs.extend_from_slice(&emb);
            silu(&mut emb);
            finals.push(DevBuf::from_f32(gpu, &host_linear(&self.final_ada.0, &self.final_ada.1, &emb))?);
        }
        let ed = DevBuf::from_f32(gpu, &embs)?;
        let one = |b: &Block| -> Result<DevBuf> {
            let out = DevBuf::f32(gpu, ts.len() * 4 * DIM)?;
            // SAFETY: ed holds the timesteps' 256 floats, the matrix [4 DIM, 256] and its bias, out 4 DIM floats a timestep.
            check(unsafe { (self.k.mods)(gpu.raw(), ed.fp(), ts.len() as i64, ADALN as i64, b.ada.0.fp(), b.ada.1.fp(), DIM as i64, out.fp()) }, "modulation")?;
            Ok(out)
        };
        let m = Mods {
            refiner: self.refiner.iter().map(one).collect::<Result<_>>()?,
            layers: self.layers.iter().map(one).collect::<Result<_>>()?,
            final_scale: finals,
            clean: ts.len() - 1,
        };
        gpu.sync()?;
        Ok(m)
    }

    /// The product of `a` with the rows of `from`: half into `out`, or into t.of (None: what the residual pass takes)
    fn product(&self, nsd: &Nsd, a: &Mat, from: Src, m: usize, out: Option<*mut c_void>, t: &Tmp) -> Result<()> {
        let to = out.unwrap_or(t.of.ptr());
        let Some(sl) = t.silo else {
            let dt = if out.is_some() { Dt::F16 } else { Dt::F32 };
            return a.apply(nsd, match from { Src::Row => &t.h, Src::Att => &t.att, Src::Act => &t.act }.ptr(), m, to, dt);
        };
        if from == Src::Att {
            // SAFETY: t.att holds m x DIM halves, t.act at least as many bytes, t.rs m floats.
            check(unsafe { (sl.rows)(self.gpu.raw(), t.att.ptr(), m as i64, DIM as i64, t.act.ptr().cast(), t.rs.fp()) }, "the attention's rows")?;
        }
        a.apply_q8(sl, &t.act, &t.rs, m, to, out.is_none())
    }

    /// The next product's input (t.h; with the silo t.act and t.rs) = rmsnorm(x [m, DIM] float32)
    fn norm(&self, x: &DevBuf, m: usize, w: &DevBuf, t: &Tmp) -> Result<()> {
        let nul = std::ptr::null();
        self.norm_rows(x, m, w, (nul, nul), (0, 0), t)
    }

    /// The same times 1 + scale: `s` (the noisy rows', the others'), the noisy rows `rows`
    fn norm_rows(&self, x: &DevBuf, m: usize, w: &DevBuf, s: (*const f32, *const f32), rows: (usize, usize), t: &Tmp) -> Result<()> {
        let (g, m, c, r0, r1) = (self.gpu.raw(), m as i64, DIM as i64, rows.0 as i64, rows.1 as i64);
        // SAFETY: x holds m x DIM floats; t.h as many halves, or t.act as many bytes and t.rs m floats; the weight and scales
        // DIM floats each.
        check(match t.silo {
            Some(sl) => unsafe { (sl.norm)(g, x.fp(), m, c, w.fp(), EPS, s.0, s.1, r0, r1, t.act.ptr().cast(), t.rs.fp()) },
            None => unsafe { (self.k.norm)(g, x.fp(), m, c, w.fp(), EPS, s.0, s.1, r0, r1, t.h.ptr(), c) },
        }, "norm")
    }

    /// k | v of `src` (half [n, kv.k]) as the attention reads them: half [n, 2 DIM] at QKV_SCALE, k normed
    fn kv_of(&self, nsd: &Nsd, a: &Attention, src: *const c_void, n: usize) -> Result<DevBuf> {
        let kv = a.kv.as_ref().ok_or_else(|| Error("an attention without its own k | v".into()))?;
        let out = DevBuf::new(&self.gpu, n * 2 * DIM * 2)?;
        kv.apply(nsd, src, n, out.ptr(), Dt::F16)?;
        nsd.rms_rope(out.ptr(), Dt::F16, n, HEADS, HEAD, 2 * DIM, a.norm_k.ptr(), EPS_QKV, none(), 0)?;
        Ok(out)
    }

    /// t.of [m, DIM] = the attention of the last norm's rows over `kv` [n, 2 DIM] (`kv_of`), no positions, at QKV_SCALE
    fn cross(&self, nsd: &Nsd, a: &Attention, m: usize, kv: &DevBuf, n: usize, t: &Tmp) -> Result<()> {
        self.product(nsd, &a.q, Src::Row, m, Some(t.qkv.ptr()), t)?;
        nsd.rms_rope(t.qkv.ptr(), Dt::F16, m, HEADS, HEAD, DIM, a.norm_q.ptr(), EPS_QKV, none(), 0)?;
        nsd.attention_qk(t.qkv.ptr(), m, DIM, kv.ptr(), half_at(kv, DIM), n, 2 * DIM, Dt::F16, HEADS, HEAD, t.att.ptr(), Dt::F16)?;
        self.product(nsd, &a.o, Src::Att, m, None, t)
    }

    /// t.of [m, DIM] = w2(silu(w1 h) * w3 h) of the last norm's rows h, at the scale that comes back
    fn ffn(&self, nsd: &Nsd, f: &Ffn, m: usize, t: &Tmp) -> Result<f32> {
        self.product(nsd, &f.w13, Src::Row, m, Some(t.gp.ptr()), t)?;
        t.lap(nsd, "w1 | w3 product")?;
        let (g, mi, k) = (self.gpu.raw(), m as i64, f.w2.k as i64);
        // SAFETY: t.gp holds m rows of 2 w2.k halves, t.act of w2.k (or as many bytes, and t.rs m floats).
        check(match t.silo {
            Some(sl) => unsafe { (sl.swiglu)(g, t.gp.ptr(), mi, k, t.act.ptr().cast(), t.rs.fp()) },
            None => unsafe { (self.k.swiglu)(g, t.gp.ptr(), mi, k, ACT_SCALE, t.act.ptr()) },
        }, "swiglu")?;
        t.lap(nsd, "swiglu")?;
        self.product(nsd, &f.w2, Src::Act, m, None, t)?;
        t.lap(nsd, "w2 product")?;
        Ok(if t.silo.is_some() { 1.0 } else { ACT_SCALE })
    }

    /// x += gate * rmsnorm(t.of), then the next product's input = the next pass's input norm of x
    #[allow(clippy::too_many_arguments)]
    fn residual(&self, x: &DevBuf, m: usize, w: &DevBuf, eps: f32, gate: (*const f32, *const f32), rows: (usize, usize), next: Next, t: &Tmp) -> Result<()> {
        let nul = std::ptr::null();
        let (g, x, m, c, r0, r1) = (self.gpu.raw(), x.fp(), m as i64, DIM as i64, rows.0 as i64, rows.1 as i64);
        let (wb, s) = next.map_or((nul, (nul, nul)), |(wb, s)| (wb, s.unwrap_or((nul, nul))));
        let to = |b: &DevBuf| if next.is_some() { b.ptr() } else { std::ptr::null_mut() };
        // SAFETY: x holds m x DIM floats; t.of as many (halves, with the silo); t.h as many halves, or t.act as many bytes and
        // t.rs m floats; the weights, gates and scales DIM floats each.
        check(match t.silo {
            Some(sl) => unsafe { (sl.residual)(g, t.of.ptr(), x, m, c, w.fp(), eps, gate.0, gate.1, r0, r1, wb, EPS, s.0, s.1, to(&t.act).cast(), t.rs.fp()) },
            None => unsafe { (self.k.residual)(g, t.of.fp(), x, m, c, w.fp(), eps, gate.0, gate.1, r0, r1, wb, EPS, s.0, s.1, to(&t.h)) },
        }, "residual")
    }

    /// One block over x float32 [m, DIM] in place, its first product's input already made; `text`: the injection's k | v and its
    /// rows; `next`: the input norm of the block after it, made by this one's last pass
    #[allow(clippy::too_many_arguments)]
    fn block(&self, nsd: &Nsd, b: &Block, x: &DevBuf, m: usize, cs: &DevBuf, md: Mod, text: Option<(&DevBuf, usize)>, next: Next, t: &Tmp) -> Result<()> {
        let w = 3 * DIM;
        self.product(nsd, &b.att.q, Src::Row, m, Some(t.qkv.ptr()), t)?;
        t.lap(nsd, "q k v product")?;
        // SAFETY: t.qkv holds m rows of 3 DIM halves; the norms 128 floats, cs m x 128.
        check(unsafe { (self.k.qk_rope)(self.gpu.raw(), t.qkv.ptr(), m as i64, HEADS as i64, HEAD as i64, w as i64, DIM as i64, b.att.norm_q.fp(), b.att.norm_k.fp(), EPS_QKV,
                                        cs.fp()) }, "q k norm + rope")?;
        t.lap(nsd, "q k norm + rope")?;
        nsd.attention_qk(t.qkv.ptr(), m, w, half_at(&t.qkv, DIM), half_at(&t.qkv, 2 * DIM), m, w, Dt::F16, HEADS, HEAD, t.att.ptr(), Dt::F16)?;
        t.lap(nsd, "attention")?;
        self.product(nsd, &b.att.o, Src::Att, m, None, t)?;
        t.lap(nsd, "out product")?;
        let mlp: Next = Some((b.f1.fp().cast_const(), Some(md.part(2))));
        match (&b.inject, text) {
            (Some(i), Some((kv, n))) => {
                self.residual(x, m, &b.n2, EPS_QKV, md.part(1), md.rows, Some((i.n1.fp().cast_const(), None)), t)?;
                t.lap(nsd, "norms and gates")?;
                self.cross(nsd, &i.att, m, kv, n, t)?;
                t.lap(nsd, "the text's attention")?;
                let g = i.gate.fp().cast_const();
                self.residual(x, m, &i.n2, EPS_QKV, (g, g), md.rows, mlp, t)?;
            }
            _ => self.residual(x, m, &b.n2, EPS_QKV, md.part(1), md.rows, mlp, t)?,
        }
        t.lap(nsd, "norms and gates")?;
        let s = self.ffn(nsd, &b.ffn, m, t)?;
        self.residual(x, m, &b.f2, EPS * s * s, md.part(3), md.rows, next, t)?;
        t.lap(nsd, "norms and gates")
    }

    /// The text encoder's bundles (6 of half [n, 7680]: the perceiver's, then the injection blocks') as the blocks read
    /// them
    pub fn text(&self, nsd: &Nsd, bundles: &[DevBuf], n: usize) -> Result<Text> {
        let gpu = &self.gpu;
        if bundles.len() != 1 + INJECT.len() || n == 0 || bundles.iter().any(|b| b.len != n * TEXT * 2) {
            return Err(Error(format!("{} text bundles; {} of [tokens, {TEXT}] are read", bundles.len(), 1 + INJECT.len())));
        }
        let gists = gist_count(n);
        // (the plain passes: a few hundred rows, and the perceiver's own k | v read the half rows q does)
        let t = Tmp::new(gpu, gists.max(n), self.ffn_width(), None)?;
        let x = DevBuf::from_f32(gpu, &self.queries[..gists * DIM])?;
        // SAFETY: both hold gists x DIM floats.
        let add = |scale: f32| check(unsafe { (self.k.axpy)(gpu.raw(), x.fp(), t.of.fp(), (gists * DIM) as i64, 1.0 / scale) }, "residual");
        for p in &self.perceiver {
            let kv = self.kv_of(nsd, &p.cross, bundles[0].ptr(), n)?;
            self.norm(&x, gists, &p.cn, &t)?;
            self.cross(nsd, &p.cross, gists, &kv, n, &t)?;
            add(QKV_SCALE)?;
            self.norm(&x, gists, &p.sn, &t)?;
            let own = self.kv_of(nsd, &p.own, t.h.ptr(), gists)?;
            self.cross(nsd, &p.own, gists, &own, gists, &t)?;
            add(QKV_SCALE)?;
            self.norm(&x, gists, &p.fnorm, &t)?;
            let s = self.ffn(nsd, &p.ffn, gists, &t)?;
            add(s)?;
            nsd.wait()?;
        }
        self.norm(&x, gists, &self.norm_out, &t)?;
        // SAFETY: gists x DIM halves in, as many floats out.
        check(unsafe { (self.k.to_float)(gpu.raw(), t.h.ptr(), x.fp(), (gists * DIM) as i64) }, "gist")?;
        let mut kv = Vec::new();
        for (i, b) in INJECT.iter().zip(&bundles[1..]) {
            let inj = self.layers[*i].inject.as_ref().ok_or_else(|| Error(format!("block {i} reads no text")))?;
            kv.push(self.kv_of(nsd, &inj.att, b.ptr(), n)?);
        }
        nsd.wait()?;
        Ok(Text { gist: x, gists, tokens: n, kv })
    }

    /// What the steps of a picture of `hw` patches share: the rotations, the modulations at `levels`, the buffers
    pub fn pass(&self, text: &Text, hw: (usize, usize), levels: &[f32]) -> Result<Pass> {
        let (n, g) = (hw.0 * hw.1, text.gists);
        let at = |frame: i64| (0..n).map(move |i| [frame, (i / hw.1) as i64, (i % hw.1) as i64]);
        let idx: Vec<[i64; 3]> = (0..g).map(|j| [1 + j as i64, 0, 0]).chain(at(MATTE_FRAME)).chain(at(MATTE_FRAME + 1)).collect();
        Ok(Pass {
            hw,
            cs: DevBuf::from_f32(&self.gpu, &rope_table(&idx))?,
            mods: self.mods(levels)?,
            x: DevBuf::f32(&self.gpu, (g + 2 * n) * DIM)?,
            t: Tmp::new(&self.gpu, g + 2 * n, self.ffn_width(), self.silo)?,
        })
    }

    /// The blocks over x float32 [m, DIM], the `noisy` rows at the modulations of level `step`, the others at timestep 0
    #[allow(clippy::too_many_arguments)]
    fn run(&self, nsd: &Nsd, blocks: &[Block], mods: &[DevBuf], x: &DevBuf, m: usize, cs: &DevBuf, noisy: (usize, usize), step: usize, clean: usize, text: Option<&Text>,
           t: &Tmp, grab: &mut dyn FnMut(usize) -> Result<()>) -> Result<()> {
        let md = |i: usize| Mod { noisy: f_at(&mods[i], step * 4 * DIM), clean: f_at(&mods[i], clean * 4 * DIM), rows: noisy };
        let input = |i: usize| -> Next { Some((blocks[i].n1.fp().cast_const(), Some(md(i).part(0)))) };
        self.norm_rows(x, m, &blocks[0].n1, md(0).part(0), noisy, t)?;
        for (i, b) in blocks.iter().enumerate() {
            let inj = text.and_then(|t| INJECT.iter().position(|l| *l == i).map(|j| (&t.kv[j], t.tokens)));
            self.block(nsd, b, x, m, cs, md(i), inj, if i + 1 < blocks.len() { input(i + 1) } else { None }, t)?;
            grab(i)?;
        }
        Ok(())
    }

    /// The velocity [hh * ww, 128] float32 at level `step` of `p`, for the noisy matte's patches `lat` beside the picture's
    /// patches `pic` (float32 [hh * ww, 128] both)
    #[allow(clippy::too_many_arguments)]
    pub fn velocity(&self, nsd: &Nsd, p: &Pass, text: &Text, lat: &DevBuf, pic: &DevBuf, step: usize, mut grabs: Option<&mut Grabs>) -> Result<DevBuf> {
        let gpu = &self.gpu;
        let n = p.hw.0 * p.hw.1;
        let g = text.gists;
        let (x, t, m) = (&p.x, &p.t, &p.mods);
        // the picture's two parts in their places after the gist's; the refiner runs over them alone
        for (i, src) in [lat, pic].into_iter().enumerate() {
            nsd.linear(src.ptr(), Dt::F32, n, PATCH_IN, self.x_w.ptr(), DIM, self.x_b.ptr(), f_at(x, (g + i * n) * DIM).cast(), Dt::F32)?;
        }
        let images = x.view(g * DIM * 4, 2 * n * DIM * 4)?;
        let cs_images = p.cs.view(g * HEAD * 4, 2 * n * HEAD * 4)?;
        t.lap(nsd, "embedding, final layer")?;
        self.run(nsd, &self.refiner, &m.refiner, &images, 2 * n, &cs_images, (0, n), step, m.clean, None, t, &mut |_| Ok(()))?;
        if let Some(gr) = grabs.as_deref_mut() {
            nsd.wait()?;
            gr.push(("nr_out".into(), images.to_f32()?));
        }
        x.copy_within(0, &text.gist, 0, g * DIM * 4)?;
        self.run(nsd, &self.layers, &m.layers, x, g + 2 * n, &p.cs, (g, g + n), step, m.clean, Some(text), t, &mut |i| {
            if let Some(gr) = grabs.as_deref_mut().filter(|_| [0, 5, 6, 14, 30, 43].contains(&i)) {
                nsd.wait()?;
                gr.push((format!("l{i:02}_out"), x.to_f32()?));
            }
            Ok(())
        })?;
        // SAFETY: the noisy rows, n x DIM floats each way (t.of holds the gist's and twice n rows of halves at the least); the
        // scale DIM floats.
        check(unsafe { (self.k.ln_mod)(gpu.raw(), f_at(x, g * DIM), n as i64, DIM as i64, 1e-6, m.final_scale[step].fp(), t.of.fp()) }, "final norm")?;
        let v = DevBuf::f32(gpu, n * PATCH_IN)?;
        nsd.linear(t.of.ptr(), Dt::F32, n, DIM, self.final_w.ptr(), PATCH_IN, self.final_b.ptr(), v.ptr(), Dt::F32)?;
        t.lap(nsd, "embedding, final layer")?;
        nsd.wait()?;
        Ok(v)
    }

    /// lat += dt * v, both float32 of the same length
    pub fn step(&self, lat: &DevBuf, v: &DevBuf, dt: f32) -> Result<()> {
        // SAFETY: both hold as many floats as lat (checked).
        v.bounds(0, lat.len)?;
        check(unsafe { (self.k.axpy)(self.gpu.raw(), lat.fp(), v.fp(), lat.floats() as i64, dt) }, "step")
    }

    /// Where a step's time goes: the seconds by part of one velocity, the GPU waited for after each
    pub fn profile(&self, nsd: &Nsd, p: &Pass, text: &Text, lat: &DevBuf, pic: &DevBuf) -> Result<Vec<(&'static str, f64)>> {
        nsd.wait()?;
        *p.t.prof.borrow_mut() = Some((Instant::now(), Vec::new()));
        let r = self.velocity(nsd, p, text, lat, pic, 0, None);
        let acc = p.t.prof.borrow_mut().take().map(|p| p.1).unwrap_or_default();
        r.map(|_| acc)
    }
}

/// Latents [32, h, w] (h, w even) as patches [h/2 * w/2, 128]: feature c * 4 + dy * 2 + dx
pub fn patchify(lat: &[f32], h: usize, w: usize) -> Vec<f32> {
    let (hh, ww) = (h / 2, w / 2);
    let mut out = vec![0f32; hh * ww * PATCH_IN];
    for (i, v) in out.iter_mut().enumerate() {
        let (p, f) = (i / PATCH_IN, i % PATCH_IN);
        let (c, dy, dx) = (f / 4, f / 2 % 2, f % 2);
        *v = lat[c * h * w + (p / ww * 2 + dy) * w + p % ww * 2 + dx];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gist_counts_are_the_references() {
        assert_eq!(gist_count(10), 256);
        assert_eq!(gist_count(256), 256);
        assert_eq!(gist_count(257), 320);
        assert_eq!(gist_count(650), 320);
        assert_eq!(gist_count(2048), 512);
        assert_eq!(gist_count(9000), 512);
    }

    #[test]
    fn patches_hold_a_channels_four_pixels_together() {
        let (h, w) = (4, 6);
        let lat: Vec<f32> = (0..32 * h * w).map(|i| i as f32).collect();
        let p = patchify(&lat, h, w);
        // patch (1, 2), channel 3, pixel (1, 0) of it: row 3, column 4
        assert_eq!(p[(3 + 2) * PATCH_IN + 3 * 4 + 2], (3 * h * w + 3 * w + 4) as f32);
    }

    #[test]
    fn positions_turn_their_own_axes_pairs() {
        let cs = rope_table(&[[3, 0, 0], [0, 5, 0]]);
        assert_eq!(cs.len(), 2 * HEAD);
        assert!((cs[0] - 3f32.cos()).abs() < 1e-6 && (cs[1] - 3f32.sin()).abs() < 1e-6);
        assert!((cs[2 * 16] - 1.0).abs() < 1e-6);
        assert!((cs[HEAD + 2 * 16] - 5f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn a_pass_s_plan_holds_its_buffers() {
        // a megapixel: 320 gist tokens and twice 4,096 patches
        let rows = 320 + 2 * 4096;
        let tmp = rows * DIM * (2 + 6 + 2 + 4) + rows * 9728 * 6;
        assert!(work_bytes(rows) > (tmp + rows * DIM * 4) as u64);
    }
}
