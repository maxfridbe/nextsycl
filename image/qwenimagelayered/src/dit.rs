//! The denoiser: diffusers' QwenImageTransformer2DModel as Qwen-Image-Layered configures it (60 dual-stream blocks of 3,072
//! features, 24 heads x 128, `use_additional_t_cond`, `use_layer3d_rope`), its weights from the GGUF as stored (Q8_0 for the
//! MLPs and the text modulation, bf16 for the rest) and read by the shared kernels from that form.
//!
//! The image stream (the layers' latents, then the input picture's) and the text stream have their own weights and meet in one
//! attention over [text | image]:
//!
//! ```text
//!   h = layernorm(x) * (1 + scale1) + shift1          q k v = h [Wq|Wk|Wv] + b; q, k: per-head rmsnorm, then RoPE
//!   x += gate1 * (attention([text | image]) Wo + b)    (each stream through its own q k v and Wo)
//!   h = layernorm(x) * (1 + scale2) + shift2
//!   x += gate2 * (gelu_tanh(h W1 + b) W2 + b)
//! ```
//!
//! shift / scale / gate: each stream's modulation of the timestep (+ the additional embedding for "is RGB"), the same for every
//! row and for both guidance passes of a step, so a step computes them once (`Mods`). The residual streams are float32, the
//! matrices' inputs and outputs bf16. RoPE pairs features (2i, 2i + 1); the shared kernel rotates (i, 64 + i), so q's and k's
//! rows (their biases and norms) are permuted at load - attention scores do not change.

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::{GType, Gguf};

pub const DIM: usize = 3072;
pub const HEADS: usize = 24;
pub const HEAD: usize = 128;
pub const FFN: usize = 12288;
pub const LATENT: usize = 64;
pub const TEXT_DIM: usize = 3584;
const EPS: f32 = 1e-6;
/// RoPE: the frame, height and width axes' features
const AXES: [usize; 3] = [16, 56, 56];
const THETA: f64 = 10000.0;

fn ge(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

/// q / k row order: pair (2i, 2i + 1) -> (i, 64 + i)
fn rope_perm(j: usize) -> usize {
    if j < HEAD / 2 {
        2 * j
    } else {
        2 * (j - HEAD / 2) + 1
    }
}

/// float32 as bf16 words (round to nearest even)
pub fn to_bf16(v: &[f32]) -> Vec<u8> {
    let mut o = Vec::with_capacity(v.len() * 2);
    for x in v {
        let b = x.to_bits();
        let r = if x.is_nan() { 0x7fc0 } else { ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16 };
        o.extend_from_slice(&r.to_le_bytes());
    }
    o
}

pub fn from_bf16(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|x| *x /= 1.0 + (-*x).exp());
}

/// Q8_0 / Q4_K / Q5_K / Q6_K blocks as float32 (the types the file mixes; matrices kept quantized never come here)
fn dequant_any(ty: GType, b: &[u8]) -> Vec<f32> {
    use nextsycl_gguf::quant;
    let mut out = Vec::new();
    match ty {
        GType::Q8_0 => {
            for blk in b.chunks_exact(34) {
                let s = nextsycl_gguf::safetensors::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                out.extend(blk[2..].iter().map(|&q| q as i8 as f32 * s));
            }
        }
        GType::Q4K | GType::Q5K | GType::Q6K => {
            let size = match ty {
                GType::Q4K => 144,
                GType::Q5K => 176,
                _ => 210,
            };
            let mut y = [0f32; 256];
            for blk in b.chunks_exact(size) {
                match ty {
                    GType::Q4K => quant::deq4k(blk, &mut y),
                    GType::Q5K => quant::deq5k(blk, &mut y),
                    _ => quant::dequant_block(quant::From::Q6K, blk, &mut y),
                }
                out.extend_from_slice(&y);
            }
        }
        _ => {}
    }
    out
}

/// QIL_DUMP_BLOCK=N: keep block N's two streams (text, image) of every call in DUMP (the parity check reads them)
pub static DUMP: std::sync::Mutex<Vec<(String, Vec<f32>)>> = std::sync::Mutex::new(Vec::new());
fn dump_block() -> Option<usize> {
    std::env::var("QIL_DUMP_BLOCK").ok()?.parse().ok()
}

/// QIL_DUMP_BLOCK=N: keep a bf16 buffer's elements (first call only per name)
fn dbg(nsd: &Nsd, bi: usize, name: &str, b: &DevBuf, off: usize, n: usize) -> Result<()> {
    if dump_block() != Some(bi) {
        return Ok(());
    }
    let mut d = DUMP.lock().unwrap();
    if d.iter().any(|(k, _)| k == name) {
        return Ok(());
    }
    nsd.wait()?;
    let mut v = vec![0u8; n * 2];
    b.read(off * 2, &mut v)?;
    d.push((name.to_string(), from_bf16(&v)));
    Ok(())
}


/// QIL_PROF=1: time every op group of the blocks (a wait around each): the table `prof_report` prints
/// The attention runs in half (the shared kernel converts q, k, v to it): v values beyond 65504 would overflow it, and this model's
/// reach 1e5 in the later blocks. v's weights (and bias) are made 1/64 as large and the output projection's 64 times as large - both
/// exact in bf16 - so the attention sees small v and the sum is unchanged
const V_SCALE: f32 = 64.0;

/// q | k | v are kept in float32, not bf16: the attention converts them to half itself (3 more bits than bf16, and only once, after the
/// norm and the rotation) - this model's logits reach 4e4, where a bf16 rounding of q or k alone moves the output by tens of
/// percent (docs/ports/qwen-image-layered.md). Half would overflow before the norm: the raw q and k reach 1e5
const QKV_DT: Dt = Dt::F32;
const QKV_BYTES: usize = 4;

pub static PROF: std::sync::Mutex<Vec<(&'static str, f64)>> = std::sync::Mutex::new(Vec::new());
fn prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QIL_PROF").is_ok())
}
macro_rules! prof {
    ($nsd:expr, $name:expr, $e:expr) => {{
        if prof_on() {
            $nsd.wait()?;
            let t = std::time::Instant::now();
            let r = $e;
            $nsd.wait()?;
            let dt = t.elapsed().as_secs_f64();
            let mut p = PROF.lock().unwrap();
            match p.iter_mut().find(|x| x.0 == $name) {
                Some(x) => x.1 += dt,
                None => p.push(($name, dt)),
            }
            r
        } else {
            $e
        }
    }};
}
pub fn prof_report() -> String {
    let p = PROF.lock().unwrap();
    let tot: f64 = p.iter().map(|x| x.1).sum();
    p.iter().map(|(n, t)| format!("  {n:10} {t:8.2} s {:5.1} %", 100.0 * t / tot)).collect::<Vec<_>>().join("\n")
}

/// QIL_NAN_FROM=N: from block N on, report the first op whose output has a non-finite value or a huge one
fn chk(nsd: &Nsd, bi: usize, what: &str, b: &DevBuf, off: usize, n: usize, bf16: bool) -> Result<()> {
    let from: usize = match std::env::var("QIL_NAN_FROM").ok().and_then(|v| v.parse().ok()) {
        Some(f) => f,
        None => return Ok(()),
    };
    if bi < from {
        return Ok(());
    }
    nsd.wait()?;
    let v: Vec<f32> = if bf16 {
        let mut raw = vec![0u8; n * 2];
        b.read(off * 2, &mut raw)?;
        from_bf16(&raw)
    } else {
        let mut raw = vec![0u8; n * 4];
        b.read(off * 4, &mut raw)?;
        raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let bad = v.iter().filter(|x| !x.is_finite()).count();
    let mx = v.iter().filter(|x| x.is_finite()).fold(0f32, |a, x| a.max(x.abs()));
    eprintln!("block {bi} {what}: {bad} non-finite of {n}, max |x| {mx:.3e}");
    Ok(())
}

fn read_bytes(b: &DevBuf, n: usize) -> Result<Vec<u8>> {
    let mut v = vec![0u8; n];
    b.read(0, &mut v)?;
    Ok(v)
}

pub fn upload(gpu: &Arc<Gpu>, raw: &[u8]) -> Result<DevBuf> {
    let b = DevBuf::new(gpu, raw.len())?;
    b.write(0, raw)?;
    Ok(b)
}

/// A matrix [n, k] as stored: bf16, or Q8_0 blocks
struct Mat {
    w: DevBuf,
    /// the GGUF type code of a quantized matrix (8: Q8_0); None: bf16
    q: Option<u32>,
    n: usize,
    k: usize,
}

impl Mat {
    /// out [m, n] = x [m, k] (bf16) . W^T + bias
    fn apply(&self, nsd: &Nsd, x: *const std::ffi::c_void, m: usize, bias: *const std::ffi::c_void, out: *mut std::ffi::c_void, out_dt: Dt) -> Result<()> {
        match self.q {
            None => nsd.linear(x, Dt::BF16, m, self.k, self.w.ptr(), self.n, bias, out, out_dt),
            Some(c) => nsd.linear_q(x, Dt::BF16, m, self.k, self.w.ptr(), c, self.n, bias, out, out_dt, 0),
        }
    }
}

/// One stream's matrices in a block
struct Stream {
    /// q | k | v rows (q, k permuted), bias float32 [3 x 3072]
    qkv: Mat,
    qkv_b: DevBuf,
    out: Mat,
    out_b: DevBuf,
    mlp1: Mat,
    mlp1_b: DevBuf,
    mlp2: Mat,
    mlp2_b: DevBuf,
    norm_q: DevBuf,
    norm_k: DevBuf,
    /// the modulation's linear [18432, 3072] and its bias
    modm: Mat,
    mod_b: DevBuf,
}

struct Block {
    img: Stream,
    txt: Stream,
}

pub struct Dit {
    gpu: Arc<Gpu>,
    blocks: Vec<Block>,
    img_in: Mat,
    img_in_b: DevBuf,
    txt_in: Mat,
    txt_in_b: DevBuf,
    txt_norm: DevBuf,
    norm_out: Mat,
    norm_out_b: DevBuf,
    proj_out: Mat,
    proj_out_b: DevBuf,
    /// the timestep embedder, on the host (float32): linear_1 [3072, 256], linear_2 [3072, 3072], their biases, and the
    /// "is RGB" embedding's row 0 (0: the image is RGB)
    t1: Vec<f32>,
    t1_b: Vec<f32>,
    t2: Vec<f32>,
    t2_b: Vec<f32>,
    add_t: Vec<f32>,
    /// the GGUF's bytes on the card
    pub weight_bytes: u64,
}

/// A step's modulation, for every block and both streams
pub struct Mods {
    /// float32 [blocks, 2 (img, txt), 6 (shift1, 1 + scale1, gate1, shift2, 1 + scale2, gate2), 3072]
    all: DevBuf,
    /// the final norm: 1 + scale, shift (float32 [3072] each)
    fin: DevBuf,
}

/// The positions the RoPE reads: (cos, sin) per token and pair, float32
pub struct Rope {
    pub img: DevBuf,
    pub n: usize,
}

/// Image-stream positions of a request: `frames` layers+1 noise frames (frame positions 0..), then the picture's frame (position -1),
/// each h x w tokens (patches); and the first text position
pub fn positions(layers: usize, h: usize, w: usize) -> (Vec<[i64; 3]>, i64) {
    let mut p = Vec::with_capacity((layers + 2) * h * w);
    let hp = |i: usize| -> i64 { if i < h - h / 2 { i as i64 - (h - h / 2) as i64 } else { (i - (h - h / 2)) as i64 } };
    let wp = |i: usize| -> i64 { if i < w - w / 2 { i as i64 - (w - w / 2) as i64 } else { (i - (w - w / 2)) as i64 } };
    for f in 0..layers + 2 {
        let fp = if f == layers + 1 { -1 } else { f as i64 };
        for y in 0..h {
            for x in 0..w {
                p.push([fp, hp(y), wp(x)]);
            }
        }
    }
    // the first text position: past every image position (scale_rope: half the larger side), and past the frame count
    let start = (h / 2).max(w / 2).max(layers + 1) as i64;
    (p, start)
}

/// (cos, sin) per token and pair: float32 [tokens, 64, 2]
pub fn cos_sin(idx: &[[i64; 3]]) -> Vec<f32> {
    let mut cs = vec![0f32; idx.len() * HEAD];
    for (t, p) in idx.iter().enumerate() {
        let mut pair = 0;
        for (axis, dim) in AXES.iter().enumerate() {
            for i in 0..dim / 2 {
                let inv = 1.0 / THETA.powf(2.0 * i as f64 / *dim as f64);
                let a = p[axis] as f64 * inv;
                cs[t * HEAD + 2 * pair] = a.cos() as f32;
                cs[t * HEAD + 2 * pair + 1] = a.sin() as f32;
                pair += 1;
            }
        }
    }
    cs
}

impl Dit {
    /// The model from its GGUF on `nsd`'s card
    pub fn load(f: &Gguf, nsd: &Nsd, log: &mut dyn FnMut(String)) -> Result<Dit> {
        let gpu = nsd.gpu.clone();
        let t0 = std::time::Instant::now();
        let tensor = |name: &str| f.tensor(name).ok_or_else(|| Error(format!("{}: no tensor {name}", f.paths[0].display())));
        let host_vec = |name: &str| -> Result<Vec<f32>> {
            let t = tensor(name)?;
            let b = f.read(t).map_err(ge)?;
            Ok(match t.ty {
                GType::BF16 => from_bf16(&b),
                GType::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                other => return Err(Error(format!("{name}: a {} vector", other.name()))),
            })
        };
        let bytes = std::cell::Cell::new(0u64);
        // a matrix from stored matrices stacked by rows; `perm`: per part, whether its rows are RoPE-permuted
        let mat_s = |names: &[&str], perm: &[bool], scales: &[f32]| -> Result<Mat> {
            // the parts as stored; a fused matrix whose parts differ in type (the file quantizes some q / k / v and not others) is
            // made bf16 whole: its Q8_0 parts expanded here
            let mut parts: Vec<(Vec<u8>, GType, usize)> = Vec::new();
            let mut k = 0usize;
            for name in names {
                let t = tensor(name)?;
                k = t.shape[1] as usize;
                parts.push((f.read(t).map_err(ge)?, t.ty, t.shape[0] as usize));
            }
            let quant_code = |t: GType| matches!(t, GType::Q8_0 | GType::Q4K | GType::Q5K | GType::Q6K).then(|| t.code());
            let keep = quant_code(parts[0].1).filter(|_| parts.iter().all(|p| p.1 == parts[0].1) && scales.iter().all(|s| *s == 1.0));
            let all_q8 = keep.is_some();
            let mut raw = Vec::new();
            let mut n = 0usize;
            for (((b, ty, rows), (name, p)), sc) in parts.into_iter().zip(names.iter().zip(perm)).zip(scales) {
                let b = match ty {
                    GType::BF16 => b,
                    _ if all_q8 => b,
                    GType::Q8_0 | GType::Q4K | GType::Q5K | GType::Q6K => to_bf16(&dequant_any(ty, &b)),
                    other => return Err(Error(format!("{name}: {} weights are not read yet", other.name()))),
                };
                // a power-of-two scale is exact in bf16 (the attention's v is kept small enough for half: see `V_SCALE`)
                let b = if *sc == 1.0 { b } else { to_bf16(&from_bf16(&b).iter().map(|x| x * sc).collect::<Vec<_>>()) };
                n += rows;
                if *p {
                    let rb = b.len() / rows;
                    for r in 0..rows {
                        let src = (r / HEAD) * HEAD + rope_perm(r % HEAD);
                        raw.extend_from_slice(&b[src * rb..(src + 1) * rb]);
                    }
                } else {
                    raw.extend_from_slice(&b);
                }
            }
            bytes.set(bytes.get() + raw.len() as u64);
            Ok(Mat { w: upload(&gpu, &raw)?, q: keep, n, k })
        };
        let mat = |names: &[&str], perm: &[bool]| -> Result<Mat> { mat_s(names, perm, &vec![1.0; names.len()]) };
        let vec_s = |names: &[&str], perm: &[bool], scales: &[f32]| -> Result<DevBuf> {
            let mut v = Vec::new();
            for ((name, p), sc) in names.iter().zip(perm).zip(scales) {
                let x: Vec<f32> = host_vec(name)?.into_iter().map(|x| x * sc).collect();
                if *p {
                    v.extend((0..x.len()).map(|j| x[(j / HEAD) * HEAD + rope_perm(j % HEAD)]));
                } else {
                    v.extend(x);
                }
            }
            DevBuf::from_f32(&gpu, &v)
        };
        let vec_f32 = |names: &[&str], perm: &[bool]| -> Result<DevBuf> { vec_s(names, perm, &vec![1.0; names.len()]) };
        let n_blocks = (0..).take_while(|i| f.tensor(&format!("transformer_blocks.{i}.attn.to_q.weight")).is_some()).count();
        let mut blocks = Vec::with_capacity(n_blocks);
        for i in 0..n_blocks {
            let p = format!("transformer_blocks.{i}.");
            let stream = |s: &str, (aq, ak, av, ao): (&str, &str, &str, &str), (nq, nk): (&str, &str)| -> Result<Stream> {
                let n = |x: &str| format!("{p}{x}");
                let (q, k, v, o) = (n(&format!("attn.{aq}")), n(&format!("attn.{ak}")), n(&format!("attn.{av}")), n(&format!("attn.{ao}")));
                let (qw, kw, vw, ow) = (format!("{q}.weight"), format!("{k}.weight"), format!("{v}.weight"), format!("{o}.weight"));
                let (qb, kb, vb, ob) = (format!("{q}.bias"), format!("{k}.bias"), format!("{v}.bias"), format!("{o}.bias"));
                let m = |x: &str| n(&format!("{s}_{x}"));
                Ok(Stream {
                    qkv: mat_s(&[&qw, &kw, &vw], &[true, true, false], &[1.0, 1.0, 1.0 / V_SCALE])?,
                    qkv_b: vec_s(&[&qb, &kb, &vb], &[true, true, false], &[1.0, 1.0, 1.0 / V_SCALE])?,
                    out: mat_s(&[&ow], &[false], &[V_SCALE])?,
                    out_b: vec_f32(&[&ob], &[false])?,
                    mlp1: mat(&[&m("mlp.net.0.proj.weight")], &[false])?,
                    mlp1_b: vec_f32(&[&m("mlp.net.0.proj.bias")], &[false])?,
                    mlp2: mat(&[&m("mlp.net.2.weight")], &[false])?,
                    mlp2_b: vec_f32(&[&m("mlp.net.2.bias")], &[false])?,
                    norm_q: vec_f32(&[&n(&format!("attn.{nq}.weight"))], &[true])?,
                    norm_k: vec_f32(&[&n(&format!("attn.{nk}.weight"))], &[true])?,
                    modm: mat(&[&m("mod.1.weight")], &[false])?,
                    mod_b: vec_f32(&[&m("mod.1.bias")], &[false])?,
                })
            };
            blocks.push(Block {
                img: stream("img", ("to_q", "to_k", "to_v", "to_out.0"), ("norm_q", "norm_k"))?,
                txt: stream("txt", ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"), ("norm_added_q", "norm_added_k"))?,
            });
            if i % 10 == 9 {
                log(format!("qwen-image-layered: {} of {n_blocks} blocks loaded", i + 1));
            }
        }
        let add = host_vec("time_text_embed.addition_t_embedding.weight")?;
        let dit = Dit {
            gpu: gpu.clone(),
            blocks,
            img_in: mat(&["img_in.weight"], &[false])?,
            img_in_b: vec_f32(&["img_in.bias"], &[false])?,
            txt_in: mat(&["txt_in.weight"], &[false])?,
            txt_in_b: vec_f32(&["txt_in.bias"], &[false])?,
            txt_norm: vec_f32(&["txt_norm.weight"], &[false])?,
            norm_out: mat(&["norm_out.linear.weight"], &[false])?,
            norm_out_b: vec_f32(&["norm_out.linear.bias"], &[false])?,
            proj_out: mat(&["proj_out.weight"], &[false])?,
            proj_out_b: vec_f32(&["proj_out.bias"], &[false])?,
            t1: host_vec("time_text_embed.timestep_embedder.linear_1.weight")?,
            t1_b: host_vec("time_text_embed.timestep_embedder.linear_1.bias")?,
            t2: host_vec("time_text_embed.timestep_embedder.linear_2.weight")?,
            t2_b: host_vec("time_text_embed.timestep_embedder.linear_2.bias")?,
            add_t: add[..DIM].to_vec(),
            weight_bytes: 0,
        };
        let weight_bytes = bytes.get();
        nsd.wait()?;
        log(format!("qwen-image-layered: {n_blocks} blocks ({:.1} GiB as stored) on {} in {:.1} s", weight_bytes as f64 / (1u64 << 30) as f64, gpu.name, t0.elapsed().as_secs_f64()));
        Ok(Dit { weight_bytes, ..dit })
    }

    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// silu(temb) for a timestep `t` (0..1000, the scheduler's): the sinusoid (cos then sin of t 10000^(-i/128)), the embedder's two
    /// linears with a silu between, plus the "is RGB" embedding
    pub fn temb(&self, t: f32) -> Vec<f32> {
        let mut e = vec![0f32; 256];
        for i in 0..128 {
            let a = t as f64 * (-(10000f64).ln() * i as f64 / 128.0).exp();
            e[i] = a.cos() as f32;
            e[128 + i] = a.sin() as f32;
        }
        let lin = |x: &[f32], w: &[f32], b: &[f32], k: usize| -> Vec<f32> {
            (0..DIM).map(|r| b[r] + w[r * k..(r + 1) * k].iter().zip(x).map(|(a, b)| a * b).sum::<f32>()).collect()
        };
        let mut h = lin(&e, &self.t1, &self.t1_b, 256);
        silu(&mut h);
        let mut te = lin(&h, &self.t2, &self.t2_b, DIM);
        for (x, a) in te.iter_mut().zip(&self.add_t) {
            *x += a;
        }
        silu(&mut te);
        te
    }

    /// A step's modulation: every block's two streams' linears of silu(temb), and the final norm's
    pub fn modulation(&self, nsd: &Nsd, t: f32) -> Result<Mods> {
        let gpu = &self.gpu;
        let st = DevBuf::new(gpu, DIM * 2)?;
        st.write(0, &to_bf16(&self.temb(t)))?;
        let nb = self.blocks.len();
        let raw = DevBuf::f32(gpu, nb * 2 * 6 * DIM)?;
        let at = |b: usize, s: usize| -> *mut std::ffi::c_void { raw.fp().wrapping_add((b * 2 + s) * 6 * DIM).cast() };
        for (b, blk) in self.blocks.iter().enumerate() {
            blk.img.modm.apply(nsd, st.ptr(), 1, blk.img.mod_b.fp().cast_const().cast(), at(b, 0), Dt::F32)?;
            blk.txt.modm.apply(nsd, st.ptr(), 1, blk.txt.mod_b.fp().cast_const().cast(), at(b, 1), Dt::F32)?;
        }
        let fin = DevBuf::f32(gpu, 2 * DIM)?;
        self.norm_out.apply(nsd, st.ptr(), 1, self.norm_out_b.fp().cast_const().cast(), fin.ptr(), Dt::F32)?;
        nsd.wait()?;
        let mut v = raw.to_f32()?;
        for chunk in v.chunks_mut(6 * DIM) {
            for c in 0..DIM {
                chunk[DIM + c] += 1.0;
                chunk[4 * DIM + c] += 1.0;
            }
        }
        let mut f = fin.to_f32()?;
        // AdaLayerNormContinuous: scale first, then shift; the norm multiplies by (1 + scale)
        let (scale, shift) = (f[..DIM].iter().map(|x| x + 1.0).collect::<Vec<_>>(), f[DIM..].to_vec());
        f[..DIM].copy_from_slice(&scale);
        f[DIM..].copy_from_slice(&shift);
        Ok(Mods { all: DevBuf::from_f32(gpu, &v)?, fin: DevBuf::from_f32(gpu, &f)? })
    }

    pub fn rope_img(&self, idx: &[[i64; 3]]) -> Result<Rope> {
        Ok(Rope { img: DevBuf::from_f32(&self.gpu, &cos_sin(idx))?, n: idx.len() })
    }

    /// The prediction for the first `n_out` image tokens: `lat` bf16 [n, 64] (every image token: the noise frames' packed
    /// latents, then the picture's), `txt` float32 [lt, 3584] (the prompt's hidden states), `rope_txt` its positions.
    /// Returns float32 [n_out, 64].
    #[allow(clippy::too_many_arguments)]
    pub fn velocity(&self, nsd: &Nsd, mods: &Mods, lat: &DevBuf, n: usize, n_out: usize, txt: &DevBuf, lt: usize, rope: &Rope, rope_txt: &DevBuf) -> Result<Vec<f32>> {
        let gpu = &self.gpu;
        let tot = lt + n;
        let mx = n.max(lt);
        // the streams: float32
        let xi = DevBuf::f32(gpu, n * DIM)?;
        let xt = DevBuf::f32(gpu, lt * DIM)?;
        let h = DevBuf::new(gpu, mx * DIM * 2)?;
        let qkv = DevBuf::new(gpu, tot * 3 * DIM * QKV_BYTES)?;
        let elq = |off: usize| -> *mut std::ffi::c_void { qkv.ptr().cast::<u8>().wrapping_add(off * QKV_BYTES).cast() };
        let att = DevBuf::new(gpu, tot * DIM * 2)?;
        let tmp = DevBuf::new(gpu, mx * DIM * 2)?;
        let hid = DevBuf::new(gpu, mx * FFN * 2)?;
        let zeros = DevBuf::new(gpu, mx * 4)?;
        zeros.write(0, &vec![0u8; mx * 4])?;
        // inputs: img_in on the latents; txt_in on the rmsnormed prompt
        self.img_in.apply(nsd, lat.ptr(), n, self.img_in_b.fp().cast_const().cast(), xi.ptr(), Dt::F32)?;
        nsd.rms_norm_mod(txt.ptr(), Dt::F32, lt, TEXT_DIM, self.txt_norm.fp().cast_const().cast(), EPS, none(), none(), none(), h.ptr(), Dt::BF16)?;
        self.txt_in.apply(nsd, h.ptr(), lt, self.txt_in_b.fp().cast_const().cast(), xt.ptr(), Dt::F32)?;
        let el = |buf: &DevBuf, off: usize| -> *mut std::ffi::c_void { buf.ptr().cast::<u16>().wrapping_add(off).cast() };
        for (bi, b) in self.blocks.iter().enumerate() {
            let m = |s: usize, part: usize| -> *const std::ffi::c_void { mods.all.fp().wrapping_add(((bi * 2 + s) * 6 + part) * DIM).cast_const().cast() };
            // the two streams' q | k | v rows, side by side in one [text | image] sequence
            for (s, st, x, rows, row0) in [(1usize, &b.txt, &xt, lt, 0usize), (0, &b.img, &xi, n, lt)] {
                prof!(nsd, "ln1", nsd.layer_norm(x.ptr(), Dt::F32, rows, DIM, m(s, 1), m(s, 0), EPS, h.ptr(), Dt::BF16))?;
                let tag = if s == 0 { "img" } else { "txt" };
                chk(nsd, bi, &format!("{tag} x in"), x, 0, rows * DIM, false)?;
                chk(nsd, bi, &format!("{tag} ln1"), &h, 0, rows * DIM, true)?;
                dbg(nsd, bi, &format!("mod_{tag}"), &h, 0, rows * DIM)?;
                prof!(nsd, "qkv", st.qkv.apply(nsd, h.ptr(), rows, st.qkv_b.fp().cast_const().cast(), elq(row0 * 3 * DIM), QKV_DT))?;
                for (part, w) in [(0usize, &st.norm_q), (1, &st.norm_k)] {
                    let cs = if s == 0 { rope.img.ptr() } else { rope_txt.ptr() };
                    prof!(nsd, "rope", nsd.rms_rope(elq(row0 * 3 * DIM + part * DIM), QKV_DT, rows, HEADS, HEAD, 3 * DIM, w.fp().cast_const().cast(), EPS, cs.cast_const(), HEAD))?;
                }
            }
            prof!(nsd, "attention", nsd.attention(elq(0).cast_const(), elq(DIM).cast_const(), elq(2 * DIM).cast_const(), QKV_DT, tot, HEADS, HEAD, 3 * DIM, att.ptr(), Dt::BF16))?;
            dbg(nsd, bi, "att", &att, 0, tot * DIM)?;
            chk(nsd, bi, "attention", &att, 0, tot * DIM, true)?;
            for (s, st, x, rows, row0) in [(1usize, &b.txt, &xt, lt, 0usize), (0, &b.img, &xi, n, lt)] {
                prof!(nsd, "out", st.out.apply(nsd, el(&att, row0 * DIM).cast_const(), rows, st.out_b.fp().cast_const().cast(), tmp.ptr(), Dt::BF16))?;
                if dump_block() == Some(bi) {
                    nsd.wait()?;
                    let mut d = DUMP.lock().unwrap();
                    let nm = format!("{}_attn_out", if s == 0 { "img" } else { "txt" });
                    if !d.iter().any(|(n, _)| *n == nm) {
                        d.push((nm, from_bf16(&read_bytes(&tmp, rows * DIM * 2)?)));
                    }
                }
                chk(nsd, bi, "out proj", &tmp, 0, rows * DIM, true)?;
                prof!(nsd, "gate_add", nsd.gate_add(x.ptr(), Dt::F32, rows, DIM, tmp.ptr(), Dt::BF16, zeros.ptr().cast_const().cast(), m(s, 2).cast()))?;
                prof!(nsd, "ln2", nsd.layer_norm(x.ptr(), Dt::F32, rows, DIM, m(s, 4), m(s, 3), EPS, h.ptr(), Dt::BF16))?;
                prof!(nsd, "mlp1", st.mlp1.apply(nsd, h.ptr(), rows, st.mlp1_b.fp().cast_const().cast(), hid.ptr(), Dt::BF16))?;
                chk(nsd, bi, "mlp1", &hid, 0, rows * FFN, true)?;
                prof!(nsd, "gelu", nsd.gelu(hid.ptr(), Dt::BF16, rows * FFN, true))?;
                chk(nsd, bi, "gelu", &hid, 0, rows * FFN, true)?;
                prof!(nsd, "mlp2", st.mlp2.apply(nsd, hid.ptr(), rows, st.mlp2_b.fp().cast_const().cast(), tmp.ptr(), Dt::BF16))?;
                if dump_block() == Some(bi) {
                    nsd.wait()?;
                    let mut d = DUMP.lock().unwrap();
                    let nm = format!("{}_mlp_out", if s == 0 { "img" } else { "txt" });
                    if !d.iter().any(|(n, _)| *n == nm) {
                        d.push((nm, from_bf16(&read_bytes(&tmp, rows * DIM * 2)?)));
                    }
                }
                chk(nsd, bi, "mlp2", &tmp, 0, rows * DIM, true)?;
                prof!(nsd, "gate_add", nsd.gate_add(x.ptr(), Dt::F32, rows, DIM, tmp.ptr(), Dt::BF16, zeros.ptr().cast_const().cast(), m(s, 5)))?;
            }
            if std::env::var("QIL_NAN").is_ok() {
                nsd.wait()?;
                for (nm, b) in [("txt", &xt), ("img", &xi)] {
                    let v = b.to_f32()?;
                    let bad = v.iter().filter(|x| !x.is_finite()).count();
                    let mx = v.iter().filter(|x| x.is_finite()).fold(0f32, |a, x| a.max(x.abs()));
                    if bad > 0 || bi % 10 == 0 {
                        eprintln!("block {bi} {nm}: {bad} non-finite, max |x| {mx:.3e}");
                    }
                }
            }
            if dump_block() == Some(bi) {
                nsd.wait()?;
                let mut d = DUMP.lock().unwrap();
                if !d.iter().any(|(n, _)| n == "txt") {
                    d.push(("txt".into(), xt.to_f32()?));
                    d.push(("img".into(), xi.to_f32()?));
                }
            }
        }
        // the final norm and projection on the rows that are the answer
        nsd.layer_norm(xi.ptr(), Dt::F32, n_out, DIM, mods.fin.fp().cast_const().cast(), mods.fin.fp().wrapping_add(DIM).cast_const().cast(), EPS, h.ptr(), Dt::BF16)?;
        let out = DevBuf::f32(gpu, n_out * LATENT)?;
        self.proj_out.apply(nsd, h.ptr(), n_out, self.proj_out_b.fp().cast_const().cast(), out.ptr(), Dt::F32)?;
        nsd.wait()?;
        out.to_f32()
    }

}
