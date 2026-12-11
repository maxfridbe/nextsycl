//! The denoiser: Ideogram 4.6's transformer (ComfyUI's `comfy/ldm/ideogram4/model.py`, `Ideogram4Transformer2DModel`;
//! beside the reference as reference/ideogram46/comfy_ideogram4_model.py): 34 blocks of 4,608 features (18 heads x 256)
//! over ONE packed sequence `[text, references, image]` with full attention. The family of Z-Image's DiT (a NextDiT /
//! Lumina2 block: sandwich norms, tanh-gated residuals, a SwiGLU FFN) and this file began as image/zimage/src/dit.rs;
//! what differs is what comes in and how the positions and the modulation are made.
//!
//! ```text
//!   text:        Qwen3-VL-8B's 13 tapped hidden states [L, 53248] -> rmsnorm (53248) -> llm_cond_proj (-> 4608)
//!   references:  an edit's VAE latents, 2 x 2 groups of latent tokens [R, 512] -> ref_latent_proj (-> 4608)
//!   image:       the latents' 2 x 2 patches [N, 128] -> input_proj (-> 4608)
//!   every token: + embed_image_indicator[is image] + reference_latent_indicator[is reference]  (folded into the biases)
//!   t -> sinusoid(4608) -> t_embedding MLP -> adaln_proj (-> 512) -> SiLU -> one adaln_modulation linear a block
//!   block: x += tanh(g1) * rmsnorm(attention(rmsnorm(x) * (1 + s1)))
//!          x += tanh(g2) * rmsnorm(w2(silu(w1 h) * w3 h)),  h = rmsnorm(x) * (1 + s2)       (s1 g1 s2 g2 = the linear's chunks)
//!   head: the image rows: layernorm * (1 + adaln_modulation(SiLU(c))), linear 4608 -> 128;   the model's output is minus it
//! ```
//!
//! Positions: Qwen3-VL's interleaved M-RoPE (head 256: 128 pairs; (t, h, w) = text row i (i, i, i); a reference grid
//! (start, start + r, start + c), its start the end of the text then one past the previous grid's larger side; the
//! image (65536, 65536 + r, 65536 + c)), pairs (j, 128 + j) rotated, theta 5e6, pair j's axis h on 1 mod 3 and w on 2 mod 3
//! below 60, t elsewhere.
//!
//! The file is ComfyUI's layout as GGUF (`ideogram`: the attention's `qkv` fused, Q6_K .. Q2_K block matrices, the
//! projections BF16, norms and biases F32) or ComfyUI's int8 ConvRot file. Activations as the Z-Image engine: the
//! residual stream float32, the products' inputs half; q | k | v are made half at 1/16 and the gated product at 1/256,
//! the products after them float32 into an rms norm whose epsilon takes the scale.

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;
use nextsycl_gguf::{GType, Gguf};

use crate::ffi;

pub const DIM: usize = 4608;
pub const HEADS: usize = 18;
pub const HEAD: usize = 256;
pub const FFN: usize = 12288;
/// a patch's features: 2 x 2 x 32 latent channels
pub const PATCH_IN: usize = 128;
/// a reference token's features: 2 x 2 patches of them
pub const REF_IN: usize = 512;
/// the text features: 13 taps of Qwen3-VL-8B's 4096
pub const CAP: usize = 13 * 4096;
const ADALN: usize = 512;
const EPS: f32 = 1e-5;
const COND_EPS: f32 = 1e-6;
const THETA: f32 = 5_000_000.0;
/// the image grid's coordinates are offset so they never meet the text's
pub const IMAGE_OFFSET: i64 = 65536;
/// the encoder's trailing "<|im_start|>assistant\n" is dropped when references continue the user turn
pub const ASSISTANT_TOKENS: usize = 3;
/// the interleaved M-RoPE: pairs below this carry h on 1 mod 3 and w on 2 mod 3
const MROPE_SPAN: usize = 60;

fn ge(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

/// The DiT's file in ComfyUI's layout: a GGUF (float or quantized matrices), or ComfyUI's int8 ConvRot safetensors
/// (every block matrix int8 with a scale per row, its inputs rotated by a normalized Hadamard matrix in groups of 256;
/// the rest float32)
pub enum Source {
    Gguf(Gguf),
    St(SafeTensors),
}

/// A tensor's stored type: a GGUF type (a safetensors float maps to its GGUF twin), or int8 ConvRot
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dty {
    G(GType),
    I8,
}

/// The ConvRot group (comfy_quant's convrot_groupsize)
const GROUP: usize = 256;

impl Source {
    pub fn open(path: &std::path::Path) -> Result<Source> {
        let mut magic = [0u8; 4];
        std::io::Read::read_exact(&mut std::fs::File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?, &mut magic)
            .map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Ok(if &magic == b"GGUF" { Source::Gguf(Gguf::open(path).map_err(ge)?) } else { Source::St(SafeTensors::open(path).map_err(ge)?) })
    }

    pub fn path(&self) -> std::path::PathBuf {
        match self {
            Source::Gguf(f) => f.paths[0].clone(),
            Source::St(s) => s.path.clone(),
        }
    }

    /// What it is, for a log line and the checks: "lumina2" (a GGUF's architecture) or "int8 ConvRot"
    pub fn what(&self) -> String {
        match self {
            Source::Gguf(f) => f.architecture().to_string(),
            Source::St(_) => "int8 ConvRot".into(),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        match self {
            Source::Gguf(f) => f.tensor(name).is_some(),
            Source::St(s) => s.tensor(name).is_some(),
        }
    }

    /// (stored type, shape outermost first)
    fn info(&self, name: &str) -> Result<(Dty, Vec<u64>)> {
        let none = || Error(format!("{}: no tensor {name}", self.path().display()));
        match self {
            Source::Gguf(f) => f.tensor(name).map(|t| (Dty::G(t.ty), t.shape.clone())).ok_or_else(none),
            Source::St(s) => {
                let t = s.tensor(name).ok_or_else(none)?;
                let d = match t.dtype.as_str() {
                    "F32" => Dty::G(GType::F32),
                    "F16" => Dty::G(GType::F16),
                    "BF16" => Dty::G(GType::BF16),
                    "I8" => Dty::I8,
                    d => return Err(Error(format!("{name}: {d} is not read"))),
                };
                Ok((d, t.shape.clone()))
            }
        }
    }

    fn read(&self, name: &str) -> Result<Vec<u8>> {
        match self {
            Source::Gguf(f) => f.read(f.tensor(name).ok_or_else(|| Error(format!("no tensor {name}")))?).map_err(ge),
            Source::St(s) => s.read(s.need(name).map_err(ge)?).map_err(ge),
        }
    }

    /// Bytes its matrices take on a card as this engine keeps them (float ones made half)
    pub fn card_bytes(&self) -> u64 {
        match self {
            Source::Gguf(f) => f.tensors.iter().map(|t| if t.ty.code() == 0 { t.bytes / 2 } else { t.bytes }).sum(),
            Source::St(s) => s.tensors.iter().map(|t| if t.dtype == "F32" { t.bytes / 2 } else { t.bytes }).sum(),
        }
    }

    /// An int8 matrix's scales (float32, one per row) after checking it is ConvRot in groups of 256
    fn int8_scales(&self, name: &str) -> Result<Vec<f32>> {
        let Source::St(s) = self else { return Err(Error(format!("{name}: int8 outside a safetensors file"))) };
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let meta = s.read(s.need(&format!("{base}.comfy_quant")).map_err(ge)?).map_err(ge)?;
        let meta = String::from_utf8_lossy(&meta).replace(' ', "");
        if !meta.contains("\"format\":\"int8_tensorwise\"") || !meta.contains("\"convrot\":true") || !meta.contains(&format!("\"convrot_groupsize\":{GROUP}")) {
            return Err(Error(format!("{name}: {meta}, not int8 ConvRot in groups of {GROUP}")));
        }
        s.f32(&format!("{name}_scale")).map_err(ge)
    }
}

/// v . H in place for each group of 256 of v, H the matrix `hadamard(256)` makes, as four 4-point passes (H is
/// H4 (x) H4 (x) H4 (x) H4 / 16, digit by digit in base 4)
fn hadamard_rows(v: &mut [f32]) {
    const H4: [[f32; 4]; 4] = [[1.0, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]];
    for g in v.chunks_exact_mut(GROUP) {
        let mut stride = 1;
        while stride < GROUP {
            for base in 0..GROUP {
                if (base / stride) % 4 != 0 {
                    continue;
                }
                let x = [g[base], g[base + stride], g[base + 2 * stride], g[base + 3 * stride]];
                for (j, col) in (0..4).map(|j| (j, base + j * stride)) {
                    g[col] = (0..4).map(|i| x[i] * H4[i][j]).sum();
                }
            }
            stride *= 4;
        }
        g.iter_mut().for_each(|x| *x /= 16.0);
    }
}

/// The normalized regular Hadamard matrix of size g: H4 (x) H4 (x) ... / sqrt(g) (comfy-kitchen's ConvRot; symmetric
/// and its own inverse)
#[cfg(test)]
fn hadamard(g: usize) -> Vec<f32> {
    const H4: [[i32; 4]; 4] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]];
    let norm = 1.0 / (g as f32).sqrt();
    let mut h = vec![0f32; g * g];
    for i in 0..g {
        for j in 0..g {
            let (mut a, mut b, mut s, mut sign) = (i, j, 1, 1);
            while s < g {
                sign *= H4[a % 4][b % 4];
                a /= 4;
                b /= 4;
                s *= 4;
            }
            h[i * g + j] = sign as f32 * norm;
        }
    }
    h
}

/// A matrix on the card: half (made from a float file's), as stored (GGUF-quantized), or int8 ConvRot with a scale per
/// row (the activations quantized per row on the fly: the card's int8 rate)
pub(crate) enum Weights {
    Half(DevBuf),
    Stored { w: DevBuf, qtype: u32 },
    Int8 { w: DevBuf, s: DevBuf },
}

/// A matrix of `rows` outputs over `k` inputs
pub(crate) struct Part {
    pub(crate) w: Weights,
    pub(crate) rows: usize,
    pub(crate) k: usize,
    /// the factor folded into the matrix (its outputs come scaled by it)
    pub(crate) scale: f32,
}

impl Part {
    /// Whether its outputs come scaled (a factor folded into the half matrix at load)
    pub(crate) fn scaled(&self) -> bool {
        self.scale != 1.0
    }

    /// out [m, rows] = x [m, k] (half) . W^T + bias
    pub(crate) fn apply(&self, nsd: &Nsd, x: *const std::ffi::c_void, m: usize, bias: Option<&DevBuf>, out: *mut std::ffi::c_void, out_dt: Dt) -> Result<()> {
        let b = bias.map_or(none(), |b| b.ptr().cast_const());
        match &self.w {
            Weights::Half(h) => nsd.linear(x, Dt::F16, m, self.k, h.ptr(), self.rows, b, out, out_dt),
            Weights::Stored { w, qtype } => nsd.linear_q(x, Dt::F16, m, self.k, w.ptr(), *qtype, self.rows, b, out, out_dt, 0),
            Weights::Int8 { w, s } => nsd.int8_linear(x, Dt::F16, m, self.k, w.ptr(), self.rows, s.ptr(), self.rows, b, out, out_dt, GROUP),
        }
    }

    /// Bytes on the card
    pub(crate) fn bytes(&self) -> u64 {
        match &self.w {
            Weights::Half(h) | Weights::Stored { w: h, .. } => h.len as u64,
            Weights::Int8 { w, s } => (w.len + s.len) as u64,
        }
    }
}

/// Matrices from `f` stacked by rows (q | k | v, w1 | w3: one product each) onto the card; `perm`: rows within each
/// head of the first `perm` rows reordered for the shared RoPE kernel; `scale`: folded into a float matrix when it is
/// made half (a power of two: exact but for values that fall into half's subnormals) or into an int8 one's row scales;
/// a GGUF-quantized one is kept as stored
pub(crate) fn part(f: &Source, nsd: &Nsd, names: &[String], scale: f32, expand: bool) -> Result<Part> {
    let gpu = &nsd.gpu;
    let k = ffi::api()?;
    let mut bytes = Vec::new();
    let mut scales = Vec::new();
    let (mut rows, mut kk, mut ty) = (0usize, 0usize, None);
    for name in names {
        let (d, shape) = f.info(name)?;
        if let Dty::G(g) = d {
            if ![0, 1, 8, 12, 13, 14, 30].contains(&g.code()) {
                return Err(Error(format!("{name}: {} weights are not read yet", g.name())));
            }
        }
        if ty.is_some_and(|x| x != d) || (kk != 0 && kk != shape[1] as usize) {
            return Err(Error(format!("{name}: its type or width differs from the matrix it is stacked with")));
        }
        ty = Some(d);
        kk = shape[1] as usize;
        rows += shape[0] as usize;
        bytes.extend(f.read(name)?);
        if d == Dty::I8 {
            scales.extend(f.int8_scales(name)?);
        }
    }
    let ty = ty.ok_or_else(|| Error("no matrix named".into()))?;
    let stored = DevBuf::new(gpu, bytes.len())?;
    stored.write(0, &bytes)?;
    let n = rows * kk;
    let ty = match ty {
        Dty::G(g) => g,
        Dty::I8 => {
            if !kk.is_multiple_of(GROUP) || scales.len() != rows {
                return Err(Error(format!("{}: int8 rows of {kk} (not a multiple of {GROUP}) or {} scales for {rows} rows", names[0], scales.len())));
            }
            let s: Vec<f32> = scales.iter().map(|v| v * scale).collect();
            return Ok(Part { w: Weights::Int8 { w: stored, s: DevBuf::from_f32(gpu, &s)? }, rows, k: kk, scale });
        }
    };
    let w = match ty {
        GType::F16 if scale == 1.0 => Weights::Half(stored),
        GType::BF16 if scale == 1.0 => {
            let h = DevBuf::new(gpu, n * 2)?;
            nsd.dequant(stored.ptr(), 30, n, h.ptr(), Dt::F16)?;
            nsd.wait()?;
            Weights::Half(h)
        }
        GType::F32 | GType::F16 | GType::BF16 | GType::Q8_0 | GType::Q4K | GType::Q5K | GType::Q6K if expand || !quantized(ty) => {
            // float32 first (scaled there), then half; a quantized matrix expanded here (NS_IDEO_EXPAND) is read as
            // stored once and kept as half: the product then runs on the card's half rate
            let f = match ty {
                GType::F32 => stored,
                GType::F16 => {
                    let f = DevBuf::f32(gpu, n)?;
                    // SAFETY: n halves in, n floats out.
                    ffi::check(unsafe { (k.to_float)(gpu.raw(), stored.ptr(), f.fp(), n as i64) }, "to float")?;
                    f
                }
                GType::BF16 => {
                    let f = DevBuf::f32(gpu, n)?;
                    nsd.dequant(stored.ptr(), 30, n, f.ptr(), Dt::F32)?;
                    f
                }
                q => {
                    let f = DevBuf::f32(gpu, n)?;
                    nsd.dequant(stored.ptr(), q.code(), n, f.ptr(), Dt::F32)?;
                    f
                }
            };
            if scale != 1.0 {
                nsd.scale(f.ptr(), n, scale)?;
            }
            let h = DevBuf::new(gpu, n * 2)?;
            // SAFETY: n floats in, n halves out.
            ffi::check(unsafe { (k.to_half)(gpu.raw(), f.fp(), h.ptr(), n as i64) }, "to half")?;
            nsd.wait()?;
            Weights::Half(h)
        }
        q => Weights::Stored { w: stored, qtype: q.code() },
    };
    let scale = if matches!(w, Weights::Half(_)) { scale } else { 1.0 };
    Ok(Part { w, rows, k: kk, scale })
}

/// Whether a GGUF type is a block-quantized one this engine keeps as stored (or expands to half)
fn quantized(t: GType) -> bool {
    matches!(t, GType::Q8_0 | GType::Q4K | GType::Q5K | GType::Q6K)
}

/// A float vector or matrix (any stored type) as float32 on the host; GGUF-quantized ones expanded on the card, int8
/// ConvRot ones on the host (q s, un-rotated)
pub(crate) fn host_vec(f: &Source, nsd: &Nsd, name: &str) -> Result<Vec<f32>> {
    let (d, shape) = f.info(name)?;
    let b = f.read(name)?;
    let g = match d {
        Dty::G(g) => g,
        Dty::I8 => {
            let s = f.int8_scales(name)?;
            let k = shape.get(1).copied().unwrap_or(1) as usize;
            if !k.is_multiple_of(GROUP) {
                return Err(Error(format!("{name}: int8 rows of {k}, not a multiple of {GROUP}")));
            }
            // w = (q s) . H over each group (the file's rows are w . H, and H is its own inverse)
            let mut out: Vec<f32> = b.chunks_exact(k).zip(&s).flat_map(|(row, sc)| row.iter().map(move |q| *q as i8 as f32 * sc)).collect();
            hadamard_rows(&mut out);
            return Ok(out);
        }
    };
    Ok(match g {
        GType::BF16 => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        GType::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        GType::F16 => b.chunks_exact(2).map(|c| nextsycl_gguf::safetensors::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        q => {
            let n: usize = shape.iter().product::<u64>() as usize;
            let src = DevBuf::new(&nsd.gpu, b.len())?;
            src.write(0, &b)?;
            let out = DevBuf::f32(&nsd.gpu, n)?;
            nsd.dequant(src.ptr(), q.code(), n, out.ptr(), Dt::F32)?;
            nsd.wait()?;
            out.to_f32()?
        }
    })
}

struct Block {
    qkv: Part,
    o: Part,
    w13: Part,
    w2: Part,
    norm_q: DevBuf,
    norm_k: DevBuf,
    n1: DevBuf,
    n2: DevBuf,
    f1: DevBuf,
    f2: DevBuf,
    /// the adaln_modulation linear float32 [4 * 4608, 512] and its bias
    ada: (DevBuf, DevBuf),
}

pub struct Dit {
    gpu: Arc<Gpu>,
    /// input_proj (128 -> 4608) and its bias with the image indicator folded in
    input: Part,
    input_b: DevBuf,
    /// the text norm (53248), llm_cond_proj and its bias with the text's indicators folded in
    cond_norm: DevBuf,
    cond: Part,
    cond_b: DevBuf,
    /// ref_latent_proj (512 -> 4608) and its bias with the reference indicators folded in: 4.6's only
    refp: Option<(Part, DevBuf)>,
    t1: (Vec<f32>, Vec<f32>),
    t2: (Vec<f32>, Vec<f32>),
    adaln: (Vec<f32>, Vec<f32>),
    layers: Vec<Block>,
    /// the head's adaln_modulation (512 -> 4608) on the host, its linear float32 on the card
    final_ada: (Vec<f32>, Vec<f32>),
    final_w: DevBuf,
    final_b: DevBuf,
    /// bytes of weights on the card
    pub bytes: u64,
    /// the rotary table and buffers of the last forwards by shape
    setups: std::sync::Mutex<Vec<Setup>>,
}

/// One block's modulation for a step: scale1, tanh(gate1), scale2, tanh(gate2), float32 [4608] each, in one buffer
pub struct Mod {
    m: DevBuf,
}

/// A step's modulations: the blocks', the head's scale
pub struct StepMods {
    layers: Vec<Mod>,
    final_scale: DevBuf,
}

/// The prompt's rows after llm_cond_proj (float32 [L, 4608], the text's indicators added), once a prompt
pub struct Prefix {
    pub rows: usize,
    pub x: DevBuf,
}

/// An edit's reference latents as rows after ref_latent_proj (float32 [R, 4608]) with each grid's size, once a request
pub struct Refs {
    pub rows: usize,
    pub x: DevBuf,
    pub grids: Vec<(usize, usize)>,
}

/// Intermediates kept for a check
#[derive(Default)]
pub struct Grabs {
    /// set: a GPU wait after each part of every block, the seconds by part in `prof` (where a forward's time goes)
    pub profile: bool,
    pub prof: Vec<(&'static str, f64)>,
    /// the packed rows [text, references, image] before the blocks
    pub emb: Vec<f32>,
    /// (block, the whole stream after it) for these blocks
    pub want: Vec<usize>,
    pub blocks: Vec<(usize, Vec<f32>)>,
    /// (block, the stream before it): block `at` starts from this instead of its predecessor's output (a one-block check)
    pub inject: Option<(usize, Vec<f32>)>,
}

/// y = W x + b on the host (W [n, k] row-major)
fn host_linear(w: &[f32], b: &[f32], x: &[f32]) -> Vec<f32> {
    let k = x.len();
    w.chunks_exact(k).zip(b).map(|(row, bi)| row.iter().zip(x).map(|(a, c)| (*a as f64) * (*c as f64)).sum::<f64>() as f32 + bi).collect()
}

fn silu(v: &mut [f32]) {
    v.iter_mut().for_each(|x| *x /= 1.0 + (-*x).exp());
}

/// The timestep the model is given at level `s` (ComfyUI: `timesteps = 1 - sigma`, float32)
pub fn model_t(s: f32) -> f32 {
    1.0 - s
}

/// Ideogram4EmbedScalar's sinusoid of `t` over 4608 features: scaled = 1e4 t, [sin | cos] of scaled x exp(-i ln(1e4) / (half - 1)),
/// float32 as torch computes it
pub fn sinusoid(t: f32) -> Vec<f32> {
    let half = DIM / 2;
    let scaled = 1e4f32 * t;
    let freq = (10000f64.ln() / (half - 1) as f64) as f32;
    let mut e = vec![0f32; DIM];
    for i in 0..half {
        let f = (i as f32 * -freq).exp();
        let a = scaled * f;
        e[i] = a.sin();
        e[half + i] = a.cos();
    }
    e
}

/// (cos, sin) per token and pair j (the pair (j, 128 + j)) for positions (t, h, w): Qwen3-VL's interleaved M-RoPE,
/// angles in float32 as the reference's `precompute_freqs_cis` makes them (an inverse frequency 1 / theta^(2j / 256)
/// times the position, one rounding)
pub fn rope_table(pos: &[[i64; 3]]) -> Vec<f32> {
    let inv: Vec<f32> = (0..HEAD / 2).map(|j| 1.0 / THETA.powf((2 * j) as f32 / HEAD as f32)).collect();
    let mut cs = vec![0f32; pos.len() * HEAD];
    for (t, p) in pos.iter().enumerate() {
        for (j, iv) in inv.iter().enumerate() {
            let axis = if j < MROPE_SPAN && j % 3 == 1 {
                1
            } else if j < MROPE_SPAN && j % 3 == 2 {
                2
            } else {
                0
            };
            let a = p[axis] as f32 * iv;
            cs[t * HEAD + 2 * j] = (a as f64).cos() as f32;
            cs[t * HEAD + 2 * j + 1] = (a as f64).sin() as f32;
        }
    }
    cs
}

/// The grid positions of `[text, references, image]`: text row i at (i, i, i); a reference grid at (start, start + r,
/// start + c) with start the text's length, then one past the previous grid's larger side; the image's grid offset by 65536
pub fn positions(text: usize, refs: &[(usize, usize)], hw: (usize, usize)) -> Vec<[i64; 3]> {
    let mut out: Vec<[i64; 3]> = (0..text as i64).map(|i| [i, i, i]).collect();
    let mut start = text as i64;
    for (rh, rw) in refs {
        for r in 0..*rh {
            for c in 0..*rw {
                out.push([start, start + r as i64, start + c as i64]);
            }
        }
        start += (*rh).max(*rw) as i64 + 1;
    }
    for r in 0..hw.0 {
        for c in 0..hw.1 {
            out.push([IMAGE_OFFSET, IMAGE_OFFSET + r as i64, IMAGE_OFFSET + c as i64]);
        }
    }
    out
}

/// A reference latent float32 [128, h, w] (the packed channel c * 4 + pi * 2 + pj, as the VAE side makes it) as its tokens
/// float32 [(h/2 * w/2), 512] (an odd side padded by wrapping round, as ComfyUI's pad_to_patch_size does): a token is a
/// 2 x 2 group of the 2 x 2 patches, laid out (row cell, pi, column cell, pj, c)
pub fn ref_tokens(lat: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
    let (hp, wp) = (h + h % 2, w + w % 2);
    let at = |c: usize, y: usize, x: usize| lat[(c * h + y % h) * w + x % w];
    let (gh, gw) = (hp / 2, wp / 2);
    let mut out = vec![0f32; gh * gw * REF_IN];
    for y in 0..gh {
        for x in 0..gw {
            for rc in 0..2 {
                for pi in 0..2 {
                    for cc in 0..2 {
                        for pj in 0..2 {
                            for c in 0..32 {
                                let o = ((((rc * 2 + pi) * 2 + cc) * 2 + pj) * 32) + c;
                                out[(y * gw + x) * REF_IN + o] = at(c * 4 + pi * 2 + pj, 2 * y + rc, 2 * x + cc);
                            }
                        }
                    }
                }
            }
        }
    }
    (out, gh, gw)
}

/// The image latents float32 [128, h, w] (channel c * 4 + pi * 2 + pj) as tokens float32 [h * w, 128] (pi, pj, c)
pub fn patchify(lat: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; lat.len()];
    for c in 0..32 {
        for pi in 0..2 {
            for pj in 0..2 {
                for p in 0..h * w {
                    out[p * PATCH_IN + (pi * 2 + pj) * 32 + c] = lat[((c * 4 + pi * 2 + pj) * h * w) + p];
                }
            }
        }
    }
    out
}

/// The inverse: tokens [h * w, 128] to the latents [128, h, w]
pub fn unpatchify(tok: &[f32], h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; tok.len()];
    for c in 0..32 {
        for pi in 0..2 {
            for pj in 0..2 {
                for p in 0..h * w {
                    out[((c * 4 + pi * 2 + pj) * h * w) + p] = tok[p * PATCH_IN + (pi * 2 + pj) * 32 + c];
                }
            }
        }
    }
    out
}

/// Whether a quantized matrix is to be made half at load (NS_IDEO_EXPAND: `auto` (default) while the card keeps `RESERVE`
/// free for the pass's work and the VAE; `0` never; `1` always)
fn expand_mode(gpu: &Gpu, still_needed: u64) -> bool {
    /// what the work and the VAE need beside the weights (the caller's `reserve` counts a 1 MP picture: this is the room for the bigger ones)
    const RESERVE: u64 = 3 << 30;
    match std::env::var("NS_IDEO_EXPAND").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => gpu.memory().ok().and_then(|(_, f)| f).is_some_and(|f| f > still_needed + RESERVE),
    }
}

impl Dit {
    /// `reserve`: bytes the card must keep free beyond the weights (the text encoder when it shares the card)
    pub fn load(f: &Source, nsd: &Nsd, reserve: u64, log: &mut dyn FnMut(String)) -> Result<Dit> {
        let gpu = nsd.gpu.clone();
        let t0 = std::time::Instant::now();
        if !f.has("embed_image_indicator.weight") || !f.has("layers.0.attention.qkv.weight") {
            return Err(Error(format!("{}: not Ideogram's DiT in ComfyUI's layout (no embed_image_indicator / layers.0.attention.qkv)", f.path().display())));
        }
        let vecd = |name: &str| -> Result<DevBuf> { DevBuf::from_f32(&gpu, &host_vec(f, nsd, name)?) };
        let count = (0..).take_while(|i| f.has(&format!("layers.{i}.attention.qkv.weight"))).count();
        let mut expanded = 0usize;
        let mut layers = Vec::with_capacity(count);
        // what expanding one block adds to the card: its matrices as half (the stored ones go)
        let per_block_extra: u64 = (3 * DIM * DIM + DIM * DIM + 3 * DIM * FFN) as u64 * 2;
        for i in 0..count {
            let p = format!("layers.{i}.");
            let ex = expand_mode(&gpu, reserve + per_block_extra);
            expanded += ex as usize;
            let ada = (host_vec(f, nsd, &format!("{p}adaln_modulation.weight"))?, host_vec(f, nsd, &format!("{p}adaln_modulation.bias"))?);
            layers.push(Block {
                qkv: part(f, nsd, &[format!("{p}attention.qkv.weight")], ffi::QKV_SCALE, ex)?,
                o: part(f, nsd, &[format!("{p}attention.o.weight")], 1.0, ex)?,
                w13: part(f, nsd, &[format!("{p}feed_forward.w1.weight"), format!("{p}feed_forward.w3.weight")], 1.0, ex)?,
                w2: part(f, nsd, &[format!("{p}feed_forward.w2.weight")], 1.0, ex)?,
                norm_q: vecd(&format!("{p}attention.norm_q.weight"))?,
                norm_k: vecd(&format!("{p}attention.norm_k.weight"))?,
                n1: vecd(&format!("{p}attention_norm1.weight"))?,
                n2: vecd(&format!("{p}attention_norm2.weight"))?,
                f1: vecd(&format!("{p}ffn_norm1.weight"))?,
                f2: vecd(&format!("{p}ffn_norm2.weight"))?,
                ada: (DevBuf::from_f32(&gpu, &ada.0)?, DevBuf::from_f32(&gpu, &ada.1)?),
            });
        }
        // the indicators: every token gets embed_image_indicator[is image] and (4.6) reference_latent_indicator[is reference]
        let e = host_vec(f, nsd, "embed_image_indicator.weight")?;
        let (e0, e1) = (&e[..DIM], &e[DIM..2 * DIM]);
        let has_ref = f.has("ref_latent_proj.weight");
        let r = if has_ref { host_vec(f, nsd, "reference_latent_indicator.weight")? } else { vec![0f32; 2 * DIM] };
        let (r0, r1) = (&r[..DIM], &r[DIM..2 * DIM]);
        let plus = |name: &str, a: &[f32], b: &[f32]| -> Result<DevBuf> {
            let bias = host_vec(f, nsd, name)?;
            DevBuf::from_f32(&gpu, &bias.iter().zip(a).zip(b).map(|((x, y), z)| x + y + z).collect::<Vec<f32>>())
        };
        let dit = Dit {
            gpu: gpu.clone(),
            input: part(f, nsd, &["input_proj.weight".to_string()], 1.0, false)?,
            input_b: plus("input_proj.bias", e1, r0)?,
            cond_norm: vecd("llm_cond_norm.weight")?,
            cond: part(f, nsd, &["llm_cond_proj.weight".to_string()], 1.0, false)?,
            cond_b: plus("llm_cond_proj.bias", e0, r0)?,
            refp: if has_ref { Some((part(f, nsd, &["ref_latent_proj.weight".to_string()], 1.0, false)?, plus("ref_latent_proj.bias", e0, r1)?)) } else { None },
            t1: (host_vec(f, nsd, "t_embedding.mlp_in.weight")?, host_vec(f, nsd, "t_embedding.mlp_in.bias")?),
            t2: (host_vec(f, nsd, "t_embedding.mlp_out.weight")?, host_vec(f, nsd, "t_embedding.mlp_out.bias")?),
            adaln: (host_vec(f, nsd, "adaln_proj.weight")?, host_vec(f, nsd, "adaln_proj.bias")?),
            layers,
            final_ada: (host_vec(f, nsd, "final_layer.adaln_modulation.weight")?, host_vec(f, nsd, "final_layer.adaln_modulation.bias")?),
            final_w: vecd("final_layer.linear.weight")?,
            final_b: vecd("final_layer.linear.bias")?,
            bytes: 0,
            setups: Default::default(),
        };
        if dit.cond.k != CAP || dit.input.k != PATCH_IN {
            return Err(Error(format!("{}: text features {} (Ideogram's: {CAP}), patch features {} (128)", f.path().display(), dit.cond.k, dit.input.k)));
        }
        let mut dit = dit;
        dit.bytes = dit.layers.iter().map(|b| b.qkv.bytes() + b.o.bytes() + b.w13.bytes() + b.w2.bytes()).sum::<u64>() + dit.cond.bytes();
        log(format!("ideogram dit: {count} blocks ({expanded} as half), {:.1} GiB on {} in {:.1} s{}", dit.bytes as f64 / (1u64 << 30) as f64, gpu.name,
                    t0.elapsed().as_secs_f64(), if dit.refp.is_some() { ", references" } else { ", no references (4.0)" }));
        Ok(dit)
    }

    /// Whether the model reads reference images (4.6)
    /// The blocks' count
    pub fn blocks(&self) -> usize {
        self.layers.len()
    }

    pub fn edits(&self) -> bool {
        self.refp.is_some()
    }

    /// The timestep's conditioning at level `s`: SiLU(adaln_proj(t_embedding(sinusoid(1 - s)))), float32 [512]
    pub fn adaln_input(&self, s: f32) -> Vec<f32> {
        let mut h = host_linear(&self.t1.0, &self.t1.1, &sinusoid(model_t(s)));
        silu(&mut h);
        let tc = host_linear(&self.t2.0, &self.t2.1, &h);
        let mut a = host_linear(&self.adaln.0, &self.adaln.1, &tc);
        silu(&mut a);
        a
    }

    /// Each step's modulations for the levels `sigmas` (the steps run: all but the last level), one product a block
    pub fn mods(&self, nsd: &Nsd, sigmas: &[f32]) -> Result<Vec<StepMods>> {
        let gpu = &self.gpu;
        let steps = sigmas.len().saturating_sub(1);
        let out_b = DevBuf::f32(gpu, 4 * DIM)?;
        let mut out = Vec::with_capacity(steps);
        for s in &sigmas[..steps] {
            let a = self.adaln_input(*s);
            let e = DevBuf::from_f32(gpu, &a)?;
            let one = |b: &Block| -> Result<Mod> {
                nsd.linear(e.ptr(), Dt::F32, 1, ADALN, b.ada.0.ptr(), 4 * DIM, b.ada.1.fp().cast(), out_b.ptr(), Dt::F32)?;
                let mut r = out_b.to_f32()?;
                for (i, v) in r.iter_mut().enumerate() {
                    if (DIM..2 * DIM).contains(&i) || i >= 3 * DIM {
                        *v = v.tanh();
                    }
                }
                Ok(Mod { m: DevBuf::from_f32(gpu, &r)? })
            };
            let mut sa = a.clone();
            silu(&mut sa);
            let fs = host_linear(&self.final_ada.0, &self.final_ada.1, &sa);
            out.push(StepMods { layers: self.layers.iter().map(one).collect::<Result<_>>()?, final_scale: DevBuf::from_f32(gpu, &fs)? });
        }
        Ok(out)
    }

    /// One block over x float32 [m, 4608] in place; `md`: the step's modulation
    #[allow(clippy::too_many_arguments)]
    fn block(&self, nsd: &Nsd, b: &Block, x: &DevBuf, m: usize, cs: &DevBuf, md: &Mod, t: &Tmp) -> Result<()> {
        let gpu = &self.gpu;
        let k = ffi::api()?;
        let qw = 3 * DIM;
        let half_at = |buf: &DevBuf, n: usize| -> *mut std::ffi::c_void { buf.ptr().cast::<u16>().wrapping_add(n).cast() };
        let at = |i: usize| -> *const f32 { md.m.fp().wrapping_add(i * DIM).cast_const() };
        let (s1, g1, s2, g2) = (at(0), at(1), at(2), at(3));
        // SAFETY: x holds m x 4608 floats, t.h as many halves; the weights and scales 4608 floats.
        ffi::check(unsafe { (k.rms_mod)(gpu.raw(), x.fp(), m as i64, DIM as i64, b.n1.fp(), EPS, s1, t.h.ptr()) }, "norm")?;
        t.lap(nsd, "norms and gates")?;
        // q | k | v half at QKV_SCALE (folded into a half matrix at load, else the float32 product scaled into half): q and
        // k are rms-normed after (their scale goes), v's comes back through the attention and the output linear, and the
        // norm after that (attention_norm2) is blind to it too - only the epsilons take the scale
        if b.qkv.scaled() {
            b.qkv.apply(nsd, t.h.ptr(), m, None, t.qkv.ptr(), Dt::F16)?;
            t.lap(nsd, "q k v product")?;
        } else {
            b.qkv.apply(nsd, t.h.ptr(), m, None, t.of.ptr(), Dt::F32)?;
            t.lap(nsd, "q k v product")?;
            // SAFETY: of holds m x qw floats, qkv as many halves.
            ffi::check(unsafe { (k.to_half_rows)(gpu.raw(), t.of.fp(), m as i64, qw as i64, ffi::QKV_SCALE, t.qkv.ptr(), qw as i64) }, "q k v")?;
            t.lap(nsd, "q k v to half")?;
        }
        // (the norm of q s with eps s^2 is the norm of q with eps: the scale is exact)
        let eps_qkv = EPS * ffi::QKV_SCALE * ffi::QKV_SCALE;
        nsd.rms_rope(t.qkv.ptr(), Dt::F16, m, HEADS, HEAD, qw, b.norm_q.ptr(), eps_qkv, cs.ptr(), HEAD)?;
        nsd.rms_rope(half_at(&t.qkv, DIM), Dt::F16, m, HEADS, HEAD, qw, b.norm_k.ptr(), eps_qkv, cs.ptr(), HEAD)?;
        t.lap(nsd, "q k norm + rope")?;
        nsd.attention_qk(t.qkv.ptr(), m, qw, half_at(&t.qkv, DIM), half_at(&t.qkv, 2 * DIM), m, qw, Dt::F16, HEADS, HEAD, t.att.ptr(), Dt::F16)?;
        t.lap(nsd, "attention")?;
        b.o.apply(nsd, t.att.ptr(), m, None, t.of.ptr(), Dt::F32)?;
        t.lap(nsd, "out product")?;
        // SAFETY: as above.
        ffi::check(unsafe { (k.rms_mod)(gpu.raw(), t.of.fp(), m as i64, DIM as i64, b.n2.fp(), eps_qkv, std::ptr::null(), t.h.ptr()) }, "norm")?;
        ffi::check(unsafe { (k.gate_add)(gpu.raw(), x.fp(), m as i64, DIM as i64, t.h.ptr(), g1) }, "gate")?;
        ffi::check(unsafe { (k.rms_mod)(gpu.raw(), x.fp(), m as i64, DIM as i64, b.f1.fp(), EPS, s2, t.h.ptr()) }, "norm")?;
        t.lap(nsd, "norms and gates")?;
        b.w13.apply(nsd, t.h.ptr(), m, None, t.gp.ptr(), Dt::F16)?;
        t.lap(nsd, "w1 | w3 product")?;
        // SAFETY: gp holds m x 2 FFN halves, act m x FFN.
        ffi::check(unsafe { (k.swiglu_scaled)(gpu.raw(), t.gp.ptr(), m as i64, FFN as i64, ffi::ACT_SCALE, t.act.ptr()) }, "swiglu")?;
        t.lap(nsd, "swiglu")?;
        b.w2.apply(nsd, t.act.ptr(), m, None, t.of.ptr(), Dt::F32)?;
        t.lap(nsd, "w2 product")?;
        let eps_act = EPS * ffi::ACT_SCALE * ffi::ACT_SCALE;
        // SAFETY: as above.
        ffi::check(unsafe { (k.rms_mod)(gpu.raw(), t.of.fp(), m as i64, DIM as i64, b.f2.fp(), eps_act, std::ptr::null(), t.h.ptr()) }, "norm")?;
        ffi::check(unsafe { (k.gate_add)(gpu.raw(), x.fp(), m as i64, DIM as i64, t.h.ptr(), g2) }, "gate")?;
        t.lap(nsd, "norms and gates")
    }

    /// The prompt's taps (float32 [L, 53248]: the 13 hidden states of Qwen3-VL side by side, layer-major within a token's
    /// row as the pipeline stacks them: feature = h * 13 + tap) as rows [L, 4608]: rmsnorm, llm_cond_proj, the text's
    /// indicators
    pub fn prefix(&self, nsd: &Nsd, ctx: &[f32]) -> Result<Prefix> {
        let gpu = &self.gpu;
        let l = ctx.len() / CAP;
        if l == 0 || l * CAP != ctx.len() {
            return Err(Error("an empty or ragged prompt".into()));
        }
        let cf = DevBuf::from_f32(gpu, ctx)?;
        let ch = DevBuf::new(gpu, ctx.len() * 2)?;
        nsd.rms_norm_mod(cf.ptr(), Dt::F32, l, CAP, self.cond_norm.ptr(), COND_EPS, none(), none(), none(), ch.ptr(), Dt::F16)?;
        let x = DevBuf::f32(gpu, l * DIM)?;
        self.cond.apply(nsd, ch.ptr(), l, Some(&self.cond_b), x.ptr(), Dt::F32)?;
        nsd.wait()?;
        Ok(Prefix { rows: l, x })
    }

    /// An edit's reference latents (float32 [128, h, w] each, the packed channel c * 4 + pi * 2 + pj, in the DiT's
    /// normalization) as rows
    pub fn refs(&self, nsd: &Nsd, lats: &[(Vec<f32>, usize, usize)]) -> Result<Refs> {
        let gpu = &self.gpu;
        let (p, b) = self.refp.as_ref().ok_or_else(|| Error("this DiT (Ideogram 4.0) reads no reference images".into()))?;
        let mut toks = Vec::new();
        let mut grids = Vec::new();
        for (l, h, w) in lats {
            let (t, gh, gw) = ref_tokens(l, *h, *w);
            toks.extend(t);
            grids.push((gh, gw));
        }
        let rows = toks.len() / REF_IN;
        let tf = DevBuf::from_f32(gpu, &toks)?;
        let th = DevBuf::new(gpu, toks.len() * 2)?;
        let k = ffi::api()?;
        // SAFETY: n floats in, n halves out.
        ffi::check(unsafe { (k.to_half)(gpu.raw(), tf.fp(), th.ptr(), toks.len() as i64) }, "to half")?;
        let x = DevBuf::f32(gpu, rows * DIM)?;
        p.apply(nsd, th.ptr(), rows, Some(b), x.ptr(), Dt::F32)?;
        nsd.wait()?;
        Ok(Refs { rows, x, grids })
    }

    /// The model's output `out` for the image's patches `lat` (float32 [hh * ww, 128] in the patch order (pi, pj, c)) at a
    /// step with modulations `md`: float32 [hh * ww, 128] (ComfyUI returns minus it as the velocity)
    #[allow(clippy::too_many_arguments)]
    pub fn velocity(&self, nsd: &Nsd, pre: &Prefix, refs: Option<&Refs>, lat: &DevBuf, hw: (usize, usize), md: &StepMods, mut grabs: Option<&mut Grabs>) -> Result<DevBuf> {
        let gpu = &self.gpu;
        let k = ffi::api()?;
        let n = hw.0 * hw.1;
        // the encoder is causal: with references the user turn continues, so its last tokens (the assistant's header) go
        let text = if refs.is_some() { pre.rows.saturating_sub(ASSISTANT_TOKENS).max(1) } else { pre.rows };
        let rr = refs.map_or(0, |r| r.rows);
        let s = text + rr + n;
        let x = DevBuf::f32(gpu, s * DIM)?;
        x.copy_within(0, &pre.x, 0, text * DIM * 4)?;
        if let Some(r) = refs {
            x.copy_within(text * DIM * 4, &r.x, 0, rr * DIM * 4)?;
        }
        let lh = DevBuf::new(gpu, n * PATCH_IN * 2)?;
        // SAFETY: n x 128 floats in, as many halves out.
        ffi::check(unsafe { (k.to_half)(gpu.raw(), lat.fp(), lh.ptr(), (n * PATCH_IN) as i64) }, "to half")?;
        let img: *mut std::ffi::c_void = x.ptr().cast::<f32>().wrapping_add((text + rr) * DIM).cast();
        self.input.apply(nsd, lh.ptr(), n, Some(&self.input_b), img, Dt::F32)?;
        let grids: Vec<(usize, usize)> = refs.map(|r| r.grids.clone()).unwrap_or_default();
        let key = (hw, text, grids.clone());
        let cached = {
            let mut v = self.setups.lock().unwrap();
            v.iter().position(|e| e.key == key).map(|i| v.remove(i))
        };
        let Setup { cs, t, .. } = match cached {
            Some(e) => e,
            None => Setup { key, cs: DevBuf::from_f32(gpu, &rope_table(&positions(text, &grids, hw)))?, t: Tmp::new(gpu, s)? },
        };
        if let Some(g) = grabs.as_deref_mut() {
            nsd.wait()?;
            g.emb = x.to_f32()?;
            if g.profile {
                *t.prof.borrow_mut() = Some((std::time::Instant::now(), Vec::new()));
            }
        }
        for (i, (b, m)) in self.layers.iter().zip(&md.layers).enumerate() {
            if let Some((_, data)) = grabs.as_deref().and_then(|g| g.inject.as_ref()).filter(|(at, _)| *at == i) {
                nsd.wait()?;
                let up = DevBuf::from_f32(gpu, data)?;
                x.copy_within(0, &up, 0, s * DIM * 4)?;
            }
            self.block(nsd, b, &x, s, &cs, m, &t)?;
            if let Some(g) = grabs.as_deref_mut() {
                if g.want.contains(&i) {
                    nsd.wait()?;
                    g.blocks.push((i, x.to_f32()?));
                }
            }
        }
        // the head on the image's rows: layernorm * (1 + scale), linear 4608 -> 128
        let rows_img: *const f32 = x.fp().wrapping_add((text + rr) * DIM).cast_const();
        // SAFETY: n x 4608 values each way; the scale 4608 floats.
        ffi::check(unsafe { (k.ln_mod)(gpu.raw(), rows_img, n as i64, DIM as i64, 1e-6, md.final_scale.fp(), t.h.ptr()) }, "final norm")?;
        let hf = DevBuf::f32(gpu, n * DIM)?;
        ffi::check(unsafe { (k.to_float)(gpu.raw(), t.h.ptr(), hf.fp(), (n * DIM) as i64) }, "to float")?;
        let v = DevBuf::f32(gpu, n * PATCH_IN)?;
        nsd.linear(hf.ptr(), Dt::F32, n, DIM, self.final_w.ptr(), PATCH_IN, self.final_b.fp().cast(), v.ptr(), Dt::F32)?;
        nsd.wait()?;
        if let (Some(g), Some((_, acc))) = (grabs, t.prof.borrow_mut().take()) {
            g.prof = acc;
        }
        // kept for the next forward of this shape, while the buffers are small
        if s <= MAX_CACHED_ROWS {
            let mut v = self.setups.lock().unwrap();
            v.push(Setup { key: (hw, text, grids), cs, t });
            if v.len() > 1 {
                v.remove(0);
            }
        }
        Ok(v)
    }

    /// Each block product alone at `rows` tokens, warm, timed over a few runs: (what, seconds a product, its FLOPs)
    pub fn gemm_probe(&self, nsd: &Nsd, rows: usize) -> Result<Vec<(&'static str, f64, f64)>> {
        let b = &self.layers[0];
        let x = DevBuf::new(&self.gpu, rows * FFN * 2)?;
        x.fill(0)?;
        let out = DevBuf::f32(&self.gpu, rows * 2 * FFN)?;
        let mut res = Vec::new();
        for (what, p, dt) in [("q | k | v", &b.qkv, Dt::F32), ("out", &b.o, Dt::F32), ("w1 | w3", &b.w13, Dt::F16), ("w2", &b.w2, Dt::F32)] {
            p.apply(nsd, x.ptr(), rows, None, out.ptr(), dt)?;
            nsd.wait()?;
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                p.apply(nsd, x.ptr(), rows, None, out.ptr(), dt)?;
            }
            nsd.wait()?;
            res.push((what, t0.elapsed().as_secs_f64() / 5.0, 2.0 * (rows * p.rows * p.k) as f64));
        }
        Ok(res)
    }
}

/// Rows (tokens) up to which a forward's buffers are kept for the next one (~1.3 GB at 5,600 rows)
const MAX_CACHED_ROWS: usize = 6144;

/// A forward's rotary table and buffers, for the shape `key` (picture grid, text rows, reference grids)
struct Setup {
    key: ((usize, usize), usize, Vec<(usize, usize)>),
    cs: DevBuf,
    t: Tmp,
}

/// A profile in progress: the clock since the last lap, the seconds by part
type Prof = (std::time::Instant, Vec<(&'static str, f64)>);

/// A pass's buffers, for up to `rows` tokens
struct Tmp {
    /// when profiling: the clock and the seconds by part
    prof: std::cell::RefCell<Option<Prof>>,
    h: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    of: DevBuf,
    gp: DevBuf,
    act: DevBuf,
}

impl Tmp {
    /// When profiling: the GPU waited for, the seconds since the last lap added to `name`'s
    fn lap(&self, nsd: &Nsd, name: &'static str) -> Result<()> {
        if let Some((t0, acc)) = self.prof.borrow_mut().as_mut() {
            nsd.wait()?;
            let s = t0.elapsed().as_secs_f64();
            *t0 = std::time::Instant::now();
            match acc.iter_mut().find(|(n, _)| *n == name) {
                Some(e) => e.1 += s,
                None => acc.push((name, s)),
            }
        }
        Ok(())
    }

    fn new(gpu: &Arc<Gpu>, rows: usize) -> Result<Tmp> {
        Ok(Tmp {
            prof: std::cell::RefCell::new(None),
            h: DevBuf::new(gpu, rows * DIM * 2)?,
            qkv: DevBuf::new(gpu, rows * 3 * DIM * 2)?,
            att: DevBuf::new(gpu, rows * DIM * 2)?,
            of: DevBuf::f32(gpu, rows * 3 * DIM)?,
            gp: DevBuf::new(gpu, rows * 2 * FFN * 2)?,
            act: DevBuf::new(gpu, rows * FFN * 2)?,
        })
    }
}

/// Bytes of a pass's buffers for `rows` tokens (the memory plan), with the stream and the head's float32 rows
pub fn work_bytes(rows: usize) -> u64 {
    (rows * (DIM * 2 + 3 * DIM * 2 + DIM * 2 + 3 * DIM * 4 + 2 * FFN * 2 + FFN * 2 + 2 * DIM * 4)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn the_fast_hadamard_is_the_matrix() {
        // v . H by the four 4-point passes against the dense matrix, on two groups; H . H = I (it undoes itself)
        let g = GROUP;
        let h = hadamard(g);
        let v: Vec<f32> = (0..2 * g).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
        let mut fast = v.clone();
        hadamard_rows(&mut fast);
        for (k, chunk) in v.chunks(g).enumerate() {
            for j in 0..g {
                let dense: f32 = (0..g).map(|i| chunk[i] * h[i * g + j]).sum();
                assert!((fast[k * g + j] - dense).abs() < 1e-4, "group {k}, column {j}");
            }
        }
        hadamard_rows(&mut fast);
        assert!(fast.iter().zip(&v).all(|(a, b)| (a - b).abs() < 1e-4));
    }

    #[test]
    fn patches_go_and_come_back() {
        let (h, w) = (3, 5);
        let lat: Vec<f32> = (0..PATCH_IN * h * w).map(|i| i as f32).collect();
        let t = patchify(&lat, h, w);
        // token 4, patch cell (pi 1, pj 0), channel 7 = comfy channel 7 * 4 + 2 at pixel 4
        assert_eq!(t[4 * PATCH_IN + 2 * 32 + 7], lat[(7 * 4 + 2) * h * w + 4]);
        assert_eq!(unpatchify(&t, h, w), lat);
    }

    #[test]
    fn a_reference_token_is_a_2x2_group_of_patches() {
        let (h, w) = (4, 6);
        let lat: Vec<f32> = (0..PATCH_IN * h * w).map(|i| i as f32).collect();
        let (t, gh, gw) = ref_tokens(&lat, h, w);
        assert_eq!((gh, gw, t.len()), (2, 3, 2 * 3 * REF_IN));
        // token (1, 2): row cell 1, pi 0, column cell 0, pj 1, channel 5 -> latent channel 5 * 4 + 0 * 2 + 1 at row 2 * 1 + 1, column 2 * 2 + 0
        let o = (((1 * 2 + 0) * 2 + 0) * 2 + 1) * 32 + 5;
        assert_eq!(t[(1 * gw + 2) * REF_IN + o], lat[(5 * 4 + 1) * h * w + 3 * w + 4]);
        // an odd side wraps round
        let (_, gh, gw) = ref_tokens(&lat[..PATCH_IN * 3 * 5].to_vec(), 3, 5);
        assert_eq!((gh, gw), (2, 3));
    }

    #[test]
    fn positions_follow_the_grids() {
        let p = positions(3, &[(2, 3)], (2, 2));
        assert_eq!(p.len(), 3 + 6 + 4);
        assert_eq!(p[2], [2, 2, 2]);
        // the reference starts right after the text, the image at the offset
        assert_eq!(p[3], [3, 3, 3]);
        assert_eq!(p[8], [3, 4, 5]);
        assert_eq!(p[9], [IMAGE_OFFSET, IMAGE_OFFSET, IMAGE_OFFSET]);
        // a second reference begins one past the first's larger side (3): 3 + 3 + 1
        let q = positions(3, &[(2, 3), (1, 1)], (1, 1));
        assert_eq!(q[9], [7, 7, 7]);
    }

    #[test]
    fn the_rope_axes_interleave() {
        // pair 1 reads h, pair 2 reads w, pair 3 t, until 60; from 60 t only
        let cs = rope_table(&[[5, 7, 11]]);
        let inv = |j: usize| 1.0 / THETA.powf((2 * j) as f32 / HEAD as f32);
        let want = |p: i64, j: usize| ((p as f32 * inv(j)) as f64).cos() as f32;
        assert!((cs[0] - want(5, 0)).abs() < 1e-6);
        assert!((cs[2] - want(7, 1)).abs() < 1e-6);
        assert!((cs[4] - want(11, 2)).abs() < 1e-6);
        assert!((cs[6] - want(5, 3)).abs() < 1e-6);
        assert!((cs[2 * 61] - want(5, 61)).abs() < 1e-6);
    }

    #[test]
    fn the_sinusoid_is_sin_then_cos() {
        let e = sinusoid(0.0);
        assert!(e[..DIM / 2].iter().all(|v| *v == 0.0) && e[DIM / 2..].iter().all(|v| *v == 1.0));
        let e = sinusoid(0.5);
        assert!((e[0] - 5000f32.sin()).abs() < 1e-3);
        assert_eq!(model_t(0.25), 0.75);
    }
}
