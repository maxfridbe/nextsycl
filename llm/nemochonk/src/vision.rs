//! The vision tower: NemoChonk's (Mistral 5 Nano Preview's) Pixtral-style encoder from an `mmproj` GGUF
//! (`clip.projector_type pixtral`, e.g. Unsloth's mmproj-BF16.gguf - bit for bit the original
//! consolidated-00003 tensors), pictures to the language model's input rows. Host side here (the picture's size, its
//! pixels and its place in a prompt as mistral_common lays them out, the pictures a server has handed in) and the
//! tower's pass on the first card (`Vision::rows`), on the shared half / batch GEMMs and RMS norm and the silo's steps
//! (`kernels/llm/nemochonk/silo/ncv.h`). As mistral_common's ImageEncoder and mistral_inference's VisionTransformer,
//! PatchMerger and VisionLanguageAdapter run it (reference/nemochonk/vis-ref.py):
//!
//! ```text
//!   picture -> RGB (transparency on white); its longer side at most 1540 (both sides / ratio, rounded), then a grid of
//!     28-pixel units covering it: w = (w' - 1) / 28 + 1 units across, h likewise; resized (OpenCV's bicubic, float) to
//!     28 w x 28 h, (x / 255 - mean) / std (CLIP's)
//!   -> 14 x 14 patches in reading order, the patch product (no bias), RMS norm (ln_pre)                [n][2048]
//!   -> 30 blocks of 2048 (16 heads of 128, eps 1e-5, no biases):
//!      x += wo(attention(rope2d(wq(rms x), wk(rms x)), wv(rms x)))      over the whole picture
//!      x += w2(silu(w1(rms x)) * w3(rms x))                              6144
//!      rope2d: a head's value pairs (2 i, 2 i + 1), i < 32 turned by the patch's row at 10000^(-4 i / 128), i >= 32
//!      by its column at 10000^(-(4 (i - 32) + 2) / 128)
//!   -> RMS norm (pre_mm_projector_norm), the patch merger: each 2 x 2 unit's four patches as one row of 8192 (the
//!      channel outer, the place in the unit inner), merging_layer to 2048                     [n / 4][2048]
//!   -> w_out(gelu_tanh(w_in .)) (2048 -> 3072 -> 3072, no biases)                               [n / 4][3072]
//! ```
//!
//! A picture is its units' rows in reading order, each row followed by `[IMG_BREAK]`, the last one `[IMG_END]` instead
//! (mistral_common: `([IMG] x w + [IMG_BREAK]) x h`, the last token `[IMG_END]`); the chat template's `[IMG]` is the
//! marker the server replaces with the span. The units' ids are this engine's own (`IMG_BIT` set, past the
//! vocabulary): the picture's key and the unit's place in its grid. The same picture gives the same ids, so a prompt
//! cache keyed by ids stays right; the rows are made when a pass first reads the span and kept with the picture.
//!
//! The matrices are read once into pinned host memory (NS_NC_VISION_PIN, default on: 3.2 GiB), or from the file for
//! each picture; a picture's pass copies a block's matrices at a time into the prompt arena of the first card (the
//! arena prompt passes take anyway): the tower keeps no VRAM between pictures.

use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use nextsycl_core::{Arena, DevBuf, Gpu, HostBuf};
use nextsycl_diffusion::Picture;
use nextsycl_gguf::{GType, Gguf, Value};
use nextsycl_llm::{Error, Result};

/// An image span's ids: this bit set, the picture's key (19 bits) above the unit's place in its grid (12 bits: up to 55
/// x 55 = 3,025)
pub const IMG_BIT: u32 = 0x8000_0000;
const POS_BITS: u32 = 12;
const KEY_MASK: u32 = (1 << 19) - 1;
/// pictures kept (their patches, then their rows once made)
const KEEP: usize = 8;
/// the chat template's picture (the server's marker), and the row and span ends (params.json: image_token_id 10,
/// image_break_token_id 12, image_end_token_id 13)
pub const MARKER: &str = "[IMG]";
const BREAK: &str = "[IMG_BREAK]";
const END: &str = "[IMG_END]";
/// the most a weight is read from the file at a time (the pinned stage; the largest matrix, the merger's, is 32 MiB)
const STAGE: usize = 34 << 20;
/// requests in flight when a weight is read (a thread each)
const READERS: usize = 8;
/// a block of rows the attention's scores and the MLP take at least
const MIN_BLOCK: usize = 64;

pub fn is_image(id: u32) -> bool {
    id & IMG_BIT != 0
}
pub fn key_of(id: u32) -> u32 {
    (id >> POS_BITS) & KEY_MASK
}
pub fn pos_of(id: u32) -> usize {
    (id & ((1 << POS_BITS) - 1)) as usize
}

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// The tower's settings (the mmproj file's metadata)
#[derive(Clone, Debug)]
pub struct Cfg {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub ff: usize,
    pub patch: usize,
    pub merge: usize,
    /// the rows it makes (the language model's width)
    pub out: usize,
    pub eps: f32,
    pub theta: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// a picture's longer side at most (image_size: 1540), before the grid of units
    pub max_side: usize,
}

impl Cfg {
    fn head(&self) -> usize {
        self.dim / self.heads
    }
    /// a unit's side in pixels (28)
    pub fn unit(&self) -> usize {
        self.patch * self.merge
    }
}

/// A picture's sizes: the pixels it is resized to, its patch grid, its unit grid (2 x 2 patches a unit)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub w: usize,
    pub h: usize,
    pub gh: usize,
    pub gw: usize,
    pub lh: usize,
    pub lw: usize,
}

impl Plan {
    /// the units (the rows the tower makes)
    pub fn units(&self) -> usize {
        self.lh * self.lw
    }
    /// the span's prompt positions: each row of units and its break (the last one the end)
    pub fn span(&self) -> usize {
        self.lh * (self.lw + 1)
    }
    /// patches
    pub fn n(&self) -> usize {
        self.gh * self.gw
    }
}

/// mistral_common's ImageEncoder._image_to_num_tokens and the size it resizes to: the longer side brought to at most
/// `max_side` (both sides divided by the ratio, Python's round, at least 1), then units of `unit` pixels covering it
pub fn plan(width: u32, height: u32, c: &Cfg, max_side: usize) -> Plan {
    let (mut w, mut h) = (width as f64, height as f64);
    let ratio = (h / max_side as f64).max(w / max_side as f64);
    if ratio > 1.0 {
        w = (w / ratio).round_ties_even().max(1.0);
        h = (h / ratio).round_ties_even().max(1.0);
    }
    let u = c.unit();
    let lw = (w as usize - 1) / u + 1;
    let lh = (h as usize - 1) / u + 1;
    Plan { w: lw * u, h: lh * u, gh: lh * c.merge, gw: lw * c.merge, lh, lw }
}

/// OpenCV's cv2.resize(INTER_CUBIC) of float pixels [h][w][3] to [oh][ow][3], as mistral_common calls it on the float32
/// RGB array: A = -0.75, half-pixel centres, the taps past an edge clamped to it (OpenCV's replicated border), the rows
/// first, then the columns (its separable passes)
pub fn resize_cubic(src: &[f32], w: usize, h: usize, ow: usize, oh: usize) -> Vec<f32> {
    if (w, h) == (ow, oh) {
        return src.to_vec();
    }
    let coeffs = |x: f32| -> [f32; 4] {
        const A: f32 = -0.75;
        let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
        let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
        let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
        [c0, c1, c2, 1.0 - c0 - c1 - c2]
    };
    // per output place: its first tap and the four weights (fx = (d + 0.5) scale - 0.5 as OpenCV computes it: the
    // scale in double, the place in float)
    let taps = |on: usize, n: usize| -> Vec<(i64, [f32; 4])> {
        let scale = n as f64 / on as f64;
        (0..on).map(|d| {
            let f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let s = f.floor();
            (s as i64 - 1, coeffs(f - s))
        }).collect()
    };
    let (tx, ty) = (taps(ow, w), taps(oh, h));
    let cl = |i: i64, n: usize| i.clamp(0, n as i64 - 1) as usize;
    // the horizontal pass: [h][ow][3]
    let mut mid = vec![0f32; h * ow * 3];
    for y in 0..h {
        for (ox, (x0, wx)) in tx.iter().enumerate() {
            for ch in 0..3 {
                let mut acc = 0f32;
                for (j, wj) in wx.iter().enumerate() {
                    acc += wj * src[(y * w + cl(x0 + j as i64, w)) * 3 + ch];
                }
                mid[(y * ow + ox) * 3 + ch] = acc;
            }
        }
    }
    let mut out = vec![0f32; oh * ow * 3];
    for (oy, (y0, wy)) in ty.iter().enumerate() {
        for x in 0..ow * 3 {
            let mut acc = 0f32;
            for (j, wj) in wy.iter().enumerate() {
                acc += wj * mid[cl(y0 + j as i64, h) * ow * 3 + x];
            }
            out[oy * ow * 3 + x] = acc;
        }
    }
    out
}

/// A picture's tower input: [n][3 * p * p] (a patch's channels, then its rows, then its columns; patches in reading
/// order), from its RGB bytes (transparency on white, as mistral_common's _convert_to_rgb) resized to the plan's size
pub fn patches(width: usize, height: usize, channels: usize, data: &[u8], pl: &Plan, c: &Cfg) -> Vec<f32> {
    let rgb: Vec<f32> = match channels {
        4 => data.chunks_exact(4).flat_map(|p| {
            let a = p[3] as u32;
            // PIL's paste with the alpha as mask over white: (src a + 255 (255 - a)) / 255, rounded
            [0, 1, 2].map(|i| ((p[i] as u32 * a + 255 * (255 - a) + 127) / 255) as f32)
        }).collect(),
        _ => data.chunks_exact(3).flat_map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect(),
    };
    let img = resize_cubic(&rgb, width, height, pl.w, pl.h);
    pixels_to_patches(&img, pl, c)
}

/// [h][w][3] pixel values (0-255) normalised and cut into patches ([n][3 p p], reading order)
pub fn pixels_to_patches(img: &[f32], pl: &Plan, c: &Cfg) -> Vec<f32> {
    let p = c.patch;
    let mut out = Vec::with_capacity(pl.n() * 3 * p * p);
    for k in 0..pl.n() {
        let (py, px) = (k / pl.gw, k % pl.gw);
        for ch in 0..3 {
            for y in 0..p {
                for x in 0..p {
                    let v = img[((py * p + y) * pl.w + px * p + x) * 3 + ch] / 255.0;
                    out.push((v - c.mean[ch]) / c.std[ch]);
                }
            }
        }
    }
    out
}

/// The rotary table: [n][head / 2][2] (cos, sin) - mistral_inference's precompute_freqs_cis_2d indexed by each patch's
/// (row, column): pair i < head / 4 at row x f[2 i], the rest at column x f[2 (i - head / 4) + 1], f[j] = 1 /
/// theta^(2 j / head) (float32, as torch computes it)
pub fn rotary(pl: &Plan, c: &Cfg) -> Vec<f32> {
    let hd = c.head();
    let half = hd / 2;
    let f: Vec<f32> = (0..half).map(|j| 1.0 / c.theta.powf((2 * j) as f32 / hd as f32)).collect();
    let mut cs = vec![0f32; pl.n() * half * 2];
    for k in 0..pl.n() {
        let (y, x) = ((k / pl.gw) as f32, (k % pl.gw) as f32);
        for i in 0..half {
            let a = if i < half / 2 { y * f[2 * i] } else { x * f[2 * (i - half / 2) + 1] };
            cs[(k * half + i) * 2] = a.cos();
            cs[(k * half + i) * 2 + 1] = a.sin();
        }
    }
    cs
}

/// A picture handed in: its plan, its patches until its rows are made, then its rows ([lh * lw][out], reading order)
pub struct Img {
    pub hash: u64,
    pub plan: Plan,
    pub patches: Mutex<Option<Arc<Vec<f32>>>>,
    pub rows: Mutex<Option<Arc<Vec<f32>>>>,
}

/// The pictures held by key, and their keys oldest first
type Held = (HashMap<u32, Arc<Img>>, Vec<u32>);

/// The tower's file and settings, the span's tokens, the pictures handed in
pub struct Vision {
    pub file: Gguf,
    pub cfg: Cfg,
    /// a picture's longer side at most here (the file's 1540, lower when the prompt arena holds no larger picture)
    pub max_side: usize,
    /// the matrices in pinned host memory (NS_NC_VISION_PIN), else read from the file for each picture
    pinned: Option<Pinned>,
    /// the norms' weights (float32), by name
    norms: HashMap<String, Vec<f32>>,
    /// `[IMG_BREAK]`, `[IMG_END]`: the real tokens in a span
    pub brk: u32,
    pub end: u32,
    images: Mutex<Held>,
}

/// NS_NC_VISION: the mmproj file, when set (unset or 0: no pictures). Named only, never found beside the model
pub fn sidecar() -> Option<PathBuf> {
    std::env::var("NS_NC_VISION").ok().filter(|v| !v.is_empty() && v != "0").map(PathBuf::from)
}

/// NS_NC_VISION_PIN: the tower's matrices kept in pinned host memory from the load (a picture without reading the
/// file); default 1
pub fn pin_setting() -> bool {
    std::env::var("NS_NC_VISION_PIN").map_or(true, |v| v != "0")
}

/// The tower's matrices as the file stores them, in pinned host memory (`Vision::pin`): by name, where each starts
struct Pinned {
    buf: HostBuf,
    at: HashMap<String, usize>,
}

/// A tensor's values as float32 (F32, F16 or BF16)
fn floats(f: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name).ok_or_else(|| e(format!("the vision file has no {name}")))?;
    let raw = f.read(t).map_err(|x| e(x.0))?;
    Ok(match t.ty {
        GType::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        GType::BF16 => raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        ty => return Err(e(format!("{name}: {} (the vision file's norms are F32 or BF16)", ty.name()))),
    })
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: plain floats viewed as their bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) }
}

/// A token's id by its text in the model's vocabulary
fn token_id(model: &Gguf, text: &str) -> Option<u32> {
    model.meta("tokenizer.ggml.tokens")?.as_array()?.iter().position(|t| t.as_str() == Some(text)).map(|i| i as u32)
}

// ---- the kernels: the shared ones of the kind's library (glm.h) and the silo's (ncv.h)

type G = *mut c_void;

struct Fns {
    to_f16: unsafe extern "C" fn(G, *const f32, *mut u16, i64) -> c_int,
    gemm_f16: unsafe extern "C" fn(G, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    gemm_batch: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, *mut f32, i64, i64, c_int) -> c_int,
    gemm_batch_nn: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, *mut f32, i64, i64, c_int) -> c_int,
    rms_norm: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    bf16_to_f16: unsafe extern "C" fn(G, *mut u16, i64) -> c_int,
    rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, *const f32, *mut f32) -> c_int,
    heads: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *mut f32) -> c_int,
    softmax_rows: unsafe extern "C" fn(G, *mut f32, i64, i64, f32) -> c_int,
    swiglu_f16: unsafe extern "C" fn(G, *const f32, i64, i64, *mut u16, *mut f32) -> c_int,
    add_scaled: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, i64) -> c_int,
    gelu_tanh: unsafe extern "C" fn(G, *mut f32, i64) -> c_int,
    merge: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, *mut f32) -> c_int,
}

/// The table, bound once: an error without the silo (pictures need it) or a symbol (an older build)
fn fns() -> Result<&'static Fns> {
    static FNS: OnceLock<std::result::Result<Fns, String>> = OnceLock::new();
    FNS.get_or_init(|| {
        let lib = nextsycl_core::api().map_err(|x| x.0)?;
        let silo = nextsycl_core::silo(crate::ARCH).map_err(|x| x.0)?
            .ok_or("pictures need the nemochonk silo (dist/silo/libnextsycl-nemochonk.so; NS_SILO=0 turns it off)")?;
        macro_rules! sym {
            ($from:expr, $name:literal) => {{
                let p = $from.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel libraries (rebuild them: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in glm.h / ncv.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Fns {
            to_f16: sym!(lib, "ns_to_f16"),
            gemm_f16: sym!(lib, "ns_gemm_f16"),
            gemm_batch: sym!(lib, "ns_gemm_batch"),
            gemm_batch_nn: sym!(lib, "ns_gemm_batch_nn"),
            rms_norm: sym!(lib, "ns_rms_norm"),
            add: sym!(lib, "ns_add"),
            bf16_to_f16: sym!(silo, "ns_ncv_bf16_to_f16"),
            rope: sym!(silo, "ns_ncv_rope"),
            heads: sym!(silo, "ns_ncv_heads"),
            softmax_rows: sym!(silo, "ns_ncv_softmax_rows"),
            swiglu_f16: sym!(silo, "ns_ncv_swiglu_f16"),
            add_scaled: sym!(silo, "ns_ncv_add_scaled"),
            gelu_tanh: sym!(silo, "ns_ncv_gelu_tanh"),
            merge: sym!(silo, "ns_ncv_merge"),
        })
    })
    .as_ref()
    .map_err(|x| e(x.clone()))
}

fn check(rc: c_int, what: &str) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let why = nextsycl_core::api().map(|a| a.error()).unwrap_or_default();
    Err(e(format!("{what}: {why}")))
}

/// The arena's memory, refused rather than spilled (an arena hands out an allocation of its own past its end, and VRAM
/// past the card hangs the box)
struct Take<'a> {
    a: &'a Arena,
}

impl Take<'_> {
    fn bytes(&self, n: usize) -> Result<DevBuf> {
        let at = self.a.mark().next_multiple_of(256);
        if at + n > self.a.len() {
            return Err(e(format!("the vision tower needs {} MiB more of the prompt arena ({} MiB) than is free", (at + n - self.a.len()).div_ceil(1 << 20), self.a.len() >> 20)));
        }
        self.a.bytes(n)
    }
    fn f32(&self, n: usize) -> Result<DevBuf> {
        self.bytes(n * 4)
    }
}

/// The tower's work memory for n patches: the rows through a block (x, the normed rows, the turned keys, the attention's
/// output, q | k | v; the rotary table), a block's matrices as half, a half copy of the rows a product reads, and the
/// smallest blocks of attention scores and MLP rows (each 256-aligned piece rounded up: 64 KiB of slack)
pub fn work_bytes(c: &Cfg, n: usize) -> usize {
    let (d, f) = (c.dim, c.ff);
    let fixed = 4 * n * d * 4 + n * 3 * d * 4 + n * c.head() * 4 + n * 4;
    let weights = 2 * (4 * d * d + 3 * d * f);
    let scratch = n * d * 2;
    let blocks = (MIN_BLOCK * (4 * c.heads * n + 4 * d)).max(MIN_BLOCK * (2 * f * 4 + f * 2));
    fixed + weights + scratch + blocks + (32 << 20)
}

impl Vision {
    /// The tower's file for `model` (its vocabulary names the span's tokens), `n_embd` the model's rows, `arena` the
    /// prompt arena's bytes it will run in (a picture whose work memory does not fit is made smaller: `max_side`)
    pub fn open(path: &Path, model: &Gguf, n_embd: usize, arena: usize) -> Result<Vision> {
        let file = Gguf::open(path).map_err(|x| e(format!("the vision file {}: {}", path.display(), x.0)))?;
        if file.meta("clip.projector_type").and_then(Value::as_str) != Some("pixtral") {
            return Err(e(format!("{}: not a Pixtral-style vision tower (clip.projector_type pixtral)", path.display())));
        }
        let u = |k: &str| file.meta(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| e(format!("the vision file: {k} is missing")));
        let three = |k: &str| -> Result<[f32; 3]> {
            let v: Vec<f32> = file.meta(k).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect()).unwrap_or_default();
            if v.len() == 3 { Ok([v[0], v[1], v[2]]) } else { Err(e(format!("the vision file: {k} is not three values"))) }
        };
        let cfg = Cfg {
            layers: u("clip.vision.block_count")?,
            dim: u("clip.vision.embedding_length")?,
            heads: u("clip.vision.attention.head_count")?,
            ff: u("clip.vision.feed_forward_length")?,
            patch: u("clip.vision.patch_size")?,
            merge: u("clip.vision.spatial_merge_size").unwrap_or(1),
            out: u("clip.vision.projection_dim")?,
            eps: file.meta("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            theta: file.meta("clip.rope.freq_base").and_then(Value::as_f64).unwrap_or(10000.0) as f32,
            mean: three("clip.vision.image_mean")?,
            std: three("clip.vision.image_std")?,
            max_side: u("clip.vision.image_size")?,
        };
        if cfg.merge != 2 || cfg.out != n_embd || cfg.heads == 0 || !cfg.dim.is_multiple_of(cfg.heads) || !cfg.head().is_multiple_of(4) {
            return Err(e(format!("the vision file: merge {}, rows of {} (the model's {n_embd}), heads of {}", cfg.merge, cfg.out, cfg.dim / cfg.heads.max(1))));
        }
        if matches!(file.meta("clip.use_silu"), Some(Value::Bool(false))) {
            return Err(e("the vision file: a GELU MLP (this tower's blocks are SwiGLU: clip.use_silu)"));
        }
        // a unit's place in 12 bits
        if (cfg.max_side.div_ceil(cfg.unit())).pow(2) > 1 << POS_BITS {
            return Err(e("the vision file: pictures of more units than a span's ids hold"));
        }
        let brk = token_id(model, BREAK).ok_or_else(|| e(format!("the vocabulary has no {BREAK}")))?;
        let end = token_id(model, END).ok_or_else(|| e(format!("the vocabulary has no {END}")))?;
        token_id(model, MARKER).ok_or_else(|| e(format!("the vocabulary has no {MARKER}")))?;
        // every tensor the pass reads, with its size, before a picture comes
        let (d, f, o, p) = (cfg.dim, cfg.ff, cfg.out, cfg.patch);
        let m4 = d * cfg.merge * cfg.merge;
        let mut want: Vec<(String, usize, bool)> = vec![("v.patch_embd.weight".into(), d * 3 * p * p, true), ("v.pre_ln.weight".into(), d, false),
                                                        ("mm.input_norm.weight".into(), d, false), ("mm.patch_merger.weight".into(), d * m4, true),
                                                        ("mm.1.weight".into(), o * d, true), ("mm.2.weight".into(), o * o, true)];
        for l in 0..cfg.layers {
            for (s, n, mat) in [("ln1.weight", d, false), ("ln2.weight", d, false), ("attn_q.weight", d * d, true), ("attn_k.weight", d * d, true),
                                ("attn_v.weight", d * d, true), ("attn_out.weight", d * d, true), ("ffn_gate.weight", f * d, true), ("ffn_up.weight", f * d, true),
                                ("ffn_down.weight", d * f, true)] {
                want.push((format!("v.blk.{l}.{s}"), n, mat));
            }
        }
        let mut norms = HashMap::new();
        for (name, n, mat) in &want {
            let t = file.tensor(name).ok_or_else(|| e(format!("the vision file has no {name}")))?;
            let have = t.elements();
            let ok_ty = matches!(t.ty, GType::F32 | GType::BF16) || (*mat && t.ty == GType::F16);
            if have != *n as u64 || !ok_ty {
                return Err(e(format!("the vision file: {name} is {have} values of {} ({n} of {} expected)", t.ty.name(), if *mat { "F32, BF16 or F16" } else { "F32 or BF16" })));
            }
            if !mat {
                norms.insert(name.clone(), floats(&file, name)?);
            }
        }
        // biases the adapter or the blocks would carry (params.json: adapter_bias false; the tower has none)
        for b in ["mm.1.bias", "mm.2.bias", "v.blk.0.attn_q.bias", "v.patch_embd.bias"] {
            if file.tensor(b).is_some() {
                return Err(e(format!("the vision file has {b} (this tower and adapter have no biases)")));
            }
        }
        // the largest picture side whose work memory fits the arena: the file's, else lower a unit at a time
        let mut max_side = cfg.max_side;
        while max_side > cfg.unit() && work_bytes(&cfg, (max_side.div_ceil(cfg.unit()) * cfg.merge).pow(2)) > arena {
            max_side -= cfg.unit();
        }
        if work_bytes(&cfg, (max_side.div_ceil(cfg.unit()) * cfg.merge).pow(2)) > arena {
            return Err(e(format!("the prompt arena ({} MiB) holds no picture", arena >> 20)));
        }
        Ok(Vision { file, cfg, max_side, pinned: None, norms, brk, end, images: Mutex::new((HashMap::new(), Vec::new())) })
    }

    /// The matrices a picture's pass reads as half, by name
    fn matrices(&self) -> Vec<String> {
        let mut v: Vec<String> = vec!["v.patch_embd.weight".into()];
        v.extend((0..self.cfg.layers).flat_map(|l| {
            ["attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"].map(|s| format!("v.blk.{l}.{s}.weight"))
        }));
        v.extend(["mm.patch_merger.weight", "mm.1.weight", "mm.2.weight"].map(String::from));
        v
    }

    /// The bytes `pin` would hold
    pub fn pin_bytes(&self) -> usize {
        self.matrices().iter().filter_map(|n| self.file.tensor(n)).map(|t| (t.bytes as usize).next_multiple_of(4096)).sum()
    }

    /// The matrices read once into pinned host memory of `gpu`'s context (the card the tower runs on): its bytes.
    /// Pictures then copy them from there (PCIe) instead of reading the file
    pub fn pin(&mut self, gpu: &Arc<Gpu>) -> Result<usize> {
        let names = self.matrices();
        let mut at = HashMap::new();
        let mut total = 0usize;
        for n in &names {
            let t = self.file.tensor(n).ok_or_else(|| e(format!("the vision file has no {n}")))?;
            at.insert(n.clone(), total);
            total += (t.bytes as usize).next_multiple_of(4096);
        }
        let mut buf = HostBuf::new(gpu, total)?;
        for n in &names {
            let t = self.file.tensor(n).ok_or_else(|| e(format!("the vision file has no {n}")))?;
            let dst = &mut buf.as_mut_slice()[at[n]..at[n] + t.bytes as usize];
            read_par(&self.file, t, 0, dst)?;
        }
        self.pinned = Some(Pinned { buf, at });
        Ok(total)
    }

    /// A picture's ids (PNG, JPEG or WebP bytes): its units' rows, each followed by `[IMG_BREAK]`, the last by
    /// `[IMG_END]`; the picture registered for the passes that read it
    pub fn tokens(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        let pic = Picture::decode(bytes).map_err(Error)?;
        if pic.width == 0 || pic.height == 0 {
            return Err(e("an empty picture"));
        }
        let pl = plan(pic.width, pic.height, &self.cfg, self.max_side);
        let hash = fnv(bytes) ^ ((pic.width as u64) << 32 | pic.height as u64);
        let mut g = self.images.lock().unwrap();
        // the key: the hash's low bits, the next free one past a picture with another hash
        let mut key = (hash as u32) & KEY_MASK;
        loop {
            match g.0.get(&key) {
                Some(im) if im.hash != hash => key = (key + 1) & KEY_MASK,
                _ => break,
            }
        }
        g.0.entry(key).or_insert_with(|| {
            let px = patches(pic.width as usize, pic.height as usize, pic.channels as usize, &pic.data, &pl, &self.cfg);
            Arc::new(Img { hash, plan: pl, patches: Mutex::new(Some(Arc::new(px))), rows: Mutex::new(None) })
        });
        g.1.retain(|k| *k != key);
        g.1.push(key);
        while g.1.len() > KEEP {
            let old = g.1.remove(0);
            g.0.remove(&old);
        }
        Ok(span_ids(&pl, key, self.brk, self.end))
    }

    /// The picture an id of a span names
    pub fn image(&self, id: u32) -> Result<Arc<Img>> {
        self.images.lock().unwrap().0.get(&key_of(id)).cloned()
            .ok_or_else(|| e("an image span whose picture is no longer held (more than 8 pictures since): send it again"))
    }

    /// The rows of every picture among `tokens` made (on `gpu`, in `arena`) where they are not yet
    pub fn make_rows(&self, gpu: &Arc<Gpu>, arena: &Arena, tokens: &[u32]) -> Result<()> {
        let mut seen = Vec::new();
        for &t in tokens.iter().filter(|t| is_image(**t)) {
            let key = key_of(t);
            if !seen.contains(&key) {
                seen.push(key);
                let img = self.image(t)?;
                if img.rows.lock().unwrap().is_none() {
                    self.rows(gpu, arena, &img)?;
                }
            }
        }
        Ok(())
    }

    /// The pictures' rows written over x's ([t][out]) at their positions among `tokens` (made already)
    pub fn put(&self, tokens: &[u32], x: &DevBuf) -> Result<()> {
        let ne = self.cfg.out;
        let mut i = 0;
        while i < tokens.len() {
            if !is_image(tokens[i]) {
                i += 1;
                continue;
            }
            // a run of one picture's units, one after another in its grid
            let (key, k0) = (key_of(tokens[i]), pos_of(tokens[i]));
            let mut j = i + 1;
            while j < tokens.len() && is_image(tokens[j]) && key_of(tokens[j]) == key && pos_of(tokens[j]) == k0 + (j - i) {
                j += 1;
            }
            let img = self.image(tokens[i])?;
            let rows = img.rows.lock().unwrap().clone().ok_or_else(|| e("a picture's rows not made"))?;
            let (a, b) = (k0 * ne, (k0 + j - i) * ne);
            if b > rows.len() {
                return Err(e(format!("an image unit {} past its {}", k0 + j - i - 1, rows.len() / ne)));
            }
            x.view(i * ne * 4, (j - i) * ne * 4)?.write(0, f32_bytes(&rows[a..b]))?;
            i = j;
        }
        Ok(())
    }

    /// A picture's input rows [units][out]: the tower over its patches on `gpu`, its work memory from `arena` (the
    /// matrices copied in a block at a time, as half), kept with the picture once made
    pub fn rows(&self, gpu: &Arc<Gpu>, arena: &Arena, img: &Img) -> Result<Arc<Vec<f32>>> {
        if let Some(r) = img.rows.lock().unwrap().as_ref() {
            return Ok(r.clone());
        }
        let px = img.patches.lock().unwrap().clone().ok_or_else(|| e("a picture without its patches"))?;
        let rows = Arc::new(self.run(gpu, arena, &img.plan, &px)?);
        *img.rows.lock().unwrap() = Some(rows.clone());
        *img.patches.lock().unwrap() = None;
        Ok(rows)
    }

    /// The tower, the merger and the adapter over a picture's patches ([n][3 p p]): its rows [units][out]
    pub fn run(&self, gpu: &Arc<Gpu>, arena: &Arena, pl: &Plan, px: &[f32]) -> Result<Vec<f32>> {
        let k = fns()?;
        let t0 = Instant::now();
        let c = &self.cfg;
        let (n, dim, nh, ff, out) = (pl.n(), c.dim, c.heads, c.ff, c.out);
        let hd = c.head();
        let kp = 3 * c.patch * c.patch;
        if px.len() != n * kp {
            return Err(e(format!("a picture's patches: {} values, {} expected", px.len(), n * kp)));
        }
        let raw = gpu.raw();
        let mk = arena.mark();
        if arena.len() < mk + work_bytes(c, n) {
            return Err(e(format!("a picture of {n} patches needs {} MiB of the prompt arena; {} MiB are free", work_bytes(c, n) >> 20, (arena.len() - mk.min(arena.len())) >> 20)));
        }
        let a = Take { a: arena };
        let mut stage = if self.pinned.is_none() { Some(HostBuf::new(gpu, STAGE)?) } else { None };
        let copy_s = std::cell::Cell::new(0f64);
        let res = (|| -> Result<Vec<f32>> {
            // a matrix (BF16, F16 or F32) into `dst` as half: from pinned memory (one copy over PCIe), else the file
            // through the stage; F32 (the patch product's, 4.6 MiB) through a float scratch
            let mut half_into = |name: &str, dst: &DevBuf| -> Result<()> {
                let tc = Instant::now();
                let t = self.file.tensor(name).ok_or_else(|| e(format!("the vision file has no {name}")))?;
                let len = t.bytes as usize;
                let m = arena.mark();
                let (dst, f32_out) = if t.ty == GType::F32 { (a.bytes(len)?, Some(dst)) } else { (dst.view(0, len)?, None) };
                let dst = &dst;
                match (&self.pinned, stage.as_mut()) {
                    (Some(p), _) => dst.write(0, &p.buf.as_slice()[p.at[name]..p.at[name] + len])?,
                    (None, Some(st)) => {
                        let mut at = 0;
                        while at < len {
                            let m = STAGE.min(len - at);
                            read_par(&self.file, t, at as u64, &mut st.as_mut_slice()[..m])?;
                            dst.write(at, &st.as_slice()[..m])?;
                            at += m;
                        }
                    }
                    (None, None) => return Err(e("the vision tower: no stage")),
                }
                if t.ty == GType::BF16 {
                    // SAFETY: len / 2 values in place.
                    check(unsafe { (k.bf16_to_f16)(raw, dst.ptr().cast(), (len / 2) as i64) }, "vision bf16 to half")?;
                }
                if let Some(out) = f32_out {
                    // SAFETY: len / 4 floats -> halves.
                    check(unsafe { (k.to_f16)(raw, dst.fp(), out.ptr().cast(), (len / 4) as i64) }, "vision to half")?;
                    gpu.sync()?;
                }
                arena.rewind(m);
                copy_s.set(copy_s.get() + tc.elapsed().as_secs_f64());
                Ok(())
            };
            let norm = |name: &str| -> Result<DevBuf> {
                let v = self.norms.get(name).ok_or_else(|| e(format!("the vision file's {name}")))?;
                let d = a.f32(v.len())?;
                d.write(0, f32_bytes(v))?;
                Ok(d)
            };
            // y [rows, nn] (ldy apart) = x [rows, kk] . w^T, x to half first (w [nn, kk] half)
            let gemm = |x: *const f32, rows: usize, kk: usize, w: &DevBuf, nn: usize, y: *mut f32, ldy: usize| -> Result<()> {
                let m = arena.mark();
                let xh = a.bytes(rows * kk * 2)?;
                // SAFETY: x [rows, kk] float32 -> half; y = xh . w^T, rows of ldy floats (callers' views hold them).
                unsafe {
                    check((k.to_f16)(raw, x, xh.ptr().cast(), (rows * kk) as i64), "vision to half")?;
                    check((k.gemm_f16)(raw, rows as i64, nn as i64, kk as i64, xh.ptr().cast(), kk as i64, w.ptr().cast(), y, ldy as i64, 0), "vision gemm")?;
                }
                arena.rewind(m);
                Ok(())
            };
            let rms = |x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize| -> Result<()> {
                // SAFETY: rows of dim floats each.
                check(unsafe { (k.rms_norm)(raw, x.fp(), w.fp(), y.fp(), rows as i64, dim as i64, c.eps) }, "vision norm")
            };
            let add = |y: &DevBuf, x: &DevBuf, len: usize| -> Result<()> {
                // SAFETY: len floats each.
                check(unsafe { (k.add)(raw, y.fp(), x.fp(), len as i64) }, "vision add")
            };
            let x = a.f32(n * dim)?;
            let h = a.f32(n * dim)?;
            let kh = a.f32(n * dim)?;
            let att = a.f32(n * dim)?;
            let qkv = a.f32(n * 3 * dim)?;
            let cs = a.f32(n * hd)?;
            cs.write(0, f32_bytes(&rotary(pl, c)))?;
            // the patches: one product, no bias; then ln_pre
            {
                let m = arena.mark();
                let pw = a.bytes(dim * kp * 2)?;
                half_into("v.patch_embd.weight", &pw)?;
                let xin = a.f32(n * kp)?;
                xin.write(0, f32_bytes(px))?;
                gemm(xin.fp(), n, kp, &pw, dim, att.fp(), dim)?;
                rms(&att, &norm("v.pre_ln.weight")?, &x, n)?;
                gpu.sync()?;
                arena.rewind(m);
            }
            let lm = arena.mark();
            let wqkv = a.bytes(3 * dim * dim * 2)?;
            let wo = a.bytes(dim * dim * 2)?;
            let wgu = a.bytes(2 * ff * dim * 2)?;
            let wd = a.bytes(dim * ff * 2)?;
            let (n1, n2) = (a.f32(dim)?, a.f32(dim)?);
            let bm = arena.mark();
            // what is left for the blocks of rows (beside a product's half copy of its rows): the attention's scores
            // (heads x rows x n, and its output rows) and the MLP's (rows x 2 ff, and its half product)
            let left = arena.len().saturating_sub(bm + n * dim * 2 + n * 4 + (16 << 20)).min(768 << 20);
            let rb = (left / (4 * nh * n + 4 * dim)).clamp(1, n);
            let mb = (left / (2 * ff * 4 + ff * 2)).clamp(1, n);
            let scale = 1.0 / (hd as f32).sqrt();
            for l in 0..c.layers {
                arena.rewind(bm);
                let p = |s: &str| format!("v.blk.{l}.{s}");
                for (i, s) in ["attn_q", "attn_k", "attn_v"].iter().enumerate() {
                    half_into(&p(&format!("{s}.weight")), &wqkv.view(i * dim * dim * 2, dim * dim * 2)?)?;
                }
                half_into(&p("attn_out.weight"), &wo)?;
                half_into(&p("ffn_gate.weight"), &wgu.view(0, ff * dim * 2)?)?;
                half_into(&p("ffn_up.weight"), &wgu.view(ff * dim * 2, ff * dim * 2)?)?;
                half_into(&p("ffn_down.weight"), &wd)?;
                n1.write(0, f32_bytes(self.norms.get(&p("ln1.weight")).ok_or_else(|| e("ln1"))?))?;
                n2.write(0, f32_bytes(self.norms.get(&p("ln2.weight")).ok_or_else(|| e("ln2"))?))?;
                rms(&x, &n1, &h, n)?;
                gemm(h.fp(), n, dim, &wqkv, 3 * dim, qkv.fp(), 3 * dim)?;
                // SAFETY: qkv [n][3 dim], cs [n][hd / 2][2], kh [nh][n][hd].
                check(unsafe { (k.rope)(raw, qkv.fp(), n as i64, nh as i64, hd as i64, cs.fp(), kh.fp()) }, "vision rope")?;
                let sc = a.f32(nh * rb * n)?;
                let ob = a.f32(rb * dim)?;
                for r0 in (0..n).step_by(rb) {
                    let r = rb.min(n - r0);
                    // per head: s = q k^T (q a head's columns of qkv's rows, k its [n][hd]), softmax, then s v (v in qkv's
                    // rows) into the head's columns of att
                    // SAFETY: the batch products over the views named; the scores [nh][r][n].
                    unsafe {
                        check((k.gemm_batch)(raw, nh as i64, r as i64, n as i64, hd as i64, qkv.fp().add(r0 * 3 * dim), (3 * dim) as i64, hd as i64, kh.fp(), (n * hd) as i64,
                                             sc.fp(), n as i64, (r * n) as i64, 0), "vision scores")?;
                        check((k.softmax_rows)(raw, sc.fp(), (nh * r) as i64, n as i64, scale), "vision softmax")?;
                        check((k.gemm_batch_nn)(raw, nh as i64, r as i64, hd as i64, n as i64, sc.fp(), n as i64, (r * n) as i64, qkv.fp().add(2 * dim),
                                                (3 * dim) as i64, hd as i64, ob.fp(), hd as i64, (r * hd) as i64, 0), "vision values")?;
                        check((k.heads)(raw, ob.fp(), nh as i64, r as i64, hd as i64, att.fp().add(r0 * dim)), "vision heads")?;
                    }
                }
                arena.rewind(bm);
                gemm(att.fp(), n, dim, &wo, dim, h.fp(), dim)?;
                add(&x, &h, n * dim)?;
                rms(&x, &n2, &h, n)?;
                let gu = a.f32(mb * 2 * ff)?;
                let mid = a.bytes(mb * ff * 2)?;
                // each row's scale (the half product's range: the last blocks' SwiGLU values pass 65504)
                let rs = a.f32(n)?;
                for r0 in (0..n).step_by(mb) {
                    let r = mb.min(n - r0);
                    // SAFETY: h's rows r0.. (r of dim), gu [r][2 ff], mid [r][ff] half, att's rows r0.. (r of dim).
                    unsafe {
                        gemm(h.fp().add(r0 * dim), r, dim, &wgu, 2 * ff, gu.fp(), 2 * ff)?;
                        check((k.swiglu_f16)(raw, gu.fp(), r as i64, ff as i64, mid.ptr().cast(), rs.fp().add(r0)), "vision swiglu")?;
                        check((k.gemm_f16)(raw, r as i64, dim as i64, ff as i64, mid.ptr().cast(), ff as i64, wd.ptr().cast(), att.fp().add(r0 * dim), dim as i64, 0),
                              "vision gemm")?;
                    }
                }
                // SAFETY: x, att [n][dim], rs [n].
                check(unsafe { (k.add_scaled)(raw, x.fp(), att.fp(), rs.fp(), n as i64, dim as i64) }, "vision add")?;
                gpu.sync()?;
            }
            // the projector: RMS norm, the 2 x 2 units' patches as rows of 4 dim (into att's memory), the merger, then
            // w_out(gelu_tanh(w_in .))
            arena.rewind(lm);
            let (u, m4) = (pl.units(), dim * c.merge * c.merge);
            rms(&x, &norm("mm.input_norm.weight")?, &h, n)?;
            // SAFETY: h [n][dim] -> att [u][m4] (u x m4 = n x dim floats).
            check(unsafe { (k.merge)(raw, h.fp(), pl.gh as i64, pl.gw as i64, dim as i64, c.merge as i64, att.fp()) }, "vision merge")?;
            let wm = a.bytes(dim * m4 * 2)?;
            half_into("mm.patch_merger.weight", &wm)?;
            gemm(att.fp(), u, m4, &wm, dim, h.fp(), dim)?;
            let w1 = a.bytes(out * dim * 2)?;
            half_into("mm.1.weight", &w1)?;
            gemm(h.fp(), u, dim, &w1, out, qkv.fp(), out)?;
            // SAFETY: u x out floats in place.
            check(unsafe { (k.gelu_tanh)(raw, qkv.fp(), (u * out) as i64) }, "vision gelu")?;
            let w2 = a.bytes(out * out * 2)?;
            half_into("mm.2.weight", &w2)?;
            gemm(qkv.fp(), u, out, &w2, out, kh.fp(), out)?;
            kh.view(0, u * out * 4)?.to_f32()
        })();
        arena.rewind(mk);
        let rows = res?;
        if let Some(bad) = rows.iter().position(|v| !v.is_finite()) {
            return Err(e(format!("the vision tower made a value that is not finite (row {}, value {})", bad / out, bad % out)));
        }
        // NS_NC_VISION_DUMP=PREFIX: the patches and the rows as raw float32 (a check against the reference's)
        if let Ok(pre) = std::env::var("NS_NC_VISION_DUMP") {
            for (name, v) in [("patches", px), ("rows", &rows[..])] {
                std::fs::write(format!("{pre}.{name}.f32"), f32_bytes(v)).map_err(|x| e(format!("NS_NC_VISION_DUMP: {x}")))?;
            }
            eprintln!("[the picture's patches [{n}][{kp}] and rows [{}][{out}] in {pre}.*.f32 (patch grid {} x {}, {} x {} pixels)]", pl.units(), pl.gh, pl.gw, pl.w, pl.h);
        }
        eprintln!("[nemochonk vision: a picture of {} x {} patches -> {} x {} units ({} positions) in {:.2} s on {} (of it {:.2} s copying matrices{})]", pl.gh, pl.gw,
                  pl.lh, pl.lw, pl.span(), t0.elapsed().as_secs_f64(), gpu.name, copy_s.get(), if self.pinned.is_some() { " from pinned memory" } else { " from the file" });
        Ok(rows)
    }
}

/// A picture's span: its units' ids row by row, each row followed by `brk`, the last one `end` instead
pub fn span_ids(pl: &Plan, key: u32, brk: u32, end: u32) -> Vec<u32> {
    let mut ids = Vec::with_capacity(pl.span());
    for y in 0..pl.lh {
        ids.extend((0..pl.lw).map(|x| IMG_BIT | (key << POS_BITS) | (y * pl.lw + x) as u32));
        ids.push(if y + 1 == pl.lh { end } else { brk });
    }
    ids
}

/// A tensor's bytes [at, at + dst.len()) read with READERS requests in flight (one a thread)
fn read_par(file: &Gguf, t: &nextsycl_gguf::Tensor, at: u64, dst: &mut [u8]) -> Result<()> {
    let each = dst.len().div_ceil(READERS).next_multiple_of(4096);
    std::thread::scope(|sc| -> Result<()> {
        let hs: Vec<_> = dst.chunks_mut(each).enumerate().map(|(i, ch)| sc.spawn(move || file.read_into(t, at + (i * each) as u64, ch))).collect();
        for h in hs {
            h.join().map_err(|_| e("a reader thread panicked"))?.map_err(|x| e(x.0))?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Cfg {
        Cfg { layers: 30, dim: 2048, heads: 16, ff: 6144, patch: 14, merge: 2, out: 3072, eps: 1e-5, theta: 10000.0, mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
              std: [0.268_629_54, 0.261_302_6, 0.275_777_1], max_side: 1540 }
    }

    #[test]
    fn sizes_as_mistral_common() {
        let c = cfg();
        // 700 x 577: (699 / 28) + 1 = 25 units across, (576 / 28) + 1 = 21 down; resized to 700 x 588
        let p = plan(700, 577, &c, 1540);
        assert_eq!((p.lw, p.lh, p.w, p.h, p.gw, p.gh), (25, 21, 700, 588, 50, 42));
        assert_eq!((p.units(), p.span(), p.n()), (525, 546, 2100));
        // 1600 x 1598: ratio 1600 / 1540, 1540 x round(1538.07) = 1538 -> 55 x 55 units
        let p = plan(1600, 1598, &c, 1540);
        assert_eq!((p.lw, p.lh, p.w, p.h), (55, 55, 1540, 1540));
        assert_eq!(p.span(), 55 * 56);
        // small pictures are grown to whole units: 20 x 30 -> one unit across, two down
        let p = plan(20, 30, &c, 1540);
        assert_eq!((p.lw, p.lh, p.w, p.h), (1, 2, 28, 56));
        // an exact multiple stays: 56 x 28 -> 2 x 1
        assert_eq!((plan(56, 28, &c, 1540).lw, plan(56, 28, &c, 1540).lh), (2, 1));
        // a thin picture keeps a side of at least one pixel: 4000 x 2 -> 1540 x 1 (round(0.77))
        let p = plan(4000, 2, &c, 1540);
        assert_eq!((p.lw, p.lh), (55, 1));
        // Python's round halves to even: 3080 x 1001 / 2 = 1540 x 500.5 -> 500 (18 units: 499 / 28 + 1)
        assert_eq!(plan(3080, 1001, &c, 1540).lh, 18);
        // a lower cap
        assert_eq!(plan(1600, 1598, &c, 1120).lw, 40);
    }

    #[test]
    fn span_is_rows_with_breaks() {
        let p = Plan { w: 84, h: 56, gh: 4, gw: 6, lh: 2, lw: 3 };
        let ids = span_ids(&p, 0x1234, 12, 13);
        assert_eq!(ids.len(), p.span());
        assert_eq!((ids[3], ids[7]), (12, 13));
        let units: Vec<(u32, usize)> = ids.iter().filter(|t| is_image(**t)).map(|t| (key_of(*t), pos_of(*t))).collect();
        assert_eq!(units, (0..6).map(|i| (0x1234, i)).collect::<Vec<_>>());
        // the largest grid's last unit and the largest key round-trip
        let id = IMG_BIT | (KEY_MASK << POS_BITS) | 3024;
        assert_eq!((key_of(id), pos_of(id)), (KEY_MASK, 3024));
        assert!(!is_image(262_143));
    }

    #[test]
    fn rotary_is_mistrals_2d_table() {
        let c = cfg();
        let p = Plan { w: 56, h: 56, gh: 4, gw: 4, lh: 2, lw: 2 };
        let cs = rotary(&p, &c);
        assert_eq!(cs.len(), 16 * 64 * 2);
        let at = |k: usize, i: usize| (k * 64 + i) * 2;
        // patch 6 is (1, 2): pair 0 turns by its row at f[0] = 1, pair 32 by its column at f[1] = 10000^(-2/128); pair 1
        // by the row at f[2] = 10000^(-4/128)
        assert!((cs[at(6, 0)] - 1f32.cos()).abs() < 1e-6);
        let f1 = 1.0 / 10000f32.powf(2.0 / 128.0);
        assert!((cs[at(6, 32) + 1] - (2.0 * f1).sin()).abs() < 1e-6);
        let f2 = 1.0 / 10000f32.powf(4.0 / 128.0);
        assert!((cs[at(6, 1)] - f2.cos()).abs() < 1e-6);
        // patch 0 is not turned
        assert!(cs[at(0, 0)..at(1, 0)].chunks(2).all(|p| p == [1.0, 0.0]));
    }

    #[test]
    fn resize_is_opencvs_cubic() {
        // the same size: unchanged
        let src: Vec<f32> = (0..2 * 3 * 3).map(|v| v as f32).collect();
        assert_eq!(resize_cubic(&src, 3, 2, 3, 2), src);
        // doubling a constant picture keeps it constant (the weights sum to 1)
        let flat = vec![100f32; 4 * 4 * 3];
        assert!(resize_cubic(&flat, 4, 4, 8, 8).iter().all(|v| (v - 100.0).abs() < 1e-4));
        // a ramp across, doubled, and squares shrunk 8 -> 3 (cv2.resize(..., interpolation=cv2.INTER_CUBIC) of float32 [1][n][3]
        // pictures, OpenCV 5.1.0: np.arange(4) to 8 wide, np.arange(8) ** 2 to 3 wide)
        let row = |v: &[f32]| v.iter().flat_map(|x| [*x; 3]).collect::<Vec<f32>>();
        let ramp = row(&[0.0, 1.0, 2.0, 3.0]);
        let got: Vec<f32> = resize_cubic(&ramp, 4, 1, 8, 1).chunks(3).map(|p| p[0]).collect();
        let want = [-0.10546875f32, 0.19140625, 0.66796875, 1.296875, 1.703125, 2.3320312, 2.8085938, 3.1054688];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-5, "{got:?}");
        }
        let sq = row(&(0..8).map(|v| (v * v) as f32).collect::<Vec<_>>());
        let got: Vec<f32> = resize_cubic(&sq, 8, 1, 3, 1).chunks(3).map(|p| p[0]).collect();
        for (g, w) in got.iter().zip([0.596_064_9f32, 12.125, 38.8206]) {
            assert!((g - w).abs() < 1e-4, "{got:?}");
        }
    }

    #[test]
    fn patches_in_reading_order() {
        let c = cfg();
        let p = Plan { w: 56, h: 28, gh: 2, gw: 4, lh: 1, lw: 2 };
        // pixel (y, x) channel ch = x + 100 y + 10000 ch
        let img: Vec<f32> = (0..28).flat_map(|y| (0..56).flat_map(move |x| (0..3).map(move |ch| (x + 100 * y + 10000 * ch) as f32))).collect();
        let px = pixels_to_patches(&img, &p, &c);
        assert_eq!(px.len(), 8 * 588);
        let un = |v: f32, ch: usize| ((v * c.std[ch] + c.mean[ch]) * 255.0).round();
        // patch 5 is (1, 1): its channel 2, row 3, column 4 is pixel (17, 18)
        assert_eq!(un(px[5 * 588 + 2 * 196 + 3 * 14 + 4], 2), (18 + 100 * 17 + 20000) as f32);
    }

    fn read_f32(path: &str) -> Vec<f32> {
        std::fs::read(path).unwrap_or_else(|x| panic!("{path}: {x}")).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    /// cosine and relative error of a against b
    fn stats(a: &[f32], b: &[f32]) -> (f64, f64) {
        let (mut ab, mut aa, mut bb, mut dd) = (0f64, 0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (*x as f64, *y as f64);
            ab += x * y;
            aa += x * x;
            bb += y * y;
            dd += (x - y) * (x - y);
        }
        (ab / (aa.sqrt() * bb.sqrt()), (dd / bb).sqrt())
    }

    /// The tower alone on a GPU, when NS_NC_FILE names the model's first shard (its vocabulary), NS_NC_VISION_PICS the
    /// pictures (comma-separated) and NS_NC_VISION the mmproj (pinned unless NS_NC_VISION_PIN=0): each picture's rows made
    /// twice (cold, then warm: the time to encode) on GPU NS_NC_VISION_GPU (default 0) in a prompt arena as the engine's
    /// (2,048-row passes: 1,143 MiB). NS_NC_VISION_REF (comma-separated prefixes, one a picture: vis-ref.py's
    /// OUT_PREFIX.K) compares the span (its grid), the pixels, and the rows - from the reference's own pixels (the tower
    /// alone) and from ours (with the preprocessing) - cosine whole, and per unit the least and the mean
    #[test]
    fn the_tower_on_a_gpu() {
        let (Ok(model), Ok(pics)) = (std::env::var("NS_NC_FILE"), std::env::var("NS_NC_VISION_PICS")) else { return };
        let g = Gguf::open(Path::new(&model)).unwrap();
        let mut v = Vision::open(&sidecar().expect("NS_NC_VISION: the mmproj file"), &g, 3072, 1143 << 20).unwrap();
        let gpu = Gpu::open(std::env::var("NS_NC_VISION_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0)).unwrap();
        if pin_setting() {
            let t = Instant::now();
            let b = v.pin(&gpu).unwrap();
            eprintln!("[the tower's matrices pinned: {:.2} GiB in {:.2} s]", b as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f64());
        }
        eprintln!("[pictures up to {} pixels a side]", v.max_side);
        let arena = Arena::new(&gpu, 1143 << 20).unwrap();
        let refs: Vec<String> = std::env::var("NS_NC_VISION_REF").map(|s| s.split(',').map(str::to_string).collect()).unwrap_or_default();
        let out = v.cfg.out;
        for (k, p) in pics.split(',').enumerate() {
            let bytes = std::fs::read(p).unwrap();
            let ids = v.tokens(&bytes).unwrap();
            let img = v.image(ids[0]).unwrap();
            let pl = img.plan;
            let px = img.patches.lock().unwrap().clone().unwrap();
            let t0 = Instant::now();
            let rows = v.rows(&gpu, &arena, &img).unwrap();
            let cold = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let again = v.run(&gpu, &arena, &pl, &px).unwrap();
            let warm = t1.elapsed().as_secs_f64();
            assert_eq!(&rows[..], &again[..], "the same picture gave other rows");
            eprintln!("[{p}: {} x {} pixels, {} x {} units, {} positions; rows in {cold:.3} s cold, {warm:.3} s warm; arena peak {} MiB]", pl.w, pl.h, pl.lw, pl.lh, pl.span(),
                      arena.peak.load(std::sync::atomic::Ordering::Relaxed) >> 20);
            let Some(r) = refs.get(k) else { continue };
            let tj = std::fs::read_to_string(format!("{r}.tokens.json")).unwrap();
            let grid = format!("\"span\": [{}, {}]", pl.lh, pl.lw);
            assert!(tj.contains(&grid), "{r}: the reference's span is not {grid}: {tj:.200}");
            let n_tok = tj.split("\"tokens\": [").nth(1).and_then(|t| t.split(']').next()).map_or(0, |t| t.split(',').count());
            assert_eq!(n_tok, ids.len(), "the span's length against the reference's");
            // the reference's pixels [3][H][W] (normalised) as patches
            let rp = read_f32(&format!("{r}.pixels.f32"));
            let pp = c_patch(&rp, &pl, v.cfg.patch);
            let worst = px.iter().zip(&pp).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let mean = px.iter().zip(&pp).map(|(a, b)| (a - b).abs() as f64).sum::<f64>() / px.len() as f64;
            let want = read_f32(&format!("{r}.rows.f32"));
            assert_eq!(want.len(), rows.len());
            let tower = v.run(&gpu, &arena, &pl, &pp).unwrap();
            for (what, got) in [("the reference's pixels", &tower), ("our pixels", &rows[..].to_vec())] {
                let (cos, rel) = stats(got, &want);
                let per: Vec<f64> = got.chunks(out).zip(want.chunks(out)).map(|(a, b)| stats(a, b).0).collect();
                let least = per.iter().cloned().fold(1f64, f64::min);
                let avg = per.iter().sum::<f64>() / per.len() as f64;
                eprintln!("[{p}, {what}: rows cosine {cos:.6}, relative error {rel:.5}; per unit least {least:.6}, mean {avg:.6}]");
            }
            eprintln!("[{p}: pixels against the reference's (normalised): worst {worst:.5}, mean {mean:.6}]");
        }
    }

    /// [3][H][W] normalised pixels -> [n][3 p p] patches in reading order
    fn c_patch(img: &[f32], pl: &Plan, p: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(img.len());
        for k in 0..pl.n() {
            let (py, px) = (k / pl.gw, k % pl.gw);
            for ch in 0..3 {
                for y in 0..p {
                    for x in 0..p {
                        out.push(img[(ch * pl.h + py * p + y) * pl.w + px * p + x]);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn the_largest_picture_fits_the_engines_arena() {
        let c = cfg();
        // 55 x 55 units, 110 x 110 patches: about 0.9 GiB, inside the 1.1 GiB arena of 2,048-row prompt passes
        let n = plan(1540, 1540, &c, 1540).n();
        assert_eq!(n, 12100);
        assert!(work_bytes(&c, n) < 1000 << 20, "{} MiB", work_bytes(&c, n) >> 20);
    }
}
