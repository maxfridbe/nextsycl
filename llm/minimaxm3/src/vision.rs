//! The vision tower: MiniMax-M3.1's `mmproj` GGUF (`clip.projector_type minimax_m3`), pictures to the language model's
//! input rows. Host side here (the picture's size and patches as the model's processor makes them, its place in a
//! prompt, the pictures a server has handed in) and the tower's pass on one card (`Vision::rows`), on the shared half
//! GEMMs and the silo's steps (`kernels/llm/minimaxm3/silo/mm3v.h`). As llama.cpp's mtmd reads the file
//! (`clip_graph_minimax_m3`) and the model's processor (image_processor.py, processing_minimax.py) prepares pictures:
//!
//! ```text
//!   picture -> RGB, resized (bicubic, as PIL) to sides multiples of 28 near its own, 3,136 to 451,584 pixels
//!     (smart_resize: 4 to 576 positions), (x / 255 - mean) / std (CLIP's)
//!   -> 14 x 14 patches, a 2 x 2 unit's four in a row, the units in reading order; each patch x the two temporal
//!      kernels summed (the picture is both frames), no bias                                   [n][1280]
//!   -> layer norm (pre_ln), then 32 blocks of 1280 (16 heads of 80, eps 1e-5):
//!      x += out(attention(rope3d(q(ln1 x), k(ln1 x)), v(ln1 x)))     q, k, v, out with biases; over the whole picture
//!      x += down(gelu(up(ln2 x)))                                     5120, biases, GELU (erf)
//!      rope3d: a head's values [t 26 | h 26 | w 26 | 2]: t not turned (one frame), h by the patch's row, w by its
//!      column, each NEOX halves (i with i + 13), base 10000
//!   -> mm.2(gelu(mm.1 x)) per patch (1280 -> 6144 -> 6144), a unit's four rows as one of 24576,
//!      fc2(gelu(fc1 .)) (24576 -> 6144 -> 6144)                                               [n / 4][6144]
//! ```
//!
//! A picture is `]<]start of image[>[`, one position a unit, `]<]end of image[>[` (the processor's expansion of the
//! chat template's `]<]image[>[`); the language model's positions run on through it (1-D RoPE, no M-RoPE). The span's
//! ids are this engine's own (`IMG_BIT` set, past the vocabulary): the picture's key and the position in its span. The
//! same picture gives the same ids, so a prompt cache keyed by ids stays right; the rows are made when a pass first
//! reads the span and kept with the picture.
//!
//! The weights are read from the file a block at a time into the prompt arena of the card the tower runs on (the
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

/// An image span's ids: this bit set, the picture's key (21 bits) above the position in its span (10 bits)
pub const IMG_BIT: u32 = 0x8000_0000;
const POS_BITS: u32 = 10;
const KEY_MASK: u32 = (1 << 21) - 1;
/// pictures kept (their patches, then their rows once made)
const KEEP: usize = 8;
/// the processor's least and largest areas (image_processor.py: smart_resize's min_pixels 4 x 28 x 28, max_pixels 672 x 672)
const MIN_PIXELS: u64 = 4 * 28 * 28;
const MAX_PIXELS: u64 = 672 * 672;
/// the chat template's picture (`image_token`), and the span's ends (processing_minimax.py)
pub const MARKER: &str = "]<]image[>[";
const START: &str = "]<]start of image[>[";
const END: &str = "]<]end of image[>[";
/// a weight read from the file at most this many bytes at a time (the pinned staging)
const STAGE: usize = 32 << 20;
/// the projector's fc1 product taken this many output rows at a time (its matrix is 302 MB as half)
const FC1_ROWS: usize = 1024;
/// requests in flight when a weight is read (a thread each)
const READERS: usize = 8;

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
    pub theta: f64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_pixels: u64,
    pub max_pixels: u64,
}

impl Cfg {
    fn head(&self) -> usize {
        self.dim / self.heads
    }
    /// A rotary section's values: llama.cpp's `axd`, 2 x ((2 x (head / 2) / 3) / 2) - 26 of a head of 80; the t section
    /// first (not turned), then h and w
    pub fn section(&self) -> usize {
        2 * ((2 * (self.head() / 2) / 3) / 2)
    }
}

/// A picture's sizes: the pixels it is resized to, its patch grid, its span's grid (2 x 2 patches a position)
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
    /// the span's positions (merged units)
    pub fn span(&self) -> usize {
        self.lh * self.lw
    }
    /// patches
    pub fn n(&self) -> usize {
        self.gh * self.gw
    }
}

/// image_processor.py's smart_resize: sides multiples of `f`, near the picture's, its area within [min, max] pixels
/// (Python's round: halves to even)
pub fn smart_resize(width: u32, height: u32, f: usize, min: u64, max: u64) -> (usize, usize) {
    let (w, h, fl) = (width as f64, height as f64, f as f64);
    let mut hb = fl.max((h / fl).round_ties_even() * fl);
    let mut wb = fl.max((w / fl).round_ties_even() * fl);
    if hb * wb > max as f64 {
        let beta = (h * w / max as f64).sqrt();
        hb = (h / beta / fl).floor() * fl;
        wb = (w / beta / fl).floor() * fl;
    } else if hb * wb < min as f64 {
        let beta = (min as f64 / (h * w)).sqrt();
        hb = (h * beta / fl).ceil() * fl;
        wb = (w * beta / fl).ceil() * fl;
    }
    // (a side floored to 0 only for an aspect past the processor's limit of 200, which it refuses)
    (wb.max(fl) as usize, hb.max(fl) as usize)
}

pub fn plan(width: u32, height: u32, c: &Cfg) -> Plan {
    let (w, h) = smart_resize(width, height, c.patch * c.merge, c.min_pixels, c.max_pixels);
    let (gh, gw) = (h / c.patch, w / c.patch);
    Plan { w, h, gh, gw, lh: gh / c.merge, lw: gw / c.merge }
}

/// Patch k's place in the grid: the patches go a 2 x 2 unit at a time (the merge takes four rows in a row), the units
/// in reading order (the processor's permute; llama.cpp's spatial merge after the patch product)
pub fn patch_yx(pl: &Plan, m: usize, k: usize) -> (usize, usize) {
    let per = m * m;
    let (u, i) = (k / per, k % per);
    let (uy, ux) = (u / pl.lw, u % pl.lw);
    (uy * m + i / m, ux * m + i % m)
}

/// A picture's tower input: [n][3 * p * p] (a patch's channels, then its rows, then its columns), the pixels
/// (x / 255 - mean) / std, the picture resized (bicubic, as PIL) to the plan's size
pub fn patches(pic: &Picture, pl: &Plan, c: &Cfg) -> Vec<f32> {
    let img = pic.rgb();
    let img = if (img.width as usize, img.height as usize) == (pl.w, pl.h) { img } else { img.resize_bicubic(pl.w as u32, pl.h as u32) };
    let p = c.patch;
    let mut out = Vec::with_capacity(pl.n() * 3 * p * p);
    for k in 0..pl.n() {
        let (py, px) = patch_yx(pl, c.merge, k);
        for ch in 0..3 {
            for y in 0..p {
                for x in 0..p {
                    let v = img.data[((py * p + y) * pl.w + px * p + x) * 3 + ch] as f32 / 255.0;
                    out.push((v - c.mean[ch]) / c.std[ch]);
                }
            }
        }
    }
    out
}

/// The rotary table: [n][2][section / 2] (cos, sin) - section 0 turns by the patch's row, section 1 by its column;
/// value pair i at angle pos x theta^(-2 i / section)
pub fn rotary(pl: &Plan, c: &Cfg) -> Vec<f32> {
    let sec = c.section();
    let half = sec / 2;
    let mut cs = vec![0f32; pl.n() * 2 * half * 2];
    for k in 0..pl.n() {
        let (y, x) = patch_yx(pl, c.merge, k);
        for (s, p) in [y as f64, x as f64].into_iter().enumerate() {
            for i in 0..half {
                let a = p * c.theta.powf(-2.0 * i as f64 / sec as f64);
                let at = ((k * 2 + s) * half + i) * 2;
                cs[at] = a.cos() as f32;
                cs[at + 1] = a.sin() as f32;
            }
        }
    }
    cs
}

/// A picture handed in: its plan, its patches until its rows are made, then its rows ([lh * lw][out])
pub struct Img {
    pub hash: u64,
    pub plan: Plan,
    pub patches: Mutex<Option<Arc<Vec<f32>>>>,
    pub rows: Mutex<Option<Arc<Vec<f32>>>>,
}

/// The pictures held by key, and their keys oldest first
type Held = (HashMap<u32, Arc<Img>>, Vec<u32>);

/// The tower's file and settings, the span's marker tokens, the pictures handed in
pub struct Vision {
    pub file: Gguf,
    pub cfg: Cfg,
    /// the matrices in pinned host memory (NS_MM31_VISION_PIN), else read from the file for each picture
    pinned: Option<Pinned>,
    /// `]<]start of image[>[`, `]<]end of image[>[`: the real tokens around a span
    pub start: u32,
    pub end: u32,
    images: Mutex<Held>,
}

/// NS_MM31_VISION: the mmproj file, when set (unset or 0: no pictures). Named only, never found beside the model: the
/// plain card and the vision card share the model's folder, and only the vision card reads pictures (it sets the file)
pub fn sidecar() -> Option<PathBuf> {
    std::env::var("NS_MM31_VISION").ok().filter(|v| !v.is_empty() && v != "0").map(PathBuf::from)
}

/// NS_MM31_VISION_PIN=1: the tower's matrices kept in pinned host memory from the load (a picture without reading the
/// file); default 0
pub fn pin_setting() -> bool {
    std::env::var("NS_MM31_VISION_PIN").is_ok_and(|v| v == "1")
}

/// The tower's matrices as the file stores them, in pinned host memory (`Vision::pin`): by name, where each starts
pub struct Pinned {
    buf: HostBuf,
    at: HashMap<String, usize>,
}

/// A tensor's values as float32 (F32, F16 or BF16)
pub fn floats(f: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name).ok_or_else(|| e(format!("the vision file has no {name}")))?;
    let raw = f.read(t).map_err(|x| e(x.0))?;
    Ok(match t.ty {
        GType::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        GType::BF16 => raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        GType::F16 => raw.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
        ty => return Err(e(format!("{name}: {} (the vision file's tensors are F32, F16 or BF16)", ty.name()))),
    })
}

pub fn f16_to_f32(h: u16) -> f32 {
    let (s, ex, m) = ((h >> 15) as u32, ((h >> 10) & 0x1F) as u32, (h & 0x3FF) as u32);
    let bits = match (ex, m) {
        (0, 0) => s << 31,
        (0, _) => {
            // subnormal: normalise
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3FF) << 13)
        }
        (31, _) => (s << 31) | 0x7F80_0000 | (m << 13),
        _ => (s << 31) | ((ex + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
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

// ---- the kernels: the shared ones of the kind's library (glm.h) and the silo's (mm3v.h)

type G = *mut c_void;

struct Fns {
    to_f16: unsafe extern "C" fn(G, *const f32, *mut u16, i64) -> c_int,
    gemm_f16: unsafe extern "C" fn(G, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    gemm_batch: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, *mut f32, i64, i64, c_int) -> c_int,
    gemm_batch_nn: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, *mut f32, i64, i64, c_int) -> c_int,
    layer_norm: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    supported: unsafe extern "C" fn(i64, i64, i64) -> c_int,
    bf16_to_f16: unsafe extern "C" fn(G, *mut u16, i64) -> c_int,
    bias_act: unsafe extern "C" fn(G, *mut f32, *const f32, i64, i64, c_int) -> c_int,
    rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, *const f32, *mut f32) -> c_int,
    heads: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *mut f32) -> c_int,
    softmax_rows: unsafe extern "C" fn(G, *mut f32, i64, i64, f32) -> c_int,
}

/// The table, bound once: an error without the silo (pictures need it: NS_SILO=0 turns them off) or a symbol (an
/// older build)
fn fns() -> Result<&'static Fns> {
    static FNS: OnceLock<std::result::Result<Fns, String>> = OnceLock::new();
    FNS.get_or_init(|| {
        let lib = nextsycl_core::api().map_err(|x| x.0)?;
        let silo = nextsycl_core::silo(crate::ARCH).map_err(|x| x.0)?
            .ok_or("pictures need the minimaxm3 silo (dist/silo/libnextsycl-minimaxm3.so; NS_SILO=0 turns it off)")?;
        macro_rules! sym {
            ($from:expr, $name:literal) => {{
                let p = $from.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel libraries (rebuild them: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in glm.h / mm3v.h with the field's signature.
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
            layer_norm: sym!(lib, "ns_layer_norm"),
            add: sym!(lib, "ns_add"),
            supported: sym!(silo, "ns_mm3v_supported"),
            bf16_to_f16: sym!(silo, "ns_mm3v_bf16_to_f16"),
            bias_act: sym!(silo, "ns_mm3v_bias_act"),
            rope: sym!(silo, "ns_mm3v_rope"),
            heads: sym!(silo, "ns_mm3v_heads"),
            softmax_rows: sym!(silo, "ns_mm3v_softmax_rows"),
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

/// The tower's work memory for n patches: the rows through a block (x, the normed rows, q | k | v, the turned keys, the
/// attention's output; 7 x n x dim floats), a block's weights as half, and the projector's rows (n x out floats twice and
/// their half copy) beside fc1's slice
pub fn work_bytes(c: &Cfg, n: usize) -> usize {
    let (d, f, o) = (c.dim, c.ff, c.out);
    let vit = 7 * n * d * 4 + 2 * (4 * d * d + 2 * d * f) + 4 * (8 * d + f) + n * 2 * c.section() * 4 + (64 << 20);
    let proj = 2 * n * o * 4 + n * o * 2 + 2 * (o * o).max(FC1_ROWS * 4 * o) + n / 4 * o * 4 * 2 + n * 4 * 3 * c.patch * c.patch;
    vit.max(proj + n * d * 4) + (32 << 20)
}

impl Vision {
    /// The tower's file for `model` (its vocabulary names the span's tokens), `n_embd` the model's rows
    pub fn open(path: &Path, model: &Gguf, n_embd: usize) -> Result<Vision> {
        let file = Gguf::open(path).map_err(|x| e(format!("the vision file {}: {}", path.display(), x.0)))?;
        if file.meta("clip.projector_type").and_then(Value::as_str) != Some("minimax_m3") {
            return Err(e(format!("{}: not MiniMax-M3's vision tower (clip.projector_type minimax_m3)", path.display())));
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
            merge: u("clip.vision.spatial_merge_size").unwrap_or(2),
            out: u("clip.vision.projection_dim")?,
            eps: file.meta("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            // vision_config.rope_theta (llama.cpp sets it; the file does not carry it)
            theta: 10000.0,
            mean: three("clip.vision.image_mean")?,
            std: three("clip.vision.image_std")?,
            min_pixels: MIN_PIXELS,
            max_pixels: MAX_PIXELS,
        };
        if cfg.merge != 2 || cfg.out != n_embd || cfg.heads == 0 || !cfg.dim.is_multiple_of(cfg.heads) || cfg.section() == 0 || 3 * cfg.section() > cfg.head() {
            return Err(e(format!("the vision file: merge {}, rows of {} (the model's {n_embd}), heads of {}", cfg.merge, cfg.out, cfg.dim / cfg.heads.max(1))));
        }
        // the span: at most 576 positions (10 bits)
        if (cfg.max_pixels / (cfg.patch * cfg.merge).pow(2) as u64) > (1 << POS_BITS) {
            return Err(e("the vision file: pictures of more positions than a span's ids hold"));
        }
        let start = token_id(model, START).ok_or_else(|| e(format!("the vocabulary has no {START}")))?;
        let end = token_id(model, END).ok_or_else(|| e(format!("the vocabulary has no {END}")))?;
        token_id(model, MARKER).ok_or_else(|| e(format!("the vocabulary has no {MARKER}")))?;
        // every tensor the pass reads, with its size, before a picture comes
        let (d, f, o, p) = (cfg.dim, cfg.ff, cfg.out, cfg.patch);
        let mut want: Vec<(String, usize)> = vec![("v.patch_embd.weight".into(), d * 3 * p * p), ("v.patch_embd.weight.1".into(), d * 3 * p * p),
                                                  ("v.pre_ln.weight".into(), d), ("v.pre_ln.bias".into(), d), ("mm.1.weight".into(), o * d), ("mm.1.bias".into(), o),
                                                  ("mm.2.weight".into(), o * o), ("mm.2.bias".into(), o), ("mm.merger.fc1.weight".into(), o * 4 * o),
                                                  ("mm.merger.fc1.bias".into(), o), ("mm.merger.fc2.weight".into(), o * o), ("mm.merger.fc2.bias".into(), o)];
        for l in 0..cfg.layers {
            for (s, n) in [("ln1.weight", d), ("ln1.bias", d), ("ln2.weight", d), ("ln2.bias", d), ("attn_q.weight", d * d), ("attn_q.bias", d), ("attn_k.weight", d * d),
                           ("attn_k.bias", d), ("attn_v.weight", d * d), ("attn_v.bias", d), ("attn_out.weight", d * d), ("attn_out.bias", d), ("ffn_up.weight", f * d),
                           ("ffn_up.bias", f), ("ffn_down.weight", d * f), ("ffn_down.bias", d)] {
                want.push((format!("v.blk.{l}.{s}"), n));
            }
        }
        for (name, n) in want {
            let t = file.tensor(&name).ok_or_else(|| e(format!("the vision file has no {name}")))?;
            let have = t.elements();
            if have != n as u64 || !matches!(t.ty, GType::F32 | GType::F16 | GType::BF16) {
                return Err(e(format!("the vision file: {name} is {have} values of {} ({n} of F32, F16 or BF16 expected)", t.ty.name())));
            }
        }
        Ok(Vision { file, cfg, pinned: None, start, end, images: Mutex::new((HashMap::new(), Vec::new())) })
    }

    /// The matrices a picture's pass reads as half (the blocks' q, k, v, out, up, down and the projector's four), by name
    fn matrices(&self) -> Vec<String> {
        let mut v: Vec<String> = (0..self.cfg.layers)
            .flat_map(|l| ["attn_q", "attn_k", "attn_v", "attn_out", "ffn_up", "ffn_down"].map(|s| format!("v.blk.{l}.{s}.weight")))
            .collect();
        v.extend(["mm.1.weight", "mm.2.weight", "mm.merger.fc1.weight", "mm.merger.fc2.weight"].map(String::from));
        v
    }

    /// The matrices read once into pinned host memory of `gpu`'s context (the card the tower runs on): its bytes. Pictures
    /// then copy them from there (PCIe) instead of reading the file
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
            let file = &self.file;
            let each = dst.len().div_ceil(READERS).next_multiple_of(4096);
            std::thread::scope(|sc| -> Result<()> {
                let hs: Vec<_> = dst.chunks_mut(each).enumerate().map(|(i, ch)| sc.spawn(move || file.read_into(t, (i * each) as u64, ch))).collect();
                for h in hs {
                    h.join().map_err(|_| e("a reader thread panicked"))?.map_err(|x| e(x.0))?;
                }
                Ok(())
            })?;
        }
        self.pinned = Some(Pinned { buf, at });
        Ok(total)
    }

    /// A picture's ids (PNG, JPEG or WebP bytes): `]<]start of image[>[`, its span, `]<]end of image[>[`; the picture
    /// registered for the passes that read it
    pub fn tokens(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        let pic = Picture::decode(bytes).map_err(Error)?;
        if pic.width == 0 || pic.height == 0 {
            return Err(e("an empty picture"));
        }
        let (lo, hi) = (pic.width.min(pic.height) as f64, pic.width.max(pic.height) as f64);
        if hi / lo > 200.0 {
            return Err(e(format!("a picture of {} x {}: its sides' ratio is past 200 (the model's processor refuses it)", pic.width, pic.height)));
        }
        let pl = plan(pic.width, pic.height, &self.cfg);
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
            let px = patches(&pic, &pl, &self.cfg);
            Arc::new(Img { hash, plan: pl, patches: Mutex::new(Some(Arc::new(px))), rows: Mutex::new(None) })
        });
        g.1.retain(|k| *k != key);
        g.1.push(key);
        while g.1.len() > KEEP {
            let old = g.1.remove(0);
            g.0.remove(&old);
        }
        let mut ids = Vec::with_capacity(pl.span() + 2);
        ids.push(self.start);
        ids.extend((0..pl.span()).map(|i| IMG_BIT | (key << POS_BITS) | i as u32));
        ids.push(self.end);
        Ok(ids)
    }

    /// The picture an id of a span names
    pub fn image(&self, id: u32) -> Result<Arc<Img>> {
        self.images.lock().unwrap().0.get(&key_of(id)).cloned()
            .ok_or_else(|| e("an image span whose picture is no longer held (more than 8 pictures since): send it again"))
    }

    /// The pictures among `tokens` whose rows are not made yet
    pub fn pending(&self, tokens: &[u32]) -> Result<Vec<Arc<Img>>> {
        let mut seen = Vec::new();
        let mut out = Vec::new();
        for &t in tokens.iter().filter(|t| is_image(**t)) {
            let key = key_of(t);
            if !seen.contains(&key) {
                seen.push(key);
                let img = self.image(t)?;
                if img.rows.lock().unwrap().is_none() {
                    out.push(img);
                }
            }
        }
        Ok(out)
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
            // a run of one picture's positions, one after another in its span
            let (key, k0) = (key_of(tokens[i]), pos_of(tokens[i]));
            let mut j = i + 1;
            while j < tokens.len() && is_image(tokens[j]) && key_of(tokens[j]) == key && pos_of(tokens[j]) == k0 + (j - i) {
                j += 1;
            }
            let img = self.image(tokens[i])?;
            let rows = img.rows.lock().unwrap().clone().ok_or_else(|| e("a picture's rows not made"))?;
            let (a, b) = (k0 * ne, (k0 + j - i) * ne);
            if b > rows.len() {
                return Err(e(format!("an image position {} past its span of {}", k0 + j - i - 1, rows.len() / ne)));
            }
            x.view(i * ne * 4, (j - i) * ne * 4)?.write(0, f32_bytes(&rows[a..b]))?;
            i = j;
        }
        Ok(())
    }

    /// A picture's input rows [span][out]: the tower over its patches on `gpu`, its work memory from `arena` (the
    /// weights read from the file a block at a time, as half), kept with the picture once made
    pub fn rows(&self, gpu: &Arc<Gpu>, arena: &Arena, img: &Img) -> Result<Arc<Vec<f32>>> {
        if let Some(r) = img.rows.lock().unwrap().as_ref() {
            return Ok(r.clone());
        }
        let k = fns()?;
        let px = img.patches.lock().unwrap().clone().ok_or_else(|| e("a picture without its patches"))?;
        let t0 = Instant::now();
        let (c, pl) = (&self.cfg, img.plan);
        let (n, dim, nh, ff, out) = (pl.n(), c.dim, c.heads, c.ff, c.out);
        let hd = c.head();
        let sec = c.section();
        let kp = 3 * c.patch * c.patch;
        // SAFETY: plain call.
        if unsafe { (k.supported)(hd as i64, sec as i64, sec as i64) } == 0 {
            return Err(e(format!("the vision tower: heads of {hd} with sections of {sec} (the silo's rope does not take them)")));
        }
        let raw = gpu.raw();
        let mk = arena.mark();
        if arena.len() < mk + work_bytes(c, n) {
            return Err(e(format!("a picture of {n} patches needs {} MiB of the prompt arena; {} MiB are free", work_bytes(c, n) >> 20, (arena.len() - mk.min(arena.len())) >> 20)));
        }
        let a = Take { a: arena };
        let t_stage = Instant::now();
        let mut stage = HostBuf::new(gpu, STAGE)?;
        let stage_s = t_stage.elapsed().as_secs_f64();
        let read_s = std::cell::Cell::new(0f64);
        let res = (|| -> Result<Vec<f32>> {
            // a tensor's values [e0, e0 + len) into `dst` (len halves) as half: BF16 turned on the card in place, F16 as it
            // is, F32 through a float scratch and the half conversion
            let mut half_into = |name: &str, e0: usize, len: usize, dst: &DevBuf| -> Result<()> {
                let t = self.file.tensor(name).ok_or_else(|| e(format!("the vision file has no {name}")))?;
                let vb = match t.ty {
                    GType::F32 => 4,
                    _ => 2,
                };
                let pin = self.pinned.as_ref().and_then(|p| p.at.get(name).map(|o| (p, *o)));
                // from pinned memory a piece is the whole range (a copy over PCIe), from the file a stage's worth
                let per = if pin.is_some() { len } else { STAGE / vb };
                let mut at = 0;
                while at < len {
                    let m = per.min(len - at);
                    if let Some((p, o)) = pin {
                        let src = &p.buf.as_slice()[o + (e0 + at) * vb..o + (e0 + at + m) * vb];
                        let d = dst.view(at * 2, m * 2)?;
                        match t.ty {
                            GType::BF16 => {
                                d.write(0, src)?;
                                // SAFETY: m values in place.
                                check(unsafe { (k.bf16_to_f16)(raw, d.ptr().cast(), m as i64) }, "vision bf16 to half")?;
                            }
                            GType::F16 => d.write(0, src)?,
                            _ => {
                                let mm = arena.mark();
                                let tmp = a.f32(m)?;
                                tmp.write(0, src)?;
                                // SAFETY: m floats -> m halves.
                                check(unsafe { (k.to_f16)(raw, tmp.fp(), d.ptr().cast(), m as i64) }, "vision to half")?;
                                gpu.sync()?;
                                arena.rewind(mm);
                            }
                        }
                        at += m;
                        continue;
                    }
                    let buf = &mut stage.as_mut_slice()[..m * vb];
                    // read with READERS requests in flight (one a thread): one request at a time read 0.8 GB/s from the
                    // 4 TB drive, a cold picture 2.1 s of reading
                    let tr = Instant::now();
                    let off = ((e0 + at) * vb) as u64;
                    let each = buf.len().div_ceil(READERS).next_multiple_of(4096);
                    let file = &self.file;
                    std::thread::scope(|sc| -> Result<()> {
                        let hs: Vec<_> = buf.chunks_mut(each).enumerate().map(|(i, ch)| sc.spawn(move || file.read_into(t, off + (i * each) as u64, ch))).collect();
                        for h in hs {
                            h.join().map_err(|_| e("a reader thread panicked"))?.map_err(|x| e(x.0))?;
                        }
                        Ok(())
                    })?;
                    read_s.set(read_s.get() + tr.elapsed().as_secs_f64());
                    let d = dst.view(at * 2, m * 2)?;
                    match t.ty {
                        GType::F32 => {
                            let mm = arena.mark();
                            let tmp = a.f32(m)?;
                            tmp.write(0, buf)?;
                            // SAFETY: m floats -> m halves.
                            check(unsafe { (k.to_f16)(raw, tmp.fp(), d.ptr().cast(), m as i64) }, "vision to half")?;
                            gpu.sync()?;
                            arena.rewind(mm);
                        }
                        GType::BF16 => {
                            d.write(0, buf)?;
                            // SAFETY: m values in place.
                            check(unsafe { (k.bf16_to_f16)(raw, d.ptr().cast(), m as i64) }, "vision bf16 to half")?;
                        }
                        _ => d.write(0, buf)?,
                    }
                    at += m;
                }
                Ok(())
            };
            let float = |name: &str, len: usize| -> Result<DevBuf> {
                let v = floats(&self.file, name)?;
                if v.len() != len {
                    return Err(e(format!("{name}: {} values, {len} expected", v.len())));
                }
                let d = a.f32(len)?;
                d.write(0, f32_bytes(&v))?;
                Ok(d)
            };
            // y [rows, nn] (ldy apart) = x [rows, kk] . w^T, x to half first (w [nn, kk] half)
            let gemm = |x: &DevBuf, rows: usize, kk: usize, w: &DevBuf, nn: usize, y: *mut f32, ldy: usize| -> Result<()> {
                let m = arena.mark();
                let xh = a.bytes(rows * kk * 2)?;
                // SAFETY: x [rows, kk] float32 -> half; y = xh . w^T, rows of ldy floats (callers' views hold them).
                unsafe {
                    check((k.to_f16)(raw, x.fp(), xh.ptr().cast(), (rows * kk) as i64), "vision to half")?;
                    check((k.gemm_f16)(raw, rows as i64, nn as i64, kk as i64, xh.ptr().cast(), kk as i64, w.ptr().cast(), y, ldy as i64, 0), "vision gemm")?;
                }
                arena.rewind(m);
                Ok(())
            };
            let bias_act = |y: &DevBuf, b: &DevBuf, rows: usize, nn: usize, act: i32| -> Result<()> {
                // SAFETY: y [rows, nn], b [nn].
                check(unsafe { (k.bias_act)(raw, y.fp(), b.fp(), rows as i64, nn as i64, act) }, "vision bias")
            };
            let ln = |x: &DevBuf, w: &DevBuf, b: &DevBuf, y: &DevBuf, rows: usize| -> Result<()> {
                // SAFETY: rows of dim floats each.
                check(unsafe { (k.layer_norm)(raw, x.fp(), w.fp(), b.fp(), y.fp(), rows as i64, dim as i64, c.eps) }, "vision norm")
            };
            let add = |y: &DevBuf, x: &DevBuf, len: usize| -> Result<()> {
                // SAFETY: len floats each.
                check(unsafe { (k.add)(raw, y.fp(), x.fp(), len as i64) }, "vision add")
            };
            // the patches: one product with both frames' kernels summed (the same picture in both), no bias; then pre_ln
            let x = a.f32(n * dim)?;
            {
                let m = arena.mark();
                let mut w = floats(&self.file, "v.patch_embd.weight")?;
                for (p, q) in w.iter_mut().zip(floats(&self.file, "v.patch_embd.weight.1")?) {
                    *p += q;
                }
                let wt = a.f32(dim * kp)?;
                wt.write(0, f32_bytes(&w))?;
                let pw = a.bytes(dim * kp * 2)?;
                // SAFETY: dim * kp floats -> halves.
                check(unsafe { (k.to_f16)(raw, wt.fp(), pw.ptr().cast(), (dim * kp) as i64) }, "vision to half")?;
                let xin = a.f32(n * kp)?;
                xin.write(0, f32_bytes(&px))?;
                let h0 = a.f32(n * dim)?;
                gemm(&xin, n, kp, &pw, dim, h0.fp(), dim)?;
                let (pw2, pb2) = (float("v.pre_ln.weight", dim)?, float("v.pre_ln.bias", dim)?);
                ln(&h0, &pw2, &pb2, &x, n)?;
                gpu.sync()?;
                arena.rewind(m);
            }
            let cs = a.f32(n * 2 * sec)?;
            cs.write(0, f32_bytes(&rotary(&pl, c)))?;
            let h = a.f32(n * dim)?;
            let qkv = a.f32(n * 3 * dim)?;
            let kh = a.f32(n * dim)?;
            let att = a.f32(n * dim)?;
            let lm = arena.mark();
            let wbytes = 2 * (4 * dim * dim + 2 * dim * ff) + 4 * (8 * dim + ff) + (8 << 20);
            // what is left for the blocks of rows: the attention's scores (heads x rows x n, and its output rows) and the
            // MLP's (rows x ff, and its half copy)
            let left = arena.len().saturating_sub(lm + wbytes + (16 << 20)).min(512 << 20);
            let rb = (left / (4 * nh * n + 4 * dim)).clamp(1, n);
            let mb = (left / (6 * ff + 2 * dim)).clamp(1, n);
            let scale = 1.0 / (hd as f32).sqrt();
            for l in 0..c.layers {
                arena.rewind(lm);
                let p = |s: &str| format!("v.blk.{l}.{s}");
                let (n1w, n1b) = (float(&p("ln1.weight"), dim)?, float(&p("ln1.bias"), dim)?);
                let (n2w, n2b) = (float(&p("ln2.weight"), dim)?, float(&p("ln2.bias"), dim)?);
                // q | k | v as one matrix [3 dim, dim] and one bias
                let wqkv = a.bytes(3 * dim * dim * 2)?;
                let bqkv = a.f32(3 * dim)?;
                for (i, s) in ["attn_q", "attn_k", "attn_v"].iter().enumerate() {
                    half_into(&p(&format!("{s}.weight")), 0, dim * dim, &wqkv.view(i * dim * dim * 2, dim * dim * 2)?)?;
                    bqkv.view(i * dim * 4, dim * 4)?.write(0, f32_bytes(&floats(&self.file, &p(&format!("{s}.bias")))?))?;
                }
                let wo = a.bytes(dim * dim * 2)?;
                half_into(&p("attn_out.weight"), 0, dim * dim, &wo)?;
                let bo = float(&p("attn_out.bias"), dim)?;
                let wu = a.bytes(ff * dim * 2)?;
                half_into(&p("ffn_up.weight"), 0, ff * dim, &wu)?;
                let bu = float(&p("ffn_up.bias"), ff)?;
                let wd = a.bytes(dim * ff * 2)?;
                half_into(&p("ffn_down.weight"), 0, dim * ff, &wd)?;
                let bd = float(&p("ffn_down.bias"), dim)?;
                ln(&x, &n1w, &n1b, &h, n)?;
                gemm(&h, n, dim, &wqkv, 3 * dim, qkv.fp(), 3 * dim)?;
                bias_act(&qkv, &bqkv, n, 3 * dim, 0)?;
                // SAFETY: qkv [n][3 dim], cs [n][2][sec / 2][2], kh [nh][n][hd].
                check(unsafe { (k.rope)(raw, qkv.fp(), n as i64, nh as i64, hd as i64, sec as i64, sec as i64, cs.fp(), kh.fp()) }, "vision rope")?;
                let bm = arena.mark();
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
                        check((k.gemm_batch_nn)(raw, nh as i64, r as i64, hd as i64, n as i64, sc.fp(), n as i64, (r * n) as i64, qkv.fp().add(2 * dim), (3 * dim) as i64,
                                                hd as i64, ob.fp(), hd as i64, (r * hd) as i64, 0), "vision values")?;
                        check((k.heads)(raw, ob.fp(), nh as i64, r as i64, hd as i64, att.fp().add(r0 * dim)), "vision heads")?;
                    }
                }
                arena.rewind(bm);
                gemm(&att, n, dim, &wo, dim, h.fp(), dim)?;
                bias_act(&h, &bo, n, dim, 0)?;
                add(&x, &h, n * dim)?;
                ln(&x, &n2w, &n2b, &h, n)?;
                let mid = a.f32(mb * ff)?;
                for r0 in (0..n).step_by(mb) {
                    let r = mb.min(n - r0);
                    gemm(&h.view(r0 * dim * 4, r * dim * 4)?, r, dim, &wu, ff, mid.fp(), ff)?;
                    bias_act(&mid, &bu, r, ff, 1)?;
                    let dst = att.view(r0 * dim * 4, r * dim * 4)?;
                    gemm(&mid, r, ff, &wd, dim, dst.fp(), dim)?;
                    bias_act(&dst, &bd, r, dim, 0)?;
                }
                add(&x, &att, n * dim)?;
                gpu.sync()?;
            }
            // the projector: per patch mm.2(gelu(mm.1 x)); a unit's four rows (in a row already) as one of 4 out; then
            // fc2(gelu(fc1 .)), fc1 a slice of its rows at a time
            arena.rewind(lm);
            let u = n / 4;
            let m1 = a.f32(n * out)?;
            {
                let mm = arena.mark();
                let w1 = a.bytes(out * dim * 2)?;
                half_into("mm.1.weight", 0, out * dim, &w1)?;
                let b1 = float("mm.1.bias", out)?;
                gemm(&x, n, dim, &w1, out, m1.fp(), out)?;
                bias_act(&m1, &b1, n, out, 1)?;
                gpu.sync()?;
                arena.rewind(mm);
            }
            let m2 = a.f32(n * out)?;
            {
                let mm = arena.mark();
                let w2 = a.bytes(out * out * 2)?;
                half_into("mm.2.weight", 0, out * out, &w2)?;
                let b2 = float("mm.2.bias", out)?;
                gemm(&m1, n, out, &w2, out, m2.fp(), out)?;
                bias_act(&m2, &b2, n, out, 0)?;
                gpu.sync()?;
                arena.rewind(mm);
            }
            // fc1 into m1's memory (u x out floats: a quarter of it)
            let f1 = m1.view(0, u * out * 4)?;
            {
                let mm = arena.mark();
                let k4 = 4 * out;
                let xh = a.bytes(u * k4 * 2)?;
                // SAFETY: m2 [u][4 out] float32 -> half.
                check(unsafe { (k.to_f16)(raw, m2.fp(), xh.ptr().cast(), (u * k4) as i64) }, "vision to half")?;
                let ws = a.bytes(FC1_ROWS * k4 * 2)?;
                for r0 in (0..out).step_by(FC1_ROWS) {
                    let nr = FC1_ROWS.min(out - r0);
                    half_into("mm.merger.fc1.weight", r0 * k4, nr * k4, &ws)?;
                    // SAFETY: f1's columns r0.. of rows out apart; ws [nr][4 out] half.
                    check(unsafe { (k.gemm_f16)(raw, u as i64, nr as i64, k4 as i64, xh.ptr().cast(), k4 as i64, ws.ptr().cast(), f1.fp().add(r0), out as i64, 0) }, "vision gemm")?;
                    gpu.sync()?;
                }
                let bf1 = float("mm.merger.fc1.bias", out)?;
                bias_act(&f1, &bf1, u, out, 1)?;
                gpu.sync()?;
                arena.rewind(mm);
            }
            let rows = m2.view(0, u * out * 4)?;
            let w3 = a.bytes(out * out * 2)?;
            half_into("mm.merger.fc2.weight", 0, out * out, &w3)?;
            let b3 = float("mm.merger.fc2.bias", out)?;
            gemm(&f1, u, out, &w3, out, rows.fp(), out)?;
            bias_act(&rows, &b3, u, out, 0)?;
            rows.to_f32()
        })();
        arena.rewind(mk);
        let rows = Arc::new(res?);
        if let Some(bad) = rows.iter().position(|v| !v.is_finite()) {
            return Err(e(format!("the vision tower made a value that is not finite (row {}, value {})", bad / out, bad % out)));
        }
        // NS_MM31_VISION_DUMP=PREFIX: the patches and the rows as raw float32 (a check against the reference's)
        if let Ok(pre) = std::env::var("NS_MM31_VISION_DUMP") {
            for (name, v) in [("patches", &px[..]), ("rows", &rows[..])] {
                std::fs::write(format!("{pre}.{name}.f32"), f32_bytes(v)).map_err(|x| e(format!("NS_MM31_VISION_DUMP: {x}")))?;
            }
            eprintln!("[the picture's patches [{n}][{kp}] and rows [{}][{out}] in {pre}.*.f32 (patch grid {} x {}, {} x {} pixels)]", pl.span(), pl.gh, pl.gw, pl.w, pl.h);
        }
        eprintln!("[minimax-m3 vision: a picture of {} x {} patches -> {} x {} positions in {:.2} s on {} (of it {:.2} s reading the file, {:.2} s pinning the stage)]", pl.gh, pl.gw,
                  pl.lh, pl.lw, t0.elapsed().as_secs_f64(), gpu.name, read_s.get(), stage_s);
        *img.rows.lock().unwrap() = Some(rows.clone());
        *img.patches.lock().unwrap() = None;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Cfg {
        Cfg { layers: 32, dim: 1280, heads: 16, ff: 5120, patch: 14, merge: 2, out: 6144, eps: 1e-5, theta: 10000.0, mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
              std: [0.268_629_54, 0.261_302_6, 0.275_777_1], min_pixels: MIN_PIXELS, max_pixels: MAX_PIXELS }
    }

    #[test]
    fn resizes_as_the_processor() {
        // aligned sizes stay; the area is kept within the limits, the sides multiples of 28
        assert_eq!(smart_resize(672, 448, 28, MIN_PIXELS, MAX_PIXELS), (672, 448));
        // 640 / 28 = 22.86 -> 23 x 28 = 644; 480 / 28 = 17.14 -> 17 x 28 = 476
        assert_eq!(smart_resize(640, 480, 28, MIN_PIXELS, MAX_PIXELS), (644, 476));
        // too large: shrunk to fit 576 positions
        let (w, h) = smart_resize(4000, 3000, 28, MIN_PIXELS, MAX_PIXELS);
        assert!(w as u64 * h as u64 <= MAX_PIXELS && w % 28 == 0 && h % 28 == 0, "{w} x {h}");
        assert_eq!((w, h), (756, 560));
        // too small: grown to 4 positions at least
        assert_eq!(smart_resize(20, 20, 28, MIN_PIXELS, MAX_PIXELS), (56, 56));
        // halves round to even, as Python's round: 42 / 28 = 1.5 -> 2, 70 / 28 = 2.5 -> 2
        assert_eq!(smart_resize(42, 70, 28, MIN_PIXELS, MAX_PIXELS), (56, 56));
        let p = plan(672, 448, &cfg());
        assert_eq!((p.gh, p.gw, p.lh, p.lw, p.span(), p.n()), (32, 48, 16, 24, 384, 1536));
        assert!(plan(5000, 5000, &cfg()).span() <= 576);
    }

    #[test]
    fn patches_go_a_unit_at_a_time() {
        let p = Plan { w: 112, h: 56, gh: 4, gw: 8, lh: 2, lw: 4 };
        let yx: Vec<(usize, usize)> = (0..8).map(|k| patch_yx(&p, 2, k)).collect();
        assert_eq!(yx, vec![(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
        assert_eq!(patch_yx(&p, 2, 16), (2, 0));
    }

    #[test]
    fn rotary_sections_are_llama_cpps() {
        let c = cfg();
        // heads of 80: sections of 26 (t, h, w) and 2 left over
        assert_eq!(c.section(), 26);
        let p = Plan { w: 56, h: 56, gh: 4, gw: 4, lh: 2, lw: 2 };
        let cs = rotary(&p, &c);
        assert_eq!(cs.len(), 16 * 2 * 13 * 2);
        // patch 3 is (1, 1); patch 4 is (0, 2): its row section turns by 0, its column by 2 (pair 0 at angle 2, pair 1 at
        // 2 x 10000^(-2/26))
        let at = |k: usize, s: usize, i: usize| ((k * 2 + s) * 13 + i) * 2;
        assert_eq!((cs[at(4, 0, 5)], cs[at(4, 0, 5) + 1]), (1.0, 0.0));
        assert!((cs[at(4, 1, 0)] - 2f32.cos()).abs() < 1e-6);
        let a = 2.0 * 10000f64.powf(-2.0 / 26.0);
        assert!((cs[at(4, 1, 1) + 1] - a.sin() as f32).abs() < 1e-6);
        assert!((cs[at(3, 0, 0)] - 1f32.cos()).abs() < 1e-6);
    }

    #[test]
    fn ids_carry_key_and_place() {
        let id = IMG_BIT | (0x1ABCD << POS_BITS) | 575;
        assert!(is_image(id));
        assert_eq!((key_of(id), pos_of(id)), (0x1ABCD, 575));
        assert!(!is_image(200025));
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        // the work memory of the largest picture stays well inside the 1.5 GiB prompt arena
        let n = plan(672, 672, &cfg()).n();
        assert_eq!(n, 2304);
        assert!(work_bytes(&cfg(), n) < 1 << 30, "{} MiB", work_bytes(&cfg(), n) >> 20);
    }

    /// The tower alone on a GPU, when NS_MM31_FILE names the model's first shard (its vocabulary), NS_MM31_VISION_PICS
    /// the pictures (comma-separated) and NS_MM31_VISION the mmproj (NS_MM31_VISION_PIN=1: pinned first): each picture's rows made
    /// twice (cold, then warm: the time to encode), on GPU NS_MM31_VISION_GPU (default 0) in a 1.5 GiB arena as the
    /// engine's; NS_MM31_VISION_REF (comma-separated, one a picture: llama.cpp's image-K.f32 from ns-mtmd-dump) compares
    /// them (cosine and relative error, whole and the worst row)
    #[test]
    fn the_tower_on_a_gpu() {
        let (Ok(model), Ok(pics)) = (std::env::var("NS_MM31_FILE"), std::env::var("NS_MM31_VISION_PICS")) else { return };
        let g = Gguf::open(Path::new(&model)).unwrap();
        let mut v = Vision::open(&sidecar().expect("NS_MM31_VISION: the mmproj file"), &g, 6144).unwrap();
        let gpu0 = Gpu::open(std::env::var("NS_MM31_VISION_GPU").ok().and_then(|s| s.parse().ok()).unwrap_or(0)).unwrap();
        if pin_setting() {
            let t = Instant::now();
            let b = v.pin(&gpu0).unwrap();
            eprintln!("[the tower's matrices pinned: {:.2} GiB in {:.2} s]", b as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f64());
        }
        let gpu = gpu0;
        let arena = Arena::new(&gpu, crate::plan::arena_bytes(4096)).unwrap();
        let refs: Vec<String> = std::env::var("NS_MM31_VISION_REF").map(|s| s.split(',').map(str::to_string).collect()).unwrap_or_default();
        for (k, p) in pics.split(',').enumerate() {
            let bytes = std::fs::read(p).unwrap();
            let ids = v.tokens(&bytes).unwrap();
            let img = v.image(ids[1]).unwrap();
            let px = img.patches.lock().unwrap().clone().unwrap();
            let t0 = Instant::now();
            let rows = v.rows(&gpu, &arena, &img).unwrap();
            let cold = t0.elapsed().as_secs_f64();
            *img.rows.lock().unwrap() = None;
            *img.patches.lock().unwrap() = Some(px);
            let t1 = Instant::now();
            let again = v.rows(&gpu, &arena, &img).unwrap();
            let warm = t1.elapsed().as_secs_f64();
            assert_eq!(rows, again, "the same picture gave other rows");
            eprintln!("[{p}: {} x {} pixels, {} positions; rows in {cold:.3} s cold, {warm:.3} s warm; arena peak {} MiB]", img.plan.w, img.plan.h, img.plan.span(),
                      arena.peak.load(std::sync::atomic::Ordering::Relaxed) >> 20);
            if let Some(r) = refs.get(k) {
                let raw = std::fs::read(r).unwrap();
                let want: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                assert_eq!(want.len(), rows.len(), "{r}: {} values, ours {}", want.len(), rows.len());
                let stats = |a: &[f32], b: &[f32]| {
                    let (mut ab, mut aa, mut bb, mut dd) = (0f64, 0f64, 0f64, 0f64);
                    for (x, y) in a.iter().zip(b) {
                        let (x, y) = (*x as f64, *y as f64);
                        ab += x * y;
                        aa += x * x;
                        bb += y * y;
                        dd += (x - y) * (x - y);
                    }
                    (ab / (aa.sqrt() * bb.sqrt()), (dd / bb).sqrt())
                };
                let (cos, rel) = stats(&rows, &want);
                let worst = rows.chunks(6144).zip(want.chunks(6144)).map(|(a, b)| stats(a, b)).fold((1f64, 0f64), |m, s| (m.0.min(s.0), m.1.max(s.1)));
                eprintln!("[{p} against {r}: cosine {cos:.6}, relative error {rel:.5}; the worst row: cosine {:.6}, relative error {:.5}]", worst.0, worst.1);
            }
        }
    }
}
