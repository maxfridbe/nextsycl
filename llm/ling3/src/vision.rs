//! Ling-3.3's pictures (Xylolabs' `mmproj-Ling-3.3-flash-F16.gguf`: `clip.projector_type ling3vl`) on the host side: a
//! picture's size, patches and positions as llama.cpp-xylo's mtmd makes them (the released processor's limits and resize
//! order), its place in a prompt, its cells' M-RoPE positions, and the pictures a server has handed in. The tower runs on
//! the first card (`vit.rs`):
//!
//! ```text
//!   patches 16 x 16 (two frames of the same picture: the two temporal kernels summed), a 2 x 2 unit's four in a row
//!   + the learned positions (a 48 x 48 grid, bilinear to the picture's, corners aligned)
//!   27 blocks of 1152: layer norm -> q, k, v (bias) -> 2D rotary positions (heads of 72: 18 frequencies of the patch's
//!     row, 18 of its column, NEOX halves; base 10000) -> attention over the whole picture (16 heads) -> out (bias) ->
//!     residual; layer norm -> GELU MLP of 4304 (tanh form, biases) -> residual                       (eps 1e-6)
//!   merger: layer norm a patch (mm.input_norm) -> a unit's 4 patches into one row of 4608 -> mm.0 to 4096 -> GELU (erf)
//!     -> mm.2 to 4096 (the trunk's width)
//! ```
//!
//! Qwen3-VL's tower without its deepstack, the merger's projection at the top level (mtmd's ling3vl.cpp). A picture is
//! `<|vision_start|>`, a span of cells (a merged unit each, in reading order: the tower's rows), `<|vision_end|>` and a
//! newline (the processor's one newline after each picture). Its cells' positions are Ling-VL's, not Qwen-VL's: all of a
//! picture takes ONE temporal position (the place its first cell would have as text), its rows and columns centred on it
//! (h = t + row - (rows - 1) / 2, w = t + column - (columns - 1) / 2: negative near the start of a prompt), and the text
//! after it goes on from t + 1 (`rope_of`; llama.cpp-xylo's MTMD_POS_TYPE_LING3VL, its test table taken from the original
//! code's get_rope_index). The span's ids are this engine's own (`IMG_BIT` set, past the vocabulary): the picture's key and
//! the position in its span; the same picture gives the same ids, so a prompt cache keyed by ids stays right.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use nextsycl_diffusion::Picture;
use nextsycl_gguf::{GType, Gguf, Value};
use nextsycl_llm::{Error, Result};

/// An image span's ids: this bit set, the picture's key (18 bits) above the position in its span (13 bits)
pub const IMG_BIT: u32 = 0x8000_0000;
const POS_BITS: u32 = 13;
const KEY_MASK: u32 = (1 << 18) - 1;
/// pictures kept (their patches, then their rows once made)
const KEEP: usize = 8;

pub fn is_image(id: u32) -> bool {
    id & IMG_BIT != 0
}
pub fn key_of(id: u32) -> u32 {
    (id >> POS_BITS) & KEY_MASK
}
pub fn pos_of(id: u32) -> usize {
    (id & ((1 << POS_BITS) - 1)) as usize
}

/// The tower's settings (the mmproj file's metadata; the processor's limits)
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
    /// the learned positions' grid side
    pub grid: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_pixels: u64,
    pub max_pixels: u64,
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

/// The released processor's resize (mtmd's ling3vl target_size: Qwen3-VL's smart_resize in doubles, round half to even):
/// sides multiples of `f`, near the picture's, the area within [min, max] pixels; at most 200 : 1
pub fn smart_resize(width: u32, height: u32, f: usize, min: u64, max: u64) -> Result<(usize, usize)> {
    if width.max(height) as u64 > 200 * width.min(height) as u64 {
        return Err(Error(format!("a picture of {width} x {height}: Ling's processor takes at most 200 : 1")));
    }
    let (w, h, fl) = (width as f64, height as f64, f as f64);
    let mut hb = (h / fl).round_ties_even() * fl;
    let mut wb = (w / fl).round_ties_even() * fl;
    if hb * wb > max as f64 {
        let beta = (h * w / max as f64).sqrt();
        hb = (h / beta / fl).floor() * fl;
        wb = (w / beta / fl).floor() * fl;
    } else if hb * wb < min as f64 {
        let beta = (min as f64 / (h * w)).sqrt();
        hb = (h * beta / fl).ceil() * fl;
        wb = (w * beta / fl).ceil() * fl;
    }
    Ok((wb.max(fl) as usize, hb.max(fl) as usize))
}

pub fn plan(width: u32, height: u32, c: &Cfg) -> Result<Plan> {
    let (w, h) = smart_resize(width, height, c.patch * c.merge, c.min_pixels, c.max_pixels)?;
    let (gh, gw) = (h / c.patch, w / c.patch);
    Ok(Plan { w, h, gh, gw, lh: gh / c.merge, lw: gw / c.merge })
}

/// Patch k's place in the grid: the patches go a 2 x 2 unit at a time (the merger takes four rows in a row), the
/// units in reading order
pub fn patch_yx(pl: &Plan, m: usize, k: usize) -> (usize, usize) {
    let per = m * m;
    let (u, i) = (k / per, k % per);
    let (uy, ux) = (u / pl.lw, u % pl.lw);
    (uy * m + i / m, ux * m + i % m)
}

/// A picture's tower input: [n][3 * p * p] (a patch's channels, then its rows, then its columns), the pixels
/// (x / 255 - mean) / std, the picture resized (bicubic, as PIL) to the plan's size when it is not that size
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

/// The learned positions for the plan's grid in patch order: [n][dim], each the bilinear mix (corners aligned) of the
/// four nearest of the `grid` x `grid` table
pub fn positions(table: &[f32], pl: &Plan, c: &Cfg) -> Vec<f32> {
    let (g, d) = (c.grid, c.dim);
    let idx = |n: usize, i: usize| if n <= 1 { 0.0 } else { i as f64 * (g - 1) as f64 / (n - 1) as f64 };
    let mut out = vec![0f32; pl.n() * d];
    for k in 0..pl.n() {
        let (y, x) = patch_yx(pl, c.merge, k);
        let (fy, fx) = (idx(pl.gh, y), idx(pl.gw, x));
        let (y0, x0) = (fy.floor() as usize, fx.floor() as usize);
        let (y1, x1) = ((y0 + 1).min(g - 1), (x0 + 1).min(g - 1));
        let (dy, dx) = ((fy - y0 as f64) as f32, (fx - x0 as f64) as f32);
        let w = [(1.0 - dy) * (1.0 - dx), (1.0 - dy) * dx, dy * (1.0 - dx), dy * dx];
        let rows = [y0 * g + x0, y0 * g + x1, y1 * g + x0, y1 * g + x1];
        let o = &mut out[k * d..(k + 1) * d];
        for (wi, r) in w.iter().zip(rows) {
            for (a, b) in o.iter_mut().zip(&table[r * d..(r + 1) * d]) {
                *a += wi * b;
            }
        }
    }
    out
}

/// The rotary table of the tower's attention: [n][head / 2] (cos, sin) - the first quarter of a head's frequencies turn
/// by the patch's row, the second by its column (base 10000)
pub fn rotary(pl: &Plan, c: &Cfg) -> Vec<f32> {
    let half = c.dim / c.heads / 2;
    let q = half / 2;
    let mut cs = vec![0f32; pl.n() * half * 2];
    for k in 0..pl.n() {
        let (y, x) = patch_yx(pl, c.merge, k);
        for i in 0..half {
            let (p, j) = if i < q { (y as f64, i) } else { (x as f64, i - q) };
            let a = p / 10000f64.powf(2.0 * j as f64 / half as f64);
            cs[(k * half + i) * 2] = a.cos() as f32;
            cs[(k * half + i) * 2 + 1] = a.sin() as f32;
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

/// The tower's file, settings and learned positions, the span's marker tokens, the trunk's M-RoPE sections, the
/// pictures handed in
pub struct Vision {
    pub file: Gguf,
    pub cfg: Cfg,
    /// the learned positions [grid * grid][dim]
    pub table: Vec<f32>,
    /// `<|vision_start|>`, `<|vision_end|>` and the newline after a picture: the real tokens around a span
    pub start: u32,
    pub end: u32,
    pub nl: u32,
    /// what a chat template puts in a picture's place (`<|image_pad|>`): replaced by start, the span, end, newline
    pub marker: String,
    /// the trunk's rotated pairs that turn by h or w (h + w of `rope.dimension_sections`; the rest by t)
    pub sec_hw: usize,
    images: Mutex<Held>,
}

/// NS_L3_VISION: the mmproj file (default: an mmproj*.gguf beside the model; 0: none)
pub fn sidecar(model: &Path) -> Option<PathBuf> {
    match std::env::var("NS_L3_VISION") {
        Ok(v) if v == "0" => None,
        Ok(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            let dir = model.parent()?;
            let mut v: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| {
                p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf"))
            }).collect();
            // F16 before BF16 / F32 (the order the names sort in)
            v.sort();
            v.into_iter().next()
        }
    }
}

/// A tensor's values as float32 (F32, F16 or BF16)
pub fn floats(f: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name).ok_or_else(|| Error(format!("the vision file has no {name}")))?;
    let raw = f.read(t).map_err(|e| Error(e.0))?;
    Ok(match t.ty {
        GType::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        GType::BF16 => raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        GType::F16 => raw.chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
        ty => return Err(Error(format!("{name}: {} (the vision file's tensors are F32, F16 or BF16)", ty.name()))),
    })
}

/// A tensor's values as half (F16 as stored; F32 / BF16 rounded)
pub fn halves(f: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = f.tensor(name).ok_or_else(|| Error(format!("the vision file has no {name}")))?;
    if t.ty == GType::F16 {
        return f.read(t).map_err(|e| Error(e.0)).map(|r| r.to_vec());
    }
    Ok(floats(f, name)?.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect())
}

pub fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1F) as u32, (h & 0x3FF) as u32);
    let bits = match (e, m) {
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
        _ => (s << 31) | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// float32 to half (nearest, ties to even; no subnormals kept below 2^-24)
pub fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xFF) as i32 - 127 + 15;
    let m = b & 0x7F_FFFF;
    if e >= 31 {
        return s | 0x7C00 | if (b & 0x7FFF_FFFF) > 0x7F80_0000 { 0x200 } else { 0 };
    }
    if e <= 0 {
        if e < -10 {
            return s;
        }
        let m = m | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1 << (shift - 1);
        let r = m & ((1 << shift) - 1);
        let mut v = (m >> shift) as u16;
        if r > half || (r == half && v & 1 == 1) {
            v += 1;
        }
        return s | v;
    }
    let mut v = ((e as u32) << 10 | (m >> 13)) as u16;
    let r = m & 0x1FFF;
    if r > 0x1000 || (r == 0x1000 && v & 1 == 1) {
        v += 1;
    }
    s | v
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// A token's id by its text in the model's vocabulary
fn token_id(model: &Gguf, text: &str) -> Option<u32> {
    model.meta("tokenizer.ggml.tokens")?.as_array()?.iter().position(|t| t.as_str() == Some(text)).map(|i| i as u32)
}

/// NS_L3_IMAGE_TOKENS: the most positions a picture takes (default 4,096 - the file's image_max_pixels; larger
/// pictures are scaled down to fit)
pub fn max_tokens() -> usize {
    std::env::var("NS_L3_IMAGE_TOKENS").ok().and_then(|v| v.parse().ok()).filter(|v| *v >= 4).unwrap_or(4096).min(1 << POS_BITS)
}

/// The trunk's M-RoPE sections [t, h, w] (`rope.dimension_sections`) as the pairs that turn by h or w: h + w, with h = w
/// and 2 (t + h + w) the rotated width (what llama.cpp-xylo's bailingmoe3 asserts); None for a file without them
pub fn sections_hw(model: &Gguf, n_rot: usize) -> Option<usize> {
    let a = model.arch_meta("rope.dimension_sections")?.as_array()?;
    let at = |i: usize| a.get(i).and_then(|x| x.as_u64()).unwrap_or(0) as usize;
    let (t, h, w, e) = (at(0), at(1), at(2), at(3));
    (h == w && e == 0 && t > 0 && h > 0 && 2 * (t + h + w) == n_rot).then_some(h + w)
}

impl Vision {
    /// The tower's file for `model` (its vocabulary names the span's markers); `max_tokens` the most positions a picture
    /// may take here; `sec_hw` the trunk's pairs turned by h or w
    pub fn open(path: &Path, model: &Gguf, n_embd: usize, max_tokens: usize, sec_hw: usize) -> Result<Vision> {
        let file = Gguf::open(path).map_err(|e| Error(format!("the vision file {}: {}", path.display(), e.0)))?;
        if file.meta("clip.projector_type").and_then(Value::as_str) != Some("ling3vl") {
            return Err(Error(format!("{}: not Ling-3's vision tower (clip.projector_type ling3vl)", path.display())));
        }
        let u = |k: &str| file.meta(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| Error(format!("the vision file: {k} is missing")));
        let three = |k: &str| -> Result<[f32; 3]> {
            let v: Vec<f32> = file.meta(k).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect()).unwrap_or_default();
            if v.len() == 3 { Ok([v[0], v[1], v[2]]) } else { Err(Error(format!("the vision file: {k} is not three values"))) }
        };
        let (patch, merge) = (u("clip.vision.patch_size")?, u("clip.vision.spatial_merge_size").unwrap_or(2));
        let unit = (patch * merge * patch * merge) as u64;
        let dim = u("clip.vision.embedding_length")?;
        let table = floats(&file, "v.position_embd.weight")?;
        let grid = ((table.len() / dim) as f64).sqrt() as usize;
        // the processor's limits from the file (mtmd: image_min_pixels / image_max_pixels), the most no more than max_tokens positions
        let file_max = file.meta("clip.vision.image_max_pixels").and_then(Value::as_u64).unwrap_or(4096 * unit);
        let cfg = Cfg {
            layers: u("clip.vision.block_count")?,
            dim,
            heads: u("clip.vision.attention.head_count")?,
            ff: u("clip.vision.feed_forward_length")?,
            patch,
            merge,
            out: u("clip.vision.projection_dim")?,
            eps: file.meta("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            grid,
            mean: three("clip.vision.image_mean")?,
            std: three("clip.vision.image_std")?,
            min_pixels: file.meta("clip.vision.image_min_pixels").and_then(Value::as_u64).unwrap_or(8 * unit),
            max_pixels: file_max.min(max_tokens as u64 * unit),
        };
        if grid * grid * dim != table.len() || merge != 2 || cfg.out != n_embd || !cfg.dim.is_multiple_of(cfg.heads) || !(cfg.dim / cfg.heads).is_multiple_of(4) {
            return Err(Error(format!("the vision file: a {grid} x {grid} position grid of {dim}, merge {merge}, rows of {} (the model's {n_embd}), heads of {}",
                                     cfg.out, cfg.dim / cfg.heads.max(1))));
        }
        for t in ["mm.input_norm.weight", "mm.input_norm.bias", "mm.0.weight", "mm.0.bias", "mm.2.weight", "mm.2.bias", "v.patch_embd.weight", "v.patch_embd.bias"] {
            if file.tensor(t).is_none() {
                return Err(Error(format!("the vision file has no {t}")));
            }
        }
        let start = token_id(model, "<|vision_start|>").ok_or("the vocabulary has no <|vision_start|>")?;
        let end = token_id(model, "<|vision_end|>").ok_or("the vocabulary has no <|vision_end|>")?;
        token_id(model, "<|image_pad|>").ok_or("the vocabulary has no <|image_pad|>")?;
        // the newline: gpt2's byte form of "\n"
        let nl = token_id(model, "\u{010a}").ok_or("the vocabulary has no newline token")?;
        Ok(Vision { file, cfg, table, start, end, nl, marker: "<|image_pad|>".into(), sec_hw, images: Mutex::new((HashMap::new(), Vec::new())) })
    }

    /// A picture's ids (PNG, JPEG or WebP bytes): `<|vision_start|>`, its span, `<|vision_end|>`, the newline; the picture
    /// registered for the passes that read it
    pub fn tokens(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        let pic = Picture::decode(bytes).map_err(Error)?;
        if pic.width == 0 || pic.height == 0 {
            return Err(Error("an empty picture".into()));
        }
        let pl = plan(pic.width, pic.height, &self.cfg)?;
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
        let mut ids = Vec::with_capacity(pl.span() + 3);
        ids.push(self.start);
        ids.extend((0..pl.span()).map(|i| IMG_BIT | (key << POS_BITS) | i as u32));
        ids.push(self.end);
        ids.push(self.nl);
        Ok(ids)
    }

    /// The picture an id of a span names
    pub fn image(&self, id: u32) -> Result<Arc<Img>> {
        self.images.lock().unwrap().0.get(&key_of(id)).cloned()
            .ok_or_else(|| Error("an image span whose picture is no longer held (more than 8 pictures since): send it again".into()))
    }
}

/// A picture's cells in a session: its first cell, its cells, its rows and columns
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub start: usize,
    pub len: usize,
    pub lh: usize,
    pub lw: usize,
}

impl Span {
    pub fn of(start: usize, pl: &Plan) -> Span {
        Span { start, len: pl.span(), lh: pl.lh, lw: pl.lw }
    }
}

/// The M-RoPE position (t, h, w) of a cell, from the session's spans (ascending by first cell): a text cell's one position
/// (all three alike) is its place less what the pictures before it took beyond their one position; a picture's cell has
/// its picture's position (as text would have it there) for t, and its row / column centred on it for h / w
pub fn rope_of(spans: &[Span], cell: usize) -> [i32; 3] {
    let mut shift = 0usize;
    for sp in spans {
        if cell < sp.start {
            break;
        }
        if cell < sp.start + sp.len {
            let k = cell - sp.start;
            let t = (sp.start - shift) as i32;
            return [t, t + (k / sp.lw) as i32 - ((sp.lh as i32 - 1) / 2), t + (k % sp.lw) as i32 - ((sp.lw as i32 - 1) / 2)];
        }
        shift += sp.len - 1;
    }
    let p = (cell - shift) as i32;
    [p, p, p]
}

/// How a pass's rows (cells p0 .. p0 + t) are rotated: at their own consecutive positions from `At` (text only - the
/// text kernels with that start), or each at its own (t, h, w) (`Rows`: [t][3], for the picture kernels)
#[derive(Clone, Debug, PartialEq)]
pub enum RopeAt {
    At(i64),
    Rows(Vec<i32>),
}

impl RopeAt {
    pub fn of(spans: &[Span], p0: usize, t: usize) -> RopeAt {
        if spans.is_empty() {
            return RopeAt::At(p0 as i64);
        }
        let rows: Vec<[i32; 3]> = (p0..p0 + t).map(|c| rope_of(spans, c)).collect();
        let first = rows.first().map_or(0, |r| r[0]);
        if rows.iter().enumerate().all(|(i, r)| r[0] == first + i as i32 && r[1] == r[0] && r[2] == r[0]) {
            RopeAt::At(first as i64)
        } else {
            RopeAt::Rows(rows.iter().flatten().copied().collect())
        }
    }
}

/// The positions of the pools j0 .. j1 (their first cells, kpool apart), [n][3]
pub fn pool_rows(spans: &[Span], j0: usize, j1: usize, kpool: usize) -> Vec<i32> {
    (j0..j1).flat_map(|j| rope_of(spans, j * kpool)).collect()
}

/// The spans' bytes in a checkpoint (4 x u64 each)
pub fn spans_to_bytes(spans: &[Span]) -> Vec<u8> {
    spans.iter().flat_map(|s| [s.start, s.len, s.lh, s.lw]).flat_map(|v| (v as u64).to_le_bytes()).collect()
}

pub fn spans_from_bytes(b: &[u8]) -> Vec<Span> {
    let v: Vec<usize> = b.chunks_exact(8).map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as usize).collect();
    v.chunks_exact(4).map(|c| Span { start: c[0], len: c[1], lh: c[2], lw: c[3] }).collect()
}

/// Which of a row's positions (0 t, 1 h, 2 w) the trunk's rotated pair i turns by (l3v.h: h and w alternate below sec_hw)
pub fn pair_section(i: usize, sec_hw: usize) -> usize {
    if i < sec_hw {
        1 + i % 2
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Cfg {
        Cfg { layers: 27, dim: 1152, heads: 16, ff: 4304, patch: 16, merge: 2, out: 4096, eps: 1e-6, grid: 48, mean: [0.5; 3], std: [0.5; 3],
              min_pixels: 4096, max_pixels: 4096 * 1024 }
    }

    /// The positions of every cell of a picture of nx x ny positions at pos_0, and the word after it, against
    /// llama.cpp-xylo's test_ling3vl_decoder_pos (tests/test-mtmd-impl.cpp: its table from the original code's
    /// get_rope_index) - the first and last cells, the next word's position, the FNV-1a hash over (t, h, w) of all cells
    #[test]
    fn picture_positions_follow_ling_vl() {
        #[allow(clippy::type_complexity)]
        let cases: &[(usize, usize, i32, [i32; 3], [i32; 3], i32, u64)] = &[
            (1, 1, 4, [4, 4, 4], [4, 4, 4], 5, 0xb6b4ba18587abae3),
            (2, 1, 4, [4, 4, 4], [4, 4, 5], 5, 0x3af49fb721d182c2),
            (1, 2, 1000, [1000, 1000, 1000], [1000, 1001, 1000], 1001, 0x6208cf643d162cf4),
            (2, 2, 0, [0, 0, 0], [0, 1, 1], 1, 0x9bc0b37a48891aa7),
            (7, 7, 4, [4, 1, 1], [4, 7, 7], 5, 0xd8a2ed29f5834cb3),
            (8, 8, 0, [0, -3, -3], [0, 4, 4], 1, 0xacbee86422c902e5),
            (32, 1, 4, [4, 4, -11], [4, 4, 20], 5, 0x309e9f1227dae945),
            (1, 32, 1000, [1000, 985, 1000], [1000, 1016, 1000], 1001, 0xdd1c1023aa28eee5),
            (40, 15, 0, [0, -7, -19], [0, 7, 20], 1, 0xbf4353f8cfb965ad),
            (19, 44, 1000, [1000, 979, 991], [1000, 1022, 1009], 1001, 0x26e91c0c7324009d),
            (20, 15, 1000, [1000, 993, 991], [1000, 1007, 1010], 1001, 0x3ff86985c8256c39),
            (23, 11, 4, [4, -1, -7], [4, 9, 15], 5, 0xfa14f173dfaa547d),
            (75, 53, 4, [4, -22, -33], [4, 30, 41], 5, 0x9baf64f23681f0a3),
            (64, 64, 1000, [1000, 969, 969], [1000, 1032, 1032], 1001, 0xb48cdf5fe70e4225),
        ];
        for &(nx, ny, p0, first, last, next, hash) in cases {
            let sp = [Span { start: p0 as usize, len: nx * ny, lh: ny, lw: nx }];
            let cells: Vec<[i32; 3]> = (0..nx * ny).map(|k| rope_of(&sp, p0 as usize + k)).collect();
            let mut h = 14695981039346656037u64;
            for v in cells.iter().flatten() {
                h = (h ^ (*v as u32 as u64)).wrapping_mul(1099511628211);
            }
            assert_eq!((cells[0], cells[nx * ny - 1]), (first, last), "{nx} x {ny} at {p0}");
            assert_eq!(rope_of(&sp, p0 as usize + nx * ny), [next; 3], "{nx} x {ny} at {p0}: the word after it");
            assert_eq!(h, hash, "{nx} x {ny} at {p0}: every cell");
        }
    }

    /// Text before, between and after pictures: a picture takes one position, the text after it goes on from there
    #[test]
    fn text_goes_on_after_one_position() {
        let p = Plan { w: 128, h: 64, gh: 4, gw: 8, lh: 2, lw: 4 };
        let sp = [Span::of(3, &p), Span::of(13, &p)];
        assert_eq!(rope_of(&sp, 2), [2, 2, 2]);
        assert_eq!(rope_of(&sp, 3), [3, 3, 2]);
        assert_eq!(rope_of(&sp, 10), [3, 4, 5]);
        // the newline after the first picture (cells 3..11): one past its position
        assert_eq!(rope_of(&sp, 11), [4, 4, 4]);
        assert_eq!(rope_of(&sp, 12), [5, 5, 5]);
        assert_eq!(rope_of(&sp, 13), [6, 6, 5]);
        assert_eq!(rope_of(&sp, 21), [7, 7, 7]);
        assert_eq!(rope_of(&[], 9), [9, 9, 9]);
        assert_eq!(spans_from_bytes(&spans_to_bytes(&sp)), sp.to_vec());
        // a pass: text-only rows at consecutive positions keep the text kernels (shifted), a picture's need their rows
        assert_eq!(RopeAt::of(&[], 7, 3), RopeAt::At(7));
        assert_eq!(RopeAt::of(&sp, 21, 4), RopeAt::At(7));
        assert_eq!(RopeAt::of(&sp, 0, 3), RopeAt::At(0));
        assert_eq!(RopeAt::of(&sp, 2, 2), RopeAt::Rows(vec![2, 2, 2, 3, 3, 2]));
        assert_eq!(pool_rows(&sp, 0, 3, 4), vec![0, 0, 0, 3, 3, 3, 3, 4, 3]);
    }

    /// The rotated pairs' sections as llama.cpp-xylo's bailingmoe3_mrope_pair places them ([8, 12, 12]: slots 0-7 the
    /// pairs 24-31 by t, slots 8-19 the even pairs by h, slots 20-31 the odd ones by w)
    #[test]
    fn pairs_take_their_sections() {
        let (t, h, w) = (8usize, 12usize, 12usize);
        let pair = |slot: usize| if slot < t { h + w + slot } else if slot < t + h { 2 * (slot - t) } else { 2 * (slot - t - h) + 1 };
        for slot in 0..t + h + w {
            let sec = if slot < t { 0 } else if slot < t + h { 1 } else { 2 };
            assert_eq!(pair_section(pair(slot), h + w), sec, "slot {slot}");
        }
    }

    #[test]
    fn resizes_as_the_processor() {
        // aligned sizes stay; others to the nearest multiples of 32; the area within the limits; at most 200 : 1
        assert_eq!(smart_resize(640, 480, 32, 4096, 4096 * 1024).unwrap(), (640, 480));
        assert_eq!(smart_resize(500, 375, 32, 4096, 4096 * 1024).unwrap(), (512, 384));
        assert_eq!(smart_resize(1024, 320, 32, 4096, 4096 * 1024).unwrap(), (1024, 320));
        assert_eq!(smart_resize(40, 30, 32, 4096, 4096 * 1024).unwrap(), (96, 64));
        let (w, h) = smart_resize(4000, 3000, 32, 4096, 4096 * 1024).unwrap();
        assert!(w * h <= 4096 * 1024 && w % 32 == 0 && h % 32 == 0, "{w} x {h}");
        assert!(smart_resize(4020, 20, 32, 4096, 4096 * 1024).is_err());
        let p = plan(640, 480, &cfg()).unwrap();
        assert_eq!((p.gh, p.gw, p.lh, p.lw, p.span()), (30, 40, 15, 20, 300));
    }

    #[test]
    fn patches_go_a_unit_at_a_time() {
        let p = Plan { w: 128, h: 64, gh: 4, gw: 8, lh: 2, lw: 4 };
        let yx: Vec<(usize, usize)> = (0..8).map(|k| patch_yx(&p, 2, k)).collect();
        assert_eq!(yx, vec![(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
        assert_eq!(patch_yx(&p, 2, 16), (2, 0));
    }

    #[test]
    fn ids_carry_key_and_place() {
        let id = IMG_BIT | (0x2ABCD << POS_BITS) | 4095;
        assert!(is_image(id));
        assert_eq!((key_of(id), pos_of(id)), (0x2ABCD, 4095));
        assert_eq!(f16_to_f32(f32_to_f16(1.5)), 1.5);
        assert_eq!(f32_to_f16(65504.0), 0x7BFF);
    }
}
