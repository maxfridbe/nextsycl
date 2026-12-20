//! The vision tower (the model's `mmproj` GGUF: `clip.projector_type muse-glimmer-1.5`, Meta's projector) on the host side:
//! a picture's size, its patches and learned positions, the tower's window order, its place in a prompt, and the pictures
//! a server has handed in. The tower itself runs in the engine (`vit.rs`). After llama.cpp's mtmd (tools/mtmd/models/
//! muse-glimmer.cpp, the muse_glimmer preprocessor and inputs) and transformers' MuseGlimmer processor:
//!
//! ```text
//!   the picture resized (Lanczos, PIL's) to the 28-pixel grid nearest its shape within the token budget, a stretch
//!   patches 14 x 14 (one picture: both temporal kernels summed), raster order, + the learned positions (32 x 32, bilinear
//!     to the patch grid, half-pixel centres)
//!   rows regrouped into windows of 32 x 32 patches; pre layer norm
//!   50 blocks of 1536: layer norm -> q, k, v (bias) -> 2D rotary positions (heads of 96: the first 48 features turn by
//!     the patch's column + 1, the next 48 by its row + 1, adjacent pairs, base 10000) -> attention (16 heads) inside
//!     each window, over the whole picture every 4th block and the last -> out (bias) -> residual; layer norm -> GELU
//!     (erf) MLP of 8960 (biases) -> residual                                                        (eps 1e-5)
//!   post layer norm, raster order again; each 2 x 2 unit's 4 rows as one row of 6144 (feature-major: c x 4 + s)
//!   -> 4096 -> GELU -> 4096 -> GELU -> 6656 (no biases): the language model's input rows
//! ```
//!
//! A picture is `<|image_start|>`, a span of positions (a merged unit each, reading order), `<|image_end|>` - the
//! positions plain text positions to the language model (its rotary positions are 1-D). The span's ids are this engine's
//! own (`IMG_BIT` set, past the vocabulary): the picture's key and the position in its span. The same picture gives the
//! same ids, so a prompt cache keyed by ids stays right.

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
    /// the learned positions' grid side, which is also the attention windows' side
    pub grid: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// the most positions a picture takes
    pub max_tokens: usize,
    /// 1.0's projector reads the learned positions with rows and columns swapped (1.5: row-major)
    pub swap: bool,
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
    pub fn span(&self) -> usize {
        self.lh * self.lw
    }
    /// patches
    pub fn n(&self) -> usize {
        self.gh * self.gw
    }
}

/// transformers' get_aspect_ratio_preserving_size (llama.cpp's muse_glimmer_grid_size): the units (`unit` pixels a side)
/// of a picture's shape, scaled down to `max_tokens` units, the floor / ceiling pair of each side closest to its aspect
/// (more units on a tie); pixels
pub fn grid_size(img_w: u32, img_h: u32, unit: usize, max_tokens: usize) -> (usize, usize) {
    let mut nph = img_h as f64 / unit as f64;
    let mut npw = img_w as f64 / unit as f64;
    let ratio = if nph > 0.0 { npw / nph } else { 1.0 };
    if nph * npw > max_tokens as f64 {
        nph = (max_tokens as f64 / ratio).sqrt();
        npw = nph * ratio;
    }
    let hs = [nph.floor() as i64, nph.ceil() as i64];
    let ws = [npw.floor() as i64, npw.ceil() as i64];
    let target = img_h as f64 / img_w as f64;
    let (mut bh, mut bw, mut bd) = (-1i64, -1i64, 0f64);
    for &h in &hs {
        for &w in &ws {
            if h < 1 || w < 1 || (h * w) as usize > max_tokens {
                continue;
            }
            let d = (h as f64 / w as f64 - target).abs();
            if bh < 0 || d < bd || (d == bd && h * w > bh * bw) {
                (bh, bw, bd) = (h, w, d);
            }
        }
    }
    if bh < 0 {
        bh = (nph.round() as i64).max(1);
        bw = (npw.round() as i64).max(1);
    }
    (bw as usize * unit, bh as usize * unit)
}

pub fn plan(width: u32, height: u32, c: &Cfg) -> Plan {
    let (w, h) = grid_size(width, height, c.patch * c.merge, c.max_tokens);
    let (gh, gw) = (h / c.patch, w / c.patch);
    Plan { w, h, gh, gw, lh: gh / c.merge, lw: gw / c.merge }
}

/// A picture's tower input: [n][3 * p * p] in raster order (a patch's channels, then its rows, then its columns), the
/// pixels (x / 255 - mean) / std, the picture resized (Lanczos, as PIL) to the plan's size
pub fn patches(pic: &Picture, pl: &Plan, c: &Cfg) -> Vec<f32> {
    let img = pic.rgb();
    let img = if (img.width as usize, img.height as usize) == (pl.w, pl.h) { img } else { img.resize_lanczos(pl.w as u32, pl.h as u32) };
    let p = c.patch;
    let mut out = Vec::with_capacity(pl.n() * 3 * p * p);
    for py in 0..pl.gh {
        for px in 0..pl.gw {
            for ch in 0..3 {
                for y in 0..p {
                    for x in 0..p {
                        let v = img.data[((py * p + y) * pl.w + px * p + x) * 3 + ch] as f32 / 255.0;
                        out.push((v - c.mean[ch]) / c.std[ch]);
                    }
                }
            }
        }
    }
    out
}

/// One axis of ggml's bilinear interpolation (GGML_SCALE_MODE_BILINEAR, half-pixel centres): output i's two inputs and
/// the second's weight
fn axis(n_in: usize, n_out: usize, i: usize) -> (usize, usize, f32) {
    let sf = n_out as f32 / n_in as f32;
    let x = (i as f32 + 0.5) / sf - 0.5;
    let x0 = (x.floor() as i64).clamp(0, n_in as i64 - 1);
    let x1 = (x.floor() as i64 + 1).clamp(0, n_in as i64 - 1);
    let d = (x - x0 as f32).clamp(0.0, 1.0);
    (x0 as usize, x1 as usize, d)
}

/// The learned positions for the plan's patch grid in raster order: [n][dim], the `grid` x `grid` table (row-major: row
/// y, column x) resized bilinearly to the patch grid (1.0's projector: rows and columns swapped)
pub fn positions(table: &[f32], pl: &Plan, c: &Cfg) -> Vec<f32> {
    let (g, d) = (c.grid, c.dim);
    // the table's first axis (columns) to `ow`, its second (rows) to `oh`
    let (ow, oh) = if c.swap { (pl.gh, pl.gw) } else { (pl.gw, pl.gh) };
    let mut out = vec![0f32; pl.n() * d];
    for y in 0..oh {
        let (y0, y1, dy) = axis(g, oh, y);
        for x in 0..ow {
            let (x0, x1, dx) = axis(g, ow, x);
            let w = [(1.0 - dx) * (1.0 - dy), dx * (1.0 - dy), (1.0 - dx) * dy, dx * dy];
            let rows = [y0 * g + x0, y0 * g + x1, y1 * g + x0, y1 * g + x1];
            // (1.0: the resized table's (x, y) is the patch grid's (row, column))
            let k = x + ow * y;
            let o = &mut out[k * d..(k + 1) * d];
            for (wi, r) in w.iter().zip(rows) {
                for (a, b) in o.iter_mut().zip(&table[r * d..(r + 1) * d]) {
                    *a += wi * b;
                }
            }
        }
    }
    out
}

/// The window order: the raster patches grouped into `grid` x `grid` windows (windows in reading order, each one's
/// patches in reading order; edge windows smaller), and each window's length
pub fn windows(pl: &Plan, grid: usize) -> (Vec<i32>, Vec<usize>) {
    let (nwh, nww) = (pl.gh.div_ceil(grid), pl.gw.div_ceil(grid));
    let mut perm = Vec::with_capacity(pl.n());
    let mut lens = Vec::new();
    for wy in 0..nwh {
        for wx in 0..nww {
            let before = perm.len();
            for hh in 0..grid {
                for ww in 0..grid {
                    let (y, x) = (wy * grid + hh, wx * grid + ww);
                    if y < pl.gh && x < pl.gw {
                        perm.push((y * pl.gw + x) as i32);
                    }
                }
            }
            if perm.len() > before {
                lens.push(perm.len() - before);
            }
        }
    }
    (perm, lens)
}

/// The rotary table of the tower's attention in window order: [n][head / 2] (cos, sin) - pair j < head / 4 turns by the
/// patch's column + 1 at base^(-4j / head), the rest by its row + 1 (llama.cpp's build_rope_2d: two NORM rotations of
/// half a head each)
pub fn rotary(pl: &Plan, c: &Cfg, perm: &[i32]) -> Vec<f32> {
    let hd = c.dim / c.heads;
    let (half, q) = (hd / 2, hd / 4);
    let mut cs = vec![0f32; perm.len() * half * 2];
    for (i, &o) in perm.iter().enumerate() {
        let (y, x) = (o as usize / pl.gw, o as usize % pl.gw);
        for j in 0..half {
            let (p, jj) = if j < q { ((x + 1) as f32, j) } else { ((y + 1) as f32, j - q) };
            // ggml's rope: theta = p * base^(-2 jj / n_dims), n_dims = hd / 2, in float32
            let theta = p * 10000f32.powf(-2.0 * jj as f32 / half as f32);
            cs[(i * half + j) * 2] = theta.cos();
            cs[(i * half + j) * 2 + 1] = theta.sin();
        }
    }
    cs
}

/// The pixel shuffle: for each output position (reading order of the 2 x 2 units) its 4 patches (raster indexes), the
/// unit's rows then columns
pub fn units(pl: &Plan, m: usize) -> Vec<i32> {
    let mut v = Vec::with_capacity(pl.n());
    for oy in 0..pl.lh {
        for ox in 0..pl.lw {
            for ry in 0..m {
                for rx in 0..m {
                    v.push(((oy * m + ry) * pl.gw + ox * m + rx) as i32);
                }
            }
        }
    }
    v
}

/// A picture handed in: its plan, its patches until its rows are made, then its rows ([span][out])
pub struct Img {
    pub hash: u64,
    pub plan: Plan,
    pub patches: Mutex<Option<Arc<Vec<f32>>>>,
    pub rows: Mutex<Option<Arc<Vec<f32>>>>,
}

/// The pictures held by key, and their keys oldest first
type Held = (HashMap<u32, Arc<Img>>, Vec<u32>);

/// The tower's file, settings and learned positions, the span's marker tokens, the pictures handed in
pub struct Vision {
    pub file: Gguf,
    pub cfg: Cfg,
    /// the learned positions [grid * grid][dim]
    pub table: Vec<f32>,
    /// `<|image_start|>`, `<|image_end|>`: the real tokens around a span
    pub start: u32,
    pub end: u32,
    /// what a chat template puts in a picture's place (`<|patch|>`): replaced by start, the span, end
    pub marker: String,
    images: Mutex<Held>,
}

/// NS_MG_VISION: the mmproj file (default: an mmproj*.gguf beside the model; 0: none)
pub fn sidecar(model: &Path) -> Option<PathBuf> {
    match std::env::var("NS_MG_VISION") {
        Ok(v) if v == "0" => None,
        Ok(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => {
            let dir = model.parent()?;
            let mut v: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
                .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("mmproj") && n.ends_with(".gguf"))).collect();
            v.sort();
            v.into_iter().next()
        }
    }
}

/// NS_MG_IMAGE_TOKENS: the most positions a picture takes (default 1,024 - llama.cpp's for this tower; transformers'
/// processor allows 4,096; larger pictures are scaled down to fit)
pub fn max_tokens() -> usize {
    std::env::var("NS_MG_IMAGE_TOKENS").ok().and_then(|v| v.parse().ok()).filter(|v| *v >= 4).unwrap_or(1024).min(4096)
}

/// A tensor's values as float32 (F32, F16 or BF16)
pub fn floats(f: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name).ok_or_else(|| Error(format!("the vision file has no {name}")))?;
    let raw = f.read(t).map_err(|e| Error(e.0))?;
    Ok(match t.ty {
        GType::F32 => raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
        GType::BF16 => raw.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect(),
        ty => return Err(Error(format!("{name}: {} (float32 or BF16 expected)", ty.name()))),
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

/// A token's id by its text in the model's vocabulary
fn token_id(model: &Gguf, text: &str) -> Option<u32> {
    model.meta("tokenizer.ggml.tokens")?.as_array()?.iter().position(|t| t.as_str() == Some(text)).map(|i| i as u32)
}

impl Vision {
    /// The tower's file for `model` (its vocabulary names the span's markers); `max_tokens` the most positions a picture
    /// may take here
    pub fn open(path: &Path, model: &Gguf, n_embd: usize, max_tokens: usize) -> Result<Vision> {
        let file = Gguf::open(path).map_err(|e| Error(format!("the vision file {}: {}", path.display(), e.0)))?;
        let swap = match file.meta("clip.vision.projector_type").or_else(|| file.meta("clip.projector_type")).and_then(Value::as_str) {
            Some("muse-glimmer-1.5") => false,
            Some("muse-glimmer") => true,
            x => return Err(Error(format!("{}: not Muse Glimmer's vision tower (projector {x:?})", path.display()))),
        };
        let u = |k: &str| file.meta(k).and_then(Value::as_u64).map(|v| v as usize).ok_or_else(|| Error(format!("the vision file: {k} is missing")));
        let three = |k: &str| -> [f32; 3] {
            file.meta(k).and_then(|v| v.as_array()).map(|a| {
                let v: Vec<f32> = a.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect();
                if v.len() == 3 { [v[0], v[1], v[2]] } else { [0.5; 3] }
            }).unwrap_or([0.5; 3])
        };
        let dim = u("clip.vision.embedding_length")?;
        let table = floats(&file, "v.position_embd.weight")?;
        let grid = ((table.len() / dim) as f64).sqrt() as usize;
        let cfg = Cfg {
            layers: u("clip.vision.block_count")?,
            dim,
            heads: u("clip.vision.attention.head_count")?,
            ff: u("clip.vision.feed_forward_length")?,
            patch: u("clip.vision.patch_size")?,
            merge: u("clip.vision.spatial_merge_size").unwrap_or(2),
            out: u("clip.vision.projection_dim")?,
            eps: file.meta("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-5) as f32,
            grid,
            mean: three("clip.vision.image_mean"),
            std: three("clip.vision.image_std"),
            max_tokens,
            swap,
        };
        let hd = cfg.dim / cfg.heads.max(1);
        if grid * grid * dim != table.len() || cfg.merge != 2 || cfg.out != n_embd || !cfg.dim.is_multiple_of(cfg.heads) || !hd.is_multiple_of(4) {
            return Err(Error(format!("the vision file: a {grid} x {grid} position grid of {dim}, merge {}, rows of {} (the model's {n_embd}), heads of {hd}",
                                     cfg.merge, cfg.out)));
        }
        let start = token_id(model, "<|image_start|>").ok_or("the vocabulary has no <|image_start|>")?;
        let end = token_id(model, "<|image_end|>").ok_or("the vocabulary has no <|image_end|>")?;
        token_id(model, "<|patch|>").ok_or("the vocabulary has no <|patch|>")?;
        Ok(Vision { file, cfg, table, start, end, marker: "<|patch|>".into(), images: Mutex::new((HashMap::new(), Vec::new())) })
    }

    /// A picture's ids (PNG, JPEG or WebP bytes): `<|image_start|>`, its span, `<|image_end|>`; the picture registered
    /// for the passes that read it
    pub fn tokens(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        let pic = Picture::decode(bytes).map_err(Error)?;
        if pic.width == 0 || pic.height == 0 {
            return Err(Error("an empty picture".into()));
        }
        let pl = plan(pic.width, pic.height, &self.cfg);
        let hash = fnv(bytes) ^ ((pic.width as u64) << 32 | pic.height as u64) ^ ((self.cfg.max_tokens as u64) << 48);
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
            .ok_or_else(|| Error("an image span whose picture is no longer held (more than 8 pictures since): send it again".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Cfg {
        Cfg { layers: 50, dim: 1536, heads: 16, ff: 8960, patch: 14, merge: 2, out: 6656, eps: 1e-5, grid: 32, mean: [0.5; 3], std: [0.5; 3], max_tokens: 1024,
              swap: false }
    }

    /// llama.cpp's muse_glimmer_grid_size / transformers' get_aspect_ratio_preserving_size, worked by hand
    #[test]
    fn sizes_as_the_processor() {
        // 896 x 896: 32 x 32 units of 28 = 1024 positions, kept
        assert_eq!(grid_size(896, 896, 28, 1024), (896, 896));
        // small pictures keep their units (rounded to the nearest aspect)
        assert_eq!(grid_size(100, 50, 28, 1024), (112, 56));
        // a 4000 x 3000 photo: scaled to 1024 units (36.95 x 27.71): 36 x 27 has the aspect exactly
        let (w, h) = grid_size(4000, 3000, 28, 1024);
        assert!(w / 28 * (h / 28) <= 1024 && w % 28 == 0 && h % 28 == 0, "{w} x {h}");
        assert_eq!((w, h), (36 * 28, 27 * 28));
        let p = plan(896, 672, &cfg());
        assert_eq!((p.gw, p.gh, p.lw, p.lh, p.span()), (64, 48, 32, 24, 768));
    }

    #[test]
    fn windows_and_units() {
        let p = Plan { w: 0, h: 0, gh: 3, gw: 5, lh: 1, lw: 2 };
        // windows of 2 x 2 over a 5 x 3 grid: (0,0) (0,1) (0,2) then (1,0) ...
        let (perm, lens) = windows(&p, 2);
        assert_eq!(lens, vec![4, 4, 2, 2, 2, 1]);
        assert_eq!(&perm[..6], &[0, 1, 5, 6, 2, 3]);
        assert_eq!(perm.len(), 15);
        let mut s = perm.clone();
        s.sort();
        assert_eq!(s, (0..15).collect::<Vec<i32>>());
        let p = Plan { w: 0, h: 0, gh: 4, gw: 4, lh: 2, lw: 2 };
        assert_eq!(&units(&p, 2)[..8], &[0, 1, 4, 5, 2, 3, 6, 7]);
    }

    #[test]
    fn positions_interpolate_half_pixel() {
        let c = Cfg { dim: 1, grid: 2, ..cfg() };
        // a 2 x 2 table to 4 x 4: the corners keep the table's values, the inner points mix
        let table = [0.0, 1.0, 2.0, 3.0];
        let p = Plan { w: 0, h: 0, gh: 4, gw: 4, lh: 2, lw: 2 };
        let v = positions(&table, &p, &c);
        assert_eq!(v[0], 0.0);
        assert_eq!(v[3], 1.0);
        assert_eq!(v[12], 2.0);
        assert_eq!(v[15], 3.0);
        assert!((v[1] - 0.25).abs() < 1e-6, "{}", v[1]);
        assert!((v[4] - 0.5).abs() < 1e-6, "{}", v[4]);
    }

    #[test]
    fn rotary_halves_turn_by_column_then_row() {
        let c = Cfg { dim: 16, heads: 2, ..cfg() };
        let p = Plan { w: 0, h: 0, gh: 2, gw: 3, lh: 1, lw: 1 };
        // patch 4 = row 1, column 1: the first pair turns by column + 1 = 2, the third pair (first of the second half) by row + 1 = 2
        let cs = rotary(&p, &c, &[4, 0]);
        assert!((cs[1] - 2f32.sin()).abs() < 1e-6);
        assert!((cs[2 * 2 + 1] - 2f32.sin()).abs() < 1e-6);
        // patch 0: column 1, row 1
        assert!((cs[8 + 1] - 1f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn ids_carry_key_and_place() {
        let id = IMG_BIT | (0x2ABCD << POS_BITS) | 4095;
        assert!(is_image(id));
        assert_eq!((key_of(id), pos_of(id)), (0x2ABCD, 4095));
    }
}
