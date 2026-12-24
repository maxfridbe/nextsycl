//! MoGe-2 ViT-L (microsoft/moge-2-vitl `model.pt`, its code MIT, its weights CC BY-NC-SA 4.0): Pixal3D's camera
//! estimate (`--opt-fov auto`, inference.py's get_camera_params_wild_moge), from the model's own definition
//! (microsoft/MoGe moge/model/v2.py and its modules):
//!
//! ```text
//!   the prepared picture [0, 1] -> 840 x 840 (bilinear, antialiased: 3600 tokens of 14 px for a square picture),
//!   ImageNet-normalized -> DINOv2 ViT-L/14 (pos-embedding bicubic from 37 x 37, scale (60 + 0.1) / 37; 24 blocks, layer
//!   scales, LayerNorm eps 1e-6) -> blocks 5, 11, 17, 23 normed, each through its 1 x 1 projection, summed (1024 @ 60^2)
//!   -> the neck: 5 levels (1024 @ 60, 256 @ 120, 128 @ 240, 64 @ 480, 32 @ 960), the view plane's uv added at each by a
//!      1 x 1 convolution, residual blocks (ReLU, 3 x 3 replicate-padded convolutions; no norms), up by a 2 x 2
//!      transposed convolution (the last by bilinear x2) and a 3 x 3 convolution
//!   -> the points head and the mask head (the same ConvStack on the neck's levels) -> points (3) and mask (1) at 960^2
//!   points: (x, y) z exp-remapped (xy * z, z); upsampled bilinearly to the picture, sampled nearest at 64 x 64, where the
//!   mask's sigmoid > 0.5: the focal and z shift minimising |f xy / (z + s) - uv| (recover_focal_shift; solved here to
//!   convergence, the reference's Levenberg-Marquardt stops at ftol 1e-3)
//!   the field of view: 2 atan(1 / (2 fx)), fx = focal / 2 * sqrt(1 + a^2) / a (the picture's aspect a)
//! ```
//!
//! The scale head (metric scale) and the normal head are not needed and not loaded.

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::Dt;
use nextsycl_diffusion::Picture;

use crate::w::{File, Keep, Lin};
use crate::Ctx;

const DIM: usize = 1024;
const HEADS: usize = 16;
const HD: usize = 64;
const PATCH: usize = 14;
const BLOCKS: usize = 24;
const TAKE: [usize; 4] = [5, 11, 17, 23];
const POS: usize = 37;
const TOKENS: f64 = 3600.0;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
/// the levels' widths (neck and heads)
const WIDTHS: [usize; 5] = [1024, 256, 128, 64, 32];

struct Block {
    n1: (DevBuf, DevBuf),
    qkv: Lin,
    proj: Lin,
    ls1: DevBuf,
    n2: (DevBuf, DevBuf),
    fc1: Lin,
    fc2: Lin,
    ls2: DevBuf,
}

/// A 3 x 3 (replicate padding) or 1 x 1 convolution, float32 [co, ci k k]
struct Conv {
    w: DevBuf,
    b: DevBuf,
    ci: usize,
    co: usize,
    k: usize,
}

/// A resampler: a 2 x 2 stride-2 transposed convolution (as a product, rows (a, b, co)) or a bilinear x2, then a 3 x 3 convolution
struct Resampler {
    up: Option<Conv>,
    conv: Conv,
}

/// MoGe's ConvStack: per level an input 1 x 1 convolution (none: the input as it is), residual blocks (two 3 x 3
/// convolutions each, ReLU before each), an output 1 x 1 convolution (none: the level as it is), a resampler between levels
struct Stack {
    input: Vec<Option<Conv>>,
    res: Vec<Vec<(Conv, Conv)>>,
    output: Vec<Option<Conv>>,
    resamplers: Vec<Resampler>,
}

pub struct Moge {
    patch: Lin,
    cls: Vec<f32>,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    norm: (DevBuf, DevBuf),
    projections: Vec<Lin>,
    neck: Stack,
    points: Stack,
    mask: Stack,
}

/// The map a run leaves: (points [h w, 3], mask logits [h w]) at 960^2 for the check, and the field of view
pub struct Estimate {
    /// the encoder's summed projections [60^2, 1024], the picture resized [840, 840, 3] in [0, 1]
    pub feat: Vec<f32>,
    pub input: Vec<f32>,
    pub fov: f64,
    pub focal: f64,
    pub shift: f64,
    pub side: usize,
    pub points: Vec<f32>,
    pub mask: Vec<f32>,
}

fn conv(f: &File, gpu: &Arc<Gpu>, p: &str) -> Result<Conv> {
    let (shape, w) = f.host(&format!("{p}.weight"))?;
    if shape.len() != 4 || shape[2] != shape[3] || (shape[2] != 1 && shape[2] != 3) {
        return Err(Error(format!("{}: {p}.weight {shape:?}, not a 1 x 1 or 3 x 3 convolution", f.path())));
    }
    Ok(Conv { w: DevBuf::from_f32(gpu, &w)?, b: DevBuf::from_f32(gpu, &f.vec(&format!("{p}.bias"))?)?, ci: shape[1], co: shape[0], k: shape[2] })
}

/// A 2 x 2 transposed convolution [ci, co, 2, 2] as a product's matrix [4 co, ci] (rows (a, b, co)) and its bias repeated
fn conv_t(f: &File, gpu: &Arc<Gpu>, p: &str) -> Result<Conv> {
    let (shape, w) = f.host(&format!("{p}.weight"))?;
    if shape.len() != 4 || shape[2] != 2 || shape[3] != 2 {
        return Err(Error(format!("{}: {p}.weight {shape:?}, not a 2 x 2 transposed convolution", f.path())));
    }
    let (ci, co) = (shape[0], shape[1]);
    let mut m = vec![0f32; 4 * co * ci];
    for i in 0..ci {
        for o in 0..co {
            for ab in 0..4 {
                m[(ab * co + o) * ci + i] = w[(i * co + o) * 4 + ab];
            }
        }
    }
    let b = f.vec(&format!("{p}.bias"))?;
    let bias: Vec<f32> = (0..4).flat_map(|_| b.iter().copied()).collect();
    Ok(Conv { w: DevBuf::from_f32(gpu, &m)?, b: DevBuf::from_f32(gpu, &bias)?, ci, co: 4 * co, k: 1 })
}

fn stack(f: &File, gpu: &Arc<Gpu>, p: &str, resamplers: &[&str]) -> Result<Stack> {
    let mut s = Stack { input: Vec::new(), res: Vec::new(), output: Vec::new(), resamplers: Vec::new() };
    for l in 0..5 {
        s.input.push(if f.has(&format!("{p}.input_blocks.{l}.weight")) { Some(conv(f, gpu, &format!("{p}.input_blocks.{l}"))?) } else { None });
        let mut blocks = Vec::new();
        while f.has(&format!("{p}.res_blocks.{l}.{}.layers.2.weight", blocks.len())) {
            let q = format!("{p}.res_blocks.{l}.{}.layers", blocks.len());
            blocks.push((conv(f, gpu, &format!("{q}.2"))?, conv(f, gpu, &format!("{q}.5"))?));
        }
        s.res.push(blocks);
        s.output.push(if f.has(&format!("{p}.output_blocks.{l}.weight")) { Some(conv(f, gpu, &format!("{p}.output_blocks.{l}"))?) } else { None });
    }
    for (l, kind) in resamplers.iter().enumerate() {
        s.resamplers.push(match *kind {
            "conv_transpose" => Resampler { up: Some(conv_t(f, gpu, &format!("{p}.resamplers.{l}.0"))?), conv: conv(f, gpu, &format!("{p}.resamplers.{l}.1"))? },
            _ => Resampler { up: None, conv: conv(f, gpu, &format!("{p}.resamplers.{l}.1"))? },
        });
    }
    Ok(s)
}

/// torch's bilinear resize with antialias (align_corners=False; for a downscale each output pixel the triangle-weighted
/// mean of its footprint, PIL's way): [h, w, 3] -> [oh, ow, 3]
pub fn resize_aa(x: &[f32], h: usize, w: usize, oh: usize, ow: usize) -> Vec<f32> {
    let weights = |inn: usize, out: usize| -> Vec<(usize, Vec<f32>)> {
        let scale = inn as f64 / out as f64;
        let support = if scale >= 1.0 { scale } else { 1.0 };
        let inv = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
        (0..out).map(|i| {
            let center = scale * (i as f64 + 0.5);
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(inn as i64) as usize;
            let mut ws: Vec<f64> = (xmin..xmax).map(|j| (1.0 - ((j as f64 - center + 0.5) * inv).abs()).max(0.0)).collect();
            let t: f64 = ws.iter().sum();
            if t > 0.0 {
                ws.iter_mut().for_each(|v| *v /= t);
            }
            (xmin, ws.iter().map(|v| *v as f32).collect())
        }).collect()
    };
    let (wx, wy) = (weights(w, ow), weights(h, oh));
    let mut tmp = vec![0f32; h * ow * 3];
    for y in 0..h {
        for (xo, (x0, ws)) in wx.iter().enumerate() {
            for c in 0..3 {
                tmp[(y * ow + xo) * 3 + c] = ws.iter().enumerate().map(|(k, wv)| wv * x[(y * w + x0 + k) * 3 + c]).sum();
            }
        }
    }
    let mut out = vec![0f32; oh * ow * 3];
    for (yo, (y0, ws)) in wy.iter().enumerate() {
        for xo in 0..ow {
            for c in 0..3 {
                out[(yo * ow + xo) * 3 + c] = ws.iter().enumerate().map(|(k, wv)| wv * tmp[((y0 + k) * ow + xo) * 3 + c]).sum();
            }
        }
    }
    out
}

/// torch's bicubic interpolate (A = -0.75, align_corners=False, no antialias) of a [m, m, c] map by a scale factor to
/// [oh, ow, c]: the source of output i is (i + 0.5) / scale - 0.5 (the scale given, as DINOv2's interpolate_offset passes it)
pub fn bicubic(x: &[f32], m: usize, c: usize, oh: usize, ow: usize, sy: f64, sx: f64) -> Vec<f32> {
    let cubic = |t: f32| -> [f32; 4] {
        let a = -0.75f32;
        let w1 = |x: f32| ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        let w2 = |x: f32| ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
        [w2(t + 1.0), w1(t), w1(1.0 - t), w2(2.0 - t)]
    };
    let taps = |o: usize, s: f64| -> (i64, [f32; 4]) {
        let src = ((o as f64 + 0.5) / s - 0.5) as f32;
        let f = src.floor();
        (f as i64, cubic(src - f))
    };
    let mut out = vec![0f32; oh * ow * c];
    for yo in 0..oh {
        let (y0, wy) = taps(yo, sy);
        for xo in 0..ow {
            let (x0, wx) = taps(xo, sx);
            for ch in 0..c {
                let mut acc = 0f32;
                for (a, wya) in wy.iter().enumerate() {
                    let yy = (y0 - 1 + a as i64).clamp(0, m as i64 - 1) as usize;
                    let mut row = 0f32;
                    for (b, wxb) in wx.iter().enumerate() {
                        let xx = (x0 - 1 + b as i64).clamp(0, m as i64 - 1) as usize;
                        row += wxb * x[(yy * m + xx) * c + ch];
                    }
                    acc += wya * row;
                }
                out[(yo * ow + xo) * c + ch] = acc;
            }
        }
    }
    out
}

/// normalized_view_plane_uv: [h, w, 2], u from -span_x (w - 1) / w to +, v likewise (span_x = a / sqrt(1 + a^2), span_y = 1 / sqrt(1 + a^2))
pub fn view_uv(w: usize, h: usize, aspect: f64) -> Vec<f32> {
    let sx = aspect / (1.0 + aspect * aspect).sqrt();
    let sy = 1.0 / (1.0 + aspect * aspect).sqrt();
    let lin = |n: usize, span: f64, i: usize| -> f32 {
        let lo = -span * (n as f64 - 1.0) / n as f64;
        if n == 1 { lo as f32 } else { (lo + (2.0 * -lo) * i as f64 / (n as f64 - 1.0)) as f32 }
    };
    let mut out = vec![0f32; h * w * 2];
    for y in 0..h {
        for x in 0..w {
            out[(y * w + x) * 2] = lin(w, sx, x);
            out[(y * w + x) * 2 + 1] = lin(h, sy, y);
        }
    }
    out
}

/// The shift (and focal) minimising sum |f xy / (z + s) - uv|^2 with f in closed form (solve_optimal_focal_shift's
/// problem), solved to convergence: a bracketing search over s where every z + s > 0, then golden-section refinement
pub fn solve_focal_shift(uv: &[[f64; 2]], xyz: &[[f64; 3]]) -> (f64, f64) {
    let cost = |s: f64| -> (f64, f64) {
        let (mut num, mut den) = (0.0, 0.0);
        for (p, q) in xyz.iter().zip(uv) {
            let d = p[2] + s;
            let (u, v) = (p[0] / d, p[1] / d);
            num += u * q[0] + v * q[1];
            den += u * u + v * v;
        }
        let f = num / den.max(1e-30);
        let mut e = 0.0;
        for (p, q) in xyz.iter().zip(uv) {
            let d = p[2] + s;
            e += (f * p[0] / d - q[0]).powi(2) + (f * p[1] / d - q[1]).powi(2);
        }
        (e, f)
    };
    // every depth positive: s = -zmin + e^t, t over a wide log range; the best of a grid, then golden-section between its neighbours
    let zmin = xyz.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
    let scale = xyz.iter().map(|p| p[2].abs()).fold(1.0f64, f64::max);
    let at = |t: f64| -zmin + t.exp();
    let (t0, t1) = ((1e-6 * scale).ln(), (1e4 * scale).ln());
    let n = 600;
    let ts: Vec<f64> = (0..=n).map(|i| t0 + (t1 - t0) * i as f64 / n as f64).collect();
    let best = (0..=n).min_by(|&i, &j| cost(at(ts[i])).0.total_cmp(&cost(at(ts[j])).0)).unwrap_or(0);
    let (mut a, mut b) = (ts[best.saturating_sub(1)], ts[(best + 1).min(n)]);
    let g = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..300 {
        let (c, d) = (b - g * (b - a), a + g * (b - a));
        if cost(at(c)).0 < cost(at(d)).0 { b = d } else { a = c }
        if (b - a).abs() < 1e-14 {
            break;
        }
    }
    let s = at((a + b) / 2.0);
    (s, cost(s).1)
}

/// The field of view (radians), focal and shift of the heads' maps (points [side^2, 3] before the exp remap, mask logits
/// [side^2]) for a w x h picture: at the 64 x 64 nearest pixels of the picture, the maps bilinear from `side`
/// (align_corners=False), the points' z exp-remapped, where the mask's sigmoid is over 0.5 (recover_focal_shift's samples)
pub fn fov_from_maps(points: &[f32], mask: &[f32], side: usize, w: usize, h: usize) -> (f64, f64, f64) {
    let aspect = w as f64 / h as f64;
    let sample = |m: &[f32], c: usize, yy: usize, xx: usize, ch: usize| -> f32 {
        let sy = ((yy as f32 + 0.5) * side as f32 / h as f32 - 0.5).max(0.0);
        let sx = ((xx as f32 + 0.5) * side as f32 / w as f32 - 0.5).max(0.0);
        let (y0, x0) = (sy as usize, sx as usize);
        let (y1, x1) = ((y0 + 1).min(side - 1), (x0 + 1).min(side - 1));
        let (ly, lx) = (sy - y0 as f32, sx - x0 as f32);
        let at = |y: usize, x: usize| m[(y * side + x) * c + ch];
        (1.0 - ly) * ((1.0 - lx) * at(y0, x0) + lx * at(y0, x1)) + ly * ((1.0 - lx) * at(y1, x0) + lx * at(y1, x1))
    };
    let full_uv = view_uv(w, h, aspect);
    let (mut uvs, mut xyz) = (Vec::new(), Vec::new());
    for i in 0..64 {
        let yy = ((i as f32 * (h as f32 / 64.0)).floor() as usize).min(h - 1);
        for j in 0..64 {
            let xx = ((j as f32 * (w as f32 / 64.0)).floor() as usize).min(w - 1);
            if sample(mask, 1, yy, xx, 0) <= 0.0 {
                continue;
            }
            let z = (sample(points, 3, yy, xx, 2) as f64).exp();
            xyz.push([sample(points, 3, yy, xx, 0) as f64 * z, sample(points, 3, yy, xx, 1) as f64 * z, z]);
            uvs.push([full_uv[(yy * w + xx) * 2] as f64, full_uv[(yy * w + xx) * 2 + 1] as f64]);
        }
    }
    let (shift, focal) = if uvs.len() < 2 { (0.0, 1.0) } else { solve_focal_shift(&uvs, &xyz) };
    let fx = focal / 2.0 * (1.0 + aspect * aspect).sqrt() / aspect;
    (2.0 * (1.0 / (2.0 * fx)).atan(), focal, shift)
}

impl Moge {
    pub fn load(f: &File, gpu: &Arc<Gpu>) -> Result<Moge> {
        let pre = if f.has("model.encoder.backbone.cls_token") { "model." } else { "" };
        let e = format!("{pre}encoder");
        let ln = |p: &str| -> Result<(DevBuf, DevBuf)> {
            Ok((DevBuf::from_f32(gpu, &f.vec(&format!("{p}.weight"))?)?, DevBuf::from_f32(gpu, &f.vec(&format!("{p}.bias"))?)?))
        };
        let mut blocks = Vec::new();
        for i in 0..BLOCKS {
            let b = format!("{e}.backbone.blocks.{i}");
            blocks.push(Block {
                n1: ln(&format!("{b}.norm1"))?,
                qkv: Lin::load(f, gpu, &format!("{b}.attn.qkv"), Keep::F32)?,
                proj: Lin::load(f, gpu, &format!("{b}.attn.proj"), Keep::F32)?,
                ls1: DevBuf::from_f32(gpu, &f.vec(&format!("{b}.ls1.gamma"))?)?,
                n2: ln(&format!("{b}.norm2"))?,
                fc1: Lin::load(f, gpu, &format!("{b}.mlp.fc1"), Keep::F32)?,
                fc2: Lin::load(f, gpu, &format!("{b}.mlp.fc2"), Keep::F32)?,
                ls2: DevBuf::from_f32(gpu, &f.vec(&format!("{b}.ls2.gamma"))?)?,
            });
        }
        let pos = f.vec(&format!("{e}.backbone.pos_embed"))?;
        if pos.len() != (1 + POS * POS) * DIM {
            return Err(Error(format!("{}: a position embedding of {} values, not DINOv2 ViT-L/14's 37 x 37", f.path(), pos.len())));
        }
        let rs = ["conv_transpose", "conv_transpose", "conv_transpose", "bilinear"];
        Ok(Moge {
            patch: Lin::load(f, gpu, &format!("{e}.backbone.patch_embed.proj"), Keep::F32)?,
            cls: f.vec(&format!("{e}.backbone.cls_token"))?,
            pos,
            blocks,
            norm: ln(&format!("{e}.backbone.norm"))?,
            projections: (0..4).map(|i| Lin::load(f, gpu, &format!("{e}.output_projections.{i}"), Keep::F32)).collect::<Result<Vec<_>>>()?,
            neck: stack(f, gpu, &format!("{pre}neck"), &rs)?,
            points: stack(f, gpu, &format!("{pre}points_head"), &rs)?,
            mask: stack(f, gpu, &format!("{pre}mask_head"), &rs)?,
        })
    }

    /// x [s s, ci] -> out [s s, co]
    fn conv(&self, cx: &Ctx, c: &Conv, x: *const f32, s: usize, out: *mut f32) -> Result<()> {
        let n = s * s;
        if c.k == 1 {
            return cx.nsd.linear(x.cast(), Dt::F32, n, c.ci, c.w.ptr(), c.co, c.b.ptr(), out.cast(), Dt::F32);
        }
        let kk = c.ci * 9;
        let band = ((96 << 20) / (kk * 4)).min(n);
        let cols = DevBuf::f32(&cx.gpu, band * kk)?;
        let mut r0 = 0;
        while r0 < n {
            let rows = band.min(n - r0);
            cx.k.im2col3(x, s, s, c.ci, r0, rows, 1, cols.fp())?;
            // SAFETY: rows [r0, r0 + rows) of out.
            cx.nsd.linear(cols.ptr(), Dt::F32, rows, kk, c.w.ptr(), c.co, c.b.ptr(), unsafe { out.add(r0 * c.co) }.cast(), Dt::F32)?;
            r0 += rows;
        }
        Ok(())
    }

    /// A ConvStack on its levels' inputs (`ins[l]`: [s_l^2, ci] or none), each level's output (the last level's `out_ch`)
    fn stack(&self, cx: &Ctx, st: &Stack, ins: &[Option<&DevBuf>], base: usize) -> Result<Vec<DevBuf>> {
        let g = &cx.gpu;
        let mut outs = Vec::new();
        let mut x: Option<DevBuf> = None;
        for l in 0..5 {
            let s = base << l;
            let n = s * s;
            let c = WIDTHS[l];
            let feat = match (&st.input[l], ins[l]) {
                (Some(cv), Some(i)) => {
                    let o = DevBuf::f32(g, n * c)?;
                    self.conv(cx, cv, i.fp(), s, o.fp())?;
                    Some(o)
                }
                (None, Some(i)) => {
                    let o = DevBuf::f32(g, n * c)?;
                    cx.k.convert(i.ptr(), Dt::F32, n * c, o.ptr(), Dt::F32)?;
                    Some(o)
                }
                _ => None,
            };
            let h = match (x.take(), feat) {
                (None, Some(f)) => f,
                (Some(h), Some(f)) => {
                    cx.k.add(h.ptr(), Dt::F32, f.ptr(), Dt::F32, n * c)?;
                    h
                }
                (Some(h), None) => h,
                (None, None) => return Err(Error("MoGe-2: a ConvStack level without input".into())),
            };
            for (c1, c2) in &st.res[l] {
                let t = DevBuf::f32(g, n * c)?;
                cx.k.convert(h.ptr(), Dt::F32, n * c, t.ptr(), Dt::F32)?;
                cx.k.relu(t.fp(), n * c)?;
                let u = DevBuf::f32(g, n * c)?;
                self.conv(cx, c1, t.fp(), s, u.fp())?;
                cx.k.relu(u.fp(), n * c)?;
                self.conv(cx, c2, u.fp(), s, t.fp())?;
                cx.k.add(h.ptr(), Dt::F32, t.ptr(), Dt::F32, n * c)?;
            }
            match &st.output[l] {
                Some(oc) => {
                    let o = DevBuf::f32(g, n * oc.co)?;
                    self.conv(cx, oc, h.fp(), s, o.fp())?;
                    outs.push(o);
                }
                None => {
                    let o = DevBuf::f32(g, n * c)?;
                    cx.k.convert(h.ptr(), Dt::F32, n * c, o.ptr(), Dt::F32)?;
                    outs.push(o);
                }
            }
            if l < 4 {
                let r = &st.resamplers[l];
                let up = DevBuf::f32(g, 4 * n * c)?;
                match &r.up {
                    Some(ct) => {
                        let p = DevBuf::f32(g, n * ct.co)?;
                        self.conv(cx, ct, h.fp(), s, p.fp())?;
                        cx.k.space2(p.fp(), s, s, ct.co / 4, up.fp())?;
                        let o = DevBuf::f32(g, 4 * n * r.conv.co)?;
                        self.conv(cx, &r.conv, up.fp(), 2 * s, o.fp())?;
                        x = Some(o);
                    }
                    None => {
                        cx.k.up2(h.fp(), s, s, c, up.fp())?;
                        let o = DevBuf::f32(g, 4 * n * r.conv.co)?;
                        self.conv(cx, &r.conv, up.fp(), 2 * s, o.fp())?;
                        x = Some(o);
                    }
                }
            }
        }
        Ok(outs)
    }

    /// MoGe-2 on a picture (RGB): its field of view, and the maps (points, mask logits) at 960^2 for a square picture
    pub fn estimate(&self, cx: &Ctx, pic: &Picture) -> Result<Estimate> {
        let g = &cx.gpu;
        let rgb = pic.rgb();
        let (w, h) = (rgb.width as usize, rgb.height as usize);
        let aspect = w as f64 / h as f64;
        let (bh, bw) = ((TOKENS / aspect).sqrt().round() as usize, (TOKENS * aspect).sqrt().round() as usize);
        let x01: Vec<f32> = rgb.data.iter().map(|v| *v as f32 / 255.0).collect();
        let x = resize_aa(&x01, h, w, bh * PATCH, bw * PATCH);
        let (ih, iw) = (bh * PATCH, bw * PATCH);
        let p = bh * bw;
        let k = 3 * PATCH * PATCH;
        let mut patches = vec![0f32; p * k];
        for py in 0..bh {
            for px in 0..bw {
                let row = &mut patches[(py * bw + px) * k..(py * bw + px + 1) * k];
                for c in 0..3 {
                    for ky in 0..PATCH {
                        for kx in 0..PATCH {
                            let v = x[((py * PATCH + ky) * iw + px * PATCH + kx) * 3 + c];
                            row[(c * PATCH + ky) * PATCH + kx] = (v - MEAN[c]) / STD[c];
                        }
                    }
                }
            }
        }
        let _ = ih;
        // the tokens: CLS + its position, the patches + the position embedding resized (bicubic, scale (n + 0.1) / 37)
        let t = 1 + p;
        let pe = bicubic(&self.pos[DIM..], POS, DIM, bh, bw, (bh as f64 + 0.1) / POS as f64, (bw as f64 + 0.1) / POS as f64);
        let mut add = Vec::with_capacity(t * DIM);
        add.extend(self.cls.iter().zip(&self.pos[..DIM]).map(|(a, b)| a + b));
        add.extend_from_slice(&pe);
        let hb = DevBuf::from_f32(g, &add)?;
        let pd = DevBuf::from_f32(g, &patches)?;
        let tmp = DevBuf::f32(g, p * DIM)?;
        self.patch.apply(&cx.nsd, &cx.k, &tmp, pd.ptr(), p, tmp.ptr(), Dt::F32)?;
        // SAFETY: rows 1 .. t of hb.
        cx.k.add(unsafe { hb.fp().add(DIM) }.cast(), Dt::F32, tmp.ptr(), Dt::F32, p * DIM)?;
        drop((pd, tmp));
        let (nsd, kk) = (&cx.nsd, &cx.k);
        let hn = DevBuf::f32(g, t * DIM)?;
        let qkv = DevBuf::f32(g, t * 3 * DIM)?;
        let qkvh = DevBuf::new(g, t * 3 * DIM * 2)?;
        let att = DevBuf::new(g, t * DIM * 2)?;
        let attf = DevBuf::f32(g, t * DIM)?;
        let mlp = DevBuf::f32(g, t * 4 * DIM)?;
        let feat = DevBuf::f32(g, p * DIM)?;
        feat.fill(0)?;
        let mut taken = 0;
        for (bi, l) in self.blocks.iter().enumerate() {
            nsd.layer_norm(hb.ptr(), Dt::F32, t, DIM, l.n1.0.ptr(), l.n1.1.ptr(), 1e-6, hn.ptr(), Dt::F32)?;
            l.qkv.apply(nsd, kk, &qkv, hn.ptr(), t, qkv.ptr(), Dt::F32)?;
            kk.convert(qkv.ptr(), Dt::F32, t * 3 * DIM, qkvh.ptr(), Dt::F16)?;
            // SAFETY: k and v columns inside qkvh's rows.
            let (kp, vp) = unsafe { (qkvh.ptr().cast::<u16>().add(DIM).cast(), qkvh.ptr().cast::<u16>().add(2 * DIM).cast()) };
            nsd.attention_qk(qkvh.ptr(), t, 3 * DIM, kp, vp, t, 3 * DIM, Dt::F16, HEADS, HD, att.ptr(), Dt::F16)?;
            kk.convert(att.ptr(), Dt::F16, t * DIM, attf.ptr(), Dt::F32)?;
            l.proj.apply(nsd, kk, &hn, attf.ptr(), t, hn.ptr(), Dt::F32)?;
            kk.gate_add(hb.fp(), t, DIM, hn.ptr(), Dt::F32, l.ls1.fp())?;
            nsd.layer_norm(hb.ptr(), Dt::F32, t, DIM, l.n2.0.ptr(), l.n2.1.ptr(), 1e-6, hn.ptr(), Dt::F32)?;
            l.fc1.apply(nsd, kk, &mlp, hn.ptr(), t, mlp.ptr(), Dt::F32)?;
            nsd.gelu(mlp.ptr(), Dt::F32, t * 4 * DIM, false)?;
            l.fc2.apply(nsd, kk, &hn, mlp.ptr(), t, hn.ptr(), Dt::F32)?;
            kk.gate_add(hb.fp(), t, DIM, hn.ptr(), Dt::F32, l.ls2.fp())?;
            if TAKE.contains(&bi) {
                // the block's output normed (the backbone's final norm), its patch rows through this layer's 1 x 1 projection, summed
                nsd.layer_norm(hb.ptr(), Dt::F32, t, DIM, self.norm.0.ptr(), self.norm.1.ptr(), 1e-6, hn.ptr(), Dt::F32)?;
                // SAFETY: the patch rows of hn (after CLS).
                self.projections[taken].apply(nsd, kk, &attf, unsafe { hn.fp().add(DIM) }.cast(), p, attf.ptr(), Dt::F32)?;
                kk.add(feat.ptr(), Dt::F32, attf.ptr(), Dt::F32, p * DIM)?;
                taken += 1;
            }
        }
        drop((hb, hn, qkv, qkvh, att, attf, mlp));
        if bh != bw {
            return Err(Error("MoGe-2: a square picture expected (Pixal3D's prepared picture is)".into()));
        }
        // the neck's inputs: level 0 the features with the view plane's uv, the others the uv alone
        let mut ins: Vec<DevBuf> = Vec::new();
        for l in 0..5 {
            let s = bh << l;
            let uv = view_uv(s, s, aspect);
            if l == 0 {
                let f = feat.to_f32()?;
                let mut v = Vec::with_capacity(s * s * (DIM + 2));
                for i in 0..s * s {
                    v.extend_from_slice(&f[i * DIM..(i + 1) * DIM]);
                    v.extend_from_slice(&uv[i * 2..i * 2 + 2]);
                }
                ins.push(DevBuf::from_f32(g, &v)?);
            } else {
                ins.push(DevBuf::from_f32(g, &uv)?);
            }
        }
        let feat_host = feat.to_f32()?;
        drop(feat);
        let neck = self.stack(cx, &self.neck, &ins.iter().map(Some).collect::<Vec<_>>(), bh)?;
        drop(ins);
        let nk: Vec<Option<&DevBuf>> = neck.iter().map(Some).collect();
        let points = self.stack(cx, &self.points, &nk, bh)?.pop().unwrap().to_f32()?;
        let mask = self.stack(cx, &self.mask, &nk, bh)?.pop().unwrap().to_f32()?;
        let side = bh << 4;
        let (fov, focal, shift) = fov_from_maps(&points, &mask, side, w, h);
        Ok(Estimate { feat: feat_host, input: x, fov, focal, shift, side, points, mask })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_focal_and_shift_of_a_true_camera_come_back() {
        // points of a pinhole camera of focal 1.3 (relative to the half diagonal), shifted by -2 in z
        let uv: Vec<[f64; 2]> = (0..200).map(|i| [((i % 20) as f64 - 9.5) / 20.0, ((i / 20) as f64 - 4.5) / 15.0]).collect();
        let xyz: Vec<[f64; 3]> = uv.iter().enumerate().map(|(i, q)| {
            let z = 3.0 + (i % 7) as f64 * 0.3;
            [q[0] * z / 1.3, q[1] * z / 1.3, z - 2.0]
        }).collect();
        let (s, f) = solve_focal_shift(&uv, &xyz);
        assert!((s - 2.0).abs() < 1e-5 && (f - 1.3).abs() < 1e-5, "{s} {f}");
    }

    #[test]
    fn the_view_plane_spans_the_half_diagonal() {
        let uv = view_uv(4, 4, 1.0);
        let span = 1.0 / 2f64.sqrt() * 3.0 / 4.0;
        assert!((uv[0] as f64 + span).abs() < 1e-6 && (uv[(3 * 4 + 3) * 2 + 1] as f64 - span).abs() < 1e-6);
    }

    #[test]
    fn the_antialiased_resize_keeps_a_flat_picture_and_averages() {
        let x = vec![0.5f32; 30 * 30 * 3];
        assert!(resize_aa(&x, 30, 30, 14, 14).iter().all(|v| (v - 0.5).abs() < 1e-6));
        // a 2:1 downscale of alternating columns: each output the triangle-weighted mean of four inputs (1/8, 3/8, 3/8, 1/8)
        let y: Vec<f32> = (0..4 * 8 * 3).map(|i| ((i / 3) % 8 % 2) as f32).collect();
        let r = resize_aa(&y, 4, 8, 2, 4);
        assert!((r[3] - 0.5).abs() < 1e-6, "{:?}", &r[..12]);
    }

    #[test]
    fn bicubic_at_scale_one_is_the_map() {
        let m: Vec<f32> = (0..5 * 5).map(|i| i as f32).collect();
        assert!(bicubic(&m, 5, 1, 5, 5, 1.0, 1.0).iter().zip(&m).all(|(a, b)| (a - b).abs() < 1e-5));
    }
}
