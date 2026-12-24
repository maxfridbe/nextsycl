//! NAF (valeoai/NAF, Apache-2.0, `naf_release.pth`): the learned, image-guided feature upsampler whose output fills the
//! second half of the projected features of Pixal3D's shape and texture stages (`--opt-naf`). From the model's own
//! definition (src/model/naf.py, src/layers):
//!
//! ```text
//!   picture [0, 1] (the one DINOv3 saw, S x S) -> [ conv1x1 3->128, 2 x (GN8 SiLU conv1x1, GN8 SiLU conv1x1)
//!                                                | conv3x3 3->128, 2 x (GN8 SiLU conv3x3, GN8 SiLU conv3x3) ]  (reflect padding; no residual)
//!     -> 256 channels, average-pooled to the output size O -> axial rotary embedding (4 heads of 64, the stored periods): the queries
//!   keys = the queries average-pooled to the DINOv3 patch grid (h x h); values = the DINOv3 patch features (4 heads of 256)
//!   each output pixel: NATTEN 9 x 9 neighbourhood attention on the low-res grid (dilation O / h), scale 64^-1/2
//! ```
//!
//! Pixal3D's stages (inference.py): the 512 shape pass upsamples the 512 px features to 512 (guide 512 px), the 1024 shape
//! pass the 1024 px ones to 512 (guide 1024 px, pooled 2 x 2), the texture pass the 1024 px ones to 1024. The map is never
//! made: the attention runs only at the bilinear corners of the points Pixal3D samples (`naf_sample`). The encoder's
//! output (before the pool and the rotation) is kept on the host between stages, one per guide size.

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::Dt;

use crate::w::File;
use crate::Ctx;

const WIDTH: usize = 128;
const GROUPS: usize = 8;
const EPS: f64 = 1e-5;
pub const HEADS: usize = 4;
pub const DQ: usize = 64;
pub const KS: usize = 9;

struct Conv {
    /// [co, ci k k] float32
    w: DevBuf,
    b: DevBuf,
    ci: usize,
    k: usize,
}

struct Norm {
    g: DevBuf,
    b: DevBuf,
}

/// One EncBlock: GN SiLU conv, GN SiLU conv (no shortcut: in and out are the same width, `residual` off)
struct Block {
    n1: Norm,
    c1: Conv,
    n2: Norm,
    c2: Conv,
}

struct Branch {
    first: Conv,
    blocks: Vec<Block>,
}

pub struct Naf {
    enc: Branch,
    sem: Branch,
    periods: DevBuf,
}

/// The encoder's output for one guide picture: [s, s, 256] float32 on the host (before the pool and the rotation)
pub struct Guide {
    pub s: usize,
    pub feats: Vec<f32>,
}

impl Naf {
    pub fn load(f: &File, gpu: &Arc<Gpu>) -> Result<Naf> {
        let conv = |p: &str| -> Result<Conv> {
            let (shape, w) = f.host(&format!("{p}.weight"))?;
            if shape.len() != 4 || shape[0] != WIDTH || shape[2] != shape[3] {
                return Err(Error(format!("{}: {p}.weight {shape:?}, not a NAF convolution", f.path())));
            }
            Ok(Conv { w: DevBuf::from_f32(gpu, &w)?, b: DevBuf::from_f32(gpu, &f.vec(&format!("{p}.bias"))?)?, ci: shape[1], k: shape[2] })
        };
        let norm = |p: &str| -> Result<Norm> {
            Ok(Norm { g: DevBuf::from_f32(gpu, &f.vec(&format!("{p}.weight"))?)?, b: DevBuf::from_f32(gpu, &f.vec(&format!("{p}.bias"))?)? })
        };
        let branch = |p: &str| -> Result<Branch> {
            let blocks = (1..=2).map(|i| -> Result<Block> {
                let q = format!("{p}.{i}");
                Ok(Block { n1: norm(&format!("{q}.norm1"))?, c1: conv(&format!("{q}.conv1"))?, n2: norm(&format!("{q}.norm2"))?, c2: conv(&format!("{q}.conv2"))? })
            }).collect::<Result<Vec<_>>>()?;
            Ok(Branch { first: conv(&format!("{p}.0"))?, blocks })
        };
        let periods = f.vec("image_encoder.rope.periods")?;
        if periods.len() != DQ / 4 {
            return Err(Error(format!("{}: {} rotary periods, not {}", f.path(), periods.len(), DQ / 4)));
        }
        Ok(Naf { enc: branch("image_encoder.encoder")?, sem: branch("image_encoder.sem_encoder")?, periods: DevBuf::from_f32(gpu, &periods)? })
    }

    /// x [s s, ci] -> out [s s, 128]: a 1 x 1 convolution as one product, a 3 x 3 one as reflect-padded patches and a
    /// product, a band of rows at a time
    fn conv(&self, cx: &Ctx, c: &Conv, x: &DevBuf, s: usize, out: &DevBuf) -> Result<()> {
        let n = s * s;
        if c.k == 1 {
            return cx.nsd.linear(x.ptr(), Dt::F32, n, c.ci, c.w.ptr(), WIDTH, c.b.ptr(), out.ptr(), Dt::F32);
        }
        let kk = c.ci * 9;
        let band = (64 << 20) / (kk * 4);
        let cols = DevBuf::f32(&cx.gpu, band.min(n) * kk)?;
        let mut r0 = 0;
        while r0 < n {
            let rows = band.min(n - r0);
            cx.k.im2col3(x.fp(), s, s, c.ci, r0, rows, 0, cols.fp())?;
            // SAFETY: rows [r0, r0 + rows) of out.
            cx.nsd.linear(cols.ptr(), Dt::F32, rows, kk, c.w.ptr(), WIDTH, c.b.ptr(), unsafe { out.fp().add(r0 * WIDTH) }.cast(), Dt::F32)?;
            r0 += rows;
        }
        Ok(())
    }

    /// GroupNorm (8 groups, eps 1e-5, over the whole picture) then SiLU: x [n, 128] -> out
    fn gn_silu(&self, cx: &Ctx, nm: &Norm, x: &DevBuf, n: usize, out: &DevBuf) -> Result<()> {
        let blocks = 64usize;
        let part = DevBuf::f32(&cx.gpu, GROUPS * blocks * 2)?;
        cx.k.naf_gn_partial(x.fp(), n, WIDTH, GROUPS, blocks, part.fp())?;
        let p = part.to_f32()?;
        let cnt = (n * WIDTH / GROUPS) as f64;
        let (mut mean, mut rstd) = (vec![0f32; GROUPS], vec![0f32; GROUPS]);
        for gi in 0..GROUPS {
            let (s, s2) = (0..blocks).fold((0f64, 0f64), |(a, b), bi| (a + p[(gi * blocks + bi) * 2] as f64, b + p[(gi * blocks + bi) * 2 + 1] as f64));
            let m = s / cnt;
            let var = (s2 / cnt - m * m).max(0.0);
            mean[gi] = m as f32;
            rstd[gi] = (1.0 / (var + EPS).sqrt()) as f32;
        }
        let (md, rd) = (DevBuf::from_f32(&cx.gpu, &mean)?, DevBuf::from_f32(&cx.gpu, &rstd)?);
        cx.k.naf_gn_silu(x.fp(), n, WIDTH, GROUPS, md.fp(), rd.fp(), nm.g.fp(), nm.b.fp(), out.fp())
    }

    fn branch(&self, cx: &Ctx, b: &Branch, x: &DevBuf, s: usize) -> Result<DevBuf> {
        let n = s * s;
        let g = &cx.gpu;
        let (h, t) = (DevBuf::f32(g, n * WIDTH)?, DevBuf::f32(g, n * WIDTH)?);
        self.conv(cx, &b.first, x, s, &h)?;
        for bl in &b.blocks {
            self.gn_silu(cx, &bl.n1, &h, n, &t)?;
            self.conv(cx, &bl.c1, &t, s, &h)?;
            self.gn_silu(cx, &bl.n2, &h, n, &t)?;
            self.conv(cx, &bl.c2, &t, s, &h)?;
        }
        Ok(h)
    }

    /// The encoder on a guide picture (rgb [s, s, 3] in [0, 1], channels-last): [s s, 256] on the host
    pub fn encode(&self, cx: &Ctx, rgb: &[f32], s: usize) -> Result<Guide> {
        if rgb.len() != s * s * 3 {
            return Err(Error(format!("NAF: {} values for a {s} x {s} picture", rgb.len())));
        }
        let x = DevBuf::from_f32(&cx.gpu, rgb)?;
        let a = self.branch(cx, &self.enc, &x, s)?;
        let b = self.branch(cx, &self.sem, &x, s)?;
        let out = DevBuf::f32(&cx.gpu, s * s * 2 * WIDTH)?;
        cx.k.naf_concat_pool(a.fp(), WIDTH, b.fp(), WIDTH, s, s, 1, out.fp())?;
        Ok(Guide { s, feats: out.to_f32()? })
    }

    /// The queries (o x o) and keys (h x h) of a guide for an upsampling to `o` from an h x h patch grid
    pub fn qk(&self, cx: &Ctx, gd: &Guide, o: usize, h: usize) -> Result<(DevBuf, DevBuf)> {
        let g = &cx.gpu;
        if !gd.s.is_multiple_of(o) || !o.is_multiple_of(h) {
            return Err(Error(format!("NAF: a {} px guide to {o} from {h} patches", gd.s)));
        }
        let e = DevBuf::from_f32(g, &gd.feats)?;
        let q = DevBuf::f32(g, o * o * HEADS * DQ)?;
        // the pool to the output size (none when they are equal), then the rotation
        cx.k.naf_concat_pool(e.fp(), HEADS * DQ, e.fp(), 0, gd.s, gd.s, gd.s / o, q.fp())?;
        drop(e);
        cx.k.naf_rope(q.fp(), o, o, HEADS, DQ, self.periods.fp())?;
        let k = DevBuf::f32(g, h * h * HEADS * DQ)?;
        cx.k.naf_concat_pool(q.fp(), HEADS * DQ, q.fp(), 0, o, o, o / h, k.fp())?;
        Ok((q, k))
    }
}

/// The guide picture NAF sees: the DINOv3 input before its normalisation, [size, size, 3] in [0, 1] (PIL's Lanczos)
pub fn guide_rgb(pic: &nextsycl_diffusion::Picture, size: usize) -> Vec<f32> {
    pic.rgb().resize_lanczos(size as u32, size as u32).data.iter().map(|v| *v as f32 / 255.0).collect()
}
