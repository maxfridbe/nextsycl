//! Janus's picture decoder: LlamaGen's VQ-16 (`gen_vision_model`), from 24 x 24 codebook indices to a 384 x 384
//! picture. The codebook's rows (16,384 of 8, L2-normalized) at each index, a 1x1 conv to 256 channels, then the
//! decoder (taming's, as Flux's VAE with other widths), channels-last half on the GPU: the shared diffusion kernels
//! (convolutions, the linears) and Z-Image's group norm, softmax and 2x upsample.
//!
//! ```text
//!   z [24, 24, 8] -> post_quant_conv 1x1 (256) -> conv_in 3x3 (512)
//!   mid: resnet, attention (one head of every channel over every pixel), resnet
//!   conv_blocks: 3 x (resnet + attention) at 512, up; 3 resnets 256, up; 3 resnets 256, up; 3 resnets 128, up; 3 resnets 128
//!   group norm, silu, conv_out 3x3 -> RGB in [-1, 1]
//! resnet: x + conv(silu(gn(conv(silu(gn(x)))))), a 1x1 conv (nin_shortcut) on the shortcut when the width changes
//! ```

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

use crate::ffi;

const EPS: f32 = 1e-6;
const GROUPS: usize = 32;
const P: &str = "gen_vision_model";

struct Conv {
    w: DevBuf,
    b: DevBuf,
    ci: usize,
    co: usize,
    k: usize,
}

struct Gn {
    w: DevBuf,
    b: DevBuf,
}

struct Resnet {
    norm1: Gn,
    conv1: Conv,
    norm2: Gn,
    conv2: Conv,
    shortcut: Option<Conv>,
}

struct Att {
    norm: Gn,
    /// q, k, v, out: half [c, c], their biases float32 [c]
    w: [DevBuf; 4],
    b: [DevBuf; 4],
}

struct Level {
    res: Vec<Resnet>,
    att: Vec<Att>,
    up: Option<Conv>,
}

pub struct Vq {
    gpu: Arc<Gpu>,
    /// the codebook, rows L2-normalized, float32 [n][dim] on the host
    codebook: Vec<f32>,
    pub dim: usize,
    post: Conv,
    conv_in: Conv,
    mid: (Resnet, Att, Resnet),
    levels: Vec<Level>,
    out_norm: Gn,
    conv_out: Conv,
    pub bytes: u64,
}

fn ge(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

/// What a stage's output is called to a check: (name, the half map on the card, its element count)
pub type Trace<'a> = &'a mut dyn FnMut(&str, &DevBuf, usize) -> Result<()>;

impl Vq {
    pub fn load(st: &SafeTensors, nsd: &Nsd) -> Result<Vq> {
        let gpu = nsd.gpu.clone();
        let k = ffi::api()?;
        let bytes = std::cell::Cell::new(0u64);
        let half_of = |v: &[f32]| -> Result<DevBuf> {
            let f = DevBuf::from_f32(&gpu, v)?;
            let out = DevBuf::new(&gpu, v.len() * 2)?;
            // SAFETY: n floats in, n halves out.
            ffi::check(unsafe { (k.to_half)(gpu.raw(), f.fp(), out.ptr(), v.len() as i64) }, "to half")?;
            nsd.wait()?;
            bytes.set(bytes.get() + v.len() as u64 * 2);
            Ok(out)
        };
        let has = |name: &str| st.tensor(name).is_some();
        let shape = |name: &str| -> Result<Vec<u64>> { Ok(st.need(name).map_err(ge)?.shape.clone()) };
        let floats = |name: &str| -> Result<Vec<f32>> { st.f32(name).map_err(ge) };
        let vec = |name: &str| -> Result<DevBuf> {
            let v = floats(name)?;
            bytes.set(bytes.get() + v.len() as u64 * 4);
            DevBuf::from_f32(&gpu, &v)
        };
        let conv = |p: &str| -> Result<Conv> {
            let s = shape(&format!("{p}.weight"))?;
            let (co, ci, k) = (s[0] as usize, s[1] as usize, *s.last().unwrap_or(&1) as usize);
            Ok(Conv { w: half_of(&floats(&format!("{p}.weight"))?)?, b: vec(&format!("{p}.bias"))?, ci, co, k })
        };
        let gn = |p: &str| -> Result<Gn> { Ok(Gn { w: vec(&format!("{p}.weight"))?, b: vec(&format!("{p}.bias"))? }) };
        let resnet = |p: &str| -> Result<Resnet> {
            Ok(Resnet {
                norm1: gn(&format!("{p}.norm1"))?,
                conv1: conv(&format!("{p}.conv1"))?,
                norm2: gn(&format!("{p}.norm2"))?,
                conv2: conv(&format!("{p}.conv2"))?,
                shortcut: if has(&format!("{p}.nin_shortcut.weight")) { Some(conv(&format!("{p}.nin_shortcut"))?) } else { None },
            })
        };
        let att = |p: &str| -> Result<Att> {
            let lin = |n: &str| -> Result<(DevBuf, DevBuf)> { Ok((half_of(&floats(&format!("{p}.{n}.weight"))?)?, vec(&format!("{p}.{n}.bias"))?)) };
            let (q, k, v, o) = (lin("q")?, lin("k")?, lin("v")?, lin("proj_out")?);
            Ok(Att { norm: gn(&format!("{p}.norm"))?, w: [q.0, k.0, v.0, o.0], b: [q.1, k.1, v.1, o.1] })
        };
        let d = format!("{P}.decoder");
        let mut levels = Vec::new();
        for i in 0.. {
            let p = format!("{d}.conv_blocks.{i}");
            if !has(&format!("{p}.res.0.conv1.weight")) {
                break;
            }
            let n = (0..).take_while(|j| has(&format!("{p}.res.{j}.conv1.weight"))).count();
            let na = (0..).take_while(|j| has(&format!("{p}.attn.{j}.q.weight"))).count();
            levels.push(Level {
                res: (0..n).map(|j| resnet(&format!("{p}.res.{j}"))).collect::<Result<_>>()?,
                att: (0..na).map(|j| att(&format!("{p}.attn.{j}"))).collect::<Result<_>>()?,
                up: if has(&format!("{p}.upsample.conv.weight")) { Some(conv(&format!("{p}.upsample.conv"))?) } else { None },
            });
        }
        if levels.is_empty() {
            return Err(Error(format!("no {d}.conv_blocks: not Janus's VQ decoder")));
        }
        let cb = st.need(&format!("{P}.quantize.embedding.weight")).map_err(ge)?;
        let dim = cb.shape[1] as usize;
        let mut codebook = floats(&format!("{P}.quantize.embedding.weight"))?;
        for row in codebook.chunks_mut(dim) {
            let n = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            row.iter_mut().for_each(|v| *v /= n);
        }
        let vq = Vq {
            gpu: gpu.clone(),
            codebook,
            dim,
            post: conv(&format!("{P}.post_quant_conv"))?,
            conv_in: conv(&format!("{d}.conv_in"))?,
            mid: (resnet(&format!("{d}.mid.0"))?, att(&format!("{d}.mid.1"))?, resnet(&format!("{d}.mid.2"))?),
            levels,
            out_norm: gn(&format!("{d}.norm_out"))?,
            conv_out: conv(&format!("{d}.conv_out"))?,
            bytes: 0,
        };
        Ok(Vq { bytes: bytes.get(), ..vq })
    }

    pub fn codes(&self) -> usize {
        self.codebook.len() / self.dim
    }

    fn conv(&self, nsd: &Nsd, c: &Conv, x: &DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let out = DevBuf::new(&self.gpu, h * w * c.co * 2)?;
        nsd.conv2d(x.ptr(), Dt::F16, 1, h, w, c.ci, c.w.ptr(), c.co, c.k, c.b.ptr(), out.ptr())?;
        Ok(out)
    }

    fn norm_silu(&self, x: &DevBuf, px: usize, c: usize, g: &Gn, silu: bool) -> Result<DevBuf> {
        let k = ffi::api()?;
        let out = DevBuf::new(&self.gpu, px * c * 2)?;
        let scratch = DevBuf::f32(&self.gpu, GROUPS * 66)?;
        // SAFETY: px x c halves in and out; the scratch is `ns_image_zi_group_norm_scratch(32)` = 32 x 66 floats.
        ffi::check(unsafe { (k.group_norm)(self.gpu.raw(), x.ptr(), px as i64, c as i64, GROUPS as i64, EPS, g.w.fp(), g.b.fp(), silu as i32, out.ptr(), scratch.fp()) },
                   "group norm")?;
        self.gpu.sync()?;
        Ok(out)
    }

    fn resnet(&self, nsd: &Nsd, r: &Resnet, x: DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let px = h * w;
        let a1 = self.norm_silu(&x, px, r.conv1.ci, &r.norm1, true)?;
        let a2 = self.conv(nsd, &r.conv1, &a1, h, w)?;
        nsd.wait()?;
        drop(a1);
        let a3 = self.norm_silu(&a2, px, r.conv1.co, &r.norm2, true)?;
        drop(a2);
        let out = self.conv(nsd, &r.conv2, &a3, h, w)?;
        nsd.wait()?;
        drop(a3);
        let short = match &r.shortcut {
            Some(c) => {
                let s = self.conv(nsd, c, &x, h, w)?;
                nsd.wait()?;
                drop(x);
                s
            }
            None => x,
        };
        nsd.gate_add(out.ptr(), Dt::F16, px, r.conv2.co, short.ptr(), Dt::F16, none(), none())?;
        nsd.wait()?;
        Ok(out)
    }

    /// x + proj_out(attention(q, k, v of gn(x))): one head of every channel over every pixel - two GEMMs and a softmax, a
    /// block of query rows at a time; v made transposed (its bias added after: each row of weights sums to 1). q and k and
    /// their scores float32 (taming's q and k reach large values: their products pass half's range)
    fn attention(&self, nsd: &Nsd, a: &Att, x: DevBuf, h: usize, w: usize, c: usize) -> Result<DevBuf> {
        let gpu = &self.gpu;
        let k = ffi::api()?;
        let px = h * w;
        let n = self.norm_silu(&x, px, c, &a.norm, false)?;
        let (q, kk, vt) = (DevBuf::f32(gpu, px * c)?, DevBuf::f32(gpu, px * c)?, DevBuf::new(gpu, c * px * 2)?);
        nsd.linear(n.ptr(), Dt::F16, px, c, a.w[0].ptr(), c, a.b[0].ptr(), q.ptr(), Dt::F32)?;
        nsd.linear(n.ptr(), Dt::F16, px, c, a.w[1].ptr(), c, a.b[1].ptr(), kk.ptr(), Dt::F32)?;
        nsd.linear(a.w[2].ptr(), Dt::F16, c, c, n.ptr(), px, none(), vt.ptr(), Dt::F16)?;
        let rows_max = ((256usize << 20) / (px * 4)).clamp(1, px);
        let scores = DevBuf::f32(gpu, rows_max * px)?;
        let probs = DevBuf::new(gpu, rows_max * px * 2)?;
        let o = DevBuf::new(gpu, px * c * 2)?;
        let scale = 1.0 / (c as f32).sqrt();
        let mut r0 = 0;
        while r0 < px {
            let rows = rows_max.min(px - r0);
            let qa: *const std::ffi::c_void = q.fp().wrapping_add(r0 * c).cast();
            nsd.linear(qa, Dt::F32, rows, c, kk.ptr(), px, none(), scores.ptr(), Dt::F32)?;
            // SAFETY: scores holds rows x px floats, probs as many halves.
            ffi::check(unsafe { (k.softmax_rows)(gpu.raw(), scores.fp(), rows as i64, px as i64, scale, probs.ptr()) }, "softmax")?;
            let oa: *mut std::ffi::c_void = o.ptr().cast::<u16>().wrapping_add(r0 * c).cast();
            nsd.linear(probs.ptr(), Dt::F16, rows, px, vt.ptr(), c, a.b[2].ptr(), oa, Dt::F16)?;
            r0 += rows;
        }
        nsd.linear(o.ptr(), Dt::F16, px, c, a.w[3].ptr(), c, a.b[3].ptr(), n.ptr(), Dt::F16)?;
        nsd.gate_add(x.ptr(), Dt::F16, px, c, n.ptr(), Dt::F16, none(), none())?;
        nsd.wait()?;
        Ok(x)
    }

    /// The codebook rows of a grid of indices (rows of `side`), float32 [side x side, dim]
    pub fn rows(&self, codes: &[u32]) -> Result<Vec<f32>> {
        let mut z = Vec::with_capacity(codes.len() * self.dim);
        for c in codes {
            let c = *c as usize;
            if c >= self.codes() {
                return Err(Error(format!("picture token {c} past the codebook ({})", self.codes())));
            }
            z.extend_from_slice(&self.codebook[c * self.dim..(c + 1) * self.dim]);
        }
        Ok(z)
    }

    /// The picture as float32 RGB in [-1, 1], [H, W, 3] (its side in pixels), `trace` shown each stage's output
    pub fn decode_traced(&self, nsd: &Nsd, codes: &[u32], side: usize, trace: Trace) -> Result<(Vec<f32>, usize)> {
        let gpu = &self.gpu;
        let kz = ffi::api()?;
        let z = self.rows(codes)?;
        let zf = DevBuf::from_f32(gpu, &z)?;
        let x = DevBuf::new(gpu, z.len() * 2)?;
        // SAFETY: n floats in, n halves out.
        ffi::check(unsafe { (kz.to_half)(gpu.raw(), zf.fp(), x.ptr(), z.len() as i64) }, "to half")?;
        let (mut h, mut w) = (side, side);
        let x = self.conv(nsd, &self.post, &x, h, w)?;
        trace("post_quant_conv", &x, h * w * self.post.co)?;
        let x = self.conv(nsd, &self.conv_in, &x, h, w)?;
        trace("conv_in", &x, h * w * self.conv_in.co)?;
        let x = self.resnet(nsd, &self.mid.0, x, h, w)?;
        trace("mid.0", &x, h * w * self.conv_in.co)?;
        let x = self.attention(nsd, &self.mid.1, x, h, w, self.conv_in.co)?;
        trace("mid.1", &x, h * w * self.conv_in.co)?;
        let mut x = self.resnet(nsd, &self.mid.2, x, h, w)?;
        trace("mid.2", &x, h * w * self.conv_in.co)?;
        for (li, lv) in self.levels.iter().enumerate() {
            for (i, r) in lv.res.iter().enumerate() {
                x = self.resnet(nsd, r, x, h, w)?;
                if let Some(a) = lv.att.get(i) {
                    x = self.attention(nsd, a, x, h, w, r.conv2.co)?;
                }
            }
            trace(&format!("block {li}"), &x, h * w * lv.res.last().map_or(0, |r| r.conv2.co))?;
            if let Some(c) = &lv.up {
                let u = DevBuf::new(gpu, 4 * h * w * c.ci * 2)?;
                // SAFETY: x holds h x w x ci halves, u four times that.
                ffi::check(unsafe { (kz.up2)(gpu.raw(), x.ptr(), h as i64, w as i64, c.ci as i64, u.ptr()) }, "upsample")?;
                nsd.wait()?;
                drop(x);
                h *= 2;
                w *= 2;
                x = self.conv(nsd, c, &u, h, w)?;
                nsd.wait()?;
                trace(&format!("block {li}_up"), &x, h * w * c.co)?;
            }
        }
        let a = self.norm_silu(&x, h * w, self.conv_out.ci, &self.out_norm, true)?;
        drop(x);
        let img = self.conv(nsd, &self.conv_out, &a, h, w)?;
        trace("conv_out", &img, h * w * 3)?;
        let f = DevBuf::f32(gpu, h * w * 3)?;
        // SAFETY: h x w x 3 halves in, as many floats out.
        ffi::check(unsafe { (kz.to_float)(gpu.raw(), img.ptr(), f.fp(), (h * w * 3) as i64) }, "to float")?;
        nsd.wait()?;
        Ok((f.to_f32()?, h))
    }

    /// RGB bytes [H, W, 3] of a grid of codebook indices, as Janus makes them: ((x + 1) / 2 * 255) clamped, truncated
    pub fn decode(&self, nsd: &Nsd, codes: &[u32], side: usize) -> Result<(Vec<u8>, usize)> {
        let (v, px) = self.decode_traced(nsd, codes, side, &mut |_, _, _| Ok(()))?;
        Ok((to_bytes(&v), px))
    }
}

/// float RGB in [-1, 1] to bytes
pub fn to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().map(|x| ((x + 1.0) / 2.0 * 255.0).clamp(0.0, 255.0) as u8).collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn pixels_are_truncated_from_minus_one_one() {
        assert_eq!(super::to_bytes(&[-1.0, 0.0, 1.0, 2.0, -3.0]), vec![0, 127, 255, 255, 0]);
    }
}
