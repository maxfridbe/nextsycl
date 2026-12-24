//! The DAC VAE's decoder (descript-audio-codec's `Decoder` in its continuous form, MOSS-SoundEffect's 48 kHz model):
//! the latents [128, T] at 50 frames a second to a 48 kHz waveform (960 samples a frame).
//!
//! ```text
//!   post_quant_conv (1x1, 128 -> 128) -> conv k7 128 -> 2048
//!   5 blocks, strides 8, 5, 4, 3, 2 (2048 -> 1024 -> 512 -> 256 -> 128 -> 64):
//!       Snake, transposed conv (k 2s, pad ceil(s / 2), output padding s % 2: exactly s x the length),
//!       3 residual units (dilations 1, 3, 9): x += conv1x1(Snake(conv k7 dil d (Snake x)))
//!   Snake, conv k7 64 -> 1, tanh
//! ```
//!
//! Snake is x + sin^2(alpha x) / (alpha + 1e-9). The weight norms are folded at load (w = g v / |v|, the norm over all
//! but the first dimension, in float64). Float32 throughout; the convolutions on the silo's oneDNN primitives when it is
//! there (float32 accumulation), else the shared plain loops. The checkpoint is a PyTorch weights file
//! (vae_128d_48k.pth), read without Python (nextsycl_gguf::pth).

use std::path::Path;
use std::sync::Arc;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::pth::Pth;

use crate::ffi;
use crate::nn::{f32_bytes, read_f32, upload, M, P};

pub const LATENT: usize = 128;
/// samples a latent frame (the strides' product)
pub const HOP: usize = 960;
pub const RATE: u32 = 48000;
const STRIDES: [usize; 5] = [8, 5, 4, 3, 2];

struct Conv {
    w: DevBuf,
    b: DevBuf,
    ci: usize,
    co: usize,
    k: usize,
}

struct Res {
    s1: DevBuf,
    c1: Conv,
    s2: DevBuf,
    c2: Conv,
    dil: usize,
}

struct Block {
    snake: DevBuf,
    up: Conv,
    stride: usize,
    res: Vec<Res>,
}

pub struct Vae {
    post: Conv,
    conv_in: Conv,
    blocks: Vec<Block>,
    snake_out: DevBuf,
    conv_out: Conv,
    gpu: Arc<Gpu>,
    silo: Option<&'static ffi::Silo>,
    pub bytes: u64,
}

impl Drop for Vae {
    fn drop(&mut self) {
        if let Some(k) = self.silo {
            // the silo's copies of these weights (keyed by their addresses) go before the weights do
            // SAFETY: this engine's GPU; nothing else of it is in flight.
            let _ = unsafe { (k.release)(self.gpu.raw()) };
        }
    }
}

/// w = g v / |v| over all but the first dimension (torch's weight_norm, dim 0), in float64
pub fn fold(g: &[f32], v: &[f32]) -> Vec<f32> {
    let per = v.len() / g.len().max(1);
    let mut out = Vec::with_capacity(v.len());
    for (i, gi) in g.iter().enumerate() {
        let row = &v[i * per..(i + 1) * per];
        let n = row.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
        out.extend(row.iter().map(|x| (*gi as f64 * *x as f64 / n) as f32));
    }
    out
}

struct Reader<'a> {
    p: &'a Pth,
    pre: String,
    gpu: &'a Arc<Gpu>,
    bytes: u64,
}

impl Reader<'_> {
    fn f(&self, name: &str) -> Result<Vec<f32>> {
        self.p.f32(&format!("{}{name}", self.pre)).map_err(|e| Error(e.0))
    }
    fn dims(&self, name: &str) -> Result<Vec<usize>> {
        let t = self.p.need(&format!("{}{name}", self.pre)).map_err(|e| Error(e.0))?;
        Ok(t.shape.clone())
    }
    fn up(&mut self, v: &[f32]) -> Result<DevBuf> {
        upload(self.gpu, f32_bytes(v), &mut self.bytes)
    }
    /// a weight-normed convolution `p` (transposed: its weight is [Ci, Co, K])
    fn conv(&mut self, p: &str, transposed: bool) -> Result<Conv> {
        let d = self.dims(&format!("{p}.weight_v"))?;
        if d.len() != 3 {
            return Err(Error(format!("the VAE's {p}.weight_v is {d:?}, not 3-D")));
        }
        let w = fold(&self.f(&format!("{p}.weight_g"))?, &self.f(&format!("{p}.weight_v"))?);
        let b = self.f(&format!("{p}.bias"))?;
        let (ci, co) = if transposed { (d[0], d[1]) } else { (d[1], d[0]) };
        if b.len() != co {
            return Err(Error(format!("the VAE's {p}.bias has {} values for {co} outputs", b.len())));
        }
        Ok(Conv { w: self.up(&w)?, b: self.up(&b)?, ci, co, k: d[2] })
    }
    fn plain(&mut self, p: &str) -> Result<Conv> {
        let d = self.dims(&format!("{p}.weight"))?;
        let w = self.f(&format!("{p}.weight"))?;
        let b = self.f(&format!("{p}.bias"))?;
        Ok(Conv { w: self.up(&w)?, b: self.up(&b)?, ci: d[1], co: d[0], k: d[2] })
    }
    fn alpha(&mut self, p: &str) -> Result<DevBuf> {
        let a = self.f(&format!("{p}.alpha"))?;
        self.up(&a)
    }
}

impl Vae {
    pub fn load(path: &Path, gpu: &Arc<Gpu>) -> Result<Vae> {
        let p = Pth::open(path).map_err(|e| Error(e.0))?;
        let pre = p.prefix_of("decoder.model.0.weight_v")
            .ok_or_else(|| Error(format!("{}: no decoder.model.0.weight_v - not a DAC checkpoint", path.display())))?;
        let mut r = Reader { p: &p, pre, gpu, bytes: 0 };
        let post = r.plain("post_quant_conv")?;
        let conv_in = r.conv("decoder.model.0", false)?;
        if post.ci != LATENT || conv_in.ci != LATENT {
            return Err(Error(format!("{}: latents of {} / {} channels ({LATENT} expected)", path.display(), post.ci, conv_in.ci)));
        }
        let mut blocks = Vec::new();
        for (i, s) in STRIDES.iter().enumerate() {
            let m = format!("decoder.model.{}.block", i + 1);
            let up = r.conv(&format!("{m}.1"), true)?;
            if up.k != 2 * s {
                return Err(Error(format!("{}: block {} upsamples with a kernel of {} (stride {s}: {} expected)", path.display(), i + 1, up.k, 2 * s)));
            }
            let mut res = Vec::new();
            for (j, dil) in [1usize, 3, 9].iter().enumerate() {
                let u = format!("{m}.{}.block", j + 2);
                res.push(Res { s1: r.alpha(&format!("{u}.0"))?, c1: r.conv(&format!("{u}.1"), false)?, s2: r.alpha(&format!("{u}.2"))?, c2: r.conv(&format!("{u}.3"), false)?,
                               dil: *dil });
            }
            blocks.push(Block { snake: r.alpha(&format!("{m}.0"))?, up, stride: *s, res });
        }
        let snake_out = r.alpha("decoder.model.6")?;
        let conv_out = r.conv("decoder.model.7", false)?;
        if conv_out.co != 1 {
            return Err(Error(format!("{}: the decoder ends in {} channels (mono expected)", path.display(), conv_out.co)));
        }
        let silo = match std::env::var("NS_MSFX_VAE_SILO").is_ok_and(|v| v.trim() == "0") {
            true => None,
            // SAFETY: this engine's GPU.
            false => ffi::silo().map_err(|e| Error(e.0))?.filter(|k| unsafe { (k.supported)(gpu.raw()) == 1 }),
        };
        Ok(Vae { post, conv_in, blocks, snake_out, conv_out, gpu: gpu.clone(), silo, bytes: r.bytes })
    }

    /// whose convolutions these are
    pub fn convs(&self) -> &'static str {
        if self.silo.is_some() { "silo" } else { "shared" }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, nsd: &Nsd, c: &Conv, x: P, l: usize, dil: usize, pad: usize, out: M) -> Result<usize> {
        let lo = l + 2 * pad - dil * (c.k - 1);
        match self.silo {
            Some(k) => ffi::check(
                // SAFETY: x holds c.ci x l floats, out c.co x lo, the weights and bias are c's.
                unsafe { (k.conv1d)(self.gpu.raw(), 0, x.cast(), c.ci as i64, l as i64, c.w.fp(), c.co as i64, c.k as i64, c.b.fp(), 1, dil as i64, pad as i64,
                                    out.cast(), lo as i64) },
                "the VAE's convolution").map_err(|e| Error(e.0))?,
            None => nsd.conv1d(x, 1, c.ci, l, c.w.ptr(), c.co, c.k, c.b.ptr(), 1, dil, pad, out, lo)?,
        }
        Ok(lo)
    }

    /// the transposed convolution of stride s (pad ceil(s / 2), output padding s % 2): s x l outputs
    #[allow(clippy::too_many_arguments)]
    fn up(&self, nsd: &Nsd, c: &Conv, x: P, l: usize, s: usize, tmp: M, tmp_bytes: usize, out: M) -> Result<usize> {
        let pad = s.div_ceil(2);
        let lo = (l - 1) * s - 2 * pad + c.k + s % 2;
        match self.silo {
            Some(k) => ffi::check(
                // SAFETY: x holds c.ci x l floats, out c.co x lo, tmp tmp_bytes; the weights and bias are c's.
                unsafe { (k.conv_transpose1d)(self.gpu.raw(), x.cast(), c.ci as i64, l as i64, c.w.fp(), c.co as i64, c.k as i64, c.b.fp(), s as i64, pad as i64,
                                              tmp.cast(), (tmp_bytes / 4) as i64, out.cast(), lo as i64) },
                "the VAE's transposed convolution").map_err(|e| Error(e.0))?,
            None => nsd.conv_transpose1d(x, 1, c.ci, l, c.w.ptr(), c.co, c.k, c.b.ptr(), s, pad, out, lo)?,
        }
        Ok(lo)
    }

    /// The waveform of latents [T, 128] (token-major, as the DiT makes them): T x 960 samples in [-1, 1]
    pub fn decode(&self, nsd: &Nsd, lat: &[f32]) -> Result<Vec<f32>> {
        let t = lat.len() / LATENT;
        if t == 0 {
            return Ok(Vec::new());
        }
        // channels first
        let mut x = vec![0f32; lat.len()];
        for f in 0..t {
            for c in 0..LATENT {
                x[c * t + f] = lat[f * LATENT + c];
            }
        }
        // the biggest activation: 2048 channels at 50 Hz is the smallest; 64 at 48 kHz (and the stages between: the same
        // c x l for each, 2048 x T x 1 ... 64 x 960 T) - all c x l = 2048 T x (rate factor) ... at most 64 x 960 T
        let most = (0..=STRIDES.len()).map(|i| (2048 >> i) * t * STRIDES[..i].iter().product::<usize>()).max().unwrap_or(0).max(LATENT * t);
        let bytes = most * 4;
        let g = &self.gpu;
        let a = DevBuf::new(g, bytes)?;
        let b = DevBuf::new(g, bytes)?;
        let c = DevBuf::new(g, bytes)?;
        let tmp_bytes = bytes + (64 << 20);
        let tmp = DevBuf::new(g, tmp_bytes)?;
        a.write(0, f32_bytes(&x))?;
        let mut l = t;
        self.conv(nsd, &self.post, a.ptr(), l, 1, 0, b.ptr())?;
        l = self.conv(nsd, &self.conv_in, b.ptr(), l, 1, 3, a.ptr())?;
        // a holds x
        for blk in &self.blocks {
            let ci = blk.up.ci;
            nsd.snake(a.ptr(), 1, ci, l, blk.snake.ptr(), b.ptr())?;
            l = self.up(nsd, &blk.up, b.ptr(), l, blk.stride, tmp.ptr(), tmp_bytes, a.ptr())?;
            let co = blk.up.co;
            for r in &blk.res {
                nsd.snake(a.ptr(), 1, co, l, r.s1.ptr(), b.ptr())?;
                self.conv(nsd, &r.c1, b.ptr(), l, r.dil, 3 * r.dil, c.ptr())?;
                nsd.snake(c.ptr(), 1, co, l, r.s2.ptr(), c.ptr())?;
                self.conv(nsd, &r.c2, c.ptr(), l, 1, 0, b.ptr())?;
                nsd.gate_add(a.ptr(), Dt::F32, 1, co * l, b.ptr(), Dt::F32, none(), none())?;
            }
        }
        nsd.snake(a.ptr(), 1, self.snake_out_c(), l, self.snake_out.ptr(), b.ptr())?;
        self.conv(nsd, &self.conv_out, b.ptr(), l, 1, 3, c.ptr())?;
        let y = read_f32(&c, l)?;
        if let Some(k) = self.silo {
            // the scratchpad back (the DiT's work holds the card next)
            // SAFETY: this engine's GPU; the read above waited for the queue.
            let _ = unsafe { (k.trim)(self.gpu.raw()) };
        }
        Ok(y.into_iter().map(f32::tanh).collect())
    }

    /// What the silo holds on the card now (bytes): its copies of the weights, its scratchpad (none without the silo)
    pub fn silo_held(&self) -> (u64, u64) {
        let Some(k) = self.silo else { return (0, 0) };
        let (mut w, mut s) = (0i64, 0i64);
        // SAFETY: this engine's GPU; two counters.
        let _ = unsafe { (k.held)(self.gpu.raw(), &mut w, &mut s) };
        (w.max(0) as u64, s.max(0) as u64)
    }

    fn snake_out_c(&self) -> usize {
        self.conv_out.ci
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weight_norm_folds_per_output() {
        // two rows: (3, 4) with g 10 -> (6, 8); (0, 2) with g 1 -> (0, 1)
        assert_eq!(fold(&[10.0, 1.0], &[3.0, 4.0, 0.0, 2.0]), vec![6.0, 8.0, 0.0, 1.0]);
    }

    #[test]
    fn each_block_multiplies_the_length_by_its_stride() {
        for s in STRIDES {
            let (k, pad, l) = (2 * s, s.div_ceil(2), 37);
            assert_eq!((l - 1) * s - 2 * pad + k + s % 2, s * l);
        }
        assert_eq!(STRIDES.iter().product::<usize>(), HOP);
    }
}
