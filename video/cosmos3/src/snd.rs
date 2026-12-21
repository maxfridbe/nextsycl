//! The sound decoder (Cosmos3AVAEAudioTokenizer's Oobleck decoder: 64 latent channels at 25 a second -> 48 kHz stereo,
//! 1,920 samples a latent frame): conv 64 -> 5120 (k 7), five blocks (SnakeBeta, a transposed convolution of stride 8,
//! 6, 5, 4, 2 - k 2s, padding ceil(s / 2), output padding s % 2 - and three residual units of dilation 1, 3, 9), SnakeBeta,
//! conv 320 -> 2 (k 7), clamped to [-1, 1]. Weight-normed convolutions (g v / |v| over all but the first axis) folded
//! at load; float32 throughout (the shared diffusion kernels' 1-D convolutions).

use std::path::Path;
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

use crate::ffi::{K, P};

fn se(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

struct Conv {
    w: DevBuf,
    b: Option<DevBuf>,
    /// [co, ci, k] (a transposed one: [ci, co, k])
    co: usize,
    ci: usize,
    k: usize,
}

struct Snake {
    alpha: DevBuf,
    inv_beta: DevBuf,
}

struct Unit {
    s1: Snake,
    c1: Conv,
    s2: Snake,
    c2: Conv,
    dil: usize,
}

struct Block {
    s: Snake,
    up: Conv,
    stride: usize,
    units: Vec<Unit>,
}

pub struct Sound {
    k: K,
    conv1: Conv,
    blocks: Vec<Block>,
    snake: Snake,
    conv2: Conv,
    pub bytes: u64,
}

pub const HOP: usize = 1920;
pub const RATE: u32 = 48000;

impl Sound {
    pub fn load(path: &Path, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Sound> {
        let t0 = std::time::Instant::now();
        let st = SafeTensors::open(path).map_err(se)?;
        let k = K::new(gpu)?;
        let mut bytes = 0u64;
        let mut conv = |name: &str, transposed: bool| -> Result<Conv> {
            let vt = st.need(&format!("{name}.weight_v")).map_err(se)?;
            let sh: Vec<usize> = vt.shape.iter().map(|d| *d as usize).collect();
            let v = st.f32(&format!("{name}.weight_v")).map_err(se)?;
            let g = st.f32(&format!("{name}.weight_g")).map_err(se)?;
            let per = sh[1] * sh[2];
            let mut w = vec![0f32; v.len()];
            for o in 0..sh[0] {
                let row = &v[o * per..][..per];
                let n = row.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
                for (d, x) in w[o * per..][..per].iter_mut().zip(row) {
                    *d = (g[o] as f64 * *x as f64 / n) as f32;
                }
            }
            bytes += (w.len() * 4) as u64;
            let b = match st.tensor(&format!("{name}.bias")) {
                Some(_) => Some(DevBuf::from_f32(gpu, &st.f32(&format!("{name}.bias")).map_err(se)?)?),
                None => None,
            };
            let (co, ci) = if transposed { (sh[1], sh[0]) } else { (sh[0], sh[1]) };
            Ok(Conv { w: DevBuf::from_f32(gpu, &w)?, b, co, ci, k: sh[2] })
        };
        let snake = |name: &str| -> Result<Snake> {
            let a: Vec<f32> = st.f32(&format!("{name}.alpha")).map_err(se)?.iter().map(|x| x.exp()).collect();
            let b: Vec<f32> = st.f32(&format!("{name}.beta")).map_err(se)?.iter().map(|x| 1.0 / (x.exp() + 1e-9)).collect();
            Ok(Snake { alpha: DevBuf::from_f32(gpu, &a)?, inv_beta: DevBuf::from_f32(gpu, &b)? })
        };
        let conv1 = conv("decoder.conv1", false)?;
        let strides = [8usize, 6, 5, 4, 2];
        let mut blocks = Vec::new();
        for (i, s) in strides.iter().enumerate() {
            let p = format!("decoder.block.{i}");
            let mut units = Vec::new();
            for (j, dil) in [1usize, 3, 9].iter().enumerate() {
                let u = format!("{p}.res_unit{}", j + 1);
                units.push(Unit { s1: snake(&format!("{u}.snake1"))?, c1: conv(&format!("{u}.conv1"), false)?, s2: snake(&format!("{u}.snake2"))?,
                                  c2: conv(&format!("{u}.conv2"), false)?, dil: *dil });
            }
            blocks.push(Block { s: snake(&format!("{p}.snake1"))?, up: conv(&format!("{p}.conv_t1"), true)?, stride: *s, units });
        }
        let sn = snake("decoder.snake1")?;
        let conv2 = conv("decoder.conv2", false)?;
        gpu.sync()?;
        log(format!("cosmos3 sound: decoder {:.2} GiB float32 on {} in {:.1} s ({})", bytes as f64 / (1u64 << 30) as f64, gpu.name, t0.elapsed().as_secs_f64(),
                    if k.has_silo() { "the silo's convolutions" } else { "the shared convolutions" }));
        Ok(Sound { k, conv1, blocks, snake: sn, conv2, bytes })
    }

    fn snake(&self, s: &Snake, x: &DevBuf, c: usize, l: usize) -> Result<DevBuf> {
        let o = DevBuf::new(&self.k.gpu, c * l * 4)?;
        self.k.snake_beta(x.ptr(), c, l, s.alpha.ptr(), s.inv_beta.ptr(), o.ptr())?;
        Ok(o)
    }

    fn conv(&self, nsd: &Nsd, c: &Conv, x: &DevBuf, l: usize, dil: usize, pad: usize) -> Result<DevBuf> {
        let lo = l + 2 * pad - dil * (c.k - 1);
        let o = DevBuf::new(&self.k.gpu, c.co * lo * 4)?;
        let bias = c.b.as_ref().map_or(none(), |b| b.ptr() as P);
        if let Some(r) = self.k.conv1d(x.ptr(), c.ci, l, c.w.ptr(), c.co, c.k, bias, 1, dil, pad, o.ptr()) {
            r?;
            return Ok(o);
        }
        nsd.conv1d(x.ptr(), 1, c.ci, l, c.w.ptr(), c.co, c.k, c.b.as_ref().map_or(none(), |b| b.ptr() as P), 1, dil, pad, o.ptr(), lo)?;
        Ok(o)
    }

    /// Latents [64, S] (channels first) -> the waveform, two channels of 1920 S samples
    pub fn decode(&self, nsd: &Nsd, lat: &[f32], s: usize) -> Result<Vec<Vec<f32>>> {
        let gpu = &self.k.gpu;
        let x = DevBuf::from_f32(gpu, lat)?;
        let mut l = s;
        let mut x = self.conv(nsd, &self.conv1, &x, l, 1, 3)?;
        let mut c = self.conv1.co;
        for b in &self.blocks {
            let y = self.snake(&b.s, &x, c, l)?;
            let pad = b.stride.div_ceil(2);
            let lo = (l - 1) * b.stride - 2 * pad + b.up.k + b.stride % 2;
            let up = DevBuf::new(gpu, b.up.co * lo * 4)?;
            let bias = b.up.b.as_ref().map_or(none(), |b| b.ptr() as P);
            match self.k.deconv1d(y.ptr(), b.up.ci, l, b.up.w.ptr(), b.up.co, b.up.k, bias, b.stride, pad, b.stride % 2, up.ptr()) {
                Some(r) => r?,
                None => nsd.conv_transpose1d(y.ptr(), 1, b.up.ci, l, b.up.w.ptr(), b.up.co, b.up.k, b.up.b.as_ref().map_or(none(), |b| b.ptr() as P), b.stride, pad,
                                 up.ptr(), lo)?,
            }
            gpu.sync()?;
            drop(y);
            l = lo;
            c = b.up.co;
            x = up;
            for u in &b.units {
                let a = self.snake(&u.s1, &x, c, l)?;
                let a = self.conv(nsd, &u.c1, &a, l, u.dil, 3 * u.dil)?;
                let a = self.snake(&u.s2, &a, c, l)?;
                let a = self.conv(nsd, &u.c2, &a, l, 1, 0)?;
                self.k.add_f32(x.ptr(), a.ptr(), c * l)?;
                gpu.sync()?;
            }
        }
        let y = self.snake(&self.snake, &x, c, l)?;
        let o = self.conv(nsd, &self.conv2, &y, l, 1, 3)?;
        let v = o.to_f32()?;
        Ok((0..2).map(|ch| v[ch * l..][..l].iter().map(|x| x.clamp(-1.0, 1.0)).collect()).collect())
    }
}
