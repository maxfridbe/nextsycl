//! The VAE: diffusers' AutoencoderKLQwenImage with 4 input channels (RGBA), z_dim 16, 8x down - the Wan 2.1 video VAE's
//! layout with its causal 3-D convolutions. A layer is one frame, so the causal video parts reduce to their first chunk:
//! each 3x3x3 convolution is its last time slice (the two frames in front are zero padding), the time convolutions of the
//! up / down samplers are skipped (a first frame passes them unchanged). Everything is channels-last half on the GPU.
//!
//! ```text
//!   encode: RGBA [H, W, 4] in [-1, 1] -> 3x3 conv (96) -> down blocks (2 resnets each; 96, 192, 384, 384; a zero-padded
//!     stride-2 conv after the first three) -> middle (resnet, attention, resnet) -> rms norm, silu, 3x3 conv (32) -> 1x1
//!     conv; the mean is the first 16 channels, then (z - mean) / std
//!   decode: z * std + mean -> 1x1 conv -> 3x3 conv (384) -> middle -> 4 up blocks (3 resnets each; 384, 384, 192, 96; a
//!     nearest 2x and a 3x3 conv halving the channels after the first three) -> rms norm, silu, 3x3 conv -> RGBA
//! resnet: x + conv(silu(norm(conv(silu(norm(x)))))), a 1x1 conv on the shortcut when the width changes
//! ```

use std::path::Path;
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

use crate::ffi;

/// F.normalize's floor, as an epsilon on the mean square: never reached by real activations
const EPS: f32 = 1e-24;

struct Conv {
    w: DevBuf,
    b: DevBuf,
    ci: usize,
    co: usize,
    k: usize,
}

struct Resnet {
    norm1: DevBuf,
    conv1: Conv,
    norm2: DevBuf,
    conv2: Conv,
    shortcut: Option<Conv>,
}

struct Att {
    norm: DevBuf,
    qkv: DevBuf,
    qkv_b: DevBuf,
    proj: DevBuf,
    proj_b: DevBuf,
}

struct Mid {
    r0: Resnet,
    att: Att,
    r1: Resnet,
}

struct Up {
    resnets: Vec<Resnet>,
    resample: Option<Conv>,
}

struct Down {
    resnets: Vec<Resnet>,
    /// the zero-padded stride-2 conv
    resample: Option<Conv>,
}

struct Encoder {
    conv_in: Conv,
    downs: Vec<Down>,
    mid: Mid,
    norm_out: DevBuf,
    conv_out: Conv,
    quant: Conv,
}

pub struct Vae {
    gpu: Arc<Gpu>,
    enc: Option<Encoder>,
    post_quant: Conv,
    conv_in: Conv,
    mid: Mid,
    ups: Vec<Up>,
    norm_out: DevBuf,
    conv_out: Conv,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub z: usize,
}

fn ge(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

/// bf16 words as float32
fn bf16(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
}

impl Vae {
    /// From diffusion_pytorch_model.safetensors (bf16, diffusers' names) with its config.json beside it
    pub fn load(file: &Path, nsd: &Nsd, log: &mut dyn FnMut(String)) -> Result<Vae> {
        let t0 = std::time::Instant::now();
        let gpu = nsd.gpu.clone();
        let st = SafeTensors::open(file).map_err(ge)?;
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(file.with_file_name("config.json")).map_err(|e| Error(format!("the VAE's config.json: {e}")))?)
            .map_err(|e| Error(format!("the VAE's config.json: {e}")))?;
        let list = |k: &str| -> Result<Vec<f32>> {
            cfg[k].as_array().map(|a| a.iter().filter_map(|x| x.as_f64()).map(|x| x as f32).collect()).ok_or_else(|| Error(format!("the VAE's config.json has no {k}")))
        };
        let (mean, std) = (list("latents_mean")?, list("latents_std")?);
        let z = mean.len();
        // a weight as half on the GPU; a 5-D convolution's last time slice (the only one a first frame meets)
        let half = |name: &str| -> Result<(DevBuf, Vec<u64>)> {
            let t = st.need(name).map_err(ge)?;
            if t.dtype != "BF16" {
                return Err(Error(format!("{name}: {} weights are not read yet", t.dtype)));
            }
            let raw = st.read(t).map_err(ge)?;
            let (raw, shape) = if t.shape.len() == 5 {
                let (co, ci, kt, kh, kw) = (t.shape[0] as usize, t.shape[1] as usize, t.shape[2] as usize, t.shape[3] as usize, t.shape[4] as usize);
                let mut o = Vec::with_capacity(co * ci * kh * kw * 2);
                for oc in 0..co * ci {
                    let at = ((oc * kt + (kt - 1)) * kh * kw) * 2;
                    o.extend_from_slice(&raw[at..at + kh * kw * 2]);
                }
                (o, vec![co as u64, ci as u64, kh as u64, kw as u64])
            } else {
                (raw, t.shape.clone())
            };
            let n = raw.len() / 2;
            let src = DevBuf::new(&gpu, raw.len())?;
            src.write(0, &raw)?;
            let out = DevBuf::new(&gpu, n * 2)?;
            nsd.dequant(src.ptr(), 30, n, out.ptr(), Dt::F16)?;
            nsd.wait()?;
            Ok((out, shape))
        };
        let vecf = |name: &str| -> Result<DevBuf> {
            let t = st.need(name).map_err(ge)?;
            DevBuf::from_f32(&gpu, &bf16(&st.read(t).map_err(ge)?))
        };
        let conv = |p: &str| -> Result<Conv> {
            let (w, shape) = half(&format!("{p}.weight"))?;
            let (co, ci, k) = (shape[0] as usize, shape[1] as usize, *shape.last().unwrap_or(&1) as usize);
            Ok(Conv { w, b: vecf(&format!("{p}.bias"))?, ci, co, k })
        };
        let resnet = |p: &str| -> Result<Resnet> {
            Ok(Resnet {
                norm1: vecf(&format!("{p}.norm1.gamma"))?,
                conv1: conv(&format!("{p}.conv1"))?,
                norm2: vecf(&format!("{p}.norm2.gamma"))?,
                conv2: conv(&format!("{p}.conv2"))?,
                shortcut: if st.tensor(&format!("{p}.conv_shortcut.weight")).is_some() { Some(conv(&format!("{p}.conv_shortcut"))?) } else { None },
            })
        };
        let att = |p: &str| -> Result<Att> {
            Ok(Att { norm: vecf(&format!("{p}.norm.gamma"))?, qkv: half(&format!("{p}.to_qkv.weight"))?.0, qkv_b: vecf(&format!("{p}.to_qkv.bias"))?,
                     proj: half(&format!("{p}.proj.weight"))?.0, proj_b: vecf(&format!("{p}.proj.bias"))? })
        };
        let mid = |p: &str| -> Result<Mid> { Ok(Mid { r0: resnet(&format!("{p}.resnets.0"))?, att: att(&format!("{p}.attentions.0"))?, r1: resnet(&format!("{p}.resnets.1"))? }) };
        let mut ups = Vec::new();
        for i in 0.. {
            let p = format!("decoder.up_blocks.{i}");
            if st.tensor(&format!("{p}.resnets.0.conv1.weight")).is_none() {
                break;
            }
            let resnets = (0..3).map(|j| resnet(&format!("{p}.resnets.{j}"))).collect::<Result<Vec<_>>>()?;
            let rs = format!("{p}.upsamplers.0.resample.1");
            ups.push(Up { resnets, resample: if st.tensor(&format!("{rs}.weight")).is_some() { Some(conv(&rs)?) } else { None } });
        }
        let enc = if st.tensor("encoder.conv_in.weight").is_some() {
            // the flat down_blocks list: two resnets, then (but the last group) the resample
            let mut downs = Vec::new();
            let mut i = 0;
            loop {
                if st.tensor(&format!("encoder.down_blocks.{i}.conv1.weight")).is_none() {
                    break;
                }
                let resnets = vec![resnet(&format!("encoder.down_blocks.{i}"))?, resnet(&format!("encoder.down_blocks.{}", i + 1))?];
                let rs = format!("encoder.down_blocks.{}.resample.1", i + 2);
                let resample = if st.tensor(&format!("{rs}.weight")).is_some() { Some(conv(&rs)?) } else { None };
                i += 2 + resample.is_some() as usize;
                downs.push(Down { resnets, resample });
            }
            Some(Encoder { conv_in: conv("encoder.conv_in")?, downs, mid: mid("encoder.mid_block")?, norm_out: vecf("encoder.norm_out.gamma")?, conv_out: conv("encoder.conv_out")?, quant: conv("quant_conv")? })
        } else {
            None
        };
        let vae = Vae { gpu: gpu.clone(), enc, post_quant: conv("post_quant_conv")?, conv_in: conv("decoder.conv_in")?, mid: mid("decoder.mid_block")?, ups,
                        norm_out: vecf("decoder.norm_out.gamma")?, conv_out: conv("decoder.conv_out")?, mean, std, z };
        log(format!("qwen-image-layered vae: {} up blocks on {} in {:.1} s", vae.ups.len(), gpu.name, t0.elapsed().as_secs_f64()));
        Ok(vae)
    }

    fn conv(&self, nsd: &Nsd, c: &Conv, x: &DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let out = DevBuf::new(&self.gpu, h * w * c.co * 2)?;
        nsd.conv2d(x.ptr(), Dt::F16, 1, h, w, c.ci, c.w.ptr(), c.co, c.k, c.b.ptr(), out.ptr())?;
        Ok(out)
    }

    /// silu(rms norm(x) * gamma), a new buffer
    fn norm_silu(&self, nsd: &Nsd, x: &DevBuf, px: usize, c: usize, gamma: &DevBuf) -> Result<DevBuf> {
        let k = ffi::api()?;
        let out = DevBuf::new(&self.gpu, px * c * 2)?;
        nsd.rms_norm_mod(x.ptr(), Dt::F16, px, c, gamma.ptr(), EPS, none(), none(), none(), out.ptr(), Dt::F16)?;
        // SAFETY: px x c halves.
        ffi::check(unsafe { (k.silu)(self.gpu.raw(), out.ptr(), (px * c) as i64) }, "silu")?;
        Ok(out)
    }

    fn resnet(&self, nsd: &Nsd, r: &Resnet, x: &DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let px = h * w;
        let a = self.norm_silu(nsd, x, px, r.conv1.ci, &r.norm1)?;
        let b = self.conv(nsd, &r.conv1, &a, h, w)?;
        let a = self.norm_silu(nsd, &b, px, r.conv1.co, &r.norm2)?;
        let out = self.conv(nsd, &r.conv2, &a, h, w)?;
        match &r.shortcut {
            Some(c) => {
                let s = self.conv(nsd, c, x, h, w)?;
                nsd.gate_add(out.ptr(), Dt::F16, px, c.co, s.ptr(), Dt::F16, none(), none())?;
                nsd.wait()?;
            }
            None => {
                nsd.gate_add(out.ptr(), Dt::F16, px, r.conv2.co, x.ptr(), Dt::F16, none(), none())?;
                nsd.wait()?;
            }
        }
        Ok(out)
    }

    /// x + proj(attention(qkv(norm(x)))): one head of every channel over every pixel, as two GEMMs and a softmax, a block of
    /// query rows at a time (the fused kernel does not take one head of 384 features over this many keys). v is made
    /// transposed (W_v . norm(x)^T) so the second GEMM reads it as its weights; its bias is added after (each row of weights
    /// sums to 1).
    fn attention(&self, nsd: &Nsd, a: &Att, x: DevBuf, h: usize, w: usize, c: usize) -> Result<DevBuf> {
        let gpu = &self.gpu;
        let k = ffi::api()?;
        let px = h * w;
        let n = DevBuf::new(gpu, px * c * 2)?;
        nsd.rms_norm_mod(x.ptr(), Dt::F16, px, c, a.norm.ptr(), EPS, none(), none(), none(), n.ptr(), Dt::F16)?;
        let wpart = |i: usize| -> *const std::ffi::c_void { a.qkv.ptr().cast::<u16>().wrapping_add(i * c * c).cast() };
        let bpart = |i: usize| -> *const std::ffi::c_void { a.qkv_b.fp().wrapping_add(i * c).cast_const().cast() };
        let (q, kk, vt) = (DevBuf::new(gpu, px * c * 2)?, DevBuf::new(gpu, px * c * 2)?, DevBuf::new(gpu, c * px * 2)?);
        nsd.linear(n.ptr(), Dt::F16, px, c, wpart(0), c, bpart(0), q.ptr(), Dt::F16)?;
        nsd.linear(n.ptr(), Dt::F16, px, c, wpart(1), c, bpart(1), kk.ptr(), Dt::F16)?;
        nsd.linear(wpart(2), Dt::F16, c, c, n.ptr(), px, none(), vt.ptr(), Dt::F16)?;
        let rows_max = ((256usize << 20) / (px * 4)).clamp(1, px);
        let scores = DevBuf::f32(gpu, rows_max * px)?;
        let probs = DevBuf::new(gpu, rows_max * px * 2)?;
        let o = DevBuf::new(gpu, px * c * 2)?;
        let scale = 1.0 / (c as f32).sqrt();
        let mut r0 = 0;
        while r0 < px {
            let rows = rows_max.min(px - r0);
            let qa: *const std::ffi::c_void = q.ptr().cast::<u16>().wrapping_add(r0 * c).cast();
            nsd.linear(qa, Dt::F16, rows, c, kk.ptr(), px, none(), scores.ptr(), Dt::F32)?;
            // SAFETY: scores holds rows x px floats, probs as many halves.
            ffi::check(unsafe { (k.softmax_rows)(gpu.raw(), scores.fp(), rows as i64, px as i64, scale, probs.ptr()) }, "softmax")?;
            let oa: *mut std::ffi::c_void = o.ptr().cast::<u16>().wrapping_add(r0 * c).cast();
            nsd.linear(probs.ptr(), Dt::F16, rows, px, vt.ptr(), c, bpart(2), oa, Dt::F16)?;
            r0 += rows;
        }
        nsd.linear(o.ptr(), Dt::F16, px, c, a.proj.ptr(), c, a.proj_b.fp().cast_const().cast(), n.ptr(), Dt::F16)?;
        nsd.gate_add(x.ptr(), Dt::F16, px, c, n.ptr(), Dt::F16, none(), none())?;
        nsd.wait()?;
        Ok(x)
    }

    fn middle(&self, nsd: &Nsd, m: &Mid, x: &DevBuf, h: usize, w: usize, c: usize) -> Result<DevBuf> {
        let x = self.resnet(nsd, &m.r0, x, h, w)?;
        let x = self.attention(nsd, &m.att, x, h, w, c)?;
        self.resnet(nsd, &m.r1, &x, h, w)
    }

    /// RGBA bytes [H, W, 4] (straight alpha) of the latents float32 [h * w, z] (channels last, the normalized ones the
    /// transformer makes; h, w = H / 8, W / 8)
    pub fn decode(&self, nsd: &Nsd, lat: &[f32], h: usize, w: usize) -> Result<Vec<u8>> {
        let gpu = &self.gpu;
        let k = ffi::api()?;
        let (img, ph, pw) = self.decode_half(nsd, lat, h, w)?;
        let rgba = DevBuf::new(gpu, ph * pw * 4)?;
        // SAFETY: ph x pw x 4 halves in, as many bytes out.
        ffi::check(unsafe { (k.to_rgba8)(gpu.raw(), img.ptr(), ph as i64, pw as i64, rgba.ptr().cast()) }, "to rgba")?;
        gpu.sync()?;
        let mut out = vec![0u8; ph * pw * 4];
        rgba.read(0, &mut out)?;
        Ok(out)
    }

    /// The decoded picture as float32 [H, W, 4] in [-1, 1] (not clamped; the checks compare these)
    pub fn decode_f32(&self, nsd: &Nsd, lat: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let gpu = &self.gpu;
        let k = ffi::api()?;
        let (img, ph, pw) = self.decode_half(nsd, lat, h, w)?;
        let f = DevBuf::f32(gpu, ph * pw * 4)?;
        // SAFETY: ph x pw x 4 values each way.
        ffi::check(unsafe { (k.to_float)(gpu.raw(), img.ptr(), f.fp(), (ph * pw * 4) as i64) }, "to float")?;
        gpu.sync()?;
        f.to_f32()
    }

    fn decode_half(&self, nsd: &Nsd, lat: &[f32], h: usize, w: usize) -> Result<(DevBuf, usize, usize)> {
        let gpu = &self.gpu;
        let k = ffi::api()?;
        let z = self.z;
        let zl: Vec<f32> = lat.iter().enumerate().map(|(i, v)| v * self.std[i % z] + self.mean[i % z]).collect();
        let zf = DevBuf::from_f32(gpu, &zl)?;
        let x = DevBuf::new(gpu, zl.len() * 2)?;
        // SAFETY: h x w x z values each way.
        ffi::check(unsafe { (k.to_half)(gpu.raw(), zf.fp(), x.ptr(), zl.len() as i64) }, "to half")?;
        let x = self.conv(nsd, &self.post_quant, &x, h, w)?;
        let x = self.conv(nsd, &self.conv_in, &x, h, w)?;
        let cm = self.conv_in.co;
        let mut x = self.middle(nsd, &self.mid, &x, h, w, cm)?;
        let (mut h, mut w) = (h, w);
        for up in &self.ups {
            for r in &up.resnets {
                x = self.resnet(nsd, r, &x, h, w)?;
            }
            if let Some(c) = &up.resample {
                let u = DevBuf::new(gpu, 4 * h * w * c.ci * 2)?;
                // SAFETY: x holds h x w x ci halves, u four times that.
                ffi::check(unsafe { (k.up2)(gpu.raw(), x.ptr(), h as i64, w as i64, c.ci as i64, u.ptr()) }, "upsample")?;
                nsd.wait()?;
                x = self.conv(nsd, c, &u, 2 * h, 2 * w)?;
                h *= 2;
                w *= 2;
            }
        }
        let a = self.norm_silu(nsd, &x, h * w, self.conv_out.ci, &self.norm_out)?;
        let img = self.conv(nsd, &self.conv_out, &a, h, w)?;
        nsd.wait()?;
        Ok((img, h, w))
    }

    /// Normalized latents float32 [h * w, z] (h, w = H / 8, W / 8) of a picture: RGBA float32 [H, W, 4] in [-1, 1]
    pub fn encode(&self, nsd: &Nsd, rgba: &[f32], hh: usize, ww: usize) -> Result<Vec<f32>> {
        let e = self.enc.as_ref().ok_or_else(|| Error("this VAE file has no encoder".into()))?;
        let gpu = &self.gpu;
        let k = ffi::api()?;
        let xf = DevBuf::from_f32(gpu, rgba)?;
        let xh = DevBuf::new(gpu, rgba.len() * 2)?;
        // SAFETY: H x W x 4 values each way.
        ffi::check(unsafe { (k.to_half)(gpu.raw(), xf.fp(), xh.ptr(), rgba.len() as i64) }, "to half")?;
        let mut x = self.conv(nsd, &e.conv_in, &xh, hh, ww)?;
        let (mut h, mut w) = (hh, ww);
        for d in &e.downs {
            for r in &d.resnets {
                x = self.resnet(nsd, r, &x, h, w)?;
            }
            if let Some(c) = &d.resample {
                let p = DevBuf::new(gpu, (h + 1) * (w + 1) * c.ci * 2)?;
                // SAFETY: x holds h x w x ci halves, p (h + 1) x (w + 1) x ci.
                ffi::check(unsafe { (k.pad_br)(gpu.raw(), x.ptr(), h as i64, w as i64, c.ci as i64, p.ptr()) }, "pad")?;
                let out = DevBuf::new(gpu, (h / 2) * (w / 2) * c.co * 2)?;
                nsd.conv3d_ex(p.ptr(), Dt::F16, (1, h + 1, w + 1), c.ci, c.w.ptr(), c.co, (1, 3, 3), (1, 2, 2), c.b.ptr(), out.ptr())?;
                nsd.wait()?;
                x = out;
                h /= 2;
                w /= 2;
            }
        }
        let cm = e.mid.r0.conv2.co;
        let x = self.middle(nsd, &e.mid, &x, h, w, cm)?;
        let a = self.norm_silu(nsd, &x, h * w, e.conv_out.ci, &e.norm_out)?;
        let x = self.conv(nsd, &e.conv_out, &a, h, w)?;
        let x = self.conv(nsd, &e.quant, &x, h, w)?;
        let zc = e.quant.co;
        let f = DevBuf::f32(gpu, h * w * zc)?;
        // SAFETY: h x w x zc values each way.
        ffi::check(unsafe { (k.to_float)(gpu.raw(), x.ptr(), f.fp(), (h * w * zc) as i64) }, "to float")?;
        gpu.sync()?;
        let all = f.to_f32()?;
        let z = self.z;
        Ok((0..h * w).flat_map(|p| (0..z).map(move |c| (p, c))).map(|(p, c)| (all[p * zc + c] - self.mean[c]) / self.std[c]).collect())
    }
}
