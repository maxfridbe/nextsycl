//! FLUX.2's VAE, both ways (black-forest-labs' autoencoder: 128 / 256 / 512 / 512 channels, 32 latent, its own file
//! names), channels-last half on the GPU. The transformer's side of it is patches: 2 x 2 latent pixels of 32 channels
//! side by side (feature c * 4 + dy * 2 + dx), normalized by the file's batch-norm statistics.
//!
//! ```text
//!   encode: RGB -> conv 128 -> 4 stages of 2 resnets, a stride-2 conv after the first three -> resnet, attention,
//!           resnet -> norm, silu, conv 64 -> 1x1 -> the first 32 channels (the posterior's mean) -> patches, (p - mean) / std
//!   decode: p * std + mean -> 1x1 -> conv 512 -> resnet, attention, resnet -> 4 stages of 3 resnets, 2x up + conv after
//!           the first three -> norm, silu, conv -> RGB in [-1, 1]
//! ```

use std::cell::Cell;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

use crate::dit::PATCH_IN;
use crate::ffi::{self, check};
use crate::mat::{ge, open};

const EPS: f32 = 1e-6;
const GROUPS: usize = 32;
const BN_EPS: f32 = 1e-4;
pub const CH: usize = 32;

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

/// One head of every channel over every pixel
struct Att {
    norm: Gn,
    q: Conv,
    k: Conv,
    v: Conv,
    o: Conv,
}

/// A stage at one size: its resnets, then the convolution that changes the size
struct Stage {
    resnets: Vec<Resnet>,
    resize: Option<Conv>,
}

/// The encoder or the decoder: the same parts, the middle after or before the stages
struct Half {
    conv_in: Conv,
    stages: Vec<Stage>,
    mid: (Resnet, Att, Resnet),
    norm: Gn,
    conv_out: Conv,
    /// the 1 x 1 convolution on the latents' side
    latent: Conv,
}

pub struct Vae {
    gpu: Arc<Gpu>,
    k: &'static ffi::Api,
    silo: Option<&'static ffi::Silo>,
    enc: Half,
    dec: Half,
    mean: Vec<f32>,
    std: Vec<f32>,
    /// a group norm's sums
    scratch: DevBuf,
}

struct Reader<'a> {
    st: &'a SafeTensors,
    nsd: &'a Nsd,
    k: &'static ffi::Api,
    bytes: Cell<u64>,
}

/// `v` as half on the card
fn halves(k: &ffi::Api, gpu: &Arc<Gpu>, v: &[f32]) -> Result<DevBuf> {
    let f = DevBuf::from_f32(gpu, v)?;
    let out = DevBuf::new(gpu, v.len() * 2)?;
    // SAFETY: as many floats in as halves out.
    check(unsafe { (k.to_half)(gpu.raw(), f.fp(), out.ptr(), v.len() as i64) }, "to half")?;
    gpu.sync()?;
    Ok(out)
}

impl Reader<'_> {
    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        self.st.f32(name).map_err(ge)
    }
    fn vec(&self, name: &str) -> Result<DevBuf> {
        let b = DevBuf::from_f32(&self.nsd.gpu, &self.floats(name)?)?;
        self.bytes.set(self.bytes.get() + b.len as u64);
        Ok(b)
    }
    fn conv(&self, p: &str) -> Result<Conv> {
        let s = self.st.need(&format!("{p}.weight")).map_err(ge)?.shape.clone();
        if s.len() != 4 {
            return Err(Error(format!("{p}: {s:?}, not a convolution")));
        }
        let w = halves(self.k, &self.nsd.gpu, &self.floats(&format!("{p}.weight"))?)?;
        self.bytes.set(self.bytes.get() + w.len as u64);
        Ok(Conv { w, b: self.vec(&format!("{p}.bias"))?, ci: s[1] as usize, co: s[0] as usize, k: s[3] as usize })
    }
    fn gn(&self, p: &str) -> Result<Gn> {
        Ok(Gn { w: self.vec(&format!("{p}.weight"))?, b: self.vec(&format!("{p}.bias"))? })
    }
    fn has(&self, name: &str) -> bool {
        self.st.tensor(name).is_some()
    }
    fn resnet(&self, p: &str) -> Result<Resnet> {
        let s = format!("{p}.nin_shortcut");
        Ok(Resnet {
            norm1: self.gn(&format!("{p}.norm1"))?,
            conv1: self.conv(&format!("{p}.conv1"))?,
            norm2: self.gn(&format!("{p}.norm2"))?,
            conv2: self.conv(&format!("{p}.conv2"))?,
            shortcut: if self.has(&format!("{s}.weight")) { Some(self.conv(&s)?) } else { None },
        })
    }
    fn half_net(&self, p: &str, latent: &str) -> Result<Half> {
        let (stage, resize) = if p == "encoder" { ("down", "downsample") } else { ("up", "upsample") };
        let mut stages = (0..4).map(|i| {
            let s = format!("{p}.{stage}.{i}");
            let n = (0..).take_while(|j| self.has(&format!("{s}.block.{j}.conv1.weight"))).count();
            let c = format!("{s}.{resize}.conv");
            Ok(Stage {
                resnets: (0..n).map(|j| self.resnet(&format!("{s}.block.{j}"))).collect::<Result<_>>()?,
                resize: if self.has(&format!("{c}.weight")) { Some(self.conv(&c)?) } else { None },
            })
        }).collect::<Result<Vec<_>>>()?;
        if p == "decoder" {
            stages.reverse(); // up.3 is the smallest picture, the first run
        }
        let a = format!("{p}.mid.attn_1");
        Ok(Half {
            conv_in: self.conv(&format!("{p}.conv_in"))?,
            stages,
            mid: (self.resnet(&format!("{p}.mid.block_1"))?,
                  Att { norm: self.gn(&format!("{a}.norm"))?, q: self.conv(&format!("{a}.q"))?, k: self.conv(&format!("{a}.k"))?, v: self.conv(&format!("{a}.v"))?,
                        o: self.conv(&format!("{a}.proj_out"))? },
                  self.resnet(&format!("{p}.mid.block_2"))?),
            norm: self.gn(&format!("{p}.norm_out"))?,
            conv_out: self.conv(&format!("{p}.conv_out"))?,
            latent: self.conv(&format!("{p}.{latent}"))?,
        })
    }
}

/// Bytes the largest step holds at a picture of `px` pixels: the decoder's last stage begins with 256 channels at full
/// size - a resnet's input, its norm and the 128-channel result - and the convolution's own copies
pub fn work_bytes(px: usize) -> u64 {
    (px * 2 * (256 + 256 + 128) * 2) as u64
}

impl Vae {
    pub fn load(file: &Path, nsd: &Nsd, log: &mut dyn FnMut(String)) -> Result<Vae> {
        let t0 = Instant::now();
        let st = open(file)?;
        if st.tensor("encoder.down.0.block.0.conv1.weight").is_none() || st.tensor("bn.running_mean").is_none() {
            return Err(Error(format!("{}: not FLUX.2's autoencoder (flux2-vae.safetensors)", file.display())));
        }
        let k = ffi::api()?;
        let r = Reader { st: &st, nsd, k, bytes: Cell::new(0) };
        let (enc, dec) = (r.half_net("encoder", "quant_conv")?, r.half_net("decoder", "post_quant_conv")?);
        let mean = r.floats("bn.running_mean")?;
        let std: Vec<f32> = r.floats("bn.running_var")?.iter().map(|v| (v + BN_EPS).sqrt()).collect();
        if mean.len() != PATCH_IN || std.len() != PATCH_IN || enc.latent.co != 2 * CH || dec.latent.ci != CH {
            return Err(Error(format!("{}: {} statistics, {} latent channels: FLUX.2's has {PATCH_IN} and {CH}", file.display(), mean.len(), dec.latent.ci)));
        }
        let silo = ffi::silo()?;
        // SAFETY: sizes asked for.
        let floats = unsafe { (k.group_norm_scratch)(GROUPS as i64).max(silo.map_or(0, |s| (s.gn_scratch)(GROUPS as i64))) };
        let scratch = DevBuf::f32(&nsd.gpu, floats as usize)?;
        log(format!("rmbg3 vae: FLUX.2's, both ways ({:.0} MB) on {} in {:.1} s", r.bytes.get() as f64 / 1e6, nsd.gpu.name, t0.elapsed().as_secs_f64()));
        Ok(Vae { gpu: nsd.gpu.clone(), k, silo, enc, dec, mean, std, scratch })
    }

    fn conv(&self, nsd: &Nsd, c: &Conv, x: &DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let out = DevBuf::new(&self.gpu, h * w * c.co * 2)?;
        nsd.conv2d(x.ptr(), Dt::F16, 1, h, w, c.ci, c.w.ptr(), c.co, c.k, c.b.ptr(), out.ptr())?;
        nsd.wait()?;
        Ok(out)
    }

    /// The group norm of x [px, c] (and SiLU after it when asked)
    fn norm(&self, x: &DevBuf, px: usize, c: usize, g: &Gn, silu: bool) -> Result<DevBuf> {
        let out = DevBuf::new(&self.gpu, px * c * 2)?;
        // SAFETY: a size check; px x c halves each way, c floats of weight and bias; the scratch is the larger of what the two
        // kernels ask for.
        let f = self.silo.filter(|s| unsafe { (s.gn_supported)(c as i64, GROUPS as i64) } == 1).map_or(self.k.group_norm, |s| s.group_norm);
        check(unsafe { f(self.gpu.raw(), x.ptr(), px as i64, c as i64, GROUPS as i64, EPS, g.w.fp(), g.b.fp(), silu as i32, out.ptr(), self.scratch.fp()) }, "group norm")?;
        self.gpu.sync()?;
        Ok(out)
    }

    /// x + conv(silu(gn(conv(silu(gn(x)))))), each intermediate let go as soon as the next is made
    fn resnet(&self, nsd: &Nsd, r: &Resnet, x: DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let px = h * w;
        let mut a = self.norm(&x, px, r.conv1.ci, &r.norm1, true)?;
        a = self.conv(nsd, &r.conv1, &a, h, w)?;
        a = self.norm(&a, px, r.conv1.co, &r.norm2, true)?;
        let out = self.conv(nsd, &r.conv2, &a, h, w)?;
        drop(a);
        let short = match &r.shortcut {
            Some(c) => self.conv(nsd, c, &x, h, w)?,
            None => x,
        };
        nsd.gate_add(out.ptr(), Dt::F16, px, r.conv2.co, short.ptr(), Dt::F16, none(), none())?;
        nsd.wait()?;
        Ok(out)
    }

    /// x + o(attention(q, k, v of gn(x))): two GEMMs and a softmax, a block of query rows at a time; v made transposed
    /// (its bias added after: each row of weights sums to 1)
    fn attention(&self, nsd: &Nsd, a: &Att, x: DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let (gpu, px, c) = (&self.gpu, h * w, a.o.ci);
        let n = self.norm(&x, px, c, &a.norm, false)?;
        let (q, k, vt) = (DevBuf::new(gpu, px * c * 2)?, DevBuf::new(gpu, px * c * 2)?, DevBuf::new(gpu, c * px * 2)?);
        nsd.linear(n.ptr(), Dt::F16, px, c, a.q.w.ptr(), c, a.q.b.ptr(), q.ptr(), Dt::F16)?;
        nsd.linear(n.ptr(), Dt::F16, px, c, a.k.w.ptr(), c, a.k.b.ptr(), k.ptr(), Dt::F16)?;
        nsd.linear(a.v.w.ptr(), Dt::F16, c, c, n.ptr(), px, none(), vt.ptr(), Dt::F16)?;
        let rows_max = ((256usize << 20) / (px * 4)).clamp(1, px);
        let scores = DevBuf::f32(gpu, rows_max * px)?;
        let probs = DevBuf::new(gpu, rows_max * px * 2)?;
        let o = DevBuf::new(gpu, px * c * 2)?;
        let scale = 1.0 / (c as f32).sqrt();
        let mut r0 = 0;
        while r0 < px {
            let rows = rows_max.min(px - r0);
            let qa: *const c_void = q.ptr().cast::<u16>().wrapping_add(r0 * c).cast();
            nsd.linear(qa, Dt::F16, rows, c, k.ptr(), px, none(), scores.ptr(), Dt::F32)?;
            // SAFETY: scores holds rows x px floats, probs as many halves.
            check(unsafe { (self.k.softmax_rows)(gpu.raw(), scores.fp(), rows as i64, px as i64, scale, probs.ptr()) }, "softmax")?;
            let oa: *mut c_void = o.ptr().cast::<u16>().wrapping_add(r0 * c).cast();
            nsd.linear(probs.ptr(), Dt::F16, rows, px, vt.ptr(), c, a.v.b.ptr(), oa, Dt::F16)?;
            r0 += rows;
        }
        nsd.linear(o.ptr(), Dt::F16, px, c, a.o.w.ptr(), c, a.o.b.ptr(), n.ptr(), Dt::F16)?;
        nsd.gate_add(x.ptr(), Dt::F16, px, c, n.ptr(), Dt::F16, none(), none())?;
        nsd.wait()?;
        Ok(x)
    }

    fn middle(&self, nsd: &Nsd, m: &(Resnet, Att, Resnet), x: DevBuf, h: usize, w: usize) -> Result<DevBuf> {
        let x = self.resnet(nsd, &m.0, x, h, w)?;
        let x = self.attention(nsd, &m.1, x, h, w)?;
        self.resnet(nsd, &m.2, x, h, w)
    }

    fn floats_of(&self, x: &DevBuf, n: usize) -> Result<Vec<f32>> {
        let f = DevBuf::f32(&self.gpu, n)?;
        // SAFETY: n halves in, n floats out.
        check(unsafe { (self.k.to_float)(self.gpu.raw(), x.ptr(), f.fp(), n as i64) }, "to float")?;
        f.to_f32()
    }

    /// The picture's patches [h/16 * w/16, 128] as the transformer reads them: RGB [h, w, 3] in [-1, 1], sides
    /// multiples of 16
    pub fn encode(&self, nsd: &Nsd, rgb: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let e = &self.enc;
        let (mut h, mut w) = (h, w);
        let mut x = self.conv(nsd, &e.conv_in, &halves(self.k, &self.gpu, rgb)?, h, w)?;
        for s in &e.stages {
            for r in &s.resnets {
                x = self.resnet(nsd, r, x, h, w)?;
            }
            if let Some(c) = &s.resize {
                let p = DevBuf::new(&self.gpu, (h + 1) * (w + 1) * c.ci * 2)?;
                // SAFETY: x holds h x w x ci halves, p a row and a column more.
                check(unsafe { (self.k.pad_br)(self.gpu.raw(), x.ptr(), h as i64, w as i64, c.ci as i64, p.ptr()) }, "pad")?;
                let out = DevBuf::new(&self.gpu, h / 2 * (w / 2) * c.co * 2)?;
                nsd.conv3d_ex(p.ptr(), Dt::F16, (1, h + 1, w + 1), c.ci, c.w.ptr(), c.co, (1, c.k, c.k), (1, 2, 2), c.b.ptr(), out.ptr())?;
                nsd.wait()?;
                x = out;
                h /= 2;
                w /= 2;
            }
        }
        let x = self.middle(nsd, &e.mid, x, h, w)?;
        let x = self.norm(&x, h * w, e.conv_out.ci, &e.norm, true)?;
        let x = self.conv(nsd, &e.conv_out, &x, h, w)?;
        let x = self.conv(nsd, &e.latent, &x, h, w)?;
        let v = self.floats_of(&x, h * w * 2 * CH)?;
        let ww = w / 2;
        Ok((0..h / 2 * ww * PATCH_IN).map(|i| {
            let (p, f) = (i / PATCH_IN, i % PATCH_IN);
            (v[((p / ww * 2 + f / 2 % 2) * w + p % ww * 2 + f % 2) * 2 * CH + f / 4] - self.mean[f]) / self.std[f]
        }).collect())
    }

    /// RGB [16 hh, 16 ww, 3] in [-1, 1] (unclamped) from the transformer's patches [hh * ww, 128]
    pub fn decode(&self, nsd: &Nsd, patches: &[f32], hh: usize, ww: usize) -> Result<Vec<f32>> {
        let d = &self.dec;
        let (mut h, mut w) = (2 * hh, 2 * ww);
        let mut z = vec![0f32; h * w * CH];
        for (i, v) in patches.iter().enumerate() {
            let (p, f) = (i / PATCH_IN, i % PATCH_IN);
            z[((p / ww * 2 + f / 2 % 2) * w + p % ww * 2 + f % 2) * CH + f / 4] = v * self.std[f] + self.mean[f];
        }
        let x = self.conv(nsd, &d.latent, &halves(self.k, &self.gpu, &z)?, h, w)?;
        let x = self.conv(nsd, &d.conv_in, &x, h, w)?;
        let mut x = self.middle(nsd, &d.mid, x, h, w)?;
        for s in &d.stages {
            for r in &s.resnets {
                x = self.resnet(nsd, r, x, h, w)?;
            }
            if let Some(c) = &s.resize {
                let u = DevBuf::new(&self.gpu, 4 * h * w * c.ci * 2)?;
                // SAFETY: x holds h x w x ci halves, u four times that.
                check(unsafe { (self.k.up2)(self.gpu.raw(), x.ptr(), h as i64, w as i64, c.ci as i64, u.ptr()) }, "upsample")?;
                nsd.wait()?;
                h *= 2;
                w *= 2;
                x = self.conv(nsd, c, &u, h, w)?;
            }
        }
        x = self.norm(&x, h * w, d.conv_out.ci, &d.norm, true)?;
        x = self.conv(nsd, &d.conv_out, &x, h, w)?;
        self.floats_of(&x, h * w * 3)
    }
}
