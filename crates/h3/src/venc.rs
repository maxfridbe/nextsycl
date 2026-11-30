//! The video encoder: pictures [frames, H, W, 3] in [0, 1] -> normalized latents [24, T, H/16, W/16] - what turns a
//! keyframe picture, or the last frames of a previous clip (a motion guide), into the latents the denoiser is
//! conditioned on.
//!
//! A 3-D causal convolution network (ComfyUI `ldm/minimax/vae.py`, `EncoderFCN3D`): six levels of two residual
//! blocks (GroupNorm per frame + SiLU + 3x3x3 convolution, twice), 128 to 1024 channels, downsampling 16x in space
//! and 4x in time. "Causal": along time a convolution only sees the present and the past (two zero frames in
//! front); in space the border is reflected. Then a 1x1x1 convolution, the first 24 of its 48 channels (the
//! mean), normalized by the latent statistics.
//!
//! Pieces as the reference cuts them: 17-frame clips (the last one padded by repeating its last frame; three
//! latent frames dropped from the end of the whole), 256 x 256 pixel tiles cross-faded in latent space.

use std::sync::Arc;

use crate::device::{Device, Tensor};
use crate::dit::host;
use crate::dtype::DType;
use crate::safetensors::Checkpoint;
use crate::{Error, Result};

const GROUPS: i64 = 32;
const EPS: f32 = 1e-6;
const SPACE_DOWN: [usize; 6] = [2, 2, 2, 2, 1, 1];
const TIME_DOWN: [usize; 6] = [1, 2, 2, 1, 1, 1];
const CLIP: usize = 17;
const TOKEN_DROP: usize = 3;
const TILE: usize = 256;
const TILE_OVERLAP_MIN: usize = 64;
const RATIO: usize = 16;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

struct C3 {
    /// [co, ci, k, k, k] in the activations' type
    w: Tensor,
    b: Tensor,
    co: usize,
    k: usize,
}

struct Norm {
    w: Tensor,
    b: Tensor,
}

struct Res {
    norm1: Norm,
    conv1: C3,
    norm2: Norm,
    conv2: C3,
    nin: Option<C3>,
}

struct Level {
    blocks: Vec<Res>,
    down: Option<C3>,
    space: usize,
    time: usize,
}

/// H3's latent statistics (ComfyUI `comfy/ldm/minimax/vae.py` LATENTS_MEAN / LATENTS_STD), for VAE files without them
pub const LATENTS_MEAN: [f32; 24] = [
    0.858_090_34, -0.960_659_15, 1.066_164, -0.509_032_5, -0.272_758_2, -1.367_541_4, -0.255_325_5, -0.269_075_55, -0.537_684_1, -0.046_409_73,
    0.665_737, 0.196_901_28, -0.546_060_8, -0.403_534_2, -0.236_830_25, 0.259_284_53, -0.301_339_45, 0.211_341_99, -1.120_684_9, 0.358_193_34,
    -0.042_251_438, 0.260_483, 0.228_640_93, 0.705_603_2,
];
pub const LATENTS_STD: [f32; 24] = [
    1.222_377_4, 1.276_726_4, 1.683_177_5, 1.754_945_5, 1.563_621_6, 2.194_143_5, 0.965_313_8, 1.056_988_6, 0.841_948_9, 0.772_995_3, 1.895_593_8,
    0.946_841_8, 0.799_680_95, 0.449_889, 0.719_74, 0.693_629_3, 2.961_095, 2.769_42, 3.049_618_5, 2.108_805_4, 3.276_226_3, 3.162_735_7,
    2.281_681_3, 2.612_784_4,
];

pub struct VideoEncoder {
    dev: Arc<Device>,
    dt: DType,
    conv_in: C3,
    levels: Vec<Level>,
    norm_out: Norm,
    conv_out: C3,
    quant_w: Vec<f32>,
    quant_b: Vec<f32>,
    mean: Vec<f32>,
    std: Vec<f32>,
    /// the H3 video silo's padding (with the norm folded in) and the queue its kernels take, when the engine has the silo
    /// and this device is on that queue (the queue as an address)
    silo: Option<(&'static crate::fastvae::Kernels, usize)>,
    /// the silo padding's statistics scratch (float32), grown to the largest call
    scratch: std::sync::Mutex<Option<Tensor>>,
    /// NSD_PROFILE: seconds per kind of call (a wait after each), reported after an encode
    prof: Option<std::sync::Mutex<std::collections::BTreeMap<String, (usize, f64)>>>,
}

/// A volume [t, h, w, c] channels-last on the device.
struct V {
    x: Tensor,
    t: usize,
    h: usize,
    w: usize,
    c: usize,
}

fn f32_dev(dev: &Arc<Device>, v: &[f32]) -> Result<Tensor> {
    Tensor::from_bytes(dev, DType::F32, &[v.len()], &v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>())
}

impl VideoEncoder {
    pub fn load(dev: &Arc<Device>, ck: &Checkpoint) -> Result<VideoEncoder> {
        let dt = DType::F16;
        let conv = |p: &str| -> Result<C3> {
            let e = ck.get(&format!("{p}.weight"))?;
            let w = host(ck, &format!("{p}.weight"))?;
            Ok(C3 {
                w: Tensor::from_bytes(dev, dt, &e.shape, &w.iter().flat_map(|f| crate::dtype::f32_to_f16(*f).to_le_bytes()).collect::<Vec<u8>>())?,
                b: f32_dev(dev, &host(ck, &format!("{p}.bias"))?)?,
                co: e.shape[0],
                k: e.shape[2],
            })
        };
        let norm = |p: &str| -> Result<Norm> { Ok(Norm { w: f32_dev(dev, &host(ck, &format!("{p}.weight"))?)?, b: f32_dev(dev, &host(ck, &format!("{p}.bias"))?)? }) };
        let mut levels = Vec::new();
        for (i, (space, time)) in SPACE_DOWN.iter().zip(TIME_DOWN).enumerate() {
            let mut blocks = Vec::new();
            for j in 0.. {
                let p = format!("encoder.down.{i}.block.{j}");
                if !ck.entries.contains_key(&format!("{p}.conv1.weight")) {
                    break;
                }
                blocks.push(Res {
                    norm1: norm(&format!("{p}.norm1"))?,
                    conv1: conv(&format!("{p}.conv1"))?,
                    norm2: norm(&format!("{p}.norm2"))?,
                    conv2: conv(&format!("{p}.conv2"))?,
                    nin: match ck.entries.contains_key(&format!("{p}.nin_shortcut.weight")) {
                        true => Some(conv(&format!("{p}.nin_shortcut"))?),
                        false => None,
                    },
                });
            }
            let down = match space * time > 1 {
                true => Some(conv(&format!("encoder.down.{i}.downsample.conv"))?),
                false => None,
            };
            levels.push(Level { blocks, down, space: *space, time });
        }
        if levels.iter().any(|l| l.blocks.is_empty()) {
            return Err(Error(format!("{}: no video encoder (the encoder.down.* weights)", ck.path.display())));
        }
        Ok(VideoEncoder {
            dev: dev.clone(),
            dt,
            conv_in: conv("encoder.conv_in")?,
            levels,
            norm_out: norm("encoder.norm_out")?,
            conv_out: conv("encoder.conv_out")?,
            quant_w: host(ck, "quant_conv.weight")?,
            quant_b: host(ck, "quant_conv.bias")?,
            // MiniMax-H3-Image's VAE file carries no statistics: H3's (ComfyUI's LATENTS_MEAN / LATENTS_STD) then
            mean: if ck.entries.contains_key("latents_mean") { host(ck, "latents_mean")? } else { LATENTS_MEAN.to_vec() },
            std: if ck.entries.contains_key("latents_std") { host(ck, "latents_std")? } else { LATENTS_STD.to_vec() },
            silo: crate::fastvae::kernels().zip(dev.queue().map(|q| q as usize)),
            scratch: std::sync::Mutex::new(None),
            prof: std::env::var_os("NSD_PROFILE").map(|_| std::sync::Mutex::new(std::collections::BTreeMap::new())),
        })
    }

    /// NSD_PROFILE: the call `what` since `t0` (after a wait)
    fn lap(&self, what: String, t0: std::time::Instant) -> Result<()> {
        if let Some(p) = &self.prof {
            self.dev.wait()?;
            let mut m = p.lock().unwrap_or_else(|e| e.into_inner());
            let e = m.entry(what).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += t0.elapsed().as_secs_f64();
        }
        Ok(())
    }

    fn vol(&self, t: usize, h: usize, w: usize, c: usize) -> Result<V> {
        Ok(V { x: Tensor::new(&self.dev, self.dt, &[t * h * w, c])?, t, h, w, c })
    }

    /// The causal convolution: pad (zeros in front along time, reflected border in space), then convolve.
    fn conv(&self, v: &V, c: &C3, pad: (usize, usize, usize, usize, usize), stride: (usize, usize)) -> Result<V> {
        self.conv_n(v, None, c, pad, stride)
    }

    /// As `conv`, with the GroupNorm + SiLU `norm` before it: on the H3 video silo the norm is written straight into the
    /// padded volume (one kernel pass for both), else the shared kernels' norm and then the padding
    fn conv_n(&self, v: &V, norm: Option<&Norm>, c: &C3, (front, top, bottom, left, right): (usize, usize, usize, usize, usize), (st, ss): (usize, usize))
              -> Result<V> {
        let d = &self.dev;
        let code = self.dt.kernel_code()?;
        let padding = front + top + bottom + left + right > 0;
        let silo = self.silo.filter(|_| padding && self.dt == DType::F16 && v.c.is_multiple_of(8));
        let normed;
        let v = match (norm, silo) {
            (Some(n), None) => {
                normed = self.norm_silu(v, n)?;
                &normed
            }
            _ => v,
        };
        if self.prof.is_some() {
            self.dev.wait()?;
        }
        let t0 = std::time::Instant::now();
        let padded;
        let src = if padding {
            padded = self.vol(v.t + front, v.h + top + bottom, v.w + left + right, v.c)?;
            match silo {
                Some((k8, queue)) => {
                    let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
                    // SAFETY: plain query of sizes.
                    let need = unsafe { (k8.norm_pad_scratch)(v.t as i64, v.c as i64, GROUPS) } as usize;
                    if guard.as_ref().is_none_or(|t| t.elements() < need) {
                        *guard = Some(Tensor::new(d, DType::F32, &[need])?);
                    }
                    let sc = guard.as_ref().ok_or("the encoder's statistics scratch")?;
                    // SAFETY: device buffers of this device (on the silo's queue), sized as declared; the norm vectors float32 [c].
                    let rc = unsafe {
                        (k8.norm_pad)(queue as *mut std::ffi::c_void, v.x.buf.ptr(), v.t as i64, v.h as i64, v.w as i64, v.c as i64, GROUPS,
                                      norm.map_or(std::ptr::null(), |n| n.w.buf.ptr().cast()), norm.map_or(std::ptr::null(), |n| n.b.buf.ptr().cast()),
                                      EPS, sc.buf.ptr().cast(), sc.elements() as i64, front as i64, top as i64, bottom as i64, left as i64, right as i64,
                                      padded.x.buf.ptr())
                    };
                    k8.check(rc, "the encoder's padding (silo)")?;
                    self.lap(format!("{}pad {} (silo)", if norm.is_some() { "norm + " } else { "" }, v.c), t0)?;
                }
                None => {
                    // SAFETY: device buffers of this device, sized as declared.
                    let rc = unsafe {
                        (d.api.pad3d)(d.ctx, v.x.buf.ptr(), code, v.t as i64, v.h as i64, v.w as i64, v.c as i64, front as i64, top as i64, bottom as i64,
                                      left as i64, right as i64, padded.x.buf.ptr())
                    };
                    d.check(rc)?;
                    self.lap(format!("pad {}", v.c), t0)?;
                }
            }
            &padded
        } else {
            v
        };
        let (to, ho, wo) = ((src.t - c.k) / st + 1, (src.h - c.k) / ss + 1, (src.w - c.k) / ss + 1);
        let out = self.vol(to, ho, wo, c.co)?;
        let t1 = std::time::Instant::now();
        // SAFETY: as above; w [co, ci, k, k, k].
        let rc = unsafe {
            (d.api.conv3d_ex)(d.ctx, src.x.buf.ptr(), code, src.t as i64, src.h as i64, src.w as i64, src.c as i64, c.w.buf.ptr(), c.co as i64,
                              c.k as i64, c.k as i64, c.k as i64, st as i64, ss as i64, ss as i64, c.b.buf.ptr().cast(), out.x.buf.ptr())
        };
        d.check(rc)?;
        self.lap(format!("conv {}->{} k{} s{st}x{ss} {}x{}x{}", src.c, c.co, c.k, src.t, src.h, src.w), t1)?;
        Ok(out)
    }

    /// a 3x3x3 causal convolution with the default padding (one in space, two frames in front)
    fn conv3(&self, v: &V, c: &C3) -> Result<V> {
        self.norm_conv3(v, None, c)
    }

    /// GroupNorm + SiLU, then `conv3`
    fn norm_conv3(&self, v: &V, norm: Option<&Norm>, c: &C3) -> Result<V> {
        let p = c.k / 2;
        self.conv_n(v, norm, c, (2 * p, p, p, p, p), (1, 1))
    }

    fn norm_silu(&self, v: &V, n: &Norm) -> Result<V> {
        let y = self.vol(v.t, v.h, v.w, v.c)?;
        let t0 = std::time::Instant::now();
        let d = &self.dev;
        // SAFETY: as in `conv`; the norm vectors float32 [c].
        let rc = unsafe {
            (d.api.group_norm_silu)(d.ctx, v.x.buf.ptr(), self.dt.kernel_code()?, v.t as i64, (v.h * v.w) as i64, v.c as i64, GROUPS, n.w.buf.ptr().cast(),
                                    n.b.buf.ptr().cast(), EPS, std::ptr::null(), std::ptr::null(), y.x.buf.ptr())
        };
        d.check(rc)?;
        self.lap(format!("norm {}", v.c), t0)?;
        Ok(y)
    }

    /// One piece through the network: normalized pixels [t, h, w, 3] -> the 48 moments [t', h/16, w/16, 48].
    fn moments(&self, px: &[f32], t: usize, h: usize, w: usize) -> Result<Moments> {
        let bytes: Vec<u8> = px.iter().flat_map(|f| crate::dtype::f32_to_f16(*f).to_le_bytes()).collect();
        let mut v = V { x: Tensor::from_bytes(&self.dev, self.dt, &[t * h * w, 3], &bytes)?, t, h, w, c: 3 };
        v = self.conv3(&v, &self.conv_in)?;
        for l in &self.levels {
            for b in &l.blocks {
                let hh = self.norm_conv3(&v, Some(&b.norm1), &b.conv1)?;
                let sc = match &b.nin {
                    Some(n) => self.conv(&v, n, (0, 0, 0, 0, 0), (1, 1))?,
                    None => v,
                };
                let out = self.norm_conv3(&hh, Some(&b.norm2), &b.conv2)?;
                crate::ops::add(&out.x, &sc.x)?;
                v = out;
            }
            if let Some(dc) = &l.down {
                // two zero frames in front; for a stride-2 space, the border reflected on the right and bottom only
                let pad = if l.space == 2 { (2, 0, 1, 0, 1) } else { (2, 0, 0, 0, 0) };
                v = self.conv(&v, dc, pad, (l.time, l.space))?;
            }
        }
        let v = self.norm_conv3(&v, Some(&self.norm_out), &self.conv_out)?;
        let (t2, h2, w2) = (v.t, v.h, v.w);
        Ok((v.x.to_f32()?, t2, h2, w2))
    }

    /// Pixels [frames, H, W, 3] in [0, 1] (H, W multiples of 16) -> normalized latents [24, T, H/16, W/16] and T.
    pub fn encode(&self, px: &[f32], frames: usize, h: usize, w: usize, tick: &mut dyn FnMut() -> Result<()>) -> Result<(Vec<f32>, usize)> {
        self.encode_with(px, frames, h, w, None, tick)
    }

    /// As `encode`; `sample`: a draw from the posterior instead of its mean - mean + exp(logvar / 2) x noise, the noise
    /// torch.randn's on the CPU from that seed over [1, 24, T, H/16, W/16] (as Diffusers' encode(...).sample(generator)
    /// draws it: Open-H3-Regenerate-2K's draft latent)
    pub fn encode_with(&self, px: &[f32], frames: usize, h: usize, w: usize, sample: Option<u64>, tick: &mut dyn FnMut() -> Result<()>)
                       -> Result<(Vec<f32>, usize)> {
        if !h.is_multiple_of(RATIO) || !w.is_multiple_of(RATIO) || px.len() != frames * h * w * 3 {
            return Err(Error(format!("encode: {} values for {frames} frames of {w}x{h} (multiples of 16)", px.len())));
        }
        let norm: Vec<f32> = px.iter().enumerate().map(|(i, v)| (v - IMAGENET_MEAN[i % 3]) / IMAGENET_STD[i % 3]).collect();
        let frame = h * w * 3;
        let (lh, lw) = (h / RATIO, w / RATIO);
        // the 48 moments [T, lh, lw, 48] of the whole
        let mut all: Vec<f32> = Vec::new();
        let mut total_t = 0;
        let clips: Vec<(usize, usize)> = if frames == 1 { vec![(0, 1)] } else { (0..frames.div_ceil(CLIP)).map(|i| (i * CLIP, CLIP)).collect() };
        for (start, len) in clips {
            // the clip, its last frame repeated to the full length
            let mut clip = Vec::with_capacity(len * frame);
            for k in 0..len {
                let f = (start + k).min(frames - 1);
                clip.extend_from_slice(&norm[f * frame..(f + 1) * frame]);
            }
            let (m, ct) = self.tiled(&clip, len, h, w, tick)?;
            all.extend(m);
            total_t += ct;
        }
        if let Some(p) = &self.prof {
            let mut m = p.lock().unwrap_or_else(|e| e.into_inner());
            let mut rows: Vec<_> = m.iter().map(|(k, (n, s))| (*s, *n, k.clone())).collect();
            rows.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (s, n, k) in rows {
                eprintln!("venc profile: {k:40} {n:5} calls {s:8.2} s");
            }
            m.clear();
        }
        let keep_t = if frames == 1 { 1 } else { total_t - TOKEN_DROP };
        // the 1x1x1 convolution, the mean (first 24 channels), normalized; to [24, T, lh, lw]
        let n = lh * lw;
        let mut z = vec![0f32; 24 * keep_t * n];
        let first_t = if frames == 1 { total_t - 1 } else { 0 };
        let eps = sample.map(|seed| crate::noise::Mt19937::new(seed).randn(24 * keep_t * n));
        for t in 0..keep_t {
            for i in 0..n {
                let m = &all[((first_t + t) * n + i) * 48..][..48];
                let q = |o: usize| self.quant_b[o] + self.quant_w[o * 48..(o + 1) * 48].iter().zip(m).map(|(a, b)| a * b).sum::<f32>();
                for o in 0..24 {
                    let j = (o * keep_t + t) * n + i;
                    let mut v = q(o);
                    if let Some(e) = &eps {
                        v += (0.5 * q(24 + o).clamp(-30.0, 20.0)).exp() * e[j];
                    }
                    z[j] = (v - self.mean[o]) / self.std[o];
                }
            }
        }
        Ok((z, keep_t))
    }

    /// One picture (H, W multiples of 16; RGB [H, W, 3] in [0, 1]) -> the 48 moments after the 1x1x1 convolution,
    /// not normalized: [48, H/16, W/16], the posterior's mean (the first 24) and log-variance (the last 24) - what
    /// P-H3-Image samples an edit's conditioning from.
    pub fn moments_of_picture(&self, px: &[f32], h: usize, w: usize, tick: &mut dyn FnMut() -> Result<()>) -> Result<Vec<f32>> {
        if !h.is_multiple_of(RATIO) || !w.is_multiple_of(RATIO) || px.len() != h * w * 3 {
            return Err(Error(format!("moments: {} values for a {w}x{h} picture (multiples of 16)", px.len())));
        }
        let norm: Vec<f32> = px.iter().enumerate().map(|(i, v)| (v - IMAGENET_MEAN[i % 3]) / IMAGENET_STD[i % 3]).collect();
        let (all, t) = self.tiled(&norm, 1, h, w, tick)?;
        let n = (h / RATIO) * (w / RATIO);
        let last = &all[(t - 1) * n * 48..t * n * 48];
        let mut z = vec![0f32; 48 * n];
        for i in 0..n {
            let m = &last[i * 48..][..48];
            for o in 0..48 {
                z[o * n + i] = self.quant_b[o] + self.quant_w[o * 48..(o + 1) * 48].iter().zip(m).map(|(a, b)| a * b).sum::<f32>();
            }
        }
        Ok(z)
    }

    /// The latent statistics the conditioning is normalized by: (mean, std), 24 each
    pub fn latent_stats(&self) -> (&[f32], &[f32]) {
        (&self.mean, &self.std)
    }

    /// One temporal clip through spatial tiles of 256 px, cross-faded in latent space: [t', lh, lw, 48].
    fn tiled(&self, clip: &[f32], t: usize, h: usize, w: usize, tick: &mut dyn FnMut() -> Result<()>) -> Result<(Vec<f32>, usize)> {
        let (ys, yo) = split_tiles(h);
        let (xs, xo) = split_tiles(w);
        let (th, tw) = (h.min(TILE), w.min(TILE));
        let (lh, lw) = (h / RATIO, w / RATIO);
        let mut rows: Vec<Vec<Moments>> = Vec::new();
        let mut tt = 0;
        for &y0 in &ys {
            let mut row = Vec::new();
            for &x0 in &xs {
                let mut tile = Vec::with_capacity(t * th * tw * 3);
                for f in 0..t {
                    for yy in 0..th {
                        let src = ((f * h + y0 + yy) * w + x0) * 3;
                        tile.extend_from_slice(&clip[src..src + tw * 3]);
                    }
                }
                tick()?;
                let m = self.moments(&tile, t, th, tw)?;
                tt = m.1;
                row.push(m);
            }
            rows.push(row);
        }
        // blend and place, in latent units, as the reference's tiled_encode does
        let (lyo, lxo): (Vec<usize>, Vec<usize>) = (yo.iter().map(|o| o / RATIO).collect(), xo.iter().map(|o| o / RATIO).collect());
        let mut out = vec![0f32; tt * lh * lw * 48];
        let mut out_y = 0;
        for (i, row) in rows.iter().enumerate() {
            let mut out_x = 0;
            let mut keep_h = 0;
            for (j, (m, _, mh, mw)) in row.iter().enumerate() {
                let kh = if i + 1 < rows.len() { mh - lyo[i] } else { *mh };
                let kw = if j + 1 < row.len() { mw - lxo[j] } else { *mw };
                for ti in 0..tt {
                    for y in 0..kh {
                        for x in 0..kw {
                            let mut v: [f32; 48] = get(m, (*mh, *mw), ti, y, x).try_into().unwrap();
                            // the top rows fade in from the tile above, the left columns from the tile on the left
                            if i > 0 && y < lyo[i - 1].min(*mh) {
                                let e = lyo[i - 1].min(*mh);
                                let (am, _, ah, aw) = &rows[i - 1][j];
                                let a = get(am, (*ah, *aw), ti, ah - e + y, x);
                                let wb = y as f32 / e as f32;
                                v.iter_mut().zip(a).for_each(|(b, a)| *b = a * (1.0 - wb) + *b * wb);
                            }
                            if j > 0 && x < lxo[j - 1].min(*mw) {
                                let e = lxo[j - 1].min(*mw);
                                let (am, _, ah, aw) = &row[j - 1];
                                // the left neighbour as it was encoded (the reference blends with the raw tiles)
                                let a = get(am, (*ah, *aw), ti, y, aw - e + x);
                                let wb = x as f32 / e as f32;
                                v.iter_mut().zip(a).for_each(|(b, a)| *b = a * (1.0 - wb) + *b * wb);
                            }
                            let dst = ((ti * lh + out_y + y) * lw + out_x + x) * 48;
                            out[dst..dst + 48].copy_from_slice(&v);
                        }
                    }
                }
                out_x += kw;
                keep_h = kh;
            }
            out_y += keep_h;
        }
        Ok((out, tt))
    }
}

/// A tile's moments [t, h, w, 48] and (t, h, w).
type Moments = (Vec<f32>, usize, usize, usize);

/// The 48 moments at (t, y, x) of a tile [t, rh, rw, 48].
fn get(r: &[f32], (rh, rw): (usize, usize), t: usize, y: usize, x: usize) -> &[f32] {
    &r[((t * rh + y) * rw + x) * 48..][..48]
}

/// Tile starts and overlaps along one axis (the decoder's rule).
fn split_tiles(len: usize) -> (Vec<usize>, Vec<usize>) {
    if TILE >= len {
        return (vec![0], vec![]);
    }
    let mut n = len.div_ceil(TILE);
    let (mut overlaps, remaining) = loop {
        let o = vec![TILE_OVERLAP_MIN; n - 1];
        let sum: usize = o.iter().sum();
        if TILE * n >= sum + len {
            break (o, TILE * n - sum - len);
        }
        n += 1;
    };
    for i in 0..remaining / RATIO {
        let k = i % (n - 1);
        overlaps[k] += RATIO;
    }
    let mut starts = vec![0];
    for o in &overlaps {
        starts.push(starts.last().unwrap() + TILE - o);
    }
    (starts, overlaps)
}
