//! The video VAE's decoder (AutoencoderKLWan as Wan2.2-TI2V-5B's: 48 latent channels, 16x in space with a 2 x 2 patch,
//! 4x in time, residual up blocks with DupUp3D shortcuts), decoded one latent frame at a time as the pipeline does
//! (`_decode`: the first latent frame makes one frame, every later one four). Every causal 3-D convolution runs over a
//! stream: its two frames before (zeros at the start) come from the previous chunk, so a chunk's output is what the
//! whole clip's would be; the time upsample's stream starts at the second chunk (the first is "Rep": not upsampled in
//! time). Channels-last half volumes [T, H, W, C]; the weights (bfloat16 in the file) as half, the biases float32.

use std::path::Path;
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

use crate::dit::f32_to_f16;
use crate::ffi::{K, M, P};

fn se(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

fn bytes_of<T>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// A convolution (or a 1x1 one: a linear): half weights [co, ci, kt, kh, kw], float32 bias
struct Conv {
    w: DevBuf,
    b: DevBuf,
    co: usize,
    ci: usize,
    kt: usize,
    kh: usize,
}

struct Res {
    n1: DevBuf,
    c1: Conv,
    n2: DevBuf,
    c2: Conv,
    sc: Option<Conv>,
}

struct Up {
    time: Option<Conv>,
    conv: Conv,
}

struct Block {
    res: Vec<Res>,
    up: Option<Up>,
    /// DupUp3D's (in channels, out channels, time factor)
    dup: Option<(usize, usize, usize)>,
}

/// A mid block: a residual block, one-head attention (norm, qkv, proj), a residual block
type Mid = (Res, DevBuf, Conv, Conv, Res);

/// An encoder down block: residual blocks, a stride-2 downsample (and a time one: kernel 3 stride 2 over the stream's
/// last frame and the chunk), and AvgDown3D's shortcut (in, out, time factor, space factor)
struct Down {
    res: Vec<Res>,
    conv: Option<Conv>,
    time: Option<Conv>,
    avg: (usize, usize, usize, usize),
}

/// The encoder (WanEncoder3d with residual down blocks, dims 160 160 320 640 640) and quant_conv
struct Enc {
    conv_in: Conv,
    blocks: Vec<Down>,
    mid: Mid,
    norm_out: DevBuf,
    conv_out: Conv,
    quant: Conv,
}

/// The decoder on one card
pub struct Vae {
    k: K,
    pq: Conv,
    conv_in: Conv,
    mid: Mid,
    blocks: Vec<Block>,
    /// the encoder (image and video conditioning), when the file has it
    enc: Option<Enc>,
    norm_out: DevBuf,
    conv_out: Conv,
    mean: Vec<f32>,
    std: Vec<f32>,
    pub bytes: u64,
    /// the card's memory in use at its highest through the last decode (sampled at each latent frame's end)
    pub peak: std::sync::atomic::AtomicU64,
    /// allocation ns, allocations, wait ns, waits (the decode's profile)
    prof: [std::sync::atomic::AtomicU64; 4],
    /// buffers done with but perhaps still read by queued work: freed at the next wait (the end of a residual block,
    /// of a chunk) instead of a wait each
    junk: std::sync::Mutex<Vec<DevBuf>>,
}

/// The decode's running state: each stream convolution's last two input frames, by its order in the pass
struct Streams {
    prev: Vec<Option<DevBuf>>,
    at: usize,
}

impl Vae {
    pub fn load(path: &Path, config: Option<&Path>, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Vae> {
        let t0 = std::time::Instant::now();
        let st = SafeTensors::open(path).map_err(se)?;
        let k = K::new(gpu)?;
        let mut bytes = 0u64;
        let f32v = |n: &str| st.f32(n).map_err(se);
        let mut conv = |name: &str| -> Result<Conv> {
            let t = st.need(&format!("{name}.weight")).map_err(se)?;
            let sh: Vec<usize> = t.shape.iter().map(|d| *d as usize).collect();
            let w: Vec<u16> = f32v(&format!("{name}.weight"))?.iter().map(|v| f32_to_f16(*v)).collect();
            let wb = DevBuf::new(gpu, w.len() * 2)?;
            wb.write(0, bytes_of(&w))?;
            bytes += (w.len() * 2) as u64;
            let b = DevBuf::from_f32(gpu, &f32v(&format!("{name}.bias"))?)?;
            Ok(Conv { w: wb, b, co: sh[0], ci: sh[1], kt: if sh.len() == 5 { sh[2] } else { 1 }, kh: if sh.len() >= 4 { sh[sh.len() - 2] } else { 1 } })
        };
        let gamma = |name: &str| -> Result<DevBuf> { DevBuf::from_f32(gpu, &f32v(name)?) };
        let res = |p: &str, conv: &mut dyn FnMut(&str) -> Result<Conv>| -> Result<Res> {
            Ok(Res {
                n1: gamma(&format!("{p}.norm1.gamma"))?,
                c1: conv(&format!("{p}.conv1"))?,
                n2: gamma(&format!("{p}.norm2.gamma"))?,
                c2: conv(&format!("{p}.conv2"))?,
                sc: if st.tensor(&format!("{p}.conv_shortcut.weight")).is_some() { Some(conv(&format!("{p}.conv_shortcut"))?) } else { None },
            })
        };
        let pq = conv("post_quant_conv")?;
        let conv_in = conv("decoder.conv_in")?;
        let m0 = res("decoder.mid_block.resnets.0", &mut conv)?;
        let ag = gamma("decoder.mid_block.attentions.0.norm.gamma")?;
        let aq = conv("decoder.mid_block.attentions.0.to_qkv")?;
        let ap = conv("decoder.mid_block.attentions.0.proj")?;
        let m1 = res("decoder.mid_block.resnets.1", &mut conv)?;
        // dims 1024, 1024, 1024, 512, 256: up blocks 0 and 1 in time and space, 2 in space, 3 none
        let dims = [1024usize, 1024, 1024, 512, 256];
        let temporal = [true, true, false];
        let mut blocks = Vec::new();
        for i in 0..4 {
            let p = format!("decoder.up_blocks.{i}");
            let mut r = Vec::new();
            for j in 0..3 {
                r.push(res(&format!("{p}.resnets.{j}"), &mut conv)?);
            }
            let up = if i < 3 {
                Some(Up { time: if temporal[i] { Some(conv(&format!("{p}.upsampler.time_conv"))?) } else { None }, conv: conv(&format!("{p}.upsampler.resample.1"))? })
            } else {
                None
            };
            let dup = if i < 3 { Some((dims[i], dims[i + 1], if temporal[i] { 2 } else { 1 })) } else { None };
            blocks.push(Block { res: r, up, dup });
        }
        let enc = if st.tensor("encoder.conv_in.weight").is_some() {
            let conv_in = conv("encoder.conv_in")?;
            let dims = [160usize, 160, 320, 640, 640];
            let temporal = [false, true, true];
            let mut eb = Vec::new();
            for i in 0..4 {
                let p = format!("encoder.down_blocks.{i}");
                let r = vec![res(&format!("{p}.resnets.0"), &mut conv)?, res(&format!("{p}.resnets.1"), &mut conv)?];
                let down = i < 3;
                let ft = if down && temporal[i] { 2 } else { 1 };
                eb.push(Down {
                    res: r,
                    conv: if down { Some(conv(&format!("{p}.downsampler.resample.1"))?) } else { None },
                    time: if down && temporal[i] { Some(conv(&format!("{p}.downsampler.time_conv"))?) } else { None },
                    avg: (dims[i], dims[i + 1], ft, if down { 2 } else { 1 }),
                });
            }
            let m0 = res("encoder.mid_block.resnets.0", &mut conv)?;
            let ag = gamma("encoder.mid_block.attentions.0.norm.gamma")?;
            let aq = conv("encoder.mid_block.attentions.0.to_qkv")?;
            let ap = conv("encoder.mid_block.attentions.0.proj")?;
            let m1 = res("encoder.mid_block.resnets.1", &mut conv)?;
            let norm_out = gamma("encoder.norm_out.gamma")?;
            let conv_out = conv("encoder.conv_out")?;
            let quant = conv("quant_conv")?;
            Some(Enc { conv_in, blocks: eb, mid: (m0, ag, aq, ap, m1), norm_out, conv_out, quant })
        } else {
            None
        };
        let norm_out = gamma("decoder.norm_out.gamma")?;
        let conv_out = conv("decoder.conv_out")?;
        // the latents' normalization (vae/config.json)
        let cfg: serde_json::Value = match config {
            Some(c) => serde_json::from_slice(&std::fs::read(c).map_err(|e| Error(format!("{}: {e}", c.display())))?).map_err(|e| Error(e.to_string()))?,
            None => serde_json::Value::Null,
        };
        let arr = |k: &str| -> Vec<f32> { cfg[k].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect()).unwrap_or_default() };
        let (mut mean, mut std) = (arr("latents_mean"), arr("latents_std"));
        if mean.len() != 48 || std.len() != 48 {
            (mean, std) = (LATENTS_MEAN.to_vec(), LATENTS_STD.to_vec());
        }
        gpu.sync()?;
        log(format!("cosmos3 vae: decoder{} {:.2} GiB half on {} in {:.1} s", if enc.is_some() { " and encoder" } else { "" }, bytes as f64 / (1u64 << 30) as f64, gpu.name, t0.elapsed().as_secs_f64()));
        Ok(Vae { k, pq, conv_in, mid: (m0, ag, aq, ap, m1), blocks, enc, norm_out, conv_out, mean, std, bytes, peak: Default::default(), prof: Default::default(), junk: Default::default() })
    }

    /// A buffer, its allocation timed (the decode's profile)
    fn alloc(&self, n: usize) -> Result<DevBuf> {
        let t = std::time::Instant::now();
        let b = DevBuf::new(&self.k.gpu, n);
        self.prof[0].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        self.prof[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        b
    }

    /// A buffer to free at the next wait
    fn junk(&self, b: DevBuf) {
        if let Ok(mut j) = self.junk.lock() {
            j.push(b);
        }
    }

    /// The queue drained (then the junk freed), the wait timed
    fn sync(&self) -> Result<()> {
        let t = std::time::Instant::now();
        let r = self.k.gpu.sync();
        if r.is_ok() {
            if let Ok(mut j) = self.junk.lock() {
                j.clear();
            }
        }
        self.prof[2].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        self.prof[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        r
    }

    /// The last decode's allocations and waits: (count, seconds) each, and resets them
    pub fn profile(&self) -> ((u64, f64), (u64, f64)) {
        use std::sync::atomic::Ordering::Relaxed;
        ((self.prof[1].swap(0, Relaxed), self.prof[0].swap(0, Relaxed) as f64 / 1e9), (self.prof[3].swap(0, Relaxed), self.prof[2].swap(0, Relaxed) as f64 / 1e9))
    }

    fn nsd(&self, nsd: &Nsd) -> Result<()> {
        let _ = nsd;
        Ok(())
    }

    /// A 1x1 convolution: out [n, co] half = x [n, ci] . w^T + b
    fn lin(&self, nsd: &Nsd, c: &Conv, x: P, n: usize, out: M) -> Result<()> {
        nsd.linear(x, Dt::F16, n, c.ci, c.w.ptr(), c.co, c.b.ptr(), out, Dt::F16)
    }

    /// A causal stream convolution of x [t, h, w, ci] -> [t, h, w, co]
    #[allow(clippy::too_many_arguments)]
    fn causal(&self, nsd: &Nsd, c: &Conv, s: &mut Streams, x: &DevBuf, t: usize, h: usize, w: usize) -> Result<DevBuf> {
        let slot = s.at;
        s.at += 1;
        if s.prev.len() <= slot {
            s.prev.resize_with(slot + 1, || None);
        }
        let sp = c.kh / 2;
        let (hp, wp) = (h + 2 * sp, w + 2 * sp);
        let pad = self.alloc((t + 2) * hp * wp * c.ci * 2)?;
        let prev = s.prev[slot].as_ref().map_or(none(), |b| b.ptr() as P);
        self.k.pad_stream(prev, x.ptr(), t, h, w, c.ci, sp, pad.ptr())?;
        let out = self.alloc(t * h * w * c.co * 2)?;
        nsd.conv3d_ex(pad.ptr(), Dt::F16, (t + 2, hp, wp), c.ci, c.w.ptr(), c.co, (c.kt, c.kh, c.kh), (1, 1, 1), c.b.ptr(), out.ptr())?;
        // the last two input frames go on
        let fr = h * w * c.ci * 2;
        let keep = self.alloc(2 * fr)?;
        if t >= 2 {
            keep.copy_within(0, x, (t - 2) * fr, 2 * fr)?;
        } else {
            match s.prev[slot].as_ref() {
                Some(p) => keep.copy_within(0, p, fr, fr)?,
                None => keep.view(0, fr)?.fill(0)?,
            }
            keep.copy_within(fr, x, 0, fr)?;
        }
        // (freed at the next wait: the pad and the old frames may still be read by the queued convolution)
        if let Some(old) = s.prev[slot].replace(keep) {
            self.junk(old);
        }
        self.junk(pad);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn res(&self, nsd: &Nsd, r: &Res, s: &mut Streams, x: &DevBuf, t: usize, h: usize, w: usize) -> Result<DevBuf> {
        let n = t * h * w;
        let ci = r.c1.ci;
        let co = r.c2.co;
        let y = self.alloc(n * ci * 2)?;
        self.k.rms_channels(x.ptr(), n, ci, r.n1.ptr(), true, y.ptr())?;
        let y = self.causal(nsd, &r.c1, s, &y, t, h, w)?;
        let z = self.alloc(n * co * 2)?;
        self.k.rms_channels(y.ptr(), n, co, r.n2.ptr(), true, z.ptr())?;
        self.junk(y);
        let out = self.causal(nsd, &r.c2, s, &z, t, h, w)?;
        self.junk(z);
        match &r.sc {
            Some(c) => {
                let hh = self.alloc(n * co * 2)?;
                self.lin(nsd, c, x.ptr(), n, hh.ptr())?;
                nsd.gate_add(out.ptr(), Dt::F16, n, co, hh.ptr(), Dt::F16, none(), none())?;
                self.junk(hh);
            }
            None => nsd.gate_add(out.ptr(), Dt::F16, n, co, x.ptr(), Dt::F16, none(), none())?,
        }
        self.sync()?;
        Ok(out)
    }

    /// The mid block's attention: one head over each frame's pixels
    fn attn(&self, nsd: &Nsd, mid: &Mid, x: &DevBuf, t: usize, h: usize, w: usize) -> Result<()> {
        let gpu = &self.k.gpu;
        let (_, g, qkv, proj, _) = mid;
        let c = proj.co;
        let p = h * w;
        let xn = self.alloc(t * p * c * 2)?;
        self.k.rms_channels(x.ptr(), t * p, c, g.ptr(), false, xn.ptr())?;
        let q = self.alloc(p * 3 * c * 2)?;
        let o = self.alloc(p * c * 2)?;
        let y = self.alloc(p * c * 2)?;
        for f in 0..t {
            // SAFETY: frame f of xn and x.
            let (xf, xo) = unsafe { (xn.ptr().cast::<u16>().add(f * p * c), x.ptr().cast::<u16>().add(f * p * c)) };
            self.lin(nsd, qkv, xf as P, p, q.ptr())?;
            // SAFETY: k and v follow q in each row of 3c.
            let (kp, vp) = unsafe { (q.ptr().cast::<u16>().add(c), q.ptr().cast::<u16>().add(2 * c)) };
            nsd.attention(q.ptr(), kp as P, vp as P, Dt::F16, p, 1, c, 3 * c, o.ptr(), Dt::F16)?;
            self.lin(nsd, proj, o.ptr(), p, y.ptr())?;
            nsd.gate_add(xo as M, Dt::F16, p, c, y.ptr(), Dt::F16, none(), none())?;
        }
        gpu.sync()
    }

    /// Whether it can encode (the file has the encoder)
    pub fn can_encode(&self) -> bool {
        self.enc.is_some()
    }

    /// Encode frames float32 PLANAR [3, F, H, W] in [-1, 1] (F = 4k + 1, sides multiples of 16) -> normalized latents
    /// [48, T, H/16, W/16] (the posterior's mean, (mu - mean) / std: the pipeline's _encode_video), a chunk of frames
    /// at a time as `_encode` (the first frame alone, then 4 at a time)
    pub fn encode(&self, nsd: &Nsd, px: &[f32], f: usize, hh: usize, ww: usize) -> Result<Vec<f32>> {
        let e = self.enc.as_ref().ok_or_else(|| Error("the VAE file has no encoder".into()))?;
        let gpu = &self.k.gpu;
        if px.len() != 3 * f * hh * ww || !(f - 1).is_multiple_of(4) || !hh.is_multiple_of(16) || !ww.is_multiple_of(16) {
            return Err(Error(format!("encode: {} values for 3 x {f} x {hh} x {ww} (4k + 1 frames, sides of 16)", px.len())));
        }
        let pb = DevBuf::from_f32(gpu, px)?;
        let (h2, w2) = (hh / 2, ww / 2);
        let xin = self.alloc(f * h2 * w2 * 12 * 2)?;
        self.k.patch_in(pb.ptr(), f, hh, ww, xin.ptr())?;
        self.sync()?;
        drop(pb);
        let t_lat = (f - 1) / 4 + 1;
        let (lh, lw) = (hh / 16, ww / 16);
        let mut out = vec![0f32; 48 * t_lat * lh * lw];
        let mut s = Streams { prev: Vec::new(), at: 0 };
        // the time downsamples' last frame (after their spatial downsample), by block
        let mut tlast: Vec<Option<DevBuf>> = vec![None, None, None, None];
        for i in 0..t_lat {
            s.at = 0;
            let (f0, tc) = if i == 0 { (0, 1) } else { (1 + 4 * (i - 1), 4) };
            let fr = h2 * w2 * 12 * 2;
            let x = self.alloc(tc * fr)?;
            x.copy_within(0, &xin, f0 * fr, tc * fr)?;
            let mut x = self.causal(nsd, &e.conv_in, &mut s, &x, tc, h2, w2)?;
            let (mut t, mut h, mut w) = (tc, h2, w2);
            for (bi, b) in e.blocks.iter().enumerate() {
                let xc = x.view(0, x.len)?;
                let (t0, h0, w0) = (t, h, w);
                let mut y = self.res(nsd, &b.res[0], &mut s, &x, t, h, w)?;
                y = self.res(nsd, &b.res[1], &mut s, &y, t, h, w)?;
                let c = b.avg.1;
                if let Some(cv) = &b.conv {
                    let pd = self.alloc(t * (h + 1) * (w + 1) * c * 2)?;
                    self.k.pad_rb(y.ptr(), t, h, w, c, pd.ptr())?;
                    let o = self.alloc(t * (h / 2) * (w / 2) * c * 2)?;
                    nsd.conv3d_ex(pd.ptr(), Dt::F16, (t, h + 1, w + 1), c, cv.w.ptr(), cv.co, (1, 3, 3), (1, 2, 2), cv.b.ptr(), o.ptr())?;
                    self.sync()?;
                    drop(pd);
                    h /= 2;
                    w /= 2;
                    y = o;
                    if let Some(tcv) = &b.time {
                        let fb = h * w * c * 2;
                        let last = self.alloc(fb)?;
                        last.copy_within(0, &y, (t - 1) * fb, fb)?;
                        if let Some(prev) = tlast[bi].take() {
                            // [the stream's last frame | the chunk] -> kernel 3, stride 2, no padding
                            let cat = self.alloc((t + 1) * fb)?;
                            cat.copy_within(0, &prev, 0, fb)?;
                            cat.copy_within(fb, &y, 0, t * fb)?;
                            let to = (t + 1 - 3) / 2 + 1;
                            let o = self.alloc(to * fb)?;
                            nsd.conv3d_ex(cat.ptr(), Dt::F16, (t + 1, h, w), c, tcv.w.ptr(), tcv.co, (3, 1, 1), (2, 1, 1), tcv.b.ptr(), o.ptr())?;
                            self.sync()?;
                            t = to;
                            y = o;
                        }
                        self.sync()?;
                        tlast[bi] = Some(last);
                    }
                }
                let (ci, co, ft, fs) = b.avg;
                self.k.avgdown_add(y.ptr(), xc.ptr(), t0, h0, w0, ci, co, ft, fs)?;
                self.sync()?;
                drop(xc);
                x = y;
            }
            let (m0, _, _, _, m1) = &e.mid;
            x = self.res(nsd, m0, &mut s, &x, t, h, w)?;
            self.attn(nsd, &e.mid, &x, t, h, w)?;
            x = self.res(nsd, m1, &mut s, &x, t, h, w)?;
            let n = t * h * w;
            let cn = e.norm_out.len / 4;
            let y = self.alloc(n * cn * 2)?;
            self.k.rms_channels(x.ptr(), n, cn, e.norm_out.ptr(), true, y.ptr())?;
            let o = self.causal(nsd, &e.conv_out, &mut s, &y, t, h, w)?;
            let q = self.alloc(n * 96 * 2)?;
            self.lin(nsd, &e.quant, o.ptr(), n, q.ptr())?;
            let qf = self.alloc(n * 96 * 4)?;
            self.k.to_float(q.ptr(), qf.ptr(), n * 96)?;
            let v = qf.to_f32()?;
            if t != 1 || h != lh || w != lw {
                return Err(Error(format!("encode: chunk {i} made {t} x {h} x {w}, not 1 x {lh} x {lw}")));
            }
            for c in 0..48 {
                for p in 0..lh * lw {
                    out[(c * t_lat + i) * lh * lw + p] = (v[p * 96 + c] - self.mean[c]) / self.std[c];
                }
            }
        }
        Ok(out)
    }

    /// Decode normalized latents [48, T, h, w] (the transformer's) -> frames float32 planar [3, F, 16h, 16w] in [0, 1]
    /// (F = 4 (T - 1) + 1), clamped as the pipeline (decode then postprocess)
    pub fn decode(&self, nsd: &Nsd, lat: &[f32], t: usize, h: usize, w: usize, progress: &mut dyn FnMut(usize, usize)) -> Result<Vec<f32>> {
        self.nsd(nsd)?;
        let gpu = &self.k.gpu;
        let hw = h * w;
        if lat.len() != 48 * t * hw {
            return Err(Error(format!("decode: {} latent values for 48 x {t} x {h} x {w}", lat.len())));
        }
        // z = latents x std + mean (the pipeline's latents / inv_std + mean), channels last
        let mut z = vec![0u16; t * hw * 48];
        for c in 0..48 {
            for i in 0..t * hw {
                z[i * 48 + c] = f32_to_f16(lat[c * t * hw + i] * self.std[c] + self.mean[c]);
            }
        }
        let zb = self.alloc(z.len() * 2)?;
        zb.write(0, bytes_of(&z))?;
        let x0 = self.alloc(z.len() * 2)?;
        self.lin(nsd, &self.pq, zb.ptr(), t * hw, x0.ptr())?;
        self.sync()?;
        drop(zb);
        let frames = 4 * (t - 1) + 1;
        let (oh, ow) = (16 * h, 16 * w);
        let mut out = vec![0f32; 3 * frames * oh * ow];
        let mut s = Streams { prev: Vec::new(), at: 0 };
        let mut done = 0usize;
        self.peak.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut started = [false; 3];
        for i in 0..t {
            s.at = 0;
            let first = i == 0;
            let x = self.alloc(hw * 48 * 2)?;
            x.copy_within(0, &x0, i * hw * 48 * 2, hw * 48 * 2)?;
            let mut x = self.causal(nsd, &self.conv_in, &mut s, &x, 1, h, w)?;
            let (m0, _, _, _, m1) = &self.mid;
            x = self.res(nsd, m0, &mut s, &x, 1, h, w)?;
            self.attn(nsd, &self.mid, &x, 1, h, w)?;
            x = self.res(nsd, m1, &mut s, &x, 1, h, w)?;
            let (mut ft, mut fh, mut fw) = (1usize, h, w);
            for (bi, b) in self.blocks.iter().enumerate() {
                let xin = x.view(0, x.len)?;
                let (tin, hin, win) = (ft, fh, fw);
                let mut y = x.view(0, x.len)?;
                let mut own = None;
                for r in &b.res {
                    let o = self.res(nsd, r, &mut s, &y, ft, fh, fw)?;
                    y = o.view(0, o.len)?;
                    own = Some(o);
                }
                let mut il_keep: Option<DevBuf> = None;
                if let Some(u) = &b.up {
                    let c = u.conv.ci;
                    if let Some(tc) = &u.time {
                        if started[bi] {
                            let tt = self.causal(nsd, tc, &mut s, &y, ft, fh, fw)?;
                            let il = self.alloc(2 * ft * fh * fw * c * 2)?;
                            self.k.time_interleave(tt.ptr(), ft, fh * fw, c, il.ptr())?;
                            ft *= 2;
                            self.sync()?;
                            y = il.view(0, il.len)?;
                            il_keep = Some(il);
                        } else {
                            // "Rep": the first chunk is not upsampled in time; the stream slot is still the next one
                            s.at += 1;
                            started[bi] = true;
                        }
                    }
                    let up = self.alloc(ft * 4 * fh * fw * c * 2)?;
                    self.k.up2(y.ptr(), ft, fh, fw, c, up.ptr())?;
                    let o = self.alloc(ft * 4 * fh * fw * u.conv.co * 2)?;
                    nsd.conv2d(up.ptr(), Dt::F16, ft, 2 * fh, 2 * fw, c, u.conv.w.ptr(), u.conv.co, 3, u.conv.b.ptr(), o.ptr())?;
                    fh *= 2;
                    fw *= 2;
                    self.sync()?;
                    drop(up);
                    drop(il_keep.take());
                    y = o.view(0, o.len)?;
                    own = Some(o);
                }
                if let Some((ci, co, ftf)) = b.dup {
                    let skip = if first { ftf - 1 } else { 0 };
                    self.k.dupup_add(y.ptr(), xin.ptr(), tin, hin, win, ci, co, ftf, 2, skip)?;
                }
                self.sync()?;
                drop(xin);
                x = match own {
                    Some(o) => o,
                    None => x,
                };
            }
            let n = ft * fh * fw;
            let y = self.alloc(n * self.norm_out.len / 4 * 2)?;
            self.k.rms_channels(x.ptr(), n, self.norm_out.len / 4, self.norm_out.ptr(), true, y.ptr())?;
            let o = self.causal(nsd, &self.conv_out, &mut s, &y, ft, fh, fw)?;
            if let Ok((tot, Some(free))) = gpu.memory() {
                self.peak.fetch_max(tot - free, std::sync::atomic::Ordering::Relaxed);
            }
            let px = self.alloc(3 * ft * 4 * fh * fw * 4)?;
            self.k.unpatch_out(o.ptr(), ft, fh, fw, px.ptr())?;
            let v = px.to_f32()?;
            let plane = 4 * fh * fw;
            for c in 0..3 {
                for f in 0..ft {
                    out[(c * frames + done + f) * plane..][..plane].copy_from_slice(&v[(c * ft + f) * plane..][..plane]);
                }
            }
            done += ft;
            progress(i + 1, t);
        }
        if done != frames || 16 * h != 4 * (h * 4) {
            return Err(Error(format!("decode: {done} frames made, {frames} expected")));
        }
        let _ = (oh, ow);
        Ok(out)
    }
}

/// Wan2.2's latents_mean / latents_std (vae/config.json), when the config is not given
const LATENTS_MEAN: [f32; 48] = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.157, -0.0098, 0.0375, -0.1825, -0.2246,
    -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.123, -0.0313, -0.1649,
    0.0117, 0.0723, -0.2839, -0.2083, -0.052, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
];
const LATENTS_STD: [f32; 48] = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.499, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523,
    0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.06, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
];
