//! The AudioVAE (dots_tts/modules/vocoder/bigvgan.py `AudioVAE`): 48 kHz mono to 128-wide latents at 25 a second and
//! back. Float32 on the card throughout (the reference runs it in float32 under autocast too).
//!
//! ```text
//!   encode: causal conv (1 -> 12) -> 6 x [strided causal conv (2, 2, 2, 4, 6, 10), 6 dilated residual convs] (LeakyReLU)
//!           -> conv (768 -> 128, 5 taps, 2 ahead) -> Linear 512, 4-layer LSTM (+ skip), Linear 128 -> 1x1 conv: mean, log std
//!   decode: 1x1 conv -> Linear 512, 4-layer LSTM (+ skip), Linear 128 -> conv (128 -> 1,536, 5 taps, 2 ahead)
//!           -> 6 x [causal transposed conv (10, 6, 4, 2, 2, 2), 3 AMP blocks (3 / 7 / 11 taps; dilations 1, 3, 5)
//!              averaged] -> anti-aliased SnakeBeta -> causal conv (24 -> 1, 7 taps) -> clamp [-1, 1]
//! ```
//!
//! The encoder's weight-normed convolutions are folded at load (g v / |v|). The convolutions run on oneDNN (the MiniMax
//! Music engine's conv1d_lr), the activations on this engine's causal anti-aliased SnakeBeta, the LSTM a step a launch.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;

use crate::ops::{fp, Ops, Shards};

pub const SAMPLE_RATE: u32 = 48000;
/// samples a latent
pub const HOP: usize = 1920;
const LATENT: usize = 128;
const MI: usize = 512;
/// the convolutions run on lengths rounded up to this many latents (1.28 s): oneDNN makes a convolution's primitive
/// once a shape, so a few shapes serve every length; the causal stacks' outputs for the real samples are the same
const BUCKET: usize = 32;

/// A convolution's weight and bias on the card
struct Conv {
    w: DevBuf,
    b: Option<DevBuf>,
    co: usize,
    k: usize,
}

impl Conv {
    fn bias(&self) -> *const f32 {
        self.b.as_ref().map_or(std::ptr::null(), |b| b.fp() as *const f32)
    }
}

/// A weight-normed convolution (weight_g / weight_v) folded, or a plain one
fn conv(ops: &Ops, f: &Shards, p: &str) -> Result<Conv> {
    let (w, s) = if f.has(&format!("{p}.weight_v")) {
        let v = f.f32(&format!("{p}.weight_v"))?;
        let g = f.f32(&format!("{p}.weight_g"))?;
        let s = f.shape(&format!("{p}.weight_v"))?;
        let per = v.len() / s[0];
        let mut w = v.clone();
        for o in 0..s[0] {
            let n = v[o * per..(o + 1) * per].iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
            for x in &mut w[o * per..(o + 1) * per] {
                *x = (*x as f64 * g[o] as f64 / n) as f32;
            }
        }
        (w, s)
    } else {
        (f.f32(&format!("{p}.weight"))?, f.shape(&format!("{p}.weight"))?)
    };
    let b = if f.has(&format!("{p}.bias")) { Some(f.dev_f32(ops, &format!("{p}.bias"))?) } else { None };
    Ok(Conv { w: DevBuf::from_f32(&ops.gpu, &w)?, b, co: s[0], k: s[2] })
}

/// A transposed convolution [ci, co, k]
fn conv_t(ops: &Ops, f: &Shards, p: &str) -> Result<Conv> {
    let s = f.shape(&format!("{p}.weight"))?;
    Ok(Conv { w: f.dev_f32(ops, &format!("{p}.weight"))?, b: Some(f.dev_f32(ops, &format!("{p}.bias"))?), co: s[1], k: s[2] })
}

struct Lin {
    w: DevBuf,
    b: DevBuf,
    n: usize,
    k: usize,
}

fn lin(ops: &Ops, f: &Shards, p: &str) -> Result<Lin> {
    let s = f.shape(&format!("{p}.weight"))?;
    Ok(Lin { w: f.dev_f32(ops, &format!("{p}.weight"))?, b: f.dev_f32(ops, &format!("{p}.bias"))?, n: s[0], k: s.iter().skip(1).product() })
}

impl Lin {
    fn apply(&self, ops: &Ops, x: *const f32, m: usize, out: *mut f32) -> Result<()> {
        ops.linear_f32(x, m, self.k, &self.w, self.n, self.b.ptr(), out)
    }
}

/// Linear 128 -> 512, a 4-layer LSTM of 512 with the skip, Linear 512 -> 128
struct Mi {
    up: Lin,
    wih: Vec<DevBuf>,
    whh: Vec<DevBuf>,
    bias: Vec<DevBuf>,
    down: Lin,
}

fn mi(ops: &Ops, f: &Shards, p: &str) -> Result<Mi> {
    let (mut wih, mut whh, mut bias) = (Vec::new(), Vec::new(), Vec::new());
    for l in 0.. {
        let q = format!("{p}.1.lstm.");
        if !f.has(&format!("{q}weight_ih_l{l}")) {
            break;
        }
        wih.push(f.dev_f32(ops, &format!("{q}weight_ih_l{l}"))?);
        whh.push(f.dev_f32(ops, &format!("{q}weight_hh_l{l}"))?);
        let (a, b) = (f.f32(&format!("{q}bias_ih_l{l}"))?, f.f32(&format!("{q}bias_hh_l{l}"))?);
        bias.push(DevBuf::from_f32(&ops.gpu, &a.iter().zip(&b).map(|(x, y)| x + y).collect::<Vec<f32>>())?);
    }
    if wih.is_empty() {
        return Err(Error(format!("{p}: no LSTM")));
    }
    Ok(Mi { up: lin(ops, f, &format!("{p}.0"))?, wih, whh, bias, down: lin(ops, f, &format!("{p}.2"))? })
}

impl Mi {
    /// rows x [t, 128] -> out [t, 128]
    fn apply(&self, ops: &Ops, x: *const f32, t: usize, out: *mut f32) -> Result<()> {
        let g = &ops.gpu;
        let (x0, a, b, gx, c) = (DevBuf::f32(g, t * MI)?, DevBuf::f32(g, t * MI)?, DevBuf::f32(g, t * MI)?, DevBuf::f32(g, t * 4 * MI)?, DevBuf::f32(g, MI)?);
        self.up.apply(ops, x, t, x0.fp())?;
        let mut src = x0.fp() as *const f32;
        for l in 0..self.wih.len() {
            let dst = if l % 2 == 0 { &a } else { &b };
            ops.linear_f32(src, t, MI, &self.wih[l], 4 * MI, self.bias[l].ptr(), gx.fp())?;
            for s in 0..t {
                let prev = if s == 0 { std::ptr::null() } else { fp(dst, (s - 1) * MI) as *const f32 };
                ops.lstm_step(fp(&gx, s * 4 * MI), &self.whh[l], MI, prev, c.fp(), fp(dst, s * MI))?;
            }
            src = dst.fp();
        }
        ops.add(src as *mut f32, x0.fp(), t * MI)?;
        self.down.apply(ops, src, t, out)
    }
}

/// An anti-aliased SnakeBeta's parameters
struct Snake {
    la: DevBuf,
    lb: DevBuf,
    up: DevBuf,
    down: DevBuf,
    fstride: usize,
}

fn snake(ops: &Ops, f: &Shards, p: &str) -> Result<Snake> {
    let up = f.shape(&format!("{p}.upsample.filter"))?;
    Ok(Snake {
        la: f.dev_f32(ops, &format!("{p}.act.alpha"))?,
        lb: f.dev_f32(ops, &format!("{p}.act.beta"))?,
        up: f.dev_f32(ops, &format!("{p}.upsample.filter"))?,
        down: f.dev_f32(ops, &format!("{p}.downsample.lowpass.filter"))?,
        fstride: if up[0] > 1 { up[2] } else { 0 },
    })
}

impl Snake {
    fn apply(&self, ops: &Ops, x: *const f32, c: usize, l: usize, out: *mut f32) -> Result<()> {
        ops.aa_snake(x, c, l, &self.la, &self.lb, &self.up, &self.down, self.fstride, out)
    }
}

struct Amp {
    c1: Vec<Conv>,
    c2: Vec<Conv>,
    acts: Vec<Snake>,
    dil: Vec<usize>,
}

pub struct Vae {
    enc: Vec<(Conv, Vec<(Conv, Conv)>)>,
    enc_first: Conv,
    enc_last: Conv,
    enc_mi: Mi,
    pre: Lin,
    post: Lin,
    dec_mi: Mi,
    conv_pre: Conv,
    ups: Vec<Conv>,
    amps: Vec<Vec<Amp>>,
    act_post: Snake,
    conv_post: Conv,
}

impl Vae {
    pub fn load(ops: &Ops, f: &Shards) -> Result<Vae> {
        let e = "audio_encoder.generator";
        let enc_first = conv(ops, f, &format!("{e}.0.layer"))?;
        let mut enc = Vec::new();
        for st in 0..6 {
            let down = conv(ops, f, &format!("{e}.{}.layer", 2 + 3 * st))?;
            let mut res = Vec::new();
            for j in 0..6 {
                let p = format!("{e}.{}.layers.{j}", 3 + 3 * st);
                res.push((conv(ops, f, &format!("{p}.2"))?, conv(ops, f, &format!("{p}.5"))?));
            }
            enc.push((down, res));
        }
        let enc_last = conv(ops, f, &format!("{e}.20.layer"))?;
        let mut amps = Vec::new();
        let mut ups = Vec::new();
        for i in 0..6 {
            ups.push(conv_t(ops, f, &format!("decoder.ups.{i}.0"))?);
            let mut stage = Vec::new();
            for j in 0..3 {
                let p = format!("decoder.resblocks.{}", i * 3 + j);
                stage.push(Amp {
                    c1: (0..3).map(|k| conv(ops, f, &format!("{p}.convs1.{k}"))).collect::<Result<_>>()?,
                    c2: (0..3).map(|k| conv(ops, f, &format!("{p}.convs2.{k}"))).collect::<Result<_>>()?,
                    acts: (0..6).map(|k| snake(ops, f, &format!("{p}.activations.{k}"))).collect::<Result<_>>()?,
                    dil: vec![1, 3, 5],
                });
            }
            amps.push(stage);
        }
        let post = {
            let w = f.f32("post_proj.weight")?;
            Lin { w: DevBuf::from_f32(&ops.gpu, &w)?, b: f.dev_f32(ops, "post_proj.bias")?, n: LATENT, k: LATENT }
        };
        let pre = {
            let w = f.f32("pre_proj.weight")?;
            Lin { w: DevBuf::from_f32(&ops.gpu, &w)?, b: f.dev_f32(ops, "pre_proj.bias")?, n: 2 * LATENT, k: LATENT }
        };
        Ok(Vae {
            enc,
            enc_first,
            enc_last,
            enc_mi: mi(ops, f, "enc_mi_layer")?,
            pre,
            post,
            dec_mi: mi(ops, f, "dec_mi_layer")?,
            conv_pre: conv(ops, f, "decoder.conv_pre")?,
            ups,
            amps,
            act_post: snake(ops, f, "decoder.activation_post")?,
            conv_post: conv(ops, f, "decoder.conv_post")?,
        })
    }

    /// 48 kHz samples (a multiple of 1,920) to the latent distribution [t, 256] (128 means, then 128 log stds), on the host
    pub fn encode(&self, ops: &Ops, wav: &[f32]) -> Result<Vec<f32>> {
        if wav.is_empty() || !wav.len().is_multiple_of(HOP) {
            return Err(Error(format!("{} samples: a multiple of {HOP}", wav.len())));
        }
        let g = &ops.gpu;
        // the causal stack on the length rounded up (zeros behind): its outputs for the real samples are the same; the
        // last convolution (2 latents ahead) and what follows on the real length
        let t = wav.len() / HOP;
        let n = t.div_ceil(BUCKET) * BUCKET * HOP;
        // the widest stage: 12 channels at the full rate, 24 at half ...: 12 n floats covers every one
        let cap = 12 * n + 1024;
        let (a, b, t1, t2) = (DevBuf::f32(g, cap)?, DevBuf::f32(g, cap)?, DevBuf::f32(g, cap)?, DevBuf::f32(g, cap)?);
        let mut padded = wav.to_vec();
        padded.resize(n, 0.0);
        a.write(0, &crate::ops::bytes(&padded))?;
        let c0 = &self.enc_first;
        let mut l = ops.conv(a.fp(), 1, n, &c0.w, c0.co, c0.k, c0.bias(), 1, 1, c0.k - 1, 0, b.fp())?;
        ops.leaky(b.fp(), c0.co * l, 0.2)?;
        let (mut cur, mut other) = (&b, &a);
        let mut ch = c0.co;
        for (down, res) in &self.enc {
            let stride = down.k / 2;
            l = ops.conv(cur.fp(), ch, l, &down.w, down.co, down.k, down.bias(), stride, 1, down.k - 1, 0, other.fp())?;
            ch = down.co;
            std::mem::swap(&mut cur, &mut other);
            for (j, (ca, cb)) in res.iter().enumerate() {
                let dil = 1usize << j;
                t1.copy_within(0, cur, 0, ch * l * 4)?;
                ops.leaky(t1.fp(), ch * l, 0.01)?;
                ops.conv(t1.fp(), ch, l, &ca.w, ca.co, ca.k, ca.bias(), 1, dil, dil * (ca.k - 1), 0, t2.fp())?;
                ops.leaky(t2.fp(), ch * l, 0.01)?;
                ops.conv(t2.fp(), ch, l, &cb.w, cb.co, cb.k, cb.bias(), 1, 1, cb.k - 1, 0, t1.fp())?;
                ops.add(cur.fp(), t1.fp(), ch * l)?;
            }
            ops.leaky(cur.fp(), ch * l, 0.2)?;
        }
        // the real latents' features [ch, t] out of [ch, l]
        t1.copy_2d(0, t * 4, cur, 0, l * 4, t * 4, ch)?;
        let l = t;
        let cl = &self.enc_last;
        let pad = (cl.k - 1) / 2;
        ops.conv(t1.fp(), ch, l, &cl.w, cl.co, cl.k, cl.bias(), 1, 1, pad, pad, other.fp())?;
        // [128, t] -> rows [t, 128] -> the LSTM block -> the 1x1 conv as a product
        ops.transpose(other.fp(), LATENT, l, t1.fp())?;
        self.enc_mi.apply(ops, t1.fp(), l, t2.fp())?;
        self.pre.apply(ops, t2.fp(), l, t1.fp())?;
        let v = t1.to_f32()?;
        Ok(v[..l * 2 * LATENT].to_vec())
    }

    /// Latents [t, 128] (host) to 48 kHz samples (t x 1,920)
    pub fn decode(&self, ops: &Ops, lat: &[f32]) -> Result<Vec<f32>> {
        let t = lat.len() / LATENT;
        if t == 0 {
            return Ok(Vec::new());
        }
        let g = &ops.gpu;
        // the convolutions on the length rounded up: zero latents behind the LSTM's output are what conv_pre's own zero
        // padding reads, and everything after it is causal - the real samples come out the same
        let tb = t.div_ceil(BUCKET) * BUCKET;
        let n = tb * HOP;
        // the widest buffer: 1,536 x t after conv_pre, 768 x 10 t after the first upsample ... 24 x 1,920 t at the end
        let cap = (24 * n).max(1536 * tb) + 1024;
        let (a, b, c, d, e) = (DevBuf::f32(g, cap)?, DevBuf::f32(g, cap)?, DevBuf::f32(g, cap)?, DevBuf::f32(g, cap)?, DevBuf::f32(g, cap)?);
        a.write(0, &crate::ops::bytes(lat))?;
        self.post.apply(ops, a.fp(), t, b.fp())?;
        self.dec_mi.apply(ops, b.fp(), t, a.fp())?;
        if tb > t {
            a.write(t * LATENT * 4, &vec![0u8; (tb - t) * LATENT * 4])?;
        }
        ops.transpose(a.fp(), tb, LATENT, b.fp())?;
        let cp = &self.conv_pre;
        let pad = (cp.k - 1) / 2;
        let mut l = ops.conv(b.fp(), LATENT, tb, &cp.w, cp.co, cp.k, cp.bias(), 1, 1, pad, pad, a.fp())?;
        let mut ch = cp.co;
        // x in a; b: the stage's sum; c: a block's running value; d, e: scratch
        for (up, stage) in self.ups.iter().zip(&self.amps) {
            let stride = up.k / 2;
            ops.conv_up(a.fp(), ch, l, &up.w, up.co, up.k, up.bias(), stride, d.fp())?;
            ch = up.co;
            l *= stride;
            a.copy_within(0, &d, 0, ch * l * 4)?;
            for (j, amp) in stage.iter().enumerate() {
                c.copy_within(0, &a, 0, ch * l * 4)?;
                for i in 0..3 {
                    let (c1, c2) = (&amp.c1[i], &amp.c2[i]);
                    amp.acts[2 * i].apply(ops, c.fp(), ch, l, d.fp())?;
                    ops.conv(d.fp(), ch, l, &c1.w, c1.co, c1.k, c1.bias(), 1, amp.dil[i], amp.dil[i] * (c1.k - 1), 0, e.fp())?;
                    amp.acts[2 * i + 1].apply(ops, e.fp(), ch, l, d.fp())?;
                    ops.conv(d.fp(), ch, l, &c2.w, c2.co, c2.k, c2.bias(), 1, 1, c2.k - 1, 0, e.fp())?;
                    ops.add(c.fp(), e.fp(), ch * l)?;
                }
                if j == 0 {
                    b.copy_within(0, &c, 0, ch * l * 4)?;
                } else {
                    ops.add(b.fp(), c.fp(), ch * l)?;
                }
            }
            ops.nsd.scale(b.ptr(), ch * l, 1.0 / stage.len() as f32)?;
            a.copy_within(0, &b, 0, ch * l * 4)?;
        }
        self.act_post.apply(ops, a.fp(), ch, l, d.fp())?;
        let cq = &self.conv_post;
        ops.conv(d.fp(), ch, l, &cq.w, cq.co, cq.k, cq.bias(), 1, 1, cq.k - 1, 0, e.fp())?;
        let l = t * HOP;
        ops.clamp(e.fp(), l, -1.0, 1.0)?;
        let mut out = vec![0u8; l * 4];
        e.read(0, &mut out)?;
        Ok(out.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}
