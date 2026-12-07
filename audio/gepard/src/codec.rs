//! NVIDIA's NeMo NanoCodec (nemo-nano-codec-22khz-1.89kbps-21.5fps), read from its .nemo (a tar of model_config.yaml and
//! model_weights.ckpt): 22,050 Hz, 1,024 samples a frame, 8 FSQ codebooks of 4 dimensions (levels 8, 7, 6, 6).
//!
//! - The decoder (NeMo's CausalHiFiGANDecoder): a causal convolution of 7 to 864 channels, then 5 stages, each a half-snake,
//!   a transposed convolution with a group an output (up 8, 8, 4, 2, 2; the channels halved) and a HiFi-GAN residual layer
//!   (the mean of three chains, kernels 3 / 7 / 11, of three residual blocks, dilations 1 / 3 / 5: half-snake, causal
//!   convolution, half-snake, causal convolution, added back); a half-snake, a causal convolution of 3 to one channel,
//!   clamped to [-1, 1].
//! - The encoder, for a recording to clone (NeMo's HiFiGANEncoder, not causal; replicate padding): a convolution of 7 to 24
//!   channels, 5 stages (a residual layer as above with leaky ReLUs, a leaky ReLU, a strided convolution down 2, 2, 4, 8,
//!   8 doubling the channels), a leaky ReLU and a convolution of 7 to 32. Its output is quantized on the host (FSQ).
//!
//! The weights are float32 on the GPU, their weight norms folded in at load; the convolutions on oneDNN (mm3's), the
//! grouped transposed convolutions, the activations and the padding on this engine's kernels.

use std::path::Path;

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_gguf::pth::Pth;

use crate::lm::{CHANNELS, LEVELS};
use crate::ops::Ops;

pub const RATE: u32 = 22050;
/// samples a frame
pub const HOP: usize = 1024;
const KERNELS: [usize; 3] = [3, 7, 11];
const DILATIONS: [usize; 3] = [1, 3, 5];
const UP: [usize; 5] = [8, 8, 4, 2, 2];
const DOWN: [usize; 5] = [2, 2, 4, 8, 8];

/// A convolution's folded weight [co, ci, k] and bias on the GPU
struct Conv {
    w: DevBuf,
    b: DevBuf,
    co: usize,
    ci: usize,
    k: usize,
}

struct Res {
    alpha_in: Option<DevBuf>,
    conv_in: Conv,
    alpha_skip: Option<DevBuf>,
    conv_skip: Conv,
    dil: usize,
}

struct Stage {
    /// the decoder's activation before the stage and its transposed convolution [ci, k] (the encoder's: its strided one)
    alpha: Option<DevBuf>,
    up: Option<Conv>,
    down: Option<Conv>,
    /// [kernel][dilation]
    res: Vec<Vec<Res>>,
}

pub struct Codec {
    dec_pre: Conv,
    dec: Vec<Stage>,
    dec_post_alpha: DevBuf,
    dec_post: Conv,
    enc_pre: Conv,
    enc: Vec<Stage>,
    enc_post: Conv,
    bytes: usize,
    /// the decoder's work buffers for a window (made at the first decode, kept)
    bufs: std::sync::Mutex<Option<Bufs>>,
}

/// A checkpoint's tensor as float32 (`prefix` before its name)
fn t(p: &Pth, prefix: &str, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let n = format!("{prefix}{name}");
    let shape = p.need(&n).map_err(|e| Error(e.0))?.shape.clone();
    Ok((p.f32(&n).map_err(|e| Error(e.0))?, shape))
}

/// A weight-normed convolution `name` (`<name>.conv.parametrizations.weight.original0/1`, `<name>.conv.bias`): w = g v / |v|
/// over all but the first dimension
fn conv(ops: &Ops, p: &Pth, prefix: &str, name: &str) -> Result<Conv> {
    let (g, _) = t(p, prefix, &format!("{name}.conv.parametrizations.weight.original0"))?;
    let (v, shape) = t(p, prefix, &format!("{name}.conv.parametrizations.weight.original1"))?;
    let (b, _) = t(p, prefix, &format!("{name}.conv.bias"))?;
    if shape.len() != 3 || g.len() != shape[0] {
        return Err(Error(format!("{prefix}{name}: a weight of {shape:?}")));
    }
    let row = shape[1] * shape[2];
    let mut w = v.clone();
    for (o, gw) in g.iter().enumerate() {
        let r = &mut w[o * row..(o + 1) * row];
        let norm = r.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
        let s = (*gw as f64 / norm.max(1e-30)) as f32;
        for x in r.iter_mut() {
            *x *= s;
        }
    }
    Ok(Conv { w: DevBuf::from_f32(&ops.gpu, &w)?, b: DevBuf::from_f32(&ops.gpu, &b)?, co: shape[0], ci: shape[1], k: shape[2] })
}

fn alpha(ops: &Ops, p: &Pth, prefix: &str, name: &str) -> Result<DevBuf> {
    DevBuf::from_f32(&ops.gpu, &t(p, prefix, &format!("{name}.activation.snake_act.alpha"))?.0)
}

fn res(ops: &Ops, p: &Pth, prefix: &str, layer: &str, snake: bool) -> Result<Vec<Vec<Res>>> {
    let mut out = Vec::new();
    for (ki, kernel) in KERNELS.iter().enumerate() {
        let mut chain = Vec::new();
        for (di, dil) in DILATIONS.iter().enumerate() {
            let b = format!("{layer}.res_blocks.{ki}.res_blocks.{di}");
            let r = Res {
                alpha_in: if snake { Some(alpha(ops, p, prefix, &format!("{b}.input_activation"))?) } else { None },
                conv_in: conv(ops, p, prefix, &format!("{b}.input_conv"))?,
                alpha_skip: if snake { Some(alpha(ops, p, prefix, &format!("{b}.skip_activation"))?) } else { None },
                conv_skip: conv(ops, p, prefix, &format!("{b}.skip_conv"))?,
                dil: *dil,
            };
            if r.conv_in.k != *kernel {
                return Err(Error(format!("{prefix}{b}: kernel {}, not {kernel}", r.conv_in.k)));
            }
            chain.push(r);
        }
        out.push(chain);
    }
    Ok(out)
}

/// Work buffers of `n` floats each
struct Bufs {
    x: DevBuf,
    a: DevBuf,
    b: DevBuf,
    acc: DevBuf,
    br: DevBuf,
    /// a padded copy (the encoder's replicate padding)
    pad: DevBuf,
}

impl Bufs {
    /// `pad`: the encoder's padded copies need a buffer of their own (the decoder's causal convolutions pad in oneDNN)
    fn new(ops: &Ops, n: usize, pad: bool) -> Result<Bufs> {
        let f = || DevBuf::f32(&ops.gpu, n);
        Ok(Bufs { x: f()?, a: f()?, b: f()?, acc: f()?, br: f()?, pad: if pad { f()? } else { DevBuf::f32(&ops.gpu, 1)? } })
    }
}

impl Codec {
    pub fn load(ops: &Ops, path: &Path) -> Result<Codec> {
        let p = Pth::open(path).map_err(|e| Error(e.0))?;
        let pre = p.prefix_of("audio_decoder.pre_conv.conv.bias").ok_or_else(|| Error(format!("{}: not a NanoCodec (no audio_decoder)", path.display())))?;
        let d = format!("{pre}audio_decoder.");
        let e = format!("{pre}audio_encoder.");
        let mut dec = Vec::new();
        for (i, r) in UP.iter().enumerate() {
            let up = conv(ops, &p, &d, &format!("up_sample_conv_layers.{i}"))?;
            if up.k != 2 * r {
                return Err(Error(format!("the decoder's stage {i}: kernel {}, not {}", up.k, 2 * r)));
            }
            dec.push(Stage { alpha: Some(alpha(ops, &p, &d, &format!("activations.{i}"))?), up: Some(up), down: None, res: res(ops, &p, &d, &format!("res_layers.{i}"), true)? });
        }
        let mut enc = Vec::new();
        for (i, r) in DOWN.iter().enumerate() {
            let down = conv(ops, &p, &e, &format!("down_sample_conv_layers.{i}"))?;
            if down.k != 2 * r {
                return Err(Error(format!("the encoder's stage {i}: kernel {}, not {}", down.k, 2 * r)));
            }
            enc.push(Stage { alpha: None, up: None, down: Some(down), res: res(ops, &p, &e, &format!("res_layers.{i}"), false)? });
        }
        let c = Codec {
            dec_pre: conv(ops, &p, &d, "pre_conv")?,
            dec,
            dec_post_alpha: alpha(ops, &p, &d, "post_activation")?,
            dec_post: conv(ops, &p, &d, "post_conv")?,
            enc_pre: conv(ops, &p, &e, "pre_conv")?,
            enc,
            enc_post: conv(ops, &p, &e, "post_conv")?,
            bytes: 0,
            bufs: std::sync::Mutex::new(None),
        };
        if c.dec_pre.ci != CHANNELS || c.enc_post.co != CHANNELS {
            return Err(Error(format!("{}: a codec of {} / {} channels, Gepard's has 32", path.display(), c.dec_pre.ci, c.enc_post.co)));
        }
        let bytes = p.tensors.keys().filter(|k| k.contains("audio_decoder.") || k.contains("audio_encoder.")).map(|k| p.tensors[k].elements() * 4).sum();
        Ok(Codec { bytes, ..c })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// A causal convolution (stride 1) of x [ci, l] into out [co, l]
    fn causal(ops: &Ops, c: &Conv, x: *const f32, l: usize, dil: usize, out: *mut f32) -> Result<()> {
        ops.conv(x, c.ci, l, &c.w, c.co, c.k, c.b.fp(), 1, dil, (c.k - 1) * dil, 0, out, l)
    }

    /// A convolution with `pad` replicated samples either side (through `tmp`) of x [ci, l]: out [co, (l + 2 pad - k) / s + 1]
    #[allow(clippy::too_many_arguments)]
    fn same(ops: &Ops, c: &Conv, x: *const f32, l: usize, dil: usize, stride: usize, pad: usize, tmp: &DevBuf, out: *mut f32) -> Result<usize> {
        ops.pad_rep(x, c.ci, l, pad, pad, tmp.fp())?;
        let lp = l + 2 * pad;
        let lo = (lp - (c.k - 1) * dil - 1) / stride + 1;
        ops.conv(tmp.fp(), c.ci, lp, &c.w, c.co, c.k, c.b.fp(), stride, dil, 0, 0, out, lo)?;
        Ok(lo)
    }

    /// A HiFi-GAN residual layer on b.x [c, l] in place: the mean of the three chains
    fn res_layer(ops: &Ops, res: &[Vec<Res>], c: usize, l: usize, causal: bool, b: &Bufs) -> Result<()> {
        let n = c * l;
        let snake_c = if causal { c / 2 } else { 0 };
        for (ki, chain) in res.iter().enumerate() {
            ops.blend(b.br.fp(), b.x.fp(), b.x.fp(), n, 1.0, 0.0)?;
            for r in chain {
                ops.blend(b.a.fp(), b.br.fp(), b.br.fp(), n, 1.0, 0.0)?;
                ops.half_snake(b.a.fp(), c, l, snake_c, r.alpha_in.as_ref().map_or(std::ptr::null(), |a| a.ptr()))?;
                if causal {
                    Codec::causal(ops, &r.conv_in, b.a.fp(), l, r.dil, b.b.fp())?;
                } else {
                    Codec::same(ops, &r.conv_in, b.a.fp(), l, r.dil, 1, (r.conv_in.k * r.dil - r.dil) / 2, &b.pad, b.b.fp())?;
                }
                ops.half_snake(b.b.fp(), c, l, snake_c, r.alpha_skip.as_ref().map_or(std::ptr::null(), |a| a.ptr()))?;
                if causal {
                    Codec::causal(ops, &r.conv_skip, b.b.fp(), l, 1, b.a.fp())?;
                } else {
                    Codec::same(ops, &r.conv_skip, b.b.fp(), l, 1, 1, (r.conv_skip.k - 1) / 2, &b.pad, b.a.fp())?;
                }
                ops.add(b.br.fp(), b.a.fp(), n)?;
            }
            if ki == 0 {
                ops.blend(b.acc.fp(), b.br.fp(), b.br.fp(), n, 1.0 / 3.0, 0.0)?;
            } else {
                ops.blend(b.acc.fp(), b.acc.fp(), b.br.fp(), n, 1.0, 1.0 / 3.0)?;
            }
        }
        ops.blend(b.x.fp(), b.acc.fp(), b.acc.fp(), n, 1.0, 0.0)
    }

    /// Frames' codes dequantized, [32, n] (n >= frames: the rest zeros)
    fn deq(frames: &[[u8; CHANNELS]], n: usize) -> Vec<f32> {
        let mut deq = vec![0f32; CHANNELS * n];
        for (t, f) in frames.iter().enumerate() {
            for (c, code) in f.iter().enumerate() {
                let half = (LEVELS[c % 4] / 2) as f32;
                deq[c * n + t] = (*code as f32 - half) / half;
            }
        }
        deq
    }

    /// The decoder's work buffers for n frames
    fn dec_bufs(&self, ops: &Ops, n: usize) -> Result<Bufs> {
        let (mut c, mut l, mut m) = (self.dec_pre.co, n, self.dec_pre.co * n);
        for r in UP {
            c /= 2;
            l *= r;
            m = m.max(c * l);
        }
        Bufs::new(ops, m, false)
    }

    /// How many frames before an output frame its sound depends on (the decoder is causal): the post convolution, each
    /// stage's longest residual chain and its transposed convolution's previous input, the pre convolution - in output
    /// samples, as frames rounded up, plus one
    pub fn context_frames(&self) -> usize {
        let hop = HOP as f64;
        let mut s = (self.dec_post.k - 1) as f64;
        let mut rate = hop;
        for (st, r) in self.dec.iter().zip(UP).rev() {
            let chain = st.res.iter().map(|ch| ch.iter().map(|b| (b.conv_in.k - 1) * b.dil + (b.conv_skip.k - 1)).sum::<usize>()).max().unwrap_or(0);
            s += chain as f64 * hop / rate;
            rate /= r as f64;
            // the transposed convolution (kernel 2 r) reads the input sample before: up to 2 input samples back
            s += 2.0 * hop / rate;
        }
        s += (self.dec_pre.k - 1) as f64 * hop;
        (s / hop).ceil() as usize + 1
    }

    /// The frames a decode runs on: the context and 32 frames, a multiple of 32 (every decode one shape, so oneDNN makes
    /// its primitives once: `warm`)
    pub fn window(&self) -> usize {
        (self.context_frames() + 32).next_multiple_of(32)
    }

    /// The window sizes a whole decode picks from: `window()`, twice and four times it (the shortest that holds an
    /// utterance, so little of a window is padding; a longer utterance in the largest, stepping by it less the context)
    pub fn windows(&self) -> [usize; 3] {
        let w = self.window();
        [w, 2 * w, 4 * w]
    }

    /// The decoder's primitives made (a window of silence decoded in each size)
    pub fn warm(&self, ops: &Ops) -> Result<()> {
        for w in self.windows() {
            self.decode_in(ops, &[[0u8; CHANNELS]; 1], 0, 1, w)?;
        }
        Ok(())
    }

    /// Frames' per-dimension codes [n, 32] to 22,050 Hz samples (n x 1,024): the shortest window that holds them, or
    /// windows of the largest size, each the context and the next frames (the decoder is causal: exact; a few shapes)
    pub fn decode(&self, ops: &Ops, frames: &[[u8; CHANNELS]]) -> Result<Vec<f32>> {
        let n = frames.len();
        let ws = self.windows();
        if let Some(w) = ws.iter().find(|w| **w >= n) {
            return if n == 0 { Ok(Vec::new()) } else { self.decode_in(ops, frames, 0, n, *w) };
        }
        let big = ws[2];
        let step = big - self.context_frames();
        let mut out = Vec::with_capacity(n * HOP);
        let mut done = 0;
        while done < n {
            let to = (done + step).min(n);
            out.extend(self.decode_in(ops, frames, done, to, big)?);
            done = to;
        }
        Ok(out)
    }

    /// The sound of frames [from, to) of `frames` in a window of `window()` frames (a stream's piece): `decode_in`
    pub fn decode_window(&self, ops: &Ops, frames: &[[u8; CHANNELS]], from: usize, to: usize) -> Result<Vec<f32>> {
        self.decode_in(ops, frames, from, to, self.window())
    }

    /// The sound of frames [from, to) of `frames`: one window of `w` frames ending at `to` (from the start when it fits,
    /// zeros after `to`), its last to - from frames. The frames before `from` in the window must be the decoder's context:
    /// from the start, or at least `context_frames()`. The work buffers are made once, for the largest window
    pub fn decode_in(&self, ops: &Ops, frames: &[[u8; CHANNELS]], from: usize, to: usize, w: usize) -> Result<Vec<f32>> {
        let ctx = self.context_frames();
        let start = to.saturating_sub(w);
        if from >= to || to > frames.len() || (start > 0 && from < start + ctx) || w > self.windows()[2] {
            return Err(Error(format!("decode frames {from}..{to} of {}: a window of {w} holds {} new frames after its context of {ctx}", frames.len(), w.saturating_sub(ctx))));
        }
        let deq = Codec::deq(&frames[start..to], w);
        let mut slot = self.bufs.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(self.dec_bufs(ops, self.windows()[2])?);
        }
        let all = self.run_decoder(ops, &deq, w, slot.as_ref().expect("made"))?;
        Ok(all[(from - start) * HOP..(to - start) * HOP].to_vec())
    }

    /// Frames' codes to samples in one pass of their own length (the check's: the decode before the windows)
    pub fn decode_whole(&self, ops: &Ops, frames: &[[u8; CHANNELS]]) -> Result<Vec<f32>> {
        let n = frames.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let b = self.dec_bufs(ops, n)?;
        self.run_decoder(ops, &Codec::deq(frames, n), n, &b)
    }

    /// The decoder over deq [32, n]
    fn run_decoder(&self, ops: &Ops, deq: &[f32], n: usize, b: &Bufs) -> Result<Vec<f32>> {
        let x0 = DevBuf::from_f32(&ops.gpu, deq)?;
        Codec::causal(ops, &self.dec_pre, x0.fp(), n, 1, b.x.fp())?;
        let (mut c, mut l) = (self.dec_pre.co, n);
        for (s, r) in self.dec.iter().zip(UP) {
            let up = s.up.as_ref().expect("a decoder stage");
            ops.half_snake(b.x.fp(), c, l, c / 2, s.alpha.as_ref().map_or(std::ptr::null(), |a| a.ptr()))?;
            ops.up(b.x.fp(), c, l, &up.w, c / 2, up.k, r, &up.b, b.a.fp())?;
            c /= 2;
            l *= r;
            ops.blend(b.x.fp(), b.a.fp(), b.a.fp(), c * l, 1.0, 0.0)?;
            Codec::res_layer(ops, &s.res, c, l, true, b)?;
        }
        ops.half_snake(b.x.fp(), c, l, c / 2, self.dec_post_alpha.ptr())?;
        Codec::causal(ops, &self.dec_post, b.x.fp(), l, 1, b.a.fp())?;
        ops.gpu.sync()?;
        let mut out = vec![0u8; l * 4];
        b.a.read(0, &mut out)?;
        Ok(out.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]).clamp(-1.0, 1.0)).collect())
    }

    /// The encoder's output [32, n] of 22,050 Hz samples (a multiple of 1,024: n = samples / 1,024)
    pub fn encode(&self, ops: &Ops, wav: &[f32]) -> Result<Vec<f32>> {
        let l0 = wav.len();
        if l0 == 0 || !l0.is_multiple_of(HOP) {
            return Err(Error(format!("{l0} samples: not whole frames of {HOP}")));
        }
        let c0 = self.enc_pre.co;
        let b = Bufs::new(ops, c0 * (l0 + 64), true)?;
        let x0 = DevBuf::from_f32(&ops.gpu, wav)?;
        let mut l = Codec::same(ops, &self.enc_pre, x0.fp(), l0, 1, 1, (self.enc_pre.k - 1) / 2, &b.b, b.x.fp())?;
        let mut c = c0;
        for (s, r) in self.enc.iter().zip(DOWN) {
            Codec::res_layer(ops, &s.res, c, l, false, &b)?;
            ops.half_snake(b.x.fp(), c, l, 0, std::ptr::null())?;
            let down = s.down.as_ref().expect("an encoder stage");
            l = Codec::same(ops, down, b.x.fp(), l, 1, r, r.div_ceil(2), &b.b, b.a.fp())?;
            c = down.co;
            ops.blend(b.x.fp(), b.a.fp(), b.a.fp(), c * l, 1.0, 0.0)?;
        }
        ops.half_snake(b.x.fp(), c, l, 0, std::ptr::null())?;
        let lo = Codec::same(ops, &self.enc_post, b.x.fp(), l, 1, 1, (self.enc_post.k - 1) / 2, &b.b, b.a.fp())?;
        if lo * HOP != l0 {
            return Err(Error(format!("the encoder made {lo} frames of {l0} samples")));
        }
        ops.gpu.sync()?;
        let mut out = vec![0u8; CHANNELS * lo * 4];
        b.a.read(0, &mut out)?;
        Ok(out.chunks_exact(4).map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect())
    }
}

/// The encoder's output [32, n] quantized as NeMo's FSQ (per codebook of 4 dimensions, levels 8, 7, 6, 6):
/// round(s tanh(x + atanh-shift) - offset) + L / 2, s = (L - 1) / 2 (1 - 1e-3), offset 0.5 for an even L; codes [n, 32]
pub fn quantize(enc: &[f32]) -> Vec<u8> {
    let n = enc.len() / CHANNELS;
    let mut out = vec![0u8; n * CHANNELS];
    for c in 0..CHANNELS {
        let lv = LEVELS[c % 4] as f32;
        let scale = (lv - 1.0) / 2.0 * (1.0 - 1e-3);
        let offset = if LEVELS[c % 4].is_multiple_of(2) { 0.5f32 } else { 0.0 };
        let shift = (offset / scale).tan();
        for t in 0..n {
            let v = scale * (enc[c * n + t] + shift).tanh() - offset;
            let code = v.round_ties_even() + (LEVELS[c % 4] / 2) as f32;
            out[t * CHANNELS + c] = code.clamp(0.0, lv - 1.0) as u8;
        }
    }
    out
}
