//! A recording's speaker embedding by an ECAPA-TDNN x-vector (qwen-tts' `Qwen3TTSSpeakerEncoder`): the voice a clone
//! speaks in, one row the talker's prompt takes in place of a built-in speaker (Qwen3-TTS Base, Libra, Sophon).
//!
//! ```text
//!   24 kHz samples -> log mel (128 bands, 1,024-point STFT a 256-sample hop, Hann, slaney filters to 12 kHz)
//!   -> TDNN k5 to 512 -> 3 x SE-Res2Net (k3, dilations 2 / 3 / 4, scale 8) -> their outputs concatenated (1,536)
//!   -> TDNN k1 -> attentive statistics pooling (mean and deviation, 3,072) -> 1x1 to 2,048
//! ```
//!
//! An [`Ecapa`] is the network as a plan of plain weights ([`Ecapa::load`] reads the checkpoint's `speaker_encoder.*`
//! names through the engine's own tensor reader). It runs on the host (float32, its convolutions over the cores, "same"
//! reflect padding as the reference's) or, after [`Ecapa::attach_gpu`], on the card (`kernels/audio/speakerenc`, float32:
//! the mel stays on the host, float64 over the cores).

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};

use crate::util::{bytes, fft, fold, par_rows, Pack};
use crate::ffi;

pub const RATE: u32 = 24000;
const N_FFT: usize = 1024;
const HOP: usize = 256;
const MELS: usize = 128;
const FMAX: f64 = 12000.0;

/// A 1-D convolution's weights [co, ci, k] and bias
pub struct Conv {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub co: usize,
    pub ci: usize,
    pub k: usize,
    pub dil: usize,
}

pub struct SeRes2 {
    pub tdnn1: Conv,
    pub parts: Vec<Conv>,
    pub tdnn2: Conv,
    pub se1: Conv,
    pub se2: Conv,
}

pub struct Ecapa {
    pub first: Conv,
    pub blocks: Vec<SeRes2>,
    pub mfa: Conv,
    pub asp_tdnn: Conv,
    pub asp_conv: Conv,
    pub fc: Conv,
    filters: Vec<f32>,
    pub dim: usize,
    gpu: Option<EcapaGpu>,
}

/// Reflect index into [0, n) (no edge repeat, as torch's "reflect")
fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let mut i = i;
    if n == 1 {
        return 0;
    }
    while i < 0 || i >= n {
        i = if i < 0 { -i } else { 2 * (n - 1) - i };
    }
    i as usize
}

impl Conv {
    /// x [ci, t] -> [co, t], "same" reflect padding, then ReLU when `relu`
    fn run(&self, x: &[f32], t: usize, relu: bool) -> Vec<f32> {
        let (ci, k, dil) = (self.ci, self.k, self.dil);
        let left = (dil * (k - 1)) / 2;
        // the input's taps gathered once: [ci * k, t]
        let mut cols = vec![0f32; ci * k * t];
        for c in 0..ci {
            for j in 0..k {
                let off = (j * dil) as isize - left as isize;
                let row = &mut cols[(c * k + j) * t..(c * k + j + 1) * t];
                for (i, v) in row.iter_mut().enumerate() {
                    *v = x[c * t + reflect(i as isize + off, t)];
                }
            }
        }
        let mut out = vec![0f32; self.co * t];
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(self.co);
        let per = self.co.div_ceil(threads);
        std::thread::scope(|s| {
            for (ch, o) in out.chunks_mut(per * t).enumerate() {
                let cols = &cols;
                s.spawn(move || {
                    for (r, orow) in o.chunks_mut(t).enumerate() {
                        let co = ch * per + r;
                        orow.fill(self.b[co]);
                        let w = &self.w[co * ci * k..(co + 1) * ci * k];
                        for (q, wv) in w.iter().enumerate() {
                            let col = &cols[q * t..(q + 1) * t];
                            orow.iter_mut().zip(col).for_each(|(a, b)| *a += wv * b);
                        }
                        if relu {
                            orow.iter_mut().for_each(|v| *v = v.max(0.0));
                        }
                    }
                });
            }
        });
        out
    }
}

/// librosa.filters.mel (slaney scale and norm): [n_mels, n_fft / 2 + 1]
pub fn mel_filters(sr: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<f32> {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    let hz_to_mel = |f: f64| if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp };
    let mel_to_hz = |m: f64| if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m };
    let bins = n_fft / 2 + 1;
    let fft: Vec<f64> = (0..bins).map(|i| i as f64 * sr / n_fft as f64).collect();
    let (m0, m1) = (hz_to_mel(fmin), hz_to_mel(fmax));
    let mel_f: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(m0 + (m1 - m0) * i as f64 / (n_mels + 1) as f64)).collect();
    let mut w = vec![0f32; n_mels * bins];
    for i in 0..n_mels {
        let (d0, d1) = (mel_f[i + 1] - mel_f[i], mel_f[i + 2] - mel_f[i + 1]);
        let norm = 2.0 / (mel_f[i + 2] - mel_f[i]);
        for (j, f) in fft.iter().enumerate() {
            let lower = (f - mel_f[i]) / d0;
            let upper = (mel_f[i + 2] - f) / d1;
            w[i * bins + j] = (lower.min(upper).max(0.0) * norm) as f32;
        }
    }
    w
}

/// The reference's mel_spectrogram: [MELS, frames] and the frame count (the frames over the cores: each is independent)
pub fn mel(y: &[f32], filters: &[f32]) -> (Vec<f32>, usize) {
    let pad = (N_FFT - HOP) / 2;
    let n = y.len();
    let padded: Vec<f64> = (0..n + 2 * pad).map(|i| y[reflect(i as isize - pad as isize, n)] as f64).collect();
    if padded.len() < N_FFT {
        return (Vec::new(), 0);
    }
    let frames = 1 + (padded.len() - N_FFT) / HOP;
    let bins = N_FFT / 2 + 1;
    let win: Vec<f64> = (0..N_FFT).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()).collect();
    // [frames, MELS], then transposed
    let mut rows = vec![0f32; frames * MELS];
    par_rows(&mut rows, MELS, &|fr, row| {
        let (mut re, mut im) = (vec![0f64; N_FFT], vec![0f64; N_FFT]);
        let mut mag = vec![0f64; bins];
        for i in 0..N_FFT {
            re[i] = padded[fr * HOP + i] * win[i];
        }
        fft(&mut re, &mut im);
        for (k, m) in mag.iter_mut().enumerate() {
            *m = (re[k] * re[k] + im[k] * im[k] + 1e-9).sqrt();
        }
        for (b, o) in row.iter_mut().enumerate() {
            let s: f64 = filters[b * bins..(b + 1) * bins].iter().zip(&mag).map(|(w, m)| *w as f64 * m).sum();
            *o = s.max(1e-5).ln() as f32;
        }
    });
    let mut out = vec![0f32; MELS * frames];
    for fr in 0..frames {
        for b in 0..MELS {
            out[b * frames + fr] = rows[fr * MELS + b];
        }
    }
    (out, frames)
}

impl Ecapa {
    /// From a Base checkpoint's tensors under `prefix` (`speaker_encoder.`): `shape(name)` and `f32(name)` read a tensor
    /// of the engine's own weight files, `has(name)` asks whether it is there
    pub fn load(prefix: &str, shape: &dyn Fn(&str) -> Result<Vec<usize>>, f32s: &dyn Fn(&str) -> Result<Vec<f32>>, has: &dyn Fn(&str) -> bool) -> Result<Ecapa> {
        let conv = |name: &str, dil: usize| -> Result<Conv> {
            let s = shape(&format!("{name}.weight"))?;
            Ok(Conv { w: f32s(&format!("{name}.weight"))?, b: f32s(&format!("{name}.bias"))?, co: s[0], ci: s[1], k: s[2], dil })
        };
        let p = prefix;
        let first = conv(&format!("{p}blocks.0.conv"), 1)?;
        let mut blocks = Vec::new();
        for (i, dil) in [(1, 2), (2, 3), (3, 4)] {
            let b = format!("{p}blocks.{i}.");
            let parts = (0..)
                .take_while(|j| has(&format!("{b}res2net_block.blocks.{j}.conv.weight")))
                .map(|j| conv(&format!("{b}res2net_block.blocks.{j}.conv"), dil))
                .collect::<Result<Vec<_>>>()?;
            blocks.push(SeRes2 {
                tdnn1: conv(&format!("{b}tdnn1.conv"), 1)?,
                parts,
                tdnn2: conv(&format!("{b}tdnn2.conv"), 1)?,
                se1: conv(&format!("{b}se_block.conv1"), 1)?,
                se2: conv(&format!("{b}se_block.conv2"), 1)?,
            });
        }
        let fc = conv(&format!("{p}fc"), 1)?;
        Ok(Ecapa {
            dim: fc.co,
            first,
            blocks,
            mfa: conv(&format!("{p}mfa.conv"), 1)?,
            asp_tdnn: conv(&format!("{p}asp.tdnn.conv"), 1)?,
            asp_conv: conv(&format!("{p}asp.conv"), 1)?,
            fc,
            filters: mel_filters(RATE as f64, N_FFT, MELS, 0.0, FMAX),
            gpu: None,
        })
    }

    /// Run the network on `gpu` from now on (the audio library's `ns_audio_spk_*` kernels)
    pub fn attach_gpu(&mut self, gpu: &Arc<Gpu>) -> Result<bool> {
        let k = ffi::api()?;
        // SAFETY: arithmetic only.
        if unsafe { (k.supported)(self.fc.co as i64) } != 1 || [&self.first, &self.mfa, &self.asp_tdnn, &self.asp_conv].iter().any(|c| unsafe { (k.supported)(c.co as i64) } != 1) {
            return Ok(false);
        }
        self.gpu = Some(EcapaGpu::new(self, gpu, k)?);
        Ok(true)
    }

    /// Bytes of weights on the card (0 on the host)
    pub fn card_bytes(&self) -> usize {
        self.gpu.as_ref().map_or(0, |g| g.w.len)
    }

    pub fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// 24 kHz mono samples to the speaker's embedding
    pub fn embed(&self, wav: &[f32]) -> Result<Vec<f32>> {
        let (m, t) = mel(wav, &self.filters);
        if t < 2 {
            return Err(Error("the reference recording is too short".into()));
        }
        match &self.gpu {
            Some(g) => g.embed(&m, t),
            None => Ok(self.embed_mel_host(&m, t)),
        }
    }

    /// 24 kHz mono samples to the embedding, on the host (the reference path)
    pub fn embed_host(&self, wav: &[f32]) -> Result<Vec<f32>> {
        let (m, t) = mel(wav, &self.filters);
        if t < 2 {
            return Err(Error("the reference recording is too short".into()));
        }
        Ok(self.embed_mel_host(&m, t))
    }

    /// The embedding of a mel spectrogram [128, t], on the card when it is there
    pub fn embed_mel(&self, m: &[f32], t: usize) -> Result<Vec<f32>> {
        match &self.gpu {
            Some(g) => g.embed(m, t),
            None => Ok(self.embed_mel_host(m, t)),
        }
    }

    /// The mel spectrogram [128, frames] of 24 kHz samples and its frames
    pub fn mel(&self, wav: &[f32]) -> (Vec<f32>, usize) {
        mel(wav, &self.filters)
    }

    /// The embedding of a mel spectrogram [128, t], on the host
    pub fn embed_mel_host(&self, m: &[f32], t: usize) -> Vec<f32> {
        let mut x = self.first.run(m, t, true);
        let mut outs = Vec::new();
        for b in &self.blocks {
            let h = b.tdnn1.run(&x, t, true);
            let scale = b.parts.len() + 1;
            let w = h.len() / t / scale;
            let mut r2 = vec![0f32; h.len()];
            r2[..w * t].copy_from_slice(&h[..w * t]);
            let mut prev: Vec<f32> = Vec::new();
            for (i, c) in b.parts.iter().enumerate() {
                let mut part = h[(i + 1) * w * t..(i + 2) * w * t].to_vec();
                if i > 0 {
                    part.iter_mut().zip(&prev).for_each(|(a, b)| *a += b);
                }
                prev = c.run(&part, t, true);
                r2[(i + 1) * w * t..(i + 2) * w * t].copy_from_slice(&prev);
            }
            let mut h = b.tdnn2.run(&r2, t, true);
            // squeeze-excitation over the time mean
            let ch = h.len() / t;
            let mean: Vec<f32> = (0..ch).map(|c| h[c * t..(c + 1) * t].iter().sum::<f32>() / t as f32).collect();
            let s1 = b.se1.run(&mean, 1, true);
            let s2 = b.se2.run(&s1, 1, false);
            for c in 0..ch {
                let g = 1.0 / (1.0 + (-s2[c]).exp());
                h[c * t..(c + 1) * t].iter_mut().zip(&x[c * t..(c + 1) * t]).for_each(|(v, r)| *v = *v * g + r);
            }
            x = h;
            outs.push(x.clone());
        }
        let cat: Vec<f32> = outs.concat();
        let x = self.mfa.run(&cat, t, true);
        let ch = x.len() / t;
        // attentive statistics pooling
        let stats = |w: &dyn Fn(usize, usize) -> f32| -> (Vec<f32>, Vec<f32>) {
            let mut mean = vec![0f32; ch];
            let mut std = vec![0f32; ch];
            for c in 0..ch {
                let row = &x[c * t..(c + 1) * t];
                let m: f32 = row.iter().enumerate().map(|(i, v)| w(c, i) * v).sum();
                let v: f32 = row.iter().enumerate().map(|(i, v)| w(c, i) * (v - m) * (v - m)).sum();
                mean[c] = m;
                std[c] = v.max(1e-12).sqrt();
            }
            (mean, std)
        };
        let (mean, std) = stats(&|_, _| 1.0 / t as f32);
        let mut att_in = x.clone();
        for v in [&mean, &std] {
            for x in v {
                att_in.extend(std::iter::repeat_n(*x, t));
            }
        }
        let mut a = self.asp_tdnn.run(&att_in, t, true);
        a.iter_mut().for_each(|v| *v = v.tanh());
        let mut a = self.asp_conv.run(&a, t, false);
        for c in 0..ch {
            let row = &mut a[c * t..(c + 1) * t];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut s = 0.0;
            row.iter_mut().for_each(|v| {
                *v = (*v - mx).exp();
                s += *v;
            });
            row.iter_mut().for_each(|v| *v /= s);
        }
        let (mean, std) = stats(&|c, i| a[c * t + i]);
        let pooled = [mean, std].concat();
        self.fc.run(&pooled, 1, false)
    }
}

// ---- the network on the card

/// A convolution on the card: offsets (floats) into the packed weights, w [ci][k][co]
struct CG {
    w: usize,
    bias: usize,
    ci: usize,
    co: usize,
    k: usize,
    dil: usize,
}

struct BlockG {
    tdnn1: CG,
    parts: Vec<CG>,
    tdnn2: CG,
    se1: CG,
    se2: CG,
}

struct EcapaGpu {
    gpu: Arc<Gpu>,
    k: &'static ffi::Api,
    w: DevBuf,
    first: CG,
    blocks: Vec<BlockG>,
    mfa: CG,
    asp_tdnn: CG,
    asp_conv: CG,
    fc: CG,
}

impl Pack {
    fn cg(&mut self, c: &Conv) -> CG {
        let (w, _) = fold(&c.w, None, c.co, c.ci, c.k, None);
        CG { w: self.push(&w), bias: self.push(&c.b), ci: c.ci, co: c.co, k: c.k, dil: c.dil }
    }
}

impl EcapaGpu {
    fn new(e: &Ecapa, gpu: &Arc<Gpu>, k: &'static ffi::Api) -> Result<EcapaGpu> {
        let mut p = Pack::default();
        let first = p.cg(&e.first);
        let blocks = e.blocks.iter().map(|b| BlockG {
            tdnn1: p.cg(&b.tdnn1),
            parts: b.parts.iter().map(|c| p.cg(c)).collect(),
            tdnn2: p.cg(&b.tdnn2),
            se1: p.cg(&b.se1),
            se2: p.cg(&b.se2),
        }).collect();
        let (mfa, asp_tdnn, asp_conv, fc) = (p.cg(&e.mfa), p.cg(&e.asp_tdnn), p.cg(&e.asp_conv), p.cg(&e.fc));
        let data = bytes(&p.data);
        let w = DevBuf::new(gpu, data.len())?;
        w.write(0, &data)?;
        Ok(EcapaGpu { gpu: gpu.clone(), k, w, first, blocks, mfa, asp_tdnn, asp_conv, fc })
    }

    fn wp(&self, at: usize) -> *const f32 {
        self.w.fp().wrapping_add(at) as *const f32
    }

    fn buf(&self, floats: usize) -> Result<DevBuf> {
        DevBuf::new(&self.gpu, floats * 4)
    }

    /// x ([ci, l]) through `c` ("same" reflect padding), `ci` input channels from the weights' first (`ci` <= c.ci), the
    /// weights from row `w_off` of its input channels; out [co, l]; `act`: 0 none, 1 ReLU, 3 ReLU then tanh
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, x: *const f32, ci: usize, l: usize, c: &CG, w_row: usize, bias: *const f32, act: i32, out: *mut f32) -> Result<()> {
        let pad = c.dil * (c.k - 1) / 2;
        // SAFETY: x [ci, l], out [co, l]: the sizes the plan was made with.
        ffi::check(unsafe { (self.k.conv1d)(self.gpu.raw(), x, ci as i64, l as i64, self.wp(c.w + w_row * c.k * c.co), c.co as i64, c.k as i64, 1, c.dil as i64,
                          pad as i64, std::ptr::null(), bias, std::ptr::null(), act, 1, out) }, "ecapa conv")
    }

    fn embed(&self, mel: &[f32], t: usize) -> Result<Vec<f32>> {
        let raw = self.gpu.raw();
        let k = self.k;
        let xin = self.buf(MELS * t)?;
        xin.write(0, &bytes(mel))?;
        // the three blocks' outputs, side by side: [3 x 512, t]
        let c = self.first.co;
        let cat = self.buf(self.blocks.len() * c * t)?;
        let x0 = self.buf(c * t)?;
        self.conv(xin.fp(), MELS, t, &self.first, 0, self.wp(self.first.bias), 1, x0.fp())?;
        let (h, h2, tmp) = (self.buf(c * t)?, self.buf(c * t)?, self.buf(c * t)?);
        let (mean, s1, s2) = (self.buf(c)?, self.buf(self.blocks[0].se1.co)?, self.buf(c)?);
        let mut x: *const f32 = x0.fp();
        for (bi, b) in self.blocks.iter().enumerate() {
            self.conv(x, b.tdnn1.ci, t, &b.tdnn1, 0, self.wp(b.tdnn1.bias), 1, h.fp())?;
            // Res2Net: slice 0 is as it is; slice i + 1 = conv(h slice i + 1 + the previous output), in place in `h`
            let w = c / (b.parts.len() + 1);
            for (i, p) in b.parts.iter().enumerate() {
                let slice = h.fp().wrapping_add((i + 1) * w * t);
                let prev = h.fp().wrapping_add(i * w * t) as *const f32;
                // SAFETY: slices of h [512, t], tmp [w, t].
                ffi::check(unsafe { (k.add)(raw, slice, if i > 0 { prev } else { std::ptr::null() }, (w * t) as i64, tmp.fp()) }, "ecapa res2net add")?;
                self.conv(tmp.fp(), p.ci, t, p, 0, self.wp(p.bias), 1, slice)?;
            }
            self.conv(h.fp(), b.tdnn2.ci, t, &b.tdnn2, 0, self.wp(b.tdnn2.bias), 1, h2.fp())?;
            // squeeze-excitation over the time mean, the gate and the block's input added, into this block's rows of `cat`
            // SAFETY: h2 [512, t], mean [512].
            ffi::check(unsafe { (k.tmean)(raw, h2.fp(), c as i64, t as i64, mean.fp()) }, "ecapa mean")?;
            self.conv(mean.fp(), b.se1.ci, 1, &b.se1, 0, self.wp(b.se1.bias), 1, s1.fp())?;
            self.conv(s1.fp(), b.se2.ci, 1, &b.se2, 0, self.wp(b.se2.bias), 0, s2.fp())?;
            let out = cat.fp().wrapping_add(bi * c * t);
            // SAFETY: h2, x [512, t], s2 [512], out a slice of cat.
            ffi::check(unsafe { (k.se_res)(raw, h2.fp(), s2.fp(), x, c as i64, t as i64, out) }, "ecapa squeeze-excitation")?;
            x = out;
        }
        let mc = self.mfa.co;
        let xm = self.buf(mc * t)?;
        self.conv(cat.fp(), self.mfa.ci, t, &self.mfa, 0, self.wp(self.mfa.bias), 1, xm.fp())?;
        // attentive statistics pooling: the uniform mean and deviation, then the attention over (x, mean, deviation)
        let stats = self.buf(2 * mc)?;
        // SAFETY: xm [mc, t], stats 2 x mc.
        ffi::check(unsafe { (k.wstats)(raw, xm.fp(), std::ptr::null(), mc as i64, t as i64, stats.fp()) }, "ecapa statistics")?;
        // the attention's first convolution over [x; mean; deviation]: x's part over time, the constant rows' part once
        let ah = self.asp_tdnn.co;
        let bias = self.buf(ah)?;
        self.conv(stats.fp(), 2 * mc, 1, &self.asp_tdnn, mc, self.wp(self.asp_tdnn.bias), 0, bias.fp())?;
        let a1 = self.buf(ah * t)?;
        self.conv(xm.fp(), mc, t, &self.asp_tdnn, 0, bias.fp(), 3, a1.fp())?;
        let a2 = self.buf(mc * t)?;
        self.conv(a1.fp(), self.asp_conv.ci, t, &self.asp_conv, 0, self.wp(self.asp_conv.bias), 0, a2.fp())?;
        // SAFETY: a2 [mc, t]; xm and a2 as above; pooled 2 x mc.
        ffi::check(unsafe { (k.softmax)(raw, a2.fp(), mc as i64, t as i64) }, "ecapa softmax")?;
        let pooled = self.buf(2 * mc)?;
        ffi::check(unsafe { (k.wstats)(raw, xm.fp(), a2.fp(), mc as i64, t as i64, pooled.fp()) }, "ecapa attentive statistics")?;
        let e = self.buf(self.fc.co)?;
        self.conv(pooled.fp(), self.fc.ci, 1, &self.fc, 0, self.wp(self.fc.bias), 0, e.fp())?;
        e.to_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reflect_and_filters() {
        assert_eq!((-2..7).map(|i| reflect(i, 5)).collect::<Vec<_>>(), vec![2, 1, 0, 1, 2, 3, 4, 3, 2]);
        let f = mel_filters(24000.0, 1024, 128, 0.0, 12000.0);
        assert_eq!(f.len(), 128 * 513);
        // every band has weight, none below zero
        for b in 0..128 {
            assert!(f[b * 513..(b + 1) * 513].iter().any(|v| *v > 0.0));
        }
        assert!(f.iter().all(|v| *v >= 0.0));
    }

    #[test]
    fn the_mel_has_a_frame_a_hop_and_a_floor() {
        let f = mel_filters(24000.0, 1024, 128, 0.0, 12000.0);
        let y: Vec<f32> = (0..24000).map(|i| (i as f32 * 0.07).sin() * 0.2).collect();
        let (m, t) = mel(&y, &f);
        assert_eq!(t, 1 + (24000 + 768 - 1024) / 256);
        assert_eq!(m.len(), 128 * t);
        assert!(m.iter().all(|v| v.is_finite() && *v >= 1e-5f32.ln() - 1e-3));
        assert_eq!(mel(&y[..10], &f).1, 0);
    }

    #[test]
    fn a_same_padded_conv_reflects_at_both_ends() {
        // k = 3, dilation 2: left = 2; x = 1 2 3 4 5; the kernel picks x[i - 2], x[i], x[i + 2] (reflected)
        let c = Conv { w: vec![1.0, 10.0, 100.0], b: vec![0.0], co: 1, ci: 1, k: 3, dil: 2 };
        let y = c.run(&[1.0, 2.0, 3.0, 4.0, 5.0], 5, false);
        // i = 0: x[2] + 10 x[0] + 100 x[2]; i = 4: x[2] + 10 x[4] + 100 x[2]
        assert_eq!(y[0], 3.0 + 10.0 + 300.0);
        assert_eq!(y[4], 3.0 + 50.0 + 300.0);
        assert_eq!(y[2], 1.0 + 30.0 + 500.0);
    }
}
