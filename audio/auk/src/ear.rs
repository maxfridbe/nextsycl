//! The recording the voice is taken from, as the Thinker reads it: Whisper's log-mel features and the Qwen2.5-Omni audio
//! tower (transformers' Qwen2_5OmniAudioEncoder), whose rows stand in the prompt for its `<|AUDIO|>` tokens.
//!
//! ```text
//!   16 kHz samples (the extractor pads them with zeros to 30 s; frames past the recording's end are cut)
//!   -> Whisper's log-mel: 400-point Hann STFT every 160, centred and reflected, 128 Slaney bands, log10 floored 8 below
//!      the maximum, (x + 4) / 4: L = ceil(n / 160) frames
//!   -> chunks of 200 frames, each its own sequence: a convolution (128 -> 1280, 3) + GELU, one of stride 2 + GELU, the
//!      sinusoids of the position in the chunk
//!   -> 32 layers of 1280 (20 heads, attention within a chunk, GELU MLP of 5,120)
//!   -> the rows pooled in pairs over the whole recording, a layer norm, a linear to the Thinker's 2,048
//! ```
//!
//! The matrices are half on the card (float32 sums), the convolutions float32.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::Dt;

use crate::prof;
use crate::ops::{hp, Lin, Ops, Shards};

pub const RATE: u32 = 16000;
const HOP: usize = 160;
const N_FFT: usize = 400;
const MELS: usize = 128;
/// mel frames a chunk (n_window 100, twice)
pub const CHUNK: usize = 200;
/// the extractor's padded length: a recording is cut at 30 s
pub const MAX_SAMPLES: usize = 30 * RATE as usize;
const D: usize = 1280;
const HEADS: usize = 20;
const FFN: usize = 5120;
const P: &str = "thinker.audio_tower.";

/// Mel frames of a recording of `n` samples (the feature attention mask subsampled by the hop)
pub fn mel_frames(n: usize) -> usize {
    n.div_ceil(HOP)
}

/// Rows a chunk of `m` mel frames leaves after the stride-2 convolution
pub fn after_cnn(m: usize) -> usize {
    (m - 1) / 2 + 1
}

/// The audio tokens of a recording of `l` mel frames: its chunks' rows, pooled in pairs over the whole
pub fn audio_tokens(l: usize) -> usize {
    if l == 0 {
        return 0;
    }
    let rows: usize = (0..l.div_ceil(CHUNK)).map(|c| after_cnn((l - c * CHUNK).min(CHUNK))).sum();
    rows / 2
}

fn hz_to_mel(f: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() / logstep
    } else {
        f / f_sp
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        f_sp * m
    }
}

/// The Slaney mel filters (norm slaney) 0 to 8 kHz: [128, 201]
fn mel_filters() -> Vec<f64> {
    let bins = N_FFT / 2 + 1;
    let fft: Vec<f64> = (0..bins).map(|i| i as f64 * (RATE as f64 / 2.0) / (bins - 1) as f64).collect();
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(RATE as f64 / 2.0));
    let pts: Vec<f64> = (0..MELS + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (MELS + 1) as f64)).collect();
    let mut w = vec![0f64; MELS * bins];
    for i in 0..MELS {
        let (d0, d1) = (pts[i + 1] - pts[i], pts[i + 2] - pts[i + 1]);
        let enorm = 2.0 / (pts[i + 2] - pts[i]);
        for (j, f) in fft.iter().enumerate() {
            let lower = (f - pts[i]) / d0;
            let upper = (pts[i + 2] - f) / d1;
            w[i * bins + j] = lower.min(upper).max(0.0) * enorm;
        }
    }
    w
}

/// The log-mel features of a recording (WhisperFeatureExtractor with `padding="max_length"`: the samples followed by
/// zeros, the STFT centred by reflecting the padded signal's ends): [128, ceil(n / 160)] row-major
pub fn log_mel(x: &[f32]) -> Vec<f32> {
    let n = x.len().min(MAX_SAMPLES);
    let frames = mel_frames(n);
    // the maximum is taken over the padded signal's frames: those that still touch the recording's last samples too
    let all = frames + N_FFT / 2 / HOP + 2;
    let bins = N_FFT / 2 + 1;
    let filters = mel_filters();
    let window: Vec<f64> = (0..N_FFT).map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos()).collect();
    let (cos, sin): (Vec<f64>, Vec<f64>) = (0..N_FFT).map(|i| {
        let a = 2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64;
        (a.cos(), a.sin())
    }).unzip();
    let pad = (N_FFT / 2) as isize;
    // reflected ahead of the start, zeros after the end (the padding to 30 s)
    let sample = |i: isize| -> f64 {
        let mut j = i - pad;
        if j < 0 {
            j = -j;
        }
        if j >= n as isize {
            return 0.0;
        }
        x[j as usize] as f64
    };
    let threads = std::thread::available_parallelism().map_or(4, |c| c.get()).clamp(1, 16);
    let per = all.div_ceil(threads).max(1);
    let parts: Vec<Vec<f32>> = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..all).step_by(per).map(|f0| {
            let (filters, window, cos, sin, sample) = (&filters, &window, &cos, &sin, &sample);
            s.spawn(move || {
                let f1 = (f0 + per).min(all);
                let mut out = vec![0f32; (f1 - f0) * MELS];
                let mut frame = vec![0f64; N_FFT];
                let mut power = vec![0f64; bins];
                for f in f0..f1 {
                    for (i, v) in frame.iter_mut().enumerate() {
                        *v = sample((f * HOP + i) as isize) * window[i];
                    }
                    for (k, p) in power.iter_mut().enumerate() {
                        let (mut re, mut im) = (0f64, 0f64);
                        let mut idx = 0usize;
                        for v in frame.iter() {
                            re += v * cos[idx];
                            im -= v * sin[idx];
                            idx += k;
                            if idx >= N_FFT {
                                idx -= N_FFT;
                            }
                        }
                        *p = re * re + im * im;
                    }
                    for b in 0..MELS {
                        let row = &filters[b * bins..(b + 1) * bins];
                        let e: f64 = row.iter().zip(power.iter()).map(|(w, p)| w * p).sum();
                        out[(f - f0) * MELS + b] = e.max(1e-10).log10() as f32;
                    }
                }
                out
            })
        }).collect();
        jobs.into_iter().map(|j| j.join().expect("a mel thread")).collect()
    });
    let mut rows = Vec::with_capacity(all * MELS);
    for p in parts {
        rows.extend(p);
    }
    let max = rows.iter().copied().fold(f32::MIN, f32::max);
    let mut mel = vec![0f32; MELS * frames];
    for f in 0..frames {
        for b in 0..MELS {
            mel[b * frames + f] = (rows[f * MELS + b].max(max - 8.0) + 4.0) / 4.0;
        }
    }
    mel
}

/// The sinusoids of a position (SinusoidsPositionEmbedding): [sin | cos] of position x exp(-ln(10000) i / (d/2 - 1))
pub fn sinusoids(rows: usize, d: usize) -> Vec<f32> {
    let half = d / 2;
    let inc = (10000f32).ln() / (half - 1) as f32;
    let mut pos = vec![0f32; rows * d];
    for t in 0..rows {
        for i in 0..half {
            let a = t as f32 * (-inc * i as f32).exp();
            pos[t * d + i] = a.sin();
            pos[t * d + half + i] = a.cos();
        }
    }
    pos
}

struct Layer {
    ln1: (DevBuf, DevBuf),
    qkv: Lin,
    out: Lin,
    ln2: (DevBuf, DevBuf),
    fc1: Lin,
    fc2: Lin,
}

pub struct Tower {
    conv1: (DevBuf, DevBuf),
    conv2: (DevBuf, DevBuf),
    pos: DevBuf,
    layers: Vec<Layer>,
    ln_post: (DevBuf, DevBuf),
    proj: Lin,
    pub bytes: u64,
}

impl Tower {
    pub fn load(ops: &Ops, f: &Shards) -> Result<Tower> {
        let gpu = &ops.gpu;
        let t = |n: &str| f.dev_f32(ops, &format!("{P}{n}"));
        let mut bytes = 0u64;
        let n_layer = (0..).take_while(|l| f.has(&format!("{P}layers.{l}.fc1.weight"))).count();
        if n_layer == 0 {
            return Err(Error("the Thinker has no audio tower (thinker.audio_tower.*)".into()));
        }
        let mut layers = Vec::new();
        for l in 0..n_layer {
            let lp = |n: &str| format!("{P}layers.{l}.{n}");
            let (q, k, v) = (lp("self_attn.q_proj.weight"), lp("self_attn.k_proj.weight"), lp("self_attn.v_proj.weight"));
            let mut qkv = f.half_mat(ops, &[(&q, None), (&k, None), (&v, None)], None)?;
            // the key projection has no bias
            let mut b = f.f32(&lp("self_attn.q_proj.bias"))?;
            b.extend(vec![0f32; D]);
            b.extend(f.f32(&lp("self_attn.v_proj.bias"))?);
            qkv.b = Some(DevBuf::from_f32(gpu, &b)?);
            let out = f.half_mat(ops, &[(&lp("self_attn.out_proj.weight"), None)], Some(&[(&lp("self_attn.out_proj.bias"), None)]))?;
            let fc1 = f.half_mat(ops, &[(&lp("fc1.weight"), None)], Some(&[(&lp("fc1.bias"), None)]))?;
            let fc2 = f.half_mat(ops, &[(&lp("fc2.weight"), None)], Some(&[(&lp("fc2.bias"), None)]))?;
            bytes += (qkv.bytes() + out.bytes() + fc1.bytes() + fc2.bytes()) as u64;
            layers.push(Layer {
                ln1: (f.dev_f32(ops, &lp("self_attn_layer_norm.weight"))?, f.dev_f32(ops, &lp("self_attn_layer_norm.bias"))?),
                qkv,
                out,
                ln2: (f.dev_f32(ops, &lp("final_layer_norm.weight"))?, f.dev_f32(ops, &lp("final_layer_norm.bias"))?),
                fc1,
                fc2,
            });
        }
        let proj = f.half_mat(ops, &[(&format!("{P}proj.weight"), None)], Some(&[(&format!("{P}proj.bias"), None)]))?;
        bytes += proj.bytes() as u64;
        let tower = Tower {
            conv1: (t("conv1.weight")?, t("conv1.bias")?),
            conv2: (t("conv2.weight")?, t("conv2.bias")?),
            pos: DevBuf::from_f32(gpu, &sinusoids(CHUNK / 2, D))?,
            layers,
            ln_post: (t("ln_post.weight")?, t("ln_post.bias")?),
            proj,
            bytes,
        };
        gpu.sync()?;
        Ok(tower)
    }

    /// Mel features [128, l] -> the tokens' rows [audio_tokens(l), 2048] float32 on the card
    pub fn encode(&self, ops: &Ops, mel: &[f32], l: usize) -> Result<DevBuf> {
        let (g, nsd) = (&ops.gpu, &ops.nsd);
        let nc = l.div_ceil(CHUNK);
        let lens: Vec<usize> = (0..nc).map(|c| (l - c * CHUNK).min(CHUNK)).collect();
        let rows: usize = lens.iter().map(|m| after_cnn(*m)).sum();
        let x = DevBuf::f32(g, rows * D)?;
        // each chunk: its own convolutions (the extractor pads the last and masks the padding: the same as its true
        // length), then transposed to rows and given the sinusoids
        let mut at = 0;
        for (c, m) in lens.iter().enumerate() {
            let mut chunk = vec![0f32; MELS * m];
            for b in 0..MELS {
                chunk[b * m..(b + 1) * m].copy_from_slice(&mel[b * l + c * CHUNK..b * l + c * CHUNK + m]);
            }
            let xin = DevBuf::from_f32(g, &chunk)?;
            let h1 = DevBuf::f32(g, D * m)?;
            prof::timed(g, "tower conv", 0.0, || ops.conv(xin.fp(), 1, MELS, *m, &self.conv1.0, D, 3, self.conv1.1.fp(), 1, 1, 1, 1, h1.fp()).map(|_| ()))?;
            nsd.gelu(h1.ptr(), Dt::F32, D * m, false)?;
            let t = after_cnn(*m);
            let h2 = DevBuf::f32(g, D * t)?;
            prof::timed(g, "tower conv", 0.0, || ops.conv(h1.fp(), 1, D, *m, &self.conv2.0, D, 3, self.conv2.1.fp(), 2, 1, 1, 1, h2.fp()).map(|_| ()))?;
            nsd.gelu(h2.ptr(), Dt::F32, D * t, false)?;
            let rowsb = DevBuf::f32(g, t * D)?;
            ops.transpose(h2.fp(), D, t, rowsb.fp())?;
            ops.add(rowsb.fp(), self.pos.fp(), t * D)?;
            x.copy_within(at * D * 4, &rowsb, 0, t * D * 4)?;
            at += t;
            g.sync()?;
        }
        let n = rows;
        let hb = DevBuf::new(g, n * D * 2)?;
        let qkv = DevBuf::new(g, n * 3 * D * 2)?;
        let att = DevBuf::new(g, n * D * 2)?;
        let mid = DevBuf::new(g, n * FFN * 2)?;
        let tmp = DevBuf::f32(g, n * D)?;
        let full = lens.iter().take_while(|m| **m == CHUNK).count();
        let half_rows = CHUNK / 2;
        for l in &self.layers {
            nsd.layer_norm(x.ptr(), Dt::F32, n, D, l.ln1.0.ptr(), l.ln1.1.ptr(), 1e-5, hb.ptr(), Dt::F16)?;
            prof::timed(g, "tower linear", 0.0, || nsd.linear(hb.ptr(), Dt::F16, n, D, l.qkv.w.ptr(), 3 * D, l.qkv.bias(), qkv.ptr(), Dt::F16))?;
            // chunks of whole 100 rows in one batch, the tail alone
            let rows_full = full * half_rows;
            if full > 0 {
                prof::timed(g, "tower attn batch", 0.0, || {
                    if ops.attn_short(qkv.ptr(), hp(&qkv, D), hp(&qkv, 2 * D), full, half_rows, HEADS, 64, 3 * D, att.ptr())? {
                        return Ok(());
                    }
                    nsd.attention_batch(qkv.ptr(), hp(&qkv, D), hp(&qkv, 2 * D), Dt::F16, full, half_rows, HEADS, 64, 3 * D, att.ptr(), Dt::F16)
                })?;
            }
            let mut r = rows_full;
            for m in lens.iter().skip(full) {
                let t = after_cnn(*m);
                prof::timed(g, "tower attn tail", 0.0, || {
                    if ops.attn_short(hp(&qkv, r * 3 * D), hp(&qkv, r * 3 * D + D), hp(&qkv, r * 3 * D + 2 * D), 1, t, HEADS, 64, 3 * D, hp(&att, r * D))? {
                        return Ok(());
                    }
                    nsd.attention(hp(&qkv, r * 3 * D), hp(&qkv, r * 3 * D + D), hp(&qkv, r * 3 * D + 2 * D), Dt::F16, t, HEADS, 64, 3 * D, hp(&att, r * D), Dt::F16)
                })?;
                r += t;
            }
            prof::timed(g, "tower linear", 0.0, || nsd.linear(att.ptr(), Dt::F16, n, D, l.out.w.ptr(), D, l.out.bias(), tmp.ptr(), Dt::F32))?;
            ops.add(x.fp(), tmp.fp(), n * D)?;
            nsd.layer_norm(x.ptr(), Dt::F32, n, D, l.ln2.0.ptr(), l.ln2.1.ptr(), 1e-5, hb.ptr(), Dt::F16)?;
            prof::timed(g, "tower linear", 0.0, || nsd.linear(hb.ptr(), Dt::F16, n, D, l.fc1.w.ptr(), FFN, l.fc1.bias(), mid.ptr(), Dt::F16))?;
            nsd.gelu(mid.ptr(), Dt::F16, n * FFN, false)?;
            prof::timed(g, "tower linear", 0.0, || nsd.linear(mid.ptr(), Dt::F16, n, FFN, l.fc2.w.ptr(), D, l.fc2.bias(), tmp.ptr(), Dt::F32))?;
            ops.add(x.fp(), tmp.fp(), n * D)?;
        }
        // pooled in pairs over the whole recording, normalised, projected
        let tokens = n / 2;
        let pooled = DevBuf::f32(g, tokens * D)?;
        ops.pool2(x.fp(), n, D, pooled.fp())?;
        nsd.layer_norm(pooled.ptr(), Dt::F32, tokens, D, self.ln_post.0.ptr(), self.ln_post.1.ptr(), 1e-5, hb.ptr(), Dt::F16)?;
        let out = DevBuf::f32(g, tokens * 2048)?;
        nsd.linear(hb.ptr(), Dt::F16, tokens, D, self.proj.w.ptr(), 2048, self.proj.bias(), out.ptr(), Dt::F32)?;
        g.sync()?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lengths_are_the_references() {
        // 4 s: 400 mel frames, two chunks of 200 -> 100 rows each -> 100 tokens
        assert_eq!(mel_frames(64000), 400);
        assert_eq!(audio_tokens(400), 100);
        // the processor's formula on the whole: ((L - 1) // 2 + 1 - 2) // 2 + 1 for whole chunks
        for l in [200usize, 400, 600, 1000] {
            assert_eq!(audio_tokens(l), (((l - 1) / 2 + 1) - 2) / 2 + 1);
        }
        // a tail chunk: its own stride-2 rows, pooled with the rest
        assert_eq!(audio_tokens(250), (100 + 25) / 2);
        assert_eq!(mel_frames(160), 1);
        assert_eq!(mel_frames(161), 2);
    }

    #[test]
    fn mel_of_silence_is_flat() {
        let m = log_mel(&vec![0.0; 3200]);
        assert_eq!(m.len(), MELS * 20);
        // all frames at the floor: (-10 + 4) / 4 after the max clamp
        assert!(m.iter().all(|v| (*v - m[0]).abs() < 1e-6));
    }

    #[test]
    fn sinusoids_start_at_sin_zero_cos_one() {
        let p = sinusoids(3, 8);
        assert_eq!(&p[..4], &[0.0; 4]);
        assert_eq!(&p[4..8], &[1.0; 4]);
        assert!((p[8] - 1f32.sin()).abs() < 1e-6);
    }
}
