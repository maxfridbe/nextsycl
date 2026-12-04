//! The speaker encoder: CAM++ (3D-Speaker's `CAMPPlus`, the checkpoint `campplus_voxceleb.bin`, 512-d), a recording to the
//! embedding both the backbone's and the flow head's speaker projections read. The front end is Kaldi's fbank as
//! torchaudio's `compliance.kaldi.fbank` makes it (25 / 10 ms frames, Povey window, pre-emphasis 0.97, a 512-point power
//! spectrum, 80 mel banks from 20 Hz, a log floor at float32's epsilon; then the mean over time removed); the network is a
//! 2-D convolutional head (FCM), a TDNN, three dense blocks of context-aware masking layers, and statistics pooling.
//!
//! It runs on the host, float32, a few threads: one clip an utterance (about 0.4 s for 10 s of speech), the network's batch
//! norms folded into the convolutions' scale and shift at load.

use std::collections::HashMap;
use std::path::Path;

use nextsycl_audio::{Error, Result};

use crate::pth::{self, Tensor};

const EPS_BN: f32 = 1e-5;

/// Kaldi's fbank of 16 kHz samples (floats as they are: not scaled to 16 bits), [frames, 80] row-major, the frames' mean removed
pub fn fbank(wav: &[f32]) -> Vec<f32> {
    let (win, shift, nfft, bins) = (400usize, 160usize, 512usize, 80usize);
    if wav.len() < win {
        return Vec::new();
    }
    let frames = 1 + (wav.len() - win) / shift;
    // the Povey window: a Hann window (symmetric) to the 0.85
    let window: Vec<f64> = (0..win).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (win as f64 - 1.0)).cos()).powf(0.85)).collect();
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (low, high) = (mel(20.0), mel(8000.0));
    let delta = (high - low) / (bins as f64 + 1.0);
    let bin_w = 16000.0 / nfft as f64;
    let banks: Vec<Vec<f64>> = (0..bins).map(|b| {
        let (l, c, r) = (low + b as f64 * delta, low + (b as f64 + 1.0) * delta, low + (b as f64 + 2.0) * delta);
        (0..nfft / 2).map(|k| {
            let m = mel(bin_w * k as f64);
            ((m - l) / (c - l)).min((r - m) / (r - c)).max(0.0)
        }).collect()
    }).collect();
    let eps = f32::EPSILON as f64;
    let mut out = vec![0f32; frames * bins];
    let mut buf = vec![0f64; nfft];
    let (mut re, mut im) = (vec![0f64; nfft], vec![0f64; nfft]);
    for f in 0..frames {
        let x = &wav[f * shift..f * shift + win];
        let mean = x.iter().map(|v| *v as f64).sum::<f64>() / win as f64;
        let d: Vec<f64> = x.iter().map(|v| *v as f64 - mean).collect();
        for i in 0..win {
            // pre-emphasis against the previous sample (the first against itself)
            let prev = if i == 0 { d[0] } else { d[i - 1] };
            buf[i] = (d[i] - 0.97 * prev) * window[i];
        }
        buf[win..].fill(0.0);
        re.copy_from_slice(&buf);
        im.fill(0.0);
        fft(&mut re, &mut im);
        let power: Vec<f64> = (0..nfft / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect();
        for (b, bank) in banks.iter().enumerate() {
            let e: f64 = bank.iter().zip(&power).map(|(w, p)| w * p).sum();
            out[f * bins + b] = e.max(eps).ln() as f32;
        }
    }
    for b in 0..bins {
        let m = (0..frames).map(|f| out[f * bins + b] as f64).sum::<f64>() / frames as f64;
        for f in 0..frames {
            out[f * bins + b] -= m as f32;
        }
    }
    out
}

/// An in-place radix-2 FFT (the length a power of two)
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for s in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (s + k, s + k + len / 2);
                let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// A batch norm of inference as a scale and shift per channel
#[derive(Clone)]
struct Bn {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

/// A 1-D convolution: w [co, ci, k]
struct Conv1 {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    co: usize,
    ci: usize,
    k: usize,
}

/// A 2-D convolution (3x3 or 1x1): w [co, ci, kf, kt]
struct Conv2 {
    w: Vec<f32>,
    co: usize,
    ci: usize,
    kf: usize,
    kt: usize,
}

struct ResBlock {
    c1: Conv2,
    b1: Bn,
    c2: Conv2,
    b2: Bn,
    short: Option<(Conv2, Bn)>,
    stride: usize,
}

struct CamLayer {
    bn1: Bn,
    lin1: Conv1,
    bn2: Bn,
    local: Conv1,
    c1: Conv1,
    c2: Conv1,
    dil: usize,
}

struct Block {
    layers: Vec<CamLayer>,
    transit_bn: Bn,
    transit: Conv1,
}

pub struct Campp {
    conv1: Conv2,
    bn1: Bn,
    res: Vec<ResBlock>,
    conv2: Conv2,
    bn2: Bn,
    tdnn: Conv1,
    tdnn_bn: Bn,
    blocks: Vec<Block>,
    out_bn: Bn,
    dense: Conv1,
    dense_bn: Bn,
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16)
}

/// Run `f(co)` for every output channel on the threads: each gets its row of `out` (rows of `len`)
fn par_rows(out: &mut [f32], len: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    let rows = out.len() / len.max(1);
    let per = rows.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * len).enumerate() {
            s.spawn(move || {
                for (r, row) in chunk.chunks_mut(len).enumerate() {
                    f(ci * per + r, row);
                }
            });
        }
    });
}

impl Conv1 {
    /// x [ci, l] to [co, lo]: stride, dilation, padding both sides
    fn apply(&self, x: &[f32], l: usize, stride: usize, dil: usize, pad: usize) -> (Vec<f32>, usize) {
        let lo = (l + 2 * pad - dil * (self.k - 1) - 1) / stride + 1;
        let mut out = vec![0f32; self.co * lo];
        par_rows(&mut out, lo, &|co, row| {
            if let Some(b) = &self.b {
                row.fill(b[co]);
            }
            for ci in 0..self.ci {
                let xr = &x[ci * l..(ci + 1) * l];
                for k in 0..self.k {
                    let w = self.w[(co * self.ci + ci) * self.k + k];
                    if w == 0.0 {
                        continue;
                    }
                    let off = k as isize * dil as isize - pad as isize;
                    for (t, o) in row.iter_mut().enumerate() {
                        let s = (t * stride) as isize + off;
                        if s >= 0 && (s as usize) < l {
                            *o += w * xr[s as usize];
                        }
                    }
                }
            }
        });
        (out, lo)
    }
}

impl Conv2 {
    /// x [ci, f, t] to [co, f / stride (rounded up), t]: padding 1 (3x3) or none (1x1), the stride over the frequency only
    fn apply(&self, x: &[f32], f: usize, t: usize, stride: usize) -> (Vec<f32>, usize) {
        let pad = (self.kf - 1) / 2;
        let fo = (f + 2 * pad - self.kf) / stride + 1;
        let mut out = vec![0f32; self.co * fo * t];
        par_rows(&mut out, t, &|r, row| {
            let (co, fi) = (r / fo, r % fo);
            for ci in 0..self.ci {
                for kf in 0..self.kf {
                    let src = (fi * stride + kf) as isize - pad as isize;
                    if src < 0 || src as usize >= f {
                        continue;
                    }
                    let xr = &x[(ci * f + src as usize) * t..(ci * f + src as usize + 1) * t];
                    for kt in 0..self.kt {
                        let w = self.w[((co * self.ci + ci) * self.kf + kf) * self.kt + kt];
                        let off = kt as isize - pad as isize;
                        for (tt, o) in row.iter_mut().enumerate() {
                            let s = tt as isize + off;
                            if s >= 0 && (s as usize) < t {
                                *o += w * xr[s as usize];
                            }
                        }
                    }
                }
            }
        });
        (out, fo)
    }
}

impl Bn {
    /// x [c, rest]: scale and shift per channel, then ReLU when `relu`
    fn apply(&self, x: &mut [f32], rest: usize, relu: bool) {
        for (c, row) in x.chunks_mut(rest).enumerate() {
            let (s, h) = (self.scale[c], self.shift[c]);
            for v in row {
                *v = *v * s + h;
                if relu && *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
    }
}

type Tensors = HashMap<String, Tensor>;

fn get<'a>(t: &'a Tensors, n: &str) -> Result<&'a Tensor> {
    t.get(n).ok_or_else(|| Error(format!("campplus: no tensor {n}")))
}

fn bn(t: &Tensors, p: &str) -> Result<Bn> {
    let (m, v) = (get(t, &format!("{p}.running_mean"))?, get(t, &format!("{p}.running_var"))?);
    let w = t.get(&format!("{p}.weight"));
    let b = t.get(&format!("{p}.bias"));
    let n = m.data.len();
    let scale: Vec<f32> = (0..n).map(|i| w.map_or(1.0, |w| w.data[i]) / (v.data[i] + EPS_BN).sqrt()).collect();
    let shift: Vec<f32> = (0..n).map(|i| b.map_or(0.0, |b| b.data[i]) - m.data[i] * scale[i]).collect();
    Ok(Bn { scale, shift })
}

fn conv1(t: &Tensors, p: &str, bias: bool) -> Result<Conv1> {
    let w = get(t, &format!("{p}.weight"))?;
    Ok(Conv1 { w: w.data.clone(), b: if bias { Some(get(t, &format!("{p}.bias"))?.data.clone()) } else { None }, co: w.shape[0], ci: w.shape[1], k: w.shape[2] })
}

fn conv2(t: &Tensors, p: &str) -> Result<Conv2> {
    let w = get(t, &format!("{p}.weight"))?;
    Ok(Conv2 { w: w.data.clone(), co: w.shape[0], ci: w.shape[1], kf: w.shape[2], kt: w.shape[3] })
}

impl Campp {
    pub fn load(path: &Path) -> Result<Campp> {
        let t = pth::load(path)?;
        let mut res = Vec::new();
        for (layer, stride) in [("layer1", 2usize), ("layer2", 2)] {
            for i in 0..2 {
                let p = format!("head.{layer}.{i}");
                let st = if i == 0 { stride } else { 1 };
                let short = if t.contains_key(&format!("{p}.shortcut.0.weight")) {
                    Some((conv2(&t, &format!("{p}.shortcut.0"))?, bn(&t, &format!("{p}.shortcut.1"))?))
                } else {
                    None
                };
                res.push(ResBlock { c1: conv2(&t, &format!("{p}.conv1"))?, b1: bn(&t, &format!("{p}.bn1"))?, c2: conv2(&t, &format!("{p}.conv2"))?,
                                    b2: bn(&t, &format!("{p}.bn2"))?, short, stride: st });
            }
        }
        let mut blocks = Vec::new();
        for (bi, (n, dil)) in [(12usize, 1usize), (24, 2), (16, 2)].into_iter().enumerate() {
            let mut layers = Vec::new();
            for l in 1..=n {
                let p = format!("xvector.block{}.tdnnd{l}", bi + 1);
                layers.push(CamLayer {
                    bn1: bn(&t, &format!("{p}.nonlinear1.batchnorm"))?,
                    lin1: conv1(&t, &format!("{p}.linear1"), false)?,
                    bn2: bn(&t, &format!("{p}.nonlinear2.batchnorm"))?,
                    local: conv1(&t, &format!("{p}.cam_layer.linear_local"), false)?,
                    c1: conv1(&t, &format!("{p}.cam_layer.linear1"), true)?,
                    c2: conv1(&t, &format!("{p}.cam_layer.linear2"), true)?,
                    dil,
                });
            }
            blocks.push(Block { layers, transit_bn: bn(&t, &format!("xvector.transit{}.nonlinear.batchnorm", bi + 1))?,
                                transit: conv1(&t, &format!("xvector.transit{}.linear", bi + 1), false)? });
        }
        Ok(Campp {
            conv1: conv2(&t, "head.conv1")?,
            bn1: bn(&t, "head.bn1")?,
            res,
            conv2: conv2(&t, "head.conv2")?,
            bn2: bn(&t, "head.bn2")?,
            tdnn: conv1(&t, "xvector.tdnn.linear", false)?,
            tdnn_bn: bn(&t, "xvector.tdnn.nonlinear.batchnorm")?,
            blocks,
            out_bn: bn(&t, "xvector.out_nonlinear.batchnorm")?,
            dense: conv1(&t, "xvector.dense.linear", false)?,
            dense_bn: bn(&t, "xvector.dense.nonlinear.batchnorm")?,
        })
    }

    /// The embedding [512] of 16 kHz samples
    pub fn embed(&self, wav: &[f32]) -> Result<Vec<f32>> {
        let fb = fbank(wav);
        if fb.is_empty() {
            return Err(Error("the recording is too short for the speaker encoder".into()));
        }
        self.embed_fbank(&fb, fb.len() / 80)
    }

    /// The embedding of fbank features [t, 80]
    pub fn embed_fbank(&self, fb: &[f32], t: usize) -> Result<Vec<f32>> {
        // [80, t]: frequency by time
        let mut x: Vec<f32> = (0..80).flat_map(|f| (0..t).map(move |i| fb[i * 80 + f])).collect();
        // FCM: [1, 80, t]
        let (mut y, mut f) = self.conv1.apply(&x, 80, t, 1);
        self.bn1.apply(&mut y, f * t, true);
        for r in &self.res {
            let (mut a, fa) = r.c1.apply(&y, f, t, r.stride);
            r.b1.apply(&mut a, fa * t, true);
            let (mut b, _) = r.c2.apply(&a, fa, t, 1);
            r.b2.apply(&mut b, fa * t, false);
            match &r.short {
                Some((c, bnn)) => {
                    let (mut s, _) = c.apply(&y, f, t, r.stride);
                    bnn.apply(&mut s, fa * t, false);
                    for (v, s) in b.iter_mut().zip(&s) {
                        *v += s;
                    }
                }
                None => {
                    for (v, s) in b.iter_mut().zip(&y) {
                        *v += s;
                    }
                }
            }
            for v in b.iter_mut() {
                *v = v.max(0.0);
            }
            y = b;
            f = fa;
        }
        let (mut z, fz) = self.conv2.apply(&y, f, t, 2);
        self.bn2.apply(&mut z, fz * t, true);
        // [32 * 10, t]
        x = z;
        let (mut x, mut l) = self.tdnn.apply(&x, t, 2, 1, 2);
        self.tdnn_bn.apply(&mut x, l, true);
        for b in &self.blocks {
            for layer in &b.layers {
                let mut a = x.clone();
                layer.bn1.apply(&mut a, l, true);
                let (mut m, _) = layer.lin1.apply(&a, l, 1, 1, 0);
                layer.bn2.apply(&mut m, l, true);
                let (y, _) = layer.local.apply(&m, l, 1, layer.dil, layer.dil);
                // the context: the mean over time plus each 100-frame segment's mean, through two 1x1 convolutions
                let cb = layer.lin1.co;
                let segs = l.div_ceil(100);
                let mut ctx = vec![0f32; cb * l];
                for c in 0..cb {
                    let row = &m[c * l..(c + 1) * l];
                    let mean = row.iter().sum::<f32>() / l as f32;
                    for s in 0..segs {
                        let (a0, a1) = (s * 100, ((s + 1) * 100).min(l));
                        let sm = row[a0..a1].iter().sum::<f32>() / (a1 - a0) as f32;
                        for v in &mut ctx[c * l + a0..c * l + a1] {
                            *v = mean + sm;
                        }
                    }
                }
                let (mut h, _) = layer.c1.apply(&ctx, l, 1, 1, 0);
                for v in h.iter_mut() {
                    *v = v.max(0.0);
                }
                let (mask, _) = layer.c2.apply(&h, l, 1, 1, 0);
                let out: Vec<f32> = y.iter().zip(&mask).map(|(a, m)| a / (1.0 + (-m).exp())).collect();
                // dense: [x, out] along channels
                x.extend_from_slice(&out);
            }
            b.transit_bn.apply(&mut x, l, true);
            let (y, ly) = b.transit.apply(&x, l, 1, 1, 0);
            x = y;
            l = ly;
        }
        self.out_bn.apply(&mut x, l, true);
        // statistics pooling: mean and unbiased std over time
        let c = x.len() / l;
        let mut stats = vec![0f32; 2 * c];
        for ci in 0..c {
            let row = &x[ci * l..(ci + 1) * l];
            let m = row.iter().sum::<f32>() / l as f32;
            let v = row.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / (l as f32 - 1.0).max(1.0);
            stats[ci] = m;
            stats[c + ci] = v.sqrt();
        }
        let (mut e, _) = self.dense.apply(&stats, 1, 1, 1, 0);
        self.dense_bn.apply(&mut e, 1, false);
        Ok(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fft_matches_a_direct_transform() {
        let x: Vec<f64> = (0..16).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
        let (mut re, mut im) = (x.clone(), vec![0.0; 16]);
        fft(&mut re, &mut im);
        for k in 0..16 {
            let (mut r, mut i) = (0.0, 0.0);
            for (n, v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * n) as f64 / 16.0;
                r += v * a.cos();
                i += v * a.sin();
            }
            assert!((re[k] - r).abs() < 1e-9 && (im[k] - i).abs() < 1e-9, "bin {k}");
        }
    }

    #[test]
    fn fbank_frames_and_zero_mean() {
        let wav: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let fb = fbank(&wav);
        assert_eq!(fb.len(), (1 + (16000 - 400) / 160) * 80);
        for b in 0..80 {
            let m: f32 = (0..fb.len() / 80).map(|f| fb[f * 80 + b]).sum::<f32>() / (fb.len() / 80) as f32;
            assert!(m.abs() < 1e-3, "bin {b} mean {m}");
        }
        assert!(fbank(&wav[..100]).is_empty());
    }

    #[test]
    fn a_conv1_with_stride_and_dilation() {
        let c = Conv1 { w: vec![1.0, 2.0, 3.0], b: Some(vec![0.5]), co: 1, ci: 1, k: 3 };
        // x = 1 2 3 4 5, dilation 2, padding 2: out[t] = 0.5 + x[t-2] + 2 x[t] + 3 x[t+2]
        let (o, lo) = c.apply(&[1.0, 2.0, 3.0, 4.0, 5.0], 5, 1, 2, 2);
        assert_eq!(lo, 5);
        assert_eq!(o, vec![0.5 + 2.0 + 9.0, 0.5 + 4.0 + 12.0, 0.5 + 1.0 + 6.0 + 15.0, 0.5 + 2.0 + 8.0, 0.5 + 3.0 + 10.0]);
    }
}
