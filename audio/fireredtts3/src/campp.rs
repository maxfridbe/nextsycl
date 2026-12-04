//! The speaker encoder: CAM++ (3D-Speaker's `CAMPPlus`, the checkpoint `campplus_voxceleb.bin`, 512-d), a recording to the
//! embedding both the backbone's and the flow head's speaker projections read. The front end is Kaldi's fbank as
//! torchaudio's `compliance.kaldi.fbank` makes it (25 / 10 ms frames, Povey window, pre-emphasis 0.97, a 512-point power
//! spectrum, 80 mel banks from 20 Hz, a log floor at float32's epsilon; then the mean over time removed); the network is a
//! 2-D convolutional head (FCM), a TDNN, three dense blocks of context-aware masking layers, and statistics pooling.
//!
//! The network runs on the card (the silo's `ns_frs_cp_*` kernels, float32, the batch norms folded into the convolutions'
//! weights and biases at load) unless `NS_FRT_CAMPP=host` or there is no silo; then it runs on the host, float32, a few
//! threads (about 0.17 s for 8.5 s of speech): the reference path. The fbank is always on the host (float64, a few ms).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};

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
    // the frames are independent: each thread's rows
    par_rows(&mut out, bins, &|f, row| {
        let mut buf = vec![0f64; nfft];
        let (mut re, mut im) = (vec![0f64; nfft], vec![0f64; nfft]);
        let x = &wav[f * shift..f * shift + win];
        let mean = x.iter().map(|v| *v as f64).sum::<f64>() / win as f64;
        let d: Vec<f64> = x.iter().map(|v| *v as f64 - mean).collect();
        for i in 0..win {
            // pre-emphasis against the previous sample (the first against itself)
            let prev = if i == 0 { d[0] } else { d[i - 1] };
            buf[i] = (d[i] - 0.97 * prev) * window[i];
        }
        re.copy_from_slice(&buf);
        fft(&mut re, &mut im);
        let power: Vec<f64> = (0..nfft / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect();
        for (b, bank) in banks.iter().enumerate() {
            let e: f64 = bank.iter().zip(&power).map(|(w, p)| w * p).sum();
            row[b] = e.max(eps).ln() as f32;
        }
    });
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
    /// the network on the card, when it is there
    gpu: Option<CamppGpu>,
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
            gpu: None,
        })
    }

    /// Run the network on `gpu` from now on (the silo's kernels): false when there is no silo (the host path stays)
    pub fn attach_gpu(&mut self, gpu: &Arc<Gpu>) -> Result<bool> {
        let Some(k) = crate::ffi::silo()? else { return Ok(false) };
        // SAFETY: arithmetic only.
        if unsafe { (k.cp_supported)(32) } != 1 {
            return Ok(false);
        }
        self.gpu = Some(CamppGpu::new(self, gpu, k)?);
        Ok(true)
    }

    /// Bytes of weights on the card (0 on the host)
    pub fn card_bytes(&self) -> usize {
        self.gpu.as_ref().map_or(0, |g| g.w.len)
    }

    /// Whether the network runs on the card
    pub fn on_gpu(&self) -> bool {
        self.gpu.is_some()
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
        match &self.gpu {
            Some(g) => g.embed(fb, t),
            None => self.embed_fbank_host(fb, t),
        }
    }

    /// The embedding of fbank features [t, 80], on the host
    pub fn embed_fbank_host(&self, fb: &[f32], t: usize) -> Result<Vec<f32>> {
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

// ---- the network on the card

/// A 2-D convolution on the card: offsets (floats) into the packed weights; w [ci][kf][kt][co] with the batch norm's scale
/// folded in, bias its shift
struct C2 {
    w: usize,
    bias: usize,
    ci: usize,
    co: usize,
    kf: usize,
    kt: usize,
}

/// A 1-D one: w [ci][k][co]; `pre`: a norm and ReLU read with the input ([scale ci; shift ci])
struct C1 {
    w: usize,
    bias: Option<usize>,
    pre: Option<usize>,
    ci: usize,
    co: usize,
    k: usize,
}

struct LayerG {
    lin1: C1,
    local: C1,
    c1: C1,
    c2: C1,
    dil: usize,
}

struct ResG {
    c1: C2,
    c2: C2,
    short: Option<C2>,
    stride: usize,
}

/// The packed weights' host side: every array 16-byte aligned so the kernels' vector reads are
#[derive(Default)]
struct Pack {
    data: Vec<f32>,
}

impl Pack {
    fn push(&mut self, v: &[f32]) -> usize {
        while !self.data.len().is_multiple_of(4) {
            self.data.push(0.0);
        }
        let at = self.data.len();
        self.data.extend_from_slice(v);
        at
    }

    /// A norm read ahead of a convolution: [scale; shift]
    fn pre(&mut self, b: &Bn) -> usize {
        let v: Vec<f32> = b.scale.iter().chain(&b.shift).copied().collect();
        self.push(&v)
    }

    /// `c` [co, ci, k] as [ci][k][co] (scaled per output channel by `post`'s scale, its shift added to the bias)
    fn conv1(&mut self, c: &Conv1, post: Option<&Bn>, pre: Option<&Bn>) -> C1 {
        let (w, bias) = fold(&c.w, c.b.as_deref(), c.co, c.ci, c.k, post);
        C1 { w: self.push(&w), bias: bias.map(|b| self.push(&b)), pre: pre.map(|b| self.pre(b)), ci: c.ci, co: c.co, k: c.k }
    }

    fn conv2(&mut self, c: &Conv2, post: &Bn) -> C2 {
        let (w, bias) = fold(&c.w, None, c.co, c.ci, c.kf * c.kt, Some(post));
        C2 { w: self.push(&w), bias: self.push(&bias.expect("a norm's shift")), ci: c.ci, co: c.co, kf: c.kf, kt: c.kt }
    }
}

/// w [co, ci, taps] as [ci][taps][co] x the norm's scale; the bias (the convolution's, scaled, plus the norm's shift)
fn fold(w: &[f32], bias: Option<&[f32]>, co: usize, ci: usize, taps: usize, post: Option<&Bn>) -> (Vec<f32>, Option<Vec<f32>>) {
    let mut out = vec![0f32; w.len()];
    for o in 0..co {
        let s = post.map_or(1.0, |b| b.scale[o]);
        for c in 0..ci {
            for t in 0..taps {
                out[(c * taps + t) * co + o] = w[(o * ci + c) * taps + t] * s;
            }
        }
    }
    let b = match (bias, post) {
        (None, None) => None,
        (b, p) => Some((0..co).map(|o| b.map_or(0.0, |b| b[o]) * p.map_or(1.0, |p| p.scale[o]) + p.map_or(0.0, |p| p.shift[o])).collect()),
    };
    (out, b)
}

/// CAM++ on the card: the whole network from the fbank to the embedding, a few hundred launches, no host work between
struct CamppGpu {
    gpu: Arc<Gpu>,
    k: &'static crate::ffi::Silo,
    w: DevBuf,
    conv1: C2,
    res: Vec<ResG>,
    conv2: C2,
    tdnn: C1,
    blocks: Vec<(Vec<LayerG>, C1)>,
    out_pre: usize,
    dense: C1,
}

impl CamppGpu {
    fn new(h: &Campp, gpu: &Arc<Gpu>, k: &'static crate::ffi::Silo) -> Result<CamppGpu> {
        let mut p = Pack::default();
        let conv1 = p.conv2(&h.conv1, &h.bn1);
        let res = h.res.iter().map(|r| ResG {
            c1: p.conv2(&r.c1, &r.b1),
            c2: p.conv2(&r.c2, &r.b2),
            short: r.short.as_ref().map(|(c, b)| p.conv2(c, b)),
            stride: r.stride,
        }).collect();
        let conv2 = p.conv2(&h.conv2, &h.bn2);
        let tdnn = p.conv1(&h.tdnn, Some(&h.tdnn_bn), None);
        let blocks = h.blocks.iter().map(|b| {
            let layers = b.layers.iter().map(|l| LayerG {
                lin1: p.conv1(&l.lin1, Some(&l.bn2), Some(&l.bn1)),
                local: p.conv1(&l.local, None, None),
                c1: p.conv1(&l.c1, None, None),
                c2: p.conv1(&l.c2, None, None),
                dil: l.dil,
            }).collect();
            (layers, p.conv1(&b.transit, None, Some(&b.transit_bn)))
        }).collect();
        let out_pre = p.pre(&h.out_bn);
        let dense = p.conv1(&h.dense, Some(&h.dense_bn), None);
        let bytes = crate::talker_bytes(&p.data);
        let w = DevBuf::new(gpu, bytes.len())?;
        w.write(0, &bytes)?;
        Ok(CamppGpu { gpu: gpu.clone(), k, w, conv1, res, conv2, tdnn, blocks, out_pre, dense })
    }

    fn wp(&self, at: usize) -> *const f32 {
        self.w.fp().wrapping_add(at) as *const f32
    }

    fn buf(&self, floats: usize) -> Result<DevBuf> {
        DevBuf::new(&self.gpu, floats * 4)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv2d(&self, x: &DevBuf, f: usize, t: usize, c: &C2, stride: usize, res: Option<&DevBuf>, relu: bool) -> Result<(DevBuf, usize)> {
        let pad = (c.kf - 1) / 2;
        let fo = (f + 2 * pad - c.kf) / stride + 1;
        let out = self.buf(c.co * fo * t)?;
        // SAFETY: x [ci, f, t], the packed weights, res and out [co, fo, t]: the sizes the plan was made with.
        crate::ffi::check(unsafe { (self.k.cp_conv2d)(self.gpu.raw(), x.fp(), c.ci as i64, f as i64, t as i64, self.wp(c.w), c.co as i64, c.kf as i64,
                          c.kt as i64, stride as i64, self.wp(c.bias), res.map_or(std::ptr::null(), |r| r.fp() as *const f32), relu as i32, out.fp()) },
                          "campp conv2d")?;
        Ok((out, fo))
    }

    /// x (floats at `x`, [ci, l]) through `c`, written at `out` ([co, lo]); lo
    #[allow(clippy::too_many_arguments)]
    fn conv1d(&self, x: *const f32, l: usize, c: &C1, stride: usize, dil: usize, pad: usize, gate: Option<*const f32>, relu: bool, out: *mut f32) -> Result<usize> {
        let np = std::ptr::null();
        // SAFETY: x [ci, l] and out [co, lo] of the buffers the caller sized from the plan.
        crate::ffi::check(unsafe { (self.k.cp_conv1d)(self.gpu.raw(), x, c.ci as i64, l as i64, self.wp(c.w), c.co as i64, c.k as i64, stride as i64, dil as i64,
                          pad as i64, c.pre.map_or(np, |o| self.wp(o)), c.bias.map_or(np, |o| self.wp(o)), gate.unwrap_or(np), relu as i32, out) },
                          "campp conv1d")?;
        Ok((l + 2 * pad - dil * (c.k - 1) - 1) / stride + 1)
    }

    fn embed(&self, fb: &[f32], t: usize) -> Result<Vec<f32>> {
        // [80, t]: frequency by time
        let x: Vec<f32> = (0..80).flat_map(|f| (0..t).map(move |i| fb[i * 80 + f])).collect();
        let xin = self.buf(80 * t)?;
        xin.write(0, &crate::talker_bytes(&x))?;
        // FCM
        let (mut y, mut f) = self.conv2d(&xin, 80, t, &self.conv1, 1, None, true)?;
        for r in &self.res {
            let (a, fa) = self.conv2d(&y, f, t, &r.c1, r.stride, None, true)?;
            let short = match &r.short {
                Some(c) => Some(self.conv2d(&y, f, t, c, r.stride, None, false)?.0),
                None => None,
            };
            let (b, _) = self.conv2d(&a, fa, t, &r.c2, 1, Some(short.as_ref().unwrap_or(&y)), true)?;
            y = b;
            f = fa;
        }
        let (z, _) = self.conv2d(&y, f, t, &self.conv2, 2, None, true)?;
        // TDNN, then the dense blocks: a block's layers append their 32 channels to the buffer holding the block's input
        let l = (t - 1) / 2 + 1;
        let (mut cur, mut other) = (self.buf(1024 * l)?, self.buf(1024 * l)?);
        self.conv1d(z.fp(), t, &self.tdnn, 2, 1, 2, None, true, cur.fp())?;
        let (m, yl, ctx, h) = (self.buf(128 * l)?, self.buf(32 * l)?, self.buf(128 * l)?, self.buf(64 * l)?);
        let mut ch = self.tdnn.co;
        for (layers, transit) in &self.blocks {
            for ly in layers {
                self.conv1d(cur.fp(), l, &ly.lin1, 1, 1, 0, None, true, m.fp())?;
                self.conv1d(m.fp(), l, &ly.local, 1, ly.dil, ly.dil, None, false, yl.fp())?;
                // SAFETY: m [128, l], ctx [128, l].
                crate::ffi::check(unsafe { (self.k.cp_ctx)(self.gpu.raw(), m.fp(), ly.lin1.co as i64, l as i64, 100, ctx.fp()) }, "campp context")?;
                self.conv1d(ctx.fp(), l, &ly.c1, 1, 1, 0, None, true, h.fp())?;
                self.conv1d(h.fp(), l, &ly.c2, 1, 1, 0, Some(yl.fp()), false, cur.fp().wrapping_add(ch * l))?;
                ch += ly.c2.co;
            }
            self.conv1d(cur.fp(), l, transit, 1, 1, 0, None, false, other.fp())?;
            ch = transit.co;
            std::mem::swap(&mut cur, &mut other);
        }
        // statistics pooling, then the dense layer
        let stats = self.buf(2 * ch)?;
        // SAFETY: cur [ch, l], stats 2 x ch.
        crate::ffi::check(unsafe { (self.k.cp_stats)(self.gpu.raw(), cur.fp(), ch as i64, l as i64, self.wp(self.out_pre), stats.fp()) }, "campp statistics")?;
        let e = self.buf(self.dense.co)?;
        self.conv1d(stats.fp(), 1, &self.dense, 1, 1, 0, None, false, e.fp())?;
        e.to_f32()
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
    fn folding_a_norm_into_a_convolution_keeps_its_layout_and_result() {
        // w [co 2, ci 2, taps 3]
        let w: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        let bn = Bn { scale: vec![2.0, -1.0], shift: vec![0.25, 0.5] };
        let (f, b) = fold(&w, Some(&[1.0, 2.0]), 2, 2, 3, Some(&bn));
        let x: Vec<f32> = (0..6).map(|i| (i as f32 * 0.7).sin()).collect(); // [ci 2, taps 3]
        for o in 0..2 {
            let direct: f32 = (0..6).map(|j| w[o * 6 + j] * x[j]).sum::<f32>() + [1.0, 2.0][o];
            let want = direct * bn.scale[o] + bn.shift[o];
            let got: f32 = (0..6).map(|j| f[j * 2 + o] * x[j]).sum::<f32>() + b.as_ref().expect("a bias")[o];
            assert!((want - got).abs() < 1e-5, "channel {o}: {want} vs {got}");
        }
        assert!(fold(&w, None, 2, 2, 3, None).1.is_none());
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
