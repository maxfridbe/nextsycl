//! CAM++ (3D-Speaker's `CAMPPlus`): an 80-bin fbank (`fbank.rs`) to a speaker embedding (512 numbers in FireRedTTS3's
//! checkpoint, 192 in Ming-3.0-tts'). A 2-D convolutional head (FCM), a TDNN, three dense blocks of context-aware masking
//! layers, and statistics pooling:
//!
//! ```text
//!   head   conv 1 -> 32, two residual stages of two blocks (the first of each strides the frequency axis by 2), a last
//!          strided conv: [80, T] -> [32 x 10, T]
//!   tdnn   conv 320 -> 128, kernel 5, stride 2
//!   block  12 / 24 / 16 dense layers of 32 new channels (dilation 1 / 2 / 2): BN, ReLU, 1x1 conv to 128, (BN) ReLU, then a
//!          context-aware mask: a dilated conv of 3 to 32 channels times the sigmoid of a two-layer net of the sequence's
//!          mean plus each 100-frame segment's mean; between blocks a BN, ReLU and 1x1 conv halving the channels
//!   stats  the mean and the unbiased standard deviation over time, a 1x1 conv to the embedding, a BN
//! ```
//!
//! A [`Campp`] is the network as a plan of plain weights ([`Campp::from_state_dict`] reads the PyTorch checkpoint's
//! names; an engine with another format - Ming's ONNX - fills the structs itself). Convolutions carry an optional bias
//! and an optional batch norm after them (an ONNX export has folded those into the biases), so one plan describes both.
//! It runs on the host (float32, a few threads: the reference path) or, after [`Campp::attach_gpu`], on the card
//! (`kernels/audio/speakerenc`: float32, the norms folded into the weights and biases, a few hundred launches, no host
//! work between them).

use std::collections::HashMap;
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};

use crate::util::{bytes, fold, par_rows, Pack};
use crate::{ffi, Tensor};

/// A batch norm of inference as a scale and shift per channel
#[derive(Clone)]
pub struct Bn {
    pub scale: Vec<f32>,
    pub shift: Vec<f32>,
}

impl Bn {
    /// From the layer's weight, bias, running mean and variance (`None`: 1 and 0)
    pub fn new(weight: Option<&[f32]>, bias: Option<&[f32]>, mean: &[f32], var: &[f32], eps: f32) -> Bn {
        let scale: Vec<f32> = (0..mean.len()).map(|i| weight.map_or(1.0, |w| w[i]) / (var[i] + eps).sqrt()).collect();
        let shift: Vec<f32> = (0..mean.len()).map(|i| bias.map_or(0.0, |b| b[i]) - mean[i] * scale[i]).collect();
        Bn { scale, shift }
    }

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

/// A 1-D convolution, w [co, ci, k], then `post` (a batch norm) when there is one
pub struct Conv1 {
    pub w: Vec<f32>,
    pub b: Option<Vec<f32>>,
    pub co: usize,
    pub ci: usize,
    pub k: usize,
    pub stride: usize,
    pub dil: usize,
    pub pad: usize,
    pub post: Option<Bn>,
}

impl Conv1 {
    /// A stride-1, dilation-1, unpadded convolution (a 1x1: the network's most)
    pub fn new(w: Vec<f32>, b: Option<Vec<f32>>, co: usize, ci: usize, k: usize) -> Conv1 {
        Conv1 { w, b, co, ci, k, stride: 1, dil: 1, pad: 0, post: None }
    }

    /// x [ci, l] to [co, lo]
    fn apply(&self, x: &[f32], l: usize) -> (Vec<f32>, usize) {
        let (stride, dil, pad) = (self.stride, self.dil, self.pad);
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

/// A 2-D convolution (3x3 or 1x1, padding (k - 1) / 2, the stride over the frequency only), w [co, ci, kf, kt], then `post`
pub struct Conv2 {
    pub w: Vec<f32>,
    pub b: Option<Vec<f32>>,
    pub co: usize,
    pub ci: usize,
    pub kf: usize,
    pub kt: usize,
    pub stride: usize,
    pub post: Option<Bn>,
}

impl Conv2 {
    /// x [ci, f, t] to [co, f / stride (rounded up), t]
    fn apply(&self, x: &[f32], f: usize, t: usize) -> (Vec<f32>, usize) {
        let (pad, stride) = ((self.kf - 1) / 2, self.stride);
        let fo = (f + 2 * pad - self.kf) / stride + 1;
        let mut out = vec![0f32; self.co * fo * t];
        par_rows(&mut out, t, &|r, row| {
            let (co, fi) = (r / fo, r % fo);
            if let Some(b) = &self.b {
                row.fill(b[co]);
            }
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

/// A residual block of the head: conv + ReLU, conv, (a shortcut conv, or the input) added, ReLU
pub struct ResBlock {
    pub c1: Conv2,
    pub c2: Conv2,
    pub short: Option<Conv2>,
}

/// A dense layer: BN, ReLU, `lin1` (+ its norm, ReLU), then the mask of `local` by the sigmoid of `c2` (ReLU `c1` (context))
pub struct CamLayer {
    pub bn1: Bn,
    pub lin1: Conv1,
    pub local: Conv1,
    pub c1: Conv1,
    pub c2: Conv1,
}

/// A dense block's layers, then BN, ReLU and the 1x1 `transit`
pub struct Block {
    pub layers: Vec<CamLayer>,
    pub transit_bn: Bn,
    pub transit: Conv1,
}

pub struct Campp {
    pub conv1: Conv2,
    pub res: Vec<ResBlock>,
    pub conv2: Conv2,
    pub tdnn: Conv1,
    pub blocks: Vec<Block>,
    /// the norm before the statistics (None: the ReLU alone)
    pub out_bn: Option<Bn>,
    pub dense: Conv1,
    /// a floor under the pooled standard deviations (0: none). 3D-Speaker's masked pooling (dots.tts calls CAM++ with
    /// lengths) takes sqrt(max(variance, 0.01)): 0.1
    pub std_floor: f32,
    /// the network on the card, when it is there
    gpu: Option<CamppGpu>,
}

type Tensors = HashMap<String, Tensor>;

fn get<'a>(t: &'a Tensors, n: &str) -> Result<&'a Tensor> {
    t.get(n).ok_or_else(|| Error(format!("campplus: no tensor {n}")))
}

fn bn(t: &Tensors, p: &str) -> Result<Bn> {
    let (m, v) = (get(t, &format!("{p}.running_mean"))?, get(t, &format!("{p}.running_var"))?);
    let w = t.get(&format!("{p}.weight")).map(|t| t.data.as_slice());
    let b = t.get(&format!("{p}.bias")).map(|t| t.data.as_slice());
    Ok(Bn::new(w, b, &m.data, &v.data, 1e-5))
}

fn conv1(t: &Tensors, p: &str, bias: bool) -> Result<Conv1> {
    let w = get(t, &format!("{p}.weight"))?;
    Ok(Conv1::new(w.data.clone(), if bias { Some(get(t, &format!("{p}.bias"))?.data.clone()) } else { None }, w.shape[0], w.shape[1], w.shape[2]))
}

fn conv2(t: &Tensors, p: &str, stride: usize, post: Option<Bn>) -> Result<Conv2> {
    let w = get(t, &format!("{p}.weight"))?;
    Ok(Conv2 { w: w.data.clone(), b: None, co: w.shape[0], ci: w.shape[1], kf: w.shape[2], kt: w.shape[3], stride, post })
}

impl Campp {
    /// A plan from a 3D-Speaker PyTorch checkpoint's tensors (`head.*`, `xvector.*`; FireRedTTS3's `campplus_voxceleb.bin`)
    pub fn from_state_dict(t: &Tensors) -> Result<Campp> {
        let mut res = Vec::new();
        for (layer, stride) in [("layer1", 2usize), ("layer2", 2)] {
            for i in 0..2 {
                let p = format!("head.{layer}.{i}");
                let st = if i == 0 { stride } else { 1 };
                let short = if t.contains_key(&format!("{p}.shortcut.0.weight")) {
                    Some(conv2(t, &format!("{p}.shortcut.0"), st, Some(bn(t, &format!("{p}.shortcut.1"))?))?)
                } else {
                    None
                };
                res.push(ResBlock {
                    c1: conv2(t, &format!("{p}.conv1"), st, Some(bn(t, &format!("{p}.bn1"))?))?,
                    c2: conv2(t, &format!("{p}.conv2"), 1, Some(bn(t, &format!("{p}.bn2"))?))?,
                    short,
                });
            }
        }
        let mut blocks = Vec::new();
        for (bi, (n, dil)) in [(12usize, 1usize), (24, 2), (16, 2)].into_iter().enumerate() {
            let mut layers = Vec::new();
            for l in 1..=n {
                let p = format!("xvector.block{}.tdnnd{l}", bi + 1);
                let mut lin1 = conv1(t, &format!("{p}.linear1"), false)?;
                lin1.post = Some(bn(t, &format!("{p}.nonlinear2.batchnorm"))?);
                let mut local = conv1(t, &format!("{p}.cam_layer.linear_local"), false)?;
                (local.dil, local.pad) = (dil, dil);
                layers.push(CamLayer {
                    bn1: bn(t, &format!("{p}.nonlinear1.batchnorm"))?,
                    lin1,
                    local,
                    c1: conv1(t, &format!("{p}.cam_layer.linear1"), true)?,
                    c2: conv1(t, &format!("{p}.cam_layer.linear2"), true)?,
                });
            }
            blocks.push(Block { layers, transit_bn: bn(t, &format!("xvector.transit{}.nonlinear.batchnorm", bi + 1))?,
                                transit: conv1(t, &format!("xvector.transit{}.linear", bi + 1), false)? });
        }
        let mut tdnn = conv1(t, "xvector.tdnn.linear", false)?;
        (tdnn.stride, tdnn.pad, tdnn.post) = (2, 2, Some(bn(t, "xvector.tdnn.nonlinear.batchnorm")?));
        let mut dense = conv1(t, "xvector.dense.linear", false)?;
        dense.post = Some(bn(t, "xvector.dense.nonlinear.batchnorm")?);
        Ok(Campp::new(
            conv2(t, "head.conv1", 1, Some(bn(t, "head.bn1")?))?,
            res,
            conv2(t, "head.conv2", 2, Some(bn(t, "head.bn2")?))?,
            tdnn,
            blocks,
            Some(bn(t, "xvector.out_nonlinear.batchnorm")?),
            dense,
        ))
    }

    /// A plan from its parts (an engine whose weights are not a PyTorch checkpoint fills them itself)
    pub fn new(conv1: Conv2, res: Vec<ResBlock>, conv2: Conv2, tdnn: Conv1, blocks: Vec<Block>, out_bn: Option<Bn>, dense: Conv1) -> Campp {
        Campp { conv1, res, conv2, tdnn, blocks, out_bn, dense, std_floor: 0.0, gpu: None }
    }

    /// Run the network on `gpu` from now on (the audio library's `ns_audio_spk_*` kernels)
    pub fn attach_gpu(&mut self, gpu: &Arc<Gpu>) -> Result<bool> {
        let k = ffi::api()?;
        // SAFETY: arithmetic only.
        if unsafe { (k.supported)(32) } != 1 {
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

    /// The embedding of 16 kHz samples
    pub fn embed(&self, wav: &[f32]) -> Result<Vec<f32>> {
        let fb = crate::fbank(wav);
        if fb.is_empty() {
            return Err(Error("the recording is too short for the speaker encoder".into()));
        }
        self.embed_fbank(&fb, fb.len() / 80)
    }

    /// The embedding of fbank features [t, 80]
    pub fn embed_fbank(&self, fb: &[f32], t: usize) -> Result<Vec<f32>> {
        if t < 4 || fb.len() != t * 80 {
            return Err(Error(format!("{} values are not {t} frames of 80 (at least 4)", fb.len())));
        }
        match &self.gpu {
            Some(g) => g.embed(fb, t, self.std_floor),
            None => self.embed_fbank_host(fb, t),
        }
    }

    /// The embedding of fbank features [t, 80], on the host
    pub fn embed_fbank_host(&self, fb: &[f32], t: usize) -> Result<Vec<f32>> {
        // [80, t]: frequency by time
        let x: Vec<f32> = (0..80).flat_map(|f| (0..t).map(move |i| fb[i * 80 + f])).collect();
        let c2 = |c: &Conv2, x: &[f32], f: usize, relu: bool| {
            let (mut y, fo) = c.apply(x, f, t);
            if let Some(b) = &c.post {
                b.apply(&mut y, fo * t, relu);
            } else if relu {
                y.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            (y, fo)
        };
        let c1 = |c: &Conv1, x: &[f32], l: usize, relu: bool| {
            let (mut y, lo) = c.apply(x, l);
            if let Some(b) = &c.post {
                b.apply(&mut y, lo, relu);
            } else if relu {
                y.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            (y, lo)
        };
        // FCM: [1, 80, t]
        let (mut y, mut f) = c2(&self.conv1, &x, 80, true);
        for r in &self.res {
            let (a, fa) = c2(&r.c1, &y, f, true);
            let (mut b, _) = c2(&r.c2, &a, fa, false);
            match &r.short {
                Some(c) => {
                    let (s, _) = c2(c, &y, f, false);
                    b.iter_mut().zip(&s).for_each(|(v, s)| *v += s);
                }
                None => b.iter_mut().zip(&y).for_each(|(v, s)| *v += s),
            }
            b.iter_mut().for_each(|v| *v = v.max(0.0));
            y = b;
            f = fa;
        }
        let (z, _) = c2(&self.conv2, &y, f, true);
        // [32 * 10, t]
        let (mut x, mut l) = c1(&self.tdnn, &z, t, true);
        for b in &self.blocks {
            for layer in &b.layers {
                let mut a = x.clone();
                layer.bn1.apply(&mut a, l, true);
                let (m, _) = c1(&layer.lin1, &a, l, true);
                let (y, _) = layer.local.apply(&m, l);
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
                let (h, _) = c1(&layer.c1, &ctx, l, true);
                let (mask, _) = layer.c2.apply(&h, l);
                let out: Vec<f32> = y.iter().zip(&mask).map(|(a, m)| a / (1.0 + (-m).exp())).collect();
                // dense: [x, out] along channels
                x.extend_from_slice(&out);
            }
            b.transit_bn.apply(&mut x, l, true);
            let (y, ly) = b.transit.apply(&x, l);
            x = y;
            l = ly;
        }
        match &self.out_bn {
            Some(b) => b.apply(&mut x, l, true),
            None => x.iter_mut().for_each(|v| *v = v.max(0.0)),
        }
        // statistics pooling: mean and unbiased std over time
        let c = x.len() / l;
        let mut stats = vec![0f32; 2 * c];
        for ci in 0..c {
            let row = &x[ci * l..(ci + 1) * l];
            let m = row.iter().sum::<f32>() / l as f32;
            let v = row.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / (l as f32 - 1.0).max(1.0);
            stats[ci] = m;
            stats[c + ci] = v.sqrt().max(self.std_floor);
        }
        let (e, _) = c1(&self.dense, &stats, 1, false);
        Ok(e)
    }
}

// ---- the network on the card

/// A 2-D convolution on the card: offsets (floats) into the packed weights; w [ci][kf][kt][co] with the batch norm's scale
/// folded in, bias its shift (and the convolution's)
struct C2 {
    w: usize,
    bias: Option<usize>,
    ci: usize,
    co: usize,
    kf: usize,
    kt: usize,
    stride: usize,
}

/// A 1-D one: w [ci][k][co]; `pre`: a norm and ReLU read with the input ([scale ci; shift ci])
struct C1 {
    w: usize,
    bias: Option<usize>,
    pre: Option<usize>,
    ci: usize,
    co: usize,
    k: usize,
    stride: usize,
    dil: usize,
    pad: usize,
}

struct LayerG {
    lin1: C1,
    local: C1,
    c1: C1,
    c2: C1,
}

struct ResG {
    c1: C2,
    c2: C2,
    short: Option<C2>,
}

impl Pack {
    /// A norm read ahead of a convolution: [scale; shift]
    fn pre(&mut self, b: &Bn) -> usize {
        let v: Vec<f32> = b.scale.iter().chain(&b.shift).copied().collect();
        self.push(&v)
    }

    fn conv1(&mut self, c: &Conv1, pre: Option<&Bn>) -> C1 {
        let (w, bias) = fold(&c.w, c.b.as_deref(), c.co, c.ci, c.k, c.post.as_ref().map(|b| (b.scale.as_slice(), b.shift.as_slice())));
        C1 { w: self.push(&w), bias: bias.map(|b| self.push(&b)), pre: pre.map(|b| self.pre(b)), ci: c.ci, co: c.co, k: c.k, stride: c.stride, dil: c.dil, pad: c.pad }
    }

    fn conv2(&mut self, c: &Conv2) -> C2 {
        let (w, bias) = fold(&c.w, c.b.as_deref(), c.co, c.ci, c.kf * c.kt, c.post.as_ref().map(|b| (b.scale.as_slice(), b.shift.as_slice())));
        C2 { w: self.push(&w), bias: bias.map(|b| self.push(&b)), ci: c.ci, co: c.co, kf: c.kf, kt: c.kt, stride: c.stride }
    }
}

/// CAM++ on the card: the whole network from the fbank to the embedding, a few hundred launches, no host work between them
struct CamppGpu {
    gpu: Arc<Gpu>,
    k: &'static ffi::Api,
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
    fn new(h: &Campp, gpu: &Arc<Gpu>, k: &'static ffi::Api) -> Result<CamppGpu> {
        let mut p = Pack::default();
        let conv1 = p.conv2(&h.conv1);
        let res = h.res.iter().map(|r| ResG { c1: p.conv2(&r.c1), c2: p.conv2(&r.c2), short: r.short.as_ref().map(|c| p.conv2(c)) }).collect();
        let conv2 = p.conv2(&h.conv2);
        let tdnn = p.conv1(&h.tdnn, None);
        let blocks = h.blocks.iter().map(|b| {
            let layers = b.layers.iter().map(|l| LayerG {
                lin1: p.conv1(&l.lin1, Some(&l.bn1)),
                local: p.conv1(&l.local, None),
                c1: p.conv1(&l.c1, None),
                c2: p.conv1(&l.c2, None),
            }).collect();
            (layers, p.conv1(&b.transit, Some(&b.transit_bn)))
        }).collect();
        let ch = h.dense.ci / 2;
        let out_pre = match &h.out_bn {
            Some(b) => p.pre(b),
            None => p.pre(&Bn { scale: vec![1.0; ch], shift: vec![0.0; ch] }),
        };
        let dense = p.conv1(&h.dense, None);
        let bytes = bytes(&p.data);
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
    fn conv2d(&self, x: &DevBuf, f: usize, t: usize, c: &C2, res: Option<&DevBuf>, relu: bool) -> Result<(DevBuf, usize)> {
        let pad = (c.kf - 1) / 2;
        let fo = (f + 2 * pad - c.kf) / c.stride + 1;
        let out = self.buf(c.co * fo * t)?;
        let np = std::ptr::null();
        // SAFETY: x [ci, f, t], the packed weights, res and out [co, fo, t]: the sizes the plan was made with.
        ffi::check(unsafe { (self.k.conv2d)(self.gpu.raw(), x.fp(), c.ci as i64, f as i64, t as i64, self.wp(c.w), c.co as i64, c.kf as i64,
                          c.kt as i64, c.stride as i64, c.bias.map_or(np, |o| self.wp(o)), res.map_or(np, |r| r.fp() as *const f32), relu as i32, out.fp()) },
                   "campp conv2d")?;
        Ok((out, fo))
    }

    /// x (floats at `x`, [ci, l]) through `c`, written at `out` ([co, lo]); lo
    #[allow(clippy::too_many_arguments)]
    fn conv1d(&self, x: *const f32, l: usize, c: &C1, gate: Option<*const f32>, relu: bool, out: *mut f32) -> Result<usize> {
        let np = std::ptr::null();
        // SAFETY: x [ci, l] and out [co, lo] of the buffers the caller sized from the plan.
        ffi::check(unsafe { (self.k.conv1d)(self.gpu.raw(), x, c.ci as i64, l as i64, self.wp(c.w), c.co as i64, c.k as i64, c.stride as i64, c.dil as i64,
                          c.pad as i64, c.pre.map_or(np, |o| self.wp(o)), c.bias.map_or(np, |o| self.wp(o)), gate.unwrap_or(np), relu as i32, 0, out) },
                   "campp conv1d")?;
        Ok((l + 2 * c.pad - c.dil * (c.k - 1) - 1) / c.stride + 1)
    }

    fn embed(&self, fb: &[f32], t: usize, std_floor: f32) -> Result<Vec<f32>> {
        // [80, t]: frequency by time
        let x: Vec<f32> = (0..80).flat_map(|f| (0..t).map(move |i| fb[i * 80 + f])).collect();
        let xin = self.buf(80 * t)?;
        xin.write(0, &bytes(&x))?;
        // FCM
        let (mut y, mut f) = self.conv2d(&xin, 80, t, &self.conv1, None, true)?;
        for r in &self.res {
            let (a, fa) = self.conv2d(&y, f, t, &r.c1, None, true)?;
            let short = match &r.short {
                Some(c) => Some(self.conv2d(&y, f, t, c, None, false)?.0),
                None => None,
            };
            let (b, _) = self.conv2d(&a, fa, t, &r.c2, Some(short.as_ref().unwrap_or(&y)), true)?;
            y = b;
            f = fa;
        }
        let (z, _) = self.conv2d(&y, f, t, &self.conv2, None, true)?;
        // TDNN, then the dense blocks: a block's layers append their 32 channels to the buffer holding the block's input
        let l = (t + 2 * self.tdnn.pad - self.tdnn.dil * (self.tdnn.k - 1) - 1) / self.tdnn.stride + 1;
        let widest = 1024;
        let (mut cur, mut other) = (self.buf(widest * l)?, self.buf(widest * l)?);
        self.conv1d(z.fp(), t, &self.tdnn, None, true, cur.fp())?;
        let (m, yl, ctx, h) = (self.buf(128 * l)?, self.buf(32 * l)?, self.buf(128 * l)?, self.buf(64 * l)?);
        let mut ch = self.tdnn.co;
        for (layers, transit) in &self.blocks {
            for ly in layers {
                self.conv1d(cur.fp(), l, &ly.lin1, None, true, m.fp())?;
                self.conv1d(m.fp(), l, &ly.local, None, false, yl.fp())?;
                // SAFETY: m [128, l], ctx [128, l].
                ffi::check(unsafe { (self.k.ctx)(self.gpu.raw(), m.fp(), ly.lin1.co as i64, l as i64, 100, ctx.fp()) }, "campp context")?;
                self.conv1d(ctx.fp(), l, &ly.c1, None, true, h.fp())?;
                self.conv1d(h.fp(), l, &ly.c2, Some(yl.fp()), false, cur.fp().wrapping_add(ch * l))?;
                ch += ly.c2.co;
            }
            self.conv1d(cur.fp(), l, transit, None, false, other.fp())?;
            ch = transit.co;
            std::mem::swap(&mut cur, &mut other);
        }
        // statistics pooling, then the dense layer
        let stats = self.buf(2 * ch)?;
        // SAFETY: cur [ch, l], stats 2 x ch.
        ffi::check(unsafe { (self.k.stats)(self.gpu.raw(), cur.fp(), ch as i64, l as i64, self.wp(self.out_pre), stats.fp()) }, "campp statistics")?;
        if std_floor > 0.0 {
            // the floor on the host (2 x ch floats): the shared statistics kernel has none
            let mut v = stats.to_f32()?;
            v[ch..].iter_mut().for_each(|s| *s = s.max(std_floor));
            stats.write(0, &crate::util::bytes(&v))?;
        }
        let e = self.buf(self.dense.co)?;
        self.conv1d(stats.fp(), 1, &self.dense, None, false, e.fp())?;
        e.to_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conv1_with_stride_and_dilation() {
        let mut c = Conv1::new(vec![1.0, 2.0, 3.0], Some(vec![0.5]), 1, 1, 3);
        (c.dil, c.pad) = (2, 2);
        // x = 1 2 3 4 5, dilation 2, padding 2: out[t] = 0.5 + x[t-2] + 2 x[t] + 3 x[t+2]
        let (o, lo) = c.apply(&[1.0, 2.0, 3.0, 4.0, 5.0], 5);
        assert_eq!(lo, 5);
        assert_eq!(o, vec![0.5 + 2.0 + 9.0, 0.5 + 4.0 + 12.0, 0.5 + 1.0 + 6.0 + 15.0, 0.5 + 2.0 + 8.0, 0.5 + 3.0 + 10.0]);
        // a difference kernel, padding 1, then stride 2 with a bias
        let d = Conv1 { pad: 1, dil: 1, ..Conv1::new(vec![1.0, 0.0, -1.0], None, 1, 1, 3) };
        assert_eq!(d.apply(&[1.0, 2.0, 3.0, 4.0, 5.0], 5).0, vec![-2.0, -2.0, -2.0, -2.0, 4.0]);
        let s = Conv1 { stride: 2, pad: 1, ..Conv1::new(vec![1.0, 1.0, 1.0], Some(vec![10.0]), 1, 1, 3) };
        let (o, lo) = s.apply(&[1.0, 2.0, 3.0, 4.0, 5.0], 5);
        assert_eq!((lo, o), (3, vec![13.0, 19.0, 19.0]));
    }

    #[test]
    fn a_conv2_strides_the_frequency_rows() {
        // 1 channel 4 x 3, a 3 x 3 box filter, padding 1, row stride 2
        let x: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let c = Conv2 { w: vec![1.0; 9], b: None, co: 1, ci: 1, kf: 3, kt: 3, stride: 2, post: None };
        let (y, fo) = c.apply(&x, 4, 3);
        assert_eq!(fo, 2);
        // centre of the first output row: rows 0..=1 (the pad row above is zero), columns 0..=2
        assert_eq!(y[1], (0..=5).sum::<i32>() as f32);
    }

    #[test]
    fn a_norm_after_a_convolution_is_a_scale_and_shift() {
        let bnn = Bn::new(Some(&[2.0]), Some(&[1.0]), &[0.5], &[3.0], 1.0);
        assert!((bnn.scale[0] - 1.0).abs() < 1e-6 && (bnn.shift[0] - 0.5).abs() < 1e-6);
        let mut x = vec![-2.0, 1.0];
        bnn.apply(&mut x, 2, true);
        assert_eq!(x, vec![0.0, 1.5]);
    }
}
