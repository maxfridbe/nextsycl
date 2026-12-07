//! The pitch network: RMVPE (lj1995/VoiceConversionWebUI's rmvpe.pt, E2E(4, 1, (2, 2)): a deep residual U-Net over the 128-band log mel
//! of 16 kHz speech, a 3-channel convolution, a bidirectional GRU and a 360-way sigmoid salience over 20-cent pitch bins) and its
//! decoding to Hz (a local average of the salience around the peak; 0 where the peak is under the threshold).
//!
//! The U-Net's convolutions are the shared kernels' oneDNN 3 x 3 convolutions on channels-last planes [time, band, channel] in float32
//! (batch norms folded into the weights at load); the pooling, the transposed convolution and the row concatenation are this engine's.
//! The GRU's input products run on the card, its recurrence (a step needs the last one) on the host.

use std::path::Path;

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{Dt, Nsd};
use nextsycl_gguf::pth::Pth;

use crate::ops::{Lin, Ops};

const BN_EPS: f32 = 1e-5;
const MEL: usize = 128;
const LEVELS: usize = 5;
const BLOCKS: usize = 4;
const INTER: usize = 4;
const HID: usize = 256;
const CLASSES: usize = 360;

struct Conv {
    w: DevBuf,
    b: DevBuf,
    ci: usize,
    co: usize,
    k: usize,
}

/// ConvBlockRes: two 3 x 3 convolutions (batch norm, ReLU) and a shortcut (identity, or a 1 x 1 convolution when the channels change)
struct Block {
    c1: Conv,
    c2: Conv,
    short: Option<Conv>,
}

struct Up {
    w: DevBuf,
    b: DevBuf,
    ci: usize,
    co: usize,
    blocks: Vec<Block>,
}

pub struct Rmvpe {
    bn: (f32, f32),
    enc: Vec<Vec<Block>>,
    inter: Vec<Vec<Block>>,
    dec: Vec<Up>,
    cnn: Conv,
    gru_in: Lin,
    gru_hh: [Vec<f32>; 2],
    gru_bh: [Vec<f32>; 2],
    fc: Lin,
    cents: Vec<f64>,
}

fn get(p: &Pth, name: &str, len: usize) -> Result<Vec<f32>> {
    let v = p.f32(name).map_err(|e| Error(e.0))?;
    if v.len() != len {
        return Err(Error(format!("rmvpe.pt: {name} has {} values, expected {len}", v.len())));
    }
    Ok(v)
}

fn up(ops: &Ops, v: &[f32]) -> Result<DevBuf> {
    DevBuf::from_f32(&ops.gpu, v).map_err(|e| Error(e.0))
}

/// A bias-free convolution [co, ci, k, k] followed by a batch norm `bn` (weight, bias, mean, var), as one convolution with a bias
fn folded(ops: &Ops, p: &Pth, conv: &str, bn: &str, ci: usize, co: usize, k: usize) -> Result<Conv> {
    let w = get(p, &format!("{conv}.weight"), co * ci * k * k)?;
    let (g, b, m, v) = (get(p, &format!("{bn}.weight"), co)?, get(p, &format!("{bn}.bias"), co)?, get(p, &format!("{bn}.running_mean"), co)?, get(p, &format!("{bn}.running_var"), co)?);
    let s: Vec<f32> = (0..co).map(|c| g[c] / (v[c] + BN_EPS).sqrt()).collect();
    let mut wf = w;
    for c in 0..co {
        for x in &mut wf[c * ci * k * k..(c + 1) * ci * k * k] {
            *x *= s[c];
        }
    }
    let bias: Vec<f32> = (0..co).map(|c| b[c] - m[c] * s[c]).collect();
    Ok(Conv { w: up(ops, &wf)?, b: up(ops, &bias)?, ci, co, k })
}

fn block(ops: &Ops, p: &Pth, pre: &str, ci: usize, co: usize) -> Result<Block> {
    Ok(Block {
        c1: folded(ops, p, &format!("{pre}.conv.0"), &format!("{pre}.conv.1"), ci, co, 3)?,
        c2: folded(ops, p, &format!("{pre}.conv.3"), &format!("{pre}.conv.4"), co, co, 3)?,
        short: if ci != co {
            Some(Conv { w: up(ops, &get(p, &format!("{pre}.shortcut.weight"), co * ci)?)?, b: up(ops, &get(p, &format!("{pre}.shortcut.bias"), co)?)?, ci, co, k: 1 })
        } else {
            None
        },
    })
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// One GRU direction over gates_x [t, 1536] (columns `off..off + 768` are this direction's: r, z, n), recurrent weights [768, 256]
fn gru(gx: &[f32], t: usize, off: usize, whh: &[f32], bhh: &[f32], reverse: bool) -> Vec<f32> {
    let mut out = vec![0f32; t * HID];
    let mut h = vec![0f32; HID];
    let mut gh = vec![0f32; 3 * HID];
    for step in 0..t {
        let i = if reverse { t - 1 - step } else { step };
        for (o, g) in gh.iter_mut().enumerate() {
            *g = bhh[o] + whh[o * HID..(o + 1) * HID].iter().zip(&h).map(|(a, b)| a * b).sum::<f32>();
        }
        let x = &gx[i * 1536 + off..i * 1536 + off + 3 * HID];
        for j in 0..HID {
            let r = sigmoid(x[j] + gh[j]);
            let z = sigmoid(x[HID + j] + gh[HID + j]);
            let n = (x[2 * HID + j] + r * gh[2 * HID + j]).tanh();
            h[j] = (1.0 - z) * n + z * h[j];
        }
        out[i * HID..(i + 1) * HID].copy_from_slice(&h);
    }
    out
}

impl Rmvpe {
    pub fn load(ops: &Ops, path: &Path) -> Result<Rmvpe> {
        let p = Pth::open(path).map_err(|e| Error(e.0))?;
        let e = "unet.encoder";
        let bn = {
            let (g, b, m, v) = (get(&p, &format!("{e}.bn.weight"), 1)?[0], get(&p, &format!("{e}.bn.bias"), 1)?[0], get(&p, &format!("{e}.bn.running_mean"), 1)?[0],
                                get(&p, &format!("{e}.bn.running_var"), 1)?[0]);
            let s = g / (v + BN_EPS).sqrt();
            (s, b - m * s)
        };
        let (mut enc, mut cin) = (Vec::new(), 1usize);
        for l in 0..LEVELS {
            let co = 16usize << l;
            let mut bl = Vec::new();
            for j in 0..BLOCKS {
                bl.push(block(ops, &p, &format!("{e}.layers.{l}.conv.{j}"), if j == 0 { cin } else { co }, co)?);
            }
            enc.push(bl);
            cin = co;
        }
        let mut inter = Vec::new();
        for l in 0..INTER {
            let mut bl = Vec::new();
            for j in 0..BLOCKS {
                bl.push(block(ops, &p, &format!("unet.intermediate.layers.{l}.conv.{j}"), if l == 0 && j == 0 { 256 } else { 512 }, 512)?);
            }
            inter.push(bl);
        }
        let mut dec = Vec::new();
        for l in 0..LEVELS {
            let (ci, co) = (512usize >> l, 256usize >> l);
            let d = format!("unet.decoder.layers.{l}");
            // the transposed convolution [ci, co, 3, 3] and its batch norm over co
            let w = get(&p, &format!("{d}.conv1.0.weight"), ci * co * 9)?;
            let (g, b, m, v) = (get(&p, &format!("{d}.conv1.1.weight"), co)?, get(&p, &format!("{d}.conv1.1.bias"), co)?, get(&p, &format!("{d}.conv1.1.running_mean"), co)?,
                                get(&p, &format!("{d}.conv1.1.running_var"), co)?);
            let s: Vec<f32> = (0..co).map(|c| g[c] / (v[c] + BN_EPS).sqrt()).collect();
            let mut wf = w;
            for i in 0..ci {
                for c in 0..co {
                    for x in &mut wf[(i * co + c) * 9..(i * co + c + 1) * 9] {
                        *x *= s[c];
                    }
                }
            }
            let bias: Vec<f32> = (0..co).map(|c| b[c] - m[c] * s[c]).collect();
            let mut bl = Vec::new();
            for j in 0..BLOCKS {
                bl.push(block(ops, &p, &format!("{d}.conv2.{j}"), if j == 0 { 2 * co } else { co }, co)?);
            }
            dec.push(Up { w: up(ops, &wf)?, b: up(ops, &bias)?, ci, co, blocks: bl });
        }
        let cnn = Conv { w: up(ops, &get(&p, "cnn.weight", 3 * 16 * 9)?)?, b: up(ops, &get(&p, "cnn.bias", 3)?)?, ci: 16, co: 3, k: 3 };
        // the GRU: both directions' input weights as one matrix [1536, 384]
        let (mut wih, mut bih) = (get(&p, "fc.0.gru.weight_ih_l0", 768 * 384)?, get(&p, "fc.0.gru.bias_ih_l0", 768)?);
        wih.extend(get(&p, "fc.0.gru.weight_ih_l0_reverse", 768 * 384)?);
        bih.extend(get(&p, "fc.0.gru.bias_ih_l0_reverse", 768)?);
        let fc_w = get(&p, "fc.1.weight", CLASSES * 512)?;
        let fc_b = get(&p, "fc.1.bias", CLASSES)?;
        let cents: Vec<f64> = (0..CLASSES).map(|k| 20.0 * k as f64 + 1_997.379_408_437_619).collect();
        Ok(Rmvpe {
            bn,
            enc,
            inter,
            dec,
            cnn,
            gru_in: Lin::from_host(ops, &wih, 1536, 384, Some(&bih), false)?,
            gru_hh: [get(&p, "fc.0.gru.weight_hh_l0", 768 * HID)?, get(&p, "fc.0.gru.weight_hh_l0_reverse", 768 * HID)?],
            gru_bh: [get(&p, "fc.0.gru.bias_hh_l0", 768)?, get(&p, "fc.0.gru.bias_hh_l0_reverse", 768)?],
            fc: Lin::from_host(ops, &fc_w, CLASSES, 512, Some(&fc_b), false)?,
            cents,
        })
    }

    pub fn bytes(&self) -> usize {
        let c = |c: &Conv| c.w.len + c.b.len;
        let bl = |b: &Block| c(&b.c1) + c(&b.c2) + b.short.as_ref().map_or(0, c);
        self.enc.iter().chain(&self.inter).flatten().map(bl).sum::<usize>() + self.dec.iter().map(|u| u.w.len + u.b.len + u.blocks.iter().map(bl).sum::<usize>()).sum::<usize>()
            + self.gru_in.bytes() + self.fc.bytes()
    }

    fn conv(&self, ops: &Ops, nsd: &Nsd, x: &DevBuf, h: usize, w: usize, c: &Conv) -> Result<DevBuf> {
        let out = DevBuf::f32(&ops.gpu, h * w * c.co).map_err(|e| Error(e.0))?;
        nsd.conv2d(x.ptr(), Dt::F32, 1, h, w, c.ci, c.w.ptr(), c.co, c.k, c.b.ptr(), out.ptr()).map_err(|e| Error(e.0))?;
        Ok(out)
    }

    /// ConvBlockRes
    fn block(&self, ops: &Ops, nsd: &Nsd, x: &DevBuf, h: usize, w: usize, b: &Block) -> Result<DevBuf> {
        let t1 = self.conv(ops, nsd, x, h, w, &b.c1)?;
        ops.relu(t1.fp(), h * w * b.c1.co)?;
        let t2 = self.conv(ops, nsd, &t1, h, w, &b.c2)?;
        ops.relu(t2.fp(), h * w * b.c2.co)?;
        match &b.short {
            Some(s) => {
                let r = self.conv(ops, nsd, x, h, w, s)?;
                ops.add(t2.fp(), r.fp(), h * w * s.co)?;
            }
            None => ops.add(t2.fp(), x.fp(), h * w * b.c2.co)?,
        }
        Ok(t2)
    }

    /// The network's salience [frames, 360] for a log mel [128, frames] (channel-first)
    pub fn salience(&self, ops: &Ops, nsd: &Nsd, mel: &[f32], frames: usize) -> Result<Vec<f32>> {
        let gpu = &ops.gpu;
        let e = |x: nextsycl_core::Error| Error(x.0);
        if mel.len() != MEL * frames || frames == 0 {
            return Err(Error(format!("rmvpe: {} mel values for {frames} frames", mel.len())));
        }
        // padded to a multiple of 32 frames with zeros, the input batch norm applied to all of it, [time, band, 1]
        let t = frames.div_ceil(32) * 32;
        let mut x0 = vec![0f32; t * MEL];
        for r in 0..t {
            for m in 0..MEL {
                let v = if r < frames { mel[m * frames + r] } else { 0.0 };
                x0[r * MEL + m] = v * self.bn.0 + self.bn.1;
            }
        }
        let mut x = DevBuf::from_f32(gpu, &x0).map_err(e)?;
        let (mut h, mut w) = (t, MEL);
        let mut skips: Vec<DevBuf> = Vec::new();
        for level in &self.enc {
            for b in level {
                x = self.block(ops, nsd, &x, h, w, b)?;
            }
            let c = level[0].c2.co;
            let pooled = DevBuf::f32(gpu, (h / 2) * (w / 2) * c).map_err(e)?;
            ops.avgpool2(x.fp(), h, w, c, pooled.fp())?;
            skips.push(x);
            x = pooled;
            h /= 2;
            w /= 2;
        }
        for level in &self.inter {
            for b in level {
                x = self.block(ops, nsd, &x, h, w, b)?;
            }
        }
        for (i, d) in self.dec.iter().enumerate() {
            let y = DevBuf::f32(gpu, 4 * h * w * d.co).map_err(e)?;
            ops.convt2(x.fp(), h, w, d.ci, &d.w, d.co, Some(&d.b), y.fp())?;
            ops.relu(y.fp(), 4 * h * w * d.co)?;
            (h, w) = (2 * h, 2 * w);
            let skip = &skips[LEVELS - 1 - i];
            let cat = DevBuf::f32(gpu, h * w * 2 * d.co).map_err(e)?;
            ops.cat2(y.fp(), d.co, skip.fp(), d.co, h * w, cat.ptr(), false)?;
            x = cat;
            for b in &d.blocks {
                x = self.block(ops, nsd, &x, h, w, b)?;
            }
        }
        let o = self.conv(ops, nsd, &x, h, w, &self.cnn)?;
        gpu.sync().map_err(e)?;
        let nhwc = o.to_f32().map_err(e)?;
        // [time, band, 3] -> [time, 3 * 128] (channel major within a row): x.transpose(1, 2).flatten(-2); the GRU runs over the padded rows too, as the reference does
        let mut feat = vec![0f32; t * 384];
        for r in 0..t {
            for m in 0..MEL {
                for c in 0..3 {
                    feat[r * 384 + c * MEL + m] = nhwc[(r * MEL + m) * 3 + c];
                }
            }
        }
        // the GRU's input products on the card, its two recurrences on the host side by side
        let fx = DevBuf::from_f32(gpu, &feat).map_err(e)?;
        let gx = DevBuf::f32(gpu, t * 1536).map_err(e)?;
        self.gru_in.apply(nsd, fx.ptr(), t, gx.ptr(), Dt::F32)?;
        gpu.sync().map_err(e)?;
        let gxh = gx.to_f32().map_err(e)?;
        let (fwd, bwd) = std::thread::scope(|s| {
            let f = s.spawn(|| gru(&gxh, t, 0, &self.gru_hh[0], &self.gru_bh[0], false));
            let b = gru(&gxh, t, 768, &self.gru_hh[1], &self.gru_bh[1], true);
            (f.join().expect("gru thread"), b)
        });
        let mut seq = vec![0f32; t * 512];
        for r in 0..t {
            seq[r * 512..r * 512 + HID].copy_from_slice(&fwd[r * HID..(r + 1) * HID]);
            seq[r * 512 + HID..(r + 1) * 512].copy_from_slice(&bwd[r * HID..(r + 1) * HID]);
        }
        let sq = DevBuf::from_f32(gpu, &seq).map_err(e)?;
        let out = DevBuf::f32(gpu, t * CLASSES).map_err(e)?;
        self.fc.apply(nsd, sq.ptr(), t, out.ptr(), Dt::F32)?;
        gpu.sync().map_err(e)?;
        let mut sal = out.to_f32().map_err(e)?;
        sal.truncate(frames * CLASSES);
        sal.iter_mut().for_each(|v| *v = sigmoid(*v));
        Ok(sal)
    }

    /// Hz per frame (0: unvoiced) from the salience: the average of the 9 bins around the peak weighted by salience, in cents, when the
    /// peak is over `thred`
    pub fn decode(&self, sal: &[f32], frames: usize, thred: f32) -> Vec<f64> {
        (0..frames).map(|t| {
            let s = &sal[t * CLASSES..(t + 1) * CLASSES];
            let mut center = 0usize;
            for (i, v) in s.iter().enumerate() {
                if *v > s[center] {
                    center = i;
                }
            }
            let mx = s[center];
            let (mut ps, mut ws) = (0f64, 0f32);
            for k in 0..9 {
                let idx = center as isize - 4 + k as isize;
                if (0..CLASSES as isize).contains(&idx) {
                    ps += s[idx as usize] as f64 * self.cents[idx as usize];
                    ws += s[idx as usize];
                }
            }
            let cents = if mx <= thred { 0.0 } else { ps / ws as f64 };
            let f0 = 10.0 * 2f64.powf(cents / 1200.0);
            if f0 == 10.0 { 0.0 } else { f0 }
        }).collect()
    }
}

/// The pitch of 16 kHz speech needs its filter bank: the engine builds it once
pub fn filters() -> Vec<f32> {
    crate::front::mel_filters(16000.0, 1024, 128, 30.0, 8000.0, true)
}
