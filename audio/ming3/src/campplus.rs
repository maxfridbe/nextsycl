//! The speaker model (CAM++ of 3D-Speaker, campplus.onnx: a recording's 80-bin log mel filter bank to 192 numbers) run on
//! the host in float32 from the ONNX file's own weights, walked structurally:
//!
//! ```text
//!   head   conv 1 -> 32, two residual stages of two blocks (the first of each strides the frequency axis by 2), a last
//!          strided conv: [80, T] -> [32 x 10, T]
//!   tdnn   conv 320 -> 128, kernel 5, stride 2
//!   block  12 / 24 / 16 dense layers of 32 new channels (dilation 1 / 2 / 2): BN, ReLU, 1x1 conv to 128, ReLU, then a
//!          context-aware mask: a dilated conv of 3 to 32 channels times the sigmoid of a two-layer net of the sequence's
//!          mean plus each 100-frame segment's mean; between blocks a BN, ReLU and 1x1 conv halving the channels
//!   stats  the mean and the unbiased standard deviation over time (1,024), a 1x1 conv to 192, a BN of running statistics
//! ```
//! The checkpoint's weights are shapes-checked as they are read: a different file fails with the tensor's name.

use std::collections::HashMap;

use nextsycl_audio::{Error, Result};

use crate::onnx::{self, Graph, Node, Tensor};

pub struct CamPlus {
    g: Graph,
    idx: HashMap<String, usize>,
}

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(8)
}

/// Run `f(co_range, out_chunk)` over `co` output channels of `width` values each, on threads
fn par(out: &mut [f32], co: usize, width: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    let per = co.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * width).enumerate() {
            s.spawn(move || {
                for (k, row) in chunk.chunks_mut(width).enumerate() {
                    f(ci * per + k, row);
                }
            });
        }
    });
}

/// x [ci, h, w] * weight [co, ci, kh, kw] (stride (sh, 1), pad (ph, pw)) + bias -> ([co, oh, ow], oh, ow)
#[allow(clippy::too_many_arguments)]
fn conv2d(x: &[f32], ci: usize, h: usize, w: usize, wt: &[f32], co: usize, kh: usize, kw: usize, sh: usize, ph: usize, pw: usize, bias: Option<&[f32]>) -> (Vec<f32>, usize, usize) {
    let oh = (h + 2 * ph - kh) / sh + 1;
    let ow = w + 2 * pw - kw + 1;
    let mut out = vec![0f32; co * oh * ow];
    par(&mut out, co, oh * ow, &|o, row| {
        let b = bias.map_or(0.0, |b| b[o]);
        row.iter_mut().for_each(|v| *v = b);
        for oy in 0..oh {
            let dst = &mut row[oy * ow..(oy + 1) * ow];
            for c in 0..ci {
                for ky in 0..kh {
                    let iy = (oy * sh + ky) as isize - ph as isize;
                    if iy < 0 || iy >= h as isize {
                        continue;
                    }
                    let src = &x[c * h * w + iy as usize * w..c * h * w + (iy as usize + 1) * w];
                    for kx in 0..kw {
                        let wv = wt[((o * ci + c) * kh + ky) * kw + kx];
                        let shift = kx as isize - pw as isize;
                        let (lo, hi) = ((-shift).max(0) as usize, (w as isize - shift).min(ow as isize).max(0) as usize);
                        for ox in lo..hi {
                            dst[ox] += wv * src[(ox as isize + shift) as usize];
                        }
                    }
                }
            }
        }
    });
    (out, oh, ow)
}

/// x [ci, t] * weight [co, ci, k] (stride, pad, dilation) + bias -> ([co, t'], t')
#[allow(clippy::too_many_arguments)]
fn conv1d(x: &[f32], ci: usize, t: usize, wt: &[f32], co: usize, k: usize, stride: usize, pad: usize, dil: usize, bias: Option<&[f32]>) -> (Vec<f32>, usize) {
    let ot = (t + 2 * pad - dil * (k - 1) - 1) / stride + 1;
    let mut out = vec![0f32; co * ot];
    par(&mut out, co, ot, &|o, row| {
        let b = bias.map_or(0.0, |b| b[o]);
        row.iter_mut().for_each(|v| *v = b);
        for c in 0..ci {
            let src = &x[c * t..(c + 1) * t];
            for kk in 0..k {
                let wv = wt[(o * ci + c) * k + kk];
                if wv == 0.0 {
                    continue;
                }
                let shift = (kk * dil) as isize - pad as isize;
                if stride == 1 {
                    let (lo, hi) = ((-shift).max(0) as usize, (t as isize - shift).min(ot as isize).max(0) as usize);
                    for ox in lo..hi {
                        row[ox] += wv * src[(ox as isize + shift) as usize];
                    }
                } else {
                    for (ox, v) in row.iter_mut().enumerate() {
                        let i = (ox * stride) as isize + shift;
                        if i >= 0 && (i as usize) < t {
                            *v += wv * src[i as usize];
                        }
                    }
                }
            }
        }
    });
    (out, ot)
}

fn relu(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = v.max(0.0));
}

impl CamPlus {
    pub fn parse(bytes: &[u8]) -> Result<CamPlus> {
        let g = onnx::parse(bytes)?;
        let idx = g.nodes.iter().enumerate().map(|(i, n)| (n.name.clone(), i)).collect();
        let c = CamPlus { g, idx };
        // the structure is checked up front
        c.conv("/xvector/dense/linear/Conv", 192, 1024)?;
        Ok(c)
    }

    fn node(&self, name: &str) -> Result<&Node> {
        self.idx.get(name).map(|i| &self.g.nodes[*i]).ok_or_else(|| Error(format!("campplus.onnx has no node {name}")))
    }

    fn tensor(&self, n: &Node, i: usize) -> Option<&Tensor> {
        n.inputs.get(i).and_then(|t| self.g.tensors.get(t))
    }

    /// A conv's weight (checked: `co` x `ci` x kernel), bias, strides, pads and dilation
    fn conv(&self, name: &str, co: usize, ci: usize) -> Result<Cv<'_>> {
        let n = self.node(name)?;
        let w = self.tensor(n, 1).ok_or_else(|| Error(format!("{name}: no weight")))?;
        if w.dims.len() < 3 || w.dims[0] != co || w.dims[1] != ci {
            return Err(Error(format!("{name}: weight {:?}, expected {co} x {ci}", w.dims)));
        }
        let at = |k: &str, d: i64| n.ints.get(k).and_then(|v| v.first().copied()).unwrap_or(d) as usize;
        let strides = n.ints.get("strides").cloned().unwrap_or_default();
        let pads = n.ints.get("pads").cloned().unwrap_or_default();
        Ok(Cv {
            w: &w.data,
            b: self.tensor(n, 2).map(|t| t.data.as_slice()),
            k: w.dims[2..].to_vec(),
            stride: strides.first().copied().unwrap_or(1) as usize,
            pad: pads.first().copied().unwrap_or(0) as usize,
            pad_w: if pads.len() == 4 { pads[1] as usize } else { 0 },
            dil: at("dilations", 1),
        })
    }

    /// BN (inference) over [c, t]
    fn bn(&self, name: &str, x: &mut [f32], c: usize) -> Result<()> {
        let n = self.node(name)?;
        let get = |i: usize| self.tensor(n, i).map(|t| t.data.clone());
        let (gamma, beta) = (get(1).unwrap_or_else(|| vec![1.0; c]), get(2).unwrap_or_else(|| vec![0.0; c]));
        let (mean, var) = (get(3).ok_or_else(|| Error(format!("{name}: no mean")))?, get(4).ok_or_else(|| Error(format!("{name}: no variance")))?);
        if [gamma.len(), beta.len(), mean.len(), var.len()].iter().any(|l| *l != c) {
            return Err(Error(format!("{name}: {c} channels expected")));
        }
        let eps = n.floats.get("epsilon").copied().unwrap_or(1e-5);
        let t = x.len() / c;
        for ch in 0..c {
            let s = gamma[ch] / (var[ch] + eps).sqrt();
            let sh = beta[ch] - mean[ch] * s;
            x[ch * t..(ch + 1) * t].iter_mut().for_each(|v| *v = *v * s + sh);
        }
        Ok(())
    }

    /// The 192-d embedding of a filter bank [frames, 80] (mean removed)
    pub fn embed(&self, fbank: &[f32], frames: usize) -> Result<Vec<f32>> {
        if frames < 4 || fbank.len() != frames * 80 {
            return Err(Error(format!("{} values are not {frames} frames of 80", fbank.len())));
        }
        // [80, T]
        let mut x = vec![0f32; 80 * frames];
        for t in 0..frames {
            for b in 0..80 {
                x[b * frames + t] = fbank[t * 80 + b];
            }
        }
        let (mut h, mut c) = (80usize, 1usize);
        let step = |x: &[f32], c: usize, h: usize, name: &str, co: usize| -> Result<(Vec<f32>, usize)> {
            let cv = self.conv(name, co, c)?;
            let (y, oh, _) = conv2d(x, c, h, frames, cv.w, co, cv.k[0], cv.k[1], cv.stride, cv.pad, cv.pad_w, cv.b);
            Ok((y, oh))
        };
        let (mut y, nh) = step(&x, c, h, "/head/conv1/Conv", 32)?;
        relu(&mut y);
        (x, c, h) = (y, 32, nh);
        for (layer, first_stride) in [(1, true), (2, true)] {
            let _ = first_stride;
            for blk in 0..2 {
                let base = format!("/head/layer{layer}/layer{layer}.{blk}");
                let (mut a, ah) = step(&x, c, h, &format!("{base}/conv1/Conv"), 32)?;
                relu(&mut a);
                let cv2 = self.conv(&format!("{base}/conv2/Conv"), 32, 32)?;
                let (mut b, bh, _) = conv2d(&a, 32, ah, frames, cv2.w, 32, cv2.k[0], cv2.k[1], cv2.stride, cv2.pad, cv2.pad_w, cv2.b);
                if blk == 0 {
                    let sc = self.conv(&format!("{base}/shortcut/shortcut.0/Conv"), 32, 32)?;
                    let (s, sh2, _) = conv2d(&x, 32, h, frames, sc.w, 32, 1, 1, sc.stride, 0, 0, sc.b);
                    if sh2 != bh {
                        return Err(Error(format!("{base}: shortcut {sh2} rows, block {bh}")));
                    }
                    b.iter_mut().zip(&s).for_each(|(v, s)| *v += s);
                } else {
                    b.iter_mut().zip(&x).for_each(|(v, s)| *v += s);
                }
                relu(&mut b);
                (x, h) = (b, bh);
            }
        }
        let (mut y, nh) = step(&x, c, h, "/head/conv2/Conv", 32)?;
        relu(&mut y);
        let _ = nh;
        // [32, F, T] -> [32 F, T]
        let mut ch = 32 * nh;
        let mut t = frames;
        let tdnn = self.conv("/xvector/tdnn/linear/Conv", 128, ch)?;
        (x, t) = {
            let (o, ot) = conv1d(&y, ch, t, tdnn.w, 128, tdnn.k[0], tdnn.stride, tdnn.pad, tdnn.dil, tdnn.b);
            (o, ot)
        };
        ch = 128;
        relu(&mut x);
        let layers = [12usize, 24, 16];
        for (bi, n) in layers.iter().enumerate() {
            let b = bi + 1;
            for l in 1..=*n {
                let p = format!("/xvector/block{b}/tdnnd{l}");
                let mut h = x.clone();
                self.bn(&format!("{p}/nonlinear1/batchnorm/BatchNormalization"), &mut h, ch)?;
                relu(&mut h);
                let l1 = self.conv(&format!("{p}/linear1/Conv"), 128, ch)?;
                let (mut y, _) = conv1d(&h, ch, t, l1.w, 128, 1, 1, 0, 1, l1.b);
                relu(&mut y);
                let loc = self.conv(&format!("{p}/cam_layer/linear_local/Conv"), 32, 128)?;
                let (local, _) = conv1d(&y, 128, t, loc.w, 32, loc.k[0], 1, loc.pad, loc.dil, None);
                // the context: the whole sequence's mean plus each segment's (100 frames; the last may be shorter)
                let mut ctx = vec![0f32; 128 * t];
                for c in 0..128 {
                    let row = &y[c * t..(c + 1) * t];
                    let mean = row.iter().sum::<f32>() / t as f32;
                    for s in 0..t.div_ceil(100) {
                        let seg = &row[s * 100..((s + 1) * 100).min(t)];
                        let sm = seg.iter().sum::<f32>() / seg.len() as f32;
                        for v in &mut ctx[c * t + s * 100..c * t + ((s + 1) * 100).min(t)] {
                            *v = mean + sm;
                        }
                    }
                }
                let c1 = self.conv(&format!("{p}/cam_layer/linear1/Conv"), 64, 128)?;
                let (mut m, _) = conv1d(&ctx, 128, t, c1.w, 64, 1, 1, 0, 1, c1.b);
                relu(&mut m);
                let c2 = self.conv(&format!("{p}/cam_layer/linear2/Conv"), 32, 64)?;
                let (mut m, _) = conv1d(&m, 64, t, c2.w, 32, 1, 1, 0, 1, c2.b);
                m.iter_mut().zip(&local).for_each(|(g, l)| *g = l / (1.0 + (-*g).exp()));
                x.extend_from_slice(&m);
                ch += 32;
            }
            if b <= 3 {
                let p = format!("/xvector/transit{b}");
                self.bn(&format!("{p}/nonlinear/batchnorm/BatchNormalization"), &mut x, ch)?;
                relu(&mut x);
                let tr = self.conv(&format!("{p}/linear/Conv"), ch / 2, ch)?;
                let (o, _) = conv1d(&x, ch, t, tr.w, ch / 2, 1, 1, 0, 1, tr.b);
                x = o;
                ch /= 2;
            }
        }
        relu(&mut x);
        // mean and unbiased standard deviation over time
        let n = t as f32;
        let mut stats = vec![0f32; 2 * ch];
        for c in 0..ch {
            let row = &x[c * t..(c + 1) * t];
            let mean = row.iter().sum::<f32>() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            stats[c] = mean;
            stats[ch + c] = (var * n / (n - 1.0)).sqrt();
        }
        let d = self.conv("/xvector/dense/linear/Conv", 192, 2 * ch)?;
        let (mut e, _) = conv1d(&stats, 2 * ch, 1, d.w, 192, 1, 1, 0, 1, d.b);
        self.bn("/xvector/dense/nonlinear/batchnorm/BatchNormalization", &mut e, 192)?;
        Ok(e)
    }
}

struct Cv<'a> {
    w: &'a [f32],
    b: Option<&'a [f32]>,
    k: Vec<usize>,
    stride: usize,
    pad: usize,
    pad_w: usize,
    dil: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_1d_conv_pads_strides_and_dilates() {
        // x = [1 2 3 4 5], kernel [1 0 -1] (a difference), pad 1
        let x = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let (y, t) = conv1d(&x, 1, 5, &[1.0, 0.0, -1.0], 1, 3, 1, 1, 1, None);
        assert_eq!(t, 5);
        assert_eq!(y, vec![-2.0, -2.0, -2.0, -2.0, 4.0]);
        // dilation 2, pad 2: y[i] = x[i - 2] - x[i + 2]
        let (y, _) = conv1d(&x, 1, 5, &[1.0, 0.0, -1.0], 1, 3, 1, 2, 2, None);
        assert_eq!(y, vec![-3.0, -4.0, 1.0 - 5.0 + 0.0, 2.0, 3.0]);
        // stride 2 with a bias
        let (y, t) = conv1d(&x, 1, 5, &[1.0, 1.0, 1.0], 1, 3, 2, 1, 1, Some(&[10.0]));
        assert_eq!(t, 3);
        assert_eq!(y, vec![13.0, 19.0, 19.0]);
    }

    #[test]
    fn a_2d_conv_strides_the_rows() {
        // 1 channel 4 x 3, a 3 x 3 box filter, pad 1, row stride 2
        let x: Vec<f32> = (0..12).map(|v| v as f32).collect();
        let (y, oh, ow) = conv2d(&x, 1, 4, 3, &[1.0; 9], 1, 3, 3, 2, 1, 1, None);
        assert_eq!((oh, ow), (2, 3));
        // centre of the first output row: rows 0..=1 (the pad row above is zero), columns 0..=2
        assert_eq!(y[1], (0..=5).sum::<i32>() as f32);
    }
}
