//! The speaker model (CAM++ of 3D-Speaker, campplus.onnx: a recording's 80-bin log mel filter bank to 192 numbers). The
//! network is the foundation crate `nextsycl-speakerenc`'s (shared with FireRedTTS3 and Ming-3.0-tts); this file reads the ONNX file's own
//! weights, walked structurally by node name, into that crate's plan:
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
//! The checkpoint's weights are shapes-checked as they are read: a different file fails with the tensor's name. The
//! plan runs on the card (the audio library's speaker kernels) unless `NS_CV_CAMPP=host`, then on the host in float32
//! over the cores (the reference path).

use std::collections::HashMap;
use std::sync::Arc;

use nextsycl_audio::{Error, Gpu, Result};
use nextsycl_speakerenc::campp::{Block, Bn, CamLayer, Conv1, Conv2, ResBlock};
use nextsycl_speakerenc::Campp;

use crate::onnx::{self, Graph, Node, Tensor};

pub struct CamPlus {
    net: Campp,
}

/// The ONNX file's graph, by node name
struct Walk {
    g: Graph,
    idx: HashMap<String, usize>,
}

/// A convolution's weights as the file has them
struct Cv {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    k: Vec<usize>,
    stride: usize,
    pad: usize,
    pad_w: usize,
    dil: usize,
}

impl Walk {
    fn node(&self, name: &str) -> Result<&Node> {
        self.idx.get(name).map(|i| &self.g.nodes[*i]).ok_or_else(|| Error(format!("campplus.onnx has no node {name}")))
    }

    fn tensor(&self, n: &Node, i: usize) -> Option<&Tensor> {
        n.inputs.get(i).and_then(|t| self.g.tensors.get(t))
    }

    /// A conv's weight (checked: `co` x `ci` x kernel), bias, strides, pads and dilation
    fn conv(&self, name: &str, co: usize, ci: usize) -> Result<Cv> {
        let n = self.node(name)?;
        let w = self.tensor(n, 1).ok_or_else(|| Error(format!("{name}: no weight")))?;
        if w.dims.len() < 3 || w.dims[0] != co || w.dims[1] != ci {
            return Err(Error(format!("{name}: weight {:?}, expected {co} x {ci}", w.dims)));
        }
        let at = |k: &str, d: i64| n.ints.get(k).and_then(|v| v.first().copied()).unwrap_or(d) as usize;
        let strides = n.ints.get("strides").cloned().unwrap_or_default();
        let pads = n.ints.get("pads").cloned().unwrap_or_default();
        Ok(Cv {
            w: w.data.clone(),
            b: self.tensor(n, 2).map(|t| t.data.clone()),
            k: w.dims[2..].to_vec(),
            stride: strides.first().copied().unwrap_or(1) as usize,
            pad: pads.first().copied().unwrap_or(0) as usize,
            pad_w: if pads.len() == 4 { pads[1] as usize } else { 0 },
            dil: at("dilations", 1),
        })
    }

    /// A 2-D conv (3x3 or 1x1, "same" padding as the plan has it)
    fn conv2(&self, name: &str, co: usize, ci: usize) -> Result<Conv2> {
        let c = self.conv(name, co, ci)?;
        if c.k.len() != 2 || c.k[0] != c.k[1] || c.pad != (c.k[0] - 1) / 2 || c.pad_w != c.pad {
            return Err(Error(format!("{name}: a {:?} kernel with padding {} / {}, expected a square one padded (k - 1) / 2", c.k, c.pad, c.pad_w)));
        }
        Ok(Conv2 { w: c.w, b: c.b, co, ci, kf: c.k[0], kt: c.k[1], stride: c.stride, post: None })
    }

    fn conv1(&self, name: &str, co: usize, ci: usize, bias: bool) -> Result<Conv1> {
        let c = self.conv(name, co, ci)?;
        Ok(Conv1 { w: c.w, b: if bias { c.b } else { None }, co, ci, k: c.k[0], stride: c.stride, dil: c.dil, pad: c.pad, post: None })
    }

    /// BN (inference) over `c` channels
    fn bn(&self, name: &str, c: usize) -> Result<Bn> {
        let n = self.node(name)?;
        let get = |i: usize| self.tensor(n, i).map(|t| t.data.as_slice());
        let (gamma, beta) = (get(1), get(2));
        let (mean, var) = (get(3).ok_or_else(|| Error(format!("{name}: no mean")))?, get(4).ok_or_else(|| Error(format!("{name}: no variance")))?);
        if [gamma.map_or(c, |g| g.len()), beta.map_or(c, |b| b.len()), mean.len(), var.len()].iter().any(|l| *l != c) {
            return Err(Error(format!("{name}: {c} channels expected")));
        }
        Ok(Bn::new(gamma, beta, mean, var, n.floats.get("epsilon").copied().unwrap_or(1e-5)))
    }

    fn plan(&self) -> Result<Campp> {
        let conv1 = self.conv2("/head/conv1/Conv", 32, 1)?;
        let mut res = Vec::new();
        for layer in [1, 2] {
            for blk in 0..2 {
                let base = format!("/head/layer{layer}/layer{layer}.{blk}");
                let short = if blk == 0 { Some(self.conv2(&format!("{base}/shortcut/shortcut.0/Conv"), 32, 32)?) } else { None };
                res.push(ResBlock { c1: self.conv2(&format!("{base}/conv1/Conv"), 32, 32)?, c2: self.conv2(&format!("{base}/conv2/Conv"), 32, 32)?, short });
            }
        }
        // the frequency axis after the strided convolutions: 32 channels x F rows
        let conv2 = self.conv2("/head/conv2/Conv", 32, 32)?;
        let mut f = 80usize;
        for c in [&conv1].into_iter().chain(res.iter().flat_map(|r| [&r.c1, &r.c2])).chain([&conv2]) {
            f = (f + 2 * ((c.kf - 1) / 2) - c.kf) / c.stride + 1;
        }
        let mut ch = 32 * f;
        let tdnn = self.conv1("/xvector/tdnn/linear/Conv", 128, ch, true)?;
        if tdnn.k != 5 || tdnn.stride != 2 || tdnn.pad != 2 || tdnn.dil != 1 {
            return Err(Error(format!("/xvector/tdnn/linear/Conv: kernel {} stride {} padding {} dilation {}, expected 5 / 2 / 2 / 1", tdnn.k, tdnn.stride, tdnn.pad, tdnn.dil)));
        }
        ch = 128;
        let mut blocks = Vec::new();
        for (bi, n) in [12usize, 24, 16].into_iter().enumerate() {
            let b = bi + 1;
            let mut layers = Vec::new();
            for l in 1..=n {
                let p = format!("/xvector/block{b}/tdnnd{l}");
                let local = self.conv1(&format!("{p}/cam_layer/linear_local/Conv"), 32, 128, false)?;
                if local.k != 3 || local.pad != local.dil {
                    return Err(Error(format!("{p}/cam_layer/linear_local/Conv: kernel {} dilation {} padding {}, expected 3 and padding = dilation", local.k, local.dil, local.pad)));
                }
                layers.push(CamLayer {
                    bn1: self.bn(&format!("{p}/nonlinear1/batchnorm/BatchNormalization"), ch)?,
                    lin1: self.conv1(&format!("{p}/linear1/Conv"), 128, ch, true)?,
                    local,
                    c1: self.conv1(&format!("{p}/cam_layer/linear1/Conv"), 64, 128, true)?,
                    c2: self.conv1(&format!("{p}/cam_layer/linear2/Conv"), 32, 64, true)?,
                });
                ch += 32;
            }
            let p = format!("/xvector/transit{b}");
            blocks.push(Block {
                layers,
                transit_bn: self.bn(&format!("{p}/nonlinear/batchnorm/BatchNormalization"), ch)?,
                transit: self.conv1(&format!("{p}/linear/Conv"), ch / 2, ch, true)?,
            });
            ch /= 2;
        }
        let mut dense = self.conv1("/xvector/dense/linear/Conv", 192, 2 * ch, true)?;
        dense.post = Some(self.bn("/xvector/dense/nonlinear/batchnorm/BatchNormalization", 192)?);
        Ok(Campp::new(conv1, res, conv2, tdnn, blocks, None, dense))
    }
}

impl CamPlus {
    pub fn parse(bytes: &[u8]) -> Result<CamPlus> {
        let g = onnx::parse(bytes)?;
        let idx = g.nodes.iter().enumerate().map(|(i, n)| (n.name.clone(), i)).collect();
        Ok(CamPlus { net: Walk { g, idx }.plan()? })
    }

    /// Run the network on the card from now on, unless `NS_CV_CAMPP=host`; the log line says where it runs
    pub fn attach(&mut self, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<()> {
        if std::env::var("NS_CV_CAMPP").is_ok_and(|v| v == "host") {
            return Ok(());
        }
        let t = std::time::Instant::now();
        if self.net.attach_gpu(gpu)? {
            log(format!("{}: the speaker encoder runs on the card ({:.0} MiB of weights, {:.0} ms to load)", crate::ARCH, self.net.card_bytes() as f64 / (1u64 << 20) as f64,
                        t.elapsed().as_secs_f64() * 1e3));
        }
        Ok(())
    }

    pub fn on_gpu(&self) -> bool {
        self.net.on_gpu()
    }

    /// The 192-d embedding of a filter bank [frames, 80] (mean removed): on the card when it is there
    pub fn embed(&self, fbank: &[f32], frames: usize) -> Result<Vec<f32>> {
        self.net.embed_fbank(fbank, frames)
    }

    /// The same on the host (the reference path)
    pub fn embed_host(&self, fbank: &[f32], frames: usize) -> Result<Vec<f32>> {
        if frames < 4 || fbank.len() != frames * 80 {
            return Err(Error(format!("{} values are not {frames} frames of 80", fbank.len())));
        }
        self.net.embed_fbank_host(fbank, frames)
    }
}
