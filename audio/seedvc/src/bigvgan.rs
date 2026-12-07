//! The vocoder: NVIDIA BigVGAN v2 (bigvgan_v2_44khz_128band_512x), the 128-band mel to 44.1 kHz speech. Seven-tap input convolution to 1,536
//! channels; six upsampling stages (strides 8, 4, 2, 2, 2, 2: 512 samples a frame) each a transposed convolution then three AMP blocks
//! (kernels 3, 7, 11, dilations 1, 3, 5: each pass an anti-aliased SnakeBeta, a dilated convolution, another SnakeBeta, a plain
//! convolution, and the input added back) averaged; a last SnakeBeta and a seven-tap convolution to one channel, clamped to [-1, 1].
//! Float32 throughout, the weight normalisations folded at load. A frame's worth of audio at the stage that makes it needs the whole mel
//! at once (no tiling): a 30 s clip is 2,580 frames and about 1 GiB of buffers at the widest stages.

use std::path::Path;

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;

use crate::dit::Src;
use crate::ops::{weight_norm, Ops};

const RATES: [usize; 6] = [8, 4, 2, 2, 2, 2];
const KERNELS: [usize; 6] = [16, 8, 4, 4, 4, 4];
const RES_KERNELS: [usize; 3] = [3, 7, 11];
const DILATIONS: [usize; 3] = [1, 3, 5];
const BASE: usize = 1536;
const MELS: usize = 128;

struct Cv {
    w: DevBuf,
    b: Option<DevBuf>,
    ci: usize,
    co: usize,
    k: usize,
}

struct Act {
    a: DevBuf,
    b: DevBuf,
}

struct Res {
    c1: Vec<Cv>,
    c2: Vec<Cv>,
    act: Vec<Act>,
    k: usize,
}

struct Stage {
    up: Cv,
    u: usize,
    res: Vec<Res>,
}

pub struct BigVgan {
    pre: Cv,
    stages: Vec<Stage>,
    post_act: Act,
    post: Cv,
    up: DevBuf,
    down: DevBuf,
}

fn act(ops: &Ops, s: &Src, name: &str, c: usize) -> Result<Act> {
    Ok(Act { a: s.dev(ops, &format!("{name}.act.alpha"), c)?, b: s.dev(ops, &format!("{name}.act.beta"), c)? })
}

impl BigVgan {
    pub fn load(ops: &Ops, path: &Path) -> Result<BigVgan> {
        let s = Src::open(path, "conv_pre.bias", &["generator."])?;
        let pre = {
            let g = s.f("conv_pre.weight_g", BASE)?;
            let v = s.f("conv_pre.weight_v", BASE * MELS * 7)?;
            Cv { w: DevBuf::from_f32(&ops.gpu, &weight_norm(&g, &v, BASE)).map_err(|e| Error(e.0))?, b: Some(s.dev(ops, "conv_pre.bias", BASE)?), ci: MELS, co: BASE, k: 7 }
        };
        let mut stages = Vec::new();
        for i in 0..6 {
            let (ci, co) = (BASE >> i, BASE >> (i + 1));
            let g = s.f(&format!("ups.{i}.0.weight_g"), ci)?;
            let v = s.f(&format!("ups.{i}.0.weight_v"), ci * co * KERNELS[i])?;
            let up = Cv { w: DevBuf::from_f32(&ops.gpu, &weight_norm(&g, &v, ci)).map_err(|e| Error(e.0))?, b: Some(s.dev(ops, &format!("ups.{i}.0.bias"), co)?), ci, co, k: KERNELS[i] };
            let mut res = Vec::new();
            for (j, k) in RES_KERNELS.iter().enumerate() {
                let r = format!("resblocks.{}", i * 3 + j);
                let (mut c1, mut c2, mut acts) = (Vec::new(), Vec::new(), Vec::new());
                for m in 0..3 {
                    for (set, list) in [("convs1", &mut c1), ("convs2", &mut c2)] {
                        let n = format!("{r}.{set}.{m}");
                        let g = s.f(&format!("{n}.weight_g"), co)?;
                        let v = s.f(&format!("{n}.weight_v"), co * co * k)?;
                        list.push(Cv { w: DevBuf::from_f32(&ops.gpu, &weight_norm(&g, &v, co)).map_err(|e| Error(e.0))?, b: Some(s.dev(ops, &format!("{n}.bias"), co)?), ci: co, co, k: *k });
                    }
                }
                for a in 0..6 {
                    acts.push(act(ops, &s, &format!("{r}.activations.{a}"), co)?);
                }
                res.push(Res { c1, c2, act: acts, k: *k });
            }
            stages.push(Stage { up, u: RATES[i], res });
        }
        let last = BASE >> 6;
        let post = {
            let g = s.f("conv_post.weight_g", 1)?;
            let v = s.f("conv_post.weight_v", last * 7)?;
            Cv { w: DevBuf::from_f32(&ops.gpu, &weight_norm(&g, &v, 1)).map_err(|e| Error(e.0))?, b: None, ci: last, co: 1, k: 7 }
        };
        Ok(BigVgan {
            pre,
            stages,
            post_act: act(ops, &s, "activation_post", last)?,
            post,
            up: s.dev(ops, "resblocks.0.activations.0.upsample.filter", 12)?,
            down: s.dev(ops, "resblocks.0.activations.0.downsample.lowpass.filter", 12)?,
        })
    }

    pub fn bytes(&self) -> usize {
        let c = |c: &Cv| c.w.len + c.b.as_ref().map_or(0, |b| b.len);
        c(&self.pre) + c(&self.post) + self.stages.iter().map(|s| c(&s.up) + s.res.iter().map(|r| r.c1.iter().chain(&r.c2).map(c).sum::<usize>()).sum::<usize>()).sum::<usize>()
    }

    /// The speech [frames * 512] for a mel [128, frames] (channel-first, on the card)
    pub fn run(&self, ops: &Ops, mel: &DevBuf, frames: usize) -> Result<Vec<f32>> {
        let gpu = &ops.gpu;
        let e = |x: nextsycl_core::Error| Error(x.0);
        let mut l = frames;
        let mut x = DevBuf::f32(gpu, BASE * l).map_err(e)?;
        ops.conv1d(mel.fp(), 1, MELS, l, &self.pre.w, BASE, 7, self.pre.b.as_ref(), 1, 1, 3, 3, x.fp())?;
        for st in &self.stages {
            let (ci, co) = (st.up.ci, st.up.co);
            let l2 = l * st.u;
            let y = DevBuf::f32(gpu, co * l2).map_err(e)?;
            ops.conv_t1d(x.fp(), 1, ci, l, &st.up.w, co, st.up.k, st.up.b.as_ref(), st.u, (st.up.k - st.u) / 2, y.fp())?;
            gpu.sync().map_err(e)?;
            drop(x);
            x = y;
            l = l2;
            let n = co * l;
            let (t1, t2) = (DevBuf::f32(gpu, n).map_err(e)?, DevBuf::f32(gpu, n).map_err(e)?);
            let mut outs = Vec::new();
            for r in &st.res {
                let acc = DevBuf::f32(gpu, n).map_err(e)?;
                for (m, &d) in DILATIONS.iter().enumerate() {
                    let src = if m == 0 { &x } else { &acc };
                    let (a1, a2) = (&r.act[2 * m], &r.act[2 * m + 1]);
                    ops.aa_snake(src.fp(), 1, co, l, &a1.a, &a1.b, &self.up, &self.down, t1.fp())?;
                    let pad = (r.k * d - d) / 2;
                    ops.conv1d(t1.fp(), 1, co, l, &r.c1[m].w, co, r.k, r.c1[m].b.as_ref(), 1, d, pad, pad, t2.fp())?;
                    ops.aa_snake(t2.fp(), 1, co, l, &a2.a, &a2.b, &self.up, &self.down, t1.fp())?;
                    let pad = (r.k - 1) / 2;
                    ops.conv1d(t1.fp(), 1, co, l, &r.c2[m].w, co, r.k, r.c2[m].b.as_ref(), 1, 1, pad, pad, t2.fp())?;
                    ops.add(t2.fp(), src.fp(), n)?;
                    acc.copy_within(0, &t2, 0, n * 4).map_err(e)?;
                }
                outs.push(acc);
            }
            let nx = DevBuf::f32(gpu, n).map_err(e)?;
            ops.avg3(outs[0].fp(), outs[1].fp(), outs[2].fp(), n, nx.fp())?;
            gpu.sync().map_err(e)?;
            drop((x, t1, t2, outs));
            x = nx;
        }
        let c = self.post.ci;
        let t1 = DevBuf::f32(gpu, c * l).map_err(e)?;
        ops.aa_snake(x.fp(), 1, c, l, &self.post_act.a, &self.post_act.b, &self.up, &self.down, t1.fp())?;
        let out = DevBuf::f32(gpu, l).map_err(e)?;
        ops.conv1d(t1.fp(), 1, c, l, &self.post.w, 1, 7, None, 1, 1, 3, 3, out.fp())?;
        gpu.sync().map_err(e)?;
        let mut wav = out.to_f32().map_err(e)?;
        wav.iter_mut().for_each(|v| *v = v.clamp(-1.0, 1.0));
        Ok(wav)
    }
}
