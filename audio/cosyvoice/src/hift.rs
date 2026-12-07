//! The HiFT vocoder of CosyVoice3 (`hift.pt`: CausalHiFTGenerator): a 24 kHz 80-band mel to speech, all causal convolutions.
//!
//! ```text
//!   mel [80, T] -> F0 predictor: conv 80 -> 512 (kernel 4, looking 3 ahead), ELU, four conv 512 (kernel 3, causal) with ELU, |linear| -> F0 [T]
//!   F0 -> the harmonic source (front.rs, 480 samples a frame) -> its 16-point STFT [18, 120 T + 1]
//!   conv_pre 80 -> 512 (kernel 5, looking 4 ahead);  three stages (nearest upsample 8, 5, 3 then a causal conv to 256, 128, 64):
//!        x += ResBlock(source_down(STFT));  x = mean of the three ResBlocks (kernels 3, 7, 11; dilations 1, 3, 5; Snake) of x
//!   conv_post 64 -> 18 (kernel 7): log magnitude + phase of a 16-point STFT -> inverse STFT -> +-0.99
//! ```
//! Float32 on the card. The weights are weight-normalised in the checkpoint; the product is made once at load.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;

use crate::front;
use crate::ops::{fp, Ops};
use crate::pth;

const BASE: usize = 512;
const UP: [usize; 3] = [8, 5, 3];
const UP_K: [usize; 3] = [16, 11, 7];
const RES_K: [usize; 3] = [3, 7, 11];
const SRC_K: [usize; 3] = [7, 7, 11];
const SRC_DOWN: [(usize, usize); 3] = [(30, 15), (6, 3), (1, 1)];
const DIL: [usize; 3] = [1, 3, 5];
const LIMIT: f32 = 0.99;

struct Conv {
    w: DevBuf,
    b: DevBuf,
}

struct Res {
    c1: Vec<Conv>,
    c2: Vec<Conv>,
    a1: Vec<DevBuf>,
    a2: Vec<DevBuf>,
    k: usize,
    ch: usize,
}

pub struct Hift {
    f0_in: Conv,
    f0_mid: Vec<Conv>,
    f0_w: DevBuf,
    f0_b: f32,
    conv_pre: Conv,
    ups: Vec<Conv>,
    source_downs: Vec<Conv>,
    source_res: Vec<Res>,
    res: Vec<Res>,
    conv_post: Conv,
    /// the source merge layer
    pub lin: Vec<f32>,
    pub lin_b: f32,
}

/// What a check reads back
#[derive(Default)]
pub struct HiftTrace {
    pub f0: Vec<f32>,
    pub src: Vec<f32>,
}

fn get<'a>(m: &'a std::collections::HashMap<String, pth::Tensor>, name: &str) -> Result<&'a pth::Tensor> {
    m.get(name).ok_or_else(|| Error(format!("hift.pt has no tensor {name}")))
}

/// A (weight-normalised) convolution's weight and bias: `name` is the module's key
fn conv(ops: &Ops, m: &std::collections::HashMap<String, pth::Tensor>, name: &str, ci: usize, co: usize, k: usize) -> Result<Conv> {
    let w: Vec<f32> = match m.get(&format!("{name}.weight")) {
        Some(t) => t.data.clone(),
        None => {
            let g = get(m, &format!("{name}.parametrizations.weight.original0"))?;
            let v = get(m, &format!("{name}.parametrizations.weight.original1"))?;
            let per = ci * k;
            if v.data.len() != co * per || g.data.len() != co {
                return Err(Error(format!("hift.pt: {name} is {:?}, expected [{co}, {ci}, {k}]", v.shape)));
            }
            let mut w = v.data.clone();
            for o in 0..co {
                let n = w[o * per..(o + 1) * per].iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt() as f32;
                let s = g.data[o] / n;
                for x in &mut w[o * per..(o + 1) * per] {
                    *x *= s;
                }
            }
            w
        }
    };
    if w.len() != co * ci * k {
        return Err(Error(format!("hift.pt: {name} has {} weights, expected {}", w.len(), co * ci * k)));
    }
    let b = get(m, &format!("{name}.bias"))?;
    Ok(Conv { w: DevBuf::from_f32(&ops.gpu, &w)?, b: DevBuf::from_f32(&ops.gpu, &b.data)? })
}

fn res(ops: &Ops, m: &std::collections::HashMap<String, pth::Tensor>, name: &str, ch: usize, k: usize) -> Result<Res> {
    let (mut c1, mut c2, mut a1, mut a2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..3 {
        c1.push(conv(ops, m, &format!("{name}.convs1.{i}"), ch, ch, k)?);
        c2.push(conv(ops, m, &format!("{name}.convs2.{i}"), ch, ch, k)?);
        a1.push(DevBuf::from_f32(&ops.gpu, &get(m, &format!("{name}.activations1.{i}.alpha"))?.data)?);
        a2.push(DevBuf::from_f32(&ops.gpu, &get(m, &format!("{name}.activations2.{i}.alpha"))?.data)?);
    }
    Ok(Res { c1, c2, a1, a2, k, ch })
}

impl Hift {
    pub fn load(ops: &Ops, path: &std::path::Path) -> Result<Hift> {
        let m = pth::load(path)?;
        let f0_in = conv(ops, &m, "f0_predictor.condnet.0", 80, BASE, 4)?;
        let mut f0_mid = Vec::new();
        for i in [2, 4, 6, 8] {
            f0_mid.push(conv(ops, &m, &format!("f0_predictor.condnet.{i}"), BASE, BASE, 3)?);
        }
        let cw = get(&m, "f0_predictor.classifier.weight")?;
        let cb = get(&m, "f0_predictor.classifier.bias")?;
        let mut ups = Vec::new();
        let mut source_downs = Vec::new();
        let mut source_res = Vec::new();
        let mut resb = Vec::new();
        for i in 0..3 {
            let (cin, cout) = (BASE >> i, BASE >> (i + 1));
            ups.push(conv(ops, &m, &format!("ups.{i}"), cin, cout, UP_K[i])?);
            source_downs.push(conv(ops, &m, &format!("source_downs.{i}"), 18, cout, SRC_DOWN[i].0)?);
            source_res.push(res(ops, &m, &format!("source_resblocks.{i}"), cout, SRC_K[i])?);
            for (j, k) in RES_K.iter().enumerate() {
                resb.push(res(ops, &m, &format!("resblocks.{}", i * 3 + j), cout, *k)?);
            }
        }
        let lw = get(&m, "m_source.l_linear.weight")?;
        Ok(Hift {
            f0_in,
            f0_mid,
            f0_w: DevBuf::from_f32(&ops.gpu, &cw.data)?,
            f0_b: cb.data[0],
            conv_pre: conv(ops, &m, "conv_pre", 80, BASE, 5)?,
            ups,
            source_downs,
            source_res,
            res: resb,
            conv_post: conv(ops, &m, "conv_post", BASE >> 3, 18, 7)?,
            lin: lw.data.clone(),
            lin_b: get(&m, "m_source.l_linear.bias")?.data[0],
        })
    }

    pub fn bytes(&self) -> usize {
        let c = |c: &Conv| c.w.floats() * 4;
        let r = |r: &Res| r.c1.iter().chain(&r.c2).map(c).sum::<usize>();
        c(&self.f0_in) + self.f0_mid.iter().map(c).sum::<usize>() + c(&self.conv_pre) + self.ups.iter().map(c).sum::<usize>() + self.source_downs.iter().map(c).sum::<usize>()
            + self.source_res.iter().map(r).sum::<usize>() + self.res.iter().map(r).sum::<usize>() + c(&self.conv_post)
    }

    /// The F0 per mel frame [T] for a mel [80, T] on the card
    pub fn f0(&self, ops: &Ops, mel: &DevBuf, t: usize) -> Result<DevBuf> {
        let g = &ops.gpu;
        let a = DevBuf::f32(g, BASE * t)?;
        let b = DevBuf::f32(g, BASE * t)?;
        ops.conv1d(mel.fp(), 1, 80, t, &self.f0_in.w, BASE, 4, Some(&self.f0_in.b), 1, 1, 0, 3, a.fp())?;
        ops.elu(a.fp(), BASE * t)?;
        let (mut src, mut dst) = (&a, &b);
        for c in &self.f0_mid {
            ops.conv1d(src.fp(), 1, BASE, t, &c.w, BASE, 3, Some(&c.b), 1, 1, 2, 0, dst.fp())?;
            ops.elu(dst.fp(), BASE * t)?;
            std::mem::swap(&mut src, &mut dst);
        }
        let f0 = DevBuf::f32(g, t)?;
        ops.f0_head(src.fp(), BASE, t, &self.f0_w, self.f0_b, f0.fp())?;
        Ok(f0)
    }

    /// A ResBlock of `x` [c, l] into `out` (x unchanged): Snake, a dilated causal convolution, Snake, a causal convolution, added back, three times
    fn resblock(&self, ops: &Ops, r: &Res, x: &DevBuf, l: usize, out: &DevBuf, tmp: &[DevBuf; 3]) -> Result<()> {
        let n = r.ch * l;
        let mut cur: &DevBuf = x;
        for (i, &d) in DIL.iter().enumerate() {
            let b = if i == 2 { out } else if i == 0 { &tmp[1] } else { &tmp[2] };
            let a = &tmp[0];
            ops.snake(cur.fp(), r.ch, l, &r.a1[i], a.fp())?;
            ops.conv1d(a.fp(), 1, r.ch, l, &r.c1[i].w, r.ch, r.k, Some(&r.c1[i].b), 1, d, (r.k - 1) * d, 0, b.fp())?;
            ops.snake(b.fp(), r.ch, l, &r.a2[i], a.fp())?;
            ops.conv1d(a.fp(), 1, r.ch, l, &r.c2[i].w, r.ch, r.k, Some(&r.c2[i].b), 1, 1, r.k - 1, 0, b.fp())?;
            ops.add(b.fp(), cur.fp(), n)?;
            cur = b;
        }
        Ok(())
    }

    /// Speech for a mel [80, t] on the card: `noise(n, k)` is the source's uniform buffer. Returns the 24 kHz samples.
    pub fn run(&self, ops: &Ops, mel: &DevBuf, t: usize, noise: &(dyn Fn(usize, usize) -> f32 + Sync), trace: Option<&mut HiftTrace>) -> Result<Vec<f32>> {
        let g = &ops.gpu;
        let f0d = self.f0(ops, mel, t)?;
        g.sync()?;
        let f0 = f0d.to_f32()?;
        let src = front::source(&f0, &self.lin, self.lin_b, noise);
        let (stft, frames) = front::stft16(&src);
        if let Some(tr) = trace {
            tr.f0 = f0;
            tr.src = src;
        }
        let s = DevBuf::from_f32(g, &stft)?;
        let mut x = DevBuf::f32(g, BASE * t)?;
        ops.conv1d(mel.fp(), 1, 80, t, &self.conv_pre.w, BASE, 5, Some(&self.conv_pre.b), 1, 1, 0, 4, x.fp())?;
        let mut l = t;
        for i in 0..3 {
            let (cin, cout) = (BASE >> i, BASE >> (i + 1));
            let lu = l * UP[i];
            let u = DevBuf::f32(g, cin * lu)?;
            ops.lrelu_up(x.fp(), cin, l, UP[i], 0.1, u.fp())?;
            let y = DevBuf::f32(g, cout * (lu + 1))?;
            ops.conv1d(u.fp(), 1, cin, lu, &self.ups[i].w, cout, UP_K[i], Some(&self.ups[i].b), 1, 1, UP_K[i] - 1, 0, y.fp())?;
            let (y, ly) = if i == 2 {
                let z = DevBuf::f32(g, cout * (lu + 1))?;
                ops.reflect_front(y.fp(), cout, lu, z.fp())?;
                (z, lu + 1)
            } else {
                (y, lu)
            };
            // the source's side
            let (kd, sd) = SRC_DOWN[i];
            let si = DevBuf::f32(g, cout * ly)?;
            ops.conv1d(s.fp(), 1, 18, frames, &self.source_downs[i].w, cout, kd, Some(&self.source_downs[i].b), sd, 1, sd - 1, 0, si.fp())?;
            let tmp = [DevBuf::f32(g, cout * ly)?, DevBuf::f32(g, cout * ly)?, DevBuf::f32(g, cout * ly)?];
            let sr = DevBuf::f32(g, cout * ly)?;
            self.resblock(ops, &self.source_res[i], &si, ly, &sr, &tmp)?;
            ops.add(y.fp(), sr.fp(), cout * ly)?;
            let o: Vec<DevBuf> = (0..3).map(|_| DevBuf::f32(g, cout * ly)).collect::<std::result::Result<_, _>>()?;
            for (j, oj) in o.iter().enumerate() {
                self.resblock(ops, &self.res[i * 3 + j], &y, ly, oj, &tmp)?;
            }
            let nx = DevBuf::f32(g, cout * ly)?;
            ops.avg3(o[0].fp(), o[1].fp(), o[2].fp(), cout * ly, nx.fp())?;
            x = nx;
            l = ly;
        }
        ops.lrelu(x.fp(), (BASE >> 3) * l, 0.01)?;
        let post = DevBuf::f32(g, 18 * l)?;
        ops.conv1d(x.fp(), 1, BASE >> 3, l, &self.conv_post.w, 18, 7, Some(&self.conv_post.b), 1, 1, 6, 0, post.fp())?;
        let out = DevBuf::f32(g, 4 * (l - 1))?;
        ops.istft16(post.fp(), l, LIMIT, out.fp())?;
        g.sync()?;
        let _ = fp(&out, 0);
        out.to_f32()
    }
}
