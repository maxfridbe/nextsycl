//! The flow-matching decoder of CosyVoice3 (`flow.pt`: CausalMaskedDiffWithDiT): speech tokens to a 24 kHz 80-band mel, in the voice of a
//! prompt.
//!
//! ```text
//!   tokens = [prompt's, source's]  -> embedding [6,561, 80] -> pre-lookahead (conv 80 -> 1,024 kernel 4 looking 3 ahead, leaky ReLU,
//!            conv 1,024 -> 80 kernel 3 causal, + the input) -> each row twice (25 -> 50 a second)            = mu [L, 80]
//!   speaker x-vector (192) -> L2-normalised -> Linear -> [80]                                                   = spk
//!   cond = [the prompt's mel, zeros]; noise z [L, 80]; 10 Euler steps over t = 1 - cos(pi/2 * i/10), guidance 0.7:
//!       v = DiT([x, cond, mu, spk]) (the unconditioned pass: [x, 0, 0, 0]);  x += dt ((1 + 0.7) v_c - 0.7 v_u)
//!   DiT: Linear 320 -> 1,024, two causal grouped convolutions (kernel 31, 16 groups, Mish) as a position embedding added back,
//!        22 blocks (adaLN-zero over the sinusoidal time embedding; 16 heads of 64 with interleaved rotary; GELU MLP 2x), a final adaLN, Linear -> 80
//!   the made mel is the rows after the prompt's
//! ```
//! Half matrices, float32 activations in the residual stream (the products read half copies). Both guidance passes run as one batch of 2.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{Dt, Nsd};

use crate::ops::{fp, hp, Lin, Ops};
use crate::pth;

pub const DIM: usize = 1024;
pub const DEPTH: usize = 22;
pub const HEADS: usize = 16;
pub const HEAD: usize = 64;
pub const MEL: usize = 80;
pub const STEPS: usize = 10;
/// the guidance strength (inference_cfg_rate)
pub const CFG: f32 = 0.7;

struct DBlock {
    ada: Lin,
    qkv: Lin,
    out: Lin,
    ff1: Lin,
    ff2: Lin,
}

pub struct Flow {
    /// the token embedding [6,561, 80] on the host (a row a token)
    embed: Vec<f32>,
    spk_w: Vec<f32>,
    spk_b: Vec<f32>,
    pl1_w: DevBuf,
    pl1_b: DevBuf,
    pl2_w: DevBuf,
    pl2_b: DevBuf,
    time0_w: Vec<f32>,
    time0_b: Vec<f32>,
    time2_w: Vec<f32>,
    time2_b: Vec<f32>,
    in_proj: Lin,
    conv1_w: DevBuf,
    conv1_b: DevBuf,
    conv2_w: DevBuf,
    conv2_b: DevBuf,
    blocks: Vec<DBlock>,
    norm_out: Lin,
    proj_out: Lin,
    inv_freq: DevBuf,
}

/// What a check reads back from a run
#[derive(Default)]
pub struct FlowTrace {
    /// the first evaluation's output [2, L, 80]: the conditioned and the unconditioned velocity
    pub v1: Vec<f32>,
    /// mu [L, 80]
    pub mu: Vec<f32>,
}

fn get<'a>(m: &'a std::collections::HashMap<String, pth::Tensor>, name: &str, len: usize) -> Result<&'a [f32]> {
    let t = m.get(name).ok_or_else(|| Error(format!("flow.pt has no tensor {name}")))?;
    if t.data.len() != len {
        return Err(Error(format!("flow.pt: {name} has {} values, expected {len}", t.data.len())));
    }
    Ok(&t.data)
}

fn up(ops: &Ops, v: &[f32]) -> Result<DevBuf> {
    DevBuf::from_f32(&ops.gpu, v).map_err(|e| Error(e.0))
}

/// A grouped convolution's weights [co, ci, k] reordered to [co, k, ci] (what the kernel reads a tap at a time)
fn reorder(w: &[f32], co: usize, ci: usize, k: usize) -> Vec<f32> {
    let mut o = vec![0f32; w.len()];
    for c in 0..co {
        for i in 0..ci {
            for j in 0..k {
                o[(c * k + j) * ci + i] = w[(c * ci + i) * k + j];
            }
        }
    }
    o
}

fn linear_host(w: &[f32], b: &[f32], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    (0..n).map(|o| b[o] + w[o * k..(o + 1) * k].iter().zip(x).map(|(a, b)| a * b).sum::<f32>()).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl Flow {
    pub fn load(ops: &Ops, path: &std::path::Path) -> Result<Flow> {
        let m = pth::load(path)?;
        let lin = |name: &str, n: usize, k: usize, half: bool| -> Result<Lin> {
            Lin::from_host(ops, get(&m, &format!("{name}.weight"), n * k)?, n, k, Some(get(&m, &format!("{name}.bias"), n)?), half)
        };
        let inv_freq = up(ops, get(&m, "decoder.estimator.rotary_embed.inv_freq", HEAD / 2)?)?;
        let est = "decoder.estimator";
        let mut blocks = Vec::new();
        for i in 0..DEPTH {
            let p = format!("{est}.transformer_blocks.{i}");
            // q, k, v as one matrix
            let (mut w, mut b) = (Vec::new(), Vec::new());
            for n in ["to_q", "to_k", "to_v"] {
                w.extend_from_slice(get(&m, &format!("{p}.attn.{n}.weight"), DIM * DIM)?);
                b.extend_from_slice(get(&m, &format!("{p}.attn.{n}.bias"), DIM)?);
            }
            blocks.push(DBlock {
                ada: lin(&format!("{p}.attn_norm.linear"), 6 * DIM, DIM, true)?,
                qkv: Lin::from_host(ops, &w, 3 * DIM, DIM, Some(&b), true)?,
                out: lin(&format!("{p}.attn.to_out.0"), DIM, DIM, true)?,
                ff1: lin(&format!("{p}.ff.ff.0.0"), 2 * DIM, DIM, true)?,
                ff2: lin(&format!("{p}.ff.ff.2"), DIM, 2 * DIM, true)?,
            });
        }
        let cp = format!("{est}.input_embed.conv_pos_embed");
        let cg = DIM / 16;
        Ok(Flow {
            embed: get(&m, "input_embedding.weight", 6561 * MEL)?.to_vec(),
            spk_w: get(&m, "spk_embed_affine_layer.weight", MEL * 192)?.to_vec(),
            spk_b: get(&m, "spk_embed_affine_layer.bias", MEL)?.to_vec(),
            pl1_w: up(ops, get(&m, "pre_lookahead_layer.conv1.weight", DIM * MEL * 4)?)?,
            pl1_b: up(ops, get(&m, "pre_lookahead_layer.conv1.bias", DIM)?)?,
            pl2_w: up(ops, get(&m, "pre_lookahead_layer.conv2.weight", MEL * DIM * 3)?)?,
            pl2_b: up(ops, get(&m, "pre_lookahead_layer.conv2.bias", MEL)?)?,
            time0_w: get(&m, &format!("{est}.time_embed.time_mlp.0.weight"), DIM * 256)?.to_vec(),
            time0_b: get(&m, &format!("{est}.time_embed.time_mlp.0.bias"), DIM)?.to_vec(),
            time2_w: get(&m, &format!("{est}.time_embed.time_mlp.2.weight"), DIM * DIM)?.to_vec(),
            time2_b: get(&m, &format!("{est}.time_embed.time_mlp.2.bias"), DIM)?.to_vec(),
            in_proj: lin(&format!("{est}.input_embed.proj"), DIM, 4 * MEL, true)?,
            conv1_w: up(ops, &reorder(get(&m, &format!("{cp}.conv1.0.weight"), DIM * cg * 31)?, DIM, cg, 31))?,
            conv1_b: up(ops, get(&m, &format!("{cp}.conv1.0.bias"), DIM)?)?,
            conv2_w: up(ops, &reorder(get(&m, &format!("{cp}.conv2.0.weight"), DIM * cg * 31)?, DIM, cg, 31))?,
            conv2_b: up(ops, get(&m, &format!("{cp}.conv2.0.bias"), DIM)?)?,
            blocks,
            norm_out: lin(&format!("{est}.norm_out.linear"), 2 * DIM, DIM, true)?,
            proj_out: lin(&format!("{est}.proj_out"), MEL, DIM, true)?,
            inv_freq,
        })
    }

    pub fn bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.ada.bytes() + b.qkv.bytes() + b.out.bytes() + b.ff1.bytes() + b.ff2.bytes()).sum::<usize>() + self.in_proj.bytes() + self.norm_out.bytes()
            + self.conv1_w.len * 2
    }

    /// The token embeddings [n, 80] on the host
    pub fn embed_tokens(&self, tokens: &[i32]) -> Vec<f32> {
        let mut o = Vec::with_capacity(tokens.len() * MEL);
        for t in tokens {
            let r = (*t).clamp(0, 6560) as usize;
            o.extend_from_slice(&self.embed[r * MEL..(r + 1) * MEL]);
        }
        o
    }

    /// spk_embed_affine_layer(normalize(x-vector)): [80]
    pub fn speaker(&self, xvec: &[f32]) -> Vec<f32> {
        let n = xvec.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        let x: Vec<f32> = xvec.iter().map(|v| v / n).collect();
        linear_host(&self.spk_w, &self.spk_b, &x, MEL, 192)
    }

    /// The sinusoidal time embedding through the time MLP, for each Euler step's t: [steps, 1,024]
    fn time_embeddings(&self, ts: &[f32]) -> Vec<f32> {
        let mut out = Vec::new();
        for t in ts {
            let half = 128;
            let k = (10000f32).ln() / (half as f32 - 1.0);
            let mut e = vec![0f32; 256];
            for i in 0..half {
                let a = 1000.0 * t * (-(i as f32) * k).exp();
                e[i] = a.sin();
                e[half + i] = a.cos();
            }
            let h: Vec<f32> = linear_host(&self.time0_w, &self.time0_b, &e, DIM, 256).into_iter().map(silu).collect();
            out.extend(linear_host(&self.time2_w, &self.time2_b, &h, DIM, DIM));
        }
        out
    }

    /// The made mel [80, tokens' rows] for the source tokens, in the prompt's voice. `emb`: the embeddings of [prompt tokens, source tokens]
    /// ([n, 80]), `prompt_feat` the prompt's mel [m1, 80], `spk` the projected speaker [80], `z` the starting noise [L, 80] (L = 2 n).
    /// Returns the device buffer [80, L - m1] and the frames it holds.
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, ops: &Ops, nsd: &Nsd, emb: &[f32], prompt_feat: &[f32], spk: &[f32], z: &[f32], steps: usize, mut trace: Option<&mut FlowTrace>) -> Result<(DevBuf, usize)> {
        let gpu = &ops.gpu;
        let e = |x: nextsycl_core::Error| Error(x.0);
        let n = emb.len() / MEL;
        let l = 2 * n;
        let m1 = prompt_feat.len() / MEL;
        if m1 >= l || z.len() != l * MEL {
            return Err(Error(format!("the flow: {n} tokens make {l} frames, the prompt has {m1}, the noise {} rows", z.len() / MEL)));
        }
        // pre-lookahead: channel-first [80, n]
        let mut cf = vec![0f32; MEL * n];
        for r in 0..n {
            for c in 0..MEL {
                cf[c * n + r] = emb[r * MEL + c];
            }
        }
        let x0 = DevBuf::from_f32(gpu, &cf).map_err(e)?;
        let hid = DevBuf::f32(gpu, DIM * n).map_err(e)?;
        ops.conv1d(x0.fp(), 1, MEL, n, &self.pl1_w, DIM, 4, Some(&self.pl1_b), 1, 1, 0, 3, hid.fp())?;
        ops.lrelu(hid.fp(), DIM * n, 0.01)?;
        let y = DevBuf::f32(gpu, MEL * n).map_err(e)?;
        ops.conv1d(hid.fp(), 1, DIM, n, &self.pl2_w, MEL, 3, Some(&self.pl2_b), 1, 1, 2, 0, y.fp())?;
        ops.add(y.fp(), x0.fp(), MEL * n)?;
        let yt = DevBuf::f32(gpu, MEL * n).map_err(e)?;
        ops.transpose(y.fp(), MEL, n, yt.fp())?;
        let mu = DevBuf::f32(gpu, l * MEL).map_err(e)?;
        ops.repeat2(yt.fp(), n, MEL, mu.fp())?;
        let mut cond = vec![0f32; l * MEL];
        cond[..m1 * MEL].copy_from_slice(prompt_feat);
        let cond = DevBuf::from_f32(gpu, &cond).map_err(e)?;
        let spk = DevBuf::from_f32(gpu, spk).map_err(e)?;
        let lat = DevBuf::from_f32(gpu, z).map_err(e)?;

        // the time schedule and what depends on it alone: each block's modulation at each step, and the final one
        let t_span: Vec<f32> = (0..=steps).map(|i| 1.0 - (i as f32 / steps as f32 * 0.5 * std::f32::consts::PI).cos()).collect();
        let temb = self.time_embeddings(&t_span[..steps]);
        let st: Vec<f32> = temb.iter().map(|v| silu(*v)).collect();
        let st_f = DevBuf::from_f32(gpu, &st).map_err(e)?;
        let st_h = DevBuf::new(gpu, st.len() * 2).map_err(e)?;
        ops.to_half(st_f.fp(), st_h.ptr(), st.len())?;
        let mods = DevBuf::f32(gpu, DEPTH * steps * 6 * DIM).map_err(e)?;
        for (i, b) in self.blocks.iter().enumerate() {
            b.ada.apply(nsd, st_h.ptr(), steps, fp(&mods, i * steps * 6 * DIM).cast(), Dt::F32)?;
        }
        let fin = DevBuf::f32(gpu, steps * 2 * DIM).map_err(e)?;
        self.norm_out.apply(nsd, st_h.ptr(), steps, fin.ptr(), Dt::F32)?;

        let rows = 2 * l;
        let inh = DevBuf::new(gpu, rows * 4 * MEL * 2).map_err(e)?;
        let xin = DevBuf::f32(gpu, rows * DIM).map_err(e)?;
        let c1 = DevBuf::f32(gpu, rows * DIM).map_err(e)?;
        let x = DevBuf::f32(gpu, rows * DIM).map_err(e)?;
        let hn = DevBuf::new(gpu, rows * DIM * 2).map_err(e)?;
        let qkv = DevBuf::new(gpu, rows * 3 * DIM * 2).map_err(e)?;
        let att = DevBuf::new(gpu, rows * DIM * 2).map_err(e)?;
        let o = DevBuf::f32(gpu, rows * DIM).map_err(e)?;
        let mid = DevBuf::new(gpu, rows * 2 * DIM * 2).map_err(e)?;
        let vel = DevBuf::f32(gpu, rows * MEL).map_err(e)?;
        for s in 0..steps {
            ops.dit_in(lat.fp(), cond.fp(), mu.fp(), spk.fp(), l, inh.ptr())?;
            self.in_proj.apply(nsd, inh.ptr(), rows, xin.ptr(), Dt::F32)?;
            // x = conv_pos(x) + x
            ops.gconv_mish(xin.fp(), 2, l, DIM, 16, 31, &self.conv1_w, &self.conv1_b, std::ptr::null(), c1.fp())?;
            ops.gconv_mish(c1.fp(), 2, l, DIM, 16, 31, &self.conv2_w, &self.conv2_b, xin.fp(), x.fp())?;
            for (i, b) in self.blocks.iter().enumerate() {
                let md = fp(&mods, (i * steps + s) * 6 * DIM);
                // shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp
                let at = |c: usize| md.wrapping_add(c * DIM) as *const f32;
                ops.ln_mod(x.fp(), rows, DIM, at(0), at(1), 1e-6, hn.ptr())?;
                b.qkv.apply(nsd, hn.ptr(), rows, qkv.ptr(), Dt::F16)?;
                // the checkpoint's rotary covers 64 channels of the 1,024 (F5-TTS's partial rotary on the whole row, before the heads are
                // split): the first head of q and of k turn, the others do not
                ops.rope_il(qkv.ptr(), 3 * DIM, rows, l, 1, HEAD, &self.inv_freq)?;
                ops.rope_il(hp(&qkv, DIM), 3 * DIM, rows, l, 1, HEAD, &self.inv_freq)?;
                nsd.attention_batch(qkv.ptr(), hp(&qkv, DIM) as *const _, hp(&qkv, 2 * DIM) as *const _, Dt::F16, 2, l, HEADS, HEAD, 3 * DIM, att.ptr(), Dt::F16).map_err(e)?;
                b.out.apply(nsd, att.ptr(), rows, o.ptr(), Dt::F32)?;
                nsd.gate_add(x.ptr(), Dt::F32, rows, DIM, o.ptr(), Dt::F32, std::ptr::null(), at(2) as *const _).map_err(e)?;
                ops.ln_mod(x.fp(), rows, DIM, at(3), at(4), 1e-6, hn.ptr())?;
                b.ff1.apply(nsd, hn.ptr(), rows, mid.ptr(), Dt::F16)?;
                nsd.gelu(mid.ptr(), Dt::F16, rows * 2 * DIM, true).map_err(e)?;
                b.ff2.apply(nsd, mid.ptr(), rows, o.ptr(), Dt::F32)?;
                nsd.gate_add(x.ptr(), Dt::F32, rows, DIM, o.ptr(), Dt::F32, std::ptr::null(), at(5) as *const _).map_err(e)?;
            }
            let fm = fp(&fin, s * 2 * DIM);
            ops.ln_mod(x.fp(), rows, DIM, fm.wrapping_add(DIM), fm, 1e-6, hn.ptr())?;
            self.proj_out.apply(nsd, hn.ptr(), rows, vel.ptr(), Dt::F32)?;
            if s == 0 {
                if let Some(t) = trace.as_deref_mut() {
                    gpu.sync().map_err(e)?;
                    t.v1 = vel.to_f32().map_err(e)?;
                    t.mu = mu.to_f32().map_err(e)?;
                }
            }
            ops.cfg_step(lat.fp(), vel.fp(), fp(&vel, l * MEL), l * MEL, 1.0 + CFG, t_span[s + 1] - t_span[s])?;
        }
        // the rows after the prompt's, channel-first
        let ls = l - m1;
        let mel = DevBuf::f32(gpu, MEL * ls).map_err(e)?;
        ops.transpose(fp(&lat, m1 * MEL), ls, MEL, mel.fp())?;
        gpu.sync().map_err(e)?;
        Ok((mel, ls))
    }
}
