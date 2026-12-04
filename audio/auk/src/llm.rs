//! The text encoder: the Qwen2.5-Omni 3B Thinker's language model (36 layers of 2,048, 16 heads over 2 key/value heads of
//! 128, qkv biases, RMS norm, rotary positions of theta 1e6, SwiGLU of 11,008), run over the prompt in one pass. The
//! flow transformer reads not its last layer but all of them: each layer's output (the last one normed) is layer-normed
//! without an affine, weighted by softmax(layer_weights) and summed, times layer_scale (CFMEdit.encode_text).
//!
//! Plain 1-D rotary positions stand in for the Thinker's multimodal ones: a prompt of text and audio only has one
//! position stream (the three are equal), so the sections read the same angles.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{none, Dt};

use crate::ops::{hp, Lin, Ops, Shards};

pub const HIDDEN: usize = 2048;
const HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HD: usize = 128;
const FFN: usize = 11008;
const THETA: f64 = 1_000_000.0;
const EPS: f32 = 1e-6;
const P: &str = "thinker.model.";
const QKV: usize = (HEADS + 2 * KV_HEADS) * HD;

struct Layer {
    ln1: DevBuf,
    qkv: Lin,
    o: Lin,
    ln2: DevBuf,
    gate_up: Lin,
    down: Lin,
}

pub struct Llm {
    layers: Vec<Layer>,
    norm: DevBuf,
    pub bytes: u64,
}

/// The weights of the layers' sum: softmax(layer_weights) x layer_scale
pub fn fusion_weights(layer_weights: &[f32], scale: f32) -> Vec<f32> {
    let m = layer_weights.iter().copied().fold(f32::MIN, f32::max);
    let e: Vec<f32> = layer_weights.iter().map(|w| (w - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s * scale).collect()
}

/// Rotary angles (cos, sin) per position and pair: [rows, d / 2, 2]
pub fn rope_table(rows: usize, d: usize, theta: f64) -> Vec<f32> {
    let half = d / 2;
    let mut cs = vec![0f32; rows * half * 2];
    for r in 0..rows {
        for j in 0..half {
            let a = r as f64 * theta.powf(-(2.0 * j as f64) / d as f64);
            cs[(r * half + j) * 2] = a.cos() as f32;
            cs[(r * half + j) * 2 + 1] = a.sin() as f32;
        }
    }
    cs
}

impl Llm {
    pub fn load(ops: &Ops, f: &Shards, log: &mut dyn FnMut(String)) -> Result<Llm> {
        let n_layer = (0..).take_while(|l| f.has(&format!("{P}layers.{l}.mlp.down_proj.weight"))).count();
        if n_layer == 0 {
            return Err(Error("the Thinker has no language model (thinker.model.layers.*)".into()));
        }
        let mut layers = Vec::new();
        let mut bytes = 0u64;
        for l in 0..n_layer {
            let lp = |n: &str| format!("{P}layers.{l}.{n}");
            let (q, k, v) = (lp("self_attn.q_proj"), lp("self_attn.k_proj"), lp("self_attn.v_proj"));
            let (qw, kw, vw) = (format!("{q}.weight"), format!("{k}.weight"), format!("{v}.weight"));
            let (qb, kb, vb) = (format!("{q}.bias"), format!("{k}.bias"), format!("{v}.bias"));
            let qkv = f.half_mat(ops, &[(&qw, None), (&kw, None), (&vw, None)], Some(&[(&qb, None), (&kb, None), (&vb, None)]))?;
            let o = f.half_mat(ops, &[(&lp("self_attn.o_proj.weight"), None)], None)?;
            let (g, u) = (lp("mlp.gate_proj.weight"), lp("mlp.up_proj.weight"));
            let gate_up = f.half_mat(ops, &[(&g, None), (&u, None)], None)?;
            let down = f.half_mat(ops, &[(&lp("mlp.down_proj.weight"), None)], None)?;
            bytes += (qkv.bytes() + o.bytes() + gate_up.bytes() + down.bytes()) as u64;
            layers.push(Layer {
                ln1: f.dev_f32(ops, &lp("input_layernorm.weight"))?,
                qkv,
                o,
                ln2: f.dev_f32(ops, &lp("post_attention_layernorm.weight"))?,
                gate_up,
                down,
            });
            if l % 12 == 11 {
                log(format!("the text encoder: {} of {n_layer} layers", l + 1));
            }
        }
        let norm = f.dev_f32(ops, &format!("{P}norm.weight"))?;
        ops.gpu.sync()?;
        Ok(Llm { layers, norm, bytes })
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Prompt rows [l, 2048] (float32) -> the fused text rows [l, 2048] float32 on the card, and the host copies of the
    /// hidden states after each layer in `taps` (1-based; the last is the normed output)
    pub fn encode(&self, ops: &Ops, x_in: &DevBuf, l: usize, fusion: &[f32], taps: &[usize]) -> Result<(DevBuf, Vec<Vec<f32>>)> {
        let (g, nsd) = (&ops.gpu, &ops.nsd);
        if fusion.len() != self.layers.len() {
            return Err(Error(format!("{} fusion weights for {} layers", fusion.len(), self.layers.len())));
        }
        let x = DevBuf::f32(g, l * HIDDEN)?;
        x.copy_within(0, x_in, 0, l * HIDDEN * 4)?;
        let xn = DevBuf::new(g, l * HIDDEN * 2)?;
        let qkv = DevBuf::new(g, l * QKV * 2)?;
        let att = DevBuf::new(g, l * HEADS * HD * 2)?;
        let mid = DevBuf::new(g, l * 2 * FFN * 2)?;
        let act = DevBuf::new(g, l * FFN * 2)?;
        let tmp = DevBuf::f32(g, l * HIDDEN)?;
        let acc = DevBuf::f32(g, l * HIDDEN)?;
        let normed = DevBuf::f32(g, l * HIDDEN)?;
        let cs = DevBuf::from_f32(g, &rope_table(l, HD, THETA))?;
        let mut kept = Vec::new();
        let n = self.layers.len();
        for (i, y) in self.layers.iter().enumerate() {
            nsd.rms_norm_mod(x.ptr(), Dt::F32, l, HIDDEN, y.ln1.ptr(), EPS, none(), none(), none(), xn.ptr(), Dt::F16)?;
            nsd.linear(xn.ptr(), Dt::F16, l, HIDDEN, y.qkv.w.ptr(), QKV, y.qkv.bias(), qkv.ptr(), Dt::F16)?;
            nsd.rope(qkv.ptr(), Dt::F16, l, HEADS, HD, QKV, cs.ptr(), HD)?;
            nsd.rope(hp(&qkv, HEADS * HD), Dt::F16, l, KV_HEADS, HD, QKV, cs.ptr(), HD)?;
            nsd.attention_causal(qkv.ptr(), hp(&qkv, HEADS * HD), hp(&qkv, (HEADS + KV_HEADS) * HD), Dt::F16, l, HEADS, KV_HEADS, HD, QKV, QKV, att.ptr())?;
            nsd.linear(att.ptr(), Dt::F16, l, HEADS * HD, y.o.w.ptr(), HIDDEN, std::ptr::null(), tmp.ptr(), Dt::F32)?;
            ops.add(x.fp(), tmp.fp(), l * HIDDEN)?;
            nsd.rms_norm_mod(x.ptr(), Dt::F32, l, HIDDEN, y.ln2.ptr(), EPS, none(), none(), none(), xn.ptr(), Dt::F16)?;
            nsd.linear(xn.ptr(), Dt::F16, l, HIDDEN, y.gate_up.w.ptr(), 2 * FFN, std::ptr::null(), mid.ptr(), Dt::F16)?;
            nsd.swiglu(mid.ptr(), Dt::F16, l, FFN, act.ptr(), Dt::F16)?;
            nsd.linear(act.ptr(), Dt::F16, l, FFN, y.down.w.ptr(), HIDDEN, std::ptr::null(), tmp.ptr(), Dt::F32)?;
            ops.add(x.fp(), tmp.fp(), l * HIDDEN)?;
            // the layer's output, the last one normed, layer-normed and summed with its weight
            let src = if i + 1 == n {
                nsd.rms_norm_mod(x.ptr(), Dt::F32, l, HIDDEN, self.norm.ptr(), EPS, none(), none(), none(), normed.ptr(), Dt::F32)?;
                &normed
            } else {
                &x
            };
            ops.ln_acc(src.ptr(), false, l, HIDDEN, fusion[i], 1e-5, acc.fp(), i == 0)?;
            if taps.contains(&(i + 1)) {
                g.sync()?;
                kept.push(src.to_f32()?);
            }
            // a long prompt queues a lot: keep the queue short
            if i % 6 == 5 {
                g.sync()?;
            }
        }
        g.sync()?;
        Ok((acc, kept))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fusion_weights_are_a_softmax_times_the_scale() {
        let w = fusion_weights(&[0.0, 0.0, 0.0, 0.0], 2.0);
        assert!(w.iter().all(|v| (*v - 0.5).abs() < 1e-6));
        let w = fusion_weights(&[1.0, 2.0], 1.0);
        assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-6 && w[1] > w[0]);
    }

    #[test]
    fn rope_table_position_zero_is_identity_and_the_first_pair_turns_one_radian() {
        let cs = rope_table(3, 128, 1e6);
        assert_eq!(&cs[..2], &[1.0, 0.0]);
        // pair 0 has frequency 1: position 1 is cos 1, sin 1
        let p = 64 * 2;
        assert!((cs[p] - 1f32.cos()).abs() < 1e-6 && (cs[p + 1] - 1f32.sin()).abs() < 1e-6);
    }
}
