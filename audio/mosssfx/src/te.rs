//! The text encoder: Qwen3-1.7B (transformers' Qwen3ForCausalLM, its 28 layers; the head is not used), whose final
//! normed hidden state of the prompt is the DiT's context (Qwen3TextEncoder: `hidden_states[-1]`). The pipeline pads the
//! prompt to 512 tokens with an attention mask and zeroes the rows past it; attention is causal and the padding is on
//! the right, so the valid rows are the prompt's alone - the engine encodes the prompt's tokens only.
//!
//! The checkpoint's bfloat16 matrices on the card as they are (or converted to half: NS_MSFX_TE_DT); the residual stream
//! float32, the products reading their type and accumulating in float32 (those into the residual written float32), RMS
//! norms (eps 1e-6) in float32. Rotary positions as transformers'
//! default (theta 1e6, the two halves of each head), applied with the per-head q / k norms in one pass.

use std::path::PathBuf;
use std::sync::Arc;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use serde_json::Value;

use crate::nn::{bf, f32_bytes, read_f32, upload, Lin, Scratch, Shards};

pub const HD: usize = 128;
const EPS: f32 = 1e-6;

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub inter: usize,
    pub vocab: usize,
    pub theta: f64,
}

impl Config {
    pub fn parse(text: &str) -> Result<Config> {
        let v: Value = serde_json::from_str(text).map_err(|e| Error(format!("the text encoder's config: {e}")))?;
        let n = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or_else(|| Error(format!("the text encoder's config: no {k}")));
        if v["head_dim"].as_u64().is_some_and(|d| d as usize != HD) {
            return Err(Error(format!("the text encoder's config: head_dim {} (128 expected)", v["head_dim"])));
        }
        Ok(Config { hidden: n("hidden_size")?, layers: n("num_hidden_layers")?, heads: n("num_attention_heads")?, kv_heads: n("num_key_value_heads")?,
                    inter: n("intermediate_size")?, vocab: n("vocab_size")?, theta: v["rope_theta"].as_f64().unwrap_or(1_000_000.0) })
    }
}

struct Layer {
    ln1: DevBuf,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    qn: DevBuf,
    kn: DevBuf,
    ln2: DevBuf,
    /// gate and up side by side [2I, H]
    gu: Lin,
    down: Lin,
}

pub struct TextEncoder {
    pub cfg: Config,
    pub dt: Dt,
    /// the token embeddings, bfloat16 bits [vocab, hidden] (on the host: a row a token)
    emb: Vec<u16>,
    layers: Vec<Layer>,
    norm: DevBuf,
    pub bytes: u64,
}

fn lin_dt(w: &Shards, gpu: &Arc<Gpu>, names: &[String], dt: Dt, count: &mut u64) -> Result<Lin> {
    let mut all = Vec::new();
    let (mut n, mut k) = (0, 0);
    for name in names {
        let shape = w.shape(name)?;
        n += shape[0] as usize;
        k = shape[1] as usize;
        all.extend(w.bytes(name, dt)?);
    }
    Ok(Lin { w: upload(gpu, &all, count)?, b: None, n, k, dt, scale: None, group: 0 })
}

fn float(w: &Shards, gpu: &Arc<Gpu>, name: &str, count: &mut u64) -> Result<DevBuf> {
    upload(gpu, f32_bytes(&w.f32(name)?), count)
}

impl TextEncoder {
    /// `dt`: the matrices' and products' type (bfloat16: the checkpoint's own; half: converted, finer products)
    pub fn load(paths: &[PathBuf], cfg: Config, dt: Dt, gpu: &Arc<Gpu>) -> Result<TextEncoder> {
        let w = Shards::open(paths)?;
        let mut count = 0u64;
        let e = "model.embed_tokens.weight";
        if w.shape(e)? != [cfg.vocab as u64, cfg.hidden as u64] {
            return Err(Error(format!("the text encoder's {e} is {:?}, not [{}, {}]", w.shape(e)?, cfg.vocab, cfg.hidden)));
        }
        let emb = w.bytes(e, Dt::BF16)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("model.layers.{i}");
            let one = |s: &str| vec![format!("{p}.{s}.weight")];
            let l = Layer {
                ln1: float(&w, gpu, &format!("{p}.input_layernorm.weight"), &mut count)?,
                q: lin_dt(&w, gpu, &one("self_attn.q_proj"), dt, &mut count)?,
                k: lin_dt(&w, gpu, &one("self_attn.k_proj"), dt, &mut count)?,
                v: lin_dt(&w, gpu, &one("self_attn.v_proj"), dt, &mut count)?,
                o: lin_dt(&w, gpu, &one("self_attn.o_proj"), dt, &mut count)?,
                qn: float(&w, gpu, &format!("{p}.self_attn.q_norm.weight"), &mut count)?,
                kn: float(&w, gpu, &format!("{p}.self_attn.k_norm.weight"), &mut count)?,
                ln2: float(&w, gpu, &format!("{p}.post_attention_layernorm.weight"), &mut count)?,
                gu: lin_dt(&w, gpu, &[format!("{p}.mlp.gate_proj.weight"), format!("{p}.mlp.up_proj.weight")], dt, &mut count)?,
                down: lin_dt(&w, gpu, &one("mlp.down_proj"), dt, &mut count)?,
            };
            if l.q.n != cfg.heads * HD || l.k.n != cfg.kv_heads * HD || l.gu.n != 2 * cfg.inter || l.q.k != cfg.hidden {
                return Err(Error(format!("the text encoder's layer {i}: q {}x{}, k {}, gate+up {} (config: {} heads, {} kv heads, {} wide)", l.q.n, l.q.k, l.k.n,
                                         l.gu.n, cfg.heads, cfg.kv_heads, cfg.inter)));
            }
            layers.push(l);
        }
        let norm = float(&w, gpu, "model.norm.weight", &mut count)?;
        Ok(TextEncoder { cfg, dt, emb, layers, norm, bytes: count })
    }

    /// The rotary table (cos, sin) for positions [0, n) of a head of 128: transformers' default rotary
    /// (inv_freq = theta^(-2i / 128) in float32, the angle position x inv_freq in float32)
    pub fn rope_table(&self, n: usize) -> Vec<f32> {
        let half = HD / 2;
        let inv: Vec<f32> = (0..half).map(|i| (1.0 / self.cfg.theta.powf(2.0 * i as f64 / HD as f64)) as f32).collect();
        let mut cs = Vec::with_capacity(n * HD);
        for p in 0..n {
            for f in &inv {
                let a = (p as f32) * f;
                cs.push(a.cos());
                cs.push(a.sin());
            }
        }
        cs
    }

    /// The final normed hidden state of `ids` (causal, positions from 0): float32 [n, hidden] on the host
    pub fn encode(&self, nsd: &Nsd, s: &mut Scratch, ids: &[u32]) -> Result<Vec<f32>> {
        let (m, c) = (ids.len(), self.cfg.hidden);
        if m == 0 {
            return Ok(Vec::new());
        }
        let g = nsd.gpu.clone();
        let mut x0 = Vec::with_capacity(m * c);
        for &t in ids {
            let t = t as usize;
            if t >= self.cfg.vocab {
                return Err(Error(format!("token {t} past the vocabulary ({})", self.cfg.vocab)));
            }
            x0.extend(self.emb[t * c..(t + 1) * c].iter().map(|b| bf(*b)));
        }
        let x = s.put(&g, "te_x", &x0)?;
        let cs = s.put(&g, "te_cs", &self.rope_table(m))?;
        let (hq, hkv, inter) = (self.cfg.heads, self.cfg.kv_heads, self.cfg.inter);
        let (qw, kw) = (hq * HD, hkv * HD);
        let (dt, e) = (self.dt, crate::nn::size_of(self.dt));
        let h = s.get(&g, "te_h", m * c * e)?;
        let q = s.get(&g, "te_q", m * qw * e)?;
        let k = s.get(&g, "te_k", m * kw * e)?;
        let v = s.get(&g, "te_v", m * kw * e)?;
        let o = s.get(&g, "te_o", m * qw * e)?;
        // the products into the residual stream write float32 (a Qwen3's residual leaves half's range)
        let y = s.get(&g, "te_y", m * c * 4)?;
        let gu = s.get(&g, "te_gu", m * inter * 2 * e)?;
        let ff = s.get(&g, "te_ff", m * inter * e)?;
        for l in &self.layers {
            nsd.rms_norm_mod(x, Dt::F32, m, c, l.ln1.ptr(), EPS, none(), none(), none(), h, dt)?;
            l.q.run(nsd, h, m, q, dt)?;
            l.k.run(nsd, h, m, k, dt)?;
            l.v.run(nsd, h, m, v, dt)?;
            nsd.rms_rope(q, dt, m, hq, HD, qw, l.qn.ptr(), EPS, cs, HD)?;
            nsd.rms_rope(k, dt, m, hkv, HD, kw, l.kn.ptr(), EPS, cs, HD)?;
            nsd.attention_causal(q, k, v, dt, m, hq, hkv, HD, qw, kw, o)?;
            l.o.run(nsd, o, m, y, Dt::F32)?;
            nsd.gate_add(x, Dt::F32, m, c, y, Dt::F32, none(), none())?;
            nsd.rms_norm_mod(x, Dt::F32, m, c, l.ln2.ptr(), EPS, none(), none(), none(), h, dt)?;
            l.gu.run(nsd, h, m, gu, dt)?;
            nsd.swiglu(gu, dt, m, inter, ff, dt)?;
            l.down.run(nsd, ff, m, y, Dt::F32)?;
            nsd.gate_add(x, Dt::F32, m, c, y, Dt::F32, none(), none())?;
        }
        let out = s.get(&g, "te_out", m * c * 4)?;
        nsd.rms_norm_mod(x, Dt::F32, m, c, self.norm.ptr(), EPS, none(), none(), none(), out, Dt::F32)?;
        let out = read_f32(s.buf("te_out"), m * c)?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err(Error(format!("the text encoder's output is not finite in {} (a value past the range of its products' type: load with te-dtype bf16)",
                                     if self.dt == Dt::F16 { "half" } else { "bfloat16" })));
        }
        Ok(out)
    }
}
