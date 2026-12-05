//! Mistral-Large-4's geometry (`mistral-large4.*` metadata) and its tensors by role, checked against a file's shapes.
//! A split GGUF keeps the metadata (and the first tensors) in shard 1: `Gguf::open` on it follows the split metadata to
//! the others. The per-layer arrays (`attention.rope_pattern`, `attention.indexer.types`, `attention.kv_source_map`)
//! say which layers rotate, which own a DSA indexer and which read another layer's latent cache (llama.cpp's
//! src/models/mistral-large4.cpp checks them the same way).

use nextsycl_gguf::{GType, Gguf};

use crate::{Error, ModelResult as Result};

#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    pub n_embd: u64,
    pub n_vocab: u64,
    pub n_layer: u64,
    /// the first layers with a dense feed-forward, the rest MoE
    pub n_dense: u64,
    pub n_head: u64,
    /// a query head's width (`attention.key_length_mla`: nope + rope on a rotating layer, all nope on a NoPE layer)
    /// and a value head's (`attention.value_length_mla`)
    pub q_head: u64,
    pub v_head: u64,
    /// the latent's rank and the rotated part of a rotating layer's key / query
    pub kv_lora: u64,
    pub n_rot: u64,
    pub rope_base: f64,
    /// YaRN: 1 / rope.scaling.factor, the original context, the ramp's betas (none: 1 and no ramp)
    pub freq_scale: f64,
    pub yarn: bool,
    pub n_ctx_orig: u64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub yarn_log_mul: f64,
    pub rms_eps: f64,
    /// the indexer's LayerNorms (attention.layer_norm_epsilon)
    pub norm_eps: f64,
    pub n_ff: u64,
    pub n_expert: u64,
    pub n_expert_used: u64,
    pub n_ff_expert: u64,
    pub n_shared: u64,
    pub expert_scale: f32,
    pub expert_norm: bool,
    /// 1 = softmax over the router's logits (the only one read)
    pub gating: u64,
    /// the DSA lightning indexer: heads, head width, keys a query keeps
    pub idx_heads: u64,
    pub idx_dim: u64,
    pub idx_topk: u64,
    /// per layer: owns an indexer (else reuses the last full one's selection), rotates, reads layer kv_src[l]'s cache
    pub idx_full: Vec<bool>,
    pub rope: Vec<bool>,
    pub kv_src: Vec<usize>,
    /// final_logit_softcapping (0: none)
    pub softcap: f32,
}

impl Geometry {
    pub fn from_gguf(g: &Gguf) -> Result<Geometry> {
        if g.architecture() != "mistral-large4" {
            return Err(Error(format!("architecture {}: mistral-large4 expected", g.architecture())));
        }
        let u = |k: &str| g.arch_meta(k).and_then(|v| v.as_u64()).ok_or_else(|| Error(format!("mistral-large4.{k}: missing")));
        let f = |k: &str| g.arch_meta(k).and_then(|v| v.as_f64()).ok_or_else(|| Error(format!("mistral-large4.{k}: missing")));
        let fo = |k: &str, d: f64| g.arch_meta(k).and_then(|v| v.as_f64()).unwrap_or(d);
        let n_vocab = g.tensor("token_embd.weight").map(|t| t.shape[0]).ok_or_else(|| Error("token_embd.weight: missing".into()))?;
        let n_layer = u("block_count")?;
        let nl = n_layer as usize;
        // a per-layer array, or one value for every layer, or `d` when the key is absent
        let arr = |k: &str, d: u64| -> Result<Vec<u64>> {
            match g.arch_meta(k) {
                Some(v) => match v.as_array() {
                    Some(a) if a.len() == nl => Ok(a.iter().map(|x| x.as_u64().unwrap_or(0)).collect()),
                    Some(a) => Err(Error(format!("mistral-large4.{k}: {} entries for {nl} layers", a.len()))),
                    None => Ok(vec![v.as_u64().unwrap_or(d); nl]),
                },
                None => Ok(vec![d; nl]),
            }
        };
        let yarn = g.arch_meta("rope.scaling.type").and_then(|v| v.as_str()) == Some("yarn");
        let factor = fo("rope.scaling.factor", 1.0);
        let geo = Geometry {
            n_embd: u("embedding_length")?,
            n_vocab,
            n_layer,
            n_dense: u("leading_dense_block_count")?,
            n_head: u("attention.head_count")?,
            q_head: u("attention.key_length_mla")?,
            v_head: u("attention.value_length_mla")?,
            kv_lora: u("attention.kv_lora_rank")?,
            n_rot: u("rope.dimension_count")?,
            rope_base: f("rope.freq_base")?,
            freq_scale: if factor > 0.0 { 1.0 / factor } else { 1.0 },
            yarn,
            n_ctx_orig: g.arch_meta("rope.scaling.original_context_length").and_then(|v| v.as_u64()).unwrap_or(0),
            beta_fast: fo("rope.scaling.yarn_beta_fast", 32.0),
            beta_slow: fo("rope.scaling.yarn_beta_slow", 1.0),
            yarn_log_mul: fo("rope.scaling.yarn_log_multiplier", 0.0),
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            norm_eps: f("attention.layer_norm_epsilon")?,
            n_ff: u("feed_forward_length")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_ff_expert: u("expert_feed_forward_length")?,
            n_shared: u("expert_shared_count")?,
            expert_scale: fo("expert_weights_scale", 1.0) as f32,
            expert_norm: g.arch_meta("expert_weights_norm").map(|v| v.as_u64() == Some(1)).unwrap_or(false),
            gating: u("expert_gating_func")?,
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            idx_topk: u("attention.indexer.top_k")?,
            idx_full: arr("attention.indexer.types", 1)?.into_iter().map(|v| v != 0).collect(),
            rope: arr("attention.rope_pattern", 1)?.into_iter().map(|v| v != 0).collect(),
            kv_src: match g.arch_meta("attention.kv_source_map") {
                Some(_) => arr("attention.kv_source_map", 0)?.into_iter().map(|v| v as usize).collect(),
                None => (0..nl).collect(),
            },
            softcap: fo("final_logit_softcapping", 0.0) as f32,
        };
        geo.validate()?;
        Ok(geo)
    }

    /// The layout's rules, as llama.cpp's loader has them, and what this engine's kernels take
    pub fn validate(&self) -> Result<()> {
        let bad = |m: String| Err(Error(format!("mistral-large4: {m}")));
        if self.gating != 1 {
            return bad(format!("expert_gating_func {}: only softmax (1) is read", self.gating));
        }
        if !self.n_rot.is_multiple_of(2) || self.n_rot > self.q_head || self.n_rot > self.idx_dim {
            return bad(format!("a rotated part of {} in heads of {} and indexer heads of {}", self.n_rot, self.q_head, self.idx_dim));
        }
        if self.n_expert_used == 0 || self.n_expert_used > self.n_expert || self.n_expert_used > 64 {
            return bad(format!("{} of {} experts used", self.n_expert_used, self.n_expert));
        }
        if self.n_shared != 1 {
            return bad(format!("{} shared experts: one is read", self.n_shared));
        }
        if self.idx_full.first() != Some(&true) {
            return bad("the first layer must have a full indexer".into());
        }
        if self.kv_lora + self.n_rot > 1024 || self.kv_lora > 1024 || self.idx_heads > 64 || self.idx_heads * self.idx_dim > 8192 || !self.idx_dim.is_multiple_of(32) {
            return bad(format!("latent {} + {}, indexer {} x {}: past what the kernels take (1024; 64 heads, 8192 a row)", self.kv_lora, self.n_rot, self.idx_heads, self.idx_dim));
        }
        for l in 0..self.n_layer as usize {
            let s = self.kv_src[l];
            if s > l || !self.has_kv(s) || self.rope[s] != self.rope[l] {
                return bad(format!("invalid KV source layer {s} for layer {l}"));
            }
        }
        Ok(())
    }

    /// Whether layer `l` writes a latent cache of its own (else it reads layer kv_src[l]'s)
    pub fn has_kv(&self, l: usize) -> bool {
        self.kv_src.get(l) == Some(&l)
    }

    /// The rotated part of layer `l`'s queries and keys (0 on a NoPE layer)
    pub fn rot(&self, l: usize) -> u64 {
        if self.rope[l] {
            self.n_rot
        } else {
            0
        }
    }

    /// The width of a cached position of layer `l`'s latent cache: the normed latent and the rotated key part
    pub fn cache_row(&self, l: usize) -> u64 {
        self.kv_lora + self.rot(l)
    }

    /// The tensors one block has, with the shape each must have (ggml order: the row length first)
    pub fn layer_tensors(&self, l: u64) -> Vec<(String, Vec<u64>)> {
        let li = l as usize;
        let (e, h) = (self.n_embd, self.n_head);
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let b = |s: &str| format!("blk.{l}.{s}.bias");
        let rot = self.rot(li);
        let nope = self.q_head - rot;
        let mut t = vec![
            (n("attn_norm"), vec![e]),
            (n("ffn_norm"), vec![e]),
            (n("attn_q"), vec![e, h * self.q_head]),
            (n("attn_k_b"), vec![nope, self.kv_lora, h]),
            (n("attn_v_b"), vec![self.kv_lora, self.v_head, h]),
            (n("attn_output"), vec![h * self.v_head, e]),
            (n("attn_ssmax"), vec![h]),
            (b("attn_ssmax"), vec![h]),
        ];
        if self.has_kv(li) {
            t.extend([(n("attn_kv_a_mqa"), vec![e, self.kv_lora + rot]), (n("attn_kv_a_norm"), vec![self.kv_lora])]);
        }
        if self.idx_full[li] {
            let (ih, id) = (self.idx_heads, self.idx_dim);
            t.extend([
                (n("indexer.q_norm"), vec![e]),
                (b("indexer.q_norm"), vec![e]),
                (n("indexer.attn_q_b"), vec![e, ih * id]),
                (n("indexer.attn_k"), vec![e, id]),
                (n("indexer.k_norm"), vec![id]),
                (b("indexer.k_norm"), vec![id]),
                (n("indexer.proj"), vec![e, ih]),
                (n("indexer.ssmax"), vec![ih]),
                (b("indexer.ssmax"), vec![ih]),
            ]);
        }
        if l < self.n_dense {
            t.extend([(n("ffn_gate"), vec![e, self.n_ff]), (n("ffn_up"), vec![e, self.n_ff]), (n("ffn_down"), vec![self.n_ff, e])]);
        } else {
            let (x, fe, fs) = (self.n_expert, self.n_ff_expert, self.n_ff_expert * self.n_shared);
            t.extend([
                (n("ffn_gate_inp"), vec![e, x]),
                (n("ffn_gate_exps"), vec![e, fe, x]),
                (n("ffn_up_exps"), vec![e, fe, x]),
                (n("ffn_down_exps"), vec![fe, e, x]),
                (n("ffn_gate_shexp"), vec![e, fs]),
                (n("ffn_up_shexp"), vec![e, fs]),
                (n("ffn_down_shexp"), vec![fs, e]),
            ]);
        }
        t
    }

    /// Every tensor checked against the file: present, the shape, and a type the engine has a kernel for
    pub fn check(&self, g: &Gguf) -> Result<()> {
        let mut all = vec![("token_embd.weight".to_string(), vec![self.n_embd, self.n_vocab]), ("output_norm.weight".into(), vec![self.n_embd]),
                           ("output.weight".into(), vec![self.n_embd, self.n_vocab])];
        if self.n_rot > 0 && g.tensor("rope_freqs.weight").is_some() {
            all.push(("rope_freqs.weight".into(), vec![self.n_rot / 2]));
        }
        for l in 0..self.n_layer {
            all.extend(self.layer_tensors(l));
        }
        check_list(g, &all)
    }
}

/// YaRN's correction dims (ggml_rope_yarn_corr_dims): the first and last pair the ramp mixes over
pub fn yarn_corr_dims(n_dims: u64, n_ctx_orig: u64, base: f64, beta_fast: f64, beta_slow: f64) -> (f32, f32) {
    let dim = |n_rot: f32| n_dims as f32 * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * (base as f32).ln());
    let start = dim(beta_fast as f32).floor();
    let end = dim(beta_slow as f32).ceil();
    (start.max(0.0), end.min(n_dims as f32 - 1.0))
}

/// The magnitude the RoPE kernels multiply cos and sin by: llama.cpp's yarn_attn_factor for this model (mscale over
/// mscale_all_dims when yarn_log_multiplier is set, then divided by ggml's own 1 + 0.1 ln(factor)), which ggml's rope
/// multiplies by that 1 + 0.1 ln(factor) again - so with yarn_log_multiplier 1 the product is 1: YaRN without magnitude
/// scaling, as the model's llama.cpp graph says
pub fn yarn_mscale(g: &Geometry) -> f32 {
    if !g.yarn || g.freq_scale >= 1.0 {
        return 1.0;
    }
    let factor = (1.0 / g.freq_scale) as f32;
    let ms = |s: f32, m: f32| if s <= 1.0 { 1.0 } else { 0.1 * m * s.ln() + 1.0 };
    let mut attn = if g.yarn_log_mul != 0.0 { ms(factor, 1.0) / ms(factor, g.yarn_log_mul as f32) } else { ms(factor, 1.0) };
    attn *= 1.0 / (1.0 + 0.1 * factor.ln());
    attn * (1.0 + 0.1 * (1.0 / g.freq_scale as f32).ln())
}

/// The tensors named, against the file
pub fn check_list(g: &Gguf, all: &[(String, Vec<u64>)]) -> Result<()> {
    for (name, dims) in all {
        let t = g.tensor(name).ok_or_else(|| Error(format!("{name}: missing")))?;
        // the reader's shapes are outermost first, ggml's (these) innermost first
        let have: Vec<u64> = t.shape.iter().rev().copied().collect();
        if &have != dims {
            return Err(Error(format!("{name}: shape {have:?}, {dims:?} expected")));
        }
        if !SUPPORTED.contains(&t.ty) {
            return Err(Error(format!("{name}: type {} has no kernel yet", t.ty.name())));
        }
    }
    Ok(())
}

/// The row types unsloth's UD-IQ1_M uses (the test prints them by role): routed experts gate / up IQ1_S (64 layers) or
/// IQ2_XXS (7), down IQ2_XS (64) or IQ3_XXS (7); attention q / output and the indexer's q Q6_K; kv_a, k_b, v_b, the
/// indexer's k, the shared experts and the dense FFN Q8_0; embeddings and head Q6_K; norms, routers, the indexer's
/// head weights, the SSMax scales and the RoPE factors F32. The others are types the shared kernels take, for other
/// quantizations of the model
pub const SUPPORTED: &[GType] = &[GType::F32, GType::Q4K, GType::Q5K, GType::Q6K, GType::Q8_0, GType::IQ1S, GType::IQ1M, GType::IQ2XXS, GType::IQ2XS, GType::IQ2S,
                                  GType::IQ3XXS, GType::IQ3S, GType::IQ4NL, GType::IQ4XS];

#[cfg(test)]
mod tests {
    use super::*;

    /// ggml's corr dims for this model's YaRN (64 rotated, 512 original, base 1e4, betas 32 / 1): pairs 3 to 16, and
    /// the RoPE magnitude 1 (llama.cpp: "YaRN is used without magnitude scaling")
    #[test]
    fn yarn_matches_ggml() {
        assert_eq!(yarn_corr_dims(64, 512, 10000.0, 32.0, 1.0), (3.0, 16.0));
        let g = Geometry {
            n_embd: 0, n_vocab: 0, n_layer: 0, n_dense: 0, n_head: 0, q_head: 0, v_head: 0, kv_lora: 0, n_rot: 64, rope_base: 1e4,
            freq_scale: 1.0 / 2048.0, yarn: true, n_ctx_orig: 512, beta_fast: 32.0, beta_slow: 1.0, yarn_log_mul: 1.0, rms_eps: 0.0, norm_eps: 0.0,
            n_ff: 0, n_expert: 0, n_expert_used: 0, n_ff_expert: 0, n_shared: 1, expert_scale: 1.0, expert_norm: true, gating: 1, idx_heads: 0,
            idx_dim: 0, idx_topk: 0, idx_full: vec![], rope: vec![], kv_src: vec![], softcap: 0.0,
        };
        assert!((yarn_mscale(&g) - 1.0).abs() < 1e-6, "{}", yarn_mscale(&g));
        // without the log multiplier: ggml's magnitude 1 + 0.1 ln(2048) survives
        let h = Geometry { yarn_log_mul: 0.0, ..g };
        assert!((yarn_mscale(&h) - (1.0 + 0.1 * 2048f32.ln())).abs() < 1e-5);
    }

    /// The real file, when NS_ML4_FILE names its first shard (the others beside it)
    #[test]
    fn the_file_matches_the_description() {
        let Ok(p) = std::env::var("NS_ML4_FILE") else { return };
        let g = Gguf::open(std::path::Path::new(&p)).unwrap();
        let geo = Geometry::from_gguf(&g).unwrap();
        assert_eq!((geo.n_layer, geo.n_embd, geo.n_expert, geo.n_expert_used, geo.n_dense), (72, 6144, 128, 4, 1));
        assert_eq!(geo.idx_full.iter().filter(|x| **x).count(), 44);
        assert_eq!(geo.rope.iter().filter(|x| !**x).count(), 18);
        assert_eq!((0..72).filter(|l| !geo.has_kv(*l)).count(), 9);
        let mut roles: std::collections::BTreeMap<String, std::collections::BTreeMap<&str, u32>> = Default::default();
        for l in 0..geo.n_layer {
            for (name, _) in geo.layer_tensors(l) {
                let role = name.replacen(&format!("blk.{l}."), "blk.N.", 1);
                if let Some(t) = g.tensor(&name) {
                    *roles.entry(role).or_default().entry(t.ty.name()).or_default() += 1;
                }
            }
        }
        for (role, types) in &roles {
            eprintln!("{role:32} {types:?}");
        }
        geo.check(&g).unwrap();
    }
}
