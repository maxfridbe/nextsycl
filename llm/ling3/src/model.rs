//! Ling-3.1-flash's geometry (`bailingmoe3.*` metadata) and its tensors by role, checked against a file's shapes.
//! A split GGUF keeps the metadata (and the first tensors) in shard 1: `Gguf::open` on it follows the split metadata to
//! the others. The file's `block_count` counts the MTP block (`nextn_predict_layers`, the last block); the trunk is
//! the blocks before it.

use nextsycl_gguf::{GType, Gguf};

use crate::{Error, ModelResult as Result};

#[derive(Clone, Debug, PartialEq)]
pub struct Geometry {
    pub n_embd: u64,
    pub n_vocab: u64,
    /// the trunk's layers (block_count less the MTP blocks)
    pub n_layer: u64,
    /// the MTP blocks after the trunk (1: block n_layer)
    pub n_nextn: u64,
    /// the first layers with a dense feed-forward, the rest MoE
    pub n_dense: u64,
    pub n_head: u64,
    /// per block (MTP included): 0 = Kimi Delta Attention, 1 = gated MLA
    pub kv_heads: Vec<u64>,
    /// KDA: the head width and the short convolution's taps, the decay gate's floor
    pub kda_dim: u64,
    pub conv: u64,
    pub kda_low: f64,
    /// MLA: the query and latent ranks, the rotated part of a key, a query's / key's and a value's width per head
    pub q_lora: u64,
    pub kv_lora: u64,
    pub n_rot: u64,
    pub key_mla: u64,
    pub value_mla: u64,
    pub rope_base: f64,
    pub rms_eps: f64,
    pub n_ff: u64,
    pub n_expert: u64,
    pub n_expert_used: u64,
    /// group-limited routing: the experts in `n_group` groups, a token's picks from the best `n_group_used` (a group's
    /// score is its best two biased probabilities)
    pub n_group: u64,
    pub n_group_used: u64,
    pub n_ff_expert: u64,
    pub n_ff_shared: u64,
    pub expert_scale: f32,
    pub expert_norm: bool,
    /// 2 = sigmoid; the router adds `exp_probs_b` to pick, not to weigh
    pub gating: u64,
    /// per block: the SwiGLU limit of the routed and of the shared experts (0: none)
    pub clamp_exp: Vec<f32>,
    pub clamp_shexp: Vec<f32>,
}

impl Geometry {
    pub fn from_gguf(g: &Gguf) -> Result<Geometry> {
        if g.architecture() != "bailingmoe3" {
            return Err(Error(format!("architecture {}: bailingmoe3 expected", g.architecture())));
        }
        let u = |k: &str| g.arch_meta(k).and_then(|v| v.as_u64()).ok_or_else(|| Error(format!("bailingmoe3.{k}: missing")));
        let f = |k: &str| g.arch_meta(k).and_then(|v| v.as_f64()).ok_or_else(|| Error(format!("bailingmoe3.{k}: missing")));
        let n_vocab = g.tensor("token_embd.weight").map(|t| t.shape[0]).ok_or_else(|| Error("token_embd.weight: missing".into()))?;
        let blocks = u("block_count")?;
        let n_nextn = g.arch_meta("nextn_predict_layers").and_then(|v| v.as_u64()).unwrap_or(0);
        let arr = |k: &str| -> Result<Vec<f64>> {
            match g.arch_meta(k) {
                Some(v) => match v.as_array() {
                    Some(a) => Ok(a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect()),
                    None => Ok(vec![v.as_f64().unwrap_or(0.0); blocks as usize]),
                },
                None => Ok(vec![0.0; blocks as usize]),
            }
        };
        let kv_heads: Vec<u64> = arr("attention.head_count_kv")?.into_iter().map(|v| v as u64).collect();
        if kv_heads.len() != blocks as usize {
            return Err(Error(format!("bailingmoe3.attention.head_count_kv: {} entries for {blocks} blocks", kv_heads.len())));
        }
        let geo = Geometry {
            n_embd: u("embedding_length")?,
            n_vocab,
            n_layer: blocks - n_nextn,
            n_nextn,
            n_dense: u("leading_dense_block_count")?,
            n_head: u("attention.head_count")?,
            kv_heads,
            kda_dim: u("kda.head_dim")?,
            conv: u("ssm.conv_kernel")?,
            kda_low: f("kda.gate_lower_bound")?,
            q_lora: u("attention.q_lora_rank")?,
            kv_lora: u("attention.kv_lora_rank")?,
            n_rot: u("rope.dimension_count")?,
            key_mla: u("attention.key_length_mla")?,
            value_mla: u("attention.value_length_mla")?,
            rope_base: f("rope.freq_base")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?,
            n_ff: u("feed_forward_length")?,
            n_expert: u("expert_count")?,
            n_expert_used: u("expert_used_count")?,
            n_group: g.arch_meta("expert_group_count").and_then(|v| v.as_u64()).unwrap_or(1),
            n_group_used: g.arch_meta("expert_group_used_count").and_then(|v| v.as_u64()).unwrap_or(1),
            n_ff_expert: u("expert_feed_forward_length")?,
            n_ff_shared: u("expert_shared_feed_forward_length")?,
            expert_scale: f("expert_weights_scale")? as f32,
            expert_norm: g.arch_meta("expert_weights_norm").map(|v| v.as_u64() == Some(1)).unwrap_or(false),
            gating: u("expert_gating_func")?,
            clamp_exp: arr("swiglu_clamp_exp")?.into_iter().map(|v| v as f32).collect(),
            clamp_shexp: arr("swiglu_clamp_shexp")?.into_iter().map(|v| v as f32).collect(),
        };
        if geo.gating != 2 {
            return Err(Error(format!("bailingmoe3.expert_gating_func {}: only sigmoid (2) is read", geo.gating)));
        }
        if geo.n_group > 1 && (!geo.n_expert.is_multiple_of(geo.n_group) || geo.n_group_used == 0 || geo.n_group_used > geo.n_group) {
            return Err(Error(format!("bailingmoe3: {} experts in {} groups, {} used", geo.n_expert, geo.n_group, geo.n_group_used)));
        }
        Ok(geo)
    }

    /// Whether block `l` is a gated MLA layer (else Kimi Delta Attention)
    pub fn is_mla(&self, l: u64) -> bool {
        self.kv_heads.get(l as usize).is_some_and(|v| *v > 0)
    }

    /// The KDA width (heads x head width)
    pub fn kda_width(&self) -> u64 {
        self.n_head * self.kda_dim
    }

    /// The width of a cached MLA position: the normed latent and the rotated key part
    pub fn mla_row(&self) -> u64 {
        self.kv_lora + self.n_rot
    }

    /// The tensors one block has, with the shape each must have (ggml order: the row length first)
    pub fn layer_tensors(&self, l: u64) -> Vec<(String, Vec<u64>)> {
        let (e, h) = (self.n_embd, self.n_head);
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let mut t = vec![(n("attn_norm"), vec![e]), (n("ffn_norm"), vec![e])];
        if self.is_mla(l) {
            let nope = self.key_mla - self.n_rot;
            t.extend([
                (n("attn_q_a"), vec![e, self.q_lora]),
                (n("attn_q_a_norm"), vec![self.q_lora]),
                (n("attn_q_b"), vec![self.q_lora, h * self.key_mla]),
                (n("attn_kv_a_mqa"), vec![e, self.kv_lora + self.n_rot]),
                (n("attn_kv_a_norm"), vec![self.kv_lora]),
                (n("attn_k_b"), vec![nope, self.kv_lora, h]),
                (n("attn_v_b"), vec![self.kv_lora, self.value_mla, h]),
                (n("attn_gate"), vec![e, h]),
                (n("attn_output"), vec![h * self.value_mla, e]),
            ]);
        } else {
            let d = self.kda_width();
            t.extend([
                (n("attn_q"), vec![e, d]),
                (n("attn_k"), vec![e, d]),
                (n("attn_v"), vec![e, d]),
                (n("ssm_conv1d_q"), vec![self.conv, 1, d]),
                (n("ssm_conv1d_k"), vec![self.conv, 1, d]),
                (n("ssm_conv1d_v"), vec![self.conv, 1, d]),
                (n("ssm_f_a"), vec![e, d]),
                (n("ssm_beta"), vec![e, h]),
                (format!("blk.{l}.ssm_a"), vec![1, h]),
                (format!("blk.{l}.ssm_dt.bias"), vec![d]),
                (n("ssm_g_a"), vec![e, d]),
                (n("ssm_norm"), vec![self.kda_dim]),
                (n("attn_output"), vec![d, e]),
            ]);
        }
        if l < self.n_dense {
            t.extend([(n("ffn_gate"), vec![e, self.n_ff]), (n("ffn_up"), vec![e, self.n_ff]), (n("ffn_down"), vec![self.n_ff, e])]);
        } else {
            let (x, fe, fs) = (self.n_expert, self.n_ff_expert, self.n_ff_shared);
            t.extend([
                (n("ffn_gate_inp"), vec![e, x]),
                (format!("blk.{l}.exp_probs_b.bias"), vec![x]),
                (n("ffn_gate_exps"), vec![e, fe, x]),
                (n("ffn_up_exps"), vec![e, fe, x]),
                (n("ffn_down_exps"), vec![fe, e, x]),
                (n("ffn_gate_shexp"), vec![e, fs]),
                (n("ffn_up_shexp"), vec![e, fs]),
                (n("ffn_down_shexp"), vec![fs, e]),
            ]);
        }
        if l >= self.n_layer {
            t.extend([(n("nextn.eh_proj"), vec![2 * e, e]), (n("nextn.enorm"), vec![e]), (n("nextn.hnorm"), vec![e]), (n("nextn.shared_head_norm"), vec![e])]);
        }
        t
    }

    /// Every tensor of the trunk checked against the file: present, the shape, and a type the engine has a kernel for
    /// (the MTP block's are checked when it loads)
    pub fn check(&self, g: &Gguf) -> Result<()> {
        let mut all = vec![("token_embd.weight".to_string(), vec![self.n_embd, self.n_vocab]), ("output_norm.weight".into(), vec![self.n_embd]),
                           ("output.weight".into(), vec![self.n_embd, self.n_vocab])];
        for l in 0..self.n_layer {
            all.extend(self.layer_tensors(l));
        }
        check_list(g, &all)
    }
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

/// The row types bartowski's IQ1_M uses (the test prints them by role): experts gate IQ1_M (67 layers) or IQ3_XXS,
/// up IQ1_M / IQ2_XS / IQ2_S / IQ3_XXS, down IQ1_M / IQ2_XS / IQ2_XXS / IQ3_XXS; KDA and attention Q5_K, the MLA layers'
/// k_b IQ4_NL and v_b / kv_a Q8_0, q_a Q6_K; shared experts Q6_K / Q8_0; embeddings and head Q8_0; norms, the router,
/// beta, the MLA gate and the convolutions F32; the MTP block Q4_0
pub const SUPPORTED: &[GType] = &[GType::F32, GType::Q4_0, GType::Q4K, GType::Q5K, GType::Q6K, GType::Q8_0, GType::IQ1M, GType::IQ2XXS, GType::IQ2XS, GType::IQ2S,
                                  GType::IQ3XXS, GType::IQ3S, GType::IQ4NL, GType::IQ4XS];

#[cfg(test)]
mod tests {
    use super::*;

    /// The real file, when NS_L3_FILE names its first shard (the others beside it)
    #[test]
    fn the_file_matches_the_description() {
        let Ok(p) = std::env::var("NS_L3_FILE") else { return };
        let g = Gguf::open(std::path::Path::new(&p)).unwrap();
        let geo = Geometry::from_gguf(&g).unwrap();
        assert_eq!((geo.n_layer, geo.n_embd, geo.n_expert, geo.n_expert_used, geo.n_dense), (72, 4096, 512, 8, 4));
        assert_eq!((0..geo.n_layer).filter(|l| geo.is_mla(*l)).count(), 9);
        let mut roles: std::collections::BTreeMap<String, std::collections::BTreeMap<&str, u32>> = Default::default();
        for l in 0..geo.n_layer + geo.n_nextn {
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
