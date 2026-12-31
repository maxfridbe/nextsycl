//! Qwen4-35B-A3B's model description: the geometry from the file's metadata (`qwen4exp.*`) and what the engine needs
//! of the tensors (the fused layout: `attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`).

use nextsycl_gguf::{GType, Gguf, Value};

use crate::{Error, ModelResult};

/// The model's numbers
#[derive(Clone, Debug)]
pub struct Geometry {
    /// trunk layers (the file's blocks less the MTP block)
    pub n_layer: usize,
    pub n_nextn: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    /// the rotary pairs' sections by position (t, row, column: interleaved M-RoPE; text turns all by one)
    pub sections: (i64, i64, i64),
    /// the token the engram hashes at a picture's cells (`<|image_pad|>`)
    pub image_token: i64,
    pub n_expert: usize,
    pub n_used: usize,
    pub ff_exp: usize,
    pub ff_shared: usize,
    /// DeltaNet: key heads, value heads, head size, convolution taps
    pub gdn_k: usize,
    pub gdn_v: usize,
    pub gdn_d: usize,
    pub gdn_conv: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top: usize,
    /// cells a pooled key covers
    pub kpool: usize,
    /// per trunk layer: a DeltaNet layer
    pub recurrent: Vec<bool>,
    pub ple_layer: usize,
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_conv: usize,
    pub ple_dim: usize,
    pub ple_eos: i64,
    pub ple_mult: Vec<u64>,
    pub ple_vocab: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_rows: u64,
}

fn meta_u(f: &Gguf, key: &str) -> ModelResult<u64> {
    f.arch_meta(key).and_then(Value::as_u64).ok_or_else(|| Error(format!("metadata {key} is missing")))
}
fn meta_f(f: &Gguf, key: &str) -> ModelResult<f64> {
    f.arch_meta(key).and_then(Value::as_f64).ok_or_else(|| Error(format!("metadata {key} is missing")))
}
fn meta_list(f: &Gguf, key: &str) -> ModelResult<Vec<u64>> {
    f.arch_meta(key).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).ok_or_else(|| Error(format!("metadata {key} is missing")))
}
fn meta_bools(f: &Gguf, key: &str) -> Option<Vec<bool>> {
    f.arch_meta(key).and_then(Value::as_array).map(|a| a.iter().map(|v| matches!(v, Value::Bool(true))).collect())
}

impl Geometry {
    pub fn from_gguf(f: &Gguf) -> ModelResult<Geometry> {
        let blocks = meta_u(f, "block_count")? as usize;
        // (a Basalt pack counts the trunk's blocks alone; its draft layer is tensors of their own)
        let pack = f.tensor("blk.0.ffn_exps.blob").is_some();
        let n_nextn = if pack { usize::from(f.tensor("mtp.experts.blob").is_some()) } else { meta_u(f, "nextn_predict_layers").unwrap_or(0) as usize };
        let n_layer = if pack { blocks } else { blocks - n_nextn };
        let interval = meta_u(f, "full_attention_interval").unwrap_or(4) as usize;
        let recurrent: Vec<bool> = match meta_bools(f, "attention.recurrent_layers") {
            Some(r) if r.len() >= n_layer => r[..n_layer].to_vec(),
            _ => (0..n_layer).map(|l| l % interval != interval - 1).collect(),
        };
        let ratios = meta_list(f, "attention.compress_ratios")?;
        let kpool = ratios.iter().copied().find(|r| *r != 0).unwrap_or(4) as usize;
        let shape = |name: &str| f.tensor(name).map(|t| t.shape.clone()).ok_or_else(|| Error(format!("{name} is missing")));
        let table = shape("per_layer_token_embd.weight")?;
        let ple_layers = meta_list(f, "ple.layers")?;
        Ok(Geometry {
            n_layer,
            n_nextn,
            n_embd: meta_u(f, "embedding_length")? as usize,
            n_vocab: shape("token_embd.weight")?[0] as usize,
            eps: meta_f(f, "attention.layer_norm_rms_epsilon")? as f32,
            n_head: meta_u(f, "attention.head_count")? as usize,
            n_head_kv: meta_u(f, "attention.head_count_kv")? as usize,
            head_dim: meta_u(f, "attention.key_length")? as usize,
            n_rot: meta_u(f, "rope.dimension_count")? as usize,
            rope_base: meta_f(f, "rope.freq_base")? as f32,
            sections: {
                let v = meta_list(f, "rope.dimension_sections").unwrap_or_default();
                if v.len() >= 3 { (v[0] as i64, v[1] as i64, v[2] as i64) } else { (1, 1, 1) }
            },
            image_token: meta_u(f, "ple.image_token_id").unwrap_or(0) as i64,
            n_expert: meta_u(f, "expert_count")? as usize,
            n_used: meta_u(f, "expert_used_count")? as usize,
            ff_exp: meta_u(f, "expert_feed_forward_length")? as usize,
            ff_shared: meta_u(f, "expert_shared_feed_forward_length")? as usize,
            gdn_k: meta_u(f, "ssm.group_count")? as usize,
            gdn_v: meta_u(f, "ssm.time_step_rank")? as usize,
            gdn_d: meta_u(f, "ssm.state_size")? as usize,
            gdn_conv: meta_u(f, "ssm.conv_kernel")? as usize,
            hc: meta_u(f, "hyper_connection.count")? as usize,
            hc_rank: meta_u(f, "hyper_connection.low_rank")? as usize,
            idx_heads: meta_u(f, "attention.indexer.head_count")? as usize,
            idx_dim: meta_u(f, "attention.indexer.key_length")? as usize,
            idx_top: meta_u(f, "attention.indexer.top_k")? as usize,
            kpool,
            recurrent,
            ple_layer: *ple_layers.first().ok_or_else(|| Error("ple.layers is empty".into()))? as usize,
            ple_ngram: meta_u(f, "ple.ngram_size")? as usize,
            ple_per_gram: meta_u(f, "ple.heads_per_ngram")? as usize,
            ple_conv: meta_u(f, "ple.conv_kernel")? as usize,
            ple_dim: meta_u(f, "embedding_length_per_layer_input")? as usize,
            ple_eos: meta_u(f, "ple.eos_token_id")? as i64,
            ple_mult: meta_list(f, "ple.layer_multipliers")?,
            ple_vocab: meta_list(f, "ple.head_vocab_sizes")?,
            ple_offsets: meta_list(f, "ple.head_offsets")?,
            ple_rows: table[0],
        })
    }

    pub fn is_gdn(&self, l: usize) -> bool {
        self.recurrent[l]
    }
    /// engram heads: a gram order each of `ple_per_gram`, orders 2..=ngram
    pub fn ple_heads(&self) -> usize {
        (self.ple_ngram - 1) * self.ple_per_gram
    }
    /// the DeltaNet convolution's channels (q | k | v)
    pub fn conv_dim(&self) -> usize {
        2 * self.gdn_k * self.gdn_d + self.gdn_v * self.gdn_d
    }
    pub fn inner(&self) -> usize {
        self.gdn_v * self.gdn_d
    }
    pub fn n_qsa(&self) -> usize {
        self.recurrent.iter().filter(|r| !**r).count()
    }

    /// The geometry the kernels are written for, whatever the file
    fn check_shapes(&self) -> Vec<String> {
        let mut errs: Vec<String> = Vec::new();
        let (hc, hd) = (self.hc, self.head_dim);
        if self.n_head != 16 || self.n_head_kv != 2 || hd != 256 || self.n_head / self.n_head_kv != 8 {
            errs.push(format!("attention: {} heads over {} of {hd}; 16 over 2 of 256 expected", self.n_head, self.n_head_kv));
        }
        if self.gdn_d != 128 || self.gdn_k * 2 != self.gdn_v || self.gdn_conv != 4 {
            errs.push(format!("DeltaNet: {} key / {} value heads of {}, conv {}; 16 / 32 of 128, conv 4 expected", self.gdn_k, self.gdn_v, self.gdn_d, self.gdn_conv));
        }
        if self.idx_dim != 128 || self.idx_heads != 4 || self.kpool != 4 || !self.idx_top.is_multiple_of(self.kpool) {
            errs.push(format!("indexer: {} heads of {}, pools of {}, top {}; 4 of 128, pools of 4 expected", self.idx_heads, self.idx_dim, self.kpool, self.idx_top));
        }
        if self.n_expert > 256 || self.n_used > 16 || hc != 4 {
            errs.push(format!("experts {} ({} used), {hc} hyper-connection streams: at most 256 (16 used), 4 expected", self.n_expert, self.n_used));
        }
        if self.ple_ngram != 3 || self.ple_mult.len() < self.ple_ngram || self.ple_vocab.len() < self.ple_heads() || self.ple_offsets.len() < self.ple_heads() {
            errs.push("engram: a 3-gram hash with its multipliers and 16 head vocabularies expected".to_string());
        }
        errs
    }

    /// The layout this engine runs, tensor by tensor (a clear message for any other file of the architecture)
    pub fn check(&self, f: &Gguf) -> ModelResult<()> {
        if f.tensor("blk.0.ffn_exps.blob").is_some() {
            return self.check_pack(f);
        }
        let mut errs = self.check_shapes();
        let want = |errs: &mut Vec<String>, name: &str, shape: &[usize], ty: Option<&[GType]>| match f.tensor(name) {
            None => errs.push(format!("{name}: missing")),
            Some(t) => {
                let got: Vec<usize> = t.shape.iter().map(|d| *d as usize).collect();
                if got != shape {
                    errs.push(format!("{name}: shape {got:?}, {shape:?} expected"));
                }
                if let Some(ok) = ty {
                    if !ok.contains(&t.ty) {
                        errs.push(format!("{name}: type {}", t.ty.name()));
                    }
                }
            }
        };
        let (n, hc, r) = (self.n_embd, self.hc, self.hc_rank);
        let hd = self.head_dim;
        let any_q = [GType::Q8_0, GType::Q4K, GType::Q5K, GType::Q6K, GType::Q4_0, GType::Q5_0, GType::Q4_1, GType::Q5_1];
        want(&mut errs, "token_embd.weight", &[self.n_vocab, n], Some(&[GType::IQ4NL, GType::Q4_0, GType::Q8_0]));
        want(&mut errs, "output.weight", &[self.n_vocab, n], Some(&any_q));
        want(&mut errs, "output_hc_norm.weight", &[hc * n], None);
        want(&mut errs, "output_hc_down.weight", &[r, hc * n], Some(&any_q));
        want(&mut errs, "output_hc_up.weight", &[hc * n, r], Some(&any_q));
        want(&mut errs, "per_layer_token_embd.weight", &[self.ple_rows as usize, self.ple_dim], Some(&[GType::IQ4NL, GType::Q4_0]));
        for l in 0..self.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            for part in ["attn", "ffn"] {
                want(&mut errs, &p(&format!("hc_{part}_norm.weight")), &[hc * n], None);
                want(&mut errs, &p(&format!("hc_{part}_down_inject.weight")), &[r + hc, hc * n], Some(&any_q));
                want(&mut errs, &p(&format!("hc_{part}_up.weight")), &[hc * n, r], Some(&any_q));
            }
            if self.is_gdn(l) {
                want(&mut errs, &p("attn_qkv_gate.weight"), &[self.conv_dim() + self.inner(), n], Some(&any_q));
                want(&mut errs, &p("ssm_beta_alpha.weight"), &[2 * self.gdn_v, n], Some(&any_q));
                want(&mut errs, &p("ssm_conv1d.weight"), &[self.conv_dim(), self.gdn_conv], None);
                want(&mut errs, &p("ssm_a"), &[self.gdn_v], None);
                want(&mut errs, &p("ssm_dt.bias"), &[self.gdn_v], None);
                want(&mut errs, &p("ssm_norm.weight"), &[self.gdn_d], None);
                want(&mut errs, &p("ssm_out.weight"), &[n, self.inner()], Some(&any_q));
            } else {
                want(&mut errs, &p("attn_q.weight"), &[self.n_head * hd * 2, n], Some(&any_q));
                want(&mut errs, &p("attn_k.weight"), &[self.n_head_kv * hd, n], Some(&any_q));
                want(&mut errs, &p("attn_v.weight"), &[self.n_head_kv * hd, n], Some(&any_q));
                want(&mut errs, &p("attn_output.weight"), &[n, self.n_head * hd], Some(&any_q));
                want(&mut errs, &p("attn_q_norm.weight"), &[hd], None);
                want(&mut errs, &p("attn_k_norm.weight"), &[hd], None);
                want(&mut errs, &p("indexer.q_proj.weight"), &[self.idx_heads * self.idx_dim, n], Some(&[GType::BF16, GType::F16, GType::F32]));
                want(&mut errs, &p("indexer.k_proj.weight"), &[self.idx_dim, n], Some(&[GType::BF16, GType::F16, GType::F32]));
                want(&mut errs, &p("indexer.q_norm.weight"), &[self.idx_dim], None);
                want(&mut errs, &p("indexer.k_norm.weight"), &[self.idx_dim], None);
            }
            want(&mut errs, &p("ffn_gate_inp.weight"), &[self.n_expert, n], Some(&[GType::F32]));
            want(&mut errs, &p("ffn_gate_inp_shexp.weight"), &[n], Some(&[GType::F32]));
            want(&mut errs, &p("ffn_gate_exps.weight"), &[self.n_expert, self.ff_exp, n], Some(&any_q));
            want(&mut errs, &p("ffn_up_exps.weight"), &[self.n_expert, self.ff_exp, n], Some(&any_q));
            want(&mut errs, &p("ffn_down_exps.weight"), &[self.n_expert, n, self.ff_exp], Some(&any_q));
            want(&mut errs, &p("ffn_gate_shexp.weight"), &[self.ff_shared, n], Some(&any_q));
            want(&mut errs, &p("ffn_up_shexp.weight"), &[self.ff_shared, n], Some(&any_q));
            want(&mut errs, &p("ffn_down_shexp.weight"), &[n, self.ff_shared], Some(&any_q));
            if l == self.ple_layer {
                want(&mut errs, &p("ple_key.weight"), &[hc * n, self.ple_heads() * self.ple_dim], None);
                want(&mut errs, &p("ple_value.weight"), &[n, self.ple_heads() * self.ple_dim], None);
                for nm in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                    want(&mut errs, &p(&format!("{nm}.weight")), &[hc * n], None);
                }
                want(&mut errs, &p("ple_conv1d.weight"), &[hc * n, self.ple_conv], None);
            }
            if errs.len() > 12 {
                break;
            }
        }
        layout(errs)
    }

    /// The same for a Basalt pack (`nextsycl_gguf::basalt`'s names): int8 rows, E4M3 rows, NVFP4 expert blobs, the draft layer
    fn check_pack(&self, f: &Gguf) -> ModelResult<()> {
        let mut errs = self.check_shapes();
        let mut want = |name: String, shape: &[usize], ty: &[GType]| {
            if errs.len() > 12 {
                return;
            }
            match f.tensor(&name) {
                None => errs.push(format!("{name}: missing")),
                Some(t) => {
                    let got: Vec<usize> = t.shape.iter().map(|d| *d as usize).collect();
                    // (a vector may be written as a matrix of one row)
                    if got != shape && !(got.len() == 2 && got[0] == 1 && got[1..] == *shape) {
                        errs.push(format!("{name}: shape {got:?}, {shape:?} expected"));
                    }
                    if !ty.contains(&t.ty) {
                        errs.push(format!("{name}: type {}", t.ty.name()));
                    }
                }
            }
        };
        let (n, hc, r, hd) = (self.n_embd, self.hc, self.hc_rank, self.head_dim);
        let fl = [GType::F32, GType::BF16, GType::F16];
        // a row-scaled matrix: its codes and its scales
        fn rows(want: &mut impl FnMut(String, &[usize], &[GType]), name: String, ro: usize, co: usize, ty: GType) {
            want(format!("{name}.scales"), &[ro], &[GType::F32, GType::BF16]);
            want(name, &[ro, co], &[ty]);
        }
        // an expert: gate, up, down of ff x n values as blocks of 64, and what follows them
        let blob = |bytes: usize, tail: usize| 3 * (self.ff_exp * n / 64 * bytes) + tail;
        want("token_embd.weight".into(), &[self.n_vocab, n], &[GType::Q8_0]);
        want("per_layer_token_embd.weight".into(), &[self.ple_rows as usize, self.ple_dim], &[GType::IQ4NL, GType::Q4_0]);
        rows(&mut want, "output.weight".into(), self.n_vocab, n, GType::I8);
        want("output_hc_norm.weight".into(), &[hc * n], &fl);
        rows(&mut want, "output_hc_down.weight".into(), r, hc * n, GType::E4M3);
        rows(&mut want, "output_hc_up.weight".into(), hc * n, r, GType::E4M3);
        for l in 0..self.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            for part in ["attn", "ffn"] {
                want(p(&format!("hc_{part}_norm.weight")), &[hc * n], &fl);
                want(p(&format!("hc_{part}_inject.weight")), &[hc, hc * n], &fl);
                rows(&mut want, p(&format!("hc_{part}_down.weight")), r, hc * n, GType::E4M3);
                rows(&mut want, p(&format!("hc_{part}_up.weight")), hc * n, r, GType::E4M3);
            }
            if self.is_gdn(l) {
                rows(&mut want, p("attn_qkv.weight"), self.conv_dim(), n, GType::I8);
                rows(&mut want, p("attn_gate.weight"), self.inner(), n, GType::I8);
                rows(&mut want, p("ssm_out.weight"), n, self.inner(), GType::I8);
                want(p("ssm_beta.weight"), &[self.gdn_v, n], &fl);
                want(p("ssm_alpha.weight"), &[self.gdn_v, n], &fl);
                want(p("ssm_conv1d.weight"), &[self.conv_dim(), self.gdn_conv], &fl);
                want(p("ssm_a"), &[self.gdn_v], &fl);
                want(p("ssm_dt.bias"), &[self.gdn_v], &fl);
                want(p("ssm_norm.weight"), &[self.gdn_d], &fl);
            } else {
                rows(&mut want, p("attn_q.weight"), self.n_head * hd * 2, n, GType::I8);
                rows(&mut want, p("attn_k.weight"), self.n_head_kv * hd, n, GType::I8);
                rows(&mut want, p("attn_v.weight"), self.n_head_kv * hd, n, GType::I8);
                rows(&mut want, p("attn_output.weight"), n, self.n_head * hd, GType::I8);
                want(p("attn_q_norm.weight"), &[hd], &fl);
                want(p("attn_k_norm.weight"), &[hd], &fl);
                want(p("indexer.q_proj.weight"), &[self.idx_heads * self.idx_dim, n], &fl);
                want(p("indexer.k_proj.weight"), &[self.idx_dim, n], &fl);
                want(p("indexer.q_norm.weight"), &[self.idx_dim], &fl);
                want(p("indexer.k_norm.weight"), &[self.idx_dim], &fl);
            }
            want(p("ffn_gate_inp.weight"), &[self.n_expert, n], &fl);
            want(p("ffn_gate_inp_shexp.weight"), &[n], &fl);
            want(p("ffn_exps.blob"), &[self.n_expert, blob(36, 16)], &[GType::I8]);
            rows(&mut want, p("ffn_gate_shexp.weight"), self.ff_shared, n, GType::I8);
            rows(&mut want, p("ffn_up_shexp.weight"), self.ff_shared, n, GType::I8);
            rows(&mut want, p("ffn_down_shexp.weight"), n, self.ff_shared, GType::I8);
        }
        if self.n_nextn > 0 {
            want("mtp.experts.blob".into(), &[self.n_expert, blob(18, 0)], &[GType::I8]);
            want("mtp.self_attn.q_proj.weight".into(), &[self.n_head * hd * 2, n], &[GType::Q8_0]);
            rows(&mut want, "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(), r, hc * n, GType::E4M3);
        }
        layout(errs)
    }
}

/// A layout check's outcome
fn layout(mut errs: Vec<String>) -> ModelResult<()> {
    if errs.is_empty() {
        Ok(())
    } else {
        errs.truncate(12);
        Err(Error(format!("not the Qwen4-35B-A3B layout: {}", errs.join("; "))))
    }
}
