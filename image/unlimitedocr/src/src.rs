//! Where the weights come from: llama.cpp's two GGUFs (Unlimited-OCR's: the decoder `deepseek2-ocr` and the projector
//! `mmproj-*`), or the release's own safetensors (Unlimited-SVG's single bf16 shard, `model.*` / `lm_head.weight`). The
//! engine asks for every tensor by its GGUF name; a safetensors file answers under the release's name for it
//! (`hf_name`): the bytes are laid out the same (row-major, torch's order), so the same reads serve both.

use std::path::Path;

use nextsycl_core::{Error, Result};
use nextsycl_gguf::safetensors::SafeTensors;
use nextsycl_gguf::{GType, Gguf};

pub enum Weights {
    Gguf(Gguf),
    St(SafeTensors),
}

/// A tensor's stored type, rows of it as bytes: what the loaders read and expand
pub struct Stored {
    pub ty: GType,
    /// the file's own name for it (an error names it)
    pub name: String,
}

/// The release's name for a GGUF tensor name (llama.cpp's convert_hf_to_gguf.py for DeepSeek-OCR, read backwards).
/// Expert tensors (`*_exps`) name the stack; `hf_expert` names one expert's.
pub fn hf_name(g: &str) -> Option<String> {
    let s = |x: &str| Some(x.to_string());
    match g {
        "token_embd.weight" => return s("model.embed_tokens.weight"),
        "output.weight" => return s("lm_head.weight"),
        "output_norm.weight" => return s("model.norm.weight"),
        "v.sam.patch_embd.weight" => return s("model.sam_model.patch_embed.proj.weight"),
        "v.sam.patch_embd.bias" => return s("model.sam_model.patch_embed.proj.bias"),
        "v.sam.pos_embd.weight" => return s("model.sam_model.pos_embed"),
        "v.sam.net_2.weight" => return s("model.sam_model.net_2.weight"),
        "v.sam.net_3.weight" => return s("model.sam_model.net_3.weight"),
        "v.class_embd" => return s("model.vision_model.embeddings.class_embedding"),
        "v.position_embd.weight" => return s("model.vision_model.embeddings.position_embedding.weight"),
        "v.pre_ln.weight" => return s("model.vision_model.pre_layrnorm.weight"),
        "v.pre_ln.bias" => return s("model.vision_model.pre_layrnorm.bias"),
        "mm.model.fc.weight" => return s("model.projector.layers.weight"),
        "mm.model.fc.bias" => return s("model.projector.layers.bias"),
        "v.image_newline" => return s("model.image_newline"),
        "v.view_seperator" => return s("model.view_seperator"),
        _ => {}
    }
    // a block's tensor: (prefix, index, rest)
    let block = |p: &str| -> Option<(usize, String)> {
        let r = g.strip_prefix(p)?;
        let (i, rest) = r.split_once('.')?;
        Some((i.parse().ok()?, rest.to_string()))
    };
    if let Some(rest) = g.strip_prefix("v.sam.neck.") {
        return Some(format!("model.sam_model.neck.{rest}"));
    }
    if let Some((i, rest)) = block("v.sam.blk.") {
        let r = match rest.as_str() {
            "attn.pos_h.weight" => "attn.rel_pos_h".to_string(),
            "attn.pos_w.weight" => "attn.rel_pos_w".to_string(),
            x if x.starts_with("attn.out.") => format!("attn.proj.{}", &x["attn.out.".len()..]),
            x if x.starts_with("pre_ln.") => format!("norm1.{}", &x["pre_ln.".len()..]),
            x if x.starts_with("post_ln.") => format!("norm2.{}", &x["post_ln.".len()..]),
            x => x.to_string(),
        };
        return Some(format!("model.sam_model.blocks.{i}.{r}"));
    }
    if let Some((i, rest)) = block("v.blk.") {
        let (part, wb) = rest.rsplit_once('.')?;
        let r = match part {
            "ln1" => "layer_norm1",
            "ln2" => "layer_norm2",
            "attn_qkv" => "self_attn.qkv_proj",
            "attn_out" => "self_attn.out_proj",
            "ffn_up" => "mlp.fc1",
            "ffn_down" => "mlp.fc2",
            _ => return None,
        };
        return Some(format!("model.vision_model.transformer.layers.{i}.{r}.{wb}"));
    }
    if let Some((l, rest)) = block("blk.") {
        let r = match rest.as_str() {
            "attn_norm.weight" => "input_layernorm.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            "ffn_gate_inp.weight" => "mlp.gate.weight",
            "ffn_gate_shexp.weight" => "mlp.shared_experts.gate_proj.weight",
            "ffn_up_shexp.weight" => "mlp.shared_experts.up_proj.weight",
            "ffn_down_shexp.weight" => "mlp.shared_experts.down_proj.weight",
            _ => return None,
        };
        return Some(format!("model.layers.{l}.{r}"));
    }
    None
}

/// One expert's tensor in the release (`blk.L.ffn_gate_exps.weight`, expert x -> model.layers.L.mlp.experts.x.gate_proj.weight)
pub fn hf_expert(g: &str, x: usize) -> Option<String> {
    let r = g.strip_prefix("blk.")?;
    let (l, rest) = r.split_once('.')?;
    let p = match rest {
        "ffn_gate_exps.weight" => "gate_proj",
        "ffn_up_exps.weight" => "up_proj",
        "ffn_down_exps.weight" => "down_proj",
        _ => return None,
    };
    Some(format!("model.layers.{l}.mlp.experts.{x}.{p}.weight"))
}

fn st_type(d: &str) -> Option<GType> {
    match d {
        "F32" => Some(GType::F32),
        "F16" => Some(GType::F16),
        "BF16" => Some(GType::BF16),
        _ => None,
    }
}

impl Weights {
    pub fn open(path: &Path) -> Result<Weights> {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if ext == "safetensors" {
            Ok(Weights::St(SafeTensors::open(path).map_err(|e| Error(e.0))?))
        } else {
            Ok(Weights::Gguf(Gguf::open(path).map_err(|e| Error(e.0))?))
        }
    }

    pub fn has(&self, g: &str) -> bool {
        match self {
            Weights::Gguf(f) => f.tensor(g).is_some(),
            Weights::St(f) => hf_name(g).is_some_and(|n| f.tensor(&n).is_some()),
        }
    }

    /// A tensor as float32 on the host (F32, F16, BF16)
    pub fn f32s(&self, g: &str) -> Result<Vec<f32>> {
        match self {
            Weights::Gguf(f) => crate::vision::f32s(f, g),
            Weights::St(f) => {
                let n = hf_name(g).ok_or_else(|| Error(format!("{g}: no name for it in the release")))?;
                f.f32(&n).map_err(|e| Error(e.0))
            }
        }
    }

    /// The bytes of rows [r0, r0 + rows) of `cols` values of a tensor (an expert stack's: expert r0 / rows, whole) and
    /// their type
    pub fn rows(&self, g: &str, r0: usize, rows: usize, cols: usize) -> Result<(Vec<u8>, Stored)> {
        match self {
            Weights::Gguf(f) => {
                let t = f.tensor(g).ok_or_else(|| Error(format!("the model has no {g}")))?;
                let rb = t.ty.bytes(cols as u64).ok_or_else(|| Error(format!("{g}: rows of {cols} do not fit its blocks")))? as usize;
                let mut raw = vec![0u8; rows * rb];
                f.read_into(t, (r0 * rb) as u64, &mut raw).map_err(|e| Error(e.0))?;
                Ok((raw, Stored { ty: t.ty, name: g.to_string() }))
            }
            Weights::St(f) => {
                let (n, r0) = if g.contains("_exps.") {
                    if !r0.is_multiple_of(rows) {
                        return Err(Error(format!("{g}: an expert's rows are read whole")));
                    }
                    (hf_expert(g, r0 / rows).ok_or_else(|| Error(format!("{g}: not an expert stack")))?, 0)
                } else {
                    (hf_name(g).ok_or_else(|| Error(format!("{g}: no name for it in the release")))?, r0)
                };
                let t = f.need(&n).map_err(|e| Error(e.0))?;
                let ty = st_type(&t.dtype).ok_or_else(|| Error(format!("{n}: {} (F32, F16, BF16 here)", t.dtype)))?;
                let cols_in = t.shape.last().copied().unwrap_or(0) as usize;
                if cols_in != cols {
                    return Err(Error(format!("{n}: rows of {cols_in}, not {cols}")));
                }
                let rb = ty.bytes(cols as u64).unwrap_or(0) as usize;
                let mut raw = vec![0u8; rows * rb];
                f.read_into(t, (r0 * rb) as u64, &mut raw).map_err(|e| Error(e.0))?;
                Ok((raw, Stored { ty, name: n }))
            }
        }
    }

    /// A whole tensor's bytes and type (the token embedding's table)
    pub fn whole(&self, g: &str) -> Result<(Vec<u8>, Stored)> {
        match self {
            Weights::Gguf(f) => {
                let t = f.tensor(g).ok_or_else(|| Error(format!("the model has no {g}")))?;
                Ok((f.read(t).map_err(|e| Error(e.0))?, Stored { ty: t.ty, name: g.to_string() }))
            }
            Weights::St(f) => {
                let n = hf_name(g).ok_or_else(|| Error(format!("{g}: no name for it in the release")))?;
                let t = f.need(&n).map_err(|e| Error(e.0))?;
                let ty = st_type(&t.dtype).ok_or_else(|| Error(format!("{n}: {} (F32, F16, BF16 here)", t.dtype)))?;
                Ok((f.read(t).map_err(|e| Error(e.0))?, Stored { ty, name: n }))
            }
        }
    }

    /// A tensor's shape, outermost first
    pub fn shape(&self, g: &str) -> Option<Vec<u64>> {
        match self {
            Weights::Gguf(f) => f.tensor(g).map(|t| t.shape.clone()),
            Weights::St(f) => hf_name(g).and_then(|n| f.tensor(&n)).map(|t| t.shape.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_map_to_the_release() {
        assert_eq!(hf_name("blk.3.attn_q.weight").as_deref(), Some("model.layers.3.self_attn.q_proj.weight"));
        assert_eq!(hf_name("blk.11.ffn_gate_inp.weight").as_deref(), Some("model.layers.11.mlp.gate.weight"));
        assert_eq!(hf_name("v.sam.blk.2.attn.pos_h.weight").as_deref(), Some("model.sam_model.blocks.2.attn.rel_pos_h"));
        assert_eq!(hf_name("v.sam.blk.0.attn.out.bias").as_deref(), Some("model.sam_model.blocks.0.attn.proj.bias"));
        assert_eq!(hf_name("v.sam.blk.0.pre_ln.weight").as_deref(), Some("model.sam_model.blocks.0.norm1.weight"));
        assert_eq!(hf_name("v.sam.blk.0.mlp.lin1.weight").as_deref(), Some("model.sam_model.blocks.0.mlp.lin1.weight"));
        assert_eq!(hf_name("v.sam.neck.3.bias").as_deref(), Some("model.sam_model.neck.3.bias"));
        assert_eq!(hf_name("v.blk.23.attn_qkv.bias").as_deref(), Some("model.vision_model.transformer.layers.23.self_attn.qkv_proj.bias"));
        assert_eq!(hf_name("v.blk.0.ffn_down.weight").as_deref(), Some("model.vision_model.transformer.layers.0.mlp.fc2.weight"));
        assert_eq!(hf_expert("blk.1.ffn_down_exps.weight", 63).as_deref(), Some("model.layers.1.mlp.experts.63.down_proj.weight"));
        assert!(hf_name("blk.1.nothing.weight").is_none());
    }
}
