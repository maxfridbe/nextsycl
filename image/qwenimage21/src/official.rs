//! Qwen/Qwen-Image-2.1-Turbo at fc13ba1986fcb905854dc8de2f52eee395f49b5b.
//! Read the original Diffusers shards and map the VAE's residual block names
//! to our Wan reader, without a converted file or changes to the checkpoint.

use nextsycl_core::{Error, Result};
use nextsycl_gguf::{safetensors::SafeTensors, GType, Gguf, Tensor};
use std::{collections::BTreeMap, path::Path};

/// model_index.json sample_sigmas. scheduler/scheduler_config.json disables
/// dynamic shifting and terminal stretching.
pub const SIGMAS: &str = "1,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568";

pub trait Weights {
    fn tensor(&self, name: &str) -> Option<&Tensor>;
    fn read(&self, tensor: &Tensor) -> nextsycl_gguf::Result<Vec<u8>>;
    fn elements(&self) -> u64;
}

impl Weights for Gguf {
    fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensor(name)
    }
    fn read(&self, t: &Tensor) -> nextsycl_gguf::Result<Vec<u8>> {
        self.read(t)
    }
    fn elements(&self) -> u64 {
        self.tensors.iter().map(Tensor::elements).sum()
    }
}

pub struct Shards {
    files: [SafeTensors; 2],
    index: BTreeMap<String, Tensor>,
}

impl Weights for Shards {
    fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.index.get(name)
    }
    fn read(&self, t: &Tensor) -> nextsycl_gguf::Result<Vec<u8>> {
        let file = &self.files[t.shard];
        file.read(file.need(&t.name)?)
    }
    fn elements(&self) -> u64 {
        self.index.values().map(Tensor::elements).sum()
    }
}

impl Shards {
    pub fn open(a: &Path, b: &Path) -> Result<Self> {
        let open = |p: &Path| SafeTensors::open(p).map_err(|e| Error(e.0));
        let files = [open(a)?, open(b)?];
        let mut index = BTreeMap::new();
        for (shard, file) in files.iter().enumerate() {
            let length = file.path.metadata().map_err(|e| Error(e.to_string()))?.len();
            for t in &file.tensors {
                let name = &t.name;
                let tensor = Tensor {
                    name: name.clone(),
                    shape: t.shape.clone(),
                    ty: GType::BF16,
                    shard,
                    offset: t.offset,
                    bytes: t.bytes,
                };
                if t.dtype != "BF16"
                    || t.offset.checked_add(t.bytes).is_none_or(|v| v > length)
                    || index.insert(name.clone(), tensor).is_some()
                {
                    return Err(Error(format!("invalid or duplicate Qwen Turbo weight {name}")));
                }
            }
        }
        let check = |name: &str, shape: &[u64]| -> Result<()> {
            if !index
                .get(name)
                .is_some_and(|t| t.shape == shape && t.bytes == 2 * shape.iter().product::<u64>())
            {
                return Err(Error(format!("Qwen Turbo needs {name} {shape:?}")));
            }
            Ok(())
        };
        check("img_in.weight", &[4096, 64])?;
        check("txt_in.text_norm.weight", &[4096])?;
        check("txt_in.in_layer.weight", &[4096, 4096])?;
        check("txt_in.out_layer.weight", &[4096, 4096])?;
        check("time_text_embed.timestep_embedder.linear_1.weight", &[4096, 256])?;
        check("time_text_embed.timestep_embedder.linear_2.weight", &[4096, 4096])?;
        check("modulation.1.weight", &[16384, 4096])?;
        check("norm_out.linear.weight", &[4096, 4096])?;
        check("proj_out.weight", &[64, 4096])?;
        for i in 0..32 {
            let block = |suffix: &str, shape: &[u64]| check(&format!("transformer_blocks.{i}.{suffix}.weight"), shape);
            for name in ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"] {
                block(name, &[4096, 4096])?;
            }
            for name in ["attn.norm_q", "attn.norm_k"] {
                block(name, &[128])?;
            }
            for name in ["img_mlp.gate_layer", "img_mlp.proj"] {
                block(name, &[12288, 4096])?;
            }
            block("img_mlp.out", &[4096, 12288])?;
        }
        if index.len() != 297 {
            return Err(Error("unexpected tensors in Qwen Turbo transformer".into()));
        }
        Ok(Self { files, index })
    }
}

fn vae_name(name: &str) -> String {
    let name = name
        .replace("post_quant_conv.", "conv2.")
        .replace("quant_conv.", "conv1.")
        .replace(".conv_in.", ".conv1.")
        .replace(".conv_out.", ".head.2.")
        .replace(".norm_out.", ".head.0.")
        .replace(".mid_block.attentions.0.", ".middle.1.")
        .replace(".mid_block.resnets.0.", ".middle.0.")
        .replace(".mid_block.resnets.1.", ".middle.2.")
        .replace(".up_blocks.", ".upsamples.")
        .replace(".down_blocks.", ".downsamples.")
        .replace(".upsampler.", ".upsamples.3.")
        .replace(".downsampler.", ".downsamples.2.");
    if !name.contains(".resnets.") && !name.contains(".middle.0.") && !name.contains(".middle.2.") {
        return name;
    }
    let layers = if name.starts_with("decoder.") {
        ".upsamples."
    } else {
        ".downsamples."
    };
    name.replace(".resnets.", layers)
        .replace(".norm1.", ".residual.0.")
        .replace(".conv1.", ".residual.2.")
        .replace(".norm2.", ".residual.3.")
        .replace(".conv2.", ".residual.6.")
        .replace(".conv_shortcut.", ".shortcut.")
}

pub fn vae(st: SafeTensors) -> Result<SafeTensors> {
    if st.tensor("post_quant_conv.weight").is_none() {
        return Ok(st);
    }
    let mut tensors = st.tensors;
    let size = st.path.metadata().map_err(|e| Error(e.to_string()))?.len();
    for t in &mut tensors {
        if t.dtype != "BF16"
            || t.shape.is_empty()
            || t.shape.iter().any(|&v| v == 0 || v > 4096)
            || t.shape.len() > 5
            || t.shape.iter().try_fold(2u64, |acc, &v| acc.checked_mul(v)) != Some(t.bytes)
            || t.offset.checked_add(t.bytes).is_none_or(|v| v > size)
        {
            return Err(Error(format!("invalid Qwen Turbo VAE tensor {}", t.name)));
        }
        t.name = vae_name(&t.name);
    }
    let mapped = SafeTensors::from_tensors(&st.path, tensors).map_err(|e| Error(e.0))?;
    validate_vae(&mapped)?;
    Ok(mapped)
}

// Both the normalization kernels and residual additions expect exact channel
// counts. Validate every mapped tensor before the first device allocation.
fn validate_vae(st: &SafeTensors) -> Result<()> {
    let check = |name: &str, dims: &[u64]| -> Result<()> {
        if !st.tensor(name).is_some_and(|t| t.shape == dims) {
            return Err(Error(format!("Qwen Turbo VAE needs {name} {dims:?}")));
        }
        Ok(())
    };
    let conv = |p: &str, out: u64, input: u64, k: u64| -> Result<()> {
        check(&format!("{p}.weight"), &[out, input, k, k])?;
        check(&format!("{p}.bias"), &[out])
    };
    let resnet = |p: &str, out: u64, input: u64| -> Result<()> {
        check(&format!("{p}.residual.0.gamma"), &[input, 1, 1, 1])?;
        conv(&format!("{p}.residual.2"), out, input, 3)?;
        check(&format!("{p}.residual.3.gamma"), &[out, 1, 1, 1])?;
        conv(&format!("{p}.residual.6"), out, out, 3)?;
        if input != out {
            conv(&format!("{p}.shortcut"), out, input, 1)?;
        }
        Ok(())
    };
    conv("conv1", 128, 128, 1)?;
    conv("conv2", 64, 64, 1)?;
    for (side, blocks, depth, widths) in [
        ("encoder", "downsamples", 2, [96, 192, 384, 768, 768]),
        ("decoder", "upsamples", 3, [1152, 1152, 576, 288, 144]),
    ] {
        let enc = side == "encoder";
        let mid = if enc { 768 } else { 1152 };
        conv(&format!("{side}.conv1"), widths[0], if enc { 4 } else { 64 }, 3)?;
        check(&format!("{side}.head.0.gamma"), &[widths[4], 1, 1, 1])?;
        conv(&format!("{side}.head.2"), if enc { 128 } else { 4 }, widths[4], 3)?;
        for j in [0, 2] {
            resnet(&format!("{side}.middle.{j}"), mid, mid)?;
        }
        check(&format!("{side}.middle.1.norm.gamma"), &[mid, 1, 1])?;
        conv(&format!("{side}.middle.1.to_qkv"), 3 * mid, mid, 1)?;
        conv(&format!("{side}.middle.1.proj"), mid, mid, 1)?;
        let mut input = widths[0];
        for (i, out) in widths.into_iter().enumerate() {
            let p = format!("{side}.{blocks}.{i}.{blocks}");
            for j in 0..depth {
                resnet(&format!("{p}.{j}"), out, input)?;
                input = out;
            }
            if i < 4 {
                conv(&format!("{p}.{depth}.resample.1"), out, out, 3)?;
                if (enc && i > 0) || (!enc && i < 3) {
                    conv(&format!("{p}.{depth}.time_conv"), if enc { out } else { 2 * out }, out, 1)?;
                }
            }
        }
    }
    if st.tensors.len() != 238 {
        return Err(Error("unexpected tensors in Qwen Turbo VAE".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn official_vae_names() {
        for (name, expected) in [
            ("post_quant_conv.weight", "conv2.weight"),
            ("encoder.conv_in.bias", "encoder.conv1.bias"),
            ("decoder.mid_block.attentions.0.proj.weight", "decoder.middle.1.proj.weight"),
            ("decoder.mid_block.resnets.1.norm2.gamma", "decoder.middle.2.residual.3.gamma"),
            (
                "encoder.down_blocks.2.resnets.0.conv1.weight",
                "encoder.downsamples.2.downsamples.0.residual.2.weight",
            ),
            (
                "decoder.up_blocks.1.resnets.0.conv_shortcut.bias",
                "decoder.upsamples.1.upsamples.0.shortcut.bias",
            ),
            (
                "encoder.down_blocks.3.downsampler.time_conv.weight",
                "encoder.downsamples.3.downsamples.2.time_conv.weight",
            ),
            (
                "decoder.up_blocks.1.upsampler.resample.1.bias",
                "decoder.upsamples.1.upsamples.3.resample.1.bias",
            ),
        ] {
            assert_eq!(vae_name(name), expected);
        }
    }

    #[test]
    fn fixed_eight_step_turbo() {
        let p = crate::preset_of(Some(SIGMAS.into()), Some("none".into())).unwrap().unwrap();
        for tokens in [4096, 6400] {
            assert_eq!(
                crate::sched::preset(&p.nodes, tokens, p.dynamic),
                vec![1., 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.]
            );
        }
    }
}
