//! A PEFT LoRA on the language model's projections, applied as side paths (the weights stay int8): after each layer's
//! q | k | v, o, gate | up and down product, `out += x A^T B^T * alpha / r`. Ideogram 4.6's magic prompt is one: rank 128,
//! alpha 32, every linear of the 36 layers (and of the vision tower, which this reads when a picture is looked at).
//!
//! The matrices are kept float32 on the card. Where one product's output holds several projections side by side
//! (q | k | v, gate | up) the three (two) A matrices are stacked into one `[parts * r, k]` and the B matrices placed on the
//! diagonal of one `[n, parts * r]` (alpha / r folded in), so each side path is two GEMMs whatever the number of
//! parts - the second accumulating into the output with oneDNN's sum post-op, no kernel of its own.

use std::path::Path;
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

use crate::ge;

/// One side path: `a` [rt, k] and `b` [n, rt] (rt: parts x rank)
pub struct Pair {
    a: DevBuf,
    b: DevBuf,
    k: usize,
    n: usize,
    /// the stacked rank
    pub rt: usize,
}

impl Pair {
    /// `out` [m, n] += (x [m, k] A^T) B^T; `scratch` holds at least m x rt floats
    pub fn add(&self, nsd: &Nsd, x: *const std::ffi::c_void, m: usize, out: *mut std::ffi::c_void, scratch: &DevBuf) -> Result<()> {
        nsd.linear(x, Dt::F32, m, self.k, self.a.ptr(), self.rt, none(), scratch.ptr(), Dt::F32)?;
        nsd.linear_acc(scratch.ptr(), Dt::F32, m, self.rt, self.b.ptr(), self.n, out)
    }
}

/// One layer's four side paths
pub struct LayerLora {
    pub qkv: Pair,
    pub o: Pair,
    pub gu: Pair,
    pub down: Pair,
}

/// The adapter on the card
pub struct Lora {
    pub layers: Vec<LayerLora>,
    pub rank: usize,
    pub alpha: f32,
    /// the most stacked ranks any side path has (a scratch of rows x this many floats serves them all)
    pub widest: usize,
    /// bytes on the card
    pub bytes: u64,
}

/// A and B (row-major, [rank, k] and [n, rank]) of a stacked side path: A's one under another, B's on the diagonal
/// scaled by `scale`: ([parts * rank, k], [sum n, parts * rank], sum n)
pub fn stack(parts: &[(Vec<f32>, Vec<f32>)], rank: usize, k: usize, scale: f32) -> (Vec<f32>, Vec<f32>, usize) {
    let rt = parts.len() * rank;
    let n: usize = parts.iter().map(|(_, b)| b.len() / rank).sum();
    let mut a = Vec::with_capacity(rt * k);
    let mut bd = vec![0f32; n * rt];
    let mut row = 0;
    for (p, (pa, pb)) in parts.iter().enumerate() {
        a.extend_from_slice(pa);
        for (i, v) in pb.chunks_exact(rank).enumerate() {
            let dst = &mut bd[(row + i) * rt + p * rank..(row + i) * rt + (p + 1) * rank];
            for (d, s) in dst.iter_mut().zip(v) {
                *d = s * scale;
            }
        }
        row += pb.len() / rank;
    }
    (a, bd, n)
}

impl Lora {
    /// The adapter of `dir` (adapter_config.json, adapter_model.safetensors) for a language model of `layers` layers
    /// (its projections only: the vision tower's are not read)
    pub fn load(dir: &Path, layers: usize, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Lora> {
        let t0 = std::time::Instant::now();
        let cfg_path = dir.join("adapter_config.json");
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(&cfg_path).map_err(|e| Error(format!("{}: {e}", cfg_path.display())))?)
            .map_err(|e| Error(format!("{}: {e}", cfg_path.display())))?;
        for key in ["use_dora", "use_rslora", "fan_in_fan_out", "lora_bias"] {
            if cfg[key].as_bool() == Some(true) {
                return Err(Error(format!("{}: {key}: only a plain LoRA is applied", cfg_path.display())));
            }
        }
        for key in ["rank_pattern", "alpha_pattern"] {
            if cfg[key].as_object().is_some_and(|o| !o.is_empty()) {
                return Err(Error(format!("{}: {key}: one rank and one alpha only", cfg_path.display())));
            }
        }
        let rank = cfg["r"].as_u64().filter(|r| *r > 0).ok_or_else(|| Error(format!("{}: no rank r", cfg_path.display())))? as usize;
        let alpha = cfg["lora_alpha"].as_f64().ok_or_else(|| Error(format!("{}: no lora_alpha", cfg_path.display())))? as f32;
        let scale = alpha / rank as f32;
        let file = dir.join("adapter_model.safetensors");
        let st = SafeTensors::open(&file).map_err(ge)?;
        let mut bytes = 0u64;
        let mut up = |a: Vec<f32>, b: Vec<f32>, k: usize, n: usize, rt: usize| -> Result<Pair> {
            bytes += ((a.len() + b.len()) * 4) as u64;
            Ok(Pair { a: DevBuf::from_f32(gpu, &a)?, b: DevBuf::from_f32(gpu, &b)?, k, n, rt })
        };
        let mut out = Vec::with_capacity(layers);
        let mut widest = 0;
        for l in 0..layers {
            let p = format!("base_model.model.model.language_model.layers.{l}.");
            // one module's A [rank, k] and B [n, rank]
            let get = |m: &str| -> Result<(Vec<f32>, Vec<f32>)> {
                let a = st.need(&format!("{p}{m}.lora_A.weight")).map_err(ge)?;
                if a.shape.first() != Some(&(rank as u64)) {
                    return Err(Error(format!("{}: {p}{m}: rank {:?}, not {rank}", file.display(), a.shape)));
                }
                Ok((st.f32(&format!("{p}{m}.lora_A.weight")).map_err(ge)?, st.f32(&format!("{p}{m}.lora_B.weight")).map_err(ge)?))
            };
            let side = |names: &[&str], k: usize, up: &mut dyn FnMut(Vec<f32>, Vec<f32>, usize, usize, usize) -> Result<Pair>| -> Result<Pair> {
                let parts = names.iter().map(|m| get(m)).collect::<Result<Vec<_>>>()?;
                let (a, b, n) = stack(&parts, rank, k, scale);
                up(a, b, k, n, parts.len() * rank)
            };
            let qkv = side(&["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], 4096, &mut up)?;
            let o = side(&["self_attn.o_proj"], 4096, &mut up)?;
            let gu = side(&["mlp.gate_proj", "mlp.up_proj"], 4096, &mut up)?;
            let down = side(&["mlp.down_proj"], 12288, &mut up)?;
            widest = widest.max(qkv.rt).max(gu.rt);
            out.push(LayerLora { qkv, o, gu, down });
        }
        log(format!("qwen3vl: LoRA r {rank} alpha {alpha} on {layers} layers, {:.2} GiB on {} in {:.1} s", bytes as f64 / (1u64 << 30) as f64, gpu.name,
                    t0.elapsed().as_secs_f64()));
        Ok(Lora { layers: out, rank, alpha, widest, bytes })
    }

    /// Bytes the language model's side paths take on the card, from the adapter's file size (the vision tower's about
    /// 6 % of it, left out; the stacked B matrices are mostly zeros: 1.25x)
    pub fn plan_bytes(dir: &Path) -> u64 {
        std::fs::metadata(dir.join("adapter_model.safetensors")).map_or(0, |m| m.len() * 5 / 4)
    }
}

#[cfg(test)]
mod tests {
    use super::stack;

    #[test]
    fn stacked_paths_equal_the_separate_ones() {
        // two modules, rank 2, k 3: outputs of 2 and 3 features
        let a1 = vec![1.0, 2.0, 3.0, 0.5, -1.0, 2.0];
        let b1 = vec![1.0, 0.0, 0.0, 1.0];
        let a2 = vec![0.0, 1.0, 1.0, 2.0, 0.0, -1.0];
        let b2 = vec![1.0, 1.0, 2.0, 0.0, 0.0, 3.0];
        let (a, b, n) = stack(&[(a1.clone(), b1.clone()), (a2.clone(), b2.clone())], 2, 3, 0.25);
        assert_eq!((a.len(), b.len(), n), (12, 5 * 4, 5));
        let x = [1.0f32, -2.0, 0.5];
        // x A^T: [4]
        let t: Vec<f32> = (0..4).map(|r| (0..3).map(|c| a[r * 3 + c] * x[c]).sum()).collect();
        let out: Vec<f32> = (0..5).map(|o| (0..4).map(|r| b[o * 4 + r] * t[r]).sum()).collect();
        let one = |a: &[f32], b: &[f32], rows: usize| -> Vec<f32> {
            let t: Vec<f32> = (0..2).map(|r| (0..3).map(|c| a[r * 3 + c] * x[c]).sum()).collect();
            (0..rows).map(|o| (0..2).map(|r| b[o * 2 + r] * t[r]).sum::<f32>() * 0.25).collect()
        };
        let want: Vec<f32> = one(&a1, &b1, 2).into_iter().chain(one(&a2, &b2, 3)).collect();
        for (g, w) in out.iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "{out:?} vs {want:?}");
        }
    }
}
