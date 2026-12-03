//! A smaller DSpark drafter for MiniMax-M3.1-Flash: `nextsycl llm requant-draft <dspark.gguf> <out.gguf> --type q4_k|q5_k`.
//! Unsloth's file keeps the drafter in Q8_0 (2.0 GB, 8.5 bits a weight); its pass reads all of it and the shared Q8_0 kernel,
//! not the silo's, multiplies it. Re-quantized from those Q8_0 blocks (nextsycl_gguf::quant, ggml's reference quantizers):
//!
//! - the matrices only a drafter pass reads (each layer's q, o, gate, up, down and the Markov head's w2) to the asked type,
//!   which the silo's decode products take (q4_K, q5_K);
//! - the ones a prompt pass also reads, many rows at once (fc and each layer's k and v: they fill the drafter's caches),
//!   to q5_K at least: the prompt path widens a matrix to half with the silo's `to_half`, which takes q5_K and not q4_K;
//! - markov_w1 stays Q8_0 (the engine reads its rows on the host as Q8_0), the norms and the confidence head stay float.
//!
//! The rest of the file (metadata, tokenizer) is copied; `nextsycl.requant` says what was done.

use std::path::Path;

use nextsycl_gguf::quant::{to_q4k, to_q5k, From};
use nextsycl_gguf::{writer::Writer, GType, Gguf, Tensor, Value};

/// The type a drafter tensor gets for `want` (Q4K or Q5K), or None to copy it as it is
pub fn draft_type(name: &str, ty: GType, cols: u64, want: GType) -> Option<GType> {
    if ty != GType::Q8_0 || !cols.is_multiple_of(256) || name.starts_with("markov_w1") {
        return None;
    }
    let prompt_too = name == "fc.weight" || name.ends_with(".attn_k.weight") || name.ends_with(".attn_v.weight");
    Some(if prompt_too { GType::Q5K } else { want })
}

/// `input` (Unsloth's Q8_0 DSpark drafter) as `output` with its matrices in `want` (q4_k or q5_k)
pub fn draft_file(input: &Path, output: &Path, want: &str) -> Result<(), String> {
    let want = match want {
        "q4_k" | "Q4_K" => GType::Q4K,
        "q5_k" | "Q5_K" => GType::Q5K,
        x => return Err(format!("--type {x}: q4_k or q5_k")),
    };
    let f = Gguf::open(input).map_err(|x| x.0)?;
    if f.meta("general.architecture").and_then(|v| v.as_str()) != Some("dflash") {
        return Err("not a DSpark (dflash) drafter".into());
    }
    let new = |t: &Tensor| draft_type(&t.name, t.ty, t.shape[0], want);
    if !f.tensors.iter().any(|t| new(t).is_some()) {
        return Err("no Q8_0 matrices to re-quantize (made already?)".into());
    }
    let note = Value::Str(format!("nextsycl llm requant-draft --type {}: decode-only matrices {:?}, fc/attn_k/attn_v Q5K, markov_w1 Q8_0, from {}",
                                  if want == GType::Q4K { "q4_k" } else { "q5_k" }, want, input.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned())));
    let mut meta: Vec<(&str, Value)> = f.metadata.iter().filter(|(k, _)| k.as_str() != "nextsycl.requant").map(|(k, v)| (k.as_str(), v.clone())).collect();
    meta.push(("nextsycl.requant", note));
    let dir: Vec<(String, GType, Vec<u64>)> = f.tensors.iter().map(|t| (t.name.clone(), new(t).unwrap_or(t.ty), t.shape.clone())).collect();
    let mut w = Writer::create(output, &meta, &dir).map_err(|x| x.0)?;
    let (mut before, mut after) = (0u64, 0u64);
    for t in &f.tensors {
        let raw = f.read(t).map_err(|x| x.0)?;
        before += raw.len() as u64;
        let out = match new(t) {
            Some(GType::Q4K) => to_q4k(&raw, t.elements() as usize, From::Q8_0),
            Some(_) => to_q5k(&raw, t.elements() as usize, From::Q8_0),
            None => raw,
        };
        after += out.len() as u64;
        w.data(&out).map_err(|x| x.0)?;
    }
    w.finish().map_err(|x| x.0)?;
    println!("{}: tensors {:.2} GB -> {:.2} GB", output.display(), before as f64 / 1e9, after as f64 / 1e9);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_path_matrices_stay_where_to_half_reads_them() {
        let q4 = |n: &str, cols: u64| draft_type(n, GType::Q8_0, cols, GType::Q4K);
        assert_eq!(q4("blk.0.ffn_gate.weight", 6144), Some(GType::Q4K));
        assert_eq!(q4("blk.3.attn_output.weight", 8192), Some(GType::Q4K));
        assert_eq!(q4("markov_w2.weight", 256), Some(GType::Q4K));
        // fc, k and v fill the caches in prompt passes (to_half takes q5_K, not q4_K)
        assert_eq!(q4("fc.weight", 30720), Some(GType::Q5K));
        assert_eq!(q4("blk.1.attn_k.weight", 6144), Some(GType::Q5K));
        assert_eq!(q4("blk.1.attn_v.weight", 6144), Some(GType::Q5K));
        // markov_w1 is read on the host as Q8_0; floats and odd widths stay
        assert_eq!(q4("markov_w1.weight", 256), None);
        assert_eq!(draft_type("blk.0.attn_norm.weight", GType::F32, 6144, GType::Q4K), None);
        assert_eq!(q4("x.weight", 100), None);
    }
}
