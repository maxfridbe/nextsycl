//! A smaller DFlash drafter for Muse Glimmer 30B: `nextsycl llm requant-draft <dflash.gguf> <out.gguf> --type q4_k|q3_k|q2_k`.
//! The-freezer's drafter is Q4_K_M (1.63 GB: q4_K, with v and ffn_down in q6_K); the one-card Q8_0 cards have no room for
//! it. Its matrices are re-quantized from their own blocks (nextsycl_gguf::quant, ggml's reference quantizers, no importance
//! matrix) to the asked type - every 2-D tensor whose rows are whole 256-blocks; the norms stay float. The rest of the file
//! (metadata, tokenizer) is copied; `nextsycl.requant` says what was done. Deterministic: the same input gives the same bytes.

use std::path::Path;

use nextsycl_gguf::quant::{to_q2k, to_q3k, to_q4k, From};
use nextsycl_gguf::{writer::Writer, GType, Gguf, Tensor, Value};

/// What a drafter tensor of type `ty` and `shape` (outermost first: [rows, cols]) is read as for re-quantizing, or None to
/// copy it
fn source(ty: GType, shape: &[u64]) -> Option<From> {
    if shape.len() != 2 || !shape[1].is_multiple_of(256) {
        return None;
    }
    match ty {
        GType::Q8_0 => Some(From::Q8_0),
        GType::Q6K => Some(From::Q6K),
        GType::Q4K => Some(From::Q4K),
        GType::F16 => Some(From::F16),
        _ => None,
    }
}

/// The type `want` names
fn target(want: &str) -> Result<GType, String> {
    match want {
        "q4_k" | "Q4_K" => Ok(GType::Q4K),
        "q3_k" | "Q3_K" => Ok(GType::Q3K),
        "q2_k" | "Q2_K" => Ok(GType::Q2K),
        x => Err(format!("--type {x}: q4_k, q3_k or q2_k")),
    }
}

/// Is `f` Muse Glimmer's DFlash drafter (not MiniMax's DSpark, which has the Markov head, nor a DFlash2 / DSpark one)?
pub fn is_glimmer_dflash(f: &Gguf) -> bool {
    f.meta("general.architecture").and_then(|v| v.as_str()) == Some("dflash")
        && !f.tensors.iter().any(|t| t.name.contains("markov") || t.name.contains("selector") || t.name.contains("conv"))
}

/// `input` (a Muse Glimmer DFlash drafter) as `output` with its matrices in `want` (q4_k, q3_k or q2_k)
pub fn draft_file(input: &Path, output: &Path, want: &str) -> Result<(), String> {
    let want_ty = target(want)?;
    let f = Gguf::open(input).map_err(|x| x.0)?;
    if !is_glimmer_dflash(&f) {
        return Err("not a Muse Glimmer DFlash drafter".into());
    }
    let new = |t: &Tensor| source(t.ty, &t.shape).filter(|_| t.ty != want_ty);
    if !f.tensors.iter().any(|t| new(t).is_some()) {
        return Err(format!("no matrices to re-quantize (all {want} already?)"));
    }
    let note = Value::Str(format!("nextsycl llm requant-draft --type {want}: every matrix {want_ty:?} (ggml's reference quantizer), from {}",
                                  input.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned())));
    let mut meta: Vec<(&str, Value)> = f.metadata.iter().filter(|(k, _)| k.as_str() != "nextsycl.requant").map(|(k, v)| (k.as_str(), v.clone())).collect();
    meta.push(("nextsycl.requant", note));
    let dir: Vec<(String, GType, Vec<u64>)> = f.tensors.iter().map(|t| (t.name.clone(), if new(t).is_some() { want_ty } else { t.ty }, t.shape.clone())).collect();
    let mut w = Writer::create(output, &meta, &dir).map_err(|x| x.0)?;
    let (mut before, mut after) = (0u64, 0u64);
    for t in &f.tensors {
        let raw = f.read(t).map_err(|x| x.0)?;
        before += raw.len() as u64;
        let n = t.elements() as usize;
        let out = match new(t) {
            Some(from) => match want_ty {
                GType::Q4K => to_q4k(&raw, n, from),
                GType::Q3K => to_q3k(&raw, n, from),
                _ => to_q2k(&raw, n, from),
            },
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
    fn matrices_of_whole_blocks_are_requantized_and_the_rest_copied() {
        assert_eq!(source(GType::Q4K, &[4096, 6656]), Some(From::Q4K));
        assert_eq!(source(GType::Q6K, &[6656, 19968]), Some(From::Q6K));
        assert_eq!(source(GType::Q8_0, &[6656, 33280]), Some(From::Q8_0));
        // norms (vectors), float32 and widths that are not whole blocks stay
        assert_eq!(source(GType::F32, &[6656]), None);
        assert_eq!(source(GType::F32, &[4096, 6656]), None);
        assert_eq!(source(GType::Q4K, &[4096, 100]), None);
        assert_eq!(target("q2_k"), Ok(GType::Q2K));
        assert_eq!(target("Q3_K"), Ok(GType::Q3K));
        assert!(target("q5_k").is_err());
    }
}
