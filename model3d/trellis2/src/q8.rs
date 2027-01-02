//! A float32 flow made smaller, two ways. `nextsycl model3d flow-f16 IN.safetensors OUT.gguf` stores its matrices in
//! half, rounded as the engine rounds them when it loads the float32 file, and the rest (what the engine keeps in
//! float32) as it is: the card holds the same bits either way, from half the file and without the conversion at each
//! load. The other is a flow as a Q8_0 GGUF (`nextsycl model3d flow-q8 IN.safetensors OUT.gguf`): Pixal3D's
//! multi-view flows ship as float32 safetensors (5.4 GB each, 22 GB for the four); stored the way Aero-Ex stores the
//! single-view ones (ComfyUI-GGUF's layout: arch "flux", the original tensor names, every matrix Q8_0, a matrix whose
//! rows are too narrow for Q8_0's 32-value blocks reshaped to rows of 256 with its shape in
//! `comfy.gguf.orig_shape.<name>`) they are 1.5 GB, read straight onto the card as the engine keeps Q8_0 (no conversion
//! at load). The rest - biases, the modulations, the norms' weights and the RMS norms' gammas - stays float32 (Aero-Ex's
//! files have the gammas in half; the float32 source keeps them exact here); a tensor of another type (the sparse
//! structure flow's complex `rope_phases` buffer, which the engine computes itself) is left out.
//!
//! Q8_0 is ggml's `quantize_row_q8_0_ref`: per 32 values d = max|x| / 127 (stored as half), q = round(x / d) half away
//! from zero. The same bytes on every machine (a card can check a SHA-256). Pure CPU, one tensor in memory at a
//! time.

use std::path::Path;

use nextsycl_core::{Error, Result};
use nextsycl_gguf::safetensors::SafeTensors;
use nextsycl_gguf::writer::Writer;
use nextsycl_gguf::{GType, Value};

use crate::w::ge;

/// Q8_0 blocks of `x` (a multiple of 32 values): ggml's reference quantizer
pub fn q8_0(x: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.len() / 32 * 34);
    for b in x.chunks_exact(32) {
        let amax = b.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend(nextsycl_gguf::quant::f32_to_f16(d).to_le_bytes());
        out.extend(b.iter().map(|v| (v * id).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    out
}

/// How a tensor is stored: Q8_0 with the shape it is written in (its own, or rows of 256), half, or float32
#[derive(Debug, PartialEq)]
enum Store {
    Q8 { shape: Vec<u64>, reshaped: bool },
    F16,
    F32,
}

/// A matrix (`.weight`, two dimensions or more, 1,024 values or more) is Q8_0: as it is when its rows are whole 32-value
/// blocks, else as rows of 256 when its values fill them; everything else float32
fn store(name: &str, shape: &[u64]) -> Store {
    let n: u64 = shape.iter().product();
    if !name.ends_with(".weight") || shape.len() < 2 || n < 1024 {
        return Store::F32;
    }
    let last = *shape.last().unwrap_or(&0);
    if last.is_multiple_of(32) {
        Store::Q8 { shape: shape.to_vec(), reshaped: false }
    } else if n.is_multiple_of(256) {
        Store::Q8 { shape: vec![n / 256, 256], reshaped: true }
    } else {
        Store::F32
    }
}

/// The matrices the engine keeps on the card in half are stored in half; the timestep and modulation layers' it computes
/// with on the host (`dit::HostLin`), and everything that is not a matrix, float32
fn store_half(name: &str, shape: &[u64]) -> Store {
    let host = name.starts_with("t_embedder.") || name.starts_with("adaLN_modulation.");
    if name.ends_with(".weight") && shape.len() >= 2 && !host { Store::F16 } else { Store::F32 }
}

/// `src` (a TRELLIS.2 / Pixal3D flow's float safetensors) into `out` as Q8_0
pub fn flow_q8(src: &Path, out: &Path, log: &mut dyn FnMut(String)) -> Result<()> {
    convert(src, out, store, 7, log)
}

/// `src` (a TRELLIS.2 / Pixal3D flow's float32 safetensors) into `out` in half
pub fn flow_f16(src: &Path, out: &Path, log: &mut dyn FnMut(String)) -> Result<()> {
    convert(src, out, store_half, 1, log)
}

/// `src` into `out`, each tensor stored as `how` says (`ftype`: GGUF's name for the file's main type)
fn convert(src: &Path, out: &Path, how: fn(&str, &[u64]) -> Store, ftype: u64, log: &mut dyn FnMut(String)) -> Result<()> {
    let t0 = std::time::Instant::now();
    let st = SafeTensors::open(src).map_err(ge)?;
    if st.tensor("blocks.0.modulation").is_none() {
        return Err(Error(format!("{}: not a TRELLIS flow (no blocks.0.modulation)", src.display())));
    }
    let mut names: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
    names.sort_unstable();
    let mut dir = Vec::new();
    let mut plan = Vec::new();
    let mut meta: Vec<(String, Value)> = Vec::new();
    let mut skipped = Vec::new();
    for name in names {
        let t = st.tensor(name).expect("listed");
        if !matches!(t.dtype.as_str(), "F32" | "F16" | "BF16") {
            skipped.push(format!("{name} ({})", t.dtype));
            continue;
        }
        let s = how(name, &t.shape);
        match &s {
            Store::Q8 { shape, reshaped } => {
                if *reshaped {
                    meta.push((format!("comfy.gguf.orig_shape.{name}"), Value::Array(t.shape.iter().map(|d| Value::I(*d as i64)).collect())));
                }
                dir.push((name.to_string(), GType::Q8_0, shape.clone()));
            }
            Store::F16 => dir.push((name.to_string(), GType::F16, t.shape.clone())),
            Store::F32 => dir.push((name.to_string(), GType::F32, t.shape.clone())),
        }
        plan.push((name, s));
    }
    let file = src.file_name().map_or_else(String::new, |f| f.to_string_lossy().into_owned());
    let mut head: Vec<(&str, Value)> = vec![("general.architecture", Value::Str("flux".into())), ("general.quantization_version", Value::U(2)),
                                            ("general.file_type", Value::U(ftype)), ("nextsycl.converted_from", Value::Str(file))];
    head.extend(meta.iter().map(|(k, v)| (k.as_str(), v.clone())));
    let mut w = Writer::create(out, &head, &dir).map_err(ge)?;
    let (mut q8, mut f16s, mut f32s) = (0usize, 0usize, 0usize);
    for (name, s) in &plan {
        let v = st.f32(name).map_err(ge)?;
        match s {
            Store::Q8 { .. } => {
                w.data(&q8_0(&v)).map_err(ge)?;
                q8 += 1;
            }
            Store::F16 => {
                w.data(&crate::w::half_bytes(&v)).map_err(ge)?;
                f16s += 1;
            }
            Store::F32 => {
                w.data(&crate::w::f32_bytes(&v)).map_err(ge)?;
                f32s += 1;
            }
        }
    }
    w.finish().map_err(ge)?;
    let bytes = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
    log(format!("{}: {} matrices {}, {f32s} tensors float32{} - {:.2} GB in {:.1} s", out.display(), q8 + f16s, if f16s > 0 { "half" } else { "Q8_0" },
                if skipped.is_empty() { String::new() } else { format!(", left out: {}", skipped.join(", ")) }, bytes as f64 / 1e9, t0.elapsed().as_secs_f64()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_is_ggmls_reference() {
        let mut x: Vec<f32> = (0..32).map(|i| (i as f32 - 15.5) * 0.1).collect();
        x[3] = 2.5;
        let b = q8_0(&x);
        assert_eq!(b.len(), 34);
        let d = nextsycl_gguf::safetensors::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        assert!((d - 2.5 / 127.0).abs() < 1e-5);
        assert_eq!(b[2 + 3] as i8, 127);
        // -1.55 / (2.5 / 127) = -78.74 -> -79; 0.05 / d = 2.54 -> 3; ties go away from zero
        assert_eq!(b[2] as i8, -79);
        assert_eq!(b[2 + 16] as i8, 3);
        let tie = q8_0(&[[127.0f32, 0.5].as_slice(), &[0.0; 30]].concat());
        assert_eq!((tie[2] as i8, tie[3] as i8), (127, 1));
        assert!(q8_0(&[0.0; 32])[2..].iter().all(|q| *q == 0));
        // what the engine reads back (w::floats) is within half a step of each value
        let back = crate::w::floats("t", GType::Q8_0, &b).unwrap();
        assert!(x.iter().zip(&back).all(|(a, r)| (a - r).abs() <= d * 0.6));
    }

    #[test]
    fn matrices_are_q8_0_and_narrow_ones_reshaped() {
        assert_eq!(store("blocks.0.mlp.mlp.0.weight", &[8192, 1536]), Store::Q8 { shape: vec![8192, 1536], reshaped: false });
        assert_eq!(store("input_layer.weight", &[1536, 8]), Store::Q8 { shape: vec![48, 256], reshaped: true });
        assert_eq!(store("input_layer.weight", &[1536, 32]), Store::Q8 { shape: vec![1536, 32], reshaped: false });
        assert_eq!(store("out_layer.weight", &[8, 1536]), Store::Q8 { shape: vec![8, 1536], reshaped: false });
        assert_eq!(store("blocks.0.self_attn.q_rms_norm.gamma", &[12, 128]), Store::F32);
        assert_eq!(store("blocks.0.modulation", &[9216]), Store::F32);
        assert_eq!(store("blocks.0.norm2.weight", &[1536]), Store::F32);
        assert_eq!(store("x.weight", &[3, 7]), Store::F32);
    }

    #[test]
    fn a_half_flow_keeps_in_float32_what_the_host_computes_with() {
        assert_eq!(store_half("blocks.0.mlp.mlp.0.weight", &[8192, 1536]), Store::F16);
        assert_eq!(store_half("input_layer.weight", &[1536, 8]), Store::F16);
        assert_eq!(store_half("t_embedder.mlp.0.weight", &[1536, 256]), Store::F32);
        assert_eq!(store_half("adaLN_modulation.1.weight", &[9216, 1536]), Store::F32);
        assert_eq!(store_half("blocks.0.norm2.weight", &[1536]), Store::F32);
        assert_eq!(store_half("blocks.0.self_attn.q_rms_norm.gamma", &[12, 128]), Store::F32);
    }
}
