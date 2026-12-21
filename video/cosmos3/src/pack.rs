//! The packed transformer (`nextsycl video cosmos3-pack INDEX.json OUT.safetensors`, a model card's `make`):
//! Cosmos3's transformer (the official bfloat16 shards, 30 GB, beside their index) packed into the one file the engine
//! reads (14.6 GB): every matrix of the 36 MoT decoder layers and the token embedding as int8 per output row over a
//! float32 scale (`<name>` I8, `<name>_scale` F32 [rows]: scale max|w| / 127, values rounded half to even -
//! reference/cosmos3/ref.py `--weights int8` rounds them the same way), everything else as the shards have it; the
//! reasoner's lm_head and the action heads are left out (this engine makes clips: no text out, no actions). The same
//! bytes on every machine. Pure CPU.

use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::Path;

use nextsycl_gguf::safetensors::SafeTensors;

/// Whether the packed file keeps this tensor (the reasoner's head and the action heads go)
fn keep(name: &str) -> bool {
    !(name.starts_with("lm_head.") || name.starts_with("action_"))
}

/// Whether it is stored as int8 rows
fn quantized(name: &str, shape: &[u64]) -> bool {
    shape.len() == 2 && (name.starts_with("layers.") || name == "embed_tokens.weight")
}

/// int8 rows of a [rows, cols] float32 matrix and the rows' scales (the reference's int8_round)
pub fn int8_rows(w: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; rows * cols];
    let mut s = vec![0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..][..cols];
        let m = row.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        let m = if m > 0.0 { m } else { 1.0 };
        s[r] = m;
        for (o, v) in q[r * cols..][..cols].iter_mut().zip(row) {
            *o = (v / m).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, s)
}

struct Out {
    name: String,
    src: String,
    dtype: &'static str,
    shape: Vec<u64>,
    bytes: u64,
    scale_of: Option<String>,
}

/// Pack the shards the index names (`transformer/diffusion_pytorch_model.safetensors.index.json`) into `out`
pub fn pack(index: &Path, out: &Path, log: &mut dyn FnMut(String)) -> Result<(), String> {
    let dir = index.parent().ok_or("the index's folder")?;
    let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(index).map_err(|e| format!("{}: {e}", index.display()))?)
        .map_err(|e| format!("the index: {e}"))?;
    let map = idx["weight_map"].as_object().ok_or("the index has no weight_map")?;
    let mut shards: BTreeMap<String, SafeTensors> = BTreeMap::new();
    for f in map.values().filter_map(|v| v.as_str()) {
        if !shards.contains_key(f) {
            shards.insert(f.to_string(), SafeTensors::open(&dir.join(f)).map_err(|e| e.0)?);
        }
    }
    let mut plan: Vec<Out> = Vec::new();
    let mut names: Vec<&String> = map.keys().collect();
    names.sort();
    for n in names {
        if !keep(n) {
            continue;
        }
        let f = map[n].as_str().unwrap_or_default();
        let t = shards[f].need(n).map_err(|e| e.0)?;
        if quantized(n, &t.shape) {
            plan.push(Out { name: n.clone(), src: f.into(), dtype: "I8", shape: t.shape.clone(), bytes: t.elements(), scale_of: None });
            plan.push(Out { name: format!("{n}_scale"), src: f.into(), dtype: "F32", shape: vec![t.shape[0]], bytes: t.shape[0] * 4,
                            scale_of: Some(n.clone()) });
        } else {
            let dt: &'static str = match t.dtype.as_str() {
                "BF16" => "BF16",
                "F32" => "F32",
                "F16" => "F16",
                d => return Err(format!("{n}: {d}")),
            };
            plan.push(Out { name: n.clone(), src: f.into(), dtype: dt, shape: t.shape.clone(), bytes: t.bytes, scale_of: None });
        }
    }
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for o in &plan {
        header.insert(o.name.clone(), serde_json::json!({"dtype": o.dtype, "shape": o.shape, "data_offsets": [at, at + o.bytes]}));
        at += o.bytes;
    }
    header.insert("__metadata__".into(), serde_json::json!({"format": "pt", "packed_by": "nextsycl cosmos3pack: int8 rows (scale max|w|/127, half to even)"}));
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap_or_default();
    while !(8 + h.len()).is_multiple_of(8) {
        h.push(b' ');
    }
    let tmp = out.with_extension("part");
    let mut w = BufWriter::with_capacity(64 << 20, std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?);
    let wr = |w: &mut BufWriter<std::fs::File>, b: &[u8]| w.write_all(b).map_err(|e| format!("writing: {e}"));
    wr(&mut w, &(h.len() as u64).to_le_bytes())?;
    wr(&mut w, &h)?;
    let t0 = std::time::Instant::now();
    let mut last_scales: Option<(String, Vec<f32>)> = None;
    for (i, o) in plan.iter().enumerate() {
        let st = &shards[&o.src];
        if let Some(of) = &o.scale_of {
            let (n, s) = last_scales.take().ok_or_else(|| format!("{}: no scales", o.name))?;
            if &n != of {
                return Err(format!("{}: scales of {n}", o.name));
            }
            wr(&mut w, &s.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            continue;
        }
        if o.dtype == "I8" {
            let v = st.f32(&o.name).map_err(|e| e.0)?;
            let (rows, cols) = (o.shape[0] as usize, o.shape[1] as usize);
            let (q, s) = int8_rows(&v, rows, cols);
            // SAFETY: i8 and u8 have the same size and alignment.
            wr(&mut w, unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q.len()) })?;
            last_scales = Some((o.name.clone(), s));
        } else {
            let t = st.need(&o.name).map_err(|e| e.0)?;
            wr(&mut w, &st.read(t).map_err(|e| e.0)?)?;
        }
        if i % 40 == 0 {
            log(format!("  {}/{} {} ({:.0} s)", i, plan.len(), o.name, t0.elapsed().as_secs_f64()));
        }
    }
    w.flush().map_err(|e| format!("writing: {e}"))?;
    drop(w);
    std::fs::rename(&tmp, out).map_err(|e| format!("{}: {e}", out.display()))?;
    log(format!("cosmos3-pack: {} tensors, {:.2} GB -> {} in {:.0} s", plan.len(), (8 + h.len() as u64 + at) as f64 / 1e9, out.display(),
                t0.elapsed().as_secs_f64()));
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn rows_round_half_to_even_over_max_by_127() {
        let (q, s) = super::int8_rows(&[127.0, -2.5, 0.5, 0.0, 0.0, 0.0], 2, 3);
        assert_eq!(s[0], 1.0);
        assert_eq!(q[0], 127);
        assert_eq!(q[1], -2); // -2.5 -> -2 (half to even)
        assert_eq!(q[2], 0); // 0.5 -> 0
        assert_eq!(s[1], 1.0);
        assert_eq!(&q[3..], &[0, 0, 0]);
    }
}
