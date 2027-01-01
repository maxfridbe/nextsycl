//! Basalt's model file (`.basalt`, magic `BASALTMF`; Jesús Gulfo's Basalt, github.com/jesdga95/basalt, and its ROCm fork
//! dardeaw/basalt-rocm, both MIT: include/basalt/core/model_format.hpp describes the format - this reader is our own): a 64 KiB header with a table
//! of named sections, each at a multiple of 2 MiB; `meta` is JSON (the source GGUF's metadata, where each tensor lies).
//! Read here as a [`crate::Gguf`]: the metadata as GGUF metadata, every tensor of the sections a language engine reads as a
//! tensor of the file at its absolute offset, under the names the pack uses. Forms GGUF has no type for:
//!
//! - int8 rows (`dense_i8`, `head_i8`): the codes `NAME` as I8 `[rows][cols]`, one float32 scale a row as `NAME.scales`
//! - FP8 rows (`hc_fp8`): the codes `NAME` as [`GType::E4M3`] `[rows][cols]`, one BF16 scale a row as `NAME.scales`
//! - a layer's routed experts: `blk.N.ffn_exps.blob`, I8 `[experts][bytes]` - an expert's gate, up and down as NVFP4 blocks,
//!   then float32 {s_gate, s_up, s_down, 0}; the draft layer's (`mtp.experts.blob`): Q2_0's codes and
//!   scales in planes (llm/qwen4 `q2_blocks`), no tail
//! - the draft layer's dense tensors: `mtp.` + their name in `mtp/dense.index`
//! - NVFP4 matrices as planes (its code 45, Muse Glimmer's): [`GType::Nvfp4Planes`] `[rows][cols]` ([`planes`]), their float32
//!   scale a tensor of its own (`NAME.scale`)
//!
//! A pack names its model as Basalt does; where the GGUF of the same model has other names for the same settings they are
//! given those too (`as_gguf`: Muse Glimmer's), so that one engine reads both.
//!
//! The file is a download: every offset and size is checked against the header, the sections and the file's length here,
//! once, before anything is read through it. Not read: packs in several parts, the vision tower (its tensors, `v.*`, are left out).

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::{Error, GType, Gguf, Result, Tensor, Value};

pub const MAGIC: &[u8; 8] = b"BASALTMF";
const HEADER: usize = 64 << 10;
const FIRST: usize = 64;
const ENTRY: usize = 128;
const ALIGN: u64 = 2 << 20;
/// the largest text section read into memory (`meta` holds the tokenizer: 12 MB in Qwen4-35B-A3B's)
const TEXT_MAX: u64 = 256 << 20;

/// Whether the file at `path` starts with the format's magic
pub fn is_basalt(path: &Path) -> bool {
    let mut b = [0u8; 8];
    File::open(path).and_then(|f| f.read_exact_at(&mut b, 0)).is_ok() && &b == MAGIC
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut v = [0u8; 8];
    v.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(v)
}

/// The section table: name -> (absolute offset, bytes), checked against the file's length
fn sections(head: &[u8], len: u64) -> Result<BTreeMap<String, (u64, u64)>> {
    let bad = |m: String| Error(format!("basalt: {m}"));
    if head.len() < HEADER || &head[..8] != MAGIC {
        return Err(bad("not a .basalt model file".into()));
    }
    let (version, n, file_bytes) = (u32_at(head, 8), u32_at(head, 12) as usize, u64_at(head, 16));
    if version != 2 && version != 3 {
        return Err(bad(format!("version {version}; 2 and 3 are read")));
    }
    if head[24] != 0 || head[25] != 0 {
        return Err(bad("a pack in several parts is not read".into()));
    }
    if n > (HEADER - FIRST) / ENTRY {
        return Err(bad(format!("{n} sections do not fit the header")));
    }
    if file_bytes > len {
        return Err(bad(format!("truncated: {len} of {file_bytes} bytes")));
    }
    let mut out = BTreeMap::new();
    for i in 0..n {
        let e = &head[FIRST + i * ENTRY..FIRST + (i + 1) * ENTRY];
        let end = e[..64].iter().position(|b| *b == 0).unwrap_or(64);
        let name = std::str::from_utf8(&e[..end]).map_err(|_| bad(format!("section {i}: its name is not text")))?.to_string();
        let (off, bytes) = (u64_at(e, 64), u64_at(e, 72));
        if name.is_empty() || off < HEADER as u64 || off % ALIGN != 0 || off.checked_add(bytes).is_none_or(|x| x > file_bytes) {
            return Err(bad(format!("section {name:?}: {bytes} bytes at {off} are not inside the file")));
        }
        if e[112] != 0 {
            return Err(bad(format!("section {name}: in another part")));
        }
        if out.insert(name.clone(), (off, bytes)).is_some() {
            return Err(bad(format!("section {name} appears twice")));
        }
    }
    // (sections share no byte: two names for one range would be a crafted file)
    let mut v: Vec<(u64, u64)> = out.values().copied().filter(|x| x.1 > 0).collect();
    v.sort_unstable();
    if v.windows(2).any(|w| w[0].0 + w[0].1 > w[1].0) {
        return Err(bad("two sections overlap".into()));
    }
    Ok(out)
}

fn value(v: &serde_json::Value) -> Option<Value> {
    Some(match v {
        serde_json::Value::Bool(b) => Value::Bool(*b),
        serde_json::Value::Number(n) => match (n.as_u64(), n.as_i64(), n.as_f64()) {
            (Some(u), _, _) => Value::U(u),
            (None, Some(i), _) => Value::I(i),
            (None, None, Some(f)) => Value::F(f),
            _ => return None,
        },
        serde_json::Value::String(s) => Value::Str(s.clone()),
        serde_json::Value::Array(a) => Value::Array(a.iter().map(value).collect::<Option<_>>()?),
        _ => return None,
    })
}

/// The tensors being collected: each placed inside its section
struct Out {
    tensors: Vec<Tensor>,
}

impl Out {
    /// `bytes` of `ty` at `at` in section `sec` = (offset, bytes), as tensor `name` of `shape`
    fn put(&mut self, sec: (u64, u64), at: u64, name: String, ty: GType, shape: Vec<u64>) -> Result<()> {
        let n = shape.iter().try_fold(1u64, |a, d| a.checked_mul(*d)).ok_or_else(|| Error(format!("basalt: {name}: its shape {shape:?}")))?;
        let bytes = ty.bytes(n).ok_or_else(|| Error(format!("basalt: {name}: {n} values are not whole {} blocks", ty.name())))?;
        if n == 0 || at.checked_add(bytes).is_none_or(|x| x > sec.1) {
            return Err(Error(format!("basalt: {name}: {bytes} bytes at {at} run past its section's {}", sec.1)));
        }
        self.tensors.push(Tensor { name, ty, shape, shard: 0, offset: sec.0 + at, bytes });
        Ok(())
    }
}

/// The lines of an index section that are not comments, each as its words
fn rows(text: &str) -> impl Iterator<Item = Vec<&str>> {
    text.lines().filter(|l| !l.starts_with('#')).map(|l| l.split_whitespace().collect::<Vec<_>>()).filter(|w| !w.is_empty())
}

/// NVFP4 as planes (Basalt's `NVFP4_PLANES`): a matrix `[rows][cols]`, rows a multiple of 128 and cols of 64, as the codes
/// `[rows][cols / 2]` (byte b: value 2 b in the low nibble, 2 b + 1 in the high one), then a UE4M3 scale for each 16 values of a row,
/// those in tiles of 128 rows x 4 scales
pub mod planes {
    pub fn fits(rows: usize, cols: usize) -> bool {
        rows > 0 && cols > 0 && rows.is_multiple_of(128) && cols.is_multiple_of(64)
    }
    /// Where the scales begin
    pub fn scales_at(rows: usize, cols: usize) -> usize {
        rows * cols / 2
    }
    /// The scale of row r's values 16 g .. 16 g + 15, from there
    pub fn scale_index(r: usize, g: usize, cols: usize) -> usize {
        ((r / 128) * (cols / 64) + g / 4) * 512 + (r % 32) * 16 + (r % 128) / 32 * 4 + g % 4
    }
    /// A row (`codes` its cols / 2 bytes, `scale(g)` its scales) as ggml's NVFP4 blocks: a block's four scales, then its 32 code
    /// bytes, sub-block s's value j in the low nibble of byte 8 s + j and its value j + 8 in the high one
    pub fn row_blocks(codes: &[u8], scale: impl Fn(usize) -> u8, out: &mut [u8]) {
        // 8 nibbles, the lowest first, each to a byte
        let spread = |x: u32| {
            let x = u64::from(x);
            let x = (x | x << 16) & 0x0000_ffff_0000_ffff;
            let x = (x | x << 8) & 0x00ff_00ff_00ff_00ff;
            (x | x << 4) & 0x0f0f_0f0f_0f0f_0f0f
        };
        for (b, (o, c)) in out.chunks_exact_mut(36).zip(codes.chunks_exact(32)).enumerate() {
            for s in 0..4 {
                o[s] = scale(4 * b + s);
                let u = |i: usize| u32::from_le_bytes([c[8 * s + i], c[8 * s + i + 1], c[8 * s + i + 2], c[8 * s + i + 3]]);
                o[4 + 8 * s..12 + 8 * s].copy_from_slice(&(spread(u(0)) | spread(u(4)) << 4).to_le_bytes());
            }
        }
    }
}

/// A model's settings under the names its GGUF has them by, beside the pack's own, where Basalt's differ: Muse Glimmer's
/// (llama.cpp's `muse-glimmer`; its `llama4` pre-tokenizer; the end-of-turn token by its name)
fn as_gguf(m: &mut BTreeMap<String, Value>) {
    if m.get("general.architecture").and_then(Value::as_str) != Some("museglimmer") {
        return;
    }
    let own: Vec<(String, Value)> = m.iter().filter_map(|(k, v)| k.strip_prefix("museglimmer.").map(|r| (r.to_string(), v.clone()))).collect();
    for (k, v) in own {
        let k = if k == "output_multiplier" { "logit_scale".to_string() } else { k };
        m.entry(format!("muse-glimmer.{k}")).or_insert(v);
    }
    m.insert("general.architecture".into(), Value::Str("muse-glimmer".into()));
    m.insert("tokenizer.ggml.pre".into(), Value::Str("llama4".into()));
    let eot = m.get("tokenizer.ggml.tokens").and_then(Value::as_array).and_then(|t| t.iter().position(|x| x.as_str() == Some("<|eot|>")));
    if let Some(i) = eot {
        m.entry("tokenizer.ggml.eot_token_id".into()).or_insert(Value::U(i as u64));
    }
}

/// Muse Glimmer's drafter as its pack holds it (`dflash.*`: Meta's DFlash 2, the matrices NVFP4 planes, fc cut into a block of columns
/// a target layer - `fc.0`, `fc.1`, .. -, the convolutions and the selector BF16), under the names and settings of the GGUF of it
/// (llama.cpp's `dflash`); None: a pack without one
pub fn drafter(g: &Gguf) -> Result<Option<Gguf>> {
    let own = |k: &str| g.arch_meta(&format!("dflash.{k}")).cloned();
    if g.tensor("dflash.fc.0.weight").is_none() || own("block_count").is_none() {
        return Ok(None);
    }
    let mut m = BTreeMap::new();
    m.insert("general.architecture".to_string(), Value::Str("dflash".into()));
    for (k, from) in [("block_count", "block_count"), ("block_size", "block_size"), ("feed_forward_length", "feed_forward_length"), ("attention.head_count", "attention.head_count"),
                      ("attention.head_count_kv", "attention.head_count_kv"), ("attention.key_length", "attention.key_length"),
                      ("attention.layer_norm_rms_epsilon", "attention.layer_norm_rms_epsilon"), ("attention.sliding_window", "sliding_window"), ("rope.freq_base", "rope.freq_base"),
                      ("conv_kernel_size", "conv_kernel"), ("conv_group_size", "conv_group"), ("selector_rank", "selector_rank"), ("selector_top_k", "selector_top_k")] {
        if let Some(v) = own(from) {
            m.insert(format!("dflash.{k}"), v);
        }
    }
    if let Some(v) = g.arch_meta("embedding_length") {
        m.insert("dflash.embedding_length".into(), v.clone());
    }
    // (the pack names the layers whose outputs it reads; the GGUF the layers those go into)
    if let Some(v) = own("target_layers").as_ref().and_then(Value::as_array) {
        m.insert("dflash.target_layers".into(), Value::Array(v.iter().filter_map(Value::as_u64).map(|l| Value::U(l + 1)).collect()));
    }
    if let Some(v) = own("mask_token_id") {
        m.insert("tokenizer.ggml.mask_token_id".into(), v);
    }
    let name = |n: &str| -> String {
        match n {
            "hidden_norm.weight" => return "enc.output_norm.weight".into(),
            "norm.weight" => return "output_norm.weight".into(),
            "selector.hidden.weight" => return "selector_hidden.weight".into(),
            "selector.pred" => return "selector_predecessor.weight".into(),
            "selector.succ" => return "selector_successor.weight".into(),
            _ => {}
        }
        n.replace(".post_attention_norm.", ".ffn_norm.").replace("_conv.base", "_conv_base").replace("_conv.weight", "_conv_proj.weight")
    };
    let tensors: Vec<Tensor> = g.tensors.iter().filter_map(|t| t.name.strip_prefix("dflash.").map(|n| Tensor { name: name(n), ..t.clone() })).collect();
    let mut index = BTreeMap::new();
    for (i, t) in tensors.iter().enumerate() {
        if index.insert(t.name.clone(), i).is_some() {
            return Err(Error(format!("the pack's drafter: tensor {} appears twice", t.name)));
        }
    }
    let files = g.paths.iter().map(|p| File::open(p).map_err(|e| Error(format!("{}: {e}", p.display())))).collect::<Result<Vec<_>>>()?;
    Ok(Some(Gguf { paths: g.paths.clone(), version: g.version, metadata: m, tensors, index, files }))
}

/// The pack at `path` as (its version, GGUF metadata, tensors at absolute offsets)
pub(crate) fn read(path: &Path) -> Result<(u32, BTreeMap<String, Value>, Vec<Tensor>)> {
    let at = |m: String| Error(format!("{}: {m}", path.display()));
    let f = File::open(path).map_err(|e| at(e.to_string()))?;
    let len = f.metadata().map_err(|e| at(e.to_string()))?.len();
    let mut head = vec![0u8; HEADER];
    f.read_exact_at(&mut head, 0).map_err(|e| at(format!("reading the header: {e}")))?;
    let secs = sections(&head, len).map_err(|e| at(e.0))?;
    let sec = |n: &str| secs.get(n).copied().ok_or_else(|| at(format!("no section {n}")));
    let text = |n: &str| -> Result<String> {
        let (o, b) = sec(n)?;
        if b > TEXT_MAX {
            return Err(at(format!("section {n}: {b} bytes of text")));
        }
        let mut v = vec![0u8; b as usize];
        f.read_exact_at(&mut v, o).map_err(|e| at(format!("reading {n}: {e}")))?;
        String::from_utf8(v).map_err(|_| at(format!("section {n} is not text")))
    };
    let meta: serde_json::Value = serde_json::from_str(&text("meta")?).map_err(|e| at(format!("meta: {e}")))?;
    let mut metadata = BTreeMap::new();
    for (k, v) in meta.get("gguf_kv").and_then(|v| v.as_object()).ok_or_else(|| at("meta has no gguf_kv".into()))? {
        if let Some(v) = value(v) {
            metadata.insert(k.clone(), v);
        }
    }
    if let Some(n) = meta.get("name").and_then(|v| v.as_str()) {
        metadata.entry("general.name".to_string()).or_insert_with(|| Value::Str(n.to_string()));
    }
    as_gguf(&mut metadata);
    let mut out = Out { tensors: Vec::new() };
    let num = |v: &serde_json::Value, k: &str, name: &str| v.get(k).and_then(|x| x.as_u64()).ok_or_else(|| at(format!("meta: {name} has no {k}")));

    // the source file's own tensors, as stored
    if let Some(ts) = meta.get("tensors").and_then(|v| v.as_object()) {
        let g = sec("gguf")?;
        for (name, t) in ts {
            // (the vision tower, in forms of its own: not read)
            if name.starts_with("v.") {
                continue;
            }
            let code = num(t, "type_id", name)?;
            // (45 is Basalt's own number)
            let ty = if code == 45 { Some(GType::Nvfp4Planes) } else { u32::try_from(code).ok().and_then(GType::from_code) };
            let ty = ty.ok_or_else(|| at(format!("{name}: type {code}")))?;
            let mut shape: Vec<u64> = t.get("shape").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
            shape.reverse();
            if ty == GType::Nvfp4Planes && !(shape.len() == 2 && planes::fits(shape[0] as usize, shape[1] as usize)) {
                return Err(at(format!("{name}: NVFP4 planes of {shape:?}; rows of a multiple of 128 and columns of 64 are read")));
            }
            out.put(g, num(t, "offset", name)?, name.clone(), ty, shape)?;
        }
    }
    // the dense pool: float32 (kind 2), BF16 (4) and F16 (5) tensors; a row without bytes is served by another section
    if secs.contains_key("dense.index") {
        let d = sec("dense")?;
        for w in rows(&text("dense.index")?) {
            let n = |i: usize| w.get(i).and_then(|x| x.parse::<u64>().ok()).ok_or_else(|| at(format!("dense.index: {:?}", w.first())));
            let (kind, off, bytes, ne0, ne1) = (n(2)?, n(3)?, n(4)?, n(7)?, n(8)?);
            if bytes == 0 {
                continue;
            }
            let ty = match kind {
                2 => GType::F32,
                4 => GType::BF16,
                5 => GType::F16,
                k => return Err(at(format!("dense.index: {} of kind {k}", w[0]))),
            };
            let shape = if ne1 == 0 { vec![ne0] } else { vec![ne1, ne0] };
            out.put(d, off, w[0].to_string(), ty, shape)?;
            if out.tensors.last().is_some_and(|t| t.bytes != bytes) {
                return Err(at(format!("dense.index: {}: {bytes} bytes for {ne1} x {ne0}", w[0])));
            }
        }
    }
    // int8 rows and FP8 rows: codes and a scale a row
    let coded = |out: &mut Out, s: (u64, u64), name: &str, ty: GType, rows: u64, cols: u64, codes: u64, scales: u64| -> Result<()> {
        out.put(s, codes, name.to_string(), ty, vec![rows, cols])?;
        out.put(s, scales, format!("{name}.scales"), if ty == GType::I8 { GType::F32 } else { GType::BF16 }, vec![rows])
    };
    if let Some(d) = meta.get("dense_i8") {
        if d.get("scale").and_then(|v| v.as_str()) != Some("fp32") {
            return Err(at("dense_i8: a scale that is not fp32".into()));
        }
        let s = sec("dense_i8")?;
        for (name, t) in d.get("tensors").and_then(|v| v.as_object()).ok_or_else(|| at("dense_i8 names no tensors".into()))? {
            // (a copy of a tensor the dense pool has too - the indexer's projections: the pool's BF16 is the one read)
            if out.tensors.iter().any(|x| x.name == *name) {
                continue;
            }
            coded(&mut out, s, name, GType::I8, num(t, "out", name)?, num(t, "in", name)?, num(t, "offset", name)?, num(t, "scales_offset", name)?)?;
        }
    }
    if let Some(h) = meta.get("head_i8") {
        coded(&mut out, sec("head_i8")?, "output.weight", GType::I8, num(h, "out", "head_i8")?, num(h, "in", "head_i8")?, 0, num(h, "scales_offset", "head_i8")?)?;
    }
    if let Some(h) = meta.get("hc_fp8") {
        let s = sec("hc_fp8")?;
        for (name, t) in h.get("tensors").and_then(|v| v.as_object()).ok_or_else(|| at("hc_fp8 names no tensors".into()))? {
            coded(&mut out, s, name, GType::E4M3, num(t, "rows", name)?, num(t, "cols", name)?, num(t, "codes", name)?, num(t, "scales", name)?)?;
        }
    }
    // the routed experts: a layer's blobs one after another
    let n_expert = metadata.iter().find(|(k, _)| k.ends_with(".expert_count")).and_then(|(_, v)| v.as_u64()).unwrap_or(0);
    if secs.contains_key("experts.layout") {
        let x = sec("experts")?;
        for w in rows(&text("experts.layout")?) {
            let n: Vec<u64> = w.iter().filter_map(|v| v.parse().ok()).collect();
            let [layer, gu, d, off, bytes] = n[..] else { return Err(at(format!("experts.layout: {w:?}"))) };
            if gu != 40 || d != 40 {
                return Err(at(format!("experts.layout: layer {layer} of types {gu} / {d}; NVFP4 (40) is read")));
            }
            out.put(x, off, format!("blk.{layer}.ffn_exps.blob"), GType::I8, vec![n_expert, bytes])?;
        }
    }
    // the draft layer
    if secs.contains_key("mtp/dense.index") {
        let d = sec("mtp/dense")?;
        for w in rows(&text("mtp/dense.index")?) {
            let [name, ty, a, b, off, bytes] = w[..] else { return Err(at(format!("mtp/dense.index: {w:?}"))) };
            let n = |x: &str| x.parse::<u64>().map_err(|_| at(format!("mtp/dense.index: {name}: {x}")));
            let ty = match ty {
                "q8_0" => GType::Q8_0,
                "f32" => GType::F32,
                "bf16" => GType::BF16,
                t => return Err(at(format!("mtp/dense.index: {name} of type {t}"))),
            };
            out.put(d, n(off)?, format!("mtp.{name}"), ty, vec![n(a)?, n(b)?])?;
            if out.tensors.last().is_some_and(|t| Some(t.bytes) != bytes.parse().ok()) {
                return Err(at(format!("mtp/dense.index: {name}: {bytes} bytes")));
            }
        }
        let x = sec("mtp/experts")?;
        if n_expert > 0 && x.1.is_multiple_of(n_expert) {
            out.put(x, 0, "mtp.experts.blob".into(), GType::I8, vec![n_expert, x.1 / n_expert])?;
        }
    }
    Ok((u32_at(&head, 8), metadata, out.tensors))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small pack: sections as (name, bytes), written as the format lays them out
    fn pack(secs: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut body: Vec<(u64, u64)> = Vec::new();
        let mut at = ALIGN;
        for (_, b) in secs {
            body.push((at, b.len() as u64));
            at = (at + b.len() as u64).div_ceil(ALIGN) * ALIGN;
        }
        let total = body.last().map_or(ALIGN, |x| x.0 + x.1);
        let mut f = vec![0u8; total as usize];
        f[..8].copy_from_slice(MAGIC);
        f[8..12].copy_from_slice(&2u32.to_le_bytes());
        f[12..16].copy_from_slice(&(secs.len() as u32).to_le_bytes());
        f[16..24].copy_from_slice(&total.to_le_bytes());
        for (i, ((n, b), (o, l))) in secs.iter().zip(&body).enumerate() {
            let e = FIRST + i * ENTRY;
            f[e..e + n.len()].copy_from_slice(n.as_bytes());
            f[e + 64..e + 72].copy_from_slice(&o.to_le_bytes());
            f[e + 72..e + 80].copy_from_slice(&l.to_le_bytes());
            f[*o as usize..*o as usize + b.len()].copy_from_slice(b);
        }
        f
    }

    fn small() -> Vec<(&'static str, Vec<u8>)> {
        let meta = r#"{"name": "tiny", "gguf_kv": {"general.architecture": "qwen4exp", "qwen4exp.expert_count": 2, "qwen4exp.rope.freq_base": 1e7, "x.flags": [true, false]},
            "tensors": {"token_embd.weight": {"type": "Q8_0", "type_id": 8, "shape": [32, 3], "bytes": 102, "offset": 0}},
            "dense_i8": {"scale": "fp32", "tensors": {"blk.0.ssm_out.weight": {"offset": 0, "in": 4, "out": 2, "scales_offset": 256}, "blk.0.kept.weight": {"offset": 0, "in": 4, "out": 2, "scales_offset": 256}}},
            "head_i8": {"in": 4, "out": 3, "scales_offset": 16},
            "hc_fp8": {"tensors": {"blk.0.hc_attn_up.weight": {"rows": 4, "cols": 2, "codes": 0, "scales": 256}}}}"#;
        vec![
            ("dense", vec![1u8; 128]),
            ("dense.index", b"# dense index v3\n# align 64\nblk.0.norm.weight 0 2 0 32 0 32 8 0 0 0 1 0\nblk.0.kept.weight 0 4 64 16 64 16 4 2 0 0 1 0\nblk.0.ssm_out.weight 0 0 0 0 64 0 4 2 8 0 32 0\n".to_vec()),
            ("experts", vec![3u8; 2 * 124]),
            ("experts.layout", b"# experts v6\n0 40 40 0 124\n".to_vec()),
            ("gguf", vec![0u8; 102]),
            ("dense_i8", vec![2u8; 256 + 8]),
            ("head_i8", vec![4u8; 28]),
            ("hc_fp8", vec![5u8; 256 + 8]),
            ("mtp/dense", vec![6u8; 68]),
            ("mtp/dense.index", b"self_attn.v_proj.weight q8_0 2 32 0 68\n".to_vec()),
            ("mtp/experts", vec![7u8; 2 * 54]),
            ("meta", meta.as_bytes().to_vec()),
        ]
    }

    fn open(name: &str, bytes: &[u8]) -> Result<Gguf> {
        let dir = std::env::temp_dir().join(format!("ns-basalt-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.basalt");
        std::fs::write(&p, bytes).unwrap();
        let r = Gguf::open(&p);
        let _ = std::fs::remove_dir_all(&dir);
        r
    }

    #[test]
    fn a_pack_reads_as_a_gguf() {
        let g = open("ok", &pack(&small())).unwrap();
        assert_eq!(g.architecture(), "qwen4exp");
        assert_eq!(g.arch_meta("expert_count").unwrap().as_u64(), Some(2));
        assert_eq!(g.meta("general.name").unwrap().as_str(), Some("tiny"));
        let t = |n: &str| g.tensor(n).unwrap_or_else(|| panic!("{n}"));
        assert_eq!((t("token_embd.weight").ty, t("token_embd.weight").shape.clone()), (GType::Q8_0, vec![3, 32]));
        assert_eq!((t("blk.0.norm.weight").ty, t("blk.0.norm.weight").shape.clone()), (GType::F32, vec![8]));
        // int8 rows from dense_i8, unless the pool has the tensor itself
        assert_eq!((t("blk.0.ssm_out.weight").ty, t("blk.0.ssm_out.weight.scales").ty), (GType::I8, GType::F32));
        assert_eq!(t("blk.0.kept.weight").ty, GType::BF16);
        assert!(g.tensor("blk.0.kept.weight.scales").is_none());
        assert_eq!((t("blk.0.hc_attn_up.weight").ty, t("blk.0.hc_attn_up.weight.scales").ty), (GType::E4M3, GType::BF16));
        assert_eq!(t("output.weight").shape, vec![3, 4]);
        assert_eq!(t("blk.0.ffn_exps.blob").shape, vec![2, 124]);
        assert_eq!((t("mtp.self_attn.v_proj.weight").ty, t("mtp.experts.blob").shape.clone()), (GType::Q8_0, vec![2, 54]));
    }

    #[test]
    fn a_muse_pack_reads_under_its_ggufs_names() {
        let meta = |rows: u64| format!(r#"{{"gguf_kv": {{"general.architecture": "museglimmer", "museglimmer.block_count": 2, "museglimmer.output_multiplier": 0.5, "tokenizer.ggml.pre": "museglimmer",
            "tokenizer.ggml.tokens": ["a", "<|eot|>"]}}, "tensors": {{"output.weight": {{"type_id": 45, "shape": [64, {rows}], "offset": 0}}, "output.scale": {{"type_id": 0, "shape": [1], "offset": 4608}},
            "v.blk.0.attn_qkv.weight": {{"type_id": 46, "shape": [128, 1], "offset": 0}}}}}}"#).into_bytes();
        let g = open("muse", &pack(&[("gguf", vec![1u8; 128 * 36 + 4]), ("meta", meta(128))])).unwrap();
        assert_eq!((g.architecture(), g.arch_meta("block_count").and_then(Value::as_u64)), ("muse-glimmer", Some(2)));
        assert_eq!(g.arch_meta("logit_scale").and_then(Value::as_f64), Some(0.5));
        assert_eq!((g.meta("tokenizer.ggml.pre").and_then(Value::as_str), g.meta("tokenizer.ggml.eot_token_id").and_then(Value::as_u64)), (Some("llama4"), Some(1)));
        let t = g.tensor("output.weight").unwrap();
        assert_eq!((t.ty, t.shape.clone(), t.bytes), (GType::Nvfp4Planes, vec![128, 64], 4608));
        assert_eq!((g.tensor("output.scale").unwrap().ty, g.tensors.len()), (GType::F32, 2));
        // planes need whole tiles
        assert!(open("muse2", &pack(&[("gguf", vec![1u8; 128 * 36 + 4]), ("meta", meta(64))])).is_err());
    }

    #[test]
    fn a_packs_drafter_reads_as_its_gguf() {
        let meta = br#"{"gguf_kv": {"general.architecture": "museglimmer", "museglimmer.embedding_length": 64, "museglimmer.dflash.block_count": 1, "museglimmer.dflash.target_layers": [1, 13],
            "museglimmer.dflash.conv_kernel": 2, "museglimmer.dflash.mask_token_id": 9}, "tensors": {"dflash.fc.0.weight": {"type_id": 45, "shape": [64, 128], "offset": 0},
            "dflash.blk.0.post_attention_norm.weight": {"type_id": 30, "shape": [8], "offset": 4608}, "dflash.blk.0.attn_conv.base": {"type_id": 30, "shape": [2, 2, 2], "offset": 4608},
            "dflash.selector.pred": {"type_id": 30, "shape": [2, 4], "offset": 4608}, "output_norm.weight": {"type_id": 30, "shape": [8], "offset": 4608}}}"#;
        let dir = std::env::temp_dir().join(format!("ns-basalt-{}-drafter", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.basalt");
        std::fs::write(&p, pack(&[("gguf", vec![1u8; 4624]), ("meta", meta.to_vec())])).unwrap();
        let g = Gguf::open(&p).unwrap();
        let d = drafter(&g).unwrap().unwrap();
        assert_eq!((d.architecture(), d.arch_meta("conv_kernel_size").and_then(Value::as_u64)), ("dflash", Some(2)));
        assert_eq!(d.arch_meta("target_layers").and_then(Value::as_array).unwrap().iter().filter_map(Value::as_u64).collect::<Vec<_>>(), [2, 14]);
        assert_eq!(d.meta("tokenizer.ggml.mask_token_id").and_then(Value::as_u64), Some(9));
        for n in ["fc.0.weight", "blk.0.ffn_norm.weight", "blk.0.attn_conv_base", "selector_predecessor.weight"] {
            assert!(d.tensor(n).is_some(), "{n}");
        }
        // the model's own tensors are not the drafter's
        assert!(d.tensor("output_norm.weight").is_none());
        assert_eq!(d.read(d.tensor("blk.0.ffn_norm.weight").unwrap()).unwrap(), vec![1u8; 16]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn planes_to_blocks() {
        // the tiles' order: 128 rows x 4 scales, the four 32-row bands side by side
        assert_eq!(planes::scale_index(0, 0, 128), 0);
        assert_eq!(planes::scale_index(0, 3, 128), 3);
        assert_eq!(planes::scale_index(32, 1, 128), 5);
        assert_eq!(planes::scale_index(1, 0, 128), 16);
        assert_eq!(planes::scale_index(0, 4, 128), 512);
        assert_eq!(planes::scale_index(128, 0, 128), 1024);
        // every place once
        let mut seen: Vec<usize> = (0..256).flat_map(|r| (0..8).map(move |g| planes::scale_index(r, g, 128))).collect();
        seen.sort_unstable();
        assert!(seen.iter().enumerate().all(|(i, x)| i == *x) && seen.len() == 256 * 8);
        // values 0 .. 63 as codes i % 16
        let codes: Vec<u8> = (0..32).map(|b| (((2 * b) % 16) | (((2 * b + 1) % 16) << 4)) as u8).collect();
        let mut o = [0u8; 36];
        planes::row_blocks(&codes, |g| 100 + g as u8, &mut o);
        assert_eq!(o[..4], [100, 101, 102, 103]);
        assert_eq!((o[4], o[11], o[12]), (0x80, 0xf7, 0x80));
    }

    #[test]
    fn a_crafted_pack_is_refused() {
        let ok = pack(&small());
        // a section past the end; a section in the header; two sections on one range; more parts; a shorter file
        let mut a = ok.clone();
        a[FIRST + 72..FIRST + 80].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(open("a", &a).is_err());
        let mut b = ok.clone();
        b[FIRST + 64..FIRST + 72].copy_from_slice(&0u64.to_le_bytes());
        assert!(open("b", &b).is_err());
        let mut c = ok.clone();
        c[FIRST + ENTRY + 64..FIRST + ENTRY + 72].copy_from_slice(&ALIGN.to_le_bytes());
        assert!(open("c", &c).is_err());
        let mut d = ok.clone();
        d[25] = 1;
        assert!(open("d", &d).is_err());
        assert!(open("e", &ok[..ok.len() - 10]).is_err());
        // a tensor past its section
        let mut s = small();
        s[3].1 = b"0 40 40 8 124\n".to_vec();
        assert!(open("f", &pack(&s)).is_err());
        let mut s = small();
        s[1].1 = b"blk.0.norm.weight 0 2 120 32 0 32 8 0\n".to_vec();
        assert!(open("g", &pack(&s)).is_err());
    }
}
