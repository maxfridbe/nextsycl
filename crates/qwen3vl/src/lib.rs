//! nextsycl-qwen3vl: Qwen3-VL's language model as a text encoder - what Qwen-Image 2.1 (and MiniMax H3) condition on.
//! It reads ComfyUI's int8 ConvRot file (`qwen3vl_8b_int8_convrot.safetensors`: every matrix int8 with a scale per
//! output row, its input features rotated by a normalized regular Hadamard matrix in groups of 256) and its tokenizer
//! (`tokenizer.json`), and returns the last layer's hidden state for every token - before the final norm, as the
//! image pipelines take it - or the hidden states after chosen layers (`encode_taps`: P-H3-Image's text encoder, the
//! 4B in a file of its own under `model.language_model.`, read after layers 13, 19, 25, 31 and the final norm).
//!
//! One layer, as the reference computes it (activations float32; each linear quantizes its rotated input per row):
//!
//! ```text
//!   h = rmsnorm(x)                  q k v = h [Wq|Wk|Wv]   (32 query heads, 8 key/value heads, 128 features each)
//!   q, k: per-head rmsnorm + rotary positions (theta 5e6, pairs (i, 64 + i))
//!   x += attention(q, k, v) Wo      causal; 4 query heads share each key/value head
//!   h = rmsnorm(x)
//!   x += (silu(h Wgate) * (h Wup)) Wdown
//! ```
//!
//! Text-only prompts: the three M-RoPE axes carry the same position, so the rotation is plain RoPE. Images in the
//! prompt (an edit's reference pictures through the vision tower) are not read yet.

pub mod chat;
pub mod lora;
pub mod vision;

use std::path::Path;
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;
use nextsycl_tok::Tokenizer;

const EPS: f32 = 1e-6;
const HEAD: usize = 128;
const GROUP: usize = 256;

/// A prompt's causal attention, as `TextEncoder::encode_taps_with` asks an engine's own kernel for it: `n` rows of q [hq]
/// [d], k and v [hkv][d], `stride` floats apart, row i over the keys up to i; out [n][hq][d]. All float32 on the card
pub struct Rows {
    pub q: *const std::ffi::c_void,
    pub k: *const std::ffi::c_void,
    pub v: *const std::ffi::c_void,
    pub n: usize,
    pub stride: usize,
    pub hq: usize,
    pub hkv: usize,
    pub d: usize,
    pub out: *mut std::ffi::c_void,
}

/// An engine's causal attention (`Rows`); none: the shared one
pub type Attend<'a> = Option<&'a dyn Fn(&Rows) -> Result<()>>;

/// One layer's weights on the GPU
struct Layer {
    in_norm: DevBuf,
    post_norm: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    /// q | k | v rows, int8 [qkv_rows, hidden], and their scales
    qkv: DevBuf,
    qkv_s: DevBuf,
    o: DevBuf,
    o_s: DevBuf,
    /// gate | up rows
    gu: DevBuf,
    gu_s: DevBuf,
    down: DevBuf,
    down_s: DevBuf,
}

pub struct TextEncoder {
    /// the vision tower, when the file has it (`model.visual.*`): pictures in the prompt
    pub vision: Option<vision::Vision>,
    file: SafeTensors,
    /// where the language model's tensors are: `model.` (the 8B's file) or `model.language_model.` (the 4B's)
    prefix: &'static str,
    /// the final norm, float32 [hidden] (`encode_taps` reads after it)
    norm: Option<DevBuf>,
    pub tok: Tokenizer,
    gpu: Arc<Gpu>,
    layers: Vec<Layer>,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub ffn: usize,
    theta: f64,
    /// the normalized 256 x 256 regular Hadamard matrix (the embedding rows are un-rotated on the host)
    hadamard: Vec<f32>,
}

/// The normalized regular Hadamard matrix of size g: H4 (x) H4 (x) ... / sqrt(g) (comfy-kitchen's ConvRot)
pub fn hadamard(g: usize) -> Vec<f32> {
    const H4: [[i32; 4]; 4] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]];
    let norm = 1.0 / (g as f32).sqrt();
    let mut h = vec![0f32; g * g];
    for i in 0..g {
        for j in 0..g {
            let (mut a, mut b, mut s, mut sign) = (i, j, 1, 1);
            while s < g {
                sign *= H4[a % 4][b % 4];
                a /= 4;
                b /= 4;
                s *= 4;
            }
            h[i * g + j] = sign as f32 * norm;
        }
    }
    h
}

/// A file-format error as this crate's
fn ge(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

fn upload_f32(gpu: &Arc<Gpu>, v: &[f32]) -> Result<DevBuf> {
    DevBuf::from_f32(gpu, v)
}

impl TextEncoder {
    /// The encoder from its int8 ConvRot file and tokenizer, its layers on `gpu`
    pub fn load(file: &Path, tokenizer: &Path, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<TextEncoder> {
        Self::load_with(file, tokenizer, gpu, true, log)
    }

    /// The same; `vision`: the vision tower too, when the file has it (else `load_vision` brings it when a picture
    /// needs it: P-H3-Image's text-to-image keeps its 1.6 GiB off the card)
    pub fn load_with(file: &Path, tokenizer: &Path, gpu: &Arc<Gpu>, vision: bool, log: &mut dyn FnMut(String)) -> Result<TextEncoder> {
        let t0 = std::time::Instant::now();
        let st = SafeTensors::open(file).map_err(ge)?;
        let tok = Tokenizer::from_hf_json(tokenizer).map_err(Error)?;
        let prefix = if st.tensor("model.language_model.embed_tokens.weight").is_some() { "model.language_model." } else { "model." };
        let emb = st.need(&format!("{prefix}embed_tokens.weight")).map_err(ge)?;
        let hidden = *emb.shape.get(1).ok_or_else(|| Error("the token embedding is not 2-D".into()))? as usize;
        let n_layer = (0..).take_while(|l| st.tensor(&format!("{prefix}layers.{l}.input_layernorm.weight")).is_some()).count();
        let q = st.need(&format!("{prefix}layers.0.self_attn.q_proj.weight")).map_err(ge)?;
        let k = st.need(&format!("{prefix}layers.0.self_attn.k_proj.weight")).map_err(ge)?;
        let g = st.need(&format!("{prefix}layers.0.mlp.gate_proj.weight")).map_err(ge)?;
        let heads = q.shape[0] as usize / HEAD;
        let kv_heads = k.shape[0] as usize / HEAD;
        let ffn = g.shape[0] as usize;
        for name in [format!("{prefix}layers.0.self_attn.q_proj.comfy_quant"), format!("{prefix}embed_tokens.comfy_quant")] {
            let raw = st.read(st.need(&name).map_err(ge)?).map_err(ge)?;
            let meta: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| Error(format!("{name}: {e}")))?;
            if meta["format"] != "int8_tensorwise" || meta["convrot"] != true || meta["convrot_groupsize"] != GROUP {
                return Err(Error(format!("{}: {name} is {meta}, not int8 ConvRot in groups of {GROUP}", file.display())));
            }
        }
        // the matrices of a layer, concatenated by rows where one linear reads them together
        let int8 = |names: &[&str]| -> Result<(DevBuf, DevBuf)> {
            let mut w = Vec::new();
            let mut s = Vec::new();
            for n in names {
                let t = st.need(&format!("{n}.weight")).map_err(ge)?;
                if t.dtype != "I8" {
                    return Err(Error(format!("{n}: {}, not I8", t.dtype)));
                }
                w.extend_from_slice(&st.read(t).map_err(ge)?);
                s.extend(st.f32(&format!("{n}.weight_scale")).map_err(ge)?);
            }
            let wb = DevBuf::new(gpu, w.len())?;
            wb.write(0, &w)?;
            Ok((wb, upload_f32(gpu, &s)?))
        };
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = format!("{prefix}layers.{l}.");
            let (qkv, qkv_s) = int8(&[&format!("{p}self_attn.q_proj"), &format!("{p}self_attn.k_proj"), &format!("{p}self_attn.v_proj")])?;
            let (o, o_s) = int8(&[&format!("{p}self_attn.o_proj")])?;
            let (gu, gu_s) = int8(&[&format!("{p}mlp.gate_proj"), &format!("{p}mlp.up_proj")])?;
            let (down, down_s) = int8(&[&format!("{p}mlp.down_proj")])?;
            layers.push(Layer {
                in_norm: upload_f32(gpu, &st.f32(&format!("{p}input_layernorm.weight")).map_err(ge)?)?,
                post_norm: upload_f32(gpu, &st.f32(&format!("{p}post_attention_layernorm.weight")).map_err(ge)?)?,
                q_norm: upload_f32(gpu, &st.f32(&format!("{p}self_attn.q_norm.weight")).map_err(ge)?)?,
                k_norm: upload_f32(gpu, &st.f32(&format!("{p}self_attn.k_norm.weight")).map_err(ge)?)?,
                qkv, qkv_s, o, o_s, gu, gu_s, down, down_s,
            });
        }
        log(format!("qwen3vl: {n_layer} layers ({hidden} wide, {heads} / {kv_heads} heads, {ffn} ffn) on {} in {:.1} s", gpu.name,
                    t0.elapsed().as_secs_f64()));
        let vision = if vision && st.tensor("model.visual.patch_embed.proj.weight").is_some() { Some(vision::Vision::load(&st, gpu, log)?) } else { None };
        let norm = match st.tensor(&format!("{prefix}norm.weight")) {
            Some(_) => Some(upload_f32(gpu, &st.f32(&format!("{prefix}norm.weight")).map_err(ge)?)?),
            None => None,
        };
        Ok(TextEncoder { vision, file: st, prefix, norm, tok, gpu: gpu.clone(), layers, hidden, heads, kv_heads, ffn, theta: 5_000_000.0, hadamard: hadamard(GROUP) })
    }

    /// The vision tower from the file, if it is not loaded yet (and the file has one)
    pub fn load_vision(&mut self, log: &mut dyn FnMut(String)) -> Result<()> {
        if self.vision.is_none() && self.file.tensor("model.visual.patch_embed.proj.weight").is_some() {
            self.vision = Some(vision::Vision::load(&self.file, &self.gpu, log)?);
        }
        Ok(())
    }

    /// The tokens' embedding rows, dequantized and un-rotated, float32 [S, hidden] on the host
    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let t = self.file.need(&format!("{}embed_tokens.weight", self.prefix)).map_err(ge)?;
        let s = self.file.need(&format!("{}embed_tokens.weight_scale", self.prefix)).map_err(ge)?;
        let d = self.hidden;
        let mut out = vec![0f32; ids.len() * d];
        let mut row = vec![0u8; d];
        let mut sc = [0u8; 4];
        for (i, id) in ids.iter().enumerate() {
            // a picture's hundreds of placeholders are one token: its row once, then copied
            if i > 0 && ids[i - 1] == *id {
                out.copy_within((i - 1) * d..i * d, i * d);
                continue;
            }
            self.file.read_into(t, *id as u64 * d as u64, &mut row).map_err(ge)?;
            self.file.read_into(s, *id as u64 * 4, &mut sc).map_err(ge)?;
            let scale = f32::from_le_bytes(sc);
            let o = &mut out[i * d..(i + 1) * d];
            // x = (q * scale) . H per group of 256 (comfy-kitchen's dequantize_int8_embedding)
            for g in 0..d / GROUP {
                let src: Vec<f32> = (0..GROUP).map(|j| row[g * GROUP + j] as i8 as f32 * scale).collect();
                for j in 0..GROUP {
                    let mut acc = 0f32;
                    for (k, x) in src.iter().enumerate() {
                        acc += x * self.hadamard[j * GROUP + k];
                    }
                    o[g * GROUP + j] = acc;
                }
            }
        }
        Ok(out)
    }

    /// The hidden state after the last layer for every token of `ids`: float32 [S, hidden] on the GPU
    pub fn encode_ids(&self, nsd: &Nsd, ids: &[u32]) -> Result<DevBuf> {
        self.encode_layers(nsd, ids, self.layers.len())
    }

    /// The hidden state after the first `n` layers (a check of the layers one by one)
    pub fn encode_layers(&self, nsd: &Nsd, ids: &[u32], n: usize) -> Result<DevBuf> {
        self.encode_seen(nsd, ids, &[], n)
    }

    /// Each token's (time, height, width) position (transformers' get_rope_index): text tokens advance one on all
    /// three axes; a picture's run of `<|image_pad|>` tokens (its merged grid, row by row) sits at the run's start
    /// plus its row and column, and the next text starts past the larger side
    pub fn positions(ids: &[u32], pad: u32, grids: &[(usize, usize)]) -> Result<Vec<[i64; 3]>> {
        let mut out = Vec::with_capacity(ids.len());
        let (mut p, mut i, mut g) = (0i64, 0usize, 0usize);
        while i < ids.len() {
            if ids[i] != pad {
                out.push([p, p, p]);
                p += 1;
                i += 1;
                continue;
            }
            let (gh, gw) = *grids.get(g).ok_or_else(|| Error("more pictures in the prompt than were given".into()))?;
            let (lh, lw) = (gh / vision::MERGE, gw / vision::MERGE);
            for r in 0..lh {
                for c in 0..lw {
                    if ids.get(i) != Some(&pad) {
                        return Err(Error(format!("picture {g}: its run of image tokens is shorter than its {lh} x {lw} grid")));
                    }
                    out.push([p, p + r as i64, p + c as i64]);
                    i += 1;
                }
            }
            p += lh.max(lw) as i64;
            g += 1;
        }
        Ok(out)
    }

    /// The hidden state after `n` layers for `ids` with pictures in it: `seen` (the vision tower's, in the order of
    /// their `<|image_pad|>` runs) at their tokens, Qwen3-VL's interleaved M-RoPE (24 / 20 / 20 pairs: t, then h and w
    /// on every third pair from the second), the deepstack features added after the first layers
    pub fn encode_seen(&self, nsd: &Nsd, ids: &[u32], seen: &[&vision::Seen], n: usize) -> Result<DevBuf> {
        let mut taps = self.encode_taps(nsd, ids, seen, &[n.min(self.layers.len())], false)?;
        taps.pop().ok_or_else(|| Error("no hidden state".into()))
    }

    /// The hidden states at `taps`, in transformers' numbering of `output_hidden_states` (0: the embeddings, K: after
    /// layer K; with `final_norm`, the number of layers is the last layer's output after the final norm, as transformers
    /// gives its last entry), float32 [S, hidden] each on the GPU, in the order asked. A layer's own output: the
    /// deepstack features of the first layers are added after it is taken.
    pub fn encode_taps(&self, nsd: &Nsd, ids: &[u32], seen: &[&vision::Seen], taps: &[usize], final_norm: bool) -> Result<Vec<DevBuf>> {
        self.encode_taps_with(nsd, ids, seen, taps, final_norm, None)
    }

    /// `encode_taps` with an engine's own causal attention
    pub fn encode_taps_with(&self, nsd: &Nsd, ids: &[u32], seen: &[&vision::Seen], taps: &[usize], final_norm: bool, attend: Attend) -> Result<Vec<DevBuf>> {
        let n = taps.iter().copied().max().unwrap_or(0);
        if n > self.layers.len() {
            return Err(Error(format!("hidden state {n} of a {}-layer model", self.layers.len())));
        }
        let mut kept: Vec<(usize, DevBuf)> = Vec::new();
        let s = ids.len();
        let (d, h, kv, f) = (self.hidden, self.heads, self.kv_heads, self.ffn);
        let qkv_w = (h + 2 * kv) * HEAD;
        let gpu = &self.gpu;
        let x = upload_f32(gpu, &self.embed(ids)?)?;
        let pad = self.tok.id("<|image_pad|>").unwrap_or(u32::MAX);
        // each picture's rows: the start of its run of image tokens
        let mut runs = Vec::new();
        let mut i = 0;
        while i < s {
            if ids[i] == pad {
                let st = i;
                while i < s && ids[i] == pad {
                    i += 1;
                }
                runs.push((st, i - st));
            } else {
                i += 1;
            }
        }
        if runs.len() != seen.len() || runs.iter().zip(seen).any(|((_, len), v)| *len != v.n) {
            return Err(Error(format!("the prompt holds {} picture runs {:?}; {} pictures were seen", runs.len(), runs.iter().map(|r| r.1).collect::<Vec<_>>(),
                                     seen.len())));
        }
        for ((st, len), v) in runs.iter().zip(seen) {
            x.copy_within(st * d * 4, &v.tokens, 0, len * d * 4)?;
        }
        let pos = if seen.is_empty() {
            (0..s as i64).map(|p| [p, p, p]).collect()
        } else {
            Self::positions(ids, pad, &seen.iter().map(|v| v.grid).collect::<Vec<_>>())?
        };
        let hb = DevBuf::f32(gpu, s * d)?;
        let qkv = DevBuf::f32(gpu, s * qkv_w)?;
        let att = DevBuf::f32(gpu, s * h * HEAD)?;
        let o = DevBuf::f32(gpu, s * d)?;
        let gu = DevBuf::f32(gpu, s * 2 * f)?;
        let act = DevBuf::f32(gpu, s * f)?;
        // (cos, sin) per token and pair (i, 64 + i); pair i's axis: interleaved M-RoPE (the three agree on text)
        let mut cs = vec![0f32; s * HEAD];
        for (t, p) in pos.iter().enumerate() {
            for i in 0..HEAD / 2 {
                let axis = if i < 60 && i % 3 == 1 { 1 } else if i < 60 && i % 3 == 2 { 2 } else { 0 };
                let a = p[axis] as f64 / self.theta.powf(2.0 * i as f64 / HEAD as f64);
                cs[t * HEAD + 2 * i] = a.cos() as f32;
                cs[t * HEAD + 2 * i + 1] = a.sin() as f32;
            }
        }
        let cs = upload_f32(gpu, &cs)?;
        let f32p = |b: &DevBuf, at: usize| -> *mut std::ffi::c_void { b.fp().wrapping_add(at).cast() };
        let keep = |at: usize, x: &DevBuf, kept: &mut Vec<(usize, DevBuf)>| -> Result<()> {
            if taps.contains(&at) {
                let c = DevBuf::f32(gpu, s * d)?;
                c.copy_within(0, x, 0, s * d * 4)?;
                kept.push((at, c));
            }
            Ok(())
        };
        keep(0, &x, &mut kept)?;
        for (li, l) in self.layers.iter().take(n).enumerate() {
            nsd.rms_norm_mod(x.ptr(), Dt::F32, s, d, l.in_norm.ptr(), EPS, none(), none(), none(), hb.ptr(), Dt::F32)?;
            nsd.int8_linear(hb.ptr(), Dt::F32, s, d, l.qkv.ptr(), qkv_w, l.qkv_s.ptr(), qkv_w, none(), qkv.ptr(), Dt::F32, GROUP)?;
            nsd.rms_rope(qkv.ptr(), Dt::F32, s, h, HEAD, qkv_w, l.q_norm.ptr(), EPS, cs.ptr(), HEAD)?;
            nsd.rms_rope(f32p(&qkv, h * HEAD), Dt::F32, s, kv, HEAD, qkv_w, l.k_norm.ptr(), EPS, cs.ptr(), HEAD)?;
            match attend {
                Some(a) => a(&Rows { q: qkv.ptr(), k: f32p(&qkv, h * HEAD), v: f32p(&qkv, (h + kv) * HEAD), n: s, stride: qkv_w, hq: h, hkv: kv, d: HEAD, out: att.ptr() })?,
                None => nsd.attention_causal(qkv.ptr(), f32p(&qkv, h * HEAD), f32p(&qkv, (h + kv) * HEAD), Dt::F32, s, h, kv, HEAD, qkv_w, qkv_w, att.ptr())?,
            }
            nsd.int8_linear(att.ptr(), Dt::F32, s, h * HEAD, l.o.ptr(), d, l.o_s.ptr(), d, none(), o.ptr(), Dt::F32, GROUP)?;
            nsd.gate_add(x.ptr(), Dt::F32, s, d, o.ptr(), Dt::F32, none(), none())?;
            nsd.rms_norm_mod(x.ptr(), Dt::F32, s, d, l.post_norm.ptr(), EPS, none(), none(), none(), hb.ptr(), Dt::F32)?;
            nsd.int8_linear(hb.ptr(), Dt::F32, s, d, l.gu.ptr(), 2 * f, l.gu_s.ptr(), 2 * f, none(), gu.ptr(), Dt::F32, GROUP)?;
            nsd.swiglu(gu.ptr(), Dt::F32, s, f, act.ptr(), Dt::F32)?;
            nsd.int8_linear(act.ptr(), Dt::F32, s, f, l.down.ptr(), d, l.down_s.ptr(), d, none(), o.ptr(), Dt::F32, GROUP)?;
            nsd.gate_add(x.ptr(), Dt::F32, s, d, o.ptr(), Dt::F32, none(), none())?;
            if li + 1 < self.layers.len() || !final_norm {
                keep(li + 1, &x, &mut kept)?;
            }
            // deepstack: the pictures' features of this depth added at their tokens
            for ((st, len), v) in runs.iter().zip(seen) {
                if let Some(ds) = v.deep.get(li) {
                    nsd.gate_add(f32p(&x, st * d), Dt::F32, *len, d, ds.ptr(), Dt::F32, none(), none())?;
                }
            }
        }
        if final_norm && taps.contains(&self.layers.len()) {
            let w = self.norm.as_ref().ok_or_else(|| Error("the file has no final norm".into()))?;
            nsd.rms_norm_mod(x.ptr(), Dt::F32, s, d, w.ptr(), EPS, none(), none(), none(), x.ptr(), Dt::F32)?;
            kept.push((self.layers.len(), x));
        }
        nsd.wait()?;
        let mut out = Vec::with_capacity(taps.len());
        for t in taps {
            let i = kept.iter().position(|(a, _)| a == t).ok_or_else(|| Error(format!("hidden state {t} was not kept (each once)")))?;
            out.push(kept.swap_remove(i).1);
        }
        Ok(out)
    }

    /// The number of layers
    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// `text` tokenized as it is (the caller builds the chat template)
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tok.encode(text)
    }
}

#[cfg(test)]
mod tests {
    use super::hadamard;

    #[test]
    fn the_hadamard_matrix_is_orthonormal_and_symmetric() {
        let g = 16;
        let h = hadamard(g);
        for i in 0..g {
            for j in 0..g {
                assert_eq!(h[i * g + j], h[j * g + i]);
                let dot: f32 = (0..g).map(|k| h[i * g + k] * h[j * g + k]).sum();
                assert!((dot - if i == j { 1.0 } else { 0.0 }).abs() < 1e-5);
            }
        }
    }
}
