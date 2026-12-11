//! The text encoder: Qwen2.5-VL 7B's language model (diffusers' text_encoder, bf16 safetensors in four shards), read for
//! the last layer's hidden state after its final norm - what QwenImageLayeredPipeline hands the transformer.
//!
//! The model plus the DiT do not fit the card together (16.6 GiB + 22.4 GiB), so the weights are STREAMED: one layer at a time
//! from the shards (the page cache) into a layer-sized scratch on the card, every prompt of a request through that layer
//! before the next is read. A request reads the 15 GiB once however many prompts it has (the caption, and the negative
//! prompt); a prompt seen before is not read at all (`cache`: the last prompts' hidden states, host side).
//!
//! One layer, as the reference computes it (activations bf16 in the matrices, float32 residual):
//!
//! ```text
//!   h = rmsnorm(x)        q k v = h [Wq|Wk|Wv] + b   (28 query heads, 4 key/value heads, 128 features each)
//!   q, k: RoPE (theta 1e6, pairs (i, 64 + i); text-only prompts: the three M-RoPE axes carry the same position)
//!   x += attention(q, k, v) Wo                          causal; 7 query heads share each key/value head
//!   h = rmsnorm(x)        x += (silu(h Wgate) * (h Wup)) Wdown
//! ```

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::{SafeTensors, StTensor};
use nextsycl_tok::Tokenizer;

use crate::dit::{from_bf16, upload};

pub const HIDDEN: usize = 3584;
const HEADS: usize = 28;
const KV_HEADS: usize = 4;
const HEAD: usize = 128;
const FFN: usize = 18944;
const THETA: f64 = 1_000_000.0;
const EPS: f32 = 1e-6;
const QKV: usize = (HEADS + 2 * KV_HEADS) * HEAD;
/// prompts kept (their hidden states)
const CACHE: usize = 8;

fn ge(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

/// the prompts seen last: their ids and hidden states
type Kept = Vec<(Vec<u32>, Arc<Vec<f32>>)>;

pub struct TextEncoder {
    shards: Vec<SafeTensors>,
    /// tensor name -> shard
    at: HashMap<String, usize>,
    pub tok: Tokenizer,
    gpu: Arc<Gpu>,
    layers: usize,
    cache: Mutex<Kept>,
    /// the file bytes the shards hold for the language model (what a request streams)
    pub stream_bytes: u64,
}

impl TextEncoder {
    /// From the first shard (`model-00001-of-00004.safetensors`): the others and `model.safetensors.index.json` lie beside it
    pub fn load(first: &Path, tokenizer: &Path, gpu: &Arc<Gpu>) -> Result<TextEncoder> {
        let dir = first.parent().ok_or_else(|| Error("the text encoder's file has no directory".into()))?;
        let index: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("model.safetensors.index.json")).map_err(|e| Error(format!("text encoder index: {e}")))?)
            .map_err(|e| Error(format!("text encoder index: {e}")))?;
        let map = index["weight_map"].as_object().ok_or_else(|| Error("text encoder index: no weight_map".into()))?;
        let mut names: Vec<String> = Vec::new();
        let mut at = HashMap::new();
        let mut shards = Vec::new();
        for (name, file) in map {
            let file = file.as_str().unwrap_or_default().to_string();
            let i = match names.iter().position(|n| *n == file) {
                Some(i) => i,
                None => {
                    shards.push(SafeTensors::open(&dir.join(&file)).map_err(ge)?);
                    names.push(file);
                    names.len() - 1
                }
            };
            at.insert(name.clone(), i);
        }
        let layers = (0..).take_while(|l| at.contains_key(&format!("model.layers.{l}.input_layernorm.weight"))).count();
        let tok = Tokenizer::from_hf_json(tokenizer).map_err(Error)?;
        let mut stream_bytes = 0;
        for (n, i) in &at {
            if n.starts_with("model.layers.") || n == "model.norm.weight" {
                if let Some(t) = shards[*i].tensor(n) {
                    stream_bytes += t.elements() * 2;
                }
            }
        }
        Ok(TextEncoder { shards, at, tok, gpu: gpu.clone(), layers, cache: Mutex::new(Vec::new()), stream_bytes })
    }

    fn tensor(&self, name: &str) -> Result<(&SafeTensors, &StTensor)> {
        let i = *self.at.get(name).ok_or_else(|| Error(format!("text encoder: no tensor {name}")))?;
        let t = self.shards[i].need(name).map_err(ge)?;
        Ok((&self.shards[i], t))
    }

    fn raw(&self, name: &str) -> Result<Vec<u8>> {
        let (s, t) = self.tensor(name)?;
        s.read(t).map_err(ge)
    }

    /// A tensor as float32 on the host (the captioner's small weights, and the vision tower's)
    pub(crate) fn f32s(&self, name: &str) -> Result<Vec<f32>> {
        let (s, _) = self.tensor(name)?;
        s.f32(name).map_err(ge)
    }

    /// A tensor's shape and its bf16 bytes as stored (a float32 one rounded to bf16)
    pub(crate) fn bf16(&self, name: &str) -> Result<(Vec<u64>, Vec<u8>)> {
        let (s, t) = self.tensor(name)?;
        match t.dtype.as_str() {
            "BF16" => Ok((t.shape.clone(), s.read(t).map_err(ge)?)),
            _ => Ok((t.shape.clone(), crate::dit::to_bf16(&s.f32(name).map_err(ge)?))),
        }
    }

    /// The elements of the tensors whose names start with `prefix`
    pub(crate) fn elements(&self, prefix: &str) -> u64 {
        self.at.iter().filter(|(n, _)| n.starts_with(prefix)).filter_map(|(n, i)| self.shards[*i].tensor(n)).map(|t| t.elements()).sum()
    }

    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tok.encode(text)
    }

    /// The token embeddings, float32 [ids, 3584]
    pub(crate) fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let (s, t) = self.tensor("model.embed_tokens.weight")?;
        let mut out = vec![0f32; ids.len() * HIDDEN];
        let mut row = vec![0u8; HIDDEN * 2];
        for (i, id) in ids.iter().enumerate() {
            s.read_into(t, *id as u64 * HIDDEN as u64 * 2, &mut row).map_err(ge)?;
            out[i * HIDDEN..(i + 1) * HIDDEN].copy_from_slice(&from_bf16(&row));
        }
        Ok(out)
    }

    fn vec32(&self, name: &str) -> Result<DevBuf> {
        DevBuf::from_f32(&self.gpu, &from_bf16(&self.raw(name)?))
    }

    /// The hidden states (after the final norm) of each id sequence, float32 [len, 3584] each; the sequences' last prompts
    /// from the cache when seen before
    pub fn encode(&self, nsd: &Nsd, seqs: &[Vec<u32>]) -> Result<Vec<Arc<Vec<f32>>>> {
        let mut out: Vec<Option<Arc<Vec<f32>>>> = vec![None; seqs.len()];
        {
            let c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            for (i, s) in seqs.iter().enumerate() {
                out[i] = c.iter().find(|(k, _)| k == s).map(|(_, v)| v.clone());
            }
        }
        let todo: Vec<usize> = (0..seqs.len()).filter(|i| out[*i].is_none()).collect();
        if !todo.is_empty() {
            let todo_seqs: Vec<&Vec<u32>> = todo.iter().map(|i| &seqs[*i]).collect();
            let done = self.run(nsd, &todo_seqs)?;
            let mut c = self.cache.lock().unwrap_or_else(|p| p.into_inner());
            for (i, v) in todo.iter().zip(done) {
                let v = Arc::new(v);
                c.retain(|(k, _)| *k != seqs[*i]);
                c.push((seqs[*i].clone(), v.clone()));
                while c.len() > CACHE {
                    c.remove(0);
                }
                out[*i] = Some(v);
            }
        }
        Ok(out.into_iter().map(|o| o.expect("encoded")).collect())
    }

    fn run(&self, nsd: &Nsd, seqs: &[&Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let gpu = &self.gpu;
        let t0 = std::time::Instant::now();
        let mut xs = Vec::new();
        let mut cs = Vec::new();
        for s in seqs {
            xs.push(DevBuf::from_f32(gpu, &self.embed(s)?)?);
            let mut t = vec![0f32; s.len() * HEAD];
            for p in 0..s.len() {
                for i in 0..HEAD / 2 {
                    let a = p as f64 / THETA.powf(2.0 * i as f64 / HEAD as f64);
                    t[p * HEAD + 2 * i] = a.cos() as f32;
                    t[p * HEAD + 2 * i + 1] = a.sin() as f32;
                }
            }
            cs.push(DevBuf::from_f32(gpu, &t)?);
        }
        let mx = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        // the layer's weights (one layer at a time), and the buffers a sequence needs
        let w_qkv = DevBuf::new(gpu, QKV * HIDDEN * 2)?;
        let w_o = DevBuf::new(gpu, HIDDEN * HIDDEN * 2)?;
        let w_gu = DevBuf::new(gpu, 2 * FFN * HIDDEN * 2)?;
        let w_down = DevBuf::new(gpu, HIDDEN * FFN * 2)?;
        let h = DevBuf::new(gpu, mx * HIDDEN * 2)?;
        let qkv = DevBuf::new(gpu, mx * QKV * 2)?;
        let att = DevBuf::new(gpu, mx * HIDDEN * 2)?;
        let gu = DevBuf::new(gpu, mx * 2 * FFN * 2)?;
        let act = DevBuf::new(gpu, mx * FFN * 2)?;
        let tmp = DevBuf::new(gpu, mx * HIDDEN * 2)?;
        for l in 0..self.layers {
            let p = format!("model.layers.{l}.");
            let mut f = Vec::with_capacity(QKV * HIDDEN * 2);
            for n in ["q", "k", "v"] {
                f.extend(self.raw(&format!("{p}self_attn.{n}_proj.weight"))?);
            }
            w_qkv.write(0, &f)?;
            let mut bias = Vec::new();
            for n in ["q", "k", "v"] {
                bias.extend(from_bf16(&self.raw(&format!("{p}self_attn.{n}_proj.bias"))?));
            }
            let b_qkv = DevBuf::from_f32(gpu, &bias)?;
            w_o.write(0, &self.raw(&format!("{p}self_attn.o_proj.weight"))?)?;
            let mut g = self.raw(&format!("{p}mlp.gate_proj.weight"))?;
            g.extend(self.raw(&format!("{p}mlp.up_proj.weight"))?);
            w_gu.write(0, &g)?;
            w_down.write(0, &self.raw(&format!("{p}mlp.down_proj.weight"))?)?;
            let (n1, n2) = (self.vec32(&format!("{p}input_layernorm.weight"))?, self.vec32(&format!("{p}post_attention_layernorm.weight"))?);
            for (si, s) in seqs.iter().enumerate() {
                let m = s.len();
                let el = |b: &DevBuf, off: usize| -> *mut std::ffi::c_void { b.ptr().cast::<u16>().wrapping_add(off).cast() };
                nsd.rms_norm_mod(xs[si].ptr(), Dt::F32, m, HIDDEN, n1.fp().cast(), EPS, none(), none(), none(), h.ptr(), Dt::BF16)?;
                nsd.linear(h.ptr(), Dt::BF16, m, HIDDEN, w_qkv.ptr(), QKV, b_qkv.fp().cast(), qkv.ptr(), Dt::BF16)?;
                nsd.rope(qkv.ptr(), Dt::BF16, m, HEADS, HEAD, QKV, cs[si].ptr().cast_const(), HEAD)?;
                nsd.rope(el(&qkv, HEADS * HEAD), Dt::BF16, m, KV_HEADS, HEAD, QKV, cs[si].ptr().cast_const(), HEAD)?;
                nsd.attention_causal(qkv.ptr(), el(&qkv, HEADS * HEAD), el(&qkv, (HEADS + KV_HEADS) * HEAD), Dt::BF16, m, HEADS, KV_HEADS, HEAD, QKV, QKV, att.ptr())?;
                nsd.linear(att.ptr(), Dt::BF16, m, HIDDEN, w_o.ptr(), HIDDEN, none(), tmp.ptr(), Dt::BF16)?;
                nsd.gate_add(xs[si].ptr(), Dt::F32, m, HIDDEN, tmp.ptr(), Dt::BF16, none(), none())?;
                nsd.rms_norm_mod(xs[si].ptr(), Dt::F32, m, HIDDEN, n2.fp().cast(), EPS, none(), none(), none(), h.ptr(), Dt::BF16)?;
                nsd.linear(h.ptr(), Dt::BF16, m, HIDDEN, w_gu.ptr(), 2 * FFN, none(), gu.ptr(), Dt::BF16)?;
                nsd.swiglu(gu.ptr(), Dt::BF16, m, FFN, act.ptr(), Dt::BF16)?;
                nsd.linear(act.ptr(), Dt::BF16, m, FFN, w_down.ptr(), HIDDEN, none(), tmp.ptr(), Dt::BF16)?;
                nsd.gate_add(xs[si].ptr(), Dt::F32, m, HIDDEN, tmp.ptr(), Dt::BF16, none(), none())?;
            }
            // the layer's scratch is refilled next: the work on it first
            nsd.wait()?;
        }
        let fnorm = self.vec32("model.norm.weight")?;
        let mut res = Vec::new();
        for (si, s) in seqs.iter().enumerate() {
            let o = DevBuf::f32(gpu, s.len() * HIDDEN)?;
            nsd.rms_norm_mod(xs[si].ptr(), Dt::F32, s.len(), HIDDEN, fnorm.fp().cast(), EPS, none(), none(), none(), o.ptr(), Dt::F32)?;
            nsd.wait()?;
            res.push(o.to_f32()?);
        }
        let _ = upload;
        eprintln!("qwen-image-layered: text encoder {} prompts in {:.1} s", seqs.len(), t0.elapsed().as_secs_f64());
        Ok(res)
    }
}
