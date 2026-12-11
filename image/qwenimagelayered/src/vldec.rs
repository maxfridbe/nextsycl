//! The captioner's language model, RESIDENT (te.rs streams the same weights a layer at a time for the prompts' hidden states;
//! writing a caption needs every layer once a token, so here the whole model sits on the card while the transformer is out):
//! Qwen2.5-VL 7B's text model - 28 layers of 3584: RMS norm (eps 1e-6) -> q (28 heads of 128), k and v (4 heads each), all
//! with bias -> multimodal rotary positions (M-RoPE: of a head's 64 frequencies the first 16 turn with the token's time
//! position, the next 24 its row, the last 24 its column; base 1e6, NEOX halves) -> attention -> out -> residual; RMS norm
//! -> SwiGLU of 18944 -> residual. Then the final norm and the untied head over 152064 tokens.
//!
//! Adapted from olmOCR-2's decoder (image/olmocr2/src/decoder.rs: the same model from a Q8_0 GGUF); here the weights are the
//! text encoder's bf16 files as stored (14.1 GB with the head; the embeddings stay in the file, a row read a token). A prompt's
//! pass multiplies in bf16 (oneDNN, the shared `linear`: activations rounded to bf16 at each product's input, as the pipeline
//! runs it), a written token's pass reads the bf16 weights against float32 activations (vl.cpp's bf16_gemv). The residual
//! stream, the caches and the attention are float32.

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::te::{TextEncoder, HIDDEN};
use crate::vlffi as ffi;

const LAYERS: usize = 28;
const HEADS: usize = 28;
const KV_HEADS: usize = 4;
const HEAD: usize = 128;
const FFN: usize = 18944;
pub const VOCAB: usize = 152064;
const EPS: f32 = 1e-6;
const THETA: f64 = 1_000_000.0;
const SECTIONS: [usize; 3] = [16, 24, 24];
const QW: usize = HEADS * HEAD;
const KVW: usize = KV_HEADS * HEAD;
const QKV: usize = QW + 2 * KVW;

/// A bf16 matrix [rows][cols] on the card as stored, and its bias
struct Mat {
    w: DevBuf,
    rows: usize,
    cols: usize,
    bias: Option<DevBuf>,
}

struct Layer {
    attn_norm: DevBuf,
    ffn_norm: DevBuf,
    qkv: Mat,
    o: Mat,
    gu: Mat,
    down: Mat,
}

pub struct Decoder {
    gpu: Arc<Gpu>,
    layers: Vec<Layer>,
    out_norm: DevBuf,
    head: Mat,
    pub weight_bytes: u64,
}

pub struct Cache {
    k: Vec<DevBuf>,
    v: Vec<DevBuf>,
    pub len: usize,
    pub cap: usize,
    one: Option<One>,
}

/// A written token's buffers
struct One {
    cs: DevBuf,
    x: DevBuf,
    h: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    o: DevBuf,
    wide: DevBuf,
    act: DevBuf,
    scratch: DevBuf,
    logits: DevBuf,
}

fn mat(te: &TextEncoder, gpu: &Arc<Gpu>, names: &[&str], biases: &[&str]) -> Result<Mat> {
    let mut raw = Vec::new();
    let mut rows = 0usize;
    let mut cols = 0usize;
    for n in names {
        let (shape, b) = te.bf16(n)?;
        if shape.len() != 2 {
            return Err(Error(format!("{n}: shape {shape:?}, a matrix expected")));
        }
        rows += shape[0] as usize;
        cols = shape[1] as usize;
        raw.extend(b);
    }
    let w = DevBuf::new(gpu, raw.len())?;
    w.write(0, &raw)?;
    let bias = if biases.is_empty() {
        None
    } else {
        let mut v = Vec::new();
        for b in biases {
            v.extend(te.f32s(b)?);
        }
        Some(DevBuf::from_f32(gpu, &v)?)
    };
    Ok(Mat { w, rows, cols, bias })
}

/// M-RoPE's (cos, sin) table: a row a token, a pair a frequency (i, 64 + i)
pub fn rope_table(pos: &[[u32; 3]]) -> Vec<f32> {
    let half = HEAD / 2;
    let mut cs = vec![0f32; pos.len() * half * 2];
    for (r, p) in pos.iter().enumerate() {
        for i in 0..half {
            let axis = if i < SECTIONS[0] { 0 } else if i < SECTIONS[0] + SECTIONS[1] { 1 } else { 2 };
            let a = p[axis] as f64 / THETA.powf(2.0 * i as f64 / HEAD as f64);
            cs[(r * half + i) * 2] = a.cos() as f32;
            cs[(r * half + i) * 2 + 1] = a.sin() as f32;
        }
    }
    cs
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Decoder {
    pub fn load(te: &TextEncoder, gpu: &Arc<Gpu>) -> Result<Decoder> {
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let n = |s: &str| format!("model.layers.{l}.{s}");
            layers.push(Layer {
                attn_norm: DevBuf::from_f32(gpu, &te.f32s(&n("input_layernorm.weight"))?)?,
                ffn_norm: DevBuf::from_f32(gpu, &te.f32s(&n("post_attention_layernorm.weight"))?)?,
                qkv: mat(te, gpu, &[&n("self_attn.q_proj.weight"), &n("self_attn.k_proj.weight"), &n("self_attn.v_proj.weight")],
                         &[&n("self_attn.q_proj.bias"), &n("self_attn.k_proj.bias"), &n("self_attn.v_proj.bias")])?,
                o: mat(te, gpu, &[&n("self_attn.o_proj.weight")], &[])?,
                gu: mat(te, gpu, &[&n("mlp.gate_proj.weight"), &n("mlp.up_proj.weight")], &[])?,
                down: mat(te, gpu, &[&n("mlp.down_proj.weight")], &[])?,
            });
        }
        let head = mat(te, gpu, &["lm_head.weight"], &[])?;
        let out_norm = DevBuf::from_f32(gpu, &te.f32s("model.norm.weight")?)?;
        let weight_bytes = layers.iter().flat_map(|l| [&l.qkv, &l.o, &l.gu, &l.down]).chain([&head]).map(|m| m.w.len as u64).sum();
        if head.rows != VOCAB || layers[0].qkv.rows != QKV || layers[0].qkv.cols != HIDDEN {
            return Err(Error(format!("the text encoder's shapes are not Qwen2.5-VL 7B's (head {} x {}, qkv {})", head.rows, head.cols, layers[0].qkv.rows)));
        }
        Ok(Decoder { gpu: gpu.clone(), layers, out_norm, head, weight_bytes })
    }

    /// The card bytes a caption of `cap` tokens holds beside the weights (the cache and a prompt of `t` rows' buffers)
    pub fn pass_bytes(t: usize, cap: usize) -> u64 {
        let cache = LAYERS * 2 * cap * KVW * 4;
        let prompt = t * (HIDDEN * 2 + QKV * 4 + HIDDEN * 4 + HIDDEN * 2 + HIDDEN * 4 + 2 * FFN * 4 + FFN * 2 + HIDDEN * 4);
        (cache + prompt + VOCAB * 4 + (64 << 20)) as u64
    }

    pub fn cache(&self, cap: usize) -> Result<Cache> {
        let gpu = &self.gpu;
        let mut k = Vec::with_capacity(LAYERS);
        let mut v = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            k.push(DevBuf::f32(gpu, cap * KVW)?);
            v.push(DevBuf::f32(gpu, cap * KVW)?);
        }
        // SAFETY: a size query.
        let sc = unsafe { (ffi::api()?.attn1_scratch)(cap as i64, HEADS as i64, HEAD as i64) } as usize;
        let one = One {
            cs: DevBuf::f32(gpu, HEAD)?,
            x: DevBuf::f32(gpu, HIDDEN)?,
            h: DevBuf::f32(gpu, HIDDEN)?,
            qkv: DevBuf::f32(gpu, QKV)?,
            att: DevBuf::f32(gpu, QW)?,
            o: DevBuf::f32(gpu, HIDDEN)?,
            wide: DevBuf::f32(gpu, 2 * FFN)?,
            act: DevBuf::f32(gpu, FFN)?,
            scratch: DevBuf::f32(gpu, sc)?,
            logits: DevBuf::f32(gpu, VOCAB)?,
        };
        Ok(Cache { k, v, len: 0, cap, one: Some(one) })
    }

    /// y [m.rows] = m x (+ bias), one row
    fn gemv(&self, m: &Mat, x: &DevBuf, y: &DevBuf) -> Result<()> {
        let k = ffi::api()?;
        let bias = m.bias.as_ref().map_or(std::ptr::null(), |b| b.fp().cast_const());
        // SAFETY: rows x cols bf16, x [cols], y [rows], bias [rows] or null.
        ffi::check(unsafe { (k.bf16_gemv)(self.gpu.raw(), m.w.ptr(), x.fp(), m.rows as i64, m.cols as i64, bias, y.fp()) }, "bf16 product")
    }

    fn to_bf16(&self, x: &DevBuf, n: usize, out: &DevBuf) -> Result<()> {
        let k = ffi::api()?;
        // SAFETY: n floats in, n bf16 out.
        ffi::check(unsafe { (k.to_bf16)(self.gpu.raw(), x.fp(), out.ptr(), n as i64) }, "to bf16")
    }

    fn cache_put(&self, c: &Cache, l: usize, qkv: &DevBuf, t: usize) -> Result<()> {
        let k = ffi::api()?;
        // SAFETY: the rows' k and v into their cache rows (stride kv_heads * head).
        unsafe {
            ffi::check((k.copy_rows)(self.gpu.raw(), qkv.fp().add(QW), QKV as i64, c.k[l].fp().add(c.len * KVW), KVW as i64, t as i64, KVW as i64), "k cache")?;
            ffi::check((k.copy_rows)(self.gpu.raw(), qkv.fp().add(QW + KVW), QKV as i64, c.v[l].fp().add(c.len * KVW), KVW as i64, t as i64, KVW as i64), "v cache")
        }
    }

    /// The logits of the last row of x (float32 [HIDDEN] at `row`)
    fn logits(&self, nsd: &Nsd, x: &DevBuf, h: &DevBuf, logits: &DevBuf) -> Result<Vec<f32>> {
        nsd.rms_norm_mod(x.ptr(), Dt::F32, 1, HIDDEN, self.out_norm.ptr(), EPS, none(), none(), none(), h.ptr(), Dt::F32)?;
        self.gemv(&self.head, h, logits)?;
        nsd.wait()?;
        logits.to_f32()
    }

    /// The prompt's pass over rows `x` float32 [t][3584] at positions `pos` (the cache empty, causal); the last row's logits.
    /// `tap` sees each layer's output
    pub fn prompt(&self, nsd: &Nsd, c: &mut Cache, x: &DevBuf, pos: &[[u32; 3]], tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<Vec<f32>> {
        let gpu = &self.gpu;
        let t = pos.len();
        if c.len != 0 || t > c.cap {
            return Err(Error(format!("a prompt of {t} into a cache of {} holding {}", c.cap, c.len)));
        }
        let cs = DevBuf::from_f32(gpu, &rope_table(pos))?;
        let h = DevBuf::new(gpu, t * HIDDEN * 2)?;
        let qkv = DevBuf::f32(gpu, t * QKV)?;
        let att = DevBuf::f32(gpu, t * QW)?;
        let att16 = DevBuf::new(gpu, t * QW * 2)?;
        let o = DevBuf::f32(gpu, t * HIDDEN)?;
        let wide = DevBuf::f32(gpu, t * 2 * FFN)?;
        let act = DevBuf::new(gpu, t * FFN * 2)?;
        let lin = |m: &Mat, inp: &DevBuf, out: &DevBuf| -> Result<()> {
            let bias = m.bias.as_ref().map_or(none(), |b| b.ptr() as *const _);
            nsd.linear(inp.ptr(), Dt::BF16, t, m.cols, m.w.ptr(), m.rows, bias, out.ptr(), Dt::F32)
        };
        for (l, ly) in self.layers.iter().enumerate() {
            nsd.rms_norm_mod(x.ptr(), Dt::F32, t, HIDDEN, ly.attn_norm.ptr(), EPS, none(), none(), none(), h.ptr(), Dt::BF16)?;
            lin(&ly.qkv, &h, &qkv)?;
            nsd.rope(qkv.ptr(), Dt::F32, t, HEADS, HEAD, QKV, cs.ptr(), HEAD)?;
            nsd.rope(qkv.fp().wrapping_add(QW).cast(), Dt::F32, t, KV_HEADS, HEAD, QKV, cs.ptr(), HEAD)?;
            self.cache_put(c, l, &qkv, t)?;
            nsd.attention_causal(qkv.ptr(), c.k[l].ptr(), c.v[l].ptr(), Dt::F32, t, HEADS, KV_HEADS, HEAD, QKV, KVW, att.ptr())?;
            self.to_bf16(&att, t * QW, &att16)?;
            lin(&ly.o, &att16, &o)?;
            nsd.gate_add(x.ptr(), Dt::F32, t, HIDDEN, o.ptr(), Dt::F32, none(), none())?;
            nsd.rms_norm_mod(x.ptr(), Dt::F32, t, HIDDEN, ly.ffn_norm.ptr(), EPS, none(), none(), none(), h.ptr(), Dt::BF16)?;
            lin(&ly.gu, &h, &wide)?;
            nsd.swiglu(wide.ptr(), Dt::F32, t, FFN, act.ptr(), Dt::BF16)?;
            lin(&ly.down, &act, &o)?;
            nsd.gate_add(x.ptr(), Dt::F32, t, HIDDEN, o.ptr(), Dt::F32, none(), none())?;
            tap(&format!("layer-{l}"), x)?;
        }
        c.len = t;
        let one = c.one.as_ref().ok_or_else(|| Error("the cache's buffers are in use".into()))?;
        let last = x.view((t - 1) * HIDDEN * 4, HIDDEN * 4)?;
        let r = self.logits(nsd, &last, &one.h, &one.logits);
        drop((h, qkv, att, att16, o, wide, act, cs));
        r
    }

    /// One token's pass: its embedding `emb` float32 [3584] at M-RoPE position `pos` (a written token: the same on all three
    /// axes); its logits. Row by row this is also the prompt's float32 pass (`Captioner::write`'s exact mode, the parity check)
    pub fn step(&self, nsd: &Nsd, c: &mut Cache, emb: &[f32], pos: [u32; 3]) -> Result<Vec<f32>> {
        if c.len + 1 > c.cap {
            return Err(Error(format!("the cache holds {} tokens", c.cap)));
        }
        let w = c.one.take().ok_or_else(|| Error("the cache's buffers are in use".into()))?;
        let r = self.step_with(nsd, c, &w, emb, pos);
        c.one = Some(w);
        r
    }

    fn step_with(&self, nsd: &Nsd, c: &mut Cache, w: &One, emb: &[f32], pos: [u32; 3]) -> Result<Vec<f32>> {
        let k = ffi::api()?;
        let gpu = &self.gpu;
        w.x.write(0, &f32_bytes(emb))?;
        w.cs.write(0, &f32_bytes(&rope_table(&[pos])))?;
        for (l, ly) in self.layers.iter().enumerate() {
            nsd.rms_norm_mod(w.x.ptr(), Dt::F32, 1, HIDDEN, ly.attn_norm.ptr(), EPS, none(), none(), none(), w.h.ptr(), Dt::F32)?;
            self.gemv(&ly.qkv, &w.h, &w.qkv)?;
            nsd.rope(w.qkv.ptr(), Dt::F32, 1, HEADS, HEAD, QKV, w.cs.ptr(), HEAD)?;
            nsd.rope(w.qkv.fp().wrapping_add(QW).cast(), Dt::F32, 1, KV_HEADS, HEAD, QKV, w.cs.ptr(), HEAD)?;
            self.cache_put(c, l, &w.qkv, 1)?;
            // SAFETY: one query row over the cache's len + 1 rows; scratch sized for the cache.
            ffi::check(unsafe {
                (k.attn1)(gpu.raw(), w.qkv.fp(), c.k[l].fp(), c.v[l].fp(), (c.len + 1) as i64, KVW as i64, HEADS as i64, KV_HEADS as i64, HEAD as i64, w.scratch.fp(),
                          w.att.fp())
            }, "attention")?;
            self.gemv(&ly.o, &w.att, &w.o)?;
            nsd.gate_add(w.x.ptr(), Dt::F32, 1, HIDDEN, w.o.ptr(), Dt::F32, none(), none())?;
            nsd.rms_norm_mod(w.x.ptr(), Dt::F32, 1, HIDDEN, ly.ffn_norm.ptr(), EPS, none(), none(), none(), w.h.ptr(), Dt::F32)?;
            self.gemv(&ly.gu, &w.h, &w.wide)?;
            nsd.swiglu(w.wide.ptr(), Dt::F32, 1, FFN, w.act.ptr(), Dt::F32)?;
            self.gemv(&ly.down, &w.act, &w.o)?;
            nsd.gate_add(w.x.ptr(), Dt::F32, 1, HIDDEN, w.o.ptr(), Dt::F32, none(), none())?;
        }
        c.len += 1;
        self.logits(nsd, &w.x, &w.h, &w.logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_sections_turn_with_their_axis() {
        // frequency 0 turns with the time position, 16 with the row, 40 with the column
        let t = rope_table(&[[3, 5, 7]]);
        assert!((t[0] - 3f32.cos()).abs() < 1e-6);
        let a16 = 5.0 / THETA.powf(2.0 * 16.0 / HEAD as f64);
        assert!((t[32] - a16.cos() as f32).abs() < 1e-6);
        let a40 = 7.0 / THETA.powf(2.0 * 40.0 / HEAD as f64);
        assert!((t[81] - a40.sin() as f32).abs() < 1e-6);
    }
}
