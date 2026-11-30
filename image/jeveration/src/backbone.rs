//! The frozen backbone: Qwen3.5-4B's language model (llama.cpp's GGUF, the weights as stored on the card: Q8_0) with
//! Jeveration's rank-256 LoRAs on every projection (attention q k v o, DeltaNet qkv z out, the MLPs' gate up down),
//! and its one pass: the prompt in the chat template, then the 128 decision rows, which see each other both ways in the
//! full-attention layers. Its output: the decision rows' final normed states [128, 2560].
//!
//! ```text
//!   <|im_start|>user\nGenerate an image: {prompt, at most 128 tokens}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
//!   per layer:  h = norm(x);  x += linear(h) or full(h);  x += down(silu(gate(h')) * up(h')),  h' = norm(x)
//!     full:    q | gate = Wq h (a gate a head), k, v;  q, k RMS-normed per head, rotary on the first 64 of 256 features;
//!              causal over the prompt rows, the decision rows see every row;  out = Wo (attn * sigmoid(gate))
//!     linear:  qkv = Wqkv h, z = Wz h;  conv (4 taps, causal) + SiLU;  q, k L2-normed, the delta rule over the rows in
//!              order (state 32 heads x 128 x 128), gates from alpha / beta;  out = Wo (rms_norm(o) * silu(z))
//! ```
//!
//! Activations float32 (the residual stream, the norms, attention, the recurrence); a product reads its input as
//! bfloat16 against the Q8_0 matrix expanded to bfloat16 a slice at a time (`Nsd::linear_q`), the reference's own
//! precision; the LoRAs are float32 (as the reference's: its adapters are float32 parameters beside bfloat16 weights).

use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use nextsycl_core::{Arena, DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::f16_to_f32;
use nextsycl_gguf::{GType, Gguf};
use nextsycl_tok::Tokenizer;

use crate::ffi::{self, check};
use crate::weights::Src;

/// the prompt's longest cut (MAX_PROMPT_TOKENS)
pub const MAX_PROMPT: usize = 128;
const RANK: usize = 256;
/// the chat template around a prompt (add_generation_prompt, enable_thinking=False)
const HEAD: &str = "<|im_start|>user\nGenerate an image: ";
const TAIL: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
/// the most rows a pass takes (the template, the prompt, the 128 decision rows)
const MAX_ROWS: usize = 512;

/// A weight matrix on the card as the GGUF stores it (Q8_0), or as bfloat16 (what was float32 or half there)
struct Mat {
    buf: DevBuf,
    /// the GGUF type code `linear_q` takes: 8 Q8_0, 30 BF16
    qt: u32,
    n: usize,
    k: usize,
}

/// A LoRA's two factors, float32: A [256, k], B [n, 256]
struct Lora {
    a: DevBuf,
    b: DevBuf,
}

struct Proj {
    w: Mat,
    lora: Option<Lora>,
}

struct Full {
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    q_norm: DevBuf,
    k_norm: DevBuf,
}

struct Linear {
    qkv: Proj,
    z: Proj,
    out: Proj,
    alpha: Mat,
    beta: Mat,
    conv: DevBuf,
    dt: DevBuf,
    a: DevBuf,
    norm: DevBuf,
}

struct Layer {
    attn_norm: DevBuf,
    post_norm: DevBuf,
    full: Option<Full>,
    linear: Option<Linear>,
    gate: Proj,
    up: Proj,
    down: Proj,
}

struct Geom {
    layers: usize,
    n_embd: usize,
    n_ff: usize,
    heads: usize,
    heads_kv: usize,
    head: usize,
    n_rot: usize,
    theta: f32,
    eps: f32,
    conv: usize,
    state: usize,
    k_heads: usize,
    v_heads: usize,
    inner: usize,
    interval: usize,
}

impl Geom {
    fn read(f: &Gguf) -> Result<Geom> {
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| Error(format!("no {}.{k}", f.architecture())));
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64()).map(|v| v as f32).ok_or_else(|| Error(format!("no {}.{k}", f.architecture())));
        let g = Geom {
            layers: u("block_count")? - u("nextn_predict_layers").unwrap_or(0),
            n_embd: u("embedding_length")?,
            n_ff: u("feed_forward_length")?,
            heads: u("attention.head_count")?,
            heads_kv: u("attention.head_count_kv")?,
            head: u("attention.key_length")?,
            n_rot: u("rope.dimension_count")?,
            theta: fl("rope.freq_base")?,
            eps: fl("attention.layer_norm_rms_epsilon")?,
            conv: u("ssm.conv_kernel")?,
            state: u("ssm.state_size")?,
            k_heads: u("ssm.group_count")?,
            v_heads: u("ssm.time_step_rank")?,
            inner: u("ssm.inner_size")?,
            interval: u("full_attention_interval")?,
        };
        if g.state != 128 || g.inner != g.v_heads * g.state || g.head != 256 || g.n_embd != 2560 || !g.heads.is_multiple_of(g.heads_kv) {
            return Err(Error(format!("the backbone is Jeveration's Qwen3.5-4B (2560 wide, heads of 256, DeltaNet states of 128); this file: {} wide, head {}, state {}",
                                     g.n_embd, g.head, g.state)));
        }
        Ok(g)
    }
    fn full(&self, l: usize) -> bool {
        (l + 1).is_multiple_of(self.interval)
    }
    /// the conv's channels: q, k and v
    fn conv_dim(&self) -> usize {
        2 * self.k_heads * self.state + self.v_heads * self.state
    }
}

/// The residual-stream rows kept after the asked layer counts: (layer count, [rows, hidden])
pub type Taps = Vec<(usize, Vec<f32>)>;

pub struct Backbone {
    g: Geom,
    file: Gguf,
    tok: Tokenizer,
    layers: Vec<Layer>,
    out_norm: DevBuf,
    arena: Arena,
    gpu: Arc<Gpu>,
    pub lora_bytes: u64,
    pub bytes: u64,
}

/// transformers' grouped value heads to llama.cpp's tiled order (`_reorder_v_heads`): the rows (or columns) of
/// `heads` heads of `dim` each, from head g r + v (g a key head, v of r) to v nk + g
pub fn tile_heads(x: &[f32], heads: usize, nk: usize, dim: usize, inner: usize) -> Vec<f32> {
    let r = heads / nk;
    let block = dim * inner;
    let mut out = vec![0f32; x.len()];
    for g in 0..nk {
        for v in 0..r {
            let from = (g * r + v) * block;
            let to = (v * nk + g) * block;
            out[to..to + block].copy_from_slice(&x[from..from + block]);
        }
    }
    out
}

/// One GGUF row of Q8_0 blocks (f16 scale, 32 int8) as float32
fn dequant_q8_0(row: &[u8], out: &mut [f32]) {
    for (b, o) in row.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for (x, q) in o.iter_mut().zip(&b[2..]) {
            *x = *q as i8 as f32 * d;
        }
    }
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| {
        let b = x.to_bits();
        let r = if (b & 0x7fff_ffff) > 0x7f80_0000 { b >> 16 | 0x40 } else { b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16 };
        (r as u16).to_le_bytes()
    }).collect()
}

/// A GGUF tensor as float32 on the host (F32, F16, BF16, Q8_0)
fn host_f32(f: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name).ok_or_else(|| Error(format!("the backbone's file has no {name}")))?;
    let raw = f.read(t).map_err(|e| Error(e.0))?;
    let n = t.elements() as usize;
    Ok(match t.ty {
        GType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        GType::F16 => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        GType::BF16 => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
        GType::Q8_0 => {
            let mut out = vec![0f32; n];
            dequant_q8_0(&raw, &mut out);
            out
        }
        ty => return Err(Error(format!("{name}: {} (F32, F16, BF16 and Q8_0 are read)", ty.name()))),
    })
}

fn vec_f32(f: &Gguf, gpu: &Arc<Gpu>, name: &str) -> Result<DevBuf> {
    DevBuf::from_f32(gpu, &host_f32(f, name)?)
}

/// A matrix [n, k] by its GGUF name: Q8_0 stays as stored, the rest becomes bfloat16
fn mat(f: &Gguf, gpu: &Arc<Gpu>, name: &str, bytes: &Cell<u64>) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| Error(format!("the backbone's file has no {name}")))?;
    let (n, k) = (t.shape[0] as usize, t.shape[1..].iter().product::<u64>() as usize);
    let (raw, qt) = if t.ty == GType::Q8_0 { (f.read(t).map_err(|e| Error(e.0))?, 8) } else { (bf16_bytes(&host_f32(f, name)?), 30) };
    bytes.set(bytes.get() + raw.len() as u64);
    let buf = DevBuf::new(gpu, raw.len())?;
    buf.write(0, &raw)?;
    Ok(Mat { buf, qt, n, k })
}

impl Backbone {
    /// The model on `gpu` with the checkpoint's LoRAs (`s`: its "ema." tensors)
    pub fn load(file: &Path, s: &Src, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Backbone> {
        let f = Gguf::open(file).map_err(|e| Error(e.0))?;
        if f.architecture() != "qwen35" {
            return Err(Error(format!("{}: a {} file; Jeveration's backbone is Qwen3.5-4B (qwen35)", file.display(), f.architecture())));
        }
        let g = Geom::read(&f)?;
        let tok = Tokenizer::from_gguf(&f).map_err(Error)?;
        let (nk, nv, sd) = (g.k_heads, g.v_heads, g.state);
        let bytes = Cell::new(0u64);
        let lora_bytes = Cell::new(0u64);
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let p = format!("lm.layers.{l}.");
            // a projection with its LoRA: `rows` / `cols` put the value heads of B's rows / A's columns in llama.cpp's order
            let proj = |gguf: &str, lname: &str, rows: Option<usize>, cols: Option<usize>| -> Result<Proj> {
                let w = mat(&f, gpu, &n(gguf), &bytes)?;
                let a_sh = s.shape(&format!("{p}{lname}.lora_A"))?;
                let b_sh = s.shape(&format!("{p}{lname}.lora_B"))?;
                if a_sh[0] != RANK || b_sh[1] != RANK || a_sh[1] != w.k || b_sh[0] != w.n {
                    return Err(Error(format!("{p}{lname}: a LoRA of {a_sh:?} / {b_sh:?} on a {} x {} matrix (rank 256 wanted)", w.n, w.k)));
                }
                let mut a = s.f32(&format!("{p}{lname}.lora_A"))?;
                let mut b = s.f32(&format!("{p}{lname}.lora_B"))?;
                // B's rows from `rows` on are value heads (qkv's v part, z); A's columns are value heads (out)
                if let Some(r0) = rows {
                    let tiled = tile_heads(&b[r0 * RANK..], nv, nk, sd, RANK);
                    b[r0 * RANK..].copy_from_slice(&tiled);
                }
                if let Some(c) = cols {
                    for row in a.chunks_exact_mut(c) {
                        let tiled = tile_heads(row, nv, nk, sd, 1);
                        row.copy_from_slice(&tiled);
                    }
                }
                lora_bytes.set(lora_bytes.get() + ((a.len() + b.len()) * 4) as u64);
                Ok(Proj { w, lora: Some(Lora { a: DevBuf::from_f32(gpu, &a)?, b: DevBuf::from_f32(gpu, &b)? }) })
            };
            let (full, linear) = if g.full(l) {
                (Some(Full {
                    q: proj("attn_q", "self_attn.q_proj", None, None)?,
                    k: proj("attn_k", "self_attn.k_proj", None, None)?,
                    v: proj("attn_v", "self_attn.v_proj", None, None)?,
                    o: proj("attn_output", "self_attn.o_proj", None, None)?,
                    q_norm: vec_f32(&f, gpu, &n("attn_q_norm"))?,
                    k_norm: vec_f32(&f, gpu, &n("attn_k_norm"))?,
                }), None)
            } else {
                (None, Some(Linear {
                    qkv: proj("attn_qkv", "linear_attn.in_proj_qkv", Some(2 * nk * sd), None)?,
                    z: proj("attn_gate", "linear_attn.in_proj_z", Some(0), None)?,
                    out: proj("ssm_out", "linear_attn.out_proj", None, Some(nv * sd))?,
                    alpha: mat(&f, gpu, &n("ssm_alpha"), &bytes)?,
                    beta: mat(&f, gpu, &n("ssm_beta"), &bytes)?,
                    conv: vec_f32(&f, gpu, &n("ssm_conv1d"))?,
                    dt: vec_f32(&f, gpu, &format!("blk.{l}.ssm_dt.bias"))?,
                    a: vec_f32(&f, gpu, &format!("blk.{l}.ssm_a"))?,
                    norm: vec_f32(&f, gpu, &n("ssm_norm"))?,
                }))
            };
            layers.push(Layer {
                attn_norm: vec_f32(&f, gpu, &n("attn_norm"))?,
                post_norm: vec_f32(&f, gpu, &n("post_attention_norm"))?,
                full,
                linear,
                gate: proj("ffn_gate", "mlp.gate_proj", None, None)?,
                up: proj("ffn_up", "mlp.up_proj", None, None)?,
                down: proj("ffn_down", "mlp.down_proj", None, None)?,
            });
            if l % 8 == 7 {
                log(format!("jeveration: backbone layer {} of {} ({:.1} GiB + {:.1} GiB of LoRAs)", l + 1, g.layers, bytes.get() as f64 / (1u64 << 30) as f64,
                            lora_bytes.get() as f64 / (1u64 << 30) as f64));
            }
        }
        let out_norm = vec_f32(&f, gpu, "output_norm.weight")?;
        let arena = Arena::new(gpu, 768 << 20)?;
        Ok(Backbone { g, file: f, tok, layers, out_norm, arena, gpu: gpu.clone(), lora_bytes: lora_bytes.get(), bytes: bytes.get() })
    }

    pub fn hidden(&self) -> usize {
        self.g.n_embd
    }

    /// The template's ids for a prompt (the prompt cut to 128 tokens)
    pub fn ids(&self, prompt: &str) -> Vec<u32> {
        let mut ids = self.tok.encode(HEAD);
        let mut p = self.tok.encode_ordinary(prompt);
        p.truncate(MAX_PROMPT);
        ids.extend(p);
        ids.extend(self.tok.encode(TAIL));
        ids
    }

    /// The token embeddings [ids, 2560] float32 on the host
    fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let t = self.file.tensor("token_embd.weight").ok_or_else(|| Error("the backbone's file has no token_embd.weight".into()))?;
        if t.ty != GType::Q8_0 {
            return Err(Error(format!("token_embd.weight: {} (Q8_0 wanted)", t.ty.name())));
        }
        let ne = self.g.n_embd;
        let rb = ne / 32 * 34;
        let mut out = vec![0f32; ids.len() * ne];
        let mut row = vec![0u8; rb];
        for (r, id) in ids.iter().enumerate() {
            self.file.read_into(t, *id as u64 * rb as u64, &mut row).map_err(|e| Error(e.0))?;
            dequant_q8_0(&row, &mut out[r * ne..(r + 1) * ne]);
        }
        Ok(out)
    }

    /// out [t, mat.n] = x . W^T (x: the rows as bfloat16, `xf` the same as float32 for the LoRA)
    fn product(&self, nsd: &Nsd, p: &Proj, xb: &DevBuf, xf: &DevBuf, t: usize, out: &DevBuf) -> Result<()> {
        nsd.linear_q(xb.ptr(), Dt::BF16, t, p.w.k, p.w.buf.ptr(), p.w.qt, p.w.n, none(), out.ptr(), Dt::F32, 0)?;
        if let Some(l) = &p.lora {
            let mid = self.arena.f32(t * RANK)?;
            nsd.linear(xf.ptr(), Dt::F32, t, p.w.k, l.a.ptr(), RANK, none(), mid.ptr(), Dt::F32)?;
            nsd.linear_acc(mid.ptr(), Dt::F32, t, RANK, l.b.ptr(), p.w.n, out.ptr())?;
        }
        Ok(())
    }

    /// A projection that carries no LoRA
    fn plain(&self, nsd: &Nsd, m: &Mat, xb: &DevBuf, t: usize, out: &DevBuf) -> Result<()> {
        nsd.linear_q(xb.ptr(), Dt::BF16, t, m.k, m.buf.ptr(), m.qt, m.n, none(), out.ptr(), Dt::F32, 0)
    }

    fn bf16(&self, xf: &DevBuf, n: usize) -> Result<DevBuf> {
        let k = ffi::api()?;
        let b = self.arena.bytes(n * 2)?;
        // SAFETY: n floats in, n bfloat16 out.
        check(unsafe { (k.to_bf16)(self.gpu.raw(), xf.fp(), b.ptr(), n as i64) }, "to bfloat16")?;
        Ok(b)
    }

    /// norm(x) * w as float32 and bfloat16
    fn norm(&self, nsd: &Nsd, x: &DevBuf, w: &DevBuf, t: usize) -> Result<(DevBuf, DevBuf)> {
        let ne = self.g.n_embd;
        let hf = self.arena.f32(t * ne)?;
        nsd.rms_norm_mod(x.ptr(), Dt::F32, t, ne, w.ptr(), self.g.eps, none(), none(), none(), hf.ptr(), Dt::F32)?;
        let hb = self.bf16(&hf, t * ne)?;
        Ok((hf, hb))
    }

    /// A full-attention layer on h [t, n_embd]: its output [t, n_embd]; the first `prompt` rows causal, the rest see all
    fn full(&self, nsd: &Nsd, a: &Full, hf: &DevBuf, hb: &DevBuf, t: usize, prompt: usize) -> Result<DevBuf> {
        let (g, k) = (&self.g, ffi::api()?);
        let (hq, hk, d) = (g.heads, g.heads_kv, g.head);
        let raw = self.gpu.raw();
        let qf = self.arena.f32(t * hq * 2 * d)?;
        let kr = self.arena.f32(t * hk * d)?;
        let vr = self.arena.f32(t * hk * d)?;
        self.product(nsd, &a.q, hb, hf, t, &qf)?;
        self.product(nsd, &a.k, hb, hf, t, &kr)?;
        self.product(nsd, &a.v, hb, hf, t, &vr)?;
        let q = self.arena.f32(t * hq * d)?;
        let kn = self.arena.f32(t * hk * d)?;
        let att = self.arena.f32(t * hq * d)?;
        // SAFETY: the rows and heads as named in jv.h.
        unsafe {
            check((k.qk_norm_rope)(raw, qf.fp(), (hq * 2 * d) as i64, (2 * d) as i64, q.fp(), (hq * d) as i64, t as i64, hq as i64, d as i64, a.q_norm.fp(), g.eps,
                                   g.n_rot as i64, g.theta, 0), "q norm rope")?;
            check((k.qk_norm_rope)(raw, kr.fp(), (hk * d) as i64, d as i64, kn.fp(), (hk * d) as i64, t as i64, hk as i64, d as i64, a.k_norm.fp(), g.eps,
                                   g.n_rot as i64, g.theta, 0), "k norm rope")?;
            check((k.attn)(raw, q.fp(), (hq * d) as i64, kn.fp(), vr.fp(), (hk * d) as i64, t as i64, prompt as i64, hq as i64, hk as i64, d as i64, att.fp()), "attention")?;
            check((k.gate_mul)(raw, att.fp(), qf.fp(), (hq * 2 * d) as i64, t as i64, hq as i64, d as i64), "output gate")?;
        }
        let ab = self.bf16(&att, t * hq * d)?;
        let out = self.arena.f32(t * g.n_embd)?;
        self.product(nsd, &a.o, &ab, &att, t, &out)?;
        Ok(out)
    }

    /// A DeltaNet layer on h [t, n_embd]: its output [t, n_embd]
    fn linear(&self, nsd: &Nsd, a: &Linear, hf: &DevBuf, hb: &DevBuf, t: usize) -> Result<DevBuf> {
        let (g, k) = (&self.g, ffi::api()?);
        let (hv, hk, d, cd) = (g.v_heads, g.k_heads, g.state, g.conv_dim());
        let raw = self.gpu.raw();
        let qkv = self.arena.f32(t * cd)?;
        let z = self.arena.f32(t * g.inner)?;
        self.product(nsd, &a.qkv, hb, hf, t, &qkv)?;
        self.product(nsd, &a.z, hb, hf, t, &z)?;
        let beta = self.arena.f32(t * hv)?;
        let alpha = self.arena.f32(t * hv)?;
        self.plain(nsd, &a.beta, hb, t, &beta)?;
        self.plain(nsd, &a.alpha, hb, t, &alpha)?;
        let eg = self.arena.f32(t * hv * d)?;
        let co = self.arena.f32(t * cd)?;
        let q = self.arena.f32(t * hv * d)?;
        let kk = self.arena.f32(t * hv * d)?;
        let v = self.arena.f32(t * hv * d)?;
        let o = self.arena.f32(t * hv * d)?;
        let y = self.arena.f32(t * g.inner)?;
        let s = self.arena.f32(hv * d * d)?;
        s.fill(0)?;
        let qd = hk * d;
        // SAFETY: the buffers as named in jv.h.
        unsafe {
            check((k.gdn_gates)(raw, alpha.fp(), beta.fp(), a.dt.fp(), a.a.fp(), eg.fp(), t as i64, hv as i64, d as i64), "gates")?;
            check((k.conv_silu)(raw, qkv.fp(), a.conv.fp(), co.fp(), t as i64, cd as i64, g.conv as i32), "conv silu")?;
            check((k.expand)(raw, co.fp(), cd as i64, q.fp(), t as i64, hk as i64, hv as i64, d as i64), "expand q")?;
            check((k.expand)(raw, co.fp().add(qd), cd as i64, kk.fp(), t as i64, hk as i64, hv as i64, d as i64), "expand k")?;
            check((k.expand)(raw, co.fp().add(2 * qd), cd as i64, v.fp(), t as i64, hv as i64, hv as i64, d as i64), "expand v")?;
            check((k.l2_norm)(raw, q.fp(), (t * hv) as i64, d as i64, g.eps), "l2 q")?;
            check((k.l2_norm)(raw, kk.fp(), (t * hv) as i64, d as i64, g.eps), "l2 k")?;
            check((k.scan)(raw, q.fp(), kk.fp(), v.fp(), eg.fp(), beta.fp(), s.fp(), o.fp(), t as i64, hv as i64), "delta rule")?;
            check((k.gdn_out)(raw, o.fp(), z.fp(), g.inner as i64, a.norm.fp(), y.fp(), t as i64, hv as i64, d as i64, g.eps), "gated norm")?;
        }
        let yb = self.bf16(&y, t * g.inner)?;
        let out = self.arena.f32(t * g.n_embd)?;
        self.product(nsd, &a.out, &yb, &y, t, &out)?;
        Ok(out)
    }

    /// One layer on the residual stream x [t, n_embd] (in place)
    fn layer(&self, nsd: &Nsd, ly: &Layer, x: &DevBuf, t: usize, prompt: usize) -> Result<()> {
        let (g, k) = (&self.g, ffi::api()?);
        let (ne, ff) = (g.n_embd, g.n_ff);
        let raw = self.gpu.raw();
        let mark = self.arena.mark();
        let (hf, hb) = self.norm(nsd, x, &ly.attn_norm, t)?;
        let out = match (&ly.full, &ly.linear) {
            (Some(a), _) => self.full(nsd, a, &hf, &hb, t, prompt)?,
            (_, Some(a)) => self.linear(nsd, a, &hf, &hb, t)?,
            _ => return Err(Error("a layer that is neither".into())),
        };
        // SAFETY: both [t, n_embd].
        check(unsafe { (k.add)(raw, x.fp(), out.fp(), (t * ne) as i64) }, "residual")?;
        self.arena.rewind(mark);
        let (hf, hb) = self.norm(nsd, x, &ly.post_norm, t)?;
        let gate = self.arena.f32(t * ff)?;
        let up = self.arena.f32(t * ff)?;
        self.product(nsd, &ly.gate, &hb, &hf, t, &gate)?;
        self.product(nsd, &ly.up, &hb, &hf, t, &up)?;
        let act = self.arena.f32(t * ff)?;
        let actb = self.arena.bytes(t * ff * 2)?;
        // SAFETY: t x ff floats each, the bfloat16 copy t x ff.
        check(unsafe { (k.swiglu)(raw, gate.fp(), up.fp(), act.fp(), actb.ptr(), (t * ff) as i64) }, "swiglu")?;
        let down = self.arena.f32(t * ne)?;
        self.product(nsd, &ly.down, &actb, &act, t, &down)?;
        // SAFETY: both [t, n_embd].
        check(unsafe { (k.add)(raw, x.fp(), down.fp(), (t * ne) as i64) }, "residual")?;
        self.arena.rewind(mark);
        Ok(())
    }

    /// The pass: the prompt's ids then the decision rows [n, hidden] -> the decision rows' final normed states
    /// [n, hidden] float32; `taps` (layer counts) also keeps the residual stream's decision rows after those layers
    pub fn decide_tapped(&self, nsd: &Nsd, ids: &[u32], rows: &[f32], taps: &[usize]) -> Result<(DevBuf, Taps)> {
        let ne = self.g.n_embd;
        let n = rows.len() / ne;
        let p = ids.len();
        let t = p + n;
        if t > MAX_ROWS || n == 0 || rows.len() != n * ne {
            return Err(Error(format!("a pass of {t} rows ({p} prompt, {n} decision) - at most {MAX_ROWS}")));
        }
        let mut x0 = self.embed(ids)?;
        x0.extend_from_slice(rows);
        let x = DevBuf::from_f32(&self.gpu, &x0)?;
        self.arena.reset();
        let mut kept = Vec::new();
        for (l, ly) in self.layers.iter().enumerate() {
            self.layer(nsd, ly, &x, t, p)?;
            if taps.contains(&(l + 1)) {
                nsd.wait()?;
                let all = x.to_f32()?;
                kept.push((l + 1, all[p * ne..].to_vec()));
            }
        }
        let out = DevBuf::f32(&self.gpu, n * ne)?;
        let tail = x.view(p * ne * 4, n * ne * 4)?;
        nsd.rms_norm_mod(tail.ptr(), Dt::F32, n, ne, self.out_norm.ptr(), self.g.eps, none(), none(), none(), out.ptr(), Dt::F32)?;
        Ok((out, kept))
    }

    pub fn decide(&self, nsd: &Nsd, ids: &[u32], rows: &[f32]) -> Result<DevBuf> {
        self.decide_tapped(nsd, ids, rows, &[]).map(|r| r.0)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn value_heads_tile_as_llama_cpp() {
        // 4 value heads over 2 key heads (2 each), one value a head: grouped [g0v0, g0v1, g1v0, g1v1] -> tiled
        // [g0v0, g1v0, g0v1, g1v1]
        let x = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(super::tile_heads(&x, 4, 2, 1, 1), vec![0.0, 2.0, 1.0, 3.0]);
    }

    #[test]
    fn q8_0_rows_dequantize() {
        // one block: scale 0.5 (half 0x3800), values -2, 3, 0 ...
        let mut b = vec![0u8; 34];
        b[0] = 0x00;
        b[1] = 0x38;
        b[2] = (-2i8) as u8;
        b[3] = 3;
        let mut out = [0f32; 32];
        super::dequant_q8_0(&b, &mut out);
        assert_eq!((out[0], out[1], out[2]), (-1.0, 1.5, 0.0));
    }

    #[test]
    fn bf16_bytes_round_to_even() {
        let b = super::bf16_bytes(&[1.0, 1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0]);
        let v: Vec<u16> = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(v, vec![0x3f80, 0x3f80, 0x3f82]);
    }
}
