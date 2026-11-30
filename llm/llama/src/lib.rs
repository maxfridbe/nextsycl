//! llama-architecture models (llama.cpp's `llama`: DeepSeek-LLM 7B - the language model of Janus-Pro - and its kin): pre-norm
//! residual blocks of multi-head (or grouped) attention with rotary positions and a SwiGLU feed-forward, one GPU. The
//! weights stay in their GGUF blocks on the card; a decode pass (up to 8 rows) goes through the Q8_1 products, a prompt
//! pass expands each matrix to half for the half GEMM. The key / value cache is half.
//!
//! ```text
//!   x = embed(tokens)
//!   per layer:  x += W_o attention(rope(W_q n), rope(W_k n), W_v n),  n = rms(x) w_attn
//!               x += W_down (silu(W_gate m) * (W_up m)),               m = rms(x) w_ffn
//!   logits = W_out rms(x) w_out
//! ```
//!
//! The GGUF's q / k rows are stored for llama.cpp's NORM rotary form (adjacent pairs), which `ns_llm_llama_rope` turns.
//! Its own kernels are in `kernels/llm/llama/`; the products, the RMS norm and the add are the glm5next engine's generic
//! kernels in the same library.

mod ffi;

use std::any::Any;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{DevBuf, Gpu};
use nextsycl_gguf::{GType, Gguf, Tensor};
use nextsycl_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, Error, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState,
                   Tap};

/// The architecture this engine serves: the file's `general.architecture`
pub const ARCH: &str = "llama";

/// The rows a decode pass takes (the Q8_1 products' widest); more rows are a prompt pass
const DEC: usize = 8;
/// A prompt pass's rows
const CHUNK: usize = 512;

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "llama (DeepSeek-LLM 7B / Janus-Pro's language model and kin: rotary attention + SwiGLU)", load, info, kernels: None,
                 chat: nextsycl_tok::janus_chat, options: &[], prepare: None }
}

/// The model's shape from the file's metadata
#[derive(Clone, Debug)]
pub struct Geometry {
    pub layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub heads: usize,
    pub heads_kv: usize,
    pub head: usize,
    pub theta: f32,
    pub eps: f32,
    pub vocab: usize,
    pub ctx: usize,
}

impl Geometry {
    pub fn read(f: &Gguf) -> std::result::Result<Geometry, String> {
        if f.architecture() != ARCH {
            return Err(format!("a {} file, not a {ARCH}", f.architecture()));
        }
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64());
        let need = |k: &str| u(k).ok_or_else(|| format!("{ARCH}.{k} missing"));
        let heads = need("attention.head_count")?;
        let n_embd = need("embedding_length")?;
        let head = u("attention.key_length").unwrap_or(n_embd / heads);
        let g = Geometry {
            layers: need("block_count")?,
            n_embd,
            n_ff: need("feed_forward_length")?,
            heads,
            heads_kv: u("attention.head_count_kv").unwrap_or(heads),
            head,
            theta: fl("rope.freq_base").unwrap_or(10000.0) as f32,
            eps: fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            vocab: f.tensor("token_embd.weight").map(|t| t.shape[0] as usize).ok_or("token_embd.weight missing")?,
            ctx: u("context_length").unwrap_or(4096),
        };
        if u("rope.dimension_count").is_some_and(|r| r != g.head) || f.arch_meta("rope.scaling.type").is_some_and(|v| v.as_str().is_some_and(|s| s != "none")) {
            return Err("a partial or scaled rotary embedding (not done here)".into());
        }
        if !g.heads.is_multiple_of(g.heads_kv) || !g.head.is_multiple_of(2) || g.head > 256 || !g.n_embd.is_multiple_of(256) || !g.n_ff.is_multiple_of(256) {
            return Err(format!("{} query heads over {} key heads of {}, {} wide / {} ff", g.heads, g.heads_kv, g.head, g.n_embd, g.n_ff));
        }
        Ok(g)
    }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = Geometry::read(f)?;
    Ok(format!("{ARCH}: {} layers of {}, {} / {} heads of {}, feed-forward {}, rotary base {}, vocabulary {}, context {}", g.layers, g.n_embd, g.heads, g.heads_kv,
               g.head, g.n_ff, g.theta, g.vocab, g.ctx))
}

/// A matrix [rows (outputs), cols (inputs)] in its stored blocks
struct Mat {
    buf: DevBuf,
    ty: GType,
    rows: usize,
    cols: usize,
}

struct Layer {
    attn_norm: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    ffn_norm: DevBuf,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// A conversation: per layer its key and value caches, half [max_ctx][kv heads x head]
pub struct LSession {
    pos: usize,
    max_ctx: usize,
    kv: Vec<(DevBuf, DevBuf)>,
}

impl SessionState for LSession {
    fn pos(&self) -> usize {
        self.pos
    }
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Generation from a fed prompt: the logits to draw the next token from, or the committed token not fed yet
pub struct LDecoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
}

impl DecoderState for LDecoder {
    fn drafts(&self) -> (u64, u64) {
        (0, 0)
    }
    fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A session's cache in host memory: per layer its keys and values up to `pos`
pub struct LCheckpoint {
    pos: usize,
    bufs: Vec<Vec<u8>>,
    bytes: usize,
}

const MAGIC: &[u8; 8] = b"NSLLAMA1";

impl CheckpointState for LCheckpoint {
    fn pos(&self) -> usize {
        self.pos
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        let u = |w: &mut dyn std::io::Write, x: usize| w.write_all(&(x as u64).to_le_bytes());
        w.write_all(MAGIC)?;
        u(w, self.pos)?;
        u(w, self.bufs.len())?;
        for b in &self.bufs {
            u(w, b.len())?;
            w.write_all(b)?;
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn read_checkpoint(r: &mut dyn std::io::Read) -> std::io::Result<LCheckpoint> {
    let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b) as usize)
    };
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a llama checkpoint"));
    }
    let pos = u(r)?;
    let n = u(r)?;
    let mut bufs = Vec::with_capacity(n);
    let mut bytes = 0;
    for _ in 0..n {
        let len = u(r)?;
        let mut v = vec![0u8; len];
        r.read_exact(&mut v)?;
        bytes += len;
        bufs.push(v);
    }
    Ok(LCheckpoint { pos, bufs, bytes })
}

/// The silo passes' work memory
struct Scratch {
    /// a product's activations in the split Q8_1 layout (DEC rows)
    xs: DevBuf,
    /// a prompt pass's rows in half (CHUNK rows)
    xh: DevBuf,
    /// the attention's partial sums (grown to the largest context seen)
    attn: Option<DevBuf>,
    /// a decode pass's rows (DEC of each): q, k, v, the attention, gate, up, the last rows normed, the logits
    q: DevBuf,
    kr: DevBuf,
    vr: DevBuf,
    att: DevBuf,
    gt: DevBuf,
    up: DevBuf,
    nr: DevBuf,
    logits: DevBuf,
}

/// The engine: the weights on its GPU
pub struct Llama<'g> {
    pub g: Geometry,
    gpu: Arc<Gpu>,
    file: &'g Gguf,
    layers: Vec<Layer>,
    embd: Tensor,
    out_norm: DevBuf,
    output: Mat,
    /// a prompt pass's matrix expanded: float32 (the expansion; none with the silo, which expands to half), then half
    /// (the GEMM's operand)
    w32: Option<DevBuf>,
    w16: DevBuf,
    /// the engine's silo (kernels/llm/llama/silo) when built and every matrix is a type its products take: decode
    /// passes on its two-row products, prompt passes' weights expanded straight to half
    silo: Option<&'static ffi::Silo>,
    scratch: Mutex<Option<Scratch>>,
    bytes: u64,
    load_s: f64,
    work: Mutex<()>,
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<Gpu>], _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(Llama::load(f, gpus, log)?))
}

impl<'g> Llama<'g> {
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], log: &mut dyn FnMut(String)) -> Result<Llama<'g>> {
        let t0 = Instant::now();
        let gpu = gpus.first().ok_or_else(|| e("no GPU"))?.clone();
        let k = ffi::api()?;
        let g = Geometry::read(f).map_err(e)?;
        let tensor = |n: &str| f.tensor(n).ok_or_else(|| e(format!("{n} missing")));
        // the silo, when built and every matrix is a type its products take (they read the blocks repacked: `repack`)
        let out_name = if f.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" };
        let names: Vec<String> = (0..g.layers).flat_map(|l| ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"].map(|p| format!("blk.{l}.{p}.weight")))
                                              .chain([out_name.to_string()]).collect();
        let silo = ffi::silo()?.filter(|s| {
            // SAFETY: arithmetic only.
            names.iter().all(|n| f.tensor(n).is_some_and(|t| t.shape.len() == 2 && unsafe { (s.supported)(t.ty.code() as i32, t.shape[1] as i64) } != 0))
        });
        let mut bytes = 0u64;
        let mut mat = |n: &str, rows: usize, cols: usize| -> Result<Mat> {
            let t = tensor(n)?;
            if t.shape.len() != 2 || t.shape[0] as usize != rows || t.shape[1] as usize != cols {
                return Err(e(format!("{n}: {:?}, a [{rows}, {cols}] matrix expected", t.shape)));
            }
            // SAFETY: arithmetic only.
            if unsafe { (k.mmvq_supported)(t.ty.code() as i32) } == 0 {
                return Err(e(format!("{n}: {} (no decode product for it)", t.ty.name())));
            }
            let mut raw = vec![0u8; t.bytes as usize];
            f.read_into(t, 0, &mut raw).map_err(|x| e(x.0))?;
            if silo.is_some() {
                raw = repack(&raw, t.ty)?;
            }
            let buf = DevBuf::new(&gpu, raw.len())?;
            buf.write(0, &raw)?;
            bytes += raw.len() as u64;
            Ok(Mat { buf, ty: t.ty, rows, cols })
        };
        let norm = |n: &str| -> Result<DevBuf> {
            let t = tensor(n)?;
            if t.ty != GType::F32 || t.bytes as usize != g.n_embd * 4 {
                return Err(e(format!("{n}: {} (a float32 norm of {} expected)", t.ty.name(), g.n_embd)));
            }
            let mut raw = vec![0u8; t.bytes as usize];
            f.read_into(t, 0, &mut raw).map_err(|x| e(x.0))?;
            let b = DevBuf::new(&gpu, raw.len())?;
            b.write(0, &raw)?;
            Ok(b)
        };
        let (ne, nf) = (g.n_embd, g.n_ff);
        let (nq, nkv) = (g.heads * g.head, g.heads_kv * g.head);
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let n = |p: &str| format!("blk.{l}.{p}.weight");
            layers.push(Layer {
                attn_norm: norm(&n("attn_norm"))?,
                q: mat(&n("attn_q"), nq, ne)?,
                k: mat(&n("attn_k"), nkv, ne)?,
                v: mat(&n("attn_v"), nkv, ne)?,
                o: mat(&n("attn_output"), ne, nq)?,
                ffn_norm: norm(&n("ffn_norm"))?,
                gate: mat(&n("ffn_gate"), nf, ne)?,
                up: mat(&n("ffn_up"), nf, ne)?,
                down: mat(&n("ffn_down"), ne, nf)?,
            });
        }
        let out_norm = norm("output_norm.weight")?;
        let output = mat(out_name, g.vocab, ne)?;
        let embd = tensor("token_embd.weight")?.clone();
        let biggest = (ne * nf).max(g.vocab * ne).max(nq * ne);
        let w32 = if silo.is_some() { None } else { Some(DevBuf::f32(&gpu, ne * nf.max(nq))?) };
        let w16 = DevBuf::new(&gpu, ne * nf.max(nq) * 2)?;
        let _ = biggest;
        let scratch = match silo {
            Some(s) => {
                // SAFETY: arithmetic only.
                let xs = [ne, nq, nf].iter().map(|c| unsafe { (s.q8_bytes)(*c as i64, DEC as i64) }).max().unwrap_or(0);
                Some(Scratch { xs: DevBuf::new(&gpu, xs)?, xh: DevBuf::new(&gpu, CHUNK * nf.max(nq).max(ne) * 2)?, attn: None, q: DevBuf::f32(&gpu, DEC * nq)?,
                               kr: DevBuf::f32(&gpu, DEC * nkv)?, vr: DevBuf::f32(&gpu, DEC * nkv)?, att: DevBuf::f32(&gpu, DEC * nq)?, gt: DevBuf::f32(&gpu, DEC * nf)?,
                               up: DevBuf::f32(&gpu, DEC * nf)?, nr: DevBuf::f32(&gpu, DEC * ne)?, logits: DevBuf::f32(&gpu, DEC * g.vocab)? })
            }
            None => None,
        };
        if silo.is_some() {
            log(format!("{ARCH}: the silo's products (decode) and half expansion (prompt)"));
        }
        log(format!("{ARCH}: {} layers of {ne} on {}, {:.2} GiB of weights in {:.1} s", g.layers, gpu.name, bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64()));
        Ok(Llama { g, gpu, file: f, layers, embd, out_norm, output, w32, w16, silo, scratch: Mutex::new(scratch), bytes, load_s: t0.elapsed().as_secs_f64(),
                   work: Mutex::new(()) })
    }

    fn raw(&self) -> *mut std::ffi::c_void {
        self.gpu.raw()
    }

    /// x [t, cols] -> its Q8_1 blocks
    fn quantize(&self, x: &DevBuf, cols: usize, t: usize) -> Result<DevBuf> {
        let k = ffi::api()?;
        // SAFETY: arithmetic only.
        let q = DevBuf::new(&self.gpu, unsafe { (k.q8_1_bytes)(cols as i64, t as i64) })?;
        // SAFETY: x [t, cols] float32 -> its Q8_1 blocks.
        ffi::check(unsafe { (k.quantize_q8_1)(self.raw(), x.fp(), q.ptr(), cols as i64, t as i64) }, "quantize")?;
        Ok(q)
    }

    /// y [t, w.rows] = x [t, w.cols] . W^T (`xq`: x quantized when done already)
    fn matmul(&self, w: &Mat, x: &DevBuf, xq: Option<&DevBuf>, t: usize, y: &DevBuf) -> Result<()> {
        let k = ffi::api()?;
        let (n, kk) = (w.rows as i64, w.cols as i64);
        if let (true, Some(s)) = (t <= DEC, self.silo) {
            // the silo's blocks are repacked: its own product (a prompt pass's head rows)
            let guard = self.scratch.lock().unwrap_or_else(|p| p.into_inner());
            let xs = &guard.as_ref().ok_or_else(|| e("the silo's work memory"))?.xs;
            // SAFETY: x [t, cols] -> the split layout (t <= DEC rows fit); the repacked matrix; y [t, rows].
            unsafe {
                ffi::check((s.quantize)(self.raw(), x.fp(), xs.ptr(), kk, t as i64), "quantize")?;
                return ffi::check((s.mmvq)(self.raw(), w.ty.code() as i32, w.buf.ptr(), xs.ptr(), y.fp(), kk, n, t as i64, 0), "product");
            }
        }
        if t <= DEC {
            let own;
            let q = match xq {
                Some(q) => q,
                None => {
                    own = self.quantize(x, w.cols, t)?;
                    &own
                }
            };
            // SAFETY: the matrix in its blocks, x's Q8_1 blocks, y [t, rows].
            return ffi::check(unsafe { (k.mmvq)(self.raw(), w.ty.code() as i32, w.buf.ptr(), q.ptr(), y.fp(), kk, n, t as i64) }, "product");
        }
        // a prompt pass: the matrix to float32 (its type's own expansion) then half, x to half, the half GEMM
        let elems = w.rows * w.cols;
        if elems * 2 > self.w16.len {
            return Err(e(format!("a {}x{} matrix past the expansion buffer", w.rows, w.cols)));
        }
        if let Some(s) = self.silo {
            // the silo: the blocks straight to half, x to half in the work memory - no float32 copy, no wait
            let guard = self.scratch.lock().unwrap_or_else(|p| p.into_inner());
            let xh = &guard.as_ref().ok_or_else(|| e("the silo's work memory"))?.xh;
            if t * w.cols * 2 > xh.len {
                return Err(e(format!("a prompt pass of {t} rows past the work memory")));
            }
            // SAFETY: the matrix's blocks -> rows x cols halfs; x [t, cols] -> half; y [t, rows] = xh . w16^T.
            unsafe {
                ffi::check((s.dequant_f16)(self.raw(), w.ty.code() as i32, w.buf.ptr(), elems as i64, self.w16.ptr().cast()), "dequant")?;
                ffi::check((k.to_f16)(self.raw(), x.fp(), xh.ptr().cast(), (t * w.cols) as i64), "to half")?;
                ffi::check((k.gemm_f16)(self.raw(), t as i64, n, kk, xh.ptr().cast(), kk, self.w16.ptr().cast(), y.fp(), n, 0), "gemm")?;
            }
            return Ok(());
        }
        let w32 = self.w32.as_ref().ok_or_else(|| e("the expansion buffer"))?;
        let xh = DevBuf::new(&self.gpu, t * w.cols * 2)?;
        // SAFETY: the matrix's blocks -> rows x cols floats -> halfs; x [t, cols] -> half; y [t, rows] = xh . w16^T.
        unsafe {
            ffi::check((k.dequant)(self.raw(), w.ty.code() as i32, w.buf.ptr(), elems, w32.fp()), "dequant")?;
            ffi::check((k.to_f16)(self.raw(), w32.fp(), self.w16.ptr().cast(), elems as i64), "to half")?;
            ffi::check((k.to_f16)(self.raw(), x.fp(), xh.ptr().cast(), (t * w.cols) as i64), "to half")?;
            ffi::check((k.gemm_f16)(self.raw(), t as i64, n, kk, xh.ptr().cast(), kk, self.w16.ptr().cast(), y.fp(), n, 0), "gemm")?;
        }
        self.gpu.sync()?;
        Ok(())
    }

    fn rms(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize) -> Result<()> {
        // SAFETY: x and y [rows, n_embd], w n_embd floats.
        ffi::check(unsafe { (ffi::api()?.rms_norm)(self.raw(), x.fp(), w.fp(), y.fp(), rows as i64, self.g.n_embd as i64, self.g.eps) }, "rms norm")
    }

    fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let g = &self.g;
        let row = self.embd.ty.bytes(g.n_embd as u64).ok_or_else(|| e("the embedding's row size"))? as usize;
        let mut raw = vec![0u8; tokens.len() * row];
        for (i, t) in tokens.iter().enumerate() {
            if *t as usize >= g.vocab {
                return Err(e(format!("token {t} past the vocabulary ({})", g.vocab)));
            }
            self.file.read_into(&self.embd, *t as u64 * row as u64, &mut raw[i * row..(i + 1) * row]).map_err(|x| e(x.0))?;
        }
        let src = DevBuf::new(&self.gpu, raw.len())?;
        src.write(0, &raw)?;
        let x = DevBuf::f32(&self.gpu, tokens.len() * g.n_embd)?;
        // SAFETY: the rows' blocks -> float32.
        ffi::check(unsafe { (ffi::api()?.dequant)(self.raw(), self.embd.ty.code() as i32, src.ptr(), tokens.len() * g.n_embd, x.fp()) }, "dequant")?;
        self.gpu.sync()?;
        Ok(x)
    }

    /// One pass over `tokens` at the session's position: the logits of the last `n_out` rows
    fn pass(&self, s: &mut LSession, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap_or_else(|p| p.into_inner());
        let k = ffi::api()?;
        let g = &self.g;
        let t = tokens.len();
        if t == 0 || n_out == 0 || n_out > t || n_out > DEC {
            return Err(e(format!("a pass of {t} rows with {n_out} outputs")));
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!("the context is full ({} + {t} of {})", s.pos, s.max_ctx)));
        }
        if let (true, Some(silo)) = (t <= DEC, self.silo) {
            return self.pass_q(silo, s, tokens, n_out, tap);
        }
        let (ne, nf, nq, nkv) = (g.n_embd, g.n_ff, g.heads * g.head, g.heads_kv * g.head);
        let gpu = &self.gpu;
        let x = self.embed(tokens)?;
        tap("inp_embd", &x)?;
        let h = DevBuf::f32(gpu, t * ne)?;
        let (q, kr, vr, att) = (DevBuf::f32(gpu, t * nq)?, DevBuf::f32(gpu, t * nkv)?, DevBuf::f32(gpu, t * nkv)?, DevBuf::f32(gpu, t * nq)?);
        let o = DevBuf::f32(gpu, t * ne)?;
        let (gt, up) = (DevBuf::f32(gpu, t * nf)?, DevBuf::f32(gpu, t * nf)?);
        let p0 = s.pos as i64;
        for (l, ly) in self.layers.iter().enumerate() {
            self.rms(&x, &ly.attn_norm, &h, t)?;
            let hq = if t <= DEC { Some(self.quantize(&h, ne, t)?) } else { None };
            self.matmul(&ly.q, &h, hq.as_ref(), t, &q)?;
            self.matmul(&ly.k, &h, hq.as_ref(), t, &kr)?;
            self.matmul(&ly.v, &h, hq.as_ref(), t, &vr)?;
            let (kc, vc) = &s.kv[l];
            // SAFETY: the rows and caches as named in llama.h.
            unsafe {
                ffi::check((k.rope)(self.raw(), q.fp(), t as i64, g.heads as i64, g.head as i64, nq as i64, p0, g.theta), "rope")?;
                ffi::check((k.rope)(self.raw(), kr.fp(), t as i64, g.heads_kv as i64, g.head as i64, nkv as i64, p0, g.theta), "rope")?;
                ffi::check((k.kv_store)(self.raw(), kr.fp(), vr.fp(), t as i64, nkv as i64, p0, kc.ptr().cast(), vc.ptr().cast()), "kv store")?;
                ffi::check((k.attn)(self.raw(), q.fp(), nq as i64, kc.ptr().cast(), vc.ptr().cast(), t as i64, g.heads as i64, g.heads_kv as i64, g.head as i64, p0,
                                    att.fp()), "attention")?;
            }
            self.matmul(&ly.o, &att, None, t, &o)?;
            // SAFETY: n floats each.
            ffi::check(unsafe { (k.add)(self.raw(), x.fp(), o.fp(), (t * ne) as i64) }, "add")?;
            self.rms(&x, &ly.ffn_norm, &h, t)?;
            let hq = if t <= DEC { Some(self.quantize(&h, ne, t)?) } else { None };
            self.matmul(&ly.gate, &h, hq.as_ref(), t, &gt)?;
            self.matmul(&ly.up, &h, hq.as_ref(), t, &up)?;
            // SAFETY: n floats each.
            ffi::check(unsafe { (k.swiglu)(self.raw(), gt.fp(), up.fp(), (t * nf) as i64) }, "swiglu")?;
            self.matmul(&ly.down, &gt, None, t, &o)?;
            ffi::check(unsafe { (k.add)(self.raw(), x.fp(), o.fp(), (t * ne) as i64) }, "add")?;
            if l + 1 == g.layers {
                // llama.cpp keeps the output rows only in the last layer
                let tail = DevBuf::f32(gpu, n_out * ne)?;
                tail.copy_within(0, &x, (t - n_out) * ne * 4, n_out * ne * 4)?;
                tap(&format!("l_out-{l}"), &tail)?;
            } else {
                tap(&format!("l_out-{l}"), &x)?;
            }
        }
        // the last n_out rows: the output norm, the head
        let last = DevBuf::f32(gpu, n_out * ne)?;
        last.copy_within(0, &x, (t - n_out) * ne * 4, n_out * ne * 4)?;
        let nr = DevBuf::f32(gpu, n_out * ne)?;
        self.rms(&last, &self.out_norm, &nr, n_out)?;
        tap("result_norm", &nr)?;
        let logits = DevBuf::f32(gpu, n_out * g.vocab)?;
        self.matmul(&self.output, &nr, None, n_out, &logits)?;
        gpu.sync()?;
        tap("result_output", &logits)?;
        let all = logits.to_f32()?;
        s.pos += t;
        Ok(all.chunks(g.vocab).map(|c| c.to_vec()).collect())
    }

    /// A decode pass (at most DEC rows) on the silo: the norm + quantize, the two-row products from the stored blocks
    /// (the residual adds folded into the o and down products), rotary + cache store, flash-decode attention, SwiGLU +
    /// quantize; the head the same product
    fn pass_q(&self, silo: &ffi::Silo, s: &mut LSession, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let g = &self.g;
        let t = tokens.len();
        let (ne, nf, nq, nkv) = (g.n_embd, g.n_ff, g.heads * g.head, g.heads_kv * g.head);
        let x = self.embed(tokens)?;
        tap("inp_embd", &x)?;
        let mut guard = self.scratch.lock().unwrap_or_else(|p| p.into_inner());
        let sc = guard.as_mut().ok_or_else(|| e("the silo's work memory"))?;
        // SAFETY: arithmetic only.
        let need = unsafe { (silo.attn_scratch)(DEC as i64, g.heads as i64, g.head as i64, s.max_ctx as i64) } as usize;
        if sc.attn.as_ref().is_none_or(|b| b.len < need * 4) {
            sc.attn = Some(DevBuf::f32(&self.gpu, need)?);
        }
        let attn = sc.attn.as_ref().ok_or_else(|| e("the attention's scratch"))?.fp();
        let gp = self.raw();
        let (xs, q, kr, vr, att, gt, up) = (sc.xs.ptr(), sc.q.fp(), sc.kr.fp(), sc.vr.fp(), sc.att.fp(), sc.gt.fp(), sc.up.fp());
        let tt = t as i64;
        let ck = |rc, what: &str| ffi::check(rc, what);
        let mm = |m: &Mat, y: *mut f32, acc: i32| -> Result<()> {
            // SAFETY: the matrix's blocks, the activations of t rows in xs, y [t, rows].
            ck(unsafe { (silo.mmvq)(gp, m.ty.code() as i32, m.buf.ptr(), xs, y, m.cols as i64, m.rows as i64, tt, acc) }, "product")
        };
        for (l, ly) in self.layers.iter().enumerate() {
            let (kc, vc) = &s.kv[l];
            let mut sl = ffi::Slots::default();
            sl.k[0] = kc.ptr();
            sl.v[0] = vc.ptr();
            sl.p0[0] = s.pos as i32;
            sl.n[0] = t as i32;
            sl.count = 1;
            // SAFETY: the buffers hold DEC rows (t <= DEC), the caches max_ctx rows.
            unsafe {
                ck((silo.rms_q8)(gp, x.fp(), ly.attn_norm.fp(), xs, tt, ne as i64, g.eps), "rms q8")?;
                mm(&ly.q, q, 0)?;
                mm(&ly.k, kr, 0)?;
                mm(&ly.v, vr, 0)?;
                ck((silo.rope_kv)(gp, q, nq as i64, kr, nkv as i64, vr, nkv as i64, tt, g.heads as i64, g.heads_kv as i64, g.head as i64, g.theta, &sl), "rope kv")?;
                ck((silo.attn)(gp, q, nq as i64, tt, g.heads as i64, g.heads_kv as i64, g.head as i64, s.max_ctx as i64, &sl, att, attn), "attention")?;
                ck((silo.quantize)(gp, att, xs, nq as i64, tt), "quantize")?;
                mm(&ly.o, x.fp(), 1)?;
                ck((silo.rms_q8)(gp, x.fp(), ly.ffn_norm.fp(), xs, tt, ne as i64, g.eps), "rms q8")?;
                mm(&ly.gate, gt, 0)?;
                mm(&ly.up, up, 0)?;
                ck((silo.swiglu_q8)(gp, gt, up, nf as i64, xs, tt, nf as i64), "swiglu")?;
                mm(&ly.down, x.fp(), 1)?;
            }
            if l + 1 == g.layers && n_out < t {
                let tail = x.view((t - n_out) * ne * 4, n_out * ne * 4)?;
                tap(&format!("l_out-{l}"), &tail)?;
            } else {
                tap(&format!("l_out-{l}"), &x)?;
            }
        }
        let last = x.view((t - n_out) * ne * 4, n_out * ne * 4)?;
        let nr = sc.nr.view(0, n_out * ne * 4)?;
        self.rms(&last, &self.out_norm, &nr, n_out)?;
        tap("result_norm", &nr)?;
        let logits = sc.logits.view(0, n_out * g.vocab * 4)?;
        // SAFETY: n_out rows of n_embd -> the split layout; the head [vocab, n_embd] in its blocks.
        unsafe {
            ck((silo.quantize)(gp, nr.fp(), xs, ne as i64, n_out as i64), "quantize")?;
            ck((silo.mmvq)(gp, self.output.ty.code() as i32, self.output.buf.ptr(), xs, logits.fp(), ne as i64, g.vocab as i64, n_out as i64, 0), "head")?;
        }
        tap("result_output", &logits)?;
        let all = logits.to_f32()?;
        s.pos += t;
        Ok(all.chunks(g.vocab).map(|c| c.to_vec()).collect())
    }

    fn session(&self, max_ctx: usize) -> Result<LSession> {
        let g = &self.g;
        let bytes = max_ctx * g.heads_kv * g.head * 2;
        let need = (2 * g.layers * bytes) as u64;
        let (total, free) = self.gpu.memory()?;
        let free = free.unwrap_or(total);
        if need + (1536 << 20) > free {
            return Err(e(format!("a session of {max_ctx} tokens needs {:.2} GiB on {}; {:.2} GiB are free (1.5 GiB kept spare)", need as f64 / (1u64 << 30) as f64,
                                 self.gpu.name, free as f64 / (1u64 << 30) as f64)));
        }
        let mut kv = Vec::with_capacity(g.layers);
        for _ in 0..g.layers {
            kv.push((DevBuf::new(&self.gpu, bytes)?, DevBuf::new(&self.gpu, bytes)?));
        }
        Ok(LSession { pos: 0, max_ctx, kv })
    }
}

fn sess(s: &Session) -> Result<&LSession> {
    s.get().ok_or_else(|| e("a session of another engine"))
}
fn sess_mut(s: &mut Session) -> Result<&mut LSession> {
    s.get_mut().ok_or_else(|| e("a session of another engine"))
}

impl Engine for Llama<'_> {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn load_bytes(&self) -> u64 {
        self.bytes
    }
    fn has_draft(&self) -> bool {
        false
    }
    fn prefill_chunk(&self) -> usize {
        CHUNK
    }
    fn max_verify(&self) -> usize {
        1
    }
    fn cache_fingerprint(&self) -> String {
        "llama f16-kv nsllama-1".into()
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(Llama::session(self, max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        sess_mut(s)?.pos = 0;
        Ok(())
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let src = sess(src)?;
        let dst = sess_mut(dst)?;
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        let n = src.pos * self.g.heads_kv * self.g.head * 2;
        for ((dk, dv), (sk, sv)) in dst.kv.iter().zip(&src.kv) {
            dk.copy_within(0, sk, 0, n)?;
            dv.copy_within(0, sv, 0, n)?;
        }
        dst.pos = src.pos;
        Ok(())
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.feed_until(s, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        let s = sess_mut(s)?;
        let mut logits = Vec::new();
        let mut done = 0;
        for c in tokens.chunks(CHUNK) {
            if done > 0 && stop(done) {
                break;
            }
            logits = self.pass(s, c, 1, &mut *tap)?.pop().unwrap_or_default();
            done += c.len();
        }
        Ok((done, logits))
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.pass(sess_mut(s)?, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        self.pass(sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let s = sess_mut(s)?;
        if keep > s.pos {
            return Err(e(format!("rollback to {keep} past the session's {}", s.pos)));
        }
        s.pos = keep;
        Ok(())
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(sess_mut(s)?, &[*t], 1, &mut *tap)?.pop().unwrap_or_default());
        }
        Ok(out)
    }
    fn decoder(&self, logits: Vec<f32>, _draft: bool) -> Decoder {
        Decoder::new(LDecoder { logits: Some(logits), next: None })
    }
    fn decoder_after(&self, next: u32, _draft: bool) -> Decoder {
        Decoder::new(LDecoder { logits: None, next: Some(next) })
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<LDecoder>().ok_or_else(|| e("a decoder of another engine"))?;
        let y = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => smp.sample(&l),
            (None, Some(x)) => {
                let l = self.pass(sess_mut(s)?, &[x], 1, tap)?.pop().unwrap_or_default();
                smp.sample(&l)
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        d.next = Some(y);
        Ok(vec![y])
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let s = sess(s)?;
        let n = s.pos * self.g.heads_kv * self.g.head * 2;
        let mut bufs = Vec::with_capacity(2 * s.kv.len());
        let mut bytes = 0;
        for (k, v) in &s.kv {
            for b in [k, v] {
                let mut raw = vec![0u8; n];
                if n > 0 {
                    b.read(0, &mut raw)?;
                }
                bytes += n;
                bufs.push(raw);
            }
        }
        Ok(Checkpoint::new(LCheckpoint { pos: s.pos, bufs, bytes }))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<LCheckpoint>().ok_or_else(|| e("a checkpoint of another engine"))?;
        let s = sess_mut(s)?;
        let n = ck.pos * self.g.heads_kv * self.g.head * 2;
        if ck.pos > s.max_ctx || ck.bufs.len() != 2 * s.kv.len() || ck.bufs.iter().any(|b| b.len() != n) {
            return Err(e("a checkpoint of another shape"));
        }
        for (i, (k, v)) in s.kv.iter().enumerate() {
            if n > 0 {
                k.write(0, &ck.bufs[2 * i])?;
                v.write(0, &ck.bufs[2 * i + 1])?;
            }
        }
        s.pos = ck.pos;
        Ok(())
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(read_checkpoint(r)?))
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        let (total, free) = self.gpu.memory().unwrap_or((0, None));
        vec![GpuInfo { index: self.gpu.index, name: self.gpu.name.clone(), pci: self.gpu.pci.clone(), total, free, layers: (0, self.g.layers as u64), expert_slots: 0, host_slots: 0 }]
    }
}

/// Q4_K's packed 6-bit scale and min of sub-block j (ggml's get_scale_min_k4)
fn k4_scale_min(sc: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
    }
}

/// A matrix's blocks (the file's layout, rows in order) regrouped as the silo's products read them
/// (kernels/llm/llama/silo/silo.h, mmvq): each field its own aligned array, Q4_K's scales unpacked
fn repack(raw: &[u8], ty: GType) -> Result<Vec<u8>> {
    match ty {
        GType::Q4K => {
            let nb = raw.len() / 144;
            let mut out = vec![0u8; nb * 148];
            let (qs, meta) = out.split_at_mut(nb * 128);
            for (b, blk) in raw.chunks_exact(144).enumerate() {
                qs[b * 128..(b + 1) * 128].copy_from_slice(&blk[16..]);
                let m = &mut meta[b * 20..(b + 1) * 20];
                m[..4].copy_from_slice(&blk[..4]);
                for j in 0..8 {
                    let (s, mn) = k4_scale_min(&blk[4..16], j);
                    m[4 + (j / 2) * 4 + j % 2] = s;
                    m[4 + (j / 2) * 4 + 2 + j % 2] = mn;
                }
            }
            Ok(out)
        }
        GType::Q6K => {
            let nb = raw.len() / 210;
            let mut out = vec![0u8; nb * 210];
            for (b, blk) in raw.chunks_exact(210).enumerate() {
                out[b * 128..(b + 1) * 128].copy_from_slice(&blk[..128]);
                out[nb * 128 + b * 64..nb * 128 + (b + 1) * 64].copy_from_slice(&blk[128..192]);
                out[nb * 192 + b * 16..nb * 192 + (b + 1) * 16].copy_from_slice(&blk[192..208]);
                out[nb * 208 + b * 2..nb * 208 + (b + 1) * 2].copy_from_slice(&blk[208..210]);
            }
            Ok(out)
        }
        t => Err(e(format!("{}: no repacked layout for the silo", t.name()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repacked_blocks_keep_every_field() {
        // one Q4_K block: d | dmin, 12 scale bytes, 128 quant bytes
        let mut b = vec![0u8; 144];
        b[..4].copy_from_slice(&[1, 2, 3, 4]);
        b[4..16].copy_from_slice(&[0x41, 0x82, 0xc3, 0x04, 0x45, 0x86, 0xc7, 0x08, 0x9a, 0xbc, 0xde, 0xf0]);
        for (i, q) in b[16..].iter_mut().enumerate() {
            *q = i as u8;
        }
        let r = repack(&b, GType::Q4K).unwrap();
        assert_eq!(r.len(), 148);
        assert_eq!(&r[..128], &b[16..]);
        assert_eq!(&r[128..132], &[1, 2, 3, 4]);
        // sub-blocks 0..3: the low 6 bits; 4..7: the nibbles of bytes 8..11 and the top bits of 0..7
        let want: Vec<(u8, u8)> = (0..8).map(|j| k4_scale_min(&b[4..16], j)).collect();
        assert_eq!(want[0], (0x01, 0x05));
        assert_eq!(want[4], (0x0a | (1 << 4), 0x09 | (1 << 4)));
        for (j, (s, m)) in want.iter().enumerate() {
            assert_eq!((r[132 + (j / 2) * 4 + j % 2], r[132 + (j / 2) * 4 + 2 + j % 2]), (*s, *m));
        }
        // two Q6_K blocks: their fields grouped
        let q6: Vec<u8> = (0..420).map(|i| (i % 251) as u8).collect();
        let r = repack(&q6, GType::Q6K).unwrap();
        assert_eq!((&r[128..256], &r[256 + 64..256 + 128], &r[384 + 16..384 + 32], &r[416 + 2..420]), (&q6[210..338], &q6[338..402], &q6[402..418], &q6[418..420]));
    }

    #[test]
    fn a_checkpoint_round_trips() {
        let ck = LCheckpoint { pos: 3, bufs: vec![vec![1, 2, 3], vec![4, 5, 6]], bytes: 6 };
        let mut v = Vec::new();
        ck.write_to(&mut v).unwrap();
        let back = read_checkpoint(&mut &v[..]).unwrap();
        assert_eq!((back.pos, back.bufs, back.bytes), (3, vec![vec![1, 2, 3], vec![4, 5, 6]], 6));
        assert!(read_checkpoint(&mut &b"NOTLLAMA00000000"[..]).is_err());
    }

    #[test]
    fn the_decoder_hands_back_its_committed_token_once() {
        let mut d = LDecoder { logits: None, next: Some(7) };
        assert_eq!(d.pending(), Some(7));
        assert_eq!(d.pending(), None);
        assert_eq!(d.drafts(), (0, 0));
    }

    #[test]
    fn the_chat_format_is_janus() {
        let m = [nextsycl_tok::Message { role: "user", content: "Hi", ..Default::default() }];
        let k = kind();
        assert!((k.chat)(&m, nextsycl_tok::Effort::Low, &[]).ends_with("<|User|>: Hi\n\n<|Assistant|>:"));
    }
}
