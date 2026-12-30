//! Dense Gemma 4 31B, one GPU, FP16 KV. Session and shared-product bindings
//! adapted from NextSYCL llm/llama/src/{lib,ffi}.rs at 2b55de1a.
//! Graph reference: llama.cpp de7fa0a3 src/models/gemma4.cpp.
mod ffi;

use std::any::Any;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{DevBuf, Gpu};
use nextsycl_gguf::{GType, Gguf, Tensor};
use nextsycl_llm::{
    Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, Error, GpuInfo,
    LoadOptions, Result, Sampler, Session, SessionState, Tap,
};

/// The architecture this engine serves: the file's `general.architecture`
pub const ARCH: &str = "gemma4";

/// The rows a decode pass takes (the Q8_1 products' widest); more rows are a prompt pass
const DEC: usize = 8;
/// A prompt pass's rows
const CHUNK: usize = 512;

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

pub fn kind() -> EngineKind {
    EngineKind {
        archs: &[ARCH],
        name: "Gemma 4 31B dense (text)",
        load,
        info,
        kernels: None,
        chat: nextsycl_tok::gemma4_chat,
        options: &[],
        prepare: None,
    }
}

const LIMIT: usize = 8192;
const LAYERS: usize = 60;
fn global(l: usize) -> bool {
    l % 6 == 5
}
fn kv_width(l: usize) -> usize {
    if global(l) {
        2048
    } else {
        4096
    }
}

/// Reject other Gemma variants before allocating, including MoE and PLE.
struct Geometry {
    layers: usize,
    n_embd: usize,
    n_ff: usize,
    vocab: usize,
    eps: f32,
}
impl Geometry {
    fn read(f: &Gguf) -> std::result::Result<Self, String> {
        if f.architecture() != ARCH {
            return Err("expected gemma4".into());
        }
        for (key, want) in [
            ("block_count", 60),
            ("embedding_length", 5376),
            ("feed_forward_length", 21504),
            ("attention.head_count", 32),
            ("attention.key_length", 512),
            ("attention.value_length", 512),
            ("attention.key_length_swa", 256),
            ("attention.value_length_swa", 256),
            ("attention.sliding_window", 1024),
            ("attention.shared_kv_layers", 0),
            ("embedding_length_per_layer_input", 0),
            ("rope.dimension_count", 512),
            ("rope.dimension_count_swa", 256),
        ] {
            if f.arch_meta(key).and_then(|v| v.as_u64()) != Some(want) {
                return Err(format!("expected {ARCH}.{key}={want}"));
            }
        }
        for (key, want) in [
            ("rope.freq_base", 1e6),
            ("rope.freq_base_swa", 1e4),
            ("final_logit_softcapping", 30.),
            ("attention.layer_norm_rms_epsilon", 1e-6),
        ] {
            if f.arch_meta(key).and_then(|v| v.as_f64()).map(|v| v as f32) != Some(want) {
                return Err(format!("expected {ARCH}.{key}={want}"));
            }
        }
        for key in [
            "attention.head_count_kv",
            "attention.sliding_window_pattern",
        ] {
            let a = f
                .arch_meta(key)
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("missing {key}"))?;
            if a.len() != LAYERS
                || a.iter().enumerate().any(|(i, v)| {
                    v.as_u64()
                        != Some(if key.ends_with("_kv") {
                            if global(i) {
                                4
                            } else {
                                16
                            }
                        } else {
                            u64::from(!global(i))
                        })
                })
            {
                return Err(format!("incompatible {key}"));
            }
        }
        let t = f.tensor("token_embd.weight").ok_or("missing embedding")?;
        if t.shape != [262144, 5376] || !matches!(t.ty, GType::Q4K | GType::Q6K) {
            return Err("expected 262144 x 5376 K-quant embedding".into());
        }
        Ok(Self {
            layers: LAYERS,
            n_embd: 5376,
            n_ff: 21504,
            vocab: 262144,
            eps: 1e-6,
        })
    }
}
fn info(f: &Gguf) -> std::result::Result<String, String> {
    Geometry::read(f)?;
    Ok(format!(
        "Gemma 4 31B dense, 60 layers, 5 local / 1 full attention, context up to {LIMIT}"
    ))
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
    v: Option<Mat>,
    qn: DevBuf,
    kn: DevBuf,
    post_att: DevBuf,
    post_ff: DevBuf,
    scale: DevBuf,
    o: Mat,
    ffn_norm: DevBuf,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// A conversation: per layer its key and value caches, half [max_ctx][kv heads x head]
pub struct LSession {
    pos: usize,
    last_rows: usize,
    max_ctx: usize,
    kv: Vec<(DevBuf, DevBuf)>,
}

impl LSession {
    // keep is relative to the start of the last pass, including when
    // the accepted prefix already contains many earlier turns.
    fn rollback(&mut self, keep: usize) -> Result<()> {
        if keep > self.last_rows {
            return Err(e(format!(
                "cannot retain {keep} rows of {}",
                self.last_rows
            )));
        }
        self.pos -= self.last_rows - keep;
        self.last_rows = 0;
        Ok(())
    }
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

const MAGIC: &[u8; 8] = b"NSGEM4A1";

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
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "not a Gemma checkpoint",
        ));
    }
    let pos = u(r)?;
    let n = u(r)?;
    let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid Gemma KV shape");
    if n != 2 * LAYERS || pos > LIMIT {
        return Err(bad());
    }
    let mut bufs = Vec::with_capacity(n);
    let mut bytes = 0;
    for i in 0..n {
        let len = u(r)?;
        if len != pos * kv_width(i / 2) * 2 {
            return Err(bad());
        }
        let mut v = vec![0u8; len];
        r.read_exact(&mut v)?;
        bytes += len;
        bufs.push(v);
    }
    Ok(LCheckpoint { pos, bufs, bytes })
}

/// The engine: the weights on its GPU
pub struct Gemma<'g> {
    g: Geometry,
    gpu: Arc<Gpu>,
    file: &'g Gguf,
    layers: Vec<Layer>,
    embd: Tensor,
    out_norm: DevBuf,
    output: Mat,
    factors: DevBuf,
    w32: DevBuf,
    w16: DevBuf,
    xh: DevBuf,
    xq: DevBuf,
    bytes: u64,
    load_s: f64,
    work: Mutex<()>,
}

fn load<'g>(
    f: &'g Gguf,
    gpus: &[Arc<Gpu>],
    _o: &LoadOptions,
    log: &mut dyn FnMut(String),
) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(Gemma::load(f, gpus, log)?))
}

impl<'g> Gemma<'g> {
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], log: &mut dyn FnMut(String)) -> Result<Gemma<'g>> {
        let t0 = Instant::now();
        let gpu = gpus.first().ok_or_else(|| e("no GPU"))?.clone();
        let k = ffi::api()?;
        let g = Geometry::read(f).map_err(e)?;
        let tensor = |n: &str| f.tensor(n).ok_or_else(|| e(format!("{n} missing")));
        let out_name = if f.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut bytes = 0u64;
        let mut mat = |n: &str, rows: usize, cols: usize| -> Result<Mat> {
            let t = tensor(n)?;
            if !matches!(t.ty, GType::Q4K | GType::Q6K)
                || t.shape.len() != 2
                || t.shape[0] as usize != rows
                || t.shape[1] as usize != cols
            {
                return Err(e(format!(
                    "{n}: {:?}, a [{rows}, {cols}] matrix expected",
                    t.shape
                )));
            }
            // SAFETY: arithmetic only.
            if unsafe { (k.mmvq_supported)(t.ty.code() as i32) } == 0 {
                return Err(e(format!(
                    "{n}: {} (no decode product for it)",
                    t.ty.name()
                )));
            }
            let mut raw = vec![0u8; t.bytes as usize];
            f.read_into(t, 0, &mut raw).map_err(|x| e(x.0))?;
            let buf = DevBuf::new(&gpu, raw.len())?;
            buf.write(0, &raw)?;
            bytes += raw.len() as u64;
            Ok(Mat {
                buf,
                ty: t.ty,
                rows,
                cols,
            })
        };
        let norm = |n: &str, width: usize| -> Result<DevBuf> {
            let t = tensor(n)?;
            if t.ty != GType::F32 || t.shape != [width as u64] {
                return Err(e(format!(
                    "{n}: {} (a float32 norm of {} expected)",
                    t.ty.name(),
                    width
                )));
            }
            let mut raw = vec![0u8; t.bytes as usize];
            f.read_into(t, 0, &mut raw).map_err(|x| e(x.0))?;
            let b = DevBuf::new(&gpu, raw.len())?;
            b.write(0, &raw)?;
            Ok(b)
        };
        let (ne, nf) = (g.n_embd, g.n_ff);
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let n = |p: &str| format!("blk.{l}.{p}.weight");
            let head = if global(l) { 512 } else { 256 };
            let (nq, nkv) = (32 * head, kv_width(l));
            layers.push(Layer {
                qn: norm(&n("attn_q_norm"), head)?,
                kn: norm(&n("attn_k_norm"), head)?,
                post_att: norm(&n("post_attention_norm"), ne)?,
                post_ff: norm(&n("post_ffw_norm"), ne)?,
                scale: norm(&n("layer_output_scale"), 1)?,
                attn_norm: norm(&n("attn_norm"), ne)?,
                q: mat(&n("attn_q"), nq, ne)?,
                k: mat(&n("attn_k"), nkv, ne)?,
                v: if global(l) {
                    None
                } else {
                    Some(mat(&n("attn_v"), nkv, ne)?)
                },
                o: mat(&n("attn_output"), ne, nq)?,
                ffn_norm: norm(&n("ffn_norm"), ne)?,
                gate: mat(&n("ffn_gate"), nf, ne)?,
                up: mat(&n("ffn_up"), nf, ne)?,
                down: mat(&n("ffn_down"), ne, nf)?,
            });
        }
        let out_norm = norm("output_norm.weight", ne)?;
        let output = mat(out_name, g.vocab, ne)?;
        let embd = tensor("token_embd.weight")?.clone();
        let factors = norm("rope_freqs.weight", 256)?;
        let w32 = DevBuf::f32(&gpu, ne * nf)?;
        let w16 = DevBuf::new(&gpu, ne * nf * 2)?;
        let xh = DevBuf::new(&gpu, CHUNK * nf * 2)?;
        // SAFETY: pure byte count for the largest activation.
        let xq = DevBuf::new(&gpu, unsafe { (k.q8_1_bytes)(nf as i64, DEC as i64) })?;
        log(format!(
            "{ARCH}: {} layers of {ne} on {}, {:.2} GiB of weights in {:.1} s",
            g.layers,
            gpu.name,
            bytes as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        ));
        Ok(Gemma {
            g,
            gpu,
            file: f,
            layers,
            embd,
            out_norm,
            output,
            w32,
            w16,
            factors,
            xh,
            xq,
            bytes,
            load_s: t0.elapsed().as_secs_f64(),
            work: Mutex::new(()),
        })
    }

    fn raw(&self) -> *mut std::ffi::c_void {
        self.gpu.raw()
    }

    // The in-order queue and the pass lock serialize use of shared scratch.
    fn quantize(&self, x: &DevBuf, cols: usize, t: usize) -> Result<&DevBuf> {
        let k = ffi::api()?;
        // SAFETY: t <= DEC and cols <= n_ff, checked by the model layout.
        ffi::check(
            unsafe { (k.quantize_q8_1)(self.raw(), x.fp(), self.xq.ptr(), cols as i64, t as i64) },
            "quantize",
        )?;
        Ok(&self.xq)
    }

    /// y [t, w.rows] = x [t, w.cols] . W^T (`xq`: x quantized when done already)
    fn matmul(&self, w: &Mat, x: &DevBuf, xq: Option<&DevBuf>, t: usize, y: &DevBuf) -> Result<()> {
        let k = ffi::api()?;
        let (n, kk) = (w.rows as i64, w.cols as i64);
        if t <= DEC {
            let q = match xq {
                Some(q) => q,
                None => self.quantize(x, w.cols, t)?,
            };
            // SAFETY: the matrix in its blocks, x's Q8_1 blocks, y [t, rows].
            return ffi::check(
                unsafe {
                    (k.mmvq)(
                        self.raw(),
                        w.ty.code() as i32,
                        w.buf.ptr(),
                        q.ptr(),
                        y.fp(),
                        kk,
                        n,
                        t as i64,
                    )
                },
                "product",
            );
        }
        // a prompt pass: the matrix to float32 (its type's own expansion) then half, x to half, the half GEMM
        let elems = w.rows * w.cols;
        if elems * 2 > self.w16.len {
            return Err(e(format!(
                "a {}x{} matrix past the expansion buffer",
                w.rows, w.cols
            )));
        }
        let w32 = &self.w32;
        let xh = &self.xh;
        // SAFETY: the matrix's blocks -> rows x cols floats -> halfs; x [t, cols] -> half; y [t, rows] = xh . w16^T.
        unsafe {
            ffi::check(
                (k.dequant)(self.raw(), w.ty.code() as i32, w.buf.ptr(), elems, w32.fp()),
                "dequant",
            )?;
            ffi::check(
                (k.to_f16)(self.raw(), w32.fp(), self.w16.ptr().cast(), elems as i64),
                "to half",
            )?;
            ffi::check(
                (k.to_f16)(self.raw(), x.fp(), xh.ptr().cast(), (t * w.cols) as i64),
                "to half",
            )?;
            ffi::check(
                (k.gemm_f16)(
                    self.raw(),
                    t as i64,
                    n,
                    kk,
                    xh.ptr().cast(),
                    kk,
                    self.w16.ptr().cast(),
                    y.fp(),
                    n,
                    0,
                ),
                "gemm",
            )?;
        }
        Ok(())
    }

    fn point(&self, x: &DevBuf, other: Option<&DevBuf>, n: usize, mode: i32) -> Result<()> {
        // SAFETY: n elements of x, optional second operand is scalar (2) or n floats (1).
        ffi::check(
            unsafe {
                (ffi::api()?.point)(
                    self.raw(),
                    x.fp(),
                    other.map_or(std::ptr::null(), |v| v.fp()),
                    n as i32,
                    mode,
                )
            },
            "Gemma elementwise",
        )
    }

    fn rms(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize) -> Result<()> {
        // SAFETY: x and y [rows, n_embd], w n_embd floats.
        ffi::check(
            unsafe {
                (ffi::api()?.rms_norm)(
                    self.raw(),
                    x.fp(),
                    w.fp(),
                    y.fp(),
                    rows as i64,
                    self.g.n_embd as i64,
                    self.g.eps,
                )
            },
            "rms norm",
        )
    }

    fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let g = &self.g;
        let row = self
            .embd
            .ty
            .bytes(g.n_embd as u64)
            .ok_or_else(|| e("the embedding's row size"))? as usize;
        let mut raw = vec![0u8; tokens.len() * row];
        for (i, t) in tokens.iter().enumerate() {
            if *t as usize >= g.vocab {
                return Err(e(format!("token {t} past the vocabulary ({})", g.vocab)));
            }
            self.file
                .read_into(
                    &self.embd,
                    *t as u64 * row as u64,
                    &mut raw[i * row..(i + 1) * row],
                )
                .map_err(|x| e(x.0))?;
        }
        let src = DevBuf::new(&self.gpu, raw.len())?;
        src.write(0, &raw)?;
        let x = DevBuf::f32(&self.gpu, tokens.len() * g.n_embd)?;
        // SAFETY: the rows' blocks -> float32.
        ffi::check(
            unsafe {
                (ffi::api()?.dequant)(
                    self.raw(),
                    self.embd.ty.code() as i32,
                    src.ptr(),
                    tokens.len() * g.n_embd,
                    x.fp(),
                )
            },
            "dequant",
        )?;
        self.point(&x, None, tokens.len() * g.n_embd, 0)?;
        self.gpu.sync()?;
        Ok(x)
    }

    /// One pass over `tokens` at the session's position: the logits of the last `n_out` rows
    fn pass(
        &self,
        s: &mut LSession,
        tokens: &[u32],
        n_out: usize,
        tap: Tap,
    ) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap_or_else(|p| p.into_inner());
        let k = ffi::api()?;
        let g = &self.g;
        let t = tokens.len();
        if t > CHUNK || t == 0 || n_out == 0 || n_out > t || n_out > DEC {
            return Err(e(format!("a pass of {t} rows with {n_out} outputs")));
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!(
                "the context is full ({} + {t} of {})",
                s.pos, s.max_ctx
            )));
        }
        let (ne, nf, nq, nkv) = (g.n_embd, g.n_ff, 16384, 4096);
        let gpu = &self.gpu;
        let x = self.embed(tokens)?;
        tap("inp_scaled", &x)?;
        let h = DevBuf::f32(gpu, t * ne)?;
        let (q, kr, vr, att) = (
            DevBuf::f32(gpu, t * nq)?,
            DevBuf::f32(gpu, t * nkv)?,
            DevBuf::f32(gpu, t * nkv)?,
            DevBuf::f32(gpu, t * nq)?,
        );
        let o = DevBuf::f32(gpu, t * ne)?;
        let (gt, up) = (DevBuf::f32(gpu, t * nf)?, DevBuf::f32(gpu, t * nf)?);
        let p0 = s.pos as i32;
        for (l, ly) in self.layers.iter().enumerate() {
            self.rms(&x, &ly.attn_norm, &h, t)?;
            let hq = if t <= DEC {
                Some(self.quantize(&h, ne, t)?)
            } else {
                None
            };
            self.matmul(&ly.q, &h, hq, t, &q)?;
            self.matmul(&ly.k, &h, hq, t, &kr)?;
            let value = if let Some(v) = &ly.v {
                self.matmul(v, &h, hq, t, &vr)?;
                vr.fp().cast_const()
            } else {
                std::ptr::null()
            };
            let (kc, vc) = &s.kv[l];
            // SAFETY: Q, KV and attention buffers hold t rows of the larger layout.
            // p0 + t fits the session. Global layers reuse K before normalization.
            ffi::check(
                unsafe {
                    (k.attention)(
                        self.raw(),
                        q.fp(),
                        kr.fp(),
                        value,
                        ly.qn.fp(),
                        ly.kn.fp(),
                        self.factors.fp(),
                        kc.ptr(),
                        vc.ptr(),
                        att.fp(),
                        t as i32,
                        p0,
                        i32::from(global(l)),
                    )
                },
                "Gemma attention",
            )?;
            self.matmul(&ly.o, &att, None, t, &o)?;
            self.rms(&o, &ly.post_att, &h, t)?;
            // SAFETY: n floats each.
            ffi::check(
                unsafe { (k.add)(self.raw(), x.fp(), h.fp(), (t * ne) as i64) },
                "add",
            )?;
            self.rms(&x, &ly.ffn_norm, &h, t)?;
            let hq = if t <= DEC {
                Some(self.quantize(&h, ne, t)?)
            } else {
                None
            };
            self.matmul(&ly.gate, &h, hq, t, &gt)?;
            self.matmul(&ly.up, &h, hq, t, &up)?;
            self.point(&gt, Some(&up), t * nf, 1)?;
            self.matmul(&ly.down, &gt, None, t, &o)?;
            self.rms(&o, &ly.post_ff, &h, t)?;
            // SAFETY: both residuals have t*ne floats.
            ffi::check(
                unsafe { (k.add)(self.raw(), x.fp(), h.fp(), (t * ne) as i64) },
                "add",
            )?;
            self.point(&x, Some(&ly.scale), t * ne, 2)?;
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
        self.point(&logits, None, n_out * g.vocab, 3)?;
        gpu.sync()?;
        tap("result_output", &logits)?;
        let all = logits.to_f32()?;
        s.pos += t;
        s.last_rows = t;
        Ok(all.chunks(g.vocab).map(|c| c.to_vec()).collect())
    }

    fn session(&self, max_ctx: usize) -> Result<LSession> {
        let g = &self.g;
        if !(1..=LIMIT).contains(&max_ctx) {
            return Err(e(format!("Gemma 4 context must be 1..={LIMIT}")));
        }
        let need = (4 * max_ctx * (0..LAYERS).map(kv_width).sum::<usize>()) as u64;
        let (total, free) = self.gpu.memory()?;
        let free = free.unwrap_or(total);
        if need + (1536 << 20) > free {
            return Err(e(format!("a session of {max_ctx} tokens needs {:.2} GiB on {}; {:.2} GiB are free (1.5 GiB kept spare)", need as f64 / (1u64 << 30) as f64,
                                 self.gpu.name, free as f64 / (1u64 << 30) as f64)));
        }
        let mut kv = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let bytes = max_ctx * kv_width(l) * 2;
            kv.push((
                DevBuf::new(&self.gpu, bytes)?,
                DevBuf::new(&self.gpu, bytes)?,
            ));
        }
        Ok(LSession {
            pos: 0,
            last_rows: 0,
            max_ctx,
            kv,
        })
    }
}

fn sess(s: &Session) -> Result<&LSession> {
    s.get().ok_or_else(|| e("a session of another engine"))
}
fn sess_mut(s: &mut Session) -> Result<&mut LSession> {
    s.get_mut().ok_or_else(|| e("a session of another engine"))
}

impl Engine for Gemma<'_> {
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
        "gemma4-31b f16-kv v1".into()
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(Gemma::session(self, max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        let s = sess_mut(s)?;
        s.pos = 0;
        s.last_rows = 0;
        Ok(())
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let src = sess(src)?;
        let dst = sess_mut(dst)?;
        if src.pos > dst.max_ctx {
            return Err(e(format!(
                "a session of {} tokens into one of {}",
                src.pos, dst.max_ctx
            )));
        }
        for (l, ((dk, dv), (sk, sv))) in dst.kv.iter().zip(&src.kv).enumerate() {
            let n = src.pos * kv_width(l) * 2;
            dk.copy_within(0, sk, 0, n)?;
            dv.copy_within(0, sv, 0, n)?;
        }
        dst.pos = src.pos;
        dst.last_rows = 0;
        Ok(())
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.feed_until(s, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(
        &self,
        s: &mut Session,
        tokens: &[u32],
        stop: &(dyn Fn(usize) -> bool + Sync),
        tap: Tap,
    ) -> Result<(usize, Vec<f32>)> {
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
        Ok(self
            .pass(sess_mut(s)?, tokens, 1, tap)?
            .pop()
            .unwrap_or_default())
    }
    fn forward_rows(
        &self,
        s: &mut Session,
        tokens: &[u32],
        n_out: usize,
        tap: Tap,
    ) -> Result<Vec<Vec<f32>>> {
        self.pass(sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        sess_mut(s)?.rollback(keep)
    }
    fn forward_batch(
        &self,
        sessions: &mut [&mut Session],
        tokens: &[u32],
        tap: Tap,
    ) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(
                self.pass(sess_mut(s)?, &[*t], 1, &mut *tap)?
                    .pop()
                    .unwrap_or_default(),
            );
        }
        Ok(out)
    }
    fn decoder(&self, logits: Vec<f32>, _draft: bool) -> Decoder {
        Decoder::new(LDecoder {
            logits: Some(logits),
            next: None,
        })
    }
    fn decoder_after(&self, next: u32, _draft: bool) -> Decoder {
        Decoder::new(LDecoder {
            logits: None,
            next: Some(next),
        })
    }
    fn step(
        &self,
        s: &mut Session,
        d: &mut Decoder,
        smp: &mut dyn Sampler,
        tap: Tap,
    ) -> Result<Vec<u32>> {
        let d = d
            .get_mut::<LDecoder>()
            .ok_or_else(|| e("a decoder of another engine"))?;
        let y = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => smp.sample(&l),
            (None, Some(x)) => {
                let l = self
                    .pass(sess_mut(s)?, &[x], 1, tap)?
                    .pop()
                    .unwrap_or_default();
                smp.sample(&l)
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        d.next = Some(y);
        Ok(vec![y])
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let s = sess(s)?;
        let mut bufs = Vec::with_capacity(2 * s.kv.len());
        let mut bytes = 0;
        for (l, (k, v)) in s.kv.iter().enumerate() {
            let n = s.pos * kv_width(l) * 2;
            for b in [k, v] {
                let mut raw = vec![0u8; n];
                if n > 0 {
                    b.read(0, &mut raw)?;
                }
                bytes += n;
                bufs.push(raw);
            }
        }
        Ok(Checkpoint::new(LCheckpoint {
            pos: s.pos,
            bufs,
            bytes,
        }))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck
            .get::<LCheckpoint>()
            .ok_or_else(|| e("a checkpoint of another engine"))?;
        let s = sess_mut(s)?;
        if ck.pos > s.max_ctx
            || ck.bufs.len() != 2 * s.kv.len()
            || ck
                .bufs
                .iter()
                .enumerate()
                .any(|(i, b)| b.len() != ck.pos * kv_width(i / 2) * 2)
        {
            return Err(e("a checkpoint of another shape"));
        }
        for (i, (k, v)) in s.kv.iter().enumerate() {
            if ck.pos > 0 {
                k.write(0, &ck.bufs[2 * i])?;
                v.write(0, &ck.bufs[2 * i + 1])?;
            }
        }
        s.pos = ck.pos;
        s.last_rows = 0;
        Ok(())
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(read_checkpoint(r)?))
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        let (total, free) = self.gpu.memory().unwrap_or((0, None));
        vec![GpuInfo {
            index: self.gpu.index,
            name: self.gpu.name.clone(),
            pci: self.gpu.pci.clone(),
            total,
            free,
            layers: (0, self.g.layers as u64),
            expert_slots: 0,
            host_slots: 0,
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layouts_and_checkpoint() {
        assert_eq!((0..LAYERS).filter(|l| global(*l)).count(), 10);
        let bufs: Vec<_> = (0..2 * LAYERS)
            .map(|i| vec![i as u8; 2 * kv_width(i / 2)])
            .collect();
        let ck = LCheckpoint {
            pos: 1,
            bufs,
            bytes: 0,
        };
        let mut enc = vec![];
        ck.write_to(&mut enc).unwrap();
        assert_eq!(read_checkpoint(&mut enc.as_slice()).unwrap().bufs, ck.bufs);
        enc[24] ^= 1;
        assert!(read_checkpoint(&mut enc.as_slice()).is_err());
    }
    #[test]
    fn rollback_keeps_the_earlier_prompt() {
        let mut s = LSession {
            pos: 41,
            last_rows: 2,
            max_ctx: 128,
            kv: vec![],
        };
        assert!(s.rollback(3).is_err());
        assert_eq!(s.pos, 41);
        s.rollback(1).unwrap();
        assert_eq!(s.pos, 40);
        assert!(s.rollback(1).is_err());
        s.pos += 4;
        s.last_rows = 4;
        s.rollback(0).unwrap();
        assert_eq!(s.pos, 40);
    }
    #[test]
    fn the_decoder_hands_back_its_committed_token_once() {
        let mut d = LDecoder {
            logits: None,
            next: Some(7),
        };
        assert_eq!(d.pending(), Some(7));
        assert_eq!(d.pending(), None);
        assert_eq!(d.drafts(), (0, 0));
    }
}
