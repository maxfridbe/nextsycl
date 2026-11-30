//! Janus-Pro's language model - DeepSeek-LLM 7B as llama.cpp's `llama` architecture stores it (mradermacher's Q4_K_M
//! GGUF of the LM part) - on the shared diffusion kernels (nsd): what this engine needs of it, a forward pass over
//! rows that are token embeddings or given vectors (the picture tokens' aligned embeddings), with a key / value cache
//! a session. The chat engine of the same architecture is `llm/llama` (its own kernels on the language kind's library);
//! an image engine may not depend on it (CONTRIBUTING.md rule 4), so this is the small copy this pipeline needs.
//!
//! ```text
//!   x = rows [t, 4096] float32 (the residual stream)
//!   per layer: h = rmsnorm(x) w_attn;  q|k|v = h W_qkv (one fused half matrix);  q, k rotary (pairs i, 64 + i: the
//!              file's rows are put in that order at load);  keys and values appended to the cache;  causal attention
//!              x += attention . W_o;  h = rmsnorm(x) w_ffn;  x += (silu(h W_gate) * (h W_up)) W_down
//!   last row of each session: rmsnorm(x) w_out
//! ```
//!
//! Two ways to run it. With the engine's silo (`kernels/image/janus/silo`, the default when built) the weights stay in
//! the file's Q4_K / Q6_K blocks on the card (3.6 GB: q | k (| v) and gate | up fused where their types agree) and a
//! pass goes through the silo's two-row products from Q8_1 activations, its fused norm + quantize, rotary + cache store
//! and flash-decode attention, at most 8 rows a launch (a prompt in chunks of 8, layer by layer); the rotary is
//! llama.cpp's NORM form on the file's rows as they are. Without it (or NS_SILO=0) every matrix is expanded to half
//! once at load (12 GB for the 7B) and the products are oneDNN's.

use std::sync::{Arc, Mutex};

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::{GType, Gguf};

use crate::ffi;

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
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
    pub theta: f64,
    pub eps: f32,
    pub vocab: usize,
}

impl Geometry {
    pub fn read(f: &Gguf) -> Result<Geometry> {
        if f.architecture() != "llama" {
            return Err(e(format!("a {} file; Janus-Pro's language model is a llama", f.architecture())));
        }
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64());
        let need = |k: &str| u(k).ok_or_else(|| e(format!("llama.{k} missing")));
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
            theta: fl("rope.freq_base").unwrap_or(10000.0),
            eps: fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            vocab: f.tensor("token_embd.weight").map(|t| t.shape[0] as usize).ok_or_else(|| e("token_embd.weight missing"))?,
        };
        if u("rope.dimension_count").is_some_and(|r| r != g.head) || f.arch_meta("rope.scaling.type").is_some_and(|v| v.as_str().is_some_and(|s| s != "none")) {
            return Err(e("a partial or scaled rotary embedding (not done here)"));
        }
        if !g.heads.is_multiple_of(g.heads_kv) || !g.head.is_multiple_of(2) || g.head > 256 {
            return Err(e(format!("{} query heads over {} key heads of {}", g.heads, g.heads_kv, g.head)));
        }
        Ok(g)
    }
    fn nq(&self) -> usize {
        self.heads * self.head
    }
    fn nkv(&self) -> usize {
        self.heads_kv * self.head
    }
}

struct Layer {
    attn_norm: DevBuf,
    /// q | k | v rows fused, half [nq + 2 nkv, n_embd]
    qkv: DevBuf,
    o: DevBuf,
    ffn_norm: DevBuf,
    /// gate | up rows fused, half [2 n_ff, n_embd]
    gu: DevBuf,
    down: DevBuf,
}

/// A matrix [rows, cols] in its stored blocks (ggml type `ty`)
struct QMat {
    buf: DevBuf,
    ty: i32,
    rows: usize,
}

/// A layer on the silo: q | k (| v when v is the same type) fused, v apart otherwise; gate | up fused
struct QLayer {
    attn_norm: DevBuf,
    qkv: QMat,
    v: Option<QMat>,
    o: QMat,
    ffn_norm: DevBuf,
    gu: QMat,
    down: QMat,
}

/// The weights: half for nsd, or the file's blocks for the silo
enum Weights {
    Half(Vec<Layer>),
    Quant(Vec<QLayer>, &'static ffi::Silo),
}

/// The silo pass's work memory (at most CHUNK rows)
struct Scratch {
    /// q | k | v rows [CHUNK, nq + 2 nkv] float32
    qkv: DevBuf,
    /// v rows apart [CHUNK, nkv] (a layer whose v is another type)
    v: DevBuf,
    att: DevBuf,
    gu: DevBuf,
    /// a product's activations in the split Q8_1 layout
    xs: DevBuf,
    /// the attention's partial sums (grown to the largest context seen)
    attn: Option<DevBuf>,
}

/// The rows a silo launch takes
const CHUNK: usize = 8;

/// A session's rows in a launch: (the session, its first row in the launch, rows, the first one's position)
type Part = (usize, usize, usize, usize);

/// A conversation's cache: per layer its keys and values, half [max_ctx][kv heads x head]
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    kv: Vec<(DevBuf, DevBuf)>,
}

pub struct Lm {
    pub g: Geometry,
    gpu: Arc<Gpu>,
    file: Gguf,
    weights: Weights,
    scratch: Mutex<Option<Scratch>>,
    out_norm: DevBuf,
    /// every weight's size on the card, bytes
    pub bytes: u64,
    /// one pass at a time
    work: Mutex<()>,
}

/// What a pass reports to a check: (name as llama.cpp names it, the values, the rows they cover)
pub type Tap<'a> = &'a mut dyn FnMut(&str, &DevBuf, usize) -> Result<()>;

/// float32 rounded to half-precision storage by the card: `bytes` of a Q4_K_M model in half
fn qtype_ok(t: GType) -> bool {
    matches!(t, GType::Q8_0 | GType::Q4K | GType::Q5K | GType::Q6K | GType::BF16)
}

impl Lm {
    pub fn load(f: Gguf, nsd: &Nsd, log: &mut dyn FnMut(String)) -> Result<Lm> {
        let t0 = std::time::Instant::now();
        let g = Geometry::read(&f)?;
        let gpu = nsd.gpu.clone();
        let (ne, nf, nq, nkv) = (g.n_embd, g.n_ff, g.nq(), g.nkv());
        let tensor = |n: &str| f.tensor(n).ok_or_else(|| e(format!("{n} missing")));
        let norm = |n: &str| -> Result<DevBuf> {
            let t = tensor(n)?;
            if t.ty != GType::F32 || t.bytes as usize != ne * 4 {
                return Err(e(format!("{n}: {} (a float32 norm of {ne} expected)", t.ty.name())));
            }
            let mut raw = vec![0u8; t.bytes as usize];
            f.read_into(t, 0, &mut raw).map_err(|x| e(x.0))?;
            let b = DevBuf::new(&gpu, raw.len())?;
            b.write(0, &raw)?;
            Ok(b)
        };
        if let Some(silo) = ffi::silo()? {
            let fits = (0..g.layers).all(|l| {
                ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"].iter().all(|p| {
                    // SAFETY: arithmetic only.
                    f.tensor(&format!("blk.{l}.{p}.weight")).is_some_and(|t| t.shape.len() == 2 && unsafe { (silo.supported)(t.ty.code() as i32, t.shape[1] as i64) } != 0)
                })
            });
            if fits {
                return Self::load_quant(f, g, nsd, silo, log);
            }
            log("janus-pro lm: a matrix of a type the silo's products do not take: expanding to half (nsd)".into());
        }
        let half_bytes = |rows: usize, cols: usize| rows * cols * 2;
        let mut tmp = DevBuf::new(&gpu, 64 << 20)?;
        let mut bytes = 0u64;
        // one matrix `name` [rows][cols] expanded to half into dst's rows from `row0`; `perm`: (heads, head) puts each head's
        // rows adjacent pairs (2j, 2j + 1) -> halves (j, 64 + j), the rotary form nsd_rope turns
        let mut put = |name: &str, dst: &DevBuf, row0: usize, perm: Option<(usize, usize)>| -> Result<()> {
            let t = tensor(name)?;
            if t.shape.len() != 2 || !qtype_ok(t.ty) {
                return Err(e(format!("{name}: {} (a Q4_K / Q5_K / Q6_K / Q8_0 matrix expected)", t.ty.name())));
            }
            let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
            let rb = t.bytes as usize / rows;
            let mut raw = vec![0u8; t.bytes as usize];
            f.read_into(t, 0, &mut raw).map_err(|x| e(x.0))?;
            if let Some((heads, head)) = perm {
                let src = raw.clone();
                for h in 0..heads {
                    for j in 0..head / 2 {
                        let (a, b) = (h * head + 2 * j, h * head + 2 * j + 1);
                        let (da, db) = (h * head + j, h * head + head / 2 + j);
                        raw[da * rb..(da + 1) * rb].copy_from_slice(&src[a * rb..(a + 1) * rb]);
                        raw[db * rb..(db + 1) * rb].copy_from_slice(&src[b * rb..(b + 1) * rb]);
                    }
                }
            }
            if raw.len() > tmp.len {
                tmp = DevBuf::new(&gpu, raw.len())?;
            }
            tmp.write(0, &raw)?;
            let out = dst.view(half_bytes(row0, cols), half_bytes(rows, cols))?;
            nsd.dequant(tmp.ptr(), t.ty.code(), rows * cols, out.ptr(), Dt::F16)?;
            nsd.wait()?;
            Ok(())
        };
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let n = |p: &str| format!("blk.{l}.{p}.weight");
            let qkv = DevBuf::new(&gpu, half_bytes(nq + 2 * nkv, ne))?;
            put(&n("attn_q"), &qkv, 0, Some((g.heads, g.head)))?;
            put(&n("attn_k"), &qkv, nq, Some((g.heads_kv, g.head)))?;
            put(&n("attn_v"), &qkv, nq + nkv, None)?;
            let o = DevBuf::new(&gpu, half_bytes(ne, nq))?;
            put(&n("attn_output"), &o, 0, None)?;
            let gu = DevBuf::new(&gpu, half_bytes(2 * nf, ne))?;
            put(&n("ffn_gate"), &gu, 0, None)?;
            put(&n("ffn_up"), &gu, nf, None)?;
            let down = DevBuf::new(&gpu, half_bytes(ne, nf))?;
            put(&n("ffn_down"), &down, 0, None)?;
            bytes += (qkv.len + o.len + gu.len + down.len) as u64;
            layers.push(Layer { attn_norm: norm(&n("attn_norm"))?, qkv, o, ffn_norm: norm(&n("ffn_norm"))?, gu, down });
        }
        let out_norm = norm("output_norm.weight")?;
        log(format!("janus-pro lm: {} layers of {ne} on {}, {:.2} GiB of half weights in {:.1} s", g.layers, gpu.name, bytes as f64 / (1u64 << 30) as f64,
                    t0.elapsed().as_secs_f64()));
        Ok(Lm { g, gpu, file: f, weights: Weights::Half(layers), scratch: Mutex::new(None), out_norm, bytes, work: Mutex::new(()) })
    }

    /// The weights in the file's blocks for the silo's products
    fn load_quant(f: Gguf, g: Geometry, nsd: &Nsd, silo: &'static ffi::Silo, log: &mut dyn FnMut(String)) -> Result<Lm> {
        let t0 = std::time::Instant::now();
        let gpu = nsd.gpu.clone();
        let ne = g.n_embd;
        let tensor = |n: &str| f.tensor(n).ok_or_else(|| e(format!("{n} missing")));
        let raw = |n: &str| -> Result<(Vec<u8>, GType, usize)> {
            let t = tensor(n)?;
            let mut v = vec![0u8; t.bytes as usize];
            f.read_into(t, 0, &mut v).map_err(|x| e(x.0))?;
            Ok((v, t.ty, t.shape[0] as usize))
        };
        let up = |v: &[u8]| -> Result<DevBuf> {
            let b = DevBuf::new(&gpu, v.len())?;
            b.write(0, v)?;
            Ok(b)
        };
        let norm = |n: &str| -> Result<DevBuf> {
            let (v, ty, _) = raw(n)?;
            if ty != GType::F32 || v.len() != ne * 4 {
                return Err(e(format!("{n}: {} (a float32 norm of {ne} expected)", ty.name())));
            }
            up(&v)
        };
        let mut bytes = 0u64;
        // matrices of one type stacked by rows: one product for all
        let mut fused = |names: &[String]| -> Result<QMat> {
            let mut all = Vec::new();
            let (mut ty0, mut rows) = (None, 0);
            for n in names {
                let (v, ty, r) = raw(n)?;
                if ty0.is_some_and(|t| t != ty) {
                    return Err(e(format!("{n}: fused with a matrix of another type")));
                }
                ty0 = Some(ty);
                rows += r;
                all.extend_from_slice(&v);
            }
            let ty = ty0.ok_or_else(|| e("no matrix"))?;
            let all = repack(&all, ty)?;
            bytes += all.len() as u64;
            Ok(QMat { buf: up(&all)?, ty: ty.code() as i32, rows })
        };
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let n = |p: &str| format!("blk.{l}.{p}.weight");
            let same_v = tensor(&n("attn_v"))?.ty == tensor(&n("attn_q"))?.ty && tensor(&n("attn_k"))?.ty == tensor(&n("attn_q"))?.ty;
            let (qkv, v) = if same_v {
                (fused(&[n("attn_q"), n("attn_k"), n("attn_v")])?, None)
            } else {
                (fused(&[n("attn_q"), n("attn_k")])?, Some(fused(&[n("attn_v")])?))
            };
            let o = fused(&[n("attn_output")])?;
            let gu = fused(&[n("ffn_gate"), n("ffn_up")])?;
            let down = fused(&[n("ffn_down")])?;
            layers.push(QLayer { attn_norm: norm(&n("attn_norm"))?, qkv, v, o, ffn_norm: norm(&n("ffn_norm"))?, gu, down });
        }
        let out_norm = norm("output_norm.weight")?;
        let (nq, nkv, nf) = (g.nq(), g.nkv(), g.n_ff);
        // SAFETY: arithmetic only.
        let xs = [ne, nq, nf].iter().map(|c| unsafe { (silo.q8_bytes)(*c as i64, CHUNK as i64) }).max().unwrap_or(0);
        let scratch = Scratch { qkv: DevBuf::f32(&gpu, CHUNK * (nq + 2 * nkv))?, v: DevBuf::f32(&gpu, CHUNK * nkv)?, att: DevBuf::f32(&gpu, CHUNK * nq)?,
                                gu: DevBuf::f32(&gpu, CHUNK * 2 * nf)?, xs: DevBuf::new(&gpu, xs)?, attn: None };
        log(format!("janus-pro lm: {} layers of {ne} on {}, {:.2} GiB of Q4_K / Q6_K weights (the silo's products) in {:.1} s", g.layers, gpu.name,
                    bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64()));
        Ok(Lm { g, gpu, file: f, weights: Weights::Quant(layers, silo), scratch: Mutex::new(Some(scratch)), out_norm, bytes, work: Mutex::new(()) })
    }

    /// Whether the silo runs the passes (the weights in their blocks)
    pub fn on_silo(&self) -> bool {
        matches!(self.weights, Weights::Quant(..))
    }

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let bytes = max_ctx * self.g.nkv() * 2;
        let mut kv = Vec::with_capacity(self.g.layers);
        for _ in 0..self.g.layers {
            kv.push((DevBuf::new(&self.gpu, bytes)?, DevBuf::new(&self.gpu, bytes)?));
        }
        Ok(Session { pos: 0, max_ctx, kv })
    }

    /// The tokens' embeddings, float32 [t, n_embd] (their rows read from the file, expanded on the card)
    pub fn embed(&self, nsd: &Nsd, tokens: &[u32]) -> Result<DevBuf> {
        let t = self.file.tensor("token_embd.weight").ok_or_else(|| e("token_embd.weight missing"))?;
        let ne = self.g.n_embd;
        let row = t.ty.bytes(ne as u64).ok_or_else(|| e("the embedding's row size"))? as usize;
        let mut raw = vec![0u8; tokens.len() * row];
        for (i, tok) in tokens.iter().enumerate() {
            if *tok as usize >= self.g.vocab {
                return Err(e(format!("token {tok} past the vocabulary ({})", self.g.vocab)));
            }
            self.file.read_into(t, *tok as u64 * row as u64, &mut raw[i * row..(i + 1) * row]).map_err(|x| e(x.0))?;
        }
        let src = DevBuf::new(&self.gpu, raw.len())?;
        src.write(0, &raw)?;
        let x = DevBuf::f32(&self.gpu, tokens.len() * ne)?;
        nsd.dequant(src.ptr(), t.ty.code(), tokens.len() * ne, x.ptr(), Dt::F32)?;
        nsd.wait()?;
        Ok(x)
    }

    /// (cos, sin) of positions p0.. for the rotary pairs, float32 [n, head / 2, 2]
    fn rope_table(&self, p0: usize, n: usize) -> Vec<f32> {
        let half = self.g.head / 2;
        let mut cs = Vec::with_capacity(n * half * 2);
        for r in 0..n {
            for j in 0..half {
                let a = (p0 + r) as f64 * (-2.0 * j as f64 / self.g.head as f64 * self.g.theta.ln()).exp();
                cs.push(a.cos() as f32);
                cs.push(a.sin() as f32);
            }
        }
        cs
    }

    /// The layers over the rows `x` [sum rows, n_embd] float32: session i's `rows[i]` rows at its position. Each session
    /// moves on by its rows. Returns the last row of each after the final norm, float32 [sessions, n_embd]
    pub fn run(&self, nsd: &Nsd, ss: &mut [&mut Session], rows: &[usize], x: &DevBuf, tap: Tap) -> Result<DevBuf> {
        let _w = self.work.lock().unwrap_or_else(|p| p.into_inner());
        let g = &self.g;
        let (ne, nf, nq, nkv, hd) = (g.n_embd, g.n_ff, g.nq(), g.nkv(), g.head);
        let t: usize = rows.iter().sum();
        if ss.len() != rows.len() || x.len != t * ne * 4 {
            return Err(e("run: the rows do not match the sessions"));
        }
        for (s, r) in ss.iter().zip(rows) {
            if s.pos + r > s.max_ctx {
                return Err(e(format!("the session's context is full ({} + {r} of {})", s.pos, s.max_ctx)));
            }
        }
        let layers = match &self.weights {
            Weights::Quant(layers, silo) => return self.run_q(nsd, layers, silo, ss, rows, x, tap),
            Weights::Half(layers) => layers,
        };
        let gpu = &self.gpu;
        let w = nq + 2 * nkv;
        let h = DevBuf::new(gpu, t * ne * 2)?;
        let qkv = DevBuf::new(gpu, t * w * 2)?;
        let att = DevBuf::new(gpu, t * nq * 2)?;
        let o = DevBuf::new(gpu, t * ne * 2)?;
        let gu = DevBuf::new(gpu, t * 2 * nf * 2)?;
        let act = DevBuf::new(gpu, t * nf * 2)?;
        // the rotary tables of each session's rows (the same for every layer)
        let tables: Vec<DevBuf> = ss.iter().zip(rows).map(|(s, n)| DevBuf::from_f32(gpu, &self.rope_table(s.pos, *n))).collect::<Result<_>>()?;
        tap("inp_embd", x, t)?;
        for (l, ly) in layers.iter().enumerate() {
            nsd.rms_norm_mod(x.ptr(), Dt::F32, t, ne, ly.attn_norm.ptr(), g.eps, none(), none(), none(), h.ptr(), Dt::F16)?;
            nsd.linear(h.ptr(), Dt::F16, t, ne, ly.qkv.ptr(), w, none(), qkv.ptr(), Dt::F16)?;
            let mut r0 = 0;
            for (si, s) in ss.iter().enumerate() {
                let n = rows[si];
                let p0 = s.pos;
                let at = |off: usize| qkv.ptr().cast::<u16>().wrapping_add(r0 * w + off);
                nsd.rope(at(0).cast(), Dt::F16, n, g.heads, hd, w, tables[si].ptr(), hd)?;
                nsd.rope(at(nq).cast(), Dt::F16, n, g.heads_kv, hd, w, tables[si].ptr(), hd)?;
                let (kc, vc) = &s.kv[l];
                kc.copy_2d(p0 * nkv * 2, nkv * 2, &qkv, (r0 * w + nq) * 2, w * 2, nkv * 2, n)?;
                vc.copy_2d(p0 * nkv * 2, nkv * 2, &qkv, (r0 * w + nq + nkv) * 2, w * 2, nkv * 2, n)?;
                // the kernel indexes q by absolute row: its base is p0 rows before this session's first
                let qbase = at(0).wrapping_sub(p0 * w);
                let out = att.ptr().cast::<u16>().wrapping_add(r0 * nq);
                nsd.attention_causal_rows(qbase.cast(), kc.ptr(), vc.ptr(), Dt::F16, p0, n, g.heads, g.heads_kv, hd, w, nkv, out.cast())?;
                r0 += n;
            }
            nsd.linear(att.ptr(), Dt::F16, t, nq, ly.o.ptr(), ne, none(), o.ptr(), Dt::F16)?;
            nsd.gate_add(x.ptr(), Dt::F32, t, ne, o.ptr(), Dt::F16, none(), none())?;
            nsd.rms_norm_mod(x.ptr(), Dt::F32, t, ne, ly.ffn_norm.ptr(), g.eps, none(), none(), none(), h.ptr(), Dt::F16)?;
            nsd.linear(h.ptr(), Dt::F16, t, ne, ly.gu.ptr(), 2 * nf, none(), gu.ptr(), Dt::F16)?;
            nsd.swiglu(gu.ptr(), Dt::F16, t, nf, act.ptr(), Dt::F16)?;
            nsd.linear(act.ptr(), Dt::F16, t, nf, ly.down.ptr(), ne, none(), o.ptr(), Dt::F16)?;
            nsd.gate_add(x.ptr(), Dt::F32, t, ne, o.ptr(), Dt::F16, none(), none())?;
            tap(&format!("l_out-{l}"), x, t)?;
        }
        self.finish(nsd, ss, rows, x, tap)
    }

    /// The last row of each session after the final norm (float32 [sessions, n_embd]); the sessions move on by their rows
    fn finish(&self, nsd: &Nsd, ss: &mut [&mut Session], rows: &[usize], x: &DevBuf, tap: Tap) -> Result<DevBuf> {
        let ne = self.g.n_embd;
        let out = DevBuf::f32(&self.gpu, ss.len() * ne)?;
        if rows.iter().all(|r| *r == 1) {
            // a decode step: the rows are the last rows
            nsd.rms_norm_mod(x.ptr(), Dt::F32, ss.len(), ne, self.out_norm.ptr(), self.g.eps, none(), none(), none(), out.ptr(), Dt::F32)?;
        } else {
            let last = DevBuf::f32(&self.gpu, ss.len() * ne)?;
            let mut r0 = 0;
            for (i, n) in rows.iter().enumerate() {
                last.copy_within(i * ne * 4, x, (r0 + n - 1) * ne * 4, ne * 4)?;
                r0 += n;
            }
            nsd.rms_norm_mod(last.ptr(), Dt::F32, ss.len(), ne, self.out_norm.ptr(), self.g.eps, none(), none(), none(), out.ptr(), Dt::F32)?;
            nsd.wait()?;
        }
        tap("result_norm", &out, ss.len())?;
        for (s, n) in ss.iter_mut().zip(rows) {
            s.pos += n;
        }
        Ok(out)
    }

    /// `run` on the silo: layer by layer, each layer over the rows in launches of at most CHUNK rows (in order, so a
    /// chunk's attention sees the keys the chunks before it stored)
    #[allow(clippy::too_many_arguments)]
    fn run_q(&self, nsd: &Nsd, layers: &[QLayer], silo: &ffi::Silo, ss: &mut [&mut Session], rows: &[usize], x: &DevBuf, tap: Tap) -> Result<DevBuf> {
        let g = &self.g;
        let (ne, nf, nq, nkv, hd) = (g.n_embd, g.n_ff, g.nq(), g.nkv(), g.head);
        let t: usize = rows.iter().sum();
        let mut guard = self.scratch.lock().unwrap_or_else(|p| p.into_inner());
        let sc = guard.as_mut().ok_or_else(|| e("the silo's work memory"))?;
        // the chunks: (first row, rows, then per session in it (session, its first row in the chunk, rows, position))
        let mut chunks: Vec<(usize, usize, Vec<Part>)> = Vec::new();
        let mut c0 = 0;
        while c0 < t {
            let n = CHUNK.min(t - c0);
            let mut parts = Vec::new();
            let mut r0 = 0;
            for (si, (s, rn)) in ss.iter().zip(rows).enumerate() {
                let (a, b) = (r0.max(c0), (r0 + rn).min(c0 + n));
                if a < b {
                    parts.push((si, a - c0, b - a, s.pos + (a - r0)));
                }
                r0 += rn;
            }
            if parts.len() > 8 {
                return Err(e("a chunk of more than 8 sessions"));
            }
            chunks.push((c0, n, parts));
            c0 += n;
        }
        let cap = ss.iter().map(|s| s.max_ctx).max().unwrap_or(1);
        // SAFETY: arithmetic only.
        let need = unsafe { (silo.attn_scratch)(CHUNK as i64, g.heads as i64, hd as i64, cap as i64) } as usize;
        if sc.attn.as_ref().is_none_or(|b| b.len < need * 4) {
            sc.attn = Some(DevBuf::f32(&self.gpu, need)?);
        }
        let attn = sc.attn.as_ref().ok_or_else(|| e("the attention's scratch"))?;
        let gp = self.gpu.raw();
        let (xs, qkv, vb, att, gu) = (sc.xs.ptr(), sc.qkv.fp(), sc.v.fp(), sc.att.fp(), sc.gu.fp());
        let ck = |rc, what: &str| ffi::check(rc, what);
        for (l, ly) in layers.iter().enumerate() {
            for (c0, n, parts) in &chunks {
                let (c0, n) = (*c0, *n as i64);
                let xr = x.fp().wrapping_add(c0 * ne);
                let mut sl = ffi::Slots::default();
                for (i, (si, r0, rn, p0)) in parts.iter().enumerate() {
                    let (kc, vc) = &ss[*si].kv[l];
                    sl.k[i] = kc.ptr();
                    sl.v[i] = vc.ptr();
                    sl.p0[i] = *p0 as i32;
                    sl.n[i] = *rn as i32;
                    sl.r0[i] = *r0 as i32;
                }
                sl.count = parts.len() as i32;
                let qw = ly.qkv.rows as i64;
                // SAFETY: the buffers hold the sizes named (the scratch CHUNK rows, x t rows, the caches max_ctx rows).
                unsafe {
                    ck((silo.rms_q8)(gp, xr, ly.attn_norm.fp(), xs, n, ne as i64, g.eps), "rms q8")?;
                    ck((silo.mmvq)(gp, ly.qkv.ty, ly.qkv.buf.ptr(), xs, qkv, ne as i64, qw, n, 0), "qkv")?;
                    let (vp, vstride) = match &ly.v {
                        Some(v) => {
                            ck((silo.mmvq)(gp, v.ty, v.buf.ptr(), xs, vb, ne as i64, v.rows as i64, n, 0), "v")?;
                            (vb.cast_const(), nkv as i64)
                        }
                        None => (qkv.wrapping_add(nq + nkv).cast_const(), qw),
                    };
                    ck((silo.rope_kv)(gp, qkv, qw, qkv.wrapping_add(nq).cast_const(), qw, vp, vstride, n, g.heads as i64, g.heads_kv as i64, hd as i64, g.theta as f32, &sl), "rope kv")?;
                    ck((silo.attn)(gp, qkv, qw, n, g.heads as i64, g.heads_kv as i64, hd as i64, cap as i64, &sl, att, attn.fp()), "attention")?;
                    ck((silo.quantize)(gp, att, xs, nq as i64, n), "quantize")?;
                    ck((silo.mmvq)(gp, ly.o.ty, ly.o.buf.ptr(), xs, xr, nq as i64, ne as i64, n, 1), "o")?;
                    ck((silo.rms_q8)(gp, xr, ly.ffn_norm.fp(), xs, n, ne as i64, g.eps), "rms q8")?;
                    ck((silo.mmvq)(gp, ly.gu.ty, ly.gu.buf.ptr(), xs, gu, ne as i64, 2 * nf as i64, n, 0), "gate up")?;
                    ck((silo.swiglu_q8)(gp, gu, gu.wrapping_add(nf), 2 * nf as i64, xs, n, nf as i64), "swiglu")?;
                    ck((silo.mmvq)(gp, ly.down.ty, ly.down.buf.ptr(), xs, xr, nf as i64, ne as i64, n, 1), "down")?;
                }
            }
            tap(&format!("l_out-{l}"), x, t)?;
        }
        drop(guard);
        self.finish(nsd, ss, rows, x, tap)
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

/// A matrix's blocks (the file's layout, rows in order) regrouped as the silo's products read them (silo.h, mmvq): each
/// field its own aligned array, Q4_K's scales unpacked
pub(crate) fn repack(raw: &[u8], ty: GType) -> Result<Vec<u8>> {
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

/// A tap that ignores everything
pub fn quiet(_: &str, _: &DevBuf, _: usize) -> Result<()> {
    Ok(())
}
