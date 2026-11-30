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
//! Every matrix is expanded to half once at load (12 GB for the 7B: the Q4_K_M file is 4 GB); the products are oneDNN's
//! (a decode step is two rows - the conditional and the unconditional - against every weight).

use std::sync::{Arc, Mutex};

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::{GType, Gguf};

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
    layers: Vec<Layer>,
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
        Ok(Lm { g, gpu, file: f, layers, out_norm, bytes, work: Mutex::new(()) })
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
        for (l, ly) in self.layers.iter().enumerate() {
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
        // the last row of each session
        let last = DevBuf::f32(gpu, ss.len() * ne)?;
        let mut r0 = 0;
        for (i, n) in rows.iter().enumerate() {
            last.copy_within(i * ne * 4, x, (r0 + n - 1) * ne * 4, ne * 4)?;
            r0 += n;
        }
        let out = DevBuf::f32(gpu, ss.len() * ne)?;
        nsd.rms_norm_mod(last.ptr(), Dt::F32, ss.len(), ne, self.out_norm.ptr(), g.eps, none(), none(), none(), out.ptr(), Dt::F32)?;
        nsd.wait()?;
        tap("result_norm", &out, ss.len())?;
        for (s, n) in ss.iter_mut().zip(rows) {
            s.pos += n;
        }
        Ok(out)
    }
}

/// A tap that ignores everything
pub fn quiet(_: &str, _: &DevBuf, _: usize) -> Result<()> {
    Ok(())
}
