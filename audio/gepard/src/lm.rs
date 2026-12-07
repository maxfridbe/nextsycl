//! The backbone: transformers' Qwen3_5TextModel with full attention in all 14 layers (the checkpoint's
//! `qwen3_5-full-attn-only-14`): RMS norms that scale by 1 + weight, 8 query heads of 256 over 2 key heads with a per-head
//! norm, rotary positions over the whole head (base 10,000,000; the text-only positions make Qwen3.5's interleaved
//! M-RoPE the plain rotation), the attention's output gated by sigmoid of a second half of q_proj, SwiGLU of 3,584.
//! Then Gepard's own pieces: 32 codebook heads and a stop head on the last row, and the frame embedding (32 tables of
//! 32, concatenated, a GELU MLP, an affine-free layer norm, a scale) that feeds a drawn frame back.
//!
//! The matrices are half on the GPU (the checkpoint's bf16), the activations float32. At load q_proj's rows are put in
//! order [8 queries | 8 gates] (the checkpoint interleaves a head's query and gate) and stacked with k and v into one
//! product; the norms' weights get their 1 added.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::ops::{fp, nul, Kern, Mat, Ops, Weights, GEMV_ACC, GEMV_NORM, GEMV_SWIGLU};

pub const HIDDEN: usize = 1024;
pub const HEADS: usize = 8;
pub const KV: usize = 2;
pub const HEAD: usize = 256;
pub const FFN: usize = 3584;
const EPS: f32 = 1e-6;
const THETA: f64 = 10_000_000.0;
/// the qkv row: [queries 2,048 | gates 2,048 | keys 512 | values 512]
const QKV: usize = 2 * HEADS * HEAD + 2 * KV * HEAD;
/// FSQ levels of a codebook's four dimensions; 8 codebooks
pub const LEVELS: [usize; 4] = [8, 7, 6, 6];
pub const CHANNELS: usize = 32;
/// the heads' logits: 32 codebooks (8 + 7 + 6 + 6 each four times) and the stop head
pub const LOGITS: usize = 8 * (8 + 7 + 6 + 6) + 1;

/// A codebook channel's number of codes (its FSQ level)
pub fn level(ch: usize) -> usize {
    LEVELS[ch % 4]
}

struct Layer {
    in_norm: DevBuf,
    post_norm: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    qkv: Mat,
    o: Mat,
    gu: Mat,
    down: Mat,
}

pub struct Lm {
    layers: Vec<Layer>,
    norm: DevBuf,
    rope: DevBuf,
    /// the 32 codebook heads and the stop head stacked [225, 1,024], their biases
    heads: Mat,
    heads_bias: DevBuf,
    /// the frame embedding's first product folded into the tables: row (channel, code) = W1[:, 32 c .. 32 c + 32] . table_c[code]
    /// (224 x 1,024 on the host), its bias; then the second product, its bias, the scale
    emb_rows: Vec<Vec<f32>>,
    emb_b1: Vec<f32>,
    emb_w2: Mat,
    emb_b2: DevBuf,
    emb_scale: f32,
}

/// A prompt's caches and the work buffers for up to `rows` rows a pass
pub struct Session {
    pub t: usize,
    k: Vec<DevBuf>,
    v: Vec<DevBuf>,
    pub x: DevBuf,
    hb: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    gu: DevBuf,
    act: DevBuf,
    tmp: DevBuf,
    xh: DevBuf,
    part: DevBuf,
    pub out: DevBuf,
    emb: DevBuf,
    logits: DevBuf,
    rows: usize,
    /// positions filled
    pub len: usize,
}

impl Session {
    /// Whether it takes a prompt of `rows` rows and `t` positions in all
    pub fn fits(&self, rows: usize, t: usize) -> bool {
        self.rows >= rows && self.t >= t
    }

    /// Row `row` of the last pass's normed output
    pub fn out_row(&self, row: usize) -> Result<Vec<f32>> {
        Ok(self.out.to_f32()?[row * HIDDEN..(row + 1) * HIDDEN].to_vec())
    }
}

impl Lm {
    pub fn load(ops: &Ops, f: &Weights) -> Result<Lm> {
        let mut layers = Vec::new();
        for l in 0.. {
            let pre = format!("model.layers.{l}.");
            if f.find(&format!("{pre}input_layernorm.weight")).is_err() {
                break;
            }
            let n = |s: &str| format!("{pre}{s}.weight");
            let q = n("self_attn.q_proj");
            if f.shape(&q)? != [2 * HEADS * HEAD, HIDDEN] || f.shape(&n("self_attn.k_proj"))? != [KV * HEAD, HIDDEN] {
                return Err(Error(format!("{q}: not Gepard's shapes ({:?})", f.shape(&q)?)));
            }
            let mut parts: Vec<(&str, usize, usize)> = (0..HEADS).map(|h| (q.as_str(), h * 2 * HEAD, h * 2 * HEAD + HEAD)).collect();
            parts.extend((0..HEADS).map(|h| (q.as_str(), h * 2 * HEAD + HEAD, (h + 1) * 2 * HEAD)));
            let (k, v) = (n("self_attn.k_proj"), n("self_attn.v_proj"));
            parts.push((&k, 0, KV * HEAD));
            parts.push((&v, 0, KV * HEAD));
            let (g, u) = (n("mlp.gate_proj"), n("mlp.up_proj"));
            layers.push(Layer {
                in_norm: f.dev_f32(ops, &n("input_layernorm"), 1.0)?,
                post_norm: f.dev_f32(ops, &n("post_attention_layernorm"), 1.0)?,
                q_norm: f.dev_f32(ops, &n("self_attn.q_norm"), 1.0)?,
                k_norm: f.dev_f32(ops, &n("self_attn.k_norm"), 1.0)?,
                qkv: f.mat(ops, &parts)?,
                o: f.mat1(ops, &n("self_attn.o_proj"))?,
                gu: f.mat(ops, &[(&g, 0, FFN), (&u, 0, FFN)])?,
                down: f.mat1(ops, &n("mlp.down_proj"))?,
            });
        }
        if layers.len() != 14 {
            return Err(Error(format!("{} backbone layers, Gepard has 14", layers.len())));
        }
        let inv: Vec<f32> = (0..HEAD / 2).map(|i| (1.0 / THETA.powf((2 * i) as f64 / HEAD as f64)) as f32).collect();
        // the heads: 32 codebooks then the stop head
        let mut parts: Vec<(String, usize)> = (0..CHANNELS).map(|c| (format!("codebook_heads.{c}.weight"), level(c))).collect();
        parts.push(("stop_head.weight".into(), 1));
        let refs: Vec<(&str, usize, usize)> = parts.iter().map(|(n, r)| (n.as_str(), 0, *r)).collect();
        let heads = f.mat(ops, &refs)?;
        let mut bias = Vec::with_capacity(LOGITS);
        for c in 0..CHANNELS {
            bias.extend(f.f32(&format!("codebook_heads.{c}.bias"))?);
        }
        bias.extend(f.f32("stop_head.bias")?);
        if bias.len() != LOGITS {
            return Err(Error(format!("{} head outputs, Gepard has {LOGITS}", bias.len())));
        }
        // the frame embedding
        let w1 = f.f32("audio_embed_proj.0.weight")?; // [1,024, 32 x 32]
        let emb_b1 = f.f32("audio_embed_proj.0.bias")?;
        let mut emb_rows = Vec::with_capacity(LOGITS - 1);
        for c in 0..CHANNELS {
            let table = f.f32(&format!("audio_embeddings.{c}.weight"))?; // [level, 32]
            if table.len() != level(c) * 32 {
                return Err(Error(format!("audio_embeddings.{c}: {} values, not {} x 32", table.len(), level(c))));
            }
            for code in 0..level(c) {
                let e = &table[code * 32..code * 32 + 32];
                emb_rows.push((0..HIDDEN).map(|o| {
                    let w = &w1[o * CHANNELS * 32 + c * 32..o * CHANNELS * 32 + c * 32 + 32];
                    w.iter().zip(e).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() as f32
                }).collect());
            }
        }
        Ok(Lm {
            layers,
            norm: f.dev_f32(ops, "model.norm.weight", 1.0)?,
            rope: DevBuf::from_f32(&ops.gpu, &inv)?,
            heads,
            heads_bias: DevBuf::from_f32(&ops.gpu, &bias)?,
            emb_rows,
            emb_b1,
            emb_w2: f.mat1(ops, "audio_embed_proj.2.weight")?,
            emb_b2: f.dev_f32(ops, "audio_embed_proj.2.bias", 0.0)?,
            emb_scale: f.f32("audio_embed_scale")?.first().copied().unwrap_or(1.0),
        })
    }

    /// Bytes of the matrices on the card
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.qkv.bytes() + l.o.bytes() + l.gu.bytes() + l.down.bytes()).sum::<usize>() + self.heads.bytes() + self.emb_w2.bytes()
    }

    /// A session of `t` positions, passes of up to `rows` rows
    pub fn session(&self, ops: &Ops, rows: usize, t: usize) -> Result<Session> {
        let g = &ops.gpu;
        let kv = || -> Result<Vec<DevBuf>> { (0..self.layers.len()).map(|_| DevBuf::new(g, KV * t * HEAD * 2)).collect() };
        let r = rows.max(1);
        Ok(Session {
            t,
            k: kv()?,
            v: kv()?,
            x: DevBuf::f32(g, r * HIDDEN)?,
            hb: DevBuf::f32(g, r * HIDDEN)?,
            qkv: DevBuf::f32(g, r * QKV)?,
            att: DevBuf::f32(g, r * HEADS * HEAD)?,
            gu: DevBuf::f32(g, r * 2 * FFN)?,
            act: DevBuf::f32(g, r * FFN)?,
            tmp: DevBuf::f32(g, r * HIDDEN)?,
            xh: DevBuf::new(g, r * FFN.max(QKV) * 2)?,
            part: DevBuf::f32(g, ops.attn_scratch(r, HEADS, t).max(1))?,
            out: DevBuf::f32(g, r * HIDDEN)?,
            emb: DevBuf::f32(g, HIDDEN)?,
            logits: DevBuf::f32(g, LOGITS)?,
            rows: r,
            len: 0,
        })
    }

    /// x [r, k] . W^T added into s.x
    fn residual(&self, ops: &Ops, nsd: &Nsd, s: &Session, m: &Mat, x: *const f32, r: usize) -> Result<()> {
        if r <= 8 {
            return ops.gemv(x, r, m.k, m, nul(), s.x.fp(), m.n, true);
        }
        m.apply(ops, nsd, x, r, &s.xh, nul(), s.tmp.fp())?;
        ops.add(s.x.fp(), s.tmp.fp(), r * m.n)
    }

    /// The `n` rows in s.x through the layers at the session's next positions (cached); the normed output in s.out
    pub fn pass(&self, ops: &Ops, nsd: &Nsd, s: &mut Session, n: usize) -> Result<()> {
        if n == 0 || n > s.rows {
            return Err(Error(format!("{n} rows; the buffers take {}", s.rows)));
        }
        let p0 = s.len;
        if p0 + n > s.t {
            return Err(Error(format!("the cache holds {} positions, not {}", s.t, p0 + n)));
        }
        let q = HEADS * HEAD;
        for (li, l) in self.layers.iter().enumerate() {
            nsd.rms_norm_mod(s.x.ptr(), Dt::F32, n, HIDDEN, l.in_norm.ptr(), EPS, none(), none(), none(), s.hb.ptr(), Dt::F32)?;
            l.qkv.apply(ops, nsd, s.hb.fp(), n, &s.xh, nul(), s.qkv.fp())?;
            ops.qk_rope(s.qkv.fp(), QKV, n, HEADS, HEAD, &l.q_norm, EPS, &self.rope, p0)?;
            ops.qk_rope(fp(&s.qkv, 2 * q), QKV, n, KV, HEAD, &l.k_norm, EPS, &self.rope, p0)?;
            ops.kv_store(fp(&s.qkv, 2 * q), fp(&s.qkv, 2 * q + KV * HEAD), QKV, n, KV, HEAD, s.t, p0, &s.k[li], &s.v[li])?;
            ops.attn(s.qkv.fp(), fp(&s.qkv, q), QKV, &s.k[li], &s.v[li], n, HEADS, KV, HEAD, s.t, p0, &s.part, s.att.fp())?;
            self.residual(ops, nsd, s, &l.o, s.att.fp(), n)?;
            nsd.rms_norm_mod(s.x.ptr(), Dt::F32, n, HIDDEN, l.post_norm.ptr(), EPS, none(), none(), none(), s.hb.ptr(), Dt::F32)?;
            l.gu.apply(ops, nsd, s.hb.fp(), n, &s.xh, nul(), s.gu.fp())?;
            nsd.swiglu(s.gu.ptr(), Dt::F32, n, FFN, s.act.ptr(), Dt::F32)?;
            self.residual(ops, nsd, s, &l.down, s.act.fp(), n)?;
        }
        nsd.rms_norm_mod(s.x.ptr(), Dt::F32, n, HIDDEN, self.norm.ptr(), EPS, none(), none(), none(), s.out.ptr(), Dt::F32)?;
        s.len += n;
        Ok(())
    }

    /// The prompt's rows [n, 1,024] (host) through the layers from position 0
    pub fn prefill(&self, ops: &Ops, nsd: &Nsd, s: &mut Session, rows: &[f32]) -> Result<()> {
        let n = rows.len() / HIDDEN;
        s.len = 0;
        s.x.write(0, &bytes(rows))?;
        self.pass(ops, nsd, s, n)
    }

    /// The heads' logits [225] (32 codebooks, then the stop head) of row `row` of s.out
    pub fn logits(&self, ops: &Ops, s: &Session, row: usize) -> Result<Vec<f32>> {
        ops.gemv(fp(&s.out, row * HIDDEN), 1, HIDDEN, &self.heads, self.heads_bias.ptr(), s.logits.fp(), LOGITS, false)?;
        ops.gpu.sync()?;
        s.logits.to_f32()
    }

    /// A drawn frame (32 codes) as the next row of s.x (row 0), then through the layers: s.out row 0 the new row
    pub fn step(&self, ops: &Ops, nsd: &Nsd, s: &mut Session, frame: &[usize]) -> Result<()> {
        self.embed(ops, nsd, s, frame)?;
        self.pass(ops, nsd, s, 1)
    }

    /// The frame embedding into s.x row 0
    pub fn embed(&self, ops: &Ops, nsd: &Nsd, s: &Session, frame: &[usize]) -> Result<()> {
        self.embed_first(s, frame)?;
        nsd.gelu(s.emb.ptr(), Dt::F32, HIDDEN, false)?;
        ops.gemv(s.emb.fp(), 1, HIDDEN, &self.emb_w2, self.emb_b2.ptr(), s.tmp.fp(), HIDDEN, false)?;
        nsd.layer_norm(s.tmp.ptr(), Dt::F32, 1, HIDDEN, std::ptr::null(), std::ptr::null(), 1e-5, s.x.ptr(), Dt::F32)?;
        nsd.scale(s.x.ptr(), HIDDEN, self.emb_scale)
    }

    /// The frame embedding's first product (the tables' folded rows summed, its bias) into s.emb, from the host
    pub fn embed_first(&self, s: &Session, frame: &[usize]) -> Result<()> {
        let mut h = self.emb_b1.clone();
        let mut base = 0;
        for (c, code) in frame.iter().enumerate() {
            let row = &self.emb_rows[base + (*code).min(level(c) - 1)];
            for (a, b) in h.iter_mut().zip(row) {
                *a += b;
            }
            base += level(c);
        }
        s.emb.write(0, &bytes(&h))
    }

    /// The silo's step, as the graph records it: s.emb (embed_first's) through the rest of the frame embedding, the layers
    /// at the position *pos (which then advances by one), the final norm and the heads into s.logits; s.out row 0 the row
    pub fn step_fast(&self, nsd: &Nsd, kern: &Kern, s: &Session, pos: &DevBuf) -> Result<()> {
        let q = HEADS * HEAD;
        nsd.gelu(s.emb.ptr(), Dt::F32, HIDDEN, false)?;
        kern.gemv(s.emb.fp(), 1, HIDDEN, &self.emb_w2, self.emb_b2.ptr(), s.tmp.fp(), HIDDEN, 0, None, 0.0)?;
        nsd.layer_norm(s.tmp.ptr(), Dt::F32, 1, HIDDEN, std::ptr::null(), std::ptr::null(), 1e-5, s.x.ptr(), Dt::F32)?;
        nsd.scale(s.x.ptr(), HIDDEN, self.emb_scale)?;
        for (li, l) in self.layers.iter().enumerate() {
            kern.gemv(s.x.fp(), 1, HIDDEN, &l.qkv, nul(), s.qkv.fp(), QKV, GEMV_NORM, Some(&l.in_norm), EPS)?;
            kern.attn(s.qkv.fp(), HEADS, KV, &l.q_norm, &l.k_norm, EPS, &self.rope, pos, &s.k[li], &s.v[li], s.t, &s.part, s.att.fp())?;
            kern.gemv(s.att.fp(), 1, q, &l.o, nul(), s.x.fp(), HIDDEN, GEMV_ACC, None, 0.0)?;
            kern.gemv(s.x.fp(), 1, HIDDEN, &l.gu, nul(), s.act.fp(), FFN, GEMV_NORM | GEMV_SWIGLU, Some(&l.post_norm), EPS)?;
            kern.gemv(s.act.fp(), 1, FFN, &l.down, nul(), s.x.fp(), HIDDEN, GEMV_ACC, None, 0.0)?;
        }
        nsd.rms_norm_mod(s.x.ptr(), Dt::F32, 1, HIDDEN, self.norm.ptr(), EPS, none(), none(), none(), s.out.ptr(), Dt::F32)?;
        kern.gemv(s.out.fp(), 1, HIDDEN, &self.heads, self.heads_bias.ptr(), s.logits.fp(), LOGITS, 0, None, 0.0)?;
        kern.pos_add(pos, 1)
    }

    /// The heads' logits [225] the last step_fast left in s.logits
    pub fn read_logits(&self, ops: &Ops, s: &Session) -> Result<Vec<f32>> {
        ops.gpu.sync()?;
        s.logits.to_f32()
    }
}

/// Floats as their bytes
pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}
