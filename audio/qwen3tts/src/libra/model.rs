//! Libra's talker and code predictor: Qwen3-TTS-12Hz-1.7B-CustomVoice distilled to a 14-layer talker (2,048, 16 / 8
//! heads of 128, a 6,144 SwiGLU) and the 5-layer predictor (1,024, 3,072), every projection low-rank - W = U V, U
//! [out, r], V [r, in] (rank 384 in the talker, 192 in the predictor, 128 in the predictor's heads) - kept factored:
//! x . V^T, then . U^T, as libra_tts' backends run it. A layer's q / k / v (and gate / up) share one product through
//! their V factors stacked; each U reads its slice of that.
//!
//! The products are the MiniMax Music engine's (`ops.rs`): its decode product takes K a multiple of 256, so each U is
//! padded with zero columns to the next multiple (384 -> 512, 192 -> 256, 128 -> 256) and reads past its slice into
//! the next one's values (or the buffer's zeroed tail) - multiplied by those zeros, exact. A wide pass (the prompt)
//! copies each slice into a buffer of its own first.
//!
//! The embeddings: codec_emb.W [3,072, 2,048] as it is; the fifteen residual codebooks' (pred_emb.N = A [2,048, 128]
//! . B [128, 2,048]) made into tables at load, beside it in one half table (as qwen3tts' talker.rs lays it out); the
//! text embedding's A [151,936, 256] row a token read from the file, then B, fc1, SiLU, fc2 on the GPU.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::ops::{fp, nul, Mat, Ops, Shards};
use crate::talker::bytes;

const HEAD: usize = 128;
const EPS: f32 = 1e-6;
const THETA: f32 = 1_000_000.0;

/// What the shared decode product takes: K a multiple of this
const KQ: usize = 256;

fn up(k: usize) -> usize {
    k.div_ceil(KQ) * KQ
}

/// A half matrix [n, k] from float32 rows on the host, each padded with zeros to `kp` columns
fn mat_host(ops: &Ops, rows: &[f32], n: usize, k: usize, kp: usize) -> Result<Mat> {
    let mut v = vec![0f32; n * kp];
    for (r, src) in rows.chunks_exact(k).enumerate() {
        v[r * kp..r * kp + k].copy_from_slice(src);
    }
    let f = DevBuf::from_f32(&ops.gpu, &v)?;
    let w = DevBuf::new(&ops.gpu, n * kp * 2)?;
    ops.to_half(f.fp(), w.ptr(), n * kp)?;
    ops.gpu.sync()?;
    Ok(Mat { w, scale: None, group: false, n, k: kp })
}

/// A U factor [out, r] as a matrix padded to a multiple of 256 columns
fn u_factor(ops: &Ops, f: &Shards, name: &str) -> Result<(Mat, usize)> {
    let s = f.shape(name)?;
    let (n, r) = (s[0], s[1]);
    Ok((mat_host(ops, &f.f32(name)?, n, r, up(r))?, r))
}

/// A tensor's 2-D shape, checked
fn shape2(f: &Shards, name: &str) -> Result<(usize, usize)> {
    match f.shape(name)?[..] {
        [a, b] => Ok((a, b)),
        ref s => Err(Error(format!("{name}: shape {s:?}, a matrix expected"))),
    }
}

/// One U factor of a stacked V product: its rank, where its slice starts, the matrix
pub(crate) struct Part {
    u: Mat,
    r: usize,
    at: usize,
}

/// A low-rank layer
pub(crate) struct Layer {
    ln1: DevBuf,
    ln2: DevBuf,
    qn: DevBuf,
    kn: DevBuf,
    /// [rq + rk + rv, hidden]: the q, k, v V factors stacked; their U factors
    qkv_v: Mat,
    qkv: [Part; 3],
    o_v: Mat,
    o: Part,
    /// [rg + ru, hidden], gate's and up's
    gu_v: Mat,
    gu: [Part; 2],
    down_v: Mat,
    down: Part,
}

/// A low-rank Qwen3 decoder (its sizes read from its tensors)
pub struct Lm {
    layers: Vec<Layer>,
    norm: DevBuf,
    pub hidden: usize,
    heads: usize,
    kv: usize,
    ffn: usize,
    inv_freq: DevBuf,
    /// the widest stacked V product (floats a row) and the widest padded U input
    rmax: usize,
    kmax: usize,
}

/// One decoder's cache and work buffers for up to `rows` rows a pass and `t` positions
pub struct Cache {
    t: usize,
    rows: usize,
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
    /// a stacked V product's rows [rows, rmax] (+ a zeroed tail the last U reads past its slice into)
    r: DevBuf,
    /// one slice of it, copied out for a wide pass [rows, kmax] (its padding zero)
    rs: DevBuf,
    part: DevBuf,
    pub out: DevBuf,
}

impl Lm {
    fn load(ops: &Ops, f: &Shards, p: &str) -> Result<Lm> {
        let mut layers = Vec::new();
        for l in 0.. {
            let n = |s: &str| format!("{p}.{l}.{s}");
            if f.find(&n("ln1")).is_err() {
                break;
            }
            let v = |names: &[&str]| -> Result<Mat> {
                let parts: Vec<(String, usize)> = names.iter().map(|s| Ok((n(&format!("{s}.V")), shape2(f, &n(&format!("{s}.V")))?.0))).collect::<Result<_>>()?;
                let refs: Vec<(&str, usize, usize)> = parts.iter().map(|(name, r)| (name.as_str(), 0, *r)).collect();
                f.mat(ops, &refs, false)
            };
            let parts = |names: &[&str]| -> Result<Vec<Part>> {
                let mut at = 0;
                names.iter().map(|s| {
                    let (u, r) = u_factor(ops, f, &n(&format!("{s}.U")))?;
                    let p = Part { u, r, at };
                    at += r;
                    Ok(p)
                }).collect()
            };
            let mut qkv = parts(&["q", "k", "v"])?.into_iter();
            let mut gu = parts(&["gate", "up"])?.into_iter();
            let (Some(q), Some(k), Some(vv), Some(g), Some(u)) = (qkv.next(), qkv.next(), qkv.next(), gu.next(), gu.next()) else {
                return Err(Error(format!("{p}.{l}: its projections")));
            };
            layers.push(Layer {
                ln1: f.dev_f32(ops, &n("ln1"))?,
                ln2: f.dev_f32(ops, &n("ln2"))?,
                qn: f.dev_f32(ops, &n("qn"))?,
                kn: f.dev_f32(ops, &n("kn"))?,
                qkv_v: v(&["q", "k", "v"])?,
                qkv: [q, k, vv],
                o_v: v(&["o"])?,
                o: parts(&["o"])?.remove(0),
                gu_v: v(&["gate", "up"])?,
                gu: [g, u],
                down_v: v(&["down"])?,
                down: parts(&["down"])?.remove(0),
            });
        }
        let Some(first) = layers.first() else { return Err(Error(format!("no {p}.N layers in the checkpoint"))) };
        let hidden = first.o.u.n;
        let (heads, kv, ffn) = (first.qkv[0].u.n / HEAD, first.qkv[1].u.n / HEAD, first.gu[0].u.n);
        if first.qkv[2].u.n != kv * HEAD || first.qkv_v.k != hidden || heads == 0 || kv == 0 || heads % kv != 0 {
            return Err(Error(format!("{p}: unexpected shapes (hidden {hidden}, {heads} / {kv} heads)")));
        }
        let rmax = layers.iter().flat_map(|l| [l.qkv_v.n, l.gu_v.n, l.o_v.n, l.down_v.n]).max().unwrap_or(0);
        let kmax = layers.iter().flat_map(|l| l.qkv.iter().chain(&l.gu).chain([&l.o, &l.down])).map(|p| p.u.k).max().unwrap_or(0);
        let inv: Vec<f32> = (0..HEAD / 2).map(|i| 1.0 / THETA.powf((2 * i) as f32 / HEAD as f32)).collect();
        Ok(Lm { norm: f.dev_f32(ops, &format!("{p}.norm"))?, layers, hidden, heads, kv, ffn, inv_freq: DevBuf::from_f32(&ops.gpu, &inv)?, rmax, kmax })
    }

    fn qkv_width(&self) -> usize {
        (self.heads + 2 * self.kv) * HEAD
    }

    pub fn cache(&self, ops: &Ops, rows: usize, t: usize) -> Result<Cache> {
        let g = &ops.gpu;
        let kv = || -> Result<Vec<DevBuf>> { (0..self.layers.len()).map(|_| DevBuf::new(g, self.kv * t * HEAD * 2)).collect() };
        let r = rows.max(2);
        let widest = self.hidden.max(self.heads * HEAD).max(2 * self.ffn).max(self.kmax);
        // the r buffer's tail: what a U reads past the last slice (zero)
        let zeros = |n: usize| DevBuf::from_f32(g, &vec![0f32; n]);
        Ok(Cache {
            t,
            rows: r,
            k: kv()?,
            v: kv()?,
            x: DevBuf::f32(g, r * self.hidden)?,
            hb: DevBuf::f32(g, r * self.hidden)?,
            qkv: DevBuf::f32(g, r * self.qkv_width())?,
            att: DevBuf::f32(g, r * self.heads * HEAD)?,
            gu: DevBuf::f32(g, r * 2 * self.ffn)?,
            act: DevBuf::f32(g, r * self.ffn)?,
            tmp: DevBuf::f32(g, r * widest)?,
            xh: DevBuf::new(g, r * widest * 2)?,
            r: zeros(r * self.rmax + self.kmax)?,
            rs: zeros(r * self.kmax)?,
            part: DevBuf::f32(g, ops.attn_scratch(1, 1, self.heads, HEAD, t.saturating_sub(1)).max(ops.attn_scratch(1, r, self.heads, HEAD, 0)).max(1))?,
            out: DevBuf::f32(g, r * self.hidden)?,
        })
    }

    /// The V product of `n` rows of `x` into c.r [n, m.n]
    fn v(&self, ops: &Ops, nsd: &Nsd, c: &Cache, m: &Mat, x: *const f32, n: usize) -> Result<()> {
        m.apply(ops, nsd, x, n, Some(&c.xh), None, nul(), c.r.fp())
    }

    /// A U factor over its slice of c.r (rows `width` floats apart) into `out` (rows `ldo` apart, from column `col`),
    /// added to what is there with `acc`
    #[allow(clippy::too_many_arguments)]
    fn u(&self, ops: &Ops, nsd: &Nsd, c: &Cache, p: &Part, width: usize, n: usize, out: &DevBuf, col: usize, ldo: usize, acc: bool) -> Result<()> {
        if n == 1 {
            // one row: the slice is where it lies (the zero columns of U read past it)
            return ops.gemv(fp(&c.r, p.at), 1, p.u.k, &p.u, nul(), fp(out, col), ldo, acc);
        }
        // more: the slice copied into rows of their own (their padding stays zero)
        c.rs.copy_2d(0, p.u.k * 4, &c.r, p.at * 4, width * 4, p.r * 4, n)?;
        if n <= 8 {
            return ops.gemv(c.rs.fp(), n, p.u.k, &p.u, nul(), fp(out, col), ldo, acc);
        }
        p.u.apply(ops, nsd, c.rs.fp(), n, Some(&c.xh), None, nul(), c.tmp.fp())?;
        if acc {
            if col != 0 || ldo != p.u.n {
                return Err(Error("an added U product into part of a row".into()));
            }
            return ops.add(fp(out, 0), c.tmp.fp(), n * p.u.n);
        }
        out.copy_2d(col * 4, ldo * 4, &c.tmp, 0, p.u.n * 4, p.u.n * 4, n)
    }

    /// `n` new positions (c.x, from position p0) through every layer; the normed output in c.out
    pub fn pass(&self, ops: &Ops, nsd: &Nsd, c: &Cache, n: usize, p0: usize) -> Result<()> {
        if p0 + n > c.t || n > c.rows {
            return Err(Error(format!("the cache holds {} positions and {} rows, not {} and {n}", c.t, c.rows, p0 + n)));
        }
        let (h, w, q) = (self.hidden, self.qkv_width(), self.heads * HEAD);
        for (li, l) in self.layers.iter().enumerate() {
            nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, l.ln1.ptr(), EPS, none(), none(), none(), c.hb.ptr(), Dt::F32)?;
            self.v(ops, nsd, c, &l.qkv_v, c.hb.fp(), n)?;
            let mut col = 0;
            for p in &l.qkv {
                self.u(ops, nsd, c, p, l.qkv_v.n, n, &c.qkv, col, w, false)?;
                col += p.u.n;
            }
            ops.qk_norm_rope(c.qkv.fp(), w, n, n, self.heads, &l.qn, EPS, &self.inv_freq, p0)?;
            ops.qk_norm_rope(fp(&c.qkv, q), w, n, n, self.kv, &l.kn, EPS, &self.inv_freq, p0)?;
            ops.kv_store(fp(&c.qkv, q), fp(&c.qkv, q + self.kv * HEAD), w, 1, n, self.kv, HEAD, c.t, p0, &c.k[li], &c.v[li])?;
            ops.attn(c.qkv.fp(), w, &c.k[li], &c.v[li], 1, n, self.heads, self.kv, HEAD, c.t, p0, c.att.fp(), c.part.fp())?;
            self.v(ops, nsd, c, &l.o_v, c.att.fp(), n)?;
            self.u(ops, nsd, c, &l.o, l.o_v.n, n, &c.x, 0, h, true)?;
            nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, l.ln2.ptr(), EPS, none(), none(), none(), c.hb.ptr(), Dt::F32)?;
            self.v(ops, nsd, c, &l.gu_v, c.hb.fp(), n)?;
            self.u(ops, nsd, c, &l.gu[0], l.gu_v.n, n, &c.gu, 0, 2 * self.ffn, false)?;
            self.u(ops, nsd, c, &l.gu[1], l.gu_v.n, n, &c.gu, self.ffn, 2 * self.ffn, false)?;
            nsd.swiglu(c.gu.ptr(), Dt::F32, n, self.ffn, c.act.ptr(), Dt::F32)?;
            self.v(ops, nsd, c, &l.down_v, c.act.fp(), n)?;
            self.u(ops, nsd, c, &l.down, l.down_v.n, n, &c.x, 0, h, true)?;
        }
        nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, self.norm.ptr(), EPS, none(), none(), none(), c.out.ptr(), Dt::F32)
    }

    /// Bytes of its weights on the card
    fn bytes(&self) -> usize {
        self.layers.iter().map(|l| {
            [&l.qkv_v, &l.o_v, &l.gu_v, &l.down_v].iter().map(|m| m.bytes()).sum::<usize>()
                + l.qkv.iter().chain(&l.gu).chain([&l.o, &l.down]).map(|p| p.u.bytes()).sum::<usize>()
        }).sum()
    }
}

/// A low-rank head (pred_head.N): V [r, in], U [out, r] padded
pub(crate) struct Head {
    v: Mat,
    u: Mat,
}

/// The whole model on the card
pub struct Model {
    pub lm: Lm,
    pub pred: Lm,
    /// half [codec vocab + 15 x predictor vocab, hidden]: codec_emb.W, then the residual codebooks' tables
    table: DevBuf,
    pub vocab: usize,
    pub pvocab: usize,
    pub groups: usize,
    head: Mat,
    proj: Mat,
    proj_b: DevBuf,
    heads: Vec<Head>,
    /// text_emb.B as a matrix [hidden, 256] (its transpose), fc1 / fc2 with their biases
    text_b: Mat,
    fc1: Mat,
    fc1_b: DevBuf,
    fc2: Mat,
    fc2_b: DevBuf,
    /// text_emb.A's width
    pub text_rank: usize,
    pub bytes: usize,
}

/// A generation's caches and the hidden state each frame starts from
pub struct Session {
    pub lm: Cache,
    pred: Cache,
    pub(crate) last: DevBuf,
    pub(crate) logits: DevBuf,
    /// a residual code's embedding row, and the predictor's head's rank
    e: DevBuf,
    hr: DevBuf,
    /// [rows, 256] / [rows, hidden] work for the text projection
    ta: DevBuf,
    th: DevBuf,
    tp: DevBuf,
    rows: usize,
}

/// A transposed copy [c, r] of a row-major [r, c]
fn transpose(v: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut t = vec![0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            t[j * r + i] = v[i * c + j];
        }
    }
    t
}

impl Model {
    pub fn load(ops: &Ops, nsd: &Nsd, f: &Shards, groups: usize, log: &mut dyn FnMut(String)) -> Result<Model> {
        let t0 = std::time::Instant::now();
        let lm = Lm::load(ops, f, "talker")?;
        let pred = Lm::load(ops, f, "predictor")?;
        log(format!("talker: {} low-rank layers of {} ({} / {} heads, {} SwiGLU), predictor {} of {} in {:.1} s", lm.layers.len(), lm.hidden, lm.heads, lm.kv,
                    lm.ffn, pred.layers.len(), pred.hidden, t0.elapsed().as_secs_f64()));
        let (vocab, h) = shape2(f, "codec_emb.W")?;
        if h != lm.hidden {
            return Err(Error(format!("codec_emb.W is {h} wide, the talker {}", lm.hidden)));
        }
        let (pvocab, _) = shape2(f, "pred_emb.0.A")?;
        // the combined table: codec_emb.W, then each pred_emb's A . B (made on the card in float32, kept half)
        let table = DevBuf::new(&ops.gpu, (vocab + (groups - 1) * pvocab) * h * 2)?;
        let ce = f.mat1(ops, "codec_emb.W", false)?;
        table.copy_within(0, &ce.w, 0, vocab * h * 2)?;
        drop(ce);
        let wide = DevBuf::f32(&ops.gpu, pvocab * h)?;
        for g in 0..groups - 1 {
            let (a, b) = (format!("pred_emb.{g}.A"), format!("pred_emb.{g}.B"));
            let (n, r) = shape2(f, &a)?;
            let (r2, hh) = shape2(f, &b)?;
            if n != pvocab || r2 != r || hh != h {
                return Err(Error(format!("{a} / {b}: {n} x {r} . {r2} x {hh}")));
            }
            let am = mat_host(ops, &f.f32(&a)?, n, r, r)?;
            let bt = mat_host(ops, &transpose(&f.f32(&b)?, r, h), h, r, r)?;
            nsd.linear(am.w.ptr(), Dt::F16, n, r, bt.w.ptr(), h, nul(), wide.ptr(), Dt::F32)?;
            ops.to_half(wide.fp(), table.ptr().wrapping_byte_add((vocab + g * pvocab) * h * 2), n * h)?;
            ops.gpu.sync()?;
        }
        drop(wide);
        let heads = (0..groups - 1).map(|g| -> Result<Head> {
            Ok(Head { v: f.mat1(ops, &format!("pred_head.{g}.V"), false)?, u: u_factor(ops, f, &format!("pred_head.{g}.U"))?.0 })
        }).collect::<Result<Vec<_>>>()?;
        let (tv, tr) = shape2(f, "text_emb.A")?;
        let (tr2, th) = shape2(f, "text_emb.B")?;
        if tr2 != tr || tv < 151_936 {
            return Err(Error(format!("text_emb: A {tv} x {tr}, B {tr2} x {th}")));
        }
        let text_b = mat_host(ops, &transpose(&f.f32("text_emb.B")?, tr, th), th, tr, up(tr))?;
        let mut m = Model {
            head: f.mat1(ops, "codec_head.W", false)?,
            proj: f.mat1(ops, "pred_proj.W", false)?,
            proj_b: f.dev_f32(ops, "pred_proj.b")?,
            fc1: f.mat1(ops, "fc1.W", false)?,
            fc1_b: f.dev_f32(ops, "fc1.b")?,
            fc2: f.mat1(ops, "fc2.W", false)?,
            fc2_b: f.dev_f32(ops, "fc2.b")?,
            text_b,
            text_rank: tr,
            heads,
            table,
            vocab,
            pvocab,
            groups,
            bytes: 0,
            lm,
            pred,
        };
        if m.text_b.n != m.fc1.k || m.fc2.n != h || m.head.n != vocab || m.proj.k != h || m.proj.n != m.pred.hidden {
            return Err(Error("the text projection, codec head or predictor projection does not fit the talker".into()));
        }
        m.bytes = m.lm.bytes() + m.pred.bytes() + m.table.len + [&m.head, &m.proj, &m.text_b, &m.fc1, &m.fc2].iter().map(|x| x.bytes()).sum::<usize>()
            + m.heads.iter().map(|x| x.v.bytes() + x.u.bytes()).sum::<usize>();
        ops.gpu.sync()?;
        log(format!("libra: {:.0} MiB of weights on the card in {:.1} s", m.bytes as f64 / (1u64 << 20) as f64, t0.elapsed().as_secs_f64()));
        Ok(m)
    }

    /// Caches for a prompt of `prompt` rows and up to `frames` frames
    pub fn session(&self, ops: &Ops, prompt: usize, frames: usize) -> Result<Session> {
        let g = &ops.gpu;
        let h = self.lm.hidden;
        let rows = prompt.max(2);
        let hr = self.heads.iter().map(|x| x.u.k).max().unwrap_or(0);
        Ok(Session {
            lm: self.lm.cache(ops, prompt, prompt + frames + 2)?,
            pred: self.pred.cache(ops, 2, self.groups + 1)?,
            last: DevBuf::f32(g, h)?,
            logits: DevBuf::f32(g, self.vocab.max(self.pvocab))?,
            e: DevBuf::f32(g, h)?,
            hr: DevBuf::from_f32(g, &vec![0f32; hr.max(1)])?,
            ta: DevBuf::from_f32(g, &vec![0f32; rows * self.text_b.k])?,
            th: DevBuf::f32(g, rows * h)?,
            tp: DevBuf::f32(g, rows * h)?,
            rows,
        })
    }

    /// Token ids through the text embedding and projection (`fc2(silu(fc1(A[id] . B)))`): [n, hidden] on the host,
    /// A's rows read from the file
    pub fn text(&self, ops: &Ops, nsd: &Nsd, s: &Session, f: &Shards, ids: &[u32]) -> Result<Vec<f32>> {
        let (r, kp, h) = (self.text_rank, self.text_b.k, self.lm.hidden);
        let mut out = Vec::with_capacity(ids.len() * h);
        for part in ids.chunks(s.rows) {
            let n = part.len();
            let mut a = vec![0f32; n * kp];
            for (i, id) in part.iter().enumerate() {
                a[i * kp..i * kp + r].copy_from_slice(&f.rows_f32("text_emb.A", *id as usize, *id as usize + 1)?);
            }
            s.ta.write(0, &bytes(&a))?;
            self.text_b.apply(ops, nsd, s.ta.fp(), n, Some(&s.lm.xh), None, nul(), s.th.fp())?;
            self.fc1.apply(ops, nsd, s.th.fp(), n, Some(&s.lm.xh), None, self.fc1_b.ptr(), s.tp.fp())?;
            ops.silu(s.tp.fp(), n * self.fc1.n)?;
            self.fc2.apply(ops, nsd, s.tp.fp(), n, Some(&s.lm.xh), None, self.fc2_b.ptr(), s.th.fp())?;
            out.extend_from_slice(&s.th.to_f32()?[..n * h]);
        }
        Ok(out)
    }

    /// Rows of the combined codec table (see `index`) summed into `out` [hidden] (the kernel sums 8 at a time)
    fn sum_into(&self, ops: &Ops, s: &Session, idx: &[i32], out: *mut f32) -> Result<()> {
        let h = self.lm.hidden;
        for (i, part) in idx.chunks(8).enumerate() {
            if i == 0 {
                ops.embed(&self.table, h, part, 1.0, out, h, 1)?;
            } else {
                ops.embed(&self.table, h, part, 1.0, s.e.fp(), h, 1)?;
                ops.add(out, s.e.fp(), h)?;
            }
        }
        Ok(())
    }

    /// The same, read back: one [hidden] row on the host
    pub fn codec_sum(&self, ops: &Ops, s: &Session, idx: &[i32]) -> Result<Vec<f32>> {
        self.sum_into(ops, s, idx, s.tp.fp())?;
        Ok(s.tp.to_f32()?[..self.lm.hidden].to_vec())
    }

    /// The combined table's row of codebook `g`'s `code` (g 0: the talker's own)
    pub fn index(&self, g: usize, code: i32) -> i32 {
        if g == 0 { code } else { (self.vocab + (g - 1) * self.pvocab) as i32 + code }
    }

    /// The prompt's rows [L, hidden] through the talker; the last hidden state kept
    pub fn prefill(&self, ops: &Ops, nsd: &Nsd, s: &Session, rows: &[f32]) -> Result<()> {
        let h = self.lm.hidden;
        let l = rows.len() / h;
        s.lm.x.write(0, &bytes(rows))?;
        self.lm.pass(ops, nsd, &s.lm, l, 0)?;
        s.last.copy_within(0, &s.lm.out, (l - 1) * h * 4, h * 4)?;
        ops.gpu.sync()
    }

    /// The first code's logits from the last hidden state, read back
    pub fn logits0(&self, ops: &Ops, s: &Session) -> Result<Vec<f32>> {
        ops.gemv(s.last.fp(), 1, self.lm.hidden, &self.head, nul(), s.logits.fp(), self.head.n, false)?;
        Ok(s.logits.to_f32()?[..self.head.n].to_vec())
    }

    /// The last hidden state, read back
    pub fn hidden(&self, s: &Session) -> Result<Vec<f32>> {
        Ok(s.last.to_f32()?[..self.lm.hidden].to_vec())
    }

    /// The predictor's first pass: [proj(h), proj(codec_emb(c0))] at positions 0 and 1
    pub fn predictor_start(&self, ops: &Ops, nsd: &Nsd, s: &Session, c0: i32) -> Result<()> {
        let (h, ph) = (self.lm.hidden, self.pred.hidden);
        ops.gemv(s.last.fp(), 1, h, &self.proj, self.proj_b.ptr(), s.pred.x.fp(), ph, false)?;
        ops.embed(&self.table, h, &[c0], 1.0, s.e.fp(), h, 1)?;
        ops.gemv(s.e.fp(), 1, h, &self.proj, self.proj_b.ptr(), fp(&s.pred.x, ph), ph, false)?;
        self.pred.pass(ops, nsd, &s.pred, 2, 0)
    }

    /// Code `g`'s logits (1..16) from the predictor's output row `row`, read back
    pub fn predictor_logits(&self, ops: &Ops, s: &Session, g: usize, row: usize) -> Result<Vec<f32>> {
        let ph = self.pred.hidden;
        let hd = &self.heads[g - 1];
        ops.gemv(fp(&s.pred.out, row * ph), 1, ph, &hd.v, nul(), s.hr.fp(), hd.v.n, false)?;
        ops.gemv(s.hr.fp(), 1, hd.u.k, &hd.u, nul(), s.logits.fp(), hd.u.n, false)?;
        Ok(s.logits.to_f32()?[..hd.u.n].to_vec())
    }

    /// Code `g` (1..15) fed to the predictor at position g + 1
    pub fn predictor_feed(&self, ops: &Ops, nsd: &Nsd, s: &Session, g: usize, code: i32) -> Result<()> {
        let (h, ph) = (self.lm.hidden, self.pred.hidden);
        ops.embed(&self.table, h, &[self.index(g, code)], 1.0, s.e.fp(), h, 1)?;
        ops.gemv(s.e.fp(), 1, h, &self.proj, self.proj_b.ptr(), s.pred.x.fp(), ph, false)?;
        self.pred.pass(ops, nsd, &s.pred, 1, g + 1)
    }

    /// The talker fed a frame (its 16 codes' embeddings summed) plus `text` (a device row [hidden]) at `pos`
    pub fn step(&self, ops: &Ops, nsd: &Nsd, s: &Session, codes: &[i32], text: *const f32, pos: usize) -> Result<()> {
        let h = self.lm.hidden;
        let idx: Vec<i32> = codes.iter().enumerate().map(|(g, c)| self.index(g, *c)).collect();
        self.sum_into(ops, s, &idx, s.lm.x.fp())?;
        ops.add(s.lm.x.fp(), text, h)?;
        self.lm.pass(ops, nsd, &s.lm, 1, pos)?;
        s.last.copy_within(0, &s.lm.out, 0, h * 4)
    }
}
