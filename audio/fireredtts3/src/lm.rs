//! Qwen3's decoder (the transformers' Qwen3Model: RMS norms, grouped attention of head 128 with a per-head norm on
//! the queries and keys, rotary positions in halves, SwiGLU). Three uses:
//!
//! - the backbone (28 layers of 2,048): causal over the prompt, then a row a patch against its caches (`pass`);
//! - RedAE's encoder and decoder (18 layers of 896 each): causal over a sliding window of 64 rows, no caches (`local`);
//! - the encoder's downsample (4 layers): causal over a group of 3 rows (`local`, no window).
//!
//! The matrices are half on the GPU (the checkpoint's float32 converted at load), the activations float32.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::ops::{fp, nul, Kern, Mat, Ops, Shards, GEMV_ACC, GEMV_NORM, GEMV_SWIGLU};

const HEAD: usize = 128;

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
    pub hidden: usize,
    pub heads: usize,
    pub kv: usize,
    ffn: usize,
    eps: f32,
    /// the rotary frequencies theta^(-2i / 128)
    rope: DevBuf,
}

/// Work buffers for up to `rows` rows a pass; the backbone's caches for `t` positions
pub struct Cache {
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
    rows: usize,
}

impl Lm {
    /// The decoder under `p` (`<p>layers.N.`, `<p>norm.weight`): rotary base `theta`, norm epsilon `eps`
    pub fn load(ops: &Ops, f: &Shards, p: &str, eps: f32, theta: f32) -> Result<Lm> {
        let mut layers = Vec::new();
        for l in 0.. {
            let pre = format!("{p}layers.{l}.");
            if f.find(&format!("{pre}input_layernorm.weight")).is_err() {
                break;
            }
            let n = |s: &str| format!("{pre}{s}.weight");
            let (q, k) = (f.shape(&n("self_attn.q_proj"))?[0], f.shape(&n("self_attn.k_proj"))?[0]);
            let ffn = f.shape(&n("mlp.gate_proj"))?[0];
            layers.push(Layer {
                in_norm: f.dev_f32(ops, &n("input_layernorm"))?,
                post_norm: f.dev_f32(ops, &n("post_attention_layernorm"))?,
                q_norm: f.dev_f32(ops, &n("self_attn.q_norm"))?,
                k_norm: f.dev_f32(ops, &n("self_attn.k_norm"))?,
                qkv: f.mat(ops, &[(&n("self_attn.q_proj"), 0, q), (&n("self_attn.k_proj"), 0, k), (&n("self_attn.v_proj"), 0, k)], false)?,
                o: f.mat1(ops, &n("self_attn.o_proj"), false)?,
                gu: f.mat(ops, &[(&n("mlp.gate_proj"), 0, ffn), (&n("mlp.up_proj"), 0, ffn)], false)?,
                down: f.mat1(ops, &n("mlp.down_proj"), false)?,
            });
        }
        let Some(first) = layers.first() else { return Err(Error(format!("no {p}layers in the checkpoint"))) };
        let (hidden, q) = (first.o.n, first.o.k);
        let (heads, kv, ffn) = (q / HEAD, (first.qkv.n - q) / 2 / HEAD, first.gu.n / 2);
        let inv: Vec<f32> = (0..HEAD / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / HEAD as f32)).collect();
        Ok(Lm { norm: f.dev_f32(ops, &format!("{p}norm.weight"))?, layers, hidden, heads, kv, ffn, eps, rope: DevBuf::from_f32(&ops.gpu, &inv)? })
    }

    fn qkv_width(&self) -> usize {
        (self.heads + 2 * self.kv) * HEAD
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// Buffers for `rows` rows a pass, and caches of `t` positions (0: none)
    pub fn cache(&self, ops: &Ops, rows: usize, t: usize) -> Result<Cache> {
        let g = &ops.gpu;
        let kv = || -> Result<Vec<DevBuf>> {
            if t == 0 {
                return Ok(Vec::new());
            }
            (0..self.layers.len()).map(|_| DevBuf::new(g, self.kv * t * HEAD * 2)).collect()
        };
        let (r, w) = (rows.max(2), self.qkv_width());
        let widest = self.hidden.max(self.heads * HEAD).max(2 * self.ffn).max(self.ffn);
        Ok(Cache {
            t,
            k: kv()?,
            v: kv()?,
            x: DevBuf::f32(g, r * self.hidden)?,
            hb: DevBuf::f32(g, r * self.hidden)?,
            qkv: DevBuf::f32(g, r * w)?,
            att: DevBuf::f32(g, r * self.heads * HEAD)?,
            gu: DevBuf::f32(g, r * 2 * self.ffn)?,
            act: DevBuf::f32(g, r * self.ffn)?,
            tmp: DevBuf::f32(g, r * self.hidden)?,
            xh: DevBuf::new(g, r * widest * 2)?,
            // a one-row decode at the cache's end splits the keys and needs scratch; a wide pass takes none
            part: DevBuf::f32(g, if t > 0 { ops.attn_scratch(1, 1, self.heads, HEAD, t - 1).max(ops.attn_scratch(1, r, self.heads, HEAD, 0)).max(1) } else { 1 })?,
            out: DevBuf::f32(g, r * self.hidden)?,
            rows: r,
        })
    }

    /// x [r, k] . W^T added into c.x
    fn residual(&self, ops: &Ops, nsd: &Nsd, c: &Cache, m: &Mat, x: *const f32, r: usize) -> Result<()> {
        if r <= 8 {
            return ops.gemv(x, r, m.k, m, nul(), c.x.fp(), m.n, true);
        }
        m.apply(ops, nsd, x, r, Some(&c.xh), None, nul(), c.tmp.fp())?;
        ops.add(c.x.fp(), c.tmp.fp(), r * m.n)
    }

    /// The layers over c.x: causal against the caches from position p0 (`group` 0), or within groups of `group` rows
    /// over the last `window` of them; the normed output in c.out
    #[allow(clippy::too_many_arguments)]
    fn run(&self, ops: &Ops, nsd: &Nsd, c: &Cache, n: usize, p0: usize, group: usize, window: usize) -> Result<()> {
        if n > c.rows {
            return Err(Error(format!("{n} rows; the buffers take {}", c.rows)));
        }
        if group == 0 && p0 + n > c.t {
            return Err(Error(format!("the cache holds {} positions, not {}", c.t, p0 + n)));
        }
        let (h, w, q) = (self.hidden, self.qkv_width(), self.heads * HEAD);
        let s = if group == 0 { n } else { group };
        let p = if group == 0 { p0 } else { 0 };
        for (li, l) in self.layers.iter().enumerate() {
            nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, l.in_norm.ptr(), self.eps, none(), none(), none(), c.hb.ptr(), Dt::F32)?;
            l.qkv.apply(ops, nsd, c.hb.fp(), n, Some(&c.xh), None, nul(), c.qkv.fp())?;
            ops.qk_rope(c.qkv.fp(), w, n, s, self.heads, HEAD, Some(&l.q_norm), self.eps, Some(&self.rope), p)?;
            ops.qk_rope(fp(&c.qkv, q), w, n, s, self.kv, HEAD, Some(&l.k_norm), self.eps, Some(&self.rope), p)?;
            if group == 0 {
                ops.kv_store(fp(&c.qkv, q), fp(&c.qkv, q + self.kv * HEAD), w, 1, n, self.kv, HEAD, c.t, p0, &c.k[li], &c.v[li])?;
                ops.attn(c.qkv.fp(), w, &c.k[li], &c.v[li], 1, n, self.heads, self.kv, HEAD, c.t, p0, c.att.fp(), c.part.fp())?;
            } else {
                ops.wattn(c.qkv.fp(), fp(&c.qkv, q), fp(&c.qkv, q + self.kv * HEAD), n.checked_div(group).unwrap_or(0), group, self.heads, self.kv, HEAD, w, w, window, c.att.fp())?;
            }
            self.residual(ops, nsd, c, &l.o, c.att.fp(), n)?;
            nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, l.post_norm.ptr(), self.eps, none(), none(), none(), c.hb.ptr(), Dt::F32)?;
            l.gu.apply(ops, nsd, c.hb.fp(), n, Some(&c.xh), None, nul(), c.gu.fp())?;
            nsd.swiglu(c.gu.ptr(), Dt::F32, n, self.ffn, c.act.ptr(), Dt::F32)?;
            self.residual(ops, nsd, c, &l.down, c.act.fp(), n)?;
        }
        nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, self.norm.ptr(), self.eps, none(), none(), none(), c.out.ptr(), Dt::F32)
    }

    /// A floats' scratch the silo's attention needs, and the keys' counters (Hkv ints)
    pub fn step_scratch(&self, kern: &Kern) -> (usize, usize) {
        (kern.attn_scratch(self.heads), self.kv * 4)
    }

    /// The row c.x (position *pos on the device, which advances by one) through the silo's kernels: five launches a layer;
    /// the normed output in c.out
    pub fn step(&self, nsd: &Nsd, kern: &Kern, c: &Cache, pos: &DevBuf, part: &DevBuf, counters: &DevBuf) -> Result<()> {
        let (h, q) = (self.hidden, self.heads * HEAD);
        for (li, l) in self.layers.iter().enumerate() {
            kern.gemv(c.x.fp(), 1, h, &l.qkv, nul(), c.qkv.fp(), l.qkv.n, GEMV_NORM, Some(&l.in_norm), self.eps)?;
            kern.attn(c.qkv.fp(), self.heads, self.kv, &l.q_norm, &l.k_norm, self.eps, &self.rope, pos, &c.k[li], &c.v[li], c.t, c.att.fp(), part, counters)?;
            kern.gemv(c.att.fp(), 1, q, &l.o, nul(), c.x.fp(), l.o.n, GEMV_ACC, None, 0.0)?;
            kern.gemv(c.x.fp(), 1, h, &l.gu, nul(), c.act.fp(), self.ffn, GEMV_NORM | GEMV_SWIGLU, Some(&l.post_norm), self.eps)?;
            kern.gemv(c.act.fp(), 1, self.ffn, &l.down, nul(), c.x.fp(), l.down.n, GEMV_ACC, None, 0.0)?;
        }
        nsd.rms_norm_mod(c.x.ptr(), Dt::F32, 1, h, self.norm.ptr(), self.eps, none(), none(), none(), c.out.ptr(), Dt::F32)?;
        kern.pos_add(pos, 1)
    }

    /// `n` new positions (c.x) causally from position p0, cached
    pub fn pass(&self, ops: &Ops, nsd: &Nsd, c: &Cache, n: usize, p0: usize) -> Result<()> {
        self.run(ops, nsd, c, n, p0, 0, 0)
    }

    /// `n` rows in groups of `group`, each group on its own, each row causal over the last `window` rows of its group
    /// (0: all of them)
    pub fn local(&self, ops: &Ops, nsd: &Nsd, c: &Cache, n: usize, group: usize, window: usize) -> Result<()> {
        if group == 0 || !n.is_multiple_of(group) {
            return Err(Error(format!("{n} rows in groups of {group}")));
        }
        self.run(ops, nsd, c, n, 0, group, window)
    }
}
