//! The language model: Qwen2.5-1.5B's decoder as transformers' Qwen2Model runs it (28 layers of 1,536, RMS norms,
//! grouped attention of 12 query heads over 2 key heads of 128 with biased q / k / v, rotary positions in halves at base
//! 1e6, SwiGLU of 8,960), its last hidden rows normed. The token embeddings stay on the disk (a row a token); the
//! matrices are half on the card, the activations float32 throughout - every product is the decode's (float32 rows
//! against the half matrix, eight rows a pass): the residual stream of a Qwen2 passes half precision's range.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::Dt;

use crate::ops::{nul, Mat, Ops, Pos, Shards, Split};

const HEAD: usize = 128;
const EPS: f32 = 1e-6;

struct Layer {
    in_norm: DevBuf,
    post_norm: DevBuf,
    qkv: Mat,
    qkv_b: DevBuf,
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
    rope: DevBuf,
}

/// Work buffers for up to `rows` rows a pass and the caches of `t` positions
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
    pub out: DevBuf,
    rows: usize,
    /// the silo's split products for a prompt of more than 8 rows (NS_DTS_SPLIT=0: the 8-row products)
    split: Option<Split>,
}

impl Lm {
    pub fn load(ops: &Ops, f: &Shards, p: &str, theta: f32) -> Result<Lm> {
        let mut layers = Vec::new();
        for l in 0.. {
            let pre = format!("{p}layers.{l}.");
            if !f.has(&format!("{pre}input_layernorm.weight")) {
                break;
            }
            let n = |s: &str| format!("{pre}{s}");
            layers.push(Layer {
                in_norm: f.dev_f32(ops, &n("input_layernorm.weight"))?,
                post_norm: f.dev_f32(ops, &n("post_attention_layernorm.weight"))?,
                qkv: f.mat(ops, &[&n("self_attn.q_proj.weight"), &n("self_attn.k_proj.weight"), &n("self_attn.v_proj.weight")])?,
                qkv_b: f.bias_cat(ops, &[&n("self_attn.q_proj.bias"), &n("self_attn.k_proj.bias"), &n("self_attn.v_proj.bias")], &[0, 0, 0])?,
                o: f.mat1(ops, &n("self_attn.o_proj.weight"))?,
                gu: f.mat(ops, &[&n("mlp.gate_proj.weight"), &n("mlp.up_proj.weight")])?,
                down: f.mat1(ops, &n("mlp.down_proj.weight"))?,
            });
        }
        let Some(first) = layers.first() else { return Err(Error(format!("no {p}layers in the checkpoint"))) };
        let (hidden, q) = (first.o.n, first.o.k);
        let (heads, kv, ffn) = (q / HEAD, (first.qkv.n - q) / 2 / HEAD, first.gu.n / 2);
        let inv: Vec<f32> = (0..HEAD / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / HEAD as f32)).collect();
        Ok(Lm { norm: f.dev_f32(ops, &format!("{p}norm.weight"))?, layers, hidden, heads, kv, ffn, rope: DevBuf::from_f32(&ops.gpu, &inv)? })
    }

    fn qkv_width(&self) -> usize {
        (self.heads + 2 * self.kv) * HEAD
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// Bytes of the matrices on the card
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.qkv.bytes() + l.o.bytes() + l.gu.bytes() + l.down.bytes()).sum()
    }

    /// Buffers for `rows` rows a pass and caches of `t` positions
    pub fn cache(&self, ops: &Ops, rows: usize, t: usize) -> Result<Cache> {
        let g = &ops.gpu;
        let kv = || -> Result<Vec<DevBuf>> { (0..self.layers.len()).map(|_| DevBuf::new(g, self.kv * t * HEAD * 4)).collect() };
        let r = rows.max(1);
        Ok(Cache {
            t,
            k: kv()?,
            v: kv()?,
            x: DevBuf::f32(g, r * self.hidden)?,
            hb: DevBuf::f32(g, r * self.hidden)?,
            qkv: DevBuf::f32(g, r * self.qkv_width())?,
            att: DevBuf::f32(g, r * self.heads * HEAD)?,
            gu: DevBuf::f32(g, r * 2 * self.ffn)?,
            act: DevBuf::f32(g, r * self.ffn)?,
            out: DevBuf::f32(g, r * self.hidden)?,
            rows: r,
            split: match ops.kern.is_some() && r > 8 && !std::env::var("NS_DTS_SPLIT").is_ok_and(|v| v == "0") {
                true => Some(Split::new(ops, r, self.ffn.max(self.hidden), 2 * self.ffn)?),
                false => None,
            },
        })
    }

    /// `n` new positions (the rows in c.x) causally from position p0, cached; their normed last hidden rows in c.out
    pub fn pass(&self, ops: &Ops, c: &Cache, n: usize, p0: usize) -> Result<()> {
        self.pass_at(ops, c, n, Pos::Host(p0))
    }

    /// `pass` from a position on the host or in device memory (the silo's: the caller keeps it inside the cache)
    pub fn pass_at(&self, ops: &Ops, c: &Cache, n: usize, pos: Pos) -> Result<()> {
        if n > c.rows {
            return Err(Error(format!("{n} rows; the buffers take {}", c.rows)));
        }
        if let Pos::Host(p0) = pos {
            if p0 + n > c.t {
                return Err(Error(format!("the cache holds {} positions, not {}", c.t, p0 + n)));
            }
        }
        let (h, w) = (self.hidden, self.qkv_width());
        // a prompt's products: the silo's split half GEMMs (the matrix read once for all the rows), else 8 rows a pass
        let prod = |m: &Mat, x: *const f32, bias: *const std::ffi::c_void, out: *mut f32, acc: bool| -> Result<()> {
            match (&c.split, &ops.kern) {
                (Some(sp), Some(k)) if n > 8 => k.product_split(x, n, m, bias, out, acc, sp),
                _ => m.apply_f32(ops, x, n, bias, out, acc),
            }
        };
        for (li, l) in self.layers.iter().enumerate() {
            ops.rms(c.x.fp(), n, h, &l.in_norm, EPS, c.hb.fp())?;
            prod(&l.qkv, c.hb.fp(), l.qkv_b.ptr(), c.qkv.fp(), false)?;
            ops.rope_attend(c.qkv.fp(), w, 1, n, self.heads, self.kv, HEAD, None, 0.0, &self.rope, pos, &c.k[li], &c.v[li], c.t, true, true, c.att.fp(), None)?;
            prod(&l.o, c.att.fp(), nul(), c.x.fp(), true)?;
            ops.rms(c.x.fp(), n, h, &l.post_norm, EPS, c.hb.fp())?;
            prod(&l.gu, c.hb.fp(), nul(), c.gu.fp(), false)?;
            ops.nsd.swiglu(c.gu.ptr(), Dt::F32, n, self.ffn, c.act.ptr(), Dt::F32)?;
            prod(&l.down, c.act.fp(), nul(), c.x.fp(), true)?;
        }
        ops.rms(c.x.fp(), n, h, &self.norm, EPS, c.out.fp())
    }
}
