//! The flow transformer (ming's fm/dit.py): blocks of 1,024 (16 heads of 64, RMS norms, GELU(tanh) feed-forward, q / k / v /
//! output biases, rotary positions from x_transformers' table) over a few rows - the aggregator's two (a class row and a
//! latent), the DiT's three (the time and condition row, the previous latent, the one being made) - every row seeing
//! every row of its group.
//!
//! x_transformers rotates the pairs (2i, 2i + 1) of a head; the rotate-half kernel the engine has rotates (i, i + 32). The
//! query and key rows are therefore permuted at load, even features first (a head's features all permuted alike leave its
//! scores as they were), and the same table serves.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::ops::{fp, Lin, Ops, Weights};

pub const HEAD: usize = 64;

pub(crate) struct Block {
    pub(crate) norm1: DevBuf,
    pub(crate) norm2: DevBuf,
    pub(crate) qkv: Lin,
    pub(crate) out: Lin,
    pub(crate) f1: Lin,
    pub(crate) f2: Lin,
}

pub struct Blocks {
    pub(crate) blocks: Vec<Block>,
    pub hidden: usize,
    heads: usize,
    ffn: usize,
    pub(crate) rope: DevBuf,
}

pub struct DCache {
    pub x: DevBuf,
    hb: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    ff: DevBuf,
    tmp: DevBuf,
    xh: DevBuf,
    pub rows: usize,
}

/// A head's features, even ones first: `w` [heads * HEAD, k] rows (or a bias, k = 1) permuted within each head
fn permute_heads(w: &mut [f32], k: usize, heads: usize) {
    let src = w.to_vec();
    for h in 0..heads {
        for j in 0..HEAD {
            let old = if j < HEAD / 2 { 2 * j } else { 2 * (j - HEAD / 2) + 1 };
            let (d, s) = ((h * HEAD + j) * k, (h * HEAD + old) * k);
            w[d..d + k].copy_from_slice(&src[s..s + k]);
        }
    }
}

impl Blocks {
    /// The blocks under `p` (`<p>blocks.N.`), their rotary table `<p>rotary_embed.inv_freq`
    pub fn load(ops: &Ops, w: &Weights, p: &str, heads: usize) -> Result<Blocks> {
        let mut blocks = Vec::new();
        for l in 0.. {
            let pre = format!("{p}blocks.{l}.");
            if !w.has(&format!("{pre}norm1.weight")) {
                break;
            }
            let n = |s: &str| format!("{pre}{s}");
            let hidden = w.shape(&n("norm1.weight"))?[0];
            let mut wq = w.f32(&n("attn.to_q.weight"))?;
            let mut wk = w.f32(&n("attn.to_k.weight"))?;
            let mut bq = w.f32(&n("attn.to_q.bias"))?;
            let mut bk = w.f32(&n("attn.to_k.bias"))?;
            permute_heads(&mut wq, hidden, heads);
            permute_heads(&mut wk, hidden, heads);
            permute_heads(&mut bq, 1, heads);
            permute_heads(&mut bk, 1, heads);
            let wv = w.f32(&n("attn.to_v.weight"))?;
            let bv = w.f32(&n("attn.to_v.bias"))?;
            let (qkv_w, qkv_b): (Vec<f32>, Vec<f32>) = ([wq, wk, wv].concat(), [bq, bk, bv].concat());
            blocks.push(Block {
                norm1: w.dev_f32(ops, &n("norm1.weight"))?,
                norm2: w.dev_f32(ops, &n("norm2.weight"))?,
                qkv: Lin::from_host(ops, &qkv_w, 3 * hidden, hidden, Some(&qkv_b))?,
                out: w.lin(ops, &n("attn.to_out.0"), true)?,
                f1: w.lin(ops, &n("mlp.ff.0.0"), true)?,
                f2: w.lin(ops, &n("mlp.ff.2"), true)?,
            });
        }
        let Some(first) = blocks.first() else { return Err(Error(format!("no {p}blocks in the checkpoint"))) };
        let (hidden, ffn) = (first.out.n, first.f1.n);
        let rope = w.dev_f32(ops, &format!("{p}rotary_embed.inv_freq"))?;
        Ok(Blocks { blocks, hidden, heads, ffn, rope })
    }

    /// Every block's matrices as int8 (the silo's matrix-engine product; the half copies dropped)
    pub fn quantize(&mut self, ops: &Ops) -> Result<()> {
        for b in &mut self.blocks {
            for l in [&mut b.qkv, &mut b.out, &mut b.f1, &mut b.f2] {
                l.quantize(ops)?;
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.blocks.iter().flat_map(|b| [&b.qkv, &b.out, &b.f1, &b.f2]).map(Lin::bytes).sum()
    }

    pub fn cache(&self, ops: &Ops, rows: usize) -> Result<DCache> {
        let g = &ops.gpu;
        let (r, h) = (rows.max(2), self.hidden);
        Ok(DCache {
            x: DevBuf::f32(g, r * h)?,
            hb: DevBuf::f32(g, r * h)?,
            qkv: DevBuf::f32(g, r * 3 * h)?,
            att: DevBuf::f32(g, r * h)?,
            ff: DevBuf::f32(g, r * self.ffn)?,
            tmp: DevBuf::f32(g, r * self.ffn.max(h))?,
            xh: DevBuf::new(g, r * self.ffn.max(h) * 2)?,
            rows: r,
        })
    }

    /// The blocks over c.x: n rows in groups of `group`, each group on its own; the result in c.x
    pub fn run(&self, ops: &Ops, nsd: &Nsd, c: &DCache, n: usize, group: usize) -> Result<()> {
        if n > c.rows || group == 0 || !n.is_multiple_of(group) {
            return Err(Error(format!("{n} rows in groups of {group}; the buffers take {}", c.rows)));
        }
        let h = self.hidden;
        for b in &self.blocks {
            nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, b.norm1.ptr(), 1e-6, none(), none(), none(), c.hb.ptr(), Dt::F32)?;
            b.qkv.apply(ops, nsd, c.hb.fp(), n, &c.xh, &c.tmp, c.qkv.fp(), false)?;
            ops.rope(c.qkv.fp(), 3 * h, n, group, self.heads, HEAD, &self.rope, 0)?;
            ops.rope(fp(&c.qkv, h), 3 * h, n, group, self.heads, HEAD, &self.rope, 0)?;
            ops.local_attn(c.qkv.fp(), fp(&c.qkv, h), fp(&c.qkv, 2 * h), n / group, group, self.heads, self.heads, HEAD, 3 * h, 3 * h, c.att.fp())?;
            b.out.apply(ops, nsd, c.att.fp(), n, &c.xh, &c.tmp, c.x.fp(), true)?;
            nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, b.norm2.ptr(), 1e-6, none(), none(), none(), c.hb.ptr(), Dt::F32)?;
            b.f1.apply(ops, nsd, c.hb.fp(), n, &c.xh, &c.tmp, c.ff.fp(), false)?;
            nsd.gelu(c.ff.ptr(), Dt::F32, n * self.ffn, true)?;
            b.f2.apply(ops, nsd, c.ff.fp(), n, &c.xh, &c.tmp, c.x.fp(), true)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heads_are_permuted_even_first() {
        // two heads of 64 features, one value a feature (k = 1): the new feature j is the old 2j (j < 32) or 2(j - 32) + 1
        let mut w: Vec<f32> = (0..128).map(|i| i as f32).collect();
        permute_heads(&mut w, 1, 2);
        assert_eq!(&w[..4], &[0.0, 2.0, 4.0, 6.0]);
        assert_eq!(w[31], 62.0);
        assert_eq!(w[32], 1.0);
        assert_eq!(w[63], 63.0);
        assert_eq!(w[64], 64.0);
        assert_eq!(w[96], 65.0);
    }

    #[test]
    fn rows_are_moved_whole() {
        // a matrix of 64 rows x 2: each row moves with its two values
        let mut w: Vec<f32> = (0..64).flat_map(|i| [i as f32, 100.0 + i as f32]).collect();
        permute_heads(&mut w, 2, 1);
        assert_eq!(&w[2..4], &[2.0, 102.0]);
        assert_eq!(&w[64..66], &[1.0, 101.0]);
    }
}
