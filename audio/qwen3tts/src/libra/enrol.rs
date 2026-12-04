//! Libra-TTS enrolment on the GPU: a saved voice's row (the codec_emb row in the prompt's voice slot) fitted through
//! the frozen model, as reference/libratts/enroll.py does it in PyTorch on the CPU - here in float32 on the card, the
//! backward pass written out (only the activations' gradients: the weights stay frozen, only the row moves).
//!
//! ```text
//!   each clip: its transcript's prompt (the voice slot left empty) and its recording's 12 Hz codes (the codec's
//!   encoder), teacher-forced: rows [prompt + row in the slot; every frame's 16 embeddings summed + tts_pad]
//!   -> the talker (14 low-rank layers, causal) -> its norm -> codec_head on rows P-1.. : the cross-entropy of each
//!      frame's first code and of the end (ce0)
//!   -> 64 frames drawn (all, to report): [proj(h), proj(the frame's codes 0..14)] through the predictor (5 layers,
//!      16 positions a frame) -> the 15 heads: the residual codes' cross-entropy (ce_res)
//!   loss = ce0 + residual x ce_res; its gradient back through both to the voice slot's row; Adam on the row
//! ```
//!
//! The math is written once over [`Dev`]: [`GpuDev`] runs it on the silo's kernels (kernels/audio/qwen3tts/silo/lts.h:
//! oneMKL's float32 products, plain kernels for the norms, rotary positions, attention, SwiGLU, cross-entropy),
//! [`CpuDev`] on the host in plain Rust - what the unit tests check the gradient of by finite differences on a tiny
//! random model, and what `--check-kernels` compares the GPU with.
#![allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref, clippy::needless_range_loop)]

use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::ffi::c_int;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use serde_json::{json, Value};

use super::{Config, Layout, VOICE_SLOT};
use crate::ffi;
use crate::ops::Shards;

const HD: usize = 128;
const EPS: f32 = 1e-6;
const THETA: f32 = 1_000_000.0;
/// frames of a clip a step's residual term reads (enroll.py's), and the predictor's rows a pass when reporting
const SUB: usize = 64;

type Pc = *const f32;
type Pm = *mut f32;

/// The operations the fit is written in: row-major float32 on raw pointers into the device's memory (integers - code
/// targets, row indices - as their bits in a float buffer)
pub trait Dev {
    type Buf;
    /// `n` floats, zeroed
    fn alloc(&self, n: usize) -> Result<Self::Buf>;
    fn p(&self, b: &Self::Buf) -> Pm;
    fn put(&self, b: &Self::Buf, at: usize, v: &[f32]) -> Result<()>;
    fn put_i32(&self, b: &Self::Buf, at: usize, v: &[i32]) -> Result<()>;
    fn get(&self, b: &Self::Buf, at: usize, n: usize) -> Result<Vec<f32>>;
    /// C = alpha op(A) op(B) + beta C
    fn gemm(&self, ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: Pc, lda: usize, b: Pc, ldb: usize, beta: f32, c: Pm, ldc: usize)
            -> Result<()>;
    fn rms(&self, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, eps: f32, y: Pm, ldy: usize, rstd: Pm) -> Result<()>;
    fn rms_bwd(&self, dy: Pc, ldy: usize, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, rstd: Pc, dx: Pm, ldd: usize, acc: bool) -> Result<()>;
    fn qk(&self, x: Pc, rows: usize, heads: usize, w: Pc, eps: f32, l: usize, inv: Pc, y: Pm, rstd: Pm) -> Result<()>;
    fn qk_bwd(&self, dy: Pc, x: Pc, rows: usize, heads: usize, w: Pc, rstd: Pc, l: usize, inv: Pc, dx: Pm) -> Result<()>;
    fn attn(&self, q: Pc, k: Pc, v: Pc, b: usize, l: usize, h: usize, kv: usize, scale: f32, p: Pm, out: Pm) -> Result<()>;
    fn attn_bwd(&self, dout: Pc, q: Pc, k: Pc, v: Pc, p: Pc, b: usize, l: usize, h: usize, kv: usize, scale: f32, ds: Pm, dq: Pm, dk: Pm, dv: Pm)
                -> Result<()>;
    fn swiglu(&self, g: Pc, u: Pc, n: usize, act: Pm) -> Result<()>;
    fn swiglu_bwd(&self, dact: Pc, g: Pc, u: Pc, n: usize, dg: Pm, du: Pm) -> Result<()>;
    fn xent(&self, logits: Pm, ld: usize, rows: usize, v: usize, targets: Pc, weight: f32, loss: Pm) -> Result<()>;
    fn scatter(&self, dst: Pm, ldd: usize, src: Pc, lds: usize, idx: Pc, n: usize, width: usize, acc: bool) -> Result<()>;
    fn gather(&self, dst: Pm, ldd: usize, src: Pc, lds: usize, idx: Pc, n: usize, width: usize) -> Result<()>;
    fn add_row(&self, y: Pm, ldy: usize, rows: usize, n: usize, x: Pc, a: f32) -> Result<()>;
    fn copy(&self, dst: Pm, ldd: usize, src: Pc, lds: usize, rows: usize, n: usize) -> Result<()>;
    fn fill(&self, x: Pm, n: usize, v: f32) -> Result<()>;
    fn axpy(&self, y: Pm, x: Pc, n: usize, a: f32) -> Result<()>;
    fn silu(&self, x: Pm, n: usize) -> Result<()>;
}

/// The silo's kernels on one GPU
pub struct GpuDev {
    pub gpu: Arc<Gpu>,
    k: &'static ffi::Lts,
    /// the products' oneMKL compute mode (0 float32; NS_LIBRA_ENROL_MODE)
    pub mode: i32,
}

impl GpuDev {
    pub fn new(gpu: &Arc<Gpu>, mode: i32) -> Result<GpuDev> {
        Ok(GpuDev { gpu: gpu.clone(), k: ffi::lts()?, mode })
    }

    /// Whether the kernels take these shapes
    pub fn supported(&self, group: usize, len: usize) -> bool {
        // SAFETY: arithmetic only.
        unsafe { (self.k.supported)(HD as i64, group as i64, len as i64) == 1 }
    }
}

fn i(x: usize) -> i64 {
    x as i64
}

macro_rules! call {
    ($s:ident, $f:ident, $what:literal, $($a:expr),*) => {
        // SAFETY: device pointers into buffers the caller sized for the shapes named (lts.h).
        ffi::check(unsafe { ($s.k.$f)($s.gpu.raw(), $($a),*) }, $what)
    };
}

impl Dev for GpuDev {
    type Buf = DevBuf;
    fn alloc(&self, n: usize) -> Result<DevBuf> {
        let b = DevBuf::f32(&self.gpu, n.max(1))?;
        b.fill(0)?;
        Ok(b)
    }
    fn p(&self, b: &DevBuf) -> Pm {
        b.fp()
    }
    fn put(&self, b: &DevBuf, at: usize, v: &[f32]) -> Result<()> {
        b.write(at * 4, &crate::talker::bytes(v))
    }
    fn put_i32(&self, b: &DevBuf, at: usize, v: &[i32]) -> Result<()> {
        b.write(at * 4, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }
    fn get(&self, b: &DevBuf, at: usize, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0u8; n * 4];
        b.read(at * 4, &mut out)?;
        Ok(out.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn gemm(&self, ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: Pc, lda: usize, b: Pc, ldb: usize, beta: f32, c: Pm, ldc: usize)
            -> Result<()> {
        call!(self, gemm, "lts gemm", ta as c_int, tb as c_int, i(m), i(n), i(k), alpha, a, i(lda), b, i(ldb), beta, c, i(ldc), self.mode)
    }
    fn rms(&self, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, eps: f32, y: Pm, ldy: usize, rstd: Pm) -> Result<()> {
        call!(self, rms, "lts rms", x, i(ldx), i(rows), i(n), w, eps, y, i(ldy), rstd)
    }
    fn rms_bwd(&self, dy: Pc, ldy: usize, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, rstd: Pc, dx: Pm, ldd: usize, acc: bool) -> Result<()> {
        call!(self, rms_bwd, "lts rms backward", dy, i(ldy), x, i(ldx), i(rows), i(n), w, rstd, dx, i(ldd), acc as c_int)
    }
    fn qk(&self, x: Pc, rows: usize, heads: usize, w: Pc, eps: f32, l: usize, inv: Pc, y: Pm, rstd: Pm) -> Result<()> {
        call!(self, qk, "lts qk", x, i(rows), i(heads), w, eps, i(l), inv, y, rstd)
    }
    fn qk_bwd(&self, dy: Pc, x: Pc, rows: usize, heads: usize, w: Pc, rstd: Pc, l: usize, inv: Pc, dx: Pm) -> Result<()> {
        call!(self, qk_bwd, "lts qk backward", dy, x, i(rows), i(heads), w, rstd, i(l), inv, dx)
    }
    fn attn(&self, q: Pc, k: Pc, v: Pc, b: usize, l: usize, h: usize, kv: usize, scale: f32, p: Pm, out: Pm) -> Result<()> {
        call!(self, attn, "lts attention", q, k, v, i(b), i(l), i(h), i(kv), scale, p, out)
    }
    fn attn_bwd(&self, dout: Pc, q: Pc, k: Pc, v: Pc, p: Pc, b: usize, l: usize, h: usize, kv: usize, scale: f32, ds: Pm, dq: Pm, dk: Pm, dv: Pm)
                -> Result<()> {
        call!(self, attn_bwd, "lts attention backward", dout, q, k, v, p, i(b), i(l), i(h), i(kv), scale, ds, dq, dk, dv)
    }
    fn swiglu(&self, g: Pc, u: Pc, n: usize, act: Pm) -> Result<()> {
        call!(self, swiglu, "lts swiglu", g, u, i(n), act)
    }
    fn swiglu_bwd(&self, dact: Pc, g: Pc, u: Pc, n: usize, dg: Pm, du: Pm) -> Result<()> {
        call!(self, swiglu_bwd, "lts swiglu backward", dact, g, u, i(n), dg, du)
    }
    fn xent(&self, logits: Pm, ld: usize, rows: usize, v: usize, targets: Pc, weight: f32, loss: Pm) -> Result<()> {
        call!(self, xent, "lts cross-entropy", logits, i(ld), i(rows), i(v), targets.cast(), weight, loss)
    }
    fn scatter(&self, dst: Pm, ldd: usize, src: Pc, lds: usize, idx: Pc, n: usize, width: usize, acc: bool) -> Result<()> {
        call!(self, scatter, "lts scatter", dst, i(ldd), src, i(lds), idx.cast(), i(n), i(width), acc as c_int)
    }
    fn gather(&self, dst: Pm, ldd: usize, src: Pc, lds: usize, idx: Pc, n: usize, width: usize) -> Result<()> {
        call!(self, gather, "lts gather", dst, i(ldd), src, i(lds), idx.cast(), i(n), i(width))
    }
    fn add_row(&self, y: Pm, ldy: usize, rows: usize, n: usize, x: Pc, a: f32) -> Result<()> {
        call!(self, add_row, "lts add row", y, i(ldy), i(rows), i(n), x, a)
    }
    fn copy(&self, dst: Pm, ldd: usize, src: Pc, lds: usize, rows: usize, n: usize) -> Result<()> {
        call!(self, copy, "lts copy", dst, i(ldd), src, i(lds), i(rows), i(n))
    }
    fn fill(&self, x: Pm, n: usize, v: f32) -> Result<()> {
        call!(self, fill, "lts fill", x, i(n), v)
    }
    fn axpy(&self, y: Pm, x: Pc, n: usize, a: f32) -> Result<()> {
        call!(self, axpy, "lts axpy", y, x, i(n), a)
    }
    fn silu(&self, x: Pm, n: usize) -> Result<()> {
        call!(self, silu, "lts silu", x, i(n))
    }
}

/// A host buffer of [`CpuDev`]
pub struct CpuBuf(UnsafeCell<Vec<f32>>);

/// The same operations on the host, in plain Rust (the tests' reference; slow)
pub struct CpuDev;

/// SAFETY (every use below): the pointers are into CpuBufs the caller sized for the shapes named, as for the GPU.
unsafe fn rd(p: Pc, i: usize) -> f32 {
    unsafe { *p.add(i) }
}
unsafe fn wr(p: Pm, i: usize, v: f32) {
    unsafe { *p.add(i) = v }
}
unsafe fn ri(p: Pc, i: usize) -> usize {
    unsafe { (*p.add(i)).to_bits() as i32 as usize }
}

fn silu1(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl Dev for CpuDev {
    type Buf = CpuBuf;
    fn alloc(&self, n: usize) -> Result<CpuBuf> {
        Ok(CpuBuf(UnsafeCell::new(vec![0.0; n.max(1)])))
    }
    fn p(&self, b: &CpuBuf) -> Pm {
        // SAFETY: the vector lives as long as the buffer; its length never changes.
        unsafe { (*b.0.get()).as_mut_ptr() }
    }
    fn put(&self, b: &CpuBuf, at: usize, v: &[f32]) -> Result<()> {
        let p = self.p(b);
        // SAFETY: as above; the caller names a range inside the buffer.
        v.iter().enumerate().for_each(|(i, x)| unsafe { wr(p, at + i, *x) });
        Ok(())
    }
    fn put_i32(&self, b: &CpuBuf, at: usize, v: &[i32]) -> Result<()> {
        self.put(b, at, &v.iter().map(|x| f32::from_bits(*x as u32)).collect::<Vec<f32>>())
    }
    fn get(&self, b: &CpuBuf, at: usize, n: usize) -> Result<Vec<f32>> {
        let p = self.p(b);
        // SAFETY: as put.
        Ok((0..n).map(|i| unsafe { rd(p, at + i) }).collect())
    }
    fn gemm(&self, ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: Pc, lda: usize, b: Pc, ldb: usize, beta: f32, c: Pm, ldc: usize)
            -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..m {
                for col in 0..n {
                    let mut s = 0.0f32;
                    for x in 0..k {
                        let av = if ta { rd(a, x * lda + r) } else { rd(a, r * lda + x) };
                        let bv = if tb { rd(b, col * ldb + x) } else { rd(b, x * ldb + col) };
                        s += av * bv;
                    }
                    let o = if beta == 0.0 { 0.0 } else { beta * rd(c, r * ldc + col) };
                    wr(c, r * ldc + col, o + alpha * s);
                }
            }
        }
        Ok(())
    }
    fn rms(&self, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, eps: f32, y: Pm, ldy: usize, rstd: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..rows {
                let s: f32 = (0..n).map(|k| rd(x, r * ldx + k).powi(2)).sum();
                let rs = 1.0 / (s / n as f32 + eps).sqrt();
                (0..n).for_each(|k| wr(y, r * ldy + k, rd(x, r * ldx + k) * rs * rd(w, k)));
                wr(rstd, r, rs);
            }
        }
        Ok(())
    }
    fn rms_bwd(&self, dy: Pc, ldy: usize, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, rstd: Pc, dx: Pm, ldd: usize, acc: bool) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..rows {
                let s: f32 = (0..n).map(|k| rd(x, r * ldx + k) * rd(w, k) * rd(dy, r * ldy + k)).sum();
                let rs = rd(rstd, r);
                let c = rs * rs * rs * s / n as f32;
                for k in 0..n {
                    let v = rs * rd(w, k) * rd(dy, r * ldy + k) - rd(x, r * ldx + k) * c;
                    let o = if acc { rd(dx, r * ldd + k) } else { 0.0 };
                    wr(dx, r * ldd + k, o + v);
                }
            }
        }
        Ok(())
    }
    fn qk(&self, x: Pc, rows: usize, heads: usize, w: Pc, eps: f32, l: usize, inv: Pc, y: Pm, rstd: Pm) -> Result<()> {
        let h2 = HD / 2;
        // SAFETY: see rd.
        unsafe {
            for gi in 0..rows * heads {
                let r = gi / heads;
                let s: f32 = (0..HD).map(|d| rd(x, gi * HD + d).powi(2)).sum();
                let rs = 1.0 / (s / HD as f32 + eps).sqrt();
                let yn: Vec<f32> = (0..HD).map(|d| rd(x, gi * HD + d) * rs * rd(w, d)).collect();
                for d in 0..HD {
                    let ang = (r % l) as f32 * rd(inv, d % h2);
                    let (c, s) = (ang.cos(), ang.sin());
                    wr(y, gi * HD + d, if d < h2 { yn[d] * c - yn[d + h2] * s } else { yn[d] * c + yn[d - h2] * s });
                }
                wr(rstd, gi, rs);
            }
        }
        Ok(())
    }
    fn qk_bwd(&self, dy: Pc, x: Pc, rows: usize, heads: usize, w: Pc, rstd: Pc, l: usize, inv: Pc, dx: Pm) -> Result<()> {
        let h2 = HD / 2;
        // SAFETY: see rd.
        unsafe {
            for gi in 0..rows * heads {
                let r = gi / heads;
                let dn: Vec<f32> = (0..HD).map(|d| {
                    let ang = (r % l) as f32 * rd(inv, d % h2);
                    let (c, s) = (ang.cos(), ang.sin());
                    if d < h2 { rd(dy, gi * HD + d) * c + rd(dy, gi * HD + d + h2) * s } else { rd(dy, gi * HD + d) * c - rd(dy, gi * HD + d - h2) * s }
                }).collect();
                let rs = rd(rstd, gi);
                let sd: f32 = (0..HD).map(|d| rd(x, gi * HD + d) * rd(w, d) * dn[d]).sum();
                (0..HD).for_each(|d| wr(dx, gi * HD + d, rs * rd(w, d) * dn[d] - rd(x, gi * HD + d) * rs * rs * rs * sd / HD as f32));
            }
        }
        Ok(())
    }
    fn attn(&self, q: Pc, k: Pc, v: Pc, b: usize, l: usize, h: usize, kv: usize, scale: f32, p: Pm, out: Pm) -> Result<()> {
        let grp = h / kv;
        // SAFETY: see rd.
        unsafe {
            for bb in 0..b {
                for hh in 0..h {
                    let kh = hh / grp;
                    for i in 0..l {
                        let qr = ((bb * l + i) * h + hh) * HD;
                        let sc: Vec<f32> = (0..=i).map(|j| (0..HD).map(|d| rd(q, qr + d) * scale * rd(k, ((bb * l + j) * kv + kh) * HD + d)).sum()).collect();
                        let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let e: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                        let sum: f32 = e.iter().sum();
                        let pr = ((bb * h + hh) * l + i) * l;
                        for j in 0..l {
                            wr(p, pr + j, if j <= i { e[j] / sum } else { 0.0 });
                        }
                        for d in 0..HD {
                            let o: f32 = (0..=i).map(|j| rd(p, pr + j) * rd(v, ((bb * l + j) * kv + kh) * HD + d)).sum();
                            wr(out, qr + d, o);
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn attn_bwd(&self, dout: Pc, q: Pc, k: Pc, v: Pc, p: Pc, b: usize, l: usize, h: usize, kv: usize, scale: f32, ds: Pm, dq: Pm, dk: Pm, dv: Pm)
                -> Result<()> {
        let grp = h / kv;
        // SAFETY: see rd.
        unsafe {
            for bb in 0..b {
                for hh in 0..h {
                    let kh = hh / grp;
                    for i in 0..l {
                        let qr = ((bb * l + i) * h + hh) * HD;
                        let pr = ((bb * h + hh) * l + i) * l;
                        let dp: Vec<f32> = (0..=i).map(|j| (0..HD).map(|d| rd(dout, qr + d) * rd(v, ((bb * l + j) * kv + kh) * HD + d)).sum()).collect();
                        let di: f32 = (0..=i).map(|j| rd(p, pr + j) * dp[j]).sum();
                        for j in 0..l {
                            wr(ds, pr + j, if j <= i { rd(p, pr + j) * (dp[j] - di) } else { 0.0 });
                        }
                        for d in 0..HD {
                            let a: f32 = (0..=i).map(|j| rd(ds, pr + j) * rd(k, ((bb * l + j) * kv + kh) * HD + d)).sum();
                            wr(dq, qr + d, a * scale);
                        }
                    }
                }
                for kh in 0..kv {
                    for j in 0..l {
                        for d in 0..HD {
                            let (mut ak, mut av) = (0.0f32, 0.0f32);
                            for e in 0..grp {
                                let hh = kh * grp + e;
                                for i in j..l {
                                    let row = ((bb * l + i) * h + hh) * HD + d;
                                    let at = ((bb * h + hh) * l + i) * l + j;
                                    ak += rd(ds, at) * rd(q, row);
                                    av += rd(p, at) * rd(dout, row);
                                }
                            }
                            wr(dk, ((bb * l + j) * kv + kh) * HD + d, ak * scale);
                            wr(dv, ((bb * l + j) * kv + kh) * HD + d, av);
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn swiglu(&self, g: Pc, u: Pc, n: usize, act: Pm) -> Result<()> {
        // SAFETY: see rd.
        (0..n).for_each(|i| unsafe { wr(act, i, silu1(rd(g, i)) * rd(u, i)) });
        Ok(())
    }
    fn swiglu_bwd(&self, dact: Pc, g: Pc, u: Pc, n: usize, dg: Pm, du: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for i in 0..n {
                let (x, d) = (rd(g, i), rd(dact, i));
                let s = 1.0 / (1.0 + (-x).exp());
                wr(du, i, d * x * s);
                wr(dg, i, d * rd(u, i) * s * (1.0 + x * (1.0 - s)));
            }
        }
        Ok(())
    }
    fn xent(&self, logits: Pm, ld: usize, rows: usize, v: usize, targets: Pc, weight: f32, loss: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..rows {
                let t = ri(targets, r);
                let x: Vec<f32> = (0..v).map(|j| rd(logits, r * ld + j)).collect();
                let mx = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let s: f32 = x.iter().map(|a| (a - mx).exp()).sum();
                wr(loss, r, s.ln() + mx - x[t]);
                for (j, a) in x.iter().enumerate() {
                    wr(logits, r * ld + j, weight * ((a - mx).exp() / s - if j == t { 1.0 } else { 0.0 }));
                }
            }
        }
        Ok(())
    }
    fn scatter(&self, dst: Pm, ldd: usize, src: Pc, lds: usize, idx: Pc, n: usize, width: usize, acc: bool) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..n {
                let to = ri(idx, r) * ldd;
                for c in 0..width {
                    let o = if acc { rd(dst, to + c) } else { 0.0 };
                    wr(dst, to + c, o + rd(src, r * lds + c));
                }
            }
        }
        Ok(())
    }
    fn gather(&self, dst: Pm, ldd: usize, src: Pc, lds: usize, idx: Pc, n: usize, width: usize) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..n {
                let from = ri(idx, r) * lds;
                (0..width).for_each(|c| wr(dst, r * ldd + c, rd(src, from + c)));
            }
        }
        Ok(())
    }
    fn add_row(&self, y: Pm, ldy: usize, rows: usize, n: usize, x: Pc, a: f32) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..rows {
                (0..n).for_each(|c| wr(y, r * ldy + c, rd(y, r * ldy + c) + a * rd(x, c)));
            }
        }
        Ok(())
    }
    fn copy(&self, dst: Pm, ldd: usize, src: Pc, lds: usize, rows: usize, n: usize) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..rows {
                (0..n).for_each(|c| wr(dst, r * ldd + c, rd(src, r * lds + c)));
            }
        }
        Ok(())
    }
    fn fill(&self, x: Pm, n: usize, v: f32) -> Result<()> {
        // SAFETY: see rd.
        (0..n).for_each(|i| unsafe { wr(x, i, v) });
        Ok(())
    }
    fn axpy(&self, y: Pm, x: Pc, n: usize, a: f32) -> Result<()> {
        // SAFETY: see rd.
        (0..n).for_each(|i| unsafe { wr(y, i, rd(y, i) + a * rd(x, i)) });
        Ok(())
    }
    fn silu(&self, x: Pm, n: usize) -> Result<()> {
        // SAFETY: see rd.
        (0..n).for_each(|i| unsafe { wr(x, i, silu1(rd(x, i))) });
        Ok(())
    }
}

/// Where the weights come from (the checkpoint, or a test's random tensors): float32 on the host
pub trait Source {
    fn shape(&self, name: &str) -> Result<Vec<usize>>;
    fn tensor(&self, name: &str) -> Result<Vec<f32>>;
    fn rows(&self, name: &str, r0: usize, r1: usize) -> Result<Vec<f32>>;
}

impl Source for Shards {
    fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Shards::shape(self, name)
    }
    fn tensor(&self, name: &str) -> Result<Vec<f32>> {
        self.f32(name)
    }
    fn rows(&self, name: &str, r0: usize, r1: usize) -> Result<Vec<f32>> {
        self.rows_f32(name, r0, r1)
    }
}

/// A stack's sizes (every layer the same)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dims {
    pub hidden: usize,
    pub heads: usize,
    pub kv: usize,
    pub ffn: usize,
    pub layers: usize,
    /// the ranks: q, k, v, o, gate, up, down
    pub r: [usize; 7],
}

impl Dims {
    fn qw(&self) -> usize {
        self.heads * HD
    }
    fn kw(&self) -> usize {
        self.kv * HD
    }
    fn rqkv(&self) -> usize {
        self.r[0] + self.r[1] + self.r[2]
    }
    fn rgu(&self) -> usize {
        self.r[4] + self.r[5]
    }
    fn rmax(&self) -> usize {
        self.rqkv().max(self.rgu()).max(self.r[3]).max(self.r[6])
    }
}

struct LayerW<B> {
    ln1: B,
    ln2: B,
    qn: B,
    kn: B,
    /// [rq + rk + rv, hidden]
    qkv_v: B,
    q_u: B,
    k_u: B,
    v_u: B,
    o_v: B,
    o_u: B,
    /// [rg + ru, hidden]
    gu_v: B,
    g_u: B,
    u_u: B,
    d_v: B,
    d_u: B,
}

/// A low-rank decoder stack's weights on the device
pub struct Stack<B> {
    layers: Vec<LayerW<B>>,
    norm: B,
    inv: B,
    pub d: Dims,
}

fn up<D: Dev>(dev: &D, v: &[f32]) -> Result<D::Buf> {
    let b = dev.alloc(v.len())?;
    dev.put(&b, 0, v)?;
    Ok(b)
}

fn tensor<D: Dev, S: Source>(dev: &D, s: &S, name: &str) -> Result<D::Buf> {
    up(dev, &s.tensor(name)?)
}

fn shape2<S: Source>(s: &S, name: &str) -> Result<(usize, usize)> {
    match s.shape(name)?[..] {
        [a, b] => Ok((a, b)),
        ref x => Err(Error(format!("{name}: shape {x:?}, a matrix expected"))),
    }
}

impl<B> Stack<B> {
    fn load<D: Dev<Buf = B>, S: Source>(dev: &D, s: &S, p: &str) -> Result<Stack<B>> {
        let n = |l: usize, x: &str| format!("{p}.{l}.{x}");
        let mut layers = Vec::new();
        let mut d: Option<Dims> = None;
        for l in 0.. {
            if s.shape(&n(l, "ln1")).is_err() {
                break;
            }
            let mut r = [0usize; 7];
            for (k, x) in ["q", "k", "v", "o", "gate", "up", "down"].iter().enumerate() {
                r[k] = shape2(s, &n(l, &format!("{x}.V")))?.0;
            }
            let hidden = s.shape(&n(l, "ln1"))?[0];
            let me = Dims { hidden, heads: shape2(s, &n(l, "q.U"))?.0 / HD, kv: shape2(s, &n(l, "k.U"))?.0 / HD, ffn: shape2(s, &n(l, "gate.U"))?.0, layers: 0, r };
            if d.is_some_and(|d| d != me) {
                return Err(Error(format!("{p}.{l}: its sizes differ from layer 0's")));
            }
            d = Some(me);
            let cat = |names: &[&str]| -> Result<B> {
                let mut v = Vec::new();
                for x in names {
                    v.extend(s.tensor(&n(l, &format!("{x}.V")))?);
                }
                up(dev, &v)
            };
            let t = |x: &str| tensor(dev, s, &n(l, x));
            layers.push(LayerW {
                ln1: t("ln1")?,
                ln2: t("ln2")?,
                qn: t("qn")?,
                kn: t("kn")?,
                qkv_v: cat(&["q", "k", "v"])?,
                q_u: t("q.U")?,
                k_u: t("k.U")?,
                v_u: t("v.U")?,
                o_v: t("o.V")?,
                o_u: t("o.U")?,
                gu_v: cat(&["gate", "up"])?,
                g_u: t("gate.U")?,
                u_u: t("up.U")?,
                d_v: t("down.V")?,
                d_u: t("down.U")?,
            });
        }
        let mut d = d.ok_or_else(|| Error(format!("no {p}.N layers in the checkpoint")))?;
        d.layers = layers.len();
        if d.heads == 0 || d.kv == 0 || d.heads % d.kv != 0 || s.shape(&format!("{p}.0.qn"))?[0] != HD {
            return Err(Error(format!("{p}: {} / {} heads of {HD} expected", d.heads, d.kv)));
        }
        let inv: Vec<f32> = (0..HD / 2).map(|i| 1.0 / THETA.powf((2 * i) as f32 / HD as f32)).collect();
        Ok(Stack { layers, norm: tensor(dev, s, &format!("{p}.norm"))?, inv: up(dev, &inv)?, d })
    }
}

/// What the fit reads of the model: both stacks and the heads on the device, the embedding tables the clips are
/// made from on the host
pub struct Weights<B> {
    pub talker: Stack<B>,
    pub pred: Stack<B>,
    /// codec_head.W [vocab, hidden]
    head: B,
    /// pred_proj [pred hidden, hidden] and its bias
    proj: B,
    proj_b: B,
    /// pred_head.g: V [rank, pred hidden], U [pred vocab, rank]
    heads: Vec<(B, B)>,
    hrank: usize,
    /// text_emb.B [text rank, hidden], fc1 / fc2 with biases
    text_b: B,
    fc1: B,
    fc1_b: B,
    fc2: B,
    fc2_b: B,
    text_rank: usize,
    /// pred_emb.g.B [rank, hidden] on the device; their A [pred vocab, rank] and codec_emb.W on the host
    pemb_b: Vec<B>,
    pemb_a: Vec<Vec<f32>>,
    prank: usize,
    pub codec_emb: Vec<f32>,
    pub vocab: usize,
    pub pvocab: usize,
    pub groups: usize,
}

impl<B> Weights<B> {
    pub fn load<D: Dev<Buf = B>, S: Source>(dev: &D, s: &S, groups: usize) -> Result<Weights<B>> {
        let talker = Stack::load(dev, s, "talker")?;
        let pred = Stack::load(dev, s, "predictor")?;
        let h = talker.d.hidden;
        let (vocab, hh) = shape2(s, "codec_emb.W")?;
        let (pvocab, prank) = shape2(s, "pred_emb.0.A")?;
        let (hrank, ph) = shape2(s, "pred_head.0.V")?;
        let (text_rank, th) = shape2(s, "text_emb.B")?;
        if hh != h || th != h || ph != pred.d.hidden || shape2(s, "codec_head.W")? != (vocab, h) || shape2(s, "pred_proj.W")? != (ph, h) || groups < 2 {
            return Err(Error("the embeddings, heads or projection do not fit the talker and predictor".into()));
        }
        let heads = (0..groups - 1).map(|g| Ok((tensor(dev, s, &format!("pred_head.{g}.V"))?, tensor(dev, s, &format!("pred_head.{g}.U"))?)))
            .collect::<Result<Vec<_>>>()?;
        let pemb_b = (0..groups - 1).map(|g| tensor(dev, s, &format!("pred_emb.{g}.B"))).collect::<Result<Vec<_>>>()?;
        let pemb_a = (0..groups - 1).map(|g| s.tensor(&format!("pred_emb.{g}.A"))).collect::<Result<Vec<_>>>()?;
        Ok(Weights {
            head: tensor(dev, s, "codec_head.W")?,
            proj: tensor(dev, s, "pred_proj.W")?,
            proj_b: tensor(dev, s, "pred_proj.b")?,
            heads,
            hrank,
            text_b: tensor(dev, s, "text_emb.B")?,
            fc1: tensor(dev, s, "fc1.W")?,
            fc1_b: tensor(dev, s, "fc1.b")?,
            fc2: tensor(dev, s, "fc2.W")?,
            fc2_b: tensor(dev, s, "fc2.b")?,
            text_rank,
            pemb_b,
            pemb_a,
            prank,
            codec_emb: s.tensor("codec_emb.W")?,
            vocab,
            pvocab,
            groups,
            talker,
            pred,
        })
    }

    /// codec_emb's row `id`
    pub fn codec_row(&self, id: usize) -> &[f32] {
        let h = self.talker.d.hidden;
        &self.codec_emb[id * h..(id + 1) * h]
    }
}

/// One layer's activations the backward pass reads
struct LayerActs<B> {
    x_in: B,
    rstd1: B,
    q_raw: B,
    k_raw: B,
    rsq: B,
    rsk: B,
    q: B,
    k: B,
    v: B,
    p: B,
    x_mid: B,
    rstd2: B,
    g: B,
    u: B,
}

/// A stack's activations (every layer's, or one reused when nothing goes back) and its work buffers, for up to
/// `rows` rows and `bll` attention entries (sequences x positions^2)
struct Acts<B> {
    layers: Vec<LayerActs<B>>,
    xf: B,
    out: B,
    rstdf: B,
    hb: B,
    r: B,
    att: B,
    act: B,
    dx: B,
    dhb: B,
    dr: B,
    datt: B,
    dq: B,
    dk: B,
    dv: B,
    dqr: B,
    dkr: B,
    dg: B,
    du: B,
    dact: B,
    ds: B,
    rows: usize,
    bll: usize,
}

impl<B> Acts<B> {
    fn new<D: Dev<Buf = B>>(dev: &D, d: &Dims, rows: usize, bll: usize, saved: usize) -> Result<Acts<B>> {
        let a = |n: usize| dev.alloc(n);
        let (h, qw, kw) = (d.hidden, d.qw(), d.kw());
        let layer = || -> Result<LayerActs<B>> {
            Ok(LayerActs {
                x_in: a(rows * h)?,
                rstd1: a(rows)?,
                q_raw: a(rows * qw)?,
                k_raw: a(rows * kw)?,
                rsq: a(rows * d.heads)?,
                rsk: a(rows * d.kv)?,
                q: a(rows * qw)?,
                k: a(rows * kw)?,
                v: a(rows * kw)?,
                p: a(bll * d.heads)?,
                x_mid: a(rows * h)?,
                rstd2: a(rows)?,
                g: a(rows * d.ffn)?,
                u: a(rows * d.ffn)?,
            })
        };
        let layers = (0..saved.max(1)).map(|_| layer()).collect::<Result<Vec<_>>>()?;
        let b = |n: usize| a(n);
        Ok(Acts {
            layers,
            xf: a(rows * h)?,
            out: a(rows * h)?,
            rstdf: a(rows)?,
            hb: a(rows * h)?,
            r: a(rows * d.rmax())?,
            att: a(rows * qw)?,
            act: a(rows * d.ffn)?,
            dx: b(rows * h)?,
            dhb: b(rows * h)?,
            dr: b(rows * d.rmax())?,
            datt: b(rows * qw)?,
            dq: b(rows * qw)?,
            dk: b(rows * kw)?,
            dv: b(rows * kw)?,
            dqr: b(rows * qw)?,
            dkr: b(rows * kw)?,
            dg: b(rows * d.ffn)?,
            du: b(rows * d.ffn)?,
            dact: b(rows * d.ffn)?,
            ds: b(bll * d.heads)?,
            rows,
            bll,
        })
    }
}

/// `p` advanced by `at` floats
fn o(p: Pm, at: usize) -> Pm {
    p.wrapping_add(at)
}

/// The stack forward over `n` rows (`b` sequences of `l`) from `x0`: the normed output in a.out; with `save` every
/// layer's activations kept (else layer 0's buffers reused)
fn forward<D: Dev>(dev: &D, s: &Stack<D::Buf>, a: &Acts<D::Buf>, x0: Pc, n: usize, b: usize, l: usize, save: bool) -> Result<()> {
    let d = &s.d;
    if n > a.rows || b * l * l > a.bll || n != b * l || (save && a.layers.len() < d.layers) {
        return Err(Error(format!("the fit's buffers hold {} rows, not {n}", a.rows)));
    }
    let p = |x: &D::Buf| dev.p(x);
    let (h, qw, kw, ffn) = (d.hidden, d.qw(), d.kw(), d.ffn);
    let [rq, rk, rv, ro, rg, ru, rdn] = d.r;
    let (rqkv, rgu) = (d.rqkv(), d.rgu());
    let scale = 1.0 / (HD as f32).sqrt();
    dev.copy(p(&a.layers[0].x_in), h, x0, h, n, h)?;
    for (li, w) in s.layers.iter().enumerate() {
        let la = &a.layers[if save { li } else { 0 }];
        let next = if li + 1 == d.layers { p(&a.xf) } else { p(&a.layers[if save { li + 1 } else { 0 }].x_in) };
        dev.rms(p(&la.x_in), h, n, h, p(&w.ln1), EPS, p(&a.hb), h, p(&la.rstd1))?;
        dev.gemm(false, true, n, rqkv, h, 1.0, p(&a.hb), h, p(&w.qkv_v), h, 0.0, p(&a.r), rqkv)?;
        dev.gemm(false, true, n, qw, rq, 1.0, p(&a.r), rqkv, p(&w.q_u), rq, 0.0, p(&la.q_raw), qw)?;
        dev.gemm(false, true, n, kw, rk, 1.0, o(p(&a.r), rq), rqkv, p(&w.k_u), rk, 0.0, p(&la.k_raw), kw)?;
        dev.gemm(false, true, n, kw, rv, 1.0, o(p(&a.r), rq + rk), rqkv, p(&w.v_u), rv, 0.0, p(&la.v), kw)?;
        dev.qk(p(&la.q_raw), n, d.heads, p(&w.qn), EPS, l, p(&s.inv), p(&la.q), p(&la.rsq))?;
        dev.qk(p(&la.k_raw), n, d.kv, p(&w.kn), EPS, l, p(&s.inv), p(&la.k), p(&la.rsk))?;
        dev.attn(p(&la.q), p(&la.k), p(&la.v), b, l, d.heads, d.kv, scale, p(&la.p), p(&a.att))?;
        dev.gemm(false, true, n, ro, qw, 1.0, p(&a.att), qw, p(&w.o_v), qw, 0.0, p(&a.r), ro)?;
        dev.copy(p(&la.x_mid), h, p(&la.x_in), h, n, h)?;
        dev.gemm(false, true, n, h, ro, 1.0, p(&a.r), ro, p(&w.o_u), ro, 1.0, p(&la.x_mid), h)?;
        dev.rms(p(&la.x_mid), h, n, h, p(&w.ln2), EPS, p(&a.hb), h, p(&la.rstd2))?;
        dev.gemm(false, true, n, rgu, h, 1.0, p(&a.hb), h, p(&w.gu_v), h, 0.0, p(&a.r), rgu)?;
        dev.gemm(false, true, n, ffn, rg, 1.0, p(&a.r), rgu, p(&w.g_u), rg, 0.0, p(&la.g), ffn)?;
        dev.gemm(false, true, n, ffn, ru, 1.0, o(p(&a.r), rg), rgu, p(&w.u_u), ru, 0.0, p(&la.u), ffn)?;
        dev.swiglu(p(&la.g), p(&la.u), n * ffn, p(&a.act))?;
        dev.gemm(false, true, n, rdn, ffn, 1.0, p(&a.act), ffn, p(&w.d_v), ffn, 0.0, p(&a.r), rdn)?;
        dev.copy(next, h, p(&la.x_mid), h, n, h)?;
        dev.gemm(false, true, n, h, rdn, 1.0, p(&a.r), rdn, p(&w.d_u), rdn, 1.0, next, h)?;
    }
    dev.rms(p(&a.xf), h, n, h, p(&s.norm), EPS, p(&a.out), h, p(&a.rstdf))
}

/// The stack backward from the gradient of its normed output (`dout` [n, hidden]) after a saved forward: the
/// input's gradient in a.dx
fn backward<D: Dev>(dev: &D, s: &Stack<D::Buf>, a: &Acts<D::Buf>, dout: Pc, n: usize, b: usize, l: usize) -> Result<()> {
    let d = &s.d;
    let p = |x: &D::Buf| dev.p(x);
    let (h, qw, kw, ffn) = (d.hidden, d.qw(), d.kw(), d.ffn);
    let [rq, rk, rv, ro, rg, ru, rdn] = d.r;
    let (rqkv, rgu) = (d.rqkv(), d.rgu());
    let scale = 1.0 / (HD as f32).sqrt();
    let dx = p(&a.dx);
    dev.rms_bwd(dout, h, p(&a.xf), h, n, h, p(&s.norm), p(&a.rstdf), dx, h, false)?;
    for (li, w) in s.layers.iter().enumerate().rev() {
        let la = &a.layers[li];
        // the MLP: down's U and V, SwiGLU, gate / up's U factors into one row of their V product, its V
        dev.gemm(false, false, n, rdn, h, 1.0, dx, h, p(&w.d_u), rdn, 0.0, p(&a.dr), rdn)?;
        dev.gemm(false, false, n, ffn, rdn, 1.0, p(&a.dr), rdn, p(&w.d_v), ffn, 0.0, p(&a.dact), ffn)?;
        dev.swiglu_bwd(p(&a.dact), p(&la.g), p(&la.u), n * ffn, p(&a.dg), p(&a.du))?;
        dev.gemm(false, false, n, rg, ffn, 1.0, p(&a.dg), ffn, p(&w.g_u), rg, 0.0, p(&a.dr), rgu)?;
        dev.gemm(false, false, n, ru, ffn, 1.0, p(&a.du), ffn, p(&w.u_u), ru, 0.0, o(p(&a.dr), rg), rgu)?;
        dev.gemm(false, false, n, h, rgu, 1.0, p(&a.dr), rgu, p(&w.gu_v), h, 0.0, p(&a.dhb), h)?;
        dev.rms_bwd(p(&a.dhb), h, p(&la.x_mid), h, n, h, p(&w.ln2), p(&la.rstd2), dx, h, true)?;
        // attention: o's U and V, the attention, q / k norms and rotation, q / k / v's U factors, their V
        dev.gemm(false, false, n, ro, h, 1.0, dx, h, p(&w.o_u), ro, 0.0, p(&a.dr), ro)?;
        dev.gemm(false, false, n, qw, ro, 1.0, p(&a.dr), ro, p(&w.o_v), qw, 0.0, p(&a.datt), qw)?;
        dev.attn_bwd(p(&a.datt), p(&la.q), p(&la.k), p(&la.v), p(&la.p), b, l, d.heads, d.kv, scale, p(&a.ds), p(&a.dq), p(&a.dk), p(&a.dv))?;
        dev.qk_bwd(p(&a.dq), p(&la.q_raw), n, d.heads, p(&w.qn), p(&la.rsq), l, p(&s.inv), p(&a.dqr))?;
        dev.qk_bwd(p(&a.dk), p(&la.k_raw), n, d.kv, p(&w.kn), p(&la.rsk), l, p(&s.inv), p(&a.dkr))?;
        dev.gemm(false, false, n, rq, qw, 1.0, p(&a.dqr), qw, p(&w.q_u), rq, 0.0, p(&a.dr), rqkv)?;
        dev.gemm(false, false, n, rk, kw, 1.0, p(&a.dkr), kw, p(&w.k_u), rk, 0.0, o(p(&a.dr), rq), rqkv)?;
        dev.gemm(false, false, n, rv, kw, 1.0, p(&a.dv), kw, p(&w.v_u), rv, 0.0, o(p(&a.dr), rq + rk), rqkv)?;
        dev.gemm(false, false, n, h, rqkv, 1.0, p(&a.dr), rqkv, p(&w.qkv_v), h, 0.0, p(&a.dhb), h)?;
        dev.rms_bwd(p(&a.dhb), h, p(&la.x_in), h, n, h, p(&w.ln1), p(&la.rstd1), dx, h, true)?;
    }
    Ok(())
}

/// One clip made ready: its talker input with the voice slot empty, its codes, the predictor's inputs of each
/// frame's positions 1..15 (projected)
pub struct Clip<B> {
    x0: B,
    /// prompt rows, frames, the voice slot's row
    pub p: usize,
    pub t: usize,
    slot: usize,
    /// first codes then eos (i32)
    tgt0: B,
    /// [t, groups - 1, pred hidden]
    pin: B,
    pub codes: Vec<Vec<i32>>,
}

/// A clip's losses: the first codes' (and the end's) mean cross-entropy, the residual codes' (mean over groups)
#[derive(Clone, Copy, Debug, Default)]
pub struct Losses {
    pub ce0: f32,
    pub ce_res: f32,
}

/// The fit's state on a device: weights, activations and work buffers for clips of up to `nmax` rows
pub struct Fit<'a, D: Dev> {
    pub dev: &'a D,
    pub w: &'a Weights<D::Buf>,
    ta: Acts<D::Buf>,
    pa: Acts<D::Buf>,
    nmax: usize,
    /// the residual term's weight (enroll.py's --residual)
    pub residual: f32,
    x: D::Buf,
    v: D::Buf,
    idx: D::Buf,
    tgt: D::Buf,
    loss: D::Buf,
    logits: D::Buf,
    dh: D::Buf,
    hs: D::Buf,
    xp: D::Buf,
    dop: D::Buf,
    hr: D::Buf,
    dhs: D::Buf,
    /// text projection work [nmax, hidden] x 2
    t1: D::Buf,
    t2: D::Buf,
}

impl<'a, D: Dev> Fit<'a, D> {
    pub fn new(dev: &'a D, w: &'a Weights<D::Buf>, nmax: usize, residual: f32) -> Result<Fit<'a, D>> {
        let (td, pd) = (&w.talker.d, &w.pred.d);
        let g = w.groups;
        let (h, ph) = (td.hidden, pd.hidden);
        let prow = SUB * g;
        let a = |n: usize| dev.alloc(n);
        Ok(Fit {
            ta: Acts::new(dev, td, nmax, nmax * nmax, td.layers)?,
            pa: Acts::new(dev, pd, prow, SUB * g * g, pd.layers)?,
            nmax,
            residual,
            x: a(nmax * h)?,
            v: a(h)?,
            idx: a(SUB)?,
            tgt: a(g * SUB.max(nmax))?,
            loss: a(g * SUB.max(nmax))?,
            logits: a(SUB.max(nmax) * w.vocab.max(w.pvocab))?,
            dh: a(nmax * h)?,
            hs: a(SUB * h)?,
            xp: a(prow * ph)?,
            dop: a(prow * ph)?,
            hr: a(SUB * w.hrank)?,
            dhs: a(SUB * h)?,
            t1: a(nmax * h)?,
            t2: a(nmax * h)?,
            dev,
            w,
        })
    }

    fn p(&self, b: &D::Buf) -> Pm {
        self.dev.p(b)
    }

    /// Token ids through the text embedding (fc2(silu(fc1(A[id] . B)))) into `out` [n, hidden]
    fn text_embed<S: Source>(&self, s: &S, ids: &[u32], out: Pm) -> Result<()> {
        let (dev, w) = (self.dev, self.w);
        let (h, r) = (w.talker.d.hidden, w.text_rank);
        let mut a = Vec::with_capacity(ids.len() * r);
        for id in ids {
            a.extend(s.rows("text_emb.A", *id as usize, *id as usize + 1)?);
        }
        let n = ids.len();
        dev.put(&self.t1, 0, &a)?;
        let fc1n = h;
        dev.gemm(false, false, n, h, r, 1.0, self.p(&self.t1), r, self.p(&w.text_b), h, 0.0, self.p(&self.t2), h)?;
        dev.gemm(false, true, n, fc1n, h, 1.0, self.p(&self.t2), h, self.p(&w.fc1), h, 0.0, self.p(&self.t1), fc1n)?;
        dev.add_row(self.p(&self.t1), fc1n, n, fc1n, self.p(&w.fc1_b), 1.0)?;
        dev.silu(self.p(&self.t1), n * fc1n)?;
        dev.gemm(false, true, n, h, fc1n, 1.0, self.p(&self.t1), fc1n, self.p(&w.fc2), fc1n, 0.0, out, h)?;
        dev.add_row(out, h, n, h, self.p(&w.fc2_b), 1.0)
    }

    /// A clip's device data from its prompt layout and its codes [T][groups]
    pub fn clip<S: Source>(&self, s: &S, lay: &Layout, codes: &[Vec<i32>], tts_pad: u32, eos: i32) -> Result<Clip<D::Buf>> {
        let (dev, w) = (self.dev, self.w);
        let (h, ph, g) = (w.talker.d.hidden, w.pred.d.hidden, w.groups);
        let (p, t) = (lay.text.len(), codes.len());
        let n = p + t;
        if n > self.nmax {
            return Err(Error(format!("a clip of {n} rows (prompt {p}, {t} frames); the fit holds {}", self.nmax)));
        }
        if t == 0 || codes.iter().any(|c| c.len() != g || c.iter().enumerate().any(|(k, x)| *x < 0 || *x as usize >= if k == 0 { w.vocab } else { w.pvocab })) {
            return Err(Error(format!("a clip's codes: frames of {g} codes in range expected")));
        }
        let x0 = dev.alloc(n * h)?;
        // the prompt: text rows plus the codec rows (but the voice slot's)
        self.text_embed(s, &lay.text, dev.p(&x0))?;
        let mut cod = vec![0f32; p * h];
        let mut slot = None;
        for (i, c) in lay.codec.iter().enumerate() {
            match c {
                Some(VOICE_SLOT) => slot = Some(i),
                Some(id) => cod[i * h..(i + 1) * h].copy_from_slice(w.codec_row(*id as usize)),
                None => {}
            }
        }
        let slot = slot.ok_or_else(|| Error("the prompt has no voice slot".into()))?;
        let cb = up(dev, &cod)?;
        dev.axpy(dev.p(&x0), dev.p(&cb), p * h, 1.0)?;
        // the frames: codec_emb(code 0) + each residual codebook's A[code] . B + tts_pad's text row; the predictor's
        // inputs: proj(codec_emb(code 0)), proj(codebook g's row of code g + 1) for g < groups - 2
        let fr = o(dev.p(&x0), p * h);
        let mut c0 = Vec::with_capacity(t * h);
        for c in codes {
            c0.extend_from_slice(w.codec_row(c[0] as usize));
        }
        dev.put(&self.t1, 0, &c0)?;
        dev.copy(fr, h, self.p(&self.t1), h, t, h)?;
        let pin = dev.alloc(t * (g - 1) * ph)?;
        let proj_into = |src: Pc, k: usize| -> Result<()> {
            let dst = o(dev.p(&pin), k * ph);
            dev.gemm(false, true, t, ph, h, 1.0, src, h, self.p(&w.proj), h, 0.0, dst, (g - 1) * ph)?;
            dev.add_row(dst, (g - 1) * ph, t, ph, self.p(&w.proj_b), 1.0)
        };
        proj_into(self.p(&self.t1), 0)?;
        let r = w.prank;
        for gi in 0..g - 1 {
            let mut a = Vec::with_capacity(t * r);
            for c in codes {
                let code = c[gi + 1] as usize;
                a.extend_from_slice(&w.pemb_a[gi][code * r..(code + 1) * r]);
            }
            dev.put(&self.t2, 0, &a)?;
            dev.gemm(false, false, t, h, r, 1.0, self.p(&self.t2), r, self.p(&w.pemb_b[gi]), h, 0.0, self.p(&self.t1), h)?;
            dev.axpy(fr, self.p(&self.t1), t * h, 1.0)?;
            if gi < g - 2 {
                proj_into(self.p(&self.t1), gi + 1)?;
            }
        }
        self.text_embed(s, &[tts_pad], self.p(&self.t2))?;
        dev.add_row(fr, h, t, h, self.p(&self.t2), 1.0)?;
        let mut tg: Vec<i32> = codes.iter().map(|c| c[0]).collect();
        tg.push(eos);
        let tgt0 = dev.alloc(t + 1)?;
        dev.put_i32(&tgt0, 0, &tg)?;
        Ok(Clip { x0, p, t, slot, tgt0, pin, codes: codes.to_vec() })
    }

    /// The talker forward of a clip with `v` in its voice slot (saved for a backward pass with `save`)
    fn talker(&self, c: &Clip<D::Buf>, v: &[f32], save: bool) -> Result<()> {
        let (dev, h) = (self.dev, self.w.talker.d.hidden);
        let n = c.p + c.t;
        dev.copy(self.p(&self.x), h, self.p(&c.x0), h, n, h)?;
        dev.put(&self.v, 0, v)?;
        dev.axpy(o(self.p(&self.x), c.slot * h), self.p(&self.v), h, 1.0)?;
        forward(dev, &self.w.talker, &self.ta, self.p(&self.x), n, 1, n, save)
    }

    /// Frames `idx` (at most SUB) through the predictor: their residual codes' cross-entropy summed over the frames,
    /// for each group (the gradient left in the logits - with `weight` - and the backward run with `back`, its
    /// gradient added to self.dh's rows)
    fn residual_pass(&self, c: &Clip<D::Buf>, idx: &[usize], weight: f32, back: bool) -> Result<f32> {
        let (dev, w) = (self.dev, self.w);
        let (h, ph, g, m) = (w.talker.d.hidden, w.pred.d.hidden, w.groups, idx.len());
        let gp = g * ph;
        let i32s: Vec<i32> = idx.iter().map(|x| *x as i32).collect();
        dev.put_i32(&self.idx, 0, &i32s)?;
        let mut tg = Vec::with_capacity((g - 1) * m);
        for gi in 1..g {
            tg.extend(idx.iter().map(|f| c.codes[*f][gi]));
        }
        dev.put_i32(&self.tgt, 0, &tg)?;
        // the predictor's rows: [proj(h_f) + b, the frame's 15 inputs] a frame
        let hn = o(self.p(&self.ta.out), (c.p - 1) * h);
        dev.gather(self.p(&self.hs), h, hn, h, self.p(&self.idx), m, h)?;
        dev.gemm(false, true, m, ph, h, 1.0, self.p(&self.hs), h, self.p(&w.proj), h, 0.0, self.p(&self.xp), gp)?;
        dev.add_row(self.p(&self.xp), gp, m, ph, self.p(&w.proj_b), 1.0)?;
        dev.gather(o(self.p(&self.xp), ph), gp, self.p(&c.pin), (g - 1) * ph, self.p(&self.idx), m, (g - 1) * ph)?;
        forward(dev, &w.pred, &self.pa, self.p(&self.xp), m * g, m, g, back)?;
        if back {
            dev.fill(self.p(&self.dop), m * gp, 0.0)?;
        }
        let pv = w.pvocab;
        let mut total = 0.0;
        for gi in 1..g {
            let (hv, hu) = &w.heads[gi - 1];
            let rows = o(self.p(&self.pa.out), gi * ph);
            dev.gemm(false, true, m, w.hrank, ph, 1.0, rows, gp, self.p(hv), ph, 0.0, self.p(&self.hr), w.hrank)?;
            dev.gemm(false, true, m, pv, w.hrank, 1.0, self.p(&self.hr), w.hrank, self.p(hu), w.hrank, 0.0, self.p(&self.logits), pv)?;
            let lo = o(self.p(&self.loss), (gi - 1) * m);
            dev.xent(self.p(&self.logits), pv, m, pv, o(self.p(&self.tgt), (gi - 1) * m), weight, lo)?;
            if back {
                dev.gemm(false, false, m, w.hrank, pv, 1.0, self.p(&self.logits), pv, self.p(hu), w.hrank, 0.0, self.p(&self.hr), w.hrank)?;
                dev.gemm(false, false, m, ph, w.hrank, 1.0, self.p(&self.hr), w.hrank, self.p(hv), ph, 0.0, o(self.p(&self.dop), gi * ph), gp)?;
            }
        }
        for x in dev.get(&self.loss, 0, (g - 1) * m)? {
            total += x;
        }
        if back {
            backward(dev, &w.pred, &self.pa, self.p(&self.dop), m * g, m, g)?;
            // position 0's gradient through the projection to the talker's normed rows
            dev.gemm(false, false, m, h, ph, 1.0, self.p(&self.pa.dx), gp, self.p(&w.proj), h, 0.0, self.p(&self.dhs), h)?;
            dev.scatter(o(self.p(&self.dh), (c.p - 1) * h), h, self.p(&self.dhs), h, self.p(&self.idx), m, h, true)?;
        }
        Ok(total)
    }

    /// A clip's losses with `v` in its voice slot; with `sub` (frames for the residual term) also the gradient of
    /// ce0 + residual x ce_res with respect to v. Without: the residual term over every frame (a report)
    pub fn losses(&self, c: &Clip<D::Buf>, v: &[f32], sub: Option<&[usize]>) -> Result<(Losses, Option<Vec<f32>>)> {
        let (dev, w) = (self.dev, self.w);
        let (h, g, t) = (w.talker.d.hidden, w.groups, c.t);
        let back = sub.is_some();
        self.talker(c, v, back)?;
        // the first codes and the end: codec_head on rows P-1..
        let hn = o(self.p(&self.ta.out), (c.p - 1) * h);
        dev.gemm(false, true, t + 1, w.vocab, h, 1.0, hn, h, self.p(&w.head), h, 0.0, self.p(&self.logits), w.vocab)?;
        dev.xent(self.p(&self.logits), w.vocab, t + 1, w.vocab, self.p(&c.tgt0), 1.0 / (t + 1) as f32, self.p(&self.loss))?;
        let ce0 = dev.get(&self.loss, 0, t + 1)?.iter().sum::<f32>() / (t + 1) as f32;
        if back {
            let n = c.p + c.t;
            dev.fill(self.p(&self.dh), n * h, 0.0)?;
            dev.gemm(false, false, t + 1, h, w.vocab, 1.0, self.p(&self.logits), w.vocab, self.p(&w.head), h, 0.0, hn_of(self.p(&self.dh), c.p, h), h)?;
        }
        let mut ce_res = 0.0;
        if self.residual > 0.0 {
            match sub {
                Some(idx) => {
                    let m = idx.len();
                    ce_res = self.residual_pass(c, idx, self.residual / ((g - 1) * m) as f32, true)? / ((g - 1) * m) as f32;
                }
                None => {
                    let all: Vec<usize> = (0..t).collect();
                    let mut sum = 0.0;
                    for part in all.chunks(SUB) {
                        sum += self.residual_pass(c, part, 0.0, false)?;
                    }
                    ce_res = sum / ((g - 1) * t) as f32;
                }
            }
        }
        let grad = if back {
            backward(dev, &w.talker, &self.ta, self.p(&self.dh), c.p + c.t, 1, c.p + c.t)?;
            Some(dev.get(&self.ta.dx, c.slot * h, h)?)
        } else {
            None
        };
        Ok((Losses { ce0, ce_res }, grad))
    }
}

/// Where row P-1 of a [n, hidden] buffer starts
fn hn_of(p: Pm, prompt: usize, h: usize) -> Pm {
    o(p, (prompt - 1) * h)
}

/// Adam (torch.optim.Adam's defaults: betas 0.9 / 0.999, eps 1e-8, no weight decay) on one vector
pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: i32,
}

impl Adam {
    pub fn new(n: usize) -> Adam {
        Adam { m: vec![0.0; n], v: vec![0.0; n], t: 0 }
    }

    pub fn step(&mut self, p: &mut [f32], g: &[f32], lr: f32) {
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        self.t += 1;
        let (c1, c2) = (1.0 - b1.powi(self.t), 1.0 - b2.powi(self.t));
        let step = lr / c1;
        let c2s = c2.sqrt();
        for i in 0..p.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            let denom = self.v[i].sqrt() / c2s + eps;
            p[i] -= step * self.m[i] / denom;
        }
    }
}

/// enroll.py's learning rate at a step: cosine from lr down to a tenth of it
pub fn lr_at(lr: f32, step: usize, steps: usize) -> f32 {
    lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / steps.max(1) as f32).cos()))
}

/// SplitMix64: the steps' clip order and frame draws (enroll.py's are numpy's; a plan file replays those)
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// `k` distinct values of 0..n (a partial Fisher-Yates)
    pub fn choose(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..n).collect();
        for i in 0..k.min(n) {
            let j = i + self.below(n - i);
            v.swap(i, j);
        }
        v.truncate(k.min(n));
        v
    }
}

/// A step's clips and their frames for the residual term: enroll.py's rule (clips in a random order, each with up to
/// 64 of its frames, until `budget` frames are used)
pub fn step_plan(rng: &mut Rng, frames: &[usize], train: usize, budget: usize) -> Vec<(usize, Vec<usize>)> {
    let order = rng.choose(train, train);
    let mut left = budget as i64;
    let mut out = Vec::new();
    for c in order {
        if left <= 0 {
            break;
        }
        let tf = frames[c];
        out.push((c, rng.choose(tf, tf.min(SUB))));
        left -= tf as i64;
    }
    out
}

/// Each step's clips and, for each, the frames its residual term reads
pub type Plan = Vec<Vec<(usize, Vec<usize>)>>;

/// The fit's settings (enroll.py's arguments)
#[derive(Clone, Debug)]
pub struct Options {
    pub steps: usize,
    pub lr: f32,
    pub residual: f32,
    pub frames_per_step: usize,
    pub seed: u64,
    /// "nearest" (default), a built-in voice's name, or a row file (an x-vector)
    pub init: Option<String>,
    pub init_scale: f32,
    /// each step's clips and frames, replayed (reference/libratts/plan.py: numpy's draws as enroll.py makes them)
    pub plan: Option<Plan>,
}

impl Default for Options {
    fn default() -> Options {
        Options { steps: 150, lr: 0.01, residual: 0.5, frames_per_step: 1500, seed: 0, init: None, init_scale: 1.0, plan: None }
    }
}

/// Reads a plan file: [[[clip, [frame, ...]], ...] a step, ...]
pub fn read_plan(p: &Path) -> Result<Plan> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| Error(format!("{}: {e}", p.display())))?)
        .map_err(|e| Error(format!("{}: {e}", p.display())))?;
    let bad = || Error(format!("{}: a list of steps, each a list of [clip, [frames]]", p.display()));
    v.as_array().ok_or_else(bad)?.iter().map(|s| {
        s.as_array().ok_or_else(bad)?.iter().map(|e| {
            let c = e[0].as_u64().ok_or_else(bad)? as usize;
            let f = e[1].as_array().ok_or_else(bad)?.iter().map(|x| x.as_u64().map(|x| x as usize).ok_or_else(bad)).collect::<Result<Vec<_>>>()?;
            Ok((c, f))
        }).collect()
    }).collect()
}

fn ce_json(l: &[Losses]) -> Value {
    json!(l.iter().map(|x| json!({"ce0": x.ce0, "ce_res": x.ce_res})).collect::<Vec<_>>())
}

fn cos(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    d / (n(a) * n(b)).max(1e-30)
}

/// A clip's description for the report: its file and frames
pub struct ClipInfo {
    pub wav: String,
}

/// Fits the voice row over `clips` (the last held out when there are several) as enroll.py does: the built-in voices'
/// losses, the start (nearest built-in voice, a named one, or `init_row`), `steps` Adam steps, the fitted row's
/// losses. `line`: each JSON line enroll.py prints (a step's {"step", "loss", ...}). The row and the report
pub fn run<D: Dev>(fit: &Fit<D>, clips: &[Clip<D::Buf>], info: &[ClipInfo], conf: &Config, o: &Options, init_row: Option<Vec<f32>>,
                   line: &mut dyn FnMut(&Value)) -> Result<(Vec<f32>, Value)> {
    let w = fit.w;
    let evaluate = |v: &[f32]| -> Result<Vec<Losses>> { clips.iter().map(|c| Ok(fit.losses(c, v, None)?.0)).collect() };
    let t0 = Instant::now();
    let mut builtin: BTreeMap<String, Vec<Losses>> = BTreeMap::new();
    let mut rows: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (name, id) in &conf.voices {
        let r = w.codec_row(*id as usize).to_vec();
        builtin.insert(name.clone(), evaluate(&r)?);
        rows.insert(name.clone(), r);
    }
    let sum0 = |l: &[Losses]| l.iter().map(|x| x.ce0 as f64).sum::<f64>();
    // (the first of the voices in the config's order on a tie, as min() over enroll.py's dict)
    let nearest = conf.voices.iter().map(|(n, _)| n.clone()).fold(None::<String>, |best, n| match best {
        Some(b) if sum0(&builtin[&b]) <= sum0(&builtin[&n]) => Some(b),
        _ => Some(n),
    }).ok_or_else(|| Error("the config names no voices".into()))?;
    let (init_name, v0) = match (init_row, o.init.as_deref()) {
        (Some(r), _) => (o.init.clone().unwrap_or_else(|| "row".into()), r.iter().map(|x| x * o.init_scale).collect::<Vec<f32>>()),
        (None, None | Some("nearest")) => (nearest.clone(), rows[&nearest].clone()),
        (None, Some(n)) => (n.to_string(), rows.get(n).cloned().ok_or_else(|| Error(format!("init voice {n}: one of {}", rows.keys().cloned().collect::<Vec<_>>().join(", "))))?),
    };
    if v0.len() != w.talker.d.hidden {
        return Err(Error(format!("the start row has {} values; the talker takes {}", v0.len(), w.talker.d.hidden)));
    }
    let ev_init = evaluate(&v0)?;
    let r4 = |x: f32| (x as f64 * 1e4).round() / 1e4;
    line(&json!({"init_ce0": ev_init.iter().map(|e| r4(e.ce0)).collect::<Vec<_>>(), "nearest": nearest,
                 "nearest_ce0": builtin[&nearest].iter().map(|e| r4(e.ce0)).collect::<Vec<_>>(), "eval_s": (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0}));
    let mut v = v0.clone();
    let mut adam = Adam::new(v.len());
    let train = clips.len().saturating_sub(1).max(1);
    let frames: Vec<usize> = clips.iter().map(|c| c.t).collect();
    let mut rng = Rng::new(o.seed);
    let mut hist = Vec::new();
    let t1 = Instant::now();
    for step in 0..o.steps {
        let lr = lr_at(o.lr, step, o.steps);
        let plan = match &o.plan {
            Some(p) => p.get(step).cloned().ok_or_else(|| Error(format!("the plan has {} steps, not {}", p.len(), o.steps)))?,
            None => step_plan(&mut rng, &frames, train, o.frames_per_step),
        };
        let mut g = vec![0f32; v.len()];
        let (mut tot, mut n0, mut nr) = (0f64, 0f64, 0f64);
        for (ci, sub) in &plan {
            let c = clips.get(*ci).ok_or_else(|| Error(format!("the plan names clip {ci}")))?;
            if sub.iter().any(|f| *f >= c.t) {
                return Err(Error(format!("the plan names a frame past clip {ci}'s {}", c.t)));
            }
            let (l, gr) = fit.losses(c, &v, Some(sub))?;
            g.iter_mut().zip(gr.unwrap_or_default()).for_each(|(a, b)| *a += b);
            tot += (l.ce0 + o.residual * l.ce_res) as f64;
            n0 += l.ce0 as f64;
            nr += l.ce_res as f64;
        }
        adam.step(&mut v, &g, lr);
        let used = plan.len().max(1) as f64;
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        let h = json!({"step": step + 1, "loss": (tot / used * 1e4).round() / 1e4, "ce0": (n0 / used * 1e4).round() / 1e4,
                       "ce_res": (nr / used * 1e4).round() / 1e4, "norm": (norm as f64 * 1e3).round() / 1e3,
                       "s": (t1.elapsed().as_secs_f64() * 10.0).round() / 10.0});
        line(&h);
        hist.push(h);
    }
    let fit_s = t1.elapsed().as_secs_f64();
    let ev_fit = evaluate(&v)?;
    let last = |l: &[Losses]| l.last().map(|x| x.ce0).unwrap_or(0.0);
    let rep = json!({
        "clips": clips.iter().zip(info).map(|(c, i)| json!({"wav": i.wav, "frames": c.t})).collect::<Vec<_>>(),
        "held_out": if clips.len() > 1 { json!(clips.len() - 1) } else { Value::Null },
        "init": init_name, "init_ce": ce_json(&ev_init), "nearest_builtin": nearest, "nearest_ce": ce_json(&builtin[&nearest]),
        "builtin_ce0_mean": builtin.iter().map(|(n, l)| (n.clone(), json!(sum0(l) / l.len().max(1) as f64))).collect::<serde_json::Map<_, _>>(),
        "fitted_ce": ce_json(&ev_fit), "steps": o.steps, "lr": o.lr, "residual": o.residual, "seconds": (fit_s * 10.0).round() / 10.0,
        "cos_init": cos(&v, &v0), "cos_nearest": cos(&v, &rows[&nearest]), "history": hist,
        "engine": "nextsycl (GPU, float32)",
    });
    line(&json!({"nearest_builtin": nearest, "cos_init": rep["cos_init"], "cos_nearest": rep["cos_nearest"], "seconds": rep["seconds"]}));
    line(&json!({"held_out_ce0": {"init": last(&ev_init), "nearest": last(&builtin[&nearest]), "fitted": last(&ev_fit)}}));
    Ok((v, rep))
}

/// A recording to fit to: its samples (any rate), transcript, language code, and its 12 Hz codes when they are known
/// already (else the codec's encoder makes them)
pub struct ClipIn {
    pub wav: String,
    pub samples: Vec<f32>,
    pub rate: u32,
    pub text: String,
    pub lang: String,
    pub codes: Option<Vec<Vec<i32>>>,
}

/// The card memory the fit takes beyond its clips' activations (the weights in float32, ~1.2 GiB, and the encoder)
const BASE_BYTES: u64 = 2 << 30;

/// Enrolment on `gpu` from Libra's files (the card's roles): the recordings' codes (the codec's encoder), the clips'
/// prompts, the weights in float32 on the card, then [`run`]. The row and the report (enroll.py's, plus the card and
/// the stages' seconds)
pub fn enroll(files: &nextsycl_audio::ModelFiles, gpu: &Arc<Gpu>, clips: &[ClipIn], o: &Options, init_row: Option<Vec<f32>>,
              log: &mut dyn FnMut(String), line: &mut dyn FnMut(&Value)) -> Result<(Vec<f32>, Value)> {
    let t0 = Instant::now();
    nextsycl_core::use_kind("audio");
    let role = |r: &str| files.get(r).cloned().ok_or_else(|| Error(format!("{}: no {r} file", super::ARCH)));
    if clips.is_empty() {
        return Err(Error("no recordings to enroll from".into()));
    }
    let conf = Config::read(&role("config")?)?;
    let tok = nextsycl_tok::Tokenizer::from_hf_json(&role("tokenizer")?).map_err(Error)?;
    let front = super::front::Front::load(&role("lexicon")?, &role("acronyms")?, &role("zh-rare")?)?;
    // the codes: the codec's encoder on the card for the recordings without them
    let tc = Instant::now();
    let codes = encode(files, gpu, clips)?;
    let codes_s = tc.elapsed().as_secs_f64();
    log(format!("{}: the recordings' codes ({} frames) in {codes_s:.1} s", super::ARCH, codes.iter().map(|c| c.len().to_string()).collect::<Vec<_>>().join(", ")));
    // the prompts (enroll.py's: the transcript's words joined by one space, the English lexicon's hints; no style)
    let mut lays = Vec::new();
    for c in clips {
        let lang = conf.languages.get(&c.lang).ok_or_else(|| Error(format!("language {}: not in the model's config", c.lang)))?;
        let mut text = c.text.split_whitespace().collect::<Vec<_>>().join(" ");
        if c.lang == "en" {
            text = front.en.apply(&text);
        }
        lays.push(super::layout(&conf, &super::template_ids(&tok, &front, &text, &c.lang), lang.id, &[])?);
    }
    let nmax = lays.iter().zip(&codes).map(|(l, c)| l.text.len() + c.len()).max().unwrap_or(0);
    let dev = GpuDev::new(gpu, std::env::var("NS_LIBRA_ENROL_MODE").ok().and_then(|v| v.parse().ok()).unwrap_or(0))?;
    // the activations: ~(24K + 16 n) floats a row a layer for 14 layers, and the gradients' work
    let need = BASE_BYTES + (nmax as u64) * (24_000 + 16 * nmax as u64) * 4 * 16 + (3u64 << 29);
    let (total, free) = gpu.memory()?;
    let free = free.unwrap_or(total);
    if need > free {
        return Err(Error(format!("enrolment needs about {:.1} GiB on {} (clips of up to {nmax} rows); {:.1} GiB are free", need as f64 / (1u64 << 30) as f64,
                                 gpu.name, free as f64 / (1u64 << 30) as f64)));
    }
    let shards = Shards::open(&[role("model")?])?;
    let tl = Instant::now();
    let w = Weights::load(&dev, &shards, conf.groups)?;
    for d in [&w.talker.d, &w.pred.d] {
        if !dev.supported(d.heads / d.kv, nmax.max(conf.groups)) {
            return Err(Error(format!("enrolment's kernels do not take {} / {} heads over {nmax} positions", d.heads, d.kv)));
        }
    }
    let fit = Fit::new(&dev, &w, nmax, o.residual)?;
    let made = lays.iter().zip(&codes).map(|(l, c)| fit.clip(&shards, l, c, conf.tts_pad, conf.eos)).collect::<Result<Vec<_>>>()?;
    gpu.sync()?;
    let load_s = tl.elapsed().as_secs_f64();
    log(format!("{}: the model in float32 and {} clip(s) on {} in {load_s:.1} s", super::ARCH, made.len(), gpu.name));
    let info: Vec<ClipInfo> = clips.iter().map(|c| ClipInfo { wav: c.wav.clone() }).collect();
    let (v, mut rep) = run(&fit, &made, &info, &conf, o, init_row, line)?;
    rep["device"] = json!(gpu.name);
    rep["codes_s"] = json!((codes_s * 10.0).round() / 10.0);
    rep["load_s"] = json!((load_s * 10.0).round() / 10.0);
    rep["total_s"] = json!((t0.elapsed().as_secs_f64() * 10.0).round() / 10.0);
    Ok((v, rep))
}

/// Each recording's 12 Hz codes [T][16]: its own when given, else the codec's encoder's on `gpu` (Qwen3-TTS's speech
/// tokenizer, as enroll.py's; the recording resampled to 24 kHz first)
pub fn encode(files: &nextsycl_audio::ModelFiles, gpu: &Arc<Gpu>, clips: &[ClipIn]) -> Result<Vec<Vec<Vec<i32>>>> {
    if clips.iter().all(|c| c.codes.is_some()) {
        return Ok(clips.iter().map(|c| c.codes.clone().unwrap_or_default()).collect());
    }
    nextsycl_core::use_kind("audio");
    let codec = files.get("codec").ok_or_else(|| Error(format!("{}: no codec file", super::ARCH)))?;
    let nsd = nextsycl_diffusion::kernels::Nsd::new(gpu)?;
    let enc = nextsycl_codec12hz::Encoder::load(gpu, &nextsycl_codec12hz::Weights::open(codec)?)?;
    clips.iter().map(|c| match &c.codes {
        Some(x) => Ok(x.clone()),
        None => enc.encode(&nsd, &nextsycl_codec12hz::resample(&c.samples, c.rate)),
    }).collect()
}

/// A .npy of `descr` ('<f4', '<i4') and `shape`, its data's bytes
fn write_npy(p: &Path, descr: &str, shape: &str, data: &[u8]) -> Result<()> {
    let mut head = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + head.len() + 1) % 64 != 0 {
        head.push(' ');
    }
    head.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((head.len() as u16).to_le_bytes());
    b.extend(head.as_bytes());
    b.extend(data);
    std::fs::write(p, b).map_err(|e| Error(format!("{}: {e}", p.display())))
}

/// A row as a float32 .npy [n]
pub fn write_row(p: &Path, v: &[f32]) -> Result<()> {
    write_npy(p, "<f4", &format!("({},)", v.len()), &crate::talker::bytes(v))
}

/// A clip's codes as an int32 .npy [T, groups]
pub fn write_codes(p: &Path, codes: &[Vec<i32>]) -> Result<()> {
    let w = codes.first().map_or(0, Vec::len);
    write_npy(p, "<i4", &format!("({}, {w})", codes.len()), &codes.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_row_file_reads_back() {
        let p = std::env::temp_dir().join(format!("lts-row-{}.npy", std::process::id()));
        super::write_row(&p, &[1.5, -2.0, 3.25]).unwrap();
        let (shape, v) = crate::check::read_npy(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!((shape, v), (vec![3], vec![1.5, -2.0, 3.25]));
    }
}

#[cfg(test)]
mod fit_tests {
    use super::*;
    use std::collections::HashMap;

    /// A random model's tensors (a tiny Libra: 2 talker layers of 256 - 2 / 1 heads of 128 -, 1 predictor layer of
    /// 128, 4 groups)
    struct Tiny(HashMap<String, (Vec<usize>, Vec<f32>)>);

    impl Source for Tiny {
        fn shape(&self, name: &str) -> Result<Vec<usize>> {
            self.0.get(name).map(|t| t.0.clone()).ok_or_else(|| Error(format!("no {name}")))
        }
        fn tensor(&self, name: &str) -> Result<Vec<f32>> {
            self.0.get(name).map(|t| t.1.clone()).ok_or_else(|| Error(format!("no {name}")))
        }
        fn rows(&self, name: &str, r0: usize, r1: usize) -> Result<Vec<f32>> {
            let (s, v) = self.0.get(name).ok_or_else(|| Error(format!("no {name}")))?;
            let w = s[1];
            Ok(v[r0 * w..r1 * w].to_vec())
        }
    }

    fn tiny() -> Tiny {
        let mut rng = Rng::new(7);
        let mut t = HashMap::new();
        let mut put = |name: String, shape: Vec<usize>, scale: f32, base: f32| {
            let n: usize = shape.iter().product();
            let v = (0..n).map(|_| base + scale * ((rng.next() >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0)).collect();
            t.insert(name, (shape, v));
        };
        let stack = |put: &mut dyn FnMut(String, Vec<usize>, f32, f32), p: &str, layers: usize, h: usize, heads: usize, kv: usize, ffn: usize, r: usize| {
            for l in 0..layers {
                let n = |x: &str| format!("{p}.{l}.{x}");
                for x in ["ln1", "ln2"] {
                    put(n(x), vec![h], 0.2, 1.0);
                }
                for x in ["qn", "kn"] {
                    put(n(x), vec![HD], 0.2, 1.0);
                }
                for (x, out, inp) in [("q", heads * HD, h), ("k", kv * HD, h), ("v", kv * HD, h), ("o", h, heads * HD), ("gate", ffn, h), ("up", ffn, h), ("down", h, ffn)] {
                    put(n(&format!("{x}.V")), vec![r, inp], 1.0 / (inp as f32).sqrt(), 0.0);
                    put(n(&format!("{x}.U")), vec![out, r], 1.0 / (r as f32).sqrt(), 0.0);
                }
            }
            put(format!("{p}.norm"), vec![h], 0.2, 1.0);
        };
        let (h, ph, g, vocab, pv) = (256, 128, 4, 40, 24);
        stack(&mut put, "talker", 2, h, 2, 1, 96, 16);
        stack(&mut put, "predictor", 1, ph, 2, 1, 64, 8);
        put("codec_emb.W".into(), vec![vocab, h], 1.0, 0.0);
        put("codec_head.W".into(), vec![vocab, h], 0.3, 0.0);
        put("pred_proj.W".into(), vec![ph, h], 0.1, 0.0);
        put("pred_proj.b".into(), vec![ph], 0.1, 0.0);
        for gi in 0..g - 1 {
            put(format!("pred_head.{gi}.V"), vec![8, ph], 0.3, 0.0);
            put(format!("pred_head.{gi}.U"), vec![pv, 8], 0.3, 0.0);
            put(format!("pred_emb.{gi}.A"), vec![pv, 8], 1.0, 0.0);
            put(format!("pred_emb.{gi}.B"), vec![8, h], 0.3, 0.0);
        }
        put("text_emb.A".into(), vec![50, 8], 1.0, 0.0);
        put("text_emb.B".into(), vec![8, h], 0.3, 0.0);
        put("fc1.W".into(), vec![h, h], 0.06, 0.0);
        put("fc1.b".into(), vec![h], 0.1, 0.0);
        put("fc2.W".into(), vec![h, h], 0.06, 0.0);
        put("fc2.b".into(), vec![h], 0.1, 0.0);
        Tiny(t)
    }

    fn setup(s: &Tiny) -> (Layout, Vec<Vec<i32>>) {
        let lay = Layout { text: vec![1, 2, 3, 4, 5, 6, 7], codec: vec![None, None, Some(30), Some(31), Some(VOICE_SLOT), Some(32), Some(33)] };
        let mut rng = Rng::new(3);
        let codes = (0..5).map(|_| (0..4).map(|g| rng.below(if g == 0 { 30 } else { 24 }) as i32).collect()).collect();
        let _ = s;
        (lay, codes)
    }

    #[test]
    fn the_voice_rows_gradient_is_the_losses_slope() {
        let s = tiny();
        let dev = CpuDev;
        let w = Weights::load(&dev, &s, 4).unwrap();
        let fit = Fit::new(&dev, &w, 16, 0.5).unwrap();
        let (lay, codes) = setup(&s);
        let c = fit.clip(&s, &lay, &codes, 9, 39).unwrap();
        let mut rng = Rng::new(11);
        let v: Vec<f32> = (0..256).map(|_| (rng.next() >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0).collect();
        let sub = [3usize, 0, 4];
        let (l, g) = fit.losses(&c, &v, Some(&sub)).unwrap();
        let g = g.unwrap();
        assert!(l.ce0 > 0.0 && l.ce_res > 0.0);
        let loss = |v: &[f32]| {
            let (l, _) = fit.losses(&c, v, Some(&sub)).unwrap();
            l.ce0 as f64 + 0.5 * l.ce_res as f64
        };
        // central differences along a few coordinates and one random direction
        let eps = 1e-2f32;
        let mut checked = 0;
        for k in [0usize, 17, 100, 255] {
            let (mut a, mut b) = (v.clone(), v.clone());
            a[k] += eps;
            b[k] -= eps;
            let fd = (loss(&a) - loss(&b)) / (2.0 * eps as f64);
            assert!((fd - g[k] as f64).abs() < 2e-3 + 0.03 * fd.abs(), "coordinate {k}: finite difference {fd}, gradient {}", g[k]);
            checked += 1;
        }
        let dir: Vec<f32> = (0..256).map(|_| (rng.next() >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0).collect();
        let (a, b): (Vec<f32>, Vec<f32>) = (v.iter().zip(&dir).map(|(x, d)| x + eps * d).collect(), v.iter().zip(&dir).map(|(x, d)| x - eps * d).collect());
        let fd = (loss(&a) - loss(&b)) / (2.0 * eps as f64);
        let an: f64 = g.iter().zip(&dir).map(|(x, d)| (*x * *d) as f64).sum();
        assert!((fd - an).abs() < 2e-3 + 0.02 * fd.abs(), "direction: finite difference {fd}, gradient {an}");
        assert_eq!(checked, 4);
    }

    #[test]
    fn reporting_reads_every_frame_and_matches_the_training_pass() {
        let s = tiny();
        let dev = CpuDev;
        let w = Weights::load(&dev, &s, 4).unwrap();
        let fit = Fit::new(&dev, &w, 16, 0.5).unwrap();
        let (lay, codes) = setup(&s);
        let c = fit.clip(&s, &lay, &codes, 9, 39).unwrap();
        let v = vec![0.1f32; 256];
        let (all, g) = fit.losses(&c, &v, None).unwrap();
        assert!(g.is_none());
        let (sub, _) = fit.losses(&c, &v, Some(&[0, 1, 2, 3, 4])).unwrap();
        assert!((all.ce0 - sub.ce0).abs() < 1e-5 && (all.ce_res - sub.ce_res).abs() < 1e-5, "{all:?} vs {sub:?}");
    }

    #[test]
    fn adam_is_torchs() {
        // torch.optim.Adam([p], lr=0.1) on p = [1, -2] with gradients [0.5, 0.25] then [-1, 2]
        let mut a = Adam::new(2);
        let mut p = vec![1.0f32, -2.0];
        a.step(&mut p, &[0.5, 0.25], 0.1);
        assert!((p[0] - 0.9).abs() < 1e-6 && (p[1] + 2.1).abs() < 1e-6, "{p:?}");
        a.step(&mut p, &[-1.0, 2.0], 0.1);
        // step 2: m = [-0.055, 0.2225], v = [0.00124975, 0.00405], bias-corrected m / sqrt(v) per torch
        let exp = |p0: f32, g1: f32, g2: f32| {
            let m = 0.9 * (0.1 * g1) + 0.1 * g2;
            let v = 0.999 * (0.001 * g1 * g1) + 0.001 * g2 * g2;
            p0 - 0.1 / (1.0 - 0.81) * m / (v.sqrt() / (1.0f32 - 0.998001).sqrt() + 1e-8)
        };
        assert!((p[0] - exp(0.9, 0.5, -1.0)).abs() < 1e-5 && (p[1] - exp(-2.1, 0.25, 2.0)).abs() < 1e-5, "{p:?}");
    }

    #[test]
    fn the_learning_rate_and_the_plans() {
        assert!((lr_at(0.01, 0, 100) - 0.01).abs() < 1e-7);
        assert!((lr_at(0.01, 50, 100) - 0.0055).abs() < 1e-6);
        let mut r = Rng::new(0);
        let p = step_plan(&mut r, &[100, 30, 200, 50], 3, 120);
        // clips until the frames run out: each with min(frames, 64) distinct frames of its own
        assert!(!p.is_empty() && p.iter().all(|(c, f)| *c < 3 && f.len() == [100, 30, 200][*c].min(64) && f.iter().all(|x| *x < [100, 30, 200][*c])));
        let mut f = p[0].1.clone();
        f.sort();
        f.dedup();
        assert_eq!(f.len(), p[0].1.len());
    }
}
