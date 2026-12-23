//! Voxtral TTS enrolment on the GPU: a saved voice's codes fitted to its recording through the codec's frozen decoder
//! (the open checkpoint has the decoder but no encoder, so the codes are searched for instead - the method of
//! reference/voxtraltts/enroll.py, docs/proposals/voxtral-encoderless-clone.md), in float32 on the card with the
//! backward pass written out (only the activations' gradients: the weights stay frozen, only the codes move).
//!
//! ```text
//!   per 80 ms frame: a continuous 256-d semantic vector z (the decoder sees it, or its nearest codeword of the
//!   semantic VQ codebook straight through) and 36 continuous acoustic values a (tanh, scaled to the 21 FSQ levels,
//!   rounded straight through)
//!   -> the decoder (codec.rs's, written out with its activations kept: a causal convolution, four stages of two
//!      ALiBi transformer layers with a transposed convolution after the first three, the output convolution)
//!   -> loss = L1 on the waveform + the multi-resolution STFT's spectral convergence and log magnitude (512 / 1024 /
//!      2048, magnitudes floored at 1e-4) + log-mel L1 (80 bins) [+ commit x |z - its codeword|^2 when quantized]
//!   -> its gradient back through the decoder to z and a; Adam (torch's) on the host
//!   a relaxed share of the steps first (the decoder sees z and the unrounded levels), then quantized
//! ```
//!
//! The math is written once over [`Dev`]: [`GpuDev`] runs it on the silo's kernels (kernels/audio/voxtraltts/silo/vxf.h:
//! oneMKL's float32 products, plain kernels for the norms, the windowed attention, the convolutions' columns, the
//! STFT's frames and the loss terms; the DFT is a product with its cosine and sine tables), [`CpuDev`] on the host in
//! plain Rust - what the unit tests check the gradient of by finite differences on a tiny random decoder, and what
//! [`check_kernels`] compares the GPU with.
#![allow(clippy::too_many_arguments, clippy::not_unsafe_ptr_arg_deref, clippy::needless_range_loop)]

use std::cell::UnsafeCell;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use serde_json::{json, Value};

use crate::ffi;
use crate::flow::{ACOUSTIC, LEVELS, SPECIAL};
use crate::weights::Weights;

type Pc = *const f32;
type Pm = *mut f32;

/// The STFT's magnitudes are floored here (a gated recording's digital silence would otherwise weigh most in the logs)
const FLOOR: f32 = 1e-4;
/// The mel spectrogram's floor before its log
const MEL_EPS: f32 = 1e-4;

/// The operations the fit is written in: row-major float32 on raw pointers into the device's memory (the codeword
/// indices as their bits in a float buffer)
pub trait Dev {
    type Buf;
    /// `n` floats, zeroed
    fn alloc(&self, n: usize) -> Result<Self::Buf>;
    fn p(&self, b: &Self::Buf) -> Pm;
    fn put(&self, b: &Self::Buf, at: usize, v: &[f32]) -> Result<()>;
    fn get(&self, b: &Self::Buf, at: usize, n: usize) -> Result<Vec<f32>>;
    fn get_i32(&self, b: &Self::Buf, at: usize, n: usize) -> Result<Vec<i32>> {
        Ok(self.get(b, at, n)?.into_iter().map(|x| x.to_bits() as i32).collect())
    }
    /// C = alpha op(A) op(B) + beta C
    fn gemm(&self, ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: Pc, lda: usize, b: Pc, ldb: usize, beta: f32, c: Pm, ldc: usize)
            -> Result<()>;
    fn rms(&self, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, eps: f32, y: Pm, ldy: usize, rstd: Pm) -> Result<()>;
    fn rms_bwd(&self, dy: Pc, ldy: usize, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, rstd: Pc, dx: Pm, ldd: usize, acc: bool) -> Result<()>;
    fn attn(&self, q: Pc, qs: usize, k: Pc, ks: usize, v: Pc, vs: usize, l: usize, h: usize, d: usize, w: usize, p: Pm, out: Pm) -> Result<()>;
    fn attn_bwd(&self, dout: Pc, q: Pc, qs: usize, k: Pc, ks: usize, v: Pc, vs: usize, p: Pc, l: usize, h: usize, d: usize, w: usize, ds: Pm, dq: Pm,
                dqs: usize, dk: Pm, dks: usize, dv: Pm, dvs: usize) -> Result<()>;
    fn swiglu(&self, gu: Pc, rows: usize, n: usize, act: Pm) -> Result<()>;
    fn swiglu_bwd(&self, dact: Pc, gu: Pc, rows: usize, n: usize, dgu: Pm) -> Result<()>;
    fn scale_add(&self, x: Pc, y: Pc, s: Pc, rows: usize, c: usize, out: Pm) -> Result<()>;
    fn scale(&self, y: Pc, s: Pc, rows: usize, c: usize, out: Pm) -> Result<()>;
    fn unfold(&self, x: Pc, l: usize, c: usize, k: usize, p: usize, reflect: bool, out: Pm) -> Result<()>;
    fn fold(&self, d: Pc, l: usize, c: usize, k: usize, p: usize, reflect: bool, dx: Pm) -> Result<()>;
    fn up_fold(&self, y: Pc, l: usize, c: usize, k: usize, s: usize, out: Pm) -> Result<()>;
    fn up_unfold(&self, dout: Pc, l: usize, c: usize, k: usize, s: usize, dy: Pm) -> Result<()>;
    fn frames(&self, x: Pc, n: usize, nn: usize, hop: usize, win: Pc, nf: usize, out: Pm) -> Result<()>;
    fn frames_bwd(&self, d: Pc, n: usize, nn: usize, hop: usize, win: Pc, nf: usize, dx: Pm, acc: bool) -> Result<()>;
    fn mag(&self, re: Pc, im: Pc, count: usize, floor: f32, out: Pm) -> Result<()>;
    fn mag_bwd(&self, re: Pc, im: Pc, dmag: Pc, count: usize, floor: f32, dre: Pm, dim: Pm) -> Result<()>;
    fn sum(&self, mode: i32, a: Pc, b: Pc, n: usize, eps: f32, out: Pm) -> Result<()>;
    fn grad(&self, mode: i32, a: Pc, b: Pc, n: usize, eps: f32, scale: f32, d: Pm, acc: bool) -> Result<()>;
    fn log(&self, a: Pc, n: usize, eps: f32, out: Pm) -> Result<()>;
    fn argmin(&self, d: Pc, ld: usize, rows: usize, n: usize, cbn: Pc, idx: Pm) -> Result<()>;
}

/// The silo's kernels on one GPU
pub struct GpuDev {
    pub gpu: Arc<Gpu>,
    k: &'static ffi::Vxf,
    /// the products' oneMKL compute mode (0 float32)
    pub mode: i32,
}

impl GpuDev {
    pub fn new(gpu: &Arc<Gpu>, mode: i32) -> Result<GpuDev> {
        Ok(GpuDev { gpu: gpu.clone(), k: ffi::vxf()?, mode })
    }

    /// Whether the kernels take heads of `head` and windows of `window`
    pub fn supported(&self, head: usize, window: usize) -> bool {
        // SAFETY: arithmetic only.
        unsafe { (self.k.supported)(head as i64, window as i64) == 1 }
    }
}

fn i(x: usize) -> i64 {
    x as i64
}

macro_rules! call {
    ($s:ident, $f:ident, $what:literal, $($a:expr),*) => {
        // SAFETY: device pointers into buffers the caller sized for the shapes named (vxf.h).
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
        b.write(at * 4, &crate::bytes(v))
    }
    fn get(&self, b: &DevBuf, at: usize, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0u8; n * 4];
        b.read(at * 4, &mut out)?;
        Ok(out.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn gemm(&self, ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: Pc, lda: usize, b: Pc, ldb: usize, beta: f32, c: Pm, ldc: usize)
            -> Result<()> {
        call!(self, gemm, "vxf gemm", ta as i32, tb as i32, i(m), i(n), i(k), alpha, a, i(lda), b, i(ldb), beta, c, i(ldc), self.mode)
    }
    fn rms(&self, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, eps: f32, y: Pm, ldy: usize, rstd: Pm) -> Result<()> {
        call!(self, rms, "vxf rms", x, i(ldx), i(rows), i(n), w, eps, y, i(ldy), rstd)
    }
    fn rms_bwd(&self, dy: Pc, ldy: usize, x: Pc, ldx: usize, rows: usize, n: usize, w: Pc, rstd: Pc, dx: Pm, ldd: usize, acc: bool) -> Result<()> {
        call!(self, rms_bwd, "vxf rms backward", dy, i(ldy), x, i(ldx), i(rows), i(n), w, rstd, dx, i(ldd), acc as i32)
    }
    fn attn(&self, q: Pc, qs: usize, k: Pc, ks: usize, v: Pc, vs: usize, l: usize, h: usize, d: usize, w: usize, p: Pm, out: Pm) -> Result<()> {
        call!(self, attn, "vxf attention", q, i(qs), k, i(ks), v, i(vs), i(l), i(h), i(d), i(w), p, out)
    }
    fn attn_bwd(&self, dout: Pc, q: Pc, qs: usize, k: Pc, ks: usize, v: Pc, vs: usize, p: Pc, l: usize, h: usize, d: usize, w: usize, ds: Pm, dq: Pm,
                dqs: usize, dk: Pm, dks: usize, dv: Pm, dvs: usize) -> Result<()> {
        call!(self, attn_bwd, "vxf attention backward", dout, q, i(qs), k, i(ks), v, i(vs), p, i(l), i(h), i(d), i(w), ds, dq, i(dqs), dk, i(dks), dv,
              i(dvs))
    }
    fn swiglu(&self, gu: Pc, rows: usize, n: usize, act: Pm) -> Result<()> {
        call!(self, swiglu, "vxf swiglu", gu, i(rows), i(n), act)
    }
    fn swiglu_bwd(&self, dact: Pc, gu: Pc, rows: usize, n: usize, dgu: Pm) -> Result<()> {
        call!(self, swiglu_bwd, "vxf swiglu backward", dact, gu, i(rows), i(n), dgu)
    }
    fn scale_add(&self, x: Pc, y: Pc, s: Pc, rows: usize, c: usize, out: Pm) -> Result<()> {
        call!(self, scale_add, "vxf scaled add", x, y, s, i(rows), i(c), out)
    }
    fn scale(&self, y: Pc, s: Pc, rows: usize, c: usize, out: Pm) -> Result<()> {
        call!(self, scale, "vxf scale", y, s, i(rows), i(c), out)
    }
    fn unfold(&self, x: Pc, l: usize, c: usize, k: usize, p: usize, reflect: bool, out: Pm) -> Result<()> {
        call!(self, unfold, "vxf unfold", x, i(l), i(c), i(k), i(p), reflect as i32, out)
    }
    fn fold(&self, d: Pc, l: usize, c: usize, k: usize, p: usize, reflect: bool, dx: Pm) -> Result<()> {
        call!(self, fold, "vxf fold", d, i(l), i(c), i(k), i(p), reflect as i32, dx)
    }
    fn up_fold(&self, y: Pc, l: usize, c: usize, k: usize, s: usize, out: Pm) -> Result<()> {
        call!(self, up_fold, "vxf up fold", y, i(l), i(c), i(k), i(s), out)
    }
    fn up_unfold(&self, dout: Pc, l: usize, c: usize, k: usize, s: usize, dy: Pm) -> Result<()> {
        call!(self, up_unfold, "vxf up unfold", dout, i(l), i(c), i(k), i(s), dy)
    }
    fn frames(&self, x: Pc, n: usize, nn: usize, hop: usize, win: Pc, nf: usize, out: Pm) -> Result<()> {
        call!(self, frames, "vxf frames", x, i(n), i(nn), i(hop), win, i(nf), out)
    }
    fn frames_bwd(&self, d: Pc, n: usize, nn: usize, hop: usize, win: Pc, nf: usize, dx: Pm, acc: bool) -> Result<()> {
        call!(self, frames_bwd, "vxf frames backward", d, i(n), i(nn), i(hop), win, i(nf), dx, acc as i32)
    }
    fn mag(&self, re: Pc, im: Pc, count: usize, floor: f32, out: Pm) -> Result<()> {
        call!(self, mag, "vxf magnitude", re, im, i(count), floor, out)
    }
    fn mag_bwd(&self, re: Pc, im: Pc, dmag: Pc, count: usize, floor: f32, dre: Pm, dim: Pm) -> Result<()> {
        call!(self, mag_bwd, "vxf magnitude backward", re, im, dmag, i(count), floor, dre, dim)
    }
    fn sum(&self, mode: i32, a: Pc, b: Pc, n: usize, eps: f32, out: Pm) -> Result<()> {
        call!(self, sum, "vxf sum", mode, a, b, i(n), eps, out)
    }
    fn grad(&self, mode: i32, a: Pc, b: Pc, n: usize, eps: f32, scale: f32, d: Pm, acc: bool) -> Result<()> {
        call!(self, grad, "vxf gradient", mode, a, b, i(n), eps, scale, d, acc as i32)
    }
    fn log(&self, a: Pc, n: usize, eps: f32, out: Pm) -> Result<()> {
        call!(self, log, "vxf log", a, i(n), eps, out)
    }
    fn argmin(&self, d: Pc, ld: usize, rows: usize, n: usize, cbn: Pc, idx: Pm) -> Result<()> {
        call!(self, argmin, "vxf nearest codeword", d, i(ld), i(rows), i(n), cbn, idx.cast())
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
unsafe fn ad(p: Pm, i: usize, v: f32) {
    unsafe { *p.add(i) += v }
}

fn sgn(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// A padded position's source row (P rows ahead: the first repeated, or mirrored without the edge)
fn src(u: usize, p: usize, reflect: bool) -> usize {
    if u >= p {
        u - p
    } else if reflect {
        p - u
    } else {
        0
    }
}

/// torch's reflect padding of a signal of n: position m (may be outside) to the sample read
fn refl(m: isize, n: usize) -> usize {
    let n = n as isize;
    (if m < 0 { -m } else if m >= n { 2 * (n - 1) - m } else { m }) as usize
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
                    let mut s = 0.0f64;
                    for x in 0..k {
                        let av = if ta { rd(a, x * lda + r) } else { rd(a, r * lda + x) };
                        let bv = if tb { rd(b, col * ldb + x) } else { rd(b, x * ldb + col) };
                        s += av as f64 * bv as f64;
                    }
                    let o = if beta == 0.0 { 0.0 } else { beta * rd(c, r * ldc + col) };
                    wr(c, r * ldc + col, o + alpha * s as f32);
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
    fn attn(&self, q: Pc, qs: usize, k: Pc, ks: usize, v: Pc, vs: usize, l: usize, h: usize, d: usize, w: usize, p: Pm, out: Pm) -> Result<()> {
        let scale = 1.0 / (d as f32).sqrt();
        let s = w + 1;
        // SAFETY: see rd.
        unsafe {
            for i in 0..l {
                for hh in 0..h {
                    let slope = (-8.0 * hh as f32 / h as f32).exp2();
                    let j0 = i.saturating_sub(w);
                    let sc: Vec<f32> = (j0..=i).map(|j| {
                        (0..d).map(|x| rd(q, i * qs + hh * d + x) * rd(k, j * ks + hh * d + x)).sum::<f32>() * scale + slope * (j as f32 - i as f32)
                    }).collect();
                    let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let e: Vec<f32> = sc.iter().map(|x| (x - mx).exp()).collect();
                    let sum: f32 = e.iter().sum();
                    for t in 0..s {
                        let j = i as isize - w as isize + t as isize;
                        wr(p, (i * h + hh) * s + t, if j >= j0 as isize { e[j as usize - j0] / sum } else { 0.0 });
                    }
                    for x in 0..d {
                        let o: f32 = (j0..=i).map(|j| e[j - j0] / sum * rd(v, j * vs + hh * d + x)).sum();
                        wr(out, i * h * d + hh * d + x, o);
                    }
                }
            }
        }
        Ok(())
    }
    fn attn_bwd(&self, dout: Pc, q: Pc, qs: usize, k: Pc, ks: usize, v: Pc, vs: usize, p: Pc, l: usize, h: usize, d: usize, w: usize, ds: Pm, dq: Pm,
                dqs: usize, dk: Pm, dks: usize, dv: Pm, dvs: usize) -> Result<()> {
        let scale = 1.0 / (d as f32).sqrt();
        let s = w + 1;
        // SAFETY: see rd.
        unsafe {
            for j in 0..l {
                for x in 0..h * d {
                    wr(dk, j * dks + x, 0.0);
                    wr(dv, j * dvs + x, 0.0);
                }
            }
            for i in 0..l {
                for hh in 0..h {
                    let j0 = i.saturating_sub(w);
                    let pr = (i * h + hh) * s;
                    let slot = |j: usize| j + w - i;
                    let dp: Vec<f32> = (j0..=i).map(|j| (0..d).map(|x| rd(dout, i * h * d + hh * d + x) * rd(v, j * vs + hh * d + x)).sum()).collect();
                    let di: f32 = (j0..=i).map(|j| rd(p, pr + slot(j)) * dp[j - j0]).sum();
                    for t in 0..s {
                        wr(ds, pr + t, 0.0);
                    }
                    for j in j0..=i {
                        let g = rd(p, pr + slot(j)) * (dp[j - j0] - di);
                        wr(ds, pr + slot(j), g);
                        for x in 0..d {
                            ad(dk, j * dks + hh * d + x, g * scale * rd(q, i * qs + hh * d + x));
                            ad(dv, j * dvs + hh * d + x, rd(p, pr + slot(j)) * rd(dout, i * h * d + hh * d + x));
                        }
                    }
                    for x in 0..d {
                        let a: f32 = (j0..=i).map(|j| rd(ds, pr + slot(j)) * rd(k, j * ks + hh * d + x)).sum();
                        wr(dq, i * dqs + hh * d + x, a * scale);
                    }
                }
            }
        }
        Ok(())
    }
    fn swiglu(&self, gu: Pc, rows: usize, n: usize, act: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..rows {
                for i in 0..n {
                    let x = rd(gu, r * 2 * n + i);
                    wr(act, r * n + i, x / (1.0 + (-x).exp()) * rd(gu, r * 2 * n + n + i));
                }
            }
        }
        Ok(())
    }
    fn swiglu_bwd(&self, dact: Pc, gu: Pc, rows: usize, n: usize, dgu: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..rows {
                for i in 0..n {
                    let (x, u, d) = (rd(gu, r * 2 * n + i), rd(gu, r * 2 * n + n + i), rd(dact, r * n + i));
                    let s = 1.0 / (1.0 + (-x).exp());
                    wr(dgu, r * 2 * n + i, d * u * s * (1.0 + x * (1.0 - s)));
                    wr(dgu, r * 2 * n + n + i, d * x * s);
                }
            }
        }
        Ok(())
    }
    fn scale_add(&self, x: Pc, y: Pc, s: Pc, rows: usize, c: usize, out: Pm) -> Result<()> {
        // SAFETY: see rd.
        (0..rows * c).for_each(|i| unsafe { wr(out, i, rd(x, i) + rd(s, i % c) * rd(y, i)) });
        Ok(())
    }
    fn scale(&self, y: Pc, s: Pc, rows: usize, c: usize, out: Pm) -> Result<()> {
        // SAFETY: see rd.
        (0..rows * c).for_each(|i| unsafe { wr(out, i, rd(s, i % c) * rd(y, i)) });
        Ok(())
    }
    fn unfold(&self, x: Pc, l: usize, c: usize, k: usize, p: usize, reflect: bool, out: Pm) -> Result<()> {
        let t_n = l + p + 1 - k;
        // SAFETY: see rd.
        unsafe {
            for t in 0..t_n {
                for ch in 0..c {
                    for kk in 0..k {
                        wr(out, (t * c + ch) * k + kk, rd(x, src(t + kk, p, reflect) * c + ch));
                    }
                }
            }
        }
        Ok(())
    }
    fn fold(&self, d: Pc, l: usize, c: usize, k: usize, p: usize, reflect: bool, dx: Pm) -> Result<()> {
        let t_n = l + p + 1 - k;
        // SAFETY: see rd.
        unsafe {
            (0..l * c).for_each(|i| wr(dx, i, 0.0));
            for t in 0..t_n {
                for ch in 0..c {
                    for kk in 0..k {
                        ad(dx, src(t + kk, p, reflect) * c + ch, rd(d, (t * c + ch) * k + kk));
                    }
                }
            }
        }
        Ok(())
    }
    fn up_fold(&self, y: Pc, l: usize, c: usize, k: usize, s: usize, out: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            (0..s * l * c).for_each(|i| wr(out, i, 0.0));
            for t in 0..l {
                for ch in 0..c {
                    for kk in 0..k {
                        if t * s + kk < s * l {
                            ad(out, (t * s + kk) * c + ch, rd(y, t * c * k + ch * k + kk));
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn up_unfold(&self, dout: Pc, l: usize, c: usize, k: usize, s: usize, dy: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for t in 0..l {
                for ch in 0..c {
                    for kk in 0..k {
                        let to = t * s + kk;
                        wr(dy, t * c * k + ch * k + kk, if to < s * l { rd(dout, to * c + ch) } else { 0.0 });
                    }
                }
            }
        }
        Ok(())
    }
    fn frames(&self, x: Pc, n: usize, nn: usize, hop: usize, win: Pc, nf: usize, out: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for f in 0..nf {
                for j in 0..nn {
                    wr(out, f * nn + j, rd(win, j) * rd(x, refl((f * hop + j) as isize - (nn / 2) as isize, n)));
                }
            }
        }
        Ok(())
    }
    fn frames_bwd(&self, d: Pc, n: usize, nn: usize, hop: usize, win: Pc, nf: usize, dx: Pm, acc: bool) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            if !acc {
                (0..n).for_each(|i| wr(dx, i, 0.0));
            }
            for f in 0..nf {
                for j in 0..nn {
                    ad(dx, refl((f * hop + j) as isize - (nn / 2) as isize, n), rd(win, j) * rd(d, f * nn + j));
                }
            }
        }
        Ok(())
    }
    fn mag(&self, re: Pc, im: Pc, count: usize, floor: f32, out: Pm) -> Result<()> {
        // SAFETY: see rd.
        (0..count).for_each(|i| unsafe { wr(out, i, (rd(re, i).powi(2) + rd(im, i).powi(2)).sqrt().max(floor)) });
        Ok(())
    }
    fn mag_bwd(&self, re: Pc, im: Pc, dmag: Pc, count: usize, floor: f32, dre: Pm, dim: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for i in 0..count {
                let (a, b) = (rd(re, i), rd(im, i));
                let m = (a * a + b * b).sqrt();
                let s = if m > floor { rd(dmag, i) / m } else { 0.0 };
                wr(dre, i, s * a);
                wr(dim, i, s * b);
            }
        }
        Ok(())
    }
    fn sum(&self, mode: i32, a: Pc, b: Pc, n: usize, eps: f32, out: Pm) -> Result<()> {
        // SAFETY: see rd.
        let s: f64 = (0..n).map(|i| unsafe {
            let x = if mode == 2 { (rd(a, i) + eps).ln() - rd(b, i) } else { rd(a, i) - rd(b, i) };
            (if mode == 1 { x * x } else { x.abs() }) as f64
        }).sum();
        // SAFETY: see rd.
        unsafe { wr(out, 0, s as f32) };
        Ok(())
    }
    fn grad(&self, mode: i32, a: Pc, b: Pc, n: usize, eps: f32, scale: f32, d: Pm, acc: bool) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for i in 0..n {
                let (x, y) = (rd(a, i), rd(b, i));
                let v = scale * match mode {
                    0 => sgn(x - y),
                    1 => x - y,
                    _ => sgn((x + eps).ln() - y) / (x + eps),
                };
                wr(d, i, if acc { rd(d, i) + v } else { v });
            }
        }
        Ok(())
    }
    fn log(&self, a: Pc, n: usize, eps: f32, out: Pm) -> Result<()> {
        // SAFETY: see rd.
        (0..n).for_each(|i| unsafe { wr(out, i, (rd(a, i) + eps).ln()) });
        Ok(())
    }
    fn argmin(&self, d: Pc, ld: usize, rows: usize, n: usize, cbn: Pc, idx: Pm) -> Result<()> {
        // SAFETY: see rd.
        unsafe {
            for r in 0..rows {
                let (mut best, mut bi) = (f32::INFINITY, 0usize);
                for j in 0..n {
                    let v = rd(cbn, j) - 2.0 * rd(d, r * ld + j);
                    if v < best {
                        best = v;
                        bi = j;
                    }
                }
                wr(idx, r, f32::from_bits(bi as u32));
            }
        }
        Ok(())
    }
}

/// The decoder's sizes
#[derive(Clone, Debug, PartialEq)]
pub struct Dims {
    pub dim: usize,
    pub heads: usize,
    pub head: usize,
    pub ffn: usize,
    /// the semantic vector's width, the acoustic values a frame, the semantic codebook's size
    pub sdim: usize,
    pub acoustic: usize,
    pub codes: usize,
    /// the first and the output convolution's kernels, the samples a decoder row
    pub k0: usize,
    pub kout: usize,
    pub patch: usize,
    /// the transposed convolutions after the first three stages: (kernel, stride)
    pub ups: Vec<(usize, usize)>,
    /// layers a stage, and each stage's attention window (keys back)
    pub layers: Vec<usize>,
    pub windows: Vec<usize>,
    pub eps: f32,
    pub qk_eps: f32,
}

impl Dims {
    fn c0(&self) -> usize {
        self.sdim + self.acoustic
    }
    /// Decoder rows a frame at stage s (1, 2, 4, 8)
    fn up_to(&self, s: usize) -> usize {
        self.ups[..s].iter().map(|u| u.1).product()
    }
    /// Samples a frame
    pub fn frame(&self) -> usize {
        self.patch * self.up_to(self.ups.len())
    }
}

/// One transformer layer's weights (host, float32, PyTorch's order)
pub struct HostLayer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub attn_scale: Vec<f32>,
    pub ffn_scale: Vec<f32>,
    /// [3 dim, dim] (q, k, v), [dim, dim], [2 ffn, dim] (gate, up), [dim, ffn]
    pub qkv: Vec<f32>,
    pub o: Vec<f32>,
    pub gu: Vec<f32>,
    pub down: Vec<f32>,
}

/// The decoder's weights on the host, float32
pub struct HostDecoder {
    pub d: Dims,
    /// the semantic codebook [codes, sdim]
    pub cb: Vec<f32>,
    /// [dim, c0, k0], the transposed convolutions [dim (in), dim (out), k], the output [patch, dim, kout]
    pub conv0: Vec<f32>,
    pub ups: Vec<Vec<f32>>,
    pub out: Vec<f32>,
    pub stages: Vec<Vec<HostLayer>>,
}

fn ints(s: &str) -> Result<Vec<usize>> {
    s.split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("{s:?}: a list of whole numbers expected")))).collect()
}

impl HostDecoder {
    /// From the model's GGUF (codec.rs's tensors and checks), expanded to float32
    pub fn from_gguf(f: &Weights) -> Result<HostDecoder> {
        let strides = ints(&f.text("codec.conv_strides").unwrap_or_else(|| "1,2,2,2".into()))?;
        let kernels = ints(&f.text("codec.conv_kernels").unwrap_or_else(|| "3,4,4,4".into()))?;
        let lengths = ints(&f.text("codec.tfm_lengths").unwrap_or_else(|| "2,2,2,2".into()))?;
        let (dim, heads, head, sdim, patch) = (f.num("codec.dim")? as usize, f.num("codec.n_heads")? as usize, f.num("codec.head_dim")? as usize,
                                               f.num("codec.semantic_dim")? as usize, f.num("codec.patch_size")? as usize);
        if strides.len() != 4 || strides[0] != 1 || kernels.len() != 4 || lengths.len() != 4 || f.num("codec.acoustic_dim")? as usize != ACOUSTIC
            || f.num("codec.n_kv_heads")? as usize != heads || heads * head != dim {
            return Err(Error(format!("a codec of strides {strides:?}, kernels {kernels:?}, stages {lengths:?}: not the one enrolment fits through")));
        }
        let codes = f.num("semantic_codebook_size")? as usize;
        let cb = f.all("codec.semantic_cb.weight")?;
        if cb.len() != codes * sdim {
            return Err(Error(format!("codec.semantic_cb: {} values, [{codes}, {sdim}] expected", cb.len())));
        }
        let shaped = |name: &str, want: &[u64]| -> Result<Vec<f32>> {
            let s = &f.tensor(name)?.shape;
            if s.as_slice() != want {
                return Err(Error(format!("{name}: {s:?}, {want:?} expected")));
            }
            f.all(name)
        };
        let conv0 = shaped("codec.dec.conv.0.weight", &[dim as u64, (sdim + ACOUSTIC) as u64, kernels[0] as u64])?;
        let mut ups = Vec::new();
        for i in 1..4 {
            ups.push(shaped(&format!("codec.dec.conv.{i}.weight"), &[dim as u64, dim as u64, kernels[i] as u64])?);
        }
        let mut stages = Vec::new();
        for (s, n) in lengths.iter().enumerate() {
            let mut layers = Vec::new();
            for l in 0..*n {
                let p = |x: &str| format!("codec.dec.tfm.{s}.blk.{l}.{x}");
                let cat = |names: &[&str]| -> Result<Vec<f32>> { Ok(names.iter().map(|n| f.all(&p(n))).collect::<Result<Vec<_>>>()?.concat()) };
                layers.push(HostLayer {
                    attn_norm: f.all(&p("attn_norm.weight"))?,
                    ffn_norm: f.all(&p("ffn_norm.weight"))?,
                    q_norm: f.all(&p("q_norm.weight"))?,
                    k_norm: f.all(&p("k_norm.weight"))?,
                    attn_scale: f.all(&p("attn_scale"))?,
                    ffn_scale: f.all(&p("ffn_scale"))?,
                    qkv: cat(&["attn_q.weight", "attn_k.weight", "attn_v.weight"])?,
                    o: f.all(&p("attn_o.weight"))?,
                    gu: cat(&["ffn_gate.weight", "ffn_up.weight"])?,
                    down: f.all(&p("ffn_down.weight"))?,
                });
            }
            stages.push(layers);
        }
        let ffn = stages[0][0].gu.len() / dim / 2;
        let so = f.tensor("codec.output.weight")?.shape.clone();
        if so.len() != 3 || so[0] as usize != patch || so[1] as usize != dim {
            return Err(Error(format!("codec.output: {so:?}")));
        }
        let out = f.all("codec.output.weight")?;
        let w0 = f.num("codec.attn_window")? as usize;
        let up = strides[1..].iter().product::<usize>();
        let windows: Vec<usize> = (0..4).map(|s| w0 / up * strides[1..=s].iter().product::<usize>()).collect();
        let d = Dims { dim, heads, head, ffn, sdim, acoustic: ACOUSTIC, codes, k0: kernels[0], kout: so[2] as usize, patch,
                       ups: (1..4).map(|i| (kernels[i], strides[i])).collect(), layers: lengths, windows, eps: f.num("codec.norm_eps")? as f32,
                       qk_eps: f.num("codec.qk_norm_eps")? as f32 };
        let h = HostDecoder { d, cb, conv0, ups, out, stages };
        h.check()?;
        Ok(h)
    }

    /// Every tensor the size its dims say
    pub fn check(&self) -> Result<()> {
        let d = &self.d;
        let mut bad = Vec::new();
        let mut want = |what: String, have: usize, n: usize| {
            if have != n {
                bad.push(format!("{what}: {have} values, {n} expected"));
            }
        };
        want("codebook".into(), self.cb.len(), d.codes * d.sdim);
        want("conv0".into(), self.conv0.len(), d.dim * d.c0() * d.k0);
        want("output".into(), self.out.len(), d.patch * d.dim * d.kout);
        for (i, (w, (k, _))) in self.ups.iter().zip(&d.ups).enumerate() {
            want(format!("up {i}"), w.len(), d.dim * d.dim * k);
        }
        for (s, layers) in self.stages.iter().enumerate() {
            for (l, y) in layers.iter().enumerate() {
                for (n, v, sz) in [("qkv", &y.qkv, 3 * d.dim * d.dim), ("o", &y.o, d.dim * d.dim), ("gu", &y.gu, 2 * d.ffn * d.dim), ("down", &y.down, d.dim * d.ffn),
                                   ("attn_norm", &y.attn_norm, d.dim), ("ffn_norm", &y.ffn_norm, d.dim), ("q_norm", &y.q_norm, d.dim),
                                   ("k_norm", &y.k_norm, d.dim), ("attn_scale", &y.attn_scale, d.dim), ("ffn_scale", &y.ffn_scale, d.dim)] {
                    want(format!("stage {s} layer {l} {n}"), v.len(), sz);
                }
            }
        }
        if d.ups.len() + 1 != d.layers.len() || d.windows.len() != d.layers.len() || self.stages.len() != d.layers.len() {
            bad.push("stages, windows and upsamplings do not agree".into());
        }
        if bad.is_empty() { Ok(()) } else { Err(Error(bad.join("; "))) }
    }
}

struct Layer<B> {
    attn_norm: B,
    ffn_norm: B,
    q_norm: B,
    k_norm: B,
    attn_scale: B,
    ffn_scale: B,
    qkv: B,
    o: B,
    gu: B,
    down: B,
}

/// The decoder's weights on the device
pub struct Decoder<B> {
    pub d: Dims,
    /// the codebook on the host (the codes' rows) and on the device with its squared norms (the nearest-codeword search)
    pub cb: Vec<f32>,
    cb_dev: B,
    cbn: B,
    conv0: B,
    ups: Vec<B>,
    out: B,
    stages: Vec<Vec<Layer<B>>>,
}

fn up<D: Dev>(dev: &D, v: &[f32]) -> Result<D::Buf> {
    let b = dev.alloc(v.len())?;
    dev.put(&b, 0, v)?;
    Ok(b)
}

impl<B> Decoder<B> {
    pub fn load<D: Dev<Buf = B>>(dev: &D, h: &HostDecoder) -> Result<Decoder<B>> {
        h.check()?;
        let d = &h.d;
        let cbn: Vec<f32> = h.cb.chunks(d.sdim).map(|r| r.iter().map(|x| x * x).sum()).collect();
        let mut stages = Vec::new();
        for layers in &h.stages {
            let mut out = Vec::new();
            for y in layers {
                out.push(Layer { attn_norm: up(dev, &y.attn_norm)?, ffn_norm: up(dev, &y.ffn_norm)?, q_norm: up(dev, &y.q_norm)?, k_norm: up(dev, &y.k_norm)?,
                                 attn_scale: up(dev, &y.attn_scale)?, ffn_scale: up(dev, &y.ffn_scale)?, qkv: up(dev, &y.qkv)?, o: up(dev, &y.o)?,
                                 gu: up(dev, &y.gu)?, down: up(dev, &y.down)? });
            }
            stages.push(out);
        }
        Ok(Decoder { d: d.clone(), cb: h.cb.clone(), cb_dev: up(dev, &h.cb)?, cbn: up(dev, &cbn)?, conv0: up(dev, &h.conv0)?,
                     ups: h.ups.iter().map(|w| up(dev, w)).collect::<Result<_>>()?, out: up(dev, &h.out)?, stages })
    }
}

/// What one layer keeps for its backward pass
struct Acts<B> {
    window: usize,
    x_mid: B,
    qkv: B,
    qkn: B,
    p: B,
    r1: B,
    r2: B,
    rq: B,
    rk: B,
    gu: B,
}

/// One resolution of the STFT loss: its tables, the recording's magnitudes and the work
struct Res<B> {
    nn: usize,
    hop: usize,
    nf: usize,
    nb: usize,
    win: B,
    cos: B,
    sin: B,
    ref_mag: B,
    ref_log: B,
    ref_norm: f32,
    fr: B,
    re: B,
    im: B,
    mag: B,
    dmag: B,
}

/// The mel term on one of the resolutions
struct Mel<B> {
    res: usize,
    bins: usize,
    basis: B,
    ref_log: B,
    mel: B,
    dmel: B,
}

/// The loss's parts (enroll.py's names)
#[derive(Clone, Copy, Debug, Default)]
pub struct Parts {
    pub wave: f32,
    pub stft: f32,
    pub mel: f32,
    /// the weighted sum
    pub total: f32,
}

impl Parts {
    pub fn total(&self) -> f32 {
        self.total
    }
    fn json(&self) -> Value {
        json!({"wave": self.wave, "stft": self.stft, "mel": self.mel})
    }
}

/// The losses' settings: the STFT's resolutions (n_fft, hop) and the mel term's (n_fft of one of them, its bins)
#[derive(Clone, Debug)]
pub struct LossSpec {
    pub res: Vec<(usize, usize)>,
    pub mel: (usize, usize),
    pub rate: f64,
    /// the terms' weights: waveform, STFT, mel
    pub w: [f32; 3],
}

impl Default for LossSpec {
    /// enroll.py's: 512 / 1024 / 2048 with hops of a quarter, 80 mel bins on 1024, 24 kHz
    fn default() -> LossSpec {
        LossSpec { res: vec![(512, 128), (1024, 256), (2048, 512)], mel: (1024, 80), rate: crate::RATE as f64, w: [1.0; 3] }
    }
}

/// enroll.py's mel filterbank [bins, n_fft / 2 + 1]: triangles on the HTK mel scale, unnormalised
pub fn mel_basis(n_fft: usize, bins: usize, rate: f64) -> Vec<f32> {
    let hz2mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel2hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let nb = n_fft / 2 + 1;
    let freqs: Vec<f64> = (0..nb).map(|i| rate / 2.0 * i as f64 / (nb - 1) as f64).collect();
    let (m0, m1) = (hz2mel(0.0), hz2mel(rate / 2.0));
    let pts: Vec<f64> = (0..bins + 2).map(|i| mel2hz(m0 + (m1 - m0) * i as f64 / (bins + 1) as f64)).collect();
    let mut fb = vec![0f32; bins * nb];
    for i in 0..bins {
        let (lo, c, hi) = (pts[i], pts[i + 1], pts[i + 2]);
        for (j, f) in freqs.iter().enumerate() {
            fb[i * nb + j] = ((f - lo) / (c - lo)).min((hi - f) / (hi - c)).max(0.0) as f32;
        }
    }
    fb
}

/// torch.hann_window (periodic) and the one-sided DFT's tables [N, N / 2 + 1]: cos, -sin (re = frames . cos, im = frames . sin)
fn dft_tables(nn: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let nb = nn / 2 + 1;
    let win = (0..nn).map(|j| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / nn as f64).cos()) as f32).collect();
    let (mut c, mut s) = (vec![0f32; nn * nb], vec![0f32; nn * nb]);
    for j in 0..nn {
        for k in 0..nb {
            // (j k mod N) keeps the angle small, so the tables are exact to float32
            let a = 2.0 * std::f64::consts::PI * ((j * k) % nn) as f64 / nn as f64;
            c[j * nb + k] = a.cos() as f32;
            s[j * nb + k] = -a.sin() as f32;
        }
    }
    (win, c, s)
}

/// The fit's state on a device: the decoder, every layer's kept activations for a clip of `frames`, the work, the losses
pub struct Fit<'a, D: Dev> {
    pub dev: &'a D,
    pub dec: &'a Decoder<D::Buf>,
    pub frames: usize,
    /// rows a stage; the stage inputs and layer outputs, in order (conv0's, each layer's, each upsampling's)
    rows: Vec<usize>,
    xs: Vec<D::Buf>,
    acts: Vec<Acts<D::Buf>>,
    x0: D::Buf,
    u0: D::Buf,
    uo: D::Buf,
    yup: D::Buf,
    h: D::Buf,
    att: D::Buf,
    tmp: D::Buf,
    act: D::Buf,
    dgu: D::Buf,
    dqkv: D::Buf,
    dqk: D::Buf,
    ds: D::Buf,
    dh: D::Buf,
    dx: D::Buf,
    dx2: D::Buf,
    dx0: D::Buf,
    /// the waveform [frames x frame] and its gradient
    pub wave: D::Buf,
    dwave: D::Buf,
    /// the recording and the losses' state
    ref_wave: D::Buf,
    res: Vec<Res<D::Buf>>,
    mel: Mel<D::Buf>,
    sums: D::Buf,
    w: [f32; 3],
    /// the nearest-codeword search: z, its products with the codebook, the indices
    z: D::Buf,
    zd: D::Buf,
    idx: D::Buf,
}

fn o(p: Pm, at: usize) -> Pm {
    p.wrapping_add(at)
}

impl<'a, D: Dev> Fit<'a, D> {
    /// The state for a recording of `reference.len()` samples (a whole number of frames)
    pub fn new(dev: &'a D, dec: &'a Decoder<D::Buf>, reference: &[f32], spec: &LossSpec) -> Result<Fit<'a, D>> {
        let d = &dec.d;
        let fr = d.frame();
        if reference.is_empty() || !reference.len().is_multiple_of(fr) {
            return Err(Error(format!("a recording of whole frames ({fr} samples each) expected, not {} samples", reference.len())));
        }
        let frames = reference.len() / fr;
        let n = reference.len();
        let rows: Vec<usize> = (0..d.layers.len()).map(|s| frames * d.up_to(s)).collect();
        let rmax = *rows.last().unwrap_or(&frames);
        let (dm, f) = (d.dim, d.ffn);
        let al = |k: usize| dev.alloc(k);
        let mut xs = vec![al(frames * dm)?];
        let mut acts = Vec::new();
        for (s, layers) in d.layers.iter().enumerate() {
            let r = rows[s];
            for _ in 0..*layers {
                acts.push(Acts { window: d.windows[s], x_mid: al(r * dm)?, qkv: al(r * 3 * dm)?, qkn: al(r * 2 * dm)?, p: al(r * d.heads * (d.windows[s] + 1))?,
                                 r1: al(r)?, r2: al(r)?, rq: al(r)?, rk: al(r)?, gu: al(r * 2 * f)? });
                xs.push(al(r * dm)?);
            }
            if s + 1 < d.layers.len() {
                xs.push(al(rows[s + 1] * dm)?);
            }
        }
        let upmax = d.ups.iter().enumerate().map(|(s, (k, _))| rows[s] * dm * k).max().unwrap_or(1);
        let smax = d.windows.iter().max().copied().unwrap_or(0) + 1;
        if n <= spec.res.iter().map(|r| r.0 / 2).max().unwrap_or(0) {
            return Err(Error(format!("a recording of {n} samples is shorter than half the STFT's widest frame")));
        }
        let mut res = Vec::new();
        for &(nn, hop) in &spec.res {
            let (win, c, s) = dft_tables(nn);
            let (nf, nb) = (1 + n / hop, nn / 2 + 1);
            res.push(Res { nn, hop, nf, nb, win: up(dev, &win)?, cos: up(dev, &c)?, sin: up(dev, &s)?, ref_mag: al(nf * nb)?, ref_log: al(nf * nb)?, ref_norm: 0.0,
                           fr: al(nf * nn)?, re: al(nf * nb)?, im: al(nf * nb)?, mag: al(nf * nb)?, dmag: al(nf * nb)? });
        }
        let mi = spec.res.iter().position(|r| r.0 == spec.mel.0).ok_or_else(|| Error("the mel term's n_fft is not one of the STFT's".into()))?;
        let nf = res[mi].nf;
        let mel = Mel { res: mi, bins: spec.mel.1, basis: up(dev, &mel_basis(spec.mel.0, spec.mel.1, spec.rate))?, ref_log: al(nf * spec.mel.1)?,
                        mel: al(nf * spec.mel.1)?, dmel: al(nf * spec.mel.1)? };
        let mut fit = Fit {
            dev, dec, frames, rows, xs, acts,
            x0: al(frames * d.c0())?, u0: al(frames * d.c0() * d.k0)?, uo: al(rmax * dm * d.kout)?, yup: al(upmax)?,
            h: al(rmax * dm)?, att: al(rmax * dm)?, tmp: al(rmax * dm)?, act: al(rmax * f)?, dgu: al(rmax * 2 * f)?, dqkv: al(rmax * 3 * dm)?,
            dqk: al(rmax * 2 * dm)?, ds: al(rmax * d.heads * smax)?, dh: al(rmax * dm)?, dx: al(rmax * dm)?, dx2: al(rmax * dm)?, dx0: al(frames * d.c0())?,
            wave: al(n)?, dwave: al(n)?, ref_wave: up(dev, reference)?, res, mel, sums: al(8)?, w: spec.w,
            z: al(frames * d.sdim)?, zd: al(frames * d.codes)?, idx: al(frames)?,
        };
        fit.reference()?;
        Ok(fit)
    }

    fn p(&self, b: &D::Buf) -> Pm {
        self.dev.p(b)
    }

    /// Samples of the clip
    pub fn samples(&self) -> usize {
        self.frames * self.dec.d.frame()
    }

    /// The recording's magnitudes, their logs and norms, and its log-mel spectrogram
    fn reference(&mut self) -> Result<()> {
        let w = self.p(&self.ref_wave);
        for r in 0..self.res.len() {
            self.spectrum(r, w, true)?;
            let x = &self.res[r];
            let count = x.nf * x.nb;
            self.dev.log(self.p(&x.ref_mag), count, 0.0, self.p(&x.ref_log))?;
            let zero = self.dev.alloc(count)?;
            self.dev.sum(1, self.p(&x.ref_mag), self.dev.p(&zero), count, 0.0, self.p(&self.sums))?;
            let s = self.dev.get(&self.sums, 0, 1)?[0];
            self.res[r].ref_norm = s.sqrt();
        }
        let m = &self.mel;
        let x = &self.res[m.res];
        self.dev.gemm(false, true, x.nf, m.bins, x.nb, 1.0, self.p(&x.ref_mag), x.nb, self.p(&m.basis), x.nb, 0.0, self.p(&m.mel), m.bins)?;
        self.dev.log(self.p(&m.mel), x.nf * m.bins, MEL_EPS, self.p(&m.ref_log))

    }

    /// Resolution r's magnitudes of the waveform at w (into its ref_mag when `reference`, else its mag)
    fn spectrum(&self, r: usize, w: Pc, reference: bool) -> Result<()> {
        let x = &self.res[r];
        let dev = self.dev;
        dev.frames(w, self.samples(), x.nn, x.hop, self.p(&x.win), x.nf, self.p(&x.fr))?;
        dev.gemm(false, false, x.nf, x.nb, x.nn, 1.0, self.p(&x.fr), x.nn, self.p(&x.cos), x.nb, 0.0, self.p(&x.re), x.nb)?;
        dev.gemm(false, false, x.nf, x.nb, x.nn, 1.0, self.p(&x.fr), x.nn, self.p(&x.sin), x.nb, 0.0, self.p(&x.im), x.nb)?;
        dev.mag(self.p(&x.re), self.p(&x.im), x.nf * x.nb, FLOOR, self.p(if reference { &x.ref_mag } else { &x.mag }))
    }

    /// The frames' input [frames, c0] (row-major) through the decoder to the waveform (`wave`), every activation kept
    pub fn forward(&self, x0: &[f32]) -> Result<()> {
        let (dev, d, dec) = (self.dev, &self.dec.d, self.dec);
        let (dm, f) = (d.dim, self.frames);
        if x0.len() != f * d.c0() {
            return Err(Error(format!("{} input values, {} expected", x0.len(), f * d.c0())));
        }
        dev.put(&self.x0, 0, x0)?;
        dev.unfold(self.p(&self.x0), f, d.c0(), d.k0, d.k0 - 1, false, self.p(&self.u0))?;
        dev.gemm(false, true, f, dm, d.c0() * d.k0, 1.0, self.p(&self.u0), d.c0() * d.k0, self.p(&dec.conv0), d.c0() * d.k0, 0.0, self.p(&self.xs[0]), dm)?;
        let (mut c, mut li) = (0, 0);
        for (s, layers) in dec.stages.iter().enumerate() {
            let r = self.rows[s];
            for ly in layers {
                self.layer_fwd(ly, &self.acts[li], self.p(&self.xs[c]), self.p(&self.xs[c + 1]), r)?;
                c += 1;
                li += 1;
            }
            if let Some(&(k, st)) = d.ups.get(s) {
                dev.gemm(false, false, r, dm * k, dm, 1.0, self.p(&self.xs[c]), dm, self.p(&dec.ups[s]), dm * k, 0.0, self.p(&self.yup), dm * k)?;
                dev.up_fold(self.p(&self.yup), r, dm, k, st, self.p(&self.xs[c + 1]))?;
                c += 1;
            }
        }
        let r = *self.rows.last().unwrap_or(&f);
        dev.unfold(self.p(&self.xs[c]), r, dm, d.kout, d.kout - 1, true, self.p(&self.uo))?;
        dev.gemm(false, true, r, d.patch, dm * d.kout, 1.0, self.p(&self.uo), dm * d.kout, self.p(&dec.out), dm * d.kout, 0.0, self.p(&self.wave), d.patch)
    }

    fn layer_fwd(&self, ly: &Layer<D::Buf>, a: &Acts<D::Buf>, x_in: Pc, x_out: Pm, rows: usize) -> Result<()> {
        let (dev, d) = (self.dev, &self.dec.d);
        let (dm, f) = (d.dim, d.ffn);
        let p = |b: &D::Buf| dev.p(b);
        dev.rms(x_in, dm, rows, dm, p(&ly.attn_norm), d.eps, p(&self.h), dm, p(&a.r1))?;
        dev.gemm(false, true, rows, 3 * dm, dm, 1.0, p(&self.h), dm, p(&ly.qkv), dm, 0.0, p(&a.qkv), 3 * dm)?;
        dev.rms(p(&a.qkv), 3 * dm, rows, dm, p(&ly.q_norm), d.qk_eps, p(&a.qkn), 2 * dm, p(&a.rq))?;
        dev.rms(o(p(&a.qkv), dm), 3 * dm, rows, dm, p(&ly.k_norm), d.qk_eps, o(p(&a.qkn), dm), 2 * dm, p(&a.rk))?;
        dev.attn(p(&a.qkn), 2 * dm, o(p(&a.qkn), dm), 2 * dm, o(p(&a.qkv), 2 * dm), 3 * dm, rows, d.heads, d.head, a.window, p(&a.p), p(&self.att))?;
        dev.gemm(false, true, rows, dm, dm, 1.0, p(&self.att), dm, p(&ly.o), dm, 0.0, p(&self.tmp), dm)?;
        dev.scale_add(x_in, p(&self.tmp), p(&ly.attn_scale), rows, dm, p(&a.x_mid))?;
        dev.rms(p(&a.x_mid), dm, rows, dm, p(&ly.ffn_norm), d.eps, p(&self.h), dm, p(&a.r2))?;
        dev.gemm(false, true, rows, 2 * f, dm, 1.0, p(&self.h), dm, p(&ly.gu), dm, 0.0, p(&a.gu), 2 * f)?;
        dev.swiglu(p(&a.gu), rows, f, p(&self.act))?;
        dev.gemm(false, true, rows, dm, f, 1.0, p(&self.act), f, p(&ly.down), f, 0.0, p(&self.tmp), dm)?;
        dev.scale_add(p(&a.x_mid), p(&self.tmp), p(&ly.ffn_scale), rows, dm, x_out)
    }

    /// dx [rows, dim]: the layer's output gradient in, its input's out (in place)
    fn layer_bwd(&self, ly: &Layer<D::Buf>, a: &Acts<D::Buf>, x_in: Pc, dx: Pm, rows: usize) -> Result<()> {
        let (dev, d) = (self.dev, &self.dec.d);
        let (dm, f) = (d.dim, d.ffn);
        let p = |b: &D::Buf| dev.p(b);
        dev.scale(dx, p(&ly.ffn_scale), rows, dm, p(&self.tmp))?;
        dev.gemm(false, false, rows, f, dm, 1.0, p(&self.tmp), dm, p(&ly.down), f, 0.0, p(&self.act), f)?;
        dev.swiglu_bwd(p(&self.act), p(&a.gu), rows, f, p(&self.dgu))?;
        dev.gemm(false, false, rows, dm, 2 * f, 1.0, p(&self.dgu), 2 * f, p(&ly.gu), dm, 0.0, p(&self.dh), dm)?;
        dev.rms_bwd(p(&self.dh), dm, p(&a.x_mid), dm, rows, dm, p(&ly.ffn_norm), p(&a.r2), dx, dm, true)?;
        dev.scale(dx, p(&ly.attn_scale), rows, dm, p(&self.tmp))?;
        dev.gemm(false, false, rows, dm, dm, 1.0, p(&self.tmp), dm, p(&ly.o), dm, 0.0, p(&self.att), dm)?;
        dev.attn_bwd(p(&self.att), p(&a.qkn), 2 * dm, o(p(&a.qkn), dm), 2 * dm, o(p(&a.qkv), 2 * dm), 3 * dm, p(&a.p), rows, d.heads, d.head, a.window,
                     p(&self.ds), p(&self.dqk), 2 * dm, o(p(&self.dqk), dm), 2 * dm, o(p(&self.dqkv), 2 * dm), 3 * dm)?;
        dev.rms_bwd(p(&self.dqk), 2 * dm, p(&a.qkv), 3 * dm, rows, dm, p(&ly.q_norm), p(&a.rq), p(&self.dqkv), 3 * dm, false)?;
        dev.rms_bwd(o(p(&self.dqk), dm), 2 * dm, o(p(&a.qkv), dm), 3 * dm, rows, dm, p(&ly.k_norm), p(&a.rk), o(p(&self.dqkv), dm), 3 * dm, false)?;
        dev.gemm(false, false, rows, dm, 3 * dm, 1.0, p(&self.dqkv), 3 * dm, p(&ly.qkv), dm, 0.0, p(&self.dh), dm)?;
        dev.rms_bwd(p(&self.dh), dm, x_in, dm, rows, dm, p(&ly.attn_norm), p(&a.r1), dx, dm, true)
    }

    /// The loss of `wave` against the recording; with `grad`, its gradient in `dwave` too
    pub fn loss(&self, grad: bool) -> Result<Parts> {
        let dev = self.dev;
        let n = self.samples();
        let (w, rw, sums) = (self.p(&self.wave), self.p(&self.ref_wave), self.p(&self.sums));
        dev.sum(0, w, rw, n, 0.0, sums)?;
        for r in 0..self.res.len() {
            self.spectrum(r, w, false)?;
            let x = &self.res[r];
            let count = x.nf * x.nb;
            dev.sum(1, self.p(&x.mag), self.p(&x.ref_mag), count, 0.0, o(sums, 1 + 2 * r))?;
            dev.sum(2, self.p(&x.mag), self.p(&x.ref_log), count, 0.0, o(sums, 2 + 2 * r))?;
        }
        let m = &self.mel;
        let xm = &self.res[m.res];
        dev.gemm(false, true, xm.nf, m.bins, xm.nb, 1.0, self.p(&xm.mag), xm.nb, self.p(&m.basis), xm.nb, 0.0, self.p(&m.mel), m.bins)?;
        let mi = 1 + 2 * self.res.len();
        dev.sum(2, self.p(&m.mel), self.p(&m.ref_log), xm.nf * m.bins, MEL_EPS, o(sums, mi))?;
        let s = dev.get(&self.sums, 0, mi + 1)?;
        let nr = self.res.len() as f32;
        let mut parts = Parts { wave: s[0] / n as f32, stft: 0.0, mel: s[mi] / (xm.nf * m.bins) as f32, total: 0.0 };
        let mut dist = Vec::new();
        for (r, x) in self.res.iter().enumerate() {
            let dn = s[1 + 2 * r].sqrt();
            dist.push(dn);
            parts.stft += (dn / x.ref_norm + s[2 + 2 * r] / (x.nf * x.nb) as f32) / nr;
        }
        let [ww, ws, wm] = self.w;
        parts.total = ww * parts.wave + ws * parts.stft + wm * parts.mel;
        if !grad {
            return Ok(parts);
        }
        // the gradient: the waveform's L1, then each resolution's terms through its magnitudes, frames and padding
        let dw = self.p(&self.dwave);
        dev.grad(0, w, rw, n, 0.0, ww / n as f32, dw, false)?;
        for (r, x) in self.res.iter().enumerate() {
            let count = x.nf * x.nb;
            let (g, dg) = (self.p(&x.mag), self.p(&x.dmag));
            let sc = if dist[r] > 0.0 && x.ref_norm > 0.0 { ws / (nr * dist[r] * x.ref_norm) } else { 0.0 };
            dev.grad(1, g, self.p(&x.ref_mag), count, 0.0, sc, dg, false)?;
            dev.grad(2, g, self.p(&x.ref_log), count, 0.0, ws / (nr * count as f32), dg, true)?;
            if r == m.res {
                dev.grad(2, self.p(&m.mel), self.p(&m.ref_log), x.nf * m.bins, MEL_EPS, wm / (x.nf * m.bins) as f32, self.p(&m.dmel), false)?;
                dev.gemm(false, false, x.nf, x.nb, m.bins, 1.0, self.p(&m.dmel), m.bins, self.p(&m.basis), x.nb, 1.0, dg, x.nb)?;
            }
            // (re and im's gradients into their own buffers: the forward's values are read first)
            dev.mag_bwd(self.p(&x.re), self.p(&x.im), dg, count, FLOOR, self.p(&x.mag), dg)?;
            dev.gemm(false, true, x.nf, x.nn, x.nb, 1.0, self.p(&x.mag), x.nb, self.p(&x.cos), x.nb, 0.0, self.p(&x.fr), x.nn)?;
            dev.gemm(false, true, x.nf, x.nn, x.nb, 1.0, dg, x.nb, self.p(&x.sin), x.nb, 1.0, self.p(&x.fr), x.nn)?;
            dev.frames_bwd(self.p(&x.fr), n, x.nn, x.hop, self.p(&x.win), x.nf, dw, true)?;
        }
        Ok(parts)
    }

    /// The gradient of the frames' input [frames, c0] from `dwave` (after [`Fit::loss`] with its gradient)
    pub fn backward(&self) -> Result<Vec<f32>> {
        let (dev, d, dec) = (self.dev, &self.dec.d, self.dec);
        let (dm, f) = (d.dim, self.frames);
        let r = *self.rows.last().unwrap_or(&f);
        dev.gemm(false, false, r, dm * d.kout, d.patch, 1.0, self.p(&self.dwave), d.patch, self.p(&dec.out), dm * d.kout, 0.0, self.p(&self.uo), dm * d.kout)?;
        dev.fold(self.p(&self.uo), r, dm, d.kout, d.kout - 1, true, self.p(&self.dx))?;
        let (mut c, mut li) = (self.xs.len() - 1, self.acts.len());
        let (mut cur, mut other) = (&self.dx, &self.dx2);
        for (s, layers) in dec.stages.iter().enumerate().rev() {
            let rs = self.rows[s];
            if let Some(&(k, st)) = d.ups.get(s) {
                dev.up_unfold(self.p(cur), rs, dm, k, st, self.p(&self.yup))?;
                dev.gemm(false, true, rs, dm, dm * k, 1.0, self.p(&self.yup), dm * k, self.p(&dec.ups[s]), dm * k, 0.0, self.p(other), dm)?;
                std::mem::swap(&mut cur, &mut other);
                c -= 1;
            }
            for ly in layers.iter().rev() {
                li -= 1;
                c -= 1;
                self.layer_bwd(ly, &self.acts[li], self.p(&self.xs[c]), self.p(cur), rs)?;
            }
        }
        dev.gemm(false, false, f, d.c0() * d.k0, dm, 1.0, self.p(cur), dm, self.p(&dec.conv0), d.c0() * d.k0, 0.0, self.p(&self.u0), d.c0() * d.k0)?;
        dev.fold(self.p(&self.u0), f, d.c0(), d.k0, d.k0 - 1, false, self.p(&self.dx0))?;
        dev.get(&self.dx0, 0, f * d.c0())
    }

    /// Each frame's nearest codeword to z [frames, sdim]
    pub fn nearest(&self, z: &[f32]) -> Result<Vec<usize>> {
        let (dev, d) = (self.dev, &self.dec.d);
        let f = self.frames;
        dev.put(&self.z, 0, z)?;
        dev.gemm(false, true, f, d.codes, d.sdim, 1.0, self.p(&self.z), d.sdim, self.p(&self.dec.cb_dev), d.sdim, 0.0, self.p(&self.zd), d.codes)?;
        dev.argmin(self.p(&self.zd), d.codes, f, d.codes, self.p(&self.dec.cbn), self.p(&self.idx))?;
        let idx = dev.get_i32(&self.idx, 0, f)?;
        idx.into_iter().map(|i| usize::try_from(i).ok().filter(|i| *i < d.codes).ok_or_else(|| Error("the nearest codeword: none found (NaN in the fit?)".into())))
            .collect()
    }

    /// The decoder's speech of codes [frames][1 + acoustic] (as the model emits them) and the loss's parts
    pub fn decode(&self, codes: &[Vec<i64>]) -> Result<(Vec<f32>, Parts)> {
        self.forward(&self.dec.embed_codes(codes)?)?;
        let parts = self.loss(false)?;
        Ok((self.dev.get(&self.wave, 0, self.samples())?, parts))
    }
}

impl<B> Decoder<B> {
    /// codes [frames][1 + acoustic] (the specials' offset on each) as the decoder's input [frames, c0]
    pub fn embed_codes(&self, codes: &[Vec<i64>]) -> Result<Vec<f32>> {
        let d = &self.d;
        let mut x = Vec::with_capacity(codes.len() * d.c0());
        for (t, c) in codes.iter().enumerate() {
            if c.len() != 1 + d.acoustic {
                return Err(Error(format!("frame {t}: {} codes, {} expected", c.len(), 1 + d.acoustic)));
            }
            let s = (c[0] - SPECIAL as i64).clamp(0, d.codes as i64 - 1) as usize;
            x.extend_from_slice(&self.cb[s * d.sdim..(s + 1) * d.sdim]);
            x.extend(c[1..].iter().map(|a| (a - SPECIAL as i64).clamp(0, LEVELS as i64 - 1) as f32 * 2.0 / (LEVELS - 1) as f32 - 1.0));
        }
        Ok(x)
    }
}

/// The fit's parameters: each frame's semantic vector z [frames, sdim] and acoustic values a [frames, acoustic]
#[derive(Clone, Debug)]
pub struct Params {
    pub z: Vec<f32>,
    pub a: Vec<f32>,
}

fn level(a: f32) -> f32 {
    (a.tanh() + 1.0) / 2.0 * (LEVELS - 1) as f32
}

impl Params {
    /// The decoder's input: z (relaxed) or its codewords `idx` (quantized), and the levels unrounded or rounded
    pub fn input(&self, d: &Dims, cb: &[f32], idx: Option<&[usize]>) -> Vec<f32> {
        let f = self.z.len() / d.sdim;
        let mut x = Vec::with_capacity(f * d.c0());
        for t in 0..f {
            match idx {
                Some(ix) => x.extend_from_slice(&cb[ix[t] * d.sdim..(ix[t] + 1) * d.sdim]),
                None => x.extend_from_slice(&self.z[t * d.sdim..(t + 1) * d.sdim]),
            }
            for j in 0..d.acoustic {
                let l = level(self.a[t * d.acoustic + j]);
                let l = if idx.is_some() { l.round_ties_even() } else { l };
                x.push(l * 2.0 / (LEVELS - 1) as f32 - 1.0);
            }
        }
        x
    }

    /// The parameters' gradient from the input's (straight through the rounding and the codeword), plus the
    /// commitment term's when quantized (`commit` x mean |z - codeword|^2); that term's value
    pub fn grad(&self, d: &Dims, cb: &[f32], dx0: &[f32], idx: Option<&[usize]>, commit: f32) -> (Vec<f32>, f32) {
        let f = self.z.len() / d.sdim;
        let mut g = vec![0f32; self.z.len() + self.a.len()];
        let (gz, ga) = g.split_at_mut(self.z.len());
        let mut cl = 0.0f64;
        let k = 2.0 * commit / (f * d.sdim) as f32;
        for t in 0..f {
            for j in 0..d.sdim {
                gz[t * d.sdim + j] = dx0[t * d.c0() + j];
                if let Some(ix) = idx {
                    let diff = self.z[t * d.sdim + j] - cb[ix[t] * d.sdim + j];
                    gz[t * d.sdim + j] += k * diff;
                    cl += (diff * diff) as f64;
                }
            }
            for j in 0..d.acoustic {
                let th = self.a[t * d.acoustic + j].tanh();
                ga[t * d.acoustic + j] = dx0[t * d.c0() + d.sdim + j] * (1.0 - th * th);
            }
        }
        (g, commit * (cl / (f * d.sdim) as f64) as f32)
    }

    /// The codes as the model emits them [frames][1 + acoustic]: the nearest codeword and the rounded levels, plus the specials
    pub fn codes(&self, d: &Dims, idx: &[usize]) -> Vec<Vec<i64>> {
        idx.iter().enumerate().map(|(t, s)| {
            let mut c = vec![(*s + SPECIAL) as i64];
            c.extend((0..d.acoustic).map(|j| (level(self.a[t * d.acoustic + j]).round_ties_even() as i64).clamp(0, LEVELS as i64 - 1) + SPECIAL as i64));
            c
        }).collect()
    }
}

/// Adam (torch.optim.Adam's defaults: betas 0.9 / 0.999, eps 1e-8, no weight decay)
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

/// enroll.py's learning rate at a step (its LambdaLR): a 5 % linear warm-up, then a cosine down to a tenth
pub fn lr_at(lr: f32, step: usize, steps: usize) -> f32 {
    let steps = steps.max(1);
    let warm = (steps / 20).max(1);
    let w = ((step + 1) as f32 / warm as f32).min(1.0);
    let c = 0.5 * (1.0 + (std::f32::consts::PI * step.min(steps) as f32 / steps as f32).cos()) * 0.9 + 0.1;
    lr * w * c
}

/// SplitMix64 and Box-Muller: the start (enroll.py's is torch's; only its distribution is the same)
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
    fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        ((-2.0 * self.uniform().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.uniform()).cos()) as f32
    }
}

/// The fit's settings (enroll.py's flags)
#[derive(Clone, Debug)]
pub struct Options {
    pub steps: usize,
    /// the share of the steps run relaxed
    pub relax: f32,
    pub lr: f32,
    /// the semantic vectors' pull toward their codewords
    pub commit: f32,
    /// the most of the recording used
    pub seconds: f32,
    pub seed: u64,
    /// the products' oneMKL compute mode (0 float32)
    pub mode: i32,
}

impl Default for Options {
    fn default() -> Options {
        Options { steps: 2000, relax: 0.5, lr: 0.05, commit: 0.25, seconds: 15.0, seed: 0, mode: 0 }
    }
}

/// The start: random codewords (plus a little noise) and the middle level
pub fn start(d: &Dims, cb: &[f32], frames: usize, seed: u64) -> Params {
    let mut rng = Rng::new(seed);
    let mut z = Vec::with_capacity(frames * d.sdim);
    for _ in 0..frames {
        let c = rng.below(d.codes);
        for j in 0..d.sdim {
            z.push(cb[c * d.sdim + j] + 0.01 * rng.normal());
        }
    }
    Params { z, a: vec![0.0; frames * d.acoustic] }
}

/// The fit: `o.steps` Adam steps from [`start`], a step's line (`{"step", "loss", "wave", "stft", "mel", "relaxed",
/// "s"}`) every 50 and at the end; the codes, the decoder's speech of them, and the report (enroll.py's)
pub fn run<D: Dev>(fit: &Fit<D>, o: &Options, line: &mut dyn FnMut(&Value)) -> Result<(Vec<Vec<i64>>, Vec<f32>, Value)> {
    let d = &fit.dec.d;
    let cb = &fit.dec.cb;
    let mut p = start(d, cb, fit.frames, o.seed);
    let nz = p.z.len();
    let mut adam = Adam::new(nz + p.a.len());
    let relax_until = (o.relax * o.steps as f32) as usize;
    let t1 = Instant::now();
    let mut hist = Vec::new();
    let mut flat = vec![0f32; nz + p.a.len()];
    for step in 0..o.steps {
        let relaxed = step < relax_until;
        let idx = if relaxed { None } else { Some(fit.nearest(&p.z)?) };
        fit.forward(&p.input(d, cb, idx.as_deref()))?;
        let parts = fit.loss(true)?;
        let dx0 = fit.backward()?;
        let (g, commit) = p.grad(d, cb, &dx0, idx.as_deref(), o.commit);
        if g.iter().any(|x| !x.is_finite()) {
            return Err(Error(format!("step {step}: the gradient is not finite")));
        }
        flat[..nz].copy_from_slice(&p.z);
        flat[nz..].copy_from_slice(&p.a);
        adam.step(&mut flat, &g, lr_at(o.lr, step, o.steps));
        p.z.copy_from_slice(&flat[..nz]);
        p.a.copy_from_slice(&flat[nz..]);
        if step % 50 == 0 || step + 1 == o.steps {
            let l = json!({"step": step, "loss": parts.total() + commit, "wave": parts.wave, "stft": parts.stft, "mel": parts.mel, "relaxed": relaxed,
                           "s": (t1.elapsed().as_secs_f64() * 10.0).round() / 10.0});
            line(&l);
            hist.push(l);
        }
    }
    let fit_s = t1.elapsed().as_secs_f64();
    let idx = fit.nearest(&p.z)?;
    let codes = p.codes(d, &idx);
    let (wave, fin) = fit.decode(&codes)?;
    let mut used = idx.clone();
    used.sort_unstable();
    used.dedup();
    let rep = json!({"frames": fit.frames, "seconds": (fit.samples() as f64 / crate::RATE as f64 * 100.0).round() / 100.0, "steps": o.steps, "relax": o.relax,
                     "lr": o.lr, "commit": o.commit, "seed": o.seed, "mode": o.mode, "fit_s": (fit_s * 10.0).round() / 10.0, "final": fin.json(),
                     "semantic_codes_used": used.len(), "history": hist});
    Ok((codes, wave, rep))
}

/// A recording to the fit's clip: mono at 24 kHz, at most `seconds`, zeros to a whole frame
pub fn clip(samples: &[f32], rate: u32, seconds: f32, frame: usize) -> Vec<f32> {
    let mut w = nextsycl_codec12hz::resample(samples, rate);
    w.truncate((seconds as f64 * crate::RATE as f64) as usize);
    let pad = (frame - w.len() % frame) % frame;
    w.resize(w.len() + pad, 0.0);
    w
}

/// The card memory the fit takes for `frames` (the weights in float32 and every layer's activations), bytes
pub fn need_bytes(d: &Dims, frames: usize) -> u64 {
    let (dm, f) = (d.dim as u64, d.ffn as u64);
    let layers: u64 = d.layers.iter().sum::<usize>() as u64;
    let weights = layers * (4 * dm * dm + 3 * dm * f) + d.ups.iter().map(|u| dm * dm * u.0 as u64).sum::<u64>()
        + (d.codes * d.sdim) as u64 + dm * (d.c0() * d.k0) as u64 + d.patch as u64 * dm * d.kout as u64;
    let rows: u64 = d.layers.iter().enumerate().map(|(s, n)| (frames * d.up_to(s) * n) as u64).sum();
    let acts = rows * (6 * dm + 2 * f + 64);
    let rmax = (frames * d.up_to(d.ups.len())) as u64;
    let work = rmax * (12 * dm + 3 * f + dm * d.kout as u64) + (frames * d.codes) as u64;
    // the STFT's tables and frames (2,048 wide: ~16 M floats) and some room
    (weights + acts + work + 16_000_000) * 4 + (256 << 20)
}

/// Enrolment on `gpu` from the model's GGUF: the recording's clip, the decoder in float32 on the card, then [`run`].
/// The codes, the decoder's speech of them (24 kHz) and the report (plus the card and the stages' seconds)
pub fn enroll(gguf: &Path, gpu: &Arc<Gpu>, samples: &[f32], rate: u32, o: &Options, log: &mut dyn FnMut(String), line: &mut dyn FnMut(&Value))
              -> Result<(Vec<Vec<i64>>, Vec<f32>, Value)> {
    let t0 = Instant::now();
    nextsycl_core::use_kind("audio");
    let dev = GpuDev::new(gpu, o.mode)?;
    let host = HostDecoder::from_gguf(&Weights::open(gguf)?)?;
    let d = host.d.clone();
    if !d.windows.iter().all(|w| dev.supported(d.head, *w)) {
        return Err(Error(format!("enrolment's kernels do not take heads of {} with windows {:?}", d.head, d.windows)));
    }
    let reference = clip(samples, rate, o.seconds, d.frame());
    if reference.len() < 2 * d.frame() {
        return Err(Error(format!("a recording of {:.2} s: too short to enroll", samples.len() as f64 / rate as f64)));
    }
    let frames = reference.len() / d.frame();
    let need = need_bytes(&d, frames);
    let (total, free) = gpu.memory()?;
    let free = free.unwrap_or(total);
    if need > free {
        return Err(Error(format!("enrolment needs about {:.1} GiB on {} ({frames} frames); {:.1} GiB are free", need as f64 / (1u64 << 30) as f64, gpu.name,
                                 free as f64 / (1u64 << 30) as f64)));
    }
    let dec = Decoder::load(&dev, &host)?;
    drop(host);
    let fit = Fit::new(&dev, &dec, &reference, &LossSpec::default())?;
    gpu.sync()?;
    let load_s = t0.elapsed().as_secs_f64();
    log(format!("{}: the codec's decoder in float32 and a {:.2} s clip ({frames} frames) on {} in {load_s:.1} s", crate::ARCH,
                reference.len() as f64 / crate::RATE as f64, gpu.name));
    let (codes, wave, mut rep) = run(&fit, o, line)?;
    rep["device"] = json!(gpu.name);
    rep["load_s"] = json!((load_s * 10.0).round() / 10.0);
    rep["total_s"] = json!((t0.elapsed().as_secs_f64() * 10.0).round() / 10.0);
    Ok((codes, wave, rep))
}

/// The decoder's speech of codes [frames][37] on `gpu` (the fit's forward pass: a check against enroll.py's
/// reconstruction), and the loss's parts against `reference` when given
pub fn decode_codes(gguf: &Path, gpu: &Arc<Gpu>, codes: &[Vec<i64>], reference: Option<(&[f32], u32)>, mode: i32) -> Result<(Vec<f32>, Option<Parts>)> {
    nextsycl_core::use_kind("audio");
    let dev = GpuDev::new(gpu, mode)?;
    let host = HostDecoder::from_gguf(&Weights::open(gguf)?)?;
    let fr = host.d.frame();
    let n = codes.len() * fr;
    let r = match reference {
        Some((s, rate)) => {
            let mut c = clip(s, rate, f32::MAX, fr);
            c.resize(n, 0.0);
            c
        }
        None => vec![0.0; n],
    };
    let dec = Decoder::load(&dev, &host)?;
    drop(host);
    let fit = Fit::new(&dev, &dec, &r, &LossSpec::default())?;
    let (w, parts) = fit.decode(codes)?;
    Ok((w, reference.map(|_| parts)))
}

/// codes [frames][37] as an int64 .npy (enroll.py's)
pub fn write_codes(p: &Path, codes: &[Vec<i64>]) -> Result<()> {
    let w = codes.first().map_or(0, Vec::len);
    let mut head = format!("{{'descr': '<i8', 'fortran_order': False, 'shape': ({}, {w}), }}", codes.len());
    while (10 + head.len() + 1) % 64 != 0 {
        head.push(' ');
    }
    head.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend((head.len() as u16).to_le_bytes());
    b.extend(head.as_bytes());
    b.extend(codes.iter().flatten().flat_map(|x| x.to_le_bytes()));
    std::fs::write(p, b).map_err(|e| Error(format!("{}: {e}", p.display())))
}

/// codes [frames][37] from a .npy (enroll.py's or [`write_codes`]'s)
pub fn read_codes(p: &Path) -> Result<Vec<Vec<i64>>> {
    Ok(crate::enrolled_codes(p)?.into_iter().map(|f| f.into_iter().map(i64::from).collect()).collect())
}

/// A tiny random decoder (the tests' and the kernel check's): every shape of the real one at a few rows wide
pub fn tiny(seed: u64) -> HostDecoder {
    let mut rng = Rng::new(seed);
    let mut v = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|_| s * rng.normal()).collect() };
    let d = Dims { dim: 32, heads: 2, head: 16, ffn: 48, sdim: 8, acoustic: ACOUSTIC, codes: 24, k0: 3, kout: 7, patch: 6,
                   ups: vec![(4, 2), (4, 2), (4, 2)], layers: vec![1, 1, 1, 2], windows: vec![2, 4, 8, 16], eps: 0.01, qk_eps: 1e-6 };
    let (dm, f) = (d.dim, d.ffn);
    let mut stages = Vec::new();
    for n in &d.layers {
        let mut layers = Vec::new();
        for _ in 0..*n {
            let ones = |v: Vec<f32>| v.into_iter().map(|x| 1.0 + x).collect::<Vec<f32>>();
            layers.push(HostLayer { attn_norm: ones(v(dm, 0.1)), ffn_norm: ones(v(dm, 0.1)), q_norm: ones(v(dm, 0.1)), k_norm: ones(v(dm, 0.1)),
                                    attn_scale: v(dm, 0.3), ffn_scale: v(dm, 0.3), qkv: v(3 * dm * dm, 0.2), o: v(dm * dm, 0.2), gu: v(2 * f * dm, 0.2),
                                    down: v(dm * f, 0.15) });
        }
        stages.push(layers);
    }
    let c0 = d.sdim + d.acoustic;
    HostDecoder { cb: v(d.codes * d.sdim, 0.5), conv0: v(dm * c0 * d.k0, 0.1), ups: (0..3).map(|_| v(dm * dm * 4, 0.1)).collect(),
                  out: v(d.patch * dm * d.kout, 0.05), stages, d }
}

/// The tiny decoder's losses (smaller STFTs to match its short clip)
pub fn tiny_spec() -> LossSpec {
    LossSpec { res: vec![(32, 8), (64, 16)], mel: (64, 8), rate: crate::RATE as f64, w: [1.0; 3] }
}

/// The GPU's kernels against the host's on the tiny decoder: the loss and its gradient through every op, relaxed and
/// quantized (`nextsycl audio voxtral-fit --check-kernels`). The largest relative differences
pub fn check_kernels(gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Value> {
    nextsycl_core::use_kind("audio");
    let g = GpuDev::new(gpu, 0)?;
    let c = CpuDev;
    let h = tiny(7);
    let (dg, dc) = (Decoder::load(&g, &h)?, Decoder::load(&c, &h)?);
    let mut rng = Rng::new(3);
    let frames = 5;
    let reference: Vec<f32> = (0..frames * h.d.frame()).map(|_| 0.3 * rng.normal()).collect();
    let spec = tiny_spec();
    let (fg, fc) = (Fit::new(&g, &dg, &reference, &spec)?, Fit::new(&c, &dc, &reference, &spec)?);
    let mut p = start(&h.d, &h.cb, frames, 11);
    p.a.iter_mut().for_each(|x| *x = rng.normal());
    let rel = |a: &[f32], b: &[f32]| -> f32 {
        let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
    };
    let mut out = serde_json::Map::new();
    for quantized in [false, true] {
        let (ig, ic) = if quantized { (Some(fg.nearest(&p.z)?), Some(fc.nearest(&p.z)?)) } else { (None, None) };
        if ig != ic {
            return Err(Error(format!("the nearest codewords differ: GPU {ig:?}, host {ic:?}")));
        }
        let x = p.input(&h.d, &h.cb, ig.as_deref());
        fg.forward(&x)?;
        fc.forward(&x)?;
        let (wg, wc) = (g.get(&fg.wave, 0, fg.samples())?, c.get(&fc.wave, 0, fc.samples())?);
        let (lg, lc) = (fg.loss(true)?, fc.loss(true)?);
        let (gg, gc) = (fg.backward()?, fc.backward()?);
        let what = if quantized { "quantized" } else { "relaxed" };
        let r = json!({"wave": rel(&wg, &wc), "loss": ((lg.total() - lc.total()) / lc.total()).abs(), "grad": rel(&gg, &gc)});
        log(format!("{what}: {r}"));
        out.insert(what.into(), r);
    }
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
    }

    fn rand(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.normal()).collect()
    }

    /// Whether central differences of `f` along a direction reach `an` within `tol` at one of a few step sizes (a
    /// |.| or log near its kink bends the larger steps; the smaller ones meet float32's resolution)
    fn slope_matches(f: impl Fn(f32) -> f64, an: f64, tol: f64) -> std::result::Result<(), Vec<f64>> {
        let mut seen = Vec::new();
        for eps in [1e-2f32, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5] {
            let fd = (f(eps) - f(-eps)) / (2.0 * eps as f64);
            if (fd - an).abs() < tol {
                return Ok(());
            }
            seen.push(fd);
        }
        Err(seen)
    }

    /// <A x, y> = <x, A^T y> for an op and its adjoint, on the host
    fn adjoint(n_in: usize, n_out: usize, fwd: impl Fn(Pc, Pm), bwd: impl Fn(Pc, Pm)) {
        let c = CpuDev;
        let mut rng = Rng::new(5);
        let (x, y) = (rand(&mut rng, n_in), rand(&mut rng, n_out));
        let (bx, by, ax, aty) = (up(&c, &x).unwrap(), up(&c, &y).unwrap(), c.alloc(n_out).unwrap(), c.alloc(n_in).unwrap());
        fwd(c.p(&bx), c.p(&ax));
        bwd(c.p(&by), c.p(&aty));
        let (l, r) = (dot(&c.get(&ax, 0, n_out).unwrap(), &y), dot(&x, &c.get(&aty, 0, n_in).unwrap()));
        assert!((l - r).abs() < 1e-3 * l.abs().max(1.0), "{l} vs {r}");
    }

    #[test]
    fn the_convolutions_columns_and_their_folds_are_adjoint() {
        let c = CpuDev;
        for (l, ch, k, reflect) in [(9, 3, 3, false), (9, 3, 7, true), (12, 2, 4, false)] {
            let p = k - 1;
            adjoint(l * ch, l * ch * k, |x, y| c.unfold(x, l, ch, k, p, reflect, y).unwrap(), |y, x| c.fold(y, l, ch, k, p, reflect, x).unwrap());
        }
        adjoint(5 * 3 * 4, 10 * 3, |y, o| c.up_fold(y, 5, 3, 4, 2, o).unwrap(), |o, y| c.up_unfold(o, 5, 3, 4, 2, y).unwrap());
    }

    #[test]
    fn the_stft_frames_and_their_overlap_add_are_adjoint() {
        let c = CpuDev;
        let (n, nn, hop) = (100, 32, 8);
        let nf = 1 + n / hop;
        let win = up(&c, &dft_tables(nn).0).unwrap();
        let w = c.p(&win);
        adjoint(n, nf * nn, |x, o| c.frames(x, n, nn, hop, w, nf, o).unwrap(), |o, x| c.frames_bwd(o, n, nn, hop, w, nf, x, false).unwrap());
    }

    #[test]
    fn the_dft_tables_give_a_tones_bin() {
        let nn = 16;
        let (_, cs, sn) = dft_tables(nn);
        let nb = nn / 2 + 1;
        // cos(2 pi 3 j / N): bin 3's real part N / 2, the rest ~0
        let x: Vec<f64> = (0..nn).map(|j| (2.0 * std::f64::consts::PI * 3.0 * j as f64 / nn as f64).cos()).collect();
        for k in 0..nb {
            let re: f64 = (0..nn).map(|j| x[j] * cs[j * nb + k] as f64).sum();
            let im: f64 = (0..nn).map(|j| x[j] * sn[j * nb + k] as f64).sum();
            let want = if k == 3 { nn as f64 / 2.0 } else { 0.0 };
            assert!((re - want).abs() < 1e-4 && im.abs() < 1e-4, "bin {k}: {re} {im}");
        }
    }

    #[test]
    fn the_mel_filters_are_triangles_that_peak_at_one() {
        let fb = mel_basis(1024, 80, 24000.0);
        let nb = 513;
        assert_eq!(fb.len(), 80 * nb);
        for i in 0..80 {
            let row = &fb[i * nb..(i + 1) * nb];
            let peak = row.iter().cloned().fold(0f32, f32::max);
            assert!(peak > 0.3 && peak <= 1.0, "filter {i}: peak {peak}");
            assert!(row.iter().all(|x| *x >= 0.0));
        }
    }

    /// The loss's gradient by the parameters, through the decoder and every loss term, is the loss's slope (relaxed:
    /// the quantized loss is flat between its steps) - each term alone, then all
    #[test]
    fn the_codes_gradient_is_the_losses_slope() {
        for w in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0]] {
            slope(w);
        }
    }

    /// The decoder's backward pass alone: <wave(x), r>'s gradient by x against central differences
    #[test]
    fn the_decoders_backward_is_its_forwards_slope() {
        let c = CpuDev;
        let h = tiny(1);
        let dec = Decoder::load(&c, &h).unwrap();
        let mut rng = Rng::new(9);
        let frames = 4;
        let n = frames * h.d.frame();
        let reference: Vec<f32> = (0..n).map(|_| 0.3 * rng.normal()).collect();
        let fit = Fit::new(&c, &dec, &reference, &tiny_spec()).unwrap();
        let x = rand(&mut rng, frames * h.d.c0());
        let r = rand(&mut rng, n);
        let f = |x: &[f32]| -> f64 {
            fit.forward(x).unwrap();
            dot(&c.get(&fit.wave, 0, n).unwrap(), &r)
        };
        fit.forward(&x).unwrap();
        c.put(&fit.dwave, 0, &r).unwrap();
        let g = fit.backward().unwrap();
        for trial in 0..3 {
            let dir = rand(&mut rng, x.len());
            let eps = 1e-2f32;
            let mv = |s: f32| x.iter().zip(&dir).map(|(a, d)| a + s * eps * d).collect::<Vec<f32>>();
            let fd = (f(&mv(1.0)) - f(&mv(-1.0))) / (2.0 * eps as f64);
            let an = dot(&g, &dir);
            assert!((fd - an).abs() < 0.02 * an.abs().max(1e-3), "direction {trial}: finite differences {fd}, gradient {an}");
        }
    }

    /// Each loss term's gradient by the waveform against central differences (the waveform away from the recording,
    /// so no |.| changes sign within a step)
    #[test]
    fn each_loss_terms_gradient_is_its_slope() {
        let c = CpuDev;
        let h = tiny(1);
        let dec = Decoder::load(&c, &h).unwrap();
        let mut rng = Rng::new(21);
        let n = 4 * h.d.frame();
        let reference: Vec<f32> = (0..n).map(|_| 0.3 * rng.normal()).collect();
        // (at least 0.05 from the recording: a step never crosses the L1's kink)
        let y: Vec<f32> = reference.iter().map(|r| {
            let e = rng.normal();
            r + e.signum() * (0.05 + 0.2 * e.abs())
        }).collect();
        for w in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let fit = Fit::new(&c, &dec, &reference, &LossSpec { w, ..tiny_spec() }).unwrap();
            let f = |y: &[f32]| -> f64 {
                c.put(&fit.wave, 0, y).unwrap();
                fit.loss(false).unwrap().total as f64
            };
            c.put(&fit.wave, 0, &y).unwrap();
            fit.loss(true).unwrap();
            let g = c.get(&fit.dwave, 0, n).unwrap();
            for trial in 0..3 {
                let dir = rand(&mut rng, n);
                let an = dot(&g, &dir);
                let at = |e: f32| f(&y.iter().zip(&dir).map(|(a, d)| a + e * d).collect::<Vec<f32>>());
                // (a random direction's product is ~ N(0, |g|^2): the difference measured against |g|)
                if let Err(fd) = slope_matches(at, an, 0.01 * dot(&g, &g).sqrt()) {
                    panic!("weights {w:?}, direction {trial}: gradient {an}, finite differences {fd:?}");
                }
            }
        }
    }

    fn slope(w: [f32; 3]) {
        let c = CpuDev;
        let h = tiny(1);
        let dec = Decoder::load(&c, &h).unwrap();
        let mut rng = Rng::new(9);
        let frames = 4;
        let reference: Vec<f32> = (0..frames * h.d.frame()).map(|_| 0.3 * rng.normal()).collect();
        let fit = Fit::new(&c, &dec, &reference, &LossSpec { w, ..tiny_spec() }).unwrap();
        let mut p = start(&h.d, &h.cb, frames, 2);
        p.a.iter_mut().for_each(|x| *x = 0.7 * rng.normal());
        let loss = |p: &Params| -> f64 {
            fit.forward(&p.input(&h.d, &h.cb, None)).unwrap();
            fit.loss(false).unwrap().total() as f64
        };
        fit.forward(&p.input(&h.d, &h.cb, None)).unwrap();
        fit.loss(true).unwrap();
        let dx0 = fit.backward().unwrap();
        let (g, _) = p.grad(&h.d, &h.cb, &dx0, None, 0.25);
        // three random directions: the directional derivative against central differences
        for trial in 0..3 {
            let dir = rand(&mut rng, g.len());
            let nz = p.z.len();
            let at = |e: f32| {
                let mut q = p.clone();
                q.z.iter_mut().zip(&dir[..nz]).for_each(|(x, d)| *x += e * d);
                q.a.iter_mut().zip(&dir[nz..]).for_each(|(x, d)| *x += e * d);
                loss(&q)
            };
            let an = dot(&g, &dir);
            if let Err(fd) = slope_matches(at, an, 0.02 * dot(&g, &g).sqrt()) {
                panic!("weights {w:?}, direction {trial}: gradient {an}, finite differences {fd:?}");
            }
        }
    }

    #[test]
    fn the_quantized_input_and_codes_agree() {
        let h = tiny(4);
        let d = &h.d;
        let mut p = start(d, &h.cb, 3, 1);
        p.a = (0..3 * d.acoustic).map(|i| (i as f32 - 50.0) / 20.0).collect();
        let idx = vec![5, 0, 23];
        let x = p.input(d, &h.cb, Some(&idx));
        let codes = p.codes(d, &idx);
        let dec = Decoder::load(&CpuDev, &h).unwrap();
        assert_eq!(dec.embed_codes(&codes).unwrap(), x);
        assert!(codes.iter().all(|c| c[0] >= SPECIAL as i64 && c[1..].iter().all(|a| (SPECIAL as i64..(SPECIAL + LEVELS) as i64).contains(a))));
    }

    #[test]
    fn the_commitment_term_pulls_z_to_its_codeword() {
        let h = tiny(4);
        let d = &h.d;
        let p = start(d, &h.cb, 2, 3);
        let idx = vec![1, 2];
        let zero = vec![0f32; 2 * d.c0()];
        let (g, c) = p.grad(d, &h.cb, &zero, Some(&idx), 0.25);
        // the term is commit x mean (z - q)^2; its gradient 2 commit (z - q) / count
        let n = (2 * d.sdim) as f32;
        let mut want = 0.0;
        for t in 0..2 {
            for j in 0..d.sdim {
                let diff = p.z[t * d.sdim + j] - h.cb[idx[t] * d.sdim + j];
                want += diff * diff;
                assert!((g[t * d.sdim + j] - 0.5 * diff / n).abs() < 1e-6);
            }
        }
        assert!((c - 0.25 * want / n).abs() < 1e-6);
    }

    #[test]
    fn adam_is_torchs() {
        // torch.optim.Adam([p], lr=0.1) on p = [1, -2] with gradients [0.5, 0.25] then [-1, 2]
        let mut a = Adam::new(2);
        let mut p = vec![1.0f32, -2.0];
        a.step(&mut p, &[0.5, 0.25], 0.1);
        assert!((p[0] - 0.9).abs() < 1e-5 && (p[1] + 2.1).abs() < 1e-5, "{p:?}");
        a.step(&mut p, &[-1.0, 2.0], 0.1);
        // m = [-0.055, 0.2225] / 0.19, v = [0.00125, 0.0040620...] / 0.001999
        let m0 = (0.9 * 0.05 - 0.1) / 0.19;
        let v0 = (0.999 * 0.00025 + 0.001) / (1.0 - 0.999f32 * 0.999);
        assert!((p[0] - (0.9 - 0.1 * m0 / (v0.sqrt() + 1e-8))).abs() < 1e-5, "{p:?}");
    }

    #[test]
    fn the_learning_rate_warms_up_then_falls_to_a_tenth() {
        // LambdaLR's factor: min(1, (s + 1) / warm) x (0.5 (1 + cos(pi s / steps)) 0.9 + 0.1), warm = steps / 20
        assert!((lr_at(0.05, 0, 800) - 0.05 / 40.0 * (0.9 * 0.5 * 2.0 + 0.1)).abs() < 1e-7);
        assert!((lr_at(0.05, 39, 800) - 0.05 * (0.5 * (1.0 + (std::f32::consts::PI * 39.0 / 800.0).cos()) * 0.9 + 0.1)).abs() < 1e-7);
        assert!((lr_at(0.05, 800, 800) - 0.005).abs() < 1e-7);
    }

    #[test]
    fn codes_files_read_back() {
        let p = std::env::temp_dir().join(format!("vxt-codes-{}.npy", std::process::id()));
        let codes = vec![vec![2i64; 1 + ACOUSTIC], (0..1 + ACOUSTIC as i64).map(|i| 2 + i % 21).collect()];
        write_codes(&p, &codes).unwrap();
        let back = read_codes(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(back, codes);
    }
}
