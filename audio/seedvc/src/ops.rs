//! The engine's kernels (ffi.rs) as checked calls on device pointers, and its matrices on the card (half or float32, with their
//! biases). The pointers are device memory the host never dereferences: the kernels read them on the GPU, so the calls are not `unsafe`
//! fns; what they rest on is the sizes the caller names.
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::Arc;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::ffi;

type P = *const c_void;

/// A float pointer `at` floats into a buffer
pub fn fp(b: &DevBuf, at: usize) -> *mut f32 {
    b.fp().wrapping_add(at)
}

/// A pointer `at` half values into a half buffer
pub fn hp(b: &DevBuf, at: usize) -> *mut c_void {
    (b.ptr() as *mut u8).wrapping_add(at * 2).cast()
}

/// The engine's kernels on one GPU
pub struct Ops {
    pub gpu: Arc<Gpu>,
    k: &'static ffi::Api,
}

impl Ops {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Ops> {
        Ok(Ops { gpu: gpu.clone(), k: ffi::api()? })
    }

    fn g(&self) -> *mut c_void {
        self.gpu.raw()
    }

    /// out half [m, c] = x * rsqrt(mean(x^2) + eps) * nw * mod[..c] + mod[c..2c]
    pub fn rms_ada(&self, x: *const f32, m: usize, c: usize, nw: &DevBuf, modv: *const f32, eps: f32, out: *mut c_void) -> Result<()> {
        // SAFETY: x [m, c] floats, nw c floats, mod 2 c floats, out [m, c] halves.
        ffi::check(unsafe { (self.k.rms_ada)(self.g(), x, m as i64, c as i64, nw.fp(), modv, eps, out) }, "adaptive RMS norm")
    }

    /// out half [m, f] = silu(x[:, :f]) * x[:, f:] for x half [m, 2 f]
    pub fn swiglu(&self, x: *const c_void, m: usize, f: usize, out: *mut c_void) -> Result<()> {
        // SAFETY: x [m, 2 f] halves, out [m, f] halves.
        ffi::check(unsafe { (self.k.swiglu)(self.g(), x, m as i64, f as i64, out) }, "swiglu")
    }

    /// out [m, ca + cb] = [a, b] (float32 inputs; out half when `half`)
    pub fn cat2(&self, a: *const f32, ca: usize, b: *const f32, cb: usize, m: usize, out: *mut c_void, half: bool) -> Result<()> {
        // SAFETY: a [m, ca], b [m, cb] floats, out [m, ca + cb].
        ffi::check(unsafe { (self.k.cat2)(self.g(), a, ca as i64, b, cb as i64, m as i64, out, half as i32) }, "concatenate rows")
    }

    /// out float32 [m, ca + cb + cc] = [a, b, c row]
    pub fn cat3_row(&self, a: *const f32, ca: usize, b: *const f32, cb: usize, c: *const f32, cc: usize, m: usize, out: *mut f32) -> Result<()> {
        // SAFETY: a [m, ca], b [m, cb], c cc floats, out [m, ca + cb + cc].
        ffi::check(unsafe { (self.k.cat3_row)(self.g(), a, ca as i64, b, cb as i64, c, cc as i64, m as i64, out) }, "concatenate rows")
    }

    /// out [2 l, n] = [xp + cc ; xp + cn (a row)]
    pub fn step_in(&self, xp: *const f32, cc: *const f32, cn: *const f32, l: usize, n: usize, out: *mut f32) -> Result<()> {
        // SAFETY: xp, cc [l, n] floats, cn n floats, out [2 l, n].
        ffi::check(unsafe { (self.k.step_in)(self.g(), xp, cc, cn, l as i64, n as i64, out) }, "flow input rows")
    }

    /// GroupNorm(1, c) over x [c, t] then Mish, in place; scratch: 520 floats or more
    pub fn gn_mish(&self, x: *mut f32, c: usize, t: usize, gamma: &DevBuf, beta: &DevBuf, eps: f32, scratch: &DevBuf) -> Result<()> {
        // SAFETY: x [c, t] floats, gamma / beta c floats, scratch 520 floats.
        ffi::check(unsafe { (self.k.gn_mish)(self.g(), x, c as i64, t as i64, gamma.fp(), beta.fp(), eps, scratch.fp()) }, "group norm")
    }

    pub fn avgpool2(&self, x: *const f32, h: usize, w: usize, c: usize, out: *mut f32) -> Result<()> {
        // SAFETY: x [h, w, c] floats, out [h / 2, w / 2, c].
        ffi::check(unsafe { (self.k.avgpool2)(self.g(), x, h as i64, w as i64, c as i64, out) }, "average pool")
    }

    pub fn convt2(&self, x: *const f32, h: usize, w: usize, ci: usize, wt: &DevBuf, co: usize, bias: Option<&DevBuf>, out: *mut f32) -> Result<()> {
        let bp = bias.map_or(std::ptr::null(), |b| b.fp() as *const f32);
        // SAFETY: x [h, w, ci] floats, wt [ci, co, 3, 3], out [2 h, 2 w, co].
        ffi::check(unsafe { (self.k.convt2)(self.g(), x, h as i64, w as i64, ci as i64, wt.fp(), co as i64, bp, out) }, "transposed convolution")
    }

    /// BigVGAN's anti-aliased SnakeBeta of x [b, c, l]
    pub fn aa_snake(&self, x: *const f32, b: usize, c: usize, l: usize, alpha: &DevBuf, beta: &DevBuf, up: &DevBuf, down: &DevBuf, out: *mut f32) -> Result<()> {
        // SAFETY: x and out [b, c, l] floats, alpha / beta c, filters 12.
        ffi::check(unsafe { (self.k.aa_snake)(self.g(), x, b as i64, c as i64, l as i64, alpha.fp(), beta.fp(), up.fp(), down.fp(), out) }, "anti-aliased snake")
    }

    /// Interleaved rotary on half rows (row r at position r % s), h heads of d from each row's start, rows `xs` halves apart
    pub fn rope_il(&self, x: *mut c_void, xs: usize, rows: usize, s: usize, h: usize, d: usize, inv_freq: &DevBuf) -> Result<()> {
        // SAFETY: rows of at least h * d halves, xs apart; inv_freq d / 2 floats.
        ffi::check(unsafe { (self.k.rope_il)(self.g(), x, xs as i64, rows as i64, s as i64, h as i64, d as i64, inv_freq.fp()) }, "interleaved rotary")
    }

    pub fn relu(&self, x: *mut f32, n: usize) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.lrelu)(self.g(), x, n as i64, 0.0) }, "relu")
    }

    pub fn avg3(&self, a: *const f32, b: *const f32, c: *const f32, n: usize, out: *mut f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.avg3)(self.g(), a, b, c, n as i64, out) }, "mean of three")
    }

    /// A 1-D convolution of a float32 signal x [b, ci, l] (weights [co, ci, k] as the checkpoint has them) padded `pad_l` ahead and
    /// `pad_r` behind; out [b, co, lo], lo = (l + pad_l + pad_r - dil (k - 1) - 1) / stride + 1. The weight is read once into oneDNN's layout
    /// and kept by its pointer: keep it alive and unchanged.
    pub fn conv1d(&self, x: *const f32, b: usize, ci: usize, l: usize, w: &DevBuf, co: usize, k: usize, bias: Option<&DevBuf>, stride: usize, dil: usize, pad_l: usize,
                  pad_r: usize, out: *mut f32) -> Result<usize> {
        let lo = (l + pad_l + pad_r - dil * (k - 1) - 1) / stride + 1;
        let bp = bias.map_or(std::ptr::null(), |b| b.fp() as *const f32);
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.conv1d_lr)(self.g(), 0, x, b as i64, ci as i64, l as i64, w.fp(), co as i64, k as i64, bp, stride as i64, dil as i64, pad_l as i64, pad_r as i64,
                                               out, lo as i64) }, "convolution")?;
        Ok(lo)
    }

    /// A transposed convolution (weights [ci, co, k]), `pad` cut from each end: out [b, co, (l - 1) stride + k - 2 pad]
    pub fn conv_t1d(&self, x: *const f32, b: usize, ci: usize, l: usize, w: &DevBuf, co: usize, k: usize, bias: Option<&DevBuf>, stride: usize, pad: usize, out: *mut f32) -> Result<usize> {
        let lo = (l - 1) * stride + k - 2 * pad;
        let bp = bias.map_or(std::ptr::null(), |b| b.fp() as *const f32);
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.conv1d_lr)(self.g(), 1, x, b as i64, ci as i64, l as i64, w.fp(), co as i64, k as i64, bp, stride as i64, 1, pad as i64, pad as i64,
                                               out, lo as i64) }, "transposed convolution")?;
        Ok(lo)
    }

    pub fn to_half(&self, x: *const f32, out: *mut c_void, n: usize) -> Result<()> {
        // SAFETY: n values each.
        ffi::check(unsafe { (self.k.to_half)(self.g(), x, out, n as i64) }, "to half")
    }

    pub fn add(&self, x: *mut f32, y: *const f32, n: usize) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.add)(self.g(), x, y, n as i64) }, "add")
    }

    /// lat += dt * (vu + cfg * (vc - vu))
    pub fn cfg_step(&self, lat: *mut f32, vc: *const f32, vu: *const f32, n: usize, cfg: f32, dt: f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.cfg_step)(self.g(), lat, vc, vu, n as i64, cfg, dt) }, "guided step")
    }

    /// out [c, r] = x [r, c] transposed
    pub fn transpose(&self, x: *const f32, r: usize, c: usize, out: *mut f32) -> Result<()> {
        // SAFETY: r c floats each.
        ffi::check(unsafe { (self.k.transpose)(self.g(), x, r as i64, c as i64, out) }, "transpose")
    }

    pub fn silu(&self, x: *mut f32, n: usize) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.silu)(self.g(), x, n as i64) }, "silu")
    }
}

/// A matrix [n, k] on the card, with its bias (float32) when it has one: half (`Dt::F16`, the matrix engines' products) or float32
pub struct Lin {
    pub w: DevBuf,
    pub b: Option<DevBuf>,
    pub n: usize,
    pub k: usize,
    pub dt: Dt,
}

impl Lin {
    /// From float32 values on the host: w [n, k] row-major, bias [n]
    pub fn from_host(ops: &Ops, w: &[f32], n: usize, k: usize, bias: Option<&[f32]>, half: bool) -> Result<Lin> {
        if w.len() != n * k || bias.is_some_and(|b| b.len() != n) {
            return Err(Error(format!("a matrix of {n} x {k} from {} values", w.len())));
        }
        let f = DevBuf::from_f32(&ops.gpu, w)?;
        let (w, dt) = if half {
            let h = DevBuf::new(&ops.gpu, n * k * 2)?;
            ops.to_half(f.fp(), h.ptr(), n * k)?;
            ops.gpu.sync()?;
            (h, Dt::F16)
        } else {
            (f, Dt::F32)
        };
        Ok(Lin { w, b: bias.map(|b| DevBuf::from_f32(&ops.gpu, b)).transpose()?, n, k, dt })
    }

    /// out [m, n] = x [m, k] . W^T + bias: x in this matrix's type, out in `out_dt`
    pub fn apply(&self, nsd: &Nsd, x: P, m: usize, out: *mut c_void, out_dt: Dt) -> Result<()> {
        let bias = self.b.as_ref().map_or(none(), |b| b.ptr() as P);
        nsd.linear(x, self.dt, m, self.k, self.w.ptr(), self.n, bias, out, out_dt).map_err(|e| Error(e.0))
    }

    pub fn bytes(&self) -> usize {
        self.w.len + self.b.as_ref().map_or(0, |b| b.len)
    }
}

/// Weight-norm's weight: g * v / ||v|| per row of v [rows, cols] (dim 0), g [rows]
pub fn weight_norm(g: &[f32], v: &[f32], rows: usize) -> Vec<f32> {
    let cols = v.len() / rows;
    let mut o = vec![0f32; v.len()];
    for r in 0..rows {
        let row = &v[r * cols..(r + 1) * cols];
        let n = row.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
        let s = if n > 0.0 { g[r] as f64 / n } else { 0.0 };
        for (d, x) in o[r * cols..(r + 1) * cols].iter_mut().zip(row) {
            *d = (*x as f64 * s) as f32;
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_norm_gives_each_row_the_norm_g() {
        let w = weight_norm(&[2.0, 1.0], &[3.0, 4.0, 0.0, 5.0], 2);
        assert!((w[0] - 1.2).abs() < 1e-6 && (w[1] - 1.6).abs() < 1e-6);
        assert!((w[3] - 1.0).abs() < 1e-6 && w[2] == 0.0);
    }
}
