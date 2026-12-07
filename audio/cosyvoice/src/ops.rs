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

    /// out half [m, c] = LN(x) (no affine) * (1 + scale) + shift
    pub fn ln_mod(&self, x: *const f32, m: usize, c: usize, shift: *const f32, scale: *const f32, eps: f32, out: *mut c_void) -> Result<()> {
        // SAFETY: x [m, c] floats, shift / scale c floats, out [m, c] halves.
        ffi::check(unsafe { (self.k.ln_mod)(self.g(), x, m as i64, c as i64, shift, scale, eps, out) }, "adaLN norm")
    }

    /// Interleaved rotary on half rows (row r at position r % s), h heads of d from each row's start, rows `xs` halves apart
    pub fn rope_il(&self, x: *mut c_void, xs: usize, rows: usize, s: usize, h: usize, d: usize, inv_freq: &DevBuf) -> Result<()> {
        // SAFETY: rows of at least h * d halves, xs apart; inv_freq d / 2 floats.
        ffi::check(unsafe { (self.k.rope_il)(self.g(), x, xs as i64, rows as i64, s as i64, h as i64, d as i64, inv_freq.fp()) }, "interleaved rotary")
    }

    pub fn dit_in(&self, x: *const f32, cond: *const f32, mu: *const f32, spk: *const f32, l: usize, out: *mut c_void) -> Result<()> {
        // SAFETY: l x 80 floats each (spk 80), out 2 l x 320 halves.
        ffi::check(unsafe { (self.k.dit_in)(self.g(), x, cond, mu, spk, l as i64, out) }, "flow input rows")
    }

    pub fn gconv_mish(&self, x: *const f32, b: usize, l: usize, c: usize, groups: usize, k: usize, w: &DevBuf, bias: &DevBuf, res: *const f32, out: *mut f32) -> Result<()> {
        // SAFETY: b l c floats in and out, w [c, k, c / groups], bias c.
        ffi::check(unsafe { (self.k.gconv_mish)(self.g(), x, b as i64, l as i64, c as i64, groups as i64, k as i64, w.fp(), bias.fp(), res, out) }, "grouped convolution")
    }

    pub fn fsmn(&self, v: *const f32, vs: usize, l: usize, c: usize, k: usize, w: &DevBuf, out: *mut f32) -> Result<()> {
        // SAFETY: l rows of c floats vs apart in, l c out, w [c, k].
        ffi::check(unsafe { (self.k.fsmn)(self.g(), v, vs as i64, l as i64, c as i64, k as i64, w.fp(), out) }, "fsmn")
    }

    pub fn lrelu_up(&self, x: *const f32, c: usize, l: usize, u: usize, slope: f32, out: *mut f32) -> Result<()> {
        // SAFETY: c l floats in, c l u out.
        ffi::check(unsafe { (self.k.lrelu_up)(self.g(), x, c as i64, l as i64, u as i64, slope, out) }, "leaky relu + upsample")
    }

    pub fn lrelu(&self, x: *mut f32, n: usize, slope: f32) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.lrelu)(self.g(), x, n as i64, slope) }, "leaky relu")
    }

    pub fn elu(&self, x: *mut f32, n: usize) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.elu)(self.g(), x, n as i64) }, "elu")
    }

    pub fn avg3(&self, a: *const f32, b: *const f32, c: *const f32, n: usize, out: *mut f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.avg3)(self.g(), a, b, c, n as i64, out) }, "mean of three")
    }

    pub fn reflect_front(&self, x: *const f32, c: usize, l: usize, out: *mut f32) -> Result<()> {
        // SAFETY: c l floats in, c (l + 1) out.
        ffi::check(unsafe { (self.k.reflect_front)(self.g(), x, c as i64, l as i64, out) }, "reflection pad")
    }

    pub fn f0_head(&self, x: *const f32, c: usize, t: usize, w: &DevBuf, bias: f32, out: *mut f32) -> Result<()> {
        // SAFETY: c t floats in, c weights, t out.
        ffi::check(unsafe { (self.k.f0_head)(self.g(), x, c as i64, t as i64, w.fp(), bias, out) }, "F0 head")
    }

    pub fn repeat2(&self, x: *const f32, l: usize, c: usize, out: *mut f32) -> Result<()> {
        // SAFETY: l c floats in, 2 l c out.
        ffi::check(unsafe { (self.k.repeat2)(self.g(), x, l as i64, c as i64, out) }, "repeat rows")
    }

    pub fn istft16(&self, x: *const f32, frames: usize, limit: f32, out: *mut f32) -> Result<()> {
        // SAFETY: 18 frames floats in, 4 (frames - 1) out.
        ffi::check(unsafe { (self.k.istft16)(self.g(), x, frames as i64, limit, out) }, "inverse STFT")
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

    /// Rotate-half rotary positions (float32): row r at p0 + r % s, h heads of d, rows `xs` apart, in place
    pub fn rope(&self, x: *mut f32, xs: usize, rows: usize, s: usize, h: usize, d: usize, inv_freq: &DevBuf, p0: usize) -> Result<()> {
        // SAFETY: rows of h * d floats xs apart; inv_freq d / 2 floats.
        ffi::check(unsafe { (self.k.rope)(self.g(), x, xs as i64, rows as i64, s as i64, h as i64, d as i64, inv_freq.fp(), p0 as i64) }, "rope")
    }

    /// Snake: x + sin^2(alpha x) / (alpha + 1e-9) per channel of x [c, l]
    pub fn snake(&self, x: *const f32, c: usize, l: usize, alpha: &DevBuf, out: *mut f32) -> Result<()> {
        // SAFETY: c l floats each, alpha c.
        ffi::check(unsafe { (self.k.snake)(self.g(), x, c as i64, l as i64, alpha.fp(), out) }, "snake")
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
