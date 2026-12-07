//! The engine's kernels (ffi.rs) as checked calls on device pointers, and its weights: half matrices read from the
//! checkpoint's safetensors (bf16 / f32, converted on the GPU) and float32 tensors. (FireRedTTS3's ops, with this
//! engine's kernels beside them.)
//!
//! The pointers are device memory the host never dereferences: the kernels read them on the GPU, so the calls are not
//! `unsafe` fns; what they rest on is the sizes the caller names.
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::{SafeTensors, StTensor};

use crate::ffi;

type P = *const c_void;

/// A float pointer `at` floats into a buffer
pub fn fp(b: &DevBuf, at: usize) -> *mut f32 {
    b.fp().wrapping_add(at)
}

/// A null pointer (an absent bias)
pub fn nul() -> P {
    none()
}

/// Floats as their bytes
pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// The engine's kernels on one GPU, and the shared diffusion kernels
pub struct Ops {
    pub gpu: Arc<Gpu>,
    pub nsd: Nsd,
    k: &'static ffi::Api,
}

impl Ops {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Ops> {
        Ok(Ops { gpu: gpu.clone(), nsd: Nsd::new(gpu)?, k: ffi::api()? })
    }

    fn g(&self) -> *mut c_void {
        self.gpu.raw()
    }

    /// out[m] (+)= x[m] . W^T + bias, m <= 8, out rows `ldo` apart (the decode's product: the matrix read once)
    pub fn gemv(&self, x: *const f32, m: usize, k: usize, w: &Mat, bias: P, out: *mut f32, ldo: usize, acc: bool) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.gemv)(self.g(), x, m as i64, k as i64, w.w.ptr(), 0, std::ptr::null(), w.n as i64, bias.cast(), out, ldo as i64, acc as i32) }, "gemv")
    }

    pub fn to_half(&self, x: *const f32, out: *mut c_void, n: usize) -> Result<()> {
        // SAFETY: n values each.
        ffi::check(unsafe { (self.k.to_half)(self.g(), x, out, n as i64) }, "to half")
    }

    pub fn bf16_to_float(&self, x: P, out: *mut f32, n: usize) -> Result<()> {
        // SAFETY: n values each.
        ffi::check(unsafe { (self.k.bf16_to_float)(self.g(), x.cast(), out, n as i64) }, "bf16 to float")
    }

    pub fn add(&self, x: *mut f32, y: *const f32, n: usize) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.add)(self.g(), x, y, n as i64) }, "add")
    }

    pub fn transpose(&self, x: *const f32, r: usize, c: usize, out: *mut f32) -> Result<()> {
        // SAFETY: r x c floats each.
        ffi::check(unsafe { (self.k.transpose)(self.g(), x, r as i64, c as i64, out) }, "transpose")
    }

    /// A 1-D convolution on oneDNN of x [ci, l] by w [co, ci, k] (float32, kept alive: its reordered copy is cached by its
    /// pointer), `pl` zeros ahead and `pr` behind, stride, dilation: out [co, lo]
    pub fn conv(&self, x: *const f32, ci: usize, l: usize, w: &DevBuf, co: usize, k: usize, bias: *const f32, stride: usize, dil: usize, pl: usize, pr: usize,
                out: *mut f32) -> Result<usize> {
        let lo = (l + pl + pr - dil * (k - 1) - 1) / stride + 1;
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.conv1d_lr)(self.g(), 0, x, 1, ci as i64, l as i64, w.fp(), co as i64, k as i64, bias, stride as i64, dil as i64, pl as i64,
                                               pr as i64, out, lo as i64) }, "conv1d")?;
        Ok(lo)
    }

    /// The causal transposed convolution (k = 2 stride, the last `stride` outputs cut): x [ci, l], w [ci, co, k] -> out
    /// [co, l * stride]
    pub fn conv_up(&self, x: *const f32, ci: usize, l: usize, w: &DevBuf, co: usize, k: usize, bias: *const f32, stride: usize, out: *mut f32) -> Result<()> {
        // SAFETY: as conv.
        ffi::check(unsafe { (self.k.conv1d_lr)(self.g(), 1, x, 1, ci as i64, l as i64, w.fp(), co as i64, k as i64, bias, stride as i64, 1, 0,
                                               (k - stride) as i64, out, (l * stride) as i64) }, "conv_transpose1d")
    }

    /// q and k of `rows` rows (`xs` floats apart: hq heads of d, then hk heads): each head RMS-normed by its weight
    /// (`qw` / `kw` [d], or none) and rotated in halves (`inv_freq` [d / 2]); row r at position p0 + r % s
    pub fn qk_rope(&self, x: *mut f32, xs: usize, rows: usize, s: usize, hq: usize, hk: usize, d: usize, qw: Option<&DevBuf>, kw: Option<&DevBuf>, eps: f32,
                   inv_freq: &DevBuf, p0: usize) -> Result<()> {
        let np = std::ptr::null();
        // SAFETY: rows of (hq + hk) x d floats xs apart; the weights d floats, inv_freq d / 2.
        ffi::check(unsafe { (self.k.qk_rope)(self.g(), x, xs as i64, rows as i64, s as i64, hq as i64, hk as i64, d as i64, qw.map_or(np, |b| b.fp() as *const f32),
                                             kw.map_or(np, |b| b.fp() as *const f32), eps, inv_freq.fp(), p0 as i64) }, "q / k norm + rope")
    }

    pub fn leaky(&self, x: *mut f32, n: usize, slope: f32) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.leaky)(self.g(), x, n as i64, slope) }, "leaky relu")
    }

    pub fn axpy(&self, acc: *mut f32, x: *const f32, n: usize, s: f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.axpy)(self.g(), acc, x, n as i64, s) }, "axpy")
    }

    pub fn add_row(&self, x: *mut f32, y: *const f32, rows: usize, c: usize) -> Result<()> {
        // SAFETY: x [rows, c], y [c].
        ffi::check(unsafe { (self.k.add_row)(self.g(), x, y, rows as i64, c as i64) }, "add row")
    }

    pub fn silu(&self, x: *mut f32, n: usize) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.silu)(self.g(), x, n as i64, x) }, "silu")
    }

    /// x += dt * (vc + cfg * (vc - vu)) over n
    pub fn euler(&self, x: *mut f32, vc: *const f32, vu: *const f32, n: usize, cfg: f32, dt: f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.euler)(self.g(), x, vc, vu, n as i64, cfg, dt) }, "euler")
    }

    /// Whether caches of g x hkv x t x d values are float32 (4 bytes a value) or half (2): their size says
    fn cache_f32(c: &DevBuf, g: usize, hkv: usize, t: usize, d: usize) -> Result<bool> {
        let n = g * hkv * t * d;
        match c.len {
            l if l == 4 * n => Ok(true),
            l if l == 2 * n => Ok(false),
            l => Err(Error(format!("a cache of {l} bytes for {g} x {hkv} x {t} x {d} values"))),
        }
    }

    /// Attention of g groups of s rows against their caches [g, hkv, t, d] (half or float32: the buffers' size says; dts.h)
    pub fn attn(&self, q: *const f32, qs: usize, kc: &DevBuf, vc: &DevBuf, g: usize, s: usize, hq: usize, hkv: usize, d: usize, t: usize, p0: usize, causal: bool,
                out: *mut f32) -> Result<()> {
        let f32c = Self::cache_f32(kc, g, hkv, t, d)?;
        // SAFETY: the caller's buffers hold the sizes named; the caches [g, hkv, t, d] of the type their size gives.
        ffi::check(unsafe { (self.k.attn)(self.g(), q, qs as i64, kc.ptr(), vc.ptr(), g as i64, s as i64, hq as i64, hkv as i64, d as i64, t as i64, p0 as i64,
                                          causal as i32, f32c as i32, out) }, "attention")
    }

    pub fn kv_store(&self, k: *const f32, v: *const f32, ks: usize, g: usize, s: usize, hkv: usize, d: usize, t: usize, p0: usize, kc: &DevBuf, vc: &DevBuf)
                    -> Result<()> {
        let f32c = Self::cache_f32(kc, g, hkv, t, d)?;
        // SAFETY: as attn.
        ffi::check(unsafe { (self.k.kv_store)(self.g(), k, v, ks as i64, g as i64, s as i64, hkv as i64, d as i64, t as i64, p0 as i64, f32c as i32, kc.ptr(),
                                              vc.ptr()) }, "kv store")
    }

    /// x[r] += y[r] * gate first when `res` = (y, gate, gate stride) is given, then out[r] = LN(x[r]) * (1 + scale) + shift; the
    /// row's group r / per: gate at gate + group * stride, shift at md + group * ms, scale C further
    pub fn ln_mod(&self, x: *mut f32, res: Option<(*const f32, *const f32, usize)>, m: usize, c: usize, per: usize, md: *const f32, ms: usize, eps: f32,
                  out: *mut f32) -> Result<()> {
        let np = std::ptr::null();
        let (y, gate, gs) = res.unwrap_or((np, np, 0));
        // SAFETY: x, y and out [m, c]; the gates and modulations the groups name.
        ffi::check(unsafe { (self.k.ln_mod)(self.g(), x, y, gate, gs as i64, m as i64, c as i64, per as i64, md, ms as i64, eps, out) }, "adaptive layer norm")
    }

    pub fn aa_snake(&self, x: *const f32, c: usize, l: usize, la: &DevBuf, lb: &DevBuf, up: &DevBuf, down: &DevBuf, fstride: usize, out: *mut f32) -> Result<()> {
        // SAFETY: x and out [c, l]; la / lb c floats; the filters [c or 1, 12].
        ffi::check(unsafe { (self.k.aa_snake)(self.g(), x, c as i64, l as i64, la.fp(), lb.fp(), up.fp(), down.fp(), fstride as i64, out) }, "snake")
    }

    pub fn lstm_step(&self, gx: *const f32, whh: &DevBuf, h: usize, h_prev: *const f32, c: *mut f32, h_out: *mut f32) -> Result<()> {
        // SAFETY: gx 4h, whh [4h, h], h_prev / c / h_out h floats.
        ffi::check(unsafe { (self.k.lstm_step)(self.g(), gx, whh.fp(), h as i64, h_prev, c, h_out) }, "lstm step")
    }

    pub fn clamp(&self, x: *mut f32, n: usize, lo: f32, hi: f32) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.clamp)(self.g(), x, n as i64, lo, hi) }, "clamp")
    }

    /// RMS norm rows (weight [c]) into out (f32)
    pub fn rms(&self, x: *const f32, m: usize, c: usize, w: &DevBuf, eps: f32, out: *mut f32) -> Result<()> {
        self.nsd.rms_norm_mod(x.cast(), Dt::F32, m, c, w.ptr(), eps, none(), none(), none(), out.cast(), Dt::F32)
    }

    /// out [m, n] = x [m, k] . W^T + bias in float32 on oneDNN (the AudioVAE's float32 matrices)
    pub fn linear_f32(&self, x: *const f32, m: usize, k: usize, w: &DevBuf, n: usize, bias: P, out: *mut f32) -> Result<()> {
        self.nsd.linear(x.cast(), Dt::F32, m, k, w.ptr(), n, bias, out.cast(), Dt::F32)
    }
}

/// A matrix [n, k] on the GPU, half
pub struct Mat {
    pub w: DevBuf,
    pub n: usize,
    pub k: usize,
}

impl Mat {
    /// out [m, n] f32 = x [m, k] f32 . W^T + bias: up to 8 rows by the decode's product (float32 activations against the
    /// half matrix, read once), more by oneDNN's half GEMM (x converted into `xh`, m * k halfs)
    pub fn apply(&self, ops: &Ops, x: *const f32, m: usize, xh: &DevBuf, bias: P, out: *mut f32) -> Result<()> {
        if m <= 8 && self.k.is_multiple_of(256) {
            return ops.gemv(x, m, self.k, self, bias, out, self.n, false);
        }
        if xh.len < m * self.k * 2 {
            return Err(Error(format!("a half staging buffer of {} bytes for {m} x {}", xh.len, self.k)));
        }
        ops.to_half(x, xh.ptr(), m * self.k)?;
        ops.nsd.linear(xh.ptr(), Dt::F16, m, self.k, self.w.ptr(), self.n, bias, out.cast(), Dt::F32)
    }

    /// The same in float32 activations throughout: groups of 8 rows by the decode's product (the language model's
    /// prompt, whose activations pass half precision's range); `acc` adds into out
    pub fn apply_f32(&self, ops: &Ops, x: *const f32, m: usize, bias: P, out: *mut f32, acc: bool) -> Result<()> {
        for r0 in (0..m).step_by(8) {
            let r = (m - r0).min(8);
            ops.gemv(x.wrapping_add(r0 * self.k), r, self.k, self, bias, out.wrapping_add(r0 * self.n), self.n, acc)?;
        }
        Ok(())
    }

    /// A matrix from float32 rows on the host: half
    pub fn from_host(ops: &Ops, w: &[f32], n: usize, k: usize) -> Result<Mat> {
        if w.len() != n * k {
            return Err(Error(format!("a {n} x {k} matrix from {} values", w.len())));
        }
        let f = DevBuf::from_f32(&ops.gpu, w)?;
        let h = DevBuf::new(&ops.gpu, n * k * 2)?;
        ops.to_half(f.fp(), h.ptr(), n * k)?;
        ops.gpu.sync()?;
        Ok(Mat { w: h, n, k })
    }

    pub fn bytes(&self) -> usize {
        self.w.len
    }
}

/// A projection with its bias (float32 on the GPU, or none)
pub struct Proj {
    pub m: Mat,
    pub b: Option<DevBuf>,
}

impl Proj {
    pub fn load(ops: &Ops, f: &Shards, name: &str) -> Result<Proj> {
        let b = if f.has(&format!("{name}.bias")) { Some(f.dev_f32(ops, &format!("{name}.bias"))?) } else { None };
        Ok(Proj { m: f.mat1(ops, &format!("{name}.weight"))?, b })
    }

    pub fn bias(&self) -> P {
        self.b.as_ref().map_or(nul(), |b| b.ptr() as P)
    }

    pub fn apply(&self, ops: &Ops, x: *const f32, m: usize, xh: &DevBuf, out: *mut f32) -> Result<()> {
        self.m.apply(ops, x, m, xh, self.bias(), out)
    }

    pub fn apply_f32(&self, ops: &Ops, x: *const f32, m: usize, out: *mut f32, acc: bool) -> Result<()> {
        self.m.apply_f32(ops, x, m, self.bias(), out, acc)
    }
}

/// A model's safetensors files, its tensors found by name across them
pub struct Shards {
    files: Vec<SafeTensors>,
}

impl Shards {
    pub fn open(paths: &[&Path]) -> Result<Shards> {
        if paths.is_empty() {
            return Err(Error("no files".into()));
        }
        let files = paths.iter().map(|p| SafeTensors::open(p).map_err(|e| Error(e.0))).collect::<Result<Vec<_>>>()?;
        Ok(Shards { files })
    }

    pub fn has(&self, name: &str) -> bool {
        self.files.iter().any(|f| f.tensor(name).is_some())
    }

    pub fn find(&self, name: &str) -> Result<(&SafeTensors, &StTensor)> {
        self.files.iter().find_map(|f| f.tensor(name).map(|t| (f, t))).ok_or_else(|| {
            Error(format!("{}: no tensor {name}", self.files[0].path.display()))
        })
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.find(name)?.1.shape.iter().map(|d| *d as usize).collect())
    }

    /// The tensors' names
    pub fn names(&self) -> Vec<String> {
        self.files.iter().flat_map(|f| f.tensors.iter().map(|t| t.name.clone())).collect()
    }

    /// A tensor as float32 on the host
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (f, _) = self.find(name)?;
        f.f32(name).map_err(|e| Error(e.0))
    }

    /// Rows [r0, r1) of a bf16 / f32 tensor as float32 on the host
    pub fn rows_f32(&self, name: &str, r0: usize, r1: usize) -> Result<Vec<f32>> {
        let (f, t) = self.find(name)?;
        let row: usize = t.shape.iter().skip(1).product::<u64>() as usize;
        let es = elem(t)?;
        let mut b = vec![0u8; (r1 - r0) * row * es];
        f.read_into(t, (r0 * row * es) as u64, &mut b).map_err(|e| Error(e.0))?;
        Ok(match t.dtype.as_str() {
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            _ => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        })
    }

    /// A tensor as float32 on the GPU
    pub fn dev_f32(&self, ops: &Ops, name: &str) -> Result<DevBuf> {
        let (f, t) = self.find(name)?;
        let n = t.elements() as usize;
        let es = elem(t)?;
        let mut b = vec![0u8; n * es];
        f.read_into(t, 0, &mut b).map_err(|e| Error(e.0))?;
        let out = DevBuf::f32(&ops.gpu, n)?;
        if es == 4 {
            out.write(0, &b)?;
        } else {
            let stage = DevBuf::new(&ops.gpu, n * 2)?;
            stage.write(0, &b)?;
            ops.bf16_to_float(stage.ptr(), out.fp(), n)?;
        }
        ops.gpu.sync()?;
        Ok(out)
    }

    /// A matrix from whole tensors stacked by rows, every one `k` wide: half
    pub fn mat(&self, ops: &Ops, names: &[&str]) -> Result<Mat> {
        let mut k = 0;
        let mut n = 0;
        for name in names {
            let s = self.shape(name)?;
            let kk: usize = s.iter().skip(1).product();
            if k != 0 && kk != k {
                return Err(Error(format!("{name}: {kk} wide, the matrix {k}")));
            }
            k = kk;
            n += s[0];
        }
        let w = DevBuf::new(&ops.gpu, n * k * 2)?;
        let mut row = 0;
        for name in names {
            let f = self.dev_f32(ops, name)?;
            let rows = f.floats() / k;
            ops.to_half(f.fp(), w.ptr().wrapping_byte_add(row * k * 2), rows * k)?;
            ops.gpu.sync()?;
            row += rows;
        }
        Ok(Mat { w, n, k })
    }

    /// A whole tensor as a matrix
    pub fn mat1(&self, ops: &Ops, name: &str) -> Result<Mat> {
        self.mat(ops, &[name])
    }

    /// Biases of whole tensors stacked (float32 on the GPU); a missing one as zeros of `zeros[i]`
    pub fn bias_cat(&self, ops: &Ops, names: &[&str], zeros: &[usize]) -> Result<DevBuf> {
        let mut v = Vec::new();
        for (i, name) in names.iter().enumerate() {
            if self.has(name) {
                v.extend(self.f32(name)?);
            } else {
                v.extend(std::iter::repeat_n(0.0, zeros[i]));
            }
        }
        DevBuf::from_f32(&ops.gpu, &v)
    }
}

fn elem(t: &StTensor) -> Result<usize> {
    match t.dtype.as_str() {
        "BF16" => Ok(2),
        "F32" => Ok(4),
        d => Err(Error(format!("{}: {d}, not bf16 or f32", t.name))),
    }
}
