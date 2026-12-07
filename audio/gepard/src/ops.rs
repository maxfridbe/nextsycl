//! The engine's kernels (ffi.rs) as checked calls on device pointers, and its matrices: half, read from the checkpoint's
//! safetensors (bf16) or made on the host, converted on the GPU. (FireRedTTS3's ops, trimmed, with this engine's kernels.)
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
type M = *mut c_void;

/// A float pointer `at` floats into a buffer
pub fn fp(b: &DevBuf, at: usize) -> *mut f32 {
    b.fp().wrapping_add(at)
}

/// A null pointer (an absent bias)
pub fn nul() -> P {
    none()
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

    fn g(&self) -> M {
        self.gpu.raw()
    }

    /// out[m] (+)= x[m] . W^T (+ bias), m < M <= 8, out rows `ldo` apart
    pub fn gemv(&self, x: *const f32, m: usize, k: usize, w: &Mat, bias: P, out: *mut f32, ldo: usize, acc: bool) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.gemv)(self.g(), x, m as i64, k as i64, w.w.ptr(), 0, std::ptr::null(), w.n as i64, bias.cast(), out, ldo as i64, acc as i32) }, "gemv")
    }

    pub fn kv_store(&self, k: *const f32, v: *const f32, ks: usize, s: usize, hkv: usize, d: usize, t: usize, p0: usize, kc: &DevBuf, vc: &DevBuf) -> Result<()> {
        // SAFETY: rows of ks floats; the cache [hkv, t, d] half.
        ffi::check(unsafe { (self.k.kv_store)(self.g(), k, v, ks as i64, 1, s as i64, hkv as i64, d as i64, t as i64, p0 as i64, kc.ptr(), vc.ptr()) }, "kv store")
    }

    pub fn to_half(&self, x: *const f32, out: M, n: usize) -> Result<()> {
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

    /// x = a * p + b * q (n values)
    pub fn blend(&self, x: *mut f32, p: *const f32, q: *const f32, n: usize, a: f32, b: f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.blend)(self.g(), x, p, q, n as i64, a, b) }, "blend")
    }

    /// A 1-D convolution on oneDNN: x [ci, l] -> out [co, lo], w [co, ci, k] (kept alive: oneDNN's copy is cached by its
    /// pointer), `pl` zeros ahead and `pr` behind
    pub fn conv(&self, x: *const f32, ci: usize, l: usize, w: &DevBuf, co: usize, k: usize, bias: *const f32, stride: usize, dil: usize, pl: usize, pr: usize,
                out: *mut f32, lo: usize) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.conv1d_lr)(self.g(), 0, x, 1, ci as i64, l as i64, w.fp(), co as i64, k as i64, bias, stride as i64, dil as i64, pl as i64,
                                               pr as i64, out, lo as i64) }, "conv1d")
    }

    /// Per-head RMS norm (weight `w` [d]) and rotate-half rotary positions (`inv_freq` [d / 2]), in place on rows of h heads
    /// x d `xs` floats apart: row r at position p0 + r
    pub fn qk_rope(&self, x: *mut f32, xs: usize, rows: usize, h: usize, d: usize, w: &DevBuf, eps: f32, inv_freq: &DevBuf, p0: usize) -> Result<()> {
        // SAFETY: rows of h x d floats xs apart; w d floats, inv_freq d / 2.
        ffi::check(unsafe { (self.k.qk_rope)(self.g(), x, xs as i64, rows as i64, rows.max(1) as i64, h as i64, d as i64, w.fp(), eps, inv_freq.fp(), p0 as i64) },
                   "qk norm + rope")
    }

    /// Floats of scratch `attn` needs
    pub fn attn_scratch(&self, s: usize, hq: usize, t: usize) -> usize {
        // SAFETY: arithmetic only.
        unsafe { (self.k.attn_scratch)(s as i64, hq as i64, t as i64) as usize }
    }

    /// Gated causal attention of s rows (positions p0..) against the cache [hkv, t, d] half (gp.h)
    pub fn attn(&self, q: *const f32, gate: *const f32, qs: usize, kc: &DevBuf, vc: &DevBuf, s: usize, hq: usize, hkv: usize, d: usize, t: usize, p0: usize,
                part: &DevBuf, out: *mut f32) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named; part attn_scratch floats.
        ffi::check(unsafe { (self.k.attn)(self.g(), q, gate, qs as i64, kc.ptr(), vc.ptr(), s as i64, hq as i64, hkv as i64, d as i64, t as i64, p0 as i64,
                                          part.fp(), out) }, "attention")
    }

    pub fn half_snake(&self, x: *mut f32, c: usize, l: usize, snake_c: usize, alpha: P) -> Result<()> {
        // SAFETY: x [c, l]; alpha snake_c floats.
        ffi::check(unsafe { (self.k.half_snake)(self.g(), x, c as i64, l as i64, snake_c as i64, alpha.cast()) }, "half snake")
    }

    pub fn up(&self, x: *const f32, ci: usize, l: usize, w: &DevBuf, co: usize, k: usize, s: usize, bias: &DevBuf, out: *mut f32) -> Result<()> {
        // SAFETY: x [ci, l], w [ci, k], bias co, out [co, l s].
        ffi::check(unsafe { (self.k.up)(self.g(), x, ci as i64, l as i64, w.fp(), co as i64, k as i64, s as i64, bias.fp(), out) }, "transposed conv")
    }

    pub fn pad_rep(&self, x: *const f32, c: usize, l: usize, pl: usize, pr: usize, out: *mut f32) -> Result<()> {
        // SAFETY: x [c, l], out [c, pl + l + pr].
        ffi::check(unsafe { (self.k.pad_rep)(self.g(), x, c as i64, l as i64, pl as i64, pr as i64, out) }, "replicate pad")
    }
}

/// A matrix [n, k] half on the GPU
pub struct Mat {
    pub w: DevBuf,
    pub n: usize,
    pub k: usize,
}

impl Mat {
    /// out [m, n] f32 = x [m, k] f32 . W^T + bias: a few rows by the engine's own product (bound by reading W once), more by
    /// oneDNN's half GEMM (x converted into `xh`, a half buffer of m * k)
    pub fn apply(&self, ops: &Ops, nsd: &Nsd, x: *const f32, m: usize, xh: &DevBuf, bias: P, out: *mut f32) -> Result<()> {
        if m <= 8 && self.k.is_multiple_of(256) {
            return ops.gemv(x, m, self.k, self, bias, out, self.n, false);
        }
        if xh.len < m * self.k * 2 {
            return Err(Error(format!("a half staging buffer of {} bytes for {m} x {}", xh.len, self.k)));
        }
        ops.to_half(x, xh.ptr(), m * self.k)?;
        nsd.linear(xh.ptr(), Dt::F16, m, self.k, self.w.ptr(), self.n, bias, out.cast(), Dt::F32)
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

/// The checkpoint's safetensors file, its tensors found by name
pub struct Weights {
    file: SafeTensors,
}

impl Weights {
    pub fn open(path: &Path) -> Result<Weights> {
        Ok(Weights { file: SafeTensors::open(path).map_err(|e| Error(e.0))? })
    }

    pub fn find(&self, name: &str) -> Result<&StTensor> {
        self.file.tensor(name).ok_or_else(|| Error(format!("{}: no tensor {name} (not Gepard's checkpoint?)", self.file.path.display())))
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.find(name)?.shape.iter().map(|d| *d as usize).collect())
    }

    /// Rows [r0, r1) of a 2-D (or more: rows of the rest) bf16 / f32 tensor as float32 on the host
    pub fn rows_f32(&self, name: &str, r0: usize, r1: usize) -> Result<Vec<f32>> {
        let t = self.find(name)?;
        let row: usize = t.shape.iter().skip(1).product::<u64>() as usize;
        let es = elem(t)?;
        let mut b = vec![0u8; (r1 - r0) * row * es];
        self.file.read_into(t, (r0 * row * es) as u64, &mut b).map_err(|e| Error(e.0))?;
        Ok(match t.dtype.as_str() {
            "BF16" => b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect(),
            _ => b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        })
    }

    /// A whole tensor as float32 on the host
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let r = self.shape(name)?.first().copied().unwrap_or(1);
        self.rows_f32(name, 0, r)
    }

    /// A tensor as float32 on the GPU, `add` added to every value (Qwen3.5's norms keep weight - 1)
    pub fn dev_f32(&self, ops: &Ops, name: &str, add: f32) -> Result<DevBuf> {
        let v: Vec<f32> = self.f32(name)?.into_iter().map(|x| x + add).collect();
        DevBuf::from_f32(&ops.gpu, &v)
    }

    /// A matrix from row ranges of tensors, stacked: [(name, r0, r1)], every part `k` wide; half on the GPU
    pub fn mat(&self, ops: &Ops, parts: &[(&str, usize, usize)]) -> Result<Mat> {
        let mut rows: Vec<f32> = Vec::new();
        let mut k = 0;
        let mut n = 0;
        for (name, r0, r1) in parts {
            let s = self.shape(name)?;
            let kk: usize = s.iter().skip(1).product();
            if k != 0 && kk != k {
                return Err(Error(format!("{name}: {kk} wide, the matrix {k}")));
            }
            if *r1 > s[0] || r0 >= r1 {
                return Err(Error(format!("{name}: rows {r0}..{r1} of {}", s[0])));
            }
            k = kk;
            n += r1 - r0;
            rows.extend(self.rows_f32(name, *r0, *r1)?);
        }
        Mat::from_host(ops, &rows, n, k)
    }

    /// A whole tensor as a matrix
    pub fn mat1(&self, ops: &Ops, name: &str) -> Result<Mat> {
        let r = self.shape(name)?[0];
        self.mat(ops, &[(name, 0, r)])
    }
}

pub const GEMV_ACC: i32 = 1;
pub const GEMV_NORM: i32 = 2;
pub const GEMV_SWIGLU: i32 = 4;

/// The silo's kernels (ffi::Silo) on one GPU
#[derive(Clone)]
pub struct Kern {
    pub gpu: Arc<Gpu>,
    k: &'static ffi::Silo,
}

impl Kern {
    /// The silo's kernels, None without the silo (or NS_SILO=0), or when it does not take the backbone's shapes
    pub fn new(gpu: &Arc<Gpu>) -> Result<Option<Kern>> {
        let Some(k) = ffi::silo()? else { return Ok(None) };
        // SAFETY: arithmetic only.
        if unsafe { (k.supported)(256, 4, 1024) } != 1 {
            return Ok(None);
        }
        Ok(Some(Kern { gpu: gpu.clone(), k }))
    }

    fn g(&self) -> M {
        self.gpu.raw()
    }

    /// out[m] (+)= x[m] . W^T (+ bias), m < M <= 8, rows of out `ldo` apart; flags: GEMV_ACC, GEMV_NORM (x rows RMS-normed by
    /// `norm` first), GEMV_SWIGLU (W is [gate; up]: n / 2 wide, silu(gate) * up)
    pub fn gemv(&self, x: *const f32, m: usize, k: usize, w: &Mat, bias: P, out: *mut f32, ldo: usize, flags: i32, norm: Option<&DevBuf>, eps: f32) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.gemv)(self.g(), x, m as i64, k as i64, w.w.ptr(), w.n as i64, bias.cast(), out, ldo as i64, flags,
                                          norm.map_or(std::ptr::null(), |b| b.fp() as *const f32), eps) }, "silo gemv")
    }

    /// Floats of scratch `attn` needs
    pub fn attn_scratch(&self, heads: usize, t: usize) -> usize {
        // SAFETY: arithmetic only.
        unsafe { (self.k.attn_scratch)(heads as i64, t as i64) as usize }
    }

    /// The one row's attention whole (gps.h): the qkv row, the position *pos on the device
    pub fn attn(&self, qkv: *mut f32, h: usize, hkv: usize, q_norm: &DevBuf, k_norm: &DevBuf, eps: f32, inv_freq: &DevBuf, pos: &DevBuf, kc: &DevBuf, vc: &DevBuf,
                t: usize, part: &DevBuf, out: *mut f32) -> Result<()> {
        // SAFETY: the buffers the caller names; the cache [hkv, t, 256] half, part attn_scratch floats.
        ffi::check(unsafe { (self.k.attn)(self.g(), qkv, h as i64, hkv as i64, q_norm.fp(), k_norm.fp(), eps, inv_freq.fp(), pos.ptr().cast(), kc.ptr(), vc.ptr(),
                                          t as i64, part.fp(), out) }, "silo attention")
    }

    pub fn pos_add(&self, pos: &DevBuf, n: i32) -> Result<()> {
        // SAFETY: one i32.
        ffi::check(unsafe { (self.k.pos_add)(self.g(), pos.ptr().cast(), n) }, "position")
    }

    /// The queue's work in `f` recorded as a graph (not run); the executable graph
    pub fn record(&self, f: &mut dyn FnMut() -> Result<()>) -> Result<*mut c_void> {
        let mut graph = std::ptr::null_mut();
        // SAFETY: the GPU's handle; an out-pointer to a local.
        ffi::check(unsafe { (self.k.graph_begin)(self.g(), &mut graph) }, "graph")?;
        let rec = f();
        let mut exec = std::ptr::null_mut();
        // SAFETY: the graph begun above (ended even when the recording failed).
        let end = ffi::check(unsafe { (self.k.graph_end)(self.g(), graph, &mut exec) }, "graph");
        rec.and(end)?;
        Ok(exec)
    }

    pub fn launch(&self, exec: *mut c_void) -> Result<()> {
        // SAFETY: an executable graph of this GPU's buffers.
        ffi::check(unsafe { (self.k.graph_launch)(self.g(), exec) }, "graph launch")
    }

    pub fn free(&self, exec: *mut c_void) {
        if !exec.is_null() {
            // SAFETY: an executable graph from `record`, not launched again.
            unsafe { (self.k.graph_free)(exec) }
        }
    }
}

fn elem(t: &StTensor) -> Result<usize> {
    match t.dtype.as_str() {
        "BF16" => Ok(2),
        "F32" => Ok(4),
        d => Err(Error(format!("{}: {d}, not bf16 or f32", t.name))),
    }
}
