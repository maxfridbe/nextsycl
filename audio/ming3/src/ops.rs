//! The engine's kernels (ffi.rs) as checked calls on device pointers, its half matrices (made from the checkpoint's
//! bf16 on the host) and the checkpoint's tensors by name.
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
use nextsycl_gguf::safetensors::SafeTensors;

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

/// The engine's kernels on one GPU
pub struct Ops {
    pub gpu: Arc<Gpu>,
    k: &'static ffi::Api,
    /// the model's silo (kernels/audio/ming3/silo), when there is one
    pub silo: Option<&'static crate::silo::Silo>,
}

impl Ops {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Ops> {
        Ok(Ops { gpu: gpu.clone(), k: ffi::api()?, silo: crate::silo::silo()? })
    }

    fn g(&self) -> *mut c_void {
        self.gpu.raw()
    }

    /// out[m] (+)= x[m] . W^T + bias, m <= 8, W half [n, k]; out rows `ldo` apart
    pub fn gemv(&self, x: *const f32, m: usize, k: usize, w: &DevBuf, n: usize, bias: P, out: *mut f32, ldo: usize, acc: bool) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.gemv)(self.g(), x, m as i64, k as i64, w.ptr(), n as i64, bias.cast(), out, ldo as i64, acc as i32) }, "gemv")
    }

    /// Causal attention over s query rows at positions p0.. against key / value rows: `khs` / `kps` the key head's and
    /// position's strides (floats), `window` the keys a query sees (0: all)
    pub fn attn(&self, q: *const f32, qs: usize, k: *const f32, v: *const f32, khs: usize, kps: usize, s: usize, hq: usize, hkv: usize, d: usize, p0: usize,
                window: usize, out: *mut f32) -> Result<()> {
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.attn)(self.g(), q, qs as i64, k, v, khs as i64, kps as i64, s as i64, hq as i64, hkv as i64, d as i64, p0 as i64,
                                          window as i64, out) }, "attention")
    }

    pub fn kv_store(&self, k: *const f32, v: *const f32, ks: usize, s: usize, hkv: usize, d: usize, t: usize, p0: usize, kc: &DevBuf, vc: &DevBuf) -> Result<()> {
        // SAFETY: as attn: caches [hkv, t, d] floats.
        ffi::check(unsafe { (self.k.kv_store)(self.g(), k, v, ks as i64, s as i64, hkv as i64, d as i64, t as i64, p0 as i64, kc.fp(), vc.fp()) }, "kv store")
    }

    pub fn istft_prep(&self, y: *const f32, t: usize, f: usize, x: *mut f32) -> Result<()> {
        // SAFETY: t x 2f floats each.
        ffi::check(unsafe { (self.k.istft_prep)(self.g(), y, t as i64, f as i64, x) }, "spectrum")
    }

    pub fn dit_rows(&self, yc: *const f32, yu: *const f32, hist: *const f32, x: *const f32, d: usize, out: *mut f32) -> Result<()> {
        // SAFETY: d floats each in, 6 d out.
        ffi::check(unsafe { (self.k.dit_rows)(self.g(), yc, yu, hist, x, d as i64, out) }, "flow rows")
    }

    pub fn agg_rows(&self, cls: *const f32, emb: *const f32, n: usize, d: usize, out: *mut f32) -> Result<()> {
        // SAFETY: cls d, emb n d, out 2 n d floats.
        ffi::check(unsafe { (self.k.agg_rows)(self.g(), cls, emb, n as i64, d as i64, out) }, "aggregator rows")
    }

    pub fn add_row(&self, a: *const f32, b: *const f32, n: usize, out: *mut f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.add_row)(self.g(), a, b, n as i64, out) }, "add")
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

    pub fn silu(&self, x: *mut f32, n: usize) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.silu)(self.g(), x, n as i64) }, "silu")
    }

    /// Rotate-half rotary positions from a frequency table: row r at p0 + r % s
    pub fn rope(&self, x: *mut f32, xs: usize, rows: usize, s: usize, h: usize, d: usize, inv_freq: &DevBuf, p0: usize) -> Result<()> {
        // SAFETY: rows of h x d floats xs apart; inv_freq d / 2 floats.
        ffi::check(unsafe { (self.k.rope)(self.g(), x, xs as i64, rows as i64, s as i64, h as i64, d as i64, inv_freq.fp(), p0 as i64) }, "rope")
    }

    /// Attention within b groups of s rows (none masked)
    pub fn local_attn(&self, q: *const f32, k: *const f32, v: *const f32, b: usize, s: usize, hq: usize, hkv: usize, d: usize, qs: usize, kvs: usize,
                      out: *mut f32) -> Result<()> {
        // SAFETY: the rows the caller names.
        ffi::check(unsafe { (self.k.local_attn)(self.g(), q, k, v, b as i64, s as i64, hq as i64, hkv as i64, d as i64, qs as i64, kvs as i64, out) },
                   "local attention")
    }
}

/// A matrix [n, k] on the GPU in half, with its bias (float32) when it has one
pub struct Lin {
    pub w: DevBuf,
    pub b: Option<DevBuf>,
    pub n: usize,
    pub k: usize,
    /// the matrix as per-row int8 (NS_MG3_INT8, the silo's product only): then `w` is a stub
    pub q: Option<(DevBuf, DevBuf)>,
}

impl Lin {
    /// From float32 values on the host: w [n, k] row-major, bias [n]
    pub fn from_host(ops: &Ops, w: &[f32], n: usize, k: usize, bias: Option<&[f32]>) -> Result<Lin> {
        if w.len() != n * k || bias.is_some_and(|b| b.len() != n) {
            return Err(Error(format!("a matrix of {n} x {k} from {} values", w.len())));
        }
        let f = DevBuf::from_f32(&ops.gpu, w)?;
        let h = DevBuf::new(&ops.gpu, n * k * 2)?;
        ops.to_half(f.fp(), h.ptr(), n * k)?;
        ops.gpu.sync()?;
        Ok(Lin { w: h, b: bias.map(|b| DevBuf::from_f32(&ops.gpu, b)).transpose()?, n, k, q: None })
    }

    /// The matrix as per-row int8 for the silo's matrix-engine product (scales max |w| / 127), the half copy dropped
    pub fn quantize(&mut self, ops: &Ops) -> Result<()> {
        let Some(k) = ops.silo else { return Err(Error("int8 weights need the model's silo".into())) };
        let q = DevBuf::new(&ops.gpu, self.n * self.k)?;
        let s = DevBuf::f32(&ops.gpu, self.n)?;
        // SAFETY: the half matrix [n, k], int8 [n, k] and n scales.
        ffi::check(unsafe { (k.quant8)(ops.gpu.raw(), self.w.ptr(), self.n as i64, self.k as i64, q.ptr(), s.fp()) }, "int8 quantize")?;
        ops.gpu.sync()?;
        self.w = DevBuf::new(&ops.gpu, 16)?;
        self.q = Some((q, s));
        Ok(())
    }

    /// out [m, n] (+)= x [m, k] . W^T + bias: a few rows by the engine's own product, more by oneDNN's half GEMM (x
    /// converted into `xh`, a half buffer of m * k; an accumulating one through `tmp`, m * n floats)
    pub fn apply(&self, ops: &Ops, nsd: &Nsd, x: *const f32, m: usize, xh: &DevBuf, tmp: &DevBuf, out: *mut f32, acc: bool) -> Result<()> {
        let bias = self.b.as_ref().map_or(nul(), |b| b.ptr());
        if m <= 8 {
            return ops.gemv(x, m, self.k, &self.w, self.n, bias, out, self.n, acc);
        }
        ops.to_half(x, xh.ptr(), m * self.k)?;
        if acc {
            nsd.linear(xh.ptr(), Dt::F16, m, self.k, self.w.ptr(), self.n, bias, tmp.ptr(), Dt::F32)?;
            ops.add(out, tmp.fp(), m * self.n)
        } else {
            nsd.linear(xh.ptr(), Dt::F16, m, self.k, self.w.ptr(), self.n, bias, out.cast(), Dt::F32)
        }
    }

    /// The same product by the engine's own kernel in groups of 8 rows (float32 sums over float32 inputs): for the language
    /// model's down projections, whose inputs reach 2e4 and sums 7e4 in layer 3 - past half precision (65,504)
    pub fn apply_wide(&self, ops: &Ops, x: *const f32, m: usize, out: *mut f32, acc: bool) -> Result<()> {
        let bias = self.b.as_ref().map_or(nul(), |b| b.ptr());
        // many rows (a prompt): the silo's tiled float32 product reads the matrix once a tile of rows, not once a group of 8
        if let (Some(k), true, true) = (ops.silo, m > 8, self.b.is_none() && self.k.is_multiple_of(32)) {
            // SAFETY: rows of x [m, k] and out [m, n], the half matrix [n, k].
            return ffi::check(unsafe { (k.gemm_f32)(ops.gpu.raw(), x, m as i64, self.k as i64, self.w.ptr(), self.n as i64, out, acc as i32) }, "wide product");
        }
        let mut r = 0;
        while r < m {
            let c = (m - r).min(8);
            // SAFETY: rows r..r + c of x [m, k] and out [m, n]
            let (xr, or) = unsafe { (x.add(r * self.k), out.add(r * self.n)) };
            ops.gemv(xr, c, self.k, &self.w, self.n, bias, or, self.n, acc)?;
            r += c;
        }
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        self.w.len + self.b.as_ref().map_or(0, |b| b.len) + self.q.as_ref().map_or(0, |(a, b)| a.len + b.len)
    }
}

/// A float32 matrix [n, k] with its bias, for the products that want float32 (the vocoder's inverse transform)
pub struct LinF32 {
    pub w: DevBuf,
    pub n: usize,
    pub k: usize,
}

impl LinF32 {
    pub fn from_host(ops: &Ops, w: &[f32], n: usize, k: usize) -> Result<LinF32> {
        Ok(LinF32 { w: DevBuf::from_f32(&ops.gpu, w)?, n, k })
    }

    pub fn apply(&self, nsd: &Nsd, x: *const f32, m: usize, out: *mut f32) -> Result<()> {
        nsd.linear(x.cast(), Dt::F32, m, self.k, self.w.ptr(), self.n, nul(), out.cast(), Dt::F32)
    }
}

/// The checkpoint's tensors by name
pub struct Weights {
    file: SafeTensors,
}

impl Weights {
    pub fn open(path: &Path) -> Result<Weights> {
        Ok(Weights { file: SafeTensors::open(path).map_err(|e| Error(e.0))? })
    }

    pub fn has(&self, name: &str) -> bool {
        self.file.tensor(name).is_some()
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        let t = self.file.tensor(name).ok_or_else(|| Error(format!("the checkpoint has no tensor {name}")))?;
        Ok(t.shape.iter().map(|d| *d as usize).collect())
    }

    /// A tensor as float32 on the host
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        self.file.tensor(name).ok_or_else(|| Error(format!("the checkpoint has no tensor {name}")))?;
        self.file.f32(name).map_err(|e| Error(e.0))
    }

    /// A tensor as float32 on the GPU
    pub fn dev_f32(&self, ops: &Ops, name: &str) -> Result<DevBuf> {
        DevBuf::from_f32(&ops.gpu, &self.f32(name)?)
    }

    /// Row `r` of a 2-D bf16 / f32 tensor as float32 on the host
    pub fn row(&self, name: &str, r: usize) -> Result<Vec<f32>> {
        let t = self.file.tensor(name).ok_or_else(|| Error(format!("the checkpoint has no tensor {name}")))?;
        let width: usize = t.shape.iter().skip(1).product::<u64>() as usize;
        let es = match t.dtype.as_str() {
            "BF16" => 2,
            "F32" => 4,
            d => return Err(Error(format!("{name}: {d}, not bf16 or f32"))),
        };
        let mut b = vec![0u8; width * es];
        self.file.read_into(t, (r * width * es) as u64, &mut b).map_err(|e| Error(e.0))?;
        Ok(if es == 2 {
            b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
        } else {
            b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        })
    }

    /// A matrix: `name`.weight [n, k] with `name`.bias when `bias`
    pub fn lin(&self, ops: &Ops, name: &str, bias: bool) -> Result<Lin> {
        let s = self.shape(&format!("{name}.weight"))?;
        let b = if bias { Some(self.f32(&format!("{name}.bias"))?) } else { None };
        Lin::from_host(ops, &self.f32(&format!("{name}.weight"))?, s[0], s[1..].iter().product(), b.as_deref())
    }

    /// Matrices stacked by rows into one (their widths alike; a bias each when `bias`)
    pub fn stacked(&self, ops: &Ops, names: &[&str], bias: bool) -> Result<Lin> {
        let mut w = Vec::new();
        let mut b = Vec::new();
        let mut n = 0;
        let mut k = 0;
        for name in names {
            let s = self.shape(&format!("{name}.weight"))?;
            let kk: usize = s[1..].iter().product();
            if k != 0 && kk != k {
                return Err(Error(format!("{name}: {kk} wide, the stack {k}")));
            }
            k = kk;
            n += s[0];
            w.extend(self.f32(&format!("{name}.weight"))?);
            if bias {
                b.extend(self.f32(&format!("{name}.bias"))?);
            }
        }
        Lin::from_host(ops, &w, n, k, bias.then_some(b.as_slice()))
    }
}
