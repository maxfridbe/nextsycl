//! The engine's kernels (ffi.rs) and the shared diffusion kernels as checked calls on device pointers, and the checkpoint
//! files' tensors: read by name across the safetensors files, onto the GPU as half (a matrix, converted there) or
//! float32 (the norms, biases and the VAE's convolutions).
//!
//! The pointers are device memory the host never dereferences: the kernels read them on the GPU, so the calls are not
//! `unsafe` fns; what they rest on is the sizes the caller names.
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::ffi::c_void;
use std::path::PathBuf;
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

/// A half pointer `at` halves into a buffer
pub fn hp(b: &DevBuf, at: usize) -> *mut c_void {
    b.ptr().cast::<u8>().wrapping_add(at * 2).cast()
}

/// The engine's kernels on one GPU: its own, and the shared ones (`nsd`)
pub struct Ops {
    pub gpu: Arc<Gpu>,
    pub nsd: Nsd,
    /// the silo's kernels (None: the shared ones alone)
    pub silo: Option<&'static ffi::Silo>,
    k: &'static ffi::Api,
}

impl Ops {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Ops> {
        Ok(Ops { gpu: gpu.clone(), nsd: Nsd::new(gpu)?, silo: ffi::silo()?, k: ffi::api()? })
    }

    fn g(&self) -> M {
        self.gpu.raw()
    }

    pub fn to_half(&self, x: *const f32, out: M, n: usize) -> Result<()> {
        // SAFETY: n values each.
        ffi::check(unsafe { (self.k.to_half)(self.g(), x, out, n as i64) }, "to half")
    }

    pub fn bf16_to_half(&self, x: P, out: M, n: usize) -> Result<()> {
        // SAFETY: n values each.
        ffi::check(unsafe { (self.k.bf16_to_half)(self.g(), x.cast(), out, n as i64) }, "bf16 to half")
    }

    pub fn bf16_to_float(&self, x: P, out: *mut f32, n: usize) -> Result<()> {
        // SAFETY: n values each.
        ffi::check(unsafe { (self.k.bf16_to_float)(self.g(), x.cast(), out, n as i64) }, "bf16 to float")
    }

    pub fn add(&self, x: *mut f32, y: *const f32, n: usize) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.add)(self.g(), x, y, n as i64) }, "add")
    }

    /// out [c, r] = x [r, c] transposed
    pub fn transpose(&self, x: *const f32, r: usize, c: usize, out: *mut f32) -> Result<()> {
        // SAFETY: r x c floats each.
        ffi::check(unsafe { (self.k.transpose)(self.g(), x, r as i64, c as i64, out) }, "transpose")
    }

    /// A convolution on oneDNN: x [b, ci, l] -> out [b, co, lo], w [co, ci, k] (kept alive: its reordered copy is cached by
    /// its pointer), padded `pad_l` ahead and `pad_r` behind; lo = (l + pad_l + pad_r - dil (k - 1) - 1) / stride + 1
    pub fn conv(&self, x: *const f32, b: usize, ci: usize, l: usize, w: &DevBuf, co: usize, k: usize, bias: *const f32, stride: usize, dil: usize,
                pad_l: usize, pad_r: usize, out: *mut f32) -> Result<usize> {
        let lo = (l + pad_l + pad_r).saturating_sub(dil * (k - 1) + 1) / stride + 1;
        // SAFETY: the caller's buffers hold the sizes named.
        ffi::check(unsafe { (self.k.conv1d_lr)(self.g(), 0, x, b as i64, ci as i64, l as i64, w.fp(), co as i64, k as i64, bias, stride as i64, dil as i64,
                                               pad_l as i64, pad_r as i64, out, lo as i64) }, "conv1d")?;
        Ok(lo)
    }

    /// A transposed convolution (stride `stride`, w [ci, co, k]) with `pad_r` cut from its end: out [b, co, (l - 1) stride + k - pad_r]
    pub fn conv_up(&self, x: *const f32, b: usize, ci: usize, l: usize, w: &DevBuf, co: usize, k: usize, bias: *const f32, stride: usize, pad_r: usize,
                   out: *mut f32) -> Result<usize> {
        let lo = (l - 1) * stride + k - pad_r;
        // SAFETY: as conv.
        ffi::check(unsafe { (self.k.conv1d_lr)(self.g(), 1, x, b as i64, ci as i64, l as i64, w.fp(), co as i64, k as i64, bias, stride as i64, 1, 0,
                                               pad_r as i64, out, lo as i64) }, "conv_transpose1d")?;
        Ok(lo)
    }

    /// out[r] = LN(x[r]) * (1 + scale) + shift; out float32 or half
    pub fn adaln(&self, x: *const f32, m: usize, c: usize, shift: *const f32, scale: *const f32, eps: f32, out: M, half: bool) -> Result<()> {
        // SAFETY: x [m, c] floats, shift / scale c floats, out m * c values.
        ffi::check(unsafe { (self.k.adaln)(self.g(), x, m as i64, c as i64, shift, scale, eps, out, half as i32) }, "adaptive layer norm")
    }

    /// A grouped convolution along the rows of x [n, c], (Mish): out [n, c]
    pub fn gconv(&self, x: *const f32, n: usize, c: usize, groups: usize, k: usize, w: &DevBuf, bias: *const f32, mish: bool, out: *mut f32) -> Result<()> {
        // SAFETY: x and out [n, c], w [c, c / groups, k].
        ffi::check(unsafe { (self.k.gconv)(self.g(), x, n as i64, c as i64, groups as i64, k as i64, w.fp(), bias, mish as i32, out) }, "grouped convolution")
    }

    /// acc = (first ? 0 : acc) + w * LN(h) (h float32 or half)
    pub fn ln_acc(&self, h: P, half: bool, m: usize, c: usize, w: f32, eps: f32, acc: *mut f32, first: bool) -> Result<()> {
        // SAFETY: h and acc [m, c].
        ffi::check(unsafe { (self.k.ln_acc)(self.g(), h, half as i32, m as i64, c as i64, w, eps, acc, first as i32) }, "layer norm accumulate")
    }

    /// out [n / 2, c] = the mean of row pairs of x [n, c]
    pub fn pool2(&self, x: *const f32, n: usize, c: usize, out: *mut f32) -> Result<()> {
        // SAFETY: x [n, c], out [n / 2, c].
        ffi::check(unsafe { (self.k.pool2)(self.g(), x, n as i64, c as i64, out) }, "pool")
    }

    /// The decoder's anti-aliased SnakeBeta on x [b, c, l]
    pub fn aa_snake(&self, x: *const f32, b: usize, c: usize, l: usize, log_alpha: &DevBuf, log_beta: &DevBuf, up: &DevBuf, down: &DevBuf, out: *mut f32)
                    -> Result<()> {
        // SAFETY: x and out [b, c, l]; alpha, beta c floats; filters 12.
        ffi::check(unsafe { (self.k.aa_snake)(self.g(), x, b as i64, c as i64, l as i64, log_alpha.fp(), log_beta.fp(), up.fp(), down.fp(), out) }, "anti-aliased snake")
    }

    pub fn leaky(&self, x: *mut f32, n: usize, slope: f32) -> Result<()> {
        // SAFETY: n floats.
        ffi::check(unsafe { (self.k.leaky)(self.g(), x, n as i64, slope) }, "leaky relu")
    }

    /// acc += s * x
    pub fn axpy(&self, acc: *mut f32, x: *const f32, n: usize, s: f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.axpy)(self.g(), acc, x, n as i64, s) }, "axpy")
    }

    /// x [rows, c] += y [c] on every row
    pub fn add_row(&self, x: *mut f32, y: *const f32, rows: usize, c: usize) -> Result<()> {
        // SAFETY: x [rows, c], y c floats.
        ffi::check(unsafe { (self.k.add_row)(self.g(), x, y, rows as i64, c as i64) }, "add row")
    }

    /// Attention over `b` short sequences of `s` rows on the silo's kernel (half q, k, v `stride` halves a row, out [b s, h d]);
    /// false, nothing queued, when there is no silo or it does not take the shape (the caller uses the shared kernel)
    pub fn attn_short(&self, q: P, k: P, v: P, b: usize, s: usize, h: usize, d: usize, stride: usize, out: M) -> Result<bool> {
        let Some(sl) = self.silo else { return Ok(false) };
        // SAFETY: a pure check of two numbers.
        if unsafe { (sl.attn_short_supported)(s as i64, d as i64) } != 1 {
            return Ok(false);
        }
        // SAFETY: q, k, v [b s, stride] halves, out [b s, h d].
        ffi::check(unsafe { (sl.attn_short)(self.g(), q, k, v, b as i64, s as i64, h as i64, d as i64, stride as i64, out) }, "silo attention")?;
        Ok(true)
    }

    /// The positional convolution on the silo's kernel: the weights in its layout (`dit::gconv_layout`)
    pub fn gconv_silo(&self, x: *const f32, n: usize, c: usize, groups: usize, k: usize, wt: &DevBuf, bias: *const f32, mish: bool, out: *mut f32) -> Result<()> {
        let s = self.silo.ok_or_else(|| Error("no silo".into()))?;
        // SAFETY: x and out [n, c], wt [groups, k, c / groups, c / groups].
        ffi::check(unsafe { (s.gconv)(self.g(), x, n as i64, c as i64, groups as i64, k as i64, wt.fp(), bias, mish as i32, out) }, "silo grouped convolution")
    }

    /// Whether the silo's fused element-wise kernels take the flow's shapes (`gate_adaln` for `c` features, `qk_rope` for heads of
    /// `d`): false without the silo
    pub fn fuse_ok(&self, c: usize, h: usize, d: usize) -> bool {
        // SAFETY: pure checks of numbers.
        self.silo.is_some_and(|s| unsafe { (s.gate_adaln_supported)(c as i64) == 1 && (s.qk_rope_supported)(h as i64, d as i64) == 1 })
    }

    /// x [m, c] += other * gate (a gated residual add; `other` float32, or half), then out (half) = LN(x) (1 + scale) + shift, in
    /// one pass (the silo's); a null `shift` (and scale, out): only the add
    #[allow(clippy::too_many_arguments)]
    pub fn gate_adaln(&self, x: *mut f32, other: P, other_half: bool, gate: *const f32, m: usize, c: usize, shift: *const f32, scale: *const f32, eps: f32, out: M)
                      -> Result<()> {
        let s = self.silo.ok_or_else(|| Error("no silo".into()))?;
        // SAFETY: x [m, c] floats, other [m, c] floats or halves, gate / shift / scale c floats, out [m, c] halves.
        ffi::check(unsafe { (s.gate_adaln)(self.g(), x, other, other_half as i32, gate, m as i64, c as i64, shift, scale, eps, out) },
                   "silo gate add + adaptive layer norm")
    }

    /// q's and k's RMS norm and rotary rotation in place in a half qkv matrix: rows [0, m1) of stream 1 (position r % period1,
    /// weights `w1` = (q, k)), the next m2 rows of stream 2 (position r - m1, weights `w2`) - the silo's
    #[allow(clippy::too_many_arguments)]
    pub fn qk_rope(&self, qkv: M, m1: usize, period1: usize, m2: usize, heads: usize, stride: usize, w1: (&DevBuf, &DevBuf), w2: (&DevBuf, &DevBuf), eps: f32,
                   cs: &DevBuf) -> Result<()> {
        let s = self.silo.ok_or_else(|| Error("no silo".into()))?;
        // SAFETY: qkv [m1 + m2, stride] halves, the weights 64 floats each, cs [positions, 32, 2] floats.
        ffi::check(unsafe { (s.qk_rope)(self.g(), qkv, m1 as i64, period1 as i64, m2 as i64, heads as i64, stride as i64, w1.0.fp(), w1.1.fp(), w2.0.fp(), w2.1.fp(),
                                        eps, cs.fp()) }, "silo q k norm + rope")
    }

    /// w [n, k] float32 -> int8 rows q [n, k] with a scale a row (max |w| / 127): the silo's
    pub fn quant_rows(&self, w: *const f32, n: usize, k: usize, q: M, scale: *mut f32) -> Result<()> {
        let s = self.silo.ok_or_else(|| Error("int8 needs the silo (dist/silo/libnextsycl-auk.so)".into()))?;
        // SAFETY: w [n, k] floats, q n * k bytes, scale n floats.
        ffi::check(unsafe { (s.quant_rows)(self.g(), w, n as i64, k as i64, q, scale) }, "int8 rows")
    }

    /// out (half) = silu(x)
    pub fn silu_half(&self, x: *const f32, n: usize, out: M) -> Result<()> {
        // SAFETY: n floats in, n halves out.
        ffi::check(unsafe { (self.k.silu_half)(self.g(), x, n as i64, out) }, "silu")
    }

    /// out = silu(x) (float32; out may be x)
    pub fn silu_f32(&self, x: *const f32, n: usize, out: *mut f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.silu_f32)(self.g(), x, n as i64, out) }, "silu")
    }

    /// x += dt * (vc + cfg (vc - vu))
    pub fn euler(&self, x: *mut f32, vc: *const f32, vu: *const f32, n: usize, cfg: f32, dt: f32) -> Result<()> {
        // SAFETY: n floats each.
        ffi::check(unsafe { (self.k.euler)(self.g(), x, vc, vu, n as i64, cfg, dt) }, "euler step")
    }
}

/// ConvRot's group: 256 inputs
pub const GROUP: usize = 256;

/// A matrix [n, k] on the GPU in half (or int8 ConvRot), with its bias (float32) when it has one
pub struct Lin {
    pub w: DevBuf,
    pub b: Option<DevBuf>,
    pub n: usize,
    pub k: usize,
    /// int8 ConvRot: a scale a row; the rows were rotated by the normalized Hadamard matrix in groups of `GROUP` inputs
    /// and quantized, the activations are rotated and quantized the same way as they come (the card's int8 rate)
    pub scale: Option<DevBuf>,
}

impl Lin {
    pub fn bias(&self) -> P {
        self.b.as_ref().map_or(std::ptr::null(), |b| b.ptr().cast_const())
    }

    pub fn bytes(&self) -> usize {
        self.w.len + self.b.as_ref().map_or(0, |b| b.len) + self.scale.as_ref().map_or(0, |b| b.len)
    }

    /// out [m, n] (half or float32) = x [m, k] half . W^T + bias
    pub fn apply(&self, nsd: &Nsd, x: P, m: usize, out: M, out_dt: Dt) -> Result<()> {
        match &self.scale {
            None => nsd.linear(x, Dt::F16, m, self.k, self.w.ptr(), self.n, self.bias(), out, out_dt),
            Some(s) => nsd.int8_linear(x, Dt::F16, m, self.k, self.w.ptr(), self.n, s.ptr(), self.n, self.bias(), out, out_dt, GROUP),
        }
    }
}

/// The checkpoint's safetensors files, a tensor found by name across them
pub struct Shards {
    files: Vec<SafeTensors>,
}

impl Shards {
    pub fn open(paths: &[PathBuf]) -> Result<Shards> {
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
            Error(format!("{}: no tensor {name}", self.files[0].path.parent().map(|p| p.display().to_string()).unwrap_or_default()))
        })
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.find(name)?.1.shape.iter().map(|d| *d as usize).collect())
    }

    /// A tensor as float32 on the host
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (f, _) = self.find(name)?;
        f.f32(name).map_err(|e| Error(e.0))
    }

    /// Rows [r0, r1) of a bf16 / f32 tensor (rows of the rest of its dimensions) as float32 on the host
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
        DevBuf::from_f32(&ops.gpu, &self.f32(name)?)
    }

    /// The size of a matrix stacked from `parts` (tensor names, every one `k` wide): (n, k)
    fn dims(&self, parts: &[(&str, Option<&[usize]>)]) -> Result<(usize, usize)> {
        let mut k = 0;
        let mut n = 0;
        for (name, _) in parts {
            let s = self.shape(name)?;
            let kk: usize = s.iter().skip(1).product();
            if k != 0 && kk != k {
                return Err(Error(format!("{name}: {kk} wide, the matrix {k}")));
            }
            k = kk;
            n += s[0];
        }
        Ok((n, k))
    }

    /// A tensor's raw bytes with its rows reordered by `perm` (new row i = old row perm[i]): (bytes, rows, dtype)
    fn raw_rows(&self, name: &str, perm: Option<&[usize]>, k: usize) -> Result<(Vec<u8>, usize, String)> {
        let (f, t) = self.find(name)?;
        let rows = t.shape[0] as usize;
        let mut raw = f.read(t).map_err(|e| Error(e.0))?;
        let es = elem(t)?;
        if let Some(p) = perm {
            if p.len() != rows {
                return Err(Error(format!("{name}: a reordering of {} rows for {rows}", p.len())));
            }
            let src = raw.clone();
            for (i, o) in p.iter().enumerate() {
                raw[i * k * es..(i + 1) * k * es].copy_from_slice(&src[o * k * es..(o + 1) * k * es]);
            }
        }
        Ok((raw, rows, t.dtype.clone()))
    }

    /// A bias vector (the parts' biases stacked, each reordered by its permutation) as float32 on the GPU
    #[allow(clippy::type_complexity)]
    fn bias_buf(&self, gpu: &Arc<nextsycl_core::Gpu>, bias: Option<&[(&str, Option<&[usize]>)]>) -> Result<Option<DevBuf>> {
        let Some(bs) = bias else { return Ok(None) };
        let mut v = Vec::new();
        for (name, perm) in bs {
            let x = self.f32(name)?;
            match perm {
                Some(p) => v.extend(p.iter().map(|o| x[*o])),
                None => v.extend(x),
            }
        }
        Ok(Some(DevBuf::from_f32(gpu, &v)?))
    }

    /// A matrix on the GPU as half: the rows of `parts` (tensor names, every one `k` wide) stacked, each tensor's rows
    /// reordered by `perm` (new row i = old row perm[i]) when it names one. The file's own type is converted on the
    /// GPU (bf16 and float32 as they are; the reordering on the host)
    #[allow(clippy::type_complexity)]
    pub fn half_mat(&self, ops: &Ops, parts: &[(&str, Option<&[usize]>)], bias: Option<&[(&str, Option<&[usize]>)]>) -> Result<Lin> {
        let (n, k) = self.dims(parts)?;
        let gpu = &ops.gpu;
        let w = DevBuf::new(gpu, n * k * 2)?;
        let mut row = 0;
        for (name, perm) in parts {
            let (raw, rows, dtype) = self.raw_rows(name, *perm, k)?;
            let stage = DevBuf::new(gpu, raw.len())?;
            stage.write(0, &raw)?;
            let dst = hp(&w, row * k);
            match dtype.as_str() {
                "F32" => ops.to_half(stage.fp(), dst, rows * k)?,
                "BF16" => ops.bf16_to_half(stage.ptr(), dst, rows * k)?,
                "F16" => w.write(row * k * 2, &raw)?,
                d => return Err(Error(format!("{name}: {d}, not a float type"))),
            }
            gpu.sync()?;
            row += rows;
        }
        Ok(Lin { w, b: self.bias_buf(gpu, bias)?, n, k, scale: None })
    }

    /// The same matrix as int8 ConvRot: float32 on the GPU, rotated along its inputs by the normalized Hadamard matrix `had`
    /// [GROUP, GROUP] (W . H, a GEMM), quantized per row (a scale a row: the silo's `quant_rows`)
    #[allow(clippy::type_complexity)]
    pub fn int8_mat(&self, ops: &Ops, parts: &[(&str, Option<&[usize]>)], bias: Option<&[(&str, Option<&[usize]>)]>, had: &DevBuf) -> Result<Lin> {
        let (n, k) = self.dims(parts)?;
        if k % GROUP != 0 {
            return Err(Error(format!("{}: {k} inputs, not a multiple of {GROUP}", parts[0].0)));
        }
        let gpu = &ops.gpu;
        let f = DevBuf::f32(gpu, n * k)?;
        let mut row = 0;
        for (name, perm) in parts {
            let (raw, rows, dtype) = self.raw_rows(name, *perm, k)?;
            match dtype.as_str() {
                "F32" => f.write(row * k * 4, &raw)?,
                "BF16" => {
                    let stage = DevBuf::new(gpu, raw.len())?;
                    stage.write(0, &raw)?;
                    ops.bf16_to_float(stage.ptr(), fp(&f, row * k), rows * k)?;
                    gpu.sync()?;
                }
                d => return Err(Error(format!("{name}: {d}, not bf16 or float32"))),
            }
            row += rows;
        }
        let rot = DevBuf::f32(gpu, n * k)?;
        ops.nsd.linear(f.ptr(), Dt::F32, n * k / GROUP, GROUP, had.ptr(), GROUP, none(), rot.ptr(), Dt::F32)?;
        let w = DevBuf::new(gpu, n * k)?;
        let scale = DevBuf::f32(gpu, n)?;
        ops.quant_rows(rot.fp(), n, k, w.ptr(), scale.fp())?;
        gpu.sync()?;
        Ok(Lin { w, b: self.bias_buf(gpu, bias)?, n, k, scale: Some(scale) })
    }
}

fn elem(t: &StTensor) -> Result<usize> {
    match t.dtype.as_str() {
        "F32" => Ok(4),
        "BF16" | "F16" => Ok(2),
        d => Err(Error(format!("{}: {d}, not a float type", t.name))),
    }
}

/// The rows' order that turns a head's interleaved rotary pairs (2i, 2i + 1) into the halves the shared RoPE takes
/// (i, d / 2 + i): `perm[j]` for a head of `d` features
pub fn deinterleave(d: usize) -> Vec<usize> {
    (0..d).map(|j| if j < d / 2 { 2 * j } else { 2 * (j - d / 2) + 1 }).collect()
}

/// That order over `heads` heads
pub fn deinterleave_heads(heads: usize, d: usize) -> Vec<usize> {
    let one = deinterleave(d);
    (0..heads).flat_map(|h| one.iter().map(move |j| h * d + j)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_pairs_become_halves() {
        assert_eq!(deinterleave(8), vec![0, 2, 4, 6, 1, 3, 5, 7]);
        let p = deinterleave_heads(2, 4);
        assert_eq!(p, vec![0, 2, 1, 3, 4, 6, 5, 7]);
    }
}
