//! This engine's kernels on one GPU (`kernels/llm/glm5next`, `glm.h`): the checked wrappers the engine calls.

use std::ffi::c_void;
use std::sync::Arc;

use nextsycl_core::{Api, DevBuf, Error, Gpu, Result};

use crate::ffi;

/// The kernels on one GPU (`kernels/ns`, and the engines' own: `kernels/<kind>/<arch>`). Every buffer is float32 unless named otherwise; the
/// sizes each kernel reads are checked against the buffers before the call.
pub struct Ops {
    pub gpu: Arc<Gpu>,
    /// this engine's kernels (`kernels/llm/glm5next/glm.h`)
    k: &'static ffi::Api,
    /// its silo (`kernels/llm/glm5next/silo/silo.h`), when built: the REAP-50 files' types
    s: Option<&'static ffi::Silo>,
}

macro_rules! need {
    ($b:expr, $n:expr, $what:expr) => {
        if $b.floats() < ($n) as usize {
            return Err(Error(format!("{}: a buffer of {} floats where {} are needed", $what, $b.floats(), $n)));
        }
    };
}

/// the down type handed to the shared grouped kernels when only their phase 1 runs (any down type they take)
const STAND_IN_DOWN: i32 = 12;

/// NS_SILO_MOE_GU=1: the silo's grouped experts compute gate | up too (by default the shared kernels' do)
fn silo_gu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_SILO_MOE_GU").is_ok_and(|v| v == "1"))
}

/// a byte count rounded up to 256
pub(crate) fn align256(b: usize) -> usize {
    (b + 255) & !255
}

#[allow(clippy::too_many_arguments)] // the kernels' own arity
impl Ops {
    pub fn new(gpu: Arc<Gpu>) -> Result<Ops> {
        Ok(Ops { gpu, k: ffi::api()?, s: ffi::silo()? })
    }
    fn ok(&self, rc: i32, what: &str) -> Result<()> {
        ffi::check(rc, what)
    }
    fn raw(&self) -> *mut c_void {
        self.gpu.raw()
    }
    /// the shared library's ABI (copies, tickets, timers)
    fn a(&self) -> &'static Api {
        self.k.shared
    }

    /// `n` values of ggml type `ty` stored at bytes `[at, at + bytes)` of `src` (`bytes` = what n values of the type
    /// take) into the front of `dst` as float32.
    pub fn dequant(&self, ty: u32, src: &DevBuf, at: usize, bytes: usize, n: usize, dst: &DevBuf) -> Result<()> {
        need!(dst, n, "dequant");
        src.bounds(at, bytes)?;
        // the silo's types (the REAP-50 files': none of them the shared kernel's)
        // SAFETY: a capability query.
        if let Some(s) = self.s.filter(|s| unsafe { (s.dequant_supported)(ty as i32) } != 0) {
            // SAFETY: as below.
            let rc = unsafe { (s.dequant)(self.raw(), ty as i32, src.ptr().cast::<u8>().add(at).cast::<c_void>(), n, dst.fp()) };
            return self.ok(rc, "dequant (silo)");
        }
        // SAFETY: the byte range is inside src (checked) and holds n values of `ty` (the caller's `bytes`); dst
        // holds n floats (checked).
        let rc = unsafe { (self.k.dequant)(self.raw(), ty as i32, src.ptr().cast::<u8>().add(at).cast::<c_void>(), n, dst.fp()) };
        self.ok(rc, "dequant")
    }
    /// n values of a stored matrix (bytes [at, at + bytes) of src) expanded to fp16 into dst (2 bytes a value)
    /// whether the silo expands `ty` to half (the shared expander's types are the engine's F16_TYPES)
    /// whether the silo's decode product takes this type (NS_SILO_MMV=0: never - the shared mmvq instead, to compare)
    pub fn silo_mmv(&self, ty: u32) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: a capability query.
        *ON.get_or_init(|| std::env::var("NS_SILO_MMV").map_or(true, |v| v != "0")) && self.s.is_some_and(|s| unsafe { (s.mmv_supported)(ty as i32) } != 0)
    }
    /// y [ncols, n_out] (floats from `y.1`) = W . x [ncols, n_in] (floats from `x.1`) through the silo's decode product:
    /// W the stored blocks at bytes `w.1..w.1 + w_bytes` of `w.0`
    #[allow(clippy::too_many_arguments)]
    pub fn mmv_silo(&self, ty: u32, w: (&DevBuf, usize), w_bytes: usize, x: (&DevBuf, usize), y: (&DevBuf, usize), n_in: usize, n_out: usize, ncols: usize) -> Result<()> {
        let s = self.s.filter(|_| self.silo_mmv(ty)).ok_or_else(|| Error(format!("mmv: the silo does not take type {ty}")))?;
        w.0.bounds(w.1, w_bytes)?;
        need!(x.0, x.1 + n_in * ncols, "mmv x");
        need!(y.0, y.1 + n_out * ncols, "mmv y");
        // SAFETY: sizes checked (w_bytes is the caller's count of the matrix's stored bytes).
        let rc = unsafe {
            (s.mmv)(self.raw(), ty as i32, w.0.ptr().cast::<u8>().add(w.1).cast(), x.0.fp().add(x.1), y.0.fp().add(y.1), n_in as i64, n_out as i64, ncols as i64)
        };
        self.ok(rc, "mmv (silo)")
    }
    /// NS_KDA_FB_FUSE (default on; 0 off): a KDA layer's f_b and g_b (IQ4_NL) in one launch with their quantization (kda.cpp)
    pub fn kda_fb_fuse(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("NS_KDA_FB_FUSE").map_or(true, |v| v != "0"))
    }
    /// whether the silo's fused f_b + g_b takes this shape (the switch is checked by the caller: the harness runs it too)
    pub fn kda_fbgb_ok(&self, ty: u32, n_in: usize, n_out: usize, ncols: usize) -> bool {
        // SAFETY: a capability query.
        self.s.is_some_and(|s| unsafe { (s.kda_fbgb_supported)(ty as i32, n_in as i64, n_out as i64, ncols as i64) } != 0)
    }
    /// yf = Wf . xf, yg = Wg . xg (IQ4_NL [n_out, n_in]; x [ncols, n_in] float32) in one launch: equal bit for bit to
    /// quantize + mmvq of each
    pub fn kda_fbgb(&self, wf: &DevBuf, wg: &DevBuf, xf: &DevBuf, xg: &DevBuf, yf: &DevBuf, yg: &DevBuf, n_in: usize, n_out: usize, ncols: usize) -> Result<()> {
        let s = self.s.ok_or_else(|| Error("kda_fbgb: no silo".into()))?;
        let row_bytes = n_in / 32 * 18;
        wf.bounds(0, n_out * row_bytes)?;
        wg.bounds(0, n_out * row_bytes)?;
        need!(xf, n_in * ncols, "kda_fbgb xf");
        need!(xg, n_in * ncols, "kda_fbgb xg");
        need!(yf, n_out * ncols, "kda_fbgb yf");
        need!(yg, n_out * ncols, "kda_fbgb yg");
        // SAFETY: sizes checked (IQ4_NL: 18 bytes a block of 32).
        let rc = unsafe { (s.kda_fbgb)(self.raw(), wf.ptr(), wg.ptr(), xf.fp(), xg.fp(), yf.fp(), yg.fp(), n_in as i64, n_out as i64, ncols as i64) };
        self.ok(rc, "kda_fbgb (silo)")
    }
    /// NS_KDA_MULTI (default on; 0 off): a KDA layer's six input products in one launch (kda.cpp)
    pub fn kda_multi(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("NS_KDA_MULTI").map_or(true, |v| v != "0"))
    }
    /// whether the silo's table launch takes these matrices (type, rows)
    pub fn kda_inproj_ok(&self, mats: &[(u32, usize)], n_in: usize, ncols: usize) -> bool {
        let (ty, rows): (Vec<i32>, Vec<i64>) = mats.iter().map(|(t, r)| (*t as i32, *r as i64)).unzip();
        // SAFETY: a capability query over the two arrays.
        self.s.is_some_and(|s| unsafe { (s.kda_inproj_supported)(ty.as_ptr(), rows.as_ptr(), ty.len() as i32, n_in as i64, ncols as i64) } != 0)
    }
    /// The matrices (type, stored blocks, output y [ncols, rows], rows) on x [ncols, n_in] (float32) and `q` (its q8_1
    /// quantization, when a Q4_K one is among them) in one launch
    pub fn kda_inproj(&self, mats: &[(u32, &DevBuf, &DevBuf, usize)], x: &DevBuf, q: Option<&DevBuf>, n_in: usize, ncols: usize) -> Result<()> {
        let s = self.s.ok_or_else(|| Error("kda_inproj: no silo".into()))?;
        need!(x, n_in * ncols, "kda_inproj x");
        if let Some(q) = q {
            if q.len < self.q8_1_bytes(n_in, ncols) {
                return Err(Error("kda_inproj: the Q8_1 input is short".into()));
            }
        }
        let mut table = Vec::with_capacity(mats.len());
        for (ty, w, y, rows) in mats {
            need!(y, rows * ncols, "kda_inproj y");
            let bytes = match *ty {
                21 => rows * (n_in / 256) * 110,
                12 => rows * (n_in / 256) * 144,
                _ => return Err(Error(format!("kda_inproj: type {ty}"))),
            };
            w.bounds(0, bytes)?;
            table.push(ffi::SiloMat { ty: *ty as i32, w: w.ptr(), y: y.fp(), rows: *rows as i64 });
        }
        // SAFETY: sizes checked; the table is read during the call.
        let rc = unsafe { (s.kda_inproj)(self.raw(), table.as_ptr(), table.len() as i32, x.fp(), q.map_or(std::ptr::null(), |q| q.ptr().cast_const()), n_in as i64, ncols as i64) };
        self.ok(rc, "kda_inproj (silo)")
    }
    /// NS_GLM_MOE_FUSEQ=1: decode's expert gate | up with the SwiGLU's q8_1 quantization in one launch (kda.cpp)
    pub fn moe_fuseq(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("NS_GLM_MOE_FUSEQ").is_ok_and(|v| v == "1"))
    }
    pub fn silo_f16(&self, ty: u32) -> bool {
        // SAFETY: a capability query.
        self.s.is_some_and(|s| unsafe { (s.dequant_f16_supported)(ty as i32) } != 0)
    }
    pub fn dequant_f16(&self, ty: u32, src: &DevBuf, at: usize, bytes: usize, n: usize, dst: &DevBuf) -> Result<()> {
        src.bounds(at, bytes)?;
        dst.bounds(0, n * 2)?;
        // SAFETY: a capability query.
        if let Some(s) = self.s.filter(|s| unsafe { (s.dequant_f16_supported)(ty as i32) } != 0) {
            // SAFETY: both ranges checked.
            let rc = unsafe { (s.dequant_f16)(self.raw(), ty as i32, src.ptr().cast::<u8>().add(at).cast::<c_void>(), n as i64, dst.ptr().cast()) };
            return self.ok(rc, "dequant_f16 (silo)");
        }
        // SAFETY: both ranges checked.
        let rc = unsafe { (self.k.dequant_f16)(self.raw(), ty as i32, src.ptr().cast::<u8>().add(at).cast::<c_void>(), n as i64, dst.ptr().cast()) };
        self.ok(rc, "dequant_f16")
    }
    /// A ticket for everything submitted to this GPU's queue so far
    pub fn mark(&self) -> Result<i64> {
        let mut t = 0i64;
        // SAFETY: t is a valid out pointer.
        let rc = unsafe { (self.a().mark)(self.raw(), &mut t) };
        self.ok(rc, "mark")?;
        Ok(t)
    }
    /// n bytes of src (from src_at) into dst (from at) on the GPU's copy queue, beside its work, after ticket
    /// `after`: the copy's ticket
    pub fn stream_copy(&self, dst: &DevBuf, at: usize, src: &DevBuf, src_at: usize, n: usize, after: Option<i64>) -> Result<i64> {
        self.stream_copy_on(0, dst, at, src, src_at, n, &[after])
    }
    /// `stream_copy` on copy lane `lane` (0 or 1: the two run side by side - one PCIe direction each), after every
    /// ticket of `after`
    #[allow(clippy::too_many_arguments)]
    pub fn stream_copy_on(&self, lane: i32, dst: &DevBuf, at: usize, src: &DevBuf, src_at: usize, n: usize, after: &[Option<i64>]) -> Result<i64> {
        let deps: Vec<i64> = after.iter().flatten().copied().collect();
        dst.bounds(at, n)?;
        src.bounds(src_at, n)?;
        let mut t = 0i64;
        // SAFETY: both ranges in bounds (checked); t is a valid out pointer.
        let rc = unsafe {
            (self.a().stream_copy)(self.raw(), dst.ptr().cast::<u8>().add(at).cast(), src.ptr().cast::<u8>().add(src_at).cast(), n, deps.as_ptr(),
                                   deps.len() as i32, lane, &mut t)
        };
        self.ok(rc, "stream_copy")?;
        Ok(t)
    }
    /// A device timestamp after everything queued so far (NS_PROFILE=gpu queues keep them): its ticket
    pub fn stamp(&self) -> Result<i64> {
        let mut t = 0i64;
        // SAFETY: t is a valid out pointer.
        let rc = unsafe { (self.a().stamp)(self.raw(), &mut t) };
        self.ok(rc, "stamp")?;
        Ok(t)
    }
    /// Seconds between two stamps (waits for them)
    pub fn elapsed(&self, t0: i64, t1: i64) -> Result<f64> {
        let mut ns = 0f64;
        // SAFETY: ns is a valid out pointer.
        let rc = unsafe { (self.a().elapsed)(self.raw(), t0, t1, &mut ns) };
        self.ok(rc, "elapsed")?;
        Ok(ns * 1e-9)
    }
    /// The GPU's queue waits, on the device, for ticket `t` (a copy, or a mark)
    pub fn await_ticket(&self, t: i64) -> Result<()> {
        // SAFETY: plain call.
        let rc = unsafe { (self.a().await_)(self.raw(), t) };
        self.ok(rc, "await")
    }
    /// x [n] float32 -> y [n] fp16
    pub fn to_f16(&self, x: &DevBuf, y: &DevBuf, n: usize) -> Result<()> {
        need!(x, n, "to_f16 x");
        y.bounds(0, n * 2)?;
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.to_f16)(self.raw(), x.fp(), y.ptr().cast(), n as i64) };
        self.ok(rc, "to_f16")
    }
    /// y [t, n] (+)= x [t, k] . w [n, k]^T, fp16 x (from value `x.1`, rows `x.2` apart) and w (from value `w.1`),
    /// float32 y (from float `y.1`, rows `y.2` apart)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16(&self, t: usize, n: usize, k: usize, x: (&DevBuf, usize, usize), w: (&DevBuf, usize), y: (&DevBuf, usize, usize), acc: bool) -> Result<()> {
        if t == 0 || n == 0 {
            return Ok(());
        }
        x.0.bounds(x.1 * 2, ((t - 1) * x.2 + k) * 2)?;
        w.0.bounds(w.1 * 2, n * k * 2)?;
        need!(y.0, y.1 + (t - 1) * y.2 + n, "gemm_f16 y");
        // SAFETY: extents checked.
        let rc = unsafe {
            (self.k.gemm_f16)(self.raw(), t as i64, n as i64, k as i64, x.0.ptr().cast::<u16>().add(x.1), x.2 as i64, w.0.ptr().cast::<u16>().add(w.1),
                                y.0.fp().add(y.1), y.2 as i64, acc as i32)
        };
        self.ok(rc, "gemm_f16")
    }
    /// y [t, n] (+)= x [t, k] . w [n, k]^T, all contiguous
    pub fn gemm(&self, t: usize, n: usize, k: usize, x: &DevBuf, w: &DevBuf, y: &DevBuf, acc: bool) -> Result<()> {
        self.gemm_at(t, n, k, (x, 0, k), (w, 0), (y, 0, n), acc)
    }
    /// On slices: x from float `x.1` with rows `x.2` apart; w from float `w.1` ([n, k] contiguous); y from float
    /// `y.1` with rows `y.2` apart. Every slice's extent is checked against its buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_at(&self, t: usize, n: usize, k: usize, x: (&DevBuf, usize, usize), w: (&DevBuf, usize), y: (&DevBuf, usize, usize), acc: bool) -> Result<()> {
        if t == 0 || n == 0 {
            return Ok(());
        }
        need!(x.0, x.1 + (t - 1) * x.2 + k, "gemm x");
        need!(w.0, w.1 + n * k, "gemm w");
        need!(y.0, y.1 + (t - 1) * y.2 + n, "gemm y");
        if x.2 < k || y.2 < n {
            return Err(Error(format!("gemm: row strides {} / {} below the widths {k} / {n}", x.2, y.2)));
        }
        // SAFETY: device pointers of this GPU at offsets inside their buffers (extents checked above).
        let rc = unsafe {
            (self.k.gemm)(self.raw(), t as i64, n as i64, k as i64, x.0.fp().add(x.1), x.2 as i64, w.0.fp().add(w.1), y.0.fp().add(y.1),
                            y.2 as i64, acc as i32)
        };
        self.ok(rc, "gemm")
    }
    /// `batch` products on strided slices (in floats): x from x.1, rows x.2 apart, batch b at + b * x.3; w from w.1,
    /// [n, k] contiguous, batch b at + b * w.2; y as x.
    pub fn gemm_batch(&self, batch: usize, t: usize, n: usize, k: usize, x: (&DevBuf, usize, usize, usize), w: (&DevBuf, usize, usize),
                      y: (&DevBuf, usize, usize, usize), acc: bool) -> Result<()> {
        if batch == 0 || t == 0 || n == 0 {
            return Ok(());
        }
        let last = batch - 1;
        need!(x.0, x.1 + last * x.3 + (t - 1) * x.2 + k, "gemm_batch x");
        need!(w.0, w.1 + last * w.2 + n * k, "gemm_batch w");
        need!(y.0, y.1 + last * y.3 + (t - 1) * y.2 + n, "gemm_batch y");
        // SAFETY: every batch's extent checked above.
        let rc = unsafe {
            (self.k.gemm_batch)(self.raw(), batch as i64, t as i64, n as i64, k as i64, x.0.fp().add(x.1), x.2 as i64, x.3 as i64, w.0.fp().add(w.1),
                                  w.2 as i64, y.0.fp().add(y.1), y.2 as i64, y.3 as i64, acc as i32)
        };
        self.ok(rc, "gemm_batch")
    }
    /// m [t, 24] = fn [24, n] . rms(x [t, n]); `part` scratch of t * 32 * 25 floats
    pub fn hc_mix(&self, x: &DevBuf, fn_: &DevBuf, m: &DevBuf, part: &DevBuf, t: usize, n: usize, eps: f32) -> Result<()> {
        need!(x, t * n, "hc_mix x");
        need!(fn_, 24 * n, "hc_mix fn");
        need!(m, t * 24, "hc_mix m");
        need!(part, t * 32 * 25, "hc_mix scratch");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.hc_mix)(self.raw(), x.fp(), fn_.fp(), m.fp(), part.fp(), t as i64, n as i64, eps) };
        self.ok(rc, "hc_mix")
    }
    pub fn rms_norm(&self, x: &DevBuf, w: Option<&DevBuf>, y: &DevBuf, rows: usize, c: usize, eps: f32) -> Result<()> {
        need!(x, rows * c, "rms_norm x");
        need!(y, rows * c, "rms_norm y");
        if let Some(w) = w {
            need!(w, c, "rms_norm w");
        }
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.rms_norm)(self.raw(), x.fp(), w.map_or(std::ptr::null(), |w| w.fp()), y.fp(), rows as i64, c as i64, eps) };
        self.ok(rc, "rms_norm")
    }
    pub fn layer_norm(&self, x: &DevBuf, w: &DevBuf, b: &DevBuf, y: &DevBuf, rows: usize, c: usize, eps: f32) -> Result<()> {
        need!(x, rows * c, "layer_norm x");
        need!(y, rows * c, "layer_norm y");
        need!(w, c, "layer_norm w");
        need!(b, c, "layer_norm b");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.layer_norm)(self.raw(), x.fp(), w.fp(), b.fp(), y.fp(), rows as i64, c as i64, eps) };
        self.ok(rc, "layer_norm")
    }
    #[allow(clippy::too_many_arguments)]
    pub fn hc_pre(&self, m: &DevBuf, scale: &DevBuf, base: &DevBuf, x: &DevBuf, h: &DevBuf, post: &DevBuf, comb: &DevBuf, pre: &DevBuf, t: usize, c: usize,
                  eps: f32, iters: u32) -> Result<()> {
        need!(pre, t * 4, "hc_pre pre");
        need!(m, t * 24, "hc_pre m");
        need!(scale, 3, "hc_pre scale");
        need!(base, 24, "hc_pre base");
        need!(x, t * 4 * c, "hc_pre X");
        need!(h, t * c, "hc_pre h");
        need!(post, t * 4, "hc_pre post");
        need!(comb, t * 16, "hc_pre comb");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.hc_pre)(self.raw(), m.fp(), scale.fp(), base.fp(), x.fp(), h.fp(), post.fp(), comb.fp(), pre.fp(), t as i64, c as i64, eps, iters as i32) };
        self.ok(rc, "hc_pre")
    }
    /// Decode widths: hc_mix + hc_pre + rms_norm(h) * nw in one launch (fn [24, 4c] float32)
    #[allow(clippy::too_many_arguments)]
    pub fn hc_pre_fused(&self, x: &DevBuf, fn_: &DevBuf, scale: &DevBuf, base: &DevBuf, nw: &DevBuf, h: &DevBuf, post: &DevBuf, comb: &DevBuf,
                        pre: &DevBuf, normed: &DevBuf, part: &DevBuf, t: usize, c: usize, eps: f32, hc_eps: f32, iters: u32) -> Result<()> {
        need!(part, t * 32 * 25, "hc_pre_fused scratch");
        need!(x, t * 4 * c, "hc_pre_fused X");
        need!(fn_, 24 * 4 * c, "hc_pre_fused fn");
        need!(scale, 3, "hc_pre_fused scale");
        need!(base, 24, "hc_pre_fused base");
        need!(nw, c, "hc_pre_fused norm");
        need!(h, t * c, "hc_pre_fused h");
        need!(normed, t * c, "hc_pre_fused normed");
        need!(post, t * 4, "hc_pre_fused post");
        need!(comb, t * 16, "hc_pre_fused comb");
        need!(pre, t * 4, "hc_pre_fused pre");
        // SAFETY: sizes checked.
        let rc = unsafe {
            (self.k.hc_pre_fused)(self.raw(), x.fp(), fn_.fp(), scale.fp(), base.fp(), nw.fp(), h.fp(), post.fp(), comb.fp(), pre.fp(), normed.fp(),
                                    part.fp(), t as i64, c as i64, eps, hc_eps, iters as i32)
        };
        self.ok(rc, "hc_pre_fused")
    }
    pub fn hc_post(&self, y: &DevBuf, x: &DevBuf, post: &DevBuf, comb: &DevBuf, xo: &DevBuf, t: usize, c: usize) -> Result<()> {
        need!(y, t * c, "hc_post y");
        need!(x, t * 4 * c, "hc_post X");
        need!(xo, t * 4 * c, "hc_post Xo");
        need!(post, t * 4, "hc_post post");
        need!(comb, t * 16, "hc_post comb");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.hc_post)(self.raw(), y.fp(), x.fp(), post.fp(), comb.fp(), xo.fp(), t as i64, c as i64) };
        self.ok(rc, "hc_post")
    }
    pub fn hc_mean(&self, x: &DevBuf, y: &DevBuf, t: usize, c: usize) -> Result<()> {
        need!(x, t * 4 * c, "hc_mean X");
        need!(y, t * c, "hc_mean y");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.hc_mean)(self.raw(), x.fp(), y.fp(), t as i64, c as i64) };
        self.ok(rc, "hc_mean")
    }
    #[allow(clippy::too_many_arguments)]
    /// `snap`: the state after each row but the last, [t-1][k-1][d] (rolling back a rejected draft)
    pub fn conv_silu(&self, x: &DevBuf, state: &DevBuf, w: &DevBuf, out: &DevBuf, t: usize, d: usize, k: usize, snap: Option<&DevBuf>) -> Result<()> {
        need!(x, t * d, "conv x");
        need!(state, (k - 1) * d, "conv state");
        need!(w, d * k, "conv w");
        need!(out, t * d, "conv out");
        if let Some(s) = snap {
            need!(s, t.saturating_sub(1) * (k - 1) * d, "conv snapshots");
        }
        let sp = snap.map_or(std::ptr::null_mut(), |s| s.fp());
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.conv_silu)(self.raw(), x.fp(), state.fp(), w.fp(), out.fp(), t as i64, d as i64, k as i32, sp) };
        self.ok(rc, "conv_silu")
    }
    pub fn l2_norm(&self, x: &DevBuf, rows: usize, n: usize, eps: f32) -> Result<()> {
        need!(x, rows * n, "l2_norm");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.l2_norm)(self.raw(), x.fp(), rows as i64, n as i64, eps) };
        self.ok(rc, "l2_norm")
    }
    #[allow(clippy::too_many_arguments)]
    pub fn kda_gate(&self, g: &DevBuf, dt_bias: &DevBuf, a: &DevBuf, t: usize, h: usize, dh: usize, low: f32) -> Result<()> {
        need!(g, t * h * dh, "kda_gate g");
        need!(dt_bias, h * dh, "kda_gate dt_bias");
        need!(a, h, "kda_gate A");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.kda_gate)(self.raw(), g.fp(), dt_bias.fp(), a.fp(), t as i64, h as i64, dh as i64, low) };
        self.ok(rc, "kda_gate")
    }
    pub fn sigmoid(&self, x: &DevBuf, n: usize) -> Result<()> {
        need!(x, n, "sigmoid");
        // SAFETY: size checked.
        let rc = unsafe { (self.k.sigmoid)(self.raw(), x.fp(), n as i64) };
        self.ok(rc, "sigmoid")
    }
    /// in place: x = exp(x)
    pub fn exp(&self, x: &DevBuf, n: usize) -> Result<()> {
        need!(x, n, "exp");
        // SAFETY: size checked.
        let rc = unsafe { (self.k.exp)(self.raw(), x.fp(), n as i64) };
        self.ok(rc, "exp")
    }
    #[allow(clippy::too_many_arguments)]
    /// `snap`: the state after each row but the last, [t-1][h][d][d] (rolling back a rejected draft)
    pub fn kda_scan(&self, q: &DevBuf, k: &DevBuf, v: &DevBuf, g: &DevBuf, beta: &DevBuf, s: &DevBuf, o: &DevBuf, t: usize, h: usize, d: usize,
                    snap: Option<&DevBuf>) -> Result<()> {
        for (b, n, what) in [(q, t * h * d, "q"), (k, t * h * d, "k"), (v, t * h * d, "v"), (g, t * h * d, "g"), (beta, t * h, "beta"), (s, h * d * d, "S"), (o, t * h * d, "o")] {
            need!(b, n, format!("kda_scan {what}"));
        }
        if let Some(sn) = snap {
            need!(sn, t.saturating_sub(1) * h * d * d, "kda_scan snapshots");
        }
        let sp = snap.map_or(std::ptr::null_mut(), |s| s.fp());
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.kda_scan)(self.raw(), q.fp(), k.fp(), v.fp(), g.fp(), beta.fp(), s.fp(), o.fp(), t as i64, h as i64, d as i64, sp) };
        self.ok(rc, "kda_scan")
    }
    #[allow(clippy::too_many_arguments)]
    pub fn kda_out(&self, o: &DevBuf, g: &DevBuf, w: &DevBuf, y: &DevBuf, t: usize, h: usize, d: usize, eps: f32) -> Result<()> {
        need!(o, t * h * d, "kda_out o");
        need!(g, t * h * d, "kda_out g");
        need!(w, d, "kda_out w");
        need!(y, t * h * d, "kda_out y");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.kda_out)(self.raw(), o.fp(), g.fp(), w.fp(), y.fp(), t as i64, h as i64, d as i64, eps) };
        self.ok(rc, "kda_out")
    }
    /// out [t, f] (fp16) = swiglu of gu [t, 2f] (each row's gate, then its up), clamped like swiglu_clamp
    pub fn swiglu_gu_f16(&self, gu: &DevBuf, out: &DevBuf, t: usize, f: usize, limit: f32) -> Result<()> {
        need!(gu, t * 2 * f, "swiglu_gu gu");
        out.bounds(0, t * f * 2)?;
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.swiglu_gu_f16)(self.raw(), gu.fp(), out.ptr().cast(), t as i64, f as i64, limit) };
        self.ok(rc, "swiglu_gu_f16")
    }
    pub fn swiglu_clamp(&self, gate: &DevBuf, up: &DevBuf, out: &DevBuf, n: usize, limit: f32) -> Result<()> {
        need!(gate, n, "swiglu gate");
        need!(up, n, "swiglu up");
        need!(out, n, "swiglu out");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.swiglu_clamp)(self.raw(), gate.fp(), up.fp(), out.fp(), n as i64, limit) };
        self.ok(rc, "swiglu_clamp")
    }
    #[allow(clippy::too_many_arguments)]
    pub fn mla_attend(&self, qa: &DevBuf, c: &DevBuf, u: &DevBuf, t: usize, h: usize, l: usize, pos0: usize, scale: f32) -> Result<()> {
        need!(qa, t * h * l, "mla qa");
        need!(c, (pos0 + t) * l, "mla latents");
        need!(u, t * h * l, "mla u");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.mla_attend)(self.raw(), qa.fp(), c.fp(), u.fp(), t as i64, h as i64, l as i64, pos0 as i64, scale) };
        self.ok(rc, "mla_attend")
    }
    /// The pools tokens [pos0, pos0 + t) complete: pooled[j] from their members' ik / ig (`ring` [4][2d] holds the
    /// previous pass's last tokens), then the ring takes this pass's last tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_pool(&self, ring: &DevBuf, ik: &DevBuf, ig: &DevBuf, ape: &DevBuf, pooled: &DevBuf, pos0: usize, t: usize, d: usize) -> Result<()> {
        need!(ring, 8 * d, "idx_pool ring");
        need!(ik, t * d, "idx_pool ik");
        need!(ig, t * d, "idx_pool ig");
        need!(ape, 4 * d, "idx_pool ape");
        need!(pooled, (pos0 + t) / 4 * d, "idx_pool pooled");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.idx_pool)(self.raw(), ring.fp(), ik.fp(), ig.fp(), ape.fp(), pooled.fp(), pos0 as i64, t as i64, d as i64) };
        self.ok(rc, "idx_pool")
    }
    /// score[r][j0 + jj] for rows [t] and pools [j0, j0 + n) from S [t * h, n] and w [t, h]
    #[allow(clippy::too_many_arguments)]
    pub fn idx_score(&self, s: &DevBuf, w: &DevBuf, score: &DevBuf, t: usize, h: usize, j0: usize, n: usize, ld: usize, pos0: usize) -> Result<()> {
        need!(s, t * h * n, "idx_score S");
        need!(w, t * h, "idx_score w");
        need!(score, (t - 1) * ld + j0 + n, "idx_score score");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.idx_score)(self.raw(), s.fp(), w.fp(), score.fp(), t as i64, h as i64, j0 as i64, n as i64, ld as i64, pos0 as i64) };
        self.ok(rc, "idx_score")
    }
    /// Each row's MLA cells (idx [t][nc] int32, count n [t] int32) from a selection (None: every earlier cell)
    #[allow(clippy::too_many_arguments)]
    pub fn mla_cells(&self, sel: Option<(&DevBuf, &DevBuf)>, t: usize, k: usize, pos0: usize, idx: &DevBuf, n: &DevBuf, nc: usize) -> Result<()> {
        idx.bounds(0, t * nc * 4)?;
        n.bounds(0, t * 4)?;
        let (sp, cp) = match sel {
            Some((s, c)) => {
                s.bounds(0, t * k * 4)?;
                c.bounds(0, t * 4)?;
                (s.ptr() as *const i32, c.ptr() as *const i32)
            }
            None => (std::ptr::null(), std::ptr::null()),
        };
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.mla_cells)(self.raw(), sp, cp, t as i64, k as i64, pos0 as i64, idx.ptr().cast(), n.ptr().cast(), nc as i64) };
        self.ok(rc, "mla_cells")
    }
    /// softmax over each of r * h rows of nc scores, row r's heads over its first n[r] (scaled), the rest 0
    pub fn softmax_masked(&self, s: &DevBuf, r: usize, h: usize, nc: usize, n: &DevBuf, scale: f32) -> Result<()> {
        need!(s, r * h * nc, "softmax_masked S");
        n.bounds(0, r * 4)?;
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.softmax_masked)(self.raw(), s.fp(), r as i64, h as i64, nc as i64, n.ptr().cast(), scale) };
        self.ok(rc, "softmax_masked")
    }
    /// batch products y_b [t, n] = x_b [t, k] . w_b [k, n] (offsets and strides in floats)
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batch_nn(&self, batch: usize, t: usize, n: usize, k: usize, x: (&DevBuf, usize, usize, usize), w: (&DevBuf, usize, usize, usize),
                         y: (&DevBuf, usize, usize, usize)) -> Result<()> {
        if batch == 0 || t == 0 || n == 0 {
            return Ok(());
        }
        let last = batch - 1;
        need!(x.0, x.1 + last * x.3 + (t - 1) * x.2 + k, "gemm_batch_nn x");
        need!(w.0, w.1 + last * w.3 + (k - 1) * w.2 + n, "gemm_batch_nn w");
        need!(y.0, y.1 + last * y.3 + (t - 1) * y.2 + n, "gemm_batch_nn y");
        // SAFETY: every batch's extent checked above.
        let rc = unsafe {
            (self.k.gemm_batch_nn)(self.raw(), batch as i64, t as i64, n as i64, k as i64, x.0.fp().add(x.1), x.2 as i64, x.3 as i64, w.0.fp().add(w.1),
                                     w.2 as i64, w.3 as i64, y.0.fp().add(y.1), y.2 as i64, y.3 as i64, 0)
        };
        self.ok(rc, "gemm_batch_nn")
    }
    /// batch products in fp16, float32 out: y_b [t, n] = x_b [t, k] . (w_b^T with `trans_w`: w_b [n, k]; else w_b
    /// [k, n]). x and w (buffer, offset, row stride, batch stride) in halves; y in floats.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batch_h(&self, batch: usize, trans_w: bool, t: usize, n: usize, k: usize, x: (&DevBuf, usize, usize, usize),
                        w: (&DevBuf, usize, usize, usize), y: (&DevBuf, usize, usize, usize)) -> Result<()> {
        if batch == 0 || t == 0 || n == 0 {
            return Ok(());
        }
        let last = batch - 1;
        let (wr, wc) = if trans_w { (n, k) } else { (k, n) };
        x.0.bounds(0, (x.1 + last * x.3 + (t - 1) * x.2 + k) * 2)?;
        w.0.bounds(0, (w.1 + last * w.3 + (wr - 1) * w.2 + wc) * 2)?;
        need!(y.0, y.1 + last * y.3 + (t - 1) * y.2 + n, "gemm_batch_h y");
        // SAFETY: every batch's extent checked above.
        let rc = unsafe {
            (self.k.gemm_batch_h)(self.raw(), batch as i64, trans_w as i32, t as i64, n as i64, k as i64, x.0.ptr().cast::<u16>().add(x.1), x.2 as i64,
                                    x.3 as i64, w.0.ptr().cast::<u16>().add(w.1), w.2 as i64, w.3 as i64, y.0.fp().add(y.1), y.2 as i64, y.3 as i64, 0)
        };
        self.ok(rc, "gemm_batch_h")
    }
    /// An expert's gate | up for m tokens (x [m, k] fp16, m a multiple of 32): out [m, n] = x . w^T with w IQ2_XXS
    /// (n rows of k), decoded inside the matrix-engine GEMM
    pub fn moe_fused_gu(&self, x: &DevBuf, w: &DevBuf, w_at: usize, out: &DevBuf, m: usize, n: usize, k: usize) -> Result<()> {
        x.bounds(0, m * k * 2)?;
        w.bounds(w_at, n * k / 256 * 66)?;
        need!(out, m * n, "moe_fused_gu out");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.moe_fused_gu)(self.raw(), x.ptr().cast(), w.ptr().cast::<u8>().add(w_at).cast(), out.fp(), m as i64, n as i64, k as i64) };
        self.ok(rc, "moe_fused_gu")
    }
    /// The most rows `moe_fused_gu_esimd` takes on this GPU (0: none)
    pub fn moe_esimd_gu_max(&self) -> usize {
        // SAFETY: a live handle.
        let r = unsafe { (self.k.moe_esimd_gu_max)(self.raw()) };
        r.max(0) as usize
    }
    /// `moe_fused_gu` in ESIMD: m one of 32, 64, 128, 256
    pub fn moe_fused_gu_esimd(&self, x: &DevBuf, w: &DevBuf, w_at: usize, out: &DevBuf, m: usize, n: usize, k: usize) -> Result<()> {
        x.bounds(0, m * k * 2)?;
        w.bounds(w_at, n * k / 256 * 66)?;
        need!(out, m * n, "moe_fused_gu_esimd out");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.moe_fused_gu_esimd)(self.raw(), x.ptr().cast(), w.ptr().cast::<u8>().add(w_at).cast(), out.fp(), m as i64, n as i64, k as i64) };
        self.ok(rc, "moe_fused_gu_esimd")
    }
    /// An expert's down for m tokens (x [m, k] fp16, the activations): out [m, n] = x . w^T with w Q2_K (n rows of
    /// k), decoded inside the matrix-engine GEMM
    pub fn moe_fused_down(&self, x: &DevBuf, w: &DevBuf, w_at: usize, out: &DevBuf, m: usize, n: usize, k: usize) -> Result<()> {
        x.bounds(0, m * k * 2)?;
        w.bounds(w_at, n * k / 256 * 84)?;
        need!(out, m * n, "moe_fused_down out");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.moe_fused_down)(self.raw(), x.ptr().cast(), w.ptr().cast::<u8>().add(w_at).cast(), out.fp(), m as i64, n as i64, k as i64) };
        self.ok(rc, "moe_fused_down")
    }
    /// sel [t, k] (int32): the k highest of each score row [0, n), rows ld apart
    pub fn topk(&self, score: &DevBuf, sel: &DevBuf, t: usize, n: usize, ld: usize, k: usize) -> Result<()> {
        need!(score, (t - 1) * ld + n, "topk score");
        need!(sel, t * k, "topk sel");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.topk)(self.raw(), score.fp(), sel.ptr().cast(), t as i64, n as i64, ld as i64, k as i64) };
        self.ok(rc, "topk")
    }
    /// MLA over each row's selection (`sel` [t, k] pools, `cnt` [t]: < 0 = every earlier token); None: dense
    #[allow(clippy::too_many_arguments)]
    pub fn mla_attend_sel(&self, qa: &DevBuf, c: &DevBuf, u: &DevBuf, t: usize, h: usize, l: usize, pos0: usize, scale: f32,
                          sel: Option<(&DevBuf, &DevBuf)>, k: usize) -> Result<()> {
        need!(qa, t * h * l, "mla qa");
        c.bounds(0, (pos0 + t) * l * 2)?; // fp16 latents
        need!(u, t * h * l, "mla u");
        let (sp, cp) = match sel {
            Some((s, n)) => {
                need!(s, t * k, "mla sel");
                need!(n, t, "mla sel count");
                (s.ptr() as *const i32, n.ptr() as *const i32)
            }
            None => (std::ptr::null(), std::ptr::null()),
        };
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.mla_attend_sel)(self.raw(), qa.fp(), c.ptr().cast(), u.fp(), t as i64, h as i64, l as i64, pos0 as i64, scale, sp, cp, k as i64) };
        self.ok(rc, "mla_attend_sel")
    }
    /// y[idx[i]] += w[i] * src[i] (rows of c); idx and w on the device (`n` int32 / float32)
    pub fn scatter_add(&self, y: &DevBuf, src: &DevBuf, idx: &DevBuf, w: &DevBuf, n: usize, c: usize) -> Result<()> {
        need!(src, n * c, "scatter src");
        need!(idx, n, "scatter idx");
        need!(w, n, "scatter w");
        // SAFETY: sizes checked; the indices are the caller's (tokens of this batch, below y's rows).
        let rc = unsafe { (self.k.scatter_add)(self.raw(), y.fp(), src.fp(), idx.ptr().cast(), w.fp(), n as i64, c as i64) };
        self.ok(rc, "scatter_add")
    }
    /// out [n, c] fp16 = rows idx of src (float32)
    /// out[i] = src[idx[i]], rows of c fp16 values (the MLA cache's cells)
    pub fn gather_h(&self, src: &DevBuf, idx: &DevBuf, out: &DevBuf, n: usize, c: usize) -> Result<()> {
        idx.bounds(0, n * 4)?;
        out.bounds(0, n * c * 2)?;
        // SAFETY: idx and out sized (checked); the indices are cells below the position, inside src (mla_cells).
        let rc = unsafe { (self.k.gather_h)(self.raw(), src.ptr().cast(), idx.ptr().cast(), out.ptr().cast(), n as i64, c as i64) };
        self.ok(rc, "gather_h")
    }
    /// The latent cache in q8: bytes a row of `l` values ([l / 32 fp16 scales][l int8])
    pub fn q8_row_bytes(l: usize) -> usize {
        l / 32 * 2 + l
    }
    /// y (q8 rows) = x [n, l] float32
    pub fn to_q8row(&self, x: &DevBuf, y: &DevBuf, n: usize, l: usize) -> Result<()> {
        need!(x, n * l, "to_q8row x");
        y.bounds(0, n * Self::q8_row_bytes(l))?;
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.to_q8row)(self.raw(), x.fp(), y.ptr().cast(), n as i64, l as i64) };
        self.ok(rc, "to_q8row")
    }
    /// out [n, l] fp16 = the q8 rows idx of src, dequantized
    pub fn gather_q8_h(&self, src: &DevBuf, idx: &DevBuf, out: &DevBuf, n: usize, l: usize) -> Result<()> {
        idx.bounds(0, n * 4)?;
        out.bounds(0, n * l * 2)?;
        // SAFETY: idx and out sized (checked); the indices are cells below the position, inside src (mla_cells).
        let rc = unsafe { (self.k.gather_q8_h)(self.raw(), src.ptr().cast(), idx.ptr().cast(), out.ptr().cast(), n as i64, l as i64) };
        self.ok(rc, "gather_q8_h")
    }
    /// `mla_attend_sel` over a q8 latent cache (decode widths)
    #[allow(clippy::too_many_arguments)]
    pub fn mla_attend_sel_q8(&self, qa: &DevBuf, c: &DevBuf, u: &DevBuf, t: usize, h: usize, l: usize, pos0: usize, scale: f32,
                             sel: Option<(&DevBuf, &DevBuf)>, k: usize) -> Result<()> {
        need!(qa, t * h * l, "mla qa");
        c.bounds(0, (pos0 + t) * Self::q8_row_bytes(l))?;
        need!(u, t * h * l, "mla u");
        let (sp, cp) = match sel {
            Some((s, n)) => {
                need!(s, t * k, "mla sel");
                need!(n, t, "mla sel count");
                (s.ptr() as *const i32, n.ptr() as *const i32)
            }
            None => (std::ptr::null(), std::ptr::null()),
        };
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.mla_attend_sel_q8)(self.raw(), qa.fp(), c.ptr().cast(), u.fp(), t as i64, h as i64, l as i64, pos0 as i64, scale, sp, cp, k as i64) };
        self.ok(rc, "mla_attend_sel_q8")
    }
    /// the silo's TurboQuant kernels (tq.cpp), or why there are none
    pub fn tq(&self) -> Result<&'static ffi::SiloTq> {
        match self.s {
            None => Err(Error("NS_KV_QUANT: TurboQuant caches need the glm5next silo (dist/silo/libnextsycl-glm5next.so; NS_SILO=0 closes it)".into())),
            Some(s) => s.tq.as_ref().ok_or_else(|| Error(format!("NS_KV_QUANT: the silo {} has no TurboQuant kernels (rebuild it)", s.path.display()))),
        }
    }
    /// whether the silo's kernels take rows of `d` at `bits`, and its rows are the crate's
    pub fn tq_check(&self, d: usize, bits: u8) -> Result<()> {
        let t = self.tq()?;
        // SAFETY: capability queries, arithmetic only.
        let (ok, rb) = unsafe { ((t.supported)(d as i64, bits as i32), (t.row_bytes)(d as i64, bits as i32)) };
        if ok == 0 {
            return Err(Error(format!("NS_KV_QUANT: the silo takes no rows of {d} at {bits} bits")));
        }
        if rb as usize != nextsycl_kvquant::row_bytes(d, bits) {
            return Err(Error(format!("NS_KV_QUANT: the silo's rows of {d} at {bits} bits ({rb} bytes) are not nextsycl-kvquant's: rebuild the silo")));
        }
        Ok(())
    }
    /// x [n, d] float32 -> n TurboQuant rows of `bits` at the front of y
    pub fn tq_store(&self, bits: u8, x: &DevBuf, y: &DevBuf, n: usize, d: usize, tab: &DevBuf) -> Result<()> {
        need!(x, n * d, "tq_store x");
        y.bounds(0, n * nextsycl_kvquant::row_bytes(d, bits))?;
        need!(tab, nextsycl_kvquant::table_len(d, bits), "tq_store table");
        let t = self.tq()?;
        // SAFETY: sizes checked.
        let rc = unsafe { (t.store)(self.raw(), bits as i32, x.fp(), y.ptr(), n as i64, d as i64, tab.fp()) };
        self.ok(rc, "tq_store (silo)")
    }
    /// x [n, d] in place: each row as its TurboQuant row of `bits` reads back
    pub fn tq_roundtrip(&self, bits: u8, x: &DevBuf, n: usize, d: usize, tab: &DevBuf) -> Result<()> {
        need!(x, n * d, "tq_roundtrip x");
        need!(tab, nextsycl_kvquant::table_len(d, bits), "tq_roundtrip table");
        let t = self.tq()?;
        // SAFETY: sizes checked.
        let rc = unsafe { (t.roundtrip)(self.raw(), bits as i32, x.fp(), n as i64, d as i64, tab.fp()) };
        self.ok(rc, "tq_roundtrip (silo)")
    }
    /// x [n, d] in place: rotated by the table's signs (inverse: back)
    pub fn tq_rotate(&self, x: &DevBuf, n: usize, d: usize, tab: &DevBuf, inverse: bool) -> Result<()> {
        need!(x, n * d, "tq_rotate x");
        need!(tab, d, "tq_rotate table");
        let t = self.tq()?;
        // SAFETY: sizes checked.
        let rc = unsafe { (t.rotate)(self.raw(), x.fp(), n as i64, d as i64, tab.fp(), inverse as i32) };
        self.ok(rc, "tq_rotate (silo)")
    }
    /// out [n, d] fp16 (rotated) = the TurboQuant rows idx of src, decoded
    pub fn tq_gather_h(&self, bits: u8, src: &DevBuf, idx: &DevBuf, out: &DevBuf, n: usize, d: usize, tab: &DevBuf) -> Result<()> {
        idx.bounds(0, n * 4)?;
        out.bounds(0, n * d * 2)?;
        need!(tab, nextsycl_kvquant::table_len(d, bits), "tq_gather_h table");
        let t = self.tq()?;
        // SAFETY: idx and out sized (checked); the indices are cells below the position, inside src (mla_cells).
        let rc = unsafe { (t.gather_h)(self.raw(), bits as i32, src.ptr(), idx.ptr().cast(), out.ptr().cast(), n as i64, d as i64, tab.fp()) };
        self.ok(rc, "tq_gather_h (silo)")
    }
    /// `mla_attend_sel_q8` over TurboQuant latent rows: qa rotated already, u left rotated (decode widths)
    #[allow(clippy::too_many_arguments)]
    pub fn tq_attend(&self, bits: u8, qa: &DevBuf, c: &DevBuf, u: &DevBuf, t: usize, h: usize, l: usize, pos0: usize, scale: f32,
                     sel: Option<(&DevBuf, &DevBuf)>, k: usize, tab: &DevBuf) -> Result<()> {
        need!(qa, t * h * l, "mla qa");
        c.bounds(0, (pos0 + t) * nextsycl_kvquant::row_bytes(l, bits))?;
        need!(u, t * h * l, "mla u");
        need!(tab, nextsycl_kvquant::table_len(l, bits), "tq_attend table");
        let (sp, cp) = match sel {
            Some((s, n)) => {
                need!(s, t * k, "mla sel");
                need!(n, t, "mla sel count");
                (s.ptr() as *const i32, n.ptr() as *const i32)
            }
            None => (std::ptr::null(), std::ptr::null()),
        };
        let tq = self.tq()?;
        // SAFETY: sizes checked.
        let rc = unsafe {
            (tq.attend)(self.raw(), bits as i32, qa.fp(), c.ptr(), u.fp(), t as i64, h as i64, l as i64, pos0 as i64, scale, sp, cp, k as i64, tab.fp())
        };
        self.ok(rc, "tq_attend (silo)")
    }
    pub fn gather_f16(&self, src: &DevBuf, idx: &DevBuf, out: &DevBuf, n: usize, c: usize) -> Result<()> {
        idx.bounds(0, n * 4)?;
        out.bounds(0, n * c * 2)?;
        // SAFETY: sizes checked; indices are rows of src (the caller's).
        let rc = unsafe { (self.k.gather_f16)(self.raw(), src.fp(), idx.ptr().cast(), out.ptr().cast(), n as i64, c as i64) };
        self.ok(rc, "gather_f16")
    }
    pub fn gather(&self, src: &DevBuf, idx: &DevBuf, out: &DevBuf, n: usize, c: usize) -> Result<()> {
        need!(idx, n, "gather idx");
        need!(out, n * c, "gather out");
        // SAFETY: sizes checked; indices are rows of src (the caller's).
        let rc = unsafe { (self.k.gather)(self.raw(), src.fp(), idx.ptr().cast(), out.fp(), n as i64, c as i64) };
        self.ok(rc, "gather")
    }
    /// Bytes of Q8_1 for `ncols` columns of `n_in`.
    pub fn q8_1_bytes(&self, n_in: usize, ncols: usize) -> usize {
        // SAFETY: arithmetic only.
        unsafe { (self.k.q8_1_bytes)(n_in as i64, ncols as i64) }
    }
    pub fn mmvq_supported(&self, ty: u32) -> bool {
        // SAFETY: a capability query.
        unsafe { (self.k.mmvq_supported)(ty as i32) != 0 }
    }
    /// x [ncols, n_in] (floats from `x.1`) -> Q8_1 into `q`.
    pub fn quantize_q8_1(&self, x: (&DevBuf, usize), q: &DevBuf, n_in: usize, ncols: usize) -> Result<()> {
        need!(x.0, x.1 + n_in * ncols, "quantize x");
        if q.len < self.q8_1_bytes(n_in, ncols) {
            return Err(Error(format!("quantize: {} bytes for {} of Q8_1", q.len, self.q8_1_bytes(n_in, ncols))));
        }
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.quantize_q8_1)(self.raw(), x.0.fp().add(x.1), q.ptr(), n_in as i64, ncols as i64) };
        self.ok(rc, "quantize_q8_1")
    }
    /// y [ncols, n_out] (floats from `y.1`) = W . x: W the stored blocks at bytes `w.1..w.1 + w_bytes` of `w.0`.
    pub fn mmvq(&self, ty: u32, w: (&DevBuf, usize), w_bytes: usize, q: &DevBuf, y: (&DevBuf, usize), n_in: usize, n_out: usize, ncols: usize) -> Result<()> {
        w.0.bounds(w.1, w_bytes)?;
        if q.len < self.q8_1_bytes(n_in, ncols) {
            return Err(Error("mmvq: the Q8_1 input is short".into()));
        }
        need!(y.0, y.1 + n_out * ncols, "mmvq y");
        // SAFETY: sizes checked (w_bytes is the caller's count of the matrix's stored bytes).
        let rc = unsafe {
            (self.k.mmvq)(self.raw(), ty as i32, w.0.ptr().cast::<u8>().add(w.1).cast(), q.ptr(), y.0.fp().add(y.1), n_in as i64, n_out as i64, ncols as i64)
        };
        self.ok(rc, "mmvq")
    }
    /// y [t, c] += per token the weighted sum of its entries' rows: `ints` holds t_ptr [t + 1] then ent [entries]
    /// (int32), `w` [entries]
    pub fn moe_combine(&self, y: &DevBuf, rows: &DevBuf, ints: &DevBuf, w: &DevBuf, t: usize, entries: usize, c: usize) -> Result<()> {
        need!(y, t * c, "combine y");
        need!(rows, entries * c, "combine rows");
        need!(ints, t + 1 + entries, "combine index");
        need!(w, entries, "combine w");
        // SAFETY: sizes checked; the index values are the caller's (rows of `rows`, prefix sums within entries).
        let rc = unsafe {
            (self.k.moe_combine)(self.raw(), y.fp(), rows.fp(), ints.ptr().cast(), ints.ptr().cast::<i32>().add(t + 1), w.fp(), t as i64, c as i64)
        };
        self.ok(rc, "moe_combine")
    }
    /// whether the shared grouped kernels take the pair
    pub(crate) fn moe_shared(&self, gu: u32, down: u32, n_embd: usize, n_ff: usize) -> bool {
        // SAFETY: a capability query.
        unsafe { (self.k.moe_grouped_supported)(gu as i32, down as i32, n_embd as i64, n_ff as i64) != 0 }
    }
    /// the silo's grouped kernels, when they take a pair the shared ones do not
    /// (NS_SILO_MOE=0: not - such a layer's experts then take the per-expert products, a check of the silo's). The
    /// shared kernels must take the gate | up type with a stand-in down (their phase 1 runs it) unless the silo's
    /// own gate | up is asked for (NS_SILO_MOE_GU=1)
    fn moe_silo(&self, gu: u32, down: u32, n_embd: usize, n_ff: usize) -> Option<&'static ffi::Silo> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var("NS_SILO_MOE").map_or(true, |v| v != "0")) {
            return None;
        }
        let gu_ok = silo_gu() || self.moe_shared(gu, STAND_IN_DOWN as u32, n_embd, n_ff);
        // SAFETY: a capability query.
        self.s.filter(|s| gu_ok && !self.moe_shared(gu, down, n_embd, n_ff) && unsafe { (s.moe_supported)(gu as i32, down as i32, n_embd as i64, n_ff as i64) } != 0)
    }
    /// whether a layer's experts of these types run grouped (the shared kernels, else the silo's)
    pub fn moe_grouped_supported(&self, gu: u32, down: u32, n_embd: usize, n_ff: usize) -> bool {
        self.moe_shared(gu, down, n_embd, n_ff) || self.moe_silo(gu, down, n_embd, n_ff).is_some()
    }
    /// the grouped kernels' scratch for `entries` (the larger of the shared and the silo's)
    pub fn moe_scratch_bytes(&self, entries: usize, n_ff: usize) -> usize {
        // SAFETY: arithmetic only.
        let shared = unsafe { (self.k.moe_scratch_bytes)(entries as i64, n_ff as i64) };
        // SAFETY: arithmetic only.
        self.s.map_or(shared, |s| shared.max(unsafe { (s.moe_scratch_bytes)(entries as i64, n_ff as i64) }))
    }
    /// whether the silo's fused gate | up + SwiGLU + q8_1 takes this gate | up type
    pub fn moe_guq_ok(&self, gu: u32, n_embd: usize, n_ff: usize) -> bool {
        // SAFETY: a capability query.
        self.s.is_some_and(|s| unsafe { (s.moe_guq_supported)(gu as i32, n_embd as i64, n_ff as i64) } != 0)
    }
    /// The silo's fused phase 1 (kda.cpp) on `table` (moe_grouped's layout): gate | up of every entry, the clamped
    /// SwiGLU as float32 and q8_1 into `scratch` where the shared phase 1 leaves them (the harness runs it directly)
    pub fn moe_guq(&self, gu: u32, n_embd: usize, n_ff: usize, table: &DevBuf, groups: usize, entries: usize, xq: &DevBuf, scratch: &DevBuf, limit: f32) -> Result<()> {
        let s = self.s.ok_or_else(|| Error("moe_guq: no silo".into()))?;
        let ints = groups * 2 + (groups + 1) + 1 + 2 * entries;
        if table.len < ints * 4 || scratch.len < self.moe_scratch_bytes(entries, n_ff) {
            return Err(Error("moe_guq: the table or the scratch is short".into()));
        }
        let base = table.ptr().cast::<u8>();
        // SAFETY: the table's layout is moe_grouped's, sizes checked.
        let rc = unsafe {
            let ptrs = base.cast::<u64>();
            let i32s = base.add(groups * 8).cast::<i32>();
            let (gs, ng) = (i32s, i32s.add(groups + 1));
            let tok = ng.add(1 + entries);
            (s.moe_guq)(self.raw(), gu as i32, n_embd as i64, n_ff as i64, ptrs, gs, ng, tok, groups as i64, entries as i64, xq.ptr(), scratch.ptr(), limit)
        };
        self.ok(rc, "moe_guq (silo)")
    }
    /// A layer's experts in two launches. `table` holds, as u64: the groups' blob pointers [groups]; then as i32:
    /// grp_start [groups + 1], n_groups [1], ent_dst [entries], ent_tok [entries] (at the offsets returned by
    /// `moe_table`). `xq` the tokens' Q8_1, `out` [entries, n_embd] (unweighted rows).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_grouped(&self, gu: u32, down: u32, n_embd: usize, n_ff: usize, table: &DevBuf, groups: usize, entries: usize, xq: &DevBuf, scratch: &DevBuf,
                       out: &DevBuf, limit: f32, lanes: usize, phase: i32, decode: bool) -> Result<()> {
        let ints = groups * 2 + (groups + 1) + 1 + 2 * entries; // the u64 pointers as two i32 each, then the i32 tables
        if table.len < ints * 4 || scratch.len < self.moe_scratch_bytes(entries, n_ff) {
            return Err(Error("moe_grouped: the table or the scratch is short".into()));
        }
        need!(out, entries * n_embd, "moe_grouped out");
        let base = table.ptr().cast::<u8>();
        // SAFETY: the table's layout as written by the caller (above), sizes checked; the blob pointers are the
        // caller's (VRAM slots of this GPU holding the experts).
        let rc = unsafe {
            let ptrs = base.cast::<u64>();
            let i32s = base.add(groups * 8).cast::<i32>();
            let (gs, ng) = (i32s, i32s.add(groups + 1));
            let (dst, tok) = (ng.add(1), ng.add(1 + entries));
            match self.moe_silo(gu, down, n_embd, n_ff) {
                // the silo's whole (NS_SILO_MOE_GU=1; its lane count is its own: a row's sums in one order at every width)
                Some(s) if silo_gu() => (s.moe)(self.raw(), gu as i32, down as i32, n_embd as i64, n_ff as i64, ptrs, gs, ng, dst, tok, groups as i64,
                                                entries as i64, xq.ptr(), scratch.ptr(), out.fp(), limit, phase),
                // the shared kernels' gate | up and activation (phase 1; their down projection is never run, so any
                // down type they take stands in: Q4_K), then the silo's down from the q8_1 rows they leave in their
                // scratch (Strata's native_expert_grouped: three float32 arrays of entries x n_ff, 256-byte aligned,
                // then those rows)
                Some(s) => {
                    let mut rc = 0;
                    // decode (at most 8 entries a group): gate | up, the SwiGLU and its q8_1 in one launch (NS_GLM_MOE_FUSEQ)
                    let fused = decode && self.moe_fuseq() && self.moe_guq_ok(gu, n_embd, n_ff);
                    if phase != 2 && fused {
                        rc = (s.moe_guq)(self.raw(), gu as i32, n_embd as i64, n_ff as i64, ptrs, gs, ng, tok, groups as i64, entries as i64, xq.ptr(), scratch.ptr(), limit);
                    } else if phase != 2 {
                        rc = (self.k.moe_grouped)(self.raw(), gu as i32, STAND_IN_DOWN, n_embd as i64, n_ff as i64, ptrs, gs, ng, dst, tok, groups as i64,
                                                  entries as i64, xq.ptr(), scratch.ptr(), out.fp(), limit, lanes as i32, 1);
                    }
                    if rc == 0 && phase != 1 {
                        let hq = scratch.ptr().cast::<u8>().add(3 * align256(entries * n_ff * 4)).cast::<c_void>();
                        rc = (s.moe_down)(self.raw(), gu as i32, down as i32, n_embd as i64, n_ff as i64, ptrs, gs, ng, dst, groups as i64, entries as i64,
                                          hq, out.fp());
                    }
                    rc
                }
                None => (self.k.moe_grouped)(self.raw(), gu as i32, down as i32, n_embd as i64, n_ff as i64, ptrs, gs, ng, dst, tok, groups as i64,
                                             entries as i64, xq.ptr(), scratch.ptr(), out.fp(), limit, lanes as i32, phase),
            }
        };
        self.ok(rc, "moe_grouped")
    }
    pub fn add(&self, y: &DevBuf, x: &DevBuf, n: usize) -> Result<()> {
        need!(y, n, "add y");
        need!(x, n, "add x");
        // SAFETY: sizes checked.
        let rc = unsafe { (self.k.add)(self.raw(), y.fp(), x.fp(), n as i64) };
        self.ok(rc, "add")
    }
}


#[cfg(test)]
mod tests {
    #[test]
    fn align256_rounds_up() {
        assert_eq!(super::align256(0), 0);
        assert_eq!(super::align256(1), 256);
        assert_eq!(super::align256(256), 256);
        // one decode token's 8 entries of n_ff 2048 float32: 64 KiB, already aligned
        assert_eq!(super::align256(8 * 2048 * 4), 65536);
        assert_eq!(super::align256(3 * 2048 * 4 + 4), 24832);
    }
}
