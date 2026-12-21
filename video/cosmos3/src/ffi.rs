//! This engine's own kernels (`kernels/video/cosmos3/c3.h`), bound from the video kernel library by name, with checked
//! wrappers on device pointers (the sizes each names are the caller's to hold).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_int, c_void};
use std::sync::{Arc, OnceLock};

use nextsycl_core::{Error, Gpu, Result};

type G = *mut c_void;
pub type M = *mut c_void;
pub type P = *const c_void;

#[allow(clippy::type_complexity)]
struct Api {
    i8_rows_half: unsafe extern "C" fn(G, *const i8, *const f32, i64, i64, M) -> c_int,
    kv_expand: unsafe extern "C" fn(G, P, i64, i64, i64, i64, i64, M, i64) -> c_int,
    attn_causal: unsafe extern "C" fn(G, P, i64, P, P, i64, i64, i64, i64, M, i64) -> c_int,
    add_row: unsafe extern "C" fn(G, *mut f32, i64, i64, *const f32) -> c_int,
    to_half: unsafe extern "C" fn(G, *const f32, M, i64) -> c_int,
    to_float: unsafe extern "C" fn(G, P, *mut f32, i64) -> c_int,
    add_f32: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pad_stream: unsafe extern "C" fn(G, P, P, i64, i64, i64, i64, c_int, M) -> c_int,
    rms_channels: unsafe extern "C" fn(G, P, i64, i64, *const f32, c_int, M) -> c_int,
    up2: unsafe extern "C" fn(G, P, i64, i64, i64, i64, M) -> c_int,
    dupup_add: unsafe extern "C" fn(G, M, P, i64, i64, i64, i64, i64, i64, i64, i64) -> c_int,
    time_interleave: unsafe extern "C" fn(G, P, i64, i64, i64, M) -> c_int,
    unpatch_out: unsafe extern "C" fn(G, P, i64, i64, i64, *mut f32) -> c_int,
    patch_in: unsafe extern "C" fn(G, *const f32, i64, i64, i64, M) -> c_int,
    pad_rb: unsafe extern "C" fn(G, P, i64, i64, i64, i64, M) -> c_int,
    avgdown_add: unsafe extern "C" fn(G, M, P, i64, i64, i64, i64, i64, i64, i64) -> c_int,
    snake_beta: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *const f32, *mut f32) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = nextsycl_core::api().map_err(|e| e.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel library (the video library, rebuilt: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in c3.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            i8_rows_half: sym!("ns_video_c3_i8_rows_half"),
            kv_expand: sym!("ns_video_c3_kv_expand"),
            attn_causal: sym!("ns_video_c3_attn_causal"),
            add_row: sym!("ns_video_c3_add_row"),
            to_half: sym!("ns_video_c3_to_half"),
            to_float: sym!("ns_video_c3_to_float"),
            add_f32: sym!("ns_video_c3_add_f32"),
            pad_stream: sym!("ns_video_c3_pad_stream"),
            rms_channels: sym!("ns_video_c3_rms_channels"),
            up2: sym!("ns_video_c3_up2"),
            dupup_add: sym!("ns_video_c3_dupup_add"),
            time_interleave: sym!("ns_video_c3_time_interleave"),
            unpatch_out: sym!("ns_video_c3_unpatch_out"),
            patch_in: sym!("ns_video_c3_patch_in"),
            pad_rb: sym!("ns_video_c3_pad_rb"),
            avgdown_add: sym!("ns_video_c3_avgdown_add"),
            snake_beta: sym!("ns_video_c3_snake_beta"),
        })
    })
    .as_ref()
    .map_err(|e| Error(e.clone()))
}

/// The silo's name (`kernels/video/cosmos3/silo` -> `dist/silo/libnextsycl-cosmos3.so`)
pub const SILO: &str = "cosmos3";

type Conv1d = unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, i64, i64, *const f32, i64, i64, i64, *mut f32) -> c_int;

struct Silo {
    supported: unsafe extern "C" fn(G) -> c_int,
    linear_w8: unsafe extern "C" fn(G, P, i64, i64, *const i8, *const f32, i64, M, c_int) -> c_int,
    conv1d: Conv1d,
    deconv1d: Conv1d,
}

// SAFETY: function pointers into a library that stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

fn silo() -> Result<Option<&'static Silo>> {
    static S: OnceLock<std::result::Result<Option<Silo>, String>> = OnceLock::new();
    S.get_or_init(|| {
        let Some(lib) = nextsycl_core::silo(SILO).map_err(|e| e.0)? else { return Ok(None) };
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{}: no {} (rebuild it: ./build.sh kernels)", lib.path.display(), $name));
                }
                // SAFETY: the symbol is declared in silo.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(Silo {
            supported: sym!("ns_video_c3_silo_supported"),
            linear_w8: sym!("ns_video_c3_silo_linear_w8"),
            conv1d: sym!("ns_video_c3_silo_conv1d"),
            deconv1d: sym!("ns_video_c3_silo_deconv1d"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| Error(e.clone()))
}

fn check(rc: c_int, what: &str) -> Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let why = nextsycl_core::api().map(|a| a.error()).unwrap_or_default();
    Err(Error(format!("{what}: {why}")))
}

/// The kernels on one GPU
#[derive(Clone)]
pub struct K {
    pub gpu: Arc<Gpu>,
    k: &'static Api,
    silo: Option<&'static Silo>,
}

impl K {
    pub fn new(gpu: &Arc<Gpu>) -> Result<K> {
        // SAFETY: a capability check on the GPU's handle.
        let silo = silo()?.filter(|s| unsafe { (s.supported)(gpu.raw()) } == 1);
        Ok(K { gpu: gpu.clone(), k: api()?, silo })
    }

    /// Whether the silo's ops are used on this GPU
    pub fn has_silo(&self) -> bool {
        self.silo.is_some()
    }

    /// The weight-only int8 product (the silo's): out [m, n] (out_dt 0 float32, 1 half) = x half . (w int8 x scale)^T
    #[allow(clippy::too_many_arguments)]
    pub fn linear_w8(&self, x: P, m: usize, k: usize, w: P, scale: P, n: usize, out: M, out_f32: bool) -> Result<()> {
        let s = self.silo.ok_or_else(|| Error("the cosmos3 silo is not built (or NS_SILO=0): the weight-only int8 product needs it".into()))?;
        // SAFETY: x m x k halves, w n x k int8, scale n floats, out m x n.
        check(unsafe { (s.linear_w8)(self.g(), x, m as i64, k as i64, w as *const i8, scale as *const f32, n as i64, out, if out_f32 { 0 } else { 1 }) },
              "linear_w8 (silo)")
    }

    /// The silo's 1-D convolution (float32 [ci, l] -> [co, lo]), when the silo is there
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(&self, x: P, ci: usize, l: usize, w: P, co: usize, kk: usize, bias: P, stride: usize, dil: usize, pad: usize, out: M) -> Option<Result<()>> {
        let s = self.silo?;
        // SAFETY: the sizes are the caller's.
        Some(check(unsafe { (s.conv1d)(self.g(), x as *const f32, ci as i64, l as i64, w as *const f32, co as i64, kk as i64, bias as *const f32,
                                       stride as i64, dil as i64, pad as i64, out as *mut f32) }, "conv1d (silo)"))
    }

    /// The silo's transposed 1-D convolution (w [ci, co, k]), when the silo is there
    #[allow(clippy::too_many_arguments)]
    pub fn deconv1d(&self, x: P, ci: usize, l: usize, w: P, co: usize, kk: usize, bias: P, stride: usize, pad: usize, opad: usize, out: M) -> Option<Result<()>> {
        let s = self.silo?;
        // SAFETY: the sizes are the caller's.
        Some(check(unsafe { (s.deconv1d)(self.g(), x as *const f32, ci as i64, l as i64, w as *const f32, co as i64, kk as i64, bias as *const f32,
                                         stride as i64, pad as i64, opad as i64, out as *mut f32) }, "deconv1d (silo)"))
    }

    fn g(&self) -> G {
        self.gpu.raw()
    }

    /// out half [rows, cols] = int8 rows x their scales (rounded to bfloat16 first)
    pub fn i8_rows_half(&self, q: P, s: P, rows: usize, cols: usize, out: M) -> Result<()> {
        // SAFETY: q holds rows x cols int8, s rows float32, out rows x cols halves.
        check(unsafe { (self.k.i8_rows_half)(self.g(), q as *const i8, s as *const f32, rows as i64, cols as i64, out) }, "i8_rows_half")
    }

    /// dst [rows, hkv rep d] half (rows dst_rs apart) = src's hkv heads (rows src_rs apart), each repeated rep times
    #[allow(clippy::too_many_arguments)]
    pub fn kv_expand(&self, src: P, src_rs: usize, rows: usize, hkv: usize, rep: usize, d: usize, dst: M, dst_rs: usize) -> Result<()> {
        // SAFETY: the sizes are the caller's (src rows x src_rs, dst rows x dst_rs halves).
        check(unsafe { (self.k.kv_expand)(self.g(), src, src_rs as i64, rows as i64, hkv as i64, rep as i64, d as i64, dst, dst_rs as i64) }, "kv_expand")
    }

    /// causal GQA attention of l rows (heads of 128): q rows qs halves apart, k / v kvs apart, out rows o_rs apart
    #[allow(clippy::too_many_arguments)]
    pub fn attn_causal(&self, q: P, qs: usize, k: P, v: P, kvs: usize, l: usize, hq: usize, hkv: usize, out: M, o_rs: usize) -> Result<()> {
        // SAFETY: q l x qs, k / v l x kvs, out l x o_rs halves.
        check(unsafe { (self.k.attn_causal)(self.g(), q, qs as i64, k, v, kvs as i64, l as i64, hq as i64, hkv as i64, out, o_rs as i64) }, "attn_causal")
    }

    /// x [m, c] float32 += v [c] on every row
    pub fn add_row(&self, x: M, m: usize, c: usize, v: P) -> Result<()> {
        // SAFETY: x holds m x c floats, v c.
        check(unsafe { (self.k.add_row)(self.g(), x as *mut f32, m as i64, c as i64, v as *const f32) }, "add_row")
    }

    pub fn to_half(&self, x: P, out: M, n: usize) -> Result<()> {
        // SAFETY: n values each.
        check(unsafe { (self.k.to_half)(self.g(), x as *const f32, out, n as i64) }, "to_half")
    }

    pub fn to_float(&self, x: P, out: M, n: usize) -> Result<()> {
        // SAFETY: n values each.
        check(unsafe { (self.k.to_float)(self.g(), x, out as *mut f32, n as i64) }, "to_float")
    }

    pub fn add_f32(&self, x: M, y: P, n: usize) -> Result<()> {
        // SAFETY: n floats each.
        check(unsafe { (self.k.add_f32)(self.g(), x as *mut f32, y as *const f32, n as i64) }, "add_f32")
    }

    /// out [t + 2, h + 2 sp, w + 2 sp, c] = prev's two frames (or zeros: prev null) then x, sp zero pixels around
    #[allow(clippy::too_many_arguments)]
    pub fn pad_stream(&self, prev: P, x: P, t: usize, h: usize, w: usize, c: usize, sp: usize, out: M) -> Result<()> {
        // SAFETY: prev 2 x h x w x c (or null), x t x h x w x c, out as named.
        check(unsafe { (self.k.pad_stream)(self.g(), prev, x, t as i64, h as i64, w as i64, c as i64, sp as c_int, out) }, "pad_stream")
    }

    pub fn rms_channels(&self, x: P, n: usize, c: usize, gamma: P, silu: bool, out: M) -> Result<()> {
        // SAFETY: x and out n x c halves, gamma c floats.
        check(unsafe { (self.k.rms_channels)(self.g(), x, n as i64, c as i64, gamma as *const f32, silu as c_int, out) }, "rms_channels")
    }

    pub fn up2(&self, x: P, n: usize, h: usize, w: usize, c: usize, out: M) -> Result<()> {
        // SAFETY: x n x h x w x c, out n x 2h x 2w x c halves.
        check(unsafe { (self.k.up2)(self.g(), x, n as i64, h as i64, w as i64, c as i64, out) }, "up2")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dupup_add(&self, out: M, x: P, t: usize, h: usize, w: usize, ci: usize, co: usize, ft: usize, fs: usize, skip: usize) -> Result<()> {
        // SAFETY: x t x h x w x ci, out (t ft - skip) x h fs x w fs x co halves.
        check(unsafe { (self.k.dupup_add)(self.g(), out, x, t as i64, h as i64, w as i64, ci as i64, co as i64, ft as i64, fs as i64, skip as i64) }, "dupup_add")
    }

    pub fn time_interleave(&self, x: P, t: usize, p: usize, c: usize, out: M) -> Result<()> {
        // SAFETY: x t x p x 2c, out 2t x p x c halves.
        check(unsafe { (self.k.time_interleave)(self.g(), x, t as i64, p as i64, c as i64, out) }, "time_interleave")
    }

    pub fn unpatch_out(&self, x: P, f: usize, h: usize, w: usize, out: M) -> Result<()> {
        // SAFETY: x f x h x w x 12 halves, out 3 x f x 2h x 2w floats.
        check(unsafe { (self.k.unpatch_out)(self.g(), x, f as i64, h as i64, w as i64, out as *mut f32) }, "unpatch_out")
    }

    /// planar float32 frames [3, f, h, w] -> half [f, h/2, w/2, 12] (patch 2)
    pub fn patch_in(&self, x: P, f: usize, h: usize, w: usize, out: M) -> Result<()> {
        // SAFETY: x 3 x f x h x w floats, out f x h/2 x w/2 x 12 halves.
        check(unsafe { (self.k.patch_in)(self.g(), x as *const f32, f as i64, h as i64, w as i64, out) }, "patch_in")
    }

    /// out [n, h + 1, w + 1, c] = x zero-padded below and right
    pub fn pad_rb(&self, x: P, n: usize, h: usize, w: usize, c: usize, out: M) -> Result<()> {
        // SAFETY: x n x h x w x c, out n x (h + 1) x (w + 1) x c halves.
        check(unsafe { (self.k.pad_rb)(self.g(), x, n as i64, h as i64, w as i64, c as i64, out) }, "pad_rb")
    }

    /// AvgDown3D's shortcut added to out
    #[allow(clippy::too_many_arguments)]
    pub fn avgdown_add(&self, out: M, x: P, t: usize, h: usize, w: usize, ci: usize, co: usize, ft: usize, fs: usize) -> Result<()> {
        // SAFETY: x t x h x w x ci, out ((t + pad) / ft) x h/fs x w/fs x co halves.
        check(unsafe { (self.k.avgdown_add)(self.g(), out, x, t as i64, h as i64, w as i64, ci as i64, co as i64, ft as i64, fs as i64) }, "avgdown_add")
    }

    pub fn snake_beta(&self, x: P, c: usize, l: usize, alpha: P, inv_beta: P, out: M) -> Result<()> {
        // SAFETY: x and out c x l floats, alpha and inv_beta c.
        check(unsafe { (self.k.snake_beta)(self.g(), x as *const f32, c as i64, l as i64, alpha as *const f32, inv_beta as *const f32, out as *mut f32) },
              "snake_beta")
    }
}
