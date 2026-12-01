//! This engine's own C ABI (`kernels/image/unlimitedocr/uocr.h`), bound from the image kernel library by name.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type F = *const f32;
type FM = *mut f32;

pub struct Api {
    pub to_half: unsafe extern "C" fn(G, F, *mut c_void, i64) -> c_int,
    pub quick_gelu: unsafe extern "C" fn(G, FM, i64) -> c_int,
    /// (img, B, H, W, P, out)
    pub patchify: unsafe extern "C" fn(G, F, i64, i64, i64, i64, FM) -> c_int,
    /// (x, B, H, W, C, stride, out)
    pub im2col3: unsafe extern "C" fn(G, F, i64, i64, i64, i64, i64, FM) -> c_int,
    /// (x, B, H, W, C, w, back, out)
    pub window: unsafe extern "C" fn(G, F, i64, i64, i64, i64, i64, c_int, FM) -> c_int,
    /// (qkv, B, Gh, Gw, heads, D, rh, rw, out)
    pub sam_attn: unsafe extern "C" fn(G, F, i64, i64, i64, i64, i64, F, F, FM) -> c_int,
    /// the same over a grid past 64 x 64 (online softmax)
    pub sam_attn_big: unsafe extern "C" fn(G, F, i64, i64, i64, i64, i64, F, F, FM) -> c_int,
    /// (Q5_0 blocks, n, half out)
    pub q5_0_half: unsafe extern "C" fn(G, *const c_void, i64, *mut c_void) -> c_int,
    /// (src, src stride, dst, dst stride, rows, cols)
    pub copy_rows: unsafe extern "C" fn(G, F, i64, FM, i64, i64, i64) -> c_int,
    /// (src, C, idx, n, out)
    pub gather: unsafe extern "C" fn(G, F, i64, *const i32, i64, FM) -> c_int,
    /// (dst, C, src, idx, w, n)
    pub scatter_add: unsafe extern "C" fn(G, FM, i64, F, *const i32, F, i64) -> c_int,
}

/// The table, bound once (an error when the library lacks a symbol: an older build)
pub fn api() -> nextsycl_core::Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = nextsycl_core::api().map_err(|e| e.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel library (rebuild it: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in uocr.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            to_half: sym!("ns_image_uocr_to_half"),
            quick_gelu: sym!("ns_image_uocr_quick_gelu"),
            patchify: sym!("ns_image_uocr_patchify"),
            im2col3: sym!("ns_image_uocr_im2col3"),
            window: sym!("ns_image_uocr_window"),
            sam_attn: sym!("ns_image_uocr_sam_attn"),
            sam_attn_big: sym!("ns_image_uocr_sam_attn_big"),
            q5_0_half: sym!("ns_image_uocr_q5_0_half"),
            copy_rows: sym!("ns_image_uocr_copy_rows"),
            gather: sym!("ns_image_uocr_gather"),
            scatter_add: sym!("ns_image_uocr_scatter_add"),
        })
    })
    .as_ref()
    .map_err(|e| nextsycl_core::Error(e.clone()))
}

/// The silo's name (`kernels/image/unlimitedocr/silo` -> `dist/silo/libnextsycl-unlimitedocr.so`)
pub const SILO: &str = "unlimitedocr";

/// The silo's writing step (silo.h): the router and experts of one token on the GPU, flash-decoding attention
pub struct Silo {
    /// (gpu, C, E, K, F, D): 1 when the silo runs a decoder of these sizes
    pub decode_supported: unsafe extern "C" fn(G, i64, i64, i64, i64, i64) -> c_int,
    /// (gpu, scores, E, K, ids, w)
    pub route: unsafe extern "C" fn(G, F, i64, i64, *mut i32, FM) -> c_int,
    /// (gpu, x half, w half, C, F, ids, n, out)
    pub moe_gate_up: unsafe extern "C" fn(G, *const c_void, *const c_void, i64, i64, *const i32, i64, FM) -> c_int,
    /// (gpu, gate_up, down half, C, F, ids, ws, n, x)
    pub moe_down: unsafe extern "C" fn(G, F, *const c_void, i64, i64, *const i32, F, i64, FM) -> c_int,
    /// (gpu, q, k, v, N, H, D, out)
    pub decode_attn: unsafe extern "C" fn(G, F, F, F, i64, i64, i64, FM) -> c_int,
    /// the same over a half cache: (gpu, q, k half, v half, N, H, D, out)
    pub decode_attn_half: unsafe extern "C" fn(G, F, *const c_void, *const c_void, i64, i64, i64, FM) -> c_int,
    /// rows of float32 into a half cache: (gpu, src, src stride, dst half, dst stride, rows, cols)
    pub kv_store: unsafe extern "C" fn(G, F, i64, *mut c_void, i64, i64, i64) -> c_int,
    /// (gpu, K): 1 when Q8_0 copies of rows of K run
    pub q8_supported: unsafe extern "C" fn(G, i64) -> c_int,
    /// (gpu, src half, rows, K, qs, d)
    pub quant_q8: unsafe extern "C" fn(G, *const c_void, i64, i64, *mut i8, *mut c_void) -> c_int,
    /// (gpu, x half, qs, d, R, K, ids, n, out)
    pub gemv_q8: unsafe extern "C" fn(G, *const c_void, *const i8, *const c_void, i64, i64, *const i32, i64, FM) -> c_int,
    /// (gpu, gate_up, qs, d, C, F, ids, ws, n, x)
    pub moe_down_q8: unsafe extern "C" fn(G, F, *const i8, *const c_void, i64, i64, *const i32, F, i64, FM) -> c_int,
    /// (gpu, B, Gh, Gw, heads, D): 1 when the silo's SAM attention runs these sizes
    pub sam_attn_supported: unsafe extern "C" fn(G, i64, i64, i64, i64, i64) -> c_int,
    /// uocr.h's sam_attn, tiled (the same arguments)
    pub sam_attn: unsafe extern "C" fn(G, F, i64, i64, i64, i64, i64, F, F, FM) -> c_int,
    /// (gpu, qkv, B, Gh, Gw, heads, D, rh, rw, rel)
    pub sam_rel: unsafe extern "C" fn(G, F, i64, i64, i64, i64, i64, F, F, FM) -> c_int,
    /// (gpu, s, M, N, rel, Gh, Gw, scale)
    pub sam_softmax_rows: unsafe extern "C" fn(G, FM, i64, i64, F, i64, i64, f32) -> c_int,
    /// (gpu, x, rows, cols, stride, out)
    pub transpose: unsafe extern "C" fn(G, F, i64, i64, i64, FM) -> c_int,
}

// SAFETY: function pointers into a library that stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo, when built (None: NS_SILO=0, or no file - the engine's own kernels and the host's routing throughout)
pub fn silo() -> nextsycl_core::Result<Option<&'static Silo>> {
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
            decode_supported: sym!("ns_image_unlimitedocr_silo_decode_supported"),
            route: sym!("ns_image_unlimitedocr_silo_route"),
            moe_gate_up: sym!("ns_image_unlimitedocr_silo_moe_gate_up"),
            moe_down: sym!("ns_image_unlimitedocr_silo_moe_down"),
            decode_attn: sym!("ns_image_unlimitedocr_silo_decode_attn"),
            decode_attn_half: sym!("ns_image_unlimitedocr_silo_decode_attn_half"),
            kv_store: sym!("ns_image_unlimitedocr_silo_kv_store"),
            q8_supported: sym!("ns_image_unlimitedocr_silo_q8_supported"),
            quant_q8: sym!("ns_image_unlimitedocr_silo_quant_q8"),
            gemv_q8: sym!("ns_image_unlimitedocr_silo_gemv_q8"),
            moe_down_q8: sym!("ns_image_unlimitedocr_silo_moe_down_q8"),
            sam_attn_supported: sym!("ns_image_unlimitedocr_silo_sam_attn_supported"),
            sam_attn: sym!("ns_image_unlimitedocr_silo_sam_attn"),
            sam_rel: sym!("ns_image_unlimitedocr_silo_sam_rel"),
            sam_softmax_rows: sym!("ns_image_unlimitedocr_silo_sam_softmax_rows"),
            transpose: sym!("ns_image_unlimitedocr_silo_transpose"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}

/// A call's return code as a result (the reason from the library)
pub fn check(rc: c_int, what: &str) -> nextsycl_core::Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let why = nextsycl_core::api().map(|a| a.error()).unwrap_or_default();
    Err(nextsycl_core::Error(format!("{what}: {why}")))
}
