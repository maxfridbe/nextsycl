//! This engine's own kernels (`kernels/image/jeveration/jv.h`), bound from the image kernel library by name.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type M = *mut c_void;

pub struct Api {
    pub quick_gelu: unsafe extern "C" fn(G, *mut f32, i64) -> c_int,
    pub unpatch_conv: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *const f32, *mut u8, *mut f32) -> c_int,
    pub to_bf16: unsafe extern "C" fn(G, *const f32, M, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub swiglu: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, M, i64) -> c_int,
    pub qk_norm_rope: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32, i64, i64, i64, i64, *const f32, f32, i64, f32, i64) -> c_int,
    pub attn: unsafe extern "C" fn(G, *const f32, i64, *const f32, *const f32, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub gate_mul: unsafe extern "C" fn(G, *mut f32, *const f32, i64, i64, i64, i64) -> c_int,
    pub gdn_gates: unsafe extern "C" fn(G, *const f32, *mut f32, *const f32, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub expand: unsafe extern "C" fn(G, *const f32, i64, *mut f32, i64, i64, i64, i64) -> c_int,
    pub gdn_out: unsafe extern "C" fn(G, *const f32, *const f32, i64, *const f32, *mut f32, i64, i64, i64, f32) -> c_int,
    pub conv_silu: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, i64, c_int) -> c_int,
    pub l2_norm: unsafe extern "C" fn(G, *mut f32, i64, i64, f32) -> c_int,
    pub scan: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i64, i64) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

pub fn api() -> nextsycl_core::Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = nextsycl_core::api().map_err(|e| e.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel library (the image library, rebuilt: kernels/build.sh)", $name));
                }
                // SAFETY: the symbol is declared in jv.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            quick_gelu: sym!("ns_image_jv_quick_gelu"),
            unpatch_conv: sym!("ns_image_jv_unpatch_conv"),
            to_bf16: sym!("ns_image_jv_to_bf16"),
            add: sym!("ns_image_jv_add"),
            swiglu: sym!("ns_image_jv_swiglu"),
            qk_norm_rope: sym!("ns_image_jv_qk_norm_rope"),
            attn: sym!("ns_image_jv_attn"),
            gate_mul: sym!("ns_image_jv_gate_mul"),
            gdn_gates: sym!("ns_image_jv_gdn_gates"),
            expand: sym!("ns_image_jv_expand"),
            gdn_out: sym!("ns_image_jv_gdn_out"),
            conv_silu: sym!("ns_image_jv_conv_silu"),
            l2_norm: sym!("ns_image_jv_l2_norm"),
            scan: sym!("ns_image_jv_scan"),
        })
    })
    .as_ref()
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
