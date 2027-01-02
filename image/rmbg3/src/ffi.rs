//! This engine's own kernels (`kernels/image/rmbg3/rm3.h`), bound from the image kernel library by name, and its silo's
//! (`kernels/image/rmbg3/silo/silo.h`, `dist/silo/libnextsycl-rmbg3.so`).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type M = *mut c_void;
type P = *const c_void;
type F = *const f32;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub norm: unsafe extern "C" fn(G, F, i64, i64, F, f32, F, F, i64, i64, M, i64) -> c_int,
    pub residual: unsafe extern "C" fn(G, F, *mut f32, i64, i64, F, f32, F, F, i64, i64, F, f32, F, F, M) -> c_int,
    pub qk_rope: unsafe extern "C" fn(G, M, i64, i64, i64, i64, i64, F, F, f32, F) -> c_int,
    pub swiglu: unsafe extern "C" fn(G, P, i64, i64, f32, M) -> c_int,
    pub ln_mod: unsafe extern "C" fn(G, F, i64, i64, f32, F, *mut f32) -> c_int,
    pub mods: unsafe extern "C" fn(G, F, i64, i64, F, F, i64, *mut f32) -> c_int,
    pub axpy: unsafe extern "C" fn(G, *mut f32, F, i64, f32) -> c_int,
    pub to_half: unsafe extern "C" fn(G, F, M, i64) -> c_int,
    pub to_float: unsafe extern "C" fn(G, P, *mut f32, i64) -> c_int,
    // the VAE's
    pub group_norm_scratch: unsafe extern "C" fn(i64) -> i64,
    pub group_norm: unsafe extern "C" fn(G, P, i64, i64, i64, f32, F, F, c_int, M, *mut f32) -> c_int,
    pub softmax_rows: unsafe extern "C" fn(G, F, i64, i64, f32, M) -> c_int,
    pub up2: unsafe extern "C" fn(G, P, i64, i64, i64, M) -> c_int,
    pub pad_br: unsafe extern "C" fn(G, P, i64, i64, i64, M) -> c_int,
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
                // SAFETY: the symbol is declared in rm3.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            norm: sym!("ns_image_rm3_norm"),
            residual: sym!("ns_image_rm3_residual"),
            qk_rope: sym!("ns_image_rm3_qk_rope"),
            swiglu: sym!("ns_image_rm3_swiglu"),
            ln_mod: sym!("ns_image_rm3_ln_mod"),
            mods: sym!("ns_image_rm3_mods"),
            axpy: sym!("ns_image_rm3_axpy"),
            to_half: sym!("ns_image_rm3_to_half"),
            to_float: sym!("ns_image_rm3_to_float"),
            group_norm_scratch: sym!("ns_image_rm3_group_norm_scratch"),
            group_norm: sym!("ns_image_rm3_group_norm"),
            softmax_rows: sym!("ns_image_rm3_softmax_rows"),
            up2: sym!("ns_image_rm3_up2"),
            pad_br: sym!("ns_image_rm3_pad_br"),
        })
    })
    .as_ref()
    .map_err(|e| nextsycl_core::Error(e.clone()))
}

/// The silo's name (`kernels/image/rmbg3/silo` -> `dist/silo/libnextsycl-rmbg3.so`)
pub const SILO: &str = "rmbg3";

/// The silo's passes (silo.h)
#[allow(clippy::type_complexity)]
pub struct Silo {
    pub supported: unsafe extern "C" fn(G, i64) -> c_int,
    pub norm: unsafe extern "C" fn(G, F, i64, i64, F, f32, F, F, i64, i64, *mut i8, *mut f32) -> c_int,
    pub residual: unsafe extern "C" fn(G, P, *mut f32, i64, i64, F, f32, F, F, i64, i64, F, f32, F, F, *mut i8, *mut f32) -> c_int,
    pub swiglu: unsafe extern "C" fn(G, P, i64, i64, *mut i8, *mut f32) -> c_int,
    pub rows: unsafe extern "C" fn(G, P, i64, i64, *mut i8, *mut f32) -> c_int,
    pub product: unsafe extern "C" fn(G, *const i8, F, i64, i64, *const i8, i64, F, M) -> c_int,
    pub causal: unsafe extern "C" fn(G, F, F, F, i64, i64, i64, i64, *mut f32) -> c_int,
    pub gn_supported: unsafe extern "C" fn(i64, i64) -> c_int,
    pub gn_scratch: unsafe extern "C" fn(i64) -> i64,
    pub group_norm: unsafe extern "C" fn(G, P, i64, i64, i64, f32, F, F, c_int, M, *mut f32) -> c_int,
}

// SAFETY: function pointers into a library that stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo, when built (None: NS_SILO=0, or no file - the engine's own kernels and the shared ones throughout)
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
            supported: sym!("ns_image_rmbg3_silo_supported"),
            norm: sym!("ns_image_rmbg3_silo_norm"),
            residual: sym!("ns_image_rmbg3_silo_residual"),
            swiglu: sym!("ns_image_rmbg3_silo_swiglu"),
            rows: sym!("ns_image_rmbg3_silo_rows"),
            product: sym!("ns_image_rmbg3_silo_product"),
            causal: sym!("ns_image_rmbg3_silo_causal"),
            gn_supported: sym!("ns_image_rmbg3_silo_gn_supported"),
            gn_scratch: sym!("ns_image_rmbg3_silo_gn_scratch"),
            group_norm: sym!("ns_image_rmbg3_silo_group_norm"),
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
