//! The image library's kernels this engine binds by name beyond the shared diffusion kernels (nsd): Z-Image's group
//! norm, softmax, 2x upsample and half <-> float (`kernels/image/zimage/zi.h`), for the VQ decoder. Shared kernels:
//! this engine only calls them.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type M = *mut c_void;
type P = *const c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub group_norm: unsafe extern "C" fn(G, P, i64, i64, i64, f32, *const f32, *const f32, c_int, M, *mut f32) -> c_int,
    pub softmax_rows: unsafe extern "C" fn(G, *const f32, i64, i64, f32, M) -> c_int,
    pub up2: unsafe extern "C" fn(G, P, i64, i64, i64, M) -> c_int,
    pub to_half: unsafe extern "C" fn(G, *const f32, M, i64) -> c_int,
    pub to_float: unsafe extern "C" fn(G, P, *mut f32, i64) -> c_int,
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
                // SAFETY: the symbol is declared in zi.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            group_norm: sym!("ns_image_zi_group_norm"),
            softmax_rows: sym!("ns_image_zi_softmax_rows"),
            up2: sym!("ns_image_zi_up2"),
            to_half: sym!("ns_image_zi_to_half"),
            to_float: sym!("ns_image_zi_to_float"),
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

/// The silo's name (`kernels/image/janus/silo` -> `dist/silo/libnextsycl-janus.so`)
pub const SILO: &str = "janus";

/// A pass's rows by conversation (silo.h: ns_image_janus_slots)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Slots {
    pub k: [*mut c_void; 8],
    pub v: [*mut c_void; 8],
    pub p0: [i32; 8],
    pub n: [i32; 8],
    pub r0: [i32; 8],
    pub count: i32,
}

impl Default for Slots {
    fn default() -> Slots {
        Slots { k: [std::ptr::null_mut(); 8], v: [std::ptr::null_mut(); 8], p0: [0; 8], n: [0; 8], r0: [0; 8], count: 0 }
    }
}

/// The silo's language-model ops (kernels/image/janus/silo/silo.h)
#[allow(clippy::type_complexity)]
pub struct Silo {
    pub supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub q8_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub quantize: unsafe extern "C" fn(G, *const f32, M, i64, i64) -> c_int,
    pub rms_q8: unsafe extern "C" fn(G, *const f32, *const f32, M, i64, i64, f32) -> c_int,
    pub swiglu_q8: unsafe extern "C" fn(G, *const f32, *const f32, i64, M, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, *mut f32, i64, i64, i64, c_int) -> c_int,
    pub rope_kv: unsafe extern "C" fn(G, *mut f32, i64, *const f32, i64, *const f32, i64, i64, i64, i64, i64, f32, *const Slots) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, i64, i64, *const Slots, *mut f32, *mut f32) -> c_int,
    pub profile_report: unsafe extern "C" fn(G, *mut f64) -> c_int,
}

// SAFETY: function pointers into a library that stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo, when built (None: NS_SILO=0, or no file - the language model then runs on nsd in half)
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
            supported: sym!("ns_image_janus_silo_supported"),
            q8_bytes: sym!("ns_image_janus_silo_q8_bytes"),
            quantize: sym!("ns_image_janus_silo_quantize"),
            rms_q8: sym!("ns_image_janus_silo_rms_q8"),
            swiglu_q8: sym!("ns_image_janus_silo_swiglu_q8"),
            mmvq: sym!("ns_image_janus_silo_mmvq"),
            rope_kv: sym!("ns_image_janus_silo_rope_kv"),
            attn_scratch: sym!("ns_image_janus_silo_attn_scratch"),
            attn: sym!("ns_image_janus_silo_attn"),
            profile_report: sym!("ns_image_janus_silo_profile_report"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}
