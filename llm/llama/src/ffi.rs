//! The kernels this engine runs, bound from the language kind's kernel library by name: its own
//! (`kernels/llm/llama/llama.h`: rotary embedding, the cache store, attention, SwiGLU) and the generic ones of the
//! glm5next engine's (`kernels/llm/glm5next/glm.h`: the products from the stored blocks, the expansion to half, the RMS
//! norm, the add).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    // glm.h
    pub dequant: unsafe extern "C" fn(G, c_int, P, usize, *mut f32) -> c_int,
    pub rms_norm: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub quantize_q8_1: unsafe extern "C" fn(G, *const f32, M, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, *mut f32, i64, i64, i64) -> c_int,
    pub to_f16: unsafe extern "C" fn(G, *const f32, *mut u16, i64) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(G, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    // llama.h
    pub rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, f32) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, i64, *mut u16, *mut u16) -> c_int,
    pub attn: unsafe extern "C" fn(G, *const f32, i64, *const u16, *const u16, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub swiglu: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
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
                    return Err(format!("{} is not in the kernel library (rebuild it: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in glm.h / llama.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            dequant: sym!("ns_dequant"),
            rms_norm: sym!("ns_rms_norm"),
            add: sym!("ns_add"),
            q8_1_bytes: sym!("ns_q8_1_bytes"),
            mmvq_supported: sym!("ns_mmvq_supported"),
            quantize_q8_1: sym!("ns_quantize_q8_1"),
            mmvq: sym!("ns_mmvq"),
            to_f16: sym!("ns_to_f16"),
            gemm_f16: sym!("ns_gemm_f16"),
            rope: sym!("ns_llm_llama_rope"),
            kv_store: sym!("ns_llm_llama_kv_store"),
            attn: sym!("ns_llm_llama_attn"),
            swiglu: sym!("ns_llm_llama_swiglu"),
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

/// The silo's name (`kernels/llm/llama/silo` -> `dist/silo/libnextsycl-llama.so`)
pub const SILO: &str = "llama";

/// A pass's rows by conversation (silo.h: ns_llm_llama_slots)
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

/// The silo's language-model ops (kernels/llm/llama/silo/silo.h)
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
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, *mut u16) -> c_int,
}

// SAFETY: function pointers into a library that stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo, when built (None: NS_SILO=0, or no file - the engine then runs on the shared kernels)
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
            supported: sym!("ns_llm_llama_silo_supported"),
            q8_bytes: sym!("ns_llm_llama_silo_q8_bytes"),
            quantize: sym!("ns_llm_llama_silo_quantize"),
            rms_q8: sym!("ns_llm_llama_silo_rms_q8"),
            swiglu_q8: sym!("ns_llm_llama_silo_swiglu_q8"),
            mmvq: sym!("ns_llm_llama_silo_mmvq"),
            rope_kv: sym!("ns_llm_llama_silo_rope_kv"),
            attn_scratch: sym!("ns_llm_llama_silo_attn_scratch"),
            attn: sym!("ns_llm_llama_silo_attn"),
            dequant_f16: sym!("ns_llm_llama_silo_dequant_f16"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}
