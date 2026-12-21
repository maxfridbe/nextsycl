//! This engine's own C ABI (`kernels/llm/glm5next/glm.h`), bound from the kernel library by name.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type Gpu = *mut c_void;

pub struct Api {
    /// the shared ABI (ns.h), for the calls both engines make
    pub shared: &'static nextsycl_core::Api,
    // the bring-up kernels (glm.cpp)
    pub dequant: unsafe extern "C" fn(Gpu, c_int, *const c_void, usize, *mut f32) -> c_int,
    pub gemm: unsafe extern "C" fn(Gpu, i64, i64, i64, *const f32, i64, *const f32, *mut f32, i64, c_int) -> c_int,
    pub gemm_batch: unsafe extern "C" fn(Gpu, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, *mut f32, i64, i64, c_int) -> c_int,
    pub hc_mix: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, *mut f32, i64, i64, f32) -> c_int,
    pub rms_norm: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub layer_norm: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub hc_pre: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, *mut f32, *mut f32, i64, i64, f32, c_int) -> c_int,
    #[allow(clippy::type_complexity)]
    pub hc_pre_fused: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, *mut f32, *mut f32,
                                           *mut f32, *mut f32, i64, i64, f32, f32, c_int) -> c_int,
    pub hc_post: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *const f32, *mut f32, i64, i64) -> c_int,
    pub hc_mean: unsafe extern "C" fn(Gpu, *const f32, *mut f32, i64, i64) -> c_int,
    pub conv_silu: unsafe extern "C" fn(Gpu, *const f32, *mut f32, *const f32, *mut f32, i64, i64, c_int, *mut f32) -> c_int,
    pub l2_norm: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, f32) -> c_int,
    pub kda_gate: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, i64, i64, i64, f32) -> c_int,
    pub sigmoid: unsafe extern "C" fn(Gpu, *mut f32, i64) -> c_int,
    pub exp: unsafe extern "C" fn(Gpu, *mut f32, i64) -> c_int,
    pub kda_scan: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i64, i64, i64, *mut f32) -> c_int,
    pub kda_out: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *mut f32, i64, i64, i64, f32) -> c_int,
    pub swiglu_clamp: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, f32) -> c_int,
    pub swiglu_gu_f16: unsafe extern "C" fn(Gpu, *const f32, *mut u16, i64, i64, f32) -> c_int,
    pub mla_attend: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, i64, i64, f32) -> c_int,
    pub idx_pool: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub idx_score: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, i64, i64, i64, i64) -> c_int,
    pub topk: unsafe extern "C" fn(Gpu, *const f32, *mut i32, i64, i64, i64, i64) -> c_int,
    pub mla_cells: unsafe extern "C" fn(Gpu, *const i32, *const i32, i64, i64, i64, *mut i32, *mut i32, i64) -> c_int,
    pub softmax_masked: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, i64, *const i32, f32) -> c_int,
    pub gemm_batch_nn: unsafe extern "C" fn(Gpu, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, *mut f32, i64, i64, c_int) -> c_int,
    #[allow(clippy::type_complexity)]
    pub moe_fused_gu: unsafe extern "C" fn(Gpu, *const u16, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    pub moe_fused_down: unsafe extern "C" fn(Gpu, *const u16, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    pub moe_esimd_gu_max: unsafe extern "C" fn(Gpu) -> c_int,
    pub moe_fused_gu_esimd: unsafe extern "C" fn(Gpu, *const u16, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    pub gemm_batch_h: unsafe extern "C" fn(Gpu, i64, c_int, i64, i64, i64, *const u16, i64, i64, *const u16, i64, i64, *mut f32, i64, i64, c_int) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, *mut u16) -> c_int,
    pub to_f16: unsafe extern "C" fn(Gpu, *const f32, *mut u16, i64) -> c_int,
    pub gather_f16: unsafe extern "C" fn(Gpu, *const f32, *const i32, *mut u16, i64, i64) -> c_int,
    pub gather_h: unsafe extern "C" fn(Gpu, *const u16, *const i32, *mut u16, i64, i64) -> c_int,
    pub to_q8row: unsafe extern "C" fn(Gpu, *const f32, *mut c_void, i64, i64) -> c_int,
    pub gather_q8_h: unsafe extern "C" fn(Gpu, *const c_void, *const i32, *mut u16, i64, i64) -> c_int,
    pub mla_attend_sel_q8: unsafe extern "C" fn(Gpu, *const f32, *const c_void, *mut f32, i64, i64, i64, i64, f32, *const i32, *const i32, i64) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(Gpu, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    pub mla_attend_sel: unsafe extern "C" fn(Gpu, *const f32, *const u16, *mut f32, i64, i64, i64, i64, f32, *const i32, *const i32, i64) -> c_int,
    pub scatter_add: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const i32, *const f32, i64, i64) -> c_int,
    pub gather: unsafe extern "C" fn(Gpu, *const f32, *const i32, *mut f32, i64, i64) -> c_int,
    pub add: unsafe extern "C" fn(Gpu, *mut f32, *const f32, i64) -> c_int,
    pub moe_combine: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const i32, *const i32, *const f32, i64, i64) -> c_int,
    // decode-width products (mmvq.cpp)
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub quantize_q8_1: unsafe extern "C" fn(Gpu, *const f32, *mut c_void, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(Gpu, c_int, *const c_void, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    pub moe_grouped_supported: unsafe extern "C" fn(c_int, c_int, i64, i64) -> c_int,
    pub moe_scratch_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub moe_grouped: unsafe extern "C" fn(Gpu, c_int, c_int, i64, i64, *const u64, *const i32, *const i32, *const i32, *const i32, i64, i64,
                                          *const c_void, *mut c_void, *mut f32, f32, c_int, c_int) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

/// The table, bound once (an error when the library lacks a symbol: an older build)
pub fn api() -> nextsycl_core::Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let shared = nextsycl_core::api().map_err(|e| e.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = shared.symbol($name);
                if p.is_null() {
                    return Err(format!("{} is not in the kernel library (rebuild it: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in glm.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            shared,
            dequant: sym!("ns_dequant"),
            gemm: sym!("ns_gemm"),
            gemm_batch: sym!("ns_gemm_batch"),
            hc_mix: sym!("ns_hc_mix"),
            rms_norm: sym!("ns_rms_norm"),
            layer_norm: sym!("ns_layer_norm"),
            hc_pre: sym!("ns_hc_pre"),
            hc_pre_fused: sym!("ns_hc_pre_fused"),
            hc_post: sym!("ns_hc_post"),
            hc_mean: sym!("ns_hc_mean"),
            conv_silu: sym!("ns_conv_silu"),
            l2_norm: sym!("ns_l2_norm"),
            kda_gate: sym!("ns_kda_gate"),
            sigmoid: sym!("ns_sigmoid"),
            exp: sym!("ns_exp"),
            kda_scan: sym!("ns_kda_scan"),
            kda_out: sym!("ns_kda_out"),
            swiglu_clamp: sym!("ns_swiglu_clamp"),
            swiglu_gu_f16: sym!("ns_swiglu_gu_f16"),
            mla_attend: sym!("ns_mla_attend"),
            idx_pool: sym!("ns_idx_pool"),
            idx_score: sym!("ns_idx_score"),
            topk: sym!("ns_topk"),
            mla_cells: sym!("ns_mla_cells"),
            softmax_masked: sym!("ns_softmax_masked"),
            gemm_batch_nn: sym!("ns_gemm_batch_nn"),
            moe_fused_gu: sym!("ns_moe_fused_gu"),
            moe_fused_down: sym!("ns_moe_fused_down"),
            moe_esimd_gu_max: sym!("ns_moe_esimd_gu_max"),
            moe_fused_gu_esimd: sym!("ns_moe_fused_gu_esimd"),
            gemm_batch_h: sym!("ns_gemm_batch_h"),
            dequant_f16: sym!("ns_dequant_f16"),
            to_f16: sym!("ns_to_f16"),
            gather_f16: sym!("ns_gather_f16"),
            gather_h: sym!("ns_gather_h"),
            to_q8row: sym!("ns_to_q8row"),
            gather_q8_h: sym!("ns_gather_q8_h"),
            mla_attend_sel_q8: sym!("ns_mla_attend_sel_q8"),
            gemm_f16: sym!("ns_gemm_f16"),
            mla_attend_sel: sym!("ns_mla_attend_sel"),
            scatter_add: sym!("ns_scatter_add"),
            gather: sym!("ns_gather"),
            add: sym!("ns_add"),
            moe_combine: sym!("ns_moe_combine"),
            q8_1_bytes: sym!("ns_q8_1_bytes"),
            mmvq_supported: sym!("ns_mmvq_supported"),
            quantize_q8_1: sym!("ns_quantize_q8_1"),
            mmvq: sym!("ns_mmvq"),
            moe_grouped_supported: sym!("ns_moe_grouped_supported"),
            moe_scratch_bytes: sym!("ns_moe_scratch_bytes"),
            moe_grouped: sym!("ns_moe_grouped"),
        })
    })
    .as_ref()
    .map_err(|e| nextsycl_core::Error(e.clone()))
}

/// The silo's kernels (kernels/llm/glm5next/silo/silo.h, dist/silo/libnextsycl-glm5next.so), when it is there: the
/// types the REAP-50 files store that the shared kernels do not read
pub struct Silo {
    pub path: std::path::PathBuf,
    pub dequant_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub dequant: unsafe extern "C" fn(Gpu, c_int, *const c_void, usize, *mut f32) -> c_int,
    pub dequant_f16_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, *mut u16) -> c_int,
    pub moe_supported: unsafe extern "C" fn(c_int, c_int, i64, i64) -> c_int,
    pub moe_scratch_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    #[allow(clippy::type_complexity)]
    pub moe: unsafe extern "C" fn(Gpu, c_int, c_int, i64, i64, *const u64, *const i32, *const i32, *const i32, *const i32, i64, i64,
                                  *const c_void, *mut c_void, *mut f32, f32, c_int) -> c_int,
    #[allow(clippy::type_complexity)]
    pub moe_down: unsafe extern "C" fn(Gpu, c_int, c_int, i64, i64, *const u64, *const i32, *const i32, *const i32, i64, i64, *const c_void, *mut f32) -> c_int,
    pub mmv_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub mmv: unsafe extern "C" fn(Gpu, c_int, *const c_void, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub kda_fbgb_supported: unsafe extern "C" fn(c_int, i64, i64, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub kda_fbgb: unsafe extern "C" fn(Gpu, *const c_void, *const c_void, *const f32, *const f32, *mut f32, *mut f32, i64, i64, i64) -> c_int,
    pub kda_inproj_supported: unsafe extern "C" fn(*const c_int, *const i64, c_int, i64, i64) -> c_int,
    pub kda_inproj: unsafe extern "C" fn(Gpu, *const SiloMat, c_int, *const f32, *const c_void, i64, i64) -> c_int,
    pub moe_guq_supported: unsafe extern "C" fn(c_int, i64, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub moe_guq: unsafe extern "C" fn(Gpu, c_int, i64, i64, *const u64, *const i32, *const i32, *const i32, i64, i64, *const c_void, *mut c_void, f32) -> c_int,
    /// the TurboQuant caches (tq.cpp), when this silo has them (one built before them still loads: NS_KV_QUANT=off)
    pub tq: Option<SiloTq>,
}

/// silo.h's TurboQuant kernels (tq.cpp)
pub struct SiloTq {
    pub row_bytes: unsafe extern "C" fn(i64, c_int) -> i64,
    pub supported: unsafe extern "C" fn(i64, c_int) -> c_int,
    pub store: unsafe extern "C" fn(Gpu, c_int, *const f32, *mut c_void, i64, i64, *const f32) -> c_int,
    pub roundtrip: unsafe extern "C" fn(Gpu, c_int, *mut f32, i64, i64, *const f32) -> c_int,
    pub rotate: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, *const f32, c_int) -> c_int,
    pub gather_h: unsafe extern "C" fn(Gpu, c_int, *const c_void, *const i32, *mut u16, i64, i64, *const f32) -> c_int,
    #[allow(clippy::type_complexity)]
    pub attend: unsafe extern "C" fn(Gpu, c_int, *const f32, *const c_void, *mut f32, i64, i64, i64, i64, f32, *const i32, *const i32, i64, *const f32) -> c_int,
}

/// silo.h's ns_llm_glm5next_mat: a matrix of `kda_inproj`'s table
#[repr(C)]
pub struct SiloMat {
    pub ty: c_int,
    pub w: *const c_void,
    pub y: *mut f32,
    pub rows: i64,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo (None: the shared kernels for everything - the IQ2 files need no more; NS_SILO=0 leaves it closed)
pub fn silo() -> nextsycl_core::Result<Option<&'static Silo>> {
    static SILO: OnceLock<std::result::Result<Option<Silo>, String>> = OnceLock::new();
    SILO.get_or_init(|| {
        let Some(lib) = nextsycl_core::silo(crate::ARCH).map_err(|e| e.0)? else { return Ok(None) };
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
        // the TurboQuant kernels: all of them, or none (a silo built before them)
        let tq = {
            let names = ["ns_llm_glm5next_tq_row_bytes", "ns_llm_glm5next_tq_supported", "ns_llm_glm5next_tq_store", "ns_llm_glm5next_tq_roundtrip",
                         "ns_llm_glm5next_tq_rotate", "ns_llm_glm5next_tq_gather_h", "ns_llm_glm5next_tq_attend"];
            if names.iter().all(|n| !lib.symbol(n).is_null()) {
                Some(SiloTq {
                    row_bytes: sym!("ns_llm_glm5next_tq_row_bytes"),
                    supported: sym!("ns_llm_glm5next_tq_supported"),
                    store: sym!("ns_llm_glm5next_tq_store"),
                    roundtrip: sym!("ns_llm_glm5next_tq_roundtrip"),
                    rotate: sym!("ns_llm_glm5next_tq_rotate"),
                    gather_h: sym!("ns_llm_glm5next_tq_gather_h"),
                    attend: sym!("ns_llm_glm5next_tq_attend"),
                })
            } else {
                None
            }
        };
        Ok(Some(Silo {
            path: lib.path.clone(),
            tq,
            dequant_supported: sym!("ns_llm_glm5next_dequant_supported"),
            dequant: sym!("ns_llm_glm5next_dequant"),
            dequant_f16_supported: sym!("ns_llm_glm5next_dequant_f16_supported"),
            dequant_f16: sym!("ns_llm_glm5next_dequant_f16"),
            moe_supported: sym!("ns_llm_glm5next_moe_supported"),
            moe_scratch_bytes: sym!("ns_llm_glm5next_moe_scratch_bytes"),
            moe: sym!("ns_llm_glm5next_moe"),
            moe_down: sym!("ns_llm_glm5next_moe_down"),
            mmv_supported: sym!("ns_llm_glm5next_mmv_supported"),
            mmv: sym!("ns_llm_glm5next_mmv"),
            kda_fbgb_supported: sym!("ns_llm_glm5next_kda_fbgb_supported"),
            kda_fbgb: sym!("ns_llm_glm5next_kda_fbgb"),
            kda_inproj_supported: sym!("ns_llm_glm5next_kda_inproj_supported"),
            kda_inproj: sym!("ns_llm_glm5next_kda_inproj"),
            moe_guq_supported: sym!("ns_llm_glm5next_moe_guq_supported"),
            moe_guq: sym!("ns_llm_glm5next_moe_guq"),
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
