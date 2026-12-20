//! The kernels this engine runs, bound from the language kind's kernel library by name: its own
//! (`kernels/llm/nemochonk/nc.h`: the hyper-connection streams, the delta-product layer, relu^2 behind its cap, the
//! router, the caches, the DSA indexer's scores and the attention) and the generic ones of the glm5next engine's
//! (`kernels/llm/glm5next/glm.h`: the products from the stored blocks, the norms, the MoE combine, the top K) - and the
//! silo's (`kernels/llm/nemochonk/silo/ncs.h`: the Q3_K / MXFP4 products and expansions the shared kernels lack).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;
type M = *mut c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    // glm.h
    pub dequant: unsafe extern "C" fn(G, c_int, P, usize, *mut f32) -> c_int,
    pub gemm: unsafe extern "C" fn(G, i64, i64, i64, *const f32, i64, *const f32, *mut f32, i64, c_int) -> c_int,
    pub rms_norm: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub layer_norm: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub quantize_q8_1: unsafe extern "C" fn(G, *const f32, M, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, *mut f32, i64, i64, i64) -> c_int,
    pub moe_combine: unsafe extern "C" fn(G, *mut f32, *const f32, *const i32, *const i32, *const f32, i64, i64) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, *mut u16) -> c_int,
    pub to_f16: unsafe extern "C" fn(G, *const f32, *mut u16, i64) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(G, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    pub gather_h: unsafe extern "C" fn(G, *const u16, *const i32, *mut u16, i64, i64) -> c_int,
    pub topk: unsafe extern "C" fn(G, *const f32, *mut i32, i64, i64, i64, i64) -> c_int,
    /// the greedy pick on the GPU (the qwen35 engine's kernel: the MTP drafts)
    pub argmax: unsafe extern "C" fn(G, *const f32, i64, i64, *mut i32) -> c_int,
    // nc.h
    pub hc_init: unsafe extern "C" fn(G, *const f32, *mut f32, i64, i64) -> c_int,
    pub hc_read: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub hc_write: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, *const f32, i64, i64) -> c_int,
    pub gdp_conv: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, *mut f32, *const f32, *mut f32, i64, c_int, *mut f32) -> c_int,
    pub l2_rows: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, f32) -> c_int,
    pub gdp_gates: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, *mut f32, i64, i64, i64) -> c_int,
    pub gdp_scan: unsafe extern "C" fn(G, *const f32, i64, *const f32, *const f32, *mut f32, *mut f32, i64, i64, i64, i64, *mut f32) -> c_int,
    pub gdp_out: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, i64, i64, i64, f32) -> c_int,
    pub relu2c: unsafe extern "C" fn(G, *mut f32, i64, f32) -> c_int,
    pub relu2c_f16: unsafe extern "C" fn(G, *const f32, *mut u16, i64, f32) -> c_int,
    pub route: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, i64, c_int, f32, *mut i32, *mut f32) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, M, M, M, i64, i64, i64, i64) -> c_int,
    pub idx_score: unsafe extern "C" fn(G, *const f32, *const f32, P, *mut f32, i64, i64, i64, i64, i64, i64, f32) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, *const f32, P, P, *const i32, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    // nc.h: a session's caches in two tiers (VRAM, pinned host memory) and a prompt pass's stage of the host tier
    pub attn_tiered: unsafe extern "C" fn(G, *const f32, P, P, P, P, i64, *const i32, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    pub kv_store2: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, M, M, M, i64, i64, i64, i64, i64) -> c_int,
    pub kv_mark: unsafe extern "C" fn(G, *const i32, i64, i64, i64, i64, *mut i32) -> c_int,
    pub kv_scan: unsafe extern "C" fn(G, *mut i32, i64, i64, *mut i32, i64, *mut i32) -> c_int,
    pub kv_gather: unsafe extern "C" fn(G, P, P, i64, *const i32, i64, M, M) -> c_int,
    pub kv_remap: unsafe extern "C" fn(G, *mut i32, i64, i64, i64, i64, *const i32) -> c_int,
    // ns.h: device timestamps (NS_NC_PROFILE=gpu, with NS_PROFILE=gpu): a ticket after the work queued so far, the
    // nanoseconds between two tickets' ends
    pub stamp: unsafe extern "C" fn(G, *mut i64) -> c_int,
    pub elapsed: unsafe extern "C" fn(G, i64, i64, *mut f64) -> c_int,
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
                // SAFETY: the symbol is declared in glm.h / nc.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            dequant: sym!("ns_dequant"),
            gemm: sym!("ns_gemm"),
            rms_norm: sym!("ns_rms_norm"),
            layer_norm: sym!("ns_layer_norm"),
            add: sym!("ns_add"),
            q8_1_bytes: sym!("ns_q8_1_bytes"),
            mmvq_supported: sym!("ns_mmvq_supported"),
            quantize_q8_1: sym!("ns_quantize_q8_1"),
            mmvq: sym!("ns_mmvq"),
            moe_combine: sym!("ns_moe_combine"),
            dequant_f16: sym!("ns_dequant_f16"),
            to_f16: sym!("ns_to_f16"),
            gemm_f16: sym!("ns_gemm_f16"),
            gather_h: sym!("ns_gather_h"),
            topk: sym!("ns_topk"),
            argmax: sym!("ns_q35_argmax"),
            hc_init: sym!("ns_nc_hc_init"),
            hc_read: sym!("ns_nc_hc_read"),
            hc_write: sym!("ns_nc_hc_write"),
            gdp_conv: sym!("ns_nc_gdp_conv"),
            l2_rows: sym!("ns_nc_l2_rows"),
            gdp_gates: sym!("ns_nc_gdp_gates"),
            gdp_scan: sym!("ns_nc_gdp_scan"),
            gdp_out: sym!("ns_nc_gdp_out"),
            relu2c: sym!("ns_nc_relu2c"),
            relu2c_f16: sym!("ns_nc_relu2c_f16"),
            route: sym!("ns_nc_route"),
            kv_store: sym!("ns_nc_kv_store"),
            idx_score: sym!("ns_nc_idx_score"),
            attn_scratch: sym!("ns_nc_attn_scratch"),
            attn: sym!("ns_nc_attn"),
            attn_tiered: sym!("ns_nc_attn_tiered"),
            kv_store2: sym!("ns_nc_kv_store2"),
            kv_mark: sym!("ns_nc_kv_mark"),
            kv_scan: sym!("ns_nc_kv_scan"),
            kv_gather: sym!("ns_nc_kv_gather"),
            kv_remap: sym!("ns_nc_kv_remap"),
            stamp: sym!("ns_stamp"),
            elapsed: sym!("ns_elapsed"),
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

/// The silo's kernels (kernels/llm/nemochonk/silo/ncs.h, dist/silo/libnextsycl-nemochonk.so), when it is there
pub struct Silo {
    pub path: std::path::PathBuf,
    pub mmvq_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub q8_split_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub quantize_q8: unsafe extern "C" fn(G, *const f32, M, M, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, P, *mut f32, i64, i64, i64) -> c_int,
    pub mmvq_ids_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub mmvq_ids: unsafe extern "C" fn(G, c_int, P, i64, *const i32, *const i32, i64, P, i64, *mut f32, i64, i64) -> c_int,
    pub dequant_f16_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, *mut u16) -> c_int,
    pub moe_tile_rows: unsafe extern "C" fn() -> c_int,
    pub moe_gemm_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub moe_gemm: unsafe extern "C" fn(G, c_int, P, i64, *const i32, i64, P, i64, i64, *mut f32, M, f32) -> c_int,
    // ncs.h: TurboQuant caches (tq.cpp)
    pub tq_row_bytes: unsafe extern "C" fn(i64, c_int) -> i64,
    pub tq_store: unsafe extern "C" fn(G, *const f32, i64, i64, i64, c_int, *const f32, M, i64) -> c_int,
    pub tq_rotate: unsafe extern "C" fn(G, *const f32, *mut f32, i64, i64, *const f32, c_int) -> c_int,
    pub f16_rows: unsafe extern "C" fn(G, *const f32, i64, i64, M, i64) -> c_int,
    pub tq_attn: unsafe extern "C" fn(G, c_int, c_int, *const f32, P, P, P, P, i64, *const i32, i64, i64, i64, i64, i64, *const f32, *const f32, *mut f32,
                                      *mut f32) -> c_int,
    pub tq_idx_score: unsafe extern "C" fn(G, c_int, *const f32, *const f32, P, *const f32, *mut f32, i64, i64, i64, i64, i64, i64, f32) -> c_int,
    pub tq_gather: unsafe extern "C" fn(G, P, P, i64, *const i32, i64, M, M, i64, i64) -> c_int,
}

// SAFETY: function pointers into the silo library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo (None: the shared kernels alone)
pub fn silo() -> nextsycl_core::Result<Option<&'static Silo>> {
    static SILO: OnceLock<std::result::Result<Option<Silo>, String>> = OnceLock::new();
    SILO.get_or_init(|| {
        let Some(lib) = nextsycl_core::silo("nemochonk").map_err(|e| e.0)? else { return Ok(None) };
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{}: no {} (rebuild it: ./build.sh kernels)", lib.path.display(), $name));
                }
                // SAFETY: the symbol is declared in ncs.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(Silo {
            path: lib.path.clone(),
            mmvq_supported: sym!("ns_ncs_mmvq_supported"),
            q8_split_bytes: sym!("ns_ncs_q8_split_bytes"),
            quantize_q8: sym!("ns_ncs_quantize_q8"),
            mmvq: sym!("ns_ncs_mmvq"),
            mmvq_ids_supported: sym!("ns_ncs_mmvq_ids_supported"),
            mmvq_ids: sym!("ns_ncs_mmvq_ids"),
            dequant_f16_supported: sym!("ns_ncs_dequant_f16_supported"),
            dequant_f16: sym!("ns_ncs_dequant_f16"),
            moe_tile_rows: sym!("ns_ncs_moe_tile_rows"),
            moe_gemm_supported: sym!("ns_ncs_moe_gemm_supported"),
            moe_gemm: sym!("ns_ncs_moe_gemm"),
            tq_row_bytes: sym!("ns_ncs_tq_row_bytes"),
            tq_store: sym!("ns_ncs_tq_store"),
            tq_rotate: sym!("ns_ncs_tq_rotate"),
            f16_rows: sym!("ns_ncs_f16_rows"),
            tq_attn: sym!("ns_ncs_tq_attn"),
            tq_idx_score: sym!("ns_ncs_tq_idx_score"),
            tq_gather: sym!("ns_ncs_tq_gather"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}
