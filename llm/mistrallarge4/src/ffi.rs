//! The kernels this engine runs, bound by name from the language kind's kernel library: its own
//! (`kernels/llm/mistrallarge4/ml4.h`: LeRoPE under YaRN, the latent cache's rows, the scalable-softmax scale, MLA over
//! the indexer's selection, the lightning indexer's scores and top-k, the logit soft cap), the generic ones of the
//! glm5next engine's (`kernels/llm/glm5next/glm.h`: the dequantization, the GEMMs, the norms, the decode products),
//! the deepseek2 engine's IQ1_S (`kernels/llm/deepseek2/ds2.h`: the experts' gate and up of unsloth's 1-bit layers - no
//! shared kernel takes the type) and the ling3 engine's MoE plumbing (`kernels/llm/ling3/l3.h`: SwiGLU, the rank
//! planes and their sum - exact and shape-free).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type Gpu = *mut c_void;

pub struct Api {
    // glm.h
    pub dequant: unsafe extern "C" fn(Gpu, c_int, *const c_void, usize, *mut f32) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, *mut u16) -> c_int,
    pub gemm: unsafe extern "C" fn(Gpu, i64, i64, i64, *const f32, i64, *const f32, *mut f32, i64, c_int) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(Gpu, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    pub gemm_batch_h: unsafe extern "C" fn(Gpu, i64, c_int, i64, i64, i64, *const u16, i64, i64, *const u16, i64, i64, *mut f32, i64, i64, c_int) -> c_int,
    pub rms_norm: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub layer_norm: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub to_f16: unsafe extern "C" fn(Gpu, *const f32, *mut u16, i64) -> c_int,
    pub gather_f16: unsafe extern "C" fn(Gpu, *const f32, *const i32, *mut u16, i64, i64) -> c_int,
    pub add: unsafe extern "C" fn(Gpu, *mut f32, *const f32, i64) -> c_int,
    pub gather: unsafe extern "C" fn(Gpu, *const f32, *const i32, *mut f32, i64, i64) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub quantize_q8_1: unsafe extern "C" fn(Gpu, *const f32, *mut c_void, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(Gpu, c_int, *const c_void, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    // ds2.h (IQ1_S: its expansion, its decode product against the split Q8 layout)
    pub ds2_dequant_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub ds2_dequant_f16: unsafe extern "C" fn(Gpu, c_int, *const c_void, i64, *mut u16) -> c_int,
    pub ds2_q8_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub ds2_quantize_q8: unsafe extern "C" fn(Gpu, *const f32, *mut c_void, i64, i64) -> c_int,
    pub ds2_mmvq_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub ds2_mmvq: unsafe extern "C" fn(Gpu, c_int, *const c_void, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    pub ticket_wait: unsafe extern "C" fn(Gpu, i64) -> c_int,
    // l3.h
    pub swiglu: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, f32) -> c_int,
    pub scatter_rank: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const i32, *const f32, *const i32, i64, i64, i64) -> c_int,
    pub moe_sum: unsafe extern "C" fn(Gpu, *const f32, i64, *const f32, *const f32, *mut f32, i64) -> c_int,
    // ml4.h
    #[allow(clippy::type_complexity)]
    pub rope: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, i64, i64, i64, i64, i64, f32, f32, f32, f32, f32, f32, *const f32, *mut f32, i64, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub kv_store: unsafe extern "C" fn(Gpu, *const f32, *const f32, f32, *mut u16, i64, i64, i64, i64, f32, f32, f32, f32, f32, f32, *const f32) -> c_int,
    pub ssmax: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, i64, i64, *const f32, *const f32, i64) -> c_int,
    pub mla_attend: unsafe extern "C" fn(Gpu, *const f32, *const u16, *mut f32, i64, i64, i64, i64, i64, f32, *const u32, i64) -> c_int,
    pub softmax_sel: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, i64, *const i32, f32, *const u32, i64) -> c_int,
    pub idx_score: unsafe extern "C" fn(Gpu, *const f32, *const u16, *const f32, f32, *mut f32, i64, i64, i64, i64, i64, i64) -> c_int,
    pub topk_bits: unsafe extern "C" fn(Gpu, *const f32, i64, *const i32, i64, i64, *mut u32, i64) -> c_int,
    pub softcap: unsafe extern "C" fn(Gpu, *mut f32, i64, f32) -> c_int,
    /// the silo's fused decode kernels and router (kernels/llm/mistrallarge4/silo/ml4s.h), when the silo is there
    pub silo: Option<SiloFns>,
}

pub struct SiloFns {
    pub q80_multi_supported: unsafe extern "C" fn(c_int, i64, i64) -> c_int,
    pub q80_multi: unsafe extern "C" fn(Gpu, c_int, *const *const c_void, *const *mut f32, *const i64, *const c_void, i64, i64) -> c_int,
    pub swiglu_q_supported: unsafe extern "C" fn(i64) -> c_int,
    pub swiglu_q: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *mut c_void, i64) -> c_int,
    pub route_supported: unsafe extern "C" fn(i64, i64) -> c_int,
    pub route: unsafe extern "C" fn(Gpu, *const f32, *mut i32, *mut f32, i64, i64, i64) -> c_int,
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
                // SAFETY: the symbol is declared in glm.h / ds2.h / l3.h / ml4.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            dequant: sym!("ns_dequant"),
            dequant_f16: sym!("ns_dequant_f16"),
            gemm: sym!("ns_gemm"),
            gemm_f16: sym!("ns_gemm_f16"),
            gemm_batch_h: sym!("ns_gemm_batch_h"),
            rms_norm: sym!("ns_rms_norm"),
            layer_norm: sym!("ns_layer_norm"),
            to_f16: sym!("ns_to_f16"),
            gather_f16: sym!("ns_gather_f16"),
            add: sym!("ns_add"),
            gather: sym!("ns_gather"),
            q8_1_bytes: sym!("ns_q8_1_bytes"),
            mmvq_supported: sym!("ns_mmvq_supported"),
            quantize_q8_1: sym!("ns_quantize_q8_1"),
            mmvq: sym!("ns_mmvq"),
            ds2_dequant_supported: sym!("ns_ds2_dequant_supported"),
            ds2_dequant_f16: sym!("ns_ds2_dequant_f16"),
            ds2_q8_bytes: sym!("ns_ds2_q8_bytes"),
            ds2_quantize_q8: sym!("ns_ds2_quantize_q8"),
            ds2_mmvq_supported: sym!("ns_ds2_mmvq_supported"),
            ds2_mmvq: sym!("ns_ds2_mmvq"),
            ticket_wait: sym!("ns_ds2_ticket_wait"),
            swiglu: sym!("ns_llm_ling3_swiglu"),
            scatter_rank: sym!("ns_llm_ling3_scatter_rank"),
            moe_sum: sym!("ns_llm_ling3_moe_sum"),
            rope: sym!("ns_llm_mistrallarge4_rope"),
            kv_store: sym!("ns_llm_mistrallarge4_kv_store"),
            ssmax: sym!("ns_llm_mistrallarge4_ssmax"),
            mla_attend: sym!("ns_llm_mistrallarge4_mla_attend"),
            softmax_sel: sym!("ns_llm_mistrallarge4_softmax_sel"),
            idx_score: sym!("ns_llm_mistrallarge4_idx_score"),
            topk_bits: sym!("ns_llm_mistrallarge4_topk_bits"),
            softcap: sym!("ns_llm_mistrallarge4_softcap"),
            silo: nextsycl_core::silo(crate::ARCH).ok().flatten().and_then(|s| {
                let names = ["ns_ml4s_q80_multi_supported", "ns_ml4s_q80_multi", "ns_ml4s_swiglu_q_supported", "ns_ml4s_swiglu_q", "ns_ml4s_route_supported", "ns_ml4s_route"];
                let p: Vec<*mut c_void> = names.iter().map(|n| s.symbol(n)).collect();
                // SAFETY: the symbols are declared in ml4s.h with SiloFns's signatures.
                #[allow(clippy::missing_transmute_annotations)]
                p.iter().all(|x| !x.is_null()).then(|| unsafe {
                    SiloFns {
                        q80_multi_supported: std::mem::transmute::<*mut c_void, _>(p[0]),
                        q80_multi: std::mem::transmute::<*mut c_void, _>(p[1]),
                        swiglu_q_supported: std::mem::transmute::<*mut c_void, _>(p[2]),
                        swiglu_q: std::mem::transmute::<*mut c_void, _>(p[3]),
                        route_supported: std::mem::transmute::<*mut c_void, _>(p[4]),
                        route: std::mem::transmute::<*mut c_void, _>(p[5]),
                    }
                })
            }),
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

/// A copy of `n` bytes from `src` to `dst` (same GPU) on copy lane `lane`, after the tickets `after`; its ticket
pub fn stream_copy(gpu: *mut c_void, dst: &nextsycl_core::DevBuf, src: &nextsycl_core::DevBuf, n: usize, after: &[i64], lane: i32) -> nextsycl_core::Result<i64> {
    let api = nextsycl_core::api()?;
    let mut t = 0i64;
    // SAFETY: both buffers hold n bytes (callers view exactly the expert's bytes); t is an out-pointer to a local.
    let rc = unsafe { (api.stream_copy)(gpu, dst.ptr().cast(), src.ptr().cast_const().cast(), n, after.as_ptr(), after.len() as i32, lane, &mut t) };
    check(rc, "stream_copy")?;
    Ok(t)
}

/// A ticket for everything queued on the compute queue so far
pub fn mark(gpu: *mut c_void) -> nextsycl_core::Result<i64> {
    let api = nextsycl_core::api()?;
    let mut t = 0i64;
    // SAFETY: t is an out-pointer to a local.
    check(unsafe { (api.mark)(gpu, &mut t) }, "mark")?;
    Ok(t)
}

/// The host waits for ticket `t` (a copy out of the staging ring before the ring is read into again)
pub fn ticket_wait(gpu: *mut c_void, t: i64) -> nextsycl_core::Result<()> {
    if t < 0 {
        return Ok(());
    }
    let k = api()?;
    // SAFETY: plain call.
    check(unsafe { (k.ticket_wait)(gpu, t) }, "ticket_wait")
}

/// The compute queue waits, on the device, for ticket `t`
pub fn await_ticket(gpu: *mut c_void, t: i64) -> nextsycl_core::Result<()> {
    let api = nextsycl_core::api()?;
    // SAFETY: plain call.
    check(unsafe { (api.await_)(gpu, t) }, "await")
}
