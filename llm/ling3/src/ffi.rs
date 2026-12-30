//! The kernels this engine runs, bound by name from the language kind's kernel library: its own
//! (`kernels/llm/ling3/l3.h`), the generic ones of the glm5next engine's (`kernels/llm/glm5next/glm.h`: the
//! dequantization, the GEMMs, the RMS norm, the decode products, the KDA convolution, gate, scan and output, and for
//! Ling-3.3 the DSA indexer's pooling, scores, top-k and cells - GLM-5.3's indexer has the same pools) and the
//! deepseek2 engine's MLA steps (`kernels/llm/deepseek2/ds2.h`: the cache rows, the rotation, the decode attention -
//! DeepSeek-V3's shapes, which are this model's).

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
    pub softmax_masked: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, i64, *const i32, f32) -> c_int,
    pub rms_norm: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub to_f16: unsafe extern "C" fn(Gpu, *const f32, *mut u16, i64) -> c_int,
    pub gather_f16: unsafe extern "C" fn(Gpu, *const f32, *const i32, *mut u16, i64, i64) -> c_int,
    pub add: unsafe extern "C" fn(Gpu, *mut f32, *const f32, i64) -> c_int,
    pub gather: unsafe extern "C" fn(Gpu, *const f32, *const i32, *mut f32, i64, i64) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub quantize_q8_1: unsafe extern "C" fn(Gpu, *const f32, *mut c_void, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(Gpu, c_int, *const c_void, *const c_void, *mut f32, i64, i64, i64) -> c_int,
    pub conv_silu: unsafe extern "C" fn(Gpu, *const f32, *mut f32, *const f32, *mut f32, i64, i64, c_int, *mut f32) -> c_int,
    pub l2_norm: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, f32) -> c_int,
    pub kda_gate: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, i64, i64, i64, f32) -> c_int,
    pub sigmoid: unsafe extern "C" fn(Gpu, *mut f32, i64) -> c_int,
    pub exp: unsafe extern "C" fn(Gpu, *mut f32, i64) -> c_int,
    pub kda_scan: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i64, i64, i64, *mut f32) -> c_int,
    pub kda_out: unsafe extern "C" fn(Gpu, *const f32, *const f32, *const f32, *mut f32, i64, i64, i64, f32) -> c_int,
    // glm.h: the DSA indexer's pooling, pool scores and top-k, a row's cells, fp16 rows gathered (Ling-3.3)
    pub idx_pool: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub idx_score: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, i64, i64, i64, i64, i64) -> c_int,
    pub topk: unsafe extern "C" fn(Gpu, *const f32, *mut i32, i64, i64, i64, i64) -> c_int,
    pub mla_cells: unsafe extern "C" fn(Gpu, *const i32, *const i32, i64, i64, i64, *mut i32, *mut i32, i64) -> c_int,
    pub gather_h: unsafe extern "C" fn(Gpu, *const u16, *const i32, *mut u16, i64, i64) -> c_int,
    // ds2.h
    pub rope: unsafe extern "C" fn(Gpu, *mut f32, i64, i64, i64, i64, i64, i64, i64, f32, f32, f32, f32, f32, f32, *mut f32, i64, i64) -> c_int,
    pub kv_store: unsafe extern "C" fn(Gpu, *const f32, *const f32, f32, *mut u16, i64, i64, i64, i64, f32, f32, f32, f32, f32, f32) -> c_int,
    pub mla_decode: unsafe extern "C" fn(Gpu, *const f32, *const u16, *const u16, *const u16, *mut f32, i64, i64, i64, f32) -> c_int,
    pub ticket_wait: unsafe extern "C" fn(Gpu, i64) -> c_int,
    // l3.h
    pub swiglu: unsafe extern "C" fn(Gpu, *const f32, *const f32, *mut f32, i64, f32) -> c_int,
    pub head_gate: unsafe extern "C" fn(Gpu, *mut f32, *const f32, i64, i64, i64) -> c_int,
    pub scatter_rank: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const i32, *const f32, *const i32, i64, i64, i64) -> c_int,
    pub moe_sum: unsafe extern "C" fn(Gpu, *const f32, i64, *const f32, *const f32, *mut f32, i64) -> c_int,
    pub pool_keys: unsafe extern "C" fn(Gpu, *mut f32, *const f32, *const f32, i64, i64, i64, i64, i64, f32, f32) -> c_int,
    /// the silo's decode expert products (kernels/llm/ling3/silo/l3s.h), when the silo is there
    pub silo: Option<SiloFns>,
}

pub struct SiloFns {
    pub supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    pub gu_supported: unsafe extern "C" fn(c_int, c_int, i64) -> c_int,
    pub gu: unsafe extern "C" fn(Gpu, c_int, c_int, *const u64, i64, *const f32, *const i32, *mut f32, i64, i64, i64, f32) -> c_int,
    pub down: unsafe extern "C" fn(Gpu, c_int, *const u64, i64, *const f32, *const f32, *const i32, *const i32, *mut f32, i64, i64, i64, i64) -> c_int,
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
                // SAFETY: the symbol is declared in glm.h / ds2.h / l3.h with the field's signature.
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
            softmax_masked: sym!("ns_softmax_masked"),
            rms_norm: sym!("ns_rms_norm"),
            to_f16: sym!("ns_to_f16"),
            gather_f16: sym!("ns_gather_f16"),
            add: sym!("ns_add"),
            gather: sym!("ns_gather"),
            q8_1_bytes: sym!("ns_q8_1_bytes"),
            mmvq_supported: sym!("ns_mmvq_supported"),
            quantize_q8_1: sym!("ns_quantize_q8_1"),
            mmvq: sym!("ns_mmvq"),
            conv_silu: sym!("ns_conv_silu"),
            l2_norm: sym!("ns_l2_norm"),
            kda_gate: sym!("ns_kda_gate"),
            sigmoid: sym!("ns_sigmoid"),
            exp: sym!("ns_exp"),
            kda_scan: sym!("ns_kda_scan"),
            kda_out: sym!("ns_kda_out"),
            idx_pool: sym!("ns_idx_pool"),
            idx_score: sym!("ns_idx_score"),
            topk: sym!("ns_topk"),
            mla_cells: sym!("ns_mla_cells"),
            gather_h: sym!("ns_gather_h"),
            rope: sym!("ns_ds2_rope"),
            kv_store: sym!("ns_ds2_kv_store"),
            mla_decode: sym!("ns_ds2_mla_decode"),
            ticket_wait: sym!("ns_ds2_ticket_wait"),
            swiglu: sym!("ns_llm_ling3_swiglu"),
            head_gate: sym!("ns_llm_ling3_head_gate"),
            scatter_rank: sym!("ns_llm_ling3_scatter_rank"),
            moe_sum: sym!("ns_llm_ling3_moe_sum"),
            pool_keys: sym!("ns_llm_ling3_pool_keys"),
            silo: nextsycl_core::silo(crate::ARCH).ok().flatten().and_then(|s| {
                let (a, b, c, d) = (s.symbol("ns_l3s_expert_supported"), s.symbol("ns_l3s_gu_supported"), s.symbol("ns_l3s_expert_gu"), s.symbol("ns_l3s_expert_down"));
                // SAFETY: the symbols are declared in l3s.h with SiloFns's signatures.
                #[allow(clippy::missing_transmute_annotations)]
                (!a.is_null() && !b.is_null() && !c.is_null() && !d.is_null()).then(|| unsafe {
                    SiloFns {
                        supported: std::mem::transmute::<*mut c_void, _>(a),
                        gu_supported: std::mem::transmute::<*mut c_void, _>(b),
                        gu: std::mem::transmute::<*mut c_void, _>(c),
                        down: std::mem::transmute::<*mut c_void, _>(d),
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
