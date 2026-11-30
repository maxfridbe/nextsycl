//! The kernels this engine runs, bound from the language kind's kernel library by name: its own
//! (`kernels/llm/qwen35/q35.h`) and the generic ones of the glm5next engine's (`kernels/llm/glm5next/glm.h`: the
//! products from the stored blocks, the norms, the conv + SiLU, the L2 norm, the delta-rule scan, SwiGLU).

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
    pub conv_silu: unsafe extern "C" fn(G, *const f32, *mut f32, *const f32, *mut f32, i64, i64, c_int, *mut f32) -> c_int,
    pub l2_norm: unsafe extern "C" fn(G, *mut f32, i64, i64, f32) -> c_int,
    pub kda_scan: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, *mut f32, i64, i64, i64, *mut f32) -> c_int,
    pub swiglu_clamp: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, f32) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, *mut u16) -> c_int,
    pub to_f16: unsafe extern "C" fn(G, *const f32, *mut u16, i64) -> c_int,
    pub gemm_f16: unsafe extern "C" fn(G, i64, i64, i64, *const u16, i64, *const u16, *mut f32, i64, c_int) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    /// (batch, T, N, K, x, ldx, sx, w, sw, y, ldy, sy, accumulate): y_b = x_b . w_b^T
    pub gemm_batch: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, *mut f32, i64, i64, c_int) -> c_int,
    /// (batch, T, N, K, x, ldx, sx, w, ldw, sw, y, ldy, sy, accumulate): y_b = x_b . w_b
    pub gemm_batch_nn: unsafe extern "C" fn(G, i64, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, *mut f32, i64, i64, c_int) -> c_int,
    pub q8_1_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub mmvq_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub quantize_q8_1: unsafe extern "C" fn(G, *const f32, M, i64, i64) -> c_int,
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, *mut f32, i64, i64, i64) -> c_int,
    // q35.h
    pub qk_norm_rope: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32, i64, i64, i64, i64, *const f32, f32, i64, f32, i64) -> c_int,
    pub qk_norm_rope_pos: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32, i64, i64, i64, i64, *const f32, f32, i64, f32, *const i32, i64, i64, i64)
                                               -> c_int,
    pub vit_ln: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    pub vit_bias_act: unsafe extern "C" fn(G, *mut f32, *const f32, i64, i64, c_int) -> c_int,
    pub vit_rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, *const f32, *mut f32) -> c_int,
    pub vit_heads: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *mut f32) -> c_int,
    pub attn_probs: unsafe extern "C" fn(G, c_int, *const f32, P, i64, i64, i64, i64, i64, c_int, *mut f32, *mut f32) -> c_int,
    pub kv_store_q: unsafe extern "C" fn(G, c_int, *const f32, i64, *const f32, i64, i64, i64, i64, i64, i64, M, M) -> c_int,
    pub fwht32: unsafe extern "C" fn(G, *mut f32, i64, i64, i64) -> c_int,
    pub graph_begin: unsafe extern "C" fn(G, *mut *mut c_void) -> c_int,
    pub graph_end: unsafe extern "C" fn(G, *mut c_void) -> c_int,
    pub graph_launch: unsafe extern "C" fn(G, *mut c_void) -> c_int,
    pub graph_free: unsafe extern "C" fn(*mut c_void),
    pub softmax_rows: unsafe extern "C" fn(G, *mut f32, i64, i64, f32) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, *const f32, i64, *const f32, i64, i64, i64, i64, i64, i64, M, M) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, *const f32, i64, P, P, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    pub rope: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32, i64, i64, i64, i64, i64, f32, i64) -> c_int,
    pub gate_mul: unsafe extern "C" fn(G, *mut f32, *const f32, i64, i64, i64, i64) -> c_int,
    pub gdn_gates: unsafe extern "C" fn(G, *const f32, *mut f32, *const f32, *const f32, *mut f32, i64, i64, i64) -> c_int,
    pub expand: unsafe extern "C" fn(G, *const f32, i64, *mut f32, i64, i64, i64, i64) -> c_int,
    pub gdn_out: unsafe extern "C" fn(G, *const f32, *const f32, i64, *const f32, *mut f32, i64, i64, i64, f32) -> c_int,
    /// the greedy pick on the GPU (the MTP drafts)
    pub argmax: unsafe extern "C" fn(G, *const f32, i64, i64, *mut i32) -> c_int,
    pub topk: unsafe extern "C" fn(G, *const f32, i64, i64, *mut i32, *mut c_void) -> c_int,
    pub topk_scratch: unsafe extern "C" fn(i64, i64) -> i64,
    pub scores_i8: unsafe extern "C" fn(G, P, P, i64, *const f32, *mut f32) -> c_int,
    pub rows_q8_0: unsafe extern "C" fn(G, P, i64, *const i32, i64, *const f32, *mut f32) -> c_int,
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
                // SAFETY: the symbol is declared in glm.h / q35.h with the field's signature.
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
            conv_silu: sym!("ns_conv_silu"),
            l2_norm: sym!("ns_l2_norm"),
            kda_scan: sym!("ns_kda_scan"),
            swiglu_clamp: sym!("ns_swiglu_clamp"),
            dequant_f16: sym!("ns_dequant_f16"),
            to_f16: sym!("ns_to_f16"),
            gemm_f16: sym!("ns_gemm_f16"),
            add: sym!("ns_add"),
            gemm_batch: sym!("ns_gemm_batch"),
            gemm_batch_nn: sym!("ns_gemm_batch_nn"),
            q8_1_bytes: sym!("ns_q8_1_bytes"),
            mmvq_supported: sym!("ns_mmvq_supported"),
            quantize_q8_1: sym!("ns_quantize_q8_1"),
            mmvq: sym!("ns_mmvq"),
            qk_norm_rope: sym!("ns_q35_qk_norm_rope"),
            qk_norm_rope_pos: sym!("ns_q35_qk_norm_rope_pos"),
            vit_ln: sym!("ns_q35_vit_ln"),
            vit_bias_act: sym!("ns_q35_vit_bias_act"),
            vit_rope: sym!("ns_q35_vit_rope"),
            vit_heads: sym!("ns_q35_vit_heads"),
            attn_probs: sym!("ns_q35_attn_probs"),
            kv_store_q: sym!("ns_q35_kv_store_q"),
            fwht32: sym!("ns_q35_fwht32"),
            graph_begin: sym!("ns_q35_graph_begin"),
            graph_end: sym!("ns_q35_graph_end"),
            graph_launch: sym!("ns_q35_graph_launch"),
            graph_free: sym!("ns_q35_graph_free"),
            softmax_rows: sym!("ns_q35_softmax_rows"),
            kv_store: sym!("ns_q35_kv_store"),
            attn_scratch: sym!("ns_q35_attn_scratch"),
            attn: sym!("ns_q35_attn"),
            rope: sym!("ns_q35_rope"),
            gate_mul: sym!("ns_q35_gate_mul"),
            gdn_gates: sym!("ns_q35_gdn_gates"),
            expand: sym!("ns_q35_expand"),
            gdn_out: sym!("ns_q35_gdn_out"),
            argmax: sym!("ns_q35_argmax"),
            topk: sym!("ns_q35_topk"),
            topk_scratch: sym!("ns_q35_topk_scratch"),
            scores_i8: sym!("ns_q35_scores_i8"),
            rows_q8_0: sym!("ns_q35_rows_q8_0"),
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

/// The silo's kernels (kernels/llm/qwen35/silo/silo.h, dist/silo/libnextsycl-qwen35.so), when it is there
pub struct Silo {
    pub path: std::path::PathBuf,
    /// the variant over the default silo (silo/variants/<name>), when the GPU matched one
    pub variant: Option<String>,
    pub mmvq_supported: unsafe extern "C" fn(c_int, i64) -> c_int,
    /// (w, x as Q8_1 blocks, x in the split layout, y, ...)
    pub mmvq: unsafe extern "C" fn(G, c_int, P, P, P, *mut f32, i64, i64, i64) -> c_int,
    pub q8_split_bytes: unsafe extern "C" fn(i64, i64) -> usize,
    pub quantize_q8: unsafe extern "C" fn(G, *const f32, M, M, i64, i64) -> c_int,
    pub attn_prompt_supported: unsafe extern "C" fn(i64, i64, i64, i64) -> c_int,
    pub attn_decode_supported: unsafe extern "C" fn(i64, i64, i64, i64) -> c_int,
    pub attn_decode_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64,
    /// the two attentions against a cache of a form (0 half, 1 q8_0, 2 q4_0)
    pub attn_prompt_kv: unsafe extern "C" fn(G, c_int, *const f32, i64, P, P, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub attn_decode_kv: unsafe extern "C" fn(G, c_int, *const f32, i64, P, P, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    pub dequant_f16_supported: unsafe extern "C" fn(c_int) -> c_int,
    pub dequant_f16: unsafe extern "C" fn(G, c_int, P, i64, *mut u16) -> c_int,
    pub rms_q8: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, M, M, i64, i64, f32) -> c_int,
    /// (type, n_in, n_out, columns): whether the XMX products cover it (kernels/llm/qwen35/silo/xmm.cpp); None: a silo built before them
    pub xmx_covers: Option<unsafe extern "C" fn(c_int, i64, i64, i64) -> c_int>,
    /// the DSpine draft's kernels (silo/dspine.cpp); None: a silo built before them
    pub dsp: Option<Dsp>,
    /// the Looped Qwen3.8 adapter's row-wise steps (silo/loop.cpp); None: a silo built before them
    pub lp: Option<LoopK>,
}

/// The Looped Qwen3.8 adapter's steps (silo.h: ns_q35_loop_*)
pub struct LoopK {
    /// (a, ns, delta, gs, gm, out, rows, C, eps)
    pub entry: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *const f32, *const f32, *mut f32, i64, i64, f32) -> c_int,
    /// (x, delta, g, dk, rows, C)
    pub mix: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, *const f32, i64, i64) -> c_int,
    /// (m, ref, omega, rows, C, eps)
    pub cd: unsafe extern "C" fn(G, *mut f32, *const f32, f32, i64, i64, f32) -> c_int,
    /// (T, N, K, x, ldx, w, y, ldy, accumulate): rows summed alike whatever T (decode and verify rows)
    pub gemv: unsafe extern "C" fn(G, i64, i64, i64, *const f32, i64, *const f32, *mut f32, i64, c_int) -> c_int,
}

/// The DSpine draft's code bridge and refinement kernels (silo.h: ns_q35_dsp_*)
pub struct Dsp {
    pub bridge_norm: unsafe extern "C" fn(G, *const f32, *mut f32, *mut f32, i64, i64, f32) -> c_int,
    pub codes: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, i64, f32, f32) -> c_int,
    pub message: unsafe extern "C" fn(G, *const f32, *const f32, *mut f32, i64, i64) -> c_int,
    pub write: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *mut f32, i64, i64) -> c_int,
    pub base: unsafe extern "C" fn(G, *const f32, *const f32, P, *mut f32, i64, i64, i64) -> c_int,
    pub pick: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, *const i32, i32, P, P, *const f32, *mut i32, i64, i64, i64) -> c_int,
}

/// The silo (None: the shared kernels for everything)
pub fn silo() -> nextsycl_core::Result<Option<&'static Silo>> {
    bound(nextsycl_core::silo(crate::ARCH)?)
}

/// GPU `gpu`'s silo: a variant of the silo that GPU matches over the default one (`nextsycl_core::silo_for`), bound
/// once a library
pub fn silo_on(gpu: usize) -> nextsycl_core::Result<Option<&'static Silo>> {
    bound(nextsycl_core::silo_for(crate::ARCH, gpu)?)
}

/// A silo library's ops, bound once (by the library: the default silo, or a variant over it)
fn bound(lib: Option<&'static nextsycl_core::SiloLib>) -> nextsycl_core::Result<Option<&'static Silo>> {
    static BOUND: std::sync::Mutex<Vec<(usize, &'static Silo)>> = std::sync::Mutex::new(Vec::new());
    let Some(lib) = lib else { return Ok(None) };
    let key = lib as *const nextsycl_core::SiloLib as usize;
    let mut m = BOUND.lock().unwrap();
    if let Some((_, s)) = m.iter().find(|(k, _)| *k == key) {
        return Ok(Some(*s));
    }
    let s: &'static Silo = Box::leak(Box::new(bind(lib).map_err(nextsycl_core::Error)?));
    m.push((key, s));
    Ok(Some(s))
}

fn bind(lib: &nextsycl_core::SiloLib) -> std::result::Result<Silo, String> {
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
    Ok(Silo {
        path: lib.path.clone(),
        variant: lib.variant().map(|v| v.0.to_string()),
        mmvq_supported: sym!("ns_q35_mmvq_supported"),
        mmvq: sym!("ns_q35_mmvq"),
        q8_split_bytes: sym!("ns_q35_q8_split_bytes"),
        quantize_q8: sym!("ns_q35_quantize_q8"),
        attn_prompt_supported: sym!("ns_q35_attn_prompt_supported"),
        attn_decode_supported: sym!("ns_q35_attn_decode_supported"),
        attn_decode_scratch: sym!("ns_q35_attn_decode_scratch"),
        attn_prompt_kv: sym!("ns_q35_attn_prompt_kv"),
        attn_decode_kv: sym!("ns_q35_attn_decode_kv"),
        dequant_f16_supported: sym!("ns_q35_dequant_f16_supported"),
        dequant_f16: sym!("ns_q35_dequant_f16"),
        rms_q8: sym!("ns_q35_rms_q8"),
        xmx_covers: if lib.symbol("ns_q35_xmx_covers").is_null() {
            None
        } else {
            // SAFETY: declared in silo.h with this signature.
            Some(unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int, i64, i64, i64) -> c_int>(lib.symbol("ns_q35_xmx_covers")) })
        },
        dsp: if lib.symbol("ns_q35_dsp_pick").is_null() {
            None
        } else {
            Some(Dsp {
                bridge_norm: sym!("ns_q35_dsp_bridge_norm"),
                codes: sym!("ns_q35_dsp_codes"),
                message: sym!("ns_q35_dsp_message"),
                write: sym!("ns_q35_dsp_write"),
                base: sym!("ns_q35_dsp_base"),
                pick: sym!("ns_q35_dsp_pick"),
            })
        },
        lp: if lib.symbol("ns_q35_loop_cd").is_null() {
            None
        } else {
            Some(LoopK { entry: sym!("ns_q35_loop_entry"), mix: sym!("ns_q35_loop_mix"), cd: sym!("ns_q35_loop_cd"), gemv: sym!("ns_q35_loop_gemv") })
        },
    })
}
