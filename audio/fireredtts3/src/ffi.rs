//! The kernels this engine runs, bound from the audio kernel library by name: the language model's decode on the
//! MiniMax Music engine's (`kernels/audio/minimaxmusic3/mm3.h`: small-batch products, cached attention, conversions,
//! the oneDNN convolutions), the short groups' full attention from VoxCPM2's (`vcp.h`), SiLU from Qwen3-TTS's
//! (`q3t.h`), and Qwen3's norm and rotary positions, the sliding-window attention, Mish, the flow head's pieces and
//! RedAE's inverse STFT on this engine's own (`kernels/audio/fireredtts3/fr.h`).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type M = *mut c_void;
type P = *const c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub gemv: unsafe extern "C" fn(G, *const f32, i64, i64, P, c_int, *const f32, i64, *const f32, *mut f32, i64, c_int) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64, i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, *const f32, i64, P, P, i64, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, i64, i64, i64, i64, i64, M, M) -> c_int,
    pub to_half: unsafe extern "C" fn(G, *const f32, M, i64) -> c_int,
    pub bf16_to_float: unsafe extern "C" fn(G, *const u16, *mut f32, i64) -> c_int,
    pub quant_rows: unsafe extern "C" fn(G, *const f32, i64, i64, *mut i8, *mut f32) -> c_int,
    pub dequant_rows: unsafe extern "C" fn(G, *const i8, *const f32, i64, i64, M) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub transpose: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub conv1d_lr: unsafe extern "C" fn(G, c_int, *const f32, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, i64, i64, *mut f32, i64) -> c_int,
    pub silu: unsafe extern "C" fn(G, *mut f32, i64) -> c_int,
    pub local_attn: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub qk_rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, *const f32, f32, *const f32, i64) -> c_int,
    pub wattn: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub mish: unsafe extern "C" fn(G, *mut f32, i64) -> c_int,
    pub rows: unsafe extern "C" fn(G, *const f32, *mut f32, i64, i64, i64, i64) -> c_int,
    pub group_in: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, i64, i32, *mut f32) -> c_int,
    pub dit_in: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub modulate: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *const f32, *mut f32) -> c_int,
    pub euler: unsafe extern "C" fn(G, *mut f32, *const f32, i64, i64, i64, f32, f32) -> c_int,
    pub spec: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub irfft: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *mut f32) -> c_int,
    pub ola: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, *const f32, *mut f32) -> c_int,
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
                    return Err(format!("{} is not in the kernel library (the audio library, rebuilt: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in mm3.h / q3t.h / vcp.h / fr.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            gemv: sym!("ns_audio_mm3_gemv"),
            attn_scratch: sym!("ns_audio_mm3_attn_scratch"),
            attn: sym!("ns_audio_mm3_attn"),
            kv_store: sym!("ns_audio_mm3_kv_store"),
            to_half: sym!("ns_audio_mm3_to_half"),
            bf16_to_float: sym!("ns_audio_mm3_bf16_to_float"),
            quant_rows: sym!("ns_audio_mm3_quant_rows"),
            dequant_rows: sym!("ns_audio_mm3_dequant_rows"),
            add: sym!("ns_audio_mm3_add"),
            transpose: sym!("ns_audio_mm3_transpose"),
            conv1d_lr: sym!("ns_audio_mm3_conv1d_lr"),
            silu: sym!("ns_audio_q3t_silu"),
            local_attn: sym!("ns_audio_vcp_local_attn"),
            qk_rope: sym!("ns_audio_fr_qk_rope"),
            wattn: sym!("ns_audio_fr_wattn"),
            mish: sym!("ns_audio_fr_mish"),
            rows: sym!("ns_audio_fr_rows"),
            group_in: sym!("ns_audio_fr_group_in"),
            dit_in: sym!("ns_audio_fr_dit_in"),
            modulate: sym!("ns_audio_fr_modulate"),
            euler: sym!("ns_audio_fr_euler"),
            spec: sym!("ns_audio_fr_spec"),
            irfft: sym!("ns_audio_fr_irfft"),
            ola: sym!("ns_audio_fr_ola"),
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

/// The silo's kernels (kernels/audio/fireredtts3/silo/frs.h, dist/silo/libnextsycl-fireredtts3.so), when it is there: the
/// backbone's decode step in fused kernels and a patch as recorded graphs
#[allow(clippy::type_complexity)]
pub struct Silo {
    pub supported: unsafe extern "C" fn(i64, i64, i64) -> c_int,
    pub gemv: unsafe extern "C" fn(G, *const f32, i64, i64, P, i64, *const f32, *mut f32, i64, c_int, *const f32, f32) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, *mut f32, i64, i64, *const f32, *const f32, f32, *const f32, *const i32, M, M, i64, i64, *mut f32, *mut f32, *mut i32) -> c_int,
    pub pos_add: unsafe extern "C" fn(G, *mut i32, i32) -> c_int,
    pub flow_in: unsafe extern "C" fn(G, *mut f32, *const f32, i64, i64, i64) -> c_int,
    pub ring_push: unsafe extern "C" fn(G, *mut f32, i64, i64) -> c_int,
    pub dit_supported: unsafe extern "C" fn(i64, i64, i64) -> c_int,
    pub norm_mod: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, *const f32, *const f32, *const f32, f32, i64, i64, M, i64, c_int) -> c_int,
    pub mish_unfold: unsafe extern "C" fn(G, *const f32, i64, i64, M, i64) -> c_int,
    pub linear: unsafe extern "C" fn(G, P, i64, i64, P, i64, *const f32, M, c_int, c_int) -> c_int,
    pub dit_attn: unsafe extern "C" fn(G, *const f32, *const f32, i64, M) -> c_int,
    pub graph_begin: unsafe extern "C" fn(G, *mut M) -> c_int,
    pub graph_end: unsafe extern "C" fn(G, M, *mut M) -> c_int,
    pub graph_launch: unsafe extern "C" fn(G, M) -> c_int,
    pub graph_free: unsafe extern "C" fn(M),
    pub cp_supported: unsafe extern "C" fn(i64) -> c_int,
    pub cp_conv1d: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, i64, i64, i64, i64, i64, *const f32, *const f32, *const f32, c_int, *mut f32) -> c_int,
    pub cp_conv2d: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, i64, i64, i64, i64, *const f32, *const f32, c_int, *mut f32) -> c_int,
    pub cp_ctx: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *mut f32) -> c_int,
    pub cp_stats: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *mut f32) -> c_int,
}

// SAFETY: function pointers into the silo library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo (None: no silo, or NS_SILO=0: the engine runs on the shared kernels)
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
                // SAFETY: the symbol is declared in frs.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(Silo {
            supported: sym!("ns_frs_supported"),
            gemv: sym!("ns_frs_gemv"),
            attn_scratch: sym!("ns_frs_attn_scratch"),
            attn: sym!("ns_frs_attn"),
            pos_add: sym!("ns_frs_pos_add"),
            flow_in: sym!("ns_frs_flow_in"),
            ring_push: sym!("ns_frs_ring_push"),
            dit_supported: sym!("ns_frs_dit_supported"),
            norm_mod: sym!("ns_frs_norm_mod"),
            mish_unfold: sym!("ns_frs_mish_unfold"),
            linear: sym!("ns_frs_linear"),
            dit_attn: sym!("ns_frs_dit_attn"),
            graph_begin: sym!("ns_frs_graph_begin"),
            graph_end: sym!("ns_frs_graph_end"),
            graph_launch: sym!("ns_frs_graph_launch"),
            graph_free: sym!("ns_frs_graph_free"),
            cp_supported: sym!("ns_frs_cp_supported"),
            cp_conv1d: sym!("ns_frs_cp_conv1d"),
            cp_conv2d: sym!("ns_frs_cp_conv2d"),
            cp_ctx: sym!("ns_frs_cp_ctx"),
            cp_stats: sym!("ns_frs_cp_stats"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}

