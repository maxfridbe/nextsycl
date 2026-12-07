//! The kernels this engine runs, bound from the audio kernel library by name: the products, conversions and oneDNN
//! convolutions of the MiniMax Music engine (`kernels/audio/minimaxmusic3/mm3.h`), AuK's leaky ReLU, axpy, row add, SiLU and guided Euler step (`auk.h`), and this engine's
//! own (`kernels/audio/dotstts/dts.h`): q / k's per-head norm and rotary positions, the cached attention of a few groups, the gated residual and adaptive layer norm
//! of rows in groups, the AudioVAE's causal anti-aliased SnakeBeta and its LSTM step.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type M = *mut c_void;
type P = *const c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub gemv: unsafe extern "C" fn(G, *const f32, i64, i64, P, c_int, *const f32, i64, *const f32, *mut f32, i64, c_int) -> c_int,
    pub to_half: unsafe extern "C" fn(G, *const f32, M, i64) -> c_int,
    pub bf16_to_float: unsafe extern "C" fn(G, *const u16, *mut f32, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub transpose: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub conv1d_lr: unsafe extern "C" fn(G, c_int, *const f32, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, i64, i64, *mut f32, i64) -> c_int,
    pub qk_rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, i64, *const f32, *const f32, f32, *const f32, i64) -> c_int,
    pub leaky: unsafe extern "C" fn(G, *mut f32, i64, f32) -> c_int,
    pub axpy: unsafe extern "C" fn(G, *mut f32, *const f32, i64, f32) -> c_int,
    pub add_row: unsafe extern "C" fn(G, *mut f32, *const f32, i64, i64) -> c_int,
    pub silu: unsafe extern "C" fn(G, *const f32, i64, *mut f32) -> c_int,
    pub euler: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, f32, f32) -> c_int,
    pub attn: unsafe extern "C" fn(G, *const f32, i64, P, P, i64, i64, i64, i64, i64, i64, i64, c_int, c_int, *mut f32) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, i64, i64, i64, i64, i64, c_int, M, M) -> c_int,
    pub ln_mod: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, i64, i64, i64, *const f32, i64, f32, *mut f32) -> c_int,
    pub aa_snake: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *const f32, *const f32, *const f32, i64, *mut f32) -> c_int,
    pub lstm_step: unsafe extern "C" fn(G, *const f32, *const f32, i64, *const f32, *mut f32, *mut f32) -> c_int,
    pub clamp: unsafe extern "C" fn(G, *mut f32, i64, f32, f32) -> c_int,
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
                // SAFETY: the symbol is declared in mm3.h / auk.h / dts.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            gemv: sym!("ns_audio_mm3_gemv"),
            to_half: sym!("ns_audio_mm3_to_half"),
            bf16_to_float: sym!("ns_audio_mm3_bf16_to_float"),
            add: sym!("ns_audio_mm3_add"),
            transpose: sym!("ns_audio_mm3_transpose"),
            conv1d_lr: sym!("ns_audio_mm3_conv1d_lr"),
            qk_rope: sym!("ns_audio_dts_qk_rope"),
            leaky: sym!("ns_audio_auk_leaky"),
            axpy: sym!("ns_audio_auk_axpy"),
            add_row: sym!("ns_audio_auk_add_row"),
            silu: sym!("ns_audio_auk_silu_f32"),
            euler: sym!("ns_audio_auk_euler"),
            attn: sym!("ns_audio_dts_attn"),
            kv_store: sym!("ns_audio_dts_kv_store"),
            ln_mod: sym!("ns_audio_dts_ln_mod"),
            aa_snake: sym!("ns_audio_dts_aa_snake"),
            lstm_step: sym!("ns_audio_dts_lstm_step"),
            clamp: sym!("ns_audio_dts_clamp"),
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

/// The silo's kernels (kernels/audio/dotstts/silo/dtss.h, dist/silo/libnextsycl-dotstts.so), when it is there: a patch as
/// two recorded graphs, every position read from device memory
#[allow(clippy::type_complexity)]
pub struct Silo {
    pub supported: unsafe extern "C" fn(i64, i64, i64) -> c_int,
    pub qk_rope_store:
        unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, i64, *const f32, *const f32, f32, *const f32, *const i32, i64, M, M, i64, c_int) -> c_int,
    pub attn: unsafe extern "C" fn(G, *const f32, i64, P, P, i64, i64, i64, i64, i64, i64, *const i32, c_int, c_int, M, c_int) -> c_int,
    pub ln_mod: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, i64, i64, i64, *const f32, i64, f32, M) -> c_int,
    pub linear: unsafe extern "C" fn(G, P, i64, i64, P, i64, *const f32, M, c_int, c_int) -> c_int,
    pub block_in: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, M) -> c_int,
    pub stage: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, i64, M) -> c_int,
    pub update: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, c_int, f32, f32, f32, f32, *const f32, f32, M) -> c_int,
    pub pe_in: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, *const f32, i64) -> c_int,
    pub split: unsafe extern "C" fn(G, *const f32, i64, i64, i64, M, *mut f32) -> c_int,
    pub combine: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, *const f32, *mut f32, i64, c_int) -> c_int,
    pub pos_add: unsafe extern "C" fn(G, *mut i32, i32, i32, i32) -> c_int,
    pub graph_begin: unsafe extern "C" fn(G, *mut M) -> c_int,
    pub graph_end: unsafe extern "C" fn(G, M, *mut M) -> c_int,
    pub graph_launch: unsafe extern "C" fn(G, M) -> c_int,
    pub graph_free: unsafe extern "C" fn(M),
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
                // SAFETY: the symbol is declared in dtss.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(Silo {
            supported: sym!("ns_dtss_supported"),
            qk_rope_store: sym!("ns_dtss_qk_rope_store"),
            attn: sym!("ns_dtss_attn"),
            ln_mod: sym!("ns_dtss_ln_mod"),
            linear: sym!("ns_dtss_linear"),
            block_in: sym!("ns_dtss_block_in"),
            stage: sym!("ns_dtss_stage"),
            update: sym!("ns_dtss_update"),
            pe_in: sym!("ns_dtss_pe_in"),
            split: sym!("ns_dtss_split"),
            combine: sym!("ns_dtss_combine"),
            pos_add: sym!("ns_dtss_pos_add"),
            graph_begin: sym!("ns_dtss_graph_begin"),
            graph_end: sym!("ns_dtss_graph_end"),
            graph_launch: sym!("ns_dtss_graph_launch"),
            graph_free: sym!("ns_dtss_graph_free"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}
