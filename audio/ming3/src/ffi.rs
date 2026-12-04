//! The kernels this engine runs, bound from the audio kernel library by name: the products, the attention with 64-wide
//! heads, the caches' store, the vocoder head's spectrum and the flow transformer's rows on this engine's own
//! (`kernels/audio/ming3/mg3.h`); the half conversion, the add and the guided Euler step from the MiniMax Music
//! engine's (`mm3.h`), SiLU from Qwen3-TTS's (`q3t.h`), the rotary positions and the short-group attention from
//! VoxCPM2's (`vcp.h`) - kernels another engine owns are called, never changed.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub gemv: unsafe extern "C" fn(G, *const f32, i64, i64, P, i64, *const f32, *mut f32, i64, c_int) -> c_int,
    pub attn: unsafe extern "C" fn(G, *const f32, i64, *const f32, *const f32, i64, i64, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    pub istft_prep: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub dit_rows: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *const f32, i64, *mut f32) -> c_int,
    pub agg_rows: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, *mut f32) -> c_int,
    pub add_row: unsafe extern "C" fn(G, *const f32, *const f32, i64, *mut f32) -> c_int,
    pub to_half: unsafe extern "C" fn(G, *const f32, *mut c_void, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub cfg_step: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, f32, f32) -> c_int,
    pub silu: unsafe extern "C" fn(G, *mut f32, i64) -> c_int,
    pub rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, *const f32, i64) -> c_int,
    pub local_attn: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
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
                // SAFETY: the symbol is declared in mg3.h / mm3.h / q3t.h / vcp.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            gemv: sym!("ns_audio_mg3_gemv"),
            attn: sym!("ns_audio_mg3_attn"),
            kv_store: sym!("ns_audio_mg3_kv_store"),
            istft_prep: sym!("ns_audio_mg3_istft_prep"),
            dit_rows: sym!("ns_audio_mg3_dit_rows"),
            agg_rows: sym!("ns_audio_mg3_agg_rows"),
            add_row: sym!("ns_audio_mg3_add_row"),
            to_half: sym!("ns_audio_mm3_to_half"),
            add: sym!("ns_audio_mm3_add"),
            cfg_step: sym!("ns_audio_mm3_cfg_step"),
            silu: sym!("ns_audio_q3t_silu"),
            rope: sym!("ns_audio_vcp_rope"),
            local_attn: sym!("ns_audio_vcp_local_attn"),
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
