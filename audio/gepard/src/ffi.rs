//! The kernels this engine runs, bound from the audio kernel library by name: the language model's products, cache
//! stores, conversions, the oneDNN convolutions and the blends on the MiniMax Music engine's (`kernels/audio/minimaxmusic3/mm3.h`),
//! the per-head norm with rotary positions on FireRedTTS3's (`kernels/audio/fireredtts3/fr.h`), and the gated attention of
//! head 256 and the NanoCodec's pieces on this engine's own (`kernels/audio/gepard/gp.h`).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type M = *mut c_void;
type P = *const c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub gemv: unsafe extern "C" fn(G, *const f32, i64, i64, P, c_int, *const f32, i64, *const f32, *mut f32, i64, c_int) -> c_int,
    pub kv_store: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, i64, i64, i64, i64, i64, M, M) -> c_int,
    pub to_half: unsafe extern "C" fn(G, *const f32, M, i64) -> c_int,
    pub bf16_to_float: unsafe extern "C" fn(G, *const u16, *mut f32, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub blend: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, f32, f32) -> c_int,
    pub conv1d_lr: unsafe extern "C" fn(G, c_int, *const f32, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, i64, i64, *mut f32, i64) -> c_int,
    pub qk_rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, *const f32, f32, *const f32, i64) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, *const f32, *const f32, i64, P, P, i64, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    pub half_snake: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, *const f32) -> c_int,
    pub up: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, i64, i64, i64, *const f32, *mut f32) -> c_int,
    pub pad_rep: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, *mut f32) -> c_int,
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
                // SAFETY: the symbol is declared in mm3.h / fr.h / gp.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            gemv: sym!("ns_audio_mm3_gemv"),
            kv_store: sym!("ns_audio_mm3_kv_store"),
            to_half: sym!("ns_audio_mm3_to_half"),
            bf16_to_float: sym!("ns_audio_mm3_bf16_to_float"),
            add: sym!("ns_audio_mm3_add"),
            blend: sym!("ns_audio_mm3_blend"),
            conv1d_lr: sym!("ns_audio_mm3_conv1d_lr"),
            qk_rope: sym!("ns_audio_fr_qk_rope"),
            attn_scratch: sym!("ns_audio_gp_attn_scratch"),
            attn: sym!("ns_audio_gp_attn"),
            half_snake: sym!("ns_audio_gp_half_snake"),
            up: sym!("ns_audio_gp_up"),
            pad_rep: sym!("ns_audio_gp_pad_rep"),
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

/// The silo's kernels (kernels/audio/gepard/silo/gps.h, dist/silo/libnextsycl-gepard.so), when it is there: a frame's step
/// in fused kernels, recorded as a graph
#[allow(clippy::type_complexity)]
pub struct Silo {
    pub supported: unsafe extern "C" fn(i64, i64, i64) -> c_int,
    pub gemv: unsafe extern "C" fn(G, *const f32, i64, i64, P, i64, *const f32, *mut f32, i64, c_int, *const f32, f32) -> c_int,
    pub attn_scratch: unsafe extern "C" fn(i64, i64) -> i64,
    pub attn: unsafe extern "C" fn(G, *mut f32, i64, i64, *const f32, *const f32, f32, *const f32, *const i32, M, M, i64, *mut f32, *mut f32) -> c_int,
    pub pos_add: unsafe extern "C" fn(G, *mut i32, i32) -> c_int,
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
                // SAFETY: the symbol is declared in gps.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(Silo {
            supported: sym!("ns_gps_supported"),
            gemv: sym!("ns_gps_gemv"),
            attn_scratch: sym!("ns_gps_attn_scratch"),
            attn: sym!("ns_gps_attn"),
            pos_add: sym!("ns_gps_pos_add"),
            graph_begin: sym!("ns_gps_graph_begin"),
            graph_end: sym!("ns_gps_graph_end"),
            graph_launch: sym!("ns_gps_graph_launch"),
            graph_free: sym!("ns_gps_graph_free"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}
