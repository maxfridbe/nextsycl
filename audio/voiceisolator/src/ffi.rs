//! This engine's own C ABI (`kernels/audio/voiceisolator/vi.h`), bound from the audio kernel library by name, and its
//! silo's (`kernels/audio/voiceisolator/silo/vis.h`, `dist/silo/libnextsycl-voiceisolator.so`) when it is there.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type P = *const f32;
type M = *mut f32;
type I = *const i32;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub gemm: unsafe extern "C" fn(G, c_int, i64, i64, i64, P, i64, i64, P, i64, i64, M, i64, i64, f32, i64) -> c_int,
    pub fill_bias: unsafe extern "C" fn(G, M, i64, i64, i64, i64, i64, P, i64) -> c_int,
    pub layer_norm: unsafe extern "C" fn(G, P, i64, i64, i64, P, P, i64, f32, P, P, M, i64) -> c_int,
    pub band_in: unsafe extern "C" fn(G, P, i64, i64, i64, I, P, P, i64, f32, M) -> c_int,
    pub rope: unsafe extern "C" fn(G, M, i64, i64, i64, i64, i64, i64, P) -> c_int,
    pub softmax: unsafe extern "C" fn(G, M, i64, i64, i64, f32, c_int) -> c_int,
    pub exclusive: unsafe extern "C" fn(G, M, i64, P, i64, i64, i64, i64) -> c_int,
    pub attention_short: unsafe extern "C" fn(G, P, i64, i64, M, i64, i64, i64, i64, i64, i64, i64, i64, i64, f32, c_int) -> c_int,
    pub gelu: unsafe extern "C" fn(G, M, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, M, i64, P, i64, i64, i64) -> c_int,
    pub conv_silu: unsafe extern "C" fn(G, P, i64, i64, P, P, i64, i64, i64, i64, i64, i64, c_int, P, M, i64) -> c_int,
    pub conv_tail: unsafe extern "C" fn(G, P, i64, i64, i64, i64, i64, i64, i64, i64, M) -> c_int,
    pub scan: unsafe extern "C" fn(G, P, i64, P, i64, P, i64, i64, P, i64, P, P, i64, i64, i64, i64, i64, i64, i64, i64, c_int, P, M, i64, M, i64)
                                   -> c_int,
    pub gather_raw: unsafe extern "C" fn(G, P, i64, i64, i64, i64, I, M) -> c_int,
}

// SAFETY: function pointers into the library, which stays loaded for the process.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

/// The table, bound once (an error when the library lacks a symbol: an older build)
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
                // SAFETY: the symbol is declared in vi.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            gemm: sym!("ns_audio_vi_gemm"),
            fill_bias: sym!("ns_audio_vi_fill_bias"),
            layer_norm: sym!("ns_audio_vi_layer_norm"),
            band_in: sym!("ns_audio_vi_band_in"),
            rope: sym!("ns_audio_vi_rope"),
            softmax: sym!("ns_audio_vi_softmax"),
            exclusive: sym!("ns_audio_vi_exclusive"),
            attention_short: sym!("ns_audio_vi_attention_short"),
            gelu: sym!("ns_audio_vi_gelu"),
            add: sym!("ns_audio_vi_add"),
            conv_silu: sym!("ns_audio_vi_conv_silu"),
            conv_tail: sym!("ns_audio_vi_conv_tail"),
            scan: sym!("ns_audio_vi_scan"),
            gather_raw: sym!("ns_audio_vi_gather_raw"),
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

/// The silo's products (kernels/audio/voiceisolator/silo/vis.h, dist/silo/libnextsycl-voiceisolator.so), when it is
/// there: oneMKL's XMX compute modes for the `precision` option
pub struct Silo {
    pub supported: unsafe extern "C" fn(c_int) -> c_int,
    #[allow(clippy::type_complexity)]
    pub gemm: unsafe extern "C" fn(G, c_int, c_int, i64, i64, i64, P, i64, i64, P, i64, i64, M, i64, i64, f32, i64) -> c_int,
}

// SAFETY: function pointers into the silo library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo (None: float32 products on the vector units only)
pub fn silo() -> nextsycl_core::Result<Option<&'static Silo>> {
    static SILO: OnceLock<std::result::Result<Option<Silo>, String>> = OnceLock::new();
    SILO.get_or_init(|| {
        let Some(lib) = nextsycl_core::silo("voiceisolator").map_err(|e| e.0)? else { return Ok(None) };
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{}: no {} (rebuild it: ./build.sh kernels)", lib.path.display(), $name));
                }
                // SAFETY: the symbol is declared in vis.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(Silo { supported: sym!("ns_vis_supported"), gemm: sym!("ns_vis_gemm") }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}
