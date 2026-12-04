//! The speaker encoders' kernels, bound from the audio kernel library by name (`kernels/audio/speakerenc/spk.h`).

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub supported: unsafe extern "C" fn(i64) -> c_int,
    pub conv1d: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, i64, i64, i64, i64, i64, *const f32, *const f32, *const f32, c_int, c_int, *mut f32) -> c_int,
    pub conv2d: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, i64, i64, i64, i64, *const f32, *const f32, c_int, *mut f32) -> c_int,
    pub ctx: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *mut f32) -> c_int,
    pub stats: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *mut f32) -> c_int,
    pub add: unsafe extern "C" fn(G, *const f32, *const f32, i64, *mut f32) -> c_int,
    pub se_res: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, *mut f32) -> c_int,
    pub tmean: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub softmax: unsafe extern "C" fn(G, *mut f32, i64, i64) -> c_int,
    pub wstats: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, *mut f32) -> c_int,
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
                    return Err(format!("{} is not in the kernel library (the speaker encoders run on the audio library, rebuilt: ./build.sh kernels)", $name));
                }
                // SAFETY: the symbol is declared in spk.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            supported: sym!("ns_audio_spk_supported"),
            conv1d: sym!("ns_audio_spk_conv1d"),
            conv2d: sym!("ns_audio_spk_conv2d"),
            ctx: sym!("ns_audio_spk_ctx"),
            stats: sym!("ns_audio_spk_stats"),
            add: sym!("ns_audio_spk_add"),
            se_res: sym!("ns_audio_spk_se_res"),
            tmean: sym!("ns_audio_spk_tmean"),
            softmax: sym!("ns_audio_spk_softmax"),
            wstats: sym!("ns_audio_spk_wstats"),
        })
    })
    .as_ref()
    .map_err(|e| nextsycl_core::Error(e.clone()))
}

pub fn check(rc: c_int, what: &str) -> nextsycl_core::Result<()> {
    if rc == 0 {
        return Ok(());
    }
    let why = nextsycl_core::api().map(|a| a.error()).unwrap_or_default();
    Err(nextsycl_core::Error(format!("{what}: {why}")))
}
