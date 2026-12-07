//! The kernels this engine runs, bound from the audio kernel library by name: its own (`kernels/audio/seedvc/sv.h`: the DiT's
//! time-modulated RMS norm, SwiGLU, the row concatenations, the group norm over a signal, the pitch network's pooling and transposed
//! convolution, BigVGAN's anti-aliased SnakeBeta); the dense convolutions on oneDNN, the half conversion, the add, the guided Euler
//! step and the transpose from the MiniMax Music engine's (`mm3.h`), the interleaved rotary and the leaky ReLU from the CosyVoice3
//! engine's (`cv.h`), SiLU from Qwen3-TTS's (`q3t.h`) - kernels another engine owns are called, never changed.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub rms_ada: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *const f32, f32, *mut c_void) -> c_int,
    pub swiglu: unsafe extern "C" fn(G, *const c_void, i64, i64, *mut c_void) -> c_int,
    pub cat2: unsafe extern "C" fn(G, *const f32, i64, *const f32, i64, i64, *mut c_void, c_int) -> c_int,
    pub cat3_row: unsafe extern "C" fn(G, *const f32, i64, *const f32, i64, *const f32, i64, i64, *mut f32) -> c_int,
    pub step_in: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, *mut f32) -> c_int,
    pub gn_mish: unsafe extern "C" fn(G, *mut f32, i64, i64, *const f32, *const f32, f32, *mut f32) -> c_int,
    pub avgpool2: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *mut f32) -> c_int,
    pub convt2: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, i64, *const f32, *mut f32) -> c_int,
    pub aa_snake: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, *const f32, *const f32, *const f32, *mut f32) -> c_int,
    pub rope_il: unsafe extern "C" fn(G, *mut c_void, i64, i64, i64, i64, i64, *const f32) -> c_int,
    pub lrelu: unsafe extern "C" fn(G, *mut f32, i64, f32) -> c_int,
    pub avg3: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, *mut f32) -> c_int,
    pub conv1d_lr: unsafe extern "C" fn(G, c_int, *const f32, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, i64, i64, *mut f32, i64) -> c_int,
    pub to_half: unsafe extern "C" fn(G, *const f32, *mut c_void, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub cfg_step: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, f32, f32) -> c_int,
    pub transpose: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub silu: unsafe extern "C" fn(G, *mut f32, i64) -> c_int,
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
                // SAFETY: the symbol is declared in sv.h / cv.h / mm3.h / q3t.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            rms_ada: sym!("ns_audio_sv_rms_ada"),
            swiglu: sym!("ns_audio_sv_swiglu"),
            cat2: sym!("ns_audio_sv_cat2"),
            cat3_row: sym!("ns_audio_sv_cat3_row"),
            step_in: sym!("ns_audio_sv_step_in"),
            gn_mish: sym!("ns_audio_sv_gn_mish"),
            avgpool2: sym!("ns_audio_sv_avgpool2"),
            convt2: sym!("ns_audio_sv_convt2"),
            aa_snake: sym!("ns_audio_sv_aa_snake"),
            rope_il: sym!("ns_audio_cv_rope_il"),
            lrelu: sym!("ns_audio_cv_lrelu"),
            avg3: sym!("ns_audio_cv_avg3"),
            conv1d_lr: sym!("ns_audio_mm3_conv1d_lr"),
            to_half: sym!("ns_audio_mm3_to_half"),
            add: sym!("ns_audio_mm3_add"),
            cfg_step: sym!("ns_audio_mm3_cfg_step"),
            transpose: sym!("ns_audio_mm3_transpose"),
            silu: sym!("ns_audio_q3t_silu"),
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
