//! The kernels this engine runs, bound from the audio kernel library by name: its own (`kernels/audio/cosyvoice/cv.h`: the adaLN
//! norm, the interleaved rotary, the grouped causal convolution, the FSMN memory and the vocoder's small steps); the dense
//! convolutions on oneDNN, the half conversion, the add, the guided Euler step and the transpose from the MiniMax Music engine's
//! (`mm3.h`), SiLU from Qwen3-TTS's (`q3t.h`), the rotary positions and Snake from VoxCPM2's (`vcp.h`) - kernels another engine
//! owns are called, never changed.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub ln_mod: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *const f32, f32, *mut c_void) -> c_int,
    pub rope_il: unsafe extern "C" fn(G, *mut c_void, i64, i64, i64, i64, i64, *const f32) -> c_int,
    pub dit_in: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, *const f32, i64, *mut c_void) -> c_int,
    pub gconv_mish: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, i64, *const f32, *const f32, *const f32, *mut f32) -> c_int,
    pub fsmn: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, *const f32, *mut f32) -> c_int,
    pub lrelu_up: unsafe extern "C" fn(G, *const f32, i64, i64, i64, f32, *mut f32) -> c_int,
    pub lrelu: unsafe extern "C" fn(G, *mut f32, i64, f32) -> c_int,
    pub elu: unsafe extern "C" fn(G, *mut f32, i64) -> c_int,
    pub avg3: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, *mut f32) -> c_int,
    pub reflect_front: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub f0_head: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, f32, *mut f32) -> c_int,
    pub repeat2: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub istft16: unsafe extern "C" fn(G, *const f32, i64, f32, *mut f32) -> c_int,
    pub conv1d_lr: unsafe extern "C" fn(G, c_int, *const f32, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, i64, i64, *mut f32, i64) -> c_int,
    pub to_half: unsafe extern "C" fn(G, *const f32, *mut c_void, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub cfg_step: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, f32, f32) -> c_int,
    pub transpose: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub silu: unsafe extern "C" fn(G, *mut f32, i64) -> c_int,
    pub rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, *const f32, i64) -> c_int,
    pub snake: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *mut f32) -> c_int,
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
                // SAFETY: the symbol is declared in cv.h / mm3.h / q3t.h / vcp.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            ln_mod: sym!("ns_audio_cv_ln_mod"),
            rope_il: sym!("ns_audio_cv_rope_il"),
            dit_in: sym!("ns_audio_cv_dit_in"),
            gconv_mish: sym!("ns_audio_cv_gconv_mish"),
            fsmn: sym!("ns_audio_cv_fsmn"),
            lrelu_up: sym!("ns_audio_cv_lrelu_up"),
            lrelu: sym!("ns_audio_cv_lrelu"),
            elu: sym!("ns_audio_cv_elu"),
            avg3: sym!("ns_audio_cv_avg3"),
            reflect_front: sym!("ns_audio_cv_reflect_front"),
            f0_head: sym!("ns_audio_cv_f0_head"),
            repeat2: sym!("ns_audio_cv_repeat2"),
            istft16: sym!("ns_audio_cv_istft16"),
            conv1d_lr: sym!("ns_audio_mm3_conv1d_lr"),
            to_half: sym!("ns_audio_mm3_to_half"),
            add: sym!("ns_audio_mm3_add"),
            cfg_step: sym!("ns_audio_mm3_cfg_step"),
            transpose: sym!("ns_audio_mm3_transpose"),
            silu: sym!("ns_audio_q3t_silu"),
            rope: sym!("ns_audio_vcp_rope"),
            snake: sym!("ns_audio_vcp_snake"),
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
