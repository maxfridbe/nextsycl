//! The kernels this engine runs, bound from the audio kernel library by name: the backbone's cached decode on the
//! MiniMax Music engine's (`kernels/audio/minimaxmusic3/mm3.h`: small-batch products, attention against a half cache,
//! summed embeddings, the guided Euler step, convolutions, transposes), the per-head RoPE and the flow's bidirectional
//! attention on the Breeze TTS 2 engine's (`kernels/audio/breezetts2/bz2.h`), layer-scaled residuals on the Qwen3-TTS
//! engine's (`kernels/audio/qwen3tts/q3t.h`), and the codec's ALiBi attention, strided-row norm and padding and the
//! flow's input rows on its own (`kernels/audio/voxtraltts/vxt.h`).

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
    pub embed: unsafe extern "C" fn(G, P, i64, *const i32, c_int, f32, *mut f32, i64, c_int) -> c_int,
    pub to_half: unsafe extern "C" fn(G, *const f32, M, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub cfg_step: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, f32, f32) -> c_int,
    pub transpose: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub conv1d_lr: unsafe extern "C" fn(G, c_int, *const f32, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, i64, i64, *mut f32, i64) -> c_int,
    pub head_norm_rope: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, i64, i64, *const f32, f32, *const f32, i64) -> c_int,
    pub attn_window: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, i64, i64, i64, i64, i64, f32, *mut f32) -> c_int,
    pub scale_add: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, i64) -> c_int,
    pub alibi_attn: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, i64, i64, i64, i64, *mut f32) -> c_int,
    pub rms_rows: unsafe extern "C" fn(G, *mut f32, i64, i64, i64, *const f32, f32) -> c_int,
    pub pad_left: unsafe extern "C" fn(G, *const f32, i64, i64, i64, c_int, *mut f32) -> c_int,
    pub fm_rows: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, *mut f32) -> c_int,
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
                // SAFETY: the symbol is declared in mm3.h / bz2.h / q3t.h / vxt.h with the field's signature.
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
            embed: sym!("ns_audio_mm3_embed"),
            to_half: sym!("ns_audio_mm3_to_half"),
            add: sym!("ns_audio_mm3_add"),
            cfg_step: sym!("ns_audio_mm3_cfg_step"),
            transpose: sym!("ns_audio_mm3_transpose"),
            conv1d_lr: sym!("ns_audio_mm3_conv1d_lr"),
            head_norm_rope: sym!("ns_audio_bz2_head_norm_rope"),
            attn_window: sym!("ns_audio_bz2_attn_window"),
            scale_add: sym!("ns_audio_q3t_scale_add"),
            alibi_attn: sym!("ns_audio_vxt_alibi_attn"),
            rms_rows: sym!("ns_audio_vxt_rms_rows"),
            pad_left: sym!("ns_audio_vxt_pad_left"),
            fm_rows: sym!("ns_audio_vxt_fm_rows"),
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

/// The enrolment kernels (kernels/audio/voxtraltts/silo/vxf.h, the silo dist/silo/libnextsycl-voxtraltts.so): the
/// codec decoder's forward pass with its activations kept, its backward pass, and the STFT / mel losses, float32
#[allow(clippy::type_complexity)]
pub struct Vxf {
    pub supported: unsafe extern "C" fn(i64, i64) -> c_int,
    pub gemm: unsafe extern "C" fn(G, c_int, c_int, i64, i64, i64, f32, *const f32, i64, *const f32, i64, f32, *mut f32, i64, c_int) -> c_int,
    pub rms: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, f32, *mut f32, i64, *mut f32) -> c_int,
    pub rms_bwd: unsafe extern "C" fn(G, *const f32, i64, *const f32, i64, i64, i64, *const f32, *const f32, *mut f32, i64, c_int) -> c_int,
    pub attn: unsafe extern "C" fn(G, *const f32, i64, *const f32, i64, *const f32, i64, i64, i64, i64, i64, *mut f32, *mut f32) -> c_int,
    pub attn_bwd: unsafe extern "C" fn(G, *const f32, *const f32, i64, *const f32, i64, *const f32, i64, *const f32, i64, i64, i64, i64, *mut f32, *mut f32,
                                       i64, *mut f32, i64, *mut f32, i64) -> c_int,
    pub swiglu: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub swiglu_bwd: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, *mut f32) -> c_int,
    pub scale_add: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, i64, *mut f32) -> c_int,
    pub scale: unsafe extern "C" fn(G, *const f32, *const f32, i64, i64, *mut f32) -> c_int,
    pub unfold: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, c_int, *mut f32) -> c_int,
    pub fold: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, c_int, *mut f32) -> c_int,
    pub up_fold: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, *mut f32) -> c_int,
    pub up_unfold: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, *mut f32) -> c_int,
    pub frames: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, i64, *mut f32) -> c_int,
    pub frames_bwd: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, i64, *mut f32, c_int) -> c_int,
    pub mag: unsafe extern "C" fn(G, *const f32, *const f32, i64, f32, *mut f32) -> c_int,
    pub mag_bwd: unsafe extern "C" fn(G, *const f32, *const f32, *const f32, i64, f32, *mut f32, *mut f32) -> c_int,
    pub sum: unsafe extern "C" fn(G, c_int, *const f32, *const f32, i64, f32, *mut f32) -> c_int,
    pub grad: unsafe extern "C" fn(G, c_int, *const f32, *const f32, i64, f32, f32, *mut f32, c_int) -> c_int,
    pub log: unsafe extern "C" fn(G, *const f32, i64, f32, *mut f32) -> c_int,
    pub argmin: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, *mut i32) -> c_int,
}

// SAFETY: function pointers into the silo library, which stays loaded for the process.
unsafe impl Send for Vxf {}
unsafe impl Sync for Vxf {}

/// The enrolment kernels (an error without the silo: enrolment has no shared fallback)
pub fn vxf() -> nextsycl_core::Result<&'static Vxf> {
    static VXF: OnceLock<std::result::Result<Vxf, String>> = OnceLock::new();
    VXF.get_or_init(|| {
        let lib = nextsycl_core::silo("voxtraltts").map_err(|e| e.0)?
            .ok_or("Voxtral's enrolment runs on the voxtraltts silo (dist/silo/libnextsycl-voxtraltts.so: ./build.sh kernels; not with NS_SILO=0)")?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!("{}: no {} (rebuild it: ./build.sh kernels)", lib.path.display(), $name));
                }
                // SAFETY: the symbol is declared in vxf.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Vxf {
            supported: sym!("ns_audio_vxt_fit_supported"),
            gemm: sym!("ns_audio_vxt_fit_gemm"),
            rms: sym!("ns_audio_vxt_fit_rms"),
            rms_bwd: sym!("ns_audio_vxt_fit_rms_bwd"),
            attn: sym!("ns_audio_vxt_fit_attn"),
            attn_bwd: sym!("ns_audio_vxt_fit_attn_bwd"),
            swiglu: sym!("ns_audio_vxt_fit_swiglu"),
            swiglu_bwd: sym!("ns_audio_vxt_fit_swiglu_bwd"),
            scale_add: sym!("ns_audio_vxt_fit_scale_add"),
            scale: sym!("ns_audio_vxt_fit_scale"),
            unfold: sym!("ns_audio_vxt_fit_unfold"),
            fold: sym!("ns_audio_vxt_fit_fold"),
            up_fold: sym!("ns_audio_vxt_fit_up_fold"),
            up_unfold: sym!("ns_audio_vxt_fit_up_unfold"),
            frames: sym!("ns_audio_vxt_fit_frames"),
            frames_bwd: sym!("ns_audio_vxt_fit_frames_bwd"),
            mag: sym!("ns_audio_vxt_fit_mag"),
            mag_bwd: sym!("ns_audio_vxt_fit_mag_bwd"),
            sum: sym!("ns_audio_vxt_fit_sum"),
            grad: sym!("ns_audio_vxt_fit_grad"),
            log: sym!("ns_audio_vxt_fit_log"),
            argmin: sym!("ns_audio_vxt_fit_argmin"),
        })
    })
    .as_ref()
    .map_err(|e| nextsycl_core::Error(e.clone()))
}
