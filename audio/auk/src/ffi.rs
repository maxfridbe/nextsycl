//! The kernels this engine runs, bound from the audio kernel library by name: its own (`kernels/audio/auk/auk.h`: the
//! flow transformer's adaptive norm and positional convolution, the decoder's anti-aliased SnakeBeta) and, as they are,
//! the MiniMax Music engine's convolutions, conversions and transposes (`kernels/audio/minimaxmusic3/mm3.h`). Products,
//! norms, rotary positions and attention come through `nextsycl_diffusion::kernels::Nsd`.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;
type M = *mut c_void;
type P = *const c_void;

#[allow(clippy::type_complexity)]
pub struct Api {
    pub to_half: unsafe extern "C" fn(G, *const f32, M, i64) -> c_int,
    pub bf16_to_half: unsafe extern "C" fn(G, *const u16, M, i64) -> c_int,
    pub bf16_to_float: unsafe extern "C" fn(G, *const u16, *mut f32, i64) -> c_int,
    pub add: unsafe extern "C" fn(G, *mut f32, *const f32, i64) -> c_int,
    pub transpose: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub conv1d_lr: unsafe extern "C" fn(G, c_int, *const f32, i64, i64, i64, *const f32, i64, i64, *const f32, i64, i64, i64, i64, *mut f32, i64) -> c_int,
    pub adaln: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, *const f32, f32, M, c_int) -> c_int,
    pub gconv: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, *const f32, *const f32, c_int, *mut f32) -> c_int,
    pub ln_acc: unsafe extern "C" fn(G, P, c_int, i64, i64, f32, f32, *mut f32, c_int) -> c_int,
    pub pool2: unsafe extern "C" fn(G, *const f32, i64, i64, *mut f32) -> c_int,
    pub aa_snake: unsafe extern "C" fn(G, *const f32, i64, i64, i64, *const f32, *const f32, *const f32, *const f32, *mut f32) -> c_int,
    pub leaky: unsafe extern "C" fn(G, *mut f32, i64, f32) -> c_int,
    pub axpy: unsafe extern "C" fn(G, *mut f32, *const f32, i64, f32) -> c_int,
    pub add_row: unsafe extern "C" fn(G, *mut f32, *const f32, i64, i64) -> c_int,
    pub silu_half: unsafe extern "C" fn(G, *const f32, i64, M) -> c_int,
    pub silu_f32: unsafe extern "C" fn(G, *const f32, i64, *mut f32) -> c_int,
    pub euler: unsafe extern "C" fn(G, *mut f32, *const f32, *const f32, i64, f32, f32) -> c_int,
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
                // SAFETY: the symbol is declared in auk.h / mm3.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            to_half: sym!("ns_audio_mm3_to_half"),
            bf16_to_half: sym!("ns_audio_mm3_bf16_to_half"),
            bf16_to_float: sym!("ns_audio_mm3_bf16_to_float"),
            add: sym!("ns_audio_mm3_add"),
            transpose: sym!("ns_audio_mm3_transpose"),
            conv1d_lr: sym!("ns_audio_mm3_conv1d_lr"),
            adaln: sym!("ns_audio_auk_adaln"),
            gconv: sym!("ns_audio_auk_gconv"),
            ln_acc: sym!("ns_audio_auk_ln_acc"),
            pool2: sym!("ns_audio_auk_pool2"),
            aa_snake: sym!("ns_audio_auk_aa_snake"),
            leaky: sym!("ns_audio_auk_leaky"),
            axpy: sym!("ns_audio_auk_axpy"),
            add_row: sym!("ns_audio_auk_add_row"),
            silu_half: sym!("ns_audio_auk_silu_half"),
            silu_f32: sym!("ns_audio_auk_silu_f32"),
            euler: sym!("ns_audio_auk_euler"),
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

/// The silo's kernels (kernels/audio/auk/silo/aks.h, dist/silo/libnextsycl-auk.so), when it is there
pub struct Silo {
    pub gconv_supported: unsafe extern "C" fn(i64, i64, i64) -> c_int,
    pub gconv: unsafe extern "C" fn(G, *const f32, i64, i64, i64, i64, *const f32, *const f32, c_int, *mut f32) -> c_int,
    pub attn_short_supported: unsafe extern "C" fn(i64, i64) -> c_int,
    pub attn_short: unsafe extern "C" fn(G, P, P, P, i64, i64, i64, i64, i64, M) -> c_int,
    pub gate_adaln_supported: unsafe extern "C" fn(i64) -> c_int,
    pub gate_adaln: unsafe extern "C" fn(G, *mut f32, P, c_int, *const f32, i64, i64, *const f32, *const f32, f32, M) -> c_int,
    pub qk_rope_supported: unsafe extern "C" fn(i64, i64) -> c_int,
    pub qk_rope: unsafe extern "C" fn(G, M, i64, i64, i64, i64, i64, *const f32, *const f32, *const f32, *const f32, f32, *const f32) -> c_int,
    pub quant_rows: unsafe extern "C" fn(G, *const f32, i64, i64, M, *mut f32) -> c_int,
}

// SAFETY: function pointers into the silo library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo (None: the shared kernels alone)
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
                // SAFETY: the symbol is declared in aks.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(Silo {
            gconv_supported: sym!("ns_aks_gconv_supported"),
            gconv: sym!("ns_aks_gconv"),
            attn_short_supported: sym!("ns_aks_attn_short_supported"),
            attn_short: sym!("ns_aks_attn_short"),
            gate_adaln_supported: sym!("ns_aks_gate_adaln_supported"),
            gate_adaln: sym!("ns_aks_gate_adaln"),
            qk_rope_supported: sym!("ns_aks_qk_rope_supported"),
            qk_rope: sym!("ns_aks_qk_rope"),
            quant_rows: sym!("ns_aks_quant_rows"),
        }))
    })
    .as_ref()
    .map(|s| s.as_ref())
    .map_err(|e| nextsycl_core::Error(e.clone()))
}

/// Whether the silo takes a grouped convolution of these sizes (false without the silo)
pub fn gconv_supported(c: usize, groups: usize, k: usize) -> bool {
    // SAFETY: a pure check of three numbers.
    silo().ok().flatten().is_some_and(|s| unsafe { (s.gconv_supported)(c as i64, groups as i64, k as i64) } == 1)
}
