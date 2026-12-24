//! The kernels this engine binds beyond the shared diffusion ones (nsd, `nextsycl_diffusion::kernels`): its silo
//! (kernels/audio/mosssfx/silo/msfxs.h, dist/silo/libnextsycl-mosssfx.so), the DAC decoder's convolutions on oneDNN.
//! Without the silo (or with NS_SILO=0) the decoder runs on the shared kernels' plain convolution loops.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type G = *mut c_void;

/// The silo's ops
pub struct Silo {
    pub supported: unsafe extern "C" fn(G) -> c_int,
    #[allow(clippy::type_complexity)]
    pub conv1d: unsafe extern "C" fn(G, c_int, *const f32, i64, i64, *const f32, i64, i64, *const f32, i64, i64, i64, *mut f32, i64) -> c_int,
    #[allow(clippy::type_complexity)]
    pub conv_transpose1d: unsafe extern "C" fn(G, *const f32, i64, i64, *const f32, i64, i64, *const f32, i64, i64, *mut f32, i64, *mut f32, i64) -> c_int,
    pub held: unsafe extern "C" fn(G, *mut i64, *mut i64) -> c_int,
    pub trim: unsafe extern "C" fn(G) -> c_int,
    pub release: unsafe extern "C" fn(G) -> c_int,
}

// SAFETY: function pointers into the silo library, which stays loaded for the process.
unsafe impl Send for Silo {}
unsafe impl Sync for Silo {}

/// The silo (None: the shared kernels)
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
                // SAFETY: the symbol is declared in msfxs.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Some(Silo { supported: sym!("ns_msfxs_supported"), conv1d: sym!("ns_msfxs_conv1d"), conv_transpose1d: sym!("ns_msfxs_conv_transpose1d"),
                       held: sym!("ns_msfxs_held"), trim: sym!("ns_msfxs_trim"), release: sym!("ns_msfxs_release") }))
    })
    .as_ref()
    .map(|s| s.as_ref())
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
