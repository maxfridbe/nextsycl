//! This engine's own C ABI (`kernels/audio/drama3/drama3.h`), bound from the audio kernel library by name. An engine
//! binds only its own symbols; the shared ones (GPUs, memory, copies) come through `nextsycl_core`.

use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type Gpu = *mut c_void;

pub struct Api {
    pub backbone:
        unsafe extern "C" fn(Gpu, *const Gpu, *mut f32, *mut f32, *mut f32, i32, i32) -> c_int,
    pub tower: unsafe extern "C" fn(
        Gpu,
        *const Gpu,
        *mut f32,
        *mut f32,
        *mut f32,
        i32,
        i32,
        *const f32,
    ) -> c_int,
    pub head: unsafe extern "C" fn(Gpu, *const f32, Gpu, *mut f32, *mut f32, i32) -> c_int,
}

/// The table, bound once (an error when the library lacks a symbol: an older build)
pub fn api() -> nextsycl_core::Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let lib = nextsycl_core::api().map_err(|e| e.0)?;
        macro_rules! sym {
            ($name:literal) => {{
                let p = lib.symbol($name);
                if p.is_null() {
                    return Err(format!(
                        "{} is not in the kernel library (rebuild it: ./build.sh kernels)",
                        $name
                    ));
                }
                // SAFETY: the symbol is declared in drama3.h with the field's signature.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<*mut c_void, _>(p)
                }
            }};
        }
        Ok(Api {
            backbone: sym!("ns_audio_drama3_backbone"),
            tower: sym!("ns_audio_drama3_tower"),
            head: sym!("ns_audio_drama3_head"),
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
