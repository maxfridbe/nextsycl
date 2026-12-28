//! Signatures from kernels/video/sam31/sam31.h.
use nextsycl_core::{Error, Result};
use std::ffi::c_void;
type G = *mut c_void;
type P = *const f32;
type O = *mut f32;
pub struct Api {
    pub linear: unsafe extern "C" fn(G, P, P, P, O, i32, i32, i32) -> i32,
    pub norm: unsafe extern "C" fn(G, P, P, P, O, i32, i32, f32) -> i32,
    pub add: unsafe extern "C" fn(G, P, P, O, i32, i32, i32) -> i32,
    pub spatial: unsafe extern "C" fn(G, P, O, i32, i32, i32) -> i32,
    pub attention: unsafe extern "C" fn(G, P, P, P, O, O, i32, i32, i32, i32) -> i32,
}
pub fn load() -> Result<Api> {
    let lib = nextsycl_core::api()?;
    macro_rules! sym {
        ($name:literal) => {{
            let ptr = lib.symbol(concat!("ns_video_sam31_", $name));
            if ptr.is_null() {
                return Err(Error(format!("Missing SAM 3.1 kernel {}", $name)));
            }
            // SAFETY: the ABI above matches sam31.h and the library stays loaded.
            #[allow(clippy::missing_transmute_annotations)]
            unsafe {
                std::mem::transmute::<*mut c_void, _>(ptr)
            }
        }};
    }
    Ok(Api {
        linear: sym!("linear"),
        norm: sym!("norm"),
        add: sym!("add"),
        spatial: sym!("spatial"),
        attention: sym!("attention"),
    })
}
pub fn check(rc: i32) -> Result<()> {
    if rc != 0 {
        return Err(Error(nextsycl_core::api()?.error()));
    }
    Ok(())
}
