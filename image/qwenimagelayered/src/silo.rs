//! The silo (kernels/image/qwenimagelayered/silo/silo.h, `dist/silo/libnextsycl-qwenimagelayered.so`): the blocks' joint
//! attention in the SageAttention form with its own preparation passes over the engine's float32 q | k | v. Without the file
//! (or with NS_SILO=0, or NS_QIL_SILO_SAGE=0) the blocks use the shared kernels' attention.

use std::ffi::c_void;
use std::sync::OnceLock;

use nextsycl_core::{Error, Result};

/// The silo's name (`kernels/image/qwenimagelayered/silo` -> `dist/silo/libnextsycl-qwenimagelayered.so`)
pub const SILO: &str = "qwenimagelayered";

pub struct Silo {
    pub sage_supported: unsafe extern "C" fn(*mut c_void, i64, i64, i64) -> i32,
    pub sage: unsafe extern "C" fn(*mut c_void, *const f32, i64, i64, i64, i64, *mut c_void) -> i32,
}

/// The silo, when built (None: NS_SILO=0, or no file - the shared kernels throughout)
// each field's declared type is the annotation: the transmute target is inferred from it
#[allow(clippy::missing_transmute_annotations)]
pub fn silo() -> Result<Option<&'static Silo>> {
    static S: OnceLock<std::result::Result<Option<Silo>, String>> = OnceLock::new();
    S.get_or_init(|| {
        let Some(lib) = nextsycl_core::silo(SILO).map_err(|e| e.0)? else { return Ok(None) };
        macro_rules! sym {
            ($n:literal) => {{
                let p = lib.symbol($n);
                if p.is_null() {
                    return Err(format!("{} is not in the {SILO} silo", $n));
                }
                // SAFETY: the symbol is declared in silo.h with the field's signature.
                unsafe { std::mem::transmute::<*mut c_void, _>(p) }
            }};
        }
        Ok(Some(Silo { sage_supported: sym!("ns_image_qil_silo_sage_supported"), sage: sym!("ns_image_qil_silo_sage") }))
    })
    .as_ref()
    .map(Option::as_ref)
    .map_err(|e| Error(e.clone()))
}

/// `NS_QIL_SILO_SAGE`: the silo's attention when it is there (1, the default) or the shared kernels' (0)
pub fn sage_wanted() -> bool {
    std::env::var("NS_QIL_SILO_SAGE").map_or(true, |v| v != "0")
}

/// `NS_QIL_SAGE_MIN_S`: the shortest sequence the silo's attention takes (8192, as the shared kernels' Sage form,
/// NSD_SAGE_MIN_S: shorter ones keep the shared kernels' half attention, so every size computes what it did before)
pub fn sage_min_s() -> usize {
    std::env::var("NS_QIL_SAGE_MIN_S").ok().and_then(|v| v.parse().ok()).unwrap_or(8192)
}

/// The silo's attention for these sizes, when built, wanted and taking them
pub(crate) fn sage_for(gpu: *mut c_void, s: usize, h: usize, d: usize) -> Result<Option<&'static Silo>> {
    if !sage_wanted() || s < sage_min_s() {
        return Ok(None);
    }
    let Some(si) = silo()? else { return Ok(None) };
    // SAFETY: a size check, no memory touched.
    Ok((unsafe { (si.sage_supported)(gpu, s as i64, h as i64, d as i64) } == 1).then_some(si))
}

/// Runs the silo's attention (see silo.h): qkv float32 [s, stride] (q | k | v), out bfloat16 [s, h * d]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sage(si: &Silo, gpu: *mut c_void, qkv: *const f32, s: usize, h: usize, d: usize, stride: usize, out: *mut c_void) -> Result<()> {
    // SAFETY: the caller's buffers hold the sizes named.
    if unsafe { (si.sage)(gpu, qkv, s as i64, h as i64, d as i64, stride as i64, out) } != 0 {
        return Err(Error(format!("the silo's attention: {}", nextsycl_core::api().map(|a| a.error()).unwrap_or_default())));
    }
    Ok(())
}
