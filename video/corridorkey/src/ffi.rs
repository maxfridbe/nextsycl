//! ABI from kernels/video/corridorkey/corridorkey.h
use nextsycl_core::{DevBuf, Error, Gpu, Result};
use std::ffi::{c_char, c_void, CString};

type Run = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *mut f32,
    *const f32,
    *const f32,
    *const f32,
    *const i32,
    f32,
) -> i32;
pub(super) struct Api(Run);
impl Api {
    pub fn load() -> Result<Self> {
        let p = nextsycl_core::api()?.symbol("ns_video_corridorkey_run");
        if p.is_null() {
            return Err(Error("Missing CorridorKey 2.0 video kernels".into()));
        }
        // SAFETY: the symbol has the declaration above and the library stays loaded.
        Ok(Self(unsafe { std::mem::transmute::<*mut c_void, Run>(p) }))
    }
    pub fn run(
        &self,
        gpu: &Gpu,
        node: &super::graph::Node,
        out: &DevBuf,
        inputs: &[&DevBuf],
    ) -> Result<()> {
        let name = CString::new(node.op.as_str()).map_err(super::err)?;
        let mut sizes = [0i32; 15];
        sizes[0] = node.n as i32;
        let mut ptr = [std::ptr::null(); 3];
        for (j, b) in inputs.iter().enumerate() {
            ptr[j] = b.fp().cast_const();
            sizes[j + 1] = b.floats() as i32;
        }
        for (i, &x) in node.dims.iter().enumerate() {
            sizes[4 + i] = x as i32;
        }
        // SAFETY: graph validation checked operand count, lengths and kernel dimensions.
        // Every buffer lives through queue sync. The host descriptor is read synchronously.
        let status = unsafe {
            (self.0)(
                gpu.raw(),
                name.as_ptr(),
                out.fp(),
                ptr[0],
                ptr[1],
                ptr[2],
                sizes.as_ptr(),
                node.scalar,
            )
        };
        if status != 0 {
            return Err(Error(nextsycl_core::api()?.error()));
        }
        Ok(())
    }
}
