//! Direct3D's private SYCL operations. All row and feature counts are checked before dispatch.
use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::Dt;
use std::ffi::c_void;
use std::sync::Arc;
type P = *const c_void;
type M = *mut c_void;
pub struct K {
    gpu: Arc<Gpu>,
    cast: unsafe extern "C" fn(M, P, i32, M, i32, i64) -> i32,
    modulation: unsafe extern "C" fn(M, M, P, P, i32, i64, i32, i32, i32) -> i32,
    qk: unsafe extern "C" fn(M, M, i32, i64, P, P) -> i32,
    heads: unsafe extern "C" fn(M, P, M, i32, i64, P, i32, i32) -> i32,
}
fn check(rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(Error(nextsycl_core::api()?.error()))
    }
}
fn size(dt: Dt) -> usize {
    if dt == Dt::F32 {
        4
    } else {
        2
    }
}
impl K {
    pub fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        let lib = nextsycl_core::api()?;
        macro_rules! op {
            ($name:literal) => {{
                let name = concat!("ns_model3d_direct3d_", $name);
                let p = lib.symbol(name);
                if p.is_null() {
                    return Err(Error(format!("Missing {name} in model3d library")));
                }
                // SAFETY: Every signature matches kernels/model3d/direct3d/direct3d.h.
                #[allow(clippy::missing_transmute_annotations)]
                unsafe {
                    std::mem::transmute::<M, _>(p)
                }
            }};
        }
        Ok(Self {
            gpu: gpu.clone(),
            cast: op!("cast"),
            modulation: op!("mod"),
            qk: op!("qk"),
            heads: op!("heads"),
        })
    }
    pub fn convert(&self, x: &DevBuf, from: Dt, y: &DevBuf, to: Dt) -> Result<()> {
        let n = x.len / size(from);
        if n * size(to) != y.len {
            return Err("Direct3D cast size mismatch".into());
        }
        // SAFETY: both contiguous buffers have n elements.
        check(unsafe {
            (self.cast)(
                self.gpu.raw(),
                x.ptr(),
                from as i32,
                y.ptr(),
                to as i32,
                n as i64,
            )
        })
    }
    pub fn modulate(
        &self,
        dst: &DevBuf,
        x: Option<&DevBuf>,
        params: Option<&DevBuf>,
        dt: Dt,
        width: usize,
        slot: i32,
    ) -> Result<()> {
        if width == 0
            || dt == Dt::F32
            || !dst.len.is_multiple_of(2 * width)
            || x.is_some_and(|b| b.len != dst.len)
            || params.is_some_and(|p| p.len != 12 * width && p.len != 6 * dst.len)
            || !(0..=5).contains(&slot)
            || (x.is_none() && slot == 5)
        {
            return Err("Direct3D invalid modulation".into());
        }
        let rows = dst.len / (2 * width);
        let per = params.is_some_and(|p| p.len == 6 * dst.len);
        // SAFETY: one complete sextuple of vectors per row or one broadcast sextuple.
        check(unsafe {
            (self.modulation)(
                self.gpu.raw(),
                dst.ptr(),
                crate::w::ptr(x),
                crate::w::ptr(params),
                dt as i32,
                rows as i64,
                width as i32,
                slot,
                per as i32,
            )
        })
    }
    pub fn qk(&self, x: &DevBuf, dt: Dt, cs: Option<&DevBuf>, gain: &DevBuf) -> Result<()> {
        let rows = x.len / 3072;
        if rows * 3072 != x.len || gain.len != 96 * 4 || cs.is_some_and(|p| p.len != rows * 96 * 4)
        {
            return Err("Direct3D invalid head shape".into());
        }
        // SAFETY: 16 heads of 96 per row, 48 optional phase pairs per row.
        check(unsafe {
            (self.qk)(
                self.gpu.raw(),
                x.ptr(),
                dt as i32,
                rows as i64,
                crate::w::ptr(cs),
                gain.ptr(),
            )
        })
    }
    pub fn heads(
        &self,
        x: &DevBuf,
        y: &DevBuf,
        dt: Dt,
        order: Option<&DevBuf>,
        part: usize,
        mode: i32,
    ) -> Result<()> {
        let (full, packed) = if mode == 1 { (y, x) } else { (x, y) };
        let n = full.len / 3072;
        if full.len != n * 3072
            || packed.len != n * if part == 2 { 4096 } else { 2048 }
            || (part != 2 && order.is_none_or(|o| o.len != n * 4))
        {
            return Err("Direct3D invalid head permutation".into());
        }
        // SAFETY: dimensions checked, the kernel also bounds-checks the permutation.
        check(unsafe {
            (self.heads)(
                self.gpu.raw(),
                x.ptr(),
                y.ptr(),
                dt as i32,
                n as i64,
                crate::w::ptr(order),
                part as i32,
                mode,
            )
        })
    }
}
