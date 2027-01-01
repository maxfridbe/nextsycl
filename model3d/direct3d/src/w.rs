//! Read the publisher's safetensors, including single-stage wrapped checkpoints.
use nextsycl_core::{DevBuf, Error, Result};
use nextsycl_gguf::safetensors::SafeTensors;
use std::path::Path;
pub struct St(pub SafeTensors);
impl St {
    pub fn open(path: &Path) -> Result<Self> {
        Ok(Self(SafeTensors::open(path).map_err(|e| Error(e.0))?))
    }
    pub fn path(&self) -> String {
        self.0.path.display().to_string()
    }
    pub fn has(&self, name: &str) -> bool {
        self.0.tensor(name).is_some()
    }
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self
            .0
            .need(name)
            .map_err(|e| Error(e.0))?
            .shape
            .iter()
            .map(|d| *d as usize)
            .collect())
    }
    pub fn vec_n(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let t = self.0.need(name).map_err(|e| Error(e.0))?;
        let size = match t.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            _ => return Err(Error(format!("{name}: expected floating point weights"))),
        };
        if t.bytes != n as u64 * size
            || t.shape.iter().try_fold(1u64, |v, d| v.checked_mul(*d)) != Some(n as u64)
        {
            return Err(Error(format!("{name}: expected {n} elements")));
        }
        self.0.f32(name).map_err(|e| Error(e.0))
    }
}
pub fn ptr(x: Option<&DevBuf>) -> *const std::ffi::c_void {
    x.map_or(std::ptr::null(), |b| b.ptr())
}
