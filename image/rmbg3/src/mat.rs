//! The transformer's int8 matrices: ComfyUI's `int8_convrot` (Bria's own repack of RMBG-3.0). A matrix [n, k] is int8
//! rows with a float32 scale each (`weight`, `weight_scale`), its inputs rotated before they were quantized: every group
//! of 256 inputs by the normalized regular Hadamard matrix H (symmetric, its own inverse), so x . W^T = (x H) . (W H)^T.
//! `comfy_quant` beside each says so in JSON. The product quantizes x H to int8 a row at a time and multiplies on the
//! card's matrix engine (`Nsd::int8_linear`).

use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, HostBuf, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::{SafeTensors, StTensor};

use crate::ffi::{check, Silo};

/// The rotation's group: 256 inputs
pub const GROUP: usize = 256;

pub(crate) fn ge(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

/// A matrix on the card: int8 [n, k], a scale a row
pub struct Mat {
    w: DevBuf,
    scale: DevBuf,
    pub n: usize,
    pub k: usize,
}

impl Mat {
    /// out [m, n] (half or float32, rows side by side) = x [m, k] half . W^T
    pub fn apply(&self, nsd: &Nsd, x: *const c_void, m: usize, out: *mut c_void, out_dt: Dt) -> Result<()> {
        nsd.int8_linear(x, Dt::F16, m, self.k, self.w.ptr(), self.n, self.scale.ptr(), self.n, none(), out, out_dt, GROUP)
    }
}

impl Mat {
    /// The same of rows the silo rotated and quantized (`q` int8 [m, k], their scales `rs` [m]), half; `unscaled`: without
    /// the rows' scales (the silo's residual takes them apart)
    pub(crate) fn apply_q8(&self, sl: &Silo, q: &DevBuf, rs: &DevBuf, m: usize, out: *mut c_void, unscaled: bool) -> Result<()> {
        q.bounds(0, m * self.k)?;
        // SAFETY: q holds m rows of k (checked), rs m floats, the matrix [n, k] and its n scales; out m rows of n halves.
        check(unsafe { (sl.product)(self.w.gpu().raw(), q.ptr().cast(), if unscaled { std::ptr::null() } else { rs.fp() }, m as i64, self.k as i64, self.w.ptr().cast(),
                                    self.n as i64, self.scale.fp(), out) }, "int8 product")
    }
}

/// A file of them, read onto one card
pub struct Weights<'a> {
    st: &'a SafeTensors,
    gpu: Arc<Gpu>,
    pub bytes: Cell<u64>,
    /// pinned memory a matrix is read into on its way to the card, kept between them
    stage: RefCell<HostBuf>,
}

/// Threads that read one matrix's parts (a drive answers many small requests at once faster than one long one)
const READERS: usize = 8;

/// `t`'s bytes into `dst`, in parts side by side
fn read_parts(st: &SafeTensors, t: &StTensor, dst: &mut [u8]) -> Result<()> {
    let part = dst.len().div_ceil(READERS).max(1 << 20);
    std::thread::scope(|s| {
        let readers: Vec<_> = dst.chunks_mut(part).enumerate().map(|(i, d)| s.spawn(move || st.read_into(t, (i * part) as u64, d))).collect();
        readers.into_iter().try_for_each(|r| r.join().unwrap_or_else(|_| Err(nextsycl_gguf::Error("a reader stopped".into()))))
    }).map_err(ge)
}

impl<'a> Weights<'a> {
    pub fn new(st: &'a SafeTensors, gpu: &Arc<Gpu>) -> Result<Weights<'a>> {
        let largest = st.tensors.iter().filter(|t| t.dtype == "I8").map(|t| t.bytes).max().unwrap_or(0);
        Ok(Weights { st, gpu: gpu.clone(), bytes: Cell::new(0), stage: RefCell::new(HostBuf::new(gpu, largest as usize)?) })
    }

    fn count(&self, b: DevBuf) -> DevBuf {
        self.bytes.set(self.bytes.get() + b.len as u64);
        b
    }

    /// The matrix `name` (without `.weight`), its outputs times `scale` (folded into the row scales)
    pub fn mat(&self, name: &str, scale: f32) -> Result<Mat> {
        check_record(self.st, name)?;
        let t = self.st.need(&format!("{name}.weight")).map_err(ge)?;
        if t.dtype != "I8" || t.shape.len() != 2 {
            return Err(Error(format!("{name}: {} {:?}, not an int8 matrix", t.dtype, t.shape)));
        }
        let (n, k) = (t.shape[0] as usize, t.shape[1] as usize);
        if !k.is_multiple_of(GROUP) {
            return Err(Error(format!("{name}: {k} inputs are not whole groups of {GROUP}")));
        }
        let mut s = self.st.f32(&format!("{name}.weight_scale")).map_err(ge)?;
        if s.len() != n {
            return Err(Error(format!("{name}: {} scales for {n} rows", s.len())));
        }
        s.iter_mut().for_each(|v| *v *= scale);
        let w = DevBuf::new(&self.gpu, n * k)?;
        let mut stage = self.stage.borrow_mut();
        let bytes = stage.as_mut_slice().get_mut(..n * k).filter(|_| t.bytes == (n * k) as u64).ok_or_else(|| Error(format!("{name}: {} bytes for [{n}, {k}]", t.bytes)))?;
        read_parts(self.st, t, bytes)?;
        w.write(0, bytes)?;
        Ok(Mat { w: self.count(w), scale: self.count(DevBuf::from_f32(&self.gpu, &s)?), n, k })
    }

    /// A vector (a norm's weight, a bias) as float32 on the card
    pub fn vec(&self, name: &str) -> Result<DevBuf> {
        Ok(self.count(DevBuf::from_f32(&self.gpu, &self.host(name)?)?))
    }

    pub fn host(&self, name: &str) -> Result<Vec<f32>> {
        self.st.f32(name).map_err(ge)
    }
}

/// The layer's `comfy_quant`: int8_tensorwise, rotated in groups of 256 - the one form the engine runs
fn check_record(st: &SafeTensors, name: &str) -> Result<()> {
    let key = format!("{name}.comfy_quant");
    let t = st.tensor(&key).ok_or_else(|| Error(format!("{}: no {key}: not Bria's int8 (int8_convrot) file", st.path.display())))?;
    let v: serde_json::Value = serde_json::from_slice(&st.read(t).map_err(ge)?).map_err(|e| Error(format!("{key}: {e}")))?;
    if !is_convrot(&v) {
        return Err(Error(format!("{key}: {v}; the engine runs int8_tensorwise rotated in groups of {GROUP}")));
    }
    Ok(())
}

fn is_convrot(v: &serde_json::Value) -> bool {
    v["format"] == "int8_tensorwise" && v["convrot"] == true && v["convrot_groupsize"].as_u64().unwrap_or(GROUP as u64) == GROUP as u64
}

pub fn open(path: &Path) -> Result<SafeTensors> {
    SafeTensors::open(path).map_err(ge)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_files_own_int8_is_run() {
        let v = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        assert!(is_convrot(&v(r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#)));
        assert!(!is_convrot(&v(r#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}"#)));
        assert!(!is_convrot(&v(r#"{"format":"int8_tensorwise"}"#)));
        assert!(!is_convrot(&v(r#"{"format":"int8_blockwise","convrot":true}"#)));
    }
}
