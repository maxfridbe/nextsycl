//! What every part of the engine is made of: the checkpoint's tensors read by name from its (sharded) safetensors,
//! matrices on the card in a 16-bit type with their float32 biases, scratch buffers that grow to the largest request,
//! and the conversions between floats and their 16-bit bits.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::{SafeTensors, StTensor};

pub type P = *const c_void;
pub type M = *mut c_void;

/// bfloat16 bits to float
pub fn bf(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// float to bfloat16 bits (round to nearest even)
pub fn to_bf(f: f32) -> u16 {
    let u = f.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// floats as the bytes of `dt` (bfloat16 or half: rounded to nearest even; float32: as they are)
pub fn bytes_as(v: &[f32], dt: Dt) -> Vec<u8> {
    match dt {
        Dt::BF16 => v.iter().flat_map(|x| to_bf(*x).to_le_bytes()).collect(),
        Dt::F16 => v.iter().flat_map(|x| nextsycl_gguf::quant::f32_to_f16(*x).to_le_bytes()).collect(),
        Dt::F32 => f32_bytes(v).to_vec(),
    }
}

pub fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: plain floats as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// A device buffer's first `n` floats
pub fn read_f32(b: &DevBuf, n: usize) -> Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    // SAFETY: plain floats as bytes.
    b.read(0, unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * 4) })?;
    Ok(v)
}

/// The bytes of one element of `dt`
pub fn size_of(dt: Dt) -> usize {
    if dt == Dt::F32 { 4 } else { 2 }
}

/// A checkpoint of one or more safetensors files (a sharded one's tensors found in whichever shard holds them)
pub struct Shards {
    pub files: Vec<SafeTensors>,
    pub paths: Vec<PathBuf>,
}

impl Shards {
    pub fn open(paths: &[PathBuf]) -> Result<Shards> {
        let files = paths.iter().map(|p| SafeTensors::open(p).map_err(|e| Error(e.0))).collect::<Result<Vec<_>>>()?;
        Ok(Shards { files, paths: paths.to_vec() })
    }

    pub fn find(&self, name: &str) -> Option<(&SafeTensors, &StTensor)> {
        self.files.iter().find_map(|f| f.tensor(name).map(|t| (f, t)))
    }

    pub fn need(&self, name: &str) -> Result<(&SafeTensors, &StTensor)> {
        self.find(name).ok_or_else(|| Error(format!("{}: no tensor {name}", self.paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", "))))
    }

    pub fn shape(&self, name: &str) -> Result<Vec<u64>> {
        Ok(self.need(name)?.1.shape.clone())
    }

    /// a tensor's values as floats (any float type)
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let (f, _) = self.need(name)?;
        f.f32(name).map_err(|e| Error(e.0))
    }

    /// a tensor's values as `dt`'s bytes (a bfloat16 tensor read as it is when `dt` is bfloat16)
    pub fn bytes(&self, name: &str, dt: Dt) -> Result<Vec<u8>> {
        let (f, t) = self.need(name)?;
        if dt == Dt::BF16 && t.dtype == "BF16" {
            return f.read(t).map_err(|e| Error(e.0));
        }
        Ok(bytes_as(&f.f32(name).map_err(|e| Error(e.0))?, dt))
    }
}

/// Bytes onto the card (counted)
pub fn upload(gpu: &Arc<Gpu>, bytes: &[u8], count: &mut u64) -> Result<DevBuf> {
    let b = DevBuf::new(gpu, bytes.len().max(16))?;
    b.write(0, bytes)?;
    *count += bytes.len() as u64;
    Ok(b)
}

/// A linear layer on the card: its matrix [n, k] in `dt`, its float32 bias [n]
pub struct Lin {
    pub w: DevBuf,
    pub b: Option<DevBuf>,
    pub n: usize,
    pub k: usize,
    pub dt: Dt,
}

impl Lin {
    /// from host values (rows of k)
    pub fn new(gpu: &Arc<Gpu>, w: &[f32], b: Option<&[f32]>, n: usize, k: usize, dt: Dt, count: &mut u64) -> Result<Lin> {
        if w.len() != n * k || b.is_some_and(|b| b.len() != n) {
            return Err(Error(format!("a linear layer of {} values (bias {:?}), {n} x {k} expected", w.len(), b.map(|b| b.len()))));
        }
        let wd = upload(gpu, &bytes_as(w, dt), count)?;
        let bd = b.map(|b| upload(gpu, f32_bytes(b), count)).transpose()?;
        Ok(Lin { w: wd, b: bd, n, k, dt })
    }

    /// out [m, n] = x [m, k] (in the layer's type) . W^T + b, out in `odt`
    pub fn run(&self, nsd: &Nsd, x: P, m: usize, out: M, odt: Dt) -> Result<()> {
        nsd.linear(x, self.dt, m, self.k, self.w.ptr(), self.n, self.b.as_ref().map_or(none(), |b| b.ptr() as P), out, odt)
    }
}

/// Scratch buffers that grow to the largest request seen (one engine runs one request at a time)
#[derive(Default)]
pub struct Scratch {
    bufs: std::collections::BTreeMap<&'static str, DevBuf>,
}

impl Scratch {
    pub fn get(&mut self, gpu: &Arc<Gpu>, name: &'static str, bytes: usize) -> Result<M> {
        if self.bufs.get(name).is_none_or(|b| b.len < bytes) {
            self.bufs.remove(name);
            self.bufs.insert(name, DevBuf::new(gpu, bytes.max(16))?);
        }
        Ok(self.bufs[name].ptr())
    }

    pub fn buf(&self, name: &'static str) -> &DevBuf {
        &self.bufs[name]
    }

    pub fn clear(&mut self) {
        self.bufs.clear();
    }

    /// the bytes held
    pub fn bytes(&self) -> usize {
        self.bufs.values().map(|b| b.len).sum()
    }

    /// float32 values into a slot
    pub fn put(&mut self, gpu: &Arc<Gpu>, name: &'static str, v: &[f32]) -> Result<M> {
        let p = self.get(gpu, name, v.len() * 4)?;
        self.bufs[name].write(0, f32_bytes(v))?;
        Ok(p)
    }
}

/// A pointer `bytes` into a device allocation
pub fn at(p: M, bytes: usize) -> M {
    p.cast::<u8>().wrapping_add(bytes).cast()
}

/// GELU with the tanh approximation (as torch's approximate='tanh'), on the host
pub fn gelu_tanh(v: f32) -> f32 {
    0.5 * v * (1.0 + (0.797_884_6 * (v + 0.044715 * v * v * v)).tanh())
}

pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_bit_types_round_to_nearest_even() {
        assert_eq!(to_bf(1.0), 0x3f80);
        assert_eq!(to_bf(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(to_bf(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert!(bf(to_bf(f32::NAN)).is_nan());
        let h = bytes_as(&[1.0, -2.0], Dt::F16);
        assert_eq!(h, vec![0x00, 0x3c, 0x00, 0xc0]);
        assert_eq!(bytes_as(&[1.5], Dt::F32), 1.5f32.to_le_bytes().to_vec());
    }
}
