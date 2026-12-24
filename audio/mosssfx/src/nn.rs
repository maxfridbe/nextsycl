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

/// A linear layer on the card: its matrix [n, k] in `dt`, its float32 bias [n]; or (`scale`) int8 rows over float32
/// scales [n], the activations in `dt` (half) quantized a row at a time by the shared int8 product - turned by
/// Hadamard blocks of `group` (256; 0: not) first, as the matrix was (ConvRot: the outliers spread over their block)
pub struct Lin {
    pub w: DevBuf,
    pub b: Option<DevBuf>,
    pub n: usize,
    pub k: usize,
    pub dt: Dt,
    pub scale: Option<DevBuf>,
    pub group: usize,
}

/// The shared int8 product's rotation block (nsd: Kronecker powers of a 4 x 4 Hadamard, each halved)
pub const ROT: usize = 256;

/// Each block of 256 of `v` times the shared int8 product's rotation H (symmetric and orthogonal: H[i][j] the product
/// over the base-4 digits of i and j of h4[i_t][j_t] / 2, h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]): a
/// matrix's rows so turned make x H . (W H)^T = x W^T
pub fn hadamard_rows(v: &mut [f32]) {
    for blk in v.chunks_exact_mut(ROT) {
        let mut d = 1;
        while d < ROT {
            for e0 in 0..ROT {
                if (e0 / d) % 4 != 0 {
                    continue;
                }
                let (a0, a1, a2, a3) = (blk[e0], blk[e0 + d], blk[e0 + 2 * d], blk[e0 + 3 * d]);
                let t = a0 + a1 + a2 + a3;
                blk[e0] = (t - 2.0 * a3) * 0.5;
                blk[e0 + d] = (t - 2.0 * a2) * 0.5;
                blk[e0 + 2 * d] = (t - 2.0 * a1) * 0.5;
                blk[e0 + 3 * d] = (t - 2.0 * a0) * 0.5;
            }
            d *= 4;
        }
    }
}

/// int8 rows of a [rows, cols] matrix and the rows' scales: max |w| / 127, values rounded half to even
pub fn int8_rows(w: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; rows * cols];
    let mut s = vec![0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..][..cols];
        let m = row.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
        let m = if m > 0.0 { m } else { 1.0 };
        s[r] = m;
        for (o, v) in q[r * cols..][..cols].iter_mut().zip(row) {
            *o = (v / m).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, s)
}

impl Lin {
    /// from host values (rows of k)
    pub fn new(gpu: &Arc<Gpu>, w: &[f32], b: Option<&[f32]>, n: usize, k: usize, dt: Dt, count: &mut u64) -> Result<Lin> {
        if w.len() != n * k || b.is_some_and(|b| b.len() != n) {
            return Err(Error(format!("a linear layer of {} values (bias {:?}), {n} x {k} expected", w.len(), b.map(|b| b.len()))));
        }
        let wd = upload(gpu, &bytes_as(w, dt), count)?;
        let bd = b.map(|b| upload(gpu, f32_bytes(b), count)).transpose()?;
        Ok(Lin { w: wd, b: bd, n, k, dt, scale: None, group: 0 })
    }

    /// int8 rows from host values (rows of k), for activations in half; turned by Hadamard blocks (ConvRot) when the
    /// rows are whole blocks
    pub fn int8(gpu: &Arc<Gpu>, w: &[f32], b: Option<&[f32]>, n: usize, k: usize, count: &mut u64) -> Result<Lin> {
        if w.len() != n * k || b.is_some_and(|b| b.len() != n) {
            return Err(Error(format!("a linear layer of {} values (bias {:?}), {n} x {k} expected", w.len(), b.map(|b| b.len()))));
        }
        let group = if k.is_multiple_of(ROT) { ROT } else { 0 };
        let mut wr = w.to_vec();
        if group > 0 {
            // the rows turned on all cores (a 1.3B model's matrices: ~1 s)
            let per = n.div_ceil(std::thread::available_parallelism().map_or(1, |c| c.get())).max(1) * k;
            std::thread::scope(|sc| {
                for part in wr.chunks_mut(per) {
                    sc.spawn(move || hadamard_rows(part));
                }
            });
        }
        let (q, s) = int8_rows(&wr, n, k);
        // SAFETY: int8 values as bytes.
        let qb = unsafe { std::slice::from_raw_parts(q.as_ptr().cast::<u8>(), q.len()) };
        let wd = upload(gpu, qb, count)?;
        let sd = upload(gpu, f32_bytes(&s), count)?;
        let bd = b.map(|b| upload(gpu, f32_bytes(b), count)).transpose()?;
        Ok(Lin { w: wd, b: bd, n, k, dt: Dt::F16, scale: Some(sd), group })
    }

    /// out [m, n] = x [m, k] (in the layer's type) . W^T + b, out in `odt`
    pub fn run(&self, nsd: &Nsd, x: P, m: usize, out: M, odt: Dt) -> Result<()> {
        let bias = self.b.as_ref().map_or(none(), |b| b.ptr() as P);
        match &self.scale {
            Some(s) => nsd.int8_linear(x, self.dt, m, self.k, self.w.ptr(), self.n, s.ptr(), self.n, bias, out, odt, self.group),
            None => nsd.linear(x, self.dt, m, self.k, self.w.ptr(), self.n, bias, out, odt),
        }
    }
}

/// Scratch buffers that grow to the largest request seen (one engine runs one request at a time), and what is made
/// once a request's shape: the rotary table's (frames, branches)
#[derive(Default)]
pub struct Scratch {
    bufs: std::collections::BTreeMap<&'static str, DevBuf>,
    pub rope_for: Option<(usize, usize)>,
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
        self.rope_for = None;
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

    #[test]
    fn the_rotation_is_the_shared_products_hadamard() {
        // H[i][j] as nsd's hadamard_matrix makes it: the product over base-4 digits of h4[i_t][j_t], halved each
        let h4 = [[1.0f32, 1.0, 1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [-1.0, 1.0, 1.0, 1.0]];
        let h = |i: usize, j: usize| (0..4).map(|t| h4[(i >> (2 * t)) & 3][(j >> (2 * t)) & 3] * 0.5).product::<f32>();
        let x: Vec<f32> = (0..2 * ROT).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
        let mut y = x.clone();
        hadamard_rows(&mut y);
        for b in 0..2 {
            for j in [0, 1, 5, 64, 200, 255] {
                let want: f32 = (0..ROT).map(|i| x[b * ROT + i] * h(i, j)).sum();
                assert!((y[b * ROT + j] - want).abs() < 1e-4, "block {b} column {j}: {} vs {want}", y[b * ROT + j]);
            }
        }
        // orthogonal and symmetric: twice is the identity
        hadamard_rows(&mut y);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-4));
    }
}
