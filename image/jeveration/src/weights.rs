//! Reading the checkpoints and putting their matrices on the card: the PyTorch files (`jeveration.pt`,
//! `decoder512.pt`: read in place by offset, `nextsycl_gguf::pth::open`) and the safetensors ones (TA-TiTok's
//! codebook, CLIP), every tensor float32 on the host, then float32 on the GPU.

use std::path::Path;
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

type P = *const std::ffi::c_void;

/// A checkpoint's tensors under a name prefix ("ema." for the generator's, "ema_plain." or "" for a decoder's)
pub struct Src {
    st: SafeTensors,
    prefix: String,
}

impl Src {
    /// A PyTorch checkpoint (a ZIP of a state dict, nested dicts under dotted names); `prefixes`: the first under which
    /// `probe` is found is the one used
    pub fn pt(path: &Path, prefixes: &[&str], probe: &str) -> Result<Src> {
        let st = nextsycl_gguf::pth::open(path).map_err(|e| Error(format!("{}: {}", path.display(), e.0)))?;
        let prefix = prefixes
            .iter()
            .find(|p| st.tensor(&format!("{p}{probe}")).is_some())
            .ok_or_else(|| Error(format!("{}: no {probe} under {}", path.display(), prefixes.join(" or "))))?
            .to_string();
        Ok(Src { st, prefix })
    }

    pub fn safetensors(path: &Path, prefix: &str) -> Result<Src> {
        let st = SafeTensors::open(path).map_err(|e| Error(format!("{}: {}", path.display(), e.0)))?;
        Ok(Src { st, prefix: prefix.to_string() })
    }

    /// A view of the same file under another prefix (the generator's statistics beside its "ema." dict)
    pub fn with_prefix(path: &Path, prefix: &str) -> Result<Src> {
        let st = nextsycl_gguf::pth::open(path).map_err(|e| Error(format!("{}: {}", path.display(), e.0)))?;
        Ok(Src { st, prefix: prefix.to_string() })
    }

    pub fn has(&self, name: &str) -> bool {
        self.st.tensor(&format!("{}{name}", self.prefix)).is_some()
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        self.st.f32(&format!("{}{name}", self.prefix)).map_err(|e| Error(e.0))
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.st.need(&format!("{}{name}", self.prefix)).map_err(|e| Error(e.0))?.shape.iter().map(|&d| d as usize).collect())
    }

    /// A tensor that must hold `n` values
    pub fn f32_n(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let v = self.f32(name)?;
        if v.len() != n {
            return Err(Error(format!("{name}: {} values, {n} wanted", v.len())));
        }
        Ok(v)
    }
}

/// A linear layer on the card: float32 W [n, k] and its bias [n] (or none)
pub struct Lin {
    pub w: DevBuf,
    pub b: Option<DevBuf>,
    pub n: usize,
    pub k: usize,
}

impl Lin {
    pub fn bias(&self) -> P {
        self.b.as_ref().map_or(std::ptr::null(), |b| b.ptr() as P)
    }

    /// out [m, n] = x [m, k] . W^T + b, float32
    pub fn run(&self, nsd: &Nsd, x: P, m: usize, out: &DevBuf) -> Result<()> {
        nsd.linear(x, Dt::F32, m, self.k, self.w.ptr(), self.n, self.bias(), out.ptr(), Dt::F32)
    }

    /// `run` with x and W in type `dt` (W made so by `to_bf16`), out in `out_dt`
    pub fn run_dt(&self, nsd: &Nsd, x: P, dt: Dt, m: usize, out: &DevBuf, out_dt: Dt) -> Result<()> {
        nsd.linear(x, dt, m, self.k, self.w.ptr(), self.n, self.bias(), out.ptr(), out_dt)
    }

    /// The weights rounded to bfloat16 on the card (the float32 copy freed)
    pub fn to_bf16(&mut self, gpu: &Arc<Gpu>) -> Result<()> {
        let k = crate::ffi::api()?;
        let b = DevBuf::new(gpu, self.n * self.k * 2)?;
        // SAFETY: n x k floats in, as many bfloat16 out.
        crate::ffi::check(unsafe { (k.to_bf16)(gpu.raw(), self.w.fp(), b.ptr(), (self.n * self.k) as i64) }, "to bfloat16")?;
        gpu.sync()?;
        self.w = b;
        Ok(())
    }
}

/// Uploads, counting the bytes
pub struct Up<'a> {
    pub gpu: &'a Arc<Gpu>,
    pub bytes: usize,
}

impl Up<'_> {
    pub fn buf(&mut self, v: &[f32]) -> Result<DevBuf> {
        self.bytes += v.len() * 4;
        DevBuf::from_f32(self.gpu, v)
    }

    pub fn vec(&mut self, s: &Src, name: &str) -> Result<DevBuf> {
        let v = s.f32(name)?;
        self.buf(&v)
    }

    /// `<p>.weight` [n, k] and `<p>.bias` when there is one
    pub fn lin(&mut self, s: &Src, p: &str) -> Result<Lin> {
        let sh = s.shape(&format!("{p}.weight"))?;
        let (n, k) = (sh[0], sh[1..].iter().product::<usize>());
        let w = s.f32(&format!("{p}.weight"))?;
        let b = if s.has(&format!("{p}.bias")) { Some(s.f32(&format!("{p}.bias"))?) } else { None };
        self.lin_of(&w, b.as_deref(), n, k)
    }

    pub fn lin_of(&mut self, w: &[f32], b: Option<&[f32]>, n: usize, k: usize) -> Result<Lin> {
        if w.len() != n * k || b.is_some_and(|b| b.len() != n) {
            return Err(Error(format!("a weight of {} (bias {:?}) for {n} x {k}", w.len(), b.map(|b| b.len()))));
        }
        let b = match b {
            Some(b) => Some(self.buf(b)?),
            None => None,
        };
        Ok(Lin { w: self.buf(w)?, b, n, k })
    }
}

/// A small linear layer kept on the host (the decision tokens' scalar MLPs): W [n, k], b [n]
pub struct HostLin {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

impl HostLin {
    pub fn load(s: &Src, p: &str) -> Result<HostLin> {
        let sh = s.shape(&format!("{p}.weight"))?;
        let (n, k) = (sh[0], sh[1]);
        Ok(HostLin { w: s.f32_n(&format!("{p}.weight"), n * k)?, b: s.f32_n(&format!("{p}.bias"), n)?, n, k })
    }

    /// y = W x + b for one row x [k]
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        (0..self.n)
            .map(|i| {
                let row = &self.w[i * self.k..(i + 1) * self.k];
                self.b[i] + row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>()
            })
            .collect()
    }

    /// y [m, n] = x [m, k] . W^T + b
    pub fn apply_rows(&self, x: &[f32], m: usize) -> Vec<f32> {
        // rows in parallel (the decision rows' z_in: 128 x 64 x 2560, 7 ms on one core), each row the same sums as alone
        let mut out = vec![0f32; m * self.n];
        let per = m.div_ceil(8).max(1);
        std::thread::scope(|sc| {
            for (i, chunk) in out.chunks_mut(per * self.n).enumerate() {
                sc.spawn(move || {
                    for (j, row) in chunk.chunks_mut(self.n).enumerate() {
                        let r = i * per + j;
                        row.copy_from_slice(&self.apply(&x[r * self.k..(r + 1) * self.k]));
                    }
                });
            }
        });
        out
    }
}

pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// float32 rounded to bfloat16 (round to nearest even) and back
pub fn through_bf16(v: f32) -> f32 {
    let b = v.to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        return v;
    }
    f32::from_bits((b.wrapping_add(0x7fff + ((b >> 16) & 1))) & 0xffff_0000)
}

/// float32 rounded through IEEE half (round to nearest even) and back: the codebook "in half precision, as in training"
pub fn through_half(v: f32) -> f32 {
    let bits = v.to_bits();
    let sign = bits & 0x8000_0000;
    let a = f32::from_bits(bits & 0x7fff_ffff);
    if a.is_nan() {
        return v;
    }
    let r = if a >= 65520.0 {
        f32::INFINITY
    } else if a < 6.103_515_6e-5 {
        // subnormal halves: multiples of 2^-24
        let q = 16_777_216.0f32;
        (a * q).round_ties_even() / q
    } else {
        // 10 mantissa bits: drop 13 of float32's, ties to even
        let b = a.to_bits();
        let low = b & 0x1fff;
        let mut hi = b & !0x1fff;
        if low > 0x1000 || (low == 0x1000 && (hi & 0x2000) != 0) {
            hi += 0x2000;
        }
        f32::from_bits(hi)
    };
    f32::from_bits(r.to_bits() | sign)
}

#[cfg(test)]
mod tests {
    #[test]
    fn half_rounding() {
        use super::through_half as h;
        assert_eq!(h(1.0), 1.0);
        assert_eq!(h(-2.5), -2.5);
        // 1 + 2^-11 is a tie between 1 and 1 + 2^-10: even (1)
        assert_eq!(h(1.0 + 1.0 / 2048.0), 1.0);
        assert_eq!(h(1.0 + 3.0 / 2048.0), 1.0 + 2.0 / 1024.0);
        assert_eq!(h(1e-8), 0.0);
        assert_eq!(h(70000.0), f32::INFINITY);
    }

    #[test]
    fn bf16_rounding() {
        use super::through_bf16 as b;
        assert_eq!(b(1.0), 1.0);
        // 1 + 2^-8 is a tie between 1 and 1 + 2^-7: even (1)
        assert_eq!(b(1.0 + 1.0 / 256.0), 1.0);
        assert_eq!(b(1.0 + 3.0 / 256.0), 1.0 + 2.0 / 128.0);
    }
}
