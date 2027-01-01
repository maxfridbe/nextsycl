//! VecShape projections, norms, and fixed-shape safetensors loading.
use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::{
    quant::f32_to_f16,
    safetensors::{f16_to_f32, SafeTensors},
};
use std::{path::Path, sync::Arc};

pub(super) struct Context<'a> {
    pub gpu: &'a Arc<Gpu>,
    pub nsd: &'a Nsd,
}

impl Context<'_> {
    pub fn half(&self, count: usize) -> Result<DevBuf> {
        DevBuf::new(self.gpu, count * 2)
    }

    pub fn upload(&self, x: &[f32]) -> Result<DevBuf> {
        let buf = self.half(x.len())?;
        write_half(&buf, x)?;
        Ok(buf)
    }

    pub fn load(&self, path: &str) -> Result<Weights<'_>> {
        Ok(Weights { file: SafeTensors::open(Path::new(path)).map_err(|e| Error(e.0))?, ctx: self })
    }
}

pub(super) fn write_half(b: &DevBuf, x: &[f32]) -> Result<()> {
    b.write(0, &x.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect::<Vec<_>>())
}

pub(super) fn read_half(b: &DevBuf, count: usize) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; count * 2];
    b.read(0, &mut raw)?;
    Ok(raw.as_chunks::<2>().0.iter().map(|x| f16_to_f32(u16::from_le_bytes([x[0], x[1]]))).collect())
}

pub(super) struct Weights<'a> {
    file: SafeTensors,
    pub ctx: &'a Context<'a>,
}

impl Weights<'_> {
    pub fn values(&self, key: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let t = self.file.need(key).map_err(|e| Error(e.0))?;
        let bytes = match t.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            _ => return Err(Error(format!("VecShape: unsupported {key} dtype {}", t.dtype))),
        };
        if t.bytes != dims.iter().product::<usize>() as u64 * bytes {
            return Err(Error(format!("VecShape: inconsistent byte count for {key}")));
        }
        let shape = &t.shape;
        if !shape.iter().copied().eq(dims.iter().map(|&v| v as u64)) {
            return Err(Error(format!("{}: VecShape expects {key} {dims:?}, found {shape:?}", self.file.path.display())));
        }
        self.file.f32(key).map_err(|e| Error(e.0))
    }

    pub fn vec(&self, key: &str, n: usize) -> Result<DevBuf> {
        DevBuf::from_f32(self.ctx.gpu, &self.values(key, &[n])?)
    }

    pub fn norm(&self, name: &str, n: usize) -> Result<Norm> {
        Ok(Norm { scale: self.vec(&format!("{name}.weight"), n)?, bias: self.vec(&format!("{name}.bias"), n)?, n })
    }

    pub fn linear(&self, key: &str, k: usize, n: usize) -> Result<Lin> {
        self.projection(key, &[k], n, true)
    }

    pub fn projection(&self, key: &str, input: &[usize], n: usize, bias: bool) -> Result<Lin> {
        let dims = [&[n], input].concat();
        let values = self.values(&format!("{key}.weight"), &dims)?;
        let b = if bias { Some(self.vec(&format!("{key}.bias"), n)?) } else { None };
        Ok(Lin { w: self.ctx.upload(&values)?, bias: b, k: input.iter().product(), n })
    }

    /// Stacked projections are interleaved *within* heads. Regroup them into contiguous
    /// Q, K, V matrices at load so each projection can feed the shared SYCL attention.
    pub fn split<const N: usize>(&self, keys: &[&str], input: usize, width: usize, heads: usize) -> Result<[Lin; N]> {
        let mut source = Vec::with_capacity(input * width * N);
        for key in keys {
            source.extend(self.values(&format!("{key}.weight"), &[width * N / keys.len(), input])?);
        }
        let mut pieces = Vec::with_capacity(N);
        for stream in 0..N {
            let slice = unpack(&source, N, stream, width * input / heads);
            pieces.push(Lin { w: self.ctx.upload(&slice)?, bias: None, k: input, n: width });
        }
        pieces.try_into().map_err(|_| Error("VecShape projection count".into()))
    }

    pub fn mlp(&self, name: &str, width: usize) -> Result<Mlp> {
        Ok(Mlp(self.linear(&format!("{name}.0"), width, width * 4)?, self.linear(&format!("{name}.2"), width * 4, width)?))
    }
}

fn unpack(source: &[f32], count: usize, stream: usize, size: usize) -> Vec<f32> {
    source.chunks_exact(size * count).flat_map(|head| head[stream * size..(stream + 1) * size].iter().copied()).collect()
}

pub(super) struct Lin {
    w: DevBuf,
    pub bias: Option<DevBuf>,
    k: usize,
    n: usize,
}

impl Lin {
    pub fn run(&self, nsd: &Nsd, x: &DevBuf, rows: usize, out: &DevBuf) -> Result<()> {
        x.bounds(0, rows * self.k * 2)?;
        out.bounds(0, rows * self.n * 2)?;
        nsd.linear(
            x.ptr(),
            Dt::F16,
            rows,
            self.k,
            self.w.ptr(),
            self.n,
            self.bias.as_ref().map_or(none(), |b| b.ptr().cast_const()),
            out.ptr(),
            Dt::F16,
        )
    }
}

pub(super) struct Norm {
    scale: DevBuf,
    bias: DevBuf,
    n: usize,
}

impl Norm {
    pub fn apply(&self, nsd: &Nsd, x: &DevBuf, rows: usize, out: &DevBuf) -> Result<()> {
        self.with(nsd, x, rows, out, Dt::F16, 1e-6)
    }

    pub fn with(&self, nsd: &Nsd, x: &DevBuf, rows: usize, out: &DevBuf, dt: Dt, eps: f32) -> Result<()> {
        x.bounds(0, rows * self.n * if dt == Dt::F32 { 4 } else { 2 })?;
        out.bounds(0, rows * self.n * 2)?;
        nsd.layer_norm(x.ptr(), dt, rows, self.n, self.scale.ptr(), self.bias.ptr(), eps, out.ptr(), Dt::F16)
    }
}

pub(super) struct Mlp(pub Lin, pub Lin);

impl Mlp {
    pub fn run(&self, nsd: &Nsd, x: &DevBuf, rows: usize, mid: &DevBuf, out: &DevBuf) -> Result<()> {
        self.0.run(nsd, x, rows, mid)?;
        nsd.gelu(mid.ptr(), Dt::F16, rows * self.0.n, false)?;
        self.1.run(nsd, mid, rows, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_interleaving_spans_projection_boundaries() {
        let all: Vec<_> = (0..24).map(|x| x as f32).collect();
        assert_eq!(unpack(&all, 3, 1, 2), [2., 3., 8., 9., 14., 15., 20., 21.]);
        assert_eq!(unpack(&all, 2, 0, 3), [0., 1., 2., 6., 7., 8., 12., 13., 14., 18., 19., 20.]);
    }
}
