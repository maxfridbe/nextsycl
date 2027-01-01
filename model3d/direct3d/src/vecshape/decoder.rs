//! VecShape d92b1cb5 models/decoder.py, MIT. Decode field queries with full
//! cross-attention. All latent keys and values remain on the SYCL queue.
use super::ops::{read_half, write_half, Context, Lin, Mlp, Norm, Weights};
use nextsycl_core::{DevBuf, Error, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::{quant::f32_to_f16, safetensors::f16_to_f32};

const W: usize = 1536;
const HEADS: usize = 24;
const D: usize = W / HEADS;
const F: usize = 51;
const BATCH: usize = 8192;

fn decode(f: &Weights, latents: &[f32]) -> Result<DevBuf> {
    let n = f.ctx.nsd;
    let rows = latents.len() / 64;
    let buf = || f.ctx.half(rows * W);
    let (x, h, q, k, v) = (buf()?, buf()?, buf()?, buf()?, buf()?);
    let mid = f.ctx.half(rows * W * 4)?;
    let input = f.ctx.upload(latents)?;
    let embed = f.linear("x_embedder", 64, W)?;
    embed.run(n, &input, rows, &x)?;
    for i in 0..20 {
        let p = format!("transformer.{i}");
        let attention = f.norm(&format!("{p}.attention_norm"), W)?;
        let [wq, wk, wv] = f.split(&[&format!("{p}.packed")], W, W, HEADS)?;
        let qn = f.norm(&format!("{p}.query_norm"), D)?;
        let kn = f.norm(&format!("{p}.key_norm"), D)?;
        let output = f.linear(&format!("{p}.output"), W, W)?;
        let norm = f.norm(&format!("{p}.ff_norm"), W)?;
        let mlp = f.mlp(&format!("{p}.ff"), W)?;
        attention.apply(n, &x, rows, &h)?;
        wq.run(n, &h, rows, &q)?;
        wk.run(n, &h, rows, &k)?;
        wv.run(n, &h, rows, &v)?;
        qn.apply(n, &q, rows * HEADS, &q)?;
        kn.apply(n, &k, rows * HEADS, &k)?;
        n.attention_qk(q.ptr(), rows, W, k.ptr(), v.ptr(), rows, W, Dt::F16, HEADS, D, h.ptr(), Dt::F16)?;
        output.run(n, &h, rows, &q)?;
        n.gate_add(x.ptr(), Dt::F16, rows, W, q.ptr(), Dt::F16, none(), none())?;
        norm.apply(n, &x, rows, &h)?;
        mlp.run(n, &h, rows, &mid, &q)?;
        n.gate_add(x.ptr(), Dt::F16, rows, W, q.ptr(), Dt::F16, none(), none())?;
        n.wait()?;
    }
    Ok(x)
}

fn fourier(xyz: [f32; 3]) -> [f32; F] {
    let mut features = [0.; F];
    features[..3].copy_from_slice(&xyz);
    for (axis, x) in xyz.into_iter().enumerate() {
        for j in 0..8 {
            let i = 3 + axis * 8 + j;
            (features[i], features[i + 24]) = (x * (1 << j) as f32).sin_cos();
        }
    }
    features
}

pub(super) struct Field<'a> {
    n: &'a Nsd,
    coords: Lin,
    coordinate_norm: Norm,
    query: Lin,
    query_norm: Norm,
    output: Lin,
    ff_norm: Norm,
    ff: Mlp,
    readout: Norm,
    out: Lin,
    rows: usize,
    k: DevBuf,
    v: DevBuf,
    input: DevBuf,
    x: DevBuf,
    h: DevBuf,
    q: DevBuf,
    mid: DevBuf,
}

impl<'a> Field<'a> {
    pub fn load(cx: &'a Context, path: &str, latents: &[f32]) -> Result<Self> {
        let f = cx.load(path)?;
        let n = cx.nsd;
        let rows = latents.len() / 64;
        let tokens = decode(&f, latents)?;
        let norm = f.norm("field.norm0", W)?;
        let [wk, wv] = f.split(&["field.key_value"], W, W, HEADS)?;
        let kn = f.norm("field.key_norm", D)?;
        let k = cx.half(rows * W)?;
        let v = cx.half(rows * W)?;
        norm.apply(n, &tokens, rows, &tokens)?;
        wk.run(n, &tokens, rows, &k)?;
        wv.run(n, &tokens, rows, &v)?;
        kn.apply(n, &k, rows * HEADS, &k)?;
        n.wait()?;
        Ok(Self {
            n,
            coords: f.linear("field.coordinate_input", F, W)?,
            coordinate_norm: f.norm("field.coordinate_norm", W)?,
            query: f.projection("field.query", &[W], W, false)?,
            query_norm: f.norm("field.query_norm", D)?,
            output: f.linear("field.output", W, W)?,
            ff_norm: f.norm("field.norm1", W)?,
            ff: f.mlp("field.ff", W)?,
            readout: f.norm("field.outlayer.0", W)?,
            out: f.linear("field.outlayer.1", W, 1)?,
            rows,
            k,
            v,
            input: cx.half(BATCH * F)?,
            x: cx.half(BATCH * W)?,
            h: cx.half(BATCH * W)?,
            q: cx.half(BATCH * W)?,
            mid: cx.half(BATCH * W * 4)?,
        })
    }

    fn project(&self, points: &[[f32; 3]]) -> Result<usize> {
        // No query-query interaction. Pad only the tail so oneDNN can reuse shapes.
        let m = points.len().next_power_of_two().max(64);
        let mut features = vec![0.; m * F];
        for (dst, &p) in features.as_chunks_mut::<F>().0.iter_mut().zip(points) {
            dst.copy_from_slice(&fourier(p));
        }
        write_half(&self.input, &features)?;
        self.coords.run(self.n, &self.input, m, &self.x)?;
        self.coordinate_norm.apply(self.n, &self.x, m, &self.h)?;
        self.query.run(self.n, &self.h, m, &self.q)?;
        self.query_norm.apply(self.n, &self.q, m * HEADS, &self.q)?;
        Ok(m)
    }

    pub fn evaluate(&self, points: &[[f32; 3]]) -> Result<Vec<f32>> {
        let n = self.n;
        let mut result = Vec::with_capacity(points.len());
        for chunk in points.chunks(BATCH) {
            let m = self.project(chunk)?;
            n.attention_qk(
                self.q.ptr(),
                m,
                W,
                self.k.ptr(),
                self.v.ptr(),
                self.rows,
                W,
                Dt::F16,
                HEADS,
                D,
                self.h.ptr(),
                Dt::F16,
            )?;
            self.output.run(n, &self.h, m, &self.q)?;
            n.gate_add(self.x.ptr(), Dt::F16, m, W, self.q.ptr(), Dt::F16, none(), none())?;
            self.ff_norm.apply(n, &self.x, m, &self.h)?;
            self.ff.run(n, &self.h, m, &self.mid, &self.q)?;
            n.gate_add(self.x.ptr(), Dt::F16, m, W, self.q.ptr(), Dt::F16, none(), none())?;
            self.readout.with(n, &self.x, m, &self.h, Dt::F16, 1e-5)?;
            self.out.run(n, &self.h, m, &self.q)?;
            n.wait()?;
            for v in read_half(&self.q, chunk.len())? {
                if !v.is_finite() {
                    return Err(Error("VecShape field contains a nonfinite value".into()));
                }
                result.push(f16_to_f32(f32_to_f16(v.tanh())));
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn field_coord_embedding_is_axis_major_with_no_pi() {
        let f = fourier([1., 2., 3.]);
        assert_eq!(f[..3], [1., 2., 3.]);
        assert_eq!(f[10], 128f32.sin());
        assert_eq!(f[11], 2f32.sin());
        assert_eq!(f[43], 3f32.cos());
    }
}
