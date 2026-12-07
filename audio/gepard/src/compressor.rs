//! The voice: gepard_inference's RefCompressor, a Q-Former that turns a recording's codec codes [T, 32] into the 8
//! speaker tokens the prompt starts with. The codes are dequantized to [-1, 1], projected to 1,024, given sinusoidal
//! positions; 8 learned queries go through 2 blocks (self-attention, cross-attention to the recording, SwiGLU, each
//! pre-norm RMS), a final RMS norm and a learned scale.
//!
//! Its products run on the GPU (half matrices); the norms, the attention (8 queries of 8 heads x 128) and the input
//! projection (32 wide) on the host in float32. It runs once a voice (the engine keeps the result).

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::Nsd;

use crate::lm::{level, CHANNELS, HIDDEN};
use crate::ops::{nul, Mat, Ops, Weights};

const QUERIES: usize = 8;
const HEADS: usize = 8;
const FFN: usize = 4096;
const EPS: f32 = 1e-6;

struct Block {
    norm_self: Vec<f32>,
    self_qkv: Mat,
    self_out: Mat,
    norm_cross: Vec<f32>,
    cross_q: Mat,
    cross_kv: Mat,
    cross_out: Mat,
    norm_ffn: Vec<f32>,
    gu: Mat,
    down: Mat,
}

pub struct Compressor {
    input_w: Vec<f32>,
    input_b: Vec<f32>,
    queries: Vec<f32>,
    blocks: Vec<Block>,
    final_norm: Vec<f32>,
    scale: f32,
}

/// x [rows, c] RMS-normed by w (each row), float32 as the reference's RMSNorm
fn rms(x: &[f32], c: usize, w: &[f32]) -> Vec<f32> {
    x.chunks_exact(c).flat_map(|r| {
        let ms = r.iter().map(|v| v * v).sum::<f32>() / c as f32;
        let inv = 1.0 / (ms + EPS).sqrt();
        r.iter().zip(w).map(move |(v, w)| v * inv * w)
    }).collect()
}

/// Attention of q [nq, H x d] (rows `qs` floats apart) to k, v [nk, H x d] (rows `ks` apart, from `ko` / `vo` in them), no
/// mask: out [nq, H x d]
#[allow(clippy::too_many_arguments)]
fn attend(q: &[f32], qs: usize, k: &[f32], v: &[f32], ks: usize, ko: usize, vo: usize, nq: usize, nk: usize, h: usize, d: usize) -> Vec<f32> {
    let scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0f32; nq * h * d];
    let mut p = vec![0f32; nk];
    for i in 0..nq {
        for hh in 0..h {
            let qi = &q[i * qs + hh * d..i * qs + (hh + 1) * d];
            let mut mx = f32::NEG_INFINITY;
            for (j, pj) in p.iter_mut().enumerate() {
                let kj = &k[j * ks + ko + hh * d..j * ks + ko + (hh + 1) * d];
                *pj = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                mx = mx.max(*pj);
            }
            let mut sum = 0f32;
            for pj in p.iter_mut() {
                *pj = (*pj - mx).exp();
                sum += *pj;
            }
            let o = &mut out[i * h * d + hh * d..i * h * d + (hh + 1) * d];
            for (j, pj) in p.iter().enumerate() {
                let vj = &v[j * ks + vo + hh * d..j * ks + vo + (hh + 1) * d];
                for (a, b) in o.iter_mut().zip(vj) {
                    *a += pj * b;
                }
            }
            for a in o.iter_mut() {
                *a /= sum;
            }
        }
    }
    out
}

/// Codes [T, 32] dequantized as gepard_inference's dequantize_codes: (code - L / 2) / (L / 2)
pub fn dequantize(codes: &[u8]) -> Vec<f32> {
    codes.iter().enumerate().map(|(i, c)| {
        let half = (level(i % CHANNELS) / 2) as f32;
        (*c as f32 - half) / half
    }).collect()
}

impl Compressor {
    pub fn load(ops: &Ops, f: &Weights) -> Result<Compressor> {
        let p = "ref_compressor.";
        let mut blocks = Vec::new();
        for b in 0.. {
            let pre = format!("{p}blocks.{b}.");
            if f.find(&format!("{pre}norm_self.weight")).is_err() {
                break;
            }
            let n = |s: &str| format!("{pre}{s}.weight");
            let (sq, sk, sv) = (n("self_attn.q_proj"), n("self_attn.k_proj"), n("self_attn.v_proj"));
            let (ck, cv) = (n("cross_attn.k_proj"), n("cross_attn.v_proj"));
            let (g, u) = (n("ffn.gate_proj"), n("ffn.up_proj"));
            blocks.push(Block {
                norm_self: f.f32(&n("norm_self"))?,
                self_qkv: f.mat(ops, &[(&sq, 0, HIDDEN), (&sk, 0, HIDDEN), (&sv, 0, HIDDEN)])?,
                self_out: f.mat1(ops, &n("self_attn.out_proj"))?,
                norm_cross: f.f32(&n("norm_cross"))?,
                cross_q: f.mat1(ops, &n("cross_attn.q_proj"))?,
                cross_kv: f.mat(ops, &[(&ck, 0, HIDDEN), (&cv, 0, HIDDEN)])?,
                cross_out: f.mat1(ops, &n("cross_attn.out_proj"))?,
                norm_ffn: f.f32(&n("norm_ffn"))?,
                gu: f.mat(ops, &[(&g, 0, FFN), (&u, 0, FFN)])?,
                down: f.mat1(ops, &n("ffn.down_proj"))?,
            });
        }
        if blocks.is_empty() {
            return Err(Error("no ref_compressor blocks in the checkpoint (a Gepard without voice cloning?)".into()));
        }
        Ok(Compressor {
            input_w: f.f32(&format!("{p}input_proj.weight"))?,
            input_b: f.f32(&format!("{p}input_proj.bias"))?,
            queries: f.f32(&format!("{p}queries"))?,
            blocks,
            final_norm: f.f32(&format!("{p}final_norm.weight"))?,
            scale: f.f32(&format!("{p}output_scale"))?.first().copied().unwrap_or(1.0),
        })
    }

    pub fn bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.self_qkv.bytes() + b.self_out.bytes() + b.cross_q.bytes() + b.cross_kv.bytes() + b.cross_out.bytes() + b.gu.bytes() + b.down.bytes())
            .sum()
    }

    /// x [m, k] (host) . W^T on the GPU, back on the host
    fn lin(&self, ops: &Ops, nsd: &Nsd, m: &Mat, x: &[f32]) -> Result<Vec<f32>> {
        let rows = x.len() / m.k;
        let xd = DevBuf::from_f32(&ops.gpu, x)?;
        let xh = DevBuf::new(&ops.gpu, rows * m.k * 2)?;
        let out = DevBuf::f32(&ops.gpu, rows * m.n)?;
        m.apply(ops, nsd, xd.fp(), rows, &xh, nul(), out.fp())?;
        ops.gpu.sync()?;
        out.to_f32()
    }

    /// The input features [T, 1,024]: the dequantized codes projected, plus the sinusoidal positions
    pub fn features(&self, codes: &[u8]) -> Vec<f32> {
        let x = dequantize(codes);
        let t = x.len() / CHANNELS;
        let half = HIDDEN / 2;
        let div: Vec<f32> = (0..half).map(|i| ((2 * i) as f32 * (-(10000f32.ln()) / HIDDEN as f32)).exp()).collect();
        let mut out = vec![0f32; t * HIDDEN];
        for r in 0..t {
            let xr = &x[r * CHANNELS..(r + 1) * CHANNELS];
            for o in 0..HIDDEN {
                let w = &self.input_w[o * CHANNELS..(o + 1) * CHANNELS];
                out[r * HIDDEN + o] = self.input_b[o] + w.iter().zip(xr).map(|(a, b)| a * b).sum::<f32>();
            }
            for (i, d) in div.iter().enumerate() {
                let a = r as f32 * d;
                out[r * HIDDEN + 2 * i] += a.sin();
                out[r * HIDDEN + 2 * i + 1] += a.cos();
            }
        }
        out
    }

    /// The 8 speaker tokens [8, 1,024] of a recording's codes [T, 32]
    pub fn prefix(&self, ops: &Ops, nsd: &Nsd, codes: &[u8]) -> Result<Vec<f32>> {
        if codes.is_empty() || !codes.len().is_multiple_of(CHANNELS) {
            return Err(Error(format!("{} codes: not frames of 32", codes.len())));
        }
        let feats = self.features(codes);
        let t = codes.len() / CHANNELS;
        let d = HIDDEN / HEADS;
        let mut q = self.queries.clone();
        for b in &self.blocks {
            // self-attention among the queries
            let h = rms(&q, HIDDEN, &b.norm_self);
            let qkv = self.lin(ops, nsd, &b.self_qkv, &h)?;
            let a = attend(&qkv, 3 * HIDDEN, &qkv, &qkv, 3 * HIDDEN, HIDDEN, 2 * HIDDEN, QUERIES, QUERIES, HEADS, d);
            for (x, y) in q.iter_mut().zip(self.lin(ops, nsd, &b.self_out, &a)?) {
                *x += y;
            }
            // cross-attention to the recording
            let h = rms(&q, HIDDEN, &b.norm_cross);
            let cq = self.lin(ops, nsd, &b.cross_q, &h)?;
            let kv = self.lin(ops, nsd, &b.cross_kv, &feats)?;
            let a = attend(&cq, HIDDEN, &kv, &kv, 2 * HIDDEN, 0, HIDDEN, QUERIES, t, HEADS, d);
            for (x, y) in q.iter_mut().zip(self.lin(ops, nsd, &b.cross_out, &a)?) {
                *x += y;
            }
            // SwiGLU
            let h = rms(&q, HIDDEN, &b.norm_ffn);
            let gu = self.lin(ops, nsd, &b.gu, &h)?;
            let act: Vec<f32> = gu.chunks_exact(2 * FFN).flat_map(|r| (0..FFN).map(move |i| {
                let g = r[i];
                g / (1.0 + (-g).exp()) * r[FFN + i]
            })).collect();
            for (x, y) in q.iter_mut().zip(self.lin(ops, nsd, &b.down, &act)?) {
                *x += y;
            }
        }
        Ok(rms(&q, HIDDEN, &self.final_norm).into_iter().map(|v| v * self.scale).collect())
    }
}
