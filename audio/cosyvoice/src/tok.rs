//! The speech tokenizer (S3 tokenizer v3 of CosyVoice3, `speech_tokenizer_v3.onnx`): a recording's 128-band log mel at 100 frames a second
//! to FSQ tokens at 25 a second (6,561 = 3^8 of them).
//!
//! ```text
//!   mel [128, T] -> conv 128 -> 1,280 (kernel 3, stride 2), GELU -> conv 1,280 (kernel 3, stride 2), GELU            T / 4 rows
//!   12 blocks of 1,280: x += attn(LN(x)); x += mlp(LN(x)) where attn = out(softmax(rope(q) rope(k)^T / 8) v) + fsmn(v)
//!        (20 heads of 64, rotate-half rotary at base 10,000, the key without a bias; fsmn: a depthwise convolution of 31 over v, plus v)
//!        mlp = GELU(x W1 + b1) W2 + b2 (5,120 wide)
//!   FSQ: 8 numbers = tanh(x Wd + bd) * 0.999, rounded to -1 / 0 / 1, read as a base-3 number
//! ```
//! The weights are read from the ONNX file's own graph, walked by node name (the MatMul weights are stored [in, out]). Float32 on the card
//! (the 969 MB file stays that size there): the codes decide the words, and a rounding is a threshold.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{Dt, Nsd};

use crate::onnx::Graph;
use crate::ops::{fp, Lin, Ops};

pub const DIM: usize = 1280;
pub const HEADS: usize = 20;
pub const HEAD: usize = 64;
pub const LAYERS: usize = 12;
pub const MELS: usize = 128;
const FSMN_K: usize = 31;

struct Block {
    ln1_w: DevBuf,
    ln1_b: DevBuf,
    qkv: Lin,
    out: Lin,
    fsmn: DevBuf,
    ln2_w: DevBuf,
    ln2_b: DevBuf,
    up: Lin,
    down: Lin,
}

pub struct SpeechTokenizer {
    conv1_w: DevBuf,
    conv1_b: DevBuf,
    conv2_w: DevBuf,
    conv2_b: DevBuf,
    blocks: Vec<Block>,
    fsq: Lin,
    inv_freq: DevBuf,
}

/// A graph's named tensor, its size checked
fn tensor<'a>(g: &'a Graph, name: &str, len: usize) -> Result<&'a [f32]> {
    let t = g.tensors.get(name).ok_or_else(|| Error(format!("speech_tokenizer_v3.onnx has no tensor {name}")))?;
    if t.data.len() != len {
        return Err(Error(format!("speech_tokenizer_v3.onnx: {name} has {} values, expected {len}", t.data.len())));
    }
    Ok(&t.data)
}

/// The named tensor among a node's inputs (the weight or the bias of an Add / Mul node: the one input that is a stored tensor)
fn param<'a>(g: &'a Graph, node: &str, len: usize) -> Result<&'a [f32]> {
    let n = g.nodes.iter().find(|n| n.name == node).ok_or_else(|| Error(format!("speech_tokenizer_v3.onnx has no node {node}")))?;
    let found = n.inputs.iter().find(|i| g.tensors.get(*i).is_some_and(|t| t.data.len() == len));
    match found {
        Some(i) => tensor(g, i, len),
        None => Err(Error(format!("speech_tokenizer_v3.onnx: node {node} has no input of {len} values"))),
    }
}

/// The weight of a MatMul node, stored [in, out], as [out, in]
fn matmul(g: &Graph, node: &str, k: usize, n: usize) -> Result<Vec<f32>> {
    let w = param(g, node, k * n)?;
    let mut t = vec![0f32; k * n];
    for i in 0..k {
        for o in 0..n {
            t[o * k + i] = w[i * n + o];
        }
    }
    Ok(t)
}

fn up(ops: &Ops, v: &[f32]) -> Result<DevBuf> {
    DevBuf::from_f32(&ops.gpu, v).map_err(|e| Error(e.0))
}

impl SpeechTokenizer {
    pub fn load(ops: &Ops, g: &Graph) -> Result<SpeechTokenizer> {
        let conv = |name: &str, co: usize, ci: usize| -> Result<(DevBuf, DevBuf)> {
            let n = g.nodes.iter().find(|n| n.name == name).ok_or_else(|| Error(format!("speech_tokenizer_v3.onnx has no node {name}")))?;
            let w = tensor(g, &n.inputs[1], co * ci * 3)?;
            let b = tensor(g, &n.inputs[2], co)?;
            Ok((up(ops, w)?, up(ops, b)?))
        };
        let (conv1_w, conv1_b) = conv("/conv1/Conv", DIM, MELS)?;
        let (conv2_w, conv2_b) = conv("/conv2/Conv", DIM, DIM)?;
        let mut blocks = Vec::new();
        for i in 0..LAYERS {
            let p = format!("/blocks.{i}");
            // the key has no bias: a zero one keeps the three products one matrix
            let (wq, wk, wv) = (matmul(g, &format!("{p}/attn/query/MatMul"), DIM, DIM)?, matmul(g, &format!("{p}/attn/key/MatMul"), DIM, DIM)?,
                                matmul(g, &format!("{p}/attn/value/MatMul"), DIM, DIM)?);
            let (bq, bv) = (param(g, &format!("{p}/attn/query/Add"), DIM)?, param(g, &format!("{p}/attn/value/Add"), DIM)?);
            let w: Vec<f32> = [wq, wk, wv].concat();
            let b: Vec<f32> = [bq.to_vec(), vec![0f32; DIM], bv.to_vec()].concat();
            let qkv = Lin::from_host(ops, &w, 3 * DIM, DIM, Some(&b), false)?;
            let out = Lin::from_host(ops, &matmul(g, &format!("{p}/attn/out/MatMul"), DIM, DIM)?, DIM, DIM, Some(param(g, &format!("{p}/attn/out/Add"), DIM)?), false)?;
            let fsmn = up(ops, tensor(g, &format!("blocks.{i}.attn.fsmn_block.weight"), DIM * FSMN_K)?)?;
            let upm = Lin::from_host(ops, &matmul(g, &format!("{p}/mlp/mlp.0/MatMul"), DIM, 4 * DIM)?, 4 * DIM, DIM, Some(param(g, &format!("{p}/mlp/mlp.0/Add"), 4 * DIM)?), false)?;
            let down = Lin::from_host(ops, &matmul(g, &format!("{p}/mlp/mlp.2/MatMul"), 4 * DIM, DIM)?, DIM, 4 * DIM, Some(param(g, &format!("{p}/mlp/mlp.2/Add"), DIM)?), false)?;
            blocks.push(Block {
                ln1_w: up(ops, param(g, &format!("{p}/attn_ln/Mul"), DIM)?)?,
                ln1_b: up(ops, param(g, &format!("{p}/attn_ln/Add_1"), DIM)?)?,
                qkv,
                out,
                fsmn,
                ln2_w: up(ops, param(g, &format!("{p}/mlp_ln/Mul"), DIM)?)?,
                ln2_b: up(ops, param(g, &format!("{p}/mlp_ln/Add_1"), DIM)?)?,
                up: upm,
                down,
            });
        }
        let fsq = Lin::from_host(ops, &matmul(g, "/quantizer/project_in/MatMul", DIM, 8)?, 8, DIM, Some(tensor(g, "quantizer.project_in.bias", 8)?), false)?;
        let inv_freq: Vec<f32> = (0..HEAD / 2).map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / HEAD as f32)).collect();
        Ok(SpeechTokenizer { conv1_w, conv1_b, conv2_w, conv2_b, blocks, fsq, inv_freq: up(ops, &inv_freq)? })
    }

    pub fn bytes(&self) -> usize {
        self.blocks.iter().map(|b| b.qkv.bytes() + b.out.bytes() + b.up.bytes() + b.down.bytes() + b.fsmn.len + 4 * DIM * 4).sum::<usize>() + self.conv1_w.len + self.conv2_w.len
    }

    /// The encoder's output [rows, 1,280] on the card for a mel [128, frames] (channel-first, on the host)
    pub fn encode(&self, ops: &Ops, nsd: &Nsd, mel: &[f32], frames: usize) -> Result<(DevBuf, usize)> {
        let gpu = &ops.gpu;
        let x = DevBuf::from_f32(gpu, mel).map_err(|e| Error(e.0))?;
        let l1 = (frames + 2 - 3) / 2 + 1;
        let a = DevBuf::f32(gpu, DIM * l1).map_err(|e| Error(e.0))?;
        ops.conv1d(x.fp(), 1, MELS, frames, &self.conv1_w, DIM, 3, Some(&self.conv1_b), 2, 1, 1, 1, a.fp())?;
        nsd.gelu(a.ptr(), Dt::F32, DIM * l1, false).map_err(|e| Error(e.0))?;
        let l2 = (l1 + 2 - 3) / 2 + 1;
        let c = DevBuf::f32(gpu, DIM * l2).map_err(|e| Error(e.0))?;
        ops.conv1d(a.fp(), 1, DIM, l1, &self.conv2_w, DIM, 3, Some(&self.conv2_b), 2, 1, 1, 1, c.fp())?;
        nsd.gelu(c.ptr(), Dt::F32, DIM * l2, false).map_err(|e| Error(e.0))?;
        let l = l2;
        let xs = DevBuf::f32(gpu, l * DIM).map_err(|e| Error(e.0))?;
        ops.transpose(c.fp(), DIM, l, xs.fp())?;
        let (h, qkv, att, o, fs) = (DevBuf::f32(gpu, l * DIM).map_err(|e| Error(e.0))?, DevBuf::f32(gpu, l * 3 * DIM).map_err(|e| Error(e.0))?,
                                    DevBuf::f32(gpu, l * DIM).map_err(|e| Error(e.0))?, DevBuf::f32(gpu, l * DIM).map_err(|e| Error(e.0))?,
                                    DevBuf::f32(gpu, l * DIM).map_err(|e| Error(e.0))?);
        let mid = DevBuf::f32(gpu, l * 4 * DIM).map_err(|e| Error(e.0))?;
        for b in &self.blocks {
            nsd.layer_norm(xs.ptr(), Dt::F32, l, DIM, b.ln1_w.ptr(), b.ln1_b.ptr(), 1e-5, h.ptr(), Dt::F32).map_err(|e| Error(e.0))?;
            b.qkv.apply(nsd, h.ptr(), l, qkv.ptr(), Dt::F32)?;
            ops.rope(qkv.fp(), 3 * DIM, l, l, HEADS, HEAD, &self.inv_freq, 0)?;
            ops.rope(fp(&qkv, DIM), 3 * DIM, l, l, HEADS, HEAD, &self.inv_freq, 0)?;
            ops.fsmn(fp(&qkv, 2 * DIM), 3 * DIM, l, DIM, FSMN_K, &b.fsmn, fs.fp())?;
            nsd.attention(qkv.ptr(), fp(&qkv, DIM) as *const _, fp(&qkv, 2 * DIM) as *const _, Dt::F32, l, HEADS, HEAD, 3 * DIM, att.ptr(), Dt::F32).map_err(|e| Error(e.0))?;
            b.out.apply(nsd, att.ptr(), l, o.ptr(), Dt::F32)?;
            ops.add(o.fp(), fs.fp(), l * DIM)?;
            ops.add(xs.fp(), o.fp(), l * DIM)?;
            nsd.layer_norm(xs.ptr(), Dt::F32, l, DIM, b.ln2_w.ptr(), b.ln2_b.ptr(), 1e-5, h.ptr(), Dt::F32).map_err(|e| Error(e.0))?;
            b.up.apply(nsd, h.ptr(), l, mid.ptr(), Dt::F32)?;
            nsd.gelu(mid.ptr(), Dt::F32, l * 4 * DIM, false).map_err(|e| Error(e.0))?;
            b.down.apply(nsd, mid.ptr(), l, o.ptr(), Dt::F32)?;
            ops.add(xs.fp(), o.fp(), l * DIM)?;
        }
        gpu.sync().map_err(|e| Error(e.0))?;
        Ok((xs, l))
    }

    /// The FSQ codes of an encoder output [rows, 1,280] on the card
    pub fn quantize(&self, nsd: &Nsd, hidden: &DevBuf, rows: usize) -> Result<Vec<i32>> {
        let gpu = hidden.gpu();
        let o = DevBuf::f32(gpu, rows * 8).map_err(|e| Error(e.0))?;
        self.fsq.apply(nsd, hidden.ptr(), rows, o.ptr(), Dt::F32)?;
        gpu.sync().map_err(|e| Error(e.0))?;
        Ok(codes(&o.to_f32().map_err(|e| Error(e.0))?))
    }

    /// The speech tokens of a recording's mel [128, frames]
    pub fn tokens(&self, ops: &Ops, nsd: &Nsd, mel: &[f32], frames: usize) -> Result<Vec<i32>> {
        let (h, rows) = self.encode(ops, nsd, mel, frames)?;
        self.quantize(nsd, &h, rows)
    }
}

/// FSQ codes from the projected numbers [rows, 8]
pub fn codes(p: &[f32]) -> Vec<i32> {
    p.chunks_exact(8).map(|r| {
        let mut code = 0i32;
        let mut pow = 1i32;
        for v in r {
            let h = (v.tanh() * 0.999).round_ties_even() + 1.0;
            code += h as i32 * pow;
            pow *= 3;
        }
        code
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_read_eight_trits() {
        // all zero: every trit 1 -> 3^8 - 1 over 2 = 3280
        assert_eq!(codes(&[0.0; 8]), vec![3280]);
        // all strongly positive: trit 2 each -> 6560; all negative: 0
        assert_eq!(codes(&[5.0; 8]), vec![6560]);
        assert_eq!(codes(&[-5.0; 8]), vec![0]);
        // the first number sets the lowest trit
        assert_eq!(codes(&[5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), vec![3280 + 1]);
    }
}
