//! The content encoder: Whisper-small's encoder (openai/whisper-small: two convolutions with GELU over the 80-band log mel of a 30 s window, the
//! learned positions, 12 pre-norm layers of attention and a GELU MLP, a last layer norm; 768 wide, 12 heads, 50 frames a second), read from
//! the checkpoint's safetensors (the decoder's tensors stay on the disk). Half matrices, a float32 residual stream, the shared kernels'
//! products and attention. Seed-VC feeds it a whole window whatever the recording's length (zeros after the end) and keeps the frames
//! the recording covers.

use std::path::Path;
use std::sync::Arc;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

use crate::ops::{Lin, Ops};

pub const D: usize = 768;
pub const LAYERS: usize = 12;
pub const HEADS: usize = 12;
pub const FFN: usize = 3072;
pub const MELS: usize = 80;
/// the window's frames out (30 s at 50 a second)
pub const FRAMES: usize = 1500;
const EPS: f32 = 1e-5;

struct Ln {
    w: DevBuf,
    b: DevBuf,
}

struct Layer {
    ln1: Ln,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    ln2: Ln,
    fc1: Lin,
    fc2: Lin,
}

pub struct WhisperEncoder {
    conv1_w: DevBuf,
    conv1_b: DevBuf,
    conv2_w: DevBuf,
    conv2_b: DevBuf,
    pos: DevBuf,
    layers: Vec<Layer>,
    ln: Ln,
}

fn want(st: &SafeTensors, name: &str, len: usize) -> Result<Vec<f32>> {
    let v = st.f32(name).map_err(|e| Error(e.0))?;
    if v.len() != len {
        return Err(Error(format!("whisper-small: {name} has {} values, expected {len} (a different Whisper size?)", v.len())));
    }
    Ok(v)
}

impl WhisperEncoder {
    pub fn load(ops: &Ops, gpu: &Arc<Gpu>, path: &Path) -> Result<WhisperEncoder> {
        let st = SafeTensors::open(path).map_err(|e| Error(e.0))?;
        let up = |n: &str, len: usize| -> Result<DevBuf> { DevBuf::from_f32(gpu, &want(&st, n, len)?).map_err(|e| Error(e.0)) };
        let e = "model.encoder";
        let ln = |p: &str| -> Result<Ln> { Ok(Ln { w: up(&format!("{p}.weight"), D)?, b: up(&format!("{p}.bias"), D)? }) };
        let lin = |p: &str, n: usize, k: usize, bias: bool| -> Result<Lin> {
            let w = want(&st, &format!("{p}.weight"), n * k)?;
            let b = if bias { Some(want(&st, &format!("{p}.bias"), n)?) } else { None };
            Lin::from_host(ops, &w, n, k, b.as_deref(), true)
        };
        let mut layers = Vec::new();
        for i in 0..LAYERS {
            let p = format!("{e}.layers.{i}");
            layers.push(Layer {
                ln1: ln(&format!("{p}.self_attn_layer_norm"))?,
                q: lin(&format!("{p}.self_attn.q_proj"), D, D, true)?,
                k: lin(&format!("{p}.self_attn.k_proj"), D, D, false)?,
                v: lin(&format!("{p}.self_attn.v_proj"), D, D, true)?,
                o: lin(&format!("{p}.self_attn.out_proj"), D, D, true)?,
                ln2: ln(&format!("{p}.final_layer_norm"))?,
                fc1: lin(&format!("{p}.fc1"), FFN, D, true)?,
                fc2: lin(&format!("{p}.fc2"), D, FFN, true)?,
            });
        }
        Ok(WhisperEncoder {
            conv1_w: up(&format!("{e}.conv1.weight"), D * MELS * 3)?,
            conv1_b: up(&format!("{e}.conv1.bias"), D)?,
            conv2_w: up(&format!("{e}.conv2.weight"), D * D * 3)?,
            conv2_b: up(&format!("{e}.conv2.bias"), D)?,
            pos: up(&format!("{e}.embed_positions.weight"), FRAMES * D)?,
            layers,
            ln: ln(&format!("{e}.layer_norm"))?,
        })
    }

    pub fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.q.bytes() + l.k.bytes() + l.v.bytes() + l.o.bytes() + l.fc1.bytes() + l.fc2.bytes()).sum::<usize>() + self.pos.len + self.conv1_w.len + self.conv2_w.len
    }

    /// The encoder over one window's features [80, 3000] (front::whisper_features): the output [1500, 768] as floats
    pub fn run(&self, ops: &Ops, nsd: &Nsd, feats: &[f32]) -> Result<Vec<f32>> {
        let gpu = &ops.gpu;
        let e = |x: nextsycl_core::Error| Error(x.0);
        let t = crate::front::WINDOW_FRAMES;
        if feats.len() != MELS * t {
            return Err(Error(format!("a window of {} features, not {}", feats.len(), MELS * t)));
        }
        let mel = DevBuf::from_f32(gpu, feats).map_err(e)?;
        let c1 = DevBuf::f32(gpu, D * t).map_err(e)?;
        let c2 = DevBuf::f32(gpu, D * FRAMES).map_err(e)?;
        nsd.conv1d(mel.ptr(), 1, MELS, t, self.conv1_w.ptr(), D, 3, self.conv1_b.ptr(), 1, 1, 1, c1.ptr(), t).map_err(e)?;
        nsd.gelu(c1.ptr(), Dt::F32, D * t, false).map_err(e)?;
        nsd.conv1d(c1.ptr(), 1, D, t, self.conv2_w.ptr(), D, 3, self.conv2_b.ptr(), 2, 1, 1, c2.ptr(), FRAMES).map_err(e)?;
        nsd.gelu(c2.ptr(), Dt::F32, D * FRAMES, false).map_err(e)?;
        let x = DevBuf::f32(gpu, FRAMES * D).map_err(e)?;
        ops.transpose(c2.fp(), D, FRAMES, x.fp())?;
        nsd.gate_add(x.ptr(), Dt::F32, FRAMES, D, self.pos.ptr(), Dt::F32, none(), none()).map_err(e)?;
        let h16 = |n: usize| DevBuf::new(gpu, n * 2);
        let (h, q, k, v, att, y, ff) = (h16(FRAMES * D).map_err(e)?, h16(FRAMES * D).map_err(e)?, h16(FRAMES * D).map_err(e)?, h16(FRAMES * D).map_err(e)?,
                                        h16(FRAMES * D).map_err(e)?, h16(FRAMES * D).map_err(e)?, h16(FRAMES * FFN).map_err(e)?);
        let norm = |x: &DevBuf, n: &Ln, out: &DevBuf| nsd.layer_norm(x.ptr(), Dt::F32, FRAMES, D, n.w.ptr(), n.b.ptr(), EPS, out.ptr(), Dt::F16).map_err(e);
        for l in &self.layers {
            norm(&x, &l.ln1, &h)?;
            l.q.apply(nsd, h.ptr(), FRAMES, q.ptr(), Dt::F16)?;
            l.k.apply(nsd, h.ptr(), FRAMES, k.ptr(), Dt::F16)?;
            l.v.apply(nsd, h.ptr(), FRAMES, v.ptr(), Dt::F16)?;
            nsd.attention(q.ptr(), k.ptr(), v.ptr(), Dt::F16, FRAMES, HEADS, D / HEADS, D, att.ptr(), Dt::F16).map_err(e)?;
            l.o.apply(nsd, att.ptr(), FRAMES, y.ptr(), Dt::F16)?;
            nsd.gate_add(x.ptr(), Dt::F32, FRAMES, D, y.ptr(), Dt::F16, none(), none()).map_err(e)?;
            norm(&x, &l.ln2, &h)?;
            l.fc1.apply(nsd, h.ptr(), FRAMES, ff.ptr(), Dt::F16)?;
            nsd.gelu(ff.ptr(), Dt::F16, FRAMES * FFN, false).map_err(e)?;
            l.fc2.apply(nsd, ff.ptr(), FRAMES, y.ptr(), Dt::F16)?;
            nsd.gate_add(x.ptr(), Dt::F32, FRAMES, D, y.ptr(), Dt::F16, none(), none()).map_err(e)?;
        }
        let out = DevBuf::f32(gpu, FRAMES * D).map_err(e)?;
        nsd.layer_norm(x.ptr(), Dt::F32, FRAMES, D, self.ln.w.ptr(), self.ln.b.ptr(), EPS, out.ptr(), Dt::F32).map_err(e)?;
        gpu.sync().map_err(e)?;
        out.to_f32().map_err(e)
    }
}
