//! RedAE (fireredtts3/redae/redae.py): the audio autoencoder - 24 kHz waves to 64-wide latents at 25 a second and back.
//!
//! ```text
//!   encode: 480-sample frames (50 a second) -> two linears (no activation between) -> 18 Qwen3 layers of 896, causal over a
//!           sliding window of 64 -> pairs of rows + a class row through 4 Qwen3 layers (causal, the class row last: its
//!           output is the pair's) -> a linear to 64
//!   decode: a linear to two rows of 896 a latent -> 18 Qwen3 layers (the window again) -> a linear to 1,922 (the log magnitude
//!           and the phase of 961 bins) -> the inverse STFT (1,920 points, hop 480, "same" padding)
//! ```

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::Nsd;

use crate::lm::Lm;
use crate::model::Proj;
use crate::ops::{Ops, Shards};

pub const SAMPLE_RATE: u32 = 24000;
/// samples a latent
pub const HOP: usize = 960;
const FRAME: usize = 480;
const NFFT: usize = 1920;
const WINDOW: usize = 64;
const H: usize = 896;

pub struct Redae {
    in1: Proj,
    in2: Proj,
    enc: Lm,
    cls: DevBuf,
    down: Lm,
    enc_out: Proj,
    dec_in: Proj,
    dec: Lm,
    head: Proj,
    window: DevBuf,
}

impl Redae {
    pub fn load(ops: &Ops, f: &Shards) -> Result<Redae> {
        Ok(Redae {
            in1: Proj::load(ops, f, "encoder.in_proj.0")?,
            in2: Proj::load(ops, f, "encoder.in_proj.1")?,
            enc: Lm::load(ops, f, "encoder.qwen3.", 1e-6, 10_000.0)?,
            cls: f.dev_f32(ops, "encoder.downsample.cls_tok")?,
            down: Lm::load(ops, f, "encoder.downsample.qwen3.", 1e-6, 10_000.0)?,
            enc_out: Proj::load(ops, f, "encoder.out_proj")?,
            dec_in: Proj::load(ops, f, "decoder.in_proj")?,
            dec: Lm::load(ops, f, "decoder.qwen3.", 1e-6, 10_000.0)?,
            head: Proj::load(ops, f, "decoder.istft_head.out")?,
            window: f.dev_f32(ops, "decoder.istft_head.istft.window")?,
        })
    }

    /// 24 kHz samples (a multiple of 3,840: the engine pads) to latents [n / 960, 64], also the encoder's hidden rows
    /// after its Qwen3 and after the downsample when `keep` is given
    pub fn encode(&self, ops: &Ops, nsd: &Nsd, wav: &[f32], keep: Option<&mut Vec<Vec<f32>>>) -> Result<Vec<f32>> {
        if wav.is_empty() || !wav.len().is_multiple_of(2 * FRAME) {
            return Err(Error(format!("RedAE takes whole latents (a multiple of {HOP} samples), not {}", wav.len())));
        }
        let t = wav.len() / FRAME;
        let g = &ops.gpu;
        let xh = DevBuf::new(g, t * H * 2)?;
        let x = DevBuf::from_f32(g, wav)?;
        let c = self.enc.cache(ops, t, 0)?;
        let tmp = DevBuf::f32(g, t * H)?;
        self.in1.apply(ops, nsd, x.fp(), t, &xh, tmp.fp())?;
        self.in2.apply(ops, nsd, tmp.fp(), t, &xh, c.x.fp())?;
        self.enc.local(ops, nsd, &c, t, t, WINDOW)?;
        let n = t / 2;
        let d = self.down.cache(ops, 3 * n, 0)?;
        ops.group_in(c.out.fp(), &self.cls, n, 2, H, false, d.x.fp())?;
        self.down.local(ops, nsd, &d, 3 * n, 3, 0)?;
        let y = DevBuf::f32(g, n * H)?;
        ops.rows(d.out.fp(), y.fp(), n, H, 3, 2)?;
        let out = DevBuf::f32(g, n * 64)?;
        self.enc_out.apply(ops, nsd, y.fp(), n, &xh, out.fp())?;
        if let Some(k) = keep {
            k.push(c.out.to_f32()?[..t * H].to_vec());
            k.push(y.to_f32()?);
        }
        out.to_f32()
    }

    /// Latents [n, 64] to 24 kHz samples [n * 960]
    pub fn decode(&self, ops: &Ops, nsd: &Nsd, lat: &[f32]) -> Result<Vec<f32>> {
        let n = lat.len() / 64;
        if n == 0 {
            return Ok(Vec::new());
        }
        let g = &ops.gpu;
        let t = 2 * n;
        let x = DevBuf::from_f32(g, lat)?;
        let xh = DevBuf::new(g, t * H * 2)?;
        let c = self.dec.cache(ops, t, 0)?;
        self.dec_in.apply(ops, nsd, x.fp(), n, &xh, c.x.fp())?;
        self.dec.local(ops, nsd, &c, t, t, WINDOW)?;
        let spec_in = DevBuf::f32(g, t * (NFFT + 2))?;
        self.head.apply(ops, nsd, c.out.fp(), t, &xh, spec_in.fp())?;
        let reim = DevBuf::f32(g, t * (NFFT / 2 + 1) * 2)?;
        ops.spec(spec_in.fp(), t, NFFT / 2 + 1, reim.fp())?;
        let frames = DevBuf::f32(g, t * NFFT)?;
        ops.irfft(reim.fp(), t, NFFT, &self.window, frames.fp())?;
        let out = DevBuf::f32(g, t * FRAME)?;
        ops.ola(frames.fp(), t, NFFT, FRAME, (NFFT - FRAME) / 2, &self.window, out.fp())?;
        out.to_f32()
    }
}
