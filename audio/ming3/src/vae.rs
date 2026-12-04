//! The AudioVAE (ming's audio_tokenizer/): 44.1 kHz speech to 12.5 latents a second of 64 and back.
//!
//! ```text
//!   encode  882-sample frames -> fc1, fc2 -> 24 Qwen2 layers (a window of 64 keys) -> four frames and a class row a patch
//!           -> 4 more layers -> each patch's class row -> fc3 -> [mean 64, scale 64]; the latent = mean + softplus(scale) * noise
//!   decode  latents -> x4 linear upsampling -> fc1 -> 24 layers -> a head of 3,530 (1,765 log magnitudes and phases) ->
//!           inverse FFT of 3,528 with the stored window, overlap-added at hop 882, normalised by the window's envelope
//! ```
//! The inverse transform is one float32 product on the card (the window and the real transform's weights in its matrix).

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::Nsd;

use crate::lm::Lm;
use crate::ops::{Lin, LinF32, Ops, Weights};

/// samples a frame (and the hop), frames a latent, the transform's length and its bins
pub const FRAME: usize = 882;
pub const PATCH: usize = 4;
pub const LATENT: usize = 64;
pub const NFFT: usize = 3528;
pub const BINS: usize = NFFT / 2 + 1;
/// samples a latent
pub const SPAN: usize = FRAME * PATCH;
/// The encoder runs 4 of its 24 layers: its Qwen2 model shares its config with the aggregator, whose `num_hidden_layers = 4`
/// (set after the encoder was built) is what the encoder's forward then loops to (`self.layers[:self.config.num_hidden_layers]`)
pub const ENCODER_LAYERS: usize = 4;

pub struct Vae {
    enc: Lm,
    agg: Lm,
    fc1: Lin,
    fc2: Lin,
    fc3: Lin,
    cls: DevBuf,
    dec: Lm,
    dec_fc1: Lin,
    head: Lin,
    basis: LinF32,
    window: Vec<f32>,
}

/// The inverse real transform with the window folded in: [NFFT, 2 * BINS] (a time sample a row), the real parts' columns
/// then the imaginary parts'
fn basis(window: &[f32]) -> Vec<f32> {
    let mut b = vec![0f32; NFFT * 2 * BINS];
    let tau = std::f64::consts::TAU;
    for t in 0..NFFT {
        for k in 0..BINS {
            let c = if k == 0 || k == NFFT / 2 { 1.0 } else { 2.0 } / NFFT as f64;
            let a = tau * ((k * t) % NFFT) as f64 / NFFT as f64;
            b[t * 2 * BINS + k] = (window[t] as f64 * c * a.cos()) as f32;
            // the imaginary parts of the first and last bin count for nothing
            b[t * 2 * BINS + BINS + k] = if k == 0 || k == NFFT / 2 { 0.0 } else { (-(window[t] as f64) * c * a.sin()) as f32 };
        }
    }
    b
}

/// x4 linear upsampling of latents [t, d] (nn.Upsample, align_corners = False)
pub fn upsample(z: &[f32], t: usize, d: usize, scale: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * scale * d];
    for j in 0..t * scale {
        let src = ((j as f32 + 0.5) / scale as f32 - 0.5).max(0.0);
        let i0 = (src.floor() as usize).min(t - 1);
        let i1 = (i0 + 1).min(t - 1);
        let l = src - i0 as f32;
        for c in 0..d {
            out[j * d + c] = (1.0 - l) * z[i0 * d + c] + l * z[i1 * d + c];
        }
    }
    out
}

impl Vae {
    pub fn load(ops: &Ops, w: &Weights) -> Result<Vae> {
        let window = w.f32("audio.decoder.head.istft.window")?;
        if window.len() != NFFT {
            return Err(Error(format!("the vocoder's window has {} values, not {NFFT}", window.len())));
        }
        let basis = LinF32::from_host(ops, &basis(&window), NFFT, 2 * BINS)?;
        let enc = Lm::load(ops, w, "audio.encoder.encoder.", 1e-6, 1e6, 64)?;
        let agg = Lm::load(ops, w, "audio.encoder.aggregator.", 1e-6, 1e6, 64)?;
        let dec = Lm::load(ops, w, "audio.decoder.decoder.", 1e-6, 1e6, 64)?;
        ops.gpu.sync()?;
        Ok(Vae {
            fc1: w.lin(ops, "audio.encoder.fc1", false)?,
            fc2: w.lin(ops, "audio.encoder.fc2", true)?,
            fc3: w.lin(ops, "audio.encoder.fc3", true)?,
            cls: w.dev_f32(ops, "audio.encoder.cls_embed")?,
            dec_fc1: w.lin(ops, "audio.decoder.fc1", true)?,
            head: w.lin(ops, "audio.decoder.head.out", true)?,
            enc,
            agg,
            dec,
            basis,
            window,
        })
    }

    pub fn bytes(&self) -> usize {
        self.enc.bytes() + self.agg.bytes() + self.dec.bytes() + self.fc1.bytes() + self.fc2.bytes() + self.fc3.bytes() + self.head.bytes() + self.basis.w.len
    }

    /// A recording (44.1 kHz, a whole number of latents' samples) to the encoder's output [latents, 128]: the means then the
    /// scales
    pub fn encode(&self, ops: &Ops, nsd: &Nsd, wav: &[f32]) -> Result<Vec<f32>> {
        if wav.is_empty() || !wav.len().is_multiple_of(SPAN) {
            return Err(Error(format!("{} samples are not a whole number of latents ({SPAN} samples each)", wav.len())));
        }
        let g = &ops.gpu;
        let (frames, patches) = (wav.len() / FRAME, wav.len() / SPAN);
        let h = self.enc.hidden;
        let src = DevBuf::from_f32(g, wav)?;
        let ec = self.enc.cache(ops, frames, 0)?;
        let ac = self.agg.cache(ops, patches * (PATCH + 1), 0)?;
        self.fc1.apply(ops, nsd, src.fp(), frames, &ec.xh, &ec.tmp, ec.tmp.fp(), false)?;
        self.fc2.apply(ops, nsd, ec.tmp.fp(), frames, &ec.xh, &ec.hb, ec.x.fp(), false)?;
        self.enc.run(ops, nsd, &ec, frames, 0, Some(ENCODER_LAYERS))?;
        // each patch's four rows and then the class row
        for p in 0..patches {
            ac.x.copy_within(p * (PATCH + 1) * h * 4, &ec.out, p * PATCH * h * 4, PATCH * h * 4)?;
            ac.x.copy_within((p * (PATCH + 1) + PATCH) * h * 4, &self.cls, 0, h * 4)?;
        }
        self.agg.run(ops, nsd, &ac, patches * (PATCH + 1), 0, None)?;
        let pick = DevBuf::f32(g, patches * h)?;
        for p in 0..patches {
            pick.copy_within(p * h * 4, &ac.out, (p * (PATCH + 1) + PATCH) * h * 4, h * 4)?;
        }
        let out = DevBuf::f32(g, patches * 2 * LATENT)?;
        self.fc3.apply(ops, nsd, pick.fp(), patches, &ec.xh, &ec.tmp, out.fp(), false)?;
        g.sync()?;
        out.to_f32()
    }

    /// Latents [t, 64] to 44.1 kHz speech (t * 3,528 samples)
    pub fn decode(&self, ops: &Ops, nsd: &Nsd, z: &[f32], t: usize) -> Result<Vec<f32>> {
        if t == 0 || z.len() != t * LATENT {
            return Err(Error(format!("{} values are not {t} latents", z.len())));
        }
        let g = &ops.gpu;
        let rows = t * PATCH;
        let up = DevBuf::from_f32(g, &upsample(z, t, LATENT, PATCH))?;
        let dc = self.dec.cache(ops, rows, 0)?;
        self.dec_fc1.apply(ops, nsd, up.fp(), rows, &dc.xh, &dc.tmp, dc.x.fp(), false)?;
        self.dec.run(ops, nsd, &dc, rows, 0, None)?;
        let y = DevBuf::f32(g, rows * 2 * BINS)?;
        self.head.apply(ops, nsd, dc.out.fp(), rows, &dc.xh, &dc.tmp, y.fp(), false)?;
        let spec = DevBuf::f32(g, rows * 2 * BINS)?;
        ops.istft_prep(y.fp(), rows, BINS, spec.fp())?;
        let frames = DevBuf::f32(g, rows * NFFT)?;
        self.basis.apply(nsd, spec.fp(), rows, frames.fp())?;
        g.sync()?;
        let f = frames.to_f32()?;
        Ok(overlap_add(&f, rows, &self.window))
    }

    /// The decoder's layers a check runs, and its pieces (an input [rows, 64] to the head's output [rows, 3,530])
    pub fn decode_head(&self, ops: &Ops, nsd: &Nsd, up: &[f32], rows: usize) -> Result<Vec<f32>> {
        let g = &ops.gpu;
        let u = DevBuf::from_f32(g, up)?;
        let dc = self.dec.cache(ops, rows, 0)?;
        self.dec_fc1.apply(ops, nsd, u.fp(), rows, &dc.xh, &dc.tmp, dc.x.fp(), false)?;
        self.dec.run(ops, nsd, &dc, rows, 0, None)?;
        let y = DevBuf::f32(g, rows * 2 * BINS)?;
        self.head.apply(ops, nsd, dc.out.fp(), rows, &dc.xh, &dc.tmp, y.fp(), false)?;
        g.sync()?;
        y.to_f32()
    }
}

/// Frames [rows, NFFT] (already windowed) overlap-added at hop FRAME, divided by the squared window's envelope, the
/// (NFFT - FRAME) / 2 samples at each end cut
pub fn overlap_add(f: &[f32], rows: usize, window: &[f32]) -> Vec<f32> {
    let total = (rows - 1) * FRAME + NFFT;
    let mut y = vec![0f32; total];
    let mut env = vec![0f32; total];
    for r in 0..rows {
        for i in 0..NFFT {
            y[r * FRAME + i] += f[r * NFFT + i];
            env[r * FRAME + i] += window[i] * window[i];
        }
    }
    let pad = (NFFT - FRAME) / 2;
    (pad..total - pad).map(|i| y[i] / env[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsampling_matches_torch_at_the_edges() {
        // nn.Upsample(scale_factor=4, linear, align_corners=False) of [0, 1, 2]: the first outputs clamp to the first value
        let z = [0.0f32, 1.0, 2.0];
        let u = upsample(&z, 3, 1, 4);
        let want = [0.0, 0.0, 0.125, 0.375, 0.625, 0.875, 1.125, 1.375, 1.625, 1.875, 2.0, 2.0];
        assert_eq!(u.len(), 12);
        for (a, b) in u.iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "{u:?}");
        }
    }

    #[test]
    fn the_basis_inverts_a_single_bin() {
        // a cosine of bin 3 with no window: the basis' rows give 2 / N cos(2 pi 3 t / N)
        let w = vec![1.0f32; NFFT];
        let b = basis(&w);
        let t = 100;
        let want = 2.0 / NFFT as f64 * (std::f64::consts::TAU * 300.0 / NFFT as f64).cos();
        assert!((b[t * 2 * BINS + 3] as f64 - want).abs() < 1e-9);
        // the DC bin counts once, its imaginary part for nothing
        assert!((b[t * 2 * BINS] as f64 - 1.0 / NFFT as f64).abs() < 1e-9);
        assert_eq!(b[t * 2 * BINS + BINS], 0.0);
    }

    #[test]
    fn overlap_add_restores_a_constant() {
        // frames of w * w (a constant 1 through the inverse transform and the synthesis window), divided by the envelope: 1
        let n = NFFT;
        let w: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n as f32).cos()).collect();
        let rows = 6;
        let frames: Vec<f32> = (0..rows).flat_map(|_| w.iter().map(|x| x * x)).collect();
        let out = overlap_add(&frames, rows, &w);
        assert_eq!(out.len(), rows * FRAME);
        let mid = out[out.len() / 2];
        assert!((mid - 1.0).abs() < 1e-4, "{mid}");
    }
}
