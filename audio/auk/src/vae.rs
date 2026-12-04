//! The audio VAE (BigVGANFlowVAE, 24 kHz, 480 samples a latent of 64): the encoder that turns the reference recording into
//! latents, and the BigVGAN decoder that turns the made latents into sound. All float32, the convolutions on oneDNN
//! (the MiniMax Music engine's kernels), the decoder's anti-aliased SnakeBeta this engine's own.
//!
//! ```text
//!   encoder: conv(1 -> 12) + LeakyReLU(0.2); six stages [2, 2, 2, 3, 4, 5]: a strided convolution (kernel 2f, padded
//!            f - 1), six residual layers (LeakyReLU(0.01), a dilated convolution of 3, LeakyReLU, a convolution of 3),
//!            LeakyReLU(0.2); conv(768 -> 128) = mean | log std; the latents are mean + eps exp(log std) (a draw),
//!            normalised (x - global_mean) / sqrt(global_log_std)
//!   decoder: denormalised latents -> conv(64 -> 1536, 7) -> six stages [5, 4, 3, 2, 2, 2]: a causal transposed
//!            convolution (kernel 2s, the last s cut), three AMP blocks (kernels 3, 7, 11; three rounds of
//!            SnakeBeta, dilated causal convolution, SnakeBeta, causal convolution, residual) averaged ->
//!            SnakeBeta -> conv(24 -> 1, 7, causal, no bias) -> clamp to [-1, 1]
//! ```
//!
//! The checkpoint's convolutions are weight-normalised (`weight_g`, `weight_v`): folded once at load.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;

use crate::ops::{Ops, Shards};

pub const HOP: usize = 480;
pub const LATENT: usize = 64;
/// the tiled decoder's window: TILE new frames after CONTEXT frames of the signal before them and AHEAD before its end
pub const TILE: usize = 112;
pub const CONTEXT: usize = 48;
pub const AHEAD: usize = 16;
pub const WINDOW: usize = CONTEXT + TILE + AHEAD;
/// the tiled encoder's window: its receptive field reaches both ways, ~70 frames at the last stage (dilations up to 32 at one frame a sample)
pub const ENC_WINDOW: usize = 224;
pub const ENC_CONTEXT: usize = 80;
const DOWN: [usize; 6] = [2, 2, 2, 3, 4, 5];
const CHANNELS: [usize; 7] = [12, 24, 48, 96, 192, 384, 768];
const UP: [usize; 6] = [5, 4, 3, 2, 2, 2];
const KERNELS: [usize; 3] = [3, 7, 11];
const DILATIONS: [usize; 3] = [1, 3, 5];
const INITIAL: usize = 1536;

/// The windows of a tiled pass over `t` frames, each `window` frames (t more than that): (the window's first frame, the first
/// frame it gives, the frame after its last given) - the first from frame 0, the last ending at t; any other edge has
/// `context` frames behind it and `ahead` frames before its end that it gives none of
pub fn plan(t: usize, window: usize, context: usize, ahead: usize) -> Vec<(usize, usize, usize)> {
    let mut plan = Vec::new();
    let mut done = 0;
    while done < t {
        let start = if done == 0 { 0 } else { (done - context).min(t - window) };
        let end = if start + window >= t { t } else { start + window - ahead };
        plan.push((start, done, end));
        done = end;
    }
    plan
}

/// The decoder's windows (`plan` with its own sizes)
pub fn tile_plan(t: usize) -> Vec<(usize, usize, usize)> {
    plan(t, WINDOW, CONTEXT, AHEAD)
}

/// The encoder's windows
pub fn enc_plan(t: usize) -> Vec<(usize, usize, usize)> {
    plan(t, ENC_WINDOW, ENC_CONTEXT, ENC_CONTEXT)
}

/// w = g v / |v| with the norm over everything but the first dimension (`rows` of them): torch's weight_norm
pub fn fold_weight_norm(g: &[f32], v: &[f32], rows: usize) -> Vec<f32> {
    let per = v.len() / rows;
    let mut w = vec![0f32; v.len()];
    for r in 0..rows {
        let row = &v[r * per..(r + 1) * per];
        let norm = row.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
        let s = (g[r] as f64 / norm.max(1e-12)) as f32;
        for (o, x) in w[r * per..(r + 1) * per].iter_mut().zip(row) {
            *o = x * s;
        }
    }
    w
}

/// The latents the model works in: (mean + eps exp(log std) - global_mean) / sqrt(global_log_std), as rows [t, 64];
/// `mean` and `log_std` are [64, t] (channels first), `eps` [64, t] the draw
pub fn normalised_latents(mean: &[f32], log_std: &[f32], eps: &[f32], global_mean: &[f32], global_log_std: &[f32], t: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * LATENT];
    for c in 0..LATENT {
        for i in 0..t {
            let z = mean[c * t + i] + eps[c * t + i] * log_std[c * t + i].exp();
            out[i * LATENT + c] = (z - global_mean[c]) / global_log_std[c].sqrt();
        }
    }
    out
}

/// Rows [t, 64] of normalised latents back to the decoder's [64, t]: x sqrt(global_log_std) + global_mean
pub fn denormalised_channels(rows: &[f32], global_mean: &[f32], global_log_std: &[f32]) -> Vec<f32> {
    let t = rows.len() / LATENT;
    let mut out = vec![0f32; rows.len()];
    for i in 0..t {
        for c in 0..LATENT {
            out[c * t + i] = rows[i * LATENT + c] * global_log_std[c].sqrt() + global_mean[c];
        }
    }
    out
}

struct Conv {
    w: DevBuf,
    b: Option<DevBuf>,
    ci: usize,
    co: usize,
}

struct Act {
    alpha: DevBuf,
    beta: DevBuf,
    up: DevBuf,
    down: DevBuf,
}

struct Amp {
    convs1: Vec<Conv>,
    convs2: Vec<Conv>,
    acts: Vec<Act>,
    k: usize,
}

pub struct Vae {
    enc_in: Conv,
    enc_down: Vec<Conv>,
    enc_res: Vec<Vec<(Conv, Conv)>>,
    enc_out: Conv,
    pre: Conv,
    ups: Vec<Conv>,
    amps: Vec<Amp>,
    post_act: Act,
    post: Conv,
    pub global_mean: Vec<f32>,
    pub global_log_std: Vec<f32>,
    pub bytes: u64,
}

fn conv(ops: &Ops, f: &Shards, pre: &str, bias: bool, transposed: bool) -> Result<Conv> {
    let shape = f.shape(&format!("{pre}.weight_v"))?;
    let (g, v) = (f.f32(&format!("{pre}.weight_g"))?, f.f32(&format!("{pre}.weight_v"))?);
    let w = fold_weight_norm(&g, &v, shape[0]);
    let _ = transposed;
    Ok(Conv {
        w: DevBuf::from_f32(&ops.gpu, &w)?,
        b: if bias { Some(f.dev_f32(ops, &format!("{pre}.bias"))?) } else { None },
        ci: if transposed { shape[0] } else { shape[1] },
        co: if transposed { shape[1] } else { shape[0] },
    })
}

fn act(ops: &Ops, f: &Shards, pre: &str) -> Result<Act> {
    Ok(Act {
        alpha: f.dev_f32(ops, &format!("{pre}.act.alpha"))?,
        beta: f.dev_f32(ops, &format!("{pre}.act.beta"))?,
        up: f.dev_f32(ops, &format!("{pre}.upsample.filter"))?,
        down: f.dev_f32(ops, &format!("{pre}.downsample.lowpass.filter"))?,
    })
}

impl Vae {
    pub fn load(ops: &Ops, f: &Shards) -> Result<Vae> {
        let e = |i: usize| format!("audio_encoder.generator.{i}");
        let enc_in = conv(ops, f, &format!("{}.layer", e(0)), true, false)?;
        let mut enc_down = Vec::new();
        let mut enc_res = Vec::new();
        for s in 0..6 {
            enc_down.push(conv(ops, f, &format!("{}.layer", e(2 + 3 * s)), true, false)?);
            let mut layers = Vec::new();
            for i in 0..6 {
                let r = format!("{}.layers.{i}", e(3 + 3 * s));
                layers.push((conv(ops, f, &format!("{r}.1"), true, false)?, conv(ops, f, &format!("{r}.3"), true, false)?));
            }
            enc_res.push(layers);
        }
        let enc_out = conv(ops, f, &format!("{}.layer", e(2 + 3 * 6)), true, false)?;
        let pre = conv(ops, f, "conv_pre", true, false)?;
        let mut ups = Vec::new();
        let mut amps = Vec::new();
        for i in 0..6 {
            ups.push(conv(ops, f, &format!("ups.{i}.0"), true, true)?);
            for (j, k) in KERNELS.iter().enumerate() {
                let r = format!("resblocks.{}", i * 3 + j);
                let mut a = Amp { convs1: Vec::new(), convs2: Vec::new(), acts: Vec::new(), k: *k };
                for n in 0..3 {
                    a.convs1.push(conv(ops, f, &format!("{r}.convs1.{n}"), true, false)?);
                    a.convs2.push(conv(ops, f, &format!("{r}.convs2.{n}"), true, false)?);
                }
                for n in 0..6 {
                    a.acts.push(act(ops, f, &format!("{r}.activations.{n}"))?);
                }
                amps.push(a);
            }
            ops.gpu.sync()?;
        }
        let v = Vae {
            enc_in,
            enc_down,
            enc_res,
            enc_out,
            pre,
            ups,
            amps,
            post_act: act(ops, f, "activation_post")?,
            post: conv(ops, f, "conv_post", false, false)?,
            global_mean: f.f32("global_mean")?,
            global_log_std: f.f32("global_log_std")?,
            bytes: 0,
        };
        ops.gpu.sync()?;
        if v.global_mean.len() != LATENT || v.pre.ci != LATENT || v.enc_out.co != 2 * LATENT {
            return Err(Error("the VAE checkpoint's shapes are not AuK's (64 latents)".into()));
        }
        Ok(v)
    }

    /// 24 kHz samples (a whole number of latents) -> the encoder's mean and log std [64, t] each, on the host
    #[allow(clippy::needless_range_loop)]
    pub fn encode(&self, ops: &Ops, wav: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let g = &ops.gpu;
        if wav.is_empty() || !wav.len().is_multiple_of(HOP) {
            return Err(Error(format!("the encoder takes a whole number of {HOP}-sample hops, {} samples given", wav.len())));
        }
        let mut l = wav.len();
        let mut x = DevBuf::from_f32(g, wav)?;
        let mut y = DevBuf::f32(g, self.enc_in.co * l)?;
        crate::prof::timed(g, "enc conv", 0.0, || ops.conv(x.fp(), 1, 1, l, &self.enc_in.w, self.enc_in.co, 3, opt(&self.enc_in.b), 1, 1, 1, 1, y.fp()).map(|_| ()))?;
        ops.leaky(y.fp(), self.enc_in.co * l, 0.2)?;
        x = y;
        for s in 0..6 {
            let d = &self.enc_down[s];
            let f = DOWN[s];
            let lo = (l + 2 * (f - 1) - (2 * f - 1)) / f + 1;
            y = DevBuf::f32(g, d.co * lo)?;
            crate::prof::timed(g, "enc conv", 0.0, || ops.conv(x.fp(), 1, d.ci, l, &d.w, d.co, 2 * f, opt(&d.b), f, 1, f - 1, f - 1, y.fp()).map(|_| ()))?;
            l = lo;
            x = y;
            let c = d.co;
            let t1 = DevBuf::f32(g, c * l)?;
            let t2 = DevBuf::f32(g, c * l)?;
            for (i, (c1, c2)) in self.enc_res[s].iter().enumerate() {
                t1.copy_within(0, &x, 0, c * l * 4)?;
                ops.leaky(t1.fp(), c * l, 0.01)?;
                let dil = 1usize << i;
                crate::prof::timed(g, "enc conv", 0.0, || ops.conv(t1.fp(), 1, c, l, &c1.w, c, 3, opt(&c1.b), 1, dil, dil, dil, t2.fp()).map(|_| ()))?;
                ops.leaky(t2.fp(), c * l, 0.01)?;
                crate::prof::timed(g, "enc conv", 0.0, || ops.conv(t2.fp(), 1, c, l, &c2.w, c, 3, opt(&c2.b), 1, 1, 1, 1, t1.fp()).map(|_| ()))?;
                ops.add(x.fp(), t1.fp(), c * l)?;
            }
            ops.leaky(x.fp(), c * l, 0.2)?;
            g.sync()?;
        }
        let o = &self.enc_out;
        let out = DevBuf::f32(g, o.co * l)?;
        crate::prof::timed(g, "enc conv", 0.0, || ops.conv(x.fp(), 1, o.ci, l, &o.w, o.co, 3, opt(&o.b), 1, 1, 1, 1, out.fp()).map(|_| ()))?;
        let all = out.to_f32()?;
        let t = l;
        debug_assert_eq!(CHANNELS[6], o.ci);
        Ok((all[..LATENT * t].to_vec(), all[LATENT * t..].to_vec()))
    }

    /// `encode` over windows of one fixed length (`enc_plan`), as `decode_tiled` does: the encoder's kernels are made for a
    /// window's shape once, not for each recording's length
    pub fn encode_tiled(&self, ops: &Ops, wav: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        if wav.is_empty() || !wav.len().is_multiple_of(HOP) {
            return Err(Error(format!("the encoder takes a whole number of {HOP}-sample hops, {} samples given", wav.len())));
        }
        let t = wav.len() / HOP;
        if t <= ENC_WINDOW {
            return self.encode(ops, wav);
        }
        let (mut mean, mut log_std) = (vec![0f32; LATENT * t], vec![0f32; LATENT * t]);
        for (start, from, end) in enc_plan(t) {
            let (m, ls) = self.encode(ops, &wav[start * HOP..(start + ENC_WINDOW) * HOP])?;
            for c in 0..LATENT {
                let (src, dst) = (c * ENC_WINDOW + from - start..c * ENC_WINDOW + end - start, c * t + from..c * t + end);
                mean[dst.clone()].copy_from_slice(&m[src.clone()]);
                log_std[dst].copy_from_slice(&ls[src]);
            }
        }
        Ok((mean, log_std))
    }

    /// An anti-aliased SnakeBeta of x [c, l] into a new buffer
    fn snake(&self, ops: &Ops, x: &DevBuf, c: usize, l: usize, a: &Act) -> Result<DevBuf> {
        let out = DevBuf::f32(&ops.gpu, c * l)?;
        crate::prof::timed(&ops.gpu, "dec snake", 0.0, || ops.aa_snake(x.fp(), 1, c, l, &a.alpha, &a.beta, &a.up, &a.down, out.fp()))?;
        Ok(out)
    }

    /// `decode` over windows of one fixed length (`tile_plan`): the decoder's kernels are made for a window's shape once,
    /// not for each request's length. Its convolutions look back and ahead a bounded way (CONTEXT and AHEAD cover it, and
    /// the windows' two ends are the signal's own)
    pub fn decode_tiled(&self, ops: &Ops, latents: &[f32], t: usize) -> Result<Vec<f32>> {
        if latents.len() != LATENT * t || t == 0 {
            return Err(Error(format!("{} latent values for {t} frames", latents.len())));
        }
        if t <= WINDOW {
            return self.decode(ops, latents, t);
        }
        let mut out = Vec::with_capacity(t * HOP);
        for (start, from, end) in tile_plan(t) {
            let mut w = vec![0f32; LATENT * WINDOW];
            for c in 0..LATENT {
                w[c * WINDOW..(c + 1) * WINDOW].copy_from_slice(&latents[c * t + start..c * t + start + WINDOW]);
            }
            let y = self.decode(ops, &w, WINDOW)?;
            out.extend_from_slice(&y[(from - start) * HOP..(end - start) * HOP]);
        }
        Ok(out)
    }

    /// Denormalised latents [64, t] -> samples (24 kHz, t x 480), clamped to [-1, 1]
    #[allow(clippy::needless_range_loop)]
    pub fn decode(&self, ops: &Ops, latents: &[f32], t: usize) -> Result<Vec<f32>> {
        let g = &ops.gpu;
        if latents.len() != LATENT * t || t == 0 {
            return Err(Error(format!("{} latent values for {t} frames", latents.len())));
        }
        let z = DevBuf::from_f32(g, latents)?;
        let mut l = t;
        let mut x = DevBuf::f32(g, INITIAL * l)?;
        ops.conv(z.fp(), 1, LATENT, l, &self.pre.w, INITIAL, 7, opt(&self.pre.b), 1, 1, 3, 3, x.fp())?;
        for i in 0..6 {
            let u = &self.ups[i];
            let s = UP[i];
            let lo = l * s;
            let y = DevBuf::f32(g, u.co * lo)?;
            crate::prof::timed(g, "dec conv up", 0.0, || ops.conv_up(x.fp(), 1, u.ci, l, &u.w, u.co, 2 * s, opt(&u.b), s, s, y.fp()).map(|_| ()))?;
            l = lo;
            let c = u.co;
            let acc = DevBuf::f32(g, c * l)?;
            acc.fill(0)?;
            for j in 0..3 {
                let a = &self.amps[i * 3 + j];
                let cur = DevBuf::f32(g, c * l)?;
                cur.copy_within(0, &y, 0, c * l * 4)?;
                for n in 0..3 {
                    let a1 = self.snake(ops, &cur, c, l, &a.acts[2 * n])?;
                    let dil = DILATIONS[n];
                    let h = DevBuf::f32(g, c * l)?;
                    crate::prof::timed(g, "dec conv", 2.0 * (c * c * a.k * l) as f64, || ops.conv(a1.fp(), 1, c, l, &a.convs1[n].w, c, a.k, opt(&a.convs1[n].b), 1, dil, (a.k - 1) * dil, 0, h.fp()).map(|_| ()))?;
                    drop(a1);
                    let a2 = self.snake(ops, &h, c, l, &a.acts[2 * n + 1])?;
                    crate::prof::timed(g, "dec conv", 2.0 * (c * c * a.k * l) as f64, || ops.conv(a2.fp(), 1, c, l, &a.convs2[n].w, c, a.k, opt(&a.convs2[n].b), 1, 1, a.k - 1, 0, h.fp()).map(|_| ()))?;
                    crate::prof::timed(g, "dec add", 0.0, || ops.add(cur.fp(), h.fp(), c * l))?;
                }
                ops.axpy(acc.fp(), cur.fp(), c * l, 1.0 / 3.0)?;
            }
            x = acc;
            g.sync()?;
        }
        let c = self.ups[5].co;
        let a = self.snake(ops, &x, c, l, &self.post_act)?;
        let out = DevBuf::f32(g, l)?;
        ops.conv(a.fp(), 1, c, l, &self.post.w, 1, 7, opt(&self.post.b), 1, 1, 6, 0, out.fp())?;
        g.sync()?;
        Ok(out.to_f32()?.into_iter().map(|v| v.clamp(-1.0, 1.0)).collect())
    }
}

fn opt(b: &Option<DevBuf>) -> *const f32 {
    b.as_ref().map_or(std::ptr::null(), |b| b.fp().cast_const())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_norm_gives_each_row_the_norm_g() {
        // two rows: [3, 4] with g 10, [0, 2] with g 1
        let w = fold_weight_norm(&[10.0, 1.0], &[3.0, 4.0, 0.0, 2.0], 2);
        assert!((w[0] - 6.0).abs() < 1e-5 && (w[1] - 8.0).abs() < 1e-5);
        assert!((w[2]).abs() < 1e-6 && (w[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn tiles_cover_every_frame_once_in_windows_of_one_length() {
        for t in [177usize, 250, 304, 305, 395, 1000, 3000] {
            let plan = tile_plan(t);
            assert_eq!(plan[0].0, 0, "the first window starts at the signal's start");
            assert_eq!(plan.last().unwrap().2, t, "the last ends at its end");
            let mut next = 0;
            for (start, from, end) in &plan {
                assert!(start + WINDOW <= t, "inside the signal");
                assert_eq!(*from, next);
                assert!(*start == 0 || from - start >= CONTEXT, "context behind every window but the first");
                assert!(start + WINDOW == t || start + WINDOW - end >= AHEAD, "frames ahead of every window but the last");
                next = *end;
            }
            assert_eq!(next, t);
        }
    }

    #[test]
    fn the_encoders_windows_have_context_both_ways() {
        for t in [225usize, 300, 425, 1000] {
            let p = enc_plan(t);
            let mut next = 0;
            for (start, from, end) in &p {
                assert!(start + ENC_WINDOW <= t);
                assert_eq!(*from, next);
                assert!(*start == 0 || from - start >= ENC_CONTEXT);
                assert!(start + ENC_WINDOW == t || start + ENC_WINDOW - end >= ENC_CONTEXT);
                next = *end;
            }
            assert_eq!(next, t);
        }
    }

    #[test]
    fn latents_normalise_and_back() {
        let t = 3;
        let mean: Vec<f32> = (0..LATENT * t).map(|i| i as f32 * 0.01).collect();
        let ls = vec![0.0; LATENT * t];
        let eps = vec![0.0; LATENT * t];
        let gm: Vec<f32> = (0..LATENT).map(|i| i as f32 * 0.1).collect();
        let gs = vec![4.0; LATENT];
        let rows = normalised_latents(&mean, &ls, &eps, &gm, &gs, t);
        // channel 1, frame 2: (mean[1 * 3 + 2] - gm[1]) / 2
        assert!((rows[2 * LATENT + 1] - (mean[5] - 0.1) / 2.0).abs() < 1e-6);
        let back = denormalised_channels(&rows, &gm, &gs);
        assert!(back.iter().zip(&mean).all(|(a, b)| (a - b).abs() < 1e-5));
    }

    #[test]
    fn the_sampled_part_follows_log_std() {
        let (mean, ls, eps) = (vec![1.0; LATENT], vec![0.0; LATENT], vec![0.5; LATENT]);
        let rows = normalised_latents(&mean, &ls, &eps, &vec![0.0; LATENT], &vec![1.0; LATENT], 1);
        assert!((rows[0] - 1.5).abs() < 1e-6);
    }
}
