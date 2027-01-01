//! VecShape d92b1cb5 models/vecset_dit.py and schedulers/velocity_prediction_sampler.py.
//! The conditional image keys and values are constant across Euler steps. With zero
//! conditioning both projections vanish, leaving only the output bias for CFG.
use super::{
    dino,
    ops::{read_half, write_half, Context, Lin, Mlp, Norm, Weights},
    Config,
};
use nextsycl_core::{DevBuf, Error, Result};
use nextsycl_diffusion::{
    kernels::{none, Dt, Nsd},
    torch_rng::Mt19937,
};
use nextsycl_gguf::{quant::f32_to_f16, safetensors::f16_to_f32};

const W: usize = 3072;
const HEADS: usize = 24;
const MID: usize = 12;
const LATENT: usize = 64;

struct Block {
    skip: Option<(Lin, Norm)>,
    self_norm: Norm,
    qkv: [Lin; 3],
    q_norm: DevBuf,
    k_norm: DevBuf,
    self_out: Lin,
    cross_norm: Norm,
    cross_q: Lin,
    cross_q_norm: DevBuf,
    key: DevBuf,
    value: DevBuf,
    cross_out: Lin,
    ff_norm: Norm,
    ff: Mlp,
}

fn rms(n: &Nsd, buf: &DevBuf, rows: usize, weight: &DevBuf) -> Result<()> {
    n.rms_rope(buf.ptr(), Dt::F16, rows, HEADS, W / HEADS, W, weight.ptr(), 1e-6, none(), 0)
}

impl Block {
    fn load(f: &Weights, i: usize, image: &DevBuf) -> Result<Self> {
        let p = format!("layers.{i}");
        let a = format!("{p}.self_attn");
        let c = format!("{p}.cross_attn");
        let skip =
            if i > MID { Some((f.linear(&format!("{p}.skip_linear"), W * 2, W)?, f.norm(&format!("{p}.skip_norm"), W)?)) } else { None };
        let [wk, wv] = f.split(&[&format!("{c}.key"), &format!("{c}.value")], dino::WIDTH, W, HEADS)?;
        let kn = f.vec(&format!("{c}.key_norm.weight"), W / HEADS)?;
        let key = f.ctx.half(dino::TOKENS * W)?;
        let value = f.ctx.half(dino::TOKENS * W)?;
        wk.run(f.ctx.nsd, image, dino::TOKENS, &key)?;
        wv.run(f.ctx.nsd, image, dino::TOKENS, &value)?;
        rms(f.ctx.nsd, &key, dino::TOKENS, &kn)?;
        f.ctx.nsd.wait()?;
        Ok(Self {
            skip,
            self_norm: f.norm(&format!("{p}.norm0"), W)?,
            qkv: f.split(&[&format!("{a}.query"), &format!("{a}.key"), &format!("{a}.value")], W, W, HEADS)?,
            q_norm: f.vec(&format!("{a}.query_norm.weight"), W / HEADS)?,
            k_norm: f.vec(&format!("{a}.key_norm.weight"), W / HEADS)?,
            self_out: f.linear(&format!("{a}.output"), W, W)?,
            cross_norm: f.norm(&format!("{p}.norm1"), W)?,
            cross_q: f.projection(&format!("{c}.query"), &[W], W, false)?,
            cross_q_norm: f.vec(&format!("{c}.query_norm.weight"), W / HEADS)?,
            key,
            value,
            cross_out: f.linear(&format!("{c}.output"), W, W)?,
            ff_norm: f.norm(&format!("{p}.norm2"), W)?,
            ff: f.mlp(&format!("{p}.ff"), W)?,
        })
    }

    fn run(&self, n: &Nsd, sc: &Scratch, index: usize, conditional: bool) -> Result<()> {
        let Scratch { x, h, q, k, v, mid, skips, .. } = sc;
        let rows = sc.rows;
        if let Some((linear, norm)) = &self.skip {
            let skip = &skips[MID * 2 - index];
            mid.copy_2d(0, 4 * W, skip, 0, 2 * W, 2 * W, rows)?;
            mid.copy_2d(2 * W, 4 * W, x, 0, 2 * W, 2 * W, rows)?;
            linear.run(n, mid, rows, h)?;
            norm.apply(n, h, rows, x)?;
        }
        self.self_norm.apply(n, x, rows, h)?;
        for (lin, target) in self.qkv.iter().zip([q, k, v]) {
            lin.run(n, h, rows, target)?;
        }
        rms(n, q, rows, &self.q_norm)?;
        rms(n, k, rows, &self.k_norm)?;
        n.attention_qk(q.ptr(), rows, W, k.ptr(), v.ptr(), rows, W, Dt::F16, HEADS, W / HEADS, h.ptr(), Dt::F16)?;
        self.self_out.run(n, h, rows, q)?;
        let add = || n.gate_add(x.ptr(), Dt::F16, rows, W, q.ptr(), Dt::F16, none(), none());
        add()?;
        if conditional {
            self.cross_norm.apply(n, x, rows, h)?;
            self.cross_q.run(n, h, rows, q)?;
            rms(n, q, rows, &self.cross_q_norm)?;
            n.attention_qk(
                q.ptr(),
                rows,
                W,
                self.key.ptr(),
                self.value.ptr(),
                dino::TOKENS,
                W,
                Dt::F16,
                HEADS,
                W / HEADS,
                h.ptr(),
                Dt::F16,
            )?;
            self.cross_out.run(n, h, rows, q)?;
            add()?;
        } else if let Some(bias) = &self.cross_out.bias {
            n.gate_add(x.ptr(), Dt::F16, rows, W, sc.ones.ptr(), Dt::F16, none(), bias.ptr())?;
        }
        self.ff_norm.apply(n, x, rows, h)?;
        self.ff.run(n, h, rows, mid, q)?;
        add()?;
        if index < MID {
            skips[index].copy_within(0, x, 0, rows * W * 2)?;
        }
        Ok(())
    }
}

struct Scratch {
    rows: usize,
    x: DevBuf,
    h: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    mid: DevBuf,
    ones: DevBuf,
    skips: Vec<DevBuf>,
    latent: DevBuf,
}

impl Scratch {
    fn new(cx: &Context, rows: usize) -> Result<Self> {
        let buf = || cx.half(rows * W);
        let ones = buf()?;
        ones.write(0, &0x3c00_u16.to_le_bytes().repeat(rows * W))?;
        Ok(Self {
            rows,
            x: buf()?,
            h: buf()?,
            q: buf()?,
            k: buf()?,
            v: buf()?,
            mid: cx.half(rows * W * 4)?,
            ones,
            skips: (0..MID).map(|_| buf()).collect::<Result<_>>()?,
            latent: cx.half((rows - 1) * LATENT)?,
        })
    }
}

fn features(t: f32) -> Vec<f32> {
    let mut out = vec![0.; W];
    for j in 0..W / 2 {
        let angle = t * (-10000f32.ln() * j as f32 / (W / 2) as f32).exp();
        (out[j], out[j + W / 2]) = angle.sin_cos();
    }
    out
}

fn schedule(step: usize, steps: usize) -> (f32, f32) {
    let sigma = |i| (i as f64 / (steps - 1).max(1) as f64) as f32;
    let t = sigma(step);
    let next = if step + 1 < steps { sigma(step + 1) } else { 1. };
    (t, next - t)
}

fn half(v: f32) -> f32 {
    f16_to_f32(f32_to_f16(v))
}

pub(super) fn sample(
    cx: &Context,
    path: &str,
    image: &DevBuf,
    cfg: &Config,
    progress: &mut dyn FnMut(usize) -> Result<()>,
) -> Result<Vec<f32>> {
    let f = cx.load(path)?;
    let n = cx.nsd;
    let embed = f.linear("x_embedder", LATENT, W)?;
    let time = f.mlp("t_embedder.mlp", W)?;
    let norm = f.norm("output_norm", W)?;
    let out = f.linear("out_proj", W, LATENT)?;
    let layers = (0..=2 * MID).map(|i| Block::load(&f, i, image)).collect::<Result<Vec<_>>>()?;
    let sc = Scratch::new(cx, cfg.latents + 1)?;
    let rows = sc.rows;
    let body = sc.x.view(2 * W, 2 * W * cfg.latents)?;
    let velocity = |x: &[f32], t: f32, conditional: bool| -> Result<Vec<f32>> {
        write_half(&sc.h, &features(t))?;
        write_half(&sc.latent, x)?;
        time.run(n, &sc.h, 1, &sc.mid, &sc.x)?;
        embed.run(n, &sc.latent, cfg.latents, &body)?;
        for (i, layer) in layers.iter().enumerate() {
            layer.run(n, &sc, i, conditional)?;
        }
        norm.apply(n, &body, cfg.latents, &sc.h)?;
        out.run(n, &sc.h, cfg.latents, &sc.latent)?;
        n.wait()?;
        read_half(&sc.latent, (rows - 1) * LATENT)
    };
    // Use the workspace's torch CPU RNG so a fixture can supply the same starting
    // tensor to the publisher model independent of its GPU's launch geometry.
    let mut x = Mt19937::new(cfg.seed).randn(cfg.latents * LATENT);
    for i in 0..cfg.steps {
        let (t, dt) = schedule(i, cfg.steps);
        if dt > 0. {
            let time = if i == 0 { t } else { half(half(t * 1000.) / 1000.) };
            let mut v = velocity(&x, time, true)?;
            if cfg.guidance > 0. {
                let uncond = velocity(&x, time, false)?;
                for (a, b) in v.iter_mut().zip(uncond) {
                    *a = half(b + half(cfg.guidance * half(*a - b)));
                }
            }
            for (z, delta) in x.iter_mut().zip(v) {
                *z = half(*z + half(dt * delta));
            }
            if x.iter().any(|v| !v.is_finite()) {
                return Err(Error(format!("VecShape nonfinite diffusion latent at step {}", i + 1)));
            }
        }
        progress(i + 1)?;
    }
    for value in &mut x {
        *value = half(*value / 0.76);
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn time_starts_with_sines_and_ends_with_cosines() {
        let initial = features(0.);
        assert!(initial[..W / 2].iter().all(|&f| f == 0.));
        assert!(initial[W / 2..].iter().all(|&f| f == 1.));
        assert_eq!(features(1.)[0], 1f32.sin());
    }
    #[test]
    fn euler_includes_last_sigma_without_a_second_terminal_update() {
        assert_eq!(schedule(0, 1), (0., 1.));
        assert_eq!(schedule(0, 3), (0., 0.5));
        assert_eq!(schedule(1, 3), (0.5, 0.5));
        assert_eq!(schedule(2, 3), (1., 0.));
    }
}
