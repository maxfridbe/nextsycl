//! VecShape coarse image-to-mesh pipeline. Native Rust/SYCL adaptation of DreamTechAI/VecShape
//! d92b1cb522ff1b5979ffd671cdbc343807f21bc4, vecshape/pipeline.py and models, schedulers, utils.
//! Copyright (c) 2026 VecShape contributors. See docs/direct3d/VecShape-LICENSE.
//! One stage resident at a time. Affine layers and attention run in half on the model3d queue.
//! File order is DINOv2-Large, VecShape DiT and VecShape VAE decoder.

mod check;
pub use check::compare;
mod decoder;
mod dino;
mod dit;
mod grid;
mod ops;

use nextsycl_core::{Error, Gpu, Result};
use nextsycl_diffusion::{kernels::Nsd, Picture};
use nextsycl_model3d::Mesh;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Config {
    pub latents: usize,
    pub cells: usize,
    pub steps: usize,
    pub guidance: f32,
    pub seed: u64,
    pub target_faces: Option<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self { cells: 160, latents: 4096, steps: 50, guidance: 5., seed: 0, target_faces: None }
    }
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if !(64..=512).contains(&self.cells) {
            return Err(Error("VecShape grid needs 64..512 cells per axis".into()));
        }
        if self.latents == 0
            || self.steps == 0
            || self.steps > u32::MAX as usize - 6
            || !self.guidance.is_finite()
            || self.target_faces.is_some_and(|n| n < 10000)
        {
            return Err(Error(
                "VecShape needs positive latent and step counts, finite guidance and, if specified, at least 10000 faces".into(),
            ));
        }
        Ok(())
    }

    fn check_room(&self, gpu: &Gpu) -> Result<()> {
        // FP16 DiT matrices, cached image K/V, allocator/attention workspace and the twelve skips
        // plus scratch (see dit::Scratch). Do this before allocating noise or uploading a layer.
        let need = (9u64 << 30).saturating_add((self.latents as u64).saturating_mul(3072 * 2 * 26));
        let free = gpu.free_or_guess()?;
        if free < need {
            return Err(Error::no_room(format!(
                "VecShape with {} latents needs about {} MiB free ({} MiB available)",
                self.latents,
                need >> 20,
                free >> 20
            )));
        }
        Ok(())
    }
}

/// `rgba` is the full-size foreground. Set `segmented` only when BiRefNet supplied
/// the alpha channel for an RGB source (VecShape preserves a different channel order).
pub fn generate(
    gpu: &Arc<Gpu>,
    files: [&str; 3],
    rgba: &Picture,
    segmented: bool,
    cfg: &Config,
    progress: &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<Mesh> {
    cfg.validate()?;
    cfg.check_room(gpu)?;
    let [vision, diffusion, decoder] = files;
    let total = cfg.steps + 6;
    progress(0, total)?;
    let nsd = Nsd::new(gpu)?;
    let ctx = ops::Context { gpu, nsd: &nsd };
    let image = dino::encode(&ctx, vision, rgba, segmented)?;
    nsd.trim()?;
    progress(1, total)?;
    let latents = dit::sample(&ctx, diffusion, &image, cfg, &mut |step| progress(1 + step, total))?;
    drop(image);
    nsd.trim()?;
    let field = decoder::Field::load(&ctx, decoder, &latents)?;
    progress(cfg.steps + 2, total)?;
    let mesh = grid::sample(&field, cfg.cells, cfg.target_faces, &mut |level| progress(cfg.steps + 2 + level, total))?;
    mesh.validate().map_err(Error)?;
    Ok(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_sampler_settings() {
        for cfg in [
            Config { cells: 513, ..Config::default() },
            Config { steps: 0, ..Config::default() },
            Config { latents: 0, ..Config::default() },
            Config { guidance: f32::NAN, ..Config::default() },
            Config { target_faces: Some(9999), ..Config::default() },
        ] {
            assert!(cfg.validate().is_err());
        }
        Config::default().validate().unwrap();
    }
}
