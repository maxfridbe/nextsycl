//! A reproducible 1.1 denoiser benchmark for tooling/gate.sh. The model is
//! loaded once. Both paths include the decoder and the complete device readback.
use super::{dit::Stage, Ctx};
use nextsycl_core::{Error, Gpu, Result};
use std::{
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

pub struct Pass {
    pub patches_per_second: f64,
    pub output: Vec<f32>,
}

pub fn benchmark(gpu: &Arc<Gpu>, checkpoint: &Path) -> Result<[Pass; 2]> {
    let cx = Ctx::new(gpu)?;
    // Straddle regular and shifted windows along each axis.
    let xyz: Vec<_> = (0..512)
        .map(|i| [i / 64 + 28, i / 8 % 8 + 28, i % 8 + 28])
        .collect();
    let model = Stage::load(&cx, checkpoint, 512, false, &xyz)?;
    if model.cfg.depth != 22 {
        return Err(Error("use the Direct3D-V3 1.1 shape512 checkpoint".into()));
    }
    // Use binary fractions so input construction is identical across platforms.
    let data = |n| {
        (0..n)
            .map(|i: usize| ((i * 97 % 509) as f32 - 254.) / 256.)
            .collect::<Vec<_>>()
    };
    let input = data(xyz.len() * 512 * model.cfg.channels);
    let measure = |conditioning: &[f32]| -> Result<Pass> {
        let context = model.upload(conditioning)?;
        let run = || model.predict(&input, 0.375, &context, |_, _| Ok(()));
        run()?;
        let start = Instant::now();
        let mut count = 0;
        loop {
            let output = run()?;
            count += xyz.len();
            let elapsed = start.elapsed();
            if elapsed >= Duration::from_secs(3) {
                if output.len() != input.len() || !output.iter().all(|x| x.is_finite()) {
                    return Err(Error("invalid Direct3D gate prediction".into()));
                }
                return Ok(Pass {
                    patches_per_second: count as f64 / elapsed.as_secs_f64(),
                    output,
                });
            }
        }
    };
    let length = 64 * 5120;
    let a = measure(&data(length))?;
    let b = measure(&vec![0.; length])?;
    if a.output == b.output {
        return Err(Error(
            "conditioning did not change the denoiser output".into(),
        ));
    }
    Ok([a, b])
}
