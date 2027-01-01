//! Isolate numerical errors by restarting each stage from the CPU reference values
//! written by reference/direct3d/vecshape.py. This path never loads the DINOv3 files.
use super::{decoder, dino, dit, ops, Config};
use nextsycl_core::{Error, Gpu, Result};
use nextsycl_diffusion::{kernels::Nsd, Picture};
use std::{fs, path::Path, sync::Arc};

fn fixture(dir: &Path, name: &str, count: usize) -> Result<Vec<f32>> {
    let path = dir.join(format!("{name}.f32"));
    if path.metadata().map_err(|e| Error(e.to_string()))?.len() != 4 * count as u64 {
        return Err(Error(format!("VecShape reference {name}: expected {count} values")));
    }
    let bytes = fs::read(&path).map_err(|e| Error(e.to_string()))?;
    let values: Vec<_> = bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect();
    if values.len() != count || values.iter().any(|x| !x.is_finite()) {
        return Err(Error(format!("VecShape invalid {name} fixture")));
    }
    Ok(values)
}

fn metrics(phase: &str, expected: &[f32], got: &[f32]) -> Result<()> {
    if expected.len() != got.len() || got.iter().any(|v| !v.is_finite()) {
        return Err(Error(format!("VecShape invalid {phase} result")));
    }
    let (mut err, mut energy, mut peak) = (0f64, 0f64, 0f64);
    for (&x, &y) in expected.iter().zip(got) {
        let d = x as f64 - y as f64;
        err += d * d;
        energy += (x as f64).powi(2);
        peak = peak.max(d.abs());
    }
    let rel = (err / energy.max(1e-20)).sqrt();
    eprintln!("VecShape {phase} count={} relative_l2={rel:.7} max_abs={peak:.7}", got.len());
    if !rel.is_finite() || rel > 0.05 {
        return Err(Error(format!("VecShape {phase} parity failed")));
    }
    Ok(())
}

pub fn compare(gpu: &Arc<Gpu>, files: [&str; 3], rgba: &Picture, dir: &Path) -> Result<()> {
    let [vision, diffusion, decoder] = files;
    let cfg = Config { latents: 64, steps: 1, guidance: 0., seed: 42, ..Config::default() };
    cfg.check_room(gpu)?;
    let n = Nsd::new(gpu)?;
    let ctx = ops::Context { gpu, nsd: &n };
    let image = fixture(dir, "image", dino::TOKENS * dino::WIDTH)?;
    let latents = fixture(dir, "latents", cfg.latents * 64)?;
    let xyz = fixture(dir, "points", 512 * 3)?;
    let expected = fixture(dir, "field", 512)?;
    let tokens = dino::encode(&ctx, vision, rgba, false)?;
    metrics("DINOv2", &image, &ops::read_half(&tokens, image.len())?)?;
    drop(tokens);
    n.trim()?;
    let context = ctx.upload(&image)?;
    let actual = dit::sample(&ctx, diffusion, &context, &cfg, &mut |_| Ok(()))?;
    metrics("Euler", &latents, &actual)?;
    drop(context);
    n.trim()?;
    let field = decoder::Field::load(&ctx, decoder, &latents)?;
    metrics("field", &expected, &field.evaluate(xyz.as_chunks::<3>().0)?)
}
