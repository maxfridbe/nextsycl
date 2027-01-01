//! Synthetic VecShape smoke test. Use the checked GPU handoff before running inference.
//! `--fixture PATH.png` only writes the synthetic input and never opens a device.
use nextsycl_core::Gpu;
use nextsycl_diffusion::Picture;
use nextsycl_model3d::mesh::glb;
use nextsycl_model3d_direct3d::vecshape::{self, Config};
use std::{collections::HashMap, error::Error, fs::File, io::Write, path::Path, time::Instant};

fn toy() -> Picture {
    let mut picture = Picture::new(512, 512, 4);
    // A plastic bear made of overlapping shaded ellipsoids, facing the camera.
    let cream = [251, 209, 131];
    let blue = [41, 137, 202];
    let ink = [32, 28, 37];
    for (cx, cy, rx, ry, rgb) in [
        (160, 99, 48, 47, blue),
        (352, 99, 48, 47, blue),
        (160, 99, 34, 31, cream),
        (352, 99, 34, 31, cream),
        (135, 320, 50, 76, blue),
        (377, 320, 50, 76, blue),
        (256, 337, 113, 119, blue),
        (256, 342, 75, 85, cream),
        (169, 420, 58, 56, blue),
        (343, 420, 58, 56, blue),
        (256, 174, 133, 108, blue),
        (256, 207, 64, 41, cream),
        (204, 152, 15, 20, ink),
        (308, 152, 15, 20, ink),
        (256, 194, 25, 16, ink),
    ] {
        for y in cy - ry..=cy + ry {
            for x in cx - rx..=cx + rx {
                let a = (x as f32 - cx as f32) / rx as f32;
                let b = (y as f32 - cy as f32) / ry as f32;
                let d = 1. - a * a - b * b;
                if d < 0. {
                    continue;
                }
                let light = (-0.4 * a - 0.6 * b + 0.69 * d.sqrt()).max(0.);
                let shade = 0.47 + 0.60 * light;
                let start = (y * 512 + x) * 4;
                for (i, channel) in rgb.iter().enumerate() {
                    picture.data[start + i] = (*channel as f32 * shade + light.powi(26) * 61.) as u8;
                }
                picture.data[start + 3] = 255;
            }
        }
    }
    picture
}

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() == 2 && a[0] == "--fixture" {
        File::create_new(&a[1])?.write_all(&toy().png_bytes(&[])?)?;
        return Ok(());
    }
    if a.len() == 5 && a[0] == "--compare" {
        nextsycl_core::use_kind("model3d");
        vecshape::compare(&Gpu::open(0)?, [&a[1], &a[2], &a[3]], &toy(), Path::new(&a[4]))?;
        return Ok(());
    }
    if !(4..=8).contains(&a.len()) {
        return Err("usage: vecshape DINO2 DIT DECODER NEW.glb [STEPS [LATENTS [SEED [GUIDANCE]]]]".into());
    }
    let cfg = Config {
        steps: a.get(4).map_or(Ok(50), |s| s.parse())?,
        latents: a.get(5).map_or(Ok(4096), |s| s.parse())?,
        seed: a.get(6).map_or(Ok(42), |s| s.parse())?,
        guidance: a.get(7).map_or(Ok(5.), |s| s.parse())?,
        ..Config::default()
    };
    cfg.validate()?;
    let output = Path::new(&a[3]);
    if output.try_exists()? {
        return Err("output already exists".into());
    }
    nextsycl_core::use_kind("model3d");
    let gpu = Gpu::open(0)?;
    let start = Instant::now();
    eprintln!("{} {cfg:?}", gpu.name);
    let result = vecshape::generate(&gpu, [&a[0], &a[1], &a[2]], &toy(), false, &cfg, &mut |i, total| {
        let (bytes, free) = gpu.memory()?;
        let used = free.map(|x| bytes.saturating_sub(x) >> 20);
        eprintln!("{i}/{total} elapsed={:.3}s device_used_MiB={used:?}", start.elapsed().as_secs_f64());
        Ok(())
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    let bytes = glb::write(&result)?;
    let decoded = glb::read(&bytes)?;
    decoded.validate()?;
    if decoded.indices != result.indices
        || decoded.positions.len() != result.positions.len()
        || decoded.indices.is_empty()
        || !decoded.positions.iter().chain(&decoded.normals).flatten().all(|v| v.is_finite())
    {
        return Err("invalid or empty GLB round trip".into());
    }
    let mut edges = HashMap::<(u32, u32), usize>::new();
    for &[a, b, c] in decoded.indices.as_chunks::<3>().0 {
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *edges.entry((u.min(v), u.max(v))).or_default() += 1;
        }
    }
    let boundary = edges.values().filter(|&&v| v == 1).count();
    let nonmanifold = edges.values().filter(|&&v| v > 2).count();
    eprintln!(
        "elapsed={elapsed:.3}s vertices={} faces={} boundary={boundary} nonmanifold={nonmanifold} bounds={:?}",
        decoded.positions.len(),
        decoded.triangles(),
        decoded.bounds()
    );
    File::create_new(output)?.write_all(&bytes)?;
    Ok(())
}
