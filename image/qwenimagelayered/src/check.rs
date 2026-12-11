//! Stage by stage against the reference (reference/qwenimagelayered/ref.py, run on the same GGUF): each stage prints how
//! far the engine is from the reference's dump - relative L2 error, and the largest absolute difference.

use std::path::Path;

use nextsycl_image::{Error, Result};

use crate::{pack_cl, QwenImageLayered};

/// A float32 .npy: its shape and values
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error(format!("{}: not an .npy", path.display())));
    }
    let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
    let head = String::from_utf8_lossy(&b[10..10 + hl]).to_string();
    if !head.contains("'<f4'") {
        return Err(Error(format!("{}: not float32 ({head})", path.display())));
    }
    let s = head.split("'shape': (").nth(1).and_then(|x| x.split(')').next()).unwrap_or("");
    let shape: Vec<usize> = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let data: Vec<f32> = b[10 + hl..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok((shape, data))
}

/// (relative L2 error, max absolute difference, rms of the reference)
pub fn compare(a: &[f32], r: &[f32]) -> (f64, f64, f64) {
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(r) {
        let d = (*x as f64 - *y as f64).abs();
        num += d * d;
        den += (*y as f64) * (*y as f64);
        mx = mx.max(d);
    }
    ((num / den.max(1e-30)).sqrt(), mx, (den / r.len().max(1) as f64).sqrt())
}

fn report(log: &mut dyn FnMut(String), name: &str, got: &[f32], want: &[f32]) -> f64 {
    if got.len() != want.len() {
        log(format!("{name}: {} values, the reference has {}", got.len(), want.len()));
        return f64::INFINITY;
    }
    let (rel, mx, rms) = compare(got, want);
    log(format!("{name}: rel L2 {rel:.2e}, max |diff| {mx:.3e} (reference rms {rms:.3e}, {} values)", got.len()));
    rel
}

fn npy(dir: &Path, name: &str) -> Result<Vec<f32>> {
    Ok(read_npy(&dir.join(format!("{name}.npy")))?.1)
}

fn ids_of(dir: &Path, name: &str) -> Result<Vec<u32>> {
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{name}-tokens.json"))).map_err(|e| Error(e.to_string()))?).map_err(|e| Error(e.to_string()))?;
    Ok(v["ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()).unwrap_or_default())
}

/// Runs the named stages (te, vae, dit, noise) against the dumps in `dir`; the worst relative error
pub fn run(e: &QwenImageLayered, dir: &Path, stages: &[String], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let want = |s: &str| stages.is_empty() || stages.iter().any(|x| x == s);
    if want("te") {
        for (name, prompt) in [("embeds", None), ("neg_embeds", Some(" "))] {
            let ids = ids_of(dir, name)?;
            let _ = prompt;
            let r = e.te.encode(&e.nsd, &[ids.clone()])?;
            let rows = r[0].len() / crate::te::HIDDEN;
            let got = &r[0][crate::DROP * crate::te::HIDDEN..rows * crate::te::HIDDEN];
            worst = worst.max(report(log, &format!("te {name}"), got, &npy(dir, name)?));
        }
    }
    if want("vae") {
        let rgba = npy(dir, "vae_in")?;
        let (hh, ww) = {
            let s = read_npy(&dir.join("vae_in.npy"))?.0;
            (s[0], s[1])
        };
        let z = e.vae.encode(&e.nsd, &rgba, hh, ww)?;
        worst = worst.max(report(log, "vae encode", &z, &npy(dir, "vae_latents")?));
        // decode the REFERENCE latents (the encoder's own error out of the decoder's)
        let zr = npy(dir, "vae_latents")?;
        let img = e.vae.decode_f32(&e.nsd, &zr, hh / 8, ww / 8)?;
        worst = worst.max(report(log, "vae decode", &img, &npy(dir, "vae_out")?));
    }
    if stages.iter().any(|x| x == "bench") {
        // QIL_BENCH=size:layers:steps (default 640:4:2): random tokens, the dump's prompts; s/step is the speed
        let spec = std::env::var("QIL_BENCH").unwrap_or_else(|_| "640:4:2".into());
        let v: Vec<usize> = spec.split(':').filter_map(|x| x.parse().ok()).collect();
        let (size, layers, steps) = (v[0], v[1], v[2]);
        let (h, w) = (size / 8, size / 8);
        let per = (h / 2) * (w / 2);
        let mut seed = 12345u64;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 40) as f32 / 8388608.0 - 1.0) * 1.7 }).collect()
        };
        let image = rnd(per * 64);
        let noise = rnd((layers + 1) * per * 64);
        let cond = std::sync::Arc::new(npy(dir, "embeds")?);
        let uncond = std::sync::Arc::new(npy(dir, "neg_embeds")?);
        let job = crate::Job { layers, h, w, image_tokens: &image, noise_tokens: noise, cond, uncond: Some(uncond), steps, cfg: 4.0, cfg_normalize: false };
        let t = std::time::Instant::now();
        let mut last = std::time::Instant::now();
        e.denoise(&job, &mut |i, _, _| { log(format!("bench step {}/{steps}: {:.2} s", i + 1, last.elapsed().as_secs_f64())); last = std::time::Instant::now(); Ok(()) })?;
        if std::env::var("QIL_PROF").is_ok() {
            log(format!("op groups (waits around each, so the total is a little over the wall time):\n{}", crate::dit::prof_report()));
        }
        log(format!("bench {size} px, {layers} layers, {} tokens/pass: {steps} steps in {:.1} s", (layers + 2) * per, t.elapsed().as_secs_f64()));
    }
    if want("dit") && !stages.iter().any(|x| x == "bench") {
        let noise = npy(dir, "noise_packed")?;
        let image = npy(dir, "image_latents_packed")?;
        let cond = std::sync::Arc::new(npy(dir, "embeds")?);
        let uncond = std::sync::Arc::new(npy(dir, "neg_embeds")?);
        let sig = npy(dir, "sigmas")?;
        let steps = sig.len() - 1;
        let sz = read_npy(&dir.join("vae_in.npy"))?.0;
        let (h, w) = (sz[0] / 8, sz[1] / 8);
        let per = (h / 2) * (w / 2);
        let layers = noise.len() / (per * 64) - 1;
        // our sigmas against the scheduler's
        let ours = crate::sched::sigmas(steps, crate::sched::mu(per));
        worst = worst.max(report(log, "sigmas", &ours, &sig));
        let job = crate::Job { layers, h, w, image_tokens: &image, noise_tokens: noise, cond, uncond: Some(uncond), steps, cfg: 4.0, cfg_normalize: false };
        let mut errs = Vec::new();
        let x = e.denoise(&job, &mut |i, v, x| {
            let r = npy(dir, &format!("pred_{i}"))?;
            errs.push((format!("dit pred step {i}"), report(&mut |s| eprintln!("{s}"), &format!("dit pred step {i}"), v, &r)));
            let l = npy(dir, &format!("latents_{i}"))?;
            errs.push((format!("dit latents step {i}"), report(&mut |s| eprintln!("{s}"), &format!("dit latents step {i}"), x, &l)));
            Ok(())
        })?;
        for (name, v) in crate::dit::DUMP.lock().unwrap().iter() {
            if let Ok(d) = std::env::var("QIL_DUMP_DIR") {
                let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                let _ = std::fs::write(format!("{d}/eng_{name}.f32"), b);
            }
            let file = match name.as_str() {
                "txt" => "block0_txt".to_string(),
                "img" => "block0_img".to_string(),
                other => format!("block0_{other}"),
            };
            if dir.join(format!("{file}.npy")).exists() && !name.starts_with("qkv") && !name.starts_with("att") {
                worst = worst.max(report(log, &format!("block 0 {name}"), v, &npy(dir, &file)?));
            }
        }
        for (n, r) in &errs {
            log(format!("{n}: rel L2 {r:.2e}"));
            worst = worst.max(*r);
        }
        // the layers decoded from the final latents
        let per_f = per * 64;
        let want = npy(dir, "layers")?;
        let mut got = Vec::new();
        for f in 1..=layers {
            got.extend(e.vae.decode_f32(&e.nsd, &crate::unpack_cl(&x[f * per_f..(f + 1) * per_f], h, w), h, w)?);
        }
        worst = worst.max(report(log, "layers (final latents decoded)", &got, &want));
        // the same decode from the reference's own final latents: separates the denoise error from the decode path
        let rl = npy(dir, &format!("latents_{}", steps - 1))?;
        let mut got2 = Vec::new();
        for f in 1..=layers {
            got2.extend(e.vae.decode_f32(&e.nsd, &crate::unpack_cl(&rl[f * per_f..(f + 1) * per_f], h, w), h, w)?);
        }
        report(log, "layers (reference final latents decoded)", &got2, &want);
    }
    if want("noise") {
        // the seeded noise against torch's: needs the dump's seed (ref.py run --seed 7, 256 px, 2 layers)
        let noise = npy(dir, "noise_packed")?;
        let sz = read_npy(&dir.join("vae_in.npy"))?.0;
        let (h, w) = (sz[0] / 8, sz[1] / 8);
        let layers = noise.len() / ((h / 2) * (w / 2) * 64) - 1;
        let n = nextsycl_diffusion::torch_rng::Mt19937::new(7).randn((layers + 1) * 16 * h * w);
        worst = worst.max(report(log, "noise (seed 7)", &crate::pack(&n, layers + 1, h, w), &noise));
        let _ = pack_cl;
    }
    Ok(worst)
}
