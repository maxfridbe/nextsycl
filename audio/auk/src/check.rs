//! Stage by stage against the reference (reference/auk/ref.py: AuK's own code in float32 on the same files), each from
//! the reference's own input.
//!
//! ```text
//!   mel      ref16k.npy                       -> mel.npy
//!   tower    mel.npy                          -> audio_feats.npy (the audio tower's rows)
//!   ids      request.json's instruction       -> input_ids.npy (the prompt's tokens)
//!   text     input_ids.npy + audio_feats.npy  -> hs1 / hs18 / hs36.npy (the Thinker's layers), text_embeds.npy (the fusion)
//!   vae      ref24k.npy + vae_eps.npy         -> vae_mean / vae_logstd.npy, ref_latents.npy; ref_latents.npy -> dec_ref.npy
//!   dit      text_embeds, ref_latents, noise  -> v0_cond / v0_uncond.npy (first step), vmid_cond / vmid_uncond.npy (from traj_mid)
//!   sample   the whole flow from noise.npy    -> gen_latents.npy, and the decoder's wav_gen.npy
//!   tile     gen_latents.npy (a few times over) decoded in windows against decoded whole: the tiled decoder's own error
//! ```

use std::path::Path;
use std::time::Instant;

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;

use crate::{dit, ear, vae, Auk};

/// A little-endian .npy of float32, int32 or int64 (C order): (shape, values as f64)
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f64>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error(format!("{}: not a .npy", path.display())));
    }
    let (hl, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let head = String::from_utf8_lossy(&b[at..at + hl]).to_string();
    if head.contains("'fortran_order': True") {
        return Err(Error(format!("{}: Fortran order", path.display())));
    }
    let shape: Vec<usize> = head.split("'shape': (").nth(1).and_then(|s| s.split(')').next())
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let d = &b[at + hl..];
    let v: Vec<f64> = if head.contains("'<f4'") {
        d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
    } else if head.contains("'<i4'") {
        d.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
    } else if head.contains("'<i8'") {
        d.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")) as f64).collect()
    } else {
        return Err(Error(format!("{}: {head}", path.display())));
    };
    Ok((shape, v))
}

fn f32s(v: Vec<f64>) -> Vec<f32> {
    v.into_iter().map(|x| x as f32).collect()
}

/// (relative error, largest difference, cosine)
pub fn compare(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    let (mut e2, mut w2, mut g2, mut dot, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let (g, w) = (*g as f64, *w as f64);
        e2 += (g - w) * (g - w);
        w2 += w * w;
        g2 += g * g;
        dot += g * w;
        mx = mx.max((g - w).abs());
    }
    ((e2 / w2.max(1e-30)).sqrt(), mx, dot / (w2.sqrt() * g2.sqrt()).max(1e-30))
}

fn report(log: &mut dyn FnMut(String), worst: &mut f64, what: &str, got: &[f32], want: &[f32]) {
    if got.len() != want.len() {
        log(format!("{what:<24} sizes differ: {} here, {} in the reference", got.len(), want.len()));
        *worst = f64::INFINITY;
        return;
    }
    let (rel, mx, cos) = compare(got, want);
    log(format!("{what:<24} rel {rel:.2e}  max {mx:.2e}  cos {cos:.6}"));
    *worst = worst.max(rel);
}

pub fn run(e: &Auk, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let ops = &e.ops;
    let want = |n: &str| -> Result<Vec<f32>> { Ok(f32s(read_npy(&dir.join(n))?.1)) };
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).map_err(|e| Error(e.to_string()))?)
        .map_err(|e| Error(e.to_string()))?;
    let has_ref = !r["no_ref"].as_bool().unwrap_or(false);
    let t0 = Instant::now();
    if stages.contains(&"mel") && has_ref {
        let wav = want("ref16k.npy")?;
        let mel = ear::log_mel(&wav);
        report(log, &mut worst, "log-mel", &mel, &want("mel.npy")?);
    }
    if stages.contains(&"tower") && has_ref {
        let mel = want("mel.npy")?;
        let l = mel.len() / 128;
        let rows = e.ear.encode(ops, &mel, l)?;
        let got = rows.to_f32()?;
        log(format!("audio tower: {} mel frames -> {} rows ({} expected)", l, got.len() / 2048, ear::audio_tokens(l)));
        report(log, &mut worst, "audio tower rows", &got, &want("audio_feats.npy")?);
    }
    let ids: Vec<u32> = read_npy(&dir.join("input_ids.npy"))?.1.iter().map(|x| *x as u32).collect();
    if stages.contains(&"ids") {
        let n = if has_ref { ear::audio_tokens(read_npy(&dir.join("mel.npy"))?.0.get(1).copied().unwrap_or(0)) } else { 0 };
        let (head, n, tail) = e.prompt_ids(r["instruction"].as_str().unwrap_or(""), n);
        let mine: Vec<u32> = head.iter().copied().chain(std::iter::repeat_n(e.tok.id("<|AUDIO|>").unwrap_or(0), n)).chain(tail.iter().copied()).collect();
        let same = mine == ids;
        log(format!("{:<24} {} tokens here, {} in the reference: {}", "prompt ids", mine.len(), ids.len(), if same { "identical" } else { "DIFFERENT" }));
        if !same {
            log(format!("  here {:?}\n  ref  {:?}", &mine[..mine.len().min(40)], &ids[..ids.len().min(40)]));
            worst = f64::INFINITY;
        }
    }
    if stages.contains(&"text") {
        // the reference's ids, and its audio rows (the Thinker alone) in place of the tower's
        let aid = e.tok.id("<|AUDIO|>").unwrap_or(0);
        let at = ids.iter().position(|i| *i == aid);
        let n = ids.iter().filter(|i| **i == aid).count();
        let audio = if n > 0 { Some(DevBuf::from_f32(&ops.gpu, &want("audio_feats.npy")?)?) } else { None };
        let head: Vec<u32> = ids[..at.unwrap_or(ids.len())].to_vec();
        let tail: Vec<u32> = ids[at.map_or(ids.len(), |a| a + n)..].to_vec();
        let (x, l) = e.prompt_rows(&head, audio.as_ref(), n, &tail)?;
        let (fused, hs) = e.llm.encode(ops, &x, l, &e.fusion, &[1, 18, 36])?;
        for (h, name) in hs.iter().zip(["hs1", "hs18", "hs36"]) {
            report(log, &mut worst, &format!("thinker layer {}", &name[2..]), h, &want(&format!("{name}.npy"))?);
        }
        report(log, &mut worst, "fused text rows", &fused.to_f32()?, &want("text_embeds.npy")?);
    }
    if stages.contains(&"vae") {
        if has_ref {
            let wav = want("ref24k.npy")?;
            let wav = &wav[..wav.len() / vae::HOP * vae::HOP];
            let (mean, log_std) = e.vae.encode(ops, wav)?;
            report(log, &mut worst, "vae encoder mean", &mean, &want("vae_mean.npy")?);
            report(log, &mut worst, "vae encoder log std", &log_std, &want("vae_logstd.npy")?);
            let eps = want("vae_eps.npy")?;
            let lat = e.reference_latents(wav, Some(&eps), 0)?;
            report(log, &mut worst, "reference latents", &lat, &want("ref_latents.npy")?);
            let t = lat.len() / vae::LATENT;
            let dec = vae::denormalised_channels(&want("ref_latents.npy")?, &e.vae.global_mean, &e.vae.global_log_std);
            let wav_out = e.vae.decode(ops, &dec, t)?;
            report(log, &mut worst, "decoded reference", &wav_out, &want("dec_ref.npy")?);
        } else {
            log("vae: the dump has no reference".into());
        }
    }
    if stages.contains(&"dit") || stages.contains(&"sample") {
        let text = DevBuf::from_f32(&ops.gpu, &want("text_embeds.npy")?)?;
        let lc = want("text_embeds.npy")?.len() / 2048;
        let reference = if has_ref { want("ref_latents.npy")? } else { Vec::new() };
        let noise = want("noise.npy")?;
        let lg = noise.len() / vae::LATENT;
        let ctx = e.dit.context(ops, &text, lc, &reference, lg)?;
        let grid: Vec<f32> = r["t_grid"].as_array().map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default();
        let cfg = r["cfg"].as_f64().unwrap_or(2.0) as f32;
        if stages.contains(&"dit") {
            let x0 = DevBuf::from_f32(&ops.gpu, &noise)?;
            let (vc, vu) = e.dit.velocities(ops, &ctx, &x0, grid[0])?;
            report(log, &mut worst, "flow v0 cond", &vc.to_f32()?, &want("v0_cond.npy")?);
            report(log, &mut worst, "flow v0 uncond", &vu.to_f32()?, &want("v0_uncond.npy")?);
            let mid = r["mid"].as_u64().unwrap_or(0) as usize;
            if dir.join("traj_mid.npy").exists() && mid < grid.len() {
                let xm = DevBuf::from_f32(&ops.gpu, &want("traj_mid.npy")?)?;
                let (vc, vu) = e.dit.velocities(ops, &ctx, &xm, grid[mid])?;
                report(log, &mut worst, "flow v mid cond", &vc.to_f32()?, &want("vmid_cond.npy")?);
                report(log, &mut worst, "flow v mid uncond", &vu.to_f32()?, &want("vmid_uncond.npy")?);
            }
        }
        if stages.contains(&"sample") {
            let t1 = Instant::now();
            let x = e.dit.sample(ops, &ctx, &noise, &grid, cfg, &mut |_, _| Ok(()))?;
            let secs = t1.elapsed().as_secs_f64();
            let got = x.to_f32()?;
            log(format!("{} steps in {secs:.2} s ({:.1} latents/s of output, {:.2} x real time)", grid.len() - 1, lg as f64 * (grid.len() - 1) as f64 / secs,
                        lg as f64 / 50.0 / secs));
            report(log, &mut worst, "generated latents", &got, &want("gen_latents.npy")?);
            let dec = vae::denormalised_channels(&got, &e.vae.global_mean, &e.vae.global_log_std);
            let wav = e.vae.decode(ops, &dec, lg)?;
            if dir.join("wav_gen.npy").exists() {
                report(log, &mut worst, "generated waveform", &wav, &want("wav_gen.npy")?);
            }
        }
    }
    if stages.contains(&"tile") {
        // the made latents and then themselves again (a signal several windows long, joined where the windows meet)
        let lat = want("gen_latents.npy")?;
        let t1 = lat.len() / vae::LATENT;
        let rows: Vec<f32> = (0..5).flat_map(|_| lat.iter().copied()).collect();
        let t = 5 * t1;
        let dec = vae::denormalised_channels(&rows, &e.vae.global_mean, &e.vae.global_log_std);
        let whole = e.vae.decode(ops, &dec, t)?;
        let tiled = e.vae.decode_tiled(ops, &dec, t)?;
        log(format!("tile: {} windows of {} latents over {t}", vae::tile_plan(t).len(), vae::WINDOW));
        report(log, &mut worst, "tiled decode", &tiled, &whole);
        let max = whole.iter().zip(&tiled).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        // the encoder: the recording (a few times over) in windows against whole
        let wav24 = want("ref24k.npy")?;
        let cat: Vec<f32> = (0..5).flat_map(|_| wav24[..wav24.len() / vae::HOP * vae::HOP].iter().copied()).collect();
        let (m_whole, s_whole) = e.vae.encode(ops, &cat)?;
        let (m_tiled, s_tiled) = e.vae.encode_tiled(ops, &cat)?;
        log(format!("tile: encoder in {} windows of {} frames over {}", vae::enc_plan(cat.len() / vae::HOP).len(), vae::ENC_WINDOW, cat.len() / vae::HOP));
        report(log, &mut worst, "tiled encoder mean", &m_tiled, &m_whole);
        report(log, &mut worst, "tiled encoder log std", &s_tiled, &s_whole);
        log(format!("tiled decode: largest sample difference {max:.2e} (the waveform's largest sample {:.2})", whole.iter().fold(0f32, |m, v| m.max(v.abs()))));
    }
    let _ = dit::DIM;
    log(format!("worst relative error {worst:.2e} ({:.1} s)", t0.elapsed().as_secs_f64()));
    Ok(worst)
}
