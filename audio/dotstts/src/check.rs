//! Stage by stage against the reference (reference/dotstts/ref.py: the package's own code in float32 on the CPU, on the
//! same files), each from the reference's own input.
//!
//! ```text
//!   tokens    request.json                          -> schedule.npy (the ids through <|audio_gen_start|>: identical)
//!   speaker   prompt48k.npy (padded)                -> spk16k.npy, fbank.npy, xvec.npy, gcond.npy
//!   vae       prompt48k.npy (padded)                -> lat_dist.npy; its means -> recon.npy
//!   prefill   prompt_lat.npy                        -> pe_prompt.npy, llm_prefill.npy, fm0.npy / fmcfg0.npy
//!   patches   noise.npy, the reference's patches fed back -> patches.npy, llm_rows.npy, eos.npy (the first flow
//!             evaluation's own check: dit_v.npy, through the first patch)
//!   free      noise.npy, its own patches fed back   -> patches.npy (until they part), the count
//!   codec     gen.npy                               -> speech.npy
//!   speed     the dump's request, timed: prompt (pp), patches a second (tg), decode
//! ```

use std::path::Path;
use std::time::Instant;

use nextsycl_audio::{Error, Result};

use crate::vae::HOP;
use crate::{DotsTts, Trace, LATENT, PATCH};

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

/// (relative error, largest difference, cosine) of `got` against `want`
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
        log(format!("{what:<30} sizes differ: {} here, {} in the reference", got.len(), want.len()));
        *worst = f64::INFINITY;
        return;
    }
    let (rel, mx, cos) = compare(got, want);
    log(format!("{what:<30} rel {rel:.2e}  max {mx:.2e}  cos {cos:.6}"));
    *worst = worst.max(rel);
}

pub fn run(e: &DotsTts, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let want = |n: &str| -> Result<Vec<f32>> { Ok(read_npy(&dir.join(n))?.1.into_iter().map(|x| x as f32).collect()) };
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).map_err(|e| Error(e.to_string()))?).map_err(|e| Error(e.to_string()))?;
    let s = |k: &str| r[k].as_str().unwrap_or("").to_string();
    let steps = r["steps"].as_u64().unwrap_or(10) as usize;
    let cfg = r["cfg"].as_f64().unwrap_or(1.2) as f32;
    let transcript = s("prompt_text");
    let tr = Some(transcript.as_str()).filter(|t| !t.trim().is_empty());
    let ids = e.ids(tr, &s("text"), None);
    let mut w48 = want("prompt48k.npy")?;
    let multiple = HOP * PATCH;
    w48.resize(w48.len().div_ceil(multiple) * multiple, 0.0);
    if stages.contains(&"tokens") {
        let sched: Vec<u32> = read_npy(&dir.join("schedule.npy"))?.1.iter().map(|x| *x as u32).collect();
        let head: Vec<u32> = sched.iter().take(ids.len()).cloned().collect();
        let same = head == ids && sched.get(ids.len()).is_some_and(|t| *t == ids[ids.len() - 1] + 1);
        log(format!("{:<30} {} ids here: {}", "schedule ids", ids.len(), if same { "identical (then the spans)" } else { "DIFFERENT" }));
        if !same {
            log(format!("  here {ids:?}\n  ref  {:?}", &sched[..sched.len().min(ids.len() + 2)]));
            worst = f64::INFINITY;
        }
    }
    if stages.contains(&"speaker") {
        let n = w48.len().min(10 * 48000);
        let w16 = crate::text::to_16k(&w48[..n]);
        report(log, &mut worst, "48 -> 16 kHz", &w16, &want("spk16k.npy")?);
        let fb = nextsycl_speakerenc::fbank(&want("spk16k.npy")?);
        report(log, &mut worst, "fbank", &fb, &want("fbank.npy")?);
        let x = e.speaker.embed_fbank(&want("fbank.npy")?, fb.len() / 80)?;
        report(log, &mut worst, "speaker (reference fbank)", &x, &want("xvec.npy")?);
        let own = e.xvec(&w48)?;
        report(log, &mut worst, "speaker (own path)", &own, &want("xvec.npy")?);
        report(log, &mut worst, "g = xvec_proj(1.5 x speaker)", &e.gcond(&want("xvec.npy")?, 1.5), &want("gcond.npy")?);
    }
    if stages.contains(&"frontend") {
        let p = s("prompt").replace("/refs/", &std::env::var("NS_DTS_REFS").unwrap_or_else(|_| "/refs/".into()));
        match std::fs::read(&p) {
            Ok(b) => {
                let (wav, rate) = nextsycl_audio::decode_wav(&b).map_err(Error)?;
                let got = crate::text::to_48k(&crate::text::trim(&wav, 30.0), rate);
                report(log, &mut worst, "trim + 48 kHz", &got, &want("prompt48k.npy")?);
            }
            Err(err) => log(format!("{:<30} skipped ({p}: {err}; NS_DTS_REFS names the directory)", "trim + 48 kHz")),
        }
    }
    if stages.contains(&"vae") {
        let t = Instant::now();
        let dist = e.vae.encode(&e.ops, &w48)?;
        log(format!("vae encode of {:.1} s: {:.2} s", w48.len() as f64 / 48000.0, t.elapsed().as_secs_f64()));
        // the reference's is [256, t]
        let rd = want("lat_dist.npy")?;
        let tt = rd.len() / (2 * LATENT);
        let rows: Vec<f32> = (0..tt * 2 * LATENT).map(|i| rd[(i % (2 * LATENT)) * tt + i / (2 * LATENT)]).collect();
        report(log, &mut worst, "latent mean / log std", &dist, &rows);
        let mean: Vec<f32> = (0..tt * LATENT).map(|i| rows[(i / LATENT) * 2 * LATENT + i % LATENT]).collect();
        let t = Instant::now();
        let rec = e.vae.decode(&e.ops, &mean)?;
        log(format!("vae decode of {:.1} s: {:.2} s", rec.len() as f64 / 48000.0, t.elapsed().as_secs_f64()));
        report(log, &mut worst, "decode of the means", &rec, &want("recon.npy")?);
    }
    let lat = want("prompt_lat.npy")?;
    let g = want("gcond.npy")?;
    let noise = want("noise.npy")?;
    let rp = want("patches.npy")?;
    let per = PATCH * LATENT;
    let ref_patches: Vec<Vec<f32>> = rp.chunks_exact(per).map(|c| c.to_vec()).collect();
    if stages.contains(&"prefill") || stages.contains(&"patches") {
        let mut tr0 = Trace::default();
        let t0 = Instant::now();
        let made = e.generate_patches(&ids, &lat, Some(&g), steps, cfg, 0.8, ref_patches.len(), &mut |i| noise[i * per..(i + 1) * per].to_vec(), Some(&ref_patches),
                                      Some(&mut tr0), t0, &mut |_| Ok(()))?;
        if stages.contains(&"prefill") {
            if let Some(pe) = &tr0.pe {
                report(log, &mut worst, "patch encoder (prompt)", pe, &want("pe_prompt.npy")?);
            }
            if let Some(pf) = &tr0.prefill {
                report(log, &mut worst, "LLM prefill rows", pf, &want("llm_prefill.npy")?);
            }
            if let Some((c, u)) = &tr0.fm0 {
                report(log, &mut worst, "flow sequence (guided)", c, &want("fm0.npy")?);
                report(log, &mut worst, "flow sequence (unguided)", u, &want("fmcfg0.npy")?);
            }
        }
        if stages.contains(&"patches") {
            log(format!("teacher-forced: {} patches in {:.1} s", made.len(), t0.elapsed().as_secs_f64()));
            let n = made.len().min(ref_patches.len());
            report(log, &mut worst, "patch 0 (first evaluation path)", &made[0], &ref_patches[0]);
            let all: Vec<f32> = made[..n].iter().flatten().cloned().collect();
            let wall: Vec<f32> = ref_patches[..n].iter().flatten().cloned().collect();
            report(log, &mut worst, "patches, teacher-forced", &all, &wall);
            let each: Vec<String> = (0..n).map(|i| format!("{:.0e}", compare(&made[i], &ref_patches[i]).0)).collect();
            log(format!("  each: {}", each.join(" ")));
            let rows = want("llm_rows.npy")?;
            let mine: Vec<f32> = tr0.rows.iter().flatten().cloned().collect();
            let k = mine.len().min(rows.len());
            report(log, &mut worst, "LLM row after each patch", &mine[..k], &rows[..k]);
            let eos = want("eos.npy")?;
            let k = tr0.eos.len().min(eos.len());
            let d = (0..k).map(|i| (tr0.eos[i] - eos[i]).abs()).fold(0.0f32, f32::max);
            log(format!("{:<30} {} here, {} in the reference, largest difference {d:.2e}; last {:.4} / {:.4}", "stop probabilities", tr0.eos.len(), eos.len(),
                        tr0.eos.last().copied().unwrap_or(0.0), eos.last().copied().unwrap_or(0.0)));
        }
    }
    if stages.contains(&"free") {
        let t0 = Instant::now();
        let made = e.generate_patches(&ids, &lat, Some(&g), steps, cfg, 0.8, crate::SPANS, &mut |i| {
            if (i + 1) * per <= noise.len() { noise[i * per..(i + 1) * per].to_vec() } else { vec![0.0; per] }
        }, None, None, t0, &mut |_| Ok(()))?;
        let el = t0.elapsed().as_secs_f64();
        log(format!("free run: {} patches here, {} in the reference ({el:.2} s, {:.1} patches a second)", made.len(), ref_patches.len(), made.len() as f64 / el));
        let n = made.len().min(ref_patches.len());
        let each: Vec<String> = (0..n).map(|i| format!("{:.0e}", compare(&made[i], &ref_patches[i]).0)).collect();
        log(format!("  each: {}", each.join(" ")));
    }
    if stages.contains(&"codec") {
        let gen = want("gen.npy")?;
        let t = Instant::now();
        let wav = e.vae.decode(&e.ops, &gen)?;
        log(format!("vae decode of {:.1} s: {:.2} s", wav.len() as f64 / 48000.0, t.elapsed().as_secs_f64()));
        report(log, &mut worst, "speech (decode of gen)", &wav, &want("speech.npy")?);
    }
    if stages.contains(&"speed") {
        let mut rng = crate::Rng::new(1);
        for round in 0..3 {
            let t = Instant::now();
            let pr = e.prompt48(want("prompt48k.npy")?, 1.5)?;
            let pp = t.elapsed().as_secs_f64();
            let tt = pr.dist.len() / (2 * LATENT);
            let nz: Vec<f32> = (0..tt * LATENT).map(|_| rng.normal()).collect();
            let lat = DotsTts::sample_latents(&pr.dist, &nz);
            let t = Instant::now();
            let made = e.generate_patches(&ids, &lat, Some(&pr.g), steps, cfg, 0.8, crate::SPANS, &mut |_| (0..per).map(|_| rng.normal()).collect(), None, None, t,
                                          &mut |_| Ok(()))?;
            let tg = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let wav = e.decode(&made, true)?;
            let dec = t.elapsed().as_secs_f64();
            let secs = wav.len() as f64 / 48000.0;
            log(format!("speed {round}: prompt (pp) {pp:.2} s; {} patches in {tg:.2} s = {:.1} patches a second (tg; 6.25 = real time); decode {dec:.2} s; \
                         {secs:.2} s of speech in {:.2} s = {:.2}x real time", made.len(), made.len() as f64 / tg, pp + tg + dec, secs / (pp + tg + dec)));
        }
    }
    Ok(worst)
}
