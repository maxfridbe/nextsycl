//! Stage by stage against the reference (reference/mosssfx/ref.py: MOSS-SoundEffect's own pipeline, float32 on the
//! CPU), each stage from the reference's own input.
//!
//! ```text
//!   tokens   request.json's text                 -> ids.npy
//!   noise    request.json's seed                 -> noise.npy (torch's CPU randn, rebuilt)
//!   sigmas   request.json's steps                -> request.json's sigmas
//!   te       ids.npy                             -> te.npy [n, 2048]
//!   ctx      te.npy                              -> ctx.npy [512, 1536] (the DiT's text embedding)
//!   time     the first timestep                  -> temb0.npy, tmod0.npy
//!   dit      step 0's x, te.npy                  -> x0, blk0, blk_last, head0 (the positive branch's states)
//!   steps    step_<i>_x.npy, te.npy              -> step_<i>_vp.npy / _vn.npy (each dumped step, teacher-forced)
//!   free     noise.npy, te.npy                   -> latents.npy (the whole flow from the reference's noise)
//!   vae      latents.npy                         -> audio_full.npy (the whole latent) and audio.npy (the margin decode)
//!   clip     request.json                        -> audio.npy (everything: the prompt, the flow, the decode)
//!   speed    request.json                        -> seconds a clip, x real time
//! ```

use std::path::Path;
use std::time::Instant;

use nextsycl_audio::{Audio, Error, Result};
use serde_json::Value;

use crate::dit::{CTX, DIM, IN, TEXT};
use crate::nn::Scratch;
use crate::vae::RATE;
use crate::{sample, MossSfx, Sfx, FRAMES};

const GIB: f64 = (1u64 << 30) as f64;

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

fn f32s(dir: &Path, name: &str) -> Result<Vec<f32>> {
    Ok(read_npy(&dir.join(name))?.1.into_iter().map(|x| x as f32).collect())
}

/// |a - b| / |b| over the whole vectors
pub fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        d += ((*x - *y) as f64).powi(2);
        n += (*y as f64).powi(2);
    }
    (d / n.max(1e-30)).sqrt()
}

pub fn cos(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        ab += *x as f64 * *y as f64;
        aa += (*x as f64).powi(2);
        bb += (*y as f64).powi(2);
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

/// [c, t] channels first to [t, c] (and back with the arguments swapped)
pub fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = x[r * cols + c];
        }
    }
    out
}

fn line(log: &mut dyn FnMut(String), what: &str, a: &[f32], b: &[f32]) -> f64 {
    let r = rel(a, b);
    log(format!("{what:<34} rel {r:.3e}  cos {:.6}  ({} values)", cos(a, b), b.len()));
    r
}

fn the_request(dir: &Path, req: &Value) -> Result<Sfx> {
    let f = |k: &str| req[k].as_f64().ok_or_else(|| Error(format!("{}: request.json has no {k}", dir.display())));
    Ok(Sfx { prompt: req["prompt"].as_str().unwrap_or_default().to_string(), negative: String::new(), seconds: f("seconds")?, steps: f("steps")? as usize,
             cfg: f("cfg")? as f32, shift: f("shift")? as f32, suffix: true, seed: f("seed")? as u64, margin: Some(16) })
}

/// Runs `stages` (comma-separated names above, or "all") against the dump in `dir`
pub fn run(e: &MossSfx, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let on = |s: &str| stages.iter().any(|x| *x == s || *x == "all");
    let mut worst = 0f64;
    let mut log = |m: String| {
        if let Some(r) = m.split(" rel ").nth(1).and_then(|t| t.split_whitespace().next()).and_then(|t| t.parse::<f64>().ok()) {
            worst = worst.max(r);
        }
        log(m)
    };
    let log = &mut log;
    let req: Value = serde_json::from_slice(&std::fs::read(dir.join("request.json")).map_err(|e| Error(format!("{}: {e}", dir.display())))?)
        .map_err(|e| Error(format!("request.json: {e}")))?;
    let sfx = the_request(dir, &req)?;
    let mut s = Scratch::default();
    let ids_ref: Vec<u32> = read_npy(&dir.join("ids.npy"))?.1.into_iter().map(|x| x as u32).collect();
    let te_ref = f32s(dir, "te.npy")?;
    let mut pos = te_ref.clone();
    pos.resize(CTX * TEXT, 0.0);
    let neg = vec![0f32; CTX * TEXT];
    if on("tokens") {
        let text = sample::prompt_text(&sfx.prompt, sfx.seconds, true);
        let want = req["text"].as_str().unwrap_or_default();
        let ids = crate::tokens(&e.tok, &text);
        log(format!("tokens: text {} ({text:?}), ids {} ({} of them)", if text == want { "identical" } else { "DIFFERENT" },
                    if ids == ids_ref { "identical" } else { "DIFFERENT" }, ids.len()));
    }
    if on("noise") {
        let ours = sample::noise(sfx.seed, FRAMES);
        let want = transpose(&f32s(dir, "noise.npy")?, IN, FRAMES);
        line(log, "noise (torch randn, seed)", &ours, &want);
    }
    if on("sigmas") {
        let ours = sample::sigmas(sfx.steps, sfx.shift);
        let want: Vec<f32> = req["sigmas"].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect()).unwrap_or_default();
        let same = ours.len() == want.len() && ours.iter().zip(&want).all(|(a, b)| a == b);
        let most = ours.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        log(format!("sigmas ({}): {}, largest difference {most:.2e}", ours.len(), if same { "identical" } else { "differ" }));
    }
    if on("te") {
        let t0 = Instant::now();
        let ours = e.te.encode(&e.nsd, &mut s, &ids_ref)?;
        line(log, &format!("text encoder ({} tokens, {:.0} ms)", ids_ref.len(), t0.elapsed().as_secs_f64() * 1e3), &ours, &te_ref);
    }
    if on("ctx") {
        let (_, emb) = e.dit.context_branch(&e.nsd, &mut s, &pos)?;
        line(log, "DiT text embedding", &emb, &f32s(dir, "ctx.npy")?);
    }
    let sig = sample::sigmas(sfx.steps, sfx.shift);
    let ts: Vec<f32> = sig.iter().map(|v| v * 1000.0).collect();
    let times = e.dit.times(&e.nsd, &mut s, &ts)?;
    if on("time") {
        line(log, "time embedding (step 0)", &times[0].t, &f32s(dir, "temb0.npy")?);
        line(log, "time projection (step 0)", &times[0].t_mod, &f32s(dir, "tmod0.npy")?);
    }
    let guided = sfx.cfg != 1.0;
    let ctx = if guided { e.dit.context(&e.nsd, &mut s, &[&pos, &neg])? } else { e.dit.context(&e.nsd, &mut s, &[&pos])? };
    let half = FRAMES * IN;
    if on("dit") {
        let x = transpose(&f32s(dir, "step_0_x.npy")?, IN, FRAMES);
        let mut dump = Vec::new();
        let t0 = Instant::now();
        e.dit.forward(&e.nsd, &mut s, &ctx, &x, &times[0], Some(&mut dump))?;
        log(format!("DiT step 0 with its dumps: {:.0} ms", t0.elapsed().as_secs_f64() * 1e3));
        for (name, v) in &dump {
            let want = f32s(dir, &format!("{name}.npy"))?;
            let n = if name == "head0" { half } else { FRAMES * DIM };
            line(log, &format!("DiT {name}"), &v[..n.min(v.len())], &want);
        }
    }
    if on("steps") {
        for (i, time) in times.iter().enumerate() {
            if !dir.join(format!("step_{i}_x.npy")).is_file() {
                continue;
            }
            let x = transpose(&f32s(dir, &format!("step_{i}_x.npy"))?, IN, FRAMES);
            let t0 = Instant::now();
            let v = e.dit.forward(&e.nsd, &mut s, &ctx, &x, time, None)?;
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let vp = transpose(&f32s(dir, &format!("step_{i}_vp.npy"))?, IN, FRAMES);
            line(log, &format!("step {i} velocity, prompt ({ms:.0} ms)"), &v[..half], &vp);
            if guided {
                let vn = transpose(&f32s(dir, &format!("step_{i}_vn.npy"))?, IN, FRAMES);
                line(log, &format!("step {i} velocity, empty"), &v[half..], &vn);
                let g: Vec<f32> = (0..half).map(|j| v[half + j] + sfx.cfg * (v[j] - v[half + j])).collect();
                let gr: Vec<f32> = (0..half).map(|j| vn[j] + sfx.cfg * (vp[j] - vn[j])).collect();
                line(log, &format!("step {i} guided velocity"), &g, &gr);
            }
        }
    }
    let lat_ref = transpose(&f32s(dir, "latents.npy")?, IN, FRAMES);
    if on("free") {
        let mut x = transpose(&f32s(dir, "noise.npy")?, IN, FRAMES);
        let t0 = Instant::now();
        let mut rels = Vec::new();
        let mut at = |i: usize, xi: &[f32], _v: &[f32]| -> Result<()> {
            if let Ok(r) = f32s(dir, &format!("step_{i}_x.npy")) {
                rels.push((i, rel(xi, &transpose(&r, IN, FRAMES))));
            }
            Ok(())
        };
        e.denoise(&mut s, &ctx, guided, &mut x, &sfx, t0, &mut |_| Ok(()), &mut at)?;
        let secs = t0.elapsed().as_secs_f64();
        for (i, r) in rels {
            log(format!("free run, step {i}'s input            rel {r:.3e}"));
        }
        line(log, &format!("free run latents ({} steps, {secs:.1} s)", sfx.steps), &x, &lat_ref);
    }
    drop(ctx);
    if on("vae") {
        let t0 = Instant::now();
        let full = e.decode(&lat_ref, &Sfx { margin: None, seconds: 30.0, ..sfx.clone() })?;
        let tf = t0.elapsed().as_secs_f64();
        line(log, &format!("VAE decode, 30 s ({tf:.2} s)"), &full, &f32s(dir, "audio_full.npy")?);
        let t0 = Instant::now();
        let cut = e.decode(&lat_ref, &sfx)?;
        let tc = t0.elapsed().as_secs_f64();
        let want = f32s(dir, "audio.npy")?;
        line(log, &format!("VAE decode, {} s + margin ({tc:.2} s)", sfx.seconds), &cut, &want);
        let most = cut.iter().zip(&full).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        log(format!("margin decode against the whole latent's: largest difference {most:.2e}"));
    }
    if on("clip") || on("speed") {
        // the card's memory in use (every process) before the clip and at its peak (the free memory watched every 50 ms)
        let used = |g: &nextsycl_core::Gpu| g.memory().ok().and_then(|(t, f)| f.map(|f| t.saturating_sub(f)));
        let before = used(&e.gpu);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watch = {
            let (stop, g) = (stop.clone(), e.gpu.clone());
            std::thread::spawn(move || {
                let mut peak = 0u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    peak = peak.max(used(&g).unwrap_or(0));
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                peak
            })
        };
        let t0 = Instant::now();
        let y = e.run(&sfx, &mut |_| Ok(()));
        let secs = t0.elapsed().as_secs_f64();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let peak = watch.join().unwrap_or(0);
        let y = y?;
        if let Some(b) = before {
            log(format!("the card's memory in use (every process): {:.2} GiB before the clip, {:.2} GiB at its peak", b as f64 / GIB, peak as f64 / GIB));
        }
        let want = f32s(dir, "audio.npy")?;
        line(log, "the whole clip (prompt to waveform)", &y, &want);
        log(format!("clip: {:.1} s of sound in {secs:.2} s ({:.2}x real time; {} steps, cfg {})", y.len() as f64 / RATE as f64, y.len() as f64 / RATE as f64 / secs,
                    sfx.steps, sfx.cfg));
        let a = Audio { rate: RATE, channels: 1, samples: y };
        let out = std::env::temp_dir().join("mosssfx-check.wav");
        a.write_wav(&out, &[("INAM", &sfx.prompt)]).map_err(Error)?;
        log(format!("written {}", out.display()));
    }
    Ok(worst)
}
