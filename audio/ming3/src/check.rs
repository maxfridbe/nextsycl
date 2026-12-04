//! Stage by stage against the reference (reference/ming3/ref.py: the model's own code in float32 on the CPU, its noise and
//! its sampled latents recorded), each from the reference's own input.
//!
//! ```text
//!   text     fragments.json, tok.json          -> the splitter's fragments, the tokenizer's ids (identical)
//!   prompt   request.json                      -> ids.npy (the trained prompt layout, identical)
//!   spk      wav16k.npy -> fbank.npy -> spk_emb.npy   (the resampler, the filter bank, CAM++ on the host)
//!   venc     wav44k.npy                        -> enc_h.npy (the AudioVAE encoder's mean and scale)
//!   prefill  ids.npy, spk_emb.npy, latent.npy  -> embeds.npy (the spliced rows), z0.npy (the language model's last row)
//!   steps    noise.npy, lat.npy forced         -> z.npy, lat.npy, stop.npy, agg.npy a step at a time, each from the
//!                                                reference's own history (teacher forcing), then the steps free-running
//!   decode   lat.npy                           -> wav.npy (the AudioVAE decoder, 44.1 kHz)
//! ```

use std::path::Path;
use std::time::Instant;

use nextsycl_audio::{Error, Result};

use crate::front;
use crate::model::{Trace, HID, LATENT, MAX_CTX};
use crate::Ming3;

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
        log(format!("{what:<26} sizes differ: {} here, {} in the reference", got.len(), want.len()));
        *worst = f64::INFINITY;
        return;
    }
    let (rel, mx, cos) = compare(got, want);
    log(format!("{what:<26} rel {rel:.2e}  max {mx:.2e}  cos {cos:.6}"));
    *worst = worst.max(rel);
}

pub fn run(e: &Ming3, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let want = |n: &str| -> Result<Vec<f32>> { Ok(f32s(read_npy(&dir.join(n))?.1)) };
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).map_err(|er| Error(er.to_string()))?).map_err(|er| Error(er.to_string()))?;
    let s = |k: &str| r[k].as_str().map(str::to_string);
    let has_ref = r["ref"].as_bool().unwrap_or(false);
    let zero = r["zero_spk"].as_bool().unwrap_or(false);
    let ids: Vec<u32> = read_npy(&dir.join("ids.npy"))?.1.iter().map(|x| *x as u32).collect();
    let latent = if has_ref { Some(want("latent.npy")?) } else { None };
    let spk = if has_ref { Some(want("spk_emb.npy")?) } else { None };
    let (instruction, ref_text) = (s("instruction"), if has_ref { s("ref_text") } else { None });
    let lay = front::layout(&e.tok, &s("prompt").unwrap_or_default(), &s("fragment").unwrap_or_default(), (has_ref || zero) as usize, instruction.as_deref(), ref_text.as_deref(),
                            latent.as_ref().map_or(0, |l| l.len() / LATENT))?;
    if stages.contains(&"text") {
        let frags: Vec<String> = serde_json::from_str(&std::fs::read_to_string(dir.join("fragments.json")).map_err(|er| Error(er.to_string()))?).map_err(|er| Error(er.to_string()))?;
        let mine = front::fragments(&s("text").unwrap_or_default(), s("lang").as_deref(), s("task_name").as_deref() == Some("DIALECT"), 24)?;
        log(format!("{:<26} {} fragments here, {} in the reference: {}", "text fragments", mine.len(), frags.len(), if mine == frags { "identical" } else { "DIFFERENT" }));
        if mine != frags {
            log(format!("  here {mine:?}\n  ref  {frags:?}"));
            worst = f64::INFINITY;
        }
        let cases: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(dir.join("tok.json")).map_err(|er| Error(er.to_string()))?).map_err(|er| Error(er.to_string()))?;
        let mut bad = 0;
        for c in &cases {
            let want: Vec<u32> = c["ids"].as_array().into_iter().flatten().filter_map(|v| v.as_u64().map(|x| x as u32)).collect();
            let got = e.tok.encode(c["text"].as_str().unwrap_or(""));
            if got != want {
                bad += 1;
                log(format!("  token case {:?}: here {got:?}, reference {want:?}", c["text"]));
            }
        }
        log(format!("{:<26} {} cases, {}", "tokenizer", cases.len(), if bad == 0 { "identical".to_string() } else { format!("{bad} DIFFERENT") }));
        if bad > 0 {
            worst = f64::INFINITY;
        }
    }
    if stages.contains(&"prompt") {
        let same = lay.ids == ids;
        log(format!("{:<26} {} rows here, {} in the reference: {}", "prompt tokens", lay.ids.len(), ids.len(), if same { "identical" } else { "DIFFERENT" }));
        if !same {
            log(format!("  here {:?}\n  ref  {:?}", &lay.ids[..lay.ids.len().min(60)], &ids[..ids.len().min(60)]));
            worst = f64::INFINITY;
        }
    }
    if stages.contains(&"spk") && has_ref {
        // the resamplers, from the recording itself when the dump names it
        if let Some(p) = s("ref_path").filter(|p| Path::new(p).is_file()) {
            let (x, rate) = nextsycl_audio::decode_audio(&std::fs::read(&p).map_err(|er| Error(er.to_string()))?).map_err(Error)?;
            report(log, &mut worst, "resample to 16 kHz", &crate::dsp::resample(&x, rate, 16000), &want("wav16k.npy")?);
            let w44 = crate::dsp::resample(&x, rate, crate::RATE);
            let pad = (crate::vae::SPAN - w44.len() % crate::vae::SPAN) % crate::vae::SPAN;
            let mut p44 = vec![0f32; pad];
            p44.extend(w44);
            report(log, &mut worst, "resample to 44.1 kHz", &p44, &want("wav44k.npy")?);
        }
        let w16 = want("wav16k.npy")?;
        let fb = crate::dsp::fbank(&w16).ok_or_else(|| Error("recording too short".into()))?;
        report(log, &mut worst, "filter bank", &fb, &want("fbank.npy")?);
        let got = e.spk.embed(&want("fbank.npy")?, fb.len() / 80)?;
        // the encoder on this engine's own filter bank (as a request runs it): the first call, then the second
        let t = Instant::now();
        let own = e.spk.embed(&fb, fb.len() / 80)?;
        let cold = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let _ = e.spk.embed(&fb, fb.len() / 80)?;
        let warm = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let _ = crate::dsp::fbank(&w16);
        log(format!("campplus {} ({:.1} s of speech): {cold:.3} s the first time, {warm:.3} s the second; the filter bank {:.3} s", if e.spk.on_gpu() { "on the card" } else { "on the host" },
                    w16.len() as f64 / 16000.0, t.elapsed().as_secs_f64()));
        if e.spk.on_gpu() {
            let t = Instant::now();
            let host = e.spk.embed_host(&fb, fb.len() / 80)?;
            log(format!("campplus on the host (the reference path): {:.3} s", t.elapsed().as_secs_f64()));
            report(log, &mut worst, "speaker embedding (card vs host)", &own, &host);
        }
        report(log, &mut worst, "speaker embedding (192)", &got, &want("spk_emb.npy")?);
        report(log, &mut worst, "speaker embedding (own filter bank)", &own, &want("spk_emb.npy")?);
    }
    if stages.contains(&"venc") && has_ref {
        let w = want("wav44k.npy")?;
        let t = Instant::now();
        let h = e.vae.encode(&e.ops, &e.nsd, &w)?;
        log(format!("vae encoder: {:.2} s of speech in {:.2} s", w.len() as f64 / 44100.0, t.elapsed().as_secs_f64()));
        let wh = want("enc_h.npy")?;
        report(log, &mut worst, "encoder (mean | scale)", &h, &wh);
        let (mut gm, mut wm) = (Vec::new(), Vec::new());
        for f in 0..h.len() / (2 * LATENT) {
            gm.extend_from_slice(&h[f * 2 * LATENT..f * 2 * LATENT + LATENT]);
            wm.extend_from_slice(&wh[f * 2 * LATENT..f * 2 * LATENT + LATENT]);
        }
        report(log, &mut worst, "encoder mean", &gm, &wm);
    }
    let n_steps = if stages.contains(&"steps") || stages.contains(&"prefill") { read_npy(&dir.join("z.npy"))?.0.first().copied().unwrap_or(0) } else { 0 };
    if stages.contains(&"prefill") || stages.contains(&"steps") {
        let (ops, nsd, m) = (&e.ops, &e.nsd, &e.model);
        let cfg = r["cfg"].as_f64().unwrap_or(2.0) as f32;
        let steps = r["steps"].as_u64().unwrap_or(10) as usize;
        let noise = want("noise.npy")?;
        let wz = want("z.npy")?;
        let wlat = want("lat.npy")?;
        let wstop = want("stop.npy")?;
        let wagg = want("agg.npy")?;
        let l = lay.ids.len();
        let speakers: Vec<(usize, Option<Vec<f32>>)> = lay.speakers.iter().map(|p| (*p, spk.clone())).collect();
        let sess = m.session(ops, nsd, steps)?;
        let fill = |sess: &crate::model::Session| m.fill_prompt(ops, nsd, sess, &lay.ids, &speakers, lay.latent.zip(latent.as_deref()));
        fill(&sess)?;
        report(log, &mut worst, "prompt embeddings", &m.rows(&sess, l)?, &want("embeds.npy")?);
        if l + n_steps > MAX_CTX {
            return Err(Error(format!("{l} prompt rows and {n_steps} steps do not fit {MAX_CTX}")));
        }
        // teacher forcing: every step from the reference's own latents (its history and its next input row)
        let t0 = Instant::now();
        let (mut zr, mut lr, mut sr, mut ar) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut n, mut p0) = (l, 0usize);
        for i in 0..n_steps {
            let mut tr = Trace::default();
            let nz = &noise[i * LATENT..(i + 1) * LATENT];
            let tl = &wlat[i * LATENT..(i + 1) * LATENT];
            m.step(ops, nsd, &sess, n, p0, nz, cfg, Some(tl), Some(&mut tr))?;
            zr.push(compare(&tr.z, &wz[i * HID..(i + 1) * HID]).0);
            lr.push(compare(&tr.lat, tl).0);
            sr.push(compare(&tr.stop, &wstop[i * 2..i * 2 + 2]).1);
            ar.push(compare(&tr.agg, &wagg[i * HID..(i + 1) * HID]).0);
            if i == 0 {
                report(log, &mut worst, "LM last row (prompt) z0", &tr.z, &want("z0.npy")?);
            }
            p0 += n;
            n = 1;
        }
        log(format!("teacher-forced {n_steps} steps in {:.1} s", t0.elapsed().as_secs_f64()));
        let fmt = |v: &[f64]| format!("max {:.2e}  mean {:.2e}  last {:.2e}", v.iter().cloned().fold(0.0, f64::max), v.iter().sum::<f64>() / v.len().max(1) as f64, v.last().copied().unwrap_or(0.0));
        let head = |v: &[f64]| v.iter().take(6).map(|x| format!("{x:.1e}")).collect::<Vec<_>>().join(" ");
        log(format!("{:<26} first six: z {} | lat {}", "per step", head(&zr), head(&lr)));
        log(format!("{:<26} {}", "z (rel, per step)", fmt(&zr)));
        log(format!("{:<26} {}", "latent (rel, per step)", fmt(&lr)));
        log(format!("{:<26} {}", "stop prob (abs, per step)", fmt(&sr)));
        log(format!("{:<26} {}", "aggregator row (rel)", fmt(&ar)));
        worst = worst.max(zr.iter().cloned().fold(0.0, f64::max)).max(lr.iter().cloned().fold(0.0, f64::max)).max(ar.iter().cloned().fold(0.0, f64::max));
        // free-running from the same noise: how far the latents drift (a flow is chaotic in its first steps' errors)
        let sess = m.session(ops, nsd, steps)?;
        fill(&sess)?;
        let (mut n, mut p0) = (l, 0usize);
        let mut got = Vec::new();
        let mut rels = Vec::new();
        for i in 0..n_steps {
            let (lat, stop) = m.step(ops, nsd, &sess, n, p0, &noise[i * LATENT..(i + 1) * LATENT], cfg, None, None)?;
            rels.push(compare(&lat, &wlat[i * LATENT..(i + 1) * LATENT]).0);
            got.extend_from_slice(&lat);
            if stop > 0.5 && i > 3 {
                log(format!("free-running: stopped at step {} (the reference's {})", i + 1, n_steps));
                break;
            }
            p0 += n;
            n = 1;
        }
        log(format!("{:<26} {}", "free-running latents (rel)", fmt(&rels)));
        let k = got.len().min(wlat.len());
        report(log, &mut worst_free(), "free-running, all", &got[..k], &wlat[..k]);
    }
    if stages.contains(&"decode") {
        let lat = want("lat.npy")?;
        let t = Instant::now();
        let wav = e.decode(&lat)?;
        log(format!("vae decoder: {} latents to {:.2} s in {:.2} s", lat.len() / LATENT, wav.len() as f64 / 44100.0, t.elapsed().as_secs_f64()));
        report(log, &mut worst, "speech", &wav, &want("wav.npy")?);
    }
    Ok(worst)
}

/// The free-running comparison is reported but not counted in the worst error (it drifts by design)
fn worst_free() -> f64 {
    0.0
}
