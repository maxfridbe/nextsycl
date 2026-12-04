//! Stage by stage against the reference (reference/fireredtts3/ref.py: the package's own code in float32 on the CPU, on the same
//! files), each from the reference's own input.
//!
//! ```text
//!   tokens    request.json                        -> tokens.npy (the prompt's ids: identical)
//!   speaker   prompt16k.npy                       -> fbank.npy, spk.npy
//!   redae     prompt24k.npy                       -> enc_hidden.npy, enc_down.npy, latents.npy; latents.npy -> recon.npy
//!   prefill   the reference's prompt              -> patch_prompt.npy, bb0.npy
//!   dit       dit_x.npy's first evaluation        -> dit_v.npy
//!   patches   noise.npy, the reference's patches fed back, stop logits -> feats.npy, bb.npy, stop.npy
//!   codec     latents.npy + feats.npy             -> speech.npy
//! ```

use std::path::Path;
use std::time::Instant;

use nextsycl_audio::{Error, Result};

use crate::model::{t_span, FEAT, PATCH};
use crate::{FireRedTts3, Prompt};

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
        log(format!("{what:<26} sizes differ: {} here, {} in the reference", got.len(), want.len()));
        *worst = f64::INFINITY;
        return;
    }
    let (rel, mx, cos) = compare(got, want);
    log(format!("{what:<26} rel {rel:.2e}  max {mx:.2e}  cos {cos:.6}"));
    *worst = worst.max(rel);
}

pub fn run(e: &FireRedTts3, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let want = |n: &str| -> Result<Vec<f32>> { Ok(f32s(read_npy(&dir.join(n))?.1)) };
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).map_err(|e| Error(e.to_string()))?).map_err(|e| Error(e.to_string()))?;
    let s = |k: &str| r[k].as_str().unwrap_or("").to_string();
    let toks: Vec<u32> = read_npy(&dir.join("tokens.npy"))?.1.iter().map(|x| *x as u32).collect();
    let steps = r["steps"].as_u64().unwrap_or(10) as usize;
    let cfg = r["cfg"].as_f64().unwrap_or(2.0) as f32;
    if stages.contains(&"tokens") {
        let ids = e.tokens(&s("language"), &s("prompt_text"), &s("text"));
        let same = ids == toks;
        log(format!("{:<26} {} ids here, {} in the reference: {}", "prompt tokens", ids.len(), toks.len(), if same { "identical" } else { "DIFFERENT" }));
        if !same {
            log(format!("  here {:?}\n  ref  {:?}", &ids[..ids.len().min(40)], &toks[..toks.len().min(40)]));
            worst = f64::INFINITY;
        }
    }
    if stages.contains(&"speaker") {
        let w16 = want("prompt16k.npy")?;
        let fb = crate::campp::fbank(&w16);
        report(log, &mut worst, "fbank", &fb, &want("fbank.npy")?);
        let t = Instant::now();
        let emb = e.speaker.embed_fbank(&want("fbank.npy")?, fb.len() / 80)?;
        let cold = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let again = e.speaker.embed_fbank(&want("fbank.npy")?, fb.len() / 80)?;
        log(format!("speaker encoder ({}): {cold:.3} s the first time, {:.3} s the second; fbank {:.3} s", if e.speaker.on_gpu() { "on the card" } else { "on the host" },
                    t.elapsed().as_secs_f64(), { let t = Instant::now(); let _ = crate::campp::fbank(&w16); t.elapsed().as_secs_f64() }));
        report(log, &mut worst, "speaker (second run vs first)", &again, &emb);
        if e.speaker.on_gpu() {
            let t = Instant::now();
            let host = e.speaker.embed_fbank_host(&want("fbank.npy")?, fb.len() / 80)?;
            log(format!("speaker encoder (host reference path): {:.3} s", t.elapsed().as_secs_f64()));
            report(log, &mut worst, "speaker (card vs host)", &emb, &host);
        }
        report(log, &mut worst, "speaker (reference fbank)", &emb, &want("spk.npy")?);
        report(log, &mut worst, "speaker (own fbank)", &e.speaker.embed(&w16)?, &want("spk.npy")?);
    }
    if stages.contains(&"prompt") {
        // the prompt's time (pp) for the dump's 24 kHz recording: RedAE encode, CAM++, as one request makes it; the first call
        // of the process, then two more, and CAM++ alone
        let w24 = want("prompt24k.npy")?;
        for i in 0..3 {
            let t = Instant::now();
            let p = e.prompt(&w24, 24000)?;
            log(format!("prompt (pp) of {:.1} s, speaker encoder {}: {:.3} s ({}) ", w24.len() as f64 / 24000.0, if e.speaker.on_gpu() { "on the card" } else { "on the host" },
                        t.elapsed().as_secs_f64(), if i == 0 { "first" } else { "again" }));
            let _ = p;
        }
        let w16 = crate::resample(&w24, 24000, 16000);
        let t = Instant::now();
        let _ = e.speaker.embed(&w16)?;
        log(format!("speaker encoder alone, fbank and network: {:.3} s", t.elapsed().as_secs_f64()));
    }
    let p24 = want("prompt24k.npy")?;
    let lat = want("latents.npy")?;
    if stages.contains(&"redae") {
        let mut keep = Vec::new();
        let t = Instant::now();
        let got = e.redae.encode(&e.ops, &e.nsd, &p24, Some(&mut keep))?;
        log(format!("redae encode: {} samples to {} latents in {:.2} s", p24.len(), got.len() / FEAT, t.elapsed().as_secs_f64()));
        let wh = want("enc_hidden.npy")?;
        let rr: Vec<String> = (0..keep[0].len() / 896).step_by(16).map(|r| format!("{:.2}", compare(&keep[0][r * 896..(r + 1) * 896], &wh[r * 896..(r + 1) * 896]).0)).collect();
        log(format!("per-row rel (every 16th): {}", rr.join(" ")));
        report(log, &mut worst, "encoder (Qwen3)", &keep[0], &wh);
        report(log, &mut worst, "encoder (downsample)", &keep[1], &want("enc_down.npy")?);
        report(log, &mut worst, "latents", &got, &lat);
        let t = Instant::now();
        let wav = e.redae.decode(&e.ops, &e.nsd, &lat)?;
        log(format!("redae decode: {} latents to {:.2} s in {:.2} s", lat.len() / FEAT, wav.len() as f64 / 24000.0, t.elapsed().as_secs_f64()));
        report(log, &mut worst, "decode of the latents", &wav, &want("recon.npy")?);
    }
    let p = Prompt { wav: p24.clone(), latents: lat.clone(), speaker: want("spk.npy")? };
    let np = lat.len() / (PATCH * FEAT);
    let (ops, nsd, m) = (&e.ops, &e.nsd, &e.model);
    let emb = |ids: &[u32]| -> Result<Vec<f32>> {
        let mut v = Vec::new();
        for t in ids {
            v.extend(e.weights.rows_f32("backbone_llm.embed_tokens.weight", *t as usize, *t as usize + 1)?);
        }
        Ok(v)
    };
    if stages.contains(&"prefill") {
        let n = 1 + toks.len() + np;
        let mut sess = m.session(ops, n, np, 4)?;
        let t = Instant::now();
        m.prefill(ops, nsd, &mut sess, &emb(&toks)?, &lat, &p.speaker)?;
        ops.gpu.sync()?;
        log(format!("prefill: {n} rows in {:.2} s", t.elapsed().as_secs_f64()));
        let out = sess.bb.out.to_f32()?;
        report(log, &mut worst, "backbone (all rows)", &out[..n * 2048], &want("bb0.npy")?);
        let last = m.row(&sess, n - 1)?;
        report(log, &mut worst, "backbone (last row)", &last, &want("bb0.npy")?[(n - 1) * 2048..]);
    }
    if stages.contains(&"dit") {
        let x = want("dit_x.npy")?;
        let t = want("dit_t.npy")?;
        let want_v = want("dit_v.npy")?;
        let w = FEAT + 1024 + 512;
        let xt: Vec<f32> = (0..12).flat_map(|r| x[r * w..r * w + FEAT].to_vec()).collect();
        let bb3: Vec<f32> = (0..3).flat_map(|k| x[(k * 4) * w + FEAT..(k * 4) * w + FEAT + 1024].to_vec()).collect();
        let spk = x[FEAT + 1024..w].to_vec();
        // the first evaluation of a request: t = 0
        let mods = m.dit.mods(ops, nsd, &[t[0], 0.5])?;
        let tt = Instant::now();
        let v = m.flow_eval(ops, nsd, e.kern.as_ref(), &mods, 0, &xt, &bb3, &spk)?;
        log(format!("flow evaluation (t = {:.3}): {:.3} s", t[0], tt.elapsed().as_secs_f64()));
        report(log, &mut worst, "flow head (guided)", &v[..12 * FEAT], &want_v[..12 * FEAT]);
        report(log, &mut worst, "flow head (unguided)", &v[12 * FEAT..], &want_v[12 * FEAT..]);
    }
    if stages.contains(&"patches") || stages.contains(&"codec") {
        let noise = want("noise.npy")?;
        let wfeats = want("feats.npy")?;
        let n = wfeats.len() / (FEAT * PATCH);
        let mods = m.dit.mods(ops, nsd, &t_span(steps))?;
        let teach: Vec<Vec<f32>> = wfeats.chunks(FEAT * PATCH).map(|c| c.to_vec()).collect();
        let (mut keep, mut stops) = (Vec::new(), Vec::new());
        let t0 = Instant::now();
        let got = e.generate_patches(&toks, &p, &mods, n + 1, cfg, 0.5, &mut |i| {
            noise.get(i * FEAT * PATCH..(i + 1) * FEAT * PATCH).map(|x| x.to_vec()).unwrap_or_else(|| vec![0.0; FEAT * PATCH])
        }, t0, &mut |_| Ok(()), Some(&mut keep), Some(&teach), Some(&mut stops))?;
        log(format!("{:<26} {} patches here, {} in the reference; {:.1} s", "patches (teacher-forced)", got.len(), n, t0.elapsed().as_secs_f64()));
        let k = got.len().min(n);
        let rels: Vec<String> = got[..k].iter().zip(&teach).map(|(g, w)| format!("{:.0e}", compare(g, w).0)).collect();
        log(format!("{:<26} {}", "each patch (rel)", rels.join(" ")));
        if stages.contains(&"patches") {
            report(log, &mut worst, "all patches", &got[..k].concat(), &wfeats[..k * FEAT * PATCH]);
            let bb: Vec<f32> = keep[..k].concat();
            report(log, &mut worst, "backbone rows (per step)", &bb, &want("bb.npy")?[..k * 2048]);
            let ws = want("stop.npy")?;
            report(log, &mut worst, "stop logits", &stops, &ws);
        }
        if stages.contains(&"codec") {
            let t = Instant::now();
            let wav = e.decode(&p, &teach)?;
            log(format!("codec: {} patches to {:.2} s in {:.2} s", teach.len(), wav.len() as f64 / 24000.0, t.elapsed().as_secs_f64()));
            report(log, &mut worst, "speech", &wav, &want("speech.npy")?);
        }
    }
    Ok(worst)
}
