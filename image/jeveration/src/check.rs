//! The engine against reference/jeveration/ref.py's dumps (the authors' own pipeline on the CPU, on the same files,
//! given one random state): each stage fed the reference's own input, so a stage's error is its own.
//!
//! ```text
//!   tokens    prompt.txt through the template     -> ids.npy (exactly);  CLIP's ids -> clip_ids.npy (exactly)
//!   rows      state.npy, t.txt                     -> rows.npy (the 128 decision rows)
//!   backbone  ids.npy, rows.npy                    -> tap_L<n>.npy (the decision rows after layer n), hq.npy (the final normed rows)
//!   head      hq.npy, state.npy, t.txt             -> logits.npy [128, 8192]; the top code at each position
//!   clip      prompt.txt                           -> clip.npy [77, 768]
//!   decoder   codes.npy, clip.npy                  -> img_raw.npy [512, 512, 3] (before the clamp), img.npy (bytes as floats)
//!   full      prompt.txt, seed.txt: all ours       -> ours_full.png (the picture to put beside ref.png)
//!   prompts   four prompts of other lengths        -> the per-stage seconds of each one's first picture
//!   bench     prompt.txt                           -> per-stage seconds of warm pictures
//! ```

use std::path::Path;

use nextsycl_core::{DevBuf, Error, Result};
use nextsycl_image::Picture;

use crate::{head, Jeveration};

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
    let shape: Vec<usize> = head
        .split("'shape': (")
        .nth(1)
        .and_then(|s| s.split(')').next())
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_default();
    let d = &b[at + hl..];
    let v: Vec<f64> = if head.contains("'<f4'") {
        d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
    } else if head.contains("'<i4'") {
        d.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
    } else {
        return Err(Error(format!("{}: {head}", path.display())));
    };
    Ok((shape, v))
}

fn f32s(v: Vec<f64>) -> Vec<f32> {
    v.into_iter().map(|x| x as f32).collect()
}

/// (relative L2 error, max |difference|, cosine)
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

/// PSNR in dB of two pictures with values 0 ..= 255
pub fn psnr(got: &[f32], want: &[f32]) -> f64 {
    let mse = got.iter().zip(want).map(|(a, b)| ((*a - *b) as f64).powi(2)).sum::<f64>() / got.len().max(1) as f64;
    if mse <= 0.0 {
        return f64::INFINITY;
    }
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

fn note(name: &str, got: &[f32], want: &[f32], log: &mut dyn FnMut(String)) -> f64 {
    let (rel, mx, cos) = compare(got, want);
    let n = want.len().min(got.len());
    log(format!("{name:<28} rel {rel:.2e}  max {mx:.3e}  cos {cos:.6}  ({n} values{})", if got.len() != want.len() { format!(", {} vs {}", got.len(), want.len()) } else { String::new() }));
    if got.len() != want.len() {
        return 1.0;
    }
    rel
}

pub fn run(m: &Jeveration, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let get = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> { read_npy(&dir.join(format!("{name}.npy"))).map(|(s, v)| (s, f32s(v))) };
    let text = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| Error(format!("{name}: {e}")));
    let prompt = text("prompt.txt")?.trim_end_matches('\n').to_string();
    let mut worst = 0f64;
    let ids: Vec<u32> = read_npy(&dir.join("ids.npy"))?.1.iter().map(|x| *x as u32).collect();
    let nsd = &m.nsd;
    let state = || -> Result<head::State> {
        let (_, s) = get("state")?;
        let t: f32 = text("t.txt")?.trim().parse().map_err(|e| Error(format!("t.txt: {e}")))?;
        Ok(head::State { state: s, t })
    };
    if stages.contains(&"tokens") {
        let ours = m.backbone.ids(&prompt);
        let same = ours == ids;
        log(format!("tokens                       {} ({} vs {} ids{})", if same { "identical" } else { "DIFFER" }, ours.len(), ids.len(),
                    ours.iter().zip(&ids).position(|(a, b)| a != b).map_or(String::new(), |p| format!(", first at {p}"))));
        let cids: Vec<u32> = read_npy(&dir.join("clip_ids.npy"))?.1.iter().map(|x| *x as u32).collect();
        let ours = m.clip.ids(&prompt);
        let same2 = ours == cids;
        log(format!("clip tokens                  {}", if same2 { "identical" } else { "DIFFER" }));
        if !same2 {
            log(format!("  ours {:?}\n  ref  {:?}", &ours[..24], &cids[..24]));
        }
        if !same || !same2 {
            worst = worst.max(1.0);
        }
    }
    if stages.contains(&"rows") {
        let rows = m.head.decision_rows(&state()?);
        worst = worst.max(note("decision rows", &rows, &get("rows")?.1, log));
    }
    let rows_ref = if stages.iter().any(|s| matches!(*s, "backbone" | "head")) { Some(get("rows")?.1) } else { None };
    let mut hq_ours = None;
    if stages.contains(&"backbone") {
        let rows = rows_ref.as_ref().ok_or_else(|| Error("rows".into()))?;
        let taps: Vec<usize> = (1..=32).filter(|n| dir.join(format!("tap_L{n}.npy")).exists()).collect();
        let t0 = std::time::Instant::now();
        let (hq, kept) = m.backbone.decide_tapped(nsd, &ids, rows, &taps)?;
        nsd.wait()?;
        log(format!("backbone: {} rows in {:.3} s", ids.len() + rows.len() / m.backbone.hidden(), t0.elapsed().as_secs_f64()));
        for (n, v) in &kept {
            worst = worst.max(note(&format!("after layer {n}"), v, &get(&format!("tap_L{n}"))?.1, log));
        }
        let v = hq.to_f32()?;
        worst = worst.max(note("backbone out (normed)", &v, &get("hq")?.1, log));
        hq_ours = Some(hq);
    }
    if stages.contains(&"head") {
        // the reference's own hidden states in, so the head's error is its own
        let hq = DevBuf::from_f32(&m.nsd.gpu, &get("hq")?.1)?;
        let st = state()?;
        let t0 = std::time::Instant::now();
        let lg = m.head.logits(nsd, &hq, &st)?;
        log(format!("head: {:.3} s", t0.elapsed().as_secs_f64()));
        let want = get("logits")?.1;
        worst = worst.max(note("code logits", &lg, &want, log));
        let top = |v: &[f32]| -> Vec<usize> {
            v.chunks_exact(head::CODEBOOK).map(|r| r.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, x)| if *x > a.1 { (i, *x) } else { a }).0).collect()
        };
        let (a, b) = (top(&lg), top(&want));
        log(format!("top code agrees at {} of {} positions", a.iter().zip(&b).filter(|(x, y)| x == y).count(), a.len()));
        if let Some(hq) = &hq_ours {
            let lg2 = m.head.logits(nsd, hq, &st)?;
            worst = worst.max(note("code logits (our backbone)", &lg2, &want, log));
            let c = top(&lg2);
            log(format!("top code agrees at {} of {} positions (our backbone)", c.iter().zip(&b).filter(|(x, y)| x == y).count(), c.len()));
        }
    }
    if stages.contains(&"clip") {
        let t0 = std::time::Instant::now();
        let c = m.clip.encode(nsd, &prompt)?.to_f32()?;
        log(format!("clip: {:.3} s", t0.elapsed().as_secs_f64()));
        worst = worst.max(note("clip text states", &c, &get("clip")?.1, log));
    }
    if stages.contains(&"decoder") {
        let codes: Vec<usize> = read_npy(&dir.join("codes.npy"))?.1.iter().map(|x| *x as usize).collect();
        let d = head::CODE_DIM;
        let z: Vec<f32> = codes.iter().flat_map(|c| m.codebook[c * d..(c + 1) * d].iter().copied()).collect();
        let text = DevBuf::from_f32(&m.nsd.gpu, &get("clip")?.1)?;
        let t0 = std::time::Instant::now();
        let (rgb, raw) = m.decoder.decode_ex(nsd, &z, &text, true)?;
        log(format!("decoder: {:.3} s", t0.elapsed().as_secs_f64()));
        worst = worst.max(note("decoder out (pre clamp)", &raw, &get("img_raw")?.1, log));
        let ours: Vec<f32> = rgb.iter().map(|b| *b as f32).collect();
        let want = get("img")?.1;
        let (_, mx, cos) = compare(&ours, &want);
        log(format!("picture                      PSNR {:.2} dB  max {mx:.0}  cos {cos:.6}", psnr(&ours, &want)));
        Picture { width: 512, height: 512, channels: 3, data: rgb }.write_png(&dir.join("ours_decoder.png"), &[]).map_err(Error)?;
    }
    if stages.contains(&"full") {
        let seed = text("seed.txt").ok().and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0);
        let (rgb, t) = m.picture(&prompt, seed)?;
        log(format!("full: seed {seed}: backbone {:.3} head {:.3} clip {:.3} decoder {:.3}", t.backbone, t.head, t.clip, t.decoder));
        Picture { width: 512, height: 512, channels: 3, data: rgb }.write_png(&dir.join("ours_full.png"), &[]).map_err(Error)?;
    }
    if stages.contains(&"prompts") {
        // the first picture of prompts of other lengths (a request's usual case: a prompt not seen before)
        for (i, p) in ["A red apple.", "An old wooden sailing ship on a stormy sea, waves crashing over the bow, lightning in the dark clouds, dramatic oil painting.",
                       "A cat wearing a tiny wizard hat, reading a book by candlelight, cozy library, warm tones, detailed fur, illustration in the style of a children's storybook, soft shading.",
                       "Mountains at dusk."].iter().enumerate() {
            let t0 = std::time::Instant::now();
            let (_, t) = m.picture(p, 200 + i as u64)?;
            log(format!("prompt {} ({} ids): {:.3} s (backbone {:.3}, head {:.3}, clip {:.3}, decoder {:.3})", i + 1, m.backbone.ids(p).len(), t0.elapsed().as_secs_f64(),
                        t.backbone, t.head, t.clip, t.decoder));
        }
    }
    if stages.contains(&"bench") {
        let mut sum = crate::Times::default();
        let runs = 5;
        m.picture(&prompt, 1)?;
        let t0 = std::time::Instant::now();
        for i in 0..runs {
            let (_, t) = m.picture(&prompt, 100 + i)?;
            sum.prep += t.prep;
            sum.backbone += t.backbone;
            sum.head += t.head;
            sum.clip += t.clip;
            sum.decoder += t.decoder;
        }
        let r = runs as f64;
        log(format!("bench: {:.3} s a picture (prep {:.3}, backbone {:.3}, head {:.3}, clip {:.3}, decoder {:.3})", t0.elapsed().as_secs_f64() / r, sum.prep / r,
                    sum.backbone / r, sum.head / r, sum.clip / r, sum.decoder / r));
    }
    Ok(worst)
}
