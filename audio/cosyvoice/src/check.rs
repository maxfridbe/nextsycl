//! Stage by stage against the reference (reference/cosyvoice3/ref.py: the model's own code in float32 on the CPU, its noise buffers recorded),
//! each stage from the reference's own input.
//!
//! ```text
//!   mel   src16.npy                      -> src_mel.npy        (the resampled source's Whisper log mel, host)
//!   tok   src_mel.npy, prm16.npy         -> tok_h.npy, src_tok.npy, prm_tok.npy   (the tokenizer: its encoder output, its codes)
//!   spk   prm16.npy                      -> fbank.npy, spk.npy  (the filter bank, CAM++)
//!   feat  prm24.npy                      -> prm_feat.npy       (the prompt's 24 kHz mel)
//!   flow  prm_tok, src_tok, prm_feat, spk, z.npy forced -> emb.npy, spk_aff.npy, h.npy (mu), v1.npy (the first DiT pass), mel.npy
//!   hift  mel.npy, sine_waves.npy forced -> f0.npy, src_s.npy, wav.npy
//! ```

use std::path::Path;

use nextsycl_audio::{Error, Result};

use crate::flow::FlowTrace;
use crate::hift::HiftTrace;
use crate::{front, CosyVoice};

/// A little-endian .npy of float32, int32 or int64 (C order): (shape, values as f64)
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f64>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error(format!("{}: not a .npy", path.display())));
    }
    let (hl, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let head = String::from_utf8_lossy(&b[at..at + hl]).to_string();
    let fortran = head.contains("'fortran_order': True");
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
    if fortran && shape.len() > 1 {
        // a column-major file (a transposed view saved as it was): back to C order
        let mut o = vec![0f64; v.len()];
        for (i, x) in v.iter().enumerate() {
            let (mut rem, mut idx) = (i, vec![0usize; shape.len()]);
            for (d, s) in shape.iter().enumerate() {
                idx[d] = rem % s;
                rem /= s;
            }
            let dst = idx.iter().zip(&shape).fold(0usize, |acc, (i, s)| acc * s + i);
            o[dst] = *x;
        }
        return Ok((shape, o));
    }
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


pub const STAGES: &[&str] = &["mel", "tok", "spk", "feat", "flow", "hift"];

pub fn run(e: &CosyVoice, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let want = |n: &str| -> Result<Vec<f32>> { Ok(f32s(read_npy(&dir.join(n))?.1)) };
    let ints = |n: &str| -> Result<Vec<i32>> { Ok(read_npy(&dir.join(n))?.1.iter().map(|x| *x as i32).collect()) };
    let on = |s: &str| stages.is_empty() || stages.contains(&s);
    let t_of = |v: &[f32], rows: usize, cols: usize| -> Vec<f32> {
        let mut o = vec![0f32; v.len()];
        for r in 0..rows {
            for c in 0..cols {
                o[c * rows + r] = v[r * cols + c];
            }
        }
        o
    };
    if on("mel") {
        let src16 = want("src16.npy")?;
        let (m, f) = front::whisper_mel(&src16, &e.mel128);
        let w = want("src_mel.npy")?;
        log(format!("source mel frames {f}"));
        report(log, &mut worst, "whisper mel (source)", &m, &w);
    }
    if on("tok") {
        let (shape, mel) = read_npy(&dir.join("src_mel.npy"))?;
        let (mel, frames) = (f32s(mel), shape[1]);
        let (h, rows) = e.tok.encode(&e.ops, &e.nsd, &mel, frames)?;
        let got = h.to_f32()?;
        report(log, &mut worst, "encoder output", &got, &want("tok_h.npy")?);
        let codes = e.tok.quantize(&e.nsd, &h, rows)?;
        let r = ints("src_tok.npy")?;
        let diff = codes.iter().zip(&r).filter(|(a, b)| a != b).count();
        log(format!("source tokens: {} of {} differ", diff, r.len()));
        if codes.len() != r.len() {
            worst = f64::INFINITY;
        } else {
            worst = worst.max(diff as f64 / r.len() as f64);
        }
        let p = e.tokens(&want("prm16.npy")?)?;
        let pr = ints("prm_tok.npy")?;
        let pd = p.iter().zip(&pr).filter(|(a, b)| a != b).count();
        log(format!("prompt tokens: {} of {} differ", pd, pr.len()));
        if p.len() != pr.len() {
            worst = f64::INFINITY;
        } else {
            worst = worst.max(pd as f64 / pr.len() as f64);
        }
    }
    if on("spk") {
        let w16 = want("prm16.npy")?;
        let fb = nextsycl_speakerenc::fbank(&w16);
        report(log, &mut worst, "fbank", &fb, &want("fbank.npy")?);
        let s = e.spk.embed(&fb, fb.len() / 80)?;
        report(log, &mut worst, "speaker (CAM++)", &s, &want("spk.npy")?);
    }
    if on("feat") {
        let w24 = want("prm24.npy")?;
        let (m, rows) = front::matcha_mel(&w24, &e.mel80);
        log(format!("prompt mel frames {rows}"));
        report(log, &mut worst, "matcha mel (prompt)", &m, &want("prm_feat.npy")?);
    }
    if on("flow") {
        let (prm, src) = (ints("prm_tok.npy")?, ints("src_tok.npy")?);
        let mut all = prm.clone();
        all.extend_from_slice(&src);
        let emb = e.flow.embed_tokens(&all);
        report(log, &mut worst, "token embedding", &emb, &want("emb.npy")?);
        let spk_in = want("spk.npy")?;
        let spk = e.flow.speaker(&spk_in);
        report(log, &mut worst, "speaker affine", &spk, &want("spk_aff.npy")?);
        let feat = want("prm_feat.npy")?;
        let l = 2 * all.len();
        let z = t_of(&want("z.npy")?, flow_mel(), l);
        let mut tr = FlowTrace::default();
        let (mel, rows) = e.flow.run(&e.ops, &e.nsd, &emb, &feat, &spk, &z, crate::flow::STEPS, Some(&mut tr))?;
        report(log, &mut worst, "pre-lookahead (mu)", &tr.mu, &want("h.npy")?);
        // v1 here is [2, L, 80]; the reference's [2, 80, L]
        let v: Vec<f32> = (0..2).flat_map(|b| t_of(&tr.v1[b * l * 80..(b + 1) * l * 80], l, 80)).collect();
        let vw = want("v1.npy")?;
        report(log, &mut worst, "DiT first pass", &v, &vw);
        // where it differs: each pass, and each tenth of the rows (the reference [2, 80, L])
        for b in 0..2 {
            let (g, w) = (&v[b * 80 * l..(b + 1) * 80 * l], &vw[b * 80 * l..(b + 1) * 80 * l]);
            let parts: Vec<String> = (0..10).map(|p| {
                let (lo, hi) = (p * l / 10, (p + 1) * l / 10);
                let (mut e2, mut w2) = (0f64, 0f64);
                for c in 0..80 {
                    for t in lo..hi {
                        let (a, bb) = (g[c * l + t] as f64, w[c * l + t] as f64);
                        e2 += (a - bb) * (a - bb);
                        w2 += bb * bb;
                    }
                }
                format!("{:.1e}", (e2 / w2.max(1e-30)).sqrt())
            }).collect();
            log(format!("  pass {b} by tenths of the rows: {}", parts.join(" ")));
        }
        let got = mel.to_f32()?;
        log(format!("mel rows {rows}"));
        report(log, &mut worst, "flow mel", &got, &want("mel.npy")?);
    }
    if on("hift") {
        let (shape, mel) = read_npy(&dir.join("mel.npy"))?;
        let mel = f32s(mel);
        let t = shape[1];
        let md = nextsycl_core::DevBuf::from_f32(&e.ops.gpu, &mel)?;
        let f0 = e.hift.f0(&e.ops, &md, t)?;
        e.ops.gpu.sync()?;
        report(log, &mut worst, "F0", &f0.to_f32()?, &want("f0.npy")?);
        let sw = want("sine_waves.npy")?;
        let noise = move |n: usize, k: usize| sw[n * 9 + k];
        let mut tr = HiftTrace::default();
        let wav = e.hift.run(&e.ops, &md, t, &noise, Some(&mut tr))?;
        report(log, &mut worst, "source", &tr.src, &want("src_s.npy")?);
        report(log, &mut worst, "speech", &wav, &want("wav.npy")?);
    }
    log(format!("worst relative error {worst:.2e}"));
    Ok(worst)
}

fn flow_mel() -> usize {
    crate::flow::MEL
}
