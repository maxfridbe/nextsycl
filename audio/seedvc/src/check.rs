//! Stage by stage against the reference (reference/seedvc/ref.py: Seed-VC's own code in float32 on the CPU, its noise recorded), each stage from
//! the reference's own input.
//!
//! ```text
//!   feat  src16.npy, ref16.npy              -> src_feat.npy, ref_feat.npy  (Whisper's 80-band features, host)
//!   whisper src_feat / ref_feat             -> S_alt.npy, S_ori.npy        (the encoder, rows the recording covers)
//!   mel   src44.npy, ref44.npy              -> mel_src.npy, mel_ref.npy    (the 44.1 kHz mel, host)
//!   spk   ref16.npy                         -> fbank.npy, style.npy        (the filter bank, CAM++)
//!   rmvpe src16.npy, ref16.npy              -> rm_mel_src.npy, rm_hid_src.npy, rm_hid_ref.npy, f0_src.npy, f0_ref.npy (mel, salience, Hz)
//!   shift f0_src, f0_ref                    -> f0_shift.npy                (the register match and the semitone shift)
//!   reg   S_alt, S_ori, f0_shift, f0_ref    -> cond.npy, prompt_cond.npy   (the length regulator)
//!   dit   prompt_cond + cond, mel_ref, style, z.npy forced -> dit_in.npy, dit_res.npy, v1.npy (the first pass), mel.npy
//!   voc   mel.npy                           -> wav.npy                     (BigVGAN)
//!   all   src44.npy, ref44.npy, z.npy forced -> the whole engine path against wav.npy
//! ```

use std::path::Path;
use std::time::Instant;

use nextsycl_audio::{Error, Result, Reference};
use nextsycl_core::DevBuf;

use crate::dit::{DitTrace, DIM, MEL};
use crate::{front, median, shift_f0, Opts, SeedVc};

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
    } else if head.contains("'<f8'") {
        d.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes"))).collect()
    } else if head.contains("'<i4'") {
        d.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
    } else if head.contains("'<i8'") {
        d.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")) as f64).collect()
    } else {
        return Err(Error(format!("{}: {head}", path.display())));
    };
    if fortran && shape.len() > 1 {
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

fn transposed(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut o = vec![0f32; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            o[c * rows + r] = v[r * cols + c];
        }
    }
    o
}

pub const STAGES: &[&str] = &["feat", "whisper", "mel", "spk", "rmvpe", "shift", "reg", "dit", "voc", "all"];

pub fn run(e: &SeedVc, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let want = |n: &str| -> Result<Vec<f32>> { Ok(f32s(read_npy(&dir.join(n))?.1)) };
    let on = |s: &str| stages.is_empty() && s != "all" || stages.contains(&s);
    let meta = std::fs::read_to_string(dir.join("meta.json")).map_err(|er| Error(format!("meta.json: {er}")))?;
    let num = |k: &str| -> f64 { meta.split(&format!("\"{k}\": ")).nth(1).and_then(|s| s.split([',', '}']).next()).and_then(|s| s.trim().parse().ok()).unwrap_or(0.0) };
    let (steps, cfg, semis, auto) = (num("steps") as usize, num("cfg") as f32, num("semi_tone_shift"), num("auto_f0_adjust") != 0.0);
    let m1 = num("prompt_frames") as usize;
    if on("feat") {
        report(log, &mut worst, "whisper features (source)", &front::whisper_features(&want("src16.npy")?, &e.mel80), &want("src_feat.npy")?);
        report(log, &mut worst, "whisper features (target)", &front::whisper_features(&want("ref16.npy")?, &e.mel80), &want("ref_feat.npy")?);
    }
    if on("whisper") {
        for (w, f, s) in [("src16.npy", "src_feat.npy", "S_alt.npy"), ("ref16.npy", "ref_feat.npy", "S_ori.npy")] {
            let n = want(w)?.len() / 320 + 1;
            let h = e.whisper.run(&e.ops, &e.nsd, &want(f)?)?;
            report(log, &mut worst, &format!("encoder ({s})"), &h[..n * 768], &want(s)?);
        }
    }
    if on("mel") {
        let (m, f) = front::mel_dit(&want("src44.npy")?, &e.mel_dit);
        log(format!("source mel frames {f}"));
        report(log, &mut worst, "44.1 kHz mel (source)", &m, &want("mel_src.npy")?);
        let (m, f) = front::mel_dit(&want("ref44.npy")?, &e.mel_dit);
        log(format!("target mel frames {f}"));
        report(log, &mut worst, "44.1 kHz mel (target)", &m, &want("mel_ref.npy")?);
    }
    if on("spk") {
        let fb = nextsycl_speakerenc::fbank(&want("ref16.npy")?);
        report(log, &mut worst, "fbank", &fb, &want("fbank.npy")?);
        report(log, &mut worst, "style (CAM++)", &e.spk.embed_fbank(&fb, fb.len() / 80)?, &want("style.npy")?);
    }
    if on("rmvpe") {
        let w = want("src16.npy")?;
        let (mel, frames) = front::mel_rmvpe(&w, &e.mel_rmvpe);
        report(log, &mut worst, "rmvpe mel (source)", &mel, &want("rm_mel_src.npy")?);
        let sal = e.rmvpe.salience(&e.ops, &e.nsd, &want("rm_mel_src.npy")?, frames)?;
        report(log, &mut worst, "rmvpe salience (source)", &sal, &want("rm_hid_src.npy")?);
        let f0: Vec<f32> = e.rmvpe.decode(&sal, frames, 0.03).into_iter().map(|x| x as f32).collect();
        report(log, &mut worst, "F0 Hz (source)", &f0, &want("f0_src.npy")?);
        let wr = want("ref16.npy")?;
        let (melr, fr) = front::mel_rmvpe(&wr, &e.mel_rmvpe);
        let salr = e.rmvpe.salience(&e.ops, &e.nsd, &melr, fr)?;
        report(log, &mut worst, "rmvpe salience (target)", &salr, &want("rm_hid_ref.npy")?);
        let f0r: Vec<f32> = e.rmvpe.decode(&salr, fr, 0.03).into_iter().map(|x| x as f32).collect();
        report(log, &mut worst, "F0 Hz (target)", &f0r, &want("f0_ref.npy")?);
        // voiced frames that differ in being voiced at all
        let (a, b) = (want("f0_src.npy")?, want("f0_ref.npy")?);
        let flips = f0.iter().zip(&a).filter(|(g, w)| (**g > 1.0) != (**w > 1.0)).count() + f0r.iter().zip(&b).filter(|(g, w)| (**g > 1.0) != (**w > 1.0)).count();
        log(format!("frames whose voicing differs: {flips} of {}", a.len() + b.len()));
    }
    if on("shift") {
        let f0r: Vec<f64> = read_npy(&dir.join("f0_ref.npy"))?.1;
        let f0s: Vec<f64> = read_npy(&dir.join("f0_src.npy"))?.1;
        let mut voiced: Vec<f64> = f0r.iter().filter(|f| **f > 1.0).map(|f| (f + 1e-5).ln()).collect();
        let sh: Vec<f32> = shift_f0(&f0s, median(&mut voiced), auto, semis).into_iter().map(|x| x as f32).collect();
        report(log, &mut worst, "shifted F0", &sh, &want("f0_shift.npy")?);
    }
    let regulate = |sn: &str, f: &str| -> Result<DevBuf> {
        let (shape, s) = read_npy(&dir.join(sn))?;
        let f0 = read_npy(&dir.join(f))?.1;
        let t = if sn == "S_alt.npy" { read_npy(&dir.join("mel_src.npy"))?.0[1] } else { m1 };
        e.regulator.run(&e.ops, &e.nsd, &f32s(s), shape[0], &f0, t)
    };
    if on("reg") {
        let c = regulate("S_alt.npy", "f0_shift.npy")?;
        report(log, &mut worst, "regulated content (source)", &c.to_f32()?, &want("cond.npy")?);
        let p = regulate("S_ori.npy", "f0_ref.npy")?;
        report(log, &mut worst, "regulated content (target)", &p.to_f32()?, &want("prompt_cond.npy")?);
    }
    let z_time_major = |l: usize| -> Result<Vec<f32>> { Ok(transposed(&want("z.npy")?, MEL, l)) };
    if on("dit") || on("voc") {
        let c = regulate("S_alt.npy", "f0_shift.npy")?;
        let p = regulate("S_ori.npy", "f0_ref.npy")?;
        let l = c.len / (4 * DIM) + m1;
        let cat = DevBuf::f32(&e.ops.gpu, l * DIM)?;
        cat.copy_within(0, &p, 0, m1 * DIM * 4)?;
        cat.copy_within(m1 * DIM * 4, &c, 0, c.len)?;
        let mel_ref = transposed(&want("mel_ref.npy")?, MEL, m1);
        let style = want("style.npy")?;
        let mut tr = DitTrace::default();
        let t0 = Instant::now();
        let (mel, rows) = e.dit.run(&e.ops, &e.nsd, &cat, &mel_ref, &style, &z_time_major(l)?, steps, cfg, Some(&mut tr))?;
        log(format!("diffusion {steps} steps over {l} rows: {:.2} s", t0.elapsed().as_secs_f64()));
        if on("dit") {
            report(log, &mut worst, "input projection", &tr.input, &want("dit_in.npy")?);
            report(log, &mut worst, "transformer output", &tr.res, &want("dit_res.npy")?);
            let v: Vec<f32> = (0..2).flat_map(|b| transposed(&tr.v1[b * l * MEL..(b + 1) * l * MEL], l, MEL)).collect();
            report(log, &mut worst, "first velocity", &v, &want("v1.npy")?);
            let got = mel.to_f32()?;
            log(format!("mel frames {rows}"));
            report(log, &mut worst, "made mel", &got, &want("mel.npy")?);
        }
    }
    if on("voc") {
        let (shape, mel) = read_npy(&dir.join("mel.npy"))?;
        let md = DevBuf::from_f32(&e.ops.gpu, &f32s(mel))?;
        let t0 = Instant::now();
        let wav = e.vocoder.run(&e.ops, &md, shape[1])?;
        log(format!("vocoder {} samples: {:.2} s", wav.len(), t0.elapsed().as_secs_f64()));
        report(log, &mut worst, "speech", &wav, &want("wav.npy")?);
    }
    if on("all") {
        let (src, rf) = (want("src44.npy")?, want("ref44.npy")?);
        // where the whole path leaves the reference's inputs: the resampled source and target, the content, the pitch, the regulated rows
        let w16 = crate::dsp::resample(&src, 44100, 16000);
        report(log, &mut worst, "16 kHz source (resampled)", &w16, &want("src16.npy")?);
        let r16 = crate::dsp::resample(&rf, 44100, 16000);
        report(log, &mut worst, "16 kHz target (resampled)", &r16, &want("ref16.npy")?);
        let (content, _) = e.content(&w16)?;
        report(log, &mut worst, "content (source)", &content, &want("S_alt.npy")?);
        let f0: Vec<f32> = e.pitch(&w16)?.into_iter().map(|x| x as f32).collect();
        report(log, &mut worst, "F0 (source)", &f0, &want("f0_src.npy")?);
        let p = e.prompt(&Reference { samples: rf, rate: 44100, text: None, words: Vec::new() })?;
        report(log, &mut worst, "prompt mel", &p.mel, &transposed(&want("mel_ref.npy")?, MEL, m1));
        report(log, &mut worst, "prompt style", &p.style, &want("style.npy")?);
        report(log, &mut worst, "prompt cond", &p.cond.to_f32()?, &want("prompt_cond.npy")?);
        let f0d = e.pitch(&w16)?;
        let sh = shift_f0(&f0d, p.median_log_f0, auto, semis);
        report(log, &mut worst, "shifted F0 (whole path)", &sh.iter().map(|x| *x as f32).collect::<Vec<_>>(), &want("f0_shift.npy")?);
        let cnd = e.regulator.run(&e.ops, &e.nsd, &content, content.len() / 768, &sh, src.len() / 512)?;
        report(log, &mut worst, "cond (whole path)", &cnd.to_f32()?, &want("cond.npy")?);
        let l0 = m1 + src.len() / 512;
        let cat = DevBuf::f32(&e.ops.gpu, l0 * DIM)?;
        cat.copy_within(0, &p.cond, 0, m1 * DIM * 4)?;
        cat.copy_within(m1 * DIM * 4, &cnd, 0, cnd.len)?;
        let (mel, rows) = e.dit.run(&e.ops, &e.nsd, &cat, &p.mel, &p.style, &z_time_major(l0)?, steps, cfg, None)?;
        report(log, &mut worst, "made mel (whole path)", &mel.to_f32()?, &want("mel.npy")?);
        let w = e.vocoder.run(&e.ops, &mel, rows)?;
        report(log, &mut worst, "speech (its mel)", &w, &want("wav.npy")?);
        let l = m1 + src.len() / 512;
        let o = Opts { steps, cfg, pitch_shift: semis, auto_f0: auto };
        let t0 = Instant::now();
        let wav = e.sing(&src, &p, &o, 7, Some(&z_time_major(l)?), &mut |_| Ok(()), t0)?;
        log(format!("whole path {} samples: {:.2} s", wav.len(), t0.elapsed().as_secs_f64()));
        report(log, &mut worst, "speech (whole path)", &wav, &want("wav.npy")?);
        // the waveform is phase-sensitive (a mel 1e-4 off moves it by a tenth); what it says is its mel
        let rw = want("wav.npy")?;
        let (ma, _) = front::mel_dit(&wav, &e.mel_dit);
        let (mb, _) = front::mel_dit(&rw, &e.mel_dit);
        let (rel, mx, cos) = compare(&ma, &mb);
        log(format!("{:<26} rel {rel:.2e}  max {mx:.2e}  cos {cos:.6}", "mel of the speech"));
    }
    log(format!("worst relative error {worst:.2e}"));
    Ok(worst)
}
