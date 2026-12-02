//! Stage by stage against the reference (reference/voiceisolator/ref.py: inworld-voice-isolation 1.0.0 in float32 on
//! the CPU), each from the reference's own input. A dump directory holds one folder a clip (or is one):
//!
//! ```text
//!   prep    input.npy at rate.txt                      -> input48.npy (kaiser_best to 48 kHz)
//!   stft    input48.npy's first chunk                  -> spec.npy [bins, frames, 2]
//!   blocks  spec.npy (the reference's)                 -> enc.npy, block0.npy ... [bands, frames, width]
//!   raw     spec.npy                                   -> raw.npy [bins, frames, 4] (offline) | the stream's blended
//!                                                         outputs raw.npy [frames, bins, 4] (streaming)
//!   chunk   the first chunk                            -> out.npy (its forward: the voice of those samples)
//!   voice   input.npy                                  -> voice.npy (the package's isolate): max error, SI-SDR
//! ```

use std::path::{Path, PathBuf};
use std::time::Instant;

use nextsycl_audio::{AudioEngine, Error, IsolateRequest, Result};

use crate::dsp::{self, Pad};
use crate::VoiceIsolator;

/// A little-endian .npy of float32 (C order): (shape, values)
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error(format!("{}: not a .npy", path.display())));
    }
    let (hl, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let head = String::from_utf8_lossy(&b[at..at + hl]).to_string();
    if head.contains("'fortran_order': True") || !head.contains("'<f4'") {
        return Err(Error(format!("{}: float32 in C order expected ({head})", path.display())));
    }
    let shape: Vec<usize> = head.split("'shape': (").nth(1).and_then(|s| s.split(')').next())
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    Ok((shape, b[at + hl..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()))
}

/// (largest difference, relative error |got - want| / |want|, cosine)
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
    (mx, (e2 / w2.max(1e-30)).sqrt(), dot / (w2.sqrt() * g2.sqrt()).max(1e-30))
}

/// SI-SDR (dB) of `got` against the reference `want`: the scale-invariant signal-to-distortion ratio
pub fn si_sdr(got: &[f32], want: &[f32]) -> f64 {
    let (mut gw, mut ww) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        gw += *g as f64 * *w as f64;
        ww += *w as f64 * *w as f64;
    }
    let alpha = gw / ww.max(1e-30);
    let (mut t2, mut n2) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let t = alpha * *w as f64;
        t2 += t * t;
        n2 += (*g as f64 - t) * (*g as f64 - t);
    }
    10.0 * (t2 / n2.max(1e-30)).log10()
}

fn line(name: &str, stage: &str, got: &[f32], want: &[f32], worst: &mut f64, log: &mut dyn FnMut(String)) {
    let (mx, rel, cos) = compare(got, want);
    *worst = worst.max(rel);
    log(format!("{name:14} {stage:10} max {mx:.3e}  relative {rel:.3e}  cosine {cos:.9}"));
}

/// [a, b, c] -> [b, a, c] (the reference's [bins, frames, k] to ours [frames, bins, k])
fn swap01(v: &[f32], a: usize, b: usize, c: usize) -> Vec<f32> {
    let mut o = vec![0f32; v.len()];
    for i in 0..a {
        for j in 0..b {
            o[(j * a + i) * c..(j * a + i + 1) * c].copy_from_slice(&v[(i * b + j) * c..(i * b + j + 1) * c]);
        }
    }
    o
}

/// The clip folders of a dump directory
fn clips(dir: &Path) -> Vec<PathBuf> {
    if dir.join("input.npy").is_file() {
        return vec![dir.to_path_buf()];
    }
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.join("input.npy").is_file()).collect();
    v.sort();
    v
}

/// Runs the stages over every clip of `dir`; the worst relative error of the intermediate stages
pub fn run(e: &VoiceIsolator, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let c = e.model.cfg.clone();
    let mut worst = 0f64;
    let window = dsp::hann(c.n_fft);
    let bins = c.bins();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    // the stages in the precision the requests run in (NS_VI_PRECISION; default bf16x2 where the silo runs it, else float32)
    let precision = std::env::var("NS_VI_PRECISION").unwrap_or_default();
    e.model.set_precision(precision.trim())?;
    log(format!("precision {}", if precision.trim().is_empty() { "default (bf16x2 with the silo, else fp32)" } else { precision.trim() }));
    for clip in clips(dir) {
        let name = clip.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let (_, input) = read_npy(&clip.join("input.npy"))?;
        let rate: u32 = std::fs::read_to_string(clip.join("rate.txt")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(c.rate);
        let (_, a48) = read_npy(&clip.join("input48.npy"))?;
        let meta = std::fs::read_to_string(clip.join("meta.json")).unwrap_or_default();
        let streaming = meta.contains("\"streaming\"");
        let la_frames = meta.split("\"lookahead\": ").nth(1).and_then(|s| s.split([',', '}']).next()).and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(0);
        if stages.contains(&"prep") {
            let ours = dsp::resample(&input, rate, c.rate, threads);
            line(&name, "prep", &ours, &a48, &mut worst, log);
        }
        let spec_path = clip.join("spec.npy");
        if !streaming && spec_path.is_file() {
            let (shape, spec_ref) = read_npy(&spec_path)?;
            let frames = shape[1];
            let spec_ref = swap01(&spec_ref, bins, frames, 2);
            let (chunk, _) = c.chunk_samples(c.chunk_seconds, c.overlap_seconds);
            let x = &a48[..a48.len().min(chunk)];
            if stages.contains(&"stft") {
                let pad = if x.len() > c.n_fft / 2 { Pad::Reflect } else { Pad::Zero };
                let ours = dsp::stft(x, 0, frames, c.n_fft, c.hop, &window, pad, threads);
                line(&name, "stft", &ours, &spec_ref, &mut worst, log);
            }
            if stages.contains(&"blocks") || stages.contains(&"raw") || stages.contains(&"chunk") {
                let mut taps = Vec::new();
                let t0 = Instant::now();
                let raw = e.model.forward(&spec_ref, 1, frames, 0, None, None, Some(&mut taps))?;
                log(format!("{name:14} forward of {frames} frames (with taps) {:.3} s", t0.elapsed().as_secs_f64()));
                if stages.contains(&"blocks") {
                    for (i, t) in taps.iter().enumerate() {
                        let file = if i == 0 { "enc.npy".to_string() } else { format!("block{}.npy", i - 1) };
                        let (_, want) = read_npy(&clip.join(&file))?;
                        line(&name, file.trim_end_matches(".npy"), t, &want, &mut worst, log);
                    }
                }
                if stages.contains(&"raw") {
                    let (_, want) = read_npy(&clip.join("raw.npy"))?;
                    line(&name, "raw", &raw, &swap01(&want, bins, frames, 4), &mut worst, log);
                }
                if stages.contains(&"chunk") {
                    let (_, want) = read_npy(&clip.join("out.npy"))?;
                    let delta = dsp::istft(&dsp::correction(&raw, &spec_ref, c.bound), frames, c.n_fft, c.hop, &window, x.len(), threads);
                    let ours: Vec<f32> = x.iter().zip(&delta).map(|(a, d)| a + d).collect();
                    line(&name, "chunk", &ours, &want, &mut worst, log);
                    log(format!("{name:14} chunk      SI-SDR {:.1} dB", si_sdr(&ours, &want)));
                }
            }
        }
        if streaming && stages.contains(&"raw") {
            let (_, want) = read_npy(&clip.join("raw.npy"))?;
            let la = e.lookahead(Some((la_frames * c.hop * 1000 / c.rate as usize) as u32))?;
            let req = IsolateRequest::default();
            let (_, raw) = e.stream(&a48, la, &req, &mut |_| Ok(()), Instant::now())?;
            line(&name, "raw", &raw, &want, &mut worst, log);
        }
        if stages.contains(&"voice") {
            let (_, want) = read_npy(&clip.join("voice.npy"))?;
            let ms = streaming.then_some((la_frames * c.hop * 1000 / c.rate as usize) as u32);
            let req = IsolateRequest { samples: input.clone(), rate, lookahead_ms: ms, ..Default::default() };
            let t0 = Instant::now();
            let out = e.isolate(&req, &mut |_| Ok(()))?;
            let took = t0.elapsed().as_secs_f64();
            let (mx, rel, _) = compare(&out.voice.samples, &want);
            let secs = input.len() as f64 / rate as f64;
            log(format!("{name:14} voice      max {mx:.3e}  relative {rel:.3e}  SI-SDR {:.1} dB  ({secs:.1} s of audio in {took:.2} s)",
                        si_sdr(&out.voice.samples, &want)));
            let bg_want: Vec<f32> = input.iter().zip(&want).map(|(x, v)| x - v).collect();
            let (bmx, _, _) = compare(&out.background.samples, &bg_want);
            log(format!("{name:14} background max {bmx:.3e}  SI-SDR {:.1} dB", si_sdr(&out.background.samples, &bg_want)));
        }
    }
    Ok(worst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn si_sdr_ignores_scale_and_sees_noise() {
        let want: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.1).sin()).collect();
        let half: Vec<f32> = want.iter().map(|x| x * 0.5).collect();
        assert!(si_sdr(&half, &want) > 100.0);
        let noisy: Vec<f32> = want.iter().enumerate().map(|(i, x)| x + if i % 2 == 0 { 0.01 } else { -0.01 }).collect();
        let s = si_sdr(&noisy, &want);
        assert!((s - 37.0).abs() < 1.0, "{s}");
    }

    #[test]
    fn swap01_moves_the_first_two_axes() {
        let v: Vec<f32> = (0..12).map(|x| x as f32).collect();
        // [2, 3, 2] -> [3, 2, 2]
        assert_eq!(swap01(&v, 2, 3, 2), vec![0.0, 1.0, 6.0, 7.0, 2.0, 3.0, 8.0, 9.0, 4.0, 5.0, 10.0, 11.0]);
    }
}
