//! Stage by stage against the reference (reference/gepard/ref.py: gepard_inference and NeMo's codec modules in float32 on
//! the CPU, on the same files), each from the reference's own input.
//!
//! ```text
//!   ids      request.json's text                     -> ids.npy (identical)
//!   codes    wav22k.npy (a cloned recording's dump)  -> enc.npy, codes.npy
//!   prefix   codes.npy                               -> prefix.npy
//!   prefill  prefix.npy + ids.npy                    -> prefill.npy
//!   frames   frames.npy fed back (teacher-forced)    -> hid.npy, logits.npy, stop.npy; the greedy codes against the reference's
//!   codec    frames.npy                              -> speech.npy
//! ```

use std::path::Path;
use std::time::Instant;

use nextsycl_audio::{Error, Result};

use crate::lm::{CHANNELS, HIDDEN, LOGITS};
use crate::{Gepard, Sampling, Trace};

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
        log(format!("{what:<28} sizes differ: {} here, {} in the reference", got.len(), want.len()));
        *worst = f64::INFINITY;
        return;
    }
    let (rel, mx, cos) = compare(got, want);
    log(format!("{what:<28} rel {rel:.2e}  max {mx:.2e}  cos {cos:.6}"));
    *worst = worst.max(rel);
}

fn codes_of(v: &[f64]) -> Vec<u8> {
    v.iter().map(|x| *x as u8).collect()
}

pub fn run(e: &Gepard, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let f32s = |n: &str| -> Result<Vec<f32>> { Ok(read_npy(&dir.join(n))?.1.into_iter().map(|x| x as f32).collect()) };
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).map_err(|e| Error(e.to_string()))?).map_err(|e| Error(e.to_string()))?;
    let text = r["text"].as_str().unwrap_or("");
    let want_ids: Vec<u32> = read_npy(&dir.join("ids.npy"))?.1.into_iter().map(|x| x as u32).collect();
    if stages.contains(&"ids") {
        let ids = e.ids(text);
        let same = ids == want_ids;
        log(format!("{:<28} {} ({} ids{})", "ids", if same { "identical" } else { "DIFFER" }, want_ids.len(),
                    if same { String::new() } else { format!("; here {ids:?}") }));
        if !same {
            worst = f64::INFINITY;
        }
    }
    if stages.contains(&"codes") && dir.join("wav22k.npy").exists() {
        let t = Instant::now();
        let enc = e.codec.encode(&e.ops, &f32s("wav22k.npy")?)?;
        let took = t.elapsed().as_secs_f64();
        report(log, &mut worst, "codec encoder", &enc, &f32s("enc.npy")?);
        let codes = crate::codec::quantize(&enc);
        let want = codes_of(&read_npy(&dir.join("codes.npy"))?.1);
        let diff = codes.iter().zip(&want).filter(|(a, b)| a != b).count();
        log(format!("{:<28} {diff} of {} differ ({:.2} s of audio encoded in {took:.3} s)", "codes (FSQ)", want.len(), want.len() as f64 / 32.0 / crate::FPS as f64));
    }
    if stages.contains(&"prefix") && dir.join("prefix.npy").exists() {
        let codes = codes_of(&read_npy(&dir.join("codes.npy"))?.1);
        let p = e.compressor.prefix(&e.ops, &e.nsd, &codes)?;
        report(log, &mut worst, "prefix (compressor)", &p, &f32s("prefix.npy")?);
    }
    let prefix = if dir.join("prefix.npy").exists() { Some(f32s("prefix.npy")?) } else { None };
    if stages.contains(&"prefill") {
        let mut rows = prefix.clone().unwrap_or_default();
        for t in &want_ids {
            rows.extend(e.weights.rows_f32("model.embed_tokens.weight", *t as usize, *t as usize + 1)?);
        }
        let n = rows.len() / HIDDEN;
        let mut s = e.lm.session(&e.ops, n, n + 1)?;
        e.lm.prefill(&e.ops, &e.nsd, &mut s, &rows)?;
        e.ops.gpu.sync()?;
        let out = s.out.to_f32()?;
        let want = f32s("prefill.npy")?;
        report(log, &mut worst, &format!("prefill ({n} rows)"), &out[..n * HIDDEN], &want);
        report(log, &mut worst, "prefill, last row", &out[(n - 1) * HIDDEN..n * HIDDEN], &want[(n - 1) * HIDDEN..]);
    }
    if stages.contains(&"frames") {
        let fr = codes_of(&read_npy(&dir.join("frames.npy"))?.1);
        let teacher: Vec<[u8; CHANNELS]> = fr.chunks_exact(CHANNELS).map(|c| c.try_into().expect("32 codes")).collect();
        let mut tr = Trace::default();
        let t = Instant::now();
        let s = Sampling { temperature: 0.0, ..Sampling::default() };
        let got = e.frames(prefix.as_deref(), &want_ids, &s, &mut crate::Rng::new(0), t, &mut |_| Ok(()), &mut |_| Ok(()), Some(&teacher), Some(&mut tr))?;
        let took = t.elapsed().as_secs_f64();
        let hid: Vec<f32> = tr.rows.concat();
        let lg: Vec<f32> = tr.logits.iter().flat_map(|l| l.iter().copied()).collect();
        let want_hid = f32s("hid.npy")?;
        let want_lg = f32s("logits.npy")?;
        let rows = (hid.len() / HIDDEN).min(want_hid.len() / HIDDEN);
        report(log, &mut worst, &format!("rows drawn from ({rows})"), &hid[..rows * HIDDEN], &want_hid[..rows * HIDDEN]);
        let heads: Vec<f32> = lg.chunks_exact(LOGITS).take(rows).flat_map(|l| l[..LOGITS - 1].iter().copied()).collect();
        let want_heads: Vec<f32> = want_lg.chunks_exact(LOGITS - 1).take(rows).flat_map(|l| l.iter().copied()).collect();
        report(log, &mut worst, "codebook logits", &heads, &want_heads);
        let stops: Vec<f32> = lg.chunks_exact(LOGITS).take(rows).map(|l| l[LOGITS - 1]).collect();
        report(log, &mut worst, "stop logits", &stops, &f32s("stop.npy")?[..rows]);
        // the likeliest code of each head at each step against the reference's: how often they agree
        let (mut agree, mut all) = (0, 0);
        for (l, w) in lg.chunks_exact(LOGITS).zip(want_lg.chunks_exact(LOGITS - 1)) {
            let mut o = 0;
            for c in 0..CHANNELS {
                let v = crate::lm::level(c);
                let am = |x: &[f32]| x.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0;
                agree += (am(&l[o..o + v]) == am(&w[o..o + v])) as usize;
                all += 1;
                o += v;
            }
        }
        log(format!("{:<28} {agree} of {all} heads' likeliest codes agree; {} frames fed back in {took:.2} s ({:.1} frames a second)", "argmax", got.len(),
                    got.len() as f64 / took));
    }
    if stages.contains(&"codec") {
        let fr = codes_of(&read_npy(&dir.join("frames.npy"))?.1);
        let frames: Vec<[u8; CHANNELS]> = fr.chunks_exact(CHANNELS).map(|c| c.try_into().expect("32 codes")).collect();
        let whole = e.codec.decode_whole(&e.ops, &frames)?;
        report(log, &mut worst, "codec decoder, one pass", &whole, &f32s("speech.npy")?);
        // the windows' primitives made first (as the engine does at load), then timed
        e.codec.warm(&e.ops)?;
        let t = Instant::now();
        let wav = e.codec.decode(&e.ops, &frames)?;
        let took = t.elapsed().as_secs_f64();
        report(log, &mut worst, &format!("codec decoder, windows {:?} ({:.2} s)", e.codec.windows(), wav.len() as f64 / crate::codec::RATE as f64), &wav, &f32s("speech.npy")?);
        log(format!("{:<28} {took:.3} s", "decode time"));
    }
    if stages.contains(&"speed") {
        // the request's text in a preset voice (the dump's, else the default), three runs: the first pays the kernels'
        // first use; then generation (tg: frames a second) and the decoder apart, and the whole against the sound's length
        let voice = r["voice"].as_str().filter(|v| !v.is_empty()).unwrap_or(crate::voices::DEFAULT).to_string();
        let req = nextsycl_audio::AudioRequest { prompt: text.to_string(), voice: Some(voice), seed: 1, ..Default::default() };
        for run in 1..=3 {
            let t0 = Instant::now();
            // the prompt's end (its prefill done) and the last frame's time, each utterance's span summed
            let (mut start, mut gen, mut frames) = (0f64, 0f64, 0u32);
            let a = nextsycl_audio::AudioEngine::generate(e, &req, &mut |s| {
                match (s.phase, s.at) {
                    ("prompt", 1) => start = s.seconds,
                    ("tokens", n) => {
                        gen += s.seconds - start;
                        start = s.seconds;
                        frames += n.min(1);
                    }
                    _ => {}
                }
                Ok(())
            })?;
            let all = t0.elapsed().as_secs_f64();
            let secs = a.samples.len() as f64 / a.rate as f64;
            log(format!("{:<28} {secs:.2} s of speech in {all:.3} s ({:.1}x real time); generation {frames} frames in {gen:.3} s ({:.1} frames a second, tg; real time 21.5); prompt + decode {:.3} s",
                        format!("speed, run {run}"), secs / all, frames as f64 / gen.max(1e-9), all - gen));
        }
        let used = e.ops.gpu.memory().ok().and_then(|(t, f)| f.map(|f| t.saturating_sub(f))).unwrap_or(0);
        let rss = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:"))
            .and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok()))).unwrap_or(0.0);
        log(format!("{:<28} {:.2} GiB in use on the card after the runs; the process {:.2} GiB resident", "memory", used as f64 / (1u64 << 30) as f64,
                    rss / (1u64 << 20) as f64));
    }
    Ok(worst)
}
