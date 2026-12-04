//! Stage by stage against the reference (reference/qwen3tts/ref.py: qwen-tts' own code in float32 on the same files),
//! each stage from the reference's own input so a difference shows where it is born.
//!
//! ```text
//!   prompt  the request (request.json)  -> prefill.npy (the talker's input rows), logits0.npy (the first frame's)
//!   frames  greedy, from the prompt     -> codes.npy [T, 16] (a --greedy dump): how many frames agree
//!   codec   codes.npy                   -> speech.npy / speech.wav (24 kHz)
//! ```

use std::path::Path;
use std::time::Instant;

use nextsycl_audio::{Error, Result};

use crate::prompt::{Spec, Voice};
use crate::sample::Draw;
use crate::Qwen3Tts;

/// A little-endian .npy of float32, int32 or int64: (shape, values as f64)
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
        return Err(Error(format!("{}: {head} (float32, int32 or int64 expected)", path.display())));
    };
    if fortran {
        // column-major: back to rows (2-D; anything else is not expected)
        let [r, c] = shape[..] else { return Err(Error(format!("{}: a Fortran-order array of {} dimensions", path.display(), shape.len()))) };
        return Ok((shape, (0..r * c).map(|i| v[(i % c) * r + i / c]).collect()));
    }
    Ok((shape, v))
}

/// A 16-bit or float WAV's mono samples (the first channel)
pub fn read_wav(path: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    nextsycl_audio::decode_wav(&b).map(|(s, _)| s).map_err(|e| Error(format!("{}: {e}", path.display())))
}

/// (relative RMS error, max abs error, cosine)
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

/// The dump's request (request.json: mode, text, speaker, language, instruct), as ref.py writes it
pub fn spec_of(dir: &Path) -> Result<Spec> {
    let p = dir.join("request.json");
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?)
        .map_err(|e| Error(format!("{}: {e}", p.display())))?;
    let s = |k: &str| r[k].as_str().filter(|v| !v.is_empty()).map(str::to_string);
    let voice = match r["mode"].as_str() {
        Some("custom") => Voice::Speaker(s("speaker").ok_or_else(|| Error("request.json: no speaker".into()))?),
        Some("design") => Voice::Described,
        Some("clone") => {
            let (_, v) = read_npy(&dir.join("spk.npy"))?;
            let spk: Vec<f32> = v.iter().map(|x| *x as f32).collect();
            match s("ref_text").filter(|_| r["xvec"] != true) {
                Some(text) => {
                    let (shape, c) = read_npy(&dir.join("ref_codes.npy"))?;
                    let codes = c.chunks(shape.get(1).copied().unwrap_or(16)).map(|f| f.iter().map(|x| *x as i32).collect()).collect();
                    Voice::InContext { spk, text, codes }
                }
                None => Voice::XVector(spk),
            }
        }
        m => return Err(Error(format!("request.json: mode {m:?}"))),
    };
    let streaming = r["non_streaming_mode"].as_bool().map(|n| !n).unwrap_or(matches!(voice, Voice::XVector(_) | Voice::InContext { .. }));
    Ok(Spec { text: s("text").unwrap_or_default(), language: s("language"), instruct: s("instruct"), voice, streaming })
}

/// `check --stages bench`: the dump's request (its mode, voice and recording) said as a user's request - the dump's own
/// sentence, then a ~30 s text (NS_Q3T_BENCH_LONG) - three times each, sampled (seed 1): the first sound's time
/// (streamed), the prompt's, the frames' (tg) and the whole call's
fn bench(e: &Qwen3Tts, dir: &Path, log: &mut dyn FnMut(String)) -> Result<()> {
    use nextsycl_audio::{AudioEngine, AudioRequest, Reference};
    let r: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).map_err(|x| Error(x.to_string()))?)
        .map_err(|x| Error(x.to_string()))?;
    let s = |k: &str| r[k].as_str().filter(|v| !v.is_empty()).map(str::to_string);
    let mode = s("mode").unwrap_or_default();
    let reference = if mode == "clone" {
        let (samples, rate) = nextsycl_audio::decode_wav(&std::fs::read(dir.join("ref.wav")).map_err(|x| Error(x.to_string()))?).map_err(Error)?;
        Some(Reference { samples, rate, text: s("ref_text").filter(|_| r["xvec"] != true), words: Vec::new() })
    } else {
        None
    };
    const LONG: &str = "The old lighthouse keeper climbed the spiral stairs every evening, just as his father had done before him, and his grandfather \
        before that. From the lamp room he could see the whole harbour, the fishing boats turning home, the gulls wheeling over the breakwater, \
        and far out beyond the rocks the grey line where the sea met the sky. Tonight the wind was rising, and he knew from the colour of the \
        clouds that the storm would come before midnight.";
    let long = std::env::var("NS_Q3T_BENCH_LONG").unwrap_or_else(|_| LONG.to_string());
    let texts = [("short", s("text").unwrap_or_default()), ("long", long)];
    // one request: streamed (the first sound's time, the codec decoding as the frames come) or plain (the whole clip's codec at the end)
    let prev: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(Vec::new());
    let one = |log: &mut dyn FnMut(String), name: &str, text: &str, streamed: bool| -> Result<()> {
        let req = AudioRequest {
            prompt: text.to_string(), seed: 1, voice: s("speaker"), language: s("language"), instructions: s("instruct"), reference: reference.clone(),
            extra: if std::env::var("NS_Q3T_BENCH_GREEDY").is_ok_and(|v| v == "1") { [("greedy".to_string(), "1".to_string())].into() } else { Default::default() },
            ..Default::default()
        };
        let t0 = Instant::now();
        let mut first = f64::NAN;
        let fnv = |h: u64, v: &[f32]| v.iter().fold(h, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3));
        let mut piece_hash = 0xcbf29ce484222325u64;
        let (mut prompt, mut frames, mut tg_end) = (f64::NAN, 0u32, 0f64);
        let mut progress = |st: nextsycl_audio::Step| -> Result<()> {
            match st.phase {
                "prompt" if st.at == 1 => prompt = st.seconds,
                "tokens" => {
                    frames = st.at;
                    tg_end = st.seconds;
                }
                _ => {}
            }
            Ok(())
        };
        let a = if streamed {
            e.generate_streamed(&req, &mut progress, &mut |p| {
                if first.is_nan() {
                    first = t0.elapsed().as_secs_f64();
                }
                piece_hash = fnv(piece_hash, p);
                Ok(())
            })?
        } else {
            e.generate(&req, &mut progress)?
        };
        let whole = t0.elapsed().as_secs_f64();
        // (greedy: the same frames each time) the largest difference to the request before's samples
        let dprev = {
            let mut p = prev.borrow_mut();
            let d = if p.len() == a.samples.len() { p.iter().zip(&a.samples).fold(0f32, |m, (x, y)| m.max((x - y).abs())) } else { f32::NAN };
            *p = a.samples.clone();
            d
        };
        let tg = if frames > 0 && tg_end > prompt { frames as f64 / (tg_end - prompt) } else { 0.0 };
        log(format!("bench {mode:<7} {name:<14} {}: {:.1} s of speech; first sound {first:.3} s; pp {prompt:.3} s ({} chars); tg {frames} frames, {tg:.1} frames/s; whole {whole:.3} s; samples {:016x}{}; max diff to the request before {dprev:.1e}",
                    if streamed { "streamed" } else { "plain   " }, a.seconds(), text.len(), fnv(0xcbf29ce484222325, &a.samples),
                    if streamed { format!(" (pieces {piece_hash:016x})") } else { String::new() }));
        Ok(())
    };
    for (name, text) in &texts {
        for rep in 0..3 {
            one(log, &format!("{name} #{rep}"), text, true)?;
        }
        for rep in 0..2 {
            one(log, &format!("{name} #{rep}"), text, false)?;
        }
    }
    // the codec's decoder per chunk length (the lengths streaming and the end of a clip decode)
    for n in [50usize, 100, 175, 250, 325] {
        let codes: Vec<Vec<i32>> = (0..n).map(|i| (0..16).map(|g| ((i * 31 + g * 7) % 2048) as i32).collect()).collect();
        let t = Instant::now();
        e.codec.decode_bucketed(&e.nsd, &codes)?;
        let (first, t2) = (t.elapsed().as_secs_f64(), Instant::now());
        e.codec.decode_bucketed(&e.nsd, &codes)?;
        log(format!("bench codec {n:>4} frames: first {:.0} ms, again {:.0} ms", first * 1e3, t2.elapsed().as_secs_f64() * 1e3));
    }
    // a recording's speaker embedding and codes, for recordings of new lengths (a Base checkpoint)
    if let (Some(rf), Some(sp), Some(enc)) = (&reference, &e.speaker, &e.encoder) {
        for secs in [3.0f32, 5.0, 7.0, 9.0, 9.0] {
            let cut = ((secs * rf.rate as f32) as usize).min(rf.samples.len());
            let wav = crate::speaker::resample(&rf.samples[..cut], rf.rate);
            let t = Instant::now();
            sp.embed(&wav)?;
            let te = t.elapsed().as_secs_f64();
            let t = Instant::now();
            enc.encode(&e.nsd, &wav)?;
            log(format!("bench recording {secs:.0} s: speaker embedding {:.0} ms, codec encoder {:.0} ms", te * 1e3, t.elapsed().as_secs_f64() * 1e3));
        }
    }
    // new prompt lengths one after another (each a shape the prefill has not seen): is a first-time length slower?
    let long = &texts[1].1;
    for n in [40usize, 75, 120, 170, 230, 290, 340] {
        let cut = long.char_indices().take_while(|(i, _)| *i < n).last().map_or(0, |(i, _)| i);
        let text = format!("{}.", long[..cut].trim_end());
        one(log, &format!("len {n}"), &text, true)?;
    }
    Ok(())
}

pub fn run(e: &Qwen3Tts, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    if stages.contains(&"kernels") {
        crate::device::bench(&e.talker, &e.ops, log)?;
    }
    if stages.contains(&"bench") {
        bench(e, dir, log)?;
    }
    let want = |n: &str| -> Result<Vec<f32>> { Ok(read_npy(&dir.join(n))?.1.into_iter().map(|x| x as f32).collect()) };
    let t0 = Instant::now();
    let codes_ref: Option<Vec<Vec<i32>>> = match read_npy(&dir.join("codes.npy")) {
        Ok((shape, v)) => Some(v.chunks(shape.get(1).copied().unwrap_or(16)).map(|r| r.iter().map(|x| *x as i32).collect()).collect()),
        Err(_) => None,
    };
    if stages.contains(&"prompt") || stages.contains(&"frames") {
        let spec = spec_of(dir)?;
        if let Voice::XVector(x) | Voice::InContext { spk: x, .. } = &spec.voice {
            // the recording's embedding here too, against the reference's
            if let (Some(sp), Ok(wav)) = (&e.speaker, read_wav(&dir.join("ref.wav"))) {
                let w24 = crate::speaker::resample(&wav, crate::speaker::RATE);
                let t = Instant::now();
                let got = sp.embed(&w24)?;
                let cold = t.elapsed().as_secs_f64();
                let t = Instant::now();
                let _ = sp.embed(&w24)?;
                log(format!("speaker encoder ({}): {cold:.3} s the first time, {:.3} s the second", if sp.on_gpu() { "on the card" } else { "on the host" }, t.elapsed().as_secs_f64()));
                report(log, &mut worst, "speaker embedding", &got, x);
                if sp.on_gpu() {
                    let t = Instant::now();
                    let host = sp.embed_host(&w24)?;
                    log(format!("speaker encoder (host reference path): {:.3} s", t.elapsed().as_secs_f64()));
                    report(log, &mut worst, "speaker embedding (card vs host)", &got, &host);
                }
            }
        }
        if let (Voice::InContext { codes, .. }, Some(enc), Ok(wav)) = (&spec.voice, &e.encoder, read_wav(&dir.join("ref.wav"))) {
            // and its codes (the codec's encoder), frame by frame and codebook by codebook
            let got = enc.encode(&e.nsd, &wav)?;
            let same: usize = got.iter().zip(codes).map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count()).sum();
            let firsts = got.iter().zip(codes).filter(|(a, b)| a[0] == b[0]).count();
            log(format!("{:<24} {} frames here, {} in the reference; {same} of {} codes agree, {firsts} first codes", "recording's codes",
                        got.len(), codes.len(), codes.len() * 16));
        }
        let mut d = e.drawing(&Default::default())?;
        d.talker = Draw::GREEDY;
        d.predictor = Draw::GREEDY;
        d.repetition_penalty = 1.0;
        // an in-context clone's dump: the recording's codes ahead of the generated ones (what the codec decoded)
        let lead = match &spec.voice {
            Voice::InContext { codes, .. } if codes_ref.as_ref().is_some_and(|r| r.starts_with(codes)) => codes.len(),
            _ => 0,
        };
        let codes_ref = codes_ref.as_ref().map(|r| r[lead..].to_vec());
        let max = codes_ref.as_ref().map_or(200, |c| c.len() + 8);
        let mut keep = Vec::new();
        let greedy = stages.contains(&"frames");
        let got = e.frames(&spec, &d, if greedy { max } else { 1 }, 0, t0, &mut |_| Ok(()), None, Some(&mut keep), None)?;
        report(log, &mut worst, "prompt rows", &keep[0], &want("prefill.npy")?);
        report(log, &mut worst, "first logits", &keep[1], &want("logits0.npy")?);
        if greedy {
            if let Some(r) = &codes_ref {
                let first = got.iter().zip(r).position(|(a, b)| a != b);
                let same = got.iter().zip(r).filter(|(a, b)| a == b).count();
                let firsts = got.iter().zip(r).filter(|(a, b)| a[0] == b[0]).count();
                log(format!("{:<24} {} here, {} in the reference; {same} identical, {firsts} first codes agree; first difference at {}", "frames (greedy)",
                            got.len(), r.len(), first.map_or("none".into(), |f| f.to_string())));
                // the reference's frames forced: where the model here would have chosen otherwise, each frame on its own
                let mut k2 = Vec::new();
                e.frames(&spec, &d, r.len() + 1, 0, t0, &mut |_| Ok(()), Some(r), Some(&mut k2), None)?;
                let m = &k2[2];
                log(format!("{:<24} first codes {} of {} frames differ, the other codes {} of {}", "frames (forced)", m[0], r.len(), m[1],
                            r.len() * 15));
            }
        }
    }
    if stages.contains(&"codec") {
        let codes = codes_ref.ok_or_else(|| Error(format!("{}: no codes.npy", dir.display())))?;
        let t = Instant::now();
        let mut got = e.codec.decode_bucketed(&e.nsd, &codes)?;
        let first = t.elapsed().as_secs_f64();
        // again: the time with the decoder's primitives made (a server's every request after its first)
        let t2 = Instant::now();
        e.codec.decode_bucketed(&e.nsd, &codes)?;
        let again = t2.elapsed().as_secs_f64();
        // an in-context clone's: the recording's share cut off, as the reference does
        if let Ok(Voice::InContext { codes: rc, .. }) = spec_of(dir).map(|s| s.voice) {
            if codes.starts_with(&rc) {
                let cut = (rc.len() as f64 / codes.len() as f64 * got.len() as f64) as usize;
                got.drain(..cut);
            }
        }
        log(format!("codec: {} frames to {:.2} s in {first:.2} s (again {again:.2} s)", codes.len(), got.len() as f64 / crate::codec::RATE as f64));
        let wav = match read_npy(&dir.join("speech.npy")) {
            Ok((_, v)) => v.into_iter().map(|x| x as f32).collect(),
            Err(_) => read_wav(&dir.join("speech.wav"))?,
        };
        report(log, &mut worst, "speech", &got, &wav);
    }
    Ok(worst)
}
