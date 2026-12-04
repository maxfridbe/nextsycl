//! Libra stage by stage against the reference (reference/libratts/ref.py: libra_tts' own code, float32 on the CPU, the
//! same files), each stage from the reference's own input so a difference shows where it is born.
//!
//! ```text
//!   front   request.json            -> utterances.json (the utterances and their token ids), prompt.json (both channels)
//!   prompt  prompt.json             -> prefill.npy (the talker's input rows), hidden0.npy, logits0.npy
//!   frames  the request's draws     -> codes.npy [T, 16] (utterance 0): how many frames agree, run free; then forced
//!   codec   codes.npy               -> speech.npy (the reference's ONNX decoder)
//!   speed   the frames' rate on this card (frames a second, real-time factor), and the decode's
//! ```

use std::path::Path;
use std::time::Instant;

use nextsycl_audio::{Error, Result};

use super::draw::Sampling;
use super::{Libra, Voice};
use crate::check::{compare, read_npy};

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

fn json(p: &Path) -> Result<serde_json::Value> {
    serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| Error(format!("{}: {e}", p.display())))?).map_err(|e| Error(format!("{}: {e}", p.display())))
}

fn codes_of(p: &Path) -> Result<Vec<Vec<i32>>> {
    let (shape, v) = read_npy(p)?;
    Ok(v.chunks(shape.get(1).copied().unwrap_or(16).max(1)).map(|r| r.iter().map(|x| *x as i32).collect()).collect())
}

pub fn run(e: &Libra, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let want = |n: &str| -> Result<Vec<f32>> { Ok(read_npy(&dir.join(n))?.1.into_iter().map(|x| x as f32).collect()) };
    let r = json(&dir.join("request.json"))?;
    let s = |k: &str| r[k].as_str().map(str::to_string);
    let lang = s("lang").unwrap_or_else(|| "en".into());
    let sm = &r["sampling"];
    let f = |k: &str| sm[k].as_f64().unwrap_or(0.0) as f32;
    let smp = Sampling { temperature: f("temperature"), top_k: sm["top_k"].as_u64().unwrap_or(0) as usize, repetition_penalty: f("repetition_penalty"),
                         min_new_frames: sm["min_new_frames"].as_u64().unwrap_or(2) as usize, sub_temperature: f("sub_temperature"),
                         sub_top_k: sm["sub_top_k"].as_u64().unwrap_or(0) as usize };
    let style = e.conf.style_text(s("style").as_deref(), s("pace").as_deref())?;
    let voice = if r["voice_row"] == true {
        Voice::Row(want("voice_row.npy")?)
    } else {
        Voice::Builtin(e.conf.voice_id(&s("voice").unwrap_or_default())?)
    };
    // the front end: our utterances and ids against the reference's
    let u = json(&dir.join("utterances.json"))?;
    let theirs: Vec<String> = u["utterances"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)).collect();
    let cps = e.conf.languages.get(&lang).map_or(13.8, |l| l.chars_per_second);
    let ours = e.front.utterances(&s("text").unwrap_or_default(), &lang, cps);
    let same_u = ours == theirs;
    let ids_ref: Vec<Vec<u32>> = u["ids"].as_array().into_iter().flatten()
        .map(|a| a.as_array().into_iter().flatten().filter_map(|x| x.as_u64().map(|v| v as u32)).collect()).collect();
    let ids_ours: Vec<Vec<u32>> = theirs.iter().map(|t| e.ids(t, &lang)).collect();
    let same_ids = ids_ref == ids_ours;
    log(format!("{:<24} {} utterances here, {} in the reference: {}; token ids {}", "front end", ours.len(), theirs.len(),
                if same_u { "identical" } else { "DIFFER" }, if same_ids { "identical" } else { "DIFFER" }));
    if !same_u {
        for (a, b) in ours.iter().zip(&theirs).filter(|(a, b)| a != b).take(2) {
            log(format!("  here: {a}\n  ref:  {b}"));
        }
        worst = f64::INFINITY;
    }
    if !same_ids {
        if let (Some(a), Some(b)) = (ids_ours.first(), ids_ref.first()) {
            log(format!("  here {a:?}\n  ref  {b:?}"));
        }
        worst = f64::INFINITY;
    }
    let p = json(&dir.join("prompt.json"))?;
    let lay = e.layout_of(&lang, theirs.first().ok_or_else(|| Error("utterances.json: none".into()))?, style.as_deref())?;
    let ptext: Vec<u32> = p["text_ids"].as_array().into_iter().flatten().filter_map(|x| x.as_u64().map(|v| v as u32)).collect();
    let pmask: Vec<bool> = p["codec_mask"].as_array().into_iter().flatten().map(|x| x == true).collect();
    let pcodec: Vec<i64> = p["codec_ids"].as_array().into_iter().flatten().filter_map(|x| x.as_i64()).collect();
    let vid = match &voice {
        Voice::Builtin(v) => *v,
        Voice::Row(_) => e.conf.voice_id(&s("voice").unwrap_or_default())?,
    };
    let ours_c: Vec<Option<i64>> = lay.codec.iter().map(|c| c.map(|x| if x == super::VOICE_SLOT { vid as i64 } else { x as i64 })).collect();
    let theirs_c: Vec<Option<i64>> = pmask.iter().zip(&pcodec).map(|(m, c)| m.then_some(*c)).collect();
    let same_p = lay.text == ptext && ours_c == theirs_c;
    log(format!("{:<24} {} rows here, {} in the reference: {}", "prompt layout", lay.text.len(), ptext.len(), if same_p { "identical" } else { "DIFFER" }));
    if !same_p {
        worst = f64::INFINITY;
    }
    let seed = r["utterance_seed"].as_u64().unwrap_or(0) as u32;
    let cap = r["cap"].as_u64().unwrap_or(200) as usize;
    let codes_ref = codes_of(&dir.join("codes.npy")).ok();
    if stages.iter().any(|s| ["prompt", "frames", "speed"].contains(s)) {
        let ss = e.model.session(&e.ops, lay.text.len(), cap)?;
        let rows = e.rows(&ss, &lay, &voice)?;
        report(log, &mut worst, "prompt rows", &rows, &want("prefill.npy")?);
        let mut keep = Vec::new();
        let free = stages.contains(&"frames") || stages.contains(&"speed");
        let t = Instant::now();
        let got = e.frames(&rows, &ss, if free { cap } else { 1 }, seed, &smp, None, &mut [0, 0], Some(&mut keep), &mut |_| Ok(()))?;
        let secs = t.elapsed().as_secs_f64();
        report(log, &mut worst, "last hidden state", &keep[0], &want("hidden0.npy")?);
        report(log, &mut worst, "first logits", &keep[1], &want("logits0.npy")?);
        if free {
            if let Some(rc) = &codes_ref {
                let first = got.iter().zip(rc).position(|(a, b)| a != b);
                let same = got.iter().zip(rc).filter(|(a, b)| a == b).count();
                let firsts = got.iter().zip(rc).filter(|(a, b)| a[0] == b[0]).count();
                log(format!("{:<24} {} here, {} in the reference; {same} identical, {firsts} first codes agree; first difference at {}",
                            if smp.top_k == 1 { "frames (greedy)" } else { "frames (seeded draws)" }, got.len(), rc.len(),
                            first.map_or("none".into(), |f| f.to_string())));
                let ss2 = e.model.session(&e.ops, lay.text.len(), rc.len() + 1)?;
                let mut misses = [0usize; 2];
                e.frames(&rows, &ss2, rc.len() + 1, seed, &smp, Some(rc), &mut misses, None, &mut |_| Ok(()))?;
                log(format!("{:<24} the best first code differs in {} of {} frames, the other codes in {} of {}", "frames (forced)", misses[0], rc.len(),
                            misses[1], rc.len() * 15));
            }
            let audio_s = got.len() as f64 / super::FPS as f64;
            log(format!("{:<24} {} frames ({audio_s:.2} s of speech) in {secs:.2} s with the prefill: {:.1} frames/s, {:.1}x real time", "speed (frames)",
                        got.len(), got.len() as f64 / secs, audio_s / secs));
            if stages.contains(&"speed") && !got.is_empty() {
                let t = Instant::now();
                e.codec.decode_bucketed(&e.nsd, &got)?;
                let d = t.elapsed().as_secs_f64();
                log(format!("{:<24} {d:.2} s; frames + decode {:.2} s: real-time factor {:.3} ({:.1}x)", "speed (decode)", secs + d, (secs + d) / audio_s,
                            audio_s / (secs + d)));
                let (total, free) = e.ops.gpu.memory()?;
                log(format!("{:<24} {:.2} GiB of the card's {:.1} in use (this process and anything else on it)", "memory", (total - free.unwrap_or(total)) as f64
                            / (1u64 << 30) as f64, total as f64 / (1u64 << 30) as f64));
            }
        }
    }
    if stages.contains(&"codec") {
        let codes = codes_ref.ok_or_else(|| Error(format!("{}: no codes.npy", dir.display())))?;
        let got = e.codec.decode_bucketed(&e.nsd, &codes)?;
        let wav = want("speech.npy")?;
        report(log, &mut worst, "speech", &got, &wav);
    }
    Ok(worst)
}
