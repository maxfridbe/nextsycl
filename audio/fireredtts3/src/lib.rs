//! FireRedTTS3-Base on Intel Arc (SYCL): zero-shot voice cloning in 24 languages and 21 Chinese dialects. A recording and its
//! transcript are the prompt; the text goes on after it, in the recording's voice and style.
//!
//! ```text
//!   recording (24 kHz) -> redae.rs: latents, 25 a second, 64 wide        campp.rs: the speaker embedding (CAM++, 512)
//!   text.rs: language tag, sentences -> "<|English|><|sot|>{transcript}{text}<|eot|>" token ids
//!   -> model.rs: Qwen3 backbone over [speaker, text, the recording's patches]; a patch (4 latents, 0.16 s) at a time from a
//!      flow-matching head (10 steps, guidance 2); the stop head ends the sentence
//!   -> redae.rs: the recording's latents and the made ones decoded together (24 kHz), the recording's samples cut;
//!      sentences joined by a 50 ms cross-fade
//! ```
//!
//! The weights are the checkpoint's own files (`nextsycl models pull fireredtts3`): fireredtts3_base/model.safetensors
//! (float32: half on the GPU), redae/model.safetensors, campp/campplus_voxceleb.bin, text_tokenizer/tokenizer.json.
//! `check` compares the stages with the reference's dumps (reference/fireredtts3/ref.py: the package's own code on the same
//! files, float32 on the CPU).

mod campp;
pub mod check;
mod ffi;
mod lm;
pub mod model;
pub mod ops;
mod pth;
pub mod redae;
pub mod text;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, LoadOptions, ModelFiles, Result, Speech, Step};
use nextsycl_core::Gpu;
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_tok::Tokenizer;

use crate::campp::Campp;
use crate::model::{t_span, Fast, Mods, Model, FEAT, PATCH};
use crate::ops::{Kern, Ops, Shards};
use crate::redae::{Redae, HOP, SAMPLE_RATE};

pub const ARCH: &str = "fireredtts3";
pub const ROLES: &[&str] = &["model", "redae", "speaker", "tokenizer"];
/// patches a second (25 latents a second, 4 a patch)
pub const PPS: f32 = 6.25;
/// the most patches a sentence (the reference's `max_gen_steps`)
const MAX_PATCHES: usize = 400;
/// patches before the stop head may end a sentence
const MIN_PATCHES: usize = 6;
/// the tokenizer's own ids end at 151,668; the reference's added tokens follow
const FIRST_ADDED: u32 = 151_669;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "stop", env: "NS_FRT_STOP", value: "0.5", help: "the stop head's threshold: a sentence ends when its sigmoid reaches it (after 6 patches)", at: At::Request },
    EngineOption { name: "cross-fade-ms", env: "NS_FRT_FADE_MS", value: "50", help: "the cross-fade joining sentences", at: At::Request },
    EngineOption { name: "split", env: "NS_FRT_SPLIT", value: "0|1", help: "a paragraph split into sentences of 60-80 tokens, each its own generation (the default 1; 0: one generation)", at: At::Request },
];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "FireRedTTS3 Base (voice cloning in 24 languages and 21 Chinese dialects: a recording and its transcript)", roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(FireRedTts3::load(files, gpu, o, log)?))
}

/// Floats as their bytes
pub fn talker_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

pub struct FireRedTts3 {
    pub ops: Ops,
    pub nsd: Nsd,
    pub tok: Tokenizer,
    pub model: Model,
    pub redae: Redae,
    speaker: Campp,
    pub weights: Shards,
    loaded: Instant,
    load_s: f64,
    /// the silo's kernels (None: no silo, NS_SILO=0, or NS_FRT_FAST=0: the shared kernels, a step at a time)
    pub(crate) kern: Option<Kern>,
    /// the silo's path's buffers and graphs, kept between requests
    fast: Mutex<Option<Fast>>,
    /// the flow head's modulations of the last request's steps (the graphs point into them)
    mods: Mutex<Option<(Vec<f32>, Arc<Mods>)>>,
    /// the last recordings' prompts (their latents and speaker), by a hash of the samples: a voice used again skips them
    prompts: Mutex<Vec<(u64, Arc<Prompt>)>>,
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// Mono samples at `rate` to `to` (a windowed-sinc resampler: Hann, 32 zero crossings, cut at the lower Nyquist). The
/// output samples' positions repeat every `to / gcd` samples (a whole number of input samples later), so each phase's
/// weights are made once.
pub fn resample(x: &[f32], rate: u32, to: u32) -> Vec<f32> {
    if rate == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = to as f64 / rate as f64;
    let cut = ratio.min(1.0);
    let zc = 32.0;
    let half = (zc / cut).ceil() as isize;
    let n = (x.len() as f64 * ratio).round() as usize;
    let g = {
        let (mut a, mut b) = (rate as u64, to as u64);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (period, step) = ((to as u64 / g) as usize, (rate as u64 / g) as isize);
    // phase p: the sample's position p * rate / to (input samples) from its group's first; taps c0 - half ..= c0 + half
    let tables: Vec<(isize, Vec<f64>)> = (0..period.min(n.max(1))).map(|p| {
        let center = p as f64 * rate as f64 / to as f64;
        let c0 = (p as u64 * rate as u64 / to as u64) as isize;
        let w = (c0 - half..=c0 + half).map(|j| {
            let d = (j as f64 - center) * cut;
            if d.abs() >= zc {
                return 0.0;
            }
            let sinc = if d == 0.0 { 1.0 } else { (std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d) };
            sinc * (0.5 + 0.5 * (std::f64::consts::PI * d / zc).cos()) * cut
        }).collect();
        (c0 - half, w)
    }).collect();
    (0..n).map(|i| {
        let (q, p) = (i / period, i % period);
        let (first, w) = &tables[p];
        let base = q as isize * step + first;
        let mut s = 0.0;
        for (t, wt) in w.iter().enumerate() {
            let j = base + t as isize;
            if j >= 0 && (j as usize) < x.len() {
                s += x[j as usize] as f64 * wt;
            }
        }
        s as f32
    }).collect()
}

/// splitmix64 and Box-Muller: the flow's noise from a seed
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x6672_7473_3300_0000)
    }

    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f32 {
        let (u, v) = (self.uniform().max(1e-300), self.uniform());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
}

/// The recording as the model takes it
pub struct Prompt {
    /// the recording at 24 kHz, padded ahead to whole patches (3,840 samples)
    pub wav: Vec<f32>,
    /// its latents [n * 4, 64]
    pub latents: Vec<f32>,
    /// the speaker embedding [512]
    pub speaker: Vec<f32>,
}

impl FireRedTts3 {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<FireRedTts3> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("audio");
        let (mp, rp, sp, tp) = (role(files, "model")?, role(files, "redae")?, role(files, "speaker")?, role(files, "tokenizer")?);
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        // the float32 files as half on the card, less the token embeddings (read from the disk a row at a time), 3 GiB of work
        let need = (size(&mp).saturating_sub(151_936 * 2048 * 4) + size(&rp).saturating_sub(3 * 151_936 * 896 * 4)) / 2 + (3u64 << 30);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error(format!("{ARCH} needs about {:.1} GiB on {}; {:.1} GiB are free", need as f64 / (1u64 << 30) as f64, gpu.name, free as f64 / (1u64 << 30) as f64)));
        }
        let ops = Ops::new(gpu)?;
        let nsd = Nsd::new(gpu)?;
        let mut tok = Tokenizer::from_hf_json(&tp).map_err(Error)?;
        if tok.id("<|im_start|>").is_none() {
            return Err(Error(format!("{}: not FireRedTTS3's tokenizer (Qwen3's)", tp.display())));
        }
        // the reference's tokenizer adds these, a new id each
        let mut next = FIRST_ADDED;
        let mut extra: Vec<(String, u32)> = Vec::new();
        for t in text::added_tokens() {
            match tok.id(&t) {
                Some(id) => extra.push((t, id)),
                None => {
                    extra.push((t, next));
                    next += 1;
                }
            }
        }
        let refs: Vec<(&str, u32)> = extra.iter().map(|(s, i)| (s.as_str(), *i)).collect();
        tok = tok.with_special(&refs);
        let weights = Shards::open(&[mp])?;
        let kern = if std::env::var("NS_FRT_FAST").is_ok_and(|v| v == "0") { None } else { Kern::new(gpu)? };
        let model = Model::load(&ops, &weights, kern.is_some(), log)?;
        let redae = Redae::load(&ops, &Shards::open(&[rp])?)?;
        let mut speaker = Campp::load(&sp)?;
        let tc = Instant::now();
        if kern.is_some() && !std::env::var("NS_FRT_CAMPP").is_ok_and(|v| v == "host") && speaker.attach_gpu(gpu)? {
            log(format!("{ARCH}: the speaker encoder runs on the card ({:.0} MiB of weights, {:.0} ms to load)", speaker.card_bytes() as f64 / (1u64 << 20) as f64,
                        tc.elapsed().as_secs_f64() * 1e3));
        }
        gpu.sync()?;
        let load_s = t0.elapsed().as_secs_f64();
        let used = gpu.memory().ok().and_then(|(t, f)| f.map(|f| t.saturating_sub(f))).unwrap_or(0);
        log(format!("{ARCH} on {} in {load_s:.0} s ({:.1} GiB in use on the card)", gpu.name, used as f64 / (1u64 << 30) as f64));
        Ok(FireRedTts3 { ops, nsd, tok, model, redae, speaker, weights, loaded: Instant::now(), load_s, kern, fast: Mutex::new(None), mods: Mutex::new(None), prompts: Mutex::new(Vec::new()) })
    }

    /// The prompt text's ids: `<|lang|><|sot|>{transcript}{text}<|eot|>`
    pub fn tokens(&self, lang: &str, transcript: &str, text: &str) -> Vec<u32> {
        self.tok.encode(&format!("<|{lang}|><|sot|>{transcript}{text}<|eot|>"))
    }

    /// A recording (`rate` Hz) as the model's prompt: 24 kHz, padded ahead to whole patches, its latents and its speaker
    pub fn prompt(&self, samples: &[f32], rate: u32) -> Result<Prompt> {
        let mut wav = resample(samples, rate, SAMPLE_RATE);
        let multiple = HOP * PATCH;
        let pad = (multiple - wav.len() % multiple) % multiple;
        wav.splice(0..0, std::iter::repeat_n(0.0, pad));
        let latents = self.redae.encode(&self.ops, &self.nsd, &wav, None)?;
        let speaker = self.speaker.embed(&resample(&wav, SAMPLE_RATE, 16000))?;
        Ok(Prompt { wav, latents, speaker })
    }

    /// `prompt`, kept for the last 4 recordings (FNV-1a of their samples' bits and rate)
    pub fn prompt_cached(&self, samples: &[f32], rate: u32) -> Result<Arc<Prompt>> {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ rate as u64;
        for v in samples {
            h = (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        if let Some((_, p)) = self.prompts.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == h) {
            return Ok(p.clone());
        }
        let p = Arc::new(self.prompt(samples, rate)?);
        let mut g = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        g.insert(0, (h, p.clone()));
        g.truncate(4);
        Ok(p)
    }

    /// The patches [n][4 x 64] of one sentence (`ids`: its prompt tokens), after the recording's. `noise(i)`: patch i's
    /// starting noise [4 x 64] (a check's from the reference; else seeded draws). `teacher`: a check's patches fed back in
    /// place of the made ones (the sentence then ends with them). `keep`: the backbone's last row of each step
    #[allow(clippy::too_many_arguments)]
    pub fn generate_patches(&self, ids: &[u32], p: &Prompt, mods: &Mods, max: usize, cfg: f32, stop: f32, noise: &mut dyn FnMut(usize) -> Vec<f32>, t0: Instant,
                            progress: &mut dyn FnMut(Step) -> Result<()>, mut keep: Option<&mut Vec<Vec<f32>>>, teacher: Option<&[Vec<f32>]>,
                            mut stops: Option<&mut Vec<f32>>) -> Result<Vec<Vec<f32>>> {
        let (ops, nsd, m) = (&self.ops, &self.nsd, &self.model);
        let np = p.latents.len() / (PATCH * FEAT);
        if np == 0 {
            return Err(Error("the recording is too short".into()));
        }
        let mut emb = Vec::with_capacity(ids.len() * 2048);
        for t in ids {
            emb.extend(self.weights.rows_f32("backbone_llm.embed_tokens.weight", *t as usize, *t as usize + 1)?);
        }
        let n = 1 + ids.len() + np;
        if let Some(kern) = &self.kern {
            let mut guard = self.fast.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().is_none_or(|f| f.cap() < n) {
                *guard = None;
                let graph = !std::env::var("NS_FRT_GRAPH").is_ok_and(|v| v == "0");
                *guard = Some(Fast::new(m, ops, kern.clone(), (n + n / 2).max(512), MAX_PATCHES, graph)?);
            }
            let f = guard.as_mut().expect("just made");
            f.start(m, ops, nsd, &emb, &p.latents, &p.speaker)?;
            progress(Step { phase: "prompt", at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
            let mut out: Vec<Vec<f32>> = Vec::new();
            for i in 0..max {
                let hid = f.row(m)?;
                let logit = m.stop_logit(&hid);
                if let Some(st) = stops.as_deref_mut() {
                    st.push(logit);
                }
                if let Some(k) = keep.as_deref_mut() {
                    k.push(hid);
                }
                let ended = 1.0 / (1.0 + (-logit).exp()) >= stop && i >= MIN_PATCHES;
                if ended || teacher.is_some_and(|t| i >= t.len()) {
                    break;
                }
                let patch = f.patch(m, ops, nsd, mods, cfg, &noise(i), teacher.map(|t| t[i].as_slice()))?;
                out.push(patch);
                progress(Step { phase: "tokens", at: (i + 1) as u32, of: max as u32, seconds: t0.elapsed().as_secs_f64() })?;
            }
            return Ok(out);
        }
        let mut s = m.session(ops, n, np, max)?;
        m.prefill(ops, nsd, &mut s, &emb, &p.latents, &p.speaker)?;
        m.set_speaker(ops, nsd, &s)?;
        progress(Step { phase: "prompt", at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
        let mut out: Vec<Vec<f32>> = Vec::new();
        let (mut p0, mut row) = (n, n - 1);
        for i in 0..max {
            let hid = m.row(&s, row)?;
            let logit = m.stop_logit(&hid);
            if let Some(st) = stops.as_deref_mut() {
                st.push(logit);
            }
            if let Some(k) = keep.as_deref_mut() {
                k.push(hid);
            }
            let ended = 1.0 / (1.0 + (-logit).exp()) >= stop && i >= MIN_PATCHES;
            if ended || teacher.is_some_and(|t| i >= t.len()) {
                break;
            }
            // step 0 conditions on the recording's last rows (the prefill put them in); later steps add the row just made
            if i > 0 {
                m.push_cond(&mut s, 0, 1)?;
            }
            let patch = m.sample(ops, nsd, &s, mods, &noise(i), cfg)?;
            out.push(patch.clone());
            progress(Step { phase: "tokens", at: (i + 1) as u32, of: max as u32, seconds: t0.elapsed().as_secs_f64() })?;
            let fed = match teacher {
                Some(t) => t[i].clone(),
                None => patch,
            };
            m.advance(ops, nsd, &mut s, &fed, p0)?;
            p0 += 1;
            row = 0;
        }
        ops.gpu.sync()?;
        Ok(out)
    }

    /// The recording's latents and the patches [n][4 x 64] decoded together, the recording's samples cut (24 kHz)
    pub fn decode(&self, p: &Prompt, patches: &[Vec<f32>]) -> Result<Vec<f32>> {
        let mut lat = p.latents.clone();
        for pa in patches {
            lat.extend_from_slice(pa);
        }
        let wav = self.redae.decode(&self.ops, &self.nsd, &lat)?;
        Ok(wav[p.wav.len().min(wav.len())..].to_vec())
    }

    /// The flow head's modulations for `steps` Euler steps, made once and kept while the steps stay the same (the silo's
    /// graphs point into them)
    pub fn mods_for(&self, steps: usize) -> Result<Arc<Mods>> {
        let t = t_span(steps);
        let mut g = self.mods.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, m)) = g.as_ref() {
            if *k == t {
                return Ok(m.clone());
            }
        }
        let m = Arc::new(self.model.dit.mods(&self.ops, &self.nsd, &t)?);
        *g = Some((t, m.clone()));
        Ok(m)
    }

    /// The text's sentences and their language tag
    pub fn sentences(&self, req: &AudioRequest) -> Result<(String, Vec<String>)> {
        let text = text::clean_text(&req.prompt);
        if text.is_empty() {
            return Err(Error("the text is empty".into()));
        }
        let lang = match req.language.as_deref().and_then(text::language) {
            Some(l) => l,
            None => match req.language.as_deref().map(str::trim).filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto")) {
                Some(l) => return Err(Error(format!("language {l}: FireRedTTS3 speaks {}, and the dialects {}", text::LANGUAGES.join(", "), text::DIALECTS.join(", ")))),
                None => text::detect(&text).to_string(),
            },
        };
        let split = req.extra.get("split").is_none_or(|v| v != "0");
        let sentences = if split {
            let zh = lang == "Chinese";
            let measure = |s: &str| if zh { s.chars().count() } else { self.tok.encode(s).len() };
            text::split_paragraph(&text, zh, &measure, 80, 60, 20)
        } else {
            vec![text]
        };
        let sentences: Vec<String> = sentences.iter().map(|s| text::clean_tn_spaces(s)).filter(|s| !s.trim().is_empty()).collect();
        Ok((lang, sentences))
    }
}

impl AudioEngine for FireRedTts3 {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: 60.0, max_seconds: MAX_PATCHES as f32 / PPS, steps: 10, cfg: 2.0, rate: SAMPLE_RATE }
    }
    fn speech(&self) -> Option<Speech> {
        Some(Speech { voices: Vec::new(), languages: text::LANGUAGES.iter().chain(text::DIALECTS.iter()).map(|s| s.to_string()).collect(), instructions: false,
                      design: false, clone: true, clone_needs_text: true, clone_takes_text: true, direction: false, events: Vec::new(),
                      requires: Some("reference"), enrolled: false, speakers: 1 })
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        let t0 = Instant::now();
        let d = self.defaults();
        if req.voice.as_deref().is_some_and(|v| !v.is_empty()) {
            return Err(Error("voice: FireRedTTS3 Base has no built-in voices (send a recording and its transcript)".into()));
        }
        let Some(r) = &req.reference else { return Err(Error("FireRedTTS3 Base clones a voice: send a recording (reference) and its transcript".into())) };
        let transcript = r.text.as_deref().map(str::trim).unwrap_or("");
        if transcript.is_empty() {
            return Err(Error("the recording's transcript is needed (reference text): FireRedTTS3 continues it".into()));
        }
        let (lang, sentences) = self.sentences(req)?;
        progress(Step { phase: "prompt", at: 0, of: 1, seconds: 0.0 })?;
        let p = self.prompt_cached(&r.samples, r.rate)?;
        let steps = req.steps.unwrap_or(d.steps).max(1) as usize;
        let cfg = req.cfg.unwrap_or(d.cfg);
        let stop: f32 = req.extra.get("stop").map(|v| v.parse().map_err(|_| Error(format!("stop: {v}?")))).transpose()?.unwrap_or(0.5);
        let fade_ms: f32 = req.extra.get("cross-fade-ms").map(|v| v.parse().map_err(|_| Error(format!("cross-fade-ms: {v}?")))).transpose()?.unwrap_or(50.0);
        let seconds = req.seconds.unwrap_or(d.seconds);
        let max = ((seconds * PPS).ceil() as usize).clamp(4, MAX_PATCHES);
        let mods = self.mods_for(steps)?;
        let mut rng = Rng::new(req.seed);
        let mut wav: Vec<f32> = Vec::new();
        for (i, sent) in sentences.iter().enumerate() {
            let ids = self.tokens(&lang, transcript, sent);
            let patches = self.generate_patches(&ids, &p, &mods, max, cfg, stop, &mut |_| (0..FEAT * PATCH).map(|_| rng.normal()).collect(), t0, progress, None, None, None)?;
            progress(Step { phase: "decode", at: i as u32, of: sentences.len() as u32, seconds: t0.elapsed().as_secs_f64() })?;
            let seg = self.decode(&p, &patches)?;
            text::cross_fade(&mut wav, &seg, if i == 0 { 0 } else { (fade_ms / 1000.0 * SAMPLE_RATE as f32) as usize });
        }
        progress(Step { phase: "decode", at: sentences.len() as u32, of: sentences.len() as u32, seconds: t0.elapsed().as_secs_f64() })?;
        Ok(Audio { rate: SAMPLE_RATE, channels: 1, samples: wav })
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} on {} (half, loaded {:.0} s ago)", self.ops.gpu.name, self.loaded.elapsed().as_secs_f64())]
    }
}

/// A checkpoint's directory as downloaded (Hugging Face's layout): its files by role
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    for (role, name) in [("model", "fireredtts3_base/model.safetensors"), ("redae", "redae/model.safetensors"), ("speaker", "campp/campplus_voxceleb.bin"),
                         ("tokenizer", "text_tokenizer/tokenizer.json")] {
        let p = dir.join(name);
        if !p.exists() {
            return Err(Error(format!("{}: no {name}", dir.display())));
        }
        f.insert(role.into(), p);
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::resample;

    #[test]
    fn resample_keeps_a_tone_and_the_length() {
        // a 440 Hz tone at 24 kHz to 16, 48 and 24 kHz: the length scales and the tone stays (away from the edges)
        let tone = |rate: f64, n: usize| (0..n).map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / rate).sin() as f32).collect::<Vec<_>>();
        for to in [16000u32, 48000, 24000] {
            let y = resample(&tone(24000.0, 24000), 24000, to);
            assert_eq!(y.len(), to as usize);
            let want = tone(to as f64, to as usize);
            let worst = (2000..y.len() - 2000).map(|i| (y[i] - want[i]).abs()).fold(0.0f32, f32::max);
            assert!(worst < 2e-3, "to {to}: {worst}");
        }
        assert!(resample(&[], 24000, 16000).is_empty());
    }
}
