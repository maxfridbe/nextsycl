//! Ming-3.0-tts-0.5B on Intel Arc (SYCL): speech in seven languages (and two dialects) at 44.1 kHz. One model does it all:
//! a voice cloned from a recording (its CAM++ speaker embedding and its AudioVAE latents, with the recording's transcript),
//! a voice made up from a description, one of the built-in voices, a freeform delivery instruction, an emotion, speed, pitch
//! and volume, Cantonese or Sichuanese, and inline sounds ([Laughter], [Sigh] ...).
//!
//! ```text
//!   text (+ a recording) -> front.rs: fragments of about 24 words; each fragment's token rows (the trained prompt layout)
//!   recording -> dsp.rs + campplus.rs: the speaker's 192 numbers;  vae.rs: its latents (12.5 a second of 64)
//!   -> model.rs: the Qwen2 language model, a latent a step from the flow-matching DiT head (10 Euler steps, guidance 2),
//!      the stop head, the aggregator that turns each latent into the next input row
//!   -> vae.rs: the AudioVAE decoder, latents to 44.1 kHz through a window-64 Qwen2 and an inverse STFT
//! ```
//!
//! The weights are the checkpoint's own files (`nextsycl models pull ming3-tts`): model.safetensors (bf16: half on the GPU),
//! campplus.onnx (the speaker model, read and run on the host), config.json, tokenizer.json. `check` compares the stages
//! with the reference's dumps (reference/ming3/ref.py: the model's own code, float32 on the CPU).
//!
//! Not ported: the reference's optional text normalizer (WeTextProcessing's FSTs, which spell out numbers, dates and units):
//! text goes to the model as written - the reference's own `normalizer=None` path.

pub mod campplus;
pub mod check;
pub mod dit;
pub mod dsp;
mod ffi;
pub mod front;
pub mod lm;
pub mod model;
pub mod onnx;
pub mod ops;
mod silo;
pub mod vae;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, LoadOptions, ModelFiles, Reference, Result, Speech, Step};
use nextsycl_core::Gpu;
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_tok::Tokenizer;

use crate::campplus::CamPlus;
use crate::front::Controls;
use crate::model::{Model, Session, LATENT, MAX_CTX, MAX_LAT};
use crate::ops::{Ops, Weights};
use crate::vae::{Vae, SPAN};

pub const ARCH: &str = "ming3";
pub const ROLES: &[&str] = &["model", "campplus", "config", "tokenizer"];
/// the VAE's rate, and latents a second (44,100 / 3,528)
pub const RATE: u32 = 44100;
pub const LPS: f32 = 12.5;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "task", env: "NS_MING3_TASK", value: "tts|design|freeform|ip|basic|emotion|dialect", help: "what the request asks (a recording and its transcript: tts; a description: design; a delivery instruction: freeform; a built-in voice: ip; the controls below: basic, emotion, dialect) - by default from what the request carries", at: At::Request },
    EngineOption { name: "emotion", env: "NS_MING3_EMOTION", value: "高兴|悲伤|愤怒|恐惧|厌恶|惊讶|中性", help: "the emotion (the recording gives the voice; the checkpoint's own seven words)", at: At::Request },
    EngineOption { name: "speed", env: "NS_MING3_SPEED", value: "慢速|中速|快速", help: "the speaking speed (with pitch and volume: all three)", at: At::Request },
    EngineOption { name: "pitch", env: "NS_MING3_PITCH", value: "低|中|高", help: "the pitch", at: At::Request },
    EngineOption { name: "volume", env: "NS_MING3_VOLUME", value: "低|中|高", help: "the volume", at: At::Request },
    EngineOption { name: "dialect", env: "NS_MING3_DIALECT", value: "cantonese|chuanyu dialect", help: "a dialect (the recording gives the voice)", at: At::Request },
    EngineOption { name: "split", env: "NS_MING3_SPLIT", value: "24", help: "the text is cut into fragments of about this many words or characters, each made on its own", at: At::Request },
    EngineOption { name: "trim", env: "NS_MING3_TRIM", value: "0|1", help: "the silence the model leaves after each fragment cut to 0.3 s (default 1, as the reference)", at: At::Request },
];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "Ming-3.0-tts 0.5B (speech in 7 languages at 44.1 kHz: voices cloned from a recording, designed from a description, built-in voices)",
                roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(Ming3::load(files, gpu, o, log)?))
}

/// The built-in voices (the checkpoint's `ip` names; the cookbook's recommended ones - others it knows are passed as given)
pub const VOICES: &[&str] = &[
    "US_Emma", "UK_George", "UK_Charlotte", "灵小安", "灵语汐", "灵小萌", "灵小柔", "灵小雅", "花小呗", "灵韵", "妩媚妲己", "灵婉", "灵小月", "灵朵儿", "灵小锋", "灵小川",
    "灵小甄", "灵小知", "灵小惠", "灵小晴", "灵小琪", "灵梦", "灵恬", "灵小汐", "灵小棠", "灵小梨", "灵小芸", "灵空", "灵宇", "灵朗", "灵楷", "灵旭", "灵江", "悲伤女声", "皮六", "悟空",
];

/// splitmix64 and Box-Muller: the sampler's noise from a seed
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x6d69_6e67_3300_0000)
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

pub struct Ming3 {
    pub ops: Ops,
    pub nsd: Nsd,
    pub tok: Tokenizer,
    pub model: Model,
    pub vae: Vae,
    pub spk: CamPlus,
    /// speaker embeddings by the recording (its samples' hash), so a saved voice is embedded once
    spk_cache: Mutex<HashMap<u64, Vec<f32>>>,
    /// the last fragment's session (its buffers and command graphs), by the flow steps it was made for: the next
    /// fragment of the request - or the next request - takes it instead of allocating and recording again
    spare: Mutex<Option<(usize, Session)>>,
    loaded: Instant,
    load_s: f64,
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

fn hash(x: &[f32]) -> u64 {
    x.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

/// What a request asks, resolved to the model's task
#[derive(Clone, Debug)]
pub struct Plan {
    /// the user-side prompt (the language line)
    pub prompt: String,
    pub instruction: Option<String>,
    /// the recording whose speaker row and (with its transcript) latents the prompt carries
    pub reference: bool,
    /// the speaker row is zeros (no recording: a made-up or built-in voice)
    pub zero_speaker: bool,
    /// the text is not given a full stop or a language's normalizer (dialects, languages beyond Chinese and English)
    pub dialect: bool,
    pub language: Option<String>,
    /// the first fragment becomes the reference of the rest (made-up voices over several fragments keep one voice)
    pub chain: bool,
    pub task: &'static str,
}

fn known(v: Option<&String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

impl Ming3 {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Ming3> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("audio");
        let (mp, cp, np, tp) = (role(files, "model")?, role(files, "config")?, role(files, "campplus")?, role(files, "tokenizer")?);
        let conf: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cp).map_err(|e| Error(format!("{}: {e}", cp.display())))?)
            .map_err(|e| Error(format!("{}: {e}", cp.display())))?;
        if conf.get("audio_tokenizer_config").is_none() || conf.get("ditar_config").is_none() {
            return Err(Error(format!("{}: not Ming-3.0-tts's config (no audio_tokenizer_config / ditar_config)", cp.display())));
        }
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        // the bf16 file less its token embedding (left on disk), in half, and the work (the VAE's buffers, the caches)
        let need = size(&mp).saturating_sub(151_936 * 896 * 2) + (2u64 << 30);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error(format!("{ARCH} needs about {:.1} GiB on {}; {:.1} GiB are free", need as f64 / (1u64 << 30) as f64, gpu.name, free as f64 / (1u64 << 30) as f64)));
        }
        let ops = Ops::new(gpu)?;
        let nsd = Nsd::new(gpu)?;
        let tok = Tokenizer::from_hf_json(&tp).map_err(Error)?;
        front::check_tokenizer(&tok)?;
        let w = Weights::open(&mp)?;
        let vae = Vae::load(&ops, &w)?;
        let model = Model::load(&ops, w)?;
        let mut spk = CamPlus::parse(&std::fs::read(&np).map_err(|e| Error(format!("{}: {e}", np.display())))?)?;
        spk.attach(gpu, log)?;
        gpu.sync()?;
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("{ARCH} on {} in {load_s:.0} s ({:.2} GiB of weights)", gpu.name, (model.bytes() + vae.bytes()) as f64 / (1u64 << 30) as f64));
        Ok(Ming3 { ops, nsd, tok, model, vae, spk, spk_cache: Mutex::new(HashMap::new()), spare: Mutex::new(None), loaded: Instant::now(), load_s })
    }

    /// A recording's speaker embedding (192): 16 kHz, a Kaldi filter bank, CAM++
    pub fn speaker(&self, r: &Reference) -> Result<Vec<f32>> {
        let key = hash(&r.samples) ^ r.rate as u64;
        if let Some(e) = self.spk_cache.lock().map_err(|_| Error("speaker cache".into()))?.get(&key) {
            return Ok(e.clone());
        }
        let w16 = dsp::resample(&r.samples, r.rate, 16000);
        let fb = dsp::fbank(&w16).ok_or_else(|| Error("the recording is under 25 ms".into()))?;
        let e = self.spk.embed(&fb, fb.len() / 80)?;
        self.spk_cache.lock().map_err(|_| Error("speaker cache".into()))?.insert(key, e.clone());
        Ok(e)
    }

    /// A recording's latents [t, 64]: 44.1 kHz, padded in front to whole latents, the encoder's posterior sampled
    /// (`noise`: the draws [t, 64]; a check's)
    pub fn latents(&self, samples: &[f32], rate: u32, noise: &mut dyn FnMut() -> f32) -> Result<Vec<f32>> {
        let w = dsp::resample(samples, rate, RATE);
        let pad = (SPAN - w.len() % SPAN) % SPAN;
        let mut p = vec![0f32; pad];
        p.extend_from_slice(&w);
        let h = self.vae.encode(&self.ops, &self.nsd, &p)?;
        let t = h.len() / (2 * LATENT);
        let mut z = Vec::with_capacity(t * LATENT);
        for f in 0..t {
            for c in 0..LATENT {
                let (m, s) = (h[f * 2 * LATENT + c], h[f * 2 * LATENT + LATENT + c]);
                let sp = if s > 20.0 { s } else { s.exp().ln_1p() };
                z.push(m + (sp + 1e-4) * noise());
            }
        }
        Ok(z)
    }

    /// What a request asks for, resolved
    pub fn plan(&self, req: &AudioRequest) -> Result<(Plan, Controls)> {
        let lang = req.language.as_deref().map(str::trim).filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto")).map(str::to_string);
        let get = |k: &str| known(req.extra.get(k).map(|v| v.to_string()).as_ref());
        let c = Controls { dialect: get("dialect"), style: None, speed: get("speed"), pitch: get("pitch"), volume: get("volume"), emotion: get("emotion"), ip: None };
        let instr = known(req.instructions.as_ref());
        let voice = known(req.voice.as_ref());
        let has_ref = req.reference.is_some();
        let task = match get("task").map(|t| t.to_lowercase()).as_deref() {
            Some("tts") => "tts",
            Some("design") | Some("voice_design") => "design",
            Some("freeform") => "freeform",
            Some("ip") => "ip",
            Some("basic") => "basic",
            Some("emotion") => "emotion",
            Some("dialect") => "dialect",
            Some(t) => return Err(Error(format!("task {t:?}: tts, design, freeform, ip, basic, emotion or dialect"))),
            None if c.dialect.is_some() => "dialect",
            None if c.emotion.is_some() => "emotion",
            None if c.speed.is_some() || c.pitch.is_some() || c.volume.is_some() => "basic",
            None if voice.is_some() => "ip",
            None if has_ref => "tts",
            None if instr.is_some() => "design",
            None => return Err(Error("Ming-3.0-tts needs a voice: send a recording (and what it says), a built-in voice, or a description in instructions".into())),
        };
        let (mut ctl, instruction) = match task {
            "tts" => (c, None),
            "freeform" => (c, Some(instr.clone().ok_or_else(|| Error("freeform needs the delivery instruction in instructions".into()))?)),
            "design" => (Controls { style: Some(instr.clone().ok_or_else(|| Error("a designed voice needs its description in instructions".into()))?), ..Default::default() }, None),
            "ip" => (Controls { ip: Some(voice.clone().ok_or_else(|| Error("ip needs a voice name".into()))?), ..Default::default() }, None),
            "basic" => (Controls { speed: c.speed, pitch: c.pitch, volume: c.volume, ..Default::default() }, None),
            "emotion" => (Controls { emotion: c.emotion, ..Default::default() }, None),
            _ => (Controls { dialect: c.dialect, ..Default::default() }, None),
        };
        match task {
            "basic" if ctl.speed.is_none() || ctl.pitch.is_none() || ctl.volume.is_none() => return Err(Error("basic needs speed, pitch and volume together".into())),
            "emotion" if ctl.emotion.is_none() => return Err(Error("emotion needs the emotion option".into())),
            "dialect" if ctl.dialect.is_none() => return Err(Error("dialect needs the dialect option".into())),
            "tts" => ctl = Controls::default(),
            _ => {}
        }
        let zh = task != "dialect";
        let instruction = match (task, instruction) {
            (_, Some(i)) => Some(i),
            ("tts", None) => instr.clone(),
            (_, None) => Some(front::structured_instruction(&ctl, zh)),
        };
        let reference = has_ref && matches!(task, "tts" | "basic" | "emotion" | "dialect" | "freeform");
        if task == "tts" && !has_ref {
            return Err(Error("tts clones a recording: send one (and what it says), or a voice, or instructions".into()));
        }
        Ok((
            Plan {
                prompt: front::tts_prompt(if task == "dialect" { None } else { lang.as_deref() }),
                instruction,
                reference,
                zero_speaker: !reference,
                dialect: task == "dialect",
                language: if task == "dialect" { None } else { lang },
                chain: matches!(task, "design" | "freeform"),
                task: match task {
                    "tts" => "tts",
                    "design" => "design",
                    "freeform" => "freeform",
                    "ip" => "ip",
                    "basic" => "basic",
                    "emotion" => "emotion",
                    _ => "dialect",
                },
            },
            ctl,
        ))
    }

    /// One fragment: its latents [n, 64] (the last the one that stopped it). `speaker`: the recording's embedding (None: a
    /// zero speaker row), `prompt`: the recording's latents and transcript
    #[allow(clippy::too_many_arguments)]
    pub fn fragment(&self, plan: &Plan, text: &str, speaker: Option<&[f32]>, prompt: Option<(&[f32], &str)>, max: usize, steps: usize, cfg: f32, rng: &mut Rng, t0: Instant,
                    progress: &mut dyn FnMut(Step) -> Result<()>, base: usize, of: usize) -> Result<Vec<f32>> {
        let n_lat = prompt.map_or(0, |p| p.0.len() / LATENT);
        let lay = front::layout(&self.tok, &plan.prompt, text, 1, plan.instruction.as_deref(), prompt.map(|p| p.1), n_lat)?;
        let l = lay.ids.len();
        if l + 8 > MAX_CTX || n_lat > MAX_LAT {
            return Err(Error(format!(
                "the prompt is {l} positions ({n_lat} of them the recording's {:.1} s); {MAX_CTX} fit with room to speak: use a shorter recording, transcript or text",
                n_lat as f32 / LPS
            )));
        }
        let (ops, nsd, m) = (&self.ops, &self.nsd, &self.model);
        let times = std::env::var("NS_MG3_TIMES").is_ok_and(|v| v == "1");
        let tf = Instant::now();
        let spare = self.spare.lock().map_err(|_| Error("session cache".into()))?.take();
        let s = match spare {
            Some((k, s)) if k == steps => s,
            _ => m.session(ops, nsd, steps)?,
        };
        let spk_rows: Vec<(usize, Option<Vec<f32>>)> = lay.speakers.iter().map(|r| (*r, speaker.map(<[f32]>::to_vec))).collect();
        m.fill_prompt(ops, nsd, &s, &lay.ids, &spk_rows, lay.latent.zip(prompt.map(|p| p.0)))?;
        let t_prep = tf.elapsed().as_secs_f64();
        let budget = (MAX_CTX - l).min(max);
        let mut t_first = 0.0;
        let mut out = Vec::new();
        let (mut n, mut p0) = (l, 0usize);
        for i in 0..budget {
            let noise: Vec<f32> = (0..LATENT).map(|_| rng.normal()).collect();
            let ts = Instant::now();
            let (lat, stop) = m.step(ops, nsd, &s, n, p0, &noise, cfg, None, None)?;
            if times && i < 2 {
                t_first += ts.elapsed().as_secs_f64();
            }
            out.extend_from_slice(&lat);
            progress(Step { phase: "tokens", at: (base + i + 1) as u32, of: of as u32, seconds: t0.elapsed().as_secs_f64() })?;
            if stop > 0.5 && i > 3 {
                break;
            }
            p0 += n;
            n = 1;
        }
        if times {
            eprintln!("ming3 times: session + prompt rows {:.1} ms, steps 0-1 {:.1} ms, the {} frames {:.2} s ({:.2} ms a frame)", t_prep * 1e3, t_first * 1e3, out.len() / LATENT,
                      tf.elapsed().as_secs_f64(), (tf.elapsed().as_secs_f64() - t_prep - t_first) * 1e3 / (out.len() / LATENT).max(1) as f64);
        }
        *self.spare.lock().map_err(|_| Error("session cache".into()))? = Some((steps, s));
        Ok(out)
    }

    /// Latents [n, 64] to 44.1 kHz speech
    pub fn decode(&self, z: &[f32]) -> Result<Vec<f32>> {
        self.vae.decode(&self.ops, &self.nsd, z, z.len() / LATENT)
    }
}

impl AudioEngine for Ming3 {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: 30.0, max_seconds: (MAX_CTX - 40) as f32 / LPS, steps: 10, cfg: 2.0, rate: RATE }
    }
    fn speech(&self) -> Option<Speech> {
        Some(Speech {
            voices: VOICES.iter().map(|v| v.to_string()).collect(),
            languages: ["zh", "en", "ja", "ko", "de", "fr", "es"].iter().map(|s| s.to_string()).collect(),
            instructions: true,
            design: true,
            clone: true,
            clone_needs_text: true,
            clone_takes_text: true,
            direction: false,
            events: front::TAGS.iter().map(|t| t.to_string()).collect(),
            requires: None,
            enrolled: false,
            speakers: 1,
        })
    }
    fn markup(&self) -> Vec<String> {
        vec![format!(r"\[(?:{})\]", front::TAGS.iter().map(|t| t.trim_matches(|c| c == '[' || c == ']').replace('-', r"\-")).collect::<Vec<_>>().join("|"))]
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        let t0 = Instant::now();
        if req.prompt.trim().is_empty() {
            return Err(Error("the text is empty".into()));
        }
        let d = self.defaults();
        let (plan, _) = self.plan(req)?;
        let split: usize = req.extra.get("split").map(|v| v.parse().map_err(|_| Error(format!("split: {v}?")))).transpose()?.unwrap_or(24);
        let trim = req.extra.get("trim").is_none_or(|v| v != "0");
        let frags = front::fragments(&req.prompt, plan.language.as_deref(), plan.dialect, split.max(1))?;
        progress(Step { phase: "prompt", at: 0, of: 1, seconds: 0.0 })?;
        let steps = req.steps.unwrap_or(d.steps).max(1) as usize;
        let cfg = req.cfg.unwrap_or(d.cfg);
        let mut rng = Rng::new(req.seed);
        // the recording's speaker row and latents
        let (mut speaker, mut prompt_latents, mut prompt_text): (Option<Vec<f32>>, Option<Vec<f32>>, Option<String>) = (None, None, None);
        if plan.reference {
            let r = req.reference.as_ref().ok_or_else(|| Error("no recording".into()))?;
            if r.samples.is_empty() {
                return Err(Error("the recording is empty".into()));
            }
            speaker = Some(self.speaker(r)?);
            if plan.task == "tts" {
                let text = known(r.text.as_ref()).ok_or_else(|| Error("Ming-3.0-tts clones with the recording's transcript: send what the recording says (reference text)".into()))?;
                prompt_latents = Some(self.latents(&r.samples, r.rate, &mut || rng.normal())?);
                prompt_text = Some(text);
            }
        }
        progress(Step { phase: "prompt", at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
        let max_steps = ((req.seconds.unwrap_or(d.seconds) * LPS).ceil() as usize).clamp(8, MAX_CTX);
        let of = (frags.len() * max_steps.min(MAX_CTX)).max(1);
        let mut chunks: Vec<f32> = Vec::new();
        let mut done = 0usize;
        let mut plan = plan;
        for (i, f) in frags.iter().enumerate() {
            let prompt = prompt_latents.as_deref().zip(prompt_text.as_deref());
            let z = self.fragment(&plan, f, speaker.as_deref(), prompt, max_steps, steps, cfg, &mut rng, t0, progress, done, of)?;
            done += z.len() / LATENT;
            progress(Step { phase: "decode", at: i as u32, of: frags.len() as u32, seconds: t0.elapsed().as_secs_f64() })?;
            let wav = self.decode(&z)?;
            let chunk = if trim { dsp::trim_trailing_silence(&wav, RATE) } else { wav };
            if plan.chain && i == 0 && frags.len() > 1 {
                // the first fragment is the reference of the rest, so the made-up voice stays one
                let r = Reference { samples: chunk.clone(), rate: RATE, text: None, words: Vec::new() };
                speaker = Some(self.speaker(&r)?);
                prompt_latents = Some(self.latents(&chunk, RATE, &mut || rng.normal())?);
                prompt_text = Some(f.clone());
                plan.zero_speaker = false;
            }
            chunks.extend(chunk);
        }
        progress(Step { phase: "decode", at: frags.len() as u32, of: frags.len() as u32, seconds: t0.elapsed().as_secs_f64() })?;
        Ok(Audio { rate: RATE, channels: 1, samples: chunks })
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} on {} (half, loaded {:.0} s ago)", self.ops.gpu.name, self.loaded.elapsed().as_secs_f64())]
    }
}

/// A checkpoint's directory as downloaded: its files by role
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    for (role, name) in [("model", "model.safetensors"), ("campplus", "campplus.onnx"), ("config", "config.json"), ("tokenizer", "tokenizer.json")] {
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
    use super::*;

    #[test]
    fn the_noise_is_seeded_and_standard_normal() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        let xs: Vec<f32> = (0..4000).map(|_| a.normal()).collect();
        assert!(xs.iter().zip((0..4000).map(|_| b.normal())).all(|(x, y)| *x == y));
        let mean = xs.iter().sum::<f32>() / 4000.0;
        let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / 4000.0;
        assert!(mean.abs() < 0.08 && (var - 1.0).abs() < 0.1, "{mean} {var}");
    }

    #[test]
    fn a_recording_hashes_by_its_samples() {
        assert_eq!(hash(&[0.1, 0.2]), hash(&[0.1, 0.2]));
        assert_ne!(hash(&[0.1, 0.2]), hash(&[0.2, 0.1]));
    }
}
