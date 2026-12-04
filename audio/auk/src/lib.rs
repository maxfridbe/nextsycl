//! AuK (Tencent Hunyuan, MIT) on Intel Arc (SYCL): a 1.5B flow-matching speech model that speaks a text in the voice of
//! a recording (zero-shot cloning), or in a voice described in words, as 24 kHz speech.
//!
//! ```text
//!   instruction + the recording -> the Thinker's prompt (lib.rs): a chat turn, the recording's tokens
//!   -> ear.rs: Whisper's log-mel and the Qwen2.5-Omni audio tower, the recording as the Thinker hears it
//!   -> llm.rs: the Thinker's language model (Qwen2.5-Omni 3B), every layer's output layer-normed and summed
//!   -> vae.rs: the recording's latents (the VAE's encoder)
//!   -> dit.rs: noise to latents, 32 Euler steps with guidance, over [text | recording | new latents]
//!   -> vae.rs: BigVGAN's decoder, 50 latents a second to 24 kHz
//! ```
//!
//! The weights are the checkpoint's own files: auk_base.safetensors (the flow transformer and the layer fusion, float32),
//! vae.safetensors, and the Qwen2.5-Omni-3B snapshot's first two safetensors files (the Thinker; the third holds the
//! speech part the text encoder does not use) and tokenizer.json. `check` compares the stages with the reference's dumps
//! (reference/auk/ref.py: AuK's own code in float32 on the same files).
//!
//! Licences: AuK is MIT; the Thinker is the Qwen Research licence (non-commercial) - the model card says so.

pub mod check;
pub mod dit;
pub mod ear;
mod ffi;
pub mod llm;
pub mod ops;
pub mod prof;
pub mod vae;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, LoadOptions, ModelFiles, Result, Speech, Step};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_tok::Tokenizer;

use crate::dit::Dit;
use crate::ear::Tower;
use crate::llm::Llm;
use crate::ops::{Ops, Shards};
use crate::vae::Vae;

pub const ARCH: &str = "auk";
pub const ROLES: &[&str] = &["model", "vae", "config", "omni1", "omni2", "tokenizer"];
/// samples a second of what it makes
pub const RATE: u32 = 24000;
/// latents a second
pub const LPS: f32 = 50.0;
/// the longest it makes (a flow over this many latents is a few thousand rows of attention)
const MAX_SECONDS: f32 = 60.0;
/// the longest recording it listens to (the audio extractor's window)
const MAX_REF_SECONDS: f32 = 30.0;
/// characters (bytes) of speech a second, for a length guessed from the text alone
const BYTES_PER_SECOND: f32 = 14.0;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "sway", env: "NS_AUK_SWAY", value: "-1", help: "the sway coefficient bending the sampling times toward the start (the reference's -1); 0 an even grid",
                   at: At::Request },
    EngineOption { name: "speed", env: "NS_AUK_SPEED", value: "1.0", help: "a length guessed from the recording's transcript (or the text alone) is divided by this: above 1, faster speech",
                   at: At::Request },
    EngineOption { name: "tiles", env: "NS_AUK_TILES", value: "1|0",
                   help: "the VAE's decoder and encoder over windows of one fixed length (their kernels are made once, not for every request's and recording's length: ~1 s a new length); 0: all at once",
                   at: At::Load },
    EngineOption { name: "cache", env: "NS_AUK_CACHE", value: "8",
                   help: "recordings whose audio tower rows and VAE statistics are kept (a repeat request with the same recording or saved voice skips them: ~0.1 s instead of ~1.6 s); 0: none",
                   at: At::Load },
    EngineOption { name: "fuse", env: "NS_AUK_FUSE", value: "1|0",
                   help: "the silo's fused element-wise kernels in the flow (a gated add with the next adaptive layer norm; q and k's norm and rotary rotation in one launch); 0: the shared kernels",
                   at: At::Load },
    EngineOption { name: "int8", env: "NS_AUK_INT8", value: "0|1",
                   help: "the flow transformer's attention and MLP matrices in int8 ConvRot (less video memory, the card's int8 rate; a quality trade: auk-int8 card)",
                   at: At::Load },
    EngineOption { name: "profile", env: "NS_AUK_PROFILE", value: "0|1|steps",
                   help: "1: each part timed alone (the GPU drained around it: slower), tables on stderr; steps: only the stage and flow step times", at: At::Load },
];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "AuK 1.5B (zero-shot cloning from a recording, or a voice described in words; 24 kHz speech)", roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(Auk::load(files, gpu, o, log)?))
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// A checkpoint's directory as downloaded (`nextsycl models pull auk`): its files by role
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    let omni = dir.join("qwen25-omni-3b");
    for (role, p) in [("model", dir.join("auk_base.safetensors")), ("vae", dir.join("vae.safetensors")), ("config", dir.join("config.yaml")),
                      ("omni1", omni.join("model-00001-of-00003.safetensors")), ("omni2", omni.join("model-00002-of-00003.safetensors")),
                      ("tokenizer", omni.join("tokenizer.json"))] {
        if !p.exists() {
            return Err(Error(format!("{}: no {}", dir.display(), p.strip_prefix(dir).unwrap_or(&p).display())));
        }
        f.insert(role.into(), p);
    }
    Ok(f)
}

/// Mono samples at `rate` to `to` (a windowed-sinc resampler: Hann, 32 zero crossings, cut at the lower Nyquist)
pub fn resample(x: &[f32], rate: u32, to: u32) -> Vec<f32> {
    if rate == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = to as f64 / rate as f64;
    let cut = ratio.min(1.0);
    let zc = 32.0;
    let half = (zc / cut).ceil() as isize;
    let n = (x.len() as f64 * ratio).round() as usize;
    (0..n).map(|i| {
        let center = i as f64 / ratio;
        let c0 = center.floor() as isize;
        let mut s = 0.0;
        for j in c0 - half..=c0 + half {
            if j < 0 || j as usize >= x.len() {
                continue;
            }
            let d = (j as f64 - center) * cut;
            if d.abs() >= zc {
                continue;
            }
            let sinc = if d == 0.0 { 1.0 } else { (std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d) };
            s += x[j as usize] as f64 * sinc * (0.5 + 0.5 * (std::f64::consts::PI * d / zc).cos()) * cut;
        }
        s as f32
    }).collect()
}

/// The Thinker's chat turn around an instruction: `audio` rows of `<|AUDIO|>` after it when there is a recording.
/// Returns (the ids ahead of the audio rows, the ids after them)
pub fn chat_parts(instruction: &str, with_audio: bool) -> (String, String) {
    let head = format!("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{instruction}");
    if with_audio {
        (format!("{head}<|audio_bos|>"), "<|audio_eos|><|im_end|>\n<|im_start|>assistant\n".to_string())
    } else {
        (format!("{head}<|im_end|>\n<|im_start|>assistant\n"), String::new())
    }
}

/// The instruction for a text: in the voice of a recording, in a described voice (the model's own wording), or neither
/// (the recording-less turn carries a marker the model was trained with)
pub fn instruction(text: &str, recording: bool, description: Option<&str>) -> String {
    match (recording, description.map(str::trim).filter(|d| !d.is_empty())) {
        (true, _) => format!("Say the following with the same voice: \"{text}\""),
        (false, Some(d)) => format!("Say the following in the voice described here: \u{201c}{d}\u{201d}, and say: \u{201c}{text}\u{201d}|<no_prompt_audio>|"),
        (false, None) => format!("Say the following with the same voice: \"{text}\"|<no_prompt_audio>|"),
    }
}

/// Latents to make: the request's seconds when given, else guessed from the recording's transcript (its seconds a byte of
/// the transcript, as the reference's get_gen_duration), else from the text's length alone; divided by `speed`
pub fn gen_latents(seconds: Option<f32>, text: &str, reference: Option<(f32, Option<&str>)>, speed: f32) -> usize {
    let secs = match seconds.filter(|s| *s > 0.0) {
        Some(s) => s,
        None => {
            let bytes = text.len().max(1) as f32;
            let s = match reference {
                Some((rs, Some(rt))) if !rt.trim().is_empty() => rs * bytes / rt.trim().len() as f32,
                _ => bytes / BYTES_PER_SECOND,
            };
            s / speed.max(0.1)
        }
    };
    ((secs.clamp(0.4, MAX_SECONDS) * LPS).ceil() as usize).max(1)
}

/// A seeded normal generator (SplitMix64 and Box-Muller)
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x6175_6b66_6c6f_7700)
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

pub struct Auk {
    pub ops: Ops,
    pub tok: Tokenizer,
    pub thinker: Shards,
    pub ear: Tower,
    pub llm: Llm,
    pub dit: Dit,
    pub vae: Vae,
    pub fusion: Vec<f32>,
    /// weights on the card, bytes
    pub resident: u64,
    loaded: Instant,
    load_s: f64,
    /// the VAE over windows of a fixed length
    tiled: bool,
    /// recordings kept: the tower's rows and the VAE's statistics, newest first
    keep: usize,
    cache: Mutex<Cache>,
}

/// A recording's VAE statistics: mean and log std [64, frames] each
type Stats = (Vec<f32>, Vec<f32>);

/// A recording's tower rows [tokens, 2048] on the card and its VAE statistics (mean, log std), by a hash of its samples
#[derive(Default)]
struct Cache {
    audio: Vec<(u64, Arc<DevBuf>, usize)>,
    stats: Vec<(u64, Arc<Stats>)>,
}

/// FNV-1a over the samples' bits
fn hash(x: &[f32]) -> u64 {
    x.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x0100_0000_01b3))
}

/// `item` first in a newest-first list capped at `cap`
fn keep<T>(list: &mut Vec<T>, item: T, cap: usize) {
    list.insert(0, item);
    list.truncate(cap);
}

/// What a request resolved to
pub struct Plan {
    /// the recording at 24 kHz (a whole number of latents) and at 16 kHz
    pub wav24: Vec<f32>,
    pub wav16: Vec<f32>,
    pub instruction: String,
    pub lg: usize,
}

impl Auk {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Auk> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("audio");
        prof::init(o.setting("NS_AUK_PROFILE").as_deref());
        let (mp, vp, cp, o1, o2, tp) = (role(files, "model")?, role(files, "vae")?, role(files, "config")?, role(files, "omni1")?, role(files, "omni2")?,
                                        role(files, "tokenizer")?);
        let conf = std::fs::read_to_string(&cp).map_err(|e| Error(format!("{}: {e}", cp.display())))?;
        if !conf.contains("backbone: Flux2Edit") || !conf.contains("BigVGANFlowVAE") {
            return Err(Error(format!("{}: not AuK's config (backbone Flux2Edit, vae BigVGANFlowVAE)", cp.display())));
        }
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        // the flow in half, the Thinker (less its embedding and head, read from disk / unused) in half, the audio tower, the
        // VAE in float32, and the work's rows
        let need = size(&mp) / 2 + (size(&o1) + size(&o2)) * 9 / 10 + size(&vp) + (3u64 << 30);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error(format!("{} needs about {:.1} GiB on {}; {:.1} GiB are free", ARCH, need as f64 / (1u64 << 30) as f64, gpu.name,
                                     free as f64 / (1u64 << 30) as f64)));
        }
        let ops = Ops::new(gpu)?;
        let tok = Tokenizer::from_hf_json(&tp).map_err(Error)?;
        if tok.id("<|AUDIO|>").is_none() || tok.id("<|im_start|>").is_none() {
            return Err(Error(format!("{}: not the Qwen2.5-Omni tokenizer (no <|AUDIO|>)", tp.display())));
        }
        let thinker = Shards::open(&[o1, o2])?;
        let flow = Shards::open(&[mp])?;
        let fusion = llm::fusion_weights(&flow.f32("layer_weights")?, flow.f32("layer_scale")?[0]);
        let ear = Tower::load(&ops, &thinker)?;
        log(format!("the audio tower: {:.1} GiB", ear.bytes as f64 / (1u64 << 30) as f64));
        let llm = Llm::load(&ops, &thinker, log)?;
        if llm.n_layers() != fusion.len() {
            return Err(Error(format!("the Thinker has {} layers, the fusion {} weights", llm.n_layers(), fusion.len())));
        }
        let mut dit = Dit::load(&ops, &flow, o.setting("NS_AUK_INT8").is_some_and(|v| v == "1"), log)?;
        dit.fuse = o.setting("NS_AUK_FUSE").is_none_or(|v| v != "0") && ops.fuse_ok(dit::DIM, 24, 64);
        let vae = Vae::load(&ops, &Shards::open(&[vp])?)?;
        gpu.sync()?;
        // the tiled VAE's windows are one shape each: run them once now (the kernels' first use is ~1 s each) rather than in the first request
        if o.setting("NS_AUK_TILES").is_none_or(|v| v != "0") {
            let quiet = vec![0f32; vae::ENC_WINDOW * vae::HOP];
            vae.encode(&ops, &quiet)?;
            vae.decode(&ops, &vec![0f32; vae::WINDOW * vae::LATENT], vae::WINDOW)?;
        }
        let resident = ear.bytes + llm.bytes + dit.bytes + size(&role(files, "vae")?);
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("{ARCH} on {} in {load_s:.0} s ({:.1} GiB of weights)", gpu.name, resident as f64 / (1u64 << 30) as f64));
        let tiled = o.setting("NS_AUK_TILES").is_none_or(|v| v != "0");
        let keep = o.setting("NS_AUK_CACHE").and_then(|v| v.parse().ok()).unwrap_or(8);
        Ok(Auk { ops, tok, thinker, ear, llm, dit, vae, fusion, resident, loaded: Instant::now(), load_s, tiled, keep, cache: Mutex::new(Cache::default()) })
    }

    /// The request's recording, instruction and length
    pub fn plan(&self, req: &AudioRequest) -> Result<Plan> {
        let text = req.prompt.trim();
        if text.is_empty() {
            return Err(Error("the text is empty".into()));
        }
        let d = self.defaults();
        let speed: f32 = match req.extra.get("speed") {
            Some(v) => v.parse().map_err(|_| Error(format!("speed: {v}?")))?,
            None => 1.0,
        };
        if req.voice.as_deref().is_some_and(|v| !v.is_empty()) {
            return Err(Error("voice: AuK has no built-in voices (send a recording, or describe the voice in instructions)".into()));
        }
        let (wav24, wav16, ref_text, ref_s) = match &req.reference {
            None => (Vec::new(), Vec::new(), None, 0.0),
            Some(r) => {
                if req.instructions.as_deref().is_some_and(|i| !i.trim().is_empty()) {
                    return Err(Error("instructions: a recording is cloned as it is; a description makes a voice without one (send either)".into()));
                }
                let cap = |v: Vec<f32>, rate: u32| {
                    let max = (MAX_REF_SECONDS * rate as f32) as usize;
                    v[..v.len().min(max)].to_vec()
                };
                let w16 = cap(resample(&r.samples, r.rate, ear::RATE), ear::RATE);
                let mut w24 = cap(resample(&r.samples, r.rate, RATE), RATE);
                // the reference's latents: a whole number of hops (the remainder, under 20 ms, dropped)
                w24.truncate(w24.len() / vae::HOP * vae::HOP);
                if w24.len() < RATE as usize / 2 || w16.len() < ear::RATE as usize / 2 {
                    return Err(Error("the recording is shorter than half a second".into()));
                }
                let s = w24.len() as f32 / RATE as f32;
                (w24, w16, r.text.clone(), s)
            }
        };
        let lg = gen_latents(req.seconds, text, if wav24.is_empty() { None } else { Some((ref_s, ref_text.as_deref())) }, speed);
        let max = (d.max_seconds * LPS) as usize;
        if lg > max {
            return Err(Error(format!("{:.0} s is more than the {:.0} s it makes", lg as f32 / LPS, d.max_seconds)));
        }
        Ok(Plan { instruction: instruction(text, !wav24.is_empty(), req.instructions.as_deref()), wav24, wav16, lg })
    }

    /// The prompt's ids: ahead of the audio rows, the rows (`n` of them), after
    pub fn prompt_ids(&self, instruction: &str, n_audio: usize) -> (Vec<u32>, usize, Vec<u32>) {
        let (head, tail) = chat_parts(instruction, n_audio > 0);
        (self.tok.encode(&head), n_audio, if tail.is_empty() { Vec::new() } else { self.tok.encode(&tail) })
    }

    /// The prompt's rows [l, 2048] on the card: the embeddings of the ids, the audio tower's rows at the audio positions
    pub fn prompt_rows(&self, head: &[u32], audio: Option<&DevBuf>, n_audio: usize, tail: &[u32]) -> Result<(DevBuf, usize)> {
        let ids: Vec<u32> = head.iter().copied().chain(std::iter::repeat_n(self.tok.id("<|AUDIO|>").unwrap_or(0), n_audio)).chain(tail.iter().copied()).collect();
        let l = ids.len();
        let mut rows = Vec::with_capacity(l * llm::HIDDEN);
        for id in &ids {
            rows.extend(self.thinker.rows_f32("thinker.model.embed_tokens.weight", *id as usize, *id as usize + 1)?);
        }
        let x = DevBuf::from_f32(&self.ops.gpu, &rows)?;
        if let Some(a) = audio {
            x.copy_within(head.len() * llm::HIDDEN * 4, a, 0, n_audio * llm::HIDDEN * 4)?;
        }
        Ok((x, l))
    }

    /// The text encoder's fused rows for an instruction (and a recording at 16 kHz): [l, 2048] on the card, and l
    pub fn text_rows(&self, instruction: &str, wav16: &[f32]) -> Result<(DevBuf, usize)> {
        let (audio, n) = if wav16.is_empty() {
            (None, 0)
        } else {
            let key = hash(wav16);
            let hit = self.cache.lock().unwrap_or_else(|e| e.into_inner()).audio.iter().find(|a| a.0 == key).map(|a| (a.1.clone(), a.2));
            match hit {
                Some((rows, n)) => (Some(rows), n),
                None => {
                    let mel = ear::log_mel(wav16);
                    let l = mel.len() / 128;
                    let rows = Arc::new(prof::timed(&self.ops.gpu, "tower", 0.0, || self.ear.encode(&self.ops, &mel, l))?);
                    let n = ear::audio_tokens(l);
                    if self.keep > 0 {
                        keep(&mut self.cache.lock().unwrap_or_else(|e| e.into_inner()).audio, (key, rows.clone(), n), self.keep);
                    }
                    (Some(rows), n)
                }
            }
        };
        let (head, n, tail) = self.prompt_ids(instruction, n);
        let (x, l) = prof::timed(&self.ops.gpu, "prompt rows", 0.0, || self.prompt_rows(&head, audio.as_deref(), n, &tail))?;
        let (fused, _) = prof::timed(&self.ops.gpu, "thinker", 0.0, || self.llm.encode(&self.ops, &x, l, &self.fusion, &[]))?;
        Ok((fused, l))
    }

    /// The recording's normalised latents [t, 64] (a draw from the encoder's distribution: `eps` [64, t], or seeded)
    pub fn reference_latents(&self, wav24: &[f32], eps: Option<&[f32]>, seed: u64) -> Result<Vec<f32>> {
        if wav24.is_empty() {
            return Ok(Vec::new());
        }
        let key = hash(wav24);
        let hit = self.cache.lock().unwrap_or_else(|e| e.into_inner()).stats.iter().find(|a| a.0 == key).map(|a| a.1.clone());
        let stats = match hit {
            Some(s) => s,
            None => {
                let s = Arc::new(if self.tiled { self.vae.encode_tiled(&self.ops, wav24)? } else { self.vae.encode(&self.ops, wav24)? });
                if self.keep > 0 {
                    keep(&mut self.cache.lock().unwrap_or_else(|e| e.into_inner()).stats, (key, s.clone()), self.keep);
                }
                s
            }
        };
        let (mean, log_std) = (&stats.0, &stats.1);
        let t = wav24.len() / vae::HOP;
        let drawn: Vec<f32>;
        let eps = match eps {
            Some(e) => e,
            None => {
                let mut rng = Rng::new(seed ^ 0x51);
                drawn = (0..vae::LATENT * t).map(|_| rng.normal()).collect();
                &drawn
            }
        };
        Ok(vae::normalised_latents(mean, log_std, eps, &self.vae.global_mean, &self.vae.global_log_std, t))
    }
}

impl AudioEngine for Auk {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: 0.0, max_seconds: MAX_SECONDS, steps: 32, cfg: 2.0, rate: RATE }
    }
    fn speech(&self) -> Option<Speech> {
        Some(Speech { voices: Vec::new(), languages: Vec::new(), instructions: true, design: true, clone: true, clone_needs_text: false,
                      clone_takes_text: true, direction: false, events: Vec::new(), requires: None, enrolled: false, speakers: 1 })
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        // NS_AUK_REPEAT=N (debug): the request made N times, each timed on stderr (the first pays the kernels' first use)
        let n: usize = std::env::var("NS_AUK_REPEAT").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
        // NS_AUK_REPEAT_VARY=1: each earlier one a few latents longer with a recording a little shorter (so the last meets lengths and a recording it has not seen: a server's)
        let vary = std::env::var("NS_AUK_REPEAT_VARY").is_ok_and(|v| v == "1");
        let lg = if vary && n > 1 { self.plan(req)?.lg } else { 0 };
        for i in 1..n {
            let t = Instant::now();
            let mut r = req.clone();
            if vary {
                r.seconds = Some((lg + 11 * i) as f32 / LPS);
                // and a recording a little shorter each time (a new one: its own length and hash)
                if let Some(rf) = r.reference.as_mut() {
                    let cut = (i * 7000).min(rf.samples.len() / 2);
                    rf.samples.truncate(rf.samples.len() - cut);
                }
            }
            self.generate_once(&r, &mut |_| Ok(()))?;
            eprintln!("auk repeat {i}: {:.3} s", t.elapsed().as_secs_f64());
        }
        self.generate_once(req, progress)
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} on {} (half, {:.1} GiB of weights, loaded {:.0} s ago)", self.ops.gpu.name, self.resident as f64 / (1u64 << 30) as f64,
                     self.loaded.elapsed().as_secs_f64())]
    }
}

impl Auk {
    fn generate_once(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        let t0 = Instant::now();
        let d = self.defaults();
        let sway: f32 = match req.extra.get("sway") {
            Some(v) => v.parse().map_err(|_| Error(format!("sway: {v}?")))?,
            None => -1.0,
        };
        let plan = self.plan(req)?;
        let steps = req.steps.unwrap_or(d.steps).max(1) as usize;
        let cfg = req.cfg.unwrap_or(d.cfg);
        let step = |phase: &'static str, at: u32, of: u32, t0: &Instant| Step { phase, at, of, seconds: t0.elapsed().as_secs_f64() };
        progress(step("prompt", 0, 1, &t0))?;
        let tp = Instant::now();
        let (text, lc) = self.text_rows(&plan.instruction, &plan.wav16)?;
        let t_text = tp.elapsed().as_secs_f64();
        let reference = self.reference_latents(&plan.wav24, None, req.seed)?;
        if prof::any() {
            eprintln!("auk stages: text rows {t_text:.3} s ({lc} rows), reference latents {:.3} s", tp.elapsed().as_secs_f64() - t_text);
            for l in prof::table("prompt") {
                eprintln!("{l}");
            }
        }
        progress(step("prompt", 1, 1, &t0))?;
        let ctx = self.dit.context(&self.ops, &text, lc, &reference, plan.lg)?;
        let mut rng = Rng::new(req.seed);
        let noise: Vec<f32> = (0..plan.lg * vae::LATENT).map(|_| rng.normal()).collect();
        let grid = dit::time_grid(steps, if sway == 0.0 { None } else { Some(sway) });
        let x = self.dit.sample(&self.ops, &ctx, &noise, &grid, cfg, &mut |i, _| progress(step("flow", i as u32, steps as u32, &t0)))?;
        progress(step("decode", 0, 1, &t0))?;
        if prof::on() {
            for l in prof::table("flow") {
                eprintln!("{l}");
            }
        }
        let rows = x.to_f32()?;
        let lat = vae::denormalised_channels(&rows, &self.vae.global_mean, &self.vae.global_log_std);
        let samples = if self.tiled { self.vae.decode_tiled(&self.ops, &lat, plan.lg)? } else { self.vae.decode(&self.ops, &lat, plan.lg)? };
        progress(step("decode", 1, 1, &t0))?;
        if prof::on() {
            for l in prof::table("decode") {
                eprintln!("{l}");
            }
        }
        Ok(Audio { rate: RATE, channels: 1, samples })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chat_turn_is_the_templates() {
        let (head, tail) = chat_parts("Say it", true);
        assert_eq!(head, "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nSay it<|audio_bos|>");
        assert_eq!(tail, "<|audio_eos|><|im_end|>\n<|im_start|>assistant\n");
        let (h, t) = chat_parts("Say it", false);
        assert!(h.ends_with("Say it<|im_end|>\n<|im_start|>assistant\n") && t.is_empty());
    }

    #[test]
    fn instructions_follow_the_releases_wording() {
        assert_eq!(instruction("Hello.", true, None), "Say the following with the same voice: \"Hello.\"");
        assert!(instruction("Hello.", false, None).ends_with("|<no_prompt_audio>|"));
        let d = instruction("Hello.", false, Some("a calm old man"));
        assert!(d.starts_with("Say the following in the voice described here: \u{201c}a calm old man\u{201d}, and say: \u{201c}Hello.\u{201d}"));
        // a description with a recording is not used
        assert_eq!(instruction("Hello.", true, Some("x")), instruction("Hello.", true, None));
    }

    #[test]
    fn the_length_is_the_requests_or_guessed() {
        // 4 s: 200 latents
        assert_eq!(gen_latents(Some(4.0), "x", None, 1.0), 200);
        // from the transcript: 10 s for 20 bytes, 40 bytes of text -> 20 s -> 1000 latents
        assert_eq!(gen_latents(None, &"y".repeat(40), Some((10.0, Some(&"x".repeat(20)))), 1.0), 1000);
        assert_eq!(gen_latents(None, &"y".repeat(40), Some((10.0, Some(&"x".repeat(20)))), 2.0), 500);
        // from the text alone: 14 bytes a second
        assert_eq!(gen_latents(None, &"y".repeat(28), None, 1.0), 100);
        // bounded
        assert_eq!(gen_latents(Some(500.0), "x", None, 1.0), (MAX_SECONDS * LPS) as usize);
        assert_eq!(gen_latents(Some(0.01), "x", None, 1.0), 20);
    }

    #[test]
    fn resampling_keeps_the_length_ratio() {
        let x: Vec<f32> = (0..4800).map(|i| (i as f32 * 0.05).sin()).collect();
        assert_eq!(resample(&x, 48000, 16000).len(), 1600);
        assert_eq!(resample(&x, 16000, 16000).len(), 4800);
    }

    #[test]
    fn the_generator_is_seeded_and_roughly_normal() {
        let mut a = Rng::new(3);
        let mut b = Rng::new(3);
        let v: Vec<f32> = (0..4000).map(|_| a.normal()).collect();
        assert!(v.iter().zip((0..4000).map(|_| b.normal())).all(|(x, y)| *x == y));
        let mean = v.iter().sum::<f32>() / 4000.0;
        let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / 4000.0;
        assert!(mean.abs() < 0.08 && (var - 1.0).abs() < 0.1);
    }
}
