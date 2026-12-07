//! Fun-CosyVoice3-0.5B's voice conversion on Intel Arc (SYCL): a source recording's words and timing re-spoken in another voice, from a
//! recording of that voice (audio.styletransfer). The model's `inference_vc`, without its language model:
//!
//! ```text
//!   source  -> front.rs: 16 kHz, Whisper's 128-band log mel -> tok.rs: the S3 speech tokenizer (25 tokens a second of 6,561)
//!   target  -> the same tokens, its 24 kHz 80-band mel, and its CAM++ speaker embedding (campplus.rs, 192 numbers)
//!   flow.rs -> [target tokens, source tokens] -> a flow-matching DiT (10 Euler steps, guidance 0.7) -> the source's mel in the target's voice
//!   hift.rs -> the HiFT vocoder: mel -> F0 -> harmonic source -> causal convolutions -> inverse STFT, 24 kHz
//! ```
//!
//! The weights are the checkpoint's own files (`nextsycl models pull cosyvoice3-vc`): speech_tokenizer_v3.onnx (the tokenizer, from its graph),
//! campplus.onnx (the speaker model), flow.pt, hift.pt. `check` compares the stages with the reference's dumps (reference/cosyvoice3/ref.py:
//! the model's own code, float32 on the CPU).
//!
//! The reference draws its noise from buffers fixed in the checkpoint's code (a normal table for the flow, uniform ones for the vocoder's
//! source); the engine draws its own from the request's seed, so the same request is the same sound and a check teacher-forces the dumped buffers.
//! It does not speak text: `generate` is refused.

pub mod campplus;
pub mod check;
pub mod dsp;
mod ffi;
pub mod flow;
pub mod front;
pub mod hift;
pub mod onnx;
pub mod ops;
pub mod pth;
pub mod tok;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, ConvertRequest, Converter, Defaults, EngineOption, Error, Gpu, LoadOptions, ModelFiles, Reference, Result, Step};
use nextsycl_diffusion::kernels::Nsd;

use crate::campplus::CamPlus;
use crate::flow::Flow;
use crate::hift::Hift;
use crate::ops::Ops;
use crate::tok::SpeechTokenizer;

pub const ARCH: &str = "cosyvoice3";
pub const ROLES: &[&str] = &["tokenizer", "campplus", "flow", "hift"];
/// the vocoder's rate
pub const RATE: u32 = 24000;
/// the tokenizer takes 30 s of speech at most (Whisper's window)
pub const MAX_SECONDS: f64 = 30.0;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "steps", env: "NS_CV_STEPS", value: "10", help: "the flow's Euler steps (the checkpoint's 10)", at: At::Request },
];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "Fun-CosyVoice3 0.5B voice conversion (a recording re-spoken in another voice, 24 kHz)", roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(CosyVoice::load(files, gpu, o, log)?))
}

/// splitmix64 and Box-Muller: the flow's noise from a seed
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x636f_7379_0000_0003)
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

pub struct CosyVoice {
    pub ops: Ops,
    pub nsd: Nsd,
    pub tok: SpeechTokenizer,
    pub flow: Flow,
    pub hift: Hift,
    pub spk: CamPlus,
    mel80: Vec<f32>,
    mel128: Vec<f32>,
    /// what a target recording gives (its tokens, mel, speaker), by the recording's samples
    prompts: Mutex<HashMap<u64, Arc<Prompt>>>,
    loaded: Instant,
    load_s: f64,
    pub bytes: usize,
}

/// A target voice, prepared
pub struct Prompt {
    pub tokens: Vec<i32>,
    /// the 24 kHz mel [rows, 80]
    pub feat: Vec<f32>,
    pub spk: Vec<f32>,
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

fn hash(x: &[f32]) -> u64 {
    x.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

impl CosyVoice {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<CosyVoice> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("audio");
        let (tp, cp, fp, hp) = (role(files, "tokenizer")?, role(files, "campplus")?, role(files, "flow")?, role(files, "hift")?);
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        // the tokenizer in float32, the flow in half, the vocoder in float32, and the work (a 30 s clip's buffers)
        let need = size(&tp) + size(&fp) / 2 + size(&hp) + (2u64 << 30);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error(format!("{ARCH} needs about {:.1} GiB on {}; {:.1} GiB are free", need as f64 / (1u64 << 30) as f64, gpu.name, free as f64 / (1u64 << 30) as f64)));
        }
        let ops = Ops::new(gpu)?;
        let nsd = Nsd::new(gpu)?;
        let graph = onnx::parse(&std::fs::read(&tp).map_err(|e| Error(format!("{}: {e}", tp.display())))?)?;
        let tok = SpeechTokenizer::load(&ops, &graph)?;
        drop(graph);
        let flow = Flow::load(&ops, &fp)?;
        let hift = Hift::load(&ops, &hp)?;
        let mut spk = CamPlus::parse(&std::fs::read(&cp).map_err(|e| Error(format!("{}: {e}", cp.display())))?)?;
        spk.attach(gpu, log)?;
        gpu.sync()?;
        let load_s = t0.elapsed().as_secs_f64();
        let bytes = tok.bytes() + flow.bytes() + hift.bytes();
        log(format!("{ARCH} on {} in {load_s:.0} s ({:.2} GiB of weights)", gpu.name, bytes as f64 / (1u64 << 30) as f64));
        Ok(CosyVoice {
            ops,
            nsd,
            tok,
            flow,
            hift,
            spk,
            mel80: front::mel_filters(24000.0, 1920, 80, 0.0, 12000.0),
            mel128: front::mel_filters(16000.0, 400, 128, 0.0, 8000.0),
            prompts: Mutex::new(HashMap::new()),
            loaded: Instant::now(),
            load_s,
            bytes,
        })
    }

    /// The speech tokens of 16 kHz samples
    pub fn tokens(&self, w16: &[f32]) -> Result<Vec<i32>> {
        let (mel, frames) = front::whisper_mel(w16, &self.mel128);
        if frames < 4 {
            return Err(Error("the recording is too short (under 0.1 s)".into()));
        }
        self.tok.tokens(&self.ops, &self.nsd, &mel, frames)
    }

    /// A target recording's tokens, 24 kHz mel and speaker embedding
    pub fn prompt(&self, r: &Reference) -> Result<Arc<Prompt>> {
        let key = hash(&r.samples) ^ r.rate as u64;
        if let Some(p) = self.prompts.lock().map_err(|_| Error("prompt cache".into()))?.get(&key) {
            return Ok(p.clone());
        }
        let keep = (MAX_SECONDS * r.rate as f64) as usize;
        let s = &r.samples[..r.samples.len().min(keep)];
        let w16 = dsp::resample(s, r.rate, 16000);
        let w24 = dsp::resample(s, r.rate, 24000);
        let tokens = self.tokens(&w16)?;
        let (feat, rows) = front::matcha_mel(&w24, &self.mel80);
        if rows == 0 {
            return Err(Error("the target recording is too short".into()));
        }
        let fb = nextsycl_speakerenc::fbank(&w16);
        if fb.is_empty() {
            return Err(Error("the target recording is under 25 ms".into()));
        }
        let spk = self.spk.embed(&fb, fb.len() / 80)?;
        let p = Arc::new(Prompt { tokens, feat, spk });
        self.prompts.lock().map_err(|_| Error("prompt cache".into()))?.insert(key, p.clone());
        Ok(p)
    }

    /// The made mel [80, rows] on the card for source tokens in a prompt's voice, and the vocoder's speech from it
    pub fn speak(&self, src_tokens: &[i32], p: &Prompt, seed: u64, steps: usize) -> Result<Vec<f32>> {
        let mut all = p.tokens.clone();
        all.extend_from_slice(src_tokens);
        let emb = self.flow.embed_tokens(&all);
        let spk = self.flow.speaker(&p.spk);
        let mut rng = Rng::new(seed);
        let z: Vec<f32> = (0..2 * all.len() * flow::MEL).map(|_| rng.normal()).collect();
        let t0 = Instant::now();
        let (mel, rows) = self.flow.run(&self.ops, &self.nsd, &emb, &p.feat, &spk, &z, steps, None)?;
        let t1 = t0.elapsed().as_secs_f64();
        let wav = self.hift.run(&self.ops, &mel, rows, &|n, k| front_uniform(seed, n, k), None)?;
        if std::env::var("NS_CV_TIMES").is_ok_and(|v| v == "1") {
            eprintln!("{ARCH} times: flow {:.0} ms ({rows} frames, {steps} steps), vocoder {:.0} ms", t1 * 1e3, (t0.elapsed().as_secs_f64() - t1) * 1e3);
        }
        Ok(wav)
    }
}

fn front_uniform(seed: u64, n: usize, k: usize) -> f32 {
    front::uniform(seed, n, k)
}

impl AudioEngine for CosyVoice {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: MAX_SECONDS as f32, max_seconds: MAX_SECONDS as f32, steps: flow::STEPS as u32, cfg: flow::CFG, rate: RATE }
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn converter(&self) -> Option<Converter> {
        Some(Converter { max_source_seconds: MAX_SECONDS, max_target_seconds: MAX_SECONDS, rate: RATE })
    }
    fn generate(&self, _req: &AudioRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        Err(Error(format!("{ARCH} converts voices (audio.styletransfer); it does not speak text")))
    }
    fn convert(&self, req: &ConvertRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        let t0 = Instant::now();
        if req.source.samples.is_empty() || req.source.rate == 0 {
            return Err(Error("the source recording is empty".into()));
        }
        if req.target.samples.is_empty() || req.target.rate == 0 {
            return Err(Error("the target voice is empty".into()));
        }
        let secs = req.source.samples.len() as f64 / req.source.rate as f64;
        if secs > MAX_SECONDS {
            return Err(Error(format!("the source is {secs:.1} s; {MAX_SECONDS:.0} s fit in one piece: cut it first")));
        }
        progress(Step { phase: "tokens", at: 0, of: 3, seconds: 0.0 })?;
        let w16 = dsp::resample(&req.source.samples, req.source.rate, 16000);
        let src = self.tokens(&w16)?;
        progress(Step { phase: "voice", at: 1, of: 3, seconds: t0.elapsed().as_secs_f64() })?;
        let p = self.prompt(&req.target)?;
        progress(Step { phase: "convert", at: 2, of: 3, seconds: t0.elapsed().as_secs_f64() })?;
        let steps = match req.extra.get("steps") {
            Some(v) => v.parse::<usize>().ok().filter(|n| (1..=50).contains(n)).ok_or_else(|| Error(format!("steps {v}: a whole number from 1 to 50")))?,
            None => flow::STEPS,
        };
        let samples = self.speak(&src, &p, req.seed, steps)?;
        progress(Step { phase: "convert", at: 3, of: 3, seconds: t0.elapsed().as_secs_f64() })?;
        Ok(match req.out_rate.filter(|r| *r != RATE) {
            Some(r) => Audio { rate: r, channels: 1, samples: dsp::resample(&samples, RATE, r) },
            None => Audio { rate: RATE, channels: 1, samples },
        })
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} on {} ({:.2} GiB of weights, loaded {:.0} s ago)", self.ops.gpu.name, self.bytes as f64 / (1u64 << 30) as f64, self.loaded.elapsed().as_secs_f64())]
    }
}

/// A checkpoint's directory as downloaded: its files by role
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    for (role, name) in [("tokenizer", "speech_tokenizer_v3.onnx"), ("campplus", "campplus.onnx"), ("flow", "flow.pt"), ("hift", "hift.pt")] {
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
