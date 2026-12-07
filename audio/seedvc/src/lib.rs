//! Seed-VC's singing voice conversion on Intel Arc (SYCL): a recording's words, timing and melody re-sung in another voice, from a recording of
//! that voice (audio.styletransfer, the second converter beside CosyVoice3's). Plachta's Seed-VC f0-conditioned model at 44.1 kHz, its own
//! `inference.py` path:
//!
//! ```text
//!   source  -> whisper.rs: 16 kHz, Whisper-small's encoder (content, 50 frames a second)     -> rmvpe.rs: F0 (100 a second, RMVPE)
//!   target  -> the same content and F0, its 44.1 kHz 128-band mel (front.rs), its CAM++ style (192 numbers)
//!   dit.rs  -> the length regulator (content + F0 to the mel's 86.13 frames a second) -> the F0-conditioned DiT: Euler steps with guidance,
//!              [target | source] in one sequence, the target's mel as the prompt            -> the source's mel in the target's voice
//!   bigvgan.rs -> BigVGAN v2 44 kHz: mel -> speech; long sources in chunks of the DiT's 2,580-frame context, crossfaded over 16 frames
//! ```
//!
//! The weights are the checkpoints' own files (`nextsycl models pull seed-vc-sing`); GPL-3.0 (the card says what that asks of you). `check` compares
//! every stage with the reference's dumps (reference/seedvc/ref.py: Seed-VC's own code, float32 on the CPU, its noise recorded).
//!
//! Seed-VC shifts the source's pitch to the target's register on its own (`auto_f0_adjust`) and by `pitch_shift` semitones on top; the engine
//! offers both, the diffusion steps and the guidance rate as request options. The reference draws its noise from torch's generator; the engine
//! draws its own from the request's seed (the same request is the same sound) and a check teacher-forces the dumped noise.

pub mod bigvgan;
pub mod check;
pub mod dit;
pub mod dsp;
mod ffi;
pub mod front;
pub mod ops;
pub mod rmvpe;
pub mod whisper;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, ConvertRequest, Converter, Defaults, EngineOption, Error, Gpu, LoadOptions, ModelFiles, Reference, Result, Step};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_gguf::pth::Pth;
use nextsycl_speakerenc::{Campp, Tensor};

use crate::bigvgan::BigVgan;
use crate::dit::{Dit, Regulator, Src};
use crate::ops::Ops;
use crate::rmvpe::Rmvpe;
use crate::whisper::WhisperEncoder;

pub const ARCH: &str = "seedvc";
pub const ROLES: &[&str] = &["dit", "rmvpe", "campplus", "bigvgan", "whisper"];
/// the vocoder's rate, and the mel's hop
pub const RATE: u32 = 44100;
pub const HOP: usize = 512;
/// a source's length limit (the pitch network and the vocoder keep the whole clip's buffers on the card), a target's (the reference cuts it to 25 s)
pub const MAX_SOURCE_SECONDS: f64 = 120.0;
pub const MAX_TARGET_SECONDS: f64 = 25.0;
/// the DiT's context in frames (30 s), the crossfade between chunks
pub const CONTEXT: usize = RATE as usize / HOP * 30;
pub const OVERLAP: usize = 16;
pub const STEPS: usize = 30;
pub const CFG: f32 = 0.7;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "steps", env: "NS_SVC_STEPS", value: "30", help: "the diffusion's Euler steps (Seed-VC's demo uses 30; 10 is its command line's default)", at: At::Request },
    EngineOption { name: "cfg_rate", env: "NS_SVC_CFG", value: "0.7", help: "the guidance rate (inference_cfg_rate): 0 off, 0.7 the reference's", at: At::Request },
    EngineOption { name: "pitch_shift", env: "NS_SVC_PITCH_SHIFT", value: "0", help: "semitones to shift the melody by (-24 to 24), on top of the automatic register match", at: At::Request },
    EngineOption { name: "auto_f0_adjust", env: "NS_SVC_AUTO_F0", value: "true", help: "move the source's voiced pitch to the target's median (true), or keep the source's register (false: a pitch_shift then does what it says)", at: At::Request },
];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "Seed-VC singing voice conversion (a recording re-sung in another voice, 44.1 kHz)", roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(SeedVc::load(files, gpu, o, log)?))
}

/// splitmix64 and Box-Muller: the diffusion's noise from a seed
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x5eed_0000_0000_0044)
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

pub struct SeedVc {
    pub ops: Ops,
    pub nsd: Nsd,
    pub whisper: WhisperEncoder,
    pub rmvpe: Rmvpe,
    pub regulator: Regulator,
    pub dit: Dit,
    pub vocoder: BigVgan,
    pub spk: Campp,
    pub mel80: Vec<f32>,
    pub mel_rmvpe: Vec<f32>,
    pub mel_dit: Vec<f32>,
    /// what a target recording gives, by the recording's samples
    prompts: Mutex<HashMap<u64, Arc<Prompt>>>,
    loaded: Instant,
    load_s: f64,
    pub bytes: usize,
}

/// A target voice, prepared
pub struct Prompt {
    /// the target's mel [rows, 128] (time-major)
    pub mel: Vec<f32>,
    pub rows: usize,
    pub style: Vec<f32>,
    /// the length regulator's rows for the target [rows, 768] on the card
    pub cond: DevBuf,
    /// the median of its voiced log F0
    pub median_log_f0: Option<f64>,
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

fn hash(x: &[f32]) -> u64 {
    x.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100_0000_01b3))
}

/// torch.median's value: the lower of the two middle ones
pub fn median(v: &mut [f64]) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(v[(v.len() - 1) / 2])
}

/// The source's F0 in the target's register and by `semitones` more (Seed-VC's `auto_f0_adjust` and `adjust_f0_semitones`): every frame's
/// value, unvoiced ones near zero (e^log(1e-5))
pub fn shift_f0(f0: &[f64], target_median_log: Option<f64>, auto: bool, semitones: f64) -> Vec<f64> {
    let logs: Vec<f64> = f0.iter().map(|f| (f + 1e-5).ln()).collect();
    let mut voiced: Vec<f64> = f0.iter().zip(&logs).filter(|(f, _)| **f > 1.0).map(|(_, l)| *l).collect();
    let med = median(&mut voiced);
    f0.iter().zip(&logs).map(|(f, l)| {
        let mut v = *l;
        if *f > 1.0 {
            if let (true, Some(m), Some(t)) = (auto, med, target_median_log) {
                v = l - m + t;
            }
        }
        let mut out = v.exp();
        if semitones != 0.0 && *f > 1.0 {
            out *= 2f64.powf(semitones / 12.0);
        }
        out
    }).collect()
}

/// Seed-VC's crossfade of a chunk's head with the last chunk's tail over `overlap` samples (cos^2 fades)
pub fn crossfade(prev: &[f32], chunk: &mut [f32], overlap: usize) {
    let steps = |a: f64, b: f64| -> Vec<f64> { (0..overlap).map(|i| a + (b - a) * i as f64 / (overlap.max(2) - 1) as f64).collect() };
    let fade_out: Vec<f64> = steps(0.0, std::f64::consts::FRAC_PI_2).iter().map(|x| x.cos().powi(2)).collect();
    let fade_in: Vec<f64> = steps(std::f64::consts::FRAC_PI_2, 0.0).iter().map(|x| x.cos().powi(2)).collect();
    let tail = &prev[prev.len() - overlap.min(prev.len())..];
    for i in 0..overlap.min(chunk.len()).min(tail.len()) {
        chunk[i] = (chunk[i] as f64 * fade_in[i] + tail[i] as f64 * fade_out[i]) as f32;
    }
}

fn campp_tensors(path: &Path) -> Result<HashMap<String, Tensor>> {
    let p = Pth::open(path).map_err(|e| Error(e.0))?;
    let mut t = HashMap::new();
    for name in p.names() {
        if name.ends_with("num_batches_tracked") {
            continue;
        }
        let shape = p.tensor(name).map(|x| x.shape.clone()).unwrap_or_default();
        t.insert(name.clone(), Tensor { shape, data: p.f32(name).map_err(|e| Error(e.0))? });
    }
    Ok(t)
}

impl SeedVc {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<SeedVc> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("audio");
        let (dp, rp, cp, bp, wp) = (role(files, "dit")?, role(files, "rmvpe")?, role(files, "campplus")?, role(files, "bigvgan")?, role(files, "whisper")?);
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        // the DiT and the content encoder in half, the pitch network and the vocoder in float32, and the work (a 30 s window's buffers, the whole
        // clip's pitch network planes)
        let need = size(&dp) / 2 + size(&wp) / 3 + size(&rp) + size(&bp) + (3u64 << 30);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error(format!("{ARCH} needs about {:.1} GiB on {}; {:.1} GiB are free", need as f64 / (1u64 << 30) as f64, gpu.name, free as f64 / (1u64 << 30) as f64)));
        }
        let ops = Ops::new(gpu)?;
        let nsd = Nsd::new(gpu)?;
        let src = Src::open(&dp, "cfm.module.estimator.transformer.norm.norm.weight", &[])?;
        let dit = Dit::load(&ops, &src)?;
        let regulator = Regulator::load(&ops, &src)?;
        drop(src);
        let whisper = WhisperEncoder::load(&ops, gpu, &wp)?;
        let rmvpe = Rmvpe::load(&ops, &rp)?;
        let vocoder = BigVgan::load(&ops, &bp)?;
        let mut spk = Campp::from_state_dict(&campp_tensors(&cp)?)?;
        spk.attach_gpu(gpu)?;
        gpu.sync()?;
        let load_s = t0.elapsed().as_secs_f64();
        let bytes = dit.bytes() + whisper.bytes() + rmvpe.bytes() + vocoder.bytes();
        log(format!("{ARCH} on {} in {load_s:.0} s ({:.2} GiB of weights)", gpu.name, bytes as f64 / (1u64 << 30) as f64));
        Ok(SeedVc {
            ops,
            nsd,
            whisper,
            rmvpe,
            regulator,
            dit,
            vocoder,
            spk,
            mel80: front::mel_filters(16000.0, 400, 80, 0.0, 8000.0, false),
            mel_rmvpe: rmvpe::filters(),
            mel_dit: front::mel_filters(RATE as f64, 2048, 128, 0.0, RATE as f64 / 2.0, false),
            prompts: Mutex::new(HashMap::new()),
            loaded: Instant::now(),
            load_s,
            bytes,
        })
    }

    /// Whisper's encoder over one window of up to 30 s of 16 kHz speech: the frames the audio covers [n, 768]
    pub fn encode_window(&self, w16: &[f32]) -> Result<(Vec<f32>, usize)> {
        let feats = front::whisper_features(w16, &self.mel80);
        let h = self.whisper.run(&self.ops, &self.nsd, &feats)?;
        let n = (w16.len() / 320 + 1).min(whisper::FRAMES);
        Ok((h[..n * whisper::D].to_vec(), n))
    }

    /// The content frames of a recording of any length (Seed-VC's windows: 30 s, then 25 s steps with 5 s of context before each)
    pub fn content(&self, w16: &[f32]) -> Result<(Vec<f32>, usize)> {
        const WIN: usize = 16000 * 30;
        const CTX: usize = 16000 * 5;
        if w16.len() <= WIN {
            return self.encode_window(w16);
        }
        let (mut all, mut rows) = (Vec::new(), 0usize);
        let (mut buffer, mut at): (Vec<f32>, usize) = (Vec::new(), 0);
        while at < w16.len() {
            let chunk: Vec<f32> = if buffer.is_empty() {
                w16[at..(at + WIN).min(w16.len())].to_vec()
            } else {
                let mut c = buffer.clone();
                c.extend_from_slice(&w16[at..(at + WIN - CTX).min(w16.len())]);
                c
            };
            let (s, n) = self.encode_window(&chunk)?;
            let skip = if at == 0 { 0 } else { (50 * 5).min(n) };
            all.extend_from_slice(&s[skip * whisper::D..]);
            rows += n - skip;
            buffer = chunk[chunk.len().saturating_sub(CTX)..].to_vec();
            at += if at == 0 { WIN } else { chunk.len() - CTX };
        }
        Ok((all, rows))
    }

    /// RMVPE's F0 of 16 kHz speech, Hz per 10 ms (0: unvoiced)
    pub fn pitch(&self, w16: &[f32]) -> Result<Vec<f64>> {
        let (mel, frames) = front::mel_rmvpe(w16, &self.mel_rmvpe);
        if frames == 0 {
            return Err(Error("the recording is too short for the pitch network".into()));
        }
        let sal = self.rmvpe.salience(&self.ops, &self.nsd, &mel, frames)?;
        Ok(self.rmvpe.decode(&sal, frames, 0.03))
    }

    /// A target recording's mel, style, regulated content and register
    pub fn prompt(&self, r: &Reference) -> Result<Arc<Prompt>> {
        let key = hash(&r.samples) ^ r.rate as u64;
        if let Some(p) = self.prompts.lock().map_err(|_| Error("prompt cache".into()))?.get(&key) {
            return Ok(p.clone());
        }
        let keep = (MAX_TARGET_SECONDS * r.rate as f64) as usize;
        let s = &r.samples[..r.samples.len().min(keep)];
        let w44 = dsp::resample(s, r.rate, RATE);
        let w16 = dsp::resample(&w44, RATE, 16000);
        let (mel_cf, rows) = front::mel_dit(&w44, &self.mel_dit);
        if rows < 8 {
            return Err(Error("the target recording is too short (under a tenth of a second)".into()));
        }
        let mut mel = vec![0f32; rows * 128];
        for m in 0..128 {
            for t in 0..rows {
                mel[t * 128 + m] = mel_cf[m * rows + t];
            }
        }
        let fb = nextsycl_speakerenc::fbank(&w16);
        if fb.is_empty() {
            return Err(Error("the target recording is under 25 ms".into()));
        }
        let style = self.spk.embed_fbank(&fb, fb.len() / 80)?;
        let (content, n) = self.content(&w16)?;
        let f0 = self.pitch(&w16)?;
        let mut voiced: Vec<f64> = f0.iter().filter(|f| **f > 1.0).map(|f| (f + 1e-5).ln()).collect();
        let med = median(&mut voiced);
        let cond = self.regulator.run(&self.ops, &self.nsd, &content, n, &f0, rows)?;
        let p = Arc::new(Prompt { mel, rows, style, cond, median_log_f0: med });
        let mut cache = self.prompts.lock().map_err(|_| Error("prompt cache".into()))?;
        if cache.len() >= 8 {
            cache.clear();
        }
        cache.insert(key, p.clone());
        Ok(p)
    }

    /// The source converted to the prompt's voice (44.1 kHz samples). `w44` the source at 44.1 kHz
    #[allow(clippy::too_many_arguments)]
    pub fn sing(&self, w44: &[f32], p: &Prompt, o: &Opts, seed: u64, force_z: Option<&[f32]>, progress: &mut dyn FnMut(Step) -> Result<()>, t0: Instant) -> Result<Vec<f32>> {
        if !std::env::var("NS_SVC_TIMES").is_ok_and(|v| v == "1") {
            return self.sing_run(w44, p, o, seed, force_z, progress, t0);
        }
        // debug: the card's memory in use sampled while the work runs (its peak)
        let stop = std::sync::atomic::AtomicBool::new(false);
        let (r, peak) = std::thread::scope(|s| {
            let h = s.spawn(|| {
                let mut peak = 0u64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    if let Ok((total, Some(free))) = self.ops.gpu.memory() {
                        peak = peak.max(total.saturating_sub(free));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(15));
                }
                peak
            });
            let r = self.sing_run(w44, p, o, seed, force_z, progress, t0);
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            (r, h.join().unwrap_or(0))
        });
        eprintln!("{ARCH} vram: peak {:.2} GiB in use on the card during the run", peak as f64 / (1u64 << 30) as f64);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn sing_run(&self, w44: &[f32], p: &Prompt, o: &Opts, seed: u64, force_z: Option<&[f32]>, progress: &mut dyn FnMut(Step) -> Result<()>, t0: Instant) -> Result<Vec<f32>> {
        let w16 = dsp::resample(w44, RATE, 16000);
        let frames = w44.len() / HOP;
        if frames < 8 {
            return Err(Error("the source recording is too short (under a tenth of a second)".into()));
        }
        progress(Step { phase: "content", at: 0, of: 3, seconds: t0.elapsed().as_secs_f64() })?;
        let (content, n) = self.content(&w16)?;
        progress(Step { phase: "pitch", at: 1, of: 3, seconds: t0.elapsed().as_secs_f64() })?;
        let f0 = self.pitch(&w16)?;
        let shifted = shift_f0(&f0, p.median_log_f0, o.auto_f0, o.pitch_shift);
        let cond = self.regulator.run(&self.ops, &self.nsd, &content, n, &shifted, frames)?;
        let t_reg = t0.elapsed().as_secs_f64();
        if p.rows >= CONTEXT - OVERLAP {
            return Err(Error("the target voice fills the model's whole context: use a shorter recording".into()));
        }
        let window = CONTEXT - p.rows;
        let chunks = frames.div_ceil(window.saturating_sub(OVERLAP).max(1));
        let (mut out, mut prev): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
        let (mut done, mut chunk_no) = (0usize, 0usize);
        let mut rng = Rng::new(seed);
        let overlap_w = OVERLAP * HOP;
        let mut t_dit = 0f64;
        while done < frames {
            progress(Step { phase: "convert", at: (2 + chunk_no.min(chunks)) as u32, of: (3 + chunks) as u32, seconds: t0.elapsed().as_secs_f64() })?;
            let n = window.min(frames - done);
            let last = done + window >= frames;
            let l = p.rows + n;
            let cat = DevBuf::f32(&self.ops.gpu, l * dit::DIM)?;
            cat.copy_within(0, &p.cond, 0, p.rows * dit::DIM * 4)?;
            cat.copy_within(p.rows * dit::DIM * 4, &cond, done * dit::DIM * 4, n * dit::DIM * 4)?;
            let z: Vec<f32> = match force_z {
                Some(z) if chunk_no == 0 && z.len() == l * dit::MEL => z.to_vec(),
                _ => (0..l * dit::MEL).map(|_| rng.normal()).collect(),
            };
            let t1 = Instant::now();
            let (mel, rows) = self.dit.run(&self.ops, &self.nsd, &cat, &p.mel, &p.style, &z, o.steps, o.cfg, None)?;
            t_dit += t1.elapsed().as_secs_f64();
            let wav = self.vocoder.run(&self.ops, &mel, rows)?;
            let len = wav.len();
            if done == 0 {
                if last {
                    out = wav;
                    break;
                }
                out.extend_from_slice(&wav[..len - overlap_w]);
                prev = wav[len - overlap_w..].to_vec();
            } else if last {
                let mut w = wav;
                crossfade(&prev, &mut w, overlap_w);
                out.extend_from_slice(&w);
                break;
            } else {
                let mut w = wav[..len - overlap_w].to_vec();
                crossfade(&prev, &mut w, overlap_w);
                out.extend_from_slice(&w);
                prev = wav[len - overlap_w..].to_vec();
            }
            done += n - OVERLAP;
            chunk_no += 1;
        }
        if std::env::var("NS_SVC_TIMES").is_ok_and(|v| v == "1") {
            eprintln!("{ARCH} times: content+pitch+regulator {t_reg:.2} s, diffusion {t_dit:.2} s ({frames} frames, {} steps, {} chunks), total {:.2} s", o.steps, chunk_no + 1, t0.elapsed().as_secs_f64());
        }
        Ok(out)
    }
}

/// A request's options
#[derive(Clone, Debug)]
pub struct Opts {
    pub steps: usize,
    pub cfg: f32,
    pub pitch_shift: f64,
    pub auto_f0: bool,
}

impl Opts {
    pub fn parse(extra: &nextsycl_core::options::Given) -> Result<Opts> {
        let num = |k: &str, lo: f64, hi: f64, d: f64| -> Result<f64> {
            match extra.get(k) {
                Some(v) => v.trim().parse::<f64>().ok().filter(|x| x.is_finite() && (lo..=hi).contains(x)).ok_or_else(|| Error(format!("{k} {v}: a number from {lo} to {hi}"))),
                None => Ok(d),
            }
        };
        let auto = match extra.get("auto_f0_adjust").map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("true") | Some("1") | Some("yes") | Some("on") => true,
            Some("false") | Some("0") | Some("no") | Some("off") => false,
            Some(v) => return Err(Error(format!("auto_f0_adjust {v}: true or false"))),
        };
        let steps = num("steps", 1.0, 100.0, STEPS as f64)?;
        if steps.fract() != 0.0 {
            return Err(Error(format!("steps {steps}: a whole number from 1 to 100")));
        }
        Ok(Opts { steps: steps as usize, cfg: num("cfg_rate", 0.0, 3.0, CFG as f64)? as f32, pitch_shift: num("pitch_shift", -24.0, 24.0, 0.0)?, auto_f0: auto })
    }
}

impl AudioEngine for SeedVc {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: 30.0, max_seconds: MAX_SOURCE_SECONDS as f32, steps: STEPS as u32, cfg: CFG, rate: RATE }
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn converter(&self) -> Option<Converter> {
        Some(Converter { max_source_seconds: MAX_SOURCE_SECONDS, max_target_seconds: MAX_TARGET_SECONDS, rate: RATE })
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
        if secs > MAX_SOURCE_SECONDS {
            return Err(Error(format!("the source is {secs:.1} s; {MAX_SOURCE_SECONDS:.0} s are the most one request takes: cut it first")));
        }
        let o = Opts::parse(&req.extra)?;
        let p = self.prompt(&req.target)?;
        let w44 = dsp::resample(&req.source.samples, req.source.rate, RATE);
        let samples = self.sing(&w44, &p, &o, req.seed, None, progress, t0)?;
        progress(Step { phase: "done", at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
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
    for (role, name) in [("dit", "DiT_f0_44k.pth"), ("rmvpe", "rmvpe.pt"), ("campplus", "campplus_cn_common.bin"), ("bigvgan", "bigvgan/bigvgan_generator.pt"),
                         ("whisper", "whisper-small/model.safetensors")] {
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
    fn the_median_is_the_lower_middle_as_torchs() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0, 4.0]), Some(2.0));
        assert_eq!(median(&mut [5.0]), Some(5.0));
        assert_eq!(median(&mut []), None);
    }

    #[test]
    fn the_source_register_moves_to_the_targets_and_a_shift_is_semitones() {
        let f0 = [0.0, 200.0, 220.0, 240.0];
        let med = (220f64 + 1e-5).ln();
        // already at the target's median: voiced frames stay (within the 1e-5), the unvoiced stay near zero
        let s = shift_f0(&f0, Some(med), true, 0.0);
        assert!((s[2] - 220.0).abs() < 1e-3 && s[0] < 1e-4);
        // a target an octave up: the voiced frames double
        let up = shift_f0(&f0, Some(med + 2f64.ln()), true, 0.0);
        assert!((up[2] / 220.0 - 2.0).abs() < 1e-3);
        // no register match, 12 semitones: an octave
        let oct = shift_f0(&f0, Some(med), false, 12.0);
        assert!((oct[3] / 240.0 - 2.0).abs() < 1e-6 && oct[0] < 1e-3);
    }

    #[test]
    fn the_crossfade_blends_the_overlap_and_keeps_the_rest() {
        let prev = vec![1.0f32; 8];
        let mut chunk = vec![0.0f32; 12];
        crossfade(&prev, &mut chunk, 8);
        // the first sample is all the old chunk, the last of the overlap all the new
        assert!((chunk[0] - 1.0).abs() < 1e-6 && chunk[7].abs() < 1e-6 && chunk[8..].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn the_options_are_checked() {
        let mut m = nextsycl_core::options::Given::new();
        assert_eq!(Opts::parse(&m).unwrap().steps, STEPS);
        m.insert("pitch_shift".to_string(), "-5".to_string());
        m.insert("auto_f0_adjust".to_string(), "false".to_string());
        let o = Opts::parse(&m).unwrap();
        assert!(o.pitch_shift == -5.0 && !o.auto_f0);
        m.insert("pitch_shift".to_string(), "40".to_string());
        assert!(Opts::parse(&m).is_err());
        m.insert("pitch_shift".to_string(), "0".to_string());
        m.insert("steps".to_string(), "2.5".to_string());
        assert!(Opts::parse(&m).is_err());
    }

    #[test]
    fn a_recording_hashes_by_its_samples() {
        assert_eq!(hash(&[0.1, 0.2]), hash(&[0.1, 0.2]));
        assert_ne!(hash(&[0.1, 0.2]), hash(&[0.2, 0.1]));
    }
}
