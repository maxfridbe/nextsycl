//! Inworld's Voice Isolator on SYCL (inworld/voice-isolator, Apache-2.0): a recording's voice taken from its
//! background at 48 kHz, offline (the two-sided checkpoint, denoiser.safetensors: 64.0M parameters) or as a stream
//! renders it (the causal realtime checkpoint, denoiser_realtime.safetensors: 58.2M, look-ahead 0 / 20 / 40 ms).
//!
//! ```text
//!   samples (any rate) -> dsp.rs: kaiser_best to 48 kHz, mono
//!   offline: 8 s chunks overlapping by 2 s (the checkpoint's) -> each: the STFT (n_fft 2048, hop 480, reflect padded)
//!            -> model.rs: 46 band tokens a frame (width 512), 7 blocks, per-band heads -> the bounded complex mask and
//!            residual of every bin -> the inverse STFT, added to the chunk -> the chunks crossfaded
//!   stream:  the clip's frames (zero padded) in lanes of 6 s windows with 2 s crossfades, as the package's stream
//!            runs them (each lane's attention starts empty, its time Mamba from the previous lane's states); the
//!            decoder's outputs blended over each crossfade, read the look-ahead later, overlap-added
//!   -> back to the recording's rate and length; background = the recording - the voice
//! ```
//!
//! `check` compares each stage with the reference's dumps (reference/voiceisolator/ref.py: the package itself on the
//! CPU in float32).

pub mod check;
pub mod dsp;
mod ffi;
pub mod model;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, IsolateRequest, Isolated, Isolator, LoadOptions, ModelFiles,
                     Result, Step};
use nextsycl_core::Gpu;

use crate::dsp::Pad;
use crate::model::Model;

/// The architecture this engine serves (a registry entry's "arch")
pub const ARCH: &str = "voice-isolator";

/// The files it needs, by role: the checkpoint (its architecture in its metadata)
pub const ROLES: &[&str] = &["model"];

/// The package's stream defaults (isolator.py): 6 s attention windows with 2 s crossfades
pub const STREAM_WINDOW_FRAMES: usize = 600;
pub const STREAM_CROSSFADE_FRAMES: usize = 200;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "chunks", env: "NS_VI_CHUNKS", value: "N",
                   help: "offline chunks (8 s each) run together in one pass (default 1: one keeps the card busy; more take 1.7 GiB each, held to half the free memory)", at: At::Both },
    EngineOption { name: "precision", env: "NS_VI_PRECISION", value: "fp32|bf16x2|bf16",
                   help: "the products: bf16x2 (the default where the silo is: each float32 as two bfloat16 parts on XMX, 1.2x, voice within 1e-5 of float32's), fp32 (float32 on the vector units, the reference's numbers; the default without the silo) or bf16 (1.4x, within 1e-3; the package's own CUDA default is bfloat16 autocast)",
                   at: At::Both },
    EngineOption { name: "threads", env: "NS_VI_THREADS", value: "N", help: "host threads for the STFT, its inverse and the resampling (default: the CPUs, at most 16)",
                   at: At::Both },
];

/// This engine's registry entry
pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "Voice Isolator (Inworld: a recording's voice and background at 48 kHz, offline or streamed)", roles: ROLES, load,
                options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(VoiceIsolator::load(files, gpu, o, log)?))
}

/// A checkpoint's directory as downloaded: its files by role (the offline file, else the realtime one)
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    for name in ["denoiser.safetensors", "denoiser_realtime.safetensors"] {
        if dir.join(name).is_file() {
            f.insert("model".into(), dir.join(name));
            return Ok(f);
        }
    }
    Err(Error(format!("{}: no denoiser.safetensors or denoiser_realtime.safetensors", dir.display())))
}

pub struct VoiceIsolator {
    pub model: Model,
    settings: LoadOptions,
    load_s: f64,
    path: PathBuf,
}

impl VoiceIsolator {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<VoiceIsolator> {
        let t0 = Instant::now();
        let path = files.get("model").cloned().ok_or_else(|| Error(format!("{ARCH}: no model file")))?;
        let model = Model::load(&path, gpu, log)?;
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("voice-isolator: loaded in {load_s:.1} s"));
        Ok(VoiceIsolator { model, settings: o.clone(), load_s, path })
    }

    fn opt(&self, req: &IsolateRequest, name: &str, env: &str) -> Option<String> {
        req.extra.get(name).cloned().or_else(|| self.settings.setting(env))
    }

    fn threads(&self, req: &IsolateRequest) -> usize {
        self.opt(req, "threads", "NS_VI_THREADS").and_then(|v| v.trim().parse().ok()).filter(|n| *n > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16))
    }

    /// The look-ahead in frames a request asks for: one of the checkpoint's trained positions (and its index)
    pub fn lookahead(&self, ms: Option<u32>) -> Result<(usize, usize)> {
        let c = &self.model.cfg;
        let frame_ms = c.hop as f64 * 1000.0 / c.rate as f64;
        let frames = match ms {
            Some(ms) => {
                let f = ms as f64 / frame_ms;
                if (f - f.round()).abs() > 1e-6 {
                    return Err(Error(format!("lookahead_ms {ms}: a whole number of {frame_ms} ms frames ({})", self.lookahead_list())));
                }
                f.round() as usize
            }
            None => c.lookahead,
        };
        if c.lookahead_choices.is_empty() {
            return if frames == c.lookahead { Ok((frames, 0)) } else { Err(Error(format!("this checkpoint streams with {} ms of look-ahead only", c.lookahead as f64 * frame_ms))) };
        }
        let i = c.lookahead_choices.iter().position(|x| *x == frames)
            .ok_or_else(|| Error(format!("lookahead_ms {}: this checkpoint was trained at {}", frames as f64 * frame_ms, self.lookahead_list())))?;
        Ok((frames, i))
    }

    fn lookahead_list(&self) -> String {
        let c = &self.model.cfg;
        let frame_ms = c.hop as f64 * 1000.0 / c.rate as f64;
        let v: Vec<String> = c.lookahead_choices.iter().map(|f| format!("{} ms", *f as f64 * frame_ms)).collect();
        v.join(", ")
    }

    /// The voice of 48 kHz mono audio, offline: the chunks of the render, `per` at a time on the card
    pub fn offline(&self, a: &[f32], chunk_s: f64, overlap_s: f64, req: &IsolateRequest, progress: &mut dyn FnMut(Step) -> Result<()>, t0: Instant)
                   -> Result<Vec<f32>> {
        let c = &self.model.cfg;
        let (chunk, overlap) = c.chunk_samples(chunk_s, overlap_s);
        if chunk < c.hop || chunk < c.n_fft {
            return Err(Error(format!("chunk_seconds {chunk_s}: at least one {} ms window", c.n_fft * 1000 / c.rate as usize)));
        }
        let n = a.len();
        let wins = dsp::windows(n, chunk, overlap);
        let threads = self.threads(req);
        let len = wins[0].1.len();
        let frames = len / c.hop + 1;
        let per = self.per_pass(req, frames)?;
        let window = dsp::hann(c.n_fft);
        let bins = c.bins();
        let mut out = vec![0f32; n];
        let mut weight = vec![0f32; n];
        let total = wins.len() as u32;
        let profile = std::env::var("NS_VI_PROFILE").is_ok_and(|v| v == "1");
        let mut host = [0f64; 3];
        for (gi, group) in wins.chunks(per).enumerate() {
            progress(Step { phase: "isolate", at: (gi * per) as u32, of: total, seconds: t0.elapsed().as_secs_f64() })?;
            let pad = if len > c.n_fft / 2 { Pad::Reflect } else { Pad::Zero };
            let mut spec = Vec::with_capacity(group.len() * frames * bins * 2);
            let th = Instant::now();
            for (start, _) in group {
                spec.extend(dsp::stft(&a[*start..*start + len], 0, frames, c.n_fft, c.hop, &window, pad, threads));
            }
            host[0] += th.elapsed().as_secs_f64();
            let th = Instant::now();
            let raw = self.model.forward(&spec, group.len(), frames, 0, None, None, None)?;
            host[1] += th.elapsed().as_secs_f64();
            let th = Instant::now();
            for (j, (start, w)) in group.iter().enumerate() {
                let s = &spec[j * frames * bins * 2..(j + 1) * frames * bins * 2];
                let r = &raw[j * frames * bins * 4..(j + 1) * frames * bins * 4];
                let delta = dsp::istft(&dsp::correction(r, s, c.bound), frames, c.n_fft, c.hop, &window, len, threads);
                for i in 0..len {
                    // the chunk's voice (its audio + the change), weighted (enhance's out += self(chunk) * w)
                    let v = a[start + i] + delta[i];
                    out[start + i] += v * w[i];
                    weight[start + i] += w[i];
                }
            }
            host[2] += th.elapsed().as_secs_f64();
        }
        if profile {
            eprintln!("voice-isolator: {} chunks, {per} a pass: STFT {:.0} ms, passes {:.0} ms, correction + inverse + crossfade {:.0} ms", wins.len(), host[0] * 1e3,
                      host[1] * 1e3, host[2] * 1e3);
        }
        progress(Step { phase: "isolate", at: total, of: total, seconds: t0.elapsed().as_secs_f64() })?;
        if wins.len() > 1 {
            for (o, w) in out.iter_mut().zip(&weight) {
                *o /= w.max(1e-6);
            }
        }
        Ok(out)
    }

    /// Chunks a pass: one (measured on the B70: 1 chunk 4.01 s a minute at 2.2 GiB in use, 2 chunks 3.90 s at 3.9 GiB,
    /// 8 no faster - the card is busy with one), or the option's count, held to what half the card's free memory takes
    fn per_pass(&self, req: &IsolateRequest, frames: usize) -> Result<usize> {
        let want = self.opt(req, "chunks", "NS_VI_CHUNKS").and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n > 0).unwrap_or(1);
        if want == 1 {
            return Ok(1);
        }
        let free = self.model.gpu.free_or_guess()?;
        let one = self.model.work_bytes(1, frames).max(1);
        Ok(want.min(((free / 2) / one).max(1) as usize))
    }

    /// The voice of 48 kHz mono audio as the package's stream renders it (isolator.py's _stream_render with its
    /// default windows): the decoder's outputs of every frame, lane by lane, blended over the crossfades and read
    /// `lookahead` frames later, then overlap-added. Returns the voice and the blended outputs [frames, bins, 4]
    pub fn stream(&self, a: &[f32], lookahead: (usize, usize), req: &IsolateRequest, progress: &mut dyn FnMut(Step) -> Result<()>, t0: Instant)
                  -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.model.cfg;
        let (n_fft, hop, bins) = (c.n_fft, c.hop, c.bins());
        let threads = self.threads(req);
        let window = dsp::hann(n_fft);
        let n = a.len();
        let frames = n / hop + 1;
        let spec = dsp::stft(a, 0, frames, n_fft, hop, &window, Pad::Zero, threads);
        let (wf, xf) = (STREAM_WINDOW_FRAMES, STREAM_CROSSFADE_FRAMES);
        let lane_start = |k: usize| if k == 0 { 0 } else { k * wf - xf };
        let lanes = (0..).take_while(|k| lane_start(*k) < frames).count();
        let cell = bins * 4;
        let mut raw = vec![0f32; frames * cell];
        let carry = [self.model.carry()?, self.model.carry()?];
        let mut prev: Option<Vec<f32>> = None;
        for k in 0..lanes {
            progress(Step { phase: "stream", at: k as u32, of: lanes as u32, seconds: t0.elapsed().as_secs_f64() })?;
            let (s, e) = (lane_start(k), ((k + 1) * wf).min(frames));
            let next = lane_start(k + 1);
            // the states after the frame before the next lane's crossfade, which that lane starts from
            let keep = (next < frames).then(|| (&carry[(k + 1) % 2], next - 1 - s));
            let from = (k > 0).then(|| &carry[k % 2]);
            let out = self.model.forward(&spec[s * bins * 2..e * bins * 2], 1, e - s, lookahead.1, from, keep, None)?;
            for f in s..e {
                let mine = &out[(f - s) * cell..(f - s + 1) * cell];
                let dst = &mut raw[f * cell..(f + 1) * cell];
                if k > 0 && f < k * wf {
                    // the crossfade into this lane: the previous lane's output blended with this one's
                    let p = prev.as_ref().expect("the lane before");
                    let ps = lane_start(k - 1);
                    let w = (((f - s + 1) as f32) / xf as f32).clamp(0.0, 1.0);
                    let theirs = &p[(f - ps) * cell..(f - ps + 1) * cell];
                    for i in 0..cell {
                        dst[i] = theirs[i] * (1.0 - w) + mine[i] * w;
                    }
                } else {
                    dst.copy_from_slice(mine);
                }
            }
            prev = Some(out);
        }
        progress(Step { phase: "stream", at: lanes as u32, of: lanes as u32, seconds: t0.elapsed().as_secs_f64() })?;
        // read ahead (the last frame serves those past it), the correction, each frame's inverse, overlap-added
        let la = lookahead.0;
        let mut ahead = vec![0f32; frames * cell];
        for f in 0..frames {
            let src = (f + la).min(frames - 1);
            ahead[f * cell..(f + 1) * cell].copy_from_slice(&raw[src * cell..(src + 1) * cell]);
        }
        let delta = dsp::correction(&ahead, &spec, c.bound);
        let fr = dsp::inverse_frames(&delta, frames, n_fft, &window, threads);
        let half = n_fft / 2;
        let total = (frames - 1) * hop + n_fft;
        let (mut ola, mut env) = (vec![0f32; total], vec![0f32; total]);
        for f in 0..frames {
            for j in 0..n_fft {
                ola[f * hop + j] += fr[f * n_fft + j];
                env[f * hop + j] += window[j] * window[j];
            }
        }
        let voice = (0..n).map(|i| a[i] + ola[i + half] / env[i + half].max(1e-11)).collect();
        Ok((voice, raw))
    }
}

impl AudioEngine for VoiceIsolator {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: 0.0, max_seconds: 3600.0, steps: 1, cfg: 1.0, rate: self.model.cfg.rate }
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, _req: &AudioRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        Err(Error(format!("{ARCH} makes no sound of its own: it takes a recording's voice from its background (audio.isolate)")))
    }
    fn isolator(&self) -> Option<Isolator> {
        let c = &self.model.cfg;
        let ms = |f: usize| (f * c.hop * 1000 / c.rate as usize) as u32;
        Some(if c.causal {
            let mut v: Vec<u32> = c.lookahead_choices.iter().map(|f| ms(*f)).collect();
            if v.is_empty() {
                v.push(ms(c.lookahead));
            }
            Isolator { lookahead_ms: v, default_lookahead_ms: Some(ms(c.lookahead)), chunk_seconds: None, overlap_seconds: None }
        } else {
            Isolator { lookahead_ms: Vec::new(), default_lookahead_ms: None, chunk_seconds: Some(c.chunk_seconds), overlap_seconds: Some(c.overlap_seconds) }
        })
    }
    fn isolate(&self, req: &IsolateRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Isolated> {
        let t0 = Instant::now();
        let c = &self.model.cfg;
        if req.samples.is_empty() || req.rate == 0 {
            return Err(Error("the audio is empty: there is nothing to isolate".into()));
        }
        if req.samples.iter().any(|x| !x.is_finite()) {
            return Err(Error("the audio contains NaN or infinite samples".into()));
        }
        let threads = self.threads(req);
        self.model.set_precision(self.opt(req, "precision", "NS_VI_PRECISION").as_deref().unwrap_or("").trim())?;
        let a = dsp::resample(&req.samples, req.rate, c.rate, threads);
        let (voice48, la) = if c.causal {
            if req.chunk_seconds.is_some() || req.overlap_seconds.is_some() {
                return Err(Error("chunk_seconds and overlap_seconds are the offline model's; a stream renders the whole clip".into()));
            }
            let la = self.lookahead(req.lookahead_ms)?;
            let ms = (la.0 * c.hop * 1000 / c.rate as usize) as u32;
            (self.stream(&a, la, req, progress, t0)?.0, Some(ms))
        } else {
            if req.lookahead_ms.is_some_and(|m| m > 0) {
                return Err(Error(format!("{}: an offline model has no look-ahead (the realtime model streams)", self.path.display())));
            }
            let chunk_s = req.chunk_seconds.unwrap_or(c.chunk_seconds);
            let overlap_s = req.overlap_seconds.unwrap_or(c.overlap_seconds);
            if !(chunk_s.is_finite() && overlap_s.is_finite() && chunk_s > 0.0 && overlap_s >= 0.0) {
                return Err(Error(format!("chunk_seconds {chunk_s}, overlap_seconds {overlap_s}: positive, finite seconds")));
            }
            (self.offline(&a, chunk_s, overlap_s, req, progress, t0)?, None)
        };
        // the answer at the rate asked for (the recording's own by default): the voice from the model's rate, the
        // background the recording at that rate less the voice
        let out = req.out_rate.filter(|r| *r > 0).unwrap_or(req.rate);
        let input = if out == req.rate { std::borrow::Cow::Borrowed(&req.samples[..]) } else { std::borrow::Cow::Owned(dsp::resample(&req.samples, req.rate, out, threads)) };
        let voice = dsp::fit(dsp::resample(&voice48, c.rate, out, threads), input.len());
        let background: Vec<f32> = input.iter().zip(&voice).map(|(x, v)| x - v).collect();
        Ok(Isolated { voice: Audio { rate: out, channels: 1, samples: voice }, background: Audio { rate: out, channels: 1, samples: background },
                      lookahead_ms: la })
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{}: {:.0} MiB of weights on {}", self.path.display(), self.model.weight_bytes as f64 / (1 << 20) as f64, self.model.gpu.name)]
    }
}
