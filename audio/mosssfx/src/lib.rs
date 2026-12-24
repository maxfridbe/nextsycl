//! MOSS-SoundEffect v2.0 on SYCL (OpenMOSS / MOSS AI, Apache-2.0): sound effects from a description - a 1.3B Wan DiT
//! trained by flow matching over the latents of a DAC VAE (48 kHz mono, 50 frames a second), conditioned on Qwen3-1.7B's
//! hidden states of the prompt. Up to 30 seconds.
//!
//! ```text
//!   prompt -> sample.rs: "{prompt} duration: {s}s", cleaned -> Qwen3's tokens (at most 512)
//!          -> te.rs: the final normed hidden state [n, 2048], zero rows to 512 (the empty negative prompt: all zero)
//!   noise (torch's seeded CPU randn, [128, 1500]: always a 30 s latent, as the pipeline) -> 100 Euler steps of the
//!          flow-match schedule (shift 5) over dit.rs's velocity, guidance 4 against the empty prompt
//!   -> vae.rs: the frames asked for (and a margin) decoded to 48 kHz, cut to the seconds asked
//! ```
//!
//! The weights are the checkpoint's own files (OpenMOSS-Team/MOSS-SoundEffect-v2.0): the text encoder bfloat16 as
//! shipped, the DiT 16-bit from its float32 (half by default), the VAE float32. `check` compares the stages with the
//! reference's dumps (reference/mosssfx/ref.py: the package's own pipeline, float32 on the CPU).

pub mod check;
pub mod dit;
mod ffi;
pub mod nn;
pub mod sample;
pub mod te;
pub mod vae;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, LoadOptions, ModelFiles, Result, Step};
use nextsycl_core::Gpu;
use nextsycl_diffusion::kernels::{Dt, Nsd};
use nextsycl_tok::Tokenizer;

use crate::dit::{Context, Dit, CTX, IN, TEXT};
use crate::nn::Scratch;
use crate::te::{Config as TeConfig, TextEncoder};
use crate::vae::{Vae, HOP, RATE};

pub const ARCH: &str = "mosssfx";
pub const ROLES: &[&str] = &["transformer", "text_encoder*", "text_config", "tokenizer", "vae"];
/// latent frames a second
pub const FPS: usize = 50;
/// the latent the pipeline always denoises (max_inference_seconds 30: 1500 frames)
pub const MAX_SECONDS: f32 = 30.0;
pub const FRAMES: usize = 1500;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "negative", env: "", value: "TEXT", help: "the guidance's negative prompt (the pipeline's default: empty)", at: At::Request },
    EngineOption { name: "shift", env: "NS_MSFX_SHIFT", value: "5.0", help: "the flow-match schedule's shift (sigma_shift: s' = k s / (1 + (k - 1) s); 5: the model's)", at: At::Both },
    EngineOption { name: "duration-suffix", env: "NS_MSFX_SUFFIX", value: "1|0", help: "the prompt ends with \" duration: X.Xs\" as in training (on, as the pipeline)", at: At::Both },
    EngineOption { name: "decode-margin", env: "NS_MSFX_DECODE_MARGIN", value: "16|full", help: "latent frames past the seconds asked that the VAE decodes (its receptive field; full: the whole 30 s latent, as the pipeline)", at: At::Both },
    EngineOption { name: "te-dtype", env: "NS_MSFX_TE_DT", value: "f16|bf16", help: "the text encoder's matrices and products on the card (half, converted from the bfloat16 checkpoint: 14x closer to the reference; or bfloat16 as shipped)", at: At::Load },
    EngineOption { name: "dit-dtype", env: "NS_MSFX_DT", value: "f16|bf16|int8", help: "the DiT's matrices and products on the card (half; bfloat16 as the reference's autocast; or int8 rows for the step's products, Hadamard-turned, half activations: 1.1 GiB less on the card, 6x less exact, and measured no faster)", at: At::Load },
    EngineOption { name: "dit-kernels", env: "NS_MSFX_DIT_KERNELS", value: "silo|shared", help: "a DiT step on the silo's kernels (one q k v product, the GELU and gated residual adds fused into the products, the norms and rotary positions fused; half or int8) or the shared ones (a pass each)", at: At::Load },
    EngineOption { name: "attention", env: "NS_MSFX_ATTN", value: "flash|batch", help: "the DiT's self-attention through the flash kernel a branch at a time, or oneDNN's batched kernel (both branches at once, copied to its layout)", at: At::Load },
    EngineOption { name: "graph", env: "NS_MSFX_GRAPH", value: "0|1", help: "1: a DiT step recorded as a command graph once a request and replayed (needs the silo; measured no faster: the step is the card's work, its launches already hidden)", at: At::Load },
    EngineOption { name: "profile", env: "NS_MSFX_PROFILE", value: "", help: "where a DiT step's time goes (each part synced: slower; no graph), on stderr after each request", at: At::Load },
];

/// How the DiT runs, from the options (each default the fastest measured: docs/ports/moss-soundeffect.md); the silo's
/// parts only where the silo is there
fn plan(o: &LoadOptions, gpu: &Arc<Gpu>) -> Result<dit::Plan> {
    let get = |n: &str| o.setting(n).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    let (dt, int8) = match get("NS_MSFX_DT").as_deref() {
        None | Some("f16") => (Dt::F16, false),
        Some("bf16") => (Dt::BF16, false),
        Some("int8") => (Dt::F16, true),
        Some(v) => return Err(Error(format!("NS_MSFX_DT {v}: f16, bf16 or int8"))),
    };
    // SAFETY: the silo's own check on this card.
    let silo = ffi::silo().map_err(|e| Error(e.0))?.filter(|k| unsafe { (k.supported)(gpu.raw()) == 1 });
    // SAFETY: the silo's checks of what its step kernels take (plain functions of their arguments).
    let takes = silo.is_some_and(|k| unsafe {
        (k.linear_supported)(ffi::RESID, 0) == 1 && (k.linear_supported)(ffi::GELU, 1) == 1 && (k.ln_supported)(dit::DIM as i64) == 1
            && (k.rms_rope_supported)(dit::DIM as i64) == 1
    });
    let silo = silo.is_some();
    let kernels = match get("NS_MSFX_DIT_KERNELS").as_deref() {
        None | Some("silo") => takes && dt == Dt::F16,
        Some("shared") => false,
        Some(v) => return Err(Error(format!("NS_MSFX_DIT_KERNELS {v}: silo or shared"))),
    };
    let flash = match get("NS_MSFX_ATTN").as_deref() {
        None | Some("flash") => true,
        Some("batch") => false,
        Some(v) => return Err(Error(format!("NS_MSFX_ATTN {v}: flash or batch"))),
    };
    let graph = match get("NS_MSFX_GRAPH").as_deref() {
        Some("1") => silo,
        None | Some("0") => false,
        Some(v) => return Err(Error(format!("NS_MSFX_GRAPH {v}: 1 or 0"))),
    };
    Ok(dit::Plan { dt, int8, silo: kernels, flash, graph })
}

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "MOSS-SoundEffect v2.0 (sound effects from a description: a 1.3B Wan flow DiT over a DAC VAE, 48 kHz, up to 30 s)", roles: ROLES, load,
                options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    Ok(Box::new(MossSfx::load(files, gpus, o, log)?))
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// The checkpoint's directory as downloaded (OpenMOSS-Team/MOSS-SoundEffect-v2.0): its files by role
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    for (r, name) in [("transformer", "transformer/diffusion_pytorch_model.safetensors"), ("text_config", "text_encoder/config.json"),
                      ("tokenizer", "tokenizer/tokenizer.json"), ("vae", "vae/vae_128d_48k.pth"),
                      ("text_encoder-1", "text_encoder/model-00001-of-00002.safetensors"), ("text_encoder-2", "text_encoder/model-00002-of-00002.safetensors")] {
        let p = dir.join(name);
        if !p.is_file() {
            return Err(Error(format!("{}: no {name} (a MOSS-SoundEffect v2.0 checkpoint's directory)", dir.display())));
        }
        f.insert(r.into(), p);
    }
    Ok(f)
}

/// A request as the engine takes it
#[derive(Clone, Debug)]
pub struct Sfx {
    pub prompt: String,
    pub negative: String,
    pub seconds: f64,
    pub steps: usize,
    pub cfg: f32,
    pub shift: f32,
    pub suffix: bool,
    pub seed: u64,
    /// frames decoded past the seconds asked (None: the whole latent)
    pub margin: Option<usize>,
}

pub struct MossSfx {
    pub nsd: Nsd,
    pub gpu: Arc<Gpu>,
    pub te: TextEncoder,
    pub dit: Dit,
    pub vae: Vae,
    pub tok: Tokenizer,
    scratch: Mutex<Scratch>,
    settings: LoadOptions,
    loaded: Instant,
    load_s: f64,
}

/// The tokens of a text, at most the prompter's 512 (truncation)
pub fn tokens(tok: &Tokenizer, text: &str) -> Vec<u32> {
    let mut ids = tok.encode(text);
    ids.truncate(CTX);
    ids
}

impl MossSfx {
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<MossSfx> {
        let t0 = Instant::now();
        let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?.clone();
        let plan = plan(o, &gpu)?;
        let nsd = Nsd::new(&gpu)?;
        let tok = Tokenizer::from_hf_json(&role(files, "tokenizer")?).map_err(Error)?;
        let cfg_path = role(files, "text_config")?;
        let cfg = TeConfig::parse(&std::fs::read_to_string(&cfg_path).map_err(|e| Error(format!("{}: {e}", cfg_path.display())))?)?;
        if cfg.hidden != TEXT {
            return Err(Error(format!("{}: a text encoder of {} features (the DiT reads {TEXT})", cfg_path.display(), cfg.hidden)));
        }
        let shards = nextsycl_audio::shards(files, "text_encoder");
        if shards.is_empty() {
            return Err(Error(format!("{ARCH}: no text_encoder file")));
        }
        let te_dt = match o.setting("NS_MSFX_TE_DT").as_deref().map(str::trim) {
            None | Some("") | Some("f16") => Dt::F16,
            Some("bf16") => Dt::BF16,
            Some(v) => return Err(Error(format!("NS_MSFX_TE_DT {v}: bf16 or f16"))),
        };
        let te = TextEncoder::load(&shards, cfg, te_dt, &gpu)?;
        log(format!("{ARCH}: text encoder ({} layers) on {}: {:.2} GB", te.cfg.layers, gpu.name, te.bytes as f64 / 1e9));
        let mut dit = Dit::load(&role(files, "transformer")?, plan, &gpu)?;
        if o.setting("NS_MSFX_PROFILE").is_some_and(|v| !v.is_empty() && v != "0") {
            dit.profile = Some(Mutex::new((0, [0.0; dit::PARTS.len()])));
        }
        log(format!("{ARCH}: DiT ({} blocks; {}) {:.2} GB", dit.layers(), dit.describe(), dit.bytes as f64 / 1e9));
        let vae = Vae::load(&role(files, "vae")?, &gpu)?;
        log(format!("{ARCH}: VAE decoder {:.2} GB, convolutions on the {} kernels", vae.bytes as f64 / 1e9, vae.convs()));
        let load_s = t0.elapsed().as_secs_f64();
        Ok(MossSfx { nsd, gpu, te, dit, vae, tok, scratch: Mutex::new(Scratch::default()), settings: o.clone(), loaded: Instant::now(), load_s })
    }

    /// A request's settings: the request's, then its options, the load's settings, the model's defaults
    pub fn sfx(&self, req: &AudioRequest) -> Result<Sfx> {
        let d = self.defaults();
        let opt = |name: &str, env: &str| req.extra.get(name).cloned().or_else(|| if env.is_empty() { None } else { self.settings.setting(env) });
        let seconds = sample::round1(req.seconds.unwrap_or(d.seconds) as f64);
        if !(seconds > 0.0 && seconds <= MAX_SECONDS as f64) {
            return Err(Error(format!("seconds {seconds}: more than 0, at most {MAX_SECONDS}")));
        }
        let steps = req.steps.unwrap_or(d.steps) as usize;
        if !(1..=1000).contains(&steps) {
            return Err(Error(format!("steps {steps}: 1 to 1000")));
        }
        let cfg = req.cfg.unwrap_or(d.cfg);
        if !(0.0..=30.0).contains(&cfg) {
            return Err(Error(format!("cfg {cfg}: 0 to 30")));
        }
        let shift = match opt("shift", "NS_MSFX_SHIFT") {
            Some(s) => s.trim().parse::<f32>().ok().filter(|v| *v > 0.0 && *v <= 100.0).ok_or_else(|| Error(format!("shift {s}: a number above 0")))?,
            None => 5.0,
        };
        let suffix = !matches!(opt("duration-suffix", "NS_MSFX_SUFFIX").as_deref().map(str::trim), Some("0") | Some("false") | Some("off"));
        let margin = match opt("decode-margin", "NS_MSFX_DECODE_MARGIN").as_deref().map(str::trim) {
            None | Some("") => Some(16),
            Some("full") => None,
            Some(v) => Some(v.parse::<usize>().map_err(|_| Error(format!("decode-margin {v}: frames, or full")))?),
        };
        if req.prompt.trim().is_empty() {
            return Err(Error("no prompt: describe the sound".into()));
        }
        Ok(Sfx { prompt: req.prompt.clone(), negative: opt("negative", "").unwrap_or_default(), seconds, steps, cfg, shift, suffix, seed: req.seed, margin })
    }

    /// A context [512, 2048] for a text: its encoding, zero rows past it (the empty text: all zero)
    pub fn context_of(&self, s: &mut Scratch, text: &str) -> Result<(Vec<f32>, Vec<u32>)> {
        let ids = if text.trim().is_empty() { Vec::new() } else { tokens(&self.tok, text) };
        let mut ctx = self.te.encode(&self.nsd, s, &ids)?;
        ctx.resize(CTX * TEXT, 0.0);
        Ok((ctx, ids))
    }

    /// The latents [1500, 128] for a request from `noise`, reporting each step; `at_step` sees each step's input and
    /// velocities (a check)
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn denoise(&self, s: &mut Scratch, ctx: &Context, guided: bool, x: &mut [f32], sfx: &Sfx, t0: Instant, progress: &mut dyn FnMut(Step) -> Result<()>,
                   at_step: &mut dyn FnMut(usize, &[f32], &[f32]) -> Result<()>) -> Result<()> {
        let sig = sample::sigmas(sfx.steps, sfx.shift);
        let ts: Vec<f32> = sig.iter().map(|v| v * 1000.0).collect();
        let times = self.dit.times(&self.nsd, s, &ts)?;
        self.dit.new_request();
        let n = x.len();
        for (i, time) in times.iter().enumerate() {
            let v = self.dit.forward(&self.nsd, s, ctx, x, time, None)?;
            at_step(i, x, &v)?;
            let next = sig.get(i + 1).copied().unwrap_or(0.0);
            let ds = next - sig[i];
            if guided {
                let (vp, vn) = v.split_at(n);
                for j in 0..n {
                    let g = vn[j] + sfx.cfg * (vp[j] - vn[j]);
                    x[j] += g * ds;
                }
            } else {
                for j in 0..n {
                    x[j] += v[j] * ds;
                }
            }
            progress(Step { phase: "flow", at: i as u32 + 1, of: sfx.steps as u32, seconds: t0.elapsed().as_secs_f64() })?;
        }
        Ok(())
    }

    /// The waveform of the latents, cut to the request's seconds
    pub fn decode(&self, lat: &[f32], sfx: &Sfx) -> Result<Vec<f32>> {
        let samples = (RATE as f64 * sfx.seconds) as usize;
        let need = samples.div_ceil(HOP);
        let frames = match sfx.margin {
            Some(m) => (need + m).min(lat.len() / IN),
            None => lat.len() / IN,
        };
        let mut y = self.vae.decode(&self.nsd, &lat[..frames * IN])?;
        y.truncate(samples);
        Ok(y)
    }

    pub fn run(&self, sfx: &Sfx, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        let mut s = self.scratch.lock().map_err(|_| Error("the engine's scratch is poisoned".into()))?;
        let text = sample::prompt_text(&sfx.prompt, sfx.seconds, sfx.suffix);
        progress(Step { phase: "prompt", at: 0, of: 1, seconds: 0.0 })?;
        let (pos, _) = self.context_of(&mut s, &text)?;
        let guided = sfx.cfg != 1.0;
        let ctx = if guided {
            let neg = if sfx.negative.trim().is_empty() { vec![0f32; CTX * TEXT] } else { self.context_of(&mut s, &sample::prompt_text(&sfx.negative, sfx.seconds, false))?.0 };
            self.dit.context(&self.nsd, &mut s, &[&pos, &neg])?
        } else {
            self.dit.context(&self.nsd, &mut s, &[&pos])?
        };
        progress(Step { phase: "prompt", at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
        let mut x = sample::noise(sfx.seed, FRAMES);
        self.denoise(&mut s, &ctx, guided, &mut x, sfx, t0, progress, &mut |_, _, _| Ok(()))?;
        if let Some(p) = self.dit.profile_report() {
            eprintln!("{p}");
        }
        drop(ctx);
        progress(Step { phase: "decode", at: 0, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
        let y = self.decode(&x, sfx)?;
        progress(Step { phase: "decode", at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
        Ok(y)
    }
}

impl AudioEngine for MossSfx {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: 10.0, max_seconds: MAX_SECONDS, steps: 100, cfg: 4.0, rate: RATE }
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        let sfx = self.sfx(req)?;
        let samples = self.run(&sfx, progress)?;
        Ok(Audio { rate: RATE, channels: 1, samples })
    }
    fn report(&self) -> Vec<String> {
        let (w, s) = self.vae.silo_held();
        vec![format!("{ARCH} on {} (DiT {}, VAE on the {} kernels, its copies {:.2} GB + scratch {:.2} GB, loaded {:.0} s ago)", self.gpu.name,
                     if self.dit.dt == Dt::F16 { "half" } else { "bfloat16" }, self.vae.convs(), w as f64 / 1e9, s as f64 / 1e9, self.loaded.elapsed().as_secs_f64())]
    }
}
