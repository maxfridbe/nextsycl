//! NVIDIA Cosmos3-Nano on Intel Arc (SYCL): text to video with sound.
//!
//! ```text
//!   prompt -> the pipeline's templates + Qwen chat template -> ids (cond; the negative's: uncond)
//!   ids -> the understanding pathway, once a prompt (dit.rs): every layer's keys and values
//!   noise [48, T, h, w] and sound noise [64, S] (torch.randn's draws from the seed)
//!     -> UniPC (sched.rs) over the generation pathway's velocity (vision + sound tokens, full attention over the
//!        prompt's keys and their own), CFG over cond / uncond - on two cards, one pass each, side by side
//!   latents -> Wan2.2's VAE decoder (vae.rs) -> frames; sound latents -> the Oobleck decoder (snd.rs) -> 48 kHz stereo
//!   -> mp4 (H.264 + AAC)
//! ```
//!
//! The files: the transformer packed by `cosmos3pack` (int8 rows; docs/ports/cosmos3-nano.md), the VAE's and the sound
//! tokenizer's official safetensors, the text tokenizer's tokenizer.json. `check` compares each stage with
//! reference/cosmos3/ref.py's dumps.

pub mod dit;
pub mod pack;
mod ffi;
pub mod prompt;
pub mod sched;
pub mod snd;
pub mod vae;
pub mod worker;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::Picture;
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_tok::Tokenizer;
use nextsycl_video::{At, Clip, Defaults, EngineOption, Error, JobCtl, LoadOptions, ModelFiles, Progress, Result, Sampler, Schedule, VideoEngine,
                     VideoKind, VideoRequest};
use serde_json::{json, Value};

pub const ARCH: &str = "cosmos3";
/// the transformer's shards (by their index: the generation pathway exact), the video VAE (+ its config), the sound
/// tokenizer, the text tokenizer; the packed transformer (int8 rows: the prompt pathway) is the `denoiser` role or the
/// NS_C3_PACKED setting (a model card's made-locally part)
pub const ROLES: &[&str] = &["transformer-index", "vae", "audio-vae", "tokenizer"];

pub(crate) const GIB: f64 = (1u64 << 30) as f64;

/// The options it takes (`--opt-NAME`)
pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "cfg", env: "NS_C3_CFG", value: "X", help: "the guidance scale (default 6, the model card's; 1: one pass a step)", at: At::Both },
    EngineOption { name: "steps", env: "NS_C3_STEPS", value: "N", help: "the denoising steps when a request does not say (default 35, the model card's)", at: At::Both },
    EngineOption { name: "schedule", env: "NS_C3_SCHEDULE", value: "karras|flow",
                   help: "the sigmas: karras (the shipped scheduler config, 200 to 0.147; the default) or flow (linspace shifted by shift, the served defaults')",
                   at: At::Both },
    EngineOption { name: "shift", env: "NS_C3_SHIFT", value: "X", help: "the flow schedule's shift (default 10; karras ignores it, as diffusers does)", at: At::Both },
    EngineOption { name: "sound", env: "NS_C3_SOUND", value: "on|off", help: "make the clip's sound with it (default on)", at: At::Both },
    EngineOption { name: "gen", env: "NS_C3_GEN", value: "exact|int8",
                   help: "the generation pathway's weights: exact (the bfloat16 shards, when the card has them; the default) or int8 (the packed file's rows)",
                   at: At::Load },
    EngineOption { name: "mm", env: "NS_C3_MM", value: "half|int8|w8",
                   help: "the generation pathway's products: half (the default), int8 (the packed rows on the int8 matrix engine, activations quantized a row at a time: faster, approximate) or w8 (the packed rows widened to half inside the product: the silo's weight-only int8, 6.5 GB less on the card)",
                   at: At::Load },
    EngineOption { name: "cache", env: "NS_C3_CACHE", value: "SPEC",
                   help: "step caching (approximate): off (default), deepcache (steps 30-90%, every 3rd full, layers 1-34 reused), deepcache:START,END,INTERVAL,A,B",
                   at: At::Both },
    EngineOption { name: "split", env: "NS_C3_SPLIT", value: "process|thread",
                   help: "two cards: the second card's guidance pass in its own process (this program again, NS_C3_WORKER) or a thread of this one (the default)",
                   at: At::Load },
    EngineOption { name: "fps", env: "NS_C3_FPS", value: "X", help: "the clip's frame rate (default 24)", at: At::Both },
    EngineOption { name: "negative", env: "NS_C3_NEGATIVE", value: "nvidia|empty",
                   help: "the negative prompt when a request gives none: nvidia (NVIDIA's recommended one, the card's negative-prompt file; the default) or empty (the pipeline's own default)",
                   at: At::Load },
    EngineOption { name: "templates", env: "NS_C3_TEMPLATES", value: "on|off",
                   help: "append the duration and resolution sentences to the prompts (default on; NVIDIA's JSON prompts turn them off)", at: At::Both },
];

/// This engine's registry entry
pub fn kind() -> VideoKind {
    VideoKind { archs: &[ARCH], name: "Cosmos3-Nano (16B MoT omni transformer, Wan2.2 VAE, Oobleck sound; text to video with sound)", roles: ROLES, load,
                options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn VideoEngine>> {
    Ok(Box::new(Cosmos3::load(files, gpus, o, log)?))
}

fn role<'f>(files: &'f ModelFiles, r: &str) -> Result<&'f Path> {
    files.get(r).map(|p| p.as_path()).ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// What a clip is asked for
#[derive(Clone, Debug)]
pub struct Ask {
    pub prompt: String,
    pub negative: String,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub fps: f32,
    pub steps: usize,
    pub cfg: f32,
    pub seed: u64,
    pub sound: bool,
    pub flow: Option<f64>,
    pub templates: bool,
    /// image to video: the picture the clip starts on (latent frame 0 held)
    pub image: Option<Picture>,
    /// video to video: the clip's frames [n, H, W, 3] in [0, 1] (already at the canvas) and how many
    pub video: Option<(Vec<f32>, usize)>,
    /// the latent frames a video holds (default 0, 1: its first 5 frames), and whether they are its first or last
    pub cond_frames: Vec<usize>,
    pub keep_last: bool,
    /// step caching (approximate: docs/ports/cosmos3-nano.md)
    pub cache: Option<StepCaching>,
}

/// DeepCache over the layer stack: from step `start` to `end` every `interval`-th step runs every layer and keeps the
/// change of layers a..b; the others add it back instead of running them
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepCaching {
    pub start: usize,
    pub end: usize,
    pub interval: usize,
    pub a: usize,
    pub b: usize,
}

impl StepCaching {
    /// off | deepcache (steps 30%..90% of them, every 3rd full, layers 1..35 cached) | deepcache:START,END,INTERVAL,A,B
    pub fn parse(v: &str, steps: usize) -> std::result::Result<Option<StepCaching>, String> {
        let v = v.trim();
        if v.is_empty() || v == "off" || v == "0" {
            return Ok(None);
        }
        if v == "deepcache" || v == "on" {
            return Ok(Some(StepCaching { start: (steps * 3).div_ceil(10), end: steps * 9 / 10, interval: 3, a: 1, b: dit::LAYERS - 1 }));
        }
        let bad = || format!("cache={v}: off, deepcache or deepcache:START,END,INTERVAL,A,B");
        let n: Vec<usize> = v.strip_prefix("deepcache:").ok_or_else(bad)?.split(',').map(|x| x.trim().parse().map_err(|_| bad())).collect::<std::result::Result<_, _>>()?;
        match n[..] {
            [start, end, interval, a, b] if a < b && b <= dit::LAYERS && interval > 0 => Ok(Some(StepCaching { start, end, interval, a, b })),
            _ => Err(bad()),
        }
    }

    /// What step i does
    pub fn at(&self, i: usize) -> Option<(usize, usize, dit::StepCache)> {
        if i < self.start || i >= self.end {
            return None;
        }
        Some((self.a, self.b, if (i - self.start).is_multiple_of(self.interval) { dit::StepCache::Store } else { dit::StepCache::Reuse }))
    }
}

/// What came out
pub struct Made {
    /// [3, F, H, W] in [0, 1]
    pub px: Vec<f32>,
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub audio: Option<Vec<Vec<f32>>>,
    pub latents: Vec<f32>,
    pub sound_latents: Vec<f32>,
    pub tokens: usize,
    pub prompt_s: f64,
    pub denoise_s: f64,
    pub decode_s: f64,
    pub sound_s: f64,
}

/// One card's transformer
struct Card {
    dit: dit::Dit,
}

/// How two cards share the guidance's passes: threads of this process, or the second card's own process
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Thread,
    Process,
}

pub struct Cosmos3 {
    cards: Vec<Card>,
    /// the second card's process (NS_C3_SPLIT=process)
    remote: Option<std::sync::Mutex<worker::Remote>>,
    host: dit::Host,
    vae: vae::Vae,
    snd: Option<snd::Sound>,
    tok: Tokenizer,
    steps: usize,
    cfg: f32,
    flow: Option<f64>,
    sound: bool,
    fps: f32,
    templates: bool,
    /// NVIDIA's recommended negative prompt (assets/negative_prompt.json as json.dumps writes it), the default
    /// negative when the card has the file and NS_C3_NEGATIVE is not `empty`
    neg_default: Option<String>,
    /// step caching's default spec (NS_C3_CACHE)
    cache: String,
    load_s: f64,
    loaded: Instant,
}

/// Bytes of a float slice
fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: plain floats viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// latents [48, T, h, w] -> patch tokens [T (h/2) (w/2), 192] ("cthpwq -> thwpqc"), rounded to bfloat16 as the
/// pipeline casts them
pub fn patchify(lat: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let (hp, wp) = (h / 2, w / 2);
    let mut out = vec![0f32; t * hp * wp * 192];
    for c in 0..48 {
        for f in 0..t {
            for y in 0..h {
                for x in 0..w {
                    let tok = (f * hp + y / 2) * wp + x / 2;
                    let feat = ((y % 2) * 2 + x % 2) * 48 + c;
                    out[tok * 192 + feat] = prompt::bf16(lat[((c * t + f) * h + y) * w + x]);
                }
            }
        }
    }
    out
}

/// the inverse: tokens [T (h/2) (w/2), 192] -> [48, T, h, w]
pub fn unpatchify(tok: &[f32], t: usize, h: usize, w: usize) -> Vec<f32> {
    let (hp, wp) = (h / 2, w / 2);
    let mut out = vec![0f32; 48 * t * h * w];
    for c in 0..48 {
        for f in 0..t {
            for y in 0..h {
                for x in 0..w {
                    let k = (f * hp + y / 2) * wp + x / 2;
                    out[((c * t + f) * h + y) * w + x] = tok[k * 192 + ((y % 2) * 2 + x % 2) * 48 + c];
                }
            }
        }
    }
    out
}

/// latents [48, T, hw]: frames `held` set to x0's (mask x0 + (1 - mask) noise)
fn hold(lat: &mut [f32], x0: &[f32], held: &[usize], t: usize, hw: usize) {
    for c in 0..48 {
        for f in held {
            let at = (c * t + f) * hw;
            lat[at..at + hw].copy_from_slice(&x0[at..at + hw]);
        }
    }
}

/// A picture as the pipeline's _preprocess_conditioning_image makes it: scaled to cover width x height (antialiased
/// bilinear, as F.interpolate(antialias=True), in float), cropped in the middle, rounded to whole levels; [H, W, 3]
/// in [0, 1]
pub fn cover(p: &Picture, width: usize, height: usize) -> Vec<f32> {
    let rgb = p.rgb();
    let (sw, sh) = (rgb.width as usize, rgb.height as usize);
    let scale = (width as f64 / sw as f64).max(height as f64 / sh as f64);
    let (rh, rw) = ((scale * sh as f64).ceil() as usize, (scale * sw as f64).ceil() as usize);
    let src: Vec<f32> = rgb.data.iter().map(|v| *v as f32).collect();
    let r = resize_aa(&src, sw, sh, 3, rw, rh);
    let top = ((rh - height) as f64 / 2.0).round_ties_even() as usize;
    let left = ((rw - width) as f64 / 2.0).round_ties_even() as usize;
    let mut out = vec![0f32; height * width * 3];
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                out[(y * width + x) * 3 + c] = r[((y + top) * rw + x + left) * 3 + c].round_ties_even().clamp(0.0, 255.0) / 255.0;
            }
        }
    }
    out
}

/// Antialiased bilinear resize of [h, w, c] floats (PIL's / PyTorch's triangle filter, support scaled when shrinking;
/// half-pixel centres), two separable passes in float32
pub fn resize_aa(x: &[f32], w: usize, h: usize, c: usize, ow: usize, oh: usize) -> Vec<f32> {
    let coeffs = |n: usize, o: usize| -> Vec<(usize, Vec<f32>)> {
        let scale = n as f64 / o as f64;
        let ss = scale.max(1.0);
        let support = ss;
        (0..o).map(|i| {
            let center = scale * (i as f64 + 0.5);
            let lo = ((center - support + 0.5).floor().max(0.0)) as usize;
            let hi = ((center + support + 0.5).floor() as usize).min(n);
            let mut k: Vec<f64> = (lo..hi).map(|j| (1.0 - ((j as f64 - center + 0.5) / ss).abs()).max(0.0)).collect();
            let sum: f64 = k.iter().sum();
            if sum > 0.0 {
                k.iter_mut().for_each(|v| *v /= sum);
            }
            (lo, k.into_iter().map(|v| v as f32).collect())
        }).collect()
    };
    let hc = coeffs(w, ow);
    let mut tmp = vec![0f32; h * ow * c];
    for y in 0..h {
        for (xo, (x0, k)) in hc.iter().enumerate() {
            for ch in 0..c {
                tmp[(y * ow + xo) * c + ch] = k.iter().enumerate().map(|(i, kv)| kv * x[(y * w + x0 + i) * c + ch]).sum();
            }
        }
    }
    let vc = coeffs(h, oh);
    let mut out = vec![0f32; oh * ow * c];
    for (yo, (y0, k)) in vc.iter().enumerate() {
        for xo in 0..ow {
            for ch in 0..c {
                out[(yo * ow + xo) * c + ch] = k.iter().enumerate().map(|(i, kv)| kv * tmp[((y0 + i) * ow + xo) * c + ch]).sum();
            }
        }
    }
    out
}

/// The VAE's input [3, F, H, W] in [-1, 1] from conditioning frames ([H, W, 3] in [0, 1] each): the first `want`
/// of them (the last `want` with keep_last) at the start, the rest repeating the last one placed (prepare_latents)
pub fn condition_frames(src: &[Vec<f32>], want: usize, frames: usize, width: usize, height: usize, keep_last: bool) -> Vec<f32> {
    let use_: Vec<&Vec<f32>> = if keep_last { src.iter().skip(src.len().saturating_sub(want)).collect() } else { src.iter().take(want).collect() };
    let plane = width * height;
    let mut out = vec![0f32; 3 * frames * plane];
    for f in 0..frames {
        let s = use_[f.min(use_.len() - 1)];
        for p in 0..plane {
            for c in 0..3 {
                out[(c * frames + f) * plane + p] = s[p * 3 + c] * 2.0 - 1.0;
            }
        }
    }
    out
}

/// The frames of a length: 4k + 1 at fps
pub fn frames_for(seconds: f32, fps: f32) -> usize {
    let f = (seconds * fps).round().max(1.0) as usize;
    (f.saturating_sub(1)).div_ceil(4) * 4 + 1
}

impl Cosmos3 {
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Cosmos3> {
        let t0 = Instant::now();
        if gpus.is_empty() {
            return Err(Error("no GPU".into()));
        }
        let packed_path = match files.get("denoiser") {
            Some(p) => p.clone(),
            None => PathBuf::from(o.setting("NS_C3_PACKED").filter(|p| !p.is_empty())
                .ok_or_else(|| Error(format!("{ARCH}: no packed transformer (the denoiser role or NS_C3_PACKED: `nextsycl video cosmos3-pack`)")))?),
        };
        let packed = Arc::new(dit::Packed::open(&packed_path)?);
        let tok = Tokenizer::from_hf_json(role(files, "tokenizer")?).map_err(Error)?;
        let mut cards = Vec::new();
        let mut host = None;
        // one transformer a card (two cards: the guidance's two passes side by side)
        // the generation pathway exact (the bfloat16 shards beside their index), unless NS_C3_GEN=int8 or no shards
        let gen_exact = o.setting("NS_C3_GEN").is_none_or(|v| v.trim() != "int8");
        let shards = match files.get("transformer-index").filter(|p| p.exists() && gen_exact) {
            Some(ix) => Some(dit::Shards::open(ix)?),
            None => None,
        };
        let mm = o.setting("NS_C3_MM").map(|v| v.trim().to_string()).unwrap_or_default();
        if !matches!(mm.as_str(), "" | "half" | "int8" | "w8") {
            return Err(Error(format!("{ARCH}: mm {mm}? (half, int8, w8)")));
        }
        let int8_mm = mm == "int8" || mm == "w8";
        let shards = if int8_mm { None } else { shards };
        log(format!("cosmos3: generation pathway {}", if mm == "w8" { "int8 rows, weight-only products (the silo)" } else if int8_mm { "int8 rows, int8 products" } else if shards.is_some() { "bfloat16 (the shards), as half" } else { "int8 rows (the packed file), as half" }));
        let split = match o.setting("NS_C3_SPLIT").as_deref().map(str::trim) {
            Some("process") => Split::Process,
            None | Some("") | Some("thread") => Split::Thread,
            Some(v) => return Err(Error(format!("{ARCH}: split {v}? (process, thread)"))),
        };
        let remote = if gpus.len() > 1 && split == Split::Process {
            log(format!("cosmos3: the second card ({}) in its own process", gpus[1].name));
            Some(std::sync::Mutex::new(worker::Remote::start(files, &packed_path, gpus[1].index, shards.is_some(), int8_mm, mm == "w8")?))
        } else {
            None
        };
        let local = if remote.is_some() { 1 } else { 2 };
        for g in gpus.iter().take(local) {
            let (mut d, h) = dit::Dit::load(&packed, shards.as_ref(), int8_mm, g, log)?;
            d.w8 = mm == "w8";
            cards.push(Card { dit: d });
            host.get_or_insert(h);
        }
        let vae_path = role(files, "vae")?;
        let cfgp = files.get("vae-config").cloned().or_else(|| vae_path.parent().map(|p| p.join("config.json"))).filter(|p| p.exists());
        let vae = vae::Vae::load(vae_path, cfgp.as_deref(), &gpus[0], log)?;
        let setting = |n: &str| o.setting(n).filter(|v| !v.trim().is_empty());
        let sound = setting("NS_C3_SOUND").is_none_or(|v| v != "off" && v != "0");
        let snd = match files.get("audio-vae") {
            Some(p) => Some(snd::Sound::load(p, if remote.is_some() { &gpus[0] } else { gpus.last().unwrap_or(&gpus[0]) }, log)?),
            None => None,
        };
        let num = |n: &str, d: f64| setting(n).and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(d);
        let flow = match setting("NS_C3_SCHEDULE").as_deref() {
            Some("flow") => Some(num("NS_C3_SHIFT", 10.0)),
            Some("karras") | None => None,
            Some(v) => return Err(Error(format!("{ARCH}: schedule {v}? (karras, flow)"))),
        };
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("cosmos3: loaded on {} card(s) in {load_s:.1} s", cards.len()));
        Ok(Cosmos3 {
            cards,
            remote,
            host: host.ok_or_else(|| Error("no card".into()))?,
            vae,
            snd,
            tok,
            steps: num("NS_C3_STEPS", 35.0) as usize,
            cfg: num("NS_C3_CFG", 6.0) as f32,
            flow,
            sound,
            fps: num("NS_C3_FPS", 24.0) as f32,
            templates: setting("NS_C3_TEMPLATES").is_none_or(|v| v != "off" && v != "0"),
            cache: setting("NS_C3_CACHE").unwrap_or_default(),
            neg_default: match (files.get("negative-prompt"), setting("NS_C3_NEGATIVE").as_deref()) {
                (Some(p), None | Some("nvidia")) => Some(prompt::py_compact(&std::fs::read_to_string(p).map_err(|e| Error(format!("{}: {e}", p.display())))?)),
                (_, Some("empty")) | (None, _) => None,
                (_, Some(v)) => return Err(Error(format!("{ARCH}: negative {v}? (nvidia, empty)"))),
            },
            load_s,
            loaded: Instant::now(),
        })
    }

    /// Each card's memory in use (the whole card, every process: the driver's count)
    fn memory(&self) -> String {
        self.cards.iter().map(|c| {
            let g = &c.dit.nsd.gpu;
            match g.memory() {
                Ok((t, Some(f))) => format!("card {} {:.1} of {:.1} GiB in use", g.index, (t - f) as f64 / GIB, t as f64 / GIB),
                _ => format!("card {} ?", g.index),
            }
        }).collect::<Vec<_>>().join(", ")
    }

    /// The prompt's ids (cond, uncond)
    pub fn ids(&self, a: &Ask) -> Result<(Vec<u32>, Vec<u32>)> {
        let image = a.frames == 1;
        let (c, u) = if a.templates {
            (prompt::templated(&a.prompt, false, a.frames, a.fps, a.height, a.width), prompt::templated(&a.negative, true, a.frames, a.fps, a.height, a.width))
        } else {
            (a.prompt.clone(), a.negative.clone())
        };
        Ok((prompt::ids(&self.tok, &c, image).map_err(Error)?, prompt::ids(&self.tok, &u, image).map_err(Error)?))
    }

    /// Make a clip. `dump` gets the intermediate stages by name (the check)
    pub fn make(&self, a: &Ask, progress: &mut dyn FnMut(&'static str, usize, usize) -> Result<()>, log: &mut dyn FnMut(String),
                dump: &mut dyn FnMut(&str, &[f32])) -> Result<Made> {
        let t0 = Instant::now();
        if !a.width.is_multiple_of(32) || !a.height.is_multiple_of(32) || a.width < 64 || a.height < 64 {
            return Err(Error(format!("{ARCH}: {}x{}: sides multiples of 32", a.width, a.height)));
        }
        if a.frames < 1 || !(a.frames - 1).is_multiple_of(4) {
            return Err(Error(format!("{ARCH}: {} frames: 4k + 1", a.frames)));
        }
        let (t, h, w) = ((a.frames - 1) / 4 + 1, a.height / 16, a.width / 16);
        let grid = (t, h / 2, w / 2);
        let nv = t * (h / 2) * (w / 2);
        let sound = a.sound && self.snd.is_some();
        let ns = if sound { prompt::sound_len(a.frames, a.fps) } else { 0 };
        let (ci, ui) = self.ids(a)?;
        dump("ids_cond", &ci.iter().map(|v| *v as f32).collect::<Vec<_>>());
        dump("ids_uncond", &ui.iter().map(|v| *v as f32).collect::<Vec<_>>());
        // the noise: vision then sound, from one generator (float32, CPU)
        let mut rng = nextsycl_diffusion::torch_rng::Mt19937::new(a.seed);
        let mut lat = rng.randn(48 * t * h * w);
        let mut slat = if ns > 0 { rng.randn(SOUND_DIM * ns) } else { Vec::new() };
        // image / video conditioning: the frames the VAE encodes, the latent frames held clean
        let held: Vec<usize> = match (&a.image, &a.video) {
            _ if a.frames == 1 => Vec::new(),
            (Some(pic), _) => {
                let px = condition_frames(&[cover(pic, a.width, a.height)], 1, a.frames, a.width, a.height, false);
                dump("cond_pixels", &px);
                let x0 = self.vae.encode(&self.cards[0].dit.nsd, &px, a.frames, a.height, a.width)?;
                dump("cond_latents", &x0);
                hold(&mut lat, &x0, &[0], t, h * w);
                vec![0]
            }
            (None, Some((frames, n))) => {
                let held: Vec<usize> = a.cond_frames.iter().copied().filter(|f| *f < t).collect();
                let want = held.iter().max().map_or(1, |m| m * 4 + 1);
                let plane = a.width * a.height * 3;
                let take: Vec<Vec<f32>> = (0..*n).map(|i| frames[i * plane..][..plane].to_vec()).collect();
                let px = condition_frames(&take, want, a.frames, a.width, a.height, a.keep_last);
                dump("cond_pixels", &px);
                let x0 = self.vae.encode(&self.cards[0].dit.nsd, &px, a.frames, a.height, a.width)?;
                dump("cond_latents", &x0);
                hold(&mut lat, &x0, &held, t, h * w);
                held
            }
            _ => Vec::new(),
        };
        let fr = (h / 2) * (w / 2);
        let noisy: Vec<(usize, usize)> = (0..t).filter(|f| !held.contains(f)).map(|f| (f * fr, (f + 1) * fr)).collect();
        dump("noise", &lat);
        dump("noise_sound", &slat);
        let guided = a.cfg != 1.0;
        // the prompts' keys and values: cond on card 0, uncond on card 1 (or card 0)
        progress("prompt", 0, 0)?;
        // the uncond pass in the second card's own process (NS_C3_SPLIT=process), or a thread here
        let remote = if guided { self.remote.as_ref() } else { None };
        let two = (self.cards.len() > 1 || remote.is_some()) && guided;
        // (with the worker the longer prompt's pass - the negative's, NVIDIA's ~3,500 tokens - stays on card 0, the faster;
        // the other goes to the worker)
        let (here, there) = if ui.len() > ci.len() { (&ui, &ci) } else { (&ci, &ui) };
        let branches: Vec<(&Card, &Vec<u32>)> = if guided && remote.is_none() {
            vec![(&self.cards[0], &ci), (if two { &self.cards[1] } else { &self.cards[0] }, &ui)]
        } else if remote.is_some() {
            vec![(&self.cards[0], here)]
        } else {
            vec![(&self.cards[0], &ci)]
        };
        let host = &self.host;
        let caches: Vec<dit::UndCache> = std::thread::scope(|s| {
            let hs: Vec<_> = branches.iter().map(|(c, ids)| s.spawn(move || c.dit.understand(host, ids))).collect();
            let rr = remote.map(|r| {
                s.spawn(move || r.lock().map_err(|_| Error("the worker's lock".into()))?.call(&json!({"cmd": "prompt", "ids": there}), &[]))
            });
            let c = hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("a prompt pass panicked".into())))).collect::<Result<Vec<_>>>();
            if let Some(h) = rr {
                h.join().unwrap_or_else(|_| Err(Error("the worker's prompt panicked".into())))?;
            }
            c
        })?;
        if let Some(r) = remote {
            let pos = prompt::positions(there.len(), grid, a.fps, ns);
            r.lock().map_err(|_| Error("the worker's lock".into()))?
                .call(&json!({"cmd": "prep", "m": nv + ns, "cache": a.cache.is_some()}), &prompt::rope(&pos, there.len(), there.len() + nv + ns))?;
        }
        let prompt_s = t0.elapsed().as_secs_f64();
        log(format!("cosmos3: prompts {} / {} tokens in {prompt_s:.1} s", ci.len(), ui.len()));
        // each branch's rotary table of its generation rows, and its scratch
        let mut tabs = Vec::new();
        for ((c, ids), cache) in branches.iter().zip(&caches) {
            let pos = prompt::positions(ids.len(), grid, a.fps, ns);
            if std::ptr::eq(*c, &self.cards[0]) && std::ptr::eq(*ids, &ci) {
                dump("pos_cond", &pos.concat());
            }
            let cs = DevBuf::from_f32(&c.dit.nsd.gpu, &prompt::rope(&pos, ids.len(), ids.len() + nv + ns))?;
            let sc = dit::Scratch::new(&c.dit.nsd.gpu, nv + ns, cache.n, a.cache.is_some())?;
            tabs.push((cs, sc));
        }
        let sch = match a.flow {
            Some(k) => sched::schedule_flow(a.steps, k),
            None => sched::schedule(a.steps),
        };
        dump("sigmas", &sch.sigmas);
        let mut uv = sched::UniPc::new(&sch);
        let mut us = sched::UniPc::new(&sch);
        let t1 = Instant::now();
        for (i, ts) in sch.timesteps.iter().enumerate() {
            progress("denoise", i, a.steps)?;
            let t_step = Instant::now();
            let step_cache = a.cache.and_then(|k| k.at(i));
            let temb = host.temb(*ts);
            let vis = patchify(&lat, t, h, w);
            let snd_tok: Vec<f32> = (0..ns).flat_map(|k| (0..SOUND_DIM).map(move |c| (k, c))).map(|(k, c)| prompt::bf16(slat[c * ns + k])).collect();
            let outs: Vec<(Vec<f32>, Vec<f32>)> = if let Some(r) = remote {
                let ((c, _), cache, (cs, sc)) = (&branches[0], &caches[0], &tabs[0]);
                std::thread::scope(|sp| -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
                    let (vis2, snd2, temb2, noisy2) = (&vis, &snd_tok, &temb, &noisy);
                    let hl = sp.spawn(move || {
                        let t = Instant::now();
                        (c.dit.velocity(host, cache, vis2, nv, noisy2, snd2, ns, cs, temb2, sc, step_cache), t.elapsed().as_secs_f64())
                    });
                    let tr = Instant::now();
                    let mut payload = Vec::with_capacity(vis.len() + snd_tok.len() + temb.len());
                    payload.extend_from_slice(&vis);
                    payload.extend_from_slice(&snd_tok);
                    payload.extend_from_slice(&temb);
                    let sj = step_cache.map(|(a2, b2, m)| json!([a2, b2, if m == dit::StepCache::Store { "store" } else { "reuse" }]));
                    let ru = r.lock().map_err(|_| Error("the worker's lock".into()))?.call(&json!({"cmd": "step", "nv": nv, "ns": ns,
                        "noisy": noisy.iter().map(|(x, y)| json!([x, y])).collect::<Vec<_>>(), "step": sj}), &payload);
                    let trs = tr.elapsed().as_secs_f64();
                    let (lv, tl) = hl.join().unwrap_or_else(|_| (Err(Error("a pass panicked".into())), 0.0));
                    let ru = ru?;
                    if i < 2 {
                        log(format!("cosmos3: step {i}: the passes {tl:.2} s (card 0) / {trs:.2} s (card {}, its own process), the step {:.2} s",
                                    r.lock().map(|x| x.gpu).unwrap_or(1), t_step.elapsed().as_secs_f64()));
                    }
                    let (uv, us) = ru.split_at(nv * dit::PATCH_DIM);
                    let rem = (uv.to_vec(), us.to_vec());
                    // [cond, uncond]
                    Ok(if std::ptr::eq(here, &ci) { vec![lv?, rem] } else { vec![rem, lv?] })
                })?
            } else if two {
                std::thread::scope(|s| {
                    let hs: Vec<_> = branches.iter().zip(&caches).zip(&tabs).map(|(((c, _), cache), (cs, sc))| {
                        let (vis, snd_tok, temb, noisy) = (&vis, &snd_tok, &temb, &noisy);
                        s.spawn(move || {
                            let t = Instant::now();
                            let r = c.dit.velocity(host, cache, vis, nv, noisy, snd_tok, ns, cs, temb, sc, step_cache);
                            (r, t.elapsed().as_secs_f64())
                        })
                    }).collect();
                    let mut times = Vec::new();
                    let r = hs.into_iter().map(|h| {
                        let (r, t) = h.join().unwrap_or_else(|_| (Err(Error("a pass panicked".into())), 0.0));
                        times.push(t);
                        r
                    }).collect::<Result<Vec<_>>>();
                    if i < 2 {
                        log(format!("cosmos3: step {i}: the passes {:.2} s (card 0) / {:.2} s (card 1), the step {:.2} s", times[0], times.get(1).unwrap_or(&0.0),
                                    t_step.elapsed().as_secs_f64()));
                    }
                    r
                })?
            } else {
                let mut v = Vec::new();
                for (((c, _), cache), (cs, sc)) in branches.iter().zip(&caches).zip(&tabs) {
                    v.push(c.dit.velocity(host, cache, &vis, nv, &noisy, &snd_tok, ns, cs, &temb, sc, step_cache)?);
                }
                v
            };
            // the held frames' velocity is zero (the pipeline's _mask_velocity_predictions)
            let vvis: Vec<Vec<f32>> = outs.iter().map(|(v, _)| {
                let mut u = unpatchify(v, t, h, w);
                for c in 0..48 {
                    for f in &held {
                        u[(c * t + f) * h * w..][..h * w].fill(0.0);
                    }
                }
                u
            }).collect();
            let vsnd: Vec<Vec<f32>> = outs.iter().map(|(_, s)| (0..SOUND_DIM).flat_map(|c| (0..ns).map(move |k| (k, c))).map(|(k, c)| s[k * SOUND_DIM + c]).collect()).collect();
            if i == 0 {
                log(format!("cosmos3: after the first step {}", self.memory()));
                dump("call0_v", &vvis[0]);
                dump("call0_s", &vsnd[0]);
                if guided {
                    dump("call1_v", &vvis[1]);
                    dump("call1_s", &vsnd[1]);
                }
            }
            let g = a.cfg;
            let mix = |c: &[f32], u: &[f32]| -> Vec<f32> { c.iter().zip(u).map(|(c, u)| u + g * (c - u)).collect() };
            let v = if guided { mix(&vvis[0], &vvis[1]) } else { vvis[0].clone() };
            lat = uv.step(&v, &lat);
            dump(&format!("step{i}"), &lat);
            if ns > 0 {
                let vs = if guided { mix(&vsnd[0], &vsnd[1]) } else { vsnd[0].clone() };
                slat = us.step(&vs, &slat);
                dump(&format!("step{i}_s"), &slat);
            }
        }
        let denoise_s = t1.elapsed().as_secs_f64();
        log(format!("cosmos3: {} steps of {} tokens ({nv} vision + {ns} sound) in {denoise_s:.1} s ({:.2} s a step)", a.steps, nv + ns,
                    denoise_s / a.steps.max(1) as f64));
        drop(tabs);
        drop(caches);
        // the decodes: the video on card 0, the sound on the last card, side by side
        progress("decode", 0, t)?;
        let t2 = Instant::now();
        let card0 = &self.cards[0].dit.nsd;
        let (px, audio) = std::thread::scope(|s| -> Result<(Vec<f32>, Option<Decoded>)> {
            let sh = (ns > 0).then(|| {
                let slat = &slat;
                let sndm = self.snd.as_ref();
                let gpu = self.cards.last().map(|c| c.dit.nsd.gpu.clone());
                s.spawn(move || -> Result<(Vec<Vec<f32>>, f64)> {
                    let t3 = Instant::now();
                    let (Some(m), Some(g)) = (sndm, gpu) else { return Err(Error("no sound decoder".into())) };
                    let nsd = Nsd::new(&g)?;
                    Ok((m.decode(&nsd, slat, ns)?, t3.elapsed().as_secs_f64()))
                })
            });
            let px = self.vae.decode(card0, &lat, t, h, w, &mut |_, _| {})?;
            let audio = match sh {
                Some(h) => Some(h.join().unwrap_or_else(|_| Err(Error("the sound decode panicked".into())))?),
                None => None,
            };
            Ok((px, audio))
        })?;
        let decode_s = t2.elapsed().as_secs_f64();
        let ((na, sa), (nw, sw)) = self.vae.profile();
        log(format!("cosmos3: the VAE's decode: {na} allocations ({sa:.2} s), {nw} waits ({sw:.2} s)"));
        let (audio, sound_s) = match audio {
            Some((a, s)) => (Some(a), s),
            None => (None, 0.0),
        };
        log(format!("cosmos3: decoded {} frames in {decode_s:.1} s (sound {sound_s:.1} s); the VAE's card at most {:.1} GiB in use", a.frames,
                    self.vae.peak.load(std::sync::atomic::Ordering::Relaxed) as f64 / GIB));
        Ok(Made { px, frames: a.frames, width: a.width, height: a.height, audio, latents: lat, sound_latents: slat, tokens: nv + ns, prompt_s, denoise_s,
                  decode_s, sound_s })
    }

    /// A request's settings with this engine's defaults
    fn ask(&self, get: &dyn Fn(&str) -> Option<String>, prompt: &str) -> Result<Ask> {
        let num = |k: &str| get(k).and_then(|v| v.trim().parse::<f64>().ok());
        let fps = num("fps").map_or(self.fps, |v| v as f32);
        let frames = match num("frames") {
            Some(f) => f as usize,
            None => frames_for(num("seconds").unwrap_or(5.0) as f32, fps),
        };
        let flow = match get("schedule").as_deref() {
            Some("flow") => Some(num("shift").unwrap_or(10.0)),
            Some("karras") => None,
            _ => self.flow.map(|k| num("shift").unwrap_or(k)),
        };
        let on = |k: &str, d: bool| get(k).map_or(d, |v| !matches!(v.trim(), "off" | "0" | "false"));
        Ok(Ask {
            prompt: prompt.to_string(),
            // a request's negative prompt, else NVIDIA's recommended one (when the card has it), else empty
            negative: get("negative").or_else(|| get("negative_prompt")).filter(|n| !n.trim().is_empty()).or_else(|| self.neg_default.clone()).unwrap_or_default(),
            width: num("width").map_or(832, |v| v as usize),
            height: num("height").map_or(480, |v| v as usize),
            frames,
            fps,
            steps: num("steps").map_or(self.steps, |v| v as usize).clamp(1, 200),
            cfg: num("cfg").map_or(self.cfg, |v| v as f32),
            seed: num("seed").map_or(0, |v| v as i64 as u64),
            sound: on("sound", self.sound),
            flow,
            templates: on("templates", self.templates),
            image: match get("image").or_else(|| get("first_frame")).filter(|p| !p.trim().is_empty()) {
                Some(p) => Some(Picture::decode(&std::fs::read(&p).map_err(|e| Error(format!("{p}: {e}")))?).map_err(|e| Error(format!("{p}: {e}")))?),
                None => None,
            },
            video: match get("video").filter(|p| !p.trim().is_empty()) {
                Some(p) => {
                    let w = num("width").map_or(832, |v| v as usize);
                    let h = num("height").map_or(480, |v| v as usize);
                    // the frames at their own size, then resized as the pipeline's VideoProcessor does (PIL's bilinear)
                    let (sw, sh) = nextsycl_h3::media::size(Path::new(&p)).map_err(|e| Error(format!("{p}: {}", e.0)))?;
                    let (raw, n) = nextsycl_h3::media::read_frames(Path::new(&p), sw, sh, nextsycl_h3::media::Fit::Stretch).map_err(|e| Error(format!("{p}: {}", e.0)))?;
                    if n == 0 {
                        return Err(Error(format!("{p}: no frames")));
                    }
                    let mut px = Vec::with_capacity(n * w * h * 3);
                    for f in 0..n {
                        let pic = Picture { width: sw as u32, height: sh as u32, channels: 3,
                                            data: raw[f * sw * sh * 3..][..sw * sh * 3].iter().map(|v| (v * 255.0).round() as u8).collect() };
                        px.extend(pic.resize_bilinear(w as u32, h as u32).data.iter().map(|v| *v as f32 / 255.0));
                    }
                    Some((px, n))
                }
                None => None,
            },
            cond_frames: match get("cond_frames") {
                Some(v) => v.split(',').map(|x| x.trim().parse::<usize>().map_err(|_| Error(format!("cond_frames {v}? latent frames, e.g. 0,1")))).collect::<Result<_>>()?,
                None => vec![0, 1],
            },
            keep_last: get("keep").is_some_and(|v| v.trim() == "last"),
            cache: {
                let steps = num("steps").map_or(self.steps, |v| v as usize).clamp(1, 200);
                StepCaching::parse(&get("cache").unwrap_or_else(|| self.cache.clone()), steps).map_err(Error)?
            },
        })
    }

    fn write(&self, out: &Path, m: &Made, fps: f32, log: &mut dyn FnMut(String)) -> Result<()> {
        if let Some(d) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(d).map_err(|e| Error(format!("{}: {e} (where the clip goes)", d.display())))?;
        }
        let audio = m.audio.as_ref().map(|c| nextsycl_h3::media::Audio { channels: c.clone(), sample_rate: snd::RATE });
        nextsycl_h3::media::write_mp4(out, &nextsycl_h3::media::Frames { px: &m.px, count: m.frames, height: m.height, width: m.width, fps: fps.round() as u32 },
                                      audio.as_ref(), log)
            .map_err(|e| Error(e.0))
    }

    fn generate_job(&self, spec: &Value, ctl: &mut JobCtl) -> Result<Value> {
        let s = |k: &str| spec.get(k).map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string));
        let prompt = s("prompt").ok_or_else(|| Error("generate: no prompt".into()))?;
        let out = PathBuf::from(s("out").ok_or_else(|| Error("generate: no out".into()))?);
        let a = self.ask(&s, &prompt)?;
        let t0 = Instant::now();
        let JobCtl { log, cancel, progress: report } = ctl;
        let mut progress = |stage: &'static str, at: usize, of: usize| -> Result<()> {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(Error("cancelled".into()));
            }
            if let (Some(p), true) = (report.as_mut(), stage == "denoise") {
                p(at, of);
            }
            Ok(())
        };
        let m = self.make(&a, &mut progress, &mut |l| log(l), &mut |_, _| {})?;
        if let Some(p) = s("logits-out") {
            std::fs::write(&p, f32_bytes(&m.latents)).map_err(|e| Error(format!("{p}: {e}")))?;
        }
        if s("gen-out").is_some() {
            log(format!("[prompt {} latent tokens x {} steps in {:.2} s ({:.1} tok/s)]", m.tokens, a.steps, m.denoise_s,
                        (m.tokens * a.steps) as f64 / m.denoise_s));
        }
        self.write(&out, &m, a.fps, &mut |l| log(l))?;
        Ok(json!({"out": out, "width": m.width, "height": m.height, "frames": m.frames, "fps": a.fps, "sound": m.audio.is_some(),
                  "seconds": t0.elapsed().as_secs_f64(), "steps": a.steps, "cfg": a.cfg, "seed": a.seed, "prompt_s": m.prompt_s, "denoise_s": m.denoise_s,
                  "decode_s": m.decode_s, "sound_s": m.sound_s, "cards": self.cards.len()}))
    }

    /// The check against reference/cosmos3/ref.py's dumps (`dir`): the same request run, every stage compared
    fn check_job(&self, spec: &Value, ctl: &mut JobCtl) -> Result<Value> {
        let s = |k: &str| spec.get(k).map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string));
        let dir = PathBuf::from(s("dir").ok_or_else(|| Error("check: no dir".into()))?);
        let prompt = s("prompt").unwrap_or_else(|| "A red fox trots across a snowy meadow at sunrise, its breath steaming in the cold air.".into());
        let a = self.ask(&s, &prompt)?;
        let log = &mut ctl.log;
        let npy = |n: &str| read_npy(&dir.join(format!("{n}.npy")));
        let mut rows = Vec::new();
        let mut table = serde_json::Map::new();
        // the ids
        let ids: Value = serde_json::from_slice(&std::fs::read(dir.join("ids.json")).map_err(|e| Error(format!("ids.json: {e}")))?).map_err(|e| Error(e.to_string()))?;
        let (ci, ui) = self.ids(&a)?;
        let same = |k: &str, v: &[u32]| ids[k].as_array().is_some_and(|x| x.len() == v.len() && x.iter().zip(v).all(|(a, b)| a.as_u64() == Some(*b as u64)));
        rows.push(format!("ids: cond {} ({} tokens), uncond {} ({} tokens)", if same("cond", &ci) { "exact" } else { "DIFFER" }, ci.len(),
                          if same("uncond", &ui) { "exact" } else { "DIFFER" }, ui.len()));
        table.insert("ids_exact".into(), json!(same("cond", &ci) && same("uncond", &ui)));
        let mut got: std::collections::BTreeMap<String, Vec<f32>> = std::collections::BTreeMap::new();
        // `save`: a folder for this run's stages too (float32 .npy, flat)
        let save = s("save").map(PathBuf::from);
        if let Some(d) = &save {
            std::fs::create_dir_all(d).map_err(|e| Error(format!("{}: {e}", d.display())))?;
        }
        let m = self.make(&a, &mut |_, _, _| Ok(()), &mut |l| log(l), &mut |n, v| {
            if let Some(d) = &save {
                let _ = write_npy(&d.join(format!("{n}.npy")), v);
            }
            got.insert(n.to_string(), v.to_vec());
        })?;
        let names = ["cond_pixels", "cond_latents", "noise", "noise_sound", "pos_cond", "call0_v", "call0_s", "call1_v", "call1_s"];
        let mut steps: Vec<String> = (0..a.steps).flat_map(|i| [format!("step{i}"), format!("step{i}_s")]).collect();
        steps.splice(0..0, names.iter().map(|s| s.to_string()));
        for n in steps {
            let (Some(mine), Ok(r)) = (got.get(&n), npy(&n)) else { continue };
            let c = compare(mine, &r);
            rows.push(format!("{n:>12}: {c}"));
            table.insert(n, json!(c.to_string()));
        }
        // the encoder alone on the reference's own conditioning pixels
        if let (Ok(rp), Ok(rl)) = (npy("cond_pixels"), npy("cond_latents")) {
            let x0 = self.vae.encode(&self.cards[0].dit.nsd, &rp, a.frames, a.height, a.width)?;
            let c = compare(&x0, &rl);
            rows.push(format!("VAE encoder alone (ref pixels): {c}"));
            table.insert("vae_encoder".into(), json!(c.to_string()));
        }
        // the decoders alone on the reference's last latents
        let last = a.steps - 1;
        if let (Ok(rl), Ok(rv)) = (npy(&format!("step{last}")), npy("video")) {
            let (t, h, w) = ((a.frames - 1) / 4 + 1, a.height / 16, a.width / 16);
            let px = self.vae.decode(&self.cards[0].dit.nsd, &rl, t, h, w, &mut |_, _| {})?;
            // ours planar [3, F, H, W], the reference's [F, H, W, 3]
            let (f, hh, ww) = (a.frames, a.height, a.width);
            let mut mine = vec![0f32; px.len()];
            for c in 0..3 {
                for i in 0..f * hh * ww {
                    mine[i * 3 + c] = px[c * f * hh * ww + i];
                }
            }
            let p = psnr(&mine, &rv);
            rows.push(format!("VAE alone (ref latents): {p:.2} dB over {f} frames; the end to end clip {:.2} dB", {
                let mut e = vec![0f32; m.px.len()];
                for c in 0..3 {
                    for i in 0..f * hh * ww {
                        e[i * 3 + c] = m.px[c * f * hh * ww + i];
                    }
                }
                psnr(&e, &rv)
            }));
            table.insert("vae_psnr".into(), json!(p));
        }
        if let (Ok(rs), Ok(ra), Some(sd)) = (npy(&format!("step{last}_s")), npy("audio"), self.snd.as_ref()) {
            let ns = rs.len() / SOUND_DIM;
            let g = self.cards.last().map(|c| c.dit.nsd.gpu.clone()).unwrap_or_else(|| self.cards[0].dit.nsd.gpu.clone());
            let nsd = Nsd::new(&g)?;
            let w = sd.decode(&nsd, &rs, ns)?;
            let mine: Vec<f32> = w.concat();
            let c = compare(&mine, &ra);
            rows.push(format!("sound decoder alone (ref latents): {c}"));
            table.insert("sound_decoder".into(), json!(c.to_string()));
        }
        for r in &rows {
            log(r.clone());
        }
        Ok(Value::Object(table))
    }
}

pub const SOUND_DIM: usize = 64;

/// a decoded sound and its seconds
type Decoded = (Vec<Vec<f32>>, f64);

/// cos, relative error and max |diff| of two arrays
pub struct Cmp {
    pub cos: f64,
    pub rel: f64,
    pub max: f64,
    pub n: usize,
}

impl std::fmt::Display for Cmp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cos {:.6} rel {:.2e} max {:.3e} ({} values)", self.cos, self.rel, self.max, self.n)
    }
}

pub fn compare(a: &[f32], b: &[f32]) -> Cmp {
    let n = a.len().min(b.len());
    let (mut ab, mut aa, mut bb, mut d2, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for i in 0..n {
        let (x, y) = (a[i] as f64, b[i] as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
        d2 += (x - y) * (x - y);
        mx = mx.max((x - y).abs());
    }
    if a.len() != b.len() {
        return Cmp { cos: f64::NAN, rel: f64::NAN, max: f64::NAN, n: a.len() * 1_000_000 + b.len() };
    }
    Cmp { cos: ab / (aa.sqrt() * bb.sqrt()).max(1e-30), rel: (d2 / bb.max(1e-30)).sqrt(), max: mx, n }
}

/// PSNR of pictures in [0, 1]
pub fn psnr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len()).max(1);
    let mse: f64 = a.iter().zip(b).map(|(x, y)| ((*x - *y) as f64).powi(2)).sum::<f64>() / n as f64;
    10.0 * (1.0 / mse.max(1e-12)).log10()
}

/// A flat float32 .npy
pub fn write_npy(p: &Path, v: &[f32]) -> std::io::Result<()> {
    let mut head = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({},), }}", v.len());
    while (10 + head.len() + 1) % 64 != 0 {
        head.push(' ');
    }
    head.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend_from_slice(&(head.len() as u16).to_le_bytes());
    b.extend_from_slice(head.as_bytes());
    b.extend_from_slice(f32_bytes(v));
    std::fs::write(p, b)
}

/// A float32 .npy (little-endian, C order) as a flat vector
pub fn read_npy(p: &Path) -> std::result::Result<Vec<f32>, String> {
    let b = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(format!("{}: not an npy", p.display()));
    }
    let (hl, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let head = String::from_utf8_lossy(&b[at..at + hl]);
    if !head.contains("'<f4'") || head.contains("'fortran_order': True") {
        return Err(format!("{}: {head} (float32, C order wanted)", p.display()));
    }
    Ok(b[at + hl..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

impl VideoEngine for Cosmos3 {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 832, height: 480, seconds: 5.0, fps: self.fps, steps: self.steps as u32, cfg: self.cfg, sampler: Sampler::UniPcBh2,
                   schedule: Schedule::Karras, shift: self.flow.unwrap_or(1.0) as f32, upscale: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn jobs(&self) -> &'static [&'static str] {
        &["generate", "check"]
    }
    fn run_job(&self, spec: &Value, ctl: &mut JobCtl) -> Result<Value> {
        match spec.get("kind").and_then(Value::as_str) {
            Some("generate") => self.generate_job(spec, ctl),
            Some("check") => self.check_job(spec, ctl),
            k => Err(Error(format!("{ARCH}: no job {k:?} (generate, check)"))),
        }
    }
    fn device_stats(&self) -> Option<(u64, u64, Option<u64>)> {
        let (total, free) = self.cards[0].dit.nsd.gpu.memory().ok()?;
        Some((total - free.unwrap_or(total), total, free))
    }
    fn generate(&self, req: &VideoRequest, progress: &mut dyn FnMut(Progress), cancel: &dyn Fn() -> bool) -> Result<Clip> {
        let t0 = Instant::now();
        let mut kv: std::collections::BTreeMap<String, String> = req.extra.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let mut put = |k: &str, v: Option<String>| {
            if let Some(v) = v {
                kv.insert(k.to_string(), v);
            }
        };
        put("width", req.width.map(|v| v.to_string()));
        put("height", req.height.map(|v| v.to_string()));
        put("seconds", req.seconds.map(|v| v.to_string()));
        put("steps", req.steps.map(|v| v.to_string()));
        put("cfg", req.cfg.map(|v| v.to_string()));
        put("shift", req.shift.map(|v| v.to_string()));
        put("negative", req.negative.clone());
        put("seed", Some(req.seed.to_string()));
        let get = |k: &str| kv.get(k).cloned();
        let a = self.ask(&get, &req.prompt)?;
        let mut p = |stage: &'static str, at: usize, of: usize| -> Result<()> {
            if cancel() {
                return Err(Error("cancelled".into()));
            }
            progress(Progress { stage, at: at as u32, of: of as u32, seconds: t0.elapsed().as_secs_f64() });
            Ok(())
        };
        let m = self.make(&a, &mut p, &mut |l| eprintln!("{l}"), &mut |_, _| {})?;
        progress(Progress { stage: "mux", at: 0, of: 0, seconds: t0.elapsed().as_secs_f64() });
        self.write(&req.out, &m, a.fps, &mut |l| eprintln!("{l}"))?;
        Ok(Clip { path: req.out.clone(), width: m.width as u32, height: m.height as u32, frames: m.frames as u32, fps: a.fps, audio: m.audio.is_some() })
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} on {} card(s) ({}; loaded {:.0} s ago; {:.1} GiB of weights a card)", self.cards.len(),
                     self.cards.iter().map(|c| c.dit.nsd.gpu.name.clone()).collect::<Vec<_>>().join(", "), self.loaded.elapsed().as_secs_f64(),
                     (self.cards[0].dit.bytes + self.vae.bytes) as f64 / GIB)]
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn patchify_round_trips() {
        let (t, h, w) = (2, 4, 6);
        let lat: Vec<f32> = (0..48 * t * h * w).map(|i| (i % 251) as f32).collect();
        let tok = super::patchify(&lat, t, h, w);
        assert_eq!(super::unpatchify(&tok, t, h, w), lat);
        // token 0's features: (p q c) - (0, 1, c) is the pixel to the right
        assert_eq!(tok[48], lat[1]);
    }

    /// The host side against a reference dump (C3_REF=DIR C3_TOK=tokenizer.json cargo test -- --ignored): the ids,
    /// the positions, the noise
    #[test]
    #[ignore]
    fn host_side_matches_the_reference() {
        let dir = std::path::PathBuf::from(std::env::var("C3_REF").expect("C3_REF"));
        let tok = nextsycl_tok::Tokenizer::from_hf_json(std::path::Path::new(&std::env::var("C3_TOK").expect("C3_TOK"))).expect("tokenizer");
        let ids: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("ids.json")).expect("ids")).expect("json");
        let p = "A red fox trots across a snowy meadow at sunrise, its breath steaming in the cold air.";
        let c = super::prompt::ids(&tok, &super::prompt::templated(p, false, 9, 24.0, 256, 256), false).expect("ids");
        let u = super::prompt::ids(&tok, &super::prompt::templated("", true, 9, 24.0, 256, 256), false).expect("ids");
        let want = |k: &str| ids[k].as_array().expect("list").iter().map(|v| v.as_u64().expect("id") as u32).collect::<Vec<u32>>();
        assert_eq!(c, want("cond"));
        assert_eq!(u, want("uncond"));
        let pos = super::prompt::positions(c.len(), (3, 8, 8), 24.0, super::prompt::sound_len(9, 24.0));
        let r = super::read_npy(&dir.join("pos_cond.npy")).expect("pos");
        assert_eq!(pos.concat(), r);
        let mut g = nextsycl_diffusion::torch_rng::Mt19937::new(7);
        let n = g.randn(48 * 3 * 16 * 16);
        let ns = g.randn(64 * super::prompt::sound_len(9, 24.0));
        // to the last bit but for one-ulp differences of ln / cos / sin (PyTorch's vectorized ones)
        for (mine, f) in [(&n, "noise.npy"), (&ns, "noise_sound.npy")] {
            let r = super::read_npy(&dir.join(f)).expect("noise");
            assert_eq!(mine.len(), r.len());
            let max = mine.iter().zip(&r).map(|(a, b)| (a - b).abs() / b.abs().max(1e-3)).fold(0f32, f32::max);
            assert!(max < 1e-6, "{f}: relative {max}");
        }
    }

    #[test]
    fn frames_are_4k_plus_1() {
        assert_eq!(super::frames_for(5.0, 24.0), 121);
        assert_eq!(super::frames_for(1.0, 24.0), 25);
    }
}
