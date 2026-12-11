//! Ideogram-4.6-dev (Ideogram AI) in Rust and SYCL: text to image and reference-image edits, from the GGUFs of the
//! ComfyUI release (Abiray/Ideogram-4.6-dev-GGUF; ideogram-ai/Ideogram-4.6-dev-Comfy for the encoder and the VAE).
//! ComfyUI's implementation (comfy/ldm/ideogram4, comfy/text_encoders/ideogram4.py, comfy_extras/nodes_ideogram4.py) over
//! the shared diffusion kernels and this engine's own (kernels/image/ideogram); no Python, no ggml.
//!
//! ```text
//!   prompt -> Qwen3-VL-8B (36 layers), 13 hidden states tapped -> [L, 53248]
//!   noise [128, H/16, W/16] (torch.randn from the seed) -> Euler over Ideogram4Scheduler (a logit-normal schedule: 12 steps,
//!            mu 1.25, std 2.25, alpha 0.25), one DiT pass a step (guidance 1: the model is distilled)
//!   latents -> (x - shift) / scale -> the FLUX.2 VAE (de-batchnormed, unpatchified to 32 channels) -> RGB
//!   an edit: the pictures are VAE-encoded (mean, patchified, batch-normalized, then x scale + shift) and ride in the
//!            DiT's sequence between the text and the image
//! ```
//!
//! The model's license is the Ideogram 4.6 Non-Commercial License.

pub mod check;
pub mod dit;
pub mod ffi;
pub mod json;
pub mod magic;
pub mod te;
pub mod vae;

use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_image::{Defaults, EngineOption, At, Error, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule, SizePresets, Step};

pub const ARCH: &str = "ideogram";
/// the transformer GGUF (ComfyUI's layout), the text encoder (Qwen3-VL-8B, int8 ConvRot), the VAE (the FLUX.2 VAE:
/// `flux2-vae.safetensors` or diffusers' file), the tokenizer (Qwen3-VL's tokenizer.json). Only the transformer is needed
/// to load: a request without the others says which is missing. The five `magic-*` are Ideogram's `magic_prompt_lora/` (the LoRA
/// and its config, the language model's head, the system prompts, the sampling): a card without them has no magic prompt.
pub const ROLES: &[&str] = &["transformer", "text-encoder", "vae", "tokenizer", "magic-adapter", "magic-config", "magic-head", "magic-prompts", "magic-sampling"];

/// What a request may set (`options: {NAME: value}`; `--opt-NAME`; at load the variable is the default)
pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "magic-prompt", env: "NS_IDEO_MAGIC_PROMPT", value: "1|0", help: "rewrite the prompt into the JSON caption the model was trained on (Ideogram's magic prompt: the text encoder with a LoRA writes it, two calls, about 30 s; the answer's revised_prompt is the caption). Default 1, as Ideogram's own CLI; a prompt that already is a JSON caption is left alone", at: At::Both },
    EngineOption { name: "magic-tokens", env: "NS_IDEO_MAGIC_TOKENS", value: "N", help: "the most tokens one call of the magic prompt writes (default 2048; Ideogram's 4096 needs 2.4 GiB more on the card); a longer answer is an error", at: At::Both },
];
/// the tokens one magic-prompt call may write, unless `magic-tokens` says
const MAGIC_TOKENS: usize = 2048;
/// the longest prompt a call reads (the caption call's system prompt and a brief), for the card's room
const MAGIC_PROMPT_ROWS: usize = 1400;
/// Ideogram4Scheduler's settings for 4.6 (its tooltips: steps 12, mu 1.25, std 2.25, alpha 0.25)
pub const STEPS: u32 = 12;
pub const MU: f64 = 1.25;
pub const STD: f64 = 2.25;
pub const ALPHA: f64 = 0.25;
/// a side's limits (multiples of 16: the latent grid) and the largest picture
pub const MIN_SIDE: usize = 256;
pub const MAX_SIDE: usize = 4096;
pub const MAX_PIXELS: usize = 4_194_304;
/// the aspect ratios the model is made for (1:6 to 6:1, its magic prompt's range) and pixel budgets
const RATIOS: &[&str] = &["1:6", "1:3", "1:2", "9:16", "2:3", "3:4", "4:5", "1:1", "5:4", "4:3", "3:2", "16:9", "2:1", "3:1", "6:1"];
const PIXELS: &[u32] = &[262_144, 589_824, 1_048_576, 1_572_864, 2_097_152, 4_194_304];

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH], name: "Ideogram-4.6-dev (34-layer DiT, Qwen3-VL-8B text encoder, FLUX.2 VAE; text to image and edits; Rust + SYCL)", roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    if !o.merge_loras.is_empty() {
        return Err(Error("loras: Ideogram-4.6-dev takes none here (its magic prompt LoRA is the text encoder's)".into()));
    }
    Ok(Box::new(Ideogram::load(files, gpus, log)?))
}

/// The scheduler's inverse normal CDF (Wichura's AS 241, double precision, the published coefficients as printed): the x with Phi(x) = p
#[allow(clippy::excessive_precision)]
pub fn ndtri(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r + 45921.953931549871457) * r
            + 13731.693765509461125) * r + 1971.5909503065514427) * r + 133.14166789178437745) * r + 3.387132872796366608)
            / (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r + 21213.794301586595867) * r
            + 5394.1960214247511077) * r + 687.1870074920579083) * r + 42.313330701600911252) * r + 1.0);
    }
    let r = if q < 0.0 { p } else { 1.0 - p };
    let r = (-r.ln()).sqrt();
    let v = if r <= 5.0 {
        let r = r - 1.6;
        (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r + 1.27045825245236838258) * r
            + 3.64784832476320460504) * r + 5.7694972214606914055) * r + 4.6303378461565452959) * r + 1.42343711074968357734)
            / (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r + 0.14810397642748007459) * r
            + 0.68976733498510000455) * r + 1.6763848301838038494) * r + 2.05319162663775882187) * r + 1.0)
    } else {
        let r = r - 5.0;
        (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r + 0.026532189526576123093) * r
            + 0.29656057182850489123) * r + 1.7848265399172913358) * r + 5.4637849111641143699) * r + 6.6579046435011037772)
            / (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r + 7.868691311456132591e-4) * r
            + 0.0148753612908506148525) * r + 0.13692988092273580531) * r + 0.59983220655588793769) * r + 1.0)
    };
    if q < 0.0 {
        -v
    } else {
        v
    }
}

/// ComfyUI's `ideogram4_sigmas`: the `steps + 1` descending levels of the logit-normal schedule for a `width` x `height`
/// picture (the mean shifts with the pixel count: mu + alpha ln(pixels / 512^2)), the last forced to 0
pub fn sigmas(steps: usize, width: usize, height: usize, mu: f64, std: f64, alpha: f64) -> Vec<f32> {
    const LOGSNR_MIN: f64 = -15.0;
    const LOGSNR_MAX: f64 = 18.0;
    let n = steps.max(1);
    let mean = mu + alpha * ((width * height) as f64 / (512.0 * 512.0)).ln();
    let t_min = 1.0 / (1.0 + (0.5 * LOGSNR_MAX).exp());
    let t_max = 1.0 / (1.0 + (0.5 * LOGSNR_MIN).exp());
    // torch.linspace(0, 1, n + 1) in float64: from both ends
    let u = |i: usize| -> f64 {
        let step = 1.0 / n as f64;
        if i < n.div_ceil(2) {
            step * i as f64
        } else {
            1.0 - step * (n - i) as f64
        }
    };
    let level = |i: usize| -> f64 {
        let x = mean + std * ndtri(u(i));
        let expit = 1.0 / (1.0 + (-x).exp());
        let t = (1.0 - expit).clamp(t_min, t_max);
        1.0 - t
    };
    // (1 - t(u)) is ascending in u: flipped it descends
    let mut out: Vec<f32> = (0..=n).rev().map(|i| level(i) as f32).collect();
    out[n] = 0.0;
    out
}

/// A size the model takes: multiples of 16, MIN_SIDE to MAX_SIDE a side, at most MAX_PIXELS
pub fn check_size(w: usize, h: usize) -> Result<()> {
    if !w.is_multiple_of(16) || !h.is_multiple_of(16) || w < MIN_SIDE || h < MIN_SIDE || w > MAX_SIDE || h > MAX_SIDE || w * h > MAX_PIXELS {
        return Err(Error(format!("{w}x{h}: multiples of 16, from {MIN_SIDE} to {MAX_SIDE} a side, at most {MAX_PIXELS} pixels (the model's: 1:6 to 6:1 up to about 1 MP, \
                                  1024x1024, 1344x768 ...)")));
    }
    Ok(())
}

/// MT19937, as torch's CPU generator (`torch.Generator("cpu").manual_seed(seed)`) runs it
struct Mt {
    s: [u32; 624],
    i: usize,
}

impl Mt {
    fn new(seed: u64) -> Mt {
        let mut s = [0u32; 624];
        s[0] = seed as u32;
        for j in 1..624 {
            s[j] = 1_812_433_253u32.wrapping_mul(s[j - 1] ^ (s[j - 1] >> 30)).wrapping_add(j as u32);
        }
        Mt { s, i: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.i >= 624 {
            for j in 0..624 {
                let y = (self.s[j] & 0x8000_0000) | (self.s[(j + 1) % 624] & 0x7fff_ffff);
                self.s[j] = self.s[(j + 397) % 624] ^ (y >> 1) ^ if y & 1 == 1 { 0x9908_b0df } else { 0 };
            }
            self.i = 0;
        }
        let mut y = self.s[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// uniform_real_distribution<float>(0, 1): the low 24 bits over 2^24
    fn uniform(&mut self) -> f32 {
        (self.next() & 0x00ff_ffff) as f32 / (1u32 << 24) as f32
    }
}

/// The starting noise for `seed`: torch.randn(n) from a CPU generator seeded so (ATen's normal_fill: n uniforms, then
/// Box-Muller over blocks of 16 - pair (j, j + 8) - and, when n is not a multiple of 16, the last 16 drawn again), so a
/// seed makes the noise ComfyUI makes with it (its `prepare_noise`); the transcendental functions may differ by an ulp
pub fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut g = Mt::new(seed);
    let mut d: Vec<f32> = (0..n).map(|_| g.uniform()).collect();
    let fill16 = |d: &mut [f32]| {
        for j in 0..8 {
            let (u1, u2) = (1.0 - d[j], d[j + 8]);
            let r = (-2.0 * u1.ln()).sqrt();
            let th = (2.0 * std::f64::consts::PI) as f32 * u2;
            d[j] = r * th.cos();
            d[j + 8] = r * th.sin();
        }
    };
    if n < 16 {
        let mut b = noise(seed, 16);
        b.truncate(n);
        return b;
    }
    for c in d.chunks_exact_mut(16) {
        fill16(c);
    }
    if !n.is_multiple_of(16) {
        let tail = &mut d[n - 16..];
        for v in tail.iter_mut() {
            *v = g.uniform();
        }
        fill16(tail);
    }
    d
}

pub struct Ideogram {
    /// the text encoder and the VAE, when their files were given
    pub(crate) te: Option<te::TextEncoder>,
    pub(crate) nsd: Nsd,
    pub(crate) dit: dit::Dit,
    pub(crate) vae: Option<vae::Vae>,
    gpu: Arc<Gpu>,
    loaded: Instant,
    load_s: f64,
    busy: Mutex<()>,
    /// the last prompts' text rows (the encoder's taps through llm_cond_proj)
    conds: Mutex<Vec<(String, Arc<dit::Prefix>)>>,
    /// the magic prompt's files, when the card has them
    magic: Option<magic::Files>,
    /// the last rewrites (directive 1: a prompt seen before is not written again)
    rewrites: magic::Cache,
    /// the caption the last request was made from when the magic prompt wrote it
    revised: Mutex<Option<String>>,
}

fn role<'f>(files: &'f ModelFiles, r: &str) -> Result<&'f std::path::Path> {
    files.get(r).map(|p| p.as_path()).ok_or_else(|| Error(format!("{ARCH}: no {r} file (the Ideogram 4.6 files are gated: accept the license at huggingface.co/ideogram-ai/Ideogram-4.6-dev)")))
}

/// The tokens a magic-prompt call may write: the request's `magic-tokens`, else NS_IDEO_MAGIC_TOKENS (`given`: the request's)
fn magic_tokens(given: Option<&str>) -> Option<usize> {
    given.map(str::to_string).or_else(|| std::env::var("NS_IDEO_MAGIC_TOKENS").ok()).and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n >= 64)
}

/// `magic-prompt` as given (the request's, else NS_IDEO_MAGIC_PROMPT): Some(on / off), None: not said
fn magic_asked(given: Option<&str>) -> Result<Option<bool>> {
    let v = given.map(str::to_string).or_else(|| std::env::var("NS_IDEO_MAGIC_PROMPT").ok());
    match v.as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") => Ok(None),
        Some("1" | "true" | "on" | "yes") => Ok(Some(true)),
        Some("0" | "false" | "off" | "no") => Ok(Some(false)),
        Some(x) => Err(Error(format!("magic-prompt {x:?}: 1 or 0"))),
    }
}

/// Whether a prompt is already what the magic prompt writes: a JSON caption (an object) or a whole chat
fn is_caption(prompt: &str) -> bool {
    let t = prompt.trim_start();
    t.starts_with("<|im_start|>") || (t.starts_with('{') && json::parse(prompt.trim()).is_ok_and(|v| v.is_object()))
}

const GIB: f64 = (1u64 << 30) as f64;
/// the room every card keeps free (no out-of-memory error exists: past the card's memory the driver spills)
const MARGIN: u64 = 3 << 29;

impl Ideogram {
    /// The DiT and the VAE on `gpus[0]`, the text encoder on `gpus[1]` (or beside them on one card)
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], log: &mut dyn FnMut(String)) -> Result<Ideogram> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("image");
        let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?.clone();
        let te_gpu = gpus.get(1).cloned().unwrap_or_else(|| gpu.clone());
        let same = Arc::ptr_eq(&gpu, &te_gpu);
        let f = dit::Source::open(role(files, "transformer")?)?;
        if !matches!(f.what().as_str(), "ideogram" | "int8 ConvRot") {
            return Err(Error(format!("{ARCH}: the transformer file is a {} model, not Ideogram's DiT (an ideogram GGUF or ComfyUI's int8 ConvRot file)", f.what())));
        }
        let te_file = files.get("text-encoder").zip(files.get("tokenizer"));
        let te_b = match te_file {
            Some((p, _)) => te::plan_bytes(p)?,
            None => 0,
        };
        // the text encoder shares the DiT's card unless a second is given: it stays loaded beside the weights
        let magic = magic::files_of(&|r| files.get(r).cloned())?;
        let max_new = magic_tokens(None).unwrap_or(MAGIC_TOKENS);
        let reserve = if same { te_b } else { 0 } + vae::Vae::work_bytes(1 << 20) + dit::work_bytes(4096 + 1024);
        let free = |g: &Gpu| -> Result<u64> {
            let (total, free) = g.memory()?;
            Ok(free.unwrap_or(total))
        };
        if !same && te_b > 0 && te_b + (1u64 << 28) + MARGIN > free(&te_gpu)? {
            return Err(Error(format!("{ARCH}: the text encoder needs about {:.1} GiB on {}; {:.1} GiB are free", te_b as f64 / GIB, te_gpu.name, free(&te_gpu)? as f64 / GIB)));
        }
        let te = match te_file {
            Some((p, tk)) => Some(te::TextEncoder::load(p, tk, &te_gpu, log)?),
            None => {
                log(format!("{ARCH}: no text encoder / tokenizer file: the DiT alone (the gated Qwen3-VL-8B file is missing)"));
                None
            }
        };
        // the magic prompt's adapter, head and caches come to the encoder's card for a rewrite: that room is kept
        let reserve = match (&magic, &te) {
            (Some(m), Some(t)) if same => reserve + t.magic_bytes(&m.adapter_dir, &m.head, MAGIC_PROMPT_ROWS + max_new),
            _ => reserve,
        };
        let nsd = Nsd::new(&gpu)?;
        let dit = dit::Dit::load(&f, &nsd, reserve + MARGIN, log)?;
        let vae = match files.get("vae") {
            Some(p) => Some(vae::Vae::load(p, &nsd, log)?),
            None => None,
        };
        Ok(Ideogram { te, nsd, dit, vae, gpu, loaded: Instant::now(), load_s: t0.elapsed().as_secs_f64(), busy: Mutex::new(()), conds: Mutex::new(Vec::new()), magic, rewrites: magic::Cache::default(), revised: Mutex::new(None) })
    }

    fn encoder(&self) -> Result<&te::TextEncoder> {
        self.te.as_ref().ok_or_else(|| Error(format!("{ARCH}: no text encoder: the Qwen3-VL-8B file (qwen3vl_8b_int8_convrot.safetensors, gated) was not given")))
    }

    fn decoder(&self) -> Result<&vae::Vae> {
        self.vae.as_ref().ok_or_else(|| Error(format!("{ARCH}: no VAE file (flux2-vae.safetensors, gated) was given")))
    }

    /// The prompt through the text encoder and llm_cond_proj, the last few kept (every prompt is encoded once)
    pub(crate) fn condition(&self, prompt: &str) -> Result<Arc<dit::Prefix>> {
        if let Some((_, c)) = self.conds.lock().unwrap().iter().find(|(p, _)| p == prompt) {
            return Ok(c.clone());
        }
        let c = Arc::new(self.dit.prefix(&self.nsd, &self.encoder()?.encode(prompt)?)?);
        let mut list = self.conds.lock().unwrap();
        list.push((prompt.to_string(), c.clone()));
        if list.len() > 8 {
            list.remove(0);
        }
        Ok(c)
    }

    /// Whether this request's prompt goes through the magic prompt: Ideogram's own CLI rewrites by default, so does this unless the request
    /// (or NS_IDEO_MAGIC_PROMPT) says 0; a card without the adapter has none (asked for, that is an error), a prompt that already is a
    /// JSON caption is left as it is, and an edit runs as written (its magic prompt is not made yet)
    fn magic_wanted(&self, req: &ImageRequest) -> Result<bool> {
        let asked = magic_asked(req.extra.get("magic-prompt").map(String::as_str))?;
        if asked == Some(false) || is_caption(&req.prompt) {
            return Ok(false);
        }
        if self.magic.is_none() {
            return match asked {
                Some(true) => Err(Error(format!("{ARCH}: no magic prompt on this model: its card's magic-* files (Ideogram's magic_prompt_lora/, gated) were not given"))),
                _ => Ok(false),
            };
        }
        if req.edit.is_some() {
            // the magic prompt of an edit (it reads the reference pictures through the vision tower with the LoRA on it) is not made yet: an
            // edit runs its instruction as written whatever the option says (pages send the option's default, on, with every request)
            if asked == Some(true) {
                eprintln!("{ARCH}: magic prompt asked on an edit: not made for edits yet, the instruction runs as written");
            }
            return Ok(false);
        }
        Ok(true)
    }

    /// The caption the magic prompt writes for `prompt` (text to image, `aspect` "W:H"): from the last rewrites when this prompt, aspect,
    /// seed and token cap were written before, else the adapter and head loaded, two calls written, and kept. `each` is told as it writes
    /// (false: a cancel)
    pub(crate) fn rewrite(&self, prompt: &str, aspect: &str, seed: u64, max_new: usize, each: &mut dyn FnMut(usize) -> bool, log: &mut dyn FnMut(String)) -> Result<magic::Rewrite> {
        let key = magic::Cache::key(prompt, aspect, seed, max_new);
        if let Some(r) = self.rewrites.get(&key) {
            return Ok(r);
        }
        let (files, te) = (self.magic.as_ref().ok_or_else(|| Error(format!("{ARCH}: no magic prompt files")))?, self.encoder()?);
        let need = te.magic_bytes(&files.adapter_dir, &files.head, MAGIC_PROMPT_ROWS + max_new);
        let (total, free) = te.gpu.memory()?;
        let free = free.unwrap_or(total);
        if need + MARGIN > free {
            return Err(Error(format!("{ARCH}: the magic prompt needs about {:.1} GiB on {} and {:.1} GiB are free (magic-tokens lowers it; magic-prompt 0 goes without)", need as f64 / GIB, te.gpu.name, free as f64 / GIB)));
        }
        let r = magic::rewrite(te, files, prompt, aspect, seed, max_new, each, log)?;
        self.rewrites.put(key, r.clone());
        Ok(r)
    }

    /// Refuses a picture whose activations would not fit beside the weights (the card's free memory less the margin)
    fn check_room(&self, w: usize, h: usize, text: usize, refs: usize) -> Result<()> {
        let rows = w / 16 * (h / 16) + text + refs;
        let need = dit::work_bytes(rows) + vae::Vae::work_bytes(w * h) + (1u64 << 28);
        let (total, free) = self.gpu.memory()?;
        let free = free.unwrap_or(total);
        if need + MARGIN > free {
            return Err(Error(format!("{w}x{h}: its work needs about {:.1} GiB on {}; {:.1} GiB are free beside the model (a smaller size fits)", need as f64 / GIB,
                                     self.gpu.name, free as f64 / GIB)));
        }
        Ok(())
    }

    /// Latent tokens float32 [hw, 128] (the patch order (pi, pj, c)) from the starting tokens `start`: `sig`'s Euler steps
    /// over the DiT after `pre` and `refs`. The model's output is minus ComfyUI's velocity, so the step is x -= (s' - s) out
    pub(crate) fn sample(&self, pre: &dit::Prefix, refs: Option<&dit::Refs>, start: &[f32], hw: (usize, usize), sig: &[f32], step: &mut dyn FnMut(usize) -> Result<()>) -> Result<Vec<f32>> {
        let k = ffi::api()?;
        let gpu = &self.gpu;
        let n = hw.0 * hw.1 * dit::PATCH_IN;
        let mods = self.dit.mods(&self.nsd, sig)?;
        let lat = DevBuf::from_f32(gpu, start)?;
        for i in 0..sig.len() - 1 {
            let (s, sn) = (sig[i], sig[i + 1]);
            let v = self.dit.velocity(&self.nsd, pre, refs, &lat, hw, &mods[i], None)?;
            // SAFETY: n floats each.
            ffi::check(unsafe { (k.axpy)(gpu.raw(), lat.fp(), v.fp(), n as i64, -(sn - s)) }, "euler step")?;
            gpu.sync()?;
            step(i)?;
        }
        lat.to_f32()
    }
}

impl ImageEngine for Ideogram {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 1024, height: 1024, steps: STEPS, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: 1.0 }
    }
    fn samplers(&self) -> Vec<Sampler> {
        vec![Sampler::Euler]
    }
    fn schedules(&self) -> Vec<Schedule> {
        vec![Schedule::Shift]
    }
    /// the schedule is the model's own logit-normal one (mu / std / alpha are its card's, not a shift)
    fn shift(&self) -> bool {
        false
    }
    /// the dev model is guidance-distilled: no negative prompt, no guidance scale
    fn guidance(&self) -> bool {
        false
    }
    fn edits(&self) -> bool {
        self.dit.edits()
    }
    fn size_presets(&self) -> Option<SizePresets> {
        Some(SizePresets { ratios: RATIOS, pixels: PIXELS })
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    /// the caption the magic prompt wrote for the last request (None: the prompt went in as it was)
    fn revised_prompt(&self) -> Option<String> {
        self.revised.lock().unwrap().clone()
    }

    fn generate(&self, req: &ImageRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        let _one = self.busy.lock().unwrap();
        let d = self.defaults();
        let t0 = Instant::now();
        if req.negative.as_deref().is_some_and(|n| !n.trim().is_empty()) {
            return Err(Error("Ideogram-4.6-dev takes no negative prompt: it is distilled from guidance (one pass a step, no CFG)".into()));
        }
        if let Some(c) = req.cfg.filter(|c| *c != 0.0 && *c != 1.0) {
            return Err(Error(format!("cfg {c}: Ideogram-4.6-dev runs without guidance (leave cfg out, or 0 or 1)")));
        }
        if !req.loras.is_empty() {
            return Err(Error("loras: Ideogram-4.6-dev takes none".into()));
        }
        if req.rgba {
            return Err(Error("rgba: Ideogram-4.6-dev makes opaque pictures".into()));
        }
        if let Some(e) = &req.edit {
            if e.mask.is_some() {
                return Err(Error(format!("{ARCH}: masks are not part of this model's edits (describe the change; the references are all it sees)")));
            }
            if !e.condition || e.strength < 1.0 {
                return Err(Error(format!("{ARCH}: an edit is the pictures as references (condition on, strength 1): there is no img2img start")));
            }
        }
        let prompt = req.prompt.as_str();
        if prompt.trim().is_empty() {
            return Err(Error(format!("{ARCH}: an empty prompt")));
        }
        // the references: the picture and more, encoded to latents in the DiT's normalization
        let ref_pics: Vec<&Picture> = req.edit.iter().flat_map(|e| std::iter::once(&e.image).chain(e.refs.iter())).collect();
        let (dw, dh) = match ref_pics.first() {
            // the edit's canvas: the picture's size floored to the model's 32 (the reference workflow's)
            Some(p) => ((p.width as usize / 32 * 32).max(MIN_SIDE), (p.height as usize / 32 * 32).max(MIN_SIDE)),
            None => (d.width as usize, d.height as usize),
        };
        let (w, h) = (req.width.map_or(dw, |v| v as usize), req.height.map_or(dh, |v| v as usize));
        check_size(w, h)?;
        let steps = req.steps.unwrap_or(d.steps) as usize;
        if !(1..=100).contains(&steps) {
            return Err(Error(format!("{steps} steps: from 1 to 100 (the model's: {STEPS})")));
        }
        let te = self.encoder()?;
        let vae = self.decoder()?;
        let of = steps as u32;
        progress(Step { picture: 0, at: 0, of, seconds: t0.elapsed().as_secs_f64() })?;
        *self.revised.lock().unwrap() = None;
        // the magic prompt: the prompt becomes the caption the model was trained on (the first rewrite of a prompt takes about half a minute)
        let written;
        let prompt = if self.magic_wanted(req)? {
            let max_new = magic_tokens(req.extra.get("magic-tokens").map(String::as_str)).unwrap_or(MAGIC_TOKENS);
            let mut stop: Option<Error> = None;
            let r = self.rewrite(prompt, &magic::aspect_of(w, h), req.seed, max_new, &mut |_| match progress(Step { picture: 0, at: 0, of, seconds: t0.elapsed().as_secs_f64() }) {
                Ok(()) => true,
                Err(e) => {
                    stop = Some(e);
                    false
                }
            }, &mut |l| eprintln!("{l}"));
            let r = match (r, stop) {
                (_, Some(e)) => return Err(e),
                (r, None) => r?,
            };
            written = r.caption;
            *self.revised.lock().unwrap() = Some(written.clone());
            written.as_str()
        } else {
            prompt
        };
        self.check_room(w, h, te.ids(prompt).len(), 0)?;
        let sig = sigmas(steps, w, h, MU, STD, ALPHA);
        let pre = self.condition(prompt)?;
        let refs = if ref_pics.is_empty() {
            None
        } else {
            let mut lats = Vec::new();
            for p in &ref_pics {
                lats.push(vae.encode(&self.nsd, p)?);
            }
            Some(self.dit.refs(&self.nsd, &lats)?)
        };
        let (gh, gw) = (h / 16, w / 16);
        let mut out = Vec::new();
        for p in 0..req.n.max(1) {
            // torch.randn [128, gh, gw] (comfy's layout), the model reads it as patches
            let start = dit::patchify(&noise(req.seed + p as u64, dit::PATCH_IN * gh * gw), gh, gw);
            let mut step = |i: usize| progress(Step { picture: p, at: i as u32 + 1, of, seconds: t0.elapsed().as_secs_f64() });
            let lat = self.sample(&pre, refs.as_ref(), &start, (gh, gw), &sig, &mut step)?;
            let (rgb, pw, ph) = vae.decode(&self.nsd, &lat, gh, gw)?;
            out.push(Picture { width: pw as u32, height: ph as u32, channels: 3, data: rgb });
        }
        Ok(out)
    }

    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} in Rust and SYCL: the DiT and VAE on {}, the text encoder on {} (loaded {:.0} s ago)", self.gpu.name,
                     self.te.as_ref().map_or("(none)", |t| t.gpu.name.as_str()), self.loaded.elapsed().as_secs_f64())]
    }
}

/// Ideogram46's latent statistics (ComfyUI `latent_formats.Ideogram46`): the DiT's latents are the FLUX.2 VAE's batch-normalized
/// ones as `ideogram = flux2 * scale + shift`, per channel of the packed 128 (c * 4 + pi * 2 + pj)
#[allow(clippy::excessive_precision)]
pub const LATENT_SCALE: [f32; 128] = [
    1.0997508, 1.0879266, 1.0847897, 1.0787898, 1.0409388, 1.0377033, 1.0472225, 1.0432754, 0.99835718, 1.0045767,
    0.99656679, 1.0007486, 0.98026808, 0.96844267, 0.96630165, 0.95786013, 1.0550235, 1.0492188, 1.0486571, 1.0472407,
    1.0270466, 1.009937, 1.0367877, 1.019348, 1.1056394, 1.1004371, 1.1049393, 1.0999753, 1.081318, 1.081477,
    1.0825678, 1.0799729, 0.97559607, 0.97834218, 0.98870259, 0.9904078, 1.1537695, 1.1352384, 1.1456165, 1.1485253,
    1.122196, 1.1210519, 1.1239154, 1.1280181, 1.1047489, 1.0984595, 1.1084591, 1.104556, 1.0763669, 1.0714101,
    1.0719786, 1.0670734, 1.1507925, 1.1533179, 1.1513295, 1.1529035, 1.0252348, 1.021846, 1.0239482, 1.0230915,
    0.97807492, 0.98259656, 0.97734866, 0.9770959, 1.0835666, 1.0822635, 1.0819719, 1.0816311, 1.0888263, 1.0826917,
    1.0861879, 1.0855199, 1.0928028, 1.0865344, 1.0921121, 1.0917141, 1.0035196, 0.99953866, 1.0064265, 1.0049836,
    1.0825116, 1.0762028, 1.0824502, 1.0755976, 1.0889732, 1.0940681, 1.0951063, 1.0896253, 1.0891044, 1.0902681,
    1.0881051, 1.089138, 1.1103998, 1.1063806, 1.1098268, 1.1069829, 1.0523278, 1.0400512, 1.0566604, 1.0425203,
    1.1457594, 1.1407889, 1.1401787, 1.1402621, 1.0420462, 1.0378742, 1.0586632, 1.0498628, 1.0459853, 1.0473909,
    1.0437312, 1.0449666, 0.97833349, 0.98377942, 0.97795346, 0.97828927, 1.0354514, 1.0283534, 1.0330073, 1.0278732,
    1.0664949, 1.0651445, 1.0693036, 1.0663133, 1.0517942, 1.0504279, 1.0431164, 1.0401514,
];
#[allow(clippy::excessive_precision)]
pub const LATENT_SHIFT: [f32; 128] = [
    -0.053351695, -0.059552484, -0.057423481, -0.060648232, -0.046543153, -0.049497806, -0.037066585, -0.036752428,
    -0.17101665, -0.16785292, -0.17228185, -0.16708816, -0.15741125, -0.1555729, -0.15066089, -0.14913243,
    0.082497359, 0.089308536, 0.077610366, 0.080634617, 0.10447923, 0.11294711, 0.080680553, 0.091880745,
    -0.026689291, -0.026830258, -0.030837626, -0.028528073, 0.065895903, 0.066805032, 0.059788671, 0.060079861,
    0.075806277, 0.075101855, 0.081409349, 0.083540813, 0.10769732, 0.101431, 0.11835852, 0.11781283, -0.010074688,
    -0.01605848, -0.0045449824, -0.0073686456, -0.017110593, -0.013883664, -0.01333995, -0.012520937, -0.06087967,
    -0.062934176, -0.058534095, -0.061045847, 0.051044211, 0.049115312, 0.046481986, 0.049958938, -0.17744182,
    -0.18066527, -0.17395891, -0.1791737, 0.10463463, 0.1099917, 0.09726692, 0.096549375, -0.24653694, -0.24722817,
    -0.23661023, -0.24279735, -0.0034748322, -0.00060156072, -0.0017669601, 0.0057117311, 0.048732481, 0.046371067,
    0.055231514, 0.049718989, 0.038282741, 0.038031581, 0.033510955, 0.037498385, 0.085083714, 0.0814165, 0.084093512,
    0.082934199, -0.015988886, -0.017991053, -0.011538958, -0.013104155, 0.14944306, 0.14553683, 0.15419636,
    0.15207424, -0.13986795, -0.13735646, -0.15575202, -0.15023613, 0.059424614, 0.070419997, 0.055270466,
    0.066260378, -0.082859313, -0.08483998, -0.090503809, -0.092090036, -0.0048727634, 0.0028873363, -0.027038762,
    -0.015874432, -0.15406139, -0.15027591, -0.15512416, -0.14999216, 0.067705546, 0.063620461, 0.073422595,
    0.071244098, 0.098291568, 0.097612492, 0.10337166, 0.10057332, 0.17491868, 0.17682759, 0.17716946, 0.17831903,
    0.028496772, 0.027506596, 0.017347699, 0.01660836,
];

#[cfg(test)]
mod tests {
    #[test]
    fn the_inverse_normal_cdf_is_accurate() {
        assert!((super::ndtri(0.5)).abs() < 1e-15);
        assert!((super::ndtri(0.975) - 1.959_963_984_540_054).abs() < 1e-12);
        assert!((super::ndtri(1e-6) + 4.753_424_308_822_899).abs() < 1e-10);
        assert!((super::ndtri(0.999_999_9) - 5.199_337_582_192_817).abs() < 1e-9);
        assert_eq!(super::ndtri(0.0), f64::NEG_INFINITY);
    }

    #[test]
    fn the_levels_fall_from_one_to_zero() {
        let s = super::sigmas(12, 1024, 1024, super::MU, super::STD, super::ALPHA);
        assert_eq!(s.len(), 13);
        assert_eq!(*s.last().unwrap(), 0.0);
        assert!(s[0] > 0.999 && s[0] < 1.0);
        assert!(s.windows(2).all(|w| w[0] > w[1]));
        // a bigger picture starts noisier for longer: its middle level is higher
        let big = super::sigmas(12, 2048, 2048, super::MU, super::STD, super::ALPHA);
        assert!(big[6] > s[6]);
    }

    #[test]
    fn sizes_are_multiples_of_16_in_range() {
        assert!(super::check_size(1024, 1024).is_ok());
        assert!(super::check_size(1344, 768).is_ok());
        assert!(super::check_size(1000, 1000).is_err());
        assert!(super::check_size(128, 1024).is_err());
        assert!(super::check_size(2048, 2048).is_ok());
        assert!(super::check_size(4096, 2048).is_err());
    }

    #[test]
    fn the_noise_is_torchs() {
        // torch.manual_seed(0); torch.randn(4, 4)
        let want = [-1.1258, -1.1524, -0.2506, -0.4339, 0.8487, 0.6920, -0.3160, -2.1152, 0.3223, -1.2633, 0.3500, 0.3081, 0.1198, 1.2377, 1.1168, -0.2473];
        let got = super::noise(0, 16);
        assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-4), "{got:?}");
    }
}
