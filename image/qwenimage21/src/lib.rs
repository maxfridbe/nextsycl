//! Qwen-Image 2.1 on Intel Arc (SYCL): text to image, the whole pipeline on one GPU.
//!
//! ```text
//!   prompt -> chat template -> Qwen3-VL 8B text tower (int8 ConvRot, nextsycl-qwen3vl) -> last hidden state, the
//!     system turn's tokens dropped
//!   noise [h/16 * w/16, 64] (seeded) -> Euler over the flow-matching sigmas (sched.rs), the DiT's velocity each step
//!     (dit.rs: the text's keys / values computed once, then image rows only)
//!   latents -> VAE decoder (vae.rs) -> RGBA
//! ```
//!
//! The weights are the files the catalog lists (`nextsycl models pull qwen-image-2.1-q8`): the transformer as a GGUF
//! (Q8_0 / BF16 dequantized to half at load), the text encoder as ComfyUI's int8 ConvRot safetensors, the VAE in
//! bf16, the tokenizer's tokenizer.json. `check` compares each stage with the reference's dumps
//! (reference/qwenimage21/ref.py, run on the same quantized files).
//! The official Qwen-Image 2.1 Turbo card instead supplies two BF16 transformer shards, the original
//! Qwen3-VL encoder and Diffusers VAE. It uses the checkpoint's fixed eight-step schedule.

pub mod check;
pub mod dit;
mod ffi;
mod official;
pub mod prof;
pub mod sched;
pub mod vae;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_diffusion::lora::Delta;
use nextsycl_gguf::Gguf;
use nextsycl_image::{At, Defaults, EngineOption, Error, ImageEngine, ImageKind, ImageRequest, LoadOptions, LoraUse, ModelFiles, Picture, Result, Sampler, Schedule, Step};
use nextsycl_qwen3vl::TextEncoder;

pub const ARCH: &str = "qwen-image-2.1";
pub const ROLES: &[&str] = &["transformer", "text-encoder", "vae", "tokenizer"];

const GIB: f64 = (1u64 << 30) as f64;

/// What the load check counts beside the weights: a picture's buffers with the kernels' scratch (measured with
/// NS_QI_MEM: 1024 x 1024 at most 2.0 GiB, its decode; 2048 x 2048 6.5 GiB whole) and 1.5 GiB kept free. Each request
/// is checked again for its own size (`room_for`), and a decode that would not fit goes in bands
const ACTIVATIONS: u64 = 5 << 30;

/// The kernels' own scratch beside a step's buffers (oneDNN's, the attention's): `dit::step_bytes` came within
/// 0.1 GiB of the 2.55 GiB measured at 2048 x 2048
const SCRATCH: u64 = 1 << 29;

/// The prompt's chat turn; the system turn's tokens are dropped from the encoding
/// What the model was trained to read for a picture with an alpha channel (a prompt that says so already is left as it is)
const RGBA_PREFIX: &str = "This is an RGBA image with transparency. ";
const RGBA_SUFFIX: &str = " The image has alpha channel and the background is transparent.";

/// A transparent picture's prompt: without the sentences the model draws the background solid, and alpha comes out
/// opaque (rgba on its own only keeps the decoder's fourth channel)
pub fn rgba_prompt(prompt: &str) -> String {
    let p = prompt.trim().trim_end_matches('.');
    if p.to_lowercase().starts_with("this is an rgba image") {
        prompt.to_string()
    } else {
        format!("{RGBA_PREFIX}{p}.{RGBA_SUFFIX}")
    }
}

const SYSTEM: &str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

/// The VAE's latent statistics (diffusers' vae/config.json latents_mean / latents_std), per channel
#[allow(clippy::approx_constant)] // measured statistics, not -pi / 6
const LATENT_MEAN: [f32; 64] = [
    0.5126, 0.7721, -0.0631, 1.3506, -0.7855, -2.1025, -0.3458, 1.3722, 1.8873, -1.7177, -0.651, 0.2732, 0.7562, -0.6163, -1.0277, 3.8363,
    2.021, 0.0472, 0.932, 2.0087, 2.4954, -0.1391, -1.4249, 1.8464, -0.5236, 1.2826, 3.7046, -1.3035, 2.7286, -1.4518, -1.9036, -1.9955,
    -0.0342, -1.0265, -0.7636, 3.0555, 0.0746, -3.0751, -0.1076, 1.7376, -1.0914, -1.9435, -0.2784, -1.368, 0.4809, -0.4433, 0.3764, 0.5729,
    -2.0595, 1.096, -1.326, -2.0211, -5.0179, 0.5275, 4.0162, 1.8505, 0.3026, 1.9373, 1.4937, 0.2632, 0.5547, -1.7121, -0.1562, 0.0304,
];
const LATENT_STD: [f32; 64] = [
    3.2001, 3.2936, 3.4321, 3.0091, 3.1061, 4.0379, 4.0705, 3.791, 3.0785, 3.65, 3.9308, 3.0904, 2.8778, 3.7675, 3.732, 5.0756, 3.2864,
    4.0397, 3.1317, 4.0443, 2.9249, 3.9454, 3.0988, 4.2489, 3.4896, 3.8513, 3.9323, 3.4719, 3.7498, 4.283, 3.5694, 4.2467, 3.9037, 3.2947,
    5.077, 3.5075, 3.27, 3.4767, 2.8063, 5.1125, 3.5327, 4.7833, 3.1286, 4.1819, 3.8527, 3.8312, 3.5605, 4.3875, 3.9624, 4.0168, 3.5643,
    4.055, 5.5614, 4.2963, 4.408, 3.4959, 3.8747, 3.7608, 3.5735, 3.149, 3.7662, 3.6746, 3.4563, 3.8161,
];

/// The options it takes (`--opt-NAME`: at load the variable named; per request a field of the request's `options`)
pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "int8", env: "NS_QI_INT8", value: "0|1", help: "the DiT's block matrices in int8 ConvRot (~1.4x a step, half the VRAM)", at: At::Load },
    EngineOption { name: "sigmas", env: "NS_QI_SIGMAS", value: "1,X,...", help: "the noise levels from 1 down (a few-step model's own; its step count)", at: At::Both },
    EngineOption { name: "kv8", env: "NS_QI_KV8", value: "auto|0|1", help: "the prompt's (and an edit's pictures') k|v kept for the steps in 8 bits: auto when half would not fit beside the model, 1 always, 0 never", at: At::Both },
    EngineOption { name: "sigma-shift", env: "NS_QI_SIGMA_SHIFT", value: "dynamic|none", help: "the size's shift on those levels, or as given", at: At::Both },
];

/// This engine's registry entry
pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH], name: "Qwen-Image 2.1 (7B single-stream DiT, Qwen3-VL text encoder, RGBA VAE)", roles: ROLES, load, options: OPTIONS }
}

/// A sigma preset from its two settings (each `None`: not given)
/// NS_QI_KV8 / a request's `kv8`: auto (None), 1, 0
fn kv8_of(v: Option<&str>) -> Result<Option<bool>> {
    match v.map(str::trim) {
        None | Some("") | Some("auto") => Ok(None),
        Some("1") | Some("true") => Ok(Some(true)),
        Some("0") | Some("false") => Ok(Some(false)),
        Some(x) => Err(Error(format!("kv8 {x:?}: auto, 0 or 1"))),
    }
}

fn preset_of(sigmas: Option<String>, shift: Option<String>) -> Result<Option<Preset>> {
    let Some(v) = sigmas else { return Ok(None) };
    let bad = || Error(format!("sigmas {v}: numbers from 1 down, comma separated"));
    let nodes: Vec<f64> = v.split(',').map(|x| x.trim().parse::<f64>()).collect::<std::result::Result<_, _>>().map_err(|_| bad())?;
    if nodes.is_empty() || nodes.windows(2).any(|w| w[0] <= w[1]) || nodes[0] > 1.0 || *nodes.last().unwrap() <= 0.0 {
        return Err(bad());
    }
    let dynamic = match shift.as_deref() {
        None | Some("dynamic") => true,
        Some("none") => false,
        Some(x) => return Err(Error(format!("sigma-shift {x}: dynamic or none"))),
    };
    Ok(Some(Preset { nodes, dynamic }))
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(QwenImage21::load(files, gpu, o, log)?))
}

/// A few-step model's (or LoRA's) sigma preset: `NS_QI_SIGMAS` (its nodes, from 1 down; 0 is appended) and
/// `NS_QI_SIGMA_SHIFT` (`dynamic`: the size's exponential shift on them, as diffusers' pipeline does; `none`: as given)
#[derive(Clone, Debug)]
pub struct Preset {
    pub nodes: Vec<f64>,
    pub dynamic: bool,
}

pub struct QwenImage21 {
    pub nsd: Nsd,
    pub preset: Option<Preset>,
    pub te: TextEncoder,
    pub dit: dit::Dit,
    pub vae: vae::Vae,
    loaded: Instant,
    load_s: f64,
    /// what the loaded model holds on its card (the load check's estimate)
    resident: u64,
    /// NS_QI_KV8: the prefix's k|v in 8 bits - None: when half would not fit (auto), Some: always / never
    kv8: Option<bool>,
    /// LoRA files read for requests (their updates at strength 1), the last few kept: a request's LoRAs are put on
    /// the GPU from here (dit::Side), not read again
    lora_cache: std::sync::Mutex<Vec<(PathBuf, Arc<Vec<Delta>>)>>,
}

/// LoRA files kept read (host memory: a rank-64 LoRA of this model is ~0.6 GB as float32)
const LORA_CACHE: usize = 3;

/// A request's LoRAs on the side path while it lives (dit::Dit::set_side): dropped with it
pub struct SideOn<'a>(&'a dit::Dit);

impl Drop for SideOn<'_> {
    fn drop(&mut self) {
        self.0.set_side(None);
    }
}

/// A role's file, or why not
fn role<'f>(files: &'f ModelFiles, r: &str) -> Result<&'f Path> {
    files.get(r).map(|p| p.as_path()).ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// The pipeline's calculate_dimensions: `area` at aspect `ratio` (width / height), sides rounded to multiples of 32
/// (Python's round: halves to even)
pub fn dims(area: f64, ratio: f64) -> (usize, usize) {
    let w = (area * ratio).sqrt();
    let h = w / ratio;
    let r = |x: f64| -> usize {
        let q = x / 32.0;
        let f = q.floor();
        let n = if (q - f - 0.5).abs() < 1e-12 { if f as i64 % 2 == 0 { f } else { f + 1.0 } } else { q.round() };
        (n as usize).max(1) * 32
    };
    (r(w), r(h))
}

/// A seeded standard-normal draw (splitmix64, Box-Muller): the starting noise
pub fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n + 1);
    while out.len() < n {
        let (u, v) = (next().max(1e-300), next());
        let r = (-2.0 * u.ln()).sqrt();
        out.push((r * (std::f64::consts::TAU * v).cos()) as f32);
        out.push((r * (std::f64::consts::TAU * v).sin()) as f32);
    }
    out.truncate(n);
    out
}

impl QwenImage21 {
    /// The model on `gpu`, `o.merge_loras` merged into its DiT, its settings from `o` (`NS_QI_INT8`, the sigma preset)
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<QwenImage21> {
        let loras = &o.merge_loras;
        let second = files.get("transformer-2");
        let preset = preset_of(o.setting("NS_QI_SIGMAS").or_else(|| second.map(|_| official::SIGMAS.into())),
                               o.setting("NS_QI_SIGMA_SHIFT").or_else(|| second.map(|_| "none".into())))?;
        if let Some(p) = &preset {
            log(format!("sigmas: a {}-step preset ({})", p.nodes.len(), if p.dynamic { "the size's shift" } else { "as given" }));
        }
        let t0 = Instant::now();
        nextsycl_core::use_kind("image");
        // the xe driver has no out-of-memory error - an allocation past the card spills to host RAM and can take the
        // machine down - so the plan is checked first: the DiT in half (int8: a byte a weight), the encoder and VAE as stored, the
        // activations of a 1024 x 1024 picture, 1.5 GiB kept free
        let first = role(files, "transformer")?;
        let f: Box<dyn official::Weights> = match second {
            Some(b) => Box::new(official::Shards::open(first, b)?),
            None => Box::new(Gguf::open(first).map_err(|e| Error(e.0))?),
        };
        let size = |r: &str| -> Result<u64> { std::fs::metadata(role(files, r)?).map(|m| m.len()).map_err(|e| Error(format!("{r}: {e}"))) };
        let int8 = o.setting("NS_QI_INT8").is_some_and(|v| v == "1");
        let kv8 = kv8_of(o.setting("NS_QI_KV8").as_deref())?;
        let dit_b = f.elements() * if int8 { 1 } else { 2 };
        // Turbo keeps the vision tower in float32. Allow another GiB for the streamed
        // BF16 language projection, its FP32 expansion and FP32 DiT input layers.
        let te_b = if second.is_some() { 3 << 30 } else { size("text-encoder")? };
        let need = dit_b + te_b + size("vae")? + ACTIVATIONS;
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error(format!("{ARCH} needs about {:.1} GiB on {}; {:.1} GiB are free", need as f64 / GIB, gpu.name, free as f64 / GIB)));
        }
        let nsd = Nsd::new(gpu)?;
        let encoder = if second.is_some() { TextEncoder::load_bf16 } else { TextEncoder::load };
        let te = encoder(role(files, "text-encoder")?, role(files, "tokenizer")?, gpu, log)?;
        let mut deltas = Vec::new();
        for l in loras {
            let d = nextsycl_diffusion::lora::read(&l.path, l.scale).map_err(Error)?;
            log(format!("LoRA {} x {}: {} matrices, rank {}", l.name, l.scale, d.len(), d.first().map_or(0, |x| x.r)));
            deltas.extend(d);
        }
        let dit = dit::Dit::load(f.as_ref(), &nsd, int8, &deltas, log)?;
        let vae = vae::Vae::load(role(files, "vae")?, &nsd, (LATENT_MEAN.to_vec(), LATENT_STD.to_vec()), log)?;
        Ok(QwenImage21 { nsd, preset, te, dit, vae, loaded: Instant::now(), load_s: t0.elapsed().as_secs_f64(), resident: need - ACTIVATIONS, kv8,
                         lora_cache: std::sync::Mutex::new(Vec::new()) })
    }

    /// What a `w` x `h` picture after a prefix of `p` rows needs on the card at most (the denoise's or the decode's
    /// buffers, the kernels' scratch, and the VAE encodes of the pictures in `encodes`, W x H each: an edit's or an
    /// img2img's), and whether it has that now: a plain error when the card could never hold it beside the model, no
    /// room when it could on an emptier card. `kv8`: the prefix's k|v in 8 bits (None: only when half would not fit
    /// now); answers whether they are
    pub fn room_for(&self, w: usize, h: usize, p: usize, encodes: &[(usize, usize)], kv8: Option<bool>) -> Result<bool> {
        let (lh, lw) = (h / 16, w / 16);
        let enc = encodes.iter().map(|(ew, eh)| self.vae.encode_bytes(*eh, *ew)).max().unwrap_or(0);
        let need_of = |kv8: bool| (self.dit.denoise_bytes(lh * lw, p, kv8) + SCRATCH).max(self.vae.min_bytes(lh, lw)).max(enc) + vae::MARGIN;
        let gpu = &self.nsd.gpu;
        let (total, free) = gpu.memory()?;
        let mut free = free.unwrap_or(total);
        let half = need_of(false);
        if kv8.is_none() && half > free {
            // the kernels' scratch and primitives from earlier requests: given back before choosing 8 bits
            self.nsd.trim()?;
            let (t, f) = gpu.memory()?;
            free = f.unwrap_or(t);
        }
        let kv8 = kv8.unwrap_or(half > free || half + self.resident > total);
        let need = need_of(kv8);
        if need > free {
            // the kernels' scratch and primitives from earlier requests (a 1024 edit's left 0.85 GiB): given back first
            self.nsd.trim()?;
            let (t, f) = gpu.memory()?;
            free = f.unwrap_or(t);
        }
        if need + self.resident > total {
            return Err(Error(format!("{ARCH}: {w}x{h} needs {:.1} GiB on {} beside the model's {:.1} GiB, and the card has {:.1} in all: a smaller size",
                                     need as f64 / GIB, gpu.name, self.resident as f64 / GIB, total as f64 / GIB)));
        }
        if need > free {
            return Err(Error::no_room(format!("{ARCH}: {w}x{h} needs {:.1} GiB more on {} ({:.1} GiB free)", (need - free) as f64 / GIB, gpu.name,
                                              free as f64 / GIB)));
        }
        Ok(kv8)
    }

    /// A LoRA file's updates at strength 1: from the cache, else read (and kept, the oldest let go)
    fn lora_deltas(&self, path: &Path) -> Result<Arc<Vec<Delta>>> {
        let mut c = self.lora_cache.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(i) = c.iter().position(|(p, _)| p == path) {
            let hit = c.remove(i);
            let d = hit.1.clone();
            c.push(hit);
            return Ok(d);
        }
        let d = Arc::new(nextsycl_diffusion::lora::read(path, 1.0).map_err(Error)?);
        c.push((path.to_path_buf(), d.clone()));
        while c.len() > LORA_CACHE {
            c.remove(0);
        }
        Ok(d)
    }

    /// Put a request's LoRAs on the side path (each beside the matrix it names, at its strength) until the guard drops
    pub fn side_on(&self, loras: &[LoraUse]) -> Result<SideOn<'_>> {
        let t0 = Instant::now();
        let read: Vec<(Arc<Vec<Delta>>, f32)> = loras.iter().map(|l| Ok((self.lora_deltas(&l.path)?, l.scale))).collect::<Result<_>>()?;
        let all: Vec<(&Delta, f32)> = read.iter().flat_map(|(d, s)| d.iter().map(move |x| (x, *s))).collect();
        let side = self.dit.side(&self.nsd, &all)?;
        eprintln!("LoRAs {} on the side path: {} updates, {:.0} MiB, {:.2} s", loras.iter().map(|l| format!("{}:{}", l.name, l.scale)).collect::<Vec<_>>().join(", "),
                  all.len(), side.bytes as f64 / (1 << 20) as f64, t0.elapsed().as_secs_f64());
        self.dit.set_side(Some(side));
        Ok(SideOn(&self.dit))
    }

    /// The prompt's tokens (the whole chat turn) and how many lead the turn (the system's, dropped)
    pub fn tokens(&self, prompt: &str) -> (Vec<u32>, usize) {
        let ids = self.te.tokenize(&format!("{SYSTEM}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"));
        let drop = self.te.tokenize(SYSTEM).len();
        (ids, drop)
    }

    /// The text's embedding for the DiT: float32 [T, 4096] on the GPU, T tokens after the system turn
    pub fn encode(&self, prompt: &str) -> Result<(DevBuf, usize)> {
        let (ids, drop) = self.tokens(prompt);
        let all = self.te.encode_ids(&self.nsd, &ids)?;
        let t = ids.len() - drop;
        let d = self.te.hidden;
        let out = DevBuf::f32(&self.nsd.gpu, t * d)?;
        out.copy_within(0, &all, drop * d * 4, t * d * 4)?;
        // `all` is freed on return: the copy first
        self.nsd.gpu.sync()?;
        Ok((out, t))
    }

    /// Denoise with any of the shared samplers (nextsycl_diffusion::samplers: ComfyUI's, on the host): the latents
    /// come back each model call, the x0 prediction is x - sigma v (v with true guidance when `neg` is given). `x`:
    /// the starting noise [h * w, 64] (scaled to the first sigma here); returns the latents at the last sigma.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn denoise_sampled(&self, embeds: &DevBuf, tokens: usize, pads: &[bool], neg: Option<(&DevBuf, usize, &[bool], f32)>,
                           conds: &[(&DevBuf, (usize, usize))], x: Vec<f32>, hw: (usize, usize), sigmas: &[f32], sampler: Sampler, seed: u64, kv8: bool,
                           each: &mut dyn FnMut(usize) -> Result<()>) -> Result<Vec<f32>> {
        let k = ffi::api()?;
        let gpu = &self.nsd.gpu;
        let pre = self.dit.prefix_with(&self.nsd, embeds, tokens, self.te.hidden, pads, conds, kv8)?;
        let npre = neg.map(|(e, t, np, s)| Ok::<_, Error>((self.dit.prefix_with(&self.nsd, e, t, self.te.hidden, np, conds, kv8)?, s))).transpose()?;
        let n = hw.0 * hw.1 * dit::LATENT;
        let lat = DevBuf::f32(gpu, n)?;
        let mut failed: Option<Error> = None;
        let mut model = |x: &[f32], sigma: f32| -> std::result::Result<Vec<f32>, String> {
            let run = || -> Result<Vec<f32>> {
                lat.write(0, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                let mut v = self.dit.velocity(&self.nsd, &pre, &lat, hw, sigma, None)?;
                if let Some((np, scale)) = &npre {
                    let vn = self.dit.velocity(&self.nsd, np, &lat, hw, sigma, None)?;
                    // SAFETY: n floats each.
                    ffi::check(unsafe { (k.axpy)(gpu.raw(), v.fp(), vn.fp(), n as i64, -1.0) }, "guidance")?;
                    ffi::check(unsafe { (k.axpy)(gpu.raw(), vn.fp(), v.fp(), n as i64, *scale) }, "guidance")?;
                    v = vn;
                }
                let v = v.to_f32()?;
                Ok(x.iter().zip(&v).map(|(a, b)| a - sigma * b).collect())
            };
            run().map_err(|e| e.0)
        };
        // the samplers' own draws: a stream a call, from the seed (apart from the starting noise's)
        let mut draw = 0u64;
        let mut noise_fn = |m: usize| -> Vec<f32> {
            draw += 1;
            noise(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(draw), m)
        };
        let start: Vec<f32> = x.iter().map(|v| v * sigmas[0]).collect();
        let mut step = |i: usize| {
            if failed.is_none() {
                if let Err(e) = each(i) {
                    failed = Some(e);
                }
            }
        };
        let out = nextsycl_diffusion::samplers::sample(sampler, &mut model, start, sigmas, &mut noise_fn, &mut step).map_err(Error)?;
        if let Some(e) = failed {
            return Err(e);
        }
        // ComfyUI's inverse noise scaling for a schedule that stops above 0
        let last = *sigmas.last().unwrap_or(&0.0);
        Ok(if last > 0.0 { out.iter().map(|v| v / (1.0 - last)).collect() } else { out })
    }

    /// An edit's pictures: each resized to the output area at its own aspect (multiples of 32, PIL's Lanczos), seen by
    /// the vision tower over white, and encoded by the VAE (RGBA in [-1, 1]): (what the text encoder takes, the
    /// latents and their size)
    #[allow(clippy::type_complexity)]
    pub fn pictures(&self, pics: &[Picture], area: usize) -> Result<(Vec<nextsycl_qwen3vl::vision::Seen>, Vec<(DevBuf, (usize, usize))>)> {
        let vis = self.te.vision.as_ref().ok_or_else(|| Error(format!("{ARCH}: the text encoder's file has no vision tower (edits need it)")))?;
        let mut seen = Vec::new();
        let mut lats = Vec::new();
        for p in pics {
            let (w, h) = dims(area as f64, p.width as f64 / p.height as f64);
            let r = p.rgba().resize_lanczos(w as u32, h as u32);
            let rgb: Vec<f32> = r.data.as_chunks::<4>().0.iter().flat_map(|c| {
                let a = c[3] as f32 / 255.0;
                [0, 1, 2].map(|i| (c[i] as f32 * a + 255.0 * (1.0 - a)).round())
            }).collect();
            seen.push(vis.see(&self.nsd, &rgb, h, w)?);
            let px: Vec<f32> = r.data.iter().map(|v| *v as f32 / 255.0 * 2.0 - 1.0).collect();
            let l = self.vae.encode(&self.nsd, &px, h, w)?;
            lats.push((DevBuf::from_f32(&self.nsd.gpu, &l)?, (h / 16, w / 16)));
        }
        Ok((seen, lats))
    }

    /// An edit's prompt with its pictures: (the text's embedding after the system turn, its tokens, which of them are
    /// picture slots)
    pub fn encode_edit(&self, prompt: &str, seen: &[nextsycl_qwen3vl::vision::Seen]) -> Result<(DevBuf, usize, Vec<bool>)> {
        let ids = self.edit_ids(prompt, &seen.iter().map(|v| v.n).collect::<Vec<_>>())?;
        let pad = self.te.tok.id("<|image_pad|>").ok_or_else(|| Error("the tokenizer has no <|image_pad|>".into()))?;
        let drop = self.te.tokenize(SYSTEM).len();
        let refs: Vec<&nextsycl_qwen3vl::vision::Seen> = seen.iter().collect();
        let all = self.te.encode_seen(&self.nsd, &ids, &refs, usize::MAX)?;
        let t = ids.len() - drop;
        let d = self.te.hidden;
        let out = DevBuf::f32(&self.nsd.gpu, t * d)?;
        out.copy_within(0, &all, drop * d * 4, t * d * 4)?;
        self.nsd.gpu.sync()?;
        Ok((out, t, ids[drop..].iter().map(|i| *i == pad).collect()))
    }

    /// An edit prompt's ids: the template with a slot a picture, each slot's `<|image_pad|>` expanded to the picture's
    /// `tokens[k]` merged tokens
    pub fn edit_ids(&self, prompt: &str, tokens: &[usize]) -> Result<Vec<u32>> {
        let slots: Vec<String> = (1..=tokens.len()).map(|i| format!("<image{i}><|vision_start|><|image_pad|><|vision_end|>")).collect();
        let prompt = if prompt.is_empty() { " " } else { prompt };
        let text = format!("{SYSTEM}<|im_start|>user\n{}{prompt}<|im_end|>\n<|im_start|>assistant\n", slots.join(" "));
        let pad = self.te.tok.id("<|image_pad|>").ok_or_else(|| Error("the tokenizer has no <|image_pad|>".into()))?;
        // each picture's one placeholder expanded to its merged tokens
        let mut ids = Vec::new();
        let mut k = 0;
        for id in self.te.tokenize(&text) {
            if id == pad {
                let n = *tokens.get(k).ok_or_else(|| Error("more picture slots than pictures".into()))?;
                ids.extend(std::iter::repeat_n(pad, n));
                k += 1;
            } else {
                ids.push(id);
            }
        }
        Ok(ids)
    }

    /// Denoise `lat` (float32 [h * w, 64], the noise, in place) over `sigmas` after the text `embeds`
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(&self, embeds: &DevBuf, tokens: usize, lat: &DevBuf, hw: (usize, usize), sigmas: &[f32], each: &mut dyn FnMut(usize, &DevBuf) -> Result<()>)
                   -> Result<()> {
        self.denoise_cfg(embeds, tokens, &[], None, &[], lat, hw, sigmas, false, each)
    }

    /// `denoise` with true classifier-free guidance when `neg` is given: (the negative prompt's embedding, its tokens,
    /// its picture slots, the scale) - two passes a step, v = v_neg + scale (v - v_neg), as the pipeline's
    /// true_cfg_scale - and an edit's condition pictures: `pads` (the prompt's picture slots) and `conds` (their
    /// latents and latent sizes)
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn denoise_cfg(&self, embeds: &DevBuf, tokens: usize, pads: &[bool], neg: Option<(&DevBuf, usize, &[bool], f32)>, conds: &[(&DevBuf, (usize, usize))],
                       lat: &DevBuf, hw: (usize, usize), sigmas: &[f32], kv8: bool, each: &mut dyn FnMut(usize, &DevBuf) -> Result<()>) -> Result<()> {
        let k = ffi::api()?;
        let pre = self.dit.prefix_with(&self.nsd, embeds, tokens, self.te.hidden, pads, conds, kv8)?;
        let npre = neg.map(|(e, t, np, s)| Ok::<_, Error>((self.dit.prefix_with(&self.nsd, e, t, self.te.hidden, np, conds, kv8)?, s))).transpose()?;
        let n = hw.0 * hw.1 * dit::LATENT;
        for i in 0..sigmas.len() - 1 {
            prof::reset_clock(&self.nsd)?;
            let mut v = self.dit.velocity(&self.nsd, &pre, lat, hw, sigmas[i], None)?;
            if let Some((np, scale)) = &npre {
                let vn = self.dit.velocity(&self.nsd, np, lat, hw, sigmas[i], None)?;
                // v - v_neg, then v_neg + scale (v - v_neg)
                // SAFETY: n floats each.
                ffi::check(unsafe { (k.axpy)(self.nsd.gpu.raw(), v.fp(), vn.fp(), n as i64, -1.0) }, "guidance")?;
                ffi::check(unsafe { (k.axpy)(self.nsd.gpu.raw(), vn.fp(), v.fp(), n as i64, *scale) }, "guidance")?;
                v = vn;
            }
            // SAFETY: n floats each.
            ffi::check(unsafe { (k.axpy)(self.nsd.gpu.raw(), lat.fp(), v.fp(), n as i64, sigmas[i + 1] - sigmas[i]) }, "euler step")?;
            self.nsd.gpu.sync()?;
            each(i, lat)?;
        }
        Ok(())
    }
}

impl ImageEngine for QwenImage21 {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        let steps = self.preset.as_ref().map_or(40, |p| p.nodes.len() as u32);
        Defaults { width: 1024, height: 1024, steps, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: 0.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    /// a picture (and references) with instructions: the condition pictures through the vision tower and the VAE
    fn edits(&self) -> bool {
        true
    }
    /// a request's LoRAs beside the matrices they name (dit::Side), dropped after it
    fn side_loras(&self) -> bool {
        true
    }
    /// every shared sampler (Euler on the model's schedule stays on the GPU; the others step on the host)
    fn samplers(&self) -> Vec<Sampler> {
        Sampler::ALL.to_vec()
    }
    fn schedules(&self) -> Vec<Schedule> {
        Schedule::ALL.to_vec()
    }
    /// true guidance: a scale above 1, against the negative prompt or an empty one (off by default: one pass a step)
    fn transparent(&self) -> bool {
        true
    }
    fn guidance(&self) -> bool {
        true
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn steps_for(&self, req: &ImageRequest) -> u32 {
        match (req.steps, req.extra.get("sigmas")) {
            (Some(s), _) => s,
            (None, Some(v)) => v.split(',').count() as u32,
            (None, None) => self.defaults().steps,
        }
    }
    fn generate(&self, req: &ImageRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        let d = self.defaults();
        let t0 = Instant::now();
        prof::mem(&self.nsd, "0 before")?;
        // an edit: the picture and its references (the pipeline's condition images, in order); the output takes the
        // last one's aspect at the model's area unless a size is given
        let pics: Vec<Picture> = match &req.edit {
            // img2img: the picture is where the denoise starts, not a condition
            Some(e) if !e.condition => Vec::new(),
            Some(e) => {
                if e.mask.is_some() {
                    return Err(Error(format!("{ARCH}: masks are not part of this model's edits (describe the change instead)")));
                }
                std::iter::once(e.image.clone()).chain(e.refs.iter().cloned()).collect()
            }
            None => Vec::new(),
        };
        // true guidance: a scale above 1, against the negative prompt - an empty one when none is given (the unconditional
        // pass on "", as nextcuda: a published cfg range holds without a negative)
        let cfg = req.cfg.unwrap_or(1.0);
        let sampler = req.sampler.unwrap_or(Sampler::Euler);
        let schedule = req.schedule.unwrap_or(Schedule::Shift);
        // the request's LoRAs on the side path (the weights stay as loaded), dropped when it ends
        let _side = if req.loras.is_empty() { None } else { Some(self.side_on(&req.loras)?) };
        let area = (d.width * d.height) as usize;
        let (dw, dh) = match pics.last().or(req.edit.as_ref().map(|e| &e.image)) {
            Some(p) => dims(area as f64, p.width as f64 / p.height as f64),
            None => (d.width as usize, d.height as usize),
        };
        let (w, h) = (req.width.map_or(dw, |v| v as usize), req.height.map_or(dh, |v| v as usize));
        if w % 16 != 0 || h % 16 != 0 {
            return Err(Error(format!("{w}x{h}: the sides are multiples of 16")));
        }
        let steps = req.steps.unwrap_or(d.steps) as usize;
        let hw = (h / 16, w / 16);
        // a request's own sigmas win over the model's preset
        let mine = preset_of(req.extra.get("sigmas").cloned(), req.extra.get("sigma-shift").cloned())?;
        let preset = mine.as_ref().or(self.preset.as_ref());
        let steps = match (&mine, req.steps) {
            (Some(p), None) => p.nodes.len(),
            _ => steps,
        };
        let levels = |steps: usize| -> Result<Vec<f32>> {
            Ok(match preset {
                // another schedule than the model's own: ComfyUI's, at the shift the model's would use for this size
                _ if schedule != Schedule::Shift => {
                    let shift = req.shift.filter(|s| *s > 0.0).unwrap_or_else(|| sched::mu(hw.0 * hw.1).exp() as f32);
                    nextsycl_diffusion::samplers::sigmas_for(sampler, schedule, steps as u32, shift)
                }
                Some(p) if steps == p.nodes.len() => sched::preset(&p.nodes, hw.0 * hw.1, p.dynamic),
                Some(p) => {
                    return Err(Error(format!("this model runs its own {} sigmas (a few-step distill): {steps} steps is not one of its schedules",
                                             p.nodes.len())))
                }
                None => sched::sigmas(steps, hw.0 * hw.1),
            })
        };
        let sig = levels(steps)?;
        // a strength below 1: start partway down from the first picture (its latents at the output's size, noised
        // to the first level kept) - the levels a full run of steps / strength would take, the last `steps` of them
        let strength = req.edit.as_ref().map_or(1.0, |e| e.strength);
        if !(0.05..=1.0).contains(&strength) {
            return Err(Error(format!("strength {strength}: from 0.05 to 1")));
        }
        let sig = match (strength < 1.0, preset) {
            (false, _) => sig,
            // a few-step model's own levels: from the strength, then its own below it
            (true, Some(_)) if schedule == Schedule::Shift => sched::below(&sig, strength),
            (true, _) => sched::tail(&levels(((steps as f32 / strength).round() as usize).max(steps))?, steps),
        };
        // the size's room before any work: the pictures' encodes (an img2img's start at the output's size, an edit's
        // pictures at the model's area) and the denoise over at least their latents (checked again with the prompt's
        // tokens below)
        let enc_sizes: Vec<(usize, usize)> = pics.iter().map(|p| dims(area as f64, p.width as f64 / p.height as f64))
            .chain((strength < 1.0 && req.edit.is_some()).then_some((w, h))).collect();
        let pics_rows: usize = pics.iter().map(|p| dims(area as f64, p.width as f64 / p.height as f64)).map(|(a, b)| (a / 16) * (b / 16)).sum();
        let kv8_asked = match req.extra.get("kv8") {
            Some(v) => kv8_of(Some(v))?,
            None => self.kv8,
        };
        self.room_for(w, h, pics_rows, &enc_sizes, kv8_asked)?;
        let start = match &req.edit {
            Some(e) if strength < 1.0 => {
                let r = e.image.rgba().resize_lanczos(w as u32, h as u32);
                let px: Vec<f32> = r.data.iter().map(|v| *v as f32 / 255.0 * 2.0 - 1.0).collect();
                Some(self.vae.encode(&self.nsd, &px, h, w)?)
            }
            _ => None,
        };
        let (seen, lats) = if pics.is_empty() { (Vec::new(), Vec::new()) } else { self.pictures(&pics, area)? };
        let encode = |p: &str| -> Result<(DevBuf, usize, Vec<bool>)> {
            if seen.is_empty() {
                let (e, t) = self.encode(if p.is_empty() { " " } else { p })?;
                Ok((e, t, Vec::new()))
            } else {
                self.encode_edit(p, &seen)
            }
        };
        let prompt = if req.rgba { rgba_prompt(&req.prompt) } else { req.prompt.clone() };
        let (embeds, tokens, pads) = encode(&prompt)?;
        prof::mem(&self.nsd, "1 text encoder")?;
        let negative = if cfg > 1.0 { Some(encode(req.negative.as_deref().unwrap_or(""))?) } else { None };
        let conds: Vec<(&DevBuf, (usize, usize))> = lats.iter().map(|(b, s)| (b, *s)).collect();
        // the size's room, checked before the work: a prefix at most the prompt's tokens and the pictures' latents (the
        // negative prompt's kept beside it)
        let pics_rows: usize = lats.iter().map(|(_, (a, b))| a * b).sum();
        let kv8 = self.room_for(w, h, tokens + pics_rows + negative.as_ref().map_or(0, |(_, t, _)| t + pics_rows), &[], kv8_asked)?;
        if kv8 {
            eprintln!("{ARCH}: the prefix's k|v in 8 bits ({} rows{})", tokens + pics_rows, if kv8_asked.is_none() { ": half would not fit" } else { "" });
        }
        if let Ok(dir) = std::env::var("NS_QI_DUMP") {
            // what the denoiser is given (a debugging aid): raw float32 files
            let raw = |name: &str, v: &[f32]| { let _ = std::fs::write(format!("{dir}/{name}"), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()); };
            raw("embeds.f32", &embeds.to_f32()?);
            raw("pads.f32", &pads.iter().map(|p| *p as u8 as f32).collect::<Vec<_>>());
            for (i, (b, _)) in lats.iter().enumerate() {
                raw(&format!("cond{i}.f32"), &b.to_f32()?);
            }
        }
        progress(Step { picture: 0, at: 0, of: steps as u32, seconds: t0.elapsed().as_secs_f64() })?;
        let mut out = Vec::new();
        for p in 0..req.n.max(1) {
            let tp = Instant::now();
            let mut nz = noise(req.seed + p as u64, hw.0 * hw.1 * dit::LATENT);
            if let Some(l0) = &start {
                // x = s0 noise + (1 - s0) picture; the samplers scale their start by s0, the GPU path takes x as is
                let s0 = sig[0];
                let own = sampler == Sampler::Euler && schedule == Schedule::Shift;
                for (x, l) in nz.iter_mut().zip(l0) {
                    *x = if own { s0 * *x + (1.0 - s0) * l } else { *x + (1.0 - s0) / s0 * l };
                }
            }
            if let Ok(dir) = std::env::var("NS_QI_DUMP") {
                let _ = std::fs::write(format!("{dir}/noise.f32"), nz.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            }
            let neg = negative.as_ref().map(|(e, t, np)| (e, *t, np.as_slice(), cfg));
            let of = (sig.len() - 1) as u32;
            let lat = if sampler == Sampler::Euler && schedule == Schedule::Shift {
                // the model's own path: Euler on the GPU
                let lat = DevBuf::from_f32(&self.nsd.gpu, &nz)?;
                self.denoise_cfg(&embeds, tokens, &pads, neg, &conds, &lat, hw, &sig, kv8, &mut |i, _| {
                    progress(Step { picture: p, at: i as u32 + 1, of, seconds: t0.elapsed().as_secs_f64() })
                })?;
                lat
            } else {
                let out = self.denoise_sampled(&embeds, tokens, &pads, neg, &conds, nz, hw, &sig, sampler, req.seed + p as u64, kv8, &mut |i| {
                    progress(Step { picture: p, at: i as u32 + 1, of, seconds: t0.elapsed().as_secs_f64() })
                })?;
                DevBuf::from_f32(&self.nsd.gpu, &out)?
            };
            let tv = Instant::now();
            let (rgba, pw, ph) = self.vae.decode(&self.nsd, &lat.to_f32()?, hw.0, hw.1)?;
            if prof::on() {
                eprintln!("\nvae: {:.2} s", tv.elapsed().as_secs_f64());
                prof::report(&mut |l| eprintln!("{l}"));
            }
            if prof::mem_on() {
                eprintln!("\npicture {}: {:.2} s (vae {:.2} s)", p + 1, tp.elapsed().as_secs_f64(), tv.elapsed().as_secs_f64());
                prof::mem_report(&mut |l| eprintln!("{l}"));
            }
            let pic = if req.rgba {
                Picture { width: pw as u32, height: ph as u32, channels: 4, data: rgba }
            } else {
                Picture { width: pw as u32, height: ph as u32, channels: 3, data: rgba.as_chunks::<4>().0.iter().flat_map(|c| [c[0], c[1], c[2]]).collect() }
            };
            out.push(pic);
        }
        Ok(out)
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} on {} (loaded {:.0} s ago)", self.nsd.gpu.name, self.loaded.elapsed().as_secs_f64())]
    }
}

#[cfg(test)]
mod rgba_tests {
    use super::rgba_prompt;

    #[test]
    fn a_transparent_prompt_gets_the_alpha_sentences_once() {
        let p = rgba_prompt("a cute cartoon dragon sticker, thick white outline.");
        assert_eq!(p, "This is an RGBA image with transparency. a cute cartoon dragon sticker, thick white outline. The image has alpha channel and the background is transparent.");
        assert_eq!(rgba_prompt(&p), p);
    }
}
