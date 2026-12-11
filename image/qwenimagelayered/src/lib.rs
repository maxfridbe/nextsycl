//! Qwen-Image-Layered on Intel Arc (SYCL): one RGBA picture taken apart into RGBA layers (diffusers'
//! QwenImageLayeredPipeline), the whole pipeline on one GPU.
//!
//! ```text
//!   picture (RGBA) -> scaled to ~ resolution^2 pixels (sides multiples of 32 for the working size, 16 for the grid)
//!   caption (given, or written by Qwen2.5-VL from the picture) -> chat template -> Qwen2.5-VL 7B text tower (te.rs)
//!     -> the last hidden state, the template's first 34 tokens dropped        (the negative prompt " " the same)
//!   picture -> VAE encoder (vae.rs) -> mean latents, normalized -> 2x2 patches -> 1,600 tokens (at 640)
//!   noise [layers + 1 frames, 16, h, w] (seeded) -> patches -> the transformer sees [noise frames | the picture's frame]:
//!     frame f of the noise at RoPE frame position f, the picture's at -1; the first noise frame is the model's "combined"
//!     image (dropped at the end), the others the layers.  Euler over the flow-matching sigmas (sched.rs), true CFG
//!     (two passes a step), the velocity of the noise frames only
//!   latents -> VAE decoder, frame by frame -> RGBA layers
//! ```
//!
//! The weights are the files the model card lists (`nextsycl models pull qwen-image-layered-q8`): the transformer as a GGUF
//! (Q8_0 + bf16, read by the kernels as stored), the text encoder's four bf16 safetensors shards (streamed a layer at a
//! time: it does not fit beside the transformer), the VAE's bf16 file with its config, the tokenizer. `check` compares each
//! stage with the reference's dumps (reference/qwenimagelayered/ref.py, run on the same GGUF).

pub mod caption;
pub mod check;
pub mod dit;
mod ffi;
pub mod sched;
pub mod silo;
pub mod te;
pub mod vae;
pub mod vldec;
mod vlffi;
pub mod vlprep;
pub mod vlvision;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_diffusion::torch_rng::Mt19937;
use nextsycl_gguf::Gguf;
use nextsycl_image::{At, Defaults, EngineOption, Error, ImageEngine, ImageKind, ImageRequest, LayersOutput, LayersRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule,
                    Step};

pub const ARCH: &str = "qwen-image-layered";
/// transformer: the GGUF; text-encoder: the first safetensors shard (the others and model.safetensors.index.json beside
/// it); vae: diffusion_pytorch_model.safetensors (its config.json beside it); tokenizer: processor/tokenizer.json
pub const ROLES: &[&str] = &["transformer", "text-encoder", "vae", "tokenizer"];

const GIB: f64 = (1u64 << 30) as f64;
/// kept free on the card beside a request's buffers (the box spills to host memory and stalls past it)
const MARGIN: u64 = 3 << 29;
/// The caption prompt template of the text encoder (diffusers' prompt_template_encode) and the tokens it drops
const TEMPLATE_PRE: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
const TEMPLATE_POST: &str = "<|im_end|>\n<|im_start|>assistant\n";
pub const DROP: usize = 34;
const MAX_TEXT: usize = 512;
const LATENT_CH: usize = 16;

/// The engine's options (`--opt-NAME`, a request's `options`, a card's settings; docs/environment.md)
pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "int8", env: "NS_QIL_INT8", value: "0|1|qkv,out,mlp,txt", help: "the DiT's block matrices in int8 ConvRot (the card's int8 rate): which ones", at: At::Load },
];

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH], name: "Qwen-Image-Layered (20B MMDiT, Qwen2.5-VL text encoder, RGBA VAE): a picture into RGBA layers", roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(QwenImageLayered::load(files, gpu, o, log)?))
}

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

/// The working size of a `w` x `h` picture at `resolution`: the pipeline's calculated dimensions, floored to the 16-pixel grid
pub fn working_size(w: u32, h: u32, resolution: u32) -> (usize, usize) {
    let (cw, ch) = dims((resolution * resolution) as f64, w as f64 / h as f64);
    (cw / 16 * 16, ch / 16 * 16)
}

/// Frame-major noise [frames, 16, h, w] as the patch tokens the transformer reads: [frames x (h / 2) x (w / 2), 64] with
/// feature c * 4 + dy * 2 + dx (the pipeline's _pack_latents)
pub fn pack(x: &[f32], frames: usize, h: usize, w: usize) -> Vec<f32> {
    let (hp, wp) = (h / 2, w / 2);
    let mut o = vec![0f32; frames * hp * wp * LATENT_CH * 4];
    for f in 0..frames {
        for c in 0..LATENT_CH {
            for y in 0..h {
                for xx in 0..w {
                    let tok = (f * hp + y / 2) * wp + xx / 2;
                    o[tok * LATENT_CH * 4 + c * 4 + (y % 2) * 2 + xx % 2] = x[((f * LATENT_CH + c) * h + y) * w + xx];
                }
            }
        }
    }
    o
}

/// Channels-last latents [h * w, 16] of one frame as its patch tokens [(h / 2) * (w / 2), 64] (the same packing)
pub fn pack_cl(x: &[f32], h: usize, w: usize) -> Vec<f32> {
    let (hp, wp) = (h / 2, w / 2);
    let mut o = vec![0f32; hp * wp * LATENT_CH * 4];
    for y in 0..h {
        for xx in 0..w {
            for c in 0..LATENT_CH {
                o[((y / 2) * wp + xx / 2) * LATENT_CH * 4 + c * 4 + (y % 2) * 2 + xx % 2] = x[(y * w + xx) * LATENT_CH + c];
            }
        }
    }
    o
}

/// One frame's patch tokens [(h / 2) * (w / 2), 64] back as channels-last latents [h * w, 16]
pub fn unpack_cl(t: &[f32], h: usize, w: usize) -> Vec<f32> {
    let wp = w / 2;
    let mut o = vec![0f32; h * w * LATENT_CH];
    for y in 0..h {
        for xx in 0..w {
            for c in 0..LATENT_CH {
                o[(y * w + xx) * LATENT_CH + c] = t[((y / 2) * wp + xx / 2) * LATENT_CH * 4 + c * 4 + (y % 2) * 2 + xx % 2];
            }
        }
    }
    o
}

pub struct QwenImageLayered {
    nsd: Nsd,
    te: te::TextEncoder,
    /// the transformer: None while a caption has it off the card (and after a reload that failed: the next request tries again)
    dit: Mutex<Option<dit::Dit>>,
    /// its GGUF, for loading it back
    transformer: PathBuf,
    /// the last captions written (caption.rs)
    captions: Mutex<caption::Captions>,
    vae: vae::Vae,
    load_s: f64,
    /// the DiT's and the VAE's bytes on the card
    resident: u64,
    /// the DiT's block matrices: int8 or as stored (NS_QIL_INT8)
    int8: dit::Int8,
}

/// Told each denoising step: its index, the velocity, the latents after it (may stop the run)
pub type OnStep<'a> = dyn FnMut(usize, &[f32], &[f32]) -> Result<()> + 'a;

/// What a decomposition is made of, once a picture and prompts are read: everything `denoise` needs
pub struct Job<'a> {
    pub layers: usize,
    /// latent grid (rows, cols) of one frame: working size / 8
    pub h: usize,
    pub w: usize,
    /// the picture's patch tokens float32 [(h / 2) * (w / 2), 64]
    pub image_tokens: &'a [f32],
    /// the starting noise's patch tokens float32 [(layers + 1) * (h / 2) * (w / 2), 64]
    pub noise_tokens: Vec<f32>,
    /// the prompts' hidden states float32 [len, 3584] (the template's first 34 rows already dropped)
    pub cond: Arc<Vec<f32>>,
    pub uncond: Option<Arc<Vec<f32>>>,
    pub steps: usize,
    pub cfg: f32,
    pub cfg_normalize: bool,
}

fn bf16_buf(gpu: &Arc<Gpu>, v: &[f32]) -> Result<DevBuf> {
    dit::upload(gpu, &dit::to_bf16(v))
}

impl QwenImageLayered {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<QwenImageLayered> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("image");
        let f = Gguf::open(role(files, "transformer")?).map_err(|e| Error(e.0))?;
        let size = |r: &str| -> Result<u64> { std::fs::metadata(role(files, r)?).map(|m| m.len()).map_err(|e| Error(format!("{r}: {e}"))) };
        // the xe driver has no out-of-memory error - an allocation past the card spills to host RAM and can take the machine down - so
        // the plan is checked first: the transformer as stored, the VAE, one layer of the text encoder, 1.5 GiB kept free
        let need = f.total_bytes() + size("vae")? + (1 << 30);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error::no_room(format!("{ARCH} needs about {:.1} GiB on {}; {:.1} GiB are free", need as f64 / GIB, gpu.name, free as f64 / GIB)));
        }
        let int8 = dit::Int8::parse(&o.setting("NS_QIL_INT8").unwrap_or_else(|| dit::INT8_DEFAULT.to_string()))?;
        let nsd = Nsd::new(gpu)?;
        let te = te::TextEncoder::load(role(files, "text-encoder")?, role(files, "tokenizer")?, gpu)?;
        let dit = dit::Dit::load(&f, &nsd, int8, log)?;
        let vae = vae::Vae::load(role(files, "vae")?, &nsd, log)?;
        let resident = dit.weight_bytes + size("vae")?;
        log(format!("{ARCH}: loaded on {} in {:.1} s", gpu.name, t0.elapsed().as_secs_f64()));
        Ok(QwenImageLayered {
            nsd,
            te,
            dit: Mutex::new(Some(dit)),
            transformer: role(files, "transformer")?.to_path_buf(),
            captions: Mutex::new(caption::Captions::default()),
            vae,
            load_s: t0.elapsed().as_secs_f64(),
            resident,
            int8,
        })
    }

    /// The transformer, on the card: loaded back when a caption (or a failed reload) left it off. The guard is held for the
    /// request: one request at a time has the card
    fn transformer(&self) -> Result<MutexGuard<'_, Option<dit::Dit>>> {
        let mut g = self.dit.lock().unwrap_or_else(|p| p.into_inner());
        // blocks a caption parked whose way back failed: back now, or the transformer loaded again
        if g.as_ref().is_some_and(|d| d.parked() > 0) && g.as_mut().map(|d| d.unpark()).is_some_and(|r| r.is_err()) {
            drop(g.take());
            self.nsd.trim()?;
        }
        if g.is_none() {
            *g = Some(self.load_transformer()?);
        }
        Ok(g)
    }

    fn load_transformer(&self) -> Result<dit::Dit> {
        let f = Gguf::open(&self.transformer).map_err(|e| Error(e.0))?;
        dit::Dit::load(&f, &self.nsd, self.int8, &mut |s| eprintln!("{s}"))
    }

    /// The caption the model writes for `pic` (the picture as given) at the `resolution` bucket, in English or Chinese, and
    /// whether it came from the cache. Not cached: the transformer goes off the card (its buffers freed), the whole
    /// Qwen2.5-VL is loaded from the text encoder's files, writes, is freed, and the transformer is loaded back - on an error
    /// too; when the reload itself fails the engine says so and the next request tries again
    pub fn caption(&self, pic: &Picture, resolution: u32, en: bool) -> Result<(String, bool)> {
        let k = caption::key(pic, resolution, en);
        if let Some(t) = self.captions.lock().unwrap_or_else(|p| p.into_inner()).get(k) {
            return Ok((t, true));
        }
        let (ww, wh) = working_size(pic.width, pic.height, resolution);
        let work = pic.rgba().resize_lanczos(ww as u32, wh as u32);
        let w = self.write_caption(&work, en, caption::MAX_NEW, false, &mut |_| Ok(()), &mut |_, _| Ok(()))?;
        self.captions.lock().unwrap_or_else(|p| p.into_inner()).put(k, w.text.clone());
        Ok((w.text, false))
    }

    /// The caption of a working-size picture, written with the transformer off the card (see `caption`); `vision` and
    /// `on_logits` see the image tokens and each step's logits, `exact` reads the prompt in float32 (the parity check)
    #[allow(clippy::too_many_arguments)]
    pub fn write_caption(&self, work: &Picture, en: bool, max_new: usize, exact: bool, vision: &mut dyn FnMut(&DevBuf) -> nextsycl_core::Result<()>,
                         on_logits: &mut dyn FnMut(usize, &[f32]) -> nextsycl_core::Result<()>) -> Result<caption::Written> {
        let gpu = &self.nsd.gpu;
        let mut g = self.dit.lock().unwrap_or_else(|p| p.into_inner());
        let t0 = Instant::now();
        self.nsd.wait()?;
        self.nsd.trim()?;
        let seen = vlprep::smart_resize(work.height, work.width);
        let patches = (seen.0 / 14 * seen.1 / 14) as usize;
        let need = caption::weight_bytes(&self.te) + caption::Captioner::pass_bytes(patches, patches / 4 + 300) + MARGIN;
        // the room: as many of the transformer's last blocks as it takes parked in host memory (NS_QIL_CAPTION_PARK, the
        // default: they come back by a copy), or the whole transformer freed and loaded again from its file after (=0)
        let park = std::env::var("NS_QIL_CAPTION_PARK").map_or(true, |v| v != "0");
        let free_now = || -> Result<u64> {
            let (total, free) = gpu.memory()?;
            Ok(free.unwrap_or(total))
        };
        let mut parked = None;
        if park {
            if let Some(d) = g.as_mut() {
                match d.park(need, &free_now) {
                    Ok(bytes) => parked = Some((d.parked(), bytes)),
                    Err(e) => {
                        eprintln!("{ARCH}: parking the transformer's blocks failed ({}); it is freed and loaded again after the caption", e.0);
                    }
                }
            }
        }
        if parked.is_none() {
            drop(g.take());
        }
        let evict_s = t0.elapsed().as_secs_f64();
        let r = (|| -> Result<caption::Written> {
            let (total, free) = gpu.memory()?;
            let free = free.unwrap_or(total);
            if need > free {
                return Err(Error::no_room(format!("{ARCH}: the caption needs {:.1} GiB on {} with the transformer off; {:.1} GiB are free", need as f64 / GIB, gpu.name,
                                                  free as f64 / GIB)));
            }
            let t1 = Instant::now();
            let c = caption::Captioner::load(&self.te, gpu)?;
            let load_s = t1.elapsed().as_secs_f64();
            let mut w = c.write(&self.nsd, &self.te, work, en, max_new, exact, vision, on_logits);
            self.nsd.wait()?;
            drop(c);
            self.nsd.trim()?;
            if let Ok(w) = &mut w {
                w.cost.load_s = load_s;
            }
            w
        })();
        let t2 = Instant::now();
        // the parked blocks back by a copy; the transformer loaded again when it was freed (or a block could not come back)
        let back = match g.as_mut().map(|d| d.unpark()) {
            Some(Ok(())) => Ok(None),
            Some(Err(e)) => {
                eprintln!("{ARCH}: the parked blocks could not come back ({}); the transformer is loaded again", e.0);
                drop(g.take());
                self.nsd.trim()?;
                self.load_transformer().map(Some)
            }
            None => self.load_transformer().map(Some),
        };
        let reload_s = t2.elapsed().as_secs_f64();
        match back {
            Ok(Some(d)) => *g = Some(d),
            Ok(None) => {}
            Err(e) => {
                let why = match &r {
                    Ok(_) => String::new(),
                    Err(c) => format!(" (the caption failed first: {})", c.0),
                };
                return Err(Error(format!("{ARCH}: the transformer could not be loaded back after the caption: {}{why}; the next request tries again", e.0)));
            }
        }
        if let Ok(w) = &r {
            let c = &w.cost;
            let how = match parked {
                Some((n, b)) => format!("{n} blocks ({:.1} GiB) parked in host memory", b as f64 / GIB),
                None => "transformer freed".to_string(),
            };
            eprintln!("{ARCH}: caption of {} tokens: {how} {evict_s:.1} s, captioner loaded {:.1} s, vision {:.2} s, prompt of {} tokens {:.2} s, \
                       {} tokens written {:.2} s ({:.1} tok/s), transformer back {reload_s:.1} s",
                      c.tokens, c.load_s, c.vision_s, c.prompt_tokens, c.prompt_s, c.tokens, c.write_s, c.tokens as f64 / c.write_s.max(1e-9));
        }
        r
    }

    /// The prompt's token ids (template included)
    pub fn prompt_ids(&self, prompt: &str) -> Vec<u32> {
        self.te.tokenize(&format!("{TEMPLATE_PRE}{prompt}{TEMPLATE_POST}"))
    }

    /// The prompts' hidden states as the transformer reads them: the template's first 34 rows dropped, at most 512 kept
    pub fn encode_prompts(&self, prompts: &[&str]) -> Result<Vec<Arc<Vec<f32>>>> {
        let seqs: Vec<Vec<u32>> = prompts.iter().map(|p| self.prompt_ids(p)).collect();
        let full = self.te.encode(&self.nsd, &seqs)?;
        Ok(full
            .into_iter()
            .map(|h| {
                let rows = h.len() / te::HIDDEN;
                let end = rows.min(DROP + MAX_TEXT);
                Arc::new(h[DROP * te::HIDDEN..end * te::HIDDEN].to_vec())
            })
            .collect())
    }

    /// The card bytes one denoising pass of `n` image tokens and `lt` text tokens holds beside the weights
    pub fn pass_bytes(n: usize, lt: usize) -> u64 {
        let (mx, tot) = (n.max(lt) as u64, (n + lt) as u64);
        let d = dit::DIM as u64;
        n as u64 * d * 4 + lt as u64 * d * 4 + mx * d * 2 * 2 + tot * 3 * d * 2 + tot * d * 2 + mx * dit::FFN as u64 * 2 + mx * 4 + (1 << 29)
    }

    /// Whether a request of `n` image tokens fits now: Ok, a plain error when never, no room when later
    pub fn room_for(&self, n: usize, lt: usize) -> Result<()> {
        let need = Self::pass_bytes(n, lt) + MARGIN;
        let gpu = &self.nsd.gpu;
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need + self.resident > total {
            return Err(Error(format!("{ARCH}: {n} image tokens need {:.1} GiB on {} beside the model's {:.1} GiB, and the card has {:.1} in all: fewer layers or a smaller resolution",
                                     need as f64 / GIB, gpu.name, self.resident as f64 / GIB, total as f64 / GIB)));
        }
        if need > free {
            self.nsd.trim()?;
            let (t, f) = gpu.memory()?;
            if need > f.unwrap_or(t) {
                return Err(Error::no_room(format!("{ARCH}: {n} image tokens need {:.1} GiB more on {}", (need - f.unwrap_or(t)) as f64 / GIB, gpu.name)));
            }
        }
        Ok(())
    }

    /// The denoising loop: the noise frames' patch tokens after every step (`on_step` is told each one and may stop the run)
    pub fn denoise(&self, j: &Job, on_step: &mut OnStep) -> Result<Vec<f32>> {
        let gpu = &self.nsd.gpu;
        let nsd = &self.nsd;
        let guard = self.transformer()?;
        let dit = guard.as_ref().ok_or_else(|| Error(format!("{ARCH}: the transformer is not loaded")))?;
        let (hp, wp) = (j.h / 2, j.w / 2);
        let per = hp * wp;
        let n_noise = (j.layers + 1) * per;
        let n = n_noise + per;
        let (img_pos, txt0) = dit::positions(j.layers, hp, wp);
        let rope = dit.rope_img(&img_pos)?;
        let text = |h: &Arc<Vec<f32>>| -> Result<(DevBuf, usize, DevBuf)> {
            let lt = h.len() / te::HIDDEN;
            let idx: Vec<[i64; 3]> = (0..lt).map(|t| [txt0 + t as i64; 3]).collect();
            Ok((DevBuf::from_f32(gpu, h)?, lt, DevBuf::from_f32(gpu, &dit::cos_sin(&idx))?))
        };
        let (c_txt, c_lt, c_rope) = text(&j.cond)?;
        let u = match &j.uncond {
            Some(h) => Some(text(h)?),
            None => None,
        };
        self.room_for(n, c_lt.max(u.as_ref().map_or(0, |x| x.1)))?;
        let sig = sched::sigmas(j.steps, sched::mu(per));
        let mut x = j.noise_tokens.clone();
        for i in 0..j.steps {
            let t0 = Instant::now();
            let mods = dit.modulation(nsd, sched::timestep(sig[i]))?;
            let mut inp = Vec::with_capacity(n * dit::LATENT);
            inp.extend_from_slice(&x);
            inp.extend_from_slice(j.image_tokens);
            let lat = bf16_buf(gpu, &inp)?;
            let c = dit.velocity(nsd, &mods, &lat, n, n_noise, &c_txt, c_lt, &rope, &c_rope)?;
            let c_bad = c.iter().filter(|x| !x.is_finite()).count();
            let v = match &u {
                Some((ut, ult, urope)) => {
                    let un = dit.velocity(nsd, &mods, &lat, n, n_noise, ut, *ult, &rope, urope)?;
                    sched::combine(&c, &un, j.cfg, j.cfg_normalize, dit::LATENT)
                }
                None => c,
            };
            if std::env::var("NS_QIL_LOG").is_ok() {
                let bad = |v: &[f32]| v.iter().filter(|x| !x.is_finite()).count();
                eprintln!("qwen-image-layered: step {} sigma {:.4} t {:.2}: non-finite cond {} guided {} x {}", i + 1, sig[i], sched::timestep(sig[i]), c_bad, bad(&v), bad(&x));
            }
            let dt = sig[i + 1] - sig[i];
            for (a, b) in x.iter_mut().zip(&v) {
                *a += dt * b;
            }
            on_step(i, &v, &x)?;
            if std::env::var("NS_QIL_LOG").is_ok() {
                eprintln!("qwen-image-layered: step {}/{} {:.2} s", i + 1, j.steps, t0.elapsed().as_secs_f64());
            }
        }
        Ok(x)
    }

    /// Layer pictures from the final noise-frame tokens: frames 1.. decoded (frame 0 is the combined picture)
    pub fn decode_layers(&self, x: &[f32], layers: usize, h: usize, w: usize) -> Result<Vec<Vec<u8>>> {
        let per = (h / 2) * (w / 2) * LATENT_CH * 4;
        (1..=layers).map(|f| self.vae.decode(&self.nsd, &unpack_cl(&x[f * per..(f + 1) * per], h, w), h, w)).collect()
    }
}

impl ImageEngine for QwenImageLayered {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 640, height: 640, steps: 50, cfg: 4.0, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn guidance(&self) -> bool {
        true
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn generate(&self, _req: &ImageRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(Error("qwen-image-layered takes a picture apart (image.layers); it does not draw from a prompt".into()))
    }
    fn decomposes(&self) -> bool {
        true
    }
    fn decompose(&self, req: &LayersRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<LayersOutput> {
        let t0 = Instant::now();
        let resolution = req.resolution.unwrap_or(640);
        if resolution != 640 && resolution != 1024 {
            return Err(Error(format!("resolution {resolution}: 640 or 1024 (the model's buckets)")));
        }
        if !(1..=16).contains(&req.layers) {
            return Err(Error(format!("layers {}: 1 to 16 (the model was trained on 3 to 8)", req.layers)));
        }
        let layers = req.layers as usize;
        let steps = req.steps.unwrap_or(50) as usize;
        if steps == 0 {
            return Err(Error("steps: at least 1".into()));
        }
        let cfg = req.cfg.unwrap_or(4.0);
        let (ww, wh) = working_size(req.picture.width, req.picture.height, resolution);
        let pic = req.picture.rgba().resize_lanczos(ww as u32, wh as u32);
        // the pipeline captions when the prompt is None, "" or " "
        let (caption, captioned) = match req.caption.as_deref().map(str::trim) {
            Some(c) if !c.is_empty() => (c.to_string(), false),
            _ => (self.caption(&req.picture, resolution, req.use_en_prompt)?.0, true),
        };
        let negative = req.negative.clone().unwrap_or_else(|| " ".to_string());
        let guided = cfg > 1.0;
        let prompts = if guided { vec![caption.as_str(), negative.as_str()] } else { vec![caption.as_str()] };
        let enc = self.encode_prompts(&prompts)?;
        let rgba: Vec<f32> = pic.data.iter().map(|&b| b as f32 / 127.5 - 1.0).collect();
        let lat = self.vae.encode(&self.nsd, &rgba, wh, ww)?;
        let (lh, lw) = (wh / 8, ww / 8);
        let image_tokens = pack_cl(&lat, lh, lw);
        let noise = Mt19937::new(req.seed).randn((layers + 1) * LATENT_CH * lh * lw);
        if std::env::var("NS_QIL_LOG").is_ok() {
            let st = |n: &str, v: &[f32]| {
                let bad = v.iter().filter(|x| !x.is_finite()).count();
                let m = v.iter().filter(|x| x.is_finite()).fold(0f32, |a, x| a.max(x.abs()));
                eprintln!("qwen-image-layered: {n}: {} values, {bad} non-finite, max |x| {m:.3}", v.len());
            };
            st("cond", &enc[0]);
            if guided {
                st("uncond", &enc[1]);
            }
            st("picture latents", &lat);
            st("noise", &noise);
        }
        let job = Job {
            layers,
            h: lh,
            w: lw,
            image_tokens: &image_tokens,
            noise_tokens: pack(&noise, layers + 1, lh, lw),
            cond: enc[0].clone(),
            uncond: if guided { Some(enc[1].clone()) } else { None },
            steps,
            cfg,
            cfg_normalize: req.cfg_normalize.unwrap_or(true),
        };
        let mut last = Instant::now();
        let x = self.denoise(&job, &mut |i, _, _| {
            let now = Instant::now();
            let s = Step { picture: 0, at: i as u32 + 1, of: steps as u32, seconds: now.duration_since(last).as_secs_f64() };
            last = now;
            progress(s)
        })?;
        if std::env::var("NS_QIL_LOG").is_ok() {
            let bad = x.iter().filter(|v| !v.is_finite()).count();
            let (lo, hi) = x.iter().filter(|v| v.is_finite()).fold((f32::MAX, f32::MIN), |a, &v| (a.0.min(v), a.1.max(v)));
            let rms = (x.iter().filter(|v| v.is_finite()).map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
            eprintln!("qwen-image-layered: final latents: {bad} non-finite of {}, min {lo:.3}, max {hi:.3}, rms {rms:.3}", x.len());
        }
        let pics = self.decode_layers(&x, layers, lh, lw)?;
        Ok(LayersOutput {
            layers: pics.into_iter().map(|d| Picture { width: ww as u32, height: wh as u32, channels: 4, data: d }).collect(),
            caption,
            captioned,
            width: ww as u32,
            height: wh as u32,
            steps: steps as u32,
            seconds: t0.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pipelines_sizes() {
        // 640 x 640 pixels of a square picture: 640; a 3:2 picture
        assert_eq!(working_size(1000, 1000, 640), (640, 640));
        assert_eq!(dims(640.0 * 640.0, 1.5), (768, 512));
        assert_eq!(working_size(1500, 1000, 640), (768, 512));
    }

    #[test]
    fn packing_round_trips() {
        let (h, w) = (4, 6);
        let cl: Vec<f32> = (0..h * w * LATENT_CH).map(|i| i as f32).collect();
        assert_eq!(unpack_cl(&pack_cl(&cl, h, w), h, w), cl);
        // frame-major planar -> tokens agrees with the channels-last packing
        let planar: Vec<f32> = (0..LATENT_CH * h * w).map(|i| i as f32).collect();
        let mut as_cl = vec![0f32; h * w * LATENT_CH];
        for c in 0..LATENT_CH {
            for p in 0..h * w {
                as_cl[p * LATENT_CH + c] = planar[c * h * w + p];
            }
        }
        assert_eq!(pack(&planar, 1, h, w), pack_cl(&as_cl, h, w));
    }

    #[test]
    fn rope_positions_center_the_grid_and_put_the_picture_at_minus_one() {
        let (p, start) = dit::positions(2, 4, 4);
        assert_eq!(p.len(), 4 * 16);
        // frame 0, first token: height and width start at -2
        assert_eq!(p[0], [0, -2, -2]);
        assert_eq!(p[15], [0, 1, 1]);
        // frame 2 is the last noise frame; frame 3 is the picture
        assert_eq!(p[2 * 16][0], 2);
        assert_eq!(p[3 * 16][0], -1);
        // text starts past the frames (3 + ...) and half the grid
        assert_eq!(start, 3);
    }
}
