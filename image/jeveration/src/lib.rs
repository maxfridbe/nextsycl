//! Jeveration (Liu et al. 2026, Apache-2.0) in Rust and SYCL: a frozen vision-language model (Qwen3.5-4B with
//! rank-256 LoRAs) that answers a prompt with a whole 512 x 512 picture in ONE forward pass - no denoising steps.
//! Text to image only (the checkpoint's image-to-image and dense heads are not served). The design is nextcuda's
//! (image/jeveration there); the reference is the authors' code (github.com/Carol-lyh/Jeveration, `jeveration/`).
//!
//! ```text
//!   random state (128 positions: mask or a random code, plus noise) -> 128 decision rows
//!   [chat template + prompt] [decision rows] -> Qwen3.5-4B + LoRAs, one pass (the decision rows see each other both ways
//!     in the full-attention layers) -> their final states
//!   -> the image head (8 adaLN blocks) -> a distribution over TA-TiTok's 8,192 codes at each position, all drawn at once
//!   codes -> TA-TiTok's text-aware decoder (ViT-L, reads CLIP ViT-L/14's text states of the prompt) -> RGB 512 x 512
//! ```
//!
//! Everything on one card: the backbone's Q8_0 GGUF (4.2 GiB) and its LoRAs in float32 (1.9 GiB), the head, the decoder and
//! CLIP's text tower in float32 (~3.5 GiB).

pub mod backbone;
pub mod check;
pub mod clip;
pub mod decoder;
pub mod ffi;
pub mod head;
pub mod weights;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{Error, Gpu, Result};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_image::{At, Defaults, EngineOption, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Sampler, Schedule, Step};

use crate::weights::Src;

pub const ARCH: &str = "jeveration";
/// the backbone (Qwen3.5-4B GGUF), the checkpoint (LoRAs, decision inputs, image head), the 512-px decoder,
/// TA-TiTok's tokenizer (its codebook), CLIP ViT-L/14-336 (open_clip's safetensors; its text tower) and CLIP's merges
pub const ROLES: &[&str] = &["backbone", "generator", "decoder", "codebook", "clip", "clip-merges"];
const NAME: &str = "Jeveration";
pub const SIZE: u32 = decoder::SIZE as u32;
const OPTIONS: &[EngineOption] = &[EngineOption {
    name: "decoder",
    env: "NS_JV_DECODER",
    value: "f32|bf16",
    help: "the picture decoder's 24 blocks: their products and attention in bfloat16 on XMX (the default; the picture 59 dB from the reference's) or float32 (the reference's precision, 72 dB, 2.7x slower)",
    at: At::Load,
}];

/// the picture drawn at load to warm the kernels up
const WARM_PROMPT: &str = "A small house by a lake.";

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH], name: "Jeveration: one forward pass of Qwen3.5-4B + LoRAs -> TA-TiTok codes -> 512 x 512 (Rust + SYCL)", roles: ROLES, load, options: OPTIONS }
}

fn file(files: &ModelFiles, role: &str) -> Result<PathBuf> {
    files.get(role).cloned().ok_or_else(|| Error(format!("{ARCH}: no {role} file (the card names {})", ROLES.join(", "))))
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    if !o.merge_loras.is_empty() {
        return Err(Error(format!("loras: {NAME} takes none")));
    }
    let gpu = gpus.first().cloned().ok_or_else(|| Error(format!("{NAME} needs a GPU")))?;
    Ok(Box::new(Jeveration::load(files, &gpu, log)?))
}

pub struct Jeveration {
    gpu: Arc<Gpu>,
    pub(crate) nsd: Nsd,
    pub(crate) backbone: backbone::Backbone,
    pub(crate) head: head::Head,
    /// TA-TiTok's codebook [8192, 64] (the decoder reads the drawn codes' rows)
    pub(crate) codebook: Vec<f32>,
    pub(crate) clip: clip::TextTower,
    pub(crate) decoder: decoder::Decoder,
    busy: Mutex<()>,
    load_s: f64,
}

/// What one picture's time went to, seconds
#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub prep: f64,
    pub backbone: f64,
    pub head: f64,
    pub clip: f64,
    pub decoder: f64,
}

impl Jeveration {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Jeveration> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("image");
        let gen_path = file(files, "generator")?;
        let gen = Src::pt(&gen_path, &["ema."], "z_pos")?;
        let stats = Src::with_prefix(&gen_path, "")?;
        let cb = Src::safetensors(&file(files, "codebook")?, "")?;
        let codebook = cb.f32_n("quantize.embedding.weight", head::CODEBOOK * head::CODE_DIM)?;
        let backbone = backbone::Backbone::load(&file(files, "backbone")?, &gen, gpu, log)?;
        let tb = t0.elapsed().as_secs_f64();
        let head = head::Head::load(&gen, &stats, &codebook, gpu)?;
        if head.hidden != backbone.hidden() {
            return Err(Error(format!("the checkpoint's decision rows are {} wide, the backbone's {}", head.hidden, backbone.hidden())));
        }
        let dec = Src::pt(&file(files, "decoder")?, &["ema_plain.", ""], "decoder_embed.weight")?;
        let bf16 = match std::env::var("NS_JV_DECODER").as_deref() {
            Ok("bf16") | Err(_) => true,
            Ok("f32") => false,
            Ok(v) => return Err(Error(format!("NS_JV_DECODER={v}: f32 or bf16"))),
        };
        let decoder = decoder::Decoder::load(&dec, gpu, bf16)?;
        if decoder.codes != head::CODES {
            return Err(Error(format!("the decoder reads {} codes, the generator draws {}", decoder.codes, head::CODES)));
        }
        let merges = std::fs::read_to_string(file(files, "clip-merges")?).map_err(|e| Error(format!("CLIP's merges: {e}")))?;
        let clip = clip::TextTower::load(&Src::safetensors(&file(files, "clip")?, "")?, &merges, gpu)?;
        let load_s = t0.elapsed().as_secs_f64();
        log(format!(
            "{ARCH}: loaded in {load_s:.1} s on {} (backbone + LoRAs {tb:.1} s, {:.0} MB of LoRAs; head {:.0} MB, decoder {:.0} MB, CLIP text {:.0} MB)",
            gpu.name,
            backbone.lora_bytes as f64 / 1e6,
            head.bytes as f64 / 1e6,
            decoder.bytes as f64 / 1e6,
            clip.bytes as f64 / 1e6
        ));
        let mut j = Jeveration { gpu: gpu.clone(), nsd: Nsd::new(gpu)?, backbone, head, codebook, clip, decoder, busy: Mutex::new(()), load_s };
        // one picture at load: the first pass builds every oneDNN primitive and SYCL kernel of the head and the decoder
        // (their shapes never change) and the backbone's (a pass of the same row count), which took 1.0 s more
        // than a warm picture on the first request
        let tw = Instant::now();
        j.picture(WARM_PROMPT, 0)?;
        j.load_s = t0.elapsed().as_secs_f64();
        log(format!("{ARCH}: warmed up in {:.2} s", tw.elapsed().as_secs_f64()));
        Ok(j)
    }

    /// One picture of a prompt for a seed: RGB bytes [512, 512, 3] and the times
    pub fn picture(&self, prompt: &str, seed: u64) -> Result<(Vec<u8>, Times)> {
        let mut t = Times::default();
        let mut rng = head::Rng::new(seed);
        let t0 = Instant::now();
        let st = self.head.draw(&mut rng);
        let rows = self.head.decision_rows(&st);
        let ids = self.backbone.ids(prompt);
        t.prep = t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        let hq = self.backbone.decide(&self.nsd, &ids, &rows)?;
        self.nsd.wait()?;
        t.backbone = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let logits = self.head.logits(&self.nsd, &hq, &st)?;
        let codes = head::sample(&logits, &mut rng);
        t.head = t1.elapsed().as_secs_f64();
        let t2 = Instant::now();
        let text = self.clip.encode(&self.nsd, prompt)?;
        self.nsd.wait()?;
        t.clip = t2.elapsed().as_secs_f64();
        let t3 = Instant::now();
        let d = head::CODE_DIM;
        let z: Vec<f32> = codes.iter().flat_map(|c| self.codebook[c * d..(c + 1) * d].iter().copied()).collect();
        let rgb = self.decoder.decode(&self.nsd, &z, &text)?;
        t.decoder = t3.elapsed().as_secs_f64();
        Ok((rgb, t))
    }
}

impl ImageEngine for Jeveration {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: SIZE, height: SIZE, steps: 1, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Simple, shift: 1.0 }
    }
    fn samplers(&self) -> Vec<Sampler> {
        vec![Sampler::Euler]
    }
    fn schedules(&self) -> Vec<Schedule> {
        vec![Schedule::Simple]
    }
    /// one pass, no guidance
    fn guidance(&self) -> bool {
        false
    }
    fn shift(&self) -> bool {
        false
    }
    fn grid(&self) -> u32 {
        SIZE
    }
    fn steps_for(&self, _req: &ImageRequest) -> u32 {
        1
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }

    fn generate(&self, req: &ImageRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        let _one = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        let t0 = Instant::now();
        if req.edit.is_some() {
            return Err(Error(format!("{NAME} makes pictures from text here: it takes no picture to edit")));
        }
        if req.negative.as_deref().is_some_and(|n| !n.trim().is_empty()) {
            return Err(Error(format!("{NAME} takes no negative prompt: one forward pass, no guidance")));
        }
        if !req.loras.is_empty() {
            return Err(Error(format!("{NAME} takes no LoRAs")));
        }
        if req.rgba {
            return Err(Error(format!("{NAME} makes opaque pictures (RGB): no rgba")));
        }
        if req.width.is_some_and(|w| w != SIZE) || req.height.is_some_and(|h| h != SIZE) {
            return Err(Error(format!("{NAME} draws 512 x 512 only (asked {}x{})", req.width.unwrap_or(SIZE), req.height.unwrap_or(SIZE))));
        }
        let prompt = req.prompt.trim();
        if prompt.is_empty() {
            return Err(Error("prompt: what to draw".into()));
        }
        let mut out = Vec::new();
        for p in 0..req.n.max(1) {
            progress(Step { picture: p, at: 0, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
            let tp = Instant::now();
            let (rgb, t) = self.picture(prompt, req.seed.wrapping_add(p as u64))?;
            eprintln!(
                "{ARCH}: picture {} in {:.2} s (prep {:.3}, backbone {:.3}, head {:.3}, clip {:.3}, decoder {:.3})",
                p + 1,
                tp.elapsed().as_secs_f64(),
                t.prep,
                t.backbone,
                t.head,
                t.clip,
                t.decoder
            );
            progress(Step { picture: p, at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
            out.push(Picture { width: SIZE, height: SIZE, channels: 3, data: rgb });
        }
        Ok(out)
    }

    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} in Rust and SYCL on {}: Qwen3.5-4B (Q8_0) + LoRAs, image head, TA-TiTok decoder, CLIP text tower", self.gpu.name)]
    }
}
