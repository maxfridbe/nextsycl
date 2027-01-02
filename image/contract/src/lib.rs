//! The contract between the image server / command line and the image engines. An engine is one model architecture's
//! whole pipeline - text encoder, denoiser, sampler steps, VAE decode - with its own kernels (`kernels/image/<arch>`)
//! and memory plan. The server drives it only through `ImageEngine`; it is chosen by the architecture its registry
//! entry names (`ImageKind`). Samplers, schedules, LoRAs and pictures are `nextsycl_diffusion`'s.

pub mod layout;
pub mod matte;
pub mod svg;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

pub use nextsycl_core::options::Given;
pub use nextsycl_core::{At, EngineOption, Error, Gpu, Result};
pub use nextsycl_diffusion::{LoraUse, Picture, Sampler, Schedule};

/// One generation: the prompt and its settings. `None` fields take the engine's defaults.
#[derive(Clone, Debug, Default)]
pub struct ImageRequest {
    pub prompt: String,
    /// what to steer away from (classifier-free guidance's negative prompt)
    pub negative: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub steps: Option<u32>,
    /// guidance scale (1.0: no guidance - one model call a step)
    pub cfg: Option<f32>,
    pub seed: u64,
    /// pictures to make (seeds seed, seed + 1, ...)
    pub n: u32,
    pub sampler: Option<Sampler>,
    pub schedule: Option<Schedule>,
    pub shift: Option<f32>,
    /// LoRAs for this request only (a preset's LoRAs were merged at load)
    pub loras: Vec<LoraUse>,
    /// an edit: the picture to change and its instructions are `prompt`
    pub edit: Option<Edit>,
    /// keep an alpha channel (models that make transparency)
    pub rgba: bool,
    /// the engine's own options for this request, by name (`--opt-NAME`, an API request's `options`), checked
    /// against those it declares for requests
    pub extra: Given,
}

/// What an edit starts from
#[derive(Clone, Debug)]
pub struct Edit {
    pub image: Picture,
    /// more reference pictures ("put this chair by the window")
    pub refs: Vec<Picture>,
    /// where the edit may change the picture (white: change)
    pub mask: Option<Picture>,
    /// how far from the original (1.0: as far as a new picture)
    pub strength: f32,
    /// the pictures also condition the model as an edit's (its references, read by its vision tower); false: a plain
    /// img2img - the denoise starts from `image` (strength below 1) and the prompt alone guides it
    pub condition: bool,
}

/// One reading (an OCR model's request): pictures in reading order and the instruction
/// A picture split into layers (`ImageEngine::decompose`: Qwen-Image-Layered): the picture, RGBA, and how to take it apart
#[derive(Clone, Debug)]
pub struct LayersRequest {
    /// the picture to decompose (RGBA; an RGB one is opaque)
    pub picture: Picture,
    /// what the picture shows; None or empty: the model's own text encoder describes it (`use_en_prompt` picks the language)
    pub caption: Option<String>,
    /// what to steer away from (None: the model's own, a single space)
    pub negative: Option<String>,
    /// how many layers to make besides the picture's own composite (the model was trained on 3 to 8)
    pub layers: u32,
    pub steps: Option<u32>,
    /// true classifier-free guidance (above 1: two passes a step)
    pub cfg: Option<f32>,
    /// the working size's bucket: the picture is scaled to about resolution x resolution pixels (640 or 1024)
    pub resolution: Option<u32>,
    pub seed: u64,
    /// rescale the guided prediction to the conditional one's norm
    pub cfg_normalize: Option<bool>,
    /// an automatic caption in English (else Chinese)
    pub use_en_prompt: bool,
    pub extra: Given,
}

/// The layers made: RGBA pictures at the working size, the bottom layer first as the model returns them
#[derive(Clone, Debug, Default)]
pub struct LayersOutput {
    pub layers: Vec<Picture>,
    /// the caption the layers were made under (the request's, or the one the model wrote)
    pub caption: String,
    pub captioned: bool,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub seconds: f64,
}

#[derive(Clone, Debug, Default)]
pub struct OcrRequest {
    /// the pages, in order (a single picture: its tiles are read too; several: each page whole)
    pub pages: Vec<Picture>,
    /// the instruction ("document parsing.", "Free OCR.", "<|grounding|>Convert the document to markdown.", ...);
    /// empty: the engine's default; several pages are read under the model's multi-page instruction
    pub prompt: String,
    /// read a single picture's tiles as well as the whole (more detail, more tokens); None: the engine's default
    pub tiles: Option<bool>,
    /// tokens to write at most (0: the engine's default)
    pub max_tokens: u32,
    /// no n-gram of this many tokens repeated within the window (0: off; None: the model's own setting)
    pub ngram: Option<u32>,
    pub ngram_window: Option<u32>,
    /// sampling temperature (0: greedy - the model's own setting for reading)
    pub temperature: f32,
    pub seed: u64,
    /// read the text inside the pictures the model only marks (a second pass a picture); None: the engine's default
    pub figures: Option<bool>,
    /// find columns (blocks side by side, a gutter between) and read each on its own, in reading order; None: the
    /// engine's default
    pub columns: Option<bool>,
    /// several pages: each read on its own (its tiles too), the readings joined with `<PAGE>` marks - else the model's
    /// own multi-page reading in one pass (each page seen whole); None: the engine's default
    pub each_page: Option<bool>,
    /// the engine's own options for this request, by name
    pub extra: Given,
}

/// An instruction an OCR model is trained on: its id, the text, what it reads
#[derive(Clone, Debug)]
pub struct OcrPrompt {
    pub id: &'static str,
    pub prompt: &'static str,
    pub title: &'static str,
}

/// What a reading made
#[derive(Clone, Debug, Default)]
pub struct OcrOutput {
    /// the text as the model wrote it (its layout markup kept: boxes, tables; several pages: a `<PAGE>` mark before each)
    pub text: String,
    /// the instruction it read under (several pages: the model's multi-page one)
    pub prompt: String,
    pub prompt_tokens: u32,
    pub tokens: u32,
    /// seconds to see the pages and read the prompt, then to write
    pub prompt_seconds: f64,
    pub seconds: f64,
}

/// One upscale (an upscaler's request): the picture and the variant's settings. `None` fields take the engine's
/// defaults
#[derive(Clone, Debug)]
pub struct UpscaleRequest {
    pub picture: Picture,
    /// the variant of the family (Real-ESRGAN: realesrgan-x4plus, realesrgan-x4plus-anime, realesr-animevideov3;
    /// waifu2x: models-cunet, models-upconv_7_anime_style_art_rgb, models-upconv_7_photo; SeedVR2: seedvr2-3b, seedvr2-7b;
    /// FlashVSR: flashvsr-v1.1)
    pub variant: Option<String>,
    /// the factor (Real-ESRGAN: 2, 3, 4 as the variant takes; waifu2x: 1, 2, 4 ... 32)
    pub scale: Option<u32>,
    /// waifu2x's denoise level, -1 (none) to 3
    pub noise: Option<i32>,
    /// the tile's side in input pixels (the picture goes through the model in tiles this big, overlapped)
    pub tile: Option<u32>,
    /// the noise's seed (a diffusion upscaler's: FlashVSR's one step); None: the engine's default
    pub seed: Option<u64>,
    /// the engine's own options for this request, by name (an API request's `options`, or its top-level fields the
    /// engine declares for requests: FlashVSR's sparse_ratio, local_range, color_fix), checked against those it declares
    pub extra: Given,
}

/// What an upscale was made with
#[derive(Clone, Debug, Default)]
pub struct UpscaleInfo {
    pub variant: String,
    pub scale: u32,
    pub noise: Option<i32>,
    pub tile: u32,
    pub tiles: u32,
    pub seconds: f64,
}

/// One vectorization (a picture-to-SVG model's request: StarVector, Unlimited-SVG). `None` fields take the model's own
/// settings (StarVector's generate_im2svg: 2 beams sampled, top_p 0.9, temperature 1; Unlimited-SVG: greedy)
#[derive(Clone, Debug)]
pub struct VectorizeRequest {
    pub picture: Picture,
    /// the sequence's length at most, as the model's `max_length` counts it (the picture's embedding rows and the prompt
    /// included); 0: the engine's default
    pub max_length: u32,
    /// the SVG's tokens at most (the picture and the prompt not counted); 0: from max_length, else the engine's default
    pub max_tokens: u32,
    /// beams (1: no beam search)
    pub beams: Option<u32>,
    /// sample (true: the model's own setting) or take the most likely tokens
    pub sample: Option<bool>,
    pub top_p: Option<f32>,
    pub temperature: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub seed: u64,
}

impl Default for VectorizeRequest {
    fn default() -> Self {
        VectorizeRequest { picture: Picture::new(1, 1, 3), max_length: 0, max_tokens: 0, beams: None, sample: None, top_p: None, temperature: None, repetition_penalty: None, seed: 0 }
    }
}

/// What a vectorization made
#[derive(Clone, Debug, Default)]
pub struct VectorizeOutput {
    /// the SVG: complete and well-formed XML ("<svg" to "</svg>"). A model that ended it itself is returned as it
    /// wrote it; when the length limit stopped it short the engine closes what it had (see `truncated`)
    pub svg: String,
    /// `svg` is complete: it ends with "</svg>" and parses (false only when even the closed text did not parse)
    pub closed: bool,
    /// the length limit stopped the model before it wrote "</svg>": `svg` is what it had written, cut back to its
    /// last whole piece and closed
    pub truncated: bool,
    /// the engine changed the model's text (cut a partial token, closed open elements, added a namespace)
    pub repaired: bool,
    /// the sequence length the request was held to (max_length as the model counts it: the picture's rows and the
    /// prompt included)
    pub max_length: u32,
    pub tokens: u32,
    pub prompt_tokens: u32,
    /// seconds to see the picture and read the prompt, then to write
    pub prompt_seconds: f64,
    pub seconds: f64,
}

/// One variant an upscaler offers, for `info` and a page
#[derive(Clone, Debug)]
pub struct UpscaleVariant {
    pub id: &'static str,
    pub about: &'static str,
    pub scales: &'static [u32],
    /// the denoise levels it takes (empty: none)
    pub noise: &'static [i32],
}

/// The engine's own defaults, shown by `info` and used for the request's `None` fields
#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub cfg: f32,
    pub sampler: Sampler,
    pub schedule: Schedule,
    pub shift: f32,
}

/// Progress, reported as the engine goes
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// which picture of the request (0-based)
    pub picture: u32,
    /// the denoising step done, of `of` (0 of n: the text is encoded)
    pub at: u32,
    pub of: u32,
    /// seconds since the request started
    pub seconds: f64,
}

/// A model's files by role ("transformer", "text-encoder", "vae", ...: the engine says which it needs)
pub type ModelFiles = BTreeMap<String, PathBuf>;

/// How an engine is loaded
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// LoRAs merged into the weights at load (a preset's)
    pub merge_loras: Vec<LoraUse>,
    /// settings by name (a registry entry's and its LoRAs' `env`): what the process environment would hold when the
    /// engine is served; an engine reads a setting here first, then from the environment
    pub settings: BTreeMap<String, String>,
}

impl LoadOptions {
    /// A setting: from `settings`, else the environment
    pub fn setting(&self, name: &str) -> Option<String> {
        self.settings.get(name).cloned().or_else(|| std::env::var(name).ok())
    }
}

/// The aspect ratios and pixel budgets an engine offers for choosing a size
#[derive(Clone, Debug)]
pub struct SizePresets {
    pub ratios: &'static [&'static str],
    pub pixels: &'static [u32],
}

/// The runtime one image architecture brings
pub trait ImageEngine: Send + Sync {
    /// its architecture (the registry entry's "arch")
    fn arch(&self) -> &'static str;
    fn defaults(&self) -> Defaults;
    /// whether it takes `ImageRequest::edit`
    fn edits(&self) -> bool {
        false
    }
    /// whether it takes `ImageRequest::loras` (a request's LoRAs on a side path, the weights as loaded); else a server
    /// reloads the model with them merged
    fn side_loras(&self) -> bool {
        false
    }
    /// the samplers it runs (a request naming another is refused)
    fn samplers(&self) -> Vec<Sampler> {
        Sampler::ALL.to_vec()
    }
    /// the schedules it runs
    fn schedules(&self) -> Vec<Schedule> {
        Schedule::ALL.to_vec()
    }
    /// whether it takes guidance (cfg above 1, a negative prompt)
    fn guidance(&self) -> bool {
        true
    }
    /// the grid a picture's sides are multiples of (a page snaps its size fields to it)
    fn grid(&self) -> u32 {
        16
    }
    /// whether `ImageRequest::rgba` gives a picture with an alpha channel (a page offers the box only then)
    fn transparent(&self) -> bool {
        false
    }
    /// the sizes a page can compute for it: aspect ratios ("W:H") and pixel budgets (a size is a budget at a ratio,
    /// each side rounded to the grid; MOSS-Image's: its Gradio app's)
    fn size_presets(&self) -> Option<SizePresets> {
        None
    }
    /// whether it takes `ImageRequest::shift` (the schedule's shift; else the model's own is used)
    fn shift(&self) -> bool {
        true
    }
    /// the options it takes beyond the request's fields (its kind's `options`)
    fn options(&self) -> &'static [EngineOption] {
        &[]
    }
    /// the steps a request runs (its own, else the defaults; an engine whose options change it says so)
    fn steps_for(&self, req: &ImageRequest) -> u32 {
        req.steps.unwrap_or(self.defaults().steps)
    }
    /// the prompt the last `generate` really ran when it rewrote the request's (a model's own prompt rewriting: Ideogram's magic
    /// prompt writes a JSON caption); None: the request's went in as it was
    fn revised_prompt(&self) -> Option<String> {
        None
    }
    /// seconds the load took
    fn load_seconds(&self) -> f64;
    /// make the request's pictures, reporting each step (an error from `progress` stops it there: a cancel)
    fn generate(&self, req: &ImageRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>>;
    /// lines for `status`: its GPUs, memory, what is loaded where
    fn report(&self) -> Vec<String> {
        Vec::new()
    }
    /// whether it reads pictures (an OCR model: `ocr`) rather than makes them
    fn reads(&self) -> bool {
        false
    }
    /// the instructions it reads by (the first is its default), for a page to offer
    fn ocr_prompts(&self) -> Vec<OcrPrompt> {
        Vec::new()
    }
    /// read the request's pages, each piece of text as it is written to `text`
    fn ocr(&self, _req: &OcrRequest, _text: &mut dyn FnMut(&str)) -> Result<OcrOutput> {
        Err(Error(format!("{} makes pictures; it does not read them", self.arch())))
    }
    /// the variants it upscales with (an upscaler: `upscale`); empty for every other engine
    fn upscale_variants(&self) -> Vec<UpscaleVariant> {
        Vec::new()
    }
    /// a picture made bigger, reporting each tile done (`Step::at` of `of`)
    fn upscale(&self, _req: &UpscaleRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<(Picture, UpscaleInfo)> {
        Err(Error(format!("{} does not upscale (an upscaler: real-esrgan, waifu2x, seedvr2, flashvsr)", self.arch())))
    }
    /// whether it upscales a clip as a whole (`upscale_clip`: frames together, for steadiness over time) rather than a
    /// frame at a time (`upscale`)
    fn upscales_clips(&self) -> bool {
        false
    }
    /// a clip made bigger as a whole: its frames taken from `next` in order (None: the clip has ended; each the size
    /// of `req.picture`), each frame made handed to `put` in order (an error from either stops it: a cancel)
    fn upscale_clip(&self, _req: &UpscaleRequest, _next: &mut dyn FnMut() -> Result<Option<Picture>>, _put: &mut dyn FnMut(Picture) -> Result<()>)
        -> Result<UpscaleInfo> {
        Err(Error(format!("{} upscales a frame at a time (upscale)", self.arch())))
    }
    /// whether it writes a picture as SVG (`vectorize`: StarVector)
    fn vectorizes(&self) -> bool {
        false
    }
    /// the picture as SVG, each piece of text as it is written to `text` (an error from `text` stops it: a cancel)
    fn vectorize(&self, _req: &VectorizeRequest, _text: &mut dyn FnMut(&str) -> Result<()>) -> Result<VectorizeOutput> {
        Err(Error(format!("{} does not vectorize pictures (starvector does)", self.arch())))
    }
    /// whether it removes pictures' backgrounds (`remove_background`: BiRefNet, IS-Net, RMBG-3.0)
    fn removes_background(&self) -> bool {
        false
    }
    /// the picture's object kept, its background removed: (the picture as RGBA - its own RGB, straight alpha: the mask -
    /// and the mask alone, 8 bits a pixel), both the picture's size; `post_process`: rembg's post_process_mask (an
    /// opening, a blur, a threshold: a hard 0 / 255 mask)
    fn remove_background(&self, _pic: &Picture, _post_process: bool) -> Result<(Picture, Picture)> {
        Err(Error(format!("{} does not remove backgrounds (birefnet, isnet-general-use, rmbg-3.0 do)", self.arch())))
    }
    /// whether it estimates depth (`depth`: Depth Anything V2); video.control's depth control video is made with it
    /// Whether `decompose` works: the engine takes a picture apart into RGBA layers (Qwen-Image-Layered)
    fn decomposes(&self) -> bool {
        false
    }
    /// A picture taken apart into layers; `progress` is told each step and may stop the run by returning an error
    fn decompose(&self, _req: &LayersRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<LayersOutput> {
        Err(Error(format!("{} does not decompose pictures into layers (qwen-image-layered does)", self.arch())))
    }
    fn estimates_depth(&self) -> bool {
        false
    }
    /// the picture's relative inverse depth (near = large; its scale is the model's own, not metres), one value a pixel
    /// at the picture's size, rows top to bottom (a clip's frames are scaled by the clip's range by the caller)
    fn depth(&self, _pic: &Picture) -> Result<Vec<f32>> {
        Err(Error(format!("{} does not estimate depth (depth-anything-v2 does)", self.arch())))
    }
}

/// How an engine loads: its files, its GPUs, the options, a log
pub type LoadFn = fn(&ModelFiles, &[Arc<Gpu>], &LoadOptions, &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>>;

/// An engine's registry entry
pub struct ImageKind {
    /// the architectures it serves (a registry entry's "arch", or a GGUF's general.architecture)
    pub archs: &'static [&'static str],
    /// what it is
    pub name: &'static str,
    /// the file roles it needs
    pub roles: &'static [&'static str],
    pub load: LoadFn,
    /// the options it takes (`--opt-NAME`: nextsycl_core::options) - at load as the variables they name (in
    /// `LoadOptions::settings` too), per request in `ImageRequest::extra`
    pub options: &'static [EngineOption],
}

/// The entry of `kinds` serving `arch`
pub fn kind_for<'k>(kinds: &'k [ImageKind], arch: &str) -> std::result::Result<&'k ImageKind, String> {
    kinds.iter().find(|k| k.archs.contains(&arch)).ok_or_else(|| {
        let known: Vec<&str> = kinds.iter().flat_map(|k| k.archs.iter().copied()).collect();
        format!("image architecture {arch:?} has no engine here (known: {})", known.join(", "))
    })
}

/// Depth maps scaled together to 8 bits: (d - min) / (max - min) * 255 over all of them, truncated (a flat set is 0)
pub fn depth8(maps: &[&[f32]]) -> Vec<Vec<u8>> {
    let (mi, ma) = maps.iter().flat_map(|m| m.iter()).fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let d = ma - mi;
    maps.iter().map(|m| m.iter().map(|&v| if d > 0.0 { (((v - mi) / d) * 255.0).clamp(0.0, 255.0) as u8 } else { 0 }).collect()).collect()
}

#[cfg(test)]
mod depth_tests {
    use super::depth8;

    #[test]
    fn depth8_scales_by_the_common_range_and_truncates() {
        let a = [0.0f32, 1.0, 2.0];
        let b = [2.0f32, 4.0, 3.0];
        let o = depth8(&[&a, &b]);
        assert_eq!(o[0], vec![0, 63, 127]);
        assert_eq!(o[1], vec![127, 255, 191]);
        // a flat set has no range
        assert_eq!(depth8(&[&[3.0, 3.0]])[0], vec![0, 0]);
    }
}
