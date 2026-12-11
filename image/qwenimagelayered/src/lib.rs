//! Qwen-Image-Layered on Intel Arc (SYCL): one RGBA picture taken apart into RGBA layers (diffusers'
//! QwenImageLayeredPipeline). The engine is being written; `load` says so until it is.

use std::sync::Arc;

use nextsycl_core::Gpu;
use nextsycl_image::{Defaults, Error, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule, Step};

pub const ARCH: &str = "qwen-image-layered";
/// transformer: the GGUF; text-encoder: the first safetensors shard (the others and model.safetensors.index.json beside
/// it); vae: diffusion_pytorch_model.safetensors (its config.json beside it); tokenizer: processor/tokenizer.json
pub const ROLES: &[&str] = &["transformer", "text-encoder", "vae", "tokenizer"];

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH], name: "Qwen-Image-Layered (20B MMDiT, Qwen2.5-VL text encoder, RGBA VAE): a picture into RGBA layers", roles: ROLES, load, options: &[] }
}

fn load(_files: &ModelFiles, _gpus: &[Arc<Gpu>], _o: &LoadOptions, _log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    Err(Error("qwen-image-layered: the engine is not written yet".into()))
}

#[allow(dead_code)]
struct Layered;

impl ImageEngine for Layered {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 640, height: 640, steps: 50, cfg: 4.0, sampler: Sampler::Euler, schedule: Schedule::Shift, shift: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        0.0
    }
    fn generate(&self, _req: &ImageRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(Error("qwen-image-layered takes a picture apart (image.layers); it does not draw from a prompt".into()))
    }
}
