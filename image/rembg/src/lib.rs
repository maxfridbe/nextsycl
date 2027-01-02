//! Background removal as an image engine (`image.remove_background`): a picture in, the picture as RGBA (its own RGB,
//! straight alpha) and its mask out, both at the picture's size.
//!
//! - `birefnet`: the foundation's remover (`nextsycl-remover`: ZhengPeng7/BiRefNet, Swin-L, float32 on the GPU), the
//!   one the 3D engines cut their pictures out with - its own preparation and mask (TRELLIS.2's rembg.BiRefNet).
//! - `isnet`: IS-Net general-use as rembg runs it (`isnet.rs`), its preparation and mask rembg's own: Pillow's Lanczos
//!   to 1024, divided by the picture's largest value, less 0.5; the prediction scaled to its own [min, max], 8 bits,
//!   Lanczos back to the picture's size.
//!
//! `post_process_mask` is rembg's post_process_mask for either: an opening (OpenCV's 3 x 3 ellipse, a cross), OpenCV's
//! 5 x 5 Gaussian (sigma 2, borders reflected 101), a threshold at 127 - the platform asks rembg for it. After
//! nextcuda's image/rembg (the same API, the same checks).

pub mod check;
pub mod ffi;
pub mod isnet;
pub mod onnx;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::Gpu;
pub use nextsycl_image::matte::{post_process_mask, with_alpha};
use nextsycl_image::{Defaults, Error, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule, Step};
pub use nextsycl_remover::Remover;

pub const ARCH_BIREFNET: &str = "birefnet";
pub const ARCH_ISNET: &str = "isnet";

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH_BIREFNET, ARCH_ISNET], name: "background removal: BiRefNet, IS-Net general-use (Rust + SYCL)", roles: &["remover"], load, options: &[] }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    let gpu = gpus.first().cloned().ok_or_else(|| Error("a background remover needs a GPU".into()))?;
    if let Some(p) = files.get("isnet") {
        let t0 = Instant::now();
        let net = isnet::IsNet::load(&onnx::Model::open(p)?, &gpu)?;
        let secs = t0.elapsed().as_secs_f64();
        log(format!("isnet: loaded in {secs:.1} s on {} ({:.0} MB)", gpu.name, net.bytes as f64 / 1e6));
        return Ok(Box::new(IsNetEngine { net: Mutex::new(net), load_secs: secs }));
    }
    let path: PathBuf = files.get("remover").or_else(|| files.values().next()).cloned()
        .ok_or_else(|| Error("birefnet: no remover file (the card names it)".into()))?;
    let r = Remover::load(&path, &gpu)?;
    log(format!("birefnet: loaded in {:.1} s on {}", r.load_seconds, gpu.name));
    Ok(Box::new(BiRefNet { load_secs: r.load_seconds, r: Mutex::new(r) }))
}

/// What both engines say a request to draw
fn no_drawing(arch: &str) -> Error {
    Error(format!("{arch} removes backgrounds (image.remove_background); it does not draw"))
}

fn no_defaults() -> Defaults {
    Defaults { width: 0, height: 0, steps: 1, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Simple, shift: 1.0 }
}

pub struct BiRefNet {
    r: Mutex<Remover>,
    load_secs: f64,
}

impl ImageEngine for BiRefNet {
    fn arch(&self) -> &'static str {
        ARCH_BIREFNET
    }
    fn defaults(&self) -> Defaults {
        no_defaults()
    }
    fn load_seconds(&self) -> f64 {
        self.load_secs
    }
    fn generate(&self, _req: &ImageRequest, _p: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(no_drawing(ARCH_BIREFNET))
    }
    fn removes_background(&self) -> bool {
        true
    }
    fn remove_background(&self, pic: &Picture, post_process: bool) -> Result<(Picture, Picture)> {
        let r = self.r.lock().unwrap_or_else(|p| p.into_inner());
        let mut mask = r.mask(pic)?;
        if post_process {
            mask = post_process_mask(&mask);
        }
        Ok((with_alpha(pic, &mask), mask))
    }
}

pub struct IsNetEngine {
    net: Mutex<isnet::IsNet>,
    load_secs: f64,
}

impl IsNetEngine {
    /// rembg's input: Pillow's Lanczos to 1024 x 1024, divided by its largest value, less 0.5 (std 1), channels-last -
    /// in float64 as numpy does it, then float32
    pub fn input(pic: &Picture) -> Vec<f32> {
        let r = pic.rgb().resize_lanczos(isnet::SIDE as u32, isnet::SIDE as u32);
        let mx = (*r.data.iter().max().unwrap_or(&0) as f64).max(1e-6);
        r.data.iter().map(|&v| (v as f64 / mx - 0.5) as f32).collect()
    }

    /// rembg's mask from the prediction: scaled to its [min, max] (float32), times 255 truncated, Lanczos to w x h
    pub fn mask_of(pred: &[f32], w: u32, h: u32) -> Picture {
        let (mi, ma) = pred.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
        let d = ma - mi;
        let m = Picture { width: isnet::SIDE as u32, height: isnet::SIDE as u32, channels: 1,
                          data: pred.iter().map(|&v| if d > 0.0 { (((v - mi) / d) * 255.0) as u8 } else { 0 }).collect() };
        m.resize_lanczos(w, h)
    }
}

impl ImageEngine for IsNetEngine {
    fn arch(&self) -> &'static str {
        ARCH_ISNET
    }
    fn defaults(&self) -> Defaults {
        no_defaults()
    }
    fn load_seconds(&self) -> f64 {
        self.load_secs
    }
    fn generate(&self, _req: &ImageRequest, _p: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(no_drawing(ARCH_ISNET))
    }
    fn removes_background(&self) -> bool {
        true
    }
    fn remove_background(&self, pic: &Picture, post_process: bool) -> Result<(Picture, Picture)> {
        let net = self.net.lock().unwrap_or_else(|p| p.into_inner());
        let pred = net.forward(&Self::input(pic))?;
        let mut mask = Self::mask_of(&pred, pic.width, pic.height);
        if post_process {
            mask = post_process_mask(&mask);
        }
        Ok((with_alpha(pic, &mask), mask))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mask_scales_the_prediction_to_its_range() {
        let side = isnet::SIDE;
        let pred: Vec<f32> = (0..side * side).map(|i| if i % side < side / 2 { 0.25 } else { 0.75 }).collect();
        let m = IsNetEngine::mask_of(&pred, side as u32, side as u32);
        assert_eq!((m.data[0], m.data[side - 1]), (0, 255));
        // a flat prediction has no range: no object
        assert!(IsNetEngine::mask_of(&vec![0.5; side * side], 4, 4).data.iter().all(|&v| v == 0));
    }
}
