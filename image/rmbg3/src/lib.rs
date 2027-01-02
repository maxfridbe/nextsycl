//! RMBG-3.0 (Bria): background removal by a picture editor. Bria's Fibo 2.0, a few-step diffusion transformer, was
//! trained on one instruction - draw this picture's alpha matte - and that drawing is the mask: soft, with hair, fur and
//! thin parts in greys. Diffusers' BriaFibo2Pipeline in Rust and SYCL, on Bria's own int8 files; after nextcuda's
//! image/rmbg3 (the same stages, the same checks).
//!
//! ```text
//!   picture -> about a megapixel, sides multiples of 16 (the trained size nearest its shape)
//!     -> at most 768 a side -> Qwen3-VL-4B with the instruction around it -> six bundles of its states    (encoder.rs)
//!     -> FLUX.2's VAE -> the picture's patches                                                                (vae.rs)
//!   noise (a CPU generator seeded 0: the same picture gives the same matte) -> 4 Euler steps of the transformer, the
//!     picture's patches beside the noisy ones, no guidance                                                    (dit.rs)
//!   -> the VAE's decoder -> grey -> Lanczos to the picture's size: the alpha
//! ```
//!
//! One card, every weight resident. The picture is scaled to the working size whole (the reference crops what its shape
//! misses by, under a percent or two: a matte has to lie on its picture edge to edge).

pub mod check;
pub mod dit;
pub mod encoder;
pub mod ffi;
pub mod mat;
pub mod vae;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_diffusion::torch_rng::Mt19937;
use nextsycl_gguf::safetensors::{SafeTensors, StTensor};
use nextsycl_image::matte::{post_process_mask, with_alpha};
use nextsycl_image::{Defaults, Error, ImageEngine, ImageKind, ImageRequest, LoadOptions, ModelFiles, Picture, Result, Sampler, Schedule, Step};

pub const ARCH: &str = "rmbg3";
/// Bria's int8 transformer, its int8 Qwen3-VL-4B, FLUX.2's VAE, Qwen's `tokenizer.json`
pub const ROLES: &[&str] = &["transformer", "text-encoder", "vae", "tokenizer"];
/// the steps the model is distilled for
pub const STEPS: usize = 4;
/// a side is a multiple of this: the VAE's 8 times the 2 x 2 patch
const GRID: u32 = 16;
const AREA: u32 = 1024 * 1024;
/// the picture's longer side as the text encoder sees it
const SEEN: u32 = 768;
/// the room a card keeps free (no out-of-memory error exists: past the card's memory the driver spills)
const MARGIN: u64 = 3 << 29;
const GIB: f64 = (1u64 << 30) as f64;

pub fn kind() -> ImageKind {
    ImageKind { archs: &[ARCH], name: "background removal: RMBG-3.0 (Fibo 2.0's 8B DiT drawing the matte, Qwen3-VL-4B, FLUX.2's VAE; 4 steps; Rust + SYCL)", roles: ROLES, load, options: &[] }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn ImageEngine>> {
    Ok(Box::new(Rmbg3::load(files, gpus, log)?))
}

fn role<'f>(files: &'f ModelFiles, r: &str) -> Result<&'f Path> {
    files.get(r).map(|p| p.as_path()).ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// The noise levels: linspace(1, 1/4, 4) under FlowMatchEuler's exponential shift for a picture of `tokens` patches (mu
/// from 0.5 at 256 patches to 1.15 at 4,096, a line beyond), then 0
pub fn sigmas(tokens: usize) -> Vec<f32> {
    let m = (1.15 - 0.5) / (4096.0 - 256.0);
    let e = (tokens as f64 * m + 0.5 - m * 256.0).exp();
    (0..STEPS).map(|i| {
        let s = 1.0 - i as f64 * (1.0 - 1.0 / STEPS as f64) / (STEPS - 1) as f64;
        (e / (e + (1.0 / s - 1.0))) as f32
    }).chain([0.0]).collect()
}

/// The (width, height) the model was trained at that a picture's shape misses least: sides multiples of 16 from 64,
/// within a tenth of a megapixel, then the one nearest a megapixel, then the wider
pub fn working_size(w: u32, h: u32) -> (u32, u32) {
    let aspect = w as f64 / h as f64;
    let min = 4 * GRID;
    let mut best = ((f64::INFINITY, 0u32, 0i64), (1024, 1024));
    for cw in (min..2 * AREA / min).step_by(GRID as usize) {
        for ch in (min..2 * AREA / cw).step_by(GRID as usize) {
            let a = cw * ch;
            if (a as f64) < 0.9 * AREA as f64 || a as f64 > 1.1 * AREA as f64 {
                continue;
            }
            let r = cw as f64 / ch as f64;
            let crop = ((1.0 - (r / aspect).min(aspect / r)) * 1e9).round_ties_even();
            let key = (crop, a.abs_diff(AREA), -(cw as i64));
            if key < best.0 {
                best = (key, (cw, ch));
            }
        }
    }
    best.1
}

/// Pillow's Image.thumbnail size for a longer side of at most `side`
fn thumbnail(w: u32, h: u32, side: u32) -> (u32, u32) {
    if w <= side && h <= side {
        return (w, h);
    }
    let aspect = w as f64 / h as f64;
    let near = |x: f64, off: &dyn Fn(f64) -> f64| -> u32 { if off(x.floor()) <= off(x.ceil()) { x.floor().max(1.0) as u32 } else { x.ceil() as u32 } };
    if aspect <= 1.0 {
        (near(side as f64 * aspect, &|n| (aspect - n / side as f64).abs()), side)
    } else {
        (side, near(side as f64 / aspect, &|n| if n == 0.0 { f64::INFINITY } else { (aspect - side as f64 / n).abs() }))
    }
}

/// Qwen's smart_resize: sides the nearest multiples of 32, at least 65,536 pixels
fn smart_resize(w: u32, h: u32) -> (u32, u32) {
    let f = 32.0;
    let near = |v: u32| ((v as f64 / f).round_ties_even() * f).max(f);
    let (bw, bh) = (near(w), near(h));
    if bw * bh < 65536.0 {
        let b = (65536.0 / (w as f64 * h as f64)).sqrt();
        return (((w as f64 * b / f).ceil() * f) as u32, ((h as f64 * b / f).ceil() * f) as u32);
    }
    (bw as u32, bh as u32)
}

/// The text encoder's copy of the working picture
pub fn seen_copy(p: &Picture) -> Picture {
    let (w, h) = thumbnail(p.width, p.height, SEEN);
    let t = p.resize_bicubic(w, h);
    let (w, h) = smart_resize(w, h);
    t.resize_bicubic(w, h)
}

/// The decoder's picture as grey bytes (Pillow's "L" of its bytes)
pub fn grey(rgb: &[f32], w: u32, h: u32) -> Picture {
    let byte = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round_ties_even() as u32;
    Picture { width: w, height: h, channels: 1,
              data: rgb.chunks_exact(3).map(|p| ((byte(p[0]) * 19595 + byte(p[1]) * 38470 + byte(p[2]) * 7471 + 0x8000) >> 16) as u8).collect() }
}

/// Bytes a file's tensors take on the card: `each` a tensor's bytes there
fn on_card(path: &Path, each: impl Fn(&StTensor) -> u64) -> Result<u64> {
    Ok(mat::open(path)?.tensors.iter().map(each).sum())
}

/// What a picture's stages hold at once beside the weights, at the largest working size: the transformer's passes, or the
/// VAE's largest step; and what the kernels keep between calls. 2.2 GiB was the most measured: the front door plans with
/// what it saw the model take, so this asks for no more than that
fn work_bytes() -> u64 {
    let px = (AREA as f64 * 1.1) as usize;
    dit::work_bytes(512 + 2 * px / (GRID * GRID) as usize).max(vae::work_bytes(px)) + (11 << 26)
}

/// The transformer's small tensors float32, the encoder's vision tower too (bfloat16 in the files) and its token table
/// on the host; the VAE half
fn weight_bytes(files: &ModelFiles) -> Result<u64> {
    let wide = |t: &StTensor| if t.dtype == "I8" { t.bytes } else { t.elements() * 4 };
    let dit = on_card(role(files, "transformer")?, wide)?;
    let enc = on_card(role(files, "text-encoder")?, |t| if t.name.contains("embed_tokens") { 0 } else { wide(t) })?;
    let vae = on_card(role(files, "vae")?, |t| t.elements() * 2)?;
    Ok(dit + enc + vae)
}

pub struct Rmbg3 {
    nsd: Nsd,
    dit: dit::Dit,
    enc: encoder::Encoder,
    vae: vae::Vae,
    load_s: f64,
    busy: Mutex<()>,
}

/// Seconds a stage of one picture took
#[derive(Default, Debug)]
pub struct Times {
    /// the vision tower with the picture made for it, then the language model's layers
    pub tower: f64,
    pub encoder: f64,
    pub vae_in: f64,
    pub text: f64,
    pub steps: Vec<f64>,
    pub vae_out: f64,
}

impl Rmbg3 {
    pub fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], log: &mut dyn FnMut(String)) -> Result<Rmbg3> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("image");
        let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?.clone();
        room(&gpu, weight_bytes(files)? + work_bytes(), "the model and a picture's work")?;
        let nsd = Nsd::new(&gpu)?;
        let st: SafeTensors = mat::open(role(files, "transformer")?)?;
        let (te, tok, vae) = (role(files, "text-encoder")?, role(files, "tokenizer")?, role(files, "vae")?);
        // two files at a time: each keeps its own lines for the log
        let (enc, rest, lines) = std::thread::scope(|s| {
            let enc = s.spawn(|| {
                let mut lines = Vec::new();
                (encoder::Encoder::load(te, tok, &nsd, &mut |l| lines.push(l)), lines)
            });
            let rest = vae::Vae::load(vae, &nsd, log).and_then(|v| Ok((v, dit::Dit::load(&st, &nsd, log)?)));
            let (enc, lines) = enc.join().unwrap_or_else(|_| (Err(Error("the text encoder's loader stopped".into())), Vec::new()));
            (enc, rest, lines)
        });
        lines.into_iter().for_each(&mut *log);
        let (enc, (vae, dit)) = (enc?, rest?);
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("{ARCH}: loaded in {load_s:.1} s"));
        Ok(Rmbg3 { nsd, dit, enc, vae, load_s, busy: Mutex::new(()) })
    }

    /// The matte's patches from the picture's and the text's: `STEPS` Euler steps from `start`
    fn sample(&self, text: &dit::Text, pic: &[f32], start: &[f32], hw: (usize, usize), times: &mut Times) -> Result<Vec<f32>> {
        let gpu = &self.nsd.gpu;
        let sig = sigmas(hw.0 * hw.1);
        let pass = self.dit.pass(text, hw, &sig[..STEPS])?;
        let (pic, lat) = (DevBuf::from_f32(gpu, pic)?, DevBuf::from_f32(gpu, start)?);
        for (i, s) in sig.windows(2).enumerate() {
            let t = Instant::now();
            let v = self.dit.velocity(&self.nsd, &pass, text, &lat, &pic, i, None)?;
            self.dit.step(&lat, &v, s[1] - s[0])?;
            self.nsd.wait()?;
            times.steps.push(t.elapsed().as_secs_f64());
        }
        lat.to_f32()
    }

    /// The matte of a picture at its working size, at that size
    pub fn matte(&self, p: &Picture, seed: u64) -> Result<(Picture, Times)> {
        let mut times = Times::default();
        let (w, h) = (p.width as usize, p.height as usize);
        let t = Instant::now();
        let seen = seen_copy(p);
        let made = t.elapsed().as_secs_f64();
        let (bundles, n, tower) = self.enc.encode(&self.nsd, &seen)?;
        times.tower = made + tower;
        times.encoder = t.elapsed().as_secs_f64() - times.tower;
        let t = Instant::now();
        let text = self.dit.text(&self.nsd, &bundles, n)?;
        drop(bundles);
        times.text = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let rgb: Vec<f32> = p.data.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
        let pic = self.vae.encode(&self.nsd, &rgb, h, w)?;
        times.vae_in = t.elapsed().as_secs_f64();
        let hw = (h / GRID as usize, w / GRID as usize);
        let start = dit::patchify(&Mt19937::new(seed).randn(vae::CH * (h / 8) * (w / 8)), h / 8, w / 8);
        let lat = self.sample(&text, &pic, &start, hw, &mut times)?;
        let t = Instant::now();
        let out = self.vae.decode(&self.nsd, &lat, hw.0, hw.1)?;
        times.vae_out = t.elapsed().as_secs_f64();
        Ok((grey(&out, p.width, p.height), times))
    }
}

/// An error when `gpu` has not `need` bytes free with the margin to spare
fn room(gpu: &Gpu, need: u64, what: &str) -> Result<()> {
    let free = gpu.free_or_guess()?;
    if need + MARGIN > free {
        return Err(Error::no_room(format!("{ARCH}: {what} needs about {:.1} GiB on {} and 1.5 more stay free; {:.1} GiB are free", need as f64 / GIB, gpu.name, free as f64 / GIB)));
    }
    Ok(())
}

impl ImageEngine for Rmbg3 {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { width: 0, height: 0, steps: STEPS as u32, cfg: 1.0, sampler: Sampler::Euler, schedule: Schedule::Simple, shift: 1.0 }
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, _req: &ImageRequest, _p: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Picture>> {
        Err(Error("rmbg-3.0 removes backgrounds (image.remove_background); it does not draw".into()))
    }
    fn removes_background(&self) -> bool {
        true
    }
    fn remove_background(&self, pic: &Picture, post_process: bool) -> Result<(Picture, Picture)> {
        let _one = self.busy.lock().unwrap_or_else(|p| p.into_inner());
        let t0 = Instant::now();
        // the card may have filled since the load (another engine's work grew)
        room(&self.nsd.gpu, work_bytes(), "a picture's work")?;
        let (w, h) = working_size(pic.width, pic.height);
        let (matte, t) = self.matte(&pic.rgb().resize_lanczos(w, h), 0)?;
        let mut mask = matte.resize_lanczos(pic.width, pic.height);
        if post_process {
            mask = post_process_mask(&mask);
        }
        eprintln!("{ARCH}: {}x{} at {w}x{h} in {:.2} s (tower {:.2}, encoder {:.2}, text {:.2}, vae {:.2} + {:.2}, steps {})", pic.width, pic.height, t0.elapsed().as_secs_f64(), t.tower, t.encoder, t.text,
                  t.vae_in, t.vae_out, t.steps.iter().map(|s| format!("{s:.2}")).collect::<Vec<_>>().join(" "));
        Ok((with_alpha(pic, &mask), mask))
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} in Rust and SYCL: the transformer and the text encoder (Qwen3-VL-4B) in int8, the vision tower and FLUX.2's VAE, all on {}", self.nsd.gpu.name)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn working_sizes_are_the_pipelines() {
        // BriaFibo2ImageProcessor.get_image_size of the same shapes
        assert_eq!(working_size(1024, 1024), (1024, 1024));
        assert_eq!(working_size(300, 300), (1024, 1024));
        let (w, h) = working_size(3000, 2000);
        assert!(w % 16 == 0 && h % 16 == 0 && (w as f64 / h as f64 - 1.5).abs() < 0.01, "{w}x{h}");
    }

    #[test]
    fn a_picture_s_work_is_planned_at_what_was_measured() {
        // docs/ports/rmbg-3.0.md: 2.2 GiB beside the weights at the most
        let g = work_bytes() as f64 / GIB;
        assert!((1.9..2.2).contains(&g), "{g:.2} GiB");
    }

    #[test]
    fn levels_end_at_zero_and_fall() {
        let s = sigmas(4096);
        assert_eq!((s.len(), s[0], s[4]), (5, 1.0, 0.0));
        // mu 1.15 at 4,096 patches: e / (e + 1 / 0.75 - 1)
        let e = 1.15f64.exp();
        assert!((s[1] as f64 - e / (e + 1.0 / 3.0)).abs() < 1e-6);
        assert!(s.windows(2).all(|p| p[0] > p[1]));
    }

    #[test]
    fn the_encoders_copy_is_qwens_size() {
        assert_eq!(thumbnail(1024, 1024, 768), (768, 768));
        assert_eq!(thumbnail(1248, 832, 768), (768, 512));
        assert_eq!(thumbnail(640, 480, 768), (640, 480));
        assert_eq!(smart_resize(768, 512), (768, 512));
        assert_eq!(smart_resize(768, 580), (768, 576));
        let (w, h) = smart_resize(768, 30);
        assert!(w * h >= 65536 && w % 32 == 0 && h % 32 == 0);
    }

    #[test]
    fn grey_is_pillows() {
        let p = grey(&[1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0, -1.0], 3, 1);
        assert_eq!(p.data, [255, 0, 76]);
    }
}
