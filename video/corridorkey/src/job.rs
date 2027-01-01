//! Inline video jobs keep all file paths on the caller's side.
use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{ImageBuffer, Luma, Rgb};
use nextsycl_core::Gpu;
use nextsycl_video::{
    Clip, Defaults, JobCtl, LoadOptions, ModelFiles, Progress, Sampler, Schedule, VideoEngine,
    VideoKind, VideoRequest,
};
use serde_json::{json, Value};
use std::{
    io::Cursor,
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

const ARCH: &str = "corridorkey";
pub fn kind() -> VideoKind {
    VideoKind {
        archs: &[ARCH],
        name: "CorridorKey 2.0 video keying",
        roles: &["graph", "weights"],
        load,
        options: &[],
    }
}
struct Keyer {
    model: Model,
    seconds: f64,
}

fn load(
    files: &ModelFiles,
    gpus: &[Arc<Gpu>],
    opts: &LoadOptions,
    log: &mut dyn FnMut(String),
) -> Result<Box<dyn VideoEngine>> {
    let [gpu] = gpus else {
        return Err(Error("CorridorKey needs one device".into()));
    };
    if !opts.merge_loras.is_empty() {
        return Err(Error("CorridorKey does not support LoRAs".into()));
    }
    let path = |key: &str| {
        files
            .get(key)
            .ok_or_else(|| Error(format!("Missing CorridorKey {key}")))
    };
    let start = Instant::now();
    let model = Model::open(gpu, path("graph")?, path("weights")?)?;
    let g = &model.graph;
    log(format!(
        "CorridorKey 2.0 FP32, {} frames, {}x{}",
        g.frames, g.width, g.height
    ));
    Ok(Box::new(Keyer {
        model,
        seconds: start.elapsed().as_secs_f64(),
    }))
}
fn unpack(data: &Value, g: &graph::Graph) -> Result<RgbImage> {
    let encoded = data
        .as_str()
        .filter(|s| s.len() <= 16 * 1024 * 1024)
        .ok_or_else(|| Error("Expected a base64 PNG".into()))?;
    let bytes = STANDARD.decode(encoded).map_err(err)?;
    let mut r = image::ImageReader::with_format(Cursor::new(bytes), image::ImageFormat::Png);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(g.width as u32);
    limits.max_image_height = Some(g.height as u32);
    limits.max_alloc = Some(64 << 20);
    r.limits(limits);
    Ok(r.decode().map_err(err)?.to_rgb8())
}
fn png(im: impl Into<image::DynamicImage>) -> Result<String> {
    let mut data = Cursor::new(Vec::new());
    im.into()
        .write_to(&mut data, image::ImageFormat::Png)
        .map_err(err)?;
    Ok(STANDARD.encode(data.into_inner()))
}
fn render(g: &graph::Graph, y: &Prediction, index: usize, (w, h): (u32, u32)) -> Result<Value> {
    let (left, top) = ((g.width - w as usize) / 2, (g.height - h as usize) / 2);
    let plane = g.width * g.height;
    let offset = |x: u32, row: u32| (top + row as usize) * g.width + left + x as usize;
    let u16_sample = |v: f32| (v.clamp(0., 1.) * 65535.).round() as u16;
    let matte = ImageBuffer::from_fn(w, h, |x, row| {
        Luma([u16_sample(y.alpha[index * plane + offset(x, row)])])
    });
    let fg = ImageBuffer::from_fn(w, h, |x, row| {
        Rgb(std::array::from_fn(|c| {
            u16_sample(decode(y.fg[(index * 3 + c) * plane + offset(x, row)]))
        }))
    });
    Ok(json!({"alpha_png":png(matte)?,"foreground_png":png(fg)?}))
}
impl VideoEngine for Keyer {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn jobs(&self) -> &'static [&'static str] {
        &["key"]
    }
    fn load_seconds(&self) -> f64 {
        self.seconds
    }
    fn defaults(&self) -> Defaults {
        let g = &self.model.graph;
        Defaults {
            width: g.width as u32,
            height: g.height as u32,
            seconds: g.frames as f32 / 24.,
            fps: 24.,
            steps: 1,
            cfg: 1.,
            sampler: Sampler::Euler,
            schedule: Schedule::Shift,
            shift: 1.,
            upscale: 1.,
        }
    }
    fn generate(
        &self,
        _: &VideoRequest,
        _: &mut dyn FnMut(Progress),
        _: &dyn Fn() -> bool,
    ) -> Result<Clip> {
        Err(Error("Use a CorridorKey key job with source frames".into()))
    }
    fn run_job(&self, spec: &Value, ctl: &mut JobCtl) -> Result<Value> {
        let g = &self.model.graph;
        if spec["kind"] != "key" {
            return Err(Error("Expected a key job".into()));
        }
        let frames = spec["frames"]
            .as_array()
            .filter(|a| !a.is_empty() && a.len() <= 256 && a.len() * g.width * g.height <= 16777216)
            .ok_or_else(|| {
                Error("Expected 1..256 frames, up to 16 Mi padded pixels total".into())
            })?;
        let mut state = vec![0.; (g.width * g.height / 4096 + 1) * 384];
        let mut result = Vec::new();
        let mut size = None;
        for chunk in frames.chunks(g.frames) {
            if ctl.cancel.load(Ordering::Relaxed) {
                return Err(Error("CorridorKey cancelled".into()));
            }
            let images = chunk
                .iter()
                .map(|v| unpack(v, g))
                .collect::<Result<Vec<_>>>()?;
            let dims = *size.get_or_insert(images[0].dimensions());
            if images.iter().any(|x| x.dimensions() != dims) {
                return Err(Error("Frame dimensions changed".into()));
            }
            let y = self.model.window(&images, &state, ctl.cancel)?;
            for i in 0..images.len() {
                result.push(render(g, &y, i, dims)?);
            }
            state = y.state;
            if let Some(progress) = &mut ctl.progress {
                progress(result.len(), frames.len());
            }
        }
        Ok(json!({"frames":result}))
    }
}
