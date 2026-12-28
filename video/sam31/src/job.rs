//! One interactive frame through the existing video job contract.
use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{
    imageops::{resize, FilterType},
    ImageBuffer, Luma,
};
use nextsycl_video::{
    Clip, Defaults, JobCtl, LoadOptions, ModelFiles, Progress, Sampler, Schedule, VideoEngine,
    VideoKind, VideoRequest,
};
use serde_json::{json, Value};
use std::{io::Cursor, sync::atomic::Ordering, time::Instant};
pub fn mask(result: Prediction, w: u32, h: u32) -> image::GrayImage {
    let logits = ImageBuffer::<Luma<f32>, _>::from_raw(288, 288, result.logits).unwrap();
    image::GrayImage::from_fn(w, h, |x, y| {
        let axis = |i: u32, n: u32| {
            let v = ((i as f32 + 0.5) * 288. / n as f32 - 0.5).clamp(0., 287.);
            (v as u32, (v as u32 + 1).min(287), v.fract())
        };
        let (l, r, a) = axis(x, w);
        let (u, d, b) = axis(y, h);
        let row = |j| logits[(l, j)][0] * (1. - a) + logits[(r, j)][0] * a;
        Luma([
            if result.object > 0. && row(u) * (1. - b) + row(d) * b > 0. {
                255
            } else {
                0
            },
        ])
    })
}
const ARCH: &str = "sam31";
pub fn kind() -> VideoKind {
    VideoKind {
        archs: &[ARCH],
        name: "SAM 3.1 interactive frame (segment job)",
        roles: &["checkpoint"],
        load,
        options: &[],
    }
}
/// A small broadcast on the actual video queue. No model required.
pub fn selftest(gpu: &Arc<Gpu>) -> Result<Vec<f32>> {
    let api = ffi::load()?;
    let x = B::from_f32(gpu, &[1., 2., 3., 4.])?;
    let y = B::f32(gpu, 4)?;
    // SAFETY: both inputs and the output have four elements on this GPU.
    check(unsafe { (api.add)(gpu.raw(), x.fp(), x.fp(), y.fp(), 4, 4, 0) })?;
    let v = y.to_f32()?;
    if v != [2., 4., 6., 8.] {
        return Err(Error(format!("sam31 add returned {v:?}")));
    }
    Ok(v)
}
struct Interactive {
    model: Model,
    seconds: f64,
}
fn load(
    files: &ModelFiles,
    gpus: &[Arc<Gpu>],
    options: &LoadOptions,
    log: &mut dyn FnMut(String),
) -> Result<Box<dyn VideoEngine>> {
    let start = Instant::now();
    let [gpu] = gpus else {
        return Err(Error("sam31 requires one GPU".into()));
    };
    if !options.merge_loras.is_empty() {
        return Err(Error("sam31 does not support LoRAs".into()));
    }
    let w = Pth::open(
        files
            .get("checkpoint")
            .ok_or_else(|| Error("missing sam31 checkpoint".into()))?,
    )
    .map_err(err)?;
    weights::validate_file(&w)?;
    selftest(gpu)?;
    let model = Model {
        gpu: gpu.clone(),
        api: ffi::load()?,
        w,
    };
    log("SAM 3.1 interactive tensors validated".into());
    Ok(Box::new(Interactive {
        model,
        seconds: start.elapsed().as_secs_f64(),
    }))
}
// Inline data keeps the job independent of server-side paths and output permissions.
type Point = (f32, f32, bool);
fn input(spec: &Value) -> Result<(image::RgbImage, Vec<Point>)> {
    if spec["kind"] != "segment" {
        return Err(Error("expected a segment job".into()));
    }
    let pts = spec["points"]
        .as_array()
        .filter(|a| (1..=256).contains(&a.len()))
        .ok_or_else(|| Error("expected 1..256 points".into()))?;
    let mut points = Vec::new();
    for p in pts {
        points.push(serde_json::from_value::<(f32, f32, bool)>(p.clone()).map_err(err)?);
    }
    let data = spec["png"]
        .as_str()
        .filter(|s| s.len() <= 24 * 1024 * 1024)
        .ok_or_else(|| Error("expected base64 PNG (24 MiB encoded limit)".into()))?;
    let raw = STANDARD.decode(data).map_err(err)?;
    let mut reader = image::ImageReader::with_format(Cursor::new(raw), image::ImageFormat::Png);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(192 * 1024 * 1024);
    reader.limits(limits);
    let rgb = reader.decode().map_err(err)?.to_rgb8();
    for (x, y, _) in &mut points {
        *x = *x * 1008. / rgb.width() as f32;
        *y = *y * 1008. / rgb.height() as f32;
    }
    validate(&points)?;
    Ok((rgb, points))
}
impl VideoEngine for Interactive {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn jobs(&self) -> &'static [&'static str] {
        &["segment"]
    }
    fn load_seconds(&self) -> f64 {
        self.seconds
    }
    fn defaults(&self) -> Defaults {
        Defaults {
            width: 1008,
            height: 1008,
            seconds: 1.,
            fps: 1.,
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
        Err(Error("SAM 3.1 accepts a segment job only".into()))
    }
    fn run_job(&self, spec: &Value, ctl: &mut JobCtl) -> Result<Value> {
        let mut step = |i| {
            if ctl.cancel.load(Ordering::Relaxed) {
                return Err(Error("cancelled".into()));
            }
            if let Some(progress) = &mut ctl.progress {
                progress(i, 34)
            }
            Ok(())
        };
        let (rgb, points) = input(spec)?;
        let (w, h) = rgb.dimensions();
        let frame = self.model.encode_with(
            &resize(&rgb, 1008, 1008, FilterType::Triangle),
            None,
            &mut step,
        )?;
        step(33)?;
        let prediction = frame.predict(&points, None)?;
        let mut buf = Cursor::new(Vec::new());
        mask(prediction, w, h)
            .write_to(&mut buf, image::ImageFormat::Png)
            .map_err(err)?;
        step(34)?;
        Ok(json!({"width":w,"height":h,"mask_png":STANDARD.encode(buf.into_inner())}))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn job_coordinates() {
        let mut data = Cursor::new(Vec::new());
        image::RgbImage::new(40, 20)
            .write_to(&mut data, image::ImageFormat::Png)
            .unwrap();
        let mut spec = json!({"kind":"segment","png":STANDARD.encode(data.into_inner()),"points":[[20,10,true],[0,0,false]]});
        assert_eq!(
            input(&spec).unwrap().1,
            [(504., 504., true), (0., 0., false)]
        );
        spec["points"] = json!([[40, 10, true]]);
        assert!(input(&spec).is_err());
        spec["points"] = json!([[0, 0, 1]]);
        assert!(input(&spec).is_err());
    }
}
