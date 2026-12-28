//! Segmentation, bidirectional tracking and editable sessions through the video job contract.
use super::*;
use base64::{engine::general_purpose::STANDARD, Engine};
use image::{ImageBuffer, Luma};
use nextsycl_video::{
    Clip, Defaults, JobCtl, LoadOptions, ModelFiles, Progress, Sampler, Schedule, VideoEngine,
    VideoKind, VideoRequest,
};
use serde_json::{json, Value};
use std::{io::Cursor, time::Instant};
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
        name: "SAM 3.1 segmentation and tracking",
        roles: &["checkpoint", "merges"],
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
    merges: Option<std::path::PathBuf>,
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
    log("SAM 3.1 tensors validated".into());
    Ok(Box::new(Interactive {
        model,
        merges: files.get("merges").cloned(),
        seconds: start.elapsed().as_secs_f64(),
    }))
}
// Inline data keeps the job independent of server-side paths and output permissions.
pub(super) type Point = (f32, f32, bool);
fn points(pts: &Value, rgb: &image::RgbImage) -> Result<Vec<Point>> {
    let pts = pts
        .as_array()
        .filter(|a| (1..=256).contains(&a.len()))
        .ok_or_else(|| Error("expected 1..256 points".into()))?;
    let mut points = Vec::new();
    for p in pts {
        points.push(serde_json::from_value::<(f32, f32, bool)>(p.clone()).map_err(err)?);
    }
    for (x, y, _) in &mut points {
        *x = *x * 1008. / rgb.width() as f32;
        *y = *y * 1008. / rgb.height() as f32;
    }
    validate(&points)?;
    Ok(points)
}
pub(super) struct Selection {
    pub points: Vec<Point>,
    pub bbox: Option<[f32; 4]>,
}
pub(super) fn selection(spec: &Value, rgb: &image::RgbImage) -> Result<Selection> {
    let (w, h) = rgb.dimensions();
    let bbox = if let Some(value) = spec.get("box_xyxy") {
        let [x, y, r, b]: [f32; 4] = serde_json::from_value(value.clone()).map_err(err)?;
        if !(0. <= x && x < r && r <= w as f32 && 0. <= y && y < b && b <= h as f32) {
            return Err(Error("invalid box_xyxy".into()));
        }
        let (sx, sy) = (1008. / w as f32, 1008. / h as f32);
        Some([x * sx, y * sy, r * sx, b * sy])
    } else {
        None
    };
    let points = if spec.is_array() {
        points(spec, rgb)?
    } else if bbox.is_some() && spec.get("points").is_none() {
        vec![]
    } else {
        points(&spec["points"], rgb)?
    };
    Ok(Selection { points, bbox })
}
pub(super) fn image(data: &Value) -> Result<image::RgbImage> {
    let data = data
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
    Ok(rgb)
}
impl Model {
    /// tooling/gate.sh uses the selected FP32 logits and final mask as its exact check.
    /// Only the standalone client writes these bytes. Job inputs never name output paths.
    pub fn gate(&self, spec: &Value) -> Result<(Vec<u8>, Vec<u8>)> {
        use image::imageops::{resize, FilterType};
        let rgb = image(&spec["png"])?;
        let clicks = points(&spec["points"], &rgb)?;
        let input = resize(&rgb, 1008, 1008, FilterType::Triangle);
        // Warm both stages before timing. Synchronize the queue at the stage boundary.
        self.encode(&input, None)?.predict(&clicks, None)?;
        self.gpu.sync()?;
        let start = Instant::now();
        let frame = self.encode(&input, None)?;
        self.gpu.sync()?;
        let encode = start.elapsed().as_secs_f64();

        // Amortize timer noise over independent prompts on the same feature pyramid.
        const RUNS: usize = 32;
        let start = Instant::now();
        let pred = frame.predict(&clicks, None)?;
        for _ in 1..RUNS {
            frame.predict(&clicks, None)?;
        }
        self.gpu.sync()?;
        let decode = start.elapsed().as_secs_f64();
        if !pred.object.is_finite() || pred.logits.iter().any(|v| !v.is_finite()) {
            return Err(Error("non-finite gate prediction".into()));
        }
        let pixels = pred.logits.len();
        let logits = pred.logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mask = mask(pred, rgb.width(), rgb.height()).into_raw();
        if !mask.contains(&255) || !mask.contains(&0) {
            return Err(Error(
                "gate fixture needs both foreground and background".into(),
            ));
        }
        // The gate reads two rates spelled tok/s, as for HunyuanVideo.
        eprintln!(
            "[prompt 5184 image patches in {encode:.4} s ({:.1} tok/s)]",
            5184. / encode
        );
        eprintln!("[prompt {RUNS} masks of {pixels} pixels in {decode:.4} s ({:.1} tok/s)] (thousands of mask pixels/s)", (RUNS * pixels) as f64 / 1000. / decode);
        Ok((logits, mask))
    }
}

fn png(mask: &image::GrayImage) -> Result<String> {
    let mut buf = Cursor::new(Vec::new());
    mask.write_to(&mut buf, image::ImageFormat::Png)
        .map_err(err)?;
    Ok(STANDARD.encode(buf.into_inner()))
}
pub(super) fn output(objects: association::Objects, w: u32, h: u32) -> Result<Value> {
    let mut union = image::GrayImage::new(w, h);
    let mut instances = vec![];
    let mut sorted = objects.into_iter().collect::<Vec<_>>();
    sorted.sort_by(|a, b| b.1.score.total_cmp(&a.1.score));
    for (id, d) in sorted {
        let mut m = mask(
            Prediction {
                logits: d.logits,
                object: 1.,
                scores: vec![],
                index: 0,
            },
            w,
            h,
        );
        for (a, b) in union.iter_mut().zip(m.iter_mut()) {
            *b &= !*a;
            *a |= *b;
        }
        let [x, y, r, b] = d.bbox;
        let mut bounds = [w, h, 0, 0];
        for (u, v, pixel) in m.enumerate_pixels() {
            if pixel[0] != 0 {
                bounds = [
                    bounds[0].min(u),
                    bounds[1].min(v),
                    bounds[2].max(u + 1),
                    bounds[3].max(v + 1),
                ];
            }
        }
        if bounds[2] == 0 {
            continue;
        }
        let [l, t, rgt, bot] = bounds;
        let normalized = [
            l as f32 / w as f32,
            t as f32 / h as f32,
            (rgt - l) as f32 / w as f32,
            (bot - t) as f32 / h as f32,
        ];
        instances.push(json!({"id":id,"score":d.score,"box_xywh":normalized,"box_xyxy":[x*w as f32,y*h as f32,r*w as f32,b*h as f32],"mask_png":png(&m)?}));
    }
    instances.sort_by_key(|v| v["id"].as_u64());
    Ok(json!({"width":w,"height":h,"mask_png":png(&union)?,"instances":instances}))
}
impl VideoEngine for Interactive {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn jobs(&self) -> &'static [&'static str] {
        &["segment", "track", "session"]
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
        Err(Error(
            "SAM 3.1 accepts segment, track and session jobs".into(),
        ))
    }
    fn run_job(&self, spec: &Value, ctl: &mut JobCtl) -> Result<Value> {
        let mut session = Session::inline(spec)?;
        let mut frames = vec![];
        let mut emit = |v| {
            frames.push(v);
            Ok(())
        };
        let merges = self.merges.as_deref();
        match spec["kind"].as_str() {
            Some("segment") => session.apply(&self.model, merges, spec, ctl),
            Some("track") => {
                session.apply(&self.model, merges, spec, ctl)?;
                session.propagate(&self.model, spec, ctl, &mut emit)?;
                frames.sort_by_key(|f| f["frame_index"].as_u64());
                Ok(json!({"frames":frames}))
            }
            Some("session") => {
                let actions = spec["actions"]
                    .as_array()
                    .ok_or_else(|| Error("expected session actions".into()))?;
                for a in actions {
                    session.request(&self.model, merges, a, ctl, &mut emit)?;
                }
                Ok(json!({"outputs":frames}))
            }
            _ => Err(Error("expected segment, track or session".into())),
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn input(spec: &Value) -> Result<(image::RgbImage, Vec<Point>)> {
        let rgb = image(&spec["png"])?;
        let pts = points(&spec["points"], &rgb)?;
        Ok((rgb, pts))
    }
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
#[test]
fn masks_do_not_share_foreground() {
    let m = |score| Detection::from_mask(vec![1.; 288 * 288], score);
    let result = output([(2, m(0.6)), (9, m(0.9))].into(), 20, 10).unwrap();
    assert_eq!(result["instances"].as_array().unwrap().len(), 1);
    assert_eq!(result["instances"][0]["id"], 9);
    assert_eq!(result["instances"][0]["mask_png"], result["mask_png"]);
}
