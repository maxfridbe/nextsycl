use image::imageops::{resize, FilterType};
use nextsycl_video_sam31::Model;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 5 {
        return Err(
            "usage: nextsycl-video-sam31 CHECKPOINT IMAGE MASK.png X,Y,+ [X,Y,- ...]".into(),
        );
    }
    let rgb = image::open(&args[2])?.to_rgb8();
    let (w, h) = rgb.dimensions();
    let mut points = Vec::new();
    for arg in &args[4..] {
        let parts: Vec<_> = arg.split(',').collect();
        let [x, y, label] = parts.as_slice() else {
            return Err("expected X,Y,+ or X,Y,-".into());
        };
        let fg = match *label {
            "+" => true,
            "-" => false,
            _ => return Err("expected + or -".into()),
        };
        points.push((
            x.parse::<f32>()? * 1008. / w as f32,
            y.parse::<f32>()? * 1008. / h as f32,
            fg,
        ));
    }
    let model = Model::open(Path::new(&args[1]), 0)?;

    let frame = model.encode(&resize(&rgb, 1008, 1008, FilterType::Triangle), None)?;
    let result = frame.predict(&points, None)?;
    eprintln!(
        "scores {:?}, object {}, selected {}",
        result.scores, result.object, result.index
    );
    nextsycl_video_sam31::mask(result, w, h).save(&args[3])?;
    Ok(())
}
