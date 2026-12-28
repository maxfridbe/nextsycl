mod stream;
use image::imageops::{resize, FilterType};
use nextsycl_video_sam31::Model;
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.get(2).is_some_and(|s| s == "--gate") {
        let [_, checkpoint, _, gpu, fixture, logits, lpath, generated, gpath] = args.as_slice()
        else {
            return Err(
                "expected CHECKPOINT --gate GPU FIXTURE --logits-out FILE --gen-out FILE".into(),
            );
        };
        if logits != "--logits-out" || generated != "--gen-out" || lpath == gpath {
            return Err("expected separate --logits-out and --gen-out files".into());
        }
        let spec = serde_json::from_slice(&std::fs::read(fixture)?)?;
        let model = Model::open(Path::new(checkpoint), gpu.parse()?)?;
        let (scores, mask) = model.gate(&spec)?;
        std::fs::write(lpath, scores)?;
        std::fs::write(gpath, mask)?;
        return Ok(());
    }
    if args
        .get(2)
        .is_some_and(|s| s == "--session" || s == "--video")
    {
        let path = args
            .get(3)
            .ok_or("expected CHECKPOINT --session INPUT or CHECKPOINT --video INPUT CONCEPT")?;
        let concept = if args[2] == "--video" {
            Some(args.get(4).ok_or("missing concept")?.as_str())
        } else {
            None
        };
        return Ok(stream::run(Path::new(&args[1]), Path::new(path), concept)?);
    }
    if args.len() < 5 {
        return Err(
            "usage: nextsycl-video-sam31 CHECKPOINT IMAGE MASK.png X,Y,+ [X,Y,- ...] | --text CONCEPT MERGES".into(),
        );
    }
    let rgb = image::open(&args[2])?.to_rgb8();
    let (w, h) = rgb.dimensions();
    if args[4] == "--text" {
        let concept = args.get(5).ok_or("expected --text CONCEPT MERGES")?;
        let merges = args.get(6).ok_or("missing merges.txt")?;
        let model = Model::open(Path::new(&args[1]), 0)?;
        let dump = args.get(7).map(Path::new);
        let det = model.detect(
            &resize(&rgb, 1008, 1008, FilterType::Triangle),
            Path::new(merges),
            concept,
            0.4,
            &mut |_| Ok(()),
            dump,
        )?;
        let mut union = image::GrayImage::new(w, h);
        for d in det {
            eprintln!("score {} box {:?}", d.score, d.bbox);
            let m = nextsycl_video_sam31::mask(
                nextsycl_video_sam31::Prediction {
                    logits: d.logits,
                    scores: vec![],
                    object: 1.,
                    index: 0,
                },
                w,
                h,
            );
            for (a, b) in union.iter_mut().zip(m.iter()) {
                *a |= *b;
            }
        }
        union.save(&args[3])?;
        return Ok(());
    }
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
