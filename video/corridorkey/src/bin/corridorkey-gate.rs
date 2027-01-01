//! Local gate driver. Only this executable takes output paths. Job specs stay inline.
use base64::{engine::general_purpose::STANDARD, Engine};
use nextsycl_video::{JobCtl, LoadOptions, ModelFiles};
use serde_json::{json, Value};
use std::{fs, io::Write, path::Path, sync::atomic::AtomicBool, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [dir, gpu, l, alpha, g, fg] = args.as_slice() else {
        return Err("expected BUNDLE GPU --logits-out ALPHA --gen-out FOREGROUND".into());
    };
    if l != "--logits-out" || g != "--gen-out" || alpha == fg {
        return Err("expected separate --logits-out and --gen-out paths".into());
    }
    let root = Path::new(dir);
    let files = ModelFiles::from([
        ("graph".into(), root.join("graph.json")),
        ("weights".into(), root.join("weights.bin")),
    ]);
    nextsycl_core::use_kind("video");
    let gpu = nextsycl_core::Gpu::open(gpu.parse()?)?;
    let engine = (nextsycl_video_corridorkey::kind().load)(
        &files,
        &[gpu],
        &LoadOptions::default(),
        &mut |s| eprintln!("{s}"),
    )?;
    let defaults = engine.defaults();
    if (defaults.width, defaults.height, defaults.seconds) != (128, 128, 2. / 24.) {
        return Err("use the 128x128 two-frame green conversion fixture".into());
    }
    let a = STANDARD.encode(fs::read(root.join("0000.png"))?);
    let b = STANDARD.encode(fs::read(root.join("0001.png"))?);
    let single = json!({"kind":"key", "frames":[a,b]});
    let multi = json!({"kind":"key", "frames":[a,b,a,b,a,b]});
    let run = |spec: &Value| {
        engine.run_job(
            spec,
            &mut JobCtl {
                log: &mut |_| {},
                cancel: &AtomicBool::new(false),
                progress: None,
            },
        )
    };
    // Warm up JIT and oneMKL, then measure enough windows to cover several seconds.
    run(&multi)?;
    const REPEATS: usize = 24;
    let timed = |spec: &Value| -> nextsycl_core::Result<_> {
        let start = Instant::now();
        let mut result = run(spec)?;
        for _ in 1..REPEATS {
            result = run(spec)?;
        }
        let rate = REPEATS as f64 * spec["frames"].as_array().unwrap().len() as f64
            / start.elapsed().as_secs_f64();
        Ok((rate, result))
    };
    let (pp, first) = timed(&single)?;
    let (tg, more) = timed(&multi)?;
    // The gate parses two tok/s fields. Both rates here are frames per second.
    eprintln!("[prompt two frames ({pp:.4} tok/s) six frames ({tg:.4} tok/s)]");
    for (key, path, channels) in [("alpha_png", alpha, 1), ("foreground_png", fg, 3)] {
        let mut file = fs::File::create(path)?;
        for (result, count) in [(&first, 2), (&more, 6)] {
            let frames = result["frames"].as_array().ok_or("missing frames")?;
            if frames.len() != count {
                return Err("wrong frame count".into());
            }
            for frame in frames {
                let bytes = STANDARD.decode(frame[key].as_str().ok_or("missing output")?)?;
                let im = image::load_from_memory(&bytes)?;
                if im.width() != 128
                    || im.height() != 128
                    || im.color().channel_count() != channels
                    || im.color().bits_per_pixel() != 16 * u16::from(channels)
                {
                    return Err("unexpected PNG format".into());
                }
                file.write_all(im.as_bytes())?;
            }
        }
    }
    Ok(())
}
