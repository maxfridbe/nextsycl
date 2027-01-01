//! Local PNG sequence client for the registered video engine.
use base64::{engine::general_purpose::STANDARD, Engine};
use nextsycl_video::{JobCtl, LoadOptions, ModelFiles};
use std::{fs, path::PathBuf, sync::atomic::AtomicBool};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [bundle, out, first, rest @ ..] = args.as_slice() else {
        return Err("usage: corridorkey BUNDLE NEW_OUT FRAME.png ...".into());
    };
    if out.exists() {
        return Err("Choose a new output directory".into());
    }
    if rest.len() >= 256 {
        return Err("Too many frames".into());
    }
    let frames = std::iter::once(first)
        .chain(rest)
        .map(|p| fs::read(p).map(|raw| STANDARD.encode(raw)))
        .collect::<std::io::Result<Vec<_>>>()?;
    let files = ModelFiles::from([
        ("graph".into(), bundle.join("graph.json")),
        ("weights".into(), bundle.join("weights.bin")),
    ]);
    nextsycl_core::use_kind("video");
    let gpu = nextsycl_core::Gpu::open(0)?;
    eprintln!("Device {}", gpu.name);
    let k = nextsycl_video_corridorkey::kind();
    let model = (k.load)(&files, &[gpu], &LoadOptions::default(), &mut |line| {
        eprintln!("{line}")
    })?;
    let result = model.run_job(
        &serde_json::json!({"kind":"key","frames":frames}),
        &mut JobCtl {
            log: &mut |line| eprintln!("{line}"),
            cancel: &AtomicBool::new(false),
            progress: Some(&mut |i, n| eprintln!("{i}/{n}")),
        },
    )?;
    fs::create_dir(out)?;
    for (i, frame) in result["frames"]
        .as_array()
        .ok_or("missing frames")?
        .iter()
        .enumerate()
    {
        for key in ["alpha", "foreground"] {
            let bytes =
                STANDARD.decode(frame[format!("{key}_png")].as_str().ok_or("missing PNG")?)?;
            fs::write(out.join(format!("{key}-{i:04}.png")), bytes)?;
        }
    }
    Ok(())
}
