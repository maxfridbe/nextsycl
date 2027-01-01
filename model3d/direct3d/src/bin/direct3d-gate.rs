//! The gate's two output paths are local to this process.
use std::{error::Error, fs, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [file, card, a, conditioned, b, empty] = args.as_slice() else {
        return Err("expected CHECKPOINT GPU --logits-out CONDITIONED --gen-out EMPTY".into());
    };
    if a != "--logits-out" || b != "--gen-out" || conditioned == empty {
        return Err("provide distinct --logits-out and --gen-out paths".into());
    }
    nextsycl_core::use_kind("model3d");
    let gpu = nextsycl_core::Gpu::open(card.to_str().ok_or("invalid GPU")?.parse()?)?;
    let [first, second] = nextsycl_model3d_direct3d::bench::benchmark(&gpu, Path::new(file))?;
    for (pass, path) in [(&first, conditioned), (&second, empty)] {
        let bytes: Vec<u8> = pass.output.iter().flat_map(|x| x.to_le_bytes()).collect();
        fs::write(path, bytes)?;
    }
    // The shared parser uses tok/s for both fields. Each unit is a voxel patch.
    eprintln!(
        "[prompt conditioned ({:.2} tok/s) zero context ({:.2} tok/s)]",
        first.patches_per_second, second.patches_per_second
    );
    Ok(())
}
