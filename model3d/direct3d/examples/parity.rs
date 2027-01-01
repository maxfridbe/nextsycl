//! Run on a free card only. See reference/direct3d/README.md.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    nextsycl_core::use_kind("model3d");
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--selftest"] {
        nextsycl_model3d_direct3d::selftest(&nextsycl_core::Gpu::open(0)?)?;
        println!("Direct3D SYCL self-test passed");
        return Ok(());
    }
    if args.len() == 2 {
        nextsycl_model3d_direct3d::compare_dino(
            &nextsycl_core::Gpu::open(0)?,
            args[0].as_ref(),
            args[1].as_ref(),
        )?;
        return Ok(());
    }
    if args.len() != 4 {
        return Err("expected WEIGHTS DUMP_DIR RESOLUTION shape|texture".into());
    }
    nextsycl_model3d_direct3d::compare(
        &nextsycl_core::Gpu::open(0)?,
        args[0].as_ref(),
        args[1].as_ref(),
        args[2].parse()?,
        args[3] == "texture",
    )?;
    Ok(())
}
