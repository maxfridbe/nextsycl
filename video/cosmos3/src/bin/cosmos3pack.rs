//! cosmos3pack INDEX.json OUT.safetensors: the packed transformer (pack.rs), where the program itself is not built
//! (the box the shards were downloaded to); `nextsycl video cosmos3-pack` is the same.

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() != 2 {
        eprintln!("usage: cosmos3pack TRANSFORMER/diffusion_pytorch_model.safetensors.index.json OUT.safetensors");
        std::process::exit(2);
    }
    if let Err(e) = nextsycl_video_cosmos3::pack::pack(std::path::Path::new(&a[0]), std::path::Path::new(&a[1]), &mut |l| eprintln!("{l}")) {
        eprintln!("cosmos3pack: {e}");
        std::process::exit(1);
    }
}
