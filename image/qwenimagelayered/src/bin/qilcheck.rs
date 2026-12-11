//! qilcheck MODEL_DIR REF_DIR [GPU] [STAGE...]: the engine against the reference's dumps (check.rs). MODEL_DIR is the layout
//! the model card pulls (diffusion_models/, text_encoder/, vae/, processor/); NEXTSYCL_LIB names the image kernel library.

use std::path::PathBuf;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 {
        eprintln!("usage: qilcheck MODEL_DIR REF_DIR [GPU] [te|vae|dit|noise ...]");
        std::process::exit(2);
    }
    let (m, r) = (PathBuf::from(&a[0]), PathBuf::from(&a[1]));
    let gpu_i: usize = a.get(2).and_then(|x| x.parse().ok()).unwrap_or(0);
    let stages: Vec<String> = a.iter().skip(3).cloned().collect();
    let mut files = std::collections::BTreeMap::new();
    files.insert("transformer".to_string(), m.join("diffusion_models/qwen-image-layered-Q8_0.gguf"));
    files.insert("text-encoder".to_string(), m.join("text_encoder/model-00001-of-00004.safetensors"));
    files.insert("vae".to_string(), m.join("vae/diffusion_pytorch_model.safetensors"));
    files.insert("tokenizer".to_string(), m.join("processor/tokenizer.json"));
    let gpu = match nextsycl_core::Gpu::open(gpu_i) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("{}", e.0);
            std::process::exit(1);
        }
    };
    let mut log = |s: String| eprintln!("{s}");
    let e = match nextsycl_image_qwenimagelayered::QwenImageLayered::load(&files, &gpu, &Default::default(), &mut log) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("load: {}", e.0);
            std::process::exit(1);
        }
    };
    match nextsycl_image_qwenimagelayered::check::run(&e, &r, &stages, &mut log) {
        Ok(w) => println!("worst relative error {w:.3e}"),
        Err(e) => {
            eprintln!("check: {}", e.0);
            std::process::exit(1);
        }
    }
}
