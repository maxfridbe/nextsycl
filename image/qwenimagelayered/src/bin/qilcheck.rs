//! qilcheck MODEL_DIR REF_DIR [GPU] [STAGE...]: the engine against the reference's dumps (check.rs). MODEL_DIR is the layout
//! the model card pulls (diffusion_models/, text_encoder/, vae/, processor/); NEXTSYCL_LIB names the image kernel library.

use std::path::PathBuf;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 {
        eprintln!("usage: qilcheck MODEL_DIR REF_DIR [GPU] [te|vae|dit|noise|bench|gen|caption ...]");
        std::process::exit(2);
    }
    let (m, r) = (PathBuf::from(&a[0]), PathBuf::from(&a[1]));
    let gpu_i: usize = a.get(2).and_then(|x| x.parse().ok()).unwrap_or(0);
    let stages: Vec<String> = a.iter().skip(3).cloned().collect();
    let mut files = std::collections::BTreeMap::new();
    files.insert("transformer".to_string(), std::env::var("QIL_GGUF").map(PathBuf::from).unwrap_or_else(|_| m.join("diffusion_models/qwen-image-layered-Q8_0.gguf")));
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
    if stages.iter().any(|x| x == "gen") {
        // a whole decomposition: QIL_PIC picture, QIL_CAPTION_FILE, QIL_LAYERS (4), QIL_STEPS (50), QIL_RES (640), QIL_SEED (7), QIL_OUT dir
        use nextsycl_image::ImageEngine;
        let env = |k: &str, d: &str| std::env::var(k).unwrap_or_else(|_| d.to_string());
        let pic = nextsycl_image::Picture::decode(&std::fs::read(env("QIL_PIC", "")).expect("QIL_PIC")).expect("decode");
        let req = nextsycl_image::LayersRequest {
            picture: pic,
            caption: Some(std::fs::read_to_string(env("QIL_CAPTION_FILE", "/nonexistent")).unwrap_or_default().trim().to_string()).filter(|c| !c.is_empty()),
            negative: None,
            layers: env("QIL_LAYERS", "4").parse().unwrap(),
            steps: Some(env("QIL_STEPS", "50").parse().unwrap()),
            cfg: None,
            resolution: Some(env("QIL_RES", "640").parse().unwrap()),
            seed: env("QIL_SEED", "7").parse().unwrap(),
            cfg_normalize: None,
            use_en_prompt: true,
            extra: Default::default(),
        };
        let out = e.decompose(&req, &mut |st| {
            eprintln!("step {}/{} {:.1} s", st.at, st.of, st.seconds);
            Ok(())
        });
        match out {
            Ok(o) => {
                let d = std::path::PathBuf::from(env("QIL_OUT", "/w/gen"));
                std::fs::create_dir_all(&d).unwrap();
                for (i, l) in o.layers.iter().enumerate() {
                    l.write_png(&d.join(format!("layer-{i}.png")), &[]).unwrap();
                }
                eprintln!("{} layers {}x{} in {:.1} s", o.layers.len(), o.width, o.height, o.seconds);
            }
            Err(e) => {
                eprintln!("gen: {}", e.0);
                std::process::exit(1);
            }
        }
        return;
    }
    if stages.iter().any(|x| x == "caption") {
        // the automatic caption against ref.py's caption dumps in REF_DIR; QIL_CAPTION_MAX tokens (512: the whole caption),
        // QIL_CAPTION_LANG en|cn; QIL_CAPTION_EXACT=1 reads the prompt in float32 a row at a time; QIL_CAPTION_CACHE=1 then asks the engine twice for the caption of the same picture (the
        // second from the cache)
        let max_new = std::env::var("QIL_CAPTION_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        let en = std::env::var("QIL_CAPTION_LANG").map_or(true, |v| v != "cn");
        let exact = std::env::var("QIL_CAPTION_EXACT").is_ok_and(|v| v == "1");
        match nextsycl_image_qwenimagelayered::check::caption(&e, &r, en, max_new, exact, &mut log) {
            Ok(w) => println!("worst relative error {w:.3e}"),
            Err(e) => {
                eprintln!("caption: {}", e.0);
                std::process::exit(1);
            }
        }
        if std::env::var("QIL_CAPTION_CACHE").is_ok() {
            let pic = nextsycl_image::Picture::decode(&std::fs::read(r.join("caption_input.png")).expect("caption_input.png")).expect("decode");
            for i in 0..2 {
                let t = std::time::Instant::now();
                match e.caption(&pic, 640, en) {
                    Ok((text, cached)) => eprintln!("caption call {}: {:.1} s, cached {cached}: {text}", i + 1, t.elapsed().as_secs_f64()),
                    Err(e) => eprintln!("caption call {}: {}", i + 1, e.0),
                }
            }
        }
        return;
    }
    match nextsycl_image_qwenimagelayered::check::run(&e, &r, &stages, &mut log) {
        Ok(w) => println!("worst relative error {w:.3e}"),
        Err(e) => {
            eprintln!("check: {}", e.0);
            std::process::exit(1);
        }
    }
}
