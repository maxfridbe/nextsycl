//! c3run MODEL_DIR GPUS JOB: the engine loaded from a model folder (transformer/cosmos3-nano-transformer-int8.safetensors,
//! vae/, sound_tokenizer/, text_tokenizer/tokenizer.json) on the GPUs named ("0", "0,1"), one job run (`{"kind":
//! "generate" | "check", ...}`, or @FILE) - the port's runner before the model is registered. NEXTSYCL_LIB names the
//! video kernel library.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use nextsycl_video::{JobCtl, LoadOptions};

fn main() {
    // the second card's process (NS_C3_SPLIT=process) is this program again
    nextsycl_video_cosmos3::worker::serve_if_worker();
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() != 3 {
        eprintln!("usage: c3run MODEL_DIR GPUS JOB_JSON|@FILE");
        std::process::exit(2);
    }
    let m = PathBuf::from(&a[0]);
    let spec_text = match a[2].strip_prefix('@') {
        Some(f) => std::fs::read_to_string(f).unwrap_or_else(|e| {
            eprintln!("{f}: {e}");
            std::process::exit(2)
        }),
        None => a[2].clone(),
    };
    let spec: serde_json::Value = serde_json::from_str(&spec_text).unwrap_or_else(|e| {
        eprintln!("the job: {e}");
        std::process::exit(2)
    });
    let mut files = std::collections::BTreeMap::new();
    files.insert("denoiser".to_string(), m.join("transformer/cosmos3-nano-transformer-int8.safetensors"));
    files.insert("vae".to_string(), m.join("vae/diffusion_pytorch_model.safetensors"));
    files.insert("audio-vae".to_string(), m.join("sound_tokenizer/diffusion_pytorch_model.safetensors"));
    files.insert("tokenizer".to_string(), m.join("text_tokenizer/tokenizer.json"));
    // NVIDIA's recommended negative prompt, when it is there
    let neg = m.join("assets/negative_prompt.json");
    if neg.exists() {
        files.insert("negative-prompt".to_string(), neg);
    }
    // the shards, when they are there (the generation pathway exact)
    files.insert("transformer-index".to_string(), m.join("transformer/diffusion_pytorch_model.safetensors.index.json"));
    let gpus: Vec<_> = a[1].split(',').filter(|s| !s.is_empty()).map(|g| {
        nextsycl_core::Gpu::open(g.parse().unwrap_or(0)).unwrap_or_else(|e| {
            eprintln!("{}", e.0);
            std::process::exit(1)
        })
    }).collect();
    let mut log = |s: String| eprintln!("{s}");
    let e = nextsycl_video_cosmos3::Cosmos3::load(&files, &gpus, &LoadOptions::default(), &mut log).unwrap_or_else(|e| {
        eprintln!("load: {}", e.0);
        std::process::exit(1)
    });
    let cancel = AtomicBool::new(false);
    let mut prog = |d: usize, t: usize| eprintln!("  step {d}/{t}");
    let mut ctl = JobCtl { log: &mut log, cancel: &cancel, progress: Some(&mut prog) };
    use nextsycl_video::VideoEngine;
    match e.run_job(&spec, &mut ctl) {
        Ok(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default()),
        Err(err) => {
            eprintln!("job: {}", err.0);
            std::process::exit(1)
        }
    }
}
