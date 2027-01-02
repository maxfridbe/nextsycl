//! `nextsycl image ...`: the image commands. `gen --local` runs the engine in this process (inside the image; the
//! server path comes with `image serve`); `check` compares an engine's stages with a reference's dumps.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nextsycl_image::{ImageRequest, LoraUse, ModelFiles, Sampler, Schedule};
use nextsycl_models::{config::Config, registry as models};
use serde_json::Value;

pub(crate) const USAGE: &str = "nextsycl image edit \"<instructions>\" --image PICTURE [--image REFERENCE]... [gen's options]
nextsycl image gen \"<prompt>\" [--model ID] [--size WxH | --aspect W:H] [--steps N] [--seed N] [--n N] [--sampler S]
                   [--schedule S] [--lora NAME[:SCALE]]... [--request-lora NAME[:SCALE]]... [--set NAME=VALUE]... [--out FILE|DIR] [--rgba] [--local] [--gpu N]
                   (--lora: merged into the weights at load; --request-lora: beside them for this request, engines that take it)
nextsycl image serve [MODEL] [--port 8086] [--host 127.0.0.1] [--gpu N] [--lora NAME[:SCALE]]... [--set NAME=VALUE]...
                     [--wfe] [--out DIR] [--cors ORIGIN]
nextsycl image start [serve's options] [--slot N]   (in the background; slot N: another server beside the first) | ps | logs [-f] | stop  [--slot N]
nextsycl image ocr PICTURE|PDF... [--one-pass] [--no-columns] [--model ID|FILE.gguf] [--prompt TEXT] [--no-tiles] [--no-figures] [--max N] [--temp T] [--out FILE] [--gpu N] [--dump-views DIR]
nextsycl image describe PICTURE [--target FAMILY|IMAGE_MODEL] [--detail short|medium|long] [--words N] [--negative] [--language L]
                        [--instructions TEXT] [--max-pixels N] [--temperature T] [--seed N] [--model ID | --native DESCRIBER_ID] [--server HOST:PORT] [--json]
                   (the prompt that would draw PICTURE, by a chat model that reads pictures: the box's switcher, NS_SWITCH_PORT,
                    or a `nextsycl llm serve` at --server; families: natural qwen-image z-image h3 hunyuanimage moss-image ming-image tags;
                    --native: an image model's text encoder as the describer, served by `nextsycl image serve DESCRIBER_ID` at --server)
nextsycl image check <dump dir> [--model ID|FILE.gguf] [--stages te,dit,steps,vae (p-h3-image: + venc)] [--lora NAME[:SCALE]]... [--tokens N] [--gpu N]
                   (seedvr2: --stages resize,enc,dit,dec,colorfix --variant seedvr2-3b|seedvr2-7b --frames PNG_DIR;
                    flashvsr: reference/flashvsr/ref.py's dumps, every stage)
nextsycl image upscale PICTURE [--model real-esrgan|waifu2x | --dir NCNN_DIR] [--variant V] [--scale N] [--noise N] [--tile N] [--out FILE] [--gpu N]
nextsycl image upscale-check PICTURE REFERENCE.png [upscale's options]   (against realesrgan- / waifu2x-ncnn-vulkan's output: PSNR, worst pixel)
nextsycl image vectorize PICTURE [--model starvector-1b-im2svg | --dir CHECKPOINT_DIR] [--max-length N] [--beams N] [--greedy] [--top-p P] [--seed S] [--out FILE.svg] [--gpu N]
nextsycl image vectorize PICTURE --check REFERENCE_DIR [--stages pixels,encoder,prefill,logits,greedy] [--dir ...]   (against reference/starvector/ref.py's dumps)
nextsycl image vectorize PICTURE --model unlimited-svg | --svg-dir RELEASE_DIR [--temp T] [--max-tokens N] [--seed S] [--stream] [--bench] [--out FILE.svg] [--png FILE.png] [--gpu N]
                   (Unlimited-SVG; --check REFERENCE_DIR: against reference/unlimitedsvg/ref.py's dumps; --bench: runs to the length, tg at 1K/5K/10K/20K)
nextsycl image remove-background PICTURE... [--model birefnet|isnet-general-use|rmbg-3.0 | --file MODEL_FILE] [--post-process] [--out FILE.png|DIR] [--mask FILE.png] [--runs N] [--gpu N]
                   (several pictures, or --out a directory: DIR/<picture>-cutout.png and <picture>-mask.png; --runs: each N times, clocked; the most memory the card held)
nextsycl image layers PICTURE [--model qwen-image-layered-q8|qwen-image-layered-q4km] [--layers N] [--steps N] [--cfg X] [--resolution 640|1024] [--seed N]
                   [--caption TEXT] [--negative TEXT] [--no-cfg-normalize] [--zh] [--out DIR] [--gpu N]
                   (a picture taken apart into RGBA layers, Qwen-Image-Layered: DIR/layer-<i>.png and DIR/caption.txt, default DIR ./layers; the
                    step is on stderr; without --caption the model writes one (--zh: in Chinese); send a layer back in to split it further)
nextsycl image depth PICTURE [--model ID | --file MODEL.safetensors] [--out DEPTH.png] [--gpu N]   (the picture's relative depth, 8-bit grey)
nextsycl image depth --check REFERENCE_DIR [--model ID | --file ...] [--gpu N]   (against reference/depthanything/ref.py's dumps)
nextsycl image remove-background --check REFERENCE_DIR [--model ... | --file ...] [--gpu N]   (against reference/rembg/ref.py's dumps; rmbg-3.0: reference/rmbg3/ref.py's)
nextsycl image engines | selftest [--gpu N]";

/// The image engines this program has (image/<arch>)
pub fn engines() -> Vec<nextsycl_image::ImageKind> {
    vec![nextsycl_image_qwenimage21::kind(), nextsycl_image_qwenimagelayered::kind(), nextsycl_image_unlimitedocr::kind(), nextsycl_image_unlimitedocr::svg_kind(), nextsycl_image_paddleocrvl::kind(), nextsycl_image_olmocr2::kind(), nextsycl_image_hunyuanimage21::kind(),
         nextsycl_image_upscale::kind(), nextsycl_image_starvector::kind(), nextsycl_image_mingimage::kind(), nextsycl_image_mossimage::kind(), nextsycl_image_seedvr2::kind(),
         nextsycl_image_flashvsr::kind(), nextsycl_image_rembg::kind(), nextsycl_image_rmbg3::kind(), nextsycl_image_depthanything::kind(), nextsycl_image_ph3image::kind(), nextsycl_image_h3image::kind(), nextsycl_image_zimage::kind(), nextsycl_image_ideogram::kind(), nextsycl_image_janus::kind(), nextsycl_image_jeveration::kind(),
         nextsycl_image_vldescribe::kind(), nextsycl_image_example::kind()]
}

/// `--gpu 0` or `--gpu 0,1` (an engine that splits over two cards takes the second too); `--gpus A,B` wins (what the
/// front door starts a model whose one copy spans its cards with: `--gpu A --gpus A,B`)
fn gpus(args: &[String]) -> Result<Vec<std::sync::Arc<nextsycl_core::Gpu>>, String> {
    let list = opt(args, "--gpus").or_else(|| opt(args, "--gpu")).unwrap_or("0");
    let mut v = Vec::new();
    for i in list.split(',').filter(|x| !x.trim().is_empty()) {
        let i: usize = i.trim().parse().map_err(|_| format!("--gpu {list}: card numbers, comma separated"))?;
        v.push(nextsycl_core::Gpu::open(i).map_err(|e| e.0)?);
    }
    if v.is_empty() {
        v.push(nextsycl_core::Gpu::open(0).map_err(|e| e.0)?);
    }
    Ok(v)
}

fn opt<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// The registered image model `id`, or the first one: (entry, files by role). A GGUF file named instead of an id is
/// read as it is: its architecture, and an OCR decoder's projector (mmproj-*.gguf) found beside it
fn model(cfg: &Config, id: Option<&str>) -> Result<(Value, ModelFiles), String> {
    if let Some(p) = id.map(Path::new).filter(|p| p.is_file()) {
        let g = nextsycl_gguf::Gguf::open(p).map_err(|e| e.0)?;
        let mut files = ModelFiles::new();
        files.insert("model".into(), p.to_path_buf());
        if let Some(mm) = std::fs::read_dir(p.parent().unwrap_or(Path::new("."))).map_err(|e| e.to_string())?.flatten().map(|e| e.path())
            .find(|q| q != p && q.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("mmproj") && n.ends_with(".gguf"))) {
            files.insert("mmproj".into(), mm);
        }
        // a tokenizer.json beside it (PaddleOCR-VL reads the original one)
        let tj = p.with_file_name("tokenizer.json");
        if tj.is_file() {
            files.insert("tokenizer".into(), tj);
        }
        let m = serde_json::json!({"id": p.file_stem().and_then(|s| s.to_str()).unwrap_or("model"), "arch": g.architecture(), "kind": "image"});
        return Ok((m, files));
    }
    let all = models::all(cfg)?;
    let m = match id {
        Some(id) => all.into_iter().find(|m| m["id"] == id).ok_or_else(|| format!("no model {id} (nextsycl models search --kind image)"))?,
        None => all.into_iter().find(|m| models::kind_of(m) == "image").ok_or("no image model (nextsycl models pull qwen-image-2.1-q8)")?,
    };
    if models::kind_of(&m) != "image" {
        return Err(format!("{} is a {} model, not an image one", m["id"].as_str().unwrap_or("?"), models::kind_of(&m)));
    }
    // not while its files move to another drive (nextsycl models move)
    crate::drives::not_moving(cfg, m["id"].as_str().unwrap_or(""))?;
    let files: ModelFiles = m["files"].as_object().into_iter().flatten().filter_map(|(r, p)| Some((r.clone(), PathBuf::from(p.as_str()?)))).collect();
    Ok((m, files))
}

/// The load options: every `--lora` and the settings of the model's registry entry and of those LoRAs' entries (a
/// few-step LoRA brings its sigma preset), then `--set NAME=VALUE`s
fn options(cfg: &Config, m: &Value, args: &[String]) -> Result<nextsycl_image::LoadOptions, String> {
    let merge_loras = loras(cfg, args)?;
    let all = models::all(cfg)?;
    let mut settings = std::collections::BTreeMap::new();
    let mut take = |e: &Value| {
        for (k, v) in e["env"].as_object().into_iter().flatten() {
            if let Some(v) = v.as_str() {
                settings.insert(k.clone(), v.to_string());
            }
        }
    };
    take(m);
    for l in &merge_loras {
        if let Some(e) = all.iter().find(|e| e["id"] == l.name.as_str()) {
            take(e);
        }
    }
    for (i, a) in args.iter().enumerate() {
        if a == "--set" {
            let (k, v) = args.get(i + 1).and_then(|x| x.split_once('=')).ok_or("--set NAME=VALUE")?;
            settings.insert(k.to_string(), v.to_string());
        }
    }
    // the --opt-NAMEs the engine takes at load, by the variables they name (an unknown one: its options listed)
    let arch = m["arch"].as_str().unwrap_or("");
    let ks = engines();
    let k = nextsycl_image::kind_for(&ks, arch)?;
    for (var, v) in super::opt_env(k.options, nextsycl_core::At::Load, k.name)? {
        settings.insert(var, v);
    }
    // the silo variant's settings (every GPU of the process matching it): below all of the above (CONTRIBUTING rule 6)
    for line in nextsycl_core::variant_settings_into(k.archs, &[], k.options, &mut settings).map_err(|e| e.0)? {
        eprintln!("{line}");
    }
    Ok(nextsycl_image::LoadOptions { merge_loras, settings })
}

/// Every `--lora NAME[:SCALE]`: a registered LoRA's id or a file
fn loras(cfg: &Config, args: &[String]) -> Result<Vec<LoraUse>, String> {
    loras_by(cfg, args, "--lora")
}

/// Every `FLAG NAME[:SCALE]` (--lora: merged at load; --request-lora: the request's own, beside the weights)
fn loras_by(cfg: &Config, args: &[String], flag: &str) -> Result<Vec<LoraUse>, String> {
    let all = models::all(cfg)?;
    let find = |n: &str| -> Option<PathBuf> {
        all.iter()
            .find(|m| m["id"] == n && models::kind_of(m) == "lora")
            .and_then(|m| m["file"].as_str().map(PathBuf::from))
            .or_else(|| Path::new(n).is_file().then(|| PathBuf::from(n)))
    };
    args.iter().enumerate().filter(|(_, a)| *a == flag).map(|(i, _)| {
        let v = args.get(i + 1).ok_or_else(|| format!("{flag} NAME[:SCALE]"))?;
        LoraUse::parse(v, &find)
    }).collect()
}

fn load(cfg: &Config, args: &[String]) -> Result<(Value, Box<dyn nextsycl_image::ImageEngine>), String> {
    nextsycl_core::use_kind("image");
    let (m, files) = model(cfg, opt(args, "--model"))?;
    let arch = m["arch"].as_str().unwrap_or("");
    let ks = engines();
    let k = nextsycl_image::kind_for(&ks, arch)?;
    let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
    let gpu = nextsycl_core::Gpu::open(i).map_err(|e| e.0)?;
    let mut log = |s: String| eprintln!("{s}");
    let o = options(cfg, &m, args)?;
    let e = (k.load)(&files, &[gpu], &o, &mut log).map_err(|e| e.0)?;
    Ok((m, e))
}

/// `--size WxH`, or `--aspect W:H` at about the default's area (sides multiples of 16)
fn size(args: &[String], d: (u32, u32)) -> Result<(u32, u32), String> {
    if let Some(s) = opt(args, "--size") {
        let (w, h) = s.split_once('x').ok_or("--size WxH")?;
        return Ok((w.parse().map_err(|_| "--size WxH")?, h.parse().map_err(|_| "--size WxH")?));
    }
    if let Some(a) = opt(args, "--aspect") {
        let (w, h) = a.split_once(':').ok_or("--aspect W:H")?;
        let (w, h): (f64, f64) = (w.parse().map_err(|_| "--aspect W:H")?, h.parse().map_err(|_| "--aspect W:H")?);
        let area = d.0 as f64 * d.1 as f64;
        let hh = (area * h / w).sqrt();
        let r = |x: f64| ((x / 16.0).round() as u32 * 16).max(16);
        return Ok((r(hh * w / h), r(hh)));
    }
    Ok(d)
}

fn gen(cfg: &Config, args: &[String]) -> Result<(), String> {
    gen_or_edit(cfg, args, false)
}

/// `nextsycl image describe PICTURE`: the prompt that would draw it (glue/serve's describe, as image.describe runs it),
/// from the chat server at --server (default the box's switcher, which swaps --model in)
fn describe_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    use nextsycl_serve::describe::{describe, Ask, Family};
    let pic = args.first().filter(|a| !a.starts_with("--")).ok_or(USAGE)?;
    let bytes = std::fs::read(pic).map_err(|e| format!("{pic}: {e}"))?;
    let target = opt(args, "--target").unwrap_or("");
    let family = Family::named(target).ok_or_else(|| format!("--target {target}: a family (natural, qwen-image, z-image, h3, hunyuanimage, moss-image, ming-image, tags) or an image model's id"))?;
    let num = |k: &str| -> Result<Value, String> {
        opt(args, k).map_or(Ok(Value::Null), |v| v.parse::<f64>().map(|x| if x.fract() == 0.0 { serde_json::json!(x as i64) } else { serde_json::json!(x) }).map_err(|_| format!("{k} {v}: a number")))
    };
    let body = serde_json::json!({
        "detail": opt(args, "--detail"), "max_words": num("--words")?, "include_negative": args.iter().any(|a| a == "--negative"),
        "language": opt(args, "--language"), "instructions": opt(args, "--instructions"), "max_pixels": num("--max-pixels")?,
        "temperature": num("--temperature")?, "seed": num("--seed")?, "max_tokens": num("--max-tokens")?,
    });
    let ask = Ask::from_body(&body, family, Family::alias(target).is_none().then(|| target.to_string())).map_err(|e| e.to_string())?;
    let server = opt(args, "--server").map(str::to_string)
        .unwrap_or_else(|| format!("127.0.0.1:{}", cfg.get("NS_SWITCH_PORT").unwrap_or_else(|| "8001".into())));
    let model = opt(args, "--model").unwrap_or("qwen3.8-27b-q4-describe");
    let never = || false;
    // --native ID: an image model's text encoder as the describer, served by `nextsycl image serve ID` at --server
    let r = match opt(args, "--native") {
        Some(id) => nextsycl_serve::describe::describe_native(&nextsycl_serve::http::Target::Tcp(server), id, id, &ask, &bytes),
        None => describe(&nextsycl_serve::http::Target::Tcp(server), model, &ask, &bytes, &never),
    }.map_err(|(st, m)| format!("{st}: {m}"))?;
    if args.iter().any(|a| a == "--json") {
        println!("{}", serde_json::to_string_pretty(&r).unwrap_or_default());
        return Ok(());
    }
    println!("{}", r["prompt"].as_str().unwrap_or(""));
    if let Some(n) = r["negative_prompt"].as_str() {
        println!("negative: {n}");
    }
    let t = &r["timings"];
    eprintln!("[{} -> {}: {} prompt tokens ({} reused), pp {} tok/s; {} written, tg {} tok/s; {:.2} s in all; size {}]", r["target"], r["model"],
              r["tokens"]["prompt"], r["tokens"]["reused"], t["pp_tok_s"], r["tokens"]["generated"], t["tg_tok_s"], t["seconds"].as_f64().unwrap_or(0.0),
              r["suggested_size"]["size"].as_str().unwrap_or(""));
    Ok(())
}

/// `nextsycl image ocr PICTURE...`: the pages read here (an OCR model), the text streamed to stdout (and --out)
fn ocr(cfg: &Config, args: &[String]) -> Result<(), String> {
    let mut pages: Vec<nextsycl_image::Picture> = Vec::new();
    for p in args.iter().take_while(|a| !a.starts_with("--")) {
        let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
        if nextsycl_image::Picture::is_pdf(&b) {
            // a PDF: its pages at 150 dpi
            pages.extend(nextsycl_image::Picture::from_pdf(&b, 150.0, 64).map_err(|e| format!("{p}: {e}"))?.0);
        } else {
            pages.push(nextsycl_image::Picture::decode(&b).map_err(|e| format!("{p}: {e}"))?);
        }
    }
    if pages.is_empty() {
        return Err(USAGE.into());
    }
    // the views as the model sees them, written as float32 planes (a check of the preprocessing) - no model needed
    if let Some(dir) = opt(args, "--dump-views") {
        let seen = nextsycl_image_unlimitedocr::prep::see(&pages, !args.iter().any(|a| a == "--no-tiles"));
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let put = |name: String, v: &[f32]| std::fs::write(Path::new(dir).join(name), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        for (i, t) in seen.tiles.iter().enumerate() {
            put(format!("tile-{i}.f32"), &t.planes).map_err(|e| e.to_string())?;
        }
        for (i, g) in seen.globals.iter().enumerate() {
            put(format!("global-{i}.f32"), &g.planes).map_err(|e| e.to_string())?;
        }
        println!("grid {}x{}: {} tiles, {} global views", seen.grid.0, seen.grid.1, seen.tiles.len(), seen.globals.len());
        return Ok(());
    }
    let (_, e) = load(cfg, args)?;
    if !e.reads() {
        return Err(format!("{} makes pictures; an OCR model reads them (--model)", e.arch()));
    }
    let req = nextsycl_image::OcrRequest {
        pages,
        prompt: opt(args, "--prompt").unwrap_or("").to_string(),
        tiles: Some(!args.iter().any(|a| a == "--no-tiles")),
        figures: Some(!args.iter().any(|a| a == "--no-figures")),
        each_page: Some(!args.iter().any(|a| a == "--one-pass")),
        columns: Some(!args.iter().any(|a| a == "--no-columns")),
        max_tokens: opt(args, "--max").and_then(|v| v.parse().ok()).unwrap_or(0),
        temperature: opt(args, "--temp").and_then(|v| v.parse().ok()).unwrap_or(0.0),
        ngram: opt(args, "--ngram").and_then(|v| v.parse().ok()),
        ..Default::default()
    };
    use std::io::Write;
    let mut streamed = String::new();
    let out = e.ocr(&req, &mut |t| {
        streamed.push_str(t);
        print!("{t}");
        let _ = std::io::stdout().flush();
    }).map_err(|e| e.0)?;
    println!();
    // the pictures inside the page are read after it: the whole reading again, with them in
    if out.text != streamed {
        println!("--- with the text inside its pictures ---\n{}", out.text);
    }
    eprintln!("[{} prompt tokens in {:.2} s ({:.0} tok/s); {} written in {:.2} s ({:.1} tok/s)]", out.prompt_tokens, out.prompt_seconds,
              out.prompt_tokens as f64 / out.prompt_seconds.max(1e-9), out.tokens, out.seconds, out.tokens as f64 / out.seconds.max(1e-9));
    if let Some(f) = opt(args, "--out") {
        std::fs::write(f, &out.text).map_err(|e| format!("{f}: {e}"))?;
    }
    Ok(())
}

/// `nextsycl image edit "<instructions>" --image P [--image R]...`: the first picture changed as described, the others
/// as references ("put the hat from picture 2 on the fox")
fn edit(cfg: &Config, args: &[String]) -> Result<(), String> {
    gen_or_edit(cfg, args, true)
}

fn gen_or_edit(cfg: &Config, args: &[String], editing: bool) -> Result<(), String> {
    let prompt = args.first().filter(|p| !p.starts_with("--")).ok_or(USAGE)?.clone();
    let pics: Vec<nextsycl_image::Picture> = args.iter().enumerate().filter(|(_, a)| *a == "--image")
        .map(|(i, _)| args.get(i + 1).ok_or("--image PICTURE".to_string()).and_then(|p| nextsycl_image::Picture::read_png(Path::new(p))))
        .collect::<Result<_, _>>()?;
    if editing && pics.is_empty() {
        return Err("image edit: --image PICTURE (a PNG)".into());
    }
    // the server path comes with `image serve`; until then every generation runs here
    let (m, e) = load(cfg, args)?;
    let d = e.defaults();
    // an edit's size: its picture's aspect unless one is given
    let given = opt(args, "--size").is_some() || opt(args, "--aspect").is_some();
    let (width, height) = size(args, (d.width, d.height))?;
    let seed: u64 = opt(args, "--seed").map(|s| s.parse().map_err(|_| "--seed N")).transpose()?.unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_nanos() as u64 % 100_000).unwrap_or(0)
    });
    // the engine's own options for this request (`--opt-NAME VALUE`), checked against what it declares
    let opts = nextsycl_core::options::given(args);
    let mut extra = nextsycl_image::Given::new();
    if !opts.is_empty() {
        nextsycl_core::options::resolve(&opts, e.options(), nextsycl_core::At::Request, m["id"].as_str().unwrap_or("image"))?;
        extra = nextsycl_core::options::by_name(&opts, e.options());
    }
    let req = ImageRequest {
        extra,
        prompt: prompt.clone(),
        width: (!editing || given).then_some(width),
        height: (!editing || given).then_some(height),
        steps: opt(args, "--steps").map(|s| s.parse().map_err(|_| "--steps N")).transpose()?,
        seed,
        n: opt(args, "--n").map(|s| s.parse().map_err(|_| "--n N")).transpose()?.unwrap_or(1),
        sampler: opt(args, "--sampler").map(|s| Sampler::parse(s).ok_or(format!("--sampler: {s}?"))).transpose()?,
        schedule: opt(args, "--schedule").map(|s| Schedule::parse(s).ok_or(format!("--schedule: {s}?"))).transpose()?,
        rgba: args.iter().any(|a| a == "--rgba"),
        negative: opt(args, "--negative").map(str::to_string),
        cfg: opt(args, "--cfg").map(|s| s.parse().map_err(|_| "--cfg X")).transpose()?,
        edit: editing.then(|| nextsycl_image::Edit { image: pics[0].clone(), refs: pics[1..].to_vec(), mask: None, strength: 1.0, condition: true }),
        loras: loras_by(cfg, args, "--request-lora")?,
        ..Default::default()
    };
    let t0 = std::time::Instant::now();
    let mut last = 0f64;
    let pics = e.generate(&req, &mut |s| {
        if s.at > 0 {
            let per = (s.seconds - last).max(0.0);
            last = s.seconds;
            eprint!("\rpicture {}  step {}/{}  {:.2} s/step  {:.0} s   ", s.picture + 1, s.at, s.of, per, s.seconds);
        } else {
            last = s.seconds;
            eprintln!("prompt encoded in {:.1} s", s.seconds);
        }
        Ok(())
    }).map_err(|e| e.0)?;
    eprintln!();
    let id = m["id"].as_str().unwrap_or("image");
    let out = opt(args, "--out").map(PathBuf::from);
    let mut saved = Vec::new();
    for (i, p) in pics.iter().enumerate() {
        let name = format!("{id}-{seed}-{}.png", i + 1);
        let path = match &out {
            Some(o) if o.is_dir() => o.join(name),
            Some(o) if pics.len() == 1 => o.clone(),
            Some(o) => o.with_file_name(format!("{}-{}.png", o.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), i + 1)),
            None => PathBuf::from(name),
        };
        let lora_list: Vec<String> = loras(cfg, args)?.iter().map(|l| format!("{}:{}", l.name, l.scale)).collect();
        let meta = [("prompt", prompt.clone()), ("model", id.to_string()), ("seed", (seed + i as u64).to_string()),
                    ("size", format!("{}x{}", p.width, p.height)), ("steps", req.steps.unwrap_or(d.steps).to_string()),
                    ("edit", if editing { format!("{} picture(s)", pics.len()) } else { String::new() }),
                    ("loras", lora_list.join(","))];
        p.write_png(&path, &meta)?;
        saved.push(path.display().to_string());
    }
    let (pw, ph) = pics_size(&saved);
    println!("saved {}  ({pw}x{ph}, {:.1} s, settings in the PNG)", saved.join(", "), t0.elapsed().as_secs_f64());
    Ok(())
}

/// The first saved picture's size
fn pics_size(saved: &[String]) -> (u32, u32) {
    saved.first().and_then(|p| nextsycl_image::Picture::read_png(Path::new(p)).ok()).map_or((0, 0), |p| (p.width, p.height))
}

/// An ncnn bundle's files by role, as the upscalers' cards name them: a Real-ESRGAN `models/` directory
/// (`realesrgan-x4plus.param` ...) or waifu2x's directory of `models-*/` (`models-cunet/noise1_scale2.0x_model.param` ...)
fn ncnn_files(dir: &Path) -> Result<ModelFiles, String> {
    let mut files = ModelFiles::new();
    let mut add = |sub: Option<&str>, d: &Path| -> Result<(), String> {
        for e in std::fs::read_dir(d).map_err(|e| format!("{}: {e}", d.display()))?.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with(".param") || name.ends_with(".bin") {
                files.insert(sub.map(|s| format!("{s}/{name}")).unwrap_or(name), p);
            }
        }
        Ok(())
    };
    add(None, dir)?;
    for e in std::fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        if e.path().is_dir() && (n.starts_with("models-") || n == "models") {
            if n == "models" {
                add(None, &e.path())?;
            } else {
                add(Some(&n), &e.path())?;
            }
        }
    }
    if files.is_empty() {
        return Err(format!("{}: no .param / .bin files (a realesrgan models/ directory, or waifu2x's with models-*/)", dir.display()));
    }
    Ok(files)
}

/// `image upscale` and `image upscale-check`: the engine in this process
fn upscale_cmd(cfg: &Config, args: &[String], check: bool) -> Result<(), String> {
    let pos: Vec<&String> = {
        let mut v = Vec::new();
        let mut it = args.iter();
        while let Some(a) = it.next() {
            if a.starts_with("--") {
                it.next();
            } else {
                v.push(a);
            }
        }
        v
    };
    let input = pos.first().ok_or(USAGE)?;
    nextsycl_core::use_kind("image");
    let files = match opt(args, "--dir") {
        Some(d) => ncnn_files(Path::new(d))?,
        None => model(cfg, Some(opt(args, "--model").unwrap_or("real-esrgan")))?.1,
    };
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let t0 = std::time::Instant::now();
    let e = nextsycl_image_upscale::Upscaler::load(&files, &gs, &mut log).map_err(|e| e.0)?;
    eprintln!("loaded in {:.2} s", t0.elapsed().as_secs_f64());
    let pic = nextsycl_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    let req = nextsycl_image::UpscaleRequest {
        picture: pic,
        variant: opt(args, "--variant").map(str::to_string),
        scale: opt(args, "--scale").and_then(|v| v.parse().ok()),
        noise: opt(args, "--noise").and_then(|v| v.parse().ok()),
        tile: opt(args, "--tile").and_then(|v| v.parse().ok()),
        seed: None,
        extra: Default::default(),
    };
    use nextsycl_image::ImageEngine;
    let runs: usize = opt(args, "--runs").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let mut out = None;
    for r in 0..runs {
        let (p, info) = e.upscale(&req, &mut |_| Ok(())).map_err(|e| e.0)?;
        // (memory: nvidia-smi's per-process figure; the card's free memory moves with every other program on it)
        eprintln!("run {}: {} {}x{} -> {}x{} ({}x{}, {} tiles of {}) in {:.3} s on {}",
                  r + 1, info.variant, req.picture.width, req.picture.height, p.width, p.height, info.scale,
                  info.noise.map(|n| format!(" denoise {n}")).unwrap_or_default(), info.tiles, info.tile, info.seconds, gs[0].name);
        out = Some(p);
    }
    let p = out.unwrap();
    if let Some(o) = opt(args, "--out") {
        p.write_png(Path::new(o), &[]).map_err(|e| format!("{o}: {e}"))?;
        eprintln!("saved {o}");
    }
    if check {
        let r = pos.get(1).ok_or("upscale-check PICTURE REFERENCE.png")?;
        let want = nextsycl_image::Picture::decode(&std::fs::read(r).map_err(|e| format!("{r}: {e}"))?)?;
        if (want.width, want.height) != (p.width, p.height) {
            return Err(format!("the reference is {}x{}, ours {}x{}", want.width, want.height, p.width, p.height));
        }
        let c = p.channels.min(want.channels) as usize;
        let (pc, wc) = (p.channels as usize, want.channels as usize);
        let (mut se, mut worst, mut same, mut near) = (0f64, 0i32, 0usize, 0usize);
        let n = (p.width * p.height) as usize;
        for i in 0..n {
            for ch in 0..c {
                let d = p.data[i * pc + ch] as i32 - want.data[i * wc + ch] as i32;
                se += (d * d) as f64;
                worst = worst.max(d.abs());
                same += (d == 0) as usize;
                near += (d.abs() <= 2) as usize;
            }
        }
        let mse = se / (n * c) as f64;
        let psnr = if mse == 0.0 { f64::INFINITY } else { 10.0 * (255.0f64 * 255.0 / mse).log10() };
        println!("against {r}: PSNR {psnr:.2} dB, worst {worst}/255, {:.2}% values equal, {:.2}% within 2", 100.0 * same as f64 / (n * c) as f64,
                 100.0 * near as f64 / (n * c) as f64);
    }
    Ok(())
}

/// `image vectorize` with Unlimited-SVG: a picture redrawn as SVG in this process (`--check DIR`: its stages against
/// reference/unlimitedsvg/ref.py's dumps; `--bench`: the end of sentence never taken, tg at 1K / 5K / 10K / 20K written)
fn svg_cmd(input: &str, files: &ModelFiles, args: &[String]) -> Result<(), String> {
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = nextsycl_image_unlimitedocr::UnlimitedOcr::load_svg(files, &gs[0], std::env::var("NS_USVG_WEIGHTS").is_ok_and(|v| v.trim() == "q8") || opt(args, "--opt-weights") == Some("q8"), &mut log).map_err(|e| e.0)?;
    let pic = nextsycl_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    if let Some(d) = opt(args, "--check") {
        let worst = nextsycl_image_unlimitedocr::check::run_svg(&e, Path::new(d), &pic, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    let req = nextsycl_image::VectorizeRequest {
        picture: pic,
        max_length: opt(args, "--max-length").and_then(|v| v.parse().ok()).unwrap_or(0),
        max_tokens: opt(args, "--max-tokens").and_then(|v| v.parse().ok()).unwrap_or(0),
        temperature: opt(args, "--temp").and_then(|v| v.parse().ok()),
        seed: opt(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(0),
        ..Default::default()
    };
    let stream = args.iter().any(|a| a == "--stream");
    let mut bench = nextsycl_image_unlimitedocr::Bench::default();
    let want_bench = args.iter().any(|a| a == "--bench");
    if want_bench {
        // the picture seen alone (the tower and the embeddings), twice: the first run includes the kernels' first use
        for i in 0..2 {
            let t = std::time::Instant::now();
            let (x, ids) = e.svg_prompt(&req.picture).map_err(|e| e.0)?;
            e.nsd.wait().map_err(|e| e.0)?;
            eprintln!("bench: the picture seen ({} rows) in {:.3} s{}", ids.len(), t.elapsed().as_secs_f64(), if i == 0 { " (first)" } else { "" });
            drop(x);
        }
        // the tower's stages, the queue drained after each
        let view = nextsycl_image_unlimitedocr::prep::svg_view(&req.picture);
        let mut last = std::time::Instant::now();
        let mut stages: Vec<String> = Vec::new();
        let side = view.side as usize;
        let _ = e.vision.see(&e.nsd, &view.planes, 1, side, &mut |name, _| {
            e.nsd.wait()?;
            stages.push(format!("{name} {:.0} ms", last.elapsed().as_secs_f64() * 1000.0));
            last = std::time::Instant::now();
            Ok(())
        }).map_err(|e| e.0)?;
        eprintln!("bench: the tower's stages: {}", stages.join(", "));
    }
    let out = e.draw_timed(&req, &mut |piece| {
        if stream {
            eprint!("{piece}");
        }
        Ok(())
    }, want_bench.then_some(&mut bench)).map_err(|e| e.0)?;
    if stream {
        eprintln!();
    }
    eprintln!("pp {} tokens in {:.2} s (the picture seen and the prompt read: {:.0} tok/s); tg {} tokens in {:.2} s ({:.1} tok/s) on {}{}", out.prompt_tokens,
              out.prompt_seconds, out.prompt_tokens as f64 / out.prompt_seconds.max(1e-9), out.tokens, out.seconds, out.tokens as f64 / out.seconds.max(1e-9), gs[0].name,
              if out.truncated { ", stopped at the length (the SVG closed)" } else { ", ended by the model" });
    eprintln!("svg: {} bytes, closed {}, repaired {}, parses: {}", out.svg.len(), out.closed, out.repaired,
              nextsycl_image::svg::parse_error(&out.svg).map(|e| format!("no ({e})")).unwrap_or_else(|| "yes".into()));
    if want_bench {
        let marks: Vec<String> = [1000usize, 5000, 10000, 20000].iter()
            .filter_map(|&n| bench.tg_at(n, 256).map(|r| format!("tg@{}K {r:.1} tok/s", n / 1000))).collect();
        eprintln!("bench: {}", marks.join(", "));
    }
    if let Some(p) = opt(args, "--png") {
        let (png, w, h) = nextsycl_serve::svgrender::png(&out.svg, 1024)?;
        std::fs::write(p, png).map_err(|e| format!("{p}: {e}"))?;
        eprintln!("drawn {w}x{h}: {p}");
    }
    match opt(args, "--out") {
        Some(o) => {
            std::fs::write(o, &out.svg).map_err(|e| format!("{o}: {e}"))?;
            eprintln!("saved {o}");
        }
        None => println!("{}", out.svg),
    }
    Ok(())
}

/// `image vectorize`: StarVector in this process (`--check DIR`: its stages against the reference's dumps); Unlimited-SVG
/// for a model of that arch or `--svg-dir` (the release's directory)
fn vectorize_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let mut pos = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--greedy" || a == "--bench" || a == "--stream" {
            continue;
        }
        if a.starts_with("--") {
            it.next();
        } else {
            pos.push(a.clone());
        }
    }
    let input = pos.first().ok_or(USAGE)?;
    nextsycl_core::use_kind("image");
    let svg_files = match (opt(args, "--svg-dir"), opt(args, "--model")) {
        (Some(d), _) => Some(nextsycl_image_unlimitedocr::files_in_svg(Path::new(d)).map_err(|e| e.0)?),
        (None, Some(id)) if !Path::new(id).is_file() => {
            let (m, f) = model(cfg, Some(id))?;
            (m["arch"].as_str() == Some(nextsycl_image_unlimitedocr::ARCH_SVG)).then_some(f)
        }
        _ => None,
    };
    if let Some(files) = svg_files {
        return svg_cmd(input, &files, args);
    }
    let files = match opt(args, "--dir") {
        Some(d) => nextsycl_image_starvector::files_in(Path::new(d)).map_err(|e| e.0)?,
        None => model(cfg, Some(opt(args, "--model").unwrap_or("starvector-1b-im2svg")))?.1,
    };
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = nextsycl_image_starvector::StarVector::load(&files, &gs[0], &mut log).map_err(|e| e.0)?;
    if let Some(d) = opt(args, "--check") {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("pixels,encoder,prefill,logits,greedy").split(',').collect();
        let worst = nextsycl_image_starvector::check::run(&e, Path::new(d), Path::new(input), &stages, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    let pic = nextsycl_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    let greedy = args.iter().any(|a| a == "--greedy");
    let req = nextsycl_image::VectorizeRequest {
        picture: pic,
        max_length: opt(args, "--max-length").and_then(|v| v.parse().ok()).unwrap_or(0),
        beams: if greedy { Some(1) } else { opt(args, "--beams").and_then(|v| v.parse().ok()) },
        sample: if greedy { Some(false) } else { None },
        top_p: opt(args, "--top-p").and_then(|v| v.parse().ok()),
        seed: opt(args, "--seed").and_then(|v| v.parse().ok()).unwrap_or(0),
        ..Default::default()
    };
    use nextsycl_image::ImageEngine;
    let out = e.vectorize(&req, &mut |_| Ok(())).map_err(|e| e.0)?;
    eprintln!("{} tokens in {:.2} s after {:.2} s for the picture and prompt ({:.1} tokens/s){} on {}", out.tokens, out.seconds, out.prompt_seconds,
              out.tokens as f64 / out.seconds.max(1e-9), if out.truncated { ", stopped at the length limit (the SVG closed)" } else { ", ended by </svg>" }, gs[0].name);
    match opt(args, "--out") {
        Some(o) => {
            std::fs::write(o, &out.svg).map_err(|e| format!("{o}: {e}"))?;
            eprintln!("saved {o}");
        }
        None => println!("{}", out.svg),
    }
    Ok(())
}

/// `image remove-background`: a remover in this process (`--check DIR`: each picture's stages against the reference's
/// dumps); `--file` a model file without a registry entry (an .onnx is IS-Net's, else BiRefNet's safetensors)
fn remove_background_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let mut pos = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--post-process" {
            continue;
        }
        if a.starts_with("--") {
            it.next();
        } else {
            pos.push(a.clone());
        }
    }
    nextsycl_core::use_kind("image");
    let (arch, files) = match opt(args, "--file") {
        Some(f) => {
            let isnet = f.ends_with(".onnx");
            let role = if isnet { "isnet" } else { "remover" };
            let arch = if isnet { nextsycl_image_rembg::ARCH_ISNET } else { nextsycl_image_rembg::ARCH_BIREFNET };
            (arch.to_string(), ModelFiles::from([(role.to_string(), PathBuf::from(f))]))
        }
        None => {
            let (m, files) = model(cfg, Some(opt(args, "--model").unwrap_or("birefnet")))?;
            (m["arch"].as_str().unwrap_or("").to_string(), files)
        }
    };
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    if let (Some(d), nextsycl_image_rmbg3::ARCH) = (opt(args, "--check"), arch.as_str()) {
        let e = nextsycl_image_rmbg3::Rmbg3::load(&files, &gs, &mut log).map_err(|e| e.0)?;
        nextsycl_image_rmbg3::check::run(&e, Path::new(d), Path::new(opt(args, "--out").unwrap_or(".")), &mut log).map_err(|e| e.0)?;
        println!("every stage within its bound on {}", gs[0].name);
        return Ok(());
    }
    if let Some(d) = opt(args, "--check") {
        let rows = if arch == nextsycl_image_rembg::ARCH_ISNET {
            let f = files.get("isnet").ok_or("isnet: no file")?;
            let net = nextsycl_image_rembg::isnet::IsNet::load(&nextsycl_image_rembg::onnx::Model::open(f).map_err(|e| e.0)?, &gs[0]).map_err(|e| e.0)?;
            nextsycl_image_rembg::check::isnet(&net, Path::new(d), &mut log).map_err(|e| e.0)?
        } else {
            let f = files.get("remover").ok_or("birefnet: no remover file")?;
            let r = nextsycl_image_rembg::Remover::load(f, &gs[0]).map_err(|e| e.0)?;
            nextsycl_image_rembg::check::birefnet(&r, Path::new(d), &mut log).map_err(|e| e.0)?
        };
        let worst = rows.iter().map(|r| r.net.1).fold(0.0, f64::max);
        let mask = rows.iter().map(|r| r.mask.0).fold(1.0, f64::min);
        let pp = rows.iter().map(|r| r.pp.0).fold(1.0, f64::min);
        println!("{} pictures on {}: worst relative error of the prediction {worst:.2e}; masks at least {:.4}% equal (at most {} apart); post-processed at least {:.4}% equal",
                 rows.len(), gs[0].name, mask * 100.0, rows.iter().map(|r| r.mask.1).max().unwrap_or(0), pp * 100.0);
        return Ok(());
    }
    let first = pos.first().ok_or(USAGE)?;
    let post = args.iter().any(|a| a == "--post-process");
    let runs: usize = opt(args, "--runs").map_or(Ok(1), |v| v.parse()).map_err(|_| "--runs: a number")?;
    let out = opt(args, "--out").map(PathBuf::from);
    let dir = out.clone().filter(|o| pos.len() > 1 || o.is_dir()).or_else(|| (pos.len() > 1).then(|| PathBuf::from(".")));
    if dir.is_some() && opt(args, "--mask").is_some() {
        return Err("--mask names one picture's mask; into a directory each picture's mask is written beside its cut-out".into());
    }
    if let Some(d) = &dir {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let held = Held::watch(&gs[0]);
    let kinds = engines();
    let k = nextsycl_image::kind_for(&kinds, &arch)?;
    let t0 = std::time::Instant::now();
    let e = (k.load)(&files, &gs, &Default::default(), &mut log).map_err(|e| e.0)?;
    eprintln!("{arch}: loaded in {:.1} s; {}", t0.elapsed().as_secs_f64(), held.report());
    let stem = |p: &str| Path::new(p).file_stem().and_then(|s| s.to_str()).unwrap_or("picture").to_string();
    for input in &pos {
        let pic = nextsycl_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
        let (mut made, mut secs) = (None, Vec::new());
        for _ in 0..runs.max(1) {
            let t0 = std::time::Instant::now();
            made = Some(e.remove_background(&pic, post).map_err(|e| e.0)?);
            secs.push(format!("{:.3}", t0.elapsed().as_secs_f64()));
        }
        let (rgba, mask) = made.ok_or("no run")?;
        eprintln!("{input}: {}x{}: the background removed in {} s on {}", pic.width, pic.height, secs.join(" "), gs[0].name);
        let (cut, grey) = match &dir {
            Some(d) => (d.join(format!("{}-cutout.png", stem(input))), Some(d.join(format!("{}-mask.png", stem(input))))),
            None => (out.clone().unwrap_or_else(|| Path::new(first).with_file_name(format!("{}-cutout.png", stem(first)))), opt(args, "--mask").map(PathBuf::from)),
        };
        rgba.write_png(&cut, &[("model", arch.clone())])?;
        eprintln!("saved {}", cut.display());
        if let Some(m) = grey {
            mask.write_png(&m, &[("model", arch.clone())])?;
            eprintln!("saved {}", m.display());
        }
    }
    eprintln!("{}", held.report());
    Ok(())
}

/// The most memory a card held since `watch`, and the least the machine had left, looked at every 20 ms
struct Held {
    gpu: std::sync::Arc<nextsycl_core::Gpu>,
    /// free bytes at the start, and the least of the card's and of MemAvailable since
    start: u64,
    low: std::sync::Arc<[std::sync::atomic::AtomicU64; 2]>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Held {
    fn now(gpu: &nextsycl_core::Gpu) -> [u64; 2] {
        let ram = std::fs::read_to_string("/proc/meminfo").ok()
            .and_then(|t| t.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.split_whitespace().next()?.parse::<u64>().ok())).unwrap_or(0) << 10;
        [gpu.free_or_guess().unwrap_or(0), ram]
    }

    fn watch(gpu: &std::sync::Arc<nextsycl_core::Gpu>) -> Held {
        use std::sync::atomic::Ordering::Relaxed;
        let first = Self::now(gpu);
        let h = Held { gpu: gpu.clone(), start: first[0], low: std::sync::Arc::new(first.map(Into::into)), stop: Default::default() };
        let (gpu, low, stop) = (h.gpu.clone(), h.low.clone(), h.stop.clone());
        std::thread::spawn(move || while !stop.load(Relaxed) {
            low.iter().zip(Self::now(&gpu)).for_each(|(l, v)| { l.fetch_min(v, Relaxed); });
            std::thread::sleep(std::time::Duration::from_millis(20));
        });
        h
    }

    fn report(&self) -> String {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let [card, ram] = [0, 1].map(|i| self.low[i].load(std::sync::atomic::Ordering::Relaxed));
        format!("at most {:.2} GiB held on {} ({:.2} GiB left free), at least {:.1} GiB of memory available", gib(self.start.saturating_sub(card)), self.gpu.name, gib(card), gib(ram))
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// `image layers`: a picture taken apart into RGBA layers by a model that decomposes (Qwen-Image-Layered), in this process:
/// DIR/layer-<i>.png (RGBA) and DIR/caption.txt; the denoising step on stderr
fn layers_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let mut pos = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--no-cfg-normalize" || a == "--zh" {
            continue;
        }
        if a.starts_with("--") {
            it.next();
        } else {
            pos.push(a.clone());
        }
    }
    let input = pos.first().ok_or(USAGE)?;
    let num = |k: &str| -> Result<Option<f64>, String> { opt(args, k).map(|v| v.parse::<f64>().map_err(|_| format!("{k} {v}: a number"))).transpose() };
    let layers = num("--layers")?.unwrap_or(4.0);
    if layers.fract() != 0.0 || !(2.0..=10.0).contains(&layers) {
        return Err(format!("--layers {layers}: a whole number from 2 to 10"));
    }
    let steps = num("--steps")?;
    if steps.is_some_and(|s| s.fract() != 0.0 || !(10.0..=100.0).contains(&s)) {
        return Err("--steps: a whole number from 10 to 100".into());
    }
    let cfg_scale = num("--cfg")?;
    if cfg_scale.is_some_and(|c| !(1.0..=20.0).contains(&c)) {
        return Err("--cfg: from 1 to 20".into());
    }
    let resolution = num("--resolution")?;
    if resolution.is_some_and(|r| r != 640.0 && r != 1024.0) {
        return Err("--resolution: 640 or 1024".into());
    }
    nextsycl_core::use_kind("image");
    let (m, files) = model(cfg, Some(opt(args, "--model").unwrap_or("qwen-image-layered-q8")))?;
    let arch = m["arch"].as_str().unwrap_or("").to_string();
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let kinds = engines();
    let k = nextsycl_image::kind_for(&kinds, &arch)?;
    let e = (k.load)(&files, &gs, &Default::default(), &mut log).map_err(|e| e.0)?;
    if !e.decomposes() {
        return Err(format!("{} does not decompose pictures into layers (qwen-image-layered-q8 does)", m["id"].as_str().unwrap_or(&arch)));
    }
    let pic = nextsycl_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    let req = nextsycl_image::LayersRequest {
        picture: pic,
        caption: opt(args, "--caption").filter(|c| !c.trim().is_empty()).map(str::to_string),
        negative: opt(args, "--negative").map(str::to_string),
        layers: layers as u32,
        steps: steps.map(|s| s as u32),
        cfg: cfg_scale.map(|c| c as f32),
        resolution: resolution.map(|r| r as u32),
        seed: num("--seed")?.unwrap_or(0.0) as u64,
        cfg_normalize: args.iter().any(|a| a == "--no-cfg-normalize").then_some(false),
        use_en_prompt: !args.iter().any(|a| a == "--zh"),
        extra: Default::default(),
    };
    let t0 = std::time::Instant::now();
    let out = e.decompose(&req, &mut |st| {
        eprint!("\rstep {} of {}  {:.0} s   ", st.at, st.of, st.seconds);
        Ok(())
    }).map_err(|e| e.0)?;
    eprintln!();
    let dir = PathBuf::from(opt(args, "--out").unwrap_or("layers"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for (i, layer) in out.layers.iter().enumerate() {
        let f = dir.join(format!("layer-{i}.png"));
        layer.write_png(&f, &[("model", arch.clone()), ("layer", i.to_string()), ("prompt", out.caption.clone())])?;
    }
    let cap = dir.join("caption.txt");
    std::fs::write(&cap, format!("{}\n", out.caption)).map_err(|e| format!("{}: {e}", cap.display()))?;
    eprintln!("{} layers at {}x{} in {:.1} s on {} (caption {}): saved in {}", out.layers.len(), out.width, out.height, t0.elapsed().as_secs_f64(), gs[0].name,
              if out.captioned { "written by the model" } else { "given" }, dir.display());
    Ok(())
}

/// `nextsycl image depth`: a picture's depth as a grey PNG, or the network against the reference's dumps
fn depth_cmd(cfg: &Config, args: &[String]) -> Result<(), String> {
    let mut pos = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a.starts_with("--") {
            it.next();
        } else {
            pos.push(a.clone());
        }
    }
    nextsycl_core::use_kind("image");
    let files = match opt(args, "--file") {
        Some(f) => ModelFiles::from([("model".to_string(), PathBuf::from(f))]),
        None => model(cfg, Some(opt(args, "--model").unwrap_or("depth-anything-v2-small")))?.1,
    };
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    if let Some(d) = opt(args, "--check") {
        let f = files.get("model").or_else(|| files.values().next()).ok_or("depth-anything-v2: no file")?;
        let net = nextsycl_image_depthanything::net::DepthNet::load(f, &gs[0]).map_err(|e| e.0)?;
        let rows = nextsycl_image_depthanything::check::run(&net, Path::new(d), &mut log).map_err(|e| e.0)?;
        let worst = |f: &dyn Fn(&nextsycl_image_depthanything::check::Row) -> f64| rows.iter().map(f).fold(0.0, f64::max);
        println!("{} pictures on {}: worst relative error: input {:.1e}, embeddings {:.1e}, taps {:.1e}, fusion {:.1e}, prediction {:.1e}, depth {:.1e}; depth8 at least {:.4}% equal (at most {} apart)",
                 rows.len(), gs[0].name, worst(&|r| r.input.1), worst(&|r| r.emb.1), worst(&|r| r.taps.iter().map(|t| t.1).fold(0.0, f64::max)), worst(&|r| r.fused.1),
                 worst(&|r| r.pred.1), worst(&|r| r.depth.1), rows.iter().map(|r| r.depth8.0).fold(1.0, f64::min) * 100.0,
                 rows.iter().map(|r| r.depth8.1).max().unwrap_or(0));
        return Ok(());
    }
    let input = pos.first().ok_or(USAGE)?;
    let kinds = engines();
    let k = nextsycl_image::kind_for(&kinds, nextsycl_image_depthanything::ARCH)?;
    let e = (k.load)(&files, &gs, &Default::default(), &mut log).map_err(|e| e.0)?;
    let pic = nextsycl_image::Picture::decode(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?)?;
    let t0 = std::time::Instant::now();
    let d = e.depth(&pic).map_err(|e| e.0)?;
    eprintln!("{}x{}: depth in {:.3} s on {}", pic.width, pic.height, t0.elapsed().as_secs_f64(), gs[0].name);
    let g = &nextsycl_image_depthanything::depth8(&[&d])[0];
    let out = opt(args, "--out").map(str::to_string).unwrap_or_else(|| format!("{}-depth.png", input.trim_end_matches(|c: char| c != '.').trim_end_matches('.')));
    nextsycl_image_depthanything::grey_rgb(pic.width, pic.height, g).write_png(Path::new(&out), &[("model", "depth-anything-v2-small".into())])?;
    eprintln!("saved {out}");
    Ok(())
}

fn check(cfg: &Config, args: &[String]) -> Result<(), String> {
    let dir = Path::new(args.first().ok_or(USAGE)?);
    nextsycl_core::use_kind("image");
    let (m, files) = model(cfg, opt(args, "--model"))?;
    if nextsycl_image_unlimitedocr::ARCHS.contains(&m["arch"].as_str().unwrap_or("")) {
        let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
        let gpu = nextsycl_core::Gpu::open(i).map_err(|e| e.0)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_unlimitedocr::UnlimitedOcr::load(&files, &gpu, &mut log).map_err(|e| e.0)?;
        let n: usize = opt(args, "--tokens").and_then(|v| v.parse().ok()).unwrap_or(64);
        let worst = nextsycl_image_unlimitedocr::check::run(&e, dir, n, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if nextsycl_image_paddleocrvl::ARCHS.contains(&m["arch"].as_str().unwrap_or("")) {
        let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
        let gpu = nextsycl_core::Gpu::open(i).map_err(|e| e.0)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_paddleocrvl::PaddleOcrVl::load(&files, &gpu, &mut log).map_err(|e| e.0)?;
        let n: usize = opt(args, "--tokens").and_then(|v| v.parse().ok()).unwrap_or(64);
        let pic = opt(args, "--picture").map(|p| nextsycl_image::Picture::read_png(Path::new(p))).transpose()?;
        let worst = nextsycl_image_paddleocrvl::check::run(&e, dir, pic.as_ref(), n, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if nextsycl_image_olmocr2::ARCHS.contains(&m["arch"].as_str().unwrap_or("")) {
        let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
        let gpu = nextsycl_core::Gpu::open(i).map_err(|e| e.0)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_olmocr2::OlmOcr::load(&files, &gpu, &mut log).map_err(|e| e.0)?;
        let n: usize = opt(args, "--tokens").and_then(|v| v.parse().ok()).unwrap_or(32);
        let pic = opt(args, "--picture").map(|p| nextsycl_image::Picture::read_png(Path::new(p))).transpose()?;
        let worst = nextsycl_image_olmocr2::check::run(&e, dir, pic.as_ref(), n, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"] == nextsycl_image_hunyuanimage21::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("te,byt5,dit,vae").split(',').collect(); // + steps
        let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
        let gpu = nextsycl_core::Gpu::open(i).map_err(|e| e.0)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_hunyuanimage21::HunyuanImage21::load(&files, &gpu, &options(cfg, &m, args)?, &mut log).map_err(|e| e.0)?;
        let worst = nextsycl_image_hunyuanimage21::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_mingimage::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_mingimage::MingImage::load(&files, &gs, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("tokens,te,dit,steps,vae");
        let worst = nextsycl_image_mingimage::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_jeveration::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let gpu = gs.first().ok_or("no GPU")?;
        let e = nextsycl_image_jeveration::Jeveration::load(&files, gpu, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("tokens,rows,backbone,head,clip,decoder");
        let worst = nextsycl_image_jeveration::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_zimage::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_zimage::ZImage::load(&files, &gs, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("tokens,te,dit,steps,vae");
        let worst = nextsycl_image_zimage::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_ideogram::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_ideogram::Ideogram::load(&files, &gs, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("sigmas,dit,steps,vae");
        let worst = nextsycl_image_ideogram::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_janus::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_janus::Janus::load(&files, &gs, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("tokens,lm,head,aligner,vq");
        let worst = nextsycl_image_janus::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_mossimage::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_mossimage::MossImage::load(&files, &gs, &Default::default(), &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("sigmas,dit,steps");
        let worst = nextsycl_image_mossimage::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_seedvr2::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_seedvr2::SeedVr2::load(&files, &gs, &options(cfg, &m, args)?, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("resize,enc,dit,dec,colorfix");
        let variant = match opt(args, "--variant").unwrap_or("seedvr2-3b") {
            "seedvr2-7b" => "seedvr2-7b",
            _ => "seedvr2-3b",
        };
        let frames = opt(args, "--frames").map(Path::new);
        let worst = nextsycl_image_seedvr2::check::run(&e, dir, frames, variant, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_flashvsr::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_flashvsr::FlashVsr::load(&files, &gs, &options(cfg, &m, args)?, &mut log).map_err(|e| e.0)?;
        let worst = nextsycl_image_flashvsr::check::run(&e, dir, &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_ph3image::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_ph3image::PH3Image::load(&files, &gs, &options(cfg, &m, args)?, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("te,dit,steps,vae");
        let worst = nextsycl_image_ph3image::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"].as_str() == Some(nextsycl_image_h3image::ARCH) {
        let gs = gpus(args)?;
        let mut log = |s: String| eprintln!("{s}");
        let e = nextsycl_image_h3image::H3Image::load(&files, &gs, &options(cfg, &m, args)?, &mut log).map_err(|e| e.0)?;
        let st = opt(args, "--stages").unwrap_or("dit,steps,vae");
        let worst = nextsycl_image_h3image::check::run(&e, dir, &st.split(',').collect::<Vec<_>>(), &mut log).map_err(|e| e.0)?;
        println!("worst relative error {worst:.2e}");
        return Ok(());
    }
    if m["arch"] != nextsycl_image_qwenimage21::ARCH {
        return Err(format!("check knows {}, {}, {}, {}, {}, {}, {}, {} and the OCR engines", nextsycl_image_qwenimage21::ARCH, nextsycl_image_hunyuanimage21::ARCH,
                           nextsycl_image_mingimage::ARCH, nextsycl_image_mossimage::ARCH, nextsycl_image_ph3image::ARCH, nextsycl_image_h3image::ARCH,
                           nextsycl_image_zimage::ARCH, nextsycl_image_ideogram::ARCH));
    }
    let stages: Vec<&str> = opt(args, "--stages").unwrap_or("te,dit,vae").split(',').collect(); // + edit-pre, edit-te, edit-vae, edit-dit
    let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
    let gpu: Arc<nextsycl_core::Gpu> = nextsycl_core::Gpu::open(i).map_err(|e| e.0)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = nextsycl_image_qwenimage21::QwenImage21::load(&files, &gpu, &options(cfg, &m, args)?, &mut log).map_err(|e| e.0)?;
    let worst = nextsycl_image_qwenimage21::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?;
    println!("worst relative error {worst:.2e}");
    Ok(())
}

/// The LoRAs registered for the model's architecture
fn loras_for(cfg: &Config, m: &Value) -> Result<Vec<Value>, String> {
    Ok(models::all(cfg)?.into_iter().filter(|e| models::kind_of(e) == "lora" && e["arch"] == m["arch"] && e["enabled"] != false).collect())
}

/// Where pictures go: --out, NS_IMAGE_OUT, ~/.local/share/nextsycl/images
fn out_dir(cfg: &Config, args: &[String]) -> PathBuf {
    opt(args, "--out").map(PathBuf::from).or_else(|| cfg.get("NS_IMAGE_OUT").map(PathBuf::from)).unwrap_or_else(|| {
        PathBuf::from(format!("{}/.local/share/nextsycl/images", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())))
    })
}

/// `nextsycl image serve`: from the host, the build image as container `nextsycl-image` (the GPU, the program and its
/// libraries, the registry, the model's and its LoRAs' files read-only, the output directory) running this command
/// inside with `--here`; there, the engine loaded and served (nextsycl_serve::image)
/// The image server's container (`image serve` in the foreground, `image start` in the background)
const SERVED: crate::served::Served = crate::served::Served { name: "nextsycl-image", kind: "image", port: "8086" };

fn serve(cfg: &Config, args: &[String]) -> Result<(), String> {
    run(cfg, args, false)
}

fn run(cfg: &Config, args: &[String], detach: bool) -> Result<(), String> {
    let id = args.first().filter(|a| !a.starts_with("--")).map(String::as_str).or_else(|| opt(args, "--model"));
    let (m, files) = model(cfg, id)?;
    let model_id = m["id"].as_str().unwrap_or("image").to_string();
    let out = out_dir(cfg, args);
    if args.iter().any(|a| a == "--here") {
        return serve_here(cfg, &m, files, args, out);
    }
    use crate::container::{mount, Ce};
    // the engine options checked here, before a container starts (they travel inside with the other arguments)
    options(cfg, &m, args)?;
    let ce = Ce::new(cfg)?;
    ce.need_image()?;
    for f in ["nextsycl", "libnextsycl-image.so"] {
        if !cfg.dist.join(f).exists() {
            return Err(format!("{}: not built yet (./build.sh)", cfg.dist.join(f).display()));
        }
    }
    if args.iter().any(|a| a == "--wfe") && !nextsycl_serve::wfe::exists(&cfg.dist.join("wfe"), "image/index.html") {
        return Err(format!("{}: the web front end is not built yet (./build.sh wfe)", cfg.dist.join("wfe").display()));
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let name = SERVED.name_for(args)?;
    if ce.running(&name) {
        return Err(format!("{name} is running already ({} stop {name})", ce.bin));
    }
    ce.remove(&name);
    // --init: the server is not PID 1, so a stop's SIGTERM ends it (PID 1 ignores signals it does not handle)
    let mut a = SERVED.run_args(detach, args)?;
    a.extend(ce.user_args());
    a.extend(ce.gpu_args());
    a.extend(mount(&cfg.dist, "/app", true));
    let reg = models::registry(cfg);
    let mut dirs = std::collections::BTreeSet::new();
    let mut paths = models::paths(&m);
    for l in loras_for(cfg, &m)? {
        paths.extend(models::paths(&l));
    }
    paths.push(reg.clone());
    for p in paths {
        let d = if p.is_dir() { p } else { p.parent().map(PathBuf::from).unwrap_or_default() };
        if !d.as_os_str().is_empty() && d.exists() && dirs.insert(d.clone()) {
            a.extend(mount(&d, &d.to_string_lossy(), true));
        }
    }
    a.extend(mount(&out, &out.to_string_lossy(), false));
    a.extend(crate::container::media_args(cfg, &out));
    // video.upscale's `file`: a clip made here, read where the studio keeps it (the front door hands the server its
    // path) - the clips' directory read-only, unless it is the output's own
    let clips = crate::video::service::out_dir(cfg);
    if clips.is_dir() && clips != out {
        a.extend(mount(&clips, &clips.to_string_lossy(), true));
    }
    // a vectorizer's SVG drawn on the server (render: true: resvg) needs the machine's fonts for its text - the image has none
    let fonts = Path::new("/usr/share/fonts");
    if matches!(m["arch"].as_str(), Some("starvector" | "unlimited-svg")) && fonts.is_dir() {
        a.extend(mount(fonts, "/usr/share/fonts", true));
    }
    a.extend(["-e".into(), format!("NS_REGISTRY={}", reg.display()), "-e".into(), "ONEAPI_DEVICE_SELECTOR=level_zero:*".into()]);
    // the engines' own settings from the configuration (NS_QI_INT8=1 ...)
    for (k, v) in cfg.with_prefix("NS_QI_").into_iter().chain(cfg.with_prefix("NS_HI_")).chain(cfg.with_prefix("NS_MOSS_")).chain(cfg.with_prefix("NS_SVR_")).chain(cfg.with_prefix("NS_FVSR_")).chain(cfg.with_prefix("NS_PH3_")).chain(cfg.with_prefix("NSD_")) {
        a.extend(["-e".into(), format!("{k}={v}")]);
    }
    a.extend([ce.image.clone(), "bash".into(), "-c".into(),
              "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /app/nextsycl image serve \"$@\"".into(), "nextsycl".into()]);
    a.push(model_id);
    let mut it = args.iter().skip(if id.is_some() && !args.first().is_some_and(|x| x.starts_with("--")) { 1 } else { 0 });
    while let Some(x) = it.next() {
        if x == "--out" || x == "--model" || x == "--slot" {
            it.next();
            continue;
        }
        a.push(x.clone());
    }
    a.extend(["--out".into(), out.to_string_lossy().into_owned(), "--here".into()]);
    SERVED.launch(&ce, &a, detach)
}

fn serve_here(cfg: &Config, m: &Value, files: ModelFiles, args: &[String], out: PathBuf) -> Result<(), String> {
    use nextsycl_serve::image::{ImageServer, KnownLora};
    nextsycl_core::use_kind("image");
    let arch = m["arch"].as_str().unwrap_or("").to_string();
    let ks = engines();
    let load_fn = nextsycl_image::kind_for(&ks, &arch)?.load;
    // every card it loads on (a model whose one copy spans its cards: `--gpus A,B`); the first is the server's own
    let gs = gpus(args)?;
    let gpu = gs[0].clone();
    let first = options(cfg, m, args)?;
    let loras = loras_for(cfg, m)?;
    let known: Vec<KnownLora> = loras.iter().filter_map(|l| Some(KnownLora {
        id: l["id"].as_str()?.to_string(), path: PathBuf::from(l["file"].as_str()?), title: l["title"].as_str().unwrap_or("").to_string(),
        env: l["env"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect(),
    })).collect();
    // the settings without any LoRA's: a reload adds those of the LoRAs it merges
    let mut base = first.clone();
    base.merge_loras.clear();
    let lora_env: Vec<(String, Vec<(String, String)>)> = loras.iter().map(|l| (
        l["id"].as_str().unwrap_or("").to_string(),
        l["env"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect(),
    )).collect();
    for (id, env) in &lora_env {
        if first.merge_loras.iter().all(|u| &u.name != id) {
            for (k, _) in env {
                if !m["env"].get(k.as_str()).is_some() && !args.iter().any(|a| a.starts_with(&format!("{k}="))) {
                    base.settings.remove(k);
                }
            }
        }
    }
    let g = gs;
    let loader: nextsycl_serve::image::Loader = Box::new(move |use_: &[LoraUse], log: &mut dyn FnMut(String)| {
        let mut o = base.clone();
        o.merge_loras = use_.to_vec();
        for u in use_ {
            if let Some((_, env)) = lora_env.iter().find(|(id, _)| *id == u.name) {
                o.settings.extend(env.iter().cloned());
            }
        }
        load_fn(&files, &g, &o, log).map_err(|e| e.0)
    });
    let wfe = args.iter().any(|a| a == "--wfe").then(|| cfg.dist.join("wfe"));
    let cors: Vec<String> = opt(args, "--cors").or(cfg.get("NS_CORS").as_deref()).map(|c| c.split(',').map(|x| x.trim().to_string()).collect()).unwrap_or_default();
    let addr = format!("{}:{}", opt(args, "--host").unwrap_or("127.0.0.1"), opt(args, "--port").unwrap_or("8086"));
    let mut srv = ImageServer::new(m["id"].as_str().unwrap_or("image").to_string(), gpu, loader, first.merge_loras, known, Some(out), wfe, cors)?;
    srv.idle = crate::served::idle_exit(args)?;
    std::sync::Arc::new(srv).run(&addr)
}

/// `nextsycl image <command>`
pub fn cmd(cfg: &Config, args: &[String], selftest: impl Fn(&[String]) -> Result<(), String>) -> Result<(), String> {
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("engines") => {
            super::list_engines(engines().iter().map(|k| (k.archs.join(", "), k.name, k.options.to_vec())));
            Ok(())
        }
        Some("selftest") => selftest(rest),
        Some("gen") => gen(cfg, rest),
        Some("edit") => edit(cfg, rest),
        Some("check") => check(cfg, rest),
        Some("upscale") => upscale_cmd(cfg, rest, false),
        Some("upscale-check") => upscale_cmd(cfg, rest, true),
        Some("vectorize") => vectorize_cmd(cfg, rest),
        Some("remove-background") => remove_background_cmd(cfg, rest),
        Some("layers") => layers_cmd(cfg, rest),
        Some("depth") => depth_cmd(cfg, rest),
        Some("ocr") => ocr(cfg, rest),
        Some("describe") => describe_cmd(cfg, rest),
        Some("serve") => serve(cfg, rest),
        Some("start") => SERVED.start(cfg, rest, |d| run(cfg, rest, d)),
        Some("ps") => SERVED.ps(cfg, rest),
        Some("stop") => SERVED.stop(cfg, rest),
        Some("logs") => SERVED.logs(cfg, rest),
        _ => Err(USAGE.into()),
    }
}
