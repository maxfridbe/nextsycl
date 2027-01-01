//! `nextsycl model3d ...`: the 3D commands. `gen` and `rig` run an engine in this process (inside the image); `serve`
//! runs the 3D server in a container; `tool` runs the CPU mesh tools (no GPU, anywhere).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nextsycl_model3d::{MeshRequest, ModelFiles, RigRequest, View};
use nextsycl_model3d_direct3d as direct3d;
use nextsycl_models::{config::Config, registry as models};
use serde_json::Value;

const USAGE: &str = "nextsycl model3d gen PICTURE [PICTURE[:SIDE]]... [--model ID] [--texture | --no-texture] [--seed N] [--steps N] [--cfg X]
                   [--resolution N] [--faces N] [--texture-size N] [--mesh FILE.glb|.obj (paint it like the picture; a model that paints)] [--keep-background] [--set NAME=VALUE]... [--opt-NAME VALUE]...
                   [--out FILE.glb|DIR] [--gpu N]                 a mesh from a picture (or several views: front, back, left, right);
                   a splatting model (Budget3D-Idol: --opt-budget 0.5) makes 3D Gaussian splats, FILE.ply
nextsycl model3d refine PICTURE --mesh COARSE.glb|.obj [--model ID] [--resolution 512|1024|1536] [--seed N] [--steps N] [--faces N] [--keep-background]
                   [--opt-NAME VALUE]... [--out FILE.glb|DIR] [--gpu N]   a coarse mesh refined like the picture (Hi3D: geometry only, unit radius)
nextsycl model3d gen RGB [GUIDE [ALBEDO]] --model ID [--mesh MESH] [--opt-mode cascade|single|texture] [--resolution 512|1024|1536]
                   [--texture] [--texture-image RGB] [--texture-size 2048..4096] [--out FILE.glb|.obj|.ply|DIR]
                   Direct3D-V3: VecShape or a supplied aligned mesh, optional normal map or clay guide, default seed 2026.
                   Use refine with --mesh for an existing shape. Texture-only requires a final mesh. Textures require GLB.
                   --checkpoint FILE.safetensors selects one local denoiser at --resolution, or the albedo model in texture mode.
                   For batches, give directories with matching file stems. Existing outputs are never replaced.
nextsycl model3d rig MESH.glb|.obj [--model ID] [--prompt \"the motion\"] [--frames N] [--fps X] [--seed N] [--out FILE.glb|DIR] [--gpu N]
                   a skeleton and skin weights (UniRig, RigNet), or motion from words (AnimateAnyMesh)
nextsycl model3d serve [MODEL] [--port 8088] [--host 127.0.0.1] [--gpu N] [--set NAME=VALUE]... [--wfe] [--out DIR] [--cors ORIGIN]
nextsycl model3d start [serve's options] [--slot N] | ps | logs [-f] | stop [--slot N]
nextsycl model3d tool decimate IN OUT --faces N          quadric decimation (positions and colours kept)
nextsycl model3d tool remesh IN OUT [--edge X] [--passes N]   isotropic remeshing (even triangles)
nextsycl model3d tool uv IN OUT [--size N]               a fresh atlas, the old texture or colours baked across
nextsycl model3d tool convert IN OUT                     GLB <-> OBJ (by the extensions)
nextsycl model3d tool render IN.ply OUT.png [--views N] [--size N] [--fov DEG]   splats drawn on the CPU from N sides (default 4)
nextsycl model3d check <dump dir> [--model ID] [--stages pre,cond,dit,steps,vae,grid] [--picture P] [--gpu N]
                   an engine's stages against a reference's dumps (reference/hunyuan3d); a paint dump's stages:
                   maps,pic,dino,enc,dual,unet,unipc,steps,decode
nextsycl model3d check <dump dir> --model ID [--stages a,b,...] [--mesh FILE.obj] [--prompt TEXT] [--gpu N]
                   an engine's stages against its reference's dumps (reference/<arch>/)
nextsycl model3d check DUMP_DIR [--model ID] [--stages pre,remover,dino,ss,ssdec,shape,cascade,tex,sdec,tdec] [--full] [--picture FILE] [--gpu N]
                   an engine's stages against reference/trellis2/ref.py's dumps
nextsycl model3d check DUMP_DIR --model ID [--stages noise,ctx,layout,tokens,call,sample,dec | pre,enc | bench] [--gpu N]
                   Budget3D-Idol's stages against reference/budget3d/ref.py's dumps (pre,enc: encoders.py's; bench: timed objects from the zero condition)
nextsycl model3d check DUMP_DIR --model ID [--stages pre,cond,vox,dit,steps,vae,mesh,post,full] [--structure 64|128] [--picture P] [--mesh COARSE.glb] [--seed N] [--gpu N]
                   Hi3D's stages against reference/hi3d/ref.py's dumps
nextsycl model3d check DUMP_DIR --model ID [--resolution 512|1024|1536] [--texture] [--gpu N]
                   Direct3D-V3 geometry (default 512) or albedo (1024) against a transformer dump
nextsycl model3d flow-q8 IN.safetensors OUT.gguf      a TRELLIS.2 / Pixal3D float flow as a Q8_0 GGUF (Pixal3D's multi-view flows: a card's make; no GPU)
nextsycl model3d engines | selftest [--gpu N]";

// Optional composition on one queue. Keep cross-kind wiring in the program.
fn direct_kind() -> nextsycl_model3d::Model3dKind {
    let mut kind = direct3d::kind();
    kind.load = |files, gpus, _, log| direct3d::load_with_editor(files, gpus, Some(edit_reference), log);
    kind
}

fn edit_reference(gpu: &Arc<nextsycl_core::Gpu>, files: &ModelFiles, rgb: &nextsycl_model3d::Texture, mode: &str, seed: u64,
                  report: &mut dyn FnMut(usize, usize) -> nextsycl_core::Result<()>) -> nextsycl_core::Result<nextsycl_model3d::Texture> {
    use nextsycl_image::{Edit, ImageEngine, ImageRequest, Picture};
    let files = files.iter().filter_map(|(k, p)| Some((k.strip_prefix("editor-")?.to_owned(), p.clone()))).collect();
    let prompt = match mode {
        "normal" => include_str!("../../../reference/direct3d/prompt_normal.txt"),
        "clay" => include_str!("../../../reference/direct3d/prompt.txt"),
        _ => return Err("Unknown Direct3D guide type".into()),
    };
    let image = Picture { width: rgb.width, height: rgb.height, channels: 4, data: rgb.rgba.clone() };
    let request = ImageRequest { prompt: prompt.trim().into(), seed, width: Some(1280), height: Some(1280), steps: Some(8),
        cfg: Some(1.), n: 1, edit: Some(Edit { image, refs: vec![], mask: None, strength: 1., condition: true }), ..Default::default() };
    let qwen = nextsycl_image_qwenimage21::QwenImage21::load(&files, gpu, &Default::default(), &mut |s| eprintln!("{s}"))?;
    let out = qwen.generate(&request, &mut |s| report(s.at as usize, s.of as usize))?.pop().ok_or("No Qwen output")?.rgba();
    Ok(nextsycl_model3d::Texture { width: out.width, height: out.height, rgba: out.data })
}

/// The 3D engines this program has (model3d/<arch>)
pub fn engines() -> Vec<nextsycl_model3d::Model3dKind> {
    vec![nextsycl_model3d_trellis2::kind(), nextsycl_model3d_trellis2::kind_pixal(), nextsycl_model3d_hunyuan3d::kind(), nextsycl_model3d_unirig::kind(), nextsycl_model3d_skintokens::kind(),
         nextsycl_model3d_rignet::kind(), nextsycl_model3d_animateanymesh::kind(), nextsycl_model3d_unimate::kind(), nextsycl_model3d_budget3d::kind(),
         nextsycl_model3d_hi3d::kind(), direct_kind(), nextsycl_model3d_example::kind()]
}

fn opt<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn num<T: std::str::FromStr>(args: &[String], k: &str) -> Result<Option<T>, String> {
    opt(args, k).map(|s| s.parse().map_err(|_| format!("{k}: {s}?"))).transpose()
}

/// The arguments that are not options or option values (the files)
fn positional(args: &[String]) -> Vec<String> {
    const FLAGS: &[&str] = &["--texture", "--no-texture", "--keep-background", "--here", "--wfe", "-f", "--full"];
    let mut out = Vec::new();
    let mut it = args.iter().peekable();
    while let Some(a) = it.next() {
        if a.starts_with("--") || a == "-f" {
            // an engine option without a value (`--opt-naf`, `--opt-profile`) before another option or at the end: a flag
            // (nextsycl_core::options::given's rule)
            let opt = a.starts_with(nextsycl_core::options::PREFIX);
            let flag = opt && (a.contains('=') || it.peek().is_none_or(|n| n.starts_with("--")));
            if !FLAGS.contains(&a.as_str()) && !flag {
                it.next();
            }
            continue;
        }
        out.push(a.clone());
    }
    out
}

/// The registered 3D model `id` (or the first one that does `want`: "generate" or "rig"): (entry, files by role)
fn model(cfg: &Config, args: &[String], want: &str) -> Result<(Value, ModelFiles), String> {
    let all = models::all(cfg)?;
    let m = match opt(args, "--model") {
        Some(id) => all.into_iter().find(|m| m["id"] == id).ok_or_else(|| format!("no model {id} (nextsycl models search --kind model3d)"))?,
        None => all.into_iter().find(|m| models::kind_of(m) == "model3d" && (want.is_empty() || m["does"].as_array().is_none_or(|d| d.iter().any(|x| x == want))))
            .ok_or_else(|| format!("no 3D model that does {want} (nextsycl models search --kind model3d)"))?,
    };
    if models::kind_of(&m) != "model3d" {
        return Err(format!("{} is a {} model, not a 3D one", m["id"].as_str().unwrap_or("?"), models::kind_of(&m)));
    }
    // not while its files move to another drive (nextsycl models move)
    crate::drives::not_moving(cfg, m["id"].as_str().unwrap_or(""))?;
    let files: ModelFiles = m["files"].as_object().into_iter().flatten().filter_map(|(r, p)| Some((r.clone(), PathBuf::from(p.as_str()?)))).collect();
    Ok((m, files))
}

/// The load options: the registry entry's settings, `--set NAME=VALUE`s, the --opt-NAMEs taken at load
fn options(m: &Value, args: &[String]) -> Result<nextsycl_model3d::LoadOptions, String> {
    let mut settings = std::collections::BTreeMap::new();
    for (k, v) in m["env"].as_object().into_iter().flatten() {
        if let Some(v) = v.as_str() {
            settings.insert(k.clone(), v.to_string());
        }
    }
    for (i, a) in args.iter().enumerate() {
        if a == "--set" {
            let (k, v) = args.get(i + 1).and_then(|x| x.split_once('=')).ok_or("--set NAME=VALUE")?;
            settings.insert(k.to_string(), v.to_string());
        }
    }
    let ks = engines();
    let k = nextsycl_model3d::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    // a command here loads and asks at once: every option it takes is checked (a per-request one such as TRELLIS's
    // --opt-fov goes in the request's `extra`), those set at load also set their variables
    for (var, v) in super::opt_env(k.options, nextsycl_core::At::Both, k.name)? {
        settings.insert(var, v);
    }
    // the silo variant's settings (every GPU of the process matching it): below all of the above (CONTRIBUTING rule 6)
    for line in nextsycl_core::variant_settings_into(k.archs, &[], k.options, &mut settings).map_err(|e| e.0)? {
        eprintln!("{line}");
    }
    Ok(nextsycl_model3d::LoadOptions { settings })
}

fn gpu(args: &[String]) -> Result<Arc<nextsycl_core::Gpu>, String> {
    let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
    nextsycl_core::Gpu::open(i).map_err(|e| e.0)
}

fn seed(args: &[String]) -> Result<u64, String> {
    Ok(num(args, "--seed")?.unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_nanos() as u64 % 100_000).unwrap_or(0)
    }))
}

/// Where a result goes: --out FILE.glb, or a name in --out DIR (else the 3D output directory)
fn out_file(cfg: &Config, args: &[String], stem: &str) -> Result<PathBuf, String> {
    out_file_ext(cfg, args, stem, "glb")
}

/// `out_file` for a result of another kind (ply: splats)
fn out_file_ext(cfg: &Config, args: &[String], stem: &str, ext: &str) -> Result<PathBuf, String> {
    match opt(args, "--out") {
        Some(o) if o.ends_with(&format!(".{ext}")) => Ok(PathBuf::from(o)),
        o => {
            let d = o.map(PathBuf::from).unwrap_or_else(|| out_dir(cfg, &[]));
            std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
            Ok(d.join(format!("{stem}.{ext}")))
        }
    }
}

fn progress(st: nextsycl_model3d::Step) -> nextsycl_core::Result<()> {
    eprintln!("[{:>6.1} s] {} {}/{}", st.seconds, st.phase, st.at, st.of);
    Ok(())
}

fn load(cfg: &Config, args: &[String], want: &str) -> Result<(Value, Box<dyn nextsycl_model3d::Model3dEngine>), String> {
    let (m, files) = model(cfg, args, want)?;
    load_selected(args, m, files)
}

fn load_selected(args: &[String], m: Value, files: ModelFiles) -> Result<(Value, Box<dyn nextsycl_model3d::Model3dEngine>), String> {
    nextsycl_core::use_kind("model3d");
    let ks = engines();
    let k = nextsycl_model3d::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let g = gpu(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &[g], &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    Ok((m, e))
}

fn gen(cfg: &Config, args: &[String]) -> Result<(), String> {
    gen_as(cfg, args, false)
}

/// `gen`, or `refine` (a coarse mesh given, a model that refines: want "refine")
fn gen_as(cfg: &Config, args: &[String], refine: bool) -> Result<(), String> {
    let pics = positional(args);
    if pics.is_empty() {
        return Err(USAGE.into());
    }
    let want = if refine { "refine" } else if opt(args, "--mesh").is_some() { "texture" } else { "generate" };
    let (m, files) = model(cfg, args, want)?;
    if m["arch"] == direct3d::ARCH {
        return direct_generate(cfg, args, &pics, refine, m, files);
    }
    if opt(args, "--checkpoint").is_some() { return Err("--checkpoint requires a Direct3D-V3 model".into()); }
    if args.iter().any(|a| a == "--texture-image") {
        return Err("--texture-image requires a Direct3D-V3 model".into());
    }
    let mut views = Vec::new();
    for p in &pics {
        // PICTURE:SIDE (a path may hold colons: only a known side after the last one counts)
        let (path, side) = match p.rsplit_once(':') {
            Some((a, s)) if ["front", "back", "left", "right", "top", "bottom"].contains(&s) || s.parse::<f32>().is_ok() => (a, Some(s.to_string())),
            _ => (p.as_str(), None),
        };
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        views.push(View { image: nextsycl_model3d::read_picture(&bytes).map_err(|e| format!("{path}: {e}"))?, side });
    }
    // --mesh FILE.glb|.obj: paint that mesh (an engine that paints) instead of making a shape
    let given = match opt(args, "--mesh") {
        Some(f) => Some(nextsycl_model3d::read_mesh(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?).map_err(|e| format!("{f}: {e}"))?),
        None => None,
    };
    if refine && given.is_none() {
        return Err("refine: --mesh COARSE.glb (the coarse mesh of the object in the picture)".into());
    }
    let (m, e) = load_selected(args, m, files)?;
    let a = e.abilities();
    let texture = if args.iter().any(|x| x == "--no-texture") { false } else { args.iter().any(|x| x == "--texture") || a.texture };
    let seed = seed(args)?;
    let req = MeshRequest { views, mesh: given, texture, seed, steps: num(args, "--steps")?, cfg: num(args, "--cfg")?, resolution: num(args, "--resolution")?,
                            faces: num(args, "--faces")?, texture_size: num(args, "--texture-size")?,
                            remove_background: Some(!args.iter().any(|x| x == "--keep-background")),
                            extra: nextsycl_core::options::by_name(super::engine_opts(), e.options()) };
    let t0 = std::time::Instant::now();
    if a.splats {
        let s = e.splat(&req, &mut progress).map_err(|e| e.0)?;
        for l in e.report() {
            eprintln!("{l}");
        }
        let out = out_file_ext(cfg, args, &format!("{}-{seed}", m["id"].as_str().unwrap_or("splats")), "ply")?;
        std::fs::write(&out, s.to_ply()).map_err(|e| format!("{}: {e}", out.display()))?;
        let cam = s.camera.map(|c| format!(", seen from yaw {:.0} pitch {:.0} degrees", c[0].to_degrees(), c[1].to_degrees())).unwrap_or_default();
        println!("{} ({} Gaussians{cam}, {:.1} s, seed {seed})", out.display(), s.len(), t0.elapsed().as_secs_f64());
        return Ok(());
    }
    let mesh = e.generate(&req, &mut progress).map_err(|e| e.0)?;
    for l in e.report() {
        eprintln!("{l}");
    }
    let out = out_file(cfg, args, &format!("{}-{seed}", m["id"].as_str().unwrap_or("mesh")))?;
    std::fs::write(&out, nextsycl_model3d::mesh::glb::write(&mesh)?).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{} ({} triangles{}, {:.1} s, seed {seed})", out.display(), mesh.triangles(),
             if mesh.material.as_ref().is_some_and(|m| m.base_color.is_some()) { ", textured" } else { "" }, t0.elapsed().as_secs_f64());
    Ok(())
}

/// Match Direct3D-V3 infer.py's flat directory batches by stem. Resolve all
/// filenames before model loading, then decode one job at a time.
#[derive(Debug)]
struct DirectJob {
    pictures: Vec<PathBuf>,
    mesh: Option<PathBuf>,
    output: PathBuf,
}

fn direct_ext(path: &Path) -> String {
    path.extension().and_then(|s| s.to_str()).unwrap_or_default().to_ascii_lowercase()
}

fn direct_inputs(path: &Path, batch: bool, mesh: bool) -> Result<std::collections::BTreeMap<std::ffi::OsString, PathBuf>, String> {
    let valid = |p: &Path| match direct_ext(p).as_str() {
        "glb" | "obj" | "ply" => mesh,
        "png" | "jpg" | "jpeg" | "webp" => !mesh,
        _ => false,
    };
    let mut inputs = std::collections::BTreeMap::new();
    if !batch {
        if !path.is_file() || !valid(path) {
            return Err(format!("{}: expected {}", path.display(), if mesh { "an OBJ, PLY or GLB mesh" } else { "a PNG, JPEG or WebP image" }));
        }
        inputs.insert(std::ffi::OsString::new(), path.to_owned());
    } else {
        for entry in std::fs::read_dir(path).map_err(|e| format!("{}: expected a matching directory ({e})", path.display()))? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if !valid(&p) || !p.is_file() { continue; }
            let stem = p.file_stem().ok_or("missing input name")?.to_owned();
            if inputs.insert(stem, p.clone()).is_some() {
                return Err(format!("{}: more than one input with this stem", p.display()));
            }
        }
        if inputs.is_empty() {
            return Err(format!("{}: no matching {} files", path.display(), if mesh { "mesh" } else { "image" }));
        }
    }
    Ok(inputs)
}

fn direct_jobs(args: &[String], pics: &[String], out: &Path, texture: bool, paint: bool) -> Result<Vec<DirectJob>, String> {
    let first = Path::new(pics.first().ok_or("Direct3D-V3 needs an RGB image")?);
    let batch = first.is_dir();
    let paint_image = opt(args, "--texture-image");
    if pics.len() > 3 || (pics.len() == 3 && paint_image.is_some()) {
        return Err("Direct3D-V3 takes RGB [GUIDE [ALBEDO]]. Supply the albedo image only once".into());
    }
    let albedo = paint_image.or_else(|| pics.get(2).map(String::as_str));
    if albedo.is_some() && !texture {
        return Err("The albedo reference requires --texture or --opt-mode texture".into());
    }
    if paint && pics.len() != 1 {
        return Err("Texture-only mode takes one RGB reference and --mesh".into());
    }
    let inputs = direct_inputs(first, batch, false)?;
    let guide = pics.get(1).map(|p| direct_inputs(Path::new(p), batch, false)).transpose()?;
    let color = albedo.map(|p| direct_inputs(Path::new(p), batch, false)).transpose()?;
    let meshes = opt(args, "--mesh").map(|p| direct_inputs(Path::new(p), batch, true)).transpose()?;
    if paint && meshes.is_none() { return Err("Texture-only mode requires --mesh".into()); }
    let extension = direct_ext(out);
    let file = !out.is_dir() && matches!(extension.as_str(), "glb" | "obj" | "ply");
    if batch && file { return Err("Direct3D-V3 batch output must be a directory".into()); }
    if !file && !out.is_dir() && (out.extension().is_some() || out.is_file()) {
        return Err(format!("{}: choose a GLB, OBJ, PLY or output directory", out.display()));
    }
    if file && texture && extension != "glb" { return Err("Use a .glb output to embed the albedo texture".into()); }

    let mut jobs = Vec::with_capacity(inputs.len());
    for (stem, rgb) in inputs {
        let get = |map: &std::collections::BTreeMap<std::ffi::OsString, PathBuf>, role: &str| {
            map.get(&stem).cloned().ok_or_else(|| format!("{}: missing matching {role}", rgb.display()))
        };
        let mut pictures = vec![rgb.clone()];
        if let Some(map) = &guide { pictures.push(get(map, "guide image")?); }
        if let Some(map) = &color {
            let color = get(map, "albedo image")?;
            if paint { pictures[0] = color; }
            else {
                if guide.is_none() { pictures.push(rgb.clone()); }
                pictures.push(color);
            }
        }
        let mesh = meshes.as_ref().map(|map| get(map, "mesh")).transpose()?;
        let output = if file { out.to_path_buf() } else {
            let mut name = rgb.file_stem().ok_or("missing image stem")?.to_owned();
            name.push(".glb");
            out.join(name)
        };
        match std::fs::symlink_metadata(&output) {
            Ok(_) => return Err(format!("{} already exists. Choose a new output", output.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(format!("{}: {e}", output.display())),
        }
        jobs.push(DirectJob { pictures, mesh, output });
    }
    Ok(jobs)
}

fn direct_generate(cfg: &Config, args: &[String], pics: &[String], refine: bool, m: Value, mut files: ModelFiles) -> Result<(), String> {
    use std::io::Write;
    let flag = |arg: &str| args.iter().any(|a| a == arg);
    for key in ["--checkpoint", "--mesh", "--texture-image", "--out", "--seed", "--steps", "--cfg", "--resolution", "--faces", "--texture-size"] {
        if flag(key) && opt(args, key).is_none_or(|v| v.starts_with("--")) { return Err(format!("{key} needs a value")); }
    }
    if refine && !flag("--mesh") { return Err("Direct3D-V3 refine requires --mesh. Use gen for VecShape".into()); }
    let mut extra = nextsycl_core::options::by_name(super::engine_opts(), direct3d::kind().options);
    let paint = extra.get("mode").is_some_and(|v| v == "texture");
    let texture = paint || flag("--texture");
    // A file override is CLI-only. Remote options cannot select arbitrary server paths.
    if let Some(path) = opt(args, "--checkpoint") {
        let path = Path::new(path);
        if !path.is_file() || path.extension().is_none_or(|e| e != "safetensors") {
            return Err("--checkpoint expects a local .safetensors file".into());
        }
        let role = if paint {
            "albedo".to_string()
        } else {
            if extra.get("mode").is_some_and(|m| m != "single") {
                return Err("Use --opt-mode single with a geometry checkpoint".into());
            }
            extra.insert("mode".into(), "single".into());
            let res: u32 = num(args, "--resolution")?.unwrap_or(1024);
            if !matches!(res, 512 | 1024 | 1536) { return Err("Choose 512, 1024 or 1536".into()); }
            format!("shape{res}")
        };
        if !files.contains_key(&role) { return Err(format!("Model has no {role} stage")); }
        files.insert(role, path.into());
    }
    if texture && flag("--no-texture") { return Err("Conflicting texture options".into()); }
    let seed = num(args, "--seed")?.unwrap_or(2026);
    let base = MeshRequest {
        texture, seed, steps: num(args, "--steps")?, cfg: num(args, "--cfg")?, resolution: num(args, "--resolution")?,
        faces: num(args, "--faces")?, texture_size: num(args, "--texture-size")?, remove_background: Some(!flag("--keep-background")),
        extra, ..Default::default()
    };
    if base.texture_size.is_some_and(|v| !texture || !(2048..=4096).contains(&v)) {
        return Err("--texture-size needs albedo enabled and a size from 2048 to 4096".into());
    }
    let jobs = direct_jobs(args, pics, &out_dir(cfg, args), texture, paint)?;
    if let Some(dir) = jobs.first().and_then(|j| j.output.parent()).filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let (_, engine) = load_selected(args, m, files)?;
    let read = |p: &Path| std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()));
    for job in jobs {
        let mut req = base.clone();
        for path in &job.pictures {
            let image = nextsycl_model3d::read_picture(&read(path)?).map_err(|e| format!("{}: {e}", path.display()))?;
            req.views.push(View { image, side: None });
        }
        if let Some(path) = &job.mesh {
            req.mesh = Some(direct3d::mesh::read(&read(path)?).map_err(|e| format!("{}: {e}", path.display()))?);
        }
        let start = std::time::Instant::now();
        let mesh = engine.generate(&req, &mut progress).map_err(|e| e.0)?;
        for line in engine.report() { eprintln!("{line}"); }
        let bytes = direct3d::mesh::write(&mesh, &direct_ext(&job.output)).map_err(|e| e.0)?;
        // Protect inputs and earlier results even if a file appeared while generating.
        std::fs::File::create_new(&job.output).and_then(|mut f| f.write_all(&bytes))
            .map_err(|e| format!("{}: {e}", job.output.display()))?;
        println!("{} ({} triangles{}, {:.1} s, seed {seed})", job.output.display(), mesh.triangles(),
                 if texture { ", textured" } else { "" }, start.elapsed().as_secs_f64());
    }
    Ok(())
}

fn rig(cfg: &Config, args: &[String]) -> Result<(), String> {
    let path = positional(args).into_iter().next().ok_or(USAGE)?;
    let mesh = nextsycl_model3d::read_mesh(&std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))?;
    let (m, e) = load(cfg, args, "rig")?;
    let seed = seed(args)?;
    let req = RigRequest { mesh, seed, prompt: opt(args, "--prompt").map(str::to_string), frames: num(args, "--frames")?, fps: num(args, "--fps")?,
                           steps: num(args, "--steps")?, cfg: num(args, "--cfg")?, extra: nextsycl_core::options::by_name(super::engine_opts(), e.options()) };
    let t0 = std::time::Instant::now();
    let out_mesh = e.rig(&req, &mut progress).map_err(|e| e.0)?;
    let stem = Path::new(&path).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "mesh".into());
    let out = out_file(cfg, args, &format!("{stem}-{}", m["id"].as_str().unwrap_or("rig")))?;
    std::fs::write(&out, nextsycl_model3d::mesh::glb::write(&out_mesh)?).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{} ({} joints, {} frames, {:.1} s)", out.display(), out_mesh.skin.as_ref().map_or(0, |s| s.joints.len()),
             out_mesh.animation.as_ref().map_or(0, |a| a.frames.len()), t0.elapsed().as_secs_f64());
    Ok(())
}

/// `nextsycl model3d check DIR` for Hunyuan3D: its stages against reference/hunyuan3d's dumps
fn check_hunyuan3d(cfg: &Config, args: &[String]) -> Result<(), String> {
    let dir = positional(args).into_iter().next().ok_or(USAGE)?;
    nextsycl_core::use_kind("model3d");
    let (m, files) = model(cfg, args, "generate")?;
    let arch = m["arch"].as_str().unwrap_or("");
    if ![nextsycl_model3d_hunyuan3d::ARCH_21, nextsycl_model3d_hunyuan3d::ARCH_MINI].contains(&arch) {
        return Err(format!("check knows Hunyuan3D only, not {arch}"));
    }
    let model_file = files.get("model").ok_or("the entry has no model file")?;
    let st = nextsycl_gguf::safetensors::SafeTensors::open(model_file).map_err(|e| e.0)?;
    let a = if arch == nextsycl_model3d_hunyuan3d::ARCH_MINI { nextsycl_model3d_hunyuan3d::MINI } else { nextsycl_model3d_hunyuan3d::V21 };
    let g = gpu(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = nextsycl_model3d_hunyuan3d::Hunyuan3d::load(a, &files, &st, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    let stages: Vec<String> = opt(args, "--stages").unwrap_or("all").split(',').map(str::to_string).collect();
    let pic = opt(args, "--picture").map(|p| std::fs::read(p).map_err(|e| format!("{p}: {e}")).and_then(|b| nextsycl_model3d::read_picture(&b))).transpose()?;
    // the paint model's dumps (reference/hunyuan3d/ref_paint.py) hold the views' maps; the shape's do not
    let d = Path::new(&dir);
    let worst = if d.join("normal.npy").exists() {
        let stages = if stages.iter().any(|s| s == "all") { vec!["paint".to_string()] } else { stages };
        nextsycl_model3d_hunyuan3d::check::run_paint(&e, d, &stages, pic.as_ref(), &mut log)
    } else {
        nextsycl_model3d_hunyuan3d::check::run(&e, d, &stages, pic.as_ref(), &mut log)
    }
    .map_err(|e| e.0)?;
    println!("worst relative error {worst:.2e}");
    Ok(())
}

fn read_any(p: &str) -> Result<nextsycl_model3d::Mesh, String> {
    nextsycl_model3d::read_mesh(&std::fs::read(p).map_err(|e| format!("{p}: {e}"))?).map_err(|e| format!("{p}: {e}"))
}

fn write_any(p: &str, m: &nextsycl_model3d::Mesh) -> Result<(), String> {
    let bytes = if p.ends_with(".obj") { nextsycl_model3d::mesh::obj::write(m).into_bytes() } else { nextsycl_model3d::mesh::glb::write(m)? };
    std::fs::write(p, bytes).map_err(|e| format!("{p}: {e}"))
}

/// `nextsycl model3d tool render IN.ply OUT.png`: splats drawn from `--views` sides around their up axis (3DGS's frame:
/// up is -y), a little from above, side by side
fn render(input: &str, output: &str, args: &[String]) -> Result<(), String> {
    let s = nextsycl_model3d::Splats::from_ply(&std::fs::read(input).map_err(|e| format!("{input}: {e}"))?).map_err(|e| format!("{input}: {e}"))?;
    let views: u32 = num(args, "--views")?.unwrap_or(4).clamp(1, 16);
    let size: u32 = num(args, "--size")?.unwrap_or(512).clamp(64, 2048);
    let fov: f32 = num(args, "--fov")?.unwrap_or(40.0);
    let (lo, hi) = s.bounds();
    let centre = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let radius = (0..3).map(|c| (hi[c] - lo[c]) / 2.0).fold(0.0f32, f32::max).max(1e-3) * 1.8;
    let dist = radius / (fov.to_radians() / 2.0).tan();
    let t0 = std::time::Instant::now();
    let mut sheet = nextsycl_model3d::Texture::new(size * views, size);
    for v in 0..views {
        let a = std::f32::consts::TAU * v as f32 / views as f32;
        let eye = [centre[0] + dist * a.sin(), centre[1] - dist * 0.25, centre[2] + dist * a.cos()];
        let t = nextsycl_model3d::splat::render(&s, eye, centre, [0.0, -1.0, 0.0], fov, size, size, [255, 255, 255]);
        for y in 0..size as usize {
            let row = &t.rgba[y * size as usize * 4..(y + 1) * size as usize * 4];
            let at = (y * (size * views) as usize + (v * size) as usize) * 4;
            sheet.rgba[at..at + row.len()].copy_from_slice(row);
        }
    }
    std::fs::write(output, sheet.png()?).map_err(|e| format!("{output}: {e}"))?;
    println!("{output}: {} Gaussians from {views} sides, {size} px ({:.2} s)", s.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// `nextsycl model3d tool ...`: the CPU mesh tools
fn tool(args: &[String]) -> Result<(), String> {
    use nextsycl_model3d::mesh::tools;
    let files = positional(&args[1.min(args.len())..]);
    let (Some(input), Some(output)) = (files.first(), files.get(1)) else { return Err(USAGE.into()) };
    if args.first().map(String::as_str) == Some("render") {
        return render(input, output, args);
    }
    let m = read_any(input)?;
    let before = m.triangles();
    let t0 = std::time::Instant::now();
    let out = match args.first().map(String::as_str) {
        Some("decimate") => {
            let faces: usize = num(args, "--faces")?.ok_or("--faces N")?;
            let mat = m.material.clone();
            let mut d = tools::decimate(&m, faces);
            d.material = mat;
            d.compute_normals();
            d
        }
        Some("remesh") => {
            let mut r = tools::remesh(&m, num(args, "--edge")?, num(args, "--passes")?.unwrap_or(5));
            r.compute_normals();
            r
        }
        Some("uv") => {
            let size: u32 = num(args, "--size")?.unwrap_or(2048);
            let mut u = tools::unwrap(&m, size, 4);
            if m.material.as_ref().is_some_and(|x| x.base_color.is_some()) || !m.colors.is_empty() {
                u.material = Some(tools::bake(&u, &m, size)?);
            }
            if u.normals.is_empty() {
                u.compute_normals();
            }
            u
        }
        Some("convert") => m,
        _ => return Err(USAGE.into()),
    };
    write_any(output, &out)?;
    println!("{output}: {before} -> {} triangles, {} vertices ({:.2} s)", out.triangles(), out.positions.len(), t0.elapsed().as_secs_f64());
    Ok(())
}

/// `nextsycl model3d check DIR --model ID`: an engine's stages against the reference's dumps in DIR
fn check(cfg: &Config, args: &[String]) -> Result<(), String> {
    let dir = PathBuf::from(positional(args).into_iter().next().ok_or(USAGE)?);
    nextsycl_core::use_kind("model3d");
    let (m, files) = model(cfg, args, "")?;
    let g = gpu(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let stages = |all: &'static str| -> Vec<String> { opt(args, "--stages").unwrap_or(all).split(',').map(str::to_string).collect() };
    let worst = match m["arch"].as_str().unwrap_or("") {
        direct3d::ARCH => {
            let texture = args.iter().any(|a| a == "--texture");
            let res = num(args, "--resolution")?.unwrap_or(if texture { 1024 } else { 512 });
            let role = match (texture, res) {
                (true, 1024) => "albedo",
                (false, 512) => "shape512",
                (false, 1024) => "shape1024",
                (false, 1536) => "shape1536",
                _ => return Err("Direct3D-V3 check expects 512, 1024 or 1536 for geometry and 1024 for albedo".into()),
            };
            let path = files.get(role).ok_or_else(|| format!("Direct3D-V3 check needs the {role} checkpoint"))?;
            return direct3d::compare(&g, path, &dir, res, texture).map_err(|e| e.0);
        }
        nextsycl_model3d_hunyuan3d::ARCH_21 | nextsycl_model3d_hunyuan3d::ARCH_MINI => return check_hunyuan3d(cfg, args),
        nextsycl_model3d_trellis2::ARCH | nextsycl_model3d_trellis2::ARCH_PIXAL => return check_trellis2(cfg, args),
        nextsycl_model3d_hi3d::ARCH => {
            let e = nextsycl_model3d_hi3d::Hi3d::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
            let st = stages("pre,cond,vox,dit,steps,vae,mesh,post");
            let st: Vec<&str> = st.iter().map(String::as_str).collect();
            let pic = opt(args, "--picture").map(|p| nextsycl_model3d_hi3d::Picture::decode(&std::fs::read(p).map_err(|e| format!("{p}: {e}"))?)).transpose()?;
            let mesh = opt(args, "--mesh").map(read_any).transpose()?;
            let structure = num(args, "--structure")?.unwrap_or(64);
            nextsycl_model3d_hi3d::check::run(&e, &dir, &st, structure, pic.as_ref(), mesh.as_ref(), num(args, "--seed")?.unwrap_or(0), &mut log).map_err(|e| e.0)?
        }
        nextsycl_model3d_budget3d::ARCH => {
            let e = nextsycl_model3d_budget3d::Budget3d::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
            let st = stages("noise,ctx,layout,tokens,call,sample,dec");
            let st: Vec<&str> = st.iter().map(String::as_str).collect();
            nextsycl_model3d_budget3d::check::run(&e, &dir, &st, &mut log).map_err(|e| e.0)?
        }
        nextsycl_model3d_animateanymesh::ARCH => {
            let e = nextsycl_model3d_animateanymesh::AnimateAnyMesh::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
            let st = stages("embed,fps,enc,clip,dit,dec");
            let st: Vec<&str> = st.iter().map(String::as_str).collect();
            nextsycl_model3d_animateanymesh::check::run(&e, &dir, &st, opt(args, "--mesh").map(Path::new), opt(args, "--prompt"), &mut log)
                .map_err(|e| e.0)?
        }
        nextsycl_model3d_unimate::ARCH => {
            let e = nextsycl_model3d_unimate::UniMate::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
            let st = stages("t5,pass,ode,dec");
            let st: Vec<&str> = st.iter().map(String::as_str).collect();
            nextsycl_model3d_unimate::check::run(&e, &dir, &st, opt(args, "--mesh").map(Path::new), opt(args, "--prompt"), &mut log).map_err(|e| e.0)?
        }
        nextsycl_model3d_unirig::ARCH => {
            let e = nextsycl_model3d_unirig::UniRig::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
            let st = stages("encoder,logits,skin");
            let st: Vec<&str> = st.iter().map(String::as_str).collect();
            nextsycl_model3d_unirig::check::run(&e, &dir, &st, opt(args, "--mesh").map(Path::new), &mut log).map_err(|e| e.0)?
        }
        nextsycl_model3d_skintokens::ARCH => {
            let e = nextsycl_model3d_skintokens::SkinTokens::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
            let st = stages("encoder,vae,logits,detok,fsq,decoder,weights");
            let st: Vec<&str> = st.iter().map(String::as_str).collect();
            nextsycl_model3d_skintokens::check::run(&e, &dir, &st, opt(args, "--mesh").map(Path::new), &mut log).map_err(|e| e.0)?
        }
        nextsycl_model3d_rignet::ARCH => {
            let e = nextsycl_model3d_rignet::RigNet::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
            let st = stages("joints,root,bones,skin");
            let st: Vec<&str> = st.iter().map(String::as_str).collect();
            nextsycl_model3d_rignet::check::run(&e, &dir, &st, opt(args, "--mesh").map(Path::new), &mut log).map_err(|e| e.0)?
        }
        a => return Err(format!("check knows {}, {}, {}, {}, {}, {}, {} and {} (not {a})", nextsycl_model3d_hunyuan3d::ARCH_21, nextsycl_model3d_hunyuan3d::ARCH_MINI,
                                nextsycl_model3d_animateanymesh::ARCH, nextsycl_model3d_unimate::ARCH, nextsycl_model3d_unirig::ARCH, nextsycl_model3d_skintokens::ARCH,
                                nextsycl_model3d_rignet::ARCH, direct3d::ARCH)),
    };
    println!("worst relative error {worst:.2e}");
    Ok(())
}

/// `nextsycl model3d check DIR`: the engine's stages against a reference's dumps (TRELLIS.2 / Pixal3D)
fn check_trellis2(cfg: &Config, args: &[String]) -> Result<(), String> {
    let dir = Path::new(positional(args).into_iter().next().ok_or(USAGE)?.as_str()).to_path_buf();
    nextsycl_core::use_kind("model3d");
    let (m, files) = model(cfg, args, "generate")?;
    let arch = m["arch"].as_str().unwrap_or("");
    if arch != nextsycl_model3d_trellis2::ARCH && arch != nextsycl_model3d_trellis2::ARCH_PIXAL {
        return Err(format!("check knows {} and {}, not {arch}", nextsycl_model3d_trellis2::ARCH, nextsycl_model3d_trellis2::ARCH_PIXAL));
    }
    let arch = if arch == nextsycl_model3d_trellis2::ARCH { nextsycl_model3d_trellis2::ARCH } else { nextsycl_model3d_trellis2::ARCH_PIXAL };
    let stages: Vec<&str> = opt(args, "--stages").unwrap_or("dino,ss,ssdec,shape,tex,sdec,tdec").split(',').collect();
    let pic = opt(args, "--picture").map(|p| -> Result<nextsycl_model3d_trellis2::Picture, String> {
        nextsycl_model3d_trellis2::Picture::decode(&std::fs::read(p).map_err(|e| format!("{p}: {e}"))?)
    }).transpose()?;
    let g = gpu(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = nextsycl_model3d_trellis2::Trellis2::load(arch, &files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    let worst = nextsycl_model3d_trellis2::check::run(&e, &dir, pic.as_ref(), &stages, args.iter().any(|a| a == "--full"), &mut log).map_err(|e| e.0)?;
    println!("worst relative error {worst:.2e}");
    Ok(())
}

/// The 3D server's container (`model3d serve` in the foreground, `model3d start` in the background)
const SERVED: crate::served::Served = crate::served::Served { name: "nextsycl-model3d", kind: "model3d", port: "8088" };

/// Where meshes go: --out, NS_MODEL3D_OUT, ~/.local/share/nextsycl/model3d
fn out_dir(cfg: &Config, args: &[String]) -> PathBuf {
    opt(args, "--out").map(PathBuf::from).or_else(|| cfg.get("NS_MODEL3D_OUT").map(PathBuf::from)).unwrap_or_else(|| {
        PathBuf::from(format!("{}/.local/share/nextsycl/model3d", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())))
    })
}

/// `nextsycl model3d serve`: from the host, the build image as container `nextsycl-model3d` running this command
/// inside with `--here`; there, the engine loaded and served (nextsycl_serve::model3d)
fn serve(cfg: &Config, args: &[String], detach: bool) -> Result<(), String> {
    let id = args.first().filter(|a| !a.starts_with("--")).map(String::as_str);
    let mut margs = args.to_vec();
    if let Some(i) = id {
        margs.extend(["--model".to_string(), i.to_string()]);
    }
    let (m, files) = model(cfg, &margs, "")?;
    let model_id = m["id"].as_str().unwrap_or("model3d").to_string();
    let out = out_dir(cfg, args);
    if args.iter().any(|a| a == "--here") {
        return serve_here(&m, files, args, out, cfg);
    }
    use crate::container::{mount, Ce};
    options(&m, args)?;
    let ce = Ce::new(cfg)?;
    ce.need_image()?;
    for f in ["nextsycl", "libnextsycl-model3d.so"] {
        if !cfg.dist.join(f).exists() {
            return Err(format!("{}: not built yet (./build.sh)", cfg.dist.join(f).display()));
        }
    }
    if args.iter().any(|a| a == "--wfe") && !nextsycl_serve::wfe::exists(&cfg.dist.join("wfe"), "model3d/index.html") {
        return Err(format!("{}: the web front end is not built yet (./build.sh wfe)", cfg.dist.join("wfe").display()));
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let name = SERVED.name_for(args)?;
    if ce.running(&name) {
        return Err(format!("{name} is running already ({} stop {name})", ce.bin));
    }
    ce.remove(&name);
    let mut a = SERVED.run_args(detach, args)?;
    a.extend(ce.user_args());
    a.extend(ce.gpu_args());
    a.extend(mount(&cfg.dist, "/app", true));
    let reg = models::registry(cfg);
    let mut dirs = std::collections::BTreeSet::new();
    let mut paths: Vec<PathBuf> = files.values().cloned().collect();
    paths.push(reg.clone());
    for p in paths {
        let d = if p.is_dir() { p } else { p.parent().map(PathBuf::from).unwrap_or_default() };
        if !d.as_os_str().is_empty() && d.exists() && dirs.insert(d.clone()) {
            a.extend(mount(&d, &d.to_string_lossy(), true));
        }
    }
    a.extend(mount(&out, &out.to_string_lossy(), false));
    a.extend(crate::container::media_args(cfg, &out));
    a.extend(["-e".into(), format!("NS_REGISTRY={}", reg.display()), "-e".into(), "ONEAPI_DEVICE_SELECTOR=level_zero:*".into()]);
    // the engines' own settings from the configuration
    for (k, v) in cfg.with_prefix("NS_M3D_").into_iter().chain(cfg.with_prefix("NSD_")) {
        a.extend(["-e".into(), format!("{k}={v}")]);
    }
    a.extend([ce.image.clone(), "bash".into(), "-c".into(),
              "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /app/nextsycl model3d serve \"$@\"".into(), "nextsycl".into()]);
    a.push(model_id);
    let mut it = args.iter().skip(if id.is_some() { 1 } else { 0 });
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

fn serve_here(m: &Value, files: ModelFiles, args: &[String], out: PathBuf, cfg: &Config) -> Result<(), String> {
    nextsycl_core::use_kind("model3d");
    let ks = engines();
    let k = nextsycl_model3d::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let g = gpu(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, std::slice::from_ref(&g), &options(m, args)?, &mut log).map_err(|e| e.0)?;
    let wfe = args.iter().any(|a| a == "--wfe").then(|| cfg.dist.join("wfe"));
    let cors: Vec<String> = opt(args, "--cors").map(str::to_string).or(cfg.get("NS_CORS")).map(|c| c.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_default();
    let addr = format!("{}:{}", opt(args, "--host").unwrap_or("127.0.0.1"), opt(args, "--port").unwrap_or("8088"));
    let mut srv = nextsycl_serve::model3d::Model3dServer::new(m["id"].as_str().unwrap_or("model3d").to_string(), g, e, Some(out), wfe, cors)?;
    srv.idle = crate::served::idle_exit(args)?;
    Arc::new(srv).run(&addr)
}

/// `nextsycl model3d <command>`
pub fn cmd(cfg: &Config, args: &[String], selftest: impl Fn(&[String]) -> Result<(), String>) -> Result<(), String> {
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("engines") => {
            super::list_engines(engines().iter().map(|k| (k.archs.join(", "), k.name, k.options.to_vec())));
            Ok(())
        }
        Some("selftest") => selftest(rest),
        Some("gen" | "generate") => gen(cfg, rest),
        Some("refine") => gen_as(cfg, rest, true),
        Some("rig" | "animate") => rig(cfg, rest),
        Some("tool" | "tools") => tool(rest),
        Some("flow-q8") if rest.len() == 2 => {
            nextsycl_model3d_trellis2::q8::flow_q8(Path::new(&rest[0]), Path::new(&rest[1]), &mut |l| eprintln!("{l}")).map_err(|e| e.0)
        }
        Some("check") => check(cfg, rest),
        Some("serve") => serve(cfg, rest, false),
        Some("start") => SERVED.start(cfg, rest, |d| serve(cfg, rest, d)),
        Some("ps") => SERVED.ps(cfg, rest),
        Some("stop") => SERVED.stop(cfg, rest),
        Some("logs") => SERVED.logs(cfg, rest),
        _ => Err(USAGE.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct3d_matches_batches_before_loading_and_protects_inputs() {
        let base = std::env::temp_dir();
        std::fs::create_dir_all(&base).unwrap();
        let dir = base.join(format!("nextsycl-direct3d-matching-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        for sub in ["rgb", "guide", "mesh", "paint", "out"] {
            std::fs::create_dir(dir.join(sub)).unwrap();
        }
        for p in ["rgb/cup.v2.PNG", "rgb/book.jpg", "guide/book.webp", "guide/cup.v2.jpg",
                  "mesh/book.obj", "paint/book.png", "paint/cup.v2.jpeg"] {
            std::fs::write(dir.join(p), []).unwrap();
        }
        let path = |p: &str| dir.join(p).display().to_string();
        let pics = [path("rgb"), path("guide")];
        let args = ["--mesh".to_string(), path("mesh"), "--texture-image".to_string(), path("paint")];
        let plan = || direct_jobs(&args, &pics, &dir.join("out"), true, false);
        assert!(plan().unwrap_err().contains("missing matching mesh"));
        std::fs::write(dir.join("mesh/cup.v2.ply"), []).unwrap();
        let jobs = plan().unwrap();
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].pictures, ["rgb/book.jpg", "guide/book.webp", "paint/book.png"].map(|p| dir.join(p)));
        assert_eq!(jobs[1].mesh, Some(dir.join("mesh/cup.v2.ply")));
        assert_eq!(jobs[1].output, dir.join("out/cup.v2.glb"));
        let no_guide = direct_jobs(&args, &pics[..1], &dir.join("out"), true, false).unwrap();
        assert_eq!(no_guide[0].pictures[0], no_guide[0].pictures[1]);
        let paint = direct_jobs(&args, &pics[..1], &dir.join("out"), true, true).unwrap();
        assert_eq!(paint[1].pictures, [dir.join("paint/cup.v2.jpeg")]);
        assert!(direct_jobs(&args, &pics, &dir.join("out"), false, false).is_err());
        assert!(direct_jobs(&[], &[path("rgb/book.jpg")], &dir.join("new.obj"), true, false).is_err());
        assert!(direct_jobs(&[], &[path("rgb/book.jpg")], &dir.join("mesh/book.obj"), false, false).is_err());
        std::fs::write(dir.join("out/cup.v2.glb"), b"original").unwrap();
        assert!(plan().unwrap_err().contains("already exists"));
        assert_eq!(std::fs::read(dir.join("out/cup.v2.glb")).unwrap(), b"original");
        std::fs::write(dir.join("rgb/book.png"), []).unwrap();
        assert!(plan().unwrap_err().contains("more than one"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn files_are_told_from_options() {
        let a: Vec<String> = ["a.png", "--seed", "4", "b.png:back", "--texture", "c.png", "--out", "x.glb"].iter().map(|s| s.to_string()).collect();
        assert_eq!(positional(&a), vec!["a.png", "b.png:back", "c.png"]);
        // an engine flag takes no value before another option or at the end; one with a value (or NAME=VALUE) keeps it
        let a: Vec<String> = ["a.png", "--opt-naf", "--out", "x.glb", "--opt-fov", "30", "b.png", "--opt-max-tokens=9", "c.png", "--opt-profile"]
            .iter().map(|s| s.to_string()).collect();
        assert_eq!(positional(&a), vec!["a.png", "b.png", "c.png"]);
    }
}
