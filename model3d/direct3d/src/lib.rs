//! Direct3D-V3. See reference/direct3d for provenance and numerical checks.
pub mod bench;
mod dino;
mod ffi;
mod peak;
pub use dino::compare_dino;
mod dit;
pub use dit::compare;
pub mod mesh;
pub mod surface;
pub mod vecshape;
mod w;
use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{Dt, Nsd};
use std::sync::Arc;

struct Ctx {
    gpu: Arc<Gpu>,
    nsd: Nsd,
    k: ffi::K,
}
impl Ctx {
    fn new(gpu: &Arc<Gpu>) -> Result<Self> {
        Ok(Self {
            gpu: gpu.clone(),
            nsd: Nsd::new(gpu)?,
            k: ffi::K::new(gpu)?,
        })
    }
    fn cast(&self, x: &DevBuf, from: Dt, to: Dt) -> Result<DevBuf> {
        let y = DevBuf::new(
            &self.gpu,
            x.len / (if from == Dt::F32 { 4 } else { 2 }) * (if to == Dt::F32 { 4 } else { 2 }),
        )?;
        self.k.convert(x, from, &y, to)?;
        Ok(y)
    }
}
/// Check the 16-bit conversion and deterministic linear paths without model weights.
pub fn selftest(gpu: &Arc<Gpu>) -> Result<()> {
    let cx = Ctx::new(gpu)?;
    let expected = [-1., 0., 0.5, 2.];
    let x = DevBuf::from_f32(gpu, &expected)?;
    for dt in [Dt::F16, Dt::BF16] {
        let low = cx.cast(&x, Dt::F32, dt)?;
        let product = DevBuf::new(gpu, 8)?;
        let bias = DevBuf::from_f32(gpu, &[1., -1.])?;
        cx.k.linear(&low, dt, &low, [2, 2], Some(&bias), &product)?;
        if cx.cast(&product, dt, Dt::F32)?.to_f32()? != [2., -1.5, 0.5, 3.25] {
            return Err(Error("Direct3D linear self-test failed".into()));
        }
        let recovered = cx.cast(&low, dt, Dt::F32)?;
        if recovered.to_f32()? != expected {
            return Err(Error("Direct3D conversion self-test failed".into()));
        }
    }
    Ok(())
}
mod prep;
use nextsycl_diffusion::{torch_rng::Mt19937, Picture};
use nextsycl_model3d::{
    Abilities, At, Defaults, EngineOption, LoadOptions, Mesh, MeshRequest, Model3dEngine,
    Model3dKind, ModelFiles, Step, Texture,
};
use std::{path::Path, time::Instant};

pub const ARCH: &str = "direct3d-v3";
pub const ROLES: &[&str] = &[
    "dino",
    "shape512?",
    "shape1024?",
    "shape1536?",
    "albedo?",
    "dino2?",
    "vecdit?",
    "vecvae?",
    "remover?",
    "editor-transformer?",
    "editor-transformer-2?",
    "editor-text-encoder?",
    "editor-vae?",
    "editor-tokenizer?",
];
const fn opt(name: &'static str, value: &'static str, help: &'static str) -> EngineOption {
    EngineOption {
        name,
        value,
        help,
        env: "",
        at: At::Request,
    }
}
pub const OPTIONS: &[EngineOption] = &[
    opt(
        "enhance",
        "off|normal|clay",
        "Optional Qwen-Image 2.1 Turbo research editor",
    ),
    opt(
        "mode",
        "cascade|single|texture",
        "Run all stages through the resolution, one stage only, or paint an existing mesh",
    ),
    opt(
        "max-tokens",
        "N",
        "Maximum geometry patches per stage (180000)",
    ),
    opt("time-shift", "X", "Positive SDF flow time shift (1)"),
    opt(
        "mc-threshold",
        "X",
        "Isosurface level (0.1 at 512, 0 otherwise)",
    ),
    opt("clamp-min", "X", "Lower clean SDF clamp (-1)"),
    opt("clamp-max", "X", "Upper clean SDF clamp (1)"),
    opt("steps-512", "N", "512 step count"),
    opt("cfg-512", "X", "512 guidance"),
    opt("steps-1024", "N", "1024 step count"),
    opt("cfg-1024", "X", "1024 guidance"),
    opt("steps-1536", "N", "1536 step count"),
    opt("cfg-1536", "X", "1536 guidance"),
    opt("texture-steps", "N", "Albedo step count (15)"),
    opt("texture-cfg", "X", "Albedo guidance (2)"),
    opt("texture-time-shift", "X", "Albedo time shift (2)"),
    opt("no-simplify", "", "Keep all extracted triangles"),
    opt(
        "vecshape-cells",
        "N",
        "Uniform grid cells per axis, 64..512 (160)",
    ),
    opt("vecshape-steps", "N", "VecShape steps (50)"),
    opt("vecshape-latents", "N", "VecShape latent count (4096)"),
    opt("vecshape-cfg", "X", "VecShape guidance (5)"),
];
pub fn kind() -> Model3dKind {
    Model3dKind {
        archs: &[ARCH],
        name: "Direct3D-V3 (VecShape, aligned mesh refinement, optional albedo)",
        roles: ROLES,
        load,
        options: OPTIONS,
    }
}
/// The program composes the two engines. The model crate stays independent of
/// the image contract. The editor borrows this queue and is dropped before DINO.
pub type Editor = fn(
    &Arc<Gpu>,
    &ModelFiles,
    &Texture,
    &str,
    u64,
    &mut dyn FnMut(usize, usize) -> Result<()>,
) -> Result<Texture>;
struct Direct {
    editor: Option<Editor>,
    gpu: Arc<Gpu>,
    files: ModelFiles,
    seconds: f64,
    stats: std::sync::Mutex<Vec<String>>,
}
fn load(
    files: &ModelFiles,
    gpus: &[Arc<Gpu>],
    _: &LoadOptions,
    log: &mut dyn FnMut(String),
) -> Result<Box<dyn Model3dEngine>> {
    load_with_editor(files, gpus, None, log)
}
pub fn load_with_editor(
    files: &ModelFiles,
    gpus: &[Arc<Gpu>],
    editor: Option<Editor>,
    log: &mut dyn FnMut(String),
) -> Result<Box<dyn Model3dEngine>> {
    let start = Instant::now();
    let editor = editor.filter(|_| files.contains_key("editor-transformer"));
    let [gpu] = gpus else {
        return Err(Error("Direct3D requires one GPU".into()));
    };
    let gpu = gpu.clone();
    let dino = w::St::open(files.get("dino").ok_or("Missing DINOv3 ViT-H+/16")?)?;
    if !["", "model."]
        .iter()
        .any(|pre| dino.has(&format!("{pre}layer.31.mlp.gate_proj.weight")))
    {
        return Err("Expected DINOv3 ViT-H+/16".into());
    }
    let mut depth = None;
    for (role, res) in [
        ("shape512", 512),
        ("shape1024", 1024),
        ("shape1536", 1536),
        ("albedo", 1024),
    ] {
        if let Some(file) = files.get(role) {
            let config = dit::inspect(file, res, role == "albedo")?;
            if depth.is_some_and(|d| d != config.depth) {
                return Err("Cannot mix Direct3D 1.0 and 1.1 stages".into());
            }
            depth = Some(config.depth);
            log(format!(
                "Direct3D {role} {} blocks, {} voxel channels",
                config.depth, config.pixels
            ));
        }
    }
    if depth.is_none() {
        return Err("Direct3D needs a geometry or albedo checkpoint".into());
    }
    Ok(Box::new(Direct {
        editor,
        gpu,
        stats: Default::default(),
        files: files.clone(),
        seconds: start.elapsed().as_secs_f64(),
    }))
}
fn parse<T: std::str::FromStr>(req: &MeshRequest, k: &str, default: T) -> Result<T> {
    req.extra.get(k).map_or(Ok(default), |v| {
        v.parse().map_err(|_| Error(format!("Invalid {k}")))
    })
}
impl Direct {
    fn file(&self, role: &str) -> Result<&Path> {
        self.files.get(role).map(|p| p.as_path()).ok_or_else(|| {
            Error(format!(
                "Direct3D requires the {role} file for this request"
            ))
        })
    }
    fn foreground(&self, img: &Texture, remove: bool) -> Result<(Picture, bool)> {
        if img.width == 0
            || img.height == 0
            || img.width.max(img.height) > 16384
            || img.rgba.len() != img.width as usize * img.height as usize * 4
        {
            return Err("Invalid Direct3D input image".into());
        }
        let pic = Picture {
            width: img.width,
            height: img.height,
            channels: 4,
            data: img.rgba.clone(),
        };
        if remove && img.rgba.as_chunks::<4>().0.iter().all(|v| v[3] == 255) {
            let remover = nextsycl_remover::Remover::load(self.file("remover")?, &self.gpu)?;
            return Ok((remover.cut_out(&pic)?, true));
        }
        Ok((pic, false))
    }
    fn encode(&self, cx: &Ctx, cut: &Picture, res: usize, texture: bool) -> Result<Vec<f32>> {
        let x = prep::prepare(cut, res, texture)?;
        let model = dino::Dino::load(&w::St::open(self.file("dino")?)?, cx)?;
        let features = model.encode(cx, &x, res)?;
        if !features.iter().all(|v| v.is_finite()) {
            return Err("Non-finite DINOv3 features".into());
        }
        Ok(features)
    }
}
impl Model3dEngine for Direct {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn abilities(&self) -> Abilities {
        let has = |r| self.files.contains_key(r);
        let refine = has("shape512") || has("shape1024") || has("shape1536");
        Abilities {
            generate: refine && has("dino2") && has("vecdit") && has("vecvae"),
            refine,
            views: 3,
            texture: has("albedo"),
            ..Default::default()
        }
    }
    fn defaults(&self) -> Defaults {
        Defaults {
            resolution: 1024,
            steps: 15,
            cfg: 4.,
            faces: 2_000_000,
            texture_size: 2048,
            ..Default::default()
        }
    }
    fn mesh_reader(&self) -> fn(&[u8]) -> std::result::Result<Mesh, String> {
        |bytes| mesh::read(bytes).map_err(|e| e.0)
    }
    fn glb_writer(&self) -> fn(&Mesh) -> std::result::Result<Vec<u8>, String> {
        |m| mesh::write(m, "glb").map_err(|e| e.0)
    }
    fn load_seconds(&self) -> f64 {
        self.seconds
    }
    fn options(&self) -> &'static [EngineOption] {
        if self.editor.is_some() {
            OPTIONS
        } else {
            &OPTIONS[1..]
        }
    }
    fn report(&self) -> Vec<String> {
        self.stats.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    fn generate(
        &self,
        req: &MeshRequest,
        progress: &mut dyn FnMut(Step) -> Result<()>,
    ) -> Result<Mesh> {
        let start = Instant::now();
        let mut stats = Vec::new();
        let peak = peak::Peak::new(&self.gpu);
        let mut report = |phase, at: usize, of: usize| {
            progress(Step {
                phase,
                at: at as u32,
                of: of as u32,
                seconds: start.elapsed().as_secs_f64(),
            })
        };
        let d = self.defaults();
        let mode = req
            .extra
            .get("mode")
            .map(String::as_str)
            .unwrap_or("cascade");
        let res = req.resolution.unwrap_or(d.resolution) as usize;
        let paint = mode == "texture";
        let texture = paint || req.texture;
        if !matches!(mode, "cascade" | "single" | "texture") || !matches!(res, 512 | 1024 | 1536) {
            return Err(
                "Choose cascade, single or texture and resolution 512, 1024 or 1536".into(),
            );
        }
        let size = req.texture_size.unwrap_or(d.texture_size);
        let steps = req.steps.unwrap_or(d.steps) as usize;
        let budget = parse(req, "max-tokens", 180000usize)?;
        let simplify = !matches!(
            req.extra.get("no-simplify").map(String::as_str),
            Some("1" | "true")
        );
        let faces = req.faces.unwrap_or(d.faces);
        if budget == 0
            || (!paint && simplify && faces < 10000)
            || (texture && !(2048..=4096).contains(&size))
        {
            return Err(
                "Use positive max-tokens, at least 10000 faces and texture size 2048..4096".into(),
            );
        }
        if !(1..=3).contains(&req.views.len())
            || (paint && req.mesh.is_none())
            || (!texture && req.views.len() == 3)
        {
            return Err("Supply RGB, optional aligned geometry guide, optional albedo reference. Texture-only mode needs a mesh.".into());
        }
        let mut passes = Vec::new();
        for r in [512usize, 1024, 1536] {
            if paint || r > res || (mode == "single" && r != res) {
                continue;
            }
            let sampling = dit::Sampling {
                steps: parse(req, &format!("steps-{r}"), steps)?,
                guidance: parse(req, &format!("cfg-{r}"), req.cfg.unwrap_or(d.cfg))?,
                time_shift: parse(req, "time-shift", 1.)?,
                clamp: [parse(req, "clamp-min", -1.)?, parse(req, "clamp-max", 1.)?],
            };
            sampling.times()?;
            let level = parse(req, "mc-threshold", if r == 512 { 0.1f32 } else { 0. })?;
            if !level.is_finite() {
                return Err("Invalid mc-threshold".into());
            }
            passes.push((r, self.file(&format!("shape{r}"))?, sampling, level));
        }
        let albedo = dit::Sampling {
            steps: parse(req, "texture-steps", 15)?,
            guidance: parse(req, "texture-cfg", 2.)?,
            time_shift: parse(req, "texture-time-shift", 2.)?,
            clamp: [-1., 1.],
        };
        if texture {
            self.file("albedo")?;
            albedo.times()?;
        }
        let rgb = &req.views[0].image;
        let edit = match req
            .extra
            .get("enhance")
            .map(String::as_str)
            .unwrap_or("off")
        {
            "off" => None,
            mode @ ("normal" | "clay") => {
                if paint || req.views.get(1).is_some_and(|v| v.image.rgba != rgb.rgba) {
                    return Err(
                        "Use enhancement with RGB and geometry, without a separate guide".into(),
                    );
                }
                Some((
                    self.editor
                        .ok_or("Use the Direct3D Qwen research variant for enhancement")?,
                    mode,
                ))
            }
            _ => return Err("enhance must be off, normal or clay".into()),
        };
        let remove = req.remove_background.unwrap_or(true);
        let mut coarse = if let Some(m) = &req.mesh {
            m.validate().map_err(Error)?;
            m.clone()
        } else {
            let cfg = vecshape::Config {
                cells: parse(req, "vecshape-cells", 160)?,
                steps: parse(req, "vecshape-steps", 50)?,
                latents: parse(req, "vecshape-latents", 4096)?,
                guidance: parse(req, "vecshape-cfg", 5.)?,
                seed: req.seed,
                target_faces: None,
            };
            if cfg.steps > 1000 || !(1..=16384).contains(&cfg.latents) {
                return Err("VecShape supports 1..1000 steps and 1..16384 latents".into());
            }
            let path = |role| {
                self.file(role)?
                    .to_str()
                    .ok_or_else(|| Error("VecShape requires UTF-8 weight paths".into()))
            };
            let files = [path("dino2")?, path("vecdit")?, path("vecvae")?];
            let (cut, seg) = self.foreground(rgb, remove)?;
            vecshape::generate(&self.gpu, files, &cut, seg, &cfg, &mut |i, n| {
                report("vecshape", i, n)
            })?
        };
        let edited = if let Some((editor, mode)) = edit {
            report("enhance", 0, 8)?;
            Some(editor(
                &self.gpu,
                &self.files,
                rgb,
                mode,
                req.seed,
                &mut |a, b| report("enhance", a, b),
            )?)
        } else {
            None
        };
        let cx = Ctx::new(&self.gpu)?;
        if !paint {
            let guide = edited
                .as_ref()
                .unwrap_or_else(|| req.views.get(1).map_or(rgb, |v| &v.image));
            let (cut, _) = self.foreground(guide, remove)?;
            let mut rng = Mt19937::new(req.seed);
            for (r, file, sampling, level) in passes {
                report("voxels", 0, r)?;
                let coords = surface::mesh_patches(&coarse, r, 8, budget)?;
                stats.push(format!("Direct3D {r} geometry, {} patches", coords.len()));
                report("image", 0, r)?;
                let context = self.encode(&cx, &cut, r, false)?;
                cx.nsd.trim()?;
                report("shape", 0, sampling.steps)?;
                let sdf = dit::Stage::load(&cx, file, r, false, &coords)?.sample(
                    &context,
                    &sampling,
                    &mut rng,
                    None,
                    &mut |i| report("shape", i, sampling.steps),
                )?;
                cx.nsd.trim()?;
                report("mesh", 0, r)?;
                coarse = surface::extract(&sdf, &coords, r, 8, level)?;
                report("mesh", r, r)?;
            }
            coarse = nextsycl_model3d::finish(coarse, simplify.then_some(faces));
        }
        if texture {
            let image = req.views.get(2).map_or(rgb, |v| &v.image);
            let (cut, _) = self.foreground(image, remove)?;
            report("image", 0, 1024)?;
            let context = self.encode(&cx, &cut, 1024, true)?;
            cx.nsd.trim()?;
            let surface = surface::Surface::new(&coarse, 1024)?;
            let packed = dit::Packed::new(&surface.coords, 1024)?;
            stats.push(format!(
                "Direct3D albedo, {} patches and {} surface cells",
                packed.coords.len(),
                surface.coords.len()
            ));
            report("texture", 0, albedo.steps)?;
            let values = dit::Stage::load(&cx, self.file("albedo")?, 1024, true, &packed.coords)?
                .sample(
                &context,
                &albedo,
                &mut Mt19937::new(req.seed),
                Some(&packed.occupied),
                &mut |i| report("texture", i, albedo.steps),
            )?;
            let colors = packed.colors(&values)?;
            report("bake", 0, 1)?;
            coarse = mesh::bake(&coarse, &surface, &colors, size)?;
            report("bake", 1, 1)?;
        }
        coarse.validate().map_err(Error)?;
        stats.push(format!(
            "Direct3D sampled device peak {:.2} GiB",
            peak.gib()
        ));
        *self.stats.lock().unwrap_or_else(|e| e.into_inner()) = stats;
        Ok(coarse)
    }
}
