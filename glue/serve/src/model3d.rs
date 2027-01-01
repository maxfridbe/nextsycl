//! The 3D server: one 3D engine (`nextsycl_model3d::Model3dEngine`) over HTTP, and with `wfe` a web page that drives
//! it (a viewer of what it made).
//!
//! Every route but the page's and /health is internal (docs/api-standard.md): the front door calls it, the page reaches
//! it through the door's /open/<id>/. The answers link files by the door's public (deprecated) /v1/model3d/files/<f>;
//! this server serves them at /internal_api/files/<f>.
//!
//! ```text
//!   POST /internal_api/model3d/generate a mesh from pictures: {image (PNG / JPEG / WebP as base64 or a data: URL) | images
//!                                 [{image, side}] (several views of the object), texture (bool), seed, steps, cfg,
//!                                 resolution, faces, texture_size, remove_background (bool), options {NAME: value},
//!                                 response_format: glb (the file) | url (JSON with its link)}; a splatting model
//!                                 (abilities.splats: Budget3D-Idol) answers with 3D Gaussian splats, a PLY (response_format
//!                                 ply, or url); with mesh (GLB / OBJ, base64 or a data: URL) | file (a GLB made here) it
//!                                 paints that mesh (abilities.texture) or refines it (abilities.refine: Hi3D)
//!   POST /internal_api/model3d/rig a mesh rigged (a skeleton and skin weights) or animated (prompt: the motion):
//!                                 {mesh (GLB or OBJ, base64 / a data: URL) | file (a GLB made here), prompt, frames,
//!                                 fps, seed, steps, cfg, options, response_format}
//!   GET  /internal_api/files/<f>  a GLB or a PLY (splats) made here (and its picture, <f>.png; its settings, <f>.json)
//!   POST /internal_api/cancel              stops the request running (between steps)
//!   GET  /internal_api/v1/models, /health
//!   GET  /internal_api/info                the model, what it does, its defaults, its options
//!   GET  /internal_api/progress            the request running: its phase, how far, seconds
//!   GET  /internal_api/history             the meshes in the output directory, newest first (read from it each time)
//!   GET  /internal_api/gpu                 the card: VRAM, power, temperatures
//!   GET  /, /ui/..., /static/...  the web front end (--wfe: wfe/model3d, built into dist/wfe)
//! ```
//!
//! One request runs at a time (one engine on its GPU); the others wait their turn.

use std::collections::VecDeque;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use nextsycl_core::Gpu;
use nextsycl_model3d::{MeshRequest, Model3dEngine, RigRequest, View};
use serde_json::{json, Value};

use crate::http::{self, Conn};
use crate::page::Cx;
use crate::serve::cors_headers;
use crate::telemetry::Telemetry;

pub mod routes;

/// The 3D server's routes, described (`nextsycl gen-api`: wfe/model3d's client, docs/api/model3d.openapi.yml)
pub fn route_infos() -> Vec<rpcgen::RouteInfo> {
    routes::infos()
}

/// Sets the progress back to not busy when dropped
struct Idle<'a>(&'a Mutex<Value>);

impl Drop for Idle<'_> {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = json!({"busy": false});
    }
}

pub struct Model3dServer {
    /// the model id clients name
    pub model: String,
    /// where meshes are saved (and served from); none: only returned
    pub out_dir: Option<PathBuf>,
    /// the built front ends (dist/wfe); none: no page
    pub wfe: Option<PathBuf>,
    pub cors: Vec<String>,
    gpu: Arc<Gpu>,
    tele: Arc<Telemetry>,
    engine: Mutex<Box<dyn Model3dEngine>>,
    /// the loaded engine's arch, read once: the engine is locked for a whole request and the page must not wait for it
    arch: &'static str,
    mesh_reader: fn(&[u8]) -> Result<nextsycl_model3d::Mesh, String>,
    glb_writer: fn(&nextsycl_model3d::Mesh) -> Result<Vec<u8>, String>,
    progress: Mutex<Value>,
    waiting: AtomicUsize,
    cancel: crate::cancel::Cancel,
    history: Mutex<VecDeque<Value>>,
    /// ends the process after an idle stretch (`--idle-exit`; none: never)
    pub idle: Option<&'static crate::idle::Idle>,
    /// when its model finished loading (Unix seconds): /api/info's `loaded_at`
    loaded_at: f64,
}

fn f(x: f32) -> Value {
    json!(((x as f64) * 1e4).round() / 1e4)
}

/// A request's engine options as given back: a number as a number, true / false as booleans, else the text
fn options_json(given: &nextsycl_core::options::Given) -> Value {
    given.iter().map(|(k, v)| {
        let t = v.trim();
        let val = match t {
            "true" => json!(true),
            "false" => json!(false),
            _ => t.parse::<f64>().ok().filter(|x| x.is_finite()).map_or_else(|| json!(v), |x| json!(x)),
        };
        (k.clone(), val)
    }).collect::<serde_json::Map<String, Value>>().into()
}

/// The camera a splatting model says the picture was seen from ([yaw, pitch, radius, fov], Idol's decode_camera), with
/// where that puts it in the PLY's own frame. Idol's camera frame is z up: camera x, y, z are the PLY's x, z and -y
/// (the PLY's up is -y), found by fitting the picture's silhouette to the splats seen from each axis mapping. yaw and
/// pitch: radians, the camera at radius * (cos pitch sin yaw, cos pitch cos yaw, sin pitch) in that frame, looking at
/// the origin; fov: the vertical field of view, degrees; radius 1000: Idol's orthographic camera (a half height of
/// 1000 tan(fov / 2))
fn camera_json(c: [f32; 4]) -> Value {
    let [yaw, pitch, radius, fov] = c;
    let eye = [radius * pitch.cos() * yaw.sin(), -radius * pitch.sin(), radius * pitch.cos() * yaw.cos()];
    let ortho = radius >= 999.0;
    json!({"yaw": yaw, "pitch": pitch, "radius": radius, "fov": fov,
           "projection": if ortho { "orthographic" } else { "perspective" },
           "half_height": if ortho { json!(radius * (fov.to_radians() / 2.0).tan()) } else { Value::Null },
           "eye": eye, "target": [0.0, 0.0, 0.0], "up": [0.0, -1.0, 0.0]})
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn err(m: impl Into<String>) -> Value {
    json!({"error": {"message": m.into(), "type": "invalid_request_error"}})
}

/// A file name made here: letters, digits, - _ . and no way out of the directory
fn safe(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) && !name.contains("..")
}

/// What a result file is, by its extension: a mesh (glb) or splats (ply)
pub fn result_kind(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()? {
        "glb" => Some("mesh"),
        "ply" => Some("splats"),
        _ => None,
    }
}

/// A result's history entry (a mesh's GLB or splats' PLY): its settings (the sidecar <name>.json), its links
pub fn entry(glb: &Path) -> Option<Value> {
    let name = glb.file_name()?.to_string_lossy().into_owned();
    let mut e: Value = std::fs::read(glb.with_extension("json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| json!({}));
    e["url"] = json!(format!("/v1/model3d/files/{name}"));
    e["kind"] = json!(result_kind(glb)?);
    if glb.with_extension("png").is_file() {
        let stem = glb.file_stem()?.to_string_lossy().into_owned();
        e["picture"] = json!(format!("/v1/model3d/files/{stem}.png"));
    }
    e["bytes"] = json!(std::fs::metadata(glb).ok()?.len());
    if e.get("created").is_none() {
        e["created"] = json!(std::fs::metadata(glb).ok()?.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_secs());
    }
    Some(e)
}

/// The results (meshes and splats) in `dir` that `keep` accepts, newest first (200 at most: the filter runs before the cut, so a
/// model's own are not pushed out by other models' files in the shared directory)
fn earlier_by(dir: &Path, keep: &dyn Fn(&Value) -> bool) -> VecDeque<Value> {
    let mut files: Vec<(SystemTime, PathBuf)> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter(|e| result_kind(&e.path()).is_some())
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    files.sort_by_key(|f| std::cmp::Reverse(f.0));
    files.into_iter().filter_map(|(_, p)| entry(&p)).filter(|e| keep(e)).take(200).collect()
}

/// The meshes and splats already in `dir`, newest first
pub fn earlier(dir: &Path) -> VecDeque<Value> {
    earlier_by(dir, &|_| true)
}

/// Whether a result's settings say `model` made it (older files say none: nobody's)
fn made_by(e: &Value, model: &str) -> bool {
    e.get("model").and_then(Value::as_str) == Some(model)
}

/// The results in `dir` made by `model`, newest first: a model's page shows its own history only (user 2026-12-11), not every 3D
/// model's from the shared folder
pub fn earlier_of(dir: &Path, model: &str) -> VecDeque<Value> {
    earlier_by(dir, &|e| made_by(e, model))
}

/// Every mesh in `dir`, whoever made it, newest first: what a page's mesh input (a rigger's, a painter's, a refiner's, an animator's)
/// picks from
pub fn meshes_in(dir: &Path) -> VecDeque<Value> {
    earlier_by(dir, &|e| e["kind"] == "mesh")
}

/// The page's app (a directory of dist/wfe) for the loaded engine's arch: one page a model (user 2026-12-11), each with that model's
/// controls and nothing else; an arch without a page of its own gets the generic one
fn page_app(arch: &str) -> &'static str {
    match arch {
        "trellis2" => "trellis2",
        "pixal3d" => "pixal3d",
        // 2.1 and 2mini-turbo take the same inputs (the shape's; 2.1 with its paint model also the texture's, and a mesh to paint)
        "hunyuan3d-2.1" | "hunyuan3d-2mini" => "hunyuan3d",
        "hunyuan3d-2.1-paint" => "hunyuan3dpaint",
        "budget3d-idol" => "budget3d",
        "hi3d" => "hi3d",
        "direct3d-v3" => "direct3d",
        "rignet" => "rignet",
        "unirig" => "unirig",
        "skintokens" => "skintokens",
        "animateanymesh" => "animateanymesh",
        "unimate" => "unimate",
        _ => "model3d",
    }
}

impl Model3dServer {
    pub fn new(model: String, gpu: Arc<Gpu>, engine: Box<dyn Model3dEngine>, out_dir: Option<PathBuf>, wfe: Option<PathBuf>, cors: Vec<String>)
               -> Result<Model3dServer, String> {
        if let Some(d) = &out_dir {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
            crate::media::allow_root(d);
        }
        if let Some(w) = &wfe {
            if !crate::wfe::exists(w, "model3d/index.html") {
                return Err(format!("{}: no web front end built there (./build.sh wfe)", w.display()));
            }
        }
        let tele = Telemetry::start(std::slice::from_ref(&gpu.pci));
        let history = Mutex::new(out_dir.as_deref().map(|d| earlier_of(d, &model)).unwrap_or_default());
        let arch = engine.arch();
        Ok(Model3dServer { model, out_dir, wfe, cors, gpu, tele, arch, mesh_reader: engine.mesh_reader(), glb_writer: engine.glb_writer(), engine: Mutex::new(engine), progress: Mutex::new(json!({"busy": false})),
                           idle: None, loaded_at: crate::idle::wall(), waiting: AtomicUsize::new(0), cancel: Default::default(), history })
    }

    /// Answers on `addr` until the process ends
    pub fn run(self: Arc<Self>, addr: &str) -> Result<(), String> {
        let l = TcpListener::bind(addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
        if let Some(i) = self.idle {
            // (its countdown runs from the load, not from the start of the process)
            i.touch();
            let me = self.clone();
            i.watch("nextsycl model3d", Box::new(move || {
                me.waiting.load(Ordering::Relaxed) > 0 || me.progress.lock().map(|p| p["busy"] == true).unwrap_or(true)
            }));
        }
        eprintln!("nextsycl model3d: {} on http://{addr}/v1/model3d/{{generate,rig}}{}", self.model,
                  if self.wfe.is_some() { format!(" and http://{addr}/ (the web front end)") } else { String::new() });
        for c in l.incoming().flatten() {
            let me = self.clone();
            std::thread::spawn(move || me.handle(Conn::Tcp(c)));
        }
        Ok(())
    }

    fn handle(&self, mut s: Conn) {
        let req = match http::read_request(&mut s) {
            Ok(r) if r.method == "POST" || r.path == "/" => {
                if let Some(i) = self.idle {
                    i.touch();
                }
                r
            }
            Ok(r) => r,
            Err(e) => return http::respond(&mut s, 400, &err(e)),
        };
        let cors = cors_headers(req.origin.as_deref(), &self.cors);
        let mut cx = Cx { s, req, cors };
        if cx.req.method == "OPTIONS" {
            let h = "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";
            return cx.bytes(204, "text/plain", b"", h);
        }
        if self.wfe.is_some() && cx.req.method == "GET" {
            let p = cx.req.path.clone();
            if p == "/" || p == "/index.html" {
                return self.page(&mut cx.s, &cx.cors);
            }
            if p.starts_with("/ui/") || p.starts_with("/static/") {
                return self.asset(&mut cx.s, &p, &cx.cors);
            }
        }
        // the API: what routes.rs declares
        if !crate::page::serve(routes::table(), self, &mut cx, routes::fail) {
            let m = format!("no route {} {}", cx.req.method, cx.req.path);
            cx.json(404, &err(m));
        }
    }

    fn page(&self, s: &mut Conn, cors: &str) {
        let root = self.wfe.as_ref().expect("checked by the route");
        // the model's own page; a build without it (an older dist/wfe) gets the generic one
        let app = Some(page_app(self.arch)).filter(|a| crate::wfe::exists(root, &format!("{a}/index.html"))).unwrap_or("model3d");
        let dir = root.join(app);
        match (crate::wfe::text(root, &format!("{app}/index.html")), crate::wfe::text(root, &format!("{app}/style.css"))) {
            (Some(h), Some(c)) => http::respond_bytes(s, 200, "text/html; charset=utf-8", h.replace("__CSS__", &c).as_bytes(),
                                                  &format!("{cors}Cache-Control: no-cache\r\n")),
            _ => http::respond_with(s, 500, &err(format!("{}: the page is not built (./build.sh wfe)", dir.display())), cors),
        }
    }

    fn asset(&self, s: &mut Conn, path: &str, cors: &str) {
        let root = self.wfe.as_ref().expect("checked by the route");
        let rel = path.strip_prefix("/ui/").unwrap_or(path.trim_start_matches('/'));
        if rel.split('/').any(|c| c == ".." || c.is_empty()) {
            return http::respond_with(s, 404, &err("no such file"), cors);
        }
        match crate::wfe::read(root, rel).ok_or(()) {
            Ok(b) => http::respond_bytes(s, 200, http::content_type(rel), &b, &format!("{cors}Cache-Control: no-cache\r\n")),
            Err(_) => http::respond_with(s, 404, &err(format!("no file {rel}")), cors),
        }
    }

    fn gpu_json(&self) -> Value {
        let (total, free) = self.gpu.memory().unwrap_or((0, None));
        let used = free.map(|f| total.saturating_sub(f)).unwrap_or(0);
        let r = self.tele.readings().first().copied().unwrap_or_default();
        json!({"name": self.gpu.name, "vram_used_mb": used >> 20, "vram_total_mb": total >> 20,
               "power_w": r.watts, "temp_pkg": r.temp_c, "temp_vram": r.vram_c})
    }

    fn info(&self) -> Value {
        let Ok(e) = self.engine.try_lock() else {
            return json!({"model": self.model, "busy": true});
        };
        let (a, d) = (e.abilities(), e.defaults());
        json!({
            "model": self.model, "arch": e.arch(), "wfe": self.wfe.is_some(),
            "abilities": {"generate": a.generate, "texture": a.texture, "views": a.views, "rig": a.rig, "animate": a.animate, "splats": a.splats,
                          "refine": a.refine},
            "defaults": {"steps": d.steps, "cfg": f(d.cfg), "resolution": d.resolution, "faces": d.faces, "texture_size": d.texture_size,
                         "frames": d.frames, "fps": f(d.fps)},
            "options": e.options().iter().filter(|o| o.at != nextsycl_core::At::Load)
                .map(|o| json!({"name": o.name, "value": o.value, "help": o.help})).collect::<Vec<_>>(),
            "report": e.report(),
            "saves": self.out_dir.is_some(),
        })
    }

    /// A file made here: the GLB or PLY, its picture (.png) or its settings (.json)
    fn file(&self, s: &mut Conn, name: &str, cors: &str) {
        let kind = match name.rsplit('.').next() {
            Some("glb") => "model/gltf-binary",
            Some("ply") => PLY,
            Some("png") => "image/png",
            Some("json") => "application/json",
            _ => "",
        };
        let b = match (&self.out_dir, safe(name) && !kind.is_empty()) {
            (Some(d), true) => std::fs::read(d.join(name)).ok(),
            _ => None,
        };
        match b {
            Some(b) => http::respond_bytes(s, 200, kind, &b, &format!("{cors}Cache-Control: max-age=31536000, immutable\r\n")),
            None => http::respond_with(s, 404, &err(format!("no file {name}")), cors),
        }
    }

    /// The request's pictures: `image`, or `images` (each a picture or {image, side})
    fn views(b: &Value) -> Result<Vec<(View, Vec<u8>)>, String> {
        let one = |v: &Value, at: &str| -> Result<(View, Vec<u8>), String> {
            let (pic, side) = match v {
                Value::String(s) => (s.clone(), None),
                Value::Object(_) => (v["image"].as_str().ok_or_else(|| format!("{at}: {{image, side}}"))?.to_string(), v["side"].as_str().map(str::to_string)),
                _ => return Err(format!("{at}: a picture (base64 / a data: URL) or {{image, side}}")),
            };
            let bytes = crate::media::bytes(&pic).map_err(|e| format!("{at}: {e}"))?;
            let image = nextsycl_model3d::read_picture(&bytes).map_err(|e| format!("{at}: {e}"))?;
            Ok((View { image, side }, bytes))
        };
        let mut out = Vec::new();
        if !b["image"].is_null() {
            out.push(one(&b["image"], "image")?);
        }
        for (i, v) in b["images"].as_array().into_iter().flatten().enumerate() {
            out.push(one(v, &format!("images[{i}]"))?);
        }
        Ok(out)
    }

    /// Runs a request: (JSON for response_format url, else none), the result's bytes (a GLB, or a PLY of splats) and
    /// their content type
    fn run_request(&self, rig: bool, b: &Value, base: &str) -> Result<Answered, (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let format = b["response_format"].as_str().unwrap_or("file");
        if !["glb", "ply", "file", "url"].contains(&format) {
            return Err(bad(format!("response_format {format}: glb (a mesh), ply (splats) or url")));
        }
        if format == "url" && self.out_dir.is_none() {
            return Err(bad("response_format url: this server keeps no files (start it with an output directory)".into()));
        }
        let num = |k: &str| b[k].as_f64();
        let seed = match &b["seed"] {
            Value::Number(x) => x.as_u64().ok_or_else(|| bad("seed: a whole number".into()))?,
            Value::Null if self.arch == "direct3d-v3" => 2026,
            _ => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64 % 1_000_000).unwrap_or(7),
        };
        let given: nextsycl_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        // what comes in, read before the engine is taken (a bad picture fails at once)
        let views = if rig { Vec::new() } else { Self::views(b).map_err(bad)? };
        // a mesh given to model3d.generate is painted (the pictures say how), not made - or refined (a model that refines)
        let paint_given = !rig && (b["mesh"].as_str().is_some_and(|m| !m.is_empty()) || b["file"].as_str().is_some_and(|m| !m.is_empty()));
        let mesh_in = if rig || paint_given {
            let bytes = match (b["mesh"].as_str().filter(|m| !m.is_empty()), b["file"].as_str().filter(|m| !m.is_empty())) {
                (Some(m), _) => crate::media::bytes(m).map_err(|e| bad(format!("mesh: {e}")))?,
                (None, Some(f)) => {
                    let f = f.rsplit('/').next().unwrap_or(f);
                    let path = self.out_dir.as_ref().filter(|_| safe(f) && f.ends_with(".glb")).map(|d| d.join(f)).filter(|p| p.is_file())
                        .ok_or_else(|| (404u16, format!("file {f}: no GLB of that name here")))?;
                    std::fs::read(&path).map_err(|e| (500u16, format!("{f}: {e}")))?
                }
                _ => return Err(bad("mesh (a GLB or OBJ, base64 or a data: URL) or file (a GLB made here): required".into())),
            };
            Some((self.mesh_reader)(&bytes).map_err(|e| bad(format!("mesh: {e}")))?)
        } else {
            None
        };
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.lock().unwrap_or_else(|p| p.into_inner());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let a = engine.abilities();
        let extra = if given.is_empty() {
            Default::default()
        } else {
            nextsycl_core::options::resolve(&given, engine.options(), nextsycl_core::At::Request, &self.model).map_err(bad)?;
            nextsycl_core::options::by_name(&given, engine.options())
        };
        let d = engine.defaults();
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        let what = if rig { b["prompt"].as_str().unwrap_or("rig").to_string() } else { format!("{} picture(s)", views.len()) };
        let p = &self.progress;
        *p.lock().unwrap() = json!({"busy": true, "prompt": what, "phase": "start", "at": 0, "of": 1, "seconds": 0});
        // not busy again however this ends: a request refused below (texture on a shape-only model) left the server
        // busy for good and the front door counted it working (2026-10-19)
        let _idle = Idle(p);
        let mut report = |st: nextsycl_model3d::Step| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": what, "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextsycl_core::Error("cancelled".into()));
            }
            Ok(())
        };
        let mut meta = json!({"model": self.model, "arch": engine.arch(), "seed": seed});
        if !rig && a.splats && format == "glb" {
            return Err(bad(format!("{} makes 3D Gaussian splats: response_format ply or url", self.model)));
        }
        if (rig || !a.splats) && format == "ply" {
            return Err(bad(format!("{} makes meshes: response_format glb or url", self.model)));
        }
        let out = if rig {
            if !a.rig && !a.animate {
                return Err(bad(format!("{} makes meshes; it does not rig them (model3d.generate)", self.model)));
            }
            let prompt = b["prompt"].as_str().map(str::to_string).filter(|p| !p.trim().is_empty());
            if a.animate && !a.rig && prompt.is_none() {
                return Err(bad("prompt (the motion, in words): required by an animating model".into()));
            }
            let req = RigRequest { mesh: mesh_in.expect("read above"), seed, prompt: prompt.clone(), frames: num("frames").map(|v| v as u32),
                                   fps: num("fps").map(|v| v as f32), steps: num("steps").map(|v| v as u32), cfg: num("cfg").map(|v| v as f32), extra };
            meta["prompt"] = json!(prompt);
            meta["frames"] = json!(req.frames.unwrap_or(d.frames));
            engine.rig(&req, &mut report).map(|m| Made::Mesh(Box::new(m)))
        } else {
            if a.refine && !a.generate && !paint_given {
                return Err(bad(format!("{} refines a coarse mesh: mesh (a GLB or OBJ) or file (a GLB made here) and a picture of the same object \
                                        (model3d.refine makes the coarse mesh first when none is given)", self.model)));
            }
            if !a.generate && !(paint_given && (a.texture || a.refine)) {
                return Err(bad(format!("{} rigs meshes; it does not make them (model3d.rig)", self.model)));
            }
            if paint_given && !a.texture && !a.refine {
                return Err(bad(format!("{} has no paint model: it cannot paint a mesh (texture)", self.model)));
            }
            if views.is_empty() {
                return Err(bad("image (a picture of the object) or images (several views): required".into()));
            }
            if views.len() > a.views.max(1) as usize {
                return Err(bad(format!("{} pictures: {} takes {} at most", views.len(), self.model, a.views.max(1))));
            }
            let paint_only = self.arch == "direct3d-v3" && extra.get("mode").is_some_and(|m| m == "texture");
            let texture = paint_only || b["texture"].as_bool().unwrap_or(a.texture && self.arch != "direct3d-v3");
            if paint_given && !texture && !a.refine {
                return Err(bad("texture: false with a mesh given leaves nothing to do".into()));
            }
            if texture && !a.texture {
                return Err(bad(format!("texture: {} makes the shape alone (texture: false)", self.model)));
            }
            let req = MeshRequest { views: views.iter().map(|v| v.0.clone()).collect(), mesh: mesh_in, texture, seed, steps: num("steps").map(|v| v as u32),
                                    cfg: num("cfg").map(|v| v as f32), resolution: num("resolution").map(|v| v as u32), faces: num("faces").map(|v| v as u32),
                                    texture_size: num("texture_size").map(|v| v as u32), remove_background: b["remove_background"].as_bool(), extra };
            if !a.splats {
                meta["texture"] = json!(texture);
                meta["resolution"] = json!(req.resolution.unwrap_or(d.resolution));
                meta["faces"] = json!(req.faces.unwrap_or(d.faces));
            }
            meta["steps"] = json!(req.steps.unwrap_or(d.steps));
            meta["cfg"] = f(req.cfg.unwrap_or(d.cfg));
            meta["views"] = json!(views.iter().map(|v| v.0.side.clone()).collect::<Vec<_>>());
            if a.splats {
                meta["options"] = options_json(&req.extra);
                engine.splat(&req, &mut report).map(Made::Splats)
            } else {
                if self.arch == "direct3d-v3" { meta["options"] = options_json(&req.extra); }
                engine.generate(&req, &mut report).map(|m| Made::Mesh(Box::new(m)))
            }
        };
        *p.lock().unwrap() = json!({"busy": false});
        drop(engine);
        let made = out.map_err(|e| crate::engine_status(e, 400))?;
        let (bytes, ext, ctype) = match &made {
            Made::Mesh(mesh) => ((self.glb_writer)(mesh).map_err(|e| (500u16, format!("writing the GLB: {e}")))?, "glb", "model/gltf-binary"),
            Made::Splats(s) => (s.to_ply(), "ply", PLY),
        };
        let took = t0.elapsed().as_secs_f64();
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let created = now();
        meta["took"] = json!(took);
        meta["wh"] = json!(wh);
        meta["created"] = json!(created);
        let (count, count_key) = match &made {
            Made::Mesh(mesh) => {
                meta["triangles"] = json!(mesh.triangles());
                meta["textured"] = json!(mesh.material.as_ref().is_some_and(|m| m.base_color.is_some()));
                meta["rigged"] = json!(mesh.skin.as_ref().map(|s| s.joints.len()));
                meta["animated"] = json!(mesh.animation.as_ref().map(|a| a.frames.len()));
                (mesh.triangles(), "triangles")
            }
            Made::Splats(s) => {
                meta["gaussians"] = json!(s.len());
                meta["camera"] = json!(s.camera.map(camera_json));
                (s.len(), "gaussians")
            }
        };
        let mut answer = None;
        if let Some(dir) = &self.out_dir {
            let name = format!("{created}-{}-{seed}.{ext}", self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_"));
            let path = dir.join(&name);
            std::fs::write(&path, &bytes).map_err(|e| (500u16, format!("{}: {e}", dir.display())))?;
            // the first picture beside it (the gallery shows it), and the settings
            if let Some((_, bytes)) = views.first() {
                if let Ok(t) = nextsycl_model3d::read_picture(bytes).and_then(|t| t.png()) {
                    let _ = std::fs::write(path.with_extension("png"), t);
                }
            }
            let _ = std::fs::write(path.with_extension("json"), serde_json::to_vec_pretty(&meta).unwrap_or_default());
            if let Some(e) = entry(&path) {
                let mut h = self.history.lock().unwrap();
                h.push_front(e.clone());
                h.truncate(200);
                if format == "url" {
                    let mut v = e;
                    v["url"] = json!(format!("{base}/v1/model3d/files/{name}"));
                    if let Some(pic) = v["picture"].as_str().map(str::to_string) {
                        v["picture"] = json!(format!("{base}{pic}"));
                    }
                    answer = Some(json!({"created": created, "data": [v], "nextsycl": {"took": took, "seed": seed, "wh": wh, count_key: count}}));
                }
            }
        }
        Ok((answer, bytes, ctype))
    }
}

/// A request's answer: JSON (response_format url) or none, the result's bytes, their content type
type Answered = (Option<Value>, Vec<u8>, &'static str);

/// What a PLY is served as
const PLY: &str = "application/octet-stream";

/// What a request made: a mesh (generate, rig) or splats
enum Made {
    Mesh(Box<nextsycl_model3d::Mesh>),
    Splats(nextsycl_model3d::Splats),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_that_ends_any_way_leaves_the_server_not_busy() {
        let p = Mutex::new(json!({"busy": true, "phase": "start"}));
        {
            let _idle = Idle(&p);
            assert_eq!(p.lock().unwrap()["busy"], true, "busy while the request runs");
        }
        assert_eq!(*p.lock().unwrap(), json!({"busy": false}));
        // a request refused early (the guard dropped by `?`/return) and one that panics both leave it idle
        let refuse = |p: &Mutex<Value>| -> Result<(), String> {
            *p.lock().unwrap() = json!({"busy": true});
            let _idle = Idle(p);
            Err("texture on a shape-only model".into())
        };
        assert!(refuse(&p).is_err());
        assert_eq!(p.lock().unwrap()["busy"], false);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            *p.lock().unwrap_or_else(|e| e.into_inner()) = json!({"busy": true});
            let _idle = Idle(&p);
            panic!("an engine failed");
        }));
        assert_eq!(p.lock().unwrap_or_else(|e| e.into_inner())["busy"], false, "a panic does not leave the server busy for good");
    }

    #[test]
    fn splats_and_meshes_are_both_history() {
        let d = std::env::temp_dir().join(format!("ns-m3d-hist-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("1-a-1.glb"), b"glTF").unwrap();
        std::fs::write(d.join("2-b-1.ply"), nextsycl_model3d::Splats::default().to_ply()).unwrap();
        std::fs::write(d.join("2-b-1.png"), b"x").unwrap();
        std::fs::write(d.join("3-c.txt"), b"x").unwrap();
        let h = earlier(&d);
        let kinds: Vec<&str> = h.iter().filter_map(|e| e["kind"].as_str()).collect();
        assert_eq!(h.len(), 2);
        assert!(kinds.contains(&"mesh") && kinds.contains(&"splats"));
        let ply = h.iter().find(|e| e["kind"] == "splats").unwrap();
        assert_eq!(ply["picture"], "/v1/model3d/files/2-b-1.png");
        let _ = std::fs::remove_dir_all(&d);
    }

    /// One page a 3D model (user 2026-12-11): the arch picks the app, the archs the table names are those the cards carry, every card
    /// has a page of its own, and every page named is built from a directory of wfe
    #[test]
    fn the_page_follows_the_model() {
        assert_eq!(page_app("trellis2"), "trellis2");
        assert_eq!(page_app("pixal3d"), "pixal3d");
        assert_eq!(page_app("hunyuan3d-2.1"), "hunyuan3d");
        assert_eq!(page_app("hunyuan3d-2mini"), "hunyuan3d");
        assert_eq!(page_app("hunyuan3d-2.1-paint"), "hunyuan3dpaint");
        assert_eq!(page_app("budget3d-idol"), "budget3d");
        assert_eq!(page_app("hi3d"), "hi3d");
        assert_eq!(page_app("rignet"), "rignet");
        assert_eq!(page_app("unirig"), "unirig");
        assert_eq!(page_app("skintokens"), "skintokens");
        assert_eq!(page_app("animateanymesh"), "animateanymesh");
        assert_eq!(page_app("unimate"), "unimate");
        // an arch without a page of its own keeps the generic one
        assert_eq!(page_app("some-new-engine"), "model3d");
        assert_eq!(page_app(""), "model3d");
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let arch = |card: &str| -> String {
            let t = std::fs::read_to_string(root.join(format!("model-cards/model3d/{card}.yml"))).unwrap();
            t.lines().find_map(|l| l.strip_prefix("arch: ")).unwrap().trim().to_string()
        };
        let cards = [("trellis2", "trellis2"), ("trellis2-512", "trellis2"), ("pixal3d", "pixal3d"), ("hunyuan3d-2.1", "hunyuan3d"), ("hunyuan3d-2mini-turbo", "hunyuan3d"),
                     ("hunyuan3d-2.1-paint", "hunyuan3dpaint"), ("budget3d-idol", "budget3d"), ("budget3d-idol-turbo", "budget3d"), ("hi3d-1.0", "hi3d"),
                     ("hi3d-1.0-512", "hi3d"), ("rignet", "rignet"), ("unirig", "unirig"), ("skintokens", "skintokens"), ("animateanymesh", "animateanymesh"),
                     ("unimate", "unimate"), ("direct3d-v3", "direct3d"), ("direct3d-v3-1.1", "direct3d"), ("direct3d-v3-1.1-qwen", "direct3d")];
        for (card, page) in cards {
            assert_eq!(page_app(&arch(card)), page, "{card}");
            assert!(root.join(format!("wfe/{page}/index.html")).is_file(), "wfe/{page} is not a page");
        }
        // no 3D card is left on the generic page
        let n = std::fs::read_dir(root.join("model-cards/model3d")).unwrap().flatten().filter(|e| e.path().extension().is_some_and(|x| x == "yml")).count();
        assert_eq!(n, cards.len(), "a 3D card without a page of its own: add it to page_app and this test");
    }

    /// A page shows its own model's results only (user 2026-12-11), not every 3D model's from the shared folder: files whose settings
    /// say another model made them, and older ones that say none, are nobody's; the mesh inputs list every mesh
    #[test]
    fn the_history_is_this_models_own() {
        let d = std::env::temp_dir().join(format!("ns-m3d-own-{}-{}", std::process::id(), now()));
        std::fs::create_dir_all(&d).unwrap();
        let put = |name: &str, meta: &str| {
            std::fs::write(d.join(name), b"glTF").unwrap();
            if !meta.is_empty() {
                std::fs::write(d.join(name).with_extension("json"), meta).unwrap();
            }
        };
        put("1-a.glb", r#"{"model":"unirig","seed":1}"#);
        put("2-b.glb", r#"{"model":"rignet","seed":2}"#);
        put("3-c.glb", r#"{"model":"unirig","seed":3}"#);
        put("4-old.glb", "");
        std::fs::write(d.join("5-s.ply"), nextsycl_model3d::Splats::default().to_ply()).unwrap();
        std::fs::write(d.join("5-s.json"), r#"{"model":"unirig"}"#).unwrap();
        let mine = earlier_of(&d, "unirig");
        let seeds: Vec<Option<u64>> = mine.iter().map(|e| e["seed"].as_u64()).collect();
        assert_eq!(mine.len(), 3, "its two meshes and its splats: {seeds:?}");
        assert!(mine.iter().all(|e| e["model"] == "unirig"));
        assert_eq!(earlier_of(&d, "rignet").len(), 1);
        assert_eq!(earlier_of(&d, "nobody").len(), 0, "a file that says no model, and another model's, are nobody's");
        // the mesh inputs: every mesh whoever made it (the older file too), not the splats
        let meshes = meshes_in(&d);
        assert_eq!(meshes.len(), 4);
        assert!(meshes.iter().all(|e| e["kind"] == "mesh"));
        // the other models' files do not push this model's out of the cut
        assert_eq!(earlier(&d).len(), 5);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn file_names_stay_inside() {
        assert!(safe("1792-trellis2-7.glb"));
        assert!(!safe("../x.glb"));
        assert!(!safe("a/b.glb"));
        assert!(!safe(""));
    }

    #[test]
    fn pictures_are_read_from_either_field() {
        let mut t = nextsycl_model3d::Texture::new(2, 2);
        t.rgba.fill(200);
        let png = t.png().unwrap();
        let b64 = |b: &[u8]| {
            const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut s = String::new();
            for c in b.chunks(3) {
                let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
                for k in 0..4 {
                    s.push(if k <= c.len() { A[(n >> (18 - 6 * k) & 63) as usize] as char } else { '=' });
                }
            }
            s
        };
        let p = format!("data:image/png;base64,{}", b64(&png));
        let v = Model3dServer::views(&json!({"image": p, "images": [{"image": p, "side": "back"}]})).unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!(v[1].0.side.as_deref(), Some("back"));
        assert_eq!(v[0].0.image.width, 2);
        assert!(Model3dServer::views(&json!({"image": 5})).is_err());
    }

    #[test]
    fn options_come_back_typed() {
        let given: nextsycl_core::options::Given = [("budget", "0.5"), ("mode", "real"), ("resident", "true")].iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let v = options_json(&given);
        assert_eq!(v["budget"], json!(0.5));
        assert_eq!(v["mode"], json!("real"));
        assert_eq!(v["resident"], json!(true));
    }

    #[test]
    fn the_camera_in_the_ply_frame() {
        // yaw 0, pitch 0: on the frame's +y, which is the PLY's +z; up is the PLY's -y
        let c = camera_json([0.0, 0.0, 2.0, 40.0]);
        assert_eq!(c["projection"], "perspective");
        assert!((c["eye"][2].as_f64().unwrap() - 2.0).abs() < 1e-6 && c["eye"][0].as_f64().unwrap().abs() < 1e-6);
        // looking down from above (pitch > 0): the eye on the PLY's -y side
        let c = camera_json([0.0, 0.5, 2.0, 40.0]);
        assert!(c["eye"][1].as_f64().unwrap() < 0.0);
        let o = camera_json([0.3, 0.0, 1000.0, 0.09]);
        assert_eq!(o["projection"], "orthographic");
        assert!((o["half_height"].as_f64().unwrap() - 1000.0 * (0.045f64).to_radians().tan()).abs() < 1e-3);
    }
}
