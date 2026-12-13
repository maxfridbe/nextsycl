//! The 3D server's routes (rpcgen `#[route]`): what it serves, what wfe/model3d calls (`src/gen/routes.ts`) and what
//! docs/api/model3d.openapi.yml lists, all from this table. Every route but /health is internal (docs/api-standard.md:
//! the front door calls it; the page through the door's /open/<id>/). The bodies the front door relays are its methods'
//! requests (home/methods.rs), taken as they came (`Given`: the handlers read and check them as before); the answers
//! typed here are held to their types as they are sent (`Checked`), the others are untyped still.

use std::sync::atomic::Ordering;

use rpcgen::{route, routes, Checked, Sent, Untyped};
use serde_json::{json, Value};

use super::{earlier_of, err, meshes_in, Model3dServer};
use crate::home::methods::{Model3dGenerateReq, Model3dRigReq};
use crate::page::{CancelReq, Cancelled, Cx, Fail, FileName, Given, Gpu, Health, ModelList};

/// The card: its name, memory, power and temperatures
#[route(get = "/internal_api/gpu", tags = "page")]
fn gpu(s: &Model3dServer, _cx: &mut Cx) -> Result<Checked<Gpu>, Fail> {
    Ok(Checked::new(s.gpu_json()))
}

/// Whether the server answers
#[route(get = "/health", tags = "page")]
fn health(_s: &Model3dServer, _cx: &mut Cx) -> Result<Health, Fail> {
    Ok(Health { status: "ok".into() })
}

/// The model served, as OpenAI lists models
#[route(get = "/internal_api/v1/models", tags = "openai")]
fn models(s: &Model3dServer, _cx: &mut Cx) -> Result<ModelList, Fail> {
    Ok(ModelList::of(&s.model))
}

/// The model, what it does (generate, texture, refine, rig, animate, splats), its defaults and its options
#[route(get = "/internal_api/info", tags = "page")]
fn info(s: &Model3dServer, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let mut info = s.info();
    crate::idle::stamp(&mut info, s.loaded_at, s.idle);
    Ok(Untyped(info))
}

/// What the server is doing now (the page polls it): busy, its phase, how far, seconds
#[route(get = "/internal_api/progress", tags = "page")]
fn progress(s: &Model3dServer, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let mut p = s.progress.lock().unwrap().clone();
    p["waiting"] = json!(s.waiting.load(Ordering::Relaxed));
    p["request_id"] = json!(s.cancel.current());
    Ok(Untyped(p))
}

/// The meshes in the output directory, newest first ({data: [...]}; read from it each time: the front door's
/// model3d.tool writes meshes here too, and deleted ones drop out)
#[route(get = "/internal_api/history", tags = "page")]
fn history(s: &Model3dServer, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let mut h = s.history.lock().unwrap();
    // data: this model's own results (a page shows its model's history only); meshes: every mesh in the directory, whoever made it,
    // for the pages whose input is a mesh (a rigger, a painter, a refiner, an animator)
    let mut meshes: Vec<Value> = Vec::new();
    if let Some(d) = &s.out_dir {
        *h = earlier_of(d, &s.model);
        meshes = meshes_in(d).into_iter().collect();
    }
    Ok(Untyped(json!({"data": h.iter().collect::<Vec<_>>(), "meshes": meshes})))
}

/// Stops a request (between steps): the one named (the front door's job, running or waiting), else the one running
#[route(post = "/internal_api/cancel", tags = "page")]
fn cancel(s: &Model3dServer, _cx: &mut Cx, req: Given<CancelReq>) -> Result<Cancelled, Fail> {
    let busy = s.progress.lock().unwrap()["busy"] == true;
    let id = req.0["id"].as_str().map(str::to_string);
    let running = s.cancel.request(id.as_deref(), busy);
    Ok(Cancelled { cancelled: running, id })
}

/// A GLB or a PLY (splats) made here, its picture (<f>.png) or its settings (<f>.json), by the name its answer's link ends in
#[route(get = "/internal_api/files/{name}", tags = "files", produces = "model/gltf-binary, application/octet-stream, image/png, application/json")]
fn file(s: &Model3dServer, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    s.file(&mut cx.s, &req.name, &cx.cors);
    Ok(Sent::new())
}

/// A request's answer: JSON (response_format url) or the file itself
fn answer(s: &Model3dServer, cx: &mut Cx, rig: bool, b: &Value) -> Result<Sent<Untyped>, Fail> {
    match s.run_request(rig, b, &cx.base())? {
        (Some(v), _, _) => cx.json(200, &v),
        (None, bytes, kind) => cx.bytes(200, kind, &bytes, ""),
    }
    Ok(Sent::new())
}

/// A mesh from pictures (image, or images [{image, side}]: several views), or splats (a splatting model); with mesh or file it paints (texture) or refines that mesh; response_format glb (the file), ply (splats) or url (JSON with its link)
#[route(post = "/internal_api/model3d/generate", tags = "internal", produces = "application/json, model/gltf-binary, application/octet-stream")]
fn generate(s: &Model3dServer, cx: &mut Cx, req: Given<Model3dGenerateReq>) -> Result<Sent<Untyped>, Fail> {
    answer(s, cx, false, &req.0)
}

/// A mesh rigged (a skeleton and skin weights) or animated (prompt: the motion): mesh (GLB or OBJ, base64 / a data: URL) or file (a GLB made here); response_format glb or url
#[route(post = "/internal_api/model3d/rig", tags = "internal", produces = "application/json, model/gltf-binary")]
fn rig(s: &Model3dServer, cx: &mut Cx, req: Given<Model3dRigReq>) -> Result<Sent<Untyped>, Fail> {
    answer(s, cx, true, &req.0)
}

routes![sync Model3dServer, Cx, Fail; gpu, health, models, info, progress, history, cancel, file, generate, rig];

/// The table, made once
pub fn table() -> &'static [rpcgen::SyncRoute<Model3dServer, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<Model3dServer, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described (the page's client, the document)
pub fn infos() -> Vec<rpcgen::RouteInfo> {
    crate::page::infos(table())
}

/// An error in OpenAI's shape (what the routes answer)
pub(super) fn fail(m: String) -> Value {
    err(m)
}
