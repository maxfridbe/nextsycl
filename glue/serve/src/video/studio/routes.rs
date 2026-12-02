//! The video studio's routes (rpcgen `#[route]`): what it serves, what wfe/video calls (`src/gen/routes.ts`) and what
//! docs/api/video.openapi.yml lists, from this table. Outside it, in `Studio::route`: the studio's methods
//! (`POST /internal_api/studio/<method>`: an RPC family in the {ok, result | error} envelope, not routes), the daemon's
//! `/internal_api/engine/...` passed on to its socket, /cert.pem, and the pages (/, /roll, /ui/, /static/). The answers
//! are the studio's as they were (pretty JSON, no-cache: `serve` writes them through the studio's own http); they are
//! untyped still.

use rpcgen::{route, routes, BadPayload, RouteError, RouteReply, Rpc, Sent, Untyped};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::{http, library, queue, s, Studio, TYPES_TS};
use crate::page::{Cx, Fail, Given};

/// Runs the route that serves the request and writes its answer as the studio does (pretty JSON, no-cache; an error
/// as {"error"}); false when none does. A JSON body that does not parse is an empty object, as the studio always read it.
pub fn serve(st: &Studio, cx: &mut Cx) -> bool {
    let Some((r, params)) = rpcgen::find_route(table(), &cx.req.method, &cx.req.path) else { return false };
    let query = cx.req.target.split_once('?').map(|q| q.1.to_string()).unwrap_or_default();
    let body = if r.info.body == rpcgen::Body::Json {
        if serde_json::from_slice::<Value>(&cx.req.body).is_ok_and(|v| v.is_object()) { cx.req.body.clone() } else { b"{}".to_vec() }
    } else {
        Vec::new()
    };
    let (status, v) = match r.call(st, cx, params, &query, &body) {
        Ok(RouteReply::Json(v)) => (200, v),
        Ok(RouteReply::Sent) => return true,
        Err(RouteError::Payload(BadPayload(m))) => (400, json!({"error": m})),
        Err(RouteError::Answer(m)) => (500, json!({"error": m})),
        Err(RouteError::Handler((code, m))) => (code, json!({"error": m})),
    };
    let _ = http::respond(&cx.s, status, &v);
    true
}

/// A project's (none: every project's)
#[derive(Serialize, Deserialize, Rpc)]
pub struct ProjectQuery {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
}

/// A queued or running clip by its label
#[derive(Serialize, Deserialize, Rpc)]
pub struct LabelQuery {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// A file by its name
#[derive(Serialize, Deserialize, Rpc)]
pub struct FileName {
    /// the clip's (h3_YYYYMMDD_HHMMSS[.mp4]), or the file's name
    pub name: String,
}

/// An upload's file name (its kind by its extension: a picture, clip or sound)
#[derive(Serialize, Deserialize, Rpc)]
pub struct UploadQuery {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// The queue held or let go: a project's, a batch's, or all of it
#[derive(Serialize, Deserialize, Rpc)]
pub struct HoldReq {
    /// true: held; false: let go
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<String>,
}

/// A project's clips to join into a film
#[derive(Serialize, Deserialize, Rpc)]
pub struct JoinReq {
    pub project: String,
}

/// A scene document to queue (as GET /internal_api/scene writes one), into a project, held or not
#[derive(Serialize, Deserialize, Rpc)]
pub struct SceneImportReq {
    /// the scene document (or the body itself is one)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    /// queue its clips held
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused: Option<bool>,
    /// the scene's own keys, when the body is the scene
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// A clip to make (the oldest route: seconds clamped to 1-15.1, steps to 1-40, te teacher unless student; the rest as video.generate takes it)
#[derive(Serialize, Deserialize, Rpc)]
pub struct GenReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<f64>,
    /// teacher or student
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub te: Option<String>,
    /// what else video.generate takes
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

fn json_answer(v: Value) -> Result<Untyped, Fail> {
    Ok(Untyped(v))
}

/// The cards: memory, power, temperatures
#[route(get = "/internal_api/gpu", tags = "page")]
fn gpu(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(st.gpu())
}

/// The studio at a glance: the engine, the queue, what runs
#[route(get = "/internal_api/summary", tags = "page")]
fn summary(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(st.summary(&mut st.st.lock().unwrap()))
}

/// The denoisers the engine has
#[route(get = "/internal_api/engines", tags = "page")]
fn engines(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(json!({"engines": st.engines()}))
}

/// The canvases (sizes) a clip may have
#[route(get = "/internal_api/canvases", tags = "page")]
fn canvases(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(json!({"canvases": st.canvases()}))
}

/// Everything the canvas grid needs to price and disqualify a combination
#[route(get = "/internal_api/plan", tags = "page")]
fn plan(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(st.plan())
}

/// The studio's state: the running clips, the queue, the engine; its version changes with it
#[route(get = "/internal_api/status", tags = "page")]
fn status(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(st.versioned_status())
}

/// The clips made, newest first
#[route(get = "/internal_api/list", tags = "page")]
fn list(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(json!(st.listing()))
}

/// The templates a clip may start from
#[route(get = "/internal_api/templates", tags = "page")]
fn templates(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(json!(st.templates()))
}

/// The films joined
#[route(get = "/internal_api/films", tags = "page")]
fn films(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(json!(st.films()))
}

/// The films being joined, or joined since the studio started
#[route(get = "/internal_api/join", tags = "page")]
fn joins(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    json_answer(json!({"joins": *st.joins.lock().unwrap()}))
}

/// A project's clips in order (none: every project's)
#[route(get = "/internal_api/timeline", tags = "page")]
fn timeline(st: &Studio, _cx: &mut Cx, req: ProjectQuery) -> Result<Untyped, Fail> {
    json_answer(json!({"clips": st.timeline(&st.st.lock().unwrap(), &req.project.unwrap_or_default())}))
}

/// The page's types, as TypeScript (the studio's methods and answers)
#[route(get = "/internal_api/types.ts", tags = "page", produces = "application/typescript")]
fn types_ts(_st: &Studio, cx: &mut Cx) -> Result<Sent, Fail> {
    let _ = http::respond_bytes(&cx.s, 200, "application/typescript; charset=utf-8", TYPES_TS.as_bytes());
    Ok(Sent::new())
}

/// A project's scene document (its clips' settings), to keep or import elsewhere
#[route(get = "/internal_api/scene", tags = "page", produces = "application/json")]
fn scene(st: &Studio, cx: &mut Cx, req: ProjectQuery) -> Result<Sent<Untyped>, Fail> {
    let doc = st.scene_export(&st.st.lock().unwrap(), &req.project.unwrap_or_default());
    let _ = http::respond_bytes(&cx.s, 200, "application/json; charset=utf-8", serde_json::to_string_pretty(&doc).unwrap_or_default().as_bytes());
    Ok(Sent::new())
}

/// A running, queued or held clip by its label, with its dialogue and state
#[route(get = "/internal_api/clip", tags = "page")]
fn clip(st: &Studio, _cx: &mut Cx, req: LabelQuery) -> Result<Untyped, Fail> {
    let label = req.label.unwrap_or_default();
    let g = st.st.lock().unwrap();
    let running = g.running.iter().map(|j| (j.rec.clone(), "running"));
    let found = running.chain(g.q.items.iter().map(|i| (i.clone(), if g.q.held(i) { "held" } else { "queued" }))).find(|(i, _)| s(i, "label") == label);
    match found {
        Some((mut i, state)) => {
            i["dialogue"] = json!(queue::dialogue_of(&s(&i, "prompt")));
            i["state"] = json!(state);
            json_answer(i)
        }
        None => Err((404, "no queued clip with that label".into())),
    }
}

/// A clip's record: its settings, times, log
#[route(get = "/internal_api/job/{name}", tags = "page")]
fn job(st: &Studio, _cx: &mut Cx, req: FileName) -> Result<Untyped, Fail> {
    let n = queue::basename(&req.name);
    st.record(&n).map(Untyped).ok_or_else(|| (404, format!("no record for {n}")))
}

/// A clip's 240-pixel still
#[route(get = "/internal_api/thumb/{name}", tags = "files", produces = "image/webp")]
fn thumb(st: &Studio, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    let n = queue::basename(&req.name);
    let n = n.strip_suffix(".webp").unwrap_or(&n);
    let b = library::is_clip_name(n).then(|| st.thumb(n)).flatten().ok_or_else(|| (404, "no thumbnail".to_string()))?;
    let _ = http::respond_bytes(&cx.s, 200, "image/webp", &b);
    Ok(Sent::new())
}

/// A clip (.mp4, byte ranges), its preview or last frame (.preview.png, .last.png), or a film's live HLS parts while it is made
#[route(get = "/internal_api/out/{name}", tags = "files", produces = "video/mp4, image/png, application/vnd.apple.mpegurl", ranges = true)]
fn out(st: &Studio, cx: &mut Cx, req: FileName) -> Result<Sent, Fail> {
    let _ = st.file(&cx.s, &cx.req, &queue::basename(&req.name));
    Ok(Sent::new())
}

/// A reference picture, clip or sound, saved beside the clips: the file's bytes as the body, its name in the query; answers {ok, name} (the name to refer to it by) or {ok: false, error}
#[route(post = "/internal_api/upload", tags = "page", body = "bytes")]
fn upload(st: &Studio, cx: &mut Cx, req: UploadQuery) -> Result<Sent<Untyped>, Fail> {
    let _ = match st.upload(&req.name.unwrap_or_default(), &cx.req.body) {
        Ok(name) => http::respond(&cx.s, 200, &json!({"ok": true, "name": name})),
        Err(e) => http::respond(&cx.s, 400, &json!({"ok": false, "error": e})),
    };
    Ok(Sent::new())
}

/// The queue held (on: true) or let go: a project's, a batch's, or all of it
#[route(post = "/internal_api/queue/pause", tags = "page")]
fn queue_pause(st: &Studio, _cx: &mut Cx, req: Given<HoldReq>) -> Result<Untyped, Fail> {
    let body = req.0;
    st.hold(body["on"] == true, body["project"].as_str().unwrap_or("").trim(), body["batch"].as_str().unwrap_or("").trim(), "");
    json_answer(json!({"ok": true}))
}

/// A project's clips joined into a film (answers the join, or {ok: false, error})
#[route(post = "/internal_api/join", tags = "page")]
fn join(st: &Studio, cx: &mut Cx, req: Given<JoinReq>) -> Result<Sent<Untyped>, Fail> {
    let _ = match st.join(req.0["project"].as_str().unwrap_or("").trim()) {
        Ok(v) => http::respond(&cx.s, 200, &v),
        Err(e) => http::respond(&cx.s, 400, &json!({"ok": false, "error": e})),
    };
    Ok(Sent::new())
}

/// The whole queue emptied
#[route(post = "/internal_api/queue/clear", tags = "page")]
fn queue_clear(st: &Studio, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let mut g = st.st.lock().unwrap();
    let n = g.q.items.len();
    g.q.items.clear();
    g.q.save(&st.dir);
    json_answer(json!({"cleared": n}))
}

/// A scene document's clips queued
#[route(post = "/internal_api/scene/import", tags = "page")]
fn scene_import(st: &Studio, _cx: &mut Cx, req: Given<SceneImportReq>) -> Result<Untyped, Fail> {
    let body = req.0;
    let doc = if body["scene"].is_object() { &body["scene"] } else { &body };
    st.scene_import(&mut st.st.lock().unwrap(), doc, body["project"].as_str(), body["paused"] == true).map(Untyped).map_err(|e| (e.http, e.message))
}

/// A clip made (the oldest route: it clamps where video.generate refuses): its job when it starts at once, else {queued: position, label}
#[route(post = "/internal_api/gen", tags = "page")]
fn gen(st: &Studio, _cx: &mut Cx, req: Given<GenReq>) -> Result<Untyped, Fail> {
    let body = req.0;
    let mut b = body.clone();
    let f = |v: &Value, d: f64| v.as_f64().or_else(|| v.as_str().and_then(|x| x.parse().ok())).unwrap_or(d);
    b["seconds"] = json!(f(&body["seconds"], 10.0).clamp(1.0, 15.1));
    b["steps"] = json!((f(&body["steps"], 10.0) as i64).clamp(1, 40));
    if !matches!(body["te"].as_str(), Some("teacher" | "student")) {
        b["te"] = json!("teacher");
    }
    match st.generate(&b) {
        Ok(v) if v["queued"] == true => json_answer(json!({"queued": v["position"], "label": v["label"]})),
        Ok(v) => json_answer(v["job"].clone()),
        Err(e) => Err((e.http, e.message)),
    }
}

routes![sync Studio, Cx, Fail; gpu, summary, engines, canvases, plan, status, list, templates, films, joins, timeline, types_ts, scene, clip, job,
        thumb, out, upload, queue_pause, join, queue_clear, scene_import, gen];

/// The table, made once
pub fn table() -> &'static [rpcgen::SyncRoute<Studio, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<Studio, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described (wfe/video's client, the document)
pub fn infos() -> Vec<rpcgen::RouteInfo> {
    crate::page::infos(table())
}
