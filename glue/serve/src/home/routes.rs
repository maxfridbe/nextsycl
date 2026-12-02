//! The front door's own routes (rpcgen `#[route]`): its page's API (`/internal_api/...`), its health and its
//! documents - what it dispatches by, what wfe/home calls (src/gen/routes.ts) and what docs/api/home.openapi.yml lists,
//! from this table. (`/rpc/...` are the methods, methods.rs; `/v1/...` the OpenAI-compatible routes behind the token,
//! api/openai.rs; `/open/<id>/...` a model's page passed on.) The answers go out as they did before the table: no CORS
//! headers, errors as {"error": "..."}.

use std::sync::Arc;

use rpcgen::{route, routes, BadPayload, RouteError, RouteReply, Rpc, Sent, Untyped};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::{err, yaml, Home};
use crate::http;
use crate::page::{Cx, Fail, Given, Health};

/// What a button of the page asks for (`do`), and what it needs
#[derive(Serialize, Deserialize, Rpc)]
pub struct ActionBody {
    /// enable, disable, gpus, pin, unpin, load, unload, config, restart, maintenance, measure, move, move_cancel, pull, pull_cancel or auto_pull
    #[serde(rename = "do")]
    pub what: String,
    /// the model it is for (enable ... pull_cancel)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// enable, gpus: the cards
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpus: Option<Vec<Value>>,
    /// disable: even while it is answering
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub force: Option<bool>,
    /// restart: the service (switch, serve ...)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service: Option<String>,
    /// measure, move: the drive
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive: Option<String>,
    /// maintenance, auto_pull: on or off
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on: Option<bool>,
    /// config: the settings to change ({KEY: value | null}), or the whole file as text
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub set: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// what else an action takes (maintenance: message, eta_s, unload)
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// Whether the front door answers
#[route(get = "/health", tags = "page")]
fn health(_h: &Arc<Home>, _cx: &mut Cx) -> Result<Health, Fail> {
    Ok(Health { status: "ok".into() })
}

/// The HTTPS port's self-signed certificate, to trust once (both ports)
#[route(get = "/cert.pem", tags = "page", produces = "application/x-pem-file")]
fn cert(h: &Arc<Home>, cx: &mut Cx) -> Result<Sent, Fail> {
    crate::tls::respond_cert(&mut cx.s, h.tls.get().map(|t| &**t));
    Ok(Sent::new())
}

/// The chat models held for work (for the video daemon, which has no token: read-only, from this box only)
#[route(get = "/internal_api/chat/held", tags = "internal")]
fn chat_held(h: &Arc<Home>, cx: &mut Cx) -> Result<Untyped, Fail> {
    if !cx.s.same_box() {
        return Err((404, "not found".into()));
    }
    Ok(Untyped(h.chat_held_answer()))
}

/// The cards a pin or hold has taken, for a clip that names no card (the video daemon's: from this box only)
#[route(get = "/internal_api/video/blocked", tags = "internal")]
fn video_blocked(h: &Arc<Home>, cx: &mut Cx) -> Result<Untyped, Fail> {
    if !cx.s.same_box() {
        return Err((404, "not found".into()));
    }
    Ok(Untyped(h.video_blocked()))
}

/// The OpenAPI document of what the enabled kinds offer (open: no token, and none in its examples)
#[route(get = "/openapi.yml", tags = "page", produces = "application/yaml")]
fn openapi(h: &Arc<Home>, cx: &mut Cx) -> Result<Sent, Fail> {
    let spec = h.openapi(&cx.req, false);
    http::respond_bytes(&mut cx.s, 200, "application/yaml; charset=utf-8", yaml::to_yaml(&spec).as_bytes(), "Cache-Control: no-cache\r\n");
    Ok(Sent::new())
}

/// The box at a glance (the page polls it): the cards, the models and their state, the runs, the drives, the downloads
#[route(get = "/internal_api/state", tags = "page")]
fn state(h: &Arc<Home>, _cx: &mut Cx) -> Result<Untyped, Fail> {
    Ok(Untyped(h.state()))
}

/// The settings file: its keys, their values and what each does
#[route(get = "/internal_api/config", tags = "page")]
fn config(h: &Arc<Home>, _cx: &mut Cx) -> Result<Untyped, Fail> {
    Ok(Untyped(h.config()))
}

/// The page's API tab: the token and the OpenAPI document with it filled in
#[route(get = "/internal_api/spec", tags = "page")]
fn spec(h: &Arc<Home>, cx: &mut Cx) -> Result<Untyped, Fail> {
    Ok(Untyped(json!({"token": h.token, "spec": h.openapi(&cx.req, true)})))
}

/// A button of the page: enable, disable, cards, pin, load, unload, settings, restart, maintenance, drives, downloads; a load, a measurement, a move and a download run on (the state shows them)
#[route(post = "/internal_api/action", tags = "page")]
fn action(h: &Arc<Home>, _cx: &mut Cx, req: Given<ActionBody>) -> Result<Untyped, Fail> {
    h.action(&req.0).map(Untyped)
}

routes![sync Arc<Home>, Cx, Fail; health, cert, chat_held, video_blocked, openapi, state, config, spec, action];

/// The table, made once
pub(crate) fn table() -> &'static [rpcgen::SyncRoute<Arc<Home>, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<Arc<Home>, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described (the page's client, the document)
pub(crate) fn infos() -> Vec<rpcgen::RouteInfo> {
    crate::page::infos(table())
}

/// Serves a request of the table, as the front door answered before it had one (no CORS headers, {"error": "..."});
/// false: none of its routes
pub(crate) fn serve(h: &Arc<Home>, cx: &mut Cx) -> bool {
    let Some((r, params)) = rpcgen::find_route(table(), &cx.req.method, &cx.req.path) else { return false };
    let query = cx.req.target.split_once('?').map(|q| q.1.to_string()).unwrap_or_default();
    // a body that does not parse is read as none (the page's actions did so before)
    let body = if r.info.body == rpcgen::Body::Json && serde_json::from_slice::<Value>(&cx.req.body).is_ok_and(|v| v.is_object()) { cx.req.body.clone() } else { Vec::new() };
    match r.call(h, cx, params, &query, &body) {
        Ok(RouteReply::Json(v)) => http::respond(&mut cx.s, 200, &v),
        Ok(RouteReply::Sent) => {}
        Err(RouteError::Payload(BadPayload(m))) => http::respond(&mut cx.s, 400, &err(m)),
        Err(RouteError::Answer(m)) => http::respond(&mut cx.s, 500, &err(m)),
        Err(RouteError::Handler((code, m))) => http::respond(&mut cx.s, code, &err(m)),
    }
    true
}
