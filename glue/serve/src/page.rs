//! What the servers share of their own routes (rpcgen `#[route]`): the context a route's handler gets (`Cx`: the
//! connection, the request, the CORS headers), the answers several of them give the same way (the card, the model
//! list, a cancel), and `serve`, which finds a request's route in a server's table, runs it and writes its answer. A
//! server's table is what it serves, what its page's client (`wfe/<page>/src/gen/routes.ts`) calls and what its
//! document (`docs/api/<server>.openapi.yml`) lists: `nextsycl gen-api` writes both from it (home::api_files).
//!
//! A body the front door (or the switcher) relays as the caller sent it is `Given<T>`: described as T in the document
//! and the client, handed to the handler as the JSON it came as, so a typed route reads and checks a request exactly
//! as the server did before it had a type (the handler's own checks, its own error words).

use std::marker::PhantomData;

use rpcgen::{BadPayload, Defs, RouteError, RouteReply, Rpc, RpcType, Shape, SyncRoute};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::http::{self, Conn, Request};

/// A route's failure: the status and the words.
pub type Fail = (u16, String);

/// What a route's handler gets besides its server: the connection (a handler that writes its own answer: a file, a
/// stream), the request as read (its head, its body for a multipart form) and the CORS headers to send.
pub struct Cx {
    pub s: Conn,
    pub req: Request,
    pub cors: String,
}

impl Cx {
    /// `http://<host>` as the request was addressed (links in an answer), or "" without a Host
    pub fn base(&self) -> String {
        self.req.host.as_deref().map(|h| format!("http://{h}")).unwrap_or_default()
    }

    /// Bytes with their type, the CORS headers and `headers` (each ending \r\n)
    pub fn bytes(&mut self, status: u16, kind: &str, body: &[u8], headers: &str) {
        let h = format!("{}{headers}", self.cors);
        http::respond_bytes(&mut self.s, status, kind, body, &h);
    }

    /// JSON with the CORS headers
    pub fn json(&mut self, status: u16, v: &Value) {
        http::respond_with(&mut self.s, status, v, &self.cors);
    }
}

/// Runs the route of `table` that serves the request, writing its answer (an error as `err` words it): false when
/// none does (the server's other paths: its page, 404). The body stays in `cx.req` for a handler that reads it
/// itself (a multipart form).
pub fn serve<S>(table: &[SyncRoute<S, Cx, Fail>], state: &S, cx: &mut Cx, err: fn(String) -> Value) -> bool {
    let Some((r, params)) = rpcgen::find_route(table, &cx.req.method, &cx.req.path) else { return false };
    let query = cx.req.target.split_once('?').map(|q| q.1.to_string()).unwrap_or_default();
    let body = if r.info.body == rpcgen::Body::Json { cx.req.body.clone() } else { Vec::new() };
    match r.call(state, cx, params, &query, &body) {
        Ok(RouteReply::Json(v)) => cx.json(200, &v),
        Ok(RouteReply::Sent) => {}
        Err(RouteError::Payload(BadPayload(m))) => cx.json(400, &err(m)),
        Err(RouteError::Answer(m)) => cx.json(500, &err(m)),
        Err(RouteError::Handler((code, m))) => cx.json(code, &err(m)),
    }
    true
}

/// The routes of a table, described (the page's client, the document)
pub fn infos<S, C, E>(table: &[SyncRoute<S, C, E>]) -> Vec<rpcgen::RouteInfo> {
    table.iter().map(|r| r.info.clone()).collect()
}

/// A request body as the caller sent it, described as `T`: the handler reads the JSON (`.0`) as it did before the
/// route was typed - its own checks and words - so the type documents the body without refusing what it took.
pub struct Given<T>(pub Value, PhantomData<fn() -> T>);

impl<T> Given<T> {
    pub fn new(v: Value) -> Self {
        Given(v, PhantomData)
    }
}

impl<'de, T> Deserialize<'de> for Given<T> {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Value::deserialize(d).map(Given::new)
    }
}

impl<T: RpcType> RpcType for Given<T> {
    fn shape(defs: &mut Defs) -> Shape {
        T::shape(defs)
    }
    fn object(defs: &mut Defs) -> rpcgen::Object {
        T::object(defs)
    }
}

/// The card a model server runs on, as its page shows it
#[derive(Serialize, Deserialize, Rpc)]
pub struct Gpu {
    pub name: String,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    /// watts now (none: the driver does not say)
    pub power_w: Option<f64>,
    /// °C
    pub temp_pkg: Option<f64>,
    /// the memory's °C
    pub temp_vram: Option<f64>,
}

/// Whether the server answers (and has its model loaded)
#[derive(Serialize, Deserialize, Rpc)]
pub struct Health {
    /// ok, or loading (HTTP 503 then)
    pub status: String,
}

/// OpenAI's list of models: the one this server serves
#[derive(Serialize, Deserialize, Rpc)]
pub struct ModelList {
    /// list
    pub object: String,
    pub data: Vec<ModelEntry>,
}

/// A model in OpenAI's list
#[derive(Serialize, Deserialize, Rpc)]
pub struct ModelEntry {
    pub id: String,
    /// model
    pub object: String,
    pub owned_by: String,
    pub created: i64,
}

impl ModelList {
    pub fn of(model: &str) -> ModelList {
        ModelList { object: "list".into(), data: vec![ModelEntry { id: model.into(), object: "model".into(), owned_by: "nextsycl".into(), created: 0 }] }
    }
}

/// What a cancel takes
#[derive(Serialize, Deserialize, Rpc)]
pub struct CancelReq {
    /// that request only (the front door's job), running or waiting; none: the one running
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

/// What a cancel did
#[derive(Serialize, Deserialize, Rpc)]
pub struct Cancelled {
    /// a request running was told to stop
    pub cancelled: bool,
    pub id: Option<String>,
}

/// A file a link names (`.../files/{name}`)
#[derive(Serialize, Deserialize, Rpc)]
pub struct FileName {
    /// the file's name as the answer's url has it
    pub name: String,
}
