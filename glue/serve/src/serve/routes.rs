//! The chat server's routes (rpcgen `#[route]`): what it serves and what docs/api/llm.openapi.yml lists, from this
//! table; and OpenAI's chat types, which the front door's /v1/chat/completions and the image server's vectorizer chat
//! share. `/internal_api/server/...` are its control routes, answered on its socket only (`handle` refuses them on the
//! port). Its answers go out as they did before the table (no CORS headers but on /v1/models and the chats; errors as
//! {"error": {"message"}}); those typed here are held to their types as they are sent (`Checked`).

use std::sync::atomic::Ordering;

use rpcgen::{route, routes, BadPayload, Checked, RouteError, RouteReply, Rpc, Sent, Untyped};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::{now, Api, Server, STOP};
use crate::http;
use crate::page::{Cx, Fail, Given, Health};

/// A chat: OpenAI's chat completions body (and /internal_api/chat's: effort, thinking)
#[derive(Serialize, Deserialize, Rpc)]
pub struct ChatBody {
    /// [{role, content}]: content a string or OpenAI's parts (text, image_url); an assistant's reasoning_content (/internal_api/chat: thinking) and tool_calls
    pub messages: Vec<Map<String, Value>>,
    /// the model's id (any: the one served)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// as server-sent events (default false; /internal_api/chat: true, as lines)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_completion_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// OpenAI tool definitions
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    /// none: no tools
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    /// none, low, medium, high or max (/internal_api/chat: effort)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// llama.cpp's: enable_thinking (false answers without thinking), reasoning_effort
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    /// 0: no thinking - closed before it starts, as enable_thinking false; another number leaves the thinking as the effort says
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "rpcgen::de::opt_int")]
    #[schema(min = 0)]
    pub think_budget: Option<i64>,
    /// what else the caller sent (seed, logprobs, top_logprobs, logprob_chain ...): read as it came
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// The disk tier of the prompt cache
#[derive(Serialize, Deserialize, Rpc)]
pub struct DiskCache {
    pub entries: i64,
    pub bytes: i64,
    pub budget: i64,
}

/// The prompt cache: prompts read before, kept to be reused
#[derive(Serialize, Deserialize, Rpc)]
pub struct CacheFigures {
    pub entries: i64,
    pub bytes: i64,
    pub budget: i64,
    pub evictions: i64,
    /// the tokens the sessions running hold
    pub live_tokens: i64,
    /// each running session's tokens
    pub sessions: Vec<i64>,
    pub disk: Option<DiskCache>,
}

/// Whether it is busy, and its prompt cache (none while a prompt is being read with it: a status never waits)
#[derive(Serialize, Deserialize, Rpc)]
pub struct Status {
    pub busy: bool,
    pub prompt_cache: Option<CacheFigures>,
}

/// A card the model runs on
#[derive(Serialize, Deserialize, Rpc)]
pub struct LlmGpu {
    pub index: i64,
    pub name: String,
    pub pci: Option<String>,
    /// bytes
    pub total: i64,
    pub free: Option<i64>,
    /// the layers it runs [first, end)
    pub layers: Vec<i64>,
    pub expert_slots: i64,
    pub host_slots: i64,
    pub watts: Option<f64>,
    pub temp_c: Option<f64>,
    pub vram_temp_c: Option<f64>,
}

/// The server in full: the model, its cards, the requests running, the cache
#[derive(Serialize, Deserialize, Rpc)]
pub struct ServerStatus {
    pub model: String,
    pub version: String,
    pub uptime_seconds: f64,
    /// the longest context a request may have
    pub context: i64,
    /// each slot's context
    pub contexts: Vec<i64>,
    /// a draft (multi-token prediction) is loaded
    pub mtp: bool,
    /// requests made at once
    pub parallel: i64,
    pub gpus: Vec<LlmGpu>,
    pub busy: bool,
    /// the first running (as `active[0]`): a request's row (GET /internal_api/server/requests/{id})
    pub running: Option<Value>,
    pub active: Vec<Value>,
    pub waiting: i64,
    /// requests served since it started
    pub served: i64,
    pub prompt_cache: Option<CacheFigures>,
    /// two requests decoded pipelined over the cards (deepseek41 `NS_DS41_PAIR_SERVE`)
    pub pairs: Option<PairFigures>,
    /// shutting down once the requests running end
    pub stopping: bool,
}

/// Two requests decoded pipelined over the cards
#[derive(Serialize, Deserialize, Rpc)]
pub struct PairFigures {
    /// the loaded engine can pair requests
    pub on: bool,
    /// pair rounds run since it started
    pub rounds: i64,
    /// tokens decoded in pair rounds
    pub tokens: i64,
}

/// A request by its id
#[derive(Serialize, Deserialize, Rpc)]
pub struct RequestId {
    /// its id (a leading # is allowed)
    pub id: String,
}

/// A prompt kept in the cache
#[derive(Serialize, Deserialize, Rpc)]
pub struct CacheEntry {
    pub tokens: i64,
    pub bytes: i64,
    /// kept on disk (not on the card)
    pub disk: bool,
}

/// The prompt cache's entries
#[derive(Serialize, Deserialize, Rpc)]
pub struct CacheList {
    pub entries: Vec<CacheEntry>,
    pub bytes: i64,
    pub budget: i64,
    pub evictions: i64,
    pub disk: Option<DiskCache>,
}

/// The cache emptied
#[derive(Serialize, Deserialize, Rpc)]
pub struct Cleared {
    /// entries dropped
    pub dropped: i64,
}

/// A shutdown asked for
#[derive(Serialize, Deserialize, Rpc)]
pub struct Stopping {
    pub stopping: bool,
    /// a request is running: the server ends after it
    pub running: bool,
}

/// The model's state in OpenAI's model list (llama.cpp's)
#[derive(Serialize, Deserialize, Rpc)]
pub struct ModelState {
    /// loaded
    pub value: String,
}

/// The model served, in OpenAI's list
#[derive(Serialize, Deserialize, Rpc)]
pub struct LlmModel {
    pub id: String,
    pub object: String,
    pub owned_by: String,
    pub created: i64,
    pub status: ModelState,
    /// its context
    pub context: i64,
}

/// OpenAI's list of models
#[derive(Serialize, Deserialize, Rpc)]
pub struct LlmModels {
    pub object: String,
    pub data: Vec<LlmModel>,
}

/// A chat's answer (OpenAI's chat.completion; with stream: true its chat.completion.chunk events instead)
#[derive(Serialize, Deserialize, Rpc)]
pub struct ChatCompletion {
    /// chatcmpl-<unix seconds>
    pub id: String,
    /// chat.completion
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: ChatUsage,
    /// nextsycl's: the prompt and the answer's counts, times and energy (llama.cpp's names)
    pub timings: ChatTimings,
}

/// One answer of a chat
#[derive(Serialize, Deserialize, Rpc)]
pub struct ChatChoice {
    pub index: i64,
    pub message: ChatMessage,
    /// stop, length or tool_calls
    pub finish_reason: String,
    /// logprobs: true - each token's log-probability (OpenAI's {content: [...]}); else null
    pub logprobs: Option<Value>,
}

/// The assistant's message
#[derive(Serialize, Deserialize, Rpc)]
pub struct ChatMessage {
    /// assistant
    pub role: String,
    /// the text; null when the answer is only tool calls
    pub content: Option<String>,
    /// the model's thinking (empty when it did not think)
    pub reasoning_content: String,
    /// the tools it called: {id, type: function, function: {name, arguments}}
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<Value>>,
}

/// A chat's token counts
#[derive(Serialize, Deserialize, Rpc)]
pub struct ChatUsage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub total_tokens: i64,
    /// the cards' energy over the request, watt-hours (none: the driver does not say)
    pub energy_wh: Option<f64>,
}

/// A chat's timings (llama.cpp's names)
#[derive(Serialize, Deserialize, Rpc)]
pub struct ChatTimings {
    /// the prompt's tokens read (those the cache had not)
    pub prompt_n: i64,
    pub prompt_ms: f64,
    /// the answer's tokens
    pub predicted_n: i64,
    pub predicted_per_second: f64,
    pub energy_wh: Option<f64>,
}

/// Whether the server answers
#[route(get = "/health", tags = "server")]
fn health(_s: &Server, _cx: &mut Cx) -> Result<Health, Fail> {
    Ok(Health { status: "ok".into() })
}

/// Whether it is busy, and its prompt cache's figures
#[route(get = "/internal_api/status", tags = "server")]
fn status(s: &Server, _cx: &mut Cx) -> Result<Checked<Status>, Fail> {
    let st = s.status_json();
    Ok(Checked::new(json!({"busy": st["busy"], "prompt_cache": st["prompt_cache"]})))
}

/// The server in full: the model, its cards, the requests running, the cache (its socket only)
#[route(get = "/internal_api/server/status", tags = "control")]
fn server_status(s: &Server, _cx: &mut Cx) -> Result<Checked<ServerStatus>, Fail> {
    Ok(Checked::new(s.status_json()))
}

/// The requests running and the last ones done, newest first (its socket only): {running, active, done, keep, parallel, loaded_at, last_request_at}
#[route(get = "/internal_api/server/requests", tags = "control")]
fn requests(s: &Server, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let done: Vec<Value> = s.done.lock().unwrap().iter().rev().cloned().collect();
    let running: Vec<Value> = s.running.lock().unwrap().values().cloned().collect();
    let last = if running.is_empty() { *s.last_end.lock().unwrap() } else { Some(crate::idle::wall()) };
    Ok(Untyped(json!({"running": running.first().cloned(), "active": running, "done": done, "keep": s.keep, "parallel": s.parallel,
                      "loaded_at": s.loaded_at, "last_request_at": last})))
}

/// A request, running or among the last done, in full: its settings, messages, timings (its socket only)
#[route(get = "/internal_api/server/requests/{id}", tags = "control")]
fn request(s: &Server, _cx: &mut Cx, req: RequestId) -> Result<Untyped, Fail> {
    let id: Option<u64> = req.id.trim_start_matches('#').parse().ok();
    let running = id.and_then(|i| s.running.lock().unwrap().get(&i).cloned());
    match running.or_else(|| s.done.lock().unwrap().iter().find(|r| r["id"].as_u64() == id).cloned()) {
        Some(r) => Ok(Untyped(r)),
        None => Err((404, format!("no request {} (the server keeps the last {})", req.id, s.keep))),
    }
}

/// The prompt cache's entries (its socket only); 409 while a prompt is being read with it
#[route(get = "/internal_api/server/cache", tags = "control")]
fn cache(s: &Server, _cx: &mut Cx) -> Result<CacheList, Fail> {
    let c = s.cache.try_lock().map_err(|_| (409, "a prompt is being read; ask again when it is done".to_string()))?;
    let entries = c.list().iter().map(|(t, b, _, disk)| CacheEntry { tokens: *t as i64, bytes: *b as i64, disk: *disk }).collect();
    Ok(CacheList { entries, bytes: c.bytes() as i64, budget: c.budget() as i64, evictions: c.evictions as i64,
                   disk: c.disk().map(|(n, b, g)| DiskCache { entries: n as i64, bytes: b as i64, budget: g as i64 }) })
}

/// Empties the prompt cache (its socket only); 409 while a prompt is being read with it
#[route(post = "/internal_api/server/cache/clear", tags = "control")]
fn cache_clear(s: &Server, _cx: &mut Cx) -> Result<Cleared, Fail> {
    let mut c = s.cache.try_lock().map_err(|_| (409, "a prompt is being read; ask again when it is done".to_string()))?;
    Ok(Cleared { dropped: c.clear() as i64 })
}

/// Ends the server once the requests running end, as SIGTERM (its socket only)
#[route(post = "/internal_api/server/shutdown", tags = "control")]
fn shutdown(s: &Server, _cx: &mut Cx) -> Result<Stopping, Fail> {
    STOP.store(true, Ordering::SeqCst);
    Ok(Stopping { stopping: true, running: s.inflight.load(Ordering::SeqCst) > 0 })
}

/// The model served, as OpenAI lists models (llama.cpp's status and the context too)
#[route(get = "/v1/models", tags = "openai")]
fn models(s: &Server, cx: &mut Cx) -> Result<Sent<LlmModels>, Fail> {
    let m = LlmModels { object: "list".into(), data: vec![LlmModel { id: s.name.clone(), object: "model".into(), owned_by: "nextsycl".into(),
        created: now() as i64, status: ModelState { value: "loaded".into() }, context: s.max_ctx as i64 }] };
    cx.json(200, &json!(m));
    Ok(Sent::new())
}

/// A chat (OpenAI's chat completions: stream for server-sent events; tools, logprobs); the answer is OpenAI's chat.completion, or its chunks
#[route(post = "/v1/chat/completions", tags = "openai", produces = "application/json, text/event-stream")]
fn chat(s: &Server, cx: &mut Cx, req: Given<ChatBody>) -> Result<Sent<ChatCompletion>, Fail> {
    chat_with(s, cx, &req.0, Api::OpenAi);
    Ok(Sent::new())
}

/// A chat for a web page, simpler: the answer streamed as lines of JSON (effort, thinking as /internal_api/chat names them)
#[route(post = "/internal_api/chat", tags = "page", produces = "application/x-ndjson")]
fn chat_lines(s: &Server, cx: &mut Cx, req: Given<ChatBody>) -> Result<Sent<Untyped>, Fail> {
    chat_with(s, cx, &req.0, Api::Lines);
    Ok(Sent::new())
}

/// A chat on either route: the request read, made and recorded (an error after the answer began is in its row)
fn chat_with(s: &Server, cx: &mut Cx, body: &Value, api: Api) {
    let ask = match s.ask(body, api) {
        Ok(mut a) => {
            if !a.tools.is_empty() {
                a.tool_text = nextsycl_tok::ordered_tools(&cx.req.body);
            }
            a
        }
        Err(e) => return cx.json(400, &json!({"error": {"message": e}})),
    };
    let via = if api == Api::Lines { "web" } else { cx.s.kind() };
    let cors = cx.cors.clone();
    let mut rid = 0;
    let r = s.chat(&mut cx.s, &ask, api, &cors, via, &mut rid);
    // a request that ended on an error is still recorded
    if let Some(mut row) = s.running.lock().unwrap().remove(&rid) {
        row["state"] = json!("failed");
        row["error"] = json!(r.as_ref().err().map(|e| e.trim_start_matches(super::STREAMED)));
        s.remember(row);
    }
    if let Err(e) = r {
        if !e.starts_with(super::STREAMED) {
            cx.json(500, &json!({"error": {"message": e}}));
        }
    }
}

routes![sync Server, Cx, Fail; health, status, server_status, requests, request, cache, cache_clear, shutdown, models, chat, chat_lines];

/// The table, made once
pub fn table() -> &'static [rpcgen::SyncRoute<Server, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<Server, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described (the document)
pub fn infos() -> Vec<rpcgen::RouteInfo> {
    crate::page::infos(table())
}

/// An error as the chat server words one
fn fail(m: impl Into<String>) -> Value {
    json!({"error": {"message": m.into()}})
}

/// Runs the route that serves the request (false: none does). A JSON answer and an error go out as the server sent
/// them before its table: without CORS headers (the routes that had them write their own answers)
pub(super) fn serve(s: &Server, cx: &mut Cx) -> bool {
    let Some((r, params)) = rpcgen::find_route(table(), &cx.req.method, &cx.req.path) else { return false };
    let query = cx.req.target.split_once('?').map(|q| q.1.to_string()).unwrap_or_default();
    let body = if r.info.body == rpcgen::Body::Json { cx.req.body.clone() } else { Vec::new() };
    match r.call(s, cx, params, &query, &body) {
        Ok(RouteReply::Json(v)) => http::respond(&mut cx.s, 200, &v),
        Ok(RouteReply::Sent) => {}
        Err(RouteError::Payload(BadPayload(m))) => http::respond(&mut cx.s, 400, &fail(m)),
        Err(RouteError::Answer(m)) => http::respond(&mut cx.s, 500, &fail(m)),
        Err(RouteError::Handler((code, m))) => http::respond(&mut cx.s, code, &fail(m)),
    }
    true
}

/// The control routes' answer on the port: none (they are on the server's socket)
pub(super) fn not_on_port(method: &str, path: &str) -> Value {
    fail(format!("no route {method} {path} (the control routes are on the server's socket)"))
}

/// No route
pub(super) fn no_route(method: &str, path: &str) -> Value {
    fail(format!("no route {method} {path}"))
}
