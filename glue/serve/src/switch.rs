//! The model switcher (`nextsycl switch`): one OpenAI endpoint for a chat front end (Open WebUI) over the one model
//! server that runs at a time. It lists every registered chat model; a request naming one that is not loaded asks
//! the owner of the cards (the video studio's `llm.mode`, which also knows when a render holds a GPU) to swap, waits
//! until the server answers as that model, then passes the request through - streamed answers included. A request
//! for the loaded model goes straight through.
//!
//! Two clients wanting different models must not take the card from each other mid-conversation: a swap waits for
//! one already in progress, and the loaded model is not swapped out while it is answering or within `in_use` of its
//! last request through here - that request gets a 409 naming the loaded model. Per-model switches from the
//! registry: `tools: false` drops a request's tool definitions, `tasks: false` declines Open WebUI's background
//! tasks ("### Task:" prompts). The log carries sizes only, never content.
//!
//! A request may carry `X-Keep-Up-S: <seconds>` (Open WebUI's connection sends it; empty or not a number: 300): the
//! model is kept that long after the request ends - the front door does not stop it to make room for pictures,
//! sound or clips meanwhile (`GET /internal_api/keep` says which models are kept and for how long). A request without the header
//! keeps nothing: once it is answered, the model may be preempted. `GET /internal_api/idle` says the idle unload's clock (the
//! front door's `unload_in_s`).
//!
//! With `idle`, the loaded model is unloaded (the studio's llm.mode "none") once nothing has asked for it that long
//! and it is not answering; the next request loads it again. A model pinned or held stays (the registry's `pinned`,
//! the front door's holds in `holds`, this switcher's own keeps), and a pinned or reserved one is not swapped out
//! for another: that request gets 503 no_room.
//!
//! In maintenance (crate::maintenance: the front door's notice beside the registry), chat requests are answered with
//! the notice (503, Retry-After) and no model is loaded; the list stays as it is.
//!
//! With an image server (`images`), OpenAI's picture routes (`/v1/images/generations`, `/v1/images/edits`) go to its /internal_api/v1/images/... and its
//! model is listed beside the chat ones while it answers - one base URL for a front end's chat and pictures.

use std::collections::HashMap;
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::http::{self, Conn, Target};

/// A chat model the registry offers: its id (the front end's, the studio's mode and the name the server answers
/// under), title, whether it takes tools and background tasks
#[derive(Clone, Debug)]
pub struct Model {
    pub id: String,
    pub title: String,
    pub tools: bool,
    pub tasks: bool,
    /// never unloaded or swapped out (system.pin)
    pub pinned: bool,
    /// the cards it loads on (empty: every card); a GPU run holding any of them keeps it from loading (crate::gpulock)
    pub gpus: Vec<usize>,
}

/// The registry's enabled chat models, read on every request (an added or disabled model shows at once)
pub type Models = Box<dyn Fn() -> Vec<Model> + Send + Sync>;

pub struct Switch {
    pub models: Models,
    /// old ids -> registered ones (chats that named a model by an earlier id keep working; not listed)
    pub aliases: HashMap<String, String>,
    /// the model server
    pub upstream: Target,
    /// the studio's llm.mode route (host:port and path)
    pub studio: (Target, String),
    /// how long a swap may take (a render can hold the card longer than a load)
    pub wait: Duration,
    pub in_use: Duration,
    /// the image server (`nextsycl image start`), when there is one
    pub images: Option<Target>,
    /// unload the chat model after this long without a request
    pub idle: Option<Duration>,
    /// maintenance mode's notice file (crate::maintenance), read on every request
    pub maintenance: Option<std::path::PathBuf>,
    /// the GPU run lock (crate::gpulock): while a run holds it no model is loaded or swapped in
    pub gpu_lock: Option<std::path::PathBuf>,
    /// the front door's holds (crate::hold), read before a swap or an idle unload
    pub holds: Option<std::path::PathBuf>,
    swap: Mutex<()>,
    last_use: Mutex<HashMap<String, Instant>>,
    /// model id -> kept until (X-Keep-Up-S)
    keep: Mutex<HashMap<String, Instant>>,
}

/// The default of an X-Keep-Up-S header that gives no number
pub const KEEP_UP_S: u64 = 300;

/// A request's X-Keep-Up-S: none (the header absent), else its seconds (a day at most; not a number: KEEP_UP_S)
pub fn keep_up_s(head: &[u8]) -> Option<u64> {
    http::header(head, "x-keep-up-s").map(|v| v.trim().parse::<f64>().ok().filter(|x| *x >= 0.0).map_or(KEEP_UP_S, |x| (x as u64).min(86400)))
}

/// Python's truth for a JSON value the studio sends (null, false, "" and 0 are false)
fn truthy(v: &Value) -> bool {
    !(v.is_null() || v == &json!(false) || v == &json!("") || v == &json!(0))
}

fn err(code: u16, m: impl Into<String>) -> (u16, Value) {
    (code, json!({"error": {"message": m.into(), "type": "model_unavailable"}}))
}

impl Switch {
    pub fn new(models: Models, aliases: HashMap<String, String>, upstream: Target, studio_url: &str, wait: Duration, in_use: Duration)
               -> Result<Switch, String> {
        let (host, path) = http::split_url(studio_url)?;
        Ok(Switch { models, aliases, upstream, studio: (Target::Tcp(host), path), wait, in_use, images: None, idle: None, maintenance: None, gpu_lock: None, holds: None, swap: Mutex::new(()), last_use: Mutex::new(HashMap::new()), keep: Mutex::new(HashMap::new()) })
    }

    pub fn run(self: Arc<Self>, addr: &str) -> Result<(), String> {
        let l = TcpListener::bind(addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
        if let Some(idle) = self.idle {
            let me = self.clone();
            std::thread::spawn(move || me.unload_idle(idle));
        }
        eprintln!("model switch on {addr} -> {}, swaps via http://{}{}", self.upstream, self.studio.0, self.studio.1);
        for c in l.incoming().flatten() {
            let me = self.clone();
            std::thread::spawn(move || me.handle(Conn::Tcp(c)));
        }
        Ok(())
    }

    /// Every 30 s: the loaded model unloaded when nobody has asked for it for `idle` (a model loaded from elsewhere
    /// counts from when it was first seen here), unless it is answering or a swap runs
    fn unload_idle(&self, idle: Duration) {
        loop {
            std::thread::sleep(Duration::from_secs(30));
            let models = (self.models)();
            let Some(on) = self.loaded().and_then(|c| self.served(&c, &models)) else { continue };
            let since = *self.last_use.lock().unwrap().entry(on.clone()).or_insert_with(Instant::now);
            if since.elapsed() < idle || self.busy() || self.stays(&on, &models) {
                continue;
            }
            let Ok(_g) = self.swap.try_lock() else { continue };
            eprintln!("{on}: idle for {} min - unloading (the next request loads it again)", idle.as_secs() / 60);
            match self.studio(Some("none")) {
                Ok(_) => {
                    self.last_use.lock().unwrap().remove(&on);
                }
                Err(e) => eprintln!("  the studio's llm.mode: {e}"),
            }
        }
    }

    /// Whether the idle timer leaves the model up: pinned, held by the door, or kept here
    fn stays(&self, id: &str, models: &[Model]) -> bool {
        let kept = self.keep.lock().unwrap().get(id).is_some_and(|until| *until > Instant::now());
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let held = self.holds.as_deref().is_some_and(|f| crate::hold::read(f).get(id).is_some_and(|h| h.left(t) > 0.0));
        kept || held || models.iter().any(|m| m.id == id && m.pinned)
    }

    /// Why `id`, loaded, gives no way to another chat model: pinned or reserved (a keep yields, as it always has)
    fn no_swap(&self, id: &str, models: &[Model]) -> Option<String> {
        if models.iter().any(|m| m.id == id && m.pinned) {
            return Some(format!("pinned: {id} (unpin to free the room)"));
        }
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let left = self.holds.as_deref().and_then(|f| crate::hold::read(f).get(id).map(|h| h.reserved(t))).unwrap_or(0.0);
        (left > 0.0).then(|| format!("held by rsvp_s: {id} ({left:.0} s more)"))
    }

    /// The studio's llm.mode: its state, or (with a mode) a swap to it
    fn studio(&self, mode: Option<&str>) -> Result<Value, String> {
        let body = mode.map_or_else(|| json!({}), |m| json!({"mode": m}));
        let v = http::call_for(&self.studio.0, "POST", &self.studio.1, Some(&body), if mode.is_some() { 300 } else { 15 })?;
        Ok(v.get("result").cloned().unwrap_or(v))
    }

    /// The id the model server answers as now, or none while nothing is up
    fn loaded(&self) -> Option<String> {
        let v = http::call_for(&self.upstream, "GET", "/v1/models", None, 4).ok()?;
        let m = v["data"].get(0)?;
        let up = m["status"]["value"].as_str().unwrap_or("loaded") == "loaded";
        up.then(|| m["id"].as_str().map(str::to_string)).flatten()
    }

    /// The registered id for what the server answers as: the longest id it ends with (ids extend one another:
    /// a model and its long-context variants)
    fn served(&self, cur: &str, models: &[Model]) -> Option<String> {
        models.iter().filter(|m| cur.ends_with(&m.id)).max_by_key(|m| m.id.len()).map(|m| m.id.clone())
    }

    /// Whether the model server is answering right now (any client)
    fn busy(&self) -> bool {
        http::call_for(&self.upstream, "GET", "/internal_api/status", None, 4).ok().and_then(|v| v["busy"].as_bool()).unwrap_or(false)
    }

    /// `want` loaded, swapping if another model holds the server: an error to answer with, or none
    fn ensure(&self, want: &Model) -> Option<(u16, Value)> {
        let _g = self.swap.lock().unwrap_or_else(|p| p.into_inner());
        // the server already answers as the model wanted: straight through. The studio says `starting` until its
        // starter's next look (every 10 s before 2026-12-11) and its status is cached 5 s: waiting that out held the
        // first follow-up after a load 3-8 s (2026-12-11, Qwen4-35B-A3B: 7 s with the model up and idle)
        let models = (self.models)();
        if self.loaded().as_deref().and_then(|c| self.served(c, &models)).as_deref() == Some(want.id.as_str()) {
            return None;
        }
        // a swap in progress (from anywhere) finishes first
        let t0 = Instant::now();
        while t0.elapsed() < self.wait {
            match self.studio(None) {
                Ok(s) if truthy(&s["starting"]) => std::thread::sleep(Duration::from_secs(3)),
                _ => break,
            }
        }
        let cur = self.loaded();
        let other = cur.as_deref().and_then(|c| self.served(c, &models));
        if other.as_deref() == Some(want.id.as_str()) {
            return None;
        }
        if let Some(why) = other.as_deref().and_then(|o| self.no_swap(o, &models)) {
            return Some((503, json!({"error": {"message": format!("the chat server holds one model at a time and {why}; {} loads once it is released", want.title), "type": "model_unavailable", "code": "no_room", "retryable": true}})));
        }
        if let Some(c) = &cur {
            let recent = other.as_ref().is_some_and(|o| self.last_use.lock().unwrap().get(o).is_some_and(|t| t.elapsed() < self.in_use));
            if recent || self.busy() {
                let oname = other.as_ref().and_then(|o| models.iter().find(|m| &m.id == o)).map_or(c.clone(), |m| m.title.clone());
                return Some(err(409, format!("{oname} is loaded and in use; switching to {} would cut that conversation off. Try again in a minute, or pick {oname}.",
                                             want.title)));
            }
        }
        // a GPU run holds the cards (or one of the model's): nothing loads beside it
        if let Some((f, t)) = self.gpu_lock.as_deref().and_then(|f| crate::gpulock::taken(f).map(|t| (f, t))).filter(|(_, t)| t.bars(&want.gpus, true)) {
            return Some((503, json!({"error": {"message": crate::gpulock::message(f, &t), "type": "cards_taken", "code": "cards_taken"}})));
        }
        if let Err(e) = self.studio(Some(&want.id)) {
            return Some(err(503, format!("the model switch (the studio's llm.mode) did not answer: {e}")));
        }
        let t0 = Instant::now();
        while t0.elapsed() < self.wait {
            if self.loaded().as_deref().and_then(|c| self.served(c, &models)).as_deref() == Some(want.id.as_str()) {
                return None;
            }
            std::thread::sleep(Duration::from_secs(3));
        }
        let why = match self.studio(None) {
            Ok(s) if s["mode"] == want.id.as_str() && !truthy(&s["starting"]) => " (a video render holds the GPU)",
            _ => "",
        };
        Some(err(503, format!("{} did not come up in {} minutes{why}", want.title, self.wait.as_secs() / 60)))
    }

    fn handle(&self, mut s: Conn) {
        let req = match http::read_request(&mut s) {
            Ok(r) => r,
            Err(e) => return http::respond(&mut s, 400, &json!({"error": {"message": e}})),
        };
        // OpenAI's two picture routes, to the image server's own (under /internal_api/: only this switcher and the front
        // door call it); nothing else of the images API is passed on
        let pictures = req.method == "POST" && matches!(req.path.as_str(), "/v1/images/generations" | "/v1/images/edits");
        if let Some(img) = self.images.as_ref().filter(|_| pictures) {
            eprintln!("images: {} {} ({} bytes)", req.method, req.path, req.body.len());
            if let Err(e) = http::forward_to(&mut s, img, &req, &format!("/internal_api{}", req.target)) {
                eprintln!("  passing it on: {e}");
                if e.contains("does not answer") {
                    http::respond(&mut s, 502, &json!({"error": {"message": "the image server is not running (nextsycl image start)"}}));
                }
            }
            return;
        }
        if req.method == "GET" && req.path == "/v1/models" {
            let models = (self.models)();
            let cur = self.loaded();
            let on = cur.as_deref().and_then(|c| self.served(c, &models));
            let mut data: Vec<Value> = models.iter().map(|m| json!({"id": m.id, "object": "model", "owned_by": "nextsycl", "name": m.title,
                                                                     "loaded": on.as_deref() == Some(m.id.as_str())})).collect();
            // the image server's model, while it answers
            if let Some(v) = self.images.as_ref().and_then(|t| http::call_for(t, "GET", "/internal_api/v1/models", None, 2).ok()) {
                data.extend(v["data"].as_array().into_iter().flatten().map(|m| json!({"id": m["id"], "object": "model", "owned_by": "nextsycl",
                                                                                      "name": m["id"], "loaded": true, "kind": "image"})));
            }
            return http::respond(&mut s, 200, &json!({"object": "list", "data": data}));
        }
        // the idle unload's clock, for the front door's unload_in_s: the idle time (null: off) and each model's seconds
        // since its last request here (the loaded one counted from when it was first seen, as unload_idle counts)
        if req.method == "GET" && req.path == "/internal_api/idle" {
            let models = (self.models)();
            let on = self.loaded().and_then(|c| self.served(&c, &models));
            if let (Some(on), Some(_)) = (&on, self.idle) {
                self.last_use.lock().unwrap().entry(on.clone()).or_insert_with(Instant::now);
            }
            let since: serde_json::Map<String, Value> = self.last_use.lock().unwrap().iter().map(|(m, t)| (m.clone(), json!(t.elapsed().as_secs_f64()))).collect();
            let stays = on.as_deref().is_some_and(|m| self.stays(m, &models));
            return http::respond(&mut s, 200, &json!({"idle_unload_s": self.idle.map(|d| d.as_secs()), "loaded": on, "stays": stays, "idle_s": since}));
        }
        if req.method == "GET" && req.path == "/internal_api/keep" {
            let kept: serde_json::Map<String, Value> = self.keep.lock().unwrap().iter()
                .filter_map(|(m, until)| until.checked_duration_since(Instant::now()).map(|d| (m.clone(), json!(d.as_secs_f64().round()))))
                .collect();
            return http::respond(&mut s, 200, &json!({"kept": kept}));
        }
        // OpenAI's chat route and nothing else (the model server's other routes are its own)
        if !(req.method == "POST" && req.path == "/v1/chat/completions") {
            return http::respond(&mut s, 404, &json!({"error": {"message": format!("no route {} {} (GET /v1/models, POST /v1/chat/completions, POST /v1/images/generations | edits)", req.method, req.path)}}));
        }
        if let Some(n) = self.maintenance.as_deref().and_then(crate::maintenance::read) {
            let m = crate::maintenance::message(&n);
            eprintln!("refused: maintenance");
            let body = json!({"error": {"message": m, "type": "maintenance", "code": "maintenance"}});
            let extra = format!("Retry-After: {}\r\n", n["retry_after_s"].as_u64().unwrap_or(900));
            return http::respond_bytes(&mut s, 503, "application/json", body.to_string().as_bytes(), &extra);
        }
        let mut body: Value = serde_json::from_slice(&req.body).unwrap_or(Value::Null);
        let mut changed = false;
        let mut want = body["model"].as_str().map(str::to_string);
        if let Some(new) = want.as_ref().and_then(|w| self.aliases.get(w)).cloned() {
            body["model"] = json!(new);
            want = Some(new);
            changed = true;
        }
        let model = want.as_ref().and_then(|w| (self.models)().into_iter().find(|m| &m.id == w));
        if let Some(m) = &model {
            let msgs = body["messages"].as_array().cloned().unwrap_or_default();
            let mut by_role: std::collections::BTreeMap<String, usize> = Default::default();
            for x in &msgs {
                let n = x["content"].as_str().map_or_else(|| x["content"].to_string().len(), str::len);
                *by_role.entry(x["role"].as_str().unwrap_or("?").to_string()).or_default() += n;
            }
            let tools = body["tools"].as_array().map_or(0, Vec::len);
            let tool_chars = if body["tools"].is_null() { 2 } else { body["tools"].to_string().len() };
            let others: Vec<&String> = body.as_object().map(|o| o.keys().filter(|k| !["messages", "tools", "model"].contains(&k.as_str())).collect()).unwrap_or_default();
            eprintln!("request for {}: {} messages, chars by role {by_role:?}, {tools} tools ({} chars), max_tokens {}, other keys {others:?}",
                      m.id, msgs.len(), tool_chars, body["max_tokens"]);
            if !m.tasks {
                let last = msgs.iter().rev().find(|x| x["role"] == "user").and_then(|x| x["content"].as_str()).unwrap_or("");
                if last.trim_start().starts_with("### Task:") {
                    eprintln!("  a background task: declined for this model");
                    let (c, v) = err(503, format!("{} does not take background tasks", m.title));
                    return http::respond(&mut s, c, &v);
                }
            }
            if !m.tools {
                let a = body.as_object_mut().map(|o| o.remove("tools").is_some() | o.remove("tool_choice").is_some()).unwrap_or(false);
                if a {
                    eprintln!("  tools dropped for this model");
                    changed = true;
                }
            }
            if let Some((c, v)) = self.ensure(m) {
                eprintln!("  {}", v["error"]["message"].as_str().unwrap_or(""));
                return http::respond(&mut s, c, &v);
            }
            self.last_use.lock().unwrap().insert(m.id.clone(), Instant::now());
        }
        let bytes = if changed { serde_json::to_vec(&body).unwrap_or_default() } else { req.body.clone() };
        if let Err(e) = http::forward_body(&mut s, &self.upstream, &req, &bytes) {
            eprintln!("  passing it on: {e}");
            // nothing was sent yet when the server did not answer at all (else the client went away mid-answer)
            if e.contains("does not answer") {
                http::respond(&mut s, 502, &json!({"error": {"message": format!("the model server is not answering: {e}")}}));
            }
        }
        if let Some(m) = &model {
            self.last_use.lock().unwrap().insert(m.id.clone(), Instant::now());
            // kept from the end of the answer
            if let Some(k) = keep_up_s(&req.head) {
                self.keep.lock().unwrap().insert(m.id.clone(), Instant::now() + Duration::from_secs(k));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sw(holds: Option<std::path::PathBuf>) -> Switch {
        let mut s = Switch::new(Box::new(Vec::new), HashMap::new(), Target::Tcp("127.0.0.1:1".into()), "http://127.0.0.1:1/internal_api/studio/llm.mode",
                                Duration::from_secs(1), Duration::from_secs(1)).unwrap();
        s.holds = holds;
        s
    }

    fn model(id: &str, pinned: bool) -> Model {
        Model { id: id.into(), title: id.into(), tools: true, tasks: true, pinned, gpus: vec![0] }
    }

    #[test]
    fn a_pinned_or_reserved_model_stays_and_a_keep_only_stays_from_idle() {
        let dir = std::env::temp_dir().join(format!("nextsycl-switch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = crate::hold::file_beside(&dir.join("models.json"));
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
        let mut h = crate::hold::Holds::new();
        crate::hold::grant_rsvp(&mut h, "reserved", 600.0, 86400.0, t);
        crate::hold::grant_keep(&mut h, "kept", 600, 86400.0, t);
        crate::hold::write(&f, &h).unwrap();
        let s = sw(Some(f));
        let m = vec![model("pinned", true), model("plain", false), model("reserved", false), model("kept", false)];
        assert!(s.no_swap("pinned", &m).unwrap().starts_with("pinned: pinned (unpin"));
        assert!(s.no_swap("reserved", &m).unwrap().starts_with("held by rsvp_s: reserved ("));
        assert!(s.no_swap("kept", &m).is_none(), "another chat model may still take a kept one");
        assert!(s.no_swap("plain", &m).is_none());
        assert!(s.stays("pinned", &m) && s.stays("reserved", &m) && s.stays("kept", &m), "the idle timer leaves all three");
        assert!(!s.stays("plain", &m));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A server on a free local port answering every request with `body` (200, JSON), for `n` requests
    fn answers(body: &'static str, n: usize) -> Target {
        use std::io::{Read, Write};
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            for c in l.incoming().take(n).flatten() {
                let mut c = c;
                // the whole request (headers, then Content-Length bytes) before answering: answering and closing after
                // one read() can reset a client still sending, which reads as "nothing up" (flaky under load, 2026-12-11)
                let mut req = Vec::new();
                let mut buf = [0u8; 4096];
                loop {
                    let Ok(n) = c.read(&mut buf) else { break };
                    if n == 0 { break; }
                    req.extend_from_slice(&buf[..n]);
                    if let Some(end) = req.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&req[..end]).to_ascii_lowercase();
                        let len = head.lines().find_map(|l| l.strip_prefix("content-length:")).and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
                        if req.len() >= end + 4 + len { break; }
                    }
                }
                let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            }
        });
        Target::Tcp(addr)
    }

    #[test]
    fn the_loaded_model_goes_straight_through_while_the_studio_still_says_starting() {
        // the studio's starter has not looked again since the load: it says starting (2026-12-11: the first follow-up
        // after a load waited for it, 7 s)
        let studio = answers(r#"{"result": {"mode": "m", "starting": "m"}}"#, 64);
        let up = answers(r#"{"object": "list", "data": [{"id": "m", "status": {"value": "loaded"}}]}"#, 64);
        let mut s = Switch::new(Box::new(|| vec![model("m", false)]), HashMap::new(), up, "http://127.0.0.1:1/internal_api/studio/llm.mode",
                                Duration::from_secs(60), Duration::from_secs(1)).unwrap();
        s.studio.0 = studio;
        let t0 = Instant::now();
        assert!(s.ensure(&model("m", false)).is_none(), "the model asked for is the one up");
        assert!(t0.elapsed() < Duration::from_secs(2), "no wait for the studio's starter: {:?}", t0.elapsed());
    }

    #[test]
    fn the_keep_header_says_how_long() {
        let h = |v: &str| format!("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n{v}\r\n").into_bytes();
        assert_eq!(keep_up_s(&h("")), None);
        assert_eq!(keep_up_s(&h("X-Keep-Up-S: 120\r\n")), Some(120));
        assert_eq!(keep_up_s(&h("x-keep-up-s: \r\n")), Some(KEEP_UP_S));
        assert_eq!(keep_up_s(&h("X-Keep-Up-S: soon\r\n")), Some(KEEP_UP_S));
        assert_eq!(keep_up_s(&h("X-Keep-Up-S: 999999\r\n")), Some(86400));
    }
}
