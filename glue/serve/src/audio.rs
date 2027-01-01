//! The audio server: the reference server's speech endpoint (SGLang-Omni's, which MiniMax Music 3 ships with) over one
//! audio engine (`nextsycl_audio::AudioEngine`), and with `wfe` a web page that drives it with every option it has.
//!
//! Every route but the page's and /health is internal (docs/api-standard.md): the front door calls it, the page reaches
//! it through the door's /open/<id>/. The answers link files by the door's public (deprecated) /v1/audio/files/<f>;
//! this server serves them at /internal_api/files/<f>.
//!
//! ```text
//!   POST /internal_api/v1/audio/speech a song: {input: the lyrics, instructions: the description, seed, max_new_tokens
//!                                 (frames, 25 a second) | seconds, response_format: wav (the file) | url (JSON with its
//!                                 link)} and ours: steps, cfg, options {NAME: value} (the engine's own: /api/info);
//!                                 speech: {input: the text, voice, language, instructions (its style; a designed
//!                                 voice's description), ref_audio (base64 WAV / data URL: a voice to clone),
//!                                 ref_text, continue_from (a speech file made here: its last sentences are the
//!                                 reference, after the voice's - the voice carries on), seconds (the most), seed,
//!                                 response_format (wav | pcm | mp3 | opus | aac | flac | url), speed (0.25 - 4),
//!                                 sample_rate, options}; OpenAI's own shape - pcm (16-bit mono, 24 kHz) and the
//!                                 encoded formats are always sent as the sound is made, `Transfer-Encoding:
//!                                 chunked` (curl ... --output - | ffplay -f s16le -ar 24k -ac 1 -nodisp -); wav
//!                                 with stream: true / stream_format: audio (unknown lengths); the rate is in
//!                                 X-Sample-Rate. Another format, speed or rate goes through ffmpeg. `input` as a
//!                                 list of texts: said in turn as ONE stream (the same voice and seed, `gap`
//!                                 seconds between, 0.3), stream_format: sse - speech.audio.delta events (base64
//!                                 16-bit PCM), then speech.audio.done with the file's link (an engine that does not
//!                                 stream sends its sound whole at the end)
//!   POST /internal_api/v1/audio/transcriptions a recording written down (a recogniser: whisper): {audio (base64 of WAV, MP3, FLAC, Ogg,
//!                                 M4A, or a data URL), language (a code or a name; none: detected), words (bool, true:
//!                                 each word timed), translate (into English), prompt (text leading the first window),
//!                                 options} -> {text, language, duration, segments [{start, end, text}], words [{start,
//!                                 end, text, probability}], nextsycl: {took, wh}} (JSON only, no multipart form)
//!   POST /internal_api/audio/edit speech editing (an engine that edits: zonos3-mini): {audio (the recording, <= 30 s),
//!                                 original_text, target_text, model?, seed?, language?, options?, response_format
//!                                 (url, the default: JSON {created, data [{url ...}], regions [{original, edited,
//!                                 old_words}], nextsycl {took, seconds, seed}} | wav)}
//!   POST /internal_api/audio/isolate a recording's voice and background (a voice isolator: voice-isolator): {audio,
//!                                 model?, lookahead_ms? (a streaming model's), chunk_seconds?, overlap_seconds? (an
//!                                 offline model's), background? (default true), options?, response_format (url, the
//!                                 default: JSON {created, data [{url, role: voice | background ...}], nextsycl {took,
//!                                 seconds, rate, lookahead_ms}} | wav: the voice's float WAV)}
//!   POST /internal_api/audio/styletransfer a recording re-spoken in another voice (a voice converter: cosyvoice3-vc): {source,
//!                                 target (a recording of the voice) | voice (a saved voice), model?, seed?, rate?, options?,
//!                                 response_format (url, the default: JSON {created, data [{url ...}], nextsycl {took,
//!                                 seconds, rate, seed, voice}} | wav: the float WAV)}
//!   GET  /internal_api/files/<f>  a song made here (saved in the output directory; byte ranges for seeking)
//!   GET  /internal_api/v1/realtime a live conversation with a full-duplex speech model (Sophon-Realtime): the request
//!                                 upgraded to a WebSocket of OpenAI Realtime's events (crate::realtime)
//!   POST /internal_api/cancel              stops the request running (between frames or steps)
//!   GET  /internal_api/v1/models, /health
//!   GET  /internal_api/info                the model, its defaults and limits, its options
//!   GET  /internal_api/progress            the request running: its phase (prompt, tokens, flow, decode), how far, seconds
//!   GET  /internal_api/history             the songs in the output directory, newest first (their settings from the WAVs)
//!   GET  /internal_api/gpu                 the card: VRAM, power, temperatures
//!   GET  /, /ui/..., /static/...  the web front end (--wfe: wfe/audio, built into dist/wfe; H3's scheme)
//! ```
//!
//! One request runs at a time (one engine on its GPU), or as many as the engine makes together (`AudioEngine::batch`:
//! a speech engine that advances several requests a frame at a time); the others wait their turn.

use std::collections::VecDeque;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use nextsycl_audio::{AudioEngine, AudioRequest};
use nextsycl_core::Gpu;
use serde_json::{json, Value};

use crate::http::{self, Conn};
use crate::page::Cx;
use crate::speechfmt::{self, Fmt, PCM_RATE};
use crate::serve::cors_headers;
use crate::telemetry::Telemetry;

pub mod routes;

/// The audio server's routes, described (`nextsycl gen-api`: wfe/audio's client, docs/api/audio.openapi.yml)
pub fn route_infos() -> Vec<rpcgen::RouteInfo> {
    routes::infos()
}

/// The model card's `defaults.steps` / `defaults.cfg`: the model's setting, above the engine's coded value (which stays
/// the fallback when the card says nothing)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CardDefaults {
    pub steps: Option<u32>,
    pub cfg: Option<f32>,
}

/// The most flow steps a card or a request may ask for
pub const MAX_STEPS: u32 = 100;
/// The largest guidance
pub const MAX_CFG: f32 = 20.0;

impl CardDefaults {
    /// From a registry entry (the card's `defaults`); an out-of-range value is an error (steps 1..=100, cfg 0..=20)
    pub fn from_entry(m: &Value) -> Result<CardDefaults, String> {
        let d = &m["defaults"];
        let steps = match &d["steps"] {
            Value::Null => None,
            v => Some(v.as_u64().filter(|s| (1..=MAX_STEPS as u64).contains(s)).ok_or(format!("defaults.steps {v}: a whole number from 1 to {MAX_STEPS}"))? as u32),
        };
        let cfg = match &d["cfg"] {
            Value::Null => None,
            v => Some(v.as_f64().filter(|c| (0.0..=MAX_CFG as f64).contains(c)).ok_or(format!("defaults.cfg {v}: from 0 to {MAX_CFG}"))? as f32),
        };
        Ok(CardDefaults { steps, cfg })
    }

    /// The card's setting reaches the engine as the request's own where the request has none (an engine reads `req.steps` first)
    pub fn fill(&self, coded: nextsycl_audio::Defaults, req: &mut nextsycl_audio::AudioRequest) {
        if req.steps.is_none() && coded.steps > 0 {
            req.steps = self.steps;
        }
        if req.cfg.is_none() {
            req.cfg = self.cfg;
        }
    }

    /// The engine's defaults with the card's over them: steps only for an engine with a flow stage (coded steps > 0:
    /// the others have no steps to set), guidance whenever the card gives it
    pub fn over(&self, mut d: nextsycl_audio::Defaults) -> nextsycl_audio::Defaults {
        if d.steps > 0 {
            d.steps = self.steps.unwrap_or(d.steps);
        }
        d.cfg = self.cfg.unwrap_or(d.cfg);
        d
    }
}

pub struct AudioServer {
    /// the model id clients name
    pub model: String,
    /// the card's steps and guidance (the settings of the model: what a request without them gets)
    pub card: CardDefaults,
    /// where songs are saved (and served from); none: only returned
    pub out_dir: Option<PathBuf>,
    /// the built front ends (dist/wfe); none: no page
    pub wfe: Option<PathBuf>,
    pub cors: Vec<String>,
    gpu: Arc<Gpu>,
    tele: Arc<Telemetry>,
    /// the engine: shared by the requests it makes together (`AudioEngine::batch`), held whole to end the process
    engine: RwLock<Box<dyn AudioEngine>>,
    /// requests on the engine now (at most its batch; the others wait here)
    slots: (Mutex<usize>, Condvar),
    progress: Mutex<Value>,
    waiting: AtomicUsize,
    cancel: crate::cancel::Cancel,
    history: Mutex<VecDeque<Value>>,
    /// ends the process after an idle stretch (`--idle-exit`; none: never)
    pub idle: Option<&'static crate::idle::Idle>,
    /// when its model finished loading (Unix seconds): /api/info's `loaded_at`
    loaded_at: f64,
    /// this process's card memory once the model was loaded (MiB), and whether to end after the request in hand: a
    /// GPU error, or memory grown well past the loaded model's (caches that keep a piece of every request's shape) -
    /// the front door starts a fresh server for the next request, so a leak never fills the card
    vram_loaded: AtomicU64,
    retire: AtomicBool,
    /// live conversations open (/v1/realtime): the server is busy while one is
    sessions: AtomicUsize,
}

/// A float32 setting as JSON without its binary tail (1.7, not 1.7000000476837158)
fn f(x: f32) -> Value {
    json!(((x as f64) * 1e4).round() / 1e4)
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn err(m: impl Into<String>) -> Value {
    json!({"error": {"message": m.into(), "type": "invalid_request_error"}})
}

/// The page's app (a directory of dist/wfe) for the loaded engine: one page a model (user 2026-12-11), each with that model's controls
/// and nothing else - picked by the engine's arch (the two voice converters by arch and by converting); an arch without a page of its
/// own yet keeps the generic audio page (wfe/audio)
fn page_app(arch: &str, converts: bool) -> &'static str {
    match (converts, arch) {
        (true, "cosyvoice3") => "cosyvoice3vc",
        (true, "seedvc") => "seedvcsing",
        (false, "qwen3-tts") => "qwen3tts",
        (false, "minimax-music3") => "minimaxmusic3",
        (false, "breeze-tts-2") => "breezetts2",
        (false, "omnivoice") => "omnivoice",
        (false, "s2-pro" | "drama-3") => "s2pro",
        (false, "acestep") => "acestep",
        (false, "yue2") => "yue2",
        (false, "gepard") => "gepard",
        (false, "voxtral-tts") => "voxtraltts",
        (false, "vibevoice") => "vibevoice",
        (false, "auk") => "auk",
        (false, "dotstts") => "dotstts",
        (false, "fireredtts3") => "fireredtts3",
        (false, "voxcpm2") => "voxcpm2",
        (false, "ming3") => "ming3",
        (false, "zonos3") => "zonos3",
        (false, "libra-tts") => "libratts",
        (false, "whisper") => "whisper",
        (false, "voice-isolator") => "voiceisolator",
        (false, "haru") => "haru",
        (false, "sophon-realtime") => "sophonrealtime",
        (false, "mosssfx") => "mosssfx",
        _ => "audio",
    }
}

/// A song's history entry from its file: the description (INAM), lyrics (ILYR), settings (ICMT, JSON)
fn entry(p: &std::path::Path, created: u64) -> Option<Value> {
    let (info, seconds) = nextsycl_audio::wav_info(p).ok()?;
    let get = |k: &str| info.iter().find(|(i, _)| i == k).map(|(_, v)| v.clone());
    let mut e: Value = get("ICMT").and_then(|c| serde_json::from_str(&c).ok()).unwrap_or_else(|| json!({}));
    e["url"] = json!(format!("/v1/audio/files/{}", p.file_name()?.to_string_lossy()));
    e["prompt"] = json!(get("INAM").unwrap_or_default());
    e["lyrics"] = json!(get("ILYR").unwrap_or_default());
    e["seconds"] = json!(seconds);
    if e.get("created").is_none() {
        e["created"] = json!(created);
    }
    Some(e)
}

/// Whether a history entry (its ICMT settings) says `model` made it: a page shows its own model's sound only (user 2026-12-11),
/// not every audio model's from the shared folder; older files without a model are nobody's
fn made_by(e: &Value, model: &str) -> bool {
    e.get("model").and_then(Value::as_str) == Some(model)
}

/// The songs already in `dir` made by `model`, newest first
fn earlier(dir: &std::path::Path, model: &str) -> VecDeque<Value> {
    let mut files: Vec<(SystemTime, PathBuf)> = std::fs::read_dir(dir).into_iter().flatten().flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "wav"))
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    files.sort_by_key(|f| std::cmp::Reverse(f.0));
    files.truncate(200);
    files.into_iter().filter_map(|(t, p)| entry(&p, t.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)))
        .filter(|e| made_by(e, model)).collect()
}

/// A Range header's first span ("bytes=a-b", "bytes=a-", "bytes=-n") within `len` bytes
pub(crate) fn range(head: &[u8], len: usize) -> Option<(usize, usize)> {
    let h = String::from_utf8_lossy(head);
    let v = h.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.trim().eq_ignore_ascii_case("range").then(|| v.trim().to_string())
    })?;
    let spec = v.strip_prefix("bytes=")?.split(',').next()?.trim().to_string();
    let (a, b) = spec.split_once('-')?;
    let (start, end) = match (a.trim().parse::<usize>().ok(), b.trim().parse::<usize>().ok()) {
        (Some(a), Some(b)) => (a, b.min(len.saturating_sub(1))),
        (Some(a), None) => (a, len.saturating_sub(1)),
        (None, Some(n)) => (len.saturating_sub(n), len.saturating_sub(1)),
        (None, None) => return None,
    };
    (start <= end && end < len).then_some((start, end))
}

impl AudioServer {
    pub fn new(model: String, gpu: Arc<Gpu>, engine: Box<dyn AudioEngine>, out_dir: Option<PathBuf>, wfe: Option<PathBuf>, cors: Vec<String>)
               -> Result<AudioServer, String> {
        if let Some(d) = &out_dir {
            std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
            crate::media::allow_root(d);
        }
        if let Some(w) = &wfe {
            if !crate::wfe::exists(w, "audio/index.html") {
                return Err(format!("{}: no web front end built there (./build.sh wfe)", w.display()));
            }
        }
        let tele = Telemetry::start(std::slice::from_ref(&gpu.pci));
        let history = Mutex::new(out_dir.as_deref().map(|d| earlier(d, &model)).unwrap_or_default());
        Ok(AudioServer { model, card: CardDefaults::default(), out_dir, wfe, cors, gpu, tele, engine: RwLock::new(engine), slots: Default::default(), progress: Mutex::new(json!({"busy": false})),
                         idle: None, loaded_at: crate::idle::wall(), waiting: AtomicUsize::new(0), cancel: Default::default(), history,
                         vram_loaded: AtomicU64::new(own_vram_mb()), retire: AtomicBool::new(false), sessions: AtomicUsize::new(0) })
    }

    /// Answers on `addr` until the process ends
    pub fn run(self: Arc<Self>, addr: &str) -> Result<(), String> {
        let l = TcpListener::bind(addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
        if let Some(i) = self.idle {
            // (its countdown runs from the load, not from the start of the process)
            i.touch();
            let me = self.clone();
            i.watch("nextsycl audio", Box::new(move || {
                me.waiting.load(Ordering::Relaxed) > 0 || me.sessions.load(Ordering::Relaxed) > 0
                    || me.progress.lock().map(|p| p["busy"] == true).unwrap_or(true)
            }));
        }
        eprintln!("nextsycl audio: {} on http://{addr}/v1/audio/speech{}", self.model,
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
                // work (a request, a page opened) keeps the server; the page's polling does not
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
            let h = "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, Range\r\n";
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
        if crate::page::serve(routes::table(), self, &mut cx, routes::fail) {
            return;
        }
        // an enrolment is a front-door job (it asks for a card like a load): the page reaches it through /open/<id>/
        let m = if cx.req.path == "/internal_api/voices/enroll" {
            "enrolling a voice is the front door's: open this page through it (http://<box>:8000/open/<model>/) or run nextsycl audio voice enroll".to_string()
        } else {
            format!("no route {} {}", cx.req.method, cx.req.path)
        };
        cx.json(404, &err(m));
    }

    /// Ends the process after an answer when it should (a GPU error; card memory grown past the loaded model's by
    /// more than RETIRE_GROWTH_MB or half of it) and nothing waits; the front door starts a fresh server
    fn maybe_retire(&self) {
        let (was, now) = (self.vram_loaded.load(Ordering::Relaxed), own_vram_mb());
        if was > 0 && now > was + RETIRE_GROWTH_MB.max(was / 2) {
            eprintln!("nextsycl audio: card memory {now} MiB, {was} MiB once loaded - ending so a fresh server takes the next request");
            self.retire.store(true, Ordering::Relaxed);
        }
        if !self.retire.load(Ordering::Relaxed) {
            return;
        }
        // the engine held while ending: a request that got it after this one's answer is on the card (it retires
        // the server after its own answer), and none starts while the runtime is torn down
        let Ok(_engine) = self.engine.try_write() else { return };
        if self.waiting.load(Ordering::Relaxed) == 0 {
            std::process::exit(0);
        }
    }

    /// The page: index.html with the stylesheet inlined (H3's server does the same), of the app the loaded engine gets
    fn page(&self, s: &mut Conn, cors: &str) {
        let root = self.wfe.as_ref().expect("checked by the route");
        let app = {
            let e = self.engine.read().unwrap_or_else(|p| p.into_inner());
            page_app(e.arch(), e.converter().is_some())
        };
        let dir = root.join(app);
        match (crate::wfe::text(root, &format!("{app}/index.html")), crate::wfe::text(root, &format!("{app}/style.css"))) {
            (Some(h), Some(c)) => http::respond_bytes(s, 200, "text/html; charset=utf-8", h.replace("__CSS__", &c).as_bytes(),
                                                  &format!("{cors}Cache-Control: no-cache\r\n")),
            _ => http::respond_with(s, 500, &err(format!("{}: the page is not built (./build.sh wfe)", dir.display())), cors),
        }
    }

    /// A built module or a static file: /ui/<path> from dist/wfe, /static/<f> from dist/wfe/static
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
        let Ok(e) = self.engine.try_read() else {
            // busy: what does not change
            return json!({"model": self.model, "busy": true});
        };
        let d = self.card.over(e.defaults());
        json!({
            "model": self.model, "arch": e.arch(), "lyrics": e.lyrics(), "wfe": self.wfe.is_some(),
            "recogniser": e.recogniser().map(|r| json!({"languages": r.languages, "words": r.words, "translate": r.translate})),
            "speech": e.speech().map(|sp| json!({"voices": sp.voices, "languages": sp.languages, "instructions": sp.instructions, "design": sp.design,
                                                 "clone": sp.clone, "clone_needs_text": sp.clone_needs_text, "clone_takes_text": sp.clone_takes_text,
                                                 "direction": sp.direction, "events": sp.events, "requires": sp.requires,
                                                 "speakers": sp.speakers.max(1), "enrolled": sp.enrolled})),
            "defaults": {"seconds": f(d.seconds), "max_seconds": f(d.max_seconds), "steps": d.steps, "cfg": f(d.cfg), "rate": d.rate,
                         "max_steps": MAX_STEPS, "max_cfg": f(MAX_CFG)},
            "options": e.options().iter().filter(|o| o.at != nextsycl_core::At::Load)
                .map(|o| json!({"name": o.name, "value": o.value, "help": o.help})).collect::<Vec<_>>(),
            "report": e.report(),
            "saves": self.out_dir.is_some(),
            "streams": e.streams(),
            "sources": e.sources(),
            "edits": e.edits(),
            "converter": e.converter().map(|c| json!({"max_source_seconds": c.max_source_seconds, "max_target_seconds": c.max_target_seconds, "rate": c.rate})),
            "isolator": e.isolator().map(|i| json!({"lookahead_ms": i.lookahead_ms, "default_lookahead_ms": i.default_lookahead_ms,
                                                   "chunk_seconds": i.chunk_seconds, "overlap_seconds": i.overlap_seconds})),
            "realtime": e.realtime().map(|r| json!({"input_rate": r.input_rate, "output_rate": r.output_rate, "frame_ms": r.frame_ms, "voices": r.voices,
                                                    "clone": r.clone, "languages": r.languages, "tools": r.tools})),
        })
    }

    /// A song made here, whole or the byte range asked for
    fn file(&self, s: &mut Conn, name: &str, head: &[u8], cors: &str) {
        let ok = !name.is_empty() && name.ends_with(".wav") && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) && !name.contains("..");
        let b = match (&self.out_dir, ok) {
            (Some(d), true) => std::fs::read(d.join(name)).ok(),
            _ => None,
        };
        let Some(b) = b else { return http::respond_with(s, 404, &err(format!("no song {name}")), cors) };
        let cache = "Cache-Control: max-age=31536000, immutable\r\nAccept-Ranges: bytes\r\n";
        match range(head, b.len()) {
            Some((a, z)) => http::respond_bytes(s, 206, "audio/wav", &b[a..=z], &format!("{cors}{cache}Content-Range: bytes {a}-{z}/{}\r\n", b.len())),
            None => http::respond_bytes(s, 200, "audio/wav", &b, &format!("{cors}{cache}")),
        }
    }

    /// A live conversation (/v1/realtime upgraded to a WebSocket: crate::realtime) until either side closes; saved
    /// voices by name are their recordings (with what they say, and when), cloned
    fn realtime(&self, s: Conn, req: &http::Request) {
        self.sessions.fetch_add(1, Ordering::SeqCst);
        if let Some(i) = self.idle {
            i.touch();
        }
        let lib = self.voices();
        let lookup = |name: &str| -> Option<nextsycl_audio::Reference> { lib.as_ref()?.reference(name).ok() };
        let e = self.engine.read().unwrap_or_else(|x| x.into_inner());
        if let Err(m) = crate::realtime::serve(s, req, &**e, &self.model, &lookup) {
            eprintln!("nextsycl audio: a conversation ended: {m}");
        }
        drop(e);
        self.sessions.fetch_sub(1, Ordering::SeqCst);
        if let Some(i) = self.idle {
            i.touch();
        }
    }

    /// The saved voices (beside the output directory; none without one)
    fn voices(&self) -> Option<crate::voices::Library> {
        self.out_dir.as_deref().map(crate::voices::Library::of)
    }

    /// Save a voice - a recording sent (base64 / a data: URL, any format) or a file made here - or remove one
    fn voice_op(&self, path: &str, b: &Value) -> Result<Value, String> {
        let lib = self.voices().ok_or("this server keeps no files (start it with an output directory)")?;
        let name = b["name"].as_str().unwrap_or("");
        if path.ends_with("/remove") {
            lib.remove(name)?;
            return Ok(json!({"removed": name}));
        }
        let s = |k: &str| b[k].as_str().filter(|x| !x.trim().is_empty()).map(str::to_string);
        let (bytes, from, made) = match (s("sample"), s("file")) {
            (Some(a), _) => (crate::media::bytes(&a).map_err(|e| format!("sample: {e}"))?, "a recording", Value::Null),
            (None, Some(f)) => {
                // a file made here: what it says, the voice's description (a designed one's instructions), its language
                let f = f.rsplit('/').next().unwrap_or(&f).to_string();
                let dir = self.out_dir.as_ref().expect("checked above");
                if f.contains("..") || !f.ends_with(".wav") {
                    return Err(format!("file {f}: a WAV made here"));
                }
                let p = dir.join(&f);
                (std::fs::read(&p).map_err(|e| format!("{f}: {e}"))?, "made here", entry(&p, 0).unwrap_or_default())
            }
            _ => return Err("sample (a recording, base64 or a data: URL) or file (a WAV made here)".into()),
        };
        let m = |k: &str| made[k].as_str().filter(|x| !x.trim().is_empty()).map(str::to_string);
        let text = s("text").or_else(|| m("prompt"));
        let description = s("description").or_else(|| m("instructions").filter(|_| made["cloned"] == false && made["voice"].is_null()));
        let language = s("language").or_else(|| m("language"));
        let kind = if description.is_some() && from == "made here" { "design" } else { "clone" };
        let from = match m("model") {
            Some(model) => format!("{from} ({model})"),
            None => from.to_string(),
        };
        lib.add(name, &bytes, text.as_deref(), description.as_deref(), language.as_deref(), kind, &from, b["replace"] == true)
    }

    /// Speech editing (an engine that edits: zonos3-mini): the recording with the words the target changes said anew in
    /// its voice, the rest kept - JSON with its link and the regions (response_format wav: the file's bytes)
    fn edit_speech(&self, b: &Value, base: &str) -> Result<(Option<Value>, Vec<u8>), (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let text = |k: &str| b[k].as_str().map(str::trim).filter(|x| !x.is_empty()).map(str::to_string);
        let a = text("audio").ok_or_else(|| bad("audio (the recording: base64 or a data URL): required".into()))?;
        let bytes = crate::media::bytes(&a).map_err(|e| bad(format!("audio: {e}")))?;
        let (samples, rate) = nextsycl_audio::decode_audio(&bytes).map_err(|e| bad(format!("audio: {e}")))?;
        let original = text("original_text").ok_or_else(|| bad("original_text (what the recording says): required - audio.transcribe makes one".into()))?;
        let target = text("target_text").ok_or_else(|| bad("target_text (what it should say): required".into()))?;
        let seed = b["seed"].as_u64().unwrap_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64 % 1_000_000).unwrap_or(7));
        let given: nextsycl_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.read().unwrap_or_else(|p| p.into_inner());
        // one edit at a time, as the engine's batch says
        let _slot = Slot::take(&self.slots, engine.batch());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        if !engine.edits() {
            return Err(bad(format!("{} does not edit speech (audio.edit needs a speech model whose card says edit: zonos3-mini, with its edit adapter and aligner)",
                                   self.model)));
        }
        let mut req = nextsycl_audio::EditRequest { samples, rate, original: original.clone(), target: target.clone(), language: text("language"), seed,
                                                    extra: Default::default() };
        if !given.is_empty() {
            nextsycl_core::options::resolve(&given, engine.options(), nextsycl_core::At::Request, &self.model).map_err(bad)?;
            req.extra = nextsycl_core::options::by_name(&given, engine.options());
        }
        let t0 = Instant::now();
        let p = &self.progress;
        *p.lock().unwrap() = json!({"busy": true, "prompt": target, "phase": "align", "at": 0, "of": 1, "seconds": 0});
        let out = engine.edit(&req, &mut |st| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": target, "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextsycl_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        drop(engine);
        if let Err(e) = &out {
            if gpu_failed(&e.0) {
                eprintln!("nextsycl audio: a GPU error ({}) - ending after this answer", e.0);
                self.retire.store(true, Ordering::Relaxed);
            }
        }
        let e = out.map_err(|e| crate::engine_status(e, 400))?;
        let took = t0.elapsed().as_secs_f64();
        let created = now();
        let regions: Vec<Value> = e.regions.iter()
            .map(|r| json!({"original": [r.original.0, r.original.1], "edited": [r.edited.0, r.edited.1], "old_words": r.old_words}))
            .collect();
        let meta = json!({"model": self.model, "seed": seed, "took": took, "created": created, "edit": {"original": original, "regions": regions}}).to_string();
        let wav = e.audio.wav(&[("INAM", &target), ("ICMT", &meta)]);
        let mut answer = None;
        if b["response_format"].as_str() != Some("wav") {
            let dir = self.out_dir.as_ref().ok_or_else(|| bad("response_format url: this server keeps no files (response_format wav)".into()))?;
            let name = format!("{created}-{}-edit-{seed}.wav", self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_"));
            let path = dir.join(&name);
            std::fs::write(&path, &wav).map_err(|x| (500u16, format!("{}: {x}", dir.display())))?;
            let mut v = entry(&path, created).unwrap_or_default();
            if let Some(e) = entry(&path, created) {
                let mut h = self.history.lock().unwrap();
                h.push_front(e);
                h.truncate(200);
            }
            v["url"] = json!(format!("{base}/v1/audio/files/{name}"));
            answer = Some(json!({"created": created, "data": [v], "regions": regions, "nextsycl": {"took": took, "seconds": e.audio.seconds(), "seed": seed}}));
        }
        Ok((answer, wav))
    }

    /// A recording's voice and background (a voice isolator): JSON linking the two float WAVs (response_format wav: the
    /// voice's bytes)
    fn isolate_voice(&self, b: &Value, base: &str) -> Result<(Option<Value>, Vec<u8>), (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let a = b["audio"].as_str().map(str::trim).filter(|x| !x.is_empty())
            .ok_or_else(|| bad("audio (the recording: base64 or a data URL): required".into()))?;
        let bytes = crate::media::bytes(a).map_err(|e| bad(format!("audio: {e}")))?;
        let (samples, rate) = nextsycl_audio::decode_audio(&bytes).map_err(|e| bad(format!("audio: {e}")))?;
        let num = |k: &str| -> Result<Option<f64>, (u16, String)> {
            match &b[k] {
                Value::Null => Ok(None),
                v => v.as_f64().filter(|x| x.is_finite() && *x >= 0.0).map(Some).ok_or_else(|| bad(format!("{k}: a number of at least 0"))),
            }
        };
        // a streaming model's look-ahead: one of its trained positions, 0, 20 or 40 ms
        let lookahead_ms = match &b["lookahead_ms"] {
            Value::Null => None,
            v => Some(v.as_f64().filter(|m| [0.0, 20.0, 40.0].contains(m)).ok_or_else(|| bad(format!("lookahead_ms {v}: 0, 20 or 40")))? as u32),
        };
        // the answer's rate (none: the recording's own)
        let out_rate = match &b["rate"] {
            Value::Null => None,
            v => Some(v.as_f64().filter(|r| r.fract() == 0.0 && (8000.0..=192_000.0).contains(r)).ok_or_else(|| bad(format!("rate {v}: whole Hz from 8000 to 192000")))? as u32),
        };
        if let Some(f) = b["response_format"].as_str().filter(|f| !["url", "wav"].contains(f)) {
            return Err(bad(format!("response_format {f}: url (JSON with the files' links) or wav (the voice's file)")));
        }
        let (chunk_seconds, overlap_seconds) = (num("chunk_seconds")?, num("overlap_seconds")?);
        let keep_background = b["background"] != false;
        let given: nextsycl_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.read().unwrap_or_else(|p| p.into_inner());
        let _slot = Slot::take(&self.slots, engine.batch());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        if engine.isolator().is_none() {
            return Err(bad(format!("{} does not isolate voices (audio.isolate needs a voice isolator: voice-isolator, voice-isolator-realtime)", self.model)));
        }
        let mut req = nextsycl_audio::IsolateRequest { samples, rate, out_rate, lookahead_ms, chunk_seconds, overlap_seconds, extra: Default::default() };
        if !given.is_empty() {
            nextsycl_core::options::resolve(&given, engine.options(), nextsycl_core::At::Request, &self.model).map_err(bad)?;
            req.extra = nextsycl_core::options::by_name(&given, engine.options());
        }
        let seconds = req.samples.len() as f64 / rate.max(1) as f64;
        let t0 = Instant::now();
        let p = &self.progress;
        *p.lock().unwrap() = json!({"busy": true, "prompt": "isolate", "phase": "isolate", "at": 0, "of": 1, "seconds": 0});
        let out = engine.isolate(&req, &mut |st| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": "isolate", "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextsycl_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        drop(engine);
        if let Err(e) = &out {
            if gpu_failed(&e.0) {
                eprintln!("nextsycl audio: a GPU error ({}) - ending after this answer", e.0);
                self.retire.store(true, Ordering::Relaxed);
            }
        }
        let iso = out.map_err(|e| crate::engine_status(e, 400))?;
        let took = t0.elapsed().as_secs_f64();
        let created = now();
        let meta = |role: &str| json!({"model": self.model, "took": took, "created": created, "role": role, "lookahead_ms": iso.lookahead_ms}).to_string();
        if b["response_format"].as_str() == Some("wav") {
            return Ok((None, iso.voice.wav_f32(&[("INAM", "voice"), ("ICMT", &meta("voice"))])));
        }
        let dir = self.out_dir.as_ref().ok_or_else(|| bad("response_format url: this server keeps no files (response_format wav)".into()))?;
        let tag = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() % 1_000_000).unwrap_or(0);
        let model = self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
        let mut data = Vec::new();
        let parts: Vec<(&str, &nextsycl_audio::Audio)> = if keep_background { vec![("voice", &iso.voice), ("background", &iso.background)] } else { vec![("voice", &iso.voice)] };
        for (role, a) in parts {
            let name = format!("{created}-{model}-{role}-{tag}.wav");
            let path = dir.join(&name);
            std::fs::write(&path, a.wav_f32(&[("INAM", role), ("ICMT", &meta(role))])).map_err(|x| (500u16, format!("{}: {x}", dir.display())))?;
            let mut v = entry(&path, created).unwrap_or_default();
            if let Some(e) = entry(&path, created) {
                let mut h = self.history.lock().unwrap();
                h.push_front(e);
                h.truncate(200);
            }
            v["url"] = json!(format!("{base}/v1/audio/files/{name}"));
            v["role"] = json!(role);
            v["rate"] = json!(a.rate);
            v["format"] = json!("wav, 32-bit float, mono");
            data.push(v);
        }
        Ok((Some(json!({"created": created, "data": data,
                        "nextsycl": {"took": took, "seconds": seconds, "rate": iso.voice.rate, "lookahead_ms": iso.lookahead_ms,
                                     "realtime_factor": if took > 0.0 { seconds / took } else { 0.0 }}})), Vec::new()))
    }

    /// A recording re-spoken in another voice (a voice converter): JSON linking the converted float WAV (response_format wav:
    /// its bytes). The voice is `target` (a recording of it) or `voice` (a saved voice's name)
    fn style_transfer(&self, b: &Value, base: &str) -> Result<(Option<Value>, Vec<u8>), (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let text = |k: &str| b[k].as_str().map(str::trim).filter(|x| !x.is_empty());
        let recording = |k: &str, what: &str| -> Result<nextsycl_audio::Reference, (u16, String)> {
            let a = text(k).ok_or_else(|| bad(format!("{k} ({what}: base64 or a data URL): required")))?;
            let bytes = crate::media::bytes(a).map_err(|e| bad(format!("{k}: {e}")))?;
            let (samples, rate) = nextsycl_audio::decode_audio(&bytes).map_err(|e| bad(format!("{k}: {e}")))?;
            if samples.is_empty() || rate == 0 {
                return Err(bad(format!("{k}: the recording is empty")));
            }
            Ok(nextsycl_audio::Reference { samples, rate, text: None, words: Vec::new() })
        };
        let source = recording("source", "the recording to re-speak")?;
        // the voice to speak it in: a recording of it, or a saved voice's
        let (target, saved) = match (text("target"), text("voice")) {
            (Some(_), _) => (recording("target", "a recording of the voice")?, None),
            (None, Some(v)) => {
                let lib = self.voices().ok_or_else(|| bad(format!("voice {v}: this server keeps no saved voices (target: a recording)")))?;
                if lib.get(v).is_none() {
                    return Err(bad(format!("voice {v}: no saved voice of that name")));
                }
                (lib.reference(v).map_err(bad)?, Some(v.to_string()))
            }
            (None, None) => return Err(bad("target (a recording of the voice) or voice (a saved voice's name): one is required".into())),
        };
        let out_rate = match &b["rate"] {
            Value::Null => None,
            v => Some(v.as_f64().filter(|r| r.fract() == 0.0 && (8000.0..=192_000.0).contains(r)).ok_or_else(|| bad(format!("rate {v}: whole Hz from 8000 to 192000")))? as u32),
        };
        if let Some(f) = b["response_format"].as_str().filter(|f| !["url", "wav"].contains(f)) {
            return Err(bad(format!("response_format {f}: url (JSON with the file's link) or wav (the file)")));
        }
        let seed = match &b["seed"] {
            Value::Null => 0u64,
            v => v.as_i64().filter(|s| *s >= 0).ok_or_else(|| bad(format!("seed {v}: a whole number of at least 0")))? as u64,
        };
        let given: nextsycl_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.read().unwrap_or_else(|p| p.into_inner());
        let _slot = Slot::take(&self.slots, engine.batch());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        let Some(conv) = engine.converter() else {
            return Err(bad(format!("{} does not convert voices (audio.styletransfer needs a voice converter: cosyvoice3-vc, or seed-vc-sing for singing)", self.model)));
        };
        let seconds = source.samples.len() as f64 / source.rate as f64;
        if seconds > conv.max_source_seconds {
            return Err(bad(format!("source: {seconds:.1} s; {:.0} s at most in one call (cut the recording)", conv.max_source_seconds)));
        }
        let mut req = nextsycl_audio::ConvertRequest { source, target, out_rate, seed, extra: Default::default() };
        if !given.is_empty() {
            nextsycl_core::options::resolve(&given, engine.options(), nextsycl_core::At::Request, &self.model).map_err(bad)?;
            req.extra = nextsycl_core::options::by_name(&given, engine.options());
        }
        let t0 = Instant::now();
        let p = &self.progress;
        *p.lock().unwrap() = json!({"busy": true, "prompt": "styletransfer", "phase": "convert", "at": 0, "of": 1, "seconds": 0});
        let out = engine.convert(&req, &mut |st| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": "styletransfer", "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextsycl_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        drop(engine);
        if let Err(e) = &out {
            if gpu_failed(&e.0) {
                eprintln!("nextsycl audio: a GPU error ({}) - ending after this answer", e.0);
                self.retire.store(true, Ordering::Relaxed);
            }
        }
        let audio = out.map_err(|e| crate::engine_status(e, 400))?;
        let took = t0.elapsed().as_secs_f64();
        let created = now();
        let meta = json!({"model": self.model, "took": took, "created": created, "seed": seed, "voice": saved}).to_string();
        let wav = audio.wav_f32(&[("INAM", "styletransfer"), ("ICMT", &meta)]);
        if b["response_format"].as_str() == Some("wav") {
            return Ok((None, wav));
        }
        let dir = self.out_dir.as_ref().ok_or_else(|| bad("response_format url: this server keeps no files (response_format wav)".into()))?;
        let tag = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() % 1_000_000).unwrap_or(0);
        let model = self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_");
        let name = format!("{created}-{model}-convert-{tag}.wav");
        let path = dir.join(&name);
        std::fs::write(&path, &wav).map_err(|x| (500u16, format!("{}: {x}", dir.display())))?;
        let mut v = entry(&path, created).unwrap_or_default();
        if let Some(e) = entry(&path, created) {
            let mut h = self.history.lock().unwrap();
            h.push_front(e);
            h.truncate(200);
        }
        v["url"] = json!(format!("{base}/v1/audio/files/{name}"));
        v["rate"] = json!(audio.rate);
        v["format"] = json!("wav, 32-bit float, mono");
        Ok((Some(json!({"created": created, "data": [v],
                        "nextsycl": {"took": took, "seconds": seconds, "rate": audio.rate, "seed": seed, "voice": saved,
                                     "realtime_factor": if took > 0.0 { seconds / took } else { 0.0 }}})), Vec::new()))
    }

    /// A recording written down: the engine's transcript as JSON
    fn transcribe(&self, b: &Value) -> Result<Value, (u16, String)> {
        let bad = |m: String| (400u16, m);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model && !m.starts_with("openai/whisper") && *m != "whisper-1") {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let a = b["audio"].as_str().or_else(|| b["file"].as_str()).filter(|x| !x.trim().is_empty())
            .ok_or_else(|| bad("audio (the recording: base64 or a data URL): required".into()))?;
        let bytes = crate::media::bytes(a).map_err(|e| bad(format!("audio: {e}")))?;
        let (samples, rate) = nextsycl_audio::decode_audio(&bytes).map_err(|e| bad(format!("audio: {e}")))?;
        let text = |k: &str| b[k].as_str().filter(|x| !x.trim().is_empty()).map(str::to_string);
        // OpenAI's timestamp_granularities ["word"] asks for the words too
        let words = b["words"].as_bool().unwrap_or(true)
            || b["timestamp_granularities"].as_array().is_some_and(|g| g.iter().any(|x| x == "word"));
        let given: nextsycl_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.read().unwrap_or_else(|p| p.into_inner());
        // one recording at a time, as the engine's batch says (a recogniser's is 1)
        let _slot = Slot::take(&self.slots, engine.batch());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(_running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        if engine.recogniser().is_none() {
            return Err(bad(format!("{} makes sound; it does not transcribe (audio.transcribe needs a recogniser: whisper-large-v3-turbo)", self.model)));
        }
        let mut req = nextsycl_audio::TranscribeRequest { samples, rate, language: text("language"), translate: b["translate"] == true || b["task"] == "translate",
                                                          words, prompt: text("prompt"), extra: Default::default() };
        if !given.is_empty() {
            nextsycl_core::options::resolve(&given, engine.options(), nextsycl_core::At::Request, &self.model).map_err(bad)?;
            req.extra = nextsycl_core::options::by_name(&given, engine.options());
        }
        let secs = req.samples.len() as f64 / req.rate.max(1) as f64;
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        let p = &self.progress;
        let what = format!("{secs:.1} s of recording");
        *p.lock().unwrap() = json!({"busy": true, "prompt": what, "phase": "listen", "at": 0, "of": 1, "seconds": 0});
        let out = engine.transcribe(&req, &mut |st| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": what, "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds});
            if self.cancel.stopping() {
                return Err(nextsycl_core::Error("cancelled".into()));
            }
            Ok(())
        });
        *p.lock().unwrap() = json!({"busy": false});
        drop(engine);
        if let Err(e) = &out {
            if gpu_failed(&e.0) {
                eprintln!("nextsycl audio: a GPU error ({}) - ending after this answer", e.0);
                self.retire.store(true, Ordering::Relaxed);
            }
        }
        let t = out.map_err(|e| crate::engine_status(e, 400))?;
        let took = t0.elapsed().as_secs_f64();
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let r = |x: f64| (x * 100.0).round() / 100.0;
        let timed = |v: &[nextsycl_audio::Timed]| -> Vec<Value> {
            v.iter().map(|x| {
                let mut o = json!({"start": r(x.start), "end": r(x.end), "text": x.text});
                if let Some(pr) = x.probability {
                    o["probability"] = json!((pr as f64 * 1000.0).round() / 1000.0);
                }
                o
            }).collect()
        };
        let mut out = json!({"model": self.model, "text": t.text, "language": t.language, "duration": r(t.duration), "segments": timed(&t.segments), "words": timed(&t.words),
                             "created": now(), "nextsycl": {"took": took, "wh": wh, "seconds": r(t.duration)}});
        if let Some(gap) = b["gap_s"].as_f64().filter(|g| *g > 0.0) {
            out["spoken"] = json!(spoken_spans(&t.words, gap).iter().map(|(a, z)| json!({"start": r(*a), "end": r(*z)})).collect::<Vec<_>>());
        }
        Ok(out)
    }

    /// Runs a request: (JSON for response_format url or a streamed answer's end, else none) and the WAV's bytes;
    /// `stream`: the sound sent there as it is made
    fn generate(&self, b: &Value, base: &str, stream: Option<&mut Out>) -> Result<(Option<Value>, Vec<u8>), (u16, String)> {
        let bad = |m: String| (400u16, m);
        // the older speaker lists (voices, ref_audios) as speakers
        let folded = crate::voices::fold_speaker_lists(b).map_err(bad)?;
        let b = folded.as_ref().unwrap_or(b);
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty() && *m != self.model && *m != "MiniMaxAI/MiniMax-Music3" && !m.starts_with("Qwen/Qwen3-TTS")) {
            return Err((404, format!("model {m} is not served here (this server: {})", self.model)));
        }
        let text = |k: &[&str]| k.iter().find_map(|k| b[*k].as_str()).filter(|p| !p.trim().is_empty()).map(str::to_string);
        let format = b["response_format"].as_str().unwrap_or("wav");
        if format != "url" && crate::speechfmt::Fmt::parse(format).is_none() {
            return Err(bad(format!("response_format {format}: wav, pcm, mp3, opus, aac, flac or url")));
        }
        if format == "url" && self.out_dir.is_none() {
            return Err(bad("response_format url: this server keeps no files (start it with an output directory)".into()));
        }
        // a streamed answer's last event links the file (sse)
        let link = format == "url" || stream.as_ref().is_some_and(|o| o.how == Streamed::Sse);
        let num = |k: &[&str]| k.iter().find_map(|k| b[*k].as_f64());
        let seed = match &b["seed"] {
            Value::Number(x) => x.as_u64().ok_or_else(|| bad("seed: a whole number".into()))?,
            _ => SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.subsec_nanos() as u64 % 1_000_000).unwrap_or(7),
        };
        let given: nextsycl_core::options::Given = b["options"].as_object().into_iter().flatten()
            .map(|(k, v)| (k.clone(), v.as_str().map_or_else(|| v.to_string(), str::to_string))).collect();
        // a recording to clone: base64 WAV or a data URL
        let reference = match text(&["ref_audio", "reference_audio"]) {
            Some(a) => {
                let wav = crate::media::bytes(&a).map_err(|e| bad(format!("ref_audio: {e}")))?;
                let (samples, rate) = nextsycl_audio::decode_wav(&wav).map_err(|e| bad(format!("ref_audio: {e}")))?;
                Some(nextsycl_audio::Reference { samples, rate, text: text(&["ref_text", "reference_text"]), words: Vec::new() })
            }
            None => None,
        };
        // a song made from a recording (a cover, a repaint, an extension): base64 (WAV, MP3, FLAC, Ogg, M4A) or a data
        // URL, its channels kept
        let source = match text(&["audio", "src_audio", "source_audio"]) {
            Some(a) => {
                let bytes = crate::media::bytes(&a).map_err(|e| bad(format!("audio: {e}")))?;
                Some(nextsycl_audio::read_audio(&bytes).map_err(|e| bad(format!("audio: {e}")))?)
            }
            None => None,
        };
        // one request at a time, or as many as the engine makes together
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let engine = self.engine.read().unwrap_or_else(|p| p.into_inner());
        let _slot = Slot::take(&self.slots, engine.batch());
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        let Some(running) = self.cancel.begin(b["request_id"].as_str()) else {
            return Err((499, "cancelled".into()));
        };
        if source.is_some() && !engine.sources() {
            return Err(bad(format!("audio: {} makes no song from a recording (acestep-1.5 does: task cover, repaint, edit; yue2-3b-q8 with its sheetsage file: a cover)", self.model)));
        }
        // a song's request option may come as a field of its own (bpm, key, time_signature, task, repaint_start ...):
        // the engine's option of that name, underscores for its dashes (`options` says it first)
        let mut given = given;
        if engine.speech().is_none() {
            for o in engine.options().iter().filter(|o| o.at != nextsycl_core::At::Load) {
                let v = &b[o.name.replace('-', "_").as_str()];
                if !v.is_null() && !given.contains_key(o.name) {
                    given.insert(o.name.to_string(), v.as_str().map_or_else(|| v.to_string(), str::to_string));
                }
            }
        }
        let speech = engine.speech().is_some();
        // speech: input is the text to say, instructions its style or voice; a song: input the lyrics, instructions
        // the music
        let (prompt, lyrics, instructions) = if speech {
            (text(&["input", "text"]).ok_or_else(|| bad("input (the text to say): required".into()))?, None, text(&["instructions"]))
        } else {
            // from a recording the description may be left out (the engine keeps the recording's sound)
            let p = match text(&["instructions", "prompt", "description"]) {
                Some(p) => p,
                None if source.is_some() => String::new(),
                None => return Err(bad("instructions (the music's description): required".into())),
            };
            (p, text(&["input", "lyrics"]), None)
        };
        // speech: the text as it is said (symbols as words, no markdown) unless normalize: false / NS_SPEECH_NORMALIZE=0
        // (the engine's own inline markup - OmniVoice's [laughter] - kept as written: AudioEngine::markup)
        let prompt = if speech && b["normalize"] != false && !std::env::var("NS_SPEECH_NORMALIZE").is_ok_and(|v| v == "0") {
            speakable_keeping(&prompt, &engine.markup())
        } else {
            prompt
        };
        let frames_per_s = if speech { 12.5 } else { 25.0 };
        let seconds = num(&["seconds", "duration", "audio_duration"]).or_else(|| num(&["max_new_tokens"]).map(|f| f / frames_per_s)).map(|v| v as f32);
        let mut saved: Option<String> = None;
        // a saved voice's enrolment (its fitted codes' file), for an engine that speaks enrolled voices
        let mut enrolled: Option<String> = None;
        let mut req = AudioRequest {
            prompt: prompt.clone(),
            lyrics: lyrics.clone(),
            seconds,
            steps: num(&["steps", "num_inference_steps"]).map(|v| v as u32),
            cfg: num(&["cfg", "guidance_scale"]).map(|v| v as f32),
            seed,
            extra: Default::default(),
            voice: text(&["voice", "speaker"]),
            language: text(&["language"]),
            instructions: instructions.clone(),
            reference,
            references: Vec::new(),
            source,
        };
        let carried = text(&["continue_from"]);
        // carrying on: a voice that is not a saved one (a built-in voice of the chunk before) is in that chunk already
        if carried.is_some() && req.voice.as_ref().is_some_and(|v| !self.voices().is_some_and(|l| l.get(v).is_some())) {
            req.voice = None;
        }
        // a built-in voice by its first name (`tara` for `tara_bay_area_f`) when no saved voice has that name
        if let (Some(sp), Some(v)) = (engine.speech(), req.voice.clone()) {
            if !sp.voices.iter().any(|x| x.eq_ignore_ascii_case(&v)) && !self.voices().is_some_and(|l| l.get(&v).is_some()) {
                if let Some(k) = nextsycl_audio::builtin_voice(&sp.voices, &v) {
                    req.voice = Some(k);
                }
            }
        }
        // a saved voice: its recording and transcript as the reference, for a model that clones
        if let (Some(sp), Some(v)) = (engine.speech(), req.voice.clone()) {
            if !sp.voices.iter().any(|x| x.eq_ignore_ascii_case(&v)) {
                let lib = self.voices().ok_or_else(|| bad(format!("voice {v}: not a built-in one, and this server keeps no saved voices")))?;
                if lib.get(&v).is_none() {
                    let mut known = sp.voices.clone();
                    known.extend(lib.list().iter().filter_map(|x| x["name"].as_str().map(str::to_string)));
                    return Err(bad(format!("voice {v}: none such ({})", known.join(", "))));
                }
                // a model without an encoder speaks a saved voice it was enrolled for: its fitted codes, not the recording;
                // a model that does both (Libra-TTS) takes the enrolment when there is one
                let enrolled_file = if sp.clone && !sp.enrolled { None } else { lib.enrolled_path(&v, engine.arch()) };
                if !sp.clone && !(sp.enrolled && enrolled_file.is_some()) {
                    return Err(bad(match sp.enrolled {
                        true => format!("voice {v} is a saved voice not enrolled for {}: nextsycl audio voice enroll {v} (experimental), or a model that \
                                         clones (qwen3-tts-base)", engine.arch()),
                        false => format!("voice {v} is a saved voice: speak it with a model that clones (qwen3-tts-base)"),
                    }));
                }
                if let Some(f) = enrolled_file {
                    enrolled = Some(f.to_string_lossy().into_owned());
                    // and its recording with its transcript, for a model that reads it too (Libra-TTS: in context)
                    if sp.clone_takes_text && req.reference.is_none() {
                        req.reference = Some(lib.reference(&v).map_err(bad)?);
                    }
                } else if req.reference.is_none() {
                    req.reference = Some(lib.reference(&v).map_err(bad)?);
                }
                req.voice = None;
                saved = Some(v);
            }
        }
        // a multi-speaker script's voices, a speaker each in order (speakers: a saved voice's name, a recording - base64
        // or a data URL: WAV, MP3, FLAC, Ogg, M4A - or {ref_audio | voice, ref_text}); the first is the reference, the
        // others `references`
        let items: Vec<Value> = b["speakers"].as_array().cloned().unwrap_or_default();
        if !items.is_empty() {
            let sp = engine.speech().ok_or_else(|| bad("speakers: speech's (this is a song model)".into()))?;
            if req.reference.is_some() || saved.is_some() || carried.is_some() {
                return Err(bad("speakers name every speaker's voice: not with voice, ref_audio or continue_from".into()));
            }
            if items.len() > sp.speakers.max(1) {
                return Err(bad(format!("{} speakers' voices: {} speaks {} at most", items.len(), self.model, sp.speakers.max(1))));
            }
            let lib = self.voices();
            let mut refs = Vec::new();
            let mut first_saved = None;
            for (i, v) in items.iter().enumerate() {
                let (s, said, as_voice) = crate::voices::speaker_item(v)
                    .ok_or_else(|| bad(format!("speakers[{i}]: a saved voice's name, a recording, or {{ref_audio | voice, ref_text}}")))?;
                match lib.as_ref().filter(|l| l.get(s).is_some()) {
                    Some(l) => {
                        refs.push(l.reference(s).map_err(bad)?);
                        if i == 0 {
                            first_saved = Some(s.to_string());
                        }
                    }
                    None if as_voice => return Err(bad(format!("speakers[{i}]: {s} - no saved voice of that name"))),
                    None => {
                        let bytes = crate::media::bytes(s).map_err(|e| bad(format!("speakers[{i}]: not a saved voice, nor a recording ({e})")))?;
                        let (samples, rate) = nextsycl_audio::decode_audio(&bytes).map_err(|e| bad(format!("speakers[{i}]: {e}")))?;
                        refs.push(nextsycl_audio::Reference { samples, rate, text: said.map(str::to_string), words: Vec::new() });
                    }
                }
            }
            req.reference = Some(refs.remove(0));
            req.references = refs;
            req.voice = None;
            saved = first_saved;
        }
        // carry on from speech made here: the end of that file (its last sentences) after the voice's reference
        if let Some(name) = &carried {
            let sp = engine.speech().ok_or_else(|| bad("continue_from: speech's (this is a song model)".into()))?;
            if !sp.clone {
                return Err(bad("continue_from: speak it with a model that clones (qwen3-tts-base, voxcpm2)".into()));
            }
            let name = name.rsplit('/').next().unwrap_or(name);
            let ok = name.ends_with(".wav") && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
            let path = self.out_dir.as_ref().filter(|_| ok).map(|d| d.join(name)).filter(|p| p.is_file())
                .ok_or_else(|| (404u16, format!("continue_from {name}: no speech file of that name here")))?;
            let (info, _) = nextsycl_audio::wav_info(&path).map_err(bad)?;
            let said = info.iter().find(|(k, _)| k == "INAM").map(|(_, v)| v.clone()).filter(|t| !t.trim().is_empty())
                .ok_or_else(|| bad(format!("continue_from {name}: the file does not say what it says (not speech made here)")))?;
            let bytes = std::fs::read(&path).map_err(|e| (500u16, format!("{name}: {e}")))?;
            let (samples, rate) = nextsycl_audio::decode_wav(&bytes).map_err(bad)?;
            let (end, end_text) = crate::carry::tail(&samples, rate, &said, crate::carry::KEEP_S);
            let before = nextsycl_audio::Reference { samples: end, rate, text: Some(end_text), words: Vec::new() };
            req.reference = Some(match req.reference.take() {
                Some(voice) if voice.text.is_some() => crate::carry::join(voice, before),
                _ => before,
            });
            req.voice = None;
        }
        if !given.is_empty() {
            // a file path the server reads: only a saved voice's enrolment names it (a request names the voice)
            if given.keys().any(|k| k == "enrolled" || k.ends_with("_ENROLLED")) {
                return Err(bad("options.enrolled: not a request's (name the enrolled saved voice in voice)".into()));
            }
            nextsycl_core::options::resolve(&given, engine.options(), nextsycl_core::At::Request, &self.model).map_err(bad)?;
            req.extra = nextsycl_core::options::by_name(&given, engine.options());
        }
        if let Some(f) = enrolled {
            req.extra.insert("enrolled".into(), f);
        }
        let coded = engine.defaults();
        let d = self.card.over(coded);
        if let Some(x) = req.steps {
            if coded.steps > 0 && !(1..=MAX_STEPS).contains(&x) {
                return Err(bad(format!("steps {x}: from 1 to {MAX_STEPS}")));
            }
        }
        if req.cfg.is_some_and(|c| !(0.0..=MAX_CFG).contains(&c)) {
            return Err(bad(format!("cfg: from 0 to {MAX_CFG}")));
        }
        self.card.fill(coded, &mut req);
        let (steps, cfg) = (req.steps.unwrap_or(d.steps), req.cfg.unwrap_or(d.cfg));
        let t0 = Instant::now();
        let j0 = self.tele.joules();
        let p = &self.progress;
        let want = req.seconds.unwrap_or(d.seconds);
        *p.lock().unwrap() = json!({"busy": true, "prompt": prompt, "phase": "prompt", "at": 0, "of": 1, "seconds": 0, "want": want});
        let mut report = |st: nextsycl_audio::Step| {
            *p.lock().unwrap() = json!({"busy": true, "prompt": prompt, "phase": st.phase, "at": st.at, "of": st.of, "seconds": st.seconds, "want": want,
                                        "running": self.cancel.running()});
            if running.stopping() {
                return Err(nextsycl_core::Error("cancelled".into()));
            }
            Ok(())
        };
        let out = match stream {
            Some(o) => {
                o.rate = d.rate;
                engine.generate_streamed(&req, &mut report, &mut |x| o.send(x).map_err(|e| nextsycl_core::Error(format!("the client is gone: {e}"))))
            }
            None => engine.generate(&req, &mut report),
        };
        // the last of those running: idle
        if self.cancel.running() <= 1 {
            *p.lock().unwrap() = json!({"busy": false});
        }
        drop(running);
        drop(_slot);
        // the score the song was sung over (an engine that writes one: YuE2) - given back with the same seed, style and
        // new words, the melody stays
        let score = out.as_ref().ok().and_then(|_| engine.score());
        drop(engine);
        if let Err(e) = &out {
            // the device failed (out of resources, lost): this process's GPU state is not to be trusted again
            if gpu_failed(&e.0) {
                eprintln!("nextsycl audio: a GPU error ({}) - ending after this answer", e.0);
                self.retire.store(true, Ordering::Relaxed);
            }
        }
        let audio = out.map_err(|e| crate::engine_status(e, 400))?;
        let took = t0.elapsed().as_secs_f64();
        // the card's energy over the request (its counter's rise), watt-hours
        let wh = match (j0, self.tele.joules()) {
            (Some(a), Some(b)) if b >= a => Some((b - a) / 3600.0),
            _ => None,
        };
        let created = now();
        let meta = json!({"model": self.model, "seed": seed, "steps": steps, "cfg": f(cfg), "took": took, "wh": wh, "created": created}).to_string();
        let mut meta: Value = serde_json::from_str(&meta).unwrap_or_default();
        if let Some(sc) = &score {
            meta["score"] = json!(sc);
        }
        if speech {
            meta["voice"] = json!(req.voice.clone().or(saved));
            meta["language"] = json!(req.language);
            meta["instructions"] = json!(instructions);
            // a saved voice spoken by its enrolment (no recording in the prompt: its fitted codes) is a clone too
            meta["cloned"] = json!(req.reference.is_some() || req.extra.contains_key("enrolled"));
            if req.extra.contains_key("enrolled") {
                meta["enrolled"] = json!(true);
            }
            meta["continued"] = json!(carried);
        }
        let meta = meta.to_string();
        let wav = audio.wav(&[("INAM", &prompt), ("ILYR", lyrics.as_deref().unwrap_or("")), ("ICMT", &meta)]);
        let mut answer = None;
        if let Some(dir) = &self.out_dir {
            let name = format!("{created}-{}-{seed}.wav", self.model.replace(|c: char| !c.is_ascii_alphanumeric() && c != '-', "_"));
            let path = dir.join(&name);
            std::fs::write(&path, &wav).map_err(|e| (500u16, format!("{}: {e}", dir.display())))?;
            if let Some(e) = entry(&path, created) {
                let mut h = self.history.lock().unwrap();
                h.push_front(e.clone());
                h.truncate(200);
                if link {
                    let mut v = e;
                    v["url"] = json!(format!("{base}/v1/audio/files/{name}"));
                    answer = Some(json!({"created": created, "data": [v], "nextsycl": {"took": took, "seconds": audio.seconds(), "seed": seed, "steps": steps,
                                                                                     "cfg": f(cfg), "wh": wh, "score": score}}));
                }
            }
        }
        Ok((answer, wav))
    }
}

/// A place on the engine: taken when fewer than its batch run (else waited for), given back when dropped
struct Slot<'a>(&'a (Mutex<usize>, Condvar));

impl<'a> Slot<'a> {
    fn take(slots: &'a (Mutex<usize>, Condvar), batch: usize) -> Slot<'a> {
        let mut n = slots.0.lock().unwrap_or_else(|p| p.into_inner());
        while *n >= batch.max(1) {
            n = slots.1.wait(n).unwrap_or_else(|p| p.into_inner());
        }
        *n += 1;
        Slot(slots)
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        *self.0 .0.lock().unwrap_or_else(|p| p.into_inner()) -= 1;
        self.0 .1.notify_one();
    }
}

/// How a streamed answer is sent
#[derive(Clone, Copy, Debug, PartialEq)]
enum Streamed {
    /// the sound as it is made, in a format: wav (its lengths unknown), pcm (16-bit mono, 24 kHz as OpenAI's), or
    /// mp3, opus, aac, flac (ffmpeg encodes as it comes); sent chunked (`Transfer-Encoding: chunked`)
    Audio(Fmt),
    /// server-sent events (OpenAI's stream_format sse): speech.audio.delta {audio: base64 16-bit PCM} as the sound
    /// comes, then speech.audio.done (with the file's link and our numbers); an error ends it as an error event
    Sse,
}

/// A streamed request: how, the texts to say in turn (one stream: `input` as a list), the pause between them, the
/// speed, the rate asked for
struct Plan {
    how: Streamed,
    parts: Vec<String>,
    gap: f32,
    speed: f64,
    rate: Option<u32>,
}

/// Whether the request wants its sound streamed, and how. OpenAI answers a speech request as a chunked stream of the
/// format's bytes; here that is every format but wav (whole unless `stream: true` / `stream_format: "audio"`) and
/// url. `stream_format: "sse"` sends events. `input` may be a list of texts: they are said in turn as one stream
/// (`gap` seconds between; a list asks for a stream). `speed` (0.25 - 4) and `sample_rate` need ffmpeg, as mp3, opus,
/// aac and flac do
fn streamed(b: &Value) -> Result<Option<Plan>, String> {
    let format = b["response_format"].as_str().unwrap_or("wav");
    let sf = b["stream_format"].as_str();
    let speed = crate::speechfmt::speed_of(b)?;
    let parts: Vec<String> = match &b["input"] {
        Value::Array(a) => {
            let v: Vec<String> = a.iter().filter_map(|x| x.as_str()).map(str::to_string).filter(|x| !x.trim().is_empty()).collect();
            if v.is_empty() || v.len() != a.len() {
                return Err("input: a text, or a list of texts (each not empty)".into());
            }
            v
        }
        _ => Vec::new(),
    };
    let gap = match &b["gap"] {
        Value::Null => 0.3,
        v => v.as_f64().filter(|g| (0.0..=5.0).contains(g)).ok_or("gap: seconds from 0 to 5")? as f32,
    };
    let rate = match &b["sample_rate"] {
        Value::Null => None,
        v => Some(v.as_u64().filter(|r| (8000..=96000).contains(r)).ok_or("sample_rate: Hz from 8000 to 96000")? as u32),
    };
    let fmt = Fmt::parse(format);
    if !matches!(sf, None | Some("audio") | Some("sse")) {
        return Err(format!("stream_format {}: audio or sse", sf.unwrap_or("")));
    }
    let list = !parts.is_empty();
    let always = matches!(fmt, Some(Fmt::Pcm | Fmt::Mp3 | Fmt::Opus | Fmt::Aac | Fmt::Flac));
    let asked = b["stream"] == true || sf.is_some();
    if !(asked || always || (fmt == Some(Fmt::Wav) && (speed != 1.0 || list || rate.is_some()))) {
        if format == "url" && (speed != 1.0 || list) {
            return Err("speed and a list of texts: a stream (wav, pcm, mp3, opus, aac, flac), not response_format url".into());
        }
        return Ok(None);
    }
    let parts = if list { parts } else { vec![b["input"].as_str().unwrap_or("").to_string()] };
    let how = if sf == Some("sse") {
        if speed != 1.0 || rate.is_some() {
            return Err("speed and sample_rate: a stream of audio, not events".into());
        }
        Streamed::Sse
    } else {
        match fmt {
            Some(f) => Streamed::Audio(f),
            None => return Err("response_format url: a streamed answer is audio (wav, pcm, mp3, opus, aac, flac) - stream_format sse's last event links the file".into()),
        }
    };
    if let Streamed::Audio(f) = how {
        if (!matches!(f, Fmt::Wav | Fmt::Pcm) || speed != 1.0) && !crate::speechfmt::have_ffmpeg() {
            return Err(format!("response_format {format}{}: ffmpeg is not on this server's path", if speed != 1.0 { " with speed" } else { "" }));
        }
    }
    Ok(Some(Plan { how, parts, gap, speed, rate }))
}

/// A streamed answer on its connection: the head sent with the first sound (an error before it is answered as
/// usual), each piece of sound written as it comes as a chunk
struct Out<'a> {
    s: &'a mut Conn,
    how: Streamed,
    cors: &'a str,
    started: bool,
    /// the engine's rate
    rate: u32,
    speed: f64,
    /// the rate asked for (none: pcm's 24 kHz, else the engine's)
    want: Option<u32>,
    /// ffmpeg between the engine and the client (another format, speed or rate)
    pipe: Option<crate::speechfmt::Pipe>,
}

impl<'a> Out<'a> {
    fn new(s: &'a mut Conn, how: Streamed, cors: &'a str, speed: f64, want: Option<u32>) -> Out<'a> {
        Out { s, how, cors, started: false, rate: 0, speed, want, pipe: None }
    }

    /// The rate of the sound that reaches the client
    fn out_rate(&self) -> u32 {
        match self.how {
            Streamed::Audio(Fmt::Pcm) => self.want.unwrap_or(PCM_RATE),
            _ => self.want.unwrap_or(self.rate),
        }
    }

    fn start(&mut self) -> std::io::Result<()> {
        use std::io::Write;
        if self.started {
            return Ok(());
        }
        self.started = true;
        let kind = match self.how {
            Streamed::Audio(f) => f.content_type(),
            Streamed::Sse => "text/event-stream",
        };
        if let Streamed::Audio(f) = self.how {
            let to = Some(self.out_rate()).filter(|r| *r != self.rate);
            if !matches!(f, Fmt::Wav | Fmt::Pcm) || self.speed != 1.0 || to.is_some() {
                match crate::speechfmt::Pipe::start(self.rate, f, to, self.speed) {
                    Ok(p) => self.pipe = Some(p),
                    // no ffmpeg: wav and pcm go out at the engine's rate (X-Sample-Rate says which)
                    Err(e) if matches!(f, Fmt::Wav | Fmt::Pcm) && self.speed == 1.0 => {
                        eprintln!("nextsycl audio: {e} - sending the engine's rate");
                        self.want = None;
                    }
                    Err(e) => return Err(std::io::Error::other(e)),
                }
            }
        }
        write!(self.s, "HTTP/1.1 200 OK\r\nContent-Type: {kind}\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nX-Sample-Rate: {}\r\n{}Connection: close\r\n\r\n",
               self.out_rate(), self.cors)?;
        if self.how == Streamed::Audio(Fmt::Wav) && self.pipe.is_none() {
            speechfmt::chunk(&mut *self.s, &nextsycl_audio::wav_stream_head(self.rate, 1))?;
        }
        self.s.flush()
    }

    fn send(&mut self, samples: &[f32]) -> std::io::Result<()> {
        use std::io::Write;
        self.start()?;
        let pcm = nextsycl_audio::pcm16(samples);
        match (self.how, self.pipe.as_mut()) {
            (Streamed::Sse, _) => speechfmt::chunk(&mut *self.s, format!("data: {}\n\n", json!({"type": "speech.audio.delta", "audio": http::base64(&pcm)})).as_bytes())?,
            (_, Some(p)) => {
                p.feed(&pcm)?;
                for c in p.ready() {
                    speechfmt::chunk(&mut *self.s, &c)?;
                }
            }
            _ => speechfmt::chunk(&mut *self.s, &pcm)?,
        }
        self.s.flush()
    }

    /// A pause between the parts of one stream
    fn silence(&mut self, seconds: f32) -> std::io::Result<()> {
        let n = (seconds * self.rate as f32) as usize;
        if n == 0 || !self.started {
            return Ok(());
        }
        self.send(&vec![0.0; n])
    }

    /// The end: an error not answered yet as usual, the events' last one (done or the error). An error after the
    /// head leaves the chunks unterminated, so the client knows the sound is cut short
    fn finish(mut self, r: Result<(Option<Value>, Vec<u8>), (u16, String)>) {
        use std::io::Write;
        match (r, self.started) {
            (Err((code, m)), false) => http::respond_with(&mut *self.s, code, &err(m), self.cors),
            (Err((_, m)), true) => {
                if self.how == Streamed::Sse {
                    let _ = speechfmt::chunk(&mut *self.s, format!("data: {}\n\n", json!({"type": "error", "error": {"message": m}})).as_bytes());
                    let _ = speechfmt::chunk_end(&mut *self.s);
                }
                let _ = self.s.flush();
            }
            (Ok((answer, _)), _) => {
                // nothing handed out (an empty sound): the head, then the end
                if self.start().is_err() {
                    return;
                }
                if let Some(p) = self.pipe.take() {
                    for c in p.finish() {
                        if speechfmt::chunk(&mut *self.s, &c).is_err() {
                            return;
                        }
                    }
                }
                if self.how == Streamed::Sse {
                    let mut done = json!({"type": "speech.audio.done", "sample_rate": self.rate});
                    if let Some(a) = answer {
                        done["data"] = a["data"].clone();
                        done["nextsycl"] = a["nextsycl"].clone();
                    }
                    let _ = speechfmt::chunk(&mut *self.s, format!("data: {done}\n\n").as_bytes());
                }
                let _ = speechfmt::chunk_end(&mut *self.s);
                let _ = self.s.flush();
            }
        }
    }
}

/// How far a server's card memory may grow past the loaded model's before it ends (MiB; or half the model's)
const RETIRE_GROWTH_MB: u64 = 4096;

/// Whether an engine error is the device failing (not a bad request)
fn gpu_failed(m: &str) -> bool {
    ["UR_RESULT_ERROR", "level_zero backend failed", "DEVICE_LOST", "out of device memory"].iter().any(|k| m.contains(k))
}

/// This process's memory on the cards (MiB): its DRM clients' resident VRAM (/proc/self/fdinfo); 0 when unreadable
pub fn own_vram_mb() -> u64 {
    let Ok(fds) = std::fs::read_dir("/proc/self/fd") else { return 0 };
    let mut seen = std::collections::HashSet::new();
    let mut kb = 0;
    for fd in fds.flatten() {
        if !std::fs::read_link(fd.path()).is_ok_and(|t| t.starts_with("/dev/dri/")) {
            continue;
        }
        let Ok(info) = std::fs::read_to_string(std::path::Path::new("/proc/self/fdinfo").join(fd.file_name())) else { continue };
        let field = |k: &str| info.lines().find_map(|l| l.strip_prefix(k)).map(|v| v.trim().to_string());
        // one client can be open on several descriptors: count it once
        if field("drm-client-id:").is_some_and(|id| seen.insert(id)) {
            kb += field("drm-resident-vram0:").and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok()).unwrap_or(0);
        }
    }
    kb / 1024
}

/// A text as it is to be said: math and code symbols as words (a model reads "Q·K^T / √d_k" as noise - a voice
/// looped on one such line), markdown's marks out, dashes and brackets as pauses
pub fn speakable(text: &str) -> String {
    // a script of "Speaker N:" lines (VibeVoice): each line its own, the breaks kept - joined, the speakers'
    // lines read as one (the model said "Speaker" aloud)
    let speaker_line = |l: &str| {
        let l = l.trim_start().to_ascii_lowercase();
        l.strip_prefix("speaker").is_some_and(|r| r.starts_with(char::is_whitespace) && r.trim_start().starts_with(|c: char| c.is_ascii_digit()))
    };
    if text.lines().any(speaker_line) {
        return text.lines().map(speakable_line).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n");
    }
    speakable_line(text)
}

/// `speakable` around the spans that match `keep` (an engine's inline markup, AudioEngine::markup: regular
/// expressions, a model card's annotations[].keep): those stay as written, the text between them is normalised; no
/// `keep` (or none that compiles): `speakable` itself
pub fn speakable_keeping(text: &str, keep: &[String]) -> String {
    let res: Vec<fancy_regex::Regex> = keep.iter().filter(|k| !k.is_empty()).filter_map(|k| fancy_regex::Regex::new(k).ok()).collect();
    if res.is_empty() {
        return speakable(text);
    }
    let mut parts: Vec<String> = Vec::new();
    let mut at = 0;
    while at <= text.len() {
        // the earliest span any pattern matches from here (the longest at a position)
        let next = res.iter().filter_map(|r| r.find_from_pos(text, at).ok().flatten()).filter(|m| m.end() > m.start())
            .min_by_key(|m| (m.start(), std::cmp::Reverse(m.end())));
        match next {
            Some(m) => {
                parts.push(speakable(&text[at..m.start()]));
                parts.push(m.as_str().to_string());
                at = m.end();
            }
            None => {
                parts.push(speakable(&text[at..]));
                break;
            }
        }
    }
    parts.into_iter().filter(|p| !p.is_empty()).collect::<Vec<_>>().join(" ")
}

fn speakable_line(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    let word = |ch: char| ch.is_alphanumeric();
    let mut out = String::with_capacity(text.len() + 16);
    for (i, &ch) in c.iter().enumerate() {
        let prev = if i > 0 { c[i - 1] } else { ' ' };
        let next = c.get(i + 1).copied().unwrap_or(' ');
        let say: Option<&str> = match ch {
            '*' | '#' | '`' => Some(" "),
            '√' => Some(" square root of "),
            '·' | '⋅' | '∙' => Some(" dot "),
            '×' => Some(" times "),
            '÷' => Some(" divided by "),
            '=' => Some(" equals "),
            '≈' => Some(" approximately "),
            '≠' => Some(" not equal to "),
            '≤' => Some(" less than or equal to "),
            '≥' => Some(" greater than or equal to "),
            '<' if prev == ' ' || next == ' ' => Some(" less than "),
            '>' if prev == ' ' || next == ' ' => Some(" greater than "),
            '+' => Some(" plus "),
            '±' => Some(" plus or minus "),
            '∑' => Some(" the sum of "),
            '∏' => Some(" the product of "),
            '∞' => Some(" infinity "),
            '→' | '⟶' => Some(" to "),
            '⇒' => Some(" implies "),
            '∈' => Some(" in "),
            '∀' => Some(" for all "),
            '∂' => Some(" partial "),
            '%' => Some(" percent "),
            '&' => Some(" and "),
            '^' => Some(" to the "),
            '°' => Some(" degrees "),
            'π' => Some(" pi "),
            'θ' => Some(" theta "),
            'α' => Some(" alpha "),
            'β' => Some(" beta "),
            'γ' => Some(" gamma "),
            'Δ' | 'δ' => Some(" delta "),
            'ε' => Some(" epsilon "),
            'λ' => Some(" lambda "),
            'μ' => Some(" mu "),
            'σ' => Some(" sigma "),
            'ω' => Some(" omega "),
            // d_k: "d sub k"; snake_case and the rest: a space
            '_' if word(prev) && word(next) => Some(" sub "),
            '_' | '~' | '|' => Some(" "),
            // a / b spaced: divided; a/b between short terms: over; TCP/IP: slash
            '/' if prev == ' ' && next == ' ' => Some(" divided by "),
            '/' => Some(" slash "),
            '(' | ')' | '[' | ']' | '{' | '}' => Some(", "),
            '—' | '–' => Some(", "),
            '-' if prev == ' ' && next == ' ' => Some(", "),
            _ => None,
        };
        match say {
            Some(s) => out.push_str(s),
            None => out.push(ch),
        }
    }
    // spaces and pauses tidied: one space, no space before a comma or a stop, no pause twice
    let mut t = out.split_whitespace().collect::<Vec<_>>().join(" ");
    for (a, b) in [(" ,", ","), (" .", "."), (",,", ","), (", ,", ","), (". ,", "."), (",.", "."), (" :", ":"), (" ;", ";"), (" ?", "?"), (" !", "!")] {
        while t.contains(a) {
            t = t.replace(a, b);
        }
    }
    t.trim_matches(|ch: char| ch == ',' || ch == ' ').to_string()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_page_follows_the_model() {
        // the converters by arch and by converting; a speech or song engine by its arch (user 2026-12-11: one page a model)
        assert_eq!(super::page_app("cosyvoice3", true), "cosyvoice3vc");
        assert_eq!(super::page_app("seedvc", true), "seedvcsing");
        assert_eq!(super::page_app("qwen3-tts", false), "qwen3tts");
        assert_eq!(super::page_app("minimax-music3", false), "minimaxmusic3");
        assert_eq!(super::page_app("breeze-tts-2", false), "breezetts2");
        assert_eq!(super::page_app("omnivoice", false), "omnivoice");
        assert_eq!(super::page_app("s2-pro", false), "s2pro");
        assert_eq!(super::page_app("gepard", false), "gepard");
        assert_eq!(super::page_app("voxtral-tts", false), "voxtraltts");
        assert_eq!(super::page_app("vibevoice", false), "vibevoice");
        assert_eq!(super::page_app("ming3", false), "ming3");
        assert_eq!(super::page_app("zonos3", false), "zonos3");
        assert_eq!(super::page_app("libra-tts", false), "libratts");
        assert_eq!(super::page_app("whisper", false), "whisper");
        assert_eq!(super::page_app("voice-isolator", false), "voiceisolator");
        assert_eq!(super::page_app("haru", false), "haru");
        assert_eq!(super::page_app("sophon-realtime", false), "sophonrealtime");
        assert_eq!(super::page_app("mosssfx", false), "mosssfx");
        // an arch without a page of its own yet keeps the generic one
        assert_eq!(super::page_app("cosyvoice3", false), "audio");
        assert_eq!(super::page_app("acestep", false), "acestep");
        assert_eq!(super::page_app("yue2", false), "yue2");
        assert_eq!(super::page_app("some-new-engine", false), "audio");
        // the archs the table names are the ones the cards carry (a card's arch is what the engine reports)
        let arch = |card: &str| -> String {
            let t = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../model-cards/audio/{card}.yml"))).unwrap();
            t.lines().find_map(|l| l.strip_prefix("arch: ")).unwrap().trim().to_string()
        };
        for (card, page) in [("qwen3-tts-custom", "qwen3tts"), ("qwen3-tts-design", "qwen3tts"), ("qwen3-tts-base", "qwen3tts"),
                             ("minimax-music3", "minimaxmusic3"), ("minimax-music3-int8", "minimaxmusic3"), ("breeze-tts-2", "breezetts2"), ("breeze-tts-2-q4", "breezetts2"),
                             ("omnivoice", "omnivoice"), ("s2-pro", "s2pro"), ("drama-3", "s2pro"), ("acestep-1.5", "acestep"), ("acestep-1.5-base", "acestep"),
                             ("yue2-3b-q8", "yue2"), ("gepard", "gepard"), ("voxtral-4b-tts", "voxtraltts"), ("vibevoice-1.5b", "vibevoice"),
                             ("auk", "auk"), ("auk-int8", "auk"), ("dots-tts", "dotstts"), ("dots-tts-mf", "dotstts"),
                             ("dots-tts-mf-1step", "dotstts"), ("dots-tts-mf-2steps", "dotstts"), ("fireredtts3", "fireredtts3"), ("voxcpm2", "voxcpm2"),
                             ("voxcpm2-int8", "voxcpm2"), ("ming3-tts", "ming3"), ("ming3-tts-int8", "ming3"), ("zonos3-mini", "zonos3"),
                             ("libra-tts", "libratts"), ("whisper-large-v3-turbo", "whisper"), ("voice-isolator", "voiceisolator"), ("voice-isolator-realtime", "voiceisolator"),
                             ("haru-4b", "haru"), ("sophon-realtime-32b-flash", "sophonrealtime"), ("sophon-realtime-32b-flash-tags", "sophonrealtime"),
                             ("moss-soundeffect-v2", "mosssfx")] {
            assert_eq!(super::page_app(&arch(card), false), page, "{card}");
        }
    }

    /// A page shows its own model's sound only (user 2026-12-11), not every audio model's from the shared folder: files that
    /// say another model made them, and older ones that say none, are nobody's
    #[test]
    fn the_history_is_this_models_own() {
        use nextsycl_audio::Audio;
        let dir = std::env::temp_dir().join(format!("ns-audio-earlier-{}-{}", std::process::id(), super::now()));
        std::fs::create_dir_all(&dir).unwrap();
        let sound = Audio { rate: 8000, channels: 1, samples: vec![0.0; 800] };
        let put = |name: &str, meta: &str| std::fs::write(dir.join(name), sound.wav(&[("INAM", name), ("ICMT", meta)])).unwrap();
        put("a.wav", r#"{"model":"qwen3-tts-custom","seed":1}"#);
        put("b.wav", r#"{"model":"qwen3-tts-design","seed":2}"#);
        put("c.wav", r#"{"seed":3}"#);
        put("d.wav", "not json");
        put("e.wav", r#"{"model":"qwen3-tts-custom","seed":5}"#);
        let mine = |m: &str| -> Vec<String> {
            let mut v: Vec<String> = super::earlier(&dir, m).iter().map(|e| e["prompt"].as_str().unwrap().to_string()).collect();
            v.sort();
            v
        };
        assert_eq!(mine("qwen3-tts-custom"), ["a.wav", "e.wav"]);
        assert_eq!(mine("qwen3-tts-design"), ["b.wav"]);
        assert!(mine("minimax-music3").is_empty(), "a model that made nothing here sees nothing");
        assert!(super::made_by(&serde_json::json!({"model": "m"}), "m"));
        assert!(!super::made_by(&serde_json::json!({"model": "m"}), "n"));
        assert!(!super::made_by(&serde_json::json!({}), "m"), "older files without a model are nobody's");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn speakable_says_symbols() {
        let s = super::speakable;
        assert_eq!(s("Computes attention: Q·K^T, scaled by √d_k."), "Computes attention: Q dot K to the T, scaled by square root of d sub k.");
        assert_eq!(s("Attention(Q, K, V) = softmax(QK^T / √d_k) V"), "Attention, Q, K, V, equals softmax, QK to the T divided by square root of d sub k, V");
        assert_eq!(s("**Bold** and `code` - done"), "Bold and code, done");
        assert_eq!(s("TCP/IP, 3-4 heads, snake_case"), "TCP slash IP, 3-4 heads, snake sub case");
        assert_eq!(s("Plain words stay plain."), "Plain words stay plain.");
        // a speakers' script keeps its lines
        assert_eq!(s("Speaker 1: a = b\n\nSpeaker 2: *yes*"), "Speaker 1: a equals b\nSpeaker 2: yes");
        assert_eq!(s("one\ntwo"), "one two", "plain text is one line, as before");
        // an engine's markup kept as written (OmniVoice's tags), the rest as before; no markup: brackets are pauses
        let k = |t: &str| super::speakable_keeping(t, &[r"\[(?:laughter|sigh)\]".to_string(), r"\[[A-Z]{1,3}[0-2]?(?: [A-Z]{1,3}[0-2]?)*\]".to_string()]);
        assert_eq!(k("The [B EY1 S] of it (low)"), "The [B EY1 S] of it, low");
        assert_eq!(k("That is funny [laughter] tell me again."), "That is funny [laughter] tell me again.");
        assert_eq!(k("[sigh] Fine, a = b."), "[sigh] Fine, a equals b.");
        assert_eq!(k("Wait (really) [laughter]"), "Wait, really [laughter]");
        assert_eq!(super::speakable_keeping("Funny [laughter] yes", &[]), "Funny, laughter, yes");
        // Breeze TTS 2, S2 Pro and Sophon's patterns (their engines' markup(), copied here: the server does not link them)
        let breeze: Vec<String> = [r"\(laugh\)", r"\(sigh\)", r"\(cough\)", r"\(clears throat\)", r"\[笑\]", r"\[叹气\]"].iter().map(|s| s.to_string()).collect();
        assert_eq!(super::speakable_keeping("Well (sigh) fine [笑] ok (really)", &breeze), "Well (sigh) fine [笑] ok, really");
        let s2 = vec![r"\[[^\[\]\n]{1,60}\]".to_string(), r"<\|speaker:\d+\|>".to_string()];
        assert_eq!(super::speakable_keeping("<|speaker:0|>Hi [whisper] there [excited tone] yes", &s2), "<|speaker:0|> Hi [whisper] there [excited tone] yes");
        let sophon: Vec<String> = [r"\[(?:laughter|breath|sigh|cough|quick_breath)\]", r"<laughter>[^<\n]{0,300}</laughter>", r"<strong>[^<\n]{0,300}</strong>", r"</?(?:laughter|strong)>"].iter().map(|s| s.to_string()).collect();
        assert_eq!(super::speakable_keeping("I <strong>really</strong> mean it [laughter] ok", &sophon), "I <strong>really</strong> mean it [laughter] ok");
    }

    use super::{gpu_failed, own_vram_mb, range};

    #[test]
    fn a_speech_request_streams_as_openai_does() {
        use super::{streamed, Fmt, Streamed};
        use serde_json::json;
        let how = |b: serde_json::Value| streamed(&b).map(|p| p.map(|p| (p.how, p.parts.len())));
        // wav and url stay whole unless asked
        assert_eq!(how(json!({"input": "a"})), Ok(None));
        assert_eq!(how(json!({"input": "a", "response_format": "url"})), Ok(None));
        assert_eq!(how(json!({"input": "a", "stream": true})), Ok(Some((Streamed::Audio(Fmt::Wav), 1))));
        // pcm and the encoded formats are a chunked stream by default
        assert_eq!(how(json!({"input": "a", "response_format": "pcm"})), Ok(Some((Streamed::Audio(Fmt::Pcm), 1))));
        assert_eq!(how(json!({"input": "a", "response_format": "pcm", "stream": false})), Ok(Some((Streamed::Audio(Fmt::Pcm), 1))));
        assert_eq!(how(json!({"input": "a", "response_format": "flac"})), Ok(Some((Streamed::Audio(Fmt::Flac), 1))));
        assert_eq!(how(json!({"input": "a", "stream_format": "sse"})), Ok(Some((Streamed::Sse, 1))));
        // a list of texts is one stream, even as wav
        assert_eq!(how(json!({"input": ["a", "b", "c"]})), Ok(Some((Streamed::Audio(Fmt::Wav), 3))));
        assert!(how(json!({"input": ["a", ""]})).is_err());
        assert!(how(json!({"input": [], "stream": true})).is_err());
        assert!(how(json!({"input": ["a", "b"], "response_format": "url"})).is_err());
        // speed and the rate: OpenAI's range; not with events
        assert!(how(json!({"input": "a", "speed": 0.1})).is_err());
        assert!(how(json!({"input": "a", "speed": 2.0, "stream_format": "sse"})).is_err());
        assert!(how(json!({"input": "a", "gap": 9})).is_err());
        assert!(how(json!({"input": "a", "stream_format": "ogg"})).is_err());
        // an unknown format is generate's to refuse (400), before any sound
        assert_eq!(how(json!({"input": "a", "response_format": "ogg"})), Ok(None));
    }

    /// Reads a chunked answer off a socket: (head, body)
    fn dechunk(raw: &[u8]) -> (String, Vec<u8>) {
        let at = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let head = String::from_utf8_lossy(&raw[..at]).to_string();
        let (mut body, mut i) = (Vec::new(), at);
        loop {
            let eol = raw[i..].windows(2).position(|w| w == b"\r\n").unwrap() + i;
            let n = usize::from_str_radix(std::str::from_utf8(&raw[i..eol]).unwrap(), 16).unwrap();
            if n == 0 {
                assert_eq!(&raw[eol..], b"\r\n\r\n", "the last chunk ends the answer");
                return (head, body);
            }
            body.extend_from_slice(&raw[eol + 2..eol + 2 + n]);
            i = eol + 2 + n + 2;
        }
    }

    /// Two parts of one stream through an Out on a real socket: pcm at 24 kHz from a 48 kHz engine, a pause between
    #[test]
    fn parts_are_one_chunked_stream() {
        use super::{Fmt, Out, Streamed};
        use std::io::Read;
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap();
        let client = std::thread::spawn(move || {
            let mut c = std::net::TcpStream::connect(addr).unwrap();
            let mut raw = Vec::new();
            c.read_to_end(&mut raw).unwrap();
            raw
        });
        let mut conn = crate::http::Conn::Tcp(l.accept().unwrap().0);
        let mut out = Out::new(&mut conn, Streamed::Audio(Fmt::Pcm), "", 1.0, None);
        out.rate = 48_000;
        out.send(&vec![0.1; 48_000]).unwrap();
        out.silence(0.5).unwrap();
        out.send(&vec![0.1; 48_000]).unwrap();
        out.finish(Ok((None, Vec::new())));
        drop(conn);
        let (head, body) = dechunk(&client.join().unwrap());
        assert!(head.contains("Transfer-Encoding: chunked") && head.contains("Content-Type: audio/pcm") && head.contains("X-Sample-Rate: 24000"), "{head}");
        // 2.5 s at 24 kHz, 16-bit (ffmpeg's resampler trims a few samples)
        if crate::speechfmt::have_ffmpeg() {
            assert!((body.len() as i64 - 120_000).abs() < 1500, "{}", body.len());
        }
    }

    #[test]
    fn a_device_failure_retires_the_server_a_bad_request_does_not() {
        assert!(gpu_failed("conv1d: sycl: level_zero backend failed with error: 40 (UR_RESULT_ERROR_OUT_OF_RESOURCES)"));
        assert!(!gpu_failed("ref_text: the recording's exact transcript"));
        assert!(!gpu_failed("cancelled"));
        // no card open here: nothing to count
        assert_eq!(own_vram_mb(), 0);
    }

    #[test]
    fn byte_ranges() {
        let h = b"GET /x HTTP/1.1\r\nHost: a\r\nRange: bytes=10-19\r\n\r\n";
        assert_eq!(range(h, 100), Some((10, 19)));
        assert_eq!(range(b"Range: bytes=90-\r\n", 100), Some((90, 99)));
        assert_eq!(range(b"Range: bytes=-5\r\n", 100), Some((95, 99)));
        assert_eq!(range(b"Range: bytes=200-\r\n", 100), None);
        assert_eq!(range(b"Host: a\r\n", 100), None);
    }
}


/// The stretches of a recording that have words in them: consecutive words joined unless `gap` seconds or more of
/// nothing lie between one's end and the next's start.
pub fn spoken_spans(words: &[nextsycl_audio::Timed], gap: f64) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for w in words.iter().filter(|w| w.end > w.start && !w.text.trim().is_empty()) {
        match out.last_mut() {
            Some(last) if w.start - last.1 < gap => last.1 = last.1.max(w.end),
            _ => out.push((w.start, w.end)),
        }
    }
    out
}

#[cfg(test)]
mod card_defaults_tests {
    use super::*;
    use nextsycl_audio::Defaults;

    fn coded(steps: u32) -> Defaults {
        Defaults { seconds: 30.0, max_seconds: 60.0, steps, cfg: 2.0, rate: 44100 }
    }

    #[test]
    fn a_cards_steps_and_guidance_are_the_models_defaults() {
        let c = CardDefaults::from_entry(&json!({"defaults": {"steps": 16, "cfg": 2.5}})).unwrap();
        let d = c.over(coded(10));
        assert_eq!((d.steps, d.cfg), (16, 2.5));
        // a card that says nothing leaves the engine's coded values
        let n = CardDefaults::from_entry(&json!({"defaults": {"seconds": 30}})).unwrap();
        let d = n.over(coded(10));
        assert_eq!((d.steps, d.cfg), (10, 2.0));
        // an engine without a flow stage takes no steps
        assert_eq!(c.over(coded(0)).steps, 0);
    }

    #[test]
    fn a_cards_values_are_checked() {
        for bad in [json!({"steps": 0}), json!({"steps": 101}), json!({"steps": "ten"}), json!({"cfg": -1}), json!({"cfg": 21})] {
            assert!(CardDefaults::from_entry(&json!({"defaults": bad})).is_err(), "{bad}");
        }
        assert!(CardDefaults::from_entry(&json!({"defaults": {"steps": 100, "cfg": 0}})).is_ok());
    }
}

#[cfg(test)]
mod spoken_tests {
    use super::*;

    #[test]
    fn a_long_pause_between_words_ends_a_spoken_stretch() {
        let w = |a: f64, b: f64, t: &str| nextsycl_audio::Timed { start: a, end: b, text: t.into(), probability: None };
        let words = [w(11.7, 12.4, "93"), w(12.5, 13.0, "percent"), w(46.0, 46.8, "skin"), w(50.7, 51.2, "again"), w(60.0, 60.0, "x"), w(61.0, 62.0, " ")];
        assert_eq!(spoken_spans(&words, 3.0), vec![(11.7, 13.0), (46.0, 46.8), (50.7, 51.2)]);
        assert_eq!(spoken_spans(&words, 5.0), vec![(11.7, 13.0), (46.0, 51.2)]);
    }
}
