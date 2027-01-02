//! The front door end to end, with no GPU and no model: the real `Home` listening on a port of its own over a temporary
//! registry (an in-memory `Store`), called as a client calls it - /rpc/<method> with a bearer token, the OpenAI routes,
//! /openapi.yml. What it checks is the platform's contract: the envelope, the token, maintenance, the methods and
//! features a client can test for, the cards' models that are not downloaded, how 3D work is routed (a given mesh goes
//! to a model that paints), a loaded model's times (loaded X ago, last request Y ago: a stand-in image server), and
//! the specification against the methods. Nothing here starts a model server.
//!
//! `cargo test -p nextsycl-serve --test front_door`; tests/run.sh runs it with the rest.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nextsycl_serve::home::registry::Store;
use nextsycl_serve::home::{Home, Options, Ports};
use serde_json::{json, Value};

const TOKEN: &str = "ns-test-token";

/// A registry in memory, its files in a directory of the test's own
struct Mem {
    dir: PathBuf,
    models: Mutex<Vec<Value>>,
    cards: Vec<Value>,
}

impl Store for Mem {
    fn models(&self) -> Result<Vec<Value>, String> {
        Ok(self.models.lock().unwrap().clone())
    }
    fn update(&self, id: &str, f: &mut dyn FnMut(&mut Value)) -> Result<Value, String> {
        let mut all = self.models.lock().unwrap();
        let m = all.iter_mut().find(|m| m["id"] == id).ok_or_else(|| format!("no model {id}"))?;
        f(m);
        Ok(m.clone())
    }
    fn registry_file(&self) -> PathBuf {
        self.dir.join("models.json")
    }
    fn get(&self, name: &str) -> Option<String> {
        match name {
            "NS_API_TOKEN" => Some(TOKEN.to_string()),
            // the clips beside the test's own files (video.control reads its source there)
            "NS_VIDEO_OUT" => Some(self.dir.join("clips").to_string_lossy().into_owned()),
            "NS_BLOB_OUT" => Some(self.dir.join("blobs").to_string_lossy().into_owned()),
            // the made pictures beside the test's own files (a stand-in image server writes there)
            "NS_IMAGE_OUT" => Some(self.dir.join("images").to_string_lossy().into_owned()),
            _ => None,
        }
    }
    fn in_env(&self, _name: &str) -> bool {
        false
    }
    fn file(&self) -> PathBuf {
        self.dir.join("nextsycl.conf")
    }
    fn guide(&self, _entry: &Value) -> Option<String> {
        None
    }
    fn cards(&self) -> Vec<Value> {
        self.cards.clone()
    }
    fn card_files(&self, id: &str) -> Vec<(String, u64)> {
        self.cards.iter().find(|c| c["id"] == id).map(|c| vec![(format!("{id}/model.gguf"), c["bytes"].as_u64().unwrap_or(1 << 30))]).unwrap_or_default()
    }
    /// the cards named old-*: their files recorded as moved to another machine's disk (the program's rule stands in)
    fn archived(&self, files: &[String]) -> Option<Value> {
        (!files.is_empty() && files.iter().all(|f| f.starts_with("old-")))
            .then(|| json!({"path": files[0].split('/').next(), "where": "brainiac HDD /archive", "date": "2026-12-03", "note": null}))
    }
}

fn entry(id: &str, kind: &str, does: &[&str], enabled: bool) -> Value {
    json!({"id": id, "kind": kind, "enabled": enabled, "does": does, "file": format!("/nonexistent/{id}.gguf"), "gpus": "0", "title": id})
}

/// A port for a server this test is about to start: each given once in this process, and from below the range the system
/// hands out itself (32768 on) - a port the system gave, let go for the server to take, went to another test's server in
/// between, and the two tests spoke to each other's. Asked by connecting, not by listening: a listener opened to try the
/// port is inherited by a process another test starts at that moment, and answers in the server's place until that runs
fn free_port() -> u16 {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    loop {
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = 20_000 + ((std::process::id().wrapping_mul(97) + n) % 12_000) as u16;
        if TcpStream::connect(("127.0.0.1", p)).is_err() {
            return p;
        }
    }
}

/// A front door on a free port: the registry's entries and the cards' models, and its address
fn door(tag: &str, models: Vec<Value>, cards: Vec<Value>) -> String {
    door_with(tag, models, cards, Ports { llm: 0, switch: 0, image: 0, audio: 0, model3d: 0, image2: 0, audio2: 0, model3d2: 0, video: 0, chat_ui: 0 })
}

/// `door` with the model servers' ports given (a test's own stand-in servers)
fn door_with(tag: &str, models: Vec<Value>, cards: Vec<Value>, ports: Ports) -> String {
    let dir = std::env::temp_dir().join(format!("nextsycl-front-door-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let port = free_port();
    let cfg = Box::new(Mem { dir: dir.clone(), models: Mutex::new(models), cards });
    let home = Home::new(Options { wfe: dir.join("wfe"), exe: PathBuf::from("/nonexistent/nextsycl"), ports, serve_host: "127.0.0.1".into(), door: "127.0.0.1:1".into(), cfg, idle_minutes: 0 })
        .expect("the front door starts");
    let addr = format!("127.0.0.1:{port}");
    let a = addr.clone();
    std::thread::spawn(move || {
        let _ = Arc::clone(&home).run(&a);
    });
    for _ in 0..100 {
        if TcpStream::connect(&addr).is_ok() {
            return addr;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the front door did not listen on {addr}");
}

/// One request: (HTTP status, body)
fn http(addr: &str, method: &str, path: &str, token: Option<&str>, body: Option<&Value>) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let b = body.map(Value::to_string).unwrap_or_default();
    let auth = token.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
    write!(s, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len()).unwrap();
    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    let body = text.split_once("\r\n\r\n").map_or("", |x| x.1).to_string();
    (status, body)
}

/// /rpc/<method> with the token: the whole envelope
fn rpc(addr: &str, method: &str, body: Value) -> Value {
    let (st, text) = http(addr, "POST", &format!("/rpc/{method}"), Some(TOKEN), Some(&body));
    assert_eq!(st, 200, "{method}: /rpc answers HTTP 200 whatever the result; got {st}: {text}");
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{method}: not JSON ({e}): {text}"))
}

fn ok(addr: &str, method: &str, body: Value) -> Value {
    let v = rpc(addr, method, body);
    assert_eq!(v["ok"], true, "{method} failed: {v}");
    v["result"].clone()
}

fn err(addr: &str, method: &str, body: Value) -> Value {
    let v = rpc(addr, method, body);
    assert_eq!(v["ok"], false, "{method} should have been refused: {v}");
    v["error"].clone()
}

#[test]
fn an_answer_is_an_envelope_and_a_call_needs_the_token() {
    let a = door("envelope", vec![entry("chat", "llm", &[], true)], vec![]);
    // no token, a wrong one: refused 401 in the envelope
    for t in [None, Some("wrong")] {
        let (st, text) = http(&a, "POST", "/rpc/system.ping", t, Some(&json!({})));
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!((st, v["ok"].clone(), v["error"]["status"].clone()), (200, json!(false), json!(401)), "{text}");
    }
    // an unknown method: 404 in the envelope, naming the method
    let e = err(&a, "system.nonsense", json!({}));
    assert_eq!(e["status"], 404, "{e}");
    // an OpenAI route's error is OpenAI's
    let (st, text) = http(&a, "POST", "/v1/chat/completions", None, Some(&json!({"model": "chat", "messages": []})));
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((st, v["error"]["type"].clone()), (401, json!("invalid_api_key")), "{text}");
}

/// HTTPS beside the plain port: the same routes and token (an RPC, an OpenAI route, a this-box-only route from
/// loopback), the certificate at /cert.pem on both ports and kept in tls/ beside serve.json across a restart
#[test]
fn https_serves_what_the_plain_port_does() {
    let dir = std::env::temp_dir().join(format!("nextsycl-front-door-{}-https", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let start = |dir: &PathBuf| {
        let free = free_port;
        let (port, https) = (free(), free());
        let ports = Ports { llm: 0, switch: 0, image: 0, audio: 0, model3d: 0, image2: 0, audio2: 0, model3d2: 0, video: 0, chat_ui: 0 };
        let cfg = Box::new(Mem { dir: dir.clone(), models: Mutex::new(vec![entry("chat", "llm", &[], true)]), cards: vec![] });
        let home = Home::new(Options { wfe: dir.join("wfe"), exe: PathBuf::from("/nonexistent/nextsycl"), ports, serve_host: "127.0.0.1".into(), door: "127.0.0.1:1".into(), cfg, idle_minutes: 0 })
            .expect("the front door starts");
        let (addr, saddr) = (format!("127.0.0.1:{port}"), format!("127.0.0.1:{https}"));
        let (a, s) = (addr.clone(), saddr.clone());
        std::thread::spawn(move || {
            let _ = Arc::clone(&home).serve(&a, Some(&s));
        });
        for _ in 0..200 {
            if TcpStream::connect(&addr).is_ok() && TcpStream::connect(&saddr).is_ok() {
                return (addr, saddr.parse::<std::net::SocketAddr>().unwrap());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("the front door did not listen on {addr} and {saddr}");
    };
    let (plain, https) = start(&dir);
    let (st, cert) = http(&plain, "GET", "/cert.pem", None, None);
    assert_eq!(st, 200);
    assert!(cert.starts_with("-----BEGIN CERTIFICATE-----"), "{cert}");
    assert_eq!(std::fs::read_to_string(dir.join("tls/cert.pem")).unwrap(), cert);
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(std::fs::metadata(dir.join("tls/key.pem")).unwrap().permissions().mode() & 0o777, 0o600);

    let tls_req = |method: &str, path: &str, token: Option<&str>, body: Option<&Value>| -> (u16, String, String) {
        let mut s = nextsycl_serve::tls::test_client(&cert, https, "localhost").expect("the certificate it hands out is the one it serves");
        let b = body.map(Value::to_string).unwrap_or_default();
        let auth = token.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
        write!(s, "{method} {path} HTTP/1.1\r\nHost: localhost\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len()).unwrap();
        s.flush().unwrap();
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).unwrap();
        let text = String::from_utf8_lossy(&raw).into_owned();
        let status = text.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
        let (head, body) = text.split_once("\r\n\r\n").map_or((String::new(), String::new()), |(h, b)| (h.to_string(), b.to_string()));
        (status, head, body)
    };
    let (st, head, body) = tls_req("GET", "/cert.pem", None, None);
    assert_eq!((st, body.as_str()), (200, cert.as_str()));
    assert!(head.to_ascii_lowercase().contains("content-type: application/x-pem-file"), "{head}");
    let (st, _, body) = tls_req("GET", "/health", None, None);
    assert_eq!(st, 200, "{body}");
    // its links say https: the specification's server
    let (_, _, body) = tls_req("GET", "/internal_api/spec", None, None);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["spec"]["servers"][0]["url"], "https://localhost", "{body}");
    assert_eq!(serde_json::from_str::<Value>(&http(&plain, "GET", "/internal_api/spec", None, None).1).unwrap()["spec"]["servers"][0]["url"], format!("http://{plain}"));
    // the API: the token checked, the envelope the same
    let (_, _, body) = tls_req("POST", "/rpc/system.ping", Some(TOKEN), Some(&json!({})));
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["ok"], true, "{body}");
    let (_, _, body) = tls_req("POST", "/rpc/system.ping", Some("wrong"), Some(&json!({})));
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["error"]["status"], 401, "{body}");
    let (st, _, body) = tls_req("POST", "/v1/chat/completions", None, Some(&json!({"model": "chat", "messages": []})));
    assert_eq!(st, 401, "{body}");
    // a this-box-only route: from loopback over HTTPS too, as on the plain port
    let (st, _, body) = tls_req("GET", "/internal_api/chat/held", None, None);
    assert_eq!((st, http(&plain, "GET", "/internal_api/chat/held", None, None).0), (200, 200), "{body}");

    // a restart: the same certificate
    let (plain2, _) = start(&dir);
    assert_eq!(http(&plain2, "GET", "/cert.pem", None, None).1, cert);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ping_says_the_box_is_here_and_takes_work() {
    let a = door("ping", vec![entry("chat", "llm", &[], true)], vec![]);
    let p = ok(&a, "system.ping", json!({}));
    assert_eq!(p["available"], true);
    assert_eq!(p["maintenance"], false);
    assert!(p["reason"].is_null() && p["retry_after_s"].is_null(), "{p}");
    assert!(p["api"].as_u64().is_some_and(|v| v >= 3), "{p}");
    assert!(p["at"].as_f64().is_some_and(|t| t > 1.0e9), "{p}");
}

#[test]
fn version_lists_the_features_and_only_the_methods_that_work() {
    let a = door("version", vec![entry("chat", "llm", &[], true), entry("pic", "image", &[], true)], vec![]);
    let v = ok(&a, "system.version", json!({}));
    let features: Vec<&str> = v["features"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    for f in ["system.ping", "system.busy", "system.version", "jobs.image", "reentrant_id"] {
        assert!(features.contains(&f), "feature {f} missing from {features:?}");
    }
    let methods: Vec<&str> = v["methods"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
    // the kinds enabled only: chat and image are, audio and model3d are not
    assert!(methods.contains(&"llm.chat") && methods.contains(&"image.generate"), "{methods:?}");
    assert!(!methods.contains(&"audio.speak") && !methods.contains(&"model3d.generate"), "a kind that is not enabled lists no methods: {methods:?}");
    assert!(methods.contains(&"system.ping") && methods.contains(&"system.models.pull"), "{methods:?}");
}

#[test]
fn maintenance_refuses_work_and_answers_the_rest() {
    let a = door("maintenance", vec![entry("pic", "image", &[], true)], vec![]);
    ok(&a, "system.maintenance", json!({"on": true, "message": "swapping a card", "eta_s": 600}));
    // ping, state and busy still answer; ping says why and when to ask again
    let p = ok(&a, "system.ping", json!({}));
    assert_eq!(p["maintenance"], true, "{p}");
    assert_eq!(p["reason"], "swapping a card", "{p}");
    assert!(p["retry_after_s"].as_u64().is_some_and(|s| s > 0), "{p}");
    ok(&a, "system.state", json!({}));
    ok(&a, "system.busy", json!({}));
    // work is refused 503 maintenance in the envelope, with the notice
    let e = err(&a, "image.generate", json!({"prompt": "a lighthouse"}));
    assert_eq!((e["status"].clone(), e["code"].clone()), (json!(503), json!("maintenance")), "{e}");
    assert!(e["retry_after_s"].as_u64().is_some(), "{e}");
    // an OpenAI client gets a 503 with Retry-After's worth in the body
    let (st, text) = http(&a, "POST", "/v1/images/generations", Some(TOKEN), Some(&json!({"prompt": "x"})));
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((st, v["error"]["code"].clone()), (503, json!("maintenance")), "{text}");
    // every way to start work is refused, the newer ones too: upscaling, vectorizing, a recording
    for method in ["image.upscale", "image.vectorize", "image.remove_background", "image.layers", "video.upscale", "audio.transcribe"] {
        let e = err(&a, method, json!({"image": "AAAA"}));
        assert_eq!(e["code"], "maintenance", "{method} starts work: {e}");
    }
    for path in ["/v1/images/edits", "/v1/audio/speech", "/v1/audio/transcriptions"] {
        let (st, text) = http(&a, "POST", path, Some(TOKEN), Some(&json!({"image": "AAAA"})));
        assert_eq!(st, 503, "{path} starts work: {text}");
    }
    // off: the notice is cleared
    ok(&a, "system.maintenance", json!({"on": false}));
    let p = ok(&a, "system.ping", json!({}));
    assert_eq!(p["maintenance"], false, "{p}");
}

fn card(id: &str, kind: &str, does: &[&str], gib: u64) -> Value {
    json!({"id": id, "kind": kind, "arch": id, "title": id, "about": format!("{id} for a test"), "does": does, "gpus": "0",
           "bytes": gib << 30, "vram_gib": gib})
}

#[test]
fn a_model_a_card_offers_and_is_not_downloaded_says_so() {
    let a = door("pull", vec![entry("chat", "llm", &[], true)], vec![card("ghost-image", "image", &[], 8)]);
    // listed as not downloaded, with its size and where it would go
    let all = ok(&a, "system.models", json!({}));
    let ghost = all.as_array().into_iter().flatten().chain(all["models"].as_array().into_iter().flatten()).find(|m| m["id"] == "ghost-image");
    assert!(ghost.is_some_and(|g| g["downloaded"] == false), "system.models should list ghost-image as not downloaded: {all}");
    // asked for by name: 409 model_not_downloaded with what a client needs to fetch it
    let e = err(&a, "image.generate", json!({"model": "ghost-image", "prompt": "x"}));
    assert_eq!((e["status"].clone(), e["code"].clone()), (json!(409), json!("model_not_downloaded")), "{e}");
    assert_eq!(e["model"], "ghost-image", "{e}");
    assert_eq!(e["pull"], "system.models.pull", "{e}");
    assert_eq!(e["bytes"], 8u64 << 30, "{e}");
    // and on the OpenAI routes, the same code in OpenAI's shape
    let (st, text) = http(&a, "POST", "/v1/images/generations", Some(TOKEN), Some(&json!({"model": "ghost-image", "prompt": "x"})));
    let v: Value = serde_json::from_str(&text).unwrap();
    assert_eq!((st, v["error"]["code"].clone()), (409, json!("model_not_downloaded")), "{text}");
    // a model no card names is plain not found, not a download
    let e = err(&a, "system.models.pull", json!({"model": "no-such-model"}));
    assert_eq!(e["status"], 404, "{e}");
    // no download under way to cancel
    let e = err(&a, "system.models.pull.cancel", json!({"model": "ghost-image"}));
    assert_eq!(e["status"], 409, "{e}");
}

/// A card whose files went to another machine's disk (nextsycl models archive) is listed archived - where and when -,
/// and a request for it is refused, never downloaded again on its own
#[test]
fn an_archived_model_says_where_its_files_went() {
    let a = door("archived", vec![entry("chat", "llm", &[], true)], vec![card("old-image", "image", &[], 8), card("ghost-image", "image", &[], 8)]);
    let all = ok(&a, "system.models", json!({}));
    let row = |id: &str| all["models"].as_array().into_iter().flatten().find(|m| m["id"] == id).cloned().unwrap_or_else(|| panic!("{id} not listed: {all}"));
    let old = row("old-image");
    assert_eq!((old["downloaded"].clone(), old["archived"]["where"].clone(), old["archived"]["date"].clone()),
               (json!(false), json!("brainiac HDD /archive"), json!("2026-12-03")), "{old}");
    assert!(row("ghost-image")["archived"].is_null(), "a card not archived says null");
    assert!(row("chat").get("archived").is_none_or(Value::is_null), "a registered model is never archived");
    let st = ok(&a, "system.state", json!({}));
    assert!(st["available"].as_array().is_some_and(|v| v.iter().any(|m| m["id"] == "old-image" && m["archived"]["where"] == "brainiac HDD /archive")), "{st}");
    let e = err(&a, "image.generate", json!({"model": "old-image", "prompt": "x"}));
    assert_eq!((e["status"].clone(), e["code"].clone()), (json!(409), json!("model_not_downloaded")), "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("archived") && m.contains("brainiac HDD /archive")), "{e}");
}

#[test]
fn a_mesh_given_to_3d_goes_to_a_model_that_paints() {
    // TRELLIS-like: makes and textures its own; no paint. Hunyuan-like: also paints a mesh it is given.
    let trellis = entry("trellis", "model3d", &["generate", "texture"], true);
    let a = door("paint-none", vec![trellis.clone()], vec![]);
    // no mesh: generate has a model
    let e = err(&a, "model3d.generate", json!({"model": "nope"}));
    assert_ne!(e["status"], 409, "a named model that is not there is not a routing refusal: {e}");
    // a mesh given: nothing that paints is enabled, so it is refused rather than sent to a model that would ignore it
    let e = err(&a, "model3d.generate", json!({"mesh": "AAAA", "image": "AAAA"}));
    assert_eq!(e["status"], 409, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("does paint")), "{e}");
    // naming the one that does not paint refuses too
    let e = err(&a, "model3d.generate", json!({"model": "trellis", "mesh": "AAAA", "image": "AAAA"}));
    assert_eq!(e["status"], 400, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("does not paint")), "{e}");
}

#[test]
fn what_a_3d_model_advertises_follows_its_card() {
    let models = vec![entry("trellis", "model3d", &["generate", "texture"], true), entry("hy-paint", "model3d", &["texture", "paint"], true),
                      entry("hy-full", "model3d", &["generate", "texture", "paint", "views"], true), entry("rigger", "model3d", &["rig"], true)];
    let a = door("caps", models, vec![]);
    let all = ok(&a, "system.models", json!({}));
    let list: Vec<Value> = all.as_array().cloned().or_else(|| all["models"].as_array().cloned()).unwrap_or_default();
    let caps = |id: &str| -> (Vec<String>, Vec<String>) {
        let m = list.iter().find(|m| m["id"] == id).unwrap_or_else(|| panic!("{id} not listed in {all}"));
        let s = |k: &str| m[k].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect::<Vec<_>>();
        (s("capabilities"), s("methods"))
    };
    let (c, m) = caps("trellis");
    assert!(c.contains(&"texture".into()) && !c.contains(&"paint".into()) && m.contains(&"model3d.generate".into()), "{c:?} {m:?}");
    // a paint-only model advertises generate (it takes a mesh) and paint, and no mesh-making
    let (c, m) = caps("hy-paint");
    assert!(c.contains(&"paint".into()) && c.contains(&"texture".into()) && !c.contains(&"image_to_3d".into()), "{c:?}");
    assert!(m.contains(&"model3d.generate".into()), "{m:?}");
    let (c, _) = caps("hy-full");
    assert!(c.contains(&"paint".into()) && c.contains(&"image_to_3d".into()) && c.contains(&"multi_view".into()), "{c:?}");
    let (c, m) = caps("rigger");
    assert!(c.contains(&"rig".into()) && !m.contains(&"model3d.generate".into()), "{c:?} {m:?}");
}

#[test]
fn a_recording_goes_to_a_recogniser_and_to_nothing_else() {
    let mut voice = entry("voxcpm2", "audio", &[], true);
    voice["arch"] = json!("voxcpm2");
    voice["speech"] = json!(["clone"]);
    // only a speech model is enabled: transcribing has nobody to go to (409, never retry as is)
    let a = door("stt-none", vec![voice.clone()], vec![]);
    let e = err(&a, "audio.transcribe", json!({"audio": "AAAA"}));
    assert_eq!(e["status"], 409, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("no recogniser")), "{e}");
    // naming the speech model for a recording is refused: it makes sound, it does not listen
    let e = err(&a, "audio.transcribe", json!({"audio": "AAAA", "model": "voxcpm2"}));
    assert_eq!(e["status"], 400, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("makes sound")), "{e}");
    // with a recogniser enabled it advertises transcribe, and the speech model does not
    let mut whisper = entry("whisper-large-v3-turbo", "audio", &[], true);
    whisper["arch"] = json!("whisper");
    let a = door("stt", vec![voice, whisper], vec![]);
    let all = ok(&a, "system.models", json!({}));
    let list: Vec<Value> = all.as_array().cloned().or_else(|| all["models"].as_array().cloned()).unwrap_or_default();
    let methods = |id: &str| -> Vec<String> {
        list.iter().find(|m| m["id"] == id).unwrap_or_else(|| panic!("{id} not listed in {all}"))["methods"].as_array().into_iter().flatten()
            .filter_map(Value::as_str).map(str::to_string).collect()
    };
    assert_eq!(methods("whisper-large-v3-turbo"), vec!["audio.transcribe".to_string()]);
    assert!(methods("voxcpm2").contains(&"audio.speak".to_string()) && !methods("voxcpm2").contains(&"audio.transcribe".to_string()));
    let v = ok(&a, "system.version", json!({}));
    assert!(v["methods"].as_array().unwrap().iter().any(|m| m == "audio.transcribe"));
    assert!(v["features"].as_array().unwrap().iter().any(|m| m == "audio.transcribe"));
    // a recording is work: maintenance refuses it on /rpc and on the OpenAI route
    ok(&a, "system.maintenance", json!({"on": true, "message": "x", "eta_s": 60}));
    let e = err(&a, "audio.transcribe", json!({"audio": "AAAA"}));
    assert_eq!(e["code"], "maintenance", "{e}");
    let (st, text) = http(&a, "POST", "/v1/audio/transcriptions", Some(TOKEN), Some(&json!({"audio": "AAAA"})));
    assert_eq!(st, 503, "{text}");
}

#[test]
fn a_background_goes_to_a_remover_and_a_model_that_draws_is_refused_in_the_platforms_words() {
    let mut drawer = entry("qwen-image-2.1-q8", "image", &[], true);
    drawer["arch"] = json!("qwenimage21");
    // only a model that draws: nobody to remove backgrounds (409, never retry as is)
    let a = door("rembg-none", vec![drawer.clone()], vec![]);
    let e = err(&a, "image.remove_background", json!({"image": "AAAA"}));
    assert_eq!(e["status"], 409, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("no background remover")), "{e}");
    let mut biref = entry("birefnet", "image", &[], true);
    biref["arch"] = json!("birefnet");
    let mut isnet = entry("isnet-general-use", "image", &[], true);
    isnet["arch"] = json!("isnet");
    let mut rmbg = entry("rmbg-3.0", "image", &[], true);
    rmbg["arch"] = json!("rmbg3");
    // RMBG-3.0 alone: a call that names no model is not given it (non-commercial, seconds a picture)
    let a = door("rembg-by-name", vec![rmbg.clone()], vec![]);
    let e = err(&a, "image.remove_background", json!({"image": "AAAA"}));
    assert!(e["status"] == 409 && e["message"].as_str().is_some_and(|m| m.contains("rmbg-3.0 is used only when it is named")), "{e}");
    let a = door("rembg", vec![drawer, biref, isnet, rmbg], vec![]);
    // naming a model that is not a remover: invalid_params with nextcuda's message, at submit - waiting or not
    for wait in [true, false] {
        let e = err(&a, "image.remove_background", json!({"image": "AAAA", "model": "qwen-image-2.1-q8", "wait": wait, "post_process_mask": true}));
        assert_eq!((e["status"].clone(), e["code"].clone(), e["retryable"].clone()), (json!(400), json!("invalid_params"), json!(false)), "{e}");
        assert_eq!(e["message"], "qwen-image-2.1-q8 does not remove backgrounds (birefnet, isnet-general-use, rmbg-3.0 do)", "{e}");
    }
    // the other way round: a remover named for a picture to draw
    let e = err(&a, "image.generate", json!({"prompt": "a fox", "model": "birefnet"}));
    assert_eq!(e["status"], 400, "{e}");
    // the removers advertise image.remove_background and nothing else; the method and its feature are listed
    let all = ok(&a, "system.models", json!({}));
    let list: Vec<Value> = all.as_array().cloned().or_else(|| all["models"].as_array().cloned()).unwrap_or_default();
    for id in ["birefnet", "isnet-general-use", "rmbg-3.0"] {
        let m = list.iter().find(|m| m["id"] == id).unwrap_or_else(|| panic!("{id} not listed in {all}"));
        assert_eq!(m["methods"], json!(["image.remove_background"]), "{m}");
    }
    let v = ok(&a, "system.version", json!({}));
    assert!(v["methods"].as_array().unwrap().iter().any(|m| m == "image.remove_background"));
    assert!(v["features"].as_array().unwrap().iter().any(|m| m == "image.remove_background"));
}


fn layered_entry() -> Value {
    let mut m = entry("qwen-image-layered-q8", "image", &[], true);
    m["arch"] = json!("qwen-image-layered");
    m
}

#[test]
fn layers_go_to_a_model_that_decomposes_and_every_other_model_is_refused_in_one_wording() {
    let mut drawer = entry("qwen-image-2.1-q8", "image", &[], true);
    drawer["arch"] = json!("qwen-image-2.1");
    // only a model that draws: nobody to take a picture apart (409, never retry as is)
    let a = door("layers-none", vec![drawer.clone()], vec![]);
    let e = err(&a, "image.layers", json!({"image": "AAAA"}));
    assert_eq!(e["status"], 409, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("no model that decomposes pictures into layers")), "{e}");
    let a = door("layers", vec![drawer, layered_entry()], vec![]);
    // naming a model that draws: invalid_params, at submit - waiting or not
    for wait in [true, false] {
        let e = err(&a, "image.layers", json!({"image": "AAAA", "model": "qwen-image-2.1-q8", "wait": wait}));
        assert_eq!((e["status"].clone(), e["code"].clone(), e["retryable"].clone()), (json!(400), json!("invalid_params"), json!(false)), "{e}");
        assert_eq!(e["message"], "qwen-image-2.1-q8 does not decompose pictures into layers (qwen-image-layered-q8 does)", "{e}");
    }
    // the other way round: the layered model is not asked to draw (image.generate), and is told where to go
    let e = err(&a, "image.generate", json!({"prompt": "a fox", "model": "qwen-image-layered-q8"}));
    assert_eq!(e["status"], 400, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("image.layers for qwen-image-layered-q8")), "{e}");
    // its numbers are checked when the job is submitted (wait: false too), before the picture is read
    for (k, v, want) in [("layers", json!(1), "layers 1: from 2 to 10"), ("layers", json!(11), "layers 11: from 2 to 10"), ("layers", json!("x"), "image.layers: expected a whole number"),
                         ("resolution", json!(512), "resolution 512: 640 or 1024"), ("resolution", json!(2048), "resolution 2048: 640 or 1024"),
                         ("steps", json!(5), "steps 5: from 10 to 100"), ("cfg", json!(0.5), "cfg 0.5: from 1 to 20"), ("response_format", json!("png"), "image.layers:")] {
        for wait in [true, false] {
            let e = err(&a, "image.layers", json!({"image": "AAAA", k: v.clone(), "wait": wait}));
            assert_eq!((e["status"].clone(), e["code"].clone()), (json!(400), json!("invalid_params")), "{k} {v}: {e}");
            assert!(e["message"].as_str().is_some_and(|m| m.starts_with(want)), "{k} {v}: {e}");
        }
    }
    // the edges of the ranges pass the numbers (and fail only at the picture)
    for (k, v) in [("layers", json!(2)), ("layers", json!(10)), ("resolution", json!(640)), ("resolution", json!(1024)), ("steps", json!(10)), ("cfg", json!(1))] {
        let e = err(&a, "image.layers", json!({"image": "AAAA", k: v.clone()}));
        assert!(e["message"].as_str().is_some_and(|m| m.starts_with("image:")), "{k} {v}: {e}");
    }
    // it advertises image.layers and the layers tag, and nothing that draws
    let all = ok(&a, "system.models", json!({}));
    let m = all["models"].as_array().unwrap().iter().find(|m| m["id"] == "qwen-image-layered-q8").cloned().expect("listed");
    assert_eq!(m["methods"], json!(["image.layers"]), "{m}");
    assert!(m["capabilities"].as_array().unwrap().iter().any(|c| c == "layers"), "{m}");
    let v = ok(&a, "system.version", json!({}));
    assert!(v["methods"].as_array().unwrap().iter().any(|m| m == "image.layers"));
    assert!(v["features"].as_array().unwrap().iter().any(|m| m == "image.layers"));
    // the document lists it with the request's numbers
    let (st, doc) = http(&a, "GET", "/openapi.yml", Some(TOKEN), None);
    assert_eq!(st, 200);
    assert!(doc.contains("image.layers"), "image.layers is in the document");
}

/// A stand-in server holding `model`: it answers /internal_api/images/layers with `layers` made files in `out` (each its
/// own bytes) linked as the real server links them, a remover's and a 3D model's request with one made file, and records
/// the bodies it was sent
fn fake_layers_server(model: &'static str, out: PathBuf) -> (u16, Arc<Mutex<Vec<Value>>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let seen = bodies.clone();
    std::thread::spawn(move || {
        for mut c in l.incoming().flatten() {
            let _ = c.set_read_timeout(Some(Duration::from_secs(2)));
            let mut raw = Vec::new();
            let mut buf = [0u8; 8192];
            let end = loop {
                if let Some(p) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break p + 4;
                }
                match c.read(&mut buf) {
                    Ok(n) if n > 0 => raw.extend_from_slice(&buf[..n]),
                    _ => break raw.len(),
                }
            };
            if raw.is_empty() {
                continue;
            }
            let head = String::from_utf8_lossy(&raw[..end]).into_owned();
            let want: usize = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").and_then(|v| v.trim().parse().ok())).unwrap_or(0);
            while raw.len() < end + want {
                match c.read(&mut buf) {
                    Ok(n) if n > 0 => raw.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
            let body = match path.as_str() {
                "/internal_api/info" => json!({"model": model, "loaded_at": 1.0, "idle_exit_s": 600, "idle_since": 1.0, "layers": true}),
                "/internal_api/progress" => json!({"busy": false, "waiting": 0}),
                "/internal_api/images/layers" => {
                    let b: Value = serde_json::from_slice(&raw[end..]).unwrap_or(Value::Null);
                    let n = b["layers"].as_u64().unwrap_or(4);
                    std::fs::create_dir_all(&out).unwrap();
                    let mut data = Vec::new();
                    for i in 0..n {
                        let name = format!("fake-{port}-{}-layer{i}.png", seen.lock().unwrap().len());
                        let png = nextsycl_image::Picture { width: 2, height: 2, channels: 4, data: vec![(10 * i) as u8; 16] }.png_bytes(&[]).unwrap();
                        std::fs::write(out.join(&name), png).unwrap();
                        data.push(json!({"index": i, "width": 2, "height": 2, "url": format!("http://127.0.0.1:{port}/v1/images/files/{name}")}));
                    }
                    seen.lock().unwrap().push(b);
                    json!({"created": 1, "model": model, "data": data, "caption": "a barn", "captioned": true, "layers": n, "width": 2, "height": 2, "steps": 50,
                           "cfg": 4.0, "resolution": 640, "seed": 0, "nextsycl": {"seconds": 1.5, "steps": 50, "seed": 0}})
                }
                "/internal_api/images/remove-background" | "/internal_api/model3d/generate" => {
                    let (kind, ext) = if path.contains("model3d") { ("model3d", "glb") } else { ("images", "png") };
                    let name = format!("fake-{port}-{}-made.{ext}", seen.lock().unwrap().len());
                    std::fs::create_dir_all(&out).unwrap();
                    std::fs::write(out.join(&name), b"made").unwrap();
                    seen.lock().unwrap().push(serde_json::from_slice(&raw[end..]).unwrap_or(Value::Null));
                    json!({"created": 1, "data": [{"width": 2, "height": 2, "url": format!("http://127.0.0.1:{port}/v1/{kind}/files/{name}")}], "nextsycl": {"seconds": 1.5}})
                }
                _ => json!({}),
            };
            let body = body.to_string();
            let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    (port, bodies)
}

/// model3d.generate {remover}: the remover named cuts each picture first and the 3D model is given the cut-outs; without
/// one the pictures go to it as they came
#[test]
fn a_3d_request_that_names_a_remover_is_given_its_cut_outs() {
    let out = std::env::temp_dir().join(format!("nextsycl-front-door-{}-3d-remover", std::process::id())).join("images");
    let (image, cuts) = fake_layers_server("rmbg-3.0", out.clone());
    let (model3d, meshes) = fake_layers_server("pixal3d", out.clone());
    let mut rmbg = entry("rmbg-3.0", "image", &[], true);
    rmbg["arch"] = json!("rmbg3");
    let mut drawer = entry("qwen-image-2.1-q8", "image", &[], true);
    drawer["arch"] = json!("qwenimage21");
    let ports = Ports { llm: 0, switch: 0, image, audio: 0, model3d, image2: 0, audio2: 0, model3d2: 0, video: 0, chat_ui: 0 };
    let a = door_with("3d-remover", vec![rmbg, drawer, entry("pixal3d", "model3d", &["generate", "texture", "views"], true)], vec![], ports);
    let png = |v: u8| format!("data:image/png;base64,{}", nextsycl_serve::http::base64(&nextsycl_image::Picture { width: 2, height: 2, channels: 3, data: vec![v; 12] }.png_bytes(&[]).unwrap()));
    ok(&a, "model3d.generate", json!({"model": "pixal3d", "remover": "rmbg-3.0", "label": "cut", "images": [png(10), {"image": png(20), "side": "back"}]}));
    let (cut, made) = (cuts.lock().unwrap().clone(), meshes.lock().unwrap().clone());
    assert_eq!((cut.len(), made.len()), (2, 1), "two views cut, one mesh made: {cut:?} {made:?}");
    assert!(cut.iter().all(|c| c["model"] == "rmbg-3.0" && c["response_format"] == "url" && c["image"].as_str().is_some_and(|i| i.starts_with("nsfile:"))), "{cut:?}");
    let views = &made[0]["images"];
    for (i, v) in [&views[0], &views[1]["image"]].into_iter().enumerate() {
        assert_eq!(v, &json!(format!("nsfile:{}", out.join(format!("fake-{image}-{i}-made.png")).display())), "view {i} is the cut-out: {made:?}");
    }
    assert!(views[1]["side"] == "back" && made[0].get("remover").is_none(), "{made:?}");
    // none named: the 3D model gets the picture and cuts it out itself
    ok(&a, "model3d.generate", json!({"model": "pixal3d", "label": "uncut", "image": png(30)}));
    assert_eq!((cuts.lock().unwrap().len(), meshes.lock().unwrap().len()), (2, 2));
    // a model that removes no backgrounds: refused at submit
    let e = err(&a, "model3d.generate", json!({"model": "pixal3d", "remover": "qwen-image-2.1-q8", "image": png(40), "wait": false}));
    assert!(e["status"] == 400 && e["message"].as_str().is_some_and(|m| m.contains("does not remove backgrounds")), "{e}");
}

#[test]
fn a_decomposition_answers_each_layer_as_a_blob_the_picture_going_in_by_file() {
    let out = std::env::temp_dir().join(format!("nextsycl-front-door-{}-layers-blobs", std::process::id())).join("images");
    let (port, bodies) = fake_layers_server("qwen-image-layered-q8", out);
    let ports = Ports { llm: 0, switch: 0, image: port, audio: 0, model3d: 0, image2: 0, audio2: 0, model3d2: 0, video: 0, chat_ui: 0 };
    let a = door_with("layers-blobs", vec![layered_entry()], vec![], ports);
    // the picture goes in as a blob
    let png = nextsycl_image::Picture { width: 4, height: 4, channels: 4, data: vec![200; 64] }.png_bytes(&[]).unwrap();
    let (_, head, _) = raw(&a, "POST", "/rpc/blob.upload", Some(TOKEN), "Content-Type: image/png\r\n", &png);
    let id = header_of(&head, "x-blob-id").expect("X-Blob-Id");
    let r = ok(&a, "image.layers", json!({"image": format!("blob:{id}"), "layers": 3, "label": "barn-layers", "seed": 7}));
    // `layers` items (the engine returns the layers only, bottom first), each with its blob id: the bytes the server made
    let data = r["data"].as_array().unwrap_or_else(|| panic!("no data: {r}"));
    assert_eq!(data.len(), 3, "{r}");
    let mut ids = std::collections::BTreeSet::new();
    for (i, d) in data.iter().enumerate() {
        assert_eq!(d["index"], json!(i), "{d}");
        let lid = d["id"].as_str().unwrap_or_else(|| panic!("layer {i} has no blob id: {d}"));
        assert!(lid.len() == 32 && lid.chars().all(|c| c.is_ascii_hexdigit()), "{lid}");
        ids.insert(lid.to_string());
        let (st, head, bytes) = raw(&a, "POST", "/rpc/blob.download", Some(TOKEN), "Content-Type: application/json\r\n", json!({"id": lid}).to_string().as_bytes());
        assert_eq!((st, header_of(&head, "content-type").as_deref()), (200, Some("image/png")), "{head}");
        let want = nextsycl_image::Picture { width: 2, height: 2, channels: 4, data: vec![(10 * i) as u8; 16] }.png_bytes(&[]).unwrap();
        assert_eq!(bytes, want, "layer {i}: the blob is the file the server made");
        assert!(d.get("b64_json").is_none(), "no bytes inline unless asked: {d}");
    }
    assert_eq!(ids.len(), 3, "three different layers, three ids");
    assert_eq!((r["caption"].clone(), r["captioned"].clone()), (json!("a barn"), json!(true)), "{r}");
    // what the server was sent: the model, the picture as the blob's own file (no bytes on the hop), the links asked for
    let sent = bodies.lock().unwrap()[0].clone();
    assert_eq!((sent["model"].clone(), sent["layers"].clone(), sent["seed"].clone(), sent["response_format"].clone()), (json!("qwen-image-layered-q8"), json!(3), json!(7), json!("url")), "{sent}");
    assert!(sent["image"].as_str().is_some_and(|i| i.starts_with("nsfile:")), "{sent}");
    // response_format blob is asked of the server as url; the ids are the answer all the same
    let r = ok(&a, "image.layers", json!({"image": format!("blob:{id}"), "layers": 2, "response_format": "blob", "label": "barn-layers-2"}));
    assert_eq!(r["data"].as_array().unwrap().len(), 2, "{r}");
    assert!(r["data"].as_array().unwrap().iter().all(|d| d["id"].is_string()), "{r}");
    assert_eq!(bodies.lock().unwrap()[1]["response_format"], json!("url"));
    // a layer's id goes back in: recursive decomposition (the id is a picture)
    let first = data[1]["id"].as_str().unwrap();
    let r = ok(&a, "image.layers", json!({"image": format!("blob:{first}"), "layers": 2, "label": "barn-layers-3"}));
    assert_eq!(r["data"].as_array().unwrap().len(), 2, "{r}");
    // a blob that is not here: 404 naming the field
    let e = err(&a, "image.layers", json!({"image": "blob:00000000000000000000000000000000"}));
    assert!(e["status"] == 404 && e["message"].as_str().is_some_and(|m| m.starts_with("image:")), "{e}");
}

#[test]
fn video_control_depth_needs_a_depth_model_and_is_an_image_job() {
    // (nextcuda's fixture test aff685a / b315f61, over HTTP) a clip in the clips directory; skipped where there is no ffmpeg
    let mut drawer = entry("qwen-image-2.1-q8", "image", &[], true);
    drawer["arch"] = json!("qwenimage21");
    // (a video model enabled: video.control is a video method, as on nextcuda)
    let video = entry("minimax-h3", "video", &[], true);
    let a = door("control-depth", vec![video.clone(), drawer], vec![]);
    let clips = std::env::temp_dir().join(format!("nextsycl-front-door-{}-control-depth", std::process::id())).join("clips");
    std::fs::create_dir_all(&clips).unwrap();
    let made = std::process::Command::new("ffmpeg").args(["-y", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=24:d=1.2", "-c:v", "libx264", "-pix_fmt", "yuv420p"])
        .arg(clips.join("take.mp4")).status().is_ok_and(|s| s.success());
    if !made {
        return;
    }
    let ask = json!({"file": "take", "control": "depth", "width": 320, "height": 256, "frames": 22, "wait": false});
    // no depth model enabled: refused when submitted, nothing queued
    let e = err(&a, "video.control", ask.clone());
    assert_eq!(e["status"], 409, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("no depth model is enabled")), "{e}");
    // system.version does not offer depth control videos (canny and gray it does)
    let has = |f: &str| ok(&a, "system.version", json!({}))["features"].as_array().unwrap().iter().any(|x| x == f);
    assert!(has("video.control") && has("video.control.canny") && has("video.control.gray") && !has("video.control.depth"));
    // references and a control video in one clip (Ref2VA with the ControlNet): always offered
    assert!(has("video.control.refs"));
    // a model named that does not estimate depth: 400
    let mut named = ask.clone();
    named["model"] = json!("qwen-image-2.1-q8");
    let e = err(&a, "video.control", named);
    assert_eq!(e["status"], 400, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("does not estimate depth")), "{e}");
    // the source and settings are checked first, as the studio checks them for canny
    for (k, v, st) in [("width", json!(300), 400), ("frames", json!(40), 400), ("file", json!("nothing-here"), 404)] {
        let mut bad = ask.clone();
        bad[k] = v;
        let e = err(&a, "video.control", bad);
        assert_eq!(e["status"], st, "{k}: {e}");
    }
    let a = door("control-depth2", vec![video, {
        let mut d = entry("depth-anything-v2-small", "image", &[], true);
        d["arch"] = json!("depth-anything-v2");
        d
    }], vec![]);
    let clips2 = std::env::temp_dir().join(format!("nextsycl-front-door-{}-control-depth2", std::process::id())).join("clips");
    std::fs::create_dir_all(&clips2).unwrap();
    std::fs::copy(clips.join("take.mp4"), clips2.join("take.mp4")).unwrap();
    // with a depth model: depth offered, a job of the image queue (wait false answers with it)
    let v = ok(&a, "system.version", json!({}));
    assert!(v["features"].as_array().unwrap().iter().any(|x| x == "video.control.depth"), "{v}");
    let job = ok(&a, "video.control", ask.clone());
    assert_eq!((job["kind"].as_str(), job["method"].as_str()), (Some("image"), Some("video.control")), "{job}");
    // the depth model's methods: video.control alone; it draws nothing
    let all = ok(&a, "system.models", json!({}));
    let list: Vec<Value> = all.as_array().cloned().or_else(|| all["models"].as_array().cloned()).unwrap_or_default();
    let m = list.iter().find(|m| m["id"] == "depth-anything-v2-small").unwrap_or_else(|| panic!("not listed in {all}"));
    assert_eq!((m["capabilities"].clone(), m["methods"].clone()), (json!(["depth"]), json!(["video.control"])), "{m}");
}

#[test]
fn a_song_from_a_recording_is_checked_before_it_is_queued() {
    let mut ace = entry("acestep-1.5", "audio", &[], true);
    ace["arch"] = json!("acestep");
    let mut voice = entry("voxcpm2", "audio", &[], true);
    voice["arch"] = json!("voxcpm2");
    voice["speech"] = json!(["clone"]);
    let a = door("song", vec![ace, voice], vec![]);
    // a task that works on a recording needs the recording
    let e = err(&a, "audio.generate", json!({"model": "acestep-1.5", "instructions": "calm", "task": "cover"}));
    assert_eq!(e["status"], 400, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| m.contains("the recording")), "{e}");
    // an unknown task is refused with the ones there are (the option is an enum: the type check names them)
    let e = err(&a, "audio.generate", json!({"model": "acestep-1.5", "instructions": "calm", "task": "remix"}));
    assert_eq!(e["status"], 400, "{e}");
    assert!(e["message"].as_str().is_some_and(|m| ["remix", "text2music", "cover", "repaint", "edit", "lego"].iter().all(|w| m.contains(w))), "{e}");
    // an edit says what the recording sings now
    let e = err(&a, "audio.generate", json!({"model": "acestep-1.5", "instructions": "calm", "task": "edit", "audio": "AAAA"}));
    assert!(e["message"].as_str().is_some_and(|m| m.contains("source_lyrics")), "{e}");
    // a strength is a fraction
    let e = err(&a, "audio.generate", json!({"model": "acestep-1.5", "instructions": "calm", "task": "cover", "audio": "AAAA", "cover_strength": 3}));
    assert_eq!(e["status"], 400, "{e}");
    // a model that cannot take a recording is refused, and named
    let e = err(&a, "audio.generate", json!({"model": "voxcpm2", "instructions": "calm", "task": "cover", "audio": "AAAA"}));
    assert!(e["message"].as_str().is_some_and(|m| m.contains("makes no song from a recording")), "{e}");
}

#[test]
fn state_and_busy_answer_with_nothing_loaded() {
    let a = door("state", vec![entry("chat", "llm", &[], true), entry("pic", "image", &[], false)], vec![card("ghost", "audio", &[], 4)]);
    let st = ok(&a, "system.state", json!({}));
    for k in ["host", "cards", "models", "services", "runs", "maintenance", "available", "pulls", "auto_pull"] {
        assert!(st.get(k).is_some(), "system.state lacks {k}: {st}");
    }
    assert!(st["available"].as_array().is_some_and(|v| v.iter().any(|m| m["id"] == "ghost")), "the card's model is offered: {st}");
    assert_eq!(st["pulls"], json!([]));
    let b = ok(&a, "system.busy", json!({}));
    assert_eq!(b["busy"], false, "{b}");
}

#[test]
fn the_specification_describes_every_method_the_box_offers() {
    let a = door("spec", vec![entry("chat", "llm", &[], true), entry("pic", "image", &[], true), entry("m3d", "model3d", &["generate", "paint"], true)], vec![]);
    // the YAML and the page's copy describe the same box
    let (st, yaml) = http(&a, "GET", "/openapi.yml", Some(TOKEN), None);
    assert_eq!(st, 200);
    assert!(yaml.lines().any(|l| l.starts_with("openapi:")) && yaml.lines().any(|l| l.starts_with("paths:")), "a YAML OpenAPI document");
    let (st, page) = http(&a, "GET", "/internal_api/spec", Some(TOKEN), None);
    assert_eq!(st, 200);
    let spec: Value = serde_json::from_str::<Value>(&page).expect("/internal_api/spec is JSON")["spec"].clone();
    let text = spec.to_string();
    assert!(spec["openapi"].as_str().is_some_and(|v| v.starts_with("3.")), "{}", spec["openapi"]);
    let paths = spec["paths"].as_object().expect("paths");
    let v = ok(&a, "system.version", json!({}));
    for m in v["methods"].as_array().unwrap().iter().filter_map(Value::as_str) {
        // each callable method is a path of the specification (/rpc/<method>)
        assert!(paths.contains_key(&format!("/rpc/{m}")), "{m} is callable but not in the specification");
    }
    assert!(paths.contains_key("/rpc/system.ping"));
    assert!(text.contains("model_not_downloaded"), "the not-downloaded error is documented");
    // a kind not enabled is not described
    assert!(!paths.contains_key("/rpc/audio.speak"), "audio is not enabled here");
}

#[test]
fn a_busy_door_keeps_answering_its_other_callers() {
    // many callers at once: the door's per-connection threads answer ping while others ask for state
    let a = Arc::new(door("concurrent", vec![entry("chat", "llm", &[], true)], vec![]));
    let hs: Vec<_> = (0..12).map(|i| {
        let a = a.clone();
        std::thread::spawn(move || {
            let m = if i % 2 == 0 { "system.ping" } else { "system.busy" };
            assert_eq!(rpc(&a, m, json!({}))["ok"], true);
        })
    }).collect();
    for h in hs {
        h.join().unwrap();
    }
}

/// A stand-in image server holding `model`, loaded at `loaded_at` with a 600 s idle exit: what the door asks of one
/// (/api/info, /api/progress) and its page; the paths it was asked, in order
fn fake_image_server(model: &'static str, loaded_at: f64) -> (u16, Arc<Mutex<Vec<String>>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let asked = Arc::new(Mutex::new(Vec::new()));
    let seen = asked.clone();
    std::thread::spawn(move || {
        for mut c in l.incoming().flatten() {
            // the whole head (closing with some of it unread would reset the connection, the answer lost)
            let _ = c.set_read_timeout(Some(Duration::from_secs(2)));
            let mut raw = Vec::new();
            let mut buf = [0u8; 8192];
            while !raw.windows(4).any(|w| w == b"\r\n\r\n") {
                match c.read(&mut buf) {
                    Ok(n) if n > 0 => raw.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            if raw.is_empty() {
                continue;
            }
            let head = String::from_utf8_lossy(&raw).into_owned();
            let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
            seen.lock().unwrap().push(path.clone());
            let (ty, body) = match path.as_str() {
                "/internal_api/info" => ("application/json", json!({"model": model, "loaded_at": loaded_at, "idle_exit_s": 600, "idle_since": loaded_at}).to_string()),
                "/internal_api/progress" => ("application/json", json!({"busy": false, "waiting": 0}).to_string()),
                _ => ("text/html", "<html>the page</html>".to_string()),
            };
            let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: {ty}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    (port, asked)
}

#[test]
fn a_loaded_model_says_when_it_loaded_and_when_it_was_last_asked() {
    let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    let loaded_at = now() - 120.0;
    let (port, asked) = fake_image_server("pic", loaded_at);
    let ports = Ports { llm: 0, switch: 0, image: port, audio: 0, model3d: 0, image2: 0, audio2: 0, model3d2: 0, video: 0, chat_ui: 0 };
    let a = door_with("timing", vec![entry("pic", "image", &[], true), entry("other", "image", &[], true)], vec![], ports);
    let row = |id: &str| {
        let all = ok(&a, "system.models", json!({}));
        all["models"].as_array().unwrap().iter().find(|m| m["id"] == id).cloned().unwrap()
    };
    // loaded, nothing asked of it through here yet: its load from its server, no request, unloading 600 s after the load
    let m = row("pic");
    let near = |v: &Value| v.as_f64().is_some_and(|t| (t - loaded_at).abs() < 1e-3);
    assert!(near(&m["loaded_at"]), "{m}");
    assert!(m["loaded_s_ago"].as_u64().is_some_and(|s| (119..=125).contains(&s)), "{m}");
    assert_eq!((m["last_request_at"].clone(), m["idle_s"].clone()), (Value::Null, Value::Null), "{m}");
    assert!(m["unload_in_s"].as_u64().is_some_and(|s| (470..=481).contains(&s)), "{m}");
    let inst = m["instances"].as_array().unwrap();
    assert_eq!(inst.len(), 1, "{m}");
    assert_eq!((inst[0]["port"].clone(), inst[0]["busy"].clone()), (json!(port), json!(false)), "{m}");
    // a model not loaded: null times, no copies
    let o = row("other");
    assert_eq!((o["loaded_at"].clone(), o["unload_in_s"].clone(), o["instances"].clone()), (Value::Null, Value::Null, json!([])), "{o}");
    // the page's polling through /open is no request
    let (st, _) = http(&a, "GET", "/open/pic/internal_api/progress", Some(TOKEN), None);
    assert_eq!(st, 200);
    assert_eq!(row("pic")["last_request_at"], Value::Null, "polling is not a request");
    // the page opened through the door is
    let t0 = now();
    let (st, body) = http(&a, "GET", "/open/pic/", Some(TOKEN), None);
    assert_eq!((st, body.as_str()), (200, "<html>the page</html>"));
    assert!(asked.lock().unwrap().iter().any(|p| p == "/"), "the page went to its server");
    let m = row("pic");
    assert!(m["last_request_at"].as_f64().is_some_and(|t| t >= t0 - 1.0), "{m}");
    assert!(m["idle_s"].as_u64().is_some_and(|s| s <= 2), "{m}");
    assert_eq!(m["instances"][0]["idle_s"], m["idle_s"], "{m}");
    // system.busy's slot for it carries the same times
    let busy = ok(&a, "system.busy", json!({}));
    let slot = busy["slots"].as_array().unwrap().iter().find(|x| x["port"] == port).cloned().unwrap();
    assert!(near(&slot["loaded_at"]), "{slot}");
    assert!(slot["idle_s"].as_u64().is_some_and(|s| s <= 2), "{slot}");
    // pinned: no idle unload
    ok(&a, "system.pin", json!({"model": "pic"}));
    assert_eq!(row("pic")["unload_in_s"], Value::Null);
}

/// One request with a binary body: (status, the head, the body's bytes)
fn raw(addr: &str, method: &str, path: &str, token: Option<&str>, headers: &str, body: &[u8]) -> (u16, String, Vec<u8>) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    let auth = token.map(|t| format!("Authorization: Bearer {t}\r\n")).unwrap_or_default();
    write!(s, "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n{auth}{headers}Content-Length: {}\r\n\r\n", body.len()).unwrap();
    s.write_all(body).unwrap();
    let mut all = Vec::new();
    let _ = s.read_to_end(&mut all);
    let at = all.windows(4).position(|w| w == b"\r\n\r\n").map_or(all.len(), |p| p + 4);
    let head = String::from_utf8_lossy(&all[..at]).into_owned();
    let status = head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    (status, head, all[at..].to_vec())
}

fn header_of(head: &str, name: &str) -> Option<String> {
    head.lines().find_map(|l| l.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.trim().to_string()))
}

/// The blob methods end to end: raw bytes in with a type (blob.upload), the id back in a header, the same bytes the same id,
/// blob.stat, the bytes out whole and by offset and length (blob.download), every error the /rpc envelope, only POST,
/// a reference in a method's body resolved (or refused by its field), delete
#[test]
fn a_blob_goes_in_as_bytes_and_out_by_id() {
    let a = door("blob", vec![entry("img", "image", &["generate"], true)], vec![]);
    let png = nextsycl_image::Picture { width: 4, height: 4, channels: 3, data: vec![99; 48] }.png_bytes(&[]).unwrap();
    let wav = nextsycl_audio::Audio { rate: 24000, channels: 1, samples: vec![0.0; 4800] }.wav(&[]);
    let ct = |t: &str| format!("Content-Type: {t}\r\nX-Blob-Name: hero.png\r\n");
    let envelope = |body: &[u8]| -> Value { serde_json::from_slice(body).unwrap_or_else(|e| panic!("not an envelope ({e}): {}", String::from_utf8_lossy(body))) };
    let download = |body: Value| raw(&a, "POST", "/rpc/blob.download", Some(TOKEN), "Content-Type: application/json\r\n", body.to_string().as_bytes());
    // the token: the envelope's 401, HTTP 200 like every /rpc error
    let (st, _, body) = raw(&a, "POST", "/rpc/blob.upload", None, &ct("image/png"), &png);
    let v = envelope(&body);
    assert_eq!((st, v["ok"].clone(), v["error"]["status"].clone()), (200, json!(false), json!(401)), "{v}");
    // kept: HTTP 200, the id in X-Blob-Id and in the envelope, new true
    let (st, head, body) = raw(&a, "POST", "/rpc/blob.upload", Some(TOKEN), &ct("image/png"), &png);
    assert_eq!(st, 200, "{head}{}", String::from_utf8_lossy(&body));
    let id = header_of(&head, "x-blob-id").expect("X-Blob-Id");
    assert_eq!(id.len(), 32);
    assert!(header_of(&head, "location").is_none(), "{head}");
    let v = envelope(&body);
    assert_eq!((v["ok"].clone(), v["result"]["id"].clone(), v["result"]["type"].clone(), v["result"]["size"].clone(), v["result"]["name"].clone()),
               (json!(true), json!(id), json!("image/png"), json!(png.len()), json!("hero.png")), "{v}");
    assert_eq!((v["result"]["new"].clone(), v["result"]["ref"].clone()), (json!(true), json!(format!("blob:{id}"))), "{v}");
    // the same bytes: the same id, new false
    let (st, head, body) = raw(&a, "POST", "/rpc/blob.upload", Some(TOKEN), "Content-Type: application/octet-stream\r\n", &png);
    assert_eq!((st, header_of(&head, "x-blob-id")), (200, Some(id.clone())), "{head}");
    assert_eq!(envelope(&body)["result"]["new"], json!(false));
    // blob.stat: there, and not there
    let r = ok(&a, "blob.stat", json!({"id": id}));
    assert_eq!((r["exists"].clone(), r["type"].clone(), r["size"].clone(), r["name"].clone()), (json!(true), json!("image/png"), json!(png.len()), json!("hero.png")), "{r}");
    let unknown = "0".repeat(32);
    let r = ok(&a, "blob.stat", json!({"id": unknown}));
    assert_eq!((r["exists"].clone(), r["type"].clone()), (json!(false), Value::Null), "{r}");
    assert_eq!(err(&a, "blob.stat", json!({"id": "not-an-id"}))["status"], 400);
    // blob.download: the whole file, then a part by offset and length
    let (st, head, body) = download(json!({"id": id}));
    assert_eq!((st, body.as_slice()), (200, png.as_slice()));
    assert_eq!(header_of(&head, "content-type").as_deref(), Some("image/png"));
    assert_eq!(header_of(&head, "x-blob-id").as_deref(), Some(id.as_str()));
    assert_eq!((header_of(&head, "x-blob-size"), header_of(&head, "x-blob-offset"), header_of(&head, "content-length")),
               (Some(png.len().to_string()), Some("0".into()), Some(png.len().to_string())), "{head}");
    assert_eq!(header_of(&head, "x-blob-name").as_deref(), Some("hero.png"));
    let (st, head, body) = download(json!({"id": id, "offset": 8, "length": 8}));
    assert_eq!((st, body.as_slice()), (200, &png[8..16]));
    assert_eq!((header_of(&head, "x-blob-offset"), header_of(&head, "content-length"), header_of(&head, "x-blob-size")), (Some("8".into()), Some("8".into()), Some(png.len().to_string())), "{head}");
    let (_, _, body) = download(json!({"id": id, "offset": 40}));
    assert_eq!(body.as_slice(), &png[40..], "no length: to the end");
    // the errors of a download are the envelope as JSON, no X-Blob-Id: an unknown id, a bad one, an offset past the end
    for (b, want) in [(json!({"id": unknown}), 404), (json!({"id": "not-an-id"}), 400), (json!({}), 400), (json!({"id": id, "offset": png.len()}), 400), (json!({"id": id, "length": 0}), 400)] {
        let (st, head, body) = download(b.clone());
        let v = envelope(&body);
        assert_eq!((st, v["ok"].clone(), v["error"]["status"].clone()), (200, json!(false), json!(want)), "{b}: {v}");
        assert!(header_of(&head, "x-blob-id").is_none() && header_of(&head, "content-type").as_deref() == Some("application/json"), "{head}");
    }
    // the errors of an upload: the envelope (HTTP 200), error.status 400 / 415
    for (headers, body, want) in [("Content-Type: image/png\r\n", &b""[..], 400), ("Content-Type: audio/wav\r\n", &png[..], 400), ("Content-Type: text/plain\r\n", &b"hi"[..], 415)] {
        let (st, head, out) = raw(&a, "POST", "/rpc/blob.upload", Some(TOKEN), headers, body);
        let v = envelope(&out);
        assert_eq!((st, v["ok"].clone(), v["error"]["status"].clone()), (200, json!(false), json!(want)), "{headers}: {v}");
        assert!(header_of(&head, "x-blob-id").is_none(), "{head}");
    }
    // POST only: no other verb answers a blob method
    for (m, path) in [("GET", "/rpc/blob.download"), ("GET", "/rpc/blob.upload"), ("PUT", "/rpc/blob.upload"), ("DELETE", "/rpc/blob.delete"),
                      ("GET", "/rpc/blob.stat"), ("PATCH", "/rpc/blob.upload")] {
        let (st, _, body) = raw(&a, m, path, Some(TOKEN), "", b"{}");
        let v: Value = if m == "HEAD" { json!({"ok": false}) } else { envelope(&body) };
        assert_eq!((st, v["ok"].clone()), (200, json!(false)), "{m} {path}: {v}");
        assert!(body.is_empty() || v["error"]["status"] == 400, "{m} {path}: not POST: {v}");
    }
    // the first routes still answer, a deprecated facade over the same store: real statuses, Deprecation + Link to the method
    let dep = |head: &str, successor: &str| {
        assert_eq!(header_of(head, "deprecation").as_deref(), Some("true"), "{head}");
        assert!(header_of(head, "link").is_some_and(|l| l.contains(&format!("</rpc/{successor}>")) && l.contains("successor-version")), "{head}");
    };
    let (st, head, body) = raw(&a, "POST", "/rpc/blob", Some(TOKEN), "Content-Type: image/png\r\n", &png);
    assert_eq!((st, header_of(&head, "x-blob-id")), (200, Some(id.clone())), "the same bytes, the same id (kept already): {head}");
    assert_eq!(envelope(&body)["result"]["new"], false);
    dep(&head, "blob.upload");
    let (st, head, body) = raw(&a, "GET", &format!("/rpc/blob/{id}"), Some(TOKEN), "", b"");
    assert_eq!((st, body.as_slice()), (200, png.as_slice()), "{head}");
    dep(&head, "blob.download");
    let (st, head, body) = raw(&a, "GET", &format!("/rpc/blob/{id}"), Some(TOKEN), "Range: bytes=8-15\r\n", b"");
    assert_eq!((st, body.as_slice()), (206, &png[8..16]), "{head}");
    assert_eq!(header_of(&head, "content-range"), Some(format!("bytes 8-15/{}", png.len())));
    let (st, head, _) = raw(&a, "GET", &format!("/rpc/blob/{unknown}"), Some(TOKEN), "", b"");
    assert_eq!(st, 404, "{head}");
    dep(&head, "blob.download");
    let (st, _, _) = raw(&a, "GET", &format!("/rpc/blob/{id}"), None, "", b"");
    assert_eq!(st, 401, "the old routes need the token too");
    let (_, _, w0) = raw(&a, "PUT", "/rpc/blob", Some(TOKEN), "Content-Type: audio/wav\r\n", &wav);
    let w0 = envelope(&w0)["result"]["id"].as_str().unwrap().to_string();
    let (st, head, _) = raw(&a, "DELETE", &format!("/rpc/blob/{w0}"), Some(TOKEN), "", b"");
    assert_eq!(st, 200, "{head}");
    dep(&head, "blob.delete");
    assert_eq!(ok(&a, "blob.stat", json!({"id": w0}))["exists"], false, "one store: deleted by the old route, gone for the methods");
    assert_eq!(ok(&a, "blob.stat", json!({"id": id}))["exists"], true, "the old routes read the same store");
    // the method names in any case
    assert_eq!(ok(&a, "BLOB.Stat", json!({"id": id}))["exists"], true);
    let (_, head, _) = raw(&a, "POST", "/rpc/Blob.Upload", Some(TOKEN), &ct("image/png"), &png);
    assert_eq!(header_of(&head, "x-blob-id").as_deref(), Some(id.as_str()));
    // a reference in a method's body: the unknown one is 404 naming the field, a recording where a picture goes 400, a good one passes
    let (_, _, w) = raw(&a, "POST", "/rpc/blob.upload", Some(TOKEN), "Content-Type: audio/wav\r\n", &wav);
    let wid = serde_json::from_slice::<Value>(&w).unwrap()["result"]["id"].as_str().unwrap().to_string();
    let e = err(&a, "image.generate", json!({"prompt": "x", "image": format!("blob:{unknown}")}));
    assert_eq!((e["status"].clone(), e["field"].clone()), (json!(404), json!("image")), "{e}");
    let e = err(&a, "image.generate", json!({"prompt": "x", "image": format!("blob:{wid}")}));
    assert!(e["status"] == 400 && e["message"].as_str().unwrap().contains("audio/wav"), "{e}");
    let v = rpc(&a, "image.generate", json!({"prompt": "x", "image": id, "wait": false}));
    assert!(!v.to_string().contains("no blob"), "a good reference is read in, whatever comes next: {v}");
    // the servers' own file form is refused from a caller, plain or spelled with an escape (nothing reads a path by naming it)
    let e = err(&a, "image.generate", json!({"prompt": "x", "image": "nsfile:/etc/passwd"}));
    assert!(e["message"].as_str().unwrap().contains("nsfile"), "{e}");
    let escaped = br#"{"prompt": "x", "image": "ns\u0066ile:/etc/passwd"}"#;
    let (_, _, body) = raw(&a, "POST", "/rpc/image.generate", Some(TOKEN), "Content-Type: application/json\r\n", escaped);
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert!(v["ok"] == false && v["error"]["message"].as_str().unwrap().contains("nsfile"), "{v}");
    // system.files.stat / delete by id, then DELETE
    let r = ok(&a, "system.files.stat", json!({"kind": "blob", "name": wid}));
    assert_eq!(r["type"], "audio/wav", "{r}");
    assert_eq!(ok(&a, "system.files.delete", json!({"kind": "blob", "name": wid}))["deleted"], json!([wid]));
    assert_eq!(ok(&a, "blob.stat", json!({"id": wid}))["exists"], false);
    assert_eq!(ok(&a, "blob.delete", json!({"id": id}))["deleted"], json!([id]));
    assert_eq!(err(&a, "blob.delete", json!({"id": id}))["status"], 404);
    assert_eq!(download(json!({"id": id})).2.first(), Some(&b'{'), "gone: the envelope");
    // the document describes the methods: upload and download by hand, stat and delete from the table, no old route
    let (_, text) = http(&a, "GET", "/openapi.yml", None, None);
    assert!(text.contains("/rpc/blob.upload") && text.contains("/rpc/blob.download") && text.contains("/rpc/blob.stat") && text.contains("/rpc/blob.delete") && text.contains("X-Blob-Id"),
            "the document lists the blob methods");
    assert!(!text.contains("/rpc/blob/{id}") && !text.contains("blob.put") && !text.contains("/rpc/blob:"), "and no old route");
}

/// A video method takes blobs in its clips-directory fields: each is put in the clips directory under a name of its own
/// (once), the wrong family and an unknown blob are refused by field - before the studio is asked
#[test]
fn a_video_method_takes_blobs_for_its_pictures_clips_and_sounds() {
    let a = door("video-blob", vec![entry("h3", "video", &[], true)], vec![]);
    let clips = std::env::temp_dir().join(format!("nextsycl-front-door-{}-video-blob", std::process::id())).join("clips");
    let png = nextsycl_image::Picture { width: 4, height: 4, channels: 3, data: vec![7; 48] }.png_bytes(&[]).unwrap();
    let wav = nextsycl_audio::Audio { rate: 24000, channels: 1, samples: vec![0.0; 4800] }.wav(&[]);
    let put = |t: &str, b: &[u8]| {
        let (st, head, body) = raw(&a, "POST", "/rpc/blob.upload", Some(TOKEN), &format!("Content-Type: {t}\r\n"), b);
        assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
        header_of(&head, "x-blob-id").unwrap()
    };
    let (p, w) = (put("image/png", &png), put("audio/wav", &wav));
    // unknown: 404 on the field; a recording where pictures go: 400
    let e = err(&a, "video.generate", json!({"prompt": "x", "first_frame": "blob:00000000000000000000000000000000"}));
    assert_eq!((e["status"].clone(), e["message"].as_str().unwrap().starts_with("first_frame:")), (json!(404), true), "{e}");
    let e = err(&a, "video.generate", json!({"prompt": "x", "ref_images": [format!("blob:{p}"), format!("blob:{w}")]}));
    assert!(e["status"] == 400 && e["message"].as_str().unwrap().starts_with("ref_images[1]:") && e["message"].as_str().unwrap().contains("a picture"), "{e}");
    // good ones: the studio is not up in this test (its answer is an error), but the files are where it looks, once
    let v = rpc(&a, "video.generate", json!({"prompt": "x", "first_frame": format!("blob:{p}"), "ref_images": [p.clone()], "ref_audios": [format!("blob:{w}")],
                                              "guide_clip": format!("blob:{p}:1:5,prev:22:0")}));
    assert!(!v.to_string().contains("no blob"), "{v}");
    assert_eq!(std::fs::read(clips.join(format!("ref_blob_{p}.png"))).unwrap(), png);
    assert_eq!(std::fs::read(clips.join(format!("ref_blob_{w}.wav"))).unwrap(), wav);
}

/// A stand-in audio server for the bench: its info, and an isolate that drains its body and records its size and what it
/// starts with
#[allow(clippy::type_complexity)]
fn bench_audio_server(model: &'static str) -> (u16, Arc<Mutex<Vec<(usize, String)>>>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let got = Arc::new(Mutex::new(Vec::new()));
    let seen = got.clone();
    std::thread::spawn(move || {
        for mut c in l.incoming().flatten() {
            let _ = c.set_read_timeout(Some(Duration::from_secs(20)));
            let mut raw = Vec::new();
            let mut buf = vec![0u8; 1 << 16];
            let mut at = None;
            while at.is_none() {
                match c.read(&mut buf) {
                    Ok(n) if n > 0 => {
                        raw.extend_from_slice(&buf[..n]);
                        at = raw.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4);
                    }
                    _ => break,
                }
            }
            let Some(at) = at else { continue };
            let head = String::from_utf8_lossy(&raw[..at]).into_owned();
            let len: usize = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0))).unwrap_or(0);
            while raw.len() < at + len {
                match c.read(&mut buf) {
                    Ok(n) if n > 0 => raw.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
            let body = if path == "/internal_api/info" {
                json!({"model": model, "loaded_at": 1.0, "idle_exit_s": 600, "idle_since": 1.0}).to_string()
            } else if path == "/internal_api/progress" {
                json!({"busy": false, "waiting": 0}).to_string()
            } else if path.contains("isolate") {
                seen.lock().unwrap().push((len, String::from_utf8_lossy(&raw[at..(at + 400).min(raw.len())]).into_owned()));
                json!({"data": [{"role": "voice", "url": "http://nextsycl/v1/audio/files/none.wav"}]}).to_string()
            } else {
                "{}".to_string()
            };
            let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
        }
    });
    (port, got)
}

/// What the front door adds to an audio.isolate of a 10 MB WAV (kept as a blob): the call's time and the process's peak
/// memory, and what the kind's server was sent. Run: cargo test --release --test front_door bench_ -- --ignored --nocapture
#[test]
#[ignore]
fn bench_a_ten_megabyte_wav_through_audio_isolate() {
    let (port, got) = bench_audio_server("voice-isolator");
    let ports = Ports { llm: 0, switch: 0, image: 0, audio: port, model3d: 0, image2: 0, audio2: 0, model3d2: 0, video: 0, chat_ui: 0 };
    let mut m = entry("voice-isolator", "audio", &[], true);
    m["arch"] = json!("voice-isolator");
    let a = door_with("bench", vec![m], vec![], ports);
    // a 10 MB WAV (5 s of 16-bit stereo at 1 MHz would do; 2.6 M float samples as 32-bit: 10.5 MB)
    let wav = nextsycl_audio::Audio { rate: 24000, channels: 1, samples: (0..5_200_000).map(|i| ((i as f32) * 0.01).sin() * 0.3).collect() }.wav(&[]);
    let (st, head, body) = raw(&a, "POST", "/rpc/blob.upload", Some(TOKEN), "Content-Type: audio/wav\r\n", &wav);
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let id = header_of(&head, "x-blob-id").unwrap();
    let hwm = || std::fs::read_to_string("/proc/self/status").unwrap().lines().find_map(|l| l.strip_prefix("VmHWM:").map(|v| v.trim().to_string())).unwrap_or_default();
    let before = hwm();
    let mut times = Vec::new();
    for i in 0..5 {
        let t = std::time::Instant::now();
        let v = rpc(&a, "audio.isolate", json!({"audio": format!("blob:{id}"), "label": format!("bench-{i}"), "wait": true}));
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(v["ok"], true, "{v}");
    }
    let seen = got.lock().unwrap();
    println!("BENCH wav {} bytes; the server was sent {:?} bytes (first body: {}...)", wav.len(), seen.iter().map(|s| s.0).collect::<Vec<_>>(), seen.first().map(|s| s.1.chars().take(120).collect::<String>()).unwrap_or_default());
    println!("BENCH call ms {:?}; peak RSS before {before}, after {}", times.iter().map(|t| t.round()).collect::<Vec<_>>(), hwm());
}
