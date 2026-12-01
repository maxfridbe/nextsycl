//! The backplane's behaviour, with no GPU and no model: the real `Home` over a temporary registry, the program it runs a
//! shell script that notes what it was told, model servers that are threads answering as a server does, and the cards
//! given from here (Home::fix_cards) from what those "servers" hold. Called as a client calls it.
//!
//! What only the real thing can show is not here: real memory letting go, the switcher in front of a real chat server,
//! a daemon's real worker kept by /engine/keep.
//!
//! `cargo test -p nextsycl-serve --test backplane`

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nextsycl_serve::home::registry::Store;
use nextsycl_serve::home::{Home, Options, Ports};
use serde_json::{json, Value};

const TOKEN: &str = "ns-test-token";

struct Mem {
    dir: PathBuf,
    models: Arc<Mutex<Vec<Value>>>,
    max_rsvp: Option<String>,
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
            // no lock file of the box's own gets in the test's way
            "NS_GPU_LOCK" => Some("off".to_string()),
            "NS_SOCKET_DIR" => Some(self.dir.to_string_lossy().into_owned()),
            "NS_MAX_RSVP_S" => self.max_rsvp.clone(),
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
}

/// A port no other box of this run has been given: asking the system for a free one and letting it go hands the same
/// one to two boxes now and then, and a client then talks to another test's door
fn free_port() -> u16 {
    static NEXT: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);
    let _ = NEXT.compare_exchange(0, 20000 + (std::process::id() % 5000) as u16, Ordering::Relaxed, Ordering::Relaxed);
    loop {
        let p = NEXT.fetch_add(1, Ordering::Relaxed);
        if TcpListener::bind(("127.0.0.1", p)).is_ok() {
            return p;
        }
    }
}

fn read_request(s: &mut TcpStream) -> Option<(String, String, Value)> {
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    let mut raw = Vec::new();
    let mut b = [0u8; 4096];
    loop {
        if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&raw[..i]).into_owned();
            let len: usize = head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0))).unwrap_or(0);
            while raw.len() < i + 4 + len {
                let n = s.read(&mut b).ok()?;
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&b[..n]);
            }
            let mut first = head.lines().next()?.split_whitespace();
            let (m, p) = (first.next()?.to_string(), first.next()?.to_string());
            let body = serde_json::from_slice(&raw[i + 4..]).unwrap_or(Value::Null);
            return Some((m, p, body));
        }
        let n = s.read(&mut b).ok()?;
        if n == 0 {
            return None;
        }
        raw.extend_from_slice(&b[..n]);
    }
}

fn answer(s: &mut TcpStream, status: u16, v: &Value) {
    let b = v.to_string();
    let _ = write!(s, "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{b}", b.len());
}

/// A box of fake servers around a real front door
struct Box_ {
    dir: PathBuf,
    addr: String,
    home: Arc<Home>,
    models: Arc<Mutex<Vec<Value>>>,
    video: u16,
    image: u16,
    stop: Arc<AtomicBool>,
}

impl Drop for Box_ {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(150));
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn note(dir: &Path, what: &str) {
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("seen.log")) {
        let _ = writeln!(f, "{what}");
    }
}

/// A server's answers: an image, audio or chat server, or the studio with its daemon
fn serve_one(dir: &Path, port: u16, is_video: bool, id: &str, mut s: TcpStream) {
    let Some((method, path, body)) = read_request(&mut s) else { return };
    note(dir, &format!("{port} {method} {path} {body}"));
    let file = |n: &str| dir.join(format!("{n}-{port}"));
    if is_video {
        let status = std::fs::read(dir.join("studio.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .unwrap_or(json!({"idle": true, "queue_items": []}));
        let v = match path.as_str() {
            "/internal_api/engine/status" => {
                let names: Vec<Value> = std::fs::read_to_string(dir.join("engines")).unwrap_or_default().split_whitespace().map(|n| json!({"name": n})).collect();
                let w = std::fs::read_to_string(dir.join("worker")).unwrap_or_default();
                let gpus = if w.trim().is_empty() { json!([{"gpu": 0, "engine": "unloaded"}]) } else { json!([{"gpu": 0, "engine": "loaded", "denoiser": w.trim()}]) };
                json!({"engines": names, "gpus": gpus})
            }
                        "/internal_api/engine/keep" => json!({"kept": [0]}),
            "/internal_api/studio/llm.mode" => json!({"ok": true, "result": {}}),
            "/internal_api/studio/jobs.list" => json!({"ok": true, "result": {"jobs": std::fs::read(dir.join("clips.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).unwrap_or(json!([]))}}),
            "/internal_api/studio/admission" => json!({"ok": true, "result": std::fs::read(dir.join("admission.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()).unwrap_or(json!({"reentered": false, "gate": "free"}))}),
            "/internal_api/studio/generate" if dir.join("admission.json").exists() => json!({"ok": true, "result": {"queued": false, "state": "running", "reentered": true, "job": {"label": "the first"}}}),
            "/internal_api/studio/generate" => json!({"ok": true, "result": {"queued": body["queue"] == true, "label": body["label"]}}),
            _ => json!({"ok": true, "result": status}),
        };
        return answer(&mut s, 200, &v);
    }
    let v = match (method.as_str(), path.as_str()) {
        ("GET", "/internal_api/info") => json!({"model": id, "loading": false}),
        ("GET", "/internal_api/progress") => json!({"busy": file("busy").exists(), "waiting": 0}),
        ("GET", "/v1/models") => json!({"data": [{"id": id, "status": {"value": "loaded"}}]}),
                ("POST", p) if p.starts_with("/v1/") || p.starts_with("/internal_api/") => {
            if let Ok(t) = std::fs::read_to_string(file("slow")) {
                std::thread::sleep(Duration::from_secs_f64(t.trim().parse().unwrap_or(0.0)));
            }
            json!({"data": [{"url": "http://nextsycl/x.png"}], "nextsycl": {"seed": 1}, "choices": []})
        }
        _ => json!({}),
    };
    answer(&mut s, 200, &v);
}

/// A port that answers while its file (up-<port>: "<id> <gpu> <kind>") says a server is on it
fn fake_port(dir: PathBuf, port: u16, is_video: bool, stop: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        let mut l: Option<TcpListener> = None;
        while !stop.load(Ordering::Relaxed) {
            let up = std::fs::read_to_string(dir.join(format!("up-{port}"))).ok();
            match (&up, &l) {
                (Some(_), None) => {
                    if let Ok(x) = TcpListener::bind(("127.0.0.1", port)) {
                        x.set_nonblocking(true).unwrap();
                        l = Some(x);
                    }
                }
                (None, Some(_)) => l = None,
                _ => {}
            }
            if let (Some(x), Some(u)) = (&l, &up) {
                if let Ok((s, _)) = x.accept() {
                    s.set_nonblocking(false).unwrap();
                    let (d, id) = (dir.clone(), u.split_whitespace().next().unwrap_or("").to_string());
                    std::thread::spawn(move || serve_one(&d, port, is_video, &id, s));
                    continue;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    });
}

/// The cards as the fake servers hold them: `n` of 32 GiB
fn fake_cards(dir: PathBuf, home: Arc<Home>, models: Arc<Mutex<Vec<Value>>>, ports: Vec<u16>, n: usize, stop: Arc<AtomicBool>) {
    let set = move || {
        let mut cards: Vec<Value> = (0..n).map(|i| json!({"index": i, "vram_total_mb": 32768, "vram_used_mb": 0, "procs": []})).collect();
        for p in &ports {
            let Ok(u) = std::fs::read_to_string(dir.join(format!("up-{p}"))) else { continue };
            let f: Vec<&str> = u.split_whitespace().collect();
            let (id, gpu, kind) = (f[0], f[1].parse::<usize>().unwrap_or(0), f[2]);
            if kind == "video" {
                continue;
            }
            let mb = models.lock().unwrap().iter().find(|m| m["id"] == id).and_then(|m| m["vram_gib"].as_f64()).unwrap_or(1.0) * 1024.0;
            let c = &mut cards[gpu];
            c["vram_used_mb"] = json!(c["vram_used_mb"].as_u64().unwrap() + mb as u64);
            c["procs"].as_array_mut().unwrap().push(json!({"pid": 1, "program": "nextsycl", "kind": kind, "model": id, "port": p.to_string(), "vram_mb": mb as u64}));
        }
        home.fix_cards(Value::from(cards));
    };
    set();
    std::thread::spawn(move || {
        while !stop.load(Ordering::Relaxed) {
            set();
            std::thread::sleep(Duration::from_millis(100));
        }
    });
}

fn image(id: &str, gib: f64) -> Value {
    json!({"id": id, "kind": "image", "enabled": true, "arch": "qwenimage", "file": format!("/nonexistent/{id}"), "gpus": "0", "title": id, "vram_gib": gib})
}

fn chat(id: &str, gib: f64) -> Value {
    json!({"id": id, "kind": "llm", "enabled": true, "file": format!("/nonexistent/{id}"), "gpus": "0", "title": id, "vram_gib": gib})
}

fn clip_model(id: &str) -> Value {
    json!({"id": id, "kind": "video", "enabled": true, "file": format!("/nonexistent/{id}"), "gpus": "0", "title": id})
}

/// `tag`: the box's name; its registry; `dir`: a directory to come back to (a restart), else its own
fn start(tag: &str, entries: Vec<Value>, keep_dir: Option<(PathBuf, Arc<Mutex<Vec<Value>>>)>, max_rsvp: Option<&str>) -> Box_ {
    start_on(tag, entries, keep_dir, max_rsvp, 1)
}

fn start_on(tag: &str, entries: Vec<Value>, keep_dir: Option<(PathBuf, Arc<Mutex<Vec<Value>>>)>, max_rsvp: Option<&str>, ncards: usize) -> Box_ {
    let (dir, models) = keep_dir.unwrap_or_else(|| {
        let d = std::env::temp_dir().join(format!("nextsycl-backplane-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        (d, Arc::new(Mutex::new(entries)))
    });
    let (img, img2, aud, m3d, llm, video, door) = (free_port(), free_port(), free_port(), free_port(), free_port(), free_port(), free_port());
    let stop = Arc::new(AtomicBool::new(false));
    // (a script of this box's own: a box "restarted" in a test takes the old one's away, its door lives on in the process)
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        if e.file_name().to_string_lossy().starts_with("fake-") {
            let _ = std::fs::remove_file(e.path());
        }
    }
    let script = dir.join(format!("fake-{door}.sh"));
    std::fs::write(&script, format!(r#"#!/bin/sh
D="{d}"
echo "$*" >> "$D/exec.log"
kind=$1; cmd=$2; id=$3; port=; slot=0; gpu=0
while [ $# -gt 0 ]; do case "$1" in --port) port=$2;; --slot) slot=$2;; --gpu) gpu=$2;; esac; shift; done
case "$kind $cmd" in
  "video start") echo "video 0 video" > "$D/up-{video}";;
  "video stop") rm -f "$D/up-{video}";;
  "video mounts") if [ -e "$D/stale" ]; then echo stale; cat "$D/stale"; else echo ok; fi;;
  *" start") [ -e "$D/slow-$id" ] && sleep "$(cat "$D/slow-$id")"; echo "$id $gpu $kind" > "$D/up-$port"; echo "$port" > "$D/slot-$kind-$slot"; sleep 0.2;;
  *" stop") p=$(cat "$D/slot-$kind-$slot" 2>/dev/null); rm -f "$D/up-$p";;
esac
"#, d = dir.display())).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    // what a restart finds is what the last box's ports held: nothing on these
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        if e.file_name().to_string_lossy().starts_with("up-") {
            let _ = std::fs::remove_file(e.path());
        }
    }
    let names: Vec<String> = models.lock().unwrap().iter().filter(|m| m["kind"] == "video").filter_map(|m| m["id"].as_str().map(str::to_string)).collect();
    std::fs::write(dir.join("engines"), names.join(" ")).unwrap();
    for (p, v) in [(img, false), (img2, false), (aud, false), (m3d, false), (llm, false), (video, true)] {
        fake_port(dir.clone(), p, v, stop.clone());
    }
    // the chat server's control socket: answering nothing
    let sock = dir.join("nextsycl.sock");
    let _ = std::fs::remove_file(&sock);
    let ul = std::os::unix::net::UnixListener::bind(&sock).unwrap();
    std::thread::spawn(move || {
        for mut c in ul.incoming().flatten() {
            let mut b = [0u8; 2048];
            let _ = c.read(&mut b);
            let body = json!({"active": []}).to_string();
            let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len());
        }
    });
    let ports = Ports { llm, switch: 0, image: img, audio: aud, model3d: m3d, image2: img2, audio2: 0, model3d2: 0, video, chat_ui: 0 };
    let cfg = Box::new(Mem { dir: dir.clone(), models: models.clone(), max_rsvp: max_rsvp.map(str::to_string) });
    let addr = format!("127.0.0.1:{door}");
    let home = Home::new(Options { wfe: dir.join("wfe"), exe: script, ports, serve_host: "127.0.0.1".into(), door: addr.clone(), cfg, idle_minutes: 0 }).expect("the front door starts");
    fake_cards(dir.clone(), home.clone(), models.clone(), vec![img, img2, aud, m3d, llm, video], ncards, stop.clone());
    let (h, a) = (home.clone(), addr.clone());
    std::thread::spawn(move || {
        let _ = h.run(&a);
    });
    for _ in 0..100 {
        if TcpStream::connect(&addr).is_ok() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Box_ { dir, addr, home, models, video, image: img, stop }
}

impl Box_ {
    fn raw(&self, method: &str, path: &str, headers: &str, body: &Value) -> (u16, Value) {
        let mut s = TcpStream::connect(&self.addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
        let b = body.to_string();
        write!(s, "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nAuthorization: Bearer {TOKEN}\r\n{headers}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", self.addr, b.len()).unwrap();
        let mut raw = Vec::new();
        let _ = s.read_to_end(&mut raw);
        let text = String::from_utf8_lossy(&raw).into_owned();
        let st = text.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
        let body = text.split_once("\r\n\r\n").map_or("", |x| x.1);
        (st, serde_json::from_str(body).unwrap_or(Value::Null))
    }

    fn rpc(&self, method: &str, body: Value) -> Value {
        let (st, v) = self.raw("POST", &format!("/rpc/{method}"), "", &body);
        assert_eq!(st, 200, "{method}: /rpc is HTTP 200 whatever the outcome: {v}");
        v
    }

    fn ok(&self, method: &str, body: Value) -> Value {
        let v = self.rpc(method, body);
        assert_eq!(v["ok"], true, "{method} failed: {v}");
        v["result"].clone()
    }

    fn err(&self, method: &str, body: Value) -> Value {
        let v = self.rpc(method, body);
        assert_eq!(v["ok"], false, "{method} should have failed: {v}");
        v["error"].clone()
    }

    fn exec_log(&self) -> String {
        std::fs::read_to_string(self.dir.join("exec.log")).unwrap_or_default()
    }

    fn seen(&self) -> String {
        std::fs::read_to_string(self.dir.join("seen.log")).unwrap_or_default()
    }

    fn up(&self, id: &str) -> bool {
        std::fs::read_dir(&self.dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("up-"))
            .any(|e| std::fs::read_to_string(e.path()).unwrap_or_default().split_whitespace().next() == Some(id))
    }

    fn until(&self, what: &str, secs: u64, f: impl Fn(&Box_) -> bool) {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(secs) {
            if f(self) {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        panic!("{what}: not within {secs} s; exec log:\n{}", self.exec_log());
    }

    fn model_state(&self, id: &str) -> Value {
        self.ok("system.models", json!({}))["models"].as_array().unwrap().iter().find(|m| m["id"] == id).unwrap().clone()
    }

    fn make(&self, id: &str, extra: Value) -> Value {
        let mut b = json!({"model": id, "prompt": "a lighthouse", "size": "1024x1024", "steps": 4, "label": format!("{id}-{}", self.exec_log().len())});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        self.rpc("image.generate", b)
    }
}

/// A box whose history is there before its door starts: (key, rows) as the door's files hold them
fn seeded(tag: &str, entries: Vec<Value>, rows: &[(&str, &[Value])]) -> (PathBuf, Arc<Mutex<Vec<Value>>>) {
    let d = std::env::temp_dir().join(format!("nextsycl-backplane-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("history")).unwrap();
    for (i, (key, recs)) in rows.iter().enumerate() {
        let lines: String = recs.iter().map(|r| format!("{r}\n")).collect();
        std::fs::write(d.join(format!("history/seed{i}.jsonl")), format!("#key {key}\n{lines}")).unwrap();
    }
    (d, Arc::new(Mutex::new(entries)))
}

fn run_row(model: &str, shape: &str, run_s: f64, wait_s: f64) -> Value {
    json!({"method": "image.generate", "model": model, "shape": shape, "wait_s": wait_s, "run_s": run_s, "outcome": "ok"})
}

#[test]
fn only_idle_holders_neither_pinned_nor_held_go_for_room() {
    let b = start("evict", vec![image("a", 20.0), image("b", 20.0), image("c", 20.0)], None, None);
    // on demand: a loads for its first request; b's request stops idle a
    assert_eq!(b.make("a", json!({}))["ok"], true);
    assert!(b.up("a"));
    assert_eq!(b.make("b", json!({}))["ok"], true);
    assert!(b.up("b") && !b.up("a"), "the idle holder went: {}", b.exec_log());

    // a pin holds: no room for a, and the job says who and why
    assert_eq!(b.ok("system.pin", json!({"model": "b"})), json!({"model": "b", "pinned": true, "loading": true}));
    assert_eq!(b.model_state("b")["pinned"], true);
    let j = b.ok("image.generate", json!({"model": "a", "prompt": "x", "label": "after-pin", "wait": false}));
    assert_eq!(j["state"], "queued");
    b.until("the job says the pin", 20, |b| {
        let s = b.ok("image.status", json!({"label": "after-pin"}));
        s["waiting_for"].as_str().is_some_and(|w| w.contains("GPU 0") && w.contains("; pinned: b (unpin to free the room)"))
    });
    assert!(b.up("b") && !b.up("a"), "a pinned model is never stopped");
    // unpinned: the flag only, and the waiting job goes on, on the room b leaves
    assert_eq!(b.ok("system.unpin", json!({"model": "b"})), json!({"model": "b", "pinned": false}));
    assert_eq!(b.models.lock().unwrap().iter().find(|m| m["id"] == "b").unwrap()["pinned"], false);
    b.until("the job finishes once unpinned", 20, |b| b.ok("image.status", json!({"label": "after-pin"}))["state"] == "done");
    assert!(b.up("a") && !b.up("b"));

    // rsvp_s: what was granted is the answer, a shorter later one does not shorten the hold
    let r = b.make("c", json!({"rsvp_s": 500}));
    assert_eq!(r["result"]["rsvp_granted_s"].as_f64(), Some(500.0), "{r}");
    let r = b.make("c", json!({"rsvp_s": 10}));
    assert_eq!(r["result"]["rsvp_granted_s"].as_f64(), Some(10.0), "{r}");
    assert!(b.model_state("c")["held_s"].as_f64().unwrap() > 400.0);
    let r = b.make("c", json!({"rsvp_s": 0}));
    assert_eq!(r["result"]["rsvp_granted_s"].as_f64(), Some(0.0), "{r}");
    assert!(b.model_state("c")["held_s"].as_f64().unwrap() > 400.0, "0 does not undo an earlier hold");
    b.ok("image.generate", json!({"model": "a", "prompt": "x", "label": "after-rsvp", "wait": false}));
    b.until("the job says the hold", 20, |b| {
        b.ok("image.status", json!({"label": "after-rsvp"}))["waiting_for"].as_str().is_some_and(|w| w.contains("; held by rsvp_s: c (until its hold ends: c "))
    });
    assert!(b.up("c"));
    // a tool's unload takes it; the job goes on
    b.ok("system.unload", json!({"model": "c"}));
    b.until("the job finishes", 20, |b| b.ok("image.status", json!({"label": "after-rsvp"}))["state"] == "done");
}

#[test]
fn rsvp_zero_with_nothing_holding_lets_the_model_go_once_idle() {
    let b = start("release", vec![image("m", 8.0)], None, None);
    let r = b.make("m", json!({"rsvp_s": 0}));
    assert_eq!(r["result"]["rsvp_granted_s"].as_f64(), Some(0.0), "{r}");
    b.until("it goes without waiting out its idle time", 15, |b| !b.up("m"));
}

#[test]
fn a_busy_server_is_never_stopped_and_the_memory_rule_stands() {
    let b = start("busy", vec![image("big", 28.0), image("small", 3.0)], None, None);
    assert_eq!(b.make("big", json!({}))["ok"], true);
    std::fs::write(b.dir.join(format!("busy-{}", b.image)), "").unwrap();
    b.ok("image.generate", json!({"model": "small", "prompt": "x", "label": "beside", "wait": false}));
    // 4 GiB free, small needs 3 + 1.5: no room, and the busy holder stays
    b.until("the job waits", 20, |b| b.ok("image.status", json!({"label": "beside"}))["waiting_for"].as_str().is_some_and(|w| !w.is_empty() && w.contains("big")));
    std::thread::sleep(Duration::from_secs(4));
    assert!(b.up("big") && !b.up("small"), "running work is not stopped: {}", b.exec_log());
    std::fs::remove_file(b.dir.join(format!("busy-{}", b.image))).unwrap();
    b.until("the job goes when the holder idles", 30, |b| b.ok("image.status", json!({"label": "beside"}))["state"] == "done");
}

#[test]
fn a_pin_comes_back_after_a_restart_a_failed_load_stays_pinned_and_a_hold_survives() {
    let dir;
    let models;
    {
        let b = start("restart", vec![image("p", 8.0), image("h", 8.0), image("toobig", 40.0)], None, None);
        b.ok("system.pin", json!({"model": "p"}));
        b.until("the pinned model loads", 15, |b| b.up("p"));
        assert_eq!(b.make("h", json!({"rsvp_s": 900}))["ok"], true);
        assert_eq!(b.models.lock().unwrap().iter().find(|m| m["id"] == "p").unwrap()["pinned"], true, "in the registry");
        // no room for it: answered at once, and the pin stays set while the load fails in the background
        assert_eq!(b.ok("system.pin", json!({"model": "toobig"})), json!({"model": "toobig", "pinned": true, "loading": true}));
        std::thread::sleep(Duration::from_secs(4));
        assert!(!b.up("toobig") && b.up("p") && b.up("h"), "{}", b.exec_log());
        assert_eq!(b.model_state("toobig")["pinned"], true);
        dir = b.dir.clone();
        models = b.models.clone();
        b.stop.store(true, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(200));
        std::mem::forget(b);
    }
    let b = start("restart", vec![], Some((dir, models)), None);
    assert!(!b.up("p"), "a fresh box holds nothing");
    b.until("the pinned model loads again by itself", 20, |b| b.up("p"));
    assert_eq!(b.model_state("p")["pinned"], true);
    assert!(b.model_state("h")["held_s"].as_f64().unwrap() > 800.0, "the hold is in its file");
}

#[test]
fn a_known_wait_over_the_limit_is_declined_and_nothing_happens() {
    let shape = "image.generate|cold|w=1024,h=1024,steps=4";
    let seed = seeded("declined", vec![image("cold", 8.0), image("hot", 8.0)], &[
        (&format!("shape|{shape}"), &[run_row("cold", shape, 30.0, 500.0)]),
        ("model|cold", &[run_row("cold", shape, 30.0, 500.0)]),
    ]);
    let b = start("declined", vec![], Some(seed), None);
    // read-only: what it would be, and nothing moved
    let v = b.ok("system.eta", json!({"method": "image.generate", "params": {"size": "1024x1024", "steps": 4}, "model": "cold", "max_willing_to_wait_s": 60}));
    assert_eq!((v["eta"]["wait_s"].as_f64(), v["eta"]["run_s"].as_f64(), v["eta"]["total_s"].as_f64()), (Some(500.0), Some(30.0), Some(530.0)), "{v}");
    assert_eq!((v["eta"]["basis"].clone(), v["eta"]["samples"].clone(), v["would_accept"].clone()), (json!("shape"), json!(1), json!(false)), "{v}");
    assert_eq!(v["eta"]["spread"], json!([30.0, 30.0]), "{v}");
    assert_eq!(v["eta"]["shape"], shape);
    assert!(!b.exec_log().contains("start cold"));
    assert_eq!(b.ok("system.eta", json!({"method": "image.generate", "params": {"model": "cold"}}))["eta"]["basis"], "model", "another shape: the model's runs");
    let e = b.err("system.eta", json!({"method": "system.busy"}));
    assert_eq!(e["code"], "invalid_params");
    assert!(e["message"].as_str().unwrap().contains("a method that runs a model"));

    let e = b.make("cold", json!({"max_willing_to_wait_s": 60}));
    assert_eq!(e["ok"], false, "{e}");
    let e = &e["error"];
    assert_eq!((e["code"].clone(), e["retryable"].clone(), e["status"].clone(), e["max_willing_to_wait_s"].as_f64()), (json!("wait_too_long"), json!(true), json!(503), Some(60.0)), "{e}");
    assert_eq!(e["eta"]["wait_s"].as_f64(), Some(500.0));
    assert!(e.get("waited_s").is_none());
    assert!(!b.exec_log().contains("start cold"), "nothing started");
    assert_eq!(b.ok("image.jobs", json!({}))["queued"], json!([]), "nothing queued");

    // a loaded model with a free server always starts, with or without history
    assert_eq!(b.make("hot", json!({}))["ok"], true);
    let v = b.ok("system.eta", json!({"method": "image.generate", "params": {"model": "hot"}, "max_willing_to_wait_s": 0}));
    assert_eq!((v["eta"]["wait_s"].as_f64(), v["would_accept"].clone()), (Some(0.0), json!(true)), "{v}");
    let v = b.make("hot", json!({"max_willing_to_wait_s": 0}));
    assert_eq!(v["ok"], true, "{v}");
}

#[test]
fn an_unknown_wait_goes_ahead_and_is_withdrawn_at_the_limit() {
    let b = start("withdrawn", vec![image("holder", 28.0), image("fresh", 28.0), image("fresh2", 28.0)], None, None);
    b.ok("system.pin", json!({"model": "holder"}));
    b.until("the pinned model loads", 15, |b| b.up("holder"));
    let v = b.ok("system.eta", json!({"method": "image.generate", "params": {"model": "fresh"}, "max_willing_to_wait_s": 2}));
    assert_eq!((v["eta"]["wait_s"].clone(), v["eta"]["basis"].clone(), v["would_accept"].clone()), (Value::Null, json!("none"), json!(true)), "no history: unknown, accepted: {v}");
    // the first runs and waits for room; it is withdrawn from there
    let e = b.err("image.generate", json!({"model": "fresh", "prompt": "x", "label": "w1", "max_willing_to_wait_s": 2}));
    assert_eq!(e["code"], "wait_too_long", "{e}");
    assert!(e["waited_s"].as_f64().unwrap() >= 2.0, "{e}");
    assert_eq!(e["max_willing_to_wait_s"].as_f64(), Some(2.0));
    assert!(!b.up("fresh") && b.up("holder"));
    assert_eq!(b.ok("image.status", json!({"label": "w1"}))["error"]["code"], "wait_too_long", "the job's own record says so too");
    // one waiting behind others in the queue is withdrawn there (a kind runs as many at once as it has servers)
    b.ok("image.generate", json!({"model": "fresh", "prompt": "x", "label": "w2", "wait": false}));
    b.ok("image.generate", json!({"model": "fresh", "prompt": "x", "label": "w2b", "wait": false}));
    b.ok("image.generate", json!({"model": "fresh2", "prompt": "x", "label": "w3", "wait": false, "max_willing_to_wait_s": 1}));
    b.until("the queued job is withdrawn", 15, |b| b.ok("image.status", json!({"label": "w3"}))["error"]["code"] == "wait_too_long");
    assert_eq!(b.ok("image.status", json!({"label": "w3"}))["state"], "failed");
    // queued and running jobs carry an eta
    let s = b.ok("image.status", json!({"label": "w2"}));
    assert_eq!(s["eta"]["basis"], "none", "{s}");
    assert!(s.get("eta_remaining_s").is_some(), "{s}");
    b.ok("image.cancel", json!({"label": "w2"}));
    b.ok("image.cancel", json!({"label": "w2b"}));
}

#[test]
fn history_answers_after_a_run_and_a_bad_value_is_refused() {
    let b = start("history", vec![image("m", 8.0)], None, None);
    assert_eq!(b.make("m", json!({}))["ok"], true);
    assert_eq!(b.make("m", json!({}))["ok"], true);
    let v = b.ok("system.eta", json!({"method": "image.generate", "params": {"model": "m", "size": "1024x1024", "steps": 4}}));
    assert_eq!((v["eta"]["samples"].clone(), v["eta"]["basis"].clone(), v["eta"]["wait_s"].as_f64()), (json!(2), json!("shape"), Some(0.0)), "{v}");
    assert_eq!(v.as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(), vec!["eta", "max_willing_to_wait_s", "method", "would_accept"]);
    b.until("the history in its files", 5, |b| std::fs::read_dir(b.dir.join("history")).is_ok_and(|d| d.count() >= 2));
    let e = b.err("image.generate", json!({"model": "m", "prompt": "x", "rsvp_s": -5}));
    assert_eq!((e["code"].clone(), e["message"].clone()), (json!("invalid_params"), json!("rsvp_s: seconds, 0 or more")));
    assert_eq!(b.err("image.generate", json!({"model": "m", "prompt": "x", "max_willing_to_wait_s": "soon"}))["status"], 400);
    let f = b.ok("system.version", json!({}));
    for name in ["system.pin", "system.eta", "rsvp_s", "max_willing_to_wait_s", "errors.wait_too_long"] {
        assert!(f["features"].as_array().unwrap().iter().any(|x| x == name), "{name}");
    }
    assert!(f["methods"].as_array().unwrap().iter().any(|x| x == "system.unpin"));
}

#[test]
fn rsvp_is_clamped_by_the_setting() {
    let b = start("clamp", vec![image("m", 8.0)], None, Some("60"));
    let r = b.make("m", json!({"rsvp_s": 86400}));
    assert_eq!(r["result"]["rsvp_granted_s"].as_f64(), Some(60.0), "{r}");
}

#[test]
fn a_video_call_brings_the_daemon_up_and_a_clip_has_its_eta_hot_or_not() {
    let b = start("video", vec![clip_model("clips")], None, None);
    let up = b.dir.join(format!("up-{}", b.video));
    // the door starts the daemon by itself; stopped later, any video call brings it back
    b.until("the daemon up", 15, |_| up.exists());
    std::fs::remove_file(&up).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(b.rpc("video.status", json!({}))["ok"], true);
    assert!(up.exists(), "the call started it: {}", b.exec_log());

    // the studio's records are the history: no worker up, a clip ahead, yet the wait is known
    std::fs::write(b.dir.join("clips.json"), json!([{"total": 100.0, "file": "a.mp4", "seconds": 5, "steps": 8, "canvas": "768x576", "mtime": 1, "engine": "INT8"}]).to_string()).unwrap();
    let q = json!({"model": "clips", "width": 768, "height": 576, "seconds": 5, "steps": 8});
    b.until("the clips read in", 40, |b| b.ok("system.eta", json!({"method": "video.generate", "params": q}))["eta"]["samples"] == 1);
    std::fs::write(b.dir.join("studio.json"), json!({"idle": false, "eta": 1000, "job": {"label": "other"}, "queue_items": [], "waiting_for": null}).to_string()).unwrap();
    let v = b.ok("system.eta", json!({"method": "video.generate", "params": q}));
    assert_eq!((v["eta"]["wait_s"].as_f64(), v["eta"]["run_s"].as_f64(), v["eta"]["basis"].clone()), (Some(1000.0), Some(100.0), json!("shape")), "{v}");

    // over a limit it is declined without reaching the studio
    let e = b.err("video.generate", json!({"prompt": "x", "max_willing_to_wait_s": 10}));
    assert_eq!((e["code"].clone(), e["eta"]["wait_s"].as_f64()), (json!("wait_too_long"), Some(1000.0)), "{e}");
    assert!(!b.seen().contains("/internal_api/studio/generate"));
    let s = b.ok("video.status", json!({}));
    assert_eq!((s["eta"].clone(), s["eta_remaining_s"].clone()), (json!(1000), json!(1000)), "its number stays, what every job has is added: {s}");

    // a clip's reservation: said on the answer, held when the clip is over
    std::fs::write(b.dir.join("studio.json"), json!({"idle": true, "queue_items": []}).to_string()).unwrap();
    let r = b.ok("video.generate", json!({"prompt": "x", "rsvp_s": 300}));
    assert_eq!(r["rsvp_granted_s"].as_f64(), Some(300.0), "{r}");
    assert!(b.seen().lines().filter(|l| l.contains("/internal_api/studio/generate")).all(|l| !l.contains("rsvp_s") && !l.contains("max_willing")), "the door's fields stay here");
    b.until("the hold starts as the clip ends", 10, |b| b.model_state("clips")["held_s"].as_f64().unwrap_or(0.0) > 0.0);

    // a hold or pin asks the daemon to keep its workers; a pin loads no weights by itself
    b.until("the workers told to stay", 15, |b| b.seen().lines().any(|l| l.contains("/internal_api/engine/keep") && l.contains("\"seconds\":60")));
    assert_eq!(b.ok("system.pin", json!({"model": "clips"})), json!({"model": "clips", "pinned": true, "loading": true}));
    assert!(!b.seen().contains("/internal_api/engine/jobs"), "{}", b.seen());
}

#[test]
fn a_daemon_that_does_not_mount_its_models_folders_is_made_again_when_idle() {
    let b = start("mounts", vec![clip_model("clips")], None, None);
    let up = b.dir.join(format!("up-{}", b.video));
    b.until("the daemon up", 15, |_| up.exists());
    let reg = b.dir.join("models.json");
    let touch = |secs: u64| {
        std::fs::write(&reg, "{}").unwrap();
        std::fs::File::options().write(true).open(&reg).unwrap().set_modified(std::time::UNIX_EPOCH + Duration::from_secs(secs)).unwrap();
    };
    let stops = |b: &Box_| b.exec_log().lines().filter(|l| l.starts_with("video stop")).count();
    // the registry names a folder the container does not mount, the studio is busy: asked, nothing stopped
    std::fs::write(b.dir.join("stale"), "/new/te-standin\n").unwrap();
    std::fs::write(b.dir.join("studio.json"), json!({"idle": false, "queue_items": []}).to_string()).unwrap();
    touch(1_000);
    assert_eq!(b.rpc("video.status", json!({}))["ok"], true);
    assert!(b.exec_log().contains("video mounts"), "{}", b.exec_log());
    assert_eq!(stops(&b), 0, "not while a clip renders: {}", b.exec_log());
    // idle: the next call makes it again (stopped, started with its engines)
    std::fs::write(b.dir.join("studio.json"), json!({"idle": true, "queue_items": []}).to_string()).unwrap();
    assert_eq!(b.rpc("video.status", json!({}))["ok"], true);
    assert_eq!(stops(&b), 1, "{}", b.exec_log());
    let log = b.exec_log();
    let (stop_at, start_at) = (log.rfind("video stop").unwrap(), log.rfind("video start").unwrap());
    assert!(start_at > stop_at && up.exists(), "started again after the stop: {log}");
    // the same registry again: not asked again; a changed one that mounts everything: asked, nothing stopped
    let asked = |b: &Box_| b.exec_log().lines().filter(|l| l.starts_with("video mounts")).count();
    let n = asked(&b);
    assert_eq!(b.rpc("video.status", json!({}))["ok"], true);
    assert_eq!(asked(&b), n, "the registry has not changed");
    std::fs::remove_file(b.dir.join("stale")).unwrap();
    touch(2_000);
    assert_eq!(b.rpc("video.status", json!({}))["ok"], true);
    assert_eq!((asked(&b), stops(&b)), (n + 1, 1), "{}", b.exec_log());
}

#[test]
fn a_card_is_blocked_for_clips_only_by_a_pin_or_hold_that_leaves_no_room() {
    let mut clips = clip_model("clips");
    clips["gpus"] = json!("0,1");
    let b = start_on("blocked", vec![clips, image("p", 20.0), image("small", 1.0)], None, None, 2);
    let blocked = |b: &Box_| json!({"blocked": b.raw("GET", "/internal_api/video/blocked", "", &json!({})).1["blocked"]});
    assert_eq!(blocked(&b), json!({"blocked": []}), "nothing held");
    // idle and in the way: it would go, so the card is not blocked
    assert_eq!(b.make("p", json!({}))["ok"], true);
    assert_eq!(blocked(&b), json!({"blocked": []}));
    b.ok("system.pin", json!({"model": "p"}));
    assert_eq!(blocked(&b), json!({"blocked": [0]}), "GPU 0 pinned, GPU 1 free");
    b.ok("system.unpin", json!({"model": "p"}));
    assert_eq!(b.make("p", json!({"rsvp_s": 600}))["ok"], true);
    assert_eq!(blocked(&b), json!({"blocked": [0]}), "held likewise");
}

#[test]
fn a_clip_naming_no_engine_is_the_daemons_default_in_its_eta_and_its_answer() {
    // (the Ref2VA engine first in the registry, as on the box; it has the slow runs, the default the quick)
    let h3 = "video.generate|minimax-h3|w=768,h=576,frames=120,steps=8";
    let row = |model: &str, shape: &str, run: f64| json!({"method": "video.generate", "model": model, "shape": shape, "wait_s": 0.0, "run_s": run, "outcome": "ok"});
    let seed = seeded("default-engine", vec![clip_model("minimax-h3-ref2va"), clip_model("minimax-h3")], &[
        (&format!("shape|{h3}"), &[row("minimax-h3", h3, 35.0)]),
        ("model|minimax-h3", &[row("minimax-h3", h3, 35.0)]),
        ("model|minimax-h3-ref2va", &[row("minimax-h3-ref2va", "video.generate|minimax-h3-ref2va", 371.0)]),
    ]);
    let b = start("default-engine", vec![], Some(seed), None);
    b.until("the daemon up", 15, |b| b.dir.join(format!("up-{}", b.video)).exists());
    let q = json!({"width": 768, "height": 576, "seconds": 5, "steps": 8});
    let v = b.ok("system.eta", json!({"method": "video.generate", "params": q}));
    assert_eq!((v["eta"]["shape"].as_str(), v["eta"]["run_s"].as_f64(), v["eta"]["basis"].as_str()), (Some(h3), Some(35.0), Some("shape")), "{v}");
    let mut body = q.clone();
    body["prompt"] = json!("x");
    let r = b.ok("video.generate", body);
    assert_eq!((r["eta"]["shape"].as_str(), r["eta"]["run_s"].as_f64()), (Some(h3), Some(35.0)), "{r}");
}

#[test]
fn a_free_card_means_no_wait_and_a_full_box_the_running_clips() {
    let b = start("video-free", vec![clip_model("clips")], None, None);
    b.until("the daemon up", 15, |b| b.dir.join(format!("up-{}", b.video)).exists());
    std::fs::write(b.dir.join("clips.json"), json!([{"total": 100.0, "file": "a.mp4", "seconds": 5, "steps": 8, "canvas": "768x576", "mtime": 1, "engine": "INT8"}]).to_string()).unwrap();
    let q = json!({"model": "clips", "width": 768, "height": 576, "seconds": 5, "steps": 8});
    b.until("the clips read in", 40, |b| b.ok("system.eta", json!({"method": "video.generate", "params": q}))["eta"]["samples"] == 1);
    let clip = json!({"label": "A", "name": "h3_a", "eta": 1000, "elapsed": 5, "stage": "sampling 2/8", "pct": 30, "gpu": 0, "energy_wh": 1.0, "waiting_for": null, "job": {"label": "A"}});
    let status = |free: u64| json!({"idle": false, "eta": 1000, "job": {"label": "A"}, "stage": "sampling 2/8", "gpu": 0, "queue_items": [], "waiting_for": null, "running_clips": [clip], "slots_free": free, "accepts": free > 0});

    // one clip on the first card, the second free: no running clip's time on it, a limit passes, the box says so
    std::fs::write(b.dir.join("studio.json"), status(1).to_string()).unwrap();
    let v = b.ok("system.eta", json!({"method": "video.generate", "params": q, "max_willing_to_wait_s": 10}));
    assert_eq!((v["eta"]["wait_s"].as_f64(), v["would_accept"].clone()), (Some(0.0), json!(true)), "{v}");
    let r = b.ok("video.generate", json!({"prompt": "x", "max_willing_to_wait_s": 10}));
    assert_eq!(r["queued"], false, "{r}");
    let busy = b.ok("system.busy", json!({}))["video"].clone();
    assert_eq!((busy["slots"].clone(), busy["accepts"].clone(), busy["label"].clone(), busy["clips"][0]["gpu"].clone()), (json!(2), json!(true), json!("A"), json!(0)), "{busy}");

    // both cards taken: the earliest card's time, and it says none can start
    let mut two = status(0);
    two["running_clips"] = json!([clip, {"label": "B", "name": "h3_b", "eta": 400, "stage": "sampling 1/8", "gpu": 1, "job": {"label": "B"}}]);
    std::fs::write(b.dir.join("studio.json"), two.to_string()).unwrap();
    let v = b.ok("system.eta", json!({"method": "video.generate", "params": q}));
    assert_eq!(v["eta"]["wait_s"].as_f64(), Some(400.0), "the first to end frees a card: {v}");
    let busy = b.ok("system.busy", json!({}))["video"].clone();
    assert_eq!((busy["slots"].clone(), busy["accepts"].clone()), (json!(2), json!(false)), "{busy}");
    assert!(b.ok("system.busy", json!({}))["reasons"].as_array().unwrap().len() >= 2);
    // the status after a clip took the last card reads full, and that clip started: it waited for nothing
    let r = b.ok("video.generate", json!({"prompt": "x"}));
    assert_eq!((r["queued"].clone(), r["eta"]["wait_s"].as_f64()), (json!(false), Some(0.0)), "{r}");

    // host memory left no card for a further clip: one possible
    std::fs::write(b.dir.join("studio.json"), { let mut s = status(0); s["slots_why"] = json!("host memory"); s }.to_string()).unwrap();
    let busy = b.ok("system.busy", json!({}))["video"].clone();
    assert_eq!((busy["slots"].clone(), busy["accepts"].clone(), busy["slots_why"].clone()), (json!(1), json!(false), json!("host memory")), "{busy}");

    // a clip that carries on from a running one waits for that one, a card free or not
    std::fs::write(b.dir.join("studio.json"), status(1).to_string()).unwrap();
    std::fs::write(b.dir.join("admission.json"), json!({"reentered": false, "gate": "series", "on": ["A"]}).to_string()).unwrap();
    let v = b.ok("system.eta", json!({"method": "video.generate", "params": q}));
    assert_eq!(v["eta"]["wait_s"].as_f64(), Some(1000.0), "{v}");
}

#[test]
fn a_re_submit_of_a_clip_already_there_beats_the_limit() {
    let b = start("video-again", vec![clip_model("clips")], None, None);
    b.until("the daemon up", 15, |b| b.dir.join(format!("up-{}", b.video)).exists());
    std::fs::write(b.dir.join("clips.json"), json!([{"total": 100.0, "file": "a.mp4", "seconds": 5, "steps": 8, "canvas": "768x576", "mtime": 1, "engine": "INT8"}]).to_string()).unwrap();
    let q = json!({"model": "clips", "width": 768, "height": 576, "seconds": 5, "steps": 8});
    b.until("the clips read in", 40, |b| b.ok("system.eta", json!({"method": "video.generate", "params": q}))["eta"]["samples"] == 1);
    std::fs::write(b.dir.join("studio.json"), json!({"idle": false, "eta": 391, "job": {"label": "the first"}, "queue_items": [], "waiting_for": null}).to_string()).unwrap();
    let again = json!({"prompt": "x", "reentrant_id": "run#7", "max_willing_to_wait_s": 10});

    // not a clip it has: the limit declines it (the live failure's answer), the studio never sees it
    let e = b.err("video.generate", again.clone());
    assert_eq!(e["code"], "wait_too_long", "{e}");
    assert!(!b.seen().contains("/internal_api/studio/generate"));
    let v = b.ok("system.eta", json!({"method": "video.generate", "params": {"reentrant_id": "run#7"}, "max_willing_to_wait_s": 10}));
    assert_eq!(v["would_accept"], false, "{v}");

    // a clip it has: that clip, with no limit left on it
    std::fs::write(b.dir.join("admission.json"), json!({"reentered": true, "state": "running", "job": {"label": "the first"}}).to_string()).unwrap();
    let v = b.ok("system.eta", json!({"method": "video.generate", "params": {"reentrant_id": "run#7"}, "max_willing_to_wait_s": 10}));
    assert_eq!((v["would_accept"].clone(), v["reentered"].clone(), v["eta"]["wait_s"].as_f64()), (json!(true), json!(true), Some(0.0)), "{v}");
    let r = b.ok("video.generate", again.clone());
    assert_eq!((r["reentered"].clone(), r["job"]["label"].clone(), r["eta"]["wait_s"].as_f64()), (json!(true), json!("the first"), Some(0.0)), "{r}");
    assert!(b.seen().contains("/internal_api/studio/generate"));
    // and nothing withdraws it at the limit afterwards
    std::thread::sleep(Duration::from_millis(1500));
    assert!(!b.seen().contains("/internal_api/studio/cancel") && !b.seen().contains("/internal_api/studio/queue.remove"), "{}", b.seen());
}

#[test]
fn the_door_tells_the_studio_its_host_figure() {
    let b = start("video-host", vec![clip_model("clips")], None, None);
    let v = b.raw("GET", "/internal_api/video/blocked", "", &json!({})).1;
    assert!(v["blocked"].is_array() && v["host_free_mb"].as_u64().is_some_and(|m| m > 0), "{v}");
    // and each card's free memory, for the daemon's choice of a card
    assert!(v["cards"].as_array().is_some_and(|c| c.iter().all(|c| c["gpu"].is_u64() && c["free_mb"].is_u64())), "{v}");
}

#[test]
fn a_clip_with_no_history_that_queued_past_its_limit_is_taken_out() {
    let b = start("video2", vec![clip_model("clips")], None, None);
    b.until("the daemon up", 15, |b| b.dir.join(format!("up-{}", b.video)).exists());
    std::fs::write(b.dir.join("studio.json"), json!({"idle": true, "queue_items": [{"label": "late", "held": false}]}).to_string()).unwrap();
    let r = b.ok("video.generate", json!({"prompt": "x", "label": "late", "queue": true, "max_willing_to_wait_s": 1}));
    assert!(r["eta"]["wait_s"].is_null(), "{r}");
    b.until("the clip is withdrawn", 15, |b| b.seen().contains("/internal_api/studio/queue.remove") && b.rpc("video.status", json!({"label": "late"}))["ok"] == false);
    let e = b.err("video.status", json!({"label": "late"}));
    assert_eq!(e["code"], "wait_too_long", "{e}");
    assert!(e["waited_s"].as_f64().unwrap() >= 1.0);
}

#[test]
fn a_keep_yields_to_chat_and_stays_from_other_work_and_a_reservation_yields_to_nothing() {
    let b = start("chat", vec![chat("a", 10.0), chat("b", 10.0), image("pic", 28.0)], None, None);
    let msg = json!([{"role": "user", "content": "hi"}]);
    // X-Keep-Up-S through /v1: seen in /chat/held; held_s is rsvp_s's alone
    let (st, _) = b.raw("POST", "/v1/chat/completions", "X-Keep-Up-S: 300\r\n", &json!({"model": "a", "messages": msg}));
    assert_eq!(st, 200);
    assert!(b.up("a"));
    assert_eq!(b.model_state("a")["held_s"].as_f64(), Some(0.0));
    let (st, v) = b.raw("GET", "/internal_api/chat/held", "", &json!({}));
    assert_eq!((st, v), (200, json!({"held": true, "model": "a"})));
    // a kept chat model is not stopped for a picture ...
    b.ok("image.generate", json!({"model": "pic", "prompt": "x", "label": "pic1", "wait": false}));
    b.until("the job waits", 20, |b| b.ok("image.status", json!({"label": "pic1"}))["waiting_for"].as_str().is_some_and(|w| w.contains("a 10.0 GiB")));
    assert!(b.up("a"));
    b.ok("image.cancel", json!({"label": "pic1"}));
    // ... yet another chat model may take its place, as Open WebUI's picker always could
    assert_eq!(b.ok("llm.chat", json!({"model": "b", "messages": msg, "rsvp_s": 400}))["rsvp_granted_s"].as_f64(), Some(400.0));
    assert!(b.up("b") && !b.up("a"), "{}", b.exec_log());
    assert!(b.model_state("b")["held_s"].as_f64().unwrap() > 300.0);
    // a reservation does not give way
    let e = b.err("llm.chat", json!({"model": "a", "messages": msg}));
    assert_eq!((e["code"].clone(), e["retryable"].clone(), e["status"].clone()), (json!("no_room"), json!(true), json!(503)), "{e}");
    let m = e["message"].as_str().unwrap();
    assert!(m.starts_with("the chat server holds one model at a time and held by rsvp_s: b (") && m.ends_with("a loads once it is released"), "{e}");
    // /v1's refusal is the HTTP status
    let (st, v) = b.raw("POST", "/v1/chat/completions", "", &json!({"model": "a", "messages": msg}));
    assert_eq!(st, 503, "{v}");
    // a pin neither
    b.ok("system.pin", json!({"model": "b"}));
    let e = b.err("llm.chat", json!({"model": "a", "messages": msg}));
    assert!(e["message"].as_str().unwrap().contains("pinned: b (unpin to free the room)"), "{e}");
    let (_, v) = b.raw("GET", "/internal_api/chat/held", "", &json!({}));
    assert_eq!(v, json!({"held": true, "model": "b"}), "the video daemon's --door check");
}

#[test]
fn a_pinned_or_held_server_is_told_to_stay_and_a_plain_one_is_not() {
    let b = start("stay", vec![image("p", 8.0), image("plain", 8.0)], None, None);
    assert_eq!(b.make("plain", json!({}))["ok"], true);
    b.ok("system.pin", json!({"model": "p"}));
    b.until("the pinned model loads", 15, |b| b.up("p"));
    let touches = |b: &Box_| b.seen().lines().filter(|l| l.contains("GET / ")).count();
    b.until("the pinned model's server told to stay", 15, |b| touches(b) >= 1);
    let log = b.exec_log();
    assert!(log.lines().any(|l| l.contains("start p ") && !l.contains("--idle-exit")) || !log.contains("--idle-exit"), "{log}");
    b.ok("system.unpin", json!({"model": "p"}));
    std::thread::sleep(Duration::from_secs(11));
    let before = touches(&b);
    std::thread::sleep(Duration::from_secs(11));
    assert_eq!(touches(&b), before, "an unpinned model idles out as any other");
}

#[test]
fn maintenance_refuses_a_pin_and_reloads_none() {
    let b = start("maint", vec![image("p", 8.0)], None, None);
    b.ok("system.pin", json!({"model": "p"}));
    b.until("the pinned model loads", 15, |b| b.up("p"));
    b.ok("system.maintenance", json!({"on": true, "message": "kernel work", "unload": true}));
    b.until("maintenance's unload takes a pinned model too", 10, |b| !b.up("p"));
    assert_eq!(b.err("system.pin", json!({"model": "p"}))["code"], "maintenance");
    assert_eq!(b.err("image.generate", json!({"model": "p", "prompt": "x"}))["code"], "maintenance");
    assert!(b.rpc("system.eta", json!({"method": "image.generate", "params": {"model": "p"}}))["ok"] == true, "a question is no work");
    std::thread::sleep(Duration::from_secs(8));
    assert!(!b.up("p"), "not reloaded while the box is set aside");
    b.ok("system.maintenance", json!({"on": false}));
    b.until("reloaded when the mode ends", 70, |b| b.up("p"));
    let _ = &b.home;
}

fn with_block(mut m: Value, k: &str, v: Value) -> Value {
    m[k] = v;
    m
}

#[test]
fn system_busy_says_each_enabled_models_engine_row() {
    let excl = with_block(image("alone", 1.0), "coexistence", json!({"mode": "exclusive", "exclusive_reason": "fills the card"}));
    let mut off = image("off", 1.0);
    off["enabled"] = json!(false);
    let b = start("engines", vec![image("plain", 1.0), excl, off], None, None);
    assert_eq!(b.make("plain", json!({}))["ok"], true);
    let e = b.ok("system.busy", json!({}))["engines"].clone();
    let row = |id: &str| e.as_array().unwrap().iter().find(|r| r["id"] == id).cloned();
    assert!(row("off").is_none(), "{e}");
    // every count is the backplane's (one card here), none a card's
    assert_eq!(row("plain").unwrap(), json!({"id": "plain", "kind": "image", "copies_now": 1, "max_copies": 1, "recommended_copies": 1, "at_once": 1, "mode": "shared", "status": "unmeasured"}));
    assert_eq!(row("alone").unwrap()["mode"], "exclusive");
    assert_eq!(row("alone").unwrap()["copies_now"], 0);
    let st = b.model_state("plain");
    assert_eq!((st["concurrency"]["status"].as_str(), st["coexistence"]["mode"].as_str()), (Some("unmeasured"), Some("shared")));
}

#[test]
fn an_exclusive_model_clears_idle_residents_and_nothing_starts_beside_it() {
    let excl = with_block(image("alone", 1.0), "coexistence", json!({"mode": "exclusive", "exclusive_reason": "fills the card"}));
    let b = start("exclusive", vec![image("a", 1.0), excl, image("c", 1.0)], None, None);
    assert_eq!(b.make("a", json!({}))["ok"], true);
    // the memory would fit: it goes anyway
    assert_eq!(b.make("alone", json!({}))["ok"], true);
    assert!(!b.up("a") && b.up("alone"), "{}", b.exec_log());
    // pinned, it cannot go, so nothing joins it: the answer names it (past the limit the error is the limit's)
    b.ok("system.pin", json!({"model": "alone"}));
    let e = b.make("c", json!({"max_willing_to_wait_s": 2, "wait": true}));
    assert_eq!(e["ok"], false, "{e}");
    assert!(!b.up("c"), "{}", b.exec_log());
}

#[test]
fn nothing_starts_beside_an_exclusive_model_still_loading_in_another_kind() {
    let mut alone = with_block(image("alone", 1.0), "coexistence", json!({"mode": "exclusive", "exclusive_reason": "fills the card"}));
    alone["kind"] = json!("audio");
    let b = start("exclusive-loading", vec![alone, image("c", 1.0)], None, None);
    std::fs::write(b.dir.join("slow-alone"), "4").unwrap();
    b.ok("system.load", json!({"model": "alone"}));
    b.until("its start", 5, |b| b.exec_log().contains("audio start alone"));
    // it holds no memory yet and answers nothing: the cards show nothing there
    assert!(!b.up("alone"));
    let e = b.make("c", json!({"max_willing_to_wait_s": 1}));
    assert_eq!(e["ok"], false, "{e}");
    assert!(!b.exec_log().contains("image start c"), "{}", b.exec_log());
    assert_eq!(b.model_state("alone")["state"], "loading");
}

#[test]
fn a_model_loads_on_the_first_of_its_cards_with_room_not_the_emptiest() {
    let mut two = image("two", 1.0);
    two["gpus"] = json!("0,1");
    let b = start_on("first-listed", vec![image("a", 1.0), two], None, None, 2);
    assert_eq!(b.make("a", json!({}))["ok"], true);
    assert_eq!(b.make("two", json!({}))["ok"], true);
    assert!(b.exec_log().contains("image start two --gpu 0"), "{}", b.exec_log());
}
