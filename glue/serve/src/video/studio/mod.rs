//! The studio: the web front end's own API - the clip queue, projects and scenes, the finished clips and films,
//! the summary, and the language-model switch - on top of the engine daemon (`sycl-h3 serve` runs it on the host;
//! it talks to the daemon over its Unix socket). It replaces the legacy Python server the front end was written for
//! and answers its routes the same way (docs/LEGACY-API.md), so the front end, scene files and queue tools work as
//! they did; the clips themselves are made by the engine (`generate` jobs) instead of a PyTorch container.
//!
//! Clips run one per usable card (slots.rs): `State.running` holds them, each with its own engine job, progress and record.
//!
//! State: the queue and holds (`queue.json`, `paused.json`) and the running clips (`jobs.json`) in the studio's own
//! directory; each finished clip's record (`<clip>.json`) beside its mp4 in the clips directory.

pub mod control;
pub mod http;
pub mod library;
pub mod llm;
pub mod queue;
pub mod runner;
pub mod slots;
pub mod speech;

use std::io::{Read, Seek, SeekFrom, Write};
use std::net::TcpListener;

use crate::http::Conn;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use self::http::Target;
use serde_json::{json, Value};

use queue::{num, project_of, s, Queue};

pub const TYPES_TS: &str = include_str!("types.ts");

pub fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Python's round(): halves to the even neighbour (the legacy numbers depend on it).
pub fn pyround(x: f64) -> f64 {
    let f = x.floor();
    if (x - f - 0.5).abs() < 1e-12 {
        if f % 2.0 == 0.0 { f } else { f + 1.0 }
    } else {
        x.round()
    }
}

/// A clip name from the local time: h3_YYYYmmdd_HHMMSS (unique: waits out a second already taken).
pub fn stamp() -> String {
    loop {
        let n = std::process::Command::new("date").arg("+h3_%Y%m%d_%H%M%S").output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
        let mut last = LAST_STAMP.lock().unwrap();
        if !n.is_empty() && *last != n {
            *last = n.clone();
            return n;
        }
        drop(last);
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
}
static LAST_STAMP: Mutex<String> = Mutex::new(String::new());

pub fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("part");
    std::fs::write(&tmp, data)?;
    std::fs::rename(tmp, path)
}

/// An RPC error: a code, a message, an HTTP status.
#[derive(Debug)]
pub struct RpcError {
    pub code: &'static str,
    pub message: String,
    pub http: u16,
}

impl RpcError {
    pub fn param(m: &str) -> RpcError {
        RpcError { code: "invalid_param", message: m.into(), http: 400 }
    }
    pub fn not_found(m: &str) -> RpcError {
        RpcError { code: "not_found", message: m.into(), http: 404 }
    }
    fn new(code: &'static str, m: &str, http: u16) -> RpcError {
        RpcError { code, message: m.into(), http }
    }
}

pub struct Job {
    /// the job record (the item, the resolved anchors, the name, the start time ...)
    pub rec: Value,
    pub engine_id: u64,
    pub energy0: Option<f64>,
    pub saved: bool,
    /// (log lines seen, when the count last changed): the stall watchdog
    pub stall: (usize, f64),
    pub finished: bool,
    /// the engine's last answer about the job
    pub last: Value,
    /// the queue item it came from, to run again once if it fails (None: cancelled, or found again after a restart)
    pub item: Option<Value>,
    /// the scheduler has looked at how it ended
    pub settled: bool,
    /// what status last said of it
    pub view: Value,
    /// it failed and goes round once more: its dependents wait for that try
    pub retrying: bool,
}

/// How many ended clips are kept to answer for (`video.status {label}`, `ended_clips`)
pub const MAX_ENDED: usize = 16;

/// Where (under --dir) a failed or cancelled clip's record goes: `<name>.json`, what video.jobs.get answers for it
pub const FAILED_DIR: &str = "failed";

#[derive(Default)]
pub struct State {
    pub q: Queue,
    /// the clips being made, oldest first
    pub running: Vec<Job>,
    /// the latest that ended, oldest first
    pub ended: Vec<Job>,
    pub last_file: Option<String>,
    pub fails: u32,
}

#[derive(Default)]
pub struct Cache {
    sidecars: Option<(f64, Vec<(String, Value)>)>,
    gpu: Option<(f64, Value)>,
}

pub struct Studio {
    /// the clips directory on this machine, and what the engine calls it
    pub out: PathBuf,
    pub out_in: String,
    /// the studio's state files
    pub dir: PathBuf,
    pub socket: PathBuf,
    pub ui: PathBuf,
    pub templates: Option<PathBuf>,
    pub gpustat: PathBuf,
    pub stall_s: u64,
    pub st: Mutex<State>,
    pub cache: Mutex<Cache>,
    pub llm: &'static llm::Llm,
    /// the films being joined and joined since the start (`/api/join`), newest last
    pub joins: Arc<Mutex<Vec<Value>>>,
    /// where host memory is read when the door has not said (slots.rs)
    pub meminfo: PathBuf,
    /// the front door's last word (`GET /internal_api/video/blocked`): which cards a pin or hold has, host memory. Refreshed by its own
    /// thread, never under `st`: the door asks this studio while it answers.
    pub door_word: Mutex<Value>,
    /// the clips being made, by name: a request may name their files before they exist (the check runs outside `st`)
    pub running_names: Mutex<Vec<String>>,
    /// HTTPS beside the plain port (crate::tls): its certificate, for GET /cert.pem
    pub tls: std::sync::OnceLock<Arc<crate::tls::Tls>>,
    /// each video model's worker drop in host memory, MiB, by registry id (slots::ram_table: its entry's or card's ram_gib)
    pub worker_ram: Vec<(String, u64)>,
}

pub struct Options {
    pub listen: String,
    pub socket: PathBuf,
    pub ui: PathBuf,
    pub out: PathBuf,
    pub out_in: String,
    pub dir: PathBuf,
    pub templates: Option<PathBuf>,
    pub gpustat: PathBuf,
    pub llm_modes: Option<PathBuf>,
    pub logs: PathBuf,
    /// nextsycl: the front end's denoiser names and the daemon's model ids (INT8 -> minimax-h3, ...)
    pub engines: Vec<(String, String)>,
    /// each video model's worker drop in host memory, MiB, by registry id (slots::ram_table): what the slot rule counts a
    /// further worker at (the H3 MoE's 31 GiB against a dense worker's 15)
    pub worker_ram: Vec<(String, u64)>,
    /// the front door, host:port (None: on its own)
    pub door: Option<String>,
    /// HTTPS beside `listen`, host:port (None: none): the same routes, the certificate in `dir`/tls (crate::tls)
    pub https: Option<String>,
}

impl Studio {
    /// Join a project's finished clips, in its timeline's order, into one film (`nextsycl video join --names`, this
    /// same program, in the background): the film lands beside the clips as <project>_join_01-NN.mp4 (Films lists it)
    fn join(&self, project: &str) -> Result<Value, String> {
        if project.is_empty() {
            return Err("project: which project's clips to join".into());
        }
        // in the timeline's order: by clip number, as the page shows them
        let mut done: Vec<Value> = self.timeline(&self.st.lock().unwrap(), project).into_iter().filter(|c| c["state"] == "done").collect();
        done.sort_by_key(|c| c["n"].as_i64().unwrap_or(0));
        let names: Vec<String> = done.iter().filter_map(|c| c["name"].as_str().map(str::to_string)).collect();
        if names.is_empty() {
            return Err(format!("{project}: no finished clips to join"));
        }
        let mut joins = self.joins.lock().unwrap();
        if joins.iter().any(|j| j["project"] == project && j["state"] == "running") {
            return Err(format!("{project}: a join is already running"));
        }
        let stem: String = project.to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
        let stem = stem.trim_matches('_');
        let stem = if stem.is_empty() || stem.starts_with("h3_") { format!("film_{stem}") } else { stem.to_string() };
        let file = format!("{stem}_join_01-{:02}.mp4", names.len());
        let rec = json!({"project": project, "clips": names.len(), "file": file, "state": "running", "started": now(), "message": ""});
        joins.push(rec.clone());
        drop(joins);
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut c = std::process::Command::new(exe);
        c.args(["video", "join", project, "--names", &names.join(","), "--out-dir"]).arg(&self.out).arg("--out").arg(self.out.join(&file));
        let (joins, project, file2) = (self.joins.clone(), project.to_string(), file.clone());
        std::thread::spawn(move || {
            let r = c.output();
            let (state, message) = match r {
                Ok(o) => {
                    let text = format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
                    let last = text.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").to_string();
                    (if o.status.success() { "done" } else { "failed" }, last)
                }
                Err(e) => ("failed", e.to_string()),
            };
            eprintln!("[join] {project} -> {file2}: {state} {message}");
            let mut j = joins.lock().unwrap();
            if let Some(r) = j.iter_mut().rev().find(|r| r["project"] == project.as_str() && r["state"] == "running") {
                r["state"] = json!(state);
                r["message"] = json!(message);
                r["finished"] = json!(now());
            }
        });
        Ok(json!({"ok": true, "join": rec}))
    }

    /// The engine has a model loaded (or is loading one) on some GPU: no language model may start.
    /// Whether the engine holds the card the language models use: a GPU marked shared (`--shared-gpu`) has an engine
    /// loaded or a job running. With no GPU marked shared, any GPU counts (one card for both). An engine on a GPU of
    /// its own does not keep the model off its card (2026-10-05: a job on the second GPU held the restore back).
    pub fn engine_holds_card(&self) -> bool {
        match http::call(&Target::Unix(self.socket.clone()), "GET", "/internal_api/engine/status", None) {
            Ok(v) => v["gpus"].as_array().is_some_and(|g| {
                let any_shared = g.iter().any(|x| x["shared"] == true);
                g.iter().filter(|x| !any_shared || x["shared"] == true).any(|x| !x["worker"].is_null() || !x["running"].is_null())
            }),
            Err(_) => false,
        }
    }

    pub fn has_runnable(&self) -> bool {
        let st = self.st.lock().unwrap();
        self.running(&st) || st.q.items.iter().any(|i| !st.q.held(i))
    }

    fn versioned_status(&self) -> Value {
        let mut st = self.st.lock().unwrap();
        let mut v = self.status(&mut st);
        let clips: Vec<Value> = v["running_clips"].as_array().into_iter().flatten().map(|c| json!([c["name"], c["stage"], c["pct"], c["steps_done"], c["waiting_for"]])).collect();
        let sig = json!([v["job"]["name"], v["stage"], v["pct"], v["steps_done"], v["done"], v["error"], v["exited"], st.q.items.len(), st.last_file, clips, v["slots_free"]]);
        let mut h: u64 = 1469598103934665603;
        for b in sig.to_string().bytes() {
            h = (h ^ b as u64).wrapping_mul(1099511628211);
        }
        v["version"] = json!(format!("{:012x}", h & 0xffff_ffff_ffff));
        v["queue_len"] = json!(st.q.items.len());
        v["stale"] = json!(false);
        v
    }

    /// queue.pause / queue.resume: a batch, a project, a named hold (`by`: only that hold lifts), or the whole queue (a
    /// whole-queue resume lifts every hold, the named ones too - a person's word wins)
    fn hold(&self, on: bool, project: &str, batch: &str, by: &str) -> Value {
        let mut st = self.st.lock().unwrap();
        let scope = st.q.hold(on, project, batch, by);
        if !on {
            st.fails = 0;
        }
        st.q.save_paused(&self.dir);
        let held = st.q.items.iter().filter(|i| st.q.held(i)).count();
        json!({if on { "paused" } else { "resumed" }: scope, "queued": st.q.items.len(), "held": held, "paused_all": st.q.paused,
               "paused_projects": st.q.paused_projects, "paused_batches": st.q.paused_batches, "held_by": st.q.held_by})
    }

    fn generate(&self, p: &Value) -> Result<Value, RpcError> {
        let (p, mut ignored) = queue::unchain(p)?;
        let p = &p;
        for k in queue::IGNORED {
            if p.get(k).is_some_and(|v| !v.is_null() && *v != json!("")) {
                ignored.push(k.to_string());
            }
        }
        let item = self.build_item(p)?;
        // the clip's length as made, and what the request had that the box does nothing with
        let (frames, seconds) = (item["frames"].clone(), item["seconds"].clone());
        let with = |mut v: Value| {
            v["frames"] = frames.clone();
            v["seconds"] = seconds.clone();
            v["ignored"] = json!(ignored);
            v
        };
        let mut st = self.st.lock().unwrap();
        let _ = self.status(&mut st); // registers a just-finished clip before anything replaces it
        // the clip it names (`reentered`): that one, not another
        if let Some(mut v) = self.reentered(&st, &item, p["queue"] == true) {
            v["reentered"] = json!(true);
            v["ignored"] = json!(ignored);
            return Ok(v);
        }
        // what it needs failed or was cancelled: said now, not made from an older clip
        if let Some(on) = self.failed_dep(&st, &item) {
            return Err(RpcError::new("dependency_failed", &format!("{on} failed or was cancelled and this clip needs its output: nothing was started; make that clip again first, or name the file to carry on from"), 409));
        }
        // a card left over and nothing keeps it back: it starts; else it is queued, on whichever card frees first
        // (`queue: false`: busy instead. An all-held queue does not block it)
        let es = self.engine_state();
        let room = self.room_with(&st, es.as_ref(), Some(&item));
        let recs: Vec<Value> = st.running.iter().map(|j| j.rec.clone()).collect();
        let retry_ahead = slots::anchored(&item) && st.ended.iter().any(|j| !j.settled && j.item.is_some() && slots::same_series(&item, &j.rec));
        // its own project or batch paused: it waits with them, a free card or not
        let own_hold = st.q.paused_projects.contains(&project_of(&item)) || st.q.paused_batches.contains(&s(&item, "batch"));
        let why = slots::direct(&item, &st.q, &recs, room.free, &|i| self.has_own(i)).err()
            .or_else(|| retry_ahead.then(|| "the clip before it failed and goes round again".to_string()))
            .or_else(|| own_hold.then(|| "its project or batch is paused".to_string()));
        if let Some(why) = why {
            if p["queue"] == false {
                let why = match &room.why {
                    Some(r) if room.free == 0 => r.clone(),
                    _ => why,
                };
                return Err(RpcError::new("busy", &format!("{why}; leave queue out to queue it"), 409));
            }
            let held = st.q.held(&item);
            let (label, project, batch) = (s(&item, "label"), project_of(&item), s(&item, "batch"));
            let at = st.q.slot(item["priority"].as_i64().unwrap_or(0));
            st.q.items.insert(at, item);
            st.q.save(&self.dir);
            // (the legacy route: asking for the queue resumes it. A call that only found no card leaves a hold alone)
            if st.q.paused && p["queue"] == true {
                st.q.paused = false;
                st.q.save_paused(&self.dir);
            }
            return Ok(with(json!({"queued": true, "position": at + 1, "label": label, "project": project, "batch": batch, "held": held, "reentered": false})));
        }
        self.launch(&mut st, item).map_err(|e| RpcError::new("internal", &e, 503))?;
        // what ended before this one is not run again behind it
        for j in &mut st.ended {
            j.settled = true;
        }
        Ok(with(json!({"queued": false, "job": st.running.last().map(|j| j.rec.clone()), "reentered": false})))
    }

    /// video.rollAppend / video.rollEnd: a MovieRoll film's events added, or its end, by its label or name - a running
    /// film reads them from its control file (`<name>.ctl.json` beside it) between rounds; a queued one takes them before
    /// it starts
    fn steer(&self, method: &str, p: &Value) -> Result<Value, RpcError> {
        let (label, name) = (s(p, "label"), s(p, "name"));
        if label.is_empty() && name.is_empty() {
            return Err(RpcError::param("label or name: the film"));
        }
        let hit = |rec: &Value| (!label.is_empty() && s(rec, "label") == label) || (!name.is_empty() && s(rec, "name") == name);
        let add: Vec<Value> = if method == "rollAppend" {
            queue::roll_events(p.get("events"))?
        } else {
            Vec::new()
        };
        let mut st = self.st.lock().unwrap();
        if let Some(j) = st.running.iter().find(|j| hit(&j.rec)) {
            if !j.rec["events"].is_array() {
                return Err(RpcError::new("not_a_roll", "that clip is not a film made by video.roll", 409));
            }
            let n = s(&j.rec, "name");
            let path = self.out.join(format!("{n}.ctl.json"));
            let mut ctl: Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| json!({"events": []}));
            if !ctl["events"].is_array() {
                ctl["events"] = json!([]);
            }
            if let Some(list) = ctl["events"].as_array_mut() {
                list.extend(add.iter().cloned());
            }
            if method == "rollEnd" {
                ctl["end"] = json!(true);
            }
            write_atomic(&path, &serde_json::to_vec(&ctl).unwrap_or_default()).map_err(|e| RpcError::new("internal", &format!("{}: {e}", path.display()), 500))?;
            return Ok(json!({"state": "running", "name": n, "label": j.rec["label"], "added": add.len(), "ended": method == "rollEnd",
                             "events": ctl["events"].as_array().map_or(0, Vec::len)}));
        }
        let at = st.q.items.iter().position(hit).ok_or_else(|| RpcError::not_found(&format!("no running or queued film {}", if name.is_empty() { &label } else { &name })))?;
        let it = &mut st.q.items[at];
        if !it["events"].is_array() {
            return Err(RpcError::new("not_a_roll", "that clip is not a film made by video.roll", 409));
        }
        if method == "rollEnd" {
            // not started: nothing to end - it leaves the queue
            st.q.items.remove(at);
            st.q.save(&self.dir);
            return Ok(json!({"state": "removed", "label": label, "added": 0, "ended": true}));
        }
        let mut list = it["events"].as_array().cloned().unwrap_or_default();
        list.extend(add.iter().cloned());
        it["events"] = json!(list);
        st.q.save(&self.dir);
        Ok(json!({"state": "queued", "label": label, "added": add.len(), "ended": false, "events": list.len()}))
    }

    /// What keeps a clip from ever running as asked: a predecessor that failed or was cancelled (slots.rs)
    fn failed_dep(&self, st: &State, item: &Value) -> Option<String> {
        let ended: Vec<(&Value, bool)> = st.ended.iter().filter(|j| !j.retrying && j.engine_id != 0).map(|j| (&j.rec, j.view["done"] != true)).collect();
        slots::failed_dependency(item, &ended)
    }

    /// The clip a request names, if any. By `reentrant_id`: running, queued (or held), or made (its record); a failed one is
    /// not kept. By label, only when it is the same request - the same prompt and seed, and no other reentrant_id - and the clip
    /// is running now or (`asked_queue` false: an explicit queue: true wants one more) waiting in the queue. A finished clip's
    /// label says nothing: a new clip may reuse it, and is new.
    fn reentered(&self, st: &State, item: &Value, asked_queue: bool) -> Option<Value> {
        let len = |rec: &Value| json!({"frames": rec["frames"].as_u64().unwrap_or_else(|| runner::frames_of(rec["seconds"].as_f64().unwrap_or(10.0))), "seconds": rec["seconds"]});
        let running = |j: &Job| {
            let mut v = json!({"queued": false, "state": "running", "job": j.rec, "label": j.rec["label"]});
            v["frames"] = len(&j.rec)["frames"].clone();
            v["seconds"] = j.rec["seconds"].clone();
            v
        };
        let waiting = |i: usize, it: &Value| {
            let held = st.q.held(it);
            json!({"queued": true, "state": if held { "held" } else { "queued" }, "position": i + 1, "label": s(it, "label"),
                   "project": project_of(it), "batch": s(it, "batch"), "held": held, "frames": len(it)["frames"], "seconds": it["seconds"]})
        };
        let rid = item["reentrant_id"].as_str();
        if let Some(r) = rid {
            if let Some(j) = st.running.iter().find(|j| j.rec["reentrant_id"] == r) {
                return Some(running(j));
            }
            if let Some((i, it)) = st.q.items.iter().enumerate().find(|(_, i)| i["reentrant_id"] == r) {
                return Some(waiting(i, it));
            }
            if let Some((stem, side)) = self.sidecars().into_iter().find(|(_, side)| side["job"]["reentrant_id"] == r) {
                return Some(json!({"queued": false, "state": "done", "name": stem, "file": format!("/internal_api/out/{stem}.mp4"), "job": side["job"], "label": side["job"]["label"],
                                   "frames": side["frames"], "seconds": side["job"]["seconds"]}));
            }
        }
        let label = s(item, "label");
        if label.is_empty() {
            return None;
        }
        let same = |rec: &Value| s(rec, "label") == label && rec["prompt"] == item["prompt"] && rec["seed"] == item["seed"] && (rid.is_none() || rec["reentrant_id"].is_null());
        st.running.iter().find(|j| same(&j.rec)).map(running)
            .or_else(|| st.q.items.iter().enumerate().find(|(_, it)| !asked_queue && same(it)).map(|(i, it)| waiting(i, it)))
    }

    /// What the door asks before a clip's limit (`POST /internal_api/studio/admission`, read-only): is this a clip already here, and if
    /// not, what must end before it can start. Any error in the request: nothing to say, the generate says it.
    fn admission(&self, p: &Value) -> Value {
        let Ok((mut p, _)) = queue::unchain(p) else { return json!({"reentered": false, "gate": "free"}) };
        // system.eta may ask with the shape only
        if p.get("prompt").is_none_or(Value::is_null) {
            p["prompt"] = json!("?");
        }
        let Ok(item) = self.build_item(&p) else { return json!({"reentered": false, "gate": "free"}) };
        let mut st = self.st.lock().unwrap();
        let _ = self.status(&mut st); // a clip just finished is registered first
        if let Some(mut v) = self.reentered(&st, &item, p["queue"] == true) {
            v["reentered"] = json!(true);
            return v;
        }
        let recs: Vec<Value> = st.running.iter().map(|j| j.rec.clone()).collect();
        let (gate, on) = match slots::gate(&item, &recs, self.has_own(&item)) {
            slots::Gate::Free => ("free", Vec::new()),
            slots::Gate::Series(on) => ("series", on),
            slots::Gate::All(on) => ("all", on),
        };
        json!({"reentered": false, "gate": gate, "on": on})
    }

    /// `status` for one clip, named by `name`, `label` or `reentrant_id`: the top-level fields are its own. Running, then the
    /// latest that ended, then waiting in the queue, then its record. None named: None.
    fn clip_status(&self, p: &Value, base: &mut Value) -> Result<bool, RpcError> {
        let pick = |k: &str| p.get(k).and_then(Value::as_str).map(str::trim).filter(|v| !v.is_empty()).map(str::to_string);
        let (name, label, rid) = (pick("name"), pick("label"), queue::reentrant(p));
        if name.is_none() && label.is_none() && rid.is_none() {
            return Ok(false);
        }
        let hit = |rec: &Value| name.as_deref().map_or(label.as_deref().map_or_else(|| rec["reentrant_id"].as_str() == rid.as_deref(), |l| rec["label"] == l), |n| rec["name"] == n);
        let st = self.st.lock().unwrap();
        let live = st.running.iter().find(|j| hit(&j.rec)).or_else(|| st.ended.iter().rev().find(|j| hit(&j.rec))).map(|j| j.view.clone());
        let found = live.or_else(|| {
            let (i, it) = st.q.items.iter().enumerate().find(|(_, i)| hit(i))?;
            let held = st.q.held(it);
            Some(json!({"idle": false, "job": it, "stage": if held { "held" } else { "queued" }, "pct": 0, "done": false, "error": null, "failure": null, "gpu": null,
                        "waiting_for": format!("{i} clip(s) ahead in the queue"), "exited": false, "rc": null, "elapsed": 0, "preview": null, "file": null,
                        "steps_done": 0, "steps_total": it["steps"], "frames": it["frames"], "position": i + 1}))
        }).or_else(|| {
            let (stem, side) = self.sidecars().into_iter().filter(|(stem, side)| name.as_deref().map_or_else(|| hit(&side["job"]), |n| stem == n)).max_by(|a, b| a.0.cmp(&b.0))?;
            Some(json!({"idle": true, "job": side["job"], "stage": "done", "pct": 100, "done": true, "error": null, "failure": null, "gpu": null, "waiting_for": null,
                        "exited": true, "rc": 0, "eta": 0, "elapsed": side["wall"], "preview": null, "file": format!("/internal_api/out/{stem}.mp4"), "times": side["times"], "frames": side["frames"]}))
        });
        let Some(found) = found else {
            let what = name.map(|n| format!("name {n:?}")).or(label.map(|l| format!("label {l:?}"))).unwrap_or(format!("reentrant_id {:?}", rid.unwrap_or_default()));
            return Err(RpcError::not_found(&format!("no clip by {what}: running, queued, lately ended or made")));
        };
        for (k, v) in found.as_object().into_iter().flatten() {
            base[k] = v.clone();
        }
        Ok(true)
    }

    fn rpc(&self, method: &str, p: &Value) -> Result<Value, RpcError> {
        let ps = |k: &str| p.get(k).and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
        Ok(match method {
            "status" => {
                let mut v = self.versioned_status();
                self.clip_status(p, &mut v)?;
                v
            }
            "admission" => self.admission(p),
            "gpu" => self.gpu(),
            "summary" => self.summary(&mut self.st.lock().unwrap()),
            "engines.list" => json!({"engines": self.engines()}),
            "canvases.list" => json!({"canvases": self.canvases()}),
            "plan" => self.plan(),
            "templates.list" => json!({"templates": self.templates()}),
            "wait" => {
                let timeout = num(p, "timeout_s", 30.0, 0.0, 60.0, false)?.as_f64().unwrap_or(30.0);
                let want = ps("version");
                let deadline = now() + timeout;
                loop {
                    let mut v = self.versioned_status();
                    if v["version"].as_str() != Some(want.as_str()) || now() >= deadline {
                        v["changed"] = json!(v["version"].as_str() != Some(want.as_str()));
                        break v;
                    }
                    std::thread::sleep(std::time::Duration::from_secs(2));
                }
            }
            "generate" => self.generate(p)?,
            // a MovieRoll film started here as the front door's video.roll starts it: a clip whose prompt is its first
            // event's (the roll page, served here and through the door's /open/, calls it by the generated client)
            "roll" => self.generate(&roll_as_generate(p))?,
            "rollAppend" | "rollEnd" => self.steer(method, p)?,
            "queue.list" => json!({"queue": self.st.lock().unwrap().q.items}),
            "queue.pause" => self.hold(true, &ps("project"), &ps("batch"), &ps("by")),
            "queue.resume" => self.hold(false, &ps("project"), &ps("batch"), &ps("by")),
            "queue.clear" => {
                let mut st = self.st.lock().unwrap();
                let before = st.q.items.len();
                let (pr, b) = (ps("project"), ps("batch"));
                if !b.is_empty() {
                    st.q.items.retain(|i| s(i, "batch") != b);
                } else if !pr.is_empty() {
                    st.q.items.retain(|i| project_of(i) != pr);
                } else {
                    st.q.items.clear();
                }
                st.q.save(&self.dir);
                json!({"cleared": before - st.q.items.len()})
            }
            "cancel" => {
                let mut st = self.st.lock().unwrap();
                let (label, name, rid) = (ps("label"), ps("name"), queue::reentrant(p));
                if label.is_empty() && name.is_empty() && rid.is_none() {
                    // the running clip: with two, which one is the caller's to say
                    match st.running.len() {
                        0 => return Err(RpcError::new("not_running", "no job is running", 409)),
                        1 => {}
                        n => return Err(RpcError::new("ambiguous", &format!("{n} clips are running: name one (label, name or reentrant_id); video.status lists them in running_clips"), 409)),
                    }
                    self.cancel(&mut st, &|_| true).map_err(|e| RpcError::new("not_running", &e, 409))?;
                    json!({"stopped": true, "removed": 0})
                } else {
                    // one clip: the running one stopped, queued ones of its label dropped
                    let hit = |rec: &Value| (!label.is_empty() && s(rec, "label") == label) || (!name.is_empty() && s(rec, "name") == name) || rid.as_deref().is_some_and(|r| rec["reentrant_id"] == r);
                    let stopped = self.cancel(&mut st, &|j| hit(&j.rec)).map_err(|e| RpcError::new("not_running", &e, 409))?;
                    let before = st.q.items.len();
                    st.q.items.retain(|i| !hit(i));
                    st.q.save(&self.dir);
                    let removed = before - st.q.items.len();
                    if stopped == 0 && removed == 0 {
                        let what = if !name.is_empty() { format!("named {name:?}") } else if !label.is_empty() { format!("labelled {label:?}") } else { format!("with reentrant_id {:?}", rid.unwrap_or_default()) };
                        return Err(RpcError::not_found(&format!("no running or queued clip {what}")));
                    }
                    json!({"stopped": stopped > 0, "removed": removed, "label": label})
                }
            }
            "queue.remove" => {
                let label = ps("label");
                // by position (0 first): a clip queued without a label is told apart from the others only by where it
                // is; the label, when given too, has to match, so a queue that moved since the page drew it is caught
                if let Some(i) = p.get("index").and_then(Value::as_u64) {
                    let mut st = self.st.lock().unwrap();
                    let i = i as usize;
                    if st.q.items.get(i).is_none_or(|it| p.get("label").is_some() && s(it, "label") != label) {
                        return Err(RpcError::not_found(&format!("no queued clip {} at position {i} (the queue changed?)", if label.is_empty() { "" } else { label.as_str() })));
                    }
                    st.q.items.remove(i);
                    st.q.save(&self.dir);
                    return Ok(json!({"removed": 1, "index": i, "label": label}));
                }
                let removed = self.remove(&mut self.st.lock().unwrap(), &label);
                if removed == 0 {
                    return Err(RpcError::not_found(&format!("no queued clip labelled {label:?}")));
                }
                json!({"removed": removed, "label": label})
            }
            "queue.move" => {
                let label = ps("label");
                let mut st = self.st.lock().unwrap();
                let from = st.q.items.iter().position(|i| s(i, "label") == label).ok_or_else(|| RpcError::not_found(&format!("no queued clip labelled {label:?}")))?;
                let to = num(p, "position", 1.0, 1.0, 1e6, true)?.as_u64().unwrap_or(1) as usize;
                let mut item = st.q.items.remove(from);
                let to = (to - 1).min(st.q.items.len());
                if let Some(pr) = p.get("priority").filter(|v| !v.is_null()) {
                    item["priority"] = num(&json!({"priority": pr}), "priority", 0.0, -9.0, 9.0, true)?;
                }
                st.q.items.insert(to, item);
                st.q.save(&self.dir);
                json!({"label": label, "position": to + 1, "queue": st.q.items.iter().map(|i| s(i, "label")).collect::<Vec<_>>()})
            }
            "llm.mode" => self.llm.set(self, p.get("mode").and_then(|m| m.as_str()))?,
            "scene.export" => self.scene_export(&self.st.lock().unwrap(), &ps("project")),
            "scene.import" => {
                if !p["scene"].is_object() {
                    return Err(RpcError::param("scene must be the document object"));
                }
                let pr = ps("project");
                self.scene_import(&mut self.st.lock().unwrap(), &p["scene"], (!pr.is_empty()).then_some(pr.as_str()), p["paused"] == true)?
            }
            "films.list" => json!({"films": self.films()}),
            "timeline" => json!({"clips": self.timeline(&self.st.lock().unwrap(), &ps("project"))}),
            "projects.list" => {
                let st = self.st.lock().unwrap();
                json!({"projects": st.q.projects(), "paused_all": st.q.paused})
            }
            "jobs.list" => {
                let limit = num(p, "limit", 50.0, 1.0, 500.0, true)?.as_u64().unwrap_or(50) as usize;
                // one type a key: size in bytes, canvas WxH (the page's /api/list keeps the legacy mixed size)
                let rows = self.listing().into_iter().take(limit).map(|mut r| {
                    if let Some(b) = r.get("size2").cloned() {
                        r["canvas"] = r["size"].clone();
                        r["size"] = b;
                    } else {
                        r["canvas"] = Value::Null;
                    }
                    if let Some(o) = r.as_object_mut() {
                        o.remove("size2");
                    }
                    r
                });
                json!({"jobs": rows.collect::<Vec<_>>()})
            }
            "files.stat" => {
                let n = crate::files::plain(&ps("name")).map(str::to_string).ok_or_else(|| RpcError::param("name: a file in the clips directory"))?;
                crate::files::stat(&self.out.join(&n)).map_err(|_| RpcError::not_found(&format!("no file {n}")))?
            }
            "files.delete" => self.delete(&ps("name"))?,
            "control" => self.control(p)?,
            "jobs.get" => self.job_record(p)?,
            other => return Err(RpcError::new("unknown_method", &format!("unknown method {other}"), 404)),
        })
    }

    /// A finished clip and every file of it (its record, last frame, latents, sound tail, still), or an upload;
    /// never the clip being made
    /// A clip in the clips directory turned into a ControlNet control video beside it (control.rs): canny or gray, made
    /// here on the CPU while the call waits; depth is the front door's (a depth model's job on the image servers)
    fn control(&self, p: &Value) -> Result<Value, RpcError> {
        let (src, n) = control::source(&self.out, p)?;
        let (w, h, seconds) = control::probe(&src).ok_or_else(|| RpcError::param(&format!("{n}: not a clip ffprobe reads (no video stream)")))?;
        let mut s = control::settings(p, (w, h, seconds))?;
        if !control::KINDS.contains(&s.control.as_str()) {
            return Err(RpcError::param(&format!("control {}: made by a model on the image servers - the front door's video.control runs it", s.control)));
        }
        // a dim clip's brightness stretched for canny, so its edges pass the thresholds
        if s.control == "canny" && s.normalize {
            s.levels = control::levels(&src, s.start_s, s.frames as f64 / 24.0);
        }
        let name = control::output_name(&n, &s.control, now() as u64);
        let t0 = std::time::Instant::now();
        let (_, given) = control::make(&src, &self.out.join(&name), &s).map_err(|e| RpcError::new("internal", &e, 500))?;
        Ok(control::answer(&name, &s, given, seconds, t0.elapsed().as_secs_f64()))
    }

    fn delete(&self, name: &str) -> Result<Value, RpcError> {
        let n = crate::files::plain(name).ok_or_else(|| RpcError::param("name: a clip (h3_YYYYMMDD_HHMMSS[.mp4]) or an upload (ref_...)"))?;
        let mut gone = Vec::new();
        if n.starts_with("ref_") {
            std::fs::remove_file(self.out.join(n)).map_err(|_| RpcError::not_found(&format!("no upload {n}")))?;
            gone.push(n.to_string());
        } else {
            let stem = n.strip_suffix(".mp4").unwrap_or(n);
            if !library::is_clip_name(stem) {
                return Err(RpcError::param(&format!("{n}: not a clip name (h3_YYYYMMDD_HHMMSS) or an upload (ref_...)")));
            }
            let mut st = self.st.lock().unwrap();
            if st.running.iter().any(|j| s(&j.rec, "name") == stem) {
                return Err(RpcError::new("busy", &format!("{stem} is being made (video.cancel first)"), 409));
            }
            let pre = format!("{stem}.");
            for e in std::fs::read_dir(&self.out).into_iter().flatten().flatten() {
                let f = e.file_name().to_string_lossy().into_owned();
                if f.starts_with(&pre) && std::fs::remove_file(e.path()).is_ok() {
                    gone.push(f);
                }
            }
            let _ = std::fs::remove_file(self.out.join(".thumbs").join(format!("{stem}.webp")));
            // a failed or cancelled clip's record (kept under --dir)
            if std::fs::remove_file(self.dir.join(FAILED_DIR).join(format!("{stem}.json"))).is_ok() {
                gone.push(format!("{stem} (failure record)"));
            }
            if st.last_file.as_deref() == Some(stem) {
                st.last_file = None; // prev no longer means it
            }
            drop(st);
            if gone.is_empty() {
                return Err(RpcError::not_found(&format!("no clip {stem}")));
            }
            self.invalidate();
        }
        gone.sort();
        Ok(json!({"deleted": gone}))
    }

    /// Drop the queued clips of a label; how many
    fn remove(&self, st: &mut State, label: &str) -> usize {
        let before = st.q.items.len();
        st.q.items.retain(|i| s(i, "label") != label);
        st.q.save(&self.dir);
        before - st.q.items.len()
    }

    fn record(&self, name: &str) -> Option<Value> {
        if !library::is_clip_name(name) {
            return None;
        }
        std::fs::read(self.out.join(format!("{name}.json"))).ok().and_then(|b| serde_json::from_slice(&b).ok())
    }

    /// A failed or cancelled clip's record (runner.rs writes it when it ends)
    fn failed_record(&self, name: &str) -> Option<Value> {
        if !library::is_clip_name(name) {
            return None;
        }
        std::fs::read(self.dir.join(FAILED_DIR).join(format!("{name}.json"))).ok().and_then(|b| serde_json::from_slice(&b).ok())
    }

    /// `jobs.get`: a clip's record by `name` (or, for a queued clip that has no name yet, `label` or `reentrant_id`).
    /// Made: its record (`<name>.json`) with `state` "done". Running, queued or held: the record's shape with its state and
    /// progress as `status` shows them. Failed or cancelled: its failure, also after a restart.
    fn job_record(&self, p: &Value) -> Result<Value, RpcError> {
        let name = queue::basename(p.get("name").and_then(Value::as_str).unwrap_or("").trim());
        let name = name.trim_end_matches(".mp4").to_string();
        let mut q = p.clone();
        if let Some(o) = q.as_object_mut() {
            if name.is_empty() {
                o.remove("name");
            } else {
                o.insert("name".into(), json!(name));
            }
        }
        // a clip just finished is registered (its record written) first
        let running = {
            let mut st = self.st.lock().unwrap();
            let _ = self.status(&mut st);
            st.running.iter().any(|j| !name.is_empty() && s(&j.rec, "name") == name)
        };
        if !running {
            if let Some(r) = self.record(&name) {
                return Ok(done_record(r, &name));
            }
        }
        let mut v = json!({});
        match self.clip_status(&q, &mut v) {
            Ok(true) if v["done"] == true => {
                let n = s(&v["job"], "name");
                Ok(self.record(&n).map_or_else(|| record_of(&v), |r| done_record(r, &n)))
            }
            Ok(true) => Ok(record_of(&v)),
            Ok(false) => Err(RpcError::param("name: a clip (h3_YYYYMMDD_HHMMSS[.mp4]); or, for one still queued, label or reentrant_id")),
            Err(e) if e.http == 404 => self.failed_record(&name).ok_or_else(|| {
                let what = if name.is_empty() { "that clip" } else { name.as_str() };
                RpcError::not_found(&format!("no record for {what}: not running, queued, made, failed or cancelled"))
            }),
            Err(e) => Err(e),
        }
    }

    /// A reference file into the output directory as `ref_<seconds>_<name>`: pictures, clips and sounds only
    fn upload(&self, name: &str, body: &[u8]) -> Result<String, String> {
        const KINDS: [&str; 13] = ["png", "jpg", "jpeg", "webp", "mp4", "mov", "webm", "mkv", "wav", "mp3", "flac", "m4a", "ogg"];
        let clean: String = name.rsplit('/').next().unwrap_or("").chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).collect();
        let ext = clean.rsplit('.').next().unwrap_or("").to_lowercase();
        if !clean.contains('.') || !KINDS.contains(&ext.as_str()) {
            return Err(format!("{name}: a picture, clip or sound ({})", KINDS.join(", ")));
        }
        if body.is_empty() {
            return Err("an empty file".into());
        }
        let stem: String = clean.chars().take(60).collect();
        let out = format!("ref_{}_{stem}", now() as u64);
        std::fs::write(self.out.join(&out), body).map_err(|e| format!("{out}: {e}"))?;
        Ok(out)
    }

    fn route(&self, stream: &Conn, req: http::Request) -> http::Result<()> {
        let path = req.path.clone();
        // the HTTPS port's self-signed certificate, to trust once (both ports)
        if req.method == "GET" && path == "/cert.pem" {
            crate::tls::respond_cert(stream, self.tls.get().map(|t| &**t));
            return Ok(());
        }
        let query = req.target.split_once('?').map(|q| q.1.to_string()).unwrap_or_default();
        let qv = |k: &str| -> String {
            query.split('&').filter_map(|kv| kv.split_once('=')).find(|(a, _)| *a == k).map(|(_, v)| unescape(v)).unwrap_or_default()
        };
        if path.starts_with("/internal_api/engine/") {
            if let Err(e) = http::forward(stream, &Target::Unix(self.socket.clone()), &req) {
                let _ = http::respond(stream, 503, &json!({"error": format!("the engine is not running (nextsycl video start): {}", e.0)}));
            }
            return Ok(());
        }
        if req.method == "POST" {
            // the studio's methods (the front door's video.<method>, the pages'): internal, the envelope with HTTP statuses
            if let Some(m) = path.strip_prefix("/internal_api/studio/") {
                if req.target.contains('?') {
                    return http::respond(stream, 400, &json!({"ok": false, "error": {"code": "invalid_request", "message": "query strings are not accepted"}}));
                }
                let body = if req.body.is_empty() { Ok(json!({})) } else { serde_json::from_slice::<Value>(&req.body) };
                let r = match body {
                    Ok(b) if b.is_object() => self.rpc(m, &b),
                    Ok(_) => Err(RpcError::new("invalid_request", "body must be a JSON object", 400)),
                    Err(_) => Err(RpcError::new("invalid_request", "body must be valid JSON", 400)),
                };
                return match r {
                    Ok(v) => http::respond(stream, 200, &json!({"ok": true, "result": v})),
                    Err(e) => http::respond(stream, e.http, &json!({"ok": false, "error": {"code": e.code, "message": e.message}})),
                };
            }
            if path == "/internal_api/upload" {
                // a reference picture, clip or sound, saved beside the clips (references are named by file there)
                return match self.upload(&qv("name"), &req.body) {
                    Ok(name) => http::respond(stream, 200, &json!({"ok": true, "name": name})),
                    Err(e) => http::respond(stream, 400, &json!({"ok": false, "error": e})),
                };
            }
            let body: Value = serde_json::from_slice(&req.body).unwrap_or(json!({}));
            return match path.as_str() {
                "/internal_api/queue/pause" => {
                    let on = body["on"] == true;
                    self.hold(on, body["project"].as_str().unwrap_or("").trim(), body["batch"].as_str().unwrap_or("").trim(), "");
                    http::respond(stream, 200, &json!({"ok": true}))
                }
                "/internal_api/join" => match self.join(body["project"].as_str().unwrap_or("").trim()) {
                    Ok(v) => http::respond(stream, 200, &v),
                    Err(e) => http::respond(stream, 400, &json!({"ok": false, "error": e})),
                },
                "/internal_api/queue/clear" => {
                    let mut st = self.st.lock().unwrap();
                    let n = st.q.items.len();
                    st.q.items.clear();
                    st.q.save(&self.dir);
                    http::respond(stream, 200, &json!({"cleared": n}))
                }
                "/internal_api/scene/import" => {
                    let doc = if body["scene"].is_object() { &body["scene"] } else { &body };
                    match self.scene_import(&mut self.st.lock().unwrap(), doc, body["project"].as_str(), body["paused"] == true) {
                        Ok(v) => http::respond(stream, 200, &v),
                        Err(e) => http::respond(stream, e.http, &json!({"error": e.message})),
                    }
                }
                "/internal_api/gen" => {
                    // the oldest route: clamps where the RPC rejects
                    let mut b = body.clone();
                    let f = |v: &Value, d: f64| v.as_f64().or_else(|| v.as_str().and_then(|x| x.parse().ok())).unwrap_or(d);
                    b["seconds"] = json!(f(&body["seconds"], 10.0).clamp(1.0, 15.1));
                    b["steps"] = json!((f(&body["steps"], 10.0) as i64).clamp(1, 40));
                    if !matches!(body["te"].as_str(), Some("teacher" | "student")) {
                        b["te"] = json!("teacher");
                    }
                    match self.generate(&b) {
                        Ok(v) if v["queued"] == true => http::respond(stream, 200, &json!({"queued": v["position"], "label": v["label"]})),
                        Ok(v) => http::respond(stream, 200, &v["job"]),
                        Err(e) => http::respond(stream, e.http, &json!({"error": e.message})),
                    }
                }
                _ => http::respond(stream, 404, &json!({"error": format!("no route POST {path}")})),
            };
        }
        let respond_json = |v: &Value| http::respond(stream, 200, v);
        match path.as_str() {
            // MovieRoll's page (wfe/roll): start a film, watch it as it is made, steer it
            "/roll" => {
                let html = crate::wfe::text(&self.ui, "roll/index.html").ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "the roll page is not built (./build.sh wfe)"))?;
                let css = crate::wfe::text(&self.ui, "roll/style.css").unwrap_or_default();
                http::respond_bytes(stream, 200, "text/html; charset=utf-8", html.replace("__CSS__", &css).as_bytes())
            }
            "/" | "/index.html" => {
                // nextsycl: the built front ends' root (dist/wfe), this one's page in video/
                let html = crate::wfe::text(&self.ui, "video/index.html").ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "the video page is not built (./build.sh wfe)"))?;
                let css = crate::wfe::text(&self.ui, "video/style.css").unwrap_or_default();
                http::respond_bytes(stream, 200, "text/html; charset=utf-8", html.replace("__CSS__", &css).as_bytes())
            }
            "/internal_api/gpu" => respond_json(&self.gpu()),
            "/internal_api/summary" => respond_json(&self.summary(&mut self.st.lock().unwrap())),
            "/internal_api/engines" => respond_json(&json!({"engines": self.engines()})),
            "/internal_api/canvases" => respond_json(&json!({"canvases": self.canvases()})),
            "/internal_api/plan" => respond_json(&self.plan()),
            "/internal_api/status" => respond_json(&self.versioned_status()),
            "/internal_api/list" => respond_json(&json!(self.listing())),
            "/internal_api/templates" => respond_json(&json!(self.templates())),
            "/internal_api/films" => respond_json(&json!(self.films())),
            "/internal_api/join" => respond_json(&json!({"joins": *self.joins.lock().unwrap()})),
            "/internal_api/timeline" => respond_json(&json!({"clips": self.timeline(&self.st.lock().unwrap(), &qv("project"))})),
            "/internal_api/types.ts" => http::respond_bytes(stream, 200, "application/typescript; charset=utf-8", TYPES_TS.as_bytes()),
            "/internal_api/scene" => {
                let p = qv("project");
                let doc = self.scene_export(&self.st.lock().unwrap(), &p);
                http::respond_bytes(stream, 200, "application/json; charset=utf-8", serde_json::to_string_pretty(&doc).unwrap_or_default().as_bytes())
            }
            "/internal_api/clip" => {
                let label = qv("label");
                let st = self.st.lock().unwrap();
                let running = st.running.iter().map(|j| (j.rec.clone(), "running"));
                let found = running.chain(st.q.items.iter().map(|i| (i.clone(), if st.q.held(i) { "held" } else { "queued" }))).find(|(i, _)| s(i, "label") == label);
                match found {
                    Some((mut i, state)) => {
                        i["dialogue"] = json!(queue::dialogue_of(&s(&i, "prompt")));
                        i["state"] = json!(state);
                        respond_json(&i)
                    }
                    None => http::respond(stream, 404, &json!({"error": "no queued clip with that label"})),
                }
            }
            _ => {
                if let Some(name) = path.strip_prefix("/internal_api/job/") {
                    let n = queue::basename(name);
                    return match self.record(&n) {
                        Some(v) => respond_json(&v),
                        None => http::respond(stream, 404, &json!({"error": format!("no record for {n}")})),
                    };
                }
                if let Some(t) = path.strip_prefix("/internal_api/thumb/") {
                    let n = queue::basename(t);
                    let n = n.strip_suffix(".webp").unwrap_or(&n);
                    return match library::is_clip_name(n).then(|| self.thumb(n)).flatten() {
                        Some(b) => http::respond_bytes(stream, 200, "image/webp", &b),
                        None => http::respond(stream, 404, &json!({"error": "no thumbnail"})),
                    };
                }
                if let Some(f) = path.strip_prefix("/internal_api/out/") {
                    return self.file(stream, &req, &queue::basename(f));
                }
                if let Some(rel) = path.strip_prefix("/ui/") {
                    if !rel.split('/').any(|c| c == ".." || c.is_empty()) {
                        return match crate::wfe::read(&self.ui, rel).ok_or(()) {
                            Ok(b) => http::respond_bytes(stream, 200, http::content_type(rel), &b),
                            Err(_) => http::respond(stream, 404, &json!({"error": format!("no front-end file {rel}")})),
                        };
                    }
                }
                if let Some(rel) = path.strip_prefix("/static/") {
                    if let Some(b) = crate::wfe::read(&self.ui, &format!("static/{}", queue::basename(rel))) {
                        return http::respond_bytes(stream, 200, http::content_type(rel), &b);
                    }
                }
                http::respond(stream, 404, &json!({"error": format!("no route {} {path}", req.method)}))
            }
        }
    }

    /// An mp4 of out/, with byte ranges (the video player seeks).
    fn file(&self, mut stream: &Conn, req: &http::Request, name: &str) -> http::Result<()> {
        let p = self.out.join(name);
        // a clip's still pictures: its preview while it is made, its last frame
        if (name.ends_with(".preview.png") || name.ends_with(".last.png")) && p.is_file() {
            return match std::fs::read(&p) {
                Ok(b) => {
                    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len())?;
                    stream.write_all(&b).map_err(Into::into)
                }
                Err(_) => http::respond(stream, 404, &json!({"error": "no such picture"})),
            };
        }
        // a film's live HLS playlist and its segments while it is made (MovieRoll: video.roll), never cached
        let live = if name.ends_with(".live.m3u8") {
            Some("application/vnd.apple.mpegurl")
        } else if name.contains(".live.") && (name.ends_with(".m4s") || name.ends_with(".init.mp4")) {
            Some(if name.ends_with(".m4s") { "video/iso.segment" } else { "video/mp4" })
        } else {
            None
        };
        if let Some(ct) = live {
            return match std::fs::read(&p) {
                Ok(b) => {
                    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len())?;
                    stream.write_all(&b).map_err(Into::into)
                }
                Err(_) => http::respond(stream, 404, &json!({"error": "no such part of the film"})),
            };
        }
        if !name.ends_with(".mp4") || !p.is_file() {
            return http::respond(stream, 404, &json!({"error": "no such clip"}));
        }
        let mut f = std::fs::File::open(&p)?;
        let size = f.metadata()?.len();
        let head = String::from_utf8_lossy(&req.head).to_string();
        let range = head.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.trim().eq_ignore_ascii_case("range").then(|| v.trim().to_string())
        });
        let (start, end, partial) = match range.as_deref().and_then(|r| r.strip_prefix("bytes=")).and_then(|r| r.split_once('-')) {
            Some((a, b)) => {
                let (a, b) = (a.trim().parse::<u64>().ok(), b.trim().parse::<u64>().ok());
                let start = a.unwrap_or_else(|| size.saturating_sub(b.unwrap_or(0)));
                let end = if a.is_some() { b.unwrap_or(size - 1).min(size - 1) } else { size - 1 };
                (start.min(size.saturating_sub(1)), end, true)
            }
            None => (0, size.saturating_sub(1), false),
        };
        let len = end + 1 - start;
        write!(stream, "HTTP/1.1 {}\r\nContent-Type: video/mp4\r\nAccept-Ranges: bytes\r\nContent-Length: {len}\r\n{}Connection: close\r\n\r\n",
               if partial { "206 Partial Content" } else { "200 OK" },
               if partial { format!("Content-Range: bytes {start}-{end}/{size}\r\n") } else { String::new() })?;
        f.seek(SeekFrom::Start(start))?;
        let mut left = len;
        let mut buf = vec![0u8; 1 << 20];
        while left > 0 {
            let n = f.read(&mut buf[..(left as usize).min(1 << 20)])?;
            if n == 0 {
                break;
            }
            stream.write_all(&buf[..n])?;
            left -= n as u64;
        }
        Ok(())
    }
}

fn unescape(s: &str) -> String {
    let b = s.replace('+', " ").into_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&String::from_utf8_lossy(&b[i + 1..i + 3]), 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn run(o: Options) -> http::Result<()> {
    if !crate::wfe::exists(&o.ui, "video/index.html") {
        return Err(http::Error(format!("{}: no built front end there (./build.sh wfe)", o.ui.display())));
    }
    std::fs::create_dir_all(&o.dir)?;
    std::fs::create_dir_all(&o.logs)?;
    let llm: &'static llm::Llm = Box::leak(Box::new(llm::Llm::load(o.llm_modes.clone(), &o.dir, o.logs.clone())));
    let mut st = State { q: Queue::load(&o.dir), ..State::default() };
    // the clips running when the studio stopped: followed again if the engine still knows them
    for rec in runner::recover(&o.dir) {
        if let Some(id) = rec["id"].as_str().and_then(|i| i.parse::<u64>().ok()) {
            // a clip already saved is nothing to follow: restored as the current job, with no engine state to show,
            // it read as "waiting for the engine" until the next clip (2026-10-09)
            let saved = o.out.join(format!("{}.json", s(&rec, "name"))).exists();
            if !saved {
                st.running.push(Job { energy0: rec["energy0"].as_f64(), rec, engine_id: id, saved, stall: (0, now()), finished: false, last: Value::Null, item: None, settled: true, view: Value::Null, retrying: false });
            }
        }
    }
    let st_names: Vec<String> = st.running.iter().map(|j| s(&j.rec, "name")).collect();
    let studio = Arc::new(Studio {
        out: o.out,
        out_in: o.out_in,
        dir: o.dir,
        socket: o.socket,
        ui: o.ui,
        templates: o.templates,
        gpustat: o.gpustat,
        stall_s: std::env::var("H3_STALL_S").ok().and_then(|v| v.parse().ok()).unwrap_or(1200),
        st: Mutex::new(st),
        cache: Mutex::new(Cache::default()),
        llm,
        joins: Arc::new(Mutex::new(Vec::new())),
        meminfo: std::env::var_os("NS_VIDEO_MEMINFO").map_or_else(|| PathBuf::from("/proc/meminfo"), PathBuf::from),
        door_word: Mutex::new(Value::Null),
        running_names: Mutex::new(st_names),
        tls: std::sync::OnceLock::new(),
        worker_ram: o.worker_ram.clone(),
    });
    if let Some(door) = o.door {
        let me = studio.clone();
        std::thread::spawn(move || loop {
            let word = crate::http::call_for(&Target::Tcp(door.clone()), "GET", "/internal_api/video/blocked", None, 5).unwrap_or(Value::Null);
            *me.door_word.lock().unwrap() = word;
            std::thread::sleep(std::time::Duration::from_secs(3));
        });
    }
    let listener = TcpListener::bind(&o.listen).map_err(|e| http::Error(format!("cannot listen on {}: {e}", o.listen)))?;
    let _ = queue::ENGINES.set(o.engines.clone());
    eprintln!("nextsycl video studio {} on http://{}/ - clips in {}, engine via {}", crate::VERSION, o.listen, studio.out.display(), studio.socket.display());
    // HTTPS beside it, the same routes (a browser elsewhere gets the microphone only over https); one that cannot
    // start is said and left out
    if let Some(h) = &o.https {
        let me = studio.clone();
        let up = crate::tls::Tls::open(&studio.dir.join("tls")).map(Arc::new).and_then(|tls| {
            let _ = studio.tls.set(tls.clone());
            crate::tls::listen_with(h, tls.clone(), move |c| me.serve_conn(c)).map(|bound| (bound, tls))
        });
        match up {
            Ok((bound, tls)) => eprintln!("nextsycl video studio on https://{bound}/ (certificate {}/cert.pem{}; GET /cert.pem to trust it)",
                                          tls.dir().display(), if tls.made { ", new" } else { "" }),
            Err(e) => eprintln!("HTTPS is off: {e}"),
        }
    }
    let sched = studio.clone();
    std::thread::spawn(move || sched.scheduler());
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let studio = studio.clone();
        std::thread::spawn(move || studio.serve_conn(Conn::Tcp(stream)));
    }
    Ok(())
}

impl Studio {
    /// One connection (plain or HTTPS): its request answered
    fn serve_conn(&self, stream: Conn) {
        match http::read_request(&stream) {
            Ok(req) => {
                if let Err(e) = self.route(&stream, req) {
                    let _ = http::respond(&stream, 500, &json!({"error": e.0}));
                }
            }
            Err(e) => {
                let _ = http::respond(&stream, 400, &json!({"error": e.0}));
            }
        }
    }
}

/// The first slot waiting for its card's memory or the lock, in words
pub(crate) fn waiting_of(status: &Value) -> Value {
    status["gpus"].as_array().into_iter().flatten().find_map(|g| {
        let st = g["engine"].as_str().filter(|e| e.starts_with("waiting for"))?;
        Some(json!(format!("GPU {}: {st}", g["gpu"])))
    }).unwrap_or(Value::Null)
}

/// What the clip on card `gpu` waits for; a clip with no card yet: the first slot that waits
pub(crate) fn waiting_on(status: &Value, gpu: &Value) -> Value {
    if gpu.is_null() {
        return waiting_of(status);
    }
    let st = status["gpus"].as_array().into_iter().flatten().find(|g| g["gpu"] == *gpu).and_then(|g| g["engine"].as_str()).filter(|e| e.starts_with("waiting for"));
    st.map_or(Value::Null, |st| json!(format!("GPU {gpu}: {st}")))
}

/// A made clip's record as video.jobs.get answers it: the file as written, with its state and name
fn done_record(mut r: Value, name: &str) -> Value {
    if let Some(o) = r.as_object_mut() {
        o.insert("state".into(), json!("done"));
        o.insert("name".into(), json!(name));
    }
    r
}

/// What a clip's status view says it is: queued, held, running, done, failed or cancelled
fn clip_state(v: &Value) -> &'static str {
    if v["done"] == true {
        "done"
    } else if v["failure"]["code"] == "cancelled" {
        "cancelled"
    } else if v["error"].is_string() || v["failure"].is_object() {
        "failed"
    } else {
        match v["stage"].as_str() {
            Some("queued") => "queued",
            Some("held") => "held",
            _ => "running",
        }
    }
}

/// A clip not made (yet) as video.jobs.get answers it: the record's shape ({job, times, frames, wall, energy_wh}) with its
/// state, and its progress or failure as `status` shows them
fn record_of(v: &Value) -> Value {
    let state = clip_state(v);
    let ended = matches!(state, "done" | "failed" | "cancelled");
    json!({"state": state, "name": v["job"]["name"], "job": v["job"], "times": v.get("times").cloned().unwrap_or(json!({})), "frames": v["frames"],
           "wall": if ended { v["elapsed"].clone() } else { Value::Null }, "energy_wh": v["job"]["energy_wh"],
           "stage": v["stage"], "pct": v["pct"], "eta": v["eta"], "elapsed": v["elapsed"], "steps_done": v["steps_done"], "steps_total": v["steps_total"],
           "position": v["position"], "gpu": v["gpu"], "waiting_for": v["waiting_for"], "preview": v["preview"], "file": v["file"],
           "error": v["error"], "failure": v["failure"]})
}

/// video.roll's body as the studio's generate takes it (the front door's handler does the same, methods.rs video_roll):
/// the prompt is the first event's, queued unless it says otherwise
pub fn roll_as_generate(p: &Value) -> Value {
    let mut b = p.clone();
    let first = p["events"].as_array().and_then(|a| a.first()).and_then(|e| e["prompt"].as_str()).unwrap_or("").to_string();
    b["prompt"] = json!(first);
    if b.get("queue").is_none_or(Value::is_null) {
        b["queue"] = json!(true);
    }
    b
}

#[cfg(test)]
mod record_tests {
    use super::*;

    #[test]
    fn a_clip_not_made_answers_with_its_state() {
        let running = json!({"idle": false, "job": {"name": "h3_20261116_104140", "label": "A", "energy_wh": 0.5}, "stage": "sampling 3/8", "pct": 40, "eta": 120,
                             "elapsed": 60, "steps_done": 2, "steps_total": 8, "done": false, "error": null, "failure": null, "gpu": 0});
        let r = record_of(&running);
        assert_eq!((r["state"].clone(), r["name"].clone(), r["stage"].clone(), r["pct"].clone(), r["eta"].clone(), r["wall"].clone()),
                   (json!("running"), json!("h3_20261116_104140"), json!("sampling 3/8"), json!(40), json!(120), Value::Null), "{r}");
        assert_eq!(r["job"]["label"], "A");
        let queued = json!({"idle": false, "job": {"label": "C"}, "stage": "queued", "pct": 0, "done": false, "error": null, "failure": null, "position": 2});
        assert_eq!((record_of(&queued)["state"].clone(), record_of(&queued)["position"].clone()), (json!("queued"), json!(2)));
        assert_eq!(clip_state(&json!({"stage": "held", "done": false, "error": null, "failure": null})), "held");
        let failed = json!({"idle": true, "job": {"name": "h3_20261116_090000"}, "stage": "failed", "done": false, "elapsed": 33, "error": "failed: it broke",
                            "failure": {"code": "engine_error", "retryable": true}});
        let r = record_of(&failed);
        assert_eq!((r["state"].clone(), r["failure"]["code"].clone(), r["wall"].clone()), (json!("failed"), json!("engine_error"), json!(33)), "{r}");
        let cancelled = json!({"done": false, "error": "cancelled", "failure": {"code": "cancelled"}});
        assert_eq!(clip_state(&cancelled), "cancelled");
        let made = done_record(json!({"job": {"label": "A"}, "wall": 99.0}), "h3_20261116_104140");
        assert_eq!((made["state"].clone(), made["name"].clone(), made["wall"].clone()), (json!("done"), json!("h3_20261116_104140"), json!(99.0)));
    }
}

#[cfg(test)]
mod waiting_tests {
    use super::*;

    #[test]
    fn a_job_says_what_it_waits_for() {
        let v = json!({"gpus": [{"gpu": 0, "engine": "loaded"}, {"gpu": 1, "engine": "waiting for the GPU: 1.6 GiB free, 27.5 GiB needed"}]});
        assert_eq!(waiting_of(&v), json!("GPU 1: waiting for the GPU: 1.6 GiB free, 27.5 GiB needed"));
        assert_eq!(waiting_of(&json!({"gpus": [{"gpu": 0, "engine": "unloaded"}]})), Value::Null);
        // each clip its own card's wait
        assert_eq!(waiting_on(&v, &json!(0)), Value::Null);
        assert_eq!(waiting_on(&v, &json!(1)), json!("GPU 1: waiting for the GPU: 1.6 GiB free, 27.5 GiB needed"));
    }
}
