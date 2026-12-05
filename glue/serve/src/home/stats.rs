//! Every model's runs (CONTRIBUTING rule 9): the last 100 runs of each model in one SQLite file for the service,
//! `statistics.db` beside serve.json (the registry's state), so a model's page can chart what its work took and an
//! outlier can be explained by what else the box was doing.
//!
//! One table, `runs`: `id`, `at` (the run's end, UTC Unix seconds), `started`, `model_id` (indexed with `at`), `kind`,
//! `method`, `schema` (the metrics' version: [`SCHEMA`]), `metrics` (JSON: what is tracked is per kind and may change:
//! a reader takes any row, old ones too, and never fails on a key it lacks) and `system` (JSON: the box's activity
//! at the run, [`pick_snapshot`]; null for a run read in after the fact with no sample of its time). Each insert
//! prunes that model to its last [`KEEP`] runs.
//!
//! **No identifiable data** (the user's rule): a row holds only numbers and coarse categories - counts and lengths
//! (tokens, frames, seconds of audio), sizes (width, height, megapixels, steps), timings, the model id, its kind, the
//! method's name, and the snapshot (GPU busy % and VRAM, MemAvailable, load, the other jobs' kinds and model ids, the
//! models loaded). Never a prompt or any text, a file name, URL, upload or voice name, a seed, a request id or label,
//! a project or batch, an address, a token or a client's name: the extractors below read named numeric fields only
//! (allow-lists), and `nothing_identifiable_is_stored` plants such values in every source and finds none in the file.
//!
//! Writes never slow or fail a request: a run is handed to one recorder thread over a bounded channel (full: the run
//! is dropped and said in the log), which owns the one connection (WAL mode), so concurrent jobs never wait on the
//! file. Reads (`system.stats`) open their own read-only connection.
//!
//! Where runs come from (every kind): the door's `finish_request` (every image, audio, 3D and upscale method, as jobs
//! or on the request's thread: [`door_metrics`]); the chat server's own request log (every chat - llm.chat,
//! /v1/chat/completions, the switcher and Open WebUI, image.describe's chat describers: [`chat_metrics`]); the video
//! studio's records of the clips it made ([`clip_metrics`]). docs/architecture.md: Run statistics.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex};

use rpcgen::Rpc;
use rusqlite::{params, Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Runs kept for each model
pub const KEEP: usize = 100;
/// The metrics' version: a change to what a kind tracks raises it (old rows stay readable as they are)
pub const SCHEMA: i64 = 1;
/// The system samples kept (one every 2 s: 40 minutes), to find the one of a run's time
const RING: usize = 1200;

/// One run, as handed to the recorder
#[derive(Clone, Debug)]
pub struct Run {
    pub model: String,
    pub kind: String,
    pub method: String,
    pub started: Option<f64>,
    pub at: f64,
    pub metrics: Value,
}

/// The runs of every model: the recorder's channel, the system samples, how many runs each model has
pub struct Stats {
    file: PathBuf,
    tx: Mutex<Option<SyncSender<Run>>>,
    counts: Arc<Mutex<BTreeMap<String, usize>>>,
    ring: Arc<Mutex<VecDeque<Value>>>,
    /// model id -> kind, as the registry says (refreshed with the card samples)
    kinds: Mutex<BTreeMap<String, String>>,
    /// the chat server's last request read in (its `ended`), kept beside the file
    chat_mark: Mutex<Option<f64>>,
    /// every model's speed figures (`speed`), read from the file at most every [`SPEED_EVERY`] seconds: when, and model
    /// id -> metrics key -> (median, runs that have it)
    speeds: Mutex<(Option<std::time::Instant>, Medians)>,
}

/// model id -> metrics key -> (median, runs that have it)
type Medians = BTreeMap<String, BTreeMap<String, (f64, usize)>>;

/// How often the speed figures are read again from the file, seconds (the page's sort by speed: a run is a minute late)
const SPEED_EVERY: u64 = 30;

/// The metrics a model's speed is told by, by kind, in order: the first a model's runs have is its speed (its `tier`,
/// 0 the kind's own figure): key, label, unit, which way is better. llm: tg (generation tok/s), then pp beside it.
pub fn speed_figures(kind: &str) -> &'static [(&'static str, &'static str, &'static str, &'static str)] {
    match kind {
        "llm" => &[("tg_tok_s", "tg", "tok/s", "higher"), ("pp_tok_s", "pp", "tok/s", "higher")],
        "image" => &[("s_per_mp", "time a megapixel", "s/MP", "lower"), ("seconds", "time a run", "s", "lower")],
        "video" => &[("s_per_frame", "time a frame", "s/frame", "lower"), ("seconds", "time a run", "s", "lower")],
        "audio" => &[("realtime", "real-time factor", "x", "higher"), ("took_s", "time a run", "s", "lower")],
        "model3d" => &[("took_s", "time a run", "s", "lower")],
        _ => &[("seconds", "time a run", "s", "lower")],
    }
}

/// Each model's medians of the speed metrics over its kept runs (the rows as the file has them)
fn medians(rows: impl Iterator<Item = (String, Map<String, Value>)>) -> Medians {
    let mut keys: Vec<&str> = ["llm", "image", "video", "audio", "model3d", ""].iter().flat_map(|k| speed_figures(k).iter().map(|f| f.0)).collect();
    keys.sort_unstable();
    keys.dedup();
    let mut all: BTreeMap<String, BTreeMap<String, Vec<f64>>> = BTreeMap::new();
    for (model, m) in rows {
        for k in &keys {
            if let Some(x) = m.get(*k).and_then(Value::as_f64).filter(|x| x.is_finite() && *x > 0.0) {
                all.entry(model.clone()).or_default().entry(k.to_string()).or_default().push(x);
            }
        }
    }
    all.into_iter().map(|(model, by)| (model, by.into_iter().map(|(k, mut v)| {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        let med = if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 };
        (k, (round(med, 3), n))
    }).collect())).collect()
}

/// A model's speed from its medians: its kind's figures it has, the first the one it sorts by (null: no runs that
/// say) - each {key, label, unit, better, value (the median), runs (how many have it), tier (its place in the kind's
/// order: 0 the kind's own figure)}
pub fn speed_of(kind: &str, med: Option<&BTreeMap<String, (f64, usize)>>) -> Value {
    let Some(med) = med else { return Value::Null };
    let figs: Vec<Value> = speed_figures(kind).iter().enumerate().filter_map(|(tier, (key, label, unit, better))| {
        let (value, runs) = med.get(*key)?;
        Some(json!({"key": key, "label": label, "unit": unit, "better": better, "value": value, "runs": runs, "tier": tier}))
    }).collect();
    if figs.is_empty() { Value::Null } else { json!(figs) }
}

fn open_rw(file: &Path) -> Result<Connection, String> {
    if let Some(d) = file.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let c = Connection::open(file).map_err(|e| format!("{}: {e}", file.display()))?;
    c.busy_timeout(std::time::Duration::from_secs(5)).map_err(|e| e.to_string())?;
    // WAL: readers (system.stats) never wait for the writer, nor it for them
    c.pragma_update(None, "journal_mode", "WAL").map_err(|e| e.to_string())?;
    c.execute_batch(
        "CREATE TABLE IF NOT EXISTS runs (
           id INTEGER PRIMARY KEY AUTOINCREMENT,
           at REAL NOT NULL,
           started REAL,
           model_id TEXT NOT NULL,
           kind TEXT NOT NULL,
           method TEXT NOT NULL,
           schema INTEGER NOT NULL,
           metrics TEXT NOT NULL,
           system TEXT);
         CREATE INDEX IF NOT EXISTS runs_model_at ON runs(model_id, at);",
    ).map_err(|e| e.to_string())?;
    Ok(c)
}

/// One run written and its model pruned to its last KEEP: that model's runs now
fn insert(c: &Connection, r: &Run, system: &Value) -> Result<usize, String> {
    let sys = if system.is_null() { None } else { Some(system.to_string()) };
    c.execute("INSERT INTO runs (at, started, model_id, kind, method, schema, metrics, system) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
              params![r.at, r.started, r.model, r.kind, r.method, SCHEMA, r.metrics.to_string(), sys]).map_err(|e| e.to_string())?;
    c.execute("DELETE FROM runs WHERE model_id = ?1 AND id NOT IN (SELECT id FROM runs WHERE model_id = ?1 ORDER BY at DESC, id DESC LIMIT ?2)",
              params![r.model, KEEP as i64]).map_err(|e| e.to_string())?;
    c.query_row("SELECT COUNT(*) FROM runs WHERE model_id = ?1", params![r.model], |row| row.get::<_, i64>(0))
        .map(|n| n as usize).map_err(|e| e.to_string())
}

/// The sample nearest the middle of a run's time among those in it (2 s either side), with what is the run's own taken
/// out: its job from the running ones, its model from the loaded ones. Null when no sample is of its time.
pub fn pick_snapshot(ring: &VecDeque<Value>, started: Option<f64>, at: f64, model: &str) -> Value {
    let t0 = started.unwrap_or(at).min(at);
    let mid = (t0 + at) / 2.0;
    let inside: Vec<&Value> = ring.iter().filter(|s| s["at"].as_f64().is_some_and(|t| t >= t0 - 2.0 && t <= at + 2.0)).collect();
    let Some(best) = inside.iter().min_by(|a, b| {
        let d = |s: &Value| (s["at"].as_f64().unwrap_or(0.0) - mid).abs();
        d(a).total_cmp(&d(b))
    }) else {
        return Value::Null;
    };
    let mut s = (*best).clone();
    if let Some(run) = s["jobs"]["running"].as_array_mut() {
        if let Some(i) = run.iter().position(|j| j["model"] == model) {
            run.remove(i);
        }
    }
    if let Some(l) = s["loaded"].as_array_mut() {
        l.retain(|m| m != model);
    }
    s["samples"] = json!(inside.len());
    s
}

impl Stats {
    /// The statistics at `file`; its recorder thread started (the counts read in there, off the caller's path)
    pub fn open(file: PathBuf) -> Arc<Stats> {
        let (tx, rx) = sync_channel::<Run>(256);
        let mark = std::fs::read_to_string(file.with_extension("chat.mark")).ok().and_then(|t| t.trim().parse::<f64>().ok());
        let st = Arc::new(Stats { file: file.clone(), tx: Mutex::new(Some(tx)), counts: Arc::new(Mutex::new(BTreeMap::new())),
                                  ring: Arc::new(Mutex::new(VecDeque::new())), kinds: Mutex::new(BTreeMap::new()), chat_mark: Mutex::new(mark),
                                  speeds: Mutex::new((None, BTreeMap::new())) });
        let (counts, ring) = (st.counts.clone(), st.ring.clone());
        std::thread::spawn(move || {
            let mut conn: Option<Connection> = None;
            let connect = |conn: &mut Option<Connection>| -> bool {
                if conn.is_none() {
                    match open_rw(&file) {
                        Ok(c) => *conn = Some(c),
                        Err(e) => eprintln!("statistics: {e}"),
                    }
                }
                conn.is_some()
            };
            if connect(&mut conn) {
                if let Some(c) = &conn {
                    if let Ok(mut q) = c.prepare("SELECT model_id, COUNT(*) FROM runs GROUP BY model_id") {
                        let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)));
                        if let Ok(rows) = rows {
                            counts.lock().unwrap().extend(rows.flatten().map(|(m, n)| (m, n as usize)));
                        }
                    }
                }
            }
            for r in rx {
                if !connect(&mut conn) {
                    continue;
                }
                let system = pick_snapshot(&ring.lock().unwrap(), r.started, r.at, &r.model);
                match insert(conn.as_ref().unwrap(), &r, &system) {
                    Ok(n) => {
                        counts.lock().unwrap().insert(r.model.clone(), n);
                    }
                    Err(e) => {
                        eprintln!("statistics: {} {}: not recorded: {e}", r.model, r.method);
                        conn = None;
                    }
                }
            }
        });
        st
    }

    /// A run, to the recorder (never waits: a full queue drops it, said in the log)
    pub fn record(&self, r: Run) {
        let tx = self.tx.lock().unwrap();
        if let Some(tx) = tx.as_ref() {
            if let Err(e) = tx.try_send(r) {
                eprintln!("statistics: a run not recorded: {e}");
            }
        }
    }

    /// The models' kinds, as the registry says
    pub fn set_kinds(&self, models: &[Value]) {
        let k = models.iter().filter_map(|m| Some((m["id"].as_str()?.to_string(), super::registry::kind_of(m).to_string()))).collect();
        *self.kinds.lock().unwrap() = k;
    }

    pub fn kind_of(&self, model: &str) -> Option<String> {
        self.kinds.lock().unwrap().get(model).cloned()
    }

    /// One sample of the box's activity (every 2 s, with the cards')
    pub fn sample(&self, s: Value) {
        let mut r = self.ring.lock().unwrap();
        r.push_back(s);
        while r.len() > RING {
            r.pop_front();
        }
    }

    /// The runs a model has (0: none - its page shows no graph icon)
    pub fn count(&self, model: &str) -> usize {
        self.counts.lock().unwrap().get(model).copied().unwrap_or(0)
    }

    /// A run that ended at the door (finish_request): its metrics from its request and answer, its kind the
    /// registry's. A chat model's runs are the chat server's log's (`chat_run`), not counted twice here.
    pub fn door_run(&self, model: &str, method: &str, body: &Value, result: Option<&Value>, (sent, end, wait_s): (f64, f64, f64)) {
        let kind = self.kind_of(model).unwrap_or_else(|| super::jobs::kind_of_method(method).to_string());
        if kind == "llm" {
            return;
        }
        let metrics = door_metrics(&kind, method, body, result, (end - sent).max(0.0), wait_s);
        self.record(Run { model: model.into(), kind, method: method.into(), started: Some(sent), at: end, metrics });
    }

    /// The chat server's requests that ended since the last read (its /internal_api/server/requests `done`), each as
    /// a run of `model` (its row's model when the registry has it); the mark kept beside the file
    pub fn chat_runs(&self, requests: &Value, model_of: &dyn Fn(&str) -> Option<String>) {
        let mut mark = self.chat_mark.lock().unwrap();
        let since = mark.unwrap_or(0.0);
        let mut done: Vec<&Value> = requests["done"].as_array().into_iter().flatten().filter(|r| r["ended"].as_f64().is_some_and(|e| e > since)).collect();
        done.sort_by(|a, b| a["ended"].as_f64().unwrap_or(0.0).total_cmp(&b["ended"].as_f64().unwrap_or(0.0)));
        let Some(last) = done.last().and_then(|r| r["ended"].as_f64()) else { return };
        for r in done {
            let Some(model) = model_of(r["model"].as_str().unwrap_or("")) else { continue };
            let method = if r["api"] == "/internal_api/chat" { "llm.chat" } else { "/v1/chat/completions" };
            self.record(Run { model, kind: "llm".into(), method: method.into(), started: r["started"].as_f64(), at: r["ended"].as_f64().unwrap_or(last), metrics: chat_metrics(r) });
        }
        *mark = Some(last);
        let _ = std::fs::write(self.file.with_extension("chat.mark"), format!("{last}"));
    }

    /// A model's last runs, newest first (none: no file, or no runs): old rows as they were written
    pub fn read(&self, model: &str, limit: usize) -> Result<Vec<Row>, String> {
        if !self.file.is_file() {
            return Ok(Vec::new());
        }
        let c = Connection::open_with_flags(&self.file, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)
            .map_err(|e| format!("{}: {e}", self.file.display()))?;
        let _ = c.busy_timeout(std::time::Duration::from_secs(5));
        read_rows(&c, model, limit)
    }

    /// A model's speed (system.models rows' `speed`: the page sorts a kind's models by it): the median of its kind's
    /// figure over its kept runs - llm tg, image seconds a megapixel, video seconds a frame, audio the real-time
    /// factor, 3D seconds a run ([`speed_figures`]); null when it has no runs that say. Every model's medians are read
    /// from the file at most every 30 s (one read-only pass), never on the recorder's path.
    pub fn speed(&self, model: &str, kind: &str) -> Value {
        let mut s = self.speeds.lock().unwrap();
        if s.0.is_none_or(|t| t.elapsed().as_secs() >= SPEED_EVERY) {
            s.1 = self.read_medians().unwrap_or_else(|e| {
                eprintln!("statistics: speeds not read: {e}");
                BTreeMap::new()
            });
            s.0 = Some(std::time::Instant::now());
        }
        speed_of(kind, s.1.get(model))
    }

    fn read_medians(&self) -> Result<Medians, String> {
        if !self.file.is_file() {
            return Ok(BTreeMap::new());
        }
        let c = Connection::open_with_flags(&self.file, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)
            .map_err(|e| format!("{}: {e}", self.file.display()))?;
        let _ = c.busy_timeout(std::time::Duration::from_secs(5));
        let mut q = c.prepare("SELECT model_id, metrics FROM runs").map_err(|e| e.to_string())?;
        let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))).map_err(|e| e.to_string())?;
        Ok(medians(rows.flatten().map(|(m, t)| (m, serde_json::from_str::<Value>(&t).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default()))))
    }

    /// system.stats: a model's runs with each one's outlier flag, and the chart its kind is read with
    pub fn answer(&self, model: &str, kind: &str, limit: usize) -> Result<StatsAnswer, String> {
        let rows = self.read(model, limit.clamp(1, KEEP))?;
        let kind = if kind.is_empty() { rows.first().map(|r| r.kind.clone()).unwrap_or_default() } else { kind.to_string() };
        let chart = chart(&kind);
        let runs = flag(rows, &chart);
        Ok(StatsAnswer { model: model.into(), kind, keep: KEEP as i64, runs, chart })
    }
}

/// A row as it was written
pub struct Row {
    pub id: i64,
    pub at: f64,
    pub started: Option<f64>,
    pub kind: String,
    pub method: String,
    pub schema: i64,
    pub metrics: Map<String, Value>,
    pub system: Option<Value>,
}

fn read_rows(c: &Connection, model: &str, limit: usize) -> Result<Vec<Row>, String> {
    let mut q = c.prepare("SELECT id, at, started, kind, method, schema, metrics, system FROM runs WHERE model_id = ?1 ORDER BY at DESC, id DESC LIMIT ?2")
        .map_err(|e| e.to_string())?;
    let rows = q.query_map(params![model, limit as i64], |r| {
        let metrics: String = r.get(6)?;
        let system: Option<String> = r.get(7)?;
        Ok(Row { id: r.get(0)?, at: r.get(1)?, started: r.get(2)?, kind: r.get(3)?, method: r.get(4)?, schema: r.get(5)?,
                 // (a row a later or earlier version wrote: whatever of it parses)
                 metrics: serde_json::from_str::<Value>(&metrics).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default(),
                 system: system.and_then(|s| serde_json::from_str(&s).ok()) })
    }).map_err(|e| e.to_string())?;
    Ok(rows.flatten().collect())
}

/// What the box was doing that may have slowed a run: other jobs running, host memory short, the CPUs over-full
pub fn contention(system: &Value) -> Vec<String> {
    let mut why = Vec::new();
    let others: Vec<String> = system["jobs"]["running"].as_array().into_iter().flatten()
        .map(|j| format!("{} ({})", j["model"].as_str().unwrap_or("?"), j["kind"].as_str().unwrap_or("?"))).collect();
    if !others.is_empty() {
        why.push(format!("{} other job(s) running: {}", others.len(), others.join(", ")));
    }
    if system["mem_avail_mb"].as_f64().is_some_and(|m| m < 4096.0) {
        why.push(format!("host memory short: {} MiB available", system["mem_avail_mb"]));
    }
    if let (Some(l), Some(c)) = (system["load"][0].as_f64(), system["cpus"].as_f64()) {
        if l > c {
            why.push(format!("CPU load {l:.1} over {c} CPUs"));
        }
    }
    why
}

/// Each run's outlier flag: its snapshot shows contention, or its chart's first figure is off its model's median by
/// more than 2x (the slow way: higher better - half the median or less; lower better - twice or more)
fn flag(rows: Vec<Row>, chart: &StatsChart) -> Vec<StatsRun> {
    let key = chart.y.first().map(|a| a.key.clone()).unwrap_or_default();
    let mut v: Vec<f64> = rows.iter().filter_map(|r| r.metrics.get(&key).and_then(Value::as_f64)).collect();
    v.sort_by(f64::total_cmp);
    let median = (v.len() >= 5).then(|| v[v.len() / 2]);
    rows.into_iter().map(|r| {
        let mut why = r.system.as_ref().map(contention).unwrap_or_default();
        if let (Some(m), Some(x)) = (median.filter(|m| *m > 0.0), r.metrics.get(&key).and_then(Value::as_f64)) {
            let slow = if chart.better == "higher" { x <= m / 2.0 } else { x >= m * 2.0 };
            if slow {
                why.push(format!("{} {x:.2} against a median of {m:.2}", key));
            }
        }
        StatsRun { id: r.id, at: r.at, started: r.started, method: r.method, schema: r.schema, metrics: r.metrics, system: r.system, outlier: !why.is_empty(), why }
    }).collect()
}

fn num(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
}

fn round(x: f64, d: i32) -> f64 {
    let p = 10f64.powi(d);
    (x * p).round() / p
}

/// WxH of a request: width and height, else size "WxH"
fn size_of(b: &Value) -> Option<(f64, f64)> {
    let wh = num(&b["width"]).zip(num(&b["height"]));
    wh.or_else(|| b["size"].as_str().and_then(|s| s.split_once('x')).and_then(|(w, h)| Some((w.trim().parse().ok()?, h.trim().parse().ok()?))))
}

/// A run at the door (schema 1), by kind:
/// - every kind: `run_s` (sent to answered), `wait_s` (before it was sent), and the server's own numeric figures of
///   the answer (`nextsycl` / `run`: seconds, steps, tokens, tok_s, frames, tiles, took ...)
/// - image: `seconds` (the server's, else run_s), `width`, `height`, `n`, `megapixels` (one picture), `megapixels_total`,
///   `steps`, `s_per_mp`
/// - audio: `took_s`, `audio_s` (the sound made), `realtime` (audio_s / took_s: above 1 faster than real time), `steps`
/// - model3d: `took_s`, `resolution` (the request's, when it gives one), the answer's counts (faces, vertices ...)
/// - an upscaled clip (video.upscale): `seconds`, `frames`, `s_per_frame`
pub fn door_metrics(kind: &str, method: &str, body: &Value, result: Option<&Value>, run_s: f64, wait_s: f64) -> Value {
    let mut m = Map::new();
    m.insert("run_s".into(), json!(round(run_s, 3)));
    m.insert("wait_s".into(), json!(round(wait_s, 3)));
    let r = result.cloned().unwrap_or(Value::Null);
    let own = if r["nextsycl"].is_object() { &r["nextsycl"] } else { &r["run"] };
    // only these of the server's figures (numbers that say how big or how fast; never its seed)
    for k in ["seconds", "steps", "tokens", "tok_s", "prompt_tokens", "prompt_seconds", "read_tok_s", "write_seconds", "frames", "fps_done", "tiles", "tile",
              "took", "wh", "rate", "lookahead_ms", "pages"] {
        if let Some(x) = own[k].as_f64() {
            m.insert(k.into(), json!(x));
        }
    }
    let data = r["data"].as_array();
    let first = data.and_then(|d| d.first()).cloned().unwrap_or(Value::Null);
    match kind {
        "image" => {
            let secs = num(&own["seconds"]).unwrap_or(run_s);
            m.insert("seconds".into(), json!(round(secs, 3)));
            let wh = num(&first["width"]).zip(num(&first["height"])).or_else(|| size_of(body));
            let n = data.map(|d| d.len()).filter(|n| *n > 0).map(|n| n as f64).or_else(|| num(&body["n"])).unwrap_or(1.0);
            if let Some((w, h)) = wh {
                let mp = w * h / 1e6;
                m.insert("width".into(), json!(w));
                m.insert("height".into(), json!(h));
                m.insert("n".into(), json!(n));
                m.insert("megapixels".into(), json!(round(mp, 3)));
                m.insert("megapixels_total".into(), json!(round(mp * n, 3)));
                if mp > 0.0 {
                    m.insert("s_per_mp".into(), json!(round(secs / (mp * n), 3)));
                }
            }
            if let Some(f) = num(&own["frames"]) {
                if f > 0.0 {
                    m.insert("s_per_frame".into(), json!(round(secs / f, 4)));
                }
            }
            if let Some(st) = num(&own["steps"]).or_else(|| num(&body["steps"])) {
                m.insert("steps".into(), json!(st));
            }
        }
        "audio" => {
            let took = num(&own["took"]).unwrap_or(run_s);
            m.insert("took_s".into(), json!(round(took, 3)));
            if let Some(a) = num(&own["seconds"]).or_else(|| num(&first["seconds"])) {
                m.insert("audio_s".into(), json!(round(a, 3)));
                if took > 0.0 {
                    m.insert("realtime".into(), json!(round(a / took, 3)));
                }
            }
            if let Some(st) = num(&own["steps"]).or_else(|| num(&body["steps"])) {
                m.insert("steps".into(), json!(st));
            }
        }
        "model3d" => {
            m.insert("took_s".into(), json!(round(num(&own["took"]).unwrap_or(run_s), 3)));
            for k in ["resolution", "octree_resolution", "steps", "faces", "target_faces"] {
                if let Some(x) = num(&body[k]) {
                    m.entry(k.to_string()).or_insert(json!(x));
                }
            }
        }
        _ => {
            m.insert("seconds".into(), json!(round(num(&own["seconds"]).unwrap_or(run_s), 3)));
        }
    }
    let _ = method;
    Value::Object(m)
}

/// A chat (schema 1), from the chat server's row: `prompt_tokens`, `reused` (from the prompt cache), `prompt_read` (the
/// tokens read), `pp_tok_s` (read / read_seconds), `tg_tok_s`, `generated`, `ttft_s` (start to first token: the wait
/// and the read), `context_tokens` (prompt + answer), `read_s`, `generate_s`, `drafts_accepted` (a share), `energy_j`
pub fn chat_metrics(r: &Value) -> Value {
    let mut m = Map::new();
    let f = |k: &str| r[k].as_f64();
    let (prompt, reused, generated) = (f("prompt_tokens").unwrap_or(0.0), f("reused").unwrap_or(0.0), f("generated").unwrap_or(0.0));
    m.insert("prompt_tokens".into(), json!(prompt));
    m.insert("reused".into(), json!(reused));
    m.insert("prompt_read".into(), json!(prompt - reused));
    m.insert("generated".into(), json!(generated));
    m.insert("context_tokens".into(), json!(prompt + generated));
    if let Some(rs) = f("read_seconds") {
        m.insert("read_s".into(), json!(round(rs, 3)));
        if rs > 0.0 && prompt > reused {
            m.insert("pp_tok_s".into(), json!(round((prompt - reused) / rs, 2)));
        }
    } else if let Some(x) = f("read_tok_s") {
        m.insert("pp_tok_s".into(), json!(round(x, 2)));
    }
    if let Some(x) = f("tok_s") {
        m.insert("tg_tok_s".into(), json!(round(x, 2)));
    }
    if let Some(g) = f("generate_seconds") {
        m.insert("generate_s".into(), json!(round(g, 3)));
        if let (Some(s), Some(e)) = (f("started"), f("ended")) {
            m.insert("ttft_s".into(), json!(round((e - s - g).max(0.0), 3)));
        }
    }
    if let Some(d) = r["drafts"].as_array().filter(|d| d.len() == 2) {
        if let (Some(a), Some(t)) = (d[0].as_f64(), d[1].as_f64()) {
            if t > 0.0 {
                m.insert("drafts_accepted".into(), json!(round(a / t, 3)));
            }
        }
    }
    if let Some(e) = f("energy_j") {
        m.insert("energy_j".into(), json!(e));
    }
    Value::Object(m)
}

/// A clip the studio made (schema 1), from its jobs.list row: `seconds` (its whole time, the engine's load in it),
/// `video_s`, `frames`, `width`, `height`, `megapixels` (a frame), `s_per_frame`, `s_per_video_s`, `steps`, `engine`
pub fn clip_metrics(r: &Value) -> Value {
    let mut m = Map::new();
    let total = r["total"].as_f64().unwrap_or(0.0);
    m.insert("seconds".into(), json!(round(total, 2)));
    if let Some((w, h)) = r["canvas"].as_str().and_then(|c| c.split_once('x')).and_then(|(w, h)| Some((w.parse::<f64>().ok()?, h.parse::<f64>().ok()?))) {
        m.insert("width".into(), json!(w));
        m.insert("height".into(), json!(h));
        m.insert("megapixels".into(), json!(round(w * h / 1e6, 4)));
        m.insert("resolution".into(), json!(format!("{w}x{h}")));
    }
    if let Some(v) = r["seconds"].as_f64().filter(|v| *v > 0.0) {
        m.insert("video_s".into(), json!(v));
        m.insert("s_per_video_s".into(), json!(round(total / v, 2)));
    }
    if let Some(fr) = r["frames"].as_f64().filter(|f| *f > 0.0) {
        m.insert("frames".into(), json!(fr));
        m.insert("s_per_frame".into(), json!(round(total / fr, 3)));
    }
    if let Some(st) = r["steps"].as_f64() {
        m.insert("steps".into(), json!(st));
    }
    // the denoiser's quantization (INT8, Q4_K_M ...): a category, kept only in that shape
    if let Some(e) = r["engine"].as_str().filter(|e| e.len() <= 16 && e.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')) {
        m.insert("engine".into(), json!(e));
    }
    Value::Object(m)
}

/// The chart a kind's runs are read with
pub fn chart(kind: &str) -> StatsChart {
    let ax = |key: &str, label: &str, unit: &str| StatsAxis { key: key.into(), label: label.into(), unit: unit.into() };
    let (title, x, y, better) = match kind {
        "llm" => ("pp and tg against the prompt's length", ax("prompt_tokens", "prompt", "tokens"),
                  vec![ax("pp_tok_s", "pp", "tok/s"), ax("tg_tok_s", "tg", "tok/s")], "higher"),
        "image" => ("seconds against megapixels", ax("megapixels_total", "pixels made", "MP"), vec![ax("seconds", "time", "s")], "lower"),
        "video" => ("seconds a frame by resolution", ax("megapixels", "a frame", "MP"), vec![ax("s_per_frame", "time a frame", "s")], "lower"),
        "audio" => ("real-time factor, run by run", ax("at", "when", "time"), vec![ax("realtime", "real-time factor", "x")], "higher"),
        "model3d" => ("time, run by run", ax("at", "when", "time"), vec![ax("took_s", "time", "s")], "lower"),
        _ => ("time, run by run", ax("at", "when", "time"), vec![ax("seconds", "time", "s")], "lower"),
    };
    StatsChart { title: title.into(), mark: "scatter".into(), x, y, better: better.into() }
}

/// What system.stats answers
#[derive(Serialize, Deserialize, Rpc)]
pub struct StatsAnswer {
    /// the model's registry id
    pub model: String,
    /// its kind (llm, image, video, audio, model3d)
    pub kind: String,
    /// the runs kept for a model (the last 100)
    pub keep: i64,
    /// its last runs, newest first
    pub runs: Vec<StatsRun>,
    /// how its kind's runs are charted
    pub chart: StatsChart,
}

/// One run
#[derive(Serialize, Deserialize, Rpc)]
pub struct StatsRun {
    pub id: i64,
    /// when it ended, UTC Unix seconds
    pub at: f64,
    /// when it started (sent to its server), UTC Unix seconds
    pub started: Option<f64>,
    /// the method or route that ran it (image.generate, /v1/chat/completions, video.generate ...)
    pub method: String,
    /// the metrics' version (1)
    pub schema: i64,
    /// its figures, by kind (docs/architecture.md: Run statistics); a reader takes the keys it knows
    pub metrics: Map<String, Value>,
    /// the box's activity at the run: jobs running and queued, models loaded, each GPU's busy % and VRAM used, host
    /// MemAvailable, load average; null when no sample was of its time
    pub system: Option<Value>,
    /// its snapshot shows contention, or its chart's figure is off the median by more than 2x
    pub outlier: bool,
    /// why it is an outlier, in words
    pub why: Vec<String>,
}

/// How a kind's runs are charted: a point a run, x against each y (a series each)
#[derive(Serialize, Deserialize, Rpc)]
pub struct StatsChart {
    pub title: String,
    /// scatter
    pub mark: String,
    /// the horizontal axis: a metrics key, or "at" (the run's time)
    pub x: StatsAxis,
    /// the vertical axis' series (llm: pp and tg)
    pub y: Vec<StatsAxis>,
    /// higher or lower: which way is better for the first y
    pub better: String,
}

/// An axis or a series: its metrics key, its label, its unit
#[derive(Serialize, Deserialize, Rpc)]
pub struct StatsAxis {
    pub key: String,
    pub label: String,
    pub unit: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("nextsycl-stats-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d.join("statistics.db")
    }

    fn wait_for(st: &Stats, model: &str, n: usize) {
        for _ in 0..200 {
            if st.count(model) == n {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        panic!("{model}: {} runs, not {n}", st.count(model));
    }

    /// One file for every model, the last 100 runs of each kept, newest first, each with the sample of its time
    #[test]
    fn runs_are_kept_per_model_and_pruned_to_the_last_hundred() {
        let f = tmp("prune");
        let st = Stats::open(f.clone());
        st.sample(json!({"at": 1006.0, "jobs": {"running": [{"kind": "image", "model": "a"}, {"kind": "audio", "model": "s"}], "queued": 1}, "loaded": ["a", "s"], "mem_avail_mb": 30000, "load": [1.0, 1.0, 1.0], "cpus": 16}));
        for i in 0..105 {
            st.record(Run { model: "a".into(), kind: "image".into(), method: "image.generate".into(), started: Some(999.0 + i as f64), at: 1000.0 + i as f64,
                            metrics: door_metrics("image", "image.generate", &json!({"size": "1024x1024"}), Some(&json!({"nextsycl": {"seconds": 4.0}})), 4.2, 0.0) });
        }
        st.record(Run { model: "b".into(), kind: "image".into(), method: "image.generate".into(), started: None, at: 5000.0, metrics: json!({"seconds": 1}) });
        wait_for(&st, "a", KEEP);
        wait_for(&st, "b", 1);
        assert!(f.is_file(), "one file for the service");
        let rows = st.read("a", 1000).unwrap();
        assert_eq!(rows.len(), KEEP);
        assert_eq!(rows[0].at, 1104.0, "newest first");
        assert_eq!(rows.last().unwrap().at, 1005.0, "the oldest five pruned");
        assert_eq!(rows[0].metrics["s_per_mp"], json!(round(4.0 / 1.048576, 3)));
        let a = st.answer("a", "image", 100).unwrap();
        let first_sys = a.runs.last().unwrap().system.clone().unwrap();
        assert_eq!(first_sys["jobs"]["running"], json!([{"kind": "audio", "model": "s"}]), "its own job taken out");
        assert_eq!(first_sys["loaded"], json!(["s"]));
        assert!(a.runs.last().unwrap().outlier && a.runs.last().unwrap().why[0].contains("other job"));
        assert!(a.runs[0].system.is_none(), "no sample of its time");
        assert_eq!(a.chart.y[0].key, "seconds");
        let _ = std::fs::remove_dir_all(f.parent().unwrap());
    }

    /// A row of another version (metrics it does not know, bad JSON, no snapshot) reads, never fails
    #[test]
    fn old_rows_read_as_they_were_written() {
        let f = tmp("old");
        let c = open_rw(&f).unwrap();
        c.execute("INSERT INTO runs (at, started, model_id, kind, method, schema, metrics, system) VALUES (1, NULL, 'm', 'audio', 'audio.speak', 0, 'not json', NULL)", []).unwrap();
        c.execute("INSERT INTO runs (at, started, model_id, kind, method, schema, metrics, system) VALUES (2, 1, 'm', 'audio', 'audio.speak', 7, '{\"realtime\": 3, \"later\": [1]}', '{\"x\": 1}')", []).unwrap();
        let st = Stats::open(f.clone());
        let a = st.answer("m", "", 100).unwrap();
        assert_eq!((a.kind.as_str(), a.runs.len()), ("audio", 2));
        assert_eq!(a.runs[0].metrics["realtime"], 3);
        assert!(a.runs[1].metrics.is_empty());
        assert!(st.answer("none", "image", 10).unwrap().runs.is_empty());
        let _ = std::fs::remove_dir_all(f.parent().unwrap());
    }

    #[test]
    fn each_kind_keeps_its_figures() {
        let a = door_metrics("audio", "audio.speak", &json!({}), Some(&json!({"nextsycl": {"took": 5.0, "seconds": 20.0}})), 5.5, 1.0);
        assert_eq!((a["took_s"].clone(), a["audio_s"].clone(), a["realtime"].clone()), (json!(5.0), json!(20.0), json!(4.0)));
        let i = door_metrics("image", "image.generate", &json!({"width": 2048, "height": 1024, "steps": 6}), Some(&json!({"data": [{}, {}]})), 8.0, 0.0);
        assert_eq!((i["n"].clone(), i["megapixels_total"].clone(), i["steps"].clone(), i["seconds"].clone()), (json!(2.0), json!(4.194), json!(6.0), json!(8.0)));
        let c = chat_metrics(&json!({"prompt_tokens": 1000, "reused": 200, "read_seconds": 2.0, "generated": 50, "tok_s": 25.0, "generate_seconds": 2.0,
                                     "started": 10.0, "ended": 15.0, "drafts": [30, 40]}));
        assert_eq!((c["pp_tok_s"].clone(), c["tg_tok_s"].clone(), c["ttft_s"].clone(), c["context_tokens"].clone(), c["drafts_accepted"].clone()),
                   (json!(400.0), json!(25.0), json!(3.0), json!(1050.0), json!(0.75)));
        let v = clip_metrics(&json!({"total": 120.0, "canvas": "768x576", "seconds": 5.0, "frames": 124, "steps": 8, "engine": "INT8"}));
        assert_eq!((v["s_per_frame"].clone(), v["resolution"].clone(), v["s_per_video_s"].clone()), (json!(0.968), json!("768x576"), json!(24.0)));
        assert_eq!(chart("llm").y.len(), 2);
    }

    /// The user's rule: no identifiable data. A request, an answer, a chat row and a clip row full of what a person
    /// typed or uploaded (and a seed): none of it in the stored metrics or snapshot
    #[test]
    fn nothing_identifiable_is_stored() {
        const PLANTED: &[&str] = &["SECRET-PROMPT", "secret-file.png", "https://evil.example/x", "upload:mine", "voice-Alice", "saved-voice-42",
                                   "label-XYZ", "reentrant-777", "project-Q", "batch-Q", "10.1.2.3", "ns-tokenvalue", "Mozilla/5.0 agent", "openwebui-client"];
        let seed = 987654321u64;
        let body = json!({"prompt": "SECRET-PROMPT", "negative_prompt": "SECRET-PROMPT", "file": "secret-file.png", "image": "upload:mine", "url": "https://evil.example/x",
                          "voice": "voice-Alice", "saved_voice": "saved-voice-42", "label": "label-XYZ", "reentrant_id": "reentrant-777", "project": "project-Q",
                          "batch": "batch-Q", "client_ip": "10.1.2.3", "token": "ns-tokenvalue", "user_agent": "Mozilla/5.0 agent", "seed": seed,
                          "request_id": "label-XYZ", "size": "1024x1024", "steps": 8, "input": "SECRET-PROMPT", "speakers": [{"voice": "voice-Alice"}]});
        let result = json!({"data": [{"url": "https://evil.example/x", "revised_prompt": "SECRET-PROMPT", "seed": seed, "width": 1024, "height": 1024, "file": "secret-file.png"}],
                            "nextsycl": {"seconds": 3.0, "seed": seed, "loras": "upload:mine", "steps": 8, "voice": "voice-Alice"}, "label": "label-XYZ"});
        let chat = json!({"model": "q", "ended": 20.0, "started": 10.0, "prompt_tokens": 10, "via": "openwebui-client", "messages": "SECRET-PROMPT",
                          "answer": {"preview": "SECRET-PROMPT"}, "settings": {"temperature": 0.7}, "api": "/v1/chat/completions", "id": seed});
        let clip = json!({"total": 60.0, "canvas": "768x576", "seconds": 5.0, "frames": 124, "label": "label-XYZ", "title": "SECRET-PROMPT", "file": "secret-file.png",
                          "project": "project-Q", "engine": "SECRET-PROMPT", "camera": "SECRET-PROMPT"});
        let f = tmp("private");
        let st = Stats::open(f.clone());
        st.sample(json!({"at": 15.0, "jobs": {"running": [{"kind": "audio", "model": "s"}], "queued": 2}, "loaded": ["s"], "gpus": [], "mem_avail_mb": 1, "load": [1.0], "cpus": 1}));
        for kind in ["image", "audio", "model3d", "other"] {
            st.record(Run { model: "m".into(), kind: kind.into(), method: "image.generate".into(), started: Some(12.0), at: 18.0,
                            metrics: door_metrics(kind, "image.generate", &body, Some(&result), 3.0, 1.0) });
        }
        st.record(Run { model: "m".into(), kind: "video".into(), method: "video.generate".into(), started: Some(12.0), at: 18.0, metrics: clip_metrics(&clip) });
        st.chat_runs(&json!({"done": [chat]}), &|_: &str| Some("m".to_string()));
        wait_for(&st, "m", 6);
        let c = Connection::open(&f).unwrap();
        let mut q = c.prepare("SELECT model_id, kind, method, metrics, COALESCE(system, '') FROM runs").unwrap();
        let rows: Vec<String> = q.query_map([], |r| Ok(format!("{}|{}|{}|{}|{}", r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?,
                                                              r.get::<_, String>(3)?, r.get::<_, String>(4)?))).unwrap().flatten().collect();
        assert_eq!(rows.len(), 6);
        for row in &rows {
            for p in PLANTED {
                assert!(!row.contains(p), "{p} stored: {row}");
            }
            assert!(!row.contains(&seed.to_string()), "the seed stored: {row}");
        }
        let _ = std::fs::remove_dir_all(f.parent().unwrap());
    }

    /// A model's speed: the median of its kind's figure (llm tg first, pp beside it; audio the real-time factor, else
    /// the time a run), null without runs that say
    #[test]
    fn a_models_speed_is_the_median_of_its_kinds_figure() {
        let rows = vec![
            ("q".to_string(), json!({"tg_tok_s": 10.0, "pp_tok_s": 300.0})),
            ("q".to_string(), json!({"tg_tok_s": 30.0})),
            ("q".to_string(), json!({"tg_tok_s": 20.0, "pp_tok_s": 500.0})),
            ("s".to_string(), json!({"took_s": 4.0})),
            ("s".to_string(), json!({"took_s": 6.0, "bad": "x"})),
            ("z".to_string(), json!({"tg_tok_s": 0.0, "note": 3})),
            ("i".to_string(), json!({"seconds": 3.0})),
        ].into_iter().map(|(m, v)| (m, v.as_object().cloned().unwrap()));
        let med = medians(rows);
        let q = speed_of("llm", med.get("q"));
        assert_eq!((q[0]["key"].clone(), q[0]["value"].clone(), q[0]["runs"].clone(), q[0]["tier"].clone()), (json!("tg_tok_s"), json!(20.0), json!(3), json!(0)));
        assert_eq!((q[1]["label"].clone(), q[1]["value"].clone(), q[1]["runs"].clone()), (json!("pp"), json!(400.0), json!(2)));
        let s = speed_of("audio", med.get("s"));
        assert_eq!((s[0]["key"].clone(), s[0]["value"].clone(), s[0]["tier"].clone(), s[0]["better"].clone()), (json!("took_s"), json!(5.0), json!(1), json!("lower")));
        assert!(speed_of("llm", med.get("z")).is_null(), "a zero is no figure");
        assert!(speed_of("image", med.get("none")).is_null());
        let i = speed_of("image", med.get("i"));
        assert_eq!((i[0]["key"].clone(), i[0]["runs"].clone(), i[0]["tier"].clone()), (json!("seconds"), json!(1), json!(1)), "a run counted once");
        // through the file
        let f = tmp("speed");
        let st = Stats::open(f.clone());
        for (i, tg) in [12.0, 14.0, 13.0].iter().enumerate() {
            st.record(Run { model: "c".into(), kind: "llm".into(), method: "llm.chat".into(), started: None, at: i as f64, metrics: json!({"tg_tok_s": tg}) });
        }
        wait_for(&st, "c", 3);
        assert_eq!(st.speed("c", "llm")[0]["value"], json!(13.0));
        assert!(st.speed("other", "llm").is_null());
        let _ = std::fs::remove_dir_all(f.parent().unwrap());
    }

    /// The chat server's log read in once: a second read of the same rows records nothing
    #[test]
    fn the_chat_log_is_read_once() {
        let f = tmp("chat");
        let st = Stats::open(f.clone());
        let log = json!({"done": [{"model": "q", "ended": 20.0, "started": 10.0, "prompt_tokens": 10, "api": "/v1/chat/completions"},
                                  {"model": "q", "ended": 30.0, "started": 25.0, "prompt_tokens": 20, "api": "/internal_api/chat"}]});
        let ids = |m: &str| (m == "q").then(|| "q".to_string());
        st.chat_runs(&log, &ids);
        st.chat_runs(&log, &ids);
        wait_for(&st, "q", 2);
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert_eq!(st.count("q"), 2);
        let rows = st.read("q", 10).unwrap();
        assert_eq!((rows[0].method.as_str(), rows[1].method.as_str()), ("llm.chat", "/v1/chat/completions"));
        let _ = std::fs::remove_dir_all(f.parent().unwrap());
    }
}
