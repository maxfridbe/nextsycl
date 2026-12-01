//! `nextsycl video daemon`: the video engine service, in its container - H3's `h3d daemon` as it was, engine-agnostic
//! (it knows engines only through their worker processes, `nextsycl video worker`, and their models by registry id). It keeps the job queue and answers the engine's API on a Unix
//! socket; it never opens a GPU. Each GPU it was given (`--all`, the default, or `--gpu N` for each) is a slot with its
//! own engine process, `nextsycl video worker --gpu N --model ID`, which the daemon starts when a job needs that GPU: it loads
//! the model and keeps it for the next jobs. The daemon ends it when told to (`unload`, `shutdown`) or after a while
//! without jobs, so a GPU shared with other programs is not held for nothing - and the memory comes back with the
//! process, whatever state the driver was in. A crash in an engine ends that worker, not the daemon: the job is marked
//! failed and the next one starts a fresh worker.
//!
//! Three kinds of process, two kinds of IPC:
//!
//! ```text
//!   sycl-h3 (the command line, on the host) --.
//!                                             +-- HTTP/JSON over the Unix socket --> h3d daemon --pipes--> h3d worker (GPU N)
//!   sycl-h3 web service (its own container) --'                                               (JSON lines)
//! ```
//!
//! The model: `--model ID` (a registry entry) unless a job names another one given as `--engine ID` (`"engine":
//! "minimax-h3-q4km"`: a GGUF form that holds less of the card). A slot whose worker holds another model than the
//! job's ends that worker and starts one with the job's; a shared GPU keeps its hooks meanwhile.
//!
//! Jobs wait in one queue and run on whichever GPU slot is free, in the order they came - an unshared GPU before a
//! shared one (below); a job that names a GPU (`"gpu": 1`) waits for that one. A job can be cancelled; it stops at the next block boundary, never inside a kernel
//! (a GPU process stopped mid-kernel can leave the xe driver stuck).
//!
//! The API (JSON over HTTP on the socket):
//!
//! ```text
//!   GET  /engine/status              every GPU slot (engine state, process, memory, busy, its job, idle and unload
//!                                    seconds, when its engine loaded and the last clip: loaded_at, last_request_at), the queue
//!   GET  /engine/gpus                the GPUs there are (served or not)
//!   GET  /engine/jobs                every job, newest first, without logs
//!   GET  /engine/jobs/<id>           one job with its log and result
//!   POST /engine/jobs                {"kind": "bench-blocks", ..., "gpu": 1 (optional)}  ->  {"id": 3}
//!   POST /engine/jobs/<id>/cancel   (a worker that has not answered 180 s later is hung in a kernel: the daemon kills it)
//!   POST /engine/jobs/<id>/remove    forget a job that is not running
//!   POST /engine/unload              {"gpu": N} or every GPU: give it back now (after the running job)
//!   (a job that names no GPU keeps off a card the front door's `GET /video/blocked` says a pin or hold has taken, while
//!   another can run it; one already waiting for such a card's memory goes back in the queue: its worker has loaded nothing)
//!   POST /engine/keep                {"gpu": N (or every GPU), "seconds": S}: its idle unload held off that long (the front door's pins and holds; 0 ends it)
//!   POST /engine/shutdown            cancel the queue, finish or cancel the running jobs, unload, exit
//! ```
//!
//! On a GPU that another program normally holds (`--shared-gpu N`; by default every GPU counts as shared when the
//! hooks are given), two hooks make the daemon share it politely before loading: a lock file (wait until it is free,
//! then hold it while an engine on a shared GPU is loaded) and a front end's model switcher (ask the model it serves to
//! stop, and put it back after the last such engine ended). Either way the engine process then waits until its card
//! really has the memory free - it never loads into a card that is still occupied.

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixListener;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nextsycl_core::{Error, Result};
use serde_json::{json, Value};

use crate::http;
use crate::video::signals;

pub struct Options {
    /// The Unix socket the API answers on.
    pub socket: PathBuf,
    /// the default model: its registry id (the name jobs use, `"engine"`), and the file it loads (status shows it)
    pub model: PathBuf,
    pub model_name: String,
    /// the other models by id, with their files
    pub engines: Vec<(String, PathBuf)>,
    /// The GPUs to serve (indices of `h3 gpus`); `None`: every one there is.
    pub gpus: Option<Vec<usize>>,
    /// The GPUs the hooks below are about; `None`: every served GPU.
    pub shared_gpus: Option<Vec<usize>>,
    /// Unload after this long without a job; `None`: stay loaded until told.
    pub idle: Option<Duration>,
    /// A lock file shared with the GPU's other users: wait while someone else's name is in it.
    pub gpu_lock: Option<PathBuf>,
    /// A front end's model switcher (`POST {"mode": ...}`, answers `{"result": {"mode": ...}}`): its model is asked
    /// to stop before loading and restored after unloading.
    pub llm_switcher: Option<String>,
    /// The front door (host:port), when it runs this daemon: its `GET /internal_api/chat/held` says whether the chat model may be
    /// stopped. `None` (a daemon on its own): nobody to ask, the switcher is told as it always was.
    pub door: Option<String>,
    pub threads: usize,
}

/// Whether a worker idle this long goes: past the limit and not kept
fn idle_over(idle: Duration, limit: Duration, keep_until: Option<Instant>) -> bool {
    idle >= limit && keep_until.is_none_or(|k| k <= Instant::now())
}

/// A slot as the choice of a job sees it
#[derive(Clone, Copy)]
struct Seat {
    gpu: usize,
    shared: bool,
    free: bool,
}

/// Whether slot `me` takes a job that names no GPU. A card a pin or hold has taken (`blocked`) goes last, while another
/// free card can run the job; else a shared GPU only while every unshared one is busy (loading there stops the other
/// program's model, which a free unshared GPU would not). Every card blocked: as if none were, the job waits on one.
fn takes_unnamed(me: Seat, seats: &[Seat], blocked: &[usize]) -> bool {
    let open = |o: &&Seat| o.gpu != me.gpu && o.free && !blocked.contains(&o.gpu);
    if blocked.contains(&me.gpu) && seats.iter().any(|o| open(&o)) {
        return false;
    }
    !(me.shared && seats.iter().any(|o| open(&o) && !o.shared))
}

/// Whether a job naming no GPU, waiting on `me`'s card for memory, should go back in the queue: a pin or hold has that
/// card and another free one can run it
fn should_move(me: Seat, seats: &[Seat], blocked: &[usize], engine_state: &str) -> bool {
    engine_state.starts_with("waiting for the GPU: ") && blocked.contains(&me.gpu) && seats.iter().any(|o| o.gpu != me.gpu && o.free && !blocked.contains(&o.gpu))
}

/// Whether a cancelled job's worker should be told to leave now: it is still waiting for memory (or only starting), so
/// it has loaded nothing and would otherwise sit there until room came, loading the weights to find the cancel
fn cancel_ends_worker(cancelled: bool, engine_state: &str) -> bool {
    cancelled && (engine_state.starts_with("waiting for the GPU: ") || engine_state == "starting the engine process")
}

/// Seconds a worker has to answer a cancel (it stops at the next block boundary, a few seconds): past that it is hung in
/// a kernel (a job sat at one step for hours on 2026-11-12, the studio's watchdog cancelling it every 20 minutes to no
/// effect) and the daemon kills it
const CANCEL_GRACE_S: f64 = 180.0;

/// Whether a cancel sent `since` seconds ago has gone unanswered for too long
fn cancel_overdue(since: Option<f64>, grace: f64) -> bool {
    since.is_some_and(|s| s > grace)
}

/// What run_job answers for a job sent back to the queue
const MOVED: &str = "moved to another card";

/// Whether a job's error is the card refusing memory (the kernels' `nsd_alloc`, the core's allocations, the runtime's
/// out-of-memory): the worker's process may be holding memory it cannot give back, so the daemon recycles it. A clip
/// refused up front as too long for the card (it says "too long for") is not: a fresh worker could not run it either.
pub fn allocation_failure(err: &str) -> bool {
    const MARKS: [&str; 7] = ["nsd_alloc:", "the device refused", "would pass the device memory cap", "would leave the card",
                              "a scratch buffer of", "OUT_OF_DEVICE_MEMORY", "out of device memory"];
    !err.contains("too long for") && MARKS.iter().any(|m| err.contains(m))
}

/// Whether the worker that sent this failed result is ended after it (a graceful exit: it unloads, its process and all
/// its memory go) so the next job on the card starts a fresh one - 2026-11-23: a B70 worker refused memory on every
/// clip after its 30th until it was unloaded by hand. A worker says so itself (`"recycle": true`); an older one's
/// error is read. A cancel never recycles.
fn recycle_after(ev: &Value) -> bool {
    ev["ok"] != true && ev["cancelled"] != true
        && (ev["recycle"] == true || ev["error"].as_str().is_some_and(allocation_failure))
}

/// The door's word: the cards a pin or hold has taken (a door that does not answer: none - the job waits where it lands,
/// as it did), and each card's free memory (gpu, MiB) as it last measured it (none: it does not
/// say - a door from before, or no door)
fn door_word(door: &str) -> (Vec<usize>, Vec<(usize, u64)>) {
    let Ok(v) = http::call_for(&http::Target::Tcp(door.to_string()), "GET", "/internal_api/video/blocked", None, 5) else { return (Vec::new(), Vec::new()) };
    let blocked = v["blocked"].as_array().map(|a| a.iter().filter_map(|g| g.as_u64()).map(|g| g as usize).collect()).unwrap_or_default();
    let free = v["cards"].as_array().into_iter().flatten()
        .filter_map(|c| Some((c["gpu"].as_u64()? as usize, c["free_mb"].as_u64()?))).collect();
    (blocked, free)
}

/// The activations a clip needs on its card beside its model (the worker's own wait before loading takes the same 8 GiB)
const CLIP_WORK_MB: u64 = 8 << 10;

/// The cards a job naming no GPU keeps off, while another free card can run it: those a pin or hold has (`blocked`), those
/// whose worker answered no_room for it, and those without room for it now by the door's measure - a card's free memory,
/// plus what this daemon's own worker there holds when that worker has another model (it goes for the job's), against
/// the job's model (unless the worker there has it) and the clip's work. 2026-11-26: a pi clip went to the B70 beside
/// ~7 GB of audio servers and was refused there while the B65 was empty.
/// `slots`: (gpu, the worker's model, MiB it holds); `free`: the door's (gpu, free MiB); `model_mb`: the job's model.
fn avoid_for(blocked: &[usize], no_room: &[usize], free: &[(usize, u64)], slots: &[(usize, Option<&str>, u64)], engine: &str, model_mb: u64) -> Vec<usize> {
    let mut avoid: Vec<usize> = blocked.iter().chain(no_room).copied().collect();
    for &(gpu, held, held_mb) in slots {
        let Some(&(_, f)) = free.iter().find(|(g, _)| *g == gpu) else { continue };
        let (room, need) = match held {
            Some(h) if h == engine => (f, CLIP_WORK_MB),
            Some(_) => (f + held_mb, model_mb + CLIP_WORK_MB),
            None => (f, model_mb + CLIP_WORK_MB),
        };
        if room < need && !avoid.contains(&gpu) {
            avoid.push(gpu);
        }
    }
    avoid
}

/// The marker of a worker's refusal for want of room now (the card shared with other work; crates/h3 budget::NO_ROOM)
const NO_ROOM: &str = "no_room:";

/// Whether a job a worker refused for want of room goes back in the queue for another card: it names no GPU, and some
/// served card has not refused it yet (else it fails - retryable for the studio and the platform)
fn requeue_no_room(err: &str, names_gpu: bool, refused_on: &[usize], served: &[usize]) -> bool {
    err.starts_with(NO_ROOM) && !names_gpu && served.iter().any(|g| !refused_on.contains(g))
}

/// The door's word on the chat model: held (answering or kept) unless it says otherwise; a door that does not answer
/// counts as held, as the door itself treats a switcher that does not answer. No door: not held.
fn chat_held(door: Option<&str>) -> bool {
    let Some(door) = door else { return false };
    match http::call_for(&http::Target::Tcp(door.to_string()), "GET", "/internal_api/chat/held", None, 15) {
        Ok(v) => v["held"] != false,
        Err(e) => {
            eprintln!("[daemon] the front door does not answer ({e}): the chat model counts as held");
            true
        }
    }
}

/// The switcher told to stop the chat model, unless it is held: the mode to restore later (`None`: nothing to restore)
fn stop_chat(door: Option<&str>, switcher: &str) -> std::result::Result<Option<String>, String> {
    if chat_held(door) {
        eprintln!("[daemon] the chat model is answering or kept: it stays, the job waits for room");
        return Ok(None);
    }
    let (host, path) = http::split_url(switcher)?;
    let cur = http::call(&http::Target::Tcp(host.clone()), "POST", &path, Some(&json!({})))?;
    let mode = cur.pointer("/result/mode").and_then(|m| m.as_str()).unwrap_or("none").to_string();
    if mode != "none" {
        http::call(&http::Target::Tcp(host), "POST", &path, Some(&json!({"mode": "none"})))?;
    }
    Ok(Some(mode))
}

/// An engine process and its event stream.
struct Proc {
    child: Child,
    stdin: ChildStdin,
    events: mpsc::Receiver<Value>,
    /// it holds a share of the hooks (lock file, the front end's model)
    shared: bool,
    /// the denoiser it loaded (an engine name)
    engine: String,
}

struct JobRec {
    id: u64,
    spec: Value,
    state: &'static str, // queued, running, done, failed, cancelled
    log: Vec<String>,
    result: Option<Value>,
    error: Option<String>,
    cancel: Arc<AtomicBool>,
    created: f64,
    started: Option<f64>,
    finished: Option<f64>,
    /// (done, total) as the job last reported it
    progress: Option<(u64, u64)>,
    /// the GPU it runs or ran on
    gpu: Option<usize>,
    /// cards whose worker answered "no_room" for it (the card shared with other work): it keeps off them while
    /// another card can run it
    no_room: Vec<usize>,
}

impl JobRec {
    fn summary(&self) -> Value {
        json!({"id": self.id, "kind": self.spec.get("kind"), "state": self.state, "created": self.created,
               "started": self.started, "finished": self.finished, "error": self.error,
               "progress": self.progress.map(|(d, t)| json!({"done": d, "total": t})),
               "gpu": self.gpu.or_else(|| self.wants_gpu()), "last": self.log.last()})
    }
    fn full(&self) -> Value {
        let mut v = self.summary();
        v["spec"] = self.spec.clone();
        v["log"] = json!(self.log);
        v["result"] = self.result.clone().unwrap_or(Value::Null);
        v
    }
    fn wants_gpu(&self) -> Option<usize> {
        self.spec.get("gpu").and_then(|g| g.as_u64()).map(|g| g as usize)
    }
}

impl Options {
    /// The denoiser checkpoint for an engine name (`None`: the default).
    fn engine_path(&self, name: Option<&str>) -> Option<(String, PathBuf)> {
        match name {
            None => Some((self.model_name.clone(), self.model.clone())),
            Some(n) if n == self.model_name => Some((self.model_name.clone(), self.model.clone())),
            Some(n) => self.engines.iter().find(|(e, _)| e == n).cloned(),
        }
    }
    /// The name of the engine a worker reported loading (its `model` path).
    fn engine_of_path(&self, model: Option<&Value>) -> Option<String> {
        // an engine's info names its model by id (minimax-h3-ref2va); an older one by its denoiser's path
        let v = model?.as_str()?;
        let names = self.engine_names();
        if names.iter().any(|n| n == v) {
            return Some(v.to_string());
        }
        let m = PathBuf::from(v);
        names.into_iter().find(|n| self.engine_path(Some(n)).is_some_and(|(_, p)| p == m))
    }
    fn engine_names(&self) -> Vec<String> {
        std::iter::once(self.model_name.clone()).chain(self.engines.iter().map(|(n, _)| n.clone())).collect()
    }
}

fn job_engine(spec: &Value) -> Option<&str> {
    spec.get("engine").and_then(|e| e.as_str())
}

/// One GPU and the engine process on it.
struct Slot {
    gpu: usize,
    name: String,
    pci: String,
    mem_gib: f64,
    shared: bool,
    engine: String, // unloaded, starting..., waiting for the GPU..., loading, loaded, unloading
    running: Option<u64>,
    last_active: Instant,
    /// when its engine finished loading, and the last clip on it since (its start, then its end; Unix seconds): the
    /// front door's timing fields
    loaded_at: Option<f64>,
    last_request_at: Option<f64>,
    /// its idle unload held off until then (POST /internal_api/engine/keep)
    keep_until: Option<Instant>,
    unload_requested: bool,
    info: Value,
    worker_pid: Option<u32>,
    /// the engine's last report: its GPU memory, the card's free memory
    stats: Value,
    /// the card's idle counter at the last status request: (when, idle ms)
    busy_sample: Option<(Instant, u64)>,
}

struct Shared {
    jobs: BTreeMap<u64, JobRec>,
    queue: VecDeque<u64>,
    next: u64,
    shutdown: bool,
    slots: Vec<Slot>,
}

/// The hooks are taken by the first engine on a shared GPU and given back after the last one.
#[derive(Default)]
struct Hooks {
    users: usize,
    saved_mode: Option<String>,
}

struct Daemon {
    /// the cards the front door says a pin or hold has taken (refreshed every 3 s; none without a door)
    blocked: Mutex<Vec<usize>>,
    /// each card's free memory by the door's last measure (gpu, MiB), refreshed with `blocked`
    card_free: Mutex<Vec<(usize, u64)>>,
    opts: Options,
    /// the GPUs `h3d gpus` found at start
    found: Vec<Value>,
    s: Mutex<Shared>,
    cv: Condvar,
    hooks: Mutex<Hooks>,
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

impl Daemon {
    fn log_job(&self, id: u64, line: String) {
        eprintln!("[job {id}] {line}");
        if let Some(j) = self.s.lock().unwrap().jobs.get_mut(&id) {
            j.log.push(line);
        }
    }

    fn set_engine(&self, k: usize, state: impl Into<String>) {
        let st = state.into();
        let mut s = self.s.lock().unwrap();
        eprintln!("[gpu {}] {st}", s.slots[k].gpu);
        s.slots[k].engine = st;
    }

    fn stopping(&self, cancel: &AtomicBool) -> bool {
        cancel.load(Ordering::Relaxed) || self.s.lock().unwrap().shutdown
    }

    /// The lock file: wait until it is absent or ours, then write our name into it.
    fn take_lock(&self, k: usize, cancel: &AtomicBool) -> Result<()> {
        let Some(path) = &self.opts.gpu_lock else { return Ok(()) };
        loop {
            match std::fs::read_to_string(path).ok() {
                Some(h) if !h.starts_with("sycl-h3 ") => {
                    self.set_engine(k, format!("waiting for the GPU lock (held: {})", h.trim()));
                    if self.stopping(cancel) {
                        return Err(Error("cancelled while waiting for the GPU lock".into()));
                    }
                    std::thread::sleep(Duration::from_secs(5));
                }
                _ => {
                    std::fs::write(path, format!("sycl-h3 {} engine loaded\n", now() as u64)).map_err(|e| Error(e.to_string()))?;
                    return Ok(());
                }
            }
        }
    }

    fn release_lock(&self) {
        if let Some(path) = &self.opts.gpu_lock {
            if std::fs::read_to_string(path).is_ok_and(|h| h.starts_with("sycl-h3 ")) {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    /// Asks the front end's model to stop, unless the door says it is held; returns the mode to restore later.
    fn switch_llm_off(&self) -> Result<Option<String>> {
        let Some(url) = &self.opts.llm_switcher else { return Ok(None) };
        stop_chat(self.opts.door.as_deref(), url).map_err(Error)
    }

    fn restore_llm(&self, mode: &Option<String>) {
        let (Some(url), Some(mode)) = (&self.opts.llm_switcher, mode) else { return };
        if mode == "none" {
            return;
        }
        match http::split_url(url).and_then(|(h, p)| http::call(&http::Target::Tcp(h), "POST", &p, Some(&json!({"mode": mode})))) {
            Ok(_) => eprintln!("[daemon] the front end's model {mode:?} restored"),
            Err(e) => eprintln!("[daemon] could not restore the front end's model {mode:?}: {e}"),
        }
    }

    /// The first engine on a shared GPU takes the lock and stops the front end's model - unless that model is
    /// answering or kept: then it stays and no mode is saved, the worker waits for room like one on any card (the door's
    /// video_room_loop stops the model when its keep ends; the 30-minute limit and waiting_for are the worker's), and
    /// nothing reloads afterwards. The lock is taken either way: it keeps the card's other users out, and neither the
    /// chat side nor its modes read it, so a chat model cannot wait on a job that waits on it.
    fn acquire_hooks(&self, k: usize, cancel: &AtomicBool) -> Result<()> {
        let mut h = self.hooks.lock().unwrap();
        if h.users == 0 {
            self.take_lock(k, cancel)?;
            match self.switch_llm_off() {
                Ok(m) => h.saved_mode = m,
                Err(e) => {
                    self.release_lock();
                    return Err(e);
                }
            }
        }
        h.users += 1;
        Ok(())
    }

    /// The last engine on a shared GPU gives them back.
    fn release_hooks(&self) {
        let mut h = self.hooks.lock().unwrap();
        h.users = h.users.saturating_sub(1);
        if h.users == 0 {
            let mode = h.saved_mode.take();
            self.restore_llm(&mode);
            self.release_lock();
        }
    }

    /// Hooks (cheap, no GPU) when the slot's GPU is shared, then the engine process on that GPU, which waits for the
    /// card's memory and loads.
    /// `held`: the slot's share of the hooks is still taken (a worker with another denoiser just ended).
    fn start_worker(&self, k: usize, cancel: &AtomicBool, engine: &str, held: bool) -> Result<Proc> {
        let (gpu, shared) = {
            let s = self.s.lock().unwrap();
            (s.slots[k].gpu, s.slots[k].shared)
        };
        let (engine, model) = self.opts.engine_path(Some(engine)).ok_or_else(|| Error(format!("no engine {engine:?}")))?;
        if shared && !held {
            self.acquire_hooks(k, cancel)?;
        }
        let _ = model; // the worker finds the file by the id
        let spawned = Command::new(program()?)
            .args(["video", "worker", "--gpu", &gpu.to_string(), "--model", &engine])
            .args(["--threads", &self.opts.threads.to_string()])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn();
        let mut child = match spawned {
            Ok(c) => c,
            Err(e) => {
                if shared {
                    self.release_hooks();
                }
                return Err(Error(format!("cannot start the engine process: {e}")));
            }
        };
        let (tx, events) = mpsc::channel();
        let out = child.stdout.take().unwrap();
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines() {
                let Ok(line) = line else { break };
                if let Ok(v) = serde_json::from_str::<Value>(&line) {
                    if tx.send(v).is_err() {
                        break;
                    }
                }
            }
        });
        let stdin = child.stdin.take().unwrap();
        self.set_engine(k, "starting the engine process");
        self.s.lock().unwrap().slots[k].worker_pid = Some(child.id());
        Ok(Proc { child, stdin, events, shared, engine })
    }

    /// What a worker said that is not about a job's result.
    fn engine_event(&self, k: usize, ev: &Value) {
        match ev["event"].as_str() {
            Some("engine") => {
                if let Some(st) = ev["state"].as_str() {
                    self.set_engine(k, st);
                }
            }
            Some("ready") => {
                {
                    let mut s = self.s.lock().unwrap();
                    let sl = &mut s.slots[k];
                    sl.info = ev["info"].clone();
                    // its idle countdown runs from the load (a clip running on it counts as a request from here)
                    sl.loaded_at = Some(now());
                    sl.last_request_at = None;
                    sl.last_active = Instant::now();
                }
                self.set_engine(k, "loaded");
            }
            Some("stats") => self.s.lock().unwrap().slots[k].stats = ev.clone(),
            Some("progress") => {
                if let (Some(id), Some(d), Some(t)) = (ev["job"].as_u64(), ev["done"].as_u64(), ev["total"].as_u64()) {
                    if let Some(j) = self.s.lock().unwrap().jobs.get_mut(&id) {
                        j.progress = Some((d, t));
                    }
                }
            }
            _ => {}
        }
    }

    /// After a worker ended (asked or not): the slot forgets it, the hooks get their share back (unless `keep`: another
    /// worker follows at once).
    fn worker_gone(&self, k: usize, p: Proc, keep: bool) {
        {
            let mut s = self.s.lock().unwrap();
            let sl = &mut s.slots[k];
            sl.info = Value::Null;
            sl.stats = Value::Null;
            sl.worker_pid = None;
            sl.loaded_at = None;
            sl.last_request_at = None;
        }
        self.set_engine(k, "unloaded");
        // the hooks last: the model switcher starts its model only once our status shows the card free (2026-10-05:
        // released first, the studio still saw this worker and left the chat model off until its idle watchdog)
        if p.shared && !keep {
            self.release_hooks();
        }
    }

    /// Ends a worker: asks it to exit (it finishes the kernel it is in, unloads, ends) and waits for it. Never a kill:
    /// a GPU process stopped mid-kernel can leave the driver stuck.
    fn stop_worker(&self, k: usize, proc: &mut Option<Proc>) {
        self.end_worker(k, proc, false);
    }

    fn end_worker(&self, k: usize, proc: &mut Option<Proc>, keep_hooks: bool) {
        let Some(mut p) = proc.take() else { return };
        self.set_engine(k, "unloading");
        let _ = writeln!(p.stdin, "{}", json!({"exit": true}));
        let _ = p.stdin.flush();
        while let Ok(ev) = p.events.recv() {
            self.engine_event(k, &ev);
        }
        let status = p.child.wait();
        eprintln!("[gpu {k}] the engine process ended ({})", status.map_or("unknown".into(), |s| s.to_string()));
        self.worker_gone(k, p, keep_hooks);
    }

    /// A worker that ended on its own (a crash): clean up after it.
    fn reap_if_dead(&self, k: usize, proc: &mut Option<Proc>) -> Option<String> {
        let status = proc.as_mut()?.child.try_wait().ok()??;
        let p = proc.take().unwrap();
        self.worker_gone(k, p, false);
        Some(format!("the engine process ended unexpectedly ({status})"))
    }

    /// Hands a job to the slot's worker and relays its events until the result.
    fn seats(s: &Shared) -> Vec<Seat> {
        s.slots.iter().map(|o| Seat { gpu: o.gpu, shared: o.shared, free: o.running.is_none() }).collect()
    }

    fn run_job(&self, k: usize, proc: &mut Option<Proc>, id: u64, spec: &Value, cancel: &AtomicBool) -> std::result::Result<Value, String> {
        let want = self.opts.engine_path(job_engine(spec)).map(|(n, _)| n).ok_or("no such engine")?;
        let mut held = false;
        if let Some(p) = proc.as_ref().filter(|p| p.engine != want) {
            self.log_job(id, format!("engine : the GPU holds {}; loading {want} instead", p.engine));
            held = p.shared;
            self.end_worker(k, proc, true);
        }
        if proc.is_none() {
            match self.start_worker(k, cancel, &want, held) {
                Ok(p) => *proc = Some(p),
                Err(e) => {
                    if held {
                        self.release_hooks();
                    }
                    return Err(e.0);
                }
            }
        }
        let p = proc.as_mut().unwrap();
        writeln!(p.stdin, "{}", json!({"job": id, "spec": spec})).map_err(|e| format!("the engine process does not listen: {e}"))?;
        let _ = p.stdin.flush();
        let mut cancel_sent = false;
        let mut cancel_at: Option<std::time::Instant> = None;
        loop {
            if cancel.load(Ordering::Relaxed) && !cancel_sent {
                let p = proc.as_mut().unwrap();
                let _ = writeln!(p.stdin, "{}", json!({"cancel": id}));
                let _ = p.stdin.flush();
                cancel_sent = true;
                cancel_at = Some(std::time::Instant::now());
            }
            if cancel_overdue(cancel_at.map(|t| t.elapsed().as_secs_f64()), CANCEL_GRACE_S) {
                self.log_job(id, format!("engine : no answer {CANCEL_GRACE_S:.0} s after the cancel (a hung kernel): killing the engine process"));
                if let Some(p) = proc.as_mut() {
                    let _ = p.child.kill();
                }
                self.end_worker(k, proc, false);
                return Err(format!("the engine process did not stop {CANCEL_GRACE_S:.0} s after the cancel and was killed"));
            }
            let ev = proc.as_ref().unwrap().events.recv_timeout(Duration::from_millis(200));
            match ev {
                Ok(ev) => match ev["event"].as_str() {
                    Some("log") => self.log_job(id, ev["line"].as_str().unwrap_or("").to_string()),
                    Some("result") if ev["job"].as_u64() == Some(id) => {
                        if recycle_after(&ev) {
                            self.log_job(id, "engine : the card refused memory - the engine process is recycled: it exits, the next job starts a fresh one"
                                .to_string());
                            self.end_worker(k, proc, false);
                        }
                        return if ev["ok"].as_bool() == Some(true) {
                            Ok(ev["value"].clone())
                        } else {
                            Err(ev["error"].as_str().unwrap_or("failed").to_string())
                        };
                    }
                    _ => {
                        if let Some(l) = ev["line"].as_str() {
                            self.log_job(id, l.to_string());
                        }
                        self.engine_event(k, &ev);
                    }
                },
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    let state = self.s.lock().unwrap().slots[k].engine.clone();
                    if cancel_ends_worker(cancel.load(Ordering::Relaxed), &state) {
                        self.end_worker(k, proc, false);
                        return Err("cancelled while it waited for room: nothing was loaded".to_string());
                    }
                    // still waiting for this card's memory, and a pin or hold has it: the worker has loaded nothing and
                    // leaves when asked (never a kill); another slot takes the job
                    let moving = !cancel_sent && spec.get("gpu").is_none() && {
                        let s = self.s.lock().unwrap();
                        let seats = Self::seats(&s);
                        should_move(seats[k], &seats, &self.blocked.lock().unwrap(), &s.slots[k].engine)
                    };
                    if moving {
                        self.log_job(id, "engine : a pin or hold has this card and another is free: moving there".to_string());
                        self.end_worker(k, proc, false);
                        return Err(MOVED.to_string());
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    // its output closed: it has ended or is ending
                    for _ in 0..600 {
                        if let Some(why) = self.reap_if_dead(k, proc) {
                            return Err(why);
                        }
                        std::thread::sleep(Duration::from_millis(200));
                    }
                    return Err("the engine process closed its output but did not end".into());
                }
            }
        }
    }

    /// The thread that keeps slot `k`: takes the jobs it may run, starts and ends its engine process.
    fn slot_thread(self: Arc<Self>, k: usize) {
        enum Next {
            Run(u64, Value, Arc<AtomicBool>),
            Unload,
            Tick,
            Exit,
        }
        let mut proc: Option<Proc> = None;
        loop {
            if let Some(why) = self.reap_if_dead(k, &mut proc) {
                eprintln!("[gpu {k}] {why}");
            }
            if let Some(p) = &proc {
                while let Ok(ev) = p.events.try_recv() {
                    self.engine_event(k, &ev);
                }
            }
            let next = {
                let mut s = self.s.lock().unwrap();
                loop {
                    if s.shutdown {
                        break Next::Exit;
                    }
                    if s.slots[k].unload_requested {
                        s.slots[k].unload_requested = false;
                        break Next::Unload;
                    }
                    let gpu = s.slots[k].gpu;
                    let seats = Self::seats(&s);
                    let blocked = self.blocked.lock().unwrap().clone();
                    let free = self.card_free.lock().unwrap().clone();
                    let slots: Vec<(usize, Option<String>, u64)> = s.slots.iter().map(|o| {
                        let held = self.opts.engine_of_path(o.info.get("model")).filter(|_| o.worker_pid.is_some());
                        (o.gpu, held, (o.stats["gib_in_use"].as_f64().unwrap_or(0.0) * 1024.0) as u64)
                    }).collect();
                    let slots: Vec<(usize, Option<&str>, u64)> = slots.iter().map(|(g, h, m)| (*g, h.as_deref(), *m)).collect();
                    let mine = s.queue.iter().position(|id| {
                        let j = &s.jobs[id];
                        match j.wants_gpu() {
                            Some(g) => g == gpu,
                            None => {
                                let engine = self.opts.engine_path(job_engine(&j.spec));
                                let model_mb = engine.as_ref().and_then(|(_, p)| std::fs::metadata(p).ok()).map_or(0, |m| m.len() >> 20);
                                let name = engine.map(|(n, _)| n).unwrap_or_default();
                                takes_unnamed(seats[k], &seats, &avoid_for(&blocked, &j.no_room, &free, &slots, &name, model_mb))
                            }
                        }
                    });
                    if let Some(pos) = mine {
                        let id = s.queue.remove(pos).unwrap();
                        let j = s.jobs.get_mut(&id).unwrap();
                        j.state = "running";
                        j.started = Some(now());
                        j.gpu = Some(gpu);
                        let (spec, cancel) = (j.spec.clone(), j.cancel.clone());
                        s.slots[k].running = Some(id);
                        s.slots[k].last_request_at = Some(now());
                        break Next::Run(id, spec, cancel);
                    }
                    let idle = s.slots[k].last_active.elapsed();
                    if let Some(limit) = self.opts.idle {
                        if proc.is_some() && idle_over(idle, limit, s.slots[k].keep_until) {
                            break Next::Unload;
                        }
                    }
                    let (guard, timeout) = self.cv.wait_timeout(s, Duration::from_secs(1)).unwrap();
                    s = guard;
                    if timeout.timed_out() && proc.is_some() {
                        break Next::Tick; // look at the process and drain its events
                    }
                }
            };
            match next {
                Next::Exit => {
                    self.stop_worker(k, &mut proc);
                    return;
                }
                Next::Unload => self.stop_worker(k, &mut proc),
                Next::Tick => {}
                Next::Run(id, spec, cancel) => {
                    let outcome = self.run_job(k, &mut proc, id, &spec, &cancel);
                    let mut s = self.s.lock().unwrap();
                    // refused for want of room now (the card shared): another card, while one has not refused it
                    let served: Vec<usize> = s.slots.iter().map(|o| o.gpu).collect();
                    let gpu = s.slots[k].gpu;
                    let room_again = outcome.as_ref().err().is_some_and(|e| {
                        let j = &s.jobs[&id];
                        let mut on = j.no_room.clone();
                        on.push(gpu);
                        !cancel.load(Ordering::Relaxed) && requeue_no_room(e, j.wants_gpu().is_some(), &on, &served)
                    });
                    if room_again {
                        let j = s.jobs.get_mut(&id).unwrap();
                        j.no_room.push(gpu);
                        j.log.push(format!("engine : GPU {gpu} is shared with other work right now (no room): back in the queue for another card"));
                    }
                    if room_again || outcome.as_ref().err().is_some_and(|e| e == MOVED) {
                        let j = s.jobs.get_mut(&id).unwrap();
                        j.state = "queued";
                        j.started = None;
                        j.gpu = None;
                        s.queue.push_front(id);
                        s.slots[k].running = None;
                        s.slots[k].last_active = Instant::now();
                        s.slots[k].last_request_at = Some(now());
                        self.cv.notify_all();
                        continue;
                    }
                    let j = s.jobs.get_mut(&id).unwrap();
                    j.finished = Some(now());
                    match outcome {
                        Ok(v) => {
                            j.state = "done";
                            if let Some((_, t)) = j.progress {
                                j.progress = Some((t, t)); // the last report is the start of the last step
                            }
                            j.result = Some(v);
                        }
                        Err(e) => {
                            j.state = if cancel.load(Ordering::Relaxed) { "cancelled" } else { "failed" };
                            j.error = Some(e);
                        }
                    }
                    eprintln!("[job {id}] {}", j.state);
                    s.slots[k].running = None;
                    s.slots[k].last_active = Instant::now();
                    s.slots[k].last_request_at = Some(now());
                    self.cv.notify_all();
                }
            }
        }
    }

    /// One request on the socket.
    fn route(&self, stream: &std::os::unix::net::UnixStream, req: http::Request) -> Result<()> {
        let (status, body) = match (req.path.strip_prefix("/internal_api/engine/"), req.json()) {
            (Some(rest), Ok(v)) => self.handle(&req.method, rest, v),
            (None, _) => (404, json!({"error": format!("no route {} {}", req.method, req.path)})),
            (_, Err(e)) => (400, json!({"error": e})),
        };
        http::respond(stream, status, &body);
        Ok(())
    }

    fn handle(&self, method: &str, path: &str, body: Value) -> (u16, Value) {
        let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
        let mut s = self.s.lock().unwrap();
        match (method, parts.as_slice()) {
            ("GET", ["status"]) => {
                let idle_limit = self.opts.idle;
                let mut gpus = Vec::new();
                for k in 0..s.slots.len() {
                    let running = s.slots[k].running.and_then(|r| s.jobs.get(&r)).map(|j| {
                        let mut v = j.summary();
                        v["elapsed_seconds"] = json!(j.started.map(|t| now() - t));
                        v
                    });
                    let sl = &mut s.slots[k];
                    let idle = sl.last_active.elapsed().as_secs();
                    let busy = gpu_busy(&sl.pci, &mut sl.busy_sample);
                    let unload_in = match (idle_limit, sl.worker_pid, sl.running) {
                        (Some(limit), Some(_), None) => Some(limit.as_secs().saturating_sub(idle)),
                        _ => None,
                    };
                    gpus.push(json!({
                        "gpu": sl.gpu, "name": sl.name, "pci": sl.pci, "mem_gib": sl.mem_gib, "shared": sl.shared,
                        "engine": sl.engine, "info": sl.info, "denoiser": self.opts.engine_of_path(sl.info.get("model")),
                        "worker": sl.worker_pid.map(|pid| json!({"pid": pid, "rss_gib": rss_gib(pid)})),
                        "busy_pct": busy, "engine_gib": sl.stats["gib_in_use"], "cap_gib": sl.stats["gib_cap"],
                        "card_free_gib": sl.stats["gib_free_card"], "running": running,
                        "idle_seconds": if sl.running.is_some() { 0 } else { idle }, "unload_in_seconds": unload_in,
                        "loaded_at": sl.loaded_at, "last_request_at": if sl.running.is_some() { Some(now()) } else { sl.last_request_at }}));
                }
                (200, json!({"version": crate::VERSION, "model": self.opts.model, "engines": self.opts.engine_names().iter().filter_map(|n| self.opts.engine_path(Some(n))).map(|(n, p)| json!({
                                 "name": n, "path": p, "gib": std::fs::metadata(&p).map_or(0.0, |m| m.len() as f64 / (1u64 << 30) as f64),
                                 "default": n == self.opts.model_name})).collect::<Vec<_>>(), "gpus": gpus,
                             "queued": s.queue.iter().collect::<Vec<_>>(),
                             "unload_after_idle_seconds": self.opts.idle.map(|d| d.as_secs())}))
            }
            ("GET", ["gpus"]) => {
                let served: Vec<usize> = s.slots.iter().map(|sl| sl.gpu).collect();
                let list: Vec<Value> = self
                    .found
                    .iter()
                    .map(|g| {
                        let mut g = g.clone();
                        g["served"] = json!(g["index"].as_u64().is_some_and(|i| served.contains(&(i as usize))));
                        g
                    })
                    .collect();
                (200, json!(list))
            }
            ("GET", ["jobs"]) => (200, json!(s.jobs.values().rev().map(JobRec::summary).collect::<Vec<_>>())),
            ("GET", ["jobs", id]) => match id.parse::<u64>().ok().and_then(|i| s.jobs.get(&i)) {
                Some(j) => (200, j.full()),
                None => (404, json!({"error": format!("no job {id}")})),
            },
            ("POST", ["jobs"]) => {
                if s.shutdown {
                    return (409, json!({"error": "the daemon is shutting down"}));
                }
                if body.get("kind").and_then(|k| k.as_str()).is_none() {
                    return (400, json!({"error": "a job needs a \"kind\" (bench-blocks, check-block, denoise, decode, encode, generate)"}));
                }
                if let Some(e) = body.get("engine") {
                    if !e.as_str().is_some_and(|e| self.opts.engine_path(Some(e)).is_some()) {
                        return (400, json!({"error": format!("\"engine\": {e} is not one this daemon has ({:?})", self.opts.engine_names())}));
                    }
                }
                if let Some(g) = body.get("gpu") {
                    let served: Vec<usize> = s.slots.iter().map(|sl| sl.gpu).collect();
                    if !g.as_u64().is_some_and(|g| served.contains(&(g as usize))) {
                        return (400, json!({"error": format!("\"gpu\": {g} is not one this daemon serves ({served:?})")}));
                    }
                }
                let id = s.next;
                s.next += 1;
                s.jobs.insert(id, JobRec { id, spec: body, state: "queued", log: Vec::new(), result: None, error: None,
                                           cancel: Arc::new(AtomicBool::new(false)), created: now(), started: None,
                                           finished: None, progress: None, gpu: None, no_room: Vec::new() });
                s.queue.push_back(id);
                self.cv.notify_all();
                (200, json!({"id": id}))
            }
            ("POST", ["jobs", id, "cancel"]) => {
                let Some(i) = id.parse::<u64>().ok() else { return (404, json!({"error": format!("no job {id}")})) };
                s.queue.retain(|q| *q != i);
                match s.jobs.get_mut(&i) {
                    Some(j) if j.state == "queued" => {
                        j.state = "cancelled";
                        j.finished = Some(now());
                        (200, json!({"id": i, "state": "cancelled"}))
                    }
                    Some(j) if j.state == "running" => {
                        j.cancel.store(true, Ordering::Relaxed);
                        (200, json!({"id": i, "state": "cancelling: it stops at the next block boundary"}))
                    }
                    Some(j) => (200, json!({"id": i, "state": j.state})),
                    None => (404, json!({"error": format!("no job {i}")})),
                }
            }
            ("POST", ["jobs", id, "remove"]) => {
                let Some(i) = id.parse::<u64>().ok() else { return (404, json!({"error": format!("no job {id}")})) };
                match s.jobs.get(&i).map(|j| j.state) {
                    None => (404, json!({"error": format!("no job {i}")})),
                    Some("running") => (409, json!({"error": format!("job {i} is running: stop it first")})),
                    Some(_) => {
                        s.queue.retain(|q| *q != i);
                        s.jobs.remove(&i);
                        (200, json!({"id": i, "removed": true}))
                    }
                }
            }
            ("POST", ["keep"]) => {
                let want = body.get("gpu").and_then(|g| g.as_u64()).map(|g| g as usize);
                let until = Instant::now() + Duration::from_secs_f64(body.get("seconds").and_then(|x| x.as_f64()).unwrap_or(0.0).clamp(0.0, 86400.0));
                let hit: Vec<usize> = s.slots.iter_mut().filter(|sl| want.is_none_or(|g| g == sl.gpu)).map(|sl| {
                    sl.keep_until = Some(until);
                    sl.gpu
                }).collect();
                if hit.is_empty() {
                    (400, json!({"error": "no such GPU served"}))
                } else {
                    (200, json!({"kept": hit}))
                }
            }
            ("POST", ["unload"]) => {
                let want = body.get("gpu").and_then(|g| g.as_u64()).map(|g| g as usize);
                let mut hit = Vec::new();
                for sl in s.slots.iter_mut().filter(|sl| want.is_none_or(|g| g == sl.gpu)) {
                    sl.unload_requested = true;
                    hit.push(json!({"gpu": sl.gpu, "unload": if sl.running.is_some() { "after the running job" } else { "now" }}));
                }
                self.cv.notify_all();
                if hit.is_empty() {
                    (400, json!({"error": "no such GPU served"}))
                } else {
                    (200, json!({"unload": hit}))
                }
            }
            ("POST", ["shutdown"]) => {
                s.shutdown = true;
                for id in std::mem::take(&mut s.queue) {
                    if let Some(j) = s.jobs.get_mut(&id) {
                        j.state = "cancelled";
                    }
                }
                let running: Vec<u64> = s.slots.iter().filter_map(|sl| sl.running).collect();
                for r in running {
                    s.jobs[&r].cancel.store(true, Ordering::Relaxed);
                }
                self.cv.notify_all();
                (200, json!({"shutdown": "running jobs stop at their next block boundary, then the engines unload"}))
            }
            _ => (404, json!({"error": format!("no route {method} /internal_api/engine/{path}")})),
        }
    }
}

/// This program, to start workers with: the path it was started by (a rebuild renames a new binary over it, which the
/// next worker then runs; `current_exe` would name the replaced file, deleted - "No such file or directory")
fn program() -> Result<PathBuf> {
    match std::env::args_os().next().map(PathBuf::from) {
        Some(p) if p.is_absolute() && p.exists() => Ok(p),
        _ => std::env::current_exe().map_err(|e| Error(e.to_string())),
    }
}

/// The GPUs there are, asked of a short-lived `nextsycl video gpus --json` (the daemon itself does not start the GPU
/// runtime)
fn list_gpus() -> Result<Vec<Value>> {
    let out = Command::new(program()?).args(["video", "gpus", "--json"]).stderr(Stdio::inherit()).output().map_err(|e| Error(e.to_string()))?;
    if !out.status.success() {
        return Err(Error("cannot list the GPUs (nextsycl video gpus failed)".into()));
    }
    let v: Value = serde_json::from_slice(&out.stdout).map_err(|e| Error(format!("nextsycl video gpus: {e}")))?;
    Ok(v.as_array().cloned().unwrap_or_default())
}

pub fn serve(opts: Options) -> Result<()> {
    for (name, path) in std::iter::once((&opts.model_name, &opts.model)).chain(opts.engines.iter().map(|(n, p)| (n, p))) {
        if !path.exists() {
            return Err(Error(format!("{}: no such file (model {name})", path.display())));
        }
    }
    let found = list_gpus().unwrap_or_else(|e| {
        eprintln!("[daemon] {e}: serving GPU 0 blind");
        vec![json!({"index": 0, "name": "?", "mem_gib": 0.0, "pci": ""})]
    });
    let indices: Vec<usize> = match &opts.gpus {
        Some(g) => g.clone(),
        None => found.iter().filter_map(|g| g["index"].as_u64()).map(|i| i as usize).collect(),
    };
    if indices.is_empty() {
        return Err(Error("no GPU to serve".into()));
    }
    let hooks = opts.gpu_lock.is_some() || opts.llm_switcher.is_some();
    let mut slots = Vec::new();
    for g in &indices {
        let Some(info) = found.iter().find(|f| f["index"].as_u64() == Some(*g as u64)) else {
            return Err(Error(format!("--gpu {g}: there is no GPU {g} ({} found; see `nextsycl video gpus`)", found.len())));
        };
        let shared = hooks && opts.shared_gpus.as_ref().is_none_or(|s| s.contains(g));
        slots.push(Slot {
            gpu: *g,
            name: info["name"].as_str().unwrap_or("?").to_string(),
            pci: info["pci"].as_str().unwrap_or("").to_string(),
            mem_gib: info["mem_gib"].as_f64().unwrap_or(0.0),
            shared,
            engine: "unloaded".into(),
            running: None,
            last_active: Instant::now(),
            loaded_at: None,
            last_request_at: None,
            keep_until: None,
            unload_requested: false,
            info: Value::Null,
            worker_pid: None,
            stats: Value::Null,
            busy_sample: None,
        });
    }
    // a socket left by a daemon that did not end cleanly would make bind fail; one that answers means another daemon
    if opts.socket.exists() {
        if std::os::unix::net::UnixStream::connect(&opts.socket).is_ok() {
            return Err(Error(format!("{}: another daemon answers there", opts.socket.display())));
        }
        std::fs::remove_file(&opts.socket).map_err(|e| Error(e.to_string()))?;
    }
    let listener = UnixListener::bind(&opts.socket).map_err(|e| Error(format!("cannot listen on {}: {e}", opts.socket.display())))?;
    eprintln!("nextsycl video daemon {} on {} - model {} (loaded on the first job){}", crate::VERSION, opts.socket.display(), opts.model_name,
              opts.idle.map_or(String::new(), |d| format!(", unloaded after {} s idle", d.as_secs())));
    for (name, path) in &opts.engines {
        eprintln!("  model {name}: {}", path.display());
    }
    for sl in &slots {
        eprintln!("  GPU {}: {} ({:.0} GiB{}){}", sl.gpu, sl.name, sl.mem_gib,
                  if sl.pci.is_empty() { String::new() } else { format!(", {}", sl.pci) },
                  if sl.shared { " - shared: lock file / model switch before loading" } else { "" });
    }
    let n = slots.len();
    let socket = opts.socket.clone();
    let d = Arc::new(Daemon {
        blocked: Mutex::new(Vec::new()),
        card_free: Mutex::new(Vec::new()),
        opts,
        found,
        s: Mutex::new(Shared { jobs: BTreeMap::new(), queue: VecDeque::new(), next: 1, shutdown: false, slots }),
        cv: Condvar::new(),
        hooks: Mutex::new(Hooks::default()),
    });
    if let Some(door) = d.opts.door.clone() {
        let me = d.clone();
        std::thread::spawn(move || loop {
            let (now_blocked, free) = door_word(&door);
            *me.blocked.lock().unwrap() = now_blocked;
            *me.card_free.lock().unwrap() = free;
            me.cv.notify_all();
            std::thread::sleep(Duration::from_secs(3));
        });
    }
    let threads: Vec<_> = (0..n)
        .map(|k| {
            let d = d.clone();
            std::thread::spawn(move || d.slot_thread(k))
        })
        .collect();
    // SIGTERM (podman stop) -> the same as POST /shutdown
    signals::install();
    listener.set_nonblocking(true).map_err(|e| Error(e.to_string()))?;
    loop {
        if signals::terminated() {
            let mut s = d.s.lock().unwrap();
            if !s.shutdown {
                eprintln!("[daemon] terminate signal: shutting down");
                s.shutdown = true;
                let running: Vec<u64> = s.slots.iter().filter_map(|sl| sl.running).collect();
                for r in running {
                    s.jobs[&r].cancel.store(true, Ordering::Relaxed);
                }
                d.cv.notify_all();
            }
        }
        if threads.iter().all(|t| t.is_finished()) {
            break;
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let d = d.clone();
                std::thread::spawn(move || {
                    let _ = stream.set_nonblocking(false);
                    match http::read_request(&stream) {
                        Ok(req) => {
                            if let Err(e) = d.route(&stream, req) {
                                http::respond(&stream, 500, &json!({"error": e.0}));
                            }
                        }
                        Err(e) => http::respond(&stream, 400, &json!({"error": e})),
                    }
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => eprintln!("[daemon] accept: {e}"),
        }
    }
    for t in threads {
        let _ = t.join();
    }
    let _ = std::fs::remove_file(&socket);
    eprintln!("[daemon] stopped");
    Ok(())
}

/// A card's compute-engine busy share since the last call, from the xe driver's idle counter (the whole card, every
/// process): 100 - (idle ms gained) / (wall ms passed). The card is found by its PCI address; the counter is the one
/// the driver names "gt<N>-rc" (render/compute; the media engine's "-mc" is left out). None when there is no such
/// counter, and on the first call.
fn gpu_busy(pci: &str, last: &mut Option<(Instant, u64)>) -> Option<f64> {
    let tile = if pci.is_empty() {
        // no address: the first card (right on a one-GPU machine)
        std::fs::read_dir("/sys/class/drm")
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("card") && !n.to_string_lossy().contains('-')))
            .map(|p| p.join("device/tile0"))
            .find(|t| t.exists())?
    } else {
        PathBuf::from(format!("/sys/bus/pci/devices/{pci}/tile0"))
    };
    let idle: u64 = std::fs::read_dir(&tile)
        .ok()?
        .flatten()
        .map(|gt| gt.path().join("gtidle"))
        .filter(|g| std::fs::read_to_string(g.join("name")).is_ok_and(|n| n.trim().ends_with("-rc")))
        .filter_map(|g| std::fs::read_to_string(g.join("idle_residency_ms")).ok())
        .filter_map(|v| v.trim().parse::<u64>().ok())
        .next()?;
    let now = Instant::now();
    let out = last.map(|(t, i)| {
        let wall = now.duration_since(t).as_secs_f64() * 1e3;
        (100.0 - idle.saturating_sub(i) as f64 / wall.max(1.0) * 100.0).clamp(0.0, 100.0)
    });
    *last = Some((now, idle));
    out
}

/// A process's resident memory, from /proc.
fn rss_gib(pid: u32) -> Option<f64> {
    let st = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let kb: f64 = st.lines().find(|l| l.starts_with("VmRSS:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / (1024.0 * 1024.0))
}

#[cfg(test)]
mod chat_hook_tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    fn seat(gpu: usize, shared: bool, free: bool) -> Seat {
        Seat { gpu, shared, free }
    }

    #[test]
    fn a_clip_goes_to_the_card_with_room_for_it() {
        // 2026-11-26: GPU 0 (B70, unshared) held its worker with another model (20 GiB) and ~7 GB of audio servers, 5 GiB
        // free; GPU 1 (B65, shared) empty. A pi clip (its model 19.5 GiB) went to GPU 0 and was refused
        let s = [seat(0, false, true), seat(1, true, true)];
        let slots = [(0, Some("minimax-h3"), 20 * 1024), (1, None, 0)];
        let free = [(0, 5 * 1024), (1, 31 * 1024)];
        let avoid = avoid_for(&[], &[], &free, &slots, "minimax-h3-pi-2step", 19_968);
        assert_eq!(avoid, vec![0], "GPU 0 has 25 GiB with its worker gone, 27.5 needed");
        assert!(!takes_unnamed(s[0], &s, &avoid), "the unshared card leaves it to the one with room");
        assert!(takes_unnamed(s[1], &s, &avoid), "the empty shared card takes it");
        // the worker there holds the job's model: 5 GiB free is under the clip's 8 GiB of work - still the other card
        let same = [(0, Some("minimax-h3-pi-2step"), 20 * 1024), (1, None, 0)];
        assert_eq!(avoid_for(&[], &[], &free, &same, "minimax-h3-pi-2step", 19_968), vec![0]);
        // room on both: the old order (an unshared card first)
        let roomy = [(0, 12 * 1024), (1, 31 * 1024)];
        let avoid = avoid_for(&[], &[], &roomy, &same, "minimax-h3-pi-2step", 19_968);
        assert!(avoid.is_empty());
        assert!(takes_unnamed(s[0], &s, &avoid) && !takes_unnamed(s[1], &s, &avoid));
        // no room anywhere: as if none were short (the job waits on one, as before)
        let tight = [(0, 2 * 1024), (1, 2 * 1024)];
        let avoid = avoid_for(&[], &[], &tight, &slots, "minimax-h3-pi-2step", 19_968);
        assert_eq!(avoid, vec![0, 1]);
        assert!(takes_unnamed(s[0], &s, &avoid));
        // a door that does not say: nothing is avoided for room
        assert!(avoid_for(&[], &[], &[], &slots, "x", 19_968).is_empty());
        // a card whose worker answered no_room for this job is kept off too
        assert_eq!(avoid_for(&[], &[0], &roomy, &same, "minimax-h3-pi-2step", 19_968), vec![0]);
    }

    #[test]
    fn a_no_room_refusal_goes_to_another_card_once_each() {
        let e = "no_room: the card is shared with other work right now (7.0 GiB of it held outside this engine): ...";
        assert!(requeue_no_room(e, false, &[0], &[0, 1]), "GPU 1 has not refused it");
        assert!(!requeue_no_room(e, false, &[0, 1], &[0, 1]), "every card refused it: it fails (retryable)");
        assert!(!requeue_no_room(e, true, &[0], &[0, 1]), "a job naming its card stays on it");
        assert!(!requeue_no_room("124 frames ... are too long for this card", false, &[0], &[0, 1]), "too_long is not requeued");
        assert!(!allocation_failure(e), "not a memory refusal: the worker is kept");
    }

    #[test]
    fn a_worker_the_card_refused_memory_is_recycled() {
        // 2026-11-23's errors, as an older worker sent them (no flag): every one recycles
        for e in ["nsd_alloc: the device refused 28 MiB", "nsd_alloc: the device refused 2281 MiB",
                  "nsd_alloc: 2066 MiB would pass the device memory cap (28000 of 30700 MiB in use)",
                  "nsd_alloc: 224 MiB would leave the card 1200 MiB free, under the 1536 MiB kept free (20000 MiB in this engine's book)",
                  "a scratch buffer of 900 MiB would pass the device memory cap (29000 of 30700 MiB in use)",
                  "allocating 100 bytes on B70: UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"] {
            assert!(allocation_failure(e), "{e}");
            assert!(recycle_after(&json!({"event": "result", "job": 1, "ok": false, "error": e})), "{e}");
        }
        // the worker's own word
        assert!(recycle_after(&json!({"event": "result", "job": 1, "ok": false, "error": "anything", "recycle": true})));
        // a clip refused up front as too long: a fresh worker cannot run it either - the worker stays
        let long = "328 frames at 832x480 are too long for this card: the clip needs about 12.1 GiB, 9.8 GiB can be had; at most 260 frames (10.8 s) fit";
        assert!(!allocation_failure(long));
        assert!(!recycle_after(&json!({"event": "result", "job": 1, "ok": false, "error": long})));
        // other failures, a success, a cancel: the worker stays
        assert!(!recycle_after(&json!({"event": "result", "job": 1, "ok": false, "error": "ref_images: no such file"})));
        assert!(!recycle_after(&json!({"event": "result", "job": 1, "ok": true, "value": {}})));
        assert!(!recycle_after(&json!({"event": "result", "job": 1, "ok": false, "error": "nsd_alloc: the device refused 28 MiB", "cancelled": true})));
        assert!(!recycle_after(&json!({"event": "result", "job": 1, "ok": false, "error": "cancelled", "recycle": false})));
    }

    #[test]
    fn a_job_naming_no_gpu_keeps_off_a_card_a_pin_has_while_another_is_free() {
        // the live case: GPU 0 taken by a pin and a hold, GPU 1 empty, both shared
        let s = [seat(0, true, true), seat(1, true, true)];
        assert!(!takes_unnamed(s[0], &s, &[0]), "the blocked card leaves it");
        assert!(takes_unnamed(s[1], &s, &[0]), "the free card takes it");
        // nothing blocked: first come, as before
        assert!(takes_unnamed(s[0], &s, &[]) && takes_unnamed(s[1], &s, &[]));
        // every card blocked, or the other busy: it waits where it lands
        assert!(takes_unnamed(s[0], &s, &[0, 1]));
        assert!(takes_unnamed(s[0], &[seat(0, true, true), seat(1, true, false)], &[0]));
    }

    #[test]
    fn the_shared_preference_stands_and_cannot_starve_a_job() {
        let s = [seat(0, false, true), seat(1, true, true)];
        assert!(takes_unnamed(s[0], &s, &[]) && !takes_unnamed(s[1], &s, &[]), "a free unshared card first");
        // the unshared card blocked: the shared one takes it, or neither would
        assert!(!takes_unnamed(s[0], &s, &[0]) && takes_unnamed(s[1], &s, &[0]));
        // the shared card blocked (a chat model held there, say): the unshared one
        assert!(takes_unnamed(s[0], &s, &[1]) && !takes_unnamed(s[1], &s, &[1]));
    }

    #[test]
    fn a_job_waiting_for_memory_moves_only_off_a_blocked_card_to_a_free_one() {
        let waiting = "waiting for the GPU: 24.8 GiB free, 27.5 GiB needed";
        let s = [seat(0, true, false), seat(1, true, true)];
        assert!(should_move(s[0], &s, &[0], waiting));
        assert!(!should_move(s[0], &s, &[], waiting), "not blocked: it waits, idle holders are going");
        assert!(!should_move(s[0], &s, &[0, 1], waiting), "nowhere better");
        assert!(!should_move(s[0], &[seat(0, true, false), seat(1, true, false)], &[0], waiting), "the other is busy");
        assert!(!should_move(s[0], &s, &[0], "loading"), "memory on the card: it stays");
        assert!(!should_move(s[0], &s, &[0], "waiting for the GPU lock (held: x)"), "not this wait");
    }

    #[test]
    fn a_cancel_nobody_answers_gets_the_worker_killed() {
        assert!(!cancel_overdue(None, CANCEL_GRACE_S), "no cancel sent: nothing to wait for");
        assert!(!cancel_overdue(Some(5.0), CANCEL_GRACE_S), "a block boundary is seconds away");
        assert!(!cancel_overdue(Some(CANCEL_GRACE_S), CANCEL_GRACE_S), "at the grace, not past it");
        assert!(cancel_overdue(Some(CANCEL_GRACE_S + 0.1), CANCEL_GRACE_S), "past it: hung");
    }

    #[test]
    fn a_cancel_ends_a_worker_that_has_loaded_nothing_and_no_other() {
        let waiting = "waiting for the GPU: 27.4 GiB free, 27.5 GiB needed";
        assert!(cancel_ends_worker(true, waiting));
        assert!(cancel_ends_worker(true, "starting the engine process"));
        assert!(!cancel_ends_worker(false, waiting), "not cancelled: it waits");
        for s in ["loading", "loaded", "waiting for the GPU lock (held: x)"] {
            assert!(!cancel_ends_worker(true, s), "{s}: the worker takes the cancel itself");
        }
    }

    #[test]
    fn the_doors_word_on_blocked_cards_and_its_silence() {
        let (door, _) = fake(r#"{"blocked":[0]}"#);
        assert_eq!(door_word(&door), (vec![0], vec![]), "a door from before says no card's memory");
        assert_eq!(door_word(&closed_port()), (vec![], vec![]), "a silent door blocks nothing");
        let (door, _) = fake(r#"{"blocked":[],"cards":[{"gpu":0,"free_mb":5120,"total_mb":32768},{"gpu":1,"free_mb":31000,"total_mb":32768}]}"#);
        assert_eq!(door_word(&door), (vec![], vec![(0, 5120), (1, 31000)]));
    }

    #[test]
    fn a_kept_worker_outlasts_its_idle_limit() {
        let (idle, limit) = (Duration::from_secs(700), Duration::from_secs(600));
        assert!(idle_over(idle, limit, None), "nothing keeps it");
        assert!(!idle_over(Duration::from_secs(10), limit, None), "not idle long enough");
        assert!(!idle_over(idle, limit, Some(Instant::now() + Duration::from_secs(60))), "kept");
        assert!(idle_over(idle, limit, Some(Instant::now() - Duration::from_secs(1))), "the keep is over");
    }

    /// A one-answer-to-everything server; the requests it was sent
    fn fake(answer: &'static str) -> (String, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let got = seen.clone();
        std::thread::spawn(move || {
            for mut c in l.incoming().flatten() {
                let mut b = [0u8; 4096];
                let mut n = c.read(&mut b).unwrap_or(0);
                // the body may come after the head
                std::thread::sleep(Duration::from_millis(20));
                c.set_nonblocking(true).ok();
                n += c.read(&mut b[n..]).unwrap_or(0);
                c.set_nonblocking(false).ok();
                got.lock().unwrap().push(String::from_utf8_lossy(&b[..n]).to_string());
                let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}", answer.len());
            }
        });
        (addr, seen)
    }

    fn closed_port() -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().to_string()
    }

    const UP: &str = r#"{"result":{"mode":"chat-a"}}"#;

    #[test]
    fn held_chat_is_not_told_and_nothing_is_saved() {
        let (door, _) = fake(r#"{"held":true}"#);
        let (sw, seen) = fake(UP);
        assert_eq!(stop_chat(Some(&door), &format!("http://{sw}/internal_api/studio/llm.mode")), Ok(None));
        assert!(seen.lock().unwrap().is_empty());
    }

    #[test]
    fn chat_not_held_is_stopped_and_its_mode_saved() {
        let (door, _) = fake(r#"{"held":false}"#);
        let (sw, seen) = fake(UP);
        assert_eq!(stop_chat(Some(&door), &format!("http://{sw}/internal_api/studio/llm.mode")), Ok(Some("chat-a".to_string())));
        assert!(seen.lock().unwrap().iter().any(|b| b.contains(r#""mode":"none""#)));
    }

    #[test]
    fn a_silent_door_counts_as_held() {
        let (sw, seen) = fake(UP);
        assert_eq!(stop_chat(Some(&closed_port()), &format!("http://{sw}/internal_api/studio/llm.mode")), Ok(None));
        assert!(seen.lock().unwrap().is_empty());
        // and an answer that does not say
        let (door, _) = fake(r#"{}"#);
        assert!(chat_held(Some(&door)));
    }

    #[test]
    fn without_a_door_the_switcher_is_told_as_ever() {
        let (sw, seen) = fake(UP);
        assert_eq!(stop_chat(None, &format!("http://{sw}/internal_api/studio/llm.mode")), Ok(Some("chat-a".to_string())));
        assert!(seen.lock().unwrap().iter().any(|b| b.contains(r#""mode":"none""#)));
    }
}
