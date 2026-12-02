//! The daemon's routes (`/internal_api/engine/...` on its Unix socket; the studio and the front door call them): its
//! table (rpcgen `#[route]`), what it dispatches by and what docs/api/video-engine.openapi.yml lists. A job's spec is
//! the engine's open object (`Given`: read as it came); the status and the jobs are untyped still.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use rpcgen::{route, routes, Rpc, Untyped};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::{gpu_busy, now, rss_gib, Daemon, JobRec};
use crate::page::{Cx, Fail, Given};

/// A job by its id
#[derive(Serialize, Deserialize, Rpc)]
pub struct JobRef {
    /// the id POST /internal_api/engine/jobs answered
    pub id: String,
}

/// A job to run: its kind and the kind's own keys
#[derive(Serialize, Deserialize, Rpc)]
pub struct JobSpec {
    /// bench-blocks, check-block, denoise, decode, encode, generate
    pub kind: String,
    /// a model this daemon has (its --engine ids); none: its --model
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// the GPU it must run on (one this daemon serves); none: the first free
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<i64>,
    /// the kind's own keys, as the studio sends them
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// A job queued
#[derive(Serialize, Deserialize, Rpc)]
pub struct Queued {
    pub id: i64,
}

/// What a cancel did to a job: its state now (or "cancelling: ..." while a running one reaches its next block)
#[derive(Serialize, Deserialize, Rpc)]
pub struct JobStateNow {
    pub id: i64,
    pub state: String,
}

/// A job forgotten
#[derive(Serialize, Deserialize, Rpc)]
pub struct Removed {
    pub id: i64,
    pub removed: bool,
}

/// Which GPU (none: every one)
#[derive(Serialize, Deserialize, Rpc)]
pub struct GpuReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<i64>,
}

/// Which GPU's idle unload to hold off (none: every one) and for how long (0 ends it; at most a day)
#[derive(Serialize, Deserialize, Rpc)]
pub struct KeepReq {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
}

/// The GPUs kept
#[derive(Serialize, Deserialize, Rpc)]
pub struct Kept {
    pub kept: Vec<i64>,
}

/// An unload asked of one GPU
#[derive(Serialize, Deserialize, Rpc)]
pub struct Unloading {
    pub gpu: i64,
    /// now, or after the running job
    pub unload: String,
}

/// The unloads asked
#[derive(Serialize, Deserialize, Rpc)]
pub struct Unloads {
    pub unload: Vec<Unloading>,
}

/// The daemon stopping
#[derive(Serialize, Deserialize, Rpc)]
pub struct ShuttingDown {
    pub shutdown: String,
}

fn no_job(id: impl std::fmt::Display) -> Fail {
    (404, format!("no job {id}"))
}

/// The daemon: its engines, every GPU slot (engine state, process, memory, busy, its job, idle and unload seconds, when its engine loaded and the last clip), the queue
#[route(get = "/internal_api/engine/status", tags = "engine")]
fn status(d: &Daemon, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let mut s = d.s.lock().unwrap();
    let idle_limit = d.opts.idle;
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
            "engine": sl.engine, "info": sl.info, "denoiser": d.opts.engine_of_path(sl.info.get("model")),
            "worker": sl.worker_pid.map(|pid| json!({"pid": pid, "rss_gib": rss_gib(pid)})),
            "busy_pct": busy, "engine_gib": sl.stats["gib_in_use"], "cap_gib": sl.stats["gib_cap"],
            "card_free_gib": sl.stats["gib_free_card"], "running": running,
            "idle_seconds": if sl.running.is_some() { 0 } else { idle }, "unload_in_seconds": unload_in,
            "loaded_at": sl.loaded_at, "last_request_at": if sl.running.is_some() { Some(now()) } else { sl.last_request_at }}));
    }
    Ok(Untyped(json!({"version": crate::VERSION, "model": d.opts.model, "engines": d.opts.engine_names().iter().filter_map(|n| d.opts.engine_path(Some(n))).map(|(n, p)| json!({
                         "name": n, "path": p, "gib": std::fs::metadata(&p).map_or(0.0, |m| m.len() as f64 / (1u64 << 30) as f64),
                         "default": n == d.opts.model_name})).collect::<Vec<_>>(), "gpus": gpus,
                     "queued": s.queue.iter().collect::<Vec<_>>(),
                     "unload_after_idle_seconds": d.opts.idle.map(|d| d.as_secs())})))
}

/// The GPUs there are (found at start), each with whether the daemon serves it
#[route(get = "/internal_api/engine/gpus", tags = "engine")]
fn gpus(d: &Daemon, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let s = d.s.lock().unwrap();
    let served: Vec<usize> = s.slots.iter().map(|sl| sl.gpu).collect();
    let list: Vec<Value> = d
        .found
        .iter()
        .map(|g| {
            let mut g = g.clone();
            g["served"] = json!(g["index"].as_u64().is_some_and(|i| served.contains(&(i as usize))));
            g
        })
        .collect();
    Ok(Untyped(json!(list)))
}

/// Every job, newest first, without logs
#[route(get = "/internal_api/engine/jobs", tags = "engine")]
fn jobs(d: &Daemon, _cx: &mut Cx) -> Result<Untyped, Fail> {
    let s = d.s.lock().unwrap();
    Ok(Untyped(json!(s.jobs.values().rev().map(JobRec::summary).collect::<Vec<_>>())))
}

/// One job with its log and result
#[route(get = "/internal_api/engine/jobs/{id}", tags = "engine")]
fn job(d: &Daemon, _cx: &mut Cx, req: JobRef) -> Result<Untyped, Fail> {
    let s = d.s.lock().unwrap();
    match req.id.parse::<u64>().ok().and_then(|i| s.jobs.get(&i)) {
        Some(j) => Ok(Untyped(j.full())),
        None => Err(no_job(&req.id)),
    }
}

/// A job queued: it runs on whichever GPU slot is free (or the one it names), in the order jobs came
#[route(post = "/internal_api/engine/jobs", tags = "engine")]
fn submit(d: &Daemon, _cx: &mut Cx, req: Given<JobSpec>) -> Result<Queued, Fail> {
    let body = req.0;
    let mut s = d.s.lock().unwrap();
    if s.shutdown {
        return Err((409, "the daemon is shutting down".into()));
    }
    if body.get("kind").and_then(|k| k.as_str()).is_none() {
        return Err((400, "a job needs a \"kind\" (bench-blocks, check-block, denoise, decode, encode, generate)".into()));
    }
    if let Some(e) = body.get("engine") {
        if !e.as_str().is_some_and(|e| d.opts.engine_path(Some(e)).is_some()) {
            return Err((400, format!("\"engine\": {e} is not one this daemon has ({:?})", d.opts.engine_names())));
        }
    }
    if let Some(g) = body.get("gpu") {
        let served: Vec<usize> = s.slots.iter().map(|sl| sl.gpu).collect();
        if !g.as_u64().is_some_and(|g| served.contains(&(g as usize))) {
            return Err((400, format!("\"gpu\": {g} is not one this daemon serves ({served:?})")));
        }
    }
    let id = s.next;
    s.next += 1;
    s.jobs.insert(id, JobRec { id, spec: body, state: "queued", log: Vec::new(), result: None, error: None,
                               cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)), created: now(), started: None,
                               finished: None, progress: None, gpu: None, no_room: Vec::new() });
    s.queue.push_back(id);
    d.cv.notify_all();
    Ok(Queued { id: id as i64 })
}

/// Stops a job: a queued one at once, a running one at its next block boundary (a worker that has not answered 180 s later is hung in a kernel: the daemon kills it)
#[route(post = "/internal_api/engine/jobs/{id}/cancel", tags = "engine", body = "none")]
fn cancel(d: &Daemon, _cx: &mut Cx, req: JobRef) -> Result<JobStateNow, Fail> {
    let Some(i) = req.id.parse::<u64>().ok() else { return Err(no_job(&req.id)) };
    let mut s = d.s.lock().unwrap();
    s.queue.retain(|q| *q != i);
    let id = i as i64;
    match s.jobs.get_mut(&i) {
        Some(j) if j.state == "queued" => {
            j.state = "cancelled";
            j.finished = Some(now());
            Ok(JobStateNow { id, state: "cancelled".into() })
        }
        Some(j) if j.state == "running" => {
            j.cancel.store(true, Ordering::Relaxed);
            Ok(JobStateNow { id, state: "cancelling: it stops at the next block boundary".into() })
        }
        Some(j) => Ok(JobStateNow { id, state: j.state.into() }),
        None => Err(no_job(i)),
    }
}

/// Forgets a job that is not running
#[route(post = "/internal_api/engine/jobs/{id}/remove", tags = "engine", body = "none")]
fn remove(d: &Daemon, _cx: &mut Cx, req: JobRef) -> Result<Removed, Fail> {
    let Some(i) = req.id.parse::<u64>().ok() else { return Err(no_job(&req.id)) };
    let mut s = d.s.lock().unwrap();
    match s.jobs.get(&i).map(|j| j.state) {
        None => Err(no_job(i)),
        Some("running") => Err((409, format!("job {i} is running: stop it first"))),
        Some(_) => {
            s.queue.retain(|q| *q != i);
            s.jobs.remove(&i);
            Ok(Removed { id: i as i64, removed: true })
        }
    }
}

/// A GPU's idle unload held off (the front door's pins and holds): {gpu (none: every one), seconds (0 ends it)}
#[route(post = "/internal_api/engine/keep", tags = "engine")]
fn keep(d: &Daemon, _cx: &mut Cx, req: Given<KeepReq>) -> Result<Kept, Fail> {
    let body = req.0;
    let mut s = d.s.lock().unwrap();
    let want = body.get("gpu").and_then(|g| g.as_u64()).map(|g| g as usize);
    let until = Instant::now() + Duration::from_secs_f64(body.get("seconds").and_then(|x| x.as_f64()).unwrap_or(0.0).clamp(0.0, 86400.0));
    let hit: Vec<i64> = s.slots.iter_mut().filter(|sl| want.is_none_or(|g| g == sl.gpu)).map(|sl| {
        sl.keep_until = Some(until);
        sl.gpu as i64
    }).collect();
    if hit.is_empty() {
        Err((400, "no such GPU served".into()))
    } else {
        Ok(Kept { kept: hit })
    }
}

/// A GPU's engine given back (none: every GPU's): now, or after its running job
#[route(post = "/internal_api/engine/unload", tags = "engine")]
fn unload(d: &Daemon, _cx: &mut Cx, req: Given<GpuReq>) -> Result<Unloads, Fail> {
    let want = req.0.get("gpu").and_then(|g| g.as_u64()).map(|g| g as usize);
    let mut s = d.s.lock().unwrap();
    let mut hit = Vec::new();
    for sl in s.slots.iter_mut().filter(|sl| want.is_none_or(|g| g == sl.gpu)) {
        sl.unload_requested = true;
        hit.push(Unloading { gpu: sl.gpu as i64, unload: if sl.running.is_some() { "after the running job" } else { "now" }.into() });
    }
    d.cv.notify_all();
    if hit.is_empty() {
        Err((400, "no such GPU served".into()))
    } else {
        Ok(Unloads { unload: hit })
    }
}

/// The daemon stopped: the queue cancelled, running jobs stop at their next block boundary, then the engines unload
#[route(post = "/internal_api/engine/shutdown", tags = "engine", body = "none")]
fn shutdown(d: &Daemon, _cx: &mut Cx) -> Result<ShuttingDown, Fail> {
    let mut s = d.s.lock().unwrap();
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
    d.cv.notify_all();
    Ok(ShuttingDown { shutdown: "running jobs stop at their next block boundary, then the engines unload".into() })
}

routes![sync Daemon, Cx, Fail; status, gpus, jobs, job, submit, cancel, remove, keep, unload, shutdown];

/// The table, made once
pub fn table() -> &'static [rpcgen::SyncRoute<Daemon, Cx, Fail>] {
    static T: std::sync::OnceLock<Vec<rpcgen::SyncRoute<Daemon, Cx, Fail>>> = std::sync::OnceLock::new();
    T.get_or_init(routes)
}

/// The routes, described (the document)
pub fn infos() -> Vec<rpcgen::RouteInfo> {
    crate::page::infos(table())
}

/// An error as the daemon words one: {"error": words}
pub(super) fn fail(m: String) -> Value {
    json!({"error": m})
}
