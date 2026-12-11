//! The backplane: what a caller may promise and be promised about the cards, the same on every box (nextcuda's
//! docs/control-plane.md is the description both follow).
//!
//! - **Pin** (`system.pin` / `system.unpin`): loaded now in the background, never stopped for room or for idleness,
//!   `pinned` in the registry, loaded again after a restart. A load that fails leaves the pin set and is tried again.
//! - **`rsvp_s`** (optional on a method that runs a model): the model is held that long after the request ends, answered,
//!   failed or cancelled - clamped to NS_MAX_RSVP_S, never shortened by a later, shorter one; 0 releases (it goes as soon
//!   as it is idle, unless an earlier hold still stands); the result says `rsvp_granted_s`. crate::hold has the arithmetic.
//! - **ETA** (`system.eta`, and `eta` / `eta_remaining_s` on jobs): history.rs from what work took, here the work ahead.
//!   The decisions - room, waits, history, ETAs - are crates/scheduler's; this is what the door keeps around them.
//! - **`max_willing_to_wait_s`**: the limit on the time to START. A known wait over it is declined at once
//!   (`wait_too_long`, nothing queued, nothing stopped); an unknown one goes ahead and is withdrawn at the limit; a loaded
//!   model with a free server always starts. Given, it replaces the default waits (90 s a request, 30 min a job).
//! - **On demand**: any `video.*` call brings a stopped daemon up (VIDEO_UP_S at most), and a watcher brings back one that
//!   crashed. Models unload when idle or when room is needed; only idle holders neither pinned nor held go (life.rs idle_on).
//!
//! A request's limit, reservation and timings travel with its thread (`REQ`), so the room rule in life.rs can honour
//! them without every method's arm passing them along.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use backplane_scheduler::{eta, rsvp};
use serde_json::{json, Value};

use super::history::{shape_of, Record};
use super::life::s;
use super::{now, registry, Home};
use crate::hold;
use crate::http::{call_for, Target};

type Fail = (u16, String);

/// How long a video call waits for a stopped daemon
pub(super) const VIDEO_UP_S: u64 = 120;

/// The methods that run a model: what takes `rsvp_s` and `max_willing_to_wait_s` and what `system.eta` answers for
pub(super) const RUNS_MODEL: &[&str] = &["llm.chat", "image.generate", "image.edit", "image.upscale", "image.vectorize", "image.svg", "image.remove_background", "image.layers", "image.ocr", "image.describe", "video.upscale", "video.control", "video.generate", "video.engines.list",
    "audio.generate", "audio.speak", "audio.transcribe", "audio.edit", "audio.isolate", "audio.styletransfer", "audio.voices.design", "audio.voices.enroll", "model3d.generate", "model3d.rig", "model3d.refine"];

/// The fields of the backplane that are the door's, not a server's
pub(super) const OWN_FIELDS: [&str; 2] = ["rsvp_s", "max_willing_to_wait_s"];

pub(super) fn runs_model(name: &str) -> bool {
    RUNS_MODEL.contains(&name)
}

/// A message's code, fields and words, when it is an error of the backplane's own (wait_too_long: crates/scheduler's tag)
pub(super) fn untag(m: &str) -> Option<(String, Value, String)> {
    let (fields, words) = rsvp::wait_untag(m)?;
    Some(("wait_too_long".to_string(), fields, words))
}

/// A request's limit: a number, 0 or more (anything else: none)
pub(super) fn limit_of(b: &Value) -> Option<f64> {
    b["max_willing_to_wait_s"].as_f64().filter(|x| *x >= 0.0)
}

/// What a request on this thread promised and what became of it
#[derive(Clone, Debug, Default)]
struct Req {
    method: String,
    params: Value,
    rsvp_s: Option<f64>,
    limit: Option<f64>,
    /// when its wait began
    t0: f64,
    /// the model it went to, and when it was sent there
    model: Option<String>,
    sent: Option<f64>,
}

thread_local! {
    static REQ: RefCell<Option<Req>> = const { RefCell::new(None) };
}

/// This thread's request, from its body: what it promised, `t0` when it came
pub(super) fn begin(method: &str, b: &Value, t0: f64) {
    let r = Req { method: method.to_string(), params: stripped(b), rsvp_s: b["rsvp_s"].as_f64().filter(|x| *x >= 0.0), limit: limit_of(b), t0, model: None, sent: None };
    REQ.with(|x| *x.borrow_mut() = Some(r));
}

/// The request's model known and on its way (a chat model through the switcher, a lease from `ensure`)
pub(super) fn sent_to(id: &str) {
    REQ.with(|x| {
        if let Some(r) = x.borrow_mut().as_mut() {
            r.model = Some(id.to_string());
            r.sent = Some(now());
        }
    });
}

/// Whether this thread's request gave a limit: it replaces the default waits
pub(super) fn has_limit() -> bool {
    REQ.with(|x| x.borrow().as_ref().is_some_and(|r| r.limit.is_some()))
}

/// `rsvp_s` as it must be (the fields' types are the request struct's check)
pub(super) fn check_fields(b: &Value) -> Result<(), Fail> {
    match b.get("rsvp_s") {
        Some(v) if !v.is_null() && !v.as_f64().is_some_and(|x| x >= 0.0) => Err((400, "rsvp_s: seconds, 0 or more".into())),
        _ => Ok(()),
    }
}

/// The request's body as a server should see it
pub(super) fn stripped(b: &Value) -> Value {
    let mut v = b.clone();
    if let Some(o) = v.as_object_mut() {
        for k in OWN_FIELDS {
            o.remove(k);
        }
    }
    v
}

/// Who a clip belongs to while the door watches it: its reservation to grant when it ends, its limit until it starts
pub(super) struct Watch {
    label: String,
    model: String,
    params: Value,
    rsvp_s: Option<f64>,
    limit: Option<f64>,
    t0: f64,
}

/// The video model a clip (a request or a record) runs on: Ref2VA's for reference pictures or clips, the one named by
/// its engine (Q6_K: the id with q6k), else the daemon's default - as video_apply starts it, minimax-h3 when enabled,
/// else the first (a clip says no model, INT8 is that default)
fn clip_model(row: &Value, all: &[Value]) -> Option<String> {
    let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "video" && m["enabled"] != false).collect();
    // (the H3 MoE's cards only by their own names: "ref2va" or a default never lands on minimax-h3-ref2va-moe)
    let plain = |m: &&&Value| !crate::video::studio::queue::moe_engine(crate::video::studio::queue::quant_of(&s(m, "id")));
    let id_with = |w: &str| on.iter().filter(plain).find(|m| s(m, "id").to_lowercase().contains(w)).map(|m| s(m, "id"));
    let engine = s(row, "engine").trim().to_uppercase();
    let named = if engine == "REGEN2K" || row["regen2k"].as_str().is_some_and(|d| !d.trim().is_empty()) {
        id_with("regen2k")
    } else if engine == "MPEG" {
        // asked for by name: its own model whatever the clip carries (the studio refuses references with it)
        id_with("mpeg")
    } else if crate::video::studio::queue::moe_engine(&engine) {
        // the H3 MoE's (MOE, REF2VA-MOE): by the exact name - their ids both hold "moe"; MOE's references go to its Ref2VA card
        let want = if engine == "MOE" && (row["ref_images"].is_array() || row["ref_videos"].is_array()) { "REF2VA-MOE" } else { engine.as_str() };
        on.iter().find(|m| crate::video::studio::queue::quant_of(&s(m, "id")) == want).map(|m| s(m, "id"))
    } else if crate::video::studio::queue::pi_steps(&engine).is_some() {
        // pi-H3's (PI2, PI4, PI2-VAE, PI4-VAE): the model whose id the studio names so
        on.iter().find(|m| crate::video::studio::queue::quant_of(&s(m, "id")) == engine).map(|m| s(m, "id"))
    } else if engine == "REF2VA" || row["ref_images"].is_array() || row["ref_videos"].is_array() {
        // Ref2VA itself, not a pi-H3 model over it (minimax-h3-pi-*-ref2va)
        on.iter().find(|m| crate::video::studio::queue::quant_of(&s(m, "id")) == "REF2VA").map(|m| s(m, "id")).or_else(|| id_with("ref2va"))
    } else if engine.is_empty() || engine == "INT8" || engine == "Q8_0" {
        None
    } else {
        id_with(&engine.to_lowercase().replace('_', ""))
    };
    named.or_else(|| on.iter().find(|m| m["id"] == "minimax-h3").or_else(|| on.iter().find(plain)).or(on.first()).map(|m| s(m, "id")))
}

/// A 2K regeneration's ETA before its model has a history: the measured first estimate (studio/runner.rs
/// `regen_estimate_s`) from the clip's frames and windows when the studio has counted them (a queued item), else one window
/// of 124 frames; `basis` says "estimate". Other clips, or one with a history, are left as they are.
fn regen_first_estimate(eta: &mut Value, body: &Value) {
    if body["regen2k"].as_str().is_none_or(|d| d.trim().is_empty()) || eta["basis"] != "none" {
        return;
    }
    let frames = body["frames"].as_f64().unwrap_or(124.0);
    let windows = body["regen_windows"].as_f64().unwrap_or(1.0).max(1.0);
    let per = body["steps"].as_f64().map_or(3.0, |s| s / windows);
    let run = crate::video::studio::runner::regen_estimate_s(frames, windows, per);
    eta["run_s"] = json!(run.round());
    eta["basis"] = json!("estimate");
    if let Some(w) = eta["wait_s"].as_f64() {
        eta["total_s"] = json!((w + run).round());
    }
}

/// Whether the daemon lacks an enabled model's engine (`running`: its engines; none: it is down)
fn video_missing(enabled: &[String], running: Option<&[String]>) -> bool {
    !enabled.is_empty() && running.is_none_or(|r| enabled.iter().any(|e| !r.contains(e)))
}

/// The running jobs and clips put on the cards' processes (`job_label`, `job_title`: a process's own `title` is its
/// model's): a clip on its card's video process, a job on a free process of its model.
pub(super) fn name_procs(cards: &mut Value, clips: &[Value], jobs: &[Value]) {
    let mut left: Vec<&Value> = jobs.iter().filter(|j| j["state"] == "running").collect();
    for c in cards.as_array_mut().into_iter().flatten() {
        let g = c["index"].clone();
        for p in c["procs"].as_array_mut().into_iter().flatten() {
            let found = if p["kind"] == "video" {
                clips.iter().find(|x| x["gpu"] == g)
            } else {
                left.iter().position(|j| !p["model_id"].is_null() && j["model"] == p["model_id"]).map(|i| left.remove(i))
            };
            if let Some(w) = found {
                p["job_label"] = w["label"].clone();
                p["job_title"] = w["title"].clone();
            }
        }
    }
}

/// The clips a studio's status says are running: its `running_clips`; a studio that only says one, that one
pub(super) fn clip_rows(st: &Value) -> Vec<Value> {
    if let Some(a) = st["running_clips"].as_array() {
        return a.clone();
    }
    if st.is_null() || st["idle"] == true {
        return Vec::new();
    }
    vec![json!({"label": st["job"]["label"], "title": st["job"]["title"], "name": st["job"]["name"], "eta": st["eta"], "elapsed": st["elapsed"], "stage": st["stage"], "pct": st["pct"], "gpu": st["gpu"],
                "waiting_for": st["waiting_for"], "energy_wh": st["job"]["energy_wh"], "job": st["job"]})]
}

/// Clips that can start now by a studio's status (one that does not say: one when idle)
pub(super) fn slots_free(st: &Value) -> usize {
    st["slots_free"].as_u64().map_or(usize::from(st["idle"] == true), |n| n as usize)
}

/// When the next card comes free for a clip behind `queued`: every card's work ahead of it, the earliest-free card taking the
/// next. `remaining`: the running clips' times left; `free`: cards free now
fn clip_wait(remaining: &[f64], free: usize, queued: &[f64]) -> f64 {
    let mut cards: Vec<f64> = remaining.iter().copied().chain(std::iter::repeat_n(0.0, free)).collect();
    if cards.is_empty() {
        cards.push(0.0);
    }
    let earliest = |c: &[f64]| c.iter().enumerate().min_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |x| x.0);
    for q in queued {
        let i = earliest(&cards);
        cards[i] += q;
    }
    cards[earliest(&cards)]
}

fn video_enabled(all: &[Value]) -> Vec<String> {
    all.iter().filter(|m| registry::kind_of(m) == "video" && m["enabled"] != false).map(|m| s(m, "id")).collect()
}

impl Home {
    fn max_rsvp(&self) -> f64 {
        hold::max_rsvp_s(self.o.cfg.get("NS_MAX_RSVP_S"))
    }

    pub(super) fn holds(&self) -> hold::Holds {
        hold::read(&self.holds_file)
    }

    fn change_holds<T>(&self, f: impl FnOnce(&mut hold::Holds) -> T) -> T {
        let _g = self.holds_mx.lock().unwrap();
        let mut h = self.holds();
        let r = f(&mut h);
        if let Err(e) = hold::write(&self.holds_file, &h) {
            eprintln!("holds: {e}");
        }
        r
    }

    /// `rsvp_s` for `id` now: the seconds granted
    pub(super) fn grant_rsvp(&self, id: &str, secs: f64) -> f64 {
        let max = self.max_rsvp();
        self.change_holds(|h| hold::grant_rsvp(h, id, secs, max, now()))
    }

    /// Ends `id`'s hold (system.unload): whether it had one
    pub(crate) fn end_hold(&self, id: &str) -> bool {
        self.change_holds(|h| hold::end(h, id))
    }

    /// A chat request's keep (X-Keep-Up-S / keep_up_s)
    pub(crate) fn keep_chat(&self, id: &str, secs: u64) {
        let max = self.max_rsvp();
        self.change_holds(|h| hold::grant_keep(h, id, secs, max, now()));
    }

    pub(super) fn pinned(&self, id: &str) -> bool {
        registry::find(&self.o.cfg, id).ok().flatten().is_some_and(|m| m["pinned"] == true)
    }

    /// Seconds rsvp_s holds `id` for yet
    pub(super) fn held_s(&self, id: &str) -> f64 {
        self.holds().get(id).map_or(0.0, |h| h.reserved(now()))
    }

    /// Why the chat model loaded gives no way to another chat model: pinned or held by rsvp_s. A keep yields, as in nextcuda.
    pub(super) fn swap_blocked(&self, id: &str) -> Option<String> {
        if self.pinned(id) {
            return Some(format!("pinned: {id} (unpin to free the room)"));
        }
        let left = self.held_s(id);
        (left > 0.0).then(|| format!("held by rsvp_s: {id} ({left:.0} s more)"))
    }

    /// `system.pin`: the flag beside `enabled`, then loaded in the background. A load that fails leaves the pin set: it is a run on the page, and tried again.
    pub(crate) fn pin(self: &Arc<Self>, id: &str) -> Result<(), Fail> {
        let m = self.entry(id)?;
        if m["enabled"] == false {
            return Err((409, format!("{id} is disabled: enable it first")));
        }
        registry::update(&self.o.cfg, id, |e| e["pinned"] = json!(true)).map_err(|e| (500, e))?;
        self.load_async(id)
    }

    /// `system.unpin`: the flag only. The model stays loaded until the idle rules take it.
    pub(crate) fn unpin(&self, id: &str) -> Result<(), Fail> {
        self.entry(id)?;
        registry::update(&self.o.cfg, id, |e| e["pinned"] = json!(false)).map_err(|e| (500, e))?;
        Ok(())
    }

    /// The daemon up with the enabled models' engines, for a video call: started when it is not, waited for (VIDEO_UP_S)
    pub(super) fn video_up(&self) -> Result<(), Fail> {
        // the container made again first when the registry names folders it does not mount (and the studio is idle)
        self.video_mounts();
        let enabled = video_enabled(&self.models());
        let running = self.video_daemon().map(|d| d.0);
        if !video_missing(&enabled, running.as_deref()) {
            return Ok(());
        }
        if let Err(e) = self.video_apply(false) {
            // a daemon that runs and cannot change now (a clip renders) answers with the engines it has
            return if running.is_some() { Ok(()) } else { Err((502, format!("the video engine is not running and did not start: {e}"))) };
        }
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(VIDEO_UP_S) {
            if !video_missing(&enabled, self.video_daemon().map(|d| d.0).as_deref()) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        Err((504, format!("the video engine did not come up in {VIDEO_UP_S} s (nextsycl video start; the runs on this page have its log)")))
    }

    /// The model a request would run on, without loading or fetching anything: the one it names, else the loaded or
    /// first enabled one that does the method ("" when none does)
    pub(super) fn request_model(&self, method: &str, b: &Value, all: &[Value]) -> String {
        // a describe's describer, as image.describe picks it (describer best | native | an id, or model)
        if method == "image.describe" {
            return self.describer_choice(b, all).map(|c| c.id).unwrap_or_default();
        }
        if let Some(id) = b["model"].as_str().filter(|x| !x.is_empty()) {
            return id.to_string();
        }
        // a clip's engine is what the request says, loaded or not
        if method == "video.generate" {
            return clip_model(b, all).unwrap_or_default();
        }
        let can: Vec<String> = all.iter().filter(|m| m["enabled"] != false && super::life::capabilities(m).1.contains(&method)).map(|m| s(m, "id")).collect();
        let loaded = |id: &String| match all.iter().find(|m| m["id"] == id.as_str()).map_or("", registry::kind_of) {
            "llm" => self.chat_loaded(all).as_deref() == Some(id.as_str()),
            "video" => self.video_daemon().is_some_and(|d| d.1.iter().any(|(e, _, _)| e == id)),
            k => self.servers(k).iter().any(|x| x.model.as_deref() == Some(id.as_str())),
        };
        can.iter().find(|id| loaded(id)).or(can.first()).cloned().unwrap_or_default()
    }

    /// `GET /video/blocked`, what the video daemon asks before a clip that names no card takes one: the cards where a
    /// worker would not fit even with the idle holders gone, because of a pinned or held model there (a chat model
    /// answering or kept is held). A card only busy is not in it: that ends by itself, and the job waits as it did.
    pub(super) fn video_blocked(&self) -> Value {
        let all = self.models();
        let snap = self.snapshot();
        let on: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "video" && m["enabled"] != false).collect();
        let chat_held = matches!(self.chat_hold(), super::life::ChatHold::Held(_));
        let totals: Vec<(usize, u64)> = snap.cards.iter().filter(|c| c.total_mb > 0).map(|c| (c.index, c.total_mb)).collect();
        let blocked: Vec<usize> = snap.cards.iter().filter(|c| {
            let g = c.index;
            let want = on.iter().filter_map(|m| self.vouched_mb(m, &totals).0.get(&g).copied()).max();
            let Some(want) = want else { return false };
            let kept = c.procs.iter().filter(|p| p.kind.as_deref() != Some("video")).any(|p| snap.kept.contains(&p.model) || (p.kind.as_deref() == Some("llm") && chat_held));
            kept && self.room_plan(&snap, g, want + super::life::MARGIN_MB, "video", false, None).is_none()
        }).map(|c| c.index).collect();
        // host memory by the door's rule (the warm cache of what is loaded not counted as free): the studio decides a further
        // clip from it (video/studio/slots.rs), since a queued clip starts without passing here
        // and each card's free memory now (every process counted): the daemon keeps a clip off a card without room for it
        // while another card has it (2026-11-26: a clip went to a B70 beside ~7 GB of audio servers, the B65 empty)
        let cards: Vec<Value> = snap.cards.iter().filter(|c| c.total_mb > 0).map(|c| json!({"gpu": c.index, "free_mb": c.free(), "total_mb": c.total_mb})).collect();
        json!({"blocked": blocked, "host_free_mb": self.host_free_now(&snap.cards), "cards": cards})
    }

    /// What the studio says of a clip before it is sent (None: it does not answer): `reentered` when it is a clip already
    /// there, else `gate`: free, or series / all with `on`, the clips it must wait for
    pub(super) fn video_admission(&self, b: &Value) -> Option<Value> {
        if !super::listening(self.o.ports.video) {
            return None;
        }
        let v = call_for(&self.target("video"), "POST", "/internal_api/studio/admission", Some(&stripped(b)), 4).ok()?;
        Some(v.get("result").cloned().unwrap_or(v))
    }

    /// The wait for a card for a clip: from what the studio says of the running clips, and history for the queued (None: some
    /// of it has none). A free card with nothing ahead for it: none. `gate`: a clip that carries on from a running one waits
    /// for that one too.
    fn clips_ahead_s(&self, model: &str, gate: Option<&Value>) -> Option<f64> {
        if !super::listening(self.o.ports.video) {
            return Some(0.0);
        }
        let v = call_for(&self.target("video"), "POST", "/internal_api/studio/status", Some(&json!({})), 4).ok()?;
        let st = v.get("result").cloned().unwrap_or(v);
        let rows = clip_rows(&st);
        let remaining = rows.iter().map(|c| c["eta"].as_f64().map(|e| e.max(0.0))).collect::<Option<Vec<f64>>>()?;
        let mut queued = Vec::new();
        for it in st["queue_items"].as_array().into_iter().flatten().filter(|i| i["held"] != true) {
            let mut e = self.history.eta("video.generate", model, it, true, Some(0.0));
            regen_first_estimate(&mut e, it);
            queued.push(e["run_s"].as_f64()?);
        }
        let wait = clip_wait(&remaining, slots_free(&st), &queued);
        let chained = gate.filter(|g| g["gate"] == "series" || g["gate"] == "all").map_or(0.0, |g| {
            rows.iter().filter(|c| g["on"].as_array().is_some_and(|on| on.iter().any(|n| *n == c["label"] || *n == c["name"]))).filter_map(|c| c["eta"].as_f64()).fold(0.0, f64::max)
        });
        Some(wait.max(chained))
    }

    /// A worker holding `model` on a card free now, with nothing queued for it
    fn clip_hot(&self, model: &str) -> bool {
        let Ok(v) = call_for(&self.target("video"), "POST", "/internal_api/studio/status", Some(&json!({})), 4) else { return false };
        let st = v.get("result").cloned().unwrap_or(v);
        let queued = st["queue_items"].as_array().is_some_and(|a| a.iter().any(|i| i["held"] != true));
        self.video_daemon().is_some_and(|d| d.0.iter().any(|e| e == model)) && slots_free(&st) > 0 && !queued
    }

    /// The ETA of a request of `method` with body `b`, now: `exclude` is its own job when it is queued (only what is
    /// ahead counts). Nothing is started or changed.
    pub(crate) fn eta_for(&self, method: &str, b: &Value, exclude: Option<&str>) -> Value {
        let all = self.models();
        let model = self.request_model(method, b, &all);
        // image.describe waits in the image queue but runs on a chat model (hot when that one is loaded), or - a native
        // describer - on an image server like any image model
        let native = method == "image.describe" && all.iter().any(|m| m["id"] == model.as_str() && crate::describe::is_native(m));
        let kind = if method == "image.describe" && !native { "llm" } else { super::jobs::kind_of_method(method) };
        let (hot, ahead) = match kind {
            "image" | "audio" | "model3d" => {
                let sv = self.servers(kind);
                let inflight = |p: u16| self.inflight.lock().unwrap().get(&p).copied().unwrap_or(0);
                let hot = sv.iter().any(|x| x.model.as_deref() == Some(model.as_str()) && !x.loading && !x.busy && inflight(x.port) == 0);
                (hot, self.jobs_ahead_s(kind, exclude, &all))
            }
            "llm" => {
                let hot = self.chat_loaded(&all).as_deref() == Some(model.as_str());
                (hot, if hot { Some(0.0) } else { None })
            }
            _ => {
                let gate = self.video_admission(b).filter(|g| g["gate"] == "series" || g["gate"] == "all");
                let hot = gate.is_none() && self.clip_hot(&model);
                (hot, if hot { Some(0.0) } else { self.clips_ahead_s(&model, gate.as_ref()) })
            }
        };
        let mut eta = self.history.eta(method, &model, b, hot, ahead);
        if method == "video.generate" {
            regen_first_estimate(&mut eta, b);
        }
        eta
    }

    /// `system.eta {method, params, model, max_willing_to_wait_s}`: read-only
    pub(crate) fn eta_answer(&self, b: &Value) -> Result<Value, Fail> {
        let name = s(b, "method");
        let method = super::methods::find(&name).map(|m| m.full()).filter(|m| runs_model(m))
            .ok_or_else(|| (400, format!("method {name}: a method that runs a model (image.generate, llm.chat ...)")))?;
        let mut params = if b["params"].is_object() { b["params"].clone() } else { json!({}) };
        if let Some(m) = b["model"].as_str().filter(|m| !m.is_empty()) {
            params["model"] = json!(m);
        }
        let mut eta = self.eta_for(method, &params, None);
        let max = b["max_willing_to_wait_s"].as_f64();
        // a clip already here: its re-submit has no wait to weigh (video_admit lets it through)
        let again = method == "video.generate" && self.video_admission(&params).is_some_and(|a| a["reentered"] == true);
        if again {
            eta["wait_s"] = json!(0.0);
            eta["total_s"] = eta["run_s"].clone();
        }
        let would = again || eta::would_accept(&eta, max);
        let mut r = json!({"method": method, "eta": eta, "max_willing_to_wait_s": max, "would_accept": would});
        if again {
            r["reentered"] = json!(true);
        }
        Ok(r)
    }

    /// Admission of a request with its limit: wait_too_long when its wait is known and longer, nothing queued or stopped
    pub(super) fn admit(&self, method: &str, b: &Value) -> Result<(), Fail> {
        let Some(limit) = limit_of(b) else { return Ok(()) };
        let eta = self.eta_for(method, b, None);
        eta::check_wait(&eta, limit)
    }

    /// The request's own limit, passed before it was sent: the failure to answer with
    pub(super) fn past_limit(&self) -> Option<Fail> {
        let (method, params, limit, waited) = REQ.with(|x| {
            let b = x.borrow();
            let r = b.as_ref()?;
            let limit = r.limit?;
            let waited = now() - r.t0;
            (r.sent.is_none() && waited > limit).then(|| (r.method.clone(), r.params.clone(), limit, waited))
        })?;
        Some(eta::wait_expired(&self.eta_for(&method, &params, None), limit, waited))
    }

    /// The request on this thread ended (`outcome`: ok, failed, cancelled): its model held for what it reserved, its
    /// wait and run in the history, a run that answered (`result`) in the statistics (stats.rs: handed to the
    /// recorder, never waited for). The seconds granted, when it reserved.
    pub(super) fn finish_request(&self, method: &str, b: &Value, outcome: &str, result: Option<&Value>) -> Option<f64> {
        let r = REQ.with(|x| x.borrow_mut().take())?;
        let id = r.model.or_else(|| b["model"].as_str().filter(|m| !m.is_empty()).map(str::to_string));
        let end = now();
        if let Some(id) = &id {
            let sent = r.sent.unwrap_or(end);
            self.history.record(Record { method: method.into(), model: id.clone(), shape: shape_of(method, id, b), wait_s: (sent - r.t0).max(0.0), run_s: (end - sent).max(0.0), outcome: outcome.into() });
            if outcome == "ok" {
                self.stats.door_run(id, method, b, result, (sent, end, (sent - r.t0).max(0.0)));
            }
        }
        let secs = r.rsvp_s?;
        Some(match &id {
            Some(id) => self.grant_rsvp(id, secs),
            None => hold::granted(secs, self.max_rsvp()),
        })
    }

    /// A lease or chat target for this thread's request: the model held from now (what it reserved starts over when the
    /// request ends), so nothing can take it between its answer and that
    pub(super) fn request_on(&self, id: &str) {
        sent_to(id);
        let secs = REQ.with(|x| x.borrow().as_ref().and_then(|r| r.rsvp_s)).filter(|s| *s > 0.0);
        if let Some(secs) = secs {
            self.grant_rsvp(id, secs);
        }
    }

    /// video.generate through the door: admitted against its limit; `b`'s label made when it had none (the door names
    /// the clip it watches)
    pub(super) fn video_admit(&self, b: &Value) -> Result<Value, Fail> {
        check_fields(b)?;
        // a re-submit of a clip already here (running, queued, made) is that clip, whatever its wait: asked before the limit
        // (a platform restarted mid-chain was told "would start in 391 s" for its own running pass and moved the chain)
        let again = limit_of(b).is_some() && self.video_admission(b).is_some_and(|a| a["reentered"] == true);
        if !again {
            self.admit("video.generate", b)?;
        }
        let mut q = stripped(b);
        if OWN_FIELDS.iter().any(|k| !b[*k].is_null()) && s(&q, "label").is_empty() {
            q["label"] = json!(format!("clip-{}", now() as u64));
        }
        Ok(q)
    }

    /// A clip the studio took: its eta on the answer, the door watching it when it promised anything
    pub(super) fn video_taken(&self, b: &Value, sent: &Value, r: &mut Value) {
        // a regeneration's size is the studio's to know (its draft's length, its windows): its item answers for it
        let item = if r["job"]["regen2k"].is_string() { r["job"].clone() } else { sent.clone() };
        r["eta"] = self.eta_for("video.generate", &item, None);
        let again = r["reentered"] == true;
        // a clip re-entered: named by what it is called there (the door may have made up a label for the request), and past
        // any limit: the limit is on starting a clip, and this one was taken
        let there = r["label"].as_str().or(r["job"]["label"].as_str()).filter(|l| !l.is_empty()).map(str::to_string);
        let label = if again { there.unwrap_or_default() } else { Some(s(sent, "label")).filter(|l| !l.is_empty()).or(there).unwrap_or_default() };
        // (asked after the clip took its card: one that started waits for nothing, whatever the other card has left)
        if r["queued"] != true {
            r["eta"]["wait_s"] = json!(0.0);
            r["eta"]["total_s"] = r["eta"]["run_s"].clone();
        }
        let (rsvp_s, limit) = (b["rsvp_s"].as_f64().filter(|x| *x >= 0.0), limit_of(b).filter(|_| !again));
        if let Some(secs) = rsvp_s {
            r["rsvp_granted_s"] = json!(hold::granted(secs, self.max_rsvp()));
        }
        if (rsvp_s.is_some() || limit.is_some()) && !label.is_empty() {
            let all = self.models();
            let model = self.request_model("video.generate", b, &all);
            self.video_watch.lock().unwrap().push(Watch { label, model, params: sent.clone(), rsvp_s, limit, t0: now() });
        }
    }

    /// A clip withdrawn at its limit, for video.status with its label
    pub(super) fn video_withdrawn(&self, label: &str) -> Option<Value> {
        self.withdrawn.lock().unwrap().get(label).cloned()
    }

    /// video.status and the queue with what every box's jobs carry: `eta_remaining_s`, and on a queued clip its `eta`
    /// (video.status keeps its number `eta`, as clients read it now; `eta_estimate` is the object)
    pub(super) fn video_annotate(&self, method: &str, v: &mut Value) {
        let all = self.models();
        let run_of = |it: &Value| -> Value {
            let id = clip_model(it, &all).unwrap_or_default();
            let mut e = self.history.eta("video.generate", &id, it, true, Some(0.0));
            regen_first_estimate(&mut e, it);
            e
        };
        let r = &mut v["result"];
        match method {
            "status" if r["idle"] != true && !r.is_null() => {
                r["eta_remaining_s"] = r["eta"].clone();
                let e = run_of(&r["job"]);
                r["eta_estimate"] = e;
                for c in r["running_clips"].as_array_mut().into_iter().flatten() {
                    c["eta_remaining_s"] = c["eta"].clone();
                }
            }
            "queue.list" => {
                for it in r["queue"].as_array_mut().into_iter().flatten() {
                    let e = run_of(it);
                    it["eta_remaining_s"] = e["total_s"].clone();
                    it["eta"] = e;
                }
            }
            _ => {}
        }
    }

    /// The clips the door watches: a limit passed before the clip started takes it out (queued, or waiting for its card); a clip that ended gets its reservation
    fn watch_videos(&self) {
        if self.video_watch.lock().unwrap().is_empty() {
            return;
        }
        let Ok(v) = call_for(&self.target("video"), "POST", "/internal_api/studio/status", Some(&json!({})), 4) else { return };
        let st = v.get("result").cloned().unwrap_or(v);
        let queued = |l: &str| st["queue_items"].as_array().into_iter().flatten().any(|i| i["label"] == l);
        let rows = clip_rows(&st);
        let row = |l: &str| rows.iter().find(|c| c["label"] == l);
        let mut list = std::mem::take(&mut *self.video_watch.lock().unwrap());
        list.retain_mut(|w| {
            let (q, r) = (queued(&w.label), row(&w.label).is_some());
            if let Some(limit) = w.limit {
                let waiting = q || row(&w.label).is_some_and(|c| !c["waiting_for"].is_null());
                let waited = now() - w.t0;
                if waiting && waited > limit {
                    let call = if q { "/internal_api/studio/queue.remove" } else { "/internal_api/studio/cancel" };
                    let _ = call_for(&self.target("video"), "POST", call, Some(&json!({"label": w.label})), 15);
                    let f = eta::wait_expired(&self.eta_for("video.generate", &w.params, None), limit, waited);
                    self.withdrawn.lock().unwrap().insert(w.label.clone(), super::api::rpc_error("video.generate", f.0, None, &f.1));
                    return false;
                }
                if r && !waiting {
                    w.limit = None;
                }
            }
            if !q && !r {
                if let Some(secs) = w.rsvp_s {
                    self.grant_rsvp(&w.model, secs);
                }
                return false;
            }
            true
        });
        self.video_watch.lock().unwrap().extend(list);
    }

    /// Clips made (the studio's records) into the history, so a clip's wait is known hot or not, from the first call
    /// after a restart too. `clips.seen` beside them: the ones already read.
    fn ingest_clips(&self) {
        if !super::listening(self.o.ports.video) {
            return;
        }
        let Ok(v) = call_for(&self.target("video"), "POST", "/internal_api/studio/jobs.list", Some(&json!({"limit": 100})), 15) else { return };
        let all = self.models();
        let file = self.history_dir.join("clips.seen");
        let mut seen: std::collections::BTreeSet<String> = std::fs::read_to_string(&file).unwrap_or_default().lines().map(str::to_string).collect();
        let mut rows: Vec<Value> = v["result"]["jobs"].as_array().cloned().unwrap_or_default();
        rows.reverse();
        let mut changed = false;
        for row in rows {
            let (Some(total), Some(name), Some(id)) = (row["total"].as_f64(), row["file"].as_str(), clip_model(&row, &all)) else { continue };
            if !seen.insert(name.to_string()) {
                continue;
            }
            changed = true;
            // its run in the statistics: ended when its file was written
            let at = row["mtime"].as_f64().unwrap_or_else(now);
            self.stats.record(super::stats::Run { model: id.clone(), kind: "video".into(), method: "video.generate".into(), started: Some(at - total), at,
                                                  metrics: super::stats::clip_metrics(&row) });
            let (w, h) = s(&row, "canvas").split_once('x').map_or((0, 0), |(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(0)));
            let shape = shape_of("video.generate", &id, &json!({"width": w, "height": h, "seconds": row["seconds"], "steps": row["steps"]}));
            self.history.record(Record { method: "video.generate".into(), model: id, shape, wait_s: 0.0, run_s: total, outcome: "ok".into() });
        }
        if changed {
            let _ = std::fs::write(&file, seen.into_iter().collect::<Vec<_>>().join("\n"));
        }
    }

    /// The chat server's requests that ended since the last look, into the statistics (every chat, whichever way it
    /// came: llm.chat, /v1/chat/completions, the switcher, a describer's)
    fn ingest_chat(&self) {
        let Some(req) = self.chat_requests() else { return };
        let all = self.models();
        let loaded = self.chat_loaded(&all);
        let model_of = |m: &str| if all.iter().any(|x| x["id"] == m) { Some(m.to_string()) } else { loaded.clone() };
        self.stats.chat_runs(&req, &model_of);
    }

    /// Every 10 s: what is kept told to stay (a server's --idle-exit clock is its own, and GET / is a page load, work to
    /// it; a video worker by /engine/keep, 60 s from this tick), and a model whose last rsvp_s was 0 gone once idle
    fn keep_tick(&self) {
        let all = self.models();
        let holds = self.holds();
        let at = now();
        let kept = |id: &str| all.iter().any(|m| m["id"] == id && m["pinned"] == true) || holds.get(id).is_some_and(|h| h.reserved(at) > 0.0);
        let releasing: Vec<String> = holds.iter().filter(|(id, h)| h.release && !kept(id)).map(|(id, _)| id.clone()).collect();
        for m in all.iter().filter(|m| matches!(registry::kind_of(m), "image" | "audio" | "model3d")) {
            let (id, kind) = (s(m, "id"), registry::kind_of(m));
            let Some(x) = self.servers(kind).into_iter().find(|x| x.model.as_deref() == Some(id.as_str())) else { continue };
            if kept(&id) {
                let _ = call_for(&Target::Tcp(format!("127.0.0.1:{}", x.port)), "GET", "/", None, 3);
            } else if releasing.contains(&id) && !x.busy && !x.loading && self.inflight.lock().unwrap().get(&x.port).copied().unwrap_or(0) == 0 {
                self.change_holds(|h| h.remove(&id));
                let _ = self.unload(&id);
            }
        }
        if all.iter().any(|m| registry::kind_of(m) == "video" && m["enabled"] != false && kept(&s(m, "id"))) {
            let _ = call_for(&self.target("video"), "POST", "/internal_api/engine/keep", Some(&json!({"seconds": 60})), 3);
        }
        for id in releasing {
            if self.chat_idle().as_deref() == Some(id.as_str()) {
                self.change_holds(|h| h.remove(&id));
                let _ = self.unload(&id);
            }
        }
    }

    /// The pinned, enabled models not up, loaded in the background (their daemon is video_apply's: not a video model).
    /// Each tried every 5 minutes at most; a failed load is a run. Not while the box is set aside.
    fn reload_pinned(self: &Arc<Self>, tried: &mut BTreeMap<String, Instant>) {
        if self.maintenance().is_some() || self.box_taken().is_some() {
            return;
        }
        // (one whose cards a GPU run holds: when the run ends)
        for m in self.models().iter().filter(|m| m["pinned"] == true && m["enabled"] != false && registry::kind_of(m) != "video" && self.taken_for(m).is_none()) {
            let id = s(m, "id");
            let state = self.model_states(std::slice::from_ref(m), &json!([])).first().map(|x| s(x, "state")).unwrap_or_default();
            if state == "unloaded" && tried.get(&id).is_none_or(|t| t.elapsed() > Duration::from_secs(300)) {
                tried.insert(id.clone(), Instant::now());
                let _ = self.load_async(&id);
            }
        }
    }

    /// A chat server with no switcher to unload it: idle out as the others do
    fn chat_idle_out(&self) {
        if self.o.idle_minutes == 0 || super::listening(self.o.ports.switch) {
            return;
        }
        let last = *self.chat_last.lock().unwrap();
        if now() - last < (self.o.idle_minutes * 60) as f64 {
            return;
        }
        if let Some(id) = self.chat_idle() {
            if let Err((_, e)) = self.unload(&id) {
                eprintln!("{id}: idle, not unloaded: {e}");
            }
        }
    }

    /// Running forever beside the card sampler: limits and watches every 2 s, keeps every 10, the daemon and the pins every 30
    pub(super) fn backplane_loop(self: Arc<Self>) {
        let mut tick = 0u64;
        let mut gone = 0;
        let mut tried = BTreeMap::new();
        loop {
            std::thread::sleep(Duration::from_secs(2));
            tick += 1;
            self.withdraw_queued();
            self.watch_videos();
            if tick.is_multiple_of(5) {
                self.keep_tick();
                self.chat_idle_out();
                self.ingest_chat();
            }
            if tick % 15 == 7 {
                self.ingest_clips();
            }
            // first soon after a start (the sampler has seen the cards, the daemon has had its first apply)
            if tick % 15 == 2 {
                self.reload_pinned(&mut tried);
                // the daemon back when it is gone, twice in a row (a deploy stops and starts it within seconds)
                let enabled = video_enabled(&self.models());
                gone = if video_missing(&enabled, self.video_daemon().map(|d| d.0).as_deref()) { gone + 1 } else { 0 };
                if gone >= 2 {
                    if let Err(e) = self.video_apply(false) {
                        eprintln!("video: {e}");
                    }
                    gone = 0;
                }
                if gone == 0 {
                    self.video_mounts();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_clip_waits_for_the_first_card_to_come_free_behind_the_queue() {
        use super::clip_wait;
        assert_eq!(clip_wait(&[1000.0], 1, &[]), 0.0, "a free card");
        assert_eq!(clip_wait(&[1000.0, 400.0], 0, &[]), 400.0, "the first to end");
        assert_eq!(clip_wait(&[1000.0], 1, &[100.0]), 100.0, "the queued one takes the free card");
        assert_eq!(clip_wait(&[1000.0, 400.0], 0, &[100.0, 100.0]), 600.0, "both queued go on the card that frees first");
        assert_eq!(clip_wait(&[], 0, &[30.0, 30.0]), 60.0, "a studio that says nothing: one card");
    }

    use super::*;

    #[test]
    fn an_error_of_ours_keeps_its_fields_through_a_message() {
        let f = eta::check_wait(&json!({"wait_s": 50.0}), 10.0).unwrap_err();
        assert_eq!(f.0, 503);
        let (code, fields, words) = untag(&f.1).unwrap();
        assert_eq!(code, "wait_too_long");
        assert_eq!(fields["max_willing_to_wait_s"], 10.0);
        assert_eq!(fields["eta"]["wait_s"], 50.0);
        assert!(fields.get("waited_s").is_none() && words.contains("nothing was started"));
        let (_, fields, _) = untag(&eta::wait_expired(&json!({}), 10.0, 12.4).1).unwrap();
        assert_eq!(fields["waited_s"], 12.0, "withdrawn: how long it waited");
        assert!(untag("an ordinary message").is_none());
    }

    #[test]
    fn a_limit_replaces_the_default_waits_and_a_negative_is_none() {
        begin("image.generate", &json!({"max_willing_to_wait_s": 5}), now());
        assert!(has_limit());
        begin("image.generate", &json!({"max_willing_to_wait_s": -5}), now());
        assert!(!has_limit());
        REQ.with(|x| *x.borrow_mut() = None);
    }

    #[test]
    fn the_fields_are_the_doors_own() {
        assert!(check_fields(&json!({"rsvp_s": 0, "max_willing_to_wait_s": 3.5})).is_ok());
        assert_eq!(check_fields(&json!({"rsvp_s": -1})).unwrap_err().1, "rsvp_s: seconds, 0 or more");
        assert_eq!(stripped(&json!({"rsvp_s": 5, "max_willing_to_wait_s": 5, "prompt": "x"})), json!({"prompt": "x"}));
    }

    #[test]
    fn a_daemon_lacking_an_engine_counts_as_missing() {
        let e = vec!["a".to_string(), "b".to_string()];
        assert!(video_missing(&e, None));
        assert!(video_missing(&e, Some(&["a".to_string()])));
        assert!(!video_missing(&e, Some(&["b".to_string(), "a".to_string()])));
        assert!(!video_missing(&[], None), "no video model enabled: nothing is missing");
    }

    #[test]
    fn a_clip_row_names_its_engine() {
        let all = vec![json!({"id": "minimax-h3", "kind": "video"}), json!({"id": "minimax-h3-ref2va", "kind": "video"})];
        assert_eq!(clip_model(&json!({"engine": "INT8"}), &all).as_deref(), Some("minimax-h3"));
        assert_eq!(clip_model(&json!({"engine": "REF2VA"}), &all).as_deref(), Some("minimax-h3-ref2va"));
        let pis: Vec<Value> = ["minimax-h3", "minimax-h3-pi-4step-ref2va", "minimax-h3-ref2va", "minimax-h3-pi-2step-vae", "minimax-h3-pi-2step", "minimax-h3-pi-4step"].iter()
            .map(|id| json!({"id": id, "kind": "video", "arch": "minimax-h3", "enabled": true})).collect();
        assert_eq!(clip_model(&json!({"engine": "PI2"}), &pis).as_deref(), Some("minimax-h3-pi-2step"));
        assert_eq!(clip_model(&json!({"engine": "PI2-VAE"}), &pis).as_deref(), Some("minimax-h3-pi-2step-vae"));
        assert_eq!(clip_model(&json!({"engine": "PI4"}), &pis).as_deref(), Some("minimax-h3-pi-4step"));
        // over Ref2VA: its own model even with references (not Ref2VA's)
        assert_eq!(clip_model(&json!({"engine": "PI4-REF2VA", "ref_images": ["r.png"]}), &pis).as_deref(), Some("minimax-h3-pi-4step-ref2va"));
        assert_eq!(clip_model(&json!({"engine": "REF2VA", "ref_images": ["r.png"]}), &pis).as_deref(), Some("minimax-h3-ref2va"));
        assert_eq!(clip_model(&json!({}), &[]), None);
        // the H3 MoE's cards: by their exact names (both ids hold "moe"), MOE's references on its Ref2VA card, and never
        // what REF2VA, INT8 or no engine picks
        let moes: Vec<Value> = ["minimax-h3-ref2va-moe", "minimax-h3-moe", "minimax-h3", "minimax-h3-ref2va"].iter()
            .map(|id| json!({"id": id, "kind": "video", "arch": "minimax-h3", "enabled": true})).collect();
        assert_eq!(clip_model(&json!({"engine": "MOE"}), &moes).as_deref(), Some("minimax-h3-moe"));
        assert_eq!(clip_model(&json!({"engine": "moe"}), &moes).as_deref(), Some("minimax-h3-moe"));
        assert_eq!(clip_model(&json!({"engine": "REF2VA-MOE"}), &moes).as_deref(), Some("minimax-h3-ref2va-moe"));
        assert_eq!(clip_model(&json!({"engine": "REF2VA-MOE", "ref_images": ["r.png"]}), &moes).as_deref(), Some("minimax-h3-ref2va-moe"));
        assert_eq!(clip_model(&json!({"engine": "MOE", "ref_videos": ["c.mp4"]}), &moes).as_deref(), Some("minimax-h3-ref2va-moe"));
        assert_eq!(clip_model(&json!({"engine": "REF2VA", "ref_images": ["r.png"]}), &moes).as_deref(), Some("minimax-h3-ref2va"));
        assert_eq!(clip_model(&json!({"engine": "INT8"}), &moes).as_deref(), Some("minimax-h3"));
        let only_moes: Vec<Value> = moes.iter().filter(|m| m["id"].as_str().is_some_and(|i| i.ends_with("moe")) || m["id"] == "minimax-h3-ref2va").cloned().collect();
        assert_eq!(clip_model(&json!({"ref_images": ["r.png"]}), &only_moes).as_deref(), Some("minimax-h3-ref2va"));
        assert_eq!(clip_model(&json!({"prompt": "x"}), &only_moes).as_deref(), Some("minimax-h3-ref2va"), "a default never a MoE card while another is on");
        // no engine: the daemon's default, wherever it stands in the registry
        let all = vec![json!({"id": "minimax-h3-ref2va", "kind": "video"}), json!({"id": "minimax-h3-q6k", "kind": "video"}), json!({"id": "minimax-h3", "kind": "video"})];
        assert_eq!(clip_model(&json!({"prompt": "x"}), &all).as_deref(), Some("minimax-h3"));
        assert_eq!(clip_model(&json!({"engine": "int8"}), &all).as_deref(), Some("minimax-h3"));
        assert_eq!(clip_model(&json!({"engine": "Q6_K"}), &all).as_deref(), Some("minimax-h3-q6k"));
        assert_eq!(clip_model(&json!({"ref_images": []}), &all).as_deref(), Some("minimax-h3-ref2va"));
        assert_eq!(clip_model(&json!({"prompt": "x"}), &[json!({"id": "other", "kind": "video"})]).as_deref(), Some("other"), "no minimax-h3: the first");
        // MPEG asked for by name stays on its model, keyframes and sound or not
        let all = vec![json!({"id": "minimax-h3", "kind": "video"}), json!({"id": "minimax-h3-mpeg", "kind": "video"}), json!({"id": "minimax-h3-ref2va", "kind": "video"})];
        assert_eq!(clip_model(&json!({"engine": "MPEG", "guide_clip": "a.mp4", "soundtrack": "s.flac"}), &all).as_deref(), Some("minimax-h3-mpeg"));
    }

    /// A 2K regeneration runs on its own model (its ETA history apart from H3's 45 s clips) and, with no history, is given
    /// the measured first figure for its length
    #[test]
    fn a_regeneration_has_its_own_model_and_a_first_estimate() {
        let all = vec![json!({"id": "minimax-h3", "kind": "video"}), json!({"id": "minimax-h3-regen2k-ic", "kind": "video"})];
        assert_eq!(clip_model(&json!({"regen2k": "h3_x.mp4", "prompt": "p"}), &all).as_deref(), Some("minimax-h3-regen2k-ic"));
        assert_eq!(clip_model(&json!({"engine": "REGEN2K"}), &all).as_deref(), Some("minimax-h3-regen2k-ic"));
        let mut e = json!({"basis": "none", "run_s": null, "wait_s": 0.0});
        regen_first_estimate(&mut e, &json!({"regen2k": "d.mp4", "frames": 243, "regen_windows": 2, "steps": 6}));
        assert_eq!(e["basis"], "estimate");
        assert!((3500.0..4000.0).contains(&e["run_s"].as_f64().unwrap()), "{e}");
        let mut e = json!({"basis": "none", "run_s": null, "wait_s": 0.0});
        regen_first_estimate(&mut e, &json!({"regen2k": "d.mp4"}));
        assert!((1800.0..2000.0).contains(&e["run_s"].as_f64().unwrap()), "one window, as measured (1,873 s + ~35 s of start, 2026-11-29): {e}");
        let mut e = json!({"basis": "shape", "run_s": 2000.0});
        regen_first_estimate(&mut e, &json!({"regen2k": "d.mp4"}));
        assert_eq!(e["run_s"], 2000.0, "a history wins");
    }
}

#[cfg(test)]
mod name_tests {
    use serde_json::json;

    #[test]
    fn the_cards_processes_say_what_they_make_by_title() {
        let mut cards = json!([
            {"index": 0, "procs": [{"kind": "video", "title": "the model's"}]},
            {"index": 1, "procs": [{"kind": "image", "model_id": "q"}, {"kind": "image", "model_id": "q"}, {"kind": "audio", "model_id": "z"}]}]);
        let clips = [json!({"gpu": 0, "label": "run:shots:0:019", "title": "Blackbird - pass 12"})];
        let jobs = [json!({"state": "running", "model": "q", "label": "a", "title": "An image"}), json!({"state": "queued", "model": "z", "label": "b", "title": "waits"})];
        super::name_procs(&mut cards, &clips, &jobs);
        assert_eq!(cards[0]["procs"][0]["job_title"], "Blackbird - pass 12");
        assert_eq!(cards[0]["procs"][0]["title"], "the model's", "the process's own title stays its model's");
        assert_eq!(cards[1]["procs"][0]["job_title"], "An image");
        assert!(cards[1]["procs"][1]["job_label"].is_null(), "one job, one process");
        assert!(cards[1]["procs"][2]["job_label"].is_null(), "a queued job is on no process");
    }
}
