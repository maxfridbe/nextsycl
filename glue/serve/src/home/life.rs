//! What the enabled models do: their state, the memory they are vouched for, enabling and disabling, loading on
//! demand and unloading. The decisions - which card, which idle holder goes, who may share a card, when to wait - are
//! crates/scheduler's (backplane-scheduler; nextcuda's, copied), run over `Sched` at the end of this file, the box's side
//! of its Host traits. Only an idle holder neither pinned nor held goes for room (backplane.rs has pins, holds, ETAs and
//! limits); nothing running is ever stopped for it.
//!
//! - chat (llm): the video studio's llm.mode loads one at a time (it knows when a render holds the card); the switcher
//!   loads on Open WebUI's request and unloads after the idle time; enabled = listed by the switcher. A box with
//!   neither (the front door alone): this page starts the chat server itself (`nextsycl llm start ID`) for the model
//!   a request names, stopping the one before it.
//! - image, audio, model3d: a server each (`nextsycl image|audio|model3d start ID --gpu N --idle-exit S`), started on the first
//!   request for an enabled model on the first of its cards with room, swapped when a request names another (after the
//!   one running), ending itself when idle. A second (`--slot 1`, NS_IMAGE_PORT2 / NS_AUDIO_PORT2) holds another model,
//!   or a second copy of a model enabled on two cards: started when a request finds its copy with work and its other
//!   card with room; requests go to the copy without work, else the one with fewer. A model whose ONE copy spans its
//!   cards (its card's `spans: true`: Sophon-Realtime's brain on one card, its voice on the other) is no such choice:
//!   it needs room on each of its cards (`vram_gib_per_card`), idle holders on any of them go for it, its server starts
//!   with `--gpus A,B`, and it never has a second copy. A start waits for the card to have the model's memory free (1.5 GiB to spare: past that the xe driver
//!   spills into host memory and the box can hang), and answers 503 no_room when it does not come free. Free is what
//!   every process leaves (the root sampler's gpustat file counts other users'), less what loads started here have
//!   yet to take.
//!   A model whose entry or card says `ram_gib` passes the same rule for host memory: MemAvailable less the reclaimable cache the loaded models
//!   declare (`ram_cache_gib`) must leave its `ram_gib` and RAM_MARGIN_MB; idle holders on any card go for it, else it waits or answers no_room. A model without it: VRAM only.
//! - GPU work this page does not manage (a test, a benchmark) holds the run lock (crate::gpulock, NS_GPU_LOCK): while
//!   it is held no model loads - requests are refused with `cards_taken` (503, retryable), jobs wait, the video queue
//!   pauses (mod.rs video_hold); what is loaded keeps answering. A run that named its cards (the side file
//!   `<lock>.cards`) takes only those: nothing loads there, the other cards serve (taken_for, Host::barred_on).
//! - A server that refuses to load for want of room (its `no room: ...` / "needs about X GiB on <card>; Y GiB are free")
//!   has its ask learned for the card it names (a spanning model's card past its first kept apart, `<id>@rest`) and
//!   the request waits for that room (scheduler place::short_of_room), ending in 503 no_room at its limit; a need past
//!   the card's whole memory is 503 no_room at once with what it said (load_failed); a server that ends for another
//!   reason stays 502.
//! - video: the daemon (`nextsycl video start`) with the enabled video models as its engines, on their GPUs; its
//!   workers load per clip and let the card go when idle. No video model enabled: the daemon is stopped. A worker waiting for its card's memory (any card, shared or
//!   not) has the same room rule applied for it (video_room_loop): idle holders there go, a chat model kept or answering stays, and the worker gives up after VIDEO_ROOM_WAIT_S.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use backplane_scheduler::host::{Guard, Host};
use backplane_scheduler::place::{self, PlaceReq};
use backplane_scheduler::profile::Profile;
use backplane_scheduler::room::{self, Card, Holder, Idleness, ModelInfo, Proc, Snapshot};
pub(super) use backplane_scheduler::room::{JOB_ROOM_WAIT_S, MARGIN_MB, ROOM_WAIT_S};
use serde_json::{json, Value};

use super::timing::{self, Copy};
use super::{now, Home};
use crate::http::{call_for, Target};
use super::registry;

/// Host memory to leave beyond a model's `ram_gib`
pub(super) const RAM_MARGIN_MB: u64 = 4096;

/// Host memory free for a load, MiB: MemAvailable less the cache the loaded models keep warm (reclaimable, so MemAvailable counts it, but taking it costs them their speed)
pub(super) fn host_free_mb(available_mb: u64, warm_mb: u64) -> u64 {
    available_mb.saturating_sub(warm_mb)
}

/// /proc/meminfo's MemAvailable, MiB
fn mem_available_mb() -> Option<u64> {
    let m = std::fs::read_to_string("/proc/meminfo").ok()?;
    m.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb / 1024)
}

/// Whether the chat model loaded may go for room: answering nothing, not changing, pinned and held by nobody (running work never goes; a hold keeps it until its time is out)
/// The chat model as the room rule sees it
#[derive(Debug, PartialEq)]
pub(super) enum ChatHold {
    NoModel,
    Idle(String),
    /// answering, changing or kept, or something that would say did not answer (`None`: not up yet)
    Held(Option<String>),
}

/// `None` for answering or kept: who would say did not answer
pub(super) fn chat_hold_of(id: String, answering: Option<bool>, changing: bool, kept_here: bool, kept_by_switcher: Option<bool>) -> ChatHold {
    match (answering, kept_by_switcher) {
        (Some(a), Some(k)) if chat_may_go(a, changing, kept_here, k) => ChatHold::Idle(id),
        _ => ChatHold::Held(Some(id)),
    }
}

pub(super) fn chat_may_go(answering: bool, changing: bool, kept_here: bool, kept_by_switcher: bool) -> bool {
    !answering && !changing && !kept_here && !kept_by_switcher
}

/// The daemon's workers waiting for a card's memory, from its /engine/status: (GPU, MiB they need) - shared or not, the state reads the same
/// ("waiting for the GPU: 2.4 GiB free, 27.5 GiB needed")
pub(super) fn waiting_workers(status: &Value) -> Vec<(usize, u64)> {
    status["gpus"].as_array().into_iter().flatten().filter_map(|g| {
        let st = g["engine"].as_str()?.strip_prefix("waiting for the GPU: ")?;
        let need: f64 = st.split(", ").nth(1)?.split_whitespace().next()?.parse().ok()?;
        Some((g["gpu"].as_u64()? as usize, (need * 1024.0) as u64))
    }).collect()
}


/// The video daemon's engines (model ids), and (engine, GPU) per loaded worker
/// The video daemon's engines by name, and its loaded slots: (model id, card, running a clip)
type VideoDaemon = (Vec<String>, Vec<(String, usize, bool)>);

/// What a backplane runs of a model at once, from its cards and the kind's servers: (max copies, recommended copies,
/// jobs or chat requests together). One copy a server, at most its profile's copies a card on each card it is enabled
/// on; a chat model is one copy answering `chat_parallel` requests together.
fn backplane_copies(kind: &str, cards: usize, servers: usize, prof: &Profile, chat_parallel: usize) -> (usize, usize, usize) {
    if kind == "llm" {
        return (1, 1, chat_parallel.max(1));
    }
    let c = &prof.concurrency;
    let max = (cards * c.max_copies_per_card as usize).min(servers);
    let rec = (cards * c.recommended_copies as usize).min(max);
    (max, rec, rec)
}

/// A video slot's model id: the daemon's `denoiser`, else the engine's own `info.model` (a daemon older than the engine
/// can match only paths, and leaves denoiser null)
fn video_model(g: &Value) -> Option<&str> {
    g["denoiser"].as_str().or_else(|| g["info"]["model"].as_str())
}

/// Whether something listens on 127.0.0.1:`port`
fn listening(port: u16) -> bool {
    std::net::TcpStream::connect_timeout(&std::net::SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_millis(300)).is_ok()
}

/// What an engine's no room asks for beyond the card's free memory, MiB: its "needs N GiB more"
fn needs_more_mb(why: &str) -> Option<u64> {
    let n = why.split("needs ").nth(1)?.split(" GiB more").next()?.trim().parse::<f64>().ok()?;
    (n > 0.0).then(|| (n * 1024.0).ceil() as u64)
}

/// What a server that would not load said of the room, when it refused for want of it: the line of its log that says so
/// (an engine's `no room: ...`, "needs about X GiB on CARD; Y GiB are free", or the device out of memory). None: it
/// ended for another reason (a crash)
fn room_refusal(e: &str) -> Option<String> {
    let says = |l: &str| {
        nextsycl_core::Error(l.trim().to_string()).is_no_room() || l.contains(nextsycl_core::NO_ROOM) || place::asked_mb(l).is_some()
    };
    // (`nextsycl <kind> start` says the server's last lines joined by " | ")
    let line = e.split(" | ").find(|l| says(l))?;
    // (the last of them ends with where its logs are: " (/path/to/nextsycl audio logs)")
    let line = match line.rfind(" (") {
        Some(at) if line.trim_end().ends_with(" logs)") => &line[..at],
        _ => line,
    };
    let line = line.split(" - its last lines: ").last().unwrap_or(line).trim();
    Some(line.to_string())
}

/// A server start that failed: 503 no_room (retryable) when the server refused for want of room - with what it said,
/// and the whole error after it (a learned ask reads its figures from it) - else 502, the server ended (a crash)
fn load_failed(id: &str, on: &str, e: String) -> (u16, String) {
    match room_refusal(&e) {
        Some(why) => (503, format!("no room for {id} on {on}: its server refused to load ({why}); it loads once the room is there - {e}")),
        None => (502, e),
    }
}

/// A model's licence field (license, commercial, license_note): its registry entry's, else its model card's; null when
/// neither says
fn licence(m: &Value, cards: &[Value], k: &str) -> Value {
    from_card(m, cards, k)
}

/// A picture-making image model's request rules (`controls`, schema 1: glue/models controls.rs, model-cards/README.md):
/// its registry entry's, else its model card's; null for every other model (describers, OCR, upscalers, background
/// removers make no pictures)
fn controls(m: &Value, cards: &[Value], caps: &[&str]) -> Value {
    if registry::kind_of(m) == "image" && caps.contains(&"generate") { from_card(m, cards, "controls") } else { Value::Null }
}

/// An audio model's longest request, seconds (its entry's, else its model card's `max_seconds`); null for other kinds
/// and audio models whose card states none
fn max_seconds(m: &Value, cards: &[Value]) -> Value {
    if registry::kind_of(m) == "audio" { from_card(m, cards, "max_seconds") } else { Value::Null }
}

/// A field of a model's registry entry, else of its model card (the card it was pulled from, else the one of its id);
/// null when neither has it
pub(super) fn from_card(m: &Value, cards: &[Value], k: &str) -> Value {
    let card = card_of(m, cards);
    Some(&m[k]).filter(|v| !v.is_null()).or_else(|| card.map(|c| &c[k])).cloned().unwrap_or(Value::Null)
}

/// An entry's model card: the one it was pulled from (`catalog`), else the one of its id
pub(super) fn card_of<'a>(m: &Value, cards: &'a [Value]) -> Option<&'a Value> {
    cards.iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|i| !i.is_empty() && c["id"] == i.as_str()))
}

/// A card's free memory, MiB: total less used, less what each load under way (its server's port, the MiB it was
/// placed for) has not taken yet - two loads planned at once on one card must not both count the same free memory
fn free_on(c: &Value, pending: &[(u16, u64)]) -> u64 {
    let free = c["vram_total_mb"].as_u64().unwrap_or(0).saturating_sub(c["vram_used_mb"].as_u64().unwrap_or(0));
    let to_come: u64 = pending.iter().map(|(port, mb)| {
        let has = c["procs"].as_array().into_iter().flatten().filter(|p| p["port"].as_str() == Some(port.to_string().as_str()))
            .map(|p| p["vram_mb"].as_u64().unwrap_or(0)).sum::<u64>();
        mb.saturating_sub(has)
    }).sum();
    free.saturating_sub(to_come)
}

/// A model's files on disk, MiB: what its memory is estimated from when nothing better is known
fn files_mb(m: &Value) -> u64 {
    registry::paths(m).iter().filter(|p| p.is_file()).filter_map(|p| std::fs::metadata(p).ok()).map(|x| x.len() >> 20).sum()
}

/// An image, audio or 3D model (its copies one card each), or a chat model whose cards are a choice (`gpus: '0|1'`): it
/// loads whole on one card (the first of its cards with room). Not one whose one copy spans its cards (`spans: true`).
fn one_card(m: &Value) -> bool {
    (matches!(registry::kind_of(m), "image" | "audio" | "model3d") && !registry::spans(m)) || registry::one_of(m)
}

/// A model's memory on each of its cards `gpus` from its model card's figures, MiB, at most `cap` of each card: one whose
/// one copy spans its cards takes each card's own (`vram_gib_per_card`, in its cards' order; a card past the list the
/// last), else `vram_gib` on each; None when it states none
fn card_figures(m: &Value, gpus: &[usize], cap: &dyn Fn(usize) -> u64) -> Option<BTreeMap<usize, u64>> {
    let mb = |g: f64, i: usize| ((g * 1024.0) as u64).min(cap(i));
    if let Some(per) = registry::vram_per_card(m).filter(|_| registry::spans(m)) {
        let at = |k: usize| per.get(k).or(per.last()).copied().unwrap_or(0.0);
        return Some(gpus.iter().enumerate().map(|(k, i)| (*i, mb(at(k), *i))).collect());
    }
    let g = m["vram_gib"].as_f64().filter(|g| *g > 0.0)?;
    Some(gpus.iter().map(|i| (*i, mb(g, *i))).collect())
}

/// Each card's memory in all, MiB, as the box reports it (`cards`: gpustat's list, a card's place its index): what the
/// plans below size against - never a card's name or an assumed size
pub(super) fn totals_of(cards: &Value) -> Vec<(usize, u64)> {
    cards.as_array().into_iter().flatten().enumerate().filter_map(|(i, c)| c["vram_total_mb"].as_u64().filter(|t| *t > 0).map(|t| (i, t))).collect()
}

/// Card `g`'s memory in all, MiB: its own as reported; a card the list does not have yet, the largest the box reports
/// (a cap no lower than any card here: it can only vouch more, which waits for more room, never less); None when no
/// card is known (nothing is capped then, and nothing places until the cards are read)
pub(super) fn card_total(totals: &[(usize, u64)], g: usize) -> Option<u64> {
    totals.iter().find(|(i, _)| *i == g).map(|(_, t)| *t).or_else(|| totals.iter().map(|(_, t)| *t).max())
}

/// The most a model may be vouched for on a card of `total` MiB: the card less the 1.5 GiB always kept free
/// (MARGIN_MB) and 512 MiB the driver takes; no cap on a card not known
pub(super) fn vouch_cap(total: Option<u64>) -> u64 {
    total.map_or(u64::MAX, |t| t.saturating_sub(MARGIN_MB + 512))
}

/// A model's memory on each of its cards, MiB, from what is known of it (the arithmetic of `Home::vouched_mb`, no I/O):
/// `seen` what it took on each card while it ran here, else its model card's figures, else its files' (`files_mb`)
/// share by kind - each never more than its card holds beside the spare (`vouch_cap` of `total`). Whether it was seen
/// comes with it.
pub(super) fn vouch(m: &Value, gpus: &[usize], seen: Option<&BTreeMap<usize, u64>>, files_mb: u64, total: &dyn Fn(usize) -> Option<u64>) -> (BTreeMap<usize, u64>, bool) {
    let single = one_card(m);
    let cap = |g: usize| vouch_cap(total(g));
    // a model that ran fits the card: a peak seen above what a card may be asked for (an edit's, with its vision tower,
    // touching the card's whole memory) would otherwise refuse the model from then on, its margin never free
    if let Some(seen) = seen {
        if single && !seen.is_empty() {
            let mb = seen.values().copied().max().unwrap_or(0);
            return (gpus.iter().map(|g| (*g, mb.min(cap(*g)))).collect(), true);
        }
        if !single && gpus.iter().all(|i| seen.contains_key(i)) {
            return (gpus.iter().map(|g| (*g, seen[g].min(cap(*g)))).collect(), true);
        }
    }
    if let Some(v) = card_figures(m, gpus, &cap) {
        return (v, false);
    }
    // (a spanning model's files are shared out over its cards, as a chat model's)
    let files = if registry::spans(m) { files_mb / gpus.len().max(1) as u64 } else { files_mb };
    let per = |g: usize| match registry::kind_of(m) {
        // a video model takes its card, less 4 GiB (on a card not known: its files and 4 GiB)
        "video" => total(g).map_or(files + 4096, |t| t.saturating_sub(4096)),
        "image" => files * 105 / 100 + 4096,
        "audio" => files * 110 / 100 + 2048,
        "model3d" => files * 110 / 100 + 6144,
        _ => files / gpus.len().max(1) as u64 + 2048,
    };
    (gpus.iter().map(|g| (*g, per(*g).min(cap(*g)))).collect(), false)
}

/// The cards of `gpus` a picture, sound or 3D model can load on at all: its figure - its model card's `vram_gib` (a spanning
/// model's share on each card), else its files' estimate, never capped - and the 1.5 GiB kept free within the card's
/// whole memory. A model that streams its weights from its files (`streams`) sizes itself to its card: every card. A
/// card not known passes (the room plan then waits for it). Err, saying what it needs and what each card holds, when no
/// card is left - or, for a model whose one copy spans its cards, when any one is short: it is refused, not tried.
/// A GPU run holding any one of `m`'s cards keeps it off them all: a model spread over its cards (a chat model's layers
/// split over them, or one copy spanning them). A one-of model (gpus '0|1') loads whole on any one of them, so only a
/// run holding every one of them keeps it off
pub(super) fn needs_all_cards(m: &Value) -> bool {
    (registry::kind_of(m) == "llm" && !registry::one_of(m)) || registry::spans(m)
}

pub(super) fn cards_it_fits(m: &Value, gpus: &[usize], files_mb: u64, total: &dyn Fn(usize) -> Option<u64>) -> Result<Vec<usize>, String> {
    if m["streams"] == true || !matches!(registry::kind_of(m), "image" | "audio" | "model3d") {
        return Ok(gpus.to_vec());
    }
    let (need, _) = vouch(m, gpus, None, files_mb, &|_| None);
    let short: Vec<(usize, u64, u64)> = gpus.iter().filter_map(|g| {
        let (n, t) = (need.get(g).copied().unwrap_or(0), total(*g)?);
        (n + MARGIN_MB > t).then_some((*g, n, t))
    }).collect();
    let fits: Vec<usize> = gpus.iter().copied().filter(|g| !short.iter().any(|s| s.0 == *g)).collect();
    if short.is_empty() || (!registry::spans(m) && !fits.is_empty()) {
        return Ok(fits);
    }
    let gib = |mb: u64| mb as f64 / 1024.0;
    let each: Vec<String> = short.iter().map(|(g, n, t)| format!("{:.1} GiB on GPU {g}, which holds {:.1} GiB", gib(*n), gib(*t))).collect();
    Err(format!("{} cannot load on its cards: it needs {} (with {:.1} GiB kept free) - a model larger than its cards is refused, not tried",
                s(m, "id"), each.join("; "), gib(MARGIN_MB)))
}

/// The arguments that start an image, audio or 3D server: `<kind> start ID --gpu N --port P ...`; a model whose one copy
/// spans its cards (`gpus`, more than one) is started on all of them with `--gpus A,B` too (`--gpu` its first, for what
/// reads that). `idle_exit`: the seconds after which it ends itself when idle.
fn start_args(kind: &str, id: &str, slot: usize, port: u16, gpus: &[usize], host: &str, idle_exit: Option<u64>) -> Vec<String> {
    let mut args = vec![kind.to_string(), "start".into(), id.into(), "--gpu".into(), gpus.first().copied().unwrap_or(0).to_string()];
    if gpus.len() > 1 {
        args.extend(["--gpus".into(), gpus.iter().map(|g| g.to_string()).collect::<Vec<_>>().join(",")]);
    }
    args.extend(["--port".into(), port.to_string(), "--host".into(), host.to_string(), "--wfe".into(), "--slot".into(), slot.to_string()]);
    if let Some(secs) = idle_exit {
        args.extend(["--idle-exit".into(), secs.to_string()]);
    }
    args
}

/// A one-of chat model's card from its cards' room plans, in its order of preference: the first it fits on now
/// (nothing to stop), else the first it fits on once idle work there stops, else the first (it waits there)
fn pick_card(plans: &[(usize, Option<Vec<Holder>>)]) -> usize {
    plans.iter().position(|(_, p)| p.as_ref().is_some_and(Vec::is_empty)).or_else(|| plans.iter().position(|(_, p)| p.is_some())).unwrap_or(0)
}

/// A chat model whose model card spreads one copy over every card (`gpus: all`; its title says "both GPUs"): it
/// does not fit on fewer, so its cards are not a choice (an image or audio model's `all` is where its copies may go)
pub(crate) fn spans_all(m: &Value, model_cards: &[Value]) -> bool {
    registry::kind_of(m) == "llm"
        && model_cards.iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|id| !id.is_empty() && c["id"] == id.as_str()))
            .is_some_and(|c| s(c, "gpus") == "all")
}

/// An entry's `gpus` for the cards `g`: a one-of model's stay a choice ("0|1"), others are spread over them ("0,1")
fn gpus_value(m: &Value, g: &[usize]) -> String {
    g.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(if registry::one_of(m) { "|" } else { "," })
}

/// The cards processes of model `id` hold memory on, in the named cards
fn held_on(cards: &Value, id: &str) -> Vec<usize> {
    cards.as_array().into_iter().flatten().filter(|c| c["procs"].as_array().into_iter().flatten().any(|p| p["model_id"] == id))
        .filter_map(|c| c["index"].as_u64()).map(|g| g as usize).collect()
}

/// The card the server listening on `port` is on (its process's --port), in the named cards
fn card_of_port(cards: &Value, port: u16) -> Option<usize> {
    let port = port.to_string();
    cards.as_array()?.iter().find(|c| c["procs"].as_array().into_iter().flatten().any(|p| p["port"].as_str() == Some(port.as_str())))
        .and_then(|c| c["index"].as_u64()).map(|g| g as usize)
}

/// Every card the server listening on `port` holds memory on (a model whose one copy spans cards: more than one)
fn cards_of_port(cards: &Value, port: u16) -> Vec<usize> {
    let port = port.to_string();
    cards.as_array().into_iter().flatten().filter(|c| c["procs"].as_array().into_iter().flatten().any(|p| p["port"].as_str() == Some(port.as_str())))
        .filter_map(|c| c["index"].as_u64()).map(|g| g as usize).collect()
}

/// One of the kind's servers (the scheduler's type): its slot, port, model, and whether it loads or has work
pub(crate) type Slot = room::Server;

/// A request's server, chosen by `ensure`: counted as having work until dropped (after the answer); a request (not
/// `ensure_quiet`'s: a load, the page's polling) is the model's last request then (timing.rs)
pub(crate) struct Lease<'a> {
    target: Target,
    pub(crate) port: u16,
    home: &'a Home,
    /// the model, when this is a request
    request: Option<String>,
}

impl std::ops::Deref for Lease<'_> {
    type Target = Target;
    fn deref(&self) -> &Target {
        &self.target
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if let Some(n) = self.home.inflight.lock().unwrap().get_mut(&self.port) {
            *n = n.saturating_sub(1);
        }
        if let Some(id) = &self.request {
            self.home.usage.lock().unwrap().entry(self.port).or_default().end(id, now());
        }
    }
}

/// Whether an image model that draws can describe a picture itself (image.describe `describer: native`, capability
/// `describe_native`): a native describer card reads its card's text encoder file
pub(crate) fn describes_native(m: &Value, all: &[Value], cards: &[Value]) -> bool {
    registry::kind_of(m) == "image" && crate::describe::Family::of_arch(&s(m, "arch")).is_some()
        && crate::describe::native_for_model(&s(m, "id"), all, cards).is_ok()
}

/// What a model can do, in neutral words (a client picks a model by them, on any box): its tags, and the /rpc
/// methods that take it
/// The canvas an image model takes (`max_pixels`, `min_side`, `max_side`, `grid`), for the archs that say it: the
/// engines' own limits (image/h3image `MAX_PIXELS` / `MAX_SIDE` / `MIN_SIDE` / `GRID`, image/ph3image `MAX_PIXELS`)
pub(crate) fn size_limits(m: &Value) -> Option<(u64, u32, u32, u32)> {
    let (max_pixels, max_side, grid) = match (m["kind"].as_str()?, m["arch"].as_str()?) {
        ("image", "minimax-h3-image") => (20u64 * 1024 * 1024, 5056, 32),
        ("image", "p-h3-image") => (8_912_896, 8_912_896 / 256, 32),
        _ => return None,
    };
    Some((max_pixels, 256, max_side, grid))
}

pub(crate) fn capabilities(m: &Value) -> (Vec<&'static str>, Vec<&'static str>) {
    let arch = s(m, "arch");
    let speech = |c: &str| m["speech"].as_array().is_some_and(|a| a.iter().any(|x| x == c));
    match registry::kind_of(m) {
        "llm" => {
            let mut c = vec!["chat", "stream"];
            if m["tools"] == true {
                c.push("tools");
            }
            // a vision tower: pictures in chat, and image.describe (a picture to its prompt)
            if super::api::reads_pictures(m) {
                c.extend(["vision", "describe"]);
                return (c, vec!["llm.chat", "image.describe"]);
            }
            (c, vec!["llm.chat"])
        }
        "image" if arch.contains("ocr") => (vec!["ocr", "read_pages", "pdf"], vec!["image.ocr"]),
        // an image model's text encoder as a describer (image.describe describer native): it reads, it does not draw
        "image" if arch == crate::describe::NATIVE_ARCH => (vec!["vision", "describe"], vec!["image.describe"]),
        "image" if arch == "realesrgan" || arch == "waifu2x" => (vec!["upscale", "upscale_video", "tiles"], vec!["image.upscale", "video.upscale"]),
        // a clip upscaled whole (frames in chunks together: steady over time)
        "image" if arch == "seedvr2" => (vec!["upscale", "upscale_video", "temporal"], vec!["image.upscale", "video.upscale"]),
        // a clip upscaled as one stream (a KV cache over the frames before: no seams)
        "image" if arch == "flashvsr" => (vec!["upscale", "upscale_video", "temporal", "stream"], vec!["image.upscale", "video.upscale"]),
        "image" if arch == "starvector" => (vec!["vectorize", "svg"], vec!["image.vectorize", "image.svg"]),
        "image" if arch == "unlimited-svg" => (vec!["vectorize", "svg", "long_svg"], vec!["image.svg", "image.vectorize"]),
        "image" if matches!(arch.as_str(), "birefnet" | "isnet" | "rmbg3") => (vec!["remove_background", "mask", "rgba"], vec!["image.remove_background"]),
        // a model that takes a picture apart into RGBA layers (image.layers): it does not draw from a prompt
        "image" if arch == "qwen-image-layered" => (vec!["layers", "rgba", "caption"], vec!["image.layers"]),
        // a depth estimator: video.control's depth control video
        "image" if arch == "depth-anything-v2" => (vec!["depth"], vec!["video.control"]),
        "image" => {
            let mut c = vec!["generate", "edit", "compose", "img2img", "loras"];
            // a few-step preset: Qwen-Image's sigmas, or MiniMax-H3-Image's step count of 4 or fewer (the pDMD 2-step card)
            let h3i_steps = m["env"]["NS_H3I_STEPS"].as_str().and_then(|v| v.trim().parse::<u32>().ok()).or_else(|| m["env"]["NS_H3I_STEPS"].as_u64().map(|v| v as u32));
            if m["env"]["NS_QI_SIGMAS"].is_string() || h3i_steps.is_some_and(|n| n <= 4) {
                c.push("few_step");
            }
            // transparent pictures (rgba: true): Qwen-Image 2.1's RGBA VAE, its prompt given the alpha sentences
            if arch == "qwen-image-2.1" {
                c.push("rgba");
            }
            (c, vec!["image.generate", "image.edit"])
        }
        "audio" if arch == "whisper" => (vec!["transcribe", "speech_to_text", "word_timestamps", "language_detection", "translate_to_english"], vec!["audio.transcribe"]),
        // a voice isolator: a recording's voice and background; the causal one renders it as its live stream would
        "audio" if arch == "voice-isolator" => {
            let mut c = vec!["isolate", "voice_isolation", "background", "48khz"];
            if m["id"].as_str().is_some_and(|id| id.contains("realtime")) {
                c.extend(["causal", "lookahead"]);
            }
            (c, vec!["audio.isolate"])
        }
        // a voice converter (CosyVoice3): a recording re-spoken in another voice; it reads no text aloud
        "audio" if arch == "cosyvoice3" => (vec!["voice_conversion", "convert", "24khz"], vec!["audio.styletransfer"]),
        // a singing voice converter (Seed-VC): a recording re-sung in another voice, its melody kept (pitch_shift semitones on request)
        "audio" if arch == "seedvc" => (vec!["voice_conversion", "convert", "singing", "44khz"], vec!["audio.styletransfer"]),
        // a live conversation only (Haru-4B): /v1/realtime, nothing read aloud - no audio.speak; `lockstep` a frame in, a frame out
        "audio" if speech("realtime") && m["speech"].as_array().is_some_and(|a| a.iter().all(|x| x == "realtime" || x == "lockstep")) => {
            let mut c = vec!["realtime"];
            if speech("lockstep") {
                c.push("lockstep");
            }
            (c, vec![])
        }
        "audio" if m["speech"].is_array() => {
            let mut c = vec!["speech"];
            // a live conversation as well (Sophon-Realtime): /v1/realtime
            if speech("realtime") {
                c.push("realtime");
            }
            if speech("voices") {
                c.push("builtin_voices");
            }
            if speech("clone") {
                c.extend(["clone", "saved_voices", "continue_from"]);
            }
            // saved voices fitted for it (a model without an encoder: experimental)
            if speech("enrolled") {
                c.push("enrolled_voices");
            }
            if speech("design") {
                c.push("voice_design");
            }
            // a cloned voice steered by an instruction (a recording and instructions together)
            if speech("direction") {
                c.push("voice_direction");
            }
            // vocal events inline in the text ("(laugh)", "[笑]")
            if speech("events") {
                c.push("vocal_events");
            }
            // a script of several speakers, each its own voice (voices / ref_audios)
            if speech("speakers") {
                c.push("multi_speaker");
            }
            let mut methods = vec!["audio.speak"];
            // its words changed in a recording, the rest kept (speech editing: ZONOS3-Mini)
            if speech("edit") {
                c.push("speech_edit");
                methods.push("audio.edit");
            }
            if speech("design") {
                methods.push("audio.voices.design");
            }
            (c, methods)
        }
        // sound effects from a description (MOSS-SoundEffect): audio.generate without lyrics, no music
        "audio" if arch == "mosssfx" => (vec!["sound_effects", "48khz"], vec!["audio.generate"]),
        "audio" => (vec!["song", "lyrics", "instrumental"], vec!["audio.generate"]),
        "model3d" => {
            // what its card says it does (`does`): generate (meshes from pictures), texture, views (several), rig, animate,
            // refine (a coarse mesh made finer like its picture)
            let does = |c: &str| m["does"].as_array().is_some_and(|a| a.iter().any(|x| x == c));
            let mut c = Vec::new();
            let mut methods = Vec::new();
            if does("generate") && does("splat") {
                // 3D Gaussian splats (a PLY) rather than a mesh
                c.extend(["splats", "image_to_3d", "ply"]);
                methods.push("model3d.generate");
            } else if does("generate") {
                c.extend(["mesh", "image_to_3d", "glb"]);
                if does("texture") {
                    c.push("texture");
                }
                if does("views") {
                    c.push("multi_view");
                }
                if does("paint") {
                    c.push("paint");
                }
                methods.push("model3d.generate");
            } else if does("paint") {
                // a paint-only model: model3d.generate with a mesh (or file) paints it
                c.extend(["texture", "paint"]);
                methods.push("model3d.generate");
            }
            if does("refine") {
                // a coarse mesh and its picture to a finer mesh (Hi3D): model3d.refine, or model3d.generate naming it with a mesh
                c.extend(["refine", "mesh", "glb"]);
                methods.push("model3d.refine");
            }
            if does("rig") {
                c.extend(["rig", "skeleton", "skin_weights"]);
            }
            if does("animate") {
                c.extend(["animate", "text_to_motion"]);
            }
            if does("rig") || does("animate") {
                methods.push("model3d.rig");
            }
            (c, methods)
        }
        // a draft made again at 2K (its card: does regen2k): video.generate with regen2k naming the draft, nothing else
        "video" if m["does"].as_array().is_some_and(|a| a.iter().any(|x| x == "regen2k")) => (vec!["regenerate_2k", "video_to_video", "sound"], vec!["video.generate"]),
        "video" => {
            // pi-H3 (minimax-h3-pi-*): no ControlNet or masks, voices only over Ref2VA (its experimental -ref2va cards)
            let (id, pi) = (s(m, "id"), s(m, "id").starts_with("minimax-h3-pi-"));
            let mut c = vec!["text_to_video", "image_to_video", "sound", "chain", "first_last_frame"];
            if !pi || id.contains("ref2va") {
                c.push("voice_reference");
            }
            if id.contains("ref2va") {
                c.extend(["reference_images", "reference_videos"]);
            }
            // the ControlNet: on every H3 denoiser but pi-H3's (Ref2VA's too, beside its references: video.control.refs)
            if !pi {
                c.extend(["controlnet", "inpaint"]);
            }
            (c, vec!["video.generate"])
        }
        _ => (Vec::new(), Vec::new()),
    }
}

pub(crate) fn s(m: &Value, k: &str) -> String {
    m.get(k).and_then(Value::as_str).unwrap_or("").to_string()
}

impl Home {
    pub(crate) fn ncards(&self) -> usize {
        self.cards.lock().unwrap().as_array().map_or(0, Vec::len).max(1)
    }

    /// An entry's cards: its `gpus` ("all", "1", "0,1")
    pub(crate) fn gpus_of(&self, m: &Value) -> Vec<usize> {
        let g = s(m, "gpus");
        if g.is_empty() || g == "all" {
            if registry::kind_of(m) == "llm" && g.is_empty() { return vec![0] }
            return (0..self.ncards()).collect();
        }
        // ("0|1": one of them, in that order of preference - see one_card)
        let v = registry::gpu_list(&g);
        if v.is_empty() { vec![0] } else { v }
    }

    fn port_of(&self, kind: &str) -> u16 {
        match kind {
            "image" => self.o.ports.image,
            "audio" => self.o.ports.audio,
            "model3d" => self.o.ports.model3d,
            "video" => self.o.ports.video,
            _ => self.o.ports.switch,
        }
    }

    pub(crate) fn target(&self, kind: &str) -> Target {
        Target::Tcp(format!("127.0.0.1:{}", self.port_of(kind)))
    }

    /// Where a chat request goes: the switcher when one runs (it loads the model the request names), else the chat
    /// server, `model` (or the one loaded, or the first enabled) loaded first
    pub(crate) fn chat_target(&self, model: Option<&str>) -> Result<Target, (u16, String)> {
        *self.chat_last.lock().unwrap() = now();
        // a card's chat model not downloaded: refused (409 model_not_downloaded), or with NS_AUTO_PULL fetched first
        if let Some(id) = model {
            self.need_downloaded(id, None, true)?;
        }
        if listening(self.o.ports.switch) {
            // the switcher loads the model named: the room for it first, as any load
            if let Some(id) = model {
                self.chat_room(id)?;
            }
            return Ok(self.target("llm"));
        }
        let all = self.models();
        let chat = |m: &&Value| registry::kind_of(m) == "llm" && m["enabled"] != false;
        let id = model.filter(|id| all.iter().filter(chat).any(|m| m["id"] == *id)).map(str::to_string)
            .or_else(|| self.chat_loaded(&all))
            .or_else(|| all.iter().find(chat).map(|m| s(m, "id")))
            .ok_or((409, "no chat model is enabled (system.enable)".to_string()))?;
        self.load(&id)?;
        Ok(Target::Tcp(format!("127.0.0.1:{}", self.o.ports.llm)))
    }

    /// The chat server for `id` started by this page (no studio to ask): the one running stopped first
    fn chat_start(&self, id: &str) -> Result<(), (u16, String)> {
        let _g = self.kind_lock["llm"].lock().unwrap();
        if self.chat_loaded(&self.models()).as_deref() == Some(id) {
            return Ok(());
        }
        if listening(self.o.ports.llm) {
            self.exec("llm stop (another model)".into(), &["llm".into(), "stop".into()]).map_err(|e| (500, e))?;
        }
        let port = self.o.ports.llm.to_string();
        let mut args: Vec<String> = vec!["llm".into(), "start".into(), id.into(), "--port".into(), port];
        // a one-of model on the card chat_room chose for it
        if let Some(g) = self.models().iter().find(|m| m["id"] == id).filter(|m| registry::one_of(m)).and_then(|_| registry::chat_gpu(&*self.o.cfg, id)) {
            args.extend(["--gpu".into(), g.to_string()]);
        }
        self.exec(format!("llm start {id}"), &args).map_err(|e| (500, e))?;
        Ok(())
    }

    /// The memory a model takes on each of its cards, MiB: as seen while it ran, else its model card's `vram_gib` (as
    /// measured where it runs), else from its files' sizes - never more than a card holds beside the spare. An image or
    /// audio model loads whole on one of its cards: what it takes there, for each.
    /// `totals`: each card's memory in all (`totals_of`), a card's own figure capped by it (`vouch`).
    pub(super) fn vouched_mb(&self, m: &Value, totals: &[(usize, u64)]) -> (BTreeMap<usize, u64>, bool) {
        let id = s(m, "id");
        let gpus = self.gpus_of(m);
        let seen = self.seen.lock().unwrap().get(&id).cloned();
        vouch(m, &gpus, seen.as_ref(), files_mb(m), &|g| card_total(totals, g))
    }

    /// Of what a model is vouched for on each card, MiB: the part that is not its weights - the working memory it
    /// needs to run without running out (KV for its context, arenas, an image's or a song's activations). Its entry's
    /// or its model card's `headroom_gib` (as measured: steady vs peak), else what is vouched less its files' share of
    /// the card (an llm's files split over its cards; an image, audio or video model's whole on each). None known (0):
    /// files at least what is vouched - weights partly off the card (host-mirrored or streamed experts).
    /// Whether it was given (else derived from the files) comes with it.
    fn headroom_mb(m: &Value, cards: &[Value], vouch: &BTreeMap<usize, u64>) -> (BTreeMap<usize, u64>, bool) {
        let card = cards.iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|id| !id.is_empty() && c["id"] == id.as_str()));
        let given = m["headroom_gib"].as_f64().or_else(|| card.and_then(|c| c["headroom_gib"].as_f64())).filter(|g| *g >= 0.0);
        if let Some(g) = given {
            return (vouch.iter().map(|(i, mb)| (*i, ((g * 1024.0) as u64).min(*mb))).collect(), true);
        }
        let paths: std::collections::BTreeSet<_> = registry::paths(m).into_iter().filter(|p| p.is_file()).collect();
        let files: u64 = paths.iter().filter_map(|p| std::fs::metadata(p).ok()).map(|x| x.len() >> 20).sum();
        let weights = match registry::kind_of(m) {
            _ if registry::spans(m) => files / vouch.len().max(1) as u64,
            "llm" => files / vouch.len().max(1) as u64,
            _ => files,
        };
        (vouch.iter().map(|(i, mb)| (*i, if files > 0 { mb.saturating_sub(weights) } else { 0 })).collect(), false)
    }

    /// What the studio says of the chat card: (selected mode, the mode starting)
    pub(super) fn chat_mode(&self) -> (Option<String>, Option<String>) {
        let v = call_for(&self.target("video"), "POST", "/internal_api/studio/llm.mode", Some(&json!({})), 4).ok().map(|v| v.get("result").cloned().unwrap_or(v));
        let g = |k: &str| v.as_ref().and_then(|v| v[k].as_str()).map(str::to_string);
        (g("mode"), g("starting"))
    }

    /// The registered chat model the chat server answers as now
    pub(crate) fn chat_loaded(&self, all: &[Value]) -> Option<String> {
        let v = call_for(&Target::Tcp(format!("127.0.0.1:{}", self.o.ports.llm)), "GET", "/v1/models", None, 3).ok()?;
        let m = v["data"].get(0)?;
        if m["status"]["value"].as_str().unwrap_or("loaded") != "loaded" {
            return None;
        }
        let cur = m["id"].as_str()?;
        all.iter().filter(|x| registry::kind_of(x) == "llm" && cur.ends_with(&s(x, "id"))).max_by_key(|x| s(x, "id").len()).map(|x| s(x, "id"))
    }

    /// The kind's servers' ports, the first's first (image, audio and model3d have a second when its port is set)
    pub(crate) fn slots(&self, kind: &str) -> Vec<u16> {
        let p = &self.o.ports;
        match kind {
            "image" => [p.image, p.image2].into_iter().filter(|x| *x != 0).collect(),
            "audio" => [p.audio, p.audio2].into_iter().filter(|x| *x != 0).collect(),
            "model3d" => [p.model3d, p.model3d2].into_iter().filter(|x| *x != 0).collect(),
            _ => vec![self.port_of(kind)],
        }
    }

    /// Each of the kind's servers: what it holds (the ones that answer), and whether it has work - its own or requests
    /// sent on from here
    pub(super) fn servers(&self, kind: &str) -> Vec<Slot> {
        self.slots(kind).into_iter().enumerate().map(|(slot, port)| {
            let sent = self.inflight.lock().unwrap().get(&port).copied().unwrap_or(0);
            // a server with a request from here is working on it and may not answer until it is done: an image
            // server mid-picture held system.state and system.busy for 6 s a server, past the platform's 8 s, and
            // the box went "offline" for the start of every picture (2026-10-22) - what it said last, busy
            let last = (sent > 0).then(|| self.answers.lock().unwrap().get(&port).cloned()).flatten();
            let st = last.map(|(m, l, _)| (m, l, true)).or_else(|| self.server_at(port));
            // a load started here that does not answer yet: its model, loading (so no other kind plans as if the card held nothing)
            let starting = if st.is_none() { self.pending.lock().unwrap().iter().find(|p| p.port == port && p.answered.is_none()).map(|p| p.model.clone()) } else { None };
            Slot { slot, port, model: st.as_ref().map(|x| x.0.clone()).or(starting.clone()), loading: st.as_ref().is_some_and(|x| x.1) || starting.is_some(),
                   busy: st.as_ref().is_some_and(|x| x.2) || sent > 0, inflight: sent }
        }).collect()
    }

    /// Every place work runs, and on which card: the image and audio servers (two each when the second port is set),
    /// the video daemon's GPUs, the chat server's cards
    pub(crate) fn work_slots(&self, all: &[Value], cards: &Value) -> Vec<Value> {
        let mut v = Vec::new();
        for kind in ["image", "audio", "model3d"] {
            if !all.iter().any(|m| registry::kind_of(m) == kind && m["enabled"] != false) {
                continue;
            }
            for x in self.servers(kind) {
                let mut row = json!({"kind": kind, "slot": x.slot, "port": x.port, "gpu": card_of_port(cards, x.port),
                                     "model": x.model, "loading": x.loading, "busy": x.busy && !x.loading, "up": x.model.is_some()});
                // a server whose one copy spans cards: every card it holds memory on
                let on = cards_of_port(cards, x.port);
                if on.len() > 1 {
                    row["gpus"] = json!(on);
                }
                v.push(row);
            }
        }
        if all.iter().any(|m| registry::kind_of(m) == "video" && m["enabled"] != false) {
            if let Ok(st) = call_for(&self.target("video"), "GET", "/internal_api/engine/status", None, 4) {
                for g in st["gpus"].as_array().into_iter().flatten() {
                    v.push(json!({"kind": "video", "slot": g["gpu"], "gpu": g["gpu"], "model": video_model(g),
                                  "loading": false, "busy": !g["running"].is_null(), "up": g["engine"].as_str().is_some_and(|e| e != "unloaded")}));
                }
            }
        }
        if let Some(id) = all.iter().any(|m| registry::kind_of(m) == "llm").then(|| self.chat_loaded(all)).flatten() {
            let m = all.iter().find(|m| m["id"] == id.as_str());
            let mut gpus = m.map(|m| self.gpus_of(m)).unwrap_or_default();
            // a one-of model is on one of its cards: the one it holds memory on, else the one chosen for it
            if m.is_some_and(registry::one_of) {
                let on = held_on(cards, &id).into_iter().find(|g| gpus.contains(g)).or_else(|| registry::chat_gpu(&*self.o.cfg, &id));
                gpus = on.map_or(gpus, |g| vec![g]);
            }
            v.push(json!({"kind": "llm", "slot": 0, "gpu": gpus.first(), "gpus": gpus, "model": id, "loading": false, "busy": false, "up": true}));
        }
        v
    }

    /// The models the kind's servers hold
    pub(crate) fn loaded_of(&self, kind: &str) -> Vec<String> {
        self.slots(kind).into_iter().filter_map(|p| self.server_at(p).map(|x| x.0)).collect()
    }

    /// Where to fetch a file the kind's servers made (they share the output directory): a server that answers
    pub(crate) fn file_target(&self, kind: &str) -> Target {
        let p = self.slots(kind).into_iter().find(|p| listening(*p)).unwrap_or(self.port_of(kind));
        Target::Tcp(format!("127.0.0.1:{p}"))
    }

    /// The image or audio server on `port`: its model, whether it is loading, whether it is busy - when one answers
    fn server_at(&self, port: u16) -> Option<(String, bool, bool)> {
        let t = Target::Tcp(format!("127.0.0.1:{port}"));
        let info = call_for(&t, "GET", "/internal_api/info", None, 3).ok()?;
        let p = call_for(&t, "GET", "/internal_api/progress", None, 3).unwrap_or(json!({}));
        let st = (s(&info, "model"), info["loading"] == true, p["busy"] == true || p["waiting"].as_u64().unwrap_or(0) > 0);
        self.answers.lock().unwrap().insert(port, st.clone());
        // its times (a server that says none: the load from when this door first saw it loaded)
        if !st.1 && !st.0.is_empty() {
            self.usage.lock().unwrap().entry(port).or_default().holds(&st.0, now());
            self.server_times.lock().unwrap().insert(port, json!({"model": st.0, "loaded_at": info["loaded_at"], "idle_exit_s": info["idle_exit_s"],
                                                                  "idle_since": info["idle_since"]}));
        }
        Some(st)
    }

    /// The video daemon's engines (their model ids) and the ones loaded on a GPU, when it runs
    pub(super) fn video_daemon(&self) -> Option<VideoDaemon> {
        video_daemon_of(&call_for(&self.target("video"), "GET", "/internal_api/engine/status", None, 4).ok()?)
    }
}

/// `video_daemon` from the daemon's /engine/status
fn video_daemon_of(v: &Value) -> Option<VideoDaemon> {
    let names = v["engines"].as_array()?.iter().filter_map(|e| e["name"].as_str().map(str::to_string)).collect();
    // a slot's engine is "unloaded" or holds a denoiser (by its model id)
    let loaded = video_loaded(v).filter_map(|g| Some((video_model(g)?.to_string(), g["gpu"].as_u64()? as usize, !g["running"].is_null())))
        .collect();
    Some((names, loaded))
}

/// The daemon's GPU slots with an engine (loading or loaded), from its /engine/status
fn video_loaded(v: &Value) -> impl Iterator<Item = &Value> {
    v["gpus"].as_array().into_iter().flatten().filter(|g| g["engine"].as_str().is_some_and(|e| e != "unloaded"))
}

/// A video model's loaded copies from the daemon's /engine/status: a GPU slot whose engine is loaded (it says when) or
/// running a clip; its idle unload is the daemon's (`unload_in_seconds`)
fn video_copies(v: &Value, id: &str, at: f64) -> Vec<Copy> {
    video_loaded(v).filter(|g| video_model(g) == Some(id))
        .filter(|g| !g["loaded_at"].is_null() || g["engine"] == "loaded" || !g["running"].is_null())
        .map(|g| Copy { gpu: g["gpu"].as_u64().map(|x| x as usize), gpus: Vec::new(), port: None, busy: !g["running"].is_null(),
                        loaded_at: g["loaded_at"].as_f64(), last_request_at: g["last_request_at"].as_f64(),
                        unload_at: g["unload_in_seconds"].as_f64().map(|u| at + u) })
        .collect()
}

/// The chat model's copy: the chat server's times (its /server/requests), its card(s), and when it idle-unloads - the
/// switcher's clock when one runs (its GET /idle), else this door's (`idle_minutes` from the last chat request)
struct ChatTimes {
    requests: Option<Value>,
    switcher: Option<Value>,
}

impl ChatTimes {
    fn copy(&self, id: &str, gpus: Vec<usize>, port: u16, door_idle_s: Option<f64>, door_last: f64, at: f64) -> Copy {
        let r = self.requests.as_ref();
        let busy = r.and_then(|r| r["active"].as_array()).is_some_and(|a| !a.is_empty());
        let loaded_at = r.and_then(|r| r["loaded_at"].as_f64());
        // (a chat server before it said: its last request that ended)
        let last = r.and_then(|r| r["last_request_at"].as_f64().or_else(|| r["done"][0]["ended"].as_f64()));
        let unload_at = match &self.switcher {
            Some(sw) if sw["loaded"] == id && sw["stays"] != true => {
                sw["idle_unload_s"].as_f64().map(|after| at - sw["idle_s"][id].as_f64().unwrap_or(0.0) + after)
            }
            Some(_) => None,
            None => timing::unload_at(door_idle_s, Some(last.map_or(door_last, |l| l.max(door_last))), loaded_at),
        };
        Copy { gpu: gpus.first().copied(), gpus: if gpus.len() > 1 { gpus } else { Vec::new() }, port: Some(port), busy, loaded_at, last_request_at: last, unload_at }
    }
}

impl Home {
    /// The chat server's /server/requests (the requests running and the last ones, its times)
    pub(super) fn chat_requests(&self) -> Option<Value> {
        let dir = self.o.cfg.get("NS_SOCKET_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| {
            std::path::PathBuf::from(std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into())).join("nextsycl")
        });
        call_for(&Target::Unix(dir.join("nextsycl.sock")), "GET", "/internal_api/server/requests", None, 3).ok()
    }

    /// An image, audio or 3D server's copy of `id` on `slot` (one that holds it, loaded): its load (what the server
    /// says, else when this door first saw it), the requests sent on from here, and its own idle exit
    fn server_copy(&self, x: &Slot, id: &str, cards: &Value) -> Copy {
        let use_ = self.usage.lock().unwrap().get(&x.port).filter(|u| u.model == id).cloned().unwrap_or_default();
        let st = self.server_times.lock().unwrap().get(&x.port).filter(|t| t["model"] == id).cloned().unwrap_or(Value::Null);
        let server_busy = self.answers.lock().unwrap().get(&x.port).is_some_and(|a| a.0 == id && a.2);
        let on = cards_of_port(cards, x.port);
        let loaded_at = st["loaded_at"].as_f64().or((use_.seen_at > 0.0).then_some(use_.seen_at));
        let unload_at = match (st["idle_exit_s"].as_f64(), st["idle_since"].as_f64()) {
            (Some(after), Some(since)) if after > 0.0 => Some(since + after),
            _ => None,
        };
        // (a request this door saw before the server's load - the one that started it, or one before a restart of the
        // same model on the same port - is not since the load)
        let last = use_.last_request_at.filter(|t| st["loaded_at"].as_f64().is_none_or(|l| *t >= l));
        Copy { gpu: card_of_port(cards, x.port), gpus: if on.len() > 1 { on } else { Vec::new() }, port: Some(x.port),
               busy: server_busy || use_.working > 0, loaded_at, last_request_at: last, unload_at }
    }

    /// Every registered model (LoRAs aside): kind, enabled, cards, state, memory vouched for
    pub(crate) fn model_states(&self, all: &[Value], cards: &Value) -> Vec<Value> {
        let totals = totals_of(cards);
        let loading = self.loading.lock().unwrap().clone();
        let need = |k: &str| all.iter().any(|m| registry::kind_of(m) == k);
        let chat = if need("llm") { (self.chat_loaded(all), self.chat_mode()) } else { (None, (None, None)) };
        let image = if need("image") { self.servers("image") } else { Vec::new() };
        let audio = if need("audio") { self.servers("audio") } else { Vec::new() };
        let m3d = if need("model3d") { self.servers("model3d") } else { Vec::new() };
        let slots_of = |k: &str| -> &Vec<Slot> { match k { "image" => &image, "audio" => &audio, _ => &m3d } };
        let vstatus = if need("video") { call_for(&self.target("video"), "GET", "/internal_api/engine/status", None, 4).ok() } else { None };
        let video = vstatus.as_ref().and_then(video_daemon_of);
        // the chat model's times: its server's, and the switcher's idle clock (asked only while one is loaded)
        let chat_times = chat.0.as_ref().map(|_| ChatTimes {
            requests: self.chat_requests(),
            // (a switcher that does not say: no unload_in_s)
            switcher: listening(self.o.ports.switch).then(|| call_for(&self.target("llm"), "GET", "/internal_api/idle", None, 3).unwrap_or(json!({}))),
        });
        let at = now();
        // the model cards, read once: for the headroom of entries registered before cards carried it
        // and whether a chat model spans every card
        let mc = if all.iter().all(|m| m.get("headroom_gib").is_some()) && !need("llm") { Vec::new() } else { self.o.cfg.cards() };
        // and for an image model whether its text encoder describes (a native describer card reads its file)
        let dc = if need("image") && mc.is_empty() { self.o.cfg.cards() } else { Vec::new() };
        let dc = if mc.is_empty() { &dc } else { &mc };
        // and for every model its summary and licence (license, commercial, license_note: its entry's, else its card's), what it
        // reads inline in its text (annotations, annotations_note), and for a picture-making one its request rules
        // (controls)
        let lc_read;
        let lc = if dc.is_empty() { lc_read = self.o.cfg.cards(); &lc_read } else { dc };
        let holds = self.holds();
        all.iter().filter(|m| registry::kind_of(m) != "lora").map(|m| {
            let (id, kind) = (s(m, "id"), registry::kind_of(m).to_string());
            let enabled = m["enabled"] != false;
            let gpus = self.gpus_of(m);
            let (mut vouch, measured) = self.vouched_mb(m, &totals);
            // an image or audio model allowed several cards counts on the ones its copies are on, else the first it tries
            if one_card(m) && vouch.len() > 1 {
                let on: Vec<usize> = held_on(cards, &id).into_iter().filter(|g| vouch.contains_key(g)).collect();
                let on = if on.is_empty() { vec![gpus[0]] } else { on };
                vouch.retain(|g, _| on.contains(g));
            }
            let (headroom, headroom_given) = Self::headroom_mb(m, &mc, &vouch);
            let mut state = match kind.as_str() {
                "llm" if chat.0.as_deref() == Some(id.as_str()) => "loaded",
                "llm" if chat.1 .1.as_deref() == Some(id.as_str()) => "loading",
                "image" | "audio" | "model3d" => {
                    let mine: Vec<&Slot> = slots_of(&kind).iter().filter(|x| x.model.as_deref() == Some(id.as_str())).collect();
                    if mine.iter().any(|x| x.busy && !x.loading) {
                        "busy"
                    } else if mine.iter().any(|x| !x.loading) {
                        "loaded"
                    } else if !mine.is_empty() {
                        "loading"
                    } else {
                        "unloaded"
                    }
                }
                "video" => match &video {
                    Some((_, loaded)) if loaded.iter().any(|(e, _, run)| *e == id && *run) => "busy",
                    Some((_, loaded)) if loaded.iter().any(|(e, _, _)| *e == id) => "loaded",
                    Some((names, _)) if names.contains(&id) => "ready",
                    _ => "unloaded",
                },
                _ => "unloaded",
            };
            if loading.contains_key(&id) && state == "unloaded" {
                state = "loading";
            }
            if !enabled && state == "unloaded" {
                state = "disabled";
            }
            let (mut caps, methods) = capabilities(m);
            let limits = size_limits(m);
            if describes_native(m, all, dc) {
                caps.push("describe_native");
            }
            // the profile its model card says ("unmeasured" until a bench does) and the copies running now
            let prof = self.profile_of(m);
            let (concurrency, coexistence) = prof.to_json();
            let copies_now = match kind.as_str() {
                "llm" => usize::from(chat.0.as_deref() == Some(id.as_str())),
                "image" | "audio" | "model3d" => slots_of(&kind).iter().filter(|x| x.model.as_deref() == Some(id.as_str()) && !x.loading).count(),
                "video" => video.as_ref().map_or(0, |(_, loaded)| loaded.iter().filter(|(e, _, _)| *e == id).count()),
                _ => 0,
            };
            // what this backplane runs of it at once, never per card: copies (its cards, at most the kind's servers; a chat
            // model one) and the jobs / chat requests they take together
            let servers = if kind == "video" { gpus.len() } else { self.slots(&kind).len() };
            let chat_parallel = m["env"]["NS_PARALLEL"].as_str().or(self.o.cfg.get("NS_PARALLEL").as_deref()).and_then(|v| v.trim().parse().ok()).unwrap_or(2);
            // (one copy over its cards: a card's worth of copies)
            let copy_cards = if registry::spans(m) { 1 } else { gpus.len() };
            let (max_copies, recommended_copies, at_once) = backplane_copies(&kind, copy_cards, servers, &prof, chat_parallel);
            // its loaded copies' times: loaded X ago, last request Y ago, unloads in Z (timing.rs)
            let copies: Vec<Copy> = match kind.as_str() {
                "llm" if chat.0.as_deref() == Some(id.as_str()) => {
                    let mut on = gpus.clone();
                    if registry::one_of(m) {
                        let here = held_on(cards, &id).into_iter().find(|g| on.contains(g)).or_else(|| registry::chat_gpu(&*self.o.cfg, &id));
                        on = here.map_or(on, |g| vec![g]);
                    }
                    let door_idle = (self.o.idle_minutes > 0).then_some((self.o.idle_minutes * 60) as f64);
                    chat_times.as_ref().map(|c| c.copy(&id, on, self.o.ports.llm, door_idle, *self.chat_last.lock().unwrap(), at)).into_iter().collect()
                }
                "image" | "audio" | "model3d" => slots_of(&kind).iter().filter(|x| x.model.as_deref() == Some(id.as_str()) && !x.loading)
                    .map(|x| self.server_copy(x, &id, cards)).collect(),
                "video" => vstatus.as_ref().map(|v| video_copies(v, &id, at)).unwrap_or_default(),
                _ => Vec::new(),
            };
            let pinned = enabled && m["pinned"] == true;
            let held_s = holds.get(s(m, "id").as_str()).map_or(0.0, |h| h.reserved(now()).round());
            let times = timing::model_fields(&copies, at, pinned || held_s > 0.0);
            let mut concurrency = concurrency;
            if let Some(o) = concurrency.as_object_mut() {
                // the card's figures are a copy's on one card: the backplane's are below
                o.remove("max_copies_per_card");
                o.remove("recommended_copies");
                o.remove("scaling");
            }
            let mut row = json!({"concurrency": concurrency, "coexistence": coexistence, "copies_now": copies_now,
                   "max_copies": max_copies, "recommended_copies": recommended_copies, "at_once": at_once,
                   "license": licence(m, lc, "license"), "commercial": licence(m, lc, "commercial"), "license_note": licence(m, lc, "license_note"),
                   "controls": controls(m, lc, &caps),
                   "annotations": from_card(m, lc, "annotations"), "annotations_note": from_card(m, lc, "annotations_note"),
                   "id": id, "kind": kind, "title": m["title"], "summary": from_card(m, lc, "summary"), "arch": m["arch"], "enabled": enabled, "gpus": gpus, "gpus_one_of": registry::one_of(m), "state": state,
                   "spans": spans_all(m, &mc) || registry::spans(m),
                   "pinned": pinned, "held_s": held_s,
                   "capabilities": caps, "methods": methods,
                   "lockstep": m["speech"].as_array().is_some_and(|a| a.iter().any(|x| x == "lockstep")),
                   "max_seconds": max_seconds(m, lc),
                   "trained_resolution": from_card(m, lc, "trained_resolution"),
                   "stats_runs": self.stats.count(&s(m, "id")),
                   "max_pixels": limits.map(|l| l.0), "min_side": limits.map(|l| l.1), "max_side": limits.map(|l| l.2), "grid": limits.map(|l| l.3),
                   "vouch_mb": vouch.iter().map(|(g, mb)| (g.to_string(), json!(mb))).collect::<serde_json::Map<String, Value>>(),
                   "measured": measured,
                   "headroom_mb": headroom.iter().map(|(g, mb)| (g.to_string(), json!(mb))).collect::<serde_json::Map<String, Value>>(),
                   "headroom_given": headroom_given,
                   "page": match kind.as_str() { "image" | "audio" | "model3d" => json!(slots_of(&kind).iter()
                                                      .find(|x| x.model.as_deref() == Some(id.as_str())).map_or(self.port_of(&kind), |x| x.port)),
                                                  "video" => json!(self.o.ports.video), _ => json!(self.o.ports.chat_ui) }});
            if let Some(o) = row.as_object_mut() {
                o.extend(times);
                // its family and the day its original model was published (its card's), its functionality tags and its
                // measured speed (statistics.db): the page's sort and filter
                o.insert("family".into(), from_card(m, lc, "family"));
                o.insert("released".into(), from_card(m, lc, "released"));
                o.insert("tags".into(), json!(super::tags::tags(m, card_of(m, lc))));
                o.insert("speed".into(), self.stats.speed(&s(m, "id"), &kind));
            }
            row
        }).collect()
    }

    /// Each card's vouched memory: the enabled models on it, counted by `vouched_rows`, and whether that passes the card
    pub(crate) fn vouch(&self, cards: &mut Value, models: &[Value]) {
        for c in cards.as_array_mut().into_iter().flatten() {
            let gi = c["index"].as_u64().unwrap_or(0).to_string();
            let total = c["vram_total_mb"].as_u64().unwrap_or(0);
            let on: Vec<&Value> = models.iter().filter(|m| m["enabled"] == true && m["vouch_mb"].get(&gi).is_some()).collect();
            let list = vouched_rows(&on, &gi);
            let counted = || list.iter().filter(|v| v["counted"] == true);
            let sum: u64 = counted().map(|v| v["mb"].as_u64().unwrap_or(0)).sum();
            c["vouched"] = json!(list);
            c["vouched_mb"] = json!(sum);
            // of it, the models' headroom (their working memory beyond the weights)
            c["vouched_headroom_mb"] = json!(counted().map(|v| v["headroom_mb"].as_u64().unwrap_or(0)).sum::<u64>());
            c["overbooked"] = json!(sum > total);
        }
    }

    pub(super) fn entry(&self, id: &str) -> Result<Value, (u16, String)> {
        let m = registry::find(&self.o.cfg, id).map_err(|e| (500, e))?.ok_or_else(|| (404, format!("no model {id} (nextsycl models list)")))?;
        if registry::kind_of(&m) == "lora" {
            return Err((400, format!("{id} is a LoRA: it is enabled with the model that uses it")));
        }
        Ok(m)
    }

    /// Enable `id` on cards `gpus` (a list; none: as it was)
    pub(crate) fn enable(self: &Arc<Self>, id: &str, gpus: Option<&Value>) -> Result<String, (u16, String)> {
        let m = self.entry(id)?;
        if let Some(why) = self.moving_why(id) {
            return Err((409, why));
        }
        let n = self.ncards();
        let gpus: Option<Vec<usize>> = gpus.and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|g| g as usize).collect());
        if let Some(g) = &gpus {
            if g.is_empty() || g.iter().any(|x| *x >= n) {
                return Err((400, format!("gpus {g:?}: one or more of 0..{}", n - 1)));
            }
        }
        registry::update(&self.o.cfg, id, |e| {
            e["enabled"] = json!(true);
            if let Some(g) = &gpus {
                e["gpus"] = json!(gpus_value(&m, g));
            }
        }).map_err(|e| (500, e))?;
        if registry::kind_of(&m) == "video" {
            let me = self.clone();
            std::thread::spawn(move || {
                if let Err(e) = me.video_apply(false) {
                    let (rid, log) = me.new_run("video: apply the enabled models".into());
                    let _ = std::fs::write(log, e);
                    me.finish(rid, 1);
                }
            });
        }
        Ok(s(&m, "title"))
    }

    /// The cards an enabled (or disabled) model may use, changed in place - more than fit is allowed (the card is
    /// shown overbooked: the first model to load holds it). A loaded model whose card is taken away unloads (after
    /// the requests it is answering): its next request loads it on the new cards.
    pub(crate) fn set_gpus(self: &Arc<Self>, id: &str, gpus: Option<&Value>) -> Result<Value, (u16, String)> {
        let m = self.entry(id)?;
        let n = self.ncards();
        let g: Vec<usize> = gpus.and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).map(|g| g as usize).collect()).unwrap_or_default();
        if g.is_empty() || g.iter().any(|x| *x >= n) {
            return Err((400, format!("gpus {g:?}: one or more of 0..{}", n - 1)));
        }
        let kind = registry::kind_of(&m).to_string();
        let mut g = g;
        // (a spanning model's order is its shares' order: its first card takes the first share)
        if !registry::spans(&m) {
            g.sort();
        }
        g.dedup();
        if g.len() < n && spans_all(&m, &self.o.cfg.cards()) {
            return Err((400, format!("{id} is spread over every card (its model card: gpus all): it does not run on fewer")));
        }
        // one copy over its cards: as many cards as it has shares (vram_gib_per_card), two at least
        let shares = registry::vram_per_card(&m).map_or(2, |v| v.len().max(2));
        if registry::spans(&m) && g.len() != shares {
            return Err((400, format!("{id}'s one copy spans {shares} cards (its model card: spans): give it {shares}, in the order of its shares")));
        }
        let old = self.gpus_of(&m);
        if old == g {
            return Ok(json!({"model": id, "gpus": g, "changed": false}));
        }
        // a loaded model leaves the cards it was on (it reloads on the new ones at its next request)
        let state = self.model_states(std::slice::from_ref(&m), &json!([])).first().map(|x| s(x, "state")).unwrap_or_default();
        // (an image or audio model only when its card is the one taken away)
        let on = held_on(&self.named_cards(&self.models()), id);
        let kept = one_card(&m) && !on.is_empty() && on.iter().all(|c| g.contains(c));
        if m["enabled"] != false && matches!(state.as_str(), "loaded" | "busy" | "loading") && kind != "video" && !kept {
            self.unload(id)?;
        }
        registry::update(&self.o.cfg, id, |e| e["gpus"] = json!(gpus_value(&m, &g))).map_err(|e| (500, e))?;
        if kind == "video" && m["enabled"] != false {
            let me = self.clone();
            std::thread::spawn(move || {
                if let Err(e) = me.video_apply(false) {
                    let (rid, log) = me.new_run("video: apply the enabled models' cards".into());
                    let _ = std::fs::write(log, e);
                    me.finish(rid, 1);
                }
            });
        }
        Ok(json!({"model": id, "gpus": g, "changed": true, "was": old}))
    }

    /// Disable `id`: unloaded first (after the requests it is answering); a video model while a clip renders only
    /// with `force` (the clip stops at its next step)
    pub(crate) fn disable(self: &Arc<Self>, id: &str, force: bool) -> Result<(), (u16, String)> {
        let m = self.entry(id)?;
        if registry::kind_of(&m) == "video" && !force && self.rendering() {
            return Err((409, "a clip is rendering: pause the studio's queue and wait, or force (the clip stops at its next step)".into()));
        }
        self.unload(id)?;
        registry::update(&self.o.cfg, id, |e| {
            e["enabled"] = json!(false);
            e["pinned"] = json!(false);
        }).map_err(|e| (500, e))?;
        if registry::kind_of(&m) == "video" {
            self.video_apply(force).map_err(|e| (500, e))?;
        }
        Ok(())
    }

    fn rendering(&self) -> bool {
        call_for(&self.target("video"), "POST", "/internal_api/studio/status", Some(&json!({})), 4).ok()
            .map(|v| v.get("result").cloned().unwrap_or(v)).is_some_and(|r| r["idle"] == false)
    }

    /// Load `id` now, in the background (system.load, for tools)
    pub(crate) fn load_async(self: &Arc<Self>, id: &str) -> Result<(), (u16, String)> {
        let m = self.entry(id)?;
        if m["enabled"] == false {
            return Err((409, format!("{id} is disabled: enable it first")));
        }
        if let Some(why) = self.moving_why(id) {
            return Err((409, why));
        }
        // a GPU run holds its cards: refused now (the load would only wait in the background)
        if let Some(why) = self.taken_for(&m) {
            let loaded = match registry::kind_of(&m) {
                "llm" => self.chat_loaded(&self.models()).as_deref() == Some(id),
                "video" => true,
                k => self.loaded_of(k).iter().any(|x| x == id),
            };
            if !loaded {
                return Err((503, why));
            }
        }
        if self.loading.lock().unwrap().insert(id.to_string(), now()).is_some() {
            return Ok(());
        }
        self.load_failed.lock().unwrap().remove(id);
        let (me, id) = (self.clone(), id.to_string());
        std::thread::spawn(move || {
            if let Err((_, e)) = me.load(&id) {
                let (rid, log) = me.new_run(format!("load {id}"));
                let _ = std::fs::write(log, &e);
                me.finish(rid, 1);
                me.load_failed.lock().unwrap().insert(id.clone(), (now(), e));
            }
            me.loading.lock().unwrap().remove(&id);
        });
        Ok(())
    }

    /// Load `id` and return when it answers
    pub(crate) fn load(&self, id: &str) -> Result<(), (u16, String)> {
        let m = self.entry(id)?;
        if let Some(why) = self.moving_why(id) {
            return Err((409, why));
        }
        match registry::kind_of(&m) {
            "image" | "audio" | "model3d" => self.ensure_quiet(id).map(|_| ()),
            "video" => self.video_apply(false).map_err(|e| (500, e)),
            _ => {
                let all = self.models();
                if self.chat_loaded(&all).as_deref() == Some(id) {
                    return Ok(());
                }
                self.chat_room(id)?;
                if !listening(self.o.ports.video) {
                    return self.chat_start(id);
                }
                call_for(&self.target("video"), "POST", "/internal_api/studio/llm.mode", Some(&json!({"mode": id})), 600).map_err(|e| (502, format!("the studio's llm.mode: {e}")))?;
                let t0 = Instant::now();
                while t0.elapsed() < Duration::from_secs(900) {
                    if self.chat_loaded(&all).as_deref() == Some(id) {
                        return Ok(());
                    }
                    std::thread::sleep(Duration::from_secs(3));
                }
                Err((504, format!("{id} did not come up in 15 minutes (a render may hold the card)")))
            }
        }
    }

    /// Unload `id` if it is loaded (after the requests it is answering): a tool's say (a pin brings it back)
    pub(crate) fn unload(&self, id: &str) -> Result<(), (u16, String)> {
        self.unload_on(id, None)
    }

    /// `unload`, of its copy on one card only when `only` names it - the card and that copy's server ports (an image,
    /// audio or 3D model's other copies and a video model's other cards stay; a chat model has the one copy)
    pub(crate) fn unload_on(&self, id: &str, only: Option<(usize, &[u16])>) -> Result<(), (u16, String)> {
        let m = self.entry(id)?;
        // an explicit unload ends the model's hold too (rsvp_s or keep): else the hold outlives the unload and other
        // work keeps waiting on it
        if self.end_hold(id) {
            eprintln!("unload {id}: its hold ended");
        }
        let kind = registry::kind_of(&m);
        match kind {
            "image" | "audio" | "model3d" => {
                let _g = self.kind_lock[kind].lock().unwrap();
                for x in self.servers(kind).iter().filter(|x| x.model.as_deref() == Some(id) && only.is_none_or(|(_, ports)| ports.contains(&x.port))) {
                    self.exec(format!("{kind} stop ({id})"), &[kind.into(), "stop".into(), "--slot".into(), x.slot.to_string()]).map_err(|e| (500, e))?;
                }
                Ok(())
            }
            "video" => {
                let mut args: Vec<String> = vec!["video".into(), "unload".into()];
                if let Some((g, _)) = only {
                    args.extend(["--gpu".into(), g.to_string()]);
                }
                self.exec("video: unload the engines".into(), &args).map(|_| ()).map_err(|e| (500, e))
            }
            _ => {
                if self.chat_loaded(&self.models()).as_deref() == Some(id) && !listening(self.o.ports.video) {
                    return self.exec(format!("llm stop ({id})"), &["llm".into(), "stop".into()]).map(|_| ()).map_err(|e| (500, e));
                }
                if self.chat_loaded(&self.models()).as_deref() == Some(id) {
                    call_for(&self.target("video"), "POST", "/internal_api/studio/llm.mode", Some(&json!({"mode": "none"})), 120)
                        .map_err(|e| (502, format!("the studio's llm.mode: {e}")))?;
                    // started some other way than the studio's mode: still up, stopped as such
                    if self.chat_loaded(&self.models()).as_deref() == Some(id) {
                        return self.exec(format!("llm stop ({id})"), &["llm".into(), "stop".into()]).map(|_| ()).map_err(|e| (500, e));
                    }
                }
                Ok(())
            }
        }
    }

    /// The image, audio or 3D server holding `id`, started (or swapped to it) when it does not: where to send its requests
    pub(crate) fn ensure(&self, id: &str) -> Result<Lease<'_>, (u16, String)> {
        self.ensure_for(id, None)
    }

    /// `ensure` for what is not a request of the model (a load, the page's polling): not its last request (timing.rs)
    pub(crate) fn ensure_quiet(&self, id: &str) -> Result<Lease<'_>, (u16, String)> {
        self.ensure_with(id, None, false)
    }

    /// `ensure` for a job (`job`: its id): what it waits for is noted for <kind>.status (stage, waiting_for), it waits
    /// for room up to JOB_ROOM_WAIT_S (a request without a job ROOM_WAIT_S), and a cancel ends the wait
    pub(crate) fn ensure_for(&self, id: &str, job: Option<&str>) -> Result<Lease<'_>, (u16, String)> {
        self.ensure_with(id, job, true)
    }

    fn ensure_with(&self, id: &str, job: Option<&str>, request: bool) -> Result<Lease<'_>, (u16, String)> {
        let m = self.entry(id)?;
        let kind = registry::kind_of(&m);
        if !matches!(kind, "image" | "audio" | "model3d") {
            return Err((400, format!("{id} is a {kind} model")));
        }
        if m["enabled"] == false {
            return Err((409, format!("{id} is disabled (enable it on :8000 or nextsycl models enable {id})")));
        }
        // what is not a request (a page's scripts, its polling, its files) to a server that already holds the model goes
        // straight there: the scheduler's look at the box (every card sampled) cost ~80 ms a request, and a page's
        // scripts and history thumbnails came one 80 ms after another (2026-12-11 the layers page took seconds to show)
        if !request && job.is_none() {
            if let Some(x) = self.servers(kind).into_iter().find(|x| x.model.as_deref() == Some(id) && !x.loading) {
                self.request_on(id);
                return Ok(Lease { target: Target::Tcp(format!("127.0.0.1:{}", x.port)), port: x.port, home: self, request: None });
            }
        }
        // (the caller's max_willing_to_wait_s replaces these and enforces itself: Host::give_up)
        let default = if super::backplane::has_limit() { Duration::MAX } else { Duration::from_secs(if job.is_some() { JOB_ROOM_WAIT_S } else { ROOM_WAIT_S }) };
        let mut info = self.model_info(&m);
        let totals = totals_of(&self.cards.lock().unwrap());
        // a model larger than every card it may use is refused here, not started to run out of memory
        info.gpus = cards_it_fits(&m, &info.gpus, files_mb(&m), &|g| card_total(&totals, g)).map_err(|e| (409, e))?;
        let (need_mb, _) = self.vouched_mb(&m, &totals);
        // what its server once refused for: on its first card, and (one whose one copy spans its cards) on the others
        let (asked_mb, asked_rest_mb) = {
            let a = self.asked.lock().unwrap();
            (a.get(id).copied().unwrap_or(0), a.get(&format!("{id}@rest")).copied().unwrap_or(0))
        };
        let req = PlaceReq { model: &info, job, need_mb: &need_mb, asked_mb, asked_rest_mb };
        // the scheduler's driver is the only wait: cancel, files moving, cards taken, the limit, room
        let (_, port) = place::ensure(&Sched(self), &req, default, None, &Value::Null)?;
        self.request_on(id);
        if request {
            self.usage.lock().unwrap().entry(port).or_default().start(id, now());
        }
        Ok(Lease { target: Target::Tcp(format!("127.0.0.1:{port}")), port, home: self, request: request.then(|| id.to_string()) })
    }

    /// One consistent view of the box for the scheduler: the cards (their free memory as `free_mb` counts it, loads under
    /// way among their holders), the servers, the models with their profiles, pins and holds
    pub(super) fn snapshot(&self) -> Snapshot {
        self.snapshot_of(&self.models(), true)
    }

    /// `snapshot`; without `servers` it asks no server, for what needs the cards alone (the last check before a start)
    fn snapshot_of(&self, all: &[Value], servers: bool) -> Snapshot {
        let named = self.named_cards(all);
        let daemon = if named.as_array().into_iter().flatten().any(|c| c["procs"].as_array().into_iter().flatten().any(|p| p["kind"] == "video")) { self.video_daemon() } else { None };
        let pending: Vec<super::Pending> = self.pending.lock().unwrap().iter().filter(|p| p.port != 0).cloned().collect();
        let cards = named.as_array().into_iter().flatten().enumerate().map(|(i, c)| {
            let index = c["index"].as_u64().map_or(i, |g| g as usize);
            let total_mb = c["vram_total_mb"].as_u64().unwrap_or(0);
            let mut procs: Vec<Proc> = c["procs"].as_array().into_iter().flatten().map(|p| {
                let kind = p["kind"].as_str().filter(|k| matches!(*k, "llm" | "image" | "audio" | "video" | "model3d")).map(str::to_string);
                let mut model = p["model_id"].as_str().or(p["model"].as_str()).or(p["program"].as_str()).unwrap_or("?").to_string();
                // a video worker by what its slot says it holds (its process's arguments may not name a registered model)
                if kind.as_deref() == Some("video") {
                    if let Some((e, _, _)) = daemon.as_ref().and_then(|d| d.1.iter().find(|(_, on, _)| *on == index)) {
                        model = e.clone();
                    }
                }
                Proc { kind, model, port: p["port"].as_str().and_then(|x| x.parse().ok()), mb: p["vram_mb"].as_u64().unwrap_or(0) }
            }).collect();
            // what only the root sampler sees (processes of other users): no resident, but the message names it
            if let Some(mb) = c["vram_unseen_mb"].as_u64().filter(|mb| *mb >= 256) {
                procs.push(Proc { kind: None, model: "processes of other users".into(), port: None, mb });
            }
            // a load under way is a resident before its memory shows
            for p in pending.iter().filter(|p| p.gpu == index && p.answered.is_none()) {
                if !procs.iter().any(|x| x.port == Some(p.port)) {
                    procs.push(Proc { kind: Some(p.kind.clone()), model: p.model.clone(), port: Some(p.port), mb: 0 });
                }
            }
            Card { index, name: s(c, "name"), total_mb, used_mb: total_mb.saturating_sub(self.free_mb(&named, i)), procs }
        }).collect();
        let servers = if servers { ["image", "audio", "model3d"].into_iter().map(|k| (k.to_string(), self.servers(k))).collect() } else { BTreeMap::new() };
        let models: BTreeMap<String, ModelInfo> = all.iter().filter(|m| registry::kind_of(m) != "lora").map(|m| (s(m, "id"), self.model_info(m))).collect();
        let pinned: std::collections::BTreeSet<String> = all.iter().filter(|m| m["pinned"] == true).map(|m| s(m, "id")).collect();
        let at = now();
        let held_left: BTreeMap<String, f64> = self.holds().iter().map(|(id, h)| (id.clone(), h.reserved(at))).filter(|(_, l)| *l > 0.0).collect();
        // (a chat model's keep is not here: it is chat_idle's, so it yields to another chat model)
        let mut kept = pinned.clone();
        kept.extend(held_left.keys().cloned());
        Snapshot { cards, servers, models, pinned, kept, held_left }
    }

    /// A registered model as the scheduler needs it
    pub(super) fn model_info(&self, m: &Value) -> ModelInfo {
        let gpus = self.gpus_of(m);
        ModelInfo { id: s(m, "id"), kind: registry::kind_of(m).to_string(), enabled: m["enabled"] != false, spans: registry::spans(m) && gpus.len() > 1, gpus, profile: self.profile_of(m) }
    }

    /// A model's profile: its entry's, else its model card's (validated when the cards load), else one copy, shared
    pub(crate) fn profile_of(&self, m: &Value) -> Profile {
        if m.get("concurrency").is_some() || m.get("coexistence").is_some() {
            return Profile::of_entry(m);
        }
        self.o.cfg.cards().iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|id| !id.is_empty() && c["id"] == id.as_str()))
            .map_or_else(Profile::default, Profile::of_entry)
    }

    /// `system.busy`'s `engines`: what a dispatcher needs of each enabled model
    pub(super) fn engines(states: &[Value]) -> Vec<Value> {
        states.iter().filter(|m| m["enabled"] == true).map(|m| json!({"id": m["id"], "kind": m["kind"], "copies_now": m["copies_now"],
            "max_copies": m["max_copies"], "recommended_copies": m["recommended_copies"], "at_once": m["at_once"],
            "mode": m["coexistence"]["mode"], "status": m["concurrency"]["status"]})).collect()
    }

    /// The message for no room
    pub(super) fn no_room(&self, snap: &Snapshot, gpus: &[usize], m: &ModelInfo, want: u64) -> String {
        room::no_room(snap, gpus, m, want)
    }

    /// The scheduler's room plan for card `g`, with this box's idleness
    pub(super) fn room_plan(&self, snap: &Snapshot, g: usize, want: u64, asking: &str, light: bool, m: Option<&ModelInfo>) -> Option<Vec<Holder>> {
        room::room_plan(snap, &Sched(self), g, want, asking, light, m)
    }

    pub(super) fn free(&self, plan: &[Holder], kind: &str, id: &str) -> Result<(), (u16, String)> {
        place::free_plan(&Sched(self), plan, kind, id)
    }

    pub(super) fn wait_room(&self, g: usize, want: u64) -> bool {
        place::wait_room(&Sched(self), g, want)
    }

    /// A loaded engine that answered no room for one request ("needs N GiB more on <card>": SeedVR2, FlashVSR): idle
    /// holders on its cards other than itself stop for it, as they would for its load. True when one did - the caller
    /// sends the request once more
    pub(crate) fn room_for_request(&self, id: &str, why: &str) -> bool {
        let Some(more_mb) = needs_more_mb(why) else { return false };
        let all = self.models();
        let Some(m) = all.iter().find(|m| m["id"] == id) else { return false };
        let info = self.model_info(m);
        let snap = self.snapshot_of(&all, true);
        let mut freed = false;
        for g in &info.gpus {
            let Some(c) = snap.cards.iter().find(|c| c.index == *g) else { continue };
            let want = c.free() + more_mb;
            let idle: Vec<Holder> = room::evictable(room::idle_on(&snap, &Sched(self), *g, &info.kind, false), &snap.kept)
                .into_iter().filter(|h| h.model != id).collect();
            if let Some(plan) = room::plan_with_blockers(c.free(), want, idle, &[], false, &|_| false).filter(|p| !p.is_empty()) {
                if self.free(&plan, &info.kind, id).is_ok() {
                    self.wait_room(*g, want);
                    freed = true;
                }
            }
        }
        freed
    }

    /// A model's own host memory, MiB, and the cache it keeps warm (its entry's, else its model card's `ram_gib`, `ram_cache_gib`)
    fn ram_of(&self, id: &str) -> (Option<u64>, u64) {
        let all = self.models();
        let Some(m) = all.iter().find(|m| m["id"] == id) else { return (None, 0) };
        let cards = self.o.cfg.cards();
        let card = cards.iter().find(|c| [s(m, "catalog"), s(m, "id")].iter().any(|i| !i.is_empty() && c["id"] == i.as_str()));
        let f = |k: &str| m[k].as_f64().or_else(|| card.and_then(|c| c[k].as_f64())).filter(|g| *g > 0.0).map(|g| (g * 1024.0) as u64);
        (f("ram_gib"), f("ram_cache_gib").unwrap_or(0))
    }

    /// Host memory free for a load now, MiB (None: not known here)
    pub(super) fn host_free_now(&self, cards: &[Card]) -> Option<u64> {
        let seen: std::collections::BTreeSet<&str> = cards.iter().flat_map(|c| c.procs.iter()).filter(|p| p.kind.is_some()).map(|p| p.model.as_str()).collect();
        let warm: u64 = seen.iter().map(|i| self.ram_of(i).1).sum();
        Some(host_free_mb(mem_available_mb()?, warm))
    }

    /// The host memory rule for `id` (a model with `ram_gib`; none: no rule): what must go (idle holders on any card, their `ram_gib` and warm cache counted), or why it cannot
    /// load now. `leaving`: the chat model that goes anyway when this one comes.
    fn ram_room(&self, snap: &Snapshot, id: &str, asking: &str, leaving: Option<&str>) -> Result<Vec<Holder>, String> {
        let (Some(need), _) = self.ram_of(id) else { return Ok(Vec::new()) };
        let Some(mut free) = self.host_free_now(&snap.cards) else { return Ok(Vec::new()) };
        if let Some(l) = leaving {
            let (r, c) = self.ram_of(l);
            free += r.unwrap_or(0) + c;
        }
        let want = need + RAM_MARGIN_MB;
        if free >= want {
            return Ok(Vec::new());
        }
        let mut names = std::collections::BTreeSet::new();
        let mut idle: Vec<Holder> = Vec::new();
        for c in &snap.cards {
            for mut h in room::evictable(room::idle_on(snap, &Sched(self), c.index, asking, false), &snap.kept) {
                if !names.insert(h.model.clone()) {
                    continue;
                }
                let (r, w) = self.ram_of(&h.model);
                h.mb = r.unwrap_or(0) + w;
                idle.push(h);
            }
        }
        room::plan_room(free, want, idle).ok_or_else(|| {
            let all: Vec<usize> = snap.cards.iter().map(|c| c.index).collect();
            format!("host memory is held by work that is not idle - {:.1} GiB free; {id} needs ~{:.1} GiB{}", free as f64 / 1024.0, want as f64 / 1024.0, room::kept_words(snap, &all, None))
        })
    }

    /// Wait (30 s at most) until the host has `id`'s memory free after holders went
    fn wait_ram(&self, id: &str) -> bool {
        let (Some(need), _) = self.ram_of(id) else { return true };
        let cards = self.snapshot_of(&self.models(), false).cards;
        let t0 = Instant::now();
        loop {
            if self.host_free_now(&cards).is_none_or(|f| f >= need + RAM_MARGIN_MB) {
                return true;
            }
            if t0.elapsed() >= Duration::from_secs(30) {
                return false;
            }
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    /// The same room rule for the video daemon's workers waiting for a card's memory: on any card, however the model there was started. Running forever beside the card sampler.
    pub(super) fn video_room_loop(&self) {
        loop {
            std::thread::sleep(Duration::from_secs(5));
            if self.box_taken().is_some() || !listening(self.o.ports.video) {
                continue;
            }
            let Ok(st) = call_for(&self.target("video"), "GET", "/internal_api/engine/status", None, 4) else { continue };
            // (nothing stopped for a worker on a card a GPU run holds)
            for (g, need) in waiting_workers(&st).into_iter().filter(|(g, _)| self.card_taken(*g).is_none()) {
                let snap = self.snapshot();
                if let Some(plan) = self.room_plan(&snap, g, need, "video", false, None) {
                    if let Err((_, e)) = self.free(&plan, "video", "a video job") {
                        eprintln!("video: GPU {g}: {e}");
                    }
                }
            }
        }
    }

    /// What card `g` has free now, MiB: its memory less what is in use - by every process, ours or not (the page's own
    /// sampler, or the root sampler's gpustat file when that sees more: mod.rs sample_cards) - and less what the
    /// loads started here have yet to take
    pub(crate) fn free_mb(&self, cards: &Value, g: usize) -> u64 {
        let Some(c) = cards.get(g) else { return 0 };
        let pending: Vec<(u16, u64)> = {
            let mut l = self.pending.lock().unwrap();
            l.retain(|p| p.answered.is_none_or(|t| t.elapsed() < Duration::from_secs(6)));
            l.iter().filter(|p| p.gpu == g).map(|p| (p.port, p.mb)).collect()
        };
        free_on(c, &pending)
    }

    /// Whether the studio has nothing to make: no clip running, none runnable in the queue
    pub(super) fn video_idle(&self) -> bool {
        call_for(&self.target("video"), "POST", "/internal_api/studio/status", Some(&json!({})), 4).ok().map(|v| v.get("result").cloned().unwrap_or(v))
            .is_some_and(|st| st["idle"] == true && st["queue_items"].as_array().is_none_or(|a| a.iter().all(|i| i["held"] == true)))
    }

    /// The chat model loaded, when it may be preempted: answering nothing, not changing, and not kept - a request
    /// that sent X-Keep-Up-S (Open WebUI's connection does: 300 s) keeps it that long after it ended, here or through
    /// the switcher (its GET /keep); a request without the header keeps nothing
    pub(super) fn chat_idle(&self) -> Option<String> {
        match self.chat_hold() {
            ChatHold::Idle(id) => Some(id),
            ChatHold::NoModel | ChatHold::Held(_) => None,
        }
    }

    /// `chat_idle`, telling "no model" from "held": a server or switcher that does not answer counts as held
    pub(super) fn chat_hold(&self) -> ChatHold {
        let Some(id) = self.chat_loaded(&self.models()) else {
            // one on its way up is somebody's request
            return if self.chat_mode().1.is_some() { ChatHold::Held(None) } else { ChatHold::NoModel };
        };
        let answering = call_for(&Target::Unix(self.chat_socket()), "GET", "/internal_api/server/requests", None, 3).ok()
            .map(|v| v["active"].as_array().is_some_and(|a| !a.is_empty()));
        // a pin, rsvp_s or this door's keeps
        let kept_here = self.pinned(&id) || self.holds().get(&id).is_some_and(|h| h.left(now()) > 0.0);
        let kept_by_switcher = if listening(self.o.ports.switch) {
            call_for(&Target::Tcp(format!("127.0.0.1:{}", self.o.ports.switch)), "GET", "/internal_api/keep", None, 3).ok()
                .map(|k| k["kept"][id.as_str()].as_f64().is_some_and(|s| s > 0.0))
        } else {
            Some(false)
        };
        chat_hold_of(id, answering, self.chat_mode().1.is_some(), kept_here, kept_by_switcher)
    }

    /// `GET /chat/held`, what the video daemon asks before it stops the chat model
    pub(super) fn chat_held_answer(&self) -> Value {
        match self.chat_hold() {
            ChatHold::NoModel => json!({"held": false, "model": null}),
            ChatHold::Idle(id) => json!({"held": false, "model": id}),
            ChatHold::Held(id) => json!({"held": true, "model": id}),
        }
    }

    /// The chat server's control socket (its /server routes are not on its port)
    pub(crate) fn chat_socket(&self) -> std::path::PathBuf {
        self.o.cfg.get("NS_SOCKET_DIR").map(std::path::PathBuf::from).unwrap_or_else(|| {
            std::path::PathBuf::from(std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into())).join("nextsycl")
        }).join("nextsycl.sock")
    }

    /// Room for chat model `id` before it loads (it is not loaded): the chat model loaded now counts as free (it goes
    /// when this one comes); idle picture, sound and video work on its cards stops for it; else, after ROOM_WAIT_S, 503
    /// no_room - the answer the other kinds give
    pub(crate) fn chat_room(&self, id: &str) -> Result<(), (u16, String)> {
        let all = self.models();
        let Some(m) = all.iter().find(|m| m["id"] == id && registry::kind_of(m) == "llm") else { return Ok(()) };
        if self.chat_loaded(&all).as_deref() == Some(id) {
            return Ok(());
        }
        // one chat server: a pinned or reserved model there does not give way to this one
        if let Some(why) = self.chat_loaded(&all).and_then(|c| self.swap_blocked(&c)) {
            return Err((503, format!("the chat server holds one model at a time and {why}; {id} loads once it is released")));
        }
        // a GPU run holds one of its cards (crate::gpulock): it does not load beside it
        if let Some(why) = self.taken_for(m) {
            return Err((503, why));
        }
        let info = self.model_info(m);
        let gpus = info.gpus.clone();
        let t0 = Instant::now();
        let room_wait = if super::backplane::has_limit() { Duration::MAX } else { Duration::from_secs(ROOM_WAIT_S) };
        loop {
            if let Some(f) = self.past_limit() {
                return Err(f);
            }
            let full = self.snapshot_of(&all, true);
            let totals: Vec<(usize, u64)> = full.cards.iter().filter(|c| c.total_mb > 0).map(|c| (c.index, c.total_mb)).collect();
            let (need, _) = self.vouched_mb(m, &totals);
            // the chat model loaded now leaves when this one comes: what it holds counts as free and it is no resident
            let chat_on = |g: usize| full.cards.iter().find(|c| c.index == g).into_iter().flat_map(|c| c.procs.iter()).filter(|p| p.kind.as_deref() == Some("llm")).map(|p| p.mb).sum::<u64>();
            let mut snap = full.clone();
            for c in &mut snap.cards {
                c.used_mb = c.used_mb.saturating_sub(chat_on(c.index));
                c.procs.retain(|p| p.kind.as_deref() != Some("llm"));
            }
            let want = |g: usize| need.get(&g).copied().unwrap_or(0) + MARGIN_MB;
            let mut plans: Vec<(usize, Option<Vec<Holder>>)> = gpus.iter().map(|g| (*g, self.room_plan(&snap, *g, want(*g), "llm", false, Some(&info)))).collect();
            // a one-of model: one of its cards, the rest left alone; `llm start` reads the choice
            if registry::one_of(m) && plans.len() > 1 {
                // never a card a GPU run holds (taken_for let this model through for its other cards)
                plans.retain(|(g, _)| self.card_taken(*g).is_none());
                if plans.is_empty() {
                    return Err((503, self.cards_taken().unwrap_or_else(|| "cards taken by a GPU run".into())));
                }
                let k = pick_card(&plans);
                plans = vec![plans.swap_remove(k)];
                if let Err(e) = registry::write_chat_gpu(&*self.o.cfg, id, plans[0].0) {
                    eprintln!("{id}: the card chosen ({}) not handed to llm start: {e}", plans[0].0);
                }
            }
            let short: Vec<usize> = plans.iter().filter(|(_, p)| !p.as_ref().is_some_and(Vec::is_empty)).map(|(g, _)| *g).collect();
            let loaded = self.chat_loaded(&all);
            let ram = self.ram_room(&full, id, "llm", loaded.as_deref());
            if short.is_empty() {
                match ram {
                    Ok(p) if p.is_empty() => return Ok(()),
                    Ok(p) => {
                        if self.free(&p, "llm", id).is_ok() && self.wait_ram(id) {
                            return Ok(());
                        }
                    }
                    Err(why) => {
                        if t0.elapsed() > room_wait {
                            return Err((503, format!("{why}; {id} loads once one of them idles out or is stopped")));
                        }
                    }
                }
                std::thread::sleep(Duration::from_secs(3));
                continue;
            }
            let mut freed = false;
            for (g, plan) in plans.iter().filter(|(g, _)| short.contains(g)) {
                if let Some(plan) = plan {
                    if self.free(plan, "llm", id).is_ok() {
                        // (the real card still holds the chat model that leaves)
                        self.wait_room(*g, want(*g).saturating_sub(chat_on(*g)));
                        freed = true;
                    }
                }
            }
            if t0.elapsed() > room_wait {
                let lack = short.iter().map(|g| self.no_room(&full, &[*g], &info, want(*g))).collect::<Vec<_>>().join(" / ");
                return Err((503, format!("{lack}; {id} loads once one of them idles out or is stopped")));
            }
            if !freed {
                std::thread::sleep(Duration::from_secs(3));
            }
        }
    }

    /// A GPU run holding the lock (crate::gpulock, NS_GPU_LOCK): its sentence and the cards it takes
    fn gpu_run(&self) -> Option<(String, crate::gpulock::Taken)> {
        let f = crate::gpulock::path(self.o.cfg.get("NS_GPU_LOCK"))?;
        crate::gpulock::taken(&f).map(|t| (crate::gpulock::message(&f, &t), t))
    }

    /// A GPU run holding any card (crate::gpulock): the sentence (the video queue pauses for it)
    pub(crate) fn cards_taken(&self) -> Option<String> {
        self.gpu_run().map(|(m, _)| m)
    }

    /// A GPU run holding every card: the sentence - nothing loads on this box (system.busy's `cards_taken`)
    pub(crate) fn box_taken(&self) -> Option<String> {
        let all: Vec<usize> = (0..self.ncards().max(1)).collect();
        self.gpu_run().filter(|(_, t)| t.among(&all).len() == all.len()).map(|(m, _)| m)
    }

    /// The cards a GPU run holds (system.busy's `cards_taken_gpus`; every card when it named none)
    pub(crate) fn taken_gpus(&self) -> Vec<usize> {
        self.gpu_run().map(|(_, t)| t.among(&(0..self.ncards().max(1)).collect::<Vec<_>>())).unwrap_or_default()
    }

    /// A GPU run holding card `g`: the sentence
    pub(crate) fn card_taken(&self, g: usize) -> Option<String> {
        self.gpu_run().filter(|(_, t)| t.takes(g)).map(|(m, _)| m)
    }

    /// A GPU run keeping a load of `m` off its cards (one of them for a model that needs them all - spanning, or a chat
    /// model spread over them - else every one): the sentence
    pub(crate) fn taken_for(&self, m: &Value) -> Option<String> {
        let all_needed = needs_all_cards(m);
        let gpus = self.gpus_of(m);
        self.gpu_run().filter(|(_, t)| t.bars(&gpus, all_needed)).map(|(m, _)| m)
    }

    /// `id` started in server `slot` on card `gpu`, answering; until a moment after it answers, the memory it has yet to
    /// take counts as taken there (free_mb; `Sched::reserve` took it)
    fn start_at(&self, kind: &str, id: &str, slot: usize, port: u16, gpu: usize) -> Result<(), (u16, String)> {
        let r = self.start_at_(kind, id, slot, port, gpu);
        // kept a few seconds more: the cards are sampled every 2 s, the server's memory shows on the next
        for p in self.pending.lock().unwrap().iter_mut().filter(|p| p.port == port && p.answered.is_none()) {
            p.answered = Some(Instant::now());
        }
        r
    }

    fn start_at_(&self, kind: &str, id: &str, slot: usize, port: u16, gpu: usize) -> Result<(), (u16, String)> {
        // (a pinned model's server does not end itself when idle)
        let idle_exit = (self.o.idle_minutes > 0 && !self.pinned(id)).then_some(self.o.idle_minutes * 60);
        // a model whose one copy spans its cards: on all of them (`gpu` is its first)
        let span = self.models().into_iter().find(|m| m["id"] == id).filter(registry::spans).map(|m| self.gpus_of(&m)).filter(|g| g.len() > 1);
        let gpus = span.unwrap_or_else(|| vec![gpu]);
        let args = start_args(kind, id, slot, port, &gpus, &self.o.serve_host, idle_exit);
        let on = if gpus.len() > 1 { format!("GPUs {}", gpus.iter().map(|g| g.to_string()).collect::<Vec<_>>().join(" + ")) } else { format!("GPU {gpu}") };
        self.loading.lock().unwrap().insert(id.to_string(), now());
        let r = self.exec(format!("{kind} start {id} on {on}{}", if slot > 0 { format!(" (server {})", slot + 1) } else { String::new() }), &args);
        self.loading.lock().unwrap().remove(id);
        r.map_err(|e| load_failed(id, &on, e))?;
        self.wait_up(port, id)
    }

    fn wait_up(&self, port: u16, id: &str) -> Result<(), (u16, String)> {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(600) {
            if self.server_at(port).is_some_and(|(m, l, _)| m == id && !l) {
                return Ok(());
            }
            std::thread::sleep(Duration::from_secs(1));
        }
        Err((504, format!("{id} did not answer in 10 minutes")))
    }

    /// The video daemon's container made again when the registry names model folders it does not mount (`nextsycl
    /// video mounts`: a file registered after the container was made - a pull, a refresh's optional files - is in a folder
    /// it may not see; 2026-12-01 a stand-in's donor failed "No such file or directory"). Asked only when the registry
    /// changed since the last answer that needed nothing; done when the studio is idle (a stop, then `video_apply`), else
    /// asked again at the next call or watcher tick. Logged as the runs it makes.
    pub(super) fn video_mounts(&self) {
        static SEEN: std::sync::Mutex<Option<std::time::SystemTime>> = std::sync::Mutex::new(None);
        let t = std::fs::metadata(registry::registry(&self.o.cfg)).and_then(|m| m.modified()).ok();
        if t.is_none() || *SEEN.lock().unwrap() == t {
            return;
        }
        let out = std::process::Command::new(&self.o.exe).args(["video", "mounts"]).stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null()).output();
        let text = out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        let mut lines = text.lines();
        if lines.next() != Some("stale") {
            *SEEN.lock().unwrap() = t;
            return;
        }
        let dirs: Vec<&str> = lines.filter(|l| !l.is_empty()).collect();
        if !self.video_idle() {
            eprintln!("video: the daemon does not mount {} - made again once the studio is idle", dirs.join(", "));
            return;
        }
        let why = format!("video stop (folders to mount: {})", dirs.join(", "));
        let done = {
            let _g = self.kind_lock["video"].lock().unwrap();
            self.exec(why, &["video".into(), "stop".into()])
        }.and_then(|_| self.video_apply(false));
        match done {
            Ok(()) => *SEEN.lock().unwrap() = t,
            Err(e) => eprintln!("video: making the daemon again for its new folders: {e}"),
        }
    }

    /// The video daemon as the enabled video models say: their engines on their cards, or stopped when none is
    /// enabled; restarted only when that changes (and not while a clip renders, unless `force`)
    pub(crate) fn video_apply(&self, force: bool) -> Result<(), String> {
        let all = self.models();
        let enabled: Vec<&Value> = all.iter().filter(|m| registry::kind_of(m) == "video" && m["enabled"] != false).collect();
        if all.iter().all(|m| registry::kind_of(m) != "video") {
            return Ok(());
        }
        let _g = self.kind_lock["video"].lock().unwrap();
        let running = self.video_daemon();
        let marker = std::path::PathBuf::from(self.o.cfg.get("NS_SOCKET_DIR").unwrap_or_else(|| "/tmp".into())).join("video.disabled");
        if enabled.is_empty() {
            let _ = std::fs::write(&marker, "no video model is enabled (nextsycl serve)\n");
            if running.is_some() {
                if !force && self.rendering() {
                    return Err("a clip is rendering; the daemon stops when the queue is idle (or force)".into());
                }
                self.exec("video stop (no video model enabled)".into(), &["video".into(), "stop".into()])?;
            }
            return Ok(());
        }
        let _ = std::fs::remove_file(&marker);
        let first = enabled.iter().find(|m| s(m, "id") == "minimax-h3").or(enabled.first()).map(|m| s(m, "id")).unwrap_or_default();
        let mut want: Vec<String> = vec![first.clone()];
        want.extend(enabled.iter().map(|m| s(m, "id")).filter(|i| *i != first));
        let mut gpus: Vec<usize> = enabled.iter().flat_map(|m| self.gpus_of(m)).collect();
        gpus.sort();
        gpus.dedup();
        if let Some((names, _)) = &running {
            let (mut a, mut b) = (names.clone(), want.clone());
            a.sort();
            b.sort();
            if a == b {
                return Ok(());
            }
            if !force && self.rendering() {
                return Err("a clip is rendering; the engines change when the queue is idle (or force)".into());
            }
            self.exec("video stop (the enabled models changed)".into(), &["video".into(), "stop".into()])?;
        }
        let mut args = vec!["video".to_string(), "start".into(), "--model".into(), first];
        for o in &want[1..] {
            args.extend(["--engine".into(), o.clone()]);
        }
        for g in gpus {
            args.extend(["--gpu".into(), g.to_string()]);
        }
        args.extend(["--door".into(), self.o.door.clone()]);
        self.exec(format!("video start ({})", want.join(", ")), &args).map(|_| ())
    }
}

/// The box as the scheduler sees it: crates/scheduler decides, this does (its README's table of what each method is)
pub(super) struct Sched<'h>(pub(super) &'h Home);

impl Idleness for Sched<'_> {
    fn video_idle(&self) -> bool {
        self.0.video_idle()
    }
    fn chat_idle(&self) -> Option<String> {
        self.0.chat_idle()
    }
}

impl Host for Sched<'_> {
    fn now(&self) -> f64 {
        now()
    }
    fn sleep(&self, secs: f64) {
        std::thread::sleep(Duration::from_secs_f64(secs));
    }
    fn snapshot(&self) -> Snapshot {
        self.0.snapshot()
    }
    fn server(&self, kind: &str, port: u16) -> Option<room::Server> {
        self.0.servers(kind).into_iter().find(|x| x.port == port)
    }
    fn start(&self, kind: &str, id: &str, slot: usize, port: u16, gpu: usize) -> Result<(), (u16, String)> {
        self.0.start_at(kind, id, slot, port, gpu)
    }
    fn stop(&self, kind: &str, slot: usize, _port: u16, label: &str) -> Result<(), (u16, String)> {
        self.0.exec(label.to_string(), &[kind.into(), "stop".into(), "--slot".into(), slot.to_string()]).map(|_| ()).map_err(|e| (500, e))
    }
    fn free_video(&self, gpu: usize, for_id: &str) -> Result<(), (u16, String)> {
        call_for(&self.0.target("video"), "POST", "/internal_api/engine/unload", Some(&json!({"gpu": gpu})), 30).map_err(|e| (502, format!("the video daemon: {e}")))?;
        let (rid, log) = self.0.new_run(format!("video: GPU {gpu}'s idle worker let go, for {for_id}"));
        let _ = std::fs::write(log, "");
        self.0.finish(rid, 0);
        Ok(())
    }
    fn free_chat(&self, chat: &str) -> Result<(), (u16, String)> {
        self.0.unload(chat)
    }
    fn try_lock_kind<'a>(&'a self, kind: &str) -> Option<Box<dyn Guard + 'a>> {
        self.0.kind_lock.get(kind)?.try_lock().ok().map(|g| Box::new(g) as Box<dyn Guard + 'a>)
    }
    fn wait_lock_kind<'a>(&'a self, kind: &str) -> Box<dyn Guard + 'a> {
        Box::new(self.0.kind_lock[kind].lock().unwrap())
    }
    fn placed(&self, port: u16) {
        *self.0.inflight.lock().unwrap().entry(port).or_insert(0) += 1;
    }
    fn wait_loaded(&self, port: u16, id: &str) -> Result<(), (u16, String)> {
        self.0.wait_up(port, id)
    }
    fn note(&self, job: Option<&str>, stage: &str, why: &str) {
        self.0.note(job, stage, why);
    }
    fn cancelled(&self, job: &str) -> bool {
        self.0.job_cancelled(job)
    }
    fn learn_ask(&self, id: &str, err: &str, gpu: usize, want: u64, rest: bool) -> bool {
        let Some((need, had)) = place::asked_mb(err) else { return false };
        // (`gpu` is the card the refusal named: its free memory, not the first card's)
        let ask = place::ask_mb(need, had, self.free_mb(gpu));
        eprintln!("{id}: its server asked {need} MiB with {had} MiB free on GPU {gpu}; planned {want} MiB, from now {ask}");
        // a spanning model's card past its first: kept apart (PlaceReq::asked_rest_mb)
        let key = if rest { format!("{id}@rest") } else { id.to_string() };
        let mut a = self.0.asked.lock().unwrap();
        let more = ask > want && a.get(&key).is_none_or(|x| ask > *x);
        if more {
            a.insert(key, ask);
        }
        more
    }
    fn barred(&self) -> Option<String> {
        self.0.box_taken()
    }
    fn barred_on(&self, g: usize) -> Option<String> {
        self.0.card_taken(g)
    }
    fn lock_hot<'a>(&'a self, kind: &str) -> Box<dyn Guard + 'a> {
        match self.0.hot_lock.get(kind) {
            Some(l) => Box::new(l.lock().unwrap_or_else(|p| p.into_inner())),
            None => Box::new(()),
        }
    }
    fn not_ready(&self, id: &str) -> Option<String> {
        self.0.moving_why(id)
    }
    fn give_up(&self) -> Option<(u16, String)> {
        self.0.past_limit()
    }
    fn ram_plan(&self, snap: &Snapshot, m: &ModelInfo) -> Result<Vec<Holder>, String> {
        self.0.ram_room(snap, &m.id, &m.kind, None)
    }
    fn wait_ram(&self, id: &str) -> bool {
        self.0.wait_ram(id)
    }
    fn free_mb(&self, g: usize) -> u64 {
        // the sampler's cards, no server asked: this is asked every second while memory lets go
        let cards = self.0.cards.lock().unwrap().clone();
        self.0.free_mb(&cards, g)
    }
    fn reserve(&self, m: &ModelInfo, _slot: usize, port: u16, gpu: usize, want: u64) -> Result<(), String> {
        // one at a time over every kind: the check and the taking are one step
        let _a = self.0.admit.lock().unwrap();
        let snap = self.0.snapshot_of(&self.0.models(), false);
        room::may_start(&snap.cards, &snap.models, m, gpu, want)?;
        self.0.pending.lock().unwrap().push(super::Pending { gpu, port, mb: want.saturating_sub(MARGIN_MB), answered: None, kind: m.kind.clone(), model: m.id.clone() });
        Ok(())
    }
    fn reserve_span(&self, m: &ModelInfo, _slot: usize, port: u16, wants: &[(usize, u64)]) -> Result<(), String> {
        // every card checked, then every card's room taken, under the one lock: none of it when one card says no
        let _a = self.0.admit.lock().unwrap();
        let snap = self.0.snapshot_of(&self.0.models(), false);
        for (gpu, want) in wants {
            room::may_start(&snap.cards, &snap.models, m, *gpu, *want)?;
        }
        self.0.pending.lock().unwrap().extend(wants.iter().map(|(gpu, want)| super::Pending {
            gpu: *gpu, port, mb: want.saturating_sub(MARGIN_MB), answered: None, kind: m.kind.clone(), model: m.id.clone() }));
        Ok(())
    }
    fn first_listed_card(&self) -> bool {
        // the order a model's cards are ticked in is the order to try them (the B70 before the B65 on hardac1)
        true
    }
}

/// A card's rows, every enabled model allowed on it. Chat models and video engines count once a card: one of each runs
/// there at a time (the loaded one, else the largest); the others are listed as alternatives, `counted: false`.
fn vouched_rows(on: &[&Value], gi: &str) -> Vec<Value> {
    let mb = |m: &Value| m["vouch_mb"][gi].as_u64().unwrap_or(0);
    let card = gi.parse::<u64>().map_or(Value::Null, |g| json!(g));
    let row = |m: &Value, counted: bool| {
        let mut r = json!({"model": m["id"], "kind": m["kind"], "mb": mb(m), "headroom_mb": m["headroom_mb"][gi].as_u64().unwrap_or(0),
                           "headroom_given": m["headroom_given"], "measured": m["measured"], "state": m["state"], "counted": counted});
        // its copy on this card: loaded X ago, last request Y ago (null: none here)
        if let Some(o) = r.as_object_mut() {
            o.extend(timing::on_card(m, &card));
        }
        r
    };
    let mut list: Vec<Value> = on.iter().filter(|m| !matches!(m["kind"].as_str(), Some("llm" | "video"))).map(|m| row(m, true)).collect();
    for kind in ["llm", "video"] {
        let group: Vec<&Value> = on.iter().filter(|m| m["kind"] == kind).copied().collect();
        let Some(chosen) = group.iter().find(|m| matches!(m["state"].as_str(), Some("loaded" | "busy"))).or_else(|| group.iter().max_by_key(|m| mb(m))) else { continue };
        let mut r = row(chosen, true);
        r["of"] = json!(group.len());
        list.push(r);
        list.extend(group.iter().filter(|m| m["id"] != chosen["id"]).map(|m| row(m, false)));
    }
    list
}

#[cfg(test)]
mod tests {
    /// A picture-making model's row carries its request rules: its entry's, else its card's (by the card it was pulled
    /// from); a model that makes no pictures carries none, whatever a card says
    #[test]
    fn a_picture_makers_row_carries_its_cards_controls() {
        use serde_json::json;
        let cards = vec![json!({"id": "zi", "kind": "image", "controls": {"version": 1, "n": 8}}),
                         json!({"id": "ocr", "kind": "image", "controls": {"version": 1}})];
        let caps = |m: &serde_json::Value| super::capabilities(m).0;
        let m = json!({"id": "zi-local", "catalog": "zi", "kind": "image", "arch": "z-image"});
        assert_eq!(super::controls(&m, &cards, &caps(&m))["n"], 8);
        let own = json!({"id": "zi", "kind": "image", "arch": "z-image", "controls": {"version": 1, "n": 2}});
        assert_eq!(super::controls(&own, &cards, &caps(&own))["n"], 2, "the entry's first");
        let ocr = json!({"id": "ocr", "kind": "image", "arch": "unlimited-ocr"});
        assert!(super::controls(&ocr, &cards, &caps(&ocr)).is_null(), "a reader makes no pictures");
        let up = json!({"id": "x", "kind": "image", "arch": "realesrgan"});
        assert!(super::controls(&up, &cards, &caps(&up)).is_null());
        let none = json!({"id": "nocard", "kind": "image", "arch": "z-image"});
        assert!(super::controls(&none, &cards, &caps(&none)).is_null(), "no card: null");
    }

    /// A row's inline annotations: its entry's, else its card's (OmniVoice's tags); none: null
    #[test]
    fn a_rows_annotations_come_from_its_card() {
        use serde_json::json;
        let cards = vec![json!({"id": "omnivoice", "kind": "audio", "annotations": [{"syntax": "[laughter]", "keep": "\\[laughter\\]"}], "annotations_note": "n"})];
        let m = json!({"id": "omnivoice", "kind": "audio", "arch": "omnivoice"});
        assert_eq!(super::from_card(&m, &cards, "annotations")[0]["syntax"], "[laughter]");
        assert_eq!(super::from_card(&m, &cards, "annotations_note"), "n");
        assert!(super::from_card(&json!({"id": "other", "kind": "audio"}), &cards, "annotations").is_null());
    }

    /// An audio row's longest request: its entry's, else its card's max_seconds (YuE2's 600); other kinds, or none: null
    #[test]
    fn an_audio_rows_longest_request_comes_from_its_card() {
        use serde_json::json;
        let cards = vec![json!({"id": "yue2-3b-q8", "kind": "audio", "max_seconds": 600.0}), json!({"id": "img", "kind": "image", "max_seconds": 5.0})];
        assert_eq!(super::max_seconds(&json!({"id": "yue2-3b-q8", "kind": "audio", "arch": "yue2"}), &cards), json!(600.0));
        assert_eq!(super::max_seconds(&json!({"id": "x", "kind": "audio", "catalog": "yue2-3b-q8"}), &cards), json!(600.0), "pulled from the card");
        assert_eq!(super::max_seconds(&json!({"id": "yue2-3b-q8", "kind": "audio", "max_seconds": 420.0}), &cards), json!(420.0), "the entry's own");
        assert!(super::max_seconds(&json!({"id": "other", "kind": "audio"}), &cards).is_null(), "no card says");
        assert!(super::max_seconds(&json!({"id": "img", "kind": "image"}), &cards).is_null(), "not audio");
    }

    /// A row's trained resolution: its entry's, else its card's (MiniMax-H3-Image's 2048 x 2048 and 4 MP floor), parsed
    /// as the catalog checks it; null when no card says
    #[test]
    fn a_rows_trained_resolution_comes_from_its_card() {
        let tr = json!({"sizes": ["2048x2048"], "min_pixels": 4194304, "note": "below 4 MP it leaves a grid"});
        let cards = vec![json!({"id": "minimax-h3-image", "kind": "image", "trained_resolution": tr.clone()})];
        assert_eq!(super::from_card(&json!({"id": "x", "kind": "image", "catalog": "minimax-h3-image"}), &cards, "trained_resolution"), tr);
        assert!(super::from_card(&json!({"id": "other", "kind": "image"}), &cards, "trained_resolution").is_null());
    }

    #[test]
    fn copies_are_the_backplanes_never_a_cards() {
        use super::{backplane_copies, Profile};
        let one = Profile::default();
        // two cards, two servers: two clips / pictures at once; enabled on one card: one
        assert_eq!(backplane_copies("video", 2, 2, &one, 2), (2, 2, 2));
        assert_eq!(backplane_copies("audio", 1, 2, &one, 2), (1, 1, 1));
        // a card fitting two copies is still held to the kind's servers
        let two = Profile::of_entry(&serde_json::json!({"concurrency": {"max_copies_per_card": 2, "recommended_copies": 2}}));
        assert_eq!(backplane_copies("image", 2, 2, &two, 2), (2, 2, 2));
        assert_eq!(backplane_copies("image", 1, 2, &two, 2), (2, 2, 2));
        // a chat model: one copy, its requests together
        assert_eq!(backplane_copies("llm", 2, 1, &one, 4), (1, 1, 4));
    }

    #[test]
    fn a_video_slot_names_its_model_by_the_daemon_or_the_engine() {
        use serde_json::json;
        // the daemon of 2026-11-03 left denoiser null for an engine naming its model by id: the slot read "not loaded"
        assert_eq!(super::video_model(&json!({"denoiser": null, "info": {"model": "minimax-h3-ref2va"}})), Some("minimax-h3-ref2va"));
        assert_eq!(super::video_model(&json!({"denoiser": "minimax-h3", "info": {"model": "/m/h3.gguf"}})), Some("minimax-h3"));
        assert_eq!(super::video_model(&json!({"engine": "unloaded"})), None);
    }

    #[test]
    fn every_engine_on_a_card_is_listed_and_one_of_a_group_counted() {
        let m = |id: &str, kind: &str, mb: u64, state: &str| json!({"id": id, "kind": kind, "vouch_mb": {"0": mb}, "headroom_mb": {"0": 0}, "state": state});
        let (a, b, c, d) = (m("h3", "video", 10, "unloaded"), m("other", "video", 9, "unloaded"), m("voice", "audio", 2, "unloaded"), m("chat", "llm", 5, "unloaded"));
        let rows = super::vouched_rows(&[&a, &b, &c, &d], "0");
        let counted = |id: &str| rows.iter().find(|r| r["model"] == id).unwrap()["counted"].clone();
        assert_eq!(rows.len(), 4);
        assert_eq!((counted("h3"), counted("other"), counted("voice"), counted("chat")), (json!(true), json!(false), json!(true), json!(true)));
        // the loaded one counts, not the largest
        let b = m("other", "video", 9, "loaded");
        let rows = super::vouched_rows(&[&a, &b], "0");
        assert_eq!(rows.iter().filter(|r| r["counted"] == true).map(|r| r["model"].clone()).collect::<Vec<_>>(), vec![json!("other")]);
        assert_eq!(rows.len(), 2);
    }

    use super::*;
    use backplane_scheduler::profile::Mode;
    use backplane_scheduler::room::Free;

    #[test]
    fn exclusive_mode_reads_from_an_entry_and_the_default_is_shared() {
        assert_eq!(Profile::of_entry(&json!({"id": "x"})).coexistence.mode, Mode::Shared);
        let m = json!({"coexistence": {"mode": "exclusive", "exclusive_reason": "x"}});
        assert_eq!(Profile::of_entry(&m).coexistence.mode, Mode::Exclusive);
    }

    fn chat_holder(mb: u64) -> Holder {
        Holder { what: Free::Chat("m".into()), mb, model: "m".into(), order: 2 }
    }

    #[test]
    fn chat_hold_tells_idle_from_held_and_a_silent_source_is_held() {
        let h = |a, c, k, s| chat_hold_of("m".into(), a, c, k, s);
        assert_eq!(h(Some(false), false, false, Some(false)), ChatHold::Idle("m".into()));
        for held in [h(Some(true), false, false, Some(false)), h(Some(false), true, false, Some(false)), h(Some(false), false, true, Some(false)),
                     h(Some(false), false, false, Some(true)), h(None, false, false, Some(false)), h(Some(false), false, false, None)] {
            assert_eq!(held, ChatHold::Held(Some("m".into())));
        }
    }

    #[test]
    fn an_idle_chat_model_goes_for_a_worker_and_a_kept_or_answering_one_stays() {
        assert!(chat_may_go(false, false, false, false));
        assert!(!chat_may_go(true, false, false, false), "running work never goes");
        assert!(!chat_may_go(false, true, false, false), "changing");
        assert!(!chat_may_go(false, false, true, false), "X-Keep-Up-S through the front door");
        assert!(!chat_may_go(false, false, false, true), "X-Keep-Up-S through the switcher");
    }

    #[test]
    fn a_worker_waiting_on_any_card_is_seen_shared_or_not() {
        let st = json!({"gpus": [
            {"gpu": 0, "shared": false, "engine": "waiting for the GPU: 1.6 GiB free, 27.5 GiB needed"},
            {"gpu": 1, "shared": true, "engine": "waiting for the GPU: 2.0 GiB free, 8.0 GiB needed"},
        ]});
        assert_eq!(waiting_workers(&st), vec![(0, 28160), (1, 8192)]);
        let st = json!({"gpus": [{"gpu": 0, "engine": "loaded"}, {"gpu": 1, "engine": "waiting for the GPU lock (held: x)"}, {"gpu": 2, "engine": "unloaded"}]});
        assert!(waiting_workers(&st).is_empty(), "the lock's wait and a loaded worker are not this");
    }

    #[test]
    fn an_engines_no_room_says_how_much_more_it_needs() {
        assert_eq!(needs_more_mb("no room: seedvr2: 2688 x 608 needs 10.9 GiB more on Intel(R) Arc(TM) Pro B70 Graphics and it has 13.7 free"), Some(11162));
        // a failed allocation names no amount: nothing to free for it
        assert_eq!(needs_more_mb("device allocation of 1024 bytes failed"), None);
    }

    #[test]
    fn room_comes_from_idle_holders_or_there_is_none() {
        assert_eq!(room::plan_room(30000, 28000, vec![chat_holder(30000)]).map(|p| p.len()), Some(0), "room without stopping anyone");
        assert_eq!(room::plan_room(1600, 28000, vec![chat_holder(30000)]).map(|p| p.len()), Some(1), "the idle chat model goes");
        assert!(room::plan_room(1600, 28000, vec![]).is_none(), "kept or answering: not in the list, so no room");
        assert!(room::plan_room(1600, 28000, vec![chat_holder(100)]).is_none(), "not enough even with it");
    }

    #[test]
    fn host_memory_counts_the_warm_cache_as_taken() {
        // MemAvailable counts a loaded model's warm cache; a new load must not rely on taking it
        assert_eq!(host_free_mb(16400, 12700), 3700);
        assert_eq!(host_free_mb(1000, 12700), 0);
        // a 42.5 GiB model with the margin does not fit beside it; with the holder's memory back it does
        let want = (42.5 * 1024.0) as u64 + RAM_MARGIN_MB;
        assert!(host_free_mb(16400, 12700) < want);
        assert_eq!(room::plan_room(3700, want, vec![chat_holder(43520 + 12700)]).map(|p| p.len()), Some(1));
    }

    #[test]
    fn a_speech_model_whose_card_says_edit_edits() {
        let (caps, methods) = capabilities(&json!({"id": "zonos3-mini", "kind": "audio", "arch": "zonos3", "speech": ["voices", "clone", "edit"]}));
        assert!(caps.contains(&"speech_edit") && methods.contains(&"audio.edit") && methods.contains(&"audio.speak"));
        let (caps, methods) = capabilities(&json!({"id": "voxcpm2", "kind": "audio", "arch": "voxcpm2", "speech": ["clone"]}));
        assert!(!caps.contains(&"speech_edit") && !methods.contains(&"audio.edit"));
    }

    #[test]
    fn a_voice_converter_converts_and_speaks_nothing() {
        let (caps, methods) = capabilities(&json!({"id": "cosyvoice3-vc", "kind": "audio", "arch": "cosyvoice3"}));
        assert!(caps.contains(&"voice_conversion") && !caps.contains(&"speech") && methods == ["audio.styletransfer"]);
    }

    #[test]
    fn a_voice_isolator_isolates_and_speaks_nothing() {
        let (caps, methods) = capabilities(&json!({"id": "voice-isolator", "kind": "audio", "arch": "voice-isolator"}));
        assert!(caps.contains(&"isolate") && !caps.contains(&"causal") && methods == ["audio.isolate"]);
        let (caps, methods) = capabilities(&json!({"id": "voice-isolator-realtime", "kind": "audio", "arch": "voice-isolator"}));
        assert!(caps.contains(&"lookahead") && methods == ["audio.isolate"]);
    }

    #[test]
    fn a_recogniser_transcribes_and_speaks_nothing() {
        let (caps, _) = capabilities(&json!({"id": "minimax-h3-regen2k-ic", "kind": "video", "arch": "minimax-h3", "does": ["regen2k"]}));
        assert_eq!(caps, vec!["regenerate_2k", "video_to_video", "sound"], "a 2K regeneration makes no clip from a prompt alone");
        // pi-H3: no ControlNet or masks; references and voices only over Ref2VA (the experimental -ref2va cards)
        let (caps, _) = capabilities(&json!({"id": "minimax-h3-pi-2step", "kind": "video", "arch": "minimax-h3"}));
        assert!(!caps.iter().any(|c| ["controlnet", "inpaint", "reference_images", "voice_reference"].contains(c)), "{caps:?}");
        let (caps, _) = capabilities(&json!({"id": "minimax-h3-pi-4step-ref2va", "kind": "video", "arch": "minimax-h3"}));
        assert!(caps.contains(&"reference_images") && caps.contains(&"voice_reference") && !caps.contains(&"controlnet"), "{caps:?}");
        // Ref2VA itself: references and the ControlNet
        let (caps, _) = capabilities(&json!({"id": "minimax-h3-ref2va", "kind": "video", "arch": "minimax-h3"}));
        assert!(caps.contains(&"reference_images") && caps.contains(&"controlnet"), "{caps:?}");
        let (caps, methods) = capabilities(&json!({"id": "haru-4b", "kind": "audio", "arch": "haru", "speech": ["realtime", "lockstep"]}));
        assert_eq!((caps, methods), (vec!["realtime", "lockstep"], vec![]), "a live conversation only: no audio.speak");
        let (caps, methods) = capabilities(&json!({"id": "sophon", "kind": "audio", "arch": "sophon-realtime", "speech": ["clone", "realtime"]}));
        assert!(caps.contains(&"realtime") && caps.contains(&"speech") && methods.contains(&"audio.speak"), "{caps:?} {methods:?}");
        let (caps, methods) = capabilities(&json!({"id": "whisper-large-v3-turbo", "kind": "audio", "arch": "whisper"}));
        assert_eq!(methods, vec!["audio.transcribe"]);
        assert!(caps.contains(&"word_timestamps") && !caps.contains(&"speech"));
        let (_, methods) = capabilities(&json!({"id": "voxcpm2", "kind": "audio", "arch": "voxcpm2", "speech": ["clone"]}));
        assert!(methods.contains(&"audio.speak") && !methods.contains(&"audio.transcribe"));
    }

    #[test]
    fn the_h3_image_cards_report_their_canvas() {
        let h3 = json!({"id": "minimax-h3-image-int8", "kind": "image", "arch": "minimax-h3-image"});
        assert_eq!(size_limits(&h3), Some((20_971_520, 256, 5056, 32)));
        // 3872 x 5056 (the 20 MP workflow's portrait) is inside it
        let (px, _, side, _) = size_limits(&h3).unwrap();
        assert!(3872u64 * 5056 <= px && 5056 <= side);
        assert!(size_limits(&json!({"id": "z", "kind": "image", "arch": "z-image"})).is_none());
        assert!(size_limits(&json!({"id": "x", "kind": "llm", "arch": "minimax-h3-image"})).is_none());
    }

    #[test]
    fn qwen_image_cards_say_they_draw_transparent_pictures() {
        for id in ["qwen-image-2.1-q8", "qwen-image-2.1-turbo-q8"] {
            let (caps, _) = capabilities(&json!({"id": id, "kind": "image", "arch": "qwen-image-2.1", "env": {}}));
            assert!(caps.contains(&"rgba") && caps.contains(&"generate"), "{id}");
        }
        let (caps, _) = capabilities(&json!({"id": "minimax-h3-image", "kind": "image", "arch": "minimax-h3-image", "env": {}}));
        assert!(!caps.contains(&"rgba"));
    }

    #[test]
    fn the_pdmd_2step_card_is_a_few_step_editor() {
        let card = json!({"id": "minimax-h3-image-pdmd2", "kind": "image", "arch": "minimax-h3-image", "env": {"NS_H3I_STEPS": "2", "NS_H3I_SHIFT": "12"}});
        let (caps, methods) = capabilities(&card);
        assert!(caps.contains(&"few_step") && caps.contains(&"edit") && caps.contains(&"generate"));
        assert_eq!(methods, vec!["image.generate", "image.edit"]);
        // the 6-step base card is not few-step
        let (caps, _) = capabilities(&json!({"id": "minimax-h3-image", "kind": "image", "arch": "minimax-h3-image", "env": {}}));
        assert!(!caps.contains(&"few_step") && caps.contains(&"edit"));
        let (caps, _) = capabilities(&json!({"id": "x", "kind": "image", "arch": "minimax-h3-image", "env": {"NS_H3I_STEPS": "6"}}));
        assert!(!caps.contains(&"few_step"));
        // both image methods hold the model by rsvp_s like every method that runs one (the live editor's rsvp_s: 900)
        assert!(super::super::backplane::runs_model("image.generate") && super::super::backplane::runs_model("image.edit"));
        assert!(super::super::backplane::OWN_FIELDS.contains(&"rsvp_s"));
    }

    #[test]
    fn a_load_under_way_counts_what_it_has_yet_to_take() {
        let c = json!({"vram_total_mb": 32768, "vram_used_mb": 8192,
                       "procs": [{"port": "8086", "vram_mb": 6000}, {"port": "8087", "vram_mb": 2192}]});
        assert_eq!(free_on(&c, &[]), 24576);
        // an audio server loading on :8097 for 10 GiB, nothing of it on the card yet
        assert_eq!(free_on(&c, &[(8097, 10240)]), 24576 - 10240);
        // the image server on :8086 placed for 20000, 6000 of it taken so far
        assert_eq!(free_on(&c, &[(8086, 20000)]), 24576 - 14000);
        // one that took more than placed for owes nothing
        assert_eq!(free_on(&c, &[(8087, 1000)]), 24576);
        // never below nothing
        assert_eq!(free_on(&c, &[(8097, 40000)]), 0);
    }

    #[test]
    fn a_chat_model_split_over_every_card_has_no_choice_of_cards() {
        let cards = vec![
            json!({"id": "glm-5.3-flash-uncensored", "kind": "llm", "gpus": "all"}),
            json!({"id": "qwen3.8-27b-q8", "kind": "llm", "gpus": "0"}),
            json!({"id": "breeze-tts-2", "kind": "audio", "gpus": "all"}),
        ];
        // the registry entry may say one card (set before): the model card decides
        assert!(spans_all(&json!({"id": "glm-5.3-flash-uncensored", "kind": "llm", "gpus": "0"}), &cards));
        // a variant registered under its own id, its card named by `catalog`
        assert!(spans_all(&json!({"id": "glm-128k", "catalog": "glm-5.3-flash-uncensored", "kind": "llm"}), &cards));
        assert!(!spans_all(&json!({"id": "qwen3.8-27b-q8", "kind": "llm"}), &cards), "a one-card chat model");
        assert!(!spans_all(&json!({"id": "breeze-tts-2", "kind": "audio"}), &cards), "an audio model's all is where its copies may go");
        assert!(!spans_all(&json!({"id": "my-own", "kind": "llm", "gpus": "all"}), &cards), "no model card: a choice");
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::load_failed;

    #[test]
    fn a_server_that_refused_for_room_is_no_room_and_a_crash_stays_502() {
        // a spanning engine's refusal (core's Error::no_room), as `audio start` says it: the container's last lines
        let e = "audio start sophon-realtime-32b-flash on GPUs 0 + 1: nextsycl: nextsycl-audio ended while loading - its last lines: loading sophon \
                 | Error: no room: sophon needs about 23.4 GiB on Intel(R) Arc(TM) Pro B70 (and 1.5 GiB kept free); 12.1 GiB are free \
                 (/var/home/u/src/nextsycl/dist/nextsycl audio logs)".to_string();
        let (st, m) = load_failed("sophon-realtime-32b-flash", "GPUs 0 + 1", e);
        assert_eq!(st, 503);
        assert!(m.starts_with("no room for sophon-realtime-32b-flash on GPUs 0 + 1: its server refused to load (Error: no room: sophon needs about 23.4 GiB"), "{m}");
        assert!(m.contains("12.1 GiB are free); it loads once the room is there - audio start sophon"), "the reason without where the logs are: {m}");
        assert_eq!(super::super::api::code_of(st), "no_room");
        assert!(super::super::api::retryable(st, "no_room"));
        // the learned ask still reads its figures
        assert_eq!(backplane_scheduler::place::asked_mb(&m).map(|x| x.0), Some(23961));
        // an engine's plain "needs about ... GiB are free" (zonos3's), the first of its last lines
        let e = "audio start zonos3-mini on GPU 0: nextsycl-audio ended while loading - its last lines: zonos3 needs about 5.6 GiB on B70; \
                 3.1 GiB are free | nextsycl: ended (nextsycl audio logs)".to_string();
        let (st, m) = load_failed("zonos3-mini", "GPU 0", e);
        assert_eq!(st, 503);
        assert!(m.contains("(zonos3 needs about 5.6 GiB on B70; 3.1 GiB are free)"), "{m}");
        // the device out of memory while loading
        let (st, _) = load_failed("x", "GPU 1", "image start x on GPU 1: nextsycl-image ended while loading - its last lines: \
                                   UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY (nextsycl image logs)".into());
        assert_eq!(st, 503);
        // a crash is not room: 502, the error as it was
        let crash = "audio start zonos3-mini on GPU 0: nextsycl-audio ended while loading - its last lines: GPU 0: no such device \
                     | nextsycl: ended (nextsycl audio logs)".to_string();
        assert_eq!(load_failed("zonos3-mini", "GPU 0", crash.clone()), (502, crash));
        assert_eq!(load_failed("y", "GPU 0", "image run failed (exit 125)".into()).0, 502);
    }
}

#[cfg(test)]
mod span_tests {
    use super::{card_figures, cards_of_port, one_card, start_args};
    use serde_json::json;

    fn sophon() -> serde_json::Value {
        json!({"id": "sophon-realtime-32b-flash", "kind": "audio", "gpus": "0,1", "spans": true, "vram_gib": 23.0, "vram_gib_per_card": [23.0, 5.5]})
    }

    #[test]
    fn a_model_whose_one_copy_spans_its_cards_is_not_one_card_a_copy() {
        assert!(!one_card(&sophon()));
        assert!(one_card(&json!({"id": "breeze-tts-2", "kind": "audio", "gpus": "0,1"})), "an audio model's cards are where its copies go");
        assert!(one_card(&json!({"id": "x", "kind": "llm", "gpus": "0|1"})));
        // spans means nothing to a chat model (its gpus spread it)
        assert!(!one_card(&json!({"id": "x", "kind": "llm", "gpus": "0,1", "spans": true})));
        assert!(super::registry::spans(&sophon()) && !super::registry::spans(&json!({"kind": "llm", "spans": true})));
    }

    #[test]
    fn a_spanning_model_needs_its_own_share_on_each_card() {
        let cap = 30000;
        let v = card_figures(&sophon(), &[0, 1], &|_| cap).unwrap();
        assert_eq!((v[&0], v[&1]), (23552, 5632));
        // its cards in another order take the shares in that order
        let v = card_figures(&sophon(), &[1, 0], &|_| cap).unwrap();
        assert_eq!((v[&1], v[&0]), (23552, 5632));
        // without shares: vram_gib on each; a model that does not span ignores a stray list
        let mut no_shares = sophon();
        no_shares.as_object_mut().unwrap().remove("vram_gib_per_card");
        assert_eq!(card_figures(&no_shares, &[0, 1], &|_| cap).unwrap()[&1], 23552);
        let one = json!({"id": "a", "kind": "audio", "gpus": "0,1", "vram_gib": 6.0, "vram_gib_per_card": [1.0, 2.0]});
        assert_eq!(card_figures(&one, &[0, 1], &|_| cap).unwrap()[&0], 6144);
        assert_eq!(card_figures(&json!({"vram_gib": 40.0}), &[0], &|_| cap).unwrap()[&0], cap, "never more than a card holds");
        assert!(card_figures(&json!({"id": "x"}), &[0], &|_| cap).is_none());
    }

    #[test]
    fn a_spanning_server_starts_on_all_its_cards() {
        let a = start_args("audio", "sophon-realtime-32b-flash", 0, 8087, &[0, 1], "127.0.0.1", Some(600));
        assert_eq!(a.join(" "), "audio start sophon-realtime-32b-flash --gpu 0 --gpus 0,1 --port 8087 --host 127.0.0.1 --wfe --slot 0 --idle-exit 600");
        // one card: as before, no --gpus; pinned: no idle exit
        let a = start_args("image", "z", 1, 8096, &[1], "0.0.0.0", None);
        assert_eq!(a.join(" "), "image start z --gpu 1 --port 8096 --host 0.0.0.0 --wfe --slot 1");
    }

    #[test]
    fn a_spanning_servers_row_lists_every_card_it_holds() {
        let cards = json!([{"index": 0, "procs": [{"port": "8087", "vram_mb": 23000}]}, {"index": 1, "procs": [{"port": "8087", "vram_mb": 5600}, {"port": "8097"}]}]);
        assert_eq!(cards_of_port(&cards, 8087), vec![0, 1]);
        assert_eq!(cards_of_port(&cards, 8097), vec![1]);
    }
}

#[cfg(test)]
mod one_of_tests {

    #[test]
    fn a_run_on_one_card_keeps_a_spread_chat_model_off_but_not_a_one_of_one() {
        assert!(super::needs_all_cards(&json!({"kind": "llm", "gpus": "0,1"})));
        assert!(super::needs_all_cards(&json!({"kind": "llm", "gpus": "all"})));
        assert!(!super::needs_all_cards(&json!({"kind": "llm", "gpus": "0|1"})));
        assert!(!super::needs_all_cards(&json!({"kind": "image", "gpus": "0|1"})));
    }
    use super::{gpus_value, pick_card};
    use backplane_scheduler::room::{Free, Holder};
    use serde_json::json;

    fn holder() -> Holder {
        Holder { what: Free::Server("image".into(), 0), mb: 4000, model: "x".into(), order: 0 }
    }

    #[test]
    fn a_one_of_chat_model_goes_where_it_fits_now_else_where_idle_work_can_go() {
        assert_eq!(pick_card(&[(0, Some(vec![])), (1, Some(vec![]))]), 0, "both fit now: the first listed");
        assert_eq!(pick_card(&[(0, Some(vec![holder()])), (1, Some(vec![]))]), 1, "the second fits without stopping anything");
        assert_eq!(pick_card(&[(0, None), (1, Some(vec![holder()]))]), 1, "the first has no room even then");
        assert_eq!(pick_card(&[(0, None), (1, None)]), 0, "no room anywhere: it waits on the first");
    }

    #[test]
    fn a_one_of_entry_keeps_its_choice_when_its_cards_change() {
        assert_eq!(gpus_value(&json!({"gpus": "0|1"}), &[0, 1]), "0|1");
        assert_eq!(gpus_value(&json!({"gpus": "0,1"}), &[0, 1]), "0,1");
        assert_eq!(gpus_value(&json!({"gpus": "0"}), &[1]), "1");
    }
}

/// The front door's memory plan against cards of other sizes: fake 16, 24 and 32 GB cards and a mixed pair (what the
/// driver reports, MiB), the models as hardac1 registers them
#[cfg(test)]
mod card_memory_tests {
    use super::{card_total, cards_it_fits, vouch, MARGIN_MB};
    use serde_json::{json, Value};
    use std::collections::BTreeMap;

    const C16: u64 = 16384;
    const C24: u64 = 24576;
    const C32: u64 = 32768;

    /// hardac1's registered models (2026-11-22), as their entries carry them: kind, cards, figures
    fn served() -> Vec<Value> {
        let m = |id: &str, kind: &str, gpus: &str, gib: Option<f64>| {
            let mut v = json!({"id": id, "kind": kind, "gpus": gpus});
            if let Some(g) = gib {
                v["vram_gib"] = json!(g);
            }
            v
        };
        vec![m("qwen-image-2.1-q8", "image", "0,1", Some(25.0)), m("minimax-music3", "audio", "0,1", Some(23.0)),
             m("qwen3-tts-custom", "audio", "0,1", Some(4.5)), m("deepseek-r1-iq1s", "llm", "all", Some(30.0)),
             m("nemotron-3.5-super-iq1m", "llm", "all", Some(22.0)), m("hunyuanimage-2.1-q8", "image", "0,1", Some(27.0)),
             m("hunyuan3d-2.1", "model3d", "0,1", Some(21.0)), m("trellis2", "model3d", "0,1", Some(10.0)),
             m("seedvr2", "image", "0,1", Some(26.0)), m("flashvsr", "image", "0,1", Some(18.0)), m("z-image-turbo", "image", "0", Some(24.0)),
             m("p-h3-image", "image", "0,1", Some(26.5)), m("minimax-m3.1-flash-iq1m", "llm", "all", Some(30.5)),
             m("qwen3.8-flash-next-coder-iq1_m", "llm", "0|1", Some(30.8)), m("qwen3.8-27b-q8", "llm", "0|1", Some(30.5)),
             m("minimax-h3", "video", "0,1", None), m("minimax-h3-mpeg", "video", "0,1", Some(27.3)), m("unlimited-ocr-q8", "image", "0,1", None),
             m("glm-5.3-flash-uncensored", "llm", "0,1", None),
             json!({"id": "sophon-realtime-32b-flash", "kind": "audio", "gpus": "0,1", "spans": true, "vram_gib": 25.5, "vram_gib_per_card": [25.5, 6.2]})]
    }

    fn gpus(m: &Value) -> Vec<usize> {
        let g = m["gpus"].as_str().unwrap_or("0");
        if g == "all" { vec![0, 1] } else { super::registry::gpu_list(g) }
    }

    /// The vouch before 2026-11-22 (`vouched_mb` with the first card's size for every card, 32 GiB when not known):
    /// the reference the plan for hardac1's two cards must still equal
    fn old_vouch(m: &Value, gpus: &[usize], files: u64, card_mb: u64) -> BTreeMap<usize, u64> {
        let cap = card_mb.saturating_sub(MARGIN_MB + 512);
        if let Some(v) = super::card_figures(m, gpus, &|_| cap) {
            return v;
        }
        let files = if super::registry::spans(m) { files / gpus.len().max(1) as u64 } else { files };
        let per = match super::registry::kind_of(m) {
            "video" => card_mb.saturating_sub(4096),
            "image" => files * 105 / 100 + 4096,
            "audio" => files * 110 / 100 + 2048,
            "model3d" => files * 110 / 100 + 6144,
            _ => files / gpus.len() as u64 + 2048,
        };
        gpus.iter().map(|g| (*g, per.min(cap))).collect()
    }

    #[test]
    fn nothing_is_planned_over_a_card_and_the_reserve_is_kept() {
        for totals in [vec![(0, C16)], vec![(0, C24)], vec![(0, C32)], vec![(0, C16), (1, C32)], vec![(0, C32), (1, C24)]] {
            for m in served() {
                let gs: Vec<usize> = gpus(&m).into_iter().filter(|g| totals.iter().any(|t| t.0 == *g)).collect();
                if gs.is_empty() {
                    continue;
                }
                // a model that ran here too: its peak (an edit touching the card's whole memory) is capped as well
                let seen: BTreeMap<usize, u64> = gs.iter().map(|g| (*g, 40_000)).collect();
                for (seen, files) in [(None, 0), (None, 60_000), (Some(&seen), 0)] {
                    let (v, _) = vouch(&m, &gs, seen, files, &|g| card_total(&totals, g));
                    for (g, mb) in &v {
                        let total = card_total(&totals, *g).unwrap();
                        assert!(mb + MARGIN_MB + 512 <= total, "{} on GPU {g} ({total} MiB): {mb} MiB planned, 1.5 GiB not kept", m["id"]);
                    }
                }
            }
        }
    }

    #[test]
    fn a_model_larger_than_its_cards_is_refused_with_a_clear_error() {
        let zimg = json!({"id": "z-image-turbo", "kind": "image", "gpus": "0", "vram_gib": 24.0});
        let fits = |m: &Value, totals: &[(usize, u64)]| cards_it_fits(m, &gpus(m), 0, &|g| card_total(totals, g));
        let e = fits(&zimg, &[(0, C16)]).unwrap_err();
        assert!(e.contains("z-image-turbo cannot load on its cards: it needs 24.0 GiB on GPU 0, which holds 16.0 GiB (with 1.5 GiB kept free)"), "{e}");
        assert!(e.contains("refused, not tried"), "{e}");
        assert!(fits(&zimg, &[(0, C24)]).is_err(), "24 GiB and the reserve are past a 24 GiB card");
        assert_eq!(fits(&zimg, &[(0, C32)]).unwrap(), vec![0]);
        // a mixed pair: the card it fits on, the other left out (the room plan never tries it there)
        let qimg = json!({"id": "qwen-image-2.1-q8", "kind": "image", "gpus": "0,1", "vram_gib": 25.0});
        assert_eq!(fits(&qimg, &[(0, C16), (1, C32)]).unwrap(), vec![1]);
        assert!(fits(&qimg, &[(0, C16), (1, C24)]).unwrap_err().contains("GPU 0, which holds 16.0 GiB; 25.0 GiB on GPU 1, which holds 24.0 GiB"));
        // one copy over two cards: each card its share, any one short refuses it
        let sophon = json!({"id": "sophon", "kind": "audio", "gpus": "0,1", "spans": true, "vram_gib": 25.5, "vram_gib_per_card": [25.5, 6.2]});
        assert_eq!(fits(&sophon, &[(0, C32), (1, C16)]).unwrap(), vec![0, 1]);
        assert!(fits(&sophon, &[(0, C16), (1, C32)]).unwrap_err().contains("25.5 GiB on GPU 0, which holds 16.0 GiB"));
        // an estimate from its files when its card states nothing (an image model: files x 1.05 + 4 GiB)
        let big = json!({"id": "big", "kind": "image", "gpus": "0"});
        assert!(cards_it_fits(&big, &[0], 20_000, &|_| Some(C16)).is_err());
        assert!(cards_it_fits(&big, &[0], 8_000, &|_| Some(C16)).is_ok());
        // chat models and models streaming from their files size themselves to the card (their engines refuse); a card
        // not known yet waits in the room plan
        let chat = json!({"id": "q27", "kind": "llm", "gpus": "0|1", "vram_gib": 30.5});
        assert_eq!(fits(&chat, &[(0, C16), (1, C16)]).unwrap(), vec![0, 1]);
        assert!(fits(&json!({"id": "s", "kind": "audio", "gpus": "0", "vram_gib": 40.0, "streams": true}), &[(0, C16)]).is_ok());
        assert_eq!(cards_it_fits(&zimg, &[0], 0, &|_| None).unwrap(), vec![0]);
        // refused is not no-room: not retryable (another box may be bigger, this one never will be)
        assert_eq!(super::super::api::code_of(409), "conflict");
        assert!(!super::super::api::retryable(409, "conflict"));
    }

    /// No change for hardac1's cards (the B70 and the B65 report 32768 MiB each): every served model's vouch equals the
    /// old one, and every one fits all its cards
    #[test]
    fn hardac1s_plans_are_unchanged() {
        let totals = [(0usize, C32), (1, C32)];
        let mut printed = Vec::new();
        for m in served() {
            let gs = gpus(&m);
            for files in [0, 9_000, 120_000] {
                let (new, _) = vouch(&m, &gs, None, files, &|g| card_total(&totals, g));
                assert_eq!(new, old_vouch(&m, &gs, files, C32), "{} (files {files} MiB)", m["id"]);
            }
            assert_eq!(cards_it_fits(&m, &gs, 0, &|g| card_total(&totals, g)).unwrap(), gs, "{}", m["id"]);
            printed.push(format!("{}: {:?}", m["id"].as_str().unwrap(), vouch(&m, &gs, None, 0, &|g| card_total(&totals, g)).0));
        }
        // a card the list does not have yet: the box's largest, as the old 32 GiB default on this box
        assert_eq!(card_total(&totals, 7), Some(C32));
        assert_eq!(card_total(&[], 0), None);
        eprintln!("hardac1 vouches (MiB a card):\n  {}", printed.join("\n  "));
    }
}
