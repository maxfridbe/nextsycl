//! Where a decode token's time goes, from device stamps (NS_DS41_BREAKDOWN=1, debug; needs NS_PROFILE=gpu for the
//! queues' timestamps). A stamp (ns_stamp: a one-item kernel) is queued at each boundary of a decode layer; the segment
//! between two stamps on one card is booked under the later stamp's label. Segments with no kernels in them (the
//! routing's read back and the host's turn, the wait for an expert's copy) are the card standing idle. The window
//! starts at decode step NS_DS41_BD_FROM (default 64: past the warm-up after an unseen prompt); the engine's host
//! counters are snapshot there too, so the report is per steady token.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// A segment's label: what ran between the stamp before and this one
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Lab {
    /// a layer's start: the layer before's closing hc_post, the host's guess work (prefetch, reads ahead), the Engram
    LayerGap = 0,
    /// the attention half (two mHC halves, the attention)
    Attention = 1,
    /// the router (+ the next layer's guess), route1, the VRAM experts' products, the shared expert
    PreRead = 2,
    /// nothing queued: the routing's read back and the host's routing
    ReadBack = 3,
    /// nothing queued (but uploads): the host's turn - waits for file reads, the swaps' submission
    Turn = 4,
    /// nothing queued: the products wait on the device for experts still being copied up
    CopyWait = 5,
    /// the products of the experts the GPU's routing found no slot for, and the combine
    Products = 6,
    /// the card's last layer to the end of the pass on it
    Tail = 7,
    /// the attention half's parts (NS_DS41_BD_ATTN=1; the attention half is then what follows o_b: the mirror, the FFN
    /// half's mixes): the Engram and the attention half's mixes, q_a + kv, their norms / rotation / ring (post), the
    /// compressor, the indexer, q_b, the attention, o_a, o_b
    AHc = 8,
    AQaKv = 9,
    APost = 10,
    AComp = 11,
    AIndex = 12,
    AQb = 13,
    AAttend = 14,
    AOa = 15,
    AOb = 16,
}
pub const NLAB: usize = 17;
pub const NAMES: [&str; NLAB] = ["layer start (hc_post, guess work, Engram)", "attention half", "router + VRAM products + shared",
                                 "read back + host routing (idle)", "host turn: reads, swaps (idle)", "copy wait (idle)",
                                 "other products + combine", "card tail", "attn: Engram + mixes", "attn: q_a + kv", "attn: post",
                                 "attn: compressor", "attn: indexer", "attn: q_b", "attn: attend", "attn: o_a", "attn: o_b"];

fn attn_parts() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_BD_ATTN").is_ok_and(|v| v != "0"))
}

/// A stamp inside the attention half (NS_DS41_BD_ATTN=1, one decode row)
pub fn sub(ops: &crate::ops::Ops, t: usize, lab: Lab) {
    if t == 1 && attn_parts() {
        stamp(ops, lab);
    }
}

pub fn on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_BREAKDOWN").is_ok_and(|v| v != "0") && std::env::var("NS_PROFILE").is_ok_and(|v| v == "gpu"))
}
fn from_step() -> u64 {
    std::env::var("NS_DS41_BD_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(64)
}

#[derive(Default)]
pub struct Bd {
    /// the window is open (decode steps from NS_DS41_BD_FROM)
    live: bool,
    /// this token's stamps: card, label, ticket, the host's time at queueing
    pending: Vec<(usize, Lab, i64, Instant)>,
    /// device ns by card and label, and of it the part a stamp waited from its submission to its start while the card was idle
    pub dev: [[u64; NLAB]; 2],
    pub lat: [[u64; NLAB]; 2],
    /// host ns between the stamps' queueing by card and label
    pub host: [[u64; NLAB]; 2],
    /// a card's span (first stamp's start to last stamp's end) summed
    pub span: [u64; 2],
    pub tokens: u64,
    /// the host's wall between steps over the window
    pub wall_ns: u64,
    last_step: Option<Instant>,
    /// the engine's host counters at the window's start
    pub base: Vec<u64>,
}

pub static BD: Mutex<Option<Bd>> = Mutex::new(None);

/// Queue a stamp on part `p`'s card (decode, the window open)
pub fn stamp(ops: &crate::ops::Ops, lab: Lab) {
    if !on() {
        return;
    }
    let mut g = BD.lock().unwrap();
    let Some(b) = g.as_mut() else { return };
    if !b.live {
        return;
    }
    if let Ok(t) = ops.stamp() {
        b.pending.push((ops.gpu.index, lab, t, Instant::now()));
    }
}

/// Called at each decode step's start (step n): the last token's stamps read and booked, the window opened at its step
pub fn step(n: u64, parts: &[&crate::ops::Ops], counters: &[&AtomicU64]) {
    if !on() {
        return;
    }
    let mut g = BD.lock().unwrap();
    let b = g.get_or_insert_with(Bd::default);
    let now = Instant::now();
    if b.live {
        let pend = std::mem::take(&mut b.pending);
        if !pend.is_empty() {
            b.tokens += 1;
            let (dev0, span0, wall0) = (b.dev, b.span, b.wall_ns);
            if let Some(t0) = b.last_step {
                b.wall_ns += now.duration_since(t0).as_nanos() as u64;
            }
            for ops in parts {
                let card = ops.gpu.index;
                let ci = card.min(1);
                let mine: Vec<_> = pend.iter().filter(|s| s.0 == card).collect();
                let mut prev: Option<((u64, u64, u64), Instant)> = None;
                let mut first = None;
                for s in &mine {
                    let Ok(tm) = ops.stamp_times(s.2) else { continue };
                    first.get_or_insert(tm.1);
                    if let Some((pt, ph)) = prev {
                        let li = s.1 as usize;
                        b.dev[ci][li] += tm.1.saturating_sub(pt.2);
                        // submitted after the card ran dry: from then to its start is the launch's latency on an idle card
                        if tm.0 > pt.2 {
                            b.lat[ci][li] += tm.1.saturating_sub(tm.0);
                        }
                        b.host[ci][li] += s.3.duration_since(ph).as_nanos() as u64;
                    }
                    prev = Some((tm, s.3));
                }
                if let (Some(f), Some((pt, _))) = (first, prev) {
                    b.span[ci] += pt.2.saturating_sub(f);
                }
            }
            // NS_DS41_BD_DUMP: this token's segments a card (device ns by label), spans and wall
            if crate::xtrace::bd_dump_on() {
                let d: Vec<Vec<u64>> = (0..2).map(|ci| (0..NLAB).map(|li| b.dev[ci][li] - dev0[ci][li]).collect()).collect();
                crate::xtrace::bd(&serde_json::json!({"n": n - 1, "wall": b.wall_ns - wall0, "span": [b.span[0] - span0[0], b.span[1] - span0[1]], "dev": d}).to_string());
            }
        }
    } else if n >= from_step() {
        b.live = true;
        b.base = counters.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    }
    b.last_step = Some(now);
}

/// The report's lines (counters: the same list `step` was given, with their names)
pub fn report(counters: &[(&str, &AtomicU64)]) -> Vec<String> {
    let g = BD.lock().unwrap();
    let Some(b) = g.as_ref() else { return Vec::new() };
    if b.tokens == 0 {
        return vec!["[breakdown: the window (NS_DS41_BD_FROM) never opened]".into()];
    }
    let n = b.tokens as f64;
    let ms = |ns: u64| ns as f64 * 1e-6 / n;
    let mut v = vec![format!("[breakdown over {} decode tokens from step {}: wall {:.2} ms a token; card spans GPU 0 {:.2} / GPU 1 {:.2} ms (the rest: hand-over, head, sampling, host)]",
                             b.tokens, from_step(), ms(b.wall_ns), ms(b.span[0]), ms(b.span[1]))];
    for ci in 0..2 {
        let tot: u64 = b.dev[ci].iter().sum();
        v.push(format!("[  GPU {ci}: device ms a token by segment (idle launch latency in it; host ms between the stamps): {} | sum {:.2}]",
                       (0..NLAB).filter(|&li| b.dev[ci][li] > 0).map(|li| format!("{} {:.2} ({:.2}; host {:.2})", NAMES[li], ms(b.dev[ci][li]), ms(b.lat[ci][li]), ms(b.host[ci][li])))
                           .collect::<Vec<_>>().join(", "), ms(tot)));
    }
    v.push(format!("[  host counters a token over the window: {}]",
                   counters.iter().enumerate().map(|(i, (name, c))| {
                       let d = c.load(Ordering::Relaxed).saturating_sub(b.base.get(i).copied().unwrap_or(0));
                       if name.ends_with("_NS") { format!("{name} {:.3} ms", d as f64 * 1e-6 / n) } else { format!("{name} {:.2}", d as f64 / n) }
                   }).collect::<Vec<_>>().join(", ")));
    v
}
