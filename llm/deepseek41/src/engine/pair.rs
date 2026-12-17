//! Speed round 8's pilot: two greedy conversations' decode pipelined over the two parts (`nextsycl llm pair-check`; nothing
//! else reaches it, the solo path is untouched). A token's pass is split where `forward_pass` hands the streams from the
//! first part to the second: the first part's layers (the embedding, the Engram's start, the B70's layers, the streams read
//! back) run on the calling thread, which owns that part; the second part's layers and the head run on one thread of its
//! own, which owns the second part. While the second part finishes one conversation's token, the first runs the other's.
//!
//! Each conversation has one token in flight at most: its `Session` (raw rings, compressed and indexer keys, history,
//! `gen_from`, the towers' state) moves with its token from stage to stage by `&mut` and comes back with the logits; nothing
//! of it is shared. The handoff between the stages is a channel of one (bounded), each hand tagged with its conversation
//! and position, the streams carried in host memory owned by the hand until the second part has copied them up. What is
//! shared is per part - its expert stores, arena, pinned rings - and each part is driven by its single owner, so the two
//! conversations' passes reach a part one after the other, in the order its owner takes them. The position is committed
//! after the logits; a cancelled or failed conversation is drained (its pass in flight waited for) and discarded, the
//! other finishes.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Arc;
use std::time::Instant;

use nextsycl_core::{DevBuf, Error, Result};
use nextsycl_llm::Sampler;

use super::{commit, engram, f32s, mtp_greedy, Ds41, Session, FUSE_LIVE};

/// The two halves of a token's pass. `first` runs on the caller's thread only and `second` on one other thread only: each
/// part has one owner. `Sync` because the second thread borrows it; nothing here needs more than that.
pub(crate) trait Stages: Sync {
    /// a conversation's private state (moves with its token)
    type Sess: Send;
    /// what crosses from the first part to the second (owned: host memory)
    type Act: Send;
    /// the pass's result (the logits)
    type Out: Send;
    /// the position the conversation's next token takes
    fn pos(s: &Self::Sess) -> usize;
    fn first(&self, sid: usize, s: &mut Self::Sess, tok: u32) -> Result<Self::Act>;
    fn second(&self, sid: usize, s: &mut Self::Sess, tok: u32, a: Self::Act) -> Result<Self::Out>;
    /// the position committed (after the logits)
    fn advance(&self, s: &mut Self::Sess);
}

/// What the caller makes of a conversation's logits
#[derive(Debug)]
pub(crate) enum Next {
    /// its next token
    Go(u32),
    /// finished (a stop token or its length)
    Stop,
    /// given up: discarded
    Cancel,
    /// everything drained and the run fails (a guard tripped, e.g. free VRAM)
    Abort(String),
}

/// How a conversation ended
#[derive(Debug, Clone, PartialEq)]
pub enum End {
    Done,
    /// cancelled (its session is to be discarded)
    Cancelled,
    /// a stage failed (its session is dirty: discard it)
    Failed(String),
}

/// One pass's times: the first stage's start and end (the hand made), the second's start and end, the commit
#[derive(Debug, Clone, Copy)]
pub struct Tick {
    pub sid: usize,
    pub pos: usize,
    pub t0: Instant,
    pub t1: Instant,
    pub t2: Instant,
    pub t3: Instant,
    pub t4: Instant,
}

struct Hand<'s, S: Stages> {
    sid: usize,
    pos: usize,
    tok: u32,
    sess: &'s mut S::Sess,
    act: S::Act,
    t0: Instant,
    t1: Instant,
}

struct Back<'s, S: Stages> {
    sid: usize,
    pos: usize,
    sess: &'s mut S::Sess,
    out: Result<S::Out>,
    t: [Instant; 4],
}

enum Lane<'s, T> {
    Ready(&'s mut T, u32),
    Flying(usize),
    Ended(End),
}

/// The pipeline: `lanes` (a session and its next token each) decoded until `on_out` stops each; lanes start in the given
/// order and the first part takes them first come, first served (alternating while both run). `cancel[i]` set: lane i is
/// discarded at its next turn (a pass in flight is waited for first). An `Abort` or a stage panicking ends the run with an
/// error after every pass in flight is back.
pub(crate) fn run<'s, S: Stages>(st: &S, lanes: Vec<(&'s mut S::Sess, u32)>, cancel: &[AtomicBool], mut on_out: impl FnMut(usize, S::Out) -> Next)
                                 -> Result<(Vec<End>, Vec<Tick>)> {
    let n = lanes.len();
    if cancel.len() != n {
        return Err(Error(format!("pair: {n} lanes, {} cancel flags", cancel.len())));
    }
    let mut lane: Vec<Lane<'s, S::Sess>> = Vec::with_capacity(n);
    let mut ready: VecDeque<usize> = VecDeque::new();
    for (i, (s, tok)) in lanes.into_iter().enumerate() {
        lane.push(Lane::Ready(s, tok));
        ready.push_back(i);
    }
    let mut ticks = Vec::new();
    let mut abort: Option<String> = None;
    std::thread::scope(|sc| -> Result<(Vec<End>, Vec<Tick>)> {
        // the handoff: one hand waits while the second part works on another
        let (htx, hrx): (SyncSender<Hand<'s, S>>, Receiver<Hand<'s, S>>) = sync_channel(1);
        let (btx, brx) = sync_channel::<Back<'s, S>>(n.max(1));
        let second = sc.spawn(move || {
            for h in hrx {
                let t2 = Instant::now();
                let Hand { sid, pos, tok, sess, act, t0, t1 } = h;
                let out = if S::pos(sess) != pos {
                    Err(Error(format!("pair: a hand tagged conversation {sid} at {pos} found its session at {}", S::pos(sess))))
                } else {
                    st.second(sid, sess, tok, act)
                };
                let t3 = Instant::now();
                if btx.send(Back { sid, pos, sess, out, t: [t0, t1, t2, t3] }).is_err() {
                    return;
                }
            }
        });
        let mut flying = 0usize;
        // a pass back: committed, or its conversation discarded
        let mut land = |b: Back<'s, S>, lane: &mut Vec<Lane<'s, S::Sess>>, ready: &mut VecDeque<usize>, ticks: &mut Vec<Tick>, abort: &mut Option<String>| -> Result<()> {
            let Back { sid, pos, sess, out, t } = b;
            match lane.get(sid) {
                Some(Lane::Flying(p)) if *p == pos => {}
                _ => return Err(Error(format!("pair: conversation {sid}'s pass at {pos} came back unasked"))),
            }
            if abort.is_some() {
                lane[sid] = Lane::Ended(End::Failed(abort.clone().unwrap_or_default()));
                return Ok(());
            }
            if cancel[sid].load(Ordering::Acquire) {
                lane[sid] = Lane::Ended(End::Cancelled);
                return Ok(());
            }
            match out {
                Err(e) => lane[sid] = Lane::Ended(End::Failed(e.0)),
                Ok(o) => {
                    st.advance(sess);
                    let nx = on_out(sid, o);
                    ticks.push(Tick { sid, pos, t0: t[0], t1: t[1], t2: t[2], t3: t[3], t4: Instant::now() });
                    match nx {
                        Next::Go(tok) => {
                            lane[sid] = Lane::Ready(sess, tok);
                            ready.push_back(sid);
                        }
                        Next::Stop => lane[sid] = Lane::Ended(End::Done),
                        Next::Cancel => lane[sid] = Lane::Ended(End::Cancelled),
                        Next::Abort(why) => {
                            lane[sid] = Lane::Ended(End::Failed(why.clone()));
                            *abort = Some(why);
                        }
                    }
                }
            }
            Ok(())
        };
        let mut fault: Option<Error> = None;
        loop {
            // passes back first (keeps the order the conversations finished in)
            while let Ok(b) = brx.try_recv() {
                flying -= 1;
                if let Err(e) = land(b, &mut lane, &mut ready, &mut ticks, &mut abort) {
                    fault.get_or_insert(e);
                }
            }
            if let Some(why) = &abort {
                // everything not in flight ends now; what is in flight is drained below
                for (i, l) in lane.iter_mut().enumerate() {
                    if matches!(l, Lane::Ready(..)) {
                        *l = Lane::Ended(End::Failed(why.clone()));
                        ready.retain(|r| *r != i);
                    }
                }
            }
            if fault.is_none() {
                if let Some(sid) = ready.pop_front() {
                    let Lane::Ready(sess, tok) = std::mem::replace(&mut lane[sid], Lane::Ended(End::Done)) else { continue };
                    if cancel[sid].load(Ordering::Acquire) {
                        lane[sid] = Lane::Ended(End::Cancelled);
                        continue;
                    }
                    let pos = S::pos(sess);
                    let t0 = Instant::now();
                    match st.first(sid, sess, tok) {
                        Ok(act) => {
                            lane[sid] = Lane::Flying(pos);
                            flying += 1;
                            let h = Hand { sid, pos, tok, sess, act, t0, t1: Instant::now() };
                            if htx.send(h).is_err() {
                                flying -= 1;
                                lane[sid] = Lane::Ended(End::Failed("pair: the second part's thread is gone".into()));
                                fault.get_or_insert(Error("pair: the second part's thread ended".into()));
                            }
                        }
                        // nothing reached the second part: nothing to drain
                        Err(e) => lane[sid] = Lane::Ended(End::Failed(e.0)),
                    }
                    continue;
                }
            }
            if flying == 0 {
                break;
            }
            match brx.recv() {
                Ok(b) => {
                    flying -= 1;
                    if let Err(e) = land(b, &mut lane, &mut ready, &mut ticks, &mut abort) {
                        fault.get_or_insert(e);
                    }
                }
                // the second part's thread ended with passes in flight: it panicked
                Err(_) => {
                    fault.get_or_insert(Error("pair: the second part's thread ended with passes in flight".into()));
                    break;
                }
            }
        }
        drop(htx);
        let joined = second.join();
        if joined.is_err() {
            return Err(Error("pair: the second part's thread panicked".into()));
        }
        if let Some(e) = fault {
            return Err(e);
        }
        if let Some(why) = abort {
            return Err(Error(format!("pair: aborted: {why}")));
        }
        let ends = lane.into_iter().map(|l| match l {
            Lane::Ended(e) => e,
            _ => End::Failed("pair: left unfinished".into()),
        }).collect();
        Ok((ends, std::mem::take(&mut ticks)))
    })
}

/// The first part's streams for the second, in host memory, with what the second part's layers need of the pass
pub(crate) struct Act {
    x: Vec<f32>,
    eng: Vec<(usize, Vec<u64>, Arc<engram::Fetch>)>,
    /// the candidate blocks the mirrored source kept this pass (for the second part's buffer, written just before its layers)
    blocks: Option<Vec<u8>>,
    back_s: f64,
}

/// A pass's logits and its handoff's times: the streams read back on the first part, copied up on the second
pub struct PairOut {
    pub logits: Vec<f32>,
    pub back_s: f64,
    pub up_s: f64,
}

/// The engine's two stages (`forward_pass` cut at its `to_part`): the same calls in the same order on each part
struct Two<'e, 'g> {
    e: &'e Ds41<'g>,
    runs: [(usize, u64, u64); 2],
    /// a test hook: the second stage fails for (conversation, its nth pass)
    fail: Option<(usize, usize)>,
    passes: [std::sync::atomic::AtomicUsize; 2],
}

impl Stages for Two<'_, '_> {
    type Sess = Session;
    type Act = Act;
    type Out = PairOut;

    fn pos(s: &Session) -> usize {
        s.pos
    }

    fn first(&self, _sid: usize, s: &mut Session, tok: u32) -> Result<Act> {
        let e = self.e;
        let pos0 = s.pos;
        if pos0 + 1 > s.max_ctx {
            return Err(Error(format!("the context is {} tokens; 1 more does not fit", s.max_ctx)));
        }
        s.hist.truncate(pos0);
        s.hist.push(tok);
        let mut none = |_: &str, _: &DevBuf| Ok(());
        let eng = e.engram_start(&s.hist, pos0);
        let run = self.runs[0];
        let x = e.streams(run.0, &[tok], &mut none)?;
        let x = e.run_layers(&s.layers, run, x, pos0, &[tok], &eng, None, &mut none)?;
        // the mirrored source's blocks this pass queued (Ds41::pipelining on): the second part writes them before its layers
        let blocks = if e.mirror_src.is_some() { Some(e.cand_q.lock().unwrap().pop_front().ok_or("pair: the pass queued no candidate blocks")?) } else { None };
        let tb = Instant::now();
        let p0 = &e.parts[run.0];
        let (tk, spans) = p0.read_start(&[(&x, x.len / 4)])?.ok_or("pair: the streams do not fit the read-back ring")?;
        let v = p0.read_finish(tk, &spans)?.into_iter().next().unwrap_or_default();
        Ok(Act { x: v, eng, blocks, back_s: tb.elapsed().as_secs_f64() })
    }

    fn second(&self, sid: usize, s: &mut Session, tok: u32, a: Act) -> Result<PairOut> {
        let e = self.e;
        let k = self.passes[sid.min(1)].fetch_add(1, Ordering::Relaxed);
        if self.fail == Some((sid, k)) {
            return Err(Error(format!("pair: the injected failure of conversation {sid}'s pass {k}")));
        }
        let pos0 = s.pos;
        let mut none = |_: &str, _: &DevBuf| Ok(());
        let run = self.runs[1];
        let p1 = &e.parts[run.0];
        let tu = Instant::now();
        let x = DevBuf::new(&p1.ops.gpu, a.x.len() * 4)?;
        p1.upload(&x, &f32s(&a.x))?;
        let up_s = tu.elapsed().as_secs_f64();
        drop(a.x);
        if let Some(b) = &a.blocks {
            e.cand_in(b)?;
        }
        let x = e.run_layers(&s.layers, run, x, pos0, &[tok], &a.eng, s.mtp.as_mut(), &mut none)?;
        let logits = e.head(&x, 1, 1, &mut none)?.pop().unwrap_or_default();
        if let Some(ms) = s.mtp.as_mut() {
            e.mtp_push(ms, pos0, 1, false)?;
        }
        Ok(PairOut { logits, back_s: a.back_s, up_s })
    }

    fn advance(&self, s: &mut Session) {
        s.pos += 1;
        s.snapped = None;
    }
}

/// A conversation for `Ds41::decode_pair`: its session after its prompt, the token committed from the prompt's logits (not
/// fed yet), its sampler, and when it stops
pub struct PairJob<'s> {
    pub sess: &'s mut Session,
    pub next: u32,
    pub smp: &'s mut dyn Sampler,
    /// tokens to commit after `next` at most
    pub left: usize,
    /// tokens that end it (not committed)
    pub stop: Vec<u32>,
    /// cancelled after this many more commits (a test)
    pub cancel_after: Option<usize>,
}

/// A conversation's decode: the tokens committed (after the job's `next`), each one's commit time, how it ended
pub struct PairEnd {
    pub ids: Vec<u32>,
    pub at: Vec<Instant>,
    pub end: End,
    /// each pass's handoff: the streams read back on the first card, copied up on the second (seconds)
    pub xfer: Vec<(f64, f64)>,
}

impl Ds41<'_> {
    /// The token `step`'s plain path commits from `logits` (DRY's shaping against this turn's tokens, the sampler)
    pub fn pair_commit(&self, smp: &mut dyn Sampler, logits: &[f32], sess: &Session) -> u32 {
        commit(smp, &self.shaped(logits, &sess.hist[sess.gen_from.min(sess.pos)..sess.pos]), self.mtp && mtp_greedy())
    }

    /// Each card's free VRAM now (bytes; the driver's, u64::MAX when it does not say)
    pub fn free_vram(&self) -> Vec<u64> {
        self.parts.iter().map(|p| p.ops.gpu.memory().ok().and_then(|m| m.1).unwrap_or(u64::MAX)).collect()
    }

    /// The pilot: `jobs` decoded together, pipelined over the two parts (one token in flight each, greedy plain passes: no
    /// drafts, no margin gate). `min_free`: VRAM a card keeps (checked every 32 commits; under it the run aborts).
    /// `fail`: a test hook (conversation, pass) whose second stage fails. Returns each job's end and every pass's times.
    pub fn decode_pair(&self, jobs: Vec<PairJob<'_>>, min_free: u64, fail: Option<(usize, usize)>) -> Result<(Vec<PairEnd>, Vec<Tick>, Vec<u64>)> {
        let runs = self.runs();
        if self.parts.len() != 2 || runs.len() != 2 || runs[0].0 != 0 || runs[1].0 != 1 {
            return Err(Error("pair: two parts, the first one's layers first".into()));
        }
        if self.gate_set.is_some() || jobs.iter().any(|j| j.sess.mtp.is_some()) || jobs.len() > 2 {
            return Err(Error("pair: plain greedy passes of at most two conversations (no towers, no margin gate)".into()));
        }
        // each arena made ready once, here, before either owner runs (the passes after are decode's: no change)
        for p in &self.parts {
            p.arena_for(1)?;
        }
        let two = Two { e: self, runs: [runs[0], runs[1]], fail, passes: Default::default() };
        let n = jobs.len();
        let mut smps: Vec<&mut dyn Sampler> = Vec::new();
        let mut lanes = Vec::new();
        let mut meta = Vec::new();
        let mut out: Vec<PairEnd> = Vec::new();
        for j in jobs {
            smps.push(j.smp);
            meta.push((j.left, j.stop, j.cancel_after));
            out.push(PairEnd { ids: Vec::new(), at: Vec::new(), end: End::Done, xfer: Vec::new() });
            lanes.push((j.sess, j.next));
        }
        // a job with nothing left to commit never runs
        let skip: Vec<bool> = meta.iter().map(|m| m.0 == 0 || m.2 == Some(0)).collect();
        for (i, s) in skip.iter().enumerate() {
            if *s && meta[i].2 == Some(0) {
                out[i].end = End::Cancelled;
            }
        }
        let keep: Vec<usize> = (0..n).filter(|i| !skip[*i]).collect();
        let lanes: Vec<_> = lanes.into_iter().enumerate().filter(|(i, _)| !skip[*i]).map(|(_, l)| l).collect();
        let cancel: Vec<AtomicBool> = keep.iter().map(|_| AtomicBool::new(false)).collect();
        let mut min_seen = self.free_vram();
        let mut commits = 0usize;
        self.cand_q.lock().unwrap().clear();
        self.pipelining.store(true, Ordering::Relaxed);
        FUSE_LIVE.store(true, Ordering::Relaxed);
        // the sessions' histories for the sampler's DRY shaping are read through `shaped`: with DRY off (the exact card) it
        // is the logits themselves; with DRY on the pilot refuses (it would need the session inside the commit)
        let r = if self.dry.is_some() {
            Err(Error("pair: DRY is on (NS_DS41_DRY): not in the pilot".into()))
        } else {
            run(&two, lanes, &cancel, |li, o: PairOut| {
                let i = keep[li];
                let y = commit(&mut *smps[i], &o.logits, self.mtp && mtp_greedy());
                let (left, stop, cancel_after) = (&meta[i].0, &meta[i].1, &meta[i].2);
                out[i].xfer.push((o.back_s, o.up_s));
                commits += 1;
                if commits.is_multiple_of(32) {
                    let f = self.free_vram();
                    for (m, v) in min_seen.iter_mut().zip(&f) {
                        *m = (*m).min(*v);
                    }
                    if let Some((k, v)) = f.iter().enumerate().find(|(_, v)| **v < min_free) {
                        return Next::Abort(format!("card {k} has {:.2} GiB free, under {:.2}", *v as f64 / (1u64 << 30) as f64, min_free as f64 / (1u64 << 30) as f64));
                    }
                }
                if stop.contains(&y) {
                    return Next::Stop;
                }
                out[i].ids.push(y);
                out[i].at.push(Instant::now());
                if out[i].ids.len() >= *left {
                    Next::Stop
                } else if cancel_after.is_some_and(|c| out[i].ids.len() >= c) {
                    Next::Cancel
                } else {
                    Next::Go(y)
                }
            })
        };
        FUSE_LIVE.store(false, Ordering::Relaxed);
        self.pipelining.store(false, Ordering::Relaxed);
        self.cand_q.lock().unwrap().clear();
        let (ends, ticks) = r?;
        for (li, e) in ends.into_iter().enumerate() {
            out[keep[li]].end = e;
        }
        let ticks = ticks.into_iter().map(|mut t| {
            t.sid = keep[t.sid];
            t
        }).collect();
        Ok((out, ticks, min_seen))
    }
}

#[cfg(test)]
mod tests {
    //! The pipeline's bookkeeping on fake stages (no GPU): each fake session is its token history and a running hash, a pass
    //! appends its token and returns a hash of the history - a pass that saw another conversation's state, or a stale or
    //! out-of-order one, gives other numbers than the serial reference. Latches only, no sleeps.
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Condvar, Mutex};
    use std::thread::ThreadId;
    use std::time::Duration;

    #[derive(Default)]
    struct FakeSess {
        id: usize,
        hist: Vec<u32>,
        pos: usize,
        busy: AtomicUsize,
    }

    /// a one-shot latch with a deadline (a missing overlap fails the test instead of hanging it)
    #[derive(Default)]
    struct Latch {
        m: Mutex<bool>,
        c: Condvar,
    }
    impl Latch {
        fn open(&self) {
            *self.m.lock().unwrap() = true;
            self.c.notify_all();
        }
        fn wait(&self) -> bool {
            let g = self.m.lock().unwrap();
            let (g, _) = self.c.wait_timeout_while(g, Duration::from_secs(20), |o| !*o).unwrap();
            *g
        }
    }

    #[derive(Default)]
    struct Fake {
        first_threads: Mutex<HashSet<ThreadId>>,
        second_threads: Mutex<HashSet<ThreadId>>,
        /// (sid, pos) of every pass each stage ran, in order
        firsts: Mutex<Vec<(usize, usize)>>,
        seconds: Mutex<Vec<(usize, usize)>>,
        fail_second: Option<(usize, usize)>,
        fail_first: Option<(usize, usize)>,
        /// cancel flag set from inside conversation's pass (sid, pos) while it is in flight
        cancel_in_flight: Option<(usize, usize)>,
        cancel: Option<Arc<Vec<AtomicBool>>>,
        /// overlap: B's first stage (pos 0) waits until A's second (pos 0) has started, and A's second waits for B's first
        overlap: Option<(Latch, Latch)>,
        /// passes in the stages now (at most one per conversation, at most two in all)
        now: AtomicUsize,
        peak: AtomicUsize,
    }

    fn mix(h: &[u32]) -> u64 {
        h.iter().fold(0xcbf29ce484222325u64, |a, &t| (a ^ t as u64).wrapping_mul(0x100000001b3))
    }

    impl Fake {
        fn enter(&self, s: &FakeSess) {
            assert_eq!(s.busy.fetch_add(1, Ordering::SeqCst), 0, "conversation {} has two passes in flight", s.id);
            let k = self.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(k, Ordering::SeqCst);
        }
        fn leave(&self, s: &FakeSess) {
            s.busy.fetch_sub(1, Ordering::SeqCst);
            self.now.fetch_sub(1, Ordering::SeqCst);
        }
    }

    impl Stages for Fake {
        type Sess = FakeSess;
        type Act = (usize, Vec<u32>);
        type Out = (usize, u64);
        fn pos(s: &FakeSess) -> usize {
            s.pos
        }
        fn first(&self, sid: usize, s: &mut FakeSess, tok: u32) -> Result<Self::Act> {
            self.first_threads.lock().unwrap().insert(std::thread::current().id());
            self.firsts.lock().unwrap().push((sid, s.pos));
            assert_eq!(s.id, sid, "a pass ran on another conversation's session");
            self.enter(s);
            if let Some((la, lb)) = &self.overlap {
                if sid == 1 && s.pos == 0 {
                    // B's first part runs while A's second runs
                    assert!(la.wait(), "the first part never ran B while the second ran A");
                    lb.open();
                }
            }
            let r = if self.fail_first == Some((sid, s.pos)) {
                Err(Error("injected (first)".into()))
            } else {
                s.hist.truncate(s.pos);
                s.hist.push(tok);
                Ok((sid, s.hist.clone()))
            };
            self.leave(s);
            r
        }
        fn second(&self, sid: usize, s: &mut FakeSess, _tok: u32, a: Self::Act) -> Result<Self::Out> {
            self.second_threads.lock().unwrap().insert(std::thread::current().id());
            self.seconds.lock().unwrap().push((sid, s.pos));
            self.enter(s);
            assert_eq!(a.0, sid, "a hand crossed conversations");
            assert_eq!(a.1, s.hist, "the hand's state is not the session's");
            if let Some((la, lb)) = &self.overlap {
                if sid == 0 && s.pos == 0 {
                    la.open();
                    assert!(lb.wait(), "A's second part never saw B's first part run");
                }
            }
            if self.cancel_in_flight == Some((sid, s.pos)) {
                self.cancel.as_ref().unwrap()[sid].store(true, Ordering::Release);
            }
            let r = if self.fail_second == Some((sid, s.pos)) { Err(Error("injected (second)".into())) } else { Ok((sid, mix(&s.hist))) };
            self.leave(s);
            r
        }
        fn advance(&self, s: &mut FakeSess) {
            s.pos += 1;
        }
    }

    /// the token a conversation commits after a pass: from the pass's number (a deterministic "argmax")
    fn pick(h: u64) -> u32 {
        (h % 50_000) as u32
    }

    /// conversation `id` alone: its tokens after `first`, `n` of them
    fn serial(first: u32, n: usize) -> Vec<u32> {
        let mut hist = Vec::new();
        let (mut tok, mut out) = (first, Vec::new());
        for _ in 0..n {
            hist.push(tok);
            let y = pick(mix(&hist));
            out.push(y);
            tok = y;
        }
        out
    }

    fn sessions(n: usize) -> Vec<FakeSess> {
        (0..n).map(|id| FakeSess { id, ..Default::default() }).collect()
    }

    /// runs `fake` over two conversations of `lens` tokens: (each one's tokens, ends)
    fn drive(fake: &Fake, lens: [usize; 2], firsts: [u32; 2], cancel: &[AtomicBool], stop_at: Option<(usize, usize)>) -> (Vec<Vec<u32>>, Vec<End>, Result<()>) {
        let mut ss = sessions(2);
        let mut out = vec![Vec::new(), Vec::new()];
        let lanes: Vec<(&mut FakeSess, u32)> = ss.iter_mut().zip(firsts).collect();
        let r = run(fake, lanes, cancel, |sid, (osid, h): (usize, u64)| {
            assert_eq!(sid, osid, "a pass's result came back to another conversation");
            let y = pick(h);
            if stop_at == Some((sid, out[sid].len())) {
                return Next::Stop;
            }
            out[sid].push(y);
            if out[sid].len() >= lens[sid] { Next::Stop } else { Next::Go(y) }
        });
        match r {
            Ok((ends, _)) => (out, ends, Ok(())),
            Err(e) => (out, Vec::new(), Err(e)),
        }
    }

    fn flags(n: usize) -> Vec<AtomicBool> {
        (0..n).map(|_| AtomicBool::new(false)).collect()
    }

    #[test]
    fn two_conversations_get_their_serial_tokens_and_each_part_has_one_owner() {
        let fake = Fake::default();
        let (out, ends, r) = drive(&fake, [40, 25], [7, 9], &flags(2), None);
        r.unwrap();
        assert_eq!(out[0], serial(7, 40));
        assert_eq!(out[1], serial(9, 25));
        assert_eq!(ends, vec![End::Done, End::Done]);
        assert_eq!(fake.first_threads.lock().unwrap().len(), 1, "the first part had more than one owner");
        assert_eq!(fake.second_threads.lock().unwrap().len(), 1, "the second part had more than one owner");
        assert!(fake.first_threads.lock().unwrap().is_disjoint(&fake.second_threads.lock().unwrap()), "one thread ran both parts");
        assert!(fake.peak.load(Ordering::SeqCst) <= 2);
        // each conversation's passes in position order on each part, one at a time
        for (part, v) in [("first", fake.firsts.lock().unwrap().clone()), ("second", fake.seconds.lock().unwrap().clone())] {
            for sid in 0..2 {
                let ps: Vec<usize> = v.iter().filter(|x| x.0 == sid).map(|x| x.1).collect();
                assert_eq!(ps, (0..ps.len()).collect::<Vec<_>>(), "{part}: conversation {sid}'s positions out of order");
            }
        }
        // the first part alternates while both run
        let f = fake.firsts.lock().unwrap().clone();
        let both = f.iter().take_while(|x| x.1 < 24).count();
        assert!(f[..both].windows(2).all(|w| w[0].0 != w[1].0), "the first part did not alternate: {:?}", &f[..both.min(12)]);
    }

    #[test]
    fn the_first_part_runs_one_conversation_while_the_second_runs_the_other() {
        let fake = Fake { overlap: Some((Latch::default(), Latch::default())), ..Default::default() };
        let (out, _, r) = drive(&fake, [6, 6], [1, 2], &flags(2), None);
        r.unwrap();
        assert_eq!(out[0], serial(1, 6));
        assert_eq!(out[1], serial(2, 6));
        assert_eq!(fake.peak.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_failed_second_stage_discards_that_conversation_and_the_other_finishes() {
        let fake = Fake { fail_second: Some((0, 3)), ..Default::default() };
        let (out, ends, r) = drive(&fake, [20, 20], [3, 4], &flags(2), None);
        r.unwrap();
        assert!(matches!(&ends[0], End::Failed(m) if m.contains("injected")), "{ends:?}");
        assert_eq!(ends[1], End::Done);
        assert_eq!(out[0], serial(3, 3), "the failed pass's token was committed");
        assert_eq!(out[1], serial(4, 20));
        // nothing of conversation 0 ran after its failed pass
        assert!(fake.firsts.lock().unwrap().iter().all(|x| x.0 != 0 || x.1 <= 3));
        assert!(fake.seconds.lock().unwrap().iter().all(|x| x.0 != 0 || x.1 <= 3));
    }

    #[test]
    fn a_failed_first_stage_never_reaches_the_second_part() {
        let fake = Fake { fail_first: Some((1, 5)), ..Default::default() };
        let (out, ends, r) = drive(&fake, [12, 12], [3, 4], &flags(2), None);
        r.unwrap();
        assert!(matches!(&ends[1], End::Failed(_)));
        assert_eq!(out[1], serial(4, 5));
        assert_eq!(out[0], serial(3, 12));
        assert!(fake.seconds.lock().unwrap().iter().all(|x| x.0 != 1 || x.1 < 5));
    }

    #[test]
    fn a_cancel_while_in_flight_drains_the_pass_then_discards_it() {
        let cancel = Arc::new(flags(2));
        let fake = Fake { cancel_in_flight: Some((1, 4)), cancel: Some(cancel.clone()), ..Default::default() };
        let (out, ends, r) = drive(&fake, [15, 15], [5, 6], &cancel, None);
        r.unwrap();
        assert_eq!(ends, vec![End::Done, End::Cancelled]);
        // the pass in flight (position 4) ran to its end, its token was not committed, nothing ran after it
        assert_eq!(out[1], serial(6, 4));
        assert_eq!(fake.seconds.lock().unwrap().iter().filter(|x| x.0 == 1).map(|x| x.1).max(), Some(4));
        assert!(fake.firsts.lock().unwrap().iter().all(|x| x.0 != 1 || x.1 <= 4));
        assert_eq!(out[0], serial(5, 15));
    }

    #[test]
    fn an_early_stop_lets_the_other_run_alone_to_its_end() {
        let fake = Fake::default();
        let (out, ends, r) = drive(&fake, [30, 30], [8, 9], &flags(2), Some((0, 2)));
        r.unwrap();
        assert_eq!(ends, vec![End::Done, End::Done]);
        assert_eq!(out[0], serial(8, 2));
        assert_eq!(out[1], serial(9, 30));
    }

    #[test]
    fn an_abort_drains_every_pass_and_fails_the_run() {
        let fake = Fake::default();
        let mut ss = sessions(2);
        let mut n = 0;
        let lanes: Vec<(&mut FakeSess, u32)> = ss.iter_mut().zip([1u32, 2]).collect();
        let r = run(&fake, lanes, &flags(2), |_, (_, h): (usize, u64)| {
            n += 1;
            if n == 7 { Next::Abort("guard".into()) } else { Next::Go(pick(h)) }
        });
        assert!(matches!(r, Err(ref e) if e.0.contains("guard")), "{:?}", r.err());
        assert_eq!(fake.now.load(Ordering::SeqCst), 0, "a pass was left in flight");
        assert!(ss.iter().all(|s| s.busy.load(Ordering::SeqCst) == 0));
    }

    #[test]
    fn a_hand_whose_session_moved_is_refused() {
        // a stage that advances the position itself (a bookkeeping bug): the second part sees the hand's tag disagree
        struct Bad(Fake);
        impl Stages for Bad {
            type Sess = FakeSess;
            type Act = (usize, Vec<u32>);
            type Out = (usize, u64);
            fn pos(s: &FakeSess) -> usize {
                s.pos
            }
            fn first(&self, sid: usize, s: &mut FakeSess, tok: u32) -> Result<Self::Act> {
                let a = self.0.first(sid, s, tok);
                s.pos += 1;
                a
            }
            fn second(&self, sid: usize, s: &mut FakeSess, tok: u32, a: Self::Act) -> Result<Self::Out> {
                self.0.second(sid, s, tok, a)
            }
            fn advance(&self, s: &mut FakeSess) {
                s.pos += 1;
            }
        }
        let bad = Bad(Fake::default());
        let mut ss = sessions(1);
        let lanes: Vec<(&mut FakeSess, u32)> = ss.iter_mut().map(|s| (s, 1u32)).collect();
        let (ends, _) = run(&bad, lanes, &flags(1), |_, (_, h): (usize, u64)| Next::Go(pick(h))).unwrap();
        assert!(matches!(&ends[0], End::Failed(m) if m.contains("tagged")), "{ends:?}");
    }
}
