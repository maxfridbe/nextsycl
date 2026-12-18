//! The server's pair rounds (`Server::step_pair`, speed round 9) on a CPU engine: each request's tokens are the ones it gets
//! alone, whatever it was decoded beside - two at once, one arriving mid-generation, a cancel, a failed pass, a request the
//! pair path does not take (LogProbChain), the option off, a third waiting - and a later turn still mounts its prefix
//! (directive 1). The fake engine's tokens hash a session's whole history, so a pass that saw another request's state, a
//! stale one, or a session a dropped pass left dirty gives other tokens than the reference. Bounded admission (speed round
//! 10, `Admit`): a prompt read beside a decode with stops between its layers (`every`, the decoders stepping at each) or in
//! pieces (`chunk`, the decoders stepping between them).

use super::*;
use nextsycl_llm::{Checkpoint, CheckpointState, DecoderState, GpuInfo, PairEnd, PairFlow, PairLane, Sampler, SessionState, Tap};
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

const VOCAB: usize = 257;
/// a pass's time (the requests must overlap: a CPU pass alone takes microseconds)
const PASS: Duration = Duration::from_micros(400);
const EOT: u32 = 256;

fn mix(h: &[u32]) -> u64 {
    h.iter().fold(0xcbf29ce484222325u64, |a, &t| (a ^ t as u64).wrapping_mul(0x100000001b3))
}

/// the next token's logits after `hist`: a hash of all of it (the end-of-turn token never likely)
fn logits_of(hist: &[u32]) -> Vec<f32> {
    let h = mix(hist);
    let mut l: Vec<f32> = (0..VOCAB as u64).map(|t| ((h ^ t.wrapping_mul(0x9E3779B97F4A7C15)).wrapping_mul(0xBF58476D1CE4E5B9) >> 40) as f32).collect();
    l[EOT as usize] = -1e30;
    l
}

fn argmax(l: &[f32]) -> u32 {
    sample(l, 0.0, 1.0, &mut Rng(1))
}

/// a prompt's greedy tokens alone: `n` of them
fn reference(ids: &[u32], n: usize) -> Vec<u32> {
    let mut h = ids.to_vec();
    let mut out = Vec::new();
    let mut l = logits_of(&h);
    for _ in 0..n {
        let y = argmax(&l);
        out.push(y);
        h.push(y);
        l = logits_of(&h);
    }
    out
}

struct FakeSess {
    hist: Vec<u32>,
    max: usize,
}
impl SessionState for FakeSess {
    fn pos(&self) -> usize {
        self.hist.len()
    }
    fn max_ctx(&self) -> usize {
        self.max
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

struct FakeDec {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
}
impl DecoderState for FakeDec {
    fn drafts(&self) -> (u64, u64) {
        (0, 0)
    }
    fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

struct FakeCk(Vec<u32>);
impl CheckpointState for FakeCk {
    fn pos(&self) -> usize {
        self.0.len()
    }
    fn bytes(&self) -> usize {
        self.0.len() * 4
    }
    fn write_to(&self, _w: &mut dyn std::io::Write) -> std::io::Result<()> {
        Ok(())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// passes by path
#[derive(Default)]
struct Stats {
    pair_passes: AtomicUsize,
    batch_rows: AtomicUsize,
    alone_steps: AtomicUsize,
    rounds: AtomicUsize,
    /// the engine's calls in order: `r` a prompt read (`feed_until`, its tokens), `s` a step alone, `p` a pair pass, `b` a
    /// batch pass
    calls: Mutex<Vec<(char, usize)>>,
}

impl Stats {
    fn call(&self, c: char, n: usize) {
        self.calls.lock().unwrap().push((c, n));
    }
}

#[derive(Default)]
struct Fake {
    pairs: bool,
    /// the pair rounds' passes (from 0) that fail, as a GPU error would
    fail_at: Option<usize>,
    /// the prompt reads (`feed_until`, from 0) that fail
    fail_read_at: Option<usize>,
    /// `feed_beside` stops a prompt's passes between its layers (8 of them a pass)
    yields: bool,
    /// the steps alone (from 0) that fail, as a GPU error would
    fail_step_at: Option<usize>,
    st: Arc<Stats>,
}

fn fs(s: &Session) -> &FakeSess {
    s.get().unwrap()
}
fn fsm(s: &mut Session) -> &mut FakeSess {
    s.get_mut().unwrap()
}

impl Engine for Fake {
    fn arch(&self) -> &'static str {
        "fake"
    }
    fn load_seconds(&self) -> f64 {
        0.0
    }
    fn has_draft(&self) -> bool {
        false
    }
    fn prefill_chunk(&self) -> usize {
        // the tests' prompts read at once beside a decode (a prompt over a chunk waits for its share of the time)
        1024
    }
    fn max_verify(&self) -> usize {
        1
    }
    fn cache_fingerprint(&self) -> String {
        "fake".into()
    }
    fn session(&self, max_ctx: usize) -> nextsycl_core::Result<Session> {
        Ok(Session::new(FakeSess { hist: Vec::new(), max: max_ctx }))
    }
    fn reset_session(&self, s: &mut Session) -> nextsycl_core::Result<()> {
        fsm(s).hist.clear();
        Ok(())
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> nextsycl_core::Result<()> {
        fsm(dst).hist = fs(src).hist.clone();
        Ok(())
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], _tap: Tap) -> nextsycl_core::Result<Vec<f32>> {
        let h = &mut fsm(s).hist;
        h.extend_from_slice(tokens);
        Ok(logits_of(h))
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], _stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> nextsycl_core::Result<(usize, Vec<f32>)> {
        let k = self.st.calls.lock().unwrap().iter().filter(|c| c.0 == 'r').count();
        self.st.call('r', tokens.len());
        if self.fail_read_at == Some(k) {
            return Err(nextsycl_core::Error("injected read failure".into()));
        }
        // a prompt pass takes a while too (the decoders' steps between pieces must be seen to interleave)
        std::thread::sleep(PASS);
        Ok((tokens.len(), self.feed(s, tokens, tap)?))
    }
    fn yields(&self) -> bool {
        self.yields
    }
    /// a pass of 8 layers, `due` asked between two of them; the session's history grows only at the end (a step at a stop
    /// that saw this session would see its old state, and the placeholder the server lends meanwhile is no `FakeSess`)
    fn feed_beside(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), due: &dyn Fn() -> bool,
                   between: &mut dyn FnMut() -> nextsycl_core::Result<()>, tap: Tap) -> nextsycl_core::Result<(usize, Vec<f32>)> {
        if !self.yields {
            return self.feed_until(s, tokens, stop, tap);
        }
        self.st.call('r', tokens.len());
        for layer in 0..8 {
            if layer > 0 && due() {
                self.st.call('y', 0);
                between()?;
            }
            std::thread::sleep(PASS / 4);
        }
        Ok((tokens.len(), self.feed(s, tokens, tap)?))
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> nextsycl_core::Result<Vec<f32>> {
        self.feed(s, tokens, tap)
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], _n_out: usize, tap: Tap) -> nextsycl_core::Result<Vec<Vec<f32>>> {
        Ok(vec![self.feed(s, tokens, tap)?])
    }
    fn rollback(&self, _s: &mut Session, _keep: usize) -> nextsycl_core::Result<()> {
        Ok(())
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], _tap: Tap) -> nextsycl_core::Result<Vec<Vec<f32>>> {
        self.st.batch_rows.fetch_add(tokens.len(), Ordering::Relaxed);
        self.st.call('b', tokens.len());
        std::thread::sleep(PASS);
        Ok(sessions.iter_mut().zip(tokens).map(|(s, t)| {
            let h = &mut fsm(s).hist;
            h.push(*t);
            logits_of(h)
        }).collect())
    }
    fn decoder(&self, logits: Vec<f32>, _draft: bool) -> Decoder {
        Decoder::new(FakeDec { logits: Some(logits), next: None })
    }
    fn decoder_after(&self, next: u32, _draft: bool) -> Decoder {
        Decoder::new(FakeDec { logits: None, next: Some(next) })
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, _tap: Tap) -> nextsycl_core::Result<Vec<u32>> {
        let k = self.st.alone_steps.fetch_add(1, Ordering::Relaxed);
        self.st.call('s', 1);
        if self.fail_step_at == Some(k) {
            return Err(nextsycl_core::Error("injected step failure".into()));
        }
        std::thread::sleep(PASS);
        let d = d.get_mut::<FakeDec>().unwrap();
        let l = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => l,
            (None, Some(x)) => {
                let h = &mut fsm(s).hist;
                h.push(x);
                logits_of(h)
            }
            (None, None) => return Err(nextsycl_core::Error("nothing to step".into())),
        };
        let y = smp.sample(&l);
        d.next = Some(y);
        Ok(vec![y])
    }
    fn save(&self, s: &Session) -> nextsycl_core::Result<Checkpoint> {
        Ok(Checkpoint::new(FakeCk(fs(s).hist.clone())))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> nextsycl_core::Result<()> {
        fsm(s).hist = ck.get::<FakeCk>().unwrap().0.clone();
        Ok(())
    }
    fn read_checkpoint(&self, _r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Err(std::io::Error::other("no disk tier here"))
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        Vec::new()
    }
    fn pairs(&self) -> bool {
        self.pairs
    }
    /// the contract's round, serially: the lanes alternate a pass each, `pause` asked before each; a cancel seen after a pass
    /// ran drops it with its token already in the session (as a pass in flight on the cards leaves its caches written)
    fn step_pair(&self, mut lanes: Vec<PairLane<'_>>, pause: &dyn Fn() -> bool, on: &mut dyn FnMut(usize, &[f32]) -> PairFlow) -> nextsycl_core::Result<Vec<PairEnd>> {
        self.st.rounds.fetch_add(1, Ordering::Relaxed);
        let n = lanes.len();
        let mut ends: Vec<Option<PairEnd>> = vec![None; n];
        'round: loop {
            for li in 0..n {
                if ends.iter().any(Option::is_some) || pause() {
                    break 'round;
                }
                let l = &mut lanes[li];
                if l.cancel.load(Ordering::Relaxed) {
                    ends[li] = Some(PairEnd::Cancelled);
                    continue;
                }
                let k = self.st.pair_passes.fetch_add(1, Ordering::Relaxed);
                self.st.call('p', 1);
                std::thread::sleep(PASS / 2);
                let h = &mut fsm(l.sess).hist;
                h.push(l.next);
                if self.fail_at == Some(k) {
                    ends[li] = Some(PairEnd::Failed("injected".into()));
                    continue;
                }
                if l.cancel.load(Ordering::Relaxed) {
                    ends[li] = Some(PairEnd::Cancelled);
                    continue;
                }
                let lg = logits_of(h);
                match on(li, &lg) {
                    PairFlow::Go(y) => l.next = y,
                    PairFlow::Stop => ends[li] = Some(PairEnd::Done),
                }
            }
        }
        Ok(ends.into_iter().zip(&lanes).map(|(e, l)| e.unwrap_or(PairEnd::Paused(l.next))).collect())
    }
}

fn byte_tokenizer() -> Tokenizer {
    let alpha = {
        let mut out = Vec::new();
        let mut n = 0u32;
        for b in 0..256u32 {
            let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
            out.push(if printable { char::from_u32(b).unwrap() } else {
                n += 1;
                char::from_u32(255 + n).unwrap()
            });
        }
        out
    };
    let vocab: serde_json::Map<String, Value> = alpha.iter().enumerate().map(|(i, c)| (c.to_string(), json!(i))).collect();
    let j = json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": [{"id": EOT, "content": "<|im_end|>"}],
                   "pre_tokenizer": {"type": "ByteLevel"}});
    Tokenizer::from_hf_json_text(&j.to_string()).unwrap()
}

fn chat(m: &[Message], _e: Effort, _t: &[String]) -> String {
    m.iter().map(|m| format!("{}: {}\n", m.role, m.content)).collect::<String>() + "assistant:"
}

fn server(fake: Fake, parallel: usize) -> (Arc<Server>, Arc<Stats>) {
    server_with(fake, parallel, None)
}

/// a server with bounded admission set (`None`: off, whatever the environment says)
fn server_with(fake: Fake, parallel: usize, admit: Option<Admit>) -> (Arc<Server>, Arc<Stats>) {
    let st = fake.st.clone();
    let mut srv = Server::new(Box::new(fake), byte_tokenizer(), chat, "fake".into(), vec![4096; parallel], Effort::Low, PromptCache::new(64 << 20),
                              Vec::new(), 10, None).unwrap();
    srv.admit = admit;
    let srv = Arc::new(srv);
    let me = srv.clone();
    std::thread::spawn(move || me.engine());
    (srv, st)
}

/// a request: (its events, its cancel)
struct Req {
    /// (behind a lock: a test's threads each read their own)
    rx: Mutex<mpsc::Receiver<Ev>>,
    cancel: Arc<AtomicBool>,
    ids: Vec<u32>,
}

fn submit(srv: &Server, ids: Vec<u32>, max: usize, chain: bool) -> Req {
    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let id = srv.next_id.fetch_add(1, Ordering::Relaxed);
    srv.inflight.fetch_add(1, Ordering::SeqCst);
    srv.queue.lock().unwrap().push_back(Job { id, ids: ids.clone(), max, temp: 0.0, top_p: 1.0, logprobs: chain.then_some(2), chain, seed: 1, tx,
                                              cancel: cancel.clone(), think: None });
    srv.wake.notify_one();
    Req { rx: Mutex::new(rx), cancel, ids }
}

/// what a request got: (where its prompt was read from, its tokens, its end or failure)
struct Got {
    from: usize,
    source: &'static str,
    toks: Vec<u32>,
    end: Result<&'static str, String>,
}

/// its events until its end; `each(n)` after the nth token
fn collect(r: &Req, mut each: impl FnMut(usize)) -> Got {
    let mut g = Got { from: 0, source: "", toks: Vec::new(), end: Err("no end".into()) };
    let rx = r.rx.lock().unwrap();
    loop {
        match rx.recv_timeout(Duration::from_secs(30)).expect("a request's event never came") {
            Ev::Read { from, source, .. } => (g.from, g.source) = (from, source),
            Ev::Tok(y, _) => {
                g.toks.push(y);
                each(g.toks.len());
            }
            Ev::End { finish, .. } => {
                g.end = Ok(finish);
                return g;
            }
            Ev::Fail(e) => {
                g.end = Err(e);
                return g;
            }
        }
    }
}

fn prompt(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (seed.wrapping_mul(31).wrapping_add(i * 7)) % 200 + 32).collect()
}

fn idle(srv: &Server) {
    for _ in 0..3000 {
        if srv.inflight.load(Ordering::SeqCst) == 0 {
            return;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    panic!("the server never went idle");
}

#[test]
fn two_requests_decode_as_a_pair_and_each_gets_its_own_tokens() {
    let (srv, f) = server(Fake { pairs: true, ..Default::default() }, 2);
    let (a, b) = (submit(&srv, prompt(1, 90), 120, false), submit(&srv, prompt(2, 70), 80, false));
    let (ga, gb) = std::thread::scope(|s| {
        let ha = s.spawn(|| collect(&a, |_| {}));
        let hb = s.spawn(|| collect(&b, |_| {}));
        (ha.join().unwrap(), hb.join().unwrap())
    });
    assert_eq!(ga.toks, reference(&a.ids, 120));
    assert_eq!(gb.toks, reference(&b.ids, 80));
    assert_eq!((ga.end, gb.end), (Ok("length"), Ok("length")));
    assert!(f.pair_passes.load(Ordering::Relaxed) >= 100, "they were not paired: {} pair passes", f.pair_passes.load(Ordering::Relaxed));
    assert_eq!(f.batch_rows.load(Ordering::Relaxed), 0, "a batch pass ran beside the pair");
    assert!(srv.pair_rounds.load(Ordering::Relaxed) >= 1);
    idle(&srv);
}

#[test]
fn a_request_arriving_mid_generation_joins_and_both_stay_exact() {
    let (srv, f) = server(Fake { pairs: true, ..Default::default() }, 2);
    let a = submit(&srv, prompt(3, 100), 200, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 30 {
            b = Some(submit(&srv, prompt(4, 150), 60, false));
        }
    });
    let b = b.unwrap();
    let gb = collect(&b, |_| {});
    assert_eq!(ga.toks, reference(&a.ids, 200));
    assert_eq!(gb.toks, reference(&b.ids, 60));
    assert!(f.alone_steps.load(Ordering::Relaxed) >= 29, "A did not start alone");
    assert!(f.pair_passes.load(Ordering::Relaxed) >= 60, "B never joined A in a pair");
    idle(&srv);
}

#[test]
fn a_cancelled_request_leaves_its_session_dirty_and_the_other_finishes_exact() {
    let (srv, _f) = server(Fake { pairs: true, ..Default::default() }, 2);
    let (a, b) = (submit(&srv, prompt(5, 80), 150, false), submit(&srv, prompt(6, 80), 150, false));
    let (ga, gb) = std::thread::scope(|s| {
        let ha = s.spawn(|| collect(&a, |_| {}));
        let hb = s.spawn(|| collect(&b, |n| {
            if n == 20 {
                b.cancel.store(true, Ordering::Relaxed);
            }
        }));
        (ha.join().unwrap(), hb.join().unwrap())
    });
    assert_eq!(ga.toks, reference(&a.ids, 150));
    assert_eq!(gb.end, Ok("client gone"));
    assert!(gb.toks.len() >= 20 && gb.toks.len() < 150);
    assert_eq!(gb.toks, reference(&b.ids, gb.toks.len()), "a cancelled request's tokens before its cancel");
    idle(&srv);
    // the next turn of the cancelled conversation: its prefix may not be taken from the session the dropped pass wrote
    let mut ids = b.ids.clone();
    ids.extend_from_slice(&gb.toks);
    ids.extend(prompt(7, 20));
    let c = submit(&srv, ids, 40, false);
    let gc = collect(&c, |_| {});
    assert_eq!(gc.toks, reference(&c.ids, 40), "a dirty session's state leaked into the next request");
    idle(&srv);
}

#[test]
fn a_failed_pass_fails_only_its_request() {
    let (srv, _f) = server(Fake { pairs: true, fail_at: Some(41), ..Default::default() }, 2);
    let (a, b) = (submit(&srv, prompt(8, 60), 100, false), submit(&srv, prompt(9, 60), 100, false));
    let (ga, gb) = std::thread::scope(|s| {
        let ha = s.spawn(|| collect(&a, |_| {}));
        let hb = s.spawn(|| collect(&b, |_| {}));
        (ha.join().unwrap(), hb.join().unwrap())
    });
    let (ok, bad, okr) = if ga.end.is_ok() { (ga, gb, &a) } else { (gb, ga, &b) };
    assert_eq!(ok.end, Ok("length"));
    assert_eq!(ok.toks, reference(&okr.ids, 100));
    assert!(matches!(&bad.end, Err(e) if e.contains("injected")), "{:?}", bad.end);
    idle(&srv);
}

#[test]
fn a_logprob_chain_request_is_not_paired() {
    let (srv, f) = server(Fake { pairs: true, ..Default::default() }, 2);
    let (a, b) = (submit(&srv, prompt(10, 70), 50, false), submit(&srv, prompt(11, 70), 50, true));
    let (ga, gb) = std::thread::scope(|s| {
        let ha = s.spawn(|| collect(&a, |_| {}));
        let hb = s.spawn(|| collect(&b, |_| {}));
        (ha.join().unwrap(), hb.join().unwrap())
    });
    assert_eq!(ga.toks, reference(&a.ids, 50));
    assert_eq!(gb.toks, reference(&b.ids, 50));
    assert_eq!(f.pair_passes.load(Ordering::Relaxed), 0, "a chain request was paired");
    idle(&srv);
}

#[test]
fn with_the_option_off_two_requests_batch_as_before() {
    let (srv, f) = server(Fake { pairs: false, ..Default::default() }, 2);
    let (a, b) = (submit(&srv, prompt(12, 70), 60, false), submit(&srv, prompt(13, 70), 60, false));
    let (ga, gb) = std::thread::scope(|s| {
        let ha = s.spawn(|| collect(&a, |_| {}));
        let hb = s.spawn(|| collect(&b, |_| {}));
        (ha.join().unwrap(), hb.join().unwrap())
    });
    assert_eq!(ga.toks, reference(&a.ids, 60));
    assert_eq!(gb.toks, reference(&b.ids, 60));
    assert_eq!(f.pair_passes.load(Ordering::Relaxed), 0);
    assert!(f.batch_rows.load(Ordering::Relaxed) > 0, "no batch pass");
    assert_eq!(f.rounds.load(Ordering::Relaxed), 0);
    idle(&srv);
}

#[test]
fn a_third_request_waits_and_each_is_exact() {
    let (srv, f) = server(Fake { pairs: true, ..Default::default() }, 2);
    let rs = [submit(&srv, prompt(14, 70), 90, false), submit(&srv, prompt(15, 75), 40, false), submit(&srv, prompt(16, 80), 70, false)];
    let gs: Vec<Got> = std::thread::scope(|s| {
        let hs: Vec<_> = rs.iter().map(|r| s.spawn(|| collect(r, |_| {}))).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (r, (g, n)) in rs.iter().zip(gs.iter().zip([90, 40, 70])) {
        assert_eq!(g.toks, reference(&r.ids, n));
    }
    assert!(f.rounds.load(Ordering::Relaxed) >= 2, "the third never paired with the one left");
    idle(&srv);
}

#[test]
fn a_paired_conversations_next_turn_mounts_its_prefix() {
    let (srv, f) = server(Fake { pairs: true, ..Default::default() }, 2);
    let (a, b) = (submit(&srv, prompt(17, 100), 64, false), submit(&srv, prompt(18, 100), 64, false));
    let (ga, gb) = std::thread::scope(|s| {
        let ha = s.spawn(|| collect(&a, |_| {}));
        let hb = s.spawn(|| collect(&b, |_| {}));
        (ha.join().unwrap(), hb.join().unwrap())
    });
    assert!(f.pair_passes.load(Ordering::Relaxed) > 0);
    idle(&srv);
    // each conversation's next turn: its prompt, its answer, a new message
    for (r, g, k) in [(&a, &ga, 19), (&b, &gb, 20)] {
        let mut ids = r.ids.clone();
        ids.extend_from_slice(&g.toks);
        ids.extend(prompt(k, 30));
        let n = submit(&srv, ids, 32, false);
        let gn = collect(&n, |_| {});
        assert_eq!(gn.toks, reference(&n.ids, 32));
        assert!(gn.from >= r.ids.len(), "turn 2 read its prompt again from {} ({})", gn.from, gn.source);
        idle(&srv);
    }
}

#[test]
fn the_status_answer_is_the_declared_server_status_with_pairs_on_and_off() {
    for on in [true, false] {
        let (srv, _f) = server(Fake { pairs: on, ..Default::default() }, 2);
        let (a, b) = (submit(&srv, prompt(30, 40), 30, false), submit(&srv, prompt(31, 40), 30, false));
        std::thread::scope(|s| {
            s.spawn(|| collect(&a, |_| {}));
            s.spawn(|| collect(&b, |_| {}));
        });
        idle(&srv);
        let v = srv.status_json();
        if let Err(m) = rpcgen::conforms::<super::routes::ServerStatus>(&v) {
            panic!("pairs {on}: the status is not a ServerStatus at `{}`", m.at);
        }
        assert_eq!(v["pairs"]["on"], json!(on));
        assert_eq!(v["pairs"]["rounds"].as_i64().unwrap() > 0, on, "pair rounds with pairs {on}");
    }
}

/// the prompt reads after the first `skip` and the decode passes (steps alone, pair passes, batch rows) between each two
fn pieces_after(st: &Stats, skip: usize) -> (Vec<usize>, Vec<usize>) {
    let calls = st.calls.lock().unwrap();
    let (mut reads, mut between, mut seen, mut n) = (Vec::new(), Vec::new(), 0, 0);
    for &(c, k) in calls.iter() {
        if c == 'y' {
            continue;
        }
        if c == 'r' {
            seen += 1;
            if seen > skip {
                if !reads.is_empty() {
                    between.push(n);
                }
                reads.push(k);
            }
            n = 0;
        } else {
            n += 1;
        }
    }
    (reads, between)
}

#[test]
fn a_prompt_beside_a_decode_is_read_in_bounded_pieces_and_both_stay_exact() {
    for steps in [1, 3] {
        let (srv, f) = server_with(Fake { pairs: true, ..Default::default() }, 2, Some(Admit { chunk: Some(32), every: None, steps }));
        let a = submit(&srv, prompt(40, 100), 200, false);
        let mut b: Option<Req> = None;
        let ga = collect(&a, |n| {
            if n == 30 {
                b = Some(submit(&srv, prompt(41, 150), 60, false));
            }
        });
        let b = b.unwrap();
        let gb = collect(&b, |_| {});
        assert_eq!(ga.toks, reference(&a.ids, 200), "the running request (steps {steps})");
        assert_eq!(gb.toks, reference(&b.ids, 60), "the newcomer read in pieces (steps {steps})");
        // A's prompt alone at once; B's in pieces of 32 at most, A stepping `steps` times between two
        let (reads, between) = pieces_after(&f, 1);
        assert!(reads.iter().all(|&k| k <= 32), "a piece over the bound: {reads:?}");
        assert_eq!(reads.iter().sum::<usize>(), 150, "{reads:?}");
        assert!(reads.len() >= 5, "{reads:?}");
        assert!(between.iter().all(|&n| n >= steps), "fewer than {steps} decode passes between two pieces: {between:?}");
        assert!(f.pair_passes.load(Ordering::Relaxed) > 0, "the two never paired after the admission");
        idle(&srv);
    }
}

#[test]
fn with_admission_off_a_prompt_beside_a_decode_is_read_at_once() {
    let (srv, f) = server_with(Fake { pairs: true, ..Default::default() }, 2, None);
    let a = submit(&srv, prompt(42, 100), 120, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 20 {
            b = Some(submit(&srv, prompt(43, 150), 40, false));
        }
    });
    let b = b.unwrap();
    let gb = collect(&b, |_| {});
    assert_eq!(ga.toks, reference(&a.ids, 120));
    assert_eq!(gb.toks, reference(&b.ids, 40));
    assert_eq!(pieces_after(&f, 1).0, vec![150], "the old path reads a short prompt whole");
    idle(&srv);
}

#[test]
fn a_prompt_longer_than_a_chunk_beside_a_decode_goes_in_bounded_pieces_too() {
    // the fake's chunk is 1024: off, this prompt waits for its time share; on, it goes in pieces like any other
    let (srv, f) = server_with(Fake { pairs: true, ..Default::default() }, 2, Some(Admit { chunk: Some(256), every: None, steps: 1 }));
    let a = submit(&srv, prompt(44, 80), 150, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 10 {
            b = Some(submit(&srv, prompt(45, 1500), 30, false));
        }
    });
    let b = b.unwrap();
    let gb = collect(&b, |_| {});
    assert_eq!(ga.toks, reference(&a.ids, 150));
    assert_eq!(gb.toks, reference(&b.ids, 30));
    let (reads, between) = pieces_after(&f, 1);
    assert!(reads.iter().all(|&k| k <= 256) && reads.iter().sum::<usize>() == 1500, "{reads:?}");
    assert!(between.iter().all(|&n| n >= 1), "{between:?}");
    idle(&srv);
}

#[test]
fn a_newcomer_cancelled_during_its_admission_ends_and_the_running_one_finishes_exact() {
    let (srv, _f) = server_with(Fake { pairs: true, ..Default::default() }, 2, Some(Admit { chunk: Some(16), every: None, steps: 1 }));
    let a = submit(&srv, prompt(46, 90), 200, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 20 {
            b = Some(submit(&srv, prompt(47, 400), 50, false));
        }
        if n == 24 {
            // B's prompt is still being read (25 pieces, a decode step between each two)
            b.as_ref().unwrap().cancel.store(true, Ordering::Relaxed);
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert_eq!(ga.toks, reference(&a.ids, 200));
    assert!(matches!(&gb.end, Err(e) if e.contains("client gone")), "{:?}", gb.end);
    assert!(gb.toks.is_empty());
    idle(&srv);
    // the session it was read into serves the next request exact
    let c = submit(&srv, prompt(48, 120), 40, false);
    assert_eq!(collect(&c, |_| {}).toks, reference(&c.ids, 40));
    idle(&srv);
}

#[test]
fn the_running_one_cancelled_during_an_admission_leaves_the_newcomer_exact() {
    let (srv, _f) = server_with(Fake { pairs: true, ..Default::default() }, 2, Some(Admit { chunk: Some(16), every: None, steps: 1 }));
    let a = submit(&srv, prompt(49, 90), 300, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 20 {
            b = Some(submit(&srv, prompt(50, 300), 50, false));
        }
        if n == 25 {
            a.cancel.store(true, Ordering::Relaxed);
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert_eq!(ga.end, Ok("client gone"));
    assert_eq!(ga.toks, reference(&a.ids, ga.toks.len()));
    assert_eq!(gb.toks, reference(&b.as_ref().unwrap().ids, 50));
    idle(&srv);
}

#[test]
fn a_failed_piece_fails_only_the_newcomer() {
    // reads: A's prompt (0), then B's pieces; the third of B's fails
    let (srv, _f) = server_with(Fake { pairs: true, fail_read_at: Some(3), ..Default::default() }, 2, Some(Admit { chunk: Some(32), every: None, steps: 1 }));
    let a = submit(&srv, prompt(51, 90), 150, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 15 {
            b = Some(submit(&srv, prompt(52, 200), 40, false));
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert_eq!(ga.toks, reference(&a.ids, 150));
    assert!(matches!(&gb.end, Err(e) if e.contains("injected read failure")), "{:?}", gb.end);
    idle(&srv);
    let c = submit(&srv, prompt(53, 120), 40, false);
    assert_eq!(collect(&c, |_| {}).toks, reference(&c.ids, 40), "the failed read's session served the next request");
    idle(&srv);
}

#[test]
fn a_logprob_chain_request_decodes_between_the_pieces_exact() {
    let (srv, f) = server_with(Fake { pairs: true, ..Default::default() }, 2, Some(Admit { chunk: Some(32), every: None, steps: 1 }));
    let a = submit(&srv, prompt(54, 90), 120, true);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 10 {
            b = Some(submit(&srv, prompt(55, 160), 40, false));
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert_eq!(ga.toks, reference(&a.ids, 120));
    assert_eq!(gb.toks, reference(&b.as_ref().unwrap().ids, 40));
    let (reads, between) = pieces_after(&f, 1);
    assert!(reads.iter().all(|&k| k <= 32), "{reads:?}");
    assert!(between.iter().all(|&n| n >= 1), "the chain request did not step between two pieces: {between:?}");
    assert_eq!(f.pair_passes.load(Ordering::Relaxed), 0, "a chain request was paired");
    idle(&srv);
}

/// the calls after the `skip`th prompt read: (stops, decode passes at the stops, reads)
fn stops_after(st: &Stats, skip: usize) -> (usize, Vec<usize>, Vec<usize>) {
    let calls = st.calls.lock().unwrap();
    let (mut seen, mut stops, mut at, mut reads, mut n) = (0, 0, Vec::new(), Vec::new(), None::<usize>);
    for &(c, k) in calls.iter() {
        match c {
            'r' => {
                seen += 1;
                if seen > skip {
                    reads.push(k);
                }
            }
            'y' if seen > skip => {
                stops += 1;
                if let Some(n) = n.take() {
                    at.push(n);
                }
                n = Some(0);
            }
            _ => {
                if let Some(n) = n.as_mut() {
                    *n += 1;
                }
            }
        }
    }
    (stops, at, reads)
}

fn yielding(steps: usize) -> Option<Admit> {
    Some(Admit { chunk: None, every: Some(Duration::ZERO), steps })
}

#[test]
fn a_prompt_beside_a_decode_stops_between_its_layers_and_both_stay_exact() {
    for steps in [1, 2] {
        let (srv, f) = server_with(Fake { pairs: true, yields: true, ..Default::default() }, 2, yielding(steps));
        let a = submit(&srv, prompt(60, 100), 200, false);
        let mut b: Option<Req> = None;
        let ga = collect(&a, |n| {
            if n == 30 {
                b = Some(submit(&srv, prompt(61, 150), 60, false));
            }
        });
        let gb = collect(b.as_ref().unwrap(), |_| {});
        assert_eq!(ga.toks, reference(&a.ids, 200), "the running request (steps {steps})");
        assert_eq!(gb.toks, reference(&b.as_ref().unwrap().ids, 60), "the newcomer (steps {steps})");
        // B's prompt read whole in one read (its numbers are its solo ones), A stepping `steps` times at each of its 7 stops
        let (stops, at, reads) = stops_after(&f, 1);
        assert_eq!(reads.first(), Some(&150), "{reads:?}");
        assert_eq!(stops, 7, "stops between B's 8 layers");
        assert!(at.iter().all(|&n| n == steps), "decode passes at a stop: {at:?}");
        assert!(f.pair_passes.load(Ordering::Relaxed) > 0, "the two never paired after the admission");
        idle(&srv);
    }
}

#[test]
fn stops_wait_for_their_time_and_end_once_nobody_decodes() {
    // a budget far above a pass: no stop at all
    let (srv, f) = server_with(Fake { pairs: true, yields: true, ..Default::default() }, 2,
                               Some(Admit { chunk: None, every: Some(Duration::from_secs(60)), steps: 1 }));
    let a = submit(&srv, prompt(62, 100), 80, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 20 {
            b = Some(submit(&srv, prompt(63, 150), 40, false));
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert_eq!((ga.toks, gb.toks), (reference(&a.ids, 80), reference(&b.as_ref().unwrap().ids, 40)));
    assert_eq!(stops_after(&f, 1).0, 0);
    idle(&srv);
    // the running request ends at a stop (its last token): no stops after it, its end sent at once
    let (srv, f) = server_with(Fake { pairs: true, yields: true, ..Default::default() }, 2, yielding(1));
    let a = submit(&srv, prompt(64, 100), 33, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 30 {
            b = Some(submit(&srv, prompt(65, 150), 40, false));
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert_eq!((ga.toks, ga.end), (reference(&a.ids, 33), Ok("length")));
    assert_eq!(gb.toks, reference(&b.as_ref().unwrap().ids, 40));
    let (stops, at, _) = stops_after(&f, 1);
    assert!(stops <= 4, "stops after the running one ended: {stops} ({at:?})");
    idle(&srv);
}

#[test]
fn a_cancel_at_a_stop_ends_the_running_request_and_the_newcomer_stays_exact() {
    let (srv, _f) = server_with(Fake { pairs: true, yields: true, ..Default::default() }, 2, yielding(1));
    let a = submit(&srv, prompt(66, 100), 300, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 30 {
            b = Some(submit(&srv, prompt(67, 150), 50, false));
        }
        if n == 32 {
            a.cancel.store(true, Ordering::Relaxed);
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert_eq!(ga.end, Ok("client gone"));
    assert_eq!(ga.toks, reference(&a.ids, ga.toks.len()));
    assert_eq!(gb.toks, reference(&b.as_ref().unwrap().ids, 50));
    idle(&srv);
    // its session serves the next turn exact
    let mut ids = a.ids.clone();
    ids.extend_from_slice(&ga.toks);
    ids.extend(prompt(68, 20));
    let c = submit(&srv, ids, 30, false);
    assert_eq!(collect(&c, |_| {}).toks, reference(&c.ids, 30));
    idle(&srv);
}

#[test]
fn a_failed_step_at_a_stop_fails_only_the_running_request() {
    // A's 35th step alone (from 0) fails: B arrives at A's 30th token and its read stops after each layer
    let (srv, _f) = server_with(Fake { pairs: true, yields: true, fail_step_at: Some(34), ..Default::default() }, 2, yielding(1));
    let a = submit(&srv, prompt(69, 100), 200, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 30 {
            b = Some(submit(&srv, prompt(70, 150), 40, false));
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert!(matches!(&ga.end, Err(e) if e.contains("injected step failure")), "{:?}", ga.end);
    assert_eq!(ga.toks, reference(&a.ids, ga.toks.len()));
    assert_eq!(gb.toks, reference(&b.as_ref().unwrap().ids, 40));
    idle(&srv);
}

#[test]
fn a_logprob_chain_request_steps_at_the_stops_exact() {
    let (srv, f) = server_with(Fake { pairs: true, yields: true, ..Default::default() }, 2, yielding(1));
    let a = submit(&srv, prompt(71, 90), 100, true);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 10 {
            b = Some(submit(&srv, prompt(72, 160), 40, false));
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert_eq!(ga.toks, reference(&a.ids, 100));
    assert_eq!(gb.toks, reference(&b.as_ref().unwrap().ids, 40));
    assert_eq!(stops_after(&f, 1).0, 7);
    assert_eq!(f.pair_passes.load(Ordering::Relaxed), 0, "a chain request was paired");
    idle(&srv);
}

#[test]
fn an_engine_without_stops_reads_as_before() {
    let (srv, f) = server_with(Fake { pairs: true, yields: false, ..Default::default() }, 2, yielding(1));
    let a = submit(&srv, prompt(73, 100), 80, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 20 {
            b = Some(submit(&srv, prompt(74, 150), 40, false));
        }
    });
    let gb = collect(b.as_ref().unwrap(), |_| {});
    assert_eq!((ga.toks, gb.toks), (reference(&a.ids, 80), reference(&b.as_ref().unwrap().ids, 40)));
    assert_eq!(pieces_after(&f, 1).0, vec![150]);
    assert_eq!(stops_after(&f, 1).0, 0);
    idle(&srv);
}

#[test]
fn a_paired_conversations_next_turn_after_a_stopped_read_mounts_its_prefix() {
    let (srv, _f) = server_with(Fake { pairs: true, yields: true, ..Default::default() }, 2, yielding(1));
    let a = submit(&srv, prompt(75, 100), 64, false);
    let mut b: Option<Req> = None;
    let ga = collect(&a, |n| {
        if n == 10 {
            b = Some(submit(&srv, prompt(76, 150), 64, false));
        }
    });
    let b = b.unwrap();
    let gb = collect(&b, |_| {});
    idle(&srv);
    for (r, g, k) in [(&a, &ga, 77), (&b, &gb, 78)] {
        let mut ids = r.ids.clone();
        ids.extend_from_slice(&g.toks);
        ids.extend(prompt(k, 30));
        let n = submit(&srv, ids, 32, false);
        let gn = collect(&n, |_| {});
        assert_eq!(gn.toks, reference(&n.ids, 32));
        assert!(gn.from >= r.ids.len(), "turn 2 read its prompt again from {} ({})", gn.from, gn.source);
        idle(&srv);
    }
}
