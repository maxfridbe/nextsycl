//! DeepSeek-V4.1-Flash (`deepseek41`; its files say `deepseek4`, variant `v41_flash`): its model description (`model`:
//! the geometry from the metadata, every tensor by role, YoungAi's VQ expert blobs), its Engram (`engram`: the n-gram
//! hash and the table rows read from disk) and its engine (`engine`: the forward passes with the shared compressed keys
//! and indexer picks, the mHC halves collapsed by the previous half's mix, the VQ experts in deepseek4's expert store,
//! the three DSpark draft towers), behind the runtime's `Engine` contract (`nextsycl-llm`). `kind()` is its registry
//! entry. Its kernels are its silo, `kernels/llm/deepseek41/silo/` (dist/silo/libnextsycl-deepseek41.so).

/// The architecture this engine is, and the silo's name
pub const ARCH: &str = "deepseek41";

pub mod breakdown;
pub mod dry;
pub mod echo;
pub mod engine;
pub mod engram;
pub mod looped;
pub mod requant;
pub mod standin;
pub mod standin_fit;
pub mod ffi;
pub mod model;
pub mod ops;
pub mod tools;
pub mod vision;
pub mod xtrace;

use std::any::Any;
use std::sync::Arc;

use nextsycl_gguf::Gguf;
use nextsycl_llm::{At, EngineOption};
use nextsycl_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, ExpertStats, GpuInfo, LoadOptions, Result, Sampler, Session,
                   SessionState, Tap};

/// The model description's errors (a file's layout against what the engine needs)
#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

impl From<&str> for Error {
    fn from(s: &str) -> Error {
        Error(s.into())
    }
}

pub type ModelResult<T> = std::result::Result<T, Error>;

/// The options it takes (`--opt-NAME`; each sets the variable named, which the engine reads at load)
pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "engram-dir", env: "NS_DS41_ENGRAM_DIR", value: "DIR", help: "the two Engram shards' directory (default: deepseek-engram beside the model)", at: At::Load },
    EngineOption { name: "engram-readers", env: "NS_DS41_ENGRAM_READERS", value: "N", help: "Engram row reads in flight (default 48)", at: At::Load },
    EngineOption { name: "engram-cache", env: "NS_DS41_ENGRAM_CACHE", value: "ROWS", help: "Engram rows kept in host memory (default 262144)", at: At::Load },
    EngineOption { name: "mtp", env: "NS_DS41_MTP", value: "0|1", help: "the DSpark draft towers loaded and drafting (default 0: they cost more than they save on prose)", at: At::Load },
    EngineOption { name: "drafts", env: "NS_DS41_DRAFTS", value: "K", help: "the towers' drafts a verify pass checks (1..7, default 2)", at: At::Load },
    EngineOption { name: "echo", env: "NS_DS41_ECHO", value: "0|1", help: "copy drafts - a chain of guesses that follows an earlier copy of the text in the conversation (an edited file, a quoted passage), verified in one pass of up to 8 rows when it is expected to keep more tokens a millisecond than plain decode or the towers (the same tokens either way; not with the -fast card's cold skip); default 1", at: At::Load },
    EngineOption { name: "pin-gib", env: "NS_DS41_PIN_GIB", value: "GIB", help: "pinned host memory for experts (default 40)", at: At::Load },
    EngineOption { name: "free-gib", env: "NS_DS41_FREE_GIB", value: "GIB", help: "VRAM each GPU keeps free beyond the plan (default 0.75: 2.4 GiB measured free at the peak)", at: At::Load },
    EngineOption { name: "prefill-chunk", env: "NS_PREFILL_CHUNK", value: "TOKENS", help: "a prompt chunk's tokens (default 2048)", at: At::Load },
    EngineOption { name: "pipeline", env: "NS_PIPELINE", value: "0|1", help: "a long prompt's chunks pipelined over two GPUs (default 1)", at: At::Load },
    EngineOption { name: "prefetch", env: "NS_PREFETCH", value: "N", help: "experts swapped in ahead of their layer (default 8; 0 none)", at: At::Load },
    EngineOption { name: "lend", env: "NS_LEND", value: "0|1", help: "the prompt arena holds experts while no chunk needs it (default 1)", at: At::Load },
    EngineOption { name: "expert-profile", env: "NS_EXPERT_PROFILE", value: "FILE", help: "which experts fill VRAM first", at: At::Load },
    EngineOption { name: "mtp-greedy", env: "NS_DS41_MTP_GREEDY", value: "0|1", help: "with the towers: every token its row's argmax, whatever the request's temperature (default 0)", at: At::Load },
    EngineOption { name: "subst", env: "NS_DS41_SUBST", value: "KEEP", help: "a verify pass's rows after the first keep their KEEP best routed experts and may replace other missing ones by resident ones (unset: off; lossy)", at: At::Load },
    EngineOption { name: "gate", env: "NS_DS41_GATE", value: "GAP|inf", help: "tokens whose top-two logit gap is under this are recomputed on a second set's routed experts, the sampler reading the corrected logits (default 0: off; needs gate-experts)", at: At::Load },
    EngineOption { name: "gate-experts", env: "NS_DS41_GATE_EXPERTS", value: "GGUF", help: "the margin gate's second GGUF set, its first shard", at: At::Load },
    EngineOption { name: "gate-near", env: "NS_DS41_GATE_NEAR", value: "GAP", help: "with the gate: an overturn by less than this keeps the cheap word, unless it has a digit or an operator (default 0: off)", at: At::Load },
    EngineOption { name: "gpu-argmax", env: "NS_DS41_GPU_ARGMAX", value: "0|1", help: "a plain greedy decode token's argmax on the GPU, the logits left there (the lowest index of a tie)", at: At::Load },
    EngineOption { name: "fuse2", env: "NS_DS41_FUSE2", value: "0|1|0xBITS", help: "decode's second round of fusions (1: all; or 0xBITS: 1 the attention output's Q8_1 in its last launch, 2 the shared expert's swiglu with its down quantization, 4 the routed experts', 8 a layer's closing hc_post with the next layer's first mHC launch; 0: none)", at: At::Load },
    EngineOption { name: "q6k-multi", env: "NS_DS41_Q6K_MULTI", value: "0|1", help: "decode's Q6_K products that share an input or a quantized row in one launch (q_a | kv, o_a's eight groups, the shared gate | up; q_b reads the Q8_1 made with q_a's norm) - the same numbers, fewer launches on layers whose attention is Q6_K", at: At::Load },
    EngineOption { name: "split-read", env: "NS_DS41_SPLIT_READ", value: "FRACTION", help: "the share of every O_DIRECT expert slab read from the copy (NS_DS41_REPLICA) beside the rest from the main file, both parts at once (default 0.4; 0: whole slabs, each from one drive by NS_DS41_REPLICA_SHARE)", at: At::Load },
    EngineOption { name: "copy-split", env: "NS_DS41_COPY_SPLIT", value: "0|1", help: "decode's copies up of an expert in two parts, gate | up first: the arriving experts' gate | up products start while the downs copy", at: At::Load },
    EngineOption { name: "guess-early", env: "NS_DS41_GUESS_EARLY", value: "0|1", help: "the next layer's guess work (prefetch copies, file reads ahead) right after a layer's products are queued instead of after its combine (default 0: no measured gain)", at: At::Load },
    EngineOption { name: "crit-main", env: "NS_DS41_CRIT_MAIN", value: "0|1", help: "decode's staged file reads (the ones a layer waits on) from the main drive only, not the copy (default 0: slower)", at: At::Load },
    EngineOption { name: "draft-stop", env: "NS_DS41_DRAFT_STOP", value: "0|1", help: "with the DSpark drafter: drafts after the first stop at the drafter's first top-1 probability under draft-p or running product of 0.25 + 0.75 p under draft-prod, and the depth adapts to the acceptance up to NS_DS41_DRAFTS", at: At::Load },
    EngineOption { name: "draft-p", env: "NS_DS41_DRAFT_P", value: "P", help: "draft-stop's top-1 probability bar (default 0.88)", at: At::Load },
    EngineOption { name: "draft-prod", env: "NS_DS41_DRAFT_PROD", value: "P", help: "draft-stop's running product bar (default 0.70)", at: At::Load },
    EngineOption { name: "draft-depth0", env: "NS_DS41_DRAFT_DEPTH0", value: "N", help: "draft-stop's starting depth (default 2)", at: At::Load },
    EngineOption { name: "bd-from", env: "NS_DS41_BD_FROM", value: "STEP", help: "debug: the decode step the breakdown's window starts at (default 64)", at: At::Load },
    EngineOption { name: "breakdown", env: "NS_DS41_BREAKDOWN", value: "0|1", help: "debug (needs NS_PROFILE=gpu): the report splits a steady decode token by device stamps at each layer's boundaries - attention, router, read back, the host's turn, copy waits, products - and the host counters, from decode step NS_DS41_BD_FROM (default 64)", at: At::Load },
    EngineOption { name: "launch-count", env: "NS_DS41_LAUNCH_COUNT", value: "0|1", help: "debug: the report counts a decode token's kernel launches by card, layer part and kernel (from step NS_DS41_COUNT_FROM, default 32)", at: At::Load },
    EngineOption { name: "arena-mib", env: "NS_ARENA_MIB", value: "MIB", help: "the prompt path's temporaries", at: At::Load },
    EngineOption { name: "standin", env: "NS_DS41_STANDIN", value: "FILE", help: "expert stand-ins (`nextsycl llm standins-fit`): a cold expert under the skip bar gets its rank-k sketch instead of being left out (unset: off; lossy, as cold skip)", at: At::Load },
    EngineOption { name: "standin-skip", env: "NS_DS41_STANDIN_SKIP", value: "SHARE", help: "with stand-ins: decode's share bar for a file expert (default NS_DS41_COLD_SKIP when set, else 0.2)", at: At::Load },
    EngineOption { name: "standin-puff", env: "NS_DS41_STANDIN_PUFF", value: "X", help: "with stand-ins: decode's scale of a stand-in (default 1)", at: At::Load },
    EngineOption { name: "standin-prio", env: "NS_DS41_STANDIN_PRIO", value: "0|1", help: "with stand-ins: the share is w^2 * left normalized over the token's experts (default 0: w, cold skip's)", at: At::Load },
    EngineOption { name: "standin-anchor", env: "NS_DS41_STANDIN_ANCHOR", value: "0|1", help: "with stand-ins: anchor tokens (positions 0-1, states like the first token's) and vital experts always real (default 0)", at: At::Load },
    EngineOption { name: "standin-warm", env: "NS_DS41_STANDIN_WARM", value: "N", help: "with stand-ins: decode reads up to N of a layer's stood-in file experts in the background; a finished read is the real expert next time (default 0)", at: At::Load },
];

/// This engine's registry entry
pub fn kind() -> EngineKind {
    EngineKind { archs: &["deepseek4.v41_flash", "deepseek41"], name: "DeepSeek-V4.1 (shared compressed keys and indexer picks, Engram, VQ experts, DSpark towers)", load,
                 info: tools::info, kernels: Some(tools::kernels), chat: nextsycl_tok::deepseek41_chat, options: OPTIONS, prepare: None }
}

/// DeepSeek-V4.1-Flash-1214 (`general.version` 1214, `deepseek41.1214` to the runtime): the 1017 engine and file form; its
/// prompt is the reference encoder with tools, parallel calls, a numeric effort, mid-conversation system messages and
/// control markers in message text kept as text (`nextsycl_tok::deepseek41_1214_chat`).
/// (As 0731's, it names only its own arch: no silo variant's settings apply to it until one is made for `deepseek41.1214`.)
pub fn kind_1214() -> EngineKind {
    EngineKind { archs: &["deepseek41.1214"], name: "DeepSeek-V4.1-Flash-1214 (the deepseek41 engine; its prompt: tools, protected markers)", load,
                 info: tools::info, kernels: Some(tools::kernels), chat: nextsycl_tok::deepseek41_1214_chat, options: OPTIONS, prepare: None }
}

/// The DSpark drafter file for an Unsloth model that wants one (`want`: drafts asked for, NS_DS41_MTP on, no towers in the
/// model's own file): NS_DS41_DRAFTER's (`named`) when set - an error when it names nothing readable (missing, a dangling
/// link, not a file, unreadable: the card asked for drafts from it, so loading without them would be silent) - else
/// `search`'s find beside the model. Nothing when not wanted, whatever is set
fn pick_drafter(want: bool, named: Option<std::ffi::OsString>, search: impl FnOnce() -> Option<std::path::PathBuf>) -> std::result::Result<Option<std::path::PathBuf>, String> {
    if !want {
        return Ok(None);
    }
    match named.filter(|v| !v.is_empty()) {
        Some(v) => {
            let p = std::path::PathBuf::from(v);
            let bad = |why: String| format!("NS_DS41_DRAFTER={}: {why}", p.display());
            let file = std::fs::File::open(&p).map_err(|e| bad(format!("not readable ({e})")))?;
            if !file.metadata().map_err(|e| bad(e.to_string()))?.is_file() {
                return Err(bad("not a file".into()));
            }
            Ok(Some(p))
        }
        None => Ok(search()),
    }
}

/// `dspark-*.gguf` in the model's folder or its parent's
fn drafter_beside(f: &Gguf) -> Option<std::path::PathBuf> {
    let dir = f.paths.first()?.parent()?;
    [Some(dir), dir.parent()].into_iter().flatten().find_map(|d| {
        std::fs::read_dir(d).ok()?.flatten().map(|e| e.path()).find(|p| {
            p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("dspark-") && n.ends_with(".gguf"))
        })
    })
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<nextsycl_core::Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(load_ds41(f, gpus, o, log)?))
}

/// The engine itself, as the registry's load makes it (`nextsycl llm pair-check` drives its pilot through this)
pub fn load_ds41<'g>(f: &'g Gguf, gpus: &[Arc<nextsycl_core::Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<engine::Ds41<'g>> {
    // an Unsloth model with drafts asked for (NS_DS41_MTP=1), no towers of its own and its drafter file there: the model again
    // with the drafter as a further shard, its tensors renamed to the towers' (held for the process)
    let want = f.architecture() == "deepseek41" && o.draft && engine::mtp_on() && f.tensor("mtp.0.attn_norm.weight").is_none();
    let f: &'g Gguf = match pick_drafter(want, std::env::var_os("NS_DS41_DRAFTER"), || drafter_beside(f)).map_err(nextsycl_core::Error)? {
        Some(d) => {
            log(format!("deepseek41: the DSpark drafter from {}", d.display()));
            Box::leak(Box::new(Gguf::open_with_map(&f.paths[0], &[(d, model::dflash_name as fn(&str) -> String)]).map_err(|e| nextsycl_core::Error(e.0))?))
        }
        None => f,
    };
    engine::Ds41::load(f, gpus, o.expert_bytes, o.mirror_bytes, o.kv, o.draft, log)
}

// ---- the contract's opaque handles over this engine's own types

impl SessionState for engine::Session {
    fn pos(&self) -> usize {
        self.pos
    }
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl DecoderState for engine::Decoder {
    fn drafts(&self) -> (u64, u64) {
        (self.drafted, self.accepted)
    }
    fn pending(&mut self) -> Option<u32> {
        engine::Decoder::pending(self)
    }
    fn set_context(&mut self, tokens: &[u32]) {
        engine::Decoder::set_context(self, tokens)
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl CheckpointState for engine::Checkpoint {
    fn pos(&self) -> usize {
        self.pos
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn write_to(&self, mut w: &mut dyn std::io::Write) -> std::io::Result<()> {
        engine::Checkpoint::write_to(self, &mut w)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn sess(s: &Session) -> Result<&engine::Session> {
    s.get().ok_or_else(|| nextsycl_core::Error("a session of another engine".into()))
}
fn sess_mut(s: &mut Session) -> Result<&mut engine::Session> {
    s.get_mut().ok_or_else(|| nextsycl_core::Error("a session of another engine".into()))
}

impl Engine for engine::Ds41<'_> {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn load_seconds(&self) -> f64 {
        self.load_seconds
    }
    fn load_bytes(&self) -> u64 {
        self.load_bytes
    }
    fn has_draft(&self) -> bool {
        self.mtp
    }
    fn prefill_chunk(&self) -> usize {
        engine::prefill_chunk()
    }
    fn max_verify(&self) -> usize {
        (if self.mtp { engine::mtp_drafts() + 1 } else { 1 }).max(self.echo_rows)
    }
    fn cache_fingerprint(&self) -> String {
        format!("deepseek41 raw-ring={} nsd41{}{}", engine::raw_ring(), if self.mtp { " mtp" } else { "" }, self.looped.as_ref().map_or(String::new(), |l| l.fingerprint()))
    }

    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(engine::Ds41::session(self, max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        engine::Ds41::reset_session(self, sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        engine::Ds41::copy_session(self, sess_mut(dst)?, sess(src)?)
    }

    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        engine::Ds41::feed(self, sess_mut(s)?, tokens, tap)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        engine::Ds41::feed_until(self, sess_mut(s)?, tokens, stop, tap)
    }
    fn yields(&self) -> bool {
        engine::Ds41::serve_yields(self)
    }
    fn feed_beside(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), due: &dyn Fn() -> bool,
                   between: &mut dyn FnMut() -> Result<()>, tap: Tap) -> Result<(usize, Vec<f32>)> {
        engine::Ds41::feed_beside(self, sess_mut(s)?, tokens, stop, due, between, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        engine::Ds41::forward(self, sess_mut(s)?, tokens, tap)
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        engine::Ds41::forward_rows(self, sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        engine::Ds41::rollback(self, sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut own: Vec<&mut engine::Session> = sessions.iter_mut().map(|s| sess_mut(s)).collect::<Result<_>>()?;
        engine::Ds41::forward_batch(self, &mut own, tokens, tap)
    }

    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(engine::Ds41::decoder(self, logits, draft))
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(engine::Ds41::decoder_after(self, next, draft))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<engine::Decoder>().ok_or_else(|| nextsycl_core::Error("a decoder of another engine".into()))?;
        engine::Ds41::step(self, sess_mut(s)?, d, smp, tap)
    }

    fn pairs(&self) -> bool {
        engine::Ds41::serve_pairs(self)
    }
    fn step_pair(&self, lanes: Vec<nextsycl_llm::PairLane<'_>>, pause: &dyn Fn() -> bool, on: &mut dyn FnMut(usize, &[f32]) -> nextsycl_llm::PairFlow)
                 -> Result<Vec<nextsycl_llm::PairEnd>> {
        let mut own = Vec::with_capacity(lanes.len());
        for l in lanes {
            own.push((sess_mut(l.sess)?, l.next, l.tag, l.cancel));
        }
        Ok(engine::Ds41::serve_pair(self, own, pause, on)?.into_iter().map(|e| match e {
            engine::PairEndKind::Paused(t) => nextsycl_llm::PairEnd::Paused(t),
            engine::PairEndKind::Done => nextsycl_llm::PairEnd::Done,
            engine::PairEndKind::Cancelled => nextsycl_llm::PairEnd::Cancelled,
            engine::PairEndKind::Failed(m) => nextsycl_llm::PairEnd::Failed(m),
        }).collect())
    }

    fn save(&self, s: &Session) -> Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Ds41::save(self, sess(s)?)?))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<engine::Checkpoint>().ok_or_else(|| nextsycl_core::Error("a checkpoint of another engine".into()))?;
        engine::Ds41::restore(self, sess_mut(s)?, ck)
    }
    fn read_checkpoint(&self, mut r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Checkpoint::read_from(&mut r)?))
    }

    fn image_marker(&self) -> Option<&str> {
        self.vision.as_ref().map(|v| v.marker.as_str())
    }
    fn image_tokens(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        let v = self.vision.as_ref().ok_or_else(|| nextsycl_core::Error("no vision sidecar (NS_DS41_VISION)".into()))?;
        v.tokens(bytes).map_err(|e| nextsycl_core::Error(e.0))
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        engine::Ds41::gpu_info(self)
    }
    fn expert_stats(&self) -> ExpertStats {
        let (vram_hits, swapped_in, from_host, read_direct, prefetched, prefetch_used) = engine::Ds41::expert_stats(self);
        ExpertStats { vram_hits, swapped_in, from_host, read_direct, prefetched, prefetch_used }
    }
    fn hold_arena(&self, on: bool) {
        engine::Ds41::hold_arena(self, on)
    }
    fn save_profile(&self, path: &std::path::Path) -> std::io::Result<usize> {
        engine::Ds41::save_expert_profile(self, path)
    }
    fn report(&self, tokens: usize) -> Vec<String> {
        let mut v = Vec::new();
        for (name, secs, calls) in engine::Ds41::profile(self) {
            v.push(format!("[profile {name:<34} {secs:>7.2} s  {calls:>6} calls  {:>8.2} ms/token]", secs * 1000.0 / (tokens + 1) as f64));
        }
        let ld = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
        if self.echo_rows >= 2 {
            let (st, d, a) = self.copy_counts();
            v.push(format!("[copy drafts: {a} of {d} accepted, {st} copy steps]"));
        }
        v.push(format!("[host waited {:.2} s for the routers' logits, chose the experts in {:.2} s; {} experts read from the file in {:.2} s; decode's turns from \
                        logits to products queued {:.2} s]", ld(&engine::ROUTER_WAIT_NS), ld(&engine::ROUTE_HOST_NS), self.file_reads(), ld(&engine::FILE_NS),
                       ld(&engine::TURN_NS)));
        v.push(format!("[prompt file reads: waited {:.2} s for the pinned slots' reads, {:.2} s reading {} experts on the pass's thread; {} read into slots given up (NS_DS41_PROMPT_REFILL), {} of the layer after next (NS_DS41_PROMPT_AHEAD2)]",
                       ld(&engine::PSLOT_WAIT_NS), ld(&engine::PSYNC_NS), engine::PSYNC_N.load(std::sync::atomic::Ordering::Relaxed),
                       engine::REFILLS.load(std::sync::atomic::Ordering::Relaxed), engine::AHEAD2_READS.load(std::sync::atomic::Ordering::Relaxed)));
        v.push(format!("[expert misses: waited {:.2} s for read-aheads, {:.2} s in the staged reads (of it {:.2} s for a staging slot), {:.2} s submitting the swaps, \
                        {:.2} s for copies the products needed]", ld(&engine::ENS_AHEAD_NS), ld(&engine::ENS_STAGE_NS), ld(&engine::ENS_SLOT_NS), ld(&engine::ENS_SWAP_NS),
                       ld(&engine::ENS_COPY_NS)));
        {
            let ld = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed);
            v.push(format!("[cold experts left out (NS_DS41_COLD_SKIP): {}]", ld(&engine::COLD_SKIPPED)));
            if std::env::var_os("NS_DS41_STANDIN").is_some_and(|v| !v.is_empty()) {
                v.push(engine::sti::report());
            }
            v.push(format!("[decode's file reads ahead: {} one layer ahead, {} further, {} of them taken; {} read by the layer itself]",
                           ld(&engine::AHEAD_NEAR), ld(&engine::AHEAD_FAR), ld(&engine::AHEAD_TAKEN), ld(&engine::STAGED_READS)));
            {
                let mut tr = engine::READ_TRACE.lock().unwrap().clone();
                tr.push(ld(&engine::AHEAD_TAKEN) + ld(&engine::STAGED_READS));
                v.push(format!("[decode's file reads by 32 steps: {}]", tr.windows(2).map(|w| (w[1] - w[0]).to_string()).collect::<Vec<_>>().join(" ")));
                let tt = engine::TIME_TRACE.lock().unwrap().clone();
                let n = engine::DEC_STEPS.load(std::sync::atomic::Ordering::Relaxed) as usize;
                let mut ms: Vec<String> = tt.windows(2).map(|w| format!("{:.1}", w[1].duration_since(w[0]).as_secs_f64() * 1e3 / 32.0)).collect();
                // the last (part) window: its steps up to the last one's start
                if let Some(last) = tt.last() {
                    let k = n.saturating_sub(32 * (tt.len() - 1));
                    if k > 0 {
                        ms.push(format!("{:.1}", last.elapsed().as_secs_f64() * 1e3 / k as f64));
                    }
                }
                v.push(format!("[decode's ms a token by 32 steps: {}]", ms.join(" ")));
            }
            if engine::trace_reads() {
                let n = (ld(&engine::DEC_STEPS)).max(1) as f64;
                let ns = |a: &std::sync::atomic::AtomicU64| ld(a) as f64 * 1e-6 / n;
                v.push(format!("[decode's file reads a token (NS_DS41_TRACE_READS): reads done and waiting for their copy {:.3} ms (a layer's largest summed {:.3} ms)]",
                               ns(&engine::STUCK_NS), ns(&engine::STUCK_MAX_NS)));
                for li in 0..64 {
                    if engine::L_STAGED[li].load(std::sync::atomic::Ordering::Relaxed) + engine::L_AHEAD[li].load(std::sync::atomic::Ordering::Relaxed) == 0 {
                        continue;
                    }
                    v.push(format!("[  layer {li:2}: staged {:.3} ahead taken {:.3} (done when taken {:.3}) a token; file wait {:.3} ms, of it reads ahead {:.3} ms]",
                                   ld(&engine::L_STAGED[li]) as f64 / n, ld(&engine::L_AHEAD[li]) as f64 / n, ld(&engine::L_AHEAD_READY[li]) as f64 / n,
                                   ns(&engine::L_STAGE_NS[li]), ns(&engine::L_AHEAD_NS[li])));
                }
            }
            v.push(format!("[cold experts (neither in VRAM nor host memory) of {} decode layers: {} layers have one, {} of them all under 0.1 of the routing weight; by share <0.05 / <0.1 / <0.15 / <0.2 / <0.3 / more: {}]",
                           ld(&engine::DEC_LAYERS), ld(&engine::COLD_LAYERS), ld(&engine::COLD_LAYERS_LOW),
                           engine::COLD_BINS.iter().map(ld).map(|x| x.to_string()).collect::<Vec<_>>().join(" / ")));
        }
        if std::env::var("NS_DS41_SUBST").is_ok() {
            v.push(format!("[resident experts taken for missing ones in speculative rows (NS_DS41_SUBST): {}]", engine::SUBSTITUTED.load(std::sync::atomic::Ordering::Relaxed)));
        }
        if engine::gate() > 0.0 {
            let ld = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed);
            v.push(format!("[margin gate {}: {} tokens recomputed, {} of them changed the best token, {} let stand by the near-tie rule; {:.2} s, {:.2} s of it reading the second set]",
                           engine::gate(), ld(&engine::GATE_REDONE), ld(&engine::GATE_OVERTURNED), ld(&engine::GATE_NEAR_KEPT),
                           ld(&engine::GATE_NS) as f64 * 1e-9, ld(&engine::GATE_READ_NS) as f64 * 1e-9));
        }
        if breakdown::on() {
            v.extend(breakdown::report(&engine::bd_counters()));
        }
        if xtrace::wave_on() {
            engine::Ds41::wave_end(self);
            v.extend(xtrace::wave_report());
        }
        xtrace::flush();
        if ops::launch_count() {
            // the launch census, per decode token a card (steps from NS_DS41_COUNT_FROM to the end)
            let steps = engine::DEC_STEPS.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(engine::COUNT_FROM_STEP.load(std::sync::atomic::Ordering::Relaxed)).max(1) as f64;
            let c = ops::LAUNCHES.lock().unwrap().clone();
            let names = ["outside layers", "attention half", "experts half", "closing hc_post"];
            for card in c.keys().map(|k| k.0).collect::<std::collections::BTreeSet<_>>() {
                let tot = |ph: u8| c.iter().filter(|(k, _)| k.0 == card && k.1 == ph).map(|(_, v)| *v).sum::<u64>() as f64 / steps;
                v.push(format!("[launches a token on GPU {card} ({steps} steps): {}; all {:.1}]",
                               (0..4u8).map(|ph| format!("{} {:.1}", names[ph as usize], tot(ph))).collect::<Vec<_>>().join(", "), (0..4u8).map(tot).sum::<f64>()));
                for ph in 0..4u8 {
                    let mut ks: Vec<_> = c.iter().filter(|(k, _)| k.0 == card && k.1 == ph).map(|(k, n)| (k.2, *n as f64 / steps)).collect();
                    ks.sort_by(|a, b| b.1.total_cmp(&a.1));
                    v.push(format!("[  GPU {card} {}: {}]", names[ph as usize], ks.iter().map(|(n, x)| format!("{n} {x:.1}")).collect::<Vec<_>>().join(", ")));
                }
            }
        }
        let gn = engine::GUESS_N.load(std::sync::atomic::Ordering::Relaxed).max(1) as f64;
        v.push(format!("[the guess's k-th best expert among the next layer's picks (of {gn} decode layers), k = 1..16: {}]",
                       engine::GUESS_HITS.iter().map(|h| format!("{:.2}", h.load(std::sync::atomic::Ordering::Relaxed) as f64 / gn)).collect::<Vec<_>>().join(" ")));
        v.push(format!("[wall: embedding + engram start {:.2} s, layers {:.2} s, head {:.2} s, sampling {:.2} s - passes of every size, the prompt's too]",
                       ld(&engine::WALL_STREAMS_NS), ld(&engine::WALL_LAYERS_NS), ld(&engine::WALL_HEAD_NS), ld(&engine::WALL_SAMPLE_NS)));
        if let Some(en) = &self.engram {
            let (rows, cached, reads, bytes, mean, max, waited) = en.stats();
            v.push(format!("[engram: {rows} rows read ({reads} reads, {:.1} MB, {mean:.0} us each on average, {max:.0} us the longest), {cached} from the cache, {} repeats \
                            read once, the passes waited {waited:.2} s ({:.2} ms a pass token)]", bytes as f64 / 1e6, en.dup_rows.load(std::sync::atomic::Ordering::Relaxed),
                           waited * 1e3 / (tokens + 1) as f64));
        }
        for (i, (peak, spills)) in engine::Ds41::arena_peaks(self).iter().enumerate() {
            v.push(format!("[arena {i}: peak {:.2} GiB, {spills} request(s) past it]", *peak as f64 / (1u64 << 30) as f64));
        }
        v
    }
}

/// NS_DS41_DRAFTER's cases (review of 40224db9)
#[cfg(test)]
mod drafter_tests {
    use super::pick_drafter;

    fn dir(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("ds41-drafter-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn unset_searches_beside_the_model() {
        let found = std::path::PathBuf::from("/m/dspark-x.gguf");
        assert_eq!(pick_drafter(true, None, || Some(found.clone())), Ok(Some(found)));
        assert_eq!(pick_drafter(true, Some("".into()), || None), Ok(None));
    }

    #[test]
    fn embedded_towers_or_no_drafts_ignore_the_setting() {
        // (the model has its towers, or drafts were not asked for: nothing is read, even a broken name)
        assert_eq!(pick_drafter(false, Some("/nonexistent/dspark.gguf".into()), || panic!("searched")), Ok(None));
    }

    #[test]
    fn a_valid_file_is_used() {
        let d = dir("valid");
        let p = d.join("dspark-1214.gguf");
        std::fs::write(&p, b"GGUF").unwrap();
        assert_eq!(pick_drafter(true, Some(p.clone().into()), || panic!("searched")), Ok(Some(p)));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_missing_file_or_a_dangling_link_is_an_error_naming_it() {
        let d = dir("dangling");
        let missing = d.join("nope.gguf");
        let e = pick_drafter(true, Some(missing.clone().into()), || None).unwrap_err();
        assert!(e.contains(&missing.display().to_string()), "{e}");
        let link = d.join("link.gguf");
        std::os::unix::fs::symlink(&missing, &link).unwrap();
        let e = pick_drafter(true, Some(link.clone().into()), || None).unwrap_err();
        assert!(e.contains(&link.display().to_string()), "{e}");
        // a folder is no file
        assert!(pick_drafter(true, Some(d.clone().into()), || None).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn an_unreadable_file_is_an_error() {
        use std::os::unix::fs::PermissionsExt;
        let d = dir("unreadable");
        let p = d.join("dspark.gguf");
        std::fs::write(&p, b"GGUF").unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o000)).unwrap();
        // (a process that reads it anyway - root, or the build container's root - cannot test this case)
        if std::fs::File::open(&p).is_err() {
            assert!(pick_drafter(true, Some(p.clone().into()), || None).is_err());
        } else {
            eprintln!("an_unreadable_file_is_an_error: this process reads mode-000 files (root): case not testable here");
        }
        let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600));
        let _ = std::fs::remove_dir_all(&d);
    }
}
