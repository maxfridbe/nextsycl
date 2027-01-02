//! The contract between the server / command line and the engines. An engine is one model architecture's runtime,
//! tuned for it end to end - its own sessions, forward passes, decode loop, kernels and memory plan (`llm/<arch>`).
//! What they share is below: a trait the server drives (`Engine`), opaque handles for the state each engine keeps in
//! its own types (`Session`, `Decoder`, `Checkpoint`), how tokens are drawn (`Sampler`), and the registry entry an
//! engine provides (`EngineKind`), chosen by a file's `general.architecture`. Nothing here assumes a layer structure:
//! a new model brings its own engine rather than parameters for a generic one.

pub mod sampling;

use std::any::Any;
use std::sync::Arc;

pub use nextsycl_core::{DevBuf, Error, Gpu, Result, At, EngineOption};
use nextsycl_gguf::Gguf;

/// Called with a tensor's name (llama.cpp's graph names: `attn_norm-3`, `l_out-44`, ...) and its float32 values on
/// the GPU, at each point a reference dump can be compared with.
pub type Tap<'a> = &'a mut dyn FnMut(&str, &DevBuf) -> Result<()>;

/// How an engine's decode step draws tokens. `sample` picks one from a row's logits (and records it - logprobs);
/// with `dist` (the distribution `sample` draws from: temperature and top-p applied; None when greedy) and `uniform`,
/// an engine may sample drafts from its draft model's distribution and accept them with min(1, p/q) (speculative
/// sampling: what is committed distributed exactly as plain sampling). `record` notes a token chosen that way. A plain
/// closure is a sampler without it.
pub trait Sampler {
    fn sample(&mut self, logits: &[f32]) -> u32;
    fn dist(&mut self, _logits: &[f32]) -> Option<Vec<(u32, f32)>> {
        None
    }
    fn uniform(&mut self) -> f32 {
        0.0
    }
    fn record(&mut self, _logits: &[f32], _token: u32) {}
    /// true: `sample` is the argmax and nothing reads the logits (no logprobs), so an engine may pick the tokens on the
    /// GPU (the lowest index wins a tie there) and leave the logits where they are
    fn greedy(&self) -> bool {
        false
    }
    /// Some: the draws may be made on the GPU instead of from `sample` - the chain with this temperature and top-p,
    /// one uniform a position from `seed` (Philox), and nothing reads the logits (no logprobs). Same distribution,
    /// other random numbers; an engine that does it can couple its drafts to the draws
    fn device(&self) -> Option<DeviceSampling> {
        None
    }
    /// true: `sample` dictates the token (an audit following a reference), whatever an engine's own options would pick
    fn forced(&self) -> bool {
        false
    }
}

/// A request's sampling as an engine may run it on the GPU (`Sampler::device`)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeviceSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

impl<F: FnMut(&[f32]) -> u32> Sampler for F {
    fn sample(&mut self, logits: &[f32]) -> u32 {
        self(logits)
    }
}

/// A conversation in `Engine::step_pair`: its session, the token committed and not fed yet, the request it belongs to
/// (a pass that comes back tagged for another is refused), and its client's cancel
pub struct PairLane<'a> {
    pub sess: &'a mut Session,
    pub next: u32,
    pub tag: u64,
    pub cancel: &'a std::sync::atomic::AtomicBool,
}

/// What the caller makes of a pair lane's logits
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PairFlow {
    /// its next token (committed: fed by the lane's next pass)
    Go(u32),
    /// it ends here (a stop token, its length, its client gone)
    Stop,
}

/// How a lane left a `step_pair` round
#[derive(Debug, Clone, PartialEq)]
pub enum PairEnd {
    /// the round paused: this token is committed and not fed yet
    Paused(u32),
    Done,
    /// cancelled: its session is dirty
    Cancelled,
    /// a pass failed: its session is dirty
    Failed(String),
}

/// An engine's conversation state (its caches at a position), behind `Session`
pub trait SessionState: Any + Send {
    /// tokens read so far
    fn pos(&self) -> usize;
    /// the most it holds
    fn max_ctx(&self) -> usize;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// A conversation's state, opaque to the server: only its engine reads it (`get` / `get_mut`)
pub struct Session(Box<dyn SessionState>);

impl Session {
    pub fn new<T: SessionState>(s: T) -> Session {
        Session(Box::new(s))
    }
    pub fn pos(&self) -> usize {
        self.0.pos()
    }
    pub fn max_ctx(&self) -> usize {
        self.0.max_ctx()
    }
    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.0.as_any().downcast_ref()
    }
    pub fn get_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.0.as_any_mut().downcast_mut()
    }
}

/// An engine's generation state for one conversation (drafts, pending token), behind `Decoder`
pub trait DecoderState: Any + Send {
    /// drafts verified, and accepted
    fn drafts(&self) -> (u64, u64);
    /// prompt-lookup drafts verified, and accepted (engines without them: none)
    fn lookup_drafts(&self) -> (u64, u64) {
        (0, 0)
    }
    /// the conversation so far (its prompt and what is committed), for drafts taken from it
    fn set_context(&mut self, _tokens: &[u32]) {}
    /// the committed token not fed yet, handed over (e.g. to a batch step) - its drafts dropped
    fn pending(&mut self) -> Option<u32>;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Generation from a read prompt, opaque to the server
pub struct Decoder(Box<dyn DecoderState>);

impl Decoder {
    pub fn new<T: DecoderState>(d: T) -> Decoder {
        Decoder(Box::new(d))
    }
    pub fn drafts(&self) -> (u64, u64) {
        self.0.drafts()
    }
    pub fn lookup_drafts(&self) -> (u64, u64) {
        self.0.lookup_drafts()
    }
    pub fn set_context(&mut self, tokens: &[u32]) {
        self.0.set_context(tokens)
    }
    pub fn pending(&mut self) -> Option<u32> {
        self.0.pending()
    }
    pub fn get_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.0.as_any_mut().downcast_mut()
    }
}

/// A conversation's whole state at a position, in host memory (the prompt cache's entries)
pub trait CheckpointState: Any + Send {
    fn pos(&self) -> usize;
    /// host bytes held
    fn bytes(&self) -> usize;
    /// as a file (the prompt cache's disk tier; its engine's `read_checkpoint` reads it back)
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()>;
    fn as_any(&self) -> &dyn Any;
}

pub struct Checkpoint(Box<dyn CheckpointState>);

impl Checkpoint {
    pub fn new<T: CheckpointState>(c: T) -> Checkpoint {
        Checkpoint(Box::new(c))
    }
    pub fn pos(&self) -> usize {
        self.0.pos()
    }
    pub fn bytes(&self) -> usize {
        self.0.bytes()
    }
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.0.write_to(w)
    }
    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.0.as_any().downcast_ref()
    }
}

/// One GPU as an engine uses it
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub pci: Option<String>,
    pub total: u64,
    pub free: Option<u64>,
    /// the layers it runs [first, end)
    pub layers: (u64, u64),
    pub expert_slots: usize,
    pub host_slots: usize,
}

/// An MoE engine's expert store since load
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertStats {
    pub vram_hits: u64,
    pub swapped_in: u64,
    pub from_host: u64,
    /// host-slot experts a prompt pass read in place
    pub read_direct: u64,
    pub prefetched: u64,
    pub prefetch_used: u64,
}

/// How an engine is loaded
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadOptions {
    /// VRAM for routed experts (None: the engine's own budget)
    pub expert_bytes: Option<usize>,
    /// pinned host memory for the experts that do not fit VRAM (None: what is free less a margin)
    pub mirror_bytes: Option<usize>,
    /// load the draft model (MTP) when the file has one
    pub draft: bool,
    /// the sessions' context to reserve: (tokens in all, sessions)
    pub kv: (usize, usize),
}

/// The runtime one model architecture brings. The server and the command line drive an engine only through this.
/// Every pass is exact in the sense the checks hold an engine to: a verify pass's rows equal one-token passes, a
/// batch's rows each conversation's own pass (`nextsycl spec-check`, `batch-check`).
pub trait Engine: Send + Sync {
    /// its `general.architecture`
    fn arch(&self) -> &'static str;
    /// seconds the load took
    fn load_seconds(&self) -> f64;
    /// weights' bytes it loaded onto the GPUs
    fn load_bytes(&self) -> u64 {
        0
    }
    /// whether it drafts (a draft model is loaded)
    fn has_draft(&self) -> bool;
    /// prompt tokens a forward pass takes at most (`feed` splits longer prompts)
    fn prefill_chunk(&self) -> usize;
    /// rows a verify pass takes at most (as this engine is configured)
    fn max_verify(&self) -> usize;
    /// what a checkpoint must match to be restored by another process of this engine (beside the model file):
    /// its cache form, its draft model, its format
    fn cache_fingerprint(&self) -> String;

    fn session(&self, max_ctx: usize) -> Result<Session>;
    fn reset_session(&self, s: &mut Session) -> Result<()>;
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()>;

    /// the prompt's `tokens` read: the last one's logits
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>>;
    /// as `feed`, `stop(read)` asked between chunks with the tokens read so far (a server reports the progress): (tokens
    /// read, the last one's logits)
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)>;
    /// whether `feed_beside` stops a prompt's passes between layers now (bounded admission, speed round 10: the engine
    /// supports it with its settings); false: `feed_beside` is `feed_until`
    fn yields(&self) -> bool {
        false
    }
    /// As `feed_until` - the same passes, the same numbers - but a pass stops between two of its layers once `due()` says
    /// so, runs `between()` there (a server's decode steps of its other sessions; their passes must not touch this session)
    /// and goes on. An `Err` of `between` ends the read with it (the session is then in between: read again from the start).
    fn feed_beside(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), _due: &dyn Fn() -> bool,
                   _between: &mut dyn FnMut() -> Result<()>, tap: Tap) -> Result<(usize, Vec<f32>)> {
        self.feed_until(s, tokens, stop, tap)
    }
    /// one forward pass of at most a chunk: the last token's logits
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>>;
    /// one forward pass: the last `n_out` tokens' logits
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>>;
    /// keeps the first `keep` tokens of the last (verify) pass
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()>;
    /// a draft tree's verify pass (`nextsycl llm spec-check --tree`): the nodes' tokens and parents (-1: the root; parents
    /// first), each node's logits as if its ancestors alone had been fed before it; None: the engine verifies no trees
    fn tree_rows(&self, _s: &mut Session, _tokens: &[u32], _parents: &[i32], _tap: Tap) -> Option<Result<Vec<Vec<f32>>>> {
        None
    }
    /// a decode step of several conversations at once: `tokens[i]` the next of `sessions[i]`, each one's logits
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>>;

    /// generation from a prompt `feed` returned `logits` for (`draft`: with the draft model)
    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder;
    /// generation whose last committed token `next` is not fed yet
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder;
    /// the next committed token(s)
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>>;
    /// whether `step_many` steps several conversations at once with their drafts (the server's requests decoding
    /// together then go through it; else a token each through `forward_batch`, without drafts)
    fn steps_together(&self) -> bool {
        false
    }
    /// the next committed token(s) of each conversation, each as `step` alone would commit them. As it is here: a step each
    /// in turn - for an engine whose `forward_batch` is a pass each anyway, its drafts then cost nothing and keep their gain
    fn step_many(&self, s: &mut [&mut Session], d: &mut [&mut Decoder], smp: &mut [&mut dyn Sampler], tap: Tap) -> Result<Vec<Vec<u32>>> {
        s.iter_mut().zip(d).zip(smp).map(|((s, d), m)| self.step(s, d, &mut **m, &mut *tap)).collect()
    }
    /// whether `step_pair` decodes two conversations pipelined over the cards now (the engine's option on, a layout and
    /// settings it supports); the server asks before each round
    fn pairs(&self) -> bool {
        false
    }
    /// Two conversations decoded pipelined (one card runs one's token while the other card finishes the other's), each
    /// token as its own plain one-token pass would make it: `on(lane, logits)` decides each lane's next token (the
    /// caller samples), lanes alternate while both run. Before each new pass `pause()` is asked; true: no new passes,
    /// the ones in flight finish, and the round returns. The round also returns once a lane ends (stopped, cancelled:
    /// its `cancel` set, a pass in flight then dropped, or failed), the other paused. Each lane's end: `Paused(next)`
    /// (its committed token not fed yet), `Done`, `Cancelled` or `Failed` (a session left cancelled or failed is
    /// dirty: the caller reads its next prompt from scratch). An `Err` is the round's own failure (no lane state kept).
    fn step_pair(&self, _lanes: Vec<PairLane<'_>>, _pause: &dyn Fn() -> bool, _on: &mut dyn FnMut(usize, &[f32]) -> PairFlow) -> Result<Vec<PairEnd>> {
        Err(Error("this engine decodes no pairs".into()))
    }

    fn save(&self, s: &Session) -> Result<Checkpoint>;
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()>;
    /// a checkpoint `Checkpoint::write_to` wrote
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint>;
    /// The host bytes `save` would take for `s` as it stands; None: not known. The prompt cache makes room for them
    /// before the checkpoint is taken, so that its budget holds the one in flight too (2026-12-28: a 171K prompt's
    /// ~1.5 GB rode on top of the 4 GiB budget, MemAvailable 8.1 GiB on the 256K GLM card)
    fn checkpoint_bytes(&self, _s: &Session) -> Option<usize> {
        None
    }

    /// The text a chat template's message carries in an image's place (its tokens are then replaced by the image's
    /// span, `image_tokens`); None: the engine reads no images
    fn image_marker(&self) -> Option<&str> {
        None
    }
    /// A picture's span of prompt ids (the file's bytes: PNG, JPEG, WebP), held by the engine for the passes that read
    /// it - ids of its own, past the vocabulary, the same picture the same ids (a prompt cache keyed by ids holds)
    fn image_tokens(&self, _bytes: &[u8]) -> Result<Vec<u32>> {
        Err(Error("this model reads no images".into()))
    }

    /// LogProbChain: capture each one-token pass's attention (engines without: nothing)
    fn capture_attention(&self, _on: bool) {}
    fn take_attention(&self) -> Option<Vec<f32>> {
        None
    }

    fn gpu_info(&self) -> Vec<GpuInfo>;
    fn expert_stats(&self) -> ExpertStats {
        ExpertStats::default()
    }
    /// keep memory a long prompt needs while it is read in groups between decode steps
    fn hold_arena(&self, _on: bool) {}
    /// what decode asked for, for the next load (an MoE's expert profile); entries written
    fn save_profile(&self, _path: &std::path::Path) -> std::io::Result<usize> {
        Ok(0)
    }
    /// lines for the end of a run of `tokens` generated (its profile, memory peaks, waits)
    fn report(&self, _tokens: usize) -> Vec<String> {
        Vec::new()
    }
}

/// How an engine loads: the file, its GPUs, the options, a log
pub type LoadFn = for<'g> fn(&'g Gguf, &[Arc<Gpu>], &LoadOptions, &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>>;
/// An engine's kernel test: the file, a GPU index
pub type KernelsFn = fn(&std::path::Path, usize) -> std::result::Result<(), String>;
/// An engine's chat template: the conversation as the prompt text to generate its next assistant turn
/// A model's chat template: the messages, the effort, and the request's tools (each tool's JSON; a template without a
/// tool path ignores them)
pub type ChatFn = fn(&[nextsycl_tok::Message], nextsycl_tok::Effort, &[String]) -> String;
/// Files an engine makes beside a pulled model (EngineKind::prepare)
pub type PrepareFn = fn(&Gguf) -> std::result::Result<(), String>;

/// An engine's registry entry
pub struct EngineKind {
    /// the `general.architecture` values it serves
    pub archs: &'static [&'static str],
    /// what it is
    pub name: &'static str,
    /// load it on these GPUs
    pub load: LoadFn,
    /// a file's architecture and geometry, checked, without a GPU (`nextsycl info`)
    pub info: fn(&Gguf) -> std::result::Result<String, String>,
    /// its kernels against an exact path on the file's own matrices (`nextsycl kernels`), when it has such a test
    pub kernels: Option<KernelsFn>,
    /// its model's chat template
    pub chat: ChatFn,
    /// the options it takes beyond the common ones (`--opt-NAME`: nextsycl_core::options)
    pub options: &'static [EngineOption],
    /// files it makes beside a model once it is pulled (`nextsycl models pull`, `nextsycl llm prepare`): what the
    /// model's own files lack and the engine converts from others the card fetched (deepseek4: its draft block)
    pub prepare: Option<PrepareFn>,
}

/// Options every language engine's runtime reads (the shared loaders and guards), offered beside an engine's own
pub const COMMON_OPTIONS: &[EngineOption] = &[
    EngineOption { name: "split", env: "NS_SPLIT", value: "A,B,...", help: "layers on each GPU but the last (else even by count)", at: At::Load },
    EngineOption { name: "vram-guard-gib", env: "NS_VRAM_GUARD_GIB", value: "GIB", help: "refuse a load that would leave less VRAM free than this", at: At::Load },
    EngineOption { name: "profile", env: "NS_PROFILE", value: "1|gpu", help: "time the passes by part (gpu: device timestamps)", at: At::Load },
];

/// The name a file's engine is chosen by: its `general.architecture`, or `<arch>.<variant>` when the file names a
/// variant (`<arch>.variant`: DeepSeek-V4.1's files say `deepseek4` with the variant `v41_flash` - another
/// architecture under its predecessor's name)
pub fn engine_arch(g: &Gguf) -> String {
    let arch = g.architecture();
    match g.arch_meta("variant").and_then(|v| v.as_str()) {
        Some(v) => format!("{arch}.{v}"),
        // Qwen4-35B-A3B's file keeps the `qwen4exp` name but fuses what Flash-Next's keeps apart (the hyper-connection
        // down + inject, qkv + z, beta + alpha): the fused tensors tell it from the Flash-Next layout (llm/qwen4)
        None if arch == "qwen4exp" && g.tensor("blk.0.hc_attn_down_inject.weight").is_some() => format!("{arch}.fused"),
        // the same model in a Basalt pack (`nextsycl_gguf::basalt`: a layer's experts one tensor)
        None if arch == "qwen4exp" && g.tensor("blk.0.ffn_exps.blob").is_some() => format!("{arch}.basalt"),
        // DeepSeek-V4-Flash-0731 keeps the preview's form; its prompt's efforts differ (llm/deepseek4's kind_0731)
        None if arch == "deepseek4" && g.meta("general.version").and_then(|v| v.as_str()) == Some("0731") => format!("{arch}.0731"),
        // DeepSeek-V4.1-Flash-1214 keeps the 1017 file form; its prompt has tools, protected markers and a numeric effort
        // (llm/deepseek41's kind_1214)
        None if arch == "deepseek41" && g.meta("general.version").and_then(|v| v.as_str()) == Some("1214") => format!("{arch}.1214"),
        // Muse Glimmer 1.5 keeps 1.0's name and layout; Meta's 1.5 chat template (its numeric reasoning strength) tells it
        // apart (llm/museglimmer's kind_15)
        None if arch == "muse-glimmer" && g.meta("tokenizer.chat_template").and_then(|v| v.as_str()).is_some_and(|t| t.contains("reasoning_effort_map")) => {
            format!("{arch}.1.5")
        }
        None => arch.to_string(),
    }
}

/// The entry of `kinds` serving `g`'s architecture (its variant's entry first, when it names one)
pub fn kind_for<'k>(kinds: &'k [EngineKind], g: &Gguf) -> std::result::Result<&'k EngineKind, String> {
    let named = engine_arch(g);
    if let Some(k) = kinds.iter().find(|k| k.archs.contains(&named.as_str())) {
        return Ok(k);
    }
    let arch = g.architecture();
    kinds.iter().find(|k| k.archs.contains(&arch)).ok_or_else(|| {
        let known: Vec<&str> = kinds.iter().flat_map(|k| k.archs.iter().copied()).collect();
        format!("architecture {arch:?} has no engine here (known: {})", known.join(", "))
    })
}
