//! GLM-5.3-Flash (`glm5-next`): its model description (`model`: the geometry from the file's metadata, every tensor
//! by role) and its engine (`engine`: the forward passes, the expert store, the decode loop with its draft block,
//! the prompt pipeline - tuned for this model and these GPUs), behind the runtime's `Engine` contract (`nextsycl-llm`).
//! `kind()` is its registry entry. Its own kernels are in `kernels/llm/glm5next/`.

pub mod copy;
pub mod echo;
pub mod engine;
pub mod ffi;
pub mod model;
pub mod ops;
pub mod standin;
pub mod standin_fit;
pub mod sti;
pub mod tools;

use std::any::Any;
use std::sync::Arc;

use nextsycl_gguf::Gguf;
use nextsycl_llm::{At, EngineOption};
use nextsycl_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, ExpertStats, GpuInfo, LoadOptions, Result, Sampler,
                 Session, SessionState, Tap};

/// The silo's name (`kernels/llm/glm5next/silo`, dist/silo/libnextsycl-glm5next.so)
pub const ARCH: &str = "glm5next";

/// The model description's errors (a file's layout against what the engine needs)
#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

impl From<nextsycl_gguf::Error> for Error {
    fn from(e: nextsycl_gguf::Error) -> Error {
        Error(e.0)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Error {
        Error(s.into())
    }
}

pub type ModelResult<T> = std::result::Result<T, Error>;

/// The options it takes (`--opt-NAME`; each sets the variable named, which the engine reads at load)
pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "kv", env: "NS_KV", value: "q8|f16", help: "the latent cache's exact type with kv-quant off (default q8)", at: At::Load },
    EngineOption { name: "kv-quant", env: "NS_KV_QUANT", value: "off|tq8|tq6|tq4|tqNiL", help: "the MLA latent caches as TurboQuant rows of N bits (default off: production's q8 latents) (the silo's kernels; crates/kvquant, docs/kv-quant.md) or NS_KV's exact rows (off); iL: the indexer's pooled keys through an L-bit row's round trip", at: At::Load },
    EngineOption { name: "kv-layers", env: "NS_GLM_KV_LAYERS", value: "L=off|tqN,..", help: "per-layer latent widths over kv-quant (MLA layer numbers, 45 the MTP block's; off: that layer's exact rows)", at: At::Load },
    EngineOption { name: "prefill-chunk", env: "NS_PREFILL_CHUNK", value: "TOKENS", help: "a prompt chunk's tokens", at: At::Load },
    EngineOption { name: "pipeline", env: "NS_PIPELINE", value: "0|1", help: "a long prompt's chunks pipelined over two GPUs (default 1)", at: At::Load },
    EngineOption { name: "drafts", env: "NS_DRAFTS", value: "1|2|3", help: "drafts a verify pass checks at most", at: At::Load },
    EngineOption { name: "echo", env: "NS_GLM_ECHO", value: "0|1", help: "with the draft block: copy drafts - a chain of guesses that follows an earlier copy of the text in the conversation (an edited file, a quoted passage), verified in one pass of up to 8 rows when it is expected to keep more tokens a millisecond than the draft block (the same tokens either way); default 1", at: At::Load },
    EngineOption { name: "mtp-stop", env: "NS_MTP_STOP", value: "P,Q", help: "greedy drafts kept while the draft block's top-1 p >= P and the running product of (0.25 + 0.75 p) >= Q (default 0.7,0.6; 0,0: all)", at: At::Load },
    EngineOption { name: "mtp-gate", env: "NS_MTP_GATE", value: "G", help: "greedy: a draft only after a token the main model gave top-1 p >= G (else the draft block writes its cache alone; default 0: always)", at: At::Load },
    EngineOption { name: "mtp-vocab", env: "NS_MTP_VOCAB", value: "N", help: "the draft head on ids below N + the control tokens (0: the whole head; a session past 10% outside drafts with the whole head)", at: At::Load },
    EngineOption { name: "ngram", env: "NS_NGRAM", value: "K", help: "up to K tokens drafted from the context's repeats (0: the draft block)", at: At::Load },
    EngineOption { name: "spec-sampling", env: "NS_SPEC_SAMPLING", value: "0|1", help: "speculative sampling at a temperature (0: argmax drafts)", at: At::Load },
    EngineOption { name: "spec-draft-temp", env: "NS_SPEC_DRAFT_TEMP", value: "X", help: "the draft distribution's temperature relative to the request's", at: At::Load },
    EngineOption { name: "prefetch", env: "NS_PREFETCH", value: "N", help: "experts swapped in ahead of their layer (default 8; 0 none)", at: At::Load },
    EngineOption { name: "lend", env: "NS_LEND", value: "0|1", help: "the prompt arena holds experts while no chunk needs it (default 1)", at: At::Load },
    EngineOption { name: "expert-profile", env: "NS_EXPERT_PROFILE", value: "FILE", help: "which experts fill VRAM first", at: At::Load },
    EngineOption { name: "arena-mib", env: "NS_ARENA_MIB", value: "MIB", help: "the prompt path's temporaries", at: At::Load },
    EngineOption { name: "kda-fb-fuse", env: "NS_KDA_FB_FUSE", value: "0|1", help: "a KDA layer's f_b and g_b products (IQ4_NL) in one launch, quantization included (default 1)", at: At::Load },
    EngineOption { name: "kda-multi", env: "NS_KDA_MULTI", value: "0|1", help: "a KDA layer's six input products in one launch (default 1)", at: At::Load },
    EngineOption { name: "moe-shared-first", env: "NS_MOE_SHARED_FIRST", value: "0|1|2", help: "decode's router read-back: 1 one copy to pinned memory with the shared expert queued behind it (default), 2 one blocking read, 0 two blocking reads and the shared expert after the pick", at: At::Load },
    EngineOption { name: "glm-moe-fuseq", env: "NS_GLM_MOE_FUSEQ", value: "0|1", help: "decode's expert gate | up with the SwiGLU's q8_1 quantization in one launch (default 0)", at: At::Load },
];

/// This engine's registry entry
pub fn kind() -> EngineKind {
    EngineKind { archs: &["glm5-next", "glm5next"], name: "GLM-5.3-Flash (KDA + MLA with a DSA indexer, 288 experts or a REAP-pruned 144, MTP)", load, info: tools::info,
                 kernels: Some(tools::kernels), chat: nextsycl_tok::glm_chat, options: OPTIONS, prepare: None }
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<nextsycl_core::Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(engine::Glm::load(f, gpus, o.expert_bytes, o.mirror_bytes, o.draft, o.kv, log)?))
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
    fn lookup_drafts(&self) -> (u64, u64) {
        (self.ng_drafted, self.ng_accepted)
    }
    fn set_context(&mut self, tokens: &[u32]) {
        engine::Decoder::set_context(self, tokens)
    }
    fn pending(&mut self) -> Option<u32> {
        engine::Decoder::pending(self)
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

impl Engine for engine::Glm<'_> {
    fn arch(&self) -> &'static str {
        "glm5-next"
    }
    fn load_seconds(&self) -> f64 {
        self.load_seconds
    }
    fn load_bytes(&self) -> u64 {
        self.load_bytes
    }
    fn has_draft(&self) -> bool {
        self.mtp.is_some()
    }
    fn prefill_chunk(&self) -> usize {
        engine::prefill_chunk()
    }
    fn max_verify(&self) -> usize {
        // a session keeps a snapshot for each draft: NS_DRAFTS=2 or NS_NGRAM=K widen it (up to MAX_VERIFY); copy drafts'
        // wide passes go past them (NS_GLM_ECHO_ROWS)
        (engine::max_drafts() + 1).min(engine::MAX_VERIFY).max(self.echo_rows)
    }
    fn cache_fingerprint(&self) -> String {
        // nsck2: the indexer ring of 8 slots (nsck1's 4 restore wrong)
        // kv: `q8` / `f16` alone with exact caches (as before NS_KV_QUANT: those checkpoints stay readable), else with
        // the TurboQuant setting and any per-layer widths
        format!("glm5-next kv={} mtp={} nsck2", engine::kv_tag(), self.mtp.is_some())
    }

    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(engine::Glm::session(self, max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        engine::Glm::reset_session(self, sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        engine::Glm::copy_session(self, sess_mut(dst)?, sess(src)?)
    }

    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        engine::Glm::feed(self, sess_mut(s)?, tokens, tap)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        engine::Glm::feed_until(self, sess_mut(s)?, tokens, stop, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        engine::Glm::forward(self, sess_mut(s)?, tokens, tap)
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        engine::Glm::forward_rows(self, sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        engine::Glm::rollback(self, sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut own: Vec<&mut engine::Session> = sessions.iter_mut().map(|s| sess_mut(s)).collect::<Result<_>>()?;
        engine::Glm::forward_batch(self, &mut own, tokens, tap)
    }

    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(engine::Glm::decoder(self, logits, draft))
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(engine::Glm::decoder_after(self, next, draft))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<engine::Decoder>().ok_or_else(|| nextsycl_core::Error("a decoder of another engine".into()))?;
        engine::Glm::step(self, sess_mut(s)?, d, smp, tap)
    }

    fn save(&self, s: &Session) -> Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Glm::save(self, sess(s)?)?))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<engine::Checkpoint>().ok_or_else(|| nextsycl_core::Error("a checkpoint of another engine".into()))?;
        engine::Glm::restore(self, sess_mut(s)?, ck)
    }
    fn read_checkpoint(&self, mut r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Checkpoint::read_from(&mut r)?))
    }
    fn checkpoint_bytes(&self, s: &Session) -> Option<usize> {
        sess(s).ok().map(|x| engine::Glm::checkpoint_bytes(self, x))
    }

    fn capture_attention(&self, on: bool) {
        engine::Glm::capture_attention(self, on)
    }
    fn take_attention(&self) -> Option<Vec<f32>> {
        engine::Glm::take_attention(self)
    }

    fn gpu_info(&self) -> Vec<GpuInfo> {
        engine::Glm::gpu_info(self)
    }
    fn expert_stats(&self) -> ExpertStats {
        let (vram_hits, swapped_in, from_host, read_direct, prefetched, prefetch_used) = engine::Glm::expert_stats(self);
        ExpertStats { vram_hits, swapped_in, from_host, read_direct, prefetched, prefetch_used }
    }
    fn hold_arena(&self, on: bool) {
        engine::Glm::hold_arena(self, on)
    }
    fn save_profile(&self, path: &std::path::Path) -> std::io::Result<usize> {
        engine::Glm::save_expert_profile(self, path)
    }
    fn report(&self, tokens: usize) -> Vec<String> {
        let mut v = Vec::new();
        if self.echo_rows >= 2 {
            let (st, d, a) = self.copy_counts();
            v.push(format!("[copy drafts: {a} of {d} accepted, {st} copy steps]"));
        }
        for (name, secs, calls) in engine::Glm::profile(self) {
            v.push(format!("[profile {name:<34} {secs:>7.2} s  {calls:>6} calls  {:>8.2} ms/token]", secs * 1000.0 / (tokens + 1) as f64));
        }
        v.push(format!("[host waited {:.2} s for the routers' logits, chose the experts in {:.2} s]",
                       engine::ROUTER_WAIT_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
                       engine::ROUTE_HOST_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9));
        if std::env::var_os("NS_GLM_STANDIN").is_some_and(|v| !v.is_empty()) {
            v.push(sti::report());
        }
        for (i, (peak, spills)) in engine::Glm::arena_peaks(self).iter().enumerate() {
            v.push(format!("[arena {i}: peak {:.2} GiB, {spills} request(s) past it]", *peak as f64 / (1u64 << 30) as f64));
        }
        v
    }
}
