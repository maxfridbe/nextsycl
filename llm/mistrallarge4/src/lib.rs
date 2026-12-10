//! Mistral-Large-4 (`mistral-large4`): its model description (`model`: the geometry from the metadata, every tensor by
//! role, checked), its memory plan (`plan`) and its engine (`engine`: MLA with NoPE layers and a shared latent cache,
//! scalable softmax, the DSA lightning indexer, 4 of 128 experts kept in VRAM / pinned host memory or read from the file,
//! the sessions and checkpoints), behind the runtime's `Engine` contract (`nextsycl-llm`). `kind()` is its registry
//! entry. Its own kernels are in `kernels/llm/mistrallarge4/` (its silo in `silo/`); the dequantization, GEMMs, norms
//! and decode products are the glm5next engine's generic kernels, IQ1_S the deepseek2 engine's, the MoE plumbing the
//! ling3 engine's, in the same library. docs/ports/mistral-large-4.md has the notes.

pub mod engine;
mod ffi;
pub mod model;
pub mod plan;
mod store;

use std::any::Any;
use std::sync::Arc;

use nextsycl_gguf::Gguf;
use nextsycl_llm::{At, EngineOption};
use nextsycl_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState, Tap};

/// The architecture this engine is, and the silo's name
pub const ARCH: &str = "mistrallarge4";

/// The model description's errors (a file's layout against what the engine needs)
#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

pub type ModelResult<T> = std::result::Result<T, Error>;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "chunk", env: "NS_ML4_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default: the largest the cards hold, at most 8192 - every pass streams the experts that are off the cards about once)", at: At::Load },
    EngineOption { name: "vram-gib", env: "NS_ML4_VRAM_GIB", value: "GIB", help: "VRAM a card may fill with kept experts (default: what is free after the arena, the sessions' caches and a spare)", at: At::Load },
    EngineOption { name: "pin-gib", env: "NS_ML4_PIN_GIB", value: "GIB", help: "pinned host memory, in all, for more kept experts (default: what is available less 16, at most 40)", at: At::Load },
    EngineOption { name: "cache-gib", env: "NS_ML4_CACHE_GIB", value: "GIB", help: "the warm tier: experts read through the page cache at load, at most this (default: what is available less the margin)", at: At::Load },
    EngineOption { name: "split", env: "NS_ML4_SPLIT", value: "LAYERS", help: "with two GPUs, the layers on the first - the one that computes less (default: 40%, moved down to a layer that keeps its kv source and indexer selection on its card)", at: At::Load },
    EngineOption { name: "direct", env: "NS_ML4_DIRECT", value: "0|1", help: "1: O_DIRECT for every expert read; 0: never; default: the warm tier through the page cache, the rest O_DIRECT", at: At::Load },
    EngineOption { name: "dynamic", env: "NS_ML4_DYNAMIC", value: "0|1", help: "0: the experts stay where the load put them; by default decode keeps each layer's most recently used experts in VRAM and the next in pinned memory", at: At::Load },
    EngineOption { name: "ahead", env: "NS_ML4_AHEAD", value: "K", help: "decode: the next layer's routing guessed on the card and its best K guessed experts that are in the file read ahead as guesses, a few pieces deep behind the wanted reads (default 4; 0 = none; at most 12)", at: At::Load },
    EngineOption { name: "piece-copy", env: "NS_ML4_PIECE_COPY", value: "0|1", help: "1 (default): a file-read expert's pieces copied into VRAM each as it lands (the copy beside the drive); 0: the whole expert after its last piece", at: At::Load },
    EngineOption { name: "extra-gib", env: "NS_ML4_EXTRA_GIB", value: "GIB", help: "decode: up to this much more VRAM than the prompt arena's for recency places, while each card keeps 1.75 GiB free (default 0)", at: At::Load },
    EngineOption { name: "readers", env: "NS_ML4_READERS", value: "N", help: "threads that read experts' pieces from the file (default 32)", at: At::Load },
    EngineOption { name: "splitread", env: "NS_ML4_SPLITREAD", value: "N", help: "pieces a matrix of a file expert is read in at once (default 4)", at: At::Load },
    EngineOption { name: "piece-align", env: "NS_ML4_PIECE_ALIGN", value: "BYTES", help: "cut a matrix's read pieces at multiples of this in the file (default 0: equal pieces from the matrix's start; e.g. 65536)", at: At::Load },
    EngineOption { name: "ahead-conf", env: "NS_ML4_AHEAD_CONF", value: "W", help: "read ahead only guessed experts whose guessed routing weight is at least W (default 0: the best K); with NS_ML4_AHEAD", at: At::Load },
    EngineOption { name: "ahead-margin", env: "NS_ML4_AHEAD_MARGIN", value: "M", help: "read ahead only a guessed expert whose weight leads the next guessed pick's by at least M (default 0)", at: At::Load },
    EngineOption { name: "ahead-auto", env: "NS_ML4_AHEAD_AUTO", value: "PERCENT", help: "read-ahead pauses for 16 tokens when under this share of a window of guesses was used (default 0: never)", at: At::Load },
    EngineOption { name: "ahead-defer", env: "NS_ML4_AHEAD_DEFER", value: "0|1", help: "with NS_ML4_AHEAD: 1: the next layer's guesses wait until this layer's own reads are in; 0 (default): queued at once", at: At::Load },
    EngineOption { name: "ahead-qd", env: "NS_ML4_AHEAD_QD", value: "N", help: "with NS_ML4_AHEAD: guessed pieces in flight at most (default 4; 0: no limit); wanted reads always go first", at: At::Load },
    EngineOption { name: "ahead-src", env: "NS_ML4_AHEAD_SRC", value: "res|sh", help: "with NS_ML4_AHEAD: the guess from this layer's residual (default) or from the residual plus its shared expert's output (sh)", at: At::Load },
    EngineOption { name: "dsa", env: "NS_ML4_DSA", value: "0|1", help: "0: every row attends to all its positions (the indexer's keys still kept); default: past the file's top_k (2048) positions the indexer's selection, as llama.cpp", at: At::Load },
    EngineOption { name: "fuse", env: "NS_ML4_FUSE", value: "0|1", help: "0: decode's shared expert and dense FFN as the plain launches; default (with the silo): gate | up in one launch, SwiGLU with its quantization", at: At::Load },
    EngineOption { name: "silo-route", env: "NS_ML4_SILO_ROUTE", value: "0|1", help: "0: the router's logits read back and routed on the host; default (with the silo): routed on the card, the picks read back", at: At::Load },
];

/// This engine's registry entry
pub fn kind() -> EngineKind {
    EngineKind { archs: &["mistral-large4"], name: "Mistral-Large-4 (MLA with NoPE layers and DSA, 4 of 128 experts + 1 shared, streamed)", load, info, kernels: None,
                 chat: nextsycl_tok::mistral_chat, options: OPTIONS, prepare: None }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = model::Geometry::from_gguf(f).map_err(|e| e.0)?;
    g.check(f).map_err(|e| e.0)?;
    let nope = g.rope.iter().filter(|r| !**r).count();
    let shared_kv = (0..g.n_layer as usize).filter(|l| !g.has_kv(*l)).count();
    let full = g.idx_full.iter().filter(|x| **x).count();
    Ok(format!("mistral-large4: {} layers of {} ({} dense, {} MoE: {} of {} experts of {} and {} shared), {} heads of {} (MLA latent {}, {} rotated on {} layers, {} NoPE of which {} read another layer's cache), \
                YaRN 1/{:.0} over {}, DSA indexer {} x {} top {} on {} layers, soft cap {}, vocabulary {}",
               g.n_layer, g.n_embd, g.n_dense, g.n_layer - g.n_dense, g.n_expert_used, g.n_expert, g.n_ff_expert, g.n_shared, g.n_head, g.q_head, g.kv_lora, g.n_rot,
               g.n_layer as usize - nope, nope, shared_kv, 1.0 / g.freq_scale, g.n_ctx_orig, g.idx_heads, g.idx_dim, g.idx_topk, full, g.softcap, g.n_vocab))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<nextsycl_core::Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(engine::MistralLarge4::load(f, gpus, o, log)?))
}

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

impl Engine for engine::MistralLarge4<'_> {
    fn arch(&self) -> &'static str {
        "mistral-large4"
    }
    fn load_seconds(&self) -> f64 {
        self.load_seconds
    }
    fn load_bytes(&self) -> u64 {
        self.load_bytes
    }
    fn has_draft(&self) -> bool {
        false
    }
    fn prefill_chunk(&self) -> usize {
        self.chunk
    }
    fn max_verify(&self) -> usize {
        2
    }
    fn cache_fingerprint(&self) -> String {
        "mistral-large4 mla=f16 idx=f16 ml4ck1".to_string()
    }

    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(engine::MistralLarge4::session(self, max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        engine::MistralLarge4::reset_session(self, sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        engine::MistralLarge4::copy_session(self, sess_mut(dst)?, sess(src)?)
    }

    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::MistralLarge4::feed_until(self, sess_mut(s)?, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        engine::MistralLarge4::feed_until(self, sess_mut(s)?, tokens, stop, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::MistralLarge4::forward_rows(self, sess_mut(s)?, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        engine::MistralLarge4::forward_rows(self, sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        engine::MistralLarge4::rollback(self, sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut own: Vec<&mut engine::Session> = sessions.iter_mut().map(|s| sess_mut(s)).collect::<Result<_>>()?;
        engine::MistralLarge4::forward_batch(self, &mut own, tokens, tap)
    }

    fn decoder(&self, logits: Vec<f32>, _draft: bool) -> Decoder {
        Decoder::new(engine::Decoder::new(logits))
    }
    fn decoder_after(&self, next: u32, _draft: bool) -> Decoder {
        Decoder::new(engine::Decoder::after(next))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<engine::Decoder>().ok_or_else(|| nextsycl_core::Error("a decoder of another engine".into()))?;
        engine::MistralLarge4::step(self, sess_mut(s)?, d, smp, tap)
    }

    fn save(&self, s: &Session) -> Result<Checkpoint> {
        Ok(Checkpoint::new(engine::MistralLarge4::save(self, sess(s)?)?))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<engine::Checkpoint>().ok_or_else(|| nextsycl_core::Error("a checkpoint of another engine".into()))?;
        engine::MistralLarge4::restore(self, sess_mut(s)?, ck)
    }
    fn read_checkpoint(&self, mut r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Checkpoint::read_from(&mut r)?))
    }

    fn gpu_info(&self) -> Vec<GpuInfo> {
        engine::MistralLarge4::gpu_info(self)
    }
    fn expert_stats(&self) -> nextsycl_llm::ExpertStats {
        engine::MistralLarge4::expert_stats(self)
    }
    fn save_profile(&self, path: &std::path::Path) -> std::io::Result<usize> {
        engine::MistralLarge4::save_expert_profile(self, path)
    }
    fn report(&self, _tokens: usize) -> Vec<String> {
        self.profile_lines()
    }
}
