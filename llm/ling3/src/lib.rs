//! Ling-3.1 / 3.3-flash (`bailingmoe3`): its model description (`model`: the geometry from the metadata, every tensor by
//! role) and its engine (`engine`: the forward pass with Kimi Delta Attention and gated MLA, the routed experts kept in
//! VRAM / pinned host memory or read from the file, the sessions and checkpoints), behind the runtime's `Engine`
//! contract (`nextsycl-llm`). `kind()` is its registry entry. Its own kernels are in `kernels/llm/ling3/`; the
//! dequantization, GEMMs, norms and the KDA steps are the glm5next engine's generic kernels, the MLA steps the deepseek2
//! engine's, in the same library; Ling-3.3's indexer runs GLM-5.3's pooling, scores and top-k. Ling-3.3's pictures
//! (`vision`: the ling3vl tower beside the model, its cells' M-RoPE positions) run Qwen3-VL's tower kernels and this
//! engine's own rotations (`kernels/llm/ling3/l3v.h`). docs/ports/ling3.md, docs/ports/ling33.md and
//! docs/ports/ling33-vision.md have the notes.

mod copy;
pub mod echo;
pub mod engine;
mod ffi;
pub mod model;
pub mod plan;
mod store;
pub mod vision;

use std::any::Any;
use std::sync::Arc;

use nextsycl_gguf::Gguf;
use nextsycl_llm::{At, EngineOption};
use nextsycl_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState, Tap};

/// The architecture this engine is, and the silo's name
pub const ARCH: &str = "ling3";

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
    EngineOption { name: "chunk", env: "NS_L3_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default: the largest the cards hold, at most 4096 - every pass streams the experts that are off the cards about once; 8192 reads long prompts faster but keeps fewer experts on the cards)", at: At::Load },
    EngineOption { name: "vram-gib", env: "NS_L3_VRAM_GIB", value: "GIB", help: "VRAM a card may fill with kept experts (default: what is free after the arena, the sessions' states and a spare)", at: At::Load },
    EngineOption { name: "pin-gib", env: "NS_L3_PIN_GIB", value: "GIB", help: "pinned host memory, in all, for more kept experts (default: what is available less 16, at most 40)", at: At::Load },
    EngineOption { name: "cache-gib", env: "NS_L3_CACHE_GIB", value: "GIB", help: "the warm tier: experts read through the page cache at load, at most this (default: what is available less the margin)", at: At::Load },
    EngineOption { name: "split", env: "NS_L3_SPLIT", value: "LAYERS", help: "with two GPUs, the layers on the first - the one that computes less (default: 40%)", at: At::Load },
    EngineOption { name: "direct", env: "NS_L3_DIRECT", value: "0|1", help: "1: O_DIRECT for every expert read; 0: never; default: the warm tier through the page cache, the rest O_DIRECT", at: At::Load },
    EngineOption { name: "dynamic", env: "NS_L3_DYNAMIC", value: "0|1", help: "0: the experts stay where the load put them; by default decode keeps each layer's most recently used experts in VRAM and the next in pinned memory", at: At::Load },
    EngineOption { name: "groups", env: "NS_L3_GROUPS", value: "0|1", help: "0: routing without the expert groups (the best 8 of all 512); default: the file's group-limited routing, as llama.cpp runs it", at: At::Load },
    EngineOption { name: "ahead", env: "NS_L3_AHEAD", value: "K", help: "decode: the next layer's routing guessed on the card and its best K guessed experts that are in the file read ahead (default 8; 0 = none, at most 12)", at: At::Load },
    EngineOption { name: "draft", env: "NS_L3_DRAFT", value: "FILE", help: "Ling-3.3's DSpark drafter (dspark-Ling-3.3-flash-*.gguf) on the last card: decode steps verify [token, drafts] in one pass, the same text as without (default: none)", at: At::Load },
    EngineOption { name: "drafts", env: "NS_L3_DRAFTS", value: "K", help: "with the drafter: drafts a step at most (up to its block of 5; default 4; 0: loaded and fed, no drafts)", at: At::Load },
    EngineOption { name: "echo", env: "NS_L3_ECHO", value: "0|1", help: "copy drafts: a chain of guesses that follows an earlier copy of the text in the conversation (an edited file, a quoted passage), verified in one pass when the planner expects it to keep more tokens a millisecond than the other path (the drafter's steps, or plain decode); the same text either way (default 0)", at: At::Load },
    EngineOption { name: "echo-rows", env: "NS_L3_ECHO_ROWS", value: "N", help: "with copy drafts: a copy chain's verify pass at most (2-8 rows, default 5: the drafter's widest; the KDA snapshots are shared)", at: At::Load },
    EngineOption { name: "draft-pmin", env: "NS_L3_DRAFT_PMIN", value: "P", help: "with the drafter: its confidence head's bar - a draft predicted under it, and those after it, are not drafted (default 0.7; 0: always NS_L3_DRAFTS)", at: At::Load },
];

/// This engine's registry entry
pub fn kind() -> EngineKind {
    EngineKind { archs: &["bailingmoe3"], name: "Ling-3.1 / 3.3-flash (Kimi Delta Attention + gated MLA 7:1, 512 experts + 1 shared; 3.3's sparse attention)", load, info, kernels: Some(engine::kernels),
                 chat: nextsycl_tok::bailing_chat, options: OPTIONS, prepare: None }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = model::Geometry::from_gguf(f).map_err(|e| e.0)?;
    g.check(f).map_err(|e| e.0)?;
    let mla = (0..g.n_layer).filter(|l| g.is_mla(*l)).count();
    let idx = match &g.idx {
        Some(ix) => format!("; the MLA layers' indexer: {} heads of {}, the best {} pools of {} a row, rotated halves {}", ix.heads, ix.dim, ix.pools(), ix.kpool, g.rope_halves),
        None => String::new(),
    };
    Ok(format!("bailingmoe3: {} layers of {} ({} KDA, {} gated MLA; {} dense, {} MoE: {} of {} experts of {} in {} groups ({} used) and a shared one), {} heads; KDA heads of {}, \
                conv {}; MLA q rank {}, latent {} + {} rotated, rope {}; {} MTP block(s), vocabulary {}{idx}",
               g.n_layer, g.n_embd, g.n_layer as usize - mla, mla, g.n_dense, g.n_layer - g.n_dense, g.n_expert_used, g.n_expert, g.n_ff_expert, g.n_group, g.n_group_used, g.n_head,
               g.kda_dim, g.conv, g.q_lora, g.kv_lora, g.n_rot, g.rope_base, g.n_nextn, g.n_vocab))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<nextsycl_core::Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(engine::Ling::load(f, gpus, o, log)?))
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
    /// copy drafts (NS_L3_ECHO): verified, accepted (of drafts())
    fn lookup_drafts(&self) -> (u64, u64) {
        engine::Decoder::copy_drafts(self)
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

impl Engine for engine::Ling<'_> {
    fn arch(&self) -> &'static str {
        "bailingmoe3"
    }
    fn load_seconds(&self) -> f64 {
        self.load_seconds
    }
    fn load_bytes(&self) -> u64 {
        self.load_bytes
    }
    fn has_draft(&self) -> bool {
        self.has_drafter()
    }
    fn prefill_chunk(&self) -> usize {
        self.chunk
    }
    fn max_verify(&self) -> usize {
        engine::Ling::max_verify(self)
    }
    fn cache_fingerprint(&self) -> String {
        // Ling-3.3's checkpoints carry the indexer's ring and pooled keys, with the drafter its rings
        let base = if self.g.idx.is_some() { "bailingmoe3 kda=f32 mla=f16 idx=f32 ling3ck2" } else { "bailingmoe3 kda=f32 mla=f16 ling3ck1" };
        if self.has_drafter() { format!("{base} dspark=f16") } else { base.to_string() }
    }

    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(engine::Ling::session(self, max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        engine::Ling::reset_session(self, sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        engine::Ling::copy_session(self, sess_mut(dst)?, sess(src)?)
    }

    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::Ling::feed_until(self, sess_mut(s)?, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        engine::Ling::feed_until(self, sess_mut(s)?, tokens, stop, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::Ling::forward_rows(self, sess_mut(s)?, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        engine::Ling::forward_rows(self, sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        engine::Ling::rollback(self, sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut own: Vec<&mut engine::Session> = sessions.iter_mut().map(|s| sess_mut(s)).collect::<Result<_>>()?;
        engine::Ling::forward_batch(self, &mut own, tokens, tap)
    }

    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(engine::Ling::decoder(self, engine::Decoder::new(logits), draft))
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(engine::Ling::decoder(self, engine::Decoder::after(next), draft))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<engine::Decoder>().ok_or_else(|| nextsycl_core::Error("a decoder of another engine".into()))?;
        engine::Ling::step(self, sess_mut(s)?, d, smp, tap)
    }

    fn save(&self, s: &Session) -> Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Ling::save(self, sess(s)?)?))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<engine::Checkpoint>().ok_or_else(|| nextsycl_core::Error("a checkpoint of another engine".into()))?;
        engine::Ling::restore(self, sess_mut(s)?, ck)
    }
    fn read_checkpoint(&self, mut r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Checkpoint::read_from(&mut r)?))
    }
    fn checkpoint_bytes(&self, s: &Session) -> Option<usize> {
        sess(s).ok().map(|s| engine::Ling::checkpoint_bytes(self, s))
    }

    fn gpu_info(&self) -> Vec<GpuInfo> {
        engine::Ling::gpu_info(self)
    }
    fn expert_stats(&self) -> nextsycl_llm::ExpertStats {
        engine::Ling::expert_stats(self)
    }
    fn save_profile(&self, path: &std::path::Path) -> std::io::Result<usize> {
        engine::Ling::save_expert_profile(self, path)
    }
    fn image_marker(&self) -> Option<&str> {
        self.vision().map(|v| v.marker.as_str())
    }
    fn image_tokens(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        self.vision().ok_or_else(|| nextsycl_core::Error("no vision tower (NS_L3_VISION: the model's mmproj file)".into()))?.tokens(bytes)
    }
    fn report(&self, _tokens: usize) -> Vec<String> {
        self.profile_lines()
    }
}
