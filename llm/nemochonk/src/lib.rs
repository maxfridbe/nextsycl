//! NemoChonk (`nemochonk`: Mistral 5 Nano Preview, NemoChonk-Nano-95B-A7B): its geometry from the file's metadata and
//! its engine (`engine`: three hyper-connection streams, gated delta-product layers, MQA attention with a DSA indexer,
//! dense and latent-MoE feed-forwards; the sessions and checkpoints), behind the runtime's `Engine` contract
//! (`nextsycl-llm`). `kind()` is its registry entry. Its own kernels are in `kernels/llm/nemochonk/`, its silo (the
//! Q3_K / MXFP4 products the shared kernels lack) in `kernels/llm/nemochonk/silo/`; the products from the stored blocks,
//! the norms and the MoE combine are the glm5next engine's generic kernels in the same library.

pub mod copy;
pub mod echo;
pub mod engine;
mod ffi;
pub mod vision;

use std::any::Any;
use std::sync::Arc;

use nextsycl_gguf::Gguf;
use nextsycl_llm::{At, EngineOption};
use nextsycl_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState,
                   Tap};

pub const ARCH: &str = "nemochonk";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "chunk", env: "NS_NC_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default the largest of 2048, 1024, 512 that fits)", at: At::Load },
    EngineOption { name: "drafts", env: "NS_NC_DRAFTS", value: "N", help: "tokens drafted a step with the MTP block, when the file has one (default 2, at most 7; 0: none)", at: At::Load },
    EngineOption { name: "mtp", env: "NS_NC_MTP", value: "FILE|0", help: "a GGUF of the same model whose MTP block drafts for a file without one (the stock MXFP4_MOE file's blk.40 for the uncensored files; unset or 0: none)", at: At::Load },
    EngineOption { name: "kv", env: "NS_NC_KV", value: "auto|dev|host", help: "where a session's attention keys and values live: VRAM, or past what fits there pinned host memory (auto: the second only for a session that does not fit)", at: At::Load },
    EngineOption { name: "kv-stage-mib", env: "NS_NC_KV_STAGE_MIB", value: "MIB", help: "a GPU's stage for a long session's host-tier keys and values a prompt pass picked (default 256)", at: At::Load },
    EngineOption { name: "vision", env: "NS_NC_VISION", value: "FILE|0", help: "the vision tower's mmproj GGUF (clip.projector_type pixtral): pictures in chat (unset or 0: none)", at: At::Load },
    EngineOption { name: "vision-pin", env: "NS_NC_VISION_PIN", value: "0|1", help: "the vision tower's matrices in pinned host memory from the load (default 1; 0: read from the file for each picture)", at: At::Load },
    EngineOption { name: "kv-quant", env: "NS_KV_QUANT", value: "off|tq4|tq3|tq2|kNvM[iL]", help: "the attention caches as TurboQuant rows (keys / values / indexer keys at N / M / L bits; crates/kvquant, docs/kv-quant.md) or exact halves (off)", at: At::Load },
    EngineOption { name: "echo", env: "NS_NC_ECHO", value: "0|1", help: "copy drafts: the continuation of a span the answer repeats from the conversation (an edited file, a quote) verified as drafts, beside the MTP block's or alone (default 1; 0 off)", at: At::Load },
    EngineOption { name: "echo-rows", env: "NS_NC_ECHO_ROWS", value: "N", help: "the most rows a copy chain's verify pass has (default 32; past 8 the decode products take 8 rows at a time)", at: At::Load },
    EngineOption { name: "kv-reserve-gib", env: "NS_NC_KV_RESERVE_GIB", value: "GIB", help: "VRAM a long (two-tier) session leaves free for the server's other sessions (default: what the other sessions the load was told of take on that GPU, at most 0.5)", at: At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "NemoChonk (hyper-connections + gated delta product + MQA/DSA + latent MoE: Mistral 5 Nano 95B-A7B)", load, info,
                 kernels: None, chat: nextsycl_tok::nemochonk_chat, options: OPTIONS, prepare: None }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    use engine::{Ffn, Mixer};
    let g = engine::Geometry::read(f)?;
    Ok(format!("{ARCH}: {} layers of {} over 3 streams ({} gated delta-product: {} heads, keys 128, values {}, {} updates a token; {} attention: {} heads of {} \
                on one key head, no positions, DSA top {} of {} indexer heads; {} latent MoE: {} of {} experts of {} in a latent of {} + a shared one; {} dense \
                of {}), vocabulary {}, context {}{}", g.layers, g.n_embd, g.count_mixer(Mixer::Gdp), g.gheads, g.gdv, g.updates, g.count_mixer(Mixer::Attn),
               g.heads, g.head, g.top_k, g.idx_heads, g.count_ffn(Ffn::Moe), g.used, g.experts, g.n_ff_exp, g.latent, g.count_ffn(Ffn::Dense), g.n_ff, g.vocab,
               g.ctx, if g.nextn > 0 { format!(", {} MTP block(s)", g.nextn) } else { String::new() }))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<nextsycl_core::Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(engine::NemoChonk::load(f, gpus, o.draft, o.kv, log)?))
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
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        engine::Checkpoint::write_to(self, w)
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

impl Engine for engine::NemoChonk<'_> {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn load_seconds(&self) -> f64 {
        engine::NemoChonk::load_seconds(self)
    }
    fn load_bytes(&self) -> u64 {
        engine::NemoChonk::load_bytes(self)
    }
    fn has_draft(&self) -> bool {
        engine::NemoChonk::has_draft(self)
    }
    fn prefill_chunk(&self) -> usize {
        engine::NemoChonk::prefill_chunk(self)
    }
    fn max_verify(&self) -> usize {
        engine::NemoChonk::max_verify(self)
    }
    fn cache_fingerprint(&self) -> String {
        // checkpoints hold the draft block's caches too when it is loaded
        // (exact caches keep the old string: their checkpoints stay readable; TurboQuant rows name their bits)
        let kv = match self.kvq {
            None => "f16-kv f16-idx".to_string(),
            Some(q) => format!("{q}-kv {}-idx", q.index.map_or("f16".to_string(), |b| format!("tq{b}"))),
        };
        if self.has_draft() { format!("nemochonk {kv} f32-gdp nsnck-1 mtp") } else { format!("nemochonk {kv} f32-gdp nsnck-1") }
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(engine::NemoChonk::session(self, max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        engine::NemoChonk::reset_session(self, sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let src = sess(src)?;
        engine::NemoChonk::copy_session(self, sess_mut(dst)?, src)
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::NemoChonk::feed_until(self, sess_mut(s)?, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        engine::NemoChonk::feed_until(self, sess_mut(s)?, tokens, stop, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::NemoChonk::forward_rows(self, sess_mut(s)?, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        engine::NemoChonk::forward_rows(self, sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        engine::NemoChonk::rollback(self, sess_mut(s)?, keep)
    }
    /// two conversations at once: a step each in turn, with its drafts (`forward_batch` is a pass each, without them)
    fn steps_together(&self) -> bool {
        true
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut own: Vec<&mut engine::Session> = Vec::with_capacity(sessions.len());
        for s in sessions.iter_mut() {
            own.push(s.get_mut().ok_or_else(|| nextsycl_core::Error("a session of another engine".into()))?);
        }
        engine::NemoChonk::forward_batch(self, &mut own, tokens, tap)
    }
    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(engine::Decoder::new(logits, draft))
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(engine::Decoder::after(next, draft))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<engine::Decoder>().ok_or_else(|| nextsycl_core::Error("a decoder of another engine".into()))?;
        engine::NemoChonk::step(self, sess_mut(s)?, d, smp, tap)
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        Ok(Checkpoint::new(engine::NemoChonk::save(self, sess(s)?)?))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<engine::Checkpoint>().ok_or_else(|| nextsycl_core::Error("a checkpoint of another engine".into()))?;
        engine::NemoChonk::restore(self, sess_mut(s)?, ck)
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Checkpoint::read_from(r)?))
    }
    fn image_marker(&self) -> Option<&str> {
        self.vision.as_ref().map(|_| vision::MARKER)
    }
    fn image_tokens(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        self.vision.as_ref().ok_or_else(|| nextsycl_core::Error("no vision tower (NS_NC_VISION: the mmproj file; the card sets it)".into()))?.tokens(bytes)
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        engine::NemoChonk::gpu_info(self)
    }
    fn report(&self, _tokens: usize) -> Vec<String> {
        engine::NemoChonk::profile_lines(self)
    }
}
