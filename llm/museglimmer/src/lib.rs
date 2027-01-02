//! Muse Glimmer 30B (`muse-glimmer`): its geometry from the file's metadata and its engine (`engine`: gated attention
//! over sliding windows and full layers, the dense SwiGLU, the post norms, the sessions and checkpoints), behind the
//! runtime's `Engine` contract (`nextsycl-llm`). `kind()` is its registry entry. Its own kernels are in
//! `kernels/llm/museglimmer/`; the products from the stored blocks and the norms are the glm5next engine's generic
//! kernels in the same library.

pub mod engine;
mod ffi;
mod odds;
pub mod requant;
mod tools;
pub mod tree;
pub mod vision;

use std::any::Any;
use std::sync::Arc;

use nextsycl_gguf::Gguf;
use nextsycl_llm::EngineOption;
use nextsycl_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState,
                   Tap};

pub const ARCH: &str = "muse-glimmer";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "draft", env: "NS_MG_DRAFT", value: "FILE", help: "the DFlash drafter's GGUF (default: the smallest dflash-*.gguf beside the model), or pack: the one a Basalt pack holds", at: nextsycl_llm::At::Load },
    EngineOption { name: "drafts", env: "NS_MG_DRAFTS", value: "N", help: "tokens drafted a step (default the drafter's block less one: 15; 0: none)", at: nextsycl_llm::At::Load },
    EngineOption { name: "kv-quant", env: "NS_KV_QUANT", value: "off|tq8|tq6|tq4|kNvM", help: "the full-attention layers' caches as TurboQuant rows (keys / values at N / M bits; crates/kvquant, docs/kv-quant.md) or exact halves (off)", at: nextsycl_llm::At::Load },
    EngineOption { name: "kv-exact", env: "NS_MG_KV_EXACT", value: "LAYERS", help: "full-attention layers (comma-separated layer numbers) whose caches stay exact halves under kv-quant (none: none; default the engine's DEFAULT_KV_EXACT)", at: nextsycl_llm::At::Load },
    EngineOption { name: "kv-center", env: "NS_MG_KV_CENTER", value: "FILE", help: "under kv-quant, the full-attention layers' keys less their calibrated means (float32 [full layers][kv heads][128]; tooling/kv-center.py) before they are quantized (exact for the attention: no sink)", at: nextsycl_llm::At::Load },
    EngineOption { name: "chunk", env: "NS_MG_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default 2048 when it fits beside the weights and a session, else 1024 or 512)", at: nextsycl_llm::At::Load },
    EngineOption { name: "tree", env: "NS_MG_TREE", value: "N", help: "draft trees: a step verifies up to N drafted nodes (2..32; default 16) built from DFlash2's selector lattice (and the echo), in one tree-attention pass, verified exactly (0 or 1: the drafts' one line)", at: nextsycl_llm::At::Load },
    EngineOption { name: "echo", env: "NS_MG_ECHO", value: "0|1", help: "the draft trees' echo: the conversation's earlier continuations of the last tokens as candidates (default 0)", at: nextsycl_llm::At::Load },
    EngineOption { name: "tree-floor", env: "NS_MG_TREE_FLOOR", value: "P", help: "a draft tree grows past 16 nodes only for nodes reached with at least this chance (default 0.02)", at: nextsycl_llm::At::Load },
    EngineOption { name: "echo-base", env: "NS_MG_ECHO_BASE", value: "B", help: "the echo's weight against the selector: 1 - B^(match length - 1) (default 0.7)", at: nextsycl_llm::At::Load },
    EngineOption { name: "tree-accept", env: "NS_MG_TREE_ACCEPT", value: "pq|match", help: "a draft tree at a temperature: a drawn child accepted with min(1, p/q) (pq, default) or the token drawn as plain sampling and matched (match)", at: nextsycl_llm::At::Load },
    EngineOption { name: "wide", env: "NS_MG_WIDE", value: "one|interleave|split", help: "a draft tree's 17..32 rows in the silo's products: one work-group all the rows, the weights read and decoded once (one, default), neighbouring work-groups each 16 sharing the weights through the cache (interleave), or two products of 16 (split); the same sums every way", at: nextsycl_llm::At::Load },
    EngineOption { name: "echo-mix", env: "NS_MG_ECHO_MIX", value: "blend|max", help: "the echo's token in a draft tree: blended into the selector's chances (blend, default; matches of 3+) or at the larger of its own chance by its match's length and the selector's (max; matches of 2+)", at: nextsycl_llm::At::Load },
    EngineOption { name: "echo-deep", env: "NS_MG_ECHO_DEEP", value: "K", help: "a step whose echo reaches past the drafter's rows with at least K nodes of a 32-node tree (a long copy of the context) verifies that tree (every child fixed), else the usual one (default 12; 0: off)", at: nextsycl_llm::At::Load },
    EngineOption { name: "plan", env: "NS_MG_PLAN", value: "soft|net", help: "who prices a draft tree's children: the selector's softmax (soft, default) or Sneo's fitted planner (net)", at: nextsycl_llm::At::Load },
    EngineOption { name: "tree-grow", env: "NS_MG_TREE_GROW", value: "A,B,C|off", help: "a draft tree grows past 8, 16 and 24 nodes only for a next node worth more than these (default with the planner 0.01,0.03,0.05; off: the tree-floor rule)", at: nextsycl_llm::At::Load },
    EngineOption { name: "sel-scale", env: "NS_MG_SEL_SCALE", value: "0|1", help: "the DFlash2 selector's logits through the target's multiplier and cap first (1; default 0: raw, as llama.cpp)", at: nextsycl_llm::At::Load },
    EngineOption { name: "nvfp4-silo", env: "NS_MGN", value: "0|1", help: "a Basalt NVFP4 pack (.basalt): its products from its own silo, kernels/llm/museglimmernvfp4 (1, default), or every matrix expanded to half for the shared GEMM (0: slow, the check)", at: nextsycl_llm::At::Load },
    EngineOption { name: "nvfp4-a8", env: "NS_MGN_A8", value: "0|1", help: "a Basalt NVFP4 pack: a prompt pass's products W8A8 - weights and activations in int8, a scale every 256 inputs (1, default) - or with exact half weights and half activations (0)", at: nextsycl_llm::At::Load },
    EngineOption { name: "nvfp4-attn", env: "NS_MGN_ATTN", value: "0|1", help: "a Basalt NVFP4 pack: a prompt pass's attention by the pack's silo (1, default: the keys and values unpacked a segment at a time, queries and sums in registers) or by the museglimmer silo (0)", at: nextsycl_llm::At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "Muse Glimmer (dense gated attention: sliding windows and full layers, SwiGLU, post norms: Muse-Glimmer-30B)", load, info,
                 kernels: Some(tools::kernels), chat: nextsycl_tok::muse_chat, options: OPTIONS, prepare: None }
}

/// Muse Glimmer 1.5 (`muse-glimmer.1.5` to the runtime: a `muse-glimmer` file carrying Meta's 1.5 chat template): the same
/// engine and geometry (1.5 keeps 1.0's layers, heads, windows, norms and cap; its context is 1,048,576), Meta's own
/// prompt (`nextsycl_tok::muse15_chat`: the numeric reasoning strength, the commentary channel), the DFlash2 drafter
/// (local convolutions and a candidate selector) and the vision tower (`vision.rs`, its mmproj beside the model)
pub fn kind_15() -> EngineKind {
    EngineKind { archs: &["muse-glimmer.1.5"], name: "Muse Glimmer 1.5 (the muse-glimmer engine; Meta's 1.5 prompt, the DFlash2 drafter, the vision tower)", load, info,
                 kernels: Some(tools::kernels), chat: nextsycl_tok::muse15_chat, options: OPTIONS, prepare: None }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = engine::Geometry::read(f)?;
    let windowed = g.swa.iter().filter(|s| **s).count();
    Ok(format!("{ARCH}: {} layers of {} ({windowed} over a window of {} with rotary positions at {}, {} full without), {} / {} heads of {}, \
                a dense SwiGLU of {}, logits x {} capped at {}, vocabulary {}, context {}", g.layers, g.n_embd, g.window, g.theta, g.layers - windowed,
               g.heads, g.heads_kv, g.head, g.n_ff, g.logit_scale, g.softcap, g.vocab, g.ctx))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<nextsycl_core::Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(engine::MuseGlimmer::load(f, gpus, o.kv, o.draft, log)?))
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

impl Engine for engine::MuseGlimmer<'_> {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn load_seconds(&self) -> f64 {
        engine::MuseGlimmer::load_seconds(self)
    }
    fn load_bytes(&self) -> u64 {
        engine::MuseGlimmer::load_bytes(self)
    }
    fn has_draft(&self) -> bool {
        engine::MuseGlimmer::has_draft(self)
    }
    fn prefill_chunk(&self) -> usize {
        engine::MuseGlimmer::prefill_chunk(self)
    }
    fn max_verify(&self) -> usize {
        engine::MuseGlimmer::max_verify(self)
    }
    fn cache_fingerprint(&self) -> String {
        // (exact caches keep the old string: their checkpoints stay readable; TurboQuant rows name their bits)
        let exact = engine::kv_exact_layers();
        let center = engine::kv_center_tag();
        let kv = self.kvq.map_or("f16-kv".to_string(), |q| if exact.is_empty() { format!("{q}{center}-kv") } else { format!("{q}{center}-kv-exact{exact:?}") });
        format!("museglimmer {kv} nsmg-2 chunk={}{}{}", self.prefill_chunk(), if self.has_draft() { " dflash" } else { "" }, self.pack_tag())
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(engine::MuseGlimmer::session(self, max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        engine::MuseGlimmer::reset_session(self, sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let src = sess(src)?;
        engine::MuseGlimmer::copy_session(self, sess_mut(dst)?, src)
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::MuseGlimmer::feed_until(self, sess_mut(s)?, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        engine::MuseGlimmer::feed_until(self, sess_mut(s)?, tokens, stop, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::MuseGlimmer::forward_rows(self, sess_mut(s)?, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        engine::MuseGlimmer::forward_rows(self, sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        engine::MuseGlimmer::rollback(self, sess_mut(s)?, keep)
    }
    fn tree_rows(&self, s: &mut Session, tokens: &[u32], parents: &[i32], tap: Tap) -> Option<Result<Vec<Vec<f32>>>> {
        Some(sess_mut(s).and_then(|s| engine::MuseGlimmer::tree_rows(self, s, tokens, parents, tap)))
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut own: Vec<&mut engine::Session> = Vec::with_capacity(sessions.len());
        for s in sessions.iter_mut() {
            own.push(s.get_mut().ok_or_else(|| nextsycl_core::Error("a session of another engine".into()))?);
        }
        engine::MuseGlimmer::forward_batch(self, &mut own, tokens, tap)
    }
    /// two conversations at once: a step each in turn, with its drafts (`forward_batch` is a pass each, without them)
    fn steps_together(&self) -> bool {
        true
    }
    fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder::new(engine::Decoder::new(logits, draft))
    }
    fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder::new(engine::Decoder::after(next, draft))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<engine::Decoder>().ok_or_else(|| nextsycl_core::Error("a decoder of another engine".into()))?;
        engine::MuseGlimmer::step(self, sess_mut(s)?, d, smp, tap)
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        Ok(Checkpoint::new(engine::MuseGlimmer::save(self, sess(s)?)?))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<engine::Checkpoint>().ok_or_else(|| nextsycl_core::Error("a checkpoint of another engine".into()))?;
        engine::MuseGlimmer::restore(self, sess_mut(s)?, ck)
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Checkpoint::read_from(r)?))
    }
    fn image_marker(&self) -> Option<&str> {
        self.vision.as_ref().map(|v| v.marker.as_str())
    }
    fn image_tokens(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        let v = self.vision.as_ref().ok_or_else(|| nextsycl_core::Error("no vision tower (NS_MG_VISION: the model's mmproj file)".into()))?;
        v.tokens(bytes)
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        engine::MuseGlimmer::gpu_info(self)
    }
    fn report(&self, tokens: usize) -> Vec<String> {
        engine::MuseGlimmer::profile_lines(self, tokens)
    }
}
