//! Qwen4-35B-A3B (the `qwen4exp` architecture in its fused file layout - `engine_arch` names it `qwen4exp.fused`): its model
//! description (`model`: the geometry from the metadata, what the engine needs of every tensor) and its engine (`engine`: the
//! forward pass - hyper-connected residual streams, Gated DeltaNet and QSA layers, 256 experts and a shared one, the engram
//! block - the sessions, the prompt cache's checkpoints), behind the runtime's `Engine` contract (`nextsycl-llm`). `kind()` is its
//! registry entry. Its own kernels are in `kernels/llm/qwen4/`; the dequantization, GEMMs and DeltaNet steps are the glm5next
//! and qwen35 engines' generic kernels in the same library. docs/ports/qwen4-35b-a3b.md has the notes.

mod echo;
pub mod engine;
mod ffi;
pub mod model;
mod ple;
pub mod vision;

use std::any::Any;
use std::sync::Arc;

use nextsycl_gguf::Gguf;
use nextsycl_llm::{At, EngineOption};
use nextsycl_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Result, Sampler, Session, SessionState, Tap};

/// The architecture name this engine is registered under, and the silo's name
pub const ARCH: &str = "qwen4exp.fused";
/// The silo's name (kernels/llm/qwen4/silo)
pub const SILO: &str = "qwen4";
/// The same model in Basalt's NVFP4 pack (a `.basalt` file, `nextsycl_gguf::basalt`): `engine_arch`'s name for it, and the
/// silo of its products (kernels/llm/qwen4nvfp4/silo)
pub const PACK_ARCH: &str = "qwen4exp.basalt";
pub const PACK_SILO: &str = "qwen4nvfp4";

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
    EngineOption { name: "chunk", env: "NS_Q4_CHUNK", value: "TOKENS", help: "a prompt pass's rows (default 2048: the activations of a pass are about 0.6 MB a row)", at: At::Load },
    EngineOption { name: "kv", env: "NS_Q4_KV", value: "auto|host|dev", help: "where the K / V rows live: dev (VRAM), host (pinned host memory, read in place by the kernels: QSA reads ~2 K cells a token), auto (VRAM when the session fits beside the weights, else host; the default)", at: At::Load },
    EngineOption { name: "mtp", env: "NS_Q4_MTP", value: "0|1", help: "1: the file's MTP block drafts every step from the first tokens, a verify pass keeps the drafts the model's own tokens agree with (the same tokens as without; +0.6 GiB of VRAM, a tenth more K / V); default 0", at: At::Load },
    EngineOption { name: "mtp-drafts", env: "NS_Q4_MTP_DRAFTS", value: "1|2|3", help: "with mtp: drafts a step, chained (draft i + 1 from draft i), verified in one pass; default 1", at: At::Load },
    EngineOption { name: "mtp-stop", env: "NS_Q4_MTP_STOP", value: "P,Q[,S]", help: "with mtp-drafts > 1: a guess after the first is verified while the drafter's p >= P and the running product of (0.25 + 0.75 p) >= Q, the chain ends at the first that is not; the first guess is verified when p >= S (default 0,0.8,0; 0,0,0: every guess; the tokens are the same either way)", at: At::Load },
    EngineOption { name: "sattn-heads", env: "NS_Q4_SATTN_HEADS", value: "8|4|2|1", help: "the split decode attention's query heads a sub-group (default 2: the key head's 8 over 4 sub-groups; 8 = one sub-group, the old kernel; the same sums)", at: At::Load },
    EngineOption { name: "moe-union", env: "NS_Q4_MOE_UNION", value: "0|1", help: "a verify pass's routed experts over the union of its rows' experts, each read once for the rows that picked it (the same sums; default 0: measured tg -9%, the repeats hit the cache anyway)", at: At::Load },
    EngineOption { name: "echo", env: "NS_Q4_ECHO", value: "0|1", help: "with mtp: copy drafts - a chain of guesses that follows an earlier copy of the text in the conversation (an edited file, a quoted passage), verified instead of the drafter's chain when it is expected to keep more tokens a millisecond (the same tokens either way); default 1", at: At::Load },
    EngineOption { name: "echo-rows", env: "NS_Q4_ECHO_ROWS", value: "N", help: "with echo: the most rows a copy chain's verify pass has (2..32, default 32; past 8 rows the few-row kernels run 8 rows at a time)", at: At::Load },
    EngineOption { name: "mtp-vocab", env: "NS_Q4_MTP_VOCAB", value: "N", help: "with mtp: the drafter's head on the N most frequent ids (BPE ranks) + the control tokens (default 65536; a session mostly outside them drafts with the whole head; 0: always the whole head; the tokens are the same either way)", at: At::Load },
    EngineOption { name: "mtp-vocab-cjk", env: "NS_Q4_MTP_VOCAB_CJK", value: "N", help: "with mtp-vocab: the drafter's head part also takes the first N ids of the vocabulary's CJK block (a session mostly outside the part drafts with the whole head)", at: At::Load },
    EngineOption { name: "vision", env: "NS_Q4_VISION", value: "FILE|0", help: "the vision tower's mmproj GGUF (default: an mmproj*.gguf beside the model or in its folder's parent; 0: no pictures); not with dflash", at: At::Load },
    EngineOption { name: "image-tokens", env: "NS_Q4_IMAGE_TOKENS", value: "N", help: "the most positions (merged 2 x 2 units of 16-pixel patches: 1,024 pixels each) a picture takes (default 4,096; larger pictures are scaled down to fit)", at: At::Load },
    EngineOption { name: "dflash", env: "NS_Q4_DFLASH", value: "FILE", help: "a DFlash2 drafter file (RadixArk/Qwen4-35B-A3B-Dflash2 as GGUF): 7 guesses a step verified in one pass (the same tokens), instead of the MTP drafts", at: At::Load },
    EngineOption { name: "dflash-drafts", env: "NS_Q4_DFLASH_DRAFTS", value: "1..7", help: "with dflash: guesses verified a step (default 7)", at: At::Load },
    EngineOption { name: "nvfp4-silo", env: "NS_Q4N", value: "0|1", help: "a Basalt pack (.basalt): its products on the matrix unit from the stored codes (its silo, kernels/llm/qwen4nvfp4); 0: the plain path (every matrix expanded to half, the shared GEMMs - the check); default 1", at: At::Load },
    EngineOption { name: "graphs", env: "NS_Q4_GRAPHS", value: "0|1", help: "decode, draft and verify passes (from the first complete pool, NS_Q4_GRAPHS_FROM) recorded once as SYCL graphs and replayed (bit for bit the eager pass); default 1", at: At::Load },
    EngineOption { name: "vram-gib", env: "NS_Q4_SPARE_GIB", value: "GIB", help: "VRAM kept free beside the weights, the arena and a device KV cache (default 1.9; never below 1.6: the driver's floor)", at: At::Load },
];

/// This engine's registry entry
pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH, PACK_ARCH], name: "Qwen4-35B-A3B (Gated DeltaNet + QSA 3:1, hyper-connections, 256 experts + 1 shared)", load, info, kernels: Some(engine::pack::kernels),
                 chat: nextsycl_tok::qwen4_chat, options: OPTIONS, prepare: None }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = model::Geometry::from_gguf(f).map_err(|e| e.0)?;
    g.check(f).map_err(|e| e.0)?;
    let layout = if engine::pack::is_pack(f) { "Basalt pack: NVFP4 experts, int8-row projections, E4M3-row hyper-connections" } else { "fused layout" };
    Ok(format!("qwen4exp ({layout}): {} layers of {} x {} streams ({} Gated DeltaNet, {} QSA: {} heads / {} kv of {}, an indexer of {} heads x {} over pools of {}, top {} cells), {} experts ({} used, {} each) and a shared one; \
                engram at layer {} ({} heads of {}, {} rows); {} MTP block(s), vocabulary {}",
               g.n_layer, g.n_embd, g.hc, g.n_layer - g.n_qsa(), g.n_qsa(), g.n_head, g.n_head_kv, g.head_dim, g.idx_heads, g.idx_dim, g.kpool, g.idx_top, g.n_expert, g.n_used, g.ff_exp,
               g.ple_layer, g.ple_heads(), g.ple_dim, g.ple_rows, g.n_nextn, g.n_vocab))
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<nextsycl_core::Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    Ok(Box::new(engine::Qwen4::load(f, gpus, o, log)?))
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
        engine::Decoder::drafts(self)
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

impl Engine for engine::Qwen4<'_> {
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
        false
    }
    fn prefill_chunk(&self) -> usize {
        self.chunk
    }
    fn max_verify(&self) -> usize {
        self.verify_rows()
    }
    fn cache_fingerprint(&self) -> String {
        // (a pack's rounding is not the GGUF's: its checkpoints are its own)
        format!("{} kv=f16 pool=f16 q4ck1", if self.is_pack() { PACK_ARCH } else { ARCH })
    }

    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(engine::Qwen4::session(self, max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        engine::Qwen4::reset_session(self, sess_mut(s)?)
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        engine::Qwen4::copy_session(self, sess_mut(dst)?, sess(src)?)
    }

    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::Qwen4::feed_until(self, sess_mut(s)?, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        engine::Qwen4::feed_until(self, sess_mut(s)?, tokens, stop, tap)
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(engine::Qwen4::forward_rows(self, sess_mut(s)?, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        engine::Qwen4::forward_rows(self, sess_mut(s)?, tokens, n_out, tap)
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        engine::Qwen4::rollback(self, sess_mut(s)?, keep)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut own: Vec<&mut engine::Session> = sessions.iter_mut().map(|s| sess_mut(s)).collect::<Result<_>>()?;
        engine::Qwen4::forward_batch(self, &mut own, tokens, tap)
    }

    /// two conversations at once: a step each in turn, with its drafts (`forward_batch` is a pass each, without them)
    fn steps_together(&self) -> bool {
        true
    }
    fn decoder(&self, logits: Vec<f32>, _draft: bool) -> Decoder {
        Decoder::new(engine::Decoder::new(logits))
    }
    fn decoder_after(&self, next: u32, _draft: bool) -> Decoder {
        Decoder::new(engine::Decoder::after(next))
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<engine::Decoder>().ok_or_else(|| nextsycl_core::Error("a decoder of another engine".into()))?;
        engine::Qwen4::step(self, sess_mut(s)?, d, smp, tap)
    }

    fn save(&self, s: &Session) -> Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Qwen4::save(self, sess(s)?)?))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let ck = ck.get::<engine::Checkpoint>().ok_or_else(|| nextsycl_core::Error("a checkpoint of another engine".into()))?;
        engine::Qwen4::restore(self, sess_mut(s)?, ck)
    }
    fn read_checkpoint(&self, mut r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(engine::Checkpoint::read_from(&mut r)?))
    }

    fn image_marker(&self) -> Option<&str> {
        self.vision.as_ref().map(|v| v.marker.as_str())
    }
    fn image_tokens(&self, bytes: &[u8]) -> Result<Vec<u32>> {
        let v = self.vision.as_ref().ok_or_else(|| nextsycl_core::Error("no vision tower (NS_Q4_VISION: the model's mmproj file)".into()))?;
        v.tokens(bytes)
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        engine::Qwen4::gpu_info(self)
    }
    fn report(&self, tokens: usize) -> Vec<String> {
        self.profile_lines(tokens)
    }
}
