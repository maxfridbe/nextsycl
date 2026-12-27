//! DeepSeek-V4.1-Flash on one or more GPUs: `model.rs`'s outline in order, float32 activations. The layers are split
//! over the GPUs at a kv source (a source's compressed keys stay with the layers that read them; B70 + B65: 0-19 |
//! 20-39), each `Part` holding its layers' weights in their stored form (q4_K, fp8_32x32, float32 for the small and
//! BF16 ones), its expert stores (VRAM slots, pinned host slots, the rest read from the file: deepseek4's exclusive
//! two-level cache), and the token stream [T, 4, hidden] crossing to the next GPU through host memory - with the mix
//! the next half collapses it by ([T, 4] after the streams).
//!
//! The routed experts are VQ: a slot holds an expert's three DQV3 payloads as the file has them (gate | up | down); a
//! decode pass multiplies them straight from the indices (ds41.h: vq_mmv, every expert of a layer in one launch), a
//! prompt pass expands each to fp16 and runs oneMKL's half GEMM over its tokens.
//!
//! The draft (DSpark, three towers) runs on the last part: after each pass the committed rows' stream means at the
//! target layers go through main_proj into each tower's window ring; a draft block is [token, 4 noise] over the towers,
//! the head and the Markov bias, verified by the main model in one pass.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{Arena, DevBuf, Error, Gpu, HostBuf, Result};

use crate::engram::{self, Engram};
use crate::model::{Model, Role};
use crate::ops::Ops;
use nextsycl_gguf::{GType, Tensor};

use nextsycl_llm::{GpuInfo, Sampler, Tap};

/// speed round 8's pilot: two conversations' decode pipelined over the two parts (`nextsycl llm pair-check` only)
mod admit;
mod copy;
mod pair;
pub mod sti;
pub use admit::Yielder;
pub use pair::{End as PairEndKind, PairEnd, PairJob, PairOut, Tick as PairTick};

/// float32 values expanded per matrix chunk (128 MiB)
const SCRATCH: usize = 32 << 20;
/// the decode kernels take up to this many rows (tokens) at once
pub const MMVQ_COLS: usize = 8;
/// rows of a verify pass (the token and its drafts)
pub const MAX_VERIFY: usize = 8;
/// expert slots and the mirror are allocated in chunks of this size
const CHUNK: usize = 2 << 30;
/// the pinned rings' sizes
const UP_BYTES: usize = 8 << 20;
const BACK_BYTES: usize = 4 << 20;
/// the arena of decode and short prompt chunks; past it, a pass takes the big one back from the expert store
const SMALL_ARENA: usize = 512 << 20;
/// the indexer's scores per pass of rows (floats)
const IDX_S_FLOATS: usize = 32 << 20;
/// the draft towers' window (positions of main_x a tower's ring holds)
const MTP_WIN: usize = 128;
/// a pass's last rows whose stream means the towers keep
const MTP_KEEP: usize = MTP_WIN + MAX_VERIFY;

/// Time the host spent waiting for the routers' logits / choosing experts (all layers)
pub static ROUTER_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ROUTE_HOST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Decode: the host's time from a layer's router logits to its expert products queued (the GPU has nothing queued
/// meanwhile but the shared expert), and of it the file reads
pub static TURN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FILE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Decode's expert misses, by where the host waited (NS_PROFILE reports them): for a read ahead, in `stage_reads`
/// (the file reads and a staging slot's earlier copy), in `swap_in` (the copies' submission), for the copies of the
/// products that need an expert still arriving, and in `stage_slot` alone
pub static ENS_AHEAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// decode's file reads ahead started (one layer ahead, further ahead), the ones a layer then took, and the misses a
/// layer read from the file itself (staged)
pub static AHEAD_NEAR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static AHEAD_FAR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static AHEAD_TAKEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static STAGED_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Decode's file misses waiting with their read done (NS_DS41_PIPE_UP's staged reads; NS_DS41_TRACE_READS=1): the time
/// from a read's end to its copy up being queued summed, and summed over layers its largest (a layer's copies end at most
/// that much later than they could); the per-layer counts and times of reads ahead taken (and those already done when
/// taken) and staged
pub static STUCK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static STUCK_MAX_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static L_STAGED: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];
pub static L_STAGE_NS: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];
pub static L_AHEAD: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];
pub static L_AHEAD_READY: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];
pub static L_AHEAD_NS: [std::sync::atomic::AtomicU64; 64] = [const { std::sync::atomic::AtomicU64::new(0) }; 64];
/// decode steps, and the file reads (taken read-aheads + the layers' own) at every 32nd step's start
pub static DEC_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static READ_TRACE: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// the wall time at every 32nd decode step's start (the report's ms a token by 32 steps: steady decode apart from the warm-up)
pub static TIME_TRACE: Mutex<Vec<Instant>> = Mutex::new(Vec::new());
pub static ENS_STAGE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ENS_SWAP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ENS_COPY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static ENS_SLOT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Decode's wall time (no GPU syncs added): in `forward_rows` the streams (embedding), the layers (all parts), the head,
/// and in `step` the sampler - NS_PROFILE reports them
/// How often the guess's k-th best expert for a layer (its router on the layer before's input) was among the experts the
/// layer then picked, over the decode passes: hits by rank, and the passes counted (NS_PROFILE reports the rates, for
/// GUESS_HIT)
pub static GUESS_HITS: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];
pub static GUESS_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Decode's routed experts held by neither VRAM nor host memory ("cold"): by their share of the layer's routing weight
/// (<0.05, <0.1, <0.15, <0.2, <0.3, more), the layers with one, and those whose cold ones are all under 0.1
pub static COLD_BINS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
pub static COLD_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static COLD_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static COLD_LAYERS_LOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DEC_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GUESS_LAST: Mutex<Vec<(u64, Vec<usize>)>> = Mutex::new(Vec::new());
pub static WALL_STREAMS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WALL_LAYERS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WALL_HEAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static WALL_SAMPLE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// the margin gate: tokens recomputed, those whose best token changed, those the near-tie rule let stand, the recomputations' time
/// and the part of it reading the second set
/// resident experts a speculative row took for missing ones (NS_DS41_SUBST)
pub static SUBSTITUTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GATE_REDONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GATE_OVERTURNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GATE_NEAR_KEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GATE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The decode step the launch census restarted at (NS_DS41_LAUNCH_COUNT)
pub static COUNT_FROM_STEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GATE_READ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Decode's copies up into VRAM from the pinned host tier and from the file's staging slots (swaps and prefetches), and
/// the host's time on the next layer's guess (prefetch, reads ahead) after a layer's combine (NS_DS41_BREAKDOWN reports them)
pub static UP_HOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static UP_FILE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GUESS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The host counters the breakdown reports over its window
pub fn bd_counters() -> Vec<(&'static str, &'static std::sync::atomic::AtomicU64)> {
    vec![("ROUTER_WAIT_NS", &ROUTER_WAIT_NS), ("ROUTE_HOST_NS", &ROUTE_HOST_NS), ("TURN_NS", &TURN_NS), ("GUESS_NS", &GUESS_NS),
         ("ENS_AHEAD_NS", &ENS_AHEAD_NS), ("ENS_STAGE_NS", &ENS_STAGE_NS), ("ENS_SLOT_NS", &ENS_SLOT_NS), ("ENS_SWAP_NS", &ENS_SWAP_NS),
         ("ENS_COPY_NS", &ENS_COPY_NS), ("WALL_HEAD_NS", &WALL_HEAD_NS), ("WALL_STREAMS_NS", &WALL_STREAMS_NS), ("AHEAD_NEAR", &AHEAD_NEAR), ("AHEAD_TAKEN", &AHEAD_TAKEN),
         ("STAGED_READS", &STAGED_READS), ("STUCK_NS", &STUCK_NS), ("STUCK_MAX_NS", &STUCK_MAX_NS), ("UP_HOST", &UP_HOST), ("UP_FILE", &UP_FILE), ("DIO_N", &DIO_N),
         ("DIO_READ_NS", &DIO_READ_NS), ("DIO_COPY_NS", &DIO_COPY_NS)]
}

/// The layer's phase for the launch census (ops.rs PHASE)
fn set_phase(ph: u8) {
    if crate::ops::launch_count() {
        crate::ops::PHASE.store(ph, std::sync::atomic::Ordering::Relaxed);
    }
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Prompt tokens per forward pass (NS_PREFILL_CHUNK, default 2048, 64..8192)
pub fn prefill_chunk() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_PREFILL_CHUNK", 2048).clamp(64, 32768))
}

/// Bytes of each GPU's big arena (NS_ARENA_MIB; default 1 GiB or 0.5 MiB a prompt token)
pub fn arena_bytes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("NS_ARENA_MIB").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(m) => m << 20,
        None => (1usize << 30).max(prefill_chunk() * (512 << 10)),
    })
}

/// A prompt pass's experts with at most this many tokens multiplied from their indices (the decode kernels), the rest
/// expanded to fp16 for a GEMM (NS_DS41_PROMPT_MMV, default 0: none - the XMX product from the indices, vq_gemm, is faster at every count)
fn prompt_mmv_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_MMV", 0))
}
/// The decode kernels' variant for a prompt's few-token experts (NS_DS41_PROMPT_MMV_V, default 3: a sub-group a row, the
/// fp16 codebook - its columns share each index's weights)
fn prompt_mmv_variant() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_MMV_V", 3) as i32)
}
/// A prompt pass's VRAM staging slots for the experts it reads from host memory or the file (NS_DS41_PROMPT_RING,
/// default 24; 0: read in place from host memory, the file's swapped in)
fn prompt_ring() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_RING", 24))
}
/// A prompt pass's experts with more tokens than NS_DS41_PROMPT_MMV and at most this many multiplied on XMX from their
/// indices (ns_ds41_vq_gemm), more expanded to fp16 for a GEMM (NS_DS41_VQ_GEMM_MAX, default 100000: all; 0: none)
fn vq_gemm_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_VQ_GEMM_MAX", 100_000))
}
/// A prompt pass's file experts past its pinned slots read into the slots its waves gave up, on the reader pool
/// (NS_DS41_PROMPT_REFILL, default 1; 0: read on the pass's thread a wave at a time)
fn prompt_refill() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_REFILL", 1) != 0)
}
/// With NS_DS41_PROMPT_REFILL: the waves of the file's experts being read before those in host memory (NS_DS41_PROMPT_FILES_FIRST=1)
fn prompt_files_first() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_FILES_FIRST", 0) != 0)
}
/// A part's first layer's file experts read before it runs: at a single-chunk prompt's start (the second GPU's while the
/// first works), and during a part's last layer when another chunk follows (NS_DS41_PROMPT_EARLY=1; default 0: measured no
/// gain - p8k pp 580 against 596 off, long32k 788 against 785 - the second GPU's early reads meet the first's and the Engram's)
fn prompt_early() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_EARLY", 0) != 0)
}
/// With NS_DS41_PROMPT_REFILL: once a layer's own reads are all started, the slots its waves give up take the reads of the
/// layer after next (the same half), so the drives work through the next layer's attention (NS_DS41_PROMPT_AHEAD2, default 1)
fn prompt_ahead2() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_AHEAD2", 1) != 0)
}
/// The experts NS_DS41_PROMPT_AHEAD2 started reading
pub static AHEAD2_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// A prompt pass's experts read into pinned slots given up by earlier waves (NS_DS41_PROMPT_REFILL)
pub static REFILLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// A prompt pass's thread waiting for the reads into its pinned slots; reading experts itself (past the slots) and how many
pub static PSLOT_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PSYNC_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PSYNC_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// A prompt pass's pinned slots for the experts only the file holds (NS_DS41_PROMPT_FILE_SLOTS, default 320, two halves of 160 for two layers; 0: read a
/// wave at a time on the host thread)
fn prompt_file_slots() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_FILE_SLOTS", 320))
}
/// NS_DS41_PIPE_LOG=1: each prompt chunk's time on each GPU of the pipeline; 2: and each layer's, its attention and
/// its experts apart (a GPU sync between them: no overlap across layers)
fn pipe_log() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_PIPE_LOG").is_ok_and(|v| v == "1" || v == "2"))
}
fn pipe_split() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_PIPE_LOG").is_ok_and(|v| v == "2"))
}
/// Decode's empty VRAM slots kept a store (NS_DS41_SPARE, default 8; 0: a swap moves its victim down first)
fn spare_slots() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_SPARE", 8))
}
/// NS_DS41_SKIP_HOST=1 (a measurement - wrong output): decode's cold-expert skip takes the pinned host tier's experts too, so
/// no expert is swapped in for the layer that asks for it - the ceiling of making its misses free
fn skip_host() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_SKIP_HOST", 0) != 0)
}
/// Decode's expert stores also take the VRAM the passes' reserve leaves free while decoding (NS_DS41_LEND_RESERVE, default
/// 1; 0: only the big arena is lent): ~6.5 GiB a card at a 16384-token chunk, given back before a pass that needs it
fn lend_extra() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_LEND_RESERVE", 1) != 0)
}
/// Decode's file reads further ahead: the routers of this many layers after the next run on a layer's input too, and
/// of each one's best NS_DS41_FILE_AHEAD_FAR_RANK (default 8) at most NS_DS41_FILE_AHEAD_FAR_TOP (default 3) that only the
/// file holds read ahead - the best are nearly always resident (NS_DS41_FILE_AHEAD_FAR,
/// default 2; 0: one layer ahead only). A drive read takes ~4 ms, a layer ~1: one layer ahead, decode waited ~10 ms a
/// token on reads already started
fn far_layers() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_FILE_AHEAD_FAR", 0))
}
fn far_rank() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_FILE_AHEAD_FAR_RANK", 8))
}
fn far_top() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_FILE_AHEAD_FAR_TOP", 3))
}
/// Decode's expert products against split-Q8 activations with dp4a (mmvq.cpp; NS_DS41_STD_Q8, default 1; 0: std.cpp's
/// float32 kernel)
fn std_q8() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_STD_Q8", 1) != 0)
}
/// A full host tier gives its least recently used expert back to the file for a VRAM expert moved down (NS_DS41_HOST_LRU=1;
/// default 0: the tier keeps the experts it was loaded with, a VRAM expert with no free host slot is dropped - the LRU
/// tier measured no gain: tg 12.2 against 12.9 tok/s over 1,024 tokens after a 2.5K-token prompt)
fn host_lru() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_HOST_LRU", 0) != 0)
}
/// Decode reads ahead at most this many of the next layer's likely experts that only the file holds (NS_DS41_FILE_AHEAD,
/// default 8; 0: none)
fn file_ahead() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_FILE_AHEAD", 8).min(STAGE / 2))
}
/// The grouped o_a of one decode row in one launch of the std kernel (NS_DS41_STD_OA=1; default 0: a launch a group of the
/// shared kernel - alone one launch is faster (98 against 138 us), end to end the eight overlap and it measured no gain)
fn std_oa() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_STD_OA").is_ok_and(|v| v == "1"))
}
/// Attention's and the shared expert's Q8_0 / Q6_K weights requantized to q4_K when loaded (NS_DS41_DENSE_Q4K=1; default 0):
/// half the bytes a decode token reads and the fused q4_K kernels apply (an approximation - measure the perplexity).
/// NS_DS41_DENSE_Q4K_ROLES: a comma list of qa, qb, kv, oa, ob, shgate, shup, shdown (default all; a Q6_K one of the eight
/// is requantized whatever the list: its shared product is slow). Measured alone, cold from VRAM, the shared Q8_0 product
/// was as fast as q4_K for q_a, kv, q_b and o_b (B70 us q4_K / Q8_0: 18 / 18, 8.4 / 8.0, 106 / 81, 89 / 84); in decode
/// (traced, GPU time a token) keeping those four in Q8_0 was slower, B70 6.5 -> 7.8 ms of dense products - and all eight
/// in q4_K beat only o_a / o_b (35.0 against 37.4 ms) and none (38.7)
fn dense_q4k() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_DENSE_Q4K").is_ok_and(|v| v == "1"))
}
fn dense_q4k_role(r: Role) -> bool {
    static V: std::sync::OnceLock<Vec<Role>> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        let v = std::env::var("NS_DS41_DENSE_Q4K_ROLES").unwrap_or_else(|_| "qa,qb,kv,oa,ob,shgate,shup,shdown".into());
        v.split(',').filter_map(|x| match x.trim() {
            "qa" => Some(Role::QA),
            "qb" => Some(Role::QB),
            "kv" => Some(Role::Kv),
            "oa" => Some(Role::OutA),
            "ob" => Some(Role::OutB),
            "shgate" => Some(Role::ShGate),
            "shup" => Some(Role::ShUp),
            "shdown" => Some(Role::ShDown),
            _ => None,
        }).collect()
    }).contains(&r)
}
/// ... for passes of at least this many tokens (NS_DS41_PROMPT_PREFETCH_MIN, default 4096): below, a layer's compute is too
/// short to hide anything and the early reads only contend with the layer's own (XQ, O_DIRECT reads: 2,561 tokens 15.8 ->
/// 19.2 s with it; 9,901 tokens 30.1 -> 29.2 s, fast 28.3 -> 24.1 s)
fn prompt_prefetch_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_PREFETCH_MIN", 4096))
}
/// A prompt pass starts reading the next layer's file experts while it computes this one (NS_DS41_PROMPT_PREFETCH, default 1)
fn prompt_prefetch() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_PROMPT_PREFETCH").map_or(true, |v| v != "0"))
}
/// Decode leaves out a routed expert held by neither VRAM nor host memory (nor already being read ahead) whose share of the
/// layer's routing weight is under this (NS_DS41_COLD_SKIP, default 0: none): its read is a ~4 ms stall for a layer, its
/// output a few percent of the layer's routed sum. An approximation - measure the perplexity (generate --score)
/// the Engram's rows through the shared dequant kernels as before IQ4_NL (NS_DS41_ENGRAM_SHARED=1; a measurement switch:
/// Q5_K / Q6_K tables only)
fn engram_shared() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_ENGRAM_SHARED").is_ok_and(|v| v == "1"))
}
/// The big arena's slots lent to a store at load filled from the profile then (NS_DS41_FILL_LENT=1; off by default:
/// exact decode over 4,000 tokens read as many experts from the file, 52.4K against 51.7K, tg 7.58 against 7.23)
fn fill_lent() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_FILL_LENT", 0) != 0)
}
fn cold_skip() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_COLD_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}
/// ... the remaining experts' weights then scaled up by the left-out share (NS_DS41_COLD_RENORM, default 0; 1: on)
fn cold_renorm() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_COLD_RENORM").is_ok_and(|v| v == "1"))
}
/// A prompt pass (more than a decode step's rows) leaves out a file-only expert that gets at most NS_DS41_COLD_SKIP_PROMPT_MAX
/// tokens (default 4), all with a share of the layer's routing weight under NS_DS41_COLD_SKIP_PROMPT (default 0: none): a few
/// tokens' small contributions against a ~10 MB read. An approximation - measure the perplexity after such a prompt
fn cold_skip_prompt() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_COLD_SKIP_PROMPT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}
fn cold_skip_prompt_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_COLD_SKIP_PROMPT_MAX", 4))
}
/// ... also one whose read ahead is on its way (NS_DS41_COLD_SKIP_AHEAD, default 1; 0: wait for those)
fn cold_skip_ahead() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_COLD_SKIP_AHEAD").map_or(true, |v| v != "0"))
}
/// The chance of use from which decode reads a file expert ahead (NS_DS41_FILE_AHEAD_P, default 0.4 against the measured
/// GUESS_HIT: guesses that miss take the drive from the reads that matter). At 0.2, 512 tokens of the fast setting started
/// 13,200 reads ahead and took 672 (~280 MB a token: the drive's whole rate); 0.4: 6,281 started, the same 670 taken,
/// tg 18.4-18.9 -> 21.4 tok/s; exact 10.6-11.7 -> 11.7-11.8 (0.6: no better)
fn file_ahead_p() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_FILE_AHEAD_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.4))
}
/// With NS_DS41_COLD_SKIP, decode reads a file expert ahead only when its guessed share of the routing weight is at least
/// this many times the skip bar (NS_DS41_AHEAD_SKIP_BAR, default 0.75; 0: every guess as without skipping): those below
/// would be left out when picked (the fast card: 5,865 reads ahead started for 256 tokens, 596 taken)
fn ahead_skip_bar() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_AHEAD_SKIP_BAR").ok().and_then(|v| v.parse().ok()).unwrap_or(0.75))
}
/// The index sources after the candidate source score only their candidate blocks (NS_DS41_IDX_CAND, default 1; 0:
/// every key, the others masked)
fn idx_cand() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_IDX_CAND").map_or(true, |v| v != "0"))
}
/// Decode routes one token on the GPU and queues its VRAM experts' products before the host reads the routing
/// (NS_DS41_GPU_ROUTE, default 1; off with the draft towers: verify passes route on the host)
fn gpu_route() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_GPU_ROUTE").map_or(true, |v| v != "0"))
}
/// Token slots of one batch of a prompt's few-token experts (their gate | up and h in the arena)
const PROMPT_MMV_SLOTS: usize = 1024;

/// Dense products of this many rows or more in fp16 on the XMX units (NS_DS41_DENSE_F16_MIN, default 64)
fn dense_f16_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_DENSE_F16_MIN", 64))
}

/// Experts swapped in ahead of their layer at most (NS_PREFETCH, default 8; 0 none), from a chance of use of
/// NS_PREFETCH_P (default 0.6)
fn prefetch_limit() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_PREFETCH", 8))
}
fn prefetch_p() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_PREFETCH_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.6))
}
/// How often the next layer's router run on this layer's input has its k-th best among the next layer's picks (the
/// glm5next / deepseek4 measurement was the first guess here; these are V4.1's own, IQ2_XXS, 11,362 decode layers, NS_PROFILE=1 reports them)
const GUESS_HIT: [f32; 16] = [0.97, 0.91, 0.84, 0.71, 0.55, 0.40, 0.26, 0.19, 0.13, 0.10, 0.08, 0.07, 0.05, 0.04, 0.04, 0.03];

/// Decode's q4_K products by this engine's kernel on float32 activations, o_a's groups in one launch (NS_DS41_Q4K=0:
/// the shared Q8_1 quantization and product, a launch a group)
fn q4k_own() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_Q4K").map_or(true, |v| v != "0"))
}

/// Decode's mHC mixes through the fused kernels (NS_HC_FUSED=0: the mixes, then the Sinkhorn)
fn hc_fused() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_HC_FUSED").map_or(true, |v| v != "0"))
}

/// Whether the big arena lends its memory to the expert store while no prompt chunk needs it (NS_LEND=0: no)
fn lend_arena() -> bool {
    std::env::var("NS_LEND").map_or(true, |v| v != "0")
}

/// A prompt pass takes back only the lent slots and reserve buffers it needs (NS_DS41_TAKE_PART, default 1; 0: all)
fn take_part() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_TAKE_PART", 1) != 0)
}

/// The big arena lent to every store by its VRAM bytes (NS_DS41_LEND_SPREAD=0: all of it to the largest store)
fn lend_spread() -> bool {
    std::env::var("NS_DS41_LEND_SPREAD").map_or(true, |v| v != "0")
}

/// Whether a prompt of several chunks on two GPUs runs as a pipeline (NS_PIPELINE=0: in turn)
fn pipeline() -> bool {
    std::env::var("NS_PIPELINE").map_or(true, |v| v != "0")
}

/// Whether the DSpark towers load and draft (NS_DS41_MTP=1; default off)
pub fn mtp_on() -> bool {
    std::env::var("NS_DS41_MTP").is_ok_and(|v| v == "1")
}

/// Debug: the towers loaded (and the host's routing their verify passes need) but no drafts (NS_DS41_MTP_NODRAFT=1): the
/// reference a drafting run's text must equal
fn mtp_nodraft() -> bool {
    std::env::var("NS_DS41_MTP_NODRAFT").is_ok_and(|v| v != "0")
}
/// The draft policy (NS_DS41_DRAFT_STOP=1): drafts stop at the drafter's first unsure one (draft_thresholds) and the depth
/// adapts to the acceptance (up to NS_DS41_DRAFTS, from NS_DS41_DRAFT_DEPTH0, default 2)
fn draft_stop() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_DRAFT_STOP").is_ok_and(|v| v != "0"))
}
fn draft_depth0() -> usize {
    env_usize("NS_DS41_DRAFT_DEPTH0", 2).clamp(1, mtp_drafts())
}
fn draft_thresholds() -> (f32, f32) {
    let f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    (f("NS_DS41_DRAFT_P", 0.88), f("NS_DS41_DRAFT_PROD", 0.70))
}

/// Drafts a verify pass checks (NS_DS41_DRAFTS, 1..7, default 2: the third is rarely kept)
pub fn mtp_drafts() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_DRAFTS", 2).clamp(1, MAX_VERIFY - 1))
}

/// VRAM each GPU keeps free beyond the plan (NS_DS41_FREE_GIB, default 0.75: the xe driver has no out-of-memory path; the plan reserves a pass generously - measured 2.4 GiB free at the peak)
fn keep_free() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| (std::env::var("NS_DS41_FREE_GIB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.75) * (1u64 << 30) as f64) as usize)
}

/// The pinned host memory for experts in all (NS_DS41_PIN_GIB, default 40, at most what is available less 12 GiB)
fn pin_cap() -> usize {
    (std::env::var("NS_DS41_PIN_GIB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(40.0) * (1u64 << 30) as f64) as usize
}

/// The expert profile (NS_EXPERT_PROFILE: "layer expert weight" lines)
fn expert_profile() -> Option<&'static HashMap<(u64, u64), f64>> {
    static V: std::sync::OnceLock<Option<HashMap<(u64, u64), f64>>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("NS_EXPERT_PROFILE").ok().and_then(|p| read_profile(std::path::Path::new(&p)))).as_ref()
}

/// An expert's profile weight, the order the stores fill in (most first; a stable sort keeps the expert-major order of
/// equal ones). Compared as floats: truncating to integers ranked every expert under 1.0 alike, so a profile with small
/// weights (a merged, normalized one: most entries 0.1-1) filled VRAM in layer order (2026-12-15, 1214)
fn profile_w(prof: &HashMap<(u64, u64), f64>, k: &(u64, u64)) -> f64 {
    prof.get(k).copied().unwrap_or(0.0)
}

fn read_profile(path: &std::path::Path) -> Option<HashMap<(u64, u64), f64>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut m = HashMap::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut it = line.split_whitespace();
        if let (Some(l), Some(x), Some(w)) = (it.next(), it.next(), it.next()) {
            if let (Ok(l), Ok(x), Ok(w)) = (l.parse(), x.parse(), w.parse()) {
                m.insert((l, x), w);
            }
        }
    }
    Some(m)
}

/// `tokens` in chunks of `c`, the last two split evenly when the last would be under half a chunk
fn chunked(tokens: &[u32], c: usize) -> Vec<&[u32]> {
    let mut v: Vec<&[u32]> = tokens.chunks(c).collect();
    if v.len() >= 2 && v[v.len() - 1].len() < c / 2 {
        let n = v.len();
        let both = &tokens[(n - 2) * c..];
        let half = both.len().div_ceil(2);
        v.truncate(n - 2);
        v.push(&both[..half]);
        v.push(&both[half..]);
    }
    v
}

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

fn gib(b: usize) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo").ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<usize>().ok())
        .map_or(0, |kb| kb * 1024)
}

/// The highest logit's token
pub fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0 as u32
}

/// sqrt(softplus(z)): the router's score
fn sqrt_softplus(z: f32) -> f32 {
    (if z > 20.0 { z } else { z.exp().ln_1p() }).sqrt()
}

fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i32s(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A matrix on the GPU: rows x cols in its stored form (q4_K, fp8_32x32) or as float32 (the 16- and 32-bit ones)
struct Mat {
    buf: DevBuf,
    ty: GType,
    rows: usize,
    cols: usize,
}

impl Mat {
    fn f32(&self) -> bool {
        self.ty == GType::F32
    }
    /// rows [r0, r0 + n) as a matrix of their own (q4_K / float32 only: an fp8_32x32 tile spans 32 rows)
    fn rows_view(&self, r0: usize, n: usize) -> Result<Mat> {
        let rb = if self.f32() { self.cols * 4 } else { self.ty.bytes(self.cols as u64).ok_or("rows of this type")? as usize };
        Ok(Mat { buf: self.buf.view(r0 * rb, n * rb)?, ty: self.ty, rows: n, cols: self.cols })
    }
}

/// A layer's VQ experts: where each expert's three payloads lie in the blob (its span: gate | up | down back to back,
/// the same layout for every expert), the matrices' places in a span, the index width, the codebook on the GPU
struct LayerVq {
    blob: Tensor,
    /// each expert's span's first byte in the blob
    starts: Vec<u64>,
    span: usize,
    gate: usize,
    up: usize,
    down: usize,
    nbit: usize,
    /// the layer's E4M3 codebook bytes (on the GPU of the layer's part)
    cb_bytes: Vec<u8>,
    /// the llama.cpp form: the three matrices' tensors, types and bytes an expert (a span: gate | up | down back to back)
    std: Option<StdExp>,
}

/// A layer's experts in ggml's row types: three merged tensors [n_expert, rows, cols] (gate and up the same type)
struct StdExp {
    t: [Tensor; 3],
    ty: [GType; 3],
    /// each matrix's bytes in an expert
    mat: [usize; 3],
    /// the XQ file's: each expert its own types
    xq: Option<XqExp>,
}

/// The XQ file's layer: its experts in up to three types (index 0 Q3_K, 1 Q2_0, 2 PTQ1_0), a tensor a type and role
/// holding that type's experts in id order. An expert's slot holds its own three matrices back to back (`LayerVq::lay`),
/// in a store of its own size; `LayerVq`'s gate / up / down / span are the layer's widest.
struct XqExp {
    /// [type][gate, up, down]
    t: [[Option<Tensor>; 3]; 3],
    /// each expert's gate | up type, its index among them, its down type, its index among those
    ex: Vec<(u8, u32, u8, u32)>,
    /// a gate | up matrix's bytes and a down's, by type
    gu_mat: [usize; 3],
    down_mat: [usize; 3],
}

/// The XQ types' index (in the pointer's tag: the silo's mixed products, T_MIXED_GU / T_MIXED_DOWN)
const XQ_TYPES: [GType; 3] = [GType::Q3K, GType::Q2_0, GType::Ptq1_0];
/// the silo's type codes for a mixed product: gate | up, down
const T_MIXED_GU: u32 = 1000;
const T_MIXED_DOWN: u32 = 1001;

impl LayerVq {
    /// What an expert's entries carry in their first meta word (beside the column count, at most 8) for the mixed
    /// products: its gate | up type index in bits 8-11, its down's in 12-15 (0 for every other form)
    fn tag(&self, x: u64) -> i32 {
        match self.std.as_ref().and_then(|s| s.xq.as_ref()) {
            Some(q) => {
                let (gt, _, dt, _) = q.ex[x as usize];
                ((gt as i32) | ((dt as i32) << 4)) << 8
            }
            None => 0,
        }
    }
    /// Expert x's place in its slot: gate, up and down's first bytes and its span - the XQ file's its own types' (back to
    /// back), every other form's the layer's
    fn lay(&self, x: u64) -> (usize, usize, usize, usize) {
        match self.std.as_ref().and_then(|s| s.xq.as_ref()) {
            Some(q) => {
                let (gt, _, dt, _) = q.ex[x as usize];
                let g = q.gu_mat[gt as usize];
                (0, g, 2 * g, 2 * g + q.down_mat[dt as usize])
            }
            None => (self.gate, self.up, self.down, self.span),
        }
    }
    /// the slot size expert x is kept in (its store's)
    fn slot_of(&self, x: u64) -> usize {
        self.lay(x).3.next_multiple_of(256)
    }
    /// Expert x's matrix `which` (0 gate, 1 up, 2 down): its tensor, its first byte in it, its bytes, its type
    fn mat_of(&self, x: u64, which: usize) -> Option<(&Tensor, u64, usize, GType)> {
        let s = self.std.as_ref()?;
        match &s.xq {
            Some(q) => {
                let (gt, gi, dt, di) = q.ex[x as usize];
                let (k, i, bytes) = if which == 2 { (dt as usize, di as u64, q.down_mat[dt as usize]) } else { (gt as usize, gi as u64, q.gu_mat[gt as usize]) };
                Some((q.t[k][which].as_ref()?, i * bytes as u64, bytes, XQ_TYPES[k]))
            }
            None => Some((&s.t[which], x * s.mat[which] as u64, s.mat[which], s.ty[which])),
        }
    }
    /// where expert x's matrix `which` starts in its slot
    fn mat_at(&self, x: u64, which: usize) -> usize {
        let (g, u, d, _) = self.lay(x);
        [g, u, d][which]
    }
}

/// The XQ file's layer: the type maps, each type's tensors, every expert's place
fn layer_xq(m: &Model, l: u64) -> Result<LayerVq> {
    let g = &m.g;
    let (d, f) = (g.n_embd as usize, g.ffn_expert as usize);
    let ne = g.experts(l).0 as usize;
    let map = |role: &str| -> Result<Vec<u8>> {
        let name = format!("blk.{l}.ffn_exps_{role}_type");
        let t = m.file.tensor(&name).ok_or_else(|| Error(format!("{name} is missing")))?;
        let raw = m.file.read(t).map_err(e)?;
        let v: Vec<i32> = raw.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if v.len() != ne {
            return Err(Error(format!("{name}: {} entries, {ne} experts", v.len())));
        }
        v.into_iter().map(|c| XQ_TYPES.iter().position(|t| t.code() == c as u32).map(|k| k as u8)
            .ok_or_else(|| Error(format!("{name}: type {c}, the engine takes Q3_K, Q2_0 and PTQ1_0")))).collect()
    };
    let (gu, dn) = (map("gu")?, map("down")?);
    let tname = |k: usize| ["q3_k", "q2_0", "ptq1_0"][k];
    let mut t: [[Option<Tensor>; 3]; 3] = Default::default();
    let (mut gu_mat, mut down_mat) = ([0usize; 3], [0usize; 3]);
    for k in 0..3 {
        gu_mat[k] = XQ_TYPES[k].bytes((f * d) as u64).ok_or("XQ: rows that are not whole blocks")? as usize;
        down_mat[k] = XQ_TYPES[k].bytes((d * f) as u64).ok_or("XQ: rows that are not whole blocks")? as usize;
        for (w, role) in ["gate", "up", "down"].iter().enumerate() {
            let want = (if w == 2 { &dn } else { &gu }).iter().filter(|x| **x as usize == k).count();
            let name = format!("blk.{l}.ffn_{role}_exps.{}.weight", tname(k));
            match m.file.tensor(&name) {
                Some(tt) => {
                    let mb = if w == 2 { down_mat[k] } else { gu_mat[k] };
                    if tt.ty != XQ_TYPES[k] || tt.bytes as usize != mb * want {
                        return Err(Error(format!("{name}: {} {} bytes, {want} experts of {mb} expected", tt.ty.name(), tt.bytes)));
                    }
                    t[k][w] = Some(tt.clone());
                }
                None if want == 0 => {}
                None => return Err(Error(format!("{name} is missing ({want} experts of the type)"))),
            }
        }
    }
    let (mut ngu, mut ndn) = ([0u32; 3], [0u32; 3]);
    let ex: Vec<(u8, u32, u8, u32)> = (0..ne).map(|x| {
        let (a, b) = (gu[x] as usize, dn[x] as usize);
        let r = (gu[x], ngu[a], dn[x], ndn[b]);
        ngu[a] += 1;
        ndn[b] += 1;
        r
    }).collect();
    let present = |v: &[u8], k: usize| v.iter().any(|x| *x as usize == k);
    let g_max = (0..3).filter(|&k| present(&gu, k)).map(|k| gu_mat[k]).max().unwrap_or(0);
    let d_max = (0..3).filter(|&k| present(&dn, k)).map(|k| down_mat[k]).max().unwrap_or(0);
    let first = t.iter().flatten().flatten().next().cloned().ok_or_else(|| Error(format!("block {l}: no expert tensors")))?;
    let ty = [XQ_TYPES[gu[0] as usize], XQ_TYPES[gu[0] as usize], XQ_TYPES[dn[0] as usize]];
    Ok(LayerVq { blob: first.clone(), starts: Vec::new(), span: 2 * g_max + d_max, gate: 0, up: g_max, down: 2 * g_max, nbit: 0, cb_bytes: Vec::new(),
                 std: Some(StdExp { t: [first.clone(), first.clone(), first], ty, mat: [g_max, g_max, d_max], xq: Some(XqExp { t, ex, gu_mat, down_mat }) }) })
}

/// The std form's layer: the merged tensors' types and each expert's three slabs
fn layer_std(m: &Model, l: u64) -> Result<LayerVq> {
    let g = &m.g;
    let (d, f) = (g.n_embd as usize, g.ffn_expert as usize);
    let get = |r: Role| m.tensor(l, r).cloned().ok_or_else(|| Error(format!("block {l}: {r:?} is missing")));
    let t = [get(Role::ExpGate)?, get(Role::ExpUp)?, get(Role::ExpDown)?];
    let ty = [t[0].ty, t[1].ty, t[2].ty];
    if ty[0] != ty[1] {
        return Err(Error(format!("block {l}: gate is {} and up {}: the products take one type for both", ty[0].name(), ty[1].name())));
    }
    let ne = g.experts(l).0 as usize;
    let mat = [t[0].bytes as usize / ne, t[1].bytes as usize / ne, t[2].bytes as usize / ne];
    for (i, (rows, cols)) in [(f, d), (f, d), (d, f)].into_iter().enumerate() {
        let want = ty[i].bytes((rows * cols) as u64).ok_or_else(|| Error(format!("block {l}: {} rows of {cols} are not whole blocks", ty[i].name())))? as usize;
        if mat[i] != want || t[i].bytes as usize != want * ne {
            return Err(Error(format!("block {l}: {}: {} bytes an expert, {want} expected", t[i].name, mat[i])));
        }
    }
    Ok(LayerVq { blob: t[0].clone(), starts: Vec::new(), span: mat.iter().sum(), gate: 0, up: mat[0], down: mat[0] + mat[1], nbit: 0, cb_bytes: Vec::new(),
                 std: Some(StdExp { t, ty, mat, xq: None }) })
}

/// Reads the slot table and checks the payloads: every expert's three payloads back to back in one layout
fn layer_vq(m: &Model, l: u64) -> Result<LayerVq> {
    if m.g.xq {
        return layer_xq(m, l);
    }
    if m.g.std {
        return layer_std(m, l);
    }
    let g = &m.g;
    let t = m.tensor(l, Role::Experts).ok_or_else(|| Error(format!("block {l}: the expert blob is missing")))?.clone();
    let (ne, _) = g.experts(l);
    let mut head = vec![0u8; 16 + ne as usize * 24];
    m.file.read_into(&t, 0, &mut head).map_err(e)?;
    let u32_at = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    if u32_at(&head, 0) != 0x4C56_5144 || u32_at(&head, 4) != 3 || u32_at(&head, 12) as u64 != ne {
        return Err(Error(format!("block {l}: not a DQVL v3 blob of {ne} experts")));
    }
    let slot = |x: usize, w: usize| u64_at(&head, 16 + (x * 3 + w) * 8);
    let (d, f) = (g.n_embd as usize, g.ffn_expert as usize);
    let mut ph = [0u8; 32];
    m.file.read_into(&t, slot(0, 0), &mut ph).map_err(e)?;
    let nc = u16::from_le_bytes([ph[6], ph[7]]) as usize;
    let nc = if nc == 0 { 65536 } else { nc };
    let nbit = (usize::BITS - (nc - 1).leading_zeros()) as usize;
    let cb_off = u64_at(&ph, 24);
    let s0 = slot(0, 0);
    let (gate, up, down) = (0usize, (slot(0, 1) - s0) as usize, (slot(0, 2) - s0) as usize);
    let mrow = |cols: usize| cols / 8 * 12 / 8;
    let plen = |rows: usize, cols: usize| 32 + rows * 2 + rows * mrow(cols) + if nbit > 12 { rows * (cols / 64) } else { 0 } + 4;
    let span = down + plen(d, f);
    if up < plen(f, d) || down - up < plen(f, d) {
        return Err(Error(format!("block {l}: expert 0's payloads overlap")));
    }
    let mut starts = Vec::with_capacity(ne as usize);
    for x in 0..ne as usize {
        let st = slot(x, 0);
        if slot(x, 1) - st != up as u64 || slot(x, 2) - st != down as u64 || st + span as u64 > t.bytes {
            return Err(Error(format!("block {l}: expert {x}'s payloads are not laid out as expert 0's")));
        }
        starts.push(st);
    }
    // each payload's header: the matrix's shape and the layer's codebook
    for (o, rows, cols) in [(gate, f, d), (up, f, d), (down, d, f)] {
        let mut h = [0u8; 32];
        m.file.read_into(&t, s0 + o as u64, &mut h).map_err(e)?;
        if u32_at(&h, 0) != 0x3356_5144 || u16::from_le_bytes([h[4], h[5]]) != 8 || u32_at(&h, 8) as usize != rows || u32_at(&h, 12) as usize != cols
            || u64_at(&h, 24) != cb_off || (u32_at(&h, 16) & 2 != 0) != (nbit > 12) {
            return Err(Error(format!("block {l}: a payload is not DQV3 [{rows} x {cols}] on the layer's codebook")));
        }
    }
    let mut cb_bytes = vec![0u8; nc * 8];
    m.file.read_into(&t, cb_off, &mut cb_bytes).map_err(e)?;
    Ok(LayerVq { blob: t, starts, span, gate, up, down, nbit, cb_bytes, std: None })
}

/// Expert `ex` of `vq`'s layer from the file into `host` (its span)
fn read_expert(m: &Model, vq: &LayerVq, ex: u64, host: &mut [u8]) -> Result<()> {
    if vq.std.is_some() {
        for i in 0..3 {
            let (t, off, n, _) = vq.mat_of(ex, i).ok_or("an expert's matrix")?;
            let at = vq.mat_at(ex, i);
            read_slab(m, t, off, &mut host[at..at + n], false)?;
        }
        return Ok(());
    }
    m.file.read_into(&vq.blob, vq.starts[ex as usize], &mut host[..vq.span]).map_err(e)
}

/// `read_expert`, a ggml-typed expert's three slabs on threads of their own (`split`: decode's, each slab's parts by NS_DS41_SPLIT_READ - a
/// prompt's reads are the drives' throughput, the copy collapses under their queue) (a synchronous read of one expert is the wait of
/// a decode layer: 3 reads in flight keep the drive busier than 1 does)
fn read_expert_par(m: &Model, vq: &LayerVq, ex: u64, host: &mut [u8], force: bool, split: bool) -> Result<()> {
    if vq.std.is_none() {
        return read_expert(m, vq, ex, host);
    }
    if let Some(d) = direct_files(&m.file.paths, force) {
        // O_DIRECT: each slab's parts (NS_DS41_SPLIT_READ: one from each drive) on threads of their own
        if host.len() < vq.lay(ex).3 {
            return Err(Error("read_expert_par: a slot short of the expert's span".into()));
        }
        let mut segs = expert_segs(vq, ex, host.as_mut_ptr() as usize, split);
        if crit_main() {
            // a layer waits on these: the main drive alone (the copy, a QLC drive, falls to ~1.5 GB/s and tens of ms a read
            // with the reads ahead queued on it)
            for sg in segs.iter_mut() {
                if sg.4 == 0 {
                    sg.4 = 1;
                }
            }
        }
        let rep = replica(&m.file.paths);
        let res: Vec<Result<()>> = std::thread::scope(|sc| {
            let hs: Vec<_> = segs.into_iter().map(|sg| {
                let d = &d;
                // SAFETY: the parts are disjoint ranges of `host` (the expert's span, checked above)
                sc.spawn(move || unsafe { read_seg_direct(d, rep, sg) }.map_err(e))
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("an expert reader panicked".into())))).collect()
        });
        return res.into_iter().collect();
    }
    let (_, up, down, _) = vq.lay(ex);
    let (a, rest) = host.split_at_mut(up);
    let (b, c) = rest.split_at_mut(down - up);
    let res: Vec<Result<()>> = std::thread::scope(|sc| {
        let hs: Vec<_> = [(0usize, a, 0usize), (1, b, up), (2, c, down)].into_iter().map(|(i, buf, base)| {
            sc.spawn(move || {
                let (t, off, n, _) = vq.mat_of(ex, i).ok_or_else(|| Error("an expert's matrix".into()))?;
                let at = vq.mat_at(ex, i) - base;
                read_slab(m, t, off, &mut buf[at..at + n], force)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("an expert reader panicked".into())))).collect()
    });
    res.into_iter().collect()
}

/// Decode's reads a layer waits on (the staged ones) from the main drive only, not the copy (NS_DS41_CRIT_MAIN=1)
fn crit_main() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_CRIT_MAIN").is_ok_and(|v| v != "0"))
}

/// A read of (part of) a slab: shard, file offset, bytes, destination address, drive (0: the main file or its copy by the
/// expert's hash - Replica::pick, 1: the main file, 2: the copy)
type Seg = (usize, u64, usize, usize, u8);

/// NS_DS41_SPLIT_READ: the share of every O_DIRECT slab read from the copy (NS_DS41_REPLICA) beside the rest from the main
/// file, the two parts at once (default 0.4; 0: whole slabs, each from one drive by NS_DS41_REPLICA_SHARE)
fn split_read() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_SPLIT_READ").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.4).clamp(0.0, 1.0))
}

/// The reads of a slab [at, at + len) of `shard` into `dst`: with `direct` and NS_DS41_SPLIT_READ, two parts split at a
/// 4 KiB boundary of the file - the first from the main file, the rest from the copy; else one, the drive by the expert's hash
fn slab_segs(shard: usize, at: u64, len: usize, dst: usize, direct: bool) -> Vec<Seg> {
    let f = split_read();
    if direct && f > 0.0 && f < 1.0 && len >= 1 << 20 && replica_any().is_some_and(|r| r.direct(shard).is_some()) {
        let mid = (at + (len as f64 * (1.0 - f)) as u64) / 4096 * 4096;
        if mid > at && mid < at + len as u64 {
            let k = (mid - at) as usize;
            return vec![(shard, at, k, dst, 1), (shard, mid, len - k, dst + k, 2)];
        }
    }
    vec![(shard, at, len, dst, 0)]
}

/// One part read O_DIRECT (through the thread's bounce buffer) from the drive it names
///
/// # Safety
/// [dst, dst + len) must be the part's own writable memory, nobody else's meanwhile
unsafe fn read_seg_direct(d: &[std::fs::File], rep: Option<&Replica>, sg: Seg) -> std::io::Result<()> {
    let (shard, at, len, dst, drive) = sg;
    let f = match drive {
        1 => &d[shard],
        2 => rep.and_then(|r| r.direct(shard)).unwrap_or(&d[shard]),
        _ => rep.and_then(|r| r.pick(shard, at, true)).unwrap_or(&d[shard]),
    };
    // SAFETY: the caller's
    pread_direct(f, at, unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, len) })
}

/// Tensor t (n values) as q4_K: from the cache (NS_DS41_Q4K_CACHE, a directory; the file named by the model file, its
/// size, the tensor's offset and name, its size checked) or requantized and kept there - NS_DS41_DENSE_Q4K's
/// requantization was ~26 s of a load's CPU time for the XQ file (exact 16.7 s, fast 42.3 s)
fn q4k_of(m: &Model, t: &Tensor, n: usize, from: crate::requant::From) -> Result<Vec<u8>> {
    let want = n / 256 * 144;
    let path = std::env::var("NS_DS41_Q4K_CACHE").ok().filter(|d| !d.is_empty()).map(|d| {
        let f = &m.file.paths[t.shard];
        let len = std::fs::metadata(f).map_or(0, |x| x.len());
        let stem = f.file_name().map_or("model".into(), |s| s.to_string_lossy().into_owned());
        std::path::Path::new(&d).join(format!("{stem}.{len:x}.{:x}.{}.q4k", t.offset, t.name))
    });
    if let Some(b) = path.as_ref().and_then(|p| std::fs::read(p).ok()).filter(|b| b.len() == want) {
        return Ok(b);
    }
    let host = m.file.read(t).map_err(e)?;
    let q = crate::requant::to_q4k(&host, n, from);
    if let Some(p) = &path {
        // kept for the next load (a failure only costs the next load the requantization again)
        let tmp = p.with_extension("tmp");
        if p.parent().is_some_and(|d| std::fs::create_dir_all(d).is_ok()) && std::fs::write(&tmp, &q).is_ok() {
            let _ = std::fs::rename(&tmp, p);
        }
    }
    Ok(q)
}

/// The model's files opened for O_DIRECT (NS_DS41_ODIRECT=1; default 0: buffered), for the experts' reads: one cold expert
/// is faster read straight from the drive (IQ2_XXS, three slabs: 3.7 ms buffered, 2.5 ms direct) but decode then loses the
/// page cache's hits on the cold experts that repeat (13.6 -> 12.7 tok/s), so it is opt-in
type DirectSet = Option<Arc<Vec<std::fs::File>>>;
/// A prompt pass's expert reads O_DIRECT (NS_DS41_PROMPT_ODIRECT, default 1)
fn prompt_odirect() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_ODIRECT", 1) != 0)
}
/// `force`: whatever NS_DS41_ODIRECT says (the prompt path's reads, NS_DS41_PROMPT_ODIRECT, default 1: a prompt reads each
/// cold expert once, so no page cache to hit - and none of decode's cached cold experts pushed out by it)
fn direct_files(paths: &[std::path::PathBuf], force: bool) -> DirectSet {
    use std::os::unix::fs::OpenOptionsExt;
    static D: Mutex<Option<(Vec<std::path::PathBuf>, DirectSet)>> = Mutex::new(None);
    if !force && env_usize("NS_DS41_ODIRECT", 0) == 0 {
        return None;
    }
    let mut g = D.lock().unwrap();
    if let Some((p, f)) = g.as_ref() {
        if p == paths {
            return f.clone();
        }
    }
    let o_direct = if cfg!(target_arch = "aarch64") { 0o200000 } else { 0o40000 };
    let files: Option<Vec<std::fs::File>> = paths.iter().map(|p| std::fs::OpenOptions::new().read(true).custom_flags(o_direct).open(p).ok()).collect();
    let f = files.map(Arc::new);
    *g = Some((paths.to_vec(), f.clone()));
    f
}

/// NS_DS41_REPLICA: a folder holding copies of the model's files (the same names and sizes; any of them) on another
/// drive. The experts' file reads split between a file and its copy, NS_DS41_REPLICA_SHARE percent of the experts
/// (default 40: a 4.8 GB/s copy beside a 7.3 GB/s drive) read from the copy - each expert always from the same one (by
/// its offset), so the page cache holds it once. A decode layer's misses and the read ahead of the next are in the same
/// shard (the shards hold runs of layers), so moving shards does not spread them; the copies do
struct Replica {
    /// per shard: the copy, buffered and O_DIRECT (None: no copy of that shard)
    files: Vec<Option<(std::fs::File, Option<std::fs::File>)>>,
    /// of 128: the experts read from the copy
    share: u64,
}

impl Replica {
    /// The copy to read [at, ..) of `shard` from, when the expert there is the copy's
    fn pick(&self, shard: usize, at: u64, direct: bool) -> Option<&std::fs::File> {
        let (b, d) = self.files.get(shard)?.as_ref()?;
        // an expert's slabs are MiBs: its first 4 KiB page names it
        ((at >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 57 < self.share).then_some(())?;
        if direct { d.as_ref() } else { Some(b) }
    }
    /// The copy of `shard` opened O_DIRECT
    fn direct(&self, shard: usize) -> Option<&std::fs::File> {
        self.files.get(shard)?.as_ref()?.1.as_ref()
    }
}

static REPLICA: std::sync::OnceLock<Option<Replica>> = std::sync::OnceLock::new();
/// The copies once `replica` opened them (None before, or without NS_DS41_REPLICA)
fn replica_any() -> Option<&'static Replica> {
    REPLICA.get().and_then(|r| r.as_ref())
}

/// The copies of `paths` (NS_DS41_REPLICA), opened once
fn replica(paths: &[std::path::PathBuf]) -> Option<&'static Replica> {
    use std::os::unix::fs::OpenOptionsExt;
    REPLICA.get_or_init(|| {
        let dir = std::path::PathBuf::from(std::env::var("NS_DS41_REPLICA").ok().filter(|d| !d.is_empty())?);
        let share = env_usize("NS_DS41_REPLICA_SHARE", 40).min(100) as u64 * 128 / 100;
        let o_direct = if cfg!(target_arch = "aarch64") { 0o200000 } else { 0o40000 };
        let files: Vec<_> = paths.iter().map(|p| {
            let c = dir.join(p.file_name()?);
            let (a, b) = (std::fs::metadata(p).ok()?.len(), std::fs::metadata(&c).ok()?.len());
            if a != b {
                eprintln!("[NS_DS41_REPLICA: {} is {b} bytes, {} is {a}: not used]", c.display(), p.display());
                return None;
            }
            let buffered = std::fs::File::open(&c).ok()?;
            Some((buffered, std::fs::OpenOptions::new().read(true).custom_flags(o_direct).open(&c).ok()))
        }).collect();
        let n = files.iter().filter(|f| f.is_some()).count();
        eprintln!("[NS_DS41_REPLICA: copies of {n} of the {} files in {}; {}% of the experts read from them]", paths.len(), dir.display(), share * 100 / 128);
        (n > 0).then_some(Replica { files, share })
    }).as_ref()
}

/// A page-aligned buffer of a reader thread's own for O_DIRECT reads
struct DirectBuf {
    ptr: *mut u8,
    cap: usize,
}
impl DirectBuf {
    fn get(&mut self, n: usize) -> &mut [u8] {
        if n > self.cap {
            if !self.ptr.is_null() {
                // SAFETY: allocated below with this layout
                unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.cap, 4096).unwrap()) };
            }
            self.cap = n.next_multiple_of(1 << 20);
            // SAFETY: a non-zero size; freed above or in Drop with the same layout
            self.ptr = unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(self.cap, 4096).unwrap()) };
        }
        // SAFETY: cap >= n bytes allocated, owned by this value
        unsafe { std::slice::from_raw_parts_mut(self.ptr, n) }
    }
}
impl Drop for DirectBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated in get with this layout
            unsafe { std::alloc::dealloc(self.ptr, std::alloc::Layout::from_size_align(self.cap, 4096).unwrap()) };
        }
    }
}
thread_local! {
    static DBUF: std::cell::RefCell<DirectBuf> = const { std::cell::RefCell::new(DirectBuf { ptr: std::ptr::null_mut(), cap: 0 }) };
}

/// Decode's file reads go O_DIRECT (NS_DS41_ODIRECT, the cards' setting)
fn dio_decode() -> bool {
    env_usize("NS_DS41_ODIRECT", 0) != 0
}
/// Decode's and the load's O_DIRECT reads: their count, the time in the reads and the time copying out of the bounce buffer
/// (NS_DS41_BREAKDOWN reports them; a read straight into a pinned staging slot fails: EFAULT, the driver's pinned pages
/// cannot be pinned again for the drive's DMA)
pub static DIO_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DIO_READ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static DIO_COPY_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes [at, at + dst.len()) of `file` (opened O_DIRECT) into dst: the 4 KiB-aligned span around them read into the
/// thread's own buffer, the wanted part copied out
fn pread_direct(file: &std::fs::File, at: u64, dst: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let a = at & !4095;
    let end = (at + dst.len() as u64 + 4095) & !4095;
    DBUF.with(|b| {
        let mut b = b.borrow_mut();
        let buf = b.get((end - a) as usize);
        let want = (at - a) as usize + dst.len();
        let mut got = 0;
        let t0 = Instant::now();
        // (the last bytes of a file are short of the aligned span: enough is enough)
        while got < want {
            let k = file.read_at(&mut buf[got..], a + got as u64)?;
            if k == 0 {
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "past the end of the file"));
            }
            got += k;
        }
        let t1 = Instant::now();
        dst.copy_from_slice(&buf[(at - a) as usize..want]);
        DIO_READ_NS.fetch_add(t1.duration_since(t0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        DIO_COPY_NS.fetch_add(t1.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        DIO_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    })
}

/// A slab of expert tensor `t` (bytes [off, off + dst.len()) of it): O_DIRECT when the files opened so, else buffered
fn read_slab(m: &Model, t: &Tensor, off: u64, dst: &mut [u8], force: bool) -> Result<()> {
    let direct = direct_files(&m.file.paths, force);
    if let Some(c) = replica(&m.file.paths).and_then(|r| r.pick(t.shard, t.offset + off, direct.is_some())) {
        use std::os::unix::fs::FileExt;
        return if direct.is_some() { pread_direct(c, t.offset + off, dst) } else { c.read_exact_at(dst, t.offset + off) }.map_err(e);
    }
    if let Some(files) = direct {
        return pread_direct(&files[t.shard], t.offset + off, dst).map_err(e);
    }
    m.file.read_into(t, off, dst).map_err(e)
}

/// The file reads of expert `x` of a layer into the memory at `dst` (its span): a VQ expert is one range of the blob, a
/// ggml-typed one three slabs, one in each merged tensor (a job each, on different threads)
/// (`direct`: the reads go O_DIRECT - each slab's parts by NS_DS41_SPLIT_READ)
fn expert_segs(vq: &LayerVq, x: u64, dst: usize, direct: bool) -> Vec<Seg> {
    match &vq.std {
        Some(_) => (0..3).filter_map(|i| {
            let (t, off, n, _) = vq.mat_of(x, i)?;
            Some(slab_segs(t.shard, t.offset + off, n, dst + vq.mat_at(x, i), direct))
        }).flatten().collect(),
        None => vec![(vq.blob.shard, vq.blob.offset + vq.starts[x as usize], vq.span, dst, 0)],
    }
}

/// Where an expert is.
#[derive(Clone, Copy, Debug)]
enum Loc {
    V(usize),
    R(usize),
}

/// The routed experts of some of a GPU's layers (of one span size), in an exclusive two-level cache: VRAM slots and
/// pinned host slots hold different experts; a VRAM miss swaps (the least recently used VRAM expert down to a free
/// host slot, the wanted one up); what neither holds is read from the file (deepseek4's store).
struct Store {
    vram: Vec<DevBuf>,
    host: Vec<HostBuf>,
    slot_bytes: usize,
    per_chunk: usize,
    loc: HashMap<(u64, u64), Loc>,
    vowner: Vec<Option<(u64, u64)>>,
    vused: Vec<u64>,
    rfree: Vec<usize>,
    /// each host slot's expert and the tick it was last used (moved down or read in place); a ticket after the GPU's
    /// work so far, taken once a tick before a host slot is given up (products may still read it in place)
    rowner: Vec<Option<(u64, u64)>>,
    rused: Vec<u64>,
    rmark: Option<i64>,
    tick: u64,
    hits: u64,
    misses: u64,
    from_host: u64,
    from_file: u64,
    direct: u64,
    rwrite: HashMap<usize, i64>,
    /// the copy up last reading each host slot (a copy down into it waits for it)
    rread: HashMap<usize, i64>,
    /// the slots' payload addresses on the GPU (the slot table's entries are copied from here), and the zeroing of a
    /// slot's last expert in the table that a copy up into it waits for
    slotaddr: Option<DevBuf>,
    vzero: HashMap<usize, i64>,
    n_expert: usize,
    down_any: Option<i64>,
    vfill: HashMap<usize, i64>,
    last_up: Option<i64>,
    /// this ensure call's last gate | up part copied up (NS_DS41_COPY_SPLIT: an expert's copy up in two, gate | up first)
    gu_last: Option<i64>,
    prefetched: HashMap<(u64, u64), i64>,
    usage: HashMap<(u64, u64), u64>,
    base: usize,
    lend: usize,
    lent: bool,
    /// the lent slots' byte offset in the big arena, and how many of them (from the first) a prompt pass took back
    /// (unusable until decode lends them again)
    lend_at: usize,
    taken: usize,
    /// the lent slots' chunk of `vram` (the big arena), then the passes' reserve's: xlend more slots after them, in chunk
    /// x_chunk, the first x_on of them in use (allocated from what decode leaves free, given back before a pass that needs it)
    lend_chunk: usize,
    xlend: usize,
    x_chunk: usize,
    x_on: usize,
    pf_issued: u64,
    pf_used: u64,
    /// pinned staging slots for experts read from the file (copied up from there on the copy lane, not through a
    /// queue drain), and the copy last reading each
    stage: HostBuf,
    stage_tk: Vec<Option<i64>>,
    /// a read ahead writing each staging slot, and the reads ahead by expert: (layer, expert) -> (slot, its read)
    stage_rd: Vec<Option<Arc<RDone>>>,
    ahead: HashMap<(u64, u64), (usize, Arc<RDone>)>,
    stage_next: usize,
    /// a staging slot holding an expert read for this step whose copy up is not queued yet (a read ahead taken, or
    /// stage_reads'): no other read may take it until then
    stage_held: Vec<bool>,
    /// NS_DS41_TRACE_EXPERTS: this call's moves, its file reads' time, and whether the store's state was written yet
    xt: String,
    xt_file: u64,
    xt_snap: bool,
}

/// the file reads a layer takes at once (in parallel, into the staging slots)
const STAGE: usize = 16;

/// Every expert of `need` (layer l) in a host slot marked used this tick, before any victim is chosen: a copy down
/// (NS_DS41_HOST_LRU, host_victim) never takes the slot a copy up of this call is still to read - with a full tier the
/// least recently used slot could be the wanted expert's own, the copy down landing before the copy up read it (the VRAM
/// slot given the moved-down expert's bytes, the host slot freed while it held it)
fn protect_sources(loc: &HashMap<(u64, u64), Loc>, rused: &mut [u64], l: u64, need: &[u64], tick: u64) {
    for &ex in need {
        if let Some(Loc::R(r)) = loc.get(&(l, ex)) {
            rused[*r] = tick;
        }
    }
}

/// A full host tier's slot to give back to the file (NS_DS41_HOST_LRU): the least recently used one not used this tick
/// (the highest first among equals)
fn host_victim(rowner: &[Option<(u64, u64)>], rused: &[u64], tick: u64) -> Option<usize> {
    (0..rowner.len()).filter(|&i| rowner[i].is_some() && rused[i] != tick).min_by_key(|&i| (rused[i], std::cmp::Reverse(i)))
}

/// The store's places agree: every expert's place names it as its owner and every owner's expert is placed there (a
/// bijection), no host slot both free and owned, none free twice (NS_DS41_CHECK_PLACES=1 checks after each ensure)
fn places_ok(loc: &HashMap<(u64, u64), Loc>, vowner: &[Option<(u64, u64)>], rowner: &[Option<(u64, u64)>], rfree: &[usize]) -> std::result::Result<(), String> {
    for (k, at) in loc {
        let owner = match *at {
            Loc::V(s) => vowner.get(s).copied().flatten(),
            Loc::R(r) => rowner.get(r).copied().flatten(),
        };
        if owner != Some(*k) {
            return Err(format!("expert {k:?} placed at {at:?}, whose owner is {owner:?}"));
        }
    }
    for (s, o) in vowner.iter().enumerate() {
        if let Some(k) = o {
            if !matches!(loc.get(k), Some(Loc::V(x)) if *x == s) {
                return Err(format!("VRAM slot {s} owned by {k:?}, placed at {:?}", loc.get(k)));
            }
        }
    }
    let mut free = vec![false; rowner.len()];
    for &r in rfree {
        if r >= rowner.len() || free[r] {
            return Err(format!("host slot {r} free twice or out of range"));
        }
        free[r] = true;
    }
    for (r, o) in rowner.iter().enumerate() {
        if let Some(k) = o {
            if free[r] {
                return Err(format!("host slot {r} free and owned by {k:?}"));
            }
            if !matches!(loc.get(k), Some(Loc::R(x)) if *x == r) {
                return Err(format!("host slot {r} owned by {k:?}, placed at {:?}", loc.get(k)));
            }
        }
    }
    Ok(())
}

/// Staging slots a step held for its reads whose copies up will not be queued (an error stopped the step) given back - the
/// ones already copied up are free already. Every read into them has ended (waited for or joined), so none writes them
/// after; without this each failed read kept its slot held for good, and a few failures took the whole staging pool
fn release_held(held: &mut [bool], ks: impl IntoIterator<Item = usize>) {
    for k in ks {
        held[k] = false;
    }
}

/// The expert stores' places checked after each ensure (NS_DS41_CHECK_PLACES=1; a test's switch, a pass over the store)
fn check_places() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_CHECK_PLACES", 0) != 0)
}

impl Store {
    /// NS_DS41_TRACE_EXPERTS: the store's state, once, before its first decode event
    fn xt_snapshot(&mut self, gpu: usize, si: usize) {
        if self.xt_snap {
            return;
        }
        self.xt_snap = true;
        let v: Vec<serde_json::Value> = (0..self.vowner.len()).filter_map(|s| self.vowner[s].map(|(l, x)| serde_json::json!([s, l, x, self.vused[s]]))).collect();
        let r: Vec<serde_json::Value> = (0..self.rowner.len()).filter_map(|s| self.rowner[s].map(|(l, x)| serde_json::json!([s, l, x, self.rused[s]]))).collect();
        let usable: String = (0..self.vowner.len()).map(|s| if self.usable(s) { '1' } else { '0' }).collect();
        let pref: Vec<serde_json::Value> = self.prefetched.keys().map(|(l, x)| serde_json::json!([l, x])).collect();
        crate::xtrace::experts(&serde_json::json!({"t": "S", "g": gpu, "si": si, "sb": self.slot_bytes, "nv": self.vowner.len(), "nr": self.rowner.len(),
            "spare": spare_slots(), "lru": host_lru(), "tick": self.tick, "usable": usable, "v": v, "r": r, "rfree": self.rfree, "pref": pref,
            "uv": self.vused.iter().filter(|&&u| u > 0).count()}).to_string());
    }
    /// The `k` slots to fill next: empty ones first, then the least recently used (a partial selection: a store has
    /// thousands of slots, a layer's misses a few - sorting them all was the host's turn between router and products)
    fn victims(&self, tick: u64, k: usize) -> Vec<usize> {
        let key = |i: usize| if self.vowner[i].is_none() { 0 } else { self.vused[i] + 1 };
        let mut order: Vec<usize> = (0..self.vowner.len()).filter(|&i| self.vused[i] != tick && self.usable(i)).collect();
        if k < order.len() {
            if k == 0 {
                return Vec::new();
            }
            order.select_nth_unstable_by_key(k - 1, |&i| (key(i), i));
            order.truncate(k);
        }
        order.sort_by_key(|&i| (key(i), i));
        order
    }
    fn vat(&self, s: usize) -> (usize, usize) {
        if s >= self.base {
            let k = s - self.base;
            if k < self.lend {
                return (self.lend_chunk, k * self.slot_bytes);
            }
            return (self.x_chunk, (k - self.lend) * self.slot_bytes);
        }
        (s / self.per_chunk, (s % self.per_chunk) * self.slot_bytes)
    }
    fn usable(&self, s: usize) -> bool {
        s < self.base || if s < self.base + self.lend { self.lent && s - self.base >= self.taken } else { s - self.base - self.lend < self.x_on }
    }
    /// The slots' payload addresses on the GPU, a u64 each
    fn slot_addrs(&self) -> Vec<u8> {
        (0..self.vowner.len()).flat_map(|s| {
            let (ch, o) = self.vat(s);
            (self.vram[ch].ptr() as u64 + o as u64).to_le_bytes()
        }).collect()
    }
    fn rat(&self, r: usize) -> (usize, usize) {
        (r / self.per_chunk, (r % self.per_chunk) * self.slot_bytes)
    }
}

/// A layer's pass of the Looped adapter: (pass, the adapter) - (0, None) without it
type LoopPass<'a> = (usize, Option<&'a crate::looped::Looped>);

/// the next layer's file experts a prompt pass already started: (layer, expert -> pinned slot and its reads)
/// A layer's experts being read into the pinned prompt slots: expert -> its slot and its reads' completion
type ReadMap = HashMap<u64, (usize, Arc<RDone>)>;
type PreReads = Option<(u64, ReadMap)>;

/// One GPU's share of the model.
pub struct Part {
    ops: Ops,
    pub arena: Arena,
    big: DevBuf,
    small: DevBuf,
    pub layers: Range<u64>,
    mats: BTreeMap<(u64, Role), Mat>,
    vecs: BTreeMap<(u64, Role), DevBuf>,
    /// o_a's groups as matrices of their own
    groups: BTreeMap<u64, Vec<Mat>>,
    scratch: DevBuf,
    /// Q8_1 of up to MMVQ_COLS rows
    q8: DevBuf,
    /// the routers' biases on the host
    biases: Mutex<HashMap<u64, Arc<Vec<f32>>>>,
    /// per layer, the std kernel's table for the grouped o_a at one row (a Q8_0 / Q6_K o_a): 8 groups' pointers, then meta
    oa_tab: Mutex<HashMap<u64, Arc<DevBuf>>>,
    /// the next layer's file experts a prompt pass already started reading (layer, expert -> pinned slot and its reads)
    pre_reads: Mutex<PreReads>,
    /// a prompt pass's layer to read ahead after the part's last (its first, when another chunk follows: NS_DS41_PROMPT_EARLY)
    wrap: Mutex<Option<u64>>,
    /// the reads of the layer after next a prompt pass started in the slots its waves gave up (NS_DS41_PROMPT_AHEAD2)
    pre2: Mutex<PreReads>,
    /// the last `ensure`'s last gate | up part copied up (Store::gu_last; NS_DS41_COPY_SPLIT)
    gu_ticket: Mutex<Option<i64>>,
    vq: HashMap<u64, LayerVq>,
    cbs: HashMap<u64, DevBuf>,
    /// the codebooks as float32 (the decode products' weights without a conversion each)
    cbf: HashMap<u64, DevBuf>,
    /// and as fp16 (exact), for the variants that gather 16 bytes an index
    cbh: HashMap<u64, DevBuf>,
    /// the decode products' kernel variant by index width: [gate | up, down] (measured at load: vq_pick)
    vq_pick: HashMap<usize, [i32; 2]>,
    /// the expert stores (one a slot size) and each (layer, slot size)'s - an expert's slot size is LayerVq::slot_of: one
    /// for every expert of a layer but the XQ file's, whose experts' sizes follow their types
    stores: Vec<Mutex<Store>>,
    store_of: HashMap<(u64, usize), usize>,
    /// the towers' experts, all in VRAM (the last part): a buffer a tower
    draft: HashMap<u64, DevBuf>,
    hold: std::sync::atomic::AtomicBool,
    /// VRAM held back at load for the sessions' caches (kept free when the passes' reserve is lent), and whether a lend
    /// of that reserve is due (after load and after each pass that took it back)
    kv_reserve: usize,
    x_due: std::sync::atomic::AtomicBool,
    x_first: std::sync::atomic::AtomicBool,
    /// a pass took lent slots or reserve buffers back: decode's next step lends them again
    relend: std::sync::atomic::AtomicBool,
    pub expert_slots: usize,
    pub host_slots: usize,
    pub weight_bytes: u64,
    up: Mutex<(HostBuf, usize)>,
    back: Mutex<HostBuf>,
    /// the index sources' picks [prefill_chunk][top_k] and the candidate source's blocks [prefill_chunk][cand_top],
    /// kept for the layers after them in a pass
    sel: DevBuf,
    cand: DevBuf,
    /// the compressor's position terms (zero: V4.1 has none) for the pooling kernel
    zeros: DevBuf,
    /// a prompt pass's staging slots in VRAM for the experts in host memory or the file (copied up on the copy lane while
    /// the others are multiplied; none when NS_DS41_PROMPT_RING=0): the buffer and its slots' size
    ring: Option<(DevBuf, usize)>,
    /// the ticket after the last pass's readers of the ring (its next copies wait for it)
    ring_free: Mutex<Option<i64>>,
    /// decode's reads ahead of the file's experts (None: NS_DS41_FILE_AHEAD=0)
    reader: Option<FileReader>,
    /// the slot table the GPU routes decode by: [layer][expert] -> the VRAM payload's address, 0 when not in VRAM
    devtab: DevBuf,
    /// the XQ file's: [layer][expert] -> its type word (LayerVq::tag) and its up's place in its slot / 256 (bits 16-31)
    /// for the GPU routing's tables
    xtags: Option<DevBuf>,
    /// a prompt pass's pinned slots for the experts only the file holds: read on threads while the GPU multiplies the
    /// others, then copied up through the ring; the copy last reading each slot
    pstage: Option<PStage>,
    /// the margin gate's: the second set's experts' places by layer, VRAM for one layer's routed experts of it, and whether the
    /// pass running now reads them
    xv: HashMap<u64, LayerVq>,
    xbuf: Option<DevBuf>,
    exact_pass: std::sync::atomic::AtomicBool,
}

/// A part's teardown (a load that failed past the readers, an unload): the readers stopped and joined first (their reads
/// write the stores' and the prompt slots' pinned buffers, dropped after this), then the GPU's queues drained (copies up
/// still reading those buffers) - fields drop only after this
impl Drop for Part {
    fn drop(&mut self) {
        drop(self.reader.take());
        let _ = self.ops.gpu.sync();
    }
}

/// A prompt pass's pinned slots for the file's experts: the buffer, a slot's bytes, the copy last reading each, and the read
/// last writing each (claim_slot)
type PStage = (Mutex<HostBuf>, usize, Mutex<Vec<Option<i64>>>, Mutex<Vec<Option<Arc<RDone>>>>);

/// Before pinned slot s is read into again: the read last writing it given up or ended (RDone::quiesce). A read nobody
/// waited for - the next layer's guess its routing did not pick, a pass that ended early - could otherwise still be queued
/// (the readers take a layer's own reads before an older one for a later layer) and write over the slot's new expert
fn claim_slot(rds: &mut [Option<Arc<RDone>>], s: usize) {
    if let Some(r) = rds[s].take() {
        r.quiesce();
    }
}

/// The slots of `cand` in its order, the ones no read is writing first (a busy one is claimed only when the free run out)
fn idle_first(rds: &[Option<Arc<RDone>>], cand: impl Iterator<Item = usize>) -> Vec<usize> {
    let (mut idle, busy): (Vec<usize>, Vec<usize>) = cand.partition(|&s| rds[s].as_ref().is_none_or(|r| r.is_done()));
    idle.extend(busy);
    idle
}

/// Reads into pinned slots, (slot, the expert's parts) a job: each slot claimed (claim_slot) and its read registered
/// before its parts are queued; their completions in `jobs`' order
fn submit_slot_reads(rd: &FileReader, rds: &mut [Option<Arc<RDone>>], jobs: Vec<(usize, Vec<Seg>)>, later: bool) -> Result<Vec<Arc<RDone>>> {
    let mut out = Vec::with_capacity(jobs.len());
    for (s, segs) in jobs {
        claim_slot(rds, s);
        let done = Arc::new(RDone::new(segs.len()));
        rds[s] = Some(done.clone());
        rd.send_all(segs, &done, true, later)?;
        out.push(done);
    }
    Ok(out)
}

/// The margin gate's second GGUF set: its model and every layer's experts' places in it (NS_DS41_GATE_EXPERTS)
struct GateSet {
    m: Model<'static>,
    tok: Option<nextsycl_tok::Tokenizer>,
}

/// Decode's file reads ahead: a few threads with their own handles on the model's files, reading an expert's bytes into
/// a pinned staging slot while the GPU works (the next layer's likely experts, from its router's guess). Dropping it
/// stops the threads and waits for them: the jobs still queued end with an error (nothing waits on them forever), the
/// reads under way end first (their buffers are the part's, alive until then - Part::drop drops the reader first)
struct FileReader {
    q: Arc<RQueue>,
    threads: Vec<std::thread::JoinHandle<()>>,
}
/// A test's hook: called by a reader thread with a job's part just before it reads it
type RHook = Arc<dyn Fn(Seg) + Send + Sync>;
/// The readers' jobs: the urgent ones (a layer's own reads, decode's) before those for a later layer (a prompt's reads of the
/// next layer started early: NS_DS41_PROMPT_PRIO), each in order; `closed` ends the threads
struct RQueue {
    jobs: Mutex<(std::collections::VecDeque<RJob>, std::collections::VecDeque<RJob>, bool)>,
    cv: std::sync::Condvar,
    hook: Option<RHook>,
}
impl FileReader {
    /// Queues `job`; `later`: behind every urgent job (a read for a later layer). An error (the readers ended) ends the
    /// job's part as failed, so its done count still reaches zero
    fn send(&self, job: RJob, later: bool) -> Result<()> {
        let mut g = self.q.jobs.lock().unwrap();
        if g.2 {
            drop(g);
            job.done.abandon("the expert readers ended");
            return Err(Error("the expert readers ended".into()));
        }
        if later && prompt_prio() { g.1.push_back(job) } else { g.0.push_back(job) }
        drop(g);
        self.q.cv.notify_one();
        Ok(())
    }
    /// An expert's parts queued, all for `done`; a part not queued (the readers ended) ends as failed with the rest
    fn send_all(&self, segs: Vec<Seg>, done: &Arc<RDone>, direct: bool, later: bool) -> Result<()> {
        let mut it = segs.into_iter();
        while let Some(seg) = it.next() {
            if let Err(e) = self.send(RJob { seg, done: done.clone(), direct }, later) {
                for _ in it {
                    done.abandon("the expert readers ended");
                }
                return Err(e);
            }
        }
        Ok(())
    }
}
impl Drop for FileReader {
    fn drop(&mut self) {
        // no new jobs; the queued ones end failed (their waiters see the error); then the threads, each after its read
        let queued: Vec<RJob> = {
            let mut g = self.q.jobs.lock().unwrap();
            g.2 = true;
            let mut v: Vec<RJob> = g.0.drain(..).collect();
            v.extend(g.1.drain(..));
            v
        };
        self.q.cv.notify_all();
        for j in queued {
            j.done.abandon("the expert readers ended");
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
/// A prompt pass's reads for later layers (the next layer's, a part's first layer's) queued behind a layer's own
/// (NS_DS41_PROMPT_PRIO, default 1; 0: one queue in order)
fn prompt_prio() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_PROMPT_PRIO", 1) != 0)
}
struct RJob {
    /// what to read where (Seg): a VQ expert is one range of the file, a ggml-typed one three slabs or their parts (a job
    /// each, on different threads)
    seg: Seg,
    /// a prompt pass's read: O_DIRECT (NS_DS41_PROMPT_ODIRECT), past the page cache
    direct: bool,
    done: Arc<RDone>,
}
/// The reads of one expert (a job each): the count left, the first error, the parts being read now, and whether the
/// expert was given up (an unused read ahead whose slot is read into again: its parts not started are skipped)
struct RDone {
    state: Mutex<RState>,
    cv: std::sync::Condvar,
}
struct RState {
    /// when the last part ended (NS_DS41_WAVE_TRACE)
    end: Option<Instant>,
    left: usize,
    err: Option<String>,
    active: usize,
    cancelled: bool,
}
impl RDone {
    fn new(reads: usize) -> RDone {
        RDone { state: Mutex::new(RState { end: None, left: reads, err: None, active: 0, cancelled: false }), cv: std::sync::Condvar::new() }
    }
    /// A reader thread about to read a part: false (the part skipped, ended as failed) when the expert was given up
    fn begin(&self) -> bool {
        let mut g = self.state.lock().unwrap();
        if g.cancelled {
            drop(g);
            self.abandon("an unused read given up");
            return false;
        }
        g.active += 1;
        true
    }
    /// A part `begin` started has ended
    fn finish(&self, r: std::result::Result<(), String>) {
        let mut g = self.state.lock().unwrap();
        g.active -= 1;
        g.left -= 1;
        if g.left == 0 && crate::xtrace::wave_on() {
            g.end = Some(Instant::now());
        }
        if let (Err(x), None) = (r, &g.err) {
            g.err = Some(x);
        }
        self.cv.notify_all();
    }
    /// A part that will not be read (never started) ended as failed
    fn abandon(&self, why: &str) {
        let mut g = self.state.lock().unwrap();
        g.left -= 1;
        if g.left == 0 && crate::xtrace::wave_on() {
            g.end = Some(Instant::now());
        }
        if g.err.is_none() {
            g.err = Some(why.into());
        }
        self.cv.notify_all();
    }
    fn is_done(&self) -> bool {
        self.state.lock().unwrap().left == 0
    }
    /// when it ended (NS_DS41_WAVE_TRACE; None: not yet)
    fn ended(&self) -> Option<Instant> {
        self.state.lock().unwrap().end
    }
    /// No part of it writes its slot any more once this returns: the parts not started are given up (they end failed), the
    /// ones being read are waited for. For a read nobody will use (its slot about to be read into again)
    fn quiesce(&self) {
        let mut g = self.state.lock().unwrap();
        if g.left == 0 {
            return;
        }
        g.cancelled = true;
        while g.active > 0 {
            g = self.cv.wait(g).unwrap();
        }
    }
    fn wait(&self) -> Result<()> {
        let mut g = self.state.lock().unwrap();
        while g.left > 0 {
            g = self.cv.wait(g).unwrap();
        }
        g.err.clone().map_or(Ok(()), |x| Err(Error(x)))
    }
}
impl FileReader {
    fn new(paths: &[std::path::PathBuf], threads: usize) -> Result<FileReader> {
        Self::with_hook(paths, threads, None)
    }
    fn with_hook(paths: &[std::path::PathBuf], threads: usize, hook: Option<RHook>) -> Result<FileReader> {
        let files: Vec<Arc<std::fs::File>> = paths.iter().map(|p| std::fs::File::open(p).map(Arc::new).map_err(|e| Error(format!("{}: {e}", p.display()))))
            .collect::<Result<_>>()?;
        let q = Arc::new(RQueue { jobs: Mutex::new((Default::default(), Default::default(), false)), cv: std::sync::Condvar::new(), hook });
        // decode's reads as NS_DS41_ODIRECT says; a prompt's past the page cache (NS_DS41_PROMPT_ODIRECT): buffered, a
        // 2,561-token prompt's ~70 GB of XQ experts went through the page cache beside ~45 GiB of pinned memory, and its
        // reclaim stalled the readers for seconds (the same prompt 16 s or 35 s)
        let direct = direct_files(paths, false);
        let pdirect = if prompt_odirect() { direct_files(paths, true) } else { direct.clone() };
        let rep = replica(paths);
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let (q, files, direct, pdirect) = (q.clone(), files.clone(), direct.clone(), pdirect.clone());
            handles.push(std::thread::spawn(move || loop {
                let job = {
                    let mut g = q.jobs.lock().unwrap();
                    loop {
                        if g.2 {
                            return;
                        }
                        if let Some(j) = g.0.pop_front().or_else(|| g.1.pop_front()) {
                            break j;
                        }
                        g = q.cv.wait(g).unwrap();
                    }
                };
                if !job.done.begin() {
                    continue;
                }
                if let Some(h) = &q.hook {
                    h(job.seg);
                }
                use std::os::unix::fs::FileExt;
                let (shard, at, len, dst, drive) = job.seg;
                // SAFETY: the job's staging slot is its own (read_ahead, start_reads_at) until its done flag is set and waited
                // for or the read given up (quiesce waits for this part), the pinned buffer alive until the reader is dropped
                let b = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, len) };
                let d = if job.direct { &pdirect } else { &direct };
                let r = match d {
                    // SAFETY: the part is the job's own (above)
                    Some(d) => unsafe { read_seg_direct(d, rep, job.seg) },
                    None => match rep.and_then(|r| if drive == 1 { None } else { r.pick(shard, at, false) }) {
                        Some(c) => c.read_exact_at(b, at),
                        None => files[shard].read_exact_at(b, at),
                    },
                };
                job.done.finish(r.map_err(|e| format!("reading an expert: {e}")));
            }));
        }
        Ok(FileReader { q, threads: handles })
    }
}

/// Where a prompt pass reads an expert from (Part::locate)
enum Src {
    V(DevBuf),
    R(DevBuf),
    F,
}

/// The pass-wide state the attention layers hand down: whether the last index source picked (its top-k rows in
/// `Part::sel`) and whether the candidate source kept blocks (`Part::cand`)
#[derive(Clone, Copy, Default)]
struct Shared {
    sel: bool,
    cand: bool,
}

impl Part {
    /// The experts' layout the running pass reads: the margin gate's second set in a recomputation, the model's otherwise
    fn evq(&self, l: u64) -> &LayerVq {
        if self.exact_pass.load(std::sync::atomic::Ordering::Relaxed) && !gate_self() { &self.xv[&l] } else { &self.vq[&l] }
    }

    /// The second set's experts `need` of layer l, read from its file into `xbuf` (buffered: a repeated expert from the page
    /// cache): a view of each. The queue is drained first: the layer before's products may still read the buffer
    fn exact_slots(&self, m: &Model, l: u64, need: &[u64]) -> Result<Vec<DevBuf>> {
        let (buf, vq) = (self.xbuf.as_ref().ok_or("the margin gate has no buffer")?, &self.xv[&l]);
        if need.len() * vq.span.next_multiple_of(256) > buf.len {
            return Err(Error(format!("the margin gate's buffer: {} experts of {} bytes in {}", need.len(), vq.span, buf.len)));
        }
        self.ops.gpu.sync()?;
        let tr = Instant::now();
        let mut hosts: Vec<Vec<u8>> = need.iter().map(|_| vec![0u8; vq.span]).collect();
        let read: Vec<Result<()>> = std::thread::scope(|sc| {
            let hs: Vec<_> = hosts.iter_mut().zip(need).map(|(h, &x)| sc.spawn(move || -> Result<()> {
                for i in 0..3 {
                    let (t, off, n, _) = vq.mat_of(x, i).ok_or("an expert's matrix")?;
                    let at = vq.mat_at(x, i);
                    // from the set's own files: read_slab's handles are the model's
                    m.file.read_into(t, off, &mut h[at..at + n]).map_err(e)?;
                }
                Ok(())
            })).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("a gate reader panicked".into())))).collect()
        });
        read.into_iter().collect::<Result<()>>()?;
        GATE_READ_NS.fetch_add(tr.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let span = vq.span.next_multiple_of(256);
        hosts.iter().enumerate().map(|(k, h)| {
            buf.write(k * span, h)?;
            buf.view(k * span, span)
        }).collect()
    }

    fn mat(&self, l: u64, r: Role) -> Result<&Mat> {
        self.mats.get(&(l, r)).ok_or_else(|| Error(format!("block {l}: matrix {r:?} not on this GPU")))
    }
    fn vec(&self, l: u64, r: Role) -> Result<&DevBuf> {
        self.vecs.get(&(l, r)).ok_or_else(|| Error(format!("block {l}: vector {r:?} not on this GPU")))
    }

    /// `data` into dst in queue order: through the pinned ring, copied by a kernel (big ones by write_async)
    fn upload(&self, dst: &DevBuf, data: &[u8]) -> Result<()> {
        let n = data.len();
        let mut r = self.up.lock().unwrap();
        if n == 0 || !n.is_multiple_of(4) || n > r.0.len / 4 {
            drop(r);
            return dst.write_async(0, data);
        }
        if r.1 + n > r.0.len {
            self.ops.gpu.sync()?;
            r.1 = 0;
        }
        let off = r.1;
        r.0.as_mut_slice()[off..off + n].copy_from_slice(data);
        r.1 = (off + n).next_multiple_of(64);
        let src = r.0.device_view(off, n)?;
        self.ops.kcopy(dst, 0, &src, 0, n)?;
        Ok(())
    }

    /// Floats of device buffers read back through the pinned ring by kernels (None: they do not fit it)
    #[allow(clippy::type_complexity)]
    fn read_start(&self, xs: &[(&DevBuf, usize)]) -> Result<Option<(i64, Vec<(usize, usize)>)>> {
        let back = self.back.lock().unwrap();
        let total: usize = xs.iter().map(|(_, n)| (n * 4).next_multiple_of(64)).sum();
        if total > back.len {
            return Ok(None);
        }
        let (mut at, mut spans, mut tk) = (0, Vec::new(), 0);
        for (x, n) in xs {
            tk = self.ops.kcopy(&back.device_view(at, n * 4)?, 0, x, 0, n * 4)?;
            spans.push((at, n * 4));
            at += (n * 4).next_multiple_of(64);
        }
        Ok(Some((tk, spans)))
    }
    fn read_finish(&self, tk: i64, spans: &[(usize, usize)]) -> Result<Vec<Vec<f32>>> {
        self.ops.ticket_wait(tk)?;
        let back = self.back.lock().unwrap();
        Ok(spans.iter().map(|(a, b)| back.as_slice()[*a..a + b].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()).collect())
    }
    fn read_f32(&self, x: &DevBuf, n: usize) -> Result<Vec<f32>> {
        match self.read_start(&[(x, n)])? {
            Some((tk, spans)) => Ok(self.read_finish(tk, &spans)?.into_iter().next().unwrap_or_default()),
            None => Ok(x.view(0, n * 4)?.to_f32()?),
        }
    }
    /// Rows of x ([rows, d] floats) read back, by row (the stand-ins' prompt rows; rows out of x's range are left out)
    fn read_rows(&self, x: &DevBuf, d: usize, rows: &[usize]) -> Result<HashMap<usize, Vec<f32>>> {
        let ok: Vec<usize> = rows.iter().copied().filter(|r| (r + 1) * d * 4 <= x.len).collect();
        let mut out = HashMap::with_capacity(ok.len());
        let per = (BACK_BYTES / (d * 4).next_multiple_of(64)).max(1);
        for part in ok.chunks(per) {
            let views: Vec<DevBuf> = part.iter().map(|r| x.view(r * d * 4, d * 4)).collect::<Result<_>>()?;
            let spans: Vec<(&DevBuf, usize)> = views.iter().map(|v| (v, d)).collect();
            let got = match self.read_start(&spans)? {
                Some((tk, sp)) => self.read_finish(tk, &sp)?,
                None => views.iter().map(|v| v.to_f32()).collect::<Result<_>>()?,
            };
            out.extend(part.iter().copied().zip(got));
        }
        Ok(out)
    }

    /// What decode leaves free of the passes' reserve, lent to the stores as more expert slots (NS_DS41_LEND_RESERVE): the
    /// VRAM free now less NS_DS41_FREE_GIB, the sessions' held-back caches and 1 GiB for decode's own allocations, shared
    /// by the stores' sizes. The first lend fixes the slot counts; a later one (after a pass took the reserve back) lends
    /// what fits of them. The new slots are filled at once from the pinned host tier, its first slots (the
    /// profile's next experts at load): the copies up beside the work, the host slots they free taking VRAM's victims later
    fn lend_reserve(&self) -> Result<()> {
        let Some(free) = self.ops.gpu.memory()?.1 else { return Ok(()) };
        let room = (free as usize).saturating_sub(keep_free() + self.kv_reserve + (1 << 30));
        let mut cs: Vec<_> = self.stores.iter().map(|s| s.lock().unwrap()).collect();
        let weight: usize = cs.iter().map(|c| c.slot_bytes * c.base).sum::<usize>().max(1);
        // a store's share of the room, in slots; a later lend (a pass took back some stores' reserve): each of those its
        // first count again while the room lasts, the stores still holding theirs left as they are
        let mut left = room;
        let want: Vec<usize> = cs.iter().map(|c| {
            if c.x_on > 0 {
                return 0;
            }
            let n = if c.xlend > 0 { c.xlend.min(left / c.slot_bytes) } else { (room as u128 * (c.slot_bytes * c.base) as u128 / weight as u128) as usize / c.slot_bytes };
            left = left.saturating_sub(n * c.slot_bytes);
            n
        }).collect();
        let mut lent = 0;
        for (c, &n) in cs.iter_mut().zip(&want) {
            let c = &mut **c;
            if n == 0 {
                continue;
            }
            let buf = DevBuf::new(&self.ops.gpu, n * c.slot_bytes)?;
            if c.xlend == 0 {
                c.vram.push(buf);
                c.x_chunk = c.vram.len() - 1;
                c.xlend = n;
                let nv = c.vowner.len();
                c.vowner.resize(nv + n, None);
                c.vused.resize(nv + n, 0);
            } else {
                let xc = c.x_chunk;
                c.vram[xc] = buf;
            }
            c.x_on = n;
            let addrs = c.slot_addrs();
            let b = DevBuf::new(&self.ops.gpu, addrs.len().max(8))?;
            b.write(0, &addrs)?;
            c.slotaddr = Some(b);
            // filled from the host tier's first slots
            let sb = c.slot_bytes;
            let x0 = c.base + c.lend;
            let from: Vec<(usize, (u64, u64))> = (0..c.rowner.len()).filter_map(|r| c.rowner[r].map(|v| (r, v))).take(n).collect();
            for (k, (r, key)) in from.into_iter().enumerate() {
                let sl = x0 + k;
                let (vch, vo) = c.vat(sl);
                let (rch, ro) = c.rat(r);
                let t = self.ops.stream_copy_on(1, &c.vram[vch], vo, &c.host[rch].device_view(ro, sb)?, 0, sb, &[c.rwrite.get(&r).copied()])?;
                c.rread.insert(r, t);
                c.rfree.push(r);
                c.rowner[r] = None;
                c.vfill.insert(sl, t);
                c.last_up = Some(t);
                c.vowner[sl] = Some(key);
                c.vused[sl] = c.tick;
                self.tab_set_after(c, key, sl, t)?;
                c.loc.insert(key, Loc::V(sl));
                // a product the host routes waits for the copy as for a prefetch's
                c.prefetched.insert(key, t);
            }
            lent += n * sb;
        }
        if lent > 0 && (std::env::var("NS_PROFILE").is_ok() || self.x_first.swap(false, std::sync::atomic::Ordering::Relaxed)) {
            eprintln!("[{}: {:.1} GiB of the passes' reserve lent to the expert stores ({:.1} GiB was free): {} more slots]", self.ops.gpu.name,
                      gib(lent), gib(free as usize), want.iter().sum::<usize>());
        }
        Ok(())
    }

    /// The arena a pass of `t` tokens needs: the small one, or the big one (its memory then out of the stores). With
    /// NS_DS41_TAKE_PART (default 1) a pass takes back only the lent slots under the part of the big arena it needs (~1 MiB
    /// a token, the stores' lent regions in the arena's order) and of the passes' reserve only the stores' buffers the free
    /// memory is short by (largest first): a 3K-token pass with 16K chunks took back ~13 GiB of experts a card, read again
    /// from the drive by decode
    fn arena_for(&self, t: usize) -> Result<()> {
        let need = t * (arena_bytes() / prefill_chunk()).max(1) + (64 << 20);
        let lent_any = self.stores.iter().any(|s| s.lock().unwrap().lend > 0);
        if !lent_any {
            return Ok(());
        }
        let hold = self.hold.load(std::sync::atomic::Ordering::Relaxed);
        let lent = self.stores.iter().any(|s| s.lock().unwrap().lent);
        let taken_any = self.stores.iter().any(|s| { let c = s.lock().unwrap(); c.lent && c.taken > 0 });
        // lent at decode's first step (a prompt pass reads host-tier experts in place, by another kernel than a resident
        // one's: filling the slots during a prompt would change its rounding)
        if t <= MMVQ_COLS && lent && !taken_any && self.x_due.swap(false, std::sync::atomic::Ordering::Relaxed) {
            self.lend_reserve()?;
        }
        if need > SMALL_ARENA && (lent || self.stores.iter().any(|s| s.lock().unwrap().x_on > 0)) {
            let part = take_part();
            let span = if part { (t << 20) + (256 << 20) } else { self.big.len }.min(self.big.len);
            // the reserve's buffers to give back: all, or (part) the largest stores' until the pass's other buffers fit
            let mut xs: Vec<usize> = (0..self.stores.len()).filter(|&i| self.stores[i].lock().unwrap().x_on > 0).collect();
            if part && !xs.is_empty() {
                let other = (900usize << 20) + t * (400 << 10) + keep_free();
                let free = self.ops.gpu.memory()?.1.map_or(0, |f| f as usize);
                let mut short = other.saturating_sub(free);
                xs.sort_by_key(|&i| { let c = self.stores[i].lock().unwrap(); std::cmp::Reverse(c.x_on * c.slot_bytes) });
                xs.retain(|&i| {
                    if short == 0 {
                        return false;
                    }
                    let c = self.stores[i].lock().unwrap();
                    short = short.saturating_sub(c.x_on * c.slot_bytes);
                    true
                });
            }
            let after = Some(self.ops.mark()?);
            for (si, st) in self.stores.iter().enumerate() {
                let mut c = st.lock().unwrap();
                let c = &mut *c;
                let sb = c.slot_bytes;
                // the lent slots under [0, span) of the big arena (all when not taking part)
                let n_take = if !c.lent || c.lend == 0 { c.taken } else if part { span.saturating_sub(c.lend_at).div_ceil(sb).min(c.lend) } else { c.lend };
                let mut range: Vec<usize> = if c.lent && n_take > c.taken { (c.base + c.taken..c.base + n_take).collect() } else { Vec::new() };
                let take_x = xs.contains(&si);
                if take_x {
                    range.extend(c.base + c.lend..c.base + c.lend + c.x_on);
                }
                if range.is_empty() {
                    continue;
                }
                for s in range {
                    let Some(v) = c.vowner[s].take() else { continue };
                    self.tab_zero(c, v)?;
                    c.loc.remove(&v);
                    c.prefetched.remove(&v);
                    let (vch, vo) = c.vat(s);
                    if let Some(f) = c.rfree.pop() {
                        let (rch, ro) = c.rat(f);
                        let t = self.ops.stream_copy_on(0, &c.host[rch].device_view(ro, sb)?, 0, &c.vram[vch], vo, sb, &[after, c.vfill.get(&s).copied(), c.rwrite.get(&f).copied()])?;
                        c.rwrite.insert(f, t);
                        c.down_any = Some(t);
                        c.loc.insert(v, Loc::R(f));
                        c.rowner[f] = Some(v);
                    }
                    c.vfill.remove(&s);
                }
                for t in [c.down_any, c.last_up].into_iter().flatten() {
                    self.ops.await_ticket(t)?;
                }
                c.taken = c.taken.max(n_take);
            }
            self.ops.gpu.sync()?;
            self.relend.store(true, std::sync::atomic::Ordering::Relaxed);
            // the passes' reserve given back: its slots' buffer freed (the pass allocates beyond its arena)
            for &si in &xs {
                let mut c = self.stores[si].lock().unwrap();
                let xc = c.x_chunk;
                c.vram[xc] = DevBuf::new(&self.ops.gpu, 256)?;
                c.x_on = 0;
            }
            self.arena.set(self.big.view(0, span)?);
        } else if need > SMALL_ARENA {
            self.arena.set(self.big.view(0, self.big.len)?);
        } else if need <= SMALL_ARENA && !hold && (!lent || self.relend.swap(false, std::sync::atomic::Ordering::Relaxed)) {
            for st in &self.stores {
                let mut c = st.lock().unwrap();
                if c.lend > 0 {
                    c.lent = true;
                    c.taken = 0;
                }
            }
            self.arena.set(self.small.view(0, self.small.len)?);
            if lend_extra() {
                self.x_due.store(true, std::sync::atomic::Ordering::Relaxed);
                if t <= MMVQ_COLS && self.x_due.swap(false, std::sync::atomic::Ordering::Relaxed) {
                    self.lend_reserve()?;
                }
            }
        }
        Ok(())
    }

    /// Layer l's router bias on the host
    fn router_bias(&self, l: u64) -> Result<Arc<Vec<f32>>> {
        if let Some(b) = self.biases.lock().unwrap().get(&l) {
            return Ok(b.clone());
        }
        let b = Arc::new(self.vec(l, Role::RouterBias)?.to_f32()?);
        self.biases.lock().unwrap().insert(l, b.clone());
        Ok(b)
    }

    /// y[t rows from y.1, y.2 apart] (+)= x . W^T: float matrices by oneMKL; q4_K from its blocks for up to MMVQ_COLS
    /// rows, else expanded; fp8_32x32 from its bytes for up to MMVQ_COLS rows, else expanded to fp16
    fn matmul(&self, w: &Mat, t: usize, x: (&DevBuf, usize, usize), y: (&DevBuf, usize, usize), acc: bool) -> Result<()> {
        let o = &self.ops;
        if w.f32() {
            if t <= MMVQ_COLS {
                for r in 0..t {
                    o.gemm_at(1, w.rows, w.cols, (x.0, x.1 + r * x.2, x.2), (&w.buf, 0), (y.0, y.1 + r * y.2, y.2), acc)?;
                }
                return Ok(());
            }
            return o.gemm_at(t, w.rows, w.cols, x, (&w.buf, 0), y, acc);
        }
        let contiguous = x.2 == w.cols && y.2 == w.rows;
        if w.ty == GType::Fp8B32 {
            if !acc && t <= MMVQ_COLS && contiguous {
                return o.fp8_mmv(&w.buf, w.rows, w.cols, (x.0, x.1, w.cols), None, (y.0, y.1, w.rows), t);
            }
            let x16 = self.arena.bytes(t * w.cols * 2)?;
            if x.2 == w.cols {
                o.to_f16(&x.0.view(x.1 * 4, t * w.cols * 4)?, &x16, t * w.cols)?;
            } else {
                for r in 0..t {
                    o.to_f16(&x.0.view((x.1 + r * x.2) * 4, w.cols * 4)?, &x16.view(r * w.cols * 2, w.cols * 2)?, w.cols)?;
                }
            }
            // whole 32-row tiles a chunk
            let chunk = ((SCRATCH * 2 / w.cols) / 32 * 32).max(32).min(w.rows);
            let mut r0 = 0;
            while r0 < w.rows {
                let r = chunk.min(w.rows - r0);
                o.fp8_dequant(&w.buf, 0, w.rows, w.cols, r0, r, &self.scratch, true)?;
                o.gemm_f16(t, r, w.cols, (&x16, 0, w.cols), (&self.scratch, 0), (y.0, y.1 + r0, y.2), acc)?;
                r0 += r;
            }
            return Ok(());
        }
        if !acc && t <= MMVQ_COLS && w.ty == GType::Q4K && q4k_own() {
            return o.q4k_mv(&w.buf, w.rows, w.cols, x, None, y, t);
        }
        // a short prompt's rows 8 at a time through the decode product: below the fp16 GEMM's rows the expansion was
        // to float32, the whole matrix a pass (q_b: 168 MB written for a 21-token prompt)
        if !acc && t < dense_f16_min() && w.ty == GType::Q4K && q4k_own() {
            let mut r0 = 0;
            while r0 < t {
                let n = MMVQ_COLS.min(t - r0);
                o.q4k_mv(&w.buf, w.rows, w.cols, (x.0, x.1 + r0 * x.2, x.2), None, (y.0, y.1 + r0 * y.2, y.2), n)?;
                r0 += n;
            }
            return Ok(());
        }
        if !acc && t <= MMVQ_COLS && contiguous && o.mmvq_supported(w.ty.code()) {
            o.quantize_q8_1((x.0, x.1), &self.q8, w.cols, t)?;
            return o.mmvq(w.ty.code(), (&w.buf, 0), w.buf.len, &self.q8, (y.0, y.1), w.cols, w.rows, t);
        }
        let rb = w.ty.bytes(w.cols as u64).ok_or("matmul: a row of whole blocks")? as usize;
        if t >= dense_f16_min() && x.2 == w.cols && w.cols.is_multiple_of(256) {
            let x16 = self.arena.bytes(t * w.cols * 2)?;
            o.to_f16(&x.0.view(x.1 * 4, t * w.cols * 4)?, &x16, t * w.cols)?;
            let chunk = (SCRATCH * 2 / w.cols).max(1).min(w.rows);
            let mut r0 = 0;
            while r0 < w.rows {
                let r = chunk.min(w.rows - r0);
                o.dequant_mat(w.ty.code(), &w.buf, r0 * rb, r * rb, r, w.cols, &self.scratch, true)?;
                o.gemm_f16(t, r, w.cols, (&x16, 0, w.cols), (&self.scratch, 0), (y.0, y.1 + r0, y.2), acc)?;
                r0 += r;
            }
            return Ok(());
        }
        let chunk = (SCRATCH / w.cols).max(1).min(w.rows);
        let mut r0 = 0;
        while r0 < w.rows {
            let r = chunk.min(w.rows - r0);
            o.dequant_mat(w.ty.code(), &w.buf, r0 * rb, r * rb, r, w.cols, &self.scratch, false)?;
            o.gemm_at(t, r, w.cols, x, (&self.scratch, 0), (y.0, y.1 + r0, y.2), acc)?;
            r0 += r;
        }
        Ok(())
    }

    /// y [t, rows] = x [t, cols] . W^T
    fn mm(&self, l: u64, r: Role, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let w = self.mat(l, r)?;
        let y = self.arena.f32(t * w.rows)?;
        self.matmul(w, t, (x, 0, w.cols), (&y, 0, w.rows), false)?;
        Ok(y)
    }

    /// Layer l's decode products of its experts' gate | up (`down` false) or down matrices (vq_mmv's table): the VQ form's
    /// from the indices, the ggml-typed form's by dequantizing in the kernel
    #[allow(clippy::too_many_arguments)]
    fn exp_mmv(&self, l: u64, down: bool, table: &DevBuf, entries: usize, x: &DevBuf, y: (&DevBuf, usize), y_rows: usize, rows: usize, cols: usize, var: i32,
               lut: Option<(usize, usize)>, ncmax: usize) -> Result<()> {
        let v = self.evq(l);
        if let Some(s) = &v.std {
            // the XQ file's: each entry's type its own (in its first meta word); one column an entry on the split-Q8
            // products like the rest, else the float32 kernel
            if s.xq.is_some() {
                let ty = if down { T_MIXED_DOWN } else { T_MIXED_GU };
                if let Some((xc, _)) = lut.filter(|_| ncmax <= 1 && std_q8() && self.ops.std_mmvq_supported(ty, cols)) {
                    let xs = self.arena.bytes(self.ops.std_q8_bytes(cols, xc))?;
                    self.ops.std_quantize_q8(x, &xs, cols, xc)?;
                    return self.ops.std_mmvq(ty, table, entries, &xs, xc, y, y_rows, rows, cols);
                }
                return self.ops.std_mmv(ty, table, entries, x, y, y_rows, rows, cols, ncmax);
            }
            let ty = s.ty[if down { 2 } else { 0 }].code();
            // one column an entry (decode) with x's column count known: the split-Q8 products (NS_DS41_STD_Q8=0: float32)
            if let Some((xc, _)) = lut.filter(|_| ncmax <= 1 && std_q8() && self.ops.std_mmvq_supported(ty, cols)) {
                let xs = self.arena.bytes(self.ops.std_q8_bytes(cols, xc))?;
                self.ops.std_quantize_q8(x, &xs, cols, xc)?;
                return self.ops.std_mmvq(ty, table, entries, &xs, xc, y, y_rows, rows, cols);
            }
            return self.ops.std_mmv(ty, table, entries, x, y, y_rows, rows, cols, ncmax);
        }
        let cb = self.cbs.get(&l).ok_or_else(|| Error(format!("layer {l}: no codebook")))?;
        self.ops.vq_mmv(table, entries, (cb, vq_wide((&self.cbf, &self.cbh), l, var)), x, y, y_rows, rows, cols, v.nbit, var, lut)
    }

    /// Layer l's down matrices' type when `exp_mmv` would run them as split-Q8 products of one column an entry (the std kernels,
    /// not the XQ file's), else None
    fn down_sq8_type(&self, l: u64, f: usize) -> Option<u32> {
        let s = self.evq(l).std.as_ref()?;
        if s.xq.is_some() || !std_q8() {
            return None;
        }
        let ty = s.ty[2].code();
        self.ops.std_mmvq_supported(ty, f).then_some(ty)
    }

    /// Whether these matrices' products of `t` decode rows would each be matmul's quantize + Q8_0 `mmvq` (q80_wide: whole
    /// rows of at least 1,024 inputs), so that ns_ds41_q80_multi gives the same numbers in one launch (NS_DS41_FUSE)
    fn q80_fusable(&self, ws: &[&Mat], t: usize) -> bool {
        fuse() && (1..=MMVQ_COLS).contains(&t) && ws.len() <= 8
            && ws.iter().all(|w| w.ty == GType::Q8_0 && w.cols >= 1024 && w.cols.is_multiple_of(32) && !w.f32() && self.ops.mmvq_supported(w.ty.code()))
    }

    /// The same for Q6_K matrices (inputs a multiple of 256) and ns_ds41_q6k_multi (NS_DS41_Q6K_MULTI): the B65's layers
    /// 27+ hold q_a, kv and o_a in Q6_K
    fn q6k_fusable(&self, ws: &[&Mat], t: usize) -> bool {
        q6k_multi() && (1..=MMVQ_COLS).contains(&t) && ws.len() <= 8
            && ws.iter().all(|w| w.ty == GType::Q6K && w.cols >= 256 && w.cols.is_multiple_of(256) && !w.f32() && self.ops.mmvq_supported(w.ty.code()))
    }

    /// Two products of the same x: at one decode row, both q4_K (or both float32) in one launch (NS_DS41_KV_FUSE=0: two)
    fn mm2(&self, (l1, r1): (u64, Role), (l2, r2): (u64, Role), x: &DevBuf, t: usize) -> Result<(DevBuf, DevBuf)> {
        let (w1, w2) = (self.mat(l1, r1)?, self.mat(l2, r2)?);
        if t == 1 && fused() && w1.cols == w2.cols {
            if w1.ty == GType::Q4K && w2.ty == GType::Q4K && q4k_own() && w1.rows % 4 == 0 && w1.cols % 256 == 0 {
                let (y1, y2) = (self.arena.f32(w1.rows)?, self.arena.f32(w2.rows)?);
                self.ops.q4k_mv2(&w1.buf, w1.rows, &w2.buf, w2.rows, w1.cols, x, &y1, &y2)?;
                return Ok((y1, y2));
            }
            if w1.f32() && w2.f32() && w1.cols % 4 == 0 {
                let (y1, y2) = (self.arena.f32(w1.rows)?, self.arena.f32(w2.rows)?);
                self.ops.gemv2(x, &w1.buf, w1.rows, &w2.buf, w2.rows, w1.cols, &y1, &y2)?;
                return Ok((y1, y2));
            }
        }
        // rows of several tokens (verify passes, batches): the float32 pair (the router and the next layer's guess) a row
        // at a time on the one-token kernel, so each row's logits are a one-token pass's (NS_DS41_ROW_EXACT)
        if t > 1 && t <= MMVQ_COLS && row_exact() && fused() && w1.cols == w2.cols && w1.f32() && w2.f32() && w1.cols % 4 == 0 {
            let (k, n1, n2) = (w1.cols, w1.rows, w2.rows);
            let (y1, y2) = (self.arena.f32(t * n1)?, self.arena.f32(t * n2)?);
            for r in 0..t {
                self.ops.gemv2(&x.view(r * k * 4, k * 4)?, &w1.buf, n1, &w2.buf, n2, k, &y1.view(r * n1 * 4, n1 * 4)?, &y2.view(r * n2 * 4, n2 * 4)?)?;
            }
            return Ok((y1, y2));
        }
        if self.q80_fusable(&[w1, w2], t) && w1.cols == w2.cols {
            // decode rows, both Q8_0 on the same input (q_a | kv, the shared gate | up): one quantization, one launch
            let (y1, y2) = (self.arena.f32(t * w1.rows)?, self.arena.f32(t * w2.rows)?);
            self.ops.quantize_q8_1((x, 0), &self.q8, w1.cols, t)?;
            self.ops.q80_multi(&[&w1.buf, &w2.buf], &[(&self.q8, 0), (&self.q8, 0)], &[(&y1, 0), (&y2, 0)], &[w1.rows, w2.rows], w1.cols, t)?;
            return Ok((y1, y2));
        }
        if self.q6k_fusable(&[w1, w2], t) && w1.cols == w2.cols {
            // both Q6_K on the same input: one quantization, one launch
            let (y1, y2) = (self.arena.f32(t * w1.rows)?, self.arena.f32(t * w2.rows)?);
            self.ops.quantize_q8_1((x, 0), &self.q8, w1.cols, t)?;
            self.ops.q6k_multi(&[&w1.buf, &w2.buf], &[(&self.q8, 0), (&self.q8, 0)], &[(&y1, 0), (&y2, 0)], &[w1.rows, w2.rows], w1.cols, t)?;
            return Ok((y1, y2));
        }
        Ok((self.mm(l1, r1, x, t)?, self.mm(l2, r2, x, t)?))
    }

    /// the store holding layer l's expert x
    fn store_ix(&self, l: u64, x: u64) -> Option<usize> {
        self.store_of.get(&(l, self.vq.get(&l)?.slot_of(x))).copied()
    }
    /// layer l's stores (several only for the XQ file)
    fn stores_of(&self, l: u64) -> Vec<usize> {
        let mut v: Vec<usize> = self.store_of.iter().filter(|((ly, _), _)| *ly == l).map(|(_, &i)| i).collect();
        v.sort_unstable();
        v
    }
    /// `xs`' positions grouped by their store, the stores in the order their first expert comes
    fn by_store(&self, l: u64, xs: &[u64]) -> Result<Vec<(usize, Vec<usize>)>> {
        let mut out: Vec<(usize, Vec<usize>)> = Vec::new();
        for (k, &x) in xs.iter().enumerate() {
            let si = self.store_ix(l, x).ok_or_else(|| Error(format!("block {l}: no expert store on this GPU")))?;
            match out.iter_mut().find(|(i, _)| *i == si) {
                Some((_, v)) => v.push(k),
                None => out.push((si, vec![k])),
            }
        }
        Ok(out)
    }
    /// f on the store holding layer l's expert x (None: no store of the layer here)
    fn with_store<R>(&self, l: u64, x: u64, f: impl FnOnce(&mut Store) -> R) -> Option<R> {
        let si = self.store_ix(l, x)?;
        let mut c = self.stores[si].lock().unwrap();
        Some(f(&mut c))
    }

    /// `ensure` over the stores `need` spans (one but for the XQ file), the results in `need`'s order
    #[allow(clippy::type_complexity)]
    fn ensure(&self, m: &Model, l: u64, need: &[u64], promote: bool) -> Result<(Vec<DevBuf>, Vec<bool>, Option<i64>)> {
        if let Some(buf) = self.draft.get(&l) {
            let span = self.vq[&l].span.next_multiple_of(256);
            let v = need.iter().map(|x| buf.view(*x as usize * span, span)).collect::<Result<Vec<_>>>()?;
            return Ok((v, vec![false; need.len()], None));
        }
        *self.gu_ticket.lock().unwrap() = None;
        let groups = self.by_store(l, need)?;
        if groups.len() == 1 {
            return self.ensure_in(m, groups[0].0, l, need, promote);
        }
        let mut slots: Vec<Option<DevBuf>> = (0..need.len()).map(|_| None).collect();
        let mut arriving = vec![false; need.len()];
        let mut last: Option<i64> = None;
        for (si, ks) in groups {
            let sub: Vec<u64> = ks.iter().map(|&k| need[k]).collect();
            let (v, a, t) = self.ensure_in(m, si, l, &sub, promote)?;
            for ((k, v), a) in ks.into_iter().zip(v).zip(a) {
                slots[k] = Some(v);
                arriving[k] = a;
            }
            last = match (last, t) {
                (Some(x), Some(y)) => Some(x.max(y)),
                (x, y) => x.or(y),
            };
        }
        Ok((slots.into_iter().map(|v| v.ok_or_else(|| Error("ensure: an expert without a slot".into()))).collect::<Result<_>>()?, arriving, last))
    }

    /// Where every expert of `need` (layer l) is read from, as a view of its slot: `promote` makes each VRAM-resident
    /// (decode), else host-slot experts are read in place. The second value marks the experts whose copy is on its way,
    /// the third the last copy's ticket.
    #[allow(clippy::type_complexity)]
    fn ensure_in(&self, m: &Model, si: usize, l: u64, need: &[u64], promote: bool) -> Result<(Vec<DevBuf>, Vec<bool>, Option<i64>)> {
        let vq = &self.vq[&l];
        let mut c = self.stores[si].lock().unwrap();
        let c = &mut *c;
        if c.vowner.len() < need.len() {
            return Err(Error(format!("the expert store has {} VRAM slots; one layer needs {}", c.vowner.len(), need.len())));
        }
        let xt = promote && crate::xtrace::experts_on();
        if xt {
            c.xt_snapshot(self.ops.gpu.index, si);
            c.xt.clear();
            c.xt_file = 0;
        }
        let xt_t0 = Instant::now();
        let xt_tier: String = if xt {
            need.iter().map(|&x| match c.loc.get(&(l, x)) {
                Some(Loc::V(_)) if c.prefetched.contains_key(&(l, x)) => 'P',
                Some(Loc::V(_)) => 'V',
                Some(Loc::R(_)) => 'R',
                None if c.ahead.contains_key(&(l, x)) => 'A',
                None => 'F',
            }).collect()
        } else {
            String::new()
        };
        c.tick += 1;
        c.rmark = None;
        let tick = c.tick;
        if promote {
            for &x in need {
                *c.usage.entry((l, x)).or_insert(0) += 1;
            }
        }
        let mut missing = Vec::new();
        let mut pending: Vec<u64> = Vec::new();
        let mut last: Option<i64> = None;
        let mut reading: HashMap<usize, i64> = HashMap::new();
        c.gu_last = None;
        protect_sources(&c.loc, &mut c.rused, l, need, tick);
        for &ex in need {
            match c.loc.get(&(l, ex)).copied() {
                Some(Loc::V(s)) => {
                    c.hits += 1;
                    c.vused[s] = tick;
                    if let Some(tk) = c.prefetched.remove(&(l, ex)) {
                        c.pf_used += 1;
                        pending.push(ex);
                        last = Some(last.map_or(tk, |a| a.max(tk)));
                        c.gu_last = Some(c.gu_last.map_or(tk, |a| a.max(tk)));
                    }
                }
                Some(Loc::R(_)) if !promote => {}
                _ => missing.push(ex),
            }
        }
        c.prefetched.retain(|k, _| k.0 != l);
        if !missing.is_empty() && promote && pipe_up() {
            self.swap_pipelined(m, vq, c, l, &missing, tick, &mut reading, &mut pending, &mut last)?;
        } else if !missing.is_empty() {
            let order = c.victims(tick, missing.len());
            // the file's experts read ahead (the layer before's guess): waited for, their slots taken as staged
            let mut pre: HashMap<u64, usize> = HashMap::new();
            let mut failed: Option<Error> = None;
            for x in &missing {
                if c.loc.contains_key(&(l, *x)) {
                    continue;
                }
                if let Some((k, done)) = c.ahead.remove(&(l, *x)) {
                    let ta = Instant::now();
                    let r = done.wait();
                    ENS_AHEAD_NS.fetch_add(ta.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    AHEAD_TAKEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    c.stage_rd[k] = None;
                    c.stage_held[k] = true;
                    pre.insert(*x, k);
                    if let Err(e) = r {
                        failed.get_or_insert(e);
                    }
                }
            }
            let rest: Vec<u64> = missing.iter().copied().filter(|x| !pre.contains_key(x)).collect();
            let ts = Instant::now();
            let staged = match failed {
                Some(e) => Err(e),
                None => self.stage_reads(m, vq, c, l, &rest, false),
            };
            let mut staged = match staged {
                Ok(v) => v,
                Err(e) => {
                    release_held(&mut c.stage_held, pre.values().copied());
                    return Err(e);
                }
            };
            ENS_STAGE_NS.fetch_add(ts.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            staged.extend(pre);
            let tw = Instant::now();
            // the staged ones first: their slots are held until copied up, and a miss beyond them reads into a free one
            let mut missing = missing;
            missing.sort_by_key(|x| !staged.contains_key(x));
            for (ex, &s) in missing.iter().zip(&order) {
                c.misses += 1;
                match self.swap_in(m, vq, c, l, *ex, s, &mut reading, &staged) {
                    Ok(Some(tk)) => {
                        last = Some(last.map_or(tk, |a| a.max(tk)));
                        pending.push(*ex);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        // the staged experts not copied up: their slots given back (the ones copied are free already)
                        release_held(&mut c.stage_held, staged.values().copied());
                        return Err(e);
                    }
                }
                c.vused[s] = tick;
            }
            if promote {
                self.keep_spare(c, tick, &reading)?;
            }
            ENS_SWAP_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        let sb = c.slot_bytes;
        let slots = need.iter().map(|ex| match c.loc[&(l, *ex)] {
            Loc::V(s) => {
                let (ch, o) = c.vat(s);
                c.vram[ch].view(o, sb)
            }
            Loc::R(r) => {
                c.direct += 1;
                c.rused[r] = tick;
                let (rch, ro) = c.rat(r);
                c.host[rch].device_view(ro, sb)
            }
        }).collect::<Result<Vec<_>>>()?;
        let arriving = need.iter().map(|ex| pending.contains(ex)).collect();
        if check_places() {
            places_ok(&c.loc, &c.vowner, &c.rowner, &c.rfree).map_err(|x| Error(format!("the expert store after layer {l}: {x}")))?;
        }
        if xt {
            let n = DEC_STEPS.load(std::sync::atomic::Ordering::Relaxed);
            crate::xtrace::experts(&serde_json::json!({"t": "E", "n": n, "g": self.ops.gpu.index, "si": si, "l": l, "tk": tick, "need": need, "tier": xt_tier,
                "ns": xt_t0.elapsed().as_nanos() as u64, "nf": c.xt_file, "span": vq.span, "ops": c.xt.trim_end()}).to_string());
            c.xt.clear();
        }
        if !promote {
            if let Some(t) = c.down_any.take() {
                self.ops.await_ticket(t)?;
            }
        }
        {
            let mut g = self.gu_ticket.lock().unwrap();
            *g = match (*g, c.gu_last) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
        }
        Ok((slots, arriving, last))
    }

    /// A prompt pass's experts of `need` (layer l) where they are, nothing moved: a VRAM slot, a pinned host slot, or the
    /// file only
    fn locate(&self, l: u64, need: &[u64]) -> Result<Vec<Src>> {
        let mut out: Vec<Option<Src>> = (0..need.len()).map(|_| None).collect();
        for (si, ks) in self.by_store(l, need)? {
        let mut c = self.stores[si].lock().unwrap();
        let c = &mut *c;
        c.tick += 1;
        c.rmark = None;
        let tick = c.tick;
        let sb = c.slot_bytes;
        for k in ks {
            let ex = need[k];
            out[k] = Some(match c.loc.get(&(l, ex)).copied() {
                Some(Loc::V(s)) => {
                    c.hits += 1;
                    c.vused[s] = tick;
                    let (ch, o) = c.vat(s);
                    Src::V(c.vram[ch].view(o, sb)?)
                }
                Some(Loc::R(r)) => {
                    c.direct += 1;
                    c.rused[r] = tick;
                    let (rch, ro) = c.rat(r);
                    Src::R(c.host[rch].device_view(ro, sb)?)
                }
                None => {
                    c.from_file += 1;
                    Src::F
                }
            });
        }
        // a copy into a VRAM slot or down to a host slot still on its way (decode's swaps) lands before a product reads it
        for t in [c.last_up, c.down_any.take()].into_iter().flatten() {
            self.ops.await_ticket(t)?;
        }
        }
        out.into_iter().map(|v| v.ok_or_else(|| Error("locate: an expert without a place".into()))).collect()
    }

    /// Experts (k, ex) of layer l only the file holds, their reads started on the reader pool into the pinned prompt slots
    /// (each slot's last copy up done first): k -> its slot and its reads' completion, not waited for here - stage_up waits
    /// for an expert just before it copies it up, so a wave starts as soon as its own experts are in. At most as many as
    /// there are slots; the rest are left to stage_up. `from`: the half's slots already taken for this layer (the reads
    /// the layer before started for it: their experts would be read over - the same prompt's logits went to NaN)
    fn start_file_reads(&self, l: u64, files: &[u64], taken: &[usize], later: bool) -> Result<HashMap<u64, (usize, Arc<RDone>)>> {
        let Some((_, _, tks, rds)) = &self.pstage else { return Ok(HashMap::new()) };
        // the slots are two halves, a layer's parity picking its own (the next layer's reads start while this one's are used)
        let total = tks.lock().unwrap().len();
        let (half, base_slot) = (total / 2, (l as usize % 2) * (total / 2));
        let order = idle_first(&rds.lock().unwrap(), (base_slot..base_slot + half).filter(|s| !taken.contains(s)));
        let jobs: Vec<(u64, usize)> = order.into_iter().zip(files).map(|(s, ex)| (*ex, s)).collect();
        self.start_reads_at(l, &jobs, later)
    }

    /// A prompt pass's reads of layer l's file experts started before the layer runs (a part's first layer: while the part
    /// before it or its own attention runs), unless reads are already on their way (NS_DS41_PROMPT_EARLY)
    fn read_first(&self, l: u64, ne: usize) -> Result<()> {
        if !(prompt_early() && prompt_prefetch() && self.reader.is_some() && self.pstage.is_some() && self.layers.contains(&l)) || self.stores_of(l).is_empty() {
            return Ok(());
        }
        let mut g = self.pre_reads.lock().unwrap();
        if g.is_some() {
            return Ok(());
        }
        let nxt: Vec<u64> = (0..ne as u64).filter(|ex| !self.with_store(l, *ex, |c| c.loc.contains_key(&(l, *ex))).unwrap_or(true)).collect();
        if !nxt.is_empty() {
            *g = Some((l, self.start_file_reads(l, &nxt, &[], true)?));
        }
        Ok(())
    }

    /// Experts of layer l read from the file into the pinned prompt slots named, (expert, slot) a job, each slot's last copy
    /// up done first (`later`: queued behind the reads for the layer running now)
    fn start_reads_at(&self, l: u64, jobs: &[(u64, usize)], later: bool) -> Result<HashMap<u64, (usize, Arc<RDone>)>> {
        let (Some((buf, sb, tks, rds)), Some(rd)) = (&self.pstage, &self.reader) else { return Ok(HashMap::new()) };
        let vq = &self.vq[&l];
        {
            // a slot is read into again only after the copy up that last read it
            let mut t = tks.lock().unwrap();
            for &(_, s) in jobs {
                if let Some(x) = t[s].take() {
                    let tw = Instant::now();
                    let stamp = if crate::xtrace::wave_on() && crate::xtrace::gpu_profile() { self.ops.stamp().ok() } else { None };
                    self.ops.ticket_wait(x)?;
                    if crate::xtrace::wave_on() {
                        crate::xtrace::slot_wait(self.ops.gpu.index, tw.elapsed().as_nanos() as u64, stamp);
                    }
                }
            }
        }
        let base = buf.lock().unwrap().as_mut_slice().as_mut_ptr() as usize;
        let segs: Vec<(usize, Vec<Seg>)> = jobs.iter().map(|&(ex, s)| (s, expert_segs(vq, ex, base + s * sb, false))).collect();
        let dones = submit_slot_reads(rd, &mut rds.lock().unwrap(), segs, later)?;
        Ok(jobs.iter().zip(dones).map(|(&(ex, s), done)| (ex, (s, done))).collect())
    }

    /// Experts `ks` of layer l into the staging ring's slots `slots` (their sources `src`: host slots copied up, the
    /// file's read into pinned staging on threads first), each copy after `free[slot]`: their views, the last copy's ticket
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn stage_up(&self, m: &Model, l: u64, ks: &[usize], need: &[u64], src: &[Src], slots: &[usize], free: &[Option<i64>], read: &HashMap<usize, (usize, Arc<RDone>)>)
                -> Result<(Vec<DevBuf>, Option<i64>)> {
        let (ring, rs) = self.ring.as_ref().ok_or("no staging ring")?;
        let vq = &self.vq[&l];
        let mut last = None;
        let mut views = Vec::with_capacity(ks.len());
        // the file's experts read ahead (start_file_reads): waited for, copied up from their pinned slots
        let mut rest = Vec::new();
        let (wtr, gi) = (crate::xtrace::wave_on(), self.ops.gpu.index);
        let times = |t: i64| self.ops.stamp_times(t).ok();
        if wtr {
            crate::xtrace::wave_layer(gi, l, &times);
        }
        for (&k, &s) in ks.iter().zip(slots) {
            if let (Src::F, Some((i, done)), Some((buf, sb, tks, _))) = (&src[k], read.get(&k), &self.pstage) {
                let tw = Instant::now();
                let blocked = wtr && !done.is_done();
                let stamp = if blocked && crate::xtrace::gpu_profile() { self.ops.stamp().ok() } else { None };
                done.wait()?;
                if blocked {
                    // another read of this layer, not copied up yet, done during the wait: from when
                    let b1 = Instant::now();
                    let ready = read.iter().filter(|(k2, _)| **k2 != k && !crate::xtrace::wave_is_consumed(gi, **k2))
                        .filter_map(|(_, (_, d))| d.ended()).filter(|e| *e <= b1).map(|e| e.saturating_duration_since(tw).as_nanos() as u64).min();
                    crate::xtrace::wave_block(gi, b1.duration_since(tw).as_nanos() as u64, ready, stamp);
                }
                if wtr {
                    crate::xtrace::wave_consumed(gi, k);
                }
                FILE_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                PSLOT_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let i = *i;
                let span = vq.lay(need[k]).3;
                let v = buf.lock().unwrap().device_view(i * sb, span)?;
                let t = self.ops.stream_copy_on(1, ring, s * rs, &v, 0, span, &[free[s]])?;
                tks.lock().unwrap()[i] = Some(t);
                last = Some(t);
            } else {
                rest.push((k, s));
            }
        }
        // the rest by store (the XQ file's experts in several): the file's read into its staging slots, then copied up
        let rest_x: Vec<u64> = rest.iter().map(|(k, _)| need[*k]).collect();
        for (si, ix) in self.by_store(l, &rest_x)? {
        let mut grp: Vec<(usize, usize)> = ix.iter().map(|&i| rest[i]).collect();
        let files: Vec<u64> = grp.iter().filter(|(k, _)| matches!(src[*k], Src::F)).map(|(k, _)| need[*k]).collect();
        let mut c = self.stores[si].lock().unwrap();
        let c = &mut *c;
        let tsync = Instant::now();
        let staged = if files.is_empty() { HashMap::new() } else { self.stage_reads(m, vq, c, l, &files, true)? };
        PSYNC_NS.fetch_add(tsync.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        PSYNC_N.fetch_add(files.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let sb = c.slot_bytes;
        // the staged ones first (their slots held until copied up)
        grp.sort_by_key(|(k, _)| !staged.contains_key(&need[*k]));
        for &(k, s) in &grp {
            let span = vq.lay(need[k]).3;
            let from = match &src[k] {
                Src::R(h) => h.view(0, span)?,
                Src::F => {
                    let st = match staged.get(&need[k]) {
                        Some(&st) => st,
                        None => {
                            let st = self.stage_slot(c)?;
                            read_expert(m, vq, need[k], &mut c.stage.as_mut_slice()[st * sb..(st + 1) * sb])?;
                            st
                        }
                    };
                    let v = c.stage.device_view(st * sb, span)?;
                    let t = self.ops.stream_copy_on(1, ring, s * rs, &v, 0, span, &[free[s]])?;
                    c.stage_tk[st] = Some(t);
                    c.stage_held[st] = false;
                    last = Some(t);
                    continue;
                }
                Src::V(_) => return Err(Error("stage_up: an expert in VRAM".into())),
            };
            let t = self.ops.stream_copy_on(1, ring, s * rs, &from, 0, span, &[free[s]])?;
            last = Some(t);
        }
        }
        for &s in slots {
            views.push(ring.view(s * rs, *rs)?);
        }
        Ok((views, last))
    }

    /// Expert (l, ex) into VRAM slot s: the slot's expert down to a free host slot, the wanted one up from its host
    /// slot or the file (read on this thread: the queue first drained of the copies that could touch the slot)
    #[allow(clippy::too_many_arguments)]
    fn swap_in(&self, m: &Model, vq: &LayerVq, c: &mut Store, l: u64, ex: u64, s: usize, reading: &mut HashMap<usize, i64>, staged: &HashMap<u64, usize>)
               -> Result<Option<i64>> {
        let key = (l, ex);
        let (vch, vo) = c.vat(s);
        let sb = c.slot_bytes;
        let from = c.loc.get(&key).copied();
        let fill = c.vfill.get(&s).copied();
        let mut down: Option<i64> = None;
        let mut zero = c.vzero.remove(&s);
        if let Some(v) = c.vowner[s].take() {
            zero = Some(self.tab_zero(c, v)?);
            c.loc.remove(&v);
            c.prefetched.remove(&v);
            if let Some((f, gone)) = self.host_slot(c)? {
                let (rch, ro) = c.rat(f);
                let t = self.ops.stream_copy_on(0, &c.host[rch].device_view(ro, sb)?, 0, &c.vram[vch], vo, sb, &[reading.get(&f).copied(), c.rread.get(&f).copied(), fill, gone])?;
                down = Some(t);
                c.rwrite.insert(f, t);
                c.down_any = Some(t);
                c.loc.insert(v, Loc::R(f));
                c.rowner[f] = Some(v);
                c.rused[f] = c.tick;
                if crate::xtrace::experts_on() {
                    c.xt.push_str(&format!("d:{s}:{}:{}:{f} ", v.0, v.1));
                }
            } else if crate::xtrace::experts_on() {
                c.xt.push_str(&format!("d:{s}:{}:{}:- ", v.0, v.1));
            }
        }
        if crate::xtrace::experts_on() {
            match from {
                Some(Loc::R(r)) => c.xt.push_str(&format!("u:{s}:{l}:{ex}:R{r} ")),
                _ => c.xt.push_str(&format!("u:{s}:{l}:{ex}:F ")),
            }
        }
        let up = match from {
            Some(Loc::R(r)) => {
                c.from_host += 1;
                UP_HOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let (rch, ro) = c.rat(r);
                let deps = [down, c.rwrite.get(&r).copied(), zero];
                let host = c.host[rch].device_view(ro, sb)?;
                let t = self.copy_up(c, (vch, vo), &host, vq.lay(ex), &deps)?;
                reading.insert(r, t);
                c.rread.insert(r, t);
                c.rfree.push(r);
                c.rowner[r] = None;
                c.vfill.insert(s, t);
                c.last_up = Some(t);
                Some(t)
            }
            _ => {
                c.from_file += 1;
                UP_FILE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let k = match staged.get(&ex) {
                    Some(&k) => k,
                    None => {
                        let k = self.stage_slot(c)?;
                        read_expert(m, vq, ex, &mut c.stage.as_mut_slice()[k * sb..(k + 1) * sb])?;
                        k
                    }
                };
                let st = c.stage.device_view(k * sb, sb)?;
                let t = self.copy_up(c, (vch, vo), &st, vq.lay(ex), &[down, fill, zero])?;
                c.stage_tk[k] = Some(t);
                c.stage_held[k] = false;
                c.vfill.insert(s, t);
                c.last_up = Some(t);
                Some(t)
            }
        };
        c.vowner[s] = Some(key);
        if let Some(t) = up {
            self.tab_set_after(c, key, s, t)?;
        }
        c.loc.insert(key, Loc::V(s));
        Ok(up)
    }

    /// An expert's copy up from `src` (host memory) into VRAM chunk / offset `to` on the up lane, after `deps`: its ticket.
    /// With NS_DS41_COPY_SPLIT two copies, gate | up then down, the first's ticket kept in `gu_last` (the products of the
    /// experts arriving start their gate | up while the downs still copy)
    fn copy_up(&self, c: &mut Store, to: (usize, usize), src: &DevBuf, lay: (usize, usize, usize, usize), deps: &[Option<i64>]) -> Result<i64> {
        let (_, _, down, span) = lay;
        let dst = &c.vram[to.0];
        if copy_split() && down > 0 && down < span {
            let t1 = self.ops.stream_copy_on(1, dst, to.1, src, 0, down, deps)?;
            let t2 = self.ops.stream_copy_on(1, dst, to.1 + down, src, down, span - down, deps)?;
            c.gu_last = Some(c.gu_last.map_or(t1, |a| a.max(t1)));
            return Ok(t2);
        }
        let t = self.ops.stream_copy_on(1, dst, to.1, src, 0, span, deps)?;
        c.gu_last = Some(c.gu_last.map_or(t, |a| a.max(t)));
        Ok(t)
    }

    /// A host slot for an expert moved down from VRAM: a free one, else (NS_DS41_HOST_LRU) the least recently used
    /// one's expert given back to the file (the loaded tier's least profiled first), with the ticket the copy into it
    /// waits for (products reading it in place)
    fn host_slot(&self, c: &mut Store) -> Result<Option<(usize, Option<i64>)>> {
        if let Some(f) = c.rfree.pop() {
            return Ok(Some((f, None)));
        }
        if !host_lru() {
            return Ok(None);
        }
        let Some(f) = host_victim(&c.rowner, &c.rused, c.tick) else { return Ok(None) };
        let v = c.rowner[f].take().unwrap();
        c.loc.remove(&v);
        if crate::xtrace::experts_on() {
            c.xt.push_str(&format!("e:{f}:{}:{} ", v.0, v.1));
        }
        if c.rmark.is_none() {
            c.rmark = Some(self.ops.mark()?);
        }
        Ok(Some((f, c.rmark)))
    }

    /// Decode's spare VRAM slots: an expert swapped in takes an empty slot, so its copy up waits for no copy down; the
    /// least recently used experts are moved down to host slots afterwards, off the products' path, until NS_DS41_SPARE
    /// slots are empty again (the next copy up into one waits for its copy down)
    fn keep_spare(&self, c: &mut Store, tick: u64, reading: &HashMap<usize, i64>) -> Result<()> {
        let want = spare_slots();
        if want == 0 {
            return Ok(());
        }
        let empty = (0..c.vowner.len()).filter(|&i| c.usable(i) && c.vowner[i].is_none()).count();
        if empty >= want {
            return Ok(());
        }
        let mut owned: Vec<usize> = (0..c.vowner.len()).filter(|&i| c.vused[i] != tick && c.usable(i) && c.vowner[i].is_some()).collect();
        let k = (want - empty).min(owned.len());
        if k == 0 {
            return Ok(());
        }
        owned.select_nth_unstable_by_key(k - 1, |&i| (c.vused[i], i));
        let sb = c.slot_bytes;
        for &sl in &owned[..k] {
            let Some(v) = c.vowner[sl].take() else { continue };
            let z = self.tab_zero(c, v)?;
            c.vzero.insert(sl, z);
            c.loc.remove(&v);
            c.prefetched.remove(&v);
            let (vch, vo) = c.vat(sl);
            if let Some((f, gone)) = self.host_slot(c)? {
                let (rch, ro) = c.rat(f);
                let t = self.ops.stream_copy_on(0, &c.host[rch].device_view(ro, sb)?, 0, &c.vram[vch], vo, sb,
                                                &[reading.get(&f).copied(), c.rread.get(&f).copied(), c.vfill.get(&sl).copied(), gone])?;
                c.rwrite.insert(f, t);
                c.down_any = Some(t);
                c.vfill.insert(sl, t);
                c.loc.insert(v, Loc::R(f));
                c.rowner[f] = Some(v);
                c.rused[f] = c.tick;
                if crate::xtrace::experts_on() {
                    c.xt.push_str(&format!("k:{sl}:{}:{}:{f} ", v.0, v.1));
                }
            } else if crate::xtrace::experts_on() {
                c.xt.push_str(&format!("k:{sl}:{}:{}:- ", v.0, v.1));
            }
        }
        Ok(())
    }

    /// An expert leaves VRAM: its slot table entry zeroed on the compute queue (a decode token routed after it does not
    /// read the slot); the copy up that refills the slot waits for this ticket (and so for the products before it)
    fn tab_zero(&self, c: &Store, key: (u64, u64)) -> Result<i64> {
        let at = (key.0 as usize * c.n_expert + key.1 as usize) * 8;
        self.ops.kcopy(&self.devtab, at, &self.zeros, 0, 8)
    }

    /// An expert arrives in slot s: its slot table entry set on the copy lane after its copy up (ticket `after`), so the
    /// table names it only once it is there
    fn tab_set_after(&self, c: &Store, key: (u64, u64), s: usize, after: i64) -> Result<()> {
        let Some(sa) = &c.slotaddr else { return Ok(()) };
        let at = (key.0 as usize * c.n_expert + key.1 as usize) * 8;
        self.ops.stream_copy_on(1, &self.devtab, at, sa, s * 8, 8, &[Some(after)])?;
        Ok(())
    }

    /// A free staging slot (the copy last reading it done)
    fn stage_slot(&self, c: &mut Store) -> Result<usize> {
        Ok(self.stage_slots(c, 1)?[0])
    }

    /// n different staging slots, each free (the copy last reading it done) and not held (an expert in it still to be
    /// copied up this step: taking it would hand that expert another's bytes - with XQ's mixed types, NaN): from the next
    /// in turn, first the ones no read ahead holds or whose read ahead has ended, then the others (their reads ahead
    /// waited for and forgotten) - taking slots strictly in turn waited on reads ahead nobody wanted, 3-5 ms a token
    fn stage_slots(&self, c: &mut Store, n: usize) -> Result<Vec<usize>> {
        let t0 = Instant::now();
        let order: Vec<usize> = (0..STAGE).map(|i| (c.stage_next + i) % STAGE).filter(|&k| !c.stage_held[k]).collect();
        let idle = |k: usize| c.stage_rd[k].as_ref().is_none_or(|r| r.is_done());
        let mut ks: Vec<usize> = order.iter().copied().filter(|&k| idle(k)).collect();
        ks.extend(order.iter().copied().filter(|&k| !idle(k)));
        if ks.len() < n {
            return Err(Error(format!("{n} staging slots wanted, {} free", ks.len())));
        }
        ks.truncate(n);
        for &k in &ks {
            if let Some(t) = c.stage_tk[k].take() {
                self.ops.ticket_wait(t)?;
            }
            if let Some(r) = c.stage_rd[k].take() {
                // a read ahead into it not taken: let it end, forget it
                let _ = r.wait();
                c.ahead.retain(|_, v| v.0 != k);
            }
        }
        if let Some(&k) = ks.last() {
            c.stage_next = k + 1;
        }
        ENS_SLOT_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(ks)
    }

    /// Decode: the file's experts among `want` (layer l's likely ones) read ahead into staging slots, at most `limit`
    fn read_ahead(&self, l: u64, want: &[u64], limit: usize) -> Result<usize> {
        let Ok(groups) = self.by_store(l, want) else { return Ok(0) };
        let mut n = 0;
        for (si, ks) in groups {
            if n >= limit {
                break;
            }
            let sub: Vec<u64> = ks.iter().map(|&k| want[k]).collect();
            n += self.read_ahead_in(si, l, &sub, limit - n)?;
        }
        Ok(n)
    }
    fn read_ahead_in(&self, si: usize, l: u64, want: &[u64], limit: usize) -> Result<usize> {
        let Some(rd) = &self.reader else { return Ok(0) };
        let vq = &self.vq[&l];
        let mut c = self.stores[si].lock().unwrap();
        let c = &mut *c;
        let xs: Vec<u64> = want.iter().copied().filter(|x| !c.loc.contains_key(&(l, *x)) && !c.ahead.contains_key(&(l, *x))).take(limit).collect();
        if crate::xtrace::experts_on() {
            let n = DEC_STEPS.load(std::sync::atomic::Ordering::Relaxed);
            crate::xtrace::experts(&serde_json::json!({"t": "A", "n": n, "g": self.ops.gpu.index, "si": si, "l": l, "want": want, "limit": limit, "xs": xs}).to_string());
        }
        let sb = c.slot_bytes;
        let mut n = 0;
        for x in xs {
            let k = self.stage_slot(c)?;
            let dst = c.stage.as_mut_slice().as_mut_ptr() as usize + k * sb;
            let segs = expert_segs(vq, x, dst, dio_decode());
            let done = Arc::new(RDone::new(segs.len()));
            c.stage_rd[k] = Some(done.clone());
            rd.send_all(segs, &done, false, false)?;
            c.ahead.insert((l, x), (k, done));
            n += 1;
        }
        Ok(n)
    }

    /// Decode's misses with the copies up started as early as each expert allows (NS_DS41_PIPE_UP, default on): the pinned host
    /// tier's first (their copies run on the copy lane while the drives read the rest), then the file's - the staged
    /// reads started at once, the reads ahead waited for meanwhile, and each expert's copy queued as soon as its own read
    /// is in (not after the layer's last). The same experts in the same slots' worth of VRAM: placement and timing only.
    #[allow(clippy::too_many_arguments)]
    fn swap_pipelined(&self, m: &Model, vq: &LayerVq, c: &mut Store, l: u64, missing: &[u64], tick: u64, reading: &mut HashMap<usize, i64>,
                      pending: &mut Vec<u64>, last: &mut Option<i64>) -> Result<()> {
        // each expert's slot fixed now, in `missing`'s order (not by when its read ends: the placement stays the same run to run)
        let slot_of: HashMap<u64, usize> = missing.iter().copied().zip(c.victims(tick, missing.len())).collect();
        let none: HashMap<u64, usize> = HashMap::new();
        let tw = Instant::now();
        // one expert into its slot (`staged`: its staging slot, when read there)
        let mut put = |this: &Self, c: &mut Store, ex: u64, staged: &HashMap<u64, usize>, reading: &mut HashMap<usize, i64>| -> Result<()> {
            let s = *slot_of.get(&ex).ok_or_else(|| Error("swap_pipelined: a victim short".into()))?;
            c.misses += 1;
            if let Some(tk) = this.swap_in(m, vq, c, l, ex, s, reading, staged)? {
                *last = Some(last.map_or(tk, |a| a.max(tk)));
                pending.push(ex);
            }
            c.vused[s] = tick;
            Ok(())
        };
        // 1. the host tier's: copies up now
        let (host, file): (Vec<u64>, Vec<u64>) = missing.iter().copied().partition(|x| matches!(c.loc.get(&(l, *x)), Some(Loc::R(_))));
        for &ex in &host {
            put(self, c, ex, &none, reading)?;
        }
        ENS_SWAP_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // 2. the file's: the reads ahead taken (their slots held, waited for below), the rest staged on threads now
        let mut ahead: Vec<(u64, usize, Arc<RDone>)> = Vec::new();
        let mut rest: Vec<u64> = Vec::new();
        for &x in &file {
            if c.loc.contains_key(&(l, x)) {
                // (a host expert given back to the file above cannot be one of these: the needed host ones are up)
                put(self, c, x, &none, reading)?;
                continue;
            }
            match c.ahead.remove(&(l, x)) {
                Some((k, done)) => {
                    c.stage_rd[k] = None;
                    c.stage_held[k] = true;
                    ahead.push((x, k, done));
                }
                None => rest.push(x),
            }
        }
        let free = c.stage_held.iter().filter(|h| !**h).count();
        let staged: Vec<u64> = rest.iter().copied().take(free).collect();
        let late: Vec<u64> = rest.iter().copied().skip(free).collect();
        let ts = Instant::now();
        // the slots this step holds: given back on an error once every read into them has ended (release_held)
        let mut held: Vec<usize> = ahead.iter().map(|a| a.1).collect();
        let ks = if staged.is_empty() { Vec::new() } else {
            match self.stage_slots(c, staged.len()) {
                Ok(ks) => ks,
                Err(e) => {
                    for (_, _, done) in &ahead {
                        let _ = done.wait();
                    }
                    release_held(&mut c.stage_held, held);
                    return Err(e);
                }
            }
        };
        held.extend(&ks);
        for &k in &ks {
            c.stage_held[k] = true;
        }
        STAGED_READS.fetch_add(staged.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let sb = c.slot_bytes;
        let base = c.stage.as_mut_slice().as_mut_ptr() as usize;
        let mut failed: Option<String> = None;
        let (tr, li) = (trace_reads(), (l as usize).min(63));
        let rel = std::sync::atomic::Ordering::Relaxed;
        if tr {
            L_STAGED[li].fetch_add(staged.len() as u64, rel);
            L_AHEAD[li].fetch_add(ahead.len() as u64, rel);
            L_AHEAD_READY[li].fetch_add(ahead.iter().filter(|a| a.2.is_done()).count() as u64, rel);
        }
        let mut stuck_max = 0u64;
        std::thread::scope(|sc| {
            // (expert, staging slot, the read's result, when it ended)
            let (tx, rx) = std::sync::mpsc::channel::<(u64, usize, std::result::Result<(), String>, Instant)>();
            for (&x, &k) in staged.iter().zip(&ks) {
                let tx = tx.clone();
                sc.spawn(move || {
                    // SAFETY: staging slot k is held for this read alone until its copy up is queued below
                    let buf = unsafe { std::slice::from_raw_parts_mut((base + k * sb) as *mut u8, sb) };
                    let r = read_expert_par(m, vq, x, buf, false, true).map_err(|e| e.0);
                    let _ = tx.send((x, k, r, Instant::now()));
                });
            }
            drop(tx);
            for (x, k, done) in ahead.drain(..) {
                let ta = Instant::now();
                let r = done.wait();
                let w = ta.elapsed().as_nanos() as u64;
                ENS_AHEAD_NS.fetch_add(w, rel);
                if tr {
                    L_AHEAD_NS[li].fetch_add(w, rel);
                }
                AHEAD_TAKEN.fetch_add(1, rel);
                if failed.is_none() {
                    if let Err(e) = r.and_then(|_| put(self, c, x, &HashMap::from([(x, k)]), reading)) {
                        failed = Some(e.0);
                    }
                }
            }
            for (x, k, r, at) in rx {
                if tr {
                    let w = at.elapsed().as_nanos() as u64;
                    STUCK_NS.fetch_add(w, rel);
                    stuck_max = stuck_max.max(w);
                }
                if failed.is_none() {
                    if let Err(e) = r.map_err(Error).and_then(|_| put(self, c, x, &HashMap::from([(x, k)]), reading)) {
                        failed = Some(e.0);
                    }
                }
            }
        });
        if tr {
            STUCK_MAX_NS.fetch_add(stuck_max, rel);
            L_STAGE_NS[li].fetch_add(ts.elapsed().as_nanos() as u64, rel);
        }
        if let Some(x) = failed {
            // (the scope joined the staged reads, and the reads ahead were each waited for)
            release_held(&mut c.stage_held, held);
            return Err(Error(format!("reading experts: {x}")));
        }
        FILE_NS.fetch_add(ts.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        ENS_STAGE_NS.fetch_add(ts.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        c.xt_file += ts.elapsed().as_nanos() as u64;
        // past the staging slots: read in turn by swap_in itself
        for &x in &late {
            put(self, c, x, &none, reading)?;
        }
        self.keep_spare(c, tick, reading)?;
        Ok(())
    }

    /// The experts of `missing` held by neither VRAM nor host memory read from the file into staging slots, up to
    /// STAGE of them at once on threads of their own: expert -> its slot
    fn stage_reads(&self, m: &Model, vq: &LayerVq, c: &mut Store, l: u64, missing: &[u64], prompt: bool) -> Result<HashMap<u64, usize>> {
        let free = c.stage_held.iter().filter(|h| !**h).count();
        let file: Vec<u64> = missing.iter().copied().filter(|x| !c.loc.contains_key(&(l, *x))).take(free).collect();
        let mut at = HashMap::new();
        if file.is_empty() {
            return Ok(at);
        }
        let t0 = Instant::now();
        let ks = self.stage_slots(c, file.len())?;
        STAGED_READS.fetch_add(file.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let sb = c.slot_bytes;
        let mut slices: Vec<Option<&mut [u8]>> = c.stage.as_mut_slice().chunks_mut(sb).map(Some).collect();
        let jobs: Vec<(u64, &mut [u8])> = file.iter().zip(&ks).map(|(x, k)| (*x, slices[*k].take().unwrap())).collect();
        let failed: Mutex<Option<String>> = Mutex::new(None);
        std::thread::scope(|sc| {
            for (x, buf) in jobs {
                let failed = &failed;
                sc.spawn(move || {
                    if let Err(e) = read_expert_par(m, vq, x, buf, prompt && prompt_odirect(), !prompt) {
                        *failed.lock().unwrap() = Some(e.0);
                    }
                });
            }
        });
        if let Some(x) = failed.into_inner().unwrap() {
            return Err(Error(format!("reading experts: {x}")));
        }
        for (x, k) in file.iter().zip(ks) {
            c.stage_held[k] = true;
            at.insert(*x, k);
        }
        FILE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(at)
    }

    /// Decode: the experts layer l is expected to want, swapped in now (only ones in host memory; at most `limit`)
    fn prefetch(&self, m: &Model, l: u64, want: &[u64], limit: usize) -> Result<()> {
        let Ok(groups) = self.by_store(l, want) else { return Ok(()) };
        let mut n = 0;
        for (si, ks) in groups {
            if n >= limit {
                break;
            }
            let sub: Vec<u64> = ks.iter().map(|&k| want[k]).collect();
            n += self.prefetch_in(m, si, l, &sub, limit - n)?;
        }
        Ok(())
    }
    fn prefetch_in(&self, m: &Model, si: usize, l: u64, want: &[u64], limit: usize) -> Result<usize> {
        let vq = &self.vq[&l];
        let mut c = self.stores[si].lock().unwrap();
        let c = &mut *c;
        let tick = c.tick;
        let cand: Vec<u64> = want.iter().copied().filter(|ex| matches!(c.loc.get(&(l, *ex)), Some(Loc::R(_)))).take(limit).collect();
        let xt = crate::xtrace::experts_on();
        if xt {
            c.xt_snapshot(self.ops.gpu.index, si);
            c.xt.clear();
        }
        let xt_line = |c: &mut Store| {
            if xt {
                let n = DEC_STEPS.load(std::sync::atomic::Ordering::Relaxed);
                crate::xtrace::experts(&serde_json::json!({"t": "P", "n": n, "g": self.ops.gpu.index, "si": si, "l": l, "tk": tick, "want": want, "limit": limit,
                    "cand": cand, "ops": c.xt.trim_end()}).to_string());
                c.xt.clear();
            }
        };
        if cand.is_empty() {
            xt_line(c);
            return Ok(0);
        }
        let order = c.victims(tick, cand.len());
        protect_sources(&c.loc, &mut c.rused, l, &cand, tick);
        let mut reading: HashMap<usize, i64> = HashMap::new();
        let none = HashMap::new();
        for (ex, &s) in cand.iter().zip(&order) {
            if let Some(tk) = self.swap_in(m, vq, c, l, *ex, s, &mut reading, &none)? {
                c.prefetched.insert((l, *ex), tk);
                c.pf_issued += 1;
            }
            c.vused[s] = tick;
        }
        self.keep_spare(c, tick, &reading)?;
        if check_places() {
            places_ok(&c.loc, &c.vowner, &c.rowner, &c.rfree).map_err(|x| Error(format!("the expert store after a prefetch of layer {l}: {x}")))?;
        }
        xt_line(c);
        Ok(cand.len())
    }
}

/// A source layer's compressed keys: the cache (fp16 [ctx / ratio + 1][512], normed, rotated, fp4-simulated), at
/// ratio 2 the ring of its last tokens' projections, and the indexer's keys (fp16 [ctx / ratio + 1][128])
struct Comp {
    ratio: usize,
    cache: DevBuf,
    ring: Option<DevBuf>,
    idx: DevBuf,
}

/// A layer's attention state: the raw keys' ring (fp16 [raw_ring()][512]), and at a kv source its compressor's
struct Att {
    raw: DevBuf,
    comp: Option<Comp>,
    /// a kv source whose readers continue on the next GPU (a split past it, at an index source): its compressed and
    /// indexer keys copied there each pass
    mirror: Option<Comp>,
    /// the Looped adapter's extra passes' raw rings (a core layer's, pass 1.. at index pass - 1; empty otherwise)
    loops: Vec<DevBuf>,
}

/// the compressor's ring of a ratio-2 source: the block being built, and a verify pass rolled back
fn comp_ring(ratio: usize) -> usize {
    ratio + MAX_VERIFY
}

/// The raw keys' ring: a chunk and the window before it, and a verify pass rolled back
pub fn raw_ring() -> usize {
    prefill_chunk() + 128 + MAX_VERIFY
}

/// The towers' side of a conversation: each tower's window of main_x keys (fp16 [128][512], slot pos % 128), the last
/// pass's rows' stream means at the target layers ([3][MTP_KEEP][d]) and the ring slots the last pass overwrote
pub struct MtpS {
    rings: Vec<DevBuf>,
    mh: DevBuf,
    /// (first position, rows) of the last pass's rows in `mh`
    mh_rows: (usize, usize),
    /// the ring slots a verify pass's push overwrote: [tower][MAX_VERIFY][512] fp16, from position snap_pos
    snap: DevBuf,
    snap_at: Option<(usize, usize)>,
}

/// A conversation's state: per layer its attention state (on its layer's GPU); `pos` tokens so far, all of them in
/// `hist` (the Engram hashes the 3 before a token)
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    layers: Vec<Att>,
    hist: Vec<u32>,
    /// where this turn's generated tokens begin in `hist` (the end of the last prompt read): DRY's history
    gen_from: usize,
    /// (first position, rows) of the last pass of 2..=MAX_VERIFY rows (a rollback's bounds)
    snapped: Option<(usize, usize)>,
    mtp: Option<MtpS>,
}

/// A conversation's state at a position, in host memory
pub struct Checkpoint {
    pub pos: usize,
    bufs: Vec<Vec<u8>>,
    pub bytes: usize,
}

impl Checkpoint {
    /// The checkpoint as a file: "NSD41", the position, the buffers
    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        let u = |w: &mut dyn std::io::Write, x: usize| w.write_all(&(x as u64).to_le_bytes());
        w.write_all(b"NSD41")?;
        u(w, self.pos)?;
        u(w, self.bufs.len())?;
        for b in &self.bufs {
            u(w, b.len())?;
            w.write_all(b)?;
        }
        Ok(())
    }

    pub fn read_from(r: &mut impl std::io::Read) -> std::io::Result<Checkpoint> {
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "not a checkpoint file");
        let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        let mut magic = [0u8; 5];
        r.read_exact(&mut magic)?;
        if &magic != b"NSD41" {
            return Err(bad());
        }
        let pos = u(r)?;
        let n = u(r)?;
        let mut bufs = Vec::with_capacity(n);
        let mut bytes = 0;
        for _ in 0..n {
            let len = u(r)?;
            if len > 1 << 34 {
                return Err(bad());
            }
            let mut v = vec![0u8; len];
            r.read_exact(&mut v)?;
            bytes += len;
            bufs.push(v);
        }
        Ok(Checkpoint { pos, bufs, bytes })
    }
}

/// Generation from a fed prompt: `Ds41::step` commits the next token(s) each call. The last committed token is fed at
/// the start of the following call.
pub struct Decoder {
    logits: Vec<f32>,
    next: Option<u32>,
    /// the towers' drafts for the positions after `next`
    drafts: Vec<u32>,
    mtp: bool,
    pub drafted: u64,
    pub accepted: u64,
    /// the draft policy (NS_DS41_DRAFT_STOP): the depth now, full accepts in a row, drafts rejected since the depth moved
    depth: usize,
    full_run: u32,
    rejected: u32,
    /// copy drafts (NS_DS41_ECHO): the conversation indexed (its prompt and committed tokens, the pending one last; None: off,
    /// or no context given), the copy chain planned for the next step and whether that plan is made, the echo's chain behind
    /// it (the record), the planner's measurements
    echo: Option<crate::echo::Echo>,
    copy: Option<Vec<u32>>,
    planned: bool,
    chain: Vec<crate::echo::Vote>,
    plan: copy::Plan,
}

impl Decoder {
    pub fn pending(&mut self) -> Option<u32> {
        self.drafts.clear();
        self.copy = None;
        self.planned = false;
        self.next.take()
    }

    /// The conversation so far (its prompt and committed tokens: a pending token is the last), for copy drafts (NS_DS41_ECHO)
    pub fn set_context(&mut self, tokens: &[u32]) {
        if echo_on() {
            self.echo = Some(crate::echo::Echo::new(tokens));
        }
    }
}

/// Whether decoders index their conversation for copy drafts (NS_DS41_ECHO, default 1; 0 off). The engine takes them only
/// with plain verify rows (`Ds41::echo_rows`: not the -fast card)
fn echo_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_ECHO").map_or(true, |v| v != "0"))
}

pub struct Ds41<'g> {
    pub m: Model<'g>,
    pub parts: Vec<Part>,
    /// layer -> part
    owner: Vec<usize>,
    pub load_seconds: f64,
    pub load_bytes: u64,
    pub engram: Option<Engram>,
    prof: Option<Mutex<BTreeMap<&'static str, (f64, u64)>>>,
    /// the towers are loaded (on the last part)
    pub mtp: bool,
    /// the kv source mirrored on the second GPU (the parts split at an index source after it)
    mirror_src: Option<u64>,
    /// a pipelined prompt's candidate blocks for the second GPU, a chunk's at a time in order (the first stage runs a
    /// chunk ahead: its blocks must not land while the second GPU still reads the chunk before's)
    cand_q: Mutex<std::collections::VecDeque<Vec<u8>>>,
    pipelining: std::sync::atomic::AtomicBool,
    /// the vision sidecar (NS_DS41_VISION), when there is one
    pub vision: Option<crate::vision::Vision>,
    /// DRY against repeated runs (NS_DS41_DRY) and the tokens that break a run
    dry: Option<(crate::dry::Dry, crate::dry::Vocab)>,
    /// the margin gate's second set (NS_DS41_GATE), when on
    gate_set: Option<GateSet>,
    /// the Looped adapter (NS_DS41_LOOP >= 2), when on
    pub looped: Option<crate::looped::Looped>,
    /// copy drafts (NS_DS41_ECHO): the most rows a copy chain's verify pass has (NS_DS41_ECHO_ROWS, default MAX_VERIFY; 0
    /// off), the timing aid's fixed rows (NS_DS41_ECHO_FIX), the steps / drafts / accepted so far, a line a step
    /// (NS_DS41_STEPLOG=FILE), and whether a prompt read's stop is running (admission: its steps take no copies)
    pub echo_rows: usize,
    echo_fix: Option<usize>,
    echo_count: Mutex<(u64, u64, u64)>,
    steplog: Option<Mutex<std::fs::File>>,
    in_stop: std::sync::atomic::AtomicBool,
    /// the expert stand-ins (NS_DS41_STANDIN; None: unset, nothing of them runs) and the fitter's capture (NS_DS41_STI_CAPTURE)
    sti: Option<sti::Sti>,
    cap: Option<crate::standin::Capture>,
}

/// the decode products' kernel variants (ds41.h: ns_ds41_vq_mmv): 0 a sub-group a row (float32 codebook), 1 a lane a row
/// (the E4M3 bytes), 2 a lane a row (fp16 codebook), 3 a sub-group a row (fp16), 4 a lane a row (the bytes two at once),
/// 5 by lookup table (each group of 8 values of x against every codebook entry, in local memory)
const VQ_VARIANTS: usize = 6;

/// The widened codebook variant `var` reads: float32 (0), fp16 (2, 3), none (the bytes)
fn vq_wide<'a>(wide: (&'a HashMap<u64, DevBuf>, &'a HashMap<u64, DevBuf>), l: u64, var: i32) -> Option<&'a DevBuf> {
    match var {
        0 => wide.0.get(&l),
        2 | 3 => wide.1.get(&l),
        _ => None,
    }
}

/// The decode products' fastest kernel variant on this GPU for each index width of its layers, [gate | up, down]: both
/// timed on six of a layer's experts in VRAM, one token (NS_DS41_VQ_V=0..4 sets it instead). Which wins depends on the
/// GPU and the shape (B70 + B65: 3 or 4 for gate | up, 2 or 4 for down).
#[allow(clippy::too_many_arguments)]
fn vq_pick(o: &Ops, g: &crate::model::Geometry, vq: &HashMap<u64, LayerVq>, cbs: &HashMap<u64, DevBuf>, wide: (&HashMap<u64, DevBuf>, &HashMap<u64, DevBuf>),
           stores: &[Mutex<Store>],
           store_of: &HashMap<(u64, usize), usize>, draft: &HashMap<u64, DevBuf>, mtp: bool, log: &mut dyn FnMut(String)) -> Result<HashMap<usize, [i32; 2]>> {
    let mut out = HashMap::new();
    if let Some(v) = std::env::var("NS_DS41_VQ_V").ok().and_then(|v| v.parse::<i32>().ok()) {
        for l in vq.values().filter(|l| l.std.is_none()) {
            out.insert(l.nbit, [v, v]);
        }
        return Ok(out);
    }
    let (d, f) = (g.n_embd as usize, g.ffn_expert as usize);
    let mut layers: Vec<u64> = vq.keys().copied().collect();
    layers.sort();
    for l in layers {
        let v = &vq[&l];
        if v.std.is_some() || out.contains_key(&v.nbit) {
            continue;
        }
        // six of the layer's experts in VRAM: the store's slots it owns, or the towers' buffer
        let bases: Vec<u64> = match (draft.get(&l), store_of.get(&(l, v.span.next_multiple_of(256)))) {
            (Some(buf), _) => (0..6).map(|x| buf.ptr() as u64 + (x * v.span.next_multiple_of(256)) as u64).collect(),
            (None, Some(&si)) => {
                let c = stores[si].lock().unwrap();
                (0..c.base).filter(|s| c.vowner[*s].is_some_and(|k| k.0 == l)).take(6).map(|s| {
                    let (ch, at) = c.vat(s);
                    c.vram[ch].ptr() as u64 + at as u64
                }).collect()
            }
            _ => Vec::new(),
        };
        if bases.len() < 6 {
            continue;
        }
        let n = bases.len();
        let mut tb: Vec<u8> = Vec::new();
        let mut meta: Vec<i32> = Vec::new();
        for w in 0..2 {
            for (x, b) in bases.iter().enumerate() {
                tb.extend((b + if w == 0 { v.gate } else { v.up } as u64).to_le_bytes());
                meta.extend([1, (w * n + x) as i32, 0, 0, 0, 0, 0, 0, 0, 0]);
            }
        }
        tb.extend(i32s(&meta));
        let (gl, gmax) = crate::ops::lut_lists(1, (0..2 * n).map(|e| (0, e, 0))).ok_or("vq_pick: the lists")?;
        tb.extend(gl);
        let mut db: Vec<u8> = bases.iter().flat_map(|b| (b + v.down as u64).to_le_bytes()).collect();
        db.extend(i32s(&(0..n).flat_map(|x| [1, x as i32, x as i32, 0, 0, 0, 0, 0, 0, 0]).collect::<Vec<_>>()));
        let (dl, dmax) = crate::ops::lut_lists(n, (0..n).map(|e| (e, e, 0))).ok_or("vq_pick: the lists")?;
        db.extend(dl);
        let (gt, dt) = (DevBuf::new(&o.gpu, tb.len())?, DevBuf::new(&o.gpu, db.len())?);
        gt.write(0, &tb)?;
        dt.write(0, &db)?;
        let x = DevBuf::f32(&o.gpu, n * f.max(d))?;
        x.fill(0)?;
        let y = DevBuf::f32(&o.gpu, 2 * n * f.max(d))?;
        let mut pick = [0i32; 2];
        for (k, (tab, e, rows, cols, lut)) in [(&gt, 2 * n, f, d, (1, gmax)), (&dt, n, d, f, (n, dmax))].into_iter().enumerate() {
            let run = |var: i32, reps: usize| -> Result<f64> {
                let t0 = Instant::now();
                for _ in 0..reps {
                    o.vq_mmv(tab, e, (&cbs[&l], vq_wide(wide, l, var)), &x, (&y, 0), e, rows, cols, v.nbit, var, Some(lut))?;
                }
                o.gpu.sync()?;
                Ok(t0.elapsed().as_secs_f64() * 1e6 / reps as f64)
            };
            // the clocks up first, then each twice in turn
            let t0 = Instant::now();
            while t0.elapsed().as_secs_f64() < 0.15 {
                run(0, 10)?;
            }
            let mut best = [f64::MAX; VQ_VARIANTS];
            // not with the draft towers: the table is built a column at a time (a verify pass's rows cost each its own),
            // and one-token passes must use the verify passes' kernel (their rows bit-identical)
            let lut = !mtp && std::env::var("NS_DS41_VQ_LUT").map_or(true, |v| v != "0");
            for _ in 0..2 {
                for (var, b) in best.iter_mut().enumerate().filter(|(v, _)| lut || *v as i32 != crate::ops::VQ_LUT) {
                    *b = b.min(run(var as i32, 20)?);
                }
            }
            pick[k] = (0..VQ_VARIANTS).min_by(|a, b| best[*a].total_cmp(&best[*b])).unwrap_or(0) as i32;
            log(format!("{}: {}-bit VQ {} products: {} us (variants 0-{}) - taking {}", o.gpu.name, v.nbit, ["gate | up", "down"][k],
                        best.iter().map(|b| format!("{b:.0}")).collect::<Vec<_>>().join(" / "), VQ_VARIANTS - 1, pick[k]));
        }
        out.insert(v.nbit, pick);
    }
    Ok(out)
}

/// the small tensors kept as float32 vectors
const VECTORS: [Role; 15] = [Role::OutputNorm, Role::AttnNorm, Role::FfnNorm, Role::HcAttnBase, Role::HcAttnScale, Role::HcFfnBase, Role::HcFfnScale,
                             Role::QANorm, Role::KvNorm, Role::Sinks, Role::CompNorm, Role::IdxKNorm, Role::RouterBias, Role::MtpMainNorm, Role::MtpOutNorm];

impl Part {
    /// The part's layers onto its GPU (the head and the towers when `last`), its expert stores and pinned mirror.
    #[allow(clippy::too_many_arguments)]
    fn load(m: &Model, gpu: &Arc<Gpu>, layers: Range<u64>, last: bool, mtp: bool, expert_bytes: Option<usize>, mirror_bytes: usize, kv_reserve: usize,
            log: &mut dyn FnMut(String)) -> Result<Part> {
        let g = &m.g;
        let ops = Ops::new(gpu.clone())?;
        let scratch = DevBuf::f32(gpu, SCRATCH)?;
        let mut mats = BTreeMap::new();
        let mut vecs = BTreeMap::new();
        let mut bytes = 0u64;
        let towers: Vec<u64> = if last && mtp { (g.n_layer..g.n_layer + g.n_mtp).collect() } else { Vec::new() };
        let mut todo: Vec<(u64, Vec<Role>)> = Vec::new();
        if last {
            let mut v = vec![Role::OutputNorm, Role::Output];
            if mtp {
                v.extend([Role::MtpMainProj, Role::MtpMainNorm, Role::MtpMarkovEmbd, Role::MtpMarkovHead, Role::MtpConfidence, Role::MtpOutNorm]);
            }
            todo.push((0, v));
        }
        todo.extend(layers.clone().chain(towers.iter().copied()).map(|l| (l, m.roles(l))));
        for (l, roles) in todo {
            for r in roles {
                if matches!(r, Role::Experts | Role::ExpGate | Role::ExpUp | Role::ExpDown | Role::TokenEmbd | Role::EngramK) || (r == Role::EngramQ && (!g.std || g.xq)) {
                    continue; // the experts through the stores; the embedding's rows per token; q x k below
                }
                let t = m.tensor(l, r).ok_or_else(|| Error(format!("block {l}: {r:?} missing")))?;
                let n = t.elements() as usize;
                let cols = *t.shape.last().unwrap_or(&1) as usize;
                let to_q4k = dense_q4k() && n.is_multiple_of(256) && cols.is_multiple_of(256)
                    && match t.ty {
                        GType::Q8_0 => dense_q4k_role(r),
                        // the shared Q6_K product is slow: a Q6_K one of the eight always
                        GType::Q6K => matches!(r, Role::QA | Role::QB | Role::Kv | Role::OutA | Role::OutB | Role::ShGate | Role::ShUp | Role::ShDown),
                        // the XQ file's Engram projection: as float32, 630 MB read a token at each Engram layer
                        GType::F16 => r == Role::EngramWkv,
                        _ => false,
                    };
                let (raw, ty) = if to_q4k {
                    let from = match t.ty {
                        GType::Q6K => crate::requant::From::Q6K,
                        GType::F16 => crate::requant::From::F16,
                        _ => crate::requant::From::Q8_0,
                    };
                    let q = q4k_of(m, t, n, from)?;
                    let raw = DevBuf::new(gpu, q.len())?;
                    raw.write(0, &q)?;
                    bytes += q.len() as u64;
                    (raw, GType::Q4K)
                } else {
                    let host = m.file.read(t).map_err(e)?;
                    let raw = DevBuf::new(gpu, t.bytes as usize)?;
                    raw.write(0, &host)?;
                    bytes += t.bytes;
                    (raw, t.ty)
                };
                if VECTORS.contains(&r) {
                    let f = DevBuf::f32(gpu, n)?;
                    ops.dequant(t.ty.code(), &raw, 0, t.bytes as usize, n, &f)?;
                    vecs.insert((l, r), f);
                } else if !to_q4k && matches!(t.ty, GType::F32 | GType::F16 | GType::BF16) {
                    let f = DevBuf::f32(gpu, n)?;
                    ops.dequant(t.ty.code(), &raw, 0, t.bytes as usize, n, &f)?;
                    mats.insert((l, r), Mat { buf: f, ty: GType::F32, rows: n / cols, cols });
                } else if matches!(ty, GType::Q4K | GType::Fp8B32) || ops.mmvq_supported(ty.code()) {
                    mats.insert((l, r), Mat { buf: raw, ty, rows: n / cols, cols });
                } else {
                    return Err(Error(format!("{}: type {} is not one this engine multiplies", t.name, t.ty.name())));
                }
            }
            // the Engram's q x k (only ever used as their product)
            if g.is_engram(l) && layers.contains(&l) {
                let rd = |r: Role| -> Result<Vec<f32>> {
                    let t = m.tensor(l, r).ok_or_else(|| Error(format!("block {l}: {r:?} missing")))?;
                    Ok(m.file.read(t).map_err(e)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
                };
                // the llama.cpp form stores the product already (engram_gate)
                let qk = if g.std && !g.xq {
                    rd(Role::EngramQ)?
                } else {
                    let (q, k) = (rd(Role::EngramQ)?, rd(Role::EngramK)?);
                    q.iter().zip(&k).map(|(a, b)| a * b).collect::<Vec<f32>>()
                };
                vecs.insert((l, Role::EngramQ), DevBuf::from_f32(gpu, &qk)?);
            }
        }
        gpu.sync()?;
        let mut groups = BTreeMap::new();
        for l in layers.clone().chain(towers.iter().copied()) {
            let w = mats.get(&(l, Role::OutA)).ok_or_else(|| Error(format!("block {l}: o_a missing")))?;
            if w.ty != GType::Fp8B32 {
                let gs = (0..g.o_groups as usize).map(|gi| w.rows_view(gi * g.o_lora as usize, g.o_lora as usize)).collect::<Result<Vec<_>>>()?;
                groups.insert(l, gs);
            }
        }
        let q8 = DevBuf::new(gpu, ops.q8_1_bytes(4 * g.n_embd as usize, MMVQ_COLS))?;
        // the experts: each layer's layout and codebook
        let mut vq = HashMap::new();
        let mut cbs = HashMap::new();
        let mut cbf = HashMap::new();
        let mut cbh = HashMap::new();
        for l in layers.clone().chain(towers.iter().copied()) {
            let v = layer_vq(m, l)?;
            if let Some(s) = &v.std {
                let types: Vec<(GType, u64)> = match &s.xq {
                    Some(q) => q.ex.iter().flat_map(|&(gt, _, dt, _)| [(XQ_TYPES[gt as usize], g.n_embd), (XQ_TYPES[dt as usize], g.ffn_expert)]).collect(),
                    None => vec![(s.ty[0], g.n_embd), (s.ty[2], g.ffn_expert)],
                };
                if !types.iter().all(|(t, c)| ops.std_supported(t.code(), *c as usize)) {
                    return Err(Error(format!("block {l}: experts of {} | {} are not taken by the kernels", s.ty[0].name(), s.ty[2].name())));
                }
                vq.insert(l, v);
                continue;
            }
            if !ops.vq_supported(g.ffn_expert as usize, g.n_embd as usize, v.nbit) {
                return Err(Error(format!("block {l}: {}-bit VQ experts are not taken by the kernels", v.nbit)));
            }
            let cb = DevBuf::new(gpu, v.cb_bytes.len())?;
            cb.write(0, &v.cb_bytes)?;
            let f = DevBuf::f32(gpu, v.cb_bytes.len())?;
            ops.vq_codebook_f32(&cb, v.cb_bytes.len(), &f)?;
            cbf.insert(l, f);
            let h = DevBuf::new(gpu, v.cb_bytes.len() * 2)?;
            ops.vq_codebook_f16(&cb, v.cb_bytes.len(), &h)?;
            cbh.insert(l, h);
            cbs.insert(l, cb);
            vq.insert(l, v);
        }
        // the towers' experts: all of them, in VRAM
        let mut draft = HashMap::new();
        let mut draft_bytes = 0;
        for &l in &towers {
            let v = &vq[&l];
            let span = v.span.next_multiple_of(256);
            let n_ex = if v.std.is_some() { g.mtp_expert as usize } else { v.starts.len() };
            let buf = DevBuf::new(gpu, span * n_ex)?;
            let mut host = vec![0u8; v.span];
            for x in 0..n_ex as u64 {
                read_expert(m, v, x, &mut host)?;
                buf.write(x as usize * span, &host)?;
            }
            draft_bytes += buf.len;
            draft.insert(l, buf);
        }
        if !towers.is_empty() {
            log(format!("{}: the {} draft towers' experts in VRAM ({:.2} GiB)", gpu.name, towers.len(), gib(draft_bytes)));
        }
        // the stores: one a slot size (LayerVq::slot_of: a layer's span, or for the XQ file each expert's own), VRAM and
        // the mirror shared by their experts' bytes. Without a profile, every layer the same share of VRAM, host memory
        // and the file (expert-major order: in layer order the last layers were the file's alone - a prompt pass read all
        // of their experts from the file)
        let by_layer = std::env::var("NS_DS41_PLACE").is_ok_and(|v| v == "layer");
        let keys: Vec<(u64, u64)> = if by_layer {
            layers.clone().flat_map(|l| (0..g.n_expert).map(move |x| (l, x))).collect()
        } else {
            (0..g.n_expert).flat_map(|x| layers.clone().map(move |l| (l, x))).collect()
        };
        let mut classes: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();
        for k in keys {
            classes.entry(vq[&k.0].slot_of(k.1)).or_default().push(k);
        }
        let total_bytes: usize = classes.iter().map(|(sb, ks)| sb * ks.len()).sum::<usize>().max(1);
        let ring_slot = classes.keys().copied().max().unwrap_or(0);
        let ring_bytes = prompt_ring() * ring_slot;
        let budget = match expert_bytes {
            Some(b) => b,
            None => gpu.free_or_guess().map(|f| {
                let pass = (900 << 20) + prefill_chunk() * (400 << 10);
                (f as usize).saturating_sub(pass + arena_bytes() + SMALL_ARENA + kv_reserve + keep_free() + ring_bytes + (512 << 20))
            })?,
        };
        // with several stores and a profile, each gets the slots its experts take in the profile's ranking over all of
        // them (VRAM first, then host memory); without, each the share of its bytes
        let ranked: Option<HashMap<usize, (usize, usize)>> = expert_profile().filter(|_| classes.len() > 1).map(|prof| {
            let mut all: Vec<(usize, (u64, u64))> = classes.iter().flat_map(|(sb, ks)| ks.iter().map(move |k| (*sb, *k))).collect();
            all.sort_by(|(_, a), (_, b)| profile_w(prof, b).total_cmp(&profile_w(prof, a)));
            let (mut out, mut used): (HashMap<usize, (usize, usize)>, usize) = (HashMap::new(), 0);
            for (sb, _) in all {
                used += sb;
                let e = out.entry(sb).or_insert((0, 0));
                if used <= budget {
                    e.0 += 1;
                } else if used <= budget + mirror_bytes {
                    e.1 += 1;
                } else {
                    break;
                }
            }
            out
        });
        let mut stores = Vec::new();
        let mut store_of = HashMap::new();
        let (mut nv_all, mut nr_all) = (0, 0);
        let t0 = Instant::now();
        for (slot_bytes, ks) in &classes {
            let slot_bytes = *slot_bytes;
            let n_exp = ks.len();
            let share = |b: usize| (b as u128 * (slot_bytes * n_exp) as u128 / total_bytes as u128) as usize;
            let per_chunk = (CHUNK / slot_bytes).max(1);
            let (nv, nr) = match ranked.as_ref() {
                Some(r) => r.get(&slot_bytes).copied().unwrap_or((0, 0)),
                None => (share(budget) / slot_bytes, share(mirror_bytes) / slot_bytes),
            };
            // a decode pass of 8 rows can want 48 of a layer's experts from one store
            let nv = nv.max(64).min(n_exp);
            let nr = if n_exp > nv { nr.min(n_exp - nv + 1) } else { 0 };
            let mut ls: Vec<u64> = ks.iter().map(|k| k.0).collect();
            ls.sort_unstable();
            ls.dedup();
            let mut vram = Vec::new();
            let mut have = 0;
            while have < nv {
                let k = per_chunk.min(nv - have);
                vram.push(DevBuf::new(gpu, k * slot_bytes)?);
                have += k;
            }
            let mut host = Vec::new();
            let mut have = 0;
            while have < nr {
                let k = per_chunk.min(nr - have);
                host.push(HostBuf::new(gpu, k * slot_bytes)?);
                have += k;
            }
            let mut all: Vec<(u64, u64)> = ks.clone();
            if let Some(prof) = expert_profile() {
                all.sort_by(|a, b| profile_w(prof, b).total_cmp(&profile_w(prof, a)));
            }
            let in_v: Vec<(u64, u64)> = all.iter().take(nv).copied().collect();
            let in_r: Vec<(u64, u64)> = all.iter().skip(nv).take(nr.saturating_sub(1)).copied().collect();
            let threads = 8;
            let failed: Mutex<Option<String>> = Mutex::new(None);
            {
                let views: Vec<Mutex<&mut [u8]>> = host.iter_mut().map(|c| Mutex::new(c.as_mut_slice())).collect();
                std::thread::scope(|sc| {
                    for th in 0..threads {
                        let (in_v, in_r, views, vq, failed, vram) = (&in_v, &in_r, &views, &vq, &failed, &vram);
                        sc.spawn(move || {
                            let mut buf = vec![0u8; slot_bytes];
                            let mut job = |i: usize, key: (u64, u64), to_v: bool| -> Result<()> {
                                let v = &vq[&key.0];
                                read_expert(m, v, key.1, &mut buf)?;
                                let (ch, o) = (i / per_chunk, (i % per_chunk) * slot_bytes);
                                let span = v.lay(key.1).3;
                                if to_v {
                                    vram[ch].write(o, &buf[..span])
                                } else {
                                    views[ch].lock().unwrap()[o..o + span].copy_from_slice(&buf[..span]);
                                    Ok(())
                                }
                            };
                            for (i, key) in in_v.iter().enumerate().skip(th).step_by(threads) {
                                if let Err(x) = job(i, *key, true) {
                                    *failed.lock().unwrap() = Some(x.0);
                                    return;
                                }
                            }
                            for (i, key) in in_r.iter().enumerate().skip(th).step_by(threads) {
                                if let Err(x) = job(i, *key, false) {
                                    *failed.lock().unwrap() = Some(x.0);
                                    return;
                                }
                            }
                        });
                    }
                });
            }
            if let Some(x) = failed.into_inner().unwrap() {
                return Err(Error(format!("loading the experts: {x}")));
            }
            let mut loc = HashMap::new();
            let mut vowner = vec![None; nv];
            for (i, k) in in_v.iter().enumerate() {
                loc.insert(*k, Loc::V(i));
                vowner[i] = Some(*k);
            }
            let mut rowner = vec![None; nr];
            for (i, k) in in_r.iter().enumerate() {
                loc.insert(*k, Loc::R(i));
                rowner[i] = Some(*k);
            }
            log(format!("{} (layers {:?}, {:.2} MiB experts): {} in VRAM ({:.1} GiB), {} in pinned host memory ({:.1} GiB), {} on the file only",
                        gpu.name, ls, slot_bytes as f64 / 1048576.0, in_v.len(), gib(nv * slot_bytes), in_r.len(), gib(nr * slot_bytes), n_exp - in_v.len() - in_r.len()));
            nv_all += nv;
            nr_all += nr;
            for l in &ls {
                store_of.insert((*l, slot_bytes), stores.len());
            }
            stores.push(Mutex::new(Store { vram, host, slot_bytes, per_chunk, loc, vowner, vused: vec![0; nv], rfree: (in_r.len()..nr).collect(), rowner, rused: vec![0; nr], rmark: None, tick: 0, hits: 0, rread: HashMap::new(),
                                           slotaddr: None, vzero: HashMap::new(), n_expert: g.n_expert as usize,
                                           misses: 0, from_host: 0, from_file: 0, direct: 0, rwrite: HashMap::new(), down_any: None, vfill: HashMap::new(),
                                           last_up: None, gu_last: None, prefetched: HashMap::new(), usage: HashMap::new(), base: nv, lend: 0, lent: false, lend_at: 0, taken: 0, lend_chunk: 0, xlend: 0, x_chunk: 0, x_on: 0, pf_issued: 0,
                                           pf_used: 0, stage: HostBuf::new(gpu, STAGE * slot_bytes)?, stage_tk: vec![None; STAGE], stage_next: 0,
                                           stage_rd: vec![None; STAGE], ahead: HashMap::new(), stage_held: vec![false; STAGE],
                                           xt: String::new(), xt_file: 0, xt_snap: false }));
        }
        log(format!("{}: {:.2} GiB of weights, the experts loaded in {:.1} s", gpu.name, gib(bytes as usize), t0.elapsed().as_secs_f64()));
        let big = DevBuf::new(gpu, arena_bytes())?;
        let small = DevBuf::new(gpu, SMALL_ARENA)?;
        // the big arena lent to the stores while no prompt chunk needs it: shared by their VRAM bytes (NS_DS41_LEND_SPREAD,
        // default 1), so every layer keeps its share of VRAM experts at any prompt chunk; 0: all of it to the largest store
        // (at a 16384-token chunk that store's layers then held twice the slots a layer of the others did)
        let mut lent = false;
        if lend_arena() {
            let shares: Vec<(usize, usize, usize)> = if lend_spread() {
                let sizes: Vec<(usize, usize)> = stores.iter().map(|s| { let c = s.lock().unwrap(); (c.slot_bytes, c.vowner.len()) }).collect();
                let weight: usize = sizes.iter().map(|(sb, n)| sb * n).sum::<usize>().max(1);
                let mut off = 0;
                let mut out = Vec::new();
                for (i, (sb, nv)) in sizes.into_iter().enumerate() {
                    let n = ((big.len as u128 * (sb * nv) as u128 / weight as u128) as usize / sb).min(big.len.saturating_sub(off) / sb);
                    if n > 0 {
                        out.push((i, off, n));
                        off = (off + n * sb).next_multiple_of(256);
                    }
                }
                out
            } else {
                stores.iter().enumerate().max_by_key(|(_, s)| { let c = s.lock().unwrap(); c.slot_bytes * c.vowner.len() })
                    .map(|(i, s)| (i, 0, big.len / s.lock().unwrap().slot_bytes)).into_iter().collect()
            };
            for (si, at, n) in shares {
                let mut c = stores[si].lock().unwrap();
                if n > 0 {
                    let v = big.view(at, n * c.slot_bytes)?;
                    c.vram.push(v);
                    c.lend_chunk = c.vram.len() - 1;
                    let nv = c.vowner.len();
                    c.vowner.resize(nv + n, None);
                    c.vused.resize(nv + n, 0);
                    c.base = nv;
                    c.lend = n;
                    c.lend_at = at;
                    c.lent = true;
                    lent = true;
                    nv_all += n;
                    // filled now with the profile's next experts (in neither VRAM nor host memory): empty, they waited for
                    // decode's misses to fill them one file read at a time (NS_DS41_FILL_LENT=1; default off)
                    if fill_lent() {
                        let sb = c.slot_bytes;
                        let mut keys: Vec<(u64, u64)> = (0..g.n_expert).flat_map(|x| layers.clone().map(move |l| (l, x)))
                            .filter(|k| vq[&k.0].slot_of(k.1) == sb && !c.loc.contains_key(k)).collect();
                        if let Some(prof) = expert_profile() {
                            keys.sort_by(|a, b| profile_w(prof, b).total_cmp(&profile_w(prof, a)));
                        }
                        keys.truncate(n);
                        let (sb, lc) = (c.slot_bytes, c.lend_chunk);
                        let failed: Mutex<Option<String>> = Mutex::new(None);
                        {
                            let (keys, vq, failed, dst) = (&keys, &vq, &failed, &c.vram[lc]);
                            std::thread::scope(|sc| {
                                for th in 0..8 {
                                    sc.spawn(move || {
                                        let mut buf = vec![0u8; sb];
                                        for (i, key) in keys.iter().enumerate().skip(th).step_by(8) {
                                            let v = &vq[&key.0];
                                            if let Err(x) = read_expert(m, v, key.1, &mut buf).and_then(|_| dst.write(i * sb, &buf[..v.lay(key.1).3])) {
                                                *failed.lock().unwrap() = Some(x.0);
                                                return;
                                            }
                                        }
                                    });
                                }
                            });
                        }
                        if let Some(x) = failed.into_inner().unwrap() {
                            return Err(Error(format!("filling the lent slots: {x}")));
                        }
                        for (i, k) in keys.iter().enumerate() {
                            c.loc.insert(*k, Loc::V(nv + i));
                            c.vowner[nv + i] = Some(*k);
                        }
                        log(format!("{}: the big arena's {} lent slots filled from the profile ({:.1} GiB)", gpu.name, keys.len(), gib(keys.len() * sb)));
                    }
                }
            }
        }
        // the slot table: every expert in VRAM now
        let ntab = (g.n_layer as usize) * g.n_expert as usize;
        let devtab = DevBuf::new(gpu, ntab * 8)?;
        {
            let mut host = vec![0u64; ntab];
            for st in &stores {
                let c = st.lock().unwrap();
                for (s, o) in c.vowner.iter().enumerate() {
                    if let Some((l, x)) = o {
                        if *l < g.n_layer {
                            let (ch, at) = c.vat(s);
                            host[*l as usize * g.n_expert as usize + *x as usize] = c.vram[ch].ptr() as u64 + at as u64;
                        }
                    }
                }
            }
            devtab.write(0, &host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        let xtags = if g.xq {
            let ne = g.n_expert as usize;
            let mut host = vec![0i32; ntab];
            for (l, v) in &vq {
                if *l < g.n_layer {
                    for x in 0..ne {
                        // the type word, and the up matrix's place in the slot (in 256 bytes; down follows at twice it)
                        host[*l as usize * ne + x] = v.tag(x as u64) | ((v.lay(x as u64).1 / 256) << 16) as i32;
                    }
                }
            }
            let b = DevBuf::new(gpu, ntab * 4)?;
            b.write(0, &i32s(&host))?;
            Some(b)
        } else {
            None
        };
        // each store's slot addresses on the GPU (the slot table's entries are copied from them), lent slots too
        for st in &stores {
            let mut c = st.lock().unwrap();
            let addrs = c.slot_addrs();
            let b = DevBuf::new(gpu, addrs.len().max(8))?;
            b.write(0, &addrs)?;
            c.slotaddr = Some(b);
        }
        let arena = Arena::on(if lent { small.view(0, small.len)? } else { big.view(0, big.len)? });
        let k = g.idx_top_k as usize;
        let sel = DevBuf::new(gpu, prefill_chunk().max(MAX_VERIFY) * k * 4)?;
        let cand = DevBuf::new(gpu, if g.cand_top > 0 { prefill_chunk().max(MAX_VERIFY) * g.cand_top as usize * 4 } else { 4 })?;
        let zeros = DevBuf::f32(gpu, 4 * g.head_dim as usize)?;
        zeros.fill(0)?;
        let vq_pick = vq_pick(&ops, g, &vq, &cbs, (&cbf, &cbh), &stores, &store_of, &draft, mtp, log)?;
        let ring = if ring_bytes > 0 { Some((DevBuf::new(gpu, ring_bytes)?, ring_slot)) } else { None };
        let nfs = prompt_file_slots();
        let pstage = if ring_bytes > 0 && nfs > 0 { Some((Mutex::new(HostBuf::new(gpu, nfs * ring_slot)?), ring_slot, Mutex::new(vec![None; nfs]), Mutex::new(vec![None; nfs]))) } else { None };
        Ok(Part { ops, arena, big, small, layers, mats, vecs, groups, scratch, q8, biases: Mutex::new(HashMap::new()), oa_tab: Mutex::new(HashMap::new()), pre_reads: Mutex::new(None), wrap: Mutex::new(None), pre2: Mutex::new(None), gu_ticket: Mutex::new(None), vq, cbs, cbf, cbh, vq_pick, stores, store_of, draft,
                  hold: std::sync::atomic::AtomicBool::new(false), kv_reserve, x_due: std::sync::atomic::AtomicBool::new(lent && lend_extra()), x_first: std::sync::atomic::AtomicBool::new(true), relend: std::sync::atomic::AtomicBool::new(false), expert_slots: nv_all, host_slots: nr_all, weight_bytes: bytes,
                  up: Mutex::new((HostBuf::new(gpu, UP_BYTES)?, 0)), back: Mutex::new(HostBuf::new(gpu, BACK_BYTES)?), sel, cand, zeros, ring, ring_free: Mutex::new(None), pstage, devtab, xtags, xv: HashMap::new(), xbuf: None, exact_pass: std::sync::atomic::AtomicBool::new(false),
                  reader: if file_ahead() > 0 { Some(FileReader::new(&m.file.paths, env_usize("NS_DS41_READERS", 16).max(env_usize("NS_DS41_PROMPT_READERS", 32)))?) } else { None } })
    }
}

impl<'g> Ds41<'g> {
    /// Loads the model over `gpus`: the layers split at a kv source (by default the one nearest half the layers; NS_SPLIT
    /// moves it, to another source), the head and the towers on the last. Per GPU, `expert_bytes` of VRAM for routed
    /// experts (None: what is free less the passes' needs and NS_DS41_FREE_GIB); `mirror_bytes` of pinned host memory in
    /// all (None: NS_DS41_PIN_GIB, at most what is available less 12 GiB). `kv`: (context, sessions) held back.
    pub fn load(file: &'g nextsycl_gguf::Gguf, gpus: &[Arc<Gpu>], expert_bytes: Option<usize>, mirror_bytes: Option<usize>, kv: (usize, usize), draft: bool,
                log: &mut dyn FnMut(String)) -> Result<Ds41<'g>> {
        let t0 = Instant::now();
        let m = Model::open(file).map_err(e)?;
        let errs = m.check();
        if !errs.is_empty() {
            return Err(Error(format!("the file's layout: {}", errs.join("; "))));
        }
        if gpus.is_empty() {
            return Err(Error("no GPU given".into()));
        }
        crate::ffi::std_gemm_ready(std_gemm(), crate::ffi::api()?.ds41_std_gemm.is_some())?;
        let g = &m.g;
        let n = g.n_layer;
        let k = gpus.len();
        // an explicit NS_DS41_PIN_GIB caps a mirror the caller sized too (the server's: what is available less 10 GiB and
        // its prompt cache - with the prompt and decode staging slots, ~12 GB for XQ, on top it left ~1 GB of the box's
        // 61 and a long request set off the OOM killer)
        let pin_set = std::env::var("NS_DS41_PIN_GIB").is_ok();
        let mirror = match mirror_bytes {
            Some(b) if pin_set => b.min(pin_cap()),
            Some(b) => b,
            None => pin_cap().min(mem_available().saturating_sub(12 << 30)),
        };
        // the boundaries: kv sources (a source's readers stay with it); even by count unless NS_SPLIT says
        let mut bounds: Vec<u64> = vec![0];
        let cuts: Vec<u64> = match std::env::var("NS_SPLIT") {
            Ok(v) => v.split(',').filter_map(|x| x.trim().parse::<u64>().ok()).scan(0, |a, c| { *a += c; Some(*a) }).collect(),
            // by the GPUs' compute units (a B70's 256 and a B65's 160: 24 / 16 layers, tg 17.4 -> 20.7 tok/s against halves;
            // their decode kernel times a layer measured 1 : 1.43), at the nearest kv source (two GPUs: an index source
            // too, its keys mirrored)
            Err(_) => {
                let rate: Vec<f64> = gpus.iter().map(|gp| nextsycl_core::gpu_units(gp.index).map_or(1.0, |(u, _)| (u as f64).max(1.0))).collect();
                let total: f64 = rate.iter().sum();
                let at: Vec<u64> = if k == 2 { g.kv_sources.iter().chain(&g.index_sources).copied().collect() } else { g.kv_sources.clone() };
                (1..k).map(|i| {
                    let want = n as f64 * rate[..i].iter().sum::<f64>() / total;
                    *at.iter().chain(std::iter::once(&0)).min_by(|a, b| (**a as f64 - want).abs().total_cmp(&(**b as f64 - want).abs())).unwrap_or(&0)
                }).collect()
            }
        };
        if cuts.len() + 1 != k {
            return Err(Error(format!("NS_SPLIT: {} layer counts for {k} GPUs", cuts.len())));
        }
        let mut mirror_src = None;
        for c in cuts {
            // a part begins at a kv source, before the compressed layers, or (two GPUs) at an index source: its source's
            // keys mirrored on the second GPU
            let at_index = k == 2 && g.index_sources.contains(&c) && g.kv_source(c).is_some();
            if c <= *bounds.last().unwrap() || c >= n || (g.kv_source(c).is_some() && !g.kv_sources.contains(&c) && !at_index) {
                return Err(Error(format!("a split at layer {c}: a part must begin at a kv source ({:?}), an index source ({:?}, two GPUs) or before the \
                                          compressed layers", g.kv_sources, g.index_sources)));
            }
            if at_index && !g.kv_sources.contains(&c) {
                mirror_src = g.kv_source(c);
            }
            bounds.push(c);
        }
        bounds.push(n);
        let mut parts = Vec::new();
        let mut owner = vec![0usize; n as usize];
        // the towers only when asked for (NS_DS41_MTP=1): on the B70 + B65 their drafts cost more than they save on
        // prose (a verify pass's rows cost nearly what one-token passes do: the decode products are ALU-bound), and
        // without them the last GPU holds ~2.9 GiB more experts
        let mtp = draft && g.n_mtp > 0 && mtp_on();
        // options that only act on drafts do nothing without them: said at the load, not found out from the numbers
        if !mtp && (mtp_greedy() || subst_on()) {
            return Err(Error("NS_DS41_MTP_GREEDY and NS_DS41_SUBST act on the draft towers' verify passes: they need NS_DS41_MTP=1 and drafts on".into()));
        }
        // the margin gate's second set, opened and held for the process; each part's reserve takes VRAM for a layer's experts of it
        let gate_set = gate_open(&m, gate(), log)?;
        let mut gate_vq: HashMap<u64, LayerVq> = HashMap::new();
        if let Some(gs) = &gate_set {
            for l in 0..n {
                gate_vq.insert(l, layer_vq(&gs.m, l)?);
            }
        }
        let gate_span = gate_vq.iter().map(|(l, v)| g.experts(*l).1 as usize * v.span.next_multiple_of(256)).max().unwrap_or(0);
        // the Looped adapter (NS_DS41_LOOP >= 2): its core layers' extra raw rings held per session too
        let loop_set = crate::looped::settings()?;
        let loop_core = match &loop_set {
            Some(s) => {
                let meta = crate::looped::Meta::parse(&std::fs::read_to_string(s.dir.join("loop.json")).map_err(|x| Error(format!("{}/loop.json: {x}", s.dir.display())))?)?;
                Some((meta.core, s.passes))
            }
            None => None,
        };
        let mut plans = Vec::new();
        for (i, gpu) in gpus.iter().enumerate() {
            let range = bounds[i]..bounds[i + 1];
            for l in range.clone() {
                owner[l as usize] = i;
            }
            let last = i + 1 == k;
            let share = mirror * (range.end - range.start) as usize / n as usize;
            // per session: the raw rings, the sources' compressed and index keys (fp16), the towers' rings
            let reserve: usize = range.clone().map(|l| {
                let mut b = raw_ring() * 512 * 2;
                if g.kv_sources.contains(&l) {
                    let r = g.ratio(l) as usize;
                    b += (kv.0 / r + 1) * (512 + g.idx_dim as usize) * 2;
                }
                if let Some(((c0, c1), t)) = loop_core {
                    if (c0..c1).contains(&l) {
                        b += (t - 1) * raw_ring() * 512 * 2;
                    }
                }
                b
            }).sum::<usize>() * kv.1 + if last && mtp { kv.1 * 3 * MTP_WIN * 1024 } else { 0 }
                + match mirror_src {
                    Some(sl) if i == 1 => (kv.0 / g.ratio(sl) as usize + 1) * (512 + g.idx_dim as usize) * 2 * kv.1,
                    _ => 0,
                } + gate_span;
            if reserve > 0 {
                log(format!("{}: {:.2} GiB held for the sessions' {} tokens", gpu.name, gib(reserve), kv.0 * kv.1));
            }
            plans.push((gpu, range, last, share, reserve));
        }
        // the parts load at once, a thread each (their experts' reads overlap: 20.1 s -> one GPU's time); each part's
        // lines logged after, in order
        let loaded: Vec<(Result<Part>, Vec<String>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = plans.into_iter().map(|(gpu, range, last, share, reserve)| {
                let m = &m;
                sc.spawn(move || {
                    let mut lines = Vec::new();
                    let p = Part::load(m, gpu, range, last, mtp, expert_bytes, share, reserve, &mut |s| lines.push(s));
                    (p, lines)
                })
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| (Err(Error("a part's load panicked".into())), Vec::new()))).collect()
        });
        for (p, lines) in loaded {
            for l in lines {
                log(l);
            }
            parts.push(p?);
        }
        for p in parts.iter_mut().filter(|_| gate_set.is_some()) {
            for l in p.layers.clone() {
                let v = gate_vq.remove(&l).ok_or("the margin gate: a layer without experts")?;
                let s = v.std.as_ref().ok_or("the margin gate: the second set's experts are not in ggml's row types")?;
                if !p.ops.std_supported(s.ty[0].code(), g.n_embd as usize) || !p.ops.std_supported(s.ty[2].code(), g.ffn_expert as usize) {
                    return Err(Error(format!("the margin gate: block {l}: experts of {} | {} are not taken by the kernels", s.ty[0].name(), s.ty[2].name())));
                }
                p.xv.insert(l, v);
            }
            p.xbuf = Some(DevBuf::new(&p.ops.gpu, gate_span)?);
        }
        let looped = match loop_set {
            Some(s) => {
                let ((c0, c1), _) = loop_core.ok_or("the loop's core")?;
                if c1 > n || owner[c0 as usize] != owner[c1 as usize - 1] {
                    return Err(Error(format!("the Looped adapter's core layers {c0}..{c1} must be on one GPU (layers split at {:?}; NS_SPLIT moves the split)", &bounds[1..])));
                }
                let gpu_of = |l: u64| parts[owner[l as usize]].ops.gpu.clone();
                Some(crate::looped::load(s, &gpu_of, g.n_embd as usize, log)?)
            }
            None => None,
        };
        let engram = if g.engram_layers.is_empty() {
            None
        } else {
            let dir = engram::engram_dir(&file.paths[0]);
            let en = Engram::open(file, &dir)?;
            log(format!("the Engram: layers {:?}, tables in {}", en.layers, dir.display()));
            Some(en)
        };
        let vision = match crate::vision::sidecar(&file.paths[0]) {
            Some(path) => {
                let mut v = crate::vision::Vision::open(&path, g.n_layer, g.n_embd as usize).map_err(|x| Error(x.0))?;
                if let Some(m) = file.meta("tokenizer.ggml.tokens").and_then(|t| t.as_array()).and_then(|a| a.get(v.cfg.image_token as usize))
                    .and_then(|x| x.as_str()) {
                    v.marker = m.to_string();
                }
                log(format!("the vision sidecar: {} ({} ViT layers, at most {} positions an image)", path.display(), v.cfg.layers, v.cfg.max_tokens));
                Some(v)
            }
            None => None,
        };
        let load_bytes = parts.iter().map(|p| p.weight_bytes).sum();
        let prof = std::env::var("NS_PROFILE").is_ok_and(|v| v == "1").then(|| Mutex::new(BTreeMap::new()));
        let dry = match crate::dry::Dry::from_env() {
            Some(d) => {
                let tok = nextsycl_tok::Tokenizer::from_gguf(file).map_err(Error)?;
                log(format!("DRY against repeated runs: multiplier {}, base {}, from {} tokens", d.multiplier, d.base, d.allowed));
                Some((d, crate::dry::vocab(tok.tokens.len(), |t| tok.decode(&[t]))))
            }
            None => None,
        };
        if let Some(sl) = mirror_src {
            log(format!("layers {}.. on the second GPU: kv source {sl}'s keys mirrored there", bounds[1]));
        }
        // copy drafts: plain verify rows only (no margin gate, DRY or Looped adapter: they shape or redo rows; not with cold
        // experts left out, the -fast card: which ones are left out follows the passes' order, so copies would move its text)
        let sti = sti::Sti::from_env(g.n_layer as usize, g.n_expert as usize, g.n_embd as usize, cold_skip_ahead(), cold_skip_prompt_max()).map_err(Error)?;
        if let Some(s) = &sti {
            log(s.describe());
        }
        let cap = sti::capture_from_env().map_err(Error)?;
        if cap.is_some() {
            log("NS_DS41_STI_CAPTURE: every exact layer pass's expert inputs and outputs written for the stand-ins' fitter".into());
        }
        // (and not with stand-ins in decode: which experts they replace follows the placement too)
        let echo_rows = if echo_on() && gate_set.is_none() && dry.is_none() && looped.is_none() && cold_skip() <= 0.0 && sti.as_ref().is_none_or(|s| !s.decode) {
            env_usize("NS_DS41_ECHO_ROWS", MAX_VERIFY).min(MAX_VERIFY)
        } else {
            0
        };
        if echo_rows >= 2 {
            log(format!("NS_DS41_ECHO: copy drafts from the conversation, verify passes of up to {echo_rows} rows"));
        }
        let echo_fix = std::env::var("NS_DS41_ECHO_FIX").ok().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v >= 2).map(|v| v.min(echo_rows.max(2)));
        let steplog = std::env::var("NS_DS41_STEPLOG").ok().and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new);
        Ok(Ds41 { m, parts, owner, load_seconds: t0.elapsed().as_secs_f64(), load_bytes, engram, prof, mtp, mirror_src, cand_q: Mutex::new(Default::default()),
                  pipelining: std::sync::atomic::AtomicBool::new(false), vision, dry, gate_set, looped, echo_rows, echo_fix, echo_count: Mutex::new((0, 0, 0)), steplog,
                  in_stop: std::sync::atomic::AtomicBool::new(false), sti, cap })
    }

    pub fn gpu_info(&self) -> Vec<GpuInfo> {
        self.parts.iter().map(|p| {
            let (total, free) = p.ops.gpu.memory().unwrap_or((0, None));
            GpuInfo { index: p.ops.gpu.index, name: p.ops.gpu.name.clone(), pci: p.ops.gpu.pci.clone(), total, free, layers: (p.layers.start, p.layers.end),
                      expert_slots: p.expert_slots, host_slots: p.host_slots }
        }).collect()
    }

    /// (VRAM hits, swaps, of them from host memory, host-memory reads by prompt passes, prefetched, prefetches used)
    pub fn expert_stats(&self) -> (u64, u64, u64, u64, u64, u64) {
        let mut a = (0, 0, 0, 0, 0, 0);
        for p in &self.parts {
            for s in &p.stores {
                let c = s.lock().unwrap();
                a = (a.0 + c.hits, a.1 + c.misses, a.2 + c.from_host, a.3 + c.direct, a.4 + c.pf_issued, a.5 + c.pf_used);
            }
        }
        a
    }

    /// experts read from the file on a miss
    pub fn file_reads(&self) -> u64 {
        self.parts.iter().flat_map(|p| p.stores.iter()).map(|s| s.lock().unwrap().from_file).sum()
    }

    pub fn arena_peaks(&self) -> Vec<(usize, usize)> {
        use std::sync::atomic::Ordering::Relaxed;
        self.parts.iter().map(|p| (p.arena.peak.load(Relaxed), p.arena.spills.load(Relaxed))).collect()
    }

    fn timed<T>(&self, p: &Part, name: &'static str, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let Some(pr) = &self.prof else { return f() };
        p.ops.gpu.sync()?;
        let t0 = Instant::now();
        let r = f()?;
        p.ops.gpu.sync()?;
        let mut m = pr.lock().unwrap();
        let x = m.entry(name).or_insert((0.0, 0));
        x.0 += t0.elapsed().as_secs_f64();
        x.1 += 1;
        Ok(r)
    }

    /// With NS_PROFILE=1: the time since `t0` (the GPU drained) added to `name`
    fn lap(&self, p: &Part, name: &'static str, t0: Instant) -> Result<()> {
        let Some(pr) = &self.prof else { return Ok(()) };
        p.ops.gpu.sync()?;
        let mut m = pr.lock().unwrap();
        let x = m.entry(name).or_insert((0.0, 0));
        x.0 += t0.elapsed().as_secs_f64();
        x.1 += 1;
        Ok(())
    }

    /// NS_DS41_WAVE_TRACE: the waits still pending booked (the report)
    pub fn wave_end(&self) {
        for p in &self.parts {
            crate::xtrace::wave_end(p.ops.gpu.index, &|t| p.ops.stamp_times(t).ok());
        }
    }

    pub fn profile(&self) -> Vec<(&'static str, f64, u64)> {
        let Some(p) = &self.prof else { return Vec::new() };
        let mut v: Vec<_> = p.lock().unwrap().iter().map(|(k, (s, n))| (*k, *s, *n)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    pub fn hold_arena(&self, on: bool) {
        for p in &self.parts {
            p.hold.store(on, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn part_of(&self, l: u64) -> &Part {
        &self.parts[self.owner.get(l as usize).copied().unwrap_or(self.parts.len() - 1)]
    }

    /// A new conversation, up to `max_ctx` tokens.
    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let g = &self.m.g;
        let mut layers = Vec::new();
        for l in 0..g.n_layer {
            let gpu = &self.part_of(l).ops.gpu;
            let raw = DevBuf::new(gpu, raw_ring() * 512 * 2)?;
            let comp = if g.kv_sources.contains(&l) {
                let r = g.ratio(l) as usize;
                let ring = if r > 1 {
                    let b = DevBuf::f32(gpu, comp_ring(r) * 2 * 512)?;
                    b.fill(0)?;
                    Some(b)
                } else {
                    None
                };
                Some(Comp { ratio: r, cache: DevBuf::new(gpu, (max_ctx / r + 1) * 512 * 2)?, ring, idx: DevBuf::new(gpu, (max_ctx / r + 1) * g.idx_dim as usize * 2)? })
            } else {
                None
            };
            let mirror = if self.mirror_src == Some(l) {
                let r = g.ratio(l) as usize;
                let gpu = &self.parts[1].ops.gpu;
                Some(Comp { ratio: r, cache: DevBuf::new(gpu, (max_ctx / r + 1) * 512 * 2)?, ring: None, idx: DevBuf::new(gpu, (max_ctx / r + 1) * g.idx_dim as usize * 2)? })
            } else {
                None
            };
            let loops = match &self.looped {
                Some(lp) if (lp.meta.core.0..lp.meta.core.1).contains(&l) => (1..lp.set.passes).map(|_| DevBuf::new(gpu, raw_ring() * 512 * 2)).collect::<Result<Vec<_>>>()?,
                _ => Vec::new(),
            };
            layers.push(Att { raw, comp, mirror, loops });
        }
        let mtp = if self.mtp {
            let gpu = &self.parts.last().unwrap().ops.gpu;
            let rings = (0..g.n_mtp).map(|_| DevBuf::new(gpu, MTP_WIN * 512 * 2)).collect::<Result<Vec<_>>>()?;
            Some(MtpS { rings, mh: DevBuf::f32(gpu, 3 * MTP_KEEP * g.n_embd as usize)?, mh_rows: (0, 0), snap: DevBuf::new(gpu, g.n_mtp as usize * MAX_VERIFY * 1024)?,
                        snap_at: None })
        } else {
            None
        };
        Ok(Session { pos: 0, max_ctx, layers, hist: Vec::new(), gen_from: 0, snapped: None, mtp })
    }

    /// The raw ring's slots of the window before `pos` (at most 136 positions, in up to two runs)
    fn window_runs(pos: usize) -> Vec<(usize, usize)> {
        let r = raw_ring();
        let n = pos.min(128 + MAX_VERIFY);
        if n == 0 {
            return Vec::new();
        }
        let first = (pos - n) % r;
        let row = 512 * 2;
        if first + n <= r {
            vec![(first * row, n * row)]
        } else {
            vec![(first * row, (r - first) * row), (0, (first + n - r) * row)]
        }
    }

    /// The conversation's state at `sess.pos` in host memory: per layer the window's raw keys, at a source its
    /// compressed keys so far, its ring and its index keys; the towers' rings; the tokens
    pub fn save(&self, sess: &Session) -> Result<Checkpoint> {
        let n = sess.pos;
        let idx_d = self.m.g.idx_dim as usize;
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        let mut take = |b: &DevBuf, at: usize, len: usize| -> Result<()> {
            let mut v = vec![0u8; len];
            if len > 0 {
                b.read(at, &mut v)?;
            }
            bufs.push(v);
            Ok(())
        };
        for a in &sess.layers {
            let runs = Self::window_runs(n);
            for raw in std::iter::once(&a.raw).chain(&a.loops) {
                for k in 0..2 {
                    let (at, len) = runs.get(k).copied().unwrap_or((0, 0));
                    take(raw, at, len)?;
                }
            }
            if let Some(c) = &a.comp {
                take(&c.cache, 0, n / c.ratio * 512 * 2)?;
                take(&c.idx, 0, n / c.ratio * idx_d * 2)?;
                if let Some(r) = &c.ring {
                    take(r, 0, r.len)?;
                }
            }
        }
        if let Some(ms) = &sess.mtp {
            for r in &ms.rings {
                take(r, 0, r.len)?;
            }
        }
        bufs.push(i32s(&sess.hist[..n].iter().map(|t| *t as i32).collect::<Vec<_>>()));
        let bytes = bufs.iter().map(|b| b.len()).sum();
        Ok(Checkpoint { pos: n, bufs, bytes })
    }

    pub fn restore(&self, sess: &mut Session, ck: &Checkpoint) -> Result<()> {
        if ck.pos + 1 > sess.max_ctx {
            return Err(Error(format!("restore: a checkpoint of {} tokens into a session of {}", ck.pos, sess.max_ctx)));
        }
        let mut it = ck.bufs.iter();
        for a in &sess.layers {
            let runs = Self::window_runs(ck.pos);
            for raw in std::iter::once(&a.raw).chain(&a.loops) {
                for k in 0..2 {
                    let v = it.next().ok_or("restore: the checkpoint is short")?;
                    if !v.is_empty() {
                        raw.write(runs.get(k).map_or(0, |r| r.0), v)?;
                    }
                }
            }
            if let Some(c) = &a.comp {
                let (cache, idx) = (it.next().ok_or("restore: the checkpoint is short")?, it.next().ok_or("restore: the checkpoint is short")?);
                for cc in [Some(c), a.mirror.as_ref()].into_iter().flatten() {
                    if !cache.is_empty() {
                        cc.cache.write(0, cache)?;
                    }
                    if !idx.is_empty() {
                        cc.idx.write(0, idx)?;
                    }
                }
                if let Some(r) = &c.ring {
                    let v = it.next().ok_or("restore: the checkpoint is short")?;
                    if !v.is_empty() {
                        r.write(0, v)?;
                    }
                }
            }
        }
        if let Some(ms) = &sess.mtp {
            for r in &ms.rings {
                let v = it.next().ok_or("restore: the checkpoint is short")?;
                if !v.is_empty() {
                    r.write(0, v)?;
                }
            }
        }
        let toks = it.next().ok_or("restore: the checkpoint has no tokens")?;
        sess.hist = toks.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32).collect();
        sess.pos = ck.pos;
        sess.gen_from = ck.pos;
        sess.snapped = None;
        if let Some(ms) = sess.mtp.as_mut() {
            ms.mh_rows = (0, 0);
            ms.snap_at = None;
        }
        Ok(())
    }

    pub fn reset_session(&self, sess: &mut Session) -> Result<()> {
        if let Some(c) = &self.cap {
            // the capture's texts: a reset starts the next one
            c.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        sess.pos = 0;
        sess.gen_from = 0;
        sess.hist.clear();
        sess.snapped = None;
        if let Some(ms) = sess.mtp.as_mut() {
            ms.mh_rows = (0, 0);
            ms.snap_at = None;
        }
        Ok(())
    }

    pub fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        if dst.max_ctx != src.max_ctx || dst.layers.len() != src.layers.len() {
            return Err(Error("copy_session: the sessions differ in shape".into()));
        }
        let idx_d = self.m.g.idx_dim as usize;
        for (d, s) in dst.layers.iter().zip(&src.layers) {
            for (dr, sr) in std::iter::once((&d.raw, &s.raw)).chain(d.loops.iter().zip(&s.loops)) {
                for (at, len) in Self::window_runs(src.pos) {
                    dr.copy_within(at, sr, at, len)?;
                }
            }
            if let (Some(dc), Some(sc)) = (&d.comp, &s.comp) {
                let nb = src.pos / sc.ratio;
                if nb > 0 {
                    dc.cache.copy_within(0, &sc.cache, 0, nb * 512 * 2)?;
                    dc.idx.copy_within(0, &sc.idx, 0, nb * idx_d * 2)?;
                }
                if let (Some(dr), Some(sr)) = (&dc.ring, &sc.ring) {
                    dr.copy_within(0, sr, 0, sr.len)?;
                }
            }
            if let (Some(dm), Some(sm)) = (&d.mirror, &s.mirror) {
                let nb = src.pos / sm.ratio;
                if nb > 0 {
                    dm.cache.copy_within(0, &sm.cache, 0, nb * 512 * 2)?;
                    dm.idx.copy_within(0, &sm.idx, 0, nb * idx_d * 2)?;
                }
            }
        }
        if let (Some(dm), Some(sm)) = (dst.mtp.as_mut(), src.mtp.as_ref()) {
            for (d, s) in dm.rings.iter().zip(&sm.rings) {
                d.copy_within(0, s, 0, s.len)?;
            }
            dm.mh_rows = (0, 0);
            dm.snap_at = None;
        }
        dst.hist = src.hist.clone();
        dst.pos = src.pos;
        dst.gen_from = src.gen_from;
        dst.snapped = None;
        Ok(())
    }

    /// The pass's new rows of kv source l's compressed and indexer keys (and the candidate blocks it kept, when it did)
    /// onto the second GPU: read back here (the host waits for the source anyway, at the next router), queued there
    /// through its pinned ring
    fn mirror_up(&self, l: u64, a: &Att, pos0: usize, t: usize, cand: bool) -> Result<()> {
        let (Some(c), Some(m)) = (&a.comp, &a.mirror) else { return Ok(()) };
        let g = &self.m.g;
        let p1 = &self.parts[1];
        let (j0, j1) = (pos0 / c.ratio, (pos0 + t) / c.ratio);
        let id = g.idx_dim as usize;
        let piece = 1 << 20;
        let mut v = Vec::new();
        for (src, dst, w) in [(&c.cache, &m.cache, 512 * 2), (&c.idx, &m.idx, id * 2)] {
            let (at, len) = (j0 * w, (j1 - j0) * w);
            if len == 0 {
                continue;
            }
            v.resize(len, 0);
            src.read(at, &mut v)?;
            for (k, ch) in v.chunks(piece).enumerate() {
                p1.upload(&dst.view(at + k * piece, ch.len())?, ch)?;
            }
        }
        let mut blocks = Vec::new();
        if cand && g.cand_source == Some(l) {
            blocks.resize(t * g.cand_top as usize * 4, 0);
            self.parts[0].cand.read(0, &mut blocks)?;
        }
        if self.pipelining.load(std::sync::atomic::Ordering::Relaxed) {
            self.cand_q.lock().unwrap().push_back(blocks);
        } else {
            self.cand_in(&blocks)?;
        }
        Ok(())
    }

    /// A pass's candidate blocks into the second GPU's (empty: none kept)
    fn cand_in(&self, blocks: &[u8]) -> Result<()> {
        let p1 = &self.parts[1];
        for (k, ch) in blocks.chunks(1 << 20).enumerate() {
            p1.upload(&p1.cand.view(k * (1 << 20), ch.len())?, ch)?;
        }
        Ok(())
    }

    /// Rows of a [n_vocab, cols] matrix read from the file (the embedding: q4_K; the Markov embedding: BF16), as
    /// float32 on p's GPU
    fn rows_of(&self, p: &Part, r: Role, tokens: &[u32]) -> Result<DevBuf> {
        let t = self.m.tensor(0, r).ok_or_else(|| Error(format!("{r:?} missing")))?;
        let cols = *t.shape.last().unwrap_or(&1);
        let rb = t.ty.bytes(cols).unwrap_or(0) as usize;
        let mut rows = vec![0u8; tokens.len() * rb];
        for (i, &tok) in tokens.iter().enumerate() {
            // an image span's position: the placeholder's row (its own rows are written over it: image_spans)
            let tok = if crate::vision::is_image(tok) { self.vision.as_ref().map_or(tok, |v| v.cfg.image_token) } else { tok };
            if tok as u64 >= self.m.g.n_vocab {
                return Err(Error(format!("token {tok} outside the vocabulary")));
            }
            self.m.file.read_into(t, tok as u64 * rb as u64, &mut rows[i * rb..(i + 1) * rb]).map_err(e)?;
        }
        let raw = DevBuf::new(&p.ops.gpu, rows.len())?;
        p.upload(&raw, &rows)?;
        let x = DevBuf::f32(&p.ops.gpu, tokens.len() * cols as usize)?;
        p.ops.dequant(t.ty.code(), &raw, 0, rows.len(), tokens.len() * cols as usize, &x)?;
        Ok(x)
    }

    /// An image's input rows [lh * lw][n_embd] on part p: the ViT over its patches (vision.py: the patch product, 32
    /// blocks of norm, attention with the 2D rotation, norm, SwiGLU; the last norm), then the aligner (3 x 3 patches a
    /// row, zero-padded, through two products with GELU between). Float32 on the GPU, the weights a layer at a time from
    /// the sidecar (bf16) into the prompt arena; kept with the image once made.
    pub fn image_rows(&self, p: &Part, img: &crate::vision::Img) -> Result<Arc<Vec<f32>>> {
        if let Some(r) = img.rows.lock().unwrap().as_ref() {
            return Ok(r.clone());
        }
        let vis = self.vision.as_ref().ok_or("an image span, and no vision sidecar (NS_DS41_VISION)")?;
        let px = img.patches.lock().unwrap().clone().ok_or("an image without its patches")?;
        let c = &vis.cfg;
        let o = &p.ops;
        let pl = img.plan;
        let (n, dim, nh, ff, pp) = (pl.vh * pl.vw, c.dim, c.heads, c.ff, 3 * c.patch * c.patch);
        let t0 = Instant::now();
        // the big arena: an image's temporaries run to ~0.5 GiB
        p.arena_for(prefill_chunk())?;
        let mk = p.arena.mark();
        let w = |name: &str, len: usize| -> Result<DevBuf> {
            let v = crate::vision::floats(&vis.file, name).map_err(|x| Error(x.0))?;
            if v.len() != len {
                return Err(Error(format!("{name}: {} values, {len} expected", v.len())));
            }
            let b = p.arena.f32(len)?;
            b.write(0, &f32s(&v))?;
            Ok(b)
        };
        let x = p.arena.f32(n * dim)?;
        {
            let xin = p.arena.f32(n * pp)?;
            xin.write(0, &f32s(&px))?;
            let (pw, pb) = (w("v.patch_embd.weight", dim * pp)?, w("v.patch_embd.bias", dim)?);
            o.gemm_at(n, dim, pp, (&xin, 0, pp), (&pw, 0), (&x, 0, dim), false)?;
            o.bias_act(&x, Some(&pb), n, dim, false)?;
        }
        let normed = p.arena.f32(n * dim)?;
        let qkv = p.arena.f32(n * 3 * dim)?;
        let kc = p.arena.f32(n * dim)?;
        let att = p.arena.f32(n * dim)?;
        // attention a block of query rows at a time: 16 heads x rows x n scores in 96 MB at most
        let rb = ((96usize << 20) / (4 * nh * n)).clamp(1, n);
        let s = p.arena.f32(nh * rb * n)?;
        let ob = p.arena.f32(nh * rb * 64)?;
        // the MLP a block of rows at a time
        let mb = 2048.min(n);
        let gu = p.arena.f32(mb * 2 * ff)?;
        let hb = p.arena.f32(mb * ff)?;
        let lm = p.arena.mark();
        let eps = 1e-6f32;
        for l in 0..c.layers {
            p.arena.rewind(lm);
            let pre = format!("v.blk.{l}");
            let (n1, n2) = (w(&format!("{pre}.attn_norm.weight"), dim)?, w(&format!("{pre}.ffn_norm.weight"), dim)?);
            let (wqkv, bqkv) = (w(&format!("{pre}.attn_qkv.weight"), 3 * dim * dim)?, w(&format!("{pre}.attn_qkv.bias"), 3 * dim)?);
            let (wo, bo) = (w(&format!("{pre}.attn_output.weight"), dim * dim)?, w(&format!("{pre}.attn_output.bias"), dim)?);
            let (wgu, wd) = (w(&format!("{pre}.ffn_gate_up.weight"), 2 * ff * dim)?, w(&format!("{pre}.ffn_down.weight"), dim * ff)?);
            o.rms_norm(&x, Some(&n1), &normed, n, dim, eps)?;
            o.gemm_at(n, 3 * dim, dim, (&normed, 0, dim), (&wqkv, 0), (&qkv, 0, 3 * dim), false)?;
            o.bias_act(&qkv, Some(&bqkv), n, 3 * dim, false)?;
            o.vit_rope(&qkv, &kc, n, nh, pl.vw, c.theta)?;
            for r0 in (0..n).step_by(rb) {
                let r = rb.min(n - r0);
                // per head: s = q k^T (q in qkv's rows, k a head's [n][64]), softmax / 8, then s v (v in qkv's rows)
                o.gemm_batch(nh, r, n, 64, (&qkv, r0 * 3 * dim, 3 * dim, 64), (&kc, 0, n * 64), (&s, 0, n, r * n))?;
                o.softmax_rows(&s, nh * r, n, 0.125)?;
                // each head's [r][64] apart (oneMKL takes no interleaved outputs), then into att's rows
                o.gemm_batch_nn(nh, r, 64, n, (&s, 0, n, r * n), (&qkv, 2 * dim, 3 * dim, 64), (&ob, 0, 64, r * 64))?;
                o.permute(&ob, &att.view(r0 * dim * 4, r * dim * 4)?, nh, r, 64)?;
            }
            o.gemm_at(n, dim, dim, (&att, 0, dim), (&wo, 0), (&normed, 0, dim), false)?;
            o.bias_act(&normed, Some(&bo), n, dim, false)?;
            o.add(&x, &normed, n * dim)?;
            o.rms_norm(&x, Some(&n2), &normed, n, dim, eps)?;
            for r0 in (0..n).step_by(mb) {
                let r = mb.min(n - r0);
                o.gemm_at(r, 2 * ff, dim, (&normed, r0 * dim, dim), (&wgu, 0), (&gu, 0, 2 * ff), false)?;
                o.silu_mul(&gu, &hb, r, ff)?;
                o.gemm_at(r, dim, ff, (&hb, 0, ff), (&wd, 0), (&att, r0 * dim, dim), false)?;
            }
            o.add(&x, &att, n * dim)?;
        }
        p.arena.rewind(lm);
        let nf = w("v.output_norm.weight", dim)?;
        o.rms_norm(&x, Some(&nf), &normed, n, dim, eps)?;
        let vout = normed.to_f32()?;
        p.arena.rewind(mk);
        // the aligner: [C, vh, vw] zero-padded to whole 3 x 3 cells, unfolded (a cell's features c-major: c * 9 + 3 ky +
        // kx), a cell a row in reading order
        let r = c.ratio;
        let (lh, lw, kin, d) = (pl.lh, pl.lw, dim * r * r, self.m.g.n_embd as usize);
        let mut un = vec![0f32; lh * lw * kin];
        for bi in 0..lh {
            for bj in 0..lw {
                let row = &mut un[(bi * lw + bj) * kin..(bi * lw + bj + 1) * kin];
                for ky in 0..r {
                    for kx in 0..r {
                        let (y, xx) = (bi * r + ky, bj * r + kx);
                        if y >= pl.vh || xx >= pl.vw {
                            continue;
                        }
                        let src = &vout[(y * pl.vw + xx) * dim..(y * pl.vw + xx + 1) * dim];
                        for (ci, v) in src.iter().enumerate() {
                            row[ci * r * r + ky * r + kx] = *v;
                        }
                    }
                }
            }
        }
        let l = lh * lw;
        let ui = p.arena.f32(l * kin)?;
        ui.write(0, &f32s(&un))?;
        let hid = p.arena.f32(l * d)?;
        let out = p.arena.f32(l * d)?;
        {
            let lm2 = p.arena.mark();
            let (w0, b0) = (w("mm.0.weight", d * kin)?, w("mm.0.bias", d)?);
            o.gemm_at(l, d, kin, (&ui, 0, kin), (&w0, 0), (&hid, 0, d), false)?;
            o.bias_act(&hid, Some(&b0), l, d, true)?;
            p.arena.rewind(lm2);
            let (w1, b1) = (w("mm.1.weight", d * d)?, w("mm.1.bias", d)?);
            o.gemm_at(l, d, d, (&hid, 0, d), (&w1, 0), (&out, 0, d), false)?;
            o.bias_act(&out, Some(&b1), l, d, false)?;
        }
        let rows = Arc::new(out.to_f32()?);
        p.arena.rewind(mk);
        // NS_DS41_VISION_DUMP=PREFIX: the patches, the ViT's output and the rows as raw float32 (a check against the
        // reference's)
        if let Ok(pre) = std::env::var("NS_DS41_VISION_DUMP") {
            for (name, v) in [("patches", &px[..]), ("vit", &vout[..]), ("rows", &rows[..])] {
                std::fs::write(format!("{pre}.{name}.f32"), f32s(v)).map_err(|x| Error(format!("NS_DS41_VISION_DUMP: {x}")))?;
            }
            eprintln!("[the image's patches [{n}][{pp}], ViT output [{n}][{dim}], rows [{l}][{d}] in {pre}.*.f32 (grid {} x {})]", pl.vh, pl.vw);
        }
        eprintln!("[an image of {} x {} patches -> {} x {} rows in {:.2} s]", pl.vh, pl.vw, lh, lw, t0.elapsed().as_secs_f64());
        *img.rows.lock().unwrap() = Some(rows.clone());
        *img.patches.lock().unwrap() = None;
        Ok(rows)
    }

    /// The input rows of an image span's positions among `tokens` written over x0's ([t][d]) rows
    fn image_spans(&self, p: &Part, tokens: &[u32], x0: &DevBuf) -> Result<()> {
        use crate::vision::{Slot, is_image};
        let Some(vis) = self.vision.as_ref() else {
            return if tokens.iter().any(|t| is_image(*t)) { Err(Error("an image span, and no vision sidecar (NS_DS41_VISION)".into())) } else { Ok(()) };
        };
        let d = self.m.g.n_embd as usize;
        let mut buf = Vec::new();
        let mut i = 0;
        while i < tokens.len() {
            if !is_image(tokens[i]) {
                i += 1;
                continue;
            }
            // a run of one image's positions
            let key = crate::vision::key_of(tokens[i]);
            let mut j = i;
            while j < tokens.len() && is_image(tokens[j]) && crate::vision::key_of(tokens[j]) == key {
                j += 1;
            }
            let img = vis.image(tokens[i]).map_err(|x| Error(x.0))?;
            let needs_rows = tokens[i..j].iter().any(|t| matches!(img.plan.slot(crate::vision::pos_of(*t)), Slot::Row(_)));
            let rows = if needs_rows { Some(self.image_rows(p, &img)?) } else { None };
            buf.clear();
            for t in &tokens[i..j] {
                let pos = crate::vision::pos_of(*t);
                if pos >= img.plan.span() {
                    return Err(Error(format!("an image position {pos} past its span of {}", img.plan.span())));
                }
                match img.plan.slot(pos) {
                    Slot::Start => buf.extend_from_slice(&vis.start),
                    Slot::End => buf.extend_from_slice(&vis.end),
                    Slot::Newline => buf.extend_from_slice(&vis.newline),
                    Slot::Row(k) => buf.extend_from_slice(&rows.as_ref().ok_or("image rows")?[k * d..(k + 1) * d]),
                }
            }
            x0.view(i * d * 4, (j - i) * d * 4)?.write(0, &f32s(&buf))?;
            i = j;
        }
        Ok(())
    }

    /// The embedding rows on part `pi` as the 4 streams [t, 4, d], then the first mix [t, 4] (stream 0)
    fn streams(&self, pi: usize, tokens: &[u32], tap: Tap) -> Result<DevBuf> {
        let d = self.m.g.n_embd as usize;
        let t = tokens.len();
        let p = &self.parts[pi];
        let x0 = self.rows_of(p, Role::TokenEmbd, tokens)?;
        if tokens.iter().any(|t| crate::vision::is_image(*t)) {
            p.ops.gpu.sync()?;
            self.image_spans(p, tokens, &x0)?;
        }
        tap("inp_embd", &x0)?;
        let mut pre = vec![0f32; t * 4];
        for ti in 0..t {
            pre[ti * 4] = 1.0;
        }
        if t > MMVQ_COLS {
            let e0 = x0.to_f32()?;
            let mut xs = Vec::with_capacity(t * 4 * d + t * 4);
            for ti in 0..t {
                for _ in 0..4 {
                    xs.extend_from_slice(&e0[ti * d..(ti + 1) * d]);
                }
            }
            xs.extend_from_slice(&pre);
            return DevBuf::from_f32(&p.ops.gpu, &xs);
        }
        // each row 4 times on the GPU (kernel copies: no trip through the host behind the expert copies)
        let xi = DevBuf::f32(&p.ops.gpu, t * 4 * d + t * 4)?;
        for ti in 0..t {
            for s in 0..4 {
                p.ops.kcopy(&xi, (ti * 4 + s) * d * 4, &x0, ti * d * 4, d * 4)?;
            }
        }
        p.upload(&xi.view(t * 4 * d * 4, t * 16)?, &f32s(&pre))?;
        Ok(xi)
    }

    /// The carried state [t, 4, d] streams + [t, 4] mix onto part pi (through host memory)
    fn to_part(&self, pi: usize, x: &DevBuf, staging: &mut Vec<u8>) -> Result<DevBuf> {
        let p = &self.parts[pi];
        let next = DevBuf::new(&p.ops.gpu, x.len)?;
        if pi > 0 && x.len.is_multiple_of(4) {
            let src = &self.parts[pi - 1];
            if let Some((tk, spans)) = src.read_start(&[(x, x.len / 4)])? {
                let v = src.read_finish(tk, &spans)?.into_iter().next().unwrap_or_default();
                p.upload(&next, &f32s(&v))?;
                return Ok(next);
            }
        }
        staging.resize(staging.len().max(x.len), 0);
        next.copy_from_peer(x, staging)?;
        Ok(next)
    }

    /// Engram layer l on the streams x [t, 4, d] (rows: the layer's raw table rows [t * 24][264])
    fn engram_apply(&self, p: &Part, l: u64, x: &DevBuf, raw: &[u8], tokens: &[u32], tap: Tap) -> Result<()> {
        let g = &self.m.g;
        let t = tokens.len();
        let en = self.engram.as_ref().ok_or("the Engram is not loaded")?;
        let (d, hd, nc) = (g.n_embd as usize, en.hd, en.cols());
        let rb = p.arena.bytes(raw.len().next_multiple_of(4))?;
        let mut padded = raw.to_vec();
        padded.resize(raw.len().next_multiple_of(4), 0);
        // an image position takes nothing from the Engram (model.py: its gate shut): its rows zero, so its key and value
        // are zero and the gate adds nothing
        let per = raw.len() / t.max(1);
        for (i, tok) in tokens.iter().enumerate() {
            if crate::vision::is_image(*tok) {
                padded[i * per..(i + 1) * per].fill(0);
            }
        }
        p.upload(&rb, &padded)?;
        let rows = p.arena.f32(t * nc * hd)?;
        match en.gpu_type() {
            // the llama.cpp form's Q5_K / Q6_K / IQ4_NL rows: one block a row, expanded by the shared kernels
            // the silo's std kernels where they take the type (IQ4_NL: the UD-IQ1_M file's table), else the shared ones
            Some(ty) if engram_shared() => p.ops.dequant(ty.code(), &rb, 0, t * nc * en.rb, t * nc * hd, &rows)?,
            Some(ty) => p.ops.dequant_mat(ty.code(), &rb, 0, t * nc * en.rb, t * nc, hd, &rows, false)?,
            None => p.ops.engram_rows(&rb, &rows, t * nc, hd)?,
        }
        let kv = p.mm(l, Role::EngramWkv, &rows, t)?;
        p.ops.engram_gate(x, &kv, p.vec(l, Role::EngramQ)?, t, d, g.rms_eps as f32)?;
        tap(&format!("hc_engram-{l}"), &x.view(0, t * 4 * d * 4)?)?;
        Ok(())
    }

    /// The compressor of kv source l over this pass's x [t, d] (normed): the groups it completes - pooled at ratio 2,
    /// projected at 1 - normed; their index keys (wk, k_norm, rotated, fp4) and compressed keys (rotated, fp4 E4M3) into
    /// the caches
    #[allow(clippy::too_many_arguments)]
    fn compress(&self, p: &Part, l: u64, x: &DevBuf, c: &Comp, pos0: usize, t: usize, tap: Tap) -> Result<()> {
        let g = &self.m.g;
        let o = &p.ops;
        let (hd, id, rd, eps) = (g.head_dim as usize, g.idx_dim as usize, g.rope_dim as usize, g.rms_eps as f32);
        let r = c.ratio;
        let (j0, j1) = (pos0 / r, (pos0 + t) / r);
        let nb = j1 - j0;
        let kv = p.mm(l, Role::CompKv, x, t)?;
        let lat = if r == 1 {
            kv
        } else {
            let sc = p.mm(l, Role::CompGate, x, t)?;
            let pooled = p.arena.f32(nb.max(1) * hd)?;
            o.pool(c.ring.as_ref().ok_or("a ratio-2 source without its ring")?, &kv, &sc, &p.zeros, &pooled, pos0, t, hd, r, false, comp_ring(r))?;
            pooled
        };
        if nb == 0 {
            return Ok(());
        }
        o.rms_norm(&lat, Some(p.vec(l, Role::CompNorm)?), &lat, nb, hd, eps)?;
        let rope = self.m.rope(l);
        let ik = p.mm(l, Role::IdxWk, &lat, nb)?;
        o.rms_norm(&ik, Some(p.vec(l, Role::IdxKNorm)?), &ik, nb, id, eps)?;
        o.rope(&ik, nb, 1, id, id, id - rd, rd, j0 * r, r, rope, false)?;
        o.quant_sim(&ik, nb, id, 32, 1)?;
        o.rows_f16(&ik, &c.idx, nb, j0, id)?;
        o.rope(&lat, nb, 1, hd, hd, hd - rd, rd, j0 * r, r, rope, false)?;
        o.quant_sim(&lat, nb, hd, 16, 2)?;
        tap(&format!("comp-{l}"), &lat.view(0, nb * hd * 4)?)?;
        o.rows_f16(&lat, &c.cache, nb, j0, hd)
    }

    /// Index source l's picks for the rows of a pass at pos0 (x their attention input, qr their q LoRA) into p.sel:
    /// false when every row reads all it sees (no more than top_k). The candidate source keeps each row's best blocks
    /// (p.cand) for the index sources after it, which pick inside them.
    #[allow(clippy::too_many_arguments)]
    fn select(&self, p: &Part, l: u64, x: &DevBuf, qr: &DevBuf, c: &Comp, pos0: usize, t: usize, sh: &mut Shared, tap: Tap) -> Result<bool> {
        let g = &self.m.g;
        let o = &p.ops;
        let (id, ih, kp, rd) = (g.idx_dim as usize, g.idx_heads as usize, g.idx_top_k as usize, g.rope_dim as usize);
        let r = c.ratio;
        let n = (pos0 + t) / r;
        let is_cand = g.cand_source == Some(l);
        if is_cand {
            sh.cand = false;
        }
        if n <= kp {
            return Ok(false);
        }
        let (bs, ct) = (g.cand_block as usize, g.cand_top as usize);
        let nb = n.div_ceil(bs);
        let use_cand = !is_cand && sh.cand && g.cand_source.is_some_and(|s| l > s);
        let rope = self.m.rope(l);
        let compact = use_cand && nb > ct && idx_cand() && ih == 32 && id == 128 && bs == 8 && n >= 8;
        let rows = (IDX_S_FLOATS / if compact { ct * bs } else { n }).clamp(1, t);
        for q0 in (0..t).step_by(rows) {
            let qn = rows.min(t - q0);
            let mk = p.arena.mark();
            let iq = p.mm(l, Role::IdxQB, &qr.view(q0 * g.q_lora as usize * 4, qn * g.q_lora as usize * 4)?, qn)?;
            o.rope(&iq, qn, ih, ih * id, id, id - rd, rd, pos0 + q0, 1, rope, false)?;
            o.quant_sim(&iq, qn * ih, id, 32, 1)?;
            // the head weights' positive scale ranks nothing differently: left out
            let w = p.mm(l, Role::IdxProj, &x.view(q0 * g.n_embd as usize * 4, qn * g.n_embd as usize * 4)?, qn)?;
            if compact {
                // only the candidate blocks scored (the masked form scored every key of the context)
                let cv = p.cand.view(q0 * ct * 4, qn * ct * 4)?;
                let sc = p.arena.f32(qn * ct * bs)?;
                o.idx_score_cand(&iq, &w, &c.idx, &cv, ct, &sc, qn, ih, id, n, pos0 + q0, r)?;
                let selc = p.arena.bytes(qn * kp * 4)?;
                o.topk(&sc, &selc, qn, ct * bs, ct * bs, kp)?;
                o.cand_pos(&selc, &cv, &p.sel.view(q0 * kp * 4, qn * kp * 4)?, qn, ct, kp, bs)?;
                p.arena.rewind(mk);
                continue;
            }
            let score = p.arena.f32(qn * n)?;
            self.timed(p, "indexer: scores (every key)", || o.idx_score(&iq, &w, &c.idx, &score, qn, ih, id, n, n, pos0 + q0, r))?;
            if !use_cand && nb > ct && ct >= kp && n >= idx_two_min() && ih == 32 && id == 128 && bs == 8 {
                // two levels: the blocks' maxima, the best ct blocks (the candidate source's candidates too), their keys
                // scored again (the same sums: a block one tile, as in the full scoring), the top-k among those. A key of
                // the top k lies in a block whose maximum is at least the k-th score, and at most k <= ct blocks have
                // one: the same picks
                let bmax = p.arena.f32(qn * nb)?;
                o.block_max(&score, &bmax, qn, n, n, bs, pos0 + q0, r)?;
                let own = if is_cand { None } else { Some(p.arena.bytes(qn * ct * 4)?) };
                let cv = match &own {
                    Some(b) => b.view(0, qn * ct * 4)?,
                    None => p.cand.view(q0 * ct * 4, qn * ct * 4)?,
                };
                o.topk(&bmax, &cv, qn, nb, nb, ct)?;
                if is_cand {
                    sh.cand = true;
                }
                if qn == t {
                    tap(&format!("indexer_score-{l}"), &score)?;
                }
                let sc = p.arena.f32(qn * ct * bs)?;
                o.idx_score_cand(&iq, &w, &c.idx, &cv, ct, &sc, qn, ih, id, n, pos0 + q0, r)?;
                let selc = p.arena.bytes(qn * kp * 4)?;
                o.topk(&sc, &selc, qn, ct * bs, ct * bs, kp)?;
                o.cand_pos(&selc, &cv, &p.sel.view(q0 * kp * 4, qn * kp * 4)?, qn, ct, kp, bs)?;
                p.arena.rewind(mk);
                continue;
            }
            if is_cand && nb > ct {
                let bmax = p.arena.f32(qn * nb)?;
                o.block_max(&score, &bmax, qn, n, n, bs, pos0 + q0, r)?;
                o.topk(&bmax, &p.cand.view(q0 * ct * 4, qn * ct * 4)?, qn, nb, nb, ct)?;
                sh.cand = true;
            } else if use_cand && nb > ct {
                let mark = p.arena.bytes(qn * nb)?;
                o.cand_mask(&score, &p.cand.view(q0 * ct * 4, qn * ct * 4)?, &mark, qn, n, n, ct, bs)?;
            }
            if qn == t {
                tap(&format!("indexer_score-{l}"), &score)?;
            }
            self.timed(p, "indexer: top-k (every key)", || o.topk(&score, &p.sel.view(q0 * kp * 4, qn * kp * 4)?, qn, n, n, kp))?;
            p.arena.rewind(mk);
        }
        Ok(true)
    }

    /// The attention half of layer l on x [t, d] (normed) at pos0: the window's keys into the ring, a source's
    /// compressor, an index source's picks, then per block of query rows the attention and the grouped output
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, p: &Part, l: u64, x: &DevBuf, layers: &[Att], pos0: usize, t: usize, sh: &mut Shared, lpass: LoopPass, tap: Tap) -> Result<DevBuf> {
        let g = &self.m.g;
        let o = &p.ops;
        let eps = g.rms_eps as f32;
        let (nh, hd, rd, ql) = (g.n_head as usize, g.head_dim as usize, g.rope_dim as usize, g.q_lora as usize);
        let (ng, ol) = (g.o_groups as usize, g.o_lora as usize);
        let gw = nh * hd / ng;
        let rope = self.m.rope(l);
        let st = &layers[l as usize];
        let d = g.n_embd as usize;
        let (pass, lp) = lpass;
        // a looped core layer's extra pass: its own window of raw keys, its LoRAs
        let raw = if pass == 0 { &st.raw } else { st.loops.get(pass - 1).ok_or("a loop pass without its raw ring")? };
        let lora = |site| lp.and_then(|lp| lp.lora(l, pass, site));
        let (qr, kv) = self.timed(p, "attention: q_a + kv", || p.mm2((l, Role::QA), (l, Role::Kv), x, t))?;
        crate::breakdown::sub(o, t, crate::breakdown::Lab::AQaKv);
        if let Some(lr) = lora(crate::looped::Site::QA) {
            self.lora_add(p, lr, (x, 0, d), (&qr, 0, ql), t)?;
        }
        if let Some(lr) = lora(crate::looped::Site::Kv) {
            self.lora_add(p, lr, (x, 0, d), (&kv, 0, hd), t)?;
        }
        let rr = raw_ring();
        let qb = p.mat(l, Role::QB)?;
        // decode rows: q_a's norm, its Q8_1 quantization for q_b and kv's post in one launch (q_b then reads that)
        let q8b = if kv_fused() && t <= MMVQ_COLS && (p.q80_fusable(&[qb], t) || p.q6k_fusable(&[qb], t)) && qb.cols == ql && ql.is_multiple_of(256) && qb.rows == nh * hd {
            Some(p.arena.bytes(o.q8_1_bytes(ql, t))?)
        } else {
            None
        };
        if let Some(q8b) = &q8b {
            o.qkv_post(&kv, p.vec(l, Role::KvNorm)?, t, hd, eps, rd, pos0, rope, raw, rr, &qr, p.vec(l, Role::QANorm)?, ql, q8b)?;
            tap(&format!("kv-{l}"), &kv)?;
        } else if kv_fused() {
            o.rms_norm(&qr, Some(p.vec(l, Role::QANorm)?), &qr, t, ql, eps)?;
            o.kv_post(&kv, p.vec(l, Role::KvNorm)?, t, hd, eps, rd, pos0, rope, raw, rr)?;
            tap(&format!("kv-{l}"), &kv)?;
        } else {
            o.rms_norm(&qr, Some(p.vec(l, Role::QANorm)?), &qr, t, ql, eps)?;
            o.rms_norm(&kv, Some(p.vec(l, Role::KvNorm)?), &kv, t, hd, eps)?;
            o.rope(&kv, t, 1, hd, hd, hd - rd, rd, pos0, 1, rope, false)?;
            o.quant_sim(&kv, t, hd, 32, 0)?;
            tap(&format!("kv-{l}"), &kv)?;
            o.ring_put(&kv, raw, t, pos0, rr, hd)?;
        }
        crate::breakdown::sub(o, t, crate::breakdown::Lab::APost);
        // the compressed keys this layer reads: its source's
        let src = g.kv_source(l);
        if let Some(c) = &st.comp {
            self.timed(p, "attention: compressor", || self.compress(p, l, x, c, pos0, t, &mut *tap))?;
            crate::breakdown::sub(o, t, crate::breakdown::Lab::AComp);
        }
        let comp = src.and_then(|s| {
            let a = &layers[s as usize];
            if self.owner[s as usize] != self.owner[l as usize] { a.mirror.as_ref() } else { a.comp.as_ref() }
        });
        if g.index_sources.contains(&l) {
            let c = comp.ok_or("an index source without its kv source's keys")?;
            let name = if g.cand_source == Some(l) { "attention: indexer (candidate source)" } else { "attention: indexer" };
            sh.sel = self.timed(p, name, || self.select(p, l, x, &qr, c, pos0, t, sh, &mut *tap))?;
            crate::breakdown::sub(o, t, crate::breakdown::Lab::AIndex);
        }
        let kp = g.idx_top_k as usize;
        let rb = if t <= MMVQ_COLS { t } else { 1024.min(t) };
        let oa = p.arena.f32(t * ng * ol)?;
        let q = p.arena.f32(rb * nh * hd)?;
        let att = p.arena.f32(rb * nh * hd)?;
        let og = p.arena.f32(rb * ng * ol)?;
        let sinks = p.vec(l, Role::Sinks)?;
        let scale = 1.0 / (hd as f32).sqrt();
        // NS_DS41_FUSE2 bit 1: decode's attention launch also writes att's row as Q8_1 for o_a's quantization-free product
        let att_q8 = if fuse2(1) && t == 1 && rb == 1 && kv_fused() && att_fuse() && hd == 512 && nh % 8 == 0 && self.oa_q80(p, l, 1)? {
            Some(p.arena.bytes(o.q8_1_bytes(ng * gw, 1))?)
        } else {
            None
        };
        for r0 in (0..t).step_by(rb) {
            let tr = rb.min(t - r0);
            match &q8b {
                // matmul's Q8_0 path on the quantization made with the norm (tr = t: one block of rows)
                Some(q8b) => self.timed(p, "attention: q_b", || o.mmvq(qb.ty.code(), (&qb.buf, 0), qb.buf.len, q8b, (&q, 0), ql, qb.rows, tr))?,
                None => self.timed(p, "attention: q_b", || p.matmul(qb, tr, (&qr, r0 * ql, ql), (&q, 0, nh * hd), false))?,
            }
            crate::breakdown::sub(o, t, crate::breakdown::Lab::AQb);
            if let Some(lr) = lora(crate::looped::Site::QB) {
                self.lora_add(p, lr, (&qr, r0 * ql, ql), (&q, 0, nh * hd), tr)?;
            }
            let compv = comp.map(|c| (&c.cache, c.ratio, c.cache.len / (512 * 2)));
            let sel = if comp.is_some() && sh.sel { Some((p.sel.view(r0 * kp * 4, tr * kp * 4)?, kp)) } else { None };
            if tr <= MMVQ_COLS && kv_fused() && att_fuse() && hd == 512 && nh % 8 == 0 {
                // decode: q's rotation, the attention and its output's rotation back + simulation in three launches
                self.timed(p, "attention: attend", || {
                    o.attend_dec(&q, raw, rr, compv, sel.as_ref().map(|(s, k)| (s, *k)), sinks, &att, tr, nh, pos0 + r0, g.window as usize, scale, rd, rope, att_q8.as_ref())
                })?;
                crate::breakdown::sub(o, t, crate::breakdown::Lab::AAttend);
                if r0 == 0 && tr == t {
                    tap(&format!("q-{l}"), &q)?;
                }
                self.timed(p, "attention: o_a", || self.out_a(p, l, &att, &q, &og, &oa, r0, tr, att_q8.as_ref()))?;
                crate::breakdown::sub(o, t, crate::breakdown::Lab::AOa);
                if let Some(lr) = lora(crate::looped::Site::OA) {
                    self.lora_add(p, lr, (&att, 0, nh * hd), (&oa, r0 * ng * ol, ng * ol), tr)?;
                }
                continue;
            }
            o.rope(&q, tr, nh, nh * hd, hd, hd - rd, rd, pos0 + r0, 1, rope, false)?;
            if r0 == 0 && tr == t {
                tap(&format!("q-{l}"), &q)?;
            }
            self.timed(p, "attention: attend", || {
                o.attend(&q, raw, rr, compv, sel.as_ref().map(|(s, k)| (s, *k)), sinks, &att, tr, nh, pos0 + r0, g.window as usize, scale)
            })?;
            if kv_fused() {
                o.att_post(&att, tr, nh, hd, rd, pos0 + r0, rope)?;
            } else {
                o.rope(&att, tr, nh, nh * hd, hd, hd - rd, rd, pos0 + r0, 1, rope, true)?;
                if r0 == 0 && tr == t {
                    tap(&format!("attn_derope-{l}"), &att)?;
                }
                o.quant_sim(&att, tr * nh, hd, 32, 0)?;
            }
            self.timed(p, "attention: o_a", || self.out_a(p, l, &att, &q, &og, &oa, r0, tr, None))?;
            if let Some(lr) = lora(crate::looped::Site::OA) {
                // each group's LoRA on its heads' de-rotated output (the plugin's grouped_wo_a_lora_add)
                self.lora_add(p, lr, (&att, 0, nh * hd), (&oa, r0 * ng * ol, ng * ol), tr)?;
            }
        }
        let out = self.timed(p, "attention: o_b", || p.mm(l, Role::OutB, &oa, t))?;
        crate::breakdown::sub(o, t, crate::breakdown::Lab::AOb);
        if let Some(lr) = lora(crate::looped::Site::OB) {
            self.lora_add(p, lr, (&oa, 0, ng * ol), (&out, 0, g.n_embd as usize), t)?;
        }
        let _ = gw;
        tap(&format!("attn_out-{l}"), &out)?;
        Ok(out)
    }

    /// y += a LoRA's product of x (both (buffer, first float, row stride in floats), t rows; a grouped LoRA's group g reads
    /// x's columns from g inp and adds to y's from g out)
    fn lora_add(&self, p: &Part, lr: &crate::looped::Lora, x: (&DevBuf, usize, usize), y: (&DevBuf, usize, usize), t: usize) -> Result<()> {
        let o = &p.ops;
        for gi in 0..lr.groups {
            let mk = p.arena.mark();
            let mid = p.arena.f32(t * lr.r)?;
            let at = lr.at.view(gi * lr.r * lr.inp * 4, lr.r * lr.inp * 4)?;
            let b = lr.b.view(gi * lr.r * lr.out * 4, lr.r * lr.out * 4)?;
            o.lr_down((x.0, x.1 + gi * lr.inp, x.2), &at, &mid, t, lr.inp, lr.r)?;
            o.lr_up(&mid, &b, (y.0, y.1 + gi * lr.out, y.2), t, lr.r, lr.out, lr.scale, true)?;
            p.arena.rewind(mk);
        }
        Ok(())
    }

    /// The Looped adapter's workspace entry of extra pass `pass`: out's streams = entry(anchor, s) per (token, stream) row, its
    /// mix the anchor's (the plugin's run_looped_layers: every pass enters with the anchor's pre_mix)
    #[allow(clippy::too_many_arguments)]
    fn loop_entry(&self, p: &Part, lp: &crate::looped::Looped, anchor: &DevBuf, s: &DevBuf, out: &DevBuf, t: usize, pass: usize) -> Result<()> {
        let o = &p.ops;
        let d = self.m.g.n_embd as usize;
        let hc = lp.meta.hc;
        let rows = t * hc;
        let e = &lp.entries[crate::looped::entry_slot(pass, lp.meta.passes) - 1];
        if e.zero {
            o.kcopy(out, 0, anchor, 0, rows * d * 4)?;
        } else {
            // in blocks of rows (a long prompt chunk's pair and delta are 3 d floats a row)
            let rb = 4096usize;
            for r0 in (0..rows).step_by(rb) {
                let n = rb.min(rows - r0);
                let mk = p.arena.mark();
                let pair = p.arena.f32(n * 2 * d)?;
                let fac = p.arena.f32(2 * n)?;
                let mid = p.arena.f32(n * e.r)?;
                let delta = p.arena.f32(n * d)?;
                let (av, sv, ov) = (anchor.view(r0 * d * 4, n * d * 4)?, s.view(r0 * d * 4, n * d * 4)?, out.view(r0 * d * 4, n * d * 4)?);
                o.loop_pair(&av, &sv, &pair, &fac, n, d)?;
                o.lr_down((&pair, 0, 2 * d), &e.at, &mid, n, 2 * d, e.r)?;
                o.lr_up(&mid, &e.b, (&delta, 0, d), n, e.r, d, 1.0, false)?;
                o.loop_combine(&av, &pair, &fac, &delta, &e.tgs, &e.gm, &ov, n, d, hc, lp.meta.delta_rms_match)?;
                p.arena.rewind(mk);
            }
        }
        o.kcopy(out, rows * d * 4, anchor, rows * d * 4, rows * 4)?;
        Ok(())
    }

    /// The grouped o_a: att [tr][groups][gw] -> oa rows from r0 ([t][groups][o_lora]); `perm` / `og` scratch
    #[allow(clippy::too_many_arguments)]
    /// Whether `out_a` of one decode row takes its one-quantization-and-one-launch Q8_0 form (the std and the q_4K forms go first)
    fn oa_q80(&self, p: &Part, l: u64, tr: usize) -> Result<bool> {
        let g = &self.m.g;
        let (ng, ol, gw) = (g.o_groups as usize, g.o_lora as usize, (g.n_head * g.head_dim / g.o_groups) as usize);
        let Some(gm) = p.groups.get(&l) else { return Ok(false) };
        if tr != 1 {
            return Ok(false);
        }
        let w = p.mat(l, Role::OutA)?;
        if std_oa() && p.ops.std_supported(w.ty.code(), gw) {
            return Ok(false);
        }
        if tr < dense_f16_min() && q4k_own() && w.ty == GType::Q4K {
            return Ok(false);
        }
        Ok(p.q80_fusable(&gm.iter().collect::<Vec<_>>(), 1) && gm.len() == ng && gm.iter().all(|w| w.cols == gw && w.rows == ol))
    }

    /// `att_q8`: att's row already quantized to Q8_1 (the attention launch made them; NS_DS41_FUSE2)
    #[allow(clippy::too_many_arguments)]
    fn out_a(&self, p: &Part, l: u64, att: &DevBuf, perm: &DevBuf, og: &DevBuf, oa: &DevBuf, r0: usize, tr: usize, att_q8: Option<&DevBuf>) -> Result<()> {
        let g = &self.m.g;
        let o = &p.ops;
        let (ng, ol, gw) = (g.o_groups as usize, g.o_lora as usize, (g.n_head * g.head_dim / g.o_groups) as usize);
        match p.groups.get(&l) {
            // one decode row, a Q8_0 / Q6_K o_a: all the groups in one launch of the std kernel (each group an entry: its rows'
            // pointer, input vector g of att's row, output slice g of oa's) - eight launches and two permutes before
            Some(_) if tr == 1 && std_oa() && o.std_supported(p.mat(l, Role::OutA)?.ty.code(), gw) => {
                let w = p.mat(l, Role::OutA)?;
                let tab = {
                    let mut m = p.oa_tab.lock().unwrap();
                    match m.get(&l) {
                        Some(t) => t.clone(),
                        None => {
                            let rb = w.ty.bytes(w.cols as u64).ok_or("o_a: a row of whole blocks")? as usize;
                            let mut tb: Vec<u8> = (0..ng).flat_map(|gi| (w.buf.ptr() as u64 + (gi * ol * rb) as u64).to_le_bytes()).collect();
                            for gi in 0..ng as i32 {
                                for v in [1i32, gi, gi, 0, 0, 0, 0, 0, 0, 0] {
                                    tb.extend(v.to_le_bytes());
                                }
                            }
                            let t = DevBuf::new(&o.gpu, tb.len())?;
                            t.write(0, &tb)?;
                            let t = Arc::new(t);
                            m.insert(l, t.clone());
                            t
                        }
                    }
                };
                o.std_mmv(w.ty.code(), &tab, ng, att, (oa, r0 * ng * ol), ng, ol, gw, 1)
            }
            Some(_) if tr < dense_f16_min() && q4k_own() && p.mat(l, Role::OutA)?.ty == GType::Q4K => {
                // every group in one launch: rows [g o_lora, ..) read their heads [g gw, ..) of att's row; 8 rows of att
                // a launch
                let w = p.mat(l, Role::OutA)?;
                let mut a = 0;
                while a < tr {
                    let n = MMVQ_COLS.min(tr - a);
                    o.q4k_mv(&w.buf, w.rows, w.cols, (att, a * ng * gw, ng * gw), Some((ol, gw)), (oa, (r0 + a) * ng * ol, ng * ol), n)?;
                    a += n;
                }
                Ok(())
            }
            Some(gm) if tr == 1 && p.q80_fusable(&gm.iter().collect::<Vec<_>>(), 1) && gm.len() == ng && gm.iter().all(|w| w.cols == gw && w.rows == ol) => {
                // one decode row: its groups are consecutive slices of att's row (the permutes move nothing), so one
                // quantization of the row and the eight products in one launch, written where the permute put them
                let blk = gw / 32 * 36;
                let q8 = match att_q8 {
                    Some(b) => b,
                    None => {
                        o.quantize_q8_1((att, 0), &p.q8, ng * gw, 1)?;
                        &p.q8
                    }
                };
                let ws: Vec<&DevBuf> = gm.iter().map(|w| &w.buf).collect();
                let xs: Vec<(&DevBuf, usize)> = (0..ng).map(|gi| (q8, gi * blk)).collect();
                let ys: Vec<(&DevBuf, usize)> = (0..ng).map(|gi| (oa, r0 * ng * ol + gi * ol)).collect();
                o.q80_multi(&ws, &xs, &ys, &vec![ol; ng], gw, 1)
            }
            Some(gm) if tr == 1 && p.q6k_fusable(&gm.iter().collect::<Vec<_>>(), 1) && gm.len() == ng && gm.iter().all(|w| w.cols == gw && w.rows == ol) => {
                // the same for Q6_K groups (the B65's layers 27+): one quantization of the row, one launch
                let blk = gw / 32 * 36;
                o.quantize_q8_1((att, 0), &p.q8, ng * gw, 1)?;
                let ws: Vec<&DevBuf> = gm.iter().map(|w| &w.buf).collect();
                let xs: Vec<(&DevBuf, usize)> = (0..ng).map(|gi| (&p.q8, gi * blk)).collect();
                let ys: Vec<(&DevBuf, usize)> = (0..ng).map(|gi| (oa, r0 * ng * ol + gi * ol)).collect();
                o.q6k_multi(&ws, &xs, &ys, &vec![ol; ng], gw, 1)
            }
            Some(gm) => {
                let perm = perm.view(0, tr * ng * gw * 4)?;
                o.permute(att, &perm, tr, ng, gw)?;
                for (gi, w) in gm.iter().enumerate() {
                    p.matmul(w, tr, (&perm, gi * tr * gw, gw), (og, gi * tr * ol, ol), false)?;
                }
                o.permute(og, &oa.view(r0 * ng * ol * 4, tr * ng * ol * 4)?, ng, tr, ol)
            }
            None if tr <= MMVQ_COLS => {
                // fp8 o_a (the towers'), every group in one launch as the q4_K one
                let w = p.mat(l, Role::OutA)?;
                o.fp8_mmv(&w.buf, w.rows, w.cols, (att, 0, ng * gw), Some((ol, gw)), (oa, r0 * ng * ol, ng * ol), tr)
            }
            None => {
                // fp8 o_a (the towers'): each group's rows [g * o_lora, ..) expanded (whole 32-row tiles) against its heads
                let w = p.mat(l, Role::OutA)?;
                let w16 = p.arena.bytes(ol * gw * 2)?;
                let x16 = p.arena.bytes(tr * gw * 2)?;
                let perm = perm.view(0, tr * ng * gw * 4)?;
                o.permute(att, &perm, tr, ng, gw)?;
                for gi in 0..ng {
                    o.fp8_dequant(&w.buf, 0, w.rows, w.cols, gi * ol, ol, &w16, true)?;
                    o.to_f16(&perm.view(gi * tr * gw * 4, tr * gw * 4)?, &x16, tr * gw)?;
                    o.gemm_f16(tr, ol, gw, (&x16, 0, gw), (&w16, 0), (og, gi * tr * ol, ol), false)?;
                }
                o.permute(og, &oa.view(r0 * ng * ol * 4, tr * ng * ol * 4)?, ng, tr, ol)
            }
        }
    }

    /// The mixes of a half of block l on the streams x: post, comb and this half's pre (for the half after); the
    /// half's input collapsed by `pre_in` (the half before's), normed into `normed`
    #[allow(clippy::too_many_arguments)]
    fn hc_half(&self, p: &Part, l: u64, fn_: Role, base: Role, scale: Role, norm: Role, x: &DevBuf, pre_in: &DevBuf, ws: &[DevBuf; 6], t: usize,
               post_in: Option<(&DevBuf, &DevBuf)>) -> Result<()> {
        let g = &self.m.g;
        let o = &p.ops;
        let (d, eps) = (g.n_embd as usize, g.rms_eps as f32);
        let [h, normed, post, comb, pre_out, mixes] = ws;
        let w = p.mat(l, fn_)?;
        if !w.f32() || w.rows != 24 {
            return Err(Error(format!("block {l}: the mHC mixes are float32 [24, 4 d]")));
        }
        if let (Some((y, xin)), true) = (post_in, t <= MMVQ_COLS && hc_fused() && fused() && fuse()) {
            // the half before's residual update x = post y + comb xin made in the mixes' first launch (with post / comb
            // read there before this half writes them)
            return o.hc_post_pre_in(y, xin, post, comb, x, pre_in, &w.buf, p.vec(l, scale)?, p.vec(l, base)?, p.vec(l, norm)?, h, post, comb, pre_out, normed,
                                    &p.arena.f32(t * 32 * 25)?, t, d, eps, g.hc_eps as f32, g.hc_iters as u32);
        }
        if let Some((y, xin)) = post_in {
            o.hc_post(y, xin, post, comb, x, t, d)?;
        }
        if t <= MMVQ_COLS && hc_fused() && fused() {
            // decode widths: the mixes, the Sinkhorn, h by the half before's mix and its norm in two launches
            return o.hc_pre_in(x, pre_in, &w.buf, p.vec(l, scale)?, p.vec(l, base)?, p.vec(l, norm)?, h, post, comb, pre_out, normed,
                               &p.arena.f32(t * 32 * 25)?, t, d, eps, g.hc_eps as f32, g.hc_iters as u32);
        }
        if t <= MMVQ_COLS && hc_fused() {
            // decode widths: the mixes and the Sinkhorn in glm5next's two fused launches (its h and norm, by this half's
            // own mix, are replaced below)
            o.hc_pre_fused(x, &w.buf, p.vec(l, scale)?, p.vec(l, base)?, p.vec(l, norm)?, h, post, comb, pre_out, normed, &p.arena.f32(t * 32 * 25)?, t, d,
                           eps, g.hc_eps as f32, g.hc_iters as u32)?;
        } else {
            o.hc_mix(x, &w.buf, mixes, &p.arena.f32(t * 32 * 25)?, t, 4 * d, eps)?;
            o.hc_pre(mixes, p.vec(l, scale)?, p.vec(l, base)?, x, h, post, comb, pre_out, t, d, g.hc_eps as f32, g.hc_iters as u32)?;
        }
        o.hc_collapse(x, pre_in, h, t, d)?;
        o.rms_norm(h, Some(p.vec(l, norm)?), normed, t, d, eps)
    }

    /// One run of layers (`run`: its part, first, end) over the carried state x ([t, 4, d] streams, [t, 4] mix) of the
    /// pass's `tokens` at pos0; the Engram's rows taken at its layers; the target layers' stream means kept for the towers
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn run_layers(&self, layers: &[Att], run: (usize, u64, u64), x: DevBuf, pos0: usize, tokens: &[u32], eng: &[(usize, Vec<u64>, Arc<engram::Fetch>)],
                  mut mh: Option<&mut MtpS>, mut y: Option<&mut Yielder<'_>>, tap: Tap) -> Result<DevBuf> {
        let g = &self.m.g;
        let t = tokens.len();
        let d = g.n_embd as usize;
        let p = &self.parts[run.0];
        let o = &p.ops;
        let gpu = &o.gpu;
        let sz = t * 4 * d + t * 4;
        let mut ring = vec![x, DevBuf::f32(gpu, sz)?, DevBuf::f32(gpu, sz)?];
        let mut ix = 0usize;
        // h, normed, post, comb, pre_out, mixes; and the attention's pre (the FFN's input mix)
        let ws = [DevBuf::f32(gpu, t * d)?, DevBuf::f32(gpu, t * d)?, DevBuf::f32(gpu, t * 4)?, DevBuf::f32(gpu, t * 16)?, DevBuf::f32(gpu, t * 4)?,
                  DevBuf::f32(gpu, t * 24)?];
        let attn_pre = DevBuf::f32(gpu, t * 4)?;
        let mut sh = Shared::default();
        // a part after the candidate source on another GPU: its blocks (copied over) hold when that source kept them
        if let (Some(cs), Some(ms)) = (g.cand_source, self.mirror_src) {
            if cs == ms && run.1 > cs && self.owner[cs as usize] != run.0 {
                let n = (pos0 + t) / g.ratio(cs) as usize;
                sh.cand = n > g.idx_top_k as usize && n.div_ceil(g.cand_block as usize) > g.cand_top as usize;
            }
        }
        let keep = t.min(MTP_KEEP);
        // the Looped adapter: the core layers T times when this run holds them (the load put the core on one GPU)
        let lp = self.looped.as_ref().filter(|lp| run.1 <= lp.meta.core.0 && lp.meta.core.1 <= run.2);
        let steps = match lp {
            Some(lp) => crate::looped::schedule(run.1, run.2, lp.meta.core, lp.set.passes),
            None => (run.1..run.2).map(|l| (l, 0)).collect(),
        };
        // the anchor (the state entering the core) and LoopCD's reference pass output, kept whole (streams and mix)
        let mut anchor: Option<DevBuf> = None;
        let mut cd_ref: Option<DevBuf> = None;
        // NS_DS41_FUSE2 bit 8: the layer's FFN output whose hc_post the next layer's first mHC launch makes (decode, live steps)
        let mut pend: Option<DevBuf> = None;
        let steps: Vec<(u64, usize)> = steps;
        for (si, &(l, pass)) in steps.iter().enumerate() {
            if let Some(lp) = lp.filter(|lp| l == lp.meta.core.0) {
                if pass == 0 {
                    let a = DevBuf::f32(gpu, sz)?;
                    o.kcopy(&a, 0, &ring[ix], 0, sz * 4)?;
                    anchor = Some(a);
                } else {
                    // the workspace entry: anchor and the last pass's output into the next ring buffer, which this pass starts from
                    let j = (ix + 1) % 3;
                    self.timed(p, "loop: entry", || self.loop_entry(p, lp, anchor.as_ref().ok_or("the loop's anchor")?, &ring[ix], &ring[j], t, pass))?;
                    ix = j;
                }
            }
            // bounded admission: a prompt pass stops between two layers once it is due (another session decodes meanwhile)
            if si > 0 && pend.is_none() && lp.is_none() {
                if let Some(y) = y.as_deref_mut() {
                    self.yield_if_due(y)?;
                }
            }
            let lt0 = Instant::now();
            if t == 1 {
                crate::breakdown::stamp(o, crate::breakdown::Lab::LayerGap);
            }
            p.arena.reset();
            let xs = ring[ix].view(0, t * 4 * d * 4)?;
            let pre_in = ring[ix].view(t * 4 * d * 4, t * 16)?;
            let (x1, x2) = (&ring[(ix + 1) % 3], &ring[(ix + 2) % 3]);
            tap(&format!("l_in-{l}"), &xs)?;
            if l > 0 {
                tap(&format!("pre_mix-{l}"), &pre_in)?;
            }
            if let Some(k) = g.engram_layers.iter().position(|e| *e == l) {
                let en = self.engram.as_ref().ok_or("the Engram is not loaded")?;
                let (_, rows, f) = eng.iter().find(|(li, _, _)| *li == k).ok_or("the Engram's rows were not fetched")?;
                let raw = self.timed(p, "engram: waiting for rows", || en.take(k, rows, f))?;
                self.timed(p, "engram", || self.engram_apply(p, l, &xs, &raw, tokens, &mut *tap))?;
            }
            if let (Some(ms), Some(k)) = (mh.as_deref_mut(), g.mtp_targets.iter().position(|x| *x == l)) {
                let mean = p.arena.f32(t * d)?;
                o.hc_mean(&xs, &mean, t, d)?;
                o.kcopy(&ms.mh, (k * MTP_KEEP) * d * 4, &mean, (t - keep) * d * 4, keep * d * 4)?;
            }
            let (normed, post, comb) = (&ws[1], &ws[2], &ws[3]);
            set_phase(1);
            // each half's pre written where it is read next (no copies): the attention half's into attn_pre, the FFN
            // half's into the next streams' tail (it rides with them to the next layer and part)
            let v = |b: &DevBuf| b.view(0, b.len);
            let ws_a = [v(&ws[0])?, v(&ws[1])?, v(&ws[2])?, v(&ws[3])?, v(&attn_pre)?, v(&ws[5])?];
            let ws_f = [v(&ws[0])?, v(&ws[1])?, v(&ws[2])?, v(&ws[3])?, x2.view(t * 4 * d * 4, t * 16)?, v(&ws[5])?];
            // the layer before's closing hc_post, when deferred: made by this launch, unless the arena's scratch would sit on its input
            let post_in = match pend.take() {
                Some(y) => {
                    let base = p.arena.bytes(256)?.ptr() as usize;
                    p.arena.reset();
                    let (ys, ye) = (y.ptr() as usize, y.ptr() as usize + y.len);
                    if ye <= base || ys >= base + 8192 {
                        Some(y)
                    } else {
                        o.hc_post(&y, &ring[(ix + 2) % 3], post, comb, &xs, t, d)?;
                        None
                    }
                }
                None => None,
            };
            self.timed(p, "hc", || {
                self.hc_half(p, l, Role::HcAttnFn, Role::HcAttnBase, Role::HcAttnScale, Role::AttnNorm, &xs, &pre_in, &ws_a, t,
                             post_in.as_ref().map(|y| (y, &ring[(ix + 2) % 3])))
            })?;
            tap(&format!("attn_norm-{l}"), normed)?;
            crate::breakdown::sub(o, t, crate::breakdown::Lab::AHc);
            let att = self.timed(p, "attention", || self.attention(p, l, normed, layers, pos0, t, &mut sh, (pass, self.looped.as_ref()), &mut *tap))?;
            if self.mirror_src == Some(l) {
                self.timed(p, "mirror", || self.mirror_up(l, &layers[l as usize], pos0, t, sh.cand))?;
            }
            // the attention's residual update made with the FFN half's mixes (one launch fewer; hc_half does it apart off
            // the fused path)
            self.timed(p, "hc", || self.hc_half(p, l, Role::HcFfnFn, Role::HcFfnBase, Role::HcFfnScale, Role::FfnNorm, x1, &attn_pre, &ws_f, t, Some((&att, &xs))))?;
            tap(&format!("hc_attn_post-{l}"), &x1.view(0, t * 4 * d * 4)?)?;
            tap(&format!("ffn_norm-{l}"), normed)?;
            let split = (t > MMVQ_COLS && pipe_split()).then(|| -> Result<Instant> {
                gpu.sync()?;
                Ok(Instant::now())
            }).transpose()?;
            set_phase(2);
            if t == 1 {
                crate::breakdown::stamp(o, crate::breakdown::Lab::Attention);
            }
            let ffn = self.moe(p, l, t, normed, tokens, pos0, (pass, self.looped.as_ref()), &mut *tap)?;
            set_phase(3);
            if let Some(t1) = split {
                gpu.sync()?;
                let (a, m) = (t1.duration_since(lt0).as_secs_f64(), t1.elapsed().as_secs_f64());
                eprintln!("[layer {l} ({t} tokens): attention and the rest {:.1} ms, experts {:.1} ms]", a * 1e3, m * 1e3);
            }
            tap(&format!("ffn_out-{l}"), &ffn)?;
            let defer = fuse2(8) && t == 1 && FUSE_LIVE.load(std::sync::atomic::Ordering::Relaxed) && mh.is_none() && lp.is_none() && hc_fused() && fused() && fuse()
                && steps.get(si + 1).is_some_and(|&(nl, np)| np == 0 && nl == l + 1 && !g.engram_layers.contains(&nl) && !g.is_mtp(nl));
            if defer {
                pend = Some(ffn);
            } else {
                o.hc_post(&ffn, x1, post, comb, x2, t, d)?;
                tap(&format!("l_out-{l}"), &x2.view(0, t * 4 * d * 4)?)?;
            }
            set_phase(0);
            ix = (ix + 2) % 3;
            if let Some(lp) = lp.filter(|lp| l + 1 == lp.meta.core.1 && lp.set.omega != 0.0) {
                let last = lp.set.passes - 1;
                // LoopCD's reference: the pass before the last ("prev") or pass 0 ("first"); applied to the last pass's streams
                let keep_ref = match lp.set.cd_ref { crate::looped::CdRef::Prev => pass + 1 == last, crate::looped::CdRef::First => pass == 0 };
                if keep_ref {
                    let r = DevBuf::f32(gpu, t * 4 * d)?;
                    o.kcopy(&r, 0, &ring[ix], 0, t * 4 * d * 4)?;
                    cd_ref = Some(r);
                }
                if pass == last {
                    let r = cd_ref.as_ref().ok_or("LoopCD's reference pass")?;
                    let m = ring[ix].view(0, t * 4 * d * 4)?;
                    self.timed(p, "loop: LoopCD", || o.loop_cd(&m, r, &m, t * 4, d, lp.set.omega))?;
                }
            }
        }
        if t == 1 {
            crate::breakdown::stamp(o, crate::breakdown::Lab::Tail);
        }
        Ok(ring.swap_remove(ix))
    }

    /// The head on the last part for the last `n_out` rows of x: the streams collapsed by the carried mix, the norm,
    /// the output matrix
    fn head(&self, x: &DevBuf, t: usize, n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        Ok(self.head_pick(x, t, n_out, false, tap)?.0)
    }

    /// `head`; with `pick` (one row) the logits stay on the GPU and the row's argmax - the lowest index of a tie - is
    /// read instead (NS_DS41_GPU_ARGMAX: a greedy token nobody reads the logits of)
    fn head_pick(&self, x: &DevBuf, t: usize, n_out: usize, pick: bool, tap: Tap) -> Result<(Vec<Vec<f32>>, Option<u32>)> {
        let g = &self.m.g;
        let (d, eps) = (g.n_embd as usize, g.rms_eps as f32);
        let p = self.parts.last().unwrap();
        let o = &p.ops;
        p.arena.reset();
        let xv = x.view((t - n_out) * 4 * d * 4, n_out * 4 * d * 4)?;
        let pre = x.view((t * 4 * d + (t - n_out) * 4) * 4, n_out * 16)?;
        let h = p.arena.f32(n_out * d)?;
        o.hc_collapse(&xv, &pre, &h, n_out, d)?;
        o.rms_norm(&h, Some(p.vec(0, Role::OutputNorm)?), &h, n_out, d, eps)?;
        tap("result_norm", &h)?;
        let logits = p.mm(0, Role::Output, &h, n_out)?;
        tap("result_output", &logits)?;
        if pick && n_out == 1 {
            let idx = p.arena.f32(4)?;
            o.argmax((&logits, 0), g.n_vocab as usize, &idx, 0)?;
            let id = p.read_f32(&idx, 1)?.first().map_or(0, |v| v.to_bits());
            return Ok((Vec::new(), Some(id)));
        }
        let v = p.read_f32(&logits, n_out * g.n_vocab as usize)?;
        Ok((v.chunks(g.n_vocab as usize).map(|c| c.to_vec()).collect(), None))
    }

    /// The layers in order as runs on one part: (part, first layer, end)
    fn runs(&self) -> Vec<(usize, u64, u64)> {
        let mut v: Vec<(usize, u64, u64)> = Vec::new();
        for (l, &pi) in self.owner.iter().enumerate() {
            match v.last_mut() {
                Some(r) if r.0 == pi => r.2 = l as u64 + 1,
                _ => v.push((pi, l as u64, l as u64 + 1)),
            }
        }
        v
    }

    /// The Engram's rows of the pass's tokens (positions pos0..), on their way: (engram layer, rows, the fetch)
    fn engram_start(&self, hist: &[u32], pos0: usize) -> Vec<(usize, Vec<u64>, Arc<engram::Fetch>)> {
        let Some(en) = &self.engram else { return Vec::new() };
        en.rows(hist, pos0).into_iter().enumerate().map(|(k, rows)| {
            let f = en.fetch(k, &rows);
            (k, rows, f)
        }).collect()
    }

    pub fn feed(&self, sess: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.feed_until(sess, tokens, &|_| false, tap)?.1)
    }

    pub fn feed_until(&self, sess: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        let chunks = chunked(tokens, prefill_chunk());
        let runs = self.runs();
        let out = if chunks.len() >= 2 && runs.len() == 2 && pipeline() {
            self.feed_pipelined(sess, &chunks, (runs[0], runs[1]), stop, tap)?
        } else {
            let (mut fed, mut logits) = (0, Vec::new());
            for (i, c) in chunks.iter().enumerate() {
                if i > 0 && stop(fed) {
                    break;
                }
                logits = self.forward(sess, c, &mut *tap)?;
                fed += c.len();
            }
            (fed, logits)
        };
        // what is generated after a prompt is DRY's history
        sess.gen_from = sess.pos;
        Ok(out)
    }

    /// `logits` as the sampler sees them: DRY's penalties (NS_DS41_DRY) against this turn's generated tokens `hist`
    fn shaped<'a>(&self, logits: &'a [f32], hist: &[u32]) -> std::borrow::Cow<'a, [f32]> {
        match &self.dry {
            None => std::borrow::Cow::Borrowed(logits),
            Some((d, br)) => {
                let mut l = logits.to_vec();
                crate::dry::penalize(&mut l, hist, br, d);
                std::borrow::Cow::Owned(l)
            }
        }
    }

    /// `feed` on two GPUs with the chunks in a pipeline: a thread runs the first GPU's layers a chunk ahead while this
    /// one runs the second's, the head and the towers' push. Each GPU keeps the chunks' order: the same result.
    fn feed_pipelined(&self, sess: &mut Session, chunks: &[&[u32]], runs: ((usize, u64, u64), (usize, u64, u64)), stop: &(dyn Fn(usize) -> bool + Sync),
                      tap: Tap) -> Result<(usize, Vec<f32>)> {
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        if sess.pos + total > sess.max_ctx {
            return Err(Error(format!("the context is {} tokens; {} more do not fit", sess.max_ctx, total)));
        }
        let rows = chunks.iter().map(|c| c.len()).max().unwrap_or(0);
        for p in &self.parts {
            p.arena_for(rows)?;
        }
        let start = sess.pos;
        sess.hist.truncate(start);
        for c in chunks {
            sess.hist.extend_from_slice(c);
        }
        let Session { layers, hist, mtp, .. } = sess;
        let layers: &[Att] = layers;
        let hist: &[u32] = hist;
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Vec<u8>>>(1);
        self.pipelining.store(true, std::sync::atomic::Ordering::Relaxed);
        self.cand_q.lock().unwrap().clear();
        let done = std::thread::scope(|sc| -> Result<(usize, Vec<f32>)> {
            let ahead = sc.spawn(move || {
                let mut none = |_: &str, _: &DevBuf| Ok(());
                let mut at = start;
                // each chunk's Engram rows asked for a chunk ahead (the reads of a chunk's rows outlast its first layer)
                let mut next = chunks.first().map(|c| self.engram_start(&hist[..at + c.len()], at));
                for (i, c) in chunks.iter().enumerate() {
                    if i > 0 && stop(chunks[..i].iter().map(|c| c.len()).sum()) {
                        return;
                    }
                    let t0 = Instant::now();
                    let p0 = &self.parts[runs.0.0];
                    *p0.wrap.lock().unwrap() = (i + 1 < chunks.len()).then_some(runs.0.1);
                    if c.len() >= prompt_prefetch_min() {
                        let _ = p0.read_first(runs.0.1, self.m.g.n_expert as usize);
                    }
                    let eng = next.take().unwrap_or_default();
                    if let Some(n) = chunks.get(i + 1) {
                        next = Some(self.engram_start(&hist[..at + c.len() + n.len()], at + c.len()));
                    }
                    let r = self.streams(runs.0.0, c, &mut none).and_then(|x| self.run_layers(layers, runs.0, x, at, c, &eng, None, None, &mut none)).and_then(|x| {
                        let mut v = vec![0u8; x.len];
                        x.read(0, &mut v)?;
                        Ok(v)
                    });
                    if pipe_log() {
                        eprintln!("[pipeline: chunk {i} ({} tokens) on the first GPU in {:.3} s]", c.len(), t0.elapsed().as_secs_f64());
                    }
                    let failed = r.is_err();
                    if tx.send(r).is_err() || failed {
                        return;
                    }
                    at += c.len();
                }
            });
            let mut out = Ok(Vec::new());
            let mut at = start;
            let p1 = &self.parts[runs.1.0];
            for (i, c) in chunks.iter().enumerate() {
                let tw = Instant::now();
                *p1.wrap.lock().unwrap() = (i + 1 < chunks.len()).then_some(runs.1.1);
                if c.len() >= prompt_prefetch_min() {
                    let _ = p1.read_first(runs.1.1, self.m.g.n_expert as usize);
                }
                let Ok(v) = rx.recv() else { break };
                let waited = tw.elapsed().as_secs_f64();
                let step = (|| -> Result<Vec<f32>> {
                    let v = v?;
                    if self.mirror_src.is_some() {
                        let blocks = self.cand_q.lock().unwrap().pop_front().unwrap_or_default();
                        self.cand_in(&blocks)?;
                    }
                    let x = DevBuf::new(&p1.ops.gpu, v.len())?;
                    x.write(0, &v)?;
                    // the Engram's rows for the layers this part holds (production's order puts one here: without them a
                    // prompt of more than a chunk failed, "the Engram's rows were not fetched")
                    let eng = if self.m.g.engram_layers.iter().any(|l| p1.layers.contains(l)) {
                        self.engram_start(&hist[..at + c.len()], at)
                    } else {
                        Vec::new()
                    };
                    let x = self.run_layers(layers, runs.1, x, at, c, &eng, mtp.as_mut(), None, &mut *tap)?;
                    let l = self.head(&x, c.len(), 1, &mut *tap)?.pop().unwrap_or_default();
                    if let Some(ms) = mtp.as_mut() {
                        self.mtp_push(ms, at, c.len(), false)?;
                    }
                    Ok(l)
                })();
                if pipe_log() {
                    eprintln!("[pipeline: chunk at {at} on the second GPU in {:.3} s after waiting {waited:.3} s]", tw.elapsed().as_secs_f64() - waited);
                }
                match step {
                    Ok(l) => out = Ok(l),
                    Err(e) => {
                        out = Err(e);
                        break;
                    }
                }
                at += c.len();
            }
            drop(rx);
            ahead.join().map_err(|_| Error("the pipeline's first stage panicked".into()))?;
            out.map(|l| (at - start, l))
        });
        self.pipelining.store(false, std::sync::atomic::Ordering::Relaxed);
        for p in &self.parts {
            *p.wrap.lock().unwrap() = None;
        }
        let done = done?;
        sess.pos += done.0;
        sess.hist.truncate(sess.pos);
        sess.snapped = None;
        Ok(done)
    }

    pub fn forward(&self, sess: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.forward_rows(sess, tokens, 1, tap)?.pop().unwrap_or_default())
    }

    /// One pass of at most a chunk: the logits of the last `n_out` tokens (1..=8). The towers' rings take the pass's
    /// rows (a verify pass's overwritten slots kept for `rollback`).
    pub fn forward_rows(&self, sess: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        Ok(self.forward_pass(sess, tokens, n_out, false, tap)?.0)
    }

    /// `forward_rows`; with `pick` (one token, one row) the token's argmax instead of its logits
    fn forward_pass(&self, sess: &mut Session, tokens: &[u32], n_out: usize, pick: bool, tap: Tap) -> Result<(Vec<Vec<f32>>, Option<u32>)> {
        self.forward_pass_y(sess, tokens, n_out, pick, None, tap)
    }

    /// `forward_pass`, stopping between layers when `y` says it is due (bounded admission: the same kernels, the same sums)
    fn forward_pass_y(&self, sess: &mut Session, tokens: &[u32], n_out: usize, pick: bool, mut y: Option<&mut Yielder<'_>>, tap: Tap)
                      -> Result<(Vec<Vec<f32>>, Option<u32>)> {
        let t = tokens.len();
        if t == 0 || t > prefill_chunk() || n_out == 0 || n_out > t.min(MMVQ_COLS) {
            return Err(Error(format!("forward: {t} tokens, {n_out} outputs")));
        }
        for p in &self.parts {
            p.arena_for(t)?;
        }
        let pos0 = sess.pos;
        if pos0 + t > sess.max_ctx {
            return Err(Error(format!("the context is {} tokens; {} more do not fit", sess.max_ctx, t)));
        }
        sess.hist.truncate(pos0);
        sess.hist.extend_from_slice(tokens);
        let tw = Instant::now();
        let eng = self.engram_start(&sess.hist, pos0);
        let mut x = self.streams(0, tokens, &mut *tap)?;
        WALL_STREAMS_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let tw = Instant::now();
        if t >= prompt_prefetch_min() {
            for run in self.runs() {
                self.parts[run.0].read_first(run.1, self.m.g.n_expert as usize)?;
            }
        }
        let mut staging = Vec::new();
        for (k, run) in self.runs().into_iter().enumerate() {
            if k > 0 {
                if let Some(y) = y.as_deref_mut() {
                    self.yield_if_due(y)?;
                }
                x = self.to_part(run.0, &x, &mut staging)?;
            }
            let last = k + 1 == self.parts.len();
            x = self.run_layers(&sess.layers, run, x, pos0, tokens, &eng, if last { sess.mtp.as_mut() } else { None }, y.as_deref_mut(), &mut *tap)?;
        }
        WALL_LAYERS_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let tw = Instant::now();
        let out = self.head_pick(&x, t, n_out, pick, &mut *tap)?;
        WALL_HEAD_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if let Some(ms) = sess.mtp.as_mut() {
            self.mtp_push(ms, pos0, t, (2..=MAX_VERIFY).contains(&t))?;
        }
        sess.pos += t;
        sess.snapped = (2..=MAX_VERIFY).contains(&t).then_some((pos0, t));
        Ok(out)
    }

    /// Keeps only the first `keep` tokens of the last (verify) pass: the position back, the towers' ring slots the
    /// rest overwrote restored (the main caches need nothing: positions bound what is read)
    pub fn rollback(&self, sess: &mut Session, keep: usize) -> Result<()> {
        let (pos0, t) = sess.snapped.take().ok_or("rollback: the last pass was not a verify pass")?;
        if keep == 0 || keep >= t {
            return Err(Error(format!("rollback: keep {keep} of {t} rows")));
        }
        sess.pos = pos0 + keep;
        sess.hist.truncate(sess.pos);
        if let Some(ms) = sess.mtp.as_mut() {
            if let Some((p0, n)) = ms.snap_at.take() {
                let p = self.parts.last().unwrap();
                for (ti, ring) in ms.rings.iter().enumerate() {
                    for i in keep..n {
                        let slot = (p0 + i) % MTP_WIN;
                        p.ops.kcopy(ring, slot * 1024, &ms.snap, (ti * MAX_VERIFY + i) * 1024, 1024)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The pass's rows (their stream means at the target layers, kept in ms.mh) into each tower's window: main_x =
    /// main_norm(main_proj(the means)), each tower's key kv_norm(wkv(main_x)) rotated at the row's position, fp8;
    /// with `snap`, the slots overwritten kept first
    fn mtp_push(&self, ms: &mut MtpS, pos0: usize, t: usize, snap: bool) -> Result<()> {
        let g = &self.m.g;
        let (d, hd, rd, eps) = (g.n_embd as usize, g.head_dim as usize, g.rope_dim as usize, g.rms_eps as f32);
        let p = self.parts.last().unwrap();
        let o = &p.ops;
        let keep = t.min(MTP_KEEP);
        let first = pos0 + t - keep;
        ms.mh_rows = (first, keep);
        let mk = p.arena.mark();
        // [3][keep][d] -> [keep][3][d]
        let cat = p.arena.f32(keep * 3 * d)?;
        let src = if keep == MTP_KEEP {
            ms.mh.view(0, 3 * keep * d * 4)?
        } else {
            let s = p.arena.f32(3 * keep * d)?;
            for k in 0..3 {
                o.kcopy(&s, k * keep * d * 4, &ms.mh, k * MTP_KEEP * d * 4, keep * d * 4)?;
            }
            s
        };
        o.permute(&src, &cat, 3, keep, d)?;
        let mx = p.mm(0, Role::MtpMainProj, &cat, keep)?;
        o.rms_norm(&mx, Some(p.vec(0, Role::MtpMainNorm)?), &mx, keep, d, eps)?;
        // only the last 128 matter to a window
        let (n, skip) = (keep.min(MTP_WIN), keep.saturating_sub(MTP_WIN));
        let mxv = mx.view(skip * d * 4, n * d * 4)?;
        ms.snap_at = None;
        if snap && n <= MAX_VERIFY {
            for (ti, ring) in ms.rings.iter().enumerate() {
                for i in 0..n {
                    let slot = (first + skip + i) % MTP_WIN;
                    o.kcopy(&ms.snap, (ti * MAX_VERIFY + i) * 1024, ring, slot * 1024, 1024)?;
                }
            }
            ms.snap_at = Some((first + skip, n));
        }
        for (ti, ring) in ms.rings.iter().enumerate() {
            let l = g.n_layer + ti as u64;
            let kv = p.mm(l, Role::Kv, &mxv, n)?;
            o.rms_norm(&kv, Some(p.vec(l, Role::KvNorm)?), &kv, n, hd, eps)?;
            o.rope(&kv, n, 1, hd, hd, hd - rd, rd, first + skip, 1, self.m.rope(l), false)?;
            o.quant_sim(&kv, n, hd, 32, 0)?;
            o.ring_put(&kv, ring, n, first + skip, MTP_WIN, hd)?;
        }
        p.arena.rewind(mk);
        Ok(())
    }

    /// The towers' draft after the committed token `tail` (fed next, at position `pos`): the block [tail, noise x 4]
    /// through the three towers, the head, the Markov bias token by token; up to `k` tokens for the positions after
    /// `tail`'s
    fn mtp_draft(&self, ms: &MtpS, tail: u32, pos: usize, k: usize, tap: Tap) -> Result<Vec<u32>> {
        let g = &self.m.g;
        let (d, hd, rd, eps) = (g.n_embd as usize, g.head_dim as usize, g.rope_dim as usize, g.rms_eps as f32);
        let (nh, ql) = (g.n_head as usize, g.q_lora as usize);
        let b = g.mtp_block as usize;
        let pi = self.parts.len() - 1;
        let p = &self.parts[pi];
        let o = &p.ops;
        let t0 = Instant::now();
        let mut toks = vec![g.mtp_noise; b];
        toks[0] = tail;
        let mut x = self.streams(pi, &toks, &mut *tap)?;
        let sz = b * 4 * d + b * 4;
        let x2 = DevBuf::f32(&o.gpu, sz)?;
        let ws = [DevBuf::f32(&o.gpu, b * d)?, DevBuf::f32(&o.gpu, b * d)?, DevBuf::f32(&o.gpu, b * 4)?, DevBuf::f32(&o.gpu, b * 16)?, DevBuf::f32(&o.gpu, b * 4)?,
                  DevBuf::f32(&o.gpu, b * 24)?];
        let attn_pre = DevBuf::f32(&o.gpu, b * 4)?;
        let x1 = DevBuf::f32(&o.gpu, sz)?;
        let n_ring = pos.min(MTP_WIN);
        // every block row reads the whole window and the whole block: the keys as one list, picked all by each row
        let nk = n_ring + b;
        let mut sel = Vec::with_capacity(b * nk);
        for _ in 0..b {
            sel.extend((0..nk as i32).collect::<Vec<_>>());
        }
        let selb = DevBuf::new(&o.gpu, b * nk * 4)?;
        p.upload(&selb, &i32s(&sel))?;
        let dummy = DevBuf::new(&o.gpu, 1024)?;
        for (ti, ring) in ms.rings.iter().enumerate() {
            let l = g.n_layer + ti as u64;
            p.arena.reset();
            let xs = x.view(0, b * 4 * d * 4)?;
            let pre_in = x.view(b * 4 * d * 4, b * 16)?;
            let (normed, post, comb, pre_out) = (&ws[1], &ws[2], &ws[3], &ws[4]);
            self.timed(p, "draft: hc", || self.hc_half(p, l, Role::HcAttnFn, Role::HcAttnBase, Role::HcAttnScale, Role::AttnNorm, &xs, &pre_in, &ws, b, None))?;
            o.kcopy(&attn_pre, 0, pre_out, 0, b * 16)?;
            let ta = Instant::now();
            // the attention: q and the block's keys from the block, the window's from the ring
            let rope = self.m.rope(l);
            let qr = p.mm(l, Role::QA, normed, b)?;
            o.rms_norm(&qr, Some(p.vec(l, Role::QANorm)?), &qr, b, ql, eps)?;
            let q = p.mm(l, Role::QB, &qr, b)?;
            o.rope(&q, b, nh, nh * hd, hd, hd - rd, rd, pos, 1, rope, false)?;
            let kv = p.mm(l, Role::Kv, normed, b)?;
            o.rms_norm(&kv, Some(p.vec(l, Role::KvNorm)?), &kv, b, hd, eps)?;
            o.rope(&kv, b, 1, hd, hd, hd - rd, rd, pos, 1, rope, false)?;
            o.quant_sim(&kv, b, hd, 32, 0)?;
            // a spare row a block row past the list: the kernel's rows-seen check (each row sees nk + 1.. of them)
            let keys = p.arena.bytes((nk + b + 1) * hd * 2)?;
            if n_ring > 0 {
                o.kcopy(&keys, 0, ring, 0, n_ring * hd * 2)?;
            }
            o.rows_f16(&kv, &keys, b, n_ring, hd)?;
            let att = p.arena.f32(b * nh * hd)?;
            // as the attention's compressed keys at ratio 1, every row seeing more than nk of them and picking all
            o.attend(&q, &dummy, 1, Some((&keys, 1, nk + b + 1)), Some((&selb, nk)), p.vec(l, Role::Sinks)?, &att, b, nh, nk, 0, 1.0 / (hd as f32).sqrt())?;
            o.rope(&att, b, nh, nh * hd, hd, hd - rd, rd, pos, 1, rope, true)?;
            o.quant_sim(&att, b * nh, hd, 32, 0)?;
            let oa = p.arena.f32(b * g.o_groups as usize * g.o_lora as usize)?;
            let og = p.arena.f32(b * g.o_groups as usize * g.o_lora as usize)?;
            self.out_a(p, l, &att, &q, &og, &oa, 0, b, None)?;
            let a = p.mm(l, Role::OutB, &oa, b)?;
            self.lap(p, "draft: attention", ta)?;
            o.hc_post(&a, &xs, post, comb, &x1, b, d)?;
            self.hc_half(p, l, Role::HcFfnFn, Role::HcFfnBase, Role::HcFfnScale, Role::FfnNorm, &x1, &attn_pre, &ws, b, None)?;
            let ffn = self.timed(p, "draft: moe", || self.moe(p, l, b, normed, &[], pos, (0, None), &mut *tap))?;
            o.hc_post(&ffn, &x1, post, comb, &x2, b, d)?;
            o.kcopy(&x2, b * 4 * d * 4, pre_out, 0, b * 16)?;
            o.kcopy(&x, 0, &x2, 0, sz)?;
        }
        // the head: the streams by the last mix, the towers' norm, the model's output matrix
        p.arena.reset();
        let h = p.arena.f32(b * d)?;
        o.hc_collapse(&x.view(0, b * 4 * d * 4)?, &x.view(b * 4 * d * 4, b * 16)?, &h, b, d)?;
        o.rms_norm(&h, Some(p.vec(0, Role::MtpOutNorm)?), &h, b, d, eps)?;
        // only the rows a draft is taken from (row i: the token after position pos + i)
        let k = k.min(b);
        let logits = self.timed(p, "draft: head", || p.mm(0, Role::Output, &h, k))?;
        tap("mtp_logits", &logits)?;
        let vocab = g.n_vocab as usize;
        // the Markov bias, on the GPU: the previous token's (tail, then each draft) rank-256 embedding through its head,
        // added to its row, the argmax the next previous token
        let toks = p.arena.bytes((k + 1) * 4)?;
        let probs = p.arena.bytes(k * 4)?;
        let stop = draft_stop();
        p.upload(&toks, &(tail as i32).to_le_bytes())?;
        let emb = p.mat(0, Role::MtpMarkovEmbd)?;
        let me = p.arena.f32(emb.cols)?;
        for i in 0..k {
            o.gather_rows(&emb.buf, emb.rows, &toks, i * 4, 1, emb.cols, &me)?;
            let bias = p.mm(0, Role::MtpMarkovHead, &me, 1)?;
            o.markov_step((&logits, i * vocab), &bias, vocab, &toks, (i + 1) * 4, stop.then_some((&probs, i * 4)))?;
        }
        let _ = (t0, &mut x);
        if !stop {
            let tv = p.read_f32(&toks, k + 1)?;
            return Ok(tv[1..].iter().map(|f| f.to_bits()).collect());
        }
        let v = match p.read_start(&[(&toks, k + 1), (&probs, k)])? {
            Some((tk, spans)) => p.read_finish(tk, &spans)?,
            None => vec![p.read_f32(&toks, k + 1)?, p.read_f32(&probs, k)?],
        };
        // the confidence stop (nextcuda's PIPESTOP): drafts after the first only while the drafter's top-1 probability is at
        // least NS_DS41_DRAFT_P (0.88) and the running product of 0.25 + 0.75 p at least NS_DS41_DRAFT_PROD (0.70)
        let (pmin, prodmin) = draft_thresholds();
        let mut prod = 1.0f32;
        let mut n = 0;
        for (i, &q) in v[1].iter().enumerate() {
            prod *= 0.25 + 0.75 * q;
            if i > 0 && (q < pmin || prod < prodmin) {
                break;
            }
            n = i + 1;
        }
        Ok(v[0][1..=n].iter().map(|f| f.to_bits()).collect())
    }

    pub fn decoder(&self, logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder { logits, next: None, drafts: Vec::new(), mtp: draft && self.mtp && !mtp_nodraft(), drafted: 0, accepted: 0, depth: draft_depth0(), full_run: 0, rejected: 0,
                  echo: None, copy: None, planned: false, chain: Vec::new(), plan: copy::Plan::default() }
    }

    pub fn decoder_after(&self, next: u32, draft: bool) -> Decoder {
        Decoder { next: Some(next), ..self.decoder(Vec::new(), draft) }
    }

    /// Copy drafts' figures: steps, drafts verified, accepted (NS_DS41_ECHO)
    pub fn copy_counts(&self) -> (u64, u64, u64) {
        *self.echo_count.lock().unwrap()
    }

    /// The next committed token(s): the pending token with the towers' drafts in one pass, each draft kept exactly when
    /// the token drawn for its position is the draft itself (what is committed is distributed as plain sampling)
    pub fn step(&self, sess: &mut Session, dec: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        {
            // decode's file reads by window of 32 steps (the report's trace)
            let n = DEC_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if crate::breakdown::on() {
                let ops: Vec<&Ops> = self.parts.iter().map(|p| &p.ops).collect();
                let cs = bd_counters();
                crate::breakdown::step(n, &ops, &cs.iter().map(|c| c.1).collect::<Vec<_>>());
            }
            if n.is_multiple_of(32) {
                crate::xtrace::flush();
                let r = AHEAD_TAKEN.load(std::sync::atomic::Ordering::Relaxed) + STAGED_READS.load(std::sync::atomic::Ordering::Relaxed);
                READ_TRACE.lock().unwrap().push(r);
                TIME_TRACE.lock().unwrap().push(Instant::now());
            }
            // NS_DS41_LAUNCH_COUNT=1: the launch census restarts at decode step NS_DS41_COUNT_FROM (default 32)
            if crate::ops::launch_count() && n == env_usize("NS_DS41_COUNT_FROM", 32) as u64 {
                crate::ops::LAUNCHES.lock().unwrap().clear();
                COUNT_FROM_STEP.store(n, std::sync::atomic::Ordering::Relaxed);
            }
            // NS_PROFILE_FROM=N: the synced profile restarts at decode step N (decode only, past the warm-up)
            if let Some(pr) = &self.prof {
                if std::env::var("NS_PROFILE_FROM").ok().and_then(|v| v.parse::<u64>().ok()) == Some(n) {
                    pr.lock().unwrap().clear();
                }
            }
        }
        let room = sess.max_ctx.saturating_sub(sess.pos + 1);
        // copy drafts (NS_DS41_ECHO): the chain planned at the last step's end, else planned now; the towers' drafts made
        // for this step are dropped when a copy chain goes instead
        if !dec.planned && dec.next.is_some() {
            dec.copy = self.plan_copy(sess, dec);
        }
        dec.planned = false;
        let copy = dec.copy.take().filter(|_| dec.next.is_some() && room > 0 && !self.in_stop.load(std::sync::atomic::Ordering::Relaxed));
        let step0 = Instant::now();
        let (p0, chain, fed) = (sess.pos, std::mem::take(&mut dec.chain), dec.next.is_some());
        let mut kind = copy::Kind::Plain;
        let mut rows_n = 1;
        let (out, tail) = match dec.next {
            Some(x) if (copy.is_some() || dec.mtp && !dec.drafts.is_empty()) && room > 0 => {
                let copying = copy.is_some();
                let mut dr = match copy {
                    Some(c) => {
                        dec.drafts.clear();
                        c
                    }
                    None => std::mem::take(&mut dec.drafts),
                };
                dr.truncate(room.min(if copying { self.echo_rows - 1 } else { mtp_drafts() }));
                kind = if copying { copy::Kind::Copy } else { copy::Kind::Towers };
                rows_n = dr.len() + 1;
                let mut toks = vec![x];
                toks.extend_from_slice(&dr);
                let rows = self.forward_rows(sess, &toks, toks.len(), &mut *tap)?;
                let mut out = Vec::with_capacity(toks.len());
                // row i follows toks[..=i]: the history to there
                let at0 = sess.pos - toks.len();
                let mut gated = false;
                for (i, r) in rows.iter().enumerate() {
                    let gen = sess.gen_from.min(at0 + i + 1);
                    // a row under the margin gate: the rows after it dropped, it recomputed; it is the pass's last
                    let redo = if self.gate_set.is_some() && gate_fires(r, gate()) {
                        if i + 1 < toks.len() {
                            self.rollback(sess, i + 1)?;
                        }
                        gated = true;
                        self.gate_redo(sess, r, &mut *tap)?
                    } else {
                        None
                    };
                    let y = commit(smp, &self.shaped(redo.as_deref().unwrap_or(r), &sess.hist[gen..at0 + i + 1]), self.mtp && mtp_greedy());
                    out.push(y);
                    if gated {
                        if i < dr.len() {
                            dec.drafted += 1;
                            dec.accepted += (y == dr[i]) as u64;
                        }
                        break;
                    }
                    if i < dr.len() {
                        dec.drafted += 1;
                        if y == dr[i] {
                            dec.accepted += 1;
                            continue;
                        }
                    }
                    break;
                }
                if out.len() < toks.len() && !gated {
                    self.rollback(sess, out.len())?;
                }
                if copying {
                    let mut c = self.echo_count.lock().unwrap();
                    c.0 += 1;
                    c.1 += dr.len() as u64;
                    c.2 += (out.len() - 1).min(dr.len()) as u64;
                }
                if draft_stop() && !copying {
                    // adaptive depth (nextcuda's): up after N full accepts in a row (N by depth), down after max(5 depth, 20)
                    // rejected drafts
                    let kept = out.len() - 1;
                    if kept == dr.len() && dr.len() == dec.depth {
                        dec.full_run += 1;
                        let need = [2u32, 4, 6, 5, 4, 3, 2][(dec.depth - 1).min(6)];
                        if dec.full_run >= need && dec.depth < mtp_drafts() {
                            dec.depth += 1;
                            (dec.full_run, dec.rejected) = (0, 0);
                        }
                    } else if kept < dr.len() {
                        dec.full_run = 0;
                        dec.rejected += (dr.len() - kept) as u32;
                        if dec.rejected >= (5 * dec.depth as u32).max(20) && dec.depth > 1 {
                            dec.depth -= 1;
                            dec.rejected = 0;
                        }
                    }
                }
                let tail = *out.last().unwrap();
                (out, tail)
            }
            // plain greedy decode, nothing reading the logits: the argmax on the GPU, 4 bytes back instead of the row
            Some(x) if gpu_argmax() && smp.greedy() && !smp.forced() && !dec.mtp && sess.mtp.is_none() && self.gate_set.is_none() && self.dry.is_none() => {
                dec.next = None;
                FUSE_LIVE.store(true, std::sync::atomic::Ordering::Relaxed);
                let r = self.forward_pass(sess, &[x], 1, true, &mut *tap);
                FUSE_LIVE.store(false, std::sync::atomic::Ordering::Relaxed);
                let y = r?.1.ok_or("forward_pass: no pick")?;
                dec.logits = Vec::new();
                (vec![y], y)
            }
            _ => {
                if let Some(x) = dec.next.take() {
                    FUSE_LIVE.store(true, std::sync::atomic::Ordering::Relaxed);
                    let r = self.forward(sess, &[x], &mut *tap);
                    FUSE_LIVE.store(false, std::sync::atomic::Ordering::Relaxed);
                    dec.logits = r?;
                }
                if self.gate_set.is_some() && gate_fires(&dec.logits, gate()) {
                    if let Some(r) = self.gate_redo(sess, &dec.logits, &mut *tap)? {
                        dec.logits = r;
                    }
                }
                let ts = Instant::now();
                let y = commit(smp, &self.shaped(&dec.logits, &sess.hist[sess.gen_from.min(sess.pos)..sess.pos]), self.mtp && mtp_greedy());
                WALL_SAMPLE_NS.fetch_add(ts.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                (vec![y], y)
            }
        };
        // the planner's measurements (the step's verify pass) and the echo's record: this step's chain against what it committed
        let ms = step0.elapsed().as_secs_f64() * 1e3;
        let steplog = |dec: &Decoder, what: &str| {
            if let Some(f) = &self.steplog {
                use std::io::Write;
                let _ = writeln!(f.lock().unwrap(), "{p0} {what} rows={rows_n} kept={} ms={ms:.2} trust={:.2}", out.len(), dec.plan.trust());
            }
        };
        if let Some(ec) = dec.echo.as_mut() {
            ec.extend(&out);
        }
        if dec.echo.is_some() {
            // (a first step only draws from the prompt's logits: no pass to measure)
            if fed {
                dec.plan.record(&chain, &out);
                dec.plan.note(kind, rows_n, out.len(), ms);
                steplog(dec, kind.name());
            }
            // the next step's plan, before the towers draft for it: a copy chain goes instead of their drafts
            dec.copy = self.plan_copy(sess, dec);
            dec.planned = true;
        }
        dec.drafts = match (dec.mtp, sess.mtp.as_ref()) {
            (true, Some(ms)) if sess.pos + 2 <= sess.max_ctx && dec.copy.is_none() => {
                let k = if draft_stop() { dec.depth } else { mtp_drafts() };
                let t0 = Instant::now();
                let d = self.timed(self.parts.last().unwrap(), "draft", || self.mtp_draft(ms, tail, sess.pos, k, &mut *tap))?;
                dec.plan.note_draft(t0.elapsed().as_secs_f64() * 1e3);
                d
            }
            _ => Vec::new(),
        };
        dec.next = Some(tail);
        Ok(out)
    }

    /// The last fed token again with its layers' routed experts from the margin gate's second set (the rows it writes stand in the
    /// caches). The corrected logits; None when the near-tie rule lets `row` stand.
    fn gate_redo(&self, sess: &mut Session, row: &[f32], tap: Tap) -> Result<Option<Vec<f32>>> {
        let t0 = Instant::now();
        let x = *sess.hist.get(sess.pos.wrapping_sub(1)).ok_or("the margin gate: no token to recompute")?;
        sess.pos -= 1;
        sess.hist.truncate(sess.pos);
        for p in &self.parts {
            p.exact_pass.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let r = self.forward(sess, &[x], tap);
        for p in &self.parts {
            p.exact_pass.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        let r = r?;
        // the products done before the buffer's next use, and its time in the count
        for p in &self.parts {
            p.ops.gpu.sync()?;
        }
        let ord = std::sync::atomic::Ordering::Relaxed;
        GATE_REDONE.fetch_add(1, ord);
        GATE_NS.fetch_add(t0.elapsed().as_nanos() as u64, ord);
        let (cheap, exact) = (top_two(row).0, top_two(&r).0);
        if cheap == exact {
            return Ok(Some(r));
        }
        GATE_OVERTURNED.fetch_add(1, ord);
        let near = gate_near();
        if near > 0.0 && r[exact as usize] - r[cheap as usize] < near {
            let tok = self.gate_set.as_ref().and_then(|g| g.tok.as_ref()).ok_or("the margin gate: the near-tie rule has no tokenizer")?;
            if !tok.decode(&[cheap]).chars().any(digit_or_operator) {
                GATE_NEAR_KEPT.fetch_add(1, ord);
                return Ok(None);
            }
        }
        Ok(Some(r))
    }

    /// One decode step of several conversations: each its own pass (the same result as alone)
    pub fn forward_batch(&self, sess: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        if tokens.len() != sess.len() {
            return Err(Error(format!("forward_batch: {} tokens for {} sessions", tokens.len(), sess.len())));
        }
        sess.iter_mut().zip(tokens).map(|(s, t)| self.forward(s, &[*t], &mut *tap)).collect()
    }

    /// The MoE half of block l on x [t, d]: the router (on the host), the shared expert, the routed experts grouped by
    /// expert - from their indices at decode widths, expanded to fp16 for a prompt
    /// `tokens`: the pass's (an image position routes by the layer's image bias); empty: no image positions
    #[allow(clippy::too_many_arguments)]
    fn moe(&self, p: &Part, l: u64, t: usize, x: &DevBuf, tokens: &[u32], pos0: usize, lpass: LoopPass, tap: Tap) -> Result<DevBuf> {
        let g = &self.m.g;
        let o = &p.ops;
        let d = g.n_embd as usize;
        let f = g.ffn_expert as usize;
        let (ne, used) = { let (a, b) = g.experts(l); (a as usize, b as usize) };
        let lim = g.swiglu_limit as f32;
        let pf = prefetch_limit();
        let exact_pass = p.exact_pass.load(std::sync::atomic::Ordering::Relaxed);
        // stand-ins in a decode pass (NS_DS41_STANDIN): its FFN inputs read back with the routing, for the sketches and anchors
        let sti_x = t <= MMVQ_COLS && !exact_pass && self.sti.as_ref().is_some_and(|s| s.decode) && !p.draft.contains_key(&l) && !p.stores_of(l).is_empty();
        let next_main = l + 1 < g.n_layer && !g.is_mtp(l) && p.layers.contains(&(l + 1)) && !exact_pass;
        let (logits, guess) = if t <= MMVQ_COLS && pf > 0 && next_main {
            let (a, b) = p.mm2((l, Role::Router), (l + 1, Role::Router), x, t)?;
            (a, Some(b))
        } else {
            (p.mm(l, Role::Router, x, t)?, None)
        };
        tap(&format!("ffn_moe_logits-{l}"), &logits)?;
        // decode: the routers of the layers after the next on this layer's input, for file reads further ahead
        let far: Vec<(u64, DevBuf)> = if t == 1 && guess.is_some() && file_ahead() > 0 {
            (2..=1 + far_layers() as u64).map(|j| l + j).filter(|&lj| lj < g.n_layer && !g.is_mtp(lj) && p.layers.contains(&lj))
                .map(|lj| Ok((lj, p.mm(lj, Role::Router, x, t)?))).collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        // one decode token routed on the GPU: its VRAM experts' products queued now, from the slot table; the host
        // reads the routing (ids, weights, which had no VRAM slot) after, for the rest and its bookkeeping
        let img_any = tokens.iter().any(|t| crate::vision::is_image(*t));
        let groute = t == 1 && !exact_pass && gpu_route() && !self.mtp && !p.draft.contains_key(&l) && !p.stores_of(l).is_empty() && used <= 8 && !img_any;
        let mut early: Option<(DevBuf, DevBuf, DevBuf)> = None;
        let mut early_read = None;
        // decode rows the host routes (verify passes, batches, drafting's one-token passes): their sqrt(softplus) on the
        // GPU, route1's expression, so the picks and weights are the GPU routing's bits (NS_DS41_ROW_EXACT)
        let pr_gpu = !groute && t <= MMVQ_COLS && row_exact() && gpu_route();
        if groute {
            let vq = &p.vq[&l];
            // the table names an expert only once its copy up landed (tab_set_after): nothing to wait for here
            let dummy = p.stores[p.stores_of(l)[0]].lock().unwrap().vram.first().map_or(0, |b| b.ptr() as u64);
            let gtab = p.arena.bytes(2 * used * 48 + 33 * 4)?;
            let dtab = p.arena.bytes(used * 48 + used * 33 * 4)?;
            let info = p.arena.bytes(3 * used * 4)?;
            let ctab = p.arena.bytes((2 + 2 * used) * 4)?;
            let tab = p.devtab.view(l as usize * ne * 8, ne * 8)?;
            let tags = p.xtags.as_ref().map(|b| b.view(l as usize * ne * 4, ne * 4)).transpose()?;
            o.route1(&logits, p.vec(l, Role::RouterBias)?, ne, used, g.expert_scale as f32, &tab, dummy, (vq.gate, vq.up, vq.down), &gtab, &dtab, &info, &ctab, tags.as_ref())?;
            // the routing read back ahead of the products (the host's turn runs while they do)
            let mut down: Vec<(&DevBuf, usize)> = vec![(&info, 3 * used)];
            if let Some(gl) = &guess {
                down.push((gl, t * ne));
            }
            down.extend(far.iter().map(|(_, b)| (b, t * ne)));
            if sti_x {
                down.push((x, t * d));
            }
            early_read = Some(p.read_start(&down)?);
            let (dn, gu, hset) = (p.arena.f32(used * d)?, p.arena.f32(2 * used * f)?, p.arena.f32(used * f)?);
            let nbit = vq.nbit;
            let pick = p.vq_pick.get(&nbit).copied().unwrap_or([0, 0]);
            p.exp_mmv(l, false, &gtab, 2 * used, x, (&gu, 0), 2 * used, f, d, pick[0], Some((1, 2 * used)), 1)?;
            match fuse2(4).then(|| p.down_sq8_type(l, f)).flatten() {
                // the swiglu and the split Q8 blocks exp_mmv would quantize next, in one launch
                Some(ty) if f.is_multiple_of(32) => {
                    let xs = p.arena.bytes(o.std_q8_bytes(f, used))?;
                    o.swiglu_sq8(&gu.view(0, used * f * 4)?, &gu.view(used * f * 4, used * f * 4)?, &hset, &xs, f, used, lim)?;
                    o.std_mmvq(ty, &dtab, used, &xs, used, (&dn, 0), used, d, f)?;
                }
                _ => {
                    o.swiglu_clamp(&gu.view(0, used * f * 4)?, &gu.view(used * f * 4, used * f * 4)?, &hset, used * f, lim)?;
                    p.exp_mmv(l, true, &dtab, used, &hset, (&dn, 0), used, d, f, pick[1], Some((used, 1)), 1)?;
                }
            }
            early = Some((info, dn, ctab));
        }
        let pending = match early_read {
            Some(r) => r,
            None => {
                if pr_gpu {
                    o.sqrt_softplus(&logits, t * ne)?;
                }
                let mut down: Vec<(&DevBuf, usize)> = vec![(&logits, t * ne)];
                if let Some(gl) = &guess {
                    down.push((gl, t * ne));
                }
                down.extend(far.iter().map(|(_, b)| (b, t * ne)));
                if sti_x {
                    down.push((x, t * d));
                }
                p.read_start(&down)?
            }
        };
        // the shared expert, queued while the host picks the routed ones
        let y = {
            let lora = |site| lpass.1.and_then(|lp| lp.lora(l, lpass.0, site));
            let (sg, su) = p.mm2((l, Role::ShGate), (l, Role::ShUp), x, t)?;
            let fs = f;
            if let Some(lr) = lora(crate::looped::Site::ShGate) {
                self.lora_add(p, lr, (x, 0, d), (&sg, 0, fs), t)?;
            }
            if let Some(lr) = lora(crate::looped::Site::ShUp) {
                self.lora_add(p, lr, (x, 0, d), (&su, 0, fs), t)?;
            }
            let wd = p.mat(l, Role::ShDown)?;
            let y = if fuse2(2) && t == 1 && lora(crate::looped::Site::ShDown).is_none() && wd.cols == f && f.is_multiple_of(32) && !wd.f32() && wd.ty != GType::Fp8B32
                && !(wd.ty == GType::Q4K && q4k_own()) && o.mmvq_supported(wd.ty.code()) {
                // the swiglu and the Q8_1 blocks matmul's mmvq path would quantize next, in one launch
                o.swiglu_q8_1(&sg, &su, &sg, &p.q8, f, lim)?;
                let y = p.arena.f32(wd.rows)?;
                o.mmvq(wd.ty.code(), (&wd.buf, 0), wd.buf.len, &p.q8, (&y, 0), wd.cols, wd.rows, 1)?;
                y
            } else {
                o.swiglu_clamp(&sg, &su, &sg, t * f, lim)?;
                p.mm(l, Role::ShDown, &sg, t)?
            };
            if let Some(lr) = lora(crate::looped::Site::ShDown) {
                self.lora_add(p, lr, (&sg, 0, fs), (&y, 0, d), t)?;
            }
            y
        };
        if t == 1 {
            crate::breakdown::stamp(o, crate::breakdown::Lab::PreRead);
        }
        let tw = Instant::now();
        let (lv, guess, farv, sti_xv) = match pending {
            Some((tk, spans)) => {
                let mut all = p.read_finish(tk, &spans)?;
                let xv = if sti_x { all.pop() } else { None };
                let mut v = all.into_iter();
                (v.next().unwrap_or_default(), v.next(), v.collect::<Vec<_>>(), xv)
            }
            None => (logits.to_f32()?, match &guess { Some(gl) => Some(gl.to_f32()?), None => None },
                     far.iter().map(|(_, b)| b.to_f32()).collect::<Result<Vec<_>>>()?, if sti_x { Some(x.view(0, t * d * 4)?.to_f32()?) } else { None }),
        };
        ROUTER_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let turn = Instant::now();
        let bias = p.router_bias(l)?;
        // image positions: the layer's image bias (model.py: bias_vl)
        let bias_vl = if img_any { self.vision.as_ref().and_then(|v| v.bias_vl.get(&l).cloned()) } else { None };
        let th = Instant::now();
        let pick = |ti: usize| -> Vec<(usize, f32)> {
            let pr: Vec<f32> = lv[ti * ne..(ti + 1) * ne].iter().map(|z| if pr_gpu { *z } else { sqrt_softplus(*z) }).collect();
            let bias = match &bias_vl {
                Some(b) if tokens.get(ti).is_some_and(|t| crate::vision::is_image(*t)) => b,
                _ => &bias,
            };
            let key = |i: usize| pr[i] + bias[i];
            let mut order: Vec<usize> = (0..ne).collect();
            order.select_nth_unstable_by(used - 1, |a, c| key(*c).total_cmp(&key(*a)).then(a.cmp(c)));
            let mut s = order[..used].to_vec();
            s.sort_by(|a, c| key(*c).total_cmp(&key(*a)).then(a.cmp(c)));
            let sum: f32 = s.iter().map(|i| pr[*i]).sum::<f32>() + 1e-20;
            s.iter().map(|&i| (i, pr[i] / sum * g.expert_scale as f32)).collect()
        };
        let mut emiss: Vec<bool> = Vec::new();
        let rows: Vec<Vec<(usize, f32)>> = if early.is_some() {
            // the GPU's routing: ids ascending, their weights, which had no VRAM slot
            let ids: Vec<usize> = lv[..used].iter().map(|v| v.to_bits() as i32 as usize).collect();
            emiss = lv[2 * used..3 * used].iter().map(|v| v.to_bits() != 0).collect();
            vec![ids.iter().zip(&lv[used..2 * used]).map(|(&i, &w)| (i, f32::from_bits(w.to_bits()))).collect()]
        } else if t >= 256 {
            let parts = 16.min(t);
            let per = t.div_ceil(parts);
            std::thread::scope(|sc| {
                let hs: Vec<_> = (0..parts).map(|k| { let pick = &pick; sc.spawn(move || (k * per..((k + 1) * per).min(t)).map(pick).collect::<Vec<_>>()) }).collect();
                hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            })
        } else {
            (0..t).map(pick).collect()
        };
        // a verify pass's rows after the first may take resident experts for missing ones; the first row commits the anchor on its
        // routed experts, and what it needs comes in anyway
        let mut rows = rows;
        if subst_on() && !exact_pass && (2..=MMVQ_COLS).contains(&t) && !img_any && !p.draft.contains_key(&l) && !p.stores_of(l).is_empty() {
            let first: Vec<usize> = rows[0].iter().map(|x| x.0).collect();
            let here = |x: usize| first.contains(&x) || p.with_store(l, x as u64, |c| c.loc.contains_key(&(l, x as u64))).unwrap_or(true);
            for (ti, row) in rows.iter_mut().enumerate().skip(1) {
                let key: Vec<f32> = lv[ti * ne..(ti + 1) * ne].iter().zip(bias.iter()).map(|(z, b)| if pr_gpu { *z + b } else { sqrt_softplus(*z) + b }).collect();
                let mut ranked: Vec<usize> = (0..ne).collect();
                ranked.sort_by(|a, c| key[*c].total_cmp(&key[*a]).then(a.cmp(c)));
                let (sel, n) = substitute_row(row, &ranked, here, subst_keep());
                *row = sel;
                SUBSTITUTED.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // NS_DS41_PICK_TAP=1 (a measurement; arithmetic untouched): the routing a layer used - each row's (expert id, weight)
        // pairs in pick order - to the tap as ffn_picks-<l> (ids as float), for comparing two paths' expert sets and weights
        if pick_tap() {
            let v: Vec<f32> = rows.iter().flat_map(|r| r.iter().flat_map(|(i, w)| [*i as f32, *w])).collect();
            if !v.is_empty() {
                tap(&format!("ffn_picks-{l}"), &DevBuf::from_f32(&o.gpu, &v)?)?;
            }
        }
        let mut by: BTreeMap<usize, Vec<(i32, f32)>> = BTreeMap::new();
        for (ti, sel) in rows.into_iter().enumerate() {
            for (i, w) in sel {
                by.entry(i).or_default().push((ti as i32, w));
            }
        }
        ROUTE_HOST_NS.fetch_add(th.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if t == 1 {
            crate::breakdown::stamp(o, crate::breakdown::Lab::ReadBack);
        }
        if t == 1 && self.prof.is_some() && !p.draft.contains_key(&l)
            && !p.stores_of(l).is_empty() {
                let (mut any, mut low) = (false, true);
                DEC_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                for (ex, v) in &by {
                    if p.with_store(l, *ex as u64, |c| c.loc.contains_key(&(l, *ex as u64))).unwrap_or(false) {
                        continue;
                    }
                    let frac = v[0].1 / g.expert_scale as f32;
                    let bin = [0.05, 0.1, 0.15, 0.2, 0.3].iter().position(|b| frac < *b).unwrap_or(5);
                    COLD_BINS[bin].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    any = true;
                    low &= frac < 0.1;
                }
                if any {
                    COLD_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if low {
                        COLD_LAYERS_LOW.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        tap(&format!("ffn_shexp-{l}"), &y)?;
        // cold experts of small weight left out (NS_DS41_COLD_SKIP): their rows of the products stay zero
        let mut skip: Vec<bool> = vec![false; by.len()];
        // ... or, with the stand-ins (NS_DS41_STANDIN), their sketches in those rows (`stood`: weighed as the real ones would be)
        let sti_on = match &self.sti {
            Some(s) if !exact_pass && by.len() > 1 && !p.draft.contains_key(&l) && !p.stores_of(l).is_empty() => if t <= MMVQ_COLS { s.decode } else { s.prompt && p.ring.is_some() },
            _ => false,
        };
        let mut stood: Vec<bool> = vec![false; by.len()];
        // each stood-in list's rows (list k, its pairs' rows), and the file experts decode reads in the background (NS_DS41_STANDIN_WARM)
        let mut sti_rows: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut sti_warm: Vec<u64> = Vec::new();
        let prompt_skip = t > MMVQ_COLS && cold_skip_prompt() > 0.0 && p.ring.is_some() && !p.draft.contains_key(&l);
        if let (true, Some(s)) = (sti_on, self.sti.as_ref()) {
            let tst = Instant::now();
            let ex_v: Vec<u64> = by.keys().map(|e| *e as u64).collect();
            let li_v: Vec<&Vec<(i32, f32)>> = by.values().collect();
            let decode = t <= MMVQ_COLS;
            let wheres: Vec<crate::standin::Where> = ex_v.iter().map(|&ex| {
                use crate::standin::Where;
                let key = (l, ex);
                p.with_store(l, ex, |c| match c.loc.get(&key) {
                    Some(Loc::V(_)) => Where::Vram,
                    Some(Loc::R(_)) => Where::Host,
                    None => match c.ahead.get(&key) {
                        Some((_, rd)) if decode && s.warm > 0 && rd.is_done() => Where::Warm,
                        Some(_) if decode => Where::Reading,
                        _ => Where::File,
                    },
                }).unwrap_or(Where::Vram)
            }).collect();
            let scale = g.expert_scale as f32;
            if decode {
                let xv = sti_xv.as_deref();
                let row = |ti: usize| -> Option<Vec<f32>> { xv.and_then(|v| v.get(ti * d..(ti + 1) * d)).map(|r| r.to_vec()) };
                if pos0 == 0 && s.wants_first(l) {
                    if let Some(r) = row(0) {
                        s.set_first(l, &r);
                    }
                }
                (stood, skip) = s.choose(l, false, pos0, &ex_v, &li_v, &wheres, scale, &row, s.dec.anchors);
                for k in (0..stood.len()).filter(|k| stood[*k]) {
                    sti_rows.push((k, s.rows(l, ex_v[k], li_v[k], s.puff, &row)));
                    if s.warm > 0 && wheres[k] == crate::standin::Where::File {
                        sti_warm.push(ex_v[k]);
                    }
                }
                sti::STOOD_DEC.fetch_add(sti_rows.iter().map(|(_, r)| (r.len() / d) as u64).sum(), std::sync::atomic::Ordering::Relaxed);
            } else {
                let none = |_: usize| -> Option<Vec<f32>> { None };
                let (cs, cz) = s.choose(l, true, pos0, &ex_v, &li_v, &wheres, scale, &none, false);
                // (the candidates: stood in or left out; only the stood-in need their rows)
                let cand: Vec<bool> = cs.iter().zip(&cz).map(|(a, b)| *a || *b).collect();
                let first_due = pos0 == 0 && s.wants_first(l);
                if cand.iter().any(|c| *c) || first_due {
                    // the rows those experts read (and the first position's): read back from the pass's input
                    let mut want: std::collections::BTreeSet<usize> = (0..cand.len()).filter(|k| cand[*k]).flat_map(|k| li_v[k].iter().map(|p| p.0 as usize)).collect();
                    if first_due {
                        want.insert(0);
                    }
                    let want: Vec<usize> = want.into_iter().filter(|ti| *ti < t).collect();
                    let xr = p.read_rows(x, d, &want)?;
                    if first_due {
                        if let Some(r) = xr.get(&0) {
                            s.set_first(l, r);
                        }
                    }
                    let row = |ti: usize| -> Option<Vec<f32>> { xr.get(&ti).cloned() };
                    (stood, skip) = if s.pro.anchors { s.choose(l, true, pos0, &ex_v, &li_v, &wheres, scale, &row, true) } else { (cs, cz) };
                    for k in (0..stood.len()).filter(|k| stood[*k]) {
                        sti_rows.push((k, s.rows(l, ex_v[k], li_v[k], s.puff_prompt, &row)));
                    }
                    sti::STOOD_PROMPT.fetch_add(sti_rows.iter().map(|(_, r)| (r.len() / d) as u64).sum(), std::sync::atomic::Ordering::Relaxed);
                }
            }
            sti::STI_NS.fetch_add(tst.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        } else if !exact_pass && ((cold_skip() > 0.0 && t <= MMVQ_COLS) || prompt_skip) && by.len() > 1 && !p.draft.contains_key(&l) {
            let (thr, maxn) = if t <= MMVQ_COLS { (cold_skip(), usize::MAX) } else { (cold_skip_prompt(), cold_skip_prompt_max()) };
            for (k, (ex, v)) in by.iter().enumerate() {
                let key = (l, *ex as u64);
                let Some((cold, ahead)) = p.with_store(l, key.1, |c| {
                    (if skip_host() && t <= MMVQ_COLS { !matches!(c.loc.get(&key), Some(Loc::V(_))) } else { !c.loc.contains_key(&key) }, c.ahead.contains_key(&key))
                }) else { continue };
                if cold && (t > MMVQ_COLS || cold_skip_ahead() || !ahead) && v.len() <= maxn && v.iter().all(|x| x.1 / (g.expert_scale as f32) < thr) {
                    skip[k] = true;
                }
            }
            if skip.iter().all(|s| *s) {
                skip.fill(false);
            }
        }
        // the experts weighed zero (left out), then `skip` those left out of the products (the stood-in too)
        let zero_w = skip.clone();
        for (a, b) in skip.iter_mut().zip(&stood) {
            *a |= *b;
        }
        let skipped = skip.iter().filter(|s| **s).count();
        COLD_SKIPPED.fetch_add(zero_w.iter().filter(|s| **s).count() as u64, std::sync::atomic::Ordering::Relaxed);
        // the kept experts' weight scale: 1, or total / kept when renormalizing
        let wscale = if skipped > 0 && cold_renorm() && !sti_on {
            let (all, kept): (f32, f32) = by.values().zip(&skip).fold((0.0, 0.0), |(a, k), (v, sk)| (a + v[0].1, if *sk { k } else { k + v[0].1 }));
            if kept > 0.0 { all / kept } else { 1.0 }
        } else {
            1.0
        };
        // (a prompt pass keeps every expert in `need`: its rows line up with `lists`; the skipped are left out of what is staged)
        let need: Vec<u64> = by.keys().enumerate().filter(|(k, _)| !skip[*k] || t > MMVQ_COLS).map(|(_, e)| *e as u64).collect();
        if t == 1 && self.prof.is_some() {
            let mut gl = GUESS_LAST.lock().unwrap();
            if let Some(i) = gl.iter().position(|(ly, _)| *ly == l) {
                let (_, order) = gl.swap_remove(i);
                GUESS_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                for (rank, e) in order.iter().enumerate() {
                    if need.contains(&(*e as u64)) {
                        GUESS_HITS[rank].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        }
        let promote = t <= MMVQ_COLS;
        let staging = !promote && p.ring.is_some() && !p.draft.contains_key(&l);
        let (slots_of, arriving, copies) = if exact_pass && !gate_self() {
            let gs = self.gate_set.as_ref().ok_or("an exact pass without the gate's set")?;
            let v = p.exact_slots(&gs.m, l, &need)?;
            let n = v.len();
            (v, vec![false; n], None)
        } else if staging { (Vec::new(), Vec::new(), None) } else { self.timed(p, "experts: misses", || p.ensure(&self.m, l, &need, promote))? };
        // the stood-in file experts read in the background after this layer's own misses (NS_DS41_STANDIN_WARM)
        if !sti_warm.is_empty() {
            let n = p.read_ahead(l, &sti_warm, self.sti.as_ref().map_or(0, |s| s.warm))?;
            sti::WARM_READS.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        }
        // the arriving experts' gate | up parts (NS_DS41_COPY_SPLIT): their products start before the downs land
        let copies_gu = if copy_split() && !staging && !exact_pass { *p.gu_ticket.lock().unwrap() } else { None };
        // the slots of the experts left out: a view of the first one's (never read)
        let (slots_of, arriving) = if skipped > 0 && !slots_of.is_empty() {
            let (mut so, mut ar) = (Vec::with_capacity(skip.len()), Vec::with_capacity(skip.len()));
            let (mut it, mut ia) = (slots_of.into_iter(), arriving.into_iter());
            let mut keep0: Option<DevBuf> = None;
            for sk in skip.iter() {
                if *sk {
                    so.push(None);
                    ar.push(false);
                } else {
                    let b = it.next().ok_or("ensure: a slot short")?;
                    ar.push(ia.next().unwrap_or(false));
                    if keep0.is_none() {
                        keep0 = Some(b.view(0, b.len)?);
                    }
                    so.push(Some(b));
                }
            }
            let k0 = keep0.ok_or("every expert left out")?;
            (so.into_iter().map(|b| b.map_or_else(|| k0.view(0, k0.len), Ok)).collect::<Result<Vec<_>>>()?, ar)
        } else {
            (slots_of, arriving)
        };
        let vq = p.evq(l);
        let nbit = vq.nbit;
        let total: usize = by.values().map(|v| v.len()).sum();
        let lists: Vec<&Vec<(i32, f32)>> = by.values().collect();
        // each list's expert (its pointers' type tag, the XQ file's)
        let exids: Vec<u64> = by.keys().map(|e| *e as u64).collect();
        // the combine: per token its rows of dn, with their weights, in expert order
        let mut first = Vec::with_capacity(lists.len());
        let mut e0 = 0usize;
        for list in &lists {
            first.push(e0);
            e0 += list.len();
        }
        let dn = match &early {
            Some((_, dn, _)) => dn.view(0, dn.len)?,
            None => p.arena.f32(total * d)?,
        };
        if t > MMVQ_COLS {
            // a prompt pass: the rows of the experts left out zero, all at once
            if skipped > 0 {
                dn.fill(0)?;
            }
        } else {
            for (k, sk) in skip.iter().enumerate() {
                if *sk && !stood[k] {
                    let n = lists[k].len() * d * 4;
                    p.upload(&dn.view(first[k] * d * 4, n)?, &vec![0u8; n])?;
                }
            }
        }
        // the stand-ins' rows where their experts' rows would be
        for (k, rows) in &sti_rows {
            p.upload(&dn.view(first[*k] * d * 4, rows.len() * 4)?, &f32s(rows))?;
        }
        // the GPU routing's combine weights: the skipped ones zero (their rows are too), the kept scaled
        if let (Some((_, _, ctab)), true) = (&early, wscale != 1.0) {
            let ws: Vec<f32> = lists.iter().zip(&zero_w).map(|(v, sk)| if *sk { 0.0 } else { v[0].1 * wscale }).collect();
            p.upload(&ctab.view((2 + used) * 4, used * 4)?, &f32s(&ws))?;
        }
        if t <= MMVQ_COLS {
            if t == 1 {
                crate::breakdown::stamp(o, crate::breakdown::Lab::Turn);
            }
            self.timed(p, "experts: products", || {
                let gu = p.arena.f32(2 * total * f)?;
                // routed on the GPU: only the experts it found no VRAM slot for are left
                let (now, later): (Vec<usize>, Vec<usize>) = (0..lists.len()).filter(|&k| !skip[k] && (early.is_none() || emiss.get(k).copied().unwrap_or(true))).partition(|&k| !arriving[k]);
                for (set, wait) in [(&now, false), (&later, true)] {
                    if set.is_empty() {
                        continue;
                    }
                    if wait {
                        if let Some(tk) = copies_gu.or(copies) {
                            let tc = Instant::now();
                            o.await_ticket(tk)?;
                            ENS_COPY_NS.fetch_add(tc.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                        if t == 1 {
                            crate::breakdown::stamp(o, crate::breakdown::Lab::CopyWait);
                        }
                    }
                    // gate and up entries (an expert's tokens as its columns), then down
                    let mut ptrs: Vec<u64> = Vec::new();
                    let mut meta: Vec<i32> = Vec::new();
                    let mut dptr: Vec<u64> = Vec::new();
                    let mut dmeta: Vec<i32> = Vec::new();
                    // rows of several tokens on the std form's split-Q8 products: an entry a column (an expert two rows
                    // share is multiplied twice), so each row's sums are a one-token pass's (NS_DS41_ROW_EXACT)
                    let one_col = t > 1 && row_exact() && p.vq[&l].std.is_some() && std_q8();
                    for which in 0..2 {
                        for &k in set.iter().filter(|_| one_col) {
                            let (g0, u0, _, _) = vq.lay(exids[k]);
                            for (q, (ti, _)) in lists[k].iter().enumerate() {
                                ptrs.push(slots_of[k].ptr() as u64 + if which == 0 { g0 } else { u0 } as u64);
                                let mut m = vec![1 | vq.tag(exids[k]), (which * total + first[k] + q) as i32, *ti];
                                m.resize(10, 0);
                                meta.extend(m);
                            }
                        }
                        for &k in set.iter().filter(|_| !one_col) {
                            let (g0, u0, _, _) = vq.lay(exids[k]);
                            ptrs.push(slots_of[k].ptr() as u64 + if which == 0 { g0 } else { u0 } as u64);
                            let mut m = vec![lists[k].len() as i32 | vq.tag(exids[k]), (which * total + first[k]) as i32];
                            m.extend(lists[k].iter().map(|(ti, _)| *ti));
                            m.resize(10, 0);
                            meta.extend(m);
                        }
                    }
                    for &k in set.iter().filter(|_| one_col) {
                        for q in 0..lists[k].len() {
                            dptr.push(slots_of[k].ptr() as u64 + vq.lay(exids[k]).2 as u64);
                            let mut m = vec![1 | vq.tag(exids[k]), (first[k] + q) as i32, (first[k] + q) as i32];
                            m.resize(10, 0);
                            dmeta.extend(m);
                        }
                    }
                    for &k in set.iter().filter(|_| !one_col) {
                        dptr.push(slots_of[k].ptr() as u64 + vq.lay(exids[k]).2 as u64);
                        let mut m = vec![lists[k].len() as i32 | vq.tag(exids[k]), first[k] as i32];
                        m.extend((0..lists[k].len()).map(|j| (first[k] + j) as i32));
                        m.resize(10, 0);
                        dmeta.extend(m);
                    }
                    let mut tb: Vec<u8> = ptrs.iter().flat_map(|v| v.to_le_bytes()).collect();
                    tb.extend(i32s(&meta));
                    let mut db: Vec<u8> = dptr.iter().flat_map(|v| v.to_le_bytes()).collect();
                    db.extend(i32s(&dmeta));
                    let mut pick = p.vq_pick.get(&nbit).copied().unwrap_or([0, 0]);
                    // the lookup-table variant's lists: gate | up entries by token (the column of x), downs by their row of h
                    let (mut glut, mut dlut) = (None, None);
                    if pick[0] == crate::ops::VQ_LUT && !one_col {
                        let mut pairs = Vec::new();
                        for w in 0..2 {
                            for (i, &k) in set.iter().enumerate() {
                                for (q, (ti, _)) in lists[k].iter().enumerate() {
                                    pairs.push((*ti as usize, w * set.len() + i, q));
                                }
                            }
                        }
                        match crate::ops::lut_lists(t, pairs) {
                            Some((v, mx)) => {
                                tb.extend(v);
                                glut = Some((t, mx));
                            }
                            None => pick[0] = 0,
                        }
                    }
                    if pick[1] == crate::ops::VQ_LUT && !one_col {
                        let mut pairs = Vec::new();
                        for (i, &k) in set.iter().enumerate() {
                            for q in 0..lists[k].len() {
                                pairs.push((first[k] + q, i, q));
                            }
                        }
                        match crate::ops::lut_lists(total, pairs) {
                            Some((v, mx)) => {
                                db.extend(v);
                                dlut = Some((total, mx));
                            }
                            None => pick[1] = 0,
                        }
                    }
                    // the std kernels' split-Q8 path needs only x's column counts
                    if p.vq[&l].std.is_some() {
                        glut = glut.or(Some((t, 0)));
                        dlut = dlut.or(Some((total, 0)));
                    }
                    let gtab = p.arena.bytes(tb.len())?;
                    p.upload(&gtab, &tb)?;
                    let dtab = p.arena.bytes(db.len())?;
                    p.upload(&dtab, &db)?;
                    let ncmax = if one_col { 1 } else { lists.iter().map(|v| v.len()).max().unwrap_or(1) };
                    p.exp_mmv(l, false, &gtab, ptrs.len(), x, (&gu, 0), 2 * total, f, d, pick[0], glut, ncmax)?;
                    // h = silu(gate) up, in place of the gates (rows of the set only: the same op on the others is a no-op
                    // since they are computed once - the whole range is cheap and simplest)
                    let (gv, uv) = (gu.view(0, total * f * 4)?, gu.view(total * f * 4, total * f * 4)?);
                    let hset = p.arena.f32(total * f)?;
                    o.swiglu_clamp(&gv, &uv, &hset, total * f, lim)?;
                    if let (true, Some(_), Some(tk)) = (wait, copies_gu, copies) {
                        // the downs' parts landed too
                        o.await_ticket(tk)?;
                    }
                    p.exp_mmv(l, true, &dtab, dptr.len(), &hset, (&dn, 0), total, d, f, pick[1], dlut, ncmax)?;
                    if !wait {
                        TURN_NS.fetch_add(turn.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Ok(())
            })?;
        } else if staging {
            self.timed(p, "experts: prompt products", || {
                // the experts in VRAM multiplied while those in host memory and the file are copied up into the staging
                // ring, half of it a wave: a wave's copies queued while the one before is multiplied
                let src = p.locate(l, &need)?;
                let mut views: Vec<Option<DevBuf>> = src.iter().map(|s| match s {
                    Src::V(v) => v.view(0, v.len).map(Some),
                    _ => Ok(None),
                }).collect::<Result<_>>()?;
                let resident: Vec<usize> = (0..need.len()).filter(|&k| views[k].is_some()).collect();
                let mut away: Vec<usize> = (0..need.len()).filter(|&k| matches!(src[k], Src::R(_))).collect();
                away.extend((0..need.len()).filter(|&k| matches!(src[k], Src::F) && !skip[k]));
                let k_ring = p.ring.as_ref().map_or(0, |r| r.0.len / r.1);
                let w = (k_ring / 2).max(1);
                let mut free: Vec<Option<i64>> = vec![*p.ring_free.lock().unwrap(); k_ring];
                // the file's experts read on threads meanwhile (the reads end before the first wave holding one is copied)
                let files: Vec<(usize, u64)> = away.iter().filter(|&&k| matches!(src[k], Src::F)).map(|&k| (k, need[k])).collect();
                if pipe_split() {
                    eprintln!("[layer {l}: experts {} in VRAM, {} in host memory, {} from the file]", resident.len(), away.len() - files.len(), files.len());
                }
                // the file's experts: all their reads started now, on the reader pool (a wave below waits only for its own)
                // (those the layer before already started are there; the rest start now)
                let mut by_ex: HashMap<u64, (usize, Arc<RDone>)> = match p.pre_reads.lock().unwrap().take() {
                    Some((pl, m)) if pl == l => m,
                    Some((_, m)) => {
                        // another layer's reads (a pass that ended early): given up before their slots are read into again
                        // (claim_slot would too)
                        for (_, d) in m.values() {
                            d.quiesce();
                        }
                        HashMap::new()
                    }
                    None => HashMap::new(),
                };
                let todo: Vec<u64> = files.iter().map(|f| f.1).filter(|ex| !by_ex.contains_key(ex)).collect();
                if !todo.is_empty() {
                    let taken: Vec<usize> = by_ex.values().map(|v| v.0).collect();
                    by_ex.extend(p.start_file_reads(l, &todo, &taken, false)?);
                }
                let mut read: HashMap<usize, (usize, Arc<RDone>)> = files.iter().filter_map(|(k, ex)| by_ex.get(ex).map(|v| (*k, v.clone()))).collect();
                // NS_DS41_PROMPT_REFILL: the file experts past the pinned slots read into the slots the waves before gave up
                // (their copies up done) instead of on this thread wave by wave; the waves in the order their experts are
                // ready: those in host memory, the file's already being read (by slot), then the rest. Each expert's rows
                // are its own (the order of the waves changes no sum)
                let refill = prompt_refill() && p.pstage.is_some() && p.reader.is_some();
                if refill {
                    let (mut on, mut rest): (Vec<usize>, Vec<usize>) = away.iter().copied().filter(|&k| matches!(src[k], Src::F)).partition(|k| read.contains_key(k));
                    on.sort_by_key(|k| read[k].0);
                    rest.sort_by_key(|&k| need[k]);
                    let host: Vec<usize> = away.iter().copied().filter(|&k| matches!(src[k], Src::R(_))).collect();
                    away = if prompt_files_first() { on.into_iter().chain(host).chain(rest).collect() } else { host.into_iter().chain(on).chain(rest).collect() };
                }
                let waves: Vec<&[usize]> = away.chunks(w).collect();
                // the experts still to read, by their place in `away` (a wave's position wi * w ..)
                // NS_DS41_PROMPT_AHEAD2: the layer after next's file experts (the same half of the slots), their reads started
                // in the slots this layer's waves give up once its own are all started
                let mut a2: Option<(Vec<u64>, usize, ReadMap)> =
                    if refill && prompt_ahead2() && prompt_prefetch() && t >= prompt_prefetch_min() && p.layers.contains(&(l + 2)) && !p.stores_of(l + 2).is_empty() {
                        let v: Vec<u64> = (0..ne as u64).filter(|ex| !p.with_store(l + 2, *ex, |c| c.loc.contains_key(&(l + 2, *ex))).unwrap_or(true)).collect();
                        Some((v, 0, HashMap::new()))
                    } else {
                        None
                    };
                let mut left: std::collections::VecDeque<usize> = if refill { (0..away.len()).filter(|&i| matches!(src[away[i]], Src::F) && !read.contains_key(&away[i])).collect() } else { Default::default() };
                // the next layer's file experts read meanwhile: a prompt of more than a few tokens uses nearly all of them
                // (after the part's last layer, its first when another chunk follows - in the other half of the slots)
                let nl = if p.layers.contains(&(l + 1)) { Some(l + 1) } else if prompt_early() { p.wrap.lock().unwrap().filter(|f| f % 2 != l % 2) } else { None };
                if let (true, Some(nl)) = (prompt_prefetch() && t >= prompt_prefetch_min() && p.reader.is_some(), nl) {
                    if !p.stores_of(nl).is_empty() {
                        // (the reads the layer before started for it, NS_DS41_PROMPT_AHEAD2, kept: the rest into the other slots)
                        let mut m = match p.pre2.lock().unwrap().take() {
                            Some((l2, m)) if l2 == nl => m,
                            Some((_, m)) => {
                                for (_, d) in m.values() {
                                    d.quiesce();
                                }
                                HashMap::new()
                            }
                            None => HashMap::new(),
                        };
                        let nxt: Vec<u64> = (0..ne as u64).filter(|ex| !m.contains_key(ex) && !p.with_store(nl, *ex, |c| c.loc.contains_key(&(nl, *ex))).unwrap_or(true)).collect();
                        if !nxt.is_empty() {
                            let taken: Vec<usize> = m.values().map(|v| v.0).collect();
                            m.extend(p.start_file_reads(nl, &nxt, &taken, true)?);
                        }
                        if !m.is_empty() {
                            *p.pre_reads.lock().unwrap() = Some((nl, m));
                        }
                    }
                }
                let mut pending: Option<Option<i64>> = None;
                if let Some(w0) = waves.first() {
                    let slots: Vec<usize> = (0..w0.len()).collect();
                    let (v, tk) = p.stage_up(&self.m, l, w0, &need, &src, &slots, &free, &read)?;
                    for (&k, b) in w0.iter().zip(v) {
                        views[k] = Some(b);
                    }
                    pending = Some(tk);
                }
                let ts = Instant::now();
                self.prompt_set(p, l, x, &lists, &exids, &first, &views, &resident, &dn, total)?;
                if pipe_split() {
                    o.gpu.sync()?;
                    eprintln!("[layer {l}: the {} experts in VRAM multiplied in {:.1} ms]", resident.len(), ts.elapsed().as_secs_f64() * 1e3);
                }
                let tw = Instant::now();
                for (wi, wave) in waves.iter().enumerate() {
                    if let Some(Some(tk)) = pending.take() {
                        o.await_ticket(tk)?;
                    }
                    self.prompt_set(p, l, x, &lists, &exids, &first, &views, wave, &dn, total)?;
                    let done = Some(o.mark()?);
                    free[(wi % 2) * w..(wi % 2) * w + wave.len()].fill(done);
                    if let Some(next) = waves.get(wi + 1) {
                        let h = (wi + 1) % 2;
                        let slots: Vec<usize> = (h * w..h * w + next.len()).collect();
                        let (v, tk) = p.stage_up(&self.m, l, next, &need, &src, &slots, &free, &read)?;
                        for (&k, b) in next.iter().zip(v) {
                            views[k] = Some(b);
                        }
                        pending = Some(tk);
                    }
                    // the pinned slots wave wi - 1 copied from (copied up before wave wi - 1 was multiplied) take the next
                    // experts still to read, of the waves after wi + 1 (those up to it are staged by now)
                    if refill && wi >= 1 && (!left.is_empty() || a2.is_some()) {
                        while left.front().is_some_and(|&i| i < (wi + 2) * w) {
                            left.pop_front();
                        }
                        let mut gone: Vec<usize> = waves[wi - 1].iter().filter_map(|k| read.get(k).map(|r| r.0)).collect();
                        let nleft = gone.len().min(left.len());
                        let spare = gone.split_off(nleft);
                        // the layer's own reads done: the slots left over take the layer after next's (NS_DS41_PROMPT_AHEAD2)
                        if let (false, Some((todo2, at2, m2))) = (spare.is_empty(), a2.as_mut()) {
                            let jobs: Vec<(u64, usize)> = todo2[*at2..].iter().copied().zip(spare).collect();
                            if !jobs.is_empty() {
                                *at2 += jobs.len();
                                m2.extend(p.start_reads_at(l + 2, &jobs, true)?);
                            }
                        }
                        let ks: Vec<(usize, usize)> = gone.into_iter().zip(std::iter::from_fn(|| left.pop_front())).map(|(s, i)| (away[i], s)).collect();
                        if !ks.is_empty() {
                            let jobs: Vec<(u64, usize)> = ks.iter().map(|&(k, s)| (need[k], s)).collect();
                            let mut m = p.start_reads_at(l, &jobs, false)?;
                            for &(k, _) in &ks {
                                read.insert(k, m.remove(&need[k]).ok_or("refill: a read not started")?);
                            }
                            REFILLS.fetch_add(ks.len() as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
                if pipe_split() {
                    o.gpu.sync()?;
                    eprintln!("[layer {l}: {} waves of the others copied up and multiplied in {:.1} ms]", waves.len(), tw.elapsed().as_secs_f64() * 1e3);
                }
                if let Some((_, _, m2)) = a2.filter(|a| !a.2.is_empty()) {
                    AHEAD2_READS.fetch_add(m2.len() as u64, std::sync::atomic::Ordering::Relaxed);
                    *p.pre2.lock().unwrap() = Some((l + 2, m2));
                }
                // the ring's last readers: before the next layer's copies
                *p.ring_free.lock().unwrap() = Some(o.mark()?);
                Ok(())
            })?;
        } else {
            self.timed(p, "experts: prompt products", || {
                if let Some(tk) = copies {
                    o.await_ticket(tk)?;
                }
                let views: Vec<Option<DevBuf>> = slots_of.iter().map(|v| v.view(0, v.len).map(Some)).collect::<Result<_>>()?;
                let all: Vec<usize> = (0..lists.len()).collect();
                self.prompt_set(p, l, x, &lists, &exids, &first, &views, &all, &dn, total)
            })?;
        }
        let mut t_ptr = vec![0i32];
        let mut ent = Vec::with_capacity(total);
        let mut wv = Vec::with_capacity(total);
        let mut per_tok: Vec<Vec<(usize, f32)>> = vec![Vec::new(); t];
        for (k, list) in lists.iter().enumerate() {
            for (j, (ti, w)) in list.iter().enumerate() {
                per_tok[*ti as usize].push((first[k] + j, if zero_w[k] { 0.0 } else { *w * wscale }));
            }
        }
        for v in &per_tok {
            for (r, w) in v {
                ent.push(*r as i32);
                wv.push(*w);
            }
            t_ptr.push(ent.len() as i32);
        }
        // the next layer's guess (the prefetch's copies up, the file's reads ahead): with NS_DS41_GUESS_EARLY (default 0)
        // right after this layer's products are queued - its copies follow this layer's own on the copy lane at once, and
        // the reads ahead start a combine earlier - else after the combine
        let guess_work = |gopt: Option<Vec<f32>>| -> Result<()> {
            let tg = Instant::now();
            if let Some(gv) = gopt {
                let gb = p.router_bias(l + 1)?;
                let mut miss: BTreeMap<usize, f32> = BTreeMap::new();
                // a decode step's guessed share of the routing weight per expert (cold-skip's measure)
                let mut gshare: HashMap<usize, f32> = HashMap::new();
                let used = g.n_expert_used as usize;
                for ti in 0..t {
                    let pr: Vec<f32> = gv[ti * ne..(ti + 1) * ne].iter().map(|z| sqrt_softplus(*z)).collect();
                    let mut order: Vec<usize> = (0..ne).collect();
                    order.sort_by(|a, b| (pr[*b] + gb[*b]).total_cmp(&(pr[*a] + gb[*a])));
                    if t == 1 {
                        let sum: f32 = order.iter().take(used).map(|e| pr[*e]).sum::<f32>() + 1e-20;
                        for &e in order.iter().take(GUESS_HIT.len()) {
                            gshare.insert(e, pr[e] / sum);
                        }
                    }
                    if t == 1 && self.prof.is_some() {
                        GUESS_LAST.lock().unwrap().push((l + 1, order[..GUESS_HIT.len()].to_vec()));
                    }
                    for (rank, &e) in order.iter().take(GUESS_HIT.len()).enumerate() {
                        *miss.entry(e).or_insert(1.0) *= 1.0 - GUESS_HIT[rank];
                    }
                }
                let th = prefetch_p();
                let mut all: Vec<(usize, f32)> = miss.into_iter().map(|(e, q)| (e, 1.0 - q)).collect();
                all.sort_by(|a, b| b.1.total_cmp(&a.1));
                let want: Vec<u64> = all.iter().filter(|x| x.1 >= th).map(|(e, _)| *e as u64).collect();
                self.timed(p, "experts: prefetch", || p.prefetch(&self.m, l + 1, &want, pf))?;
                if file_ahead() > 0 {
                    // a read costs the drive and a slot, not PCIe or VRAM: a lower bar than the copies'
                    let fth = file_ahead_p();
                    // with cold-skip, a file expert whose guessed share is well under its bar would be left out anyway: not read
                    // (the stand-ins' bar in place of cold skip's when they are on in decode)
                    let skip_bar = match &self.sti { Some(s) if s.decode => s.dec.thr, _ => cold_skip() };
                    let bar = if t == 1 && skip_bar > 0.0 { skip_bar * ahead_skip_bar() } else { 0.0 };
                    let fwant: Vec<u64> = all.iter().filter(|x| x.1 >= fth && (bar <= 0.0 || gshare.get(&x.0).is_some_and(|s| *s >= bar)))
                        .map(|(e, _)| *e as u64).collect();
                    let k = p.read_ahead(l + 1, &fwant, file_ahead())?;
                    AHEAD_NEAR.fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
                    // and the guesses further ahead: their best few, their reads given more time than one layer's
                    for ((lj, _), fv) in far.iter().zip(&farv) {
                        let fb = p.router_bias(*lj)?;
                        let key: Vec<f32> = fv.iter().zip(fb.iter()).map(|(z, b)| sqrt_softplus(*z) + b).collect();
                        let mut order: Vec<usize> = (0..ne).collect();
                        order.sort_by(|a, b| key[*b].total_cmp(&key[*a]));
                        let top: Vec<u64> = order.iter().take(far_rank()).map(|e| *e as u64).collect();
                        let k = p.read_ahead(*lj, &top, far_top())?;
                        AHEAD_FAR.fetch_add(k as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
            GUESS_NS.fetch_add(tg.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        };
        let mut guess = guess;
        let early_guess = guess_early() && t <= MMVQ_COLS;
        if early_guess {
            guess_work(guess.take())?;
        }
        if let Some((_, _, ctab)) = &early {
            // the GPU's own combine table (the same rows and weights, in expert order)
            o.moe_combine(&y, &dn, &ctab.view(0, (2 + used) * 4)?, &ctab.view((2 + used) * 4, used * 4)?, t, total, d)?;
        } else {
            let cbuf = p.arena.bytes((t + 1 + total) * 4)?;
            p.upload(&cbuf, &i32s(&t_ptr.iter().chain(&ent).copied().collect::<Vec<_>>()))?;
            let wb = p.arena.f32(total)?;
            p.upload(&wb, &f32s(&wv))?;
            o.moe_combine(&y, &dn, &cbuf, &wb, t, total, d)?;
        }
        if t == 1 {
            crate::breakdown::stamp(o, crate::breakdown::Lab::Products);
        }
        if !early_guess {
            guess_work(guess.take())?;
        }
        // the stand-ins' fitter's capture (NS_DS41_STI_CAPTURE): an exact pass's inputs, routing and every routed expert's row
        if let Some(cap) = &self.cap {
            if !exact_pass && !p.draft.contains_key(&l) && skipped == 0 && total > 0 {
                o.gpu.sync()?;
                let xv = x.view(0, t * d * 4)?.to_f32()?;
                let yv = dn.view(0, total * d * 4)?.to_f32()?;
                let ls: Vec<(u32, Vec<(u32, f32)>)> = exids.iter().zip(&lists).map(|(e, v)| (*e as u32, v.iter().map(|(ti, w)| (*ti as u32, *w)).collect())).collect();
                cap.write(l, pos0 as u64, &ls, &xv, &yv, d).map_err(Error)?;
            }
        }
        Ok(y)
    }

    /// A prompt pass's products of experts `set` (their payloads at views[k]) for their tokens (lists, first: as moe):
    /// the few-token ones from their indices, the others expanded to fp16 for a GEMM; into dn's rows
    #[allow(clippy::too_many_arguments)]
    fn prompt_set(&self, p: &Part, l: u64, x: &DevBuf, lists: &[&Vec<(i32, f32)>], exids: &[u64], first: &[usize], views: &[Option<DevBuf>], set: &[usize], dn: &DevBuf,
                  total: usize) -> Result<()> {
        let g = &self.m.g;
        let o = &p.ops;
        let (d, f) = (g.n_embd as usize, g.ffn_expert as usize);
        let lim = g.swiglu_limit as f32;
        let vq = &p.vq[&l];
        if set.is_empty() {
            return Ok(());
        }
            // experts with few tokens straight from their indices (the decode kernels, up to 8 tokens an entry): an
            // expansion to fp16 writes and reads its whole matrix whatever its tokens
            // (the ggml-typed experts always: their products from the blocks read the matrix once, an expansion twice and more)
            let few = if vq.std.is_some() { MMVQ_COLS } else { prompt_mmv_max() };
            let small: Vec<usize> = set.iter().copied().filter(|&k| lists[k].len() <= few).collect();
            let mut at = 0;
            while at < small.len() {
                // a batch of experts, at most PROMPT_MMV_SLOTS of their tokens
                let mut end = at;
                let mut slots = 0;
                while end < small.len() && (slots + lists[small[end]].len() <= PROMPT_MMV_SLOTS || end == at) {
                    slots += lists[small[end]].len();
                    end += 1;
                }
                let batch = &small[at..end];
                at = end;
                let mk = p.arena.mark();
                let gu = p.arena.f32(2 * slots * f)?;
                let hh = p.arena.f32(slots * f)?;
                let (mut gp, mut gm, mut dp, mut dm) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let mut slot = 0;
                for &k in batch {
                    let base = views[k].as_ref().ok_or("an expert not in place")?.ptr() as u64;
                    let tag = vq.tag(exids[k]);
                    let (g0, u0, d0, _) = vq.lay(exids[k]);
                    for (ci, ch) in lists[k].chunks(MMVQ_COLS).enumerate() {
                        let j0 = ci * MMVQ_COLS;
                        for (w, off) in [(0usize, g0), (1, u0)] {
                            gp.push(base + off as u64);
                            let mut m = vec![ch.len() as i32 | tag, (w * slots + slot) as i32];
                            m.extend(ch.iter().map(|(ti, _)| *ti));
                            m.resize(10, 0);
                            gm.extend(m);
                        }
                        dp.push(base + d0 as u64);
                        let mut m = vec![ch.len() as i32 | tag, (first[k] + j0) as i32];
                        m.extend((0..ch.len()).map(|c| (slot + c) as i32));
                        m.resize(10, 0);
                        dm.extend(m);
                        slot += ch.len();
                    }
                }
                let mut tb: Vec<u8> = gp.iter().flat_map(|v| v.to_le_bytes()).collect();
                tb.extend(i32s(&gm));
                let mut db: Vec<u8> = dp.iter().flat_map(|v| v.to_le_bytes()).collect();
                db.extend(i32s(&dm));
                let gtab = p.arena.bytes(tb.len())?;
                p.upload(&gtab, &tb)?;
                let dtab = p.arena.bytes(db.len())?;
                p.upload(&dtab, &db)?;
                let var = prompt_mmv_variant();
                p.exp_mmv(l, false, &gtab, gp.len(), x, (&gu, 0), 2 * slots, f, d, var, None, 8)?;
                o.swiglu_clamp(&gu.view(0, slots * f * 4)?, &gu.view(slots * f * 4, slots * f * 4)?, &hh, slots * f, lim)?;
                p.exp_mmv(l, true, &dtab, dp.len(), &hh, (dn, 0), total, d, f, var, None, 8)?;
                p.arena.rewind(mk);
            }
            let lists_big: Vec<usize> = set.iter().copied().filter(|&k| lists[k].len() > few).collect();
            if lists_big.is_empty() {
                return Ok(());
            }
            // fp16 x and h readable to whole tiles of 64 tokens (the XMX product's)
            let nmax = lists_big.iter().map(|&k| lists[k].len()).max().unwrap_or(1).next_multiple_of(64);
            let xh = p.arena.bytes(nmax * d * 2)?;
            let gu = p.arena.f32(nmax * 2 * f)?;
            let hh = p.arena.bytes(nmax * f * 2)?;
            // the ggml-typed experts are always expanded to fp16 for a GEMM (no product from their blocks on XMX yet)
            let gmax = if vq.std.is_some() { 0 } else { vq_gemm_max() };
            let w16 = if lists_big.iter().any(|&k| lists[k].len() > gmax) { Some(p.arena.bytes(2 * f * d * 2)?) } else { None };
            let toks: Vec<i32> = lists.iter().flat_map(|l| l.iter().map(|(ti, _)| *ti)).collect();
            let tb = p.arena.bytes(total * 4)?;
            p.upload(&tb, &i32s(&toks))?;
            let (cb, cbh) = (p.cbs.get(&l), p.cbh.get(&l));
            let nbit = vq.nbit;
            for &k in &lists_big {
                let n = lists[k].len();
                let buf = views[k].as_ref().ok_or("an expert not in place")?;
                let tv = tb.view(first[k] * 4, n * 4)?;
                o.gather_f16(x, &tv, &xh, n, d)?;
                // NS_DS41_STD_GEMM: the Unsloth form's products on XMX straight from the blocks (no fp16 expansion)
                let sg = if n <= std_gemm() && vq.std.is_some() {
                    let ts: Option<Vec<(u32, usize)>> = (0..3).map(|i| vq.mat_of(exids[k], i).map(|(_, _, _, ty)| ty.code())
                        .filter(|t| crate::ops::std_block_bytes(*t).is_some()).map(|t| (t, [vq.lay(exids[k]).0, vq.lay(exids[k]).1, vq.lay(exids[k]).2][i]))).collect();
                    ts
                } else {
                    None
                };
                if let Some(ts) = sg {
                    let ((tg, g0), (tu, u0), (td, d0)) = (ts[0], ts[1], ts[2]);
                    if tg == tu {
                        o.std_gemm(tg, (buf, g0), Some((buf, u0)), f, 2 * f, d, &xh, d, n, (&gu, 0), 2 * f)?;
                    } else {
                        o.std_gemm(tg, (buf, g0), None, f, f, d, &xh, d, n, (&gu, 0), 2 * f)?;
                        o.std_gemm(tu, (buf, u0), None, f, f, d, &xh, d, n, (&gu, f), 2 * f)?;
                    }
                    o.swiglu_gu_f16(&gu, &hh, n, f, lim)?;
                    o.std_gemm(td, (buf, d0), None, d, d, f, &hh, f, n, (dn, first[k] * d), d)?;
                    continue;
                }
                match &w16 {
                    Some(w16) if n > gmax => {
                        // gate | up as rows [0, f) and [f, 2f) of w16, then the down
                        let deq = |which: usize, rows: usize, cols: usize, dst: &DevBuf| -> Result<()> {
                            let (g0, u0, d0, sp) = vq.lay(exids[k]);
                            let (at, bytes) = [(g0, u0 - g0), (u0, d0 - u0), (d0, sp - d0)][which];
                            match &vq.std {
                                Some(_) => {
                                    let (_, _, n, ty) = vq.mat_of(exids[k], which).ok_or("an expert's matrix")?;
                                    if bound_nodeq() {
                                        return Ok(());
                                    }
                                    // (NS_DS41_DEQ_REPEAT, a measurement: the expansion run again, the same values - the prompt's
                                    // time against the expansion's)
                                    for _ in 1..deq_repeat() {
                                        o.std_dequant(ty.code(), buf, at, n.min(bytes), rows, cols, dst, true)?;
                                    }
                                    o.std_dequant(ty.code(), buf, at, n.min(bytes), rows, cols, dst, true)
                                }
                                None => o.vq_dequant(buf, at, bytes, cb.ok_or("no codebook")?, rows, cols, nbit, dst, true),
                            }
                        };
                        deq(0, f, d, &w16.view(0, f * d * 2)?)?;
                        deq(1, f, d, &w16.view(f * d * 2, f * d * 2)?)?;
                        o.gemm_f16(n, 2 * f, d, (&xh, 0, d), (w16, 0), (&gu, 0, 2 * f), false)?;
                        o.swiglu_gu_f16(&gu, &hh, n, f, lim)?;
                        deq(2, d, f, &w16.view(0, d * f * 2)?)?;
                        o.gemm_f16(n, d, f, (&hh, 0, f), (w16, 0), (dn, first[k] * d, d), false)?;
                    }
                    _ => {
                        let (gv, uv, dv) = (buf.view(vq.gate, vq.up - vq.gate)?, buf.view(vq.up, vq.down - vq.up)?, buf.view(vq.down, vq.span - vq.down)?);
                        let cbh = cbh.ok_or("no fp16 codebook")?;
                        o.vq_gemm(&gv, Some(&uv), f, 2 * f, d, nbit, cbh, &xh, d, n, (&gu, 0), 2 * f)?;
                        o.swiglu_gu_f16(&gu, &hh, n, f, lim)?;
                        o.vq_gemm(&dv, None, d, d, f, nbit, cbh, &hh, f, n, (dn, first[k] * d), d)?;
                    }
                }
            }
        Ok(())
    }

    /// The decode requests per expert since load blended into the profile at `path` (old weights halved)
    pub fn save_expert_profile(&self, path: &std::path::Path) -> std::io::Result<usize> {
        let mut prof: HashMap<(u64, u64), f64> = read_profile(path).unwrap_or_default();
        for v in prof.values_mut() {
            *v *= 0.5;
        }
        let mut n = 0;
        for p in &self.parts {
            for s in &p.stores {
                let c = s.lock().unwrap();
                for (k, u) in &c.usage {
                    *prof.entry(*k).or_insert(0.0) += *u as f64;
                    n += 1;
                }
            }
        }
        if n == 0 {
            return Ok(0);
        }
        let mut v: Vec<_> = prof.into_iter().filter(|(_, w)| *w >= 0.5).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut out = String::from("# nextsycl expert profile: layer expert weight (decode requests, older halved each save)\n");
        for ((l, x), w) in &v {
            out += &format!("{l} {x} {w:.1}\n");
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, out)?;
        std::fs::rename(&tmp, path)?;
        Ok(v.len())
    }
}

/// Decode's fused chains (NS_DS41_KV_FUSE=0: the separate kernels; always those without the simulation): the window
/// keys' norm, rotation, simulation and ring write in one launch (ns_ds41_kv_post), the attention output's rotation back
/// and simulation in one (ns_ds41_att_post), an mHC half's mixes, collapse and norm in two (ns_ds41_hc_pre_in); and
/// at one row two products of the same input in one launch (Part::mm2: q_a | kv, the shared gate | up, the router | the
/// next layer's guess)
/// Keys from which an index source's top-k is taken in two levels (NS_DS41_IDX_TWO, default 196,608; 0: never): below
/// it one radix select over every key was as fast (B70: 1.6 against 2.0 ms at 131K keys and 256 rows, 1.7 against 1.4
/// at 262K; B65 2.8 / 3.0 and 3.4 / 1.9)
/// The token a row commits: the sampler's, or with `greedy` (NS_DS41_MTP_GREEDY: every token its row's best, whatever the request's
/// temperature) the argmax, recorded; a sampler that dictates its tokens (an audit) always decides
fn commit(smp: &mut dyn Sampler, logits: &[f32], greedy: bool) -> u32 {
    if greedy && !smp.forced() {
        let y = argmax(logits);
        smp.record(logits, y);
        y
    } else {
        smp.sample(logits)
    }
}

/// NS_DS41_MTP_GREEDY: with the towers, drafts accepted and tokens committed by the argmax
pub fn mtp_greedy() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_MTP_GREEDY", 0) != 0)
}

/// NS_DS41_SUBST: a verify pass's rows after its first keep this many best routed experts as they are, and may replace any other
/// held by neither VRAM nor host memory with a resident one (0: off)
fn subst_keep() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_SUBST", 0))
}
fn subst_on() -> bool {
    std::env::var("NS_DS41_SUBST").is_ok_and(|v| !v.is_empty() && v != "off")
}

/// A speculative row's experts (best first) with those past `keep` that are not `here` replaced, each by the next of `ranked` (the
/// layer's experts, best first) that is here and not in the row; the missing expert's weight goes to its substitute. How many
/// were replaced: a missing expert with no substitute left stays
pub fn substitute_row(sel: &[(usize, f32)], ranked: &[usize], here: impl Fn(usize) -> bool, keep: usize) -> (Vec<(usize, f32)>, usize) {
    let mut out = sel.to_vec();
    let (mut n, mut at) = (0, 0);
    for k in keep.min(out.len())..out.len() {
        if here(out[k].0) {
            continue;
        }
        while at < ranked.len() && (!here(ranked[at]) || out.iter().any(|x| x.0 == ranked[at])) {
            at += 1;
        }
        let Some(&r) = ranked.get(at) else { break };
        out[k].0 = r;
        n += 1;
    }
    (out, n)
}

/// The best token of a row and its top-two logit gap
pub fn top_two(l: &[f32]) -> (u32, f32) {
    let (mut bi, mut b, mut c) = (0usize, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &v) in l.iter().enumerate() {
        if v > b {
            (bi, c, b) = (i, b, v);
        } else if v > c {
            c = v;
        }
    }
    (bi as u32, b - c)
}

/// Whether a row's margin is under the gate (an infinite gate: every row)
pub fn gate_fires(row: &[f32], gate: f32) -> bool {
    gate > 0.0 && top_two(row).1 < gate
}

/// What the near-tie rule never lets stand: a word with a digit or an operator in it
fn digit_or_operator(c: char) -> bool {
    c.is_ascii_digit() || "+-*/=<>%^&|~!".contains(c)
}

/// NS_DS41_GATE_SELF=1 (a check): a recomputation runs as usual (host routing, no reads ahead) but reads the model's own experts from
/// their store: with the second set the model itself, the rows must come out the same to the bit
fn gate_self() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_GATE_SELF", 0) != 0)
}

/// The margin gate's top-two gap (NS_DS41_GATE; 0: off, `inf`: every token)
pub fn gate() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_GATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}

/// The near-tie rule (NS_DS41_GATE_NEAR; 0: off): an overturn by less than this keeps the cheap word
fn gate_near() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DS41_GATE_NEAR").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}

/// The margin gate's second set, with the gate on: a gate without a usable set fails the load rather than doing nothing
fn gate_open(m: &Model, gate: f32, log: &mut dyn FnMut(String)) -> Result<Option<GateSet>> {
    if std::env::var("NS_DS41_GATE").is_ok_and(|v| !v.is_empty()) && std::env::var("NS_DS41_GATE").is_ok_and(|v| v.parse::<f32>().is_err()) {
        return Err(Error("NS_DS41_GATE: a number or inf".into()));
    }
    if gate <= 0.0 {
        return Ok(None);
    }
    let path = std::env::var("NS_DS41_GATE_EXPERTS").map_err(|_| Error("NS_DS41_GATE is on: NS_DS41_GATE_EXPERTS must name the second GGUF set (its first shard)".into()))?;
    if !m.g.std || m.g.xq {
        return Err(Error("the margin gate takes a model in ggml's row types".into()));
    }
    let f: &'static nextsycl_gguf::Gguf = Box::leak(Box::new(nextsycl_gguf::Gguf::open(std::path::Path::new(&path)).map_err(|x| Error(format!("{path}: {}", x.0)))?));
    let x = Model::open(f).map_err(e)?;
    let (a, b) = (&m.g, &x.g);
    if !b.std || b.xq || (a.n_layer, a.n_expert, a.n_expert_used, a.n_embd, a.ffn_expert) != (b.n_layer, b.n_expert, b.n_expert_used, b.n_embd, b.ffn_expert) {
        return Err(Error(format!("{path}: another geometry or form than the model's: the gate cannot read its experts")));
    }
    let tok = if gate_near() > 0.0 { Some(nextsycl_tok::Tokenizer::from_gguf(m.file).map_err(Error)?) } else { None };
    log(format!("margin gate {gate}: tokens under it recomputed with the routed experts of {path}"));
    Ok(Some(GateSet { m: x, tok }))
}

/// NS_DS41_PICK_TAP=1: a layer's routing (ids and weights) goes to the tap (a measurement)
fn pick_tap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_PICK_TAP").is_ok_and(|v| v != "0"))
}

fn idx_two_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match env_usize("NS_DS41_IDX_TWO", 196_608) {
        0 => usize::MAX,
        v => v,
    })
}
/// A decode step is running (`step`): the fusions that leave a tapped intermediate stale may go (NS_DS41_FUSE2 bit 8)
static FUSE_LIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// A plain greedy decode token's argmax on the GPU, its logits left there (NS_DS41_GPU_ARGMAX; the lowest index of a tie)
fn gpu_argmax() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_GPU_ARGMAX").is_ok_and(|v| v != "0"))
}
/// NS_DS41_FUSE2: decode's second round of fusions, a bit each (1: the attention output's Q8_1 made by its last launch; 2: the
/// shared expert's swiglu with its down quantization; 4: the routed experts' swiglu with theirs; 8: a layer's closing hc_post
/// with the next layer's first mHC launch); unset or 0: none, 1: all, 0x2 and the like: those bits
fn fuse2(bit: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("NS_DS41_FUSE2") {
        Err(_) => 0,
        Ok(v) => match v.trim() {
            "0" => 0,
            h if h.starts_with("0x") => u32::from_str_radix(&h[2..], 16).unwrap_or(0) & 15,
            _ => 15,
        },
    }) & bit != 0
}
/// Decode's misses copied up as early as each allows (NS_DS41_PIPE_UP, default on): the host tier's before the drive reads
/// are waited for, each file expert's as soon as its own read is in - placement and timing only, the same numbers (1214
/// exact doc3k steady 50.1 -> 49.3 ms a token, long32k 55.0 -> 53.9; 0: after the layer's last read, as before)
fn pipe_up() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_PIPE_UP").as_deref() != Ok("0"))
}
/// Decode's file reads traced per layer (NS_DS41_TRACE_READS=1; NS_PROFILE reports them)
pub fn trace_reads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_TRACE_READS").is_ok_and(|v| v != "0"))
}
/// An expert's copy up in two parts, gate | up then down (NS_DS41_COPY_SPLIT=1): the products of the experts arriving
/// run their gate | up while the downs still copy - the same bytes and products
fn copy_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_COPY_SPLIT").is_ok_and(|v| v != "0"))
}
/// The next layer's guess work right after this layer's products are queued, before the combine (NS_DS41_GUESS_EARLY,
/// default 0: after the combine - measured no gain) - placement and timing only
fn guess_early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_GUESS_EARLY").is_ok_and(|v| v != "0"))
}
/// Decode's Q6_K products that share an input or a quantized row in one launch (ns_ds41_q6k_multi: q_a | kv, o_a's groups,
/// the shared gate | up on the B65's Q6_K layers; default on; NS_DS41_Q6K_MULTI=0: a quantization and a launch each) - the same numbers
fn q6k_multi() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_Q6K_MULTI").map_or(true, |v| v != "0"))
}
/// A measurement (wrong output): a prompt pass's std-form experts are not expanded to fp16 before their GEMMs
/// (NS_DS41_BOUND_NODEQ=1) - the bound of a product straight from the blocks
fn bound_nodeq() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_BOUND_NODEQ").is_ok_and(|v| v != "0"))
}
/// NS_DS41_DEQ_REPEAT=N (a measurement, default 1): a prompt pass's fp16 expansion of each Unsloth-form expert run N times
/// (the same values) - how much of the prompt's time follows the expansion's
fn deq_repeat() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_DEQ_REPEAT", 1).max(1))
}
/// A prompt pass's Unsloth-form experts of at most this many tokens multiplied on XMX straight from their blocks
/// (ns_ds41_std_gemm: no fp16 expansion; the sums in another order than oneMKL's, so the exact card's text changes -
/// NS_DS41_STD_GEMM=N; default 0: none)
fn std_gemm() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_DS41_STD_GEMM", 0))
}
/// Rows of several tokens (verify passes, batches) multiply the std form's experts an entry a column on the split-Q8
/// products, as a one-token pass does (NS_DS41_ROW_EXACT, default on; 0: an entry an expert with all its rows as columns
/// on the float32 kernel - other sums, so drafting changed the text)
fn row_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_ROW_EXACT").map_or(true, |v| v != "0"))
}
fn fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_KV_FUSE").map_or(true, |v| v != "0"))
}
/// Decode's Q8_0 products that share an input or a quantized row in one launch (ns_ds41_q80_multi: q_a | kv, the shared
/// gate | up, o_a's groups; NS_DS41_FUSE=0: a launch each) - the same numbers
fn fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DS41_FUSE").map_or(true, |v| !v.starts_with('0')))
}
/// Decode's attention with q's rotation and att_post in its launches (ns_ds41_attend_dec; NS_DS41_ATT_FUSE=0: apart).
/// Needs the XMX split form (NS_DS41_ATTN_XMX / NS_DS41_ATTN_SPLIT not 0)
fn att_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = |k: &str| std::env::var(k).map_or(true, |v| !v.starts_with('0'));
        on("NS_DS41_ATT_FUSE") && on("NS_DS41_ATTN_XMX") && on("NS_DS41_ATTN_SPLIT")
    })
}
/// The fused chains that end in the simulation (kv_post, att_post): not without it
fn kv_fused() -> bool {
    fused() && crate::ops::qsim_on()
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    #[test]
    fn top_two_finds_the_gap_wherever_the_best_lies() {
        assert_eq!(top_two(&[1.0, 3.0, 2.5]), (1, 0.5));
        assert_eq!(top_two(&[3.0, 1.0, 2.0]), (0, 1.0));
        assert_eq!(top_two(&[1.0, 2.0, 3.0]), (2, 1.0));
    }

    #[test]
    fn commit_is_the_sampler_with_the_option_off() {
        let mut calls = 0;
        let mut smp = |_: &[f32]| { calls += 1; 7u32 };
        assert_eq!(commit(&mut smp, &[0.0, 1.0], false), 7);
        assert_eq!(commit(&mut smp, &[0.0, 1.0], true), 1);
        assert_eq!(calls, 1);
    }

    #[test]
    fn substitutes_keep_the_best_and_only_replace_the_missing() {
        // experts 0..6, best first: 1 and 3 are not here
        let here = |x: usize| x != 1 && x != 3;
        let sel = [(0, 0.5), (1, 0.3), (2, 0.1), (3, 0.1)];
        let ranked = [0, 1, 2, 3, 4, 5];
        assert_eq!(substitute_row(&sel, &ranked, here, 0), (vec![(0, 0.5), (4, 0.3), (2, 0.1), (5, 0.1)], 2));
        // the two best stay as routed, missing or not
        assert_eq!(substitute_row(&sel, &ranked, here, 2), (vec![(0, 0.5), (1, 0.3), (2, 0.1), (4, 0.1)], 1));
        // all here: nothing changes
        assert_eq!(substitute_row(&sel, &ranked, |_| true, 0), (sel.to_vec(), 0));
        // no substitute left: the missing one stays
        assert_eq!(substitute_row(&[(1, 1.0)], &[1], here, 0), (vec![(1, 1.0)], 0));
    }

    #[test]
    fn the_gate_off_never_fires_and_infinite_always() {
        let row = [0.0, 0.0];
        assert!(!gate_fires(&row, 0.0));
        assert!(gate_fires(&row, 0.45));
        assert!(!gate_fires(&[5.0, 0.0], 0.45));
        assert!(gate_fires(&[5.0, 0.0], f32::INFINITY));
    }

    #[test]
    fn the_near_tie_rule_never_keeps_digits_or_operators() {
        assert!("x1".chars().any(digit_or_operator));
        assert!(" +".chars().any(digit_or_operator));
        assert!(!" word".chars().any(digit_or_operator));
    }
}

/// The expert readers' slot lifetimes (review of 40224db9): latches, no timing
#[cfg(test)]
mod reader_tests {
    use super::*;
    use std::sync::{Condvar, Mutex};

    /// A gate a reader thread waits at until opened
    #[derive(Default)]
    struct Latch {
        open: Mutex<bool>,
        cv: Condvar,
    }
    impl Latch {
        fn wait(&self) {
            let mut g = self.open.lock().unwrap();
            while !*g {
                g = self.cv.wait(g).unwrap();
            }
        }
        fn release(&self) {
            *self.open.lock().unwrap() = true;
            self.cv.notify_all();
        }
    }

    /// A file of 4 regions of 4 KiB, region r filled with byte r + 1
    fn regions(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("ds41-{name}-{}.bin", std::process::id()));
        let mut v = Vec::new();
        for r in 0..4u8 {
            v.extend(std::iter::repeat_n(r + 1, 4096));
        }
        std::fs::write(&p, v).unwrap();
        p
    }
    /// A read of region `region` into `dst` (the test reads dst only after the read has ended)
    fn seg(region: u64, dst: &mut [u8]) -> Seg {
        (0, region * 4096, 4096, dst.as_mut_ptr() as usize, 1)
    }

    /// Finding 1: an unused read for a later layer (queued behind urgent reads) must not land after a newer read into the
    /// same slot. One reader thread held at a blocker; slot 0 gets A (later, unused), then B (urgent) through
    /// submit_slot_reads: B's bytes must be the slot's when both have ended
    #[test]
    fn an_unused_later_read_never_lands_over_a_newer_one() {
        let path = regions("unused");
        let gate = Arc::new(Latch::default());
        let mut scratch = vec![0u8; 4096];
        let mut slot = vec![0u8; 4096];
        let (sp, gt) = (scratch.as_mut_ptr() as usize, gate.clone());
        let hook: RHook = Arc::new(move |s: Seg| if s.3 == sp { gt.wait() });
        let rd = FileReader::with_hook(std::slice::from_ref(&path), 1, Some(hook)).unwrap();
        // the blocker: the one thread holds it until the gate opens
        let x = Arc::new(RDone::new(1));
        rd.send_all(vec![seg(0, &mut scratch)], &x, false, false).unwrap();
        let mut rds: Vec<Option<Arc<RDone>>> = vec![None, None];
        // A: the next layer's guess into slot 0, queued behind the urgent reads, never used
        let a = submit_slot_reads(&rd, &mut rds, vec![(0, vec![seg(1, &mut slot)])], true).unwrap().remove(0);
        // B: a layer's own read into the same slot (urgent: ahead of A in the queue)
        let b = submit_slot_reads(&rd, &mut rds, vec![(0, vec![seg(2, &mut slot)])], false).unwrap().remove(0);
        gate.release();
        b.wait().unwrap();
        let _ = a.wait();
        x.wait().unwrap();
        assert!(slot.iter().all(|&v| v == 3), "slot 0 holds region {} - the unused read landed after the newer one", slot[0] as i32 - 1);
        assert!(a.wait().is_err(), "the unused read was given up, not read");
        drop(rd);
        let _ = std::fs::remove_file(&path);
    }

    /// Finding 1, a read under way: idle_first prefers another slot, and claiming the busy one returns only after the read
    /// in it has ended (its bytes then never change)
    #[test]
    fn a_busy_slot_is_avoided_and_claimed_only_after_its_read() {
        let path = regions("busy");
        let gate = Arc::new(Latch::default());
        let mut slot = vec![0u8; 4096];
        let (sp, gt) = (slot.as_mut_ptr() as usize, gate.clone());
        let started = Arc::new(Latch::default());
        let st = started.clone();
        let hook: RHook = Arc::new(move |s: Seg| if s.3 == sp { st.release(); gt.wait() });
        let rd = FileReader::with_hook(std::slice::from_ref(&path), 2, Some(hook)).unwrap();
        let mut rds: Vec<Option<Arc<RDone>>> = vec![None, None];
        let a = submit_slot_reads(&rd, &mut rds, vec![(0, vec![seg(1, &mut slot)])], true).unwrap().remove(0);
        started.wait();
        // A is being read: slot 1 first
        assert_eq!(idle_first(&rds, 0..2), vec![1, 0]);
        // claiming slot 0 waits for A's part under way: on another thread, the gate opened meanwhile
        let a2 = a.clone();
        let mut rds2 = rds.clone();
        let t = std::thread::spawn(move || {
            claim_slot(&mut rds2, 0);
            a2.is_done()
        });
        gate.release();
        assert!(t.join().unwrap(), "claim_slot returned while the read in the slot was still writing it");
        assert!(slot.iter().all(|&v| v == 2));
        a.wait().unwrap();
        drop(rd);
        let _ = std::fs::remove_file(&path);
    }

    /// Finding 2: dropping the readers with one read under way and one queued waits for the first (its bytes complete when
    /// drop returns), ends the queued one with an error (no waiter stranded) and leaves no thread behind
    #[test]
    fn dropping_the_readers_joins_them_and_fails_the_queued() {
        let path = regions("drop");
        let gate = Arc::new(Latch::default());
        let started = Arc::new(Latch::default());
        let mut a_buf = vec![0u8; 4096];
        let mut b_buf = vec![0u8; 4096];
        let (ap, gt, st) = (a_buf.as_mut_ptr() as usize, gate.clone(), started.clone());
        let hook: RHook = Arc::new(move |s: Seg| if s.3 == ap { st.release(); gt.wait() });
        let rd = FileReader::with_hook(std::slice::from_ref(&path), 1, Some(hook)).unwrap();
        let q = rd.q.clone();
        let a = Arc::new(RDone::new(1));
        rd.send_all(vec![seg(1, &mut a_buf)], &a, false, false).unwrap();
        let b = Arc::new(RDone::new(1));
        rd.send_all(vec![seg(2, &mut b_buf)], &b, false, false).unwrap();
        started.wait();
        // the drop on another thread (it waits for A, held at the gate); B's waiter released by the drop, before A ends
        let t = std::thread::spawn(move || drop(rd));
        assert!(b.wait().is_err(), "the queued read was not ended by the drop");
        assert!(!a.is_done());
        gate.release();
        t.join().unwrap();
        // the drop returned: A's read is complete, every thread gone (only this test holds the queue)
        assert!(a.is_done());
        a.wait().unwrap();
        assert!(a_buf.iter().all(|&v| v == 2));
        assert!(b_buf.iter().all(|&v| v == 0), "the queued read wrote after the drop");
        assert_eq!(Arc::strong_count(&q), 1, "a reader thread outlived the drop");
        let _ = std::fs::remove_file(&path);
    }

    /// A send after the readers ended fails and still ends every part of its expert (a waiter is not stranded)
    #[test]
    fn a_failed_submission_resolves_every_part() {
        let path = regions("closed");
        let rd = FileReader::new(std::slice::from_ref(&path), 1).unwrap();
        rd.q.jobs.lock().unwrap().2 = true;
        let mut buf = vec![0u8; 3 * 4096];
        let d = Arc::new(RDone::new(3));
        let segs = (0..3).map(|i| (0, i * 4096, 4096, buf.as_mut_ptr() as usize + i as usize * 4096, 1)).collect();
        assert!(rd.send_all(segs, &d, false, false).is_err());
        assert!(d.is_done());
        assert!(d.wait().is_err());
        drop(rd);
        let _ = std::fs::remove_file(&path);
    }
}

/// The expert store's swap under a full host tier (review of 40224db9, finding 3): swap_in's bookkeeping in order, with
/// the victim chosen by host_victim after ensure's protect_sources
#[cfg(test)]
mod store_tests {
    use super::*;

    struct Places {
        loc: HashMap<(u64, u64), Loc>,
        vowner: Vec<Option<(u64, u64)>>,
        rowner: Vec<Option<(u64, u64)>>,
        rused: Vec<u64>,
        rfree: Vec<usize>,
        /// what each host slot's bytes are (the copies' effect), and each VRAM slot's
        rbytes: Vec<Option<(u64, u64)>>,
        vbytes: Vec<Option<(u64, u64)>>,
    }
    impl Places {
        /// swap_in(key, VRAM slot s), its map updates and copies in its order: the slot's expert down to host_slot's
        /// pick (a free one, else host_victim's), then the wanted one up from where it was
        fn swap_in(&mut self, key: (u64, u64), s: usize, tick: u64) {
            let from = self.loc.get(&key).copied();
            if let Some(v) = self.vowner[s].take() {
                self.loc.remove(&v);
                let f = self.rfree.pop().or_else(|| {
                    let f = host_victim(&self.rowner, &self.rused, tick)?;
                    let w = self.rowner[f].take().unwrap();
                    self.loc.remove(&w);
                    Some(f)
                });
                if let Some(f) = f {
                    // the copy down
                    self.rbytes[f] = self.vbytes[s];
                    self.loc.insert(v, Loc::R(f));
                    self.rowner[f] = Some(v);
                    self.rused[f] = tick;
                }
            }
            match from {
                Some(Loc::R(r)) => {
                    // the copy up (queued after the copy down: it reads what the slot holds then)
                    self.vbytes[s] = self.rbytes[r];
                    self.rfree.push(r);
                    self.rowner[r] = None;
                }
                _ => self.vbytes[s] = Some(key),
            }
            self.vowner[s] = Some(key);
            self.loc.insert(key, Loc::V(s));
        }
    }

    /// One VRAM slot (expert V), a full host tier of two (the wanted expert E the least recently used, W after it), no
    /// spare slots: promoting E must leave E's bytes in VRAM and the places a bijection
    #[test]
    fn a_promotion_never_moves_its_victim_into_its_own_source() {
        let (e, w, v) = ((3, 10), (3, 11), (3, 12));
        let mut p = Places {
            loc: HashMap::from([(e, Loc::R(0)), (w, Loc::R(1)), (v, Loc::V(0))]),
            vowner: vec![Some(v)],
            rowner: vec![Some(e), Some(w)],
            rused: vec![1, 5],
            rfree: vec![],
            rbytes: vec![Some(e), Some(w)],
            vbytes: vec![Some(v)],
        };
        places_ok(&p.loc, &p.vowner, &p.rowner, &p.rfree).unwrap();
        let tick = 6;
        // ensure_in's first step for a decode layer wanting E
        protect_sources(&p.loc, &mut p.rused, 3, &[e.1], tick);
        p.swap_in(e, 0, tick);
        assert_eq!(p.vbytes[0], Some(e), "the VRAM slot got another expert's bytes");
        places_ok(&p.loc, &p.vowner, &p.rowner, &p.rfree).unwrap();
        // V moved down into W's slot, W given back to the file, E's old slot free
        assert!(matches!(p.loc.get(&v), Some(Loc::R(1))));
        assert!(!p.loc.contains_key(&w));
        assert_eq!(p.rfree, vec![0]);
    }

    /// Two promotions in one call (swap_pipelined's host tier first): the second's source is protected from the first's
    /// copy down too
    #[test]
    fn a_later_promotion_s_source_is_protected_too() {
        let (e1, e2, v1, v2) = ((4, 1), (4, 2), (4, 3), (4, 4));
        let mut p = Places {
            loc: HashMap::from([(e1, Loc::R(1)), (e2, Loc::R(0)), (v1, Loc::V(0)), (v2, Loc::V(1))]),
            vowner: vec![Some(v1), Some(v2)],
            rowner: vec![Some(e2), Some(e1)],
            rused: vec![0, 0],
            rfree: vec![],
            rbytes: vec![Some(e2), Some(e1)],
            vbytes: vec![Some(v1), Some(v2)],
        };
        let tick = 2;
        protect_sources(&p.loc, &mut p.rused, 4, &[e1.1, e2.1], tick);
        p.swap_in(e1, 0, tick);
        p.swap_in(e2, 1, tick);
        assert_eq!(p.vbytes, vec![Some(e1), Some(e2)]);
        places_ok(&p.loc, &p.vowner, &p.rowner, &p.rfree).unwrap();
    }

    #[test]
    fn places_ok_finds_a_broken_bijection() {
        let k = (1, 1);
        assert!(places_ok(&HashMap::from([(k, Loc::R(0))]), &[], &[None], &[]).is_err());
        assert!(places_ok(&HashMap::from([(k, Loc::R(0))]), &[], &[Some(k)], &[0]).is_err());
        assert!(places_ok(&HashMap::new(), &[Some(k)], &[None], &[]).is_err());
        assert!(places_ok(&HashMap::new(), &[], &[None, None], &[1, 1]).is_err());
        assert!(places_ok(&HashMap::from([(k, Loc::V(0))]), &[Some(k)], &[None], &[0]).is_ok());
    }
}

/// A failed step's staging slots (review of 40224db9, finding 4)
#[cfg(test)]
mod held_tests {
    use super::*;

    /// A step holds three slots (two staged reads, one read ahead taken); its first expert is copied up (swap_in frees its
    /// slot), the second read fails: release_held gives back the rest, and a retry finds the whole pool
    #[test]
    fn a_failed_read_gives_its_slots_back() {
        let mut held = vec![false; STAGE];
        let step: Vec<usize> = vec![3, 4, 9];
        for &k in &step {
            held[k] = true;
        }
        // the first expert's copy up queued
        held[3] = false;
        // the second's read failed: the step ends
        release_held(&mut held, step.iter().copied());
        assert_eq!(held.iter().filter(|h| !**h).count(), STAGE);
        // the same failure ten times over: nothing accumulates
        for _ in 0..10 {
            for &k in &step {
                held[k] = true;
            }
            release_held(&mut held, step.iter().copied());
        }
        assert!(held.iter().all(|h| !h));
    }
}
