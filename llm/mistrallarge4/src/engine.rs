//! Mistral-Large-4 (`mistral-large4`, llama.cpp's src/models/mistral-large4.cpp): 72 pre-norm layers of MLA without a
//! query rank (a 6,144 -> 64 x 128 query, a 512 latent; 54 layers rotate 64 of each head with learned frequency
//! factors under YaRN, the other 18 - every fourth - are NoPE, and nine of those read layer 35's latent cache instead of
//! writing their own), the query scaled a head by scalable softmax's s * log(pos + 1) + b, and DeepSeek-V3.2's
//! lightning indexer (DSA) choosing the 2,048 positions a row attends past that many: 44 layers own an indexer, the
//! rest reuse the selection of the one before. The feed-forward is a dense SwiGLU of 24,576 (layer 0) or 4 of 128
//! experts of 6,144 (softmax router, the weights renormalized) plus a shared expert; the logits are soft-capped at 30.
//!
//! Float32 activations; decode-width products straight from the stored blocks (mmvq; IQ1_S by the deepseek2 engine's
//! kernel), wider passes expand to half on the GPU and multiply by oneMKL. The dense weights (~19 GiB) stay on the cards
//! (the layers split over them, the hidden state hops at the boundary). The routed experts (~224 GiB in unsloth's
//! UD-IQ1_M) do not fit: each card keeps what its VRAM and its share of the pinned host budget hold (the hottest by the
//! expert profile), a warm tier sits in the page cache, the rest are read from the file for the pass - O_DIRECT, many
//! reads in flight, into pinned staging the copy lane moves into VRAM while the GPU works on the experts it already has
//! (ling3's store, minimaxm3's design).
//!
//! ```text
//!   x = embed(tokens)
//!   per layer:  h = x + attn(attn_norm(x));  x = h + ffn(ffn_norm(h))
//!   logits = 30 tanh(output(output_norm(x)) / 30)
//! ```
//!
//! Not run yet on a GPU (2026-12-05): docs/ports/mistral-large-4.md lists what the first run checks.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{Arena, DevBuf, Gpu, HostBuf};
use nextsycl_gguf::{GType, Gguf};
use nextsycl_llm::{Error, ExpertStats, GpuInfo, Result, Sampler, Tap};

use crate::ffi;
use crate::model::{yarn_corr_dims, yarn_mscale, Geometry};
use crate::plan;
use crate::store::{self, join_all, mem_available, spawn_reads, Reader, Reads, Src};

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// Tokens a prompt pass takes when NS_ML4_CHUNK says (else the plan's: plan::pick_chunk)
fn chunk_env() -> Option<usize> {
    std::env::var("NS_ML4_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|v: &usize| *v > 0)
}

/// The prompt arena of a chunk: the plan's (plan::arena_bytes), or NS_ML4_ARENA_GIB (a measurement of what a pass takes)
fn arena_for(chunk: usize) -> usize {
    env_f64("NS_ML4_ARENA_GIB").map_or_else(|| plan::arena_bytes(chunk), |g| (g * GIB as f64) as usize)
}

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|v| v.parse::<f64>().ok())
}

fn env_usize(name: &str, d: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

const GIB: usize = 1 << 30;

/// pinned host memory and device memory for experts are taken in slabs of this many bytes
const SLAB: usize = 1 << 30;
/// Experts a wave of file reads holds (two waves are in the staging ring: one read while the other computes)
const WAVE: usize = 8;
/// VRAM slots a copied expert lands in (the copy lane runs up to LA experts ahead of the products)
const NX: usize = 4;
const LA: usize = 2;
/// The scratch of decode passes (rows < 8)
const DECODE_ARENA: usize = 256 << 20;
/// Pinned host memory for experts by default, at most
const PIN_DEFAULT_GIB: usize = 40;
/// Reads in flight while a card's experts are placed at load
const LOAD_THREADS: usize = 12;

/// Which copy lane (0, 1, or 2 = alternating) the expert copies use (NS_ML4_LANE)
fn copy_lane() -> i32 {
    std::env::var("NS_ML4_LANE").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(0, 2)
}

/// NS_ML4_DYNAMIC=0: the experts stay where the load put them (default: decode keeps each layer's most recently used in VRAM)
fn dynamic() -> bool {
    std::env::var("NS_ML4_DYNAMIC").map_or(true, |v| v != "0")
}

/// VRAM places a layer keeps empty for experts coming in (NS_ML4_FREE, default 2)
fn free_places() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize("NS_ML4_FREE", 2).clamp(1, 16))
}

/// NS_ML4_DSA=0: every row attends to all its positions (the indexer's keys are still kept); default: past the file's
/// top_k positions a row attends to the indexer's selection, as llama.cpp runs it
fn dsa_on() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_ML4_DSA").map_or(true, |v| v != "0"))
}

/// NS_ML4_FUSE=0: decode's shared expert and layer 0's FFN as the plain launches (gate, up, SwiGLU, quantize, down); by
/// default, with the silo, gate | up in one launch over one quantized input and SwiGLU with its own quantization
/// (docs/strategy.md 3.4a: bit for bit the plain launches)
fn fuse_on() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_ML4_FUSE").map_or(true, |v| v != "0"))
}

/// NS_ML4_SILO_ROUTE=0: the router's logits read back and routed on the host; by default, with the silo, routed on the card
/// (a sub-group a row) and only the picks and their weights read back
fn silo_route_on() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_ML4_SILO_ROUTE").map_or(true, |v| v != "0"))
}

/// NS_ML4_ATTEND=direct: decode's attention in the plain kernel (a work-group a head, each re-reading the whole cache:
/// ~2.5 ms a layer at 2K positions); by default the prompt path's GEMMs, a row at a time (the 64 heads one product)
fn attend_direct() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_ML4_ATTEND").is_ok_and(|v| v == "direct"))
}

/// NS_ML4_COLD_SKIP=W (APPROXIMATE; default 0 = never): one-token passes leave out a routed expert that is in neither
/// VRAM nor pinned memory when its routing weight (renormalized over the 4) is under W - deepseek41's -fast lever
fn cold_skip() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_ML4_COLD_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}
/// NS_ML4_COLD_SKIP_PROMPT=W (APPROXIMATE; default 0 = never): a prompt pass (more than one row) leaves out a routed expert
/// that is in neither VRAM nor pinned memory when at most NS_ML4_COLD_SKIP_PROMPT_MAX (default 8) of the pass's tokens
/// picked it, each with a routing weight under W - a few tokens' small shares against a ~25 MiB read (deepseek41's
/// NS_DS41_COLD_SKIP_PROMPT). A short prompt otherwise reads ~65% of every layer's experts (~15 s at 33 tokens)
fn cold_skip_prompt() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_ML4_COLD_SKIP_PROMPT").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}
fn cold_skip_prompt_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_ML4_COLD_SKIP_PROMPT_MAX", 8))
}
/// ... and the kept experts' weights scaled up by the left-out share (NS_ML4_COLD_RENORM=1; default 0; one-token passes)
fn cold_renorm() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_ML4_COLD_RENORM").is_ok_and(|v| v == "1"))
}

/// Slots of a card's staging for experts read ahead of the layer that will use them
const PF_SLOTS: usize = 24;

/// NS_ML4_AHEAD=K: one-token passes guess the next layer's routing on the card (its norm and router on this layer's
/// residual, read back with this layer's router) and start reading the best K guessed experts that are in the file;
/// 0: none
fn ahead() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize("NS_ML4_AHEAD", AHEAD_DEFAULT).min(PF_SLOTS / 2))
}
/// Off by default: here the drive is the step's limit (~74 file experts a token), and a guess's misses take its bandwidth -
/// hardac1 prose, 256 tokens, the same text: K 0 tg 1.44, K 4 1.35 (7,096 of 18,765 guessed reads unused), K 8 0.71
/// (36,885 of 52,180; and past `used` the router goes back to the host). ling3 gained with K 8 because 90% of its
/// experts were on the cards and the drive had room.
const AHEAD_DEFAULT: usize = 0;

/// NS_ML4_AHEAD_CONF=W: a guessed expert is read ahead only when its guessed routing weight (over the layer's `used` picks)
/// is at least W (default 0: every one of the best K); NS_ML4_AHEAD_MARGIN=M: and it leads the next guessed pick by at
/// least M (default 0)
fn ahead_gate() -> (f32, f32) {
    static G: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    *G.get_or_init(|| (env_f64("NS_ML4_AHEAD_CONF").unwrap_or(0.0) as f32, env_f64("NS_ML4_AHEAD_MARGIN").unwrap_or(0.0) as f32))
}

/// NS_ML4_AHEAD_AUTO=P: read-ahead switches itself off for AHEAD_PAUSE layer passes when, over a window of AHEAD_WINDOW
/// guessed experts, fewer than P percent were used by their layer (default 75; 0: never)
fn ahead_auto() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize("NS_ML4_AHEAD_AUTO", 75))
}
/// NS_ML4_AHEAD_SRC=sh: the guess made from this layer's residual plus its shared expert's output (read back after the
/// shared expert ran, a second round trip) instead of the residual alone (default `res`)
fn ahead_src_sh() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_ML4_AHEAD_SRC").is_ok_and(|v| v == "sh"))
}
/// NS_ML4_PIECE_COPY=1: a file-read expert's pieces are copied into VRAM each as it lands, not the whole expert after
/// its last piece (the copy then runs beside the drive, and the products wait only for the last piece's copy)
fn piece_copy() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_ML4_PIECE_COPY").is_ok_and(|v| v == "1"))
}
/// NS_ML4_AHEAD_DEFER=0: a layer's guesses for the next one are read at once (behind its own reads); by default once its
/// own reads are in, when the drive would go idle
fn ahead_defer() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_ML4_AHEAD_DEFER").map_or(true, |v| v != "0"))
}
/// NS_ML4_AHEAD_DRY=1 (measurement): the guesses are made (and logged with NS_ML4_AHEAD_LOG) but nothing is read
fn ahead_dry() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_ML4_AHEAD_DRY").is_ok_and(|v| v == "1"))
}
const AHEAD_WINDOW: u64 = 128;
const AHEAD_PAUSE: i64 = 71 * 16;

/// Experts being read ahead on a card: (layer, expert) -> (slot, its reads); the free slots
#[derive(Default)]
struct PfState {
    free: Vec<usize>,
    map: HashMap<(usize, usize), (usize, Reads)>,
    /// guesses dropped (cancelled) whose pieces may still be in flight: (slot, reads)
    dead: Vec<(usize, Reads)>,
}

/// NS_ML4_PROFILE_PROMPTS=1: prompt passes count toward the expert profile too (by default only decode's requests do)
fn profile_prompts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_ML4_PROFILE_PROMPTS").is_ok_and(|v| v == "1"))
}

/// A matrix [rows (outputs), cols (inputs)] in its stored blocks (or float32), on the GPU
pub struct Mat {
    pub buf: DevBuf,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
}

/// One layer's routed experts in the file: [experts][rows][cols] in `ty`
struct Experts {
    ty: GType,
    rows: usize,
    cols: usize,
    /// bytes an expert takes
    stride: usize,
    shard: usize,
    offset: u64,
}

impl Experts {
    /// the room a matrix takes in a slot (256-byte aligned)
    fn slot_bytes(&self) -> usize {
        self.stride.next_multiple_of(256)
    }
}

struct Dense {
    gate: Mat,
    up: Mat,
    down: Mat,
}

struct Moe {
    router: Mat,
    gate: Experts,
    up: Experts,
    down: Experts,
    shared: Dense,
    /// experts kept in the page cache (the warm tier)
    warm: Vec<bool>,
}

impl Moe {
    /// NS_ML4_DIRECT_ZC's layout applies: every expert's matrices start at the same place in a 4 KiB page (strides of whole pages)
    fn paged(&self) -> bool {
        store::direct_zc() && [&self.gate, &self.up, &self.down].iter().all(|w| w.stride.is_multiple_of(4096))
    }
    /// where the gate matrix starts in a slot: 0, or (`paged`) its file offset's place in a page
    fn off_gate(&self) -> usize {
        if self.paged() { (self.gate.offset % 4096) as usize } else { 0 }
    }
    /// an expert's slot: [gate | up | down], each 256-aligned: (offset of up, offset of down, total bytes). `paged`: each
    /// matrix at its file offset's place in a page, a matrix's last page and the next one's first apart, the total whole
    /// pages - an O_DIRECT read of the file's pages lands in place without touching another matrix
    fn layout(&self) -> (usize, usize, usize) {
        if self.paged() {
            let w = [&self.gate, &self.up, &self.down].map(|w| (w.offset, w.stride));
            let (_, u0, d0, total) = paged_layout(w);
            return (u0, d0, total);
        }
        let off_up = self.gate.slot_bytes();
        let off_down = off_up + self.up.slot_bytes();
        (off_up, off_down, off_down + self.down.slot_bytes())
    }
    fn src(&self, ex: usize) -> Src {
        let (u, d, _) = self.layout();
        let m = |w: &Experts, at: usize| (w.shard, w.offset + (ex * w.stride) as u64, w.stride, at);
        Src { mats: [m(&self.gate, self.off_gate()), m(&self.up, u), m(&self.down, d)], cached: self.warm[ex], pad: self.paged() }
    }
}

/// NS_ML4_DIRECT_ZC's slot layout of three matrices (file offset, bytes): each at its file offset's place in a 4 KiB page,
/// a page boundary between one's last page and the next one's first; (gate, up, down, total) - the total whole pages
fn paged_layout(w: [(u64, usize); 3]) -> (usize, usize, usize, usize) {
    let pg = |x: usize| x.next_multiple_of(4096);
    let r = |i: usize| (w[i].0 % 4096) as usize;
    let g0 = r(0);
    let u0 = pg(g0 + w[0].1) + r(1);
    let d0 = pg(u0 + w[1].1) + r(2);
    (g0, u0, d0, pg(d0 + w[2].1))
}

enum Ffn {
    Dense(Dense),
    Moe(Box<Moe>),
}

/// A full layer's DSA lightning indexer
struct Indexer {
    q_norm: (DevBuf, DevBuf),
    qb: Mat,
    k: Mat,
    k_norm: (DevBuf, DevBuf),
    /// the head weights [n_embd -> heads], float32
    proj: Mat,
    /// scalable softmax's per-head scale and bias
    ssmax: (DevBuf, DevBuf),
}

/// A layer's MLA weights
struct Mla {
    q: Mat,
    /// scalable softmax's per-head scale and bias
    ssmax: (DevBuf, DevBuf),
    /// kv_a and its norm (a layer that writes its own latent cache)
    kva: Option<(Mat, DevBuf)>,
    /// k_b [H][latent][nope] and v_b [H][value][latent], fp16
    kb: DevBuf,
    vb: DevBuf,
    o: Mat,
    idx: Option<Box<Indexer>>,
}

struct Layer {
    attn_norm: DevBuf,
    attn: Mla,
    ffn_norm: DevBuf,
    ffn: Ffn,
}

/// An expert's [gate | up | down] bytes where a kernel reads them: VRAM, or pinned host memory
struct Resident {
    buf: DevBuf,
    vram: bool,
}

/// One place for an expert's bytes on a card (VRAM or pinned host memory), and whose they are now
struct CSlot {
    buf: DevBuf,
    vram: bool,
    occ: Option<usize>,
    stamp: u64,
    /// the ticket of the copy last queued onto or out of this place (-1: none)
    ready: i64,
}

/// A layer's places and where each expert is: the decode passes keep the most recently used in VRAM, the next in
/// pinned memory, the rest in the file
struct LayerCache {
    slots: Vec<CSlot>,
    of: Vec<Option<usize>>,
    clock: u64,
}

/// One GPU: its layers, scratch, the experts it keeps and the ring its file reads land in
struct Card {
    gpu: Arc<Gpu>,
    arena_small: Box<Arena>,
    arena_big: Mutex<Option<Box<Arena>>>,
    cur_arena: std::sync::atomic::AtomicPtr<Arena>,
    arena_bytes: usize,
    /// the prompt arena's most used and the requests it could not hold (their own allocations), over the prompt passes
    arena_peak: AtomicUsize,
    arena_spills: AtomicUsize,
    /// while decoding: the slab of the extra expert places, and how many places a layer had without it
    extra: Mutex<Option<(DevBuf, Vec<usize>)>>,
    layers: std::ops::Range<usize>,
    /// [layer - first][expert]: the load's table
    res: Vec<Vec<Option<Resident>>>,
    cache: Vec<Mutex<LayerCache>>,
    /// staging ring for streamed experts: 2 waves of WAVE slots of `slot` bytes (pinned)
    stage: HostBuf,
    slot: usize,
    /// VRAM scratch of NX slots a copied expert runs from when its layer has no empty place
    xfer: DevBuf,
    /// tickets of the last layer's copies that read the xfer slots
    xdeps: Mutex<Vec<i64>>,
    /// experts read ahead into the stage's slots past the ring (NS_ML4_AHEAD)
    pfs: Mutex<PfState>,
    /// two hidden states: one token's layers take turns writing one and reading the other
    flip: [DevBuf; 2],
    /// the RoPE frequency factors (rope_freqs.weight, shared by every layer)
    ff: DevBuf,
    _vram: Vec<DevBuf>,
    _host: Vec<HostBuf>,
    /// bytes of experts resident in VRAM and in pinned memory
    kept: (usize, usize),
}

impl Card {
    fn ar(&self) -> &Arena {
        // SAFETY: the pointer is arena_small's or the boxed arena_big's; it changes only between passes (use_arena, under the work lock).
        unsafe { &*self.cur_arena.load(Relaxed) }
    }
}

/// A layer's state in a conversation: its latent cache [position][latent + rotated] fp16 (a layer that writes its own)
/// and its indexer's keys [position][indexer head] fp16 (a full-indexer layer)
struct LState {
    c: Option<DevBuf>,
    ik: Option<DevBuf>,
}

/// A conversation: each layer's state
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    st: Vec<LState>,
    last_rows: usize,
}

pub struct Checkpoint {
    pub pos: usize,
    pub bytes: usize,
    /// each layer's caches' first `pos` rows (the latent cache, then the indexer's keys, those the layer has)
    parts: Vec<Vec<u8>>,
}

const MAGIC: &[u8; 8] = b"ML4CK001";

impl Checkpoint {
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        w.write_all(&(self.pos as u64).to_le_bytes())?;
        w.write_all(&(self.parts.len() as u64).to_le_bytes())?;
        for p in &self.parts {
            w.write_all(&(p.len() as u64).to_le_bytes())?;
            w.write_all(p)?;
        }
        Ok(())
    }
    pub fn read_from(r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(bad("not a mistrallarge4 checkpoint"));
        }
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let pos = u64::from_le_bytes(b8) as usize;
        r.read_exact(&mut b8)?;
        let n = u64::from_le_bytes(b8) as usize;
        if n > 4096 {
            return Err(bad("too many parts"));
        }
        let mut parts = Vec::with_capacity(n);
        let mut bytes = 0;
        for _ in 0..n {
            r.read_exact(&mut b8)?;
            let len = u64::from_le_bytes(b8) as usize;
            if len > 64 << 30 {
                return Err(bad("a part too large"));
            }
            let mut p = vec![0u8; len];
            r.read_exact(&mut p)?;
            bytes += len;
            parts.push(p);
        }
        Ok(Checkpoint { pos, bytes, parts })
    }
}

/// Generation from a prompt: either the logits to draw the first token from, or a token committed but not fed
pub struct Decoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    pub drafted: u64,
    pub accepted: u64,
}

impl Decoder {
    pub fn new(logits: Vec<f32>) -> Decoder {
        Decoder { logits: Some(logits), next: None, drafted: 0, accepted: 0 }
    }
    pub fn after(next: u32) -> Decoder {
        Decoder { logits: None, next: Some(next), drafted: 0, accepted: 0 }
    }
    pub fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
}

/// Counters of the expert store since load
#[derive(Default)]
struct Counts {
    vram: AtomicU64,
    pinned: AtomicU64,
    file: AtomicU64,
    promoted: AtomicU64,
    /// a decode's file reads by the wait for them: under 1 ms, under 2 ms, longer
    read_wait: [AtomicU64; 3],
    /// one-token passes, per card: experts from VRAM, pinned memory and the file
    card_uses: [[AtomicU64; 3]; 2],
    rb_ns: AtomicU64,
    join_ns: AtomicU64,
    /// NS_PROFILE=1: per layer, one-token passes' file bytes read, the nanoseconds from the first read's issue to the last one's end, and the passes that read
    rd: Mutex<Vec<(u64, u64, u64)>>,
    /// experts read ahead, those of them their layer used, and the file experts one-token passes needed (the guess's target)
    ahead: AtomicU64,
    ahead_used: AtomicU64,
    ahead_wanted: AtomicU64,
    /// one-token passes' layers by file misses: 0, 1-2, 3-4, 5-8, 9 and more
    miss_hist: [AtomicU64; 5],
    /// the auto-off's window: experts guessed and used since it opened, and the layer passes left of a pause
    aw_guessed: AtomicU64,
    aw_used: AtomicU64,
    aw_pause: std::sync::atomic::AtomicI64,
    /// passes paused by the auto-off, in all
    aw_paused: AtomicU64,
    /// file-tier experts one-token passes left out (NS_ML4_COLD_SKIP)
    cold_skipped: AtomicU64,
    /// ... and prompt passes (NS_ML4_COLD_SKIP_PROMPT)
    cold_skipped_prompt: AtomicU64,
}

const NCAT: usize = 7;
const CATS: [&str; NCAT] = ["attn proj", "attend/index", "route", "expert read wait", "expert products", "shared/dense", "other"];

/// A tensor read from the file a row at a time (the token embedding)
struct ConstTensor {
    name: String,
    ty: GType,
    cols: usize,
}

/// The indexer's selection of a pass: bits [rows][nw] (bit j of row t: position j attended); shared by the layers
/// after a full-indexer layer up to the next one
struct Sel {
    bits: DevBuf,
    nw: usize,
}

/// The RoPE settings every rotation of this model takes (YaRN with the file's factors)
#[derive(Clone, Copy)]
struct Rope {
    base: f32,
    freq_scale: f32,
    ext: f32,
    mscale: f32,
    corr: (f32, f32),
}

pub struct MistralLarge4<'g> {
    file: &'g Gguf,
    cards: Vec<Card>,
    /// the card each layer runs on
    owner: Vec<usize>,
    k: &'static ffi::Api,
    pub g: Geometry,
    layers: Vec<Layer>,
    out_norm: DevBuf,
    embd: ConstTensor,
    head: Mat,
    rope: Rope,
    pub load_seconds: f64,
    pub load_bytes: u64,
    /// a prompt pass's rows
    pub chunk: usize,
    work: Mutex<()>,
    reader: Arc<Reader>,
    counts: Counts,
    /// decode requests per (layer, expert) since load (the expert profile)
    usage: Vec<AtomicU64>,
    /// NS_PROFILE=1: per layer, seconds by category (`CATS`), each timed to the GPU's completion; one table for
    /// one-token passes, one for wider ones
    pf: bool,
    lay: Mutex<[Vec<[f64; NCAT]>; 2]>,
    cur_wide: std::sync::atomic::AtomicBool,
    pf_tokens: Mutex<(usize, f64)>,
    /// NS_PROFILE=gpu: device timestamps around one-token passes' host waits - (card, layer, GK_*, ticket, ticket) pending
    /// until the pass ends, the last layer's end stamp, seconds per layer by GK_*
    gst: bool,
    gpend: Mutex<Vec<GSpan>>,
    last_e: Mutex<Option<(usize, i64)>>,
    gtab: Mutex<Vec<[f64; GK_N]>>,
    /// NS_ML4_AHEAD_LOG=FILE (measurement): each one-token layer's guesses (this layer's residual through the next
    /// router: `res`) and the previous token's picks (`prev`) against its picks, one line each, appended after each pass
    ahead_log: Option<std::path::PathBuf>,
    glog: Mutex<HashMap<usize, Vec<Guess>>>,
    prev_picks: Mutex<Vec<Vec<(usize, f32)>>>,
    alog: Mutex<String>,
}

/// NS_PROFILE=gpu's spans of a one-token pass's MoE layer, on the card's own clock: the attention half (the last layer's
/// end to the router's results), the read-back (GPU idle while the host reads the picks), the host's turn (GPU idle while
/// it routes and issues the reads), the waits for file reads (GPU idle: its queue ran dry before the reads ended), the MoE
/// half (router results to the layer's end, the idle spans included)
/// A pending NS_PROFILE=gpu span: (card, layer, GK_*, ticket from, ticket to)
type GSpan = (usize, usize, usize, i64, i64);
/// A logged guess (NS_ML4_AHEAD_LOG): (expert, weight, in the file)
type Guess = (usize, f32, bool);
const GK_ATTN: usize = 0;
const GK_RB: usize = 1;
const GK_TURN: usize = 2;
const GK_READ: usize = 3;
const GK_LAYER: usize = 4;
const GK_N: usize = 5;

fn gib(n: usize) -> f64 {
    n as f64 / GIB as f64
}

fn mat(f: &Gguf, gpu: &Arc<Gpu>, name: &str, bytes: &mut u64) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name}: missing")))?;
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    let raw = f.read(t).map_err(|x| e(x.0))?;
    // 64 bytes more: word loads may pass the last block's end
    let buf = DevBuf::new(gpu, raw.len() + 64)?;
    buf.write(0, &raw)?;
    *bytes += raw.len() as u64;
    Ok(Mat { buf, ty: t.ty, rows, cols })
}

/// A float32 tensor of `n` values (any shape) on the GPU
fn vecf(f: &Gguf, gpu: &Arc<Gpu>, name: &str, n: usize) -> Result<DevBuf> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name}: missing")))?;
    if t.ty != GType::F32 || t.elements() as usize != n {
        return Err(e(format!("{name}: float32 [{n}] expected")));
    }
    let raw = f.read(t).map_err(|x| e(x.0))?;
    let b = DevBuf::new(gpu, raw.len())?;
    b.write(0, &raw)?;
    Ok(b)
}

/// Whether the deepseek2 engine's kernels expand this type (IQ1_S), where the shared ones do not
fn ds2_type(k: &ffi::Api, ty: GType) -> bool {
    // SAFETY: plain query.
    unsafe { (k.ds2_dequant_supported)(ty.code() as i32) != 0 }
}

/// n values of type `ty` at `src` expanded to fp16 at `dst`: the shared kernel, or deepseek2's for IQ1_S
fn dequant_f16(k: &ffi::Api, gpu: *mut std::ffi::c_void, ty: GType, src: *const std::ffi::c_void, n: usize, dst: *mut u16) -> Result<()> {
    // SAFETY: the callers' src holds n values of the type and dst n halves.
    let rc = unsafe {
        if ds2_type(k, ty) {
            (k.ds2_dequant_f16)(gpu, ty.code() as i32, src, n as i64, dst)
        } else {
            (k.dequant_f16)(gpu, ty.code() as i32, src, n as i64, dst)
        }
    };
    ffi::check(rc, "dequant_f16")
}

/// A stored tensor of `n` values expanded to fp16 on the GPU (the MLA's k_b and v_b)
fn half_tensor(f: &Gguf, gpu: &Arc<Gpu>, k: &ffi::Api, name: &str, n: usize, bytes: &mut u64) -> Result<DevBuf> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name}: missing")))?;
    if t.elements() as usize != n {
        return Err(e(format!("{name}: {} values, {n} expected", t.elements())));
    }
    let raw = f.read(t).map_err(|x| e(x.0))?;
    let src = DevBuf::new(gpu, raw.len() + 64)?;
    src.write(0, &raw)?;
    let out = DevBuf::new(gpu, n * 2)?;
    dequant_f16(k, gpu.raw(), t.ty, src.ptr().cast_const(), n, out.ptr().cast::<u16>()).map_err(|x| e(format!("{name}: {}", x.0)))?;
    gpu.sync()?;
    *bytes += (n * 2) as u64;
    Ok(out)
}

fn experts(f: &Gguf, name: String, n_expert: usize) -> Result<Experts> {
    let t = f.tensor(&name).ok_or_else(|| e(format!("{name}: missing")))?;
    // the reader's shape is outermost first: [experts, rows, cols]
    let (ne, rows, cols) = (t.shape[0] as usize, t.shape[1] as usize, t.shape[2] as usize);
    if ne != n_expert {
        return Err(e(format!("{name}: {ne} experts, {n_expert} expected")));
    }
    let stride = t.ty.bytes((rows * cols) as u64).ok_or_else(|| e(format!("{name}: row size")))? as usize;
    Ok(Experts { ty: t.ty, rows, cols, stride, shard: t.shard, offset: t.offset })
}

/// The expert profile (NS_EXPERT_PROFILE: "layer expert weight" lines)
fn read_profile(path: &std::path::Path) -> Option<HashMap<(usize, usize), f64>> {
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

/// The routing of one token (llama.cpp's build_moe_ffn, softmax gating): the probabilities a softmax over the router's
/// logits; the best `used` by probability (ties: the lower index), in that order; with `norm` their weights the
/// probabilities over their sum (at least 6.1e-5), times `scale`. (expert, weight) by rank
pub fn route(logits: &[f32], used: usize, norm: bool, scale: f32) -> Vec<(usize, f32)> {
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let ex: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
    let sum: f32 = ex.iter().sum();
    let probs: Vec<f32> = ex.iter().map(|v| v / sum).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&i, &j| probs[j].total_cmp(&probs[i]).then(i.cmp(&j)));
    order.truncate(used);
    let s = if norm { order.iter().map(|&i| probs[i]).sum::<f32>().max(6.103_515_6e-5) } else { 1.0 };
    order.iter().map(|&i| (i, probs[i] / s * scale)).collect()
}

/// One card's weights: its layers
struct Part {
    layers: Vec<Layer>,
    bytes: u64,
}

fn load_part(f: &Gguf, g: &Geometry, k: &ffi::Api, gpu: &Arc<Gpu>, range: std::ops::Range<usize>, log: &mut dyn FnMut(String)) -> Result<Part> {
    let mut bytes = 0u64;
    let c = g.n_embd as usize;
    let (h, lat, vl) = (g.n_head as usize, g.kv_lora as usize, g.v_head as usize);
    let mut layers = Vec::with_capacity(range.len());
    for l in range.clone() {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let b = |s: &str| format!("blk.{l}.{s}.bias");
        let nope = (g.q_head - g.rot(l)) as usize;
        let idx = if g.idx_full[l] {
            let (ih, id) = (g.idx_heads as usize, g.idx_dim as usize);
            Some(Box::new(Indexer {
                q_norm: (vecf(f, gpu, &n("indexer.q_norm"), c)?, vecf(f, gpu, &b("indexer.q_norm"), c)?),
                qb: mat(f, gpu, &n("indexer.attn_q_b"), &mut bytes)?,
                k: mat(f, gpu, &n("indexer.attn_k"), &mut bytes)?,
                k_norm: (vecf(f, gpu, &n("indexer.k_norm"), id)?, vecf(f, gpu, &b("indexer.k_norm"), id)?),
                proj: mat(f, gpu, &n("indexer.proj"), &mut bytes)?,
                ssmax: (vecf(f, gpu, &n("indexer.ssmax"), ih)?, vecf(f, gpu, &b("indexer.ssmax"), ih)?),
            }))
        } else {
            None
        };
        let attn = Mla {
            q: mat(f, gpu, &n("attn_q"), &mut bytes)?,
            ssmax: (vecf(f, gpu, &n("attn_ssmax"), h)?, vecf(f, gpu, &b("attn_ssmax"), h)?),
            kva: if g.has_kv(l) { Some((mat(f, gpu, &n("attn_kv_a_mqa"), &mut bytes)?, vecf(f, gpu, &n("attn_kv_a_norm"), lat)?)) } else { None },
            kb: half_tensor(f, gpu, k, &n("attn_k_b"), h * lat * nope, &mut bytes)?,
            vb: half_tensor(f, gpu, k, &n("attn_v_b"), h * vl * lat, &mut bytes)?,
            o: mat(f, gpu, &n("attn_output"), &mut bytes)?,
            idx,
        };
        let ffn = if (l as u64) < g.n_dense {
            Ffn::Dense(Dense { gate: mat(f, gpu, &n("ffn_gate"), &mut bytes)?, up: mat(f, gpu, &n("ffn_up"), &mut bytes)?, down: mat(f, gpu, &n("ffn_down"), &mut bytes)? })
        } else {
            let ne = g.n_expert as usize;
            Ffn::Moe(Box::new(Moe {
                router: mat(f, gpu, &n("ffn_gate_inp"), &mut bytes)?,
                gate: experts(f, n("ffn_gate_exps"), ne)?,
                up: experts(f, n("ffn_up_exps"), ne)?,
                down: experts(f, n("ffn_down_exps"), ne)?,
                warm: vec![false; ne],
                shared: Dense {
                    gate: mat(f, gpu, &n("ffn_gate_shexp"), &mut bytes)?,
                    up: mat(f, gpu, &n("ffn_up_shexp"), &mut bytes)?,
                    down: mat(f, gpu, &n("ffn_down_shexp"), &mut bytes)?,
                },
            }))
        };
        layers.push(Layer { attn_norm: vecf(f, gpu, &n("attn_norm"), c)?, attn, ffn_norm: vecf(f, gpu, &n("ffn_norm"), c)?, ffn });
        if (l + 1) % 8 == 0 || l + 1 == range.end {
            log(format!("{}: layers {}-{l} loaded ({:.1} GiB)", gpu.name, range.start, bytes as f64 / GIB as f64));
        }
    }
    Ok(Part { layers, bytes })
}

/// Where a resident expert goes: slab index and offset, in device or pinned memory
struct Place {
    vram: bool,
    slab: usize,
    off: usize,
    layer: usize,
    ex: usize,
}

/// The pinned budget over the cards: each its share by its layers (`layers`), the last card first, at most what it cannot
/// hold in VRAM (`short`), a share it does not need handed to the card before it; whole slabs
pub fn pinned_shares(total: usize, layers: &[usize], short: &[usize]) -> Vec<usize> {
    let sum: usize = layers.iter().sum::<usize>().max(1);
    let mut out = vec![0usize; short.len()];
    let mut carry = 0usize;
    for c in (0..short.len()).rev() {
        let share = (total as f64 * layers[c] as f64 / sum as f64) as usize + carry;
        let take = share.min(short[c].next_multiple_of(SLAB)) / SLAB * SLAB;
        out[c] = take;
        carry = share - take;
    }
    out
}

/// A session's state bytes a position for the layers of `range`: the latent caches the layers write and the full
/// indexers' keys, fp16
fn state_bytes(g: &Geometry, range: std::ops::Range<usize>) -> usize {
    range.map(|l| if g.has_kv(l) { g.cache_row(l) as usize * 2 } else { 0 } + if g.idx_full[l] { g.idx_dim as usize * 2 } else { 0 }).sum()
}

impl<'g> MistralLarge4<'g> {
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &nextsycl_llm::LoadOptions, log: &mut dyn FnMut(String)) -> Result<MistralLarge4<'g>> {
        let t0 = Instant::now();
        let kv = o.kv;
        let g = Geometry::from_gguf(f).map_err(|x| e(x.0))?;
        g.check(f).map_err(|x| e(x.0))?;
        if gpus.is_empty() {
            return Err(e("no GPU"));
        }
        let k = ffi::api()?;
        let n_layer = g.n_layer as usize;
        let ncard = gpus.len().min(n_layer);
        let info = |gpu: &Arc<Gpu>| -> Result<plan::CardInfo> {
            let (total, free) = gpu.memory()?;
            let (units, mhz) = nextsycl_core::gpu_units(gpu.index).unwrap_or((0, 0));
            Ok(plan::CardInfo { units, mhz, total: total as usize, free: free.unwrap_or(total) as usize })
        };
        let given: Vec<plan::CardInfo> = gpus[..ncard].iter().map(info).collect::<Result<_>>()?;
        // two cards: the one that computes less takes the first layers, the other the rest and the head (NS_ML4_ORDER=asis: the order given)
        let order = plan::card_order(&given, std::env::var("NS_ML4_ORDER").is_ok_and(|v| v == "asis"));
        let ordered: Vec<Arc<Gpu>> = order.iter().map(|i| gpus[*i].clone()).collect();
        let cards_now: Vec<plan::CardInfo> = order.iter().map(|i| given[*i]).collect();
        let gpus = &ordered[..];
        let bounds = plan::layer_bounds(n_layer, ncard, std::env::var("NS_ML4_SPLIT").ok().and_then(|v| v.parse::<usize>().ok()), &g.kv_src, &g.idx_full);
        let mut owner = vec![0usize; n_layer];
        for c in 0..ncard {
            for o in owner.iter_mut().take(bounds[c + 1]).skip(bounds[c]) {
                *o = c;
            }
        }
        for (gpu, c) in gpus.iter().zip(&cards_now) {
            log(format!("{}: {:.1} GiB, {:.1} GiB free", gpu.name, gib(c.total), gib(c.free)));
        }
        let ranges: Vec<std::ops::Range<usize>> = (0..ncard).map(|c| bounds[c]..bounds[c + 1]).collect();
        let kv_tokens = if kv.0 > 0 { kv.0 } else { 32768 };
        let sessions = kv.1.max(1);
        let reserves_at = |chunk: usize| -> Vec<plan::Reserve> {
            (0..ncard)
                .map(|c| plan::Reserve {
                    // the arena, what a prompt pass holds beside it (the selection bits grow with the context), and decode's
                    // small arena, which stays beside the big one (2026-12-06: at 36.6K positions of a 40K context the VRAM
                    // peak left 1.5 GiB a card with neither in the plan)
                    arena: arena_for(chunk) + plan::pass_extra(chunk, g.n_embd as usize) + plan::sel_bytes(chunk, kv_tokens) + DECODE_ARENA,
                    kv: sessions * kv_tokens * state_bytes(&g, ranges[c].clone()),
                    draft: 0,
                    // the room left besides the arena and the caches (NS_ML4_SPARE_GIB, default 1.9; never below the floor plus what the driver takes)
                    spare: (env_f64("NS_ML4_SPARE_GIB").unwrap_or(1.9).max(1.6) * GIB as f64) as usize,
                })
                .collect()
        };
        // the weights that stay on each card (all but the routed experts and the token embedding, which stays in the file; the head on the last)
        let dense: Vec<usize> = ranges
            .iter()
            .enumerate()
            .map(|(c, r)| {
                let on = |name: &str| r.clone().any(|l| name.starts_with(&format!("blk.{l}."))) || (c + 1 == ncard && name.starts_with("output"));
                f.tensors.iter().filter(|t| !t.name.contains("_exps") && on(&t.name)).map(|t| t.bytes as usize).sum()
            })
            .collect();
        // the prompt pass's rows: NS_ML4_CHUNK, else the largest the cards hold (at most 4,096)
        let chunk = chunk_env().unwrap_or_else(|| plan::pick_chunk(&cards_now, &dense, &reserves_at));
        let reserves = reserves_at(chunk);
        log(format!("layers {}; prompt passes of {chunk} rows (arena {:.2} GiB a card{})",
                    ranges.iter().map(|r| format!("{}-{}", r.start, r.end - 1)).collect::<Vec<_>>().join(" | "), gib(arena_for(chunk)),
                    if chunk_env().is_some() { ", NS_ML4_CHUNK" } else { "" }));
        plan::check_fit(&cards_now, &dense, &reserves, &gpus.iter().map(|g| format!("GPU {} ({})", g.index, g.name)).collect::<Vec<_>>()).map_err(e)?;
        let seq = std::env::var("NS_LOAD_SEQ").is_ok_and(|v| v == "1");
        let parts: Vec<Result<(Part, Vec<String>)>> = if seq {
            ranges
                .iter()
                .zip(gpus)
                .map(|(r, gpu)| {
                    let mut ls = Vec::new();
                    load_part(f, &g, k, gpu, r.clone(), &mut |s| ls.push(s)).map(|p| (p, ls))
                })
                .collect()
        } else {
            std::thread::scope(|sc| {
                let hs: Vec<_> = ranges
                    .iter()
                    .zip(gpus)
                    .map(|(r, gpu)| {
                        let (g, r) = (&g, r.clone());
                        sc.spawn(move || {
                            let mut ls = Vec::new();
                            load_part(f, g, k, gpu, r, &mut |s| ls.push(s)).map(|p| (p, ls))
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(e("a part's load panicked")))).collect()
            })
        };
        let mut layers = Vec::with_capacity(n_layer);
        let mut bytes = 0u64;
        for p in parts {
            let (p, ls) = p?;
            for l in ls {
                log(l);
            }
            bytes += p.bytes;
            layers.extend(p.layers);
        }
        let c = g.n_embd as usize;
        let last = gpus.last().unwrap();
        let out_norm = vecf(f, last, "output_norm.weight", c)?;
        let head = mat(f, last, "output.weight", &mut bytes)?;
        let et = f.tensor("token_embd.weight").ok_or_else(|| e("token_embd.weight missing"))?;
        let embd = ConstTensor { name: "token_embd.weight".into(), ty: et.ty, cols: c };
        // the learned frequency factors (all 1 when the file has none)
        let half = (g.n_rot as usize / 2).max(1);
        let ff_host: Vec<f32> = match f.tensor("rope_freqs.weight") {
            Some(t) => f.read(t).map_err(|x| e(x.0))?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            None => vec![1.0; half],
        };
        let (c0, c1) = yarn_corr_dims(g.n_rot, g.n_ctx_orig, g.rope_base, g.beta_fast, g.beta_slow);
        let rope = Rope { base: g.rope_base as f32, freq_scale: g.freq_scale as f32, ext: if g.yarn { 1.0 } else { 0.0 }, mscale: yarn_mscale(&g), corr: (c0, c1) };
        log(format!("RoPE: base {}, YaRN scale 1/{:.0} over {} positions, corr dims {c0}-{c1}, magnitude {:.4}, {} learned factors{}", g.rope_base, 1.0 / g.freq_scale,
                    g.n_ctx_orig, rope.mscale, ff_host.len(), if f.tensor("rope_freqs.weight").is_some() { "" } else { " (none in the file: 1)" }));

        // ---- what each card keeps of the experts
        let reader = Arc::new(Reader::open(&f.paths)?);
        let slot_max = layers.iter().filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m.layout().2) } else { None }).max().unwrap_or(256);
        let arena_bytes = arena_for(chunk);
        let mut vram_left = Vec::new();
        for (c, gpu) in gpus.iter().enumerate() {
            let (total, free) = gpu.memory()?;
            let cap = env_f64("NS_ML4_VRAM_GIB").or(o.expert_bytes.map(|b| b as f64 / GIB as f64)).map(|v| (v * GIB as f64) as usize);
            vram_left.push(plan::expert_room(free.unwrap_or(total) as usize, &reserves[c], cap));
        }
        let exp_bytes: Vec<usize> = ranges
            .iter()
            .map(|r| layers[r.clone()].iter().map(|l| if let Ffn::Moe(m) = &l.ffn { m.layout().2.next_multiple_of(256) * g.n_expert as usize } else { 0 }).sum())
            .collect();
        let stage_bytes = (2 * WAVE + if ahead() > 0 { PF_SLOTS } else { 0 }) * slot_max;
        let host_total = match env_f64("NS_ML4_PIN_GIB").or(o.mirror_bytes.map(|b| b as f64 / GIB as f64)) {
            Some(v) => (v * GIB as f64) as usize,
            // what is available less 16 GiB for the system, the page cache and the other programs, at most PIN_DEFAULT_GIB
            None => mem_available().saturating_sub(16 * GIB + ncard * stage_bytes).min(PIN_DEFAULT_GIB * GIB),
        };
        // pinned memory by the cards' layers, the last card first: a share it cannot use goes
        // to the card before it (deepseek4's 0731 speed round, docs/strategy.md 7)
        let short: Vec<usize> = exp_bytes.iter().zip(&vram_left).map(|(a, b)| a.saturating_sub(*b)).collect();
        let host_left = pinned_shares(host_total, &ranges.iter().map(|r| r.len()).collect::<Vec<_>>(), &short);
        let profile = std::env::var("NS_EXPERT_PROFILE").ok().and_then(|p| read_profile(std::path::Path::new(&p)));
        log(format!("experts: {:.1} GiB in all; kept up to {} in VRAM, {:.1} GiB pinned in host memory{}; the rest read from the file ({})",
                    gib(exp_bytes.iter().sum()), vram_left.iter().map(|v| format!("{:.1} GiB", gib(*v))).collect::<Vec<_>>().join(" + "), gib(host_left.iter().sum()),
                    if profile.is_some() { ", hottest first by the expert profile" } else { "" },
                    if reader.files.iter().all(|f| f.1.is_some()) { "O_DIRECT" } else { "buffered" }));

        // the placement: rank the experts of a card's layers (the profile's weight; without one, the same pseudo-random
        // order in every layer), VRAM for the first that fit, then pinned memory
        let ne = g.n_expert as usize;
        let mut cards: Vec<Card> = Vec::new();
        for (ci, gpu) in gpus.iter().enumerate() {
            let range = ranges[ci].clone();
            let mut ranked: Vec<(usize, usize, f64)> = Vec::new();
            for l in range.clone() {
                if let Ffn::Moe(_) = &layers[l].ffn {
                    for x in 0..ne {
                        let w = match &profile {
                            Some(p) => p.get(&(l, x)).copied().unwrap_or(0.0),
                            None => -(((x * 37 + l * 11) % ne) as f64),
                        };
                        ranked.push((l, x, w));
                    }
                }
            }
            ranked.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
            let (mut vleft, mut hleft) = (vram_left[ci], host_left[ci]);
            let (mut vslabs, mut hslabs): (Vec<usize>, Vec<usize>) = (vec![0], vec![0]);
            let mut places: Vec<Place> = Vec::new();
            let (mut vk, mut hk) = (0usize, 0usize);
            for &(l, x, _) in &ranked {
                let Ffn::Moe(m) = &layers[l].ffn else { continue };
                let tot = m.layout().2.next_multiple_of(256);
                if vleft >= tot {
                    vleft -= tot;
                    if *vslabs.last().unwrap() + tot > SLAB {
                        vslabs.push(0);
                    }
                    let (si, off) = (vslabs.len() - 1, *vslabs.last().unwrap());
                    *vslabs.last_mut().unwrap() += tot;
                    places.push(Place { vram: true, slab: si, off, layer: l, ex: x });
                    vk += tot;
                } else if hleft >= tot {
                    hleft -= tot;
                    if *hslabs.last().unwrap() + tot > SLAB {
                        hslabs.push(0);
                    }
                    let (si, off) = (hslabs.len() - 1, *hslabs.last().unwrap());
                    *hslabs.last_mut().unwrap() += tot;
                    places.push(Place { vram: false, slab: si, off, layer: l, ex: x });
                    hk += tot;
                }
            }
            let arena_small = Box::new(Arena::new(gpu, DECODE_ARENA)?);
            let cur_arena = std::sync::atomic::AtomicPtr::new(&*arena_small as *const Arena as *mut Arena);
            let dev: Vec<DevBuf> = vslabs.iter().filter(|n| **n > 0).map(|n| DevBuf::new(gpu, *n)).collect::<Result<_>>()?;
            let host: Vec<HostBuf> = hslabs.iter().filter(|n| **n > 0).map(|n| HostBuf::new(gpu, *n)).collect::<Result<_>>()?;
            let stage = HostBuf::new(gpu, stage_bytes)?;
            let mut res: Vec<Vec<Option<Resident>>> = range.clone().map(|_| (0..ne).map(|_| None).collect()).collect();
            for p in &places {
                let Ffn::Moe(m) = &layers[p.layer].ffn else { continue };
                let tot = m.layout().2;
                let buf = if p.vram { dev[p.slab].view(p.off, tot)? } else { host[p.slab].device_view(p.off, tot)? };
                res[p.layer - range.start][p.ex] = Some(Resident { buf, vram: p.vram });
            }
            let xfer = DevBuf::new(gpu, NX * slot_max)?;
            let cache: Vec<Mutex<LayerCache>> = res
                .iter()
                .enumerate()
                .map(|(li, row)| {
                    let mut slots = Vec::new();
                    let mut of = vec![None; row.len()];
                    // with a profile the hottest count as the most recent, so the first misses push out the coldest
                    let mut order: Vec<usize> = (0..row.len()).collect();
                    if let Some(p) = &profile {
                        order.sort_by(|a, b| p.get(&(range.start + li, *a)).copied().unwrap_or(0.0).total_cmp(&p.get(&(range.start + li, *b)).copied().unwrap_or(0.0)));
                    }
                    let mut rank = vec![0u64; row.len()];
                    for (i, ex) in order.iter().enumerate() {
                        rank[*ex] = i as u64 + 1;
                    }
                    for (ex, r) in row.iter().enumerate() {
                        if let Some(r) = r {
                            of[ex] = Some(slots.len());
                            slots.push(CSlot { buf: r.buf.view(0, r.buf.len).expect("a place's own view"), vram: r.vram, occ: Some(ex), stamp: if profile.is_some() { rank[ex] } else { 0 }, ready: -1 });
                        }
                    }
                    Mutex::new(LayerCache { slots, of, clock: if profile.is_some() { row.len() as u64 + 1 } else { 0 } })
                })
                .collect();
            cards.push(Card {
                gpu: gpu.clone(),
                arena_small,
                arena_big: Mutex::new(None),
                cur_arena,
                arena_bytes,
                arena_peak: AtomicUsize::new(0),
                arena_spills: AtomicUsize::new(0),
                extra: Mutex::new(None),
                layers: range,
                res,
                cache,
                stage,
                slot: slot_max,
                xfer,
                xdeps: Mutex::new(Vec::new()),
                pfs: Mutex::new(PfState { free: if ahead() > 0 { (0..PF_SLOTS).rev().collect() } else { Vec::new() }, map: HashMap::new(), dead: Vec::new() }),
                flip: [DevBuf::f32(gpu, 8 * c)?, DevBuf::f32(gpu, 8 * c)?],
                ff: DevBuf::from_f32(gpu, &ff_host)?,
                _vram: dev,
                _host: host,
                kept: (vk, hk),
            });
        }

        // fill them: the cards at once, LOAD_THREADS reads in flight each
        let t_fill = Instant::now();
        let fill = |card: &Card| -> Result<()> {
            let next = AtomicUsize::new(0);
            let items: Vec<(usize, usize)> =
                card.layers.clone().flat_map(|l| (0..ne).map(move |x| (l, x))).filter(|&(l, x)| card.res[l - card.layers.start][x].is_some()).collect();
            let errs: Mutex<Vec<Error>> = Mutex::new(Vec::new());
            std::thread::scope(|sc| {
                for _ in 0..LOAD_THREADS {
                    sc.spawn(|| {
                        let mut tmp: Vec<u8> = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            let Some(&(l, x)) = items.get(i) else { break };
                            let Ffn::Moe(m) = &layers[l].ffn else { continue };
                            let r = card.res[l - card.layers.start][x].as_ref().unwrap();
                            let (_, _, tot) = m.layout();
                            let src = m.src(x);
                            let res: Result<()> = (|| {
                                if r.vram {
                                    tmp.resize(tot, 0);
                                    for &(shard, off, len, at) in &src.mats {
                                        reader.read(shard, off, tmp[at..].as_mut_ptr(), len, false, src.pad).map_err(e)?;
                                    }
                                    r.buf.write(0, &tmp)
                                } else {
                                    for &(shard, off, len, at) in &src.mats {
                                        // SAFETY: at + len is inside this expert's slot, which no one else writes.
                                        reader.read(shard, off, unsafe { r.buf.ptr().cast::<u8>().add(at) }, len, false, src.pad).map_err(e)?;
                                    }
                                    Ok(())
                                }
                            })();
                            if let Err(x) = res {
                                errs.lock().unwrap().push(x);
                                break;
                            }
                        }
                    });
                }
            });
            let mut errs = errs.into_inner().unwrap();
            if errs.is_empty() {
                Ok(())
            } else {
                Err(errs.remove(0))
            }
        };
        if seq {
            for c in &cards {
                fill(c)?;
            }
        } else {
            let rs: Vec<Result<()>> = std::thread::scope(|sc| {
                let hs: Vec<_> = cards.iter().map(|c| sc.spawn(|| fill(c))).collect();
                hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(e("a fill panicked")))).collect()
            });
            for r in rs {
                r?;
            }
        }
        // the warm tier: the next-ranked experts read once through the page cache, up to what leaves NS_ML4_CACHE_MARGIN_GIB
        // available (default 8). Not pinned: the kernel takes them back when anything needs the memory, and the other
        // experts' reads go O_DIRECT, so they do not push these out
        let margin = (env_f64("NS_ML4_CACHE_MARGIN_GIB").unwrap_or(8.0) * GIB as f64) as usize;
        let mut budget = match env_f64("NS_ML4_CACHE_GIB") {
            Some(v) => ((v * GIB as f64) as usize).min(mem_available().saturating_sub(margin)),
            None => mem_available().saturating_sub(margin),
        };
        let mut cand: Vec<(f64, usize, usize, usize)> = Vec::new();
        for cd in &cards {
            for l in cd.layers.clone() {
                if let Ffn::Moe(_) = &layers[l].ffn {
                    for x in 0..ne {
                        if cd.res[l - cd.layers.start][x].is_none() {
                            let w = profile.as_ref().map_or(0.0, |p| p.get(&(l, x)).copied().unwrap_or(0.0));
                            cand.push((w, (x * 37 + l * 11) % ne, l, x));
                        }
                    }
                }
            }
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut chosen: Vec<(usize, usize)> = Vec::new();
        let mut warm_bytes = 0usize;
        for &(_, _, l, x) in &cand {
            let Ffn::Moe(m) = &layers[l].ffn else { continue };
            let b = m.layout().2;
            if b > budget {
                break;
            }
            budget -= b;
            warm_bytes += b;
            chosen.push((l, x));
        }
        // what earlier runs left of these files goes first: a stale cache would crowd the warm tier out
        if std::env::var("NS_ML4_CACHE_DROP").map_or(true, |v| v != "0") {
            for (b, _) in &reader.files {
                store::drop_cache(b, 0);
            }
        }
        if !chosen.is_empty() {
            let t_w = Instant::now();
            let next = AtomicUsize::new(0);
            let errs: Mutex<Vec<Error>> = Mutex::new(Vec::new());
            std::thread::scope(|sc| {
                for _ in 0..LOAD_THREADS {
                    sc.spawn(|| {
                        let mut tmp: Vec<u8> = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            let Some(&(l, x)) = chosen.get(i) else { break };
                            let Ffn::Moe(m) = &layers[l].ffn else { continue };
                            let mut src = m.src(x);
                            src.cached = true;
                            // twice: a second read moves the pages to the active list, so the kernel's reclaim takes others first
                            for _ in 0..2 {
                                for &(sh, o, n, _) in &src.pieces(store::read_parts()) {
                                    tmp.resize(n, 0);
                                    if let Err(x) = reader.read(sh, o, tmp.as_mut_ptr(), n, true, false) {
                                        errs.lock().unwrap().push(e(x));
                                        return;
                                    }
                                }
                            }
                        }
                    });
                }
            });
            if let Some(x) = errs.into_inner().unwrap().into_iter().next() {
                return Err(x);
            }
            for &(l, x) in &chosen {
                if let Ffn::Moe(m) = &mut layers[l].ffn {
                    m.warm[x] = true;
                }
            }
            log(format!("warm tier: {} experts, {:.1} GiB, through the page cache in {:.1} s; MemAvailable {:.1} GiB", chosen.len(), gib(warm_bytes), t_w.elapsed().as_secs_f64(),
                        gib(mem_available())));
        }
        let kept: usize = cards.iter().map(|c| c.kept.0 + c.kept.1).sum();
        log(format!("experts placed: {:.1} GiB in {:.1} s ({})", gib(kept), t_fill.elapsed().as_secs_f64(),
                    cards.iter().map(|c| format!("{}: {:.1} GiB VRAM + {:.1} GiB pinned", c.gpu.name, gib(c.kept.0), gib(c.kept.1))).collect::<Vec<_>>().join("; ")));
        for (i, cd) in cards.iter().enumerate() {
            let (total, free) = cd.gpu.memory()?;
            log(format!("memory, card {i} {}: after load {:.2} GiB used, {:.2} GiB free; layers {}-{}; experts VRAM {:.2} GiB, arena {:.2} GiB (prompt passes), stage (pinned) {:.2} GiB",
                        cd.gpu.name, gib((total - free.unwrap_or(total)) as usize), gib(free.unwrap_or(total) as usize), cd.layers.start, cd.layers.end - 1, gib(cd.kept.0), gib(arena_bytes),
                        gib(cd.stage.len)));
        }
        log(match &k.silo {
            Some(_) => format!("silo {}: fused gate|up + SwiGLU (NS_ML4_FUSE {}), the router on the card (NS_ML4_SILO_ROUTE {})", crate::ARCH, fuse_on() as u8, silo_route_on() as u8),
            None => "no silo: the shared kernels (glm5next's products, deepseek2's IQ1_S) and this engine's own".into(),
        });
        let nl = layers.len();
        Ok(MistralLarge4 {
            file: f,
            cards,
            owner,
            k,
            g,
            layers,
            out_norm,
            embd,
            head,
            rope,
            load_seconds: t0.elapsed().as_secs_f64(),
            chunk,
            load_bytes: bytes + kept as u64,
            work: Mutex::new(()),
            reader,
            counts: Counts::default(),
            usage: (0..nl * ne).map(|_| AtomicU64::new(0)).collect(),
            pf: std::env::var("NS_PROFILE").is_ok_and(|v| v == "1"),
            lay: Mutex::new([vec![[0.0; NCAT]; nl], vec![[0.0; NCAT]; nl]]),
            cur_wide: false.into(),
            pf_tokens: Mutex::new((0, 0.0)),
            gst: std::env::var("NS_PROFILE").is_ok_and(|v| v == "gpu"),
            gpend: Mutex::new(Vec::new()),
            last_e: Mutex::new(None),
            gtab: Mutex::new(Vec::new()),
            ahead_log: std::env::var_os("NS_ML4_AHEAD_LOG").map(std::path::PathBuf::from),
            glog: Mutex::new(HashMap::new()),
            prev_picks: Mutex::new(vec![Vec::new(); nl]),
            alog: Mutex::new(String::new()),
        })
    }

    /// the auto-off's pause: true (and counted down) while read-ahead is paused
    fn ahead_paused(&self) -> bool {
        if ahead_auto() == 0 || self.counts.aw_pause.load(Relaxed) <= 0 {
            return false;
        }
        self.counts.aw_pause.fetch_sub(1, Relaxed);
        self.counts.aw_paused.fetch_add(1, Relaxed);
        true
    }

    /// a layer's guesses into the auto-off's window; a full window under the bar pauses read-ahead
    fn ahead_window(&self, used: u64, unused: u64) {
        let c = &self.counts;
        c.aw_used.fetch_add(used, Relaxed);
        let g = c.aw_guessed.fetch_add(used + unused, Relaxed) + used + unused;
        if g >= AHEAD_WINDOW {
            let u = c.aw_used.swap(0, Relaxed);
            c.aw_guessed.store(0, Relaxed);
            if (u * 100) < g * ahead_auto() as u64 {
                c.aw_pause.store(AHEAD_PAUSE, Relaxed);
            }
        }
    }

    pub fn gpu_info(&self) -> Vec<GpuInfo> {
        let slot = self.layers.iter().filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m.layout().2) } else { None }).max().unwrap_or(1).max(1);
        self.cards
            .iter()
            .map(|c| {
                let (total, free) = c.gpu.memory().unwrap_or((0, None));
                GpuInfo { index: c.gpu.index, name: c.gpu.name.clone(), pci: c.gpu.pci.clone(), total, free, layers: (c.layers.start as u64, c.layers.end as u64),
                          expert_slots: c.kept.0 / slot, host_slots: c.kept.1 / slot }
            })
            .collect()
    }

    pub fn expert_stats(&self) -> ExpertStats {
        ExpertStats { vram_hits: self.counts.vram.load(Relaxed), read_direct: self.counts.pinned.load(Relaxed), swapped_in: self.counts.file.load(Relaxed), from_host: 0,
                      prefetched: self.counts.ahead.load(Relaxed), prefetch_used: self.counts.ahead_used.load(Relaxed) }
    }

    pub fn profile_lines(&self) -> Vec<String> {
        let mut v = Vec::new();
        for (i, cu) in self.counts.card_uses.iter().enumerate() {
            let (a, b, d) = (cu[0].load(Relaxed), cu[1].load(Relaxed), cu[2].load(Relaxed));
            let n = (a + b + d).max(1) as f64;
            if let Some(cd) = self.cards.get(i) {
                let (total, free) = cd.gpu.memory().unwrap_or((0, None));
                v.push(format!("[one-token uses, card {i} {} layers {}-{}: VRAM {:.1}% pinned {:.1}% file {:.1}% of {}; kept {:.1} GiB VRAM + {:.1} GiB pinned; card {:.2} GiB used, {:.2} GiB free]",
                               cd.gpu.name, cd.layers.start, cd.layers.end - 1, 100.0 * a as f64 / n, 100.0 * b as f64 / n, 100.0 * d as f64 / n, a + b + d, gib(cd.kept.0), gib(cd.kept.1),
                               gib((total - free.unwrap_or(total)) as usize), gib(free.unwrap_or(total) as usize)));
            }
        }
        for (i, cd) in self.cards.iter().enumerate() {
            v.push(format!("[prompt arena, card {i}: {:.2} GiB, its most used {:.2} GiB, {} requests past it (allocated apart)]", gib(cd.arena_bytes), gib(cd.arena_peak.load(Relaxed)),
                           cd.arena_spills.load(Relaxed)));
        }
        let c = &self.counts;
        if ahead() > 0 {
            v.push(format!("[read ahead (NS_ML4_AHEAD={}): {} experts guessed and read for the next layer; {} of the {} file experts one-token passes needed were among them]", ahead(),
                           c.ahead.load(Relaxed), c.ahead_used.load(Relaxed), c.ahead_wanted.load(Relaxed)));
            v.push(format!("[read ahead gate: weight >= {}, lead >= {}; auto-off under {}% used (NS_ML4_AHEAD_AUTO): {} layer passes paused]", ahead_gate().0, ahead_gate().1, ahead_auto(),
                           c.aw_paused.load(Relaxed)));
        }
        if cold_skip() > 0.0 {
            v.push(format!("[cold experts left out (NS_ML4_COLD_SKIP={}{}, APPROXIMATE): {}]", cold_skip(), if cold_renorm() { ", renormalized" } else { "" },
                           c.cold_skipped.load(Relaxed)));
        }
        if cold_skip_prompt() > 0.0 {
            v.push(format!("[cold experts left out of prompt passes (NS_ML4_COLD_SKIP_PROMPT={}, <= {} tokens, APPROXIMATE): {}]", cold_skip_prompt(),
                           cold_skip_prompt_max(), c.cold_skipped_prompt.load(Relaxed)));
        }
        let mh: Vec<u64> = c.miss_hist.iter().map(|x| x.load(Relaxed)).collect();
        v.push(format!("[one-token layers by file misses: 0: {}, 1-2: {}, 3-4: {}, 5-8: {}, 9+: {}]", mh[0], mh[1], mh[2], mh[3], mh[4]));
        v.push(format!("[decode's file reads by the host's wait: {} under 1 ms, {} under 2 ms, {} longer]", c.read_wait[0].load(Relaxed), c.read_wait[1].load(Relaxed), c.read_wait[2].load(Relaxed)));
        let (a, b, d) = (c.vram.load(Relaxed), c.pinned.load(Relaxed), c.file.load(Relaxed));
        v.push(format!("[experts used: {a} from VRAM, {b} from pinned host memory, {d} read from the file ({:.1}% on the cards); {:.1} GiB read from the file in all; {} moved into VRAM by recency; \
                        the host waited {:.2} s for the routers' read-backs, {:.2} s for expert reads]",
                       100.0 * (a + b) as f64 / (a + b + d).max(1) as f64, self.reader.bytes.load(Relaxed) as f64 / GIB as f64, c.promoted.load(Relaxed), c.rb_ns.load(Relaxed) as f64 * 1e-9,
                       c.join_ns.load(Relaxed) as f64 * 1e-9));
        {
            let rd = self.counts.rd.lock().unwrap();
            let (tb, tn, np): (u64, u64, u64) = rd.iter().fold((0, 0, 0), |a, r| (a.0 + r.0, a.1 + r.1, a.2 + r.2));
            if np > 0 {
                v.push(format!("[achieved file read bandwidth, one-token passes' own reads (first issue to last piece's end, layers with misses): {:.2} GB/s, {:.1} GiB in {:.2} s over {np} layer passes]",
                               tb as f64 / tn.max(1) as f64, tb as f64 / GIB as f64, tn as f64 * 1e-9));
                if self.pf || self.gst {
                    let per: Vec<String> = rd.iter().enumerate().filter(|(_, r)| r.2 > 0).map(|(l, r)| format!("{l}:{:.1}", r.0 as f64 / r.1.max(1) as f64)).collect();
                    v.push(format!("[achieved GB/s by layer: {}]", per.join(" ")));
                }
            }
        }
        if store::direct_zc() {
            v.push(format!("[NS_ML4_DIRECT_ZC: {} reads landed straight in their slots{}]", store::ZC_READS.load(Relaxed),
                           if store::ZC_OK.load(Relaxed) { "" } else { " (then turned off: O_DIRECT could not target the memory)" }));
        }
        if self.gst {
            let tab = self.gtab.lock().unwrap();
            let (n, secs) = *self.pf_tokens.lock().unwrap();
            v.push(format!("[NS_PROFILE=gpu, {n} one-token passes, {secs:.2} s: seconds by MoE layer on the card's clock - attention half, read-back (GPU idle), host turn (GPU idle), \
                            waits for file reads (GPU idle), MoE half (router results to layer end, idle included)]"));
            v.push("layer,attn,readback idle,turn idle,read idle,moe".into());
            let mut tot = [0.0; GK_N];
            for (l, row) in tab.iter().enumerate() {
                if row.iter().all(|x| *x == 0.0) {
                    continue;
                }
                v.push(format!("{l},{:.4},{:.4},{:.4},{:.4},{:.4}", row[0], row[1], row[2], row[3], row[4]));
                for k in 0..GK_N {
                    tot[k] += row[k];
                }
            }
            let tn = n.max(1) as f64;
            v.push(format!("total,{:.3},{:.3},{:.3},{:.3},{:.3}", tot[0], tot[1], tot[2], tot[3], tot[4]));
            v.push(format!("[a token on the GPU's clocks: attention {:.1} ms + MoE {:.1} ms, of which idle {:.1} ms (read-back {:.1}, host turn {:.1}, file reads {:.1}); wall {:.1} ms]",
                           1e3 * tot[0] / tn, 1e3 * tot[4] / tn, 1e3 * (tot[1] + tot[2] + tot[3]) / tn, 1e3 * tot[1] / tn, 1e3 * tot[2] / tn, 1e3 * tot[3] / tn, 1e3 * secs / tn));
        }
        if self.pf {
            let lay = self.lay.lock().unwrap();
            let (n, secs) = *self.pf_tokens.lock().unwrap();
            for (name, tab) in [("one-token passes", &lay[0]), ("wider passes", &lay[1])] {
                v.push(format!("[profile, {name}{}: seconds by layer and category, each lap waits for the GPU]", if name.starts_with("one") { format!(" ({n} passes, {secs:.2} s)") } else { String::new() }));
                let mut head = String::from("layer");
                for c in CATS {
                    head += &format!(",{c}");
                }
                v.push(head);
                let mut tot = [0.0; NCAT];
                for (l, row) in tab.iter().enumerate() {
                    let mut line = format!("{l}");
                    for (i, x) in row.iter().enumerate() {
                        line += &format!(",{x:.4}");
                        tot[i] += x;
                    }
                    v.push(line);
                }
                let sum: f64 = tot.iter().sum();
                let mut line = String::from("total");
                for x in tot {
                    line += &format!(",{x:.3} ({:.0}%)", 100.0 * x / sum.max(1e-9));
                }
                v.push(line);
            }
        }
        v
    }

    /// The decode requests per expert since load blended into the profile at `path` (old weights halved)
    pub fn save_expert_profile(&self, path: &std::path::Path) -> std::io::Result<usize> {
        let mut prof: HashMap<(usize, usize), f64> = read_profile(path).unwrap_or_default();
        for v in prof.values_mut() {
            *v *= 0.5;
        }
        let ne = self.g.n_expert as usize;
        let mut n = 0;
        for l in 0..self.layers.len() {
            for x in 0..ne {
                let u = self.usage[l * ne + x].load(Relaxed);
                if u > 0 {
                    *prof.entry((l, x)).or_insert(0.0) += u as f64;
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

    /// Profile lap: waits for the GPU and adds the time since `t` to layer `l`'s category `cat` (no-op unless NS_PROFILE=1)
    fn lap(&self, cd: &Card, l: usize, cat: usize, t: &mut Instant) {
        if self.pf {
            let _ = cd.gpu.sync();
            let w = self.cur_wide.load(Relaxed) as usize;
            self.lay.lock().unwrap()[w][l][cat] += t.elapsed().as_secs_f64();
            *t = Instant::now();
        }
    }

    // ---- kernels

    fn rms(&self, cd: &Card, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize, c: usize) -> Result<()> {
        // SAFETY: x, y hold rows * c floats and w c floats (the callers' sizes).
        let rc = unsafe { (self.k.rms_norm)(cd.gpu.raw(), x.fp(), w.fp(), y.fp(), rows as i64, c as i64, self.g.rms_eps as f32) };
        ffi::check(rc, "rms_norm")
    }

    /// LayerNorm with weight and bias (the indexer's), eps attention.layer_norm_epsilon; y may be x
    fn layer_norm(&self, cd: &Card, x: &DevBuf, wb: &(DevBuf, DevBuf), y: &DevBuf, rows: usize, c: usize) -> Result<()> {
        // SAFETY: x, y hold rows * c floats and the weight and bias c floats (the callers' sizes); each row is read before it is written.
        let rc = unsafe { (self.k.layer_norm)(cd.gpu.raw(), x.fp(), wb.0.fp(), wb.1.fp(), y.fp(), rows as i64, c as i64, self.g.norm_eps as f32) };
        ffi::check(rc, "layer_norm")
    }

    fn add(&self, cd: &Card, y: &DevBuf, x: &DevBuf, n: usize) -> Result<()> {
        // SAFETY: both hold n floats.
        ffi::check(unsafe { (self.k.add)(cd.gpu.raw(), y.fp(), x.fp(), n as i64) }, "add")
    }

    fn swiglu(&self, cd: &Card, gate: &DevBuf, up: &DevBuf, n: usize) -> Result<()> {
        // SAFETY: both hold n floats; out = gate in place; no limit.
        ffi::check(unsafe { (self.k.swiglu)(cd.gpu.raw(), gate.fp(), up.fp(), gate.fp(), n as i64, 0.0) }, "swiglu")
    }

    /// x [t, H, ...] rotated in place (`n_dims` values from `off` of each head of `head` floats, rows `row` apart), at positions p0..;
    /// `out` (nullable) also gets the rotated pairs (rows out_row, heads out_head floats apart)
    #[allow(clippy::too_many_arguments)]
    fn rope(&self, cd: &Card, x: &DevBuf, t: usize, h: usize, row: usize, head: usize, off: usize, n_dims: usize, p0: usize, out: Option<(&DevBuf, usize, usize)>) -> Result<()> {
        let r = &self.rope;
        let (op, orow, ohead) = out.map_or((std::ptr::null_mut(), 0, 0), |(b, rr, hh)| (b.fp(), rr as i64, hh as i64));
        // SAFETY: x holds t rows of `row` floats with h heads of `head` (the callers'); ff holds n_dims / 2 factors; out, when given, the rows it names.
        let rc = unsafe {
            (self.k.rope)(cd.gpu.raw(), x.fp(), t as i64, h as i64, row as i64, head as i64, off as i64, n_dims as i64, p0 as i64, r.base, r.freq_scale, r.ext, r.mscale, r.corr.0,
                          r.corr.1, cd.ff.fp().cast_const(), op, orow, ohead)
        };
        ffi::check(rc, "rope")
    }

    /// x [t, h, d] (rows `row` apart) times scalable softmax's s[h] * log(pos + 1) + b[h]
    #[allow(clippy::too_many_arguments)]
    fn ssmax(&self, cd: &Card, x: &DevBuf, t: usize, h: usize, d: usize, row: usize, sb: &(DevBuf, DevBuf), p0: usize) -> Result<()> {
        // SAFETY: x holds t rows of `row` >= h * d floats; s and b h floats.
        let rc = unsafe { (self.k.ssmax)(cd.gpu.raw(), x.fp(), t as i64, h as i64, d as i64, row as i64, sb.0.fp().cast_const(), sb.1.fp().cast_const(), p0 as i64) };
        ffi::check(rc, "ssmax")
    }

    /// Whether a matrix of this type and width has the shared decode-width kernel (Q8_1 activations)
    fn mmvq_ok(&self, ty: GType, cols: usize) -> bool {
        // SAFETY: plain query.
        cols.is_multiple_of(256) && ty != GType::F32 && unsafe { (self.k.mmvq_supported)(ty.code() as i32) } != 0
    }

    /// Whether the deepseek2 engine's decode-width kernel takes it (IQ1_S; its split Q8 activations)
    fn ds2_mmvq_ok(&self, ty: GType, cols: usize) -> bool {
        // SAFETY: plain query.
        ty != GType::F32 && unsafe { (self.k.ds2_mmvq_supported)(ty.code() as i32, cols as i64) } != 0
    }

    /// x [n, cols] as Q8_1 blocks (n at most 8 columns)
    fn quantize(&self, cd: &Card, x: &DevBuf, n: usize, cols: usize) -> Result<DevBuf> {
        // SAFETY: plain size query.
        let bytes = unsafe { (self.k.q8_1_bytes)(cols as i64, n as i64) };
        let q = cd.ar().bytes(bytes)?;
        // SAFETY: x holds n * cols floats (the callers'), q the blocks.
        ffi::check(unsafe { (self.k.quantize_q8_1)(cd.gpu.raw(), x.fp(), q.ptr(), cols as i64, n as i64) }, "quantize_q8_1")?;
        Ok(q)
    }

    /// x [n, cols] in deepseek2's split Q8 layout (n at most 8 columns)
    fn quantize_ds2(&self, cd: &Card, x: &DevBuf, n: usize, cols: usize) -> Result<DevBuf> {
        // SAFETY: plain size query.
        let bytes = unsafe { (self.k.ds2_q8_bytes)(cols as i64, n as i64) };
        let q = cd.ar().bytes(bytes)?;
        // SAFETY: x holds n * cols floats (the callers'), q the layout.
        ffi::check(unsafe { (self.k.ds2_quantize_q8)(cd.gpu.raw(), x.fp(), q.ptr(), cols as i64, n as i64) }, "ds2_quantize_q8")?;
        Ok(q)
    }

    /// y [n, rows] = the matrix at `w` (stored blocks of `ty`, `rows` rows of `cols`) . the n columns of `xq`
    #[allow(clippy::too_many_arguments)]
    fn mmvq_at(&self, cd: &Card, ty: GType, w: *const u8, xq: &DevBuf, cols: usize, rows: usize, n: usize, y: &DevBuf) -> Result<()> {
        y.bounds(0, n * rows * 4)?;
        // SAFETY: w is a device matrix of rows * cols values (the callers' slices), xq the n columns, y checked.
        let rc = unsafe { (self.k.mmvq)(cd.gpu.raw(), ty.code() as i32, w.cast(), xq.ptr().cast_const(), y.fp(), cols as i64, rows as i64, n as i64) };
        ffi::check(rc, "mmvq")
    }

    /// As mmvq_at, deepseek2's kernel against its split Q8 layout
    #[allow(clippy::too_many_arguments)]
    fn ds2_mmvq_at(&self, cd: &Card, ty: GType, w: *const u8, xs: &DevBuf, cols: usize, rows: usize, n: usize, y: &DevBuf) -> Result<()> {
        y.bounds(0, n * rows * 4)?;
        // SAFETY: as mmvq_at.
        let rc = unsafe { (self.k.ds2_mmvq)(cd.gpu.raw(), ty.code() as i32, w.cast(), xs.ptr().cast_const(), y.fp(), cols as i64, rows as i64, n as i64) };
        ffi::check(rc, "ds2_mmvq")
    }

    /// A decode-width product of the stored matrix at `w` with x's n columns, by whichever kernel takes the type; the
    /// activation's quantized forms made once and kept in `xq` (Q8_1) / `xs` (split Q8) for the next product of x
    #[allow(clippy::too_many_arguments)]
    fn dec_product(&self, cd: &Card, ty: GType, w: *const u8, x: &DevBuf, xq: &mut Option<DevBuf>, xs: &mut Option<DevBuf>, cols: usize, rows: usize, n: usize, y: &DevBuf) -> Result<()> {
        if self.mmvq_ok(ty, cols) {
            if xq.is_none() {
                *xq = Some(self.quantize(cd, x, n, cols)?);
            }
            self.mmvq_at(cd, ty, w, xq.as_ref().unwrap(), cols, rows, n, y)
        } else {
            if xs.is_none() {
                *xs = Some(self.quantize_ds2(cd, x, n, cols)?);
            }
            self.ds2_mmvq_at(cd, ty, w, xs.as_ref().unwrap(), cols, rows, n, y)
        }
    }

    /// y [t, rows] = x [t, cols] . W^T
    fn matmul(&self, cd: &Card, w: &Mat, x: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        if x.floats() < t * w.cols || y.floats() < t * w.rows {
            return Err(e(format!("matmul {}x{}: buffers of {} and {} floats for {t} rows", w.rows, w.cols, x.floats(), y.floats())));
        }
        let raw = cd.gpu.raw();
        if w.ty == GType::F32 {
            // decode widths a row at a time: oneMKL picks its kernel by the row count, and a verify pass's rows must be the one-token passes' own
            let per = if t <= 8 { 1 } else { t };
            for r0 in (0..t).step_by(per) {
                // SAFETY: sizes checked above; w holds rows * cols floats; rows r0..r0 + per of x and y.
                let rc = unsafe { (self.k.gemm)(raw, per as i64, w.rows as i64, w.cols as i64, x.fp().add(r0 * w.cols), w.cols as i64, w.buf.fp(), y.fp().add(r0 * w.rows), w.rows as i64, 0) };
                ffi::check(rc, "gemm")?;
            }
            return Ok(());
        }
        if t <= 8 && (self.mmvq_ok(w.ty, w.cols) || self.ds2_mmvq_ok(w.ty, w.cols)) {
            let m = cd.ar().mark();
            let (mut xq, mut xs) = (None, None);
            self.dec_product(cd, w.ty, w.buf.ptr().cast::<u8>().cast_const(), x, &mut xq, &mut xs, w.cols, w.rows, t, y)?;
            cd.ar().rewind(m);
            return Ok(());
        }
        // a prompt pass: the matrix a chunk of rows at a time and the activations as half, the half GEMM
        let row_bytes = w.ty.bytes(w.cols as u64).ok_or_else(|| e("row bytes"))? as usize;
        let chunk = ((48 << 20) / (w.cols * 2)).max(1);
        let m = cd.ar().mark();
        let x16 = cd.ar().bytes(t * w.cols * 2)?;
        let tmp = cd.ar().bytes(chunk.min(w.rows) * w.cols * 2)?;
        // SAFETY: x holds t * cols floats, x16 as many halves.
        ffi::check(unsafe { (self.k.to_f16)(raw, x.fp(), x16.ptr().cast::<u16>(), (t * w.cols) as i64) }, "to_f16")?;
        let mut r0 = 0;
        while r0 < w.rows {
            let nr = chunk.min(w.rows - r0);
            // SAFETY: the byte range of rows [r0, r0 + nr) is inside w.buf.
            let src = unsafe { w.buf.ptr().cast::<u8>().add(r0 * row_bytes).cast_const().cast() };
            dequant_f16(self.k, raw, w.ty, src, nr * w.cols, tmp.ptr().cast::<u16>())?;
            // SAFETY: tmp holds nr * cols halves; y has the t * rows floats checked above.
            ffi::check(unsafe { (self.k.gemm_f16)(raw, t as i64, nr as i64, w.cols as i64, x16.ptr().cast::<u16>().cast_const(), w.cols as i64, tmp.ptr().cast::<u16>().cast_const(),
                                                  y.fp().add(r0), w.rows as i64, 0) }, "gemm_f16")?;
            r0 += nr;
        }
        cd.ar().rewind(m);
        Ok(())
    }

    /// Products of several matrices with one activation `x` of `t` rows: decode widths quantize it once
    fn products(&self, cd: &Card, x: &DevBuf, t: usize, mats: &[(&Mat, &DevBuf)]) -> Result<()> {
        let cols = mats[0].0.cols;
        if t > 8 || mats.iter().any(|(w, _)| w.cols != cols) {
            for (w, y) in mats {
                self.matmul(cd, w, x, t, y)?;
            }
            return Ok(());
        }
        let m = cd.ar().mark();
        let (mut xq, mut xs) = (None, None);
        for (w, y) in mats {
            if self.mmvq_ok(w.ty, w.cols) || self.ds2_mmvq_ok(w.ty, w.cols) {
                self.dec_product(cd, w.ty, w.buf.ptr().cast::<u8>().cast_const(), x, &mut xq, &mut xs, w.cols, w.rows, t, y)?;
            } else {
                self.matmul(cd, w, x, t, y)?;
            }
        }
        cd.ar().rewind(m);
        Ok(())
    }

    /// y [n, rows] = x16 [n, cols] . W^T for a matrix of stored blocks at `wp`: expanded to fp16 on the GPU, multiplied by oneMKL
    fn half_product(&self, cd: &Card, w: &Experts, wp: *const u8, x16: &DevBuf, n: usize, y: &DevBuf) -> Result<()> {
        let m = cd.ar().mark();
        let nv = w.rows * w.cols;
        let w16 = cd.ar().bytes(nv * 2)?;
        dequant_f16(self.k, cd.gpu.raw(), w.ty, wp.cast(), nv, w16.ptr().cast::<u16>())?;
        // SAFETY: w16 holds the rows * cols halves; x16 n * cols, y n * rows.
        ffi::check(unsafe { (self.k.gemm_f16)(cd.gpu.raw(), n as i64, w.rows as i64, w.cols as i64, x16.ptr().cast::<u16>().cast_const(), w.cols as i64,
                                              w16.ptr().cast::<u16>().cast_const(), y.fp(), w.rows as i64, 0) }, "gemm_f16")?;
        cd.ar().rewind(m);
        Ok(())
    }

    fn embed(&self, cd: &Card, tokens: &[u32]) -> Result<DevBuf> {
        let c = &self.embd;
        let row = c.ty.bytes(c.cols as u64).ok_or_else(|| e("embedding row"))? as usize;
        let t = self.file.tensor(&c.name).ok_or_else(|| e("token_embd missing"))?;
        let mut host = vec![0u8; tokens.len() * row];
        for (i, &tok) in tokens.iter().enumerate() {
            if tok as u64 >= self.g.n_vocab {
                return Err(e(format!("token {tok} outside the vocabulary of {}", self.g.n_vocab)));
            }
            self.file.read_into(t, tok as u64 * row as u64, &mut host[i * row..(i + 1) * row]).map_err(|x| e(x.0))?;
        }
        let raw = DevBuf::new(&cd.gpu, host.len())?;
        raw.write(0, &host)?;
        let x = DevBuf::f32(&cd.gpu, tokens.len() * c.cols)?;
        // SAFETY: raw holds tokens * row bytes = tokens * cols values of the type; x tokens * cols floats.
        let rc = unsafe { (self.k.dequant)(cd.gpu.raw(), c.ty.code() as i32, raw.ptr().cast_const(), tokens.len() * c.cols, x.fp()) };
        ffi::check(rc, "dequant (embedding)")?;
        cd.gpu.sync()?;
        Ok(x)
    }

    // ---- the attention

    /// A full layer's lightning indexer over `t` rows at positions p0..: its keys always go into the layer's key cache
    /// (a later row may need them); the selection only when a row sees more than top_k positions (else every position
    /// is selected - llama.cpp's top_k of min(n_kv, top_k) keeps them all - and `sel` is None)
    #[allow(clippy::too_many_arguments)]
    fn indexer(&self, cd: &Card, l: usize, ix: &Indexer, ik: &DevBuf, xn: &DevBuf, t: usize, p0: usize, tap: Tap) -> Result<Option<Sel>> {
        let g = &self.g;
        let (hi, di, c) = (g.idx_heads as usize, g.idx_dim as usize, g.n_embd as usize);
        let rot = g.rot(l) as usize;
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let mk = a.mark();
        // the keys: attn_k, LayerNorm, the rotated part first ([rope | nope]); the Hadamard rotation llama.cpp puts on
        // both q and k is orthonormal - their products, all the indexer reads, are the same without it
        let kf = a.f32(t * di)?;
        self.matmul(cd, &ix.k, xn, t, &kf)?;
        self.layer_norm(cd, &kf, &ix.k_norm, &kf, t, di)?;
        if rot > 0 {
            self.rope(cd, &kf, t, 1, di, di, 0, rot, p0, None)?;
        }
        tap(&format!("indexer_k-{l}"), &kf)?;
        ik.bounds((p0 + t) * di * 2 - t * di * 2, t * di * 2)?;
        // SAFETY: kf holds t * di floats; the key cache's rows p0..p0 + t are inside it (checked).
        ffi::check(unsafe { (self.k.to_f16)(raw, kf.fp(), ik.ptr().cast::<u16>().add(p0 * di), (t * di) as i64) }, "to_f16 indexer keys")?;
        let n = p0 + t;
        if n <= g.idx_topk as usize || !dsa_on() {
            a.rewind(mk);
            return Ok(None);
        }
        // the queries: LayerNorm of the normed input, q_b, the scalable softmax's scale, the rotation; the head weights
        let qn = a.f32(t * c)?;
        self.layer_norm(cd, xn, &ix.q_norm, &qn, t, c)?;
        let iq = a.f32(t * hi * di)?;
        self.matmul(cd, &ix.qb, &qn, t, &iq)?;
        self.ssmax(cd, &iq, t, hi, di, hi * di, &ix.ssmax, p0)?;
        if rot > 0 {
            self.rope(cd, &iq, t, hi, hi * di, di, 0, rot, p0, None)?;
        }
        let wts = a.f32(t * hi)?;
        self.matmul(cd, &ix.proj, xn, t, &wts)?;
        let nw = n.div_ceil(32);
        let bits = DevBuf::new(&cd.gpu, t * nw * 4)?;
        let cnt: Vec<u8> = (0..t).flat_map(|i| ((p0 + i + 1) as i32).to_le_bytes()).collect();
        let cb = a.bytes(cnt.len())?;
        cb.write_async(0, &cnt)?;
        let wscale = 1.0 / ((di * hi) as f32).sqrt();
        let rb = ((128usize << 20) / (n * 4)).clamp(1, t);
        let mark = a.mark();
        for r0 in (0..t).step_by(rb) {
            a.rewind(mark);
            let tr = rb.min(t - r0);
            let sc = a.f32(tr * n)?;
            // SAFETY: iq holds t rows of hi * di floats, the key cache n rows of di halves, wts t * hi floats; sc tr rows of n; the counts t
            // entries; bits t rows of nw words.
            unsafe {
                ffi::check((self.k.idx_score)(raw, iq.fp().add(r0 * hi * di).cast_const(), ik.ptr().cast::<u16>().cast_const(), wts.fp().add(r0 * hi).cast_const(), wscale, sc.fp(),
                                              tr as i64, hi as i64, di as i64, (p0 + r0) as i64, n as i64, n as i64), "idx_score")?;
                ffi::check((self.k.topk_bits)(raw, sc.fp().cast_const(), n as i64, cb.ptr().cast::<i32>().cast_const().add(r0), tr as i64, g.idx_topk as i64,
                                              bits.ptr().cast::<u32>().add(r0 * nw), nw as i64), "topk_bits")?;
            }
        }
        // the bits outlive the arena's rewind: the GPU finishes with the scores before the next pass reuses the arena
        a.rewind(mk);
        Ok(Some(Sel { bits, nw }))
    }

    /// y_h [t, n] = x_h [t, k] . w_h^T (w_h [n][k] halves, the heads' tables back to back), for each of `nh` heads; x's rows
    /// `ldx` apart (head h at column h * hx), y's `ldy` (head h at h * hy). oneMKL wants a batch's outputs apart, so decode
    /// widths go a row at a time (the heads one batch: a verify pass's rows equal one-token passes), wider passes a head
    /// at a time (its rows one product) - deepseek2's split.
    ///
    /// # Safety
    /// x holds t rows of ldx halves, w nh tables of n * k halves, y t rows of ldy floats; hx * nh <= ldx, hy * nh <= ldy.
    #[allow(clippy::too_many_arguments)]
    unsafe fn per_head(&self, raw: *mut std::ffi::c_void, t: usize, nh: usize, n: usize, k: usize, x: *const u16, ldx: usize, hx: usize, w: *const u16, y: *mut f32,
                       ldy: usize, hy: usize, what: &str) -> Result<()> {
        if t <= 8 {
            for r in 0..t {
                // SAFETY: row r of x and y, every head's table (the caller's bounds).
                ffi::check(unsafe { (self.k.gemm_batch_h)(raw, nh as i64, 1, 1, n as i64, k as i64, x.add(r * ldx), hx as i64, hx as i64, w, k as i64, (n * k) as i64,
                                                          y.add(r * ldy), hy as i64, hy as i64, 0) }, what)?;
            }
        } else {
            for h in 0..nh {
                // SAFETY: head h's columns of x and y over t rows, its table (the caller's bounds).
                ffi::check(unsafe { (self.k.gemm_f16)(raw, t as i64, n as i64, k as i64, x.add(h * hx), ldx as i64, w.add(h * n * k), y.add(h * hy), ldy as i64, 0) }, what)?;
            }
        }
        Ok(())
    }

    /// MLA over `t` rows at positions p0.. (the absorbed form: queries into the latent space by k_b, attention over the
    /// latent cache - this layer's or its kv source's -, values out by v_b), the indexer's selection `sel` applied
    #[allow(clippy::too_many_arguments)]
    fn mla(&self, cd: &Card, l: usize, w: &Mla, s: &Session, xn: &DevBuf, t: usize, p0: usize, sel: &mut Option<Sel>, tap: Tap) -> Result<DevBuf> {
        let g = &self.g;
        let (nh, qh, vh, lat) = (g.n_head as usize, g.q_head as usize, g.v_head as usize, g.kv_lora as usize);
        let rot = g.rot(l) as usize;
        let nope = qh - rot;
        let d = lat + rot;
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let scale = 1.0 / (qh as f32).sqrt();
        let mut tm = Instant::now();
        // the output first, the temporaries after it: they go back before the MoE (a prompt pass holds one or the other)
        let o = a.f32(t * g.n_embd as usize)?;
        let mk = a.mark();
        if let Some(ix) = &w.idx {
            let ik = s.st[l].ik.as_ref().ok_or_else(|| e(format!("layer {l}: no indexer key cache")))?;
            *sel = self.indexer(cd, l, ix, ik, xn, t, p0, &mut *tap)?;
        }
        self.lap(cd, l, 1, &mut tm);
        let q = a.f32(t * nh * qh)?;
        let cache = s.st[g.kv_src[l]].c.as_ref().ok_or_else(|| e(format!("layer {l}: its kv source {} has no cache", g.kv_src[l])))?;
        match &w.kva {
            Some((kva, norm)) => {
                let kv = a.f32(t * (lat + rot))?;
                self.products(cd, xn, t, &[(&w.q, &q), (kva, &kv)])?;
                cache.bounds((p0 + t) * d * 2 - t * d * 2, t * d * 2)?;
                let r = &self.rope;
                // SAFETY: kv holds t rows of lat + rot floats; the cache's rows p0..p0 + t are inside it (checked); ff rot / 2 factors.
                ffi::check(unsafe { (self.k.kv_store)(raw, kv.fp(), norm.fp(), g.rms_eps as f32, cache.ptr().cast::<u16>(), t as i64, lat as i64, rot as i64, p0 as i64, r.base,
                                                      r.freq_scale, r.ext, r.mscale, r.corr.0, r.corr.1, cd.ff.fp().cast_const()) }, "kv_store")?;
            }
            None => self.matmul(cd, &w.q, xn, t, &q)?,
        }
        // the scalable softmax's scale on the whole query (linear: the same as on the absorbed query llama.cpp scales)
        self.ssmax(cd, &q, t, nh, qh, nh * qh, &w.ssmax, p0)?;
        tap(&format!("q-{l}"), &q)?;
        // the queries [t, heads, lat + rot]: the rotated part straight from the rotation, the absorbed one by k_b
        let qf = a.f32(t * nh * d)?;
        if rot > 0 {
            let qf_rope = qf.view(lat * 4, (t * nh * d - lat) * 4)?;
            self.rope(cd, &q, t, nh, nh * qh, qh, nope, rot, p0, Some((&qf_rope, nh * d, d)))?;
        }
        let q16 = a.bytes(t * nh * qh * 2)?;
        // SAFETY: t * nh * qh floats into halves.
        ffi::check(unsafe { (self.k.to_f16)(raw, q.fp(), q16.ptr().cast::<u16>(), (t * nh * qh) as i64) }, "to_f16 q")?;
        // q~ [t, lat] = q_nope [t, nope] . k_b[h]^T ([lat][nope])
        // SAFETY: the heads' columns of q16 (rows nh * qh apart, heads qh), the k_b tables ([nh][lat][nope] halves), qf's latent columns (rows nh * d, heads d).
        unsafe { self.per_head(raw, t, nh, lat, nope, q16.ptr().cast::<u16>().cast_const(), nh * qh, qh, w.kb.ptr().cast::<u16>().cast_const(), qf.fp(), nh * d, d, "gemm q~")? };
        self.lap(cd, l, 0, &mut tm);
        let (bp, nw) = sel.as_ref().map_or((std::ptr::null(), 0), |s| (s.bits.ptr().cast::<u32>().cast_const(), s.nw));
        let u = a.f32(t * nh * lat)?;
        if t <= 8 && attend_direct() {
            // SAFETY: qf [t, nh, d], the cache p0 + t rows of d halves, u t * nh * lat floats; the bits t rows of nw words when given.
            ffi::check(unsafe { (self.k.mla_attend)(raw, qf.fp().cast_const(), cache.ptr().cast::<u16>().cast_const(), u.fp(), t as i64, nh as i64, lat as i64, d as i64, p0 as i64,
                                                    scale, bp, nw as i64) }, "mla_attend")?;
        } else {
            let qhh = a.bytes(t * nh * d * 2)?;
            // SAFETY: t * nh * d floats into halves.
            ffi::check(unsafe { (self.k.to_f16)(raw, qf.fp(), qhh.ptr().cast::<u16>(), (t * nh * d) as i64) }, "to_f16 qf")?;
            let n = p0 + t;
            let cap = cache.len / (d * 2);
            // decode widths a row at a time, each over its own positions (a verify pass's rows equal one-token passes)
            let nc_of = |r0: usize| if t <= 8 { (p0 + r0 + 1).next_multiple_of(64).min(cap) } else { n.next_multiple_of(64).min(cap) };
            let rb = if t <= 8 { 1 } else { ((128usize << 20) / (nh * nc_of(0) * 4)).clamp(1, t) };
            let cnt: Vec<u8> = (0..t).flat_map(|i| ((p0 + i + 1) as i32).to_le_bytes()).collect();
            let cb = a.bytes(cnt.len())?;
            cb.write_async(0, &cnt)?;
            let mark = a.mark();
            for r0 in (0..t).step_by(rb) {
                a.rewind(mark);
                let tr = rb.min(t - r0);
                let nc = nc_of(r0);
                let sc = a.f32(tr * nh * nc)?;
                let ph = a.bytes(tr * nh * nc * 2)?;
                let rbp = if bp.is_null() { bp } else { bp.wrapping_add(r0 * nw) };
                // SAFETY: scores [tr * nh, nc] = qhh rows . the cache's first nc rows^T; the selected softmax over each row's own count; the latents
                // u [tr * nh, lat] = p . the cache's latent columns (rows d apart).
                unsafe {
                    ffi::check((self.k.gemm_f16)(raw, (tr * nh) as i64, nc as i64, d as i64, qhh.ptr().cast::<u16>().cast_const().add(r0 * nh * d), d as i64, cache.ptr().cast::<u16>().cast_const(),
                                                 sc.fp(), nc as i64, 0), "gemm_f16 scores")?;
                    ffi::check((self.k.softmax_sel)(raw, sc.fp(), tr as i64, nh as i64, nc as i64, cb.ptr().cast::<i32>().cast_const().add(r0), scale, rbp, nw as i64), "softmax_sel")?;
                    ffi::check((self.k.to_f16)(raw, sc.fp(), ph.ptr().cast::<u16>(), (tr * nh * nc) as i64), "to_f16 p")?;
                    ffi::check((self.k.gemm_batch_h)(raw, 1, 0, (tr * nh) as i64, lat as i64, nc as i64, ph.ptr().cast::<u16>().cast_const(), nc as i64, (tr * nh * nc) as i64,
                                                     cache.ptr().cast::<u16>().cast_const(), d as i64, (nc * d) as i64, u.fp().add(r0 * nh * lat), lat as i64, (tr * nh * lat) as i64, 0),
                               "gemm u")?;
                }
            }
            a.rewind(mark);
        }
        self.lap(cd, l, 1, &mut tm);
        let uh = a.bytes(t * nh * lat * 2)?;
        // SAFETY: t * nh * lat floats into halves.
        ffi::check(unsafe { (self.k.to_f16)(raw, u.fp(), uh.ptr().cast::<u16>(), (t * nh * lat) as i64) }, "to_f16 u")?;
        let oh = a.f32(t * nh * vh)?;
        // out [t, vh] = u_h [t, lat] . v_b[h]^T ([vh][lat])
        // SAFETY: the heads' columns of uh (rows nh * lat apart), the v_b tables ([nh][vh][lat] halves), oh's columns (rows nh * vh apart).
        unsafe { self.per_head(raw, t, nh, vh, lat, uh.ptr().cast::<u16>().cast_const(), nh * lat, lat, w.vb.ptr().cast::<u16>().cast_const(), oh.fp(), nh * vh, vh, "gemm v")? };
        self.matmul(cd, &w.o, &oh, t, &o)?;
        self.lap(cd, l, 0, &mut tm);
        tap(&format!("attn_out-{l}"), &o)?;
        a.rewind(mk);
        Ok(o)
    }

    // ---- the feed-forward

    fn dense(&self, cd: &Card, d: &Dense, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let a = cd.ar();
        let f = d.gate.rows;
        if let Some(sf) = self.k.silo.as_ref().filter(|_| t <= 8 && fuse_on()) {
            let cols = d.gate.cols;
            // SAFETY: plain queries.
            let ok = d.gate.ty == GType::Q8_0 && d.up.ty == GType::Q8_0 && d.up.cols == cols && d.up.rows == f && self.mmvq_ok(d.down.ty, f)
                && unsafe { (sf.q80_multi_supported)(2, cols as i64, t as i64) != 0 && (sf.swiglu_q_supported)((t * f) as i64) != 0 };
            if ok {
                let raw = cd.gpu.raw();
                let gt = a.f32(t * f)?;
                let up = a.f32(t * f)?;
                let xq = self.quantize(cd, x, t, cols)?;
                let w = [d.gate.buf.ptr().cast_const(), d.up.buf.ptr().cast_const()];
                let y = [gt.fp(), up.fp()];
                let rows = [f as i64, f as i64];
                // SAFETY: the host arrays hold the 2 matrices ([f, cols] Q8_0 each), their outputs (t * f floats each) and row counts; xq the t columns.
                ffi::check(unsafe { (sf.q80_multi)(raw, 2, w.as_ptr(), y.as_ptr(), rows.as_ptr(), xq.ptr().cast_const(), cols as i64, t as i64) }, "q80_multi gate|up")?;
                // SAFETY: plain size query.
                let hq = a.bytes(unsafe { (self.k.q8_1_bytes)(f as i64, t as i64) })?;
                // SAFETY: gt, up hold t * f floats, hq their Q8_1 blocks.
                ffi::check(unsafe { (sf.swiglu_q)(raw, gt.fp(), up.fp().cast_const(), hq.ptr(), (t * f) as i64) }, "swiglu_q")?;
                let out = a.f32(t * d.down.rows)?;
                self.mmvq_at(cd, d.down.ty, d.down.buf.ptr().cast::<u8>().cast_const(), &hq, f, d.down.rows, t, &out)?;
                return Ok(out);
            }
        }
        let gt = a.f32(t * f)?;
        let up = a.f32(t * f)?;
        self.products(cd, x, t, &[(&d.gate, &gt), (&d.up, &up)])?;
        self.swiglu(cd, &gt, &up, t * f)?;
        let out = a.f32(t * d.down.rows)?;
        self.matmul(cd, &d.down, &gt, t, &out)?;
        Ok(out)
    }

    /// One expert's three products for the `list` of (token, weight, rank), placed into the rank planes `ys` (queued on the card; no wait)
    #[allow(clippy::too_many_arguments)]
    fn expert_compute(&self, cd: &Card, m: &Moe, base: *const u8, x: &DevBuf, ys: &DevBuf, plane: usize, list: &[(i32, f32, i32)]) -> Result<()> {
        let c = self.g.n_embd as usize;
        let fe = m.gate.rows;
        let (off_up, off_down, _) = m.layout();
        // SAFETY: the gate matrix's place inside the slot (0, or its page offset under NS_ML4_DIRECT_ZC).
        let gbase = unsafe { base.add(m.off_gate()) };
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let n = list.len();
        let mk = a.mark();
        let mut meta: Vec<u8> = Vec::with_capacity(n * 12);
        meta.extend(list.iter().flat_map(|(i, _, _)| i.to_le_bytes()));
        meta.extend(list.iter().flat_map(|(_, w, _)| w.to_le_bytes()));
        meta.extend(list.iter().flat_map(|(_, _, r)| r.to_le_bytes()));
        let mb = a.bytes(meta.len())?;
        mb.write_async(0, &meta)?;
        let (ib, wb, rb) = (mb.view(0, n * 4)?, mb.view(n * 4, n * 4)?, mb.view(n * 8, n * 4)?);
        let eo = a.f32(n * c)?;
        let gt = a.f32(n * fe)?;
        let up = a.f32(n * fe)?;
        let dec = n <= 8 && [&m.gate, &m.up, &m.down].iter().all(|w| self.mmvq_ok(w.ty, w.cols) || self.ds2_mmvq_ok(w.ty, w.cols));
        if dec {
            // decode width: the products straight from the stored blocks (IQ1_S by deepseek2's kernel)
            let xe = a.f32(n * c)?;
            // SAFETY: x holds t rows of c floats, the indices are tokens < t; xe holds n * c floats.
            ffi::check(unsafe { (self.k.gather)(raw, x.fp(), ib.ptr().cast::<i32>().cast_const(), xe.fp(), n as i64, c as i64) }, "gather")?;
            let (mut xq, mut xs) = (None, None);
            self.dec_product(cd, m.gate.ty, gbase, &xe, &mut xq, &mut xs, c, fe, n, &gt)?;
            // SAFETY: base + off_up is inside the slot (total bytes).
            self.dec_product(cd, m.up.ty, unsafe { base.add(off_up) }, &xe, &mut xq, &mut xs, c, fe, n, &up)?;
            self.swiglu(cd, &gt, &up, n * fe)?;
            let (mut hq, mut hs) = (None, None);
            // SAFETY: base + off_down is inside the slot.
            self.dec_product(cd, m.down.ty, unsafe { base.add(off_down) }, &gt, &mut hq, &mut hs, fe, c, n, &eo)?;
        } else {
            let xe = a.bytes(n * c * 2)?;
            // SAFETY: x holds t rows of c floats and the indices are tokens < t; xe holds n * c halves.
            ffi::check(unsafe { (self.k.gather_f16)(raw, x.fp(), ib.ptr().cast::<i32>().cast_const(), xe.ptr().cast::<u16>(), n as i64, c as i64) }, "gather_f16")?;
            self.half_product(cd, &m.gate, gbase, &xe, n, &gt)?;
            // SAFETY: inside the slot.
            self.half_product(cd, &m.up, unsafe { base.add(off_up) }, &xe, n, &up)?;
            self.swiglu(cd, &gt, &up, n * fe)?;
            let h16 = a.bytes(n * fe * 2)?;
            // SAFETY: gt holds n * fe floats, h16 n * fe halves.
            ffi::check(unsafe { (self.k.to_f16)(raw, gt.fp(), h16.ptr().cast::<u16>(), (n * fe) as i64) }, "to_f16")?;
            // SAFETY: inside the slot.
            self.half_product(cd, &m.down, unsafe { base.add(off_down) }, &h16, n, &eo)?;
        }
        // SAFETY: ys holds `used` planes of t rows of c floats; eo n rows; idx, w and rank n entries, ranks below `used`.
        ffi::check(unsafe { (self.k.scatter_rank)(raw, ys.fp(), eo.fp(), ib.ptr().cast::<i32>().cast_const(), wb.fp(), rb.ptr().cast::<i32>().cast_const(), n as i64, c as i64, plane as i64) },
                   "scatter_rank")?;
        a.rewind(mk);
        Ok(())
    }

    /// The MoE half of layer `l`: the router, the shared expert, the routed experts from wherever they are; returns
    /// moe + shared + `res` (the residual) in `out`
    #[allow(clippy::too_many_arguments)]
    fn moe(&self, cd: &Card, l: usize, m: &Moe, x: &DevBuf, res: &DevBuf, out: &DevBuf, t: usize, tap: Tap) -> Result<()> {
        let g = &self.g;
        let (ne, used, c) = (g.n_expert as usize, g.n_expert_used as usize, g.n_embd as usize);
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let mut tm = Instant::now();
        // one token: the next layer's routing guessed beside this one's (its norm and router on this layer's residual, when the
        // next layer is on this card), the two read back at once
        let guess: Option<&Moe> = match self.layers.get(l + 1) {
            Some(Layer { ffn: Ffn::Moe(nm), .. }) if t == 1 && ahead() > 0 && self.owner.get(l + 1) == Some(&self.owner[l]) && !self.ahead_paused() => Some(&**nm),
            _ => None,
        };
        // the guess made with this layer's router read-back (from the residual), or later (from residual + shared expert)
        let gin: Option<&Moe> = guess.filter(|_| !ahead_src_sh());
        let logits = a.f32(t * ne + if gin.is_some() { ne } else { 0 })?;
        let own = logits.view(0, t * ne * 4)?;
        self.matmul(cd, &m.router, x, t, &own)?;
        if let Some(nm) = gin {
            let gx = a.f32(c)?;
            self.rms(cd, res, &self.layers[l + 1].ffn_norm, &gx, 1, c)?;
            self.matmul(cd, &nm.router, &gx, 1, &logits.view(t * ne * 4, ne * 4)?)?;
        }
        tap(&format!("ffn_moe_logits-{l}"), &own)?;
        // NS_PROFILE=gpu: the attention half ran from the last layer's end to here; the read-back's latency from here to `st_a`
        let st_r = if t == 1 { self.gstamp(cd) } else { -1 };
        if st_r >= 0 {
            let mut le = self.last_e.lock().unwrap();
            if let Some((ci, tk)) = le.take().filter(|p| p.0 == self.owner[l]) {
                self.gpend.lock().unwrap().push((ci, l, GK_ATTN, tk, st_r));
            }
        }
        let tw0 = Instant::now();
        // each row's picks, and the next layer's guessed ones: routed on the card (the silo) or the logits read back
        let rows = t + gin.is_some() as usize;
        // SAFETY: plain query.
        let on_card = self.k.silo.as_ref().filter(|f| {
            silo_route_on() && g.expert_norm && g.expert_scale == 1.0 && (guess.is_none() || ahead() <= used) && unsafe { (f.route_supported)(ne as i64, used as i64) } != 0
        });
        let routes: Vec<Vec<(usize, f32)>> = match on_card {
            Some(sf) => {
                // the picks and their weights side by side: one read-back, not two
                let n = rows * used;
                let both = a.bytes(n * 8)?;
                let (ids, ws) = (both.view(0, n * 4)?, both.view(n * 4, n * 4)?);
                // SAFETY: logits holds rows rows of ne floats; ids and ws rows * used entries.
                ffi::check(unsafe { (sf.route)(raw, logits.fp().cast_const(), ids.ptr().cast::<i32>(), ws.fp(), rows as i64, ne as i64, used as i64) }, "route")?;
                let mut ib = vec![0u8; n * 8];
                both.read(0, &mut ib)?;
                let word = |i: usize| [ib[4 * i], ib[4 * i + 1], ib[4 * i + 2], ib[4 * i + 3]];
                (0..rows)
                    .map(|r| (0..used).map(|k| {
                        let i = r * used + k;
                        (i32::from_le_bytes(word(i)).clamp(0, ne as i32 - 1) as usize, f32::from_le_bytes(word(n + i)))
                    }).collect())
                    .collect()
            }
            None => {
                let lg_all = logits.to_f32()?;
                let mut v: Vec<Vec<(usize, f32)>> = (0..t).map(|tok| route(&lg_all[tok * ne..(tok + 1) * ne], used, g.expert_norm, g.expert_scale)).collect();
                if gin.is_some() {
                    v.push(route(&lg_all[t * ne..], used.max(ahead()), g.expert_norm, g.expert_scale));
                }
                v
            }
        };
        if t == 1 {
            self.counts.rb_ns.fetch_add(tw0.elapsed().as_nanos() as u64, Relaxed);
        }
        let st_a = if st_r >= 0 { self.gstamp(cd) } else { -1 };
        if st_a >= 0 {
            self.gpend.lock().unwrap().push((self.owner[l], l, GK_RB, st_r, st_a));
        }
        let mut per: Vec<Vec<(i32, f32, i32)>> = vec![Vec::new(); ne];
        for (tok, picks) in routes.iter().take(t).enumerate() {
            for (r, &(i, w)) in picks.iter().enumerate() {
                per[i].push((tok as i32, w, r as i32));
            }
        }
        self.lap(cd, l, 2, &mut tm);
        // one plane a rank: every (rank, token) row is written by exactly one expert, and summed in rank order below
        let plane = t * c;
        let ys = a.f32(used * plane)?;
        let li = l - cd.layers.start;
        let need: Vec<usize> = (0..ne).filter(|&i| !per[i].is_empty()).collect();
        let (mut hot, mut miss): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let mut cache = cd.cache[li].lock().unwrap();
        let xprev: Vec<i64> = std::mem::take(&mut *cd.xdeps.lock().unwrap());
        if t == 1 && self.ahead_log.is_some() {
            // src layer rank expert weight in-the-file picked
            let mut out = self.alog.lock().unwrap();
            use std::fmt::Write;
            if let Some(gs) = self.glog.lock().unwrap().remove(&l) {
                for (r, (ex, w, file)) in gs.iter().enumerate() {
                    let _ = writeln!(out, "res {l} {r} {ex} {w:.4} {} {}", *file as u8, !per[*ex].is_empty() as u8);
                }
            }
            let mut pp = self.prev_picks.lock().unwrap();
            for (r, (ex, w)) in pp[l].iter().enumerate() {
                let _ = writeln!(out, "prev {l} {r} {ex} {w:.4} {} {}", cache.of[*ex].is_none() as u8, !per[*ex].is_empty() as u8);
            }
            pp[l] = routes[0].clone();
        }
        for &ex in &need {
            match cache.of[ex] {
                Some(si) => {
                    hot.push(ex);
                    let ctr = if cache.slots[si].vram { &self.counts.vram } else { &self.counts.pinned };
                    ctr.fetch_add(1, Relaxed);
                }
                None => miss.push(ex),
            }
            if t <= 8 {
                self.usage[l * ne + ex].fetch_add(1, Relaxed);
            } else if profile_prompts() {
                self.usage[l * ne + ex].fetch_add(per[ex].len() as u64, Relaxed);
            }
        }
        // NS_ML4_COLD_SKIP=W (APPROXIMATE, off by default): a one-token pass leaves out a file-tier expert whose routing
        // weight is under W - its rank plane stays zero (NS_ML4_COLD_RENORM=1: the kept experts' weights scaled up by
        // the left-out share); never every expert of a layer
        // (NS_ML4_COLD_SKIP_PROMPT: the same for prompt passes, an expert at most a few tokens picked, each under W)
        let (thr, maxn) = if t == 1 { (cold_skip(), usize::MAX) } else { (cold_skip_prompt(), cold_skip_prompt_max()) };
        if thr > 0.0 && !miss.is_empty() {
            let cold: Vec<usize> = miss.iter().copied().filter(|&ex| per[ex].len() <= maxn && per[ex].iter().all(|p| p.1 < thr)).collect();
            if !cold.is_empty() && cold.len() < need.len() {
                miss.retain(|ex| !cold.contains(ex));
                let zeros = vec![0u8; c * 4];
                let mut gone = 0.0f32;
                for &ex in &cold {
                    for &(tok, w, r) in &per[ex] {
                        ys.write_async((r as usize * plane + tok as usize * c) * 4, &zeros)?;
                        gone += w;
                    }
                    per[ex].clear();
                }
                if t == 1 && cold_renorm() && gone < 1.0 {
                    for ex in &need {
                        for p in per[*ex].iter_mut() {
                            p.1 /= 1.0 - gone;
                        }
                    }
                }
                let ctr = if t == 1 { &self.counts.cold_skipped } else { &self.counts.cold_skipped_prompt };
                ctr.fetch_add(cold.len() as u64, Relaxed);
            }
        }
        self.counts.file.fetch_add(miss.len() as u64, Relaxed);
        if t == 1 {
            self.counts.miss_hist[match miss.len() { 0 => 0, 1..=2 => 1, 3..=4 => 2, 5..=8 => 3, _ => 4 }].fetch_add(1, Relaxed);
        }
        // experts of this layer read ahead during the one before: their reads are taken over; the rest go in waves
        let mut pre: Vec<(usize, usize, Reads)> = Vec::new();
        if ahead() > 0 {
            let mut pfs = cd.pfs.lock().unwrap();
            if t == 1 {
                self.counts.ahead_wanted.fetch_add(miss.len() as u64, Relaxed);
            }
            miss.retain(|&ex| match pfs.map.remove(&(l, ex)) {
                Some((si, hs)) => {
                    // wanted now: its pieces no worker took yet go before any guess
                    store::promote(&hs);
                    pre.push((ex, si, hs));
                    false
                }
                None => true,
            });
            // this layer's guesses it did not use: what is not read yet is dropped (their places come back below)
            let gone: Vec<(usize, usize)> = pfs.map.keys().filter(|k| k.0 == l).copied().collect();
            let left = gone.len() as u64;
            for k in gone {
                if let Some(v) = pfs.map.remove(&k) {
                    v.1.iter().for_each(|h| h.cancel());
                    pfs.dead.push(v);
                }
            }
            if t == 1 {
                self.counts.ahead_used.fetch_add(pre.len() as u64, Relaxed);
                if ahead_auto() > 0 {
                    self.ahead_window(pre.len() as u64, left);
                }
            }
        }
        if t == 1 {
            let cu = &self.counts.card_uses[self.owner[l].min(1)];
            cu[2].fetch_add(miss.len() as u64, Relaxed);
            for &ex in &hot {
                let v = cache.slots[cache.of[ex].unwrap()].vram;
                cu[if v { 0 } else { 1 }].fetch_add(1, Relaxed);
            }
        }
        let slot = cd.slot;
        let total = m.layout().2;
        let ring = cd.stage.device_view(0, cd.stage.len)?;
        let waves: Vec<&[usize]> = miss.chunks(WAVE).collect();
        // a wave's reads, an expert's pieces apiece
        let issue = |k: usize| -> Vec<Option<Reads>> {
            waves[k]
                .iter()
                .enumerate()
                .map(|(j, &ex)| {
                    // SAFETY: the ring holds 2 * WAVE slots of `slot` >= an expert's bytes.
                    let dst = unsafe { ring.ptr().cast::<u8>().add(((k % 2) * WAVE + j) * slot) };
                    Some(spawn_reads(&self.reader, m.src(ex), dst, false))
                })
                .collect()
        };
        let tr = Instant::now();
        // this layer's own file reads (the waves), timed from the first issue to the last piece's end (achieved GB/s)
        let rd_t0 = store::now_ns();
        let rd_end = std::cell::Cell::new(0u64);
        let mut wait = 0.0;
        let mut inflight: Option<Vec<Option<Reads>>> = (!waves.is_empty()).then(|| issue(0));
        // the next layer's guessed experts that are in the file: chosen now (the gate: weight, lead), read as guesses - in the
        // pool's guessed queue, a few pieces deep - once this layer's own reads are in (NS_ML4_AHEAD_DEFER, default) or at once
        let pending: std::cell::RefCell<Vec<usize>> = std::cell::RefCell::new(Vec::new());
        let start_ahead = |r: &[(usize, f32)]| {
            let ncache = cd.cache[li + 1].lock().unwrap();
            if self.ahead_log.is_some() {
                self.glog.lock().unwrap().insert(l + 1, r.iter().map(|&(ex, w)| (ex, w, ncache.of[ex].is_none())).collect());
            }
            if ahead_dry() {
                return;
            }
            let (conf, margin) = ahead_gate();
            let pfs = cd.pfs.lock().unwrap();
            let mut p = pending.borrow_mut();
            for i in 0..ahead().min(r.len()) {
                let ex = r[i].0;
                if r[i].1 < conf || r[i].1 - r.get(i + 1).map_or(0.0, |x| x.1) < margin || ncache.of[ex].is_some() || pfs.map.contains_key(&(l + 1, ex)) || p.contains(&ex) {
                    continue;
                }
                p.push(ex);
            }
        };
        let fire = || {
            let p = std::mem::take(&mut *pending.borrow_mut());
            let Some(nm) = guess else { return };
            if p.is_empty() {
                return;
            }
            let mut pfs = cd.pfs.lock().unwrap();
            for ex in p {
                let Some(si) = pfs.free.pop() else { break };
                // SAFETY: slot si of the read-ahead region, past the ring's 2 * WAVE slots (the stage was sized for PF_SLOTS more).
                let dst = unsafe { ring.ptr().cast::<u8>().add((2 * WAVE + si) * slot) };
                pfs.map.insert((l + 1, ex), (si, spawn_reads(&self.reader, nm.src(ex), dst, true)));
                self.counts.ahead.fetch_add(1, Relaxed);
            }
        };
        if gin.is_some() {
            start_ahead(&routes[t]);
            if !ahead_defer() || waves.is_empty() {
                fire();
            }
        }
        // NS_PROFILE=gpu: the host's turn (routing, the places, issuing the reads) left the GPU without work from `st_a` to here
        if st_a >= 0 {
            let st_b = self.gstamp(cd);
            self.gpend.lock().unwrap().push((self.owner[l], l, GK_TURN, st_a, st_b));
        }
        // the shared expert and the experts already in VRAM run while the file is read and the pinned ones are copied
        let sh = self.dense(cd, &m.shared, x, t)?;
        // NS_ML4_AHEAD_SRC=sh: the guess from the residual plus the shared expert's output, routed and read back now
        if let (Some(nm), true) = (guess, ahead_src_sh()) {
            let gsum = a.f32(c)?;
            gsum.write_async(0, &vec![0u8; c * 4])?;
            // SAFETY: gsum, res and sh hold c floats.
            ffi::check(unsafe { (self.k.add)(raw, gsum.fp(), res.fp().cast_const(), c as i64) }, "add")?;
            // SAFETY: as above.
            ffi::check(unsafe { (self.k.add)(raw, gsum.fp(), sh.fp().cast_const(), c as i64) }, "add")?;
            let gx = a.f32(c)?;
            self.rms(cd, &gsum, &self.layers[l + 1].ffn_norm, &gx, 1, c)?;
            let gl = a.f32(ne)?;
            self.matmul(cd, &nm.router, &gx, 1, &gl)?;
            let gr: Vec<(usize, f32)> = match on_card {
                Some(sf) => {
                    let ids = a.bytes(used * 4)?;
                    let ws = a.f32(used)?;
                    // SAFETY: gl holds ne floats; ids and ws `used` entries.
                    ffi::check(unsafe { (sf.route)(raw, gl.fp().cast_const(), ids.ptr().cast::<i32>(), ws.fp(), 1, ne as i64, used as i64) }, "route")?;
                    let mut ib = vec![0u8; used * 4];
                    ids.read(0, &mut ib)?;
                    let wv = ws.to_f32()?;
                    (0..used).map(|k| (i32::from_le_bytes([ib[4 * k], ib[4 * k + 1], ib[4 * k + 2], ib[4 * k + 3]]).clamp(0, ne as i32 - 1) as usize, wv[k])).collect()
                }
                None => route(&gl.to_f32()?, used.max(ahead()), g.expert_norm, g.expert_scale),
            };
            start_ahead(&gr);
            if !ahead_defer() || waves.is_empty() {
                fire();
            }
        }
        enum Job {
            Pinned(usize, DevBuf),
            /// read ahead: the expert, its slot past the ring, its reads (taken when its copy is issued)
            Ahead(usize, usize, Option<Reads>),
            Wave(usize, usize, usize),
        }
        let mut jobs: Vec<Job> = Vec::new();
        let mut vram_hot: Vec<(usize, DevBuf)> = Vec::new();
        for &ex in &hot {
            let si = cache.of[ex].unwrap();
            let sl = &cache.slots[si];
            if sl.vram {
                vram_hot.push((ex, sl.buf.view(0, total)?));
                if sl.ready >= 0 {
                    ffi::await_ticket(raw, sl.ready)?;
                    cache.slots[si].ready = -1;
                }
            } else {
                jobs.push(Job::Pinned(ex, sl.buf.view(0, total)?));
            }
        }
        let used_slots: Vec<usize> = pre.iter().map(|p| p.1).collect();
        for (ex, si, hs) in pre {
            jobs.push(Job::Ahead(ex, si, Some(hs)));
        }
        for (k, w) in waves.iter().enumerate() {
            for (j, &ex) in w.iter().enumerate() {
                jobs.push(Job::Wave(ex, k, j));
            }
        }
        let njobs = jobs.len();
        // the jobs before the waves (pinned, read ahead)
        let npin = jobs.iter().filter(|j| !matches!(j, Job::Wave(..))).count();
        // the recency cache: an expert that comes into VRAM lands in an empty VRAM place of the layer (decode)
        let mut land: Vec<Option<(usize, DevBuf, i64)>> = (0..njobs).map(|_| None).collect();
        let mut src_ready: Vec<i64> = vec![-1; njobs];
        cache.clock += 1;
        let clock = cache.clock;
        for (ex, _) in &vram_hot {
            let si = cache.of[*ex].unwrap();
            cache.slots[si].stamp = clock;
        }
        let mut left: Vec<(usize, usize)> = Vec::new();
        for (ji, job) in jobs.iter().enumerate() {
            let (ex, own) = match job {
                Job::Pinned(ex, _) => (*ex, cache.of[*ex]),
                Job::Ahead(ex, ..) | Job::Wave(ex, ..) => (*ex, None),
            };
            if let Some(p) = own {
                src_ready[ji] = cache.slots[p].ready;
            }
            if t > 8 || !dynamic() {
                continue;
            }
            let Some(v) = cache.slots.iter().position(|sl| sl.vram && sl.occ.is_none()) else {
                if let Some(p) = own {
                    cache.slots[p].stamp = clock;
                }
                continue;
            };
            if let Some(p) = own {
                cache.slots[p].occ = None;
                left.push((ji, p));
            }
            cache.slots[v].occ = Some(ex);
            cache.slots[v].stamp = clock;
            cache.of[ex] = Some(v);
            land[ji] = Some((v, cache.slots[v].buf.view(0, total)?, cache.slots[v].ready));
            cache.slots[v].ready = -1;
            self.counts.promoted.fetch_add(1, Relaxed);
        }
        drop(cache);
        let run = |base: *const u8, ex: usize| -> Result<()> { self.expert_compute(cd, m, base, x, &ys, plane, &per[ex]) };
        let mut tickets: Vec<i64> = Vec::with_capacity(njobs);
        let mut copy_t: Vec<i64> = Vec::with_capacity(njobs);
        let mut joined = 0usize;
        let lane = copy_lane();
        // NS_ML4_PIECE_COPY: a read expert's pieces copied into VRAM each as it lands (the copy lane runs beside the drive),
        // its products queued behind the last piece's copy; `own`: this layer's reads (the bandwidth figure)
        let pc = piece_copy();
        let copy_pieces = |hs: Reads, src: &DevBuf, tgt: &DevBuf, after: &[i64], ln: i32, wait: &mut f64, own: bool| -> Result<i64> {
            let tw = Instant::now();
            let done = hs.iter().all(|h| h.is_finished());
            let st_c = if t == 1 && !done { self.gstamp(cd) } else { -1 };
            let (mut tk, mut first, mut err) = (-1i64, true, None);
            for h in hs {
                let (at, len) = (h.1, h.2);
                match h.wait() {
                    Ok(end) => {
                        if own {
                            rd_end.set(rd_end.get().max(end));
                        }
                    }
                    Err(x) => {
                        err = err.or(Some(x));
                        continue;
                    }
                }
                tk = ffi::stream_copy(raw, &tgt.view(at, len)?, &src.view(at, len)?, len, if first { after } else { &[] }, ln)?;
                first = false;
            }
            if st_c >= 0 {
                let st_d = self.gstamp(cd);
                self.gpend.lock().unwrap().push((self.owner[l], l, GK_READ, st_c, st_d));
            }
            if t < 8 && !done {
                let w = tw.elapsed().as_secs_f64();
                self.counts.read_wait[if w < 0.001 { 0 } else if w < 0.002 { 1 } else { 2 }].fetch_add(1, Relaxed);
            }
            *wait += tw.elapsed().as_secs_f64();
            err.map_or(Ok(tk), Err)
        };
        let issue_copy = |jobs: &mut Vec<Job>, j: usize, tickets: &[i64], copy_t: &mut Vec<i64>, joined: &mut usize, inflight: &mut Option<Vec<Option<Reads>>>, wait: &mut f64| -> Result<()> {
            let mut after: Vec<i64> = Vec::new();
            if src_ready[j] >= 0 {
                after.push(src_ready[j]);
            }
            let tgt = match &land[j] {
                Some((_, tgt, ready)) => {
                    if *ready >= 0 {
                        after.push(*ready);
                    }
                    tgt.view(0, total)?
                }
                None => {
                    if j >= NX {
                        after.push(tickets[j - NX]);
                    } else {
                        after.extend(&xprev);
                    }
                    cd.xfer.view((j % NX) * slot, total)?
                }
            };
            let ln = if lane == 2 { (j % 2) as i32 } else { lane };
            if pc {
                match &mut jobs[j] {
                    Job::Ahead(_, si, hs) if hs.is_some() => {
                        let src = ring.view((2 * WAVE + *si) * slot, total)?;
                        copy_t.push(copy_pieces(hs.take().unwrap(), &src, &tgt, &after, ln, wait, false)?);
                        return Ok(());
                    }
                    Job::Wave(_, k, jj) => {
                        let (k, jj) = (*k, *jj);
                        // the waves go in order: wave k is the one in flight
                        let hs = inflight.as_mut().and_then(|w| w.get_mut(jj)).and_then(|h| h.take()).ok_or_else(|| e("a wave's reads out of order"))?;
                        let src = ring.view(((k % 2) * WAVE + jj) * slot, total)?;
                        copy_t.push(copy_pieces(hs, &src, &tgt, &after, ln, wait, true)?);
                        if jj + 1 == waves[k].len() {
                            *joined += 1;
                            if *joined == waves.len() {
                                *inflight = None;
                                fire();
                            } else {
                                if *joined >= 2 {
                                    let w0 = npin + (*joined - 2) * WAVE;
                                    for tk in &copy_t[w0..w0 + waves[*joined - 2].len()] {
                                        ffi::ticket_wait(raw, *tk)?;
                                    }
                                }
                                *inflight = Some(issue(*joined));
                            }
                        }
                        return Ok(());
                    }
                    _ => {}
                }
            }
            let src: DevBuf = match &mut jobs[j] {
                Job::Pinned(_, b) => b.view(0, total)?,
                Job::Ahead(_, si, hs) => {
                    if let Some(hs) = hs.take() {
                        let tw = Instant::now();
                        let done = hs.iter().all(|h| h.is_finished());
                        let st_c = if t == 1 && !done { self.gstamp(cd) } else { -1 };
                        join_all(hs)?;
                        if st_c >= 0 {
                            let st_d = self.gstamp(cd);
                            self.gpend.lock().unwrap().push((self.owner[l], l, GK_READ, st_c, st_d));
                        }
                        if t < 8 && !done {
                            self.counts.read_wait[if tw.elapsed().as_secs_f64() < 0.001 { 0 } else if tw.elapsed().as_secs_f64() < 0.002 { 1 } else { 2 }].fetch_add(1, Relaxed);
                        }
                        *wait += tw.elapsed().as_secs_f64();
                    }
                    ring.view((2 * WAVE + *si) * slot, total)?
                }
                Job::Wave(_, k, jj) => {
                    let (k, jj) = (*k, *jj);
                    while *joined <= k {
                        let tw = Instant::now();
                        let hs: Reads = inflight.take().unwrap().into_iter().flatten().flatten().collect();
                        let st_c = if t == 1 && !hs.iter().all(|h| h.is_finished()) { self.gstamp(cd) } else { -1 };
                        rd_end.set(rd_end.get().max(join_all(hs)?));
                        if st_c >= 0 {
                            let st_d = self.gstamp(cd);
                            self.gpend.lock().unwrap().push((self.owner[l], l, GK_READ, st_c, st_d));
                        }
                        if t < 8 {
                            let n = waves[*joined].len().max(1) as u64;
                            let per_ex = tw.elapsed().as_secs_f64() / n as f64;
                            self.counts.read_wait[if per_ex < 0.001 { 0 } else if per_ex < 0.002 { 1 } else { 2 }].fetch_add(n, Relaxed);
                        }
                        *wait += tw.elapsed().as_secs_f64();
                        *joined += 1;
                        if *joined == waves.len() {
                            // the drive has nothing of this layer's left: the next layer's guesses go now
                            fire();
                        }
                        if *joined < waves.len() {
                            // the next wave lands in the half of the ring the wave two before used: its copies out of it must
                            // have run (they were all issued: the jobs go in order)
                            if *joined >= 2 {
                                let w0 = npin + (*joined - 2) * WAVE;
                                for tk in &copy_t[w0..w0 + waves[*joined - 2].len()] {
                                    ffi::ticket_wait(raw, *tk)?;
                                }
                            }
                            *inflight = Some(issue(*joined));
                        }
                    }
                    ring.view(((k % 2) * WAVE + jj) * slot, total)?
                }
            };
            copy_t.push(ffi::stream_copy(raw, &tgt, &src, total, &after, ln)?);
            Ok(())
        };
        let mut issued = 0usize;
        // the first copies go out before the VRAM experts run, so the copy lane is busy during them
        while issued < njobs && issued < LA && matches!(jobs[issued], Job::Pinned(..)) {
            issue_copy(&mut jobs, issued, &tickets, &mut copy_t, &mut joined, &mut inflight, &mut wait)?;
            issued += 1;
        }
        for (ex, b) in &vram_hot {
            run(b.ptr().cast::<u8>().cast_const(), *ex)?;
        }
        for i in 0..njobs {
            while issued <= i {
                issue_copy(&mut jobs, issued, &tickets, &mut copy_t, &mut joined, &mut inflight, &mut wait)?;
                issued += 1;
            }
            // the compute queue waits, on the device, for the copy
            ffi::await_ticket(raw, copy_t[i])?;
            let ex = match &jobs[i] {
                Job::Pinned(ex, _) | Job::Ahead(ex, ..) | Job::Wave(ex, ..) => *ex,
            };
            match &land[i] {
                Some((_, b, _)) => run(b.ptr().cast::<u8>().cast_const(), ex)?,
                None => run(cd.xfer.view((i % NX) * slot, total)?.ptr().cast::<u8>().cast_const(), ex)?,
            }
            tickets.push(ffi::mark(raw)?);
            // the copies after this one, while it computes: the next may wait for its reads, the ones after only when no read is due
            while issued < njobs && issued <= i + LA {
                let ready = match &jobs[issued] {
                    Job::Pinned(..) => true,
                    Job::Ahead(_, _, hs) => hs.as_ref().is_none_or(|hs| hs.iter().all(|h| h.is_finished())),
                    Job::Wave(..) => false,
                };
                if issued > i + 1 && !ready {
                    break;
                }
                issue_copy(&mut jobs, issued, &tickets, &mut copy_t, &mut joined, &mut inflight, &mut wait)?;
                issued += 1;
            }
        }
        if let Some(hs) = inflight.take() {
            join_all(hs.into_iter().flatten().flatten().collect())?;
        }
        fire();
        if ahead() > 0 {
            // this layer's read-ahead slots come back (their copies run before the next read-back on this card's queue); guesses no layer
            // used go back once their reads are done (none is waited for)
            let mut pfs = cd.pfs.lock().unwrap();
            pfs.free.extend(used_slots);
            let stale: Vec<(usize, usize)> = pfs.map.keys().filter(|k| k.0 <= l).copied().collect();
            for k in stale {
                if let Some(v) = pfs.map.remove(&k) {
                    v.1.iter().for_each(|h| h.cancel());
                    pfs.dead.push(v);
                }
            }
            // dropped guesses: their places come back once no piece is in flight (none is waited for)
            let dead = std::mem::take(&mut pfs.dead);
            for (si, hs) in dead {
                if hs.iter().all(|h| h.is_finished()) {
                    let _ = join_all(hs);
                    pfs.free.push(si);
                } else {
                    pfs.dead.push((si, hs));
                }
            }
        }
        {
            let mut xd = cd.xdeps.lock().unwrap();
            xd.clear();
            for (j, tk) in tickets.iter().enumerate().rev().take(NX) {
                if land[j].is_none() {
                    xd.push(*tk);
                }
            }
        }
        // the places: the copies' tickets on the pinned places they left, then the least recently used experts of the
        // layer demoted until `free_places` VRAM places are empty (on copy lane 0, beside whatever comes next)
        if t <= 8 && dynamic() {
            let mut cache = cd.cache[li].lock().unwrap();
            for &(j, p) in &left {
                cache.slots[p].ready = copy_t[j];
            }
            let empty = cache.slots.iter().filter(|sl| sl.vram && sl.occ.is_none()).count();
            for _ in empty..free_places() {
                let Some(w) = cache.slots.iter().enumerate().filter(|(_, sl)| sl.vram && sl.occ.is_some() && sl.stamp < clock).min_by_key(|(_, sl)| sl.stamp).map(|(i, _)| i) else { break };
                let o = cache.slots[w].occ.unwrap();
                let place = cache.slots.iter().enumerate().filter(|(_, sl)| !sl.vram && sl.stamp < clock).min_by_key(|(_, sl)| (sl.occ.is_some(), sl.stamp)).map(|(i, _)| i);
                let mut after: Vec<i64> = Vec::new();
                if cache.slots[w].ready >= 0 {
                    after.push(cache.slots[w].ready);
                }
                cache.slots[w].occ = None;
                cache.of[o] = None;
                if let Some(p) = place {
                    if let Some(y) = cache.slots[p].occ {
                        cache.of[y] = None;
                    }
                    if cache.slots[p].ready >= 0 {
                        after.push(cache.slots[p].ready);
                    }
                    let tk = ffi::stream_copy(raw, &cache.slots[p].buf.view(0, total)?, &cache.slots[w].buf.view(0, total)?, total, &after, 0)?;
                    cache.slots[p].occ = Some(o);
                    cache.slots[p].stamp = cache.slots[w].stamp;
                    cache.slots[p].ready = tk;
                    cache.of[o] = Some(p);
                    cache.slots[w].ready = tk;
                }
            }
        }
        if self.pf || t >= 8 {
            cd.gpu.sync()?;
        }
        if t == 1 {
            self.counts.join_ns.fetch_add((wait * 1e9) as u64, Relaxed);
        }
        if t == 1 && !waves.is_empty() && rd_end.get() > rd_t0 {
            let mut rd = self.counts.rd.lock().unwrap();
            if rd.len() <= l {
                rd.resize(l + 1, (0, 0, 0));
            }
            let r = &mut rd[l];
            r.0 += (miss.len() * m.src(miss[0]).mats.iter().map(|x| x.2).sum::<usize>()) as u64;
            r.1 += rd_end.get() - rd_t0;
            r.2 += 1;
        }
        if self.pf {
            let w = self.cur_wide.load(Relaxed) as usize;
            let mut lay = self.lay.lock().unwrap();
            lay[w][l][3] += wait;
            lay[w][l][4] += tr.elapsed().as_secs_f64() - wait;
        }
        tap(&format!("ffn_shexp-{l}"), &sh)?;
        // SAFETY: ys holds `used` planes of `plane` floats; sh, res and out `plane` floats.
        ffi::check(unsafe { (self.k.moe_sum)(raw, ys.fp().cast_const(), used as i64, sh.fp().cast_const(), res.fp().cast_const(), out.fp(), plane as i64) }, "moe_sum")?;
        if st_a >= 0 {
            let st_e = self.gstamp(cd);
            self.gpend.lock().unwrap().push((self.owner[l], l, GK_LAYER, st_r, st_e));
            *self.last_e.lock().unwrap() = Some((self.owner[l], st_e));
        }
        Ok(())
    }

    /// NS_PROFILE=gpu: a device timestamp on the card's queue (its ticket; -1 when off)
    fn gstamp(&self, cd: &Card) -> i64 {
        if !self.gst {
            return -1;
        }
        let Ok(api) = nextsycl_core::api() else { return -1 };
        let mut tk = -1i64;
        // SAFETY: an out-pointer to a local.
        if unsafe { (api.stamp)(cd.gpu.raw(), &mut tk) } != 0 {
            return -1;
        }
        tk
    }

    /// NS_PROFILE=gpu: the pass's timestamp pairs into the per-layer table (after the pass: every ticket has ended)
    fn gresolve(&self) {
        let pend = std::mem::take(&mut *self.gpend.lock().unwrap());
        *self.last_e.lock().unwrap() = None;
        let Ok(api) = nextsycl_core::api() else { return };
        let mut tab = self.gtab.lock().unwrap();
        for (ci, l, k, t0, t1) in pend {
            let mut ns = 0f64;
            // SAFETY: tickets of this card's queue, ended (the pass read its logits back); an out-pointer to a local.
            if t0 >= 0 && t1 >= 0 && unsafe { (api.elapsed)(self.cards[ci].gpu.raw(), t0, t1, &mut ns) } == 0 {
                if tab.len() <= l {
                    tab.resize(l + 1, [0.0; GK_N]);
                }
                tab[l][k] += ns.max(0.0) * 1e-9;
            }
        }
    }

    /// The scratch and places a pass of `t` rows wants: prompt passes the big arena (the extra places dropped and their
    /// slab freed first), decode the small one and, with the big one freed, its VRAM as empty expert places in every
    /// layer of the card. NS_ML4_EXTRA=0: the big arena stays.
    fn use_arena(&self, t: usize) -> Result<()> {
        let keep_big = std::env::var("NS_ML4_EXTRA").is_ok_and(|v| v == "0");
        for cd in &self.cards {
            let mut big = cd.arena_big.lock().unwrap();
            if t >= 8 || keep_big {
                if big.is_none() {
                    let mut ex = cd.extra.lock().unwrap();
                    if ex.is_some() {
                        // the copies still reading or writing the slab: the compute queue waits for them, the host for the queue
                        for cm in &cd.cache {
                            let c = cm.lock().unwrap();
                            for sl in c.slots.iter().filter(|sl| sl.ready >= 0) {
                                ffi::await_ticket(cd.gpu.raw(), sl.ready)?;
                            }
                        }
                        cd.gpu.sync()?;
                    }
                    if let Some((_slab, base)) = ex.take() {
                        for (li, n) in base.iter().enumerate() {
                            let mut c = cd.cache[li].lock().unwrap();
                            for i in *n..c.slots.len() {
                                if let Some(o) = c.slots[i].occ {
                                    c.of[o] = None;
                                }
                            }
                            c.slots.truncate(*n);
                        }
                    }
                    *big = Some(Box::new(Arena::new(&cd.gpu, cd.arena_bytes)?));
                }
                let bp: *const Arena = &**big.as_ref().unwrap();
                cd.cur_arena.store(bp as *mut Arena, Relaxed);
            } else if big.is_some() || cd.extra.lock().unwrap().is_none() {
                cd.gpu.sync()?;
                cd.cur_arena.store(&*cd.arena_small as *const Arena as *mut Arena, Relaxed);
                if let Some(b) = big.as_ref() {
                    cd.arena_peak.fetch_max(b.peak.load(Relaxed), Relaxed);
                    cd.arena_spills.fetch_add(b.spills.swap(0, Relaxed), Relaxed);
                }
                *big = None;
                let mut ex = cd.extra.lock().unwrap();
                if ex.is_none() {
                    let per_layer: Vec<usize> = cd.layers.clone().map(|l| if let Ffn::Moe(m) = &self.layers[l].ffn { m.layout().2.next_multiple_of(256) } else { 0 }).collect();
                    let moe = per_layer.iter().filter(|b| **b > 0).count().max(1);
                    let bytes = cd.arena_bytes.saturating_sub(DECODE_ARENA);
                    let mut used = 0usize;
                    let mut base = Vec::with_capacity(per_layer.len());
                    let mut each = vec![0usize; per_layer.len()];
                    for (li, b) in per_layer.iter().enumerate() {
                        if let Some(n) = (bytes / moe).checked_div(*b) {
                            each[li] = n;
                            used += n * *b;
                        }
                    }
                    if used > 0 {
                        let slab = DevBuf::new(&cd.gpu, used)?;
                        let mut at = 0usize;
                        for (li, b) in per_layer.iter().enumerate() {
                            let Some(cm) = cd.cache.get(li) else { continue };
                            let mut c = cm.lock().unwrap();
                            base.push(c.slots.len());
                            for _ in 0..each[li] {
                                let buf = slab.view(at, *b)?;
                                c.slots.push(CSlot { buf, vram: true, occ: None, stamp: 0, ready: -1 });
                                at += *b;
                            }
                        }
                        *ex = Some((slab, base));
                    }
                }
            }
        }
        Ok(())
    }

    // ---- passes

    fn pass(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        let t = tokens.len();
        if t == 0 {
            return Err(e("no tokens"));
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!("the context is full ({} of {})", s.pos + t, s.max_ctx)));
        }
        if n_out > t {
            return Err(e("more rows asked than tokens"));
        }
        self.cur_wide.store(t > 1, Relaxed);
        self.use_arena(t)?;
        let p0 = s.pos;
        let pass_t0 = Instant::now();
        let x = self.embed(&self.cards[0], tokens)?;
        tap("inp_embd", &x)?;
        let (x, grave) = self.run_layers(s, x, t, p0, 0..self.layers.len(), &mut *tap)?;
        let all = self.head_rows(&x, t, n_out, &mut *tap)?;
        drop(grave);
        if let (Some(path), 1) = (&self.ahead_log, t) {
            let txt = std::mem::take(&mut *self.alog.lock().unwrap());
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let _ = f.write_all(txt.as_bytes());
            }
        }
        if self.gst && t == 1 {
            self.gresolve();
            let mut p = self.pf_tokens.lock().unwrap();
            p.0 += 1;
            p.1 += pass_t0.elapsed().as_secs_f64();
        }
        if self.pf && t == 1 {
            let mut p = self.pf_tokens.lock().unwrap();
            p.0 += 1;
            p.1 += pass_t0.elapsed().as_secs_f64();
        }
        s.pos += t;
        s.last_rows = t;
        let v = self.head.rows;
        Ok((0..n_out).map(|i| all[i * v..(i + 1) * v].to_vec()).collect())
    }

    /// The head for the last `n_out` rows of the hidden state `x` (on the last card), soft-capped
    fn head_rows(&self, x: &DevBuf, t: usize, n_out: usize, tap: Tap) -> Result<Vec<f32>> {
        let c = self.g.n_embd as usize;
        let cd = self.cards.last().unwrap();
        let xr = x.view((t - n_out) * c * 4, n_out * c * 4)?;
        let xn = DevBuf::f32(&cd.gpu, n_out * c)?;
        self.rms(cd, &xr, &self.out_norm, &xn, n_out, c)?;
        tap("result_norm", &xn)?;
        let logits = DevBuf::f32(&cd.gpu, n_out * self.head.rows)?;
        self.matmul(cd, &self.head, &xn, n_out, &logits)?;
        if self.g.softcap > 0.0 {
            // SAFETY: logits holds n_out * vocabulary floats.
            ffi::check(unsafe { (self.k.softcap)(cd.gpu.raw(), logits.fp(), (n_out * self.head.rows) as i64, self.g.softcap) }, "softcap")?;
        }
        tap("result_output", &logits)?;
        logits.to_f32()
    }

    /// The layers of `range` on the hidden state `x`; the buffers the queue may still read come back with the result (freed after the pass).
    /// A card's range begins with a full-indexer layer (plan::legal_bounds), so the selection never crosses cards
    fn run_layers(&self, s: &Session, mut x: DevBuf, t: usize, p0: usize, range: std::ops::Range<usize>, tap: Tap) -> Result<(DevBuf, Vec<DevBuf>)> {
        let c = self.g.n_embd as usize;
        let mut grave: Vec<DevBuf> = Vec::new();
        let mut cur = self.owner[range.start];
        let mut sel: Option<Sel> = None;
        for (l, ly) in self.layers.iter().enumerate().take(range.end).skip(range.start) {
            let ci = self.owner[l];
            let cd = &self.cards[ci];
            if ci != cur {
                // the hidden state hops to the next card
                let nx = DevBuf::f32(&cd.gpu, t * c)?;
                let mut stage = vec![0u8; t * c * 4];
                nx.copy_from_peer(&x, &mut stage)?;
                x = nx;
                cur = ci;
                if let Some(old) = sel.take() {
                    grave.push(old.bits);
                }
            }
            let m0 = cd.ar().mark();
            let xn = cd.ar().f32(t * c)?;
            self.rms(cd, &x, &ly.attn_norm, &xn, t, c)?;
            tap(&format!("attn_norm-{l}"), &xn)?;
            let prev = if ly.attn.idx.is_some() { sel.take() } else { None };
            let att = self.mla(cd, l, &ly.attn, s, &xn, t, p0, &mut sel, &mut *tap)?;
            if let Some(old) = prev {
                grave.push(old.bits);
            }
            let mut tm = Instant::now();
            self.add(cd, &att, &x, t * c)?;
            let hn = cd.ar().f32(t * c)?;
            self.rms(cd, &att, &ly.ffn_norm, &hn, t, c)?;
            tap(&format!("ffn_inp-{l}"), &att)?;
            tap(&format!("ffn_norm-{l}"), &hn)?;
            self.lap(cd, l, 6, &mut tm);
            let nx = if t < 8 { cd.flip[l % 2].view(0, t * c * 4)? } else { DevBuf::f32(&cd.gpu, t * c)? };
            match &ly.ffn {
                Ffn::Dense(d) => {
                    let o = self.dense(cd, d, &hn, t)?;
                    self.add(cd, &o, &att, t * c)?;
                    nx.copy_within(0, &o, 0, t * c * 4)?;
                    self.lap(cd, l, 5, &mut tm);
                }
                Ffn::Moe(m) => self.moe(cd, l, m, &hn, &att, &nx, t, &mut *tap)?,
            }
            tap(&format!("l_out-{l}"), &nx)?;
            if t >= 8 || self.pf {
                cd.gpu.sync()?;
                // nothing queued reads the replaced selections now: freed here, not after the pass (a prompt pass's
                // ~25 full-indexer layers a card each left a rows x positions / 8 bitmap: ~1.5 GiB a card at 60K
                // positions in 8,192-row passes, past the plan - 2026-12-06)
                grave.clear();
            }
            // the queue may still read the old hidden state (one-token passes run on without a sync): freed after the pass
            let old = std::mem::replace(&mut x, nx);
            if t < 8 {
                grave.push(old);
            }
            cd.ar().rewind(m0);
            // NS_ML4_FORCE=DIR (debug): the layer's output replaced by the reference dump's, so the next layer is compared
            // on the reference's own input (exactness per layer, not the noise of 72 layers added up); wide passes only
            if let Some(dir) = std::env::var_os("NS_ML4_FORCE").filter(|_| t > 1) {
                let path = std::path::Path::new(&dir).join(format!("l_out-{l}.f32"));
                if let Ok(raw) = std::fs::read(&path) {
                    if raw.len() == t * c * 4 {
                        x.write(0, &raw)?;
                    }
                }
            }
        }
        if let Some(old) = sel.take() {
            grave.push(old.bits);
        }
        Ok((x, grave))
    }

    /// A long prompt with the two cards working at once: the first card's layers on a chunk while the second card has the chunk before (the host
    /// carries the hidden states between them; each card's chunks stay in order). NS_ML4_PIPE=0: chunk after chunk. The stage's taps are not called.
    fn feed_pipe(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync)) -> Result<(usize, Vec<f32>)> {
        let _w = self.work.lock().unwrap();
        let split = self.cards[0].layers.end;
        let n = self.layers.len();
        let c = self.g.n_embd as usize;
        let chunk = self.chunk;
        if s.pos + tokens.len() > s.max_ctx {
            return Err(e(format!("the context is full ({} of {})", s.pos + tokens.len(), s.max_ctx)));
        }
        self.cur_wide.store(true, Relaxed);
        self.use_arena(chunk)?;
        let start = s.pos;
        let sess: &Session = s;
        let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<f32>, usize, usize)>(1);
        let (done, logits, last) = std::thread::scope(|sc| -> Result<(usize, Vec<f32>, usize)> {
            let first = sc.spawn(move || -> Result<()> {
                let mut none = |_: &str, _: &DevBuf| -> nextsycl_core::Result<()> { Ok(()) };
                let mut done = 0usize;
                for ch in tokens.chunks(chunk) {
                    if done > 0 && stop(done) {
                        break;
                    }
                    let x = self.embed(&self.cards[0], ch)?;
                    let (x, grave) = self.run_layers(sess, x, ch.len(), start + done, 0..split, &mut none)?;
                    let h = x.to_f32()?;
                    drop(grave);
                    if tx.send((h, ch.len(), start + done)).is_err() {
                        break;
                    }
                    done += ch.len();
                }
                Ok(())
            });
            let mut none = |_: &str, _: &DevBuf| -> nextsycl_core::Result<()> { Ok(()) };
            let cd = &self.cards[1];
            let (mut done, mut logits, mut last) = (0usize, Vec::new(), 0usize);
            let mut res: Result<()> = Ok(());
            for (h, t, p0) in rx.iter() {
                let step = (|| -> Result<Vec<f32>> {
                    let nx = DevBuf::f32(&cd.gpu, t * c)?;
                    // SAFETY: plain floats viewed as their bytes.
                    nx.write(0, unsafe { std::slice::from_raw_parts(h.as_ptr().cast::<u8>(), h.len() * 4) })?;
                    let (x, grave) = self.run_layers(sess, nx, t, p0, split..n, &mut none)?;
                    let r = self.head_rows(&x, t, 1, &mut none)?;
                    drop(grave);
                    Ok(r)
                })();
                match step {
                    Ok(r) => {
                        logits = r;
                        done += t;
                        last = t;
                    }
                    Err(x) => {
                        res = Err(x);
                        break;
                    }
                }
            }
            drop(rx);
            first.join().unwrap_or_else(|_| Err(e("the first card's thread panicked")))?;
            res?;
            Ok((done, logits, last))
        })?;
        s.pos = start + done;
        s.last_rows = last;
        Ok((done, logits))
    }

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let g = &self.g;
        for cd in &self.cards {
            let need = (max_ctx * state_bytes(g, cd.layers.clone())) as u64;
            let (total, free) = cd.gpu.memory()?;
            let free = free.unwrap_or(total);
            if need + (1536 << 20) > free {
                return Err(e(format!("{}: a session of {max_ctx} tokens needs {:.2} GiB; {:.2} GiB are free (1.5 GiB kept spare)", cd.gpu.name, need as f64 / GIB as f64,
                                     free as f64 / GIB as f64)));
            }
        }
        // zeros: a prompt pass's scores read rows past the context (masked, but 0 x NaN would not be)
        let z = |gpu: &Arc<Gpu>, n: usize| -> Result<DevBuf> {
            let b = DevBuf::new(gpu, n)?;
            b.fill(0)?;
            Ok(b)
        };
        let mut st = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            let gpu = &self.cards[self.owner[l]].gpu;
            st.push(LState {
                c: if g.has_kv(l) { Some(z(gpu, max_ctx * g.cache_row(l) as usize * 2)?) } else { None },
                ik: if g.idx_full[l] { Some(z(gpu, max_ctx * g.idx_dim as usize * 2)?) } else { None },
            });
        }
        for cd in &self.cards {
            cd.gpu.sync()?;
        }
        Ok(Session { pos: 0, max_ctx, st, last_rows: 0 })
    }

    /// The bytes a position takes in each of a layer's caches (latent cache, indexer keys), in the state's order
    fn rows_of(&self, l: usize) -> [usize; 2] {
        [self.g.cache_row(l) as usize * 2, self.g.idx_dim as usize * 2]
    }

    pub fn reset_session(&self, s: &mut Session) -> Result<()> {
        // the caches are written by position before they are read: a reset is the position alone
        s.pos = 0;
        s.last_rows = 0;
        Ok(())
    }

    pub fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        for (l, (d, s)) in dst.st.iter().zip(&src.st).enumerate() {
            let rows = self.rows_of(l);
            for (i, (db, sb)) in [(&d.c, &s.c), (&d.ik, &s.ik)].into_iter().enumerate() {
                match (db, sb) {
                    (Some(db), Some(sb)) => {
                        if src.pos > 0 {
                            db.copy_within(0, sb, 0, src.pos * rows[i])?;
                        }
                    }
                    (None, None) => {}
                    _ => return Err(e("sessions of different layouts")),
                }
            }
        }
        for cd in &self.cards {
            cd.gpu.sync()?;
        }
        dst.pos = src.pos;
        dst.last_rows = 0;
        Ok(())
    }

    pub fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        if self.cards.len() == 2 && tokens.len() > self.chunk && std::env::var("NS_ML4_PIPE").map_or(true, |v| v != "0") {
            return self.feed_pipe(s, tokens, stop);
        }
        let mut logits = Vec::new();
        let mut done = 0;
        for c in tokens.chunks(self.chunk) {
            if done > 0 && stop(done) {
                break;
            }
            logits = self.pass(s, c, 1, &mut *tap)?.pop().unwrap_or_default();
            done += c.len();
        }
        Ok((done, logits))
    }

    pub fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        self.pass(s, tokens, n_out, tap)
    }

    /// Keeps the first `keep` rows of the last pass: every cache is by position, so the position alone moves back
    pub fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        if keep > s.last_rows {
            return Err(e("rollback past the last pass"));
        }
        s.pos = s.pos - s.last_rows + keep;
        s.last_rows = keep;
        Ok(())
    }

    pub fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(s, &[*t], 1, &mut *tap)?.pop().unwrap_or_default());
        }
        Ok(out)
    }

    /// The next committed token: drawn from the prompt's logits, or after feeding the one committed before
    pub fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        match (d.logits.take(), d.next.take()) {
            (Some(l), _) => {
                let y = smp.sample(&l);
                d.next = Some(y);
                Ok(vec![y])
            }
            (None, Some(x)) => {
                let rows = self.pass(s, &[x], 1, tap)?;
                let y = smp.sample(&rows[0]);
                d.next = Some(y);
                Ok(vec![y])
            }
            (None, None) => Err(e("a decoder with nothing to draw from")),
        }
    }

    pub fn save(&self, s: &Session) -> Result<Checkpoint> {
        let mut parts = Vec::new();
        let mut bytes = 0;
        for (l, st) in s.st.iter().enumerate() {
            let rows = self.rows_of(l);
            for (i, b) in [&st.c, &st.ik].into_iter().enumerate() {
                if let Some(b) = b {
                    let mut h = vec![0u8; s.pos * rows[i]];
                    if !h.is_empty() {
                        b.read(0, &mut h)?;
                    }
                    bytes += h.len();
                    parts.push(h);
                }
            }
        }
        Ok(Checkpoint { pos: s.pos, bytes, parts })
    }

    pub fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        let want: usize = s.st.iter().map(|st| st.c.is_some() as usize + st.ik.is_some() as usize).sum();
        if ck.parts.len() != want {
            return Err(e("a checkpoint of another layout"));
        }
        let mut it = ck.parts.iter();
        for (l, st) in s.st.iter().enumerate() {
            let rows = self.rows_of(l);
            for (i, b) in [&st.c, &st.ik].into_iter().enumerate() {
                if let Some(b) = b {
                    let p = it.next().unwrap();
                    if p.len() != ck.pos * rows[i] {
                        return Err(e("a checkpoint of another layout"));
                    }
                    if !p.is_empty() {
                        b.write(0, p)?;
                    }
                }
            }
        }
        s.pos = ck.pos;
        s.last_rows = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{pinned_shares, route, SLAB};

    /// The last card takes its share first; what it cannot use goes to the card before it; whole slabs
    #[test]
    fn the_pinned_budget_goes_last_card_first() {
        let g = SLAB;
        // even need: half each
        assert_eq!(pinned_shares(40 * g, &[36, 36], &[100 * g, 100 * g]), vec![20 * g, 20 * g]);
        // the last card needs 5: the 15 it does not use go to the first
        assert_eq!(pinned_shares(40 * g, &[36, 36], &[100 * g, 5 * g]), vec![35 * g, 5 * g]);
        // by layers: 28 and 44 of 72
        assert_eq!(pinned_shares(72 * g, &[28, 44], &[100 * g, 100 * g]), vec![28 * g, 44 * g]);
        // nobody short: nothing pinned
        assert_eq!(pinned_shares(40 * g, &[36, 36], &[0, 0]), vec![0, 0]);
        // never more than the budget
        let v = pinned_shares(41 * g + 7, &[10, 20, 42], &[300 * g, 200 * g, 100 * g]);
        assert!(v.iter().sum::<usize>() <= 41 * g + 7 && v.iter().all(|x| x % g == 0), "{v:?}");
    }

    /// The routing as llama.cpp's graph has it for softmax gating: the probabilities pick and weigh, renormalized
    #[test]
    fn the_paged_layout_keeps_each_matrix_s_pages_apart() {
        // matrices at their file offset's place in a page; the page-rounded extents of the three never overlap, and every
        // piece of a padded read starts on a page except a matrix's first
        let w = [(14_234_656u64 + 2304, 7_372_800usize), (20_544 + 3904, 7_372_800), (19_328 + 1408, 10_911_744)];
        let (g, u, d, total) = super::paged_layout(w);
        let at = [g, u, d];
        let mut ends = Vec::new();
        for (&(off, len), &a) in w.iter().zip(&at) {
            let r = (off % 4096) as usize;
            assert_eq!(a % 4096, r);
            ends.push((a - r, (a + len).next_multiple_of(4096)));
        }
        assert!(ends[0].1 <= ends[1].0 && ends[1].1 <= ends[2].0 && ends[2].1 <= total && total % 4096 == 0);
        let src = crate::store::Src { mats: [(0, w[0].0, w[0].1, g), (1, w[1].0, w[1].1, u), (2, w[2].0, w[2].1, d)], cached: false, pad: true };
        let pieces = src.pieces(4);
        for (sh, off, len, slot_at) in &pieces {
            let (moff, mlen, mat) = (w[*sh].0, w[*sh].1, at[*sh]);
            assert!(*off >= moff && off + *len as u64 <= moff + mlen as u64);
            assert_eq!(*slot_at - mat, (*off - moff) as usize);
            assert!(*off == moff || off % 4096 == 0, "a cut off a page");
        }
        for (i, &(_, len)) in w.iter().enumerate() {
            assert_eq!(pieces.iter().filter(|p| p.0 == i).map(|p| p.2).sum::<usize>(), len);
        }
    }

    #[test]
    fn routing_takes_the_most_probable_and_renormalizes() {
        let logits = [0.0f32, 2.0, 1.0, 2.0, -1.0];
        let r = route(&logits, 2, true, 1.0);
        // 1 and 3 tie at the top: the lower index first
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3]);
        assert!((r[0].1 - 0.5).abs() < 1e-6 && (r[1].1 - 0.5).abs() < 1e-6, "{r:?}");
        // without the renormalization: the softmax's own probabilities
        let r = route(&logits, 3, false, 1.0);
        let z: f32 = logits.iter().map(|v| v.exp()).sum();
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3, 2]);
        assert!((r[2].1 - 1f32.exp() / z).abs() < 1e-6);
        // the scale multiplies the renormalized weights
        let r = route(&logits, 3, true, 2.0);
        let s: f32 = [2f32, 2.0, 1.0].iter().map(|v| v.exp()).sum();
        assert!((r[2].1 - 2.0 * 1f32.exp() / s).abs() < 1e-5);
    }
}
