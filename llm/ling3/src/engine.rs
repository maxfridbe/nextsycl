//! Ling-3.1-flash (`bailingmoe3`, llama.cpp's src/models/bailingmoe3.cpp): 72 pre-norm layers. Seven of every eight
//! are Kimi Delta Attention (64 heads of 128: q, k, v each a projection, a short causal convolution and SiLU; q and k
//! L2-normed; a per-channel decay gate `low * sigmoid(a (f_a x + dt))`, a sigmoid beta; the delta-rule scan; an RMS norm
//! gated by sigmoid(g_a x)); the eighth (7, 15, ... 71) is MLA as DeepSeek-V3 has it (a 1,536 query rank, a 512 latent
//! with 64 rotated values, NORM RoPE at 6e6) with a sigmoid gate a head on its output. The feed-forward is a dense
//! SwiGLU (layers 0-3) or 8 of 512 experts (sigmoid router, a bias to choose with, the best 4 of 8 groups of 64 by their
//! best two, weights renormalized x2.5) plus a shared expert; the last layers' SwiGLUs are clamped (limit 10).
//!
//! Ling-3.3-flash (the same architecture name; its metadata says which): the MLA layers' rotated values are halves
//! (M-RoPE in the file; the engine permutes the rows of q_b and kv_a that make them at load, so the same NORM kernels
//! rotate them), and a lightning indexer picks what each row attends to past 512 pools of 4 tokens (`select`: GLM-5.3's
//! pooling, scores and top-k kernels; the pooled keys LayerNormed and rotated, model::Indexer).
//!
//! Float32 activations; decode-width products straight from the stored blocks (mmvq), wider passes expand to half on
//! the GPU and multiply by oneMKL. The dense weights stay on the cards (the layers split over them, the hidden state
//! hops at the boundary). The routed experts (~135 GiB) do not fit: each card keeps what its VRAM and its share of the
//! pinned host budget hold (the hottest by the expert profile), a warm tier sits in the page cache, the rest are read
//! from the file for the pass - O_DIRECT, many reads in flight, into pinned staging the copy lane moves into VRAM while
//! the GPU works on the experts it already has (minimaxm3's store).
//!
//! ```text
//!   x = embed(tokens)
//!   per layer:  h = x + attn(attn_norm(x));  x = h + ffn(ffn_norm(h))
//!   logits = output(output_norm(x))
//! ```

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{Arena, DevBuf, Gpu, HostBuf};
use nextsycl_gguf::{GType, Gguf};
use nextsycl_llm::{Error, ExpertStats, GpuInfo, Result, Sampler, Tap};

use crate::ffi;
use crate::model::Geometry;
use crate::plan;
use crate::store::{self, join_all, mem_available, spawn_reads, Reader, Reads, Src};
use crate::vision::{self, RopeAt};

#[path = "vit.rs"]
mod vit;
pub use vit::kernels;

/// Ling-3.3's DSpark drafter (NS_L3_DRAFT)
mod dspark;

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// Tokens a prompt pass takes when NS_L3_CHUNK says (else the plan's: plan::pick_chunk); every pass streams the experts that
/// are off the cards about once
fn chunk_env() -> Option<usize> {
    std::env::var("NS_L3_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|v: &usize| *v > 0)
}

/// The prompt arena of a chunk: the plan's (plan::arena_bytes, and Ling-3.3's indexer's: plan::idx_arena_bytes), or
/// NS_L3_ARENA_GIB (debug: a measurement of what a pass takes)
fn arena_for(chunk: usize, idx: bool) -> usize {
    env_f64("NS_L3_ARENA_GIB").map_or_else(|| plan::arena_bytes(chunk) + if idx { plan::idx_arena_bytes(chunk) } else { 0 }, |g| (g * GIB as f64) as usize)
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
/// The most rows of a pass whose KDA states are snapshotted after each row (a verify pass's rollback)
const SNAP_ROWS: usize = 2;
/// The indexer's ring of the last tokens' keys and gates (the shared ns_idx_pool's: slot pos % 8)
const IDX_RING: usize = 8;
/// Floats of the indexer's pool scores a prompt pass holds at once (and as many of their per-head products): 64 MiB each
const IDX_S_FLOATS: usize = 16 << 20;

/// NS_L3_MLA_FUSED_MAX: the context up to which a decode pass's MLA runs as deepseek2's one-launch kernel (past it the
/// GEMMs: the kernel reads the whole cache once a head)
fn mla_fused_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| env_usize("NS_L3_MLA_FUSED_MAX", 8192))
}

/// Which copy lane (0, 1, or 2 = alternating) the expert copies use (NS_L3_LANE)
fn copy_lane() -> i32 {
    std::env::var("NS_L3_LANE").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(0, 2)
}

/// NS_L3_DYNAMIC=0: the experts stay where the load put them (default: decode keeps each layer's most recently used in VRAM)
fn dynamic() -> bool {
    std::env::var("NS_L3_DYNAMIC").map_or(true, |v| v != "0")
}

/// VRAM places a layer keeps empty for experts coming in (NS_L3_FREE, default 2)
fn free_places() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize("NS_L3_FREE", 2).clamp(1, 16))
}

/// NS_L3_GROUPS=0: routing without the groups (the best 8 of all 512); default: the file's group-limited routing, as llama.cpp runs it
fn groups_on() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_L3_GROUPS").map_or(true, |v| v != "0"))
}

/// NS_L3_FUSED=0: decode experts as the shared kernels' three products each, not the silo's fused launches
fn fused() -> bool {
    static N: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_L3_FUSED").map_or(true, |v| v != "0"))
}

/// Slots of a card's staging for experts read ahead of the layer that will use them
const PF_SLOTS: usize = 24;

/// NS_L3_AHEAD=K: one-token passes guess the next layer's routing on the card (its norm and router on this layer's
/// residual, read back with this layer's router) and start reading the best K guessed experts that are in the file;
/// 0: none
fn ahead() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| env_usize("NS_L3_AHEAD", AHEAD_DEFAULT).min(PF_SLOTS / 2))
}
const AHEAD_DEFAULT: usize = 8;

/// Experts being read ahead on a card: (layer, expert) -> (slot, its reads); the free slots
#[derive(Default)]
struct PfState {
    free: Vec<usize>,
    map: HashMap<(usize, usize), (usize, Reads)>,
}

/// NS_L3_PROFILE_PROMPTS=1: prompt passes count toward the expert profile too (by default only decode's requests do)
fn profile_prompts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_L3_PROFILE_PROMPTS").is_ok_and(|v| v == "1"))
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
    /// the SwiGLU's limit (0: none)
    lim: f32,
}

struct Moe {
    router: Mat,
    bias: Vec<f32>,
    gate: Experts,
    up: Experts,
    down: Experts,
    shared: Dense,
    lim: f32,
    /// experts kept in the page cache (the warm tier)
    warm: Vec<bool>,
}

impl Moe {
    /// an expert's slot: [gate | up | down], each 256-aligned: (offset of up, offset of down, total bytes)
    fn layout(&self) -> (usize, usize, usize) {
        let off_up = self.gate.slot_bytes();
        let off_down = off_up + self.up.slot_bytes();
        (off_up, off_down, off_down + self.down.slot_bytes())
    }
    fn src(&self, ex: usize) -> Src {
        let (u, d, _) = self.layout();
        let m = |w: &Experts, at: usize| (w.shard, w.offset + (ex * w.stride) as u64, w.stride, at);
        Src { mats: [m(&self.gate, 0), m(&self.up, u), m(&self.down, d)], cached: self.warm[ex] }
    }
}

enum Ffn {
    Dense(Dense),
    Moe(Box<Moe>),
}

/// A Kimi Delta Attention layer's weights
struct Kda {
    q: Mat,
    k: Mat,
    v: Mat,
    fa: Mat,
    ga: Mat,
    beta: Mat,
    o: Mat,
    /// the convolutions' taps [D, k] float32 (q, k, v)
    conv: [DevBuf; 3],
    dt: DevBuf,
    /// -a per head: the shared gate kernel computes low * sigmoid(-(g + dt) * A), llama.cpp low * sigmoid((g + dt) * a)
    a_neg: DevBuf,
    onorm: DevBuf,
}

/// Ling-3.3's indexer weights on an MLA layer (model::Indexer): float32 projections, the pools' position table and the
/// pooled keys' norm
struct IdxW {
    /// the raw key and the pool gate [dim, n_embd], the head weights [heads, n_embd], the queries [heads x dim, q_lora]
    k: Mat,
    gate: Mat,
    proj: Mat,
    qb: Mat,
    /// [kpool][dim]
    ape: DevBuf,
    kn_w: DevBuf,
    kn_b: DevBuf,
}

/// A gated MLA layer's weights
struct Mla {
    qa: Mat,
    qa_norm: DevBuf,
    qb: Mat,
    kva: Mat,
    kva_norm: DevBuf,
    /// k_b [H][latent][nope] and v_b [H][value][latent], fp16
    kb: DevBuf,
    vb: DevBuf,
    gate: Mat,
    o: Mat,
    /// Ling-3.3's indexer
    idx: Option<Box<IdxW>>,
}

/// A pass's selection on an MLA layer (Ling-3.3, past 512 pools): each row's best pools `sel` [t][kp] (i32, ascending)
/// and `cnt` [t] (kp, or -1 for a row that still sees fewer: every earlier token), the counts on the host too
struct Sel {
    sel: DevBuf,
    cnt: DevBuf,
    host: Vec<i32>,
    kp: usize,
}

enum Attn {
    Kda(Box<Kda>),
    Mla(Box<Mla>),
}

struct Layer {
    attn_norm: DevBuf,
    attn: Attn,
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
    /// experts read ahead into the stage's slots past the ring (NS_L3_AHEAD)
    pfs: Mutex<PfState>,
    /// two hidden states: one token's layers take turns writing one and reading the other
    flip: [DevBuf; 2],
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

/// A layer's state in a conversation (one a layer: the size of the larger variant does not matter)
#[allow(clippy::large_enum_variant)]
enum LState {
    /// the scan state [H][d][d] and the convolutions' last inputs [k-1][D] (q, k, v); the same after each row of a
    /// verify pass (snapshots of SNAP_ROWS - 1 rows; None with the drafter: the engine's, `Ling::snap`)
    Kda { s: DevBuf, conv: [DevBuf; 3], snap: Option<(DevBuf, [DevBuf; 3])> },
    /// the latent cache [position][latent + rope] fp16; Ling-3.3's indexer state
    Mla { c: DevBuf, idx: Option<IdxSt> },
}

/// An MLA layer's indexer state (Ling-3.3): the last 8 tokens' raw keys and pool gates (ring [8][2 x dim], slot pos % 8)
/// and every completed pool's key [ctx / kpool + 1][dim], float32
struct IdxSt {
    ring: DevBuf,
    pooled: DevBuf,
}

/// A conversation: each layer's state
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    st: Vec<LState>,
    last_rows: usize,
    /// the last pass's rows with snapshots (its rows when it had them, else 0: no rollback inside it)
    snapped: usize,
    /// with the engine's snapshots (the drafter): the pass that wrote them for this session
    snap_gen: u64,
    /// the drafter's rings
    ds: Option<dspark::DsState>,
    /// the pictures' spans in the conversation (their cells' M-RoPE positions follow from them; empty: text only)
    pub spans: Vec<vision::Span>,
}

pub struct Checkpoint {
    pub pos: usize,
    pub bytes: usize,
    /// per layer: KDA the state and the three convolutions' inputs; MLA the cache's first `pos` rows
    parts: Vec<Vec<u8>>,
}

impl Checkpoint {
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(b"LING3CK1")?;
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
        if &magic != b"LING3CK1" {
            return Err(bad("not a ling3 checkpoint"));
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
    /// the drafter's drafts for the next step (and whether this decoder drafts)
    pub ds: dspark::DecDraft,
}

impl Decoder {
    pub fn new(logits: Vec<f32>) -> Decoder {
        Decoder { logits: Some(logits), next: None, drafted: 0, accepted: 0, ds: Default::default() }
    }
    pub fn after(next: u32) -> Decoder {
        Decoder { logits: None, next: Some(next), drafted: 0, accepted: 0, ds: Default::default() }
    }
    /// The committed token handed over (to a batch step): its drafts dropped
    pub fn pending(&mut self) -> Option<u32> {
        self.ds.drafts.clear();
        self.ds.copy = None;
        self.ds.planned = false;
        self.next.take()
    }
    /// The conversation so far (its prompt and what is committed, the pending token last): copy drafts index it
    pub fn set_context(&mut self, tokens: &[u32]) {
        if self.ds.echo_on {
            self.ds.echo = Some(crate::echo::Echo::new(tokens));
        }
    }
    /// Copy drafts verified, accepted
    pub fn copy_drafts(&self) -> (u64, u64) {
        (self.ds.copied, self.ds.copy_kept)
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
    /// experts read ahead, those of them their layer used, and the file experts one-token passes needed (the guess's target)
    ahead: AtomicU64,
    ahead_used: AtomicU64,
    ahead_wanted: AtomicU64,
}

const NCAT: usize = 7;
const CATS: [&str; NCAT] = ["attn proj", "attend/scan", "route", "expert read wait", "expert products", "shared/dense", "other"];

/// A tensor read from the file a row at a time (the token embedding)
struct ConstTensor {
    name: String,
    ty: GType,
    cols: usize,
}

pub struct Ling<'g> {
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
    /// the DSpark drafter (NS_L3_DRAFT: engine/dspark.rs), and the KDA snapshots verify passes roll back with
    ds: Option<dspark::DSpark>,
    snap: dspark::Snaps,
    /// copy drafts (NS_L3_ECHO): a copy chain's verify pass at most (0: off)
    echo_rows: usize,
    /// Ling-3.3's pictures (vision.rs, vit.rs): the tower beside the model, when there is one
    pics: Option<Box<vit::Pics>>,
}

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

/// The source row of row `r` of a matrix whose rows come in groups of `group`, `rd` of them from `off` in each a rotated
/// part stored as halves (pair i = rows i and i + rd / 2): rows reordered into adjacent pairs (pair i = rows 2i and
/// 2i + 1), so a rotation of adjacent pairs (NORM) on the outputs is the halves' (NEOX) on the file's. The products
/// compute every output row alone, and the scores of the rotated parts (q . k) do not depend on the order of the pairs
pub fn halves_row(r: usize, group: usize, off: usize, rd: usize) -> usize {
    let (g, i) = (r / group, r % group);
    if i < off || i >= off + rd {
        return r;
    }
    let j = i - off;
    g * group + off + if j.is_multiple_of(2) { j / 2 } else { rd / 2 + j / 2 }
}

/// A matrix with its rows reordered: row r of the result is the file's row `src(r)`
fn mat_rows(f: &Gguf, gpu: &Arc<Gpu>, name: &str, bytes: &mut u64, src: &dyn Fn(usize) -> usize) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name}: missing")))?;
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    let raw = f.read(t).map_err(|x| e(x.0))?;
    let rb = t.ty.bytes(cols as u64).ok_or_else(|| e(format!("{name}: row size")))? as usize;
    if rb * rows != raw.len() {
        return Err(e(format!("{name}: {} bytes for {rows} rows of {rb}", raw.len())));
    }
    let mut out = vec![0u8; raw.len()];
    for r in 0..rows {
        let s = src(r);
        out[r * rb..(r + 1) * rb].copy_from_slice(&raw[s * rb..(s + 1) * rb]);
    }
    let buf = DevBuf::new(gpu, out.len() + 64)?;
    buf.write(0, &out)?;
    *bytes += out.len() as u64;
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

fn host_f32(f: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = f.tensor(name).ok_or_else(|| e(format!("{name}: missing")))?;
    if t.ty != GType::F32 {
        return Err(e(format!("{name}: float32 expected")));
    }
    let raw = f.read(t).map_err(|x| e(x.0))?;
    Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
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
    // SAFETY: src holds the n values in their type, out n halves.
    ffi::check(unsafe { (k.dequant_f16)(gpu.raw(), t.ty.code() as i32, src.ptr().cast_const(), n as i64, out.ptr().cast::<u16>()) }, name)?;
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

/// The routing of one token (llama.cpp's build_moe_ffn for this file): sigmoid probabilities; the bias added to choose;
/// with groups, each group's score the sum of its best two biased values and the picks from the best `group_used`
/// groups only; the best `used` by the biased value (ties: the lower index), in that order; their weights the
/// probabilities (unbiased) over their sum (at least 6.1e-5; with `eps` > 0 the sum plus `eps`, Ling-3.3's) times `scale`.
/// (expert, weight) by rank
#[allow(clippy::too_many_arguments)]
pub fn route(logits: &[f32], bias: &[f32], used: usize, groups: usize, group_used: usize, norm: bool, scale: f32, eps: f32) -> Vec<(usize, f32)> {
    let ne = logits.len();
    let probs: Vec<f32> = logits.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
    let sel: Vec<f32> = probs.iter().zip(bias).map(|(p, b)| p + b).collect();
    let mut allowed = vec![true; ne];
    if groups > 1 && group_used < groups && ne.is_multiple_of(groups) {
        let per = ne / groups;
        let mut gs: Vec<(f32, usize)> = (0..groups)
            .map(|g| {
                let mut v: Vec<f32> = sel[g * per..(g + 1) * per].to_vec();
                v.sort_by(|a, b| b.total_cmp(a));
                (v[0] + v.get(1).copied().unwrap_or(0.0), g)
            })
            .collect();
        gs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        allowed = vec![false; ne];
        for &(_, g) in gs.iter().take(group_used) {
            for a in allowed.iter_mut().skip(g * per).take(per) {
                *a = true;
            }
        }
    }
    let mut order: Vec<usize> = (0..ne).filter(|i| allowed[*i]).collect();
    order.sort_by(|&i, &j| sel[j].total_cmp(&sel[i]).then(i.cmp(&j)));
    order.truncate(used);
    let sum = match (norm, eps > 0.0) {
        (false, _) => 1.0,
        (true, false) => order.iter().map(|&i| probs[i]).sum::<f32>().max(6.103_515_6e-5),
        (true, true) => order.iter().map(|&i| probs[i]).sum::<f32>() + eps,
    };
    order.iter().map(|&i| (i, probs[i] / sum * scale)).collect()
}

/// One card's weights: its layers
struct Part {
    layers: Vec<Layer>,
    bytes: u64,
}

fn load_part(f: &Gguf, g: &Geometry, k: &ffi::Api, gpu: &Arc<Gpu>, range: std::ops::Range<usize>, log: &mut dyn FnMut(String)) -> Result<Part> {
    let mut bytes = 0u64;
    let c = g.n_embd as usize;
    let mut layers = Vec::with_capacity(range.len());
    for l in range.clone() {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let attn = if g.is_mla(l as u64) {
            let (h, lat, nope, vl) = (g.n_head as usize, g.kv_lora as usize, (g.key_mla - g.n_rot) as usize, g.value_mla as usize);
            let (kl, rd) = (g.key_mla as usize, g.n_rot as usize);
            // Ling-3.3's rotated parts as halves: q_b's rows (per head [nope | rope]) and kv_a's ([latent | rope]) reordered into pairs
            let (qb, kva) = if g.rope_halves {
                (mat_rows(f, gpu, &n("attn_q_b"), &mut bytes, &|r| halves_row(r, kl, nope, rd))?,
                 mat_rows(f, gpu, &n("attn_kv_a_mqa"), &mut bytes, &|r| halves_row(r, lat + rd, lat, rd))?)
            } else {
                (mat(f, gpu, &n("attn_q_b"), &mut bytes)?, mat(f, gpu, &n("attn_kv_a_mqa"), &mut bytes)?)
            };
            let idx = match &g.idx {
                Some(ix) => Some(Box::new(IdxW {
                    k: mat(f, gpu, &n("indexer.attn_k"), &mut bytes)?,
                    gate: mat(f, gpu, &n("indexer_compressor_gate"), &mut bytes)?,
                    proj: mat(f, gpu, &n("indexer.proj"), &mut bytes)?,
                    qb: mat(f, gpu, &n("indexer.attn_q_b"), &mut bytes)?,
                    ape: vecf(f, gpu, &n("indexer_compressor_ape"), (ix.kpool * ix.dim) as usize)?,
                    kn_w: vecf(f, gpu, &n("indexer.k_norm"), ix.dim as usize)?,
                    kn_b: vecf(f, gpu, &format!("blk.{l}.indexer.k_norm.bias"), ix.dim as usize)?,
                })),
                None => None,
            };
            Attn::Mla(Box::new(Mla {
                qa: mat(f, gpu, &n("attn_q_a"), &mut bytes)?,
                qa_norm: vecf(f, gpu, &n("attn_q_a_norm"), g.q_lora as usize)?,
                qb,
                kva,
                kva_norm: vecf(f, gpu, &n("attn_kv_a_norm"), lat)?,
                kb: half_tensor(f, gpu, k, &n("attn_k_b"), h * lat * nope, &mut bytes)?,
                vb: half_tensor(f, gpu, k, &n("attn_v_b"), h * vl * lat, &mut bytes)?,
                gate: mat(f, gpu, &n("attn_gate"), &mut bytes)?,
                o: mat(f, gpu, &n("attn_output"), &mut bytes)?,
                idx,
            }))
        } else {
            let d = g.kda_width() as usize;
            let kw = g.conv as usize;
            let a = host_f32(f, &format!("blk.{l}.ssm_a"))?;
            let a_neg: Vec<f32> = a.iter().map(|v| -v).collect();
            Attn::Kda(Box::new(Kda {
                q: mat(f, gpu, &n("attn_q"), &mut bytes)?,
                k: mat(f, gpu, &n("attn_k"), &mut bytes)?,
                v: mat(f, gpu, &n("attn_v"), &mut bytes)?,
                fa: mat(f, gpu, &n("ssm_f_a"), &mut bytes)?,
                ga: mat(f, gpu, &n("ssm_g_a"), &mut bytes)?,
                beta: mat(f, gpu, &n("ssm_beta"), &mut bytes)?,
                o: mat(f, gpu, &n("attn_output"), &mut bytes)?,
                conv: [vecf(f, gpu, &n("ssm_conv1d_q"), d * kw)?, vecf(f, gpu, &n("ssm_conv1d_k"), d * kw)?, vecf(f, gpu, &n("ssm_conv1d_v"), d * kw)?],
                dt: vecf(f, gpu, &format!("blk.{l}.ssm_dt.bias"), d)?,
                a_neg: DevBuf::from_f32(gpu, &a_neg)?,
                onorm: vecf(f, gpu, &n("ssm_norm"), g.kda_dim as usize)?,
            }))
        };
        let ffn = if (l as u64) < g.n_dense {
            Ffn::Dense(Dense {
                gate: mat(f, gpu, &n("ffn_gate"), &mut bytes)?,
                up: mat(f, gpu, &n("ffn_up"), &mut bytes)?,
                down: mat(f, gpu, &n("ffn_down"), &mut bytes)?,
                lim: g.clamp_shexp.get(l).copied().unwrap_or(0.0),
            })
        } else {
            let ne = g.n_expert as usize;
            Ffn::Moe(Box::new(Moe {
                router: mat(f, gpu, &n("ffn_gate_inp"), &mut bytes)?,
                bias: host_f32(f, &format!("blk.{l}.exp_probs_b.bias"))?,
                gate: experts(f, n("ffn_gate_exps"), ne)?,
                up: experts(f, n("ffn_up_exps"), ne)?,
                down: experts(f, n("ffn_down_exps"), ne)?,
                warm: vec![false; ne],
                lim: g.clamp_exp.get(l).copied().unwrap_or(0.0),
                shared: Dense {
                    gate: mat(f, gpu, &n("ffn_gate_shexp"), &mut bytes)?,
                    up: mat(f, gpu, &n("ffn_up_shexp"), &mut bytes)?,
                    down: mat(f, gpu, &n("ffn_down_shexp"), &mut bytes)?,
                    lim: g.clamp_shexp.get(l).copied().unwrap_or(0.0),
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

/// A session's state bytes for the layers of `range`: (fixed bytes, bytes a position); `snaps` the KDA snapshots a
/// session keeps itself (SNAP_ROWS - 1; 0 with the drafter, whose are the engine's)
fn state_bytes(g: &Geometry, range: std::ops::Range<usize>, snaps: usize) -> (usize, usize) {
    let (h, d, kw) = (g.n_head as usize, g.kda_dim as usize, g.conv as usize);
    let (mut fixed, mut per) = (0usize, 0usize);
    for l in range {
        if g.is_mla(l as u64) {
            per += g.mla_row() as usize * 2;
            if let Some(ix) = &g.idx {
                // the ring and one pool row more than whole pools; a pooled key every kpool positions
                let d = ix.dim as usize;
                fixed += IDX_RING * 2 * d * 4 + d * 4;
                per += (d * 4).div_ceil(ix.kpool as usize);
            }
        } else {
            let one = h * d * d * 4 + 3 * (kw - 1) * h * d * 4;
            fixed += one * (1 + snaps);
        }
    }
    (fixed, per)
}

impl<'g> Ling<'g> {
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &nextsycl_llm::LoadOptions, log: &mut dyn FnMut(String)) -> Result<Ling<'g>> {
        let t0 = Instant::now();
        let kv = o.kv;
        let g = Geometry::from_gguf(f).map_err(|x| e(x.0))?;
        g.check(f).map_err(|x| e(x.0))?;
        if gpus.is_empty() {
            return Err(e("no GPU"));
        }
        if g.kda_dim != 128 || g.n_rot != 64 || g.kv_lora != 512 || g.key_mla != 192 || g.value_mla != 128 {
            return Err(e(format!("ling3: KDA heads of {}, MLA latent {} rope {} key {} value {}: the kernels take 128 / 512 / 64 / 192 / 128",
                                 g.kda_dim, g.kv_lora, g.n_rot, g.key_mla, g.value_mla)));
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
        // two cards: the one that computes less takes the first layers, the other the rest and the head (NS_L3_ORDER=asis: the order given)
        let order = plan::card_order(&given, std::env::var("NS_L3_ORDER").is_ok_and(|v| v == "asis"));
        let ordered: Vec<Arc<Gpu>> = order.iter().map(|i| gpus[*i].clone()).collect();
        let cards_now: Vec<plan::CardInfo> = order.iter().map(|i| given[*i]).collect();
        let gpus = &ordered[..];
        let bounds = plan::layer_bounds(n_layer, ncard, std::env::var("NS_L3_SPLIT").ok().and_then(|v| v.parse::<usize>().ok()));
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
        // the drafter (NS_L3_DRAFT) on the last card: its weights, its rings a session, its sums; the engine's KDA
        // snapshots for its verify passes on every card (a session then keeps none of its own)
        let dopen = dspark::open(&g, o.draft, log)?;
        // copy drafts (NS_L3_ECHO) verify through the same passes: the snapshots then cover their rows too
        let echo_rows = if o.draft { dspark::echo_rows() } else { 0 };
        let shared_snaps = dopen.is_some() || echo_rows > 0;
        let snap_rows = dopen.as_ref().map_or(SNAP_ROWS, |d| dspark::verify_rows(d.block)).max(echo_rows);
        let own_snaps = if shared_snaps { 0 } else { SNAP_ROWS - 1 };
        let draft_on = |c: usize| -> usize {
            let snaps = if shared_snaps { dspark::snap_bytes(&g, ranges[c].clone(), snap_rows) } else { 0 };
            snaps + dopen.as_ref().map_or(0, |d| if c + 1 == ncard { d.weights + sessions * dspark::session_bytes(d, &g) + 2048 * g.n_embd as usize * 4 } else { 0 })
        };
        let reserves_at = |chunk: usize| -> Vec<plan::Reserve> {
            (0..ncard)
                .map(|c| {
                    let (fixed, per) = state_bytes(&g, ranges[c].clone(), own_snaps);
                    plan::Reserve {
                        // the arena, and what a prompt pass holds beside it
                        arena: arena_for(chunk, g.idx.is_some()) + plan::pass_extra(chunk, g.n_embd as usize),
                        kv: sessions * (fixed + kv_tokens * per),
                        draft: draft_on(c),
                        // the room left besides the arena and the caches (NS_L3_SPARE_GIB, default 1.9; never below the floor plus what the driver takes)
                        spare: (env_f64("NS_L3_SPARE_GIB").unwrap_or(1.9).max(1.6) * GIB as f64) as usize,
                    }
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
        // the prompt pass's rows: NS_L3_CHUNK, else the largest the cards hold (at most 4,096)
        let chunk = chunk_env().unwrap_or_else(|| plan::pick_chunk(&cards_now, &dense, &reserves_at));
        let mut reserves = reserves_at(chunk);
        log(format!("prompt passes of {chunk} rows (arena {:.2} GiB a card{})", gib(arena_for(chunk, g.idx.is_some())), if chunk_env().is_some() { ", NS_L3_CHUNK" } else { "" }));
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
        // the drafter and the engine's snapshots now (their VRAM is gone from what the cards report free below: the reserve
        // keeps only the sessions' rings, made later)
        let ds_session = dopen.as_ref().map_or(0, |d| sessions * dspark::session_bytes(d, &g));
        let ds = match dopen {
            Some(d) => {
                let ds = dspark::load(d, &g, k, last, ncard - 1, log)?;
                if ds.taps.iter().any(|&l| l < n_layer && owner[l] != ncard - 1) {
                    return Err(e(format!("the drafter's target layers {:?} are not all on the last card (NS_L3_SPLIT)", ds.taps)));
                }
                bytes += ds.bytes;
                Some(ds)
            }
            None => None,
        };
        let snap = if shared_snaps {
            let lg: Vec<&Arc<Gpu>> = (0..n_layer).map(|l| &gpus[owner[l]]).collect();
            for (c, r) in reserves.iter_mut().enumerate() {
                r.draft = if c + 1 == ncard { ds_session } else { 0 };
            }
            dspark::shared_snaps(&g, &lg, snap_rows)?
        } else {
            dspark::Snaps::own(SNAP_ROWS)
        };
        if echo_rows >= 2 {
            log(format!("NS_L3_ECHO: copy drafts from the conversation, verify passes of up to {echo_rows} rows"));
        }

        // ---- what each card keeps of the experts
        let reader = Arc::new(Reader::open(&f.paths)?);
        let slot_max = layers.iter().filter_map(|l| if let Ffn::Moe(m) = &l.ffn { Some(m.layout().2) } else { None }).max().unwrap_or(256);
        let arena_bytes = arena_for(chunk, g.idx.is_some());
        let mut vram_left = Vec::new();
        for (c, gpu) in gpus.iter().enumerate() {
            let (total, free) = gpu.memory()?;
            let cap = env_f64("NS_L3_VRAM_GIB").or(o.expert_bytes.map(|b| b as f64 / GIB as f64)).map(|v| (v * GIB as f64) as usize);
            vram_left.push(plan::expert_room(free.unwrap_or(total) as usize, &reserves[c], cap));
        }
        let exp_bytes: Vec<usize> = ranges
            .iter()
            .map(|r| layers[r.clone()].iter().map(|l| if let Ffn::Moe(m) = &l.ffn { m.layout().2.next_multiple_of(256) * g.n_expert as usize } else { 0 }).sum())
            .collect();
        let stage_bytes = (2 * WAVE + if ahead() > 0 { PF_SLOTS } else { 0 }) * slot_max;
        let host_total = match env_f64("NS_L3_PIN_GIB").or(o.mirror_bytes.map(|b| b as f64 / GIB as f64)) {
            Some(v) => (v * GIB as f64) as usize,
            // what is available less 16 GiB for the system, the page cache and the other programs, at most PIN_DEFAULT_GIB
            None => mem_available().saturating_sub(16 * GIB + ncard * stage_bytes).min(PIN_DEFAULT_GIB * GIB),
        };
        // pinned memory in proportion to what the cards cannot hold in VRAM
        let short: Vec<usize> = exp_bytes.iter().zip(&vram_left).map(|(a, b)| a.saturating_sub(*b)).collect();
        let short_sum: usize = short.iter().sum::<usize>().max(1);
        let host_left: Vec<usize> = short.iter().map(|s| (host_total as f64 * *s as f64 / short_sum as f64) as usize).map(|h| h / SLAB * SLAB).collect();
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
                pfs: Mutex::new(PfState { free: if ahead() > 0 { (0..PF_SLOTS).rev().collect() } else { Vec::new() }, map: HashMap::new() }),
                flip: [DevBuf::f32(gpu, 8 * c)?, DevBuf::f32(gpu, 8 * c)?],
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
                                        reader.read(shard, off, tmp[at..].as_mut_ptr(), len, false).map_err(e)?;
                                    }
                                    r.buf.write(0, &tmp)
                                } else {
                                    for &(shard, off, len, at) in &src.mats {
                                        // SAFETY: at + len is inside this expert's slot, which no one else writes.
                                        reader.read(shard, off, unsafe { r.buf.ptr().cast::<u8>().add(at) }, len, false).map_err(e)?;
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
        // the warm tier: the next-ranked experts read once through the page cache, up to what leaves NS_L3_CACHE_MARGIN_GIB
        // available (default 8). Not pinned: the kernel takes them back when anything needs the memory, and the other
        // experts' reads go O_DIRECT, so they do not push these out
        let margin = (env_f64("NS_L3_CACHE_MARGIN_GIB").unwrap_or(8.0) * GIB as f64) as usize;
        let mut budget = match env_f64("NS_L3_CACHE_GIB") {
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
        if std::env::var("NS_L3_CACHE_DROP").map_or(true, |v| v != "0") {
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
                                    if let Err(x) = reader.read(sh, o, tmp.as_mut_ptr(), n, true) {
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
            Some(_) if fused() => format!("silo {}: the decode experts' fused gate+up and down launches", crate::ARCH),
            Some(_) => "silo loaded, its fused experts off (NS_L3_FUSED=0)".into(),
            None => "no silo: the decode experts on the shared kernels".into(),
        });
        let nl = layers.len();
        let pics = vit::Pics::open(f, g.n_embd as usize, g.n_rot as usize, arena_bytes, log);
        Ok(Ling {
            file: f,
            cards,
            owner,
            k,
            g,
            layers,
            out_norm,
            embd,
            head,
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
            ds,
            snap,
            echo_rows,
            pics,
        })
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
            v.push(format!("[read ahead (NS_L3_AHEAD={}): {} experts guessed and read for the next layer; {} of the {} file experts one-token passes needed were among them]", ahead(),
                           c.ahead.load(Relaxed), c.ahead_used.load(Relaxed), c.ahead_wanted.load(Relaxed)));
        }
        v.extend(self.ds_lines());
        v.push(format!("[decode's file reads by the host's wait: {} under 1 ms, {} under 2 ms, {} longer]", c.read_wait[0].load(Relaxed), c.read_wait[1].load(Relaxed), c.read_wait[2].load(Relaxed)));
        let (a, b, d) = (c.vram.load(Relaxed), c.pinned.load(Relaxed), c.file.load(Relaxed));
        v.push(format!("[experts used: {a} from VRAM, {b} from pinned host memory, {d} read from the file ({:.1}% on the cards); {:.1} GiB read from the file in all; {} moved into VRAM by recency; \
                        the host waited {:.2} s for the routers' read-backs, {:.2} s for expert reads]",
                       100.0 * (a + b) as f64 / (a + b + d).max(1) as f64, self.reader.bytes.load(Relaxed) as f64 / GIB as f64, c.promoted.load(Relaxed), c.rb_ns.load(Relaxed) as f64 * 1e-9,
                       c.join_ns.load(Relaxed) as f64 * 1e-9));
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

    fn add(&self, cd: &Card, y: &DevBuf, x: &DevBuf, n: usize) -> Result<()> {
        // SAFETY: both hold n floats.
        ffi::check(unsafe { (self.k.add)(cd.gpu.raw(), y.fp(), x.fp(), n as i64) }, "add")
    }

    fn swiglu(&self, cd: &Card, gate: &DevBuf, up: &DevBuf, n: usize, lim: f32) -> Result<()> {
        // SAFETY: both hold n floats; out = gate in place.
        ffi::check(unsafe { (self.k.swiglu)(cd.gpu.raw(), gate.fp(), up.fp(), gate.fp(), n as i64, lim) }, "swiglu")
    }

    /// Whether a matrix of this type and width has a decode-width kernel
    fn mmvq_ok(&self, ty: GType, cols: usize) -> bool {
        // SAFETY: plain query.
        cols.is_multiple_of(256) && ty != GType::F32 && unsafe { (self.k.mmvq_supported)(ty.code() as i32) } != 0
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

    /// y [n, rows] = the matrix at `w` (stored blocks of `ty`, `rows` rows of `cols`) . the n columns of `xq`
    #[allow(clippy::too_many_arguments)]
    fn mmvq_at(&self, cd: &Card, ty: GType, w: *const u8, xq: &DevBuf, cols: usize, rows: usize, n: usize, y: &DevBuf) -> Result<()> {
        y.bounds(0, n * rows * 4)?;
        // SAFETY: w is a device matrix of rows * cols values (the callers' slices), xq the n columns, y checked.
        let rc = unsafe { (self.k.mmvq)(cd.gpu.raw(), ty.code() as i32, w.cast(), xq.ptr().cast_const(), y.fp(), cols as i64, rows as i64, n as i64) };
        ffi::check(rc, "mmvq")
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
        if t <= 8 && self.mmvq_ok(w.ty, w.cols) {
            let m = cd.ar().mark();
            let xq = self.quantize(cd, x, t, w.cols)?;
            self.mmvq_at(cd, w.ty, w.buf.ptr().cast::<u8>().cast_const(), &xq, w.cols, w.rows, t, y)?;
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
            // SAFETY: the byte range of rows [r0, r0 + nr) is inside w.buf; tmp holds nr * cols halves; y has the t * rows floats checked above.
            unsafe {
                let src = w.buf.ptr().cast::<u8>().add(r0 * row_bytes).cast();
                ffi::check((self.k.dequant_f16)(raw, w.ty.code() as i32, src, (nr * w.cols) as i64, tmp.ptr().cast::<u16>()), "dequant_f16")?;
                ffi::check((self.k.gemm_f16)(raw, t as i64, nr as i64, w.cols as i64, x16.ptr().cast::<u16>().cast_const(), w.cols as i64, tmp.ptr().cast::<u16>().cast_const(),
                                             y.fp().add(r0), w.rows as i64, 0), "gemm_f16")?;
            }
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
        let mut xq: Option<DevBuf> = None;
        for (w, y) in mats {
            if self.mmvq_ok(w.ty, w.cols) {
                if xq.is_none() {
                    xq = Some(self.quantize(cd, x, t, cols)?);
                }
                self.mmvq_at(cd, w.ty, w.buf.ptr().cast::<u8>().cast_const(), xq.as_ref().unwrap(), w.cols, w.rows, t, y)?;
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
        // SAFETY: wp holds the matrix's rows * cols values in the type; w16 holds as many halves; x16 n * cols, y n * rows.
        unsafe {
            ffi::check((self.k.dequant_f16)(cd.gpu.raw(), w.ty.code() as i32, wp.cast(), nv as i64, w16.ptr().cast::<u16>()), "dequant_f16")?;
            ffi::check((self.k.gemm_f16)(cd.gpu.raw(), n as i64, w.rows as i64, w.cols as i64, x16.ptr().cast::<u16>().cast_const(), w.cols as i64,
                                         w16.ptr().cast::<u16>().cast_const(), y.fp(), w.rows as i64, 0), "gemm_f16")?;
        }
        cd.ar().rewind(m);
        Ok(())
    }

    fn embed(&self, cd: &Card, tokens: &[u32]) -> Result<DevBuf> {
        let c = &self.embd;
        let row = c.ty.bytes(c.cols as u64).ok_or_else(|| e("embedding row"))? as usize;
        let t = self.file.tensor(&c.name).ok_or_else(|| e("token_embd missing"))?;
        let mut host = vec![0u8; tokens.len() * row];
        for (i, &tok) in tokens.iter().enumerate() {
            // (a picture's cell: a stand-in row here, its own written below)
            let tok = if self.pics.is_some() && vision::is_image(tok) { 0 } else { tok };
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
        if self.has_pictures(tokens) {
            self.put_images(tokens, &x)?;
        }
        cd.gpu.sync()?;
        Ok(x)
    }

    // ---- the attention

    /// Kimi Delta Attention over `t` rows (docs/glm5next.md has the recurrence; GLM-5.3's kernels): the state and the
    /// convolutions' inputs in `st` move on; with 2..=snap.rows rows the state after each row but the last is kept for a rollback
    /// (the session's snapshots, or with the drafter the engine's)
    #[allow(clippy::too_many_arguments)]
    fn kda(&self, cd: &Card, l: usize, w: &Kda, st: &LState, xn: &DevBuf, t: usize, tap: Tap) -> Result<DevBuf> {
        let LState::Kda { s, conv, snap } = st else { return Err(e("a KDA layer without its state")) };
        let (snap_s, snap_c) = match (snap, self.snap.shared.get(l)) {
            (Some((ss, sc)), _) => (ss, sc),
            (None, Some(Some(sh))) => (&sh.s, &sh.c),
            _ => return Err(e("a KDA layer without its snapshots")),
        };
        let g = &self.g;
        let (h, d, kw) = (g.n_head as usize, g.kda_dim as usize, g.conv as usize);
        let dd = h * d;
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let mut tm = Instant::now();
        // the output first, the temporaries after it: they go back before the MoE (a prompt pass holds one or the other)
        let o = a.f32(t * g.n_embd as usize)?;
        let mk = a.mark();
        let (pq, pk, pv, fa, ga) = (a.f32(t * dd)?, a.f32(t * dd)?, a.f32(t * dd)?, a.f32(t * dd)?, a.f32(t * dd)?);
        let beta = a.f32(t * h)?;
        self.products(cd, xn, t, &[(&w.q, &pq), (&w.k, &pk), (&w.v, &pv), (&w.fa, &fa), (&w.ga, &ga)])?;
        self.matmul(cd, &w.beta, xn, t, &beta)?;
        self.lap(cd, l, 0, &mut tm);
        let snapping = (2..=self.snap.rows).contains(&t);
        let mut outs = Vec::with_capacity(3);
        for (i, p) in [&pq, &pk, &pv].into_iter().enumerate() {
            let out = a.f32(t * dd)?;
            let sp = if snapping { snap_c[i].fp() } else { std::ptr::null_mut() };
            // SAFETY: p, out hold t * dd floats; the state (kw - 1) * dd; the taps dd * kw; the snapshot (snap.rows - 1) rows of the state.
            ffi::check(unsafe { (self.k.conv_silu)(raw, p.fp(), conv[i].fp(), w.conv[i].fp(), out.fp(), t as i64, dd as i64, kw as i32, sp) }, "conv_silu")?;
            outs.push(out);
        }
        let (q, k, v) = (&outs[0], &outs[1], &outs[2]);
        // SAFETY: q, k hold t * h rows of d; fa t * dd; beta t * h; dt dd; a_neg h.
        unsafe {
            ffi::check((self.k.l2_norm)(raw, q.fp(), (t * h) as i64, d as i64, g.rms_eps as f32), "l2_norm q")?;
            ffi::check((self.k.l2_norm)(raw, k.fp(), (t * h) as i64, d as i64, g.rms_eps as f32), "l2_norm k")?;
            ffi::check((self.k.kda_gate)(raw, fa.fp(), w.dt.fp(), w.a_neg.fp(), t as i64, h as i64, d as i64, g.kda_low as f32), "kda_gate")?;
        }
        tap(&format!("kda_gate-{l}"), &fa)?;
        // SAFETY: as above.
        unsafe {
            ffi::check((self.k.exp)(raw, fa.fp(), (t * dd) as i64), "exp")?;
            ffi::check((self.k.sigmoid)(raw, beta.fp(), (t * h) as i64), "sigmoid")?;
        }
        let scan = a.f32(t * dd)?;
        let sp = if snapping { snap_s.fp() } else { std::ptr::null_mut() };
        // SAFETY: q, k, v, fa, scan t * dd floats; beta t * h; s h * d * d; the snapshot (snap.rows - 1) states.
        ffi::check(unsafe { (self.k.kda_scan)(raw, q.fp(), k.fp(), v.fp(), fa.fp(), beta.fp(), s.fp(), scan.fp(), t as i64, h as i64, d as i64, sp) }, "kda_scan")?;
        self.lap(cd, l, 1, &mut tm);
        let y = a.f32(t * dd)?;
        // SAFETY: scan, ga, y t * dd floats; onorm d.
        ffi::check(unsafe { (self.k.kda_out)(raw, scan.fp(), ga.fp(), w.onorm.fp(), y.fp(), t as i64, h as i64, d as i64, g.rms_eps as f32) }, "kda_out")?;
        self.matmul(cd, &w.o, &y, t, &o)?;
        self.lap(cd, l, 0, &mut tm);
        tap(&format!("kda_out-{l}"), &o)?;
        a.rewind(mk);
        Ok(o)
    }

    /// Gated MLA over `t` rows at positions p0.. (deepseek2's steps: the latent cache, the absorbed queries; then a
    /// sigmoid gate a head on the values before the output projection). Ling-3.3: the indexer first (`select`); a row
    /// with a selection attends to its cells only (decode widths: each such row's cells gathered and the one-launch
    /// kernel over them; prompt passes: GLM-5.3's gathered GEMMs over each row's cells)
    #[allow(clippy::too_many_arguments)]
    fn mla(&self, cd: &Card, l: usize, w: &Mla, st: &LState, xn: &DevBuf, t: usize, p0: usize, spans: &[vision::Span], tap: Tap) -> Result<DevBuf> {
        let LState::Mla { c: cache, idx: ist } = st else { return Err(e("an MLA layer without its cache")) };
        let g = &self.g;
        let (nh, kl, nope, rd, lat, vl) = (g.n_head as usize, g.key_mla as usize, (g.key_mla - g.n_rot) as usize, g.n_rot as usize, g.kv_lora as usize, g.value_mla as usize);
        let cr = lat + rd;
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let eps = g.rms_eps as f32;
        let base = g.rope_base as f32;
        let scale = 1.0 / (kl as f32).sqrt();
        // the rows' rotary positions: their cells (text), or with pictures in the session their M-RoPE positions (vit.rs)
        let ra = RopeAt::of(spans, p0, t);
        let mut tm = Instant::now();
        // the output first, the temporaries after it: they go back before the MoE (a prompt pass holds one or the other)
        let o = a.f32(t * g.n_embd as usize)?;
        let mk = a.mark();
        let qa = a.f32(t * g.q_lora as usize)?;
        let kv = a.f32(t * cr)?;
        let gt = a.f32(t * nh)?;
        self.products(cd, xn, t, &[(&w.qa, &qa), (&w.kva, &kv)])?;
        self.matmul(cd, &w.gate, xn, t, &gt)?;
        self.rms(cd, &qa, &w.qa_norm, &qa, t, g.q_lora as usize)?;
        let q = a.f32(t * nh * kl)?;
        self.matmul(cd, &w.qb, &qa, t, &q)?;
        cache.bounds((p0 + t) * cr * 2 - cr * 2, cr * 2)?;
        if ra == RopeAt::At(p0 as i64) {
            // SAFETY: kv holds t rows of cr floats; the cache's rows p0..p0 + t are inside it (checked).
            ffi::check(unsafe { (self.k.kv_store)(raw, kv.fp(), w.kva_norm.fp(), eps, cache.ptr().cast::<u16>(), t as i64, lat as i64, rd as i64, p0 as i64, base, 1.0, 0.0, 1.0, 0.0, 0.0) },
                       "kv_store")?;
        } else {
            self.kv_store_pictures(cd, &kv, &w.kva_norm, cache, t, p0, &ra)?;
        }
        self.lap(cd, l, 0, &mut tm);
        // Ling-3.3: the indexer's pooled keys, and the rows' selections once a row sees more pools than it keeps
        let sel = match (&w.idx, ist, &g.idx) {
            (Some(iw), Some(is), Some(ix)) => self.select(cd, l, iw, is, ix, xn, &qa, t, p0, spans, &ra, &mut *tap)?,
            _ => None,
        };
        self.lap(cd, l, 1, &mut tm);
        let oh = a.f32(t * nh * vl)?;
        if t <= 8 && (sel.is_some() || p0 + t <= mla_fused_max()) {
            match &ra {
                // SAFETY: q holds t rows of nh heads of kl; the rotated part at nope.
                RopeAt::At(at) => ffi::check(unsafe { (self.k.rope)(raw, q.fp(), t as i64, nh as i64, (nh * kl) as i64, kl as i64, nope as i64, rd as i64, *at, base, 1.0, 0.0, 1.0, 0.0, 0.0,
                                                                    std::ptr::null_mut(), 0, 0) }, "rope q")?,
                RopeAt::Rows(_) => self.rope_pictures(cd, &q, t, nh, nh * kl, kl, nope, &ra, None)?,
            }
            let (kb, vb) = (w.kb.ptr().cast::<u16>().cast_const(), w.vb.ptr().cast::<u16>().cast_const());
            match &sel {
                // SAFETY: q [t, nh, kl], kb / vb the layer's fp16 tables, the cache p0 + t rows; oh t * nh * vl.
                None => ffi::check(unsafe { (self.k.mla_decode)(raw, q.fp(), kb, vb, cache.ptr().cast::<u16>().cast_const(), oh.fp(), t as i64, nh as i64, p0 as i64, scale) }, "mla_decode")?,
                Some(sl) => {
                    // a row at a time (a verify pass's rows as one-token passes): a row that sees every earlier cell over the cache, one
                    // with a selection over its cells gathered (the kernel reads its first count rows)
                    let ncell = 4 * sl.kp + 3;
                    let idx = a.bytes(t * ncell * 4)?;
                    let cnt = a.bytes(t * 4)?;
                    // SAFETY: sel [t][kp] and its counts [t]; idx t rows of ncell cells, cnt t counts.
                    ffi::check(unsafe { (self.k.mla_cells)(raw, sl.sel.ptr().cast::<i32>().cast_const(), sl.cnt.ptr().cast::<i32>().cast_const(), t as i64, sl.kp as i64, p0 as i64,
                                                           idx.ptr().cast::<i32>(), cnt.ptr().cast::<i32>(), ncell as i64) }, "mla_cells")?;
                    for r in 0..t {
                        let (qr, or) = (q.view(r * nh * kl * 4, nh * kl * 4)?, oh.view(r * nh * vl * 4, nh * vl * 4)?);
                        let p = p0 + r;
                        if sl.host[r] < 0 {
                            // SAFETY: row r's q and out; the cache's rows up to p.
                            ffi::check(unsafe { (self.k.mla_decode)(raw, qr.fp(), kb, vb, cache.ptr().cast::<u16>().cast_const(), or.fp(), 1, nh as i64, p as i64, scale) }, "mla_decode")?;
                        } else {
                            let n = 4 * sl.kp + (p + 1) % 4;
                            let rows = a.bytes(n * cr * 2)?;
                            // SAFETY: row r's n cell indices (positions <= p, inside the cache); rows n * cr halves; the kernel reads rows 0..n.
                            unsafe {
                                ffi::check((self.k.gather_h)(raw, cache.ptr().cast::<u16>().cast_const(), idx.ptr().cast::<i32>().cast_const().add(r * ncell), rows.ptr().cast::<u16>(), n as i64,
                                                             cr as i64), "gather_h")?;
                                ffi::check((self.k.mla_decode)(raw, qr.fp(), kb, vb, rows.ptr().cast::<u16>().cast_const(), or.fp(), 1, nh as i64, n as i64 - 1, scale), "mla_decode")?;
                            }
                        }
                    }
                }
            }
        } else {
            // the queries [t, heads, lat + rope]: the rotated part straight from the rotation, the absorbed one by k_b
            let qf = a.f32(t * nh * cr)?;
            let qf_rope = qf.view(lat * 4, (t * nh * cr - lat) * 4)?;
            match &ra {
                // SAFETY: q as above; the rotated part also written to qf's rope columns (rows nh * cr, heads cr apart).
                RopeAt::At(at) => ffi::check(unsafe { (self.k.rope)(raw, q.fp(), t as i64, nh as i64, (nh * kl) as i64, kl as i64, nope as i64, rd as i64, *at, base, 1.0, 0.0, 1.0, 0.0, 0.0,
                                                                    qf_rope.fp(), (nh * cr) as i64, cr as i64) }, "rope q")?,
                RopeAt::Rows(_) => self.rope_pictures(cd, &q, t, nh, nh * kl, kl, nope, &ra, Some((&qf_rope, nh * cr, cr)))?,
            }
            let q16 = a.bytes(t * nh * kl * 2)?;
            // SAFETY: t * nh * kl floats into halves.
            ffi::check(unsafe { (self.k.to_f16)(raw, q.fp(), q16.ptr().cast::<u16>(), (t * nh * kl) as i64) }, "to_f16 q")?;
            for hh in 0..nh {
                // q~ [t, lat] = q_nope [t, nope] . k_b[h]^T ([lat][nope])
                // SAFETY: the head's columns of q16 (rows nh * kl apart), its k_b table, its columns of qf (rows nh * cr apart).
                ffi::check(unsafe { (self.k.gemm_f16)(raw, t as i64, lat as i64, nope as i64, q16.ptr().cast::<u16>().cast_const().add(hh * kl), (nh * kl) as i64,
                                                      w.kb.ptr().cast::<u16>().cast_const().add(hh * lat * nope), qf.fp().add(hh * cr), (nh * cr) as i64, 0) }, "gemm_f16 q~")?;
            }
            let qh = a.bytes(t * nh * cr * 2)?;
            // SAFETY: t * nh * cr floats into halves.
            ffi::check(unsafe { (self.k.to_f16)(raw, qf.fp(), qh.ptr().cast::<u16>(), (t * nh * cr) as i64) }, "to_f16 qf")?;
            let n = p0 + t;
            let nc = n.next_multiple_of(64).min(cache.len / (cr * 2));
            let u = a.f32(t * nh * lat)?;
            let rb = ((128usize << 20) / (nh * nc * 4)).clamp(1, t);
            let mark = a.mark();
            if let Some(sl) = &sel {
                self.attend_cells(cd, sl, cache, &qh, &u, t, p0, scale)?;
            } else {
                for r0 in (0..t).step_by(rb) {
                    a.rewind(mark);
                    let tr = rb.min(t - r0);
                    let sc = a.f32(tr * nh * nc)?;
                    let cnt: Vec<u8> = (0..tr).flat_map(|i| ((p0 + r0 + i + 1) as i32).to_le_bytes()).collect();
                    let cb = a.bytes(cnt.len())?;
                    cb.write_async(0, &cnt)?;
                    let ph = a.bytes(tr * nh * nc * 2)?;
                    // SAFETY: scores [tr * nh, nc] = qh rows . the cache's first nc rows^T; the masked softmax over each row's own count; the latents
                    // u [tr * nh, lat] = p . the cache's latent columns (rows cr apart).
                    unsafe {
                        ffi::check((self.k.gemm_f16)(raw, (tr * nh) as i64, nc as i64, cr as i64, qh.ptr().cast::<u16>().cast_const().add(r0 * nh * cr), cr as i64, cache.ptr().cast::<u16>().cast_const(),
                                                     sc.fp(), nc as i64, 0), "gemm_f16 scores")?;
                        ffi::check((self.k.softmax_masked)(raw, sc.fp(), tr as i64, nh as i64, nc as i64, cb.ptr().cast::<i32>().cast_const(), scale), "softmax_masked")?;
                        ffi::check((self.k.to_f16)(raw, sc.fp(), ph.ptr().cast::<u16>(), (tr * nh * nc) as i64), "to_f16 p")?;
                        ffi::check((self.k.gemm_batch_h)(raw, 1, 0, (tr * nh) as i64, lat as i64, nc as i64, ph.ptr().cast::<u16>().cast_const(), nc as i64, (tr * nh * nc) as i64,
                                                         cache.ptr().cast::<u16>().cast_const(), cr as i64, (nc * cr) as i64, u.fp().add(r0 * nh * lat), lat as i64, (tr * nh * lat) as i64, 0),
                                   "gemm u")?;
                    }
                }
            }
            a.rewind(mark);
            let uh = a.bytes(t * nh * lat * 2)?;
            // SAFETY: t * nh * lat floats into halves.
            ffi::check(unsafe { (self.k.to_f16)(raw, u.fp(), uh.ptr().cast::<u16>(), (t * nh * lat) as i64) }, "to_f16 u")?;
            for hh in 0..nh {
                // out [t, vl] = u_h [t, lat] . v_b[h]^T ([vl][lat])
                // SAFETY: the head's columns of uh (rows nh * lat apart), its v_b table, its columns of oh (rows nh * vl apart).
                ffi::check(unsafe { (self.k.gemm_f16)(raw, t as i64, vl as i64, lat as i64, uh.ptr().cast::<u16>().cast_const().add(hh * lat), (nh * lat) as i64,
                                                      w.vb.ptr().cast::<u16>().cast_const().add(hh * vl * lat), oh.fp().add(hh * vl), (nh * vl) as i64, 0) }, "gemm_f16 v")?;
            }
        }
        self.lap(cd, l, 1, &mut tm);
        // SAFETY: oh [t, nh, vl], gt [t, nh].
        ffi::check(unsafe { (self.k.head_gate)(raw, oh.fp(), gt.fp(), t as i64, nh as i64, vl as i64) }, "head_gate")?;
        self.matmul(cd, &w.o, &oh, t, &o)?;
        self.lap(cd, l, 0, &mut tm);
        tap(&format!("mla_out-{l}"), &o)?;
        a.rewind(mk);
        Ok(o)
    }

    /// Ling-3.3's lightning indexer on MLA layer `l` (model::Indexer; llama.cpp-xylo's build_kpool_select in its CSA form) for
    /// the pass's `t` rows at p0, on xn (the attention's input) and qa (the normed q_a): the raw keys and pool gates
    /// pooled into the keys of the pools the pass completes (GLM-5.3's ns_idx_pool), LayerNormed and rotated at each
    /// pool's first position; then, when the last row sees more pools than it keeps (past ~2,048 tokens), each row's
    /// pool scores (sum over heads of relu(q . k) x weight, its incomplete pool not scored) and its best pools. None:
    /// every row sees every earlier cell. Decode widths score a row at a time over the pools it sees (a verify pass's
    /// rows as one-token passes); prompt passes in blocks of rows whose scores fit IDX_S_FLOATS
    #[allow(clippy::too_many_arguments)]
    fn select(&self, cd: &Card, l: usize, iw: &IdxW, is: &IdxSt, ix: &crate::model::Indexer, xn: &DevBuf, qa: &DevBuf, t: usize, p0: usize, spans: &[vision::Span], ra: &RopeAt,
              tap: Tap) -> Result<Option<Sel>> {
        let g = &self.g;
        let (d, hh, kp, kpool, rd) = (ix.dim as usize, ix.heads as usize, ix.pools() as usize, ix.kpool as usize, g.n_rot as usize);
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let base = g.rope_base as f32;
        let n = (p0 + t) / kpool;
        // the selection outlives the scratch below (the attention reads it)
        let sel = if n > kp { Some((a.bytes(t * kp * 4)?, a.bytes(t * 4)?)) } else { None };
        let mk = a.mark();
        let ik = a.f32(t * d)?;
        let ig = a.f32(t * d)?;
        self.matmul(cd, &iw.k, xn, t, &ik)?;
        self.matmul(cd, &iw.gate, xn, t, &ig)?;
        tap(&format!("indexer_k-{l}"), &ik)?;
        tap(&format!("indexer_gate-{l}"), &ig)?;
        // SAFETY: ring [8][2d], ik / ig t rows of d, ape [kpool][d], pooled holds a row for every pool up to the session's context.
        ffi::check(unsafe { (self.k.idx_pool)(raw, is.ring.fp(), ik.fp(), ig.fp(), iw.ape.fp(), is.pooled.fp(), p0 as i64, t as i64, d as i64) }, "idx_pool")?;
        let (j0, j1) = (p0 / kpool, (p0 + t) / kpool);
        if j1 > j0 && spans.is_empty() {
            // SAFETY: the pooled rows j0..j1 the call above wrote; w, b d floats.
            ffi::check(unsafe { (self.k.pool_keys)(raw, is.pooled.fp(), iw.kn_w.fp(), iw.kn_b.fp(), j0 as i64, (j1 - j0) as i64, d as i64, rd as i64, kpool as i64, ix.ln_eps as f32, base) },
                       "pool_keys")?;
        } else if j1 > j0 {
            // pictures in the session: each pool rotated at its first cell's M-RoPE position
            self.pool_keys_pictures(cd, &is.pooled, &iw.kn_w, &iw.kn_b, j0, j1, d, kpool, ix.ln_eps as f32, spans)?;
        }
        let Some((sb, cb)) = sel else {
            a.rewind(mk);
            return Ok(None);
        };
        let iq = a.f32(t * hh * d)?;
        self.matmul(cd, &iw.qb, qa, t, &iq)?;
        match ra {
            // SAFETY: iq t rows of hh heads of d; the first rd of each head rotated in pairs at the row's position.
            RopeAt::At(at) => ffi::check(unsafe { (self.k.rope)(raw, iq.fp(), t as i64, hh as i64, (hh * d) as i64, d as i64, 0, rd as i64, *at, base, 1.0, 0.0, 1.0, 0.0, 0.0,
                                                                std::ptr::null_mut(), 0, 0) }, "rope iq")?,
            RopeAt::Rows(_) => self.rope_pictures(cd, &iq, t, hh, hh * d, d, 0, ra, None)?,
        }
        let wt = a.f32(t * hh)?;
        self.matmul(cd, &iw.proj, xn, t, &wt)?;
        tap(&format!("indexer_weights-{l}"), &wt)?;
        // (r0, rows, the pools they are scored over): decode widths a row at a time over its own pools, prompt passes blocks
        let blocks: Vec<(usize, usize, usize)> = if t <= 8 {
            (0..t).map(|r| (r, 1, ((p0 + r + 1) / kpool).max(1))).collect()
        } else {
            let rows = (IDX_S_FLOATS / n).clamp(1, t);
            (0..t).step_by(rows).map(|r0| (r0, rows.min(t - r0), n)).collect()
        };
        let rows_max = blocks.iter().map(|b| b.1).max().unwrap_or(1);
        let score = a.f32(rows_max * n)?;
        let nc_max = (IDX_S_FLOATS / (rows_max * hh)).clamp(1, n);
        let sbuf = a.f32(rows_max * hh * nc_max)?;
        for &(r0, tr, nr) in &blocks {
            let mut j = 0;
            while j < nr {
                let nc = nc_max.min(nr - j);
                // SAFETY: S [tr * hh, nc] = iq's rows r0.. (hh heads of d each) . pooled rows j..j + nc ^T; score rows nr apart, tr of them;
                // the head weights' rows r0..
                unsafe {
                    ffi::check((self.k.gemm)(raw, (tr * hh) as i64, nc as i64, d as i64, iq.fp().add(r0 * hh * d), d as i64, is.pooled.fp().add(j * d), sbuf.fp(), nc as i64, 0), "gemm idx")?;
                    ffi::check((self.k.idx_score)(raw, sbuf.fp(), wt.fp().add(r0 * hh), score.fp(), tr as i64, hh as i64, j as i64, nc as i64, nr as i64, (p0 + r0) as i64), "idx_score")?;
                }
                j += nc;
            }
            if tr == t {
                tap(&format!("indexer_score-{l}"), &score.view(0, t * nr * 4)?)?;
            }
            if nr > kp {
                // SAFETY: score tr rows of nr; sel's rows r0.. hold kp each.
                ffi::check(unsafe { (self.k.topk)(raw, score.fp(), sb.ptr().cast::<i32>().add(r0 * kp), tr as i64, nr as i64, nr as i64, kp as i64) }, "topk")?;
            }
        }
        let host: Vec<i32> = (0..t).map(|r| if (p0 + r + 1) / kpool > kp { kp as i32 } else { -1 }).collect();
        cb.write_async(0, &host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        tap(&format!("indexer_sel-{l}"), &sb)?;
        a.rewind(mk);
        Ok(Some(Sel { sel: sb, cnt: cb, host, kp }))
    }

    /// Prompt passes with a selection (Ling-3.3): each row's cells (its pools' and its incomplete pool's, or every
    /// earlier cell while it sees fewer pools than it keeps - at most 4 kp + 3 either way) gathered from the cache a
    /// block of rows at a time, then per row scores [heads, cells] = q . cells^T over the latent and rotated part, a
    /// masked softmax and u [heads, latent] = P . cells (GLM-5.3's prompt path, on this model's rows of latent + rope)
    #[allow(clippy::too_many_arguments)]
    fn attend_cells(&self, cd: &Card, sl: &Sel, cache: &DevBuf, qh: &DevBuf, u: &DevBuf, t: usize, p0: usize, scale: f32) -> Result<()> {
        let g = &self.g;
        let (nh, lat, cr) = (g.n_head as usize, g.kv_lora as usize, g.mla_row() as usize);
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let nc = (4 * sl.kp + 3).next_multiple_of(64);
        let idx = a.bytes(t * nc * 4)?;
        let cnt = a.bytes(t * 4)?;
        // SAFETY: sel [t][kp] and its counts; idx t rows of nc (padding: cell 0, masked), cnt t counts.
        ffi::check(unsafe { (self.k.mla_cells)(raw, sl.sel.ptr().cast::<i32>().cast_const(), sl.cnt.ptr().cast::<i32>().cast_const(), t as i64, sl.kp as i64, p0 as i64, idx.ptr().cast::<i32>(),
                                               cnt.ptr().cast::<i32>(), nc as i64) }, "mla_cells")?;
        const RB: usize = 32;
        let rb = RB.min(t);
        let gh = a.bytes(rb * nc * cr * 2)?;
        let sb = a.f32(rb * nh * nc)?;
        let ph = a.bytes(rb * nh * nc * 2)?;
        for r0 in (0..t).step_by(rb) {
            let tr = rb.min(t - r0);
            // SAFETY: the rows' tr * nc cells (positions inside the cache) into gh; qh t rows of nh x cr halves; sb / ph tr x nh x nc; u t rows of nh x lat.
            unsafe {
                ffi::check((self.k.gather_h)(raw, cache.ptr().cast::<u16>().cast_const(), idx.ptr().cast::<i32>().cast_const().add(r0 * nc), gh.ptr().cast::<u16>(), (tr * nc) as i64, cr as i64),
                           "gather_h")?;
                ffi::check((self.k.gemm_batch_h)(raw, tr as i64, 1, nh as i64, nc as i64, cr as i64, qh.ptr().cast::<u16>().cast_const().add(r0 * nh * cr), cr as i64, (nh * cr) as i64,
                                                 gh.ptr().cast::<u16>().cast_const(), cr as i64, (nc * cr) as i64, sb.fp(), nc as i64, (nh * nc) as i64, 0), "gemm scores (cells)")?;
                ffi::check((self.k.softmax_masked)(raw, sb.fp(), tr as i64, nh as i64, nc as i64, cnt.ptr().cast::<i32>().cast_const().add(r0), scale), "softmax_masked")?;
                ffi::check((self.k.to_f16)(raw, sb.fp(), ph.ptr().cast::<u16>(), (tr * nh * nc) as i64), "to_f16 p")?;
                ffi::check((self.k.gemm_batch_h)(raw, tr as i64, 0, nh as i64, lat as i64, nc as i64, ph.ptr().cast::<u16>().cast_const(), nc as i64, (nh * nc) as i64,
                                                 gh.ptr().cast::<u16>().cast_const(), cr as i64, (nc * cr) as i64, u.fp().add(r0 * nh * lat), lat as i64, (nh * lat) as i64, 0), "gemm u (cells)")?;
            }
        }
        Ok(())
    }

    // ---- the feed-forward

    fn dense(&self, cd: &Card, d: &Dense, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let a = cd.ar();
        let f = d.gate.rows;
        let gt = a.f32(t * f)?;
        let up = a.f32(t * f)?;
        self.products(cd, x, t, &[(&d.gate, &gt), (&d.up, &up)])?;
        self.swiglu(cd, &gt, &up, t * f, d.lim)?;
        let out = a.f32(t * d.down.rows)?;
        self.matmul(cd, &d.down, &gt, t, &out)?;
        Ok(out)
    }

    /// One expert's three products for the `list` of (token, weight, rank), placed into the rank planes `ys` (queued on the card; no wait)
    #[allow(clippy::too_many_arguments)]
    fn expert_compute(&self, cd: &Card, m: &Moe, base: *const u8, x: &DevBuf, xq: Option<&DevBuf>, ys: &DevBuf, plane: usize, list: &[(i32, f32, i32)]) -> Result<()> {
        let c = self.g.n_embd as usize;
        let fe = m.gate.rows;
        let (off_up, off_down, _) = m.layout();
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
        let mmvq = n <= 8 && [&m.gate, &m.up, &m.down].iter().all(|w| self.mmvq_ok(w.ty, w.cols));
        if mmvq {
            // decode width: the products straight from the stored blocks against Q8_1 activations (one token: the layer's own quantized row)
            let own;
            let xq = match xq.filter(|_| n == 1 && list[0].0 == 0) {
                Some(q) => q,
                None => {
                    let xe = a.f32(n * c)?;
                    // SAFETY: x holds t rows of c floats, the indices are tokens < t; xe holds n * c floats.
                    ffi::check(unsafe { (self.k.gather)(raw, x.fp(), ib.ptr().cast::<i32>().cast_const(), xe.fp(), n as i64, c as i64) }, "gather")?;
                    own = self.quantize(cd, &xe, n, c)?;
                    &own
                }
            };
            self.mmvq_at(cd, m.gate.ty, base, xq, c, fe, n, &gt)?;
            // SAFETY: base + off_up is inside the slot (total bytes).
            self.mmvq_at(cd, m.up.ty, unsafe { base.add(off_up) }, xq, c, fe, n, &up)?;
            self.swiglu(cd, &gt, &up, n * fe, m.lim)?;
            let hq = self.quantize(cd, &gt, n, fe)?;
            // SAFETY: base + off_down is inside the slot.
            self.mmvq_at(cd, m.down.ty, unsafe { base.add(off_down) }, &hq, fe, c, n, &eo)?;
        } else {
            let xe = a.bytes(n * c * 2)?;
            // SAFETY: x holds t rows of c floats and the indices are tokens < t; xe holds n * c halves.
            ffi::check(unsafe { (self.k.gather_f16)(raw, x.fp(), ib.ptr().cast::<i32>().cast_const(), xe.ptr().cast::<u16>(), n as i64, c as i64) }, "gather_f16")?;
            self.half_product(cd, &m.gate, base, &xe, n, &gt)?;
            // SAFETY: inside the slot.
            self.half_product(cd, &m.up, unsafe { base.add(off_up) }, &xe, n, &up)?;
            self.swiglu(cd, &gt, &up, n * fe, m.lim)?;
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
        // decode widths: the next layer's routing guessed beside this one's (its norm and router on this layer's residual, when the
        // next layer is on this card), the two read back at once - one token as before, and since the drafts' verify passes
        // (engine/dspark.rs) every row of a pass up to the decode width when a drafter or copy drafts are on (off: one token, the
        // code the cards without drafts ran before): their rows' file experts are read ahead too
        let guess: Option<&Moe> = match self.layers.get(l + 1) {
            Some(Layer { ffn: Ffn::Moe(nm), .. }) if (t == 1 || (t < 8 && (self.ds.is_some() || self.echo_rows >= 2))) && ahead() > 0 && self.owner.get(l + 1) == Some(&self.owner[l]) => Some(&**nm),
            _ => None,
        };
        let logits = a.f32(t * ne + if guess.is_some() { t * ne } else { 0 })?;
        let own = logits.view(0, t * ne * 4)?;
        self.matmul(cd, &m.router, x, t, &own)?;
        if let Some(nm) = guess {
            let gx = a.f32(t * c)?;
            self.rms(cd, res, &self.layers[l + 1].ffn_norm, &gx, t, c)?;
            self.matmul(cd, &nm.router, &gx, t, &logits.view(t * ne * 4, t * ne * 4)?)?;
        }
        tap(&format!("ffn_moe_logits-{l}"), &own)?;
        let tw0 = Instant::now();
        let lg_all = logits.to_f32()?;
        let lg = &lg_all[..t * ne];
        if t == 1 {
            self.counts.rb_ns.fetch_add(tw0.elapsed().as_nanos() as u64, Relaxed);
        }
        let (groups, gu) = if groups_on() { (g.n_group as usize, g.n_group_used as usize) } else { (1, 1) };
        let mut per: Vec<Vec<(i32, f32, i32)>> = vec![Vec::new(); ne];
        for tok in 0..t {
            for (r, (i, w)) in route(&lg[tok * ne..(tok + 1) * ne], &m.bias, used, groups, gu, g.expert_norm, g.expert_scale, g.norm_eps).into_iter().enumerate() {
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
        self.counts.file.fetch_add(miss.len() as u64, Relaxed);
        // experts of this layer read ahead during the one before: their reads are taken over; the rest go in waves
        let mut pre: Vec<(usize, usize, Reads)> = Vec::new();
        if ahead() > 0 {
            let mut pfs = cd.pfs.lock().unwrap();
            if t == 1 {
                self.counts.ahead_wanted.fetch_add(miss.len() as u64, Relaxed);
            }
            miss.retain(|&ex| match pfs.map.remove(&(l, ex)) {
                Some((si, hs)) => {
                    pre.push((ex, si, hs));
                    false
                }
                None => true,
            });
            if t == 1 {
                self.counts.ahead_used.fetch_add(pre.len() as u64, Relaxed);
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
        // one token: the activation quantized once for the shared expert and every pick
        let silo_on = fused() && self.k.silo.as_ref().is_some_and(|f| {
            // SAFETY: plain queries.
            unsafe { (f.gu_supported)(m.gate.ty.code() as i32, m.up.ty.code() as i32, c as i64) != 0 && (f.supported)(m.down.ty.code() as i32, m.down.cols as i64) != 0 }
        });
        let xq = if t == 1 && !silo_on && self.mmvq_ok(m.gate.ty, c) { Some(self.quantize(cd, x, 1, c)?) } else { None };
        let slot = cd.slot;
        let total = m.layout().2;
        let ring = cd.stage.device_view(0, cd.stage.len)?;
        let waves: Vec<&[usize]> = miss.chunks(WAVE).collect();
        let issue = |k: usize| -> Reads {
            let mut hs = Reads::new();
            for (j, &ex) in waves[k].iter().enumerate() {
                // SAFETY: the ring holds 2 * WAVE slots of `slot` >= an expert's bytes.
                let dst = unsafe { ring.ptr().cast::<u8>().add(((k % 2) * WAVE + j) * slot) };
                hs.extend(spawn_reads(&self.reader, m.src(ex), dst));
            }
            hs
        };
        let tr = Instant::now();
        let mut wait = 0.0;
        let mut inflight: Option<Reads> = (!waves.is_empty()).then(|| issue(0));
        // the next layer's guessed experts that are in the file: their reads start now, behind this layer's first wave
        if let Some(nm) = guess {
            // each row's best K guesses, by rank across the rows (every row's first, then every row's second, ...): one row's in
            // their order as before
            let rows: Vec<Vec<(usize, f32)>> =
                (0..t).map(|r| route(&lg_all[(t + r) * ne..(t + r + 1) * ne], &nm.bias, ahead(), groups, gu, g.expert_norm, g.expert_scale, g.norm_eps)).collect();
            let picks: Vec<usize> = (0..ahead()).flat_map(|k| rows.iter().filter_map(move |p| p.get(k).map(|x| x.0))).collect();
            let ncache = cd.cache[li + 1].lock().unwrap();
            let mut pfs = cd.pfs.lock().unwrap();
            for ex in picks {
                if ncache.of[ex].is_some() || pfs.map.contains_key(&(l + 1, ex)) {
                    continue;
                }
                let Some(si) = pfs.free.pop() else { break };
                // SAFETY: slot si of the read-ahead region, past the ring's 2 * WAVE slots (the stage was sized for PF_SLOTS more).
                let dst = unsafe { ring.ptr().cast::<u8>().add((2 * WAVE + si) * slot) };
                pfs.map.insert((l + 1, ex), (si, spawn_reads(&self.reader, nm.src(ex), dst)));
                self.counts.ahead.fetch_add(1, Relaxed);
            }
        }
        // the shared expert and the experts already in VRAM run while the file is read and the pinned ones are copied
        let sh = self.dense(cd, &m.shared, x, t)?;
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
        let run = |base: *const u8, ex: usize| -> Result<()> { self.expert_compute(cd, m, base, x, xq.as_ref(), &ys, plane, &per[ex]) };
        // the silo's fused products (decode): every (expert, row) entry of the VRAM experts in one launch pair, then each copied
        // expert's as it lands; their addresses, weights, ranks and rows in one upload
        let fe = m.gate.rows;
        let (off_up, off_down, _) = m.layout();
        let fz = match &self.k.silo {
            Some(f) if t < 8 && silo_on => {
                let mut ptrs: Vec<u64> = Vec::new();
                let mut info: Vec<(i32, f32, i32)> = Vec::new();
                for (ex, b) in &vram_hot {
                    for it in &per[*ex] {
                        ptrs.push(b.ptr() as u64);
                        info.push(*it);
                    }
                }
                let nvh = ptrs.len();
                let mut jstart: Vec<(usize, usize)> = Vec::with_capacity(njobs);
                for (i, jb) in jobs.iter().enumerate() {
                    let ex = match jb {
                        Job::Pinned(ex, _) | Job::Ahead(ex, ..) | Job::Wave(ex, ..) => *ex,
                    };
                    let base = match &land[i] {
                        Some((_, b, _)) => b.ptr() as u64,
                        None => cd.xfer.view((i % NX) * slot, total)?.ptr() as u64,
                    };
                    jstart.push((ptrs.len(), per[ex].len()));
                    for it in &per[ex] {
                        ptrs.push(base);
                        info.push(*it);
                    }
                }
                let nall = ptrs.len();
                let h = a.f32(nall.max(1) * fe)?;
                let meta = a.bytes(nall.max(1) * 20)?;
                let mut mb: Vec<u8> = Vec::with_capacity(nall * 20);
                mb.extend(ptrs.iter().flat_map(|p| p.to_le_bytes()));
                mb.extend(info.iter().flat_map(|i| i.1.to_le_bytes()));
                mb.extend(info.iter().flat_map(|i| i.2.to_le_bytes()));
                mb.extend(info.iter().flat_map(|i| i.0.to_le_bytes()));
                meta.write_async(0, &mb)?;
                Some((f, h, meta, nall, nvh, jstart))
            }
            _ => None,
        };
        let run_group = |start: usize, n: usize| -> Result<()> {
            let Some((f, h, meta, nall, _, _)) = &fz else { return Ok(()) };
            if n == 0 {
                return Ok(());
            }
            let p = meta.ptr().cast::<u8>().cast_const();
            // SAFETY: the upload holds nall addresses, weights, ranks and rows (entries start..start + n among them); h holds nall * fe floats;
            // ys used * plane floats; every row below t, every rank below used.
            unsafe {
                let bases = p.add(start * 8).cast::<u64>();
                let w = p.add(nall * 8 + start * 4).cast::<f32>();
                let rk = p.add(nall * 12 + start * 4).cast::<i32>();
                let tok = p.add(nall * 16 + start * 4).cast::<i32>();
                ffi::check((f.gu)(raw, m.gate.ty.code() as i32, m.up.ty.code() as i32, bases, off_up as i64, x.fp().cast_const(), tok, h.fp().add(start * fe), n as i64, fe as i64, c as i64, m.lim),
                           "expert gu")?;
                ffi::check((f.down)(raw, m.down.ty.code() as i32, bases, off_down as i64, h.fp().add(start * fe).cast_const(), w, rk, tok, ys.fp(), plane as i64, n as i64, c as i64, fe as i64),
                           "expert down")?;
            }
            Ok(())
        };
        let mut tickets: Vec<i64> = Vec::with_capacity(njobs);
        let mut copy_t: Vec<i64> = Vec::with_capacity(njobs);
        let mut joined = 0usize;
        let lane = copy_lane();
        let issue_copy = |jobs: &mut Vec<Job>, j: usize, tickets: &[i64], copy_t: &mut Vec<i64>, joined: &mut usize, inflight: &mut Option<Reads>, wait: &mut f64| -> Result<()> {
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
            let src: DevBuf = match &mut jobs[j] {
                Job::Pinned(_, b) => b.view(0, total)?,
                Job::Ahead(_, si, hs) => {
                    if let Some(hs) = hs.take() {
                        let tw = Instant::now();
                        let done = hs.iter().all(|h| h.is_finished());
                        join_all(hs)?;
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
                        join_all(inflight.take().unwrap())?;
                        if t < 8 {
                            let n = waves[*joined].len().max(1) as u64;
                            let per_ex = tw.elapsed().as_secs_f64() / n as f64;
                            self.counts.read_wait[if per_ex < 0.001 { 0 } else if per_ex < 0.002 { 1 } else { 2 }].fetch_add(n, Relaxed);
                        }
                        *wait += tw.elapsed().as_secs_f64();
                        *joined += 1;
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
        match &fz {
            Some(z) => run_group(0, z.4)?,
            None => {
                for (ex, b) in &vram_hot {
                    run(b.ptr().cast::<u8>().cast_const(), *ex)?;
                }
            }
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
            match (&fz, &land[i]) {
                (Some(z), _) => run_group(z.5[i].0, z.5[i].1)?,
                (None, Some((_, b, _))) => run(b.ptr().cast::<u8>().cast_const(), ex)?,
                (None, None) => run(cd.xfer.view((i % NX) * slot, total)?.ptr().cast::<u8>().cast_const(), ex)?,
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
            join_all(hs)?;
        }
        if ahead() > 0 {
            // this layer's read-ahead slots come back (their copies run before the next read-back on this card's queue); guesses no layer
            // used go back once their reads are done (none is waited for)
            let mut pfs = cd.pfs.lock().unwrap();
            pfs.free.extend(used_slots);
            let stale: Vec<(usize, usize)> = pfs.map.iter().filter(|(k, v)| k.0 <= l && v.1.iter().all(|h| h.is_finished())).map(|(k, _)| *k).collect();
            for k in stale {
                if let Some((si, hs)) = pfs.map.remove(&k) {
                    let _ = join_all(hs);
                    pfs.free.push(si);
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
        if self.pf {
            let w = self.cur_wide.load(Relaxed) as usize;
            let mut lay = self.lay.lock().unwrap();
            lay[w][l][3] += wait;
            lay[w][l][4] += tr.elapsed().as_secs_f64() - wait;
        }
        tap(&format!("ffn_shexp-{l}"), &sh)?;
        // SAFETY: ys holds `used` planes of `plane` floats; sh, res and out `plane` floats.
        ffi::check(unsafe { (self.k.moe_sum)(raw, ys.fp().cast_const(), used as i64, sh.fp().cast_const(), res.fp().cast_const(), out.fp(), plane as i64) }, "moe_sum")?;
        Ok(())
    }

    /// The scratch and places a pass of `t` rows wants: prompt passes the big arena (the extra places dropped and their
    /// slab freed first), decode the small one and, with the big one freed, its VRAM as empty expert places in every
    /// layer of the card. NS_L3_EXTRA=0: the big arena stays.
    fn use_arena(&self, t: usize) -> Result<()> {
        let keep_big = std::env::var("NS_L3_EXTRA").is_ok_and(|v| v == "0");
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
                            // a pinned place whose expert moved into the extra places is empty now; its expert is in the file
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
        self.pass_locked(s, tokens, n_out, tap)
    }

    /// `pass` with the work lock held by the caller (a drafting step holds it from its verify pass to its rollback)
    fn pass_locked(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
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
        // a picture's cells: the tower first, in the first card's prompt arena (a pass of a few rows takes it too), and
        // the picture's span in the session
        let pictures = self.has_pictures(tokens);
        self.use_arena(if pictures { t.max(8) } else { t })?;
        let p0 = s.pos;
        if pictures {
            self.image_rows_for(tokens)?;
            self.add_spans(s, p0, tokens)?;
        }
        let pass_t0 = Instant::now();
        let x = self.embed(&self.cards[0], tokens)?;
        tap("inp_embd", &x)?;
        let (x, grave) = self.run_layers(s, x, t, p0, 0..self.layers.len(), &mut *tap)?;
        let all = self.head_rows(&x, t, n_out, &mut *tap)?;
        self.ds_inject(s, t, p0)?;
        drop(grave);
        if self.pf && t == 1 {
            let mut p = self.pf_tokens.lock().unwrap();
            p.0 += 1;
            p.1 += pass_t0.elapsed().as_secs_f64();
        }
        s.pos += t;
        s.last_rows = t;
        s.snapped = if (2..=self.snap.rows).contains(&t) { t } else { 0 };
        if s.snapped > 0 && !self.snap.shared.is_empty() {
            s.snap_gen = self.snap.gen.fetch_add(1, Relaxed) + 1;
        }
        let v = self.head.rows;
        Ok((0..n_out).map(|i| all[i * v..(i + 1) * v].to_vec()).collect())
    }

    /// The head for the last `n_out` rows of the hidden state `x` (on the last card)
    fn head_rows(&self, x: &DevBuf, t: usize, n_out: usize, tap: Tap) -> Result<Vec<f32>> {
        let c = self.g.n_embd as usize;
        let cd = self.cards.last().unwrap();
        let xr = x.view((t - n_out) * c * 4, n_out * c * 4)?;
        let xn = DevBuf::f32(&cd.gpu, n_out * c)?;
        self.rms(cd, &xr, &self.out_norm, &xn, n_out, c)?;
        tap("result_norm", &xn)?;
        let logits = DevBuf::f32(&cd.gpu, n_out * self.head.rows)?;
        self.matmul(cd, &self.head, &xn, n_out, &logits)?;
        tap("result_output", &logits)?;
        logits.to_f32()
    }

    /// The layers of `range` on the hidden state `x`; the states the queue may still read come back with the result (freed after the pass)
    fn run_layers(&self, s: &Session, mut x: DevBuf, t: usize, p0: usize, range: std::ops::Range<usize>, tap: Tap) -> Result<(DevBuf, Vec<DevBuf>)> {
        let c = self.g.n_embd as usize;
        let mut grave: Vec<DevBuf> = Vec::new();
        let mut cur = self.owner[range.start];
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
            }
            // the drafter's taps: the layer's input
            self.ds_tap(l, &x, t)?;
            let m0 = cd.ar().mark();
            let xn = cd.ar().f32(t * c)?;
            self.rms(cd, &x, &ly.attn_norm, &xn, t, c)?;
            tap(&format!("attn_norm-{l}"), &xn)?;
            let att = match &ly.attn {
                Attn::Kda(w) => self.kda(cd, l, w, &s.st[l], &xn, t, &mut *tap)?,
                Attn::Mla(w) => self.mla(cd, l, w, &s.st[l], &xn, t, p0, &s.spans, &mut *tap)?,
            };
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
            }
            // the queue may still read the old hidden state (one-token passes run on without a sync): freed after the pass
            let old = std::mem::replace(&mut x, nx);
            if t < 8 {
                grave.push(old);
            }
            cd.ar().rewind(m0);
            // NS_L3_FORCE=DIR (debug): the layer's output replaced by the reference dump's, so the next layer is compared
            // on the reference's own input (exactness per layer, not the noise of 72 layers added up); wide passes only
            if let Some(dir) = std::env::var_os("NS_L3_FORCE").filter(|_| t > 1) {
                let path = std::path::Path::new(&dir).join(format!("l_out-{l}.f32"));
                if let Ok(raw) = std::fs::read(&path) {
                    if raw.len() == t * c * 4 {
                        x.write(0, &raw)?;
                    }
                }
            }
        }
        if range.end == self.layers.len() {
            // the drafter's last tap: the trunk's output (before its norm)
            self.ds_tap(range.end, &x, t)?;
        }
        Ok((x, grave))
    }

    /// A long prompt with the two cards working at once: the first card's layers on a chunk while the second card has the chunk before (the host
    /// carries the hidden states between them; each card's chunks stay in order). NS_L3_PIPE=0: chunk after chunk. The stage's taps are not called.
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
        if self.has_pictures(tokens) {
            self.image_rows_for(tokens)?;
            self.add_spans(s, start, tokens)?;
        }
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
                    self.ds_inject(sess, t, p0)?;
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
        s.snapped = 0;
        // (a read stopped early: the pictures' spans past it go)
        s.spans.retain(|sp| sp.start < s.pos);
        Ok((done, logits))
    }

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let g = &self.g;
        let (h, d, kw) = (g.n_head as usize, g.kda_dim as usize, g.conv as usize);
        let own = if self.snap.shared.is_empty() { SNAP_ROWS - 1 } else { 0 };
        for cd in &self.cards {
            let (fixed, per) = state_bytes(g, cd.layers.clone(), own);
            let need = (fixed + max_ctx * per) as u64;
            let (total, free) = cd.gpu.memory()?;
            let free = free.unwrap_or(total);
            if need + (1536 << 20) > free {
                return Err(e(format!("{}: a session of {max_ctx} tokens needs {:.2} GiB; {:.2} GiB are free (1.5 GiB kept spare)", cd.gpu.name, need as f64 / GIB as f64,
                                     free as f64 / GIB as f64)));
            }
        }
        let mut st = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            let gpu = &self.cards[self.owner[l]].gpu;
            if g.is_mla(l as u64) {
                // zeros: a prompt pass's scores read rows past the context (masked, but 0 x NaN would not be)
                let c = DevBuf::new(gpu, max_ctx * g.mla_row() as usize * 2)?;
                c.fill(0)?;
                let idx = match &g.idx {
                    Some(ix) => {
                        let d = ix.dim as usize;
                        let ring = DevBuf::f32(gpu, IDX_RING * 2 * d)?;
                        ring.fill(0)?;
                        let pooled = DevBuf::f32(gpu, (max_ctx / ix.kpool as usize + 1) * d)?;
                        pooled.fill(0)?;
                        Some(IdxSt { ring, pooled })
                    }
                    None => None,
                };
                st.push(LState::Mla { c, idx });
            } else {
                let sb = h * d * d * 4;
                let cb = (kw - 1) * h * d * 4;
                let z = |n: usize| -> Result<DevBuf> {
                    let b = DevBuf::new(gpu, n)?;
                    b.fill(0)?;
                    Ok(b)
                };
                let snap = if own > 0 {
                    Some((DevBuf::new(gpu, own * sb)?, [DevBuf::new(gpu, own * cb)?, DevBuf::new(gpu, own * cb)?, DevBuf::new(gpu, own * cb)?]))
                } else {
                    None
                };
                st.push(LState::Kda { s: z(sb)?, conv: [z(cb)?, z(cb)?, z(cb)?], snap });
            }
        }
        for cd in &self.cards {
            cd.gpu.sync()?;
        }
        let ds = self.ds_state()?;
        Ok(Session { pos: 0, max_ctx, st, last_rows: 0, snapped: 0, snap_gen: 0, ds, spans: Vec::new() })
    }

    pub fn reset_session(&self, s: &mut Session) -> Result<()> {
        for st in &s.st {
            if let LState::Kda { s, conv, .. } = st {
                s.fill(0)?;
                for c in conv {
                    c.fill(0)?;
                }
            }
        }
        for cd in &self.cards {
            cd.gpu.sync()?;
        }
        s.pos = 0;
        s.last_rows = 0;
        s.snapped = 0;
        s.spans.clear();
        Ok(())
    }

    pub fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        let row = self.g.mla_row() as usize * 2;
        for (d, s) in dst.st.iter().zip(&src.st) {
            match (d, s) {
                (LState::Kda { s: ds, conv: dc, .. }, LState::Kda { s: ss, conv: sc, .. }) => {
                    ds.copy_within(0, ss, 0, ss.len)?;
                    for (a, b) in dc.iter().zip(sc) {
                        a.copy_within(0, b, 0, b.len)?;
                    }
                }
                (LState::Mla { c: dc, idx: di }, LState::Mla { c: sc, idx: si }) => {
                    if src.pos > 0 {
                        dc.copy_within(0, sc, 0, src.pos * row)?;
                    }
                    if let (Some(di), Some(si), Some(ix)) = (di, si, &self.g.idx) {
                        di.ring.copy_within(0, &si.ring, 0, si.ring.len)?;
                        let n = src.pos / ix.kpool as usize * ix.dim as usize * 4;
                        if n > 0 {
                            di.pooled.copy_within(0, &si.pooled, 0, n)?;
                        }
                    }
                }
                _ => return Err(e("sessions of different layouts")),
            }
        }
        self.ds_copy(dst, src)?;
        for cd in &self.cards {
            cd.gpu.sync()?;
        }
        dst.pos = src.pos;
        dst.last_rows = 0;
        dst.snapped = 0;
        dst.spans = src.spans.clone();
        Ok(())
    }

    pub fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        if self.cards.len() == 2 && tokens.len() > self.chunk && std::env::var("NS_L3_PIPE").map_or(true, |v| v != "0") {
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

    /// Keeps the first `keep` rows of the last pass: the MLA caches by position (the drafter's rings too), the KDA states
    /// from the snapshot after row keep - 1 (a pass of 2..=snap.rows rows keeps them; the engine's snapshots only for the
    /// last pass that wrote them)
    pub fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        if keep > s.last_rows {
            return Err(e("rollback past the last pass"));
        }
        if keep < s.last_rows {
            if keep == 0 || s.snapped != s.last_rows {
                return Err(e(format!("ling3 keeps the states after each row of passes of 2..={} rows only (a rollback to {keep} of {})", self.snap.rows, s.last_rows)));
            }
            if !self.snap.shared.is_empty() && s.snap_gen != self.snap.gen.load(Relaxed) {
                return Err(e("ling3: another pass took the verify snapshots since this session's (a rollback right after its pass only)"));
            }
            let r = keep - 1;
            for (l, st) in s.st.iter().enumerate() {
                if let LState::Kda { s: ss, conv, snap } = st {
                    let (snap_s, snap_c) = match (snap, self.snap.shared.get(l)) {
                        (Some((a, b)), _) => (a, b),
                        (None, Some(Some(sh))) => (&sh.s, &sh.c),
                        _ => return Err(e("a KDA layer without its snapshots")),
                    };
                    ss.copy_within(0, snap_s, r * ss.len, ss.len)?;
                    for (c, sc) in conv.iter().zip(snap_c) {
                        c.copy_within(0, sc, r * c.len, c.len)?;
                    }
                }
            }
            for cd in &self.cards {
                cd.gpu.sync()?;
            }
        }
        s.pos = s.pos - s.last_rows + keep;
        s.last_rows = keep;
        s.snapped = 0;
        s.spans.retain(|sp| sp.start < s.pos);
        Ok(())
    }

    pub fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(s, &[*t], 1, &mut *tap)?.pop().unwrap_or_default());
        }
        Ok(out)
    }

    /// The next committed token: drawn from the prompt's logits, or after feeding the one committed before (a decoder that
    /// drafts: dspark's step, [token, drafts] in one pass)
    pub fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        if d.ds.on && self.drafts_on() {
            return self.ds_step(s, d, smp, tap);
        }
        let y = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => smp.sample(&l),
            (None, Some(x)) => {
                let rows = self.pass(s, &[x], 1, tap)?;
                smp.sample(&rows[0])
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        d.next = Some(y);
        self.ds_shadow(s, y)?;
        Ok(vec![y])
    }

    /// A decoder that drafts when asked and the drafter (or copy drafts) are on
    pub fn decoder(&self, mut d: Decoder, draft: bool) -> Decoder {
        d.ds.on = draft && self.drafts_on();
        d.ds.echo_on = d.ds.on && self.echo_rows >= 2;
        d
    }

    /// Rows a verify pass takes at most (1 + the drafts; 2 without the drafter)
    pub fn max_verify(&self) -> usize {
        self.snap.rows
    }

    /// The host bytes `save` takes for `s` as it stands (the prompt cache makes room for them before the checkpoint)
    pub fn checkpoint_bytes(&self, s: &Session) -> usize {
        let row = self.g.mla_row() as usize * 2;
        let mut n = vision::spans_to_bytes(&s.spans).len() + self.ds_bytes(s);
        for st in &s.st {
            n += match st {
                LState::Kda { s: ss, conv, .. } => ss.len + conv.iter().map(|c| c.len).sum::<usize>(),
                LState::Mla { idx, .. } => {
                    s.pos * row + match (idx, &self.g.idx) {
                        (Some(is), Some(ix)) => is.ring.len + s.pos / ix.kpool as usize * ix.dim as usize * 4,
                        _ => 0,
                    }
                }
            };
        }
        n
    }

    pub fn save(&self, s: &Session) -> Result<Checkpoint> {
        let row = self.g.mla_row() as usize * 2;
        let mut parts = Vec::new();
        let mut bytes = 0;
        for st in &s.st {
            match st {
                LState::Kda { s: ss, conv, .. } => {
                    for b in std::iter::once(ss).chain(conv.iter()) {
                        let mut h = vec![0u8; b.len];
                        b.read(0, &mut h)?;
                        bytes += h.len();
                        parts.push(h);
                    }
                }
                LState::Mla { c, idx } => {
                    let mut h = vec![0u8; s.pos * row];
                    if !h.is_empty() {
                        c.read(0, &mut h)?;
                    }
                    bytes += h.len();
                    parts.push(h);
                    // Ling-3.3: the indexer's ring and the pools' keys up to the position
                    if let (Some(is), Some(ix)) = (idx, &self.g.idx) {
                        let mut r = vec![0u8; is.ring.len];
                        is.ring.read(0, &mut r)?;
                        let mut k = vec![0u8; s.pos / ix.kpool as usize * ix.dim as usize * 4];
                        if !k.is_empty() {
                            is.pooled.read(0, &mut k)?;
                        }
                        bytes += r.len() + k.len();
                        parts.push(r);
                        parts.push(k);
                    }
                }
            }
        }
        for p in self.ds_save(s)? {
            bytes += p.len();
            parts.push(p);
        }
        // the pictures' spans after the layers' and the drafter's parts (a text-only checkpoint has none: the form it had)
        if !s.spans.is_empty() {
            let b = vision::spans_to_bytes(&s.spans);
            bytes += b.len();
            parts.push(b);
        }
        Ok(Checkpoint { pos: s.pos, bytes, parts })
    }

    pub fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        let want: usize = s.st.iter().map(|st| match st {
            LState::Kda { .. } => 4,
            LState::Mla { idx: Some(_), .. } => 3,
            LState::Mla { idx: None, .. } => 1,
        }).sum::<usize>() + self.ds_parts();
        // (one part more: the pictures' spans)
        let spans = ck.parts.len() == want + 1 && self.pics.is_some();
        if ck.parts.len() != want && !spans {
            return Err(e("a checkpoint of another layout"));
        }
        let mut it = ck.parts.iter();
        for st in &s.st {
            match st {
                LState::Kda { s: ss, conv, .. } => {
                    for b in std::iter::once(ss).chain(conv.iter()) {
                        let p = it.next().unwrap();
                        if p.len() != b.len {
                            return Err(e("a checkpoint of another layout"));
                        }
                        b.write(0, p)?;
                    }
                }
                LState::Mla { c, idx } => {
                    let p = it.next().unwrap();
                    if !p.is_empty() {
                        c.write(0, p)?;
                    }
                    if let Some(is) = idx {
                        let (r, k) = (it.next().unwrap(), it.next().unwrap());
                        if r.len() != is.ring.len || k.len() > is.pooled.len {
                            return Err(e("a checkpoint of another layout"));
                        }
                        is.ring.write(0, r)?;
                        if !k.is_empty() {
                            is.pooled.write(0, k)?;
                        }
                    }
                }
            }
        }
        self.ds_restore(s, &ck.parts[want - self.ds_parts()..want])?;
        s.pos = ck.pos;
        s.last_rows = 0;
        s.snapped = 0;
        s.spans = if spans { vision::spans_from_bytes(&ck.parts[want]) } else { Vec::new() };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{halves_row, route};

    /// Ling-3.3's rotated halves reordered into adjacent pairs: rows i and i + rd / 2 of a group's rotated part side by
    /// side, every other row where it was, a permutation of each group
    #[test]
    fn halves_become_adjacent_pairs() {
        // q_b: heads of 192 rows (nope 128, rope 64)
        let src: Vec<usize> = (0..2 * 192).map(|r| halves_row(r, 192, 128, 64)).collect();
        assert_eq!(&src[..128], &(0..128).collect::<Vec<_>>()[..]);
        assert_eq!(&src[128..134], &[128, 160, 129, 161, 130, 162]);
        assert_eq!(&src[190..192], &[159, 191]);
        assert_eq!(&src[192 + 128..192 + 130], &[192 + 128, 192 + 160]);
        let mut sorted = src.clone();
        sorted.sort();
        assert_eq!(sorted, (0..2 * 192).collect::<Vec<_>>());
        // kv_a: one group of 576 [latent 512 | rope 64]
        assert_eq!((halves_row(511, 576, 512, 64), halves_row(512, 576, 512, 64), halves_row(513, 576, 512, 64), halves_row(575, 576, 512, 64)), (511, 512, 544, 575));
    }

    /// The reordering is exact for attention: adjacent-pair rotation (NORM) of the reordered q and k gives the scores of
    /// the halves' rotation (NEOX, llama.cpp's M-RoPE for text) of the file's
    #[test]
    fn pairs_rotated_score_as_halves_rotated() {
        let rd = 64;
        let theta = |p: f32, i: usize| p * 2e7f32.powf(-2.0 * i as f32 / rd as f32);
        let neox = |x: &[f32], p: f32| -> Vec<f32> {
            let mut y = x.to_vec();
            for i in 0..rd / 2 {
                let (c, s) = (theta(p, i).cos(), theta(p, i).sin());
                y[i] = x[i] * c - x[i + rd / 2] * s;
                y[i + rd / 2] = x[i] * s + x[i + rd / 2] * c;
            }
            y
        };
        let norm = |x: &[f32], p: f32| -> Vec<f32> {
            let mut y = x.to_vec();
            for i in 0..rd / 2 {
                let (c, s) = (theta(p, i).cos(), theta(p, i).sin());
                y[2 * i] = x[2 * i] * c - x[2 * i + 1] * s;
                y[2 * i + 1] = x[2 * i] * s + x[2 * i + 1] * c;
            }
            y
        };
        let perm = |x: &[f32]| -> Vec<f32> { (0..rd).map(|r| x[halves_row(r, rd, 0, rd)]).collect() };
        let q: Vec<f32> = (0..rd).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.1).collect();
        let k: Vec<f32> = (0..rd).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.2).collect();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        for (pq, pk) in [(3.0, 1.0), (517.0, 12.0), (2051.0, 2051.0)] {
            let want = dot(&neox(&q, pq), &neox(&k, pk));
            let got = dot(&norm(&perm(&q), pq), &norm(&perm(&k), pk));
            assert!((want - got).abs() < 1e-4 * want.abs().max(1.0), "{pq} {pk}: {want} {got}");
        }
    }

    /// The routing as llama.cpp's graph has it: the bias picks, the probabilities weigh, the groups by their best two
    #[test]
    fn routing_takes_the_best_groups_and_weighs_without_the_bias() {
        // 8 experts in 4 groups of 2, the best 2 groups, 2 picks
        let logits = [0.0f32, 0.1, 3.0, -3.0, 1.0, 1.0, -1.0, 2.5];
        let bias = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0];
        let p = |x: f32| 1.0 / (1.0 + (-x).exp());
        // group scores: g0 p(0)+p(.1), g1 p(3)+p(-3) = 1.0, g2 2 p(1) = 1.46, g3 p(-1)+.5+p(2.5) = 1.69: groups 3 and 2
        let r = route(&logits, &bias, 2, 4, 2, true, 2.5, 0.0);
        let picks: Vec<usize> = r.iter().map(|x| x.0).collect();
        assert_eq!(picks, vec![7, 6], "by the biased value: 7 (0.92), 6 (0.27 + 0.5)");
        let sum = p(2.5) + p(-1.0);
        assert!((r[0].1 - p(2.5) / sum * 2.5).abs() < 1e-6);
        assert!((r[1].1 - p(-1.0) / sum * 2.5).abs() < 1e-6);
        // without groups expert 2 (p(3) = 0.95) is the best
        let r = route(&logits, &bias, 2, 1, 1, true, 1.0, 0.0);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![2, 7]);
        // Ling-3.3's weights over the sum plus 1e-20; the 6.1e-5 floor only for 3.1 (logits of -13: probabilities of 2.3e-6)
        let low = [-13.0f32; 4];
        let r33 = route(&low, &[0.0; 4], 2, 1, 1, true, 1.0, 1e-20);
        let r31 = route(&low, &[0.0; 4], 2, 1, 1, true, 1.0, 0.0);
        assert!((r33[0].1 - 0.5).abs() < 1e-6, "{r33:?}");
        assert!(r31[0].1 < 0.1, "{r31:?}");
    }
}
