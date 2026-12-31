//! The Qwen4-35B-A3B engine: the forward pass (docs/ports/qwen4-35b-a3b.md), after llama.cpp's `src/models/qwen4exp.cpp`.
//!
//! The residual is four streams per token (hyper-connections: each block reads a gated mean of the normed streams and adds
//! its output to every stream scaled by its own 2 sigmoid(inject)); 30 layers are Gated DeltaNet (the recurrent state and a
//! 4-tap convolution a conversation), 10 are QSA (gated attention over the cells an indexer picks: the best 512 pools of 4
//! cells by pooled-key score, and the incomplete pool); every layer routes 8 of 256 experts and adds a gated shared one;
//! layer 1 has the engram block, rows of a 160M-row table read from the file's second shard.
//!
//! All weights are on the card in their stored types (the small BF16 matrices as float32). A QSA layer's K / V rows are
//! in VRAM when the conversation's cache fits beside the weights, else in pinned host memory the kernels read in place
//! (QSA reads ~2 K cells a token, ~2 MB a layer). The pooled keys (64 bytes a cell a layer) are always on the card.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use nextsycl_core::{Arena, DevBuf, Gpu, HostBuf, Result};
use nextsycl_gguf::{GType, Gguf, Tensor};
use nextsycl_llm::{GpuInfo, LoadOptions, Sampler, Tap};

use crate::echo;
use crate::ffi;
use crate::model::Geometry;
use crate::ple;
use crate::vision;

#[path = "dflash.rs"]
mod dflash;
#[path = "pack.rs"]
pub mod pack;
#[path = "vit.rs"]
mod vit;
use dflash::{DfState, Dflash, DF_ROWS};

const GIB: usize = 1 << 30;

fn e(s: impl Into<String>) -> nextsycl_core::Error {
    nextsycl_core::Error(s.into())
}
fn gib(n: usize) -> f64 {
    n as f64 / GIB as f64
}
fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}
fn env_str(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}
/// MemAvailable in bytes (a box without /proc/meminfo: plenty)
fn mem_available() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok()))
        .map_or(usize::MAX, |kb| kb * 1024)
}

// ---- the weights

/// A matrix of stored blocks (or float32) on the card: `rows` rows of `cols` values at `off` in `buf` (a slice of a fused tensor shares its buffer)
pub struct Mat {
    buf: Arc<DevBuf>,
    off: usize,
    ty: GType,
    rows: usize,
    cols: usize,
    /// a Basalt pack's rows (pack.rs): where in `buf` their float32 scale a row lies (None: the type's blocks have their own)
    sc: Option<usize>,
    /// (a pack's) in the NVFP4 silo's tiles of 16 rows, else as the file has them
    tiled: bool,
}

impl Mat {
    fn ptr(&self) -> *const u8 {
        // SAFETY: off is inside the buffer (set at load).
        unsafe { self.buf.ptr().cast::<u8>().add(self.off).cast_const() }
    }
}

/// A layer's routed experts of one kind: all 256 matrices of `rows` x `cols` in one buffer, `stride` bytes apart
pub struct Experts {
    buf: Arc<DevBuf>,
    /// where in an expert's `stride` bytes this matrix starts (a pack keeps an expert's three together; else 0)
    off: usize,
    ty: GType,
    cols: usize,
    stride: usize,
}

impl Experts {
    fn ptr(&self, e: usize) -> *const u8 {
        // SAFETY: e < n_expert (the router's ids); the buffer holds n_expert strides.
        unsafe { self.buf.ptr().cast::<u8>().add(e * self.stride + self.off).cast_const() }
    }
}

struct Hc {
    /// the down | inject rows (the final mixer: the down rows alone)
    down_inject: Mat,
    /// a pack's inject rows, apart from its down rows (pack.rs)
    inj: Option<Mat>,
    up: Mat,
    norm: DevBuf,
    inject: bool,
}

struct Gdn {
    qkv: Mat,
    z: Mat,
    beta: Mat,
    alpha: Mat,
    conv: DevBuf,
    a: DevBuf,
    dt: DevBuf,
    norm: DevBuf,
    out: Mat,
}

struct Qsa {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    qn: DevBuf,
    kn: DevBuf,
    /// the indexer's projections (float32: [512, 2048] and [128, 2048]) and norms
    iq: DevBuf,
    ik: DevBuf,
    iqn: DevBuf,
    ikn: DevBuf,
}

enum Mixer {
    Gdn(Box<Gdn>),
    Qsa(Box<Qsa>),
}

struct Moe {
    router: Mat,
    sh_gate_inp: DevBuf,
    gate: Experts,
    up: Experts,
    down: Experts,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    /// a pack's routed experts' float32 scale a matrix (pack.rs)
    pk: Option<pack::Tails>,
}

/// The engram block's weights (layer 1)
struct PleW {
    key: DevBuf,
    value: DevBuf,
    nk: DevBuf,
    nq: DevBuf,
    nc: DevBuf,
    conv: DevBuf,
}

struct Layer {
    hc_attn: Hc,
    hc_ffn: Hc,
    mix: Mixer,
    moe: Moe,
    ple: Option<PleW>,
}

fn load_raw(f: &Gguf, t: &Tensor) -> Result<Vec<u8>> {
    f.read(t).map_err(|x| e(x.0))
}

fn tensor<'a>(f: &'a Gguf, name: &str) -> Result<&'a Tensor> {
    f.tensor(name).ok_or_else(|| e(format!("{name}: missing")))
}

/// A matrix (all of the tensor, or `rows` of its rows from row `first`)
fn load_mat(f: &Gguf, gpu: &Arc<Gpu>, name: &str, bytes: &mut u64) -> Result<Mat> {
    let t = tensor(f, name)?;
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    let raw = load_raw(f, t)?;
    // 64 bytes more: word loads may pass the last block's end
    let buf = DevBuf::new(gpu, raw.len() + 64)?;
    buf.write(0, &raw)?;
    *bytes += raw.len() as u64;
    Ok(Mat { buf: Arc::new(buf), off: 0, ty: t.ty, rows, cols, sc: None, tiled: false })
}

/// A fused tensor as matrices of consecutive row ranges sharing one buffer
fn load_split(f: &Gguf, gpu: &Arc<Gpu>, name: &str, parts: &[usize], bytes: &mut u64) -> Result<Vec<Mat>> {
    let m = load_mat(f, gpu, name, bytes)?;
    if parts.iter().sum::<usize>() != m.rows {
        return Err(e(format!("{name}: {} rows, {:?} expected", m.rows, parts)));
    }
    let row = m.ty.bytes(m.cols as u64).ok_or_else(|| e(format!("{name}: row size")))? as usize;
    let mut off = 0;
    let mut v = Vec::new();
    for p in parts {
        v.push(Mat { buf: m.buf.clone(), off, ty: m.ty, rows: *p, cols: m.cols, sc: None, tiled: false });
        off += p * row;
    }
    Ok(v)
}

fn bf16_to_f32(b: [u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(b) as u32) << 16)
}

/// A tensor of n values (any shape) as float32 on the card: float32 as stored, BF16 / F16 expanded
fn load_f32(f: &Gguf, gpu: &Arc<Gpu>, name: &str, n: usize, bytes: &mut u64) -> Result<DevBuf> {
    let t = tensor(f, name)?;
    if t.elements() as usize != n {
        return Err(e(format!("{name}: {} values, {n} expected", t.elements())));
    }
    let raw = load_raw(f, t)?;
    let vals: Vec<f32> = match t.ty {
        GType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        GType::BF16 => raw.chunks_exact(2).map(|c| bf16_to_f32([c[0], c[1]])).collect(),
        GType::F16 => raw.chunks_exact(2).map(|c| ple::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        other => return Err(e(format!("{name}: {} where float32, BF16 or F16 expected", other.name()))),
    };
    let b = DevBuf::new(gpu, n * 4)?;
    // SAFETY: plain floats as bytes.
    b.write(0, unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), n * 4) })?;
    *bytes += (n * 4) as u64;
    Ok(b)
}

fn load_experts(f: &Gguf, gpu: &Arc<Gpu>, name: &str, n_expert: usize, bytes: &mut u64) -> Result<Experts> {
    let t = tensor(f, name)?;
    let (ne, rows, cols) = (t.shape[0] as usize, t.shape[1] as usize, t.shape[2] as usize);
    if ne != n_expert {
        return Err(e(format!("{name}: {ne} experts, {n_expert} expected")));
    }
    let stride = t.ty.bytes((rows * cols) as u64).ok_or_else(|| e(format!("{name}: matrix size")))? as usize;
    let buf = DevBuf::new(gpu, t.bytes as usize + 64)?;
    // in pieces: a read of the whole tensor at once is 150 MB of host memory a call
    let mut at = 0usize;
    let piece = 64 << 20;
    let mut tmp = vec![0u8; piece.min(t.bytes as usize)];
    while at < t.bytes as usize {
        let n = piece.min(t.bytes as usize - at);
        f.read_into(t, at as u64, &mut tmp[..n]).map_err(|x| e(x.0))?;
        buf.write(at, &tmp[..n])?;
        at += n;
    }
    *bytes += t.bytes;
    Ok(Experts { buf: Arc::new(buf), off: 0, ty: t.ty, cols, stride })
}

/// Layer `l`'s weights (a QSA layer when `qsa`, else DeltaNet)
fn load_layer(f: &Gguf, gpu: &Arc<Gpu>, g: &Geometry, l: usize, qsa: bool, bytes: &mut u64) -> Result<Layer> {
    let n = g.n_embd;
        let p = |s: &str| format!("blk.{l}.{s}");
        let hc = |part: &str, bytes: &mut u64| -> Result<Hc> {
            Ok(Hc {
                down_inject: load_mat(f, gpu, &p(&format!("hc_{part}_down_inject.weight")), bytes)?,
                up: load_mat(f, gpu, &p(&format!("hc_{part}_up.weight")), bytes)?,
                inj: None,
                norm: load_f32(f, gpu, &p(&format!("hc_{part}_norm.weight")), g.hc * n, bytes)?,
                inject: true,
            })
        };
        let hc_attn = hc("attn", bytes)?;
        let hc_ffn = hc("ffn", bytes)?;
        let mix = if !qsa {
            let qkvz = load_split(f, gpu, &p("attn_qkv_gate.weight"), &[g.conv_dim(), g.inner()], bytes)?;
            let mut qz = qkvz.into_iter();
            let (qkv, z) = (qz.next().unwrap(), qz.next().unwrap());
            let ba = load_split(f, gpu, &p("ssm_beta_alpha.weight"), &[g.gdn_v, g.gdn_v], bytes)?;
            let mut ba = ba.into_iter();
            let (beta, alpha) = (ba.next().unwrap(), ba.next().unwrap());
            Mixer::Gdn(Box::new(Gdn {
                qkv,
                z,
                beta,
                alpha,
                conv: load_f32(f, gpu, &p("ssm_conv1d.weight"), g.conv_dim() * g.gdn_conv, bytes)?,
                a: load_f32(f, gpu, &p("ssm_a"), g.gdn_v, bytes)?,
                dt: load_f32(f, gpu, &p("ssm_dt.bias"), g.gdn_v, bytes)?,
                norm: load_f32(f, gpu, &p("ssm_norm.weight"), g.gdn_d, bytes)?,
                out: load_mat(f, gpu, &p("ssm_out.weight"), bytes)?,
            }))
        } else {
            Mixer::Qsa(Box::new(Qsa {
                q: load_mat(f, gpu, &p("attn_q.weight"), bytes)?,
                k: load_mat(f, gpu, &p("attn_k.weight"), bytes)?,
                v: load_mat(f, gpu, &p("attn_v.weight"), bytes)?,
                o: load_mat(f, gpu, &p("attn_output.weight"), bytes)?,
                qn: load_f32(f, gpu, &p("attn_q_norm.weight"), g.head_dim, bytes)?,
                kn: load_f32(f, gpu, &p("attn_k_norm.weight"), g.head_dim, bytes)?,
                iq: load_f32(f, gpu, &p("indexer.q_proj.weight"), g.idx_heads * g.idx_dim * n, bytes)?,
                ik: load_f32(f, gpu, &p("indexer.k_proj.weight"), g.idx_dim * n, bytes)?,
                iqn: load_f32(f, gpu, &p("indexer.q_norm.weight"), g.idx_dim, bytes)?,
                ikn: load_f32(f, gpu, &p("indexer.k_norm.weight"), g.idx_dim, bytes)?,
            }))
        };
        let moe = Moe {
            router: load_mat(f, gpu, &p("ffn_gate_inp.weight"), bytes)?,
            sh_gate_inp: load_f32(f, gpu, &p("ffn_gate_inp_shexp.weight"), n, bytes)?,
            gate: load_experts(f, gpu, &p("ffn_gate_exps.weight"), g.n_expert, bytes)?,
            up: load_experts(f, gpu, &p("ffn_up_exps.weight"), g.n_expert, bytes)?,
            down: load_experts(f, gpu, &p("ffn_down_exps.weight"), g.n_expert, bytes)?,
            sh_gate: load_mat(f, gpu, &p("ffn_gate_shexp.weight"), bytes)?,
            sh_up: load_mat(f, gpu, &p("ffn_up_shexp.weight"), bytes)?,
            sh_down: load_mat(f, gpu, &p("ffn_down_shexp.weight"), bytes)?,
            pk: None,
        };
        let ple = if l == g.ple_layer {
            let heads = g.ple_heads() * g.ple_dim;
            Some(PleW {
                key: load_f32(f, gpu, &p("ple_key.weight"), g.hc * n * heads, bytes)?,
                value: load_f32(f, gpu, &p("ple_value.weight"), n * heads, bytes)?,
                nk: load_f32(f, gpu, &p("ple_norm_key.weight"), g.hc * n, bytes)?,
                nq: load_f32(f, gpu, &p("ple_norm_query.weight"), g.hc * n, bytes)?,
                nc: load_f32(f, gpu, &p("ple_norm_conv.weight"), g.hc * n, bytes)?,
                conv: load_f32(f, gpu, &p("ple_conv1d.weight"), g.hc * n * g.ple_conv, bytes)?,
            })
        } else {
            None
        };
    Ok(Layer { hc_attn, hc_ffn, mix, moe, ple })
}

// ---- conversations

/// One QSA layer's cache: K and V [kv head][cell][256] half, and the pooled keys [pool][128] half. In one tier (k / v the
/// whole cache, VRAM or pinned host) or two (cells [0, ndev) in `dev`, VRAM; the rest in k / v, pinned host)
struct Cache {
    /// pinned host memory the two views read in place (None: the views are device buffers of their own)
    _host: Option<HostBuf>,
    k: DevBuf,
    v: DevBuf,
    /// the VRAM tier (two tiers: cells [0, ndev) here, [ndev, cap) in k / v)
    dev: Option<(DevBuf, DevBuf)>,
    ndev: usize,
    cap: usize,
    pooled: DevBuf,
    /// the raw indexer keys of the incomplete pool's cells, [4][128] float32 (a cell at position p in row p % 4)
    ring: DevBuf,
    /// (a main layer of a session with drafts) a verify pass's rows' raw indexer keys, [IO_ROWS][128] float32: in a pass of
    /// 5 or more rows row r + 4 takes row r's ring slot, which a rollback to fewer rows puts back from here
    vk: Option<DevBuf>,
}

impl Cache {
    /// The tiers: (K, V, first cell, cells)
    fn tiers(&self) -> Vec<(&DevBuf, &DevBuf, usize, usize)> {
        match &self.dev {
            Some((kd, vd)) => vec![(kd, vd, 0, self.ndev), (&self.k, &self.v, self.ndev, self.cap - self.ndev)],
            None => vec![(&self.k, &self.v, 0, self.cap)],
        }
    }
}

/// A two-tier session's stage (NS_Q4_KV_STAGE_MIB): a prompt row group's picked host-tier pools copied into VRAM once
/// (`ns_q4s_kv_stage`), shared by the QSA layers one after another (the queue is in order)
struct Stage {
    /// K and V of the staged pools, [kv head][4 * slots][256] half each
    k: DevBuf,
    v: DevBuf,
    /// the host tier's pools -> their slot or -1 (int32, (cap - ndev) / 4 + 1), the slots' pools (int32, slots), the slots used
    map: DevBuf,
    list: DevBuf,
    count: DevBuf,
    slots: usize,
    nmap: usize,
}

/// pools from which a few-row pass's top-k runs over many work-groups (NS_Q4_TOPK_DEC_MIN): below ~32K positions the one
/// work-group kernel is as fast (B70 chat / 8K tg within 1%) and launches less
const TOPK_DEC_MIN: usize = 8192;

/// A two-tier session's VRAM cache of the host pools its few-row passes picked (NS_Q4_KV_DCACHE): each main QSA layer a share
/// of the stage's slots (the stage serves prompt passes only, so a prompt pass leaves the cache dirty)
struct DcState {
    layers: Vec<DcLayer>,
    /// slots a layer
    per: usize,
    /// to be cleared before the next pass that uses it (a prompt pass reused the slots, or positions went back)
    dirty: bool,
    /// the first position of the last pass that used it
    hi: usize,
    /// the pass being run uses it
    on: bool,
}

/// One layer's cache: map (host pool -> slot or -1, int32 [nmap]), owner (slot -> pool or -1), stamp (the step that last used
/// a slot), state (ring pointer, step, misses copied, -)
struct DcLayer {
    map: DevBuf,
    owner: DevBuf,
    stamp: DevBuf,
    state: DevBuf,
}

/// The default stage, MiB (NS_Q4_KV_STAGE_MIB): 8 KiB a pool (2 key heads x 4 cells x 256 halves of K and of V)
const STAGE_MIB: usize = 256;

struct GdnState {
    s: DevBuf,
    conv: DevBuf,
}

/// A DeltaNet layer's room for a wide verify pass (more rows than its snapshots, NS_Q4_ECHO): the state and convolution
/// history before the pass, and the pass's scan inputs (q, k, v, decay [IO_ROWS][32][128] each, beta [IO_ROWS][32]) and
/// convolution inputs (qkv [IO_ROWS][8192]) - a rollback to row k restores the state before the pass and scans rows 0..k
/// again (the same kernel on the same rows: the same state), the history from the inputs
struct WideGdn {
    pre_s: DevBuf,
    pre_conv: DevBuf,
    scan: DevBuf,
    qkv: DevBuf,
}

/// A WideGdn's scan inputs as views from row 0: q, k, v, decay [IO_ROWS][hv][d] float32 each, then beta [IO_ROWS][hv]
struct WideScan {
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    eg: DevBuf,
    beta: DevBuf,
}

impl WideScan {
    fn bytes(hv: usize, d: usize) -> usize {
        IO_ROWS * (4 * hv * d + hv) * 4
    }
    fn of(w: &WideGdn, _t: usize, hv: usize, d: usize) -> Result<WideScan> {
        let blk = IO_ROWS * hv * d * 4;
        Ok(WideScan { q: w.scan.view(0, blk)?, k: w.scan.view(blk, blk)?, v: w.scan.view(2 * blk, blk)?, eg: w.scan.view(3 * blk, blk)?, beta: w.scan.view(4 * blk, IO_ROWS * hv * 4)? })
    }
}

/// The rotary positions of a pass's cells on the card (`Qwen4::rope_rows`): [t][3] int32 (t, row, column), and the same for
/// the first cell of each block of 4 the pass completes
struct RopeRows {
    rows: DevBuf,
    pools: Option<DevBuf>,
}

/// A conversation
pub struct Session {
    /// the engine's number for it (a decode graph records its buffers: the graphs are a session's own)
    id: u64,
    pub pos: usize,
    pub max_ctx: usize,
    cap: usize,
    gdn: Vec<GdnState>,
    qsa: Vec<Cache>,
    /// the engram's convolution history [9][8192] and the two tokens before the next one (-1: none)
    ple_hist: DevBuf,
    prev: [i32; 2],
    last_rows: usize,
    dev_bytes: usize,
    committed: Arc<AtomicUsize>,
    /// the engine's cells of live sessions (Qwen4::cells), `cap` of them this one's
    cells: Arc<AtomicUsize>,
    /// the MTP drafter's state (NS_Q4_MTP; its cache is the last of `qsa`)
    mtp: Option<MtpState>,
    /// committed tokens counted against the drafter's part of the vocabulary: (all, outside it)
    seen: [u64; 2],
    /// the drafter's probabilities of the last step's guesses (all made, kept or not: NS_Q4_DRAFT_DEBUG)
    dprobs: Vec<f32>,
    /// the DFlash2 drafter's ring (NS_Q4_DFLASH)
    df: Option<DfState>,
    /// the pictures' spans of cells (ascending): the rotary positions of every cell follow from them (empty: text only,
    /// every cell at its own place)
    spans: Vec<vision::Span>,
    /// the VRAM stage of a prompt pass's host-tier cells (two tiers and NS_Q4_KV_STAGE_MIB)
    stage: Option<Stage>,
    /// the few-row passes' cache of picked host pools in the stage's slots (NS_Q4_KV_DCACHE)
    dc: Option<DcState>,
    /// the few-row top-k's scratch (NS_Q4_TOPK_DEC: its histograms kept zero between calls)
    topk_scr: Option<DevBuf>,
}

/// A session's MTP state: the main model's last streams (the drafter's next h), the streams of a few-row pass's rows (a
/// verify pass rolled back takes the last row it keeps), the drafter's cache filled below `pos`, the DeltaNet states after
/// each of a verify pass's rows but the last and the engram history before it
struct MtpState {
    h: DevBuf,
    hrows: DevBuf,
    pos: usize,
    /// per DeltaNet layer: the states after rows 0 .. drafts - 1 of a verify pass ([drafts][state], [drafts][conv history])
    snaps: Vec<(DevBuf, DevBuf)>,
    /// the engram's convolution history as it was before the verify pass
    ple_back: DevBuf,
    /// a chained draft's streams: the drafter's own output at its last row, the next draft's h
    hchain: DevBuf,
    /// the main QSA layers' indexer rings ([layer][4][128]) as they were before the verify pass: a later row of a pass of
    /// three or more rows can take the slot of a kept cell of the open pool (cell c + 4), which a rollback puts back
    ring_back: DevBuf,
    /// the next pass is a verify pass (2 ..= drafts + 1 rows: keep the snapshots; more, up to IO_ROWS, with `wide`)
    verify: bool,
    /// the last verify pass: its first position, the tokens before it and its tokens
    before: Option<(usize, [i32; 2], Vec<u32>)>,
    /// per DeltaNet layer, the room for wide verify passes (empty: no copy drafts, passes of at most drafts + 1 rows)
    wide: Vec<WideGdn>,
    /// a wide verify pass's engram convolution inputs, [IO_ROWS][4][2048]: its first rows are no longer in the 9-row
    /// history a rollback rebuilds
    ple_rows: Option<DevBuf>,
}

impl Drop for Qwen4<'_> {
    fn drop(&mut self) {
        self.vit_res.stop.store(true, Relaxed);
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.committed.fetch_sub(self.dev_bytes, Relaxed);
        self.cells.fetch_sub(self.cap, Relaxed);
    }
}

pub struct Checkpoint {
    pub pos: usize,
    pub bytes: usize,
    prev: [i32; 2],
    parts: Vec<Vec<u8>>,
    /// the session's pictures' spans (a checkpoint of text only is written as before, magic CK1; one with spans is CK2: the
    /// spans follow the parts)
    spans: Vec<vision::Span>,
}

const CK_MAGIC: &[u8; 8] = b"QWEN4CK1";
const CK_MAGIC_SPANS: &[u8; 8] = b"QWEN4CK2";

impl Checkpoint {
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(if self.spans.is_empty() { CK_MAGIC } else { CK_MAGIC_SPANS })?;
        w.write_all(&(self.pos as u64).to_le_bytes())?;
        for p in self.prev {
            w.write_all(&p.to_le_bytes())?;
        }
        w.write_all(&(self.parts.len() as u64).to_le_bytes())?;
        for p in &self.parts {
            w.write_all(&(p.len() as u64).to_le_bytes())?;
            w.write_all(p)?;
        }
        if !self.spans.is_empty() {
            let b = vision::spans_to_bytes(&self.spans);
            w.write_all(&(b.len() as u64).to_le_bytes())?;
            w.write_all(&b)?;
        }
        Ok(())
    }
    pub fn read_from(r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != CK_MAGIC && &magic != CK_MAGIC_SPANS {
            return Err(bad("not a qwen4 checkpoint"));
        }
        let mut b8 = [0u8; 8];
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b8)?;
        let pos = u64::from_le_bytes(b8) as usize;
        let mut prev = [0i32; 2];
        for p in prev.iter_mut() {
            r.read_exact(&mut b4)?;
            *p = i32::from_le_bytes(b4);
        }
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
        let mut spans = Vec::new();
        if &magic == CK_MAGIC_SPANS {
            r.read_exact(&mut b8)?;
            let len = u64::from_le_bytes(b8) as usize;
            if len > 1 << 20 {
                return Err(bad("too many spans"));
            }
            let mut b = vec![0u8; len];
            r.read_exact(&mut b)?;
            spans = vision::spans_from_bytes(&b);
        }
        Ok(Checkpoint { pos, bytes, prev, parts, spans })
    }
}

/// Generation from a prompt: either the logits to draw the first token from, or a token committed but not fed
pub struct Decoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    /// the conversation (its prompt and committed tokens, the pending one last) indexed for copy drafts (NS_Q4_ECHO; None:
    /// off, or no context given)
    echo: Option<echo::Echo>,
    /// drafts verified and accepted (the drafter's and the copies'), for the server's request line
    drafted: u64,
    accepted: u64,
    /// this conversation's MTP steps: tokens a step and the step's time (ms), running means - what a copy chain has to beat
    /// (Qwen4::plan_copy); 0: none measured yet
    mtp_tok: f64,
    mtp_ms: f64,
    /// the echo's record in this conversation: the chances it claimed for the guesses that were tested (every step's chain
    /// against the tokens the step committed, copy steps or not) and how many were right - the planner scales its chances
    /// by (right + ECHO_PRIOR) / (claimed + ECHO_PRIOR)
    echo_claimed: f64,
    echo_right: f64,
}

/// Whether decoders index their conversation for copy drafts: NS_Q4_ECHO (default 1) with the MTP drafter on (NS_Q4_MTP:
/// the verify machinery is the drafter's)
fn echo_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_str("NS_Q4_ECHO").is_none_or(|v| v != "0") && env_str("NS_Q4_MTP").is_some_and(|v| v != "0") && env_str("NS_Q4_DFLASH").is_none())
}

impl Decoder {
    pub fn new(logits: Vec<f32>) -> Decoder {
        Decoder { logits: Some(logits), next: None, echo: None, drafted: 0, accepted: 0, mtp_tok: 0.0, mtp_ms: 0.0, echo_claimed: 0.0, echo_right: 0.0 }
    }
    pub fn after(next: u32) -> Decoder {
        Decoder { logits: None, next: Some(next), echo: None, drafted: 0, accepted: 0, mtp_tok: 0.0, mtp_ms: 0.0, echo_claimed: 0.0, echo_right: 0.0 }
    }
    pub fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    /// The conversation so far (prompt and committed tokens: a pending token is the last), for copy drafts
    pub fn set_context(&mut self, tokens: &[u32]) {
        if echo_on() {
            self.echo = Some(echo::Echo::new(tokens));
        }
    }
    pub fn drafts(&self) -> (u64, u64) {
        (self.drafted, self.accepted)
    }
}

// ---- the MTP drafter (blk.40.nextn)

/// The MTP block: a QSA layer and MoE with its hyper-connections, fed [enorm(e) ; hnorm(h)_s] -> eh_proj a stream, its own
/// head mixer before the shared output matrix (llama.cpp's qwen4exp graph_mtp)
struct Mtp {
    layer: Layer,
    eh: Mat,
    enorm: DevBuf,
    hnorm: DevBuf,
    head: Hc,
}

/// While it lives a wide verify pass runs (Qwen4::wide_mode); the few-row path's width goes back to 8 when it goes
struct WideMode<'a>(&'a AtomicUsize);
impl Drop for WideMode<'_> {
    fn drop(&mut self) {
        self.0.store(FEW, Relaxed);
    }
}

// ---- decode passes as graphs

/// A recorded SYCL graph (ns_q35_graph_*), freed with it
struct GraphH(*mut std::ffi::c_void, &'static ffi::Api);
// SAFETY: a handle used under the engine's `work` lock only.
unsafe impl Send for GraphH {}
impl Drop for GraphH {
    fn drop(&mut self) {
        // SAFETY: made by ns_q35_graph_begin, freed once here.
        unsafe { (self.1.graph_free)(self.0) };
    }
}

/// The fixed buffers a graphed decode pass reads and writes (its recording holds their addresses): the token's embedding
/// row, its engram rows, the first position (int64, and int32 x 3 for the rotary), the logits. With the drafter, room
/// for a verify pass's rows: pos [p0, p0 + 1, ..], pos3 [p0 x 3, (p0 + 1) x 3, ..] (a drafter row at p0 + i reads the
/// i-th), and `draft` the drafter's greedy token
struct GraphIo {
    /// a greedy verify pass's tokens, found on the card (two ints a row: the index, its probability)
    picks: DevBuf,
    emb: DevBuf,
    ple: DevBuf,
    pos: DevBuf,
    pos3: DevBuf,
    logits: DevBuf,
    draft: DevBuf,
}

impl GraphIo {
    /// The rows' positions (p0, p0 + 1, ..), each with its rotary triple
    fn write_pos(&self, p0: usize) -> Result<()> {
        let p: Vec<u8> = (0..IO_ROWS).flat_map(|i| (p0 as i64 + i as i64).to_le_bytes()).collect();
        self.pos.write(0, &p)?;
        let p3: Vec<u8> = (0..IO_ROWS * 3).flat_map(|i| (p0 as i32 + (i / 3) as i32).to_le_bytes()).collect();
        self.pos3.write(0, &p3)
    }
    /// A recorded pass's positions from row k's on (k 1: a drafter row at p0 + 1)
    fn gpass(&self, pools: usize, k: usize) -> GPass {
        let k = k.min(IO_ROWS - 1);
        // SAFETY: pos holds IO_ROWS int64, pos3 3 IO_ROWS int32 (write_pos).
        unsafe { GPass { pos: self.pos.ptr().cast::<i64>().cast_const().add(k), pos3: self.pos3.ptr().cast::<i32>().cast_const().add(3 * k), pools } }
    }
}

/// What a drafter pass (mtp_rows) leaves: the cache rows only, the last row's logits read back, or its greedy token
/// written to the card
#[derive(Clone, Copy)]
enum MtpOut {
    Fill,
    Logits,
    Argmax(*mut i32),
}

/// The kinds of recorded passes (a graph is a (session, pools, kind)'s): a decode pass, the draft of chain step i
/// (G_DRAFT + i, below 64), the verify pass of T rows after a draft (G_VERIFY + T) or of a copy chain, no draft before it
/// (G_VERIFY_COPY + T)
type GraphKey = (u64, usize, u16);
const G_DECODE: u16 = 0;
const G_DRAFT: u16 = 1;
const G_VERIFY: u16 = 64;
const G_VERIFY_COPY: u16 = 128;
/// a decode or verify pass that reads the cache of picked host pools (NS_Q4_KV_DCACHE): a recording of its own
const G_DC: u16 = 256;
/// drafts a step at most (NS_Q4_MTP_DRAFTS): a verify pass is at most MTP_MAX + 1 rows (the few-row kernels take <= 8;
/// more than 3 drafts never paid - 4..7 are for timing 5-8-row passes)
const MTP_MAX: usize = 7;
/// the most rows a verify pass has: a copy chain (NS_Q4_ECHO) of up to WIDE_MAX - 1 guesses. Past 8 rows (the few-row
/// kernels' launches) a "wide" verify pass runs those launches 8 rows at a time, so each row's numbers are a one-row pass's
const WIDE_MAX: usize = 32;
/// the rows the few-row path takes outside a wide verify pass (Qwen4::few)
const FEW: usize = 8;
/// the rows a recorded pass's fixed buffers hold (the longest verify pass)
const IO_ROWS: usize = WIDE_MAX;
const _: () = assert!(IO_ROWS >= DF_ROWS && G_VERIFY_COPY as usize >= G_VERIFY as usize + IO_ROWS && G_DC as usize > G_VERIFY_COPY as usize + IO_ROWS);
/// the drafter head's rows by default (NS_Q4_MTP_VOCAB; 0: the whole head): the BPE ranks below 65,536 + the control
/// tokens (65,812 of 248,320 rows), 97-100% of the tokens of measured English prose, code and long documents. A session
/// past NS_Q4_MTP_VOCAB_FALLBACK's 10% of its tokens outside (Chinese text: ~50%, Russian ~45%) drafts with the whole head
/// (round 6's part alone took a Chinese chat from 87 of 113 drafts accepted to 58 of 141). B70 round 7: English tg +1-3.5%,
/// Chinese and Russian as the whole head
const MTP_VOCAB: usize = 65536;
/// the CJK block's ids the part adds by default (NS_Q4_MTP_VOCAB_CJK)
const MTP_VOCAB_CJK: usize = 0;

/// The draft policy (draft_policy): P and Q for the guesses after the first, S for the first; keep_failing: the guess
/// that fails P is still verified (NS_Q4_MTP_GATE's old meaning), only the chain stops
#[derive(Clone, Copy, Debug, PartialEq)]
struct MtpStop {
    p: f32,
    q: f32,
    s: f32,
    keep_failing: bool,
}

impl MtpStop {
    /// NS_Q4_MTP_STOP="P,Q[,S]" (default MTP_STOP), else NS_Q4_MTP_GATE=G alone, else every guess kept
    fn from_env() -> MtpStop {
        let stop = env_str("NS_Q4_MTP_STOP");
        match (stop, env_f64("NS_Q4_MTP_GATE")) {
            (None, Some(g)) => MtpStop { p: g as f32, q: 0.0, s: 0.0, keep_failing: true },
            (st, _) => MtpStop::parse(st.as_deref().unwrap_or(MTP_STOP)),
        }
    }
    fn parse(v: &str) -> MtpStop {
        let f: Vec<f32> = v.split(',').map(|x| x.trim().parse().unwrap_or(0.0)).collect();
        MtpStop { p: f.first().copied().unwrap_or(0.0), q: f.get(1).copied().unwrap_or(0.0), s: f.get(2).copied().unwrap_or(0.0), keep_failing: false }
    }
}

/// the split attention's query heads a sub-group by default (NS_Q4_SATTN_HEADS): 2 - four sub-groups a cell stride share
/// the key head's 8 query heads. With all 8 in one sub-group its queries and sums are 128 floats a lane (spilled, most
/// likely): B70 8K, a decode row's attention 1.78 -> 0.40 ms of a 13.6 ms pass, no-MTP tg 72.9 -> 82.3; the same sums
/// (attn.cpp)
const SATTN_HEADS: usize = 2;

/// the draft policy's default (NS_Q4_MTP_STOP): a guess after the first is verified while the running product of
/// (0.25 + 0.75 p) stays at or above 0.8 (after a first guess of p 1: p >= 0.73; after two of the same p: >= 0.86 each);
/// the first always. B70, 3 drafts, against 2 fixed (main's card): tg chat +12%, code +14%, 8K +27%, 32K +25% with this
/// round's kernels (docs/ports/qwen4-35b-a3b.md round 8)
const MTP_STOP: &str = "0,0.8,0";

/// A verify pass's result: each row's logits, or (a greedy sampler) each row's token found on the card
enum Rows {
    Logits(Vec<Vec<f32>>),
    Ids(Vec<u32>),
    /// in the recorded pass's logits buffer, a row read when its token is drawn (a long copy chain keeps a prefix)
    Card,
}

/// the planner's running means' weight for a new step (plan_copy)
const PLAN_EMA: f64 = 0.05;
/// the card-speed ratios' weight for a new step (copy_scale: a few clean steps of a kind set it)
const RATIO_EMA: f64 = 0.2;
/// a copy chain is verified instead of the drafter's when it is expected to keep this much more a millisecond (its tokens
/// are guesses of a vote, the drafter's measured)
const COPY_MARGIN: f64 = 1.4;
/// the margin once the echo has been right COPY_PROVEN times in the conversation and as often as it claimed (B65: a copy
/// step costs 1.7 x the B70's where a drafter step 1.4 x - the 1.4 margin held the edit's copies back there)
const COPY_MARGIN_PROVEN: f64 = 1.15;
const COPY_PROVEN: f64 = 16.0;
/// a copy chain's first guess needs at least this chance (echo::chance: a match of 6+ tokens whose votes mostly agree)
const COPY_FIRST: f32 = 0.8;
/// a conversation's first copy chain has at most this many guesses, two more for every echo guess right in it so far
const COPY_RAMP: usize = 4;
/// the weight of the planner's prior trust in the echo (a claimed chance's worth of guesses right as claimed)
const ECHO_PRIOR: f64 = 3.0;
/// a copy step that records its size's verify graph first costs about this much of a pass more (B70: a 5-row step 31 ms with
/// its recording, 22 without)
const COPY_RECORD: f64 = 0.3;
/// the rows a copy chain's verify pass may have (each size its own recorded graph: few sizes, few recordings)
const COPY_ROWS: [usize; 13] = [2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 32];
/// the drafter's tokens a step a conversation's planner assumes before measuring its own (round 8's chat: ~1.9, code ~2.7)
const MTP_TOK0: f64 = 2.2;
/// a chained draft's time (ms, the B70: round 11's device stamps 0.66-0.69 + the host's turn)
const MTP_DRAFT_MS: f64 = 0.8;
/// a verify pass's time a row past 8 (ms, the B70): the 8-row launches in groups, routed experts +1.07 a row (each row its
/// own 8 experts), DeltaNet +0.35, QSA +0.31, the mixes +0.27, the routers +0.19, the rest +0.4 (round 11: 16- and 32-row
/// passes 50.9 and 94.5 ms by device stamps)
const COPY_ROW_MS: f64 = 2.6;

/// A fused decode FFN's parts, summed into the residual by combine_norm
struct Tail {
    ys: DevBuf,
    wts: DevBuf,
    sd: DevBuf,
    gl: DevBuf,
}

/// What a recorded pass's position-taking kernels read instead: the position on the card, the indexer's pools rounded up
#[derive(Clone, Copy)]
struct GPass {
    pos: *const i64,
    pos3: *const i32,
    pools: usize,
}

/// pools a graph's indexer scores cover: the pass's pools rounded up to this (4,096 positions), so one recording serves
/// 4,096 positions before the next is made
const GRAPH_POOLS: usize = 1024;
/// The pools a recorded pass's indexer scores cover for `pools` complete ones (its selection size is the smaller of them
/// and the indexer's `top` pools): below `top`, rounded up to GRAPH_SHORT (a recording serves 256 positions and selects
/// at most 64 pools more than the eager pass would), else to GRAPH_POOLS
fn graph_pools(pools: usize, top: usize) -> usize {
    if pools < top {
        pools.max(1).div_ceil(GRAPH_SHORT) * GRAPH_SHORT
    } else {
        pools.div_ceil(GRAPH_POOLS) * GRAPH_POOLS
    }
}

/// pools a short recorded pass's scores and selection round up to (graph_pools)
const GRAPH_SHORT: usize = 64;

/// recordings kept (a few sessions' current ones: a decode, the drafts and a verify pass each, and the copy chains' verify
/// passes of their sizes, COPY_ROWS)
const GRAPHS_KEPT: usize = 48;

// ---- the engine

pub struct Qwen4<'g> {
    f: &'g Gguf,
    g: Geometry,
    k: &'static ffi::Api,
    gpu: Arc<Gpu>,
    layers: Vec<Layer>,
    head: Hc,
    output: Mat,
    embd: Tensor,
    embd_levels: [f32; 16],
    table: ple::Table,
    arena: Arena,
    work: Mutex<()>,
    pub chunk: usize,
    pub load_seconds: f64,
    pub load_bytes: u64,
    /// bytes of VRAM the engine holds (weights, the arena, the sessions')
    committed: Arc<AtomicUsize>,
    /// the cells of the live sessions: what of the load's plan (`ctx_wanted`) is made (Qwen4::session leaves VRAM for the rest)
    cells: Arc<AtomicUsize>,
    spare: usize,
    kv_mode: String,
    mmvq_experts: bool,
    ctx_wanted: usize,
    /// NS_Q4_EXACT=1: every product in float32 (the weights expanded to float32, float32 activations; no half or 8-bit
    /// rounding) - the parity check's gold path, slow
    exact: bool,
    /// a Basalt pack's products (its silo, pack.rs); None: another file, or the pack's plain path (NS_Q4N=0)
    pk: Option<&'static ffi::PackFns>,
    /// (a pack's) prompt passes' hyper-connections in their fused form (NS_Q4N_PHC=0: step by step)
    pack_phc: bool,
    /// (a pack's) prompt passes' int8-row products with int8 activations (NS_Q4N_A8)
    pack_a8: bool,
    /// the indexer's inputs rounded as llama.cpp's are (NS_Q4_IDX_ROUND, default on): the block input to bfloat16 before
    /// the BF16 projections (ggml's BF16 product converts its activations), the raw keys to half before pooling (its
    /// index cache is half) - so a near tie between two pools is decided as the reference decides it
    idx_round: bool,
    /// NS_Q4_PROFILE=1: each part of a pass timed with a sync around it (slower; the totals in the report lines), by [`PARTS`]
    profile: Option<Mutex<[(f64, u64); PARTS.len()]>>,
    /// NS_Q4_PROFILE=host: no syncs; each decode pass's host time to queue its work (before the logits' read) and its whole
    /// time - a launch-bound pass queues for about as long as it runs
    host_prof: Option<Mutex<(f64, f64, u64)>>,
    /// NS_Q4_PROFILE=gpu (with NS_PROFILE=gpu, the queue's timestamps): each part of a pass between device stamps, no syncs
    /// (passes eager, as with NS_Q4_PROFILE=1); the means a pass by (kind, rows) in the report - the GPU's own times
    gprof: Option<Mutex<GProf>>,
    /// (NS_Q4_PROFILE=gpu) the kind of the pass being queued (GK_*) and its rows
    gctx: Mutex<(u8, usize)>,
    /// NS_Q4_PROFILE_SPAN=N (with NS_Q4_PROFILE=gpu): prompt passes (> 8 rows) kept apart by position, a bucket of N
    /// cells each (0: one line for all of them)
    prof_span: usize,
    /// NS_Q4_MOE_STATS=1: a few-row pass's routed experts counted by rows (pairs, distinct, layers) - a read-back a layer
    moe_stats: Option<Mutex<MoeStats>>,
    /// NS_Q4_PICK_STATS=1: a few-row pass's indexer picks read back a layer (no recorded passes): how far back each picked
    /// host-tier pool was last picked by the same layer, and the pools a cache of the last W rows' picks would hold
    pick_stats: Option<Mutex<PickStats>>,
    /// the silo's split attention for passes of at most 8 rows: the cells of a part (NS_Q4_SATTN_PART, default 64; 0 = the
    /// plain kernel), when the silo has it
    split_part: usize,
    /// the split attention's query heads a sub-group (NS_Q4_SATTN_HEADS: 8 = the key head's 8 in one sub-group; 4, 2, 1:
    /// 2, 4, 8 sub-groups a cell stride, each a share of the heads - the same sums, fewer registers a lane)
    sattn_heads: usize,
    /// a few-row pass's routed experts over the union of its rows' experts (NS_Q4_MOE_UNION; the same sums; off: B70 tg
    /// -9% - a repeated expert's second read hits the cache already)
    moe_union: bool,
    /// the fused decode experts' Q6_K down projection two rows a sub-group (NS_Q4_Q6_PAIR, default on; the same sums; B70
    /// tg +0.7% no MTP at 8K, +1.6% on a chat with MTP)
    q6_pair: bool,
    /// the silo's decode experts (the router's ids stay on the card: no read-back a layer; NS_Q4_SILO_EXPERTS=0 off)
    silo_experts: bool,
    /// the prompt passes' experts grouped by expert on XMX (the silo's; NS_Q4_GMOE=0: the per-expert expansion + half GEMM)
    gmoe: bool,
    /// the silo's router, a sub-group a row (NS_Q4_SILO_ROUTE=0: the engine's, a work-item a row; the same numbers)
    silo_route: bool,
    /// the prompt passes' QSA attention on XMX (the silo's; NS_Q4_XATTN=0: the vector kernel)
    xattn: bool,
    /// a few-row pass's indexer scores (NS_Q4_IDX_DEC): 4 the silo's kernel with the keys staged in whole lines and the query
    /// values in registers (the default), 3 the keys staged, 2 several pools a work-item, 1 the one-pool kernel; and the pools a
    /// work-item (NS_Q4_IDX_DEC_P, 0: the kernel's default)
    idx_dec: usize,
    idx_dec_p: usize,
    /// a prompt pass's blocked indexer scores with the query values in registers (NS_Q4_IDX_TILED2; the same scores)
    idx_tiled2: bool,
    /// a few-row pass's top-k over many work-groups (NS_Q4_TOPK_DEC, default 1; 0: one work-group a row) from this many pools
    /// on (NS_Q4_TOPK_DEC_MIN; below, one work-group a row - the same selection)
    topk_dec: bool,
    topk_dec_min: usize,
    /// a two-tier session's few-row passes keep their picked host pools in VRAM (NS_Q4_KV_DCACHE; needs the stage)
    dcache: bool,
    /// the silo's top-k of the indexer's scores (ns_topk's selection; NS_Q4_TOPK=0: the shared kernel)
    silo_topk: bool,
    /// decode passes (<= 8 rows) through the silo's fused kernels (NS_Q4_FUSE=0 off; the plain launches' numbers)
    fuse: bool,
    /// the prompt passes' XMX attention a block of 4 rows over their pools' union (NS_Q4_XATTN_RB=0: one row a work-group; the one-row kernel's
    /// numbers to float rounding)
    xattn_rb: bool,
    /// the prompt passes' indexer scores blocked (the silo's, the engine's numbers; NS_Q4_IDX_TILED=0: the engine's kernel)
    idx_tiled: bool,
    /// a host-resident cache's first cells in VRAM (two tiers; needs the silo's attention; NS_Q4_KV_TIERS=0 off)
    tiers: bool,
    /// a two-tier session's VRAM stage for a prompt pass's host-tier cells, MiB (NS_Q4_KV_STAGE_MIB; 0 off): each row
    /// group's picked host pools copied there once, the row-blocked attention reading them from VRAM (the same values)
    stage_mib: usize,
    /// a prompt pass's rows for the host tier stored into VRAM, then copied over a head at a time (NS_Q4_KV_HOST_COPY=0:
    /// the store kernel writes the host tier directly)
    host_copy: bool,
    /// decode passes recorded as SYCL graphs and replayed (NS_Q4_GRAPHS=0 off; needs the silo's position-free kernels)
    graphs: bool,
    /// the vision tower (the model's mmproj file: NS_Q4_VISION), when there is one
    pub vision: Option<vision::Vision>,
    /// the tower's weights on the card between pictures (vit.rs)
    vit_res: Arc<vit::VitRes>,
    /// the MTP drafter (NS_Q4_MTP=1 at load): drafts a token, a two-row verify pass keeps it when the model agrees
    mtp: Option<Mtp>,
    /// the DFlash2 block drafter (NS_Q4_DFLASH=its file): guesses 7 tokens a pass, verified as the MTP drafter's are
    dflash: Option<Dflash>,
    /// (drafts made, accepted, verify passes)
    mtp_count: Mutex<(u64, u64, u64)>,
    /// rows the few-row path takes now: FEW, or IO_ROWS while a wide verify pass runs (Qwen4::few; set under `work`)
    few_max: AtomicUsize,
    /// copy drafts (NS_Q4_ECHO, on by default with the MTP drafter): the most rows a copy chain's verify pass has
    /// (NS_Q4_ECHO_ROWS, default 32; 0 off)
    echo_rows: usize,
    /// copy steps' measured time against the cost table (Qwen4::copy_ms), a running mean, and the copy steps measured
    copy_ratio: Mutex<(f64, u64)>,
    /// the drafter's steps' measured time against the same table (its verify pass + its drafts): the card's speed before a
    /// copy step is measured (the table is the B70's: the B65 runs ~1.4 x)
    dev_ratio: Mutex<f64>,
    /// (copy steps, guesses verified, accepted)
    echo_count: Mutex<(u64, u64, u64)>,
    /// NS_Q4_STEPLOG=FILE: a line a drafting step (position, kind, rows, tokens kept, wall ms)
    steplog: Option<Mutex<std::fs::File>>,
    /// a wide verify pass's Q6_K products 16 columns a launch (NS_Q4_WIDE_PROD, default 1; 2: the Q8_0 ones too; 0 off; the
    /// same sums). B70, a 16-row pass: the head 2.42 -> 2.24 ms; the Q8_0 matrices gained nothing (DeltaNet 7.92 -> 7.85 ms)
    /// or lost (the hyper-connection mixes 5.64 -> 6.68: their 260-row matrices make 65 work-groups) - round 11
    wide_prods: usize,
    /// a wide verify pass of at least this many rows takes its routed experts over their union (NS_Q4_MOE_UNION_W, default
    /// 16; 0 off; the same sums): entries of up to 16 slots, 4 columns a lane at a time. B70: 16 rows 18.5 -> 18.1 ms, 32
    /// rows 35.4 -> 31.0 (round 11; 16 columns a lane at once spilled: 29.4 / 45.6)
    wide_union: usize,
    /// NS_Q4_WIDE_VERIFY=1: eager wide passes run their wide products and experts twice, the second time the 8-column /
    /// per-slot kernels', every output compared (a check)
    wide_verify: bool,
    /// which guesses a chain keeps and how far it goes (NS_Q4_MTP_STOP, NS_Q4_MTP_GATE: draft_policy)
    mtp_stop: MtpStop,
    /// no drafts before this position (NS_Q4_MTP_FROM, default 0: from the first pool; 2048 = round 5's start)
    mtp_from: usize,
    /// drafts a step (NS_Q4_MTP_DRAFTS, 1 ..= MTP_MAX): draft i + 1 from draft i's own streams, one verify pass of all
    mtp_drafts: usize,
    /// the drafter's head on a part of the vocabulary: ranges (first id, ids) of the stored head, ascending - ids [0, N)
    /// (NS_Q4_MTP_VOCAB: the BPE ranks, most frequent first), the first L ids of the CJK block (NS_Q4_MTP_VOCAB_CJK) and the
    /// control / special tokens; None: the whole head. The verify pass's head is always whole
    mtp_vocab: Option<Vec<(usize, usize)>>,
    /// a session whose committed tokens are more than this fraction outside the part drafts with the whole head
    /// (NS_Q4_MTP_VOCAB_FALLBACK, default 0.1; the part's misses would be the drafts' misses)
    vocab_fallback: f64,
    /// NS_Q4_MTP_PIPE (default 1): a graphed step's positions written once, the pending token's embedding and engram rows
    /// put on the card while the draft runs (the verify pass then gathers only the guesses'), the inputs copied without a
    /// wait in queue order; 0: each pass writes all its inputs, waiting
    mtp_pipe: bool,
    /// NS_Q4_MTP_PROF=1: a drafting step's parts timed on the host (the GPU's parts by their read-backs), the means in the report
    mtp_prof: Option<Mutex<[f64; MPROF.len() + 1]>>,
    /// graphs from this position on (NS_Q4_GRAPHS_FROM, default 0: from the first complete pool; 2048 = round 6): a recorded
    /// pass's selection size is the indexer's 512 pools, the split attention takes each row's own share of it
    graphs_from: usize,
    graph_io: Option<GraphIo>,
    /// the drafter's passes recorded too: the draft (its token found on the card) and the two-row verify pass
    /// (NS_Q4_MTP_GRAPHS=0: both eager; the same numbers)
    mtp_graphs: bool,
    graph_map: Mutex<HashMap<GraphKey, (GraphH, u64)>>,
    /// a recording failed here: graphs off for the process
    graphs_off: AtomicBool,
    graph_tick: AtomicU64,
    /// (passes replayed, recorded)
    graph_count: Mutex<(u64, u64)>,
    next_session: AtomicU64,
    /// the last session's cells in VRAM / in pinned host memory (the report line)
    last_tiers: Mutex<(usize, usize)>,
}

/// NS_Q4_MOE_STATS: by a pass's rows, (row-expert pairs, distinct experts, layers)
type MoeStats = HashMap<usize, (u64, u64, u64)>;

/// NS_Q4_PICK_STATS: per layer the row count and each host pool's last row that picked it; the picks by reuse distance
/// (PICK_DIST buckets, then never picked before), VRAM-tier picks, and per window W the pools picked within the last W rows
/// summed over rows (a cache of the last W rows' host picks: its size)
#[derive(Default)]
struct PickStats {
    last: HashMap<usize, (u64, HashMap<i32, u64>)>,
    dist: [u64; PICK_DIST.len() + 2],
    vram: u64,
    rows: u64,
    win: [u64; PICK_WIN.len()],
}
/// reuse distance buckets' upper ends (rows), and the windows whose cache sizes are counted
const PICK_DIST: [u64; 7] = [1, 2, 4, 16, 64, 256, 1024];
const PICK_WIN: [u64; 5] = [1, 4, 16, 64, 256];

/// A profiling mark: a host time (NS_Q4_PROFILE=1: the GPU synced) or a device stamp's ticket (gpu)
#[derive(Clone, Copy)]
enum Mark {
    Host(std::time::Instant),
    Gpu(i64),
}

/// NS_Q4_PROFILE=gpu: the stamps not read yet (kind, rows, part, start, end) and the sums by (kind, rows, part)
#[derive(Default)]
struct GProf {
    pend: Vec<(u8, usize, usize, i64, i64)>,
    acc: HashMap<(u8, usize, usize), (f64, u64)>,
}
/// the kinds of passes the gpu profile keeps apart: a main pass (decode, verify, prompt), an MTP draft (its drafter
/// rows), the MTP block's rows inside a main pass
const GK_PASS: u8 = 0;
const GK_DRAFT: u8 = 1;
const GK_MTP: u8 = 2;
/// gpu profile parts past PARTS: the MTP block's rows (inside a main pass / a draft), the whole pass
const GP_MTP: usize = PARTS.len();
const GP_WHOLE: usize = PARTS.len() + 1;
/// NS_Q4_PROFILE_SPAN: a prompt pass's position bucket b is kept as rows + PSPAN_KEY * (b + 1)
const PSPAN_KEY: usize = 1 << 32;
fn gpart_name(p: usize) -> &'static str {
    match p {
        GP_MTP => "mtp block",
        GP_WHOLE => "whole",
        _ => PARTS[p],
    }
}

/// The parts of a pass the profile times
const PARTS: [&str; 22] = [
    "embed + engram",
    "hc mix",
    "deltanet",
    "qsa",
    "hc combine",
    "router + ids",
    "routed experts",
    "shared expert",
    "head",
    "(of qsa) q k v",
    "(of qsa) norms, rope, store",
    "(of qsa) indexer projections",
    "(of qsa) pools, indexer q",
    "(of qsa) indexer scores",
    "(of qsa) indexer top-k",
    "(of qsa) attention",
    "(of qsa) gate, output",
    "(of qsa) kv stage",
    "(of deltanet) qkv z beta alpha",
    "(of deltanet) gates, conv, heads",
    "(of deltanet) scan",
    "(of deltanet) norm, output",
];
/// the parts that are inside another (not in the total)
const SUB_PARTS: usize = 9;

/// The token id of row i of a drafter head on the ranges (first id, ids) of the stored head, or of the whole head (None)
fn draft_id(vocab: Option<&[(usize, usize)]>, mut i: usize) -> u32 {
    let Some(rs) = vocab else { return i as u32 };
    for &(a, n) in rs {
        if i < n {
            return (a + i) as u32;
        }
        i -= n;
    }
    // (past the part: not a row of it - the last id, never drafted in practice)
    rs.last().map_or(i as u32, |&(a, n)| (a + n - 1) as u32)
}

/// Whether `id` is in the ranges (first id, ids)
fn in_part(rs: &[(usize, usize)], id: u32) -> bool {
    let id = id as usize;
    rs.iter().any(|&(a, n)| id >= a && id < a + n)
}

/// The ranges [0, nl), [cjk.0, cjk.0 + cjk.1) and [sp, vocab) sorted and merged (empty ones dropped)
fn part_ranges(nl: usize, cjk: Option<(usize, usize)>, sp: usize, vocab: usize) -> Vec<(usize, usize)> {
    let mut r: Vec<(usize, usize)> = [(0, nl.min(vocab)), cjk.map_or((0, 0), |(a, n)| (a.min(vocab), n.min(vocab - a.min(vocab)))), (sp.min(vocab), vocab - sp.min(vocab))].into_iter().filter(|x| x.1 > 0).collect();
    r.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (a, n) in r {
        match out.last_mut() {
            Some(l) if a <= l.0 + l.1 => l.1 = l.1.max(a + n - l.0),
            _ => out.push((a, n)),
        }
    }
    out
}

/// The first id of the vocabulary's CJK block: the first token holding a CJK ideograph from which 200 of the next 256
/// tokens hold non-ASCII bytes (Qwen's: ~95,700, the single characters and then their merges, most frequent first)
fn cjk_block(pieces: &[Vec<u8>]) -> Option<usize> {
    let ideo = |b: &[u8]| String::from_utf8_lossy(b).chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
    let wide = |b: &[u8]| b.iter().any(|x| *x >= 0x80);
    (0..pieces.len().saturating_sub(256)).find(|&i| ideo(&pieces[i]) && pieces[i..i + 256].iter().filter(|p| wide(p)).count() >= 200)
}

/// The parts of a drafting step NS_Q4_MTP_PROF times
const MPROF: [&str; 7] = ["draft inputs (host)", "draft (GPU, to its read)", "verify inputs (host)", "verify (GPU, to the logits' read)", "sampling", "rollback", "the whole step"];

/// The arena a pass of `chunk` rows needs: ~0.3 MB a row of activations and scratch, and the scores of a row group
fn arena_bytes(chunk: usize) -> usize {
    chunk * (320 << 10) + (400 << 20)
}

/// The host bytes of the K / V rows of `cap` cells in all the QSA layers, and the VRAM the pooled keys and the fixed states take
fn kv_bytes(g: &Geometry, cap: usize, nc: usize) -> usize {
    nc * cap * g.n_head_kv * g.head_dim * 2 * 2
}
fn fixed_bytes(g: &Geometry, cap: usize, nc: usize, snaps: usize) -> usize {
    // (nc past the QSA layers: the MTP block's cache; the DeltaNet snapshots a verify pass keeps: one a draft)
    let per_gdn = g.gdn_v * g.gdn_d * g.gdn_d * 4 + (g.gdn_conv - 1) * g.conv_dim() * 4;
    let gdn = (g.n_layer - g.n_qsa()) * per_gdn * (1 + snaps);
    let pooled = nc * ((cap / g.kpool + 2) * g.idx_dim * 2 + g.kpool * g.idx_dim * 4);
    gdn + pooled + (g.ple_conv - 1) * g.ple_ngram * g.hc * g.n_embd * 4
}

/// What a session whose K / V does not fit VRAM (`cap` cells) leaves of the card beside the spare: `floor`
/// (NS_Q4_KV_RESERVE_GIB), or - when the load's plan (`planned` cells: LoadOptions.kv, every session the server makes)
/// has cells no live session holds (`made`) besides this one's - what they need as one more session (`need`: its bytes for
/// that many cells) and RESERVE_SLACK, the larger, when that fits the card's `room` beside this session's states (a rest
/// that would not fit VRAM anyway - a second 1M session - is not worth this one's VRAM tier). Below 256 cells the rest is
/// the plan's per-session pool rows: none
fn kv_reserve(planned: usize, made: usize, cap: usize, floor: usize, room: usize, need: impl Fn(usize) -> usize) -> usize {
    let rest = planned.saturating_sub(made + cap);
    if rest < 256 {
        return floor;
    }
    let n = need(rest) + RESERVE_SLACK;
    if n <= room { floor.max(n) } else { floor }
}

/// kv_reserve's margin over the rest's bytes (the driver's rounding of the allocations)
const RESERVE_SLACK: usize = 128 << 20;

impl<'g> Qwen4<'g> {
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Qwen4<'g>> {
        let t0 = std::time::Instant::now();
        let g = Geometry::from_gguf(f).map_err(|x| e(x.0))?;
        g.check(f).map_err(|x| e(x.0))?;
        let k = ffi::api()?;
        let gpu = gpus.first().ok_or_else(|| e("no GPU"))?.clone();
        if gpus.len() > 1 {
            log(format!("qwen4 runs on one card: GPU {} ({}); the other{} unused", gpu.index, gpu.name, if gpus.len() > 2 { "s are" } else { " is" }));
        }
        let chunk = env_f64("NS_Q4_CHUNK").map_or(2048, |v| v as usize).clamp(8, 8192);
        let spare = (env_f64("NS_Q4_SPARE_GIB").unwrap_or(1.9).max(1.6) * GIB as f64) as usize;
        let ctx_wanted = if o.kv.0 > 0 { o.kv.0 } else { 32768 };
        let (total, free) = gpu.memory()?;
        log(format!("{}: {:.1} GiB{}", gpu.name, gib(total as usize), free.map_or(String::new(), |x| format!(", {:.1} GiB free", gib(x as usize)))));
        // the weights that go to the card: everything but the engram table and the token embedding (read from the file)
        let weights: u64 = f.tensors.iter().filter(|t| !t.name.starts_with("per_layer_token_embd") && !t.name.starts_with("token_embd") && !t.name.contains("blk.40.")).map(|t| t.bytes).sum();
        let arena_n = arena_bytes(chunk);
        let need = weights as usize + arena_n + fixed_bytes(&g, ctx_wanted, g.n_qsa(), 0) + spare;
        if need > total as usize || free.is_some_and(|x| need > x as usize) {
            return Err(nextsycl_core::Error::no_room(format!("qwen4: the weights ({:.2} GiB), the arena ({:.2} GiB) and the {:.1} GiB spare need {:.2} GiB; the card has {:.2} GiB{}",
                gib(weights as usize), gib(arena_n), gib(spare), gib(need), gib(total as usize), free.map_or(String::new(), |x| format!(" ({:.2} free)", gib(x as usize))))));
        }
        let mut bytes = 0u64;
        let n = g.n_embd;
        let exact = env_str("NS_Q4_EXACT").is_some_and(|v| v != "0");
        // a Basalt pack (pack.rs): its own loader, and its silo's products (None: another file, or the plain path)
        let is_pack = pack::is_pack(f);
        let pk = if is_pack && !exact { pack::silo_on(log) } else { None };
        let mut layers = Vec::with_capacity(g.n_layer);
        for l in 0..g.n_layer {
            layers.push(if is_pack { pack::load_layer(f, &gpu, &g, l, pk, &mut bytes)? } else { load_layer(f, &gpu, &g, l, !g.is_gdn(l), &mut bytes)? });
            if l % 8 == 7 {
                log(format!("loaded {} layers, {:.1} GiB, {:.0} s", l + 1, gib(bytes as usize), t0.elapsed().as_secs_f64()));
            }
        }
        let (head, output) = if is_pack {
            pack::load_head(f, &gpu, &g, pk, &mut bytes)?
        } else {
            let head = Hc {
                down_inject: load_mat(f, &gpu, "output_hc_down.weight", &mut bytes)?,
                inj: None,
                up: load_mat(f, &gpu, "output_hc_up.weight", &mut bytes)?,
                norm: load_f32(f, &gpu, "output_hc_norm.weight", g.hc * n, &mut bytes)?,
                inject: false,
            };
            (head, load_mat(f, &gpu, "output.weight", &mut bytes)?)
        };
        let mtp = if is_pack {
            if env_str("NS_Q4_MTP").is_some_and(|v| v != "0") { pack::load_mtp(f, &gpu, &g, pk, &mut bytes)? } else { None }
        } else if env_str("NS_Q4_MTP").is_some_and(|v| v != "0") && f.tensor(&format!("blk.{}.nextn.eh_proj.weight", g.n_layer)).is_some() {
            let l = g.n_layer;
            let p = |s: &str| format!("blk.{l}.{s}");
            let layer = load_layer(f, &gpu, &g, l, true, &mut bytes)?;
            Some(Mtp {
                layer,
                eh: load_mat(f, &gpu, &p("nextn.eh_proj.weight"), &mut bytes)?,
                enorm: load_f32(f, &gpu, &p("nextn.enorm.weight"), n, &mut bytes)?,
                hnorm: load_f32(f, &gpu, &p("nextn.hnorm.weight"), g.hc * n, &mut bytes)?,
                head: Hc {
                    down_inject: load_mat(f, &gpu, &p("nextn.hc_head_down.weight"), &mut bytes)?,
                    inj: None,
                    up: load_mat(f, &gpu, &p("nextn.hc_head_up.weight"), &mut bytes)?,
                    norm: load_f32(f, &gpu, &p("nextn.hc_head_norm.weight"), g.hc * n, &mut bytes)?,
                    inject: false,
                },
            })
        } else {
            None
        };
        if mtp.is_some() {
            log(format!("NS_Q4_MTP: the MTP block (blk.{}) drafts a step's tokens", g.n_layer));
        }
        let embd = tensor(f, "token_embd.weight")?.clone();
        let embd_levels = match embd.ty {
            // (a pack's: decoded without levels, `embed`)
            GType::Q8_0 => [0.0; 16],
            ty => ple::levels(ty).ok_or_else(|| e(format!("token_embd.weight: {} rows; this engine reads IQ4_NL, Q4_0 or Q8_0", ty.name())))?,
        };
        let table = ple::Table::open(&g, f)?;
        let arena = Arena::new(&gpu, arena_n)?;
        gpu.sync()?;
        let mmvq_experts = layers.iter().all(|l| [&l.moe.gate, &l.moe.up, &l.moe.down].iter().all(|x| x.cols.is_multiple_of(256) && Self::mmvq_type_ok(k, x.ty)));
        let dflash = match env_str("NS_Q4_DFLASH").filter(|v| !v.is_empty() && v != "0") {
            Some(path) if k.silo.as_ref().is_some_and(|s| s.dflash.is_some()) => {
                let row = n / 32 * 18;
                let embed = |t: u32| -> Result<Vec<f32>> {
                    let mut buf = vec![0u8; row];
                    f.read_into(&embd, t as u64 * row as u64, &mut buf).map_err(|x| e(x.0))?;
                    let mut out = vec![0f32; n];
                    ple::decode_row(&embd_levels, &buf, &mut out);
                    Ok(out)
                };
                let d = Dflash::load(std::path::Path::new(&path), &gpu, n, chunk, &embed)?;
                bytes += d.bytes;
                log(format!("NS_Q4_DFLASH: the DFlash2 drafter ({:.2} GiB; taps after layers {:?}; {} guesses a step{})", gib(d.bytes as usize), d.taps, d.drafts, if env_str("NS_Q4_DFLASH_CAUSAL").is_some_and(|v| v != "0") { ", causal block" } else { "" }));
                Some(d)
            }
            Some(_) => return Err(e("NS_Q4_DFLASH: the silo has no DFlash2 kernels")),
            None => None,
        };
        // the vision tower: its file's settings and learned positions here, its weights read a layer at a time when a picture
        // comes (into the prompt arena, which bounds a picture's patches); not beside the DFlash2 drafter (its context rows
        // take no pictures)
        let vision = match vision::sidecar(&f.paths[0]).filter(|_| dflash.is_none()) {
            Some(path) => {
                let room = arena_n.saturating_sub(vit::VIT_FIXED) / vit::VIT_PER_PATCH / 4;
                let most = vision::max_tokens().min(room);
                match vision::Vision::open(&path, f, g.n_embd, most) {
                    Ok(v) => {
                        log(format!("the vision tower {} ({} blocks of {}; pictures of up to {most} positions)", path.display(), v.cfg.layers, v.cfg.dim));
                        Some(v)
                    }
                    Err(x) => {
                        log(format!("the vision file {} is not read ({}): no pictures", path.display(), x.0));
                        None
                    }
                }
            }
            None => None,
        };
        let committed = Arc::new(AtomicUsize::new(bytes as usize + arena_n));
        let vit_res = Arc::new(vit::VitRes::default());
        if vision.is_some() {
            Self::vit_watch(vit_res.clone(), gpu.clone(), committed.clone());
        }
        let load_seconds = t0.elapsed().as_secs_f64();
        let kv_mode = env_str("NS_Q4_KV").unwrap_or_else(|| "auto".to_string());
        let idx_round = env_str("NS_Q4_IDX_ROUND").is_none_or(|v| v != "0");
        // SAFETY: plain query.
        let split_ok = k.silo.as_ref().is_some_and(|s| unsafe { (s.sattn_split_supported)(g.head_dim as i64, g.n_head as i64, g.n_head_kv as i64) } != 0);
        // (64 on every card: the B65 decodes ~5% faster with 128 - tg 57-58 against 53-55 at 8K - but the parts' merge order
        // flips a near tie of its long-prompt check at token 12, so 128 stays an option there; the B70 is fastest at 64)
        let split_part = if split_ok { env_f64("NS_Q4_SATTN_PART").map_or(64, |v| v as usize) } else { 0 };
        let split_part = if split_part > 0 { split_part.max(4) } else { 0 };
        // SAFETY: plain queries.
        let silo_experts = env_str("NS_Q4_SILO_EXPERTS").is_none_or(|v| v != "0")
            && k.silo.as_ref().is_some_and(|s| layers.iter().all(|l| [&l.moe.gate, &l.moe.up, &l.moe.down].iter().all(|x| unsafe { (s.experts_supported)(x.ty.code() as i32, x.cols as i64) } != 0)));
        // SAFETY: plain queries.
        let gmoe = env_str("NS_Q4_GMOE").is_none_or(|v| v != "0")
            && k.silo.as_ref().and_then(|s| s.pmoe.as_ref()).is_some_and(|pm| {
                layers.iter().all(|l| [(&l.moe.gate, g.ff_exp), (&l.moe.up, g.ff_exp), (&l.moe.down, n)].iter().all(|(x, rows)| unsafe { (pm.supported)(x.ty.code() as i32, x.cols as i64, *rows as i64) } != 0))
            });
        // SAFETY: plain query.
        let xattn = env_str("NS_Q4_XATTN").is_none_or(|v| v != "0")
            && k.silo.as_ref().and_then(|s| s.xattn).is_some_and(|(sup, _)| unsafe { sup(g.head_dim as i64, g.n_head as i64, g.n_head_kv as i64) } != 0);
        // the fused decode path: the silo's kernels, every decode product an mmvq (types and widths), the decode experts on the card
        let mm_ok = |m: &Mat| m.cols.is_multiple_of(256) && Self::mmvq_type_ok(k, m.ty);
        let fuse = env_str("NS_Q4_FUSE").is_none_or(|v| v != "0")
            && !exact
            && silo_experts
            && mmvq_experts
            && g.n_embd.is_multiple_of(256)
            && g.ff_exp.is_multiple_of(256)
            && g.ff_shared.is_multiple_of(256)
            && k.silo.as_ref().is_some_and(|s| s.fuse.is_some())
            && layers.iter().all(|l| {
                let mix = match &l.mix {
                    Mixer::Gdn(a) => [&a.qkv, &a.z, &a.beta, &a.alpha, &a.out].iter().all(|m| mm_ok(m)) && g.gdn_d == 128,
                    Mixer::Qsa(a) => [&a.q, &a.k, &a.v, &a.o].iter().all(|m| mm_ok(m)),
                };
                mix && [&l.hc_attn, &l.hc_ffn].iter().all(|h| mm_ok(&h.down_inject) && mm_ok(&h.up) && h.inject) && [&l.moe.sh_gate, &l.moe.sh_up, &l.moe.sh_down].iter().all(|m| mm_ok(m))
            });
        // (a pack: its silo's products and experts by the card's ids, the qwen4 silo's other fused kernels)
        let pk_dec = pk.is_some() && g.n_embd.is_multiple_of(256) && k.silo.as_ref().is_some_and(|s| s.fuse.is_some());
        let fuse = fuse || (pk_dec && env_str("NS_Q4_FUSE").is_none_or(|v| v != "0"));
        let (silo_experts, mmvq_experts) = (silo_experts || pk_dec, mmvq_experts || pk_dec);
        // (NS_Q4_MOE_STATS reads the experts back a layer: no recorded passes)
        let graphs = env_str("NS_Q4_GRAPHS").is_none_or(|v| v != "0") && env_str("NS_Q4_MOE_STATS").is_none() && env_str("NS_Q4_WIDE_VERIFY").is_none() && env_str("NS_Q4_PICK_STATS").is_none_or(|v| v == "0") && silo_experts && mmvq_experts && split_part > 0 && k.silo.as_ref().is_some_and(|s| s.gdec.is_some());
        let mtp_graphs = graphs && (mtp.is_some() || dflash.is_some()) && env_str("NS_Q4_MTP_GRAPHS").is_none_or(|v| v != "0") && k.silo.as_ref().is_some_and(|s| s.argmax.is_some());
        let mtp_drafts = env_f64("NS_Q4_MTP_DRAFTS").map_or(1, |v| v as usize).clamp(1, MTP_MAX);
        let nl = env_f64("NS_Q4_MTP_VOCAB").map_or(MTP_VOCAB, |v| v as usize);
        let cjk_n = env_f64("NS_Q4_MTP_VOCAB_CJK").map_or(MTP_VOCAB_CJK, |v| v as usize);
        let mtp_vocab = match (nl, &mtp) {
            (0, _) | (_, None) => None,
            (nl, Some(_)) => {
                // the control / special tokens: the vocabulary's tail past its last normal token (type 1)
                let types: Vec<u64> = f.meta("tokenizer.ggml.token_type").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_u64().unwrap_or(1)).collect()).unwrap_or_default();
                let sp = if types.len() == g.n_vocab { types.iter().rposition(|t| *t == 1).map_or(g.n_vocab, |i| i + 1) } else { g.n_vocab };
                let cjk = if cjk_n > 0 {
                    let tk = nextsycl_tok::Tokenizer::from_gguf(f).map_err(e)?;
                    let pieces: Vec<Vec<u8>> = (0..g.n_vocab as u32).map(|i| tk.decode_bytes(&[i])).collect();
                    cjk_block(&pieces).map(|a| (a, cjk_n))
                } else {
                    None
                };
                let mut r = part_ranges(nl, cjk, sp, g.n_vocab);
                if is_pack {
                    // (a pack's head is in groups of 16 rows)
                    r = pack::whole_groups(&r, g.n_vocab);
                }
                let rows: usize = r.iter().map(|x| x.1).sum();
                (rows < g.n_vocab).then(|| {
                    log(format!("NS_Q4_MTP_VOCAB: the drafter's head on {rows} of {} rows (ids below {nl}{}, the {} control tokens); a session past {:.0}% of its tokens outside drafts with the whole head",
                                g.n_vocab, cjk.map_or(String::new(), |(a, n)| format!(", the CJK block's first {n} from {a}")), g.n_vocab - sp, 100.0 * env_f64("NS_Q4_MTP_VOCAB_FALLBACK").unwrap_or(0.1)));
                    r
                })
            }
        };
        if mtp.is_some() && mtp_drafts > 1 {
            log(format!("NS_Q4_MTP_DRAFTS: {mtp_drafts} chained drafts a step, one verify pass of {} rows", mtp_drafts + 1));
        }
        // copy drafts: the drafter's verify machinery (its states kept a row) with wide passes, the decode graphs' kernels
        let echo_rows = if echo_on() && mtp.is_some() && silo_experts && split_part > 0 && fuse {
            env_f64("NS_Q4_ECHO_ROWS").map_or(WIDE_MAX, |v| v as usize).min(IO_ROWS)
        } else {
            0
        };
        if echo_rows > 1 {
            log(format!("NS_Q4_ECHO: copy drafts from the conversation, verify passes of up to {echo_rows} rows (past 8 rows the few-row launches 8 rows at a time)"));
        }
        let graph_io = if graphs {
            let heads = g.ple_heads() * g.ple_dim;
            let rows = if mtp.is_some() || dflash.is_some() { IO_ROWS } else { 1 };
            Some(GraphIo {
                picks: DevBuf::new(&gpu, IO_ROWS * 8)?,
                emb: DevBuf::new(&gpu, rows * n * 4)?,
                ple: DevBuf::new(&gpu, rows * heads * 4)?,
                pos: DevBuf::new(&gpu, IO_ROWS * 8)?,
                pos3: DevBuf::new(&gpu, IO_ROWS * 12)?,
                logits: DevBuf::new(&gpu, rows * g.n_vocab * 4)?,
                draft: DevBuf::new(&gpu, 8)?,
            })
        } else {
            None
        };
        log(format!("silo: {}{}{}{}{}{}{}", if fuse { "decode kernels fused; " } else { "" }, if graphs { "decode passes as graphs; " } else { "" }, if mtp_graphs { "MTP draft + verify passes as graphs; " } else { "" }, if xattn { "prompt attention on XMX; " } else { "" }, if gmoe { "prompt experts grouped (XMX); " } else { "" }, if silo_experts { "decode experts on the card's ids; " } else { "" }, match (&k.silo, split_part) {
            (None, _) => "none (the engine's own kernels)".to_string(),
            (Some(_), 0) => "loaded; split attention off".to_string(),
            (Some(_), p) => format!("loaded; decode attention split in parts of {p} cells"),
        }));
        if exact {
            log("NS_Q4_EXACT: every product in float32 (the parity path; slow)".to_string());
        }
        log(format!("{:.2} GiB on the card in {:.1} s; prompt passes of {chunk} rows (arena {:.2} GiB); K / V rows: {kv_mode}; fast decode experts: {mmvq_experts}", gib(bytes as usize), load_seconds, gib(arena_n)));
        let nc = g.n_qsa() + usize::from(mtp.is_some());
        let (dev_kv, host_kv) = (kv_bytes(&g, ctx_wanted, nc), kv_bytes(&g, ctx_wanted, nc));
        log(format!("plan for {ctx_wanted} cells: K / V {:.2} GiB (VRAM or pinned host), pooled keys + states {:.2} GiB on the card; after the weights and the arena {:.2} GiB of the card are left, {:.1} GiB of it spare",
                    gib(dev_kv.max(host_kv)), gib(fixed_bytes(&g, ctx_wanted, nc, if mtp.is_some() { mtp_drafts } else { 0 })), gib((total as usize).saturating_sub(bytes as usize + arena_n)), gib(spare)));
        Ok(Qwen4 {
            f,
            g,
            k,
            gpu,
            layers,
            head,
            output,
            embd,
            embd_levels,
            table,
            arena,
            work: Mutex::new(()),
            chunk,
            load_seconds,
            load_bytes: bytes,
            committed,
            cells: Arc::new(AtomicUsize::new(0)),
            spare,
            kv_mode,
            mmvq_experts,
            ctx_wanted,
            exact,
            pk,
            pack_phc: env_str("NS_Q4N_PHC").is_none_or(|v| v != "0"),
            pack_a8: env_str("NS_Q4N_A8").is_some_and(|v| v == "1"),
            idx_round,
            profile: env_str("NS_Q4_PROFILE").filter(|v| v != "0" && v != "host").map(|_| Mutex::new([(0.0, 0); PARTS.len()])),
            host_prof: env_str("NS_Q4_PROFILE").filter(|v| v == "host").map(|_| Mutex::new((0.0, 0.0, 0))),
            gprof: env_str("NS_Q4_PROFILE").filter(|v| v == "gpu").map(|_| Mutex::new(GProf::default())),
            gctx: Mutex::new((GK_PASS, 1)),
            prof_span: env_f64("NS_Q4_PROFILE_SPAN").map_or(0, |v| v as usize),
            moe_stats: env_str("NS_Q4_MOE_STATS").filter(|v| v != "0").map(|_| Mutex::new(HashMap::new())),
            pick_stats: env_str("NS_Q4_PICK_STATS").filter(|v| v != "0").map(|_| Mutex::new(PickStats::default())),
            split_part,
            moe_union: env_str("NS_Q4_MOE_UNION").is_some_and(|v| v != "0"),
            q6_pair: env_str("NS_Q4_Q6_PAIR").is_none_or(|v| v != "0"),
            sattn_heads: env_f64("NS_Q4_SATTN_HEADS").map_or(SATTN_HEADS, |v| v as usize).clamp(1, 8).next_power_of_two().min(8),
            silo_experts,
            gmoe,
            silo_route: env_str("NS_Q4_SILO_ROUTE").is_none_or(|v| v != "0"),
            idx_tiled: env_str("NS_Q4_IDX_TILED").is_none_or(|v| v != "0"),
            fuse,
            xattn_rb: env_str("NS_Q4_XATTN_RB").is_none_or(|v| v != "0"),
            silo_topk: env_str("NS_Q4_TOPK").is_none_or(|v| v != "0"),
            idx_dec: env_f64("NS_Q4_IDX_DEC").map_or(4, |v| v as usize),
            idx_dec_p: env_f64("NS_Q4_IDX_DEC_P").map_or(0, |v| v as usize),
            idx_tiled2: env_str("NS_Q4_IDX_TILED2").is_none_or(|v| v != "0"),
            topk_dec: env_str("NS_Q4_TOPK_DEC").is_none_or(|v| v != "0"),
            topk_dec_min: env_f64("NS_Q4_TOPK_DEC_MIN").map_or(TOPK_DEC_MIN, |v| v as usize),
            dcache: env_str("NS_Q4_KV_DCACHE").is_none_or(|v| v != "0"),
            xattn,
            graphs,
            vision,
            vit_res,
            mtp,
            dflash,
            mtp_count: Mutex::new((0, 0, 0)),
            few_max: AtomicUsize::new(FEW),
            echo_rows,
            copy_ratio: Mutex::new((1.0, 0)),
            dev_ratio: Mutex::new(1.0),
            echo_count: Mutex::new((0, 0, 0)),
            steplog: env_str("NS_Q4_STEPLOG").and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new),
            wide_prods: env_f64("NS_Q4_WIDE_PROD").map_or(1, |v| v as usize),
            wide_union: env_f64("NS_Q4_MOE_UNION_W").map_or(16, |v| if v == 1.0 { FEW + 1 } else { v as usize }),
            wide_verify: env_str("NS_Q4_WIDE_VERIFY").is_some_and(|v| v != "0"),
            mtp_from: env_f64("NS_Q4_MTP_FROM").map_or(0, |v| v as usize),
            mtp_stop: MtpStop::from_env(),
            mtp_drafts,
            mtp_vocab,
            vocab_fallback: env_f64("NS_Q4_MTP_VOCAB_FALLBACK").unwrap_or(0.1),
            mtp_pipe: env_str("NS_Q4_MTP_PIPE").is_none_or(|v| v != "0"),
            mtp_prof: env_str("NS_Q4_MTP_PROF").filter(|v| v != "0").map(|_| Mutex::new([0.0; MPROF.len() + 1])),
            graphs_from: env_f64("NS_Q4_GRAPHS_FROM").map_or(0, |v| v as usize),
            graph_io,
            mtp_graphs,
            graph_map: Mutex::new(HashMap::new()),
            graphs_off: AtomicBool::new(false),
            graph_tick: AtomicU64::new(0),
            graph_count: Mutex::new((0, 0)),
            next_session: AtomicU64::new(1),
            tiers: k.silo.is_some() && env_str("NS_Q4_KV_TIERS").is_none_or(|v| v != "0"),
            stage_mib: env_f64("NS_Q4_KV_STAGE_MIB").map_or(STAGE_MIB, |v| v.max(0.0) as usize),
            host_copy: env_str("NS_Q4_KV_HOST_COPY").is_none_or(|v| v != "0"),
            last_tiers: Mutex::new((0, 0)),
        })
    }

    /// `f` timed as part `part` of the profile (a sync before and after) when profiling, else just run
    fn timed<T>(&self, part: usize, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let Some(p) = &self.profile else { return f() };
        if self.gprof.is_some() {
            let a = self.stamp()?;
            let r = f()?;
            let b = self.stamp()?;
            self.gnote(part, a, b);
            return Ok(r);
        }
        self.gpu.sync()?;
        let t0 = std::time::Instant::now();
        let r = f()?;
        self.gpu.sync()?;
        let mut p = p.lock().unwrap();
        p[part].0 += t0.elapsed().as_secs_f64();
        p[part].1 += 1;
        Ok(r)
    }

    /// When profiling: the time since the last lap (a sync first) into part `part` (none past the parts: the start)
    fn lap(&self, part: usize, t0: &mut Option<Mark>) -> Result<()> {
        let Some(p) = &self.profile else { return Ok(()) };
        if self.gprof.is_some() {
            let now = self.stamp()?;
            if let (Some(Mark::Gpu(a)), true) = (*t0, part < PARTS.len()) {
                self.gnote(part, a, now);
            }
            *t0 = Some(Mark::Gpu(now));
            return Ok(());
        }
        self.gpu.sync()?;
        let now = std::time::Instant::now();
        if let (Some(Mark::Host(s)), true) = (*t0, part < PARTS.len()) {
            let mut p = p.lock().unwrap();
            p[part].0 += (now - s).as_secs_f64();
            p[part].1 += 1;
        }
        *t0 = Some(Mark::Host(now));
        Ok(())
    }

    /// A device timestamp after the work queued so far (NS_Q4_PROFILE=gpu): its ticket
    fn stamp(&self) -> Result<i64> {
        let api = nextsycl_core::api()?;
        let mut t = 0i64;
        // SAFETY: t is a valid out pointer.
        ffi::check(unsafe { (api.stamp)(self.raw(), &mut t) }, "stamp")?;
        Ok(t)
    }

    /// Part `part` of the pass being queued ran between stamps a and b (NS_Q4_PROFILE=gpu)
    fn gnote(&self, part: usize, a: i64, b: i64) {
        if let Some(g) = &self.gprof {
            let (k, t) = *self.gctx.lock().unwrap();
            g.lock().unwrap().pend.push((k, t, part, a, b));
        }
    }

    /// The gpu profile's key of a pass of t rows at p0: t, or with NS_Q4_PROFILE_SPAN a prompt pass's bucket above PSPAN_KEY
    fn prof_key(&self, t: usize, p0: usize) -> usize {
        if self.prof_span > 0 && t > 8 { t + PSPAN_KEY * (p0 / self.prof_span + 1) } else { t }
    }

    /// Sets the kind and rows of the pass being queued (NS_Q4_PROFILE=gpu); returns the one before
    fn gset(&self, kind: u8, t: usize) -> (u8, usize) {
        std::mem::replace(&mut *self.gctx.lock().unwrap(), (kind, t))
    }

    /// The stamps queued so far read (they are waited for) into the means (NS_Q4_PROFILE=gpu)
    fn gread(&self) -> Result<()> {
        let Some(g) = &self.gprof else { return Ok(()) };
        let api = nextsycl_core::api()?;
        let mut g = g.lock().unwrap();
        let pend = std::mem::take(&mut g.pend);
        for (k, t, part, a, b) in pend {
            let mut ns = 0f64;
            // SAFETY: two tickets of this GPU's queue; ns a valid out pointer.
            ffi::check(unsafe { (api.elapsed)(self.raw(), a, b, &mut ns) }, "elapsed")?;
            let x = g.acc.entry((k, t, part)).or_insert((0.0, 0));
            x.0 += ns * 1e-9;
            x.1 += 1;
        }
        Ok(())
    }

    fn mmvq_type_ok(k: &ffi::Api, ty: GType) -> bool {
        // SAFETY: plain query.
        ty != GType::F32 && unsafe { (k.mmvq_supported)(ty.code() as i32) } != 0
    }

    fn raw(&self) -> ffi::Gpu {
        self.gpu.raw()
    }

    pub fn gpu_info(&self) -> Vec<GpuInfo> {
        let (total, free) = self.gpu.memory().unwrap_or((0, None));
        vec![GpuInfo { index: self.gpu.index, name: self.gpu.name.clone(), pci: None, total, free, layers: (0, self.g.n_layer as u64), expert_slots: 0, host_slots: 0 }]
    }

    pub fn profile_lines(&self, _tokens: usize) -> Vec<String> {
        // what the driver reports free now (sysman), and the host's MemAvailable: the measured figures for the card
        let free = self.gpu.memory().ok().and_then(|(_, f)| f).map_or("?".to_string(), |f| format!("{:.2}", gib(f as usize)));
        let rss = std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok()))
            .unwrap_or(0)
            * 1024;
        let (td, th) = *self.last_tiers.lock().unwrap();
        vec![format!("[arena: {:.2} GiB, its most used {:.2} GiB, {} requests past it; committed {:.2} GiB of VRAM; planned for {} cells; the last session's K / V: {td} cells in VRAM, {th} in pinned host memory; VRAM free now {free} GiB; process RSS {:.1} GiB; host MemAvailable {:.1} GiB]",
                     gib(self.arena.len()), gib(self.arena.peak.load(Relaxed)), self.arena.spills.load(Relaxed), gib(self.committed.load(Relaxed)), self.ctx_wanted, gib(rss), gib(mem_available()))]
        .into_iter()
        .chain((self.mtp.is_some() || self.dflash.is_some()).then(|| {
            let (d, a, st) = *self.mtp_count.lock().unwrap();
            format!("[mtp drafts: {a} of {d} accepted, {st} verify passes]")
        }))
        .chain((self.echo_rows > 1).then(|| {
            let (st, d, a) = *self.echo_count.lock().unwrap();
            format!("[copy drafts: {st} steps, {a} of {d} guesses accepted ({:.2} tokens a step); a copy step's time {:.2} x the table's, a drafter step's {:.2} x]",
                    (a + st) as f64 / st.max(1) as f64, self.copy_ratio.lock().unwrap().0, *self.dev_ratio.lock().unwrap())
        }))
        .chain(self.mtp_prof.as_ref().map(|p| {
            let p = p.lock().unwrap();
            let n = p[MPROF.len()].max(1.0);
            let parts: Vec<String> = MPROF.iter().zip(p.iter()).map(|(name, t)| format!("{name} {:.3} ms", 1e3 * t / n)).collect();
            format!("[mtp step profile, {} drafting steps, ms a step: {}]", p[MPROF.len()], parts.join("; "))
        }))
        .chain(self.graphs.then(|| {
            let (r, c) = *self.graph_count.lock().unwrap();
            format!("[decode graphs: {r} passes replayed, {c} recorded{}]", if self.graphs_off.load(Relaxed) { " (off: a recording failed)" } else { "" })
        }))
        .chain(self.host_prof.as_ref().map(|h| {
            let (q, w, n) = *h.lock().unwrap();
            let n1 = n.max(1) as f64;
            format!("[decode passes: {n}; host queueing {:.2} ms a pass, the pass {:.2} ms]", 1e3 * q / n1, 1e3 * w / n1)
        }))
        .chain(self.moe_stats.as_ref().map(|m| {
            let m = m.lock().unwrap();
            let mut v: Vec<String> = m.iter().map(|(t, (p, d, n))| format!("{t} rows: {p} pairs, {d} distinct experts ({:.1}% repeats) in {n} layers", 100.0 * (1.0 - *d as f64 / (*p).max(1) as f64))).collect();
            v.sort();
            format!("[routed experts of few-row passes: {}]", v.join("; "))
        }))
        .chain(self.pick_stats.as_ref().map(|m| {
            let m = m.lock().unwrap();
            let host: u64 = m.dist.iter().sum();
            let pct = |x: u64| 100.0 * x as f64 / host.max(1) as f64;
            let mut lo = 0;
            let mut d: Vec<String> = PICK_DIST.iter().enumerate().map(|(i, &hi)| { let s = format!("{}-{hi} {:.1}%", lo + 1, pct(m.dist[i])); lo = hi; s }).collect();
            d.push(format!(">{lo} {:.1}%", pct(m.dist[PICK_DIST.len()])));
            d.push(format!("never {:.1}%", pct(m.dist[PICK_DIST.len() + 1])));
            let w: Vec<String> = PICK_WIN.iter().zip(m.win.iter()).map(|(w, s)| format!("W{w} {:.0}", *s as f64 / m.rows.max(1) as f64)).collect();
            format!("[indexer picks of few-row passes: {} layer rows, {:.1} host pools a layer row ({:.1} VRAM); host picks last picked by the layer that many rows before: {}; host pools picked within the last W rows, a layer: {}]",
                    m.rows, host as f64 / m.rows.max(1) as f64, m.vram as f64 / m.rows.max(1) as f64, d.join(", "), w.join(", "))
        }))
        .chain(self.gprof.as_ref().map(|g| {
            let _ = self.gread();
            let g = g.lock().unwrap();
            let mut keys: Vec<(u8, usize)> = g.acc.keys().map(|k| (k.0, k.1)).collect();
            keys.sort();
            keys.dedup();
            let mut lines = Vec::new();
            for (k, t) in keys {
                let passes = g.acc.get(&(k, t, GP_WHOLE)).map_or(0, |x| x.1).max(1) as f64;
                let whole = g.acc.get(&(k, t, GP_WHOLE)).map_or(0.0, |x| x.0);
                let parts: Vec<String> = (0..GP_WHOLE)
                    .filter_map(|p| g.acc.get(&(k, t, p)).map(|x| format!("{} {:.3}", gpart_name(p), 1e3 * x.0 / passes)))
                    .collect();
                let at = match t / PSPAN_KEY {
                    0 => String::new(),
                    b => format!(" at {}..{}", (b - 1) * self.prof_span, b * self.prof_span),
                };
                lines.push(format!("{} t={}{at}: {passes} passes, {:.3} ms a pass; ms a pass: {}", ["pass", "draft", "mtp rows"][k as usize], t % PSPAN_KEY, 1e3 * whole / passes, parts.join("; ")));
            }
            format!("[gpu profile (device stamps, no syncs):\n  {}]", lines.join("\n  "))
        }))
        .chain(self.profile.as_ref().filter(|_| self.gprof.is_none()).map(|p| {
            let p = p.lock().unwrap();
            let total: f64 = p.iter().take(SUB_PARTS).map(|x| x.0).sum();
            let parts: Vec<String> = PARTS.iter().zip(p.iter()).map(|(n, (s, c))| format!("{n} {:.3} s ({:.1}%, {c} calls)", s, 100.0 * s / total.max(1e-9))).collect();
            format!("[profile, {total:.3} s timed: {}]", parts.join("; "))
        }))
        .collect()
    }

    // ---- sessions

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        // a session needs the room before the vision tower does: its weights leave the card
        self.vit_unload("a session needs the room");
        let g = &self.g;
        let cap = max_ctx.max(16);
        let nc = g.n_qsa() + usize::from(self.mtp.is_some());
        let kv = kv_bytes(g, cap, nc);
        let fixed = self.fixed_for(cap);
        let (total, free) = self.gpu.memory()?;
        let committed = self.committed.load(Relaxed);
        let fits = |extra: usize| committed + extra + self.spare <= total as usize && free.is_none_or(|x| extra + self.spare <= x as usize);
        if !fits(fixed) {
            return Err(nextsycl_core::Error::no_room(format!("a session of {cap} cells needs {:.2} GiB of states and pooled keys; {:.2} GiB of the card are left beside {:.1} GiB spare",
                gib(fixed), gib((total as usize).saturating_sub(committed)), gib(self.spare))));
        }
        let on_host = match self.kv_mode.as_str() {
            "dev" => false,
            "host" => true,
            _ => !fits(fixed + kv),
        };
        // a host-resident cache keeps its first cells in VRAM where they fit (the silo reads the two tiers): what the card
        // has beside the states, the spare and the reserve (kv_reserve: NS_Q4_KV_RESERVE_GIB, default 1, or what the rest of
        // the load's sessions need when that is more), whole pools, 4096 cells at least
        let per_cell = kv_bytes(g, 1, nc);
        // (NS_Q4_KV_DEV_CELLS=N: at most N cells in VRAM - a check of the two tiers on a short prompt, with NS_Q4_KV=host too)
        let most = env_f64("NS_Q4_KV_DEV_CELLS").map_or(usize::MAX, |v| v as usize);
        // (the stage of a prompt pass's host cells comes out of the VRAM tier's room: 256 MiB is ~12K cells of a 1M session's)
        let slot_bytes = 2 * g.n_head_kv * g.kpool * g.head_dim * 2;
        let stage_ok = on_host && self.tiers && self.stage_mib > 0 && self.xattn && self.xattn_rb && self.k.silo.as_ref().is_some_and(|x| x.kv_stage.is_some() && x.xattn_rb.is_some());
        let slots = if stage_ok { (self.stage_mib << 20) / slot_bytes } else { 0 };
        let dc_ok = slots > 0 && self.dcache && self.k.silo.as_ref().is_some_and(|x| x.dcache.is_some()) && self.split_part > 0 && self.sattn_heads < 8;
        let stage_bytes = if slots > 0 { slots * (slot_bytes + 4) + (cap / g.kpool + 2) * 4 + 256 } else { 0 }
            + if dc_ok { g.n_qsa() * ((cap / g.kpool + 2) * 4 + 256) + slots * 8 } else { 0 };
        // (the rest of the load's plan - LoadOptions.kv: the server's sessions' cells in all - that no live session holds yet:
        // the server's 32K session beside a 1M one. With the 1 GiB floor alone it landed wholly in pinned host memory once
        // round 11's room for wide passes grew its states past it: every pass of the server's later requests read K / V over
        // PCIe, B70 edit tg 258 -> 188)
        let floor = (env_f64("NS_Q4_KV_RESERVE_GIB").unwrap_or(1.0).max(0.0) * GIB as f64) as usize;
        let own_topk = self.topk_scr_bytes(cap).unwrap_or(0);
        let beside = fixed + own_topk + self.spare;
        let card_room = (total as usize).saturating_sub(committed + beside).min(free.map_or(usize::MAX, |x| (x as usize).saturating_sub(beside)));
        let reserve = kv_reserve(self.ctx_wanted, self.cells.load(Relaxed), cap, floor, card_room, |c| self.fixed_for(c) + kv_bytes(g, c, nc) + self.topk_scr_bytes(c).unwrap_or(0));
        let ndev = if on_host && self.tiers && (self.kv_mode != "host" || most < usize::MAX) {
            let room = card_room.saturating_sub(reserve + stage_bytes);
            let n = (room / per_cell).min(cap).min(most) / g.kpool * g.kpool;
            if n >= 4096.min(most) && n < cap { n } else { 0 }
        } else {
            0
        };
        let host_kv = kv_bytes(g, cap - ndev, nc);
        if on_host {
            let avail = mem_available();
            if host_kv + (8 << 30) > avail {
                return Err(nextsycl_core::Error::no_room(format!("a session of {cap} cells needs {:.2} GiB of pinned host memory for its K / V rows; {:.2} GiB are available (8 GiB kept)", gib(host_kv), gib(avail))));
            }
        } else if !fits(fixed + kv) {
            return Err(nextsycl_core::Error::no_room(format!("a session of {cap} cells needs {:.2} GiB of VRAM for its K / V rows beside the {:.2} GiB of states; the card has {:.2} GiB left (NS_Q4_KV=host)",
                gib(kv), gib(fixed), gib((total as usize).saturating_sub(committed + self.spare)))));
        }
        let zeros = |n: usize| -> Result<DevBuf> {
            let b = DevBuf::new(&self.gpu, n)?;
            b.fill(0)?;
            Ok(b)
        };
        let mut gdn = Vec::new();
        let mut qsa = Vec::new();
        let cell_bytes = g.n_head_kv * g.head_dim * 2;
        let per_kv = (cap - ndev) * cell_bytes;
        for l in 0..g.n_layer + usize::from(self.mtp.is_some()) {
            if l < g.n_layer && g.is_gdn(l) {
                gdn.push(GdnState { s: zeros(g.gdn_v * g.gdn_d * g.gdn_d * 4)?, conv: zeros((g.gdn_conv - 1) * g.conv_dim() * 4)? });
            } else {
                let (host, k, v) = if on_host {
                    let h = HostBuf::new(&self.gpu, 2 * per_kv)?;
                    let k = h.device_view(0, per_kv)?;
                    let v = h.device_view(per_kv, per_kv)?;
                    (Some(h), k, v)
                } else {
                    (None, DevBuf::new(&self.gpu, per_kv)?, DevBuf::new(&self.gpu, per_kv)?)
                };
                let dev = if ndev > 0 { Some((DevBuf::new(&self.gpu, ndev * cell_bytes)?, DevBuf::new(&self.gpu, ndev * cell_bytes)?)) } else { None };
                let vk = if l < g.n_layer && (self.mtp.is_some() || self.dflash.is_some()) { Some(DevBuf::new(&self.gpu, IO_ROWS * g.idx_dim * 4)?) } else { None };
                qsa.push(Cache { _host: host, k, v, dev, ndev, cap, pooled: DevBuf::new(&self.gpu, (cap / g.kpool + 2) * g.idx_dim * 2)?, ring: zeros(g.kpool * g.idx_dim * 4)?, vk });
            }
        }
        let ple_hist = zeros((g.ple_conv - 1) * g.ple_ngram * g.hc * g.n_embd * 4)?;
        let stage = if ndev > 0 && slots > 0 {
            let nmap = (cap - ndev) / g.kpool + 1;
            Some(Stage {
                k: DevBuf::new(&self.gpu, slots * slot_bytes / 2)?,
                v: DevBuf::new(&self.gpu, slots * slot_bytes / 2)?,
                map: DevBuf::new(&self.gpu, nmap * 4)?,
                list: DevBuf::new(&self.gpu, slots * 4)?,
                count: zeros(4)?,
                slots,
                nmap,
            })
        } else {
            None
        };
        let dc = match (&stage, dc_ok) {
            (Some(st), true) => {
                let per = st.slots / g.n_qsa();
                let layers = (0..g.n_qsa())
                    .map(|_| {
                        Ok(DcLayer { map: DevBuf::new(&self.gpu, st.nmap * 4)?, owner: DevBuf::new(&self.gpu, per * 4)?, stamp: DevBuf::new(&self.gpu, per * 4)?, state: DevBuf::new(&self.gpu, 16)? })
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(DcState { layers, per, dirty: true, hi: 0, on: false })
            }
            _ => None,
        };
        let topk_scr = match self.topk_scr_bytes(cap) {
            Some(n) => Some(zeros(n)?),
            None => None,
        };
        self.gpu.sync()?;
        let dev_bytes = fixed + topk_scr.as_ref().map_or(0, |b| b.len) + if on_host { kv_bytes(g, ndev, nc) } else { kv } + if stage.is_some() { stage_bytes } else { 0 };
        let tiers = if on_host { (ndev, cap - ndev) } else { (cap, 0) };
        *self.last_tiers.lock().unwrap() = tiers;
        eprintln!("[qwen4: a session of {cap} cells: K / V {} cells in VRAM, {} in pinned host memory{}]", tiers.0, tiers.1,
                  if on_host { format!(" ({:.2} GiB of the card left for the other sessions)", gib(reserve)) } else { String::new() });
        self.committed.fetch_add(dev_bytes, Relaxed);
        let id = self.next_session.fetch_add(1, Relaxed);
        let mtp = match self.mtp.is_some() || self.dflash.is_some() {
            true => {
                let hb = g.hc * g.n_embd * 4;
                let k = self.vmax();
                let snaps = gdn.iter().map(|st| Ok((DevBuf::new(&self.gpu, k * st.s.len)?, DevBuf::new(&self.gpu, k * st.conv.len)?))).collect::<Result<Vec<_>>>()?;
                let ring_back = DevBuf::new(&self.gpu, g.n_qsa() * g.kpool * g.idx_dim * 4)?;
                // (copy drafts: the room for wide verify passes)
                let wide_on = self.wide_rows() > k + 1;
                let wide = if wide_on {
                    gdn.iter()
                        .map(|st| {
                            Ok(WideGdn { pre_s: DevBuf::new(&self.gpu, st.s.len)?, pre_conv: DevBuf::new(&self.gpu, st.conv.len)?, scan: DevBuf::new(&self.gpu, WideScan::bytes(g.gdn_v, g.gdn_d))?,
                                         qkv: DevBuf::new(&self.gpu, IO_ROWS * g.conv_dim() * 4)? })
                        })
                        .collect::<Result<Vec<_>>>()?
                } else {
                    Vec::new()
                };
                let ple_rows = if wide_on { Some(DevBuf::new(&self.gpu, IO_ROWS * g.hc * g.n_embd * 4)?) } else { None };
                Some(MtpState { h: zeros(hb)?, hrows: zeros(IO_ROWS * hb)?, pos: 0, snaps, ple_back: DevBuf::new(&self.gpu, ple_hist.len)?, hchain: zeros(hb)?, ring_back, verify: false, before: None, wide, ple_rows })
            }
            false => None,
        };
        let df = self.dflash.as_ref().map(|d| d.state(&self.gpu)).transpose()?;
        self.gpu.sync()?;
        self.cells.fetch_add(cap, Relaxed);
        Ok(Session { id, pos: 0, max_ctx, cap, gdn, qsa, ple_hist, prev: [-1, -1], last_rows: 0, dev_bytes, committed: self.committed.clone(), cells: self.cells.clone(), mtp, seen: [0, 0], dprobs: Vec::new(), df,
                     spans: Vec::new(), stage, dc, topk_scr })
    }

    pub fn reset_session(&self, s: &mut Session) -> Result<()> {
        for st in &s.gdn {
            st.s.fill(0)?;
            st.conv.fill(0)?;
        }
        for c in &s.qsa {
            c.ring.fill(0)?;
        }
        s.ple_hist.fill(0)?;
        if let Some(dc) = s.dc.as_mut() {
            dc.dirty = true;
        }
        if let Some(m) = s.mtp.as_mut() {
            m.h.fill(0)?;
            m.pos = 0;
            m.verify = false;
            m.before = None;
        }
        self.gpu.sync()?;
        s.pos = 0;
        s.prev = [-1, -1];
        s.spans.clear();
        s.last_rows = 0;
        s.seen = [0, 0];
        if let Some(d) = s.df.as_mut() {
            d.hi = 0;
        }
        Ok(())
    }

    /// The cells [0, n) of each kv head (K: `v` false, V: true) from one cache to another, tier by tier
    fn copy_heads(&self, dst: &Cache, src: &Cache, n: usize, v: bool) -> Result<()> {
        let row = self.g.head_dim * 2;
        for (dk, dv, d0, dl) in dst.tiers() {
            for (sk, sv, s0, sl) in src.tiers() {
                let (a, b) = (d0.max(s0), (d0 + dl).min(s0 + sl).min(n));
                if a >= b {
                    continue;
                }
                let (db, sb) = if v { (dv, sv) } else { (dk, sk) };
                for h in 0..self.g.n_head_kv {
                    db.copy_within((h * dl + a - d0) * row, sb, (h * sl + a - s0) * row, (b - a) * row)?;
                }
            }
        }
        Ok(())
    }

    pub fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        if src.pos > dst.cap {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.cap)));
        }
        for (d, s) in dst.gdn.iter().zip(&src.gdn) {
            d.s.copy_within(0, &s.s, 0, s.s.len)?;
            d.conv.copy_within(0, &s.conv, 0, s.conv.len)?;
        }
        let pools = src.pos / self.g.kpool;
        for (d, s) in dst.qsa.iter().zip(&src.qsa) {
            self.copy_heads(d, s, src.pos, false)?;
            self.copy_heads(d, s, src.pos, true)?;
            if pools > 0 {
                d.pooled.copy_within(0, &s.pooled, 0, pools * self.g.idx_dim * 2)?;
            }
            d.ring.copy_within(0, &s.ring, 0, s.ring.len)?;
        }
        dst.ple_hist.copy_within(0, &src.ple_hist, 0, src.ple_hist.len)?;
        if let (Some(d), Some(sm)) = (dst.mtp.as_mut(), src.mtp.as_ref()) {
            d.h.copy_within(0, &sm.h, 0, sm.h.len)?;
            d.pos = sm.pos;
            d.verify = false;
            d.before = None;
        }
        self.gpu.sync()?;
        dst.pos = src.pos;
        dst.prev = src.prev;
        dst.spans = src.spans.clone();
        dst.last_rows = 0;
        dst.seen = src.seen;
        Ok(())
    }

    // ---- the products

    fn ar(&self) -> &Arena {
        &self.arena
    }

    fn quantize(&self, x: *const f32, n: usize, cols: usize) -> Result<DevBuf> {
        // SAFETY: plain size query.
        let bytes = unsafe { (self.k.q8_1_bytes)(cols as i64, n as i64) };
        let q = self.ar().bytes(bytes)?;
        // SAFETY: x holds n * cols floats (the callers'), q the blocks.
        ffi::check(unsafe { (self.k.quantize_q8_1)(self.raw(), x, q.ptr(), cols as i64, n as i64) }, "quantize_q8_1")?;
        Ok(q)
    }

    /// y [n, rows] = W . xq for n Q8_1 columns: the shared kernel takes 8 columns a launch, so a wide verify pass's columns
    /// go 8 at a time - a column's sums do not depend on the others (each its own accumulator, the same lanes and order)
    #[allow(clippy::too_many_arguments)]
    fn mmvq_at(&self, ty: GType, w: *const u8, xq: *const u8, cols: usize, rows: usize, n: usize, y: *mut f32) -> Result<()> {
        let cb = self.q8_bytes(cols, 1);
        // (a wide pass: the shared kernels' Q8_0 (>= 1,024 inputs) and Q6_K rows copied in the silo with 16 columns a launch -
        // the weights read once for twice the columns, each column's sums the same statements)
        let wide = self.wide_prod(n);
        let q80 = wide.and(self.fz(n)).filter(|_| self.wide_prods >= 2 && ty == GType::Q8_0 && cols >= 1024 && cols.is_multiple_of(32));
        let q6k = wide.filter(|_| self.wide_prods >= 1 && ty == GType::Q6K && cols.is_multiple_of(256));
        let (per, wide_on) = match (q80.is_some() || q6k.is_some(), wide) {
            (true, Some(x)) => (x.cols, true),
            _ => (FEW, false),
        };
        let launch = |y: *mut f32, per: usize, shared: bool| -> Result<()> {
            let mut j = 0;
            while j < n {
                let c = (n - j).min(per);
                // SAFETY: w is a device matrix of rows * cols values, xq the n quantized columns (cb bytes each), y n * rows floats (the callers' sizes).
                unsafe {
                    let (xj, yj) = (xq.add(j * cb), y.add(j * rows));
                    match (q80.filter(|_| !shared), q6k.filter(|_| !shared)) {
                        (Some(f), _) => {
                            let (wp, yp, rp) = ([w.cast::<std::ffi::c_void>()], [yj], [rows as i64]);
                            ffi::check((f.q80_multi)(self.raw(), 1, wp.as_ptr(), yp.as_ptr(), rp.as_ptr(), xj.cast(), cols as i64, c as i64), "q80_multi (wide)")?;
                        }
                        (None, Some(x)) => ffi::check((x.q6k_cols)(self.raw(), w.cast(), xj.cast(), yj, cols as i64, rows as i64, c as i64), "q6k_cols")?,
                        _ => ffi::check((self.k.mmvq)(self.raw(), ty.code() as i32, w.cast(), xj.cast(), yj, cols as i64, rows as i64, c as i64), "mmvq")?,
                    }
                }
                j += c;
            }
            Ok(())
        };
        launch(y, per, false)?;
        if wide_on && self.wide_verify {
            // (NS_Q4_WIDE_VERIFY, eager passes: the wide kernels again and the shared kernel 8 columns at a time into two
            // buffers, every output compared)
            let m = self.ar().mark();
            let (y2, y3) = (self.ar().f32(n * rows)?, self.ar().f32(n * rows)?);
            launch(y2.fp(), per, false)?;
            launch(y3.fp(), FEW, true)?;
            let (a, b) = (y2.to_f32()?, y3.to_f32()?);
            let bad = a.iter().zip(&b).take(n * rows).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            eprintln!("[wide verify: {} {rows} x {cols}, {n} columns: {bad} of {} outputs differ]", if q80.is_some() { "Q8_0" } else { "Q6_K" }, n * rows);
            self.ar().rewind(m);
        }
        Ok(())
    }

    /// The silo's wide products for a pass of `t` rows: a wide verify pass's (more than 8 rows), NS_Q4_WIDE_PROD
    fn wide_prod(&self, t: usize) -> Option<&ffi::Wide> {
        self.k.silo.as_ref().and_then(|x| x.wide.as_ref()).filter(|_| t > FEW && self.few(t))
    }

    /// y [t, rows] = x [t, cols] . W^T for the matrix of `rows` x `cols` stored values of type `ty` at `w`
    #[allow(clippy::too_many_arguments)]
    fn prod(&self, ty: GType, w: *const u8, rows: usize, cols: usize, x: *const f32, t: usize, y: *mut f32) -> Result<()> {
        let raw = self.raw();
        if ty == GType::F32 {
            // decode widths a row at a time: oneMKL picks its kernel by the row count, and a verify pass's rows must be the one-token passes' own
            let per = if self.few(t) { 1 } else { t };
            for r0 in (0..t).step_by(per) {
                // SAFETY: x holds t * cols floats, w rows * cols floats, y t * rows (the callers').
                let rc = unsafe { (self.k.gemm)(raw, per as i64, rows as i64, cols as i64, x.add(r0 * cols), cols as i64, w.cast(), y.add(r0 * rows), rows as i64, 0) };
                ffi::check(rc, "gemm")?;
            }
            return Ok(());
        }
        if self.exact {
            // the matrix a chunk of rows at a time expanded to float32, the float32 GEMM
            let row_bytes = ty.bytes(cols as u64).ok_or_else(|| e("row bytes"))? as usize;
            let chunk = ((64 << 20) / (cols * 4)).max(1);
            let m = self.ar().mark();
            let tmp = self.ar().f32(chunk.min(rows) * cols)?;
            let mut r0 = 0;
            while r0 < rows {
                let nr = chunk.min(rows - r0);
                // SAFETY: rows [r0, r0 + nr) are inside the matrix; tmp holds nr * cols floats; y has t * rows floats.
                unsafe {
                    ffi::check((self.k.dequant)(raw, ty.code() as i32, w.add(r0 * row_bytes).cast(), nr * cols, tmp.fp()), "dequant")?;
                    ffi::check((self.k.gemm)(raw, t as i64, nr as i64, cols as i64, x, cols as i64, tmp.fp().cast_const(), y.add(r0), rows as i64, 0), "gemm")?;
                }
                r0 += nr;
            }
            self.ar().rewind(m);
            return Ok(());
        }
        if self.few(t) && cols.is_multiple_of(256) && Self::mmvq_type_ok(self.k, ty) {
            let m = self.ar().mark();
            let xq = self.quantize(x, t, cols)?;
            self.mmvq_at(ty, w, xq.ptr().cast_const().cast(), cols, rows, t, y)?;
            self.ar().rewind(m);
            return Ok(());
        }
        // a prompt pass: the matrix a chunk of rows at a time and the activations as half, the half GEMM
        let row_bytes = ty.bytes(cols as u64).ok_or_else(|| e("row bytes"))? as usize;
        let chunk = ((48 << 20) / (cols * 2)).max(1);
        let m = self.ar().mark();
        let x16 = self.ar().bytes(t * cols * 2)?;
        let tmp = self.ar().bytes(chunk.min(rows) * cols * 2)?;
        // SAFETY: x holds t * cols floats, x16 as many halves.
        ffi::check(unsafe { (self.k.to_f16)(raw, x, x16.ptr().cast::<u16>(), (t * cols) as i64) }, "to_f16")?;
        let mut r0 = 0;
        while r0 < rows {
            let nr = chunk.min(rows - r0);
            // SAFETY: the byte range of rows [r0, r0 + nr) is inside the matrix; tmp holds nr * cols halves; y has t * rows floats.
            unsafe {
                let src = w.add(r0 * row_bytes);
                ffi::check((self.k.dequant_f16)(raw, ty.code() as i32, src.cast(), (nr * cols) as i64, tmp.ptr().cast::<u16>()), "dequant_f16")?;
                ffi::check((self.k.gemm_f16)(raw, t as i64, nr as i64, cols as i64, x16.ptr().cast::<u16>().cast_const(), cols as i64, tmp.ptr().cast::<u16>().cast_const(),
                                             y.add(r0), rows as i64, 0), "gemm_f16")?;
            }
            r0 += nr;
        }
        self.ar().rewind(m);
        Ok(())
    }

    /// y = expert `ex`'s gate, up or down (`part` 0, 1, 2) . x for cnt rows (the per-expert prompt path)
    fn expert_prod(&self, w: &Moe, part: usize, ex: usize, x: *const f32, cnt: usize, y: *mut f32) -> Result<()> {
        let (m, rows) = [(&w.gate, self.g.ff_exp), (&w.up, self.g.ff_exp), (&w.down, self.g.n_embd)][part];
        match &w.pk {
            Some(tails) => self.pack_expert_prod(m, tails, part, ex, rows, x, cnt, y),
            None => self.prod(m.ty, m.ptr(ex), rows, m.cols, x, cnt, y),
        }
    }

    fn matmul(&self, w: &Mat, x: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        if x.floats() < t * w.cols || y.floats() < t * w.rows {
            return Err(e(format!("matmul {}x{}: buffers of {} and {} floats for {t} rows", w.rows, w.cols, x.floats(), y.floats())));
        }
        if w.sc.is_some() {
            return self.pack_prod(&[(w, y.fp(), w.rows, 0)], x.fp(), t);
        }
        self.prod(w.ty, w.ptr(), w.rows, w.cols, x.fp(), t, y.fp())
    }

    fn matmul_f32(&self, w: &DevBuf, rows: usize, cols: usize, x: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        if x.floats() < t * cols || y.floats() < t * rows || w.floats() < rows * cols {
            return Err(e(format!("matmul {rows}x{cols}: buffers too small")));
        }
        self.prod(GType::F32, w.ptr().cast::<u8>().cast_const(), rows, cols, x.fp(), t, y.fp())
    }

    /// The silo's fused decode kernels for a pass of `t` rows (None: the plain launches)
    fn fz(&self, t: usize) -> Option<&ffi::Fuse> {
        if !self.fuse || !self.few(t) {
            return None;
        }
        self.k.silo.as_ref().and_then(|s| s.fuse.as_ref())
    }

    /// Whether a pass of `t` rows takes the few-row (decode) path: up to 8 rows, or a wide verify pass's IO_ROWS while one
    /// runs - its launches that take at most 8 rows then run 8 rows at a time (each row's numbers a one-row pass's)
    fn few(&self, t: usize) -> bool {
        t <= self.few_max.load(Relaxed)
    }

    /// The few-row path for a wide verify pass of `t` rows (more than 8) while the guard lives
    fn wide_mode(&self, t: usize) -> WideMode<'_> {
        if t > FEW {
            self.few_max.store(IO_ROWS, Relaxed);
        }
        WideMode(&self.few_max)
    }

    fn q8_bytes(&self, cols: usize, t: usize) -> usize {
        // SAFETY: plain size query.
        unsafe { (self.k.q8_1_bytes)(cols as i64, t as i64) }
    }

    /// y [t, rows] = W . x for the rows x, given as Q8_1 columns xq (t of w.cols values, already quantized) too; a pack's
    /// matrices take the float32 rows
    fn mm_q(&self, w: &Mat, x: &DevBuf, xq: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        if w.sc.is_some() {
            return self.matmul(w, x, t, y);
        }
        if y.floats() < t * w.rows || xq.len < self.q8_bytes(w.cols, t) {
            return Err(e(format!("mm_q {}x{}: buffers too small for {t} rows", w.rows, w.cols)));
        }
        self.mmvq_at(w.ty, w.ptr(), xq.ptr().cast_const().cast(), w.cols, w.rows, t, y.fp())
    }

    /// Products of matrices sharing the quantized input xq: one launch (the silo's Q8_0 kernel) when all are Q8_0 of
    /// >= 1,024 inputs, else one mmvq each - the same sums either way
    fn mm_many(&self, f: &ffi::Fuse, ws: &[(&Mat, &DevBuf)], x: &DevBuf, xq: &DevBuf, t: usize) -> Result<()> {
        let cols = ws[0].0.cols;
        if ws.iter().all(|(m, _)| m.sc.is_some() && m.cols == cols) {
            if x.floats() < t * cols || ws.iter().any(|(m, y)| y.floats() < t * m.rows) {
                return Err(e("mm_many: a buffer too small"));
            }
            let v: Vec<(&Mat, *mut f32, usize, i32)> = ws.iter().map(|(m, y)| (*m, y.fp(), m.rows, 0)).collect();
            return self.pack_prod(&v, x.fp(), t);
        }
        if ws.len() <= 4 && cols >= 1024 && ws.iter().all(|(m, _)| m.ty == GType::Q8_0 && m.cols == cols) {
            for (m, y) in ws {
                if y.floats() < t * m.rows {
                    return Err(e("mm_many: an output too small"));
                }
            }
            if xq.len < self.q8_bytes(cols, t) {
                return Err(e("mm_many: the input too small"));
            }
            let w: Vec<*const std::ffi::c_void> = ws.iter().map(|(m, _)| m.ptr().cast()).collect();
            let rows: Vec<i64> = ws.iter().map(|(m, _)| m.rows as i64).collect();
            // (8 columns a launch, 16 in a wide verify pass with the silo's wide products: each column's sums its own)
            let cb = self.q8_bytes(cols, 1);
            let per = self.wide_prod(t).filter(|_| self.wide_prods >= 2).map_or(FEW, |x| x.cols);
            let mut j = 0;
            while j < t {
                let c = (t - j).min(per);
                // SAFETY: column j's outputs inside each y (t * rows floats).
                let y: Vec<*mut f32> = ws.iter().map(|(m, y)| unsafe { y.fp().add(j * m.rows) }).collect();
                // SAFETY: the matrices are rows x cols Q8_0 on the card, y each t * rows floats, xq t columns (checked above); the arrays are read at the call.
                ffi::check(unsafe { (f.q80_multi)(self.raw(), ws.len() as i32, w.as_ptr(), y.as_ptr(), rows.as_ptr(), xq.ptr().cast::<u8>().add(j * cb).cast_const().cast(), cols as i64, c as i64) }, "q80_multi")?;
                j += c;
            }
            return Ok(());
        }
        for (m, y) in ws {
            self.mm_q(m, x, xq, t, y)?;
        }
        Ok(())
    }

    /// The fused residual update + the next mixer's stream norm (+ its Q8_1 input): R += blk (or the FFN's tail, summed
    /// first) x 2 sigmoid(inj); with `nw`, xn = hc_norm(R) and xq its blocks
    #[allow(clippy::too_many_arguments)]
    fn combine_norm(&self, f: &ffi::Fuse, r: &DevBuf, blk: Option<&DevBuf>, tail: Option<&Tail>, inj: Option<&DevBuf>, nw: Option<&DevBuf>, xn: &DevBuf, xq: &DevBuf, t: usize) -> Result<()> {
        let g = &self.g;
        let nul = std::ptr::null::<f32>();
        let ar = self.ar();
        let m = ar.mark();
        let summed;
        let blk = match tail {
            Some(x) => {
                summed = ar.f32(t * g.n_embd)?;
                // SAFETY: ys t * K * n floats, wts t * K, sd / summed t * n, gl t.
                ffi::check(unsafe { (f.ffn_tail)(self.raw(), x.ys.fp(), x.wts.fp(), g.n_used as i64, x.sd.fp(), x.gl.fp(), summed.fp(), t as i64, g.n_embd as i64) }, "ffn_tail")?;
                Some(&summed)
            }
            None => blk,
        };
        // (a pack's products take xn itself: no blocks)
        let xqp = if self.pk.is_some() { std::ptr::null_mut() } else { xq.ptr() };
        // SAFETY: r / xn t * 4 * n floats, xq their blocks, blk t * n, inj t * 4, nw [4, n] (the callers').
        let rc = unsafe {
            (f.combine_norm)(self.raw(), r.fp(), blk.map_or(nul, |b| b.fp().cast_const()), inj.map_or(nul, |b| b.fp().cast_const()), nw.map_or(nul, |b| b.fp().cast_const()), xn.fp(), xqp, t as i64, g.hc as i64,
                             g.n_embd as i64, g.eps)
        };
        ar.rewind(m);
        ffi::check(rc, "combine_norm")
    }

    /// hc_mix on the streams' norm xn (and its blocks xq) already made: the mixed row [t, n], its Q8_1 blocks, the inject weights [t, 4]
    fn hc_mix_fz(&self, f: &ffi::Fuse, hc: &Hc, xn: &DevBuf, xq: &DevBuf, t: usize) -> Result<(DevBuf, DevBuf, DevBuf)> {
        let g = &self.g;
        let (n, s, rank) = (g.n_embd, g.hc, g.hc_rank);
        let ar = self.ar();
        let mixed = ar.f32(t * n)?;
        let mq = ar.bytes(self.q8_bytes(n, t))?;
        let inj = ar.f32(t * s)?;
        if self.pk.is_some() {
            self.pack_hc_few(hc, xn, &mixed, Some(&inj), t)?;
            return Ok((mixed, mq, inj));
        }
        let m = ar.mark();
        let ld = rank + s;
        let li = ar.f32(t * ld)?;
        let lo = ar.f32(t * rank)?;
        let loq = ar.bytes(self.q8_bytes(rank, t))?;
        let gate = ar.f32(t * s * n)?;
        self.mm_q(&hc.down_inject, xn, xq, t, &li)?;
        // SAFETY: li t * ld floats, lo t * rank, inj t * 4, loq its blocks; xn / gate t * 4 * n, mixed t * n, mq its blocks.
        unsafe {
            ffi::check((f.lo_q)(self.raw(), li.fp(), ld as i64, lo.fp(), inj.fp(), loq.ptr(), t as i64, rank as i64, s as i64), "lo_q")?;
        }
        self.mm_q(&hc.up, &lo, &loq, t, &gate)?;
        // SAFETY: as above.
        unsafe {
            ffi::check((f.mix_q)(self.raw(), xn.fp(), gate.fp(), mixed.fp(), mq.ptr(), t as i64, s as i64, n as i64), "mix_q")?;
        }
        ar.rewind(m);
        Ok((mixed, mq, inj))
    }

    // ---- hyper-connections

    /// The mixed stream [t, n] and the inject weights [t, 4] (None: the final mixer's) of the streams `r` [t, 4, n]
    fn hc_mix(&self, hc: &Hc, r: *const f32, t: usize, tap: Tap, sfx: &str) -> Result<(DevBuf, Option<DevBuf>)> {
        let g = &self.g;
        let (n, s, rank) = (g.n_embd, g.hc, g.hc_rank);
        let ar = self.ar();
        let mixed = ar.f32(t * n)?;
        let inj = if hc.inject { Some(ar.f32(t * s)?) } else { None };
        let m = ar.mark();
        let xn = ar.f32(t * s * n)?;
        let ld = if hc.inject { rank + s } else { rank };
        let li = ar.f32(t * ld)?;
        let lo = ar.f32(t * rank)?;
        let gate = ar.f32(t * s * n)?;
        // SAFETY: the buffers as named in q4.h: r and xn t * 4 * n floats, li t * ld, lo t * rank, inj t * 4, gate and xn t * 4 * n, mixed t * n.
        unsafe {
            ffi::check((self.k.hc_norm)(self.raw(), r, hc.norm.fp(), xn.fp(), t as i64, s as i64, n as i64, g.eps), "hc_norm")?;
        }
        tap(&format!("hc_norm{sfx}"), &xn)?;
        if self.pk.is_some() && self.few(t) {
            self.pack_hc_few(hc, &xn, &mixed, inj.as_ref(), t)?;
            ar.rewind(m);
            return Ok((mixed, inj));
        }
        if let Some(b) = &hc.inj {
            // (a pack: the inject rows a matrix of their own, their results beside the down rows' in li)
            // SAFETY: li t rows of rank + 4 floats.
            self.pack_prod(&[(&hc.down_inject, li.fp(), ld, 0), (b, unsafe { li.fp().add(rank) }, ld, 0)], xn.fp(), t)?;
        } else {
            self.matmul(&hc.down_inject, &xn, t, &li)?;
        }
        // SAFETY: as above.
        unsafe {
            ffi::check((self.k.hc_lo)(self.raw(), li.fp(), ld as i64, lo.fp(), inj.as_ref().map_or(std::ptr::null_mut(), |b| b.fp()), t as i64, rank as i64, s as i64), "hc_lo")?;
        }
        self.matmul(&hc.up, &lo, t, &gate)?;
        tap(&format!("hc_gate{sfx}"), &gate)?;
        // SAFETY: as above.
        unsafe {
            ffi::check((self.k.hc_mix)(self.raw(), xn.fp(), gate.fp(), mixed.fp(), t as i64, s as i64, n as i64), "hc_mix")?;
        }
        ar.rewind(m);
        Ok((mixed, inj))
    }

    fn hc_combine(&self, r: &DevBuf, blk: &DevBuf, inj: &DevBuf, t: usize) -> Result<()> {
        let (n, s) = (self.g.n_embd, self.g.hc);
        // SAFETY: r t * 4 * n floats, blk t * n, inj t * 4.
        ffi::check(unsafe { (self.k.hc_combine)(self.raw(), r.fp(), blk.fp(), inj.fp(), t as i64, s as i64, n as i64) }, "hc_combine")
    }

    // ---- the engram block

    #[allow(clippy::too_many_arguments)]
    fn ple_block(&self, s: &mut Session, l: usize, r: &DevBuf, t: usize, tokens: &[u32], tap: Tap, pre: Option<&DevBuf>) -> Result<()> {
        let g = &self.g;
        let w = self.layers[l].ple.as_ref().ok_or_else(|| e("no engram weights"))?;
        let (n, hcn) = (g.n_embd, g.hc);
        let heads = g.ple_heads() * g.ple_dim;
        let ar = self.ar();
        let m = ar.mark();
        let own;
        let emb = match pre {
            Some(b) => b,
            None => {
                let rows = self.table.rows(&self.ple_ids(tokens), &mut s.prev);
                let emb_host = self.table.gather(&rows)?;
                own = ar.f32(t * heads)?;
                // SAFETY: plain floats as bytes.
                own.write_async(0, unsafe { std::slice::from_raw_parts(emb_host.as_ptr().cast::<u8>(), emb_host.len() * 4) })?;
                &own
            }
        };
        let key = ar.f32(t * hcn * n)?;
        let value = ar.f32(t * n)?;
        self.matmul_f32(&w.key, hcn * n, heads, emb, t, &key)?;
        self.matmul_f32(&w.value, n, heads, emb, t, &value)?;
        let gate = ar.f32(t * hcn)?;
        let gated = ar.f32(t * hcn * n)?;
        let normed = ar.f32(t * hcn * n)?;
        let conv = ar.f32(t * hcn * n)?;
        let hist2 = ar.f32((g.ple_conv - 1) * g.ple_ngram * hcn * n)?;
        let (rawp, tn) = (self.raw(), (t * hcn) as i64);
        // SAFETY: key and r t * 4 * n floats, the norms [4, n], gate t * 4; value t * n, gated / normed / conv t * 4 * n; hist and hist2 (kern - 1) * dil * 8192 floats.
        unsafe {
            ffi::check((self.k.ple_gate)(rawp, key.fp(), r.fp(), w.nk.fp(), w.nq.fp(), gate.fp(), t as i64, hcn as i64, n as i64, g.eps), "ple_gate")?;
            tap(&format!("ple_gate-{l}"), &gate)?;
            ffi::check((self.k.ple_gated)(rawp, value.fp(), gate.fp(), gated.fp(), t as i64, hcn as i64, n as i64), "ple_gated")?;
            ffi::check((self.k.hc_norm)(rawp, gated.fp(), w.nc.fp(), normed.fp(), t as i64, hcn as i64, n as i64, g.eps), "ple norm")?;
            if let Some(m) = s.mtp.as_ref().filter(|m| m.verify && (2..=IO_ROWS).contains(&t)) {
                // the history before the pass: a rollback to its first rows rebuilds the history from it
                m.ple_back.copy_within(0, &s.ple_hist, 0, s.ple_hist.len)?;
                if let (Some(pr), true) = (m.ple_rows.as_ref(), t > self.vmax() + 1) {
                    // (a wide pass: its rows, which the 9-row history does not keep, for that rollback)
                    pr.copy_within(0, &normed, 0, t * hcn * n * 4)?;
                }
            }
            ffi::check((self.k.ple_conv)(rawp, normed.fp(), s.ple_hist.fp(), hist2.fp(), w.conv.fp(), conv.fp(), t as i64, (hcn * n) as i64, g.ple_conv as i64, g.ple_ngram as i64), "ple_conv")?;
            tap(&format!("ple_conv_out-{l}"), &conv)?;
            ffi::check((self.k.ple_add)(rawp, r.fp(), gated.fp(), conv.fp(), tn * n as i64), "ple_add")?;
        }
        ar.rewind(m);
        Ok(())
    }

    // ---- the mixers

    /// A DeltaNet layer on h [t, n]: its output [t, n]
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn gdn_layer(&self, a: &Gdn, st: &GdnState, snap: Option<&(DevBuf, DevBuf)>, wide: Option<&WideGdn>, l: usize, h: &DevBuf, t: usize, tap: Tap, mq: Option<(&ffi::Fuse, &DevBuf)>) -> Result<DevBuf> {
        let g = &self.g;
        let (hv, hk, d, cd, inner) = (g.gdn_v, g.gdn_k, g.gdn_d, g.conv_dim(), g.inner());
        let ar = self.ar();
        let out = ar.f32(t * g.n_embd)?;
        let m = ar.mark();
        let mut t1 = None;
        self.lap(usize::MAX, &mut t1)?;
        // a wide verify pass: the convolution and scan inputs in the session's room (a rollback scans the kept rows again),
        // the state and history before the pass copied there
        let (qkv, wsc) = match wide {
            Some(w) => {
                w.pre_s.copy_within(0, &st.s, 0, st.s.len)?;
                w.pre_conv.copy_within(0, &st.conv, 0, st.conv.len)?;
                (w.qkv.view(0, t * cd * 4)?, Some(WideScan::of(w, t, hv, d)?))
            }
            None => (ar.f32(t * cd)?, None),
        };
        let z = ar.f32(t * inner)?;
        let beta = match &wsc {
            Some(x) => x.beta.view(0, t * hv * 4)?,
            None => ar.f32(t * hv)?,
        };
        let alpha = ar.f32(t * hv)?;
        if let Some((f, hq)) = mq {
            self.mm_many(f, &[(&a.qkv, &qkv), (&a.z, &z), (&a.beta, &beta), (&a.alpha, &alpha)], h, hq, t)?;
        } else if self.pk.is_some() {
            let v: [(&Mat, *mut f32, usize, i32); 4] = [(&a.qkv, qkv.fp(), cd, 0), (&a.z, z.fp(), inner, 0), (&a.beta, beta.fp(), hv, 0), (&a.alpha, alpha.fp(), hv, 0)];
            self.pack_prod(&v, h.fp(), t)?;
        } else {
            self.matmul(&a.qkv, h, t, &qkv)?;
            self.matmul(&a.z, h, t, &z)?;
            self.matmul(&a.beta, h, t, &beta)?;
            self.matmul(&a.alpha, h, t, &alpha)?;
        }
        self.lap(18, &mut t1)?;
        let (eg, q, kk, v) = match &wsc {
            Some(x) => (x.eg.view(0, t * hv * d * 4)?, x.q.view(0, t * hv * d * 4)?, x.k.view(0, t * hv * d * 4)?, x.v.view(0, t * hv * d * 4)?),
            None => (ar.f32(t * hv * d)?, ar.f32(t * hv * d)?, ar.f32(t * hv * d)?, ar.f32(t * hv * d)?),
        };
        let co = ar.f32(t * cd)?;
        let o = ar.f32(t * hv * d)?;
        let y = ar.f32(t * inner)?;
        let (raw, qd) = (self.raw(), hk * d);
        // SAFETY: the buffers as named in glm.h / q35.h / q4.h.
        unsafe {
            ffi::check((self.k.gdn_gates)(raw, alpha.fp(), beta.fp(), a.dt.fp(), a.a.fp(), eg.fp(), t as i64, hv as i64, d as i64), "gdn_gates")?;
            // (a verify pass: the states after each of its rows but the last into `snap`)
            let (ss, sc) = snap.map_or((std::ptr::null_mut(), std::ptr::null_mut()), |x| (x.0.fp(), x.1.fp()));
            ffi::check((self.k.conv_silu)(raw, qkv.fp(), st.conv.fp(), a.conv.fp(), co.fp(), t as i64, cd as i64, g.gdn_conv as i32, sc), "conv_silu")?;
            tap(&format!("conv_output_silu-{l}"), &co)?;
            if let Some((f, _)) = mq {
                ffi::check((f.gdn_prep)(raw, co.fp(), cd as i64, q.fp(), kk.fp(), v.fp(), t as i64, hk as i64, hv as i64, d as i64, g.eps), "gdn_prep")?;
            } else {
                ffi::check((self.k.expand)(raw, co.fp(), cd as i64, q.fp(), t as i64, hk as i64, hv as i64, d as i64), "expand q")?;
                ffi::check((self.k.expand)(raw, co.fp().add(qd), cd as i64, kk.fp(), t as i64, hk as i64, hv as i64, d as i64), "expand k")?;
                ffi::check((self.k.expand)(raw, co.fp().add(2 * qd), cd as i64, v.fp(), t as i64, hv as i64, hv as i64, d as i64), "expand v")?;
                ffi::check((self.k.l2_norm)(raw, q.fp(), (t * hv) as i64, d as i64, g.eps), "l2 q")?;
                ffi::check((self.k.l2_norm)(raw, kk.fp(), (t * hv) as i64, d as i64, g.eps), "l2 k")?;
            }
            self.lap(19, &mut t1)?;
            ffi::check((self.k.kda_scan)(raw, q.fp(), kk.fp(), v.fp(), eg.fp(), beta.fp(), st.s.fp(), o.fp(), t as i64, hv as i64, d as i64, ss), "delta rule")?;
            self.lap(20, &mut t1)?;
            if mq.is_none() {
                ffi::check((self.k.gdn_out)(raw, o.fp(), z.fp(), inner as i64, a.norm.fp(), y.fp(), t as i64, hv as i64, d as i64, g.eps), "gated norm")?;
            }
        }
        if let Some((f, _)) = mq {
            let yq = ar.bytes(self.q8_bytes(inner, t))?;
            // SAFETY: o / y t * inner floats, z rows inner apart, yq its blocks.
            ffi::check(unsafe { (f.gdn_out_q)(raw, o.fp(), z.fp(), inner as i64, a.norm.fp(), y.fp(), yq.ptr(), t as i64, hv as i64, d as i64, g.eps) }, "gdn_out_q")?;
            tap(&format!("attn_output-{l}"), &o)?;
            tap(&format!("final_output-{l}"), &y)?;
            self.mm_q(&a.out, &y, &yq, t, &out)?;
        } else {
            tap(&format!("attn_output-{l}"), &o)?;
            tap(&format!("final_output-{l}"), &y)?;
            self.matmul(&a.out, &y, t, &out)?;
        }
        self.lap(21, &mut t1)?;
        ar.rewind(m);
        Ok(out)
    }

    /// A QSA layer on h [t, n] at positions p0..: its output [t, n]
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::type_complexity)]
    fn qsa_layer(&self, a: &Qsa, c: &Cache, st: Option<&Stage>, dcl: Option<(&DcLayer, &Stage, usize, usize)>, tks: Option<&DevBuf>, h: &DevBuf, t: usize, p0: usize, l: usize, tap: Tap, gp: Option<GPass>, mq: Option<(&ffi::Fuse, &DevBuf)>, rp: Option<&RopeRows>) -> Result<DevBuf> {
        let g = &self.g;
        let (hq, hkv, d, n) = (g.n_head, g.n_head_kv, g.head_dim, g.n_embd);
        let (id, ih) = (g.idx_dim, g.idx_heads);
        let ar = self.ar();
        let out = ar.f32(t * n)?;
        let m = ar.mark();
        let mut t1 = None;
        self.lap(usize::MAX, &mut t1)?;
        let qf = ar.f32(t * hq * d * 2)?;
        let kr = ar.f32(t * hkv * d)?;
        let vr = ar.f32(t * hkv * d)?;
        if let Some((f, hq)) = mq {
            self.mm_many(f, &[(&a.q, &qf), (&a.k, &kr), (&a.v, &vr)], h, hq, t)?;
        } else if self.pk.is_some() && a.q.sc.is_some() {
            self.pack_prod(&[(&a.q, qf.fp(), hq * d * 2, 0), (&a.k, kr.fp(), hkv * d, 0), (&a.v, vr.fp(), hkv * d, 0)], h.fp(), t)?;
        } else {
            self.matmul(&a.q, h, t, &qf)?;
            self.matmul(&a.k, h, t, &kr)?;
            self.matmul(&a.v, h, t, &vr)?;
        }
        self.lap(9, &mut t1)?;
        let qn = ar.f32(t * hq * d)?;
        let kn = ar.f32(t * hkv * d)?;
        let raw = self.raw();
        let (theta, n_rot, eps) = (g.rope_base, g.n_rot as i64, g.eps);
        // the rotary + norm of a row's heads: at cells' own places (p0 + row), or - a session with pictures - at the positions
        // `rp` has for each row (Qwen3-VL's interleaved sections; the text's all alike: the plain kernel's numbers)
        let (s0, s1, s2) = g.sections;
        let rope = |src: *const f32, ss: i64, hs: i64, dst: *mut f32, ds: i64, heads: i64, w: *const f32, what: &str| -> Result<()> {
            // SAFETY: the buffers as at the calls below: rows of `ss` floats, `heads` heads of d, the weight d floats; rp's rows [t][3] int32.
            unsafe {
                match rp {
                    Some(rp) => ffi::check((self.k.qk_norm_rope_pos)(raw, src, ss, hs, dst, ds, t as i64, heads, d as i64, w, eps, n_rot, theta, rp.rows.ptr().cast(), s0, s1, s2), what),
                    None => ffi::check((self.k.qk_norm_rope)(raw, src, ss, hs, dst, ds, t as i64, heads, d as i64, w, eps, n_rot, theta, p0 as i64), what),
                }
            }
        };
        // SAFETY: the buffers as named in q35.h: qf rows of H x 2D (q | gate per head), kr / vr rows of Hkv x D; the caches [Hkv][cap][D] half.
        let gd = gp.and_then(|_| self.k.silo.as_ref().and_then(|x| x.gdec.as_ref()));
        // SAFETY: as above; a recorded pass's position buffers (pos 1 int64, pos3 3 int32) on the card.
        if let (Some(gp), Some(gd)) = (gp, gd) {
            unsafe {
                // (the sectioned rotary with every section at the row's one position: the plain rotary's numbers)
                ffi::check((self.k.qk_norm_rope_pos)(raw, qf.fp(), (hq * d * 2) as i64, (2 * d) as i64, qn.fp(), (hq * d) as i64, t as i64, hq as i64, d as i64, a.qn.fp(), eps, n_rot, theta, gp.pos3, 1, 1, 1), "q norm rope")?;
                ffi::check((self.k.qk_norm_rope_pos)(raw, kr.fp(), (hkv * d) as i64, d as i64, kn.fp(), (hkv * d) as i64, t as i64, hkv as i64, d as i64, a.kn.fp(), eps, n_rot, theta, gp.pos3, 1, 1, 1), "k norm rope")?;
                let tiers = c.tiers();
                let (kd, vd, ndev, kh, vh, hcap) = if tiers.len() == 2 {
                    (tiers[0].0.ptr(), tiers[0].1.ptr(), tiers[0].3, tiers[1].0.ptr(), tiers[1].1.ptr(), tiers[1].3)
                } else {
                    (tiers[0].0.ptr(), tiers[0].1.ptr(), tiers[0].3, std::ptr::null_mut(), std::ptr::null_mut(), 0)
                };
                ffi::check((gd.kv_store_pos)(raw, kn.fp(), (hkv * d) as i64, vr.fp(), (hkv * d) as i64, t as i64, hkv as i64, d as i64, gp.pos, kd, vd, ndev as i64, kh, vh, hcap as i64), "kv_store_pos")?;
            }
        } else { unsafe {
            rope(qf.fp(), (hq * d * 2) as i64, (2 * d) as i64, qn.fp(), (hq * d) as i64, hq as i64, a.qn.fp(), "q norm rope")?;
            rope(kr.fp(), (hkv * d) as i64, d as i64, kn.fp(), (hkv * d) as i64, hkv as i64, a.kn.fp(), "k norm rope")?;
            for (tk, tv, first, len) in c.tiers() {
                let (a, b) = (p0.max(first), (p0 + t).min(first + len));
                if a < b {
                    let r = a - p0;
                    if c._host.is_some() && self.host_copy && b - a > 8 {
                        // (the host tier of a prompt pass: the rows stored into VRAM as the tier lays them out, then each
                        // head's rows copied over in one piece - the store kernel's 2-byte writes into pinned host memory
                        // ran at ~0.1 GB/s; the same halves)
                        let nr = b - a;
                        let mk = ar.mark();
                        let (sk, sv) = (ar.bytes(hkv * nr * d * 2)?, ar.bytes(hkv * nr * d * 2)?);
                        ffi::check((self.k.kv_store)(raw, kn.fp().add(r * hkv * d), (hkv * d) as i64, vr.fp().add(r * hkv * d), (hkv * d) as i64, nr as i64, hkv as i64, d as i64, nr as i64,
                                                     0, sk.ptr(), sv.ptr()), "kv_store")?;
                        let row = d * 2;
                        for hh in 0..hkv {
                            tk.copy_within((hh * len + a - first) * row, &sk, hh * nr * row, nr * row)?;
                            tv.copy_within((hh * len + a - first) * row, &sv, hh * nr * row, nr * row)?;
                        }
                        ar.rewind(mk);
                    } else {
                        ffi::check((self.k.kv_store)(raw, kn.fp().add(r * hkv * d), (hkv * d) as i64, vr.fp().add(r * hkv * d), (hkv * d) as i64, (b - a) as i64, hkv as i64, d as i64, len as i64,
                                                     (a - first) as i64, tk.ptr(), tv.ptr()), "kv_store")?;
                    }
                }
            }
        } }
        self.lap(10, &mut t1)?;
        // the tiers as the attention kernels take them: (VRAM K, V, cells), (host K, V, cells)
        let tiers = c.tiers();
        let (kd, vd, ndev, kh, vh, hcap) = if tiers.len() == 2 {
            (tiers[0].0.ptr().cast_const(), tiers[0].1.ptr().cast_const(), tiers[0].3, tiers[1].0.ptr().cast_const(), tiers[1].1.ptr().cast_const(), tiers[1].3)
        } else {
            (tiers[0].0.ptr().cast_const(), tiers[0].1.ptr().cast_const(), tiers[0].3, std::ptr::null(), std::ptr::null(), 0)
        };
        let tiered = tiers.len() == 2;
        tap(&format!("Qcur-{l}"), &qn)?;
        // (llama.cpp's last write of "Kcur" is the raw projection: its graph runs the rotated copy into the cache first)
        tap(&format!("Kcur-{l}"), &kr)?;
        tap(&format!("Kcur_roped-{l}"), &kn)?;
        tap(&format!("Vcur-{l}"), &vr)?;
        // the indexer: raw keys of these cells -> the pools they complete; the queries
        let kraw = ar.f32(t * id)?;
        let iqp = ar.f32(t * ih * id)?;
        let qi = ar.f32(t * ih * id)?;
        let hb = if self.idx_round {
            let b = ar.f32(t * n)?;
            // SAFETY: h and b t * n floats.
            ffi::check(unsafe { (self.k.round)(raw, h.fp(), b.fp(), (t * n) as i64, 1) }, "round bf16")?;
            Some(b)
        } else {
            None
        };
        let hi = hb.as_ref().unwrap_or(h);
        self.matmul_f32(&a.ik, id, n, hi, t, &kraw)?;
        self.matmul_f32(&a.iq, ih * id, n, hi, t, &iqp)?;
        tap(&format!("indexer_k_raw-{l}"), &kraw)?;
        if self.idx_round {
            // SAFETY: kraw t * id floats.
            ffi::check(unsafe { (self.k.round)(raw, kraw.fp(), kraw.fp(), (t * id) as i64, 0) }, "round half")?;
        }
        if let (Some(vk), true) = (c.vk.as_ref(), (5..=IO_ROWS).contains(&t) && self.few(t)) {
            // (a verify pass of 5+ rows: row r + 4 takes row r's ring slot - the rows' keys kept for a rollback to fewer rows)
            vk.copy_within(0, &kraw, 0, t * id * 4)?;
        }
        self.lap(11, &mut t1)?;
        // SAFETY: kraw t * 128 floats, the ring [4][128], pooled [cap / 4 + 2][128] half; iqp / qi t * 4 * 128.
        unsafe {
            if let (Some(gp), Some(gd)) = (gp, gd) {
                ffi::check((gd.idx_pool_pos)(raw, kraw.fp(), c.ring.fp(), a.ikn.fp(), c.pooled.ptr(), t as i64, gp.pos, id as i64, eps, n_rot, theta), "idx_pool_pos")?;
                if t >= 2 && self.few(t) {
                    // (a few-row pass - an MTP verify pass - writes every row's raw key as a one-row pass at its position
                    // would: a rollback to its first rows then finds the kept cells of the open pool; the slots of the
                    // last pool's cells end the same as one write of the pass's tail)
                    for r in 0..t {
                        ffi::check((gd.idx_ring_pos)(raw, kraw.fp().add(r * id), c.ring.fp(), 1, gp.pos.add(r), id as i64), "idx_ring_pos")?;
                    }
                } else {
                    ffi::check((gd.idx_ring_pos)(raw, kraw.fp(), c.ring.fp(), t as i64, gp.pos, id as i64), "idx_ring_pos")?;
                }
                ffi::check((self.k.qk_norm_rope_pos)(raw, iqp.fp(), (ih * id) as i64, id as i64, qi.fp(), (ih * id) as i64, t as i64, ih as i64, id as i64, a.iqn.fp(), eps, n_rot, theta, gp.pos3, 1, 1, 1), "indexer q")?;
            } else {
                match rp.and_then(|r| r.pools.as_ref()) {
                    // (a picture in the session: each block rotated at its first cell's positions)
                    Some(pp) => ffi::check((self.k.idx_pool_rows)(raw, kraw.fp(), c.ring.fp(), a.ikn.fp(), c.pooled.ptr(), t as i64, p0 as i64, id as i64, eps, n_rot, theta, pp.ptr().cast(), s0, s1, s2), "idx_pool rows")?,
                    None => ffi::check((self.k.idx_pool)(raw, kraw.fp(), c.ring.fp(), a.ikn.fp(), c.pooled.ptr(), t as i64, p0 as i64, id as i64, eps, n_rot, theta), "idx_pool")?,
                }
                if t >= 2 && self.few(t) {
                    for r in 0..t {
                        ffi::check((self.k.idx_ring)(raw, kraw.fp().add(r * id), c.ring.fp(), 1, (p0 + r) as i64, id as i64), "idx_ring")?;
                    }
                } else {
                    ffi::check((self.k.idx_ring)(raw, kraw.fp(), c.ring.fp(), t as i64, p0 as i64, id as i64), "idx_ring")?;
                }
                // (the indexer's heads are of `id`, not the attention's d)
                match rp {
                    Some(rp) => ffi::check((self.k.qk_norm_rope_pos)(raw, iqp.fp(), (ih * id) as i64, id as i64, qi.fp(), (ih * id) as i64, t as i64, ih as i64, id as i64, a.iqn.fp(), eps, n_rot, theta, rp.rows.ptr().cast(), s0, s1, s2), "indexer q")?,
                    None => ffi::check((self.k.qk_norm_rope)(raw, iqp.fp(), (ih * id) as i64, id as i64, qi.fp(), (ih * id) as i64, t as i64, ih as i64, id as i64, a.iqn.fp(), eps, n_rot, theta, p0 as i64), "indexer q")?,
                }
            }
        }
        self.lap(12, &mut t1)?;
        tap(&format!("indexer_q-{l}"), &qi)?;
        let pools = (p0 + t) / g.kpool;
        // (a recorded pass serves a range of positions: its selection size is its pools (graph_pools: 64 a step below the
        // indexer's 512, then 512); with more than a row's complete pools the top-k lists those first in ascending order and
        // the split attention reads only the row's own share, Kr, of them - a one-row eager pass's selection, so the same
        // items, parts and sums)
        let top = match gp {
            Some(x) => x.pools.min(g.idx_top / g.kpool),
            None => pools.min(g.idx_top / g.kpool),
        };
        let pools = gp.map_or(pools, |x| x.pools);
        let att = ar.f32(t * hq * d)?;
        if top == 0 {
            // SAFETY: the tail cells only (no selection).
            unsafe {
                if let (true, Some(sf)) = (tiered, self.k.silo.as_ref()) {
                    ffi::check((sf.sattn_tiered)(raw, qn.fp(), (hq * d) as i64, kd, vd, ndev as i64, kh, vh, hcap as i64, std::ptr::null(), 0, t as i64, hq as i64, hkv as i64, d as i64, p0 as i64, att.fp()), "sattn_tiered")?;
                } else {
                    ffi::check((self.k.sattn)(raw, qn.fp(), (hq * d) as i64, kd, vd, std::ptr::null(), 0, t as i64, hq as i64, hkv as i64, d as i64, ndev as i64, p0 as i64, att.fp()), "sattn")?;
                }
            }
        } else {
            // the scores of a group of rows at a time (a row is `pools` floats: 1 MB at 262,144 pools); a wide verify pass's
            // groups of 8 rows (the few-row kernels' launches), each row's numbers a one-row pass's
            let per = ((256usize << 20) / (pools * 4)).clamp(1, t);
            let per = if t > FEW && self.few(t) { per.min(FEW) } else { per };
            let scale = 1.0 / (id as f32).sqrt();
            let mut r0 = 0;
            while r0 < t {
                let gr = per.min(t - r0);
                let m2 = ar.mark();
                let score = ar.f32(gr * pools)?;
                let sel = ar.bytes(gr * top * 4)?;
                // (a recorded pass's positions from the group's first row on: the position buffers hold p0, p0 + 1, ..)
                // SAFETY: the positions buffer holds IO_ROWS rows, r0 < t <= IO_ROWS.
                let gpr = gp.map(|x| unsafe { GPass { pos: x.pos.add(r0), pos3: x.pos3.add(3 * r0), pools: x.pools } });
                // SAFETY: qi rows r0.. (4 x 128), pooled's first `pools` rows, score gr * pools, sel gr * top ids, qn rows r0.., att rows r0...
                let dec = self.k.silo.as_ref().and_then(|x| x.idx_dec).filter(|_| self.idx_tiled && gr <= 8 && ih == 4 && id == 128);
                unsafe {
                    let dec2 = match self.idx_dec {
                        4 => self.k.silo.as_ref().and_then(|x| x.idx_dec4),
                        3 => self.k.silo.as_ref().and_then(|x| x.idx_dec3),
                        2 => self.k.silo.as_ref().and_then(|x| x.idx_dec2),
                        _ => None,
                    }
                    .filter(|_| dec.is_some());
                    if let Some(dec2) = dec2 {
                        let pp = gpr.map_or(std::ptr::null(), |x| x.pos);
                        ffi::check(dec2(raw, qi.fp().add(r0 * ih * id), c.pooled.ptr().cast_const(), score.fp(), gr as i64, pools as i64, pools as i64, (p0 + r0) as i64, pp, ih as i64, id as i64, scale,
                                        self.idx_dec_p as i64), "idx_score_dec2")?;
                        if let (Some(dec), None, true) = (dec, gp, env_str("NS_Q4_IDX_VERIFY").is_some()) {
                            // (a check: the one-pool kernel into a second buffer, every score compared bit for bit)
                            let s2 = ar.f32(gr * pools)?;
                            ffi::check(dec(raw, qi.fp().add(r0 * ih * id), c.pooled.ptr().cast_const(), s2.fp(), gr as i64, pools as i64, pools as i64, (p0 + r0) as i64, std::ptr::null(), ih as i64, id as i64, scale), "idx_score_dec")?;
                            let (a1, a2) = (score.to_f32()?, s2.to_f32()?);
                            let bad = a1.iter().zip(a2.iter()).take(gr * pools).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                            eprintln!("[idx dec verify: layer {l} rows {r0}+{gr} pools {pools}: {bad} scores differ]");
                        }
                    } else if let Some(dec) = dec {
                        let pp = gpr.map_or(std::ptr::null(), |x| x.pos);
                        ffi::check(dec(raw, qi.fp().add(r0 * ih * id), c.pooled.ptr().cast_const(), score.fp(), gr as i64, pools as i64, pools as i64, (p0 + r0) as i64, pp, ih as i64, id as i64, scale), "idx_score_dec")?;
                    } else if let (Some(gp), Some(gd)) = (gpr, gd) {
                        ffi::check((gd.idx_score_pos)(raw, qi.fp().add(r0 * ih * id), c.pooled.ptr().cast_const(), score.fp(), gr as i64, pools as i64, pools as i64, gp.pos, ih as i64, id as i64, scale), "idx_score_pos")?;
                    } else if let Some((_, tiled)) = self.k.silo.as_ref().and_then(|x| x.idx_score).filter(|x| self.idx_tiled && gr > 8 && (x.0)(ih as i64, id as i64) != 0) {
                        let tiled = self.k.silo.as_ref().and_then(|x| x.idx_score2).filter(|_| self.idx_tiled2).unwrap_or(tiled);
                        ffi::check(tiled(raw, qi.fp().add(r0 * ih * id), c.pooled.ptr().cast_const(), score.fp(), gr as i64, pools as i64, pools as i64, (p0 + r0) as i64, ih as i64, id as i64, scale), "idx_score_tiled")?;
                    } else {
                        ffi::check((self.k.idx_score)(raw, qi.fp().add(r0 * ih * id), c.pooled.ptr().cast_const(), score.fp(), gr as i64, pools as i64, pools as i64, (p0 + r0) as i64, ih as i64, id as i64, scale), "idx_score")?;
                    }
                    if gp.is_none() && self.idx_tiled && env_str("NS_Q4_IDX_VERIFY").is_some() {
                        // (a check: the engine's kernel into a second buffer, every score compared bit for bit)
                        let s2 = ar.f32(gr * pools)?;
                        ffi::check((self.k.idx_score)(raw, qi.fp().add(r0 * ih * id), c.pooled.ptr().cast_const(), s2.fp(), gr as i64, pools as i64, pools as i64, (p0 + r0) as i64, ih as i64, id as i64, scale), "idx_score")?;
                        let (a1, a2) = (score.to_f32()?, s2.to_f32()?);
                        let bad = a1.iter().zip(a2.iter()).take(gr * pools).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                        eprintln!("[idx verify: layer {l} rows {r0}+{gr} pools {pools}: {bad} scores differ]");
                    }
                }
                self.lap(13, &mut t1)?;
                // SAFETY: as above.
                unsafe {
                    match self.k.silo.as_ref().and_then(|x| x.topk_dec).filter(|_| self.silo_topk && self.topk_dec && gr <= 8 && pools >= self.topk_dec_min) {
                        Some((tsz, tk)) => match tks.filter(|b| tsz(gr as i64, top as i64, pools as i64) <= b.len) {
                            // (the session's buffer: kept zero between calls)
                            Some(b) => ffi::check(tk(raw, score.fp(), sel.ptr().cast::<i32>(), gr as i64, pools as i64, pools as i64, top as i64, b.ptr(), 1), "topk_dec")?,
                            None => {
                                let tscr = ar.bytes(tsz(gr as i64, top as i64, pools as i64))?;
                                ffi::check(tk(raw, score.fp(), sel.ptr().cast::<i32>(), gr as i64, pools as i64, pools as i64, top as i64, tscr.ptr(), 0), "topk_dec")?;
                            }
                        },
                        None => {
                            let topk = self.k.silo.as_ref().and_then(|x| x.topk).filter(|_| self.silo_topk).unwrap_or(self.k.topk);
                            ffi::check(topk(raw, score.fp(), sel.ptr().cast::<i32>(), gr as i64, pools as i64, pools as i64, top as i64), "topk")?;
                        }
                    }
                    if let (Some(ps), true) = (&self.pick_stats, gr <= 8) {
                        // (a measurement: each row's host-tier picks against the layer's earlier rows)
                        let mut b = vec![0u8; gr * top * 4];
                        sel.read(0, &mut b)?;
                        let ids: Vec<i32> = b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                        let hp = if tiered { (ndev / g.kpool) as i32 } else { i32::MAX };
                        let mut ps = ps.lock().unwrap();
                        for r in 0..gr {
                            let nv = ((p0 + r0 + r + 1) / g.kpool) as i32;
                            let kr = top.min(nv as usize);
                            let (mut dist, mut vram) = ([0u64; PICK_DIST.len() + 2], 0u64);
                            let (row, last) = {
                                let e = ps.last.entry(l).or_default();
                                e.0 += 1;
                                (e.0, &mut e.1)
                            };
                            for &j in &ids[r * top..r * top + kr] {
                                if j < 0 || j >= nv {
                                    continue;
                                }
                                if j < hp {
                                    vram += 1;
                                    continue;
                                }
                                let b = match last.insert(j, row) {
                                    None => PICK_DIST.len() + 1,
                                    Some(x) => PICK_DIST.iter().position(|&hi| row - x <= hi).unwrap_or(PICK_DIST.len()),
                                };
                                dist[b] += 1;
                            }
                            let mut win = [0u64; PICK_WIN.len()];
                            for &x in last.values() {
                                for (i, &w) in PICK_WIN.iter().enumerate() {
                                    if row - x < w {
                                        win[i] += 1;
                                    }
                                }
                            }
                            for (x, y) in ps.dist.iter_mut().zip(dist) {
                                *x += y;
                            }
                            for (x, y) in ps.win.iter_mut().zip(win) {
                                *x += y;
                            }
                            ps.vram += vram;
                            ps.rows += 1;
                        }
                    }
                    if gr > 8 && env_str("NS_Q4_SEL_STATS").is_some() {
                        // (a measurement: how many distinct pools blocks of 4 / 8 / 16 consecutive rows select together)
                        let mut b = vec![0u8; gr * top * 4];
                        sel.read(0, &mut b)?;
                        let ids: Vec<i32> = b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                        let mut line = format!("[sel stats: layer {l} rows {r0}+{gr} top {top}:");
                        for rb in [4usize, 8, 16] {
                            let (mut tot, mut nb) = (0usize, 0usize);
                            for b0 in (0..gr).step_by(rb).filter(|b0| b0 + rb <= gr) {
                                let mut u: Vec<i32> = ids[b0 * top..(b0 + rb) * top].to_vec();
                                u.sort_unstable();
                                u.dedup();
                                tot += u.len();
                                nb += 1;
                            }
                            line += &format!(" union of {rb} rows {:.0}", tot as f64 / nb.max(1) as f64);
                        }
                        // (the whole group's union, and how much of it the host tier holds: what a stage of the group's
                        // host cells would copy, against the 8-row blocks' reads of host cells)
                        let hp = (ndev / g.kpool) as i32;
                        let mut u: Vec<i32> = ids.iter().copied().filter(|&j| j >= 0).collect();
                        let host_reads = u.iter().filter(|&&j| j >= hp).count();
                        u.sort_unstable();
                        u.dedup();
                        let host_u = u.iter().filter(|&&j| j >= hp).count();
                        line += &format!("; group union {} pools, {host_u} of them host (of {host_reads} host picks; vram tier {} pools)", u.len(), hp);
                        eprintln!("{line}]");
                    }
                    if env_str("NS_Q4_TOPK_VERIFY").is_some() && self.silo_topk {
                        // (a check: the shared kernel's selection into a second buffer, compared)
                        let s2 = ar.bytes(gr * top * 4)?;
                        ffi::check((self.k.topk)(raw, score.fp(), s2.ptr().cast::<i32>(), gr as i64, pools as i64, pools as i64, top as i64), "topk")?;
                        let (mut a1, mut a2) = (vec![0u8; gr * top * 4], vec![0u8; gr * top * 4]);
                        sel.read(0, &mut a1)?;
                        s2.read(0, &mut a2)?;
                        let bad = a1.chunks(4).zip(a2.chunks(4)).filter(|(x, y)| x != y).count();
                        eprintln!("[topk verify: layer {l} rows {r0}+{gr} pools {pools} top {top}: {bad} ids differ]");
                    }
                }
                self.lap(14, &mut t1)?;
                // SAFETY: as above.
                unsafe {
                    let selp = sel.ptr().cast::<i32>().cast_const();
                    match (self.k.silo.as_ref(), self.split_part > 0 && gr <= 8) {
                        (Some(sf), true) => {
                            // (the silo reads the heads a sub-group from bits 16.. of the part: attn.cpp part_heads)
                            let part = (self.split_part | if self.sattn_heads < 8 { self.sattn_heads << 16 } else { 0 }) as i64;
                            let scratch = ar.bytes((sf.sattn_split_scratch)(gr as i64, hkv as i64, top as i64, part))?;
                            if let (Some((dl, dst, slot0, per)), Some(dcf), true) = (dcl.filter(|_| r0 == 0), sf.dcache.as_ref(), tiered) {
                                // (the layer's cache of picked host pools: hits read from VRAM slots, misses copied there first;
                                // a wide verify pass's first group only - the cache takes no pool with a cell at or past the
                                // first row's position, which for a later group would be the pass's own rolled-back cells)
                                let sel2 = ar.bytes(gr * top * 4)?;
                                let list = ar.bytes(2 * gr * top * 4)?;
                                let pp = gpr.map_or(std::ptr::null(), |x| x.pos);
                                ffi::check((dcf.prepare)(raw, selp, top as i64, gr as i64, (p0 + r0) as i64, pp, ndev as i64, dl.map.ptr().cast(), dst.nmap as i64, dl.owner.ptr().cast(), dl.stamp.ptr().cast(),
                                                         dl.state.ptr().cast(), per as i64, sel2.ptr().cast(), list.ptr().cast()), "dc_prepare")?;
                                let off = 4 * slot0 * d * 2;
                                let (ck, cv) = (dst.k.ptr().cast::<u8>().add(off).cast::<std::ffi::c_void>(), dst.v.ptr().cast::<u8>().add(off).cast::<std::ffi::c_void>());
                                ffi::check((dcf.copy)(raw, kh, vh, hcap as i64, hkv as i64, d as i64, ck, cv, dst.slots as i64, list.ptr().cast_const().cast(), dl.state.ptr().cast_const().cast(), (gr * top).min(per) as i64), "dc_copy")?;
                                ffi::check((dcf.attn)(raw, qn.fp().add(r0 * hq * d), (hq * d) as i64, kd, vd, ndev as i64, kh, vh, hcap as i64, sel2.ptr().cast_const().cast(), top as i64, gr as i64, hq as i64, hkv as i64,
                                                      d as i64, (p0 + r0) as i64, pp, att.fp().add(r0 * hq * d), scratch.ptr(), part, ck.cast_const(), cv.cast_const(), dst.slots as i64), "sattn_split_dc")?;
                            } else if let (Some(gp), Some(gd)) = (gpr, gd) {
                                ffi::check((gd.sattn_split_pos)(raw, qn.fp().add(r0 * hq * d), (hq * d) as i64, kd, vd, ndev as i64, kh, vh, hcap as i64, selp, top as i64, gr as i64, hq as i64, hkv as i64,
                                                                d as i64, gp.pos, att.fp().add(r0 * hq * d), scratch.ptr(), part), "sattn_split_pos")?;
                            } else {
                                ffi::check((sf.sattn_split)(raw, qn.fp().add(r0 * hq * d), (hq * d) as i64, kd, vd, ndev as i64, kh, vh, hcap as i64, selp, top as i64, gr as i64, hq as i64, hkv as i64, d as i64,
                                                            (p0 + r0) as i64, att.fp().add(r0 * hq * d), scratch.ptr(), part), "sattn_split")?;
                            }
                        }
                        (Some(sf), false) if self.xattn && gr > 8 && self.xattn_rb && sf.xattn_rb.is_some() && top <= 512 => {
                            // (a group whose rows reach the host tier, with a stage: its picked host pools copied to VRAM
                            // once, then read there - the same values)
                            match (st.filter(|_| tiered && p0 + r0 + gr > ndev), sf.kv_stage.as_ref()) {
                                (Some(st), Some(ks)) => {
                                    let launch = st.slots.min(gr * top + gr / g.kpool + 2).min(st.nmap);
                                    ffi::check((ks.stage)(raw, selp, top as i64, gr as i64, (p0 + r0) as i64, ndev as i64, kh, vh, hcap as i64, hkv as i64, d as i64, st.map.ptr().cast(),
                                                          st.nmap as i64, st.list.ptr().cast(), st.count.ptr().cast(), st.k.ptr(), st.v.ptr(), st.slots as i64, launch as i64), "kv_stage")?;
                                    self.lap(17, &mut t1)?;
                                    ffi::check((ks.attn)(raw, qn.fp().add(r0 * hq * d), (hq * d) as i64, kd, vd, ndev as i64, kh, vh, hcap as i64, selp, top as i64, gr as i64, hq as i64, hkv as i64,
                                                         d as i64, (p0 + r0) as i64, att.fp().add(r0 * hq * d), st.map.ptr().cast_const().cast(), st.k.ptr().cast_const(), st.v.ptr().cast_const(),
                                                         (g.kpool * st.slots) as i64), "sattn_xmx_rb_staged")?;
                                }
                                _ => {
                                    let xf = sf.xattn_rb.ok_or_else(|| e("no xattn_rb"))?;
                                    ffi::check(xf(raw, qn.fp().add(r0 * hq * d), (hq * d) as i64, kd, vd, ndev as i64, kh, vh, hcap as i64, selp, top as i64, gr as i64, hq as i64, hkv as i64, d as i64,
                                                  (p0 + r0) as i64, att.fp().add(r0 * hq * d)), "sattn_xmx_rb")?;
                                }
                            }
                        }
                        (Some(sf), false) if self.xattn && gr > 8 => {
                            let (_, xf) = sf.xattn.ok_or_else(|| e("no xattn"))?;
                            ffi::check(xf(raw, qn.fp().add(r0 * hq * d), (hq * d) as i64, kd, vd, ndev as i64, kh, vh, hcap as i64, selp, top as i64, gr as i64, hq as i64, hkv as i64, d as i64,
                                          (p0 + r0) as i64, att.fp().add(r0 * hq * d)), "sattn_xmx")?;
                        }
                        (Some(sf), false) if tiered => {
                            ffi::check((sf.sattn_tiered)(raw, qn.fp().add(r0 * hq * d), (hq * d) as i64, kd, vd, ndev as i64, kh, vh, hcap as i64, selp, top as i64, gr as i64, hq as i64, hkv as i64, d as i64,
                                                         (p0 + r0) as i64, att.fp().add(r0 * hq * d)), "sattn_tiered")?;
                        }
                        _ => {
                            ffi::check((self.k.sattn)(raw, qn.fp().add(r0 * hq * d), (hq * d) as i64, kd, vd, selp, top as i64, gr as i64, hq as i64, hkv as i64, d as i64, ndev as i64, (p0 + r0) as i64,
                                                      att.fp().add(r0 * hq * d)), "sattn")?;
                        }
                    }
                }
                self.lap(15, &mut t1)?;
                ar.rewind(m2);
                r0 += gr;
            }
        }
        self.lap(15, &mut t1)?;
        tap(&format!("kqv_out-{l}"), &att)?;
        if let Some((f, _)) = mq {
            let aq = ar.bytes(self.q8_bytes(hq * d, t))?;
            // SAFETY: att t * H * D floats, aq their blocks; qf's gates at row stride 2 H D.
            ffi::check(unsafe { (f.gate_mul_q)(raw, att.fp(), qf.fp(), (hq * d * 2) as i64, aq.ptr(), t as i64, hq as i64, d as i64) }, "gate_mul_q")?;
            tap(&format!("attn_gated-{l}"), &att)?;
            self.mm_q(&a.o, &att, &aq, t, &out)?;
        } else {
            // SAFETY: att t * H * D floats; qf's gates at row stride 2 H D.
            unsafe {
                ffi::check((self.k.gate_mul)(raw, att.fp(), qf.fp(), (hq * d * 2) as i64, t as i64, hq as i64, d as i64), "gate_mul")?;
            }
            tap(&format!("attn_gated-{l}"), &att)?;
            self.matmul(&a.o, &att, t, &out)?;
        }
        self.lap(16, &mut t1)?;
        ar.rewind(m);
        Ok(out)
    }

    // ---- the experts

    /// The FFN of a layer on h [t, n]: [t, n]
    fn ffn(&self, w: &Moe, l: usize, h: &DevBuf, t: usize, tap: Tap) -> Result<DevBuf> {
        let g = &self.g;
        let (n, ne, nu, ff) = (g.n_embd, g.n_expert, g.n_used, g.ff_exp);
        let ar = self.ar();
        let raw = self.raw();
        let out = ar.f32(t * n)?;
        let m = ar.mark();
        let mut t0 = None;
        self.lap(usize::MAX, &mut t0)?;
        let logits = ar.f32(t * ne)?;
        let ids = ar.bytes(t * nu * 4)?;
        let wts = ar.f32(t * nu)?;
        self.matmul(&w.router, h, t, &logits)?;
        tap(&format!("ffn_moe_logits-{l}"), &logits)?;
        // SAFETY: logits t * E floats, ids / wts t * K.
        // (the silo's router: a sub-group a row, the engine's numbers; the engine's kernel is one work-item a row)
        let route = self.k.silo.as_ref().and_then(|x| x.route).filter(|_| ne % 32 == 0 && ne <= 256 && self.silo_route).unwrap_or(self.k.route);
        ffi::check(unsafe { route(raw, logits.fp(), ids.ptr().cast::<i32>(), wts.fp(), t as i64, ne as i64, nu as i64) }, "route")?;
        // the routed experts' sum into `out`
        // SAFETY: plain size query.
        let col = unsafe { (self.k.q8_1_bytes)(ff as i64, 1) };
        let pk_few = self.pk.is_some() && w.pk.is_some() && self.few(t);
        let on_card = w.pk.is_none() && self.few(t) && self.mmvq_experts && !self.exact && self.silo_experts && col.is_multiple_of(36);
        let idv: Vec<usize> = if on_card || pk_few {
            Vec::new()
        } else {
            let mut idb = vec![0u8; t * nu * 4];
            ids.read(0, &mut idb)?;
            idb.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize).collect()
        };
        self.lap(5, &mut t0)?;
        out.fill(0)?;
        if let (true, Some(tails)) = (pk_few, w.pk.as_ref()) {
            let mm = ar.mark();
            let ys = ar.f32(t * nu * n)?;
            self.pack_experts_few(w, tails, h, &ids, &ys, t)?;
            // SAFETY: out t * n floats, ys t * nu * n, wts t * nu.
            ffi::check(unsafe { (self.k.moe_combine)(raw, out.fp(), ys.fp(), wts.fp(), t as i64, nu as i64, n as i64) }, "moe_combine")?;
            ar.rewind(mm);
        } else if let (Some(_), Some(tails)) = (self.pk, w.pk.as_ref()) {
            self.pack_experts_prompt(w, tails, h, t, &idv, &wts, &out)?;
        } else if let (true, Some(sf)) = (on_card, self.k.silo.as_ref()) {
            // the silo: one launch a matrix kind for the rows' 8 experts each, their matrices found by the ids on the card (a row's
            // experts on its own column: a verify pass's rows are the one-row passes', bit for bit)
            let mm = ar.mark();
            let ne_ = t * nu;
            let xq = self.quantize(h.fp(), t, n)?;
            let yg = ar.f32(ne_ * ff)?;
            let yu = ar.f32(ne_ * ff)?;
            let ys = ar.f32(ne_ * n)?;
            let idp = ids.ptr().cast::<i32>().cast_const();
            let xcol = (n / 32) as i64;
            // SAFETY: the experts' buffers hold n_expert strides; ids t * nu ids < n_expert (route's); xq t columns, yg / yu t * nu * ff, ys t * nu * n floats.
            unsafe {
                ffi::check((sf.experts)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), w.gate.stride as i64, idp, xq.ptr(), xcol, nu as i64, yg.fp(), n as i64, ff as i64, ne_ as i64), "experts gate")?;
                ffi::check((sf.experts)(raw, w.up.ty.code() as i32, w.up.buf.ptr(), w.up.stride as i64, idp, xq.ptr(), xcol, nu as i64, yu.fp(), n as i64, ff as i64, ne_ as i64), "experts up")?;
                ffi::check((self.k.swiglu)(raw, yg.fp(), yu.fp(), yg.fp(), (ne_ * ff) as i64), "swiglu")?;
            }
            let aq = self.quantize(yg.fp(), ne_, ff)?;
            // SAFETY: as above; aq t * nu columns of col bytes (36-byte blocks).
            unsafe {
                ffi::check((sf.experts)(raw, w.down.ty.code() as i32, w.down.buf.ptr(), w.down.stride as i64, idp, aq.ptr(), (col / 36) as i64, 1, ys.fp(), ff as i64, n as i64, ne_ as i64), "experts down")?;
                ffi::check((self.k.moe_combine)(raw, out.fp(), ys.fp(), wts.fp(), t as i64, nu as i64, n as i64), "moe_combine")?;
            }
            ar.rewind(mm);
        } else if w.pk.is_none() && t == 1 && self.mmvq_experts && !self.exact {
            let mm = ar.mark();
            let xq = self.quantize(h.fp(), 1, n)?;
            let yg = ar.f32(nu * ff)?;
            let yu = ar.f32(nu * ff)?;
            let ys = ar.f32(nu * n)?;
            for (kx, &ex) in idv.iter().enumerate() {
                self.mmvq_at(w.gate.ty, w.gate.ptr(ex), xq.ptr().cast_const().cast(), n, ff, 1, unsafe { yg.fp().add(kx * ff) })?;
                self.mmvq_at(w.up.ty, w.up.ptr(ex), xq.ptr().cast_const().cast(), n, ff, 1, unsafe { yu.fp().add(kx * ff) })?;
            }
            // SAFETY: yg / yu nu * ff floats.
            ffi::check(unsafe { (self.k.swiglu)(raw, yg.fp(), yu.fp(), yg.fp(), (nu * ff) as i64) }, "swiglu")?;
            let aq = self.quantize(yg.fp(), nu, ff)?;
            for (kx, &ex) in idv.iter().enumerate() {
                // SAFETY: column kx of aq (col bytes each), ys row kx.
                let (ap, yp) = unsafe { (aq.ptr().cast::<u8>().add(kx * col).cast_const(), ys.fp().add(kx * n)) };
                self.mmvq_at(w.down.ty, w.down.ptr(ex), ap, ff, n, 1, yp)?;
            }
            // SAFETY: out t * n floats, ys nu * n, wts nu.
            ffi::check(unsafe { (self.k.moe_combine)(raw, out.fp(), ys.fp(), wts.fp(), 1, nu as i64, n as i64) }, "moe_combine")?;
            ar.rewind(mm);
        } else if let (true, Some(pm)) = (self.gmoe && !self.few(t) && !self.exact, self.k.silo.as_ref().and_then(|s| s.pmoe.as_ref())) {
            self.experts_grouped(pm, w, h, t, &idv, &wts, &out)?;
        } else {
            let mut wb = vec![0u8; t * nu * 4];
            wts.read(0, &mut wb)?;
            let wv: Vec<f32> = wb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            // tokens by expert
            let mut by: Vec<Vec<(i32, f32)>> = vec![Vec::new(); ne];
            for (i, ex) in idv.iter().enumerate() {
                by[*ex].push(((i / nu) as i32, wv[i]));
            }
            let total: usize = by.iter().map(Vec::len).sum();
            let (mut flat_i, mut flat_w) = (Vec::with_capacity(total), Vec::with_capacity(total));
            for b in &by {
                for (r, wt) in b {
                    flat_i.push(*r);
                    flat_w.push(*wt);
                }
            }
            let idx_d = ar.bytes(total * 4)?;
            let wt_d = ar.bytes(total * 4)?;
            // SAFETY: plain ints / floats as bytes.
            unsafe {
                idx_d.write(0, std::slice::from_raw_parts(flat_i.as_ptr().cast::<u8>(), total * 4))?;
                wt_d.write(0, std::slice::from_raw_parts(flat_w.as_ptr().cast::<u8>(), total * 4))?;
            }
            let mut at = 0usize;
            for (ex, b) in by.iter().enumerate() {
                let cnt = b.len();
                if cnt == 0 {
                    continue;
                }
                let mm = ar.mark();
                let xe = ar.f32(cnt * n)?;
                let yg = ar.f32(cnt * ff)?;
                let yu = ar.f32(cnt * ff)?;
                let yd = ar.f32(cnt * n)?;
                // SAFETY: the idx / weight entries [at, at + cnt); h t * n floats, xe cnt * n, y* the products' rows.
                unsafe {
                    let ip = idx_d.ptr().cast::<i32>().cast_const().add(at);
                    let wp = wt_d.ptr().cast::<f32>().cast_const().add(at);
                    ffi::check((self.k.gather)(raw, h.fp(), ip, xe.fp(), cnt as i64, n as i64), "gather")?;
                    self.expert_prod(w, 0, ex, xe.fp(), cnt, yg.fp())?;
                    self.expert_prod(w, 1, ex, xe.fp(), cnt, yu.fp())?;
                    ffi::check((self.k.swiglu)(raw, yg.fp(), yu.fp(), yg.fp(), (cnt * ff) as i64), "swiglu")?;
                    self.expert_prod(w, 2, ex, yg.fp(), cnt, yd.fp())?;
                    ffi::check((self.k.scatter_add)(raw, out.fp(), yd.fp(), ip, wp, cnt as i64, n as i64), "scatter_add")?;
                }
                ar.rewind(mm);
                at += cnt;
            }
        }
        self.lap(6, &mut t0)?;
        tap(&format!("ffn_moe_out-{l}"), &out)?;
        // the shared expert, behind its sigmoid gate
        let sg = ar.f32(t * g.ff_shared)?;
        let su = ar.f32(t * g.ff_shared)?;
        let sd = ar.f32(t * n)?;
        let gl = ar.f32(t)?;
        let shg = ar.f32(t * n)?;
        self.matmul(&w.sh_gate, h, t, &sg)?;
        self.matmul(&w.sh_up, h, t, &su)?;
        // SAFETY: sg / su t * ff_shared floats; sd / shg t * n; gl t.
        unsafe {
            ffi::check((self.k.swiglu)(raw, sg.fp(), su.fp(), sg.fp(), (t * g.ff_shared) as i64), "swiglu")?;
        }
        self.matmul(&w.sh_down, &sg, t, &sd)?;
        // SAFETY: as above; h t * n floats, sh_gate_inp n.
        unsafe {
            ffi::check((self.k.dot_rows)(raw, h.fp(), w.sh_gate_inp.fp(), gl.fp(), t as i64, n as i64), "dot_rows")?;
        }
        shg.fill(0)?;
        // SAFETY: shg / sd t * n floats, gl t.
        unsafe {
            ffi::check((self.k.shared_add)(raw, shg.fp(), sd.fp(), gl.fp(), t as i64, n as i64), "shared_add")?;
        }
        tap(&format!("ffn_shexp_gated-{l}"), &shg)?;
        // SAFETY: out / shg t * n floats.
        ffi::check(unsafe { (self.k.add)(raw, out.fp(), shg.fp(), (t * n) as i64) }, "add")?;
        self.lap(7, &mut t0)?;
        tap(&format!("ffn_out-{l}"), &out)?;
        ar.rewind(m);
        Ok(out)
    }

    /// The FFN of a decode pass through the fused kernels, on h [t, n] and its Q8_1 blocks hq: its parts (the routed
    /// experts' rows and weights, the shared expert's row and gate logit), summed by the residual update that follows
    /// (combine_norm: moe_combine, shared_add, add as the plain path's)
    #[allow(clippy::too_many_arguments)]
    fn ffn_fz(&self, f: &ffi::Fuse, w: &Moe, h: &DevBuf, hq: &DevBuf, t: usize) -> Result<Tail> {
        let g = &self.g;
        let (n, ne, nu, ff, ffs) = (g.n_embd, g.n_expert, g.n_used, g.ff_exp, g.ff_shared);
        let ar = self.ar();
        let raw = self.raw();
        let ne_ = t * nu;
        let tail = Tail { ys: ar.f32(ne_ * n)?, wts: ar.f32(t * nu)?, sd: ar.f32(t * n)?, gl: ar.f32(t)? };
        let m = ar.mark();
        let mut t0 = None;
        self.lap(usize::MAX, &mut t0)?;
        let logits = ar.f32(t * ne)?;
        let ids = ar.bytes(t * nu * 4)?;
        self.matmul(&w.router, h, t, &logits)?;
        let route = self.k.silo.as_ref().and_then(|x| x.route).filter(|_| ne % 32 == 0 && ne <= 256 && self.silo_route).unwrap_or(self.k.route);
        // SAFETY: logits t * E floats, ids / wts t * K.
        ffi::check(unsafe { route(raw, logits.fp(), ids.ptr().cast::<i32>(), tail.wts.fp(), t as i64, ne as i64, nu as i64) }, "route")?;
        if let (Some(st), true) = (&self.moe_stats, t > 1) {
            // (NS_Q4_MOE_STATS: the rows' experts read back - a sync - and counted: pairs, distinct experts)
            let mut b = vec![0u8; t * nu * 4];
            ids.read(0, &mut b)?;
            let mut v: Vec<i32> = b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            v.sort_unstable();
            v.dedup();
            let mut st = st.lock().unwrap();
            let x = st.entry(t).or_insert((0, 0, 0));
            x.0 += (t * nu) as u64;
            x.1 += v.len() as u64;
            x.2 += 1;
        }
        self.lap(5, &mut t0)?;
        if let Some(tails) = &w.pk {
            self.pack_experts_few(w, tails, h, &ids, &tail.ys, t)?;
            self.lap(6, &mut t0)?;
            self.pack_shared_few(w, h, &tail.sd, t)?;
            // SAFETY: h t * n floats, sh_gate_inp n, gl t.
            ffi::check(unsafe { (self.k.dot_rows)(raw, h.fp(), w.sh_gate_inp.fp(), tail.gl.fp(), t as i64, n as i64) }, "dot_rows")?;
            self.lap(7, &mut t0)?;
            ar.rewind(m);
            return Ok(tail);
        }
        let sf = self.k.silo.as_ref().ok_or_else(|| e("no silo"))?;
        let yg = ar.f32(ne_ * ff)?;
        let yu = ar.f32(ne_ * ff)?;
        let aq = ar.bytes(self.q8_bytes(ff, ne_))?;
        let idp = ids.ptr().cast::<i32>().cast_const();
        let xcol = (n / 32) as i64;
        let dty = w.down.ty.code() as i32 | if self.q6_pair && w.down.ty == GType::Q6K { 0x100 } else { 0 };
        let col = self.q8_bytes(ff, 1);
        let pair_ok = w.gate.ty == w.up.ty && w.gate.stride == w.up.stride && matches!(w.gate.ty, GType::Q4K | GType::Q5K);
        let bad = |x: &[f32], y: &[f32]| x.iter().zip(y).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        // (a wide verify pass, NS_Q4_MOE_UNION_W: its rows' distinct experts each read once for up to 16 of the slots that
        // picked it - the same sums; NS_Q4_MOE_UNION: a few-row pass's the same way, 8 slots an entry)
        if let Some(wd) = self.wide_prod(t).filter(|_| self.wide_union > 0 && t >= self.wide_union && ne_ <= 256) {
            let uni = ar.bytes((1 + ne_ * 18) * 4)?;
            let up = uni.ptr().cast::<i32>();
            let nul = std::ptr::null_mut::<f32>();
            // SAFETY: as the per-slot calls below; uni 1 + ne_ x 18 ints (entries of 2 + 16).
            unsafe {
                ffi::check((wd.union_index)(raw, idp, ne_ as i64, up), "experts union index (wide)")?;
                if pair_ok {
                    ffi::check((wd.union)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), w.up.buf.ptr(), w.gate.stride as i64, up, hq.ptr(), xcol, nu as i64, yg.fp(), yu.fp(), n as i64, ff as i64, ne_ as i64), "experts union gate | up (wide)")?;
                } else {
                    ffi::check((wd.union)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), std::ptr::null(), w.gate.stride as i64, up, hq.ptr(), xcol, nu as i64, yg.fp(), nul, n as i64, ff as i64, ne_ as i64), "experts union gate (wide)")?;
                    ffi::check((wd.union)(raw, w.up.ty.code() as i32, w.up.buf.ptr(), std::ptr::null(), w.up.stride as i64, up, hq.ptr(), xcol, nu as i64, yu.fp(), nul, n as i64, ff as i64, ne_ as i64), "experts union up (wide)")?;
                }
            }
            if self.wide_verify {
                // (NS_Q4_WIDE_VERIFY: the per-slot kernels on the same inputs, every slot's outputs compared)
                let mm = ar.mark();
                let (g2, u2) = (ar.f32(ne_ * ff)?, ar.f32(ne_ * ff)?);
                // SAFETY: as the per-slot calls below.
                unsafe {
                    ffi::check((sf.experts)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), w.gate.stride as i64, idp, hq.ptr(), xcol, nu as i64, g2.fp(), n as i64, ff as i64, ne_ as i64), "experts gate")?;
                    ffi::check((sf.experts)(raw, w.up.ty.code() as i32, w.up.buf.ptr(), w.up.stride as i64, idp, hq.ptr(), xcol, nu as i64, u2.fp(), n as i64, ff as i64, ne_ as i64), "experts up")?;
                }
                let (a1, a2, b1, b2) = (yg.to_f32()?, g2.to_f32()?, yu.to_f32()?, u2.to_f32()?);
                eprintln!("[wide verify: experts of {t} rows ({ne_} slots): gate {} / up {} of {} outputs differ]", bad(&a1[..ne_ * ff], &a2), bad(&b1[..ne_ * ff], &b2), ne_ * ff);
                ar.rewind(mm);
            }
            // SAFETY: as above.
            unsafe {
                ffi::check((f.swiglu_q)(raw, yg.fp(), yu.fp(), aq.ptr(), (ne_ * ff) as i64), "swiglu_q")?;
                ffi::check((wd.union)(raw, dty, w.down.buf.ptr(), std::ptr::null(), w.down.stride as i64, up, aq.ptr(), (col / 36) as i64, 1, tail.ys.fp(), nul, ff as i64, n as i64, ne_ as i64), "experts union down (wide)")?;
            }
            if self.wide_verify {
                let mm = ar.mark();
                let d2 = ar.f32(ne_ * n)?;
                // SAFETY: as the per-slot calls below.
                ffi::check(unsafe { (sf.experts)(raw, dty, w.down.buf.ptr(), w.down.stride as i64, idp, aq.ptr(), (col / 36) as i64, 1, d2.fp(), ff as i64, n as i64, ne_ as i64) }, "experts down")?;
                let (a1, a2) = (tail.ys.to_f32()?, d2.to_f32()?);
                eprintln!("[wide verify: experts of {t} rows: down {} of {} outputs differ]", bad(&a1[..ne_ * n], &a2), ne_ * n);
                ar.rewind(mm);
            }
        } else if let Some(un) = sf.union.filter(|_| self.moe_union && t > 1 && ne_ <= 64) {
            let uni = ar.bytes((1 + 64 * 10) * 4)?;
            let up = uni.ptr().cast::<i32>();
            let nul = std::ptr::null_mut::<f32>();
            // SAFETY: as the per-slot calls below; uni 1 + 64 x 10 ints (ne_ <= 64 slots).
            unsafe {
                ffi::check((un.0)(raw, idp, ne_ as i64, up), "experts union index")?;
                if w.gate.ty == w.up.ty && w.gate.stride == w.up.stride && matches!(w.gate.ty, GType::Q4K | GType::Q5K) {
                    ffi::check((un.1)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), w.up.buf.ptr(), w.gate.stride as i64, up, hq.ptr(), xcol, nu as i64, yg.fp(), yu.fp(), n as i64, ff as i64, ne_ as i64), "experts union gate | up")?;
                } else {
                    ffi::check((un.1)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), std::ptr::null(), w.gate.stride as i64, up, hq.ptr(), xcol, nu as i64, yg.fp(), nul, n as i64, ff as i64, ne_ as i64), "experts union gate")?;
                    ffi::check((un.1)(raw, w.up.ty.code() as i32, w.up.buf.ptr(), std::ptr::null(), w.up.stride as i64, up, hq.ptr(), xcol, nu as i64, yu.fp(), nul, n as i64, ff as i64, ne_ as i64), "experts union up")?;
                }
                ffi::check((f.swiglu_q)(raw, yg.fp(), yu.fp(), aq.ptr(), (ne_ * ff) as i64), "swiglu_q")?;
                ffi::check((un.1)(raw, dty, w.down.buf.ptr(), std::ptr::null(), w.down.stride as i64, up, aq.ptr(), (col / 36) as i64, 1, tail.ys.fp(), nul, ff as i64, n as i64, ne_ as i64), "experts union down")?;
            }
        } else {
            // SAFETY: the experts' buffers hold n_expert strides; ids t * nu ids < n_expert (route's); hq t columns, yg / yu ne_ * ff floats, aq their blocks, ys ne_ * n.
            unsafe {
                if w.gate.ty == w.up.ty && w.gate.stride == w.up.stride && matches!(w.gate.ty, GType::Q4K | GType::Q5K) {
                    ffi::check((f.experts_pair)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), w.up.buf.ptr(), w.gate.stride as i64, idp, hq.ptr(), xcol, nu as i64, yg.fp(), yu.fp(), n as i64, ff as i64, ne_ as i64), "experts gate | up")?;
                } else {
                    ffi::check((sf.experts)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), w.gate.stride as i64, idp, hq.ptr(), xcol, nu as i64, yg.fp(), n as i64, ff as i64, ne_ as i64), "experts gate")?;
                    ffi::check((sf.experts)(raw, w.up.ty.code() as i32, w.up.buf.ptr(), w.up.stride as i64, idp, hq.ptr(), xcol, nu as i64, yu.fp(), n as i64, ff as i64, ne_ as i64), "experts up")?;
                }
                ffi::check((f.swiglu_q)(raw, yg.fp(), yu.fp(), aq.ptr(), (ne_ * ff) as i64), "swiglu_q")?;
                // (NS_Q4_Q6_PAIR: the silo's Q6_K down rows two a sub-group, moe.cpp q6k_experts_t - the same sums)
                ffi::check((sf.experts)(raw, dty, w.down.buf.ptr(), w.down.stride as i64, idp, aq.ptr(), (col / 36) as i64, 1, tail.ys.fp(), ff as i64, n as i64, ne_ as i64), "experts down")?;
            }
        }
        self.lap(6, &mut t0)?;
        let sg = ar.f32(t * ffs)?;
        let su = ar.f32(t * ffs)?;
        let sq = ar.bytes(self.q8_bytes(ffs, t))?;
        self.mm_many(f, &[(&w.sh_gate, &sg), (&w.sh_up, &su)], h, hq, t)?;
        // SAFETY: sg / su t * ffs floats, sq their blocks.
        ffi::check(unsafe { (f.swiglu_q)(raw, sg.fp(), su.fp(), sq.ptr(), (t * ffs) as i64) }, "swiglu_q")?;
        self.mm_q(&w.sh_down, &sg, &sq, t, &tail.sd)?;
        // SAFETY: h t * n floats, sh_gate_inp n, gl t.
        ffi::check(unsafe { (self.k.dot_rows)(raw, h.fp(), w.sh_gate_inp.fp(), tail.gl.fp(), t as i64, n as i64) }, "dot_rows")?;
        self.lap(7, &mut t0)?;
        ar.rewind(m);
        Ok(tail)
    }

    /// A prompt pass's routed experts grouped by expert (the silo's XMX tiles, NS_Q4_GMOE): the rows in expert order as half,
    /// one launch a projection over every expert's tiles, the down rows back to (token, rank) order, then the weighted sum
    #[allow(clippy::too_many_arguments)]
    fn experts_grouped(&self, pm: &ffi::PMoe, w: &Moe, h: &DevBuf, t: usize, idv: &[usize], wts: &DevBuf, out: &DevBuf) -> Result<()> {
        let g = &self.g;
        let (n, ne, nu, ff) = (g.n_embd, g.n_expert, g.n_used, g.ff_exp);
        let raw = self.raw();
        let ar = self.ar();
        // SAFETY: plain query.
        let mt = unsafe { (pm.tile_rows)() } as usize;
        let total = t * nu;
        let mut start = vec![0usize; ne + 1];
        for &x in idv {
            start[x + 1] += 1;
        }
        for x in 0..ne {
            start[x + 1] += start[x];
        }
        // [rows: each entry's token | orig: its (token, rank) slot | tiles: (expert, first entry, entries)]
        let mut fill = start.clone();
        let mut buf = vec![0i32; 2 * total];
        for (i, &x) in idv.iter().enumerate() {
            let at = fill[x];
            buf[at] = (i / nu) as i32;
            buf[total + at] = i as i32;
            fill[x] += 1;
        }
        let mut ntiles = 0;
        for x in 0..ne {
            let mut a = start[x];
            while a < start[x + 1] {
                let m = mt.min(start[x + 1] - a);
                buf.extend_from_slice(&[x as i32, a as i32, m as i32]);
                a += m;
                ntiles += 1;
            }
        }
        let m0 = ar.mark();
        let lists = ar.bytes(buf.len() * 4)?;
        // SAFETY: plain ints as bytes.
        lists.write_async(0, unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len() * 4) })?;
        let pad = total + mt;
        let xe = ar.bytes(pad * n * 2)?;
        let yg = ar.f32(total * ff)?;
        let yu = ar.f32(total * ff)?;
        let ge = ar.bytes(pad * ff * 2)?;
        let ys = ar.f32(total * n)?;
        let lp = lists.ptr().cast::<i32>().cast_const();
        // SAFETY: lists holds rows [total], orig [total], tiles [ntiles][3]; h t * n floats; xe pad * n halves; yg / yu total * ff floats, ge pad * ff halves
        // (its rows past total are read by the last tile's products and never written out: rows of a product are independent), ys total * n floats;
        // the experts' buffers hold n_expert strides.
        unsafe {
            let tiles = lp.add(2 * total);
            ffi::check((pm.gather_f16)(raw, h.fp(), lp, total as i64, pad as i64, n as i64, xe.ptr()), "gather_f16")?;
            ffi::check((pm.gemm)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), w.gate.stride as i64, tiles, ntiles as i64, xe.ptr(), n as i64, ff as i64, yg.fp(), std::ptr::null()), "moe_gemm gate")?;
            ffi::check((pm.gemm)(raw, w.up.ty.code() as i32, w.up.buf.ptr(), w.up.stride as i64, tiles, ntiles as i64, xe.ptr(), n as i64, ff as i64, yu.fp(), std::ptr::null()), "moe_gemm up")?;
            ffi::check((self.k.swiglu)(raw, yg.fp(), yu.fp(), yg.fp(), (total * ff) as i64), "swiglu")?;
            ffi::check((self.k.to_f16)(raw, yg.fp(), ge.ptr().cast::<u16>(), (total * ff) as i64), "to_f16")?;
            ffi::check((pm.gemm)(raw, w.down.ty.code() as i32, w.down.buf.ptr(), w.down.stride as i64, tiles, ntiles as i64, ge.ptr(), ff as i64, n as i64, ys.fp(), lp.add(total)), "moe_gemm down")?;
            ffi::check((self.k.moe_combine)(raw, out.fp(), ys.fp(), wts.fp(), t as i64, nu as i64, n as i64), "moe_combine")?;
        }
        ar.rewind(m0);
        Ok(())
    }

    // ---- a pass

    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n = self.g.n_embd;
        let row = self.embd.ty.bytes(n as u64).ok_or_else(|| e("the embedding's rows"))? as usize;
        let mut out = vec![0f32; tokens.len() * n];
        let mut buf = vec![0u8; row];
        for (i, &t) in tokens.iter().enumerate() {
            // (a picture's cell: its row written below)
            if vision::is_image(t) {
                continue;
            }
            if t as usize >= self.g.n_vocab {
                return Err(e(format!("token {t} is past the vocabulary of {}", self.g.n_vocab)));
            }
            self.f.read_into(&self.embd, t as u64 * row as u64, &mut buf).map_err(|x| e(x.0))?;
            if self.embd.ty == GType::Q8_0 {
                ple::decode_q8_row(&buf, &mut out[i * n..(i + 1) * n]);
            } else {
                ple::decode_row(&self.embd_levels, &buf, &mut out[i * n..(i + 1) * n]);
            }
        }
        if tokens.iter().any(|t| vision::is_image(*t)) {
            self.put_images(tokens, &mut out)?;
        }
        Ok(out)
    }

    /// The pictures' rows written over `out` ([t][n_embd]) at their cells among `tokens` (made already: `image_rows`)
    fn put_images(&self, tokens: &[u32], out: &mut [f32]) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_Q4_VISION)"))?;
        let ne = self.g.n_embd;
        let mut i = 0;
        while i < tokens.len() {
            if !vision::is_image(tokens[i]) {
                i += 1;
                continue;
            }
            // a run of one picture's cells, one after another in its span
            let (key, k0) = (vision::key_of(tokens[i]), vision::pos_of(tokens[i]));
            let mut j = i + 1;
            while j < tokens.len() && vision::is_image(tokens[j]) && vision::key_of(tokens[j]) == key && vision::pos_of(tokens[j]) == k0 + (j - i) {
                j += 1;
            }
            let img = vis.image(tokens[i])?;
            let rows = img.rows.lock().unwrap().clone().ok_or_else(|| e("a picture's rows not made"))?;
            let (a, b) = (k0 * ne, (k0 + j - i) * ne);
            if b > rows.len() {
                return Err(e(format!("an image position {} past its span of {}", k0 + j - i - 1, rows.len() / ne)));
            }
            out[i * ne..j * ne].copy_from_slice(&rows[a..b]);
            i = j;
        }
        Ok(())
    }

    /// The ids the engram hashes: a picture's cells are `<|image_pad|>` (what the model's processor leaves in their place)
    fn ple_ids<'a>(&self, tokens: &'a [u32]) -> std::borrow::Cow<'a, [u32]> {
        if !tokens.iter().any(|t| vision::is_image(*t)) {
            return std::borrow::Cow::Borrowed(tokens);
        }
        let pad = (if self.g.image_token != 0 { self.g.image_token } else { self.g.ple_eos }) as u32;
        std::borrow::Cow::Owned(tokens.iter().map(|t| if vision::is_image(*t) { pad } else { *t }).collect())
    }

    /// The rotary positions of cells p0 .. p0 + t (and of the blocks of 4 cells those complete) from the session's pictures'
    /// spans, on the card; None for a session of text only (its cells at their own places: the plain kernels)
    fn rope_rows(&self, s: &Session, p0: usize, t: usize) -> Result<Option<RopeRows>> {
        if s.spans.is_empty() {
            return Ok(None);
        }
        let ar = self.ar();
        let put = |cells: &mut dyn Iterator<Item = usize>| -> Result<DevBuf> {
            let v: Vec<u8> = cells.flat_map(|c| vision::rope_of(&s.spans, c)).flat_map(|x| x.to_le_bytes()).collect();
            let b = ar.bytes(v.len().max(4))?;
            b.write(0, &v)?;
            Ok(b)
        };
        let rows = put(&mut (p0..p0 + t))?;
        let (b0, b1) = (p0 / self.g.kpool, (p0 + t) / self.g.kpool);
        let pools = if b1 > b0 { Some(put(&mut (b0..b1).map(|b| b * self.g.kpool))?) } else { None };
        Ok(Some(RopeRows { rows, pools }))
    }

    /// The pictures' spans of the cells `tokens` take from p0 on: each picture's first cell opens its span (a pass that
    /// begins inside one finds it among the session's)
    fn add_spans(&self, s: &mut Session, p0: usize, tokens: &[u32]) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_Q4_VISION)"))?;
        for (i, &t) in tokens.iter().enumerate() {
            if !vision::is_image(t) {
                continue;
            }
            let k = vision::pos_of(t);
            if k == 0 {
                let sp = vision::Span::of(p0 + i, &vis.image(t)?.plan);
                if !s.spans.contains(&sp) {
                    s.spans.retain(|x| x.start < sp.start);
                    s.spans.push(sp);
                }
            } else if !s.spans.iter().any(|x| x.start + k == p0 + i && k < x.len) {
                return Err(e(format!("a picture's cell {k} at {} without its first cell before it", p0 + i)));
            }
        }
        Ok(())
    }

    /// One forward pass of at most a chunk: the last `n_out` rows' logits
    /// Before a pass of t rows at p0: whether its QSA layers use the cache of picked host pools (NS_Q4_KV_DCACHE) - a few-row
    /// pass once complete pools live in the host tier. A cached pool's cells are all below the pass that cached it, written
    /// for good unless positions go back; a prompt pass reuses the stage's slots. Either leaves the cache to be cleared first
    fn dc_begin(&self, s: &mut Session, t: usize, p0: usize) -> Result<()> {
        let ndev = s.qsa.first().map_or(0, |c| c.ndev);
        let Some(dc) = s.dc.as_mut() else { return Ok(()) };
        dc.on = false;
        if !self.few(t) || p0 < dc.hi {
            dc.dirty = true;
        }
        if !self.few(t) || ndev == 0 || p0 < ndev + self.g.kpool {
            return Ok(());
        }
        if dc.dirty {
            for l in &dc.layers {
                l.map.fill(0xff)?;
                l.owner.fill(0xff)?;
                l.stamp.fill(0)?;
                l.state.fill(0)?;
            }
            dc.dirty = false;
        }
        dc.hi = p0;
        dc.on = true;
        Ok(())
    }

    fn pass(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap, graph_ok: bool) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        let g = &self.g;
        let t = tokens.len();
        if t == 0 {
            return Err(e("an empty pass"));
        }
        if t > self.chunk {
            return Err(e(format!("a pass of {t} rows: at most {}", self.chunk)));
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!("context full: {} + {t} past {}", s.pos, s.max_ctx)));
        }
        // (a verify pass of more than 8 rows: the few-row path 8 rows at a time - each row a one-row pass's numbers)
        let wide = s.mtp.as_ref().is_some_and(|m| m.verify) && t <= IO_ROWS;
        let _wide = self.wide_mode(if wide { t } else { 1 });
        let n_out = n_out.min(t);
        // the pictures' rows (the tower in the arena) and spans first
        let pictures = tokens.iter().any(|x| vision::is_image(*x));
        if pictures {
            self.image_rows_for(tokens)?;
            let p0 = s.pos;
            self.add_spans(s, p0, tokens)?;
        }
        if graph_ok && !pictures && self.graphed(s, t, n_out) {
            match self.pass_graphed(s, tokens[0]) {
                Ok(v) => return Ok(v),
                // a recording that failed ran nothing: the pass runs eager below
                Err(_) if self.graphs_off.load(Relaxed) => {}
                Err(x) => return Err(x),
            }
        }
        let t_start = std::time::Instant::now();
        let (n, hcn) = (g.n_embd, g.hc);
        let p0 = s.pos;
        self.dc_begin(s, tokens.len(), p0)?;
        let ar = self.ar();
        ar.reset();
        let prev = s.prev;
        let gs = match self.gprof.is_some() {
            true => {
                self.gset(GK_PASS, self.prof_key(t, p0));
                Some(self.stamp()?)
            }
            false => None,
        };
        let emb_host = self.embed(tokens)?;
        let rp = self.rope_rows(s, p0, t)?;
        let r = ar.f32(t * hcn * n)?;
        let emb = ar.f32(t * n)?;
        // SAFETY: plain floats as bytes.
        emb.write_async(0, unsafe { std::slice::from_raw_parts(emb_host.as_ptr().cast::<u8>(), emb_host.len() * 4) })?;
        tap("model.input_embed", &emb)?;
        // SAFETY: emb t * n floats, r t * 4 * n.
        ffi::check(unsafe { (self.k.bcast)(self.raw(), emb.fp(), r.fp(), t as i64, hcn as i64, n as i64) }, "bcast")?;
        tap("hc_init", &r)?;
        let res = self.layers_fwd(s, &r, t, p0, tokens, &mut *tap, None, None, rp.as_ref());
        if let Err(x) = res {
            // the state of the layers run so far is not the conversation's any more: make the failure visible, not silent
            self.gpu.sync().ok();
            return Err(x);
        }
        if self.mtp.is_some() && s.mtp.is_some() {
            if let Err(x) = self.mtp_follow(s, &r, t, p0, tokens, None) {
                self.gpu.sync().ok();
                return Err(x);
            }
        }
        if !s.mtp.as_ref().is_some_and(|m| m.verify) {
            // (a verify pass's tokens are counted by `step`, the ones it keeps; its rows enter the DFlash2 ring there too)
            self.note_tokens(s, tokens);
            if let Err(x) = self.df_context(s, 0, t, p0) {
                self.gpu.sync().ok();
                return Err(x);
            }
        }
        if let Some(m) = s.mtp.as_mut() {
            m.before = m.verify.then(|| (p0, prev, tokens.to_vec()));
            m.verify = false;
        }
        s.pos += t;
        s.last_rows = t;
        s.prev = {
            let mut p = prev;
            for tk in self.ple_ids(tokens).iter() {
                p = [p[1], *tk as i32];
            }
            p
        };
        if n_out == 0 {
            self.gpu.sync()?;
            return Ok(Vec::new());
        }
        // the head on the last n_out rows
        let rows = unsafe { r.fp().add((t - n_out) * hcn * n) };
        let logits = ar.f32(n_out * g.n_vocab)?;
        self.head_fwd(rows, n_out, logits.fp(), &mut *tap)?;
        tap("result_output", &logits)?;
        if let Some(a) = gs {
            let b = self.stamp()?;
            self.gnote(GP_WHOLE, a, b);
        }
        let queued = t_start.elapsed().as_secs_f64();
        let all = logits.to_f32()?;
        self.gread()?;
        if let (Some(h), true) = (&self.host_prof, t == 1) {
            let mut h = h.lock().unwrap();
            h.0 += queued;
            h.1 += t_start.elapsed().as_secs_f64();
            h.2 += 1;
        }
        Ok(all.chunks(g.n_vocab).map(<[f32]>::to_vec).collect())
    }

    /// The layers of a pass on the streams `r` [t, 4, n] at positions p0..; `gp`: a recorded pass's (positions on the card),
    /// `ple_in`: its engram rows, already on the card
    #[allow(clippy::too_many_arguments)]
    fn layers_fwd(&self, s: &mut Session, r: &DevBuf, t: usize, p0: usize, tokens: &[u32], tap: Tap, gp: Option<GPass>, ple_in: Option<&DevBuf>, rp: Option<&RopeRows>) -> Result<()> {
        let g = &self.g;
        let ar = self.ar();
        let (mut gi, mut qi) = (0, 0);
        // the fused decode path: the streams' norm for the next mixer (and its blocks) made by the residual update before it
        let fz = self.fz(t);
        let xb = match fz {
            Some(_) => Some((ar.f32(t * g.hc * g.n_embd)?, ar.bytes(self.q8_bytes(g.hc * g.n_embd, t))?)),
            None => None,
        };
        // a pack's prompt pass: the streams' norm as the matrix unit's row tiles, made by the residual update before the mixer
        let pf = match self.pk.is_some() && self.pack_phc && !self.few(t) {
            true => Some(ar.bytes(t.div_ceil(32) * 32 * g.hc * g.n_embd * 2)?),
            false => None,
        };
        let mut normed = false;
        for l in 0..g.n_layer {
            let lw = &self.layers[l];
            if l == g.ple_layer {
                self.timed(0, || self.ple_block(s, l, r, t, tokens, &mut *tap, ple_in))?;
                normed = false;
            }
            let m = ar.mark();
            let (mixed, mq, inj) = if let (Some(f), Some((xn, xq))) = (fz, xb.as_ref()) {
                if !normed {
                    self.timed(1, || self.combine_norm(f, r, None, None, None, Some(&lw.hc_attn.norm), xn, xq, t))?;
                }
                let (a, b, c) = self.timed(1, || self.hc_mix_fz(f, &lw.hc_attn, xn, xq, t))?;
                (a, Some((f, b)), c)
            } else if let Some(xa) = &pf {
                if !normed {
                    self.timed(1, || self.pack_phc_norm(r, None, Some(&lw.hc_attn.norm), xa, t))?;
                }
                let (a, c) = self.timed(1, || self.pack_phc_mix(&lw.hc_attn, xa, t))?;
                (a, None, c)
            } else {
                let (a, c) = self.timed(1, || self.hc_mix(&lw.hc_attn, r.fp(), t, &mut *tap, &format!("-{l}")))?;
                (a, None, c.ok_or_else(|| e("hc inject"))?)
            };
            let mq = mq.as_ref().map(|(f, b)| (*f, b));
            tap(&format!("hc_mixed-{l}"), &mixed)?;
            let cur = match &lw.mix {
                Mixer::Gdn(a) => {
                    let snap = s.mtp.as_ref().filter(|m| m.verify && (2..=self.vmax() + 1).contains(&t)).map(|m| &m.snaps[gi]);
                    // (a wide verify pass: more rows than snapshots - the state before it and the scan's inputs kept instead)
                    let wide = s.mtp.as_ref().filter(|m| m.verify && t > self.vmax() + 1 && t <= IO_ROWS).and_then(|m| m.wide.get(gi));
                    let o = self.timed(2, || self.gdn_layer(a, &s.gdn[gi], snap, wide, l, &mixed, t, &mut *tap, mq))?;
                    gi += 1;
                    tap(&format!("linear_attn_out-{l}"), &o)?;
                    o
                }
                Mixer::Qsa(a) => {
                    let dcl = match (s.dc.as_ref().filter(|d| d.on && self.few(t)), s.stage.as_ref()) {
                        (Some(d), Some(st)) => d.layers.get(qi).map(|x| (x, st, qi * d.per, d.per)),
                        _ => None,
                    };
                    let o = self.timed(3, || self.qsa_layer(a, &s.qsa[qi], s.stage.as_ref(), dcl, s.topk_scr.as_ref(), &mixed, t, p0, l, &mut *tap, gp, mq, rp))?;
                    qi += 1;
                    tap(&format!("attn_output-{l}"), &o)?;
                    o
                }
            };
            if let (Some(f), Some((xn, xq))) = (fz, xb.as_ref()) {
                self.timed(4, || self.combine_norm(f, r, Some(&cur), None, Some(&inj), Some(&lw.hc_ffn.norm), xn, xq, t))?;
                normed = true;
            } else if let Some(xa) = &pf {
                self.timed(4, || self.pack_phc_norm(r, Some((&cur, &inj)), Some(&lw.hc_ffn.norm), xa, t))?;
                normed = true;
            } else {
                self.timed(4, || self.hc_combine(r, &cur, &inj, t))?;
            }
            ar.rewind(m);
            let m = ar.mark();
            if let (Some(f), Some((xn, xq))) = (fz, xb.as_ref()) {
                let (mixed, mq, inj) = self.timed(1, || self.hc_mix_fz(f, &lw.hc_ffn, xn, xq, t))?;
                tap(&format!("hc_mixed-{l}#2"), &mixed)?;
                let tail = self.ffn_fz(f, &lw.moe, &mixed, &mq, t)?;
                // the next layer's attention norm with the update (not before the engram block, which changes the streams first)
                let next = self.layers.get(l + 1).filter(|_| l + 1 != g.ple_layer).map(|x| &x.hc_attn.norm);
                self.timed(4, || self.combine_norm(f, r, None, Some(&tail), Some(&inj), next, xn, xq, t))?;
                normed = next.is_some();
            } else if let Some(xa) = &pf {
                let (mixed, inj) = self.timed(1, || self.pack_phc_mix(&lw.hc_ffn, xa, t))?;
                tap(&format!("hc_mixed-{l}#2"), &mixed)?;
                let cur = self.ffn(&lw.moe, l, &mixed, t, &mut *tap)?;
                let next = self.layers.get(l + 1).filter(|_| l + 1 != g.ple_layer).map(|x| &x.hc_attn.norm);
                self.timed(4, || self.pack_phc_norm(r, Some((&cur, &inj)), next, xa, t))?;
                normed = next.is_some();
            } else {
                let (mixed, inj) = self.timed(1, || self.hc_mix(&lw.hc_ffn, r.fp(), t, &mut *tap, &format!("-{l}#2")))?;
                let inj = inj.ok_or_else(|| e("hc inject"))?;
                tap(&format!("hc_mixed-{l}#2"), &mixed)?;
                let cur = self.ffn(&lw.moe, l, &mixed, t, &mut *tap)?;
                self.timed(4, || self.hc_combine(r, &cur, &inj, t))?;
            }
            tap(&format!("l_last-{l}"), r)?;
            self.df_tap(s, l, r, t)?;
            ar.rewind(m);
        }
        Ok(())
    }

    /// The head on the streams of `n_out` rows at `rows`: logits [n_out, vocab] into `logits`
    fn head_fwd(&self, rows: *const f32, n_out: usize, logits: *mut f32, tap: Tap) -> Result<()> {
        self.timed(8, || {
            let (mixed, _) = self.hc_mix(&self.head, rows, n_out, &mut *tap, "")?;
            tap("result_norm", &mixed)?;
            if self.output.sc.is_some() {
                return self.pack_prod(&[(&self.output, logits, self.output.rows, 0)], mixed.fp(), n_out);
            }
            self.prod(self.output.ty, self.output.ptr(), self.output.rows, self.output.cols, mixed.fp(), n_out, logits)
        })
    }

    /// After a main pass of t rows at p0 (streams `r`): the drafter's cache rows it has not got yet - row q is (token q, the
    /// main model's streams at q - 1) - and the streams kept for the next draft (and a rollback)
    /// `dev`: a recorded verify pass's - the pass's embedding rows on the card and the positions of its first row; the
    /// drafter's rows start one row in after a draft (the draft filled row p0), at the first after a copy chain (no draft)
    fn mtp_follow(&self, s: &mut Session, r: &DevBuf, t: usize, p0: usize, tokens: &[u32], dev: Option<(*const f32, GPass)>) -> Result<()> {
        let hb = self.g.hc * self.g.n_embd * 4;
        let q0 = s.mtp.as_ref().ok_or_else(|| e("no mtp state"))?.pos.max(p0);
        if dev.is_some() && q0 > p0 + 1 {
            return Err(e("a recorded verify pass needs the drafter at most one row behind"));
        }
        // SAFETY: the positions buffer holds IO_ROWS rows; q0 - p0 <= 1 < t.
        let dev = dev.map(|(p, x)| (p, unsafe { GPass { pos: x.pos.add(q0 - p0), pos3: x.pos3.add(3 * (q0 - p0)), pools: x.pools } }));
        if q0 < p0 + t {
            let ar = self.ar();
            let mk = ar.mark();
            let tm = p0 + t - q0;
            let hin = ar.f32(tm * hb / 4)?;
            // (two copies at most: a copy a row was ~1 ms each, 2 s on a 2,048-row pass)
            if q0 == p0 {
                let m = s.mtp.as_ref().ok_or_else(|| e("no mtp state"))?;
                hin.copy_within(0, &m.h, 0, hb)?;
                if tm > 1 {
                    hin.copy_within(hb, r, 0, (tm - 1) * hb)?;
                }
            } else {
                hin.copy_within(0, r, (q0 - 1 - p0) * hb, tm * hb)?;
            }
            // SAFETY: the pass's embedding rows hold t rows of n floats; q0 - p0 < t.
            let emb = dev.map(|(p, _)| unsafe { p.add((q0 - p0) * self.g.n_embd) });
            self.mtp_rows(s, &tokens[q0 - p0..], emb, &hin, q0, dev.map(|x| x.1), MtpOut::Fill, None)?;
            ar.rewind(mk);
        }
        let m = s.mtp.as_mut().ok_or_else(|| e("no mtp state"))?;
        m.h.copy_within(0, r, (t - 1) * hb, hb)?;
        if t <= IO_ROWS {
            m.hrows.copy_within(0, r, 0, t * hb)?;
        }
        m.pos = p0 + t;
        Ok(())
    }

    /// The drafter over rows q0.. (tokens, the main streams before each `hin` [rows, 4, n]): its cache filled, and per
    /// `out` the last row's logits read back or its greedy token written to the card (both over the drafter's part of the
    /// vocabulary: [`Self::draft_token`] maps an index back to its id). `emb`: the rows' embeddings already on the card,
    /// `gp`: the first row's position on the card (both: a recorded pass); `hout`: the last row's output streams (the next
    /// chained draft's h) copied there
    #[allow(clippy::too_many_arguments)]
    fn mtp_rows(&self, s: &mut Session, tokens: &[u32], emb: Option<*const f32>, hin: &DevBuf, q0: usize, gp: Option<GPass>, out: MtpOut, hout: Option<&DevBuf>) -> Result<Option<Vec<f32>>> {
        let g = &self.g;
        let w = self.mtp.as_ref().ok_or_else(|| e("no mtp"))?;
        let cat = self.k.silo.as_ref().and_then(|x| x.cat_streams).ok_or_else(|| e("no cat_streams"))?;
        let (n, hcn, tm) = (g.n_embd, g.hc, tokens.len());
        let raw = self.raw();
        let ar = self.ar();
        let mk = ar.mark();
        let gs = match self.gprof.is_some() {
            true => {
                let a = self.stamp()?;
                let outer = *self.gctx.lock().unwrap();
                self.gset(if outer.0 == GK_DRAFT { GK_DRAFT } else { GK_MTP }, self.prof_key(tm, q0));
                Some((a, outer))
            }
            false => None,
        };
        let ebp = match emb {
            Some(p) => p,
            None => {
                let e_host = self.embed(tokens)?;
                let eb = ar.f32(tm * n)?;
                // SAFETY: plain floats as bytes.
                eb.write_async(0, unsafe { std::slice::from_raw_parts(e_host.as_ptr().cast::<u8>(), e_host.len() * 4) })?;
                eb.fp().cast_const()
            }
        };
        let rp = self.rope_rows(s, q0, tm)?;
        let en = ar.f32(tm * n)?;
        let hn = ar.f32(tm * hcn * n)?;
        let xc = ar.f32(tm * hcn * 2 * n)?;
        let res = ar.f32(tm * hcn * n)?;
        // SAFETY: eb / en tm * n floats, hin / hn tm * 4 * n, xc tm * 4 * 2n; the norms n and 4 * n.
        unsafe {
            ffi::check((self.k.hc_norm)(raw, ebp, w.enorm.fp(), en.fp(), tm as i64, 1, n as i64, g.eps), "mtp enorm")?;
            ffi::check((self.k.hc_norm)(raw, hin.fp(), w.hnorm.fp(), hn.fp(), tm as i64, hcn as i64, n as i64, g.eps), "mtp hnorm")?;
            ffi::check(cat(raw, en.fp(), hn.fp(), xc.fp(), tm as i64, hcn as i64, n as i64), "mtp cat")?;
        }
        self.matmul(&w.eh, &xc, tm * hcn, &res)?;
        let lw = &w.layer;
        let l = g.n_layer;
        let nq = s.qsa.len() - 1;
        let noop: Tap = &mut |_, _| Ok(());
        let m1 = ar.mark();
        let (mixed, inj) = self.hc_mix(&lw.hc_attn, res.fp(), tm, &mut *noop, "")?;
        let inj = inj.ok_or_else(|| e("hc inject"))?;
        let Mixer::Qsa(a) = &lw.mix else { return Err(e("the MTP block is not QSA")) };
        let cur = self.qsa_layer(a, &s.qsa[nq], s.stage.as_ref(), None, s.topk_scr.as_ref(), &mixed, tm, q0, l, &mut *noop, gp, None, rp.as_ref())?;
        self.hc_combine(&res, &cur, &inj, tm)?;
        ar.rewind(m1);
        let m2 = ar.mark();
        let (mixed, inj) = self.hc_mix(&lw.hc_ffn, res.fp(), tm, &mut *noop, "")?;
        let inj = inj.ok_or_else(|| e("hc inject"))?;
        let cur = self.ffn(&lw.moe, l, &mixed, tm, &mut *noop)?;
        self.hc_combine(&res, &cur, &inj, tm)?;
        ar.rewind(m2);
        let hb = hcn * n * 4;
        if let Some(h) = hout {
            // (llama.cpp's graph_mtp: "the next draft step reads this residual as its h")
            h.copy_within(0, &res, (tm - 1) * hb, hb)?;
        }
        let res = match out {
            MtpOut::Fill => None,
            MtpOut::Logits | MtpOut::Argmax(_) => {
                let part = self.mtp_vocab.as_deref().filter(|_| !self.whole_head(s));
                let nv = part.map_or(g.n_vocab, |rs| rs.iter().map(|x| x.1).sum());
                let lg = ar.f32(nv)?;
                // SAFETY: the last row's streams.
                let last = unsafe { res.fp().add((tm - 1) * hcn * n) };
                let (mixed, _) = self.hc_mix(&w.head, last, 1, &mut *noop, "")?;
                let o = &self.output;
                match part {
                    _ if o.sc.is_some() => self.pack_head_rows(part.unwrap_or(&[(0, g.n_vocab)]), mixed.fp(), lg.fp())?,
                    Some(rs) => {
                        // the head's rows of each range: a product each over the stored matrix, no copy
                        let rb = o.ty.bytes(o.cols as u64).ok_or_else(|| e("row bytes"))? as usize;
                        let mut at = 0;
                        for &(a, cnt) in rs {
                            // SAFETY: rows [a, a + cnt) of the matrix (a range of the vocabulary), lg's floats [at, at + cnt).
                            self.prod(o.ty, unsafe { o.ptr().add(a * rb) }, cnt, o.cols, mixed.fp(), 1, unsafe { lg.fp().add(at) })?;
                            at += cnt;
                        }
                    }
                    None => self.prod(o.ty, o.ptr(), o.rows, o.cols, mixed.fp(), 1, lg.fp())?,
                }
                if let MtpOut::Argmax(dst) = out {
                    let am = self.k.silo.as_ref().and_then(|x| x.argmax).ok_or_else(|| e("no argmax"))?;
                    // SAFETY: lg nv floats, dst one int on the card (the caller's).
                    ffi::check(unsafe { am(raw, lg.fp(), nv as i64, dst) }, "argmax")?;
                    None
                } else {
                    Some(lg.to_f32()?)
                }
            }
        };
        if let Some((a, outer)) = gs {
            let b = self.stamp()?;
            self.gset(outer.0, outer.1);
            self.gnote(GP_MTP, a, b);
            if outer.0 == GK_DRAFT {
                self.gnote(GP_WHOLE, a, b);
            }
        }
        ar.rewind(mk);
        Ok(res)
    }

    /// A session of `cap` cells' VRAM besides its K / V: the states and pooled keys, the DFlash2 drafter's state, the room for
    /// verify passes past the snapshots
    fn fixed_for(&self, cap: usize) -> usize {
        fixed_bytes(&self.g, cap, self.g.n_qsa() + usize::from(self.mtp.is_some()), self.vmax()) + self.dflash.as_ref().map_or(0, |d| d.state_bytes()) + self.wide_bytes()
    }

    /// A session of `cap` cells' scratch for the silo's decode top-k: 8 rows for its pools, the graphs' rounding included
    /// (None: no such top-k)
    fn topk_scr_bytes(&self, cap: usize) -> Option<usize> {
        let g = &self.g;
        let (tsz, _) = self.k.silo.as_ref().and_then(|x| x.topk_dec).filter(|_| self.silo_topk && self.topk_dec)?;
        // SAFETY: a size query.
        Some(unsafe { tsz(8, (g.idx_top / g.kpool) as i64, (graph_pools(cap / g.kpool + 1, g.idx_top / g.kpool) + GRAPH_POOLS) as i64) })
    }

    /// The most rows a verify pass has: a copy chain's (NS_Q4_ECHO_ROWS) or the drafter's (its snapshots' + 1)
    fn wide_rows(&self) -> usize {
        self.echo_rows.max(self.vmax() + 1)
    }

    /// VRAM a session's room for verify passes past the snapshots takes: per DeltaNet layer the state and history before the
    /// pass and its scan / convolution inputs (WideGdn), the engram rows, the QSA layers' rows' keys, the rows' streams
    fn wide_bytes(&self) -> usize {
        let g = &self.g;
        if self.mtp.is_none() && self.dflash.is_none() {
            return 0;
        }
        let small = g.n_qsa() * IO_ROWS * g.idx_dim * 4 + IO_ROWS * g.hc * g.n_embd * 4;
        if self.wide_rows() <= self.vmax() + 1 {
            return small;
        }
        let per_gdn = g.gdn_v * g.gdn_d * g.gdn_d * 4 + (g.gdn_conv - 1) * g.conv_dim() * 4 + WideScan::bytes(g.gdn_v, g.gdn_d) + IO_ROWS * g.conv_dim() * 4;
        small + (g.n_layer - g.n_qsa()) * per_gdn + IO_ROWS * g.hc * g.n_embd * 4
    }

    /// The most rows past the first a verify pass has (its DeltaNet snapshots): the DFlash2 drafter's guesses, the MTP
    /// drafter's, none
    fn vmax(&self) -> usize {
        match (&self.dflash, &self.mtp) {
            (Some(d), _) => d.drafts,
            (None, Some(_)) => self.mtp_drafts,
            _ => 0,
        }
    }

    /// Whether this session's drafts take the whole head: no part, or more of its committed tokens outside the part than
    /// NS_Q4_MTP_VOCAB_FALLBACK's fraction (a language whose tokens the part lacks: its guesses would all miss)
    fn whole_head(&self, s: &Session) -> bool {
        self.mtp_vocab.is_none() || s.seen[1] as f64 > self.vocab_fallback * s.seen[0] as f64
    }

    /// Counts committed tokens against the drafter's part (`whole_head`)
    fn note_tokens(&self, s: &mut Session, toks: &[u32]) {
        if let Some(rs) = self.mtp_vocab.as_deref() {
            // (a picture's cells are neither: the drafter's part is of text)
            s.seen[0] += toks.iter().filter(|t| !vision::is_image(**t)).count() as u64;
            s.seen[1] += toks.iter().filter(|t| !vision::is_image(**t) && !in_part(rs, **t)).count() as u64;
        }
    }

    /// The token id of the drafter head's row i (the session's head: `whole_head`)
    fn draft_token(&self, s: &Session, i: usize) -> u32 {
        draft_id(self.mtp_vocab.as_deref().filter(|_| !self.whole_head(s)), i)
    }

    /// Adds a part of a drafting step's time (NS_Q4_MTP_PROF)
    fn mprof(&self, part: usize, t0: std::time::Instant) {
        if let Some(p) = &self.mtp_prof {
            p.lock().unwrap()[part] += t0.elapsed().as_secs_f64();
        }
    }

    /// After draft i (0-based) with the drafter's probability p for its guess (`prod`: the running product of 0.25 + 0.75 p
    /// over the chain, updated): whether the guess goes into the verify pass, and whether the chain goes on past it.
    /// NS_Q4_MTP_STOP="P,Q[,S]": the first guess is kept when p >= S; a later one when p >= P and the product >= Q (else it
    /// and the rest are dropped); the chain goes on past a kept guess only when it passes P / Q too. NS_Q4_MTP_GATE=G (the
    /// old switch) is P = G with Q = S = 0, the guess failing it kept. Only the guesses change: the committed tokens are the
    /// model's own either way
    fn draft_policy(&self, i: usize, p: f32, prod: &mut f32) -> (bool, bool) {
        *prod *= 0.25 + 0.75 * p;
        let st = &self.mtp_stop;
        let pass = p >= st.p && *prod >= st.q;
        let keep = if i == 0 { p >= st.s } else { pass || st.keep_failing };
        (keep, keep && pass)
    }

    /// The drafter's guesses at the k tokens after `x` (the pending token at position s.pos): its row at s.pos, greedy,
    /// then (k > 1) each next row from the guess before and the drafter's own output streams (a chain, as llama.cpp's
    /// and vLLM's MTP drafts). The drafter's cache counts as filled to s.pos + 1 only: the verify pass refills the chain's
    /// rows from the main model's streams
    fn mtp_draft(&self, s: &mut Session, x: u32, k: usize) -> Result<Vec<u32>> {
        let _w = self.work.lock().unwrap();
        let hb = self.g.hc * self.g.n_embd * 4;
        let p = s.pos;
        let mut out = Vec::with_capacity(k);
        let mut tok = x;
        let mut prod = 1.0f32;
        s.dprobs.clear();
        let gwas = self.gset(GK_DRAFT, 1);
        for i in 0..k {
            let ar = self.ar();
            ar.reset();
            let hin = ar.f32(hb / 4)?;
            let ho = ar.f32(hb / 4)?;
            {
                let m = s.mtp.as_ref().ok_or_else(|| e("no mtp state"))?;
                hin.copy_within(0, if i == 0 { &m.h } else { &m.hchain }, 0, hb)?;
            }
            let hout = (i + 1 < k).then_some(&ho);
            let (best, conf) = if self.k.silo.as_ref().is_some_and(|x| x.argmax.is_some()) {
                // the token found on the card: 8 bytes read back (its index and probability), not the 1 MB of logits
                let id = ar.bytes(8)?;
                self.mtp_rows(s, &[tok], None, &hin, p + i, None, MtpOut::Argmax(id.ptr().cast::<i32>()), hout)?;
                let mut b = [0u8; 8];
                id.read(0, &mut b)?;
                (i32::from_le_bytes([b[0], b[1], b[2], b[3]]).max(0) as usize, f32::from_le_bytes([b[4], b[5], b[6], b[7]]))
            } else {
                let lg = self.mtp_rows(s, &[tok], None, &hin, p + i, None, MtpOut::Logits, hout)?.ok_or_else(|| e("mtp logits"))?;
                let mut best = 0usize;
                for (i, v) in lg.iter().enumerate() {
                    if *v > lg[best] {
                        best = i;
                    }
                }
                (best, 1.0)
            };
            if i + 1 < k {
                let m = s.mtp.as_ref().ok_or_else(|| e("no mtp state"))?;
                m.hchain.copy_within(0, &ho, 0, hb)?;
            }
            tok = self.draft_token(s, best);
            let (keep, more) = self.draft_policy(i, conf, &mut prod);
            s.dprobs.push(conf);
            if keep {
                out.push(tok);
            }
            if !keep || !more {
                break;
            }
        }
        self.gset(gwas.0, gwas.1);
        self.gread()?;
        if let Some(m) = s.mtp.as_mut() {
            m.pos = p + 1;
        }
        Ok(out)
    }

    /// Whether a pass at s.pos may be a recorded graph: its first row has a complete pool (a recorded pass's selection
    /// size is the indexer's 512 pools, each row reading its own share of them: the eager numbers below 2,048 tokens too)
    /// and NS_Q4_GRAPHS_FROM
    fn graph_pos(&self, s: &Session) -> bool {
        // (a session with pictures: its rotary positions are not its cells' places: eager passes)
        s.pos + 1 >= self.graphs_from.max(self.g.kpool) && s.spans.is_empty()
    }

    /// Whether the drafter's passes run as recorded graphs now (a drafting step from the first complete pool on, no
    /// profile, recording not failed)
    fn mtp_graphed(&self, s: &Session) -> bool {
        self.mtp_graphs && self.profile.is_none() && !self.graphs_off.load(Relaxed) && self.graph_pos(s)
    }

    /// Replays the recording of (session, pools, kind), recording it first with `rec` when this session has none. A recording
    /// that fails ran nothing: graphs go off for the process (the caller runs the pass eager)
    fn replay(&self, sid: u64, pools: usize, kind: u16, rec: impl FnOnce() -> Result<()>) -> Result<()> {
        let key = (sid, pools, kind);
        let tick = self.graph_tick.fetch_add(1, Relaxed);
        let mut map = self.graph_map.lock().unwrap();
        if !map.contains_key(&key) {
            let raw = self.raw();
            let mut h = std::ptr::null_mut();
            // SAFETY: the queue records from here; h receives the graph.
            ffi::check(unsafe { (self.k.graph_begin)(raw, &mut h) }, "graph begin")?;
            let gh = GraphH(h, self.k);
            let r = rec();
            // SAFETY: the recording ends (finalized when it succeeded; nothing it holds ran).
            let end = ffi::check(unsafe { (self.k.graph_end)(raw, gh.0) }, "graph end");
            if let Err(x) = r.and(end) {
                self.graphs_off.store(true, Relaxed);
                eprintln!("[qwen4: a pass (kind {kind}) could not be recorded as a graph ({}): passes run kernel by kernel]", x.0);
                return Err(x);
            }
            if map.len() >= GRAPHS_KEPT {
                if let Some(old) = map.iter().min_by_key(|(_, v)| v.1).map(|(k, _)| *k) {
                    map.remove(&old);
                }
            }
            map.insert(key, (gh, tick));
            self.graph_count.lock().unwrap().1 += 1;
        }
        let entry = map.get_mut(&key).ok_or_else(|| e("graph"))?;
        entry.1 = tick;
        // SAFETY: a finished graph of this GPU and this session's buffers.
        ffi::check(unsafe { (self.k.graph_launch)(self.raw(), entry.0 .0) }, "graph launch")?;
        drop(map);
        self.graph_count.lock().unwrap().0 += 1;
        Ok(())
    }

    /// Host bytes into a fixed graph buffer: without a wait, in queue order (NS_Q4_MTP_PIPE: through a view, which the
    /// upload ring takes - the buffer lives as long as the engine), else waiting
    fn io_write(&self, b: &DevBuf, at: usize, src: &[u8]) -> Result<()> {
        if self.mtp_pipe {
            b.view(at, src.len())?.write_async(0, src)
        } else {
            b.write(at, src)
        }
    }

    /// mtp_draft as recorded graphs (one a chain step): each guess's embedding row (x's is the verify pass's first) and
    /// the positions into the fixed buffers, the drafter's row and its greedy token on the card, 8 bytes read a step. The
    /// same kernels as mtp_draft's: the same tokens. With NS_Q4_MTP_PIPE the verify pass's inputs that do not depend on
    /// the guesses (x's engram rows; x's embedding and the positions are already there) go to the card while the first
    /// draft runs: the verify pass then writes only the guesses' rows
    fn draft_graphed(&self, s: &mut Session, x: u32, k: usize) -> Result<Vec<u32>> {
        let _w = self.work.lock().unwrap();
        let g = &self.g;
        let io = self.graph_io.as_ref().ok_or_else(|| e("no graph buffers"))?;
        let (n, hb) = (g.n_embd, g.hc * g.n_embd * 4);
        let p = s.pos;
        let whole = self.whole_head(s);
        let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let mut t0 = std::time::Instant::now();
        self.io_write_pos(io, p)?;
        let mut out = Vec::with_capacity(k);
        let mut tok = x;
        let mut prod = 1.0f32;
        s.dprobs.clear();
        for i in 0..k {
            let pools = graph_pools((p + i + 1) / g.kpool, g.idx_top / g.kpool);
            self.io_write(&io.emb, i * n * 4, &bytes(&self.embed(&[tok])?))?;
            let gp = io.gpass(pools, i);
            let chain = i + 1 < k;
            self.mprof(0, t0);
            t0 = std::time::Instant::now();
            self.replay(s.id, pools, G_DRAFT + i as u16 + if chain { 8 } else { 0 } + if whole { 32 } else { 0 }, || {
                let ar = self.ar();
                ar.reset();
                let hin = ar.f32(hb / 4)?;
                let ho = ar.f32(hb / 4)?;
                let m = s.mtp.as_ref().ok_or_else(|| e("no mtp state"))?;
                hin.copy_within(0, if i == 0 { &m.h } else { &m.hchain }, 0, hb)?;
                // SAFETY: the fixed embedding buffer holds IO_ROWS rows.
                let emb = unsafe { io.emb.fp().cast_const().add(i * n) };
                self.mtp_rows(s, &[tok], Some(emb), &hin, p + i, Some(gp), MtpOut::Argmax(io.draft.ptr().cast::<i32>()), chain.then_some(&ho))?;
                if chain {
                    s.mtp.as_ref().ok_or_else(|| e("no mtp state"))?.hchain.copy_within(0, &ho, 0, hb)?;
                }
                Ok(())
            })?;
            if i == 0 && self.mtp_pipe {
                // (while the draft runs: x's engram rows, the verify pass's first, queued after it)
                let t1 = std::time::Instant::now();
                let mut pv = s.prev;
                let rows = self.table.rows(&[x], &mut pv);
                self.io_write(&io.ple, 0, &bytes(&self.table.gather(&rows)?))?;
                self.mprof(2, t1);
            }
            let mut b = [0u8; 8];
            io.draft.read(0, &mut b)?;
            self.mprof(1, t0);
            t0 = std::time::Instant::now();
            tok = draft_id(self.mtp_vocab.as_deref().filter(|_| !whole), i32::from_le_bytes([b[0], b[1], b[2], b[3]]).max(0) as usize);
            let conf = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
            let (keep, more) = self.draft_policy(i, conf, &mut prod);
            s.dprobs.push(conf);
            if keep {
                out.push(tok);
            }
            if !keep || !more {
                break;
            }
        }
        if let Some(m) = s.mtp.as_mut() {
            m.pos = p + 1;
        }
        Ok(out)
    }

    /// The rows' positions into the fixed buffers (GraphIo::write_pos), through io_write
    fn io_write_pos(&self, io: &GraphIo, p0: usize) -> Result<()> {
        if !self.mtp_pipe {
            return io.write_pos(p0);
        }
        let p: Vec<u8> = (0..IO_ROWS).flat_map(|i| (p0 as i64 + i as i64).to_le_bytes()).collect();
        self.io_write(&io.pos, 0, &p)?;
        let p3: Vec<u8> = (0..IO_ROWS * 3).flat_map(|i| (p0 as i32 + (i / 3) as i32).to_le_bytes()).collect();
        self.io_write(&io.pos3, 0, &p3)
    }

    /// The verify pass of `toks` ([x, guesses..]) as a recorded graph: the rows' embeddings and engram rows into the fixed
    /// buffers, the main layers (the DeltaNet snapshots after each row but the last, the engram history kept), the
    /// drafter's rows from p0 + 1, the head on every row; the rows' logits read. The same kernels as the eager verify pass
    /// (positions from the card): the same numbers. `pre`: draft_graphed's pipelined inputs are on the card (the positions,
    /// the embeddings of every row but the last, x's engram rows). `drafted`: the drafter ran before it (its rows from
    /// p0 + 1; a copy chain's pass, no draft: from p0)
    fn verify_graphed(&self, s: &mut Session, toks: &[u32], pre: bool, greedy: bool, drafted: bool) -> Result<Rows> {
        let _w = self.work.lock().unwrap();
        let g = &self.g;
        let io = self.graph_io.as_ref().ok_or_else(|| e("no graph buffers"))?;
        let (n, hcn, v) = (g.n_embd, g.hc, g.n_vocab);
        let t = toks.len();
        // (one row: a step whose first guess the draft policy dropped - the pending token alone, with the drafter's rows)
        if !(1..=IO_ROWS).contains(&t) {
            return Err(e(format!("a verify pass of {t} rows")));
        }
        let t0 = std::time::Instant::now();
        let p0 = s.pos;
        let pools = graph_pools((p0 + t) / g.kpool, g.idx_top / g.kpool);
        let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let heads = g.ple_heads() * g.ple_dim;
        let prev = s.prev;
        let mut pv = prev;
        if pre && t == 1 {
            // (x's embedding and engram rows and the positions are on the card: the draft's)
        } else if pre {
            // the last guess's embedding (the earlier rows' were the drafts' inputs), the guesses' engram rows (x's are there)
            io.emb.view((t - 1) * n * 4, n * 4)?.write_async(0, &bytes(&self.embed(&toks[t - 1..])?))?;
            let _ = self.table.rows(&toks[..1], &mut pv);
            let rows = self.table.rows(&toks[1..], &mut pv);
            io.ple.view(heads * 4, (t - 1) * heads * 4)?.write_async(0, &bytes(&self.table.gather(&rows)?))?;
        } else {
            io.emb.write(0, &bytes(&self.embed(toks)?))?;
            let rows = self.table.rows(toks, &mut pv);
            io.ple.write(0, &bytes(&self.table.gather(&rows)?))?;
            io.write_pos(p0)?;
        }
        // (after the pass the two tokens before the next are its last two, as the eager pass shifts them)
        pv = if t == 1 { [prev[1], toks[0] as i32] } else { [toks[t - 2] as i32, toks[t - 1] as i32] };
        let gp = io.gpass(pools, 0);
        let mpos = s.mtp.as_ref().ok_or_else(|| e("no mtp state"))?.pos;
        if let Some(m) = s.mtp.as_mut() {
            m.verify = true;
        }
        self.mprof(2, t0);
        let t0 = std::time::Instant::now();
        let _wide = self.wide_mode(t);
        self.dc_begin(s, t, p0)?;
        let dk = if s.dc.as_ref().is_some_and(|d| d.on) { G_DC } else { 0 };
        let kind = if drafted { G_VERIFY } else { G_VERIFY_COPY } + t as u16;
        let res = self.replay(s.id, pools, kind | dk, || {
            let raw = self.raw();
            let ar = self.ar();
            ar.reset();
            let r = ar.f32(t * hcn * n)?;
            // SAFETY: emb t * n floats, r t * 4 * n.
            ffi::check(unsafe { (self.k.bcast)(raw, io.emb.fp(), r.fp(), t as i64, hcn as i64, n as i64) }, "bcast")?;
            self.layers_fwd(s, &r, t, p0, toks, &mut |_, _| Ok(()), Some(gp), Some(&io.ple), None)?;
            let f = if self.mtp.is_some() { self.mtp_follow(s, &r, t, p0, toks, Some((io.emb.fp().cast_const(), gp))) } else { Ok(()) };
            // (mtp_follow moved the drafter's position on the host: the replay below is what fills its rows)
            if let Some(m) = s.mtp.as_mut() {
                m.pos = mpos;
            }
            f?;
            self.head_fwd(r.fp(), t, io.logits.fp(), &mut |_, _| Ok(()))
        });
        // (an error: nothing ran, the eager pass follows - the verify flag stays for it)
        res?;
        let m = s.mtp.as_mut().ok_or_else(|| e("no mtp state"))?;
        m.pos = p0 + t;
        m.before = Some((p0, prev, toks.to_vec()));
        m.verify = false;
        s.pos += t;
        s.last_rows = t;
        s.prev = pv;
        let am = self.k.silo.as_ref().and_then(|x| x.argmax).filter(|_| greedy && self.mtp_pipe);
        if let Some(am) = am {
            // (a greedy sampler: each row's token found on the card - 8 bytes a row read, not its 1 MB of logits; the first
            // index of the largest, as the sampler's argmax)
            for i in 0..t {
                // SAFETY: logits t rows of v floats; picks IO_ROWS x 2 ints.
                ffi::check(unsafe { am(self.raw(), io.logits.fp().add(i * v), v as i64, io.picks.ptr().cast::<i32>().add(2 * i)) }, "argmax")?;
            }
            let mut b = vec![0u8; t * 8];
            io.picks.read(0, &mut b)?;
            self.mprof(3, t0);
            return Ok(Rows::Ids(b.chunks_exact(8).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]).max(0) as u32).collect()));
        }
        self.mprof(3, t0);
        Ok(Rows::Card)
    }

    /// A verify pass rolled back to its first `keep` rows: the DeltaNet states and convolution histories after row keep - 1
    /// (its snapshots), the engram history rebuilt (the history before the pass less its first keep rows, then the pass's
    /// first keep rows), the drafter's streams those of row keep - 1
    fn mtp_rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let _w = self.work.lock().unwrap();
        let (n, hcn) = (self.g.n_embd, self.g.hc);
        let c = hcn * n * 4;
        let rows = s.ple_hist.len / c;
        let m = s.mtp.as_mut().ok_or_else(|| e("no mtp state"))?;
        let (p0, prev, toks) = m.before.take().ok_or_else(|| e("a rollback without a verify pass"))?;
        let t = toks.len();
        let wide = t > self.vmax() + 1;
        if keep == 0 || keep >= t || t > IO_ROWS || (!wide && t > rows) || (wide && (m.wide.is_empty() || m.ple_rows.is_none())) {
            return Err(e(format!("a rollback to {keep} of a verify pass of {t} rows")));
        }
        let ar = self.ar();
        ar.reset();
        if !wide {
            for (st, (ss, sc)) in s.gdn.iter().zip(&m.snaps) {
                st.s.copy_within(0, ss, (keep - 1) * st.s.len, st.s.len)?;
                st.conv.copy_within(0, sc, (keep - 1) * st.conv.len, st.conv.len)?;
            }
            // history after t rows: [old t.., x0 .. x(t-1)]; after keep: [old keep.., x0 .. x(keep-1)]
            let tmp = ar.bytes(keep * c)?;
            tmp.copy_within(0, &s.ple_hist, (rows - t) * c, keep * c)?;
            s.ple_hist.copy_within(0, &m.ple_back, keep * c, (rows - keep) * c)?;
            s.ple_hist.copy_within((rows - keep) * c, &tmp, 0, keep * c)?;
        } else {
            // a wide pass: each DeltaNet layer's state before the pass, then its first `keep` rows scanned again (the same
            // kernel on the same inputs, row after row: the state after row keep - 1 is the pass's, bit for bit); the
            // convolution history the last k - 1 inputs before row `keep` (the pass's, or the history before it)
            let g = &self.g;
            let (hv, d, cd, k1) = (g.gdn_v, g.gdn_d, g.conv_dim(), g.gdn_conv - 1);
            let o = ar.f32(keep * hv * d)?;
            for (st, w) in s.gdn.iter().zip(&m.wide) {
                st.s.copy_within(0, &w.pre_s, 0, st.s.len)?;
                for j in 0..k1 {
                    let src = keep as isize - k1 as isize + j as isize;
                    if src >= 0 {
                        st.conv.copy_within(j * cd * 4, &w.qkv, src as usize * cd * 4, cd * 4)?;
                    } else {
                        st.conv.copy_within(j * cd * 4, &w.pre_conv, (k1 as isize + src) as usize * cd * 4, cd * 4)?;
                    }
                }
                let x = WideScan::of(w, keep, hv, d)?;
                // SAFETY: the inputs hold IO_ROWS >= keep rows; o keep rows; the state its layer's.
                ffi::check(unsafe { (self.k.kda_scan)(self.raw(), x.q.fp(), x.k.fp(), x.v.fp(), x.eg.fp(), x.beta.fp(), st.s.fp(), o.fp(), keep as i64, hv as i64, d as i64, std::ptr::null_mut()) },
                           "delta rule (rollback)")?;
            }
            // the engram history: the last `rows` of [the history before the pass, the pass's first keep inputs]
            let pr = m.ple_rows.as_ref().ok_or_else(|| e("no engram rows"))?;
            for j in 0..rows {
                let src = keep as isize - rows as isize + j as isize;
                if src >= 0 {
                    s.ple_hist.copy_within(j * c, pr, src as usize * c, c)?;
                } else {
                    s.ple_hist.copy_within(j * c, &m.ple_back, (rows as isize + src) as usize * c, c)?;
                }
            }
        }
        m.h.copy_within(0, &m.hrows, (keep - 1) * c, c)?;
        if t > 2 {
            // the open pool's cells from before the pass (a later row's raw key may have taken their slots); its cells
            // from the pass are where the pass wrote them unless a row 4 later in the pass took the slot (5+ rows): those
            // from the rows' keys
            let (kp, rb) = (self.g.kpool, self.g.kpool * self.g.idx_dim * 4);
            let sl = self.g.idx_dim * 4;
            let open = (p0 + keep) / kp * kp;
            for (i, cache) in s.qsa.iter().take(self.g.n_qsa()).enumerate() {
                for cell in open..p0 {
                    let j = cell % kp;
                    cache.ring.copy_within(j * sl, &m.ring_back, i * rb + j * sl, sl)?;
                }
                if t > kp {
                    let vk = cache.vk.as_ref().ok_or_else(|| e("no rows' keys"))?;
                    for cell in open.max(p0)..p0 + keep {
                        if cell + kp < p0 + t {
                            cache.ring.copy_within((cell % kp) * sl, vk, (cell - p0) * sl, sl)?;
                        }
                    }
                }
            }
        }
        m.pos = m.pos.min(p0 + keep);
        self.gpu.sync()?;
        s.pos = p0 + keep;
        s.last_rows = keep;
        let mut p = prev;
        for tk in &toks[..keep] {
            p = [p[1], *tk as i32];
        }
        s.prev = p;
        Ok(())
    }

    /// The drafts the next step makes (0: none): the drafter loaded, the first row past the indexer's first pool (a
    /// verify row then reads what a one-row pass at its position reads - the split attention takes each row's own
    /// selection size, so below the first 512 pools too - and runs the same kernels: bit for bit), NS_Q4_MTP_FROM, and room
    /// for the rows
    fn drafting(&self, s: &Session) -> usize {
        if let Some(d) = self.dflash.as_ref() {
            if s.mtp.is_none() || s.df.is_none() || !self.silo_experts || self.split_part == 0 || (s.pos + 1) / self.g.kpool == 0 || s.pos < self.mtp_from {
                return 0;
            }
            return d.drafts.min(s.max_ctx.saturating_sub(s.pos + 1));
        }
        if self.mtp.is_none() || s.mtp.is_none() || !self.silo_experts || self.split_part == 0 || (s.pos + 1) / self.g.kpool == 0 || s.pos < self.mtp_from {
            return 0;
        }
        self.mtp_drafts.min(s.max_ctx.saturating_sub(s.pos + 1))
    }

    /// Whether this pass runs as a graph: a decode row of `step` (no profile), from the first complete pool on (graph_pos),
    /// with the silo's position-free kernels
    fn graphed(&self, s: &Session, t: usize, n_out: usize) -> bool {
        self.graphs && s.mtp.is_none() && t == 1 && n_out == 1 && self.profile.is_none() && !self.graphs_off.load(Relaxed) && self.graph_pos(s)
    }

    /// A decode pass as a recorded graph: the inputs into the fixed buffers, the recording replayed (made first when this
    /// session has none for these pools), the logits read. Bit for bit the eager pass (the same kernels, positions from the card)
    fn pass_graphed(&self, s: &mut Session, tok: u32) -> Result<Vec<Vec<f32>>> {
        let g = &self.g;
        let io = self.graph_io.as_ref().ok_or_else(|| e("no graph buffers"))?;
        let p0 = s.pos;
        let pools = graph_pools((p0 + 1) / g.kpool, g.idx_top / g.kpool);
        let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        io.emb.write(0, &bytes(&self.embed(&[tok])?))?;
        let mut prev = s.prev;
        let rows = self.table.rows(&[tok], &mut prev);
        io.ple.write(0, &bytes(&self.table.gather(&rows)?))?;
        io.write_pos(p0)?;
        let gp = io.gpass(pools, 0);
        self.dc_begin(s, 1, p0)?;
        let dk = if s.dc.as_ref().is_some_and(|d| d.on) { G_DC } else { 0 };
        self.replay(s.id, pools, G_DECODE | dk, || {
            let raw = self.raw();
            let ar = self.ar();
            ar.reset();
            let (n, hcn) = (g.n_embd, g.hc);
            let r = ar.f32(hcn * n)?;
            // SAFETY: emb n floats, r 4 * n.
            ffi::check(unsafe { (self.k.bcast)(raw, io.emb.fp(), r.fp(), 1, hcn as i64, n as i64) }, "bcast")?;
            self.layers_fwd(s, &r, 1, p0, &[tok], &mut |_, _| Ok(()), Some(gp), Some(&io.ple), None)?;
            self.head_fwd(r.fp(), 1, io.logits.fp(), &mut |_, _| Ok(()))
        })?;
        s.pos += 1;
        s.last_rows = 1;
        s.prev = [s.prev[1], tok as i32];
        // (the logits buffer's first row: with the drafter it holds a verify pass's two)
        Ok(vec![self.read_floats(&io.logits, g.n_vocab)?])
    }

    /// The first n floats of a buffer, read back
    fn read_floats(&self, b: &DevBuf, n: usize) -> Result<Vec<f32>> {
        let mut v = vec![0u8; n * 4];
        b.read(0, &mut v)?;
        Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    pub fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        let mut logits = Vec::new();
        let mut done = 0;
        let chunks: Vec<&[u32]> = tokens.chunks(self.chunk).collect();
        for (i, c) in chunks.iter().enumerate() {
            if done > 0 && stop(done) {
                break;
            }
            let last = i + 1 == chunks.len();
            let rows = self.pass(s, c, usize::from(last), &mut *tap, false)?;
            if last {
                logits = rows.into_iter().next().unwrap_or_default();
            }
            done += c.len();
        }
        Ok((done, logits))
    }

    /// A pass of `tokens` with the last `n_out` rows' logits. With the drafter loaded, a pass of 2 ..= verify_rows() rows
    /// with every row's logits is a verify pass (its states kept a row: `rollback` can keep any first rows - `nextsycl llm
    /// spec-check`), its rows the one-row passes' numbers
    pub fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let t = tokens.len();
        if let Some(m) = s.mtp.as_mut().filter(|_| t >= 2 && n_out >= t && t <= self.verify_rows()) {
            m.verify = true;
            m.before = None;
            if t > 2 {
                // (the indexer rings before the pass, as `step` keeps them: a rollback puts the open pool's cells back)
                let rb = self.g.kpool * self.g.idx_dim * 4;
                for (i, c) in s.qsa.iter().take(self.g.n_qsa()).enumerate() {
                    m.ring_back.copy_within(i * rb, &c.ring, 0, rb)?;
                }
            }
        }
        let r = self.pass(s, tokens, n_out, tap, false);
        if let Some(m) = s.mtp.as_mut() {
            m.verify = false;
        }
        r
    }

    /// The most rows a verify pass (`forward_rows`, `rollback`) takes: the copy chains' or the drafter's; 1 without drafts
    pub fn verify_rows(&self) -> usize {
        if self.mtp.is_none() && self.dflash.is_none() {
            return 1;
        }
        if self.wide_rows() > self.vmax() + 1 { self.wide_rows() } else { self.vmax() + 1 }
    }

    pub fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        if keep > s.last_rows {
            return Err(e("rollback past the last pass"));
        }
        if keep < s.last_rows {
            if s.mtp.as_ref().is_some_and(|m| m.before.is_some()) {
                return self.mtp_rollback(s, keep);
            }
            return Err(e(format!("qwen4 keeps the states inside a verify pass only (a rollback to {keep} of {})", s.last_rows)));
        }
        Ok(())
    }

    pub fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(s, &[*t], 1, &mut *tap, true)?.pop().unwrap_or_default());
        }
        Ok(out)
    }

    /// The next committed token: drawn from the prompt's logits, or after feeding the one committed before
    pub fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let out = self.step_inner(s, d, smp, tap)?;
        if let Some(ec) = d.echo.as_mut() {
            ec.extend(&out);
        }
        Ok(out)
    }

    fn step_inner(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        match (d.logits.take(), d.next.take()) {
            (Some(l), _) => {
                let y = smp.sample(&l);
                d.next = Some(y);
                Ok(vec![y])
            }
            (None, Some(x)) if self.drafting(s) > 0 => {
                // the guesses - the drafter's chain, or a copy chain from the conversation when the planner expects it to keep
                // more tokens a millisecond (NS_Q4_ECHO) - then x and them in one verify pass: the model's own token at each
                // row (sampled as without drafts) keeps the next guess's row while they agree; the pass rolls back to the
                // rows kept (recorded graphs when they can be: a recording that fails ran nothing, and the pass runs eager)
                let k = self.drafting(s);
                let step0 = std::time::Instant::now();
                let p0 = s.pos;
                let recs0 = self.graph_count.lock().unwrap().1;
                let (copy, chain) = self.plan_copy(s, d);
                let drafted = copy.is_none();
                let (drafts, pre) = match copy {
                    Some(c) => (c, false),
                    None => match (self.dflash.is_none() && self.mtp_graphed(s)).then(|| self.draft_graphed(s, x, k)) {
                        Some(Ok(d)) => (d, self.mtp_pipe),
                        Some(Err(_)) if self.graphs_off.load(Relaxed) => (self.mtp_draft(s, x, k)?, false),
                        Some(Err(x)) => return Err(x),
                        None => {
                            let d = if self.dflash.is_some() { self.df_draft(s, x, k)? } else { self.mtp_draft(s, x, k)? };
                            self.mprof(1, step0);
                            (d, false)
                        }
                    },
                };
                // (a gated chain may stop early: the drafts made)
                let k = drafts.len();
                let mut toks = Vec::with_capacity(k + 1);
                toks.push(x);
                toks.extend_from_slice(&drafts);
                if k > 1 {
                    let m = s.mtp.as_ref().ok_or_else(|| e("no mtp state"))?;
                    let rb = self.g.kpool * self.g.idx_dim * 4;
                    for (i, c) in s.qsa.iter().take(self.g.n_qsa()).enumerate() {
                        m.ring_back.copy_within(i * rb, &c.ring, 0, rb)?;
                    }
                }
                let greedy = smp.greedy();
                let graphed = match self.mtp_graphed(s).then(|| self.verify_graphed(s, &toks, pre, greedy, drafted)) {
                    Some(Ok(rows)) => Some(rows),
                    Some(Err(_)) if self.graphs_off.load(Relaxed) => None,
                    Some(Err(x)) => return Err(x),
                    None => None,
                };
                let rows = match graphed {
                    Some(rows) => rows,
                    None => {
                        if let Some(m) = s.mtp.as_mut() {
                            m.verify = true;
                        }
                        let t0 = std::time::Instant::now();
                        let r = self.pass(s, &toks, toks.len(), tap, false)?;
                        self.mprof(3, t0);
                        Rows::Logits(r)
                    }
                };
                let t0 = std::time::Instant::now();
                let v = self.g.n_vocab;
                let mut pick = |i: usize| -> Result<u32> {
                    Ok(match &rows {
                        Rows::Logits(r) => smp.sample(&r[i]),
                        Rows::Ids(ids) => ids[i],
                        // (a recorded pass at a temperature: a row's logits read when its token is drawn)
                        Rows::Card => {
                            let io = self.graph_io.as_ref().ok_or_else(|| e("no graph buffers"))?;
                            smp.sample(&io.logits.view(i * v * 4, v * 4)?.to_f32()?)
                        }
                    })
                };
                let mut y = pick(0)?;
                let mut out = vec![y];
                let mut acc = 0;
                while acc < k && y == drafts[acc] {
                    acc += 1;
                    y = pick(acc)?;
                    out.push(y);
                }
                if env_str("NS_Q4_DRAFT_DEBUG").is_some() {
                    eprintln!("[draft at {p0}{}: guesses {drafts:?} p {:?}, the model's {out:?}]", if drafted { "" } else { " (copy)" }, if drafted { &s.dprobs[..] } else { &[] });
                }
                if drafted {
                    let mut c = self.mtp_count.lock().unwrap();
                    c.0 += k as u64;
                    c.1 += acc as u64;
                    c.2 += 1;
                } else {
                    let mut c = self.echo_count.lock().unwrap();
                    c.0 += 1;
                    c.1 += k as u64;
                    c.2 += acc as u64;
                }
                d.drafted += k as u64;
                d.accepted += acc as u64;
                self.mprof(4, t0);
                let t0 = std::time::Instant::now();
                if acc < k {
                    self.mtp_rollback(s, acc + 1)?;
                }
                if self.dflash.is_some() {
                    // the kept rows' taps (the verify pass's first acc + 1) into the drafter's ring
                    let _w = self.work.lock().unwrap();
                    self.df_context(s, 0, acc + 1, p0)?;
                }
                self.mprof(5, t0);
                self.note_tokens(s, &out);
                self.mprof(6, step0);
                if let Some(p) = &self.mtp_prof {
                    p.lock().unwrap()[MPROF.len()] += 1.0;
                }
                // the planner's measurements: the drafter's steps (this conversation's tokens a step and their time), the
                // copy steps' time against the cost table
                let ms = step0.elapsed().as_secs_f64() * 1e3;
                let ema = |old: f64, x: f64| if old > 0.0 { old + PLAN_EMA * (x - old) } else { x };
                // (the card's speed from the steps that recorded no graph: a recording is an outlier of its own)
                let clean = self.graph_count.lock().unwrap().1 == recs0;
                let fast = |old: f64, x: f64| old + RATIO_EMA * (x - old);
                if drafted {
                    // (from the prior: one step's luck moves the means little)
                    if d.mtp_ms <= 0.0 {
                        d.mtp_tok = MTP_TOK0;
                        d.mtp_ms = self.mtp_prior_ms();
                    }
                    d.mtp_tok = ema(d.mtp_tok, out.len() as f64);
                    d.mtp_ms = ema(d.mtp_ms, ms);
                    if clean {
                        let mut r = self.dev_ratio.lock().unwrap();
                        *r = fast(*r, ms / (self.copy_ms(k + 1) + MTP_DRAFT_MS * k as f64));
                    }
                } else if clean {
                    let dev = *self.dev_ratio.lock().unwrap();
                    let mut r = self.copy_ratio.lock().unwrap();
                    *r = (fast(if r.1 > 0 { r.0 } else { dev }, ms / self.copy_ms(k + 1)), r.1 + 1);
                }
                // the echo's record: its chain's likelier guesses (a chance of 0.5 or more: the ones a copy step is made of) against
                // the committed tokens (guess i is the token after out[..i]), while they agree
                for (v, &tk) in chain.iter().zip(out.iter()) {
                    if echo::chance(v) < 0.5 {
                        break;
                    }
                    d.echo_claimed += echo::chance(v) as f64;
                    if v.tok != tk {
                        break;
                    }
                    d.echo_right += 1.0;
                }
                if let Some(f) = &self.steplog {
                    use std::io::Write;
                    let _ = writeln!(f.lock().unwrap(), "{p0} {} rows={} kept={} ms={ms:.2} echo={:.2}", if drafted { "mtp" } else { "copy" }, k + 1, out.len(),
                                     (d.echo_right + ECHO_PRIOR) / (d.echo_claimed + ECHO_PRIOR));
                }
                d.next = Some(y);
                Ok(out)
            }
            (None, Some(x)) => {
                let rows = self.pass(s, &[x], 1, tap, true)?;
                let y = smp.sample(&rows[0]);
                d.next = Some(y);
                Ok(vec![y])
            }
            (None, None) => Err(e("a decoder with nothing to draw from")),
        }
    }

    /// The cost table's scale for copy steps: their own measured ratio once there is one, before it the drafter steps' (the
    /// card's speed)
    fn copy_scale(&self) -> f64 {
        let (r, n) = *self.copy_ratio.lock().unwrap();
        if n > 0 { r } else { *self.dev_ratio.lock().unwrap() }
    }

    /// The drafter's step time a conversation assumes before measuring its own (ms)
    fn mtp_prior_ms(&self) -> f64 {
        (self.copy_ms(self.mtp_drafts + 1) + MTP_DRAFT_MS * self.mtp_drafts as f64) * *self.dev_ratio.lock().unwrap()
    }

    /// The time a copy chain's verify step of `t` rows takes on the B70 at ~16K tokens (ms: round 11's device-stamped passes
    /// + the step's host work; past 8 rows COPY_ROW_MS a row), which plan_copy scales by the copy steps' measured ratio
    fn copy_ms(&self, t: usize) -> f64 {
        const MS: [f64; 9] = [0.0, 12.0, 14.9, 17.7, 20.3, 23.0, 25.7, 28.5, 31.2];
        0.4 + if t <= FEW { MS[t.max(1)] } else { MS[FEW] + COPY_ROW_MS * (t - FEW) as f64 }
    }

    /// A copy chain for this step (NS_Q4_ECHO): the echo's line of guesses after the conversation, cut where the tokens it
    /// is expected to keep a millisecond are most (each guess's chance echo::chance; a pass's time copy_ms x the measured
    /// ratio) - when that beats the drafter's chain (this conversation's measured tokens a step / step time; before any,
    /// MTP_TOK0 and the cost table). None: the drafter's chain
    fn plan_copy(&self, s: &Session, d: &Decoder) -> (Option<Vec<u32>>, Vec<echo::Vote>) {
        if self.echo_rows < 2 || self.dflash.is_some() {
            return (None, Vec::new());
        }
        let (Some(ec), Some(m)) = (d.echo.as_ref(), s.mtp.as_ref()) else { return (None, Vec::new()) };
        let room = s.max_ctx.saturating_sub(s.pos + 1);
        // (without the room for wide passes: the snapshots' rows)
        let most = if m.wide.is_empty() { self.vmax() } else { self.echo_rows - 1 };
        let depth = most.min(room);
        if depth == 0 {
            return (None, Vec::new());
        }
        let ch = ec.chain(depth);
        let pick = self.plan_chain(s, d, &ch);
        (pick, ch)
    }

    /// plan_copy's cut of the echo's chain `ch` (None: the drafter's chain)
    fn plan_chain(&self, s: &Session, d: &Decoder, ch: &[echo::Vote]) -> Option<Vec<u32>> {
        // (NS_Q4_ECHO_FIX=N: every chain of at least N - 1 guesses verified at N rows - a timing aid)
        if let Some(fix) = env_f64("NS_Q4_ECHO_FIX").map(|v| v as usize).filter(|v| *v >= 2) {
            return (ch.len() + 1 >= fix).then(|| ch[..fix - 1].iter().map(|v| v.tok).collect());
        }
        // the echo's chances scaled by its record in this conversation (a text that repeats phrases but not spans: down)
        let trust = (d.echo_right + ECHO_PRIOR) / (d.echo_claimed + ECHO_PRIOR);
        let chance = |v: &echo::Vote| (echo::chance(v) as f64 * trust).min(1.0);
        // (a conversation's copy chains grow with the echo's right guesses in it: a text that only looks like a copy costs a
        // short pass before its record says so)
        let ch = &ch[..ch.len().min(COPY_RAMP + 2 * d.echo_right as usize)];
        if ch.first().is_none_or(|v| chance(v) < COPY_FIRST as f64) {
            return None;
        }
        let ratio = self.copy_scale();
        // (a size whose verify pass is not recorded for these positions yet: its first step also records it, about half a
        // pass more)
        let recorded = |t: usize| {
            if !self.mtp_graphed(s) {
                return true;
            }
            let pools = graph_pools((s.pos + t) / self.g.kpool, self.g.idx_top / self.g.kpool);
            let map = self.graph_map.lock().unwrap();
            let kind = G_VERIFY_COPY + t as u16;
            map.contains_key(&(s.id, pools, kind)) || map.contains_key(&(s.id, pools, kind | G_DC))
        };
        let (mut best, mut bk, mut reach, mut kept) = (0.0f64, 0usize, 1.0f64, 1.0f64);
        for (i, v) in ch.iter().enumerate() {
            reach *= chance(v);
            kept += reach;
            if !COPY_ROWS.contains(&(i + 2)) {
                continue;
            }
            let rate = kept / (self.copy_ms(i + 2) * ratio * if recorded(i + 2) { 1.0 } else { 1.0 + COPY_RECORD });
            if rate > best {
                best = rate;
                bk = i + 1;
            }
        }
        // the drafter's chain: this conversation's running means, from a prior of MTP_TOK0 tokens at the table's time
        let prior = (MTP_TOK0, self.mtp_prior_ms());
        let (mt, mm) = if d.mtp_ms > 0.0 { (d.mtp_tok, d.mtp_ms) } else { prior };
        // (an echo this conversation has shown right - a copy in progress - needs a smaller margin)
        let margin = if trust >= 0.95 && d.echo_right >= COPY_PROVEN { COPY_MARGIN_PROVEN } else { COPY_MARGIN };
        (bk > 0 && best > margin * mt / mm).then(|| ch[..bk].iter().map(|v| v.tok).collect())
    }

    // ---- checkpoints

    /// The cells [0, n) of each kv head as [head][cell][row] bytes (K: `v` false), tier by tier
    fn read_heads(&self, c: &Cache, n: usize, v: bool) -> Result<Vec<u8>> {
        let row = self.g.head_dim * 2;
        let mut out = vec![0u8; self.g.n_head_kv * n * row];
        for (k, vb, first, len) in c.tiers() {
            let b = if v { vb } else { k };
            let (a, e2) = (first, (first + len).min(n));
            if a >= e2 {
                continue;
            }
            for h in 0..self.g.n_head_kv {
                b.read((h * len + a - first) * row, &mut out[(h * n + a) * row..(h * n + e2) * row])?;
            }
        }
        Ok(out)
    }

    fn write_heads(&self, c: &Cache, n: usize, v: bool, src: &[u8]) -> Result<()> {
        let row = self.g.head_dim * 2;
        for (k, vb, first, len) in c.tiers() {
            let b = if v { vb } else { k };
            let (a, e2) = (first, (first + len).min(n));
            if a >= e2 {
                continue;
            }
            for h in 0..self.g.n_head_kv {
                b.write((h * len + a - first) * row, &src[(h * n + a) * row..(h * n + e2) * row])?;
            }
        }
        Ok(())
    }

    pub fn save(&self, s: &Session) -> Result<Checkpoint> {
        let g = &self.g;
        let pools = s.pos / g.kpool;
        let mut parts = Vec::new();
        let mut bytes = 0;
        let mut push = |v: Vec<u8>| {
            bytes += v.len();
            parts.push(v);
        };
        let rd = |b: &DevBuf, n: usize| -> Result<Vec<u8>> {
            let mut v = vec![0u8; n];
            if n > 0 {
                b.read(0, &mut v)?;
            }
            Ok(v)
        };
        for st in &s.gdn {
            push(rd(&st.s, st.s.len)?);
            push(rd(&st.conv, st.conv.len)?);
        }
        for c in &s.qsa {
            push(self.read_heads(c, s.pos, false)?);
            push(self.read_heads(c, s.pos, true)?);
            push(rd(&c.pooled, pools * g.idx_dim * 2)?);
            push(rd(&c.ring, c.ring.len)?);
        }
        push(rd(&s.ple_hist, s.ple_hist.len)?);
        if let Some(m) = &s.mtp {
            push(rd(&m.h, m.h.len)?);
        }
        Ok(Checkpoint { pos: s.pos, bytes, prev: s.prev, parts, spans: s.spans.clone() })
    }

    pub fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let g = &self.g;
        if ck.pos > s.cap {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.cap)));
        }
        let want = 2 * s.gdn.len() + 4 * s.qsa.len() + 1 + usize::from(s.mtp.is_some());
        if ck.parts.len() != want {
            return Err(e("a checkpoint of another layout"));
        }
        let row = g.head_dim * 2;
        let pools = ck.pos / g.kpool;
        let mut it = ck.parts.iter();
        let mut next = |len: usize| -> Result<&Vec<u8>> {
            let p = it.next().ok_or_else(|| e("a checkpoint of another layout"))?;
            if p.len() != len {
                return Err(e("a checkpoint of another layout"));
            }
            Ok(p)
        };
        for st in &s.gdn {
            st.s.write(0, next(st.s.len)?)?;
            st.conv.write(0, next(st.conv.len)?)?;
        }
        for c in &s.qsa {
            let kb = next(g.n_head_kv * ck.pos * row)?;
            self.write_heads(c, ck.pos, false, kb)?;
            let vb = next(g.n_head_kv * ck.pos * row)?;
            self.write_heads(c, ck.pos, true, vb)?;
            let pb = next(pools * g.idx_dim * 2)?;
            if !pb.is_empty() {
                c.pooled.write(0, pb)?;
            }
            c.ring.write(0, next(c.ring.len)?)?;
        }
        s.ple_hist.write(0, next(s.ple_hist.len)?)?;
        if let Some(m) = s.mtp.as_mut() {
            m.h.write(0, next(m.h.len)?)?;
            m.pos = ck.pos;
            m.verify = false;
            m.before = None;
        }
        self.gpu.sync()?;
        s.pos = ck.pos;
        s.prev = ck.prev;
        s.spans = ck.spans.clone();
        s.last_rows = 0;
        // (the prompt after the checkpoint is counted as it is fed; the DFlash2 ring is not in a checkpoint: its window refills
        // as the conversation goes on - poorer guesses meanwhile, never other tokens)
        s.seen = [0, 0];
        if let Some(d) = s.df.as_mut() {
            d.hi = ck.pos;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_arena_scales_with_the_chunk() {
        assert!(arena_bytes(2048) > arena_bytes(1024));
        assert!(arena_bytes(2048) < 2 * GIB);
    }

    #[test]
    fn a_part_vocabulary_maps_back_to_its_ids() {
        assert_eq!(draft_id(None, 200_000), 200_000);
        let r = part_ranges(32768, None, 248_044, 248_320);
        assert_eq!(r, vec![(0, 32768), (248_044, 276)]);
        let v = Some(&r[..]);
        assert_eq!(draft_id(v, 0), 0);
        assert_eq!(draft_id(v, 32767), 32767);
        assert_eq!(draft_id(v, 32768), 248_044);
        assert_eq!(draft_id(v, 32768 + 2), 248_046);
        // with a CJK block's first ids between: three ranges, mapped in order, membership as listed
        let r = part_ranges(65536, Some((95_726, 32768)), 248_044, 248_320);
        assert_eq!(r, vec![(0, 65536), (95_726, 32768), (248_044, 276)]);
        assert_eq!(draft_id(Some(&r[..]), 65536), 95_726);
        assert_eq!(draft_id(Some(&r[..]), 65536 + 32768), 248_044);
        assert!(in_part(&r, 100_000) && !in_part(&r, 70_000) && !in_part(&r, 200_000) && in_part(&r, 248_100));
        // overlapping ranges merge
        assert_eq!(part_ranges(100_000, Some((95_726, 32768)), 248_044, 248_320), vec![(0, 128_494), (248_044, 276)]);
    }

    #[test]
    fn the_cjk_block_starts_where_ideographs_take_over() {
        let mut p: Vec<Vec<u8>> = (0..1000).map(|i| format!("w{i}").into_bytes()).collect();
        // a stray ideograph among ASCII is not the block
        p[100] = "的".as_bytes().to_vec();
        for (i, x) in p.iter_mut().enumerate().skip(600) {
            *x = if i % 3 == 0 { vec![0xe4] } else { "中文".as_bytes().to_vec() };
        }
        assert_eq!(cjk_block(&p), Some(601));
    }

    #[test]
    fn a_long_session_leaves_the_card_to_the_short_one() {
        // the server's 1M + 32K sessions (LoadOptions.kv: their cells and 4 a session): the 1M one, made first and two-tier,
        // keeps what a 32K session needs when that is more than the floor; the 32K one (the plan's last) and a session alone
        // keep the floor
        let need = |c: usize| (360 << 20) + c * 22_528;
        let planned = 1_048_576 + 32_768 + 8;
        let (floor, room) = (GIB, 5 * GIB);
        let long = kv_reserve(planned, 0, 1_048_576, floor, room, need);
        assert!(long >= need(32_768) + RESERVE_SLACK && long > floor);
        assert_eq!(kv_reserve(planned, 1_048_576, 32_768, floor, room, need), floor);
        assert_eq!(kv_reserve(1_048_576, 0, 1_048_576, floor, room, need), floor);
        // a session past the plan, or a floor above the rest's need: the floor
        assert_eq!(kv_reserve(planned, 1_048_576, 65_536, floor, room, need), floor);
        assert_eq!(kv_reserve(planned, 0, 1_048_576, 4 * GIB, room, need), 4 * GIB);
        // made in the other order (the short one first), the long one keeps the floor: nothing else is planned
        assert_eq!(kv_reserve(planned, 32_768, 1_048_576, floor, room, need), floor);
        // two 1M sessions: the second would not fit VRAM anyway - the first keeps its tier, the floor
        assert_eq!(kv_reserve(2 * 1_048_576 + 8, 0, 1_048_576, floor, room, need), floor);
    }

    #[test]
    fn bf16_widens_to_the_top_half_of_a_float() {
        assert_eq!(bf16_to_f32([0x80, 0x3f]), 1.0);
        assert_eq!(bf16_to_f32([0x00, 0xc0]), -2.0);
    }
}
