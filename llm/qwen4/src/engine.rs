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

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use nextsycl_core::{Arena, DevBuf, Gpu, HostBuf, Result};
use nextsycl_gguf::{GType, Gguf, Tensor};
use nextsycl_llm::{GpuInfo, LoadOptions, Sampler, Tap};

use crate::ffi;
use crate::model::Geometry;
use crate::ple;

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
}

impl Mat {
    fn ptr(&self) -> *const u8 {
        // SAFETY: off is inside the buffer (set at load).
        unsafe { self.buf.ptr().cast::<u8>().add(self.off).cast_const() }
    }
}

/// A layer's routed experts of one kind: all 256 matrices of `rows` x `cols` in one buffer, `stride` bytes apart
pub struct Experts {
    buf: DevBuf,
    ty: GType,
    cols: usize,
    stride: usize,
}

impl Experts {
    fn ptr(&self, e: usize) -> *const u8 {
        // SAFETY: e < n_expert (the router's ids); the buffer holds n_expert strides.
        unsafe { self.buf.ptr().cast::<u8>().add(e * self.stride).cast_const() }
    }
}

struct Hc {
    /// the down | inject rows (the final mixer: the down rows alone)
    down_inject: Mat,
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
    Ok(Mat { buf: Arc::new(buf), off: 0, ty: t.ty, rows, cols })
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
        v.push(Mat { buf: m.buf.clone(), off, ty: m.ty, rows: *p, cols: m.cols });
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
    Ok(Experts { buf, ty: t.ty, cols, stride })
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

struct GdnState {
    s: DevBuf,
    conv: DevBuf,
}

/// A conversation
pub struct Session {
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
}

impl Drop for Session {
    fn drop(&mut self) {
        self.committed.fetch_sub(self.dev_bytes, Relaxed);
    }
}

pub struct Checkpoint {
    pub pos: usize,
    pub bytes: usize,
    prev: [i32; 2],
    parts: Vec<Vec<u8>>,
}

const CK_MAGIC: &[u8; 8] = b"QWEN4CK1";

impl Checkpoint {
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(CK_MAGIC)?;
        w.write_all(&(self.pos as u64).to_le_bytes())?;
        for p in self.prev {
            w.write_all(&p.to_le_bytes())?;
        }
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
        if &magic != CK_MAGIC {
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
        Ok(Checkpoint { pos, bytes, prev, parts })
    }
}

/// Generation from a prompt: either the logits to draw the first token from, or a token committed but not fed
pub struct Decoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
}

impl Decoder {
    pub fn new(logits: Vec<f32>) -> Decoder {
        Decoder { logits: Some(logits), next: None }
    }
    pub fn after(next: u32) -> Decoder {
        Decoder { logits: None, next: Some(next) }
    }
    pub fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
}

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
    spare: usize,
    kv_mode: String,
    mmvq_experts: bool,
    ctx_wanted: usize,
    /// NS_Q4_EXACT=1: every product in float32 (the weights expanded to float32, float32 activations; no half or 8-bit
    /// rounding) - the parity check's gold path, slow
    exact: bool,
    /// the indexer's inputs rounded as llama.cpp's are (NS_Q4_IDX_ROUND, default on): the block input to bfloat16 before
    /// the BF16 projections (ggml's BF16 product converts its activations), the raw keys to half before pooling (its
    /// index cache is half) - so a near tie between two pools is decided as the reference decides it
    idx_round: bool,
    /// NS_Q4_PROFILE=1: each part of a pass timed with a sync around it (slower; the totals in the report lines), by [`PARTS`]
    profile: Option<Mutex<[(f64, u64); PARTS.len()]>>,
    /// the silo's split attention for passes of at most 8 rows: the cells of a part (NS_Q4_SATTN_PART, default 64; 0 = the
    /// plain kernel), when the silo has it
    split_part: usize,
    /// the silo's decode experts (the router's ids stay on the card: no read-back a layer; NS_Q4_SILO_EXPERTS=0 off)
    silo_experts: bool,
    /// a host-resident cache's first cells in VRAM (two tiers; needs the silo's attention; NS_Q4_KV_TIERS=0 off)
    tiers: bool,
    /// the last session's cells in VRAM / in pinned host memory (the report line)
    last_tiers: Mutex<(usize, usize)>,
}

/// The parts of a pass the profile times
const PARTS: [&str; 9] = ["embed + engram", "hc mix", "deltanet", "qsa", "hc combine", "router + ids", "routed experts", "shared expert", "head"];

/// The arena a pass of `chunk` rows needs: ~0.3 MB a row of activations and scratch, and the scores of a row group
fn arena_bytes(chunk: usize) -> usize {
    chunk * (320 << 10) + (400 << 20)
}

/// The host bytes of the K / V rows of `cap` cells in all the QSA layers, and the VRAM the pooled keys and the fixed states take
fn kv_bytes(g: &Geometry, cap: usize) -> usize {
    g.n_qsa() * cap * g.n_head_kv * g.head_dim * 2 * 2
}
fn fixed_bytes(g: &Geometry, cap: usize) -> usize {
    let gdn = (g.n_layer - g.n_qsa()) * (g.gdn_v * g.gdn_d * g.gdn_d * 4 + (g.gdn_conv - 1) * g.conv_dim() * 4);
    let pooled = g.n_qsa() * ((cap / g.kpool + 2) * g.idx_dim * 2 + g.kpool * g.idx_dim * 4);
    gdn + pooled + (g.ple_conv - 1) * g.ple_ngram * g.hc * g.n_embd * 4
}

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
        let need = weights as usize + arena_n + fixed_bytes(&g, ctx_wanted) + spare;
        if need > total as usize || free.is_some_and(|x| need > x as usize) {
            return Err(nextsycl_core::Error::no_room(format!("qwen4: the weights ({:.2} GiB), the arena ({:.2} GiB) and the {:.1} GiB spare need {:.2} GiB; the card has {:.2} GiB{}",
                gib(weights as usize), gib(arena_n), gib(spare), gib(need), gib(total as usize), free.map_or(String::new(), |x| format!(" ({:.2} free)", gib(x as usize))))));
        }
        let mut bytes = 0u64;
        let n = g.n_embd;
        let mut layers = Vec::with_capacity(g.n_layer);
        for l in 0..g.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let hc = |part: &str, bytes: &mut u64| -> Result<Hc> {
                Ok(Hc {
                    down_inject: load_mat(f, &gpu, &p(&format!("hc_{part}_down_inject.weight")), bytes)?,
                    up: load_mat(f, &gpu, &p(&format!("hc_{part}_up.weight")), bytes)?,
                    norm: load_f32(f, &gpu, &p(&format!("hc_{part}_norm.weight")), g.hc * n, bytes)?,
                    inject: true,
                })
            };
            let hc_attn = hc("attn", &mut bytes)?;
            let hc_ffn = hc("ffn", &mut bytes)?;
            let mix = if g.is_gdn(l) {
                let qkvz = load_split(f, &gpu, &p("attn_qkv_gate.weight"), &[g.conv_dim(), g.inner()], &mut bytes)?;
                let mut qz = qkvz.into_iter();
                let (qkv, z) = (qz.next().unwrap(), qz.next().unwrap());
                let ba = load_split(f, &gpu, &p("ssm_beta_alpha.weight"), &[g.gdn_v, g.gdn_v], &mut bytes)?;
                let mut ba = ba.into_iter();
                let (beta, alpha) = (ba.next().unwrap(), ba.next().unwrap());
                Mixer::Gdn(Box::new(Gdn {
                    qkv,
                    z,
                    beta,
                    alpha,
                    conv: load_f32(f, &gpu, &p("ssm_conv1d.weight"), g.conv_dim() * g.gdn_conv, &mut bytes)?,
                    a: load_f32(f, &gpu, &p("ssm_a"), g.gdn_v, &mut bytes)?,
                    dt: load_f32(f, &gpu, &p("ssm_dt.bias"), g.gdn_v, &mut bytes)?,
                    norm: load_f32(f, &gpu, &p("ssm_norm.weight"), g.gdn_d, &mut bytes)?,
                    out: load_mat(f, &gpu, &p("ssm_out.weight"), &mut bytes)?,
                }))
            } else {
                Mixer::Qsa(Box::new(Qsa {
                    q: load_mat(f, &gpu, &p("attn_q.weight"), &mut bytes)?,
                    k: load_mat(f, &gpu, &p("attn_k.weight"), &mut bytes)?,
                    v: load_mat(f, &gpu, &p("attn_v.weight"), &mut bytes)?,
                    o: load_mat(f, &gpu, &p("attn_output.weight"), &mut bytes)?,
                    qn: load_f32(f, &gpu, &p("attn_q_norm.weight"), g.head_dim, &mut bytes)?,
                    kn: load_f32(f, &gpu, &p("attn_k_norm.weight"), g.head_dim, &mut bytes)?,
                    iq: load_f32(f, &gpu, &p("indexer.q_proj.weight"), g.idx_heads * g.idx_dim * n, &mut bytes)?,
                    ik: load_f32(f, &gpu, &p("indexer.k_proj.weight"), g.idx_dim * n, &mut bytes)?,
                    iqn: load_f32(f, &gpu, &p("indexer.q_norm.weight"), g.idx_dim, &mut bytes)?,
                    ikn: load_f32(f, &gpu, &p("indexer.k_norm.weight"), g.idx_dim, &mut bytes)?,
                }))
            };
            let moe = Moe {
                router: load_mat(f, &gpu, &p("ffn_gate_inp.weight"), &mut bytes)?,
                sh_gate_inp: load_f32(f, &gpu, &p("ffn_gate_inp_shexp.weight"), n, &mut bytes)?,
                gate: load_experts(f, &gpu, &p("ffn_gate_exps.weight"), g.n_expert, &mut bytes)?,
                up: load_experts(f, &gpu, &p("ffn_up_exps.weight"), g.n_expert, &mut bytes)?,
                down: load_experts(f, &gpu, &p("ffn_down_exps.weight"), g.n_expert, &mut bytes)?,
                sh_gate: load_mat(f, &gpu, &p("ffn_gate_shexp.weight"), &mut bytes)?,
                sh_up: load_mat(f, &gpu, &p("ffn_up_shexp.weight"), &mut bytes)?,
                sh_down: load_mat(f, &gpu, &p("ffn_down_shexp.weight"), &mut bytes)?,
            };
            let ple = if l == g.ple_layer {
                let heads = g.ple_heads() * g.ple_dim;
                Some(PleW {
                    key: load_f32(f, &gpu, &p("ple_key.weight"), g.hc * n * heads, &mut bytes)?,
                    value: load_f32(f, &gpu, &p("ple_value.weight"), n * heads, &mut bytes)?,
                    nk: load_f32(f, &gpu, &p("ple_norm_key.weight"), g.hc * n, &mut bytes)?,
                    nq: load_f32(f, &gpu, &p("ple_norm_query.weight"), g.hc * n, &mut bytes)?,
                    nc: load_f32(f, &gpu, &p("ple_norm_conv.weight"), g.hc * n, &mut bytes)?,
                    conv: load_f32(f, &gpu, &p("ple_conv1d.weight"), g.hc * n * g.ple_conv, &mut bytes)?,
                })
            } else {
                None
            };
            layers.push(Layer { hc_attn, hc_ffn, mix, moe, ple });
            if l % 8 == 7 {
                log(format!("loaded {} layers, {:.1} GiB, {:.0} s", l + 1, gib(bytes as usize), t0.elapsed().as_secs_f64()));
            }
        }
        let head = Hc {
            down_inject: load_mat(f, &gpu, "output_hc_down.weight", &mut bytes)?,
            up: load_mat(f, &gpu, "output_hc_up.weight", &mut bytes)?,
            norm: load_f32(f, &gpu, "output_hc_norm.weight", g.hc * n, &mut bytes)?,
            inject: false,
        };
        let output = load_mat(f, &gpu, "output.weight", &mut bytes)?;
        let embd = tensor(f, "token_embd.weight")?.clone();
        let embd_levels = ple::levels(embd.ty).ok_or_else(|| e(format!("token_embd.weight: {} rows; this engine reads IQ4_NL or Q4_0", embd.ty.name())))?;
        let table = ple::Table::open(&g, f)?;
        let arena = Arena::new(&gpu, arena_n)?;
        gpu.sync()?;
        let mmvq_experts = layers.iter().all(|l| [&l.moe.gate, &l.moe.up, &l.moe.down].iter().all(|x| x.cols.is_multiple_of(256) && Self::mmvq_type_ok(k, x.ty)));
        let committed = Arc::new(AtomicUsize::new(bytes as usize + arena_n));
        let load_seconds = t0.elapsed().as_secs_f64();
        let kv_mode = env_str("NS_Q4_KV").unwrap_or_else(|| "auto".to_string());
        let exact = env_str("NS_Q4_EXACT").is_some_and(|v| v != "0");
        let idx_round = env_str("NS_Q4_IDX_ROUND").is_none_or(|v| v != "0");
        // SAFETY: plain query.
        let split_ok = k.silo.as_ref().is_some_and(|s| unsafe { (s.sattn_split_supported)(g.head_dim as i64, g.n_head as i64, g.n_head_kv as i64) } != 0);
        let split_part = if split_ok { env_f64("NS_Q4_SATTN_PART").map_or(64, |v| v as usize) } else { 0 };
        let split_part = if split_part > 0 { split_part.max(4) } else { 0 };
        // SAFETY: plain queries.
        let silo_experts = env_str("NS_Q4_SILO_EXPERTS").is_none_or(|v| v != "0")
            && k.silo.as_ref().is_some_and(|s| layers.iter().all(|l| [&l.moe.gate, &l.moe.up, &l.moe.down].iter().all(|x| unsafe { (s.experts_supported)(x.ty.code() as i32, x.cols as i64) } != 0)));
        log(format!("silo: {}{}", if silo_experts { "decode experts on the card's ids; " } else { "" }, match (&k.silo, split_part) {
            (None, _) => "none (the engine's own kernels)".to_string(),
            (Some(_), 0) => "loaded; split attention off".to_string(),
            (Some(_), p) => format!("loaded; decode attention split in parts of {p} cells"),
        }));
        if exact {
            log("NS_Q4_EXACT: every product in float32 (the parity path; slow)".to_string());
        }
        log(format!("{:.2} GiB on the card in {:.1} s; prompt passes of {chunk} rows (arena {:.2} GiB); K / V rows: {kv_mode}; fast decode experts: {mmvq_experts}", gib(bytes as usize), load_seconds, gib(arena_n)));
        let (dev_kv, host_kv) = (kv_bytes(&g, ctx_wanted), kv_bytes(&g, ctx_wanted));
        log(format!("plan for {ctx_wanted} cells: K / V {:.2} GiB (VRAM or pinned host), pooled keys + states {:.2} GiB on the card; after the weights and the arena {:.2} GiB of the card are left, {:.1} GiB of it spare",
                    gib(dev_kv.max(host_kv)), gib(fixed_bytes(&g, ctx_wanted)), gib((total as usize).saturating_sub(bytes as usize + arena_n)), gib(spare)));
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
            spare,
            kv_mode,
            mmvq_experts,
            ctx_wanted,
            exact,
            idx_round,
            profile: env_str("NS_Q4_PROFILE").filter(|v| v != "0").map(|_| Mutex::new([(0.0, 0); PARTS.len()])),
            split_part,
            silo_experts,
            tiers: k.silo.is_some() && env_str("NS_Q4_KV_TIERS").is_none_or(|v| v != "0"),
            last_tiers: Mutex::new((0, 0)),
        })
    }

    /// `f` timed as part `part` of the profile (a sync before and after) when profiling, else just run
    fn timed<T>(&self, part: usize, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let Some(p) = &self.profile else { return f() };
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
    fn lap(&self, part: usize, t0: &mut Option<std::time::Instant>) -> Result<()> {
        let Some(p) = &self.profile else { return Ok(()) };
        self.gpu.sync()?;
        let now = std::time::Instant::now();
        if let (Some(s), true) = (*t0, part < PARTS.len()) {
            let mut p = p.lock().unwrap();
            p[part].0 += (now - s).as_secs_f64();
            p[part].1 += 1;
        }
        *t0 = Some(now);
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
        .chain(self.profile.as_ref().map(|p| {
            let p = p.lock().unwrap();
            let total: f64 = p.iter().map(|x| x.0).sum();
            let parts: Vec<String> = PARTS.iter().zip(p.iter()).map(|(n, (s, c))| format!("{n} {:.3} s ({:.1}%, {c} calls)", s, 100.0 * s / total.max(1e-9))).collect();
            format!("[profile, {total:.3} s timed: {}]", parts.join("; "))
        }))
        .collect()
    }

    // ---- sessions

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let g = &self.g;
        let cap = max_ctx.max(16);
        let kv = kv_bytes(g, cap);
        let fixed = fixed_bytes(g, cap);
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
        // has beside the states, the spare and NS_Q4_KV_RESERVE_GIB (default 1: another session), whole pools, 4096 cells at least
        let per_cell = kv_bytes(g, 1);
        // (NS_Q4_KV_DEV_CELLS=N: at most N cells in VRAM - a check of the two tiers on a short prompt, with NS_Q4_KV=host too)
        let most = env_f64("NS_Q4_KV_DEV_CELLS").map_or(usize::MAX, |v| v as usize);
        let ndev = if on_host && self.tiers && (self.kv_mode != "host" || most < usize::MAX) {
            let reserve = (env_f64("NS_Q4_KV_RESERVE_GIB").unwrap_or(1.0).max(0.0) * GIB as f64) as usize;
            let room = (total as usize).saturating_sub(committed + fixed + self.spare + reserve).min(free.map_or(usize::MAX, |x| (x as usize).saturating_sub(fixed + self.spare + reserve)));
            let n = (room / per_cell).min(cap).min(most) / g.kpool * g.kpool;
            if n >= 4096.min(most) && n < cap { n } else { 0 }
        } else {
            0
        };
        let host_kv = kv_bytes(g, cap - ndev);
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
        for l in 0..g.n_layer {
            if g.is_gdn(l) {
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
                qsa.push(Cache { _host: host, k, v, dev, ndev, cap, pooled: DevBuf::new(&self.gpu, (cap / g.kpool + 2) * g.idx_dim * 2)?, ring: zeros(g.kpool * g.idx_dim * 4)? });
            }
        }
        let ple_hist = zeros((g.ple_conv - 1) * g.ple_ngram * g.hc * g.n_embd * 4)?;
        self.gpu.sync()?;
        let dev_bytes = fixed + if on_host { kv_bytes(g, ndev) } else { kv };
        *self.last_tiers.lock().unwrap() = if on_host { (ndev, cap - ndev) } else { (cap, 0) };
        self.committed.fetch_add(dev_bytes, Relaxed);
        Ok(Session { pos: 0, max_ctx, cap, gdn, qsa, ple_hist, prev: [-1, -1], last_rows: 0, dev_bytes, committed: self.committed.clone() })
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
        self.gpu.sync()?;
        s.pos = 0;
        s.prev = [-1, -1];
        s.last_rows = 0;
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
        self.gpu.sync()?;
        dst.pos = src.pos;
        dst.prev = src.prev;
        dst.last_rows = 0;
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

    #[allow(clippy::too_many_arguments)]
    fn mmvq_at(&self, ty: GType, w: *const u8, xq: *const u8, cols: usize, rows: usize, n: usize, y: *mut f32) -> Result<()> {
        // SAFETY: w is a device matrix of rows * cols values, xq the n quantized columns, y n * rows floats (the callers' sizes).
        let rc = unsafe { (self.k.mmvq)(self.raw(), ty.code() as i32, w.cast(), xq.cast(), y, cols as i64, rows as i64, n as i64) };
        ffi::check(rc, "mmvq")
    }

    /// y [t, rows] = x [t, cols] . W^T for the matrix of `rows` x `cols` stored values of type `ty` at `w`
    #[allow(clippy::too_many_arguments)]
    fn prod(&self, ty: GType, w: *const u8, rows: usize, cols: usize, x: *const f32, t: usize, y: *mut f32) -> Result<()> {
        let raw = self.raw();
        if ty == GType::F32 {
            // decode widths a row at a time: oneMKL picks its kernel by the row count, and a verify pass's rows must be the one-token passes' own
            let per = if t <= 8 { 1 } else { t };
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
        if t <= 8 && cols.is_multiple_of(256) && Self::mmvq_type_ok(self.k, ty) {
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

    fn matmul(&self, w: &Mat, x: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        if x.floats() < t * w.cols || y.floats() < t * w.rows {
            return Err(e(format!("matmul {}x{}: buffers of {} and {} floats for {t} rows", w.rows, w.cols, x.floats(), y.floats())));
        }
        self.prod(w.ty, w.ptr(), w.rows, w.cols, x.fp(), t, y.fp())
    }

    fn matmul_f32(&self, w: &DevBuf, rows: usize, cols: usize, x: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        if x.floats() < t * cols || y.floats() < t * rows || w.floats() < rows * cols {
            return Err(e(format!("matmul {rows}x{cols}: buffers too small")));
        }
        self.prod(GType::F32, w.ptr().cast::<u8>().cast_const(), rows, cols, x.fp(), t, y.fp())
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
        self.matmul(&hc.down_inject, &xn, t, &li)?;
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

    fn ple_block(&self, s: &mut Session, l: usize, r: &DevBuf, t: usize, tokens: &[u32], tap: Tap) -> Result<()> {
        let g = &self.g;
        let w = self.layers[l].ple.as_ref().ok_or_else(|| e("no engram weights"))?;
        let (n, hcn) = (g.n_embd, g.hc);
        let heads = g.ple_heads() * g.ple_dim;
        let rows = self.table.rows(tokens, &mut s.prev);
        let emb_host = self.table.gather(&rows)?;
        let ar = self.ar();
        let m = ar.mark();
        let emb = ar.f32(t * heads)?;
        // SAFETY: plain floats as bytes.
        emb.write(0, unsafe { std::slice::from_raw_parts(emb_host.as_ptr().cast::<u8>(), emb_host.len() * 4) })?;
        let key = ar.f32(t * hcn * n)?;
        let value = ar.f32(t * n)?;
        self.matmul_f32(&w.key, hcn * n, heads, &emb, t, &key)?;
        self.matmul_f32(&w.value, n, heads, &emb, t, &value)?;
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
            ffi::check((self.k.ple_conv)(rawp, normed.fp(), s.ple_hist.fp(), hist2.fp(), w.conv.fp(), conv.fp(), t as i64, (hcn * n) as i64, g.ple_conv as i64, g.ple_ngram as i64), "ple_conv")?;
            tap(&format!("ple_conv_out-{l}"), &conv)?;
            ffi::check((self.k.ple_add)(rawp, r.fp(), gated.fp(), conv.fp(), tn * n as i64), "ple_add")?;
        }
        ar.rewind(m);
        Ok(())
    }

    // ---- the mixers

    /// A DeltaNet layer on h [t, n]: its output [t, n]
    fn gdn_layer(&self, a: &Gdn, st: &GdnState, l: usize, h: &DevBuf, t: usize, tap: Tap) -> Result<DevBuf> {
        let g = &self.g;
        let (hv, hk, d, cd, inner) = (g.gdn_v, g.gdn_k, g.gdn_d, g.conv_dim(), g.inner());
        let ar = self.ar();
        let out = ar.f32(t * g.n_embd)?;
        let m = ar.mark();
        let qkv = ar.f32(t * cd)?;
        let z = ar.f32(t * inner)?;
        let beta = ar.f32(t * hv)?;
        let alpha = ar.f32(t * hv)?;
        self.matmul(&a.qkv, h, t, &qkv)?;
        self.matmul(&a.z, h, t, &z)?;
        self.matmul(&a.beta, h, t, &beta)?;
        self.matmul(&a.alpha, h, t, &alpha)?;
        let eg = ar.f32(t * hv * d)?;
        let co = ar.f32(t * cd)?;
        let q = ar.f32(t * hv * d)?;
        let kk = ar.f32(t * hv * d)?;
        let v = ar.f32(t * hv * d)?;
        let o = ar.f32(t * hv * d)?;
        let y = ar.f32(t * inner)?;
        let (raw, qd) = (self.raw(), hk * d);
        // SAFETY: the buffers as named in glm.h / q35.h / q4.h.
        unsafe {
            ffi::check((self.k.gdn_gates)(raw, alpha.fp(), beta.fp(), a.dt.fp(), a.a.fp(), eg.fp(), t as i64, hv as i64, d as i64), "gdn_gates")?;
            ffi::check((self.k.conv_silu)(raw, qkv.fp(), st.conv.fp(), a.conv.fp(), co.fp(), t as i64, cd as i64, g.gdn_conv as i32, std::ptr::null_mut()), "conv_silu")?;
            tap(&format!("conv_output_silu-{l}"), &co)?;
            ffi::check((self.k.expand)(raw, co.fp(), cd as i64, q.fp(), t as i64, hk as i64, hv as i64, d as i64), "expand q")?;
            ffi::check((self.k.expand)(raw, co.fp().add(qd), cd as i64, kk.fp(), t as i64, hk as i64, hv as i64, d as i64), "expand k")?;
            ffi::check((self.k.expand)(raw, co.fp().add(2 * qd), cd as i64, v.fp(), t as i64, hv as i64, hv as i64, d as i64), "expand v")?;
            ffi::check((self.k.l2_norm)(raw, q.fp(), (t * hv) as i64, d as i64, g.eps), "l2 q")?;
            ffi::check((self.k.l2_norm)(raw, kk.fp(), (t * hv) as i64, d as i64, g.eps), "l2 k")?;
            ffi::check((self.k.kda_scan)(raw, q.fp(), kk.fp(), v.fp(), eg.fp(), beta.fp(), st.s.fp(), o.fp(), t as i64, hv as i64, d as i64, std::ptr::null_mut()), "delta rule")?;
            ffi::check((self.k.gdn_out)(raw, o.fp(), z.fp(), inner as i64, a.norm.fp(), y.fp(), t as i64, hv as i64, d as i64, g.eps), "gated norm")?;
        }
        tap(&format!("attn_output-{l}"), &o)?;
        tap(&format!("final_output-{l}"), &y)?;
        self.matmul(&a.out, &y, t, &out)?;
        ar.rewind(m);
        Ok(out)
    }

    /// A QSA layer on h [t, n] at positions p0..: its output [t, n]
    #[allow(clippy::too_many_arguments)]
    fn qsa_layer(&self, a: &Qsa, c: &Cache, h: &DevBuf, t: usize, p0: usize, l: usize, tap: Tap) -> Result<DevBuf> {
        let g = &self.g;
        let (hq, hkv, d, n) = (g.n_head, g.n_head_kv, g.head_dim, g.n_embd);
        let (id, ih) = (g.idx_dim, g.idx_heads);
        let ar = self.ar();
        let out = ar.f32(t * n)?;
        let m = ar.mark();
        let qf = ar.f32(t * hq * d * 2)?;
        let kr = ar.f32(t * hkv * d)?;
        let vr = ar.f32(t * hkv * d)?;
        self.matmul(&a.q, h, t, &qf)?;
        self.matmul(&a.k, h, t, &kr)?;
        self.matmul(&a.v, h, t, &vr)?;
        let qn = ar.f32(t * hq * d)?;
        let kn = ar.f32(t * hkv * d)?;
        let raw = self.raw();
        let (theta, n_rot, eps) = (g.rope_base, g.n_rot as i64, g.eps);
        // SAFETY: the buffers as named in q35.h: qf rows of H x 2D (q | gate per head), kr / vr rows of Hkv x D; the caches [Hkv][cap][D] half.
        unsafe {
            ffi::check((self.k.qk_norm_rope)(raw, qf.fp(), (hq * d * 2) as i64, (2 * d) as i64, qn.fp(), (hq * d) as i64, t as i64, hq as i64, d as i64, a.qn.fp(), eps, n_rot, theta, p0 as i64), "q norm rope")?;
            ffi::check((self.k.qk_norm_rope)(raw, kr.fp(), (hkv * d) as i64, d as i64, kn.fp(), (hkv * d) as i64, t as i64, hkv as i64, d as i64, a.kn.fp(), eps, n_rot, theta, p0 as i64), "k norm rope")?;
            for (tk, tv, first, len) in c.tiers() {
                let (a, b) = (p0.max(first), (p0 + t).min(first + len));
                if a < b {
                    let r = a - p0;
                    ffi::check((self.k.kv_store)(raw, kn.fp().add(r * hkv * d), (hkv * d) as i64, vr.fp().add(r * hkv * d), (hkv * d) as i64, (b - a) as i64, hkv as i64, d as i64, len as i64,
                                                 (a - first) as i64, tk.ptr(), tv.ptr()), "kv_store")?;
                }
            }
        }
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
        // SAFETY: kraw t * 128 floats, the ring [4][128], pooled [cap / 4 + 2][128] half; iqp / qi t * 4 * 128.
        unsafe {
            ffi::check((self.k.idx_pool)(raw, kraw.fp(), c.ring.fp(), a.ikn.fp(), c.pooled.ptr(), t as i64, p0 as i64, id as i64, eps, n_rot, theta), "idx_pool")?;
            ffi::check((self.k.idx_ring)(raw, kraw.fp(), c.ring.fp(), t as i64, p0 as i64, id as i64), "idx_ring")?;
            ffi::check((self.k.qk_norm_rope)(raw, iqp.fp(), (ih * id) as i64, id as i64, qi.fp(), (ih * id) as i64, t as i64, ih as i64, id as i64, a.iqn.fp(), eps, n_rot, theta, p0 as i64), "indexer q")?;
        }
        tap(&format!("indexer_q-{l}"), &qi)?;
        let pools = (p0 + t) / g.kpool;
        let top = pools.min(g.idx_top / g.kpool);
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
            // the scores of a group of rows at a time (a row is `pools` floats: 1 MB at 262,144 pools)
            let per = ((256usize << 20) / (pools * 4)).clamp(1, t);
            let scale = 1.0 / (id as f32).sqrt();
            let mut r0 = 0;
            while r0 < t {
                let gr = per.min(t - r0);
                let m2 = ar.mark();
                let score = ar.f32(gr * pools)?;
                let sel = ar.bytes(gr * top * 4)?;
                // SAFETY: qi rows r0.. (4 x 128), pooled's first `pools` rows, score gr * pools, sel gr * top ids, qn rows r0.., att rows r0...
                unsafe {
                    ffi::check((self.k.idx_score)(raw, qi.fp().add(r0 * ih * id), c.pooled.ptr().cast_const(), score.fp(), gr as i64, pools as i64, pools as i64, (p0 + r0) as i64, ih as i64, id as i64, scale), "idx_score")?;
                    ffi::check((self.k.topk)(raw, score.fp(), sel.ptr().cast::<i32>(), gr as i64, pools as i64, pools as i64, top as i64), "topk")?;
                    let selp = sel.ptr().cast::<i32>().cast_const();
                    match (self.k.silo.as_ref(), self.split_part > 0 && gr <= 8) {
                        (Some(sf), true) => {
                            let part = self.split_part as i64;
                            let scratch = ar.bytes((sf.sattn_split_scratch)(gr as i64, hkv as i64, top as i64, part))?;
                            ffi::check((sf.sattn_split)(raw, qn.fp().add(r0 * hq * d), (hq * d) as i64, kd, vd, ndev as i64, kh, vh, hcap as i64, selp, top as i64, gr as i64, hq as i64, hkv as i64, d as i64,
                                                        (p0 + r0) as i64, att.fp().add(r0 * hq * d), scratch.ptr(), part), "sattn_split")?;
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
                ar.rewind(m2);
                r0 += gr;
            }
        }
        tap(&format!("kqv_out-{l}"), &att)?;
        // SAFETY: att t * H * D floats; qf's gates at row stride 2 H D.
        unsafe {
            ffi::check((self.k.gate_mul)(raw, att.fp(), qf.fp(), (hq * d * 2) as i64, t as i64, hq as i64, d as i64), "gate_mul")?;
        }
        tap(&format!("attn_gated-{l}"), &att)?;
        self.matmul(&a.o, &att, t, &out)?;
        ar.rewind(m);
        Ok(out)
    }

    // ---- the experts

    /// The FFN of a layer on h [t, n]: [t, n]
    fn ffn(&self, l: usize, h: &DevBuf, t: usize, tap: Tap) -> Result<DevBuf> {
        let g = &self.g;
        let w = &self.layers[l].moe;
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
        ffi::check(unsafe { (self.k.route)(raw, logits.fp(), ids.ptr().cast::<i32>(), wts.fp(), t as i64, ne as i64, nu as i64) }, "route")?;
        // the routed experts' sum into `out`
        // SAFETY: plain size query.
        let col = unsafe { (self.k.q8_1_bytes)(ff as i64, 1) };
        let on_card = t == 1 && self.mmvq_experts && !self.exact && self.silo_experts && col.is_multiple_of(36);
        let idv: Vec<usize> = if on_card {
            Vec::new()
        } else {
            let mut idb = vec![0u8; t * nu * 4];
            ids.read(0, &mut idb)?;
            idb.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize).collect()
        };
        self.lap(5, &mut t0)?;
        out.fill(0)?;
        if let (true, Some(sf)) = (on_card, self.k.silo.as_ref()) {
            // the silo: one launch a matrix kind for the 8 experts, their matrices found by the ids on the card
            let mm = ar.mark();
            let xq = self.quantize(h.fp(), 1, n)?;
            let yg = ar.f32(nu * ff)?;
            let yu = ar.f32(nu * ff)?;
            let ys = ar.f32(nu * n)?;
            let idp = ids.ptr().cast::<i32>().cast_const();
            // SAFETY: the experts' buffers hold n_expert strides; ids nu ids < n_expert (route's); xq one column, yg / yu nu * ff, ys nu * n floats.
            unsafe {
                ffi::check((sf.experts)(raw, w.gate.ty.code() as i32, w.gate.buf.ptr(), w.gate.stride as i64, idp, xq.ptr(), 0, yg.fp(), n as i64, ff as i64, nu as i64), "experts gate")?;
                ffi::check((sf.experts)(raw, w.up.ty.code() as i32, w.up.buf.ptr(), w.up.stride as i64, idp, xq.ptr(), 0, yu.fp(), n as i64, ff as i64, nu as i64), "experts up")?;
                ffi::check((self.k.swiglu)(raw, yg.fp(), yu.fp(), yg.fp(), (nu * ff) as i64), "swiglu")?;
            }
            let aq = self.quantize(yg.fp(), nu, ff)?;
            // SAFETY: as above; aq nu columns of col bytes (36-byte blocks).
            unsafe {
                ffi::check((sf.experts)(raw, w.down.ty.code() as i32, w.down.buf.ptr(), w.down.stride as i64, idp, aq.ptr(), (col / 36) as i64, ys.fp(), ff as i64, n as i64, nu as i64), "experts down")?;
                ffi::check((self.k.moe_combine)(raw, out.fp(), ys.fp(), wts.fp(), 1, nu as i64, n as i64), "moe_combine")?;
            }
            ar.rewind(mm);
        } else if t == 1 && self.mmvq_experts && !self.exact {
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
                    self.prod(w.gate.ty, w.gate.ptr(ex), ff, n, xe.fp(), cnt, yg.fp())?;
                    self.prod(w.up.ty, w.up.ptr(ex), ff, n, xe.fp(), cnt, yu.fp())?;
                    ffi::check((self.k.swiglu)(raw, yg.fp(), yu.fp(), yg.fp(), (cnt * ff) as i64), "swiglu")?;
                    self.prod(w.down.ty, w.down.ptr(ex), n, ff, yg.fp(), cnt, yd.fp())?;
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

    // ---- a pass

    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n = self.g.n_embd;
        let row = n / 32 * 18;
        let mut out = vec![0f32; tokens.len() * n];
        let mut buf = vec![0u8; row];
        for (i, &t) in tokens.iter().enumerate() {
            if t as usize >= self.g.n_vocab {
                return Err(e(format!("token {t} is past the vocabulary of {}", self.g.n_vocab)));
            }
            self.f.read_into(&self.embd, t as u64 * row as u64, &mut buf).map_err(|x| e(x.0))?;
            ple::decode_row(&self.embd_levels, &buf, &mut out[i * n..(i + 1) * n]);
        }
        Ok(out)
    }

    /// One forward pass of at most a chunk: the last `n_out` rows' logits
    fn pass(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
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
        let n_out = n_out.min(t);
        let (n, hcn) = (g.n_embd, g.hc);
        let p0 = s.pos;
        let ar = self.ar();
        ar.reset();
        let prev = s.prev;
        let emb_host = self.embed(tokens)?;
        let r = ar.f32(t * hcn * n)?;
        let emb = ar.f32(t * n)?;
        // SAFETY: plain floats as bytes.
        emb.write(0, unsafe { std::slice::from_raw_parts(emb_host.as_ptr().cast::<u8>(), emb_host.len() * 4) })?;
        tap("model.input_embed", &emb)?;
        // SAFETY: emb t * n floats, r t * 4 * n.
        ffi::check(unsafe { (self.k.bcast)(self.raw(), emb.fp(), r.fp(), t as i64, hcn as i64, n as i64) }, "bcast")?;
        tap("hc_init", &r)?;
        let (mut gi, mut qi) = (0, 0);
        let res = (|| -> Result<()> {
            for l in 0..g.n_layer {
                let lw = &self.layers[l];
                if l == g.ple_layer {
                    self.timed(0, || self.ple_block(s, l, &r, t, tokens, &mut *tap))?;
                }
                let m = ar.mark();
                let (mixed, inj) = self.timed(1, || self.hc_mix(&lw.hc_attn, r.fp(), t, &mut *tap, &format!("-{l}")))?;
                let inj = inj.ok_or_else(|| e("hc inject"))?;
                tap(&format!("hc_mixed-{l}"), &mixed)?;
                let cur = match &lw.mix {
                    Mixer::Gdn(a) => {
                        let o = self.timed(2, || self.gdn_layer(a, &s.gdn[gi], l, &mixed, t, &mut *tap))?;
                        gi += 1;
                        tap(&format!("linear_attn_out-{l}"), &o)?;
                        o
                    }
                    Mixer::Qsa(a) => {
                        let o = self.timed(3, || self.qsa_layer(a, &s.qsa[qi], &mixed, t, p0, l, &mut *tap))?;
                        qi += 1;
                        tap(&format!("attn_output-{l}"), &o)?;
                        o
                    }
                };
                self.timed(4, || self.hc_combine(&r, &cur, &inj, t))?;
                ar.rewind(m);
                let m = ar.mark();
                let (mixed, inj) = self.timed(1, || self.hc_mix(&lw.hc_ffn, r.fp(), t, &mut *tap, &format!("-{l}#2")))?;
                let inj = inj.ok_or_else(|| e("hc inject"))?;
                tap(&format!("hc_mixed-{l}#2"), &mixed)?;
                let cur = self.ffn(l, &mixed, t, &mut *tap)?;
                self.timed(4, || self.hc_combine(&r, &cur, &inj, t))?;
                tap(&format!("l_last-{l}"), &r)?;
                ar.rewind(m);
            }
            Ok(())
        })();
        if let Err(x) = res {
            // the state of the layers run so far is not the conversation's any more: make the failure visible, not silent
            self.gpu.sync().ok();
            return Err(x);
        }
        s.pos += t;
        s.last_rows = t;
        s.prev = {
            let mut p = prev;
            for tk in tokens {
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
        self.timed(8, || {
            let (mixed, _) = self.hc_mix(&self.head, rows, n_out, &mut *tap, "")?;
            tap("result_norm", &mixed)?;
            self.prod(self.output.ty, self.output.ptr(), self.output.rows, self.output.cols, mixed.fp(), n_out, logits.fp())
        })?;
        tap("result_output", &logits)?;
        let all = logits.to_f32()?;
        Ok(all.chunks(g.n_vocab).map(<[f32]>::to_vec).collect())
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
            let rows = self.pass(s, c, usize::from(last), &mut *tap)?;
            if last {
                logits = rows.into_iter().next().unwrap_or_default();
            }
            done += c.len();
        }
        Ok((done, logits))
    }

    pub fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        self.pass(s, tokens, n_out, tap)
    }

    pub fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        if keep > s.last_rows {
            return Err(e("rollback past the last pass"));
        }
        if keep < s.last_rows {
            return Err(e(format!("qwen4 keeps no states inside a pass (a rollback to {keep} of {}): verify passes are not used", s.last_rows)));
        }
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
        Ok(Checkpoint { pos: s.pos, bytes, prev: s.prev, parts })
    }

    pub fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let g = &self.g;
        if ck.pos > s.cap {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.cap)));
        }
        let want = 2 * s.gdn.len() + 4 * s.qsa.len() + 1;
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
        self.gpu.sync()?;
        s.pos = ck.pos;
        s.prev = ck.prev;
        s.last_rows = 0;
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
    fn bf16_widens_to_the_top_half_of_a_float() {
        assert_eq!(bf16_to_f32([0x80, 0x3f]), 1.0);
        assert_eq!(bf16_to_f32([0x00, 0xc0]), -2.0);
    }
}
