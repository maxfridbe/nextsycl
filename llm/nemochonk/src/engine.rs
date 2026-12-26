//! NemoChonk (`nemochonk`, llama.cpp's src/models/nemochonk.cpp, PR 35028: Mistral 5 Nano Preview, 95B-A7B): 40 layers
//! over three hyper-connection streams. Each layer reads the streams (a weighted sum, RMS-normed), runs its mixer - a
//! gated delta-product layer (32 of them) or MQA attention with a DSA indexer (8) - and writes the result back through a
//! 3 x 3 mix of the streams plus a weighted copy of the output; then, when it has one, its feed-forward the same way: a
//! dense relu^2 FFN (layers 0, 1, 38, 39) or a latent MoE (a sigmoid router with a selection bias picks 10 of 512
//! experts; the token projected to a 768-wide latent, each expert relu^2(up) then down there, the sum RMS-normed and
//! projected back; plus a relu^2 shared expert on the full width). The MoE routes on a read of the streams taken before
//! the layer's mixer (`hc_moe_read`, `ffn_pre_exp_norm`). relu^2 everywhere behind llama.cpp's soft cap,
//! relu(16 tanh(x / 16))^2.
//!
//! ```text
//!   X = [x, x, x]                                          x = embed(tokens)
//!   per layer:  h = read(X, attn);  r = read(X, moe)
//!               X = mix_attn X + w_attn * mixer(h)       mixer: gated delta product | MQA + DSA
//!               X = mix_ffn X + w_ffn * ffn(read(X, ffn), r)
//!   logits = output(read(X, head))                         read(X, w, n) = rms_norm(sum_s w_s X_s) * n
//! ```
//!
//! The gated delta product (llama.cpp's build_gdp): q | k | v projections (24 heads; q 128, three k of 128 and three v of
//! 64 a head) through a causal conv of 4 and SiLU, q and k L2-normed, beta = sigmoid(W x) (three a head), the decay
//! exp(softplus(W_a x + dt_bias) * A) once a token, then three delta-rule updates of the state [128][64] a head, read
//! with q after the last (scaled 1/sqrt(128)); the output rms_norm(o * silu(W_g x)) * w per head of 64, then W_o.
//! The attention: 16 query heads of 256 on one key head, no positions, scale 1/16; past top_k (2,048) keys a row the
//! DSA indexer's picks: its keys LayerNorm(W_k x) (128) cached beside the keys, its queries W_qb LayerNorm(x) (4 heads
//! of 128), its head weights W_p x / sqrt(512); a key's score sum_h w_h relu(q_h . k), the top 2,048 of the row's
//! causal keys attended (every causal key while there are no more).
//!
//! The weights stay in their GGUF blocks on the GPUs; decode rows go through the Q8_1 products (the silo's for Q3_K and
//! MXFP4, which the shared ones lack), prompt passes through half GEMMs of the expanded matrices.

use std::ffi::c_int;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{Arena, DevBuf, Gpu, HostBuf};
use nextsycl_gguf::{GType, Gguf, Tensor};
use nextsycl_kvquant::{KvQuant, Role};
use nextsycl_llm::{Error, GpuInfo, Result, Sampler, Tap};

use crate::ffi;

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// What a layer's mixer is
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    Gdp,
    Attn,
}

/// What a layer's feed-forward is
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ffn {
    None,
    Dense,
    Moe,
}

/// llama.cpp's relu clamp for NemoChonk (hparams.relu_clamp): relu(16 tanh(x / 16))^2
const RELU_CLAMP: f32 = 16.0;

/// The model's shape, from the file's metadata
#[derive(Clone, Debug)]
pub struct Geometry {
    pub layers: usize,
    pub mixers: Vec<Mixer>,
    pub ffns: Vec<Ffn>,
    pub n_embd: usize,
    pub vocab: usize,
    pub ctx: usize,
    /// the RMS norms' epsilon
    pub eps: f32,
    /// the indexer's LayerNorms' epsilon
    pub eps_ln: f32,
    pub heads: usize,
    pub head: usize,
    pub conv: usize,
    pub state: usize,
    /// delta-product heads (ssm.group_count)
    pub gheads: usize,
    /// a head's value width (inner / heads)
    pub gdv: usize,
    /// delta-rule updates a token (llama.cpp's householder count: 3)
    pub updates: usize,
    pub n_ff: usize,
    pub experts: usize,
    pub used: usize,
    pub latent: usize,
    pub n_ff_exp: usize,
    pub w_scale: f32,
    pub w_norm: bool,
    pub idx_heads: usize,
    pub idx_head: usize,
    pub top_k: usize,
    pub nextn: usize,
}

impl Geometry {
    pub fn read(f: &Gguf) -> std::result::Result<Geometry, String> {
        let arch = f.architecture();
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| format!("no {arch}.{k}"));
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64()).map(|v| v as f32).ok_or_else(|| format!("no {arch}.{k}"));
        // a per-layer value: an array, or one value for every layer
        let per = |k: &str, n: usize| -> std::result::Result<Vec<usize>, String> {
            let v = f.arch_meta(k).ok_or_else(|| format!("no {arch}.{k}"))?;
            match v.as_array() {
                Some(a) => Ok(a.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect()),
                None => Ok(vec![v.as_u64().unwrap_or(0) as usize; n]),
            }
        };
        let nextn = u("nextn_predict_layers").unwrap_or(0);
        let blocks = u("block_count")?;
        let layers = blocks - nextn;
        let kv = per("attention.head_count_kv", blocks)?;
        let ff = per("feed_forward_length", blocks)?;
        let ffe = per("expert_feed_forward_length", blocks)?;
        if kv.len() < layers || ff.len() < layers || ffe.len() < layers {
            return Err(format!("{arch}: per-layer head_count_kv / feed_forward_length / expert_feed_forward_length shorter than the {layers} layers"));
        }
        let mixers: Vec<Mixer> = (0..layers).map(|l| if kv[l] > 0 { Mixer::Attn } else { Mixer::Gdp }).collect();
        let ffns: Vec<Ffn> = (0..layers).map(|l| if ffe[l] > 0 { Ffn::Moe } else if ff[l] > 0 { Ffn::Dense } else { Ffn::None }).collect();
        let n_ff = ff.iter().take(layers).copied().max().unwrap_or(0);
        let n_ff_exp = ffe.iter().take(layers).copied().max().unwrap_or(0);
        if ffe.iter().take(layers).any(|v| *v != 0 && *v != n_ff_exp) || ff.iter().take(layers).any(|v| *v != 0 && *v != n_ff) {
            return Err(format!("{arch}: feed-forward widths that differ between layers"));
        }
        let bias_space = f.arch_meta("router_bias_space").and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
        if bias_space != "score" {
            return Err(format!("{arch}: router bias space {bias_space:?} (this engine adds the bias to the sigmoid scores: \"score\")"));
        }
        if u("hyper_connection.count")? != 3 {
            return Err(format!("{arch}: {} hyper-connection streams (this engine has 3)", u("hyper_connection.count")?));
        }
        if u("expert_gating_func").unwrap_or(2) != 2 {
            return Err(format!("{arch}: expert gating function {} (this engine's router is the sigmoid, 2)", u("expert_gating_func").unwrap_or(0)));
        }
        let gheads = u("ssm.group_count")?;
        let inner = u("ssm.inner_size")?;
        let g = Geometry {
            layers,
            mixers,
            ffns,
            n_embd: u("embedding_length")?,
            vocab: f.tensor("token_embd.weight").map(|t| dims(t)[0] as usize).ok_or("no token_embd.weight")?,
            ctx: u("context_length").unwrap_or(262_144),
            eps: fl("attention.layer_norm_rms_epsilon")?,
            eps_ln: fl("attention.layer_norm_epsilon")?,
            heads: u("attention.head_count")?,
            head: u("attention.key_length")?,
            conv: u("ssm.conv_kernel")?,
            state: u("ssm.state_size")?,
            gheads,
            gdv: inner.checked_div(gheads).unwrap_or(0),
            updates: f.tensor("blk.0.attn_k.weight").map(|t| dims(t)[0] as usize / (gheads.max(1) * 128)).unwrap_or(0),
            n_ff,
            experts: u("expert_count")?,
            used: u("expert_used_count")?,
            latent: u("moe_latent_size")?,
            n_ff_exp,
            w_scale: fl("expert_weights_scale").unwrap_or(1.0),
            w_norm: f.arch_meta("expert_weights_norm").and_then(|v| v.as_u64()).is_some_and(|v| v != 0),
            idx_heads: u("attention.indexer.head_count")?,
            idx_head: u("attention.indexer.key_length")?,
            top_k: u("attention.indexer.top_k")?,
            nextn,
        };
        if g.head != 256 || g.heads != 16 || kv.iter().take(layers).any(|v| *v > 1) {
            return Err(format!("attention of {} heads of {} ({:?} key heads): this engine's is 16 heads of 256 on one key head", g.heads, g.head,
                               kv.iter().take(layers).max()));
        }
        if g.state != 128 || g.gdv != 64 || g.updates == 0 || g.updates > 8 || g.conv != 4 || inner != g.gheads * 64 {
            return Err(format!("delta-product layers of state {}, value {}, {} updates, conv {}: this engine's are 128 / 64 / 1-8 / 4", g.state, g.gdv,
                               g.updates, g.conv));
        }
        if g.idx_head != 128 || g.idx_heads == 0 || g.idx_heads > 8 || g.top_k == 0 {
            return Err(format!("an indexer of {} heads of {} (top {}): this engine's has 1-8 heads of 128", g.idx_heads, g.idx_head, g.top_k));
        }
        if g.used == 0 || g.used > g.experts || g.used > 64 || g.experts > 2048 {
            return Err(format!("{} of {} experts a token", g.used, g.experts));
        }
        if !g.n_embd.is_multiple_of(256) {
            return Err(format!("a width of {}: a multiple of 256", g.n_embd));
        }
        Ok(g)
    }

    /// q | k | v: the delta-product layer's conv channels
    pub fn conv_dim(&self) -> usize {
        self.gheads * 128 + self.updates * self.gheads * (128 + self.gdv)
    }

    pub fn count_mixer(&self, m: Mixer) -> usize {
        self.mixers.iter().filter(|x| **x == m).count()
    }

    pub fn count_ffn(&self, f: Ffn) -> usize {
        self.ffns.iter().filter(|x| **x == f).count()
    }

    /// The cache a token of an attention layer keeps: key and value (half), the indexer's key (half)
    pub fn kv_token_bytes(&self) -> usize {
        (2 * self.head + self.idx_head) * 2
    }

    /// A position's rows in an attention layer's caches, in bytes: (key, value, indexer key) - half, or TurboQuant rows
    /// (`q`: NS_KV_QUANT; the indexer's keys exact unless it names their bits)
    pub fn kv_rows(&self, q: Option<KvQuant>) -> KvRows {
        match q {
            None => KvRows { k: self.head * 2, v: self.head * 2, i: self.idx_head * 2 },
            Some(q) => KvRows { k: nextsycl_kvquant::row_bytes(self.head, q.keys), v: nextsycl_kvquant::row_bytes(self.head, q.values),
                                i: q.index.map_or(self.idx_head * 2, |b| nextsycl_kvquant::row_bytes(self.idx_head, b)) },
        }
    }

    /// A delta-product layer's state: its conv inputs and its scan state (float32)
    pub fn gdp_state_bytes(&self) -> usize {
        ((self.conv - 1) * self.conv_dim() + self.gheads * 128 * self.gdv) * 4
    }
}

/// A position's bytes in an attention layer's caches: its key, its value, its indexer key
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRows {
    pub k: usize,
    pub v: usize,
    pub i: usize,
}

impl KvRows {
    /// a position's bytes in all
    pub fn all(&self) -> usize {
        self.k + self.v + self.i
    }
}

/// A matrix [rows (outputs), cols (inputs)]: its stored blocks, or float32 (small or unquantized tensors)
pub struct Mat {
    pub buf: DevBuf,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
}

/// A layer's experts in one buffer: each [rows, cols] in its blocks, `stride` bytes apart - in VRAM, or in pinned host
/// memory the GPU reads in place over PCIe (`pin` holds it; `buf` its device view)
struct Experts {
    buf: DevBuf,
    _pin: Option<HostBuf>,
    ty: GType,
    rows: usize,
    cols: usize,
    stride: usize,
}

/// A read of the streams: the weights of the three, the norm after
struct Read {
    w: DevBuf,
    norm: DevBuf,
}

/// A write to the streams: the 3 x 3 mix and the output's weight a stream
struct Write {
    mix: DevBuf,
    w: DevBuf,
}

struct Gdp {
    q: Mat,
    k: Mat,
    v: Mat,
    z: Mat,
    alpha: Mat,
    beta: Mat,
    conv_w: DevBuf,
    a: DevBuf,
    dt_b: DevBuf,
    norm: DevBuf,
    out: Mat,
}

struct Indexer {
    q_norm: DevBuf,
    q_norm_b: DevBuf,
    k_norm: DevBuf,
    k_norm_b: DevBuf,
    q_b: Mat,
    k: Mat,
    proj: Mat,
}

struct Attn {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    idx: Indexer,
}

enum Mix {
    Gdp(Box<Gdp>),
    Attn(Box<Attn>),
}

struct Moe {
    /// the read the routing takes (before the layer's mixer; the draft block routes on its own norm of its input)
    route_read: Option<Read>,
    /// float32 [experts, n_embd]
    router: Mat,
    bias: DevBuf,
    to_latent: Mat,
    from_latent: Mat,
    routed_norm: DevBuf,
    up: Experts,
    down: Experts,
    sh_up: Mat,
    sh_down: Mat,
}

enum FfnW {
    Dense { up: Mat, down: Mat },
    Moe(Box<Moe>),
}

struct Layer {
    attn_read: Read,
    attn_write: Write,
    mix: Mix,
    ffn: Option<(Read, Write, FfnW)>,
}

/// A conversation: per delta-product layer its conv inputs ([conv-1][channels]) and its state ([heads][128][64])
/// float32, per attention layer its caches (`Kv`: keys and values [max_ctx][256], the indexer's keys [max_ctx][128],
/// half)
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    layers: Vec<LState>,
    last_rows: usize,
    /// which session (the snapshots name the one they belong to)
    id: u64,
    /// the draft block's caches and inputs (MTP loaded)
    mtp: Option<MtpState>,
    /// per GPU: the stage its prompt passes copy their picked host-tier keys and values into (a session with a host tier
    /// there)
    stages: Vec<Option<Stage>>,
}

/// An attention layer's caches in a session: the keys and values (half, rows of 256) of positions below `dev` in VRAM
/// and, for a session longer than that (`NS_NC_KV`: a long context whose caches do not fit beside the weights), of the
/// positions from `dev` on in pinned host memory - the attention reads those in place (decode: ~2 K picked rows a
/// layer) or from a stage a prompt pass copies its picks into; the indexer's keys (half, rows of 128) all in VRAM (every
/// row scores every key)
struct Kv {
    k: DevBuf,
    v: DevBuf,
    ik: DevBuf,
    /// positions in VRAM (the session's length without a host tier)
    dev: usize,
    host: Option<HostKv>,
    /// a position's bytes: its key, value and indexer key (half, or TurboQuant rows)
    rows: KvRows,
}

/// The positions from `dev` on in pinned host memory: device views of the two buffers (keys, values)
struct HostKv {
    k: DevBuf,
    v: DevBuf,
    _pk: HostBuf,
    _pv: HostBuf,
}

/// A GPU's stage for a session's host tier (`NS_NC_KV_STAGE_MIB`): a prompt pass's rows' picks among the host-tier
/// positions marked (`slots`, a flag then a slot a host position), numbered in position order (`list`: the slots'
/// positions, `count`), their keys and values copied into `k` / `v` once, the picks renumbered there - the attention
/// then reads VRAM only. A row group whose picks pass `rows` is cut in halves
struct Stage {
    k: DevBuf,
    v: DevBuf,
    slots: DevBuf,
    list: DevBuf,
    count: DevBuf,
    rows: usize,
}

impl Kv {
    /// Positions [a, b) of the keys (`which` 0) or values (1) by tier: (buffer, byte offset, first position, positions)
    fn pieces(&self, which: usize, a: usize, b: usize) -> Vec<(&DevBuf, usize, usize, usize)> {
        let (vram, host) = if which == 0 { (&self.k, self.host.as_ref().map(|h| &h.k)) } else { (&self.v, self.host.as_ref().map(|h| &h.v)) };
        let row = self.row(which);
        tier_split(self.dev, a, b).into_iter().filter_map(|(far, p, n)| match (far, host) {
            (false, _) => Some((vram, p * row, p, n)),
            (true, Some(h)) => Some((h, (p - self.dev) * row, p, n)),
            (true, None) => None,
        }).collect()
    }

    /// A key's (`which` 0), a value's (1) or an indexer key's (2) bytes
    fn row(&self, which: usize) -> usize {
        [self.rows.k, self.rows.v, self.rows.i][which]
    }

    /// The first `pos` keys and values of `src` into this cache (either may have a host tier, anywhere)
    fn copy_from(&self, src: &Kv, pos: usize) -> Result<()> {
        for which in 0..2 {
            for w in tier_cuts(pos, src.dev, self.dev).windows(2) {
                let (a, b) = (w[0], w[1]);
                let (sp, dp) = (src.pieces(which, a, b), self.pieces(which, a, b));
                if let (Some(s), Some(d)) = (sp.first(), dp.first()) {
                    d.0.copy_within(d.1, s.0, s.1, (b - a) * self.row(which))?;
                }
            }
        }
        self.ik.copy_within(0, &src.ik, 0, pos * self.rows.i)
    }

    /// The first `pos` keys, values and indexer keys as three byte vectors (a checkpoint's)
    fn read(&self, pos: usize) -> Result<[Vec<u8>; 3]> {
        let mut out = [vec![0u8; pos * self.rows.k], vec![0u8; pos * self.rows.v], vec![0u8; pos * self.rows.i]];
        for (which, dst) in out.iter_mut().take(2).enumerate() {
            let row = self.row(which);
            for (buf, off, a, n) in self.pieces(which, 0, pos) {
                buf.read(off, &mut dst[a * row..(a + n) * row])?;
            }
        }
        self.ik.read(0, &mut out[2])?;
        Ok(out)
    }

    /// Keys (`which` 0) or values (1) of the first rows from a checkpoint's bytes
    fn write(&self, which: usize, b: &[u8]) -> Result<()> {
        let row = self.row(which);
        let pos = b.len() / row;
        for (buf, off, a, n) in self.pieces(which, 0, pos) {
            buf.write(off, &b[a * row..(a + n) * row])?;
        }
        Ok(())
    }
}

/// Positions [a, b) of a cache whose first `dev` positions are in VRAM, by tier: (in the host tier, first position, positions)
fn tier_split(dev: usize, a: usize, b: usize) -> Vec<(bool, usize, usize)> {
    let mut out = Vec::with_capacity(2);
    let m = b.min(dev);
    if a < m {
        out.push((false, a, m - a));
    }
    let a2 = a.max(dev);
    if a2 < b {
        out.push((true, a2, b - a2));
    }
    out
}

/// The first `pos` positions cut where either of two caches changes tier (a copy between them a piece at a time)
fn tier_cuts(pos: usize, dev_a: usize, dev_b: usize) -> Vec<usize> {
    let mut cuts = vec![0, pos, dev_a.min(pos), dev_b.min(pos)];
    cuts.sort_unstable();
    cuts.dedup();
    cuts
}

/// The positions a two-tier session keeps in VRAM on a GPU: what is free after `fixed` (the indexer's keys, the states,
/// the stage, the reserve, the spare) over `per` bytes a position (its caches' keys and values), at most `cap` and the
/// session; None when fewer than `least` fit
fn tier_cells(free: u64, fixed: u64, per: u64, cap: Option<usize>, max_ctx: usize, least: usize) -> Option<usize> {
    let mut dev = (free.saturating_sub(fixed) / per.max(1)) as usize;
    if let Some(c) = cap {
        dev = dev.min(c);
    }
    let dev = dev.min(max_ctx);
    (dev >= least).then_some(dev)
}

/// A session's draft block state: its caches (as an attention layer's), the trunk's normed output of the last position
/// fed (the next token pairs with it), and the block's own normed output (a chained draft pairs with it)
struct MtpState {
    kv: Kv,
    pending: DevBuf,
    chain: DevBuf,
}

/// The draft block (blk.<layers>, llama.cpp's build_mtp): eh_proj split into its embedding and hidden-state columns at
/// load; an attention layer and a latent-MoE layer on one stream (no hyper-connections), the shared head's norm
struct Mtp {
    enorm: DevBuf,
    hnorm: DevBuf,
    eh_e: Mat,
    eh_h: Mat,
    attn_norm: DevBuf,
    attn: Attn,
    ffn_norm: DevBuf,
    /// the norm of the block's input its MoE routes on (else the FFN's norm)
    pre_exp_norm: Option<DevBuf>,
    moe: Moe,
    head_norm: DevBuf,
}

/// Each delta-product layer's state after each row of a verify pass but the last (its conv inputs
/// [rows-1][conv-1][channels], its scan [rows-1][heads][128][64]), and whose pass they are (session, first position, rows)
struct Snaps {
    layers: Vec<(DevBuf, DevBuf)>,
    of: Option<(u64, usize, usize)>,
}

/// A delta-product layer's room for a copy chain's verify pass ("wide": more rows than the MTP snapshots, NS_NC_ECHO), in
/// the arena of its GPU (made at the pass's start, below everything the pass takes; good until the next pass): the state
/// and conv inputs before the pass, the pass's conv inputs (its q, k, v projections [rows][..]) and its gates (the decay a
/// head [rows][heads], beta [rows][updates x heads] after its sigmoid). A rollback to row k puts the state and conv inputs
/// back and runs the conv and the scan over rows 0..k again - the same kernels on the same rows: the same state, bit for bit
struct WideGdp {
    pre_s: DevBuf,
    pre_conv: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    eg: DevBuf,
    beta: DevBuf,
}

/// The wide room of the pass that made it: per delta-product layer (in layer order), and whose pass it is (session, first
/// position, rows)
struct Wide {
    layers: Vec<WideGdp>,
    of: Option<(u64, usize, usize)>,
}

/// the most rows a copy chain's verify pass has (NS_NC_ECHO_ROWS): past DEC rows ("wide") the decode products take the
/// rows DEC at a time, so each row's numbers are a one-row pass's
const WIDE_MAX: usize = 32;

/// A copy chain is asked guess by guess while the product of its guesses' chances stays at least this (the planner's cut seldom ends a
/// chain past it: each further guess adds less than this many tokens a row)
const CHAIN_REACH: f64 = 0.25;

/// Whether decoders index their conversation for copy drafts: NS_NC_ECHO (default 1; 0 off)
fn echo_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_NC_ECHO").map_or(true, |v| v != "0"))
}

/// NS_NC_MTP: a GGUF of the same model whose MTP block (blk.<layers>) drafts for a file without one (the stock MXFP4_MOE
/// file's for the aimlapi edit); unset or 0: none
fn mtp_sidecar() -> Option<std::path::PathBuf> {
    std::env::var("NS_NC_MTP").ok().filter(|v| !v.is_empty() && v != "0").map(std::path::PathBuf::from)
}

/// NS_NC_DRAFTS: tokens drafted a step with the MTP block (default 2: code prompt, n = 3, tg 72.5 against 71.3 at 3, 66.5 at
/// 4, 50.3 without; at most 7 - a verify pass is at most 8 rows)
fn draft_count() -> usize {
    std::env::var("NS_NC_DRAFTS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).min(DEC - 1)
}

enum LState {
    Gdp { conv: DevBuf, s: DevBuf },
    Attn(Kv),
}

/// NS_NC_KV: where a session's attention keys and values live - `dev` (VRAM: a session that does not fit is refused),
/// `host` (the positions past what fits in VRAM in pinned host memory, always tiered), `auto` (default: VRAM when the
/// session fits beside the weights and the spare, else the two tiers)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvMode {
    Dev,
    Host,
    Auto,
}

fn kv_mode() -> KvMode {
    match std::env::var("NS_NC_KV").as_deref() {
        Ok("dev") => KvMode::Dev,
        Ok("host") => KvMode::Host,
        _ => KvMode::Auto,
    }
}

/// NS_NC_KV_STAGE_MIB: a GPU's stage for a session's host tier, in MiB of exact (half) key + value rows (default 256 MiB =
/// 262,144 rows; with TurboQuant caches the same rows take fewer bytes); at least a row's picks (top_k rows)
fn stage_rows() -> usize {
    (std::env::var("NS_NC_KV_STAGE_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256) << 20) / 1024
}

/// NS_NC_KV_RESERVE_GIB: VRAM a tiered session leaves free beside the spare for the server's other sessions. Default:
/// what they take on that GPU when the load was told the sessions' tokens in all (`others`: those tokens less this
/// session's; their caches on its `na` attention layers and one session's delta-product states `gdp`, 64 MiB over),
/// else 0.5 GiB (a 32K session is 0.31 GiB over the two cards)
fn kv_reserve(others: Option<usize>, per_token: usize, gdp: u64) -> u64 {
    match std::env::var("NS_NC_KV_RESERVE_GIB").ok().and_then(|v| v.parse::<f64>().ok()) {
        Some(v) => (v.max(0.0) * (1u64 << 30) as f64) as u64,
        None => others.map_or(1u64 << 29, |o| ((o * per_token) as u64 + gdp + (64 << 20)).min(1u64 << 29)),
    }
}

/// NS_NC_KV_DEV_CELLS: at most this many positions of a tiered session in VRAM (a check of the host tier on a short prompt)
fn kv_dev_cells() -> Option<usize> {
    std::env::var("NS_NC_KV_DEV_CELLS").ok().and_then(|v| v.parse().ok())
}

/// The caches' TurboQuant bits when NS_KV_QUANT is unset or `default` (a value nextsycl_kvquant::parse takes; None: exact
/// half caches). Set only from the quality gate's numbers (docs/kv-quant.md "The gate", docs/ports/nemochonk.md "KV
/// quantization")
const DEFAULT_KV_QUANT: Option<&str> = None;

/// The VRAM a GPU keeps free (the box's rule: 1.5 GiB a card)
const SPARE: u64 = 1536 << 20;

/// A conversation's state in host memory
pub struct Checkpoint {
    pub pos: usize,
    bufs: Vec<Vec<u8>>,
    pub bytes: usize,
}

impl Checkpoint {
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        let u = |w: &mut dyn std::io::Write, x: usize| w.write_all(&(x as u64).to_le_bytes());
        w.write_all(b"NSNCK")?;
        u(w, self.pos)?;
        u(w, self.bufs.len())?;
        for b in &self.bufs {
            u(w, b.len())?;
            w.write_all(b)?;
        }
        Ok(())
    }

    pub fn read_from(r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        let mut magic = [0u8; 5];
        r.read_exact(&mut magic)?;
        if &magic != b"NSNCK" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a nemochonk checkpoint"));
        }
        let pos = u(r)?;
        let n = u(r)?;
        let mut bufs = Vec::with_capacity(n);
        let mut bytes = 0;
        for _ in 0..n {
            let len = u(r)?;
            let mut v = vec![0u8; len];
            r.read_exact(&mut v)?;
            bytes += len;
            bufs.push(v);
        }
        Ok(Checkpoint { pos, bufs, bytes })
    }
}

/// Generation from a fed prompt: the logits to draw the next token from, or the committed token not fed yet
pub struct Decoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    /// draft with the MTP block
    mtp: bool,
    /// the drafts for the positions after `next`
    drafts: Vec<u32>,
    pub drafted: u64,
    pub accepted: u64,
    /// copy drafts (NS_NC_ECHO): the conversation indexed (its prompt and committed tokens, the pending one last; None: off,
    /// or no context given), the copy chain planned for the next step and whether that plan is made, the echo's chain
    /// it was cut from (the record), the planner's measurements
    echo: Option<crate::echo::Echo>,
    copy: Option<Vec<u32>>,
    planned: bool,
    chain: Vec<crate::echo::Vote>,
    plan: crate::copy::Plan,
    /// the tokens the planner expects the planned copy step to commit (its yield's measure)
    copy_exp: f64,
}

impl Decoder {
    pub fn new(logits: Vec<f32>, mtp: bool) -> Decoder {
        Decoder { logits: Some(logits), next: None, mtp, drafts: Vec::new(), drafted: 0, accepted: 0, echo: None, copy: None, planned: false, chain: Vec::new(),
                  plan: crate::copy::Plan::default(), copy_exp: 0.0 }
    }
    pub fn after(next: u32, mtp: bool) -> Decoder {
        Decoder { logits: None, next: Some(next), ..Decoder::new(Vec::new(), mtp) }
    }
    pub fn pending(&mut self) -> Option<u32> {
        self.drafts.clear();
        self.copy = None;
        self.planned = false;
        self.next.take()
    }
    /// The conversation so far (its prompt and what is committed; a pending token is its last): copy drafts (NS_NC_ECHO)
    pub fn set_context(&mut self, tokens: &[u32]) {
        if echo_on() {
            self.echo = Some(crate::echo::Echo::new(tokens));
        }
    }
}

/// Decode rows quantized: their Q8_1 blocks (the shared mmvq's) and, with the silo, the split layout (its products')
struct Q8 {
    std: DevBuf,
    split: Option<DevBuf>,
}

/// One GPU's share: its layers [lb, le) and a pass's work memory
struct Dev {
    gpu: Arc<Gpu>,
    arena: Arena,
    /// the MoE combine's fixed tables: row r's entries start at r * used ([chunk + 1]); entry j is row j of the experts'
    /// outputs ([chunk * used]); entry j's row j / used ([DEC * used]: decode's expert products)
    tp: DevBuf,
    seq: DevBuf,
    cols: DevBuf,
    /// a prompt pass's matrix expanded to half (the largest dense one; an expert's fit too)
    w16: DevBuf,
    /// VRAM slots a prompt pass brings host-kept experts into, a group at a time (up slots, then down slots); none when
    /// this GPU's experts are all in VRAM
    slots: Option<DevBuf>,
    /// TurboQuant caches (NS_KV_QUANT): the keys', values' and indexer keys' tables (nextsycl_kvquant::table, float32)
    tq: Option<[DevBuf; 3]>,
    lb: usize,
    le: usize,
}

thread_local! {
    /// the GPU (an index into devs) this thread's kernels go to
    static CUR: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The rows the decode products take (the Q8_1 kernels' widest); a pass of more rows is a prompt pass (half products)
const DEC: usize = 8;
/// A prompt pass's rows through the draft block at a time (B70, IQ2_XXS, 32K prompt: 512 rows pp 1,234, 1,024 1,272,
/// 2,048 1,286; without the block 1,361)
const MTP_ROWS: usize = 2048;

/// NS_NC_CHUNK: a prompt pass's rows (default: chosen at load)
fn chunk_setting() -> Option<usize> {
    std::env::var("NS_NC_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|v| *v >= DEC)
}

/// MemAvailable in bytes (a box without /proc/meminfo: none)
fn mem_available() -> u64 {
    std::fs::read_to_string("/proc/meminfo").ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
        .map_or(0, |kb| kb << 10)
}

/// Experts a group of the prompt pass's VRAM slots holds (host-kept experts: each group's in-use experts copied in, then
/// multiplied)
const SLOT_EXPERTS: usize = 64;

/// The indexer's scores a prompt pass holds at once (rows x keys float32): 64 MiB
const SCORE_BYTES: usize = 64 << 20;

pub struct NemoChonk<'g> {
    pub g: Geometry,
    file: &'g Gguf,
    /// the sessions' tokens in all the load was told (0: not told), what a long session leaves room for beside it
    kv_total: usize,
    /// the caches' TurboQuant bits (NS_KV_QUANT; None: exact half caches) and a position's bytes in them
    pub kvq: Option<KvQuant>,
    pub kv_rows: KvRows,
    devs: Vec<Dev>,
    layer_dev: Vec<usize>,
    staging: Mutex<Vec<u8>>,
    k: &'static ffi::Api,
    silo: Option<&'static ffi::Silo>,
    layers: Vec<Layer>,
    head_read: Read,
    output: Mat,
    embd: Tensor,
    work: Mutex<()>,
    /// a prompt pass's rows
    chunk: usize,
    /// the draft block (loaded with drafts on), on the last GPU
    mtp: Option<Mtp>,
    /// drafts a step
    drafts: usize,
    /// the verify passes' delta-product snapshots (under `work`)
    snaps: Mutex<Snaps>,
    /// a copy chain's verify pass's room (under `work`)
    wide: Mutex<Wide>,
    /// the rows a pass takes through the decode products: DEC, or a copy chain's verify pass's while it runs (the products
    /// then take the rows DEC at a time)
    few: AtomicUsize,
    /// copy drafts (NS_NC_ECHO): the most rows a copy chain's verify pass has (0 off), the timing aid's fixed rows
    /// (NS_NC_ECHO_FIX), the steps / drafts / accepted so far, a line a step (NS_NC_STEPLOG=FILE)
    echo_rows: usize,
    echo_fix: Option<usize>,
    echo_count: Mutex<(u64, u64, u64)>,
    steplog: Option<Mutex<std::fs::File>>,
    /// the trunk's normed outputs of the last pass's rows (up to DEC, or a copy pass's rows: a rollback's pending state)
    vh: DevBuf,
    next_id: std::sync::atomic::AtomicU64,
    /// the prompt pass's experts on XMX in the silo (NS_NC_MOE_XMX=0: expanded one at a time, then the GEMM)
    moe_xmx: bool,
    /// NS_NC_PROFILE=1: each kernel waited for and timed by name (seconds, calls)
    prof: Option<Mutex<std::collections::BTreeMap<String, (f64, u64)>>>,
    /// NS_NC_PROFILE=gpu (with NS_PROFILE=gpu): each op's device time from timestamps, nothing waited for
    gprof: Option<GProf>,
    load_s: f64,
    load_bytes: u64,
    /// the vision tower (the mmproj file NS_NC_VISION names), when there is one; it runs on the first GPU
    pub vision: Option<crate::vision::Vision>,
}

/// NS_NC_PROFILE=gpu: a device timestamp after each op (no waits), per GPU the tickets not yet read; read after each
/// pass: an op's time is from the stamp before it to its own (its kernels and the gaps before them), a pass's first op's
/// from the last pass's end (the host's time between passes: "(between passes)")
struct GProf {
    pending: Mutex<Vec<Vec<(String, i64)>>>,
    last: Mutex<Vec<Option<i64>>>,
    table: Mutex<std::collections::BTreeMap<String, (f64, u64)>>,
}

/// A pass's work memory for `t` rows: what lives through the pass (the streams, the head's rows; with the draft block
/// its rows too) plus the most one layer takes (a layer's buffers go when it ends), a fifth more to spare
fn arena_bytes(g: &Geometry, t: usize, mtp: bool) -> usize {
    let f = 4usize;
    let n_e = t * g.used;
    // (the draft block's rows: every row's normed output kept; its own buffers, handed back step by step, fit in what a
    // trunk layer takes)
    let keep = t * g.n_embd * f * if mtp { 6 } else { 5 } + DEC * g.vocab * f;
    let half = t * g.n_ff.max(g.n_embd).max(g.n_ff_exp) * 2;
    let reads = 2 * t * g.n_embd * f;
    let gdp = t * (2 * g.conv_dim() + 4 * g.gheads * g.gdv + g.gheads * (2 + 2 * g.updates) + g.n_embd) * f + half;
    let keys = (g.top_k.max(t)).div_ceil(512);
    let attn = t * (2 * g.heads * g.head + 2 * g.head + g.n_embd * 2 + g.idx_heads * (g.idx_head + 1) + g.idx_head + g.top_k) * f
        + t * keys.max(1) * g.heads * (g.head + 2) * f + SCORE_BYTES + half;
    let dense = t * (g.n_ff + g.n_embd) * f + half;
    let moe = n_e * (g.latent * 2 + g.n_ff_exp * f + g.n_ff_exp * 2 + g.latent * f + 16)
        + t * (g.experts + 3 * g.latent + g.n_ff_exp + 2 * g.n_embd) * f + t * g.latent * 2 + half;
    (keep + reads + gdp.max(attn).max(dense.max(moe))) * 6 / 5 + (64 << 20)
}

/// The half buffer a prompt pass's products expand a matrix into: the largest dense matrix (an expert's fit too)
fn w16_bytes(g: &Geometry) -> usize {
    let dense = [g.n_ff * g.n_embd, g.updates * g.gheads * 128 * g.n_embd, g.heads * g.head * g.n_embd, g.n_ff_exp * g.n_embd].into_iter().max().unwrap_or(0);
    dense.max(g.n_ff_exp * g.latent) * 2
}

/// The vision tower NS_NC_VISION names (None: none set), on `gpu` in its prompt arena of `arena` bytes; its matrices
/// pinned in host memory (NS_NC_VISION_PIN, default on) when that leaves 8 GiB of MemAvailable, else read from the file
/// for each picture. A file that is not this model's tower fails the load (the card asked for pictures)
fn open_vision(f: &Gguf, g: &Geometry, gpu: &Arc<Gpu>, arena: usize, log: &mut dyn FnMut(String)) -> Result<Option<crate::vision::Vision>> {
    let Some(path) = crate::vision::sidecar() else { return Ok(None) };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut v = crate::vision::Vision::open(&path, f, g.n_embd, arena)?;
    let need = v.pin_bytes() as u64;
    let pinned = if !crate::vision::pin_setting() {
        " (its matrices read from the file for each picture: NS_NC_VISION_PIN=0)".to_string()
    } else if need + (8u64 << 30) > mem_available() {
        format!(" (its matrices read from the file for each picture: pinning {:.2} GiB would leave less than 8 GiB of MemAvailable)", gib(need))
    } else {
        let t = Instant::now();
        let b = v.pin(gpu)?;
        format!(", its matrices pinned in host memory ({:.2} GiB in {:.1} s)", gib(b as u64), t.elapsed().as_secs_f64())
    };
    log(format!("vision tower: {} ({} blocks of {}; pictures up to {} pixels a side, {} units, in the prompt arena of {}){pinned}", path.display(), v.cfg.layers, v.cfg.dim,
                v.max_side, v.max_side.div_ceil(v.cfg.unit()).pow(2), gpu.name));
    Ok(Some(v))
}

impl<'g> NemoChonk<'g> {
    /// Loads the model over `gpus` in order, the layers split by each GPU's speed and room (NS_SPLIT: the first layer of
    /// each GPU after the first); the head on the last. `kv`: the context the sessions reserve
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], draft: bool, kv: (usize, usize), log: &mut dyn FnMut(String)) -> Result<NemoChonk<'g>> {
        let t0 = Instant::now();
        if gpus.is_empty() {
            return Err(e("no GPU"));
        }
        let g = Geometry::read(f).map_err(e)?;
        let k = ffi::api()?;
        let silo = ffi::silo()?;
        log(match silo {
            Some(s) => format!("nemochonk: silo {}", s.path.display()),
            None => "nemochonk: no silo - the shared kernels alone (Q3_K and MXFP4 need the silo)".into(),
        });
        // the caches: TurboQuant rows (NS_KV_QUANT, the silo's kernels; crates/kvquant) or exact halves
        let kvq = nextsycl_kvquant::from_env(DEFAULT_KV_QUANT).map_err(e)?;
        if let Some(q) = kvq {
            if silo.is_none() {
                return Err(e(format!("NS_KV_QUANT={q}: TurboQuant caches need the silo (NS_KV_QUANT=off: exact caches)")));
            }
            if !nextsycl_kvquant::pair_supported(&q) {
                return Err(e(format!("NS_KV_QUANT={q}: the silo's attention takes keys and values the same or at most 2 bits apart")));
            }
            if g.head != 256 || g.idx_head != 128 || (q.index.is_some() && g.idx_heads != 4) {
                return Err(e(format!("NS_KV_QUANT={q}: the silo's kernels take keys of 256, indexer keys of 128 and 4 indexer heads (this file: {} / {} / {})",
                                     g.head, g.idx_head, g.idx_heads)));
            }
        }
        let rows = g.kv_rows(kvq);
        if let (Some(q), Some(s)) = (kvq, silo) {
            // the silo's layout is the crate's (SAFETY: arithmetic only)
            let ours = unsafe { [(s.tq_row_bytes)(g.head as i64, q.keys as c_int), (s.tq_row_bytes)(g.head as i64, q.values as c_int)] };
            if ours != [rows.k as i64, rows.v as i64] {
                return Err(e(format!("NS_KV_QUANT={q}: the silo's rows ({ours:?} bytes) are not nextsycl-kvquant's ({} / {}): rebuild the silo", rows.k, rows.v)));
            }
        }
        // the draft block: its weights and caches (the last GPU), the delta-product snapshots of its verify passes. A file
        // without one may borrow another file's of the same model (NS_NC_MTP: the stock MXFP4_MOE file's blk.40 for the
        // aimlapi edit - the drafts are only proposals, every committed token is the trunk's)
        let side = match mtp_sidecar() {
            Some(p) if draft && g.nextn == 0 => {
                let sf = Gguf::open(&p).map_err(|x| e(format!("NS_NC_MTP {}: {}", p.display(), x.0)))?;
                let sg = Geometry::read(&sf).map_err(|x| e(format!("NS_NC_MTP {}: {x}", p.display())))?;
                if sg.nextn == 0 || sg.layers != g.layers || sg.n_embd != g.n_embd || sg.experts != g.experts || sg.used != g.used || sg.latent != g.latent
                    || sg.n_ff_exp != g.n_ff_exp || sg.idx_heads != g.idx_heads || sg.top_k != g.top_k {
                    return Err(e(format!("NS_NC_MTP {}: not an MTP block of this model ({} MTP blocks, {} layers of {})", p.display(), sg.nextn, sg.layers,
                                         sg.n_embd)));
                }
                log(format!("nemochonk: the MTP block from {} (this file has none)", p.display()));
                Some(sf)
            }
            _ => None,
        };
        let src: &Gguf = side.as_ref().unwrap_or(f);
        let drafts = if draft && (g.nextn > 0 || side.is_some()) && silo.is_some() { draft_count() } else { 0 };
        let mtp_w: u64 = if drafts > 0 {
            let p = format!("blk.{}.", g.layers);
            src.tensors.iter().filter(|t| t.name.starts_with(&p)).map(|t| t.bytes).sum()
        } else {
            0
        };
        // every quantized matrix must have a decode product and an expansion to half
        let mtp_prefix = format!("blk.{}.", g.layers);
        let mtp_tensors = side.as_ref().map(|sf| sf.tensors.iter().filter(|t| t.name.starts_with(&mtp_prefix)).collect::<Vec<_>>()).unwrap_or_default();
        for t in f.tensors.iter().chain(mtp_tensors) {
            if matches!(t.ty, GType::F32 | GType::F16 | GType::BF16) || t.name == "token_embd.weight" {
                continue;
            }
            let cols = *t.shape.last().unwrap_or(&0) as i64;
            let code = t.ty.code() as c_int;
            // SAFETY: arithmetic only.
            let ok = unsafe {
                let product = if t.name.contains("_exps.") {
                    // the routed experts' decode products: the silo's (a launch a projection), else the shared one an entry a launch
                    silo.is_some_and(|s| (s.mmvq_ids_supported)(code, cols) != 0) || (k.mmvq_supported)(code) != 0
                } else {
                    silo.is_some_and(|s| (s.mmvq_supported)(code, cols) != 0) || (k.mmvq_supported)(code) != 0
                };
                let half = silo.is_some_and(|s| (s.dequant_f16_supported)(code) != 0) || (k.mmvq_supported)(code) != 0;
                product && half
            };
            if !ok {
                return Err(e(format!("{}: {} at {cols} inputs has no product here{}", t.name, t.ty.name(), if silo.is_none() { " (without the silo)" } else { "" })));
            }
        }
        let embd = f.tensor("token_embd.weight").ok_or_else(|| e("no token_embd.weight"))?.clone();
        let layer_w: Vec<u64> = (0..g.layers).map(|l| {
            let p = format!("blk.{l}.");
            f.tensors.iter().filter(|t| t.name.starts_with(&p)).map(|t| t.bytes).sum()
        }).collect();
        let head_w: u64 = ["output.weight", "output_norm.weight", "hc_head_read.weight"].iter().filter_map(|n| f.tensor(n)).map(|t| t.bytes).sum();
        let mut free = Vec::with_capacity(gpus.len());
        for gpu in gpus {
            let (total, fr) = gpu.memory()?;
            free.push(fr.unwrap_or(total));
        }
        let margin: u64 = 1536 << 20;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let ctx = if kv.0 > 0 { kv.0 } else { 32768 };
        let sessions = kv.1.max(1) as u64;
        // a layer's cost where it lands: its weights, its sessions' caches (attention) or states (delta product). With
        // the caches in two tiers (`tier`: NS_NC_KV host, or auto when they do not fit) an attention layer costs its
        // indexer's keys and a first VRAM tier (TIER_MIN positions); what is left after the plan's spare goes to the tier
        // when the sessions are made
        // (the session's reserve for the server's other sessions is not charged here: a smaller VRAM tier, not a smaller
        // prompt chunk - at 700K the plan with it fell to chunks of 1,024, pp 1,431 against 1,703 at 32K)
        const TIER_MIN: usize = 8192;
        let attn_cost = |tier: bool| -> u64 {
            if tier {
                sessions * (ctx * rows.i) as u64 + (TIER_MIN * (rows.k + rows.v)) as u64
            } else {
                sessions * (ctx * rows.all()) as u64
            }
        };
        let costs: [Vec<u64>; 2] = [false, true].map(|tier| (0..g.layers).map(|l| layer_w[l] + match g.mixers[l] {
            Mixer::Attn => attn_cost(tier),
            Mixer::Gdp => (sessions + drafts as u64) * g.gdp_state_bytes() as u64,
        }).collect());
        let mtp_costs = [false, true].map(|tier| if drafts > 0 { mtp_w + attn_cost(tier) } else { 0 });
        // the stage a tiered session takes a GPU (its rows, the host positions' slots)
        let tier_extra = (stage_rows() * (rows.k + rows.v) + ctx * 4) as u64;
        let kvm = kv_mode();
        let n = gpus.len();
        // each GPU's speed: its compute units x clock (NS_NC_SPEED: one number a GPU, in order)
        let speed: Vec<f64> = match std::env::var("NS_NC_SPEED").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect::<Vec<f64>>()) {
            Some(v) if v.len() == gpus.len() => v,
            _ => gpus.iter().map(|g| nextsycl_core::gpu_units(g.index).map_or(1.0, |(u, mhz)| (u as f64 * mhz as f64).max(1.0))).collect(),
        };
        let split_env: Option<Vec<usize>> = std::env::var("NS_SPLIT").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect());
        // the layers over the GPUs for a prompt chunk of `chunk` rows: each GPU's room after its spare, work memory and
        // half buffer (the last's after the head too), the layers cut by speed as far as each GPU's room goes
        // a MoE layer's routed experts (what a GPU without the room keeps in pinned host memory)
        let exp_w: Vec<u64> = (0..g.layers).map(|l| ["ffn_up_exps", "ffn_down_exps"].iter()
            .filter_map(|s| f.tensor(&format!("blk.{l}.{s}.weight"))).map(|t| t.bytes).sum()).collect();
        // an expert's up and down (the widest layer's): a staging slot's bytes
        let slot_w: u64 = exp_w.iter().max().copied().unwrap_or(0) / g.experts.max(1) as u64;
        // `host`: the MoE layers whose experts stay in pinned host memory
        let plan = |chunk: usize, host: &[bool], tier: bool| -> std::result::Result<Vec<(usize, usize)>, String> {
            let cost: Vec<u64> = (0..g.layers).map(|l| costs[usize::from(tier)][l] - if host[l] { exp_w[l] } else { 0 }).collect();
            let slots = if host.iter().any(|h| *h) { SLOT_EXPERTS as u64 * slot_w } else { 0 };
            let over = |i: usize| margin + (256 << 20) + arena_bytes(&g, chunk, drafts > 0) as u64 + w16_bytes(&g) as u64 + slots
                + if tier { tier_extra } else { 0 } + if i + 1 == n { head_w + mtp_costs[usize::from(tier)] } else { 0 };
            let room: Vec<i64> = (0..n).map(|i| free[i] as i64 - over(i) as i64).collect();
            let mut bounds = Vec::with_capacity(n);
            if let Some(sp) = &split_env {
                let mut lb = 0;
                for i in 0..n {
                    let le = if i + 1 == n { g.layers } else { *sp.get(i).ok_or("NS_SPLIT: a first layer for each GPU after the first")? };
                    bounds.push((lb, le.min(g.layers)));
                    lb = le.min(g.layers);
                }
            } else {
                let total: u64 = cost.iter().sum();
                let have: i64 = room.iter().sum();
                if total as i64 > have {
                    return Err(format!("its layers need {:.1} GiB at a {ctx}-token context; the GPUs have {:.1} GiB for them", gib(total), gib(have.max(0) as u64)));
                }
                // each GPU a share of the work by its speed, the last GPU first, as far as its room goes (nemotronh's plan)
                let mut rev = Vec::with_capacity(n);
                let mut le = g.layers;
                let mut s_rem: f64 = speed.iter().sum();
                for i in (0..n).rev() {
                    if i == 0 {
                        rev.push((0, le));
                        break;
                    }
                    let w_rem: u64 = layer_w[..le].iter().sum();
                    let target = w_rem as f64 * speed[i] / s_rem;
                    let before: i64 = room[..i].iter().sum();
                    let (mut lb, mut took, mut used) = (le, 0u64, 0i64);
                    while lb > 0 {
                        let c = cost[lb - 1] as i64;
                        let rest: u64 = cost[..lb].iter().sum();
                        let must = rest as i64 > before;
                        if used + c > room[i] || (!must && took as f64 + layer_w[lb - 1] as f64 / 2.0 > target) {
                            break;
                        }
                        used += c;
                        took += layer_w[lb - 1];
                        lb -= 1;
                    }
                    rev.push((lb, le));
                    le = lb;
                    s_rem -= speed[i];
                }
                rev.reverse();
                bounds = rev;
                // a GPU past its room (the cut by speed gave it too much) hands its last layers to the next while that
                // one has the room for them
                for i in 0..n.saturating_sub(1) {
                    loop {
                        let ((lb, le), (nlb, nle)) = (bounds[i], bounds[i + 1]);
                        let need: u64 = cost[lb..le].iter().sum();
                        if need as i64 <= room[i] || le <= lb + 1 || nlb != le {
                            break;
                        }
                        let next: u64 = cost[le - 1..nle].iter().sum();
                        if next as i64 > room[i + 1] {
                            break;
                        }
                        bounds[i] = (lb, le - 1);
                        bounds[i + 1] = (le - 1, nle);
                    }
                }
            }
            for (i, &(lb, le)) in bounds.iter().enumerate() {
                let need: u64 = cost[lb..le].iter().sum();
                if need as i64 > room[i] {
                    return Err(format!("layers {lb}-{} need {:.1} GiB on {}; {:.1} GiB are left for them", le.max(lb + 1) - 1, gib(need), gpus[i].name,
                                       gib(room[i].max(0) as u64)));
                }
            }
            Ok(bounds)
        };
        // the prompt chunk: NS_NC_CHUNK, else the largest of 2,048 / 1,024 / 512 rows that fits
        let tries: Vec<usize> = chunk_setting().map_or_else(|| vec![2048, 1024, 512], |c| vec![c]);
        // the largest chunk first, at each the caches in VRAM (unless NS_NC_KV=host), else in two tiers (unless
        // NS_NC_KV=dev): a smaller chunk costs every prompt, the host tier only the positions past the VRAM tier (with
        // the draft block at 256K: chunks of 2,048 two-tier, not 512 in VRAM)
        let first_fit = |host: &[bool]| -> std::result::Result<(usize, Vec<(usize, usize)>), String> {
            let mut last = String::new();
            for &c in &tries {
                for tier in [false, true] {
                    if (tier && kvm == KvMode::Dev) || (!tier && kvm == KvMode::Host) {
                        continue;
                    }
                    match plan(c, host, tier) {
                        Ok(b) => return Ok((c, b)),
                        Err(x) => last = x,
                    }
                }
            }
            Err(last)
        };
        // one GPU without the room: MoE layers' experts into pinned host memory (read in place over PCIe), from the last
        // layer back, as few as fit the smallest chunk (NS_NC_HOST: how many) - the host's room checked first: what is
        // pinned plus 8 GiB must stay under MemAvailable
        let moe_layers: Vec<usize> = (0..g.layers).filter(|l| g.ffns[*l] == Ffn::Moe).collect();
        let mut host = vec![false; g.layers];
        let forced: Option<usize> = std::env::var("NS_NC_HOST").ok().and_then(|v| v.parse().ok());
        let mut found = if forced.is_some() { Err(String::new()) } else { first_fit(&host) };
        if (found.is_err() || forced.is_some()) && n == 1 && silo.is_some() {
            let smallest = *tries.last().unwrap_or(&512);
            let mut kk = forced.unwrap_or(0);
            loop {
                host.iter_mut().for_each(|h| *h = false);
                for l in moe_layers.iter().rev().take(kk) {
                    host[*l] = true;
                }
                if forced.is_some() || plan(smallest, &host, false).is_ok() || (kvm != KvMode::Dev && plan(smallest, &host, true).is_ok()) || kk >= moe_layers.len() {
                    break;
                }
                kk += 1;
            }
            let pinned: u64 = (0..g.layers).filter(|l| host[*l]).map(|l| exp_w[l]).sum();
            let avail = mem_available();
            if pinned + (8u64 << 30) > avail {
                return Err(e(format!("{} layers' experts ({:.1} GiB) would go to pinned host memory; MemAvailable is {:.1} GiB and 8 GiB must stay free",
                                     host.iter().filter(|h| **h).count(), gib(pinned), gib(avail))));
            }
            found = first_fit(&host);
            if found.is_ok() {
                log(format!("nemochonk: {} MoE layers' experts in pinned host memory ({:.1} GiB, MemAvailable {:.1} GiB), read in place over PCIe",
                            host.iter().filter(|h| **h).count(), gib(pinned), gib(avail)));
            }
        }
        let (chunk, bounds) = found.map_err(|x| e(format!("{} over {} GPUs: {x}", f.architecture(), n)))?;
        let (gpus, bounds): (Vec<Arc<Gpu>>, Vec<(usize, usize)>) = gpus.iter().cloned().zip(bounds).filter(|(_, b)| b.1 > b.0).unzip();
        let mut layer_dev = vec![0usize; g.layers];
        for (i, &(lb, le)) in bounds.iter().enumerate() {
            for d in &mut layer_dev[lb..le] {
                *d = i;
            }
        }
        let lastg = gpus[gpus.len() - 1].clone();
        let loaded = std::cell::Cell::new(0u64);
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let gpu = &gpus[layer_dev[l]];
            let w = |s: &str| format!("blk.{l}.{s}.weight");
            let read = |name: &str| -> Result<Mat> { vec_mat(f, gpu, k, name, &loaded) };
            let rd = |wn: &str, nn: &str| -> Result<Read> { Ok(Read { w: read(&w(wn))?.buf, norm: read(&w(nn))?.buf }) };
            let wr = |mn: &str, wn: &str| -> Result<Write> { Ok(Write { mix: read(&w(mn))?.buf, w: read(&w(wn))?.buf }) };
            let mix = match g.mixers[l] {
                Mixer::Gdp => {
                    let m = Gdp {
                        q: read(&w("attn_q"))?,
                        k: read(&w("attn_k"))?,
                        v: read(&w("attn_v"))?,
                        z: read(&w("attn_gate"))?,
                        alpha: read(&w("ssm_alpha"))?,
                        beta: read(&w("ssm_beta"))?,
                        conv_w: read(&w("ssm_conv1d"))?.buf,
                        a: read(&w("ssm_a"))?.buf,
                        dt_b: read(&format!("blk.{l}.ssm_dt.bias"))?.buf,
                        norm: read(&w("ssm_norm"))?.buf,
                        out: read(&w("attn_output"))?,
                    };
                    let (dq, dk, dv) = (g.gheads * 128, g.updates * g.gheads * 128, g.updates * g.gheads * g.gdv);
                    if m.q.rows != dq || m.k.rows != dk || m.v.rows != dv || m.beta.rows != g.updates * g.gheads || m.alpha.rows != g.gheads
                        || m.out.cols != g.gheads * g.gdv {
                        return Err(e(format!("layer {l}: delta-product projections of {} / {} / {} rows, beta {}, alpha {} (want {dq} / {dk} / {dv}, {}, {})",
                                             m.q.rows, m.k.rows, m.v.rows, m.beta.rows, m.alpha.rows, g.updates * g.gheads, g.gheads)));
                    }
                    Mix::Gdp(Box::new(m))
                }
                Mixer::Attn => {
                    let a = load_attn(f, gpu, k, &g, l, &loaded)?;
                    Mix::Attn(Box::new(a))
                }
            };
            let ffn = match g.ffns[l] {
                Ffn::None => None,
                Ffn::Dense => Some((rd("hc_ffn_read", "ffn_norm")?, wr("hc_ffn_mix", "hc_ffn_write")?, FfnW::Dense { up: read(&w("ffn_up"))?, down: read(&w("ffn_down"))? })),
                Ffn::Moe => {
                    let m = load_moe(f, gpu, k, &g, l, Some(rd("hc_moe_read", "ffn_pre_exp_norm")?), host[l], &loaded)?;
                    Some((rd("hc_ffn_read", "ffn_norm")?, wr("hc_ffn_mix", "hc_ffn_write")?, FfnW::Moe(Box::new(m))))
                }
            };
            layers.push(Layer { attn_read: rd("hc_attn_read", "attn_norm")?, attn_write: wr("hc_attn_mix", "hc_attn_write")?, mix, ffn });
            if l % 10 == 9 {
                log(format!("nemochonk: layer {} of {} ({:.1} GiB, {:.0} s)", l + 1, g.layers, gib(loaded.get()), t0.elapsed().as_secs_f64()));
            }
        }
        let head_read = Read { w: vec_mat(f, &lastg, k, "hc_head_read.weight", &loaded)?.buf, norm: vec_mat(f, &lastg, k, "output_norm.weight", &loaded)?.buf };
        let output = vec_mat(f, &lastg, k, if f.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" }, &loaded)?;
        let mtp = if drafts > 0 {
            let l = g.layers;
            let w = |s: &str| format!("blk.{l}.{s}.weight");
            let read = |name: &str| -> Result<Mat> { vec_mat(src, &lastg, k, name, &loaded) };
            // eh_proj [n_embd, 2 n_embd]: each row's first half of blocks multiplies the embedding, the second the hidden
            // state (llama.cpp's concat(e, h))
            let t = src.tensor(&w("nextn.eh_proj")).ok_or_else(|| e("no nextn.eh_proj"))?;
            let d = dims(t);
            let (rows, cols) = (d[0] as usize, d[1..].iter().product::<u64>() as usize);
            if cols != 2 * g.n_embd || matches!(t.ty, GType::F32 | GType::F16 | GType::BF16) {
                return Err(e("nextn.eh_proj: a quantized [n_embd, 2 n_embd] matrix"));
            }
            let raw = src.read(t).map_err(|x| e(x.0))?;
            loaded.set(loaded.get() + raw.len() as u64);
            let (rb, hb) = (t.ty.bytes(cols as u64).unwrap_or(0) as usize, t.ty.bytes(g.n_embd as u64).unwrap_or(0) as usize);
            let (mut ea, mut ha) = (Vec::with_capacity(rows * hb), Vec::with_capacity(rows * hb));
            for r in 0..rows {
                ea.extend_from_slice(&raw[r * rb..r * rb + hb]);
                ha.extend_from_slice(&raw[r * rb + hb..(r + 1) * rb]);
            }
            let (be, bh) = (DevBuf::new(&lastg, ea.len())?, DevBuf::new(&lastg, ha.len())?);
            be.write(0, &ea)?;
            bh.write(0, &ha)?;
            Some(Mtp {
                enorm: read(&w("nextn.enorm"))?.buf,
                hnorm: read(&w("nextn.hnorm"))?.buf,
                eh_e: Mat { buf: be, ty: t.ty, rows, cols: g.n_embd },
                eh_h: Mat { buf: bh, ty: t.ty, rows, cols: g.n_embd },
                attn_norm: read(&w("attn_norm"))?.buf,
                attn: load_attn(src, &lastg, k, &g, l, &loaded)?,
                ffn_norm: read(&w("ffn_norm"))?.buf,
                pre_exp_norm: if src.tensor(&w("ffn_pre_exp_norm")).is_some() { Some(read(&w("ffn_pre_exp_norm"))?.buf) } else { None },
                moe: load_moe(src, &lastg, k, &g, l, None, false, &loaded)?,
                head_norm: read(&w("nextn.shared_head_norm"))?.buf,
            })
        } else {
            None
        };
        let mut snap_layers = Vec::new();
        if drafts > 0 {
            for l in (0..g.layers).filter(|l| g.mixers[*l] == Mixer::Gdp) {
                let gpu = &gpus[layer_dev[l]];
                snap_layers.push((DevBuf::f32(gpu, drafts * (g.conv - 1) * g.conv_dim())?, DevBuf::f32(gpu, drafts * g.gheads * 128 * g.gdv)?));
            }
        }
        // copy drafts (NS_NC_ECHO): their verify passes' rows (their room is taken from the arenas pass by pass: the load plan,
        // the arenas and the sessions as without them)
        let echo_rows = if echo_on() {
            std::env::var("NS_NC_ECHO_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(WIDE_MAX).min(WIDE_MAX).min(chunk)
        } else {
            0
        };
        let echo_rows = if echo_rows < 2 { 0 } else { echo_rows };
        let wide_rows = echo_rows.max(DEC);
        let vh = DevBuf::f32(&lastg, wide_rows * g.n_embd)?;
        let mut devs = Vec::with_capacity(gpus.len());
        for (gpu, &(lb, le)) in gpus.iter().zip(&bounds) {
            gpu.sync()?;
            let bytes = |v: Vec<i32>| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
            let tp = DevBuf::new(gpu, (chunk + 1) * 4)?;
            tp.write(0, &bytes((0..=chunk as i32).map(|r| r * g.used as i32).collect()))?;
            let seq = DevBuf::new(gpu, chunk * g.used * 4)?;
            seq.write(0, &bytes((0..(chunk * g.used) as i32).collect()))?;
            let cols = DevBuf::new(gpu, wide_rows * g.used * 4)?;
            cols.write(0, &bytes((0..(wide_rows * g.used) as i32).map(|j| j / g.used as i32).collect()))?;
            let slots = if (lb..le).any(|l| host[l]) { Some(DevBuf::new(gpu, SLOT_EXPERTS * slot_w as usize)?) } else { None };
            let tq = match kvq {
                Some(q) => {
                    let tab = |d: usize, bits: u8, role: Role| -> Result<DevBuf> {
                        let t = nextsycl_kvquant::table(d, bits, role);
                        let b = DevBuf::f32(gpu, t.len())?;
                        b.write(0, &t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                        Ok(b)
                    };
                    Some([tab(g.head, q.keys, Role::Keys)?, tab(g.head, q.values, Role::Values)?, tab(g.idx_head, q.index.unwrap_or(4), Role::Index)?])
                }
                None => None,
            };
            devs.push(Dev { gpu: gpu.clone(), arena: Arena::new(gpu, arena_bytes(&g, chunk, drafts > 0))?, w16: DevBuf::new(gpu, w16_bytes(&g))?, tp, seq, cols, slots,
                            tq, lb, le });
        }
        let load_s = t0.elapsed().as_secs_f64();
        let wh = devs.iter().map(|d| {
            let free = d.gpu.memory().ok().and_then(|(_, f)| f).map_or(String::new(), |f| format!(", {:.1} GiB free", gib(f)));
            format!("{} (layers {}-{}{free})", d.gpu.name, d.lb, d.le - 1)
        }).collect::<Vec<_>>().join(", ");
        log(format!("nemochonk: {} layers of {} ({} delta-product, {} attention; {} MoE of {} / {} experts, {} dense), {:.1} GiB on {wh} in {load_s:.0} s; \
                     prompt chunks of {chunk}{}", g.layers, g.n_embd, g.count_mixer(Mixer::Gdp), g.count_mixer(Mixer::Attn), g.count_ffn(Ffn::Moe), g.used,
                    g.experts, g.count_ffn(Ffn::Dense), gib(loaded.get()),
                    match (&mtp, draft) {
                        (Some(_), _) => format!("; MTP drafts ({drafts} a step)"),
                        (None, true) if g.nextn > 0 || side.is_some() => "; no MTP drafts (they need the silo)".into(),
                        (None, true) => "; no MTP block in the file".into(),
                        _ => "; drafts off".into(),
                    }));
        log(format!("nemochonk: caches {} ({} bytes a position of an attention layer: keys {}, values {}, indexer keys {}; {:.2} KiB a token of context)",
                    kvq.map_or("exact (half; NS_KV_QUANT=off)".to_string(), |q| format!("TurboQuant {q} (NS_KV_QUANT)")), rows.all(), rows.k, rows.v, rows.i,
                    ((g.count_mixer(Mixer::Attn) + usize::from(drafts > 0)) * rows.all()) as f64 / 1024.0));
        let vision = open_vision(f, &g, &devs[0].gpu, devs[0].arena.len(), log)?;
        if echo_rows > 0 {
            log(format!("NS_NC_ECHO: copy drafts from the conversation, verify passes of up to {echo_rows} rows (past {DEC} the decode products {DEC} rows at a time)"));
        }
        let echo_fix = std::env::var("NS_NC_ECHO_FIX").ok().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v >= 2).map(|v| v.min(echo_rows.max(2)));
        let steplog = std::env::var("NS_NC_STEPLOG").ok().and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new);
        let n_devs = devs.len();
        Ok(NemoChonk { g, file: f, kv_total: kv.0, kvq, kv_rows: rows, devs, layer_dev, staging: Mutex::new(Vec::new()), k, silo, layers, head_read, output, embd, work: Mutex::new(()), chunk, mtp,
                       drafts, snaps: Mutex::new(Snaps { layers: snap_layers, of: None }), wide: Mutex::new(Wide { layers: Vec::new(), of: None }),
                       few: AtomicUsize::new(DEC), echo_rows, echo_fix, echo_count: Mutex::new((0, 0, 0)), steplog, vh, next_id: 0.into(),
                       moe_xmx: std::env::var("NS_NC_MOE_XMX").map_or(true, |v| v != "0"),
                       prof: std::env::var("NS_NC_PROFILE").is_ok_and(|v| v == "1").then(|| Mutex::new(Default::default())),
                       gprof: std::env::var("NS_NC_PROFILE").is_ok_and(|v| v == "gpu").then(|| GProf {
                           pending: Mutex::new(vec![Vec::new(); n_devs]),
                           last: Mutex::new(vec![None; n_devs]),
                           table: Mutex::new(Default::default()),
                       }), load_s,
                       load_bytes: loaded.get(), vision })
    }

    fn op(&self, name: &str, f: impl FnOnce() -> c_int) -> Result<()> {
        if let Some(gp) = &self.gprof {
            ffi::check(f(), name)?;
            return self.gstamp(gp, name);
        }
        let Some(p) = &self.prof else { return ffi::check(f(), name) };
        self.dev().gpu.sync()?;
        let t0 = Instant::now();
        ffi::check(f(), name)?;
        self.dev().gpu.sync()?;
        let mut m = p.lock().unwrap();
        let e = m.entry(format!("{name} (GPU {})", CUR.with(|c| c.get()))).or_insert((0.0, 0));
        e.0 += t0.elapsed().as_secs_f64();
        e.1 += 1;
        Ok(())
    }

    /// Whether ops are named for a profile (either kind)
    fn profiling(&self) -> bool {
        self.prof.is_some() || self.gprof.is_some()
    }

    /// A timestamp after `name`'s work on this thread's GPU
    fn gstamp(&self, gp: &GProf, name: &str) -> Result<()> {
        let i = CUR.with(|c| c.get());
        let mut t = 0i64;
        // SAFETY: the GPU's queue; t receives the ticket.
        ffi::check(unsafe { (self.k.stamp)(self.raw(), &mut t) }, "stamp")?;
        gp.pending.lock().unwrap()[i].push((name.to_string(), t));
        Ok(())
    }

    /// GPU i's timestamps read into the table (waits for them; after a pass); a prompt pass's ops named apart
    fn gdrain(&self, i: usize, prompt: bool) -> Result<()> {
        let Some(gp) = &self.gprof else { return Ok(()) };
        let list = std::mem::take(&mut gp.pending.lock().unwrap()[i]);
        let mut last = gp.last.lock().unwrap();
        let mut table = gp.table.lock().unwrap();
        let raw = self.devs[i].gpu.raw();
        for (n, (name, t)) in list.iter().enumerate() {
            if let Some(prev) = last[i] {
                let mut ns = 0f64;
                // SAFETY: two tickets of this GPU's queue (the ring holds 65,536; drained every pass).
                ffi::check(unsafe { (self.k.elapsed)(raw, prev, *t, &mut ns) }, "elapsed")?;
                let pre = if prompt { "[prompt] " } else { "" };
                let key = if n == 0 { format!("{pre}(between passes) (GPU {i})") } else { format!("{pre}{name} (GPU {i})") };
                let e = table.entry(key).or_insert((0.0, 0));
                e.0 += ns * 1e-9;
                e.1 += 1;
            }
            last[i] = Some(*t);
        }
        Ok(())
    }

    /// NS_NC_PROFILE's table: each kernel's share, the costliest first
    pub fn profile_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.echo_rows >= 2 {
            let (st, d, a) = self.copy_counts();
            out.push(format!("[copy drafts: {a} of {d} accepted, {st} copy steps]"));
        }
        let p = match (&self.prof, &self.gprof) {
            (Some(p), _) => p,
            (None, Some(gp)) => &gp.table,
            _ => return out,
        };
        let m = p.lock().unwrap();
        let total: f64 = m.values().map(|v| v.0).sum();
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        out.push(format!("profile: {total:.3} s in kernels (each waited for)"));
        out.extend(v.iter().map(|(k, (s, n))| format!("  {k:<34} {s:>8.3} s {:>5.1}% {n:>8} calls {:>8.1} us/call", 100.0 * s / total.max(1e-9), 1e6 * s / *n as f64)));
        // each GPU's prompt arena: its size, the most a pass took, the requests that did not fit (allocated apart)
        for d in &self.devs {
            out.push(format!("  arena on {}: {} MiB, peak {} MiB, {} spills", d.gpu.name, d.arena.len() >> 20, d.arena.peak.load(std::sync::atomic::Ordering::Relaxed) >> 20,
                             d.arena.spills.load(std::sync::atomic::Ordering::Relaxed)));
        }
        out
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_s
    }
    pub fn load_bytes(&self) -> u64 {
        self.load_bytes
    }
    pub fn prefill_chunk(&self) -> usize {
        self.chunk
    }

    /// The GPU this thread's kernels go to now (a prompt's pipeline runs a thread a GPU)
    fn dev(&self) -> &Dev {
        &self.devs[CUR.with(|c| c.get())]
    }

    fn on(&self, i: usize) {
        CUR.with(|c| c.set(i));
    }

    fn arena(&self) -> &Arena {
        &self.dev().arena
    }

    fn raw(&self) -> *mut std::ffi::c_void {
        self.dev().gpu.raw()
    }

    /// x [t, cols] -> its Q8_1 blocks and, with the silo, the split layout its products read - one launch for both
    fn quantize(&self, x: *const f32, cols: usize, t: usize) -> Result<Q8> {
        // SAFETY: arithmetic only.
        let q8 = unsafe { (self.k.q8_1_bytes)(cols as i64, t as i64) };
        let q = self.arena().bytes(q8)?;
        if let Some(s) = self.silo {
            // SAFETY: arithmetic only; then x [t, cols] -> both layouts.
            let sp = self.arena().bytes(unsafe { (s.q8_split_bytes)(cols as i64, t as i64) })?;
            self.op("quantize", || unsafe { (s.quantize_q8)(self.raw(), x, q.ptr(), sp.ptr(), cols as i64, t as i64) })?;
            return Ok(Q8 { std: q, split: Some(sp) });
        }
        // SAFETY: x [t, cols] float32 -> its Q8_1 blocks.
        self.op("quantize", || unsafe { (self.k.quantize_q8_1)(self.raw(), x, q.ptr(), cols as i64, t as i64) })?;
        Ok(Q8 { std: q, split: None })
    }

    /// Whether a pass of `t` rows takes the decode products (Q8_1 rows, a float32 matrix a row at a time): up to DEC rows, or
    /// a copy chain's verify pass's rows while it runs (the products then take them DEC at a time: each row's numbers a
    /// one-row pass's); else the prompt path (half GEMMs)
    fn decode(&self, t: usize) -> bool {
        t <= self.few.load(Relaxed)
    }

    /// x [t, cols] for the decode products: its rows quantized DEC at a time (each group its own Q8: the products'
    /// widest launch, and the split layout's offsets are a launch's columns); one group up to DEC rows
    fn quantize_rows(&self, x: &DevBuf, cols: usize, t: usize) -> Result<Vec<Q8>> {
        let mut v = Vec::with_capacity(t.div_ceil(DEC));
        for r0 in (0..t).step_by(DEC) {
            // SAFETY: rows r0.. of x [t, cols].
            v.push(self.quantize(unsafe { x.fp().add(r0 * cols) }, cols, (t - r0).min(DEC))?);
        }
        Ok(v)
    }

    /// y [t, w.rows] = x [t, w.cols] . W^T (`xq`: x quantized when done already, `quantize_rows`' groups)
    fn matmul(&self, w: &Mat, x: &DevBuf, xq: Option<&[Q8]>, t: usize, y: &DevBuf) -> Result<()> {
        let k = self.k;
        let (n, kk) = (w.rows as i64, w.cols as i64);
        if w.ty == GType::F32 {
            // decode rows one at a time: oneMKL picks its kernel by the row count, so a verify pass's rows would not be
            // the one-token passes' (the router's logits, and with them the experts chosen)
            if self.decode(t) {
                for r in 0..t {
                    // SAFETY: row r of x [t, cols], the matrix [rows, cols] float32, row r of y [t, rows].
                    self.op("gemm", || unsafe { (k.gemm)(self.raw(), 1, n, kk, x.fp().add(r * w.cols), kk, w.buf.fp(), y.fp().add(r * w.rows), n, 0) })?;
                }
                return Ok(());
            }
            // SAFETY: x [t, cols], the matrix [rows, cols] float32, y [t, rows].
            return self.op("gemm", || unsafe { (k.gemm)(self.raw(), t as i64, n, kk, x.fp(), kk, w.buf.fp(), y.fp(), n, 0) });
        }
        if !self.decode(t) {
            return self.matmul16(w, x, t, y);
        }
        let own;
        let qs = match xq {
            Some(q) => q,
            None => {
                own = self.quantize_rows(x, w.cols, t)?;
                &own[..]
            }
        };
        if qs.len() != t.div_ceil(DEC) {
            return Err(e(format!("a {}x{} product of {t} rows given {} quantized groups", w.rows, w.cols, qs.len())));
        }
        let code = w.ty.code() as c_int;
        // SAFETY: arithmetic only.
        let silo = self.silo.filter(|s| unsafe { (s.mmvq_supported)(code, kk) } != 0);
        for (gi, q) in qs.iter().enumerate() {
            let r0 = gi * DEC;
            let c = (t - r0).min(DEC);
            // SAFETY: rows r0.. of y [t, rows].
            let yg = unsafe { y.fp().add(r0 * w.rows) };
            if let (Some(s), Some(sp)) = (silo, q.split.as_ref()) {
                let name = if self.profiling() { format!("mmvq {} {}x{} t{c}", w.ty.name(), w.rows, w.cols) } else { String::new() };
                // SAFETY: the matrix in its blocks, the group's two layouts, its rows of y.
                self.op(&name, || unsafe { (s.mmvq)(self.raw(), code, w.buf.ptr(), q.std.ptr(), sp.ptr(), yg, kk, n, c as i64) })?;
                continue;
            }
            let name = if self.profiling() { format!("mmvq shared {} {}x{} t{c}", w.ty.name(), w.rows, w.cols) } else { String::new() };
            // SAFETY: the matrix in its blocks, the group's Q8_1 blocks, its rows of y.
            self.op(&name, || unsafe { (k.mmvq)(self.raw(), code, w.buf.ptr(), q.std.ptr(), yg, kk, n, c as i64) })?;
        }
        Ok(())
    }

    /// A stored matrix's `elems` values (from `src`) expanded to half into `dst`: the silo's expansion where it has the
    /// type, else the shared one
    fn to_half(&self, ty: GType, src: *const std::ffi::c_void, elems: usize, dst: *mut u16, name: &str) -> Result<()> {
        let code = ty.code() as c_int;
        // SAFETY: arithmetic only; then the blocks -> elems halfs.
        unsafe {
            if let Some(s) = self.silo.filter(|s| (s.dequant_f16_supported)(code) != 0) {
                return self.op(name, || (s.dequant_f16)(self.raw(), code, src, elems as i64, dst));
            }
            self.op(name, || (self.k.dequant_f16)(self.raw(), code, src, elems as i64, dst))
        }
    }

    /// The prompt pass's product: the matrix expanded to half, x to half, then the half GEMM
    fn matmul16(&self, w: &Mat, x: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        let k = self.k;
        let elems = w.rows * w.cols;
        let w16 = &self.dev().w16;
        if elems * 2 > w16.len {
            return Err(e(format!("a {}x{} matrix past the half buffer", w.rows, w.cols)));
        }
        let key = if self.profiling() { format!("{} {}x{}", w.ty.name(), w.rows, w.cols) } else { String::new() };
        self.to_half(w.ty, w.buf.ptr(), elems, w16.ptr().cast(), &format!("dequant16 {key}"))?;
        let xh = self.arena().bytes(t * w.cols * 2)?;
        // SAFETY: x [t, cols] -> half; then y [t, rows] = xh . w16^T.
        self.op("to half", || unsafe { (k.to_f16)(self.raw(), x.fp(), xh.ptr().cast(), (t * w.cols) as i64) })?;
        self.op(&format!("gemm16 {key}"), || unsafe {
            (k.gemm_f16)(self.raw(), t as i64, w.rows as i64, w.cols as i64, xh.ptr().cast(), w.cols as i64, w16.ptr().cast(), y.fp(), w.rows as i64, 0)
        })
    }

    fn rms(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize, c: usize) -> Result<()> {
        // SAFETY: x and y [rows, c], w c floats.
        self.op("rms norm", || unsafe { (self.k.rms_norm)(self.raw(), x.fp(), w.fp(), y.fp(), rows as i64, c as i64, self.g.eps) })
    }

    fn layer_norm(&self, x: &DevBuf, w: &DevBuf, b: &DevBuf, y: &DevBuf, rows: usize, c: usize) -> Result<()> {
        // SAFETY: x and y [rows, c], w and b c floats.
        self.op("layer norm", || unsafe { (self.k.layer_norm)(self.raw(), x.fp(), w.fp(), b.fp(), y.fp(), rows as i64, c as i64, self.g.eps_ln) })
    }

    fn add(&self, y: &DevBuf, x: &DevBuf, n: usize) -> Result<()> {
        // SAFETY: n floats each.
        self.op("add", || unsafe { (self.k.add)(self.raw(), y.fp(), x.fp(), n as i64) })
    }

    fn relu2(&self, x: &DevBuf, n: usize) -> Result<()> {
        // SAFETY: n floats.
        self.op("relu2", || unsafe { (self.k.relu2c)(self.raw(), x.fp(), n as i64, RELU_CLAMP) })
    }

    /// A read of the streams X [t][C][3]: rms_norm(sum_s w_s X_s) * norm, [t, C]
    fn read(&self, r: &Read, xs: &DevBuf, t: usize) -> Result<DevBuf> {
        let c = self.g.n_embd;
        let y = self.arena().f32(t * c)?;
        // SAFETY: X [t][C][3], 3 weights, C norm weights, y [t][C].
        self.op("hc read", || unsafe { (self.k.hc_read)(self.raw(), xs.fp(), r.w.fp(), r.norm.fp(), y.fp(), t as i64, c as i64, self.g.eps) })?;
        Ok(y)
    }

    /// A write to the streams: X = mix X + w u
    fn write(&self, w: &Write, xs: &DevBuf, u: &DevBuf, t: usize) -> Result<()> {
        // SAFETY: X [t][C][3], the 3 x 3 mix, 3 weights, u [t][C].
        self.op("hc write", || unsafe { (self.k.hc_write)(self.raw(), xs.fp(), w.mix.fp(), w.w.fp(), u.fp(), t as i64, self.g.n_embd as i64) })
    }

    /// The tokens' streams [t][C][3] (their embeddings copied to the three)
    fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let x = self.embed_rows(tokens)?;
        let c = self.g.n_embd;
        let xs = self.arena().f32(tokens.len() * c * 3)?;
        // SAFETY: x [t][C] -> X [t][C][3].
        self.op("hc init", || unsafe { (self.k.hc_init)(self.raw(), x.fp(), xs.fp(), tokens.len() as i64, c as i64) })?;
        Ok(xs)
    }

    /// The tokens' embeddings [t, n_embd] (their rows read from the file, expanded on the GPU)
    fn embed_rows(&self, tokens: &[u32]) -> Result<DevBuf> {
        let g = &self.g;
        let row = self.embd.ty.bytes(g.n_embd as u64).ok_or_else(|| e("the embedding's row size"))? as usize;
        let mut raw = vec![0u8; tokens.len() * row];
        let images = self.vision.is_some() && tokens.iter().any(|t| crate::vision::is_image(*t));
        for (i, t) in tokens.iter().enumerate() {
            // a picture's unit: a row the vision tower's replaces below
            let t = if images && crate::vision::is_image(*t) { &0 } else { t };
            if *t as usize >= g.vocab {
                return Err(e(format!("token {t} past the vocabulary ({})", g.vocab)));
            }
            self.file.read_into(&self.embd, *t as u64 * row as u64, &mut raw[i * row..(i + 1) * row]).map_err(|x| e(x.0))?;
        }
        let src = self.arena().bytes(raw.len())?;
        src.write(0, &raw)?;
        let x = self.arena().f32(tokens.len() * g.n_embd)?;
        // SAFETY: the rows' blocks -> float32.
        self.op("dequant", || unsafe { (self.k.dequant)(self.raw(), self.embd.ty.code() as i32, src.ptr(), tokens.len() * g.n_embd, x.fp()) })?;
        if let Some(v) = self.vision.as_ref().filter(|_| images) {
            v.put(tokens, &x)?;
        }
        Ok(x)
    }

    /// A gated delta-product layer on h [t, n_embd]: its output [t, n_embd]
    /// `snap`: where the state after each row but the last goes (a verify pass's: its conv's, its scan's); `wide`: a copy
    /// chain's verify pass's room (the state and conv inputs before the pass kept, the pass's conv inputs and gates made
    /// there)
    #[allow(clippy::too_many_arguments)]
    fn gdp(&self, m: &Gdp, conv: &DevBuf, s: &DevBuf, h: &DevBuf, t: usize, snap: Option<(&DevBuf, &DevBuf)>, wide: Option<&WideGdp>) -> Result<DevBuf> {
        let (g, k) = (&self.g, self.k);
        let hq8 = if self.decode(t) { Some(self.quantize_rows(h, g.n_embd, t)?) } else { None };
        let hq8 = hq8.as_deref();
        let (dq, dk, dv) = (m.q.rows, m.k.rows, m.v.rows);
        let cd = g.conv_dim();
        let (q, kr, vr) = match wide {
            Some(w) => (w.q.view(0, t * dq * 4)?, w.k.view(0, t * dk * 4)?, w.v.view(0, t * dv * 4)?),
            None => (self.arena().f32(t * dq)?, self.arena().f32(t * dk)?, self.arena().f32(t * dv)?),
        };
        self.matmul(&m.q, h, hq8, t, &q)?;
        self.matmul(&m.k, h, hq8, t, &kr)?;
        self.matmul(&m.v, h, hq8, t, &vr)?;
        let alpha = self.arena().f32(t * g.gheads)?;
        let beta = match wide {
            Some(w) => w.beta.view(0, t * g.updates * g.gheads * 4)?,
            None => self.arena().f32(t * g.updates * g.gheads)?,
        };
        self.matmul(&m.alpha, h, hq8, t, &alpha)?;
        self.matmul(&m.beta, h, hq8, t, &beta)?;
        let z = self.arena().f32(t * g.gheads * g.gdv)?;
        self.matmul(&m.z, h, hq8, t, &z)?;
        let co = self.arena().f32(t * cd)?;
        let eg = match wide {
            Some(w) => w.eg.view(0, t * g.gheads * 4)?,
            None => self.arena().f32(t * g.gheads)?,
        };
        let o = self.arena().f32(t * g.gheads * g.gdv)?;
        let (ti, hh) = (t as i64, g.gheads as i64);
        let (cs, ss) = snap.map_or((std::ptr::null_mut(), std::ptr::null_mut()), |x| (x.0.fp(), x.1.fp()));
        if let Some(w) = wide {
            // the state and conv inputs before the pass (a rollback's start)
            w.pre_conv.copy_within(0, conv, 0, conv.len)?;
            w.pre_s.copy_within(0, s, 0, s.len)?;
        }
        // SAFETY: the buffers as named in nc.h.
        unsafe {
            self.op("gdp conv", || (k.gdp_conv)(self.raw(), q.fp(), kr.fp(), vr.fp(), dq as i64, dk as i64, dv as i64, conv.fp(), m.conv_w.fp(), co.fp(), ti,
                                               g.conv as c_int, cs))?;
            // q and the k's: (1 + updates) heads' rows of 128 from the row's start, each L2-normed (eps 1e-6)
            self.op("l2 norm", || (k.l2_rows)(self.raw(), co.fp(), ti, cd as i64, ((1 + g.updates) * g.gheads) as i64, 1e-6))?;
            self.op("gdp gates", || (k.gdp_gates)(self.raw(), alpha.fp(), m.dt_b.fp(), m.a.fp(), eg.fp(), beta.fp(), ti, hh, (g.updates * g.gheads) as i64))?;
            self.op("gdp scan", || (k.gdp_scan)(self.raw(), co.fp(), cd as i64, eg.fp(), beta.fp(), s.fp(), o.fp(), ti, hh, g.updates as i64, g.gdv as i64, ss))?;
        }
        let y = self.arena().f32(t * g.gheads * g.gdv)?;
        // SAFETY: o, z, y [t][H][64], w [H 64].
        self.op("gdp out", || unsafe { (k.gdp_out)(self.raw(), o.fp(), z.fp(), m.norm.fp(), y.fp(), ti, hh, g.gdv as i64, g.eps) })?;
        let out = self.arena().f32(t * g.n_embd)?;
        self.matmul(&m.out, &y, None, t, &out)?;
        Ok(out)
    }

    /// An attention layer on h [t, n_embd] at positions p0..: its output [t, n_embd]; the keys, values and the indexer's
    /// keys written to the caches first
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, a: &Attn, kv: &Kv, stage: Option<&Stage>, h: &DevBuf, t: usize, p0: usize, tap: Tap, l: usize) -> Result<DevBuf> {
        let (kc, vc, ikc) = (&kv.k, &kv.v, &kv.ik);
        let (g, k) = (&self.g, self.k);
        let hq8 = if self.decode(t) { Some(self.quantize_rows(h, g.n_embd, t)?) } else { None };
        let hq8 = hq8.as_deref();
        let q = self.arena().f32(t * g.heads * g.head)?;
        let kr = self.arena().f32(t * g.head)?;
        let vr = self.arena().f32(t * g.head)?;
        self.matmul(&a.q, h, hq8, t, &q)?;
        self.matmul(&a.k, h, hq8, t, &kr)?;
        self.matmul(&a.v, h, hq8, t, &vr)?;
        let ik = self.arena().f32(t * g.idx_head)?;
        self.matmul(&a.idx.k, h, hq8, t, &ik)?;
        self.layer_norm(&ik, &a.idx.k_norm, &a.idx.k_norm_b, &ik, t, g.idx_head)?;
        tap(&format!("attn_q-{l}"), &q)?;
        tap(&format!("attn_k-{l}"), &kr)?;
        tap(&format!("attn_v-{l}"), &vr)?;
        tap(&format!("idx_k-{l}"), &ik)?;
        // TurboQuant caches: the silo's kernels and this GPU's tables (keys, values, indexer keys)
        let tq = self.kvq.zip(self.silo).zip(self.dev().tq.as_ref()).map(|((q, s), tabs)| (q, s, tabs));
        if let Some((bits, silo, tabs)) = tq {
            return self.attention_tq(a, kv, stage, h, hq8, t, p0, bits, silo, tabs, [&q, &kr, &vr, &ik], tap, l);
        }
        match &kv.host {
            Some(hk) if p0 + t > kv.dev => {
                // rows past the VRAM tier: all stored into a scratch laid out as a tier, then copied to their tiers (a
                // store's 2-byte writes straight into host memory crawl over PCIe: the qwen4 engine's lesson)
                let ks = self.arena().bytes(t * kv.rows.k)?;
                let vs = self.arena().bytes(t * kv.rows.v)?;
                // SAFETY: the rows and caches as named in nc.h.
                self.op("kv store", || unsafe {
                    (k.kv_store2)(self.raw(), kr.fp(), vr.fp(), ik.fp(), ks.ptr(), vs.ptr(), ikc.ptr(), t as i64, g.head as i64, g.idx_head as i64, 0, p0 as i64)
                })?;
                let a = kv.dev.saturating_sub(p0).min(t);
                if a > 0 {
                    kc.copy_within(p0 * kv.rows.k, &ks, 0, a * kv.rows.k)?;
                    vc.copy_within(p0 * kv.rows.v, &vs, 0, a * kv.rows.v)?;
                }
                let at = p0 + a - kv.dev;
                hk.k.copy_within(at * kv.rows.k, &ks, a * kv.rows.k, (t - a) * kv.rows.k)?;
                hk.v.copy_within(at * kv.rows.v, &vs, a * kv.rows.v, (t - a) * kv.rows.v)?;
            }
            _ => {
                // SAFETY: the rows and caches as named in nc.h.
                self.op("kv store", || unsafe {
                    (k.kv_store)(self.raw(), kr.fp(), vr.fp(), ik.fp(), kc.ptr(), vc.ptr(), ikc.ptr(), t as i64, g.head as i64, g.idx_head as i64, p0 as i64)
                })?;
            }
        }
        let n_kv = p0 + t;
        // past top_k keys: the indexer's picks for each row (rows with fewer causal keys attend to all of theirs)
        let sel = if n_kv > g.top_k {
            let hn = self.arena().f32(t * g.n_embd)?;
            self.layer_norm(h, &a.idx.q_norm, &a.idx.q_norm_b, &hn, t, g.n_embd)?;
            let iq = self.arena().f32(t * g.idx_heads * g.idx_head)?;
            self.matmul(&a.idx.q_b, &hn, None, t, &iq)?;
            let iw = self.arena().f32(t * g.idx_heads)?;
            self.matmul(&a.idx.proj, h, hq8, t, &iw)?;
            let sel = self.arena().bytes(t * g.top_k * 4)?;
            let rb = (SCORE_BYTES / (n_kv * 4)).clamp(1, t);
            let score = self.arena().f32(rb * n_kv)?;
            let wscale = 1.0 / ((g.idx_heads * g.idx_head) as f32).sqrt();
            let mut r0 = 0;
            while r0 < t {
                let rr = rb.min(t - r0);
                // SAFETY: the buffers as named in nc.h / glm.h; sel rows r0.. of top_k.
                unsafe {
                    self.op("idx score", || (k.idx_score)(self.raw(), iq.fp(), iw.fp(), ikc.ptr(), score.fp(), r0 as i64, rr as i64, g.idx_heads as i64, n_kv as i64,
                                                          n_kv as i64, p0 as i64, wscale))?;
                    self.op("top k", || (k.topk)(self.raw(), score.fp(), sel.ptr().cast::<i32>().add(r0 * g.top_k), rr as i64, n_kv as i64, n_kv as i64,
                                                 g.top_k as i64))?;
                }
                r0 += rr;
            }
            Some(sel)
        } else {
            None
        };
        // the keys cut in runs of 512 for a prompt, 128 for decode rows (more work-groups a row)
        let split = if self.decode(t) { 128 } else { 512 };
        let most = if sel.is_some() { n_kv.min(g.top_k) } else { n_kv };
        // SAFETY: arithmetic only.
        let sc = unsafe { (k.attn_scratch)(t as i64, g.heads as i64, most as i64, split) } as usize;
        let part = self.arena().f32(sc)?;
        let att = self.arena().f32(t * g.heads * g.head)?;
        let selp: *mut i32 = sel.as_ref().map_or(std::ptr::null_mut(), |s| s.ptr().cast());
        match (&kv.host, stage) {
            // every key the pass reads in VRAM: the one-tier kernel
            (None, _) => {
                // SAFETY: the rows, caches and selection as named in nc.h.
                self.op("attention", || unsafe {
                    (k.attn)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), selp, g.top_k as i64, t as i64, g.heads as i64, p0 as i64, split, att.fp(), part.fp())
                })?;
            }
            (Some(_), _) if n_kv <= kv.dev => {
                // SAFETY: as above (no position past the VRAM tier).
                self.op("attention", || unsafe {
                    (k.attn)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), selp, g.top_k as i64, t as i64, g.heads as i64, p0 as i64, split, att.fp(), part.fp())
                })?;
            }
            // a prompt pass past the VRAM tier: its rows' host picks staged once, then read from VRAM
            (Some(hk), Some(st)) if !self.decode(t) && !selp.is_null() => self.attend_staged(kv, hk, st, &q, selp, p0, split, &att, &part, 0, t)?,
            // decode rows: the ~2 K picks a row read in place over PCIe
            (Some(hk), _) => {
                // SAFETY: as above; the host tier's device views.
                self.op("attention tiered", || unsafe {
                    (k.attn_tiered)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), hk.k.ptr(), hk.v.ptr(), kv.dev as i64, selp, g.top_k as i64, t as i64, g.heads as i64,
                                    p0 as i64, split, att.fp(), part.fp())
                })?;
            }
        }
        tap(&format!("attn_out-{l}"), &att)?;
        let out = self.arena().f32(t * g.n_embd)?;
        self.matmul(&a.o, &att, None, t, &out)?;
        Ok(out)
    }

    /// `attention` over TurboQuant caches (NS_KV_QUANT; the silo's tq.cpp): the rows' keys, values (and indexer keys, when
    /// their bits are named) rotated and quantized into the caches; the queries rotated by the keys' rotation, the
    /// attention over the codes in the rotated space, its output rotated back by the values'. The same picks, tiers, stage
    /// and runs as the exact path. `x`: the rows' q [t][16][256], k, v [t][256], indexer keys [t][128] (layer-normed)
    #[allow(clippy::too_many_arguments)]
    fn attention_tq(&self, a: &Attn, kv: &Kv, stage: Option<&Stage>, h: &DevBuf, hq8: Option<&[Q8]>, t: usize, p0: usize, bits: KvQuant, silo: &ffi::Silo,
                    tabs: &[DevBuf; 3], x: [&DevBuf; 4], tap: Tap, l: usize) -> Result<DevBuf> {
        let (g, k) = (&self.g, self.k);
        let [q, kr, vr, ik] = x;
        let (kc, vc, ikc) = (&kv.k, &kv.v, &kv.ik);
        let (kb, vb) = (bits.keys as c_int, bits.values as c_int);
        let (ti, hd) = (t as i64, g.head as i64);
        // SAFETY (each call below): the rows, caches, tables and selection as named in ncs.h; every cache row written is
        // below its buffer's positions.
        let store = |src: &DevBuf, n: usize, d: usize, b: Option<u8>, tab: &DevBuf, dst: &DevBuf, row0: usize, what: &str| -> Result<()> {
            match b {
                Some(b) => self.op(what, || unsafe { (silo.tq_store)(self.raw(), src.fp(), d as i64, n as i64, d as i64, b as c_int, tab.fp(), dst.ptr(), row0 as i64) }),
                None => self.op(what, || unsafe { (silo.f16_rows)(self.raw(), src.fp(), n as i64, d as i64, dst.ptr(), row0 as i64) }),
            }
        };
        store(ik, t, g.idx_head, bits.index, &tabs[2], ikc, p0, "kv store (tq)")?;
        match &kv.host {
            Some(hk) if p0 + t > kv.dev => {
                // rows past the VRAM tier: quantized into a scratch laid out as a tier, then copied to their tiers
                let ks = self.arena().bytes(t * kv.rows.k)?;
                let vs = self.arena().bytes(t * kv.rows.v)?;
                store(kr, t, g.head, Some(bits.keys), &tabs[0], &ks, 0, "kv store (tq)")?;
                store(vr, t, g.head, Some(bits.values), &tabs[1], &vs, 0, "kv store (tq)")?;
                let a = kv.dev.saturating_sub(p0).min(t);
                if a > 0 {
                    kc.copy_within(p0 * kv.rows.k, &ks, 0, a * kv.rows.k)?;
                    vc.copy_within(p0 * kv.rows.v, &vs, 0, a * kv.rows.v)?;
                }
                let at = p0 + a - kv.dev;
                hk.k.copy_within(at * kv.rows.k, &ks, a * kv.rows.k, (t - a) * kv.rows.k)?;
                hk.v.copy_within(at * kv.rows.v, &vs, a * kv.rows.v, (t - a) * kv.rows.v)?;
            }
            _ => {
                store(kr, t, g.head, Some(bits.keys), &tabs[0], kc, p0, "kv store (tq)")?;
                store(vr, t, g.head, Some(bits.values), &tabs[1], vc, p0, "kv store (tq)")?;
            }
        }
        let n_kv = p0 + t;
        let sel = if n_kv > g.top_k {
            let hn = self.arena().f32(t * g.n_embd)?;
            self.layer_norm(h, &a.idx.q_norm, &a.idx.q_norm_b, &hn, t, g.n_embd)?;
            let iq = self.arena().f32(t * g.idx_heads * g.idx_head)?;
            self.matmul(&a.idx.q_b, &hn, None, t, &iq)?;
            let iw = self.arena().f32(t * g.idx_heads)?;
            self.matmul(&a.idx.proj, h, hq8, t, &iw)?;
            if bits.index.is_some() {
                self.op("idx rotate (tq)", || unsafe { (silo.tq_rotate)(self.raw(), iq.fp(), iq.fp(), (t * g.idx_heads) as i64, g.idx_head as i64, tabs[2].fp(), 0) })?;
            }
            let sel = self.arena().bytes(t * g.top_k * 4)?;
            let rb = (SCORE_BYTES / (n_kv * 4)).clamp(1, t);
            let score = self.arena().f32(rb * n_kv)?;
            let wscale = 1.0 / ((g.idx_heads * g.idx_head) as f32).sqrt();
            let mut r0 = 0;
            while r0 < t {
                let rr = rb.min(t - r0);
                unsafe {
                    match bits.index {
                        Some(ib) => self.op("idx score (tq)", || (silo.tq_idx_score)(self.raw(), ib as c_int, iq.fp(), iw.fp(), ikc.ptr(), tabs[2].fp(), score.fp(), r0 as i64,
                                                                              rr as i64, g.idx_heads as i64, n_kv as i64, n_kv as i64, p0 as i64, wscale))?,
                        None => self.op("idx score", || (k.idx_score)(self.raw(), iq.fp(), iw.fp(), ikc.ptr(), score.fp(), r0 as i64, rr as i64, g.idx_heads as i64,
                                                                    n_kv as i64, n_kv as i64, p0 as i64, wscale))?,
                    }
                    self.op("top k", || (k.topk)(self.raw(), score.fp(), sel.ptr().cast::<i32>().add(r0 * g.top_k), rr as i64, n_kv as i64, n_kv as i64,
                                                 g.top_k as i64))?;
                }
                r0 += rr;
            }
            Some(sel)
        } else {
            None
        };
        let split = if self.decode(t) { 128 } else { 512 };
        let most = if sel.is_some() { n_kv.min(g.top_k) } else { n_kv };
        let sc = unsafe { (k.attn_scratch)(ti, g.heads as i64, most as i64, split) } as usize;
        let part = self.arena().f32(sc)?;
        let att = self.arena().f32(t * g.heads * g.head)?;
        // the queries into the keys' rotated space (in place: q is not read again)
        self.op("q rotate (tq)", || unsafe { (silo.tq_rotate)(self.raw(), q.fp(), q.fp(), (t * g.heads) as i64, hd, tabs[0].fp(), 0) })?;
        let selp: *mut i32 = sel.as_ref().map_or(std::ptr::null_mut(), |s| s.ptr().cast());
        let (kt, vt) = (tabs[0].fp(), tabs[1].fp());
        let null = std::ptr::null::<std::ffi::c_void>();
        match (&kv.host, stage) {
            (None, _) => self.op("attention (tq)", || unsafe {
                (silo.tq_attn)(self.raw(), kb, vb, q.fp(), kc.ptr(), vc.ptr(), null, null, 0, selp, g.top_k as i64, ti, g.heads as i64, p0 as i64, split, kt, vt, att.fp(),
                               part.fp())
            })?,
            (Some(_), _) if n_kv <= kv.dev => self.op("attention (tq)", || unsafe {
                (silo.tq_attn)(self.raw(), kb, vb, q.fp(), kc.ptr(), vc.ptr(), null, null, 0, selp, g.top_k as i64, ti, g.heads as i64, p0 as i64, split, kt, vt, att.fp(),
                               part.fp())
            })?,
            (Some(hk), Some(st)) if !self.decode(t) && !selp.is_null() => self.attend_staged_tq(kv, hk, st, q, selp, p0, split, &att, &part, 0, t, bits, silo, tabs)?,
            (Some(hk), _) => self.op("attention tiered (tq)", || unsafe {
                (silo.tq_attn)(self.raw(), kb, vb, q.fp(), kc.ptr(), vc.ptr(), hk.k.ptr(), hk.v.ptr(), kv.dev as i64, selp, g.top_k as i64, ti, g.heads as i64, p0 as i64,
                               split, kt, vt, att.fp(), part.fp())
            })?,
        }
        // the values' weighted sums back from their rotated space
        self.op("out rotate (tq)", || unsafe { (silo.tq_rotate)(self.raw(), att.fp(), att.fp(), (t * g.heads) as i64, hd, vt, 1) })?;
        tap(&format!("attn_out-{l}"), &att)?;
        let out = self.arena().f32(t * g.n_embd)?;
        self.matmul(&a.o, &att, None, t, &out)?;
        Ok(out)
    }

    /// `attend_staged` over TurboQuant caches: the same marks, numbering, halves and stage, the rows copied as codes
    #[allow(clippy::too_many_arguments)]
    fn attend_staged_tq(&self, kv: &Kv, hk: &HostKv, st: &Stage, q: &DevBuf, sel: *mut i32, p0: usize, split: i64, att: &DevBuf, part: &DevBuf, r0: usize, r1: usize,
                        bits: KvQuant, silo: &ffi::Silo, tabs: &[DevBuf; 3]) -> Result<()> {
        let (g, k) = (&self.g, self.k);
        let rows = r1 - r0;
        let pr = p0 + r0;
        let nh = (p0 + r1).saturating_sub(kv.dev);
        let kk = g.top_k;
        st.slots.view(0, nh * 4)?.fill(0)?;
        // SAFETY: as attend_staged.
        unsafe {
            let s0 = sel.add(r0 * kk);
            self.op("kv stage", || (k.kv_mark)(self.raw(), s0, kk as i64, rows as i64, pr as i64, kv.dev as i64, st.slots.ptr().cast()))?;
            self.op("kv stage", || (k.kv_scan)(self.raw(), st.slots.ptr().cast(), nh as i64, kv.dev as i64, st.list.ptr().cast(), st.rows as i64, st.count.ptr().cast()))?;
        }
        let mut cb = [0u8; 4];
        st.count.read(0, &mut cb)?;
        let n = i32::from_le_bytes(cb) as usize;
        if n > st.rows {
            if rows == 1 {
                return Err(e(format!("a row picked {n} host positions; the stage holds {}", st.rows)));
            }
            let mid = r0 + rows / 2;
            self.attend_staged_tq(kv, hk, st, q, sel, p0, split, att, part, r0, mid, bits, silo, tabs)?;
            return self.attend_staged_tq(kv, hk, st, q, sel, p0, split, att, part, mid, r1, bits, silo, tabs);
        }
        let hd = g.heads * g.head;
        // SAFETY: as attend_staged; the stage's rows are kv.rows' sizes.
        unsafe {
            let s0 = sel.add(r0 * kk);
            self.op("kv stage", || (silo.tq_gather)(self.raw(), hk.k.ptr(), hk.v.ptr(), kv.dev as i64, st.list.ptr().cast(), n as i64, st.k.ptr(), st.v.ptr(),
                                                   kv.rows.k as i64, kv.rows.v as i64))?;
            self.op("kv stage", || (k.kv_remap)(self.raw(), s0, kk as i64, rows as i64, pr as i64, kv.dev as i64, st.slots.ptr().cast()))?;
            self.op("attention staged (tq)", || {
                (silo.tq_attn)(self.raw(), bits.keys as c_int, bits.values as c_int, q.fp().add(r0 * hd), kv.k.ptr(), kv.v.ptr(), st.k.ptr(), st.v.ptr(), kv.dev as i64,
                               s0, kk as i64, rows as i64, g.heads as i64, pr as i64, split, tabs[0].fp(), tabs[1].fp(), att.fp().add(r0 * hd), part.fp())
            })?;
        }
        Ok(())
    }

    /// Rows [r0, r1) of a prompt pass against a two-tier cache through the stage: their picks among the host tier marked,
    /// numbered and copied into the stage once (one read-back: how many), the picks renumbered there, then the tiered
    /// kernel on VRAM only - the same halves in the same order as read in place. A group whose picks pass the stage is cut
    /// in halves
    #[allow(clippy::too_many_arguments)]
    fn attend_staged(&self, kv: &Kv, hk: &HostKv, st: &Stage, q: &DevBuf, sel: *mut i32, p0: usize, split: i64, att: &DevBuf, part: &DevBuf, r0: usize, r1: usize)
                     -> Result<()> {
        let (g, k) = (&self.g, self.k);
        let rows = r1 - r0;
        let pr = p0 + r0;
        let nh = (p0 + r1).saturating_sub(kv.dev);
        let kk = g.top_k;
        st.slots.view(0, nh * 4)?.fill(0)?;
        // SAFETY: sel rows r0..r1 of top_k entries, the stage's buffers (slots nh >= the positions marked).
        unsafe {
            let s0 = sel.add(r0 * kk);
            self.op("kv stage", || (k.kv_mark)(self.raw(), s0, kk as i64, rows as i64, pr as i64, kv.dev as i64, st.slots.ptr().cast()))?;
            self.op("kv stage", || (k.kv_scan)(self.raw(), st.slots.ptr().cast(), nh as i64, kv.dev as i64, st.list.ptr().cast(), st.rows as i64, st.count.ptr().cast()))?;
        }
        let mut cb = [0u8; 4];
        st.count.read(0, &mut cb)?;
        let n = i32::from_le_bytes(cb) as usize;
        if n > st.rows {
            if rows == 1 {
                return Err(e(format!("a row picked {n} host positions; the stage holds {}", st.rows)));
            }
            let mid = r0 + rows / 2;
            self.attend_staged(kv, hk, st, q, sel, p0, split, att, part, r0, mid)?;
            return self.attend_staged(kv, hk, st, q, sel, p0, split, att, part, mid, r1);
        }
        let hd = g.heads * g.head;
        // SAFETY: the stage's buffers (n <= its rows), sel rows r0..r1, q / att rows r0..r1 of [t][16][256].
        unsafe {
            let s0 = sel.add(r0 * kk);
            self.op("kv stage", || (k.kv_gather)(self.raw(), hk.k.ptr(), hk.v.ptr(), kv.dev as i64, st.list.ptr().cast(), n as i64, st.k.ptr(), st.v.ptr()))?;
            self.op("kv stage", || (k.kv_remap)(self.raw(), s0, kk as i64, rows as i64, pr as i64, kv.dev as i64, st.slots.ptr().cast()))?;
            self.op("attention staged", || {
                (k.attn_tiered)(self.raw(), q.fp().add(r0 * hd), kv.k.ptr(), kv.v.ptr(), st.k.ptr(), st.v.ptr(), kv.dev as i64, s0, kk as i64, rows as i64,
                                g.heads as i64, pr as i64, split, att.fp().add(r0 * hd), part.fp())
            })?;
        }
        Ok(())
    }

    /// A dense relu^2 FFN on h [t, n_embd]
    fn dense(&self, up: &Mat, down: &Mat, h: &DevBuf, t: usize) -> Result<DevBuf> {
        let u = self.arena().f32(t * up.rows)?;
        self.matmul(up, h, None, t, &u)?;
        self.relu2(&u, t * up.rows)?;
        let out = self.arena().f32(t * down.rows)?;
        self.matmul(down, &u, None, t, &out)?;
        Ok(out)
    }

    /// A latent-MoE layer: routed on r [t, n_embd] (the read before the mixer), the routed experts in the latent, their
    /// sum RMS-normed and projected back, plus the shared expert on h [t, n_embd]
    #[allow(clippy::too_many_arguments)]
    fn moe(&self, m: &Moe, h: &DevBuf, r: &DevBuf, t: usize, tap: Tap, l: usize) -> Result<DevBuf> {
        let (g, k) = (&self.g, self.k);
        let logits = self.arena().f32(t * g.experts)?;
        self.matmul(&m.router, r, None, t, &logits)?;
        tap(&format!("ffn_moe_logits-{l}"), &logits)?;
        let lat = self.arena().f32(t * g.latent)?;
        self.matmul(&m.to_latent, r, None, t, &lat)?;
        let n_e = t * g.used;
        let ids = self.arena().bytes(n_e * 4)?;
        let ws = self.arena().f32(n_e)?;
        // SAFETY: logits [t][E], the bias, ids / ws [t][used].
        self.op("route", || unsafe {
            (k.route)(self.raw(), logits.fp(), m.bias.fp(), t as i64, g.experts as i64, g.used as i64, g.w_norm as c_int, g.w_scale, ids.ptr().cast(), ws.fp())
        })?;
        let mo = if self.decode(t) { self.moe_decode(m, &ids, &ws, &lat, t)? } else { self.moe_prompt(m, &ids, &ws, &lat, t)? };
        tap(&format!("ffn_moe_out-{l}"), &mo)?;
        self.rms(&mo, &m.routed_norm, &mo, t, g.latent)?;
        let out = self.arena().f32(t * g.n_embd)?;
        self.matmul(&m.from_latent, &mo, None, t, &out)?;
        // the shared expert on the full width
        let su = self.arena().f32(t * m.sh_up.rows)?;
        self.matmul(&m.sh_up, h, None, t, &su)?;
        self.relu2(&su, t * m.sh_up.rows)?;
        let sd = self.arena().f32(t * g.n_embd)?;
        self.matmul(&m.sh_down, &su, None, t, &sd)?;
        tap(&format!("ffn_shexp-{l}"), &sd)?;
        self.add(&out, &sd, t * g.n_embd)?;
        Ok(out)
    }

    /// y [entries][x.rows] = each entry's expert (ids[j]) against its activation column (cols[j] of x quantized, `ncols`
    /// columns): the silo's expert products in one launch; for a type it lacks the ids read back and the shared product
    /// an entry a launch
    #[allow(clippy::too_many_arguments)]
    fn expert_products(&self, x: &Experts, ids: &DevBuf, cols: &DevBuf, col_of: impl Fn(usize) -> usize, n_e: usize, q: &Q8, ncols: usize, y: &DevBuf,
                       name: &str) -> Result<()> {
        let code = x.ty.code() as c_int;
        // SAFETY: arithmetic only.
        if let (Some(s), Some(sp)) = (self.silo.filter(|s| unsafe { (s.mmvq_ids_supported)(code, x.cols as i64) } != 0), q.split.as_ref()) {
            // SAFETY: the buffers as named in ncs.h.
            return self.op(name, || unsafe {
                (s.mmvq_ids)(self.raw(), code, x.buf.ptr(), x.stride as i64, ids.ptr().cast(), cols.ptr().cast(), n_e as i64, sp.ptr(), ncols as i64, y.fp(),
                             x.cols as i64, x.rows as i64)
            });
        }
        let mut idb = vec![0u8; n_e * 4];
        ids.read(0, &mut idb)?;
        // SAFETY: arithmetic only.
        let qb = unsafe { (self.k.q8_1_bytes)(x.cols as i64, 1) };
        for (j, c) in idb.chunks_exact(4).enumerate() {
            let id = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize;
            // SAFETY: expert id's matrix in its blocks, column col_of(j)'s Q8_1 blocks, row j of y.
            self.op(name, || unsafe {
                (self.k.mmvq)(self.raw(), code, x.buf.ptr().cast::<u8>().add(id * x.stride).cast(), q.std.ptr().cast::<u8>().add(col_of(j) * qb).cast(),
                              y.fp().add(j * x.rows), x.cols as i64, x.rows as i64, 1)
            })?;
        }
        Ok(())
    }

    /// A MoE layer's routed experts over decode rows: every chosen expert's up in one launch, relu^2, every down in one,
    /// the weighted sum a row. The latent sum [t, latent]
    fn moe_decode(&self, m: &Moe, ids: &DevBuf, ws: &DevBuf, lat: &DevBuf, t: usize) -> Result<DevBuf> {
        let (g, k) = (&self.g, self.k);
        let n_e = t * g.used;
        let latq = self.quantize(lat.fp(), g.latent, t)?;
        let u = self.arena().f32(n_e * g.n_ff_exp)?;
        let (seq, cols) = (&self.dev().seq, &self.dev().cols);
        let un = if self.profiling() { format!("experts up {}", m.up.ty.name()) } else { String::new() };
        self.expert_products(&m.up, ids, cols, |j| j / g.used, n_e, &latq, t, &u, &un)?;
        self.relu2(&u, n_e * g.n_ff_exp)?;
        let uq = self.quantize(u.fp(), g.n_ff_exp, n_e)?;
        let dn = self.arena().f32(n_e * g.latent)?;
        let dname = if self.profiling() { format!("experts down {}", m.down.ty.name()) } else { String::new() };
        self.expert_products(&m.down, ids, seq, |j| j, n_e, &uq, n_e, &dn, &dname)?;
        let mo = self.arena().f32(t * g.latent)?;
        mo.fill(0)?;
        // SAFETY: mo [t, latent], dn [entries, latent], row r's entries r * used.., their weights.
        self.op("moe combine", || unsafe {
            (k.moe_combine)(self.raw(), mo.fp(), dn.fp(), self.dev().tp.ptr().cast(), seq.ptr().cast(), ws.fp(), t as i64, g.latent as i64)
        })?;
        Ok(mo)
    }

    /// A MoE layer's routed experts over a prompt pass's rows: the choice read back and grouped by expert; per expert in
    /// use its rows gathered (half), its up and down expanded to half and multiplied over them, relu^2 between; the rows'
    /// weighted sums. The latent sum [t, latent]
    fn moe_prompt(&self, m: &Moe, ids: &DevBuf, ws: &DevBuf, lat: &DevBuf, t: usize) -> Result<DevBuf> {
        let (g, k) = (&self.g, self.k);
        let n_e = t * g.used;
        let mut idb = vec![0u8; n_e * 4];
        ids.read(0, &mut idb)?;
        let chosen: Vec<usize> = idb.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as usize).collect();
        if chosen.iter().any(|x| *x >= g.experts) {
            return Err(e("the router chose an expert past the count"));
        }
        // the entries in expert order (stable: rows ascending within an expert); each entry's place there
        let mut count = vec![0usize; g.experts + 1];
        for x in &chosen {
            count[x + 1] += 1;
        }
        for i in 0..g.experts {
            count[i + 1] += count[i];
        }
        let mut fill = count.clone();
        let mut rows = vec![0i32; n_e];
        let mut place = vec![0i32; n_e];
        for (j, x) in chosen.iter().enumerate() {
            rows[fill[*x]] = (j / g.used) as i32;
            place[j] = fill[*x] as i32;
            fill[*x] += 1;
        }
        let bytes = |v: &[i32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let rowb = self.arena().bytes(n_e * 4)?;
        rowb.write(0, &bytes(&rows))?;
        let placeb = self.arena().bytes(n_e * 4)?;
        placeb.write(0, &bytes(&place))?;
        // both projections on XMX in the silo, a launch each (NS_NC_MOE_XMX=0: one expert at a time, expanded to half, then
        // the GEMM)
        // SAFETY: arithmetic only.
        let xmx = self.moe_xmx.then_some(self.silo).flatten().filter(|s| unsafe {
            (s.moe_gemm_supported)(m.up.ty.code() as c_int, m.up.cols as i64) != 0 && (s.moe_gemm_supported)(m.down.ty.code() as c_int, m.down.cols as i64) != 0
        });
        // SAFETY: arithmetic only.
        let mt = xmx.map_or(0, |s| unsafe { (s.moe_tile_rows)() } as usize);
        let lat16 = self.arena().bytes(t * g.latent * 2)?;
        let xg = self.arena().bytes((n_e + mt) * g.latent * 2)?;
        // SAFETY: the latent rows to half, then each entry's row gathered in expert order.
        unsafe {
            self.op("to half", || (k.to_f16)(self.raw(), lat.fp(), lat16.ptr().cast(), (t * g.latent) as i64))?;
            self.op("gather", || (k.gather_h)(self.raw(), lat16.ptr().cast(), rowb.ptr().cast(), xg.ptr().cast(), n_e as i64, g.latent as i64))?;
        }
        let u16 = self.arena().bytes((n_e + mt) * g.n_ff_exp * 2)?;
        let dn = self.arena().f32(n_e * g.latent)?;
        let staged = self.dev().slots.as_ref().filter(|_| m.up._pin.is_some());
        if let (Some(s), Some(sl)) = (xmx, staged) {
            // experts in pinned host memory: the ones in use brought into VRAM slots a group at a time (one DMA copy an
            // expert's matrix - the products reading host memory in place, a block a lane, ran at a few GB/s), then the
            // group's tiles against the slots
            let (us, ds) = (m.up.stride, m.down.stride);
            let gsz = sl.len / (us + ds);
            let used: Vec<usize> = (0..g.experts).filter(|x| count[x + 1] > count[*x]).collect();
            for grp in used.chunks(gsz.max(1)) {
                let mut tiles = Vec::new();
                for (j, &x) in grp.iter().enumerate() {
                    sl.copy_within(j * us, &m.up.buf, x * us, us)?;
                    sl.copy_within(gsz * us + j * ds, &m.down.buf, x * ds, ds)?;
                    let mut a = count[x];
                    while a < count[x + 1] {
                        let r = (count[x + 1] - a).min(mt);
                        tiles.extend_from_slice(&[j as i32, a as i32, r as i32]);
                        a += r;
                    }
                }
                let nt = tiles.len() / 3;
                let tb = self.arena().bytes(tiles.len() * 4)?;
                tb.write(0, &bytes(&tiles))?;
                // SAFETY: the buffers as named in ncs.h, the experts at their slots (up slots, then down slots).
                unsafe {
                    let dbase = sl.ptr().cast::<u8>().add(gsz * us).cast_const().cast();
                    self.op("experts up xmx (staged)", || (s.moe_gemm)(self.raw(), m.up.ty.code() as c_int, sl.ptr(), us as i64, tb.ptr().cast(), nt as i64,
                                                                       xg.ptr(), g.latent as i64, g.n_ff_exp as i64, std::ptr::null_mut(), u16.ptr(), RELU_CLAMP))?;
                    self.op("experts down xmx (staged)", || (s.moe_gemm)(self.raw(), m.down.ty.code() as c_int, dbase, ds as i64, tb.ptr().cast(), nt as i64,
                                                                         u16.ptr(), g.n_ff_exp as i64, g.latent as i64, dn.fp(), std::ptr::null_mut(),
                                                                         RELU_CLAMP))?;
                }
            }
        } else if let Some(s) = xmx {
            // tiles of at most mt rows of one expert: (expert, first row, rows)
            let mut tiles = Vec::new();
            for x in 0..g.experts {
                let mut a = count[x];
                while a < count[x + 1] {
                    let r = (count[x + 1] - a).min(mt);
                    tiles.extend_from_slice(&[x as i32, a as i32, r as i32]);
                    a += r;
                }
            }
            let nt = tiles.len() / 3;
            let tb = self.arena().bytes(tiles.len() * 4)?;
            tb.write(0, &bytes(&tiles))?;
            let un = if self.profiling() { format!("experts up xmx {}", m.up.ty.name()) } else { String::new() };
            let dname = if self.profiling() { format!("experts down xmx {}", m.down.ty.name()) } else { String::new() };
            // SAFETY: the buffers as named in ncs.h (x padded by a tile's rows); the up's output relu^2 (capped) as half.
            unsafe {
                self.op(&un, || (s.moe_gemm)(self.raw(), m.up.ty.code() as c_int, m.up.buf.ptr(), m.up.stride as i64, tb.ptr().cast(), nt as i64, xg.ptr(),
                                             g.latent as i64, g.n_ff_exp as i64, std::ptr::null_mut(), u16.ptr(), RELU_CLAMP))?;
                self.op(&dname, || (s.moe_gemm)(self.raw(), m.down.ty.code() as c_int, m.down.buf.ptr(), m.down.stride as i64, tb.ptr().cast(), nt as i64,
                                                u16.ptr(), g.n_ff_exp as i64, g.latent as i64, dn.fp(), std::ptr::null_mut(), RELU_CLAMP))?;
            }
        } else {
            let w16 = &self.dev().w16;
            let u = self.arena().f32(n_e * g.n_ff_exp)?;
            // one expert at a time: its matrix expanded to half, then multiplied over its rows while the half copy is warm
            for (stage, mat) in [(0, &m.up), (1, &m.down)] {
                if stage == 1 {
                    // SAFETY: relu^2 of n floats to half.
                    self.op("relu2 f16", || unsafe { (k.relu2c_f16)(self.raw(), u.fp(), u16.ptr().cast(), (n_e * g.n_ff_exp) as i64, RELU_CLAMP) })?;
                }
                let (rows, cols) = (mat.rows, mat.cols);
                for x in 0..g.experts {
                    let (a, b) = (count[x], count[x + 1]);
                    if a == b {
                        continue;
                    }
                    // SAFETY: expert x -> half [rows][cols] in w16; its rows (half) times it into their rows of the output.
                    unsafe {
                        let src = mat.buf.ptr().cast::<u8>().add(x * mat.stride).cast();
                        self.to_half(mat.ty, src, rows * cols, w16.ptr().cast(), if stage == 0 { "expert up f16" } else { "expert down f16" })?;
                        let (xin, out) = if stage == 0 { (xg.ptr().cast::<u16>().add(a * cols), u.fp().add(a * rows)) } else { (u16.ptr().cast::<u16>().add(a * cols), dn.fp().add(a * rows)) };
                        self.op(if stage == 0 { "expert up gemm16" } else { "expert down gemm16" }, || {
                            (k.gemm_f16)(self.raw(), (b - a) as i64, rows as i64, cols as i64, xin, cols as i64, w16.ptr().cast(), out, rows as i64, 0)
                        })?;
                    }
                }
            }
        }
        let mo = self.arena().f32(t * g.latent)?;
        mo.fill(0)?;
        // SAFETY: mo [t, latent], dn [entries, latent] in expert order, row r's entries r * used.. (their places), weights.
        self.op("moe combine", || unsafe {
            (k.moe_combine)(self.raw(), mo.fp(), dn.fp(), self.dev().tp.ptr().cast(), placeb.ptr().cast(), ws.fp(), t as i64, g.latent as i64)
        })?;
        Ok(mo)
    }

    /// One pass of at most a chunk's rows: the last `n_out` rows' logits
    fn pass(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        self.pass_in(s, tokens, n_out, tap, false)
    }

    /// A pass of the tokens at s.pos; `verify`: a verify pass (2+ rows a rollback may cut: the MTP snapshots' rows, or a
    /// copy chain's - its rows through the decode products, DEC at a time past DEC, and its delta-product layers' wide room)
    fn pass_in(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap, verify: bool) -> Result<Vec<Vec<f32>>> {
        let t = tokens.len();
        if t == 0 {
            return Err(e("an empty pass"));
        }
        if t > self.chunk {
            return Err(e(format!("a pass of {t} rows; it takes {}", self.chunk)));
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!("the context is full ({} of {})", s.pos + t, s.max_ctx)));
        }
        // the pictures among the tokens: their rows made on the first GPU (its arena, before the pass takes it)
        if let Some(v) = self.vision.as_ref().filter(|_| tokens.iter().any(|t| crate::vision::is_image(*t))) {
            v.make_rows(&self.devs[0].gpu, &self.devs[0].arena, tokens)?;
        }
        let p0 = s.pos;
        let mut snaps = self.snaps.lock().unwrap();
        let snapping = (2..=self.drafts + 1).contains(&t) && !snaps.layers.is_empty();
        snaps.of = None;
        let mut wide = self.wide.lock().unwrap();
        wide.of = None;
        wide.layers.clear();
        let widening = verify && t >= 2 && !snapping;
        if widening && t > self.echo_rows {
            return Err(e(format!("a verify pass of {t} rows: this load verifies {} at most", self.max_verify())));
        }
        // (the decode products for every row of a wide pass; back to DEC however the pass ends)
        struct Few<'a>(&'a AtomicUsize);
        impl Drop for Few<'_> {
            fn drop(&mut self) {
                self.0.store(DEC, Relaxed);
            }
        }
        let _few = widening.then(|| {
            self.few.store(t.max(DEC), Relaxed);
            Few(&self.few)
        });
        let mut x = None;
        for i in 0..self.devs.len() {
            self.on(i);
            self.devs[i].arena.reset();
            if widening {
                // this GPU's delta-product layers' wide room, first in its arena (the pass rewinds to above it)
                for l in self.devs[i].lb..self.devs[i].le {
                    if let Mix::Gdp(m) = &self.layers[l].mix {
                        let g = &self.g;
                        let a = self.arena();
                        wide.layers.push(WideGdp { pre_s: a.f32(g.gheads * 128 * g.gdv)?, pre_conv: a.f32((g.conv - 1) * g.conv_dim())?, q: a.f32(t * m.q.rows)?,
                                                   k: a.f32(t * m.k.rows)?, v: a.f32(t * m.v.rows)?, eg: a.f32(t * g.gheads)?, beta: a.f32(t * g.updates * g.gheads)? });
                    }
                }
            }
            let xi = match x.take() {
                None => self.embed(tokens)?,
                Some(prev) => self.hop_here(&prev)?,
            };
            x = Some(self.dev_layers(i, s, xi, t, p0, &mut *tap, snapping.then_some(&*snaps), widening.then_some(&wide.layers[..]))?);
        }
        if snapping {
            snaps.of = Some((s.id, p0, t));
        }
        if widening {
            wide.of = Some((s.id, p0, t));
        }
        drop(wide);
        drop(snaps);
        let x = x.ok_or_else(|| e("no GPU"))?;
        let out = self.head(s, tokens, &x, t, p0, n_out.clamp(1, t), tap)?;
        s.pos += t;
        s.last_rows = t;
        if self.gprof.is_some() {
            for i in 0..self.devs.len() {
                self.devs[i].gpu.sync()?;
                self.gdrain(i, !self.decode(t))?;
            }
        }
        Ok(out)
    }

    /// x (rows of another GPU) onto this thread's GPU: a buffer of its arena (the copy waits for both)
    fn hop_here(&self, x: &DevBuf) -> Result<DevBuf> {
        let y = self.arena().bytes(x.len)?;
        let mut st = self.staging.lock().unwrap();
        if st.len() < x.len {
            st.resize(x.len, 0);
        }
        y.copy_from_peer(x, &mut st)?;
        Ok(y)
    }

    /// GPU i's layers over the streams X [t][C][3] (on GPU i, this thread's): X after them. `snaps`: a verify pass's
    /// delta-product snapshots
    #[allow(clippy::too_many_arguments)]
    fn dev_layers(&self, i: usize, s: &Session, xs: DevBuf, t: usize, p0: usize, tap: Tap, snaps: Option<&Snaps>, wide: Option<&[WideGdp]>) -> Result<DevBuf> {
        let (lb, le) = (self.devs[i].lb, self.devs[i].le);
        let mut gi = (0..lb).filter(|l| self.g.mixers[*l] == Mixer::Gdp).count();
        // NS_NC_FORCE=DIR (parity): each layer fed the reference's own input - its streams after the layer before
        // (DIR/l_out-<l-1>.f32 of a dump of this pass's rows), so a layer's output shows its own error alone
        let force = std::env::var("NS_NC_FORCE").ok();
        for l in lb..le {
            let ly = &self.layers[l];
            if let Some(dir) = force.as_ref().filter(|_| l > 0) {
                let path = std::path::Path::new(dir).join(format!("l_out-{}.f32", l - 1));
                let raw = std::fs::read(&path).map_err(|x| e(format!("{}: {x}", path.display())))?;
                if raw.len() != xs.len {
                    return Err(e(format!("{}: {} bytes, the pass's streams {}", path.display(), raw.len(), xs.len)));
                }
                xs.write(0, &raw)?;
            }
            let mark = self.arena().mark();
            let h = self.read(&ly.attn_read, &xs, t)?;
            tap(&format!("attn_norm-{l}"), &h)?;
            // the MoE's routing read, before the mixer writes the streams
            let r = match &ly.ffn {
                Some((_, _, FfnW::Moe(m))) => Some(self.read(m.route_read.as_ref().ok_or_else(|| e("no routing read"))?, &xs, t)?),
                _ => None,
            };
            let out = match (&ly.mix, &s.layers[l]) {
                (Mix::Gdp(m), LState::Gdp { conv, s: ss }) => {
                    let sn = snaps.map(|sp| (&sp.layers[gi].0, &sp.layers[gi].1));
                    let wd = match wide {
                        Some(w) => Some(w.get(gi).ok_or_else(|| e(format!("layer {l}: no wide room")))?),
                        None => None,
                    };
                    gi += 1;
                    self.gdp(m, conv, ss, &h, t, sn, wd)?
                }
                (Mix::Attn(a), LState::Attn(kv)) => self.attention(a, kv, s.stages.get(i).and_then(|x| x.as_ref()), &h, t, p0, &mut *tap, l)?,
                _ => return Err(e(format!("layer {l}: its state and its weights disagree"))),
            };
            tap(&format!("mixer_out-{l}"), &out)?;
            self.write(&ly.attn_write, &xs, &out, t)?;
            if let Some((rd, wr, ffn)) = &ly.ffn {
                let h2 = self.read(rd, &xs, t)?;
                tap(&format!("ffn_inp_norm-{l}"), &h2)?;
                let o = match ffn {
                    FfnW::Dense { up, down } => self.dense(up, down, &h2, t)?,
                    FfnW::Moe(m) => self.moe(m, &h2, r.as_ref().ok_or_else(|| e("no routing read"))?, t, &mut *tap, l)?,
                };
                tap(&format!("ffn_out-{l}"), &o)?;
                self.write(wr, &xs, &o, t)?;
            }
            tap(&format!("l_out-{l}"), &xs)?;
            self.arena().rewind(mark);
        }
        Ok(xs)
    }

    /// After the last GPU's layers (on it): the draft block over the rows (MTP loaded), then the last `n` rows' logits
    /// (n 0: none - a prompt chunk before the last)
    #[allow(clippy::too_many_arguments)]
    fn head(&self, s: &Session, tokens: &[u32], xs: &DevBuf, t: usize, p0: usize, n: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let c = self.g.n_embd;
        let normed = if let Some(ms) = s.mtp.as_ref().filter(|_| self.mtp.is_some()) {
            // every row's normed output (the draft block reads them): the rows kept for a rollback; the draft block over
            // this pass's rows - row i pairs token i with the normed output before it (the pending one, then this pass's)
            let all = self.read(&self.head_read, xs, t)?;
            self.vh.copy_within(0, &all, 0, t.min(self.vh.len / (c * 4)) * c * 4)?;
            // in sub-chunks of MTP_ROWS (a whole 2,048-row chunk at once: smaller ones read the block's experts again and
            // cost pp); its caches are proposals only, the trunk's rows are unchanged
            for a in (0..t).step_by(MTP_ROWS) {
                let b = (a + MTP_ROWS).min(t);
                let mark = self.arena().mark();
                let hs = self.arena().f32((b - a) * c)?;
                if a == 0 {
                    hs.copy_within(0, &ms.pending, 0, c * 4)?;
                    if b > 1 {
                        hs.copy_within(c * 4, &all, 0, (b - 1) * c * 4)?;
                    }
                } else {
                    hs.copy_within(0, &all, (a - 1) * c * 4, (b - a) * c * 4)?;
                }
                self.mtp_rows(ms, s.stages.last().and_then(|x| x.as_ref()), &tokens[a..b], &hs, p0 + a, false)?;
                self.arena().rewind(mark);
            }
            ms.pending.copy_within(0, &all, (t - 1) * c * 4, c * 4)?;
            if n == 0 {
                return Ok(Vec::new());
            }
            all.view((t - n) * c * 4, n * c * 4)?
        } else {
            if n == 0 {
                return Ok(Vec::new());
            }
            let last = xs.view((t - n) * c * 3 * 4, n * c * 3 * 4)?;
            self.read(&self.head_read, &last, n)?
        };
        tap("result_norm", &normed)?;
        let logits = self.arena().f32(n * self.output.rows)?;
        self.matmul(&self.output, &normed, None, n, &logits)?;
        tap("result_output", &logits)?;
        let all = logits.to_f32()?;
        Ok(all.chunks(self.output.rows).map(|c| c.to_vec()).collect())
    }

    /// The draft block over `tokens` at positions p0.. (row i: token i with the trunk's normed output hs[i]): its caches
    /// written there; with `head`, the last row's likeliest token (its logits' argmax on the GPU; its normed output kept
    /// for a chained draft). llama.cpp's build_mtp: x = eh_proj(enorm(embed) | hnorm(h)); r = x + attn(attn_norm(x));
    /// out = r + moe(ffn_norm(r), routed on pre_exp_norm(x)); shared_head_norm(out)
    fn mtp_rows(&self, ms: &MtpState, stage: Option<&Stage>, tokens: &[u32], hs: &DevBuf, p0: usize, head: bool) -> Result<Option<u32>> {
        let Some(m) = &self.mtp else { return Ok(None) };
        let g = &self.g;
        let (t, ne) = (tokens.len(), g.n_embd);
        // (what a step needs only for the next is handed back to the arena after it: a prompt chunk's rows fit in what a
        // trunk layer takes)
        let x = self.arena().f32(t * ne)?;
        let r = self.arena().f32(t * ne)?;
        let mark = self.arena().mark();
        let emb = self.embed_rows(tokens)?;
        let en = self.arena().f32(t * ne)?;
        self.rms(&emb, &m.enorm, &en, t, ne)?;
        let hn = self.arena().f32(t * ne)?;
        self.rms(hs, &m.hnorm, &hn, t, ne)?;
        // eh_proj . [en | hn] = W_e . en + W_h . hn
        self.matmul(&m.eh_e, &en, None, t, &x)?;
        let tmp = self.arena().f32(t * ne)?;
        self.matmul(&m.eh_h, &hn, None, t, &tmp)?;
        self.add(&x, &tmp, t * ne)?;
        self.arena().rewind(mark);
        let h = self.arena().f32(t * ne)?;
        self.rms(&x, &m.attn_norm, &h, t, ne)?;
        let att = self.attention(&m.attn, &ms.kv, stage, &h, t, p0, &mut |_, _| Ok(()), g.layers)?;
        r.copy_within(0, &x, 0, t * ne * 4)?;
        self.add(&r, &att, t * ne)?;
        self.arena().rewind(mark);
        let cur = self.arena().f32(t * ne)?;
        self.rms(&r, &m.ffn_norm, &cur, t, ne)?;
        let routed = match &m.pre_exp_norm {
            Some(w) => {
                let y = self.arena().f32(t * ne)?;
                self.rms(&x, w, &y, t, ne)?;
                y
            }
            None => cur.view(0, t * ne * 4)?,
        };
        let mut none = |_: &str, _: &DevBuf| -> Result<()> { Ok(()) };
        let out = self.moe(&m.moe, &cur, &routed, t, &mut none, g.layers)?;
        self.add(&r, &out, t * ne)?;
        if !head {
            return Ok(None);
        }
        let last = r.view((t - 1) * ne * 4, ne * 4)?;
        self.rms(&last, &m.head_norm, &ms.chain, 1, ne)?;
        let logits = self.arena().f32(self.output.rows)?;
        self.matmul(&self.output, &ms.chain, None, 1, &logits)?;
        let best = self.arena().bytes(4)?;
        // SAFETY: logits [1, vocab] float32 -> its argmax (one int32).
        self.op("argmax", || unsafe { (self.k.argmax)(self.raw(), logits.fp(), 1, self.output.rows as i64, best.ptr().cast()) })?;
        let mut b = [0u8; 4];
        best.read(0, &mut b)?;
        Ok(Some(u32::from_le_bytes(b)))
    }

    /// Drafts for the positions after `tail` (committed at s.pos, not fed): the draft block on (the last fed position's
    /// normed output, tail), then chained on its own normed output and each draft
    fn draft_in(&self, s: &Session, tail: u32) -> Result<Vec<u32>> {
        let Some(ms) = &s.mtp else { return Ok(Vec::new()) };
        let k = self.drafts.min(s.max_ctx.saturating_sub(s.pos + 1));
        let mut out = Vec::with_capacity(k);
        let mut tok = tail;
        // the draft block is on the last GPU
        self.on(self.devs.len() - 1);
        for i in 0..k {
            self.arena().reset();
            let hs = if i == 0 { &ms.pending } else { &ms.chain };
            let Some(t) = self.mtp_rows(ms, s.stages.last().and_then(|x| x.as_ref()), &[tok], hs, s.pos + i, true)? else { break };
            tok = t;
            out.push(tok);
        }
        Ok(out)
    }

    /// Back to the first `keep` rows of the session's last pass: its delta-product states from the pass's snapshots (or,
    /// after a wide pass, from the states before it and its rows again), the attention caches and the draft block's caches
    /// simply rewritten later
    fn rollback_in(&self, s: &mut Session, keep: usize) -> Result<()> {
        if keep == s.last_rows {
            return Ok(());
        }
        let mut wide = self.wide.lock().unwrap();
        if let Some((id, p0, rows)) = wide.of {
            if id != s.id || p0 + rows != s.pos || keep == 0 || keep >= rows {
                return Err(e(format!("nemochonk: a rollback to {keep} of a wide pass of {rows} rows at {p0} (session {id}); this session is at {}", s.pos)));
            }
            let g = &self.g;
            let (cd, k) = (g.conv_dim(), self.k);
            let mut gi = 0;
            for (l, st) in s.layers.iter().enumerate() {
                let (LState::Gdp { conv, s: ss }, Mix::Gdp(m)) = (st, &self.layers[l].mix) else { continue };
                let w = wide.layers.get(gi).ok_or_else(|| e("nemochonk: a wide rollback without its room"))?;
                gi += 1;
                self.on(self.layer_dev[l]);
                conv.copy_within(0, &w.pre_conv, 0, conv.len)?;
                ss.copy_within(0, &w.pre_s, 0, ss.len)?;
                let mark = self.arena().mark();
                let co = self.arena().f32(keep * cd)?;
                let o = self.arena().f32(keep * g.gheads * g.gdv)?;
                let (ki, hh) = (keep as i64, g.gheads as i64);
                let null = std::ptr::null_mut::<f32>();
                // SAFETY: the pass's first `keep` rows of conv inputs and gates (its wide room), the session's state, scratch
                // of `keep` rows; the kernels and order of the pass (gdp)
                unsafe {
                    self.op("gdp conv (rollback)", || (k.gdp_conv)(self.raw(), w.q.fp(), w.k.fp(), w.v.fp(), m.q.rows as i64, m.k.rows as i64, m.v.rows as i64, conv.fp(),
                                                                  m.conv_w.fp(), co.fp(), ki, g.conv as c_int, null))?;
                    self.op("l2 norm (rollback)", || (k.l2_rows)(self.raw(), co.fp(), ki, cd as i64, ((1 + g.updates) * g.gheads) as i64, 1e-6))?;
                    self.op("gdp scan (rollback)", || (k.gdp_scan)(self.raw(), co.fp(), cd as i64, w.eg.fp(), w.beta.fp(), ss.fp(), o.fp(), ki, hh, g.updates as i64,
                                                                  g.gdv as i64, null))?;
                }
                self.arena().rewind(mark);
            }
            if let Some(ms) = &s.mtp {
                ms.pending.copy_within(0, &self.vh, (keep - 1) * g.n_embd * 4, g.n_embd * 4)?;
            }
            wide.of = None;
            s.pos = p0 + keep;
            s.last_rows = keep;
            return Ok(());
        }
        drop(wide);
        let mut snaps = self.snaps.lock().unwrap();
        let Some((id, p0, rows)) = snaps.of else {
            return Err(e("nemochonk: a rollback needs the last pass's snapshots (a verify pass of 2 ..= drafts + 1 rows, drafts on)"));
        };
        if id != s.id || p0 + rows != s.pos || keep == 0 || keep >= rows {
            return Err(e(format!("nemochonk: a rollback to {keep} of a pass of {rows} rows at {p0} (session {id}); this session is at {}", s.pos)));
        }
        let g = &self.g;
        let (cb, sb) = ((g.conv - 1) * g.conv_dim() * 4, g.gheads * 128 * g.gdv * 4);
        let mut gi = 0;
        for st in &s.layers {
            if let LState::Gdp { conv, s: ss } = st {
                let (cs, sn) = &snaps.layers[gi];
                conv.copy_within(0, cs, (keep - 1) * cb, cb)?;
                ss.copy_within(0, sn, (keep - 1) * sb, sb)?;
                gi += 1;
            }
        }
        if let Some(ms) = &s.mtp {
            ms.pending.copy_within(0, &self.vh, (keep - 1) * g.n_embd * 4, g.n_embd * 4)?;
        }
        snaps.of = None;
        s.pos = p0 + keep;
        s.last_rows = keep;
        Ok(())
    }

    /// A prompt of several chunks over several GPUs as a pipeline: a thread a GPU, each taking the chunks in turn through
    /// its layers and handing them on (nemotronh's). The last chunk's logits; `stop` is asked before each chunk the first
    /// GPU starts
    fn feed_pipelined(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync)) -> Result<(usize, Vec<f32>)> {
        use std::sync::mpsc;
        let n = self.devs.len();
        let p_start = s.pos;
        let chunks: Vec<&[u32]> = tokens.chunks(self.chunk).collect();
        self.snaps.lock().unwrap().of = None;
        self.wide.lock().unwrap().of = None;
        // the pictures among the tokens: their rows made on the first GPU before its thread takes its arena
        if let Some(v) = self.vision.as_ref().filter(|_| tokens.iter().any(|t| crate::vision::is_image(*t))) {
            v.make_rows(&self.devs[0].gpu, &self.devs[0].arena, tokens)?;
        }
        let sess: &Session = s;
        let (fed, logits) = std::thread::scope(|sc| -> Result<(usize, Vec<f32>)> {
            let mut senders: Vec<mpsc::SyncSender<(usize, DevBuf)>> = Vec::new();
            let mut receivers: Vec<Option<mpsc::Receiver<(usize, DevBuf)>>> = vec![None];
            let mut acks_tx: Vec<mpsc::SyncSender<()>> = Vec::new();
            let mut acks_rx: Vec<Option<mpsc::Receiver<()>>> = Vec::new();
            for _ in 1..n {
                let (tx, rx) = mpsc::sync_channel(0);
                senders.push(tx);
                receivers.push(Some(rx));
                let (atx, arx) = mpsc::sync_channel(1);
                acks_tx.push(atx);
                acks_rx.push(Some(arx));
            }
            let mut handles = Vec::with_capacity(n);
            for i in 0..n {
                let rx = receivers[i].take();
                let tx = if i + 1 < n { Some(senders[i].clone()) } else { None };
                let ack_back = if i > 0 { Some(acks_tx[i - 1].clone()) } else { None };
                let ack_in = if i + 1 < n { acks_rx[i].take() } else { None };
                let chunks = &chunks;
                handles.push(sc.spawn(move || -> Result<(usize, Vec<f32>)> {
                    self.on(i);
                    let mut fed = 0;
                    let mut last = Vec::new();
                    let mut none = |_: &str, _: &DevBuf| -> Result<()> { Ok(()) };
                    let mut c = 0;
                    loop {
                        let (ci, x) = match &rx {
                            None => {
                                if c >= chunks.len() || (fed > 0 && stop(fed)) {
                                    break;
                                }
                                self.dev().arena.reset();
                                let x = self.embed(chunks[c])?;
                                c += 1;
                                (c - 1, x)
                            }
                            Some(rx) => {
                                let Ok((ci, prev)) = rx.recv() else { break };
                                self.dev().arena.reset();
                                let x = self.hop_here(&prev)?;
                                drop(prev);
                                if let Some(a) = &ack_back {
                                    let _ = a.send(());
                                }
                                (ci, x)
                            }
                        };
                        let toks = chunks[ci];
                        let p0 = p_start + ci * self.chunk;
                        let x = self.dev_layers(i, sess, x, toks.len(), p0, &mut none, None, None)?;
                        fed += toks.len();
                        if self.gprof.is_some() {
                            self.dev().gpu.sync()?;
                            self.gdrain(i, true)?;
                        }
                        match (&tx, &ack_in) {
                            (Some(tx), Some(ack)) => {
                                if tx.send((ci, x)).is_err() {
                                    break;
                                }
                                if ack.recv().is_err() {
                                    break;
                                }
                            }
                            _ => {
                                let want = if ci + 1 == chunks.len() { 1 } else { 0 };
                                last = self.head(sess, toks, &x, toks.len(), p0, want, &mut none)?.pop().unwrap_or_default();
                            }
                        }
                    }
                    Ok((fed, last))
                }));
            }
            drop(senders);
            drop(acks_tx);
            let mut out = (0, Vec::new());
            let mut err = None;
            for (i, h) in handles.into_iter().enumerate() {
                match h.join().map_err(|_| e("a pipeline stage panicked")) {
                    Ok(Ok(r)) => {
                        if i + 1 == n {
                            out = r;
                        }
                    }
                    Ok(Err(x)) | Err(x) => {
                        err.get_or_insert(x);
                    }
                }
            }
            match err {
                Some(x) => Err(x),
                None => Ok(out),
            }
        })?;
        s.pos = p_start + fed;
        s.last_rows = 0;
        Ok((fed, logits))
    }

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let g = &self.g;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let mode = kv_mode();
        let nd = self.devs.len();
        // per GPU: its attention caches, the positions of them in VRAM (max_ctx: all), the stage's rows (host tier)
        let mut plan: Vec<(usize, usize, usize)> = Vec::with_capacity(nd);
        let mut pinned = 0u64;
        for (i, d) in self.devs.iter().enumerate() {
            let na = (d.lb..d.le).filter(|l| g.mixers[*l] == Mixer::Attn).count() + usize::from(i + 1 == nd && self.mtp.is_some());
            let gdp: u64 = (d.lb..d.le).filter(|l| g.mixers[*l] == Mixer::Gdp).count() as u64 * g.gdp_state_bytes() as u64;
            let rows = self.kv_rows;
            let full = (max_ctx * rows.all() * na) as u64 + gdp;
            let (total, free) = d.gpu.memory()?;
            let free = free.unwrap_or(total);
            // the long session (more than half the tokens the load was told of) in VRAM whole only when the server's
            // other sessions still fit beside it - else one that just fits leaves the next nothing (the Q4_K_M 700K card
            // with tq8 caches: the 32K session found 1.50 GiB on the B65 and was refused). Equal sessions (131072 x 2)
            // and the short ones are planned as before
            let others = self.kv_total.checked_sub(max_ctx).filter(|o| *o > 0 && max_ctx > *o)
                .map_or(0, |o| kv_reserve(Some(o), na * rows.all(), gdp));
            let fits = full + SPARE + others <= free;
            let tier = na > 0 && (mode == KvMode::Host || (mode == KvMode::Auto && !fits));
            if !tier {
                if !fits {
                    return Err(e(format!("a session of {max_ctx} tokens needs {:.2} GiB on {}; {:.2} GiB are free (1.5 GiB kept spare{})", gib(full), d.gpu.name,
                                         gib(free), if mode == KvMode::Dev { "; NS_NC_KV=dev" } else { "" })));
                }
                plan.push((na, max_ctx, 0));
                continue;
            }
            // two tiers: the indexer's keys, the states, the stage, the reserve for another session; the rest VRAM tier
            let kvb = rows.k + rows.v;
            let srows = stage_rows().max(g.top_k);
            let fixed = (max_ctx * rows.i * na) as u64 + gdp + (srows * kvb + max_ctx * 4 + srows * 4) as u64 + kv_reserve(self.kv_total.checked_sub(max_ctx).filter(|_| self.kv_total > 0), na * rows.all(), gdp) + SPARE;
            let Some(dev) = tier_cells(free, fixed, (na * kvb) as u64, kv_dev_cells(), max_ctx, g.top_k.max(DEC)) else {
                return Err(e(format!("a session of {max_ctx} tokens: {} has no room for {} positions' keys and values in VRAM beside the indexer's keys \
                                      and the stage ({:.2} GiB free)", d.gpu.name, g.top_k, gib(free))));
            };
            if dev == max_ctx && mode != KvMode::Host {
                plan.push((na, max_ctx, 0));
                continue;
            }
            pinned += ((max_ctx - dev) * kvb * na) as u64;
            plan.push((na, dev, srows.min(max_ctx - dev).max(g.top_k)));
        }
        if pinned > 0 {
            let avail = mem_available();
            if pinned + (8u64 << 30) > avail {
                return Err(e(format!("a session of {max_ctx} tokens would pin {:.1} GiB of host memory for its keys and values; MemAvailable is {:.1} GiB and \
                                      8 GiB must stay free", gib(pinned), gib(avail))));
            }
        }
        let rows = self.kv_rows;
        let kv = |gpu: &Arc<Gpu>, dev: usize| -> Result<Kv> {
            let host = if dev < max_ctx {
                let (nk, nv) = ((max_ctx - dev) * rows.k, (max_ctx - dev) * rows.v);
                let (pk, pv) = (HostBuf::new(gpu, nk)?, HostBuf::new(gpu, nv)?);
                Some(HostKv { k: pk.device_view(0, nk)?, v: pv.device_view(0, nv)?, _pk: pk, _pv: pv })
            } else {
                None
            };
            Ok(Kv { k: DevBuf::new(gpu, dev * rows.k)?, v: DevBuf::new(gpu, dev * rows.v)?, ik: DevBuf::new(gpu, max_ctx * rows.i)?, dev, host, rows })
        };
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let di = self.layer_dev[l];
            let gpu = &self.devs[di].gpu;
            layers.push(match g.mixers[l] {
                Mixer::Attn => LState::Attn(kv(gpu, plan[di].1)?),
                Mixer::Gdp => {
                    let conv = DevBuf::f32(gpu, (g.conv - 1) * g.conv_dim())?;
                    let s = DevBuf::f32(gpu, g.gheads * 128 * g.gdv)?;
                    conv.fill(0)?;
                    s.fill(0)?;
                    LState::Gdp { conv, s }
                }
            });
        }
        let mtp = match &self.mtp {
            Some(_) => {
                let gpu = &self.devs[nd - 1].gpu;
                let ms = MtpState { kv: kv(gpu, plan[nd - 1].1)?, pending: DevBuf::f32(gpu, g.n_embd)?, chain: DevBuf::f32(gpu, g.n_embd)? };
                ms.pending.fill(0)?;
                Some(ms)
            }
            None => None,
        };
        let mut stages = Vec::with_capacity(nd);
        for (d, &(na, dev, srows)) in self.devs.iter().zip(&plan) {
            if dev >= max_ctx {
                stages.push(None);
                continue;
            }
            stages.push(Some(Stage { k: DevBuf::new(&d.gpu, srows * rows.k)?, v: DevBuf::new(&d.gpu, srows * rows.v)?, slots: DevBuf::new(&d.gpu, (max_ctx - dev) * 4)?,
                                     list: DevBuf::new(&d.gpu, srows * 4)?, count: DevBuf::new(&d.gpu, 4)?, rows: srows }));
            let free = d.gpu.memory().ok().and_then(|(_, f)| f).map_or(String::new(), |f| format!(", {:.2} GiB free", gib(f)));
            eprintln!("[nemochonk: a {max_ctx}-token session on {}: {na} attention caches' first {dev} positions in VRAM, {} in pinned host memory ({:.2} GiB), a \
                       stage of {srows} rows{free}]", d.gpu.name, max_ctx - dev, gib(((max_ctx - dev) * (rows.k + rows.v) * na) as u64));
        }
        let id = self.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Session { pos: 0, max_ctx, layers, last_rows: 0, id, mtp, stages })
    }

    pub fn reset_session(&self, s: &mut Session) -> Result<()> {
        for st in &s.layers {
            if let LState::Gdp { conv, s } = st {
                conv.fill(0)?;
                s.fill(0)?;
            }
        }
        if let Some(ms) = &s.mtp {
            ms.pending.fill(0)?;
        }
        s.pos = 0;
        s.last_rows = 0;
        Ok(())
    }

    pub fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        let g = &self.g;
        for (d, s) in dst.layers.iter().zip(&src.layers) {
            match (d, s) {
                (LState::Attn(dk), LState::Attn(sk)) => dk.copy_from(sk, src.pos)?,
                (LState::Gdp { conv: dc, s: ds }, LState::Gdp { conv: sc, s: ss }) => {
                    dc.copy_within(0, sc, 0, sc.len)?;
                    ds.copy_within(0, ss, 0, ss.len)?;
                }
                _ => return Err(e("sessions of other shapes")),
            }
        }
        if let (Some(d), Some(sm)) = (&dst.mtp, &src.mtp) {
            d.kv.copy_from(&sm.kv, src.pos)?;
            d.pending.copy_within(0, &sm.pending, 0, g.n_embd * 4)?;
        }
        dst.pos = src.pos;
        dst.last_rows = 0;
        Ok(())
    }

    pub fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        // several chunks over several GPUs: the pipeline (NS_NC_PIPELINE=0: chunk after chunk)
        if self.devs.len() > 1 && tokens.len() > self.chunk && std::env::var("NS_NC_PIPELINE").map_or(true, |v| v != "0") {
            if s.pos + tokens.len() > s.max_ctx {
                return Err(e(format!("the context is full ({} of {})", s.pos + tokens.len(), s.max_ctx)));
            }
            let _w = self.work.lock().unwrap();
            return self.feed_pipelined(s, tokens, stop);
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

    /// A pass of the tokens with the last `n_out` rows' logits: a verify pass (a rollback may cut it) of 2 ..= max_verify rows
    pub fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        let verify = (2..=self.max_verify()).contains(&tokens.len());
        self.pass_in(s, tokens, n_out, tap, verify)
    }

    pub fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let _w = self.work.lock().unwrap();
        self.rollback_in(s, keep)
    }

    pub fn has_draft(&self) -> bool {
        self.drafts > 0
    }

    /// The most rows a verify pass has: a copy chain's (NS_NC_ECHO_ROWS) or the MTP block's (its snapshots + 1)
    pub fn max_verify(&self) -> usize {
        (self.drafts + 1).max(self.echo_rows)
    }

    pub fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(s, &[*t], 1, &mut *tap)?.pop().unwrap_or_default());
        }
        Ok(out)
    }

    /// The next committed token(s). With drafts - the MTP block's, or a copy chain from the conversation (NS_NC_ECHO) when
    /// the planner expects it to keep more tokens a millisecond - [token, drafts] in one pass, each row's token drawn as
    /// plain sampling would draw it, the drafts kept while they match (what is committed is distributed as without drafts)
    pub fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let _w = self.work.lock().unwrap();
        let drafting = d.mtp && self.drafts > 0 && s.mtp.is_some();
        // copy drafts: the chain planned at the last step's end (the MTP block then drafted nothing), else now
        if !d.planned && d.next.is_some() && d.logits.is_none() {
            d.copy = self.plan_copy(s, d);
        }
        d.planned = false;
        let copy = d.copy.take().filter(|c| !c.is_empty() && s.pos + 1 + c.len() <= s.max_ctx);
        let step0 = Instant::now();
        let (p0, chain, fed) = (s.pos, std::mem::take(&mut d.chain), d.logits.is_none());
        let mut rows_n = 1;
        let out = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => vec![smp.sample(&l)],
            (None, Some(x)) => {
                let mut rows = vec![x];
                match &copy {
                    Some(c) => rows.extend_from_slice(c),
                    None if drafting => rows.extend(d.drafts.iter().take(s.max_ctx.saturating_sub(s.pos + 1))),
                    None => {}
                }
                d.drafts.clear();
                rows_n = rows.len();
                let logits = self.pass_in(s, &rows, rows.len(), tap, rows.len() >= 2)?;
                let mut out = Vec::with_capacity(rows.len());
                for (i, l) in logits.iter().enumerate() {
                    let y = smp.sample(l);
                    out.push(y);
                    if i + 1 < rows.len() {
                        d.drafted += 1;
                        if y == rows[i + 1] {
                            d.accepted += 1;
                            continue;
                        }
                    }
                    break;
                }
                if copy.is_some() {
                    let mut n = self.echo_count.lock().unwrap();
                    n.0 += 1;
                    n.1 += rows.len() as u64 - 1;
                    n.2 += out.len() as u64 - 1;
                }
                if out.len() < rows.len() {
                    self.rollback_in(s, out.len())?;
                }
                out
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        let tail = *out.last().ok_or_else(|| e("no token"))?;
        d.next = Some(tail);
        // the planner's measurements (the step's pass) and the echo's record: this step's chain against what it committed;
        // then the next step's plan, before the MTP block drafts for it (a copy chain goes instead of its drafts)
        let ms = step0.elapsed().as_secs_f64() * 1e3;
        if let Some(ec) = d.echo.as_mut() {
            ec.extend(&out);
        }
        if d.echo.is_some() && self.echo_rows >= 2 {
            if fed {
                d.plan.record(&chain, &out);
                d.plan.note(copy.is_some(), rows_n, out.len(), ms);
                if copy.is_some() {
                    d.plan.note_copy(d.copy_exp, out.len());
                }
                if let Some(f) = &self.steplog {
                    use std::io::Write;
                    let kind = if copy.is_some() { "copy" } else if rows_n > 1 { "mtp" } else { "plain" };
                    let _ = writeln!(f.lock().unwrap(), "{p0} {kind} rows={rows_n} kept={} ms={ms:.2} trust={:.2}", out.len(), d.plan.trust());
                }
            }
            d.copy = self.plan_copy(s, d);
            d.planned = true;
        }
        if drafting && d.copy.is_none() {
            let t0 = Instant::now();
            d.drafts = self.draft_in(s, tail)?;
            if d.echo.is_some() {
                d.plan.note_draft(t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        Ok(out)
    }

    /// The copy chain for the next step of `d` (None: the MTP block's drafts or plain decode), the echo's chain kept for the
    /// record. Only a chain whose first guess may pass the planner's gate is asked to its full length (the record reads
    /// as many guesses as a step commits: one, or the MTP block's rows)
    fn plan_copy(&self, s: &Session, d: &mut Decoder) -> Option<Vec<u32>> {
        d.chain.clear();
        if self.echo_rows < 2 {
            return None;
        }
        let ec = d.echo.as_ref()?;
        let room = s.max_ctx.saturating_sub(s.pos + 1);
        let depth = (self.echo_rows - 1).min(room);
        if depth == 0 {
            return None;
        }
        let drafting = d.mtp && self.drafts > 0 && s.mtp.is_some();
        let first = ec.chain(1);
        let want = match self.echo_fix {
            Some(_) => depth,
            None if first.first().is_some_and(|v| d.plan.may_open(v)) => depth.min(d.plan.reach()),
            None => depth.min(1 + if drafting { self.drafts } else { 0 }),
        };
        // (asked a guess at a time while the chain may still be cut further on: past a reach of CHAIN_REACH the guesses add little,
        // and a text that only resembles its context - thinking over a file - asked every guess of every step costs time)
        let mut ch = first;
        if want > ch.len() && !ch.is_empty() && self.echo_fix.is_none() {
            let trust = d.plan.trust();
            let mut reach = ch.iter().map(|v| (crate::echo::chance(v) as f64 * trust).min(1.0)).product::<f64>();
            let mut branch: Vec<u32> = ch.iter().map(|v| v.tok).collect();
            while ch.len() < want && reach >= CHAIN_REACH {
                let Some(v) = ec.ask(&branch) else { break };
                reach *= (crate::echo::chance(&v) as f64 * trust).min(1.0);
                branch.push(v.tok);
                ch.push(v);
            }
        } else if want > ch.len() && !ch.is_empty() {
            ch = ec.chain(want);
        }
        // (a chain stops before a picture's unit or an id past the vocabulary: the conversation holds the prompt's ids)
        if let Some(cut) = ch.iter().position(|v| crate::vision::is_image(v.tok) || v.tok as usize >= self.g.vocab) {
            ch.truncate(cut);
        }
        // NS_NC_ECHO_FIX=N: every chain of at least N - 1 guesses verified at N rows (a timing aid)
        let k = match self.echo_fix {
            Some(fix) => if ch.len() + 1 >= fix { fix - 1 } else { 0 },
            None => d.plan.cut(&ch, depth, drafting),
        };
        let pick = (k > 0).then(|| ch[..k].iter().map(|v| v.tok).collect());
        d.copy_exp = d.plan.expect(&ch, k);
        d.chain = ch;
        pick
    }

    /// Copy drafts' figures: steps, guesses verified, kept (NS_NC_ECHO)
    pub fn copy_counts(&self) -> (u64, u64, u64) {
        *self.echo_count.lock().unwrap()
    }

    pub fn save(&self, s: &Session) -> Result<Checkpoint> {
        let g = &self.g;
        let mut bufs = Vec::new();
        for st in &s.layers {
            match st {
                LState::Attn(kv) => bufs.extend(kv.read(s.pos)?),
                LState::Gdp { conv, s: ss } => {
                    for c in [conv, ss] {
                        let mut b = vec![0u8; c.len];
                        c.read(0, &mut b)?;
                        bufs.push(b);
                    }
                }
            }
        }
        if let Some(ms) = &s.mtp {
            bufs.extend(ms.kv.read(s.pos)?);
            let mut b = vec![0u8; g.n_embd * 4];
            ms.pending.read(0, &mut b)?;
            bufs.push(b);
        }
        let bytes = bufs.iter().map(|b| b.len()).sum();
        Ok(Checkpoint { pos: s.pos, bufs, bytes })
    }

    pub fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        let mut it = ck.bufs.iter();
        for st in &s.layers {
            match st {
                LState::Attn(kv) => restore_kv(kv, &mut it, ck.pos, "a short checkpoint")?,
                LState::Gdp { conv, s: ss } => {
                    for c in [conv, ss] {
                        let b = it.next().ok_or_else(|| e("a short checkpoint"))?;
                        if b.len() != c.len {
                            return Err(e("a checkpoint of another shape"));
                        }
                        c.write(0, b)?;
                    }
                }
            }
        }
        if let Some(ms) = &s.mtp {
            restore_kv(&ms.kv, &mut it, ck.pos, "a checkpoint without the draft block's caches")?;
            let b = it.next().ok_or_else(|| e("a checkpoint without the draft block's state"))?;
            ms.pending.write(0, b)?;
        }
        s.pos = ck.pos;
        s.last_rows = 0;
        Ok(())
    }

    pub fn gpu_info(&self) -> Vec<GpuInfo> {
        self.devs
            .iter()
            .map(|d| {
                let (total, free) = d.gpu.memory().unwrap_or((0, None));
                GpuInfo { index: d.gpu.index, name: d.gpu.name.clone(), pci: d.gpu.pci.clone(), total, free, layers: (d.lb as u64, d.le as u64), expert_slots: 0,
                          host_slots: 0 }
            })
            .collect()
    }
}

/// A checkpoint's keys, values and indexer keys (the next three buffers) into an attention cache
fn restore_kv<'a>(kv: &Kv, it: &mut impl Iterator<Item = &'a Vec<u8>>, pos: usize, short: &str) -> Result<()> {
    for which in 0..3 {
        let b = it.next().ok_or_else(|| e(short))?;
        if b.len() != pos * kv.row(which) {
            return Err(e("a checkpoint of another shape"));
        }
        if which == 2 {
            kv.ik.write(0, b)?;
        } else {
            kv.write(which, b)?;
        }
    }
    Ok(())
}

/// An attention layer (blk.l) with its indexer onto the GPU
fn load_attn(f: &Gguf, gpu: &Arc<Gpu>, k: &ffi::Api, g: &Geometry, l: usize, loaded: &std::cell::Cell<u64>) -> Result<Attn> {
    let w = |s: &str| format!("blk.{l}.{s}.weight");
    let read = |name: &str| -> Result<Mat> { vec_mat(f, gpu, k, name, loaded) };
    let idx = Indexer {
        q_norm: read(&w("indexer.q_norm"))?.buf,
        q_norm_b: read(&format!("blk.{l}.indexer.q_norm.bias"))?.buf,
        k_norm: read(&w("indexer.k_norm"))?.buf,
        k_norm_b: read(&format!("blk.{l}.indexer.k_norm.bias"))?.buf,
        q_b: read(&w("indexer.attn_q_b"))?,
        k: read(&w("indexer.attn_k"))?,
        proj: read(&w("indexer.proj"))?,
    };
    let a = Attn { q: read(&w("attn_q"))?, k: read(&w("attn_k"))?, v: read(&w("attn_v"))?, o: read(&w("attn_output"))?, idx };
    if a.q.rows != g.heads * g.head || a.k.rows != g.head || a.v.rows != g.head || a.idx.q_b.rows != g.idx_heads * g.idx_head || a.idx.k.rows != g.idx_head
        || a.idx.proj.rows != g.idx_heads {
        return Err(e(format!("layer {l}: attention projections of {} / {} / {} rows, indexer {} / {} / {}", a.q.rows, a.k.rows, a.v.rows, a.idx.q_b.rows,
                             a.idx.k.rows, a.idx.proj.rows)));
    }
    Ok(a)
}

/// A latent-MoE layer (blk.l) onto the GPU: the router, its bias, the latent projections and norm, the experts, the
/// shared expert; `route_read` the trunk's read of the streams its routing takes
#[allow(clippy::too_many_arguments)]
fn load_moe(f: &Gguf, gpu: &Arc<Gpu>, k: &ffi::Api, g: &Geometry, l: usize, route_read: Option<Read>, host: bool, loaded: &std::cell::Cell<u64>) -> Result<Moe> {
    let w = |s: &str| format!("blk.{l}.{s}.weight");
    let read = |name: &str| -> Result<Mat> { vec_mat(f, gpu, k, name, loaded) };
    let m = Moe {
        route_read,
        router: read(&w("ffn_gate_inp"))?,
        bias: read(&format!("blk.{l}.exp_probs_b.bias"))?.buf,
        to_latent: read(&w("ffn_latent_down"))?,
        from_latent: read(&w("ffn_latent_up"))?,
        routed_norm: read(&w("ffn_routed_norm"))?.buf,
        up: experts(f, gpu, &w("ffn_up_exps"), host, loaded)?,
        down: experts(f, gpu, &w("ffn_down_exps"), host, loaded)?,
        sh_up: read(&w("ffn_up_shexp"))?,
        sh_down: read(&w("ffn_down_shexp"))?,
    };
    if m.router.rows != g.experts || m.router.ty != GType::F32 || m.up.rows != g.n_ff_exp || m.up.cols != g.latent || m.down.rows != g.latent
        || m.down.cols != g.n_ff_exp {
        return Err(e(format!("layer {l}: the experts' shapes ({} x {} up, {} x {} down, a router of {} {}) are not the metadata's", m.up.rows, m.up.cols,
                             m.down.rows, m.down.cols, m.router.rows, m.router.ty.name())));
    }
    Ok(m)
}

/// A tensor's shape (outermost first) without its outer dimensions of 1 (the aimlapi file writes every tensor as 4-D,
/// ggml's ne padded with ones)
fn dims(t: &Tensor) -> Vec<u64> {
    let first = t.shape.iter().position(|d| *d != 1).unwrap_or(t.shape.len().saturating_sub(1));
    t.shape[first..].to_vec()
}

/// A tensor read onto the GPU: its blocks, or float32 for F32 / F16 / BF16
fn vec_mat(f: &Gguf, gpu: &Arc<Gpu>, k: &ffi::Api, name: &str, loaded: &std::cell::Cell<u64>) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("no {name}")))?;
    // outermost first: [rows (outputs), cols (inputs)]; a vector is one row
    let d = dims(t);
    let (rows, cols) = match d.len() {
        1 => (1, d[0] as usize),
        _ => (d[0] as usize, d[1..].iter().product::<u64>() as usize),
    };
    let raw = f.read(t).map_err(|x| e(x.0))?;
    loaded.set(loaded.get() + raw.len() as u64);
    if matches!(t.ty, GType::F32 | GType::F16 | GType::BF16) {
        let src = DevBuf::new(gpu, raw.len())?;
        src.write(0, &raw)?;
        let out = DevBuf::f32(gpu, rows * cols)?;
        // SAFETY: src holds the tensor, out its elements as float32.
        ffi::check(unsafe { (k.dequant)(gpu.raw(), t.ty.code() as i32, src.ptr(), rows * cols, out.fp()) }, name)?;
        gpu.sync()?;
        return Ok(Mat { buf: out, ty: GType::F32, rows, cols });
    }
    let buf = DevBuf::new(gpu, raw.len())?;
    buf.write(0, &raw)?;
    Ok(Mat { buf, ty: t.ty, rows, cols })
}

/// A layer's stacked experts [experts, rows, cols] onto the GPU in their blocks
fn experts(f: &Gguf, gpu: &Arc<Gpu>, name: &str, host: bool, loaded: &std::cell::Cell<u64>) -> Result<Experts> {
    let t = f.tensor(name).ok_or_else(|| e(format!("no {name}")))?;
    let d = dims(t);
    if d.len() != 3 {
        return Err(e(format!("{name}: [experts, rows, cols], not {:?}", t.shape)));
    }
    let (n, rows, cols) = (d[0] as usize, d[1] as usize, d[2] as usize);
    let stride = t.ty.bytes((rows * cols) as u64).ok_or_else(|| e(format!("{name}: rows of {cols} are not whole {} blocks", t.ty.name())))? as usize;
    if stride * n != t.bytes as usize {
        return Err(e(format!("{name}: {} bytes, not {n} experts of {stride}", t.bytes)));
    }
    loaded.set(loaded.get() + t.bytes);
    if host {
        let mut pin = HostBuf::new(gpu, t.bytes as usize)?;
        f.read_into(t, 0, pin.as_mut_slice()).map_err(|x| e(x.0))?;
        let buf = pin.device_view(0, t.bytes as usize)?;
        return Ok(Experts { buf, _pin: Some(pin), ty: t.ty, rows, cols, stride });
    }
    let raw = f.read(t).map_err(|x| e(x.0))?;
    let buf = DevBuf::new(gpu, raw.len())?;
    buf.write(0, &raw)?;
    Ok(Experts { buf, _pin: None, ty: t.ty, rows, cols, stride })
}

#[cfg(test)]
mod tests {
    use super::{tier_cells, tier_cuts, tier_split};

    #[test]
    fn a_range_splits_at_the_vram_tiers_end() {
        assert_eq!(tier_split(100, 0, 50), vec![(false, 0, 50)], "all below the tier's end: VRAM");
        assert_eq!(tier_split(100, 120, 150), vec![(true, 120, 30)], "all past it: host");
        assert_eq!(tier_split(100, 90, 130), vec![(false, 90, 10), (true, 100, 30)], "across: both, in order");
        assert_eq!(tier_split(100, 100, 100), vec![], "empty");
        assert_eq!(tier_split(usize::MAX, 0, 7), vec![(false, 0, 7)], "a one-tier cache");
    }

    #[test]
    fn a_copy_between_two_tiered_caches_cuts_at_both_ends() {
        assert_eq!(tier_cuts(500, 100, 300), vec![0, 100, 300, 500]);
        assert_eq!(tier_cuts(50, 100, 300), vec![0, 50], "both tiers' ends past what is copied");
        assert_eq!(tier_cuts(500, 300, 300), vec![0, 300, 500]);
        // every piece between two cuts lies in one tier of each cache
        for w in tier_cuts(500, 100, 300).windows(2) {
            assert_eq!(tier_split(100, w[0], w[1]).len(), 1);
            assert_eq!(tier_split(300, w[0], w[1]).len(), 1);
        }
    }

    #[test]
    fn the_vram_tier_takes_what_is_left_and_never_less_than_a_rows_picks() {
        let gib = 1u64 << 30;
        // 3 GiB free, 1 GiB fixed, 4 KiB a position: 524,288 positions
        assert_eq!(tier_cells(3 * gib, gib, 4096, None, 716_800, 2048), Some(524_288));
        assert_eq!(tier_cells(3 * gib, gib, 4096, Some(4096), 716_800, 2048), Some(4096), "the cap");
        assert_eq!(tier_cells(9 * gib, gib, 4096, None, 716_800, 2048), Some(716_800), "at most the session");
        assert_eq!(tier_cells(gib, 2 * gib, 4096, None, 716_800, 2048), None, "no room");
        assert_eq!(tier_cells(3 * gib, gib, 4096, Some(1000), 716_800, 2048), None, "fewer than a row's picks");
    }
}
