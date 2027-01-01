//! Muse Glimmer 30B (`muse-glimmer`, llama.cpp's src/models/muse-glimmer.cpp): 52 dense layers, each gated attention
//! (32 query / 2 key heads of 128, q / k norms, a sigmoid gate from its own projection between the attention and the
//! output projection) and a SwiGLU, both followed by their own RMS norm (eps 1e-8) before the residual. Three of every
//! four layers attend over a sliding window (2,048) with rotary positions (llama.cpp's NORM: adjacent pairs); the
//! fourth over everything, without positions. The token embedding is RMS-normed (no weight) before the first layer;
//! the logits are scaled, then soft-capped (c tanh(x / c)). The weights stay in their GGUF blocks on the GPU: decode
//! reads them through the Q8_1 products (up to 8 rows), a prompt chunk expands each matrix to half and multiplies.
//!
//! ```text
//!   x = rms(embed(tokens))
//!   per layer:  x += post_attn_norm(attn(attn_norm(x)));  x += post_ffw_norm(ffn(ffn_norm(x)))
//!   logits = softcap(scale * output(output_norm(x)))
//! ```

use std::ffi::c_int;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{Arena, DevBuf, Gpu};
use nextsycl_gguf::{GType, Gguf, Tensor};
use nextsycl_llm::{Error, GpuInfo, Result, Sampler, Tap};

use crate::{ffi, tree, vision};
use nextsycl_kvquant::{KvQuant, Role};

/// The full-attention layers' TurboQuant bits when NS_KV_QUANT is unset or `default` (a value nextsycl_kvquant::parse
/// takes; None: exact half caches). tq8 by the user's decision (2026-12-21): its exact caches are bit-reproducible
/// across the cards (noise floor 0), and tq8 moves the next-token distributions by KL 0.0002-0.0016, top-1 98-100%
/// (docs/ports/muse-glimmer-1.5.md "KV quantization").
const DEFAULT_KV_QUANT: Option<&str> = Some("tq8");

#[path = "vit.rs"]
mod vit;
#[path = "pack.rs"]
pub(crate) mod pack;

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// The model's shape, from the file's metadata
#[derive(Clone, Debug)]
pub struct Geometry {
    pub layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub heads: usize,
    pub heads_kv: usize,
    pub head: usize,
    pub theta: f32,
    pub eps: f32,
    /// the sliding window (positions a windowed layer's row sees, itself included)
    pub window: usize,
    /// each layer: windowed (rotary positions) or full (none)
    pub swa: Vec<bool>,
    pub logit_scale: f32,
    pub softcap: f32,
    pub vocab: usize,
    pub ctx: usize,
}

/// The most rows the silo's decode path takes in a pass (a verify pass of the drafter's block); prompt rows beyond
const MAXV: usize = 16;
/// A draft tree's pass: the most rows (tree::MAX_NODES)
const MAXV_TREE: usize = 32;

/// The post-attention and post-FFN norms' epsilon (llama.cpp's graph: not the file's)
const POST_EPS: f32 = 1e-8;

impl Geometry {
    pub fn read(f: &Gguf) -> std::result::Result<Geometry, String> {
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| format!("no {}.{k}", f.architecture()));
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64()).map(|v| v as f32).ok_or_else(|| format!("no {}.{k}", f.architecture()));
        let layers = u("block_count")?;
        // the pattern as an array of flags, else a period (the last of each period full), else 4
        let swa = match f.arch_meta("attention.sliding_window_pattern") {
            Some(v) if v.as_array().is_some() => {
                let a = v.as_array().unwrap_or(&[]);
                let s: Vec<bool> = a.iter().map(|x| x.as_u64().unwrap_or(0) != 0).collect();
                if s.len() != layers {
                    return Err(format!("attention.sliding_window_pattern has {} flags for {layers} layers", s.len()));
                }
                s
            }
            other => {
                let n = other.and_then(|v| v.as_u64()).unwrap_or(4) as usize;
                (0..layers).map(|l| n == 0 || l % n < n - 1).collect()
            }
        };
        let g = Geometry {
            layers,
            n_embd: u("embedding_length")?,
            n_ff: u("feed_forward_length")?,
            heads: u("attention.head_count")?,
            heads_kv: u("attention.head_count_kv")?,
            head: u("attention.key_length")?,
            theta: fl("rope.freq_base")?,
            eps: fl("attention.layer_norm_rms_epsilon")?,
            window: u("attention.sliding_window")?,
            swa,
            logit_scale: fl("logit_scale").unwrap_or(1.0),
            softcap: fl("final_logit_softcapping").unwrap_or(0.0),
            // shapes are outermost first: [vocab, n_embd] (a Basalt pack's rows are padded to whole tiles: its vocabulary is a setting)
            vocab: {
                let t = f.tensor("token_embd.weight").ok_or("no token_embd.weight")?;
                let rows = t.dims()[0] as usize;
                if t.ty == GType::Nvfp4Planes { u("vocab_size")?.min(rows) } else { rows }
            },
            ctx: u("context_length").unwrap_or(131_072),
        };
        if g.head != 128 || !g.heads.is_multiple_of(g.heads_kv) || !(g.heads / g.heads_kv).is_multiple_of(4) {
            return Err(format!("attention heads of {} ({} / {}): head 128 with a multiple of 4 query heads a key head", g.head, g.heads, g.heads_kv));
        }
        if f.arch_meta("rope.dimension_count").and_then(|v| v.as_u64()).is_some_and(|n| n as usize != g.head) {
            return Err("rotary positions on part of a head: not this engine's".into());
        }
        Ok(g)
    }

    /// A layer's cache slots for a context of `max_ctx` and passes of `chunk` rows: a windowed layer's ring holds its
    /// window and a pass
    pub fn slots(&self, l: usize, max_ctx: usize, chunk: usize) -> usize {
        if self.swa[l] { max_ctx.min(self.window + chunk - 1) } else { max_ctx }
    }

    /// The window a layer's rows see (0: all)
    pub fn win(&self, l: usize) -> usize {
        if self.swa[l] { self.window } else { 0 }
    }
}

/// A matrix [rows (outputs), cols (inputs)]: its stored blocks, or float32 (small or unquantized tensors)
pub struct Mat {
    pub buf: DevBuf,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
    /// Q8_0 repacked by the silo: `buf` its quants [rows][cols], these its scales [rows][cols / 32] (a view of rows
    /// of a matrix several share)
    pub scales: Option<DevBuf>,
    /// Q4_K or Q6_K repacked by the silo a row at a time (kq.cpp): `buf` its rows
    pub kr: bool,
    /// a Basalt pack's NVFP4 matrix (pack.rs)
    pub nv: Option<pack::Nv>,
}

impl Mat {
    /// Its decode products take activations made in the silo's form (split Q8 rows; a pack's silo: its own)
    fn packed(&self) -> bool {
        self.scales.is_some() || self.kr || self.nv.is_some_and(|n| n.tiled)
    }
}

struct Layer {
    /// q | k | v | gate and the FFN's gate | up repacked as one matrix each (the silo; a decode row's one product);
    /// the matrices below are views of their rows
    qkvg: Option<Mat>,
    gu: Option<Mat>,
    /// the memory the views are of
    _own: Vec<DevBuf>,
    attn_norm: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    gate: Mat,
    o: Mat,
    q_norm: DevBuf,
    k_norm: DevBuf,
    post_attn: DevBuf,
    ffn_norm: DevBuf,
    ffn_gate: Mat,
    ffn_up: Mat,
    ffn_down: Mat,
    post_ffn: DevBuf,
}

/// A conversation: per layer its key / value caches ([kv heads][slots][128] half, slot = position % slots); with the
/// drafter its layers' caches too (the target's features injected at each position, rings of the window and a pass)
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    layers: Vec<(DevBuf, DevBuf, usize)>,
    draft: Vec<(DevBuf, DevBuf, usize)>,
    /// rows of the last pass (a rollback keeps some of them)
    last_rows: usize,
    /// the tokens at positions hist_base.. (the draft trees' echo reads them; a restored checkpoint has none before it)
    hist: Vec<u32>,
    hist_base: usize,
    /// the echo's index of hist (valid for its first echo_valid tokens; brought up to date when a tree asks)
    echo: tree::Echo,
    echo_valid: usize,
    /// the target's recent entropy (nats; a running mean over the tree rows sampled from): the planner's doubt
    doubt: f32,
}

impl Session {
    /// The tokens kept to position `pos` (a rollback, a step's rejected rows)
    fn keep_hist(&mut self, pos: usize) {
        let n = pos.saturating_sub(self.hist_base);
        if n < self.hist.len() {
            self.hist.truncate(n);
            self.echo_valid = self.echo_valid.min(n);
        }
    }

    /// The tokens of rows at p0..
    fn put_hist(&mut self, p0: usize, toks: &[u32]) {
        if p0 < self.hist_base || p0 > self.hist_base + self.hist.len() {
            self.hist.clear();
            self.hist_base = p0;
            self.echo = tree::Echo::default();
            self.echo_valid = 0;
        }
        self.keep_hist(p0);
        self.hist.extend_from_slice(toks);
    }

    /// No tokens known before position `pos` (a reset, a restored checkpoint)
    fn clear_hist(&mut self, pos: usize) {
        self.hist.clear();
        self.hist_base = pos;
        self.echo = tree::Echo::default();
        self.echo_valid = 0;
    }

    /// The echo brought up to the tokens
    fn echo_now(&mut self) -> &tree::Echo {
        if self.echo.len() > self.echo_valid {
            self.echo.truncate(self.echo_valid);
        }
        let from = self.echo.len();
        if from < self.hist.len() {
            self.echo.extend(&self.hist[from..]);
        }
        self.echo_valid = self.hist.len();
        &self.echo
    }
}

/// The DFlash drafter (llama.cpp's src/models/dflash.cpp, common/speculative.cpp; its own GGUF beside the model):
/// five layers that draft a block at once. Each position the target passes over leaves its hidden states going into
/// the target layers `targets` - fc, a norm, then each layer's k (normed, NEOX rotation) and v into its cache. A draft
/// is one pass of [the last token, MASK x (block - 1)] attending to that context and to the whole block (not causal),
/// through the target's embedding and head: the block's argmaxes. Its K-quant matrices are requantized to the silo's
/// repacked Q8 at load, so a block's 16 rows take the silo's products.
struct Dflash {
    layers: Vec<DLayer>,
    fc: Mat,
    enc_norm: DevBuf,
    norm: DevBuf,
    targets: Vec<usize>,
    heads: usize,
    heads_kv: usize,
    window: usize,
    theta: f32,
    eps: f32,
    block: usize,
    mask: u32,
    /// the GPU it runs on (the target's last: its head)
    dev: usize,
    /// DFlash2's candidate selector (1.5's drafter): the block's tokens walked over each row's top candidates
    selector: Option<Selector>,
    /// a Basalt pack's own drafter: its projections NVFP4, their activations in the pack's silo's forms
    nv: bool,
}

/// DFlash2's candidate selector (llama.cpp's build_dflash2_selector and the walk in common/speculative.cpp): each draft
/// row's `top_k` candidates from the head's logits (unscaled: the drafter's file has no multiplier or cap), scored
/// `<pred[p] * (hidden . h), next[c]> + logit[c]` with p the token chosen at the row before (the block's first token for
/// the first row), the best taken. The codebooks stay in host memory (BF16 [vocab][rank]); the products run on the host
struct Selector {
    hidden: Mat,
    prev: Vec<u8>,
    next: Vec<u8>,
    rank: usize,
    top_k: usize,
}

impl Selector {
    fn books(&self) -> tree::Books<'_> {
        tree::Books { prev: &self.prev, next: &self.next, rank: self.rank }
    }
}

/// DFlash2's local convolutions of a drafter layer (`build_dflash2_conv`): the attention's input and output by one
/// kernel predicted from its normed input, the FFN's likewise; `*_base` [2 sides][kernel][n_embd] float32
struct DConv {
    attn_proj: Mat,
    attn_base: DevBuf,
    ffn_proj: Mat,
    ffn_base: DevBuf,
    group: usize,
    kernel: usize,
}

struct DLayer {
    attn_norm: DevBuf,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: DevBuf,
    k_norm: DevBuf,
    ffn_norm: DevBuf,
    gate: Mat,
    up: Mat,
    down: Mat,
    conv: Option<DConv>,
}

/// NS_MG_DRAFTS: tokens drafted a step (at most the block's less one; 0: none)
fn draft_count() -> Option<usize> {
    std::env::var("NS_MG_DRAFTS").ok().and_then(|v| v.parse().ok())
}

/// NS_MG_DRAFT: the drafter's GGUF, or `pack` for the one a Basalt pack holds; else the dflash-*.gguf beside the model (its smallest), or
/// a pack's own
fn draft_path(f: &Gguf) -> Option<std::path::PathBuf> {
    let own = || pack::is_pack(f).then(|| f.paths.first().cloned()).flatten();
    match std::env::var("NS_MG_DRAFT") {
        Ok(p) if p == "pack" => return own(),
        Ok(p) => return Some(p.into()),
        Err(_) => {}
    }
    let dir = f.paths.first()?.parent()?;
    let mut v: Vec<_> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("dflash-") && n.ends_with(".gguf"))).collect();
    v.sort_by_key(|p| std::fs::metadata(p).map_or(u64::MAX, |m| m.len()));
    v.into_iter().next().or_else(own)
}

/// A conversation's state in host memory: per layer its caches' positions still seen (the window's, or all)
pub struct Checkpoint {
    pub pos: usize,
    bufs: Vec<Vec<u8>>,
    pub bytes: usize,
}

impl Checkpoint {
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        let u = |w: &mut dyn std::io::Write, x: usize| w.write_all(&(x as u64).to_le_bytes());
        w.write_all(b"NSMG1")?;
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
        if &magic != b"NSMG1" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a museglimmer checkpoint"));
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

/// Wall time of a step's parts (ns): the verify pass, the injection in it, the draft - reported after a run
static T_VERIFY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_INJECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_DRAFT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn tick(c: &std::sync::atomic::AtomicU64, t0: Instant) {
    c.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// A step's parts for NS_MG_STEPLOG (a diagnostic; steps are serialized by `work`)
#[derive(Default, Clone)]
struct StepParts {
    tree: bool,
    nodes: usize,
    depth: usize,
    kept: usize,
    /// the root's echo vote (match length, share) and the nodes past the lattice's rows
    echo_len: usize,
    echo_share: f32,
    deep: usize,
    build_ms: f32,
    verify_ms: f32,
    keep_ms: f32,
    inject_ms: f32,
}

/// NS_MG_STEPLOG=FILE: a line a step appended to FILE (a diagnostic): the position, tree or line, nodes, depth, the
/// tokens kept, the root's echo vote, the nodes past the drafter's rows, the parts' wall times (ms: the tree's building,
/// the verify pass, the rows' move-down, the drafter's injection, the draft, the whole step, the time since the last
/// step ended - the caller's) and the committed tokens
struct StepLog {
    f: Mutex<std::fs::File>,
    last_end: Mutex<Option<Instant>>,
    parts: Mutex<StepParts>,
}

fn steplog() -> Option<&'static StepLog> {
    static S: std::sync::OnceLock<Option<StepLog>> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let p = std::env::var("NS_MG_STEPLOG").ok().filter(|v| !v.is_empty())?;
        let f = std::fs::OpenOptions::new().create(true).append(true).open(p).ok()?;
        Some(StepLog { f: Mutex::new(f), last_end: Mutex::new(None), parts: Mutex::new(StepParts::default()) })
    })
    .as_ref()
}

/// A pass's result: its rows' logits, their argmaxes (or draws), or each one's 256 likeliest tokens ([rows][256]) with their
/// capped logits
enum Out {
    Logits(Vec<Vec<f32>>),
    Ids(Vec<u32>),
    Top(Vec<i32>, Vec<f32>),
}

/// Generation from a fed prompt: the logits to draw the next token from, or the committed token not fed yet
pub struct Decoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    /// draft with the DFlash drafter
    draft: bool,
    /// the drafts for the positions after `next`
    drafts: Vec<u32>,
    /// DFlash2's lattice for those positions (a draft tree's candidates)
    lattice: Option<tree::Lattice>,
    pub drafted: u64,
    pub accepted: u64,
}

impl Decoder {
    pub fn new(logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder { logits: Some(logits), next: None, draft, drafts: Vec::new(), lattice: None, drafted: 0, accepted: 0 }
    }
    pub fn after(next: u32, draft: bool) -> Decoder {
        Decoder { logits: None, next: Some(next), draft, drafts: Vec::new(), lattice: None, drafted: 0, accepted: 0 }
    }
    pub fn pending(&mut self) -> Option<u32> {
        self.drafts.clear();
        self.lattice = None;
        self.next.take()
    }
}

/// What a pass hands back of its last rows
#[derive(Clone, Copy)]
enum Pick {
    /// their logits
    Logits,
    /// each one's argmax, picked on the GPU
    Argmax,
    /// a draw each (the device's sampling)
    Sample(nextsycl_llm::DeviceSampling),
    /// each one's 256 likeliest tokens and their (capped) logits
    Top,
}

/// The draft trees' settings (read at load)
#[derive(Clone, Debug)]
pub struct TreeCfg {
    /// NS_MG_TREE: a step verifies a tree of up to this many nodes (2..32); 0 or 1: the drafts' one line, as before
    pub nodes: usize,
    /// NS_MG_ECHO=1: the echo's candidates in the trees (default off: on the B70 at 16 nodes it gained only edits at a
    /// temperature, and cost code a few percent - the DFlash drafter copies the context well already)
    pub echo: bool,
    /// NS_MG_TREE_FLOOR: past 16 nodes, the least value a node is added for
    pub floor16: f32,
    /// NS_MG_ECHO_BASE: the echo's weight 1 - base^(match - 1)
    pub echo_base: f32,
    /// NS_MG_ECHO_MIX=max: the echo's token at the larger of its own chance and the lattice's (tree::Opts::echo_max)
    pub echo_max: bool,
    /// NS_MG_ECHO_DEEP=K: a step first grows a 32-node tree with the echo (its larger-chance rule, every child fixed);
    /// when at least K of its nodes lie past the drafter's rows (a long copy of the context: the echo alone reaches
    /// there) that tree is verified, else the step's usual tree (0: off)
    pub echo_deep: usize,
    /// NS_MG_TREE_LINE=0: a tree's nodes in the order they grew (default: its line of first children first, tree::line_first)
    pub line_first: bool,
    /// NS_MG_TREE_ACCEPT=match: at a temperature, a node's token drawn as plain sampling draws it and its children
    /// matched (no drawn child, no min(1, p / q)) - the line's old rule, for comparison
    pub accept_match: bool,
    /// NS_MG_SEL_SCALE=1: the selector's logits through the target's multiplier and cap first (Sneo's shortlist);
    /// default raw logits as llama.cpp's build_dflash2_selector (the drafter's file has no cap of its own)
    pub sel_scale: bool,
    /// NS_MG_PLAN=net: Sneo's fitted planner prices the trees' children (tree::weigh; soft: the selector's softmax)
    pub plan: tree::Plan,
    /// NS_MG_TREE_GROW=A,B,C: at 8, 16 and 24 nodes a tree grows on only for a next node worth more than these (default
    /// with the planner 0.01,0.03,0.05; "off" or unset without it: the NS_MG_TREE_FLOOR rule)
    pub floors: Option<[f32; 3]>,
    /// NS_MG_TREE_GROW=cost: each tree grown to NS_MG_TREE nodes and cut where it keeps the most tokens a millisecond by
    /// the passes' measured costs (`Costs`)
    pub cost: bool,
}

impl TreeCfg {
    pub fn from_env() -> TreeCfg {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        let plan = if var("NS_MG_PLAN").is_some_and(|v| v == "net") { tree::Plan::Net } else { tree::Plan::Soft };
        let grow = var("NS_MG_TREE_GROW");
        let floors = match &grow {
            Some(v) if v == "off" || v == "cost" => None,
            Some(v) => {
                let f: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (f.len() == 3).then(|| [f[0], f[1], f[2]])
            }
            None => (plan == tree::Plan::Net).then_some([0.01, 0.03, 0.05]),
        };
        TreeCfg {
            nodes: var("NS_MG_TREE").and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_TREE).min(tree::MAX_NODES),
            echo: var("NS_MG_ECHO").is_some_and(|v| v == "1"),
            floor16: var("NS_MG_TREE_FLOOR").and_then(|v| v.parse().ok()).unwrap_or(0.02),
            echo_base: var("NS_MG_ECHO_BASE").and_then(|v| v.parse().ok()).unwrap_or(0.7),
            echo_max: var("NS_MG_ECHO_MIX").is_some_and(|v| v == "max"),
            echo_deep: var("NS_MG_ECHO_DEEP").and_then(|v| v.parse().ok()).unwrap_or(DEFAULT_ECHO_DEEP),
            line_first: var("NS_MG_TREE_LINE").is_none_or(|v| v != "0"),
            accept_match: var("NS_MG_TREE_ACCEPT").is_some_and(|v| v == "match"),
            sel_scale: var("NS_MG_SEL_SCALE").is_some_and(|v| v == "1"),
            plan,
            floors,
            cost: grow.is_some_and(|v| v == "cost"),
        }
    }
}

/// A tree step's measured costs (ms, running means): the draft and the tree's building (`fixed`) and a verify pass of 1,
/// 2-8, 9-16, 17-24 and 25-32 rows. A step of rows not run yet: its seed (the B70's INT4 card) times how the measured
/// steps compare with their seeds (another card or quant scales them alike)
pub struct Costs {
    fixed: f32,
    pass: [Option<f32>; 5],
    scale: f32,
    /// the last pass's
    last: f32,
}

/// The seeds: the B70, the INT4 card, 2026-12-25 (docs/ports/muse-glimmer-1.5.md "Products at verify widths")
const COST_SEED: (f32, [f32; 5]) = (7.0, [33.3, 37.0, 42.7, 48.4, 52.1]);

impl Default for Costs {
    fn default() -> Costs {
        Costs { fixed: COST_SEED.0, pass: [None; 5], scale: 1.0, last: 0.0 }
    }
}

impl Costs {
    fn tier(rows: usize) -> usize {
        if rows <= 1 { 0 } else { rows.div_ceil(8).min(4) }
    }
    fn pass_ms(&mut self, rows: usize, ms: f32) {
        let k = Costs::tier(rows);
        self.last = ms;
        let v = self.pass[k].map_or(ms, |p| p + (ms - p) / 8.0);
        self.pass[k] = Some(v);
        self.scale += (ms / COST_SEED.1[k] - self.scale) / 8.0;
    }
    fn fixed_ms(&mut self, ms: f32) {
        self.fixed += (ms - self.fixed) / 8.0;
    }
    fn now(&self) -> (f32, [f32; 5]) {
        (self.fixed, std::array::from_fn(|k| self.pass[k].unwrap_or(COST_SEED.1[k] * self.scale)))
    }
}

/// Draft-tree steps: steps, nodes verified, path rows kept, rows moved down (the tree's report line)
static TREE_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TREE_NODES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TREE_KEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TREE_MOVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static T_TREE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// steps that verified the echo's deep tree (NS_MG_ECHO_DEEP)
static DEEP_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A tree pass's tables on each GPU (depths and ancestors: tree::Tree::table) and its depths in host memory
struct TreeDev {
    dep: Vec<i32>,
    table: Vec<Option<DevBuf>>,
}

/// One GPU's share: its layers [lb, le), a prompt chunk's work memory and the half buffer its products expand into
struct Dev {
    gpu: Arc<Gpu>,
    arena: Arena,
    /// the largest matrix expanded to half (a prompt chunk's products)
    w16: DevBuf,
    lb: usize,
    le: usize,
    /// TurboQuant caches: the keys' and values' tables on this GPU (nextsycl_kvquant::table)
    tq: Option<[DevBuf; 2]>,
    /// NS_MG_KV_CENTER: each layer's key heads' means [layers][kv heads][128] (zeros on the windowed layers)
    kmu: Option<DevBuf>,
}

pub struct MuseGlimmer<'g> {
    pub g: Geometry,
    file: &'g Gguf,
    /// the GPUs in layer order (the first embeds, the last holds the head)
    devs: Vec<Dev>,
    /// each layer's GPU (an index into devs)
    layer_dev: Vec<usize>,
    /// the GPU the kernels go to now (set under `work`: a pass walks the GPUs in order)
    cur: std::sync::atomic::AtomicUsize,
    /// host memory a pass's rows cross between GPUs through
    staging: Mutex<Vec<u8>>,
    k: &'static ffi::Api,
    /// the silo's tuned kernels (kernels/llm/museglimmer/silo), None: the shared ones throughout
    silo: Option<&'static ffi::Silo>,
    /// a Basalt NVFP4 pack: its silo (kernels/llm/museglimmernvfp4/silo; None: a GGUF, or the pack's plain path) and its embedding
    pack: Option<pack::Pack>,
    pack_embd: Option<pack::Embd>,
    layers: Vec<Layer>,
    /// ones for the token embedding's RMS norm (no weight)
    ones: DevBuf,
    output_norm: DevBuf,
    output: Mat,
    /// the token embedding's rows stay in the file (read a row a token)
    embd: Tensor,
    /// the rows a forward pass takes at most
    chunk: usize,
    work: Mutex<()>,
    /// NS_MG_PROFILE=1: each kernel's time and calls
    prof: Option<Mutex<std::collections::BTreeMap<&'static str, (f64, u64)>>>,
    /// the DFlash drafter (drafts on, its file found, the silo there) and the tokens it drafts a step
    dflash: Option<Dflash>,
    drafts: usize,
    /// every layer's matrices take the silo's split Q8 rows (else the decode norms write float rows as well)
    xq_ok: bool,
    load_s: f64,
    load_bytes: u64,
    /// the vision tower (its mmproj beside the model: `vision.rs`, `vit.rs`)
    pub(crate) vision: Option<vision::Vision>,
    /// TurboQuant caches on the full-attention layers (NS_KV_QUANT)
    pub kvq: Option<KvQuant>,
    /// the most rows the decode path (the silo's split Q8 products and split attention) takes in this pass: 16, a draft
    /// tree's pass 32 (set under `work`)
    maxv: std::sync::atomic::AtomicUsize,
    /// the draft trees (NS_MG_TREE ...)
    pub tree: TreeCfg,
    /// the measured costs a tree is cut by (NS_MG_TREE_GROW=cost)
    costs: Mutex<Costs>,
}

/// NS_MG_TREE's default: the most nodes a draft tree has (0: the drafts' one line). 16 on the B70 (2026-12-24, the INT4
/// card, docs/ports/muse-glimmer-1.5.md "Draft trees"): a 16-row tree pass costs what the 16-row line did, 32 rows
/// ~1.5x for ~7% more tokens a step
const DEFAULT_TREE: usize = 16;

/// NS_MG_ECHO_DEEP's default: 12 (2026-12-25, the B70, the INT4 card, docs/ports/muse-glimmer-1.5.md "The echo's deep tree"): the
/// 900-token edit 197 -> 232 tg at temperature 0, 185 -> 233 at 1, the other tasks unchanged (a deep tree is taken there
/// in ~0.1% of the steps)
const DEFAULT_ECHO_DEEP: usize = 12;

/// NS_MG_CHUNK when set; otherwise chosen at load (2,048 rows when they fit)
fn chunk_setting() -> Option<usize> {
    std::env::var("NS_MG_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|v| *v >= 16)
}

/// A prompt chunk's work memory (the arena) for `chunk` rows
fn arena_bytes(g: &Geometry, chunk: usize) -> usize {
    let qd = g.heads * g.head;
    chunk * (5 * g.n_embd + 4 * qd + 2 * g.heads_kv * g.head * 2 + 2 * g.n_ff) * 4 + chunk * g.n_ff.max(g.n_embd).max(qd) * 2 + 8 * g.vocab * 4
        + (64 << 20)
}

/// A session's cache as `rings` lists it: (keys, values, slots), key heads, window, a key's / value's bytes
type Ring<'a> = (&'a (DevBuf, DevBuf, usize), usize, usize, (usize, usize));

/// The full-attention layers kept exact under TurboQuant caches when NS_MG_KV_EXACT is unset (the gate's choice;
/// docs/ports/muse-glimmer-1.5.md "KV quantization")
const DEFAULT_KV_EXACT: &[usize] = &[];

/// NS_MG_KV_EXACT: full-attention layers (comma-separated layer numbers) whose caches stay exact halves under
/// NS_KV_QUANT (`none`: none; unset: DEFAULT_KV_EXACT)
/// NS_MG_KV_CENTER=FILE: the full-attention layers' key means (float32 [full layers in order][kv heads][128], from a
/// calibration pass: `tooling/kv-center.py`), taken from the keys before they are quantized - exact for the attention
/// (no sink: a row's scores all lose the same q . mean). None: not centred
pub fn kv_center() -> Option<String> {
    std::env::var("NS_MG_KV_CENTER").ok().filter(|v| !v.is_empty() && v != "none")
}

/// The prompt cache's name for the centring file: its length and FNV-1a hash ("" when none)
pub fn kv_center_tag() -> String {
    let Some(p) = kv_center() else { return String::new() };
    let b = std::fs::read(&p).unwrap_or_default();
    let h = b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
    format!("-centred{}-{h:016x}", b.len())
}

pub fn kv_exact_layers() -> &'static [usize] {
    static S: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    S.get_or_init(|| match std::env::var("NS_MG_KV_EXACT") {
        Ok(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        Err(_) => DEFAULT_KV_EXACT.to_vec(),
    })
}

/// Whether a layer's caches are TurboQuant rows: a full-attention layer, NS_KV_QUANT set, the layer not kept exact
fn layer_tq(g: &Geometry, l: usize, kvq: Option<KvQuant>) -> bool {
    kvq.is_some() && !g.swa[l] && !kv_exact_layers().contains(&l)
}

/// A layer's cached key's and value's bytes: TurboQuant rows on the full-attention layers when `kvq`, else halves
fn layer_rows(g: &Geometry, l: usize, kvq: Option<KvQuant>) -> (usize, usize) {
    match kvq.filter(|_| layer_tq(g, l, kvq)) {
        Some(q) => (nextsycl_kvquant::row_bytes(g.head, q.keys), nextsycl_kvquant::row_bytes(g.head, q.values)),
        None => (g.head * 2, g.head * 2),
    }
}

/// The bytes of a layer's caches for `max_ctx` and passes of `chunk` rows
fn cache_bytes(g: &Geometry, l: usize, max_ctx: usize, chunk: usize, kvq: Option<KvQuant>) -> usize {
    let (kr, vr) = layer_rows(g, l, kvq);
    g.heads_kv * g.slots(l, max_ctx, chunk) * (kr + vr)
}

impl<'g> MuseGlimmer<'g> {
    /// Loads the model over `gpus` in order: with one GPU all of it there; with more, the layers split so each GPU keeps
    /// room for its layers' caches (NS_SPLIT: the first layer of each GPU after the first), the head on the last. `kv`:
    /// the context the sessions reserve (tokens in all; 0: 32K).
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], kv: (usize, usize), draft: bool, log: &mut dyn FnMut(String)) -> Result<MuseGlimmer<'g>> {
        let t0 = Instant::now();
        if gpus.is_empty() {
            return Err(e("no GPU"));
        }
        let g = Geometry::read(f).map_err(e)?;
        let k = ffi::api()?;
        let silo = ffi::silo()?;
        log(match silo {
            Some(s) => format!("museglimmer: tuned kernels from its silo {} (Q8_0 repacked)", s.path.display()),
            None => "museglimmer: no silo - the shared kernels".into(),
        });
        let is_pack = pack::is_pack(f);
        let pk = if is_pack { pack::silo_on(silo.is_some(), log)? } else { None };
        if is_pack && f.arch_meta("attention.post_norm_epsilon").and_then(|v| v.as_f64()).is_some_and(|v| (v as f32 - POST_EPS).abs() > 1e-12) {
            return Err(e("post norms of another epsilon than 1e-8"));
        }
        // the full-attention layers' caches: TurboQuant rows (NS_KV_QUANT, the silo's kernels; crates/kvquant) or exact halves
        let kvq = nextsycl_kvquant::from_env(DEFAULT_KV_QUANT).map_err(e)?;
        if let Some(q) = kvq {
            let Some(s) = silo else {
                return Err(e(format!("NS_KV_QUANT={q}: TurboQuant caches need the silo (NS_KV_QUANT=off: exact caches)")));
            };
            if q.index.is_some() {
                return Err(e(format!("NS_KV_QUANT={q}: this model has no auxiliary (indexer) keys - no i<L>")));
            }
            // SAFETY: arithmetic only.
            if unsafe { (s.tq_supported)(q.keys as c_int, q.values as c_int) } == 0 {
                return Err(e(format!("NS_KV_QUANT={q}: the silo's kernels take keys / values at 2-6 or 8 bits alike, or 8/6, 6/8, 6/4, 4/6, 5/4, 4/5")));
            }
            if g.head != 128 || g.heads != 16 * g.heads_kv {
                return Err(e(format!("NS_KV_QUANT={q}: the silo's kernels take heads of 128, 16 query heads a key head (this file: {} / {} of {})", g.heads,
                                     g.heads_kv, g.head)));
            }
            // the silo's layout is the crate's (SAFETY: arithmetic only)
            let ours = unsafe { [(s.tq_row_bytes)(128, q.keys as c_int), (s.tq_row_bytes)(128, q.values as c_int)] };
            if ours != [nextsycl_kvquant::row_bytes(128, q.keys) as i64, nextsycl_kvquant::row_bytes(128, q.values) as i64] {
                return Err(e(format!("NS_KV_QUANT={q}: the silo's rows ({ours:?} bytes) are not nextsycl-kvquant's: rebuild the silo")));
            }
        }
        let embd = f.tensor("token_embd.weight").ok_or_else(|| e("no token_embd.weight"))?.clone();
        // (a pack holds a drafter too, `dflash.*`: counted with the drafter when it is the one loaded)
        let weights: u64 = f.tensors.iter().filter(|t| t.name != "token_embd.weight" && !t.name.starts_with("dflash.")).map(|t| t.bytes).sum();
        let layer_w: Vec<u64> = (0..g.layers).map(|l| {
            let p = format!("blk.{l}.");
            f.tensors.iter().filter(|t| t.name.starts_with(&p)).map(|t| t.bytes).sum()
        }).collect();
        let head_w = weights - layer_w.iter().sum::<u64>();
        // the drafter: drafts on, the silo there (its products), its file found
        let mut dfile: Option<Box<Gguf>> = match (draft && draft_count() != Some(0), silo, draft_path(f)) {
            (true, Some(_), Some(p)) if is_pack && f.paths.first() == Some(&p) => match (pk, nextsycl_gguf::basalt::drafter(f)) {
                (Some(_), Ok(Some(d))) => {
                    log("museglimmer: the pack's own DFlash2 drafter".into());
                    Some(Box::new(d))
                }
                (_, Err(x)) => {
                    log(format!("museglimmer: the pack's drafter is not read ({}); no drafts", x.0));
                    None
                }
                _ => {
                    log("museglimmer: no drafter in the pack, or no silo for it; no drafts".into());
                    None
                }
            },
            (true, Some(_), Some(p)) => match Gguf::open(&p) {
                Ok(d) if d.architecture() == "dflash" => {
                    log(format!("museglimmer: the DFlash drafter {}", p.display()));
                    Some(Box::new(d))
                }
                Ok(_) => {
                    log(format!("museglimmer: {} is not a DFlash drafter; no drafts", p.display()));
                    None
                }
                Err(x) => {
                    log(format!("museglimmer: the drafter {} does not open ({}); no drafts", p.display(), x.0));
                    None
                }
            },
            (true, None, _) => {
                log("museglimmer: drafts need the silo; none".into());
                None
            }
            _ => None,
        };
        // its matrices (their own blocks, or requantized to Q8: about 1.07 bytes a weight), its caches, the features of a chunk
        // (DFlash2's selector codebooks stay in host memory)
        let d_mats: u64 = dfile.as_ref().map_or(0, |d| d.tensors.iter().filter(|t| t.dims().len() == 2 && !matches!(t.name.as_str(), "selector_predecessor.weight" | "selector_successor.weight"))
            .map(|t| draft_bytes(silo, t)).sum());
        let d_targets = dfile.as_ref().and_then(|d| d.arch_meta("target_layers")).and_then(|v| v.as_array()).map_or(0, |a| a.len());
        let draft_w = d_mats + if dfile.is_some() { 128 << 20 } else { 0 };
        let with_draft = dfile.is_some();
        // the vision tower: its file beside the model (or NS_MG_VISION); its pictures run in the prompt arena, which is
        // made large enough for the largest picture
        let vision = match f.paths.first().and_then(|p| vision::sidecar(p)) {
            Some(p) => match vision::Vision::open(&p, f, g.n_embd, vision::max_tokens()) {
                Ok(v) => {
                    log(format!("museglimmer: the vision tower {} ({} blocks of {}; pictures up to {} positions)", p.display(), v.cfg.layers, v.cfg.dim, v.cfg.max_tokens));
                    Some(v)
                }
                Err(x) => {
                    log(format!("museglimmer: {} is not read ({}); no pictures", p.display(), x.0));
                    None
                }
            },
            None => None,
        };
        let vit_arena = vision.as_ref().map_or(0, |v| vit::vit_bytes(&v.cfg, v.cfg.max_tokens * v.cfg.merge * v.cfg.merge));
        let arena_of = |c: usize| arena_bytes(&g, c).max(vit_arena);
        // the half buffer: the target's largest matrix (the drafter's fc, larger, is widened a slice of rows at a time);
        // NS_MG_DRAFT_FC_WHOLE=1: room for the whole fc as before 2026-12-03
        let fc_whole = if std::env::var("NS_MG_DRAFT_FC_WHOLE").is_ok_and(|v| v == "1") { d_targets * g.n_embd * g.n_embd } else { 0 };
        let w16_bytes = [g.n_ff * g.n_embd, g.heads * g.head * g.n_embd, fc_whole].into_iter().max().unwrap_or(0) * 2;
        // (a pack's prompts: gate | up in int8 with its scales)
        // SAFETY: arithmetic only.
        let w16_bytes = pk.map_or(0, |p| unsafe { (p.p.w8_bytes)(2 * g.n_ff as i64, g.n_embd as i64) }).max(w16_bytes);
        // a pass's target features and the injection's work beside the arena
        let feat = |c: usize, dr: bool| if dr && d_targets > 0 { c * (d_targets + 4) * g.n_embd * 4 } else { 0 };
        let mut free = Vec::with_capacity(gpus.len());
        for gpu in gpus {
            let (total, fr) = gpu.memory()?;
            free.push(fr.unwrap_or(total));
        }
        let margin: u64 = 1536 << 20;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let ctx = if kv.0 > 0 { kv.0 } else { 32768 };
        let split_env: Option<Vec<usize>> = std::env::var("NS_SPLIT").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect());
        // the drafter's GPU: with two or more the first (the server orders them weakest first: the target's layers
        // stay on the faster card, a slower one's XMX ran a 16-row verify ~3x slower), else the only one
        let d_on = if gpus.len() > 1 { 0 } else { gpus.len() - 1 };
        // the plan for a chunk: the last GPU first (the server orders them weakest first), each taking the last layers
        // left while they fit; the first the rest
        let plan = |c: usize, dr: bool| -> std::result::Result<Vec<(usize, usize)>, String> {
            let n = gpus.len();
            let cost: Vec<u64> = (0..g.layers).map(|l| layer_w[l] + cache_bytes(&g, l, ctx, c, kvq) as u64).collect();
            let room: Vec<i64> = (0..n).map(|i| {
                let mut over = margin + (512 << 20) + w16_bytes as u64 + (arena_of(c) + feat(c, dr)) as u64;
                if i + 1 == n {
                    over += head_w;
                }
                if dr && i == d_on {
                    over += draft_w;
                }
                free[i] as i64 - over as i64
            }).collect();
            let bounds = if let Some(sp) = &split_env {
                let mut b = Vec::with_capacity(n);
                let mut lb = 0;
                for i in 0..n {
                    let le = if i + 1 == n { g.layers } else { *sp.get(i).ok_or("NS_SPLIT: a first layer for each GPU after the first")? };
                    b.push((lb, le.min(g.layers)));
                    lb = le.min(g.layers);
                }
                b
            } else {
                let mut le = g.layers;
                let mut rev = Vec::with_capacity(n);
                for i in (0..n).rev() {
                    let mut lb = le;
                    if i == 0 {
                        lb = 0;
                    } else {
                        let mut have = room[i];
                        while lb > 0 && cost[lb - 1] as i64 <= have {
                            have -= cost[lb - 1] as i64;
                            lb -= 1;
                        }
                    }
                    rev.push((lb, le));
                    le = lb;
                }
                rev.reverse();
                rev
            };
            for (i, &(lb, le)) in bounds.iter().enumerate() {
                if le <= lb {
                    if i + 1 < n && split_env.is_none() {
                        continue;
                    }
                    return Err(format!("{} gets no layers", gpus[i].name));
                }
                let need: u64 = cost[lb..le].iter().sum();
                if need as i64 > room[i] {
                    return Err(format!("layers {lb}-{} need {:.1} GiB on {}; {:.1} GiB are left for them", le - 1, gib(need), gpus[i].name, gib(room[i].max(0) as u64)));
                }
            }
            Ok(bounds)
        };
        let tries: Vec<usize> = chunk_setting().map_or_else(|| vec![2048, 1024, 512], |c| vec![c]);
        let mut last_err = String::new();
        let mut found = None;
        // with the drafter first; when it does not fit beside the layers and the sessions, without it
        for dr in if with_draft { vec![true, false] } else { vec![false] } {
            for &c in &tries {
                match plan(c, dr) {
                    Ok(b) => {
                        found = Some((c, b));
                        break;
                    }
                    Err(x) => last_err = x,
                }
            }
            if found.is_some() {
                if !dr && with_draft {
                    log(format!("museglimmer: the drafter does not fit beside a {ctx}-token context ({last_err}); no drafts"));
                    dfile = None;
                }
                break;
            }
        }
        let (chunk, bounds) = found.ok_or_else(|| e(format!("{} over {} GPUs at a {ctx}-token context: {last_err}", f.architecture(), gpus.len())))?;
        let given = gpus.len();
        // a GPU the layers do not reach is not used, unless the drafter is on it
        let keep: Vec<usize> = (0..gpus.len()).filter(|&i| bounds[i].1 > bounds[i].0 || (dfile.is_some() && i == d_on)).collect();
        let d_dev = keep.iter().position(|&i| i == d_on).unwrap_or(keep.len() - 1);
        let (gpus, bounds): (Vec<Arc<Gpu>>, Vec<(usize, usize)>) = keep.iter().map(|&i| (gpus[i].clone(), bounds[i])).unzip();
        if gpus.len() < given {
            log(format!("museglimmer: all of it fits {}: {} of the {given} GPUs not used", gpus.iter().map(|g| g.name.clone()).collect::<Vec<_>>().join(" + "),
                        given - gpus.len()));
        }
        let mut layer_dev = vec![0usize; g.layers];
        for (i, &(lb, le)) in bounds.iter().enumerate() {
            for d in &mut layer_dev[lb..le] {
                *d = i;
            }
        }
        let lastg = gpus[gpus.len() - 1].clone();
        let mut loaded = 0u64;
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let gpu = &gpus[layer_dev[l]];
            if is_pack {
                layers.push(pack::load_layer(f, gpu, &g, l, pk, &mut loaded)?);
                if l % 13 == 12 {
                    log(format!("museglimmer: layer {} of {} ({:.1} GiB, {:.0} s)", l + 1, g.layers, gib(loaded), t0.elapsed().as_secs_f64()));
                }
                continue;
            }
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            // with the silo: q | k | v | gate and gate | up stacked, repacked once each
            let (mut own, mut qkvg, mut gu) = (Vec::new(), None, None);
            let mut attn_parts = None;
            let mut ffn_parts = None;
            if let Some(sl) = silo {
                if let Some((o, whole, parts)) = pack_stack(f, gpu, sl, &[n("attn_q"), n("attn_k"), n("attn_v"), n("attn_gate")], &mut loaded)? {
                    own.push(o);
                    qkvg = Some(whole);
                    attn_parts = Some(parts);
                }
                if let Some((o, whole, parts)) = pack_stack(f, gpu, sl, &[n("ffn_gate"), n("ffn_up")], &mut loaded)? {
                    own.push(o);
                    gu = Some(whole);
                    ffn_parts = Some(parts);
                }
            }
            let mut read = |name: &str| -> Result<Mat> { vec_mat(f, gpu, k, silo, name, &mut loaded) };
            let [q, kk, v, gate] = match attn_parts {
                Some(p) => <[Mat; 4]>::try_from(p).map_err(|_| e("q | k | v | gate"))?,
                None => [read(&n("attn_q"))?, read(&n("attn_k"))?, read(&n("attn_v"))?, read(&n("attn_gate"))?],
            };
            let [ffn_gate, ffn_up] = match ffn_parts {
                Some(p) => <[Mat; 2]>::try_from(p).map_err(|_| e("gate | up"))?,
                None => [read(&n("ffn_gate"))?, read(&n("ffn_up"))?],
            };
            layers.push(Layer {
                qkvg,
                gu,
                _own: own,
                attn_norm: read(&n("attn_norm"))?.buf,
                q,
                k: kk,
                v,
                gate,
                o: read(&n("attn_output"))?,
                q_norm: read(&n("attn_q_norm"))?.buf,
                k_norm: read(&n("attn_k_norm"))?.buf,
                post_attn: read(&n("post_attention_norm"))?.buf,
                ffn_norm: read(&n("ffn_norm"))?.buf,
                ffn_gate,
                ffn_up,
                ffn_down: read(&n("ffn_down"))?,
                post_ffn: read(&n("post_ffw_norm"))?.buf,
            });
            if l % 13 == 12 {
                log(format!("museglimmer: layer {} of {} ({:.1} GiB, {:.0} s)", l + 1, g.layers, gib(loaded), t0.elapsed().as_secs_f64()));
            }
        }
        let (output_norm, output) = if is_pack {
            pack::load_head(f, &lastg, &g, pk, &mut loaded)?
        } else {
            (vec_mat(f, &lastg, k, silo, "output_norm.weight", &mut loaded)?.buf,
             vec_mat(f, &lastg, k, silo, if f.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" }, &mut loaded)?)
        };
        let pack_embd = if is_pack { Some(pack::load_embd(f)?) } else { None };
        let dflash = match &dfile {
            Some(d) => Some(load_dflash(d, &g, &gpus[d_dev], d_dev, k, silo.ok_or_else(|| e("drafts need the silo"))?, pk, &mut loaded)?),
            None => None,
        };
        let drafts = dflash.as_ref().map_or(0, |d| draft_count().unwrap_or(d.block - 1).min(d.block - 1));
        if let Some(d) = &dflash {
            log(format!("museglimmer: DFlash drafts ({drafts} a step; {} layers, the target's layers {:?})", d.layers.len(), d.targets));
        }
        let ones = DevBuf::f32(&gpus[0], g.n_embd)?;
        ones.write(0, &vec![1.0f32; g.n_embd].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let mut devs = Vec::with_capacity(gpus.len());
        for (gpu, &(lb, le)) in gpus.iter().zip(&bounds) {
            gpu.sync()?;
            let tq = match kvq {
                Some(q) => {
                    let tab = |bits: u8, role: Role| -> Result<DevBuf> {
                        let t = nextsycl_kvquant::table(g.head, bits, role);
                        let b = DevBuf::new(gpu, t.len() * 4)?;
                        b.write(0, &t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                        Ok(b)
                    };
                    Some([tab(q.keys, Role::Keys)?, tab(q.values, Role::Values)?])
                }
                None => None,
            };
            let kmu = match (kvq, kv_center()) {
                (Some(_), Some(path)) => {
                    let raw = std::fs::read(&path).map_err(|x| e(format!("NS_MG_KV_CENTER={path}: {x}")))?;
                    let full: Vec<usize> = (0..g.layers).filter(|&l| !g.swa[l]).collect();
                    let per = g.heads_kv * g.head * 4;
                    if raw.len() != full.len() * per {
                        return Err(e(format!("NS_MG_KV_CENTER={path}: {} bytes, not {} full layers x {} kv heads x {} floats", raw.len(), full.len(), g.heads_kv,
                                             g.head)));
                    }
                    let mut all = vec![0u8; g.layers * per];
                    for (i, &l) in full.iter().enumerate() {
                        all[l * per..(l + 1) * per].copy_from_slice(&raw[i * per..(i + 1) * per]);
                    }
                    let b = DevBuf::new(gpu, all.len())?;
                    b.write(0, &all)?;
                    Some(b)
                }
                _ => None,
            };
            devs.push(Dev { gpu: gpu.clone(), w16: DevBuf::new(gpu, w16_bytes)?, arena: Arena::new(gpu, arena_of(chunk) + feat(chunk, dfile.is_some()))?, lb, le, tq,
                            kmu });
        }
        let load_s = t0.elapsed().as_secs_f64();
        let xq_ok = silo.is_some() && layers.iter().all(|ly| [&ly.q, &ly.k, &ly.v, &ly.gate, &ly.o, &ly.ffn_gate, &ly.ffn_up, &ly.ffn_down].iter().all(|m| m.packed()));
        if silo.is_some() && !xq_ok {
            log("museglimmer: matrices the silo does not take - the shared kernels' decode products for them".into());
        }
        let wh = devs.iter().map(|d| if d.lb == 0 && d.le == g.layers {
                d.gpu.name.clone()
            } else if d.le > d.lb {
                format!("{} (layers {}-{})", d.gpu.name, d.lb, d.le - 1)
            } else {
                format!("{} (the drafter)", d.gpu.name)
            })
            .collect::<Vec<_>>().join(", ");
        log(format!("museglimmer: {} layers of {} ({} windowed), {:.1} GiB on {wh} in {load_s:.0} s; prompt chunks of {chunk}", g.layers, g.n_embd,
                    g.swa.iter().filter(|s| **s).count(), gib(loaded)));
        {
            let full: Vec<usize> = (0..g.layers).filter(|&l| !g.swa[l]).collect();
            let (kr, vr) = full.iter().find(|&&l| layer_tq(&g, l, kvq)).map_or((g.head * 2, g.head * 2), |&l| layer_rows(&g, l, kvq));
            let exact: Vec<usize> = full.iter().copied().filter(|&l| kvq.is_some() && !layer_tq(&g, l, kvq)).collect();
            let per_token: usize = full.iter().map(|&l| {
                let (a, b) = layer_rows(&g, l, kvq);
                g.heads_kv * (a + b)
            }).sum();
            log(format!("museglimmer: full-attention caches {} ({} layers {full:?}, keys {kr} + values {vr} bytes a position and key head{}; {:.2} KiB a token of \
                         context)", kvq.map_or("exact (half; NS_KV_QUANT=off)".to_string(), |q| format!("TurboQuant {q} (NS_KV_QUANT)")), full.len(),
                        if exact.is_empty() { String::new() } else { format!("; layers {exact:?} exact (NS_MG_KV_EXACT)") }, per_token as f64 / 1024.0));
        }
        Ok(MuseGlimmer { g, file: f, devs, layer_dev, cur: 0.into(), staging: Mutex::new(Vec::new()), k, silo, pack: pk, pack_embd, layers, ones, output_norm, output, embd, chunk,
                         work: Mutex::new(()), prof: std::env::var("NS_MG_PROFILE").is_ok_and(|v| v == "1").then(|| Mutex::new(Default::default())), dflash,
                         drafts, xq_ok, load_s,
                         load_bytes: loaded, vision, kvq, maxv: MAXV.into(), tree: TreeCfg::from_env(), costs: Mutex::new(Costs::default()) })
    }

    /// A kernel call, its return code checked (NS_MG_PROFILE=1: timed, the queue drained before and after)
    fn op(&self, name: &'static str, f: impl FnOnce() -> c_int) -> Result<()> {
        let Some(p) = &self.prof else { return ffi::check(f(), name) };
        self.dev().gpu.sync()?;
        let t0 = Instant::now();
        ffi::check(f(), name)?;
        self.dev().gpu.sync()?;
        let mut m = p.lock().unwrap();
        let ent = m.entry(name).or_insert((0.0, 0));
        ent.0 += t0.elapsed().as_secs_f64();
        ent.1 += 1;
        Ok(())
    }

    /// The profile's lines (`report`): each kernel's time in all and a token
    pub fn profile_lines(&self, tokens: usize) -> Vec<String> {
        use std::sync::atomic::Ordering::Relaxed;
        let steps = STEPS.load(Relaxed).max(1) as f64;
        let ms = |c: &std::sync::atomic::AtomicU64| c.load(Relaxed) as f64 / 1e6 / steps;
        let mut out = vec![format!("[steps {}: verify pass {:.1} ms (its injection {:.1}), draft {:.1} ms a step]", STEPS.load(Relaxed), ms(&T_VERIFY), ms(&T_INJECT),
                                   ms(&T_DRAFT))];
        let ts = TREE_STEPS.load(Relaxed);
        if ts > 0 {
            let f = |c: &std::sync::atomic::AtomicU64| c.load(Relaxed) as f64 / ts as f64;
            out.push(format!("[tree steps {ts}: {:.1} nodes, {:.2} tokens kept a step (mean accepted length), rows moved in {:.0}%, built in {:.2} ms, the echo's deep tree in {:.0}%]",
                             f(&TREE_NODES), f(&TREE_KEPT), 100.0 * f(&TREE_MOVED), T_TREE.load(Relaxed) as f64 / 1e6 / ts as f64, 100.0 * f(&DEEP_STEPS)));
        }
        // (a pack: how full its passes' arena got; what did not fit came from the driver, each time)
        for d in self.devs.iter().filter(|_| self.pack.is_some()) {
            out.push(format!("[arena on {}: {} MiB, {} used at the most, {} buffers past it]", d.gpu.name, d.arena.len() >> 20, d.arena.peak.load(Relaxed) >> 20,
                             d.arena.spills.load(Relaxed)));
        }
        let Some(p) = &self.prof else { return out };
        let m = p.lock().unwrap();
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        out.extend(v.iter().map(|(n, (s, c))| format!("[profile {n:<16} {s:>8.3} s {c:>8} calls {:>8.3} ms/token]", s * 1000.0 / (tokens + 1) as f64)));
        out
    }

    /// The prompt cache's words for a Basalt pack's keys and values and its own drafter's ("" for a GGUF's)
    pub fn pack_tag(&self) -> String {
        let kv = match (&self.pack_embd, self.pack) {
            (None, _) => "",
            (_, Some(p)) if p.a8 => " nvfp4-w8a8",
            _ => " nvfp4",
        };
        format!("{kv}{}", if self.dflash.as_ref().is_some_and(|d| d.nv) { " nvfp4-dflash" } else { "" })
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

    /// The most rows the decode path takes in this pass
    fn maxv(&self) -> usize {
        self.maxv.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The GPU the kernels go to now
    fn dev(&self) -> &Dev {
        &self.devs[self.cur.load(std::sync::atomic::Ordering::Relaxed)]
    }

    fn on(&self, i: usize) {
        self.cur.store(i, std::sync::atomic::Ordering::Relaxed);
    }

    fn arena(&self) -> &Arena {
        &self.dev().arena
    }

    fn raw(&self) -> *mut std::ffi::c_void {
        self.dev().gpu.raw()
    }

    /// x (rows of the GPU it is on) onto GPU `to`: a buffer of that GPU's arena
    fn hop(&self, x: &DevBuf, to: usize) -> Result<DevBuf> {
        self.on(to);
        let y = self.arena().bytes(x.len)?;
        let mut st = self.staging.lock().unwrap();
        if st.len() < x.len {
            st.resize(x.len, 0);
        }
        y.copy_from_peer(x, &mut st)?;
        Ok(y)
    }

    /// y [t, rows] = x [t, cols] . W^T through half (prompt rows): `widen(r0, nr, dst)` writes the matrix's rows r0..r0 + nr
    /// as halfs to dst; a matrix larger than the half buffer goes a slice of rows at a time into its columns of y (the
    /// drafter's fc, 6656 x 33280, is 443 MB in half against the target's largest 266 MB), the same products
    fn widened(&self, rows: usize, cols: usize, x: &DevBuf, t: usize, y: &DevBuf, widen: impl Fn(usize, usize, *mut u16) -> Result<()>) -> Result<()> {
        let k = self.k;
        let w16 = &self.dev().w16;
        let per = (w16.len / (cols * 2)) / 16 * 16;
        if per == 0 {
            return Err(e(format!("a {rows}x{cols} matrix's 16 rows past the half buffer")));
        }
        let xh = self.arena().bytes(t * cols * 2)?;
        // SAFETY: x [t, cols] -> half.
        self.op("x to half", || unsafe { (k.to_f16)(self.raw(), x.fp(), xh.ptr().cast(), (t * cols) as i64) })?;
        let mut r0 = 0;
        while r0 < rows {
            let nr = per.min(rows - r0);
            widen(r0, nr, w16.ptr().cast())?;
            // SAFETY: y's columns r0.. [t, nr] (rows `rows` apart) = xh . w16^T.
            self.op("gemm f16", || unsafe {
                (k.gemm_f16)(self.raw(), t as i64, nr as i64, cols as i64, xh.ptr().cast(), cols as i64, w16.ptr().cast(), y.fp().add(r0), rows as i64, 0)
            })?;
            r0 += nr;
        }
        Ok(())
    }

    /// y [t, w.rows] = x [t, w.cols] . W^T; `xq`: x already in the silo's split Q8 layout (decode rows)
    fn matmul(&self, w: &Mat, x: &DevBuf, xq: Option<&DevBuf>, t: usize, y: &DevBuf) -> Result<()> {
        let k = self.k;
        if let Some(nv) = w.nv {
            return self.matmul_pack(w, nv, x, xq, t, y);
        }
        let (n, kk) = (w.rows as i64, w.cols as i64);
        let (rows, cols) = (w.rows, w.cols);
        if w.ty == GType::F32 {
            // SAFETY: x [t, cols], the matrix [rows, cols] float32, y [t, rows].
            return self.op("gemm", || unsafe { (k.gemm)(self.raw(), t as i64, n, kk, x.fp(), kk, w.buf.fp(), y.fp(), n, 0) });
        }
        if let (true, Some(s)) = (w.kr, self.silo) {
            let ty = w.ty.code() as c_int;
            if t <= self.maxv() {
                let own;
                let xqb = match xq {
                    Some(q) => q,
                    None => {
                        // SAFETY: arithmetic only.
                        own = self.arena().bytes(unsafe { (s.xq_bytes)(kk, t as i64) })?;
                        // SAFETY: x [t, cols] -> its split Q8 form.
                        self.op("xq silo", || unsafe { (s.xq)(self.raw(), x.fp(), std::ptr::null(), 0, own.ptr(), kk, t as i64) })?;
                        &own
                    }
                };
                // SAFETY: the repacked rows, x's split form, y [t, rows].
                return self.op("kq mmvq silo", || unsafe { (s.kr_mmvq)(self.raw(), ty, w.buf.ptr(), xqb.ptr(), y.fp(), kk, n, t as i64) });
            }
            // SAFETY: arithmetic only.
            let rb = unsafe { (s.kr_row_bytes)(ty, kk) };
            return self.widened(rows, cols, x, t, y, |r0, nr, dst| {
                let wv = w.buf.view(r0 * rb, nr * rb)?;
                // SAFETY: rows r0.. of the repacked rows -> nr x cols halfs in dst.
                self.op("kq f16 silo", || unsafe { (s.kr_f16)(self.raw(), ty, wv.ptr(), nr as i64, kk, dst) })
            });
        }
        if let (Some(sc), Some(s)) = (&w.scales, self.silo) {
            if t <= self.maxv() {
                let own;
                let xqb = match xq {
                    Some(q) => q,
                    None => {
                        // SAFETY: arithmetic only.
                        own = self.arena().bytes(unsafe { (s.xq_bytes)(kk, t as i64) })?;
                        // SAFETY: x [t, cols] -> its split Q8 form.
                        self.op("xq silo", || unsafe { (s.xq)(self.raw(), x.fp(), std::ptr::null(), 0, own.ptr(), kk, t as i64) })?;
                        &own
                    }
                };
                // SAFETY: the repacked matrix (quants, scales), x's split form, y [t, rows].
                return self.op("mmvq silo", || unsafe { (s.mmvq)(self.raw(), w.buf.ptr(), sc.ptr(), xqb.ptr(), y.fp(), kk, n, t as i64) });
            }
            // (a matrix's rows r0.. are views of its quants and its scales, as the stacked parts are)
            return self.widened(rows, cols, x, t, y, |r0, nr, dst| {
                let (qv, sv) = (w.buf.view(r0 * cols, nr * cols)?, sc.view(r0 * (cols / 32) * 2, nr * (cols / 32) * 2)?);
                // SAFETY: rows r0.. of the repacked matrix -> nr x cols halfs in dst.
                self.op("q8r f16 silo", || unsafe { (s.q8r_f16)(self.raw(), qv.ptr(), sv.ptr(), nr as i64, kk, dst) })
            });
        }
        // SAFETY: arithmetic only.
        let mmvq = unsafe { (k.mmvq_supported)(w.ty.code() as i32) } != 0;
        if t <= 8 && mmvq {
            // SAFETY: arithmetic only.
            let q8 = unsafe { (k.q8_1_bytes)(kk, t as i64) };
            let qb = self.arena().bytes(q8)?;
            // SAFETY: x [t, cols] float32 -> its Q8_1 blocks; then the product from the stored blocks.
            self.op("quantize", || unsafe { (k.quantize_q8_1)(self.raw(), x.fp(), qb.ptr(), kk, t as i64) })?;
            return self.op("mmvq", || unsafe { (k.mmvq)(self.raw(), w.ty.code() as i32, w.buf.ptr(), qb.ptr(), y.fp(), kk, n, t as i64) });
        }
        // the matrix expanded to half (directly, or through float32), x to half, then the half product
        let elems = rows * cols;
        if elems * 2 > self.dev().w16.len {
            return Err(e(format!("a {rows}x{cols} matrix past the half buffer")));
        }
        // SAFETY: the matrix's blocks -> rows x cols halfs in w16 (non-zero: a type it does not expand directly).
        let rc = unsafe { (k.dequant_f16)(self.raw(), w.ty.code() as i32, w.buf.ptr(), elems as i64, self.dev().w16.ptr().cast()) };
        if rc != 0 {
            let f = self.arena().f32(elems)?;
            // SAFETY: the blocks -> float32, then -> half.
            self.op("dequant", || unsafe { (k.dequant)(self.raw(), w.ty.code() as i32, w.buf.ptr(), elems, f.fp()) })?;
            self.op("to half", || unsafe { (k.to_f16)(self.raw(), f.fp(), self.dev().w16.ptr().cast(), elems as i64) })?;
        }
        let xh = self.arena().bytes(t * cols * 2)?;
        // SAFETY: x [t, cols] -> half; then y [t, rows] = xh . w16^T.
        self.op("x to half", || unsafe { (k.to_f16)(self.raw(), x.fp(), xh.ptr().cast(), (t * cols) as i64) })?;
        self.op("gemm f16", || unsafe { (k.gemm_f16)(self.raw(), t as i64, n, kk, xh.ptr().cast(), kk, self.dev().w16.ptr().cast(), y.fp(), n, 0) })
    }

    fn rms(&self, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize, c: usize, eps: f32) -> Result<()> {
        // SAFETY: x and y [rows, c], w c floats.
        self.op("rms norm", || unsafe { (self.k.rms_norm)(self.raw(), x.fp(), w.fp(), y.fp(), rows as i64, c as i64, eps) })
    }

    /// The tokens' embeddings [t, n_embd] (their rows read from the file, expanded on the GPU)
    fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let g = &self.g;
        if let Some(m) = &self.pack_embd {
            let x = self.embed_pack(m, tokens)?;
            if tokens.iter().any(|t| vision::is_image(*t)) {
                self.put_images(tokens, &x)?;
            }
            return Ok(x);
        }
        let row = self.embd.ty.bytes(g.n_embd as u64).ok_or_else(|| e("the embedding's row size"))? as usize;
        let mut raw = vec![0u8; tokens.len() * row];
        for (i, t) in tokens.iter().enumerate() {
            // (a picture's cell: a stand-in row here, its own written below)
            let t = if vision::is_image(*t) { &0 } else { t };
            if *t as usize >= g.vocab {
                return Err(e(format!("token {t} past the vocabulary ({})", g.vocab)));
            }
            self.file.read_into(&self.embd, *t as u64 * row as u64, &mut raw[i * row..(i + 1) * row]).map_err(|x| e(x.0))?;
        }
        let src = self.arena().bytes(raw.len())?;
        // in queue order through the pinned upload ring (no wait for the GPU; a prompt chunk's rows wait)
        src.write_async(0, &raw)?;
        let x = self.arena().f32(tokens.len() * g.n_embd)?;
        // SAFETY: the rows' blocks -> float32.
        self.op("dequant", || unsafe { (self.k.dequant)(self.raw(), self.embd.ty.code() as i32, src.ptr(), tokens.len() * g.n_embd, x.fp()) })?;
        if tokens.iter().any(|t| vision::is_image(*t)) {
            self.put_images(tokens, &x)?;
        }
        Ok(x)
    }

    /// The pictures' rows written over x ([t][n_embd]) at their cells among `tokens` (made already: `image_rows`)
    fn put_images(&self, tokens: &[u32], x: &DevBuf) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_MG_VISION)"))?;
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
            let bytes: Vec<u8> = rows[a..b].iter().flat_map(|v| v.to_le_bytes()).collect();
            x.write(i * ne * 4, &bytes)?;
            i = j;
        }
        Ok(())
    }

    /// Layer `l`'s attention on h [t, n_embd] (normed; or `xq`, its split Q8 form, for decode rows with the silo): its
    /// output [t, n_embd], before the post norm
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, l: usize, a: &Layer, kc: &DevBuf, vc: &DevBuf, cap: usize, h: &DevBuf, xq: Option<&DevBuf>, t: usize, p0: usize, tap: Tap,
                 tree: Option<&TreeDev>) -> Result<DevBuf> {
        let (g, k) = (&self.g, self.k);
        let (hq, hk, d) = (g.heads, g.heads_kv, g.head);
        let (qd, kd) = (hq * d, hk * d);
        // the queries' and keys' rows before their norms: where they start and their stride (floats), when they are
        // read from the four's product in place (more rows: the norms read its columns, no copy)
        let mut qk_src: Option<(*const f32, i64, *const f32, i64)> = None;
        // the joined kernels (fuse.cpp): q / k norms and rotations, v and the caches' store in one launch from the stacked
        // product's rows in place, the gate quantized from there too (the same bits)
        let joined = match (&a.qkvg, xq, self.silo) {
            (Some(all), Some(_), Some(s)) if fuse_on() && a.o.packed() && self.joined(t) => s.qkv_rope.map(|f| (all, f)).filter(|_| s.xq_s.is_some() || self.pack.is_some()),
            _ => None,
        };
        // (the stacked rows and their stride, for the joined kernels)
        let mut stacked: Option<(DevBuf, usize)> = None;
        let (q, kr, vr, gate) = match (&a.qkvg, xq) {
            (Some(all), Some(x)) if joined.is_some() => {
                let y = self.arena().f32(t * all.rows)?;
                self.matmul(all, h, Some(x), t, &y)?;
                let (q, kr, vr) = (self.arena().f32(t * qd)?, self.arena().f32(t * kd)?, self.arena().f32(t * kd)?);
                let gate = y.view((qd + 2 * kd) * 4, 4)?;
                stacked = Some((y, all.rows));
                (q, kr, vr, gate)
            }
            (Some(all), Some(x)) => {
                // one product for the four (a row's results the same as theirs apart); more rows: v's and the gate's
                // columns out, q and k normed from theirs
                let y = self.arena().f32(t * all.rows)?;
                self.matmul(all, h, Some(x), t, &y)?;
                if t == 1 {
                    (y.view(0, qd * 4)?, y.view(qd * 4, kd * 4)?, y.view((qd + kd) * 4, kd * 4)?, y.view((qd + 2 * kd) * 4, qd * 4)?)
                } else {
                    let parts = [(kd, qd + kd), (qd, qd + 2 * kd)].map(|(n, c0)| -> Result<DevBuf> {
                        let b = self.arena().f32(t * n)?;
                        // SAFETY: y [t, all.rows] -> b [t, n].
                        self.op("cols", || unsafe { (k.get_cols)(self.raw(), y.fp(), b.fp(), t as i64, n as i64, all.rows as i64, c0 as i64) })?;
                        Ok(b)
                    });
                    let [vr, gate] = parts;
                    // SAFETY: q's and k's columns of y [t, all.rows].
                    qk_src = Some((y.fp(), all.rows as i64, unsafe { y.fp().add(qd) }, all.rows as i64));
                    (self.arena().f32(t * qd)?, self.arena().f32(t * kd)?, vr?, gate?)
                }
            }
            _ => {
                let (q, kr, vr, gate) = (self.arena().f32(t * qd)?, self.arena().f32(t * kd)?, self.arena().f32(t * kd)?, self.arena().f32(t * qd)?);
                self.matmul(&a.q, h, xq, t, &q)?;
                self.matmul(&a.k, h, xq, t, &kr)?;
                self.matmul(&a.v, h, xq, t, &vr)?;
                self.matmul(&a.gate, h, xq, t, &gate)?;
                (q, kr, vr, gate)
            }
        };
        let (qs, qst, ks, kst) = qk_src.unwrap_or((q.fp(), qd as i64, kr.fp(), kd as i64));
        let rope = g.swa[l] as c_int;
        let win = g.win(l) as i64;
        let att = self.arena().f32(t * qd)?;
        // SAFETY: the rows and caches as named in mg.h.
        // a tree's rows: its table on this GPU (positions by depth)
        let tt = match tree {
            Some(tr) => Some((tr, tr.table[self.cur.load(std::sync::atomic::Ordering::Relaxed)].as_ref().ok_or_else(|| e("a tree's table on this GPU"))?,
                              self.silo.ok_or_else(|| e("draft trees need the silo"))?)),
            None => None,
        };
        // a layer whose caches are TurboQuant rows stores them below (from k and v); the others' halves stored by the joined
        // kernel
        let tq_layer = self.kvq.is_some() && self.silo.is_some() && self.dev().tq.is_some() && layer_tq(g, l, self.kvq);
        let stored = match (&stacked, joined) {
            (Some((y, ys)), Some((_, qkv))) => {
                let dp = tt.map_or(std::ptr::null(), |(_, tab, _)| tab.ptr() as *const i32);
                let (kp, vp) = if tq_layer { (std::ptr::null_mut(), std::ptr::null_mut()) } else { (kc.ptr(), vc.ptr()) };
                // SAFETY: y [t, ys] (q, k, v, gate columns), the depths (nullable) on the device, q [t, qd], k / v [t, kd], the
                // caches [hk][cap][128] halves (null: not stored).
                self.op("qkv rope silo", || unsafe {
                    qkv(self.raw(), y.fp(), *ys as i64, t as i64, hq as i64, hk as i64, d as i64, a.q_norm.fp(), a.k_norm.fp(), g.eps, g.swa[l] as c_int,
                        g.theta, p0 as i64, dp, q.fp(), kr.fp(), vr.fp(), kp, vp, cap as i64)
                })?;
                !tq_layer
            }
            _ => false,
        };
        unsafe {
            match tt {
                _ if stacked.is_some() => {}
                Some((_, tab, s)) => {
                    // SAFETY: as qk_norm_rope, the depths [t] int32 first in the table.
                    let dp = tab.ptr() as *const i32;
                    self.op("q norm rope tree", || (s.tree_rope)(self.raw(), qs, qst, q.fp(), qd as i64, t as i64, hq as i64, d as i64, a.q_norm.fp(),
                                                                  g.eps, rope, g.theta, p0 as i64, dp))?;
                    self.op("k norm rope tree", || (s.tree_rope)(self.raw(), ks, kst, kr.fp(), kd as i64, t as i64, hk as i64, d as i64, a.k_norm.fp(),
                                                                  g.eps, rope, g.theta, p0 as i64, dp))?;
                }
                None => {
                    self.op("q norm rope", || (k.qk_norm_rope)(self.raw(), qs, qst, q.fp(), qd as i64, t as i64, hq as i64, d as i64, a.q_norm.fp(),
                                                               g.eps, rope, g.theta, p0 as i64))?;
                    self.op("k norm rope", || (k.qk_norm_rope)(self.raw(), ks, kst, kr.fp(), kd as i64, t as i64, hk as i64, d as i64, a.k_norm.fp(),
                                                               g.eps, rope, g.theta, p0 as i64))?;
                }
            }
            // llama.cpp's names: after the rotation on the windowed layers, after the norm on the full ones
            let stage = if g.swa[l] { "rope" } else { "normed" };
            tap(&format!("Qcur_{stage}-{l}"), &q)?;
            tap(&format!("Kcur_{stage}-{l}"), &kr)?;
            tap(&format!("Vcur-{l}"), &vr)?;
            if let (Some(bits), Some(s), Some(tabs), true) = (self.kvq, self.silo, self.dev().tq.as_ref(), layer_tq(g, l, self.kvq)) {
                // TurboQuant rows: stored, the queries rotated by the keys' rotation, the output back from the values'
                let (kb, vb, kt, vt) = (bits.keys as c_int, bits.values as c_int, tabs[0].fp(), tabs[1].fp());
                let per = hk * d * 4;
                let kmu = self.dev().kmu.as_ref().map(|m| m.view(l * per, per)).transpose()?;
                let kmp = kmu.as_ref().map_or(std::ptr::null(), |m| m.fp() as *const f32);
                self.op("tq store", || (s.tq_store)(self.raw(), kb, vb, kr.fp(), vr.fp(), kmp, t as i64, hk as i64, cap as i64, p0 as i64, kt, vt, kc.ptr(),
                                                    vc.ptr()))?;
                self.op("tq rotate", || (s.tq_rotate)(self.raw(), q.fp(), (t * hq) as i64, kt, 0))?;
                if let Some((tr, tab, _)) = tt {
                    let part = self.arena().f32((s.attn_tree_scratch)(t as i64, hq as i64, hk as i64, d as i64, p0 as i64, win, tr.dep.as_ptr()) as usize)?;
                    self.op("attention tree tq", || (s.tq_attn_tree)(self.raw(), kb, vb, q.fp(), kc.ptr(), vc.ptr(), t as i64, hq as i64, hk as i64, d as i64,
                                                                   cap as i64, p0 as i64, win, att.fp(), part.fp(), kt, vt, tr.dep.as_ptr(),
                                                                   tab.ptr() as *const i32))?;
                } else if self.attn_pack(&q, kc, vc, Some(tabs), t, cap, p0, win, &att)? {
                } else if (s.attn_prompt_supported)(t as i64, hq as i64, hk as i64, d as i64) != 0 {
                    self.op("attention tq", || (s.tq_attn_prompt)(self.raw(), kb, vb, q.fp(), kc.ptr(), vc.ptr(), t as i64, hq as i64, hk as i64, d as i64,
                                                                 cap as i64, p0 as i64, win, att.fp(), kt, vt))?;
                } else {
                    let part = self.arena().f32((s.attn_decode_scratch)(t as i64, hq as i64, hk as i64, d as i64, p0 as i64, win) as usize)?;
                    self.op("attention dec tq", || (s.tq_attn_decode)(self.raw(), kb, vb, q.fp(), kc.ptr(), vc.ptr(), t as i64, hq as i64, hk as i64, d as i64,
                                                                     cap as i64, p0 as i64, win, att.fp(), part.fp(), kt, vt))?;
                }
                self.op("tq rotate", || (s.tq_rotate)(self.raw(), att.fp(), (t * hq) as i64, vt, 1))?;
            } else {
                if !stored {
                    self.op("kv store", || (k.kv_store)(self.raw(), kr.fp(), vr.fp(), t as i64, hk as i64, d as i64, cap as i64, p0 as i64, kc.ptr(), vc.ptr()))?;
                }
                if let Some((tr, tab, s)) = tt {
                    // a tree's nodes: each its context and its ancestors
                    let part = self.arena().f32((s.attn_tree_scratch)(t as i64, hq as i64, hk as i64, d as i64, p0 as i64, win, tr.dep.as_ptr()) as usize)?;
                    self.op("attention tree", || (s.attn_tree)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), t as i64, hq as i64, hk as i64, d as i64, cap as i64,
                                                               p0 as i64, win, att.fp(), part.fp(), tr.dep.as_ptr(), tab.ptr() as *const i32))?;
                } else if self.attn_pack(&q, kc, vc, None, t, cap, p0, win, &att)? {
                } else {
                match self.silo.filter(|s| (s.attn_prompt_supported)(t as i64, hq as i64, hk as i64, d as i64) != 0) {
                    // the silo's flash attention on XMX (prompt rows)
                    Some(s) => self.op("attention silo", || (s.attn_prompt)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), t as i64, hq as i64, hk as i64, d as i64,
                                                                           cap as i64, p0 as i64, win, att.fp()))?,
                    // and its split form for decode rows (a verify pass's: each row as its one-row pass)
                    None if self.silo.is_some_and(|s| (s.attn_decode_supported)(t as i64, hq as i64, hk as i64, d as i64) != 0) => {
                        let s = self.silo.ok_or_else(|| e("the silo"))?;
                        let part = self.arena().f32((s.attn_decode_scratch)(t as i64, hq as i64, hk as i64, d as i64, p0 as i64, win) as usize)?;
                        self.op("attention dec silo", || (s.attn_decode)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), t as i64, hq as i64, hk as i64, d as i64,
                                                                         cap as i64, p0 as i64, win, att.fp(), part.fp()))?;
                    }
                    None => {
                        let sc = (k.attn_scratch)(t as i64, hq as i64, hk as i64, d as i64, p0 as i64, win, 1) as usize;
                        let part = if sc > 0 { Some(self.arena().f32(sc)?) } else { None };
                        self.op("attention", || (k.attn)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), t as i64, hq as i64, hk as i64, d as i64, cap as i64, p0 as i64,
                                                         win, 1, att.fp(), part.as_ref().map_or(std::ptr::null_mut(), |p| p.fp())))?;
                    }
                }
                }
            }
        }
        tap(&format!("attn_out-{l}"), &att)?;
        let out = self.arena().f32(t * g.n_embd)?;
        match self.silo.filter(|_| self.joined(t) && a.o.packed()) {
            Some(_) => {
                // the gate applied as the output projection's input is made in its products' form
                let xo = self.arena().bytes(self.act_bytes(qd, t))?;
                match &stacked {
                    // SAFETY: the gate's columns of the stacked rows y [t, ys], in place.
                    Some((y, ys)) => self.act_x(att.fp(), qd, unsafe { y.fp().add(qd + 2 * kd) }, *ys, 1, &xo, qd, t)?,
                    None => self.act_x(att.fp(), qd, gate.fp(), qd, 1, &xo, qd, t)?,
                }
                self.matmul(&a.o, &att, Some(&xo), t, &out)?;
            }
            None => {
                // SAFETY: att and gate [t, qd].
                self.op("output gate", || unsafe { (k.gate_mul)(self.raw(), att.fp(), gate.fp(), (t * qd) as i64) })?;
                self.matmul(&a.o, &att, None, t, &out)?;
            }
        }
        Ok(out)
    }

    /// The post norm into the residual, then the next norm (`next`: its weight and eps) as `norm_in` makes it - one launch
    /// for decode rows with the silo, the split Q8 form into `into` when given (else the arena)
    #[allow(clippy::too_many_arguments)]
    fn post_norm(&self, out: &DevBuf, w: &DevBuf, x: &DevBuf, next: &DevBuf, eps: f32, h: &DevBuf, t: usize, into: Option<&DevBuf>)
                 -> Result<Option<DevBuf>> {
        let ne = self.g.n_embd;
        match self.silo.filter(|_| self.joined(t) && self.xq_ok) {
            Some(s) => {
                let bytes = self.act_bytes(ne, t);
                let xq = match into {
                    Some(b) => b.view(0, bytes)?,
                    None => self.arena().bytes(bytes)?,
                };
                if let Some(p) = self.pack {
                    // SAFETY: out and x [t, ne], the weights ne floats -> x updated, the next norm in the pack's form.
                    self.op("post rms x form", || unsafe {
                        (p.p.post_rms_x)(self.raw(), p.form(t), out.fp(), w.fp(), POST_EPS, x.fp(), next.fp(), eps, xq.ptr(), t as i64, ne as i64)
                    })?;
                    return Ok(Some(xq));
                }
                // (the joined form: a row's elements in registers, the same bits)
                let f = s.post_rms_xq_r.filter(|_| fuse_on() && ne <= 8192).unwrap_or(s.post_rms_xq);
                // SAFETY: out and x [t, ne], the weights ne floats -> x updated, the next norm's split Q8 form.
                self.op("post rms xq silo", || unsafe { f(self.raw(), out.fp(), w.fp(), POST_EPS, x.fp(), next.fp(), eps, xq.ptr(), t as i64, ne as i64) })?;
                Ok(Some(xq))
            }
            None => {
                self.post(out, w, x, t)?;
                self.rms(x, next, h, t, ne, eps)?;
                Ok(None)
            }
        }
    }

    /// The post norm into the residual: x [t, n_embd] += rms(out) * w
    fn post(&self, out: &DevBuf, w: &DevBuf, x: &DevBuf, t: usize) -> Result<()> {
        // SAFETY: out and x [t, n_embd], w n_embd floats.
        self.op("post norm add", || unsafe { (self.k.rms_add)(self.raw(), out.fp(), w.fp(), x.fp(), t as i64, self.g.n_embd as i64, POST_EPS) })
    }

    /// x [t, n_embd] normed by w: as floats into h, or (decode rows with the silo) straight to its split Q8 form
    fn norm_in(&self, x: &DevBuf, w: &DevBuf, h: &DevBuf, t: usize) -> Result<Option<DevBuf>> {
        let ne = self.g.n_embd;
        match self.silo.filter(|_| self.joined(t) && self.xq_ok) {
            Some(s) => {
                let xq = self.arena().bytes(self.act_bytes(ne, t))?;
                if let Some(p) = self.pack {
                    // SAFETY: x [t, ne], w ne floats -> the normed rows in the pack's form.
                    self.op("rms x form", || unsafe { (p.p.rms_x)(self.raw(), p.form(t), x.fp(), w.fp(), self.g.eps, xq.ptr(), t as i64, ne as i64) })?;
                    return Ok(Some(xq));
                }
                // SAFETY: x [t, ne], w ne floats -> the normed rows' split Q8 form.
                self.op("rms xq silo", || unsafe { (s.rms_xq)(self.raw(), x.fp(), w.fp(), std::ptr::null_mut(), xq.ptr(), t as i64, ne as i64, self.g.eps) })?;
                Ok(Some(xq))
            }
            None => {
                self.rms(x, w, h, t, ne, self.g.eps)?;
                Ok(None)
            }
        }
    }

    /// Layer `l`'s SwiGLU on its normed input (h, or its split Q8 form `xq`): its output [t, n_embd], before the post norm
    #[allow(clippy::too_many_arguments)]
    fn ffn(&self, ly: &Layer, xq: Option<DevBuf>, h: &DevBuf, fg: &DevBuf, fu: &DevBuf, out: &DevBuf, t: usize) -> Result<()> {
        let g = &self.g;
        if let (Some(p), Some(gu), Some(xa)) = (self.pack, &ly.gu, &xq) {
            match p.form(t) {
                ffi::INT8 => return self.ffn_pack8(gu, &ly.ffn_down, xa, out, t),
                ffi::TILES => return self.ffn_pack(gu, &ly.ffn_down, xa, h, out, t),
                _ => {}
            }
            let y = self.arena().f32(t * gu.rows)?;
            self.matmul(gu, h, Some(xa), t, &y)?;
            let xd = self.arena().bytes(self.act_bytes(g.n_ff, t))?;
            // SAFETY: y [t, 2 n_ff]: the gate's columns then the up's.
            self.act_x(y.fp(), gu.rows, unsafe { y.fp().add(g.n_ff) }, gu.rows, 2, &xd, g.n_ff, t)?;
            return self.matmul(&ly.ffn_down, h, Some(&xd), t, out);
        }
        let joined = self.silo.and_then(|s| s.xq_s).filter(|_| fuse_on() && t > 1 && ly.ffn_down.packed());
        let (gv, uv) = match (&ly.gu, &xq) {
            (Some(all), Some(q)) if joined.is_some() => {
                let y = self.arena().f32(t * all.rows)?;
                self.matmul(all, h, Some(q), t, &y)?;
                let (s, xqs) = (self.silo.ok_or_else(|| e("the silo"))?, joined.ok_or_else(|| e("the joined quantize"))?);
                // SAFETY: arithmetic only.
                let xd = self.arena().bytes(unsafe { (s.xq_bytes)(g.n_ff as i64, t as i64) })?;
                // SAFETY: y [t, 2 n_ff]: the gate's columns then the up's -> silu(gate) * up in the split Q8 form.
                self.op("swiglu xq silo", || unsafe {
                    xqs(self.raw(), y.fp(), all.rows as i64, y.fp().add(g.n_ff), all.rows as i64, 2, xd.ptr(), g.n_ff as i64, t as i64)
                })?;
                return self.matmul(&ly.ffn_down, fg, Some(&xd), t, out);
            }
            (Some(all), Some(q)) => {
                let y = self.arena().f32(t * all.rows)?;
                self.matmul(all, h, Some(q), t, &y)?;
                if t == 1 {
                    (y.view(0, g.n_ff * 4)?, y.view(g.n_ff * 4, g.n_ff * 4)?)
                } else {
                    for (b, c0) in [(fg, 0), (fu, g.n_ff)] {
                        // SAFETY: y [t, 2 n_ff] -> b [t, n_ff].
                        self.op("cols", || unsafe { (self.k.get_cols)(self.raw(), y.fp(), b.fp(), t as i64, g.n_ff as i64, all.rows as i64, c0 as i64) })?;
                    }
                    (fg.view(0, t * g.n_ff * 4)?, fu.view(0, t * g.n_ff * 4)?)
                }
            }
            _ => {
                self.matmul(&ly.ffn_gate, h, xq.as_ref(), t, fg)?;
                self.matmul(&ly.ffn_up, h, xq.as_ref(), t, fu)?;
                (fg.view(0, t * g.n_ff * 4)?, fu.view(0, t * g.n_ff * 4)?)
            }
        };
        let nf = t * g.n_ff;
        match self.silo.filter(|_| t <= self.maxv() && ly.ffn_down.packed()) {
            Some(s) => {
                // SAFETY: arithmetic only.
                let xd = self.arena().bytes(unsafe { (s.xq_bytes)(g.n_ff as i64, t as i64) })?;
                // SAFETY: gate and up [t, n_ff] -> silu(gate) * up in the split Q8 form.
                self.op("swiglu xq silo", || unsafe { (s.xq)(self.raw(), gv.fp(), uv.fp(), 2, xd.ptr(), g.n_ff as i64, t as i64) })?;
                self.matmul(&ly.ffn_down, fg, Some(&xd), t, out)
            }
            None => {
                // SAFETY: n floats each.
                self.op("swiglu", || unsafe { (self.k.swiglu_clamp)(self.raw(), gv.fp(), uv.fp(), gv.fp(), nf as i64, f32::INFINITY) })?;
                self.matmul(&ly.ffn_down, &gv, None, t, out)
            }
        }
    }

    /// One pass of at most a chunk: the last `n_out` rows' logits
    fn pass(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        self.pass_in(s, tokens, n_out, tap)
    }

    /// `pass` with the work lock held; with the drafter the target's features of every row go into its caches
    fn pass_in(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        match self.pass_out(s, tokens, n_out, Pick::Logits, tap, None)?.0 {
            Out::Logits(l) => Ok(l),
            _ => Err(e("a pass's logits")),
        }
    }

    /// A pass's last `n_out` rows: their logits, or (`pick`: a decoder whose logits nothing reads) only each one's token,
    /// picked on the GPU - the argmax (greedy), or a draw - or each one's 256 likeliest. `tree`: the rows are a draft
    /// tree's nodes (tree::Tree; at most 32): their positions by depth, each attending to its ancestors, and the
    /// drafter's features are not injected but handed back (the step injects the accepted path's)
    fn pass_out(&self, s: &mut Session, tokens: &[u32], n_out: usize, pick: Pick, tap: Tap, tree: Option<&tree::Tree>) -> Result<(Out, Option<DevBuf>)> {
        let g = &self.g;
        let t = tokens.len();
        if t == 0 {
            return Err(e("an empty pass"));
        }
        if tree.is_some_and(|tr| tr.nodes.len() != t || t > MAXV_TREE) {
            return Err(e(format!("a tree pass of {t} rows")));
        }
        // a tree's pass: the decode path for its rows (up to 32), restored after
        struct Rows<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for Rows<'_> {
            fn drop(&mut self) {
                self.0.store(MAXV, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let _rows = tree.map(|_| {
            self.maxv.store(MAXV_TREE, std::sync::atomic::Ordering::Relaxed);
            Rows(&self.maxv)
        });
        if t > self.chunk {
            return Err(e(format!("a pass of {t} rows; it takes {}", self.chunk)));
        }
        if s.pos + t > s.max_ctx {
            return Err(e(format!("the context is full ({} of {})", s.pos + t, s.max_ctx)));
        }
        // the pictures' rows first (the tower runs in the first GPU's arena)
        if tokens.iter().any(|t| vision::is_image(*t)) {
            self.image_rows_for(tokens)?;
        }
        for d in &self.devs {
            d.arena.reset();
        }
        // a tree's table on each GPU of the layers (before any layer's arena mark)
        let tdev = match tree {
            Some(tr) => {
                let tab: Vec<u8> = tr.table().iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut table = Vec::with_capacity(self.devs.len());
                for (i, d) in self.devs.iter().enumerate() {
                    if self.layer_dev.contains(&i) {
                        let b = d.arena.bytes(tab.len())?;
                        b.write(0, &tab)?;
                        table.push(Some(b));
                    } else {
                        table.push(None);
                    }
                }
                Some(TreeDev { dep: tr.depths(), table })
            }
            None => None,
        };
        self.on(self.layer_dev[0]);
        let p0 = s.pos;
        let ne = g.n_embd;
        let emb = self.embed(tokens)?;
        let mut x = self.arena().f32(t * ne)?;
        self.rms(&emb, &self.ones, &x, t, ne, g.eps)?;
        tap("embd_norm", &x)?;
        let mut h = self.arena().f32(t * ne)?;
        // (a pack's silo keeps gate | up as one matrix: no rows of theirs apart)
        let nf = if self.pack.is_some() { 1 } else { t * g.n_ff };
        let mut ffn_g = self.arena().f32(nf)?;
        let mut ffn_u = self.arena().f32(nf)?;
        let mut pending: Option<DevBuf> = None;
        // the drafter's input: the rows' hidden states going into its target layers, side by side
        let feats = match &self.dflash {
            Some(d) => Some(self.devs[d.dev].arena.f32(t * d.targets.len() * ne)?),
            None => None,
        };
        let mut held: Vec<(usize, DevBuf)> = Vec::new();
        // a pack's prompt passes run the joined path too: one buffer a GPU for the rows a layer leaves the next (a new one a layer, as the few
        // rows of a decode pass take them, would be 0.7 to 1.4 GB of a 2,048-row pass's arena)
        let mut left: Option<DevBuf> = None;
        for (l, (ly, (kc, vc, cap))) in self.layers.iter().zip(s.layers.iter()).enumerate() {
            // the next GPU's layers: the rows cross over, its own buffers for them
            if self.layer_dev[l] != self.cur.load(std::sync::atomic::Ordering::Relaxed) {
                x = self.hop(&x, self.layer_dev[l])?;
                h = self.arena().f32(t * ne)?;
                ffn_g = self.arena().f32(nf)?;
                ffn_u = self.arena().f32(nf)?;
                left = None;
            }
            if let (Some(d), Some(f)) = (&self.dflash, &feats) {
                // arrived on the drafter's GPU: the features taken on the GPUs before come over (the hop has waited)
                if self.layer_dev[l] == d.dev && !held.is_empty() {
                    self.bring(d, f, &mut held, t)?;
                }
                if let Some(k) = d.targets.iter().position(|x| *x == l) {
                    if self.layer_dev[l] == d.dev {
                        self.capture(d, &x, f, k, t)?;
                    } else {
                        // a copy kept here until then (no wait in the middle of this GPU's layers)
                        let c = self.arena().bytes(t * ne * 4)?;
                        c.copy_within(0, &x, 0, t * ne * 4)?;
                        held.push((k, c));
                    }
                }
            }
            // where this layer's last step leaves the next layer's normed input (outside this layer's share of the arena)
            // (the layer reads what the one before left before it leaves its own)
            if self.pack.is_some() && left.is_none() {
                left = Some(self.arena().bytes(self.act_bytes(ne, t))?);
            }
            let carry = match (self.silo.filter(|_| self.joined(t)), &left) {
                (_, Some(b)) => Some(b.view(0, b.len)?),
                (Some(_), None) => Some(self.arena().bytes(self.act_bytes(ne, t))?),
                (None, None) => None,
            };
            let mark = self.arena().mark();
            // the attention's normed input: made by the layer before (its last step) when it could
            let xq = match pending.take() {
                Some(q) => Some(q),
                None => self.norm_in(&x, &ly.attn_norm, &h, t)?,
            };
            let out = self.attention(l, ly, kc, vc, *cap, &h, xq.as_ref(), t, p0, &mut *tap, tdev.as_ref())?;
            let xf = self.post_norm(&out, &ly.post_attn, &x, &ly.ffn_norm, g.eps, &h, t, None)?;
            tap(&format!("ffn_inp-{l}"), &x)?;
            self.ffn(ly, xf, &h, &ffn_g, &ffn_u, &out, t)?;
            // the next layer's norm with this one's last step, on the same GPU and outside this layer's arena share
            let next = self.layers.get(l + 1).filter(|_| self.layer_dev.get(l + 1) == Some(&self.layer_dev[l]));
            match (next, &carry) {
                (Some(nl), Some(c)) => pending = self.post_norm(&out, &ly.post_ffn, &x, &nl.attn_norm, g.eps, &h, t, Some(c))?,
                _ => self.post(&out, &ly.post_ffn, &x, t)?,
            }
            tap(&format!("l_out-{l}"), &x)?;
            self.arena().rewind(mark);
        }
        if let (Some(d), Some(f)) = (&self.dflash, &feats) {
            let ti = Instant::now();
            if !held.is_empty() {
                self.bring(d, f, &mut held, t)?;
            }
            // (a tree's: the step injects its path's rows)
            if tree.is_none() {
                self.inject(d, f, &s.draft, t, p0)?;
                if t <= self.maxv() {
                    self.dev().gpu.sync()?;
                    tick(&T_INJECT, ti);
                }
            }
            self.on(self.layer_dev[g.layers - 1]);
        }
        s.put_hist(p0, tokens);
        s.pos += t;
        s.last_rows = t;
        let feats = if tree.is_some() { feats } else { None };
        let n = n_out.clamp(1, t);
        let last = x.view((t - n) * ne * 4, n * ne * 4)?;
        let normed = self.arena().f32(n * ne)?;
        self.rms(&last, &self.output_norm, &normed, n, ne, g.eps)?;
        tap("result_norm", &normed)?;
        let v = self.output.rows;
        let logits = self.arena().f32(n * v)?;
        self.matmul(&self.output, &normed, None, n, &logits)?;
        let ints = |b: &[u8]| -> Vec<u32> { b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
        match pick {
            Pick::Argmax | Pick::Sample(_) => {
                let best = self.arena().bytes(n * 4)?;
                match pick {
                    Pick::Sample(ds) => {
                        // SAFETY: n x vocab floats; then each row's draw (row i at its position) into n int32.
                        self.op("softcap", || unsafe { (self.k.softcap)(self.raw(), logits.fp(), (n * v) as i64, g.logit_scale, g.softcap) })?;
                        let pos0 = (s.pos - n) as i64;
                        self.op("sample", || unsafe {
                            (self.k.sample)(self.raw(), logits.fp(), best.ptr().cast(), n as i64, v as i64, ds.temperature, ds.top_p, ds.seed, pos0)
                        })?;
                    }
                    // the multiplier and the cap change no argmax
                    // SAFETY: logits [n, vocab] -> n int32.
                    _ => self.op("argmax", || unsafe { (self.k.argmax)(self.raw(), logits.fp(), best.ptr().cast(), n as i64, v as i64) })?,
                }
                let mut b = vec![0u8; n * 4];
                best.read(0, &mut b)?;
                Ok((Out::Ids(ints(&b)), feats))
            }
            Pick::Top => {
                let sl = self.silo.ok_or_else(|| e("a pass's top tokens need the silo"))?;
                let (ids, vals) = (self.arena().bytes(n * 256 * 4)?, self.arena().f32(n * 256)?);
                // SAFETY: n x vocab floats capped; then each row's 256 largest into ids / vals [n][256].
                self.op("softcap", || unsafe { (self.k.softcap)(self.raw(), logits.fp(), (n * v) as i64, g.logit_scale, g.softcap) })?;
                self.op("top256", || unsafe { (sl.top256)(self.raw(), logits.fp(), ids.ptr().cast(), vals.fp(), n as i64, v as i64) })?;
                let mut b = vec![0u8; n * 256 * 4];
                ids.read(0, &mut b)?;
                Ok((Out::Top(ints(&b).into_iter().map(|x| x as i32).collect(), vals.to_f32()?), feats))
            }
            Pick::Logits => {
                // the output multiplier, then the soft cap
                // SAFETY: n x vocab floats.
                self.op("softcap", || unsafe { (self.k.softcap)(self.raw(), logits.fp(), (n * v) as i64, g.logit_scale, g.softcap) })?;
                let all = logits.to_f32()?;
                Ok((Out::Logits(all.chunks(v).map(|c| c.to_vec()).collect()), feats))
            }
        }
    }

    /// Rows x [t, n_embd] (of the GPU the pass is on) into columns k of the drafter's features (on its GPU)
    /// Rows x [t, n_embd] (on the drafter's GPU) into columns k of its features
    fn capture(&self, d: &Dflash, x: &DevBuf, f: &DevBuf, k: usize, t: usize) -> Result<()> {
        let (ne, nt) = (self.g.n_embd, d.targets.len());
        // SAFETY: x [t, ne], f [t, nt ne].
        self.op("features", || unsafe { (self.k.put_cols)(self.raw(), x.fp(), f.fp(), t as i64, ne as i64, (nt * ne) as i64, (k * ne) as i64) })
    }

    /// The features taken on the GPUs before the drafter's (each kept there) onto it, into their columns
    fn bring(&self, d: &Dflash, f: &DevBuf, held: &mut Vec<(usize, DevBuf)>, t: usize) -> Result<()> {
        let ne = self.g.n_embd;
        let mut st = self.staging.lock().unwrap();
        for (k, c) in held.drain(..) {
            let y = self.devs[d.dev].arena.bytes(t * ne * 4)?;
            if st.len() < y.len {
                st.resize(y.len, 0);
            }
            y.copy_from_peer(&c, &mut st)?;
            self.on(d.dev);
            self.capture(d, &y, f, k, t)?;
        }
        Ok(())
    }

    /// The drafter's caches at positions p0.. from the target's features f [t, targets x n_embd]: fc, its norm, then
    /// each layer's k (normed, rotated) and v
    fn inject(&self, d: &Dflash, f: &DevBuf, caches: &[(DevBuf, DevBuf, usize)], t: usize, p0: usize) -> Result<()> {
        let (g, k) = (&self.g, self.k);
        let ne = g.n_embd;
        self.on(d.dev);
        let gx = self.arena().f32(t * ne)?;
        self.matmul(&d.fc, f, None, t, &gx)?;
        let gn = self.arena().f32(if d.nv { 1 } else { t * ne })?;
        let gq = match self.silo.filter(|_| d.nv || t <= self.maxv()) {
            Some(_) if d.nv => Some(self.act_rms(&gx, &d.enc_norm, d.eps, ne, t)?),
            Some(sl) => {
                // SAFETY: arithmetic only.
                let xq = self.arena().bytes(unsafe { (sl.xq_bytes)(ne as i64, t as i64) })?;
                // SAFETY: gx [t, ne], the norm ne floats -> its split Q8 form.
                self.op("rms xq silo", || unsafe { (sl.rms_xq)(self.raw(), gx.fp(), d.enc_norm.fp(), std::ptr::null_mut(), xq.ptr(), t as i64, ne as i64, d.eps) })?;
                Some(xq)
            }
            None => {
                self.rms(&gx, &d.enc_norm, &gn, t, ne, d.eps)?;
                None
            }
        };
        let kd = d.heads_kv * g.head;
        for (dl, (kc, vc, cap)) in d.layers.iter().zip(caches) {
            let (kx, vx) = (self.arena().f32(t * kd)?, self.arena().f32(t * kd)?);
            self.matmul(&dl.k, &gn, gq.as_ref(), t, &kx)?;
            self.matmul(&dl.v, &gn, gq.as_ref(), t, &vx)?;
            // SAFETY: the rows and caches as named in mg.h.
            unsafe {
                self.op("draft k norm rope", || (k.qk_norm_rope)(self.raw(), kx.fp(), kd as i64, kx.fp(), kd as i64, t as i64, d.heads_kv as i64, g.head as i64,
                                                                 dl.k_norm.fp(), d.eps, 2, d.theta, p0 as i64))?;
                self.op("draft kv store", || (k.kv_store)(self.raw(), kx.fp(), vx.fp(), t as i64, d.heads_kv as i64, g.head as i64, *cap as i64, p0 as i64,
                                                          kc.ptr(), vc.ptr()))?;
            }
        }
        Ok(())
    }

    /// Drafts for the positions after `tail` (committed at s.pos, not fed): one pass of the drafter over [tail, MASK..]
    /// at s.pos.., the block's argmaxes after its first (DFlash2: the selector's walk, and its lattice for a tree)
    fn draft_in(&self, s: &Session, tail: u32) -> Result<(Vec<u32>, Option<tree::Lattice>)> {
        let Some(d) = &self.dflash else { return Ok((Vec::new(), None)) };
        let nd = self.drafts.min(s.max_ctx.saturating_sub(s.pos + 1));
        if nd == 0 {
            return Ok((Vec::new(), None));
        }
        let (g, k) = (&self.g, self.k);
        let sl = self.silo.ok_or_else(|| e("drafts need the silo"))?;
        let (ne, n, rows) = (g.n_embd, s.pos, nd + 1);
        self.on(d.dev);
        self.arena().reset();
        let mut toks = vec![d.mask; rows];
        toks[0] = tail;
        let x = self.embed(&toks)?;
        let (qd, kd) = (d.heads * g.head, d.heads_kv * g.head);
        let xq_of = |src: &DevBuf, w: &DevBuf| -> Result<DevBuf> {
            if d.nv {
                return self.act_rms(src, w, d.eps, ne, rows);
            }
            // SAFETY: arithmetic only.
            let xq = self.arena().bytes(unsafe { (sl.xq_bytes)(ne as i64, rows as i64) })?;
            // SAFETY: src [rows, ne], w ne floats -> the normed rows' split Q8 form.
            self.op("draft rms xq", || unsafe { (sl.rms_xq)(self.raw(), src.fp(), w.fp(), std::ptr::null_mut(), xq.ptr(), rows as i64, ne as i64, d.eps) })?;
            Ok(xq)
        };
        // DFlash2's convolution (side 0: the normed input, 1: the output) by the kernels `proj` predicts from the normed rows
        let conv = |src: &DevBuf, dynm: &DevBuf, base: &DevBuf, cv: &DConv, side: c_int| -> Result<DevBuf> {
            let y = self.arena().f32(rows * ne)?;
            // SAFETY: src and y [rows, ne], dynm [rows, proj rows], base [2][kernel][ne] floats.
            self.op("draft conv", || unsafe { (k.dconv)(self.raw(), src.fp(), dynm.fp(), base.fp(), y.fp(), rows as i64, ne as i64, cv.group as i64, cv.kernel as i64, side) })?;
            Ok(y)
        };
        // a sublayer's input: the normed rows' split Q8 form, convolved first with DFlash2 (and the kernels kept for its output)
        let input = |w: &DevBuf, proj: Option<(&Mat, &DevBuf, &DConv)>| -> Result<(DevBuf, Option<DevBuf>)> {
            let Some((pm, base, cv)) = proj else { return Ok((xq_of(&x, w)?, None)) };
            let hn = self.arena().f32(rows * ne)?;
            self.rms(&x, w, &hn, rows, ne, d.eps)?;
            let dynm = self.arena().f32(rows * pm.rows)?;
            self.matmul(pm, &hn, None, rows, &dynm)?;
            let hc = conv(&hn, &dynm, base, cv, 0)?;
            if d.nv {
                let xa = self.arena().bytes(self.act_bytes(ne, rows))?;
                self.act_x(hc.fp(), ne, std::ptr::null(), 0, 0, &xa, ne, rows)?;
                return Ok((xa, Some(dynm)));
            }
            // SAFETY: arithmetic only.
            let xq = self.arena().bytes(unsafe { (sl.xq_bytes)(ne as i64, rows as i64) })?;
            // SAFETY: hc [rows, ne] -> its split Q8 form.
            self.op("draft xq", || unsafe { (sl.xq)(self.raw(), hc.fp(), std::ptr::null(), 0, xq.ptr(), ne as i64, rows as i64) })?;
            Ok((xq, Some(dynm)))
        };
        for (dl, (kc, vc, cap)) in d.layers.iter().zip(&s.draft) {
            let mark = self.arena().mark();
            let (hq, adyn) = input(&dl.attn_norm, dl.conv.as_ref().map(|cv| (&cv.attn_proj, &cv.attn_base, cv)))?;
            let (q, kx, vx) = (self.arena().f32(rows * qd)?, self.arena().f32(rows * kd)?, self.arena().f32(rows * kd)?);
            self.matmul(&dl.q, &x, Some(&hq), rows, &q)?;
            self.matmul(&dl.k, &x, Some(&hq), rows, &kx)?;
            self.matmul(&dl.v, &x, Some(&hq), rows, &vx)?;
            let att = self.arena().f32(rows * qd)?;
            // SAFETY: the rows and caches as named in mg.h.
            unsafe {
                self.op("draft q norm rope", || (k.qk_norm_rope)(self.raw(), q.fp(), qd as i64, q.fp(), qd as i64, rows as i64, d.heads as i64, g.head as i64,
                                                                 dl.q_norm.fp(), d.eps, 2, d.theta, n as i64))?;
                self.op("draft k norm rope", || (k.qk_norm_rope)(self.raw(), kx.fp(), kd as i64, kx.fp(), kd as i64, rows as i64, d.heads_kv as i64,
                                                                 g.head as i64, dl.k_norm.fp(), d.eps, 2, d.theta, n as i64))?;
                self.op("draft kv store", || (k.kv_store)(self.raw(), kx.fp(), vx.fp(), rows as i64, d.heads_kv as i64, g.head as i64, *cap as i64, n as i64,
                                                          kc.ptr(), vc.ptr()))?;
                let win = d.window as i64;
                if d.heads == 4 * d.heads_kv {
                    // the silo's flash kernel on XMX, not causal, split over the keys
                    let part = self.arena().f32((sl.attn_block_scratch)(rows as i64, d.heads as i64, d.heads_kv as i64, g.head as i64, n as i64, win) as usize)?;
                    self.op("draft attention silo", || (sl.attn_block)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), rows as i64, d.heads as i64, d.heads_kv as i64,
                                                                       g.head as i64, *cap as i64, n as i64, win, att.fp(), part.fp()))?;
                } else {
                    let sc = (k.attn_scratch)(rows as i64, d.heads as i64, d.heads_kv as i64, g.head as i64, n as i64, win, 0) as usize;
                    let part = if sc > 0 { Some(self.arena().f32(sc)?) } else { None };
                    self.op("draft attention", || (k.attn)(self.raw(), q.fp(), kc.ptr(), vc.ptr(), rows as i64, d.heads as i64, d.heads_kv as i64, g.head as i64,
                                                           *cap as i64, n as i64, win, 0, att.fp(), part.as_ref().map_or(std::ptr::null_mut(), |p| p.fp())))?;
                }
            }
            let o = self.arena().f32(rows * ne)?;
            self.matmul(&dl.o, &att, None, rows, &o)?;
            let o = match (&dl.conv, &adyn) {
                (Some(cv), Some(dy)) => conv(&o, dy, &cv.attn_base, cv, 1)?,
                _ => o,
            };
            // SAFETY: rows x ne floats each.
            self.op("draft add", || unsafe { (k.add)(self.raw(), x.fp(), o.fp(), (rows * ne) as i64) })?;
            let (fq, fdyn) = input(&dl.ffn_norm, dl.conv.as_ref().map(|cv| (&cv.ffn_proj, &cv.ffn_base, cv)))?;
            let (fg, fu) = (self.arena().f32(rows * g.n_ff)?, self.arena().f32(rows * g.n_ff)?);
            self.matmul(&dl.gate, &x, Some(&fq), rows, &fg)?;
            self.matmul(&dl.up, &x, Some(&fq), rows, &fu)?;
            let xd = if d.nv {
                let xa = self.arena().bytes(self.act_bytes(g.n_ff, rows))?;
                self.act_x(fg.fp(), g.n_ff, fu.fp(), g.n_ff, 2, &xa, g.n_ff, rows)?;
                xa
            } else {
                // SAFETY: arithmetic only.
                let xd = self.arena().bytes(unsafe { (sl.xq_bytes)(g.n_ff as i64, rows as i64) })?;
                // SAFETY: gate and up [rows, n_ff] -> silu(gate) * up in the split Q8 form.
                self.op("draft swiglu xq", || unsafe { (sl.xq)(self.raw(), fg.fp(), fu.fp(), 2, xd.ptr(), g.n_ff as i64, rows as i64) })?;
                xd
            };
            let o = self.arena().f32(rows * ne)?;
            self.matmul(&dl.down, &fg, Some(&xd), rows, &o)?;
            let o = match (&dl.conv, &fdyn) {
                (Some(cv), Some(dy)) => conv(&o, dy, &cv.ffn_base, cv, 1)?,
                _ => o,
            };
            // SAFETY: rows x ne floats each.
            self.op("draft add", || unsafe { (k.add)(self.raw(), x.fp(), o.fp(), (rows * ne) as i64) })?;
            self.arena().rewind(mark);
        }
        // the block's rows after the first through the drafter's norm and the target's head, each one's argmax
        let after = x.view(ne * 4, nd * ne * 4)?;
        let xn = self.arena().f32(nd * ne)?;
        self.rms(&after, &d.norm, &xn, nd, ne, d.eps)?;
        // DFlash2: the selector's projection of the normed rows (on the drafter's GPU)
        let gate = match &d.selector {
            Some(sel) => {
                let gt = self.arena().f32(nd * sel.rank)?;
                self.matmul(&sel.hidden, &xn, None, nd, &gt)?;
                Some(gt)
            }
            None => None,
        };
        // the head is on the target's last GPU
        let last = self.layer_dev[g.layers - 1];
        let xn = if last != d.dev { self.hop(&xn, last)? } else { xn };
        let logits = self.arena().f32(nd * self.output.rows)?;
        self.matmul(&self.output, &xn, None, nd, &logits)?;
        if let (Some(sel), Some(gt)) = (&d.selector, &gate) {
            // each row's top candidates and their logits, then the walk on the host
            let (tk, nv) = (sel.top_k, self.output.rows);
            let idx = self.arena().bytes(nd * tk * 4)?;
            let val = self.arena().f32(nd * tk)?;
            match sl.top16.filter(|_| tk == 16 && top16_on()) {
                Some((scratch, top16)) => {
                    // SAFETY: arithmetic only.
                    let sc = self.arena().bytes(unsafe { scratch(nd as i64) })?;
                    // SAFETY: logits [nd, nv] -> idx [nd][16] int32, val [nd][16]; the scratch as asked.
                    self.op("draft top16", || unsafe { top16(self.raw(), logits.fp(), idx.ptr().cast(), val.fp(), nd as i64, nv as i64, sc.ptr()) })?;
                }
                None => {
                    // SAFETY: logits [nd, nv] -> idx [nd][tk] int32, val [nd][tk].
                    self.op("draft top", || unsafe { (k.topk)(self.raw(), logits.fp(), idx.ptr().cast(), nd as i64, nv as i64, nv as i64, tk as i64) })?;
                    self.op("draft pick", || unsafe { (k.pick)(self.raw(), logits.fp(), idx.ptr().cast(), val.fp(), nd as i64, nv as i64, tk as i64) })?;
                }
            }
            let gv = if last != d.dev { self.hop(gt, last)? } else { gt.view(0, nd * sel.rank * 4)? };
            let mut ib = vec![0u8; nd * tk * 4];
            idx.read(0, &mut ib)?;
            let cands: Vec<i32> = ib.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut unary = val.to_f32()?;
            if self.tree.sel_scale {
                // (Sneo's shortlist: the target's multiplier and cap on the drafter's logits)
                let (sc, cap) = (self.g.logit_scale, self.g.softcap);
                for u in unary.iter_mut() {
                    *u = if cap > 0.0 { cap * (*u * sc / cap).tanh() } else { *u * sc };
                }
            }
            let lat = tree::Lattice { cands, unary, gate: gv.to_f32()?, rows: nd, k: tk, rank: sel.rank };
            let line = lat.walk(&sel.books(), tail);
            return Ok((line, Some(lat)));
        }
        let best = self.arena().bytes(nd * 4)?;
        // SAFETY: logits [nd, vocab] -> nd int32.
        self.op("argmax", || unsafe { (k.argmax)(self.raw(), logits.fp(), best.ptr().cast(), nd as i64, self.output.rows as i64) })?;
        let mut b = vec![0u8; nd * 4];
        best.read(0, &mut b)?;
        Ok((b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), None))
    }

    pub fn has_draft(&self) -> bool {
        self.drafts > 0
    }

    pub fn max_verify(&self) -> usize {
        (self.drafts + 1).max(1)
    }

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let g = &self.g;
        // the caches, checked against what is free first: past the card the xe driver spills into host memory (no
        // out-of-memory error) and can take the machine down
        for d in &self.devs {
            let need: usize = (d.lb..d.le).map(|l| cache_bytes(g, l, max_ctx, self.chunk, self.kvq)).sum();
            let (total, free) = d.gpu.memory()?;
            let free = free.unwrap_or(total);
            if need as u64 + (1536 << 20) > free {
                return Err(e(format!("a session of {max_ctx} tokens needs {:.2} GiB on {}; {:.2} GiB are free (1.5 GiB kept spare)", need as f64 / (1u64 << 30) as f64,
                                     d.gpu.name, free as f64 / (1u64 << 30) as f64)));
            }
        }
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let gpu = &self.devs[self.layer_dev[l]].gpu;
            let cap = g.slots(l, max_ctx, self.chunk);
            let (kr, vr) = layer_rows(g, l, self.kvq);
            layers.push((DevBuf::new(gpu, g.heads_kv * cap * kr)?, DevBuf::new(gpu, g.heads_kv * cap * vr)?, cap));
        }
        let mut draft = Vec::new();
        if let Some(d) = &self.dflash {
            // a ring of the window and a pass (a prompt chunk's injection, or a block)
            let cap = if d.window > 0 { max_ctx.min(d.window + self.chunk.max(d.block)) } else { max_ctx + d.block };
            let gpu = &self.devs[d.dev].gpu;
            for _ in 0..d.layers.len() {
                let n = d.heads_kv * cap * g.head * 2;
                draft.push((DevBuf::new(gpu, n)?, DevBuf::new(gpu, n)?, cap));
            }
        }
        Ok(Session { pos: 0, max_ctx, layers, draft, last_rows: 0, hist: Vec::new(), hist_base: 0, echo: tree::Echo::default(), echo_valid: 0, doubt: 0.3 })
    }

    pub fn reset_session(&self, s: &mut Session) -> Result<()> {
        s.pos = 0;
        s.last_rows = 0;
        s.clear_hist(0);
        Ok(())
    }

    /// Positions [from, to) of one cache (`heads` of cap slots) into another (dcap slots), head by head, in runs that
    /// wrap neither
    #[allow(clippy::too_many_arguments)]
    fn copy_ring(&self, dst: &DevBuf, dcap: usize, src: &DevBuf, scap: usize, heads: usize, row: usize, from: usize, to: usize) -> Result<()> {
        for h in 0..heads {
            let mut p = from;
            while p < to {
                let (si, di) = (p % scap, p % dcap);
                let run = (to - p).min(scap - si).min(dcap - di);
                dst.copy_within((h * dcap + di) * row, src, (h * scap + si) * row, run * row)?;
                p += run;
            }
        }
        Ok(())
    }

    /// A session's caches - the target's layers, then the drafter's (exact halves always) - each with its key heads,
    /// window (0: all) and a key's / value's bytes
    fn rings<'a>(&self, s: &'a Session) -> Vec<Ring<'a>> {
        let g = &self.g;
        let mut v: Vec<_> = s.layers.iter().enumerate().map(|(l, c)| (c, g.heads_kv, g.win(l), layer_rows(g, l, self.kvq))).collect();
        if let Some(d) = &self.dflash {
            v.extend(s.draft.iter().map(|c| (c, d.heads_kv, d.window, (g.head * 2, g.head * 2))));
        }
        v
    }

    /// The first position a cache with window `w` still reads at `pos`
    fn kept(w: usize, pos: usize) -> usize {
        if w > 0 { pos.saturating_sub(w - 1) } else { 0 }
    }

    pub fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        for ((d, heads, w, (kr, vr)), (sc, _, _, _)) in self.rings(dst).into_iter().zip(self.rings(src)) {
            let from = Self::kept(w, src.pos);
            self.copy_ring(&d.0, d.2, &sc.0, sc.2, heads, kr, from, src.pos)?;
            self.copy_ring(&d.1, d.2, &sc.1, sc.2, heads, vr, from, src.pos)?;
        }
        dst.pos = src.pos;
        dst.last_rows = 0;
        dst.clear_hist(src.hist_base);
        dst.hist = src.hist.clone();
        Ok(())
    }

    pub fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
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

    /// Back to the first `keep` rows of the last pass: the caches' later slots are simply written again (a windowed
    /// layer's ring keeps a pass beyond its window, so what a kept row overwrote is still not needed)
    pub fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        if keep > s.last_rows {
            return Err(e(format!("a rollback to {keep} rows of a pass of {}", s.last_rows)));
        }
        s.pos -= s.last_rows - keep;
        s.last_rows = keep;
        s.keep_hist(s.pos);
        Ok(())
    }

    pub fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.pass(s, &[*t], 1, &mut *tap)?.pop().unwrap_or_default());
        }
        Ok(out)
    }

    /// The next committed token(s). With drafts: [token, drafts] in one pass, each row's token drawn as plain
    /// sampling would draw it, the drafts kept while they match (what is committed is distributed as without drafts)
    pub fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let _w = self.work.lock().unwrap();
        let t_step = Instant::now();
        let drafting = d.draft && self.drafts > 0;
        // a draft tree: the lattice there, room for its rows, and a decoder the tree's acceptance serves (greedy, or
        // the device's sampling: nothing reads the logits)
        let treeing = drafting && self.tree.nodes >= 2 && d.lattice.is_some() && d.next.is_some() && d.logits.is_none() && !smp.forced()
            && (smp.greedy() || smp.device().is_some()) && s.pos + tree::MAX_NODES < s.max_ctx;
        let out = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => vec![smp.sample(&l)],
            (None, Some(x)) if treeing => self.tree_step(s, d, x, smp, tap)?,
            (None, Some(x)) => {
                let mut rows = vec![x];
                if drafting {
                    rows.extend(d.drafts.iter().take(s.max_ctx.saturating_sub(s.pos + 1)));
                }
                d.drafts.clear();
                let p0 = s.pos;
                // the tokens from the GPU when the decoder allows (64 bytes back, not 16 rows of logits)
                let picks: Vec<Option<u32>>;
                let tv = Instant::now();
                // greedy: the argmaxes; a sampled request nothing reads the logits of: its draws (same distribution)
                let pick = if smp.greedy() { Pick::Argmax } else { smp.device().map_or(Pick::Logits, Pick::Sample) };
                let res = self.pass_out(s, &rows, rows.len(), pick, tap, None)?.0;
                tick(&T_VERIFY, tv);
                STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let logits = match res {
                    Out::Logits(l) => {
                        picks = vec![None; l.len()];
                        l
                    }
                    Out::Ids(v) => {
                        picks = v.into_iter().map(Some).collect();
                        vec![Vec::new(); picks.len()]
                    }
                    Out::Top(..) => return Err(e("a verify pass's top tokens")),
                };
                let mut out = Vec::with_capacity(rows.len());
                for (i, l) in logits.iter().enumerate() {
                    let y = picks[i].unwrap_or_else(|| smp.sample(l));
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
                // the rejected rows' cache slots are written again later
                s.pos = p0 + out.len();
                s.last_rows = out.len();
                s.keep_hist(s.pos);
                out
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        let tail = *out.last().unwrap_or(&0);
        d.next = Some(tail);
        if drafting {
            let td = Instant::now();
            (d.drafts, d.lattice) = self.draft_in(s, tail)?;
            tick(&T_DRAFT, td);
        }
        if treeing && self.tree.cost {
            // the step's fixed part: all of it but the verify pass
            let mut c = self.costs.lock().unwrap();
            let ms = t_step.elapsed().as_secs_f32() * 1e3 - c.last;
            c.fixed_ms(ms.max(0.0));
        }
        if let Some(sl) = steplog() {
            use std::io::Write;
            let now = Instant::now();
            let gap = sl.last_end.lock().unwrap().replace(now).map_or(0.0, |t| t_step.saturating_duration_since(t).as_secs_f32() * 1e3);
            let p = std::mem::take(&mut *sl.parts.lock().unwrap());
            let all = now.duration_since(t_step).as_secs_f32() * 1e3;
            let rest = all - p.build_ms - p.verify_ms - p.keep_ms - p.inject_ms;
            let toks: Vec<String> = out.iter().map(|t| t.to_string()).collect();
            let _ = writeln!(sl.f.lock().unwrap(), "{} {} n={} d={} k={} el={} es={:.2} deep={} build={:.2} verify={:.2} keep={:.2} inject={:.2} rest={:.2} step={:.2} gap={:.2} t={}",
                             s.pos, if p.tree { "tree" } else { "line" }, p.nodes, p.depth, if p.tree { p.kept } else { out.len() }, p.echo_len, p.echo_share, p.deep,
                             p.build_ms, p.verify_ms, p.keep_ms, p.inject_ms, rest, all, gap, toks.join(","));
        }
        Ok(out)
    }

    /// A draft tree's step (`step` with NS_MG_TREE): the tree from the lattice and the echo, one pass over its nodes, the
    /// path the target takes (greedy: its argmaxes; sampling: tree::walk_sample), the path's rows moved down to p0..
    /// and its features injected into the drafter's caches. The committed tokens
    fn tree_step(&self, s: &mut Session, d: &mut Decoder, x: u32, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        use std::sync::atomic::Ordering::Relaxed;
        let df = self.dflash.as_ref().ok_or_else(|| e("a tree step without the drafter"))?;
        let sel = df.selector.as_ref().ok_or_else(|| e("a tree step without DFlash2's selector"))?;
        let lat = d.lattice.take();
        d.drafts.clear();
        let ds = if smp.greedy() { None } else { smp.device() };
        let costs = self.tree.cost.then(|| self.costs.lock().unwrap().now());
        let o = tree::Opts { nodes: self.tree.nodes, floor16: self.tree.floor16, temp: ds.map_or(0.0, |x| x.temperature), echo: self.tree.echo,
                             echo_base: self.tree.echo_base, echo_max: self.tree.echo_max, plan: self.tree.plan, floors: self.tree.floors, doubt: s.doubt, costs,
                             line_first: self.tree.line_first };
        let tb = Instant::now();
        let books = sel.books();
        let deep_k = self.tree.echo_deep;
        let echo = if self.tree.echo || deep_k > 0 { Some(s.echo_now()) } else { None };
        let match_rule = ds.is_some() && self.tree.accept_match;
        // (the old rule at a temperature: no drawn child - the tree's children all fixed, as greedy builds them)
        let ob = if match_rule { tree::Opts { temp: 0.0, ..o.clone() } } else { o.clone() };
        // a long copy of the context: the echo's deep tree (its nodes all fixed: no draws spent on it), when its chain
        // reaches past the drafter's rows with at least deep_k nodes
        let deep = (deep_k > 0).then(|| {
            let od = tree::Opts { nodes: tree::MAX_NODES, temp: 0.0, echo: true, echo_max: true, plan: tree::Plan::Soft, floors: None, costs: None, ..o.clone() };
            tree::build(x, lat.as_ref(), Some(&books), echo, &od, &mut || 0.0)
        }).filter(|t| {
            let rows = lat.as_ref().map_or(0, |l| l.rows);
            t.nodes.iter().filter(|n| n.depth as usize > rows).count() >= deep_k
        });
        let used_deep = deep.is_some();
        let tr = match deep {
            Some(t) => t,
            None => tree::build(x, lat.as_ref(), Some(&books), echo.filter(|_| self.tree.echo), &ob, &mut || smp.uniform()),
        };
        if used_deep {
            DEEP_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        tick(&T_TREE, tb);
        let log = steplog();
        if let Some(sl) = log {
            let build_ms = tb.elapsed().as_secs_f32() * 1e3;
            let vote = s.echo_now().ask(&[x]);
            let mut p = sl.parts.lock().unwrap();
            p.tree = true;
            p.nodes = tr.nodes.len();
            p.depth = tr.nodes.iter().map(|n| n.depth as usize).max().unwrap_or(0);
            let rows = lat.as_ref().map_or(0, |l| l.rows);
            p.deep = tr.nodes.iter().filter(|n| n.depth as usize > rows).count();
            if let Some(v) = vote {
                (p.echo_len, p.echo_share) = (v.len, v.share);
            }
            p.build_ms = build_ms;
        }
        let p0 = s.pos;
        let rows = tr.tokens();
        let n = rows.len();
        let tv = Instant::now();
        let pick = if ds.is_some() { Pick::Top } else { Pick::Argmax };
        let (res, feats) = self.pass_out(s, &rows, n, pick, tap, Some(&tr))?;
        tick(&T_VERIFY, tv);
        if self.tree.cost {
            self.costs.lock().unwrap().pass_ms(n, tv.elapsed().as_secs_f32() * 1e3);
        }
        STEPS.fetch_add(1, Relaxed);
        let (path, out) = match (res, ds) {
            (Out::Ids(best), _) => tree::walk_greedy(&tr, &best),
            (Out::Top(ids, vals), Some(ds)) => {
                let dists: Vec<Vec<(u32, f32)>> = (0..n).map(|r| tree::dist_top(&ids[r * 256..(r + 1) * 256], &vals[r * 256..(r + 1) * 256], ds.temperature, ds.top_p))
                    .collect();
                let walked = if match_rule {
                    // each node's token drawn from p, its child followed when it names one
                    let plain = tree::Tree { nodes: tr.nodes.clone(), drawn: vec![None; n] };
                    tree::walk_sample(&plain, &dists, &mut || smp.uniform())
                } else {
                    tree::walk_sample(&tr, &dists, &mut || smp.uniform())
                };
                // the planner's doubt: a running mean of the entropy of the rows drawn from (their 256 likeliest)
                for &u in &walked.0 {
                    s.doubt += (tree::entropy_top(&vals[u * 256..(u + 1) * 256], ds.temperature) - s.doubt) / 8.0;
                }
                walked
            }
            _ => return Err(e("a tree pass's result")),
        };
        let m = path.len();
        let tk = Instant::now();
        if let Some(sl) = log {
            let mut p = sl.parts.lock().unwrap();
            p.verify_ms = tv.elapsed().as_secs_f32() * 1e3;
            p.kept = m;
        }
        d.drafted += (n - 1) as u64;
        d.accepted += (m - 1) as u64;
        TREE_STEPS.fetch_add(1, Relaxed);
        TREE_NODES.fetch_add(n as u64, Relaxed);
        TREE_KEPT.fetch_add(m as u64, Relaxed);
        // the path's rows down to p0, p0 + 1, .. (each layer's caches, on its GPU)
        let moved = path.iter().enumerate().any(|(i, &u)| u != i);
        if moved {
            TREE_MOVED.fetch_add(1, Relaxed);
            let sl = self.silo.ok_or_else(|| e("draft trees need the silo"))?;
            let pb: Vec<u8> = path.iter().flat_map(|&u| (u as i32).to_le_bytes()).collect();
            let mut on: Vec<Option<DevBuf>> = (0..self.devs.len()).map(|_| None).collect();
            for (l, (kc, vc, cap)) in s.layers.iter().enumerate() {
                let dv = self.layer_dev[l];
                self.on(dv);
                if on[dv].is_none() {
                    let b = self.arena().bytes(pb.len())?;
                    b.write(0, &pb)?;
                    on[dv] = Some(b);
                }
                let pd = on[dv].as_ref().map_or(std::ptr::null(), |b| b.ptr() as *const i32);
                let (kr, vr) = layer_rows(&self.g, l, self.kvq);
                // SAFETY: the layer's caches [heads][cap] rows of kr / vr bytes; the path m int32 on this GPU.
                self.op("keep path", || unsafe {
                    (sl.keep_path)(self.raw(), kc.ptr(), vc.ptr(), self.g.heads_kv as i64, *cap as i64, kr as i64, vr as i64, p0 as i64, pd, m as i64)
                })?;
            }
        }
        if let Some(sl) = log {
            self.dev().gpu.sync()?;
            sl.parts.lock().unwrap().keep_ms = tk.elapsed().as_secs_f32() * 1e3;
        }
        // the drafter's caches: the path's features, in order
        if let Some(f) = feats {
            let ti = Instant::now();
            self.on(df.dev);
            let row = df.targets.len() * self.g.n_embd * 4;
            let fx = if moved {
                let y = self.arena().bytes(m * row)?;
                for (i, &u) in path.iter().enumerate() {
                    y.copy_within(i * row, &f, u * row, row)?;
                }
                y
            } else {
                f
            };
            let _rows = {
                self.maxv.store(MAXV_TREE, Relaxed);
                struct Back<'a>(&'a std::sync::atomic::AtomicUsize);
                impl Drop for Back<'_> {
                    fn drop(&mut self) {
                        self.0.store(MAXV, std::sync::atomic::Ordering::Relaxed);
                    }
                }
                Back(&self.maxv)
            };
            self.inject(df, &fx, &s.draft, m, p0)?;
            self.dev().gpu.sync()?;
            tick(&T_INJECT, ti);
            if let Some(sl) = log {
                sl.parts.lock().unwrap().inject_ms = ti.elapsed().as_secs_f32() * 1e3;
            }
            self.on(self.layer_dev[self.g.layers - 1]);
        }
        s.pos = p0 + m;
        s.last_rows = m;
        let kept: Vec<u32> = path.iter().map(|&u| rows[u]).collect();
        s.put_hist(p0, &kept);
        Ok(out)
    }

    /// A tree's rows' logits from the current state (`nextsycl llm spec-check --tree`): the rows of `tree` (tokens and
    /// parents) in one tree pass, each row's logits; the session is left as after the pass (roll it back)
    pub fn tree_rows(&self, s: &mut Session, toks: &[u32], parents: &[i32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        let mut tr = tree::Tree::default();
        for (i, (&t, &p)) in toks.iter().zip(parents).enumerate() {
            if p >= i as i32 || (i > 0 && p < 0) {
                return Err(e(format!("a tree's node {i} with parent {p}")));
            }
            let depth = if p < 0 { 0 } else { tr.nodes[p as usize].depth + 1 };
            tr.nodes.push(tree::Node { tok: t, parent: p, depth });
            tr.drawn.push(None);
        }
        match self.pass_out(s, toks, toks.len(), Pick::Logits, tap, Some(&tr))?.0 {
            Out::Logits(l) => Ok(l),
            _ => Err(e("a tree pass's logits")),
        }
    }

    pub fn save(&self, s: &Session) -> Result<Checkpoint> {
        let mut bufs = Vec::new();
        for ((kc, vc, cap), heads, w, (kr, vr)) in self.rings(s) {
            let from = Self::kept(w, s.pos);
            let n = s.pos - from;
            for (c, row) in [(kc, kr), (vc, vr)] {
                let mut b = vec![0u8; heads * n * row];
                for h in 0..heads {
                    let mut p = from;
                    while p < s.pos {
                        let si = p % cap;
                        let run = (s.pos - p).min(cap - si);
                        let at = (h * n + p - from) * row;
                        c.read((h * cap + si) * row, &mut b[at..at + run * row])?;
                        p += run;
                    }
                }
                bufs.push(b);
            }
        }
        // then the tokens (the echo's text after a restore) when the session knows them all: one buffer past the rings'
        // (a checkpoint without it restores as before, with no text; an older build ignores it)
        if s.hist_base == 0 && s.hist.len() >= s.pos {
            bufs.push(s.hist[..s.pos].iter().flat_map(|t| t.to_le_bytes()).collect());
        }
        let bytes = bufs.iter().map(|b| b.len()).sum();
        Ok(Checkpoint { pos: s.pos, bufs, bytes })
    }

    pub fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        let mut it = ck.bufs.iter();
        for ((kc, vc, cap), heads, w, (kr, vr)) in self.rings(s) {
            let from = Self::kept(w, ck.pos);
            let n = ck.pos - from;
            for (c, row) in [(kc, kr), (vc, vr)] {
                let b = it.next().ok_or_else(|| e("a short checkpoint"))?;
                if b.len() != heads * n * row {
                    return Err(e("a checkpoint of another shape"));
                }
                for h in 0..heads {
                    let mut p = from;
                    while p < ck.pos {
                        let si = p % cap;
                        let run = (ck.pos - p).min(cap - si);
                        let at = (h * n + p - from) * row;
                        c.write((h * cap + si) * row, &b[at..at + run * row])?;
                        p += run;
                    }
                }
            }
        }
        s.pos = ck.pos;
        s.last_rows = 0;
        s.clear_hist(ck.pos);
        // the tokens, when the checkpoint holds them (save): the echo's text from the start
        if let Some(t) = it.next().filter(|b| b.len() == ck.pos * 4) {
            s.clear_hist(0);
            s.hist = t.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        }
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

/// A tensor read onto the GPU: its blocks (a Q8_0 matrix repacked by the silo), or float32 for F32 / F16 / BF16
fn vec_mat(f: &Gguf, gpu: &Arc<Gpu>, k: &ffi::Api, silo: Option<&ffi::Silo>, name: &str, loaded: &mut u64) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("no {name}")))?;
    // outermost first: [rows (outputs), cols (inputs)]; a vector is one row
    let (rows, cols) = match t.dims().len() {
        1 => (1, t.dims()[0] as usize),
        _ => (t.dims()[0] as usize, t.dims()[1..].iter().product::<u64>() as usize),
    };
    let raw = f.read(t).map_err(|x| e(x.0))?;
    *loaded += raw.len() as u64;
    if matches!(t.ty, GType::F32 | GType::F16 | GType::BF16) {
        let src = DevBuf::new(gpu, raw.len())?;
        src.write(0, &raw)?;
        let out = DevBuf::f32(gpu, rows * cols)?;
        // SAFETY: src holds the tensor, out its elements as float32.
        ffi::check(unsafe { (k.dequant)(gpu.raw(), t.ty.code() as i32, src.ptr(), rows * cols, out.fp()) }, name)?;
        gpu.sync()?;
        return Ok(Mat { buf: out, ty: GType::F32, rows, cols, scales: None, kr: false, nv: None });
    }
    if let (GType::Q8_0, Some(s), true) = (t.ty, silo, cols.is_multiple_of(32)) {
        // the matrix owns its repacked memory (its quants first), its scales a view of it
        let (own, m) = pack(gpu, s, &raw, rows, cols, name)?;
        return Ok(Mat { buf: own, ty: t.ty, rows, cols, scales: m.scales, kr: false, nv: None });
    }
    if let Some(s) = silo.filter(|s| t.dims().len() == 2 && rows.is_multiple_of(16) && unsafe { (s.kr_supported)(t.ty.code() as c_int, cols as i64) } != 0) {
        return kpack(gpu, s, t.ty, &raw, rows, cols, name);
    }
    let buf = DevBuf::new(gpu, raw.len())?;
    buf.write(0, &raw)?;
    Ok(Mat { buf, ty: t.ty, rows, cols, scales: None, kr: false, nv: None })
}

/// Q8_0 blocks of `rows` x `cols` repacked by the silo: the memory, and the matrix as a view of it
fn pack(gpu: &Arc<Gpu>, s: &ffi::Silo, raw: &[u8], rows: usize, cols: usize, name: &str) -> Result<(DevBuf, Mat)> {
    let src = DevBuf::new(gpu, raw.len())?;
    src.write(0, raw)?;
    // SAFETY: arithmetic only.
    let (bytes, at) = unsafe { ((s.q8r_bytes)(rows as i64, cols as i64), (s.q8r_scales_at)(rows as i64, cols as i64)) };
    let own = DevBuf::new(gpu, bytes)?;
    // SAFETY: src holds the matrix's Q8_0 blocks, own its repacked size.
    ffi::check(unsafe { (s.q8r_pack)(gpu.raw(), src.ptr(), rows as i64, cols as i64, own.ptr()) }, name)?;
    gpu.sync()?;
    let m = Mat { buf: own.view(0, rows * cols)?, ty: GType::Q8_0, rows, cols, scales: Some(own.view(at, rows * (cols / 32) * 2)?), kr: false, nv: None };
    Ok((own, m))
}

/// A Q4_K or Q6_K matrix of `rows` x `cols` repacked by the silo a row at a time
fn kpack(gpu: &Arc<Gpu>, s: &ffi::Silo, ty: GType, raw: &[u8], rows: usize, cols: usize, name: &str) -> Result<Mat> {
    // SAFETY: arithmetic only.
    let rb = unsafe { (s.kr_row_bytes)(ty.code() as c_int, cols as i64) };
    let src = DevBuf::new(gpu, raw.len())?;
    src.write(0, raw)?;
    let own = DevBuf::new(gpu, rows * rb)?;
    // SAFETY: src holds the matrix's blocks, own its repacked rows.
    ffi::check(unsafe { (s.kr_pack)(gpu.raw(), ty.code() as c_int, src.ptr(), rows as i64, cols as i64, own.ptr()) }, name)?;
    gpu.sync()?;
    Ok(Mat { buf: own, ty, rows, cols, scales: None, kr: true, nv: None })
}

/// Matrices of the same width stacked (their rows one after another) and repacked as one: the memory, the whole, and
/// each as a view of its rows
fn pack_stack(f: &Gguf, gpu: &Arc<Gpu>, s: &ffi::Silo, names: &[String], loaded: &mut u64) -> Result<Option<(DevBuf, Mat, Vec<Mat>)>> {
    let mut raw = Vec::new();
    let mut shapes = Vec::new();
    // one type for all: Q8_0, or a K-quant the silo takes
    let ty = f.tensor(&names[0]).ok_or_else(|| e(format!("no {}", names[0])))?.ty;
    for n in names {
        let t = f.tensor(n).ok_or_else(|| e(format!("no {n}")))?;
        // SAFETY: arithmetic only.
        let kq = unsafe { (s.kr_supported)(t.ty.code() as c_int, t.dims()[1..].iter().product::<u64>() as i64) } != 0;
        if t.ty != ty || t.dims().len() != 2 || !t.dims()[0].is_multiple_of(16) || !(t.ty == GType::Q8_0 || kq) {
            return Ok(None);
        }
    }
    for n in names {
        let t = f.tensor(n).ok_or_else(|| e(format!("no {n}")))?;
        shapes.push((t.dims()[0] as usize, t.dims()[1] as usize));
        let b = f.read(t).map_err(|x| e(x.0))?;
        *loaded += b.len() as u64;
        raw.extend_from_slice(&b);
    }
    let cols = shapes[0].1;
    if shapes.iter().any(|x| x.1 != cols) || !cols.is_multiple_of(32) {
        return Err(e(format!("{}: matrices of different widths", names.join(", "))));
    }
    let rows: usize = shapes.iter().map(|x| x.0).sum();
    if ty != GType::Q8_0 {
        // a repacked K-quant's rows are contiguous: each a view of its rows
        let m = kpack(gpu, s, ty, &raw, rows, cols, &names[0])?;
        let rb = m.buf.len / rows;
        let mut parts = Vec::with_capacity(shapes.len());
        let mut r0 = 0;
        for (r, _) in &shapes {
            parts.push(Mat { buf: m.buf.view(r0 * rb, r * rb)?, ty, rows: *r, cols, scales: None, kr: true, nv: None });
            r0 += r;
        }
        let whole = Mat { buf: m.buf.view(0, rows * rb)?, ty, rows, cols, scales: None, kr: true, nv: None };
        return Ok(Some((m.buf, whole, parts)));
    }
    let (own, whole) = pack(gpu, s, &raw, rows, cols, &names[0])?;
    let (q, sc) = (whole.buf.ptr() as usize - own.ptr() as usize, whole.scales.as_ref().map_or(0, |x| x.ptr() as usize - own.ptr() as usize));
    let mut parts = Vec::with_capacity(shapes.len());
    let mut r0 = 0;
    for (r, _) in &shapes {
        parts.push(Mat { buf: own.view(q + r0 * cols, r * cols)?, ty: GType::Q8_0, rows: *r, cols, scales: Some(own.view(sc + r0 * (cols / 32) * 2, r * (cols / 32) * 2)?), kr: false, nv: None });
        r0 += r;
    }
    Ok(Some((own, whole, parts)))
}

/// NS_MG_FUSE=0: a decode or verify pass's small kernels apart, as before 2026-12-25 (columns copied out of the stacked
/// products, the q and k norms and the caches' store in their own launches); default the silo's joined kernels
/// (fuse.cpp: the same bits)
fn fuse_on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("NS_MG_FUSE").map_or(true, |v| v != "0"))
}

/// NS_MG_TOP16=0: the drafter's 16 candidates a row by the shared radix select (ns_topk, a work-group a row) and
/// ns_mg_pick, as before 2026-12-25; default the silo's ns_mg_top16 (the same candidates in the same order)
fn top16_on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::var("NS_MG_TOP16").map_or(true, |v| v != "0"))
}

/// NS_MG_DRAFT_Q8=1: every drafter matrix requantized to the silo's Q8 at load, as before 2026-12-03 (a K-quant drafter's
/// matrices are otherwise kept in their own blocks, repacked, when the silo's products take them: Q4_K, Q6_K)
fn draft_q8() -> bool {
    std::env::var("NS_MG_DRAFT_Q8").is_ok_and(|v| v == "1")
}

/// Is a drafter matrix of type `ty` and `cols` inputs kept in its own blocks on the GPU (the silo takes them)?
fn draft_native(s: &ffi::Silo, ty: GType, rows: usize, cols: usize) -> bool {
    // SAFETY: arithmetic only.
    !draft_q8() && (ty == GType::Q8_0 && cols.is_multiple_of(32) || rows.is_multiple_of(16) && unsafe { (s.kr_supported)(ty.code() as c_int, cols as i64) } != 0)
}

/// A drafter matrix's bytes on the GPU: its own blocks (repacked) or the silo's Q8 (about 1.07 bytes a weight)
fn draft_bytes(s: Option<&ffi::Silo>, t: &nextsycl_gguf::Tensor) -> u64 {
    let (rows, cols) = (t.dims()[0] as usize, t.dims()[1..].iter().product::<u64>() as usize);
    match s {
        _ if t.ty == GType::Nvfp4Planes => t.bytes,
        // SAFETY: arithmetic only.
        Some(s) if t.ty != GType::Q8_0 && draft_native(s, t.ty, rows, cols) => (rows * unsafe { (s.kr_row_bytes)(t.ty.code() as c_int, cols as i64) }) as u64,
        _ => (rows * cols) as u64 * 17 / 16,
    }
}

/// A drafter matrix onto the GPU: kept in its own blocks when the silo's products take them (`draft_native`), else as the
/// silo's repacked Q8 - its blocks expanded to float32 there, requantized
fn dmat(f: &Gguf, gpu: &Arc<Gpu>, k: &ffi::Api, s: &ffi::Silo, name: &str, loaded: &mut u64) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("the drafter has no {name}")))?;
    if t.dims().len() != 2 {
        return Err(e(format!("{name}: not a matrix")));
    }
    if draft_native(s, t.ty, t.dims()[0] as usize, t.dims()[1] as usize) {
        return vec_mat(f, gpu, k, Some(s), name, loaded);
    }
    let (rows, cols) = (t.dims()[0] as usize, t.dims()[1] as usize);
    let raw = f.read(t).map_err(|x| e(x.0))?;
    *loaded += raw.len() as u64;
    let src = DevBuf::new(gpu, raw.len())?;
    src.write(0, &raw)?;
    let fl = DevBuf::f32(gpu, rows * cols)?;
    // SAFETY: src holds the tensor, fl its elements as float32.
    ffi::check(unsafe { (k.dequant)(gpu.raw(), t.ty.code() as i32, src.ptr(), rows * cols, fl.fp()) }, name)?;
    // SAFETY: arithmetic only.
    let (bytes, at) = unsafe { ((s.q8r_bytes)(rows as i64, cols as i64), (s.q8r_scales_at)(rows as i64, cols as i64)) };
    let own = DevBuf::new(gpu, bytes)?;
    // SAFETY: fl [rows, cols] float32 -> own in the repacked layout.
    ffi::check(unsafe { (s.q8r_from_f32)(gpu.raw(), fl.fp(), rows as i64, cols as i64, own.ptr()) }, name)?;
    gpu.sync()?;
    let scales = own.view(at, rows * (cols / 32) * 2)?;
    Ok(Mat { buf: own, ty: GType::Q8_0, rows, cols, scales: Some(scales), kr: false, nv: None })
}

/// The DFlash drafter from its file, on GPU `dev` (the target's last)
#[allow(clippy::too_many_arguments)]
fn load_dflash(f: &Gguf, g: &Geometry, gpu: &Arc<Gpu>, dev: usize, k: &ffi::Api, s: &ffi::Silo, pk: Option<pack::Pack>, loaded: &mut u64) -> Result<Dflash> {
    // a Basalt pack's own (`basalt::drafter`): its projections NVFP4, for the pack's silo
    let nv = pk.filter(|_| f.tensor("fc.0.weight").is_some());
    let proj_mat = |name: &str, loaded: &mut u64| -> Result<Mat> {
        match nv {
            Some(p) => pack::draft_matrix(f, gpu, p, name.trim_end_matches(".weight"), loaded),
            None => dmat(f, gpu, k, s, name, loaded),
        }
    };
    let u = |key: &str| f.arch_meta(key).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| e(format!("the drafter has no dflash.{key}")));
    let fl = |key: &str| f.arch_meta(key).and_then(|v| v.as_f64()).map(|v| v as f32).ok_or_else(|| e(format!("the drafter has no dflash.{key}")));
    let targets: Vec<usize> = f.arch_meta("target_layers").and_then(|v| v.as_array()).ok_or_else(|| e("the drafter has no dflash.target_layers"))?
        .iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect();
    if targets.is_empty() || targets.iter().any(|l| *l >= g.layers) {
        return Err(e(format!("the drafter's target layers {targets:?} for {} layers", g.layers)));
    }
    let (n_embd, heads, heads_kv, head) = (u("embedding_length")?, u("attention.head_count")?, u("attention.head_count_kv")?, u("attention.key_length")?);
    if n_embd != g.n_embd || head != 128 || !heads.is_multiple_of(heads_kv) || !(heads / heads_kv).is_multiple_of(4) {
        return Err(e(format!("a drafter of {n_embd} with {heads} / {heads_kv} heads of {head}: not this model's")));
    }
    if f.tensors.iter().any(|t| t.name.contains("markov")) {
        return Err(e("a DSpark drafter: only DFlash and DFlash2 ones are run"));
    }
    // DFlash2: its convolutions' kernel and channel groups, its selector
    let v2 = f.tensor("selector_hidden.weight").is_some();
    let (kernel, group) = (u("conv_kernel_size").unwrap_or(0), u("conv_group_size").unwrap_or(0));
    if v2 && (kernel == 0 || group == 0 || !n_embd.is_multiple_of(group)) {
        return Err(e(format!("a DFlash2 drafter with a conv kernel of {kernel} over groups of {group}")));
    }
    let n_layers = u("block_count")?;
    let mut layers = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let n = |x: &str| format!("blk.{l}.{x}.weight");
        layers.push(DLayer {
            attn_norm: vec_mat(f, gpu, k, None, &n("attn_norm"), loaded)?.buf,
            q_norm: vec_mat(f, gpu, k, None, &n("attn_q_norm"), loaded)?.buf,
            k_norm: vec_mat(f, gpu, k, None, &n("attn_k_norm"), loaded)?.buf,
            ffn_norm: vec_mat(f, gpu, k, None, &n("ffn_norm"), loaded)?.buf,
            q: proj_mat(&n("attn_q"), loaded)?,
            k: proj_mat(&n("attn_k"), loaded)?,
            v: proj_mat(&n("attn_v"), loaded)?,
            o: proj_mat(&n("attn_output"), loaded)?,
            gate: proj_mat(&n("ffn_gate"), loaded)?,
            up: proj_mat(&n("ffn_up"), loaded)?,
            down: proj_mat(&n("ffn_down"), loaded)?,
            conv: if f.tensor(&format!("blk.{l}.attn_conv_base")).is_some() {
                let base = |x: &str, loaded: &mut u64| -> Result<DevBuf> {
                    let b = vec_mat(f, gpu, k, None, &format!("blk.{l}.{x}"), loaded)?;
                    if b.rows * b.cols != 2 * kernel * n_embd {
                        return Err(e(format!("blk.{l}.{x}: {} values, {} expected", b.rows * b.cols, 2 * kernel * n_embd)));
                    }
                    Ok(b.buf)
                };
                let proj = |x: &str, loaded: &mut u64| -> Result<Mat> {
                    let m = dmat(f, gpu, k, s, &n(x), loaded)?;
                    if m.rows != 2 * kernel * (n_embd / group) || m.cols != n_embd {
                        return Err(e(format!("{}: {} x {}", n(x), m.rows, m.cols)));
                    }
                    Ok(m)
                };
                Some(DConv { attn_proj: proj("attn_conv_proj", loaded)?, attn_base: base("attn_conv_base", loaded)?, ffn_proj: proj("ffn_conv_proj", loaded)?,
                             ffn_base: base("ffn_conv_base", loaded)?, group, kernel })
            } else {
                None
            },
        });
    }
    let fc = match nv {
        Some(p) => pack::draft_fc(f, gpu, p, targets.len(), loaded)?,
        None => dmat(f, gpu, k, s, "fc.weight", loaded)?,
    };
    if fc.cols != targets.len() * g.n_embd || fc.rows != g.n_embd {
        return Err(e(format!("the drafter's fc is {} x {}", fc.rows, fc.cols)));
    }
    let mask = f.meta("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u64()).ok_or_else(|| e("the drafter has no tokenizer.ggml.mask_token_id"))? as u32;
    let selector = if v2 {
        let (rank, top_k) = (u("selector_rank")?, u("selector_top_k")?);
        let hidden = dmat(f, gpu, k, s, "selector_hidden.weight", loaded)?;
        let book = |name: &str, loaded: &mut u64| -> Result<Vec<u8>> {
            let t = f.tensor(name).ok_or_else(|| e(format!("the drafter has no {name}")))?;
            if t.ty != GType::BF16 || t.dims().len() != 2 || t.dims()[1] as usize != rank || t.dims()[0] < g.vocab as u64 {
                return Err(e(format!("{name}: {:?} {:?} (BF16 [vocab][{rank}] expected)", t.ty, t.dims())));
            }
            let raw = f.read(t).map_err(|x| e(x.0))?.to_vec();
            *loaded += raw.len() as u64;
            Ok(raw)
        };
        if hidden.rows != rank || hidden.cols != n_embd || top_k == 0 || top_k > 64 {
            return Err(e(format!("the selector: hidden {} x {}, rank {rank}, top {top_k}", hidden.rows, hidden.cols)));
        }
        Some(Selector { hidden, prev: book("selector_predecessor.weight", loaded)?, next: book("selector_successor.weight", loaded)?, rank, top_k })
    } else {
        None
    };
    Ok(Dflash {
        selector,
        layers,
        fc,
        enc_norm: vec_mat(f, gpu, k, None, "enc.output_norm.weight", loaded)?.buf,
        norm: vec_mat(f, gpu, k, None, "output_norm.weight", loaded)?.buf,
        targets,
        heads,
        heads_kv,
        window: u("attention.sliding_window").unwrap_or(0),
        theta: fl("rope.freq_base")?,
        eps: fl("attention.layer_norm_rms_epsilon")?,
        block: u("block_size").unwrap_or(16),
        mask,
        dev,
        nv: nv.is_some(),
    })
}
