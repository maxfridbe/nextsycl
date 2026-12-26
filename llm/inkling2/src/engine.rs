//! Inkling-2-Mini (`inkling2_loop`, llama.cpp's src/models/inkling2.cpp and inkling2-loop.cpp; Thinking Machines'
//! Inkling2LoopForConditionalGeneration): 24 decoder layers of 2,304, the middle twelve (6..18) run three times with
//! the same weights - 48 layer applications a token, each with its own caches. A layer:
//!
//! ```text
//!   inputs   = mix(blocks, x)               attention over the depth (block residuals, normed values); 3 queries
//!                                           (q / k / v) on the full layers, one on the windowed ones; layer 0 none
//!   passes 2-3: inputs[j] = (1 - tanh F u) inputs[j] + tanh(G u) msg[j]   u = D [rms(input) | rms(msg)]
//!   q, k, v  = W (rms(inputs) . norm)        k, v through causal short convolutions (4 taps; the full layers add
//!                                           input-dependent taps per head), q / k L2-clipped, v RMS-normed
//!   attn     = softmax(q k / sqrt 128 + r . relbias[distance] ; sink) v      r [16] a head, sink a logit of no value;
//!                                           windowed layers 1,024 back; full layers scale q, r by 1 + 0.1 ln(pos / 8192)
//!   out      = conv(Wo (attn * sigmoid(Wg x)))
//!   x        = out (a block's first layer: the old x joins the blocks) or x + out
//!   x       += conv(MoE(rms(mix(blocks, x)) . norm))   128 experts, 8 by sigmoid + bias, SiTU, NVFP4 with scales
//! ```
//!
//! Passes 2 and 3 of the loop start from the prelude's output again, their inputs mixed with messages from the
//! previous pass (its blocks after the first and its output). The head: mix, norm, the output matrix, soft cap 30, the
//! padded vocabulary dropped. The weights stay in their GGUF blocks (Q8_0, BF16, NVFP4, F32): decode reads them
//! through this engine's own products, a prompt chunk expands each matrix (an expert at a time) to half and multiplies.

use std::ffi::c_int;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{Arena, DevBuf, Gpu};
use nextsycl_gguf::{GType, Gguf, Tensor};
use nextsycl_llm::{Error, GpuInfo, Result, Sampler, Tap};

use crate::ffi;
use nextsycl_kvquant::{KvQuant, Role};

mod dspark;

/// The full-attention slots' TurboQuant bits when NS_KV_QUANT is unset or `default` (a value nextsycl_kvquant::parse
/// takes; None: exact half caches). Set from the gate's results (docs/ports/inkling2.md "KV quantization"): 6 bits
/// (with slot 5 exact, DEFAULT_KV_EXACT) passed the noise-relative gate on both cards (UD-Q4_K_XL and UD-Q8_K_XL)
const DEFAULT_KV_QUANT: Option<&str> = Some("tq6");

/// The full-attention slots kept exact under TurboQuant caches when NS_INK2_KV_EXACT is unset (the gate's choice;
/// docs/ports/inkling2.md "KV quantization"): slot 5, the first full-attention layer (in the prelude) - quantized alone it
/// moved the next-token distributions more than the seven others together, its error carried through the loop
const DEFAULT_KV_EXACT: &[usize] = &[5];

/// NS_INK2_KV_EXACT: full-attention slots (0-47, the order `Geometry::slots` numbers them) whose caches stay exact
/// halves under NS_KV_QUANT (`none`: none; unset: DEFAULT_KV_EXACT)
pub fn kv_exact_slots() -> &'static [usize] {
    static S: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    S.get_or_init(|| match std::env::var("NS_INK2_KV_EXACT") {
        Ok(v) => v.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        Err(_) => DEFAULT_KV_EXACT.to_vec(),
    })
}

/// Whether a slot's caches are TurboQuant rows: a full-attention slot, NS_KV_QUANT set, the slot not kept exact
fn slot_tq(g: &Geometry, slot: usize, kvq: Option<KvQuant>) -> bool {
    kvq.is_some() && !g.swa[g.phys(slot)] && !kv_exact_slots().contains(&slot)
}

/// A cached row's bytes in a slot: (keys, values) - TurboQuant rows on the full-attention slots when `kvq`, else halves
fn slot_rows(g: &Geometry, slot: usize, kvq: Option<KvQuant>) -> (usize, usize) {
    match kvq.filter(|_| slot_tq(g, slot, kvq)) {
        Some(q) => (nextsycl_kvquant::row_bytes(g.head, q.keys), nextsycl_kvquant::row_bytes(g.head, q.values)),
        None => (g.head * 2, g.head * 2),
    }
}

fn e(x: impl std::fmt::Display) -> Error {
    Error(x.to_string())
}

/// The model's shape, from the file's metadata
#[derive(Clone, Debug)]
pub struct Geometry {
    /// physical layers
    pub layers: usize,
    pub n_embd: usize,
    pub heads: usize,
    pub heads_kv: usize,
    pub head: usize,
    pub eps: f32,
    /// the sliding window (positions a windowed layer's row sees, itself included)
    pub window: usize,
    /// each physical layer: windowed or full
    pub swa: Vec<bool>,
    pub rel_len: usize,
    pub rel_extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub conv: usize,
    pub block: usize,
    pub experts: usize,
    pub used: usize,
    pub n_ff: usize,
    pub w_scale: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub softcap: f32,
    /// the loop: [core_start, core_end) run `passes` times
    pub core: (usize, usize),
    pub passes: usize,
    pub rank: usize,
    /// the output matrix's rows, and the tokenizer's (the logits a row)
    pub vocab_pad: usize,
    pub vocab: usize,
    pub ctx: usize,
}

/// The most rows the decode path takes in a pass (a verify pass); prompt rows beyond
pub const MAXV: usize = 16;

impl Geometry {
    pub fn read(f: &Gguf) -> std::result::Result<Geometry, String> {
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| format!("no {}.{k}", f.architecture()));
        let fl = |k: &str| f.arch_meta(k).and_then(|v| v.as_f64()).map(|v| v as f32).ok_or_else(|| format!("no {}.{k}", f.architecture()));
        // a per-layer array's first value, or the value itself
        let first = |k: &str| match f.arch_meta(k) {
            Some(v) if v.as_array().is_some() => v.as_array().and_then(|a| a.first()).and_then(|x| x.as_u64()).map(|x| x as usize),
            Some(v) => v.as_u64().map(|x| x as usize),
            None => None,
        }.ok_or_else(|| format!("no {}.{k}", f.architecture()));
        let layers = u("block_count")?;
        let swa: Vec<bool> = f.arch_meta("attention.sliding_window_pattern").and_then(|v| v.as_array())
            .map(|a| a.iter().map(|x| x.as_u64().unwrap_or(0) != 0).collect()).ok_or("no attention.sliding_window_pattern")?;
        if swa.len() != layers {
            return Err(format!("attention.sliding_window_pattern has {} flags for {layers} layers", swa.len()));
        }
        let g = Geometry {
            layers,
            n_embd: u("embedding_length")?,
            heads: first("attention.head_count")?,
            heads_kv: first("attention.head_count_kv")?,
            head: u("attention.key_length")?,
            eps: fl("attention.layer_norm_rms_epsilon")?,
            window: u("attention.sliding_window")?,
            swa,
            rel_len: u("attention.relative_length")?,
            rel_extent: u("attention.relative_extent")?,
            qk_clip: fl("attention.qk_clip")?,
            rel_clip: fl("attention.relative_clip")?,
            log_floor: u("attention.log_scale_floor")? as f32,
            log_alpha: fl("attention.log_scale_alpha")?,
            conv: u("shortconv.l_cache")?,
            block: u("attn_res.block_size")?,
            experts: u("expert_count")?,
            used: u("expert_used_count")?,
            n_ff: first("expert_feed_forward_length")?,
            w_scale: fl("expert_weights_scale").unwrap_or(1.0),
            situ_beta: fl("activation.situ_beta")?,
            situ_lb: fl("activation.situ_linear_beta")?,
            softcap: fl("final_logit_softcapping").unwrap_or(0.0),
            core: (u("loop.start")?, u("loop.end")?),
            passes: u("loop.count")?,
            rank: u("loop.gate_rank")?,
            vocab_pad: u("vocab_size")?,
            vocab: u("vocab_size_unpadded")?,
            ctx: u("context_length").unwrap_or(1 << 20),
        };
        if g.head != 128 || g.heads != 3 * g.heads_kv || g.rel_len > 16 || g.conv != 4 {
            return Err(format!("heads of {} ({} / {}), a bias of {}, {} taps: this engine takes heads of 128, 3 query heads a key head, a bias of at most 16 \
                                and 4 taps", g.head, g.heads, g.heads_kv, g.rel_len, g.conv));
        }
        if f.arch_meta("loop.varying").and_then(|v| v.as_u64()).is_some_and(|v| v != 0) {
            return Err("a varying loop: not this engine's".into());
        }
        if g.core.0 == 0 || g.core.0 >= g.core.1 || g.core.1 > g.layers || g.passes < 2 || !g.core.0.is_multiple_of(g.block) || !g.core.1.is_multiple_of(g.block) {
            return Err(format!("a loop of [{}, {}) x {} over {} layers (blocks of {})", g.core.0, g.core.1, g.passes, g.layers, g.block));
        }
        if g.used > 16 || g.experts > 256 {
            return Err(format!("{} of {} experts: at most 16 of 256", g.used, g.experts));
        }
        Ok(g)
    }

    /// Cache slots (layer applications): the physical layers, then each later pass's core
    pub fn slots(&self) -> usize {
        self.layers + (self.passes - 1) * (self.core.1 - self.core.0)
    }

    /// The physical layer of slot `s`
    pub fn phys(&self, s: usize) -> usize {
        if s < self.layers { s } else { self.core.0 + (s - self.layers) % (self.core.1 - self.core.0) }
    }

    /// The order a pass runs: (slot, physical layer, pass)
    pub fn order(&self) -> Vec<(usize, usize, usize)> {
        let (a, b) = self.core;
        let mut v: Vec<(usize, usize, usize)> = (0..a).map(|l| (l, l, 0)).collect();
        for p in 0..self.passes {
            for l in a..b {
                let s = if p == 0 { l } else { self.layers + (p - 1) * (b - a) + (l - a) };
                v.push((s, l, p));
            }
        }
        v.extend((b..self.layers).map(|l| (l, l, 0)));
        v
    }

    /// A slot's ring of keys for a context and passes of `chunk` rows: a windowed layer's holds its window and a pass
    pub fn cap(&self, slot: usize, max_ctx: usize, chunk: usize) -> usize {
        if self.swa[self.phys(slot)] { max_ctx.min(self.window + chunk - 1) } else { max_ctx }
    }

    /// The window a slot's rows see (0: all)
    pub fn win(&self, slot: usize) -> usize {
        if self.swa[self.phys(slot)] { self.window } else { 0 }
    }

    /// A slot's convolution state's channel groups: k, v, the attention's output, the FFN's
    pub fn conv_groups(&self) -> [usize; 4] {
        let kd = self.heads_kv * self.head;
        [kd, kd, self.n_embd, self.n_embd]
    }
}

/// A matrix [rows (outputs), cols (inputs)] in its stored type (F32, BF16, Q8_0, NVFP4)
pub struct Mat {
    pub buf: DevBuf,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
    /// repacked by the silo (silo.h: the quants apart from the scales); only the silo's kernels read it
    pub packed: bool,
}

/// A layer's routed experts: [experts][rows][cols] stored blocks (an expert `stride` bytes), or the silo's repacking
/// of the stack as one matrix of experts x rows; scale: a float an expert
pub struct Experts {
    pub buf: DevBuf,
    pub ty: GType,
    pub rows: usize,
    pub cols: usize,
    pub stride: usize,
    pub packed: bool,
    pub scale: Option<DevBuf>,
    /// the scales on the host (the prompt path's per-row factors)
    pub scale_h: Vec<f32>,
}

pub struct Layer {
    swa: bool,
    /// windowed: one norm for q, k and v; full: one each
    norm: [DevBuf; 3],
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    rel: Mat,
    sink: Mat,
    /// full layers: the k / v convolutions' input-dependent taps
    k_dyn: Option<Mat>,
    v_dyn: Option<Mat>,
    q_clip: DevBuf,
    rel_clip: DevBuf,
    rel_bias: DevBuf,
    /// [C, 4] each: k, v, the attention's output, the FFN's
    convs: [DevBuf; 4],
    /// the depth attention's queries before the attention (1 or 3; none on layer 0) and before the FFN
    attn_res: Option<(DevBuf, usize)>,
    ffn_res: DevBuf,
    ffn_norm: DevBuf,
    router: Mat,
    exp_bias: Option<DevBuf>,
    gu: Experts,
    down: Experts,
}

/// A looped layer's controllers: the message queries (q, k, v, FFN) and, a controller each, its down / gain / forget
pub struct Loop {
    msg_q: DevBuf,
    down: [Mat; 4],
    gain: [Mat; 4],
    forget: [Mat; 4],
}

/// A slot's state: its key / value rings ([kv heads][cap][row], slot = position % cap; a row 128 halves, or a TurboQuant
/// row on a full-attention slot with NS_KV_QUANT), its convolutions' last three inputs (the four groups' [3][C] one after
/// another) and the last decode pass's inputs (a rollback's)
pub struct SlotState {
    kc: DevBuf,
    vc: DevBuf,
    cap: usize,
    /// a cached key's / value's bytes; tq: the rows are TurboQuant's
    krow: usize,
    vrow: usize,
    tq: bool,
    conv: DevBuf,
    snap: DevBuf,
}

/// A conversation
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    slots: Vec<SlotState>,
    /// rows of the last pass (a rollback keeps some of them; past MAXV it cannot)
    last_rows: usize,
    /// the DSpark drafter's caches and f_rnn (a drafter loaded)
    ds: Option<dspark::DsState>,
}

/// A conversation's state in host memory: per slot its keys / values still seen, then its convolution state
pub struct Checkpoint {
    pub pos: usize,
    bufs: Vec<Vec<u8>>,
    pub bytes: usize,
}

const CK_MAGIC: &[u8; 6] = b"NSINK1";

impl Checkpoint {
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        let u = |w: &mut dyn std::io::Write, x: usize| w.write_all(&(x as u64).to_le_bytes());
        w.write_all(CK_MAGIC)?;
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
        let mut magic = [0u8; 6];
        r.read_exact(&mut magic)?;
        if &magic != CK_MAGIC {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not an inkling2 checkpoint"));
        }
        let pos = u(r)?;
        let n = u(r)?;
        if n > 1 << 16 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "an inkling2 checkpoint of too many parts"));
        }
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

/// A pass's result: its rows' logits, or their tokens picked on the GPU
enum Out {
    Logits(Vec<Vec<f32>>),
    Ids(Vec<u32>),
}

/// Generation from a fed prompt: the logits to draw the next token from, or the committed token not fed yet
pub struct Decoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
    pub drafted: u64,
    pub accepted: u64,
    /// drafts asked for; the drafter's tokens after `next`
    draft: bool,
    drafts: Vec<u32>,
    /// the drafter's backoff (NS_INK2_DRAFT_BACKOFF): steps left without a drafter pass, the passes in a row that
    /// drafted nothing
    idle: u32,
    empty: u32,
    /// copy drafts (NS_INK2_ECHO): the conversation indexed (its prompt and committed tokens, the pending one last; None:
    /// off, or no context given), the copy chain planned for the next step and whether that plan is made, the echo's chain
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
    pub fn new(logits: Vec<f32>, draft: bool) -> Decoder {
        Decoder { logits: Some(logits), next: None, drafted: 0, accepted: 0, draft, drafts: Vec::new(), idle: 0, empty: 0, echo: None, copy: None, planned: false,
                  chain: Vec::new(), plan: crate::copy::Plan::default(), copy_exp: 0.0 }
    }
    pub fn after(next: u32, draft: bool) -> Decoder {
        Decoder { logits: None, next: Some(next), ..Decoder::new(Vec::new(), draft) }
    }
    pub fn pending(&mut self) -> Option<u32> {
        self.drafts.clear();
        self.copy = None;
        self.planned = false;
        self.next.take()
    }
    /// The conversation so far (its prompt and what is committed; a pending token is its last): copy drafts (NS_INK2_ECHO)
    pub fn set_context(&mut self, tokens: &[u32]) {
        if ECHO_LOADED.load(std::sync::atomic::Ordering::Relaxed) {
            self.echo = Some(crate::echo::Echo::new(tokens));
        }
    }
}

/// A copy chain is asked guess by guess while the product of its guesses' chances stays at least this (the planner's cut seldom ends a
/// chain past it: each further guess adds less than this many tokens a row)
const CHAIN_REACH: f64 = 0.25;

/// NS_INK2_ECHO: copy drafts on (1) or off (0); unset: the file's default (`echo_default`)
fn echo_setting() -> Option<bool> {
    std::env::var("NS_INK2_ECHO").ok().filter(|v| !v.is_empty()).map(|v| v != "0")
}

/// Copy drafts by default for a file whose output head is `head`: not for a BF16 head - the UD-Q8_K_XL file (BF16 attention,
/// head, controllers): its copy steps cost more against its drafter's steps, and on the B70 they lost on code (-1.4%) and the
/// 11K question (-3.0%) for +2.4-3.4% on the edits (docs/ports/inkling2.md "Copy drafts")
fn echo_default(head: GType) -> bool {
    head != GType::BF16
}

/// Whether decoders index their conversation (the loaded engine takes copy drafts; set at load)
static ECHO_LOADED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// NS_INK2_EXPERT_UNION=0: decode passes of several rows read an expert shared by rows once a row (A/B; on by default)
fn union_on() -> bool {
    std::env::var("NS_INK2_EXPERT_UNION").map_or(true, |v| v != "0")
}

/// NS_INK2_UNION: by rows a pass, (distinct experts summed, layer applications, the most)
type UnionStats = std::collections::BTreeMap<usize, (u64, u64, u64)>;

pub struct Inkling2<'g> {
    pub g: Geometry,
    file: &'g Gguf,
    gpu: Arc<Gpu>,
    arena: Arena,
    /// the largest matrix (or expert) expanded to half (a prompt chunk's products)
    w16: DevBuf,
    k: &'static ffi::Api,
    /// the silo's decode kernels (kernels/llm/inkling2/silo), None: this engine's own throughout
    silo: Option<&'static ffi::Silo>,
    layers: Vec<Layer>,
    /// the looped layers' controllers (core_start..core_end)
    loops: Vec<Loop>,
    /// ones: the RMS norms without a weight
    tok_norm: DevBuf,
    output_norm: DevBuf,
    output_res: DevBuf,
    output: Mat,
    /// the token embedding's rows stay in the file (read a row a token)
    embd: Tensor,
    chunk: usize,
    work: Mutex<()>,
    /// NS_INK2_PROFILE=1: each kernel's time and calls
    prof: Option<Mutex<std::collections::BTreeMap<&'static str, (f64, u64)>>>,
    /// NS_INK2_PROFILE=gpu (with NS_PROFILE=gpu: the queue keeps timestamps): device times, no syncs
    gpu_stamps: bool,
    stamps: Mutex<Vec<(&'static str, i64, i64)>>,
    load_s: f64,
    /// decode rows through the silo's fused steps (NS_INK2_FUSED=0: its products only, the steps as for a prompt)
    fused_on: bool,
    load_bytes: u64,
    /// NS_INK2_UNION=1: a pass's rows' chosen experts read back each layer application (a sync each): by rows a pass,
    /// the distinct experts' sum, the applications, the largest
    union: Option<Mutex<UnionStats>>,
    /// the DSpark drafter (LoadOptions.draft and its GGUF beside the model), tokens drafted a step
    ds: Option<dspark::DSpark>,
    drafts: usize,
    /// a pass's rows' drafter features [chunk, 4, C] (a drafter loaded)
    feats: Option<DevBuf>,
    /// TurboQuant caches on the full-attention slots (NS_KV_QUANT) and their keys' / values' tables (nextsycl_kvquant::table)
    pub kvq: Option<KvQuant>,
    tq_tabs: Option<[DevBuf; 2]>,
    /// drafter passes: seconds, passes, steps backed off (the profile's lines)
    ds_time: Mutex<(f64, u64, u64)>,
    /// copy drafts (NS_INK2_ECHO): the most rows a copy chain's verify pass has (a decode pass's: MAXV; 0 off), the timing
    /// aid's fixed rows (NS_INK2_ECHO_FIX), the steps / guesses / kept so far, a line a step (NS_INK2_STEPLOG=FILE)
    echo_rows: usize,
    echo_fix: Option<usize>,
    echo_count: Mutex<(u64, u64, u64, u64)>,
    steplog: Option<Mutex<std::fs::File>>,
    /// a planned copy chain checked against the drafter's drafts first (NS_INK2_ECHO_XCHECK, default 1; the fourth count: the
    /// chains the drafter turned down)
    echo_xcheck: bool,
}

/// NS_INK2_CHUNK when set; otherwise chosen at load
fn chunk_setting() -> Option<usize> {
    std::env::var("NS_INK2_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|v| *v > MAXV)
}

/// A prompt chunk's work memory for `chunk` rows (`ab` refuses to go past it): the pass's persistent rows (the
/// embeddings, the stream's two buffers, the blocks the loop keeps, the previous pass's bank and output, the messages:
/// 16 rows of C), then the larger of a layer's two stages - the attention's (its mixed and controlled inputs, the norms,
/// the projections, a controller's or a product's transient work) and the FFN's (the mix, the controller, the norm, the
/// experts' grouped rows) - and the head's
fn arena_bytes(g: &Geometry, chunk: usize) -> usize {
    let (c, qd, kd) = (g.n_embd, g.heads * g.head, g.heads_kv * g.head);
    let row = |floats: usize| floats * 4;
    let persistent = row(16 * c) + c * 2;
    let ctrl = row(2 * c + 2 * g.rank + 2 * c) + c * 4;
    let attn = row(9 * c + 3 * qd + 4 * kd + 2 * g.heads * g.rel_len + g.heads + 2 * 4 * g.heads_kv + 2 * c) + ctrl.max(qd * 2);
    let rows = g.used;
    let ffn = row(3 * c) + ctrl.max(row(g.experts + 2 * g.used) + rows * (c * 2 + row(2 * g.n_ff) + g.n_ff * 2 + row(c)) + rows * 16) + row(c);
    let per_row = persistent + attn.max(ffn) + row(c);
    // a quarter more for the arena's 256-byte alignment and what the count above leaves out
    chunk * per_row * 5 / 4 + MAXV * g.vocab_pad * 4 * 3 + (64 << 20)
}

/// The bytes of a session's caches for `max_ctx` and passes of `chunk` rows
fn session_bytes(g: &Geometry, max_ctx: usize, chunk: usize, kvq: Option<KvQuant>) -> usize {
    let conv: usize = g.conv_groups().iter().sum::<usize>() * 4;
    (0..g.slots()).map(|s| {
        let (kr, vr) = slot_rows(g, s, kvq);
        g.heads_kv * g.cap(s, max_ctx, chunk) * (kr + vr) + conv * (3 + 3 + MAXV)
    }).sum()
}

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

impl<'g> Inkling2<'g> {
    /// Loads the model onto one GPU (the last of `gpus`: the server orders them weakest first). `kv`: the context the
    /// sessions reserve (tokens in all; 0: 32K).
    pub fn load(f: &'g Gguf, gpus: &[Arc<Gpu>], kv: (usize, usize), draft: bool, log: &mut dyn FnMut(String)) -> Result<Inkling2<'g>> {
        let t0 = Instant::now();
        let gpu = gpus.last().ok_or_else(|| e("no GPU"))?.clone();
        if gpus.len() > 1 {
            log(format!("inkling2: one GPU - {} ({} more given, not used)", gpu.name, gpus.len() - 1));
        }
        let g = Geometry::read(f).map_err(e)?;
        let k = ffi::api()?;
        let silo = ffi::silo_on(gpu.index)?;
        log(match silo {
            Some(s) => format!("inkling2: decode kernels from its silo {}", s.path.display()),
            None => "inkling2: no silo - its own kernels throughout".into(),
        });
        // the full-attention slots' caches: TurboQuant rows (NS_KV_QUANT, the silo's kernels; crates/kvquant) or exact halves
        let kvq = nextsycl_kvquant::from_env(DEFAULT_KV_QUANT).map_err(e)?;
        if let Some(q) = kvq {
            let Some(s) = silo else {
                return Err(e(format!("NS_KV_QUANT={q}: TurboQuant caches need the silo (NS_KV_QUANT=off: exact caches)")));
            };
            if q.index.is_some() {
                return Err(e(format!("NS_KV_QUANT={q}: this model has no auxiliary (indexer) keys - no i<L>")));
            }
            // SAFETY: arithmetic only.
            if unsafe { (s.tq.supported)(q.keys as c_int, q.values as c_int) } == 0 {
                return Err(e(format!("NS_KV_QUANT={q}: the silo's kernels take keys / values at 2-6 or 8 bits alike, or 8/6, 6/8, 6/4, 4/6, 5/4, 4/5")));
            }
            if g.head != 128 || g.heads != 3 * g.heads_kv {
                return Err(e(format!("NS_KV_QUANT={q}: the silo's kernels take heads of 128, 3 query heads a key head (this file: {} / {} of {})", g.heads,
                                     g.heads_kv, g.head)));
            }
            // the silo's layout is the crate's (SAFETY: arithmetic only)
            let ours = unsafe { [(s.tq.row_bytes)(128, q.keys as c_int), (s.tq.row_bytes)(128, q.values as c_int)] };
            if ours != [nextsycl_kvquant::row_bytes(128, q.keys) as i64, nextsycl_kvquant::row_bytes(128, q.values) as i64] {
                return Err(e(format!("NS_KV_QUANT={q}: the silo's rows ({ours:?} bytes) are not nextsycl-kvquant's: rebuild the silo")));
            }
        }
        let embd = f.tensor("token_embd.weight").ok_or_else(|| e("no token_embd.weight"))?.clone();
        let weights: u64 = f.tensors.iter().filter(|t| t.name != "token_embd.weight").map(|t| t.bytes).sum();
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        let ctx = if kv.0 > 0 { kv.0 } else { 32768 };
        let margin: u64 = 1536 << 20;
        let w16_bytes = [g.heads * g.head * g.n_embd, 2 * g.n_ff * g.n_embd].into_iter().max().unwrap_or(0) * 2;
        let tries: Vec<usize> = chunk_setting().map_or_else(|| vec![2048, 1024, 512], |c| vec![c]);
        // the drafter (its file beside the model), when asked for, there and the silo loaded
        let dfile = match (draft && dspark::draft_count() != Some(0), silo, dspark::draft_path(f)) {
            (true, Some(_), Some(p)) => match Gguf::open(&p) {
                Ok(d) if d.architecture() == "dflash" => Some(d),
                Ok(_) => None,
                Err(x) => {
                    log(format!("inkling2: the drafter {}: {} - no drafts", p.display(), x.0));
                    None
                }
            },
            _ => None,
        };
        // its weights, the fold through the head (vocab x 256 BF16), the features of a pass
        let ds_fixed = dfile.as_ref().map_or(0u64, |d| d.tensors.iter().map(|t| t.bytes).sum::<u64>() + (g.vocab_pad * (256 * 2 + 4)) as u64);
        let mut chunk = 0;
        let mut need = 0u64;
        for &c in &tries {
            // the sessions: their contexts in all (kv.0), and the rings and states of each beyond the first
            let extra = kv.1.max(1).saturating_sub(1) as u64 * session_bytes(&g, (g.window + c).min(ctx), c, kvq) as u64;
            let ds_c = dfile.as_ref().map_or(0, |_| (c * dspark::FEATS * g.n_embd * 4) as u64
                + kv.1.max(1) as u64 * dspark::DSpark::session_bytes(&g, ctx, c, MAXV) as u64);
            need = weights + w16_bytes as u64 + arena_bytes(&g, c) as u64 + session_bytes(&g, ctx, c, kvq) as u64 + extra + margin + ds_fixed + ds_c;
            if need <= free {
                chunk = c;
                break;
            }
        }
        if chunk == 0 {
            return Err(Error::no_room(format!("inkling2: {:.1} GiB of weights, work memory and a {ctx}-token session need {:.1} GiB on {}; {:.1} GiB are free",
                                              gib(weights), gib(need), gpu.name, gib(free))));
        }
        let loaded = std::cell::Cell::new(0u64);
        let read = |name: &str| -> Result<Mat> { mat(f, &gpu, silo, name, &loaded) };
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let swa = g.swa[l];
            let norm = if swa {
                let a = read(&n("attn_norm"))?.buf;
                [a.view(0, a.len)?, a.view(0, a.len)?, a]
            } else {
                [read(&n("attn_q_inp_norm"))?.buf, read(&n("attn_k_inp_norm"))?.buf, read(&n("attn_v_inp_norm"))?.buf]
            };
            let attn_res = match f.tensor(&n("attn_res_query")) {
                Some(t) => {
                    let nq = if t.shape.len() > 1 { t.shape[0] as usize } else { 1 };
                    Some((read(&n("attn_res_query"))?.buf, nq))
                }
                None if l == 0 => None,
                None => return Err(e(format!("no {}", n("attn_res_query")))),
            };
            let exp = |which: &str, loaded: &std::cell::Cell<u64>| -> Result<Experts> {
                let name = format!("blk.{l}.ffn_{which}_exps.weight");
                let m = mat(f, &gpu, silo, &name, loaded)?;
                let t = f.tensor(&name).ok_or_else(|| e(format!("no {name}")))?;
                if t.shape.len() != 3 || t.shape[0] as usize != g.experts {
                    return Err(e(format!("{name}: {:?}, not [{} experts, rows, cols]", t.shape, g.experts)));
                }
                let (rows, cols) = (t.shape[1] as usize, t.shape[2] as usize);
                let stride = m.buf.len / g.experts;
                let (scale, scale_h) = match f.tensor(&format!("blk.{l}.ffn_{which}_exps.scale")) {
                    Some(st) => {
                        let raw = f.read(st).map_err(|x| e(x.0))?;
                        let h: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                        (Some(DevBuf::from_f32(&gpu, &h)?), h)
                    }
                    None => (None, vec![1.0; g.experts]),
                };
                Ok(Experts { buf: m.buf, ty: m.ty, rows, cols, stride, packed: m.packed, scale, scale_h })
            };
            let gu = exp("gate_up", &loaded)?;
            let down = exp("down", &loaded)?;
            let read = |name: &str| -> Result<Mat> { mat(f, &gpu, silo, name, &loaded) };
            let ly = Layer {
                swa,
                norm,
                q: read(&n("attn_q"))?,
                k: read(&n("attn_k"))?,
                v: read(&n("attn_v"))?,
                o: read(&n("attn_output"))?,
                gate: read(&n("attn_gate"))?,
                rel: read(&n("attn_rel"))?,
                sink: read(&n("attn_sink_proj"))?,
                k_dyn: if swa { None } else { Some(read(&n("attn_k_conv_proj"))?) },
                v_dyn: if swa { None } else { Some(read(&n("attn_v_conv_proj"))?) },
                q_clip: read(&n("attn_q_clip"))?.buf,
                rel_clip: read(&n("attn_rel_clip"))?.buf,
                rel_bias: read(&n("attn_rel_bias"))?.buf,
                convs: [read(&n("attn_k_conv"))?.buf, read(&n("attn_v_conv"))?.buf, read(&n("attn_post_conv"))?.buf, read(&n("ffn_post_conv"))?.buf],
                attn_res,
                ffn_res: read(&n("ffn_res_query"))?.buf,
                ffn_norm: read(&n("ffn_norm"))?.buf,
                router: read(&n("ffn_gate_inp"))?,
                exp_bias: match f.tensor(&format!("blk.{l}.exp_probs_b.bias")) {
                    Some(_) => Some(read(&format!("blk.{l}.exp_probs_b.bias"))?.buf),
                    None => None,
                },
                gu,
                down,
            };
            if ly.gu.rows != 2 * g.n_ff || ly.gu.cols != g.n_embd || ly.down.rows != g.n_embd || ly.down.cols != g.n_ff {
                return Err(e(format!("layer {l}'s experts: gate|up {}x{}, down {}x{}", ly.gu.rows, ly.gu.cols, ly.down.rows, ly.down.cols)));
            }
            layers.push(ly);
            if l % 6 == 5 {
                log(format!("inkling2: layer {} of {} ({:.1} GiB, {:.0} s)", l + 1, g.layers, gib(loaded.get()), t0.elapsed().as_secs_f64()));
            }
        }
        let read = |name: &str| -> Result<Mat> { mat(f, &gpu, silo, name, &loaded) };
        // the controllers in float32 (UD-Q8_K_XL stores them in BF16; the fused decode steps read float32): exact
        let read32 = |name: &str| -> Result<Mat> {
            let m = read(name)?;
            match m.ty {
                GType::F32 => return Ok(m),
                GType::BF16 => {}
                t => return Err(e(format!("{name}: {} (float32 or BF16 expected)", t.name()))),
            }
            let mut raw = vec![0u8; m.rows * m.cols * 2];
            m.buf.read(0, &mut raw)?;
            let wide: Vec<u8> = raw.chunks_exact(2).flat_map(|b| [0, 0, b[0], b[1]]).collect();
            let buf = DevBuf::new(&gpu, wide.len())?;
            buf.write(0, &wide)?;
            Ok(Mat { buf, ty: GType::F32, ..m })
        };
        let mut loops = Vec::new();
        for l in g.core.0..g.core.1 {
            let n = |s: &str| format!("blk.{l}.loop_{s}.weight");
            let ctrl = ["q", "k", "v", "ffn"];
            let part = |what: &str| -> Result<[Mat; 4]> {
                let v: Vec<Mat> = ctrl.iter().map(|c| read32(&n(&format!("{c}_ctrl_{what}")))).collect::<Result<_>>()?;
                <[Mat; 4]>::try_from(v).map_err(|_| e("four controllers"))
            };
            let down = part("down")?;
            let gain = part("gain")?;
            let forget = part("forget")?;
            loops.push(Loop { msg_q: read(&n("msg_query"))?.buf, down, gain, forget });
        }
        let tok_norm = read("token_embd_norm.weight")?.buf;
        let output_norm = read("output_norm.weight")?.buf;
        let output_res = read("output_res_query.weight")?.buf;
        let output = read(if f.tensor("output.weight").is_some() { "output.weight" } else { "token_embd.weight" })?;
        if output.rows != g.vocab_pad || g.vocab > g.vocab_pad {
            return Err(e(format!("the output matrix has {} rows for a vocabulary of {} (padded {})", output.rows, g.vocab, g.vocab_pad)));
        }
        gpu.sync()?;
        let arena = Arena::new(&gpu, arena_bytes(&g, chunk))?;
        let w16 = DevBuf::new(&gpu, w16_bytes)?;
        let ds = match (&dfile, silo) {
            // a drafter that does not load: the model without drafts
            (Some(d), Some(sl)) => match dspark::load(d, &g, &gpu, k, sl, &output, &arena) {
                Ok(x) => {
                    loaded.set(loaded.get() + x.bytes);
                    Some(x)
                }
                Err(x) => {
                    log(format!("inkling2: the drafter does not load ({}) - no drafts", x.0));
                    None
                }
            },
            _ => None,
        };
        let drafts = ds.as_ref().map_or(0, |d| dspark::draft_count().unwrap_or(5).min(d.block - 1));
        if let Some(d) = &ds {
            log(format!("inkling2: the DSpark drafter ({} MB, block of {}), {drafts} drafts a step", d.bytes >> 20, d.block));
        }
        let feats = match &ds {
            Some(_) => Some(DevBuf::new(&gpu, chunk * dspark::FEATS * g.n_embd * 4)?),
            None => None,
        };
        let tq_tabs = match kvq {
            Some(q) => {
                let tab = |bits: u8, role: Role| -> Result<DevBuf> {
                    let t = nextsycl_kvquant::table(g.head, bits, role);
                    let b = DevBuf::new(&gpu, t.len() * 4)?;
                    b.write(0, &t.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    Ok(b)
                };
                Some([tab(q.keys, Role::Keys)?, tab(q.values, Role::Values)?])
            }
            None => None,
        };
        {
            let full: Vec<usize> = (0..g.slots()).filter(|&s| !g.swa[g.phys(s)]).collect();
            let (kr, vr) = full.iter().find(|&&s| slot_tq(&g, s, kvq)).map_or((g.head * 2, g.head * 2), |&s| slot_rows(&g, s, kvq));
            let exact: Vec<usize> = full.iter().copied().filter(|&s| kvq.is_some() && !slot_tq(&g, s, kvq)).collect();
            let per_token: usize = full.iter().map(|&s| {
                let (a, b) = slot_rows(&g, s, kvq);
                g.heads_kv * (a + b)
            }).sum();
            log(format!("inkling2: full-attention caches {} ({} slots {full:?}, keys {kr} + values {vr} bytes a position and key head{}; {:.2} KiB a token of context)",
                        kvq.map_or("exact (half; NS_KV_QUANT=off)".to_string(), |q| format!("TurboQuant {q} (NS_KV_QUANT)")), full.len(),
                        if exact.is_empty() { String::new() } else { format!("; slots {exact:?} exact (NS_INK2_KV_EXACT)") }, per_token as f64 / 1024.0));
        }
        // copy drafts (NS_INK2_ECHO): their verify passes are decode passes (up to MAXV rows: the decode products' and the
        // convolutions' snapshots' rows; each row bit for bit a one-row pass's)
        let echo = echo_setting().unwrap_or_else(|| echo_default(output.ty));
        let echo_rows = if echo {
            std::env::var("NS_INK2_ECHO_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(MAXV).min(MAXV)
        } else {
            0
        };
        let echo_rows = if echo_rows < 2 { 0 } else { echo_rows };
        ECHO_LOADED.store(echo_rows > 0, std::sync::atomic::Ordering::Relaxed);
        if echo_rows > 0 {
            log(format!("NS_INK2_ECHO: copy drafts from the conversation, verify passes of up to {echo_rows} rows"));
        } else if echo_setting().is_none() {
            log(format!("NS_INK2_ECHO: no copy drafts by default for this file (its {} head: they do not pay here; NS_INK2_ECHO=1 turns them on)", output.ty.name()));
        }
        let echo_fix = std::env::var("NS_INK2_ECHO_FIX").ok().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v >= 2).map(|v| v.min(echo_rows.max(2)));
        let steplog = std::env::var("NS_INK2_STEPLOG").ok().and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new);
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("inkling2: {} layers ({} applications a token: [{}, {}) x {}), {:.1} GiB on {} in {load_s:.0} s; prompt chunks of {chunk}", g.layers,
                    g.order().len(), g.core.0, g.core.1, g.passes, gib(loaded.get()), gpu.name));
        Ok(Inkling2 { g, file: f, gpu, arena, w16, k, silo, layers, loops, tok_norm, output_norm, output_res, output, embd, chunk, work: Mutex::new(()),
                      prof: std::env::var("NS_INK2_PROFILE").is_ok_and(|v| v == "1" || v == "gpu").then(|| Mutex::new(Default::default())), load_s, load_bytes: loaded.get(),
                      gpu_stamps: std::env::var("NS_INK2_PROFILE").is_ok_and(|v| v == "gpu"), stamps: Mutex::new(Vec::new()),
                      fused_on: std::env::var("NS_INK2_FUSED").map_or(true, |v| v != "0"),
                      union: std::env::var("NS_INK2_UNION").is_ok_and(|v| v == "1").then(|| Mutex::new(Default::default())), ds, drafts, feats, kvq, tq_tabs,
                      ds_time: Mutex::new((0.0, 0, 0)), echo_rows, echo_fix, echo_count: Mutex::new((0, 0, 0, 0)), steplog,
                      echo_xcheck: echo_fix.is_none() && std::env::var("NS_INK2_ECHO_XCHECK").map_or(true, |v| v != "0") })
    }

    /// A kernel call, its return code checked (NS_INK2_PROFILE=1: timed, the queue drained before and after)
    fn op(&self, name: &'static str, f: impl FnOnce() -> c_int) -> Result<()> {
        let Some(p) = &self.prof else { return ffi::check(f(), name) };
        if self.gpu_stamps {
            // device timestamps around the launch, read at the pass's end (no syncs: the GPU's own time)
            let a = nextsycl_core::api()?;
            let (mut t0, mut t1) = (0i64, 0i64);
            // SAFETY: out pointers to locals.
            unsafe { (a.stamp)(self.raw(), &mut t0) };
            ffi::check(f(), name)?;
            // SAFETY: as above.
            unsafe { (a.stamp)(self.raw(), &mut t1) };
            self.stamps.lock().unwrap().push((name, t0, t1));
            return Ok(());
        }
        self.gpu.sync()?;
        let t0 = Instant::now();
        ffi::check(f(), name)?;
        self.gpu.sync()?;
        let mut m = p.lock().unwrap();
        let ent = m.entry(name).or_insert((0.0, 0));
        ent.0 += t0.elapsed().as_secs_f64();
        ent.1 += 1;
        Ok(())
    }

    /// The pass's device timestamps into the profile (NS_INK2_PROFILE=gpu)
    fn stamps_in(&self) -> Result<()> {
        let Some(p) = &self.prof else { return Ok(()) };
        let v: Vec<(&'static str, i64, i64)> = std::mem::take(&mut *self.stamps.lock().unwrap());
        if v.is_empty() {
            return Ok(());
        }
        let a = nextsycl_core::api()?;
        let mut m = p.lock().unwrap();
        for (name, t0, t1) in v {
            let mut ns = 0f64;
            // SAFETY: two tickets of this queue; waits for them.
            unsafe { (a.elapsed)(self.raw(), t0, t1, &mut ns) };
            let ent = m.entry(name).or_insert((0.0, 0));
            ent.0 += ns * 1e-9;
            ent.1 += 1;
        }
        Ok(())
    }

    /// The profile's lines (`report`): each kernel's time in all and a token
    pub fn profile_lines(&self, tokens: usize) -> Vec<String> {
        let mut out = Vec::new();
        if self.echo_rows >= 2 {
            let (st, d, a, x) = self.copy_counts();
            out.push(format!("[copy drafts: {a} of {d} accepted, {st} copy steps, {x} chains the drafter turned down]"));
        }
        if let Some(u) = &self.union {
            for (rows, (sum, n, max)) in u.lock().unwrap().iter() {
                out.push(format!("[experts of a {rows}-row pass: {:.2} distinct a layer application on average, {max} at most ({n} applications; {} a row)]",
                                 *sum as f64 / (*n).max(1) as f64, self.g.used));
            }
        }
        let (ds_s, ds_n, ds_idle) = *self.ds_time.lock().unwrap();
        if ds_n + ds_idle > 0 {
            out.push(format!("[drafter: {ds_n} passes, {:.2} ms a pass (wall); {ds_idle} steps backed off; lazy feed {}]", ds_s * 1000.0 / ds_n.max(1) as f64,
                             if dspark::draft_lazy() { "on" } else { "off" }));
        }
        let Some(p) = &self.prof else { return out };
        let m = p.lock().unwrap();
        let mut v: Vec<_> = m.iter().collect();
        v.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        out.extend(v.iter().map(|(n, (s, c))| format!("[profile {n:<16} {s:>8.3} s {c:>8} calls {:>8.3} ms/token]", s * 1000.0 / (tokens + 1) as f64)));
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
    pub fn has_draft(&self) -> bool {
        self.drafts > 0
    }
    /// The most rows a verify pass has: a copy chain's (NS_INK2_ECHO_ROWS) or the drafter's (its drafts + 1)
    pub fn max_verify(&self) -> usize {
        (self.drafts + 1).max(self.echo_rows)
    }

    fn raw(&self) -> *mut std::ffi::c_void {
        self.gpu.raw()
    }

    fn f32(&self, n: usize) -> Result<DevBuf> {
        self.ab(n * 4)
    }

    /// n bytes of the arena - never an allocation of its own past its end: such a buffer would be freed when it goes
    /// out of scope while kernels queued on it have not run (a page fault on the GPU)
    fn ab(&self, n: usize) -> Result<DevBuf> {
        let at = self.arena.mark().next_multiple_of(256);
        if at + n > self.arena.len() {
            return Err(e(format!("inkling2: the work memory ({:.0} MiB) is short of {:.1} MiB more for this pass (NS_INK2_CHUNK smaller)",
                                 self.arena.len() as f64 / (1 << 20) as f64, (at + n - self.arena.len()) as f64 / (1 << 20) as f64)));
        }
        self.arena.bytes(n)
    }

    /// y [t, w.rows] = x [t, w.cols] . W^T: decode rows through the stored blocks, prompt rows through half
    fn matmul(&self, w: &Mat, x: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        let k = self.k;
        let (n, kk) = (w.rows as i64, w.cols as i64);
        let ty = w.ty.code() as c_int;
        if t <= MAXV {
            if let (true, Some(s)) = (w.packed, self.silo) {
                // a repacked matrix: the silo's product on x quantized (its work rewound after)
                let mark = self.arena.mark();
                let q = self.xq(x, w.cols, t)?.ok_or_else(|| e("decode rows without the silo's activations"))?;
                // SAFETY: the repacked matrix, x's quants, y [t, rows].
                self.op("mv silo", || unsafe { (s.mv)(self.raw(), ty, w.buf.ptr(), q.ptr(), y.fp(), kk, n, t as i64) })?;
                self.arena.rewind(mark);
                return Ok(());
            }
            // SAFETY: arithmetic only.
            if let Some(s) = self.silo.filter(|s| unsafe { (s.fmv_supported)(ty, kk) } != 0) {
                // SAFETY: the float32 / BF16 matrix, x [t, cols], y [t, rows].
                return self.op("fmv silo", || unsafe { (s.fmv)(self.raw(), ty, w.buf.ptr(), x.fp(), y.fp(), kk, n, t as i64) });
            }
            // SAFETY: the matrix's blocks, x [t, cols], y [t, rows].
            return self.op("mv", || unsafe { (k.mv)(self.raw(), ty, w.buf.ptr(), x.fp(), y.fp(), kk, n, t as i64) });
        }
        if w.ty == GType::F32 {
            // SAFETY: x [t, cols], the matrix [rows, cols] float32, y [t, rows].
            return self.op("gemm", || unsafe { (k.gemm)(self.raw(), t as i64, n, kk, x.fp(), kk, w.buf.fp(), y.fp(), n, 0) });
        }
        let elems = w.rows * w.cols;
        if elems * 2 > self.w16.len {
            return Err(e(format!("a {}x{} matrix past the half buffer", w.rows, w.cols)));
        }
        // SAFETY: the blocks (or the silo's repacking) -> rows x cols halfs in w16; x [t, cols] -> half; y [t, rows] = xh . w16^T.
        match (w.packed, self.silo) {
            (true, Some(s)) => self.op("expand silo", || unsafe { (s.unpack_f16)(self.raw(), ty, w.buf.ptr(), n, 0, n, kk, self.w16.ptr().cast()) })?,
            _ => self.op("expand", || unsafe { (k.dequant_f16)(self.raw(), ty, w.buf.ptr(), elems as i64, self.w16.ptr().cast()) })?,
        }
        // x in half only for this product (the arena's later work reuses it: the queue is in order)
        let mark = self.arena.mark();
        let xh = self.ab(t * w.cols * 2)?;
        self.op("to half", || unsafe { (k.to_f16)(self.raw(), x.fp(), xh.ptr().cast(), (t * w.cols) as i64) })?;
        self.op("gemm f16", || unsafe { (k.gemm_f16)(self.raw(), t as i64, n, kk, xh.ptr().cast(), kk, self.w16.ptr().cast(), y.fp(), n, 0) })?;
        self.arena.rewind(mark);
        Ok(())
    }

    /// x [t, w.cols] . W^T into a new buffer
    fn mm(&self, w: &Mat, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let y = self.f32(t * w.rows)?;
        self.matmul(w, x, t, &y)?;
        Ok(y)
    }

    fn rms(&self, x: &DevBuf, w: &DevBuf, t: usize) -> Result<DevBuf> {
        let c = self.g.n_embd;
        let y = self.f32(t * c)?;
        // SAFETY: x and y [t, c], w c floats.
        self.op("rms norm", || unsafe { (self.k.rms_norm)(self.raw(), x.fp(), w.fp(), y.fp(), t as i64, c as i64, self.g.eps) })?;
        Ok(y)
    }

    /// The silo when decode rows use it
    fn dec(&self, t: usize) -> Option<&'static ffi::Silo> {
        self.silo.filter(|_| t <= MAXV)
    }

    /// x [t, n] quantized for the silo's decode products (None: prompt rows, or no silo)
    fn xq(&self, x: &DevBuf, n: usize, t: usize) -> Result<Option<DevBuf>> {
        let Some(s) = self.dec(t) else { return Ok(None) };
        // SAFETY: arithmetic only; then x [t, n] -> its quants and scales.
        let q = self.ab(unsafe { (s.xq_bytes)(t as i64, n as i64) })?;
        self.op("xq", || unsafe { (s.xq)(self.raw(), x.fp(), q.ptr(), t as i64, n as i64) })?;
        Ok(Some(q))
    }

    /// The RMS norm (weight w) of x [t, C], and for decode rows with the silo its quantized form too (one launch)
    fn rms_q(&self, x: &DevBuf, w: &DevBuf, t: usize) -> Result<(DevBuf, Option<DevBuf>)> {
        let Some(s) = self.dec(t) else { return Ok((self.rms(x, w, t)?, None)) };
        let c = self.g.n_embd;
        let y = self.f32(t * c)?;
        // SAFETY: arithmetic only; then x [t, c] normed into y and its quants.
        let q = self.ab(unsafe { (s.xq_bytes)(t as i64, c as i64) })?;
        self.op("rms xq", || unsafe { (s.rms_xq)(self.raw(), x.fp(), w.fp(), y.fp(), q.ptr(), t as i64, c as i64, self.g.eps) })?;
        Ok((y, Some(q)))
    }

    /// Several products of decode rows in one launch when the silo takes them all (each its matrix, input and quantized
    /// input), else each alone
    fn mm_many(&self, jobs: &[(&Mat, &DevBuf, Option<&DevBuf>)], t: usize) -> Result<Vec<DevBuf>> {
        if let Some(s) = self.dec(t) {
            // SAFETY: arithmetic only.
            let all = jobs.len() <= 8 && jobs.iter().all(|(w, _, q)| q.is_some() && unsafe { (s.supported)(w.ty.code() as c_int, w.cols as i64) } != 0);
            if all {
                let ys: Vec<DevBuf> = jobs.iter().map(|(w, _, _)| self.f32(t * w.rows)).collect::<Result<_>>()?;
                let ty: Vec<c_int> = jobs.iter().map(|(w, _, _)| w.ty.code() as c_int).collect();
                let wp: Vec<*const std::ffi::c_void> = jobs.iter().map(|(w, _, _)| w.buf.ptr() as *const _).collect();
                let qp: Vec<*const std::ffi::c_void> = jobs.iter().map(|(_, _, q)| q.map_or(std::ptr::null(), |q| q.ptr() as *const _)).collect();
                let yp: Vec<*mut f32> = ys.iter().map(|y| y.fp()).collect();
                let rows: Vec<i64> = jobs.iter().map(|(w, _, _)| w.rows as i64).collect();
                let cols: Vec<i64> = jobs.iter().map(|(w, _, _)| w.cols as i64).collect();
                // SAFETY: each job's matrix, quantized input [t, cols] and output [t, rows], as the arrays say.
                self.op("mv many silo", || unsafe {
                    (s.mv_many)(self.raw(), jobs.len() as c_int, ty.as_ptr(), wp.as_ptr(), qp.as_ptr(), yp.as_ptr(), rows.as_ptr(), cols.as_ptr(), t as i64)
                })?;
                return Ok(ys);
            }
        }
        jobs.iter().map(|(w, x, q)| self.mmq(w, x, *q, t)).collect()
    }

    /// x [t, w.cols] . W^T: through the silo's products when x is quantized for them (xq) and they take the type
    fn mmq(&self, w: &Mat, x: &DevBuf, xq: Option<&DevBuf>, t: usize) -> Result<DevBuf> {
        if let (Some(s), Some(q)) = (self.dec(t), xq) {
            // SAFETY: arithmetic only.
            if unsafe { (s.supported)(w.ty.code() as c_int, w.cols as i64) } != 0 {
                let y = self.f32(t * w.rows)?;
                // SAFETY: the matrix's blocks, x's quants, y [t, rows].
                self.op("mv silo", || unsafe { (s.mv)(self.raw(), w.ty.code() as c_int, w.buf.ptr(), q.ptr(), y.fp(), w.cols as i64, w.rows as i64, t as i64) })?;
                return Ok(y);
            }
        }
        self.mm(w, x, t)
    }

    /// The depth attention: `nq` mixes [nq, t, C] of the states (at most 8) by `query`
    fn mix(&self, states: &[&DevBuf], query: &DevBuf, nq: usize, t: usize) -> Result<DevBuf> {
        let c = self.g.n_embd;
        let out = self.f32(nq * t * c)?;
        let ptrs: Vec<*const f32> = states.iter().map(|s| s.fp() as *const f32).collect();
        // SAFETY: each state [t, c] on this GPU, query [nq, c], out [nq, t, c].
        self.op("mix", || unsafe { (self.k.mix)(self.raw(), ptrs.as_ptr(), ptrs.len() as i64, query.fp(), nq as i64, out.fp(), t as i64, c as i64, 1e-6) })?;
        Ok(out)
    }

    /// A loop controller on x [t, C] with its message
    fn control(&self, lp: &Loop, which: usize, x: &DevBuf, msg: &DevBuf, t: usize) -> Result<DevBuf> {
        let c = self.g.n_embd;
        let out = self.f32(t * c)?;
        // its work rewound after (the queue is in order)
        let mark = self.arena.mark();
        let z = self.f32(t * 2 * c)?;
        // SAFETY: x, msg [t, c]; z [t, 2c].
        self.op("ctrl z", || unsafe { (self.k.ctrl_z)(self.raw(), x.fp(), msg.fp(), z.fp(), t as i64, c as i64, 1e-6) })?;
        let u = self.mm(&lp.down[which], &z, t)?;
        let fo = self.mm(&lp.forget[which], &u, t)?;
        let gn = self.mm(&lp.gain[which], &u, t)?;
        // SAFETY: all [t, c].
        self.op("ctrl apply", || unsafe { (self.k.ctrl_apply)(self.raw(), x.fp(), msg.fp(), fo.fp(), gn.fp(), out.fp(), t as i64, c as i64) })?;
        self.arena.rewind(mark);
        Ok(out)
    }

    /// A short convolution of x [t, ch] with slot `ss`'s state group `grp` (dyn: [t, heads, 4] taps)
    #[allow(clippy::too_many_arguments)]
    fn conv(&self, ss: &SlotState, grp: usize, w: &DevBuf, x: &DevBuf, dynt: Option<&DevBuf>, t: usize) -> Result<DevBuf> {
        let groups = self.g.conv_groups();
        let ch = groups[grp];
        let off: usize = groups[..grp].iter().sum();
        let state = ss.conv.view(3 * off * 4, 3 * ch * 4)?;
        let snap = if t <= MAXV { Some(ss.snap.view((3 + MAXV) * off * 4, (3 + t) * ch * 4)?) } else { None };
        let out = self.f32(t * ch)?;
        let taps = if dynt.is_some() { 2 * self.g.conv + 1 } else { self.g.conv + 1 };
        let inv = 1.0 / (taps as f32).sqrt();
        let heads = self.g.heads_kv as i64;
        // SAFETY: x / out [t, ch], the state [3, ch], w [ch, 4], dyn [t, heads, 4], snap [3 + t, ch].
        self.op("conv", || unsafe {
            (self.k.conv)(self.raw(), x.fp(), state.fp(), w.fp(), dynt.map_or(std::ptr::null(), |d| d.fp()), out.fp(),
                          snap.as_ref().map_or(std::ptr::null_mut(), |s| s.fp()), t as i64, ch as i64, heads, inv)
        })?;
        Ok(out)
    }

    /// The tokens' embeddings [t, n_embd] (their rows read from the file, expanded on the GPU)
    fn embed(&self, tokens: &[u32]) -> Result<DevBuf> {
        let g = &self.g;
        let row = self.embd.ty.bytes(g.n_embd as u64).ok_or_else(|| e("the embedding's row size"))? as usize;
        let mut raw = vec![0u8; tokens.len() * row];
        for (i, t) in tokens.iter().enumerate() {
            if *t as usize >= g.vocab {
                return Err(e(format!("token {t} past the vocabulary ({})", g.vocab)));
            }
            self.file.read_into(&self.embd, *t as u64 * row as u64, &mut raw[i * row..(i + 1) * row]).map_err(|x| e(x.0))?;
        }
        let src = self.ab(raw.len())?;
        src.write_async(0, &raw)?;
        let x = self.f32(tokens.len() * g.n_embd)?;
        // SAFETY: the rows' blocks -> float32.
        self.op("dequant", || unsafe { (self.k.dequant)(self.raw(), self.embd.ty.code() as c_int, src.ptr(), (tokens.len() * g.n_embd) as i64, x.fp()) })?;
        Ok(x)
    }

    /// Expert x of a stack expanded to half into w16 (from its GGUF blocks, or the silo's repacked stack of `experts`)
    fn expand_expert(&self, st: &Experts, x: usize, experts: usize) -> Result<()> {
        let ty = st.ty.code() as c_int;
        let (rows, cols) = (st.rows as i64, st.cols as i64);
        match (st.packed, self.silo) {
            // SAFETY: rows [x rows, (x + 1) rows) of the repacked stack -> rows x cols halfs in w16.
            (true, Some(s)) => self.op("expand silo", || unsafe {
                (s.unpack_f16)(self.raw(), ty, st.buf.ptr(), experts as i64 * rows, x as i64 * rows, rows, cols, self.w16.ptr().cast())
            }),
            _ => {
                let w = st.buf.view(x * st.stride, st.stride)?;
                // SAFETY: the expert's blocks -> rows x cols halfs in w16.
                self.op("expand", || unsafe { (self.k.dequant_f16)(self.raw(), ty, w.ptr(), rows * cols, self.w16.ptr().cast()) })
            }
        }
    }

    /// The routed experts on h [t, C] (normed): their weighted sum [t, C]
    fn moe(&self, ly: &Layer, h: &DevBuf, hq: Option<&DevBuf>, t: usize) -> Result<DevBuf> {
        let (g, k) = (&self.g, self.k);
        let (c, kk, ff) = (g.n_embd, g.used, g.n_ff);
        let ids = self.ab(t * kk * 4)?;
        let wts = self.f32(t * kk)?;
        let out = self.f32(t * c)?;
        let (gu, dn) = (&ly.gu, &ly.down);
        let bias = ly.exp_bias.as_ref().map_or(std::ptr::null(), |b| b.fp() as *const f32);
        let logits = self.f32(t * g.experts)?;
        match self.fused(t).filter(|_| ly.router.ty == GType::F32 && g.experts % 8 == 0 && g.experts <= 128) {
            // decode rows: the router's product and choice in one launch
            // SAFETY: h [t, c], the router [E, c] float32, the scratch logits and the counters; ids, weights [t, K].
            Some(sl) => self.op("router silo", || unsafe {
                (sl.fused.router)(self.raw(), h.fp(), ly.router.buf.fp(), bias, logits.fp(), ids.ptr().cast(), wts.fp(), t as i64,
                                  g.experts as i64, c as i64, kk as i64, g.w_scale)
            })?,
            None => {
                self.matmul(&ly.router, h, t, &logits)?;
                // SAFETY: logits [t, E] -> ids, weights [t, K].
                self.op("route", || unsafe { (k.route)(self.raw(), logits.fp(), bias, ids.ptr().cast(), wts.fp(), t as i64, g.experts as i64, kk as i64, g.w_scale) })?
            }
        }
        if let (Some(u), true) = (&self.union, t <= MAXV) {
            let mut b = vec![0u8; t * kk * 4];
            ids.read(0, &mut b)?;
            let mut set: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            set.sort_unstable();
            set.dedup();
            let mut m = u.lock().unwrap();
            let ent = m.entry(t).or_insert((0, 0, 0));
            ent.0 += set.len() as u64;
            ent.1 += 1;
            ent.2 = ent.2.max(set.len() as u64);
        }
        // the experts' work rewound after (the queue is in order)
        let mark = self.arena.mark();
        if let (Some(s), Some(q)) = (self.dec(t), hq) {
            if gu.packed && dn.packed {
                // SAFETY: arithmetic only; then gate | up and SiTU into the act's quants, the down products weighted into out.
                let aq = self.ab(unsafe { (s.xq_bytes)((t * kk) as i64, ff as i64) })?;
                let sc = |e: &Experts| e.scale.as_ref().map_or(std::ptr::null(), |s| s.fp() as *const f32);
                if t > 1 && union_on() {
                    // rows that share experts: each distinct expert's weights read once for all its pairs
                    let p = t * kk;
                    let uni = self.ab((1 + 2 * p + 16 * p) * 4)?;
                    let part = self.f32(p * dn.rows)?;
                    // SAFETY: ids [p] -> uni; then the products as silo.h names them.
                    unsafe {
                        self.op("experts union", || (s.moe_union)(self.raw(), ids.ptr().cast(), p as i64, uni.ptr().cast()))?;
                        self.op("experts gu silo", || (s.moe_gu_union)(self.raw(), gu.ty.code() as c_int, gu.buf.ptr(), g.experts as i64, sc(gu), uni.ptr().cast(), q.ptr(),
                                                                       aq.ptr(), t as i64, kk as i64, gu.cols as i64, ff as i64, g.situ_beta, g.situ_lb))?;
                        self.op("experts down silo", || (s.moe_down_union)(self.raw(), dn.ty.code() as c_int, dn.buf.ptr(), g.experts as i64, sc(dn), uni.ptr().cast(),
                                                                           wts.fp(), aq.ptr(), part.fp(), out.fp(), t as i64, kk as i64, ff as i64, dn.rows as i64))?;
                    }
                    self.arena.rewind(mark);
                    return Ok(out);
                }
                self.op("experts gu silo", || unsafe {
                    (s.moe_gu)(self.raw(), gu.ty.code() as c_int, gu.buf.ptr(), g.experts as i64, sc(gu), ids.ptr().cast(), q.ptr(), aq.ptr(), t as i64, kk as i64,
                               gu.cols as i64, ff as i64, g.situ_beta, g.situ_lb)
                })?;
                self.op("experts down silo", || unsafe {
                    (s.moe_down)(self.raw(), dn.ty.code() as c_int, dn.buf.ptr(), g.experts as i64, sc(dn), ids.ptr().cast(), wts.fp(), aq.ptr(), out.fp(), t as i64,
                                 kk as i64, ff as i64, dn.rows as i64)
                })?;
                return Ok(out);
            }
        }
        if t <= MAXV {
            if gu.packed || dn.packed {
                return Err(e("the silo's repacked experts without its quantized activations"));
            }
            let y = self.f32(t * kk * gu.rows)?;
            let act = self.f32(t * kk * ff)?;
            let d = self.f32(t * kk * c)?;
            // SAFETY: each (row, expert) pair's product from its expert's blocks; SiTU; the down products; the sum.
            unsafe {
                self.op("experts gu", || (k.moe_mv)(self.raw(), gu.ty.code() as c_int, gu.buf.ptr(), gu.stride, gu.scale.as_ref().map_or(std::ptr::null(), |s| s.fp()),
                                                    ids.ptr().cast(), h.fp(), 0, y.fp(), t as i64, kk as i64, gu.cols as i64, gu.rows as i64))?;
                self.op("situ", || (k.situ)(self.raw(), y.fp(), std::ptr::null(), act.fp(), std::ptr::null_mut(), (t * kk) as i64, ff as i64, g.situ_beta, g.situ_lb))?;
                self.op("experts down", || (k.moe_mv)(self.raw(), dn.ty.code() as c_int, dn.buf.ptr(), dn.stride, dn.scale.as_ref().map_or(std::ptr::null(), |s| s.fp()),
                                                      ids.ptr().cast(), act.fp(), 1, d.fp(), t as i64, kk as i64, dn.cols as i64, dn.rows as i64))?;
                self.op("combine", || (k.combine)(self.raw(), d.fp(), wts.fp(), out.fp(), t as i64, kk as i64, c as i64))?;
            }
            return Ok(out);
        }
        // a prompt chunk: the rows grouped by expert on the host, each expert's rows one product
        let mut hid = vec![0u8; t * kk * 4];
        ids.read(0, &mut hid)?;
        let mut hw = vec![0u8; t * kk * 4];
        wts.read(0, &mut hw)?;
        let id: Vec<usize> = hid.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).collect();
        let wv: Vec<f32> = hw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let mut by: Vec<Vec<usize>> = vec![Vec::new(); g.experts];
        for (p, &x) in id.iter().enumerate() {
            if x >= g.experts {
                return Err(e(format!("the router chose expert {x}")));
            }
            by[x].push(p);
        }
        let m = t * kk;
        let mut tok = Vec::with_capacity(m);
        let mut rs = Vec::with_capacity(m);
        let mut at = vec![0usize; m];
        let mut runs = Vec::new();
        for (x, ps) in by.iter().enumerate() {
            if ps.is_empty() {
                continue;
            }
            runs.push((x, tok.len(), ps.len()));
            for &p in ps {
                at[p] = tok.len();
                tok.push((p / kk) as i32);
                rs.push(gu.scale_h[x]);
            }
        }
        // each token's entries: its K rows, weighted (the down product's scale folded in)
        let mut t_ptr = Vec::with_capacity(t + 1);
        let mut ent = Vec::with_capacity(m);
        let mut cw = Vec::with_capacity(m);
        for r in 0..t {
            t_ptr.push(ent.len() as i32);
            for j in 0..kk {
                let p = r * kk + j;
                ent.push(at[p] as i32);
                cw.push(wv[p] * dn.scale_h[id[p]]);
            }
        }
        t_ptr.push(ent.len() as i32);
        let up_i = |v: &[i32]| -> Result<DevBuf> {
            let b = self.ab(v.len() * 4)?;
            b.write_async(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            Ok(b)
        };
        let up_f = |v: &[f32]| -> Result<DevBuf> {
            let b = self.ab(v.len() * 4)?;
            b.write_async(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            Ok(b)
        };
        let (tok_d, rs_d, tp_d, ent_d, cw_d) = (up_i(&tok)?, up_f(&rs)?, up_i(&t_ptr)?, up_i(&ent)?, up_f(&cw)?);
        let xh = self.ab(m * c * 2)?;
        let y = self.f32(m * gu.rows)?;
        let act = self.ab(m * ff * 2)?;
        let d = self.f32(m * c)?;
        // SAFETY: rows of h gathered to half, [m, C]
        self.op("gather", || unsafe { (k.gather_f16)(self.raw(), h.fp(), tok_d.ptr().cast(), xh.ptr().cast(), m as i64, c as i64) })?;
        let (gn, gk) = (gu.rows as i64, gu.cols as i64);
        for &(x, r0, n) in &runs {
            // SAFETY: expert x's gate|up -> half in w16 (from its blocks, or the silo's repacked stack); its rows' product.
            self.expand_expert(gu, x, g.experts)?;
            self.op("gemm f16", || unsafe {
                (k.gemm_f16)(self.raw(), n as i64, gn, gk, xh.ptr().cast::<u16>().add(r0 * c), gk, self.w16.ptr().cast(), y.fp().add(r0 * gu.rows), gn, 0)
            })?;
        }
        // SAFETY: [m, 2F] scaled by its expert's factor -> SiTU in half [m, F]
        self.op("situ", || unsafe { (k.situ)(self.raw(), y.fp(), rs_d.fp(), std::ptr::null_mut(), act.ptr().cast(), m as i64, ff as i64, g.situ_beta, g.situ_lb) })?;
        let (dn_n, dn_k) = (dn.rows as i64, dn.cols as i64);
        for &(x, r0, n) in &runs {
            // SAFETY: expert x's down -> half in w16; its rows' product.
            self.expand_expert(dn, x, g.experts)?;
            self.op("gemm f16", || unsafe {
                (k.gemm_f16)(self.raw(), n as i64, dn_n, dn_k, act.ptr().cast::<u16>().add(r0 * ff), dn_k, self.w16.ptr().cast(), d.fp().add(r0 * c), dn_n, 0)
            })?;
        }
        out.fill(0)?;
        // SAFETY: each token's rows weighted into out [t, C]
        self.op("combine", || unsafe { (k.combine_rows)(self.raw(), d.fp(), tp_d.ptr().cast(), ent_d.ptr().cast(), cw_d.fp(), out.fp(), t as i64, c as i64) })?;
        self.arena.rewind(mark);
        Ok(out)
    }

    /// One layer application (slot `slot` of physical layer `l`, at `ip` in its pass) on the stream `cur`, its result
    /// into `dst`; `blocks` the depth attention's earlier states (a block's first layer adds `cur`); `msgs` [4, t, C]
    /// the loop's messages (passes 2 and 3)
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, ss: &SlotState, slot: usize, l: usize, cur: &DevBuf, dst: &DevBuf, blocks: &mut Vec<DevBuf>, msgs: Option<(&Loop, &DevBuf)>, t: usize, p0: usize,
             tap: Tap) -> Result<()> {
        let (g, k) = (&self.g, self.k);
        let ly = &self.layers[l];
        let c = g.n_embd;
        let tc = t * c * 4;
        let (hq, hk, hd) = (g.heads, g.heads_kv, g.head);
        let mark = self.arena.mark();
        // the attention's inputs: mixed over the depth (q, k, v on a full layer), then the loop's messages
        let mut st: Vec<&DevBuf> = blocks.iter().collect();
        st.push(cur);
        let mut inputs: Vec<DevBuf> = match &ly.attn_res {
            Some((q, nq)) => {
                let mixed = self.mix(&st, q, *nq, t)?;
                (0..3).map(|j| mixed.view(if *nq > 1 { j * tc } else { 0 }, tc)).collect::<Result<_>>()?
            }
            None => (0..3).map(|_| cur.view(0, tc)).collect::<Result<_>>()?,
        };
        if let Some((lp, m)) = msgs {
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = self.control(lp, j, inp, &m.view(j * tc, tc)?, t)?;
            }
        }
        // the normed inputs (and for decode rows with the silo their quantized forms)
        let (normed, nq): (Vec<DevBuf>, Vec<Option<DevBuf>>) = if ly.swa && msgs.is_none() {
            let (n0, q0) = self.rms_q(&inputs[0], &ly.norm[0], t)?;
            let qv = |q: &Option<DevBuf>| -> Result<Option<DevBuf>> { q.as_ref().map(|q| q.view(0, q.len)).transpose() };
            (vec![n0.view(0, tc)?, n0.view(0, tc)?, n0], vec![qv(&q0)?, qv(&q0)?, q0])
        } else {
            let v: Vec<(DevBuf, Option<DevBuf>)> = (0..3).map(|j| self.rms_q(&inputs[j], &ly.norm[j], t)).collect::<Result<_>>()?;
            v.into_iter().unzip()
        };
        let qd = hq * hd;
        let [q, kr, vr, r, gate]: [DevBuf; 5] = self.mm_many(&[(&ly.q, &normed[0], nq[0].as_ref()), (&ly.k, &normed[1], nq[1].as_ref()),
                                                               (&ly.v, &normed[2], nq[2].as_ref()), (&ly.rel, &normed[0], nq[0].as_ref()),
                                                               (&ly.gate, &normed[0], nq[0].as_ref())], t)?
            .try_into().map_err(|_| e("five products"))?;
        let sink = self.mm(&ly.sink, &normed[0], t)?;
        let kdyn = match &ly.k_dyn {
            Some(m) => Some(self.mm(m, &normed[1], t)?),
            None => None,
        };
        let vdyn = match &ly.v_dyn {
            Some(m) => Some(self.mm(m, &normed[2], t)?),
            None => None,
        };
        let kc = self.conv(ss, 0, &ly.convs[0], &kr, kdyn.as_ref(), t)?;
        let vc = self.conv(ss, 1, &ly.convs[1], &vr, vdyn.as_ref(), t)?;
        let alpha = if ly.swa { 0.0 } else { g.log_alpha };
        // SAFETY: the rows [t, heads, dims] in place.
        unsafe {
            self.op("clip", || (k.clip)(self.raw(), q.fp(), ly.q_clip.fp(), t as i64, hq as i64, hd as i64, g.qk_clip, alpha, g.log_floor, p0 as i64))?;
            self.op("clip", || (k.clip)(self.raw(), kc.fp(), std::ptr::null(), t as i64, hk as i64, hd as i64, g.qk_clip, 0.0, g.log_floor, p0 as i64))?;
            self.op("v norm", || (k.rms_rows)(self.raw(), vc.fp(), vc.fp(), (t * hk) as i64, hd as i64, g.eps))?;
            self.op("clip", || (k.clip)(self.raw(), r.fp(), ly.rel_clip.fp(), t as i64, hq as i64, g.rel_len as i64, g.rel_clip, alpha, g.log_floor, p0 as i64))?;
        }
        tap(&format!("Qcur-{slot}"), &q)?;
        tap(&format!("Kcur-{slot}"), &kc)?;
        tap(&format!("Vcur-{slot}"), &vc)?;
        tap(&format!("Rcur-{slot}"), &r)?;
        let att = self.f32(t * qd)?;
        let win = g.win(slot) as i64;
        let extent = if ly.swa { g.window } else { g.rel_extent } as i64;
        // SAFETY: the rows and caches as ink.h names them.
        unsafe {
            if let Some((tq, sl, tabs)) = self.tq_slot(ss) {
                // TurboQuant rows: stored, the queries rotated by the keys' rotation, the output back from the values'
                let (kb, vb) = (tq.keys as c_int, tq.values as c_int);
                let (kt, vt) = (tabs[0].fp(), tabs[1].fp());
                self.op("tq store", || (sl.tq.store)(self.raw(), kb, vb, kc.fp(), vc.fp(), t as i64, hk as i64, ss.cap as i64, p0 as i64, kt, vt, ss.kc.ptr(),
                                                    ss.vc.ptr()))?;
                self.op("tq rotate", || (sl.tq.rotate)(self.raw(), q.fp(), (t * hq) as i64, kt, 0))?;
                self.op("attention tq", || (sl.tq.attn_prompt)(self.raw(), kb, vb, q.fp(), ss.kc.ptr(), ss.vc.ptr(), r.fp(), ly.rel_bias.fp(), extent,
                                                              g.rel_len as i64, sink.fp(), att.fp(), t as i64, hq as i64, hk as i64, ss.cap as i64, p0 as i64,
                                                              win, kt, vt))?;
                self.op("tq rotate", || (sl.tq.rotate)(self.raw(), att.fp(), (t * hq) as i64, vt, 1))?;
            } else {
                self.op("kv store", || (k.kv_store)(self.raw(), kc.fp(), vc.fp(), t as i64, hk as i64, hd as i64, ss.cap as i64, p0 as i64, ss.kc.ptr(), ss.vc.ptr()))?;
                match self.silo.filter(|s| t > MAXV && (s.attn_prompt_supported)(hq as i64, hk as i64, hd as i64, g.rel_len as i64) != 0) {
                    // a prompt pass's rows: the silo's flash attention on XMX
                    Some(s) => self.op("attention silo", || (s.attn_prompt)(self.raw(), q.fp(), ss.kc.ptr(), ss.vc.ptr(), r.fp(), ly.rel_bias.fp(), extent,
                                                                           g.rel_len as i64, sink.fp(), att.fp(), t as i64, hq as i64, hk as i64, ss.cap as i64,
                                                                           p0 as i64, win))?,
                    None => {
                        let sc = (k.attn_scratch)(t as i64, hq as i64, hd as i64, p0 as i64, win) as usize;
                        let part = if sc > 0 { Some(self.f32(sc)?) } else { None };
                        self.op("attention", || (k.attn)(self.raw(), q.fp(), ss.kc.ptr(), ss.vc.ptr(), r.fp(), ly.rel_bias.fp(), extent, g.rel_len as i64, sink.fp(),
                                                         att.fp(), t as i64, hq as i64, hk as i64, hd as i64, ss.cap as i64, p0 as i64, win,
                                                         1.0 / (hd as f32).sqrt(), part.as_ref().map_or(std::ptr::null_mut(), |p| p.fp())))?;
                    }
                }
            }
            self.op("gate", || (k.gate)(self.raw(), att.fp(), gate.fp(), (t * qd) as i64))?;
        }
        let aq = self.xq(&att, qd, t)?;
        let o = self.mmq(&ly.o, &att, aq.as_ref(), t)?;
        let o = self.conv(ss, 2, &ly.convs[2], &o, None, t)?;
        tap(&format!("attn_out-{slot}"), &o)?;
        // the first layer of a block starts the stream again (the old one joins the blocks)
        if l.is_multiple_of(g.block) {
            blocks.push(cur.view(0, tc)?);
            dst.copy_within(0, &o, 0, tc)?;
        } else {
            // SAFETY: [t, C] each.
            self.op("add", || unsafe { (k.add)(self.raw(), cur.fp(), o.fp(), dst.fp(), (t * c) as i64) })?;
        }
        tap(&format!("ffn_inp-{slot}"), dst)?;
        // the attention's work is done with (the queue is in order): the FFN's reuses it
        self.arena.rewind(mark);
        let mut st: Vec<&DevBuf> = blocks.iter().collect();
        st.push(dst);
        let mut m = self.mix(&st, &ly.ffn_res, 1, t)?;
        if let Some((lp, msg)) = msgs {
            m = self.control(lp, 3, &m, &msg.view(3 * tc, tc)?, t)?;
        }
        let (h, hq) = self.rms_q(&m, &ly.ffn_norm, t)?;
        let f = self.moe(ly, &h, hq.as_ref(), t)?;
        let f = self.conv(ss, 3, &ly.convs[3], &f, None, t)?;
        tap(&format!("ffn_out-{slot}"), &f)?;
        // SAFETY: [t, C] each.
        self.op("add", || unsafe { (k.add)(self.raw(), dst.fp(), f.fp(), dst.fp(), (t * c) as i64) })?;
        tap(&format!("l_out-{slot}"), dst)?;
        self.arena.rewind(mark);
        Ok(())
    }

    /// A slot's TurboQuant setting, the silo and the tables (None: exact halves)
    fn tq_slot(&self, ss: &SlotState) -> Option<(KvQuant, &'static ffi::Silo, &[DevBuf; 2])> {
        if !ss.tq {
            return None;
        }
        Some((self.kvq?, self.silo?, self.tq_tabs.as_ref()?))
    }

    /// The silo's fused decode steps for a pass of `t` rows (decode rows, the silo there, NS_INK2_FUSED not 0)
    fn fused(&self, t: usize) -> Option<&'static ffi::Silo> {
        self.dec(t).filter(|_| self.fused_on)
    }

    /// A slot's convolution state group `grp` ([3, ch]) and, for decode rows, its snapshot ([3 + t, ch])
    fn conv_bufs(&self, ss: &SlotState, grp: usize, t: usize) -> Result<(DevBuf, Option<DevBuf>)> {
        let groups = self.g.conv_groups();
        let ch = groups[grp];
        let off: usize = groups[..grp].iter().sum();
        let snap = if t <= MAXV { Some(ss.snap.view((3 + MAXV) * off * 4, (3 + t) * ch * 4)?) } else { None };
        Ok((ss.conv.view(3 * off * 4, 3 * ch * 4)?, snap))
    }

    /// A loop controller at decode width, the silo's two launches
    fn control_dec(&self, f: &ffi::Fused, lp: &Loop, which: usize, x: &DevBuf, msg: &DevBuf, t: usize) -> Result<DevBuf> {
        let (c, rank) = (self.g.n_embd, self.g.rank);
        let u = self.f32(t * rank)?;
        let out = self.f32(t * c)?;
        // SAFETY: x, msg, out [t, c]; down [rank, 2c], gain / forget [c, rank] float32; u [t, rank].
        unsafe {
            self.op("ctrl down silo", || (f.ctrl_down)(self.raw(), x.fp(), msg.fp(), lp.down[which].buf.fp(), u.fp(), t as i64, c as i64, rank as i64, 1e-6))?;
            self.op("ctrl apply silo", || (f.ctrl_apply)(self.raw(), x.fp(), msg.fp(), u.fp(), lp.gain[which].buf.fp(), lp.forget[which].buf.fp(), out.fp(), t as i64,
                                                         c as i64, rank as i64))?;
        }
        Ok(out)
    }

    /// Loop controllers `which` of `lp` on their inputs and messages, in one launch for the down products and one for
    /// the rest
    fn control_many(&self, f: &ffi::Fused, lp: &Loop, which: &[usize], xs: &[&DevBuf], msgs: &[&DevBuf], t: usize) -> Result<Vec<DevBuf>> {
        let (c, rank) = (self.g.n_embd, self.g.rank);
        let n = which.len();
        let us: Vec<DevBuf> = (0..n).map(|_| self.f32(t * rank)).collect::<Result<_>>()?;
        let outs: Vec<DevBuf> = (0..n).map(|_| self.f32(t * c)).collect::<Result<_>>()?;
        let xp: Vec<*const f32> = xs.iter().map(|x| x.fp() as *const f32).collect();
        let mp: Vec<*const f32> = msgs.iter().map(|x| x.fp() as *const f32).collect();
        let dp: Vec<*const f32> = which.iter().map(|&j| lp.down[j].buf.fp() as *const f32).collect();
        let gp: Vec<*const f32> = which.iter().map(|&j| lp.gain[j].buf.fp() as *const f32).collect();
        let fp: Vec<*const f32> = which.iter().map(|&j| lp.forget[j].buf.fp() as *const f32).collect();
        let up: Vec<*mut f32> = us.iter().map(|u| u.fp()).collect();
        let ucp: Vec<*const f32> = us.iter().map(|u| u.fp() as *const f32).collect();
        let op: Vec<*mut f32> = outs.iter().map(|o| o.fp()).collect();
        // SAFETY: each controller's x, msg, out [t, c]; down [rank, 2c], gain / forget [c, rank] float32; u [t, rank].
        unsafe {
            self.op("ctrl down silo", || (f.ctrl_down_many)(self.raw(), n as c_int, xp.as_ptr(), mp.as_ptr(), dp.as_ptr(), up.as_ptr(), t as i64, c as i64, rank as i64,
                                                              1e-6))?;
            self.op("ctrl apply silo", || (f.ctrl_apply_many)(self.raw(), n as c_int, xp.as_ptr(), mp.as_ptr(), ucp.as_ptr(), gp.as_ptr(), fp.as_ptr(), op.as_ptr(),
                                                                t as i64, c as i64, rank as i64))?;
        }
        Ok(outs)
    }

    /// Rows normed (each input its weight) and quantized for the silo's products, in one launch
    fn rms_q_many(&self, s: &ffi::Silo, xs: &[&DevBuf], ws: &[&DevBuf], t: usize) -> Result<(Vec<DevBuf>, Vec<DevBuf>)> {
        let c = self.g.n_embd;
        let ys: Vec<DevBuf> = xs.iter().map(|_| self.f32(t * c)).collect::<Result<_>>()?;
        // SAFETY: arithmetic only.
        let qs: Vec<DevBuf> = xs.iter().map(|_| self.ab(unsafe { (s.xq_bytes)(t as i64, c as i64) })).collect::<Result<_>>()?;
        let xp: Vec<*const f32> = xs.iter().map(|x| x.fp() as *const f32).collect();
        let wp: Vec<*const f32> = ws.iter().map(|w| w.fp() as *const f32).collect();
        let yp: Vec<*mut f32> = ys.iter().map(|y| y.fp()).collect();
        let qp: Vec<*mut std::ffi::c_void> = qs.iter().map(|q| q.ptr()).collect();
        // SAFETY: each x [t, c] normed into its y and quantized into its q.
        self.op("rms xq", || unsafe { (s.rms_xq_many)(self.raw(), xs.len() as c_int, xp.as_ptr(), wp.as_ptr(), yp.as_ptr(), qp.as_ptr(), t as i64, c as i64, self.g.eps) })?;
        Ok((ys, qs))
    }

    /// The depth attention of `states` by `nq` queries, each normed by its weight (None: left unnormed) and quantized:
    /// [nq, t, C] and each query's quantized rows
    fn mix_norm(&self, f: &ffi::Fused, states: &[&DevBuf], query: &DevBuf, nq: usize, norms: Option<&[&DevBuf]>, t: usize) -> Result<(DevBuf, Vec<Option<DevBuf>>)> {
        let c = self.g.n_embd;
        let out = self.f32(nq * t * c)?;
        let xqs: Vec<Option<DevBuf>> = (0..nq).map(|_| -> Result<Option<DevBuf>> {
            match (norms, self.silo) {
                // SAFETY: arithmetic only.
                (Some(_), Some(s)) => Ok(Some(self.ab(unsafe { (s.xq_bytes)(t as i64, c as i64) })?)),
                _ => Ok(None),
            }
        }).collect::<Result<_>>()?;
        let sp: Vec<*const f32> = states.iter().map(|s| s.fp() as *const f32).collect();
        let nw: Vec<*const f32> = match norms {
            Some(n) => n.iter().map(|w| w.fp() as *const f32).collect(),
            None => vec![std::ptr::null(); nq],
        };
        let qp: Vec<*mut std::ffi::c_void> = xqs.iter().map(|q| q.as_ref().map_or(std::ptr::null_mut(), |q| q.ptr())).collect();
        // SAFETY: the states [t, c], the queries [nq, c], the norm weights [c], out [nq, t, c], each xq for [t, c].
        self.op("mix norm silo", || unsafe {
            (f.mix_norm)(self.raw(), sp.as_ptr(), sp.len() as i64, query.fp(), nq as i64, nw.as_ptr(), out.fp(), qp.as_ptr(), t as i64, c as i64, 1e-6, self.g.eps)
        })?;
        Ok((out, xqs))
    }

    /// `layer` for decode rows with the silo: the same steps in fused launches
    #[allow(clippy::too_many_arguments)]
    fn layer_dec(&self, sl: &ffi::Silo, ss: &SlotState, slot: usize, l: usize, cur: &DevBuf, dst: &DevBuf, blocks: &mut Vec<DevBuf>, msgs: Option<(&Loop, &DevBuf)>,
                 t: usize, p0: usize, tap: Tap) -> Result<()> {
        let (g, f) = (&self.g, &sl.fused);
        let ly = &self.layers[l];
        let c = g.n_embd;
        let tc = t * c * 4;
        let (hq, hk, hd) = (g.heads, g.heads_kv, g.head);
        let (qd, kd) = (hq * hd, hk * hd);
        let mark = self.arena.mark();
        let mut st: Vec<&DevBuf> = blocks.iter().collect();
        st.push(cur);
        // the attention's normed (and quantized) inputs: q, k, v
        let mut normed: Vec<DevBuf> = Vec::with_capacity(3);
        let mut nq: Vec<Option<DevBuf>> = Vec::with_capacity(3);
        let norms: Vec<&DevBuf> = ly.norm.iter().collect();
        match (&ly.attn_res, msgs) {
            (Some((q, n)), None) => {
                let (out, xs) = self.mix_norm(f, &st, q, *n, Some(&norms[..*n]), t)?;
                for j in 0..3 {
                    let k = if *n > 1 { j } else { 0 };
                    normed.push(out.view(k * tc, tc)?);
                    nq.push(xs[k].as_ref().map(|q| q.view(0, q.len)).transpose()?);
                }
            }
            (Some((q, n)), Some((lp, m))) => {
                // the three controllers in one launch each, their outputs normed and quantized in one more
                let (out, _) = self.mix_norm(f, &st, q, *n, None, t)?;
                let inps: Vec<DevBuf> = (0..3).map(|j| out.view(if *n > 1 { j * tc } else { 0 }, tc)).collect::<Result<_>>()?;
                let msgs: Vec<DevBuf> = (0..3).map(|j| m.view(j * tc, tc)).collect::<Result<_>>()?;
                let xs = self.control_many(f, lp, &[0, 1, 2], &inps.iter().collect::<Vec<_>>(), &msgs.iter().collect::<Vec<_>>(), t)?;
                let (ys, qs) = self.rms_q_many(sl, &xs.iter().collect::<Vec<_>>(), &[&ly.norm[0], &ly.norm[1], &ly.norm[2]], t)?;
                normed = ys;
                nq = qs.into_iter().map(Some).collect();
            }
            (None, _) => {
                let (y, q) = self.rms_q(cur, &ly.norm[0], t)?;
                for _ in 0..3 {
                    normed.push(y.view(0, tc)?);
                    nq.push(q.as_ref().map(|q| q.view(0, q.len)).transpose()?);
                }
            }
        }
        let [q, kr, vr, r, gate]: [DevBuf; 5] = self.mm_many(&[(&ly.q, &normed[0], nq[0].as_ref()), (&ly.k, &normed[1], nq[1].as_ref()),
                                                               (&ly.v, &normed[2], nq[2].as_ref()), (&ly.rel, &normed[0], nq[0].as_ref()),
                                                               (&ly.gate, &normed[0], nq[0].as_ref())], t)?
            .try_into().map_err(|_| e("five products"))?;
        // the sink and (full layers) the k / v taps: BF16 projections made in the post-projection launch when they are
        // BF16, else products of their own
        let bf = |m: &Mat| m.ty == GType::BF16 && m.cols == g.n_embd;
        let inline = bf(&ly.sink) && ly.k_dyn.as_ref().is_none_or(bf) && ly.v_dyn.as_ref().is_none_or(bf);
        let sink = if inline { self.f32(t * hq)? } else { self.mm(&ly.sink, &normed[0], t)? };
        let kdyn = if inline { None } else { ly.k_dyn.as_ref().map(|m| self.mm(m, &normed[1], t)).transpose()? };
        let vdyn = if inline { None } else { ly.v_dyn.as_ref().map(|m| self.mm(m, &normed[2], t)).transpose()? };
        // k and v through their convolutions into the caches, q and r clipped
        let (kst, ksn) = self.conv_bufs(ss, 0, t)?;
        let (vst, vsn) = self.conv_bufs(ss, 1, t)?;
        let kout = self.f32(t * kd)?;
        let vout = self.f32(t * kd)?;
        let alpha = if ly.swa { 0.0 } else { g.log_alpha };
        let p = ffi::Qkv {
            t: t as i64, p0: p0 as i64, cap: ss.cap as i64, hq: hq as i64, hkv: hk as i64, d: hd as i64, r_len: g.rel_len as i64, kraw: kr.fp(), vraw: vr.fp(),
            kdyn: kdyn.as_ref().map_or(std::ptr::null(), |d| d.fp()), vdyn: vdyn.as_ref().map_or(std::ptr::null(), |d| d.fp()), kstate: kst.fp(), vstate: vst.fp(),
            ksnap: ksn.as_ref().map_or(std::ptr::null_mut(), |s| s.fp()), vsnap: vsn.as_ref().map_or(std::ptr::null_mut(), |s| s.fp()), kw: ly.convs[0].fp(),
            vw: ly.convs[1].fp(), inv: 1.0 / ((g.conv + 1) as f32).sqrt(), inv_dyn: 1.0 / ((2 * g.conv + 1) as f32).sqrt(), kout: kout.fp(), vout: vout.fp(),
            kc: if ss.tq { std::ptr::null_mut() } else { ss.kc.ptr() }, vc: if ss.tq { std::ptr::null_mut() } else { ss.vc.ptr() }, q: q.fp(), r: r.fp(), qscale: ly.q_clip.fp(), rscale: ly.rel_clip.fp(), thr: g.qk_clip, rthr: g.rel_clip, alpha,
            floor: g.log_floor, eps: g.eps, c: c as i64, n0: normed[0].fp(), n1: normed[1].fp(), n2: normed[2].fp(),
            sinkw: if inline { ly.sink.buf.ptr().cast() } else { std::ptr::null() }, sink: sink.fp(),
            kdw: if inline { ly.k_dyn.as_ref().map_or(std::ptr::null(), |m| m.buf.ptr().cast()) } else { std::ptr::null() },
            vdw: if inline { ly.v_dyn.as_ref().map_or(std::ptr::null(), |m| m.buf.ptr().cast()) } else { std::ptr::null() },
        };
        // SAFETY: every buffer as Ink2sQkv describes it.
        self.op("post qkv silo", || unsafe { (f.post_qkv)(self.raw(), &p) })?;
        let tq = self.tq_slot(ss);
        if let Some((bits, s, tabs)) = tq {
            // TurboQuant rows from the cached rows post_qkv made (it wrote no halves)
            // SAFETY: kout / vout [t, hk, 128]; the caches as the slot's rows.
            self.op("tq store", || unsafe {
                (s.tq.store)(self.raw(), bits.keys as c_int, bits.values as c_int, kout.fp(), vout.fp(), t as i64, hk as i64, ss.cap as i64, p0 as i64, tabs[0].fp(),
                             tabs[1].fp(), ss.kc.ptr(), ss.vc.ptr())
            })?;
        }
        tap(&format!("Qcur-{slot}"), &q)?;
        tap(&format!("Kcur-{slot}"), &kout)?;
        tap(&format!("Vcur-{slot}"), &vout)?;
        tap(&format!("Rcur-{slot}"), &r)?;
        // the attention split by key positions, merged with the sink, gated and quantized for the output product
        let win = g.win(slot) as i64;
        let extent = if ly.swa { g.window } else { g.rel_extent } as i64;
        // SAFETY: arithmetic only.
        let ns = unsafe { (f.attn_splits)(t as i64, p0 as i64, win) } as usize;
        let part = self.f32(t * hq * ns * (hd + 2))?;
        let att = self.f32(t * qd)?;
        // SAFETY: arithmetic only.
        let aq = self.ab(unsafe { (sl.xq_bytes)(t as i64, qd as i64) })?;
        // SAFETY: the rows and caches as silo.h names them.
        unsafe {
            match tq {
                Some((bits, s, tabs)) => {
                    // the queries rotated by the keys' rotation, the splits' sums merged and rotated back from the values'
                    let (kb, vb, kt, vt) = (bits.keys as c_int, bits.values as c_int, tabs[0].fp(), tabs[1].fp());
                    self.op("tq rotate", || (s.tq.rotate)(self.raw(), q.fp(), (t * hq) as i64, kt, 0))?;
                    self.op("attention tq", || (s.tq.attn_part)(self.raw(), kb, vb, q.fp(), ss.kc.ptr(), ss.vc.ptr(), r.fp(), ly.rel_bias.fp(), extent,
                                                                g.rel_len as i64, part.fp(), t as i64, hq as i64, hk as i64, ss.cap as i64, p0 as i64, win,
                                                                1.0 / (hd as f32).sqrt(), kt, vt))?;
                    self.op("merge tq", || (s.tq.merge_gate_xq)(self.raw(), part.fp(), sink.fp(), gate.fp(), att.fp(), aq.ptr(), t as i64, hq as i64,
                                                                ns as i64, vt))?;
                }
                None => {
                    self.op("attention silo", || (f.attn_part)(self.raw(), q.fp(), ss.kc.ptr(), ss.vc.ptr(), r.fp(), ly.rel_bias.fp(), extent,
                                                               g.rel_len as i64, part.fp(), t as i64, hq as i64, hk as i64, ss.cap as i64, p0 as i64, win,
                                                               1.0 / (hd as f32).sqrt()))?;
                    self.op("merge silo", || (f.merge_gate_xq)(self.raw(), part.fp(), sink.fp(), gate.fp(), att.fp(), aq.ptr(), t as i64, hq as i64,
                                                               ns as i64))?;
                }
            }
        }
        let o = self.mmq(&ly.o, &att, Some(&aq), t)?;
        // its convolution and the residual (a block's first layer: the stream starts again, the old one joins the blocks)
        let (ast, asn) = self.conv_bufs(ss, 2, t)?;
        let o2 = self.f32(t * c)?;
        let start = l.is_multiple_of(g.block);
        let inv = 1.0 / ((g.conv + 1) as f32).sqrt();
        // SAFETY: o, o2, dst, cur [t, c]; the state, its weights, the snapshot.
        self.op("conv res silo", || unsafe {
            (f.conv_res)(self.raw(), o.fp(), ast.fp(), ly.convs[2].fp(), asn.as_ref().map_or(std::ptr::null_mut(), |s| s.fp()),
                         if start { std::ptr::null() } else { cur.fp() }, dst.fp(), o2.fp(), t as i64, c as i64, inv)
        })?;
        if start {
            blocks.push(cur.view(0, tc)?);
        }
        tap(&format!("attn_out-{slot}"), &o2)?;
        tap(&format!("ffn_inp-{slot}"), dst)?;
        self.arena.rewind(mark);
        // the FFN's normed input
        let mut st: Vec<&DevBuf> = blocks.iter().collect();
        st.push(dst);
        let (h, hq_) = match msgs {
            None => {
                let (out, mut xs) = self.mix_norm(f, &st, &ly.ffn_res, 1, Some(&[&ly.ffn_norm]), t)?;
                (out, xs.pop().flatten())
            }
            Some((lp, msg)) => {
                let (m, _) = self.mix_norm(f, &st, &ly.ffn_res, 1, None, t)?;
                let x = self.control_dec(f, lp, 3, &m, &msg.view(3 * tc, tc)?, t)?;
                self.rms_q(&x, &ly.ffn_norm, t)?
            }
        };
        let fo = self.moe(ly, &h, hq_.as_ref(), t)?;
        let (fst, fsn) = self.conv_bufs(ss, 3, t)?;
        let f2 = self.f32(t * c)?;
        // SAFETY: fo, f2, dst [t, c] (dst += the convolved FFN output); the state, its weights, the snapshot.
        self.op("conv res silo", || unsafe {
            (f.conv_res)(self.raw(), fo.fp(), fst.fp(), ly.convs[3].fp(), fsn.as_ref().map_or(std::ptr::null_mut(), |s| s.fp()), dst.fp(), dst.fp(), f2.fp(),
                         t as i64, c as i64, inv)
        })?;
        tap(&format!("ffn_out-{slot}"), &f2)?;
        tap(&format!("l_out-{slot}"), dst)?;
        self.arena.rewind(mark);
        Ok(())
    }

    fn pass(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        match self.pass_out(s, tokens, n_out, None, tap)? {
            Out::Logits(l) => Ok(l),
            Out::Ids(_) => Err(e("a pass's logits")),
        }
    }

    /// A pass's last `n_out` rows: their logits, or (`pick`: a decoder whose logits nothing reads) each one's token
    /// picked on the GPU - the argmax (greedy), or a draw (`Some(sampling)`)
    fn pass_out(&self, s: &mut Session, tokens: &[u32], n_out: usize, pick: Option<Option<nextsycl_llm::DeviceSampling>>, tap: Tap) -> Result<Out> {
        let g = &self.g;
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
        self.arena.reset();
        let p0 = s.pos;
        let c = g.n_embd;
        let tc = t * c * 4;
        let emb = self.embed(tokens)?;
        tap("inp_embd", &emb)?;
        let x0 = self.rms(&emb, &self.tok_norm, t)?;
        // the pass's persistent rows: the stream's two buffers, the prelude's output, the blocks the loop pushes, the
        // previous pass's bank and output, the messages
        let a = self.f32(t * c)?;
        let b = self.f32(t * c)?;
        let pre = self.f32(t * c)?;
        let s12 = self.f32(t * c)?;
        let s12_prev = self.f32(t * c)?;
        let s18 = self.f32(t * c)?;
        let pout = self.f32(t * c)?;
        let msgs = self.f32(4 * t * c)?;
        let (cs, ce) = g.core;
        let mut blocks: Vec<DevBuf> = Vec::new();
        // where the stream is now; the next layer writes the other buffer
        let mut cur: DevBuf = x0.view(0, tc)?;
        let other = |cur: &DevBuf| -> Result<DevBuf> { if cur.ptr() == a.ptr() { b.view(0, tc) } else { a.view(0, tc) } };
        let mut prelude_blocks = 0;
        let feats = self.feats.as_ref().filter(|_| s.ds.is_some());
        let taps: &[usize] = self.ds.as_ref().map_or(&[], |d| &d.taps);
        for (app, (slot, l, p)) in g.order().into_iter().enumerate() {
            if l == cs {
                if p == 0 {
                    pre.copy_within(0, &cur, 0, tc)?;
                    prelude_blocks = blocks.len();
                } else {
                    // the bank: the previous pass's blocks after its first (its block at the loop's start is the prelude)
                    if blocks.len() != prelude_blocks + 2 {
                        return Err(e(format!("the loop's bank: {} blocks", blocks.len())));
                    }
                    s12_prev.copy_within(0, &s12, 0, tc)?;
                    pout.copy_within(0, &cur, 0, tc)?;
                    blocks.truncate(prelude_blocks);
                }
                cur = pre.view(0, tc)?;
            }
            if l > cs && l % g.block == 0 {
                // a block's first layer: the stream into a buffer of its own (it joins the blocks)
                let keep = if l < ce { &s12 } else { &s18 };
                keep.copy_within(0, &cur, 0, tc)?;
                cur = keep.view(0, tc)?;
            }
            let lp = if p > 0 {
                let lp = &self.loops[l - cs];
                let mk = self.arena.mark();
                let m = match self.fused(t) {
                    Some(sl) => self.mix_norm(&sl.fused, &[&s12_prev, &pout], &lp.msg_q, 4, None, t)?.0,
                    None => self.mix(&[&s12_prev, &pout], &lp.msg_q, 4, t)?,
                };
                msgs.copy_within(0, &m, 0, 4 * tc)?;
                self.arena.rewind(mk);
                Some((lp, &msgs))
            } else {
                None
            };
            if let (Some(fb), Some(k)) = (feats, taps.iter().position(|&a| a == app)) {
                // the drafter's feature k: the stream going into this application
                let sl = self.silo.ok_or_else(|| e("drafts need the silo"))?;
                // SAFETY: cur [t, c] -> feature k of fb [t, 4, c].
                self.op("draft feature", || unsafe { (sl.draft.feat_put)(self.raw(), cur.fp(), fb.fp(), t as i64, c as i64, dspark::FEATS as i64, k as i64) })?;
            }
            let dst = other(&cur)?;
            match self.fused(t) {
                Some(sl) => self.layer_dec(sl, &s.slots[slot], slot, l, &cur, &dst, &mut blocks, lp, t, p0, &mut *tap)?,
                None => self.layer(&s.slots[slot], slot, l, &cur, &dst, &mut blocks, lp, t, p0, &mut *tap)?,
            }
            cur = dst;
        }
        s.pos += t;
        s.last_rows = t;
        let n = n_out.clamp(1, t);
        let mut st: Vec<&DevBuf> = blocks.iter().collect();
        st.push(&cur);
        let fin = self.mix(&st, &self.output_res, 1, t)?;
        let normed = match feats {
            Some(fb) => {
                // every row's normed head input: the drafter's last feature, then its context and f_rnn
                let all = self.rms(&fin, &self.output_norm, t)?;
                let sl = self.silo.ok_or_else(|| e("drafts need the silo"))?;
                // SAFETY: all [t, c] -> feature 3 of fb.
                self.op("draft feature", || unsafe {
                    (sl.draft.feat_put)(self.raw(), all.fp(), fb.fp(), t as i64, c as i64, dspark::FEATS as i64, (dspark::FEATS - 1) as i64)
                })?;
                self.ds_inject(s, t, p0)?;
                all.view((t - n) * c * 4, n * c * 4)?
            }
            None => {
                let last = fin.view((t - n) * c * 4, n * c * 4)?;
                self.rms(&last, &self.output_norm, n)?
            }
        };
        tap("result_norm", &normed)?;
        let vp = self.output.rows;
        let v = g.vocab;
        let raw = self.f32(n * vp)?;
        for r0 in (0..n).step_by(MAXV) {
            let rn = (n - r0).min(MAXV);
            let x = normed.view(r0 * c * 4, rn * c * 4)?;
            let xq = self.xq(&x, c, rn)?;
            let y = self.mmq(&self.output, &x, xq.as_ref(), rn)?;
            raw.copy_within(r0 * vp * 4, &y, 0, rn * vp * 4)?;
        }
        let logits = self.f32(n * v)?;
        // SAFETY: n rows of vp -> n rows of v, soft-capped
        self.op("softcap", || unsafe { (self.k.softcap)(self.raw(), raw.fp(), logits.fp(), n as i64, v as i64, vp as i64, g.softcap) })?;
        tap("result_output", &logits)?;
        if let Some(how) = pick {
            let best = self.ab(n * 4)?;
            match how {
                // SAFETY: logits [n, vocab] -> n int32.
                None => self.op("argmax", || unsafe { (self.k.argmax)(self.raw(), logits.fp(), best.ptr().cast(), n as i64, v as i64) })?,
                Some(ds) => {
                    let pos0 = (s.pos - n) as i64;
                    // SAFETY: each row's draw (row i at its position) into n int32.
                    self.op("sample", || unsafe {
                        (self.k.sample)(self.raw(), logits.fp(), best.ptr().cast(), n as i64, v as i64, ds.temperature, ds.top_p, ds.seed, pos0)
                    })?;
                }
            }
            let mut bb = vec![0u8; n * 4];
            best.read(0, &mut bb)?;
            self.stamps_in()?;
            return Ok(Out::Ids(bb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()));
        }
        let all = logits.to_f32()?;
        self.stamps_in()?;
        Ok(Out::Logits(all.chunks(v).map(|c| c.to_vec()).collect()))
    }

    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let g = &self.g;
        // checked against what is free first: past the card the xe driver spills into host memory and can take the
        // machine down
        let need = session_bytes(g, max_ctx, self.chunk, self.kvq) + self.ds.as_ref().map_or(0, |_| dspark::DSpark::session_bytes(g, max_ctx, self.chunk, MAXV));
        let (total, free) = self.gpu.memory()?;
        let free = free.unwrap_or(total);
        if need as u64 + (1536 << 20) > free {
            return Err(Error::no_room(format!("a session of {max_ctx} tokens needs {:.2} GiB on {}; {:.2} GiB are free (1.5 GiB kept spare)", gib(need as u64),
                                              self.gpu.name, gib(free))));
        }
        let conv: usize = g.conv_groups().iter().sum();
        let mut slots = Vec::with_capacity(g.slots());
        for sl in 0..g.slots() {
            let cap = g.cap(sl, max_ctx, self.chunk);
            let (krow, vrow) = slot_rows(g, sl, self.kvq);
            let st = DevBuf::new(&self.gpu, 3 * conv * 4)?;
            st.fill(0)?;
            slots.push(SlotState { kc: DevBuf::new(&self.gpu, g.heads_kv * cap * krow)?, vc: DevBuf::new(&self.gpu, g.heads_kv * cap * vrow)?, cap, krow, vrow,
                                   tq: slot_tq(g, sl, self.kvq), conv: st, snap: DevBuf::new(&self.gpu, (3 + MAXV) * conv * 4)? });
        }
        let ds = self.ds_state(max_ctx)?;
        self.gpu.sync()?;
        Ok(Session { pos: 0, max_ctx, slots, last_rows: 0, ds })
    }

    pub fn reset_session(&self, s: &mut Session) -> Result<()> {
        for sl in &s.slots {
            sl.conv.fill(0)?;
        }
        s.pos = 0;
        s.last_rows = 0;
        if let Some(ds) = s.ds.as_mut() {
            self.ds_forget(ds);
        }
        Ok(())
    }

    /// Positions [from, to) of one ring (`heads` of cap slots) into another (dcap slots), in runs that wrap neither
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

    /// The first position a ring with window `w` still reads at `pos`
    fn kept(w: usize, pos: usize) -> usize {
        if w > 0 { pos.saturating_sub(w - 1) } else { 0 }
    }

    pub fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        for (sl, (d, sc)) in dst.slots.iter().zip(&src.slots).enumerate() {
            let from = Self::kept(self.g.win(sl), src.pos);
            self.copy_ring(&d.kc, d.cap, &sc.kc, sc.cap, self.g.heads_kv, sc.krow, from, src.pos)?;
            self.copy_ring(&d.vc, d.cap, &sc.vc, sc.cap, self.g.heads_kv, sc.vrow, from, src.pos)?;
            d.conv.copy_within(0, &sc.conv, 0, d.conv.len)?;
        }
        if let (Some(dd), Some(sd)) = (dst.ds.as_mut(), src.ds.as_ref()) {
            {
                let _w = self.work.lock().unwrap();
                self.ds_settle(src)?;
            }
            self.ds_copy(dd, sd, src.pos, src.last_rows)?;
        }
        dst.pos = src.pos;
        dst.last_rows = 0;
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

    /// Back to the first `keep` rows of the last pass: the rings' later slots are written again; the convolutions'
    /// states from the pass's inputs (a decode pass keeps them)
    pub fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        if keep > s.last_rows {
            return Err(e(format!("a rollback to {keep} rows of a pass of {}", s.last_rows)));
        }
        if keep < s.last_rows {
            if s.last_rows > MAXV {
                return Err(e(format!("a rollback inside a prompt pass of {} rows", s.last_rows)));
            }
            self.conv_keep(s, keep)?;
        }
        s.pos -= s.last_rows - keep;
        s.last_rows = keep;
        Ok(())
    }

    /// Every slot's convolution states as after the first `keep` rows of the last decode pass
    fn conv_keep(&self, s: &Session, keep: usize) -> Result<()> {
        let groups = self.g.conv_groups();
        for sl in &s.slots {
            let mut off = 0;
            for &ch in &groups {
                let snap = sl.snap.view((3 + MAXV) * off * 4, (3 + MAXV) * ch * 4)?;
                let st = sl.conv.view(3 * off * 4, 3 * ch * 4)?;
                // SAFETY: snap [3 + rows, ch], the state [3, ch].
                self.op("conv keep", || unsafe { (self.k.conv_keep)(self.raw(), snap.fp(), st.fp(), keep as i64, ch as i64) })?;
                off += ch;
            }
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

    /// The next committed token(s). With drafts - the drafter's, or a copy chain from the conversation (NS_INK2_ECHO) when
    /// the planner expects it to keep more tokens a millisecond - [token, drafts] in one pass, each row's token drawn as
    /// plain sampling would draw it, the drafts kept while they match
    pub fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let _w = self.work.lock().unwrap();
        let drafting = d.draft && self.drafts > 0 && s.ds.is_some();
        // copy drafts: the chain planned at the last step's end (the drafter then made no pass), else now
        if !d.planned && d.next.is_some() && d.logits.is_none() {
            d.copy = self.plan_copy(s, d);
        }
        d.planned = false;
        let copy = d.copy.take().filter(|c| !c.is_empty() && s.pos + 1 + c.len() <= s.max_ctx);
        let step0 = Instant::now();
        let (p0, chain, fed) = (s.pos, std::mem::take(&mut d.chain), d.logits.is_none());
        let mut rows_n = 1;
        // the last pass's row whose features the drafts continue from
        let mut last_row = s.last_rows.saturating_sub(1);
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
                // the tokens from the GPU when nothing reads the logits (greedy: the argmaxes; sampled: the draws)
                let pick = if smp.greedy() { Some(None) } else { smp.device().map(Some) };
                let picks: Vec<u32> = match self.pass_out(s, &rows, rows.len(), pick, tap)? {
                    Out::Logits(l) => l.iter().map(|r| smp.sample(r)).collect(),
                    Out::Ids(v) => v,
                };
                let mut out = Vec::with_capacity(rows.len());
                for (i, &y) in picks.iter().enumerate() {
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
                // the rejected rows undone (their caches written again later, the convolutions' states as after the kept)
                if out.len() < rows.len() {
                    self.rollback(s, out.len())?;
                }
                last_row = out.len() - 1;
                out
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        let tail = *out.last().unwrap_or(&0);
        d.next = Some(tail);
        // the planner's measurements (the step's pass) and the echo's record: this step's chain against what it committed;
        // then the next step's plan, before the drafter drafts for it (a copy chain goes instead of its drafts)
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
                    let kind = if copy.is_some() { "copy" } else if rows_n > 1 { "draft" } else { "plain" };
                    let _ = writeln!(f.lock().unwrap(), "{p0} {kind} rows={rows_n} kept={} ms={ms:.2} trust={:.2}", out.len(), d.plan.trust());
                }
            }
            d.copy = self.plan_copy(s, d);
            d.planned = true;
        }
        // (a planned copy chain is checked against the drafter's drafts: where the drafter, sure of its drafts, parts from the
        // chain within them, the drafter's step goes instead - a long sure-looking match that breaks off costs a wide pass, and
        // at a long context every row of it reads the whole context)
        if drafting && (d.copy.is_none() || self.echo_xcheck) {
            // a drafter pass costs the same whether its gate lets a draft through or not: after NS_INK2_DRAFT_BACKOFF
            // passes in a row that drafted nothing, the next 1, 3, 7, 15 steps go without one
            if d.idle > 0 {
                d.idle -= 1;
                self.ds_time.lock().unwrap().2 += 1;
            } else {
                let t0 = Instant::now();
                d.drafts = self.ds_draft(s, tail, last_row, self.drafts)?;
                let mut tm = self.ds_time.lock().unwrap();
                tm.0 += t0.elapsed().as_secs_f64();
                tm.1 += 1;
                let b = dspark::draft_backoff();
                d.empty = if d.drafts.is_empty() { (d.empty + 1).min(b + 3) } else { 0 };
                d.idle = dspark::backoff_steps(d.empty, b);
                if d.echo.is_some() {
                    d.plan.note_draft(t0.elapsed().as_secs_f64() * 1e3);
                }
                if let Some(c) = d.copy.as_ref() {
                    let n = d.drafts.len().min(c.len());
                    if d.drafts[..n] == c[..n] {
                        d.drafts.clear();
                    } else {
                        d.copy = None;
                        self.echo_count.lock().unwrap().3 += 1;
                    }
                }
            }
        }
        Ok(out)
    }

    /// The copy chain for the next step of `d` (None: the drafter's drafts or plain decode), the echo's chain kept for the
    /// record. Only a chain whose first guess may pass the planner's gate is asked to its full length (the record reads
    /// as many guesses as a step commits)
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
        let drafting = d.draft && self.drafts > 0 && s.ds.is_some();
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
        // (a chain stops before an id past the vocabulary: every guess goes into the embedding's rows and the drafter's
        // tables, so each is checked here)
        if let Some(cut) = ch.iter().position(|v| v.tok as usize >= self.g.vocab) {
            ch.truncate(cut);
        }
        // NS_INK2_ECHO_FIX=N: every chain of at least N - 1 guesses verified at N rows (a timing aid)
        let k = match self.echo_fix {
            Some(fix) => if ch.len() + 1 >= fix { fix - 1 } else { 0 },
            None => d.plan.cut(&ch, depth, drafting),
        };
        let pick = (k > 0).then(|| ch[..k].iter().map(|v| v.tok).collect());
        d.copy_exp = d.plan.expect(&ch, k);
        d.chain = ch;
        pick
    }

    /// Copy drafts' figures: steps, guesses verified, kept, chains the drafter turned down (NS_INK2_ECHO)
    pub fn copy_counts(&self) -> (u64, u64, u64, u64) {
        *self.echo_count.lock().unwrap()
    }

    pub fn save(&self, s: &Session) -> Result<Checkpoint> {
        let g = &self.g;
        let mut bufs = Vec::new();
        for (sl, st) in s.slots.iter().enumerate() {
            let from = Self::kept(g.win(sl), s.pos);
            let n = s.pos - from;
            for (c, row) in [(&st.kc, st.krow), (&st.vc, st.vrow)] {
                let mut b = vec![0u8; g.heads_kv * n * row];
                for h in 0..g.heads_kv {
                    let mut p = from;
                    while p < s.pos {
                        let si = p % st.cap;
                        let run = (s.pos - p).min(st.cap - si);
                        let at = (h * n + p - from) * row;
                        c.read((h * st.cap + si) * row, &mut b[at..at + run * row])?;
                        p += run;
                    }
                }
                bufs.push(b);
            }
            let mut cb = vec![0u8; st.conv.len];
            st.conv.read(0, &mut cb)?;
            bufs.push(cb);
        }
        if let Some(ds) = &s.ds {
            {
                let _w = self.work.lock().unwrap();
                self.ds_settle(s)?;
            }
            bufs.extend(self.ds_save(ds, s.pos, s.last_rows)?);
        }
        let bytes = bufs.iter().map(|b| b.len()).sum();
        Ok(Checkpoint { pos: s.pos, bufs, bytes })
    }

    pub fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let g = &self.g;
        if ck.pos > s.max_ctx {
            return Err(e(format!("a checkpoint of {} tokens into a session of {}", ck.pos, s.max_ctx)));
        }
        let ds_bufs = self.ds.as_ref().map_or(0, |d| d.save_bufs());
        if ck.bufs.len() != 3 * s.slots.len() + if s.ds.is_some() { ds_bufs } else { 0 } {
            return Err(e("a checkpoint of another shape"));
        }
        let mut it = ck.bufs.iter();
        for (sl, st) in s.slots.iter().enumerate() {
            let from = Self::kept(g.win(sl), ck.pos);
            let n = ck.pos - from;
            for (c, row) in [(&st.kc, st.krow), (&st.vc, st.vrow)] {
                let b = it.next().ok_or_else(|| e("a short checkpoint"))?;
                if b.len() != g.heads_kv * n * row {
                    return Err(e("a checkpoint of another shape"));
                }
                for h in 0..g.heads_kv {
                    let mut p = from;
                    while p < ck.pos {
                        let si = p % st.cap;
                        let run = (ck.pos - p).min(st.cap - si);
                        let at = (h * n + p - from) * row;
                        c.write((h * st.cap + si) * row, &b[at..at + run * row])?;
                        p += run;
                    }
                }
            }
            let cb = it.next().ok_or_else(|| e("a short checkpoint"))?;
            if cb.len() != st.conv.len {
                return Err(e("a checkpoint of another shape"));
            }
            st.conv.write(0, cb)?;
        }
        if let Some(ds) = s.ds.as_mut() {
            let rest: Vec<&Vec<u8>> = it.collect();
            self.ds_restore(ds, ck.pos, &rest)?;
        }
        s.pos = ck.pos;
        s.last_rows = 0;
        Ok(())
    }

    pub fn gpu_info(&self) -> Vec<GpuInfo> {
        let (total, free) = self.gpu.memory().unwrap_or((0, None));
        vec![GpuInfo { index: self.gpu.index, name: self.gpu.name.clone(), pci: self.gpu.pci.clone(), total, free, layers: (0, self.g.layers as u64), expert_slots: 0,
                       host_slots: 0 }]
    }
}

/// A tensor read onto the GPU in its stored type: [rows (outputs), cols (inputs)] (a vector one row; an expert stack
/// [experts x rows, cols]); a Q8_0 or NVFP4 matrix repacked by the silo when there is one
pub fn mat(f: &Gguf, gpu: &Arc<Gpu>, silo: Option<&ffi::Silo>, name: &str, loaded: &std::cell::Cell<u64>) -> Result<Mat> {
    let t = f.tensor(name).ok_or_else(|| e(format!("no {name}")))?;
    let (rows, cols) = match t.shape.len() {
        1 => (1, t.shape[0] as usize),
        _ => (t.shape[..t.shape.len() - 1].iter().product::<u64>() as usize, t.shape[t.shape.len() - 1] as usize),
    };
    let ok = matches!(t.ty, GType::F32 | GType::BF16 | GType::Q8_0 | GType::NVFP4);
    if !ok {
        return Err(e(format!("{name}: {} - this engine reads F32, BF16, Q8_0 and NVFP4", t.ty.name())));
    }
    if t.shape.len() == 1 && t.ty != GType::F32 {
        return Err(e(format!("{name}: a {} vector (float32 expected)", t.ty.name())));
    }
    let raw = f.read(t).map_err(|x| e(x.0))?;
    loaded.set(loaded.get() + raw.len() as u64);
    let buf = DevBuf::new(gpu, raw.len())?;
    buf.write(0, &raw)?;
    let code = t.ty.code() as c_int;
    // SAFETY: arithmetic only.
    if let Some(s) = silo.filter(|s| t.shape.len() > 1 && unsafe { (s.supported)(code, cols as i64) } != 0) {
        // SAFETY: arithmetic only; then the blocks repacked into their own buffer (the raw one freed after the sync).
        let packed = DevBuf::new(gpu, unsafe { (s.packed_bytes)(code, rows as i64, cols as i64) })?;
        ffi::check(unsafe { (s.pack)(gpu.raw(), code, buf.ptr(), rows as i64, cols as i64, packed.ptr()) }, name)?;
        gpu.sync()?;
        return Ok(Mat { buf: packed, ty: t.ty, rows, cols, packed: true });
    }
    Ok(Mat { buf, ty: t.ty, rows, cols, packed: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_drafts_are_on_by_default_but_for_a_bf16_head() {
        // the UD-Q4_K_XL file's head is Q8_0, the UD-Q8_K_XL file's BF16 (docs/ports/inkling2.md "Copy drafts")
        assert!(echo_default(GType::Q8_0));
        assert!(!echo_default(GType::BF16));
    }
}
