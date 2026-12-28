//! GLM-5.3-Flash on one or more GPUs: every step of `docs/glm5next.md` in order, float32 activations, the kernels
//! of `kernels/ns`. The layers are split over the GPUs (a `Part` each: its layers' weights in their stored form,
//! its own expert cache in VRAM and its own share of the pinned host mirror - pinned memory belongs to one GPU's
//! context); the token stream [T, 4, hidden] crosses to the next GPU through host memory where the layers do. Up
//! to 8 rows multiply from the stored blocks (decode), more are expanded in chunks. MLA attends to every earlier
//! token (the indexer selects all of them up to ~2,048 tokens of context, docs/glm5next.md).
//!
//! MTP (the ds4 file's block 45, on the last GPU): the draft block reads each position's final hidden state (the
//! mean of the 4 streams) with the token that follows it and predicts the one after. It runs over the prompt too
//! (batched, behind each chunk), so its own latent cache covers the whole conversation. `step` drafts one token
//! and verifies it with the next in one 2-row pass; a rejected draft rolls the KDA states back to their snapshot
//! after the first row (no replay).

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_core::{Arena, DevBuf, Error, Gpu, HostBuf, Result};

use crate::ops::Ops;
use nextsycl_gguf::{GType, Gguf};
use crate::model::{AForm, Model, Role};

use nextsycl_llm::{GpuInfo, Sampler, Tap};

/// float32 values expanded per matrix chunk (128 MiB)
const SCRATCH: usize = 32 << 20;

/// Time the host spent waiting for the routers' logits (the GPU finishing the layer up to them), all layers
pub static ROUTER_WAIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Time the host spent choosing each row's experts (all layers)
pub static ROUTE_HOST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Prompt chunks of this many tokens or more multiply in fp16 on the XMX units (NS_PROMPT_F16_MIN, default 1024;
/// 0 = never): the experts, and the dense matrices whose type the fp16 expander takes.
fn f16_min() -> usize {
    static F16_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *F16_MIN.get_or_init(|| std::env::var("NS_PROMPT_F16_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1024))
}

/// The widest dense matrix input the fp16 path takes (MLA's output projection: 64 heads of 256)
const X16_COLS: usize = 16384;

/// Experts swapped in ahead of their layer, at most, a layer (NS_PREFETCH, default 8; 0 = none)
fn prefetch_limit() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_PREFETCH").ok().and_then(|v| v.parse().ok()).unwrap_or(8))
}

/// The prompt path's experts with at most this many tokens take the fused gate | up kernel (NS_FUSED_MAX, default 64,
/// 0 = never): in a 12K prompt 172 us a call against ~200 for expand + GEMM; above it oneMKL's larger tiles win
fn fused_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_FUSED_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(64))
}

/// The same for the down projection (NS_FUSED_DOWN_MAX, default 128; Q2_K weights only): at 12K the down took 2.8 s
/// of GPU time against 3.3 expanded (2.9 at 64, 3.25 at 256)
fn fused_down_max() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_FUSED_DOWN_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(128))
}

/// Whether a prompt of several chunks on two GPUs runs as a pipeline (NS_PIPELINE=0: in turn)
fn pipeline() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_PIPELINE").map_or(true, |v| v != "0"))
}

/// The MLA latent cache's form (NS_KV): q8 (default: an fp16 scale a block of 32, int8 values - 544 bytes a token and
/// layer) or f16 (1,024). q8 against f16: llama.cpp parity cosine 0.9952 vs 0.9964, the needle 9 of 9 to 249K, benchy
/// the same or a little faster (its VRAM holds ~100 more experts) - docs/256k-context.md
pub fn kv_q8() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_KV").map_or(true, |v| v != "f16"))
}

/// The latent caches as TurboQuant rows when NS_KV_QUANT is unset or `default` (a value nextsycl_kvquant::parse takes;
/// None: the exact caches, NS_KV's q8 or f16). A card may set its own (`env: NS_KV_QUANT`). None (production's q8 latents) by
/// the user's decision (2026-12-21, after phase 2b): tq8 is as close to fp16 as q8 is but saves only 4% (7,728 against
/// 8,064 bytes a token, no new context) and costs pp 1-2%, so it stays an option (NS_KV_QUANT=tq8) (docs/kv-quant.md
/// "Phase 2b: GLM", docs/ports/glm53-reap50.md "KV quantization"). The indexer's pooled keys stay exact float32.
const DEFAULT_KV_QUANT: Option<&str> = None;

/// A layer's latent cache form: fp16, q8 (NS_KV; the exact caches) or TurboQuant rows of `bits` (NS_KV_QUANT)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lat {
    F16,
    Q8,
    Tq(u8),
}

/// The KV caches' quantization: NS_KV_QUANT (the latent at tq<N>; `i<L>` the indexer's pooled keys through a row's round
/// trip at L bits - still float32: a quality probe, no memory saved) and NS_GLM_KV_LAYERS (per-layer widths over it:
/// `LAYER=off|tq<N>,...` - `off` keeps that layer's exact rows)
pub struct KvPlan {
    pub quant: Option<nextsycl_kvquant::KvQuant>,
    layers: Vec<(u64, Option<u8>)>,
}

fn parse_plan() -> std::result::Result<KvPlan, String> {
    let quant = nextsycl_kvquant::from_env(DEFAULT_KV_QUANT)?;
    if let Some(q) = quant.filter(|q| q.keys != q.values) {
        return Err(format!("NS_KV_QUANT={q}: GLM's latent is its key and its value at once - one width (tq<N>, optionally with i<L>)"));
    }
    let mut layers = Vec::new();
    if let Ok(v) = std::env::var("NS_GLM_KV_LAYERS") {
        for it in v.split(',').map(str::trim).filter(|x| !x.is_empty()) {
            let bad = || format!("NS_GLM_KV_LAYERS={v:?}: LAYER=off|tq<N>, comma-separated");
            let (l, m) = it.split_once('=').ok_or_else(bad)?;
            let l: u64 = l.trim().parse().map_err(|_| bad())?;
            let q = nextsycl_kvquant::parse(m)?;
            if q.is_some_and(|q| q.keys != q.values || q.index.is_some()) {
                return Err(bad());
            }
            layers.push((l, q.map(|q| q.keys)));
        }
    }
    Ok(KvPlan { quant, layers })
}

/// The process's plan (read once; `Glm::load` refuses a bad one with its reason)
pub fn kv_plan() -> std::result::Result<&'static KvPlan, String> {
    static V: std::sync::OnceLock<std::result::Result<KvPlan, String>> = std::sync::OnceLock::new();
    V.get_or_init(parse_plan).as_ref().map_err(|x| x.clone())
}

fn plan() -> &'static KvPlan {
    static EXACT: KvPlan = KvPlan { quant: None, layers: Vec::new() };
    kv_plan().unwrap_or(&EXACT)
}

/// MLA layer `l`'s latent cache form (the MTP block's layer too)
pub fn lat_form(l: u64) -> Lat {
    let p = plan();
    let bits = p.layers.iter().find(|(x, _)| *x == l).map_or(p.quant.map(|q| q.keys), |(_, b)| *b);
    match bits {
        Some(b) => Lat::Tq(b),
        None if kv_q8() => Lat::Q8,
        None => Lat::F16,
    }
}

/// The indexer's pooled keys' round-trip bits (NS_KV_QUANT's `i<L>`), None: exact
pub fn index_bits() -> Option<u8> {
    plan().quant.and_then(|q| q.index)
}

/// The bits any layer's latents take (each needs its table on every GPU)
fn lat_bits() -> Vec<u8> {
    let p = plan();
    let mut v: Vec<u8> = p.quant.map(|q| q.keys).into_iter().chain(p.layers.iter().filter_map(|(_, b)| *b)).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The caches' form for the prompt cache's fingerprint and the log: `q8` / `f16` alone when nothing is quantized (as
/// before NS_KV_QUANT), else with the TurboQuant setting and the per-layer widths
pub fn kv_tag() -> String {
    let p = plan();
    let mut s = (if kv_q8() { "q8" } else { "f16" }).to_string();
    if let Some(q) = p.quant {
        s += &format!("+{q}");
    }
    if !p.layers.is_empty() {
        let l: Vec<String> = p.layers.iter().map(|(l, b)| format!("{l}={}", b.map_or("off".to_string(), |b| format!("tq{b}")))).collect();
        s += &format!("[{}]", l.join(","));
    }
    s
}

/// bytes of a latent row of `lat` values in layer `l`'s cache
fn lat_row(l: u64, lat: usize) -> usize {
    match lat_form(l) {
        Lat::F16 => lat * 2,
        Lat::Q8 => Ops::q8_row_bytes(lat),
        Lat::Tq(b) => nextsycl_kvquant::row_bytes(lat, b),
    }
}

/// `t` latent rows (float32) into layer `l`'s cache at `pos`
fn put_latents(p: &Part, l: u64, c: &DevBuf, cache: &DevBuf, pos: usize, t: usize, lat: usize) -> Result<()> {
    let (o, rb) = (&p.ops, lat_row(l, lat));
    let dst = cache.view(pos * rb, t * rb)?;
    match lat_form(l) {
        Lat::Q8 => o.to_q8row(c, &dst, t, lat),
        Lat::F16 => o.to_f16(c, &dst, t * lat),
        Lat::Tq(b) => o.tq_store(b, c, &dst, t, lat, p.tq_tab(lat, b)?),
    }
}

/// MLA's attention at decode widths over layer `l`'s cache (TurboQuant: qa and u in the latent's rotation - the layer's
/// k_b and v_b were rotated at load)
#[allow(clippy::too_many_arguments)]
fn attend(p: &Part, l: u64, qa: &DevBuf, cache: &DevBuf, u: &DevBuf, t: usize, h: usize, lat: usize, pos0: usize, scale: f32,
          sel: Option<(&DevBuf, &DevBuf)>, k: usize) -> Result<()> {
    let o = &p.ops;
    match lat_form(l) {
        Lat::Q8 => o.mla_attend_sel_q8(qa, cache, u, t, h, lat, pos0, scale, sel, k),
        Lat::F16 => o.mla_attend_sel(qa, cache, u, t, h, lat, pos0, scale, sel, k),
        Lat::Tq(b) => o.tq_attend(b, qa, cache, u, t, h, lat, pos0, scale, sel, k, p.tq_tab(lat, b)?),
    }
}

/// layer `l`'s cache rows idx -> fp16 [n, lat] (the prompt path's GEMMs; TurboQuant rows in the rotated space)
fn gather_lat(p: &Part, l: u64, cache: &DevBuf, idx: &DevBuf, out: &DevBuf, n: usize, lat: usize) -> Result<()> {
    let o = &p.ops;
    match lat_form(l) {
        Lat::Q8 => o.gather_q8_h(cache, idx, out, n, lat),
        Lat::F16 => o.gather_h(cache, idx, out, n, lat),
        Lat::Tq(b) => o.tq_gather_h(b, cache, idx, out, n, lat, p.tq_tab(lat, b)?),
    }
}

/// NS_VRAM_GUARD_GIB: a prompt read stops with an error once a GPU has less VRAM free than this after a chunk
/// (before an allocation could go to the driver's spill path - the box's known hang); off by default
fn vram_guard() -> Option<u64> {
    static V: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_VRAM_GUARD_GIB").ok().and_then(|v| v.parse::<f64>().ok()).map(|g| (g * (1u64 << 30) as f64) as u64))
}

/// Err when `gpu` has less free VRAM than the guard
fn check_vram(gpu: &Gpu) -> Result<()> {
    if let Some(g) = vram_guard() {
        if let Some(free) = gpu.memory()?.1 {
            if free < g {
                return Err(Error(format!("{}: {:.2} GiB of VRAM free, under the guard (NS_VRAM_GUARD_GIB)", gpu.name, gib(free as usize))));
            }
        }
    }
    Ok(())
}

/// `tokens` in chunks of `c`, the last two split evenly when the last would be under half a chunk (a pipeline runs
/// at its longer stage: 8K in 6,144 + 1,831 read at 711 tok/s, 762 as two of ~4K)
fn chunked(tokens: &[u32], c: usize) -> Vec<&[u32]> {
    let mut v: Vec<&[u32]> = tokens.chunks(c).collect();
    if v.len() >= 2 && v[v.len() - 1].len() < c / 2 {
        let n = v.len();
        let start = (n - 2) * c;
        let both = &tokens[start..];
        let half = both.len().div_ceil(2);
        v.truncate(n - 2);
        v.push(&both[..half]);
        v.push(&both[half..]);
    }
    v
}

/// NS_ESIMD_MAX: a cap on the tokens of an expert the ESIMD gate | up takes (the GPU's own limit otherwise: 256 on a
/// B70, 128 on a B65 - past them expanding + oneMKL wins); 0 = never
fn esimd_max() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_ESIMD_MAX").ok().and_then(|v| v.parse().ok()))
}

/// The expert profile (NS_EXPERT_PROFILE: "layer expert weight" lines), read once
fn expert_profile() -> Option<&'static HashMap<(u64, u64), f64>> {
    static V: std::sync::OnceLock<Option<HashMap<(u64, u64), f64>>> = std::sync::OnceLock::new();
    V.get_or_init(|| std::env::var("NS_EXPERT_PROFILE").ok().and_then(|p| read_profile(std::path::Path::new(&p)))).as_ref()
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

/// The rows the fused kernel computes for n tokens: to 32, above 64 to 64 (its wide form)
fn fused_rows(n: usize) -> usize {
    n.next_multiple_of(if n > 64 { 64 } else { 32 })
}

/// Whether an arriving expert's gate | up runs before its down is in (NS_SPLIT_COPY=0: no)
/// NS_MOE_SHARED_FIRST: how a decode layer reads its router back. 0: the router's logits, then the guess's, each a
/// blocking read, the shared expert queued after the pick (the order before 2026-12-09); 2: both logits in one buffer, one
/// blocking read; 1 (default): one buffer copied in queue order to pinned host memory, the shared expert (routing-free)
/// queued behind the copy, the host waiting only for the copy - the card computes while the host picks
fn shared_first() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("NS_MOE_SHARED_FIRST").ok().and_then(|v| v.parse().ok()).filter(|m| *m <= 2).unwrap_or(1))
}

/// Waits (spinning) until none of the first `words` words of `hb` holds the sentinel (all ones) any more: a copy queued
/// into it has landed. Past a second the GPU's queue is synced (the copy is on it), and what is there is taken (an
/// all-ones word then is a real NaN-pattern value).
fn land(hb: &HostBuf, words: usize, gpu: &Gpu) -> Result<Vec<f32>> {
    let ptr = hb.as_slice().as_ptr().cast::<u32>();
    // SAFETY: `words` words of the pinned buffer (checked by the caller), written by the GPU's copy; read volatile.
    let at = |i: usize| unsafe { std::ptr::read_volatile(ptr.add(i)) };
    let t0 = Instant::now();
    let mut done = 0usize;
    loop {
        while done < words && at(done) != u32::MAX {
            done += 1;
        }
        if done == words {
            break;
        }
        if t0.elapsed().as_secs_f64() > 1.0 {
            gpu.sync()?;
            break;
        }
        std::hint::spin_loop();
    }
    Ok((0..words).map(|i| f32::from_bits(at(i))).collect())
}

fn split_copy() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_SPLIT_COPY").map_or(true, |v| v != "0"))
}

/// Whether decode's swaps wait for the GPU's queued work first (NS_SWAP_WAIT=1; not needed - see `ensure`)
fn swap_wait() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_SWAP_WAIT").is_ok_and(|v| v == "1"))
}

/// The chance of use from which a guessed expert is fetched ahead (NS_PREFETCH_P, default 0.6: measured best of
/// 0.4-0.8 - lower wastes copies, higher leaves misses)
fn prefetch_p() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_PREFETCH_P").ok().and_then(|v| v.parse().ok()).unwrap_or(0.6))
}

/// How often the next layer's router, run on this layer's input, has its k-th best expert among the ones the next
/// layer asks for (measured over 300 decode tokens of GLM-5.3: reference/expert-cache)
const GUESS_HIT: [f32; 16] = [0.96, 0.92, 0.86, 0.77, 0.66, 0.56, 0.45, 0.36, 0.29, 0.22, 0.18, 0.15, 0.12, 0.11, 0.09, 0.08];

/// The arena of decode and short prompt chunks; past it, a pass takes the big one back from the expert store
const SMALL_ARENA: usize = 384 << 20;

/// VRAM each GPU keeps free at its peak (NS_GLM_FREE_GIB, default 1.5): the xe driver has no out-of-memory path - past
/// the card an allocation goes to its spill path, the box's known hang. The expert store gets what is left (`VramPlan`).
fn keep_free() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| (std::env::var("NS_GLM_FREE_GIB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.5).max(0.0) * (1u64 << 30) as f64) as usize)
}

/// What the runtime takes on a card after the store is sized and the plan does not name: kernel images loaded at their
/// first launch, the GEMM library's scratch, the queues' command lists (2026-12-27, the IQ2 64K card on the build before
/// this plan: 0.1-0.25 GiB past its named parts - the last part's grew 0.19 GiB at the first decode)
const RUNTIME_SLACK: usize = 384 << 20;

/// A part's VRAM past its weights at its peak - a full prompt chunk's pass with every session held - which the expert
/// store is sized against (`Part::load`; 2026-12-27: the plan before kept 0.6 GiB beside a pass of ~352 KiB a token and
/// left the sessions' states out: 0.55-0.9 GiB free at the peak)
#[derive(Clone, Copy, Debug, PartialEq)]
struct VramPlan {
    /// the prompt pass's own buffers at a full chunk (`pass_bytes`): the big arena's tail, lent to the store with it
    pass: usize,
    /// a small pass's own buffers while the big arena is lent (`small_rows`: allocated, not lent memory)
    small: usize,
    /// the big arena (prompt chunks; between them it lends its memory to the store) and the small one
    arenas: usize,
    /// the sessions' caches and states (`session_bytes`)
    sessions: usize,
    /// the runtime's own (RUNTIME_SLACK)
    runtime: usize,
    /// free at the peak (NS_GLM_FREE_GIB)
    keep: usize,
}

impl VramPlan {
    /// all but the store
    fn held(&self) -> usize {
        self.pass + self.small + self.arenas + self.sessions + self.runtime + self.keep
    }
    /// the store's bytes out of what the card has free when it is sized
    fn experts(&self, free: usize) -> usize {
        free.saturating_sub(self.held())
    }
}

/// A prompt pass's own buffers on a part (`run_layers`, on either part, by `forward_rows` or the pipeline), bytes: the
/// stream ring's three (`hc` streams of `d` each; the first is the stream handed in - the embedding's on the first part,
/// whose own rows are gone by then) and the work buffers (flat, h, normed, post, comb, pre)
fn pass_layout(t: usize, d: usize, hc: usize) -> [usize; 9] {
    let stream = t * hc * d * 4;
    [stream, stream, stream, t * hc * d * 4, t * d * 4, t * d * 4, t * hc * 4, t * hc * hc * 4, t * hc * 4]
}

/// each of a pass's buffers starts on this in the big arena's tail (`Part::pass_bufs`)
const PASS_ALIGN: usize = 256;

/// The bytes of a prompt pass of `t` rows (`pass_layout`, each buffer aligned). GLM-5.3 at 6,144 rows (d 4,096, 4
/// streams): 1.69 GiB (measured: 1.73 GiB swung on each card per chunk of a long prompt), 1.13 at 4,096
fn pass_bytes(t: usize, d: usize, hc: usize) -> usize {
    pass_layout(t, d, hc).iter().map(|b| b.next_multiple_of(PASS_ALIGN)).sum()
}

/// The most rows a pass on the small arena takes (`Part::arena_for`: past it the big arena comes back from the store)
fn small_rows() -> usize {
    (SMALL_ARENA - (64 << 20)) / (arena_bytes() / prefill_chunk()).max(1)
}

/// What one session holds on the part with trunk layers `layers` and the draft block's `extra`, as `Glm::session`
/// allocates it: (bytes a token of its context, bytes whatever the context). A token: each MLA layer's latent row (and
/// the draft block's) and its share of the pooled indexer keys (`idx_dim` floats every 4 tokens). Whatever the context:
/// each MLA layer's indexer ring and last pool row; each KDA layer's state and convolution windows, with the draft block
/// (`spec`) their snapshots after each verified row but the last (`snaps`), and copy drafts' room for `wide` rows (0:
/// none); the draft block's hidden rows (`chunk`, a prompt chunk's) and chain row.
fn session_bytes(g: &crate::model::Geometry, layers: Range<u64>, extra: Range<u64>, spec: bool, snaps: usize, wide: usize, chunk: usize) -> (usize, usize) {
    let (lat, idx, d) = (g.kv_lora as usize, g.idx_dim as usize, g.n_embd as usize);
    let (kh, kw) = (g.kda_heads as usize, (g.kda_heads * g.kda_dim) as usize);
    let sz = kw * g.kda_dim as usize;
    let cw = (g.kda_conv as usize).saturating_sub(1) * kw;
    let idx_fixed = (16 + 1) * idx * 4;
    let (mut tok, mut fixed) = (0, 0);
    for l in layers.clone() {
        if g.is_mla(l) {
            tok += lat_row(l, lat) + idx;
            fixed += idx_fixed + if wide > 0 { 16 * idx * 4 } else { 0 };
        } else {
            fixed += (sz + 3 * cw) * 4 * (1 + if spec { snaps } else { 0 }) + if wide > 0 { (7 * wide * kw + wide * kh) * 4 } else { 0 };
        }
    }
    for l in extra {
        tok += lat_row(l, lat) + idx;
        fixed += idx_fixed + chunk * d * 4 + d * 4;
    }
    (tok, fixed)
}

#[cfg(target_env = "gnu")]
extern "C" {
    /// glibc: the arenas' free memory back to the system
    fn malloc_trim(pad: usize) -> std::ffi::c_int;
}

/// NS_GLM_VRAM_TRACE=1 (a measurement): each prompt pass's free VRAM on its GPU once the pass's buffers are taken (the
/// plan's peak)
fn vram_trace(gpu: &Gpu, t: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if t > MMVQ_COLS && *ON.get_or_init(|| std::env::var("NS_GLM_VRAM_TRACE").is_ok_and(|v| v == "1")) {
        if let Ok((_, Some(f))) = gpu.memory() {
            eprintln!("[vram: {}: {:.2} GiB free in a pass of {t} rows]", gpu.name, gib(f as usize));
        }
    }
}

/// Whether the big arena's memory holds experts while no prompt chunk needs it (NS_LEND=0: it does not)
fn lend_arena() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_LEND").map_or(true, |v| v != "0"))
}

/// Prompt-lookup drafts (NS_NGRAM=K, 1..4; 0 = off): when the last 3 tokens occurred earlier in the conversation, the
/// up to K tokens that followed them there are verified in one pass (the answer copying its context: code, quotes,
/// names); else the draft block's one. Each session keeps K state snapshots (~136 MB each)
pub fn ngram_k() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_NGRAM").ok().and_then(|v| v.parse().ok()).unwrap_or(0).min(MAX_VERIFY - 1))
}

/// Speculative sampling at a temperature (NS_SPEC_SAMPLING=0: drafts are the draft block's argmax, accepted when the
/// sampled token is them)
fn spec_sampling() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_SPEC_SAMPLING").map_or(true, |v| v != "0"))
}

/// The draft distribution's temperature relative to the request's (NS_SPEC_DRAFT_TEMP, default 1.0)
fn spec_draft_temp() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_SPEC_DRAFT_TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0f32).max(0.01))
}

/// The most drafts a verify pass holds (a session's snapshot rows)
pub fn max_drafts() -> usize {
    drafts().max(ngram_k())
}

/// Drafts a verify pass checks at most (NS_DRAFTS: 1, 2 or 3 - the draft block chained on its own output)
fn drafts() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_DRAFTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1).clamp(1, 3))
}

/// NS_MTP_STOP="P,Q" (greedy drafts): a draft is kept only while the draft block's top-1 probability is at least P and the
/// running product of (0.25 + 0.75 p) over the step's drafts at least Q; past it no further draft (none at all: a plain
/// one-token pass). Default "0.7,0.6" (glm53-reap50.md: prose tg +12%, code +7%, a 2K document -1% against keeping every draft); "0,0" keeps
/// every draft. The committed tokens do not depend on it
fn mtp_stop() -> (f32, f32) {
    static V: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = std::env::var("NS_MTP_STOP").unwrap_or_else(|_| "0.7,0.6".into());
        let mut it = v.split(',').map(|x| x.trim().parse::<f32>().unwrap_or(0.0));
        (it.next().unwrap_or(0.0), it.next().unwrap_or(0.0))
    })
}

/// The argmax (the last index on ties, as `argmax`) and its softmax probability, of logits that may hold -inf
fn top_p(v: &[f32]) -> (u32, f32) {
    let a = argmax(v);
    let mx = v[a as usize];
    let sum: f64 = v.iter().filter(|x| x.is_finite()).map(|x| ((x - mx) as f64).exp()).sum();
    (a, (1.0 / sum.max(1.0)) as f32)
}

/// The draft block's head on part of the vocabulary (NS_MTP_VOCAB=N; 0: the whole head): ids [0, N) - GLM's BPE ranks,
/// most frequent first - and the control tokens at the vocabulary's end. A session with more than 10% of its committed
/// tokens outside the part drafts with the whole head. The verify pass's head is always whole: the committed tokens are
/// the same either way, only drafts outside the part are lost
fn mtp_vocab() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_MTP_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(MTP_VOCAB))
}
const MTP_VOCAB: usize = 65536;

/// NS_MTP_GATE=G (greedy): the draft block makes a draft only when the main model gave the token just committed a top-1
/// probability of at least G; else it only writes its cache (no experts, no head). Default 0: always a draft
fn mtp_cache_only() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_MTP_CACHE_ONLY").map_or(true, |v| v != "0"))
}

fn mtp_gate() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_MTP_GATE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0))
}

/// Whether the dense matrices take the fp16 path too (NS_DENSE_F16=0: only the experts)
fn dense_f16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NS_DENSE_F16").map_or(true, |v| v != "0"))
}

/// The layers of a part kept whole in VRAM outside the expert slots: those whose experts are larger than the
/// part's usual size, when they are few (at most a quarter of its MoE layers; NS_FIXED_LAYERS=0: none) -
/// (layer, expert bytes) in, the layers out
fn fixed_layers(sizes: &[(u64, usize)]) -> Vec<u64> {
    if std::env::var("NS_FIXED_LAYERS").is_ok_and(|v| v == "0") {
        return Vec::new();
    }
    fixed_layers_of(sizes)
}

fn fixed_layers_of(sizes: &[(u64, usize)]) -> Vec<u64> {
    let mut count: BTreeMap<usize, usize> = BTreeMap::new();
    for (_, z) in sizes {
        *count.entry(*z).or_insert(0) += 1;
    }
    // the usual size: the most common (the larger on a tie)
    let Some((&usual, _)) = count.iter().max_by_key(|(z, n)| (**n, **z)) else { return Vec::new() };
    let big: Vec<u64> = sizes.iter().filter(|(_, z)| *z > usual).map(|(l, _)| *l).collect();
    if big.len() * 4 <= sizes.len() { big } else { Vec::new() }
}

/// NS_MTP_HID=normed: the draft block reads the final hidden state after output_norm (the fork's and vLLM's input)
/// instead of the streams' mean before it (ds4's)
fn mtp_hid_normed() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_MTP_HID").is_ok_and(|v| v == "normed"))
}

/// The fewest VRAM expert slots a part loads with: one layer's experts and a few to spare (none for a part without
/// experts)
fn min_vram_slots(n_expert: usize, part_experts: usize) -> usize {
    if part_experts == 0 { 0 } else { (n_expert + 8).min(part_experts) }
}

/// The ggml types the fp16 expander (ns_dequant_f16) takes
const F16_TYPES: [u32; 16] = [6, 7, 8, 10, 11, 12, 13, 16, 17, 18, 20, 21, 22, 23, 29, 42];
/// the decode kernels take up to this many rows (tokens) at once
const MMVQ_COLS: usize = 8;
/// widest matrix input (MLA's output projection)
const MAX_COLS: usize = 16384;
/// expert slots and the mirror are allocated in chunks of this size (single allocations stay small)
const CHUNK: usize = 2 << 30;
/// Prompt tokens per forward pass (NS_PREFILL_CHUNK, default 4096, 64..8192): bigger chunks give each expert's
/// weights more tokens (Strata's lesson: experts are streamed once a chunk), and need a bigger arena and pass buffers
/// (both come out of the expert store at the prompt's peak). 2026-12-27, with the 1.5 GiB kept free (`VramPlan`): at
/// 6,144 the uncensored IQ2 file lost ~400 experts to the file (pp halved); at 4,096 none, and with the pass's buffers
/// lent to the store between chunks tg at or above the 6,144 build before the margin, a long prompt's pp 4-8% under it
/// (the chunk's own cost: the 6,144 build at 4,096 rows reads as fast; 5,120 put 81 experts on the file again).
/// docs/ports/glm53-reap50.md, VRAM kept free. 7168 did not fit the B65.
pub fn prefill_chunk() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(4096).clamp(64, 8192))
}

/// Bytes of each GPU's arena (NS_ARENA_MIB; default: 1 GiB, or ~0.55 MiB a token of the prompt chunk past 1,900 -
/// the temporaries measured 0.56 GiB at 512 and 2.0 GiB at 4,096 with the fp16 expert path)
pub fn arena_bytes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("NS_ARENA_MIB").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(m) => m << 20,
        // the fp16 path's peak: measured 2.52 GiB at 4,096 on the part with 7 of the MLA layers (~645 KiB a token)
        None => (1usize << 30).max(prefill_chunk() * (660 << 10)),
    })
}
/// rows of a verify pass (the token and its draft); the KDA states keep a snapshot after each row but the last
pub const MAX_VERIFY: usize = 5;
/// the indexer's pool scores per GEMM (floats): pools are scored in chunks that fit (64 MiB)
const IDX_S_FLOATS: usize = 16 << 20;

/// A matrix on the GPU: `rows` x `cols` (a tensor's outer dimensions folded into rows), in its stored quantized
/// form, or - for the 16- and 32-bit ones - as float32.
struct Mat {
    buf: DevBuf,
    ty: GType,
    rows: usize,
    cols: usize,
    /// expanded at load (BF16 / F16 / F32 matrices: small, multiplied as they are)
    f32: bool,
}

impl Mat {
    fn row_bytes(&self) -> usize {
        self.ty.bytes(self.cols as u64).unwrap_or(0) as usize
    }
}

/// Where a layer's [gate | up | down] sit in a slot: (byte offset, bytes, type) each.
#[derive(Clone, Copy)]
struct ExpertParts {
    gate: (usize, usize, GType),
    up: (usize, usize, GType),
    down: (usize, usize, GType),
}

/// A section's device stamps: (name, its GPU, start, end)
type Stamp = (&'static str, Arc<Gpu>, i64, i64);

/// A profiling mark: a host time (the GPU synced) or a device stamp's ticket
#[derive(Clone, Copy)]
enum Mk {
    Host(Instant),
    Gpu(i64),
}

/// Where an expert is.
#[derive(Clone, Copy)]
enum Loc {
    /// a VRAM slot
    V(usize),
    /// a pinned host memory slot
    R(usize),
    /// its layer's fixed VRAM (`Store::fixed`)
    F,
}

/// The routed experts of one GPU's layers, in an exclusive two-level cache: VRAM slots and pinned host memory
/// slots hold different experts (both filled from the file at load, VRAM first); a VRAM miss swaps - the least
/// recently used VRAM expert goes down to a free host slot (D2H), the wanted one comes up (H2D) and frees its host
/// slot. When VRAM and host slots together hold every expert of the part (two 32 GB cards and ~45 GB of host memory
/// for the IQ2 file), nothing is read from the file after load; otherwise the rest comes from the file on demand.
struct Store {
    vram: Vec<DevBuf>,
    host: Vec<HostBuf>,
    slot_bytes: usize,
    per_chunk: usize,
    loc: HashMap<(u64, u64), Loc>,
    vowner: Vec<Option<(u64, u64)>>,
    vused: Vec<u64>,
    /// host slots not holding an expert
    rfree: Vec<usize>,
    tick: u64,
    hits: u64,
    misses: u64,
    from_host: u64,
    /// host-slot experts a prompt pass reads from pinned memory (in place, or copied to a staging slot first)
    direct: u64,
    /// per host slot, the copy down that last wrote it (a copy up out of it waits for that), and the last copy down
    /// of all (what reads host slots in place waits for)
    rwrite: HashMap<usize, i64>,
    down_any: Option<i64>,
    /// per VRAM slot, the copy up that last filled it (a copy down out of it waits for that); the last copy up
    vfill: HashMap<usize, i64>,
    last_up: Option<i64>,
    /// experts swapped in ahead of their layer (`prefetch`), not yet asked for: their copy up's ticket
    prefetched: HashMap<(u64, u64), (i64, i64)>,
    /// decode's requests per expert since load (`Glm::save_expert_profile`)
    usage: HashMap<(u64, u64), u64>,
    /// the VRAM slots of its own (`base`), then `lend` more in the big arena's memory (the last of `vram`), which
    /// hold experts while no prompt chunk needs that arena (`lent`)
    base: usize,
    lend: usize,
    lent: bool,
    pf_issued: u64,
    pf_used: u64,
    /// layers kept whole in VRAM outside the slots (their experts larger than the rest): each expert at ex * size
    fixed: HashMap<u64, (DevBuf, usize)>,
}

impl Store {
    fn vat(&self, s: usize) -> (usize, usize) {
        if s >= self.base {
            return (self.vram.len() - 1, (s - self.base) * self.slot_bytes);
        }
        (s / self.per_chunk, (s % self.per_chunk) * self.slot_bytes)
    }
    /// whether slot `s` may hold an expert now
    fn usable(&self, s: usize) -> bool {
        s < self.base || self.lent
    }
    fn rat(&self, r: usize) -> (usize, usize) {
        (r / self.per_chunk, (r % self.per_chunk) * self.slot_bytes)
    }
}

/// One GPU's share of the model.
pub struct Part {
    ops: Ops,
    /// the forward pass's temporaries, reset at each layer: over `small`, or over `big` for a prompt chunk that needs
    /// it (whose memory otherwise holds experts: `arena_for`)
    pub arena: Arena,
    big: DevBuf,
    small: DevBuf,
    /// the routers' biases, kept on the host once read
    biases: Mutex<HashMap<u64, Arc<Vec<f32>>>>,
    pub layers: Range<u64>,
    mats: BTreeMap<(u64, Role), Mat>,
    vecs: BTreeMap<(u64, Role), DevBuf>,
    scratch: DevBuf,
    /// a prompt chunk's activations in fp16 for the dense matmuls (X16_COLS wide; one buffer, reused by each)
    x16: Option<DevBuf>,
    /// Q8_1 of up to MMVQ_COLS rows of MAX_COLS
    q8: DevBuf,
    /// pinned landing area of a decode layer's router and guess logits (NS_MOE_SHARED_FIRST=1: copied in queue order, the
    /// host spinning on it while the card computes the shared expert)
    rlog: Mutex<HostBuf>,
    experts: Mutex<Store>,
    /// the most tokens of an expert the ESIMD gate | up takes on this GPU (`Ops::moe_esimd_gu_max`)
    esimd_gu: usize,
    /// the big arena kept (not lent to the experts) while a prompt is being read in groups between decode steps
    hold: std::sync::atomic::AtomicBool,
    /// where in `big` the arena ends and a full chunk's pass buffers begin (`pass_bufs`)
    tail: usize,
    /// the MTP block's eh_proj as its [embedding | hidden] halves, [n_embd, n_embd] each (on the part holding it)
    eh: Option<[Mat; 2]>,
    pub expert_slots: usize,
    pub host_slots: usize,
    pub weight_bytes: u64,
    /// TurboQuant tables (nextsycl_kvquant::table) by (row width, bits): the latent's (512, keys' role) at each width
    /// in use, the indexer's pooled keys' (128, the indexer's role)
    tq: BTreeMap<(usize, u8), DevBuf>,
}

/// A conversation's state: per KDA layer the recurrent state and the convolutions' last inputs, per MLA layer the
/// latent cache (each on its layer's GPU); `pos` tokens so far.
pub struct Session {
    pub pos: usize,
    pub max_ctx: usize,
    layers: Vec<LayerState>,
    /// (first position, rows) of the last forward pass when it kept state snapshots (2..=MAX_VERIFY rows), or was a wide
    /// pass (more rows than the snapshots: copy drafts, `wide`)
    snapped: Option<(usize, usize)>,
    mtp: Option<MtpState>,
    /// per layer, its room for a wide pass (copy drafts; empty: none)
    wide: Vec<Wide>,
}

enum LayerState {
    /// `snap`: the recurrent state and the convolutions' inputs after each row of a verify pass but the last
    Kda { s: DevBuf, conv: [DevBuf; 3], snap: Option<Box<(DevBuf, [DevBuf; 3])>> },
    Mla { c: DevBuf, idx: Idx },
}

/// An MLA layer's indexer state: the last tokens' key and pool gate (ring [8][2 * idx_dim], slot pos % 8) and the
/// pooled key of every completed pool [ctx / 4 + 1, idx_dim].
struct Idx {
    ring: DevBuf,
    pooled: DevBuf,
}

impl Idx {
    fn new(gpu: &Arc<Gpu>, max_ctx: usize, d: usize) -> Result<Idx> {
        let ring = DevBuf::f32(gpu, 16 * d)?;
        ring.fill(0)?;
        Ok(Idx { ring, pooled: DevBuf::f32(gpu, (max_ctx / 4 + 1) * d)? })
    }
    /// `self` = `src` for a conversation of `pos` tokens
    fn copy_from(&self, src: &Idx, pos: usize, d: usize) -> Result<()> {
        self.ring.copy_within(0, &src.ring, 0, src.ring.len)?;
        if pos >= 4 {
            self.pooled.copy_within(0, &src.pooled, 0, pos / 4 * d * 4)?;
        }
        Ok(())
    }
}

/// The draft block's side of a conversation (on the last GPU): its latent cache (slot p: the pair at position p),
/// and the rows of the last forward pass it has not read yet - their final hidden states and, for all but the last,
/// the token that follows each (the last one's comes with the next call).
struct MtpState {
    cache: DevBuf,
    idx: Idx,
    hid: DevBuf,
    rows: usize,
    slot0: usize,
    next: Vec<u32>,
    /// the block's output for its last row (a second draft runs the block again on it: `mtp_chain`), and that
    /// draft's position
    chain: DevBuf,
    chain_pos: Option<usize>,
}

/// The index in a checkpoint's buffers of MLA layer `li`'s latents (`Glm::save`'s order: a KDA layer 4 buffers, an MLA
/// layer 3, its latents first)
fn it_pos(layers: &[LayerState], li: usize) -> usize {
    layers[..li].iter().map(|l| if matches!(l, LayerState::Kda { .. }) { 4 } else { 3 }).sum()
}

/// A conversation's state at a position, in host memory (`Glm::save` / `Glm::restore`).
pub struct Checkpoint {
    pub pos: usize,
    bufs: Vec<Vec<u8>>,
    mtp: Option<(usize, usize, Vec<u32>)>,
    /// host bytes held
    pub bytes: usize,
}

impl Checkpoint {
    /// The checkpoint as a file (the prompt cache's disk tier): "NSCK1", the position, the buffers, the draft
    /// block's rows
    pub fn write_to(&self, w: &mut impl std::io::Write) -> std::io::Result<()> {
        let u = |w: &mut dyn std::io::Write, x: usize| w.write_all(&(x as u64).to_le_bytes());
        w.write_all(b"NSCK1")?;
        u(w, self.pos)?;
        u(w, self.bufs.len())?;
        for b in &self.bufs {
            u(w, b.len())?;
            w.write_all(b)?;
        }
        match &self.mtp {
            Some((a, b, next)) => {
                u(w, 1)?;
                u(w, *a)?;
                u(w, *b)?;
                u(w, next.len())?;
                for t in next {
                    w.write_all(&t.to_le_bytes())?;
                }
            }
            None => u(w, 0)?,
        }
        Ok(())
    }

    /// `write_to`'s file back
    pub fn read_from(r: &mut impl std::io::Read) -> std::io::Result<Checkpoint> {
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "not a checkpoint file");
        let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b) as usize)
        };
        let mut magic = [0u8; 5];
        r.read_exact(&mut magic)?;
        if &magic != b"NSCK1" {
            return Err(bad());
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
        let mtp = if u(r)? == 1 {
            let (a, b, k) = (u(r)?, u(r)?, u(r)?);
            let mut next = Vec::with_capacity(k);
            for _ in 0..k {
                let mut t = [0u8; 4];
                r.read_exact(&mut t)?;
                next.push(u32::from_le_bytes(t));
            }
            Some((a, b, next))
        } else {
            None
        };
        Ok(Checkpoint { pos, bufs, mtp, bytes })
    }
}

/// Generation from a fed prompt: `Glm::step` commits the next token(s) each call. The last committed token is fed
/// at the start of the following call (a stop token is never fed).
pub struct Decoder {
    logits: Vec<f32>,
    next: Option<u32>,
    /// the conversation's tokens and the place after each 3-gram's last occurrence (prompt lookup, NS_NGRAM)
    look: Option<Lookup>,
    /// prompt-lookup drafts verified, and accepted
    pub ng_drafted: u64,
    pub ng_accepted: u64,
    draft: Option<u32>,
    /// the distribution the draft was sampled from (speculative sampling; None: the draft block's argmax)
    draft_q: Option<Vec<(u32, f32)>>,
    /// further drafts, the draft block chained on its own output (NS_DRAFTS=2|3)
    more: Vec<u32>,
    /// committed tokens counted against the draft head's part (NS_MTP_VOCAB): all, outside it
    seen: [u64; 2],
    mtp: bool,
    /// drafts verified, and accepted
    pub drafted: u64,
    pub accepted: u64,
    /// copy drafts (NS_GLM_ECHO): the conversation indexed (its prompt and committed tokens, the pending one last; None: off,
    /// or no context given), the copy chain planned for the next step and whether that plan is made, the echo's chain
    /// behind it (the record), the planner's measurements
    echo: Option<crate::echo::Echo>,
    copy: Option<Vec<u32>>,
    planned: bool,
    chain: Vec<crate::echo::Vote>,
    plan: crate::copy::Plan,
}

/// a token drawn from a distribution with a uniform `u`
fn draw_from(d: &[(u32, f32)], u: f32) -> u32 {
    let total: f32 = d.iter().map(|x| x.1).sum();
    let mut r = u * total;
    for &(t, w) in d {
        r -= w;
        if r <= 0.0 {
            return t;
        }
    }
    d.last().map_or(0, |x| x.0)
}

/// A conversation's tokens with a 3-gram index: `after[(a, b, c)]` is the position following that 3-gram's most recent
/// earlier occurrence
#[derive(Default)]
struct Lookup {
    hist: Vec<u32>,
    after: HashMap<(u32, u32, u32), usize>,
}

impl Lookup {
    fn push(&mut self, t: u32) {
        self.hist.push(t);
        let n = self.hist.len();
        if n >= 4 {
            // the 3-gram before this token now has a follower
            self.after.insert((self.hist[n - 4], self.hist[n - 3], self.hist[n - 2]), n - 1);
        }
    }
    /// Up to `k` tokens that followed the last 3 tokens where they occurred before
    fn propose(&self, k: usize) -> Vec<u32> {
        let n = self.hist.len();
        if n < 3 || k == 0 {
            return Vec::new();
        }
        match self.after.get(&(self.hist[n - 3], self.hist[n - 2], self.hist[n - 1])) {
            Some(&p) if p < n => self.hist[p..(p + k).min(n)].to_vec(),
            _ => Vec::new(),
        }
    }
}

impl Decoder {
    /// The conversation so far (its prompt and what is committed): copy drafts (NS_GLM_ECHO) and prompt-lookup drafts
    /// (NS_NGRAM) from it
    pub fn set_context(&mut self, tokens: &[u32]) {
        if echo_on() && self.mtp {
            self.echo = Some(crate::echo::Echo::new(tokens));
        }
        if ngram_k() == 0 {
            return;
        }
        let mut l = Lookup { hist: Vec::with_capacity(tokens.len() + 4096), after: HashMap::with_capacity(tokens.len()) };
        for &t in tokens {
            l.push(t);
        }
        self.look = Some(l);
    }

    /// The committed token not fed yet (the last step's), handed over - e.g. to a batch step - and the draft dropped
    pub fn pending(&mut self) -> Option<u32> {
        self.draft = None;
        self.draft_q = None;
        self.more.clear();
        self.copy = None;
        self.planned = false;
        self.next.take()
    }
}

/// Whether decoders index their conversation for copy drafts (NS_GLM_ECHO, default 1; 0 off): with the draft block loaded
/// (its verify machinery: the KDA snapshots, the rows' rollback)
fn echo_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("NS_GLM_ECHO").map_or(true, |v| v != "0"))
}

/// the most rows a copy chain's verify pass has (NS_GLM_ECHO_ROWS, default ECHO_MAX; past the sessions' snapshots a "wide"
/// pass: its rollback scans the kept rows again)
const ECHO_MAX: usize = 8;

/// A KDA layer's room for a wide verify pass (more rows than the session's snapshots: copy drafts): the pass's convolution
/// inputs (q, k, v projections) and scan inputs (q, k after their norms, v, the decay factors, beta). The state and the
/// convolutions' last inputs before the pass go to the snapshots' first slot. A rollback to row k puts the state back and
/// scans rows 0..k-1 again with the same kernel (the state after row k-1 the pass's, bit for bit), the convolutions' last
/// inputs from the kept rows.
struct WideKda {
    x: [DevBuf; 3],
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    g: DevBuf,
    beta: DevBuf,
}

/// A layer's room for a wide pass: a KDA layer's inputs, an MLA layer's indexer ring before the pass (a rollback puts back
/// the slots of the positions before the pass the later rows overwrote: the ring keeps 8)
enum Wide {
    Kda(Box<WideKda>),
    Mla(DevBuf),
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32)
}

pub struct Glm<'g> {
    pub m: Model<'g>,
    pub parts: Vec<Part>,
    /// layer -> part
    owner: Vec<usize>,
    pub load_seconds: f64,
    pub load_bytes: u64,
    /// the MTP block's layer, when it is loaded (on the last part)
    pub mtp: Option<u64>,
    /// NS_PROFILE=1: seconds and calls per section (the GPU synced at each boundary); NS_PROFILE=gpu: device
    /// timestamps instead (no syncs: the decode-width sections' real times)
    prof: Option<Mutex<BTreeMap<&'static str, (f64, u64)>>>,
    gpu_prof: bool,
    /// `capture_attention`: one-token passes add each MLA layer's attention (its heads' mean) per position here
    capture: Mutex<Option<(Vec<f32>, usize)>>,
    /// NS_PROFILE=gpu: (section, its GPU, start stamp, end stamp) not yet read
    stamps: Mutex<Vec<Stamp>>,
    /// the draft head's part (NS_MTP_VOCAB): (ids [0, n), the control tokens from `sp`)
    mtp_part: Option<(usize, usize)>,
    /// copy drafts (NS_GLM_ECHO): the most rows a copy chain's verify pass has (0 off), the timing aid's fixed rows
    /// (NS_GLM_ECHO_FIX), the steps / drafts / accepted so far, a line a step (NS_GLM_STEPLOG=FILE)
    pub echo_rows: usize,
    echo_fix: Option<usize>,
    echo_count: Mutex<(u64, u64, u64)>,
    steplog: Option<Mutex<std::fs::File>>,
    /// the expert stand-ins or leaving cold experts out (NS_GLM_STANDIN; None: unset, nothing of them runs) and the fitter's
    /// capture (NS_GLM_STI_CAPTURE)
    sti: Option<crate::sti::Sti>,
    cap: Option<crate::standin::Capture>,
}

const VECTORS: [Role; 21] = [Role::MtpENorm, Role::MtpHNorm, Role::MtpHeadNorm, Role::OutputNorm, Role::AttnNorm, Role::FfnNorm, Role::HcAttnBase, Role::HcAttnScale, Role::HcFfnBase, Role::HcFfnScale, Role::KdaQConv,
                             Role::KdaKConv, Role::KdaVConv, Role::KdaDtBias, Role::KdaA, Role::KdaONorm, Role::MlaQANorm, Role::MlaKvANorm,
                             Role::IdxKNorm, Role::IdxKNormBias, Role::RouterBias];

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

/// The layout of layer `l`'s expert slots.
fn expert_parts(m: &Model, l: u64) -> Result<ExpertParts> {
    let mut off = 0;
    let mut part = |r: Role| -> Result<(usize, usize, GType)> {
        let t = m.tensor(l, r).ok_or_else(|| Error(format!("block {l}: {r:?} missing")))?;
        let b = (t.bytes / m.g.n_expert) as usize;
        let p = (off, b, t.ty);
        off += b;
        Ok(p)
    };
    Ok(ExpertParts { gate: part(Role::ExpGate)?, up: part(Role::ExpUp)?, down: part(Role::ExpDown)? })
}

/// Expert `ex` of layer `l` from the file into `host` (a slot's layout).
fn read_expert(m: &Model, l: u64, ex: u64, p: &ExpertParts, host: &mut [u8]) -> Result<()> {
    for (r, (o, n, _)) in [(Role::ExpGate, p.gate), (Role::ExpUp, p.up), (Role::ExpDown, p.down)] {
        let t = m.tensor(l, r).ok_or("expert tensor missing")?;
        m.file.read_into(t, ex * n as u64, &mut host[o..o + n]).map_err(e)?;
    }
    Ok(())
}

impl Part {
    /// The part's layers onto its GPU (and the embedding / head when `first` / `last`), its expert cache and
    /// mirror.
    #[allow(clippy::too_many_arguments)]
    fn load(m: &Model, gpu: &Arc<Gpu>, layers: Range<u64>, extra: Range<u64>, last: bool, expert_bytes: Option<usize>, mirror: &std::sync::atomic::AtomicUsize,
            kv_reserve: usize, log: &mut dyn FnMut(String)) -> Result<Part> {
        let ops = Ops::new(gpu.clone())?;
        // the TurboQuant tables this process's plan needs (the silo checked for each)
        let mut tq = BTreeMap::new();
        let roles = lat_bits().into_iter().map(|b| (m.g.kv_lora as usize, b, nextsycl_kvquant::Role::Keys))
            .chain(index_bits().map(|b| (m.g.idx_dim as usize, b, nextsycl_kvquant::Role::Index)));
        for (d, b, role) in roles {
            ops.tq_check(d, b)?;
            tq.insert((d, b), DevBuf::from_f32(gpu, &nextsycl_kvquant::table(d, b, role))?);
        }
        let scratch = DevBuf::f32(gpu, SCRATCH)?;
        let x16 = if f16_min() > 0 && dense_f16() && prefill_chunk() >= f16_min() {
            Some(DevBuf::new(gpu, prefill_chunk() * X16_COLS * 2)?)
        } else {
            None
        };
        let mut mats = BTreeMap::new();
        let mut vecs = BTreeMap::new();
        let mut bytes = 0u64;
        let mut todo: Vec<(u64, Vec<Role>)> = Vec::new();
        if last {
            todo.push((0, vec![Role::OutputNorm, Role::Output]));
        }
        todo.extend(layers.clone().chain(extra.clone()).map(|l| (l, m.roles(l))));
        let mut eh = None;
        for (l, roles) in todo {
            for r in roles {
                if matches!(r, Role::ExpGate | Role::ExpUp | Role::ExpDown | Role::TokenEmbd) {
                    continue; // experts through the cache; the embedding's rows are read per token
                }
                let t = m.tensor(l, r).ok_or_else(|| Error(format!("block {l}: {r:?} missing")))?;
                let raw = DevBuf::new(gpu, t.bytes as usize)?;
                raw.write(0, &m.file.read(t).map_err(e)?)?;
                bytes += t.bytes;
                let n = t.elements() as usize;
                if VECTORS.contains(&r) || matches!(r, Role::MlaKB | Role::MlaVB) {
                    let f = DevBuf::f32(gpu, n)?;
                    ops.dequant(t.ty.code(), &raw, 0, t.bytes as usize, n, &f)?;
                    if r == Role::KdaA && m.scheme.a_form() != AForm::NegExp {
                        // ds4 stores A_log, the fork exp(A_log); the gate wants A = -exp(A_log) (llama.cpp's ssm_a
                        // holds that already)
                        let form = m.scheme.a_form();
                        let v: Vec<f32> = f.to_f32()?.iter().map(|a| form.to_a(*a)).collect();
                        f.write(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                    }
                    if matches!(r, Role::MlaKB | Role::MlaVB) && matches!(lat_form(l), Lat::Tq(_)) {
                        // a TurboQuant layer scores and sums in the latent's rotation R: k_b becomes R k_b (the absorbed
                        // queries come out rotated) and v_b becomes v_b R^T (it reads the rotated weighted latents) -
                        // no rotation at run time
                        let lat = m.g.kv_lora as usize;
                        let signs = nextsycl_kvquant::signs(lat, nextsycl_kvquant::Role::Keys);
                        let mut v = f.to_f32()?;
                        if r == Role::MlaKB {
                            // [heads][lat][head_dim]: each column (over the latent's index) rotated
                            let hd = n / lat / m.g.n_head as usize;
                            for blk in v.chunks_mut(lat * hd) {
                                for e in 0..hd {
                                    let col: Vec<f32> = (0..lat).map(|i| blk[i * hd + e]).collect();
                                    for (i, y) in nextsycl_kvquant::rotate(&col, &signs).into_iter().enumerate() {
                                        blk[i * hd + e] = y;
                                    }
                                }
                            }
                        } else {
                            // [heads][head_dim][lat]: each row rotated
                            for row in v.chunks_mut(lat) {
                                let y = nextsycl_kvquant::rotate(row, &signs);
                                row.copy_from_slice(&y);
                            }
                        }
                        f.write(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
                    }
                    vecs.insert((l, r), f);
                } else {
                    let cols = *t.shape.last().unwrap_or(&1) as usize;
                    if r == Role::MtpEhProj {
                        // [d, 2d] over concat(enorm(embedding), hnorm(hidden)): split into the two [d, d] halves
                        let f = DevBuf::f32(gpu, n)?;
                        ops.dequant(t.ty.code(), &raw, 0, t.bytes as usize, n, &f)?;
                        let (rows, half) = (n / cols, cols / 2);
                        let v = f.to_f32()?;
                        let mut halves = [Vec::with_capacity(rows * half), Vec::with_capacity(rows * half)];
                        for row in v.chunks(cols) {
                            halves[0].extend_from_slice(&row[..half]);
                            halves[1].extend_from_slice(&row[half..]);
                        }
                        let mk = |h: &[f32]| -> Result<Mat> { Ok(Mat { buf: DevBuf::from_f32(gpu, h)?, ty: GType::F32, rows, cols: half, f32: true }) };
                        eh = Some([mk(&halves[0])?, mk(&halves[1])?]);
                    } else if matches!(t.ty, GType::F32 | GType::F16 | GType::BF16) {
                        let f = DevBuf::f32(gpu, n)?;
                        ops.dequant(t.ty.code(), &raw, 0, t.bytes as usize, n, &f)?;
                        mats.insert((l, r), Mat { buf: f, ty: GType::F32, rows: n / cols, cols, f32: true });
                    } else {
                        mats.insert((l, r), Mat { buf: raw, ty: t.ty, rows: n / cols, cols, f32: false });
                    }
                }
            }
        }
        gpu.sync()?;
        let q8 = DevBuf::new(gpu, ops.q8_1_bytes(MAX_COLS, MMVQ_COLS))?;
        // the store: slots of the largest layer's [gate | up | down], in chunks; VRAM, then pinned host memory
        let all_moe: Vec<u64> = layers.clone().filter(|l| m.g.is_moe(*l)).chain(extra.clone()).collect();
        // a slot fits the part's largest expert; a few layers with larger experts than the rest (the REAP-50 IQ3_M
        // file's layers 3-4: Q4_K down, 11.4 MiB against 10.3) would size every slot by them - those layers stay
        // whole in VRAM of their own instead (`fixed_layers`) and the slots fit the rest
        let sizes: Vec<(u64, usize)> = all_moe.iter().map(|l| (*l, (m.expert_bytes(*l) as usize).next_multiple_of(256))).collect();
        let fixed_l = fixed_layers(&sizes);
        let moe: Vec<u64> = all_moe.iter().copied().filter(|l| !fixed_l.contains(l)).collect();
        let n_exp = moe.len() * m.g.n_expert as usize;
        let slot_bytes = sizes.iter().filter(|(l, _)| !fixed_l.contains(l)).map(|x| x.1).max().unwrap_or(256);
        let fixed_bytes: usize = sizes.iter().filter(|(l, _)| fixed_l.contains(l)).map(|x| x.1 * m.g.n_expert as usize).sum();
        let budget = match expert_bytes {
            Some(b) => b,
            // what is free less the plan: a full prompt chunk's pass, the arenas, the sessions' caches and states, the
            // runtime's own and NS_GLM_FREE_GIB kept free at that peak - a long context never pushes VRAM into the
            // driver's spill path
            None => {
                let free = gpu.free_or_guess()? as usize;
                let (d, hc) = (m.g.n_embd as usize, m.g.hc as usize);
                let plan = VramPlan { pass: pass_bytes(prefill_chunk(), d, hc), small: pass_bytes(small_rows(), d, hc), arenas: arena_bytes().max(1 << 30) + SMALL_ARENA,
                                      sessions: kv_reserve, runtime: RUNTIME_SLACK, keep: keep_free() };
                log(format!("{}: {:.2} GiB of VRAM free for the experts' plan: a prompt pass {:.2} (+{:.2} beside decode), the arenas {:.2}, the sessions {:.2}, the runtime {:.2}, {:.2} kept free (NS_GLM_FREE_GIB) - the experts {:.2}",
                            gpu.name, gib(free), gib(plan.pass), gib(plan.small), gib(plan.arenas), gib(plan.sessions), gib(plan.runtime), gib(plan.keep), gib(plan.experts(free))));
                plan.experts(free)
            }
        }
        .saturating_sub(fixed_bytes);
        let per_chunk = (CHUNK / slot_bytes).max(1);
        let nv = (budget / slot_bytes).min(n_exp);
        // a layer's experts must find VRAM slots in a prompt pass (the lent arena is the prompt's then); with fewer, an
        // expert read from the file had nowhere to go (a panic) - refuse the load instead (2026-11-12: idle image
        // servers held 24 GiB of each card and the REAP-50 Q3_K_M loaded with 0 experts in VRAM)
        let min_v = min_vram_slots(m.g.n_expert as usize, n_exp);
        if nv < min_v {
            return Err(Error(format!("{}: VRAM for {nv} expert slots of {:.1} MiB, a layer needs {min_v} ({:.1} GiB free{}) - is another process holding the card?",
                                     gpu.name, slot_bytes as f64 / (1u64 << 20) as f64, gpu.memory()?.1.map_or(0.0, |f| f as f64 / (1u64 << 30) as f64),
                                     if expert_bytes.is_some() { ", --expert-gib given" } else { "" })));
        }
        // host slots: the rest of the part's experts, and one spare for the swaps - claimed from the pool the GPUs share
        // (what one leaves unused the other takes, whichever loads first)
        let want = if n_exp > nv { n_exp - nv + 1 } else { 0 };
        let nr = {
            use std::sync::atomic::Ordering::Relaxed;
            let mut cur = mirror.load(Relaxed);
            loop {
                let take = want.min(cur / slot_bytes);
                match mirror.compare_exchange(cur, cur - take * slot_bytes, Relaxed, Relaxed) {
                    Ok(_) => break take,
                    Err(c) => cur = c,
                }
            }
        };
        let alloc_v = |n: usize| -> Result<Vec<DevBuf>> {
            let mut v = Vec::new();
            let mut have = 0;
            while have < n {
                let k = per_chunk.min(n - have);
                v.push(DevBuf::new(gpu, k * slot_bytes)?);
                have += k;
            }
            Ok(v)
        };
        let vram = alloc_v(nv)?;

        let mut host = Vec::new();
        {
            let mut have = 0;
            while have < nr {
                let k = per_chunk.min(nr - have);
                host.push(HostBuf::new(gpu, k * slot_bytes)?);
                have += k;
            }
        }
        // what goes where at load: the part's experts, VRAM first, then host (all but the spare) - the most used in
        // the expert profile first (NS_EXPERT_PROFILE: earlier runs' decode requests), else in layer order. Simulated
        // on a two-topic trace with the other topic's profile: the first tenth of an answer 1-27% fewer misses
        // (reference/expert-cache/pinning.py; pinning those experts instead lost - the hot set follows the topic)
        let mut all: Vec<(u64, u64)> = moe.iter().flat_map(|l| (0..m.g.n_expert).map(move |x| (*l, x))).collect();
        if let Some(prof) = expert_profile() {
            all.sort_by_key(|k| std::cmp::Reverse(prof.get(k).copied().unwrap_or(0.0) as u64)); // stable: ties in layer order
        }
        let in_v: Vec<(u64, u64)> = all.iter().take(nv).copied().collect();
        let in_r: Vec<(u64, u64)> = all.iter().skip(nv).take(nr.saturating_sub(1)).copied().collect();
        let t0 = Instant::now();
        let lay: HashMap<u64, ExpertParts> = all_moe.iter().map(|l| Ok((*l, expert_parts(m, *l)?))).collect::<Result<_>>()?;
        // the fixed layers: each expert's [gate | up | down] at ex * its size, read once
        let mut fixed: HashMap<u64, (DevBuf, usize)> = HashMap::new();
        for &(l, sz) in sizes.iter().filter(|(l, _)| fixed_l.contains(l)) {
            let b = DevBuf::new(gpu, sz * m.g.n_expert as usize)?;
            let mut buf = vec![0u8; sz];
            for ex in 0..m.g.n_expert {
                read_expert(m, l, ex, &lay[&l], &mut buf)?;
                b.write(ex as usize * sz, &buf)?;
            }
            fixed.insert(l, (b, sz));
        }
        let threads = 8;
        let failed: Mutex<Option<String>> = Mutex::new(None);
        {
            let views: Vec<Mutex<&mut [u8]>> = host.iter_mut().map(|c| Mutex::new(c.as_mut_slice())).collect();
            std::thread::scope(|sc| {
                for th in 0..threads {
                    let (in_v, in_r, views, lay, failed, vram) = (&in_v, &in_r, &views, &lay, &failed, &vram);
                    sc.spawn(move || {
                        let mut buf = vec![0u8; slot_bytes];
                        let mut job = |i: usize, key: (u64, u64), to_v: bool| -> Result<()> {
                            read_expert(m, key.0, key.1, &lay[&key.0], &mut buf)?;
                            let (ch, o) = (i / per_chunk, (i % per_chunk) * slot_bytes);
                            if to_v {
                                vram[ch].write(o, &buf)
                            } else {
                                views[ch].lock().unwrap()[o..o + slot_bytes].copy_from_slice(&buf);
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
        for (i, k) in in_v.iter().enumerate() {
            loc.insert(*k, Loc::V(i));
        }
        for (i, k) in in_r.iter().enumerate() {
            loc.insert(*k, Loc::R(i));
        }
        for l in &fixed_l {
            for ex in 0..m.g.n_expert {
                loc.insert((*l, ex), Loc::F);
            }
        }
        let rfree: Vec<usize> = (in_r.len()..nr).collect();
        let on_file = n_exp - in_v.len() - in_r.len();
        let fixed_note = if fixed_l.is_empty() { String::new() } else { format!(" + layers {fixed_l:?} whole in VRAM ({:.1} GiB)", gib(fixed_bytes)) };
        log(format!("{} (layers {}-{}): {:.2} GiB of weights; experts {} in VRAM ({:.1} GiB, slots of {:.2} MiB){fixed_note}, {} in pinned host memory ({:.1} GiB), {} on the file only ({:.1} s)",
                    gpu.name, layers.start, layers.end - 1, gib(bytes as usize), in_v.len(), gib(nv * slot_bytes), slot_bytes as f64 / (1u64 << 20) as f64,
                    in_r.len(), gib(nr * slot_bytes), on_file, t0.elapsed().as_secs_f64()));
        let mut vowner = vec![None; nv];
        for (i, k) in in_v.iter().enumerate() {
            vowner[i] = Some(*k);
        }
        let store = Store { vram, host, slot_bytes, per_chunk, loc, vowner, vused: vec![0; nv], rfree, tick: 0, hits: 0, misses: 0, from_host: 0, direct: 0,
                            rwrite: HashMap::new(), down_any: None, vfill: HashMap::new(), last_up: None, prefetched: HashMap::new(), usage: HashMap::new(),
                            pf_issued: 0, pf_used: 0, base: nv, lend: 0, lent: false, fixed };
        // the big arena (prompt chunks) and behind it a full chunk's pass buffers (`pass_bufs`) lend their memory to the
        // store while decode runs on the small one
        let tail = arena_bytes();
        let big = DevBuf::new(gpu, tail + pass_bytes(prefill_chunk(), m.g.n_embd as usize, 4))?;
        let small = DevBuf::new(gpu, SMALL_ARENA)?;
        let lend = if lend_arena() && !moe.is_empty() { big.len / slot_bytes } else { 0 };
        let mut store = store;
        if lend > 0 {
            store.vram.push(big.view(0, lend * slot_bytes)?);
            store.vowner.resize(nv + lend, None);
            store.vused.resize(nv + lend, 0);
        }
        store.base = nv;
        store.lend = lend;
        store.lent = lend > 0;
        let arena = Arena::on(if lend > 0 { small.view(0, small.len)? } else { big.view(0, tail)? });
        let esimd_gu = ops.moe_esimd_gu_max();
        Ok(Part { ops, arena, big, small, biases: Mutex::new(HashMap::new()), layers, mats, vecs, scratch, x16, q8, rlog: Mutex::new(HostBuf::new(gpu, 64 << 10)?), esimd_gu, experts: Mutex::new(store), hold: std::sync::atomic::AtomicBool::new(false), tail, eh, expert_slots: nv + lend, host_slots: nr, weight_bytes: bytes, tq })
    }

    /// A pass of `t` rows' own buffers (`pass_layout`, for streams of `d`) as views of the big arena's tail, while the store
    /// does not hold it (`arena_for` took the lent slots back, every copy done, before the pass: nothing is allocated past
    /// the plan); None while it is lent - a pass that small allocates its own (the plan's `small`)
    fn pass_bufs(&self, t: usize, d: usize) -> Result<Option<Vec<DevBuf>>> {
        if self.experts.lock().unwrap().lent {
            return Ok(None);
        }
        let mut at = self.tail;
        let mut v = Vec::with_capacity(9);
        for b in pass_layout(t, d, 4) {
            if at + b > self.big.len {
                return Ok(None);
            }
            v.push(self.big.view(at, b)?);
            at += b.next_multiple_of(PASS_ALIGN);
        }
        Ok(Some(v))
    }

    /// The arena a pass of `t` tokens needs: the small one, or the big one - its memory then out of the expert store
    /// (the experts there down to free host slots first, every copy done). Back to the store once a pass fits the
    /// small one again.
    fn arena_for(&self, t: usize) -> Result<()> {
        let mut c = self.experts.lock().unwrap();
        if c.lend == 0 {
            return Ok(());
        }
        let need = t * (arena_bytes() / prefill_chunk()).max(1) + (64 << 20);
        let c = &mut *c;
        if need > SMALL_ARENA && c.lent {
            let after = Some(self.ops.mark()?);
            let sb = c.slot_bytes;
            let (base, lend) = (c.base, c.lend);
            for s in base..base + lend {
                let Some(v) = c.vowner[s].take() else { continue };
                c.loc.remove(&v);
                c.prefetched.remove(&v);
                let (vch, vo) = c.vat(s);
                if let Some(f) = c.rfree.pop() {
                    let (rch, ro) = c.rat(f);
                    let t = self.ops.stream_copy_on(0, &c.host[rch].device_view(ro, sb)?, 0, &c.vram[vch], vo, sb, &[after, c.vfill.get(&s).copied(), c.rwrite.get(&f).copied()])?;
                    c.rwrite.insert(f, t);
                    c.down_any = Some(t);
                    c.loc.insert(v, Loc::R(f));
                }
                c.vfill.remove(&s);
            }
            for t in [c.down_any, c.last_up].into_iter().flatten() {
                self.ops.await_ticket(t)?;
            }
            self.ops.gpu.sync()?;
            c.lent = false;
            self.arena.set(self.big.view(0, self.tail)?);
        } else if need <= SMALL_ARENA && !c.lent && !self.hold.load(std::sync::atomic::Ordering::Relaxed) {
            // the big arena's last pass is queued before any copy into these slots (each waits for a mark)
            c.lent = true;
            self.arena.set(self.small.view(0, self.small.len)?);
        }
        Ok(())
    }

    /// Layer `l`'s router bias in host memory (read from the GPU once: a read waits for the GPU's queue)
    fn router_bias(&self, l: u64) -> Result<Arc<Vec<f32>>> {
        if let Some(b) = self.biases.lock().unwrap().get(&l) {
            return Ok(b.clone());
        }
        let b = Arc::new(self.vec(l, Role::RouterBias)?.to_f32()?);
        self.biases.lock().unwrap().insert(l, b.clone());
        Ok(b)
    }

    /// the TurboQuant table of rows of `d` at `bits` on this GPU
    fn tq_tab(&self, d: usize, bits: u8) -> Result<&DevBuf> {
        self.tq.get(&(d, bits)).ok_or_else(|| Error(format!("no TurboQuant table for rows of {d} at {bits} bits on {}", self.ops.gpu.name)))
    }
    fn mat(&self, l: u64, r: Role) -> Result<&Mat> {
        self.mats.get(&(l, r)).ok_or_else(|| Error(format!("block {l}: matrix {r:?} not on this GPU")))
    }
    fn vec(&self, l: u64, r: Role) -> Result<&DevBuf> {
        self.vecs.get(&(l, r)).ok_or_else(|| Error(format!("block {l}: vector {r:?} not on this GPU")))
    }

    /// y[t rows from y.1, y.2 apart] (+)= x . W^T. Float matrices multiply as they are; quantized ones from their
    /// blocks for up to MMVQ_COLS contiguous rows (decode), else expanded in row chunks.
    fn matmul(&self, w: &Mat, t: usize, x: (&DevBuf, usize, usize), y: (&DevBuf, usize, usize), acc: bool) -> Result<()> {
        if w.f32 {
            // decode widths a row at a time: oneMKL picks its kernel (and summation order) by the row count, so this
            // keeps a verify pass's rows equal to one-token passes
            if t <= MMVQ_COLS {
                for r in 0..t {
                    self.ops.gemm_at(1, w.rows, w.cols, (x.0, x.1 + r * x.2, x.2), (&w.buf, 0), (y.0, y.1 + r * y.2, y.2), acc)?;
                }
                return Ok(());
            }
            return self.ops.gemm_at(t, w.rows, w.cols, x, (&w.buf, 0), y, acc);
        }
        // the silo's decode product (IQ3_S: the shared kernel reads its grid from global memory), float activations
        if !acc && t <= MMVQ_COLS && x.2 == w.cols && y.2 == w.rows && self.ops.silo_mmv(w.ty.code()) {
            return self.ops.mmv_silo(w.ty.code(), (&w.buf, 0), w.buf.len, (x.0, x.1), (y.0, y.1), w.cols, w.rows, t);
        }
        if !acc && t <= MMVQ_COLS && x.2 == w.cols && y.2 == w.rows && w.cols <= MAX_COLS && self.ops.mmvq_supported(w.ty.code()) {
            self.ops.quantize_q8_1((x.0, x.1), &self.q8, w.cols, t)?;
            return self.ops.mmvq(w.ty.code(), (&w.buf, 0), w.buf.len, &self.q8, (y.0, y.1), w.cols, w.rows, t);
        }
        let rb = w.row_bytes();
        // a big prompt chunk: the activations to fp16 once, the matrix expanded to fp16 a row block at a time, oneMKL's
        // half GEMM (XMX) - the float32 GEMM below runs on the vector units
        let f16 = f16_min();
        let fits = |b: &DevBuf| t * w.cols * 2 <= b.len;
        if let Some(x16) = self.x16.as_ref().filter(|b| f16 > 0 && t >= f16 && t > MMVQ_COLS && fits(b))
            .filter(|_| x.2 == w.cols && w.cols.is_multiple_of(256) && (F16_TYPES.contains(&w.ty.code()) || self.ops.silo_f16(w.ty.code()))) {
            self.ops.to_f16(&x.0.view(x.1 * 4, t * w.cols * 4)?, x16, t * w.cols)?;
            let chunk = (SCRATCH * 2 / w.cols).max(1).min(w.rows);
            let mut r0 = 0;
            while r0 < w.rows {
                let r = chunk.min(w.rows - r0);
                self.ops.dequant_f16(w.ty.code(), &w.buf, r0 * rb, r * rb, r * w.cols, &self.scratch)?;
                self.ops.gemm_f16(t, r, w.cols, (x16, 0, w.cols), (&self.scratch, 0), (y.0, y.1 + r0, y.2), acc)?;
                r0 += r;
            }
            return Ok(());
        }
        let chunk = (SCRATCH / w.cols).max(1).min(w.rows);
        let mut r0 = 0;
        while r0 < w.rows {
            let r = chunk.min(w.rows - r0);
            self.ops.dequant(w.ty.code(), &w.buf, r0 * rb, r * rb, r * w.cols, &self.scratch)?;
            self.ops.gemm_at(t, r, w.cols, x, (&self.scratch, 0), (y.0, y.1 + r0, y.2), acc)?;
            r0 += r;
        }
        Ok(())
    }

    /// y [t, rows] = x [t, cols] . W^T (contiguous)
    fn mm(&self, l: u64, r: Role, x: &DevBuf, t: usize) -> Result<DevBuf> {
        let w = self.mat(l, r)?;
        let y = self.arena.f32(t * w.rows)?;
        self.matmul(w, t, (x, 0, w.cols), (&y, 0, w.rows), false)?;
        Ok(y)
    }

    /// Where every expert of `need` (layer `l`) is read from, in `need`'s order, as a view of its slot. With
    /// `promote`, every one is made VRAM-resident, none evicting another: a miss swaps with the least recently used
    /// VRAM expert (it goes down to a free host slot, the wanted one comes up from its host slot or the file).
    /// Without, an expert in a pinned host slot is read there in place by the GPU over PCIe (once per pass - what a
    /// prompt chunk wants), and only the ones on the file alone come into VRAM.
    ///
    /// The swaps go on the GPU's copy queue (the victim down, the wanted one up), the host waiting on none of them:
    /// the second value marks the experts whose copy is still on its way, the third the ticket of the last copy -
    /// the GPU's queue awaits it before it reads them, and computes the resident ones meanwhile.
    #[allow(clippy::type_complexity)]
    fn ensure(&self, m: &Model, l: u64, need: &[u64], promote: bool) -> Result<(Vec<(DevBuf, bool)>, Vec<bool>, Option<(i64, i64)>)> {
        let mut c = self.experts.lock().unwrap();
        let c = &mut *c;
        if c.vowner.len() < need.len() {
            return Err(Error(format!("the expert store has {} VRAM slots; one layer needs {}", c.vowner.len(), need.len())));
        }
        c.tick += 1;
        let tick = c.tick;
        if promote {
            for &x in need {
                *c.usage.entry((l, x)).or_insert(0) += 1;
            }
        }
        // NS_TRACE_EXPERTS=FILE: every decode request for experts (GPU, tick, layer, experts), for offline policy studies
        if promote {
            if let Ok(f) = std::env::var("NS_TRACE_EXPERTS") {
                use std::io::Write;
                if let Ok(mut w) = std::fs::OpenOptions::new().create(true).append(true).open(f) {
                    let _ = writeln!(w, "{} {} {} {}", self.ops.gpu.index, tick, l, need.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
                }
            }
        }
        let mut missing = Vec::new();
        let mut pending: Vec<(u64, u64)> = Vec::new();
        // the latest copies up these experts wait for (lane 1 is in order): their gate | up in, all of them in
        let mut last: Option<(i64, i64)> = None;
        let mut reading: HashMap<usize, i64> = HashMap::new();
        for &ex in need {
            match c.loc.get(&(l, ex)).copied() {
                Some(Loc::V(s)) => {
                    c.hits += 1;
                    c.vused[s] = tick;
                    if let Some(tk) = c.prefetched.remove(&(l, ex)) {
                        // swapped in ahead: its copy may still be on its way
                        c.pf_used += 1;
                        pending.push((l, ex));
                        last = Some(last.map_or(tk, |(a, b)| (a.max(tk.0), b.max(tk.1))));
                    }
                }
                Some(Loc::F) => c.hits += 1,
                Some(Loc::R(_)) if !promote => {}
                _ => missing.push(ex),
            }
        }
        // this layer's other guesses stay resident, as any expert would
        c.prefetched.retain(|k, _| k.0 != l);
        // NS_FREE_MISSES=1 (a measurement only: WRONG output): decode's misses read resident slots' weights instead -
        // the speed decode would have with no copies
        let mut free: HashMap<u64, usize> = HashMap::new();
        if promote && !missing.is_empty() && std::env::var("NS_FREE_MISSES").is_ok_and(|v| v == "1") {
            let order: Vec<usize> = (0..c.vowner.len()).filter(|&i| c.vowner[i].is_some() && c.vused[i] != tick).take(missing.len()).collect();
            for (ex, s) in missing.iter().zip(order) {
                free.insert(*ex, s);
            }
            missing.clear();
        }
        if !missing.is_empty() {
            let mut order: Vec<usize> = (0..c.vowner.len()).filter(|&i| c.vused[i] != tick && c.usable(i)).collect();
            order.sort_by_key(|&i| if c.vowner[i].is_none() { 0 } else { c.vused[i] + 1 });
            let mut buf: Option<Vec<u8>> = None;
            // a copy waits for what the GPU's queue holds (a kernel may still read a victim's slot) - except at decode
            // (NS_SWAP_WAIT=1 keeps it): the host has just read this layer's router, so what is queued is this
            // layer's own work, and a victim is never one of this layer's experts
            let after = if promote && !swap_wait() { None } else { Some(self.ops.mark()?) };
            if order.len() < missing.len() {
                return Err(Error(format!("layer {l}: {} experts to bring in, {} VRAM slots free for them", missing.len(), order.len())));
            }
            for (ex, &s) in missing.iter().zip(&order) {
                c.misses += 1;
                if let Some(tk) = self.swap_in(m, c, l, *ex, s, after, &mut reading, &mut buf)? {
                    last = Some(last.map_or(tk, |(a, b)| (a.max(tk.0), b.max(tk.1))));
                    pending.push((l, *ex));
                }
                c.vused[s] = tick;
            }
        }
        let sb = c.slot_bytes;
        let slots = need.iter().map(|ex| match free.get(ex).map(|&s| Loc::V(s)).unwrap_or(c.loc[&(l, *ex)]) {
            Loc::V(s) => {
                let (ch, o) = c.vat(s);
                Ok((c.vram[ch].view(o, sb)?, false))
            }
            Loc::R(r) => {
                c.direct += 1;
                let (rch, ro) = c.rat(r);
                Ok((c.host[rch].device_view(ro, sb)?, true))
            }
            Loc::F => {
                let (b, sz) = &c.fixed[&l];
                Ok((b.view(*ex as usize * sz, *sz)?, false))
            }
        }).collect::<Result<Vec<_>>>()?;
        let arriving = need.iter().map(|ex| pending.contains(&(l, *ex))).collect();
        // the GPU awaits the last copy up before it reads the swapped experts; the copies down only gate later
        // copies (by ticket) - but a host-slot expert read in place (prompts) must not be one still going down
        if !promote {
            if let Some(t) = c.down_any.take() {
                self.ops.await_ticket(t)?;
            }
        }
        Ok((slots, arriving, last))
    }

    /// Expert `(l, ex)` into VRAM slot `s`: the slot's expert down to a free host slot (if there is one; else it is
    /// on the file only again), then the wanted one up from its host slot - on the copy lanes, after `after` and
    /// whatever copies those slots still wait for. The copies' tickets (gate | up in, all in); None when it came from
    /// the file (written in place, waited for).
    #[allow(clippy::too_many_arguments)]
    fn swap_in(&self, m: &Model, c: &mut Store, l: u64, ex: u64, s: usize, after: Option<i64>, reading: &mut HashMap<usize, i64>,
               buf: &mut Option<Vec<u8>>) -> Result<Option<(i64, i64)>> {
        let key = (l, ex);
        let (vch, vo) = c.vat(s);
        let sb = c.slot_bytes;
        let from = c.loc.get(&key).copied();
        let fill = c.vfill.get(&s).copied(); // a copy up into this slot that may still run
        let mut down: Option<i64> = None;
        if let Some(v) = c.vowner[s].take() {
            c.loc.remove(&v);
            c.prefetched.remove(&v);
            // the wanted expert's own host slot frees below, so a full host side still has room after it
            if let Some(f) = c.rfree.pop() {
                let (rch, ro) = c.rat(f);
                let t = self.ops.stream_copy_on(0, &c.host[rch].device_view(ro, sb)?, 0, &c.vram[vch], vo, sb, &[after, reading.get(&f).copied(), fill])?;
                down = Some(t);
                c.rwrite.insert(f, t);
                c.down_any = Some(t);
                c.loc.insert(v, Loc::R(f));
            }
        }
        let up = match from {
            Some(Loc::R(r)) => {
                c.from_host += 1;
                let (rch, ro) = c.rat(r);
                // after the slot's copy down (which follows `after`) - else `after` - and after whatever copy down
                // last wrote the host slot; the host slot goes back to the free list (a copy into it queues behind).
                // In two copies: gate | up first (the first launch can start on them), then down
                let split = expert_parts(m, l)?.down.0.min(sb);
                let deps = [down.or(after), c.rwrite.get(&r).copied()];
                let host = c.host[rch].device_view(ro, sb)?;
                let t1 = self.ops.stream_copy_on(1, &c.vram[vch], vo, &host, 0, split, &deps)?;
                let t2 = self.ops.stream_copy_on(1, &c.vram[vch], vo + split, &host, split, sb - split, &deps)?;
                reading.insert(r, t2);
                c.rfree.push(r);
                c.vfill.insert(s, t2);
                c.last_up = Some(t2);
                Some((t1, t2))
            }
            _ => {
                // from the file (rare: the store holds every expert): a plain write, once every copy so far is done
                for t in [c.last_up, c.down_any].into_iter().flatten() {
                    self.ops.await_ticket(t)?;
                }
                self.ops.gpu.sync()?;
                let parts = expert_parts(m, l)?;
                let b = buf.get_or_insert_with(|| vec![0u8; sb]);
                read_expert(m, l, ex, &parts, b)?;
                c.vram[vch].write(vo, b)?;
                c.vfill.remove(&s);
                None
            }
        };
        c.vowner[s] = Some(key);
        c.loc.insert(key, Loc::V(s));
        Ok(up)
    }

    /// Decode: the experts layer `l` is expected to want (its router on the layer before's input), swapped in now so
    /// they arrive while the layer's attention runs. Only ones in host memory; the layer being computed (this tick)
    /// keeps its experts; at most `limit`.
    fn prefetch(&self, m: &Model, l: u64, want: &[u64], limit: usize) -> Result<()> {
        let mut c = self.experts.lock().unwrap();
        let c = &mut *c;
        let tick = c.tick;
        let cand: Vec<u64> = want.iter().copied().filter(|ex| matches!(c.loc.get(&(l, *ex)), Some(Loc::R(_)))).take(limit).collect();
        if cand.is_empty() {
            return Ok(());
        }
        let mut order: Vec<usize> = (0..c.vowner.len()).filter(|&i| c.vused[i] != tick && c.usable(i)).collect();
        order.sort_by_key(|&i| if c.vowner[i].is_none() { 0 } else { c.vused[i] + 1 });
        // queued now: this layer's expert work (none of its experts is a victim) - the copies need not wait for it
        let after = if swap_wait() { Some(self.ops.mark()?) } else { None };
        let mut reading: HashMap<usize, i64> = HashMap::new();
        let mut buf = None;
        for (ex, &s) in cand.iter().zip(&order) {
            if let Some(tk) = self.swap_in(m, c, l, *ex, s, after, &mut reading, &mut buf)? {
                c.prefetched.insert((l, *ex), tk);
                c.pf_issued += 1;
            }
            c.vused[s] = tick; // not a victim for the rest of this layer's guesses
        }
        Ok(())
    }

    /// Where each of layer l's experts `exs` is (the stand-ins' rule): a VRAM slot or the layer's fixed VRAM (a swap in
    /// flight counts: its copy is queued), a pinned host slot, or the file only
    fn wheres(&self, l: u64, exs: &[u64]) -> Vec<crate::standin::Where> {
        use crate::standin::Where;
        let c = self.experts.lock().unwrap();
        exs.iter().map(|ex| match c.loc.get(&(l, *ex)) {
            Some(Loc::V(_)) | Some(Loc::F) => Where::Vram,
            Some(Loc::R(_)) => Where::Host,
            None => Where::File,
        }).collect()
    }

    /// Several matrices on the same input x [t, cols]: one Q8_1 quantization of x serves every decode product.
    fn mm_many(&self, l: u64, roles: &[Role], x: &DevBuf, t: usize) -> Result<Vec<DevBuf>> {
        let ws: Vec<&Mat> = roles.iter().map(|r| self.mat(l, *r)).collect::<Result<_>>()?;
        // the silo's types take float activations (matmul sends them there); the rest share one quantization
        let shared = |w: &Mat| !w.f32 && !self.ops.silo_mmv(w.ty.code()) && self.ops.mmvq_supported(w.ty.code());
        let quantized = ws.iter().filter(|w| shared(w)).count();
        let cols = ws[0].cols;
        if t <= MMVQ_COLS && quantized > 1 && ws.iter().all(|w| w.cols == cols) && cols <= MAX_COLS {
            self.ops.quantize_q8_1((x, 0), &self.q8, cols, t)?;
            return ws.iter().map(|w| {
                let y = self.arena.f32(t * w.rows)?;
                if shared(w) {
                    self.ops.mmvq(w.ty.code(), (&w.buf, 0), w.buf.len, &self.q8, (&y, 0), w.cols, w.rows, t)?;
                } else {
                    self.matmul(w, t, (x, 0, w.cols), (&y, 0, w.rows), false)?;
                }
                Ok(y)
            }).collect();
        }
        roles.iter().map(|r| self.mm(l, *r, x, t)).collect()
    }

    /// A KDA layer's six input products on x [t, cols] (q, k, v, f_a, g_a, beta): at decode widths with NS_KDA_MULTI=1
    /// and the matrices the silo's table launch takes (IQ3_S through its float-activation product, Q4_K through the
    /// shared q8_1 one), one launch of them all (and one quantization of x for the Q4_K one) - the same values as
    /// `mm_many`'s, which every other case takes.
    fn kda_inproj(&self, l: u64, x: &DevBuf, t: usize) -> Result<Vec<DevBuf>> {
        const ROLES: [Role; 6] = [Role::KdaQ, Role::KdaK, Role::KdaV, Role::KdaFA, Role::KdaGA, Role::KdaBeta];
        if self.ops.kda_multi() && t <= MMVQ_COLS {
            let ws: Vec<&Mat> = ROLES.iter().map(|r| self.mat(l, *r)).collect::<Result<_>>()?;
            let cols = ws[0].cols;
            let mats: Vec<(u32, usize)> = ws.iter().map(|w| (w.ty.code(), w.rows)).collect();
            // IQ3_S as the silo's float-activation product (NS_SILO_MMV=0 leaves it to the shared mmvq: mm_many)
            let ok = ws.iter().all(|w| !w.f32 && w.cols == cols && (w.ty.code() != 21 || self.ops.silo_mmv(21)))
                && cols <= MAX_COLS && self.ops.kda_inproj_ok(&mats, cols, t);
            if ok {
                let q4 = ws.iter().any(|w| w.ty.code() == 12);
                if q4 {
                    self.ops.quantize_q8_1((x, 0), &self.q8, cols, t)?;
                }
                let ys: Vec<DevBuf> = ws.iter().map(|w| self.arena.f32(t * w.rows)).collect::<Result<_>>()?;
                let table: Vec<(u32, &DevBuf, &DevBuf, usize)> = ws.iter().zip(&ys).map(|(w, y)| (w.ty.code(), &w.buf, y, w.rows)).collect();
                self.ops.kda_inproj(&table, x, q4.then_some(&self.q8), cols, t)?;
                return Ok(ys);
            }
        }
        self.mm_many(l, &ROLES, x, t)
    }

    /// A KDA layer's f_b (on fa) and g_b (on ga) in one launch (NS_KDA_FB_FUSE=1; IQ4_NL at decode widths, the silo's
    /// kernel quantizing both inputs itself): Some((gate, g2)), the same values as the two `mm` calls', else None
    fn kda_fbgb(&self, l: u64, fa: &DevBuf, ga: &DevBuf, t: usize) -> Result<Option<(DevBuf, DevBuf)>> {
        if !self.ops.kda_fb_fuse() || t > MMVQ_COLS {
            return Ok(None);
        }
        let (fb, gb) = (self.mat(l, Role::KdaFB)?, self.mat(l, Role::KdaGB)?);
        if fb.f32 || gb.f32 || fb.ty != gb.ty || fb.cols != gb.cols || fb.rows != gb.rows || !self.ops.kda_fbgb_ok(fb.ty.code(), fb.cols, fb.rows, t) {
            return Ok(None);
        }
        let (gate, g2) = (self.arena.f32(t * fb.rows)?, self.arena.f32(t * gb.rows)?);
        self.ops.kda_fbgb(&fb.buf, &gb.buf, fa, ga, &gate, &g2, fb.cols, fb.rows, t)?;
        Ok(Some((gate, g2)))
    }

    /// One part of a resident expert (its VRAM chunk `buf`, slot offset `at`) on x rows [n, cols] from float
    /// `x.1` into y rows [n, rows] from float `y.1`. `quantize`: x into Q8_1 first (false: the previous call's
    /// quantization of the same rows serves - gate and up share it).
    #[allow(clippy::too_many_arguments)]
    fn expert_into(&self, buf: &DevBuf, at: usize, part: (usize, usize, GType), rows: usize, cols: usize, x: (&DevBuf, usize), y: (&DevBuf, usize),
                   n: usize, quantize: bool) -> Result<()> {
        let (off, bytes, ty) = part;
        if n <= MMVQ_COLS && self.ops.mmvq_supported(ty.code()) {
            if quantize {
                self.ops.quantize_q8_1(x, &self.q8, cols, n)?;
            }
            self.ops.mmvq(ty.code(), (buf, at + off), bytes, &self.q8, y, cols, rows, n)
        } else {
            self.ops.dequant(ty.code(), buf, at + off, bytes, rows * cols, &self.scratch)?;
            self.ops.gemm_at(n, rows, cols, (x.0, x.1, cols), (&self.scratch, 0), (y.0, y.1, rows), false)
        }
    }

}

impl<'g> Glm<'g> {
    /// Loads the model over `gpus` (layers split evenly by count, or as NS_SPLIT says; the head on the last). Per GPU, `expert_bytes` of
    /// VRAM for routed experts (None: what is free less the plan, `VramPlan`); `mirror_bytes` of pinned host memory in all for
    /// mirrored experts (None: what the host has available less 10 GiB), shared by the parts in proportion to their
    /// layers. `mtp`: the draft block too (when the file has one), on the last GPU. `kv`: (context, sessions) - the
    /// MLA latents and indexer caches of that many sessions of that context are held back from the expert store.
    #[allow(clippy::too_many_arguments)]
    pub fn load(file: &'g Gguf, gpus: &[Arc<Gpu>], expert_bytes: Option<usize>, mirror_bytes: Option<usize>, mtp: bool, kv: (usize, usize),
                log: &mut dyn FnMut(String)) -> Result<Glm<'g>> {
        let t0 = Instant::now();
        let m = Model::open(file).map_err(e)?;
        // the caches' form (NS_KV, NS_KV_QUANT, NS_GLM_KV_LAYERS): refused here with its reason
        let plan = kv_plan().map_err(e)?;
        if m.g.kv_lora != 512 && plan.quant.is_some() {
            return Err(Error(format!("NS_KV_QUANT: the silo's TurboQuant kernels take a latent of 512, not {}", m.g.kv_lora)));
        }
        log(format!("MLA latent caches: {} ({} bytes a token and layer{})", kv_tag(), lat_row(3, m.g.kv_lora as usize),
                    if plan.layers.is_empty() { String::new() } else { "; per-layer widths NS_GLM_KV_LAYERS".to_string() }));
        if gpus.is_empty() {
            return Err(Error("no GPU given".into()));
        }
        let n = m.g.n_layer;
        let k = gpus.len() as u64;
        let mirror = mirror_bytes.unwrap_or(mem_available().saturating_sub(10 << 30));
        let mut parts = Vec::new();
        let mut owner = vec![0usize; n as usize];
        // NS_SPLIT=a,b,...: the layers of each GPU but the last (which takes the rest); else even by count
        let mut bounds: Vec<u64> = (0..=k).map(|i| i * n / k).collect();
        if let Ok(v) = std::env::var("NS_SPLIT") {
            let counts: Vec<u64> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if counts.len() + 1 == k as usize && counts.iter().sum::<u64>() < n {
                let mut at = 0;
                for (i, c) in counts.iter().enumerate() {
                    at += c;
                    bounds[i + 1] = at;
                }
            } else {
                return Err(Error(format!("NS_SPLIT={v}: {} layer counts below {n} for {k} GPUs", k - 1)));
            }
        }
        // the GPUs' parts load at once, a thread each (NS_LOAD_SEQ=1: one after the other); the pinned host mirror is one
        // pool they claim from as they need it
        let seq = std::env::var("NS_LOAD_SEQ").is_ok_and(|v| v == "1");
        let pool = std::sync::atomic::AtomicUsize::new(mirror);
        let mut plans = Vec::new();
        // copy drafts (NS_GLM_ECHO): their verify passes' rows, and per session each KDA layer's room for a wide pass
        let echo_rows = if echo_on() && mtp && m.g.n_mtp > 0 {
            std::env::var("NS_GLM_ECHO_ROWS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(ECHO_MAX).min(ECHO_MAX)
        } else {
            0
        };
        let wide = if echo_rows > max_drafts() + 1 { echo_rows } else { 0 };
        let spec = mtp && m.g.n_mtp > 0;
        for (i, gpu) in gpus.iter().enumerate() {
            let range = bounds[i]..bounds[i + 1];
            for l in range.clone() {
                owner[l as usize] = i;
            }
            let last = i + 1 == gpus.len();
            let extra = if last && mtp && m.g.n_mtp > 0 { n..n + 1 } else { n..n };
            // the sessions' caches (kv.1 sessions of kv.0 tokens; the server gives its sessions' tokens in all as one) and
            // their states: of two sessions at least, as many as a server runs by default
            let mla = range.clone().filter(|l| m.g.is_mla(*l)).count() + extra.clone().count();
            let (tok, fixed) = session_bytes(&m.g, range.clone(), extra.clone(), spec, max_drafts(), wide, prefill_chunk());
            let sessions = kv.1.max(2);
            let reserve = tok * kv.0 * kv.1 + fixed * sessions;
            if reserve > 0 {
                log(format!("{}: {:.2} GiB held for the sessions' {} tokens ({} attention layers) and the states of {sessions} sessions ({:.2} GiB)", gpu.name, gib(reserve),
                            kv.0 * kv.1, mla, gib(fixed * sessions)));
            }
            plans.push((gpu, range, extra, last, reserve));
        }
        if seq {
            for (gpu, range, extra, last, reserve) in plans {
                parts.push(Part::load(&m, gpu, range, extra, last, expert_bytes, &pool, reserve, log)?);
            }
        } else {
            let loaded: Vec<(Result<Part>, Vec<String>)> = std::thread::scope(|sc| {
                let hs: Vec<_> = plans.into_iter().map(|(gpu, range, extra, last, reserve)| {
                    let (m, pool) = (&m, &pool);
                    sc.spawn(move || {
                        let mut lines = Vec::new();
                        let p = Part::load(m, gpu, range, extra, last, expert_bytes, pool, reserve, &mut |s| lines.push(s));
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
        }
        let load_bytes = parts.iter().map(|p| p.weight_bytes).sum();
        let gpu_prof = std::env::var("NS_PROFILE").is_ok_and(|v| v == "gpu");
        let prof = std::env::var("NS_PROFILE").is_ok_and(|v| v == "1" || v == "gpu").then(|| Mutex::new(BTreeMap::new()));
        let mtp = (mtp && m.g.n_mtp > 0).then_some(n);
        let vocab = m.g.n_vocab as usize;
        let mtp_part = match mtp_vocab() {
            nl if nl == 0 || mtp.is_none() => None,
            nl => {
                // the control tokens: the vocabulary's tail past its last normal token (type 1)
                let types: Vec<u64> = file.meta("tokenizer.ggml.token_type").and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_u64().unwrap_or(1)).collect()).unwrap_or_default();
                let sp = if types.len() == vocab { types.iter().rposition(|t| *t == 1).map_or(vocab, |i| i + 1) } else { vocab };
                (nl < sp).then(|| {
                    log(format!("NS_MTP_VOCAB: the draft head on {} of {vocab} rows (ids below {nl}, the {} control tokens)", nl + vocab - sp, vocab - sp));
                    (nl, sp)
                })
            }
        };
        let sti = crate::sti::Sti::from_env(m.g.n_layer as usize, m.g.n_expert as usize, m.g.n_embd as usize).map_err(Error)?;
        if let Some(s) = &sti {
            log(s.describe());
        }
        let cap = crate::sti::capture_from_env().map_err(Error)?;
        if cap.is_some() {
            log("NS_GLM_STI_CAPTURE: every exact layer pass's expert inputs and outputs written for the stand-ins' fitter".into());
        }
        // copy drafts: not with stand-ins (a FILE); with cold experts left out (NS_GLM_STANDIN=zero) they run - which experts a pass
        // leaves out follows the placement and the pass's rows (every row under the bar), so copies move the text as the draft
        // block's verify rows already do: the -fast cards' text is an approximation's either way
        let echo_rows = if mtp.is_some() && sti.as_ref().is_none_or(|s| s.st.is_none()) { echo_rows } else { 0 };
        if echo_rows >= 2 {
            log(format!("NS_GLM_ECHO: copy drafts from the conversation, verify passes of up to {echo_rows} rows"));
        }
        let echo_fix = std::env::var("NS_GLM_ECHO_FIX").ok().and_then(|v| v.parse::<usize>().ok()).filter(|v| *v >= 2).map(|v| v.min(echo_rows.max(2)));
        let steplog = std::env::var("NS_GLM_STEPLOG").ok().and_then(|p| std::fs::File::create(p).ok()).map(Mutex::new);
        Ok(Glm { m, parts, owner, load_seconds: t0.elapsed().as_secs_f64(), load_bytes, mtp, prof, gpu_prof, stamps: Mutex::new(Vec::new()), capture: Mutex::new(None), mtp_part,
                 echo_rows, echo_fix, echo_count: Mutex::new((0, 0, 0)), steplog, sti, cap })
    }

    /// Per GPU: its number and name, memory (total, free when the driver says), its layers, its expert slots in
    /// VRAM and in pinned host memory.
    pub fn gpu_info(&self) -> Vec<GpuInfo> {
        self.parts.iter().map(|p| {
            let (total, free) = p.ops.gpu.memory().unwrap_or((0, None));
            GpuInfo { index: p.ops.gpu.index, name: p.ops.gpu.name.clone(), pci: p.ops.gpu.pci.clone(), total, free, layers: (p.layers.start, p.layers.end),
                      expert_slots: p.expert_slots, host_slots: p.host_slots }
        }).collect()
    }

    /// Per GPU: the arena's most used bytes between resets, and the requests that did not fit it (own allocations)
    pub fn arena_peaks(&self) -> Vec<(usize, usize)> {
        use std::sync::atomic::Ordering::Relaxed;
        self.parts.iter().map(|p| (p.arena.peak.load(Relaxed), p.arena.spills.load(Relaxed))).collect()
    }

    pub fn expert_slots(&self) -> usize {
        self.parts.iter().map(|p| p.expert_slots).sum()
    }

    /// (VRAM hits, misses (swaps), swaps served from pinned host memory, host-slot experts a prompt pass read from
    /// pinned memory) so far
    /// (VRAM hits, swaps, of them from host memory, host-memory reads by prompt passes, prefetched, prefetches used)
    pub fn expert_stats(&self) -> (u64, u64, u64, u64, u64, u64) {
        self.parts.iter().fold((0, 0, 0, 0, 0, 0), |a, p| {
            let c = p.experts.lock().unwrap();
            (a.0 + c.hits, a.1 + c.misses, a.2 + c.from_host, a.3 + c.direct, a.4 + c.pf_issued, a.5 + c.pf_used)
        })
    }

    /// Runs `f`, adding its time to section `name` when profiling (`p`'s GPU synced around it).
    fn timed<T>(&self, p: &Part, name: &'static str, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if self.prof.is_none() {
            return f();
        }
        let m = self.mark(p);
        let r = f()?;
        self.lap(p, name, m);
        Ok(r)
    }

    /// Profiling inside a section: now (NS_PROFILE=1: the GPU synced; gpu: a device stamp), when profiling.
    fn mark(&self, p: &Part) -> Option<Mk> {
        self.prof.as_ref()?;
        if self.gpu_prof {
            return p.ops.stamp().ok().map(Mk::Gpu);
        }
        p.ops.gpu.sync().ok()?;
        Some(Mk::Host(Instant::now()))
    }

    /// Adds the time since `from` to `name` and starts the next lap.
    fn lap(&self, p: &Part, name: &'static str, from: Option<Mk>) -> Option<Mk> {
        let (pr, t0) = (self.prof.as_ref()?, from?);
        // NS_PROFILE_PART=i: only part i's sections (the GPUs run at once in a pipelined prompt)
        static ONLY: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        if let Some(i) = *ONLY.get_or_init(|| std::env::var("NS_PROFILE_PART").ok().and_then(|v| v.parse().ok())) {
            if self.parts.get(i).is_some_and(|q| !std::ptr::eq(q, p)) {
                return Some(t0);
            }
        }
        match t0 {
            Mk::Gpu(a) => {
                let b = p.ops.stamp().ok()?;
                let mut st = self.stamps.lock().unwrap();
                st.push((name, p.ops.gpu.clone(), a, b));
                // read them back before the ticket ring (65,536) comes round
                if st.len() > 8192 {
                    let v = std::mem::take(&mut *st);
                    drop(st);
                    self.read_stamps(v);
                }
                Some(Mk::Gpu(b))
            }
            Mk::Host(t0) => {
                p.ops.gpu.sync().ok()?;
                let mut m = pr.lock().unwrap();
                let x = m.entry(name).or_insert((0.0, 0));
                x.0 += t0.elapsed().as_secs_f64();
                x.1 += 1;
                Some(Mk::Host(Instant::now()))
            }
        }
    }

    fn read_stamps(&self, v: Vec<Stamp>) {
        let Some(pr) = &self.prof else { return };
        let mut m = pr.lock().unwrap();
        for (name, gpu, a, b) in v {
            let dt = Ops::new(gpu).and_then(|o| o.elapsed(a, b)).unwrap_or(0.0);
            let x = m.entry(name).or_insert((0.0, 0));
            x.0 += dt;
            x.1 += 1;
        }
    }

    /// The profile so far: (section, seconds, calls), slowest first.
    pub fn profile(&self) -> Vec<(&'static str, f64, u64)> {
        let Some(p) = &self.prof else { return Vec::new() };
        let v = std::mem::take(&mut *self.stamps.lock().unwrap());
        self.read_stamps(v);
        let mut v: Vec<_> = p.lock().unwrap().iter().map(|(k, (s, n))| (*k, *s, *n)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    /// A new conversation, up to `max_ctx` tokens (MLA attends to every earlier token: exact up to ~2,048). With the
    /// draft block loaded, the KDA states get room for their verify snapshots and the draft block its cache.
    pub fn session(&self, max_ctx: usize) -> Result<Session> {
        let g = &self.m.g;
        let kw = (g.kda_heads * g.kda_dim) as usize;
        let spec = self.mtp.is_some();
        let mut layers = Vec::new();
        for l in 0..g.n_layer {
            let gpu = &self.parts[self.owner[l as usize]].ops.gpu;
            layers.push(if g.is_mla(l) {
                LayerState::Mla { c: DevBuf::new(gpu, max_ctx * lat_row(l, g.kv_lora as usize))?, idx: Idx::new(gpu, max_ctx, g.idx_dim as usize)? }
            } else {
                let sz = (g.kda_heads * g.kda_dim * g.kda_dim) as usize;
                let s = DevBuf::f32(gpu, sz)?;
                s.fill(0)?;
                let cw = (g.kda_conv as usize - 1) * kw;
                let mk = || -> Result<DevBuf> {
                    let b = DevBuf::f32(gpu, cw)?;
                    b.fill(0)?;
                    Ok(b)
                };
                let snap = if spec {
                    let r = max_drafts(); // a snapshot after each verified row but the last
                    Some(Box::new((DevBuf::f32(gpu, r * sz)?, [DevBuf::f32(gpu, r * cw)?, DevBuf::f32(gpu, r * cw)?, DevBuf::f32(gpu, r * cw)?])))
                } else {
                    None
                };
                LayerState::Kda { s, conv: [mk()?, mk()?, mk()?], snap }
            });
        }
        let mtp = match self.mtp {
            Some(ml) => {
                let gpu = &self.parts.last().unwrap().ops.gpu;
                Some(MtpState { cache: DevBuf::new(gpu, max_ctx * lat_row(ml, g.kv_lora as usize))?, idx: Idx::new(gpu, max_ctx, g.idx_dim as usize)?, hid: DevBuf::f32(gpu, prefill_chunk() * g.n_embd as usize)?, rows: 0,
                                slot0: 0, next: Vec::new(), chain: DevBuf::f32(gpu, g.n_embd as usize)?, chain_pos: None })
            }
            None => None,
        };
        // copy drafts' passes past the snapshots: each layer's room for a wide pass
        let mut wide = Vec::new();
        if spec && self.echo_rows > max_drafts() + 1 {
            let w = self.echo_rows;
            for l in 0..g.n_layer {
                let gpu = &self.parts[self.owner[l as usize]].ops.gpu;
                wide.push(if g.is_mla(l) {
                    Wide::Mla(DevBuf::f32(gpu, 16 * g.idx_dim as usize)?)
                } else {
                    let kh = g.kda_heads as usize;
                    let mk = || DevBuf::f32(gpu, w * kw);
                    Wide::Kda(Box::new(WideKda { x: [mk()?, mk()?, mk()?], q: mk()?, k: mk()?, v: mk()?, g: mk()?, beta: DevBuf::f32(gpu, w * kh)? }))
                });
            }
        }
        Ok(Session { pos: 0, max_ctx, layers, snapped: None, mtp, wide })
    }

    /// The next `tokens` of a conversation in chunks of at most `prefill_chunk()` (the arenas bound a chunk): the
    /// logits of the last token.
    pub fn feed(&self, sess: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.feed_until(sess, tokens, &|_| false, tap)?.1)
    }

    /// As `feed`, but `stop(read)` - asked before each chunk past the first - ends it early at a chunk's end: (the tokens
    /// read, the last one's logits). The server stops a long prompt this way when another request arrives.
    pub fn feed_until(&self, sess: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), tap: Tap) -> Result<(usize, Vec<f32>)> {
        let chunks = chunked(tokens, prefill_chunk());
        let runs = self.runs();
        if chunks.len() >= 2 && runs.len() == 2 && pipeline() {
            return self.feed_pipelined(sess, &chunks, (runs[0], runs[1]), stop, tap);
        }
        let (mut fed, mut logits) = (0, Vec::new());
        for (i, c) in chunks.iter().enumerate() {
            if i > 0 && stop(fed) {
                break;
            }
            logits = self.forward(sess, c, &mut *tap)?;
            fed += c.len();
        }
        Ok((fed, logits))
    }

    /// `feed` on two GPUs with the chunks in a pipeline: a thread runs the first GPU's layers a chunk ahead while this
    /// one runs the second's, the draft block and the head - each GPU busy while the other works on its chunk (in
    /// turn, each idled through the other's half). The chunks' order on each GPU is kept: the same result. The taps
    /// see the second GPU's layers only.
    fn feed_pipelined(&self, sess: &mut Session, chunks: &[&[u32]], runs: ((usize, u64, u64), (usize, u64, u64)), stop: &(dyn Fn(usize) -> bool + Sync),
                      tap: Tap) -> Result<(usize, Vec<f32>)> {
        let total: usize = chunks.iter().map(|c| c.len()).sum();
        if sess.pos + total > sess.max_ctx {
            return Err(Error(format!("the context is {} tokens; {} more do not fit", sess.max_ctx, total)));
        }
        let rows = chunks.iter().map(|c| c.len()).max().unwrap_or(0).max(sess.mtp.as_ref().map_or(0, |m| m.rows));
        for p in &self.parts {
            p.arena_for(rows)?;
        }
        let Session { layers, mtp, pos, snapped, .. } = sess;
        let layers: &[LayerState] = layers;
        let start = *pos;
        // the first GPU's streams, a chunk at a time (in host memory: the copy between the GPUs goes through it)
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Vec<u8>>>(1);
        let trace = std::env::var("NS_PIPE_TRACE").is_ok_and(|v| v != "0");
        let logits = std::thread::scope(|sc| -> Result<(usize, Vec<f32>)> {
            let ahead = sc.spawn(move || {
                let mut none = |_: &str, _: &DevBuf| Ok(());
                let mut at = start;
                for (i, c) in chunks.iter().enumerate() {
                    // a stop ends the read at a chunk's end: the second stage reads what this one handed on
                    if i > 0 && stop(chunks[..i].iter().map(|c| c.len()).sum()) {
                        return;
                    }
                    let t0 = std::time::Instant::now();
                    let r = self.streams(c, &mut none).and_then(|x| self.run_layers(layers, runs.0, x, at, c.len(), false, &[], &mut none)).and_then(|x| {
                        let mut v = vec![0u8; x.len];
                        x.read(0, &mut v)?;
                        Ok(v)
                    });
                    let t1 = std::time::Instant::now();
                    let r = r.and_then(|v| check_vram(&self.parts[runs.0.0].ops.gpu).map(|_| v));
                    let failed = r.is_err();
                    if tx.send(r).is_err() || failed {
                        return;
                    }
                    if trace {
                        let free = self.parts[runs.0.0].ops.gpu.memory().ok().and_then(|m| m.1).map_or(-1.0, |f| f as f64 / (1u64 << 30) as f64);
                        eprintln!("[pipeline: chunk {i} first stage {:.2} s, then waited {:.2} s to hand it on; {free:.2} GiB free]", (t1 - t0).as_secs_f64(),
                                  t1.elapsed().as_secs_f64());
                    }
                    at += c.len();
                }
            });
            let mut out = Ok(Vec::new());
            let mut at = start;
            let p1 = &self.parts[runs.1.0];
            for (i, c) in chunks.iter().enumerate() {
                // the first stage's next chunk, or its end (a stop): the draft block's rows only for a chunk that comes
                let t0 = std::time::Instant::now();
                let Ok(v) = rx.recv() else { break };
                let step = (|| -> Result<Vec<f32>> {
                    let v = v?;
                    let t1 = std::time::Instant::now();
                    if mtp.as_ref().is_some_and(|m| m.rows > 0) {
                        self.mtp_run(mtp, c[0], false, false, &mut *tap)?;
                    }
                    let t2 = std::time::Instant::now();
                    let x = self.timed(p1, "GPU to GPU", || {
                        let x = match p1.pass_bufs(c.len(), self.m.g.n_embd as usize)? {
                            Some(mut b) if b[0].len == v.len() => b.swap_remove(0),
                            _ => DevBuf::new(&p1.ops.gpu, v.len())?,
                        };
                        x.write(0, &v)?;
                        Ok(x)
                    })?;
                    // the chunk's host copy goes once it is on the card (not through this stage's whole pass: one host
                    // buffer of a chunk's streams fewer at the prompt read's peak - 256 MiB at 4,096 rows)
                    p1.ops.gpu.sync()?;
                    drop(v);
                    let x = self.run_layers(layers, runs.1, x, at, c.len(), false, &[], &mut *tap)?;
                    let l = self.head(mtp, &x, at, c, 1, &mut *tap)?.pop().unwrap_or_default();
                    check_vram(&p1.ops.gpu)?;
                    if trace {
                        let free = p1.ops.gpu.memory().ok().and_then(|m| m.1).map_or(-1.0, |f| f as f64 / (1u64 << 30) as f64);
                        eprintln!("[pipeline: chunk {i} second stage: waited {:.2} s, draft block {:.2} s, layers + head {:.2} s; {free:.2} GiB free]",
                                  (t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), t2.elapsed().as_secs_f64());
                    }
                    Ok(l)
                })();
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
        })?;
        *pos += logits.0;
        *snapped = None;
        Ok(logits)
    }

    /// The conversation's whole state at `sess.pos`, copied to host memory: per KDA layer its recurrent state and
    /// convolution inputs, per MLA layer its latents and pooled keys up to the position and its indexer ring, and the
    /// draft block's side (its cache, indexer, pending rows). `restore` puts it back into a session of the same shape
    /// - the prompt cache's checkpoints. Pageable memory: a checkpoint spans both GPUs' contexts.
    pub fn save(&self, sess: &Session) -> Result<Checkpoint> {
        // the prompt cache has just made room for this one (`checkpoint_bytes`) by dropping others: their KDA states'
        // 4 MiB buffers stay in the allocator's arenas (under its mmap threshold) - handed back to the system first, or
        // the server held ~1.3 GiB past its cache's budget at a long prompt's end (2026-12-28, the 256K cards)
        #[cfg(target_env = "gnu")]
        // SAFETY: glibc's malloc_trim takes no pointers.
        unsafe {
            malloc_trim(0);
        }
        let g = &self.m.g;
        let (d, n) = (g.idx_dim as usize * 4, sess.pos); // bytes a cell: the pooled keys
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        let mut take = |b: &DevBuf, len: usize| -> Result<()> {
            let mut v = vec![0u8; len];
            if len > 0 {
                b.read(0, &mut v)?;
            }
            bufs.push(v);
            Ok(())
        };
        for (li, l) in sess.layers.iter().enumerate() {
            match l {
                LayerState::Kda { s, conv, .. } => {
                    take(s, s.len)?;
                    for c in conv {
                        take(c, c.len)?;
                    }
                }
                LayerState::Mla { c, idx } => {
                    take(c, n * lat_row(li as u64, g.kv_lora as usize))?;
                    take(&idx.ring, idx.ring.len)?;
                    take(&idx.pooled, n / 4 * d)?;
                }
            }
        }
        let mtp = match &sess.mtp {
            Some(ms) => {
                let upto = if ms.rows > 0 { ms.slot0 } else { n };
                take(&ms.cache, upto * lat_row(self.mtp.unwrap_or(g.n_layer), g.kv_lora as usize))?;
                take(&ms.idx.ring, ms.idx.ring.len)?;
                take(&ms.idx.pooled, upto / 4 * d)?;
                take(&ms.hid, ms.rows * g.n_embd as usize * 4)?;
                Some((ms.rows, ms.slot0, ms.next.clone()))
            }
            None => None,
        };
        let bytes = bufs.iter().map(|b| b.len()).sum();
        debug_assert_eq!(bytes, self.checkpoint_bytes(sess));
        Ok(Checkpoint { pos: n, bufs, mtp, bytes })
    }

    /// The bytes `save` takes for `sess` as it stands (the same buffers' lengths, nothing read): what the prompt cache
    /// makes room for first
    pub fn checkpoint_bytes(&self, sess: &Session) -> usize {
        let g = &self.m.g;
        let (d, n) = (g.idx_dim as usize * 4, sess.pos);
        let mut b = 0;
        for (li, l) in sess.layers.iter().enumerate() {
            match l {
                LayerState::Kda { s, conv, .. } => b += s.len + conv.iter().map(|c| c.len).sum::<usize>(),
                LayerState::Mla { idx, .. } => b += n * lat_row(li as u64, g.kv_lora as usize) + idx.ring.len + n / 4 * d,
            }
        }
        if let Some(ms) = &sess.mtp {
            let upto = if ms.rows > 0 { ms.slot0 } else { n };
            b += upto * lat_row(self.mtp.unwrap_or(g.n_layer), g.kv_lora as usize) + ms.idx.ring.len + upto / 4 * d + ms.rows * g.n_embd as usize * 4;
        }
        b
    }

    /// `sess` becomes the conversation `ck` was saved from (same context size).
    pub fn restore(&self, sess: &mut Session, ck: &Checkpoint) -> Result<()> {
        // what it holds is up to its position: any session that long takes it
        if ck.pos + 1 > sess.max_ctx {
            return Err(Error(format!("restore: a checkpoint of {} tokens into a session of {}", ck.pos, sess.max_ctx)));
        }
        let mut it = ck.bufs.iter();
        let mut put = |b: &DevBuf| -> Result<()> {
            let v = it.next().ok_or("restore: the checkpoint is short")?;
            if !v.is_empty() {
                b.write(0, v)?;
            }
            Ok(())
        };
        let lat = self.m.g.kv_lora as usize;
        for (li, l) in sess.layers.iter().enumerate() {
            match l {
                LayerState::Kda { s, conv, .. } => {
                    put(s)?;
                    for c in conv {
                        put(c)?;
                    }
                }
                LayerState::Mla { c, idx } => {
                    // its rows as this process caches them (the fingerprint keeps other forms' checkpoints away)
                    if ck.bufs.get(it_pos(&sess.layers, li)).is_some_and(|v| v.len() != ck.pos * lat_row(li as u64, lat)) {
                        return Err(Error(format!("restore: layer {li}'s latents are not {} rows of {} bytes", ck.pos, lat_row(li as u64, lat))));
                    }
                    put(c)?;
                    put(&idx.ring)?;
                    put(&idx.pooled)?;
                }
            }
        }
        if let (Some(ms), Some((rows, slot0, next))) = (&mut sess.mtp, &ck.mtp) {
            put(&ms.cache)?;
            put(&ms.idx.ring)?;
            put(&ms.idx.pooled)?;
            put(&ms.hid)?;
            ms.rows = *rows;
            ms.slot0 = *slot0;
            ms.next = next.clone();
        }
        sess.pos = ck.pos;
        sess.snapped = None;
        Ok(())
    }

    /// Back to an empty conversation (the recurrent states zeroed; the MLA caches need nothing: `pos` bounds them).
    pub fn reset_session(&self, sess: &mut Session) -> Result<()> {
        if let Some(c) = &self.cap {
            // the capture's texts: a reset starts the next one
            c.seq.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        for l in &sess.layers {
            if let LayerState::Kda { s, conv, .. } = l {
                s.fill(0)?;
                for c in conv {
                    c.fill(0)?;
                }
            }
        }
        sess.pos = 0;
        sess.snapped = None;
        if let Some(m) = &mut sess.mtp {
            m.rows = 0;
            m.next.clear();
        }
        Ok(())
    }

    /// `dst` becomes a copy of `src` (same model, same context size): the recurrent states and the MLA caches up to
    /// `src.pos`, the draft block's cache and pending rows. How a conversation is kept at the end of a prompt and
    /// resumed from there.
    pub fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        if dst.max_ctx != src.max_ctx || dst.layers.len() != src.layers.len() {
            return Err(Error("copy_session: the sessions differ in shape".into()));
        }
        let lat = |l: u64| lat_row(l, self.m.g.kv_lora as usize); // the latents' bytes a cell
        for (li, (d, s)) in dst.layers.iter().zip(&src.layers).enumerate() {
            match (d, s) {
                (LayerState::Kda { s: ds, conv: dc, .. }, LayerState::Kda { s: ss, conv: sc, .. }) => {
                    ds.copy_within(0, ss, 0, ss.len)?;
                    for (a, b) in dc.iter().zip(sc) {
                        a.copy_within(0, b, 0, b.len)?;
                    }
                }
                (LayerState::Mla { c: dcache, idx: di }, LayerState::Mla { c: scache, idx: si }) => {
                    if src.pos > 0 {
                        dcache.copy_within(0, scache, 0, src.pos * lat(li as u64))?;
                    }
                    di.copy_from(si, src.pos, self.m.g.idx_dim as usize)?;
                }
                _ => return Err(Error("copy_session: layer kinds differ".into())),
            }
        }
        if let (Some(dm), Some(sm)) = (&mut dst.mtp, &src.mtp) {
            // the slots written: those below the pending rows (all of them when none are pending)
            let upto = if sm.rows > 0 { sm.slot0 } else { src.pos };
            if upto > 0 {
                dm.cache.copy_within(0, &sm.cache, 0, upto * lat(self.mtp.unwrap_or(self.m.g.n_layer)))?;
            }
            dm.idx.copy_from(&sm.idx, upto, self.m.g.idx_dim as usize)?;
            if sm.rows > 0 {
                dm.hid.copy_within(0, &sm.hid, 0, sm.rows * self.m.g.n_embd as usize * 4)?;
            }
            dm.rows = sm.rows;
            dm.slot0 = sm.slot0;
            dm.next = sm.next.clone();
        }
        dst.pos = src.pos;
        dst.snapped = None;
        Ok(())
    }

    /// Token embeddings [t, n_embd] on `p`'s GPU: the rows read from the file, expanded.
    fn embed(&self, p: &Part, tokens: &[u32]) -> Result<DevBuf> {
        let g = &self.m.g;
        let emb = self.m.tensor(0, Role::TokenEmbd).ok_or("token_embd missing")?;
        let rb = emb.ty.bytes(g.n_embd).unwrap_or(0) as usize;
        let mut rows = vec![0u8; tokens.len() * rb];
        for (i, tok) in tokens.iter().enumerate() {
            if *tok as u64 >= g.n_vocab {
                return Err(Error(format!("token {tok} outside the vocabulary")));
            }
            self.m.file.read_into(emb, *tok as u64 * rb as u64, &mut rows[i * rb..(i + 1) * rb]).map_err(e)?;
        }
        let raw = DevBuf::new(&p.ops.gpu, rows.len())?;
        raw.write_async(0, &rows)?;
        let x = DevBuf::f32(&p.ops.gpu, tokens.len() * g.n_embd as usize)?;
        p.ops.dequant(emb.ty.code(), &raw, 0, rows.len(), tokens.len() * g.n_embd as usize, &x)?;
        Ok(x)
    }

    /// MLA of layer `l` on x [t, d] (normed) at positions pos0.., its latents written to `cache` and attending to
    /// every earlier one: the output [t, d].
    #[allow(clippy::too_many_arguments)]
    fn mla(&self, p: &Part, l: u64, normed: &DevBuf, cache: &DevBuf, idx: &Idx, pos0: usize, t: usize, tap: Tap) -> Result<DevBuf> {
        let g = &self.m.g;
        let o = &p.ops;
        let eps = g.rms_eps as f32;
        let (nh, hd, lat) = (g.n_head as usize, g.head_dim as usize, g.kv_lora as usize);
        let t_proj = self.mark(p);
        let mut pj = p.mm_many(l, &[Role::MlaQA, Role::MlaKvA], normed, t)?.into_iter();
        let (qa, kv) = (pj.next().unwrap(), pj.next().unwrap());
        let qr = p.arena.f32(t * g.q_lora as usize)?;
        o.rms_norm(&qa, Some(p.vec(l, Role::MlaQANorm)?), &qr, t, g.q_lora as usize, eps)?;
        tap(&format!("q_resid-{l}"), &qr)?;
        let q = p.mm(l, Role::MlaQB, &qr, t)?;
        let c = p.arena.f32(t * lat)?;
        o.rms_norm(&kv, Some(p.vec(l, Role::MlaKvANorm)?), &c, t, lat, eps)?;
        tap(&format!("kv_cmpr-{l}"), &c)?;
        // the cache keeps the latents in fp16 (as llama.cpp's), q8 (NS_KV) or TurboQuant rows (NS_KV_QUANT)
        put_latents(p, l, &c, cache, pos0, t, lat)?;
        let t_abs = self.lap(p, "MLA: projections", t_proj);
        // the absorbed queries: per head, q~ = k_b[h] . q_h
        let kb = p.vec(l, Role::MlaKB)?;
        let qt = p.arena.f32(t * nh * lat)?;
        // per token, every head's slice is contiguous, so a token's 64 heads are one batched call (oneMKL wants the
        // batches' outputs apart: rows interleaved by head only work one row at a time). Decode widths go a row at a
        // time, so a verify pass computes each row exactly as a one-token pass does.
        if t <= MMVQ_COLS {
            for r in 0..t {
                o.gemm_batch(nh, 1, lat, hd, (&q, r * nh * hd, hd, hd), (kb, 0, lat * hd), (&qt, r * nh * lat, lat, lat), false)?;
            }
        } else {
            for hh in 0..nh {
                o.gemm_at(t, lat, hd, (&q, hh * hd, nh * hd), (kb, hh * lat * hd), (&qt, hh * lat, nh * lat), false)?;
            }
        }
        let t_idx = self.lap(p, "MLA: absorbed queries", t_abs);
        // the indexer: this pass's pooled keys; the rows that see more pools than it keeps attend to its selection
        let sel = self.select(p, l, normed, &qr, idx, pos0, t, &mut *tap)?;
        if t == 1 && self.capture.lock().unwrap().is_some() {
            self.capture_layer(p, l, cache, &qt, sel.as_ref(), pos0)?;
        }
        let t_att = self.lap(p, "MLA: indexer", t_idx);
        let u = p.arena.f32(t * nh * lat)?;
        let kp = (g.idx_top_k / g.idx_pool) as usize;
        let scale = 1.0 / (hd as f32).sqrt();
        if t <= MMVQ_COLS || std::env::var("NS_MLA_KERNEL").is_ok_and(|v| v == "1") {
            // decode widths: the per-row kernel (a verify pass's rows equal one-token passes)
            attend(p, l, &qt, cache, &u, t, nh, lat, pos0, scale, sel.as_ref().map(|(a, b)| (a, b)), kp)?;
        } else {
            // prompt chunks as GEMMs, a block of rows at a time: each row's cells gathered contiguous, then per row
            // scores [heads, cells] = q~ . G^T, a masked softmax, latents [heads, 512] = P . G
            // padded to 64 cells (masked: index 0, probability 0) - the GEMMs ran 2.4x slower over 2,051
            let nc = if sel.is_some() { 4 * kp + 3 } else { pos0 + t }.next_multiple_of(64);
            let idx = p.arena.bytes(t * nc * 4)?;
            let cnt = p.arena.bytes(t * 4)?;
            let c0 = self.mark(p);
            o.mla_cells(sel.as_ref().map(|(a, b)| (a, b)), t, kp, pos0, &idx, &cnt, nc)?;
            self.lap(p, "MLA att: cells", c0);
            // in fp16 on the XMX units: the gathered latents (rows of the fp16 cache), the queries and the
            // probabilities; scores and outputs in float32
            const RB: usize = 32;
            let gh = p.arena.bytes(RB * nc * lat * 2)?;
            let qh = p.arena.bytes(RB * nh * lat * 2)?;
            let sb = p.arena.f32(RB * nh * nc)?;
            let ph = p.arena.bytes(RB * nh * nc * 2)?;
            for r0 in (0..t).step_by(RB) {
                let tr = RB.min(t - r0);
                let a0 = self.mark(p);
                gather_lat(p, l, cache, &idx.view(r0 * nc * 4, tr * nc * 4)?, &gh, tr * nc, lat)?;
                o.to_f16(&qt.view(r0 * nh * lat * 4, tr * nh * lat * 4)?, &qh, tr * nh * lat)?;
                let a1 = self.lap(p, "MLA att: gather", a0);
                o.gemm_batch_h(tr, true, nh, nc, lat, (&qh, 0, lat, nh * lat), (&gh, 0, lat, nc * lat), (&sb, 0, nc, nh * nc))?;
                let a2 = self.lap(p, "MLA att: scores", a1);
                o.softmax_masked(&sb, tr, nh, nc, &cnt.view(r0 * 4, tr * 4)?, scale)?;
                o.to_f16(&sb, &ph, tr * nh * nc)?;
                let a3 = self.lap(p, "MLA att: softmax", a2);
                o.gemm_batch_h(tr, false, nh, lat, nc, (&ph, 0, nc, nh * nc), (&gh, 0, lat, nc * lat), (&u, r0 * nh * lat, lat, nh * lat))?;
                self.lap(p, "MLA att: values", a3);
            }
        }
        let t_vb = self.lap(p, "MLA: attention", t_att);
        let vb = p.vec(l, Role::MlaVB)?;
        let oh = p.arena.f32(t * nh * hd)?;
        if t <= MMVQ_COLS {
            for r in 0..t {
                o.gemm_batch(nh, 1, hd, lat, (&u, r * nh * lat, lat, lat), (vb, 0, hd * lat), (&oh, r * nh * hd, hd, hd), false)?;
            }
        } else {
            for hh in 0..nh {
                o.gemm_at(t, hd, lat, (&u, hh * lat, nh * lat), (vb, hh * hd * lat), (&oh, hh * hd, nh * hd), false)?;
            }
        }
        tap(&format!("kqv_out-{l}"), &oh)?;
        let t_out = self.lap(p, "MLA: values (v_b)", t_vb);
        let out = p.mm(l, Role::MlaOut, &oh, t)?;
        self.lap(p, "MLA: output projection", t_out);
        tap(&format!("attn_out-{l}"), &out)?;
        Ok(out)
    }

    /// The DSA lightning indexer of MLA layer `l` (docs/glm5next.md) on x [t, d] (the attention input) and qr [t,
    /// q_lora]: the pooled keys of the pools this pass completes; then, when the last row sees more pools than the
    /// indexer keeps (idx_top_k / idx_pool = 512, past ~2,048 tokens), each row's top pools by score (`sel` [t, 512])
    /// and its count (`cnt` [t]: 512, or -1 for a row that still sees fewer: every earlier token). None: all dense.
    #[allow(clippy::too_many_arguments)]
    fn select(&self, p: &Part, l: u64, x: &DevBuf, qr: &DevBuf, idx: &Idx, pos0: usize, t: usize, tap: Tap) -> Result<Option<(DevBuf, DevBuf)>> {
        let g = &self.m.g;
        let o = &p.ops;
        let (d, hh) = (g.idx_dim as usize, g.idx_heads as usize);
        let kp = (g.idx_top_k / g.idx_pool) as usize;
        let raw = p.mm(l, Role::IdxK, x, t)?;
        let ik = p.arena.f32(t * d)?;
        o.layer_norm(&raw, p.vec(l, Role::IdxKNorm)?, p.vec(l, Role::IdxKNormBias)?, &ik, t, d, g.ln_eps as f32)?;
        tap(&format!("indexer_k-{l}"), &ik)?;
        let ig = p.mm(l, Role::IdxPoolGate, x, t)?;
        o.idx_pool(&idx.ring, &ik, &ig, &p.mat(l, Role::IdxPoolApe)?.buf, &idx.pooled, pos0, t, d)?;
        if let Some(ib) = index_bits() {
            // NS_KV_QUANT's i<L>: the pools this pass completes (pos0 / 4 .. (pos0 + t) / 4) as their TurboQuant rows read
            let (j0, j1) = (pos0 / 4, (pos0 + t) / 4);
            if j1 > j0 {
                o.tq_roundtrip(ib, &idx.pooled.view(j0 * d * 4, (j1 - j0) * d * 4)?, j1 - j0, d, p.tq_tab(d, ib)?)?;
            }
        }
        let n = (pos0 + t) / 4; // the pools the last row sees
        if n <= kp {
            return Ok(None);
        }
        let iq = p.mm(l, Role::IdxQB, qr, t)?; // [t, heads * d]
        // the head weights; their 1/sqrt(d * heads) scale is positive, so it cannot change a top-k: left out
        let w = p.mm(l, Role::IdxProj, x, t)?;
        // decode widths a row at a time (a verify pass's rows equal one-token passes); prompt chunks in blocks of
        // rows whose scores fit IDX_S_FLOATS (at 64K a chunk's scores for every pool would be 256 MiB)
        let rows = if t <= MMVQ_COLS { 1 } else { (IDX_S_FLOATS / n).clamp(1, t) };
        let score = p.arena.f32(rows * n)?;
        let nc_max = (IDX_S_FLOATS / (rows * hh)).max(1).min(n);
        let sbuf = p.arena.f32(rows * hh * nc_max)?;
        let sel = p.arena.bytes(t * kp * 4)?;
        for r0 in (0..t).step_by(rows) {
            let tr = rows.min(t - r0);
            let sc = score.view(0, tr * n * 4)?;
            let mut j0 = 0;
            while j0 < n {
                let nc = nc_max.min(n - j0);
                let s0 = self.mark(p);
                o.gemm_at(tr * hh, nc, d, (&iq, r0 * hh * d, d), (&idx.pooled, j0 * d), (&sbuf, 0, nc), false)?;
                let s1 = self.lap(p, "MLA idx: scores (gemm)", s0);
                o.idx_score(&sbuf, &w.view(r0 * hh * 4, tr * hh * 4)?, &sc, tr, hh, j0, nc, n, pos0 + r0)?;
                self.lap(p, "MLA idx: heads' sum", s1);
                j0 += nc;
            }
            if tr == t {
                tap(&format!("indexer_score-{l}"), &sc)?;
            }
            let s2 = self.mark(p);
            o.topk(&sc, &sel.view(r0 * kp * 4, tr * kp * 4)?, tr, n, n, kp)?;
            self.lap(p, "MLA idx: top-k", s2);
        }
        let cnt: Vec<i32> = (0..t).map(|r| if (pos0 + r + 1) / 4 > kp { kp as i32 } else { -1 }).collect();
        let cb = p.arena.bytes(t * 4)?;
        cb.write_async(0, &cnt.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(Some((sel, cb)))
    }

    /// The next `tokens` of a conversation (at most a chunk; `feed` splits longer ones): the logits of the last
    /// one. `tap` sees each named step.
    pub fn forward(&self, sess: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.forward_rows(sess, tokens, 1, tap)?.pop().unwrap_or_default())
    }

    /// As `forward`, the logits of the last `n_out` tokens (1..=8). A pass of 2..=MAX_VERIFY tokens keeps the KDA
    /// states after each but the last (`rollback`). With the draft block loaded, the rows the previous pass left it
    /// are read first (their following token is `tokens[0]`), and this pass's rows are left to the next one.
    pub fn forward_rows(&self, sess: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let t = tokens.len();
        if t == 0 || t > prefill_chunk() || n_out == 0 || n_out > t.min(MMVQ_COLS) {
            return Err(Error(format!("forward: {t} tokens, {n_out} outputs")));
        }
        // the arena this pass needs (the draft block's pending rows - the last chunk's - run first)
        let rows = t.max(sess.mtp.as_ref().map_or(0, |m| m.rows));
        for p in &self.parts {
            p.arena_for(rows)?;
        }
        if sess.mtp.as_ref().is_some_and(|m| m.rows > 0) {
            self.mtp_run(&mut sess.mtp, tokens[0], false, false, &mut *tap)?;
        }
        let pos0 = sess.pos;
        if pos0 + t > sess.max_ctx {
            return Err(Error(format!("the context is {} tokens; {} more do not fit", sess.max_ctx, t)));
        }
        // verify passes keep snapshots (as many rows as the sessions have room for: NS_DRAFTS + 1); past them, a copy chain's
        // pass is wide: its inputs kept for the rollback (`rollback`)
        let snapping = (2..=max_drafts() + 1).contains(&t) && self.mtp.is_some();
        let wide = !snapping && t >= 2 && t <= self.echo_rows && !sess.wide.is_empty();
        let mut x = self.streams(tokens, &mut *tap)?;
        let mut staging = Vec::new();
        for (k, run) in self.runs().into_iter().enumerate() {
            if k > 0 {
                x = self.to_part(run.0, &x, &mut staging)?;
            }
            x = self.run_layers(&sess.layers, run, x, pos0, t, snapping, if wide { &sess.wide[..] } else { &[] }, &mut *tap)?;
        }
        let out = self.head(&mut sess.mtp, &x, pos0, tokens, n_out, &mut *tap)?;
        sess.pos += t;
        sess.snapped = (snapping || wide).then_some((pos0, t));
        Ok(out)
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

    /// The embedding rows on the first part's GPU, as the 4 streams [t, 4, d]
    fn streams(&self, tokens: &[u32], tap: Tap) -> Result<DevBuf> {
        let d = self.m.g.n_embd as usize;
        let t = tokens.len();
        let p0 = &self.parts[0];
        let m_emb = self.mark(p0);
        let x0 = self.embed(p0, tokens)?;
        tap("inp_embd", &x0)?;
        // the 4 streams start as copies of the embedding: [t, 4, d] from [t, d] by four strided copies on the card (the
        // host's two copies of a chunk - 320 MiB at 4,096 rows - were the prompt read's host peak's biggest part); the
        // queue synced before the embedding's buffer goes
        let x_init = match p0.pass_bufs(t, d)? {
            Some(mut v) => v.swap_remove(0),
            None => DevBuf::f32(&p0.ops.gpu, t * 4 * d)?,
        };
        for s in 0..4 {
            x_init.copy_2d(s * d * 4, 4 * d * 4, &x0, 0, d * 4, d * 4, t)?;
        }
        p0.ops.gpu.sync()?;
        tap("hc_init", &x_init)?;
        self.lap(p0, "embedding + the 4 streams", m_emb);
        Ok(x_init)
    }

    /// The stream `x` copied to part `pi`'s GPU
    fn to_part(&self, pi: usize, x: &DevBuf, staging: &mut Vec<u8>) -> Result<DevBuf> {
        let p = &self.parts[pi];
        let next = match p.pass_bufs(x.len / (16 * self.m.g.n_embd as usize), self.m.g.n_embd as usize)? {
            Some(mut v) if v[0].len == x.len => v.swap_remove(0),
            _ => DevBuf::new(&p.ops.gpu, x.len)?,
        };
        staging.resize(staging.len().max(x.len), 0);
        self.timed(p, "GPU to GPU", || next.copy_from_peer(x, staging))?;
        Ok(next)
    }

    /// One run of layers (`run`: its part, first layer, end) over the stream `x` (on that part's GPU) of the pass's
    /// `t` tokens at `pos0`: the stream after the run's last layer
    #[allow(clippy::too_many_arguments)]
    fn run_layers(&self, layers: &[LayerState], run: (usize, u64, u64), x: DevBuf, pos0: usize, t: usize, snapping: bool, wide: &[Wide], tap: Tap) -> Result<DevBuf> {
        let g = &self.m.g;
        let (d, eps) = (g.n_embd as usize, g.rms_eps as f32);
        let kw = (g.kda_heads * g.kda_dim) as usize;
        let (kh, kd) = (g.kda_heads as usize, g.kda_dim as usize);
        let p = &self.parts[run.0];
        let o = &p.ops;
        let gpu = &o.gpu;
        // the stream rotates through three buffers (a layer's input, after its attention, after its FFN); every
        // other temporary of a layer comes from the part's arena, reset at the layer's start
        // (the big arena's tail while it is the pass's - `pass_bufs` - else allocated)
        let (mut ring, ws) = match p.pass_bufs(t, d)? {
            Some(mut v) => {
                let ws: [DevBuf; 6] = v.split_off(3).try_into().map_err(|_| Error("a pass's buffers: not six".into()))?;
                let r2 = v.pop().ok_or("a pass's buffers")?;
                let r1 = v.pop().ok_or("a pass's buffers")?;
                (vec![x, r1, r2], ws)
            }
            // flat, h, normed, post, comb, pre
            None => (vec![x, DevBuf::f32(gpu, t * 4 * d)?, DevBuf::f32(gpu, t * 4 * d)?],
                     [DevBuf::f32(gpu, t * 4 * d)?, DevBuf::f32(gpu, t * d)?, DevBuf::f32(gpu, t * d)?, DevBuf::f32(gpu, t * 4)?, DevBuf::f32(gpu, t * 16)?,
                      DevBuf::f32(gpu, t * 4)?]),
        };
        let mut ix = 0usize;
        vram_trace(gpu, t);
        // NS_PROFILE=gpu: the device span of the part's layers (its sections' sum against it: the card's idle gaps)
        let span = self.mark(p);
        for l in run.1..run.2 {
            p.arena.reset();
            let x = &ring[ix];
            let (x1, x2) = (&ring[(ix + 1) % 3], &ring[(ix + 2) % 3]);
            let [flat, h, normed, post, comb, pre] = &ws;
            // before a half: the mixes, h, post, comb; then the half's norm
            let hc_pre = |fn_: Role, base: Role, scale: Role, x: &DevBuf, norm: Role| -> Result<()> {
                let w = p.mat(l, fn_)?;
                if t <= MMVQ_COLS && w.f32 && w.rows == 24 && std::env::var("NS_HC_FUSED").map_or(true, |v| v != "0") {
                    // decode widths: two launches (the partial dots over the GPU, then the rest per token) for the
                    // five of the steps below
                    return o.hc_pre_fused(x, &w.buf, p.vec(l, scale)?, p.vec(l, base)?, p.vec(l, norm)?, h, post, comb, pre, normed,
                                          &p.arena.f32(t * 32 * 25)?, t, d, eps, g.hc_eps as f32, g.hc_iters as u32);
                }
                let mixes = p.arena.f32(t * 24)?;
                if w.f32 && w.rows == 24 {
                    o.hc_mix(x, &w.buf, &mixes, &p.arena.f32(t * 32 * 25)?, t, 4 * d, eps)?;
                } else {
                    o.rms_norm(x, None, flat, t, 4 * d, eps)?;
                    p.matmul(w, t, (flat, 0, w.cols), (&mixes, 0, w.rows), false)?;
                }
                o.hc_pre(&mixes, p.vec(l, scale)?, p.vec(l, base)?, x, h, post, comb, pre, t, d, g.hc_eps as f32, g.hc_iters as u32)?;
                o.rms_norm(h, Some(p.vec(l, norm)?), normed, t, d, eps)
            };

            // ---- attention half
            self.timed(p, "hc pre", || hc_pre(Role::HcAttnFn, Role::HcAttnBase, Role::HcAttnScale, x, Role::AttnNorm))?;
            tap(&format!("attn_norm-{l}"), normed)?;
            let att = self.timed(p, if g.is_mla(l) { "MLA" } else { "KDA" }, || -> Result<DevBuf> {
                if let LayerState::Kda { s: kstate, conv: cstate, snap: snap_room } = &layers[l as usize] {
                    let snap = snap_room.as_ref().filter(|_| snapping);
                    // a wide pass (copy drafts): the state and the convolutions' last inputs before it into the snapshots'
                    // first slot, its inputs kept (`rollback`)
                    let wk = match (wide.get(l as usize), snap_room) {
                        (Some(Wide::Kda(w)), Some(sr)) => {
                            let (sz, cw) = (kh * kd * kd * 4, (g.kda_conv as usize - 1) * kw * 4);
                            sr.0.copy_within(0, kstate, 0, sz)?;
                            for (c, sc) in cstate.iter().zip(&sr.1) {
                                sc.copy_within(0, c, 0, cw)?;
                            }
                            Some(w)
                        }
                        _ => None,
                    };
                    // every product of the layer's input at once (one quantization of it)
                    let k0 = self.mark(p);
                    let mut pj = p.kda_inproj(l, normed, t)?.into_iter();
                    let k1 = self.lap(p, "KDA: input projections", k0);
                    let (pq, pk, pv, fa, ga, beta) = (pj.next().unwrap(), pj.next().unwrap(), pj.next().unwrap(), pj.next().unwrap(), pj.next().unwrap(), pj.next().unwrap());
                    if let Some(w) = wk {
                        for (dst, src) in w.x.iter().zip([&pq, &pk, &pv]) {
                            dst.copy_within(0, src, 0, t * kw * 4)?;
                        }
                    }
                    let conv = |pr: &DevBuf, w: Role, state: &DevBuf, sn: Option<&DevBuf>| -> Result<DevBuf> {
                        let out = p.arena.f32(t * kw)?;
                        o.conv_silu(pr, state, p.vec(l, w)?, &out, t, kw, g.kda_conv as usize, sn)?;
                        Ok(out)
                    };
                    let q = conv(&pq, Role::KdaQConv, &cstate[0], snap.map(|s| &s.1[0]))?;
                    let k = conv(&pk, Role::KdaKConv, &cstate[1], snap.map(|s| &s.1[1]))?;
                    let v = conv(&pv, Role::KdaVConv, &cstate[2], snap.map(|s| &s.1[2]))?;
                    tap(&format!("kda_q_conv-{l}"), &q)?;
                    tap(&format!("kda_k_conv-{l}"), &k)?;
                    tap(&format!("kda_v_conv-{l}"), &v)?;
                    o.l2_norm(&q, t * kh, kd, 1e-6)?;
                    o.l2_norm(&k, t * kh, kd, 1e-6)?;
                    let fbgb = p.kda_fbgb(l, &fa, &ga, t)?;
                    let (gate, g2pre) = match fbgb {
                        Some((a, b)) => (a, Some(b)),
                        None => (p.mm(l, Role::KdaFB, &fa, t)?, None),
                    };
                    o.kda_gate(&gate, p.vec(l, Role::KdaDtBias)?, p.vec(l, Role::KdaA)?, t, kh, kd, g.kda_gate_low as f32)?;
                    tap(&format!("kda_g1-{l}"), &gate)?;
                    o.exp(&gate, t * kh * kd)?; // the scan takes the decay factors themselves
                    o.sigmoid(&beta, t * kh)?;
                    tap(&format!("kda_beta-{l}"), &beta)?;
                    if let Some(w) = wk {
                        for (dst, src) in [(&w.q, &q), (&w.k, &k), (&w.v, &v), (&w.g, &gate)] {
                            dst.copy_within(0, src, 0, t * kw * 4)?;
                        }
                        w.beta.copy_within(0, &beta, 0, t * kh * 4)?;
                    }
                    let scan = p.arena.f32(t * kw)?;
                    let k2 = self.lap(p, "KDA: conv, norms, gates", k1);
                    o.kda_scan(&q, &k, &v, &gate, &beta, kstate, &scan, t, kh, kd, snap.map(|s| &s.0))?;
                    let k3 = self.lap(p, "KDA: scan", k2);
                    tap(&format!("kda_scan_out-{l}"), &scan)?;
                    let g2 = match g2pre {
                    Some(b) => b,
                    None => p.mm(l, Role::KdaGB, &ga, t)?,
                };
                    tap(&format!("kda_g2-{l}"), &g2)?;
                    let y = p.arena.f32(t * kw)?;
                    o.kda_out(&scan, &g2, p.vec(l, Role::KdaONorm)?, &y, t, kh, kd, eps)?;
                    let out = p.mm(l, Role::KdaOut, &y, t)?;
                    self.lap(p, "KDA: output gate + projection", k3);
                    tap(&format!("kda_out-{l}"), &out)?;
                    Ok(out)
                } else {
                    let LayerState::Mla { c: cache, idx } = &layers[l as usize] else { return Err(Error("layer state".into())) };
                    // a wide pass: the indexer ring before it (`rollback`)
                    if let Some(Wide::Mla(rb)) = wide.get(l as usize) {
                        rb.copy_within(0, &idx.ring, 0, idx.ring.len)?;
                    }
                    self.mla(p, l, normed, cache, idx, pos0, t, &mut *tap)
                }
            })?;
            self.timed(p, "hc post", || o.hc_post(&att, x, post, comb, x1, t, d))?;
            tap(&format!("hc_attn_post-{l}"), x1)?;

            // ---- feed-forward half
            self.timed(p, "hc pre", || hc_pre(Role::HcFfnFn, Role::HcFfnBase, Role::HcFfnScale, x1, Role::FfnNorm))?;
            tap(&format!("ffn_norm-{l}"), normed)?;
            let lim = g.swiglu_limit as f32;
            let ffn = if !g.is_moe(l) {
                self.timed(p, "dense FFN", || {
                    let mut pj = p.mm_many(l, &[Role::FfnGate, Role::FfnUp], normed, t)?.into_iter();
                    let (gt, up) = (pj.next().unwrap(), pj.next().unwrap());
                    o.swiglu_clamp(&gt, &up, &gt, t * g.ffn_dense as usize, lim)?;
                    p.mm(l, Role::FfnDown, &gt, t)
                })?
            } else {
                self.moe(p, l, t, normed, &mut *tap)?
            };
            tap(&format!("ffn_out-{l}"), &ffn)?;
            self.timed(p, "hc post", || o.hc_post(&ffn, x1, post, comb, x2, t, d))?;
            tap(&format!("l_out-{l}"), x2)?;
            ix = (ix + 2) % 3;
        }
        self.lap(p, "= layers' device span (not a section)", span);
        Ok(ring.swap_remove(ix))
    }

    /// The head after the last layer (`x`, on the last part), for the last `n_out` of the pass's `tokens`; the
    /// draft block's rows left for the next pass
    fn head(&self, mtp: &mut Option<MtpState>, x: &DevBuf, pos0: usize, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let g = &self.m.g;
        let (d, eps) = (g.n_embd as usize, g.rms_eps as f32);
        let t = tokens.len();
        let p = self.parts.last().unwrap();
        let o = &p.ops;
        let m_head = self.mark(p);
        p.arena.reset();
        let mean = p.arena.f32(t * d)?;
        o.hc_mean(x, &mean, t, d)?;
        if let Some(ms) = mtp {
            // the draft block reads these rows with the tokens that follow them: the streams' mean (ds4's form), or
            // with NS_MTP_HID=normed that after output_norm (what llama.cpp's glm5-next fork and vLLM feed)
            if mtp_hid_normed() {
                o.rms_norm(&mean, Some(p.vec(0, Role::OutputNorm)?), &ms.hid.view(0, t * d * 4)?, t, d, eps)?;
            } else {
                ms.hid.copy_within(0, &mean, 0, t * d * 4)?;
            }
            ms.rows = t;
            ms.slot0 = pos0;
            ms.next = tokens[1..].to_vec();
        }
        let last = mean.view((t - n_out) * d * 4, n_out * d * 4)?;
        let out = p.arena.f32(n_out * d)?;
        o.rms_norm(&last, Some(p.vec(0, Role::OutputNorm)?), &out, n_out, d, eps)?;
        tap("result_norm", &out)?;
        let logits = p.mm(0, Role::Output, &out, n_out)?;
        tap("result_output", &logits)?;
        self.lap(p, "head", m_head);
        // profiling: the logits' read-back alone, on the host (the GPU synced first) - what an argmax on the card would save
        let th = self.prof.as_ref().and_then(|_| o.gpu.sync().ok()).map(|_| Instant::now());
        let v = logits.to_f32()?;
        if let (Some(th), Some(pr)) = (th, self.prof.as_ref()) {
            let mut m = pr.lock().unwrap();
            let x = m.entry("~ head logits read-back (host, synced)").or_insert((0.0, 0));
            x.0 += th.elapsed().as_secs_f64();
            x.1 += 1;
        }
        let vocab = g.n_vocab as usize;
        Ok(v.chunks(vocab).map(|c| c.to_vec()).collect())
    }

    /// MLA for a batch's rows (one a session): the projections, the absorbed queries, the values' and the output
    /// projections once for all rows; each session's cache write, indexer and attention on its own row. Every row as
    /// `mla` computes it for a one-token pass (the decode-width products are per row either way).
    fn mla_batch(&self, p: &Part, l: u64, normed: &DevBuf, per: &[(&DevBuf, &Idx, usize)], tap: Tap) -> Result<DevBuf> {
        let g = &self.m.g;
        let o = &p.ops;
        let t = per.len();
        let eps = g.rms_eps as f32;
        let (nh, hd, lat, ql) = (g.n_head as usize, g.head_dim as usize, g.kv_lora as usize, g.q_lora as usize);
        let t_proj = self.mark(p);
        let mut pj = p.mm_many(l, &[Role::MlaQA, Role::MlaKvA], normed, t)?.into_iter();
        let (qa, kv) = (pj.next().unwrap(), pj.next().unwrap());
        let qr = p.arena.f32(t * ql)?;
        o.rms_norm(&qa, Some(p.vec(l, Role::MlaQANorm)?), &qr, t, ql, eps)?;
        let q = p.mm(l, Role::MlaQB, &qr, t)?;
        let c = p.arena.f32(t * lat)?;
        o.rms_norm(&kv, Some(p.vec(l, Role::MlaKvANorm)?), &c, t, lat, eps)?;
        for (b, (cache, _, pos)) in per.iter().enumerate() {
            put_latents(p, l, &c.view(b * lat * 4, lat * 4)?, cache, *pos, 1, lat)?;
        }
        let t_abs = self.lap(p, "MLA: projections", t_proj);
        let kb = p.vec(l, Role::MlaKB)?;
        let qt = p.arena.f32(t * nh * lat)?;
        for r in 0..t {
            o.gemm_batch(nh, 1, lat, hd, (&q, r * nh * hd, hd, hd), (kb, 0, lat * hd), (&qt, r * nh * lat, lat, lat), false)?;
        }
        let t_idx = self.lap(p, "MLA: absorbed queries", t_abs);
        let u = p.arena.f32(t * nh * lat)?;
        let kp = (g.idx_top_k / g.idx_pool) as usize;
        let scale = 1.0 / (hd as f32).sqrt();
        let capture = self.capture.lock().unwrap().is_some();
        for (b, (cache, idx, pos)) in per.iter().enumerate() {
            let nb = normed.view(b * g.n_embd as usize * 4, g.n_embd as usize * 4)?;
            let qb = qr.view(b * ql * 4, ql * 4)?;
            let sel = self.select(p, l, &nb, &qb, idx, *pos, 1, &mut *tap)?;
            let qtb = qt.view(b * nh * lat * 4, nh * lat * 4)?;
            if capture {
                self.capture_layer(p, l, cache, &qtb, sel.as_ref(), *pos)?;
            }
            attend(p, l, &qtb, cache, &u.view(b * nh * lat * 4, nh * lat * 4)?, 1, nh, lat, *pos, scale, sel.as_ref().map(|(a, b)| (a, b)), kp)?;
        }
        let t_vb = self.lap(p, "MLA: attention", t_idx);
        let vb = p.vec(l, Role::MlaVB)?;
        let oh = p.arena.f32(t * nh * hd)?;
        for r in 0..t {
            o.gemm_batch(nh, 1, hd, lat, (&u, r * nh * lat, lat, lat), (vb, 0, hd * lat), (&oh, r * nh * hd, hd, hd), false)?;
        }
        let t_out = self.lap(p, "MLA: values (v_b)", t_vb);
        let out = p.mm(l, Role::MlaOut, &oh, t)?;
        self.lap(p, "MLA: output projection", t_out);
        Ok(out)
    }

    /// The decode requests per expert since load blended into the profile at `path` (old weights halved: it follows
    /// recent use) and written there - the next load fills VRAM with the most used first (NS_EXPERT_PROFILE)
    pub fn save_expert_profile(&self, path: &std::path::Path) -> std::io::Result<usize> {
        let mut prof: HashMap<(u64, u64), f64> = read_profile(path).unwrap_or_default();
        for v in prof.values_mut() {
            *v *= 0.5;
        }
        let mut n = 0;
        for p in &self.parts {
            let c = p.experts.lock().unwrap();
            for (k, u) in &c.usage {
                *prof.entry(*k).or_insert(0.0) += *u as f64;
                n += 1;
            }
        }
        if n == 0 {
            return Ok(0); // nothing decoded: the profile stays as it was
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

    /// Keeps each GPU's big arena out of the expert store (`on`) while a prompt is read in groups between other
    /// requests' decode steps: lent and reclaimed at every switch, its ~380 expert slots were copied out and refilled
    /// each time (a chat beside a 256K prompt decoded at 2.9 tok/s)
    pub fn hold_arena(&self, on: bool) {
        for p in &self.parts {
            p.hold.store(on, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Starts (or stops) capturing attention: each one-token pass from now adds, per MLA layer, its heads' mean
    /// attention over the positions it reads (`take_attention`). For LogProbChain - a few small reads a layer.
    pub fn capture_attention(&self, on: bool) {
        *self.capture.lock().unwrap() = on.then(|| (Vec::new(), 0));
    }

    /// The attention captured since the last take: per position, the mean over the heads and the MLA layers of the
    /// softmax weight the last one-token pass's query gave it (sums to 1); None when no layer captured
    pub fn take_attention(&self) -> Option<Vec<f32>> {
        let mut c = self.capture.lock().unwrap();
        let (w, n) = c.as_mut()?;
        if *n == 0 {
            return None;
        }
        let out = w.iter().map(|x| x / *n as f32).collect();
        *w = Vec::new();
        *n = 0;
        Some(out)
    }

    /// One MLA layer's attention for a one-token pass, scored as the prompt path does (the cells gathered, q~ . c per
    /// head, the masked softmax), its heads' mean added to the capture per position
    fn capture_layer(&self, p: &Part, l: u64, cache: &DevBuf, qt: &DevBuf, sel: Option<&(DevBuf, DevBuf)>, pos0: usize) -> Result<()> {
        let g = &self.m.g;
        let o = &p.ops;
        let (nh, hd, lat) = (g.n_head as usize, g.head_dim as usize, g.kv_lora as usize);
        let kp = (g.idx_top_k / g.idx_pool) as usize;
        let nc = if sel.is_some() { 4 * kp + 3 } else { pos0 + 1 }.next_multiple_of(64);
        let idx = p.arena.bytes(nc * 4)?;
        let cnt = p.arena.bytes(4)?;
        o.mla_cells(sel.map(|(a, b)| (a, b)), 1, kp, pos0, &idx, &cnt, nc)?;
        let gh = p.arena.bytes(nc * lat * 2)?;
        gather_lat(p, l, cache, &idx, &gh, nc, lat)?;
        let qh = p.arena.bytes(nh * lat * 2)?;
        o.to_f16(qt, &qh, nh * lat)?;
        let sb = p.arena.f32(nh * nc)?;
        o.gemm_batch_h(1, true, nh, nc, lat, (&qh, 0, lat, nh * lat), (&gh, 0, lat, nc * lat), (&sb, 0, nc, nh * nc))?;
        o.softmax_masked(&sb, 1, nh, nc, &cnt, 1.0 / (hd as f32).sqrt())?;
        let probs = sb.to_f32()?;
        let mut ib = vec![0u8; nc * 4];
        idx.read(0, &mut ib)?;
        let mut cb = [0u8; 4];
        cnt.read(0, &mut cb)?;
        let n = (i32::from_le_bytes(cb).max(0) as usize).min(nc);
        let mut c = self.capture.lock().unwrap();
        let Some((w, layers)) = c.as_mut() else { return Ok(()) };
        if w.len() < pos0 + 1 {
            w.resize(pos0 + 1, 0.0);
        }
        for i in 0..n {
            let pos = i32::from_le_bytes([ib[4 * i], ib[4 * i + 1], ib[4 * i + 2], ib[4 * i + 3]]) as usize;
            let m: f32 = (0..nh).map(|h| probs[h * nc + i]).sum::<f32>() / nh as f32;
            if pos < w.len() {
                w[pos] += m;
            }
        }
        *layers += 1;
        Ok(())
    }

    /// One decode step of several conversations at once: `tokens[b]` the next token of `sess[b]`, the logits after
    /// it per session. A row per session through every layer: what treats rows alike (the norms, the products at
    /// decode width, the router and the experts, the head) runs once for all of them - the weights read once - and
    /// what holds a conversation's state (KDA's convolution and scan, MLA with its cache and indexer) per session on
    /// its row. Each row comes out as that session's own one-token pass would (`nextsycl batch-check`). The draft
    /// block is left out: a session's draft cache misses these positions (its next drafts are then guesses; exact
    /// acceptance keeps the output the same).
    pub fn forward_batch(&self, sess: &mut [&mut Session], tokens: &[u32], tap: Tap) -> Result<Vec<Vec<f32>>> {
        let g = &self.m.g;
        let t = tokens.len();
        if t == 0 || t != sess.len() || t > MMVQ_COLS {
            return Err(Error(format!("forward_batch: {t} tokens for {} sessions (1..={MMVQ_COLS})", sess.len())));
        }
        if let Some(s) = sess.iter().find(|s| s.pos + 1 > s.max_ctx) {
            return Err(Error(format!("the context is {} tokens; no more fit", s.max_ctx)));
        }
        for p in &self.parts {
            p.arena_for(t)?;
        }
        let (d, eps) = (g.n_embd as usize, g.rms_eps as f32);
        let kw = (g.kda_heads * g.kda_dim) as usize;
        let (kh, kd) = (g.kda_heads as usize, g.kda_dim as usize);
        let p0 = &self.parts[0];
        let x0 = self.embed(p0, tokens)?;
        let e0 = x0.to_f32()?;
        let mut xs = vec![0f32; t * 4 * d];
        for ti in 0..t {
            for s in 0..4 {
                xs[(ti * 4 + s) * d..(ti * 4 + s + 1) * d].copy_from_slice(&e0[ti * d..(ti + 1) * d]);
            }
        }
        let x_init = DevBuf::from_f32(&p0.ops.gpu, &xs)?;
        let mut staging = vec![0u8; t * 4 * d * 4];
        let mut cur = usize::MAX;
        let mut ring: Vec<DevBuf> = Vec::new();
        let mut ix = 0usize;
        let mut ws: Option<[DevBuf; 6]> = None;
        let row = |b: &DevBuf, i: usize, w: usize| b.view(i * w * 4, w * 4);
        for l in 0..g.n_layer {
            let pi = self.owner[l as usize];
            let p = &self.parts[pi];
            let o = &p.ops;
            let gpu = &o.gpu;
            if pi != cur {
                let next: Vec<DevBuf> = (0..3).map(|_| DevBuf::f32(gpu, t * 4 * d)).collect::<Result<_>>()?;
                if cur == usize::MAX {
                    next[0].copy_within(0, &x_init, 0, t * 4 * d * 4)?;
                } else {
                    self.timed(p, "GPU to GPU", || next[0].copy_from_peer(&ring[ix], &mut staging))?;
                }
                ring = next;
                ix = 0;
                ws = Some([DevBuf::f32(gpu, t * 4 * d)?, DevBuf::f32(gpu, t * d)?, DevBuf::f32(gpu, t * d)?, DevBuf::f32(gpu, t * 4)?, DevBuf::f32(gpu, t * 16)?,
                           DevBuf::f32(gpu, t * 4)?]);
                vram_trace(gpu, t);
                cur = pi;
            }
            p.arena.reset();
            let x = &ring[ix];
            let (x1, x2) = (&ring[(ix + 1) % 3], &ring[(ix + 2) % 3]);
            let [flat, h, normed, post, comb, pre] = ws.as_ref().unwrap();
            let hc_pre = |fn_: Role, base: Role, scale: Role, x: &DevBuf, norm: Role| -> Result<()> {
                let w = p.mat(l, fn_)?;
                if w.f32 && w.rows == 24 && std::env::var("NS_HC_FUSED").map_or(true, |v| v != "0") {
                    return o.hc_pre_fused(x, &w.buf, p.vec(l, scale)?, p.vec(l, base)?, p.vec(l, norm)?, h, post, comb, pre, normed,
                                          &p.arena.f32(t * 32 * 25)?, t, d, eps, g.hc_eps as f32, g.hc_iters as u32);
                }
                let mixes = p.arena.f32(t * 24)?;
                if w.f32 && w.rows == 24 {
                    o.hc_mix(x, &w.buf, &mixes, &p.arena.f32(t * 32 * 25)?, t, 4 * d, eps)?;
                } else {
                    o.rms_norm(x, None, flat, t, 4 * d, eps)?;
                    p.matmul(w, t, (flat, 0, w.cols), (&mixes, 0, w.rows), false)?;
                }
                o.hc_pre(&mixes, p.vec(l, scale)?, p.vec(l, base)?, x, h, post, comb, pre, t, d, g.hc_eps as f32, g.hc_iters as u32)?;
                o.rms_norm(h, Some(p.vec(l, norm)?), normed, t, d, eps)
            };

            // ---- attention half
            self.timed(p, "hc pre", || hc_pre(Role::HcAttnFn, Role::HcAttnBase, Role::HcAttnScale, x, Role::AttnNorm))?;
            let att = self.timed(p, if g.is_mla(l) { "MLA" } else { "KDA" }, || -> Result<DevBuf> {
                if g.is_mla(l) {
                    let mut per: Vec<(&DevBuf, &Idx, usize)> = Vec::with_capacity(t);
                    for s in sess.iter() {
                        let LayerState::Mla { c: cache, idx } = &s.layers[l as usize] else { return Err(Error("layer state".into())) };
                        per.push((cache, idx, s.pos));
                    }
                    return self.mla_batch(p, l, normed, &per, &mut *tap);
                }
                let mut pj = p.kda_inproj(l, normed, t)?.into_iter();
                let (pq, pk, pv, fa, ga, beta) = (pj.next().unwrap(), pj.next().unwrap(), pj.next().unwrap(), pj.next().unwrap(), pj.next().unwrap(), pj.next().unwrap());
                let (q, k, v) = (p.arena.f32(t * kw)?, p.arena.f32(t * kw)?, p.arena.f32(t * kw)?);
                // the short convolutions: each session's row against its own last inputs
                for (b, s) in sess.iter().enumerate() {
                    let LayerState::Kda { conv: cstate, .. } = &s.layers[l as usize] else { return Err(Error("layer state".into())) };
                    for (pr, w, st, out) in [(&pq, Role::KdaQConv, &cstate[0], &q), (&pk, Role::KdaKConv, &cstate[1], &k), (&pv, Role::KdaVConv, &cstate[2], &v)] {
                        o.conv_silu(&row(pr, b, kw)?, st, p.vec(l, w)?, &row(out, b, kw)?, 1, kw, g.kda_conv as usize, None)?;
                    }
                }
                o.l2_norm(&q, t * kh, kd, 1e-6)?;
                o.l2_norm(&k, t * kh, kd, 1e-6)?;
                let fbgb = p.kda_fbgb(l, &fa, &ga, t)?;
                    let (gate, g2pre) = match fbgb {
                        Some((a, b)) => (a, Some(b)),
                        None => (p.mm(l, Role::KdaFB, &fa, t)?, None),
                    };
                o.kda_gate(&gate, p.vec(l, Role::KdaDtBias)?, p.vec(l, Role::KdaA)?, t, kh, kd, g.kda_gate_low as f32)?;
                o.exp(&gate, t * kh * kd)?;
                o.sigmoid(&beta, t * kh)?;
                let scan = p.arena.f32(t * kw)?;
                // the recurrence: each session's state, its row
                for (b, s) in sess.iter().enumerate() {
                    let LayerState::Kda { s: kstate, .. } = &s.layers[l as usize] else { return Err(Error("layer state".into())) };
                    o.kda_scan(&row(&q, b, kw)?, &row(&k, b, kw)?, &row(&v, b, kw)?, &row(&gate, b, kw)?, &row(&beta, b, kh)?, kstate,
                               &row(&scan, b, kw)?, 1, kh, kd, None)?;
                }
                let g2 = match g2pre {
                    Some(b) => b,
                    None => p.mm(l, Role::KdaGB, &ga, t)?,
                };
                let y = p.arena.f32(t * kw)?;
                o.kda_out(&scan, &g2, p.vec(l, Role::KdaONorm)?, &y, t, kh, kd, eps)?;
                p.mm(l, Role::KdaOut, &y, t)
            })?;
            o.hc_post(&att, x, post, comb, x1, t, d)?;

            // ---- feed-forward half (rows alike)
            self.timed(p, "hc pre", || hc_pre(Role::HcFfnFn, Role::HcFfnBase, Role::HcFfnScale, x1, Role::FfnNorm))?;
            let lim = g.swiglu_limit as f32;
            let ffn = if !g.is_moe(l) {
                self.timed(p, "dense FFN", || {
                    let mut pj = p.mm_many(l, &[Role::FfnGate, Role::FfnUp], normed, t)?.into_iter();
                    let (gt, up) = (pj.next().unwrap(), pj.next().unwrap());
                    o.swiglu_clamp(&gt, &up, &gt, t * g.ffn_dense as usize, lim)?;
                    p.mm(l, Role::FfnDown, &gt, t)
                })?
            } else {
                self.moe(p, l, t, normed, &mut *tap)?
            };
            o.hc_post(&ffn, x1, post, comb, x2, t, d)?;
            ix = (ix + 2) % 3;
        }

        // the head, every row
        let p = self.parts.last().unwrap();
        let o = &p.ops;
        p.arena.reset();
        let x = &ring[ix];
        let mean = p.arena.f32(t * d)?;
        o.hc_mean(x, &mean, t, d)?;
        let out = p.arena.f32(t * d)?;
        o.rms_norm(&mean, Some(p.vec(0, Role::OutputNorm)?), &out, t, d, eps)?;
        let logits = p.mm(0, Role::Output, &out, t)?;
        for s in sess.iter_mut() {
            s.pos += 1;
            s.snapped = None;
            if let Some(ms) = &mut s.mtp {
                ms.rows = 0; // the draft block skips these positions (see above)
                ms.next.clear();
            }
        }
        let v = logits.to_f32()?;
        let vocab = g.n_vocab as usize;
        Ok(v.chunks(vocab).map(|c| c.to_vec()).collect())
    }

    /// Keeps only the first `keep` tokens of the last forward pass (a verify pass of 2..=MAX_VERIFY): the KDA
    /// states back to their snapshots after row `keep - 1`, the position back, the draft block's rows cut. The MLA
    /// caches need nothing: the position bounds what is read, later rows overwrite the rest.
    pub fn rollback(&self, sess: &mut Session, keep: usize) -> Result<()> {
        let (pos0, t) = sess.snapped.take().ok_or("rollback: the last pass kept no snapshots")?;
        if keep == 0 || keep >= t {
            return Err(Error(format!("rollback: keep {keep} of {t} rows")));
        }
        let g = &self.m.g;
        let sz = (g.kda_heads * g.kda_dim * g.kda_dim) as usize * 4;
        let cw = (g.kda_conv as usize - 1) * (g.kda_heads * g.kda_dim) as usize * 4;
        if t > max_drafts() + 1 {
            self.rollback_wide(sess, pos0, t, keep)?;
        } else {
            for l in &sess.layers {
                if let LayerState::Kda { s, conv, snap: Some(sn) } = l {
                    let (ss, sc) = &**sn;
                    s.copy_within(0, ss, (keep - 1) * sz, sz)?;
                    for (c, scn) in conv.iter().zip(sc) {
                        c.copy_within(0, scn, (keep - 1) * cw, cw)?;
                    }
                }
            }
        }
        sess.pos = pos0 + keep;
        if let Some(ms) = &mut sess.mtp {
            ms.rows = keep;
            ms.next.truncate(keep - 1);
        }
        Ok(())
    }

    /// A wide pass (of `t` rows at `pos0`, copy drafts) rolled back to its first `keep` rows: each KDA layer's state from
    /// before the pass scanned over the kept rows again (the pass's kernel and inputs: the state after row keep - 1 the
    /// pass's, bit for bit), its convolutions' last inputs from the inputs before the pass and the kept rows; each MLA
    /// layer's indexer ring slots of the positions before the pass put back (a later row's key took their slot)
    fn rollback_wide(&self, sess: &Session, pos0: usize, t: usize, keep: usize) -> Result<()> {
        let g = &self.m.g;
        let (kh, kd) = (g.kda_heads as usize, g.kda_dim as usize);
        let kw = kh * kd;
        let (sz, nc) = (kh * kd * kd * 4, g.kda_conv as usize - 1);
        let row = kw * 4;
        let idw = 2 * g.idx_dim as usize * 4;
        if sess.wide.len() != sess.layers.len() || keep >= t {
            return Err(Error("rollback: no room for a wide pass".into()));
        }
        for (l, (ls, w)) in sess.layers.iter().zip(&sess.wide).enumerate() {
            let p = &self.parts[self.owner[l]];
            match (ls, w) {
                (LayerState::Kda { s, conv, snap: Some(sn) }, Wide::Kda(w)) => {
                    let (ss, sc) = &**sn;
                    s.copy_within(0, ss, 0, sz)?;
                    p.arena.reset();
                    let out = p.arena.f32(keep * kw)?;
                    p.ops.kda_scan(&w.q, &w.k, &w.v, &w.g, &w.beta, s, &out, keep, kh, kd, None)?;
                    // the last nc inputs after row keep - 1: input i (relative to the pass's first row) for i >= 0, the
                    // inputs before the pass (the snapshot slot's nc rows, oldest first) before
                    for (c, (s0, x)) in conv.iter().zip(sc.iter().zip(&w.x)) {
                        for j in 0..nc {
                            let src = keep as i64 - nc as i64 + j as i64;
                            if src >= 0 {
                                c.copy_within(j * row, x, src as usize * row, row)?;
                            } else {
                                c.copy_within(j * row, s0, (nc as i64 + src) as usize * row, row)?;
                            }
                        }
                    }
                }
                (LayerState::Mla { idx, .. }, Wide::Mla(rb)) => {
                    for q in (pos0 + keep).saturating_sub(8)..pos0 {
                        idx.ring.copy_within((q % 8) * idw, rb, (q % 8) * idw, idw)?;
                    }
                }
                _ => return Err(Error("rollback: a layer without its wide room".into())),
            }
        }
        Ok(())
    }

    /// The draft block's logits from its head-normed row `hn` (1 row): the whole head, or (`part`) its rows of the
    /// part with -inf elsewhere
    fn draft_head(&self, p: &Part, hn: &DevBuf, part: bool) -> Result<Vec<f32>> {
        let w = p.mat(0, Role::Output)?;
        let Some((nl, sp)) = self.mtp_part.filter(|_| part) else { return p.mm(0, Role::Output, hn, 1)?.to_f32() };
        let rb = w.row_bytes();
        let n2 = w.rows - sp;
        let y = p.arena.f32(nl + n2)?;
        let sub = |r0: usize, n: usize| -> Result<Mat> { Ok(Mat { buf: w.buf.view(r0 * rb, n * rb)?, ty: w.ty, rows: n, cols: w.cols, f32: w.f32 }) };
        p.matmul(&sub(0, nl)?, 1, (hn, 0, w.cols), (&y, 0, nl), false)?;
        if n2 > 0 {
            let y2 = p.arena.f32(n2)?;
            p.matmul(&sub(sp, n2)?, 1, (hn, 0, w.cols), (&y2, 0, n2), false)?;
            y.copy_within(nl * 4, &y2, 0, n2 * 4)?;
        }
        let v = y.to_f32()?;
        let mut out = vec![f32::NEG_INFINITY; w.rows];
        out[..nl].copy_from_slice(&v[..nl]);
        out[sp..].copy_from_slice(&v[nl..]);
        Ok(out)
    }

    /// Whether this decoder's drafts take the head's part: it is set, and at most 10% of the committed tokens are outside it
    fn use_part(&self, dec: &Decoder) -> bool {
        self.mtp_part.is_some() && dec.seen[1] as f64 <= 0.1 * dec.seen[0] as f64
    }

    /// The draft block over the rows the last forward pass left it, each with the token that follows it (`next`
    /// for the last row): their slots of its cache written; with `head`, the draft logits after the last row.
    fn mtp_run(&self, mtp: &mut Option<MtpState>, next: u32, head: bool, part: bool, tap: Tap) -> Result<Option<Vec<f32>>> {
        let (Some(ml), Some(ms)) = (self.mtp, mtp.as_mut()) else { return Ok(None) };
        if ms.rows == 0 {
            return Ok(None);
        }
        let g = &self.m.g;
        let (n, d, eps) = (ms.rows, g.n_embd as usize, g.rms_eps as f32);
        let mut toks = std::mem::take(&mut ms.next);
        toks.push(next);
        let (slot0, rows) = (ms.slot0, n);
        ms.rows = 0;
        let p = self.parts.last().unwrap();
        let o = &p.ops;
        let r = self.timed(p, "MTP draft", || -> Result<Option<Vec<f32>>> {
            p.arena.reset();
            let emb = self.embed(p, &toks)?;
            let en = p.arena.f32(n * d)?;
            o.rms_norm(&emb, Some(p.vec(ml, Role::MtpENorm)?), &en, n, d, eps)?;
            let hn = p.arena.f32(n * d)?;
            o.rms_norm(&ms.hid, Some(p.vec(ml, Role::MtpHNorm)?), &hn, n, d, eps)?;
            // eh_proj . concat(en, hn) = W_e . en + W_h . hn
            let [we, wh] = p.eh.as_ref().ok_or("the MTP block's eh_proj is not loaded")?;
            let cur = p.arena.f32(n * d)?;
            p.matmul(we, n, (&en, 0, d), (&cur, 0, d), false)?;
            p.matmul(wh, n, (&hn, 0, d), (&cur, 0, d), true)?;
            tap("mtp_eh", &cur)?;
            let an = p.arena.f32(n * d)?;
            o.rms_norm(&cur, Some(p.vec(ml, Role::AttnNorm)?), &an, n, d, eps)?;
            let att = self.mla(p, ml, &an, &ms.cache, &ms.idx, slot0, rows, &mut *tap)?;
            // no head: the cache rows (written by the attention) are all a later draft reads - the FFN half is not
            // needed (NS_MTP_CACHE_ONLY=0 runs it anyway)
            if !head && mtp_cache_only() {
                return Ok(None);
            }
            o.add(&cur, &att, n * d)?;
            let fnm = p.arena.f32(n * d)?;
            o.rms_norm(&cur, Some(p.vec(ml, Role::FfnNorm)?), &fnm, n, d, eps)?;
            let y = self.moe(p, ml, n, &fnm, &mut *tap)?;
            o.add(&y, &cur, n * d)?;
            tap("mtp_out", &y)?;
            if !head {
                return Ok(None);
            }
            let last = y.view((n - 1) * d * 4, d * 4)?;
            ms.chain.copy_within(0, &last, 0, d * 4)?;
            ms.chain_pos = Some(slot0 + rows);
            let hn2 = p.arena.f32(d)?;
            o.rms_norm(&last, Some(p.vec(ml, Role::MtpHeadNorm)?), &hn2, 1, d, eps)?;
            Ok(Some(self.draft_head(p, &hn2, part)?))
        })?;
        Ok(r)
    }

    /// Generation from a prompt `feed` returned `logits` for; `mtp`: draft with the MTP block (when loaded).
    pub fn decoder(&self, logits: Vec<f32>, mtp: bool) -> Decoder {
        Decoder { logits, next: None, look: None, ng_drafted: 0, ng_accepted: 0, draft: None, draft_q: None, more: Vec::new(), seen: [0; 2], mtp: mtp && self.mtp.is_some(), drafted: 0, accepted: 0,
                  echo: None, copy: None, planned: false, chain: Vec::new(), plan: crate::copy::Plan::default() }
    }

    /// A decoder whose last committed token `next` is not fed yet (one handed over by `Decoder::pending`, or a batch
    /// step's): its first step feeds it
    pub fn decoder_after(&self, next: u32, mtp: bool) -> Decoder {
        Decoder { next: Some(next), ..self.decoder(Vec::new(), mtp) }
    }

    /// The next committed token(s): one, or two when a draft is accepted. `sample` draws a token from logits. With
    /// MTP a draft is accepted exactly when the token drawn for its position is the draft itself, so what is
    /// committed is distributed as plain sampling would be.
    pub fn step(&self, sess: &mut Session, dec: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let fits = |k: usize| sess.pos + k <= sess.max_ctx;
        // copy drafts (NS_GLM_ECHO): the chain planned at the last step's end (the draft block then made no draft), else now
        if !dec.planned && dec.next.is_some() {
            dec.copy = self.plan_copy(sess, dec);
        }
        dec.planned = false;
        let copy = dec.copy.take().filter(|c| !c.is_empty() && fits(1 + c.len()));
        let step0 = std::time::Instant::now();
        let (p0, chain, fed) = (sess.pos, std::mem::take(&mut dec.chain), dec.next.is_some());
        // prompt lookup: the tokens that followed the last 3 where they occurred before, ahead of the draft block's
        let ng: Vec<u32> = match (&dec.look, dec.next) {
            (Some(l), Some(_)) if dec.mtp && copy.is_none() => {
                // the history holds what is committed; the token not fed yet is its last
                let mut v = l.propose(ngram_k());
                v.truncate(sess.max_ctx.saturating_sub(sess.pos + 1));
                v
            }
            _ => Vec::new(),
        };
        // NS_MTP_GATE: the main model's top-1 probability on the row that gave the last committed token (1: not known)
        let gate = mtp_gate();
        let mut pl = 1f32;
        // the step's verify pass rows (the planner's measurements)
        let rows_n = match (&copy, dec.next, dec.draft) {
            (Some(c), Some(_), _) => c.len() + 1,
            (None, Some(_), _) if ng.len() >= 2 => ng.len() + 1,
            (None, Some(_), Some(_)) if dec.mtp && fits(2 + dec.more.len()) => 2 + dec.more.len(),
            _ => 1,
        };
        let (out, tail) = if let (Some(x), Some(c)) = (dec.next, copy.as_ref()) {
            // [token, copy chain...] in one pass: each guess kept while the token drawn for its row is the guess
            let mut toks = vec![x];
            toks.extend_from_slice(c);
            let rows = self.forward_rows(sess, &toks, toks.len(), &mut *tap)?;
            let mut out = Vec::with_capacity(toks.len());
            for (i, r) in rows.iter().enumerate() {
                let y = smp.sample(r);
                out.push(y);
                if i < c.len() {
                    dec.drafted += 1;
                    if y == c[i] {
                        dec.accepted += 1;
                        continue;
                    }
                }
                break;
            }
            if out.len() < toks.len() {
                self.rollback(sess, out.len())?;
            }
            if gate > 0.0 {
                pl = top_p(&rows[out.len() - 1]).1;
            }
            {
                let mut n = self.echo_count.lock().unwrap();
                n.0 += 1;
                n.1 += c.len() as u64;
                n.2 += (out.len() - 1).min(c.len()) as u64;
            }
            let tail = *out.last().unwrap();
            (out, tail)
        } else if let (Some(x), true) = (dec.next, ng.len() >= 2) {
            // [token, drafts...] verified in one pass: the longest prefix the sampled tokens match is committed
            let mut toks = vec![x];
            toks.extend_from_slice(&ng);
            let rows = self.forward_rows(sess, &toks, toks.len(), &mut *tap)?;
            let mut out = Vec::with_capacity(toks.len());
            for (i, r) in rows.iter().enumerate() {
                let y = smp.sample(r);
                out.push(y);
                if i < ng.len() {
                    dec.ng_drafted += 1;
                    if y == ng[i] {
                        dec.ng_accepted += 1;
                        continue;
                    }
                }
                break;
            }
            if out.len() < toks.len() {
                self.rollback(sess, out.len())?;
            }
            let tail = *out.last().unwrap();
            (out, tail)
        } else {
        match (dec.next, dec.draft, dec.more.is_empty()) {
            (Some(x), Some(d), false) if dec.mtp && fits(2 + dec.more.len()) => {
                // [token, draft, more...] verified in one pass: the longest prefix the sampled tokens match is committed
                let mut toks = vec![x, d];
                toks.extend_from_slice(&dec.more);
                let rows = self.forward_rows(sess, &toks, toks.len(), &mut *tap)?;
                let mut out = Vec::with_capacity(toks.len());
                for (i, r) in rows.iter().enumerate() {
                    let y = smp.sample(r);
                    out.push(y);
                    if i + 1 < toks.len() {
                        dec.drafted += 1;
                        if y == toks[i + 1] {
                            dec.accepted += 1;
                            continue;
                        }
                    }
                    break;
                }
                if out.len() < toks.len() {
                    self.rollback(sess, out.len())?;
                }
                if gate > 0.0 {
                    pl = top_p(&rows[out.len() - 1]).1;
                }
                let tail = *out.last().unwrap();
                (out, tail)
            }
            (Some(x), Some(d), _) if dec.mtp && fits(2) && dec.draft_q.is_some() => {
                // speculative sampling: the draft d ~ q kept with min(1, p(d) / q(d)), else a token from max(0, p - q)
                let q = dec.draft_q.take().unwrap();
                let rows = self.forward_rows(sess, &[x, d], 2, &mut *tap)?;
                dec.drafted += 1;
                let p = smp.dist(&rows[0]).unwrap_or_default();
                let pd = p.iter().find(|e| e.0 == d).map_or(0.0, |e| e.1);
                let qd = q.iter().find(|e| e.0 == d).map_or(0.0, |e| e.1).max(1e-30);
                if smp.uniform() < (pd / qd).min(1.0) {
                    dec.accepted += 1;
                    smp.record(&rows[0], d);
                    let y1 = smp.sample(&rows[1]);
                    (vec![d, y1], y1)
                } else {
                    let qm: HashMap<u32, f32> = q.iter().copied().collect();
                    let resid: Vec<(u32, f32)> = p.iter().map(|&(t, w)| (t, (w - qm.get(&t).copied().unwrap_or(0.0)).max(0.0))).filter(|e| e.1 > 0.0).collect();
                    let y0 = if resid.is_empty() { draw_from(&p, smp.uniform()) } else { draw_from(&resid, smp.uniform()) };
                    smp.record(&rows[0], y0);
                    self.rollback(sess, 1)?;
                    (vec![y0], y0)
                }
            }
            (Some(x), Some(d), _) if dec.mtp && fits(2) => {
                let rows = self.forward_rows(sess, &[x, d], 2, &mut *tap)?;
                let y0 = smp.sample(&rows[0]);
                dec.drafted += 1;
                if y0 == d {
                    dec.accepted += 1;
                    let y1 = smp.sample(&rows[1]);
                    if gate > 0.0 {
                        pl = top_p(&rows[1]).1;
                    }
                    (vec![d, y1], y1)
                } else {
                    self.rollback(sess, 1)?;
                    if gate > 0.0 {
                        pl = top_p(&rows[0]).1;
                    }
                    (vec![y0], y0)
                }
            }
            _ => {
                if let Some(x) = dec.next.take() {
                    dec.logits = self.forward(sess, &[x], &mut *tap)?;
                }
                let y = smp.sample(&dec.logits);
                if gate > 0.0 && dec.mtp {
                    pl = top_p(&dec.logits).1;
                }
                (vec![y], y)
            }
        }
        };
        if let Some(l) = &mut dec.look {
            for &t in &out {
                l.push(t);
            }
        }
        // the planner's measurements (the step's pass) and the echo's record: this step's chain against what it committed;
        // then the next step's plan, before the draft block drafts for it (a copy chain goes instead of its draft)
        let ms = step0.elapsed().as_secs_f64() * 1e3;
        if let Some(ec) = dec.echo.as_mut() {
            ec.extend(&out);
        }
        if dec.echo.is_some() {
            if fed {
                dec.plan.record(&chain, &out);
                dec.plan.note(copy.is_some(), rows_n, out.len(), ms);
                if let Some(f) = &self.steplog {
                    use std::io::Write;
                    let _ = writeln!(f.lock().unwrap(), "{p0} {} rows={rows_n} kept={} ms={ms:.2} trust={:.2}", if copy.is_some() { "copy" } else if rows_n > 1 { "mtp" } else { "plain" },
                                     out.len(), dec.plan.trust());
                }
            }
            dec.copy = self.plan_copy(sess, dec);
            dec.planned = true;
        }
        let draft0 = std::time::Instant::now();
        if let Some((nl, sp)) = self.mtp_part {
            dec.seen[0] += out.len() as u64;
            dec.seen[1] += out.iter().filter(|&&t| (t as usize) >= nl && (t as usize) < sp).count() as u64;
        }
        let part = self.use_part(dec);
        let (pmin, qmin) = mtp_stop();
        let mut prod = 1f32;
        let mut keep = |pr: f32| -> bool {
            prod *= 0.25 + 0.75 * pr;
            pr >= pmin && prod >= qmin
        };
        let stop = pmin > 0.0 || qmin > 0.0;
        // the next draft: sampled from the draft block's distribution when the sampler gives one (and one draft a
        // pass), else its argmax
        dec.draft_q = None;
        dec.draft = if dec.mtp && dec.copy.is_none() {
            match self.mtp_run(&mut sess.mtp, tail, pl >= gate, part, &mut *tap)? {
                Some(l) => match (drafts() == 1 && spec_sampling()).then(|| {
                    // the draft block's distribution sharpened (its logits over NS_SPEC_DRAFT_TEMP): any q keeps what
                    // is committed exact; a q nearer p accepts more
                    let f = spec_draft_temp();
                    if f == 1.0 { smp.dist(&l) } else { smp.dist(&l.iter().map(|x| x / f).collect::<Vec<f32>>()) }
                }).flatten() {
                    Some(q) if !q.is_empty() => {
                        let d = draw_from(&q, smp.uniform());
                        dec.draft_q = Some(q);
                        Some(d)
                    }
                    _ if stop => {
                        let (a, pr) = top_p(&l);
                        keep(pr).then_some(a)
                    }
                    _ => Some(argmax(&l)),
                },
                None => None,
            }
        } else {
            None
        };
        dec.more.clear();
        if let Some(d) = dec.draft.filter(|_| dec.mtp && dec.draft_q.is_none()) {
            let mut last = d;
            while dec.more.len() + 1 < drafts() {
                let Some(l) = self.mtp_chain(sess, last, part, &mut *tap)? else { break };
                let a = if stop {
                    let (a, pr) = top_p(&l);
                    if !keep(pr) {
                        break;
                    }
                    a
                } else {
                    argmax(&l)
                };
                dec.more.push(a);
                last = a;
            }
        }
        if dec.echo.is_some() && dec.mtp && dec.copy.is_none() {
            dec.plan.note_draft(draft0.elapsed().as_secs_f64() * 1e3);
        }
        dec.next = Some(tail);
        Ok(out)
    }

    /// The copy chain for the next step of `dec` (None: the draft block's draft or plain decode), the echo's chain kept for
    /// the record
    fn plan_copy(&self, sess: &Session, dec: &mut Decoder) -> Option<Vec<u32>> {
        dec.chain.clear();
        if self.echo_rows < 2 {
            return None;
        }
        let ec = dec.echo.as_ref()?;
        let room = sess.max_ctx.saturating_sub(sess.pos + 1);
        // (no room for a wide pass: the snapshots' rows)
        let most = if sess.wide.is_empty() { max_drafts() } else { self.echo_rows - 1 };
        let depth = most.min(room);
        if depth == 0 {
            return None;
        }
        let ch = ec.chain(depth);
        // NS_GLM_ECHO_FIX=N: every chain of at least N - 1 guesses verified at N rows (a timing aid)
        let k = match self.echo_fix {
            Some(fix) => if ch.len() + 1 >= fix && fix - 1 <= depth { fix - 1 } else { 0 },
            None => dec.plan.cut(&ch, depth, dec.mtp),
        };
        let pick = (k > 0).then(|| ch[..k].iter().map(|v| v.tok).collect());
        dec.chain = ch;
        pick
    }

    /// Copy drafts' figures: steps, drafts verified, accepted (NS_GLM_ECHO)
    pub fn copy_counts(&self) -> (u64, u64, u64) {
        *self.echo_count.lock().unwrap()
    }

    /// The draft block once more, on its own last output and the draft it made (one position further): the logits
    /// of a second draft
    fn mtp_chain(&self, sess: &mut Session, draft: u32, part: bool, tap: Tap) -> Result<Option<Vec<f32>>> {
        let (Some(ml), Some(ms)) = (self.mtp, sess.mtp.as_mut()) else { return Ok(None) };
        let Some(pos) = ms.chain_pos.take() else { return Ok(None) };
        if pos + 1 > sess.max_ctx {
            return Ok(None);
        }
        let g = &self.m.g;
        let (d, eps) = (g.n_embd as usize, g.rms_eps as f32);
        let p = self.parts.last().unwrap();
        let o = &p.ops;
        self.timed(p, "MTP draft 2", || -> Result<Option<Vec<f32>>> {
            p.arena.reset();
            let emb = self.embed(p, &[draft])?;
            let en = p.arena.f32(d)?;
            o.rms_norm(&emb, Some(p.vec(ml, Role::MtpENorm)?), &en, 1, d, eps)?;
            let hn = p.arena.f32(d)?;
            o.rms_norm(&ms.chain, Some(p.vec(ml, Role::MtpHNorm)?), &hn, 1, d, eps)?;
            let [we, wh] = p.eh.as_ref().ok_or("the MTP block's eh_proj is not loaded")?;
            let cur = p.arena.f32(d)?;
            p.matmul(we, 1, (&en, 0, d), (&cur, 0, d), false)?;
            p.matmul(wh, 1, (&hn, 0, d), (&cur, 0, d), true)?;
            let an = p.arena.f32(d)?;
            o.rms_norm(&cur, Some(p.vec(ml, Role::AttnNorm)?), &an, 1, d, eps)?;
            // its cache and indexer at `pos`: the verified row there overwrites both later
            let att = self.mla(p, ml, &an, &ms.cache, &ms.idx, pos, 1, &mut *tap)?;
            o.add(&cur, &att, d)?;
            let fnm = p.arena.f32(d)?;
            o.rms_norm(&cur, Some(p.vec(ml, Role::FfnNorm)?), &fnm, 1, d, eps)?;
            let y = self.moe(p, ml, 1, &fnm, &mut *tap)?;
            o.add(&y, &cur, d)?;
            // a further chain goes on from this output, one position on
            ms.chain.copy_within(0, &y, 0, d * 4)?;
            ms.chain_pos = Some(pos + 1);
            let hn2 = p.arena.f32(d)?;
            o.rms_norm(&y, Some(p.vec(ml, Role::MtpHeadNorm)?), &hn2, 1, d, eps)?;
            Ok(Some(self.draft_head(p, &hn2, part)?))
        })
    }
    /// The MoE half of layer `l` on x [t, d]: the router (on the host), the shared expert, the routed experts
    /// grouped by expert (made resident together first).
    fn moe(&self, p: &Part, l: u64, t: usize, x: &DevBuf, tap: Tap) -> Result<DevBuf> {
        let g = &self.m.g;
        let o = &p.ops;
        let (d, ne, used) = (g.n_embd as usize, g.n_expert as usize, g.n_expert_used as usize);
        let lim = g.swiglu_limit as f32;
        let decode = t <= MMVQ_COLS;
        let mode = if decode { shared_first() } else { 0 };
        // decode: the next layer's router on this layer's input - a guess at its experts, so the missing ones can be
        // on their way while its attention runs (NS_PREFETCH: at most that many a layer; 0 = off)
        let pf = prefetch_limit();
        let has_guess = decode && pf > 0 && p.mat(l + 1, Role::Router).is_ok();
        // the shared expert does not depend on the routing
        let shared_expert = || {
            self.timed(p, "shared expert", || {
                let mut pj = p.mm_many(l, &[Role::ShGate, Role::ShUp], x, t)?.into_iter();
                let (sg, su) = (pj.next().unwrap(), pj.next().unwrap());
                o.swiglu_clamp(&sg, &su, &sg, t * g.ffn_expert as usize * g.n_expert_shared as usize, lim)?;
                p.mm(l, Role::ShDown, &sg, t)
            })
        };
        let mut y_early = None;
        let b0;
        let tw = Instant::now();
        let (lv, guess): (Vec<f32>, Option<Vec<f32>>) = if mode == 0 {
            let logits = self.timed(p, "router", || p.mm(l, Role::Router, x, t))?;
            let guess = if has_guess { Some(p.mm(l + 1, Role::Router, x, t)?) } else { None };
            tap(&format!("ffn_moe_logits-{l}"), &logits)?;
            b0 = self.mark(p);
            let lv = logits.to_f32()?;
            // the guess's logits now, at the same wait (read after this layer's expert work was queued, the read would
            // wait for that work, and the GPU would idle until the host queued the next layer)
            (lv, match guess {
                Some(gl) => Some(gl.to_f32()?),
                None => None,
            })
        } else {
            // both routers' logits in one buffer (the guess's from a 256-byte boundary), one read
            let n1 = t * ne;
            let at2 = n1.next_multiple_of(64);
            let words = if has_guess { at2 + n1 } else { n1 };
            let rl = p.arena.f32(words)?;
            self.timed(p, "router", || {
                let w = p.mat(l, Role::Router)?;
                p.matmul(w, t, (x, 0, w.cols), (&rl, 0, ne), false)?;
                if has_guess {
                    let wg = p.mat(l + 1, Role::Router)?;
                    p.matmul(wg, t, (x, 0, wg.cols), (&rl, at2, ne), false)?;
                }
                Ok(())
            })?;
            tap(&format!("ffn_moe_logits-{l}"), &rl.view(0, n1 * 4)?)?;
            let all = if mode == 1 {
                let mut hb = p.rlog.lock().unwrap();
                if words * 4 > hb.as_slice().len() {
                    return Err(Error("moe: the router landing area is short".into()));
                }
                hb.as_mut_slice()[..words * 4].fill(0xff);
                hb.device_view(0, words * 4)?.copy_within(0, &rl, 0, words * 4)?;
                y_early = Some(shared_expert()?);
                b0 = self.mark(p);
                land(&hb, words, &o.gpu)?
            } else {
                b0 = self.mark(p);
                rl.to_f32()?
            };
            let guess = has_guess.then(|| all[at2..at2 + n1].to_vec());
            let mut lv = all;
            lv.truncate(n1);
            (lv, guess)
        };
        ROUTER_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let bias = p.router_bias(l)?;
        // expert -> (token, weight)
        let th = Instant::now();
        // each row's `used` best by score (the best kept in the order a full sort gives them: their sum is added in
        // that order), its weights; a prompt chunk's rows over threads, merged in row order
        let pick = |ti: usize| -> Vec<(usize, f32)> {
            let pr: Vec<f32> = lv[ti * ne..(ti + 1) * ne].iter().map(|z| 1.0 / (1.0 + (-z).exp())).collect();
            let key = |i: usize| pr[i] + bias[i];
            let mut order: Vec<usize> = (0..ne).collect();
            order.select_nth_unstable_by(used - 1, |a, b| key(*b).total_cmp(&key(*a)).then(a.cmp(b)));
            let sel = &mut order[..used];
            sel.sort_by(|a, b| key(*b).total_cmp(&key(*a)).then(a.cmp(b)));
            let sum: f32 = sel.iter().map(|i| pr[*i]).sum::<f32>().max(6.103_516e-5); // the smallest normal half, as llama.cpp clamps
            sel.iter().map(|&i| (i, if g.expert_norm { pr[i] / sum } else { pr[i] } * g.expert_scale as f32)).collect()
        };
        let rows: Vec<Vec<(usize, f32)>> = if t >= 256 {
            let parts = 16.min(t);
            let per = t.div_ceil(parts);
            std::thread::scope(|sc| {
                let hs: Vec<_> = (0..parts).map(|k| { let pick = &pick; sc.spawn(move || (k * per..((k + 1) * per).min(t)).map(pick).collect::<Vec<_>>()) }).collect();
                hs.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
            })
        } else {
            (0..t).map(pick).collect()
        };
        let mut by: BTreeMap<usize, Vec<(i32, f32)>> = BTreeMap::new();
        for (ti, sel) in rows.into_iter().enumerate() {
            for (i, w) in sel {
                by.entry(i).or_default().push((ti as i32, w));
            }
        }
        // NS_GLM_STANDIN: a decode pass's cold experts (host memory only, under the share bar) not fetched - left out, or
        // their sketches' sum added after the routed experts (not the MTP block's layer)
        let mut sti_sum: Option<Vec<f32>> = None;
        if let (true, Some(s)) = (decode && l < g.n_layer && by.len() > 1, self.sti.as_ref()) {
            let tst = Instant::now();
            let ex_v: Vec<u64> = by.keys().map(|e| *e as u64).collect();
            let li_v: Vec<Vec<(i32, f32)>> = by.values().cloned().collect();
            let wheres = p.wheres(l, &ex_v);
            let (stood, zero) = s.choose(l as usize, &ex_v, &li_v, &wheres);
            if stood.iter().any(|v| *v) {
                let xv = x.view(0, t * d * 4)?.to_f32()?;
                sti_sum = Some(s.sum(l as usize, &xv, t, d, &ex_v, &li_v, &stood));
            }
            for (k, ex) in ex_v.iter().enumerate() {
                if stood[k] || zero[k] {
                    by.remove(&(*ex as usize));
                }
            }
            crate::sti::STI_NS.fetch_add(tst.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        ROUTE_HOST_NS.fetch_add(th.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // NS_PROFILE=gpu: the card's idle time from the last work queued before the read-back to the next queued
        self.lap(p, "MoE bubble (read-back, pick)", b0);
        // the shared expert first, then each routed expert added into it
        let y = match y_early {
            Some(y) => y,
            None => shared_expert()?,
        };
        let need: Vec<u64> = by.keys().map(|e| *e as u64).collect();
        if t <= MMVQ_COLS {
            if let Ok(fpath) = std::env::var("NS_TRACE_GUESS") {
                use std::io::Write;
                let mut rows: Vec<Vec<usize>> = vec![Vec::new(); t];
                for (e, list) in &by {
                    for (ti, _) in list {
                        rows[*ti as usize].push(*e);
                    }
                }
                let lines: String = rows.iter().enumerate().map(|(ti, r)| format!("A {l} {ti} {}\n", r.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(","))).collect();
                if let Ok(mut w) = std::fs::OpenOptions::new().create(true).append(true).open(fpath) {
                    let _ = w.write_all(lines.as_bytes());
                }
            }
        }
        // prompt chunks read host-slot experts in place; decode makes them resident (NS_DECODE_DIRECT=1: in place too)
        let promote = t <= MMVQ_COLS && !std::env::var("NS_DECODE_DIRECT").is_ok_and(|v| v == "1");
        let (slots, arriving, copies) = self.timed(p, "expert misses (swaps / file)", || p.ensure(&self.m, l, &need, promote))?;
        let parts = expert_parts(&self.m, l)?;
        let (f, cols) = (g.ffn_expert as usize, d);
        self.timed(p, "routed experts", || {
            // the entries grouped by expert (rows of xe / gt / ut / dn), and per token its entries (the combine):
            // one upload of the layer's routing
            let total: usize = by.values().map(|v| v.len()).sum();
            let mut tok = Vec::with_capacity(total);
            let mut per_token: Vec<Vec<(i32, f32)>> = vec![Vec::new(); t];
            for list in by.values() {
                for (ti, w) in list {
                    per_token[*ti as usize].push((tok.len() as i32, *w));
                    tok.push(*ti);
                }
            }
            let mut ints: Vec<i32> = tok.clone();
            let mut t_ptr = vec![0i32];
            let mut ent = Vec::with_capacity(total);
            let mut wts = Vec::with_capacity(total);
            for list in &per_token {
                for (row, w) in list {
                    ent.push(*row);
                    wts.push(*w);
                }
                t_ptr.push(ent.len() as i32);
            }
            let base = ints.len();
            ints.extend(&t_ptr);
            ints.extend(&ent);
            let wb = p.arena.f32(wts.len())?;
            wb.write_async(0, &wts.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            // the grouped kernels (two launches for the layer), when they take this layer's types
            // Big prompt chunks: each expert expanded to fp16 once a chunk and its tokens multiplied by oneMKL's half
            // GEMM (the XMX units) - Strata's prompt path. The expansion is the cost and the chunk amortizes it, so
            // from NS_PROMPT_F16_MIN tokens (default 1024; 0 = never) - below, the grouped kernels win (measured
            // 2.0x slower at 512). Memory stays one expert's worth however big the chunk: its tokens gathered to
            // fp16, its outputs added into y.
            let f16_min = f16_min();
            // (each of the expert's types one an expander takes: Q6_K only through the silo)
            let f16_ok = [parts.gate.2, parts.up.2, parts.down.2].iter().all(|ty| F16_TYPES.contains(&ty.code()) || o.silo_f16(ty.code()));
            if f16_min > 0 && t >= f16_min && t > MMVQ_COLS && f16_ok {
                if let Some((_, tk)) = copies {
                    o.await_ticket(tk)?; // experts swapped in (from the file only, in prompt passes)
                }
                let mut gtok: Vec<i32> = Vec::with_capacity(total);
                let mut gw: Vec<f32> = Vec::with_capacity(total);
                for list in by.values() {
                    for (ti, w) in list {
                        gtok.push(*ti);
                        gw.push(*w);
                    }
                }
                let tb = p.arena.bytes(total * 4)?;
                tb.write_async(0, &gtok.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                let wtb = p.arena.f32(total)?;
                wtb.write_async(0, &gw.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                // the ESIMD gate | up up to this many tokens on this GPU (NS_ESIMD_MAX caps it; 0 = never)
                let esimd = esimd_max().map_or(p.esimd_gu, |m| m.min(p.esimd_gu));
                let iq2 = parts.gate.2.code() == 16 && parts.up.2.code() == 16 && parts.up.0 == parts.gate.0 + parts.gate.1;
                let esimd_rows = |n: usize| (n <= esimd && iq2).then(|| n.max(32).next_power_of_two());
                // rows for the fused kernels' padding (the rows past an expert's tokens are read, never used)
                let nmax = by.values().map(|l| fused_rows(l.len()).max(esimd_rows(l.len()).unwrap_or(0))).max().unwrap_or(32);
                let xh = p.arena.bytes(nmax * d * 2)?;
                let w16 = p.arena.bytes(2 * f * d * 2)?; // gate | up of one expert; down reuses the first half
                let wu = w16.view(f * d * 2, f * d * 2)?;
                let gu = p.arena.f32(nmax * 2 * f)?; // [n, gate | up]
                let hh = p.arena.bytes(nmax * f * 2)?;
                let dn = p.arena.f32(nmax * d)?;
                // an expert in pinned host memory is copied into a VRAM staging slot first (the copy engine moves it
                // at full PCIe speed; the expansion kernel reading it in place moved a few bytes a transaction)
                let sb = parts.down.0 + parts.down.1;
                // The copies run on the GPU's copy queue, RING ahead of the compute: the experts' compute hides them
                // (in series they were 6 of 37 s at 12K). A copy into a slot waits for the last expansion that read
                // it; an expert's expansion waits for its copy - both on the device.
                const RING: usize = 3;
                let ring = (0..RING).map(|_| p.arena.bytes(sb)).collect::<Result<Vec<_>>>()?;
                let hosts: Vec<usize> = slots.iter().enumerate().filter(|(_, s)| s.1).map(|(k, _)| k).collect();
                let mut copied: Vec<Option<(i64, usize)>> = vec![None; slots.len()]; // (ticket, slot) per host expert
                let mut freed: [Option<i64>; RING] = [None; RING];
                let mut next = 0;
                let issue = |next: &mut usize, freed: &[Option<i64>; RING], copied: &mut [Option<(i64, usize)>]| -> Result<()> {
                    if let Some(&k) = hosts.get(*next) {
                        let r = *next % RING;
                        copied[k] = Some((o.stream_copy(&ring[r], 0, &slots[k].0, 0, sb, freed[r])?, r));
                        *next += 1;
                    }
                    Ok(())
                };
                for _ in 0..RING {
                    issue(&mut next, &freed, &mut copied)?;
                }
                let mut row = 0;
                for (k, (list, (hbuf, host))) in by.values().zip(&slots).enumerate() {
                    let n = list.len();
                    let toks = tb.view(row * 4, n * 4)?;
                    let h0 = self.mark(p);
                    let (buf, slot) = match copied[k] {
                        Some((ticket, r)) if *host => {
                            o.await_ticket(ticket)?;
                            (&ring[r], Some(r))
                        }
                        _ => (hbuf, None),
                    };
                    let m0 = if *host { self.lap(p, "MoE f16: host copy (wait)", h0) } else { h0 };
                    o.gather_f16(x, &toks, &xh, n, d)?;
                    let m1 = self.lap(p, "MoE f16: gather", m0);
                    let m3 = if let Some(rows) = esimd_rows(n) {
                        // gate | up decoded straight into the matrix units' operand, every weight once (fused.cpp)
                        o.moe_fused_gu_esimd(&xh, buf, parts.gate.0, &gu, rows, 2 * f, d)?;
                        self.lap(p, "MoE f16: esimd gate/up", m1)
                    } else if n <= fused_max() && iq2 {
                        // few tokens: gate | up decoded inside the matrix-engine GEMM, no fp16 copy (fused.cpp)
                        o.moe_fused_gu(&xh, buf, parts.gate.0, &gu, fused_rows(n), 2 * f, d)?;
                        self.lap(p, "MoE f16: fused gate/up", m1)
                    } else {
                        o.dequant_f16(parts.gate.2.code(), buf, parts.gate.0, parts.gate.1, f * d, &w16)?;
                        o.dequant_f16(parts.up.2.code(), buf, parts.up.0, parts.up.1, f * d, &wu)?;
                        let m2 = self.lap(p, "MoE f16: expand gate/up", m1);
                        // gate and up expanded side by side: one GEMM of 2f outputs
                        o.gemm_f16(n, 2 * f, d, (&xh, 0, d), (&w16, 0), (&gu, 0, 2 * f), false)?;
                        self.lap(p, "MoE f16: gemm gate/up", m2)
                    };
                    o.swiglu_gu_f16(&gu, &hh, n, f, lim)?;
                    let m4 = self.lap(p, "MoE f16: swiglu", m3);
                    let m6 = if n <= fused_down_max() && parts.down.2.code() == 10 {
                        // few tokens: down decoded inside the GEMM too
                        o.moe_fused_down(&hh, buf, parts.down.0, &dn, fused_rows(n), d, f)?;
                        if let Some(r) = slot {
                            freed[r] = Some(o.mark()?);
                            issue(&mut next, &freed, &mut copied)?;
                        }
                        self.lap(p, "MoE f16: fused down", m4)
                    } else {
                        o.dequant_f16(parts.down.2.code(), buf, parts.down.0, parts.down.1, d * f, &w16)?;
                        if let Some(r) = slot {
                            // the slot is read: the next copy may take it
                            freed[r] = Some(o.mark()?);
                            issue(&mut next, &freed, &mut copied)?;
                        }
                        let m5 = self.lap(p, "MoE f16: expand down", m4);
                        o.gemm_f16(n, d, f, (&hh, 0, f), (&w16, 0), (&dn, 0, d), false)?;
                        self.lap(p, "MoE f16: gemm down", m5)
                    };
                    o.scatter_add(&y, &dn, &toks, &wtb.view(row * 4, n * 4)?, n, d)?;
                    self.lap(p, "MoE f16: scatter", m6);
                    row += n;
                }
                return Ok(());
            }
            // NS_PROMPT_DEQUANT=1: prompt chunks take the float32 expanded-GEMM path instead (a measurement switch)
            let dequant = t > MMVQ_COLS && std::env::var("NS_PROMPT_DEQUANT").is_ok_and(|v| v == "1");
            if !dequant && parts.gate.2 == parts.up.2 && o.moe_grouped_supported(parts.gate.2.code(), parts.down.2.code(), d, f) {
                let r0 = self.mark(p);
                // the layer's entries by group, numbered in order (an entry's row of dn)
                let lists: Vec<&Vec<(i32, f32)>> = by.values().collect();
                let mut first = Vec::with_capacity(lists.len());
                let mut e0 = 0i32;
                for list in &lists {
                    first.push(e0);
                    e0 += list.len() as i32;
                }
                // one launch's table: its groups' slots, their entries (renumbered from 0 for the kernel's scratch,
                // each still writing its own row of dn), the entries' tokens
                let table = |gs: &[usize]| -> Result<(DevBuf, usize, usize)> {
                    let n: usize = gs.iter().map(|&k| lists[k].len()).sum();
                    let mut tb: Vec<u8> = Vec::with_capacity(gs.len() * 8 + (gs.len() + 2 + 2 * n) * 4);
                    for &k in gs {
                        tb.extend((slots[k].0.ptr() as u64).to_le_bytes());
                    }
                    let mut start = 0i32;
                    tb.extend(start.to_le_bytes());
                    for &k in gs {
                        start += lists[k].len() as i32;
                        tb.extend(start.to_le_bytes());
                    }
                    tb.extend((gs.len() as i32).to_le_bytes());
                    for &k in gs {
                        for j in 0..lists[k].len() as i32 {
                            tb.extend((first[k] + j).to_le_bytes()); // ent_dst: the entry's row
                        }
                    }
                    for &k in gs {
                        for j in 0..lists[k].len() {
                            tb.extend(tok[first[k] as usize + j].to_le_bytes());
                        }
                    }
                    let b = p.arena.bytes(tb.len())?;
                    b.write_async(0, &tb)?;
                    Ok((b, gs.len(), n))
                };
                let xq = p.arena.bytes(o.q8_1_bytes(d, t))?;
                o.quantize_q8_1((x, 0), &xq, d, t)?;
                let scratch = p.arena.bytes(o.moe_scratch_bytes(total, f))?;
                let dn = p.arena.f32(total * d)?;
                // prompt chunks a sub-group a row (NS_PROMPT_LANES), decode the kernels' default
                static PROMPT_LANES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let pl = *PROMPT_LANES.get_or_init(|| std::env::var("NS_PROMPT_LANES").ok().and_then(|v| v.parse().ok()).unwrap_or(32));
                // decode: 4 lanes a row (measured alone for 8 experts: 182 us for one token, 216 for a verify pass; the
                // kernels' default 259 / 233). One count for both widths: the lanes set the sums' order, and a verify
                // pass's rows must equal one-token passes. NS_DECODE_LANES overrides
                static DECODE_LANES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let dl = *DECODE_LANES.get_or_init(|| std::env::var("NS_DECODE_LANES").ok().and_then(|v| v.parse().ok()).unwrap_or(4));
                let lanes = if t > MMVQ_COLS { pl } else { dl };
                // the resident experts first, while the swapped ones arrive; then those (each entry's arithmetic is
                // the same in either launch)
                let r1 = self.lap(p, "routed experts: tables, q8_1", r0);
                let (now, later): (Vec<usize>, Vec<usize>) = (0..lists.len()).partition(|&k| !arriving[k]);
                for (gs, wait) in [(now, false), (later, true)] {
                    if gs.is_empty() {
                        continue;
                    }
                    let (tb, groups, n) = table(&gs)?;
                    match copies.filter(|_| wait) {
                        // the arriving ones: their gate | up as soon as those bytes are in, their down once the rest is
                        // (NS_SPLIT_COPY=0: both once all is in)
                        Some((gu, all)) if split_copy() => {
                            o.await_ticket(gu)?;
                            o.moe_grouped(parts.gate.2.code(), parts.down.2.code(), d, f, &tb, groups, n, &xq, &scratch, &dn, lim, lanes, 1, t <= MMVQ_COLS)?;
                            o.await_ticket(all)?;
                            o.moe_grouped(parts.gate.2.code(), parts.down.2.code(), d, f, &tb, groups, n, &xq, &scratch, &dn, lim, lanes, 2, t <= MMVQ_COLS)?;
                        }
                        Some((_, all)) => {
                            o.await_ticket(all)?;
                            o.moe_grouped(parts.gate.2.code(), parts.down.2.code(), d, f, &tb, groups, n, &xq, &scratch, &dn, lim, lanes, 0, t <= MMVQ_COLS)?;
                        }
                        // profiling: the two halves timed apart (the same launches as phase 0)
                        None if self.prof.is_some() => {
                            let h0 = self.mark(p);
                            o.moe_grouped(parts.gate.2.code(), parts.down.2.code(), d, f, &tb, groups, n, &xq, &scratch, &dn, lim, lanes, 1, t <= MMVQ_COLS)?;
                            let h1 = self.lap(p, "routed experts: gate | up", h0);
                            o.moe_grouped(parts.gate.2.code(), parts.down.2.code(), d, f, &tb, groups, n, &xq, &scratch, &dn, lim, lanes, 2, t <= MMVQ_COLS)?;
                            self.lap(p, "routed experts: down", h1);
                        }
                        None => o.moe_grouped(parts.gate.2.code(), parts.down.2.code(), d, f, &tb, groups, n, &xq, &scratch, &dn, lim, lanes, 0, t <= MMVQ_COLS)?,
                    }
                }
                let r2 = self.lap(p, "routed experts: grouped kernels", r1);
                let cb = p.arena.bytes((t + 1 + total) * 4)?;
                cb.write_async(0, &t_ptr.iter().chain(&ent).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                o.moe_combine(&y, &dn, &cb, &wb, t, total, d)?;
                self.lap(p, "routed experts: combine", r2);
                // the stand-ins' fitter's capture (NS_GLM_STI_CAPTURE): an exact pass's inputs, routing and every routed row
                if let (Some(cap), true) = (&self.cap, l < g.n_layer && self.sti.is_none()) {
                    o.gpu.sync()?;
                    let xv = x.view(0, t * d * 4)?.to_f32()?;
                    let yv = dn.view(0, total * d * 4)?.to_f32()?;
                    let ls: Vec<(u32, Vec<(u32, f32)>)> = by.iter().map(|(e, v)| (*e as u32, v.iter().map(|(ti, w)| (*ti as u32, *w)).collect())).collect();
                    cap.write(l, 0, &ls, &xv, &yv, d).map_err(Error)?;
                }
                return Ok(());
            }
            if let Some((_, tk)) = copies {
                o.await_ticket(tk)?; // the paths below read every expert at once
            }
            let ib = p.arena.bytes(ints.len() * 4)?;
            ib.write_async(0, &ints.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            let xe = p.arena.f32(total * d)?;
            o.gather(x, &ib, &xe, total, d)?;
            let gt = p.arena.f32(total * f)?;
            let ut = p.arena.f32(total * f)?;
            let dn = p.arena.f32(total * d)?;

            let mut row = 0;
            for (list, (buf, _)) in by.values().zip(&slots) {
                let n = list.len();
                p.expert_into(buf, 0, parts.gate, f, cols, (&xe, row * cols), (&gt, row * f), n, true)?;
                p.expert_into(buf, 0, parts.up, f, cols, (&xe, row * cols), (&ut, row * f), n, false)?;
                row += n;
            }
            o.swiglu_clamp(&gt, &ut, &gt, total * f, lim)?;
            let mut row = 0;
            for (list, (buf, _)) in by.values().zip(&slots) {
                let n = list.len();
                p.expert_into(buf, 0, parts.down, d, f, (&gt, row * f), (&dn, row * d), n, true)?;
                row += n;
            }
            // the combine reads t_ptr and ent behind the entries' token list in `ib`
            let ints_view = p.arena.bytes((t + 1 + total) * 4)?;
            ints_view.copy_within(0, &ib, base * 4, (t + 1 + total) * 4)?;
            o.moe_combine(&y, &dn, &ints_view, &wb, t, total, d)
        })?;
        // the stood-in experts' sum (NS_GLM_STANDIN), added to y through the combine with one entry a row of weight 1
        if let Some(sv) = sti_sum.take() {
            let eb = p.arena.f32(t * d)?;
            eb.write_async(0, &sv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            let tab: Vec<i32> = (0..=t as i32).chain(0..t as i32).collect();
            let cb = p.arena.bytes(tab.len() * 4)?;
            cb.write_async(0, &tab.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            let ones = p.arena.f32(t)?;
            ones.write_async(0, &vec![1f32; t].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            o.moe_combine(&y, &eb, &cb, &ones, t, t, d)?;
        }
        // NS_TRACE_GUESS=FILE: the routers of the next two layers on this layer's input, each row's 16 best in order
        // ("G layer target row experts"), beside NS_TRACE_EXPERTS' actual requests - for offline scoring
        if t <= MMVQ_COLS {
            if let Ok(fpath) = std::env::var("NS_TRACE_GUESS") {
                use std::io::Write;
                let mut lines = String::new();
                for ahead in 1..=2u64 {
                    let tl = l + ahead;
                    if p.mat(tl, Role::Router).is_err() {
                        continue;
                    }
                    let (gv, gb) = (p.mm(tl, Role::Router, x, t)?.to_f32()?, p.vec(tl, Role::RouterBias)?.to_f32()?);
                    for ti in 0..t {
                        let pr: Vec<f32> = gv[ti * ne..(ti + 1) * ne].iter().map(|z| 1.0 / (1.0 + (-z).exp())).collect();
                        let mut order: Vec<usize> = (0..ne).collect();
                        order.sort_by(|a, b| (pr[*b] + gb[*b]).total_cmp(&(pr[*a] + gb[*a])));
                        lines += &format!("G {l} {tl} {ti} {}\n", order[..16].iter().map(|e| e.to_string()).collect::<Vec<_>>().join(","));
                    }
                }
                if let Ok(mut w) = std::fs::OpenOptions::new().create(true).append(true).open(fpath) {
                    let _ = w.write_all(lines.as_bytes());
                }
            }
        }
        if let Some(gv) = guess {
            let gb = p.router_bias(l + 1)?;
            // each expert's chance of being asked for: per row, the measured hit rate of its rank in the guess
            // (GUESS_HIT), the rows combined; the ones likely enough, likeliest first
            let mut miss: BTreeMap<usize, f32> = BTreeMap::new();
            for ti in 0..t {
                let pr: Vec<f32> = gv[ti * ne..(ti + 1) * ne].iter().map(|z| 1.0 / (1.0 + (-z).exp())).collect();
                let mut order: Vec<usize> = (0..ne).collect();
                order.sort_by(|a, b| (pr[*b] + gb[*b]).total_cmp(&(pr[*a] + gb[*a])));
                for (rank, &e) in order.iter().take(GUESS_HIT.len()).enumerate() {
                    *miss.entry(e).or_insert(1.0) *= 1.0 - GUESS_HIT[rank];
                }
            }
            let th = prefetch_p();
            // NS_GLM_STANDIN: a one-row guess whose share is under the cold bar x NS_GLM_STANDIN_AHEAD_BAR would not be fetched
            // when picked, so it is not prefetched either
            let cold: std::collections::HashSet<usize> = match (&self.sti, t == 1 && l + 1 < g.n_layer) {
                (Some(s), true) if s.rule.thr > 0.0 => {
                    let pr: Vec<f32> = gv[..ne].iter().map(|z| 1.0 / (1.0 + (-z).exp())).collect();
                    let mut order: Vec<usize> = (0..ne).collect();
                    order.sort_by(|a, b| (pr[*b] + gb[*b]).total_cmp(&(pr[*a] + gb[*a])));
                    let sum: f32 = order.iter().take(used).map(|e| pr[*e]).sum::<f32>().max(1e-30);
                    order.iter().take(GUESS_HIT.len()).copied().filter(|e| pr[*e] / sum < s.rule.thr * s.ahead_bar).collect()
                }
                _ => Default::default(),
            };
            crate::sti::AHEAD_SKIPPED.fetch_add(miss.keys().filter(|e| cold.contains(e)).count() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut want: Vec<(usize, f32)> = miss.into_iter().filter(|(e, _)| !cold.contains(e)).map(|(e, q)| (e, 1.0 - q)).filter(|x| x.1 >= th).collect();
            want.sort_by(|a, b| b.1.total_cmp(&a.1));
            let want: Vec<u64> = want.into_iter().map(|(e, _)| e as u64).collect();
            self.timed(p, "expert prefetch", || p.prefetch(&self.m, l + 1, &want, pf))?;
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::{lat_row, pass_bytes, session_bytes, VramPlan};

    const GIB: f64 = (1u64 << 30) as f64;

    /// GLM-5.3-Flash's geometry (the IQ2 file: `nextsycl llm info`)
    fn glm53() -> crate::model::Geometry {
        let mut mla = vec![false; 45];
        for l in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43] {
            mla[l] = true;
        }
        crate::model::Geometry { n_embd: 4096, n_vocab: 154880, n_layer: 45, n_mtp: 1, n_dense: 3, ffn_dense: 12288, n_expert: 288, n_expert_used: 8,
                                 n_expert_shared: 1, ffn_expert: 2048, expert_scale: 1.0, expert_norm: true, swiglu_limit: 0.0, rms_eps: 1e-5, ln_eps: 1e-6,
                                 n_head: 64, q_lora: 1536, kv_lora: 512, head_dim: 256, idx_heads: 32, idx_dim: 128, idx_top_k: 2048, idx_pool: 4,
                                 kda_heads: 64, kda_dim: 128, kda_conv: 4, kda_gate_low: -5.0, kda_rank: 128, hc: 4, hc_iters: 20, hc_eps: 1e-6, mla }
    }

    #[test]
    fn the_store_leaves_the_plan_and_the_margin_free() {
        let plan = VramPlan { pass: 2 << 30, small: 140 << 20, arenas: 4 << 30, sessions: 3 << 30, runtime: 512 << 20, keep: 3 << 29 };
        let free = 30usize << 30;
        let experts = plan.experts(free);
        // what is left at the peak - the pass (or beside decode a small one), the arenas, the sessions and the runtime
        // all held - is the margin
        assert_eq!(free - experts - plan.pass - plan.small - plan.arenas - plan.sessions - plan.runtime, plan.keep);
        assert_eq!(experts, (30usize << 30) - (2 << 30) - (140 << 20) - (4 << 30) - (3 << 30) - (512 << 20) - (3 << 29));
        // a card with less free than the plan: no store (the load refuses below a layer's slots)
        assert_eq!(plan.experts(plan.held() - 1), 0);
        assert_eq!(plan.experts(plan.held()), 0);
    }

    #[test]
    fn a_prompt_pass_takes_its_streams_and_work_buffers() {
        // GLM-5.3 at a 6,144-row chunk: 1.69 GiB (three streams of 384 MiB, 576.6 MiB of work buffers) - 1.73 GiB swung per
        // chunk on each card
        let full = pass_bytes(6144, 4096, 4);
        assert_eq!(full, 6144 * (3 * 4 * 4096 + 4 * 4096 + 2 * 4096 + 8 + 16) * 4);
        assert!((full as f64 / GIB - 1.688).abs() < 0.005, "{}", full as f64 / GIB);
        // linear in the rows: a chunk of half the rows, half the bytes; 4,096 rows 1.13 GiB
        assert_eq!(pass_bytes(3072, 4096, 4) * 2, full);
        assert!((pass_bytes(4096, 4096, 4) as f64 / GIB - 1.125).abs() < 0.005);
        assert_eq!(pass_bytes(0, 4096, 4), 0);
        // the buffers as laid out in the tail: the six work buffers' sizes as run_layers took them, each view aligned
        let l = super::pass_layout(5, 4096, 4);
        assert_eq!(l, [5 * 16384 * 4, 5 * 16384 * 4, 5 * 16384 * 4, 5 * 4 * 4096 * 4, 5 * 4096 * 4, 5 * 4096 * 4, 5 * 4 * 4, 5 * 16 * 4, 5 * 4 * 4]);
        assert_eq!(pass_bytes(5, 4096, 4), l.iter().map(|b| b.next_multiple_of(super::PASS_ALIGN)).sum::<usize>());
        assert!(pass_bytes(5, 4096, 4) >= l.iter().sum::<usize>());
    }

    #[test]
    fn a_session_holds_its_caches_and_states() {
        let g = glm53();
        // the B70's half at 64K (layers 0-21: 5 MLA, 17 KDA - 3 of them dense - no draft block), the latents' rows as configured
        let (tok, fixed) = session_bytes(&g, 0..22, 45..45, true, 3, 8, 6144);
        assert_eq!(tok, 5 * (lat_row(3, 512) + 128));
        let kda = (64 * 128 * 128 + 3 * 3 * 64 * 128) * 4 * (1 + 3) + (7 * 8 * 64 * 128 + 8 * 64) * 4;
        assert_eq!(fixed, 5 * (17 * 128 * 4 + 16 * 128 * 4) + 17 * kda);
        // ~0.3 GiB a session whatever its context: what the plan before left out
        assert!((fixed as f64 / GIB - 0.31).abs() < 0.01, "{}", fixed as f64 / GIB);
        // the last part: the draft block's cache row a token, its hidden rows (a chunk's) and chain row
        let (tok2, fixed2) = session_bytes(&g, 22..45, 45..46, true, 3, 8, 6144);
        let (tok1, fixed1) = session_bytes(&g, 22..45, 45..45, true, 3, 8, 6144);
        assert_eq!(tok2 - tok1, lat_row(45, 512) + 128);
        assert_eq!(fixed2 - fixed1, 17 * 128 * 4 + 6144 * 4096 * 4 + 4096 * 4);
        // no draft block: no snapshots, no copy drafts' rows
        let (_, bare) = session_bytes(&g, 0..22, 45..45, false, 3, 0, 6144);
        assert_eq!(bare, 5 * 17 * 128 * 4 + 17 * (64 * 128 * 128 + 3 * 3 * 64 * 128) * 4);
    }

    #[test]
    fn a_part_loads_with_a_layers_slots() {
        assert_eq!(super::min_vram_slots(144, 0), 0);
        assert_eq!(super::min_vram_slots(144, 6048), 152);
        assert_eq!(super::min_vram_slots(288, 100), 100);
    }

    #[test]
    fn larger_experts_of_a_few_layers_stay_whole() {
        // the IQ3_M file's B65 part: layers 3-4 with Q4_K down
        let mut s: Vec<(u64, usize)> = (3..22).map(|l| (l, 10_800_000)).collect();
        s[0].1 = 11_900_000;
        s[1].1 = 11_900_000;
        assert_eq!(super::fixed_layers_of(&s), vec![3, 4]);
        // one size everywhere: none
        assert!(super::fixed_layers_of(&[(3, 100), (4, 100)]).is_empty());
        // larger in half the layers: not few, the slots fit them
        assert!(super::fixed_layers_of(&[(3, 200), (4, 100), (5, 200), (6, 100)]).is_empty());
        assert!(super::fixed_layers_of(&[]).is_empty());
    }
}
