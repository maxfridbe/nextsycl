//! Ling-3.3's DSpark drafter (inclusionAI/Ling-3.3-flash-dspark, `dspark-Ling-3.3-flash-*.gguf`: architecture `dflash`,
//! backbone `ling3_mla`; read against llama.cpp-xylo's src/models/dspark.cpp `graph_ling3_mla` and common/speculative.cpp's
//! `draft_ling_mla`, MIT - read, not copied). Three layers, each the trunk's gated MLA (no indexer) and a MoE of 128
//! experts (top 4 from the best 4 of 8 groups, sigmoid router with its bias, x2.5, and a shared expert); the trunk's
//! token embedding and head.
//!
//! Its context: every position the trunk passes over leaves the residual stream entering layers 56 and 64 and its last
//! (`dflash.target_layers` 56, 64, 72). fc (12,288 -> 4,096, here three 4,096-wide products summed as the taps come by:
//! `ds_tap`) on the three, RMS-normed by `enc.output_norm`, is each drafter layer's kv_a input: its latent normed and its
//! rotated part (the trunk's halves, reordered at load as the trunk's are) at the position go into the layer's ring
//! (`ds_inject`) - the 2,048 positions before a block are all a draft reads, so a prompt pass feeds its last 2,048 rows.
//! A draft is one pass of the block [the last committed token, MASK x 4] at s.pos.. (the raw embeddings; every row attends
//! to the 2,048 positions before the block and to the whole block), the drafter's norm, then a row at a time: the
//! confidence head sigmoid(conf . [hidden; w1[prev]] + b) - under the bar the drafts stop - then the trunk's head plus
//! the Markov bias w2 . w1[prev], its argmax the draft (the block's first row drafts the token after it:
//! `sample_from_anchor`). The step verifies [token, drafts] in one pass (the KDA states after each row kept once for the
//! engine, `Snaps`) and keeps the drafts while they match what plain decoding commits.

use super::*;

/// Drafts a step at most by default (NS_L3_DRAFTS)
pub(super) const DRAFTS_DEFAULT: usize = 4;
/// The confidence head's bar by default (NS_L3_DRAFT_PMIN): a draft predicted under it, and the ones after it, are not drafted
pub(super) const PMIN_DEFAULT: f32 = 0.7;
/// The trunk's rows a prompt pass feeds the drafter at most (its window: what a draft reads before its block)
const FEED_MAX: usize = 2048;

/// NS_L3_DRAFT: the drafter's GGUF (unset or empty: no drafter)
pub(super) fn draft_file() -> Option<std::path::PathBuf> {
    std::env::var("NS_L3_DRAFT").ok().filter(|v| !v.is_empty()).map(Into::into)
}

/// NS_L3_DRAFTS: drafts a step at most (up to the drafter's block; a verify pass is one row more; 0: the drafter loaded and
/// fed but no drafts - its standing cost)
pub(super) fn draft_count() -> usize {
    env_usize("NS_L3_DRAFTS", DRAFTS_DEFAULT)
}

/// NS_L3_ECHO=1: copy drafts (the echo, crate::echo / crate::copy) - a copy chain's verify pass at most, NS_L3_ECHO_ROWS
/// (2-8, default 5: the drafter's widest at its default drafts, so its snapshots cover both); 0: off
pub(super) fn echo_rows() -> usize {
    if std::env::var("NS_L3_ECHO").is_ok_and(|v| v == "1") { env_usize("NS_L3_ECHO_ROWS", ECHO_ROWS_DEFAULT).clamp(2, 8) } else { 0 }
}

/// A copy chain's verify pass at most by default (NS_L3_ECHO_ROWS)
const ECHO_ROWS_DEFAULT: usize = 5;

/// The widest verify pass with the drafter (its KDA snapshots are kept for that many rows)
pub(super) fn verify_rows(block: usize) -> usize {
    1 + draft_count().clamp(1, block)
}

/// NS_L3_DRAFT_PMIN: the confidence head's bar (0: every draft up to NS_L3_DRAFTS)
fn draft_pmin() -> f32 {
    env_f64("NS_L3_DRAFT_PMIN").map_or(PMIN_DEFAULT, |v| v as f32)
}

/// NS_L3_DRAFT_SHADOW=1 (debug): decode plainly, the drafter run after every step and its block of drafts and confidences
/// written to NS_L3_DRAFT_LOG (acceptance at every depth without verify passes)
fn shadow_on() -> bool {
    std::env::var("NS_L3_DRAFT_SHADOW").is_ok_and(|v| v == "1")
}

/// The slots a session's ring keeps a drafter layer's rows in: the window before a block, the block, room to 8
pub(super) fn ring_cap(window: usize, block: usize) -> usize {
    window + block.next_multiple_of(8)
}

/// The slot position `p` is written to first (and again `cap` slots on): any `cap` consecutive positions are rows one
/// after another from the first one's slot
pub(super) fn ring_slot(p: usize, cap: usize) -> usize {
    p % cap
}

/// The positions a block at `p0` of `rows` attends to: [lo, p0 + rows) - the `window` before it, and itself
pub(super) fn block_keys(p0: usize, rows: usize, window: usize) -> (usize, usize) {
    let lo = p0.saturating_sub(window);
    (lo, p0 + rows - lo)
}

/// A pass's rows the drafter is fed: the last `FEED_MAX` (a draft reads no further back), (the first row, how many)
pub(super) fn feed_rows(t: usize) -> (usize, usize) {
    let n = t.min(FEED_MAX);
    (t - n, n)
}

/// The confidence head: sigmoid(w . [hidden; markov] + b)
pub(super) fn confidence(w: &[f32], b: f32, hidden: &[f32], markov: &[f32]) -> f32 {
    let c = hidden.len();
    let z: f32 = w[..c].iter().zip(hidden).map(|(a, x)| a * x).sum::<f32>() + w[c..c + markov.len()].iter().zip(markov).map(|(a, x)| a * x).sum::<f32>() + b;
    1.0 / (1.0 + (-z).exp())
}

/// Row `r` of a [rows][n] matrix stored as Q8_0, F16 or F32 (the Markov head's w1 lives on the host), as float32
pub(super) fn host_row(raw: &[u8], ty: GType, n: usize, r: usize) -> Option<Vec<f32>> {
    let rb = ty.bytes(n as u64)? as usize;
    let row = raw.get(r * rb..(r + 1) * rb)?;
    match ty {
        GType::Q8_0 => Some(row.chunks_exact(34).flat_map(|b| {
            let d = nextsycl_gguf::safetensors::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            b[2..34].iter().map(move |q| d * (*q as i8) as f32)
        }).collect()),
        GType::F16 => Some(row.chunks_exact(2).map(|b| nextsycl_gguf::safetensors::f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect()),
        GType::F32 => Some(row.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()),
        _ => None,
    }
}

/// The verify passes' KDA snapshots: the state after each row of a pass but the last, for the rollback to the drafts kept
pub(super) struct KdaSnap {
    pub(super) s: DevBuf,
    pub(super) c: [DevBuf; 3],
}

/// What the passes keep for a rollback: `rows` the widest pass whose KDA states are kept after each row (2 without the
/// drafter: SNAP_ROWS, each session its own; with it 1 + NS_L3_DRAFTS, one set for the engine in `shared` - a step holds
/// the work lock from its verify pass to its rollback, so no other pass comes between; `gen` names the pass that wrote
/// them, and a rollback of any other pass is refused)
pub(super) struct Snaps {
    pub(super) rows: usize,
    pub(super) shared: Vec<Option<KdaSnap>>,
    pub(super) gen: AtomicU64,
    /// the drafting steps' counters (the drafter's and copy drafts' alike), NS_L3_DRAFT_LOG's file
    steps: Mutex<StepStats>,
    log: Option<Mutex<std::fs::File>>,
}

impl Snaps {
    pub(super) fn own(rows: usize) -> Snaps {
        Snaps { rows, shared: Vec::new(), gen: AtomicU64::new(0), steps: Mutex::new(StepStats::default()), log: None }
    }
}

/// The drafting steps since load: by drafts verified (0-7), the steps and the drafts they kept; steps by drafts kept; verify
/// passes' seconds and count by rows; copy steps, their drafts and those kept
#[derive(Default)]
struct StepStats {
    steps: [u64; 8],
    kept: [u64; 8],
    hist: [u64; 8],
    pass_secs: [f64; 8],
    pass_n: [u64; 8],
    copy_steps: u64,
    copy_drafts: u64,
    copy_kept: u64,
}

/// A decoder's drafts: whether it drafts, the drafter's drafts for its next step; copy drafts (NS_L3_ECHO): whether it takes
/// them, its conversation indexed (from `set_context`), the copy chain planned for the next step and whether that plan is
/// made, the echo's chain then (the planner's record), the planner's measurements, copy drafts verified and kept
#[derive(Default)]
pub struct DecDraft {
    pub(super) on: bool,
    pub(super) drafts: Vec<u32>,
    pub(super) echo_on: bool,
    pub(super) echo: Option<crate::echo::Echo>,
    pub(super) copy: Option<Vec<u32>>,
    pub(super) planned: bool,
    chain: Vec<crate::echo::Vote>,
    plan: crate::copy::Plan,
    pub(super) copied: u64,
    pub(super) copy_kept: u64,
}

/// A session's drafter state: each drafter layer's ring (2 x cap rows of latent + rope, fp16)
pub(super) struct DsState {
    rings: Vec<DevBuf>,
    cap: usize,
}

struct DLayer {
    attn_norm: DevBuf,
    qa: Mat,
    qa_norm: DevBuf,
    qb: Mat,
    kva: Mat,
    kva_norm: DevBuf,
    kb: DevBuf,
    vb: DevBuf,
    gate: Mat,
    o: Mat,
    ffn_norm: DevBuf,
    router: Mat,
    bias: Vec<f32>,
    /// the routed experts, each a slot [gate | up | down] (256-aligned parts), all in VRAM
    ex: DevBuf,
    slot: usize,
    off_up: usize,
    off_down: usize,
    tys: [GType; 3],
    ff: usize,
    shared: Dense,
}

/// The drafter's counters since load
#[derive(Default)]
struct Stats {
    passes: u64,
    secs: f64,
    /// drafter passes whose confidence head stopped the drafts before NS_L3_DRAFTS
    stopped: u64,
    /// uses of each drafter layer's experts (how much of its picks a subset of them would cover)
    uses: Vec<Vec<u64>>,
}

pub(super) struct DSpark {
    layers: Vec<DLayer>,
    /// fc's three column blocks (one a tap), [n_embd, n_embd] each
    fc: [Mat; 3],
    enc_norm: DevBuf,
    out_norm: DevBuf,
    /// markov_w1 [vocab][rank] in its stored blocks, on the host (a row a draft)
    w1: Vec<u8>,
    w1_ty: GType,
    w2: Mat,
    conf_w: Vec<f32>,
    conf_b: f32,
    rank: usize,
    pub(super) block: usize,
    window: usize,
    /// the trunk's layer inputs fc reads (the last: the trunk's output, before its norm)
    pub(super) taps: [usize; 3],
    n_expert: usize,
    used: usize,
    groups: usize,
    group_used: usize,
    scale: f32,
    eps: f32,
    mask: u32,
    /// the card it runs on (the last: the taps and the head are there)
    pub(super) card: usize,
    /// drafts a step at most, the confidence head's bar
    pub(super) drafts: usize,
    pmin: f32,
    /// the taps' fc products summed, FEED_MAX rows of n_embd
    acc: DevBuf,
    ring_store: unsafe extern "C" fn(*mut std::ffi::c_void, *const f32, *const f32, f32, *mut u16, i64, i64, i64, i64, i64, f32) -> std::ffi::c_int,
    pub(super) bytes: u64,
    stats: Mutex<Stats>,
}

/// The drafter's file, opened for the plan before anything loads
pub(super) struct Opened {
    file: Gguf,
    /// bytes its weights take on the card (markov_w1 and the confidence head stay on the host)
    pub(super) weights: usize,
    pub(super) block: usize,
    window: usize,
    n_layer: usize,
}

fn meta_u(d: &Gguf, k: &str) -> Option<u64> {
    d.meta(&format!("dflash.{k}")).and_then(|v| v.as_u64())
}

/// The drafter's file when NS_L3_DRAFT names one and drafts are asked for (LoadOptions.draft), checked against the trunk
pub(super) fn open(g: &Geometry, want: bool, log: &mut dyn FnMut(String)) -> Result<Option<Opened>> {
    let Some(p) = draft_file() else { return Ok(None) };
    if !want {
        log(format!("the drafter {} not loaded: drafts not asked for", p.display()));
        return Ok(None);
    }
    let d = Gguf::open(&p).map_err(|x| e(format!("NS_L3_DRAFT {}: {}", p.display(), x.0)))?;
    let bad = |m: String| e(format!("NS_L3_DRAFT {}: {m}", p.display()));
    if d.architecture() != "dflash" || d.meta("dflash.backbone").and_then(|v| v.as_str()) != Some("ling3_mla") {
        return Err(bad("not a Ling DSpark drafter (dflash, backbone ling3_mla)".into()));
    }
    let taps: Vec<u64> = d.meta("dflash.target_layers").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
    let same = meta_u(&d, "embedding_length") == Some(g.n_embd)
        && meta_u(&d, "attention.head_count") == Some(g.n_head)
        && meta_u(&d, "attention.kv_lora_rank") == Some(g.kv_lora)
        && meta_u(&d, "attention.key_length_mla") == Some(g.key_mla)
        && meta_u(&d, "attention.value_length_mla") == Some(g.value_mla)
        && meta_u(&d, "rope.dimension_count") == Some(g.n_rot)
        && meta_u(&d, "attention.q_lora_rank") == Some(g.q_lora)
        && taps.len() == 3
        && taps.last() == Some(&g.n_layer);
    if !same {
        return Err(bad(format!("its shapes or target layers {taps:?} are not this model's")));
    }
    if d.meta("dflash.sample_from_anchor").and_then(|v| v.as_u64()) == Some(0) || d.tensor("conf_proj.weight").is_none() || d.tensor("markov_w1.weight").is_none() {
        return Err(bad("the engine takes a drafter that drafts from its block's first row, with a confidence head and a Markov head".into()));
    }
    let halves = d.meta("dflash.rope.dimension_sections").and_then(|v| v.as_array()).is_some_and(|a| a.len() >= 2 && a[0].as_u64().unwrap_or(0) > 0 && a[1].as_u64().unwrap_or(0) > 0);
    if halves != g.rope_halves {
        return Err(bad("its rotated values are not laid out as the trunk's".into()));
    }
    let block = meta_u(&d, "block_size").unwrap_or(0) as usize;
    let window = meta_u(&d, "attention.sliding_window").unwrap_or(0) as usize;
    let n_layer = meta_u(&d, "block_count").unwrap_or(0) as usize;
    if !(2..=8).contains(&block) || window == 0 || n_layer == 0 {
        return Err(bad(format!("block {block}, window {window}, {n_layer} layers")));
    }
    let host: usize = d.tensors.iter().filter(|t| t.name.starts_with("markov_w1") || t.name.starts_with("conf_proj")).map(|t| t.bytes as usize).sum();
    // k_b and v_b as fp16 (twice their Q8_0 bytes) and the slots' padding: 64 MiB is room for both
    let weights = (d.total_bytes() as usize).saturating_sub(host) + (64 << 20);
    log(format!("the drafter {}: {n_layer} layers, blocks of {block}, window {window}, target layers {taps:?}; {:.2} GiB on the card", p.display(), gib(weights)));
    Ok(Some(Opened { file: d, weights, block, window, n_layer }))
}

/// One session's drafter state bytes (its rings)
pub(super) fn session_bytes(o: &Opened, g: &Geometry) -> usize {
    o.n_layer * 2 * ring_cap(o.window, o.block) * g.mla_row() as usize * 2
}

/// The shared snapshots' bytes for the KDA layers of `range` (`rows` the widest pass kept)
pub(super) fn snap_bytes(g: &Geometry, range: std::ops::Range<usize>, rows: usize) -> usize {
    let (h, d, kw) = (g.n_head as usize, g.kda_dim as usize, g.conv as usize);
    let one = h * d * d * 4 + 3 * (kw - 1) * h * d * 4;
    range.filter(|l| !g.is_mla(*l as u64)).count() * one * rows.saturating_sub(1)
}

/// The engine-wide KDA snapshots, each layer on its card
pub(super) fn shared_snaps(g: &Geometry, gpus: &[&Arc<Gpu>], rows: usize) -> Result<Snaps> {
    let (h, d, kw) = (g.n_head as usize, g.kda_dim as usize, g.conv as usize);
    let n = rows.saturating_sub(1).max(1);
    let shared = gpus
        .iter()
        .enumerate()
        .map(|(l, gpu)| {
            if g.is_mla(l as u64) {
                return Ok(None);
            }
            let cb = n * (kw - 1) * h * d * 4;
            Ok(Some(KdaSnap { s: DevBuf::new(gpu, n * h * d * d * 4)?, c: [DevBuf::new(gpu, cb)?, DevBuf::new(gpu, cb)?, DevBuf::new(gpu, cb)?] }))
        })
        .collect::<Result<Vec<_>>>()?;
    let log = std::env::var("NS_L3_DRAFT_LOG").ok().filter(|v| !v.is_empty()).map(|p| std::fs::OpenOptions::new().create(true).append(true).open(&p).map_err(|x| e(format!("NS_L3_DRAFT_LOG {p}: {x}"))))
        .transpose()?;
    Ok(Snaps { rows, shared, gen: AtomicU64::new(0), steps: Mutex::new(StepStats::default()), log: log.map(Mutex::new) })
}

/// A matrix of the drafter's file: [rows, cols] from its last two dimensions (the file pads every tensor to four); `src`
/// the file's row of each row (the rotated halves reordered into pairs), None: as stored
fn dmat(d: &Gguf, gpu: &Arc<Gpu>, name: &str, src: Option<&dyn Fn(usize) -> usize>, bytes: &mut u64) -> Result<Mat> {
    let t = d.tensor(name).ok_or_else(|| e(format!("the drafter: {name} missing")))?;
    let dims = t.dims();
    let (rows, cols) = match dims {
        [c] => (1, *c as usize),
        [.., r, c] => (*r as usize, *c as usize),
        [] => return Err(e(format!("the drafter: {name} has no shape"))),
    };
    let raw = d.read(t).map_err(|x| e(x.0))?;
    let rb = t.ty.bytes(cols as u64).ok_or_else(|| e(format!("the drafter: {name}: row size")))? as usize;
    if rb * rows != raw.len() {
        return Err(e(format!("the drafter: {name}: {} bytes for {rows} rows of {rb}", raw.len())));
    }
    let out = match src {
        Some(src) => {
            let mut o = vec![0u8; raw.len()];
            for r in 0..rows {
                let s = src(r);
                o[r * rb..(r + 1) * rb].copy_from_slice(&raw[s * rb..(s + 1) * rb]);
            }
            o
        }
        None => raw,
    };
    let buf = DevBuf::new(gpu, out.len() + 64)?;
    buf.write(0, &out)?;
    *bytes += out.len() as u64;
    Ok(Mat { buf, ty: t.ty, rows, cols })
}

/// fc [n_embd, 3 n_embd] split into its three column blocks: block k of every row (the stored blocks of a row cut at the
/// block boundary n_embd), each a matrix of its own
fn fc_split(d: &Gguf, gpu: &Arc<Gpu>, c: usize, bytes: &mut u64) -> Result<[Mat; 3]> {
    let t = d.tensor("fc.weight").ok_or_else(|| e("the drafter: fc.weight missing"))?;
    let dims = t.dims();
    if dims.len() < 2 || dims[dims.len() - 2] as usize != c || dims[dims.len() - 1] as usize != 3 * c || !c.is_multiple_of(t.ty.block().0) {
        return Err(e(format!("the drafter: fc.weight {dims:?} {}: [{c}, {}] expected", t.ty.name(), 3 * c)));
    }
    let raw = d.read(t).map_err(|x| e(x.0))?;
    let part = t.ty.bytes(c as u64).ok_or_else(|| e("fc row size"))? as usize;
    let mk = |k: usize| -> Result<Mat> {
        let mut o = vec![0u8; c * part];
        for r in 0..c {
            o[r * part..(r + 1) * part].copy_from_slice(&raw[(r * 3 + k) * part..(r * 3 + k + 1) * part]);
        }
        let buf = DevBuf::new(gpu, o.len() + 64)?;
        buf.write(0, &o)?;
        Ok(Mat { buf, ty: t.ty, rows: c, cols: c })
    };
    *bytes += raw.len() as u64;
    Ok([mk(0)?, mk(1)?, mk(2)?])
}

fn dvec(d: &Gguf, gpu: &Arc<Gpu>, name: &str, n: usize) -> Result<DevBuf> {
    let v = host_vecd(d, name, n)?;
    DevBuf::from_f32(gpu, &v)
}

fn host_vecd(d: &Gguf, name: &str, n: usize) -> Result<Vec<f32>> {
    let t = d.tensor(name).ok_or_else(|| e(format!("the drafter: {name} missing")))?;
    if t.ty != GType::F32 || t.elements() as usize != n {
        return Err(e(format!("the drafter: {name}: float32 [{n}] expected")));
    }
    let raw = d.read(t).map_err(|x| e(x.0))?;
    Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// The drafter onto its card (the last), the silo's expert products checked for its experts' types
pub(super) fn load(o: Opened, g: &Geometry, k: &'static ffi::Api, gpu: &Arc<Gpu>, card: usize, log: &mut dyn FnMut(String)) -> Result<DSpark> {
    let t0 = Instant::now();
    let d = &o.file;
    let c = g.n_embd as usize;
    let mut bytes = 0u64;
    let silo = k.silo.as_ref().ok_or_else(|| e("the drafter's experts need the ling3 silo (dist/silo/libnextsycl-ling3.so)"))?;
    let api = nextsycl_core::api()?;
    let rs = api.symbol("ns_llm_ling3_ds_ring_store");
    if rs.is_null() {
        return Err(e("ns_llm_ling3_ds_ring_store is not in the kernel library (rebuild it: ./build.sh kernels)"));
    }
    let ff = meta_u(d, "expert_feed_forward_length").unwrap_or(0) as usize;
    let ne = meta_u(d, "expert_count").unwrap_or(0) as usize;
    let (lat, rd, kl, nope, vl, nh) = (g.kv_lora as usize, g.n_rot as usize, g.key_mla as usize, (g.key_mla - g.n_rot) as usize, g.value_mla as usize, g.n_head as usize);
    let mut layers = Vec::with_capacity(o.n_layer);
    for l in 0..o.n_layer {
        let n = |s: &str| format!("blk.{l}.{s}.weight");
        let halves = g.rope_halves;
        let qb_src = move |r: usize| if halves { halves_row(r, kl, nope, rd) } else { r };
        let kv_src = move |r: usize| if halves { halves_row(r, lat + rd, lat, rd) } else { r };
        // the experts: [gate | up | down] a slot, each part 256-aligned, every expert in VRAM
        let te = |s: &str| d.tensor(&n(s)).ok_or_else(|| e(format!("the drafter: {} missing", n(s))));
        let (tg, tu, td) = (te("ffn_gate_exps")?, te("ffn_up_exps")?, te("ffn_down_exps")?);
        let stride = |t: &nextsycl_gguf::Tensor| -> Result<usize> {
            let dm = t.dims();
            if dm.len() < 3 || dm[dm.len() - 3] as usize != ne {
                return Err(e(format!("the drafter: {}: {dm:?}, {ne} experts expected", t.name)));
            }
            Ok(t.ty.bytes(dm[dm.len() - 2] * dm[dm.len() - 1]).ok_or_else(|| e("expert size"))? as usize)
        };
        let (sg, su, sd) = (stride(tg)?, stride(tu)?, stride(td)?);
        let (off_up, off_down) = (sg.next_multiple_of(256), sg.next_multiple_of(256) + su.next_multiple_of(256));
        let slot = off_down + sd.next_multiple_of(256);
        // SAFETY: plain queries of the silo's tables.
        let ok = unsafe { (silo.gu_supported)(tg.ty.code() as i32, tu.ty.code() as i32, c as i64) != 0 && (silo.supported)(td.ty.code() as i32, ff as i64) != 0 };
        if !ok {
            return Err(e(format!("the drafter's experts ({} / {} / {}): the silo has no products for them (an older silo: rebuild it)", tg.ty.name(), tu.ty.name(), td.ty.name())));
        }
        let ex = DevBuf::new(gpu, ne * slot + 64)?;
        let mut tmp = vec![0u8; slot];
        for x in 0..ne {
            tmp.fill(0);
            d.read_into(tg, (x * sg) as u64, &mut tmp[..sg]).map_err(|y| e(y.0))?;
            d.read_into(tu, (x * su) as u64, &mut tmp[off_up..off_up + su]).map_err(|y| e(y.0))?;
            d.read_into(td, (x * sd) as u64, &mut tmp[off_down..off_down + sd]).map_err(|y| e(y.0))?;
            ex.write(x * slot, &tmp)?;
        }
        bytes += (ne * slot) as u64;
        let mut lb = 0u64;
        layers.push(DLayer {
            attn_norm: dvec(d, gpu, &n("attn_norm"), c)?,
            qa: dmat(d, gpu, &n("attn_q_a"), None, &mut lb)?,
            qa_norm: dvec(d, gpu, &n("attn_q_a_norm"), g.q_lora as usize)?,
            qb: dmat(d, gpu, &n("attn_q_b"), Some(&qb_src), &mut lb)?,
            kva: dmat(d, gpu, &n("attn_kv_a_mqa"), Some(&kv_src), &mut lb)?,
            kva_norm: dvec(d, gpu, &n("attn_kv_a_norm"), lat)?,
            kb: half_tensor(d, gpu, k, &n("attn_k_b"), nh * lat * nope, &mut lb)?,
            vb: half_tensor(d, gpu, k, &n("attn_v_b"), nh * vl * lat, &mut lb)?,
            gate: dmat(d, gpu, &n("attn_gate"), None, &mut lb)?,
            o: dmat(d, gpu, &n("attn_output"), None, &mut lb)?,
            ffn_norm: dvec(d, gpu, &n("ffn_norm"), c)?,
            router: dmat(d, gpu, &n("ffn_gate_inp"), None, &mut lb)?,
            bias: host_vecd(d, &format!("blk.{l}.exp_probs_b.bias"), ne)?,
            ex,
            slot,
            off_up,
            off_down,
            tys: [tg.ty, tu.ty, td.ty],
            ff,
            shared: Dense {
                gate: dmat(d, gpu, &n("ffn_gate_shexp"), None, &mut lb)?,
                up: dmat(d, gpu, &n("ffn_up_shexp"), None, &mut lb)?,
                down: dmat(d, gpu, &n("ffn_down_shexp"), None, &mut lb)?,
                lim: 0.0,
            },
        });
        bytes += lb;
    }
    for dl in &layers {
        if dl.qa.cols != c || dl.kva.rows != lat + rd || dl.qb.rows != nh * kl || dl.gate.rows != nh || dl.gate.ty != GType::F32 || dl.router.rows != ne || dl.router.ty != GType::F32 {
            return Err(e("the drafter: a layer of other shapes than the trunk's MLA"));
        }
    }
    let fc = fc_split(d, gpu, c, &mut bytes)?;
    let w1t = d.tensor("markov_w1.weight").ok_or_else(|| e("the drafter: markov_w1.weight missing"))?;
    let rank = *w1t.dims().last().unwrap_or(&0) as usize;
    let w1 = d.read(w1t).map_err(|x| e(x.0))?;
    if host_row(&w1, w1t.ty, rank, 0).is_none() || w1.len() != w1t.ty.bytes(rank as u64).unwrap_or(0) as usize * g.n_vocab as usize {
        return Err(e(format!("the drafter: markov_w1 {} [{}, {rank}]: Q8_0 / F16 / F32 of the vocabulary's rows expected", w1t.ty.name(), g.n_vocab)));
    }
    let w2 = dmat(d, gpu, "markov_w2.weight", None, &mut bytes)?;
    if w2.cols != rank || w2.rows != g.n_vocab as usize || d.tensor("markov_w2.bias").is_some() {
        return Err(e("the drafter: markov_w2 is not [vocabulary, rank] without a bias"));
    }
    let conf_w = host_vecd(d, "conf_proj.weight", c + rank)?;
    let conf_b = host_vecd(d, "conf_proj.bias", 1)?[0];
    let taps_v: Vec<usize> = d.meta("dflash.target_layers").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64().map(|v| v as usize)).collect()).unwrap_or_default();
    let mask = d.meta("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u64()).ok_or_else(|| e("the drafter: no tokenizer.ggml.mask_token_id"))? as u32;
    let acc = DevBuf::f32(gpu, FEED_MAX * c)?;
    let drafts = draft_count().min(o.block);
    let ds = DSpark {
        layers,
        fc,
        enc_norm: dvec(d, gpu, "enc.output_norm.weight", c)?,
        out_norm: dvec(d, gpu, "output_norm.weight", c)?,
        w1,
        w1_ty: w1t.ty,
        w2,
        conf_w,
        conf_b,
        rank,
        block: o.block,
        window: o.window,
        taps: [taps_v[0], taps_v[1], taps_v[2]],
        n_expert: ne,
        used: meta_u(d, "expert_used_count").unwrap_or(0) as usize,
        groups: meta_u(d, "expert_group_count").unwrap_or(1) as usize,
        group_used: meta_u(d, "expert_group_used_count").unwrap_or(1) as usize,
        scale: d.meta("dflash.expert_weights_scale").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
        eps: d.meta("dflash.attention.layer_norm_rms_epsilon").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
        mask,
        card,
        drafts,
        pmin: draft_pmin(),
        acc,
        // SAFETY: the symbol is declared in kernels/llm/ling3/dspark.h with this signature.
        ring_store: unsafe { std::mem::transmute::<*mut std::ffi::c_void, unsafe extern "C" fn(*mut std::ffi::c_void, *const f32, *const f32, f32, *mut u16, i64, i64, i64, i64, i64, f32) -> std::ffi::c_int>(rs) },
        bytes,
        stats: Mutex::new(Stats::default()),
    };
    if ds.used == 0 || ds.used > ds.n_expert || ds.window == 0 {
        return Err(e("the drafter: its routing or window metadata"));
    }
    log(format!("the drafter loaded on {} in {:.1} s ({:.2} GiB): up to {} drafts a step, stopping under confidence {:.2}{}", gpu.name, t0.elapsed().as_secs_f64(), gib(bytes as usize),
                ds.drafts, ds.pmin, if shadow_on() { "; NS_L3_DRAFT_SHADOW: plain decode, the drafter run beside it" } else { "" }));
    Ok(ds)
}

impl DSpark {
    fn w1_row(&self, tok: u32) -> Result<Vec<f32>> {
        host_row(&self.w1, self.w1_ty, self.rank, tok as usize).ok_or_else(|| e(format!("the drafter: token {tok} outside markov_w1")))
    }
}

impl Ling<'_> {
    /// Whether the drafter is loaded
    pub fn has_drafter(&self) -> bool {
        self.ds.is_some()
    }

    /// Whether the drafter drafts (loaded, NS_L3_DRAFTS above 0, not shadowing)
    fn drafter_on(&self) -> bool {
        self.ds.as_ref().is_some_and(|d| d.drafts > 0) && !shadow_on()
    }

    /// Whether a decoder asking for drafts gets them (the drafter's, or copy drafts)
    pub(super) fn drafts_on(&self) -> bool {
        self.drafter_on() || (self.echo_rows >= 2 && !shadow_on())
    }

    /// The copy chain for the next step (None: the drafter's drafts or plain decode), the echo's chain kept for the record
    fn plan_copy(&self, s: &Session, dd: &mut DecDraft) -> Option<Vec<u32>> {
        dd.chain.clear();
        let ec = dd.echo.as_ref().filter(|_| self.echo_rows >= 2)?;
        let depth = (self.echo_rows - 1).min(s.max_ctx.saturating_sub(s.pos + 1));
        if depth == 0 {
            return None;
        }
        let ch = ec.chain(depth);
        let k = dd.plan.cut(&ch, depth, self.drafter_on());
        let pick = (k > 0).then(|| ch[..k].iter().map(|v| v.tok).collect());
        dd.chain = ch;
        pick
    }

    /// y [t, rows] = x [t, cols] . W^T for a float32 matrix, the rows at once (the trunk's products of float32 matrices go a row
    /// at a time at decode widths for its verify rows' exactness; the drafter's need no such thing)
    fn gemm32(&self, cd: &Card, w: &Mat, x: &DevBuf, t: usize, y: &DevBuf) -> Result<()> {
        if w.ty != GType::F32 || x.floats() < t * w.cols || y.floats() < t * w.rows {
            return Err(e("gemm32: a float32 matrix and room for the rows"));
        }
        // SAFETY: sizes checked above; w holds rows * cols floats.
        ffi::check(unsafe { (self.k.gemm)(cd.gpu.raw(), t as i64, w.rows as i64, w.cols as i64, x.fp(), w.cols as i64, w.buf.fp(), y.fp(), w.rows as i64, 0) }, "gemm (drafter)")
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_eps(&self, cd: &Card, x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize, c: usize, eps: f32) -> Result<()> {
        // SAFETY: x, y hold rows * c floats and w c floats (the callers' sizes).
        ffi::check(unsafe { (self.k.rms_norm)(cd.gpu.raw(), x.fp(), w.fp(), y.fp(), rows as i64, c as i64, eps) }, "rms_norm (drafter)")
    }

    /// At the top of trunk layer `l` (and with l = n_layer after the last): when it is one of the drafter's taps, the
    /// fc block of that tap on the pass's last rows (feed_rows) into the sum (the first tap writes it)
    pub(super) fn ds_tap(&self, l: usize, x: &DevBuf, t: usize) -> Result<()> {
        let Some(d) = &self.ds else { return Ok(()) };
        let Some(k) = d.taps.iter().position(|&v| v == l) else { return Ok(()) };
        let c = self.g.n_embd as usize;
        let cd = &self.cards[d.card];
        let (r0, n) = feed_rows(t);
        let xv = x.view(r0 * c * 4, n * c * 4)?;
        let acc = d.acc.view(0, n * c * 4)?;
        if k == 0 {
            return self.matmul(cd, &d.fc[0], &xv, n, &acc);
        }
        let a = cd.ar();
        let m = a.mark();
        let y = a.f32(n * c)?;
        self.matmul(cd, &d.fc[k], &xv, n, &y)?;
        self.add(cd, &acc, &y, n * c)?;
        a.rewind(m);
        Ok(())
    }

    /// After a pass of `t` rows at p0 (the taps summed): its last rows' context - the sum normed, each drafter layer's
    /// kv_a on it, the latent normed and rotated at the position - into the session's rings
    pub(super) fn ds_inject(&self, s: &Session, t: usize, p0: usize) -> Result<()> {
        let (Some(d), Some(st)) = (&self.ds, &s.ds) else { return Ok(()) };
        let g = &self.g;
        let (c, lat, rd, cr) = (g.n_embd as usize, g.kv_lora as usize, g.n_rot as usize, g.mla_row() as usize);
        let cd = &self.cards[d.card];
        let a = cd.ar();
        let m = a.mark();
        let (r0, n) = feed_rows(t);
        let en = a.f32(n * c)?;
        self.rms_eps(cd, &d.acc.view(0, n * c * 4)?, &d.enc_norm, &en, n, c, d.eps)?;
        let kvs: Vec<DevBuf> = d.layers.iter().map(|_| a.f32(n * cr)).collect::<Result<_>>()?;
        let mats: Vec<(&Mat, &DevBuf)> = d.layers.iter().zip(&kvs).map(|(dl, kv)| (&dl.kva, kv)).collect();
        self.products(cd, &en, n, &mats)?;
        for ((dl, kv), ring) in d.layers.iter().zip(&kvs).zip(&st.rings) {
            // SAFETY: kv n rows of cr floats; the ring 2 x cap rows of cr halves (every slot the kernel writes is inside it).
            ffi::check(unsafe { (d.ring_store)(cd.gpu.raw(), kv.fp(), dl.kva_norm.fp(), d.eps, ring.ptr().cast(), n as i64, lat as i64, rd as i64, (p0 + r0) as i64, st.cap as i64,
                                               g.rope_base as f32) }, "ds_ring_store")?;
        }
        a.rewind(m);
        Ok(())
    }

    /// A session's drafter state
    pub(super) fn ds_state(&self) -> Result<Option<DsState>> {
        let Some(d) = &self.ds else { return Ok(None) };
        let gpu = &self.cards[d.card].gpu;
        let cap = ring_cap(d.window, d.block);
        let row = self.g.mla_row() as usize * 2;
        let rings = d.layers.iter().map(|_| {
            let b = DevBuf::new(gpu, 2 * cap * row)?;
            b.fill(0)?;
            Ok(b)
        }).collect::<Result<Vec<_>>>()?;
        Ok(Some(DsState { rings, cap }))
    }

    /// One session's rings into another's (the slots of a ring are its positions: the copy is the whole ring)
    pub(super) fn ds_copy(&self, dst: &Session, src: &Session) -> Result<()> {
        if let (Some(a), Some(b)) = (&dst.ds, &src.ds) {
            for (x, y) in a.rings.iter().zip(&b.rings) {
                x.copy_within(0, y, 0, y.len)?;
            }
        }
        Ok(())
    }

    /// The drafter's part of a checkpoint (the rings' first halves: every slot once), when it is loaded
    pub(super) fn ds_save(&self, s: &Session) -> Result<Vec<Vec<u8>>> {
        let Some(st) = &s.ds else { return Ok(Vec::new()) };
        st.rings.iter().map(|r| {
            let mut h = vec![0u8; r.len / 2];
            r.read(0, &mut h)?;
            Ok(h)
        }).collect()
    }

    /// The bytes `ds_save` takes (the prompt cache's room for a checkpoint)
    pub(super) fn ds_bytes(&self, s: &Session) -> usize {
        s.ds.as_ref().map_or(0, |st| st.rings.iter().map(|r| r.len / 2).sum())
    }

    /// The parts `ds_save` makes
    pub(super) fn ds_parts(&self) -> usize {
        self.ds.as_ref().map_or(0, |d| d.layers.len())
    }

    pub(super) fn ds_restore(&self, s: &Session, parts: &[Vec<u8>]) -> Result<()> {
        let Some(st) = &s.ds else { return Ok(()) };
        if parts.len() != st.rings.len() {
            return Err(e("a checkpoint of another layout"));
        }
        for (r, p) in st.rings.iter().zip(parts) {
            if p.len() * 2 != r.len {
                return Err(e("a checkpoint of another layout"));
            }
            r.write(0, p)?;
            r.write(p.len(), p)?;
        }
        Ok(())
    }

    /// The drafter's MoE on `t` rows: the router (its probabilities read back), the shared expert, every pick in one
    /// launch pair of the silo's products; out = moe + shared + res
    #[allow(clippy::too_many_arguments)]
    fn ds_moe(&self, cd: &Card, d: &DSpark, dl: &DLayer, hn: &DevBuf, res: &DevBuf, out: &DevBuf, t: usize) -> Result<()> {
        let c = self.g.n_embd as usize;
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let ne = d.n_expert;
        let lg = a.f32(t * ne)?;
        self.gemm32(cd, &dl.router, hn, t, &lg)?;
        let lgh = lg.to_f32()?;
        let (mut ptrs, mut ws, mut rk, mut tk): (Vec<u64>, Vec<f32>, Vec<i32>, Vec<i32>) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let li = d.layers.iter().position(|x| std::ptr::eq(x, dl)).unwrap_or(0);
        let mut uses = Vec::with_capacity(t * d.used);
        for tok in 0..t {
            for (r, (ex, w)) in route(&lgh[tok * ne..(tok + 1) * ne], &dl.bias, d.used, d.groups, d.group_used, true, d.scale, 1e-20).into_iter().enumerate() {
                uses.push(ex);
                ptrs.push(dl.ex.ptr() as u64 + (ex * dl.slot) as u64);
                ws.push(w);
                rk.push(r as i32);
                tk.push(tok as i32);
            }
        }
        {
            let mut st = d.stats.lock().unwrap();
            if st.uses.len() != d.layers.len() {
                st.uses = vec![vec![0; ne]; d.layers.len()];
            }
            for ex in uses {
                st.uses[li][ex] += 1;
            }
        }
        let n = ptrs.len();
        let sh = self.dense(cd, &dl.shared, hn, t)?;
        let plane = t * c;
        let ys = a.f32(d.used * plane)?;
        let meta = a.bytes(n * 20)?;
        let mut mb: Vec<u8> = Vec::with_capacity(n * 20);
        mb.extend(ptrs.iter().flat_map(|p| p.to_le_bytes()));
        mb.extend(ws.iter().flat_map(|v| v.to_le_bytes()));
        mb.extend(rk.iter().flat_map(|v| v.to_le_bytes()));
        mb.extend(tk.iter().flat_map(|v| v.to_le_bytes()));
        meta.write_async(0, &mb)?;
        let h = a.f32(n * dl.ff)?;
        let silo = self.k.silo.as_ref().ok_or_else(|| e("the drafter needs the silo"))?;
        let p = meta.ptr().cast::<u8>().cast_const();
        // SAFETY: the upload holds n addresses (each an expert slot of dl.ex), weights, ranks and rows (each below t); h n x ff floats;
        // ys used planes of t rows; hn t rows of c floats.
        unsafe {
            let (bases, w, rkp, tok) = (p.cast::<u64>(), p.add(n * 8).cast::<f32>(), p.add(n * 12).cast::<i32>(), p.add(n * 16).cast::<i32>());
            ffi::check((silo.gu)(raw, dl.tys[0].code() as i32, dl.tys[1].code() as i32, bases, dl.off_up as i64, hn.fp().cast_const(), tok, h.fp(), n as i64, dl.ff as i64, c as i64, 0.0),
                       "drafter expert gu")?;
            ffi::check((silo.down)(raw, dl.tys[2].code() as i32, bases, dl.off_down as i64, h.fp().cast_const(), w, rkp, tok, ys.fp(), plane as i64, n as i64, c as i64, dl.ff as i64),
                       "drafter expert down")?;
            ffi::check((self.k.moe_sum)(raw, ys.fp().cast_const(), d.used as i64, sh.fp().cast_const(), res.fp().cast_const(), out.fp(), plane as i64), "drafter moe_sum")?;
        }
        Ok(())
    }

    /// Up to `k` drafts after `anchor` (committed at s.pos, not fed): the drafter's pass over its block, then the chain a row
    /// at a time while the confidence head is at or above `pmin`. The drafts, and the confidences computed. The caller holds
    /// the work lock
    fn ds_draft(&self, s: &Session, anchor: u32, k: usize, pmin: f32) -> Result<(Vec<u32>, Vec<f32>)> {
        let (Some(d), Some(st)) = (&self.ds, &s.ds) else { return Ok((Vec::new(), Vec::new())) };
        let k = k.min(d.block).min(s.max_ctx.saturating_sub(s.pos + 1));
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let t0 = Instant::now();
        let g = &self.g;
        let (c, nh, kl, nope, rd, lat, vl, cr, ql) =
            (g.n_embd as usize, g.n_head as usize, g.key_mla as usize, (g.key_mla - g.n_rot) as usize, g.n_rot as usize, g.kv_lora as usize, g.value_mla as usize, g.mla_row() as usize, g.q_lora as usize);
        let (rows, p0) = (d.block, s.pos);
        let base = g.rope_base as f32;
        let scale = 1.0 / (kl as f32).sqrt();
        let cd = &self.cards[d.card];
        let a = cd.ar();
        let raw = cd.gpu.raw();
        let m0 = a.mark();
        let mut toks = vec![d.mask; rows];
        toks[0] = anchor;
        let x = self.embed(cd, &toks)?;
        let (lo, nk) = block_keys(p0, rows, d.window);
        for (dl, ring) in d.layers.iter().zip(&st.rings) {
            let m = a.mark();
            let xn = a.f32(rows * c)?;
            self.rms_eps(cd, &x, &dl.attn_norm, &xn, rows, c, d.eps)?;
            let (qa, kv, gt) = (a.f32(rows * ql)?, a.f32(rows * cr)?, a.f32(rows * nh)?);
            self.products(cd, &xn, rows, &[(&dl.qa, &qa), (&dl.kva, &kv)])?;
            self.gemm32(cd, &dl.gate, &xn, rows, &gt)?;
            self.rms_eps(cd, &qa, &dl.qa_norm, &qa, rows, ql, d.eps)?;
            let q = a.f32(rows * nh * kl)?;
            self.matmul(cd, &dl.qb, &qa, rows, &q)?;
            let oh = a.f32(rows * nh * vl)?;
            let win = ring.view(ring_slot(lo, st.cap) * cr * 2, nk * cr * 2)?;
            let (kb, vb) = (dl.kb.ptr().cast::<u16>().cast_const(), dl.vb.ptr().cast::<u16>().cast_const());
            // SAFETY: kv rows x cr floats, the ring 2 x cap rows (slots inside it); q rows of nh heads of kl, the rotated part at nope; each row's q
            // and out views; the window nk rows of the ring (lo's slot + nk <= 2 x cap); oh rows x nh x vl, gt rows x nh.
            unsafe {
                ffi::check((d.ring_store)(raw, kv.fp(), dl.kva_norm.fp(), d.eps, ring.ptr().cast(), rows as i64, lat as i64, rd as i64, p0 as i64, st.cap as i64, base), "ds_ring_store")?;
                ffi::check((self.k.rope)(raw, q.fp(), rows as i64, nh as i64, (nh * kl) as i64, kl as i64, nope as i64, rd as i64, p0 as i64, base, 1.0, 0.0, 1.0, 0.0, 0.0, std::ptr::null_mut(), 0, 0),
                           "rope q (drafter)")?;
                for r in 0..rows {
                    let (qr, or) = (q.view(r * nh * kl * 4, nh * kl * 4)?, oh.view(r * nh * vl * 4, nh * vl * 4)?);
                    ffi::check((self.k.mla_decode)(raw, qr.fp(), kb, vb, win.ptr().cast::<u16>().cast_const(), or.fp(), 1, nh as i64, nk as i64 - 1, scale), "mla_decode (drafter)")?;
                }
                ffi::check((self.k.head_gate)(raw, oh.fp(), gt.fp(), rows as i64, nh as i64, vl as i64), "head_gate (drafter)")?;
            }
            let h = a.f32(rows * c)?;
            self.matmul(cd, &dl.o, &oh, rows, &h)?;
            self.add(cd, &h, &x, rows * c)?;
            let hn = a.f32(rows * c)?;
            self.rms_eps(cd, &h, &dl.ffn_norm, &hn, rows, c, d.eps)?;
            self.ds_moe(cd, d, dl, &hn, &h, &x, rows)?;
            a.rewind(m);
        }
        let hid = a.f32(rows * c)?;
        self.rms_eps(cd, &x, &d.out_norm, &hid, rows, c, d.eps)?;
        let hh = hid.to_f32()?;
        let v = self.head.rows;
        let sel = a.bytes(4)?;
        let mk_dev = a.f32(d.rank)?;
        let bias = a.f32(v)?;
        let mut logits: Option<DevBuf> = None;
        let (mut drafts, mut confs) = (Vec::with_capacity(k), Vec::with_capacity(k));
        let mut prev = anchor;
        for i in 0..k {
            let mk = d.w1_row(prev)?;
            let conf = confidence(&d.conf_w, d.conf_b, &hh[i * c..(i + 1) * c], &mk);
            confs.push(conf);
            if conf < pmin {
                break;
            }
            if logits.is_none() {
                // the trunk's head on the rows that may draft, once
                let lb = a.f32(k * v)?;
                self.matmul(cd, &self.head, &hid.view(0, k * c * 4)?, k, &lb)?;
                logits = Some(lb);
            }
            let lb = logits.as_ref().unwrap().view(i * v * 4, v * 4)?;
            mk_dev.write_async(0, &mk.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            self.matmul(cd, &d.w2, &mk_dev, 1, &bias)?;
            self.add(cd, &lb, &bias, v)?;
            // SAFETY: lb v floats; sel one index.
            ffi::check(unsafe { (self.k.topk)(raw, lb.fp().cast_const(), sel.ptr().cast::<i32>(), 1, v as i64, v as i64, 1) }, "topk (drafter)")?;
            let mut b4 = [0u8; 4];
            sel.read(0, &mut b4)?;
            let y = u32::from_le_bytes(b4);
            drafts.push(y);
            prev = y;
        }
        a.rewind(m0);
        let mut stt = d.stats.lock().unwrap();
        stt.passes += 1;
        stt.secs += t0.elapsed().as_secs_f64();
        if drafts.len() < k {
            stt.stopped += 1;
        }
        Ok((drafts, confs))
    }

    /// A decode step with drafts: [token, drafts] in one pass, each row's token drawn as plain sampling would (a draw a
    /// committed token: the rows after the first miss are not drawn), the drafts kept while they match; the rejected rows
    /// rolled back before the work lock goes; then the drafts for the next step
    pub(super) fn ds_step(&self, s: &mut Session, dec: &mut Decoder, smp: &mut dyn Sampler, tap: Tap) -> Result<Vec<u32>> {
        let _w = self.work.lock().unwrap();
        // copy drafts: the chain planned at the last step's end (the drafter then made no drafts), else now
        if !dec.ds.planned && dec.next.is_some() {
            dec.ds.copy = self.plan_copy(s, &mut dec.ds);
        }
        dec.ds.planned = false;
        let copy = dec.ds.copy.take().filter(|c| !c.is_empty() && s.pos + 1 + c.len() <= s.max_ctx);
        let chain = std::mem::take(&mut dec.ds.chain);
        let fed = dec.next.is_some();
        let (mut pass_ms, p0) = (0.0, s.pos);
        let mut rows_n = 1;
        let out = match (dec.logits.take(), dec.next.take()) {
            (Some(l), _) => vec![smp.sample(&l)],
            (None, Some(x)) => {
                let mut rows = vec![x];
                let room = s.max_ctx.saturating_sub(s.pos + 1);
                match &copy {
                    Some(c) => {
                        rows.extend_from_slice(c);
                        dec.ds.drafts.clear();
                    }
                    None => rows.extend(dec.ds.drafts.drain(..).take(room)),
                }
                rows_n = rows.len();
                let tp = Instant::now();
                let logits = self.pass_locked(s, &rows, rows.len(), tap)?;
                let mut out = Vec::with_capacity(rows.len());
                for (i, l) in logits.iter().enumerate() {
                    let y = smp.sample(l);
                    out.push(y);
                    if i + 1 < rows.len() {
                        dec.drafted += 1;
                        if y == rows[i + 1] {
                            dec.accepted += 1;
                            continue;
                        }
                    }
                    break;
                }
                if out.len() < rows.len() {
                    self.rollback(s, out.len())?;
                }
                pass_ms = tp.elapsed().as_secs_f64() * 1e3;
                let mut st = self.snap.steps.lock().unwrap();
                let nd = (rows.len() - 1).min(7);
                st.steps[nd] += 1;
                st.kept[nd] += (out.len() - 1) as u64;
                st.hist[(out.len() - 1).min(7)] += 1;
                st.pass_secs[rows.len().min(7)] += pass_ms * 1e-3;
                st.pass_n[rows.len().min(7)] += 1;
                if copy.is_some() {
                    st.copy_steps += 1;
                    st.copy_drafts += (rows.len() - 1) as u64;
                    st.copy_kept += (out.len() - 1) as u64;
                    dec.ds.copied += (rows.len() - 1) as u64;
                    dec.ds.copy_kept += (out.len() - 1) as u64;
                }
                out
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        let tail = *out.last().unwrap();
        dec.next = Some(tail);
        // copy drafts: the echo's record (this step's chain against what it committed) and the planner's measurements, then the
        // next step's plan - before the drafter, which makes no drafts for a copy step
        if let Some(ec) = dec.ds.echo.as_mut() {
            ec.extend(&out);
            if fed {
                dec.ds.plan.record(&chain, &out);
                dec.ds.plan.note(copy.is_some(), rows_n, out.len(), pass_ms);
            }
            dec.ds.copy = self.plan_copy(s, &mut dec.ds);
            dec.ds.planned = true;
        }
        let td = Instant::now();
        let mut confs = Vec::new();
        match &self.ds {
            Some(d) if dec.ds.copy.is_none() && self.drafter_on() => {
                let (drafts, cf) = self.ds_draft(s, tail, d.drafts, d.pmin)?;
                dec.ds.drafts = drafts;
                confs = cf;
                if dec.ds.echo.is_some() {
                    dec.ds.plan.note_draft(td.elapsed().as_secs_f64() * 1e3);
                }
            }
            _ => dec.ds.drafts.clear(),
        }
        if let Some(f) = &self.snap.log {
            use std::io::Write;
            let _ = writeln!(f.lock().unwrap(), "step pos={p0} kind={} rows={rows_n} kept={} pass_ms={pass_ms:.2} draft_ms={:.2} next={} confs={}", if copy.is_some() { "copy" } else { "draft" },
                             out.len() - 1, td.elapsed().as_secs_f64() * 1e3, dec.ds.copy.as_ref().map_or(dec.ds.drafts.len(), |c| c.len()),
                             confs.iter().map(|c| format!("{c:.3}")).collect::<Vec<_>>().join(","));
        }
        Ok(out)
    }

    /// NS_L3_DRAFT_SHADOW (debug, plain decode): the drafter's whole block of drafts after `anchor` and its confidences, logged
    pub(super) fn ds_shadow(&self, s: &Session, anchor: u32) -> Result<()> {
        let Some(d) = self.ds.as_ref().filter(|_| shadow_on()) else { return Ok(()) };
        let _w = self.work.lock().unwrap();
        let t0 = Instant::now();
        let (drafts, confs) = self.ds_draft(s, anchor, d.block, f32::NEG_INFINITY)?;
        if let Some(f) = &self.snap.log {
            use std::io::Write;
            let _ = writeln!(f.lock().unwrap(), "shadow pos={} anchor={anchor} ms={:.2} drafts={} confs={}", s.pos, t0.elapsed().as_secs_f64() * 1e3,
                             drafts.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","), confs.iter().map(|c| format!("{c:.4}")).collect::<Vec<_>>().join(","));
        }
        Ok(())
    }

    /// The drafter's lines for the run's report
    pub(super) fn ds_lines(&self) -> Vec<String> {
        let mut v = Vec::new();
        if self.ds.is_some() || self.echo_rows >= 2 {
            let st = self.snap.steps.lock().unwrap();
            let steps: Vec<String> = (0..8).filter(|i| st.steps[*i] > 0).map(|i| format!("{i}: {} steps kept {:.2}", st.steps[i], st.kept[i] as f64 / st.steps[i] as f64)).collect();
            let hist: Vec<String> = (0..8).filter(|i| st.hist[*i] > 0).map(|i| format!("{i}: {}", st.hist[i])).collect();
            let widths: Vec<String> = (1..8).filter(|i| st.pass_n[*i] > 0).map(|i| format!("{i} rows {:.1} ms ({})", 1e3 * st.pass_secs[i] / st.pass_n[i] as f64, st.pass_n[i])).collect();
            v.push(format!("[drafting steps by drafts: {}; steps by drafts kept: {}; verify passes {}; copy steps {} ({} of {} copy drafts kept)]", steps.join(", "), hist.join(", "),
                           widths.join(", "), st.copy_steps, st.copy_kept, st.copy_drafts));
        }
        let Some(d) = &self.ds else { return v };
        let st = d.stats.lock().unwrap();
        v.push(format!("[drafter: {} passes, {:.2} ms each; {} stopped by the confidence head (bar {:.2}) before {} drafts]", st.passes, 1e3 * st.secs / st.passes.max(1) as f64,
                       st.stopped, d.pmin, d.drafts));
        // how much of each layer's picks its 32 / 64 / 96 most used experts took
        let cover: Vec<String> = st.uses.iter().enumerate().map(|(l, u)| {
            let mut s: Vec<u64> = u.clone();
            s.sort_by(|a, b| b.cmp(a));
            let all = s.iter().sum::<u64>().max(1) as f64;
            let top = |n: usize| 100.0 * s.iter().take(n).sum::<u64>() as f64 / all;
            format!("layer {l} {:.0}/{:.0}/{:.0}%", top(32), top(64), top(96))
        }).collect();
        if !cover.is_empty() {
            v.push(format!("[the drafter's experts, the share of picks of each layer's 32 / 64 / 96 most used: {}]", cover.join(", ")));
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_of_cap_positions_is_rows_in_a_row() {
        let (window, block) = (2048, 5);
        let cap = ring_cap(window, block);
        assert!(cap >= window + block, "the block's keys and the window fit: {cap}");
        for p0 in [0usize, 7, 2047, 2048, 2049, 4100, 123_457] {
            let (lo, nk) = block_keys(p0, block, window);
            assert_eq!(lo + nk, p0 + block);
            assert!(nk <= cap);
            // every key's row in the window view (from lo's slot) is one of the two rows its position was written to
            let first = ring_slot(lo, cap);
            assert!(first + nk <= 2 * cap, "the view stays inside the ring at {p0}");
            for (i, p) in (lo..lo + nk).enumerate() {
                let row = first + i;
                assert!(row == ring_slot(p, cap) || row == ring_slot(p, cap) + cap, "{p0}: position {p} at row {row}");
            }
        }
        // before the window has filled, a block reads every earlier position
        assert_eq!(block_keys(3, block, window), (0, 8));
        assert_eq!(block_keys(5000, block, window), (2952, 2053));
    }

    #[test]
    fn a_prompt_pass_feeds_its_last_window_and_a_decode_pass_all() {
        assert_eq!(feed_rows(1), (0, 1));
        assert_eq!(feed_rows(6), (0, 6));
        assert_eq!(feed_rows(2048), (0, 2048));
        assert_eq!(feed_rows(4096), (2048, 2048));
        // a block at the end of a prompt of chunks reads only rows its chunks fed: a key at q >= p0 - window lies in the last
        // FEED_MAX rows of the pass that held it (that pass ended at or before p0)
        let chunks = [4096usize, 4096, 37];
        let mut fed = vec![false; chunks.iter().sum()];
        let mut at = 0;
        for &t in &chunks {
            let (r0, n) = feed_rows(t);
            for f in fed.iter_mut().skip(at + r0).take(n) {
                *f = true;
            }
            at += t;
        }
        let (lo, _) = block_keys(at, 5, FEED_MAX);
        assert!(fed[lo..at].iter().all(|f| *f));
    }

    #[test]
    fn markov_rows_and_the_confidence_head() {
        // a Q8_0 row of 64: two blocks, d 0.5 and 2.0 (f16 0x3800, 0x4000)
        let mut raw = Vec::new();
        for (d, q) in [(0x3800u16, 3i8), (0x4000u16, -2i8)] {
            raw.extend(d.to_le_bytes());
            raw.extend(std::iter::repeat_n(q as u8, 32));
        }
        let r = host_row(&raw, GType::Q8_0, 64, 0).unwrap();
        assert_eq!(r.len(), 64);
        assert!((r[0] - 1.5).abs() < 1e-6 && (r[63] + 4.0).abs() < 1e-6);
        assert!(host_row(&raw, GType::Q8_0, 64, 1).is_none(), "past the rows");
        // sigmoid(w . [h; m] + b)
        let w = [1.0f32, -1.0, 0.5];
        let c = confidence(&w, 0.25, &[2.0, 1.0], &[2.0]);
        assert!((c - 1.0 / (1.0 + (-(2.0 - 1.0 + 1.0 + 0.25f32)).exp())).abs() < 1e-6);
    }

    #[test]
    fn the_drafters_routing_is_the_trunks_with_its_counts() {
        // 128 experts in 8 groups of 16, top 4 from the best 4 groups, x2.5 over the sum plus 1e-20 (llama.cpp-xylo's
        // load_hparams_ling3_mla): the picks come from 4 groups at most and the weights sum to 2.5
        let logits: Vec<f32> = (0..128).map(|i| ((i * 37 % 128) as f32 - 64.0) / 16.0).collect();
        let r = route(&logits, &[0.0; 128], 4, 8, 4, true, 2.5, 1e-20);
        assert_eq!(r.len(), 4);
        let groups: std::collections::BTreeSet<usize> = r.iter().map(|x| x.0 / 16).collect();
        assert!(groups.len() <= 4);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 2.5).abs() < 1e-5);
    }
}
