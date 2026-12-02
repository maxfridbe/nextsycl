//! The Agnes shared + 8 routed experts conversion of MiniMax H3 (Agnes-AI/Agnes-Video-H3-MoE: `init.json`, the step-60
//! router and rank-64 LoRA; built into one int8 ConvRot file per base by Winnougan's ComfyUI-H3-MoE,
//! `h3_moe_convert.py`). Blocks 15-34 run their MLP as
//!
//! ```text
//!   e   = argmax_e  normalize(h) . router[e]          h: the MLP's input (norm2 + scale/shift), router float32 [8, hidden]
//!   out = shared(h) + expert_e(h)                     each a SwiGLU MLP: fc2(silu(u) * w), [u | w] = fc1(h)
//! ```
//!
//! per token: one always-on shared expert of 3,072 neurons and one of eight private experts of 6,144 (9,216 active
//! against the dense MLP's 14,336), no weight on the chosen expert (h3_moe_apply.py H3MoEMLP.forward, the reference
//! shared_moe.py at inference). The experts are slices of the dense MLP's neurons with the LoRA merged and quantized
//! again (int8 ConvRot, group 256, a scale a row: the base's own format), so the products are the int8 ones; the block's
//! dense fc1 / fc2 are dropped.
//!
//! On the card, a block's MLP is: the router's scores (the H3 video silo's float32 kernel) read back; the tokens sorted by
//! expert on the host, each expert's rows padded to a multiple of `PAD` (a few row counts, so oneDNN keeps a few
//! primitives); the rows gathered once (the silo's gather) into the qkv buffer, which attention is done with; the shared
//! expert on every row in place; each expert's int8 products on its own rows; the experts' rows added back in token
//! order (the silo's scatter-add). Without the silo the scores are the shared bfloat16 linear and the rows move a run
//! at a time (slower; an argmax can differ on a near tie).
//!
//! The experts file is 16.9 GB, against the 4.6 GB of dense MLP it replaces - more than a 32 GB card holds beside
//! the rest. So by default each block's experts stay in pinned host memory and go to one of two card slots on the copy
//! queue while the block before runs (`stage`); `resident` keeps the first that many MoE blocks on the card instead.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::device::{Device, Pinned, Tensor};
use crate::dit::{Blocks, Scratch, Weight};
use crate::dtype::DType;
use crate::ops::{self, Int8Linear};
use crate::safetensors::Checkpoint;
use crate::{Ctx, Error, Result};

/// Each expert's rows go to the products in a multiple of this many (the padding rows repeat a real row, their results
/// are not used): at most `PAD - 1` rows of waste an expert, and the int8 GEMM sees few distinct row counts
pub const PAD: usize = 128;

/// Byte alignment of each matrix and scale inside a block's copy (the file packs them with 72-byte quantization records
/// between, so their offsets there are not aligned)
const ALIGN: usize = 256;

/// Host memory the streamed experts must leave free beside their pinned copies (the studio's floor for a further worker,
/// glue/serve/src/video/studio/slots.rs RAM_FLOOR_MB): pinned memory is locked, so a copy that does not fit must be refused
/// before it is taken - never left to the kernel's OOM killer
pub const HOST_FLOOR: u64 = 8 << 30;

/// Host memory a process may still pin, bytes: the host's MemAvailable and, under a cgroup memory limit (a container's,
/// a unit's), the limit less what the group holds (its reclaimable file cache counted as free), the least along the
/// group's ancestors; None when /proc/meminfo cannot be read
pub fn host_room() -> Option<u64> {
    let kb = |text: &str, key: &str| -> Option<u64> { text.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse::<u64>().ok() };
    let mut room = kb(&std::fs::read_to_string("/proc/meminfo").ok()?, "MemAvailable:")? * 1024;
    // cgroup v2: this process's group (a container sees its own as the root of /sys/fs/cgroup), then each parent
    let group = std::fs::read_to_string("/proc/self/cgroup").ok().and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::").map(str::to_string)))
        .unwrap_or_default();
    let mut dirs = vec![std::path::PathBuf::from("/sys/fs/cgroup")];
    let mut at = std::path::PathBuf::from("/sys/fs/cgroup");
    for part in group.trim().split('/').filter(|p| !p.is_empty()) {
        at.push(part);
        dirs.push(at.clone());
    }
    for d in dirs {
        let max = std::fs::read_to_string(d.join("memory.max")).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let cur = std::fs::read_to_string(d.join("memory.current")).ok().and_then(|v| v.trim().parse::<u64>().ok());
        if let (Some(max), Some(cur)) = (max, cur) {
            let file = std::fs::read_to_string(d.join("memory.stat")).ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("file ")?.trim().parse::<u64>().ok()))
                .unwrap_or(0);
            room = room.min(max.saturating_sub(cur.saturating_sub(file)));
        }
    }
    Some(room)
}

/// Whether `need` bytes of pinned copies fit in `room` (host_room) leaving `HOST_FLOOR`; the refusal says what to do
pub fn check_host(need: u64, room: Option<u64>) -> Result<()> {
    let g = |b: u64| b as f64 / (1u64 << 30) as f64;
    match room {
        Some(r) if need > 0 && r < need + HOST_FLOOR => Err(Error(format!(
            "moe: the experts of the streamed blocks need {:.1} GiB of pinned host memory and {:.1} GiB must stay free, \
             but the host has {:.1} GiB available now (MemAvailable, or this process's memory limit): free host memory first (another video \
             worker's pinned text encoder, a chat model with host tiers), keep more MoE blocks on the card (moe-resident), or run the dense model \
             (moe=0)",
            g(need), g(HOST_FLOOR), g(r)))),
        _ => Ok(()),
    }
}

/// The router's scores on the H3 video silo: (h bfloat16 [S, C], S, router float32 [E, C], out float32 [S, E]); true
/// when it ran
pub type LogitsFn = Box<dyn Fn(&Tensor, usize, &Tensor, &Tensor) -> Result<bool> + Send + Sync>;

/// dst row didx[i] += src row sidx[i], i < n, bfloat16 (dst, didx, src, sidx, n); true when it ran
pub type ScatterAddFn = Box<dyn Fn(&Tensor, &Tensor, &Tensor, &Tensor, usize) -> Result<bool> + Send + Sync>;

/// The H3 video silo's kernels the MoE runs on (video/h3/src/silo.rs `moe`)
pub struct Kernels {
    pub logits: LogitsFn,
    pub gather: crate::mpeg::GatherFn,
    pub scatter_add: ScatterAddFn,
}

/// Where a matrix and its scales sit, in the file and in a block's copy
#[derive(Clone, Copy, Debug)]
struct Mat {
    n: usize,
    k: usize,
    w_file: u64,
    s_file: u64,
    w_at: usize,
    s_at: usize,
}

/// One block's experts: per part (the shared expert, then the routed ones) its fc1 [2 width, hidden] and fc2 [hidden,
/// width], and the copy's size
#[derive(Clone, Debug)]
struct Layout {
    parts: Vec<[Mat; 2]>,
    bytes: usize,
}

enum Home {
    /// on the card for good
    Card(Tensor),
    /// in pinned host memory, staged to a card slot when the block runs
    Host(Pinned),
}

struct MoeBlock {
    layout: Layout,
    /// float32 [E, hidden], and the same in bfloat16 (the shared linear's scores, without the silo)
    router: Tensor,
    router16: Tensor,
    home: Home,
}

/// The two card slots the streamed blocks' experts take turns in
struct Stage {
    slots: [Tensor; 2],
    state: Mutex<StageState>,
}

struct StageState {
    held: [usize; 2],
    in_flight: Option<usize>,
    current: usize,
}

/// Grown-on-demand card buffers of the MLP: the scores, the index lists, and the gathered / expert rows when the qkv
/// buffer is too short for them (a short sequence)
#[derive(Default)]
struct Work {
    logits: Option<Tensor>,
    idx: Option<Tensor>,
    rows: Option<Tensor>,
}

fn grow(slot: &mut Option<Tensor>, dev: &Arc<Device>, dtype: DType, n: usize) -> Result<()> {
    if slot.as_ref().is_none_or(|t| t.elements() < n || t.dtype != dtype) {
        *slot = None;
        *slot = Some(Tensor::new(dev, dtype, &[n.max(1)])?);
    }
    Ok(())
}

/// The experts of a loaded MoE file, on the model's blocks (`Blocks::moe`)
pub struct Experts {
    pub path: PathBuf,
    pub hidden: usize,
    pub experts: usize,
    pub shared_width: usize,
    pub private_width: usize,
    /// the MoE blocks, ascending
    pub layers: Vec<usize>,
    /// how many of them stay on the card (the rest stream from pinned host memory)
    pub resident: usize,
    /// the file's metadata: the dense file it was built from (`base_file`)
    pub base_file: Option<String>,
    pub kernels: Option<Kernels>,
    dev: Arc<Device>,
    blocks: Vec<Option<MoeBlock>>,
    stage: Option<Stage>,
    work: Mutex<Work>,
    /// tokens per expert, per block, since the last `take_routes`
    routes: Mutex<BTreeMap<usize, Vec<u64>>>,
    /// when set, each block's choices of its last call (the reference checks: `moe-check`)
    pub keep: Mutex<Option<BTreeMap<usize, Vec<u8>>>>,
}

/// One MLP call's routing: each token's expert, and the lists the card's gather and scatter-add take
#[derive(Debug, PartialEq)]
pub struct Route {
    pub chosen: Vec<u8>,
    /// tokens per expert
    pub counts: Vec<usize>,
    /// each expert's first row in the gathered buffer, and its rows there (its tokens padded to a multiple of `pad`)
    pub offsets: Vec<usize>,
    pub rows: Vec<usize>,
    /// gathered row i = token gather[i] (the padding repeats the expert's first token)
    pub gather: Vec<i32>,
    /// token dst[j] += gathered row src[j], one pair a token
    pub src: Vec<i32>,
    pub dst: Vec<i32>,
}

impl Route {
    pub fn total(&self) -> usize {
        self.gather.len()
    }
}

/// The routing of `tokens` rows of `experts` scores each: the first highest score a row (torch.argmax), the tokens
/// grouped by expert in token order, each expert's rows padded to a multiple of `pad`
pub fn route(logits: &[f32], experts: usize, pad: usize) -> Route {
    let tokens = logits.len() / experts.max(1);
    let chosen: Vec<u8> = logits
        .chunks_exact(experts)
        .map(|r| {
            let mut best = 0;
            for (e, v) in r.iter().enumerate() {
                if *v > r[best] || (r[best].is_nan() && !v.is_nan()) {
                    best = e;
                }
            }
            best as u8
        })
        .collect();
    let mut counts = vec![0usize; experts];
    for c in &chosen {
        counts[*c as usize] += 1;
    }
    let pad = pad.max(1);
    let rows: Vec<usize> = counts.iter().map(|c| c.div_ceil(pad) * pad).collect();
    let mut offsets = vec![0usize; experts];
    for e in 1..experts {
        offsets[e] = offsets[e - 1] + rows[e - 1];
    }
    let total: usize = rows.iter().sum();
    let mut gather = vec![0i32; total];
    let (mut src, mut dst) = (Vec::with_capacity(tokens), Vec::with_capacity(tokens));
    let mut fill = offsets.clone();
    let mut first = vec![-1i32; experts];
    for (t, c) in chosen.iter().enumerate() {
        let e = *c as usize;
        gather[fill[e]] = t as i32;
        if first[e] < 0 {
            first[e] = t as i32;
        }
        src.push(fill[e] as i32);
        dst.push(t as i32);
        fill[e] += 1;
    }
    for e in 0..experts {
        for g in &mut gather[fill[e]..offsets[e] + rows[e]] {
            *g = first[e].max(0);
        }
    }
    Route { chosen, counts, offsets, rows, gather, src, dst }
}

/// Contiguous runs of `idx` (start position in the list, first value, length) where each value is the one before plus 1
fn runs(idx: &[i32]) -> Vec<(usize, i32, usize)> {
    let mut out: Vec<(usize, i32, usize)> = Vec::new();
    for (i, v) in idx.iter().enumerate() {
        match out.last_mut() {
            Some((at, first, len)) if *at + *len == i && *first + *len as i32 == *v => *len += 1,
            _ => out.push((i, *v, 1)),
        }
    }
    out
}

fn align(x: usize) -> usize {
    x.div_ceil(ALIGN) * ALIGN
}

/// What the file holds for block `l`: its layout, checked
fn layout(ck: &Checkpoint, l: usize, hidden: usize, experts: usize) -> Result<(Layout, usize, usize)> {
    let mut at = 0usize;
    let mut parts = Vec::with_capacity(experts + 1);
    let mut widths = (0, 0);
    for p in 0..=experts {
        let part = if p == 0 { "shared".to_string() } else { format!("experts.{}", p - 1) };
        let mut mats = Vec::with_capacity(2);
        for (j, fc) in ["fc1", "fc2"].iter().enumerate() {
            let name = format!("blocks.{l}.mlp.{part}.{fc}");
            let q = ck.quant(&name)?.ok_or_else(|| Error(format!("{name}: no quantization record (an int8 ConvRot experts file expected)")))?;
            if !q.convrot || q.group != 256 || !q.format.contains("int8") {
                return Err(Error(format!("{name}: {q:?}, int8 ConvRot in groups of 256 expected")));
            }
            let w = ck.get(&format!("{name}.weight"))?;
            let s = ck.get(&format!("{name}.weight_scale"))?;
            if w.dtype != DType::I8 || w.shape.len() != 2 || s.dtype != DType::F32 || s.bytes != 4 * w.shape[0] {
                return Err(Error(format!("{name}: int8 [N, K] weights with a float32 scale a row expected, got {:?} {:?} / {:?} {:?}", w.dtype, w.shape,
                                         s.dtype, s.shape)));
            }
            let (n, k) = (w.shape[0], w.shape[1]);
            let width = if j == 0 { n / 2 } else { k };
            let ok = if j == 0 { k == hidden && n % 2 == 0 } else { n == hidden };
            if !ok {
                return Err(Error(format!("{name}: [{n}, {k}] does not fit a hidden size of {hidden}")));
            }
            let want = if p == 0 { &mut widths.0 } else { &mut widths.1 };
            if *want != 0 && *want != width {
                return Err(Error(format!("{name}: an expert {width} wide beside {} (one width a kind)", *want)));
            }
            *want = width;
            let w_at = align(at);
            let s_at = align(w_at + w.bytes);
            at = s_at + s.bytes;
            mats.push(Mat { n, k, w_file: w.offset, s_file: s.offset, w_at, s_at });
        }
        parts.push([mats[0], mats[1]]);
    }
    Ok((Layout { parts, bytes: align(at) }, widths.0, widths.1))
}

/// Reads block `l`'s matrices and scales into `dst` (its copy's layout)
fn read_into(file: &std::fs::File, lay: &Layout, dst: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    for m in lay.parts.iter().flatten() {
        file.read_exact_at(&mut dst[m.w_at..m.w_at + m.n * m.k], m.w_file).ctx("reading an expert's weights")?;
        file.read_exact_at(&mut dst[m.s_at..m.s_at + 4 * m.n], m.s_file).ctx("reading an expert's scales")?;
    }
    Ok(())
}

impl Experts {
    /// Opens the experts file at `path` and puts it on `model`: each MoE block's dense MLP dropped, its experts on the
    /// card (the first `resident` MoE blocks) or in pinned host memory (the rest, staged to two card slots as they run).
    /// `threads` readers.
    /// `base`: the denoiser's file (its name checked against the one the experts file says it was built from).
    pub fn apply(model: &mut Blocks, path: &Path, base: Option<&Path>, resident: usize, kernels: Option<Kernels>, threads: usize, log: &mut dyn FnMut(String))
                 -> Result<()> {
        let t0 = std::time::Instant::now();
        let dev = model.device().ok_or("the MoE needs the denoiser's blocks loaded")?;
        let ck = Checkpoint::open(path)?;
        let hidden = model.cfg.hidden;
        let mut layers: Vec<usize> = ck.entries.keys()
            .filter_map(|k| k.strip_prefix("blocks.")?.strip_suffix(".mlp.router.weight")?.parse().ok())
            .collect();
        layers.sort_unstable();
        if layers.is_empty() {
            return Err(Error(format!("{}: no MoE blocks (blocks.N.mlp.router.weight): not an H3 experts file", path.display())));
        }
        if let Some(bad) = layers.iter().find(|l| **l >= model.blocks.len()) {
            return Err(Error(format!("{}: block {bad}'s experts, the denoiser has {} blocks", path.display(), model.blocks.len())));
        }
        let first = layers[0];
        let r0 = ck.get(&format!("blocks.{first}.mlp.router.weight"))?;
        let experts = r0.shape[0];
        if r0.shape.len() != 2 || r0.shape[1] != hidden || !(1..=16).contains(&experts) {
            return Err(Error(format!("{}: a router {:?} for a hidden size of {hidden} (1-16 experts)", path.display(), r0.shape)));
        }
        let mut lays = BTreeMap::new();
        let (mut sw, mut pw) = (0, 0);
        for &l in &layers {
            let (lay, s, p) = layout(&ck, l, hidden, experts).ctx(format!("{}: block {l}", path.display()))?;
            if (sw, pw) != (0, 0) && (s, p) != (sw, pw) {
                return Err(Error(format!("block {l}: experts {s} / {p} wide, block {first}'s {sw} / {pw}")));
            }
            (sw, pw) = (s, p);
            lays.insert(l, lay);
        }
        for &l in &layers {
            if model.blocks[l].linears().iter().any(|w| matches!(w, Weight::Streamed(_))) {
                return Err(Error(format!("block {l} streams from the denoiser file (resident-blocks): the MoE needs its blocks on the card")));
            }
        }
        let resident = resident.min(layers.len());
        // the streamed blocks' pinned copies must fit the host before anything is taken (locked memory past it would bring
        // the OOM killer, not an error)
        let host_need: u64 = layers.iter().skip(resident).map(|l| lays[l].bytes as u64).sum();
        check_host(host_need, host_room())?;
        // the dense MLPs the experts replace go first: their room is the experts'
        for &l in &layers {
            model.blocks[l].replace_mlp();
        }
        dev.wait()?;
        let mut blocks: Vec<Option<MoeBlock>> = (0..model.blocks.len()).map(|_| None).collect();
        let file = std::fs::File::open(path).ctx(format!("opening {}", path.display()))?;
        // the routers: float32 [E, hidden] (and bfloat16 for the shared linear)
        let mut routers = BTreeMap::new();
        for &l in &layers {
            let name = format!("blocks.{l}.mlp.router.weight");
            let e = ck.get(&name)?;
            if e.shape != [experts, hidden] {
                return Err(Error(format!("{name}: {:?}, [{experts}, {hidden}] expected", e.shape)));
            }
            let v = crate::dtype::bytes_to_f32(&ck.read(&name)?, e.dtype)?;
            let f32b: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
            let r = Tensor::from_bytes(&dev, DType::F32, &[experts, hidden], &f32b)?;
            let r16 = Tensor::from_bytes(&dev, DType::BF16, &[experts, hidden], &crate::denoiser::bf16_bytes(&v))?;
            routers.insert(l, (r, r16));
        }
        // the copies: card buffers for the resident blocks, pinned host memory for the rest, filled by `threads` readers
        let mut homes: BTreeMap<usize, Home> = BTreeMap::new();
        for (i, &l) in layers.iter().enumerate() {
            let bytes = lays[&l].bytes;
            let home = match i < resident {
                true => Home::Card(Tensor::new(&dev, DType::I8, &[bytes]).ctx(format!("block {l}'s experts on the card"))?),
                false => Home::Host(dev.alloc_pinned(bytes).ctx(format!("block {l}'s experts in pinned host memory ({:.2} GiB)", bytes as f64 / (1u64 << 30) as f64))?),
            };
            homes.insert(l, home);
        }
        {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let failed: Mutex<Option<Error>> = Mutex::new(None);
            let order: Vec<(usize, &Home)> = layers.iter().map(|l| (*l, &homes[l])).collect();
            let (file, lays, order) = (&file, &lays, &order);
            std::thread::scope(|s| {
                for _ in 0..threads.clamp(1, 8) {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((l, home)) = order.get(i) else { break };
                        if failed.lock().map(|f| f.is_some()).unwrap_or(true) {
                            break;
                        }
                        let lay = &lays[l];
                        let r = match home {
                            // SAFETY: each block's pinned copy is written by this one reader, and nothing is uploaded from it yet.
                            Home::Host(p) => read_into(file, lay, unsafe { p.region(0, lay.bytes) }),
                            Home::Card(t) => {
                                let mut v = vec![0u8; lay.bytes];
                                read_into(file, lay, &mut v).and_then(|_| t.buf.write(0, &v))
                            }
                        };
                        if let Err(e) = r {
                            failed.lock().unwrap_or_else(|x| x.into_inner()).get_or_insert(Error(format!("block {l}: {}", e.0)));
                        }
                    });
                }
            });
            if let Some(e) = failed.into_inner().unwrap_or_else(|x| x.into_inner()) {
                return Err(e);
            }
        }
        let biggest = layers.iter().skip(resident).map(|l| lays[l].bytes).max();
        let stage = match biggest {
            Some(b) => Some(Stage { slots: [Tensor::new(&dev, DType::I8, &[b])?, Tensor::new(&dev, DType::I8, &[b])?],
                                    state: Mutex::new(StageState { held: [usize::MAX; 2], in_flight: None, current: 0 }) }),
            None => None,
        };
        let total: usize = layers.iter().map(|l| lays[l].bytes).sum();
        for &l in &layers {
            let (router, router16) = routers.remove(&l).ok_or("a router went missing")?;
            let home = homes.remove(&l).ok_or("a block's copy went missing")?;
            blocks[l] = Some(MoeBlock { layout: lays[&l].clone(), router, router16, home });
        }
        let base_file = ck.metadata.get("base_file").cloned();
        log(format!("moe    : {} - blocks {}-{} ({}), a shared expert {sw} wide + {experts} of {pw} (top 1), {:.2} GiB of experts: {} on the card, {} in pinned host \
                     memory staged to 2 card slots, read in {:.1} s; the kernels: {}",
                    path.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default(), layers[0], layers[layers.len() - 1], layers.len(),
                    total as f64 / (1u64 << 30) as f64, resident, layers.len() - resident, t0.elapsed().as_secs_f64(),
                    if kernels.is_some() { "the H3 video silo's" } else { "the shared ones (no silo: slower, bfloat16 scores)" }));
        let ours = base.and_then(|p| p.file_name()).map(|f| f.to_string_lossy().to_string());
        if let (Some(b), Some(ours)) = (&base_file, ours) {
            if *b != ours {
                log(format!("moe    : WARNING the experts were built from {b}, the denoiser is {ours}: an experts file works only with its own base"));
            }
        }
        model.moe = Some(Experts { path: path.to_path_buf(), hidden, experts, shared_width: sw, private_width: pw, layers, resident, base_file, kernels, dev,
                                   blocks, stage, work: Mutex::new(Work::default()), routes: Mutex::new(BTreeMap::new()), keep: Mutex::new(None) });
        Ok(())
    }

    /// Whether block `i` runs its MLP on the experts
    pub fn has(&self, i: usize) -> bool {
        self.blocks.get(i).is_some_and(Option::is_some)
    }

    /// Whether some blocks' experts stream from host memory
    pub fn streams(&self) -> bool {
        self.stage.is_some()
    }

    /// Card bytes the experts hold (the resident blocks and the two slots)
    pub fn card_bytes(&self) -> usize {
        let resident: usize = self.blocks.iter().flatten().filter(|b| matches!(b.home, Home::Card(_))).map(|b| b.layout.bytes).sum();
        resident + self.stage.as_ref().map_or(0, |s| 2 * s.slots[0].elements())
    }

    /// Host bytes (pinned) the streamed blocks' experts hold
    pub fn host_bytes(&self) -> usize {
        self.blocks.iter().flatten().filter(|b| matches!(b.home, Home::Host(_))).map(|b| b.layout.bytes).sum()
    }

    /// Tokens per expert per block since the last call (and from now on, none)
    pub fn take_routes(&self) -> BTreeMap<usize, Vec<u64>> {
        std::mem::take(&mut *self.routes.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn streamed(&self, i: usize) -> bool {
        self.blocks.get(i).and_then(Option::as_ref).is_some_and(|b| matches!(b.home, Home::Host(_)))
    }

    /// The first streamed block after `i` (wrapping round: the next step's first)
    fn next_streamed(&self, i: usize) -> Option<usize> {
        let n = self.blocks.len();
        (1..=n).map(|d| (i + d) % n).find(|j| self.streamed(*j))
    }

    /// At the start of block `i`: its experts on a card slot when they stream (the copy sent while the block before ran,
    /// waited for here; else sent now), then the next streamed block's sent to the other slot on the copy queue, after the
    /// card has finished what it was given (the slot's last reader among it)
    pub fn stage(&self, i: usize) -> Result<()> {
        let Some(st) = &self.stage else { return Ok(()) };
        let mut s = st.state.lock().map_err(|_| Error("the MoE staging lock".into()))?;
        if self.streamed(i) {
            match s.held.iter().position(|h| *h == i) {
                Some(slot) => {
                    if s.in_flight == Some(slot) {
                        self.dev.upload_wait()?;
                        s.in_flight = None;
                    }
                    s.current = slot;
                }
                None => {
                    if let Some(slot) = s.in_flight.take() {
                        self.dev.upload_wait()?;
                        s.held[slot] = usize::MAX;
                    }
                    let slot = 1 - s.current;
                    let Some(Some(b)) = self.blocks.get(i) else { return Err(Error(format!("block {i}: no experts"))) };
                    let Home::Host(p) = &b.home else { return Err(Error(format!("block {i}: not a streamed block"))) };
                    // the write waits for the work queued before it (which may still read this slot)
                    // SAFETY: no upload from this pinned copy is in flight (they were all waited for above).
                    st.slots[slot].buf.write(0, unsafe { p.region(0, b.layout.bytes) })?;
                    s.held[slot] = i;
                    s.current = slot;
                }
            }
        }
        if let Some(j) = self.next_streamed(i).filter(|j| !s.held.contains(j)) {
            if s.in_flight.is_none() {
                let slot = 1 - s.current;
                let Some(Some(b)) = self.blocks.get(j) else { return Ok(()) };
                let Home::Host(p) = &b.home else { return Ok(()) };
                // the slot's last reader is queued work: done once the card is idle
                self.dev.wait()?;
                st.slots[slot].buf.upload(0, p, 0, b.layout.bytes)?;
                s.held[slot] = j;
                s.in_flight = Some(slot);
            }
        }
        Ok(())
    }

    /// The card copy block `i`'s experts are in (a streamed block's: the slot `stage(i)` put them in)
    fn copy_of(&self, i: usize) -> Result<&Tensor> {
        let b = self.blocks.get(i).and_then(Option::as_ref).ok_or_else(|| Error(format!("block {i}: no experts")))?;
        match &b.home {
            Home::Card(t) => Ok(t),
            Home::Host(_) => {
                let st = self.stage.as_ref().ok_or("streamed experts without their card slots")?;
                let s = st.state.lock().map_err(|_| Error("the MoE staging lock".into()))?;
                if s.held[s.current] != i || s.in_flight == Some(s.current) {
                    return Err(Error(format!("block {i}: its experts are not staged")));
                }
                Ok(&st.slots[s.current])
            }
        }
    }

    /// Part `p`'s (0: the shared expert, 1 + e: expert e) two matrices as int8 linears over `copy`
    fn linears(copy: &Tensor, lay: &Layout, p: usize) -> Result<[Int8Linear; 2]> {
        let one = |m: &Mat| -> Result<Int8Linear> {
            // SAFETY: views of the block's copy, which outlives this MLP call (the copy is the block's until the next stage)
            let weight = unsafe { copy.view(m.w_at, &[m.n, m.k])? };
            let s = unsafe { copy.view(m.s_at, &[4 * m.n])? };
            Ok(Int8Linear { weight, scale: Tensor { buf: s.buf, dtype: DType::F32, shape: vec![m.n] }, bias: None, group: Some(256) })
        };
        Ok([one(&lay.parts[p][0])?, one(&lay.parts[p][1])?])
    }

    /// `out = fc2(silu(u) * w)` with `[u | w] = fc1(x)` on `rows` rows, as many at a time as the scratch's fc1 and act
    /// buffers hold; `out` may be `x` (each chunk reads its own rows before it writes them, later chunks later rows)
    fn ffn(&self, lin: &[Int8Linear; 2], x: &Tensor, out: &Tensor, rows: usize, s: &Scratch) -> Result<()> {
        let w = lin[1].inputs();
        let cap = (s.fc1.elements() / (2 * w)).min(s.act.elements() / w).max(1);
        let mut r0 = 0;
        while r0 < rows {
            let m = cap.min(rows - r0);
            // SAFETY: views of buffers that outlive the call
            let (xv, ov, f1, a) = unsafe { (x.rows_view(r0, m)?, out.rows_view(r0, m)?, s.fc1.view(0, &[m, 2 * w])?, s.act.view(0, &[m, w])?) };
            lin[0].forward(&xv, &f1)?;
            ops::swiglu(&f1, &a)?;
            lin[1].forward(&a, &ov)?;
            r0 += m;
        }
        Ok(())
    }

    /// Block `i`'s MLP on `s.h` [tokens, hidden] (its input: norm2 + scale/shift), in place: shared(h) + expert(h)
    pub(crate) fn mlp(&self, i: usize, s: &Scratch, tokens: usize, tap: &mut dyn FnMut(&str, &Tensor) -> Result<()>) -> Result<()> {
        let b = self.blocks.get(i).and_then(Option::as_ref).ok_or_else(|| Error(format!("block {i}: no experts")))?;
        let (c, ne) = (self.hidden, self.experts);
        let dev = &self.dev;
        let h = &s.h;
        if h.dtype != DType::BF16 || h.elements() != tokens * c {
            return Err(Error(format!("moe: a {:?} {:?} stream for {tokens} tokens", h.dtype, h.shape)));
        }
        let copy = self.copy_of(i)?;
        let mut work = self.work.lock().map_err(|_| Error("the MoE work lock".into()))?;
        // 1. the router's scores (float32), read back; the tokens grouped by expert on the host
        grow(&mut work.logits, dev, DType::F32, tokens * ne)?;
        let logits_buf = work.logits.as_ref().ok_or("moe: no score buffer")?;
        // SAFETY: a view of the work buffer, held under the lock for this call
        let logits = unsafe { logits_buf.view(0, &[tokens, ne])? };
        let on_silo = match &self.kernels {
            Some(k) => (k.logits)(h, tokens, &b.router, &logits)?,
            None => false,
        };
        if !on_silo {
            let code = DType::BF16.kernel_code()?;
            // SAFETY: h [tokens, c] and the router [ne, c] bfloat16, logits [tokens, ne] float32, all this device's
            let rc = unsafe {
                (dev.api.linear)(dev.ctx, h.buf.ptr(), code, tokens as i64, c as i64, b.router16.buf.ptr(), ne as i64, std::ptr::null(), logits.buf.ptr(),
                                 DType::F32.kernel_code()?)
            };
            dev.check(rc)?;
        }
        tap("route", &logits)?;
        let r = route(&logits.to_f32()?, ne, PAD);
        {
            let mut routes = self.routes.lock().unwrap_or_else(|e| e.into_inner());
            let v = routes.entry(i).or_insert_with(|| vec![0; ne]);
            for (a, n) in v.iter_mut().zip(&r.counts) {
                *a += *n as u64;
            }
        }
        if let Some(k) = self.keep.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            k.insert(i, r.chosen.clone());
        }
        let total = r.total();
        // 2. the index lists to the card: the gather's, then the scatter-add's sources and destinations
        let idx_bytes: Vec<u8> = r.gather.iter().chain(&r.src).chain(&r.dst).flat_map(|v| v.to_le_bytes()).collect();
        grow(&mut work.idx, dev, DType::I32, total + 2 * tokens)?;
        let idx = work.idx.as_ref().ok_or("moe: no index buffer")?;
        idx.buf.write(0, &idx_bytes)?;
        // SAFETY: views of the index buffer, held under the lock
        let (g_idx, s_idx, d_idx) = unsafe { (idx.view(0, &[total])?, idx.view(total, &[tokens])?, idx.view(total + tokens, &[tokens])?) };
        // 3. the gathered rows and the experts' results: in the qkv buffer (attention is done with it), else a buffer of
        //    the MoE's own
        let need = 2 * total * c;
        let region: &Tensor = if s.qkv.dtype == DType::BF16 && s.qkv.elements() >= need {
            &s.qkv
        } else {
            grow(&mut work.rows, dev, DType::BF16, need)?;
            work.rows.as_ref().ok_or("moe: no row buffer")?
        };
        // SAFETY: views of a buffer that outlives the call
        let (hg, yg) = unsafe { (region.view(0, &[total, c])?, region.view(total * c, &[total, c])?) };
        let gathered = match &self.kernels {
            Some(k) => (k.gather)(hg.buf.ptr(), c, h.buf.ptr(), c, g_idx.buf.ptr().cast_const().cast(), total, c, tokens)?,
            None => false,
        };
        if !gathered {
            for (at, first, len) in runs(&r.gather) {
                hg.copy_rows(at, h, first as usize, len)?;
            }
        }
        // 4. the shared expert on every row, into h in place
        let shared = Self::linears(copy, &b.layout, 0)?;
        self.ffn(&shared, h, h, tokens, s)?;
        tap("shared", h)?;
        // 5. each expert on its own rows
        for e in 0..ne {
            if r.rows[e] == 0 {
                continue;
            }
            let lin = Self::linears(copy, &b.layout, 1 + e)?;
            // SAFETY: views of the gathered and result buffers above
            let (xe, ye) = unsafe { (hg.rows_view(r.offsets[e], r.rows[e])?, yg.rows_view(r.offsets[e], r.rows[e])?) };
            self.ffn(&lin, &xe, &ye, r.rows[e], s)?;
        }
        tap("experts", &yg)?;
        // 6. the experts' rows added back in token order
        let added = match &self.kernels {
            Some(k) => (k.scatter_add)(h, &d_idx, &yg, &s_idx, tokens)?,
            None => false,
        };
        if !added {
            // the gathered rows are spent: they take the experts' results in token order, then one add
            let pairs: Vec<i32> = {
                let mut by_token = vec![0i32; tokens];
                for (sv, dv) in r.src.iter().zip(&r.dst) {
                    by_token[*dv as usize] = *sv;
                }
                by_token
            };
            // SAFETY: a view of the gathered rows (total >= tokens)
            let back = unsafe { hg.rows_view(0, tokens)? };
            for (at, first, len) in runs(&pairs) {
                back.copy_rows(at, &yg, first as usize, len)?;
            }
            ops::add(h, &back)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_takes_the_first_highest_score_and_groups_tokens_by_expert() {
        // 5 tokens, 3 experts: token 2 ties experts 0 and 2 (the first wins, as torch.argmax)
        let logits = [0.1, 0.9, 0.0, /**/ 0.5, 0.2, 0.7, /**/ 0.3, 0.1, 0.3, /**/ -1.0, 2.0, 1.0, /**/ 0.0, 0.0, 0.1];
        let r = route(&logits, 3, 4);
        assert_eq!(r.chosen, vec![1, 2, 0, 1, 2]);
        assert_eq!(r.counts, vec![1, 2, 2]);
        assert_eq!(r.rows, vec![4, 4, 4], "each expert padded to a multiple of 4");
        assert_eq!(r.offsets, vec![0, 4, 8]);
        // expert 0: token 2 then its padding (token 2 again); expert 1: tokens 0, 3; expert 2: tokens 1, 4
        assert_eq!(r.gather, vec![2, 2, 2, 2, 0, 3, 0, 0, 1, 4, 1, 1]);
        // every token once, from its own gathered row
        assert_eq!(r.dst, vec![0, 1, 2, 3, 4]);
        for (s, d) in r.src.iter().zip(&r.dst) {
            assert_eq!(r.gather[*s as usize], *d);
        }
    }

    #[test]
    fn an_expert_without_tokens_takes_no_rows() {
        let logits = [1.0, 0.0, /**/ 2.0, 0.0, /**/ 3.0, 1.0];
        let r = route(&logits, 2, 128);
        assert_eq!((r.counts.clone(), r.rows.clone(), r.total()), (vec![3, 0], vec![128, 0], 128));
        assert!(r.gather[3..].iter().all(|g| *g == 0), "padding repeats the expert's first token");
        assert_eq!(route(&[], 8, 128).total(), 0);
    }

    #[test]
    fn padding_is_under_one_pad_an_expert() {
        let mut rng = crate::rng::Rng::new(3);
        let logits: Vec<f32> = (0..15_000 * 8).map(|_| rng.normal()).collect();
        let r = route(&logits, 8, PAD);
        assert_eq!(r.counts.iter().sum::<usize>(), 15_000);
        assert!(r.total() - 15_000 < 8 * PAD);
        assert!(r.rows.iter().all(|x| x % PAD == 0));
    }

    #[test]
    fn pinned_copies_that_do_not_fit_the_host_are_refused_before_they_are_taken() {
        let gib = 1u64 << 30;
        let need = 15_700 * (gib / 1000); // the 20 streamed blocks: 15.7 GiB
        assert!(check_host(need, Some(need + HOST_FLOOR)).is_ok());
        let e = check_host(need, Some(need + HOST_FLOOR - 1)).unwrap_err();
        assert!(e.0.contains("pinned host memory") && e.0.contains("moe-resident") && e.0.contains("moe=0"), "{}", e.0);
        assert!(check_host(0, Some(0)).is_ok(), "every block on the card: nothing pinned");
        assert!(check_host(need, None).is_ok(), "unknown room: the allocation itself answers");
        // hardac1 idle (2026-12-01: MemAvailable 57-60 GB) takes it; beside one dense H3 worker (~15 GiB) and the default chat model's
        // host share it may not
        assert!(check_host(need, Some(56 * gib)).is_ok());
        assert!(check_host(need, Some(20 * gib)).is_err());
    }

    #[test]
    fn the_host_room_reads_this_machine() {
        // the reading works wherever /proc is (a figure, and never more than MemTotal)
        if let Some(r) = host_room() {
            let total = std::fs::read_to_string("/proc/meminfo").ok()
                .and_then(|m| m.lines().find(|l| l.starts_with("MemTotal:"))?.split_whitespace().nth(1)?.parse::<u64>().ok()).map_or(u64::MAX, |k| k * 1024);
            assert!(r <= total);
        }
    }

    #[test]
    fn runs_join_consecutive_rows() {
        assert_eq!(runs(&[3, 4, 5, 9, 10, 2]), vec![(0, 3, 3), (3, 9, 2), (5, 2, 1)]);
        assert!(runs(&[]).is_empty());
    }

    #[test]
    fn a_blocks_copy_aligns_every_matrix_and_scale() {
        assert_eq!(align(1), 256);
        assert_eq!(align(256), 256);
        assert_eq!(align(33_030_144 + 72), 33_030_400);
    }
}
