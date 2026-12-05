//! What the engine can be asked to do, written once for both ways of asking: the one-shot commands (`h3d bench-blocks
//! ...`, which load, run and exit) and the daemon (`h3d daemon`, which keeps the model loaded between jobs).
//!
//! A job reports through a log callback and looks at a cancel flag between blocks - never inside one: a GPU process
//! stopped in the middle of a kernel can leave the xe driver stuck.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::device::{Device, Tensor};
use crate::dtype::{f32_to_bf16, DType};
use crate::rng::Rng;
use crate::safetensors::Checkpoint;
use crate::denoiser::{self, Conditions, Denoiser, KeyframeIn, Outer, RefIn, Schedule, Shape, TextRefiner};
use crate::vision::{Frames, Piece};
use crate::{dit, reference, Ctx, Error, Result};
use serde_json::{json, Value};

pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// The loaded engine: the GPU, the checkpoint, the denoiser's blocks and the small parts around them on the GPU.
pub struct Engine {
    pub dev: Arc<Device>,
    pub ck: Checkpoint,
    pub model: dit::Blocks,
    pub outer: Outer,
    pub threads: usize,
    /// a pi-H3 adapter applied to the model at load (piflow.rs): its LoRAs, step count and DWD head
    pub pi: Option<crate::piflow::Adapter>,
}

impl Engine {
    /// Opens the GPU and loads the first `count` blocks (all of them when `None`).
    pub fn load(path: &Path, count: Option<usize>, threads: usize, log: &mut dyn FnMut(String)) -> Result<Engine> {
        Engine::load_on(Device::open()?, path, count, threads, log)
    }

    /// The same, on a GPU already opened.
    pub fn load_on(dev: Arc<Device>, path: &Path, count: Option<usize>, threads: usize, log: &mut dyn FnMut(String)) -> Result<Engine> {
        Self::load_resident(dev, path, count, None, threads, log)
    }

    /// `resident`: that many blocks on the card, the rest streamed from the file as they run (`Blocks::load_streamed`;
    /// None: all on the card)
    pub fn load_resident(dev: Arc<Device>, path: &Path, count: Option<usize>, resident: Option<usize>, threads: usize, log: &mut dyn FnMut(String))
                         -> Result<Engine> {
        let ck = Checkpoint::open(path)?;
        log(format!("device : {}", dev.name()));
        let model = match resident {
            Some(r) => dit::Blocks::load_streamed(&dev, &ck, threads, r)?,
            None => dit::Blocks::load(&dev, &ck, count, threads)?,
        };
        log(format!("blocks : {} ({} on the card, the rest streamed), {:.2} GiB in {:.1} s", model.blocks.len(), model.resident(), gib(model.load_bytes),
                    model.load_seconds));
        let outer = Outer::load(&dev, &ck)?;
        denoiser::check_fits(&model.cfg, &outer)?;
        Ok(Engine { dev, ck, model, outer, threads, pi: None })
    }

    fn inv_freq(&self) -> Result<Vec<f32>> {
        crate::dtype::bytes_to_f32(&self.ck.read("rope.inv_freq")?, self.ck.get("rope.inv_freq")?.dtype)
    }
}

/// How a running job talks back.
pub struct Ctl<'a> {
    pub log: &'a mut dyn FnMut(String),
    pub cancel: &'a AtomicBool,
    /// how far it is: (done, total), e.g. blocks
    pub progress: Option<&'a mut dyn FnMut(usize, usize)>,
}

impl Ctl<'_> {
    fn step(&mut self, done: usize, total: usize) {
        if let Some(p) = self.progress.as_mut() {
            p(done, total)
        }
    }

    pub(crate) fn say(&mut self, s: String) {
        (self.log)(s)
    }
    /// Between blocks: stop here if the job was cancelled. The GPU queue is asynchronous - without a wait, a job
    /// would have queued every block (48 s of work at 47k tokens) long before it looked at the flag - so a block
    /// boundary means: what was queued has run.
    fn check_at(&self, dev: &Device) -> Result<()> {
        dev.wait()?;
        self.check()
    }

    pub(crate) fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Relaxed) {
            Err(Error("cancelled".into()))
        } else {
            Ok(())
        }
    }
}

/// Random activations as bfloat16: the bytes for the device and the values they stand for.
pub fn activations(rng: &mut Rng, n: usize) -> (Vec<u8>, Vec<f32>) {
    let mut bytes = Vec::with_capacity(n * 2);
    let mut vals = Vec::with_capacity(n);
    for _ in 0..n {
        let b = f32_to_bf16(rng.normal() * 0.7);
        bytes.extend_from_slice(&b.to_le_bytes());
        vals.push(crate::dtype::bf16_to_f32(b));
    }
    (bytes, vals)
}

/// Columns [from, from + width) of every `stride`-wide row.
fn columns(v: &[f32], stride: usize, from: usize, width: usize) -> Vec<f32> {
    v.chunks_exact(stride).flat_map(|r| r[from..from + width].iter().copied()).collect()
}

/// The denoiser's blocks against a dump of the reference pipeline (reference/h3x.py, H3X_DUMP_BLOCK): the host-side
/// tables, every stage of block 0, then the stream after later blocks. Fails when the result drifts.
pub fn check_block(e: &Engine, dump_path: &Path, ctl: &mut Ctl) -> Result<Value> {
    let dump = Checkpoint::open(dump_path)?;
    let mut cfg = e.model.cfg;
    for (key, eps) in [("norm_eps", &mut cfg.norm_eps), ("qk_eps", &mut cfg.qk_eps)] {
        if let Some(v) = dump.metadata.get(key) {
            *eps = v.parse().map_err(|_| Error(format!("the dump's {key} is not a number: {v}")))?;
        }
    }
    if cfg.norm_eps != e.model.cfg.norm_eps || cfg.qk_eps != e.model.cfg.qk_eps {
        return Err(Error("the dump was made with other norm constants than the loaded model".into()));
    }
    let f32s = |name: &str| -> Result<Vec<f32>> { crate::dtype::bytes_to_f32(&dump.read(name)?, dump.get(name)?.dtype) };
    fn report(ctl: &mut Ctl, what: &str, got: &[f32], want: &[f32]) -> (f64, f64) {
        let (rel, cos) = reference::compare(got, want);
        ctl.say(format!("  {what:34} rel err {rel:.2e}  cosine {cos:.6}"));
        (rel, cos)
    }

    let rows: Vec<i32> = dump.read("mod_rows")?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let positions: Vec<f64> = dump.read("position_ids")?.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let inv_freq = e.inv_freq()?;
    let t_emb = f32s("t_emb")?;
    let tokens = rows.len();
    ctl.say(format!("dump   : {tokens} tokens, {} timestep rows", t_emb.len() / cfg.t_dim));

    ctl.say("host side, against the reference:".into());
    let tables = e.model.blocks[0].tables(&cfg, &t_emb);
    let mut worst = 0f64;
    for (t, name) in tables.iter().zip(["shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"]) {
        worst = worst.max(reference::compare(t, &f32s(&format!("b0.{name}"))?).0);
    }
    ctl.say(format!("  {:34} rel err {worst:.2e}  (worst of six)", "block 0's tables"));
    // the dump's rotation matrices are [S, pairs, 2, 2] = (cos, -sin, sin, cos)
    let cs = dit::rotations(&positions, &inv_freq);
    let want_cs: Vec<f32> = f32s("rope_table")?.chunks_exact(4).flat_map(|m| [m[0], m[2]]).collect();
    report(ctl, "position rotations (cos, sin)", &cs, &want_cs);

    let dev = &e.dev;
    let step = dit::Step::new(dev, &e.model, &rows, &positions, &inv_freq, &t_emb)?;
    let scratch = dit::Scratch::new(dev, &cfg, tokens, DType::BF16)?;
    let x_in = dump.read("x_in")?;
    let x = Tensor::from_bytes(dev, DType::BF16, &[tokens, cfg.hidden], &x_in)?;

    ctl.say("block 0, stage by stage (each stage runs on this engine's own previous stage):".into());
    let w = cfg.heads * cfg.head_dim;
    let mut worst_cos = 1f64;
    {
        let mut tap = |name: &str, t: &Tensor| -> Result<()> {
            let got = t.to_f32()?;
            let c = match name {
                "qkv_rotated" => {
                    let (_, cq) = report(ctl, "q after norm + rotation", &columns(&got, 3 * w, 0, w), &f32s("b0.q_rope")?);
                    let (_, ck) = report(ctl, "k after norm + rotation", &columns(&got, 3 * w, w, w), &f32s("b0.k_rope")?);
                    cq.min(ck)
                }
                _ => report(ctl, name, &got, &f32s(&format!("b0.{name}"))?).1,
            };
            worst_cos = worst_cos.min(c);
            Ok(())
        };
        e.model.block(0, &x, &step, &scratch, None, Some(&mut tap))?;
    }

    ctl.say("the stream after later blocks:".into());
    let last = e.model.blocks.len() - 1;
    let mut after = Vec::new();
    for i in 1..=last {
        ctl.check_at(dev)?;
        ctl.step(i, 2 * (last + 1));
        e.model.block(i, &x, &step, &scratch, None, None)?;
        let key = if dump.metadata.get("last_block").is_some_and(|l| *l == i.to_string()) { "out.last".to_string() } else { format!("out.{i}") };
        if dump.entries.contains_key(&key) {
            let c = report(ctl, &format!("after block {i}"), &x.to_f32()?, &f32s(&key)?).1;
            after.push(json!({"block": i, "cosine": c}));
            worst_cos = worst_cos.min(c);
        }
    }

    // speed: the whole stack again, one wait at the end
    x.buf.write(0, &x_in)?;
    dev.wait()?;
    let t0 = Instant::now();
    for i in 0..=last {
        ctl.check_at(dev)?;
        ctl.step(last + 1 + i, 2 * (last + 1));
        e.model.block(i, &x, &step, &scratch, None, None)?;
    }
    dev.wait()?;
    let s = t0.elapsed().as_secs_f64();
    ctl.say(format!("speed  : {} blocks on {tokens} tokens in {:.2} s ({:.1} ms per block)", last + 1, s, s * 1e3 / (last + 1) as f64));
    if worst_cos > 0.99 {
        Ok(json!({"tokens": tokens, "worst_cosine": worst_cos, "after": after, "seconds": s}))
    } else {
        Err(Error(format!("the engine's result drifts from the reference (worst cosine {worst_cos:.4})")))
    }
}

/// The block stack on made-up tokens at a chosen sequence length: what one denoiser step costs, and where.
/// `blocks`: run only the first that many (all the loaded ones when `None`). `mlp_rows`: the MLP that many rows at a time
/// (a long sequence's memory, as regen2k runs it); `loras`: LoRA files kept in host memory and sent to the card a block
/// at a time, as regen2k runs its HyperFlow + LMS Sharp + IC set (strength 1 each).
#[allow(clippy::too_many_arguments)]
pub fn bench_blocks(e: &Engine, tokens: usize, blocks: Option<usize>, mlp_rows: Option<usize>, loras: &[&Path], merge: bool, ctl: &mut Ctl) -> Result<Value> {
    let cfg = e.model.cfg;
    let dev = &e.dev;
    let nb = e.model.blocks.len();
    let mut lora: Option<crate::lora::LoraSet> = None;
    for p in loras {
        let l = crate::lora::LoraSet::load_to(dev, &Checkpoint::open(p)?, 1.0, nb, 2, true)?;
        match lora.as_mut() {
            Some(set) => set.stack(l),
            None => lora = Some(l),
        }
    }
    if let Some(l) = &lora {
        ctl.say(format!("lora   : {} layers, rank up to {}, {:.2} GiB in host memory", l.layers, l.max_rank, gib(l.host_bytes() as u64)));
    }
    // `merge`: the LoRAs merged into each streamed block's int8 copy (as regen_loras merge runs them) in the timed pass
    let delta = match (merge, lora.as_mut()) {
        (true, Some(l)) => {
            let group = e.model.blocks.first().and_then(|b| b.linears()[0].group()).ok_or("merge: int8 ConvRot blocks")?;
            l.to_merge_form(group)?;
            let most = e.model.blocks.iter().flat_map(|b| b.linears()).map(|w| { let (n, k) = w.size(); n * k }).max().unwrap_or(0);
            Some(Tensor::new(dev, DType::BF16, &[most])?)
        }
        _ => None,
    };
    let staged = |i: usize| -> Result<Option<crate::lora::BlockLora>> {
        match &lora {
            Some(l) => l.device_block(dev, i),
            None => Ok(None),
        }
    };
    let mut rng = Rng::new(0);
    let rows: Vec<i32> = (0..tokens).map(|i| if i < tokens / 20 { 1 } else { 0 }).collect();
    let positions: Vec<f64> = (0..tokens * 3).map(|_| (rng.uniform() * 64.0) as f64).collect();
    let t_emb: Vec<f32> = (0..cfg.t_dim).map(|_| rng.normal()).collect();
    let step = dit::Step::new(dev, &e.model, &rows, &positions, &e.inv_freq()?, &t_emb)?;
    let scratch = dit::Scratch::chunked(dev, &cfg, tokens, DType::BF16, mlp_rows.unwrap_or(tokens))?;
    // made-up input: a million random values repeated (drawing all 250 million at 47k tokens took the slow host
    // half a minute, during which a cancel could not get through)
    let (pattern, _) = activations(&mut rng, 1 << 20);
    let xb: Vec<u8> = pattern.iter().copied().cycle().take(tokens * cfg.hidden * 2).collect();
    ctl.check()?;
    let x = Tensor::from_bytes(dev, DType::BF16, &[tokens, cfg.hidden], &xb)?;
    let n = blocks.unwrap_or(e.model.blocks.len()).min(e.model.blocks.len());

    // warm-up: the first call of each kernel shape compiles it
    // (the LoRAs in the merge form are no side path: the warm-up runs without them)
    let warm = if delta.is_some() { None } else { staged(0)? };
    e.model.block(0, &x, &step, &scratch, warm.as_ref(), None)?;
    // and the MoE's first block (its experts' shapes)
    if let Some(first) = e.model.moe.as_ref().and_then(|m| m.layers.first().copied()).filter(|f| *f < n) {
        x.buf.write(0, &xb)?;
        e.model.block(first, &x, &step, &scratch, None, None)?;
        if let Some(m) = &e.model.moe {
            m.take_routes();
        }
    }
    dev.wait()?;
    x.buf.write(0, &xb)?;
    let t0 = Instant::now();
    // each block's time from the end of the one before (the waits below), the MoE blocks' apart
    let mut per_block = vec![0f64; n];
    let mut mark = Instant::now();
    // as the denoiser runs them: the next block's streamed matrices and LoRAs sent while a block runs
    for i in 0..n {
        ctl.check_at(dev)?;
        if i > 0 {
            per_block[i - 1] = mark.elapsed().as_secs_f64();
            mark = Instant::now();
        }
        ctl.step(i, 2 * n);
        dev.wait()?;
        match &delta {
            Some(d) => {
                let l = staged(i)?.ok_or("merge: no LoRAs for the block")?;
                e.model.stage(i)?;
                if !e.model.merge(i, &l, d)? {
                    return Err(Error("merge: the blocks must stream, on the H3 video silo's queue".into()));
                }
                e.model.block(i, &x, &step, &scratch, None, None)?;
                e.model.forget_merged()?;
            }
            None => e.model.block(i, &x, &step, &scratch, staged(i)?.as_ref(), None)?,
        }
        e.model.prefetch((i + 1) % n)?;
        if let Some(l) = &lora {
            l.prefetch(dev, (i + 1) % n)?;
        }
    }
    dev.wait()?;
    let total = t0.elapsed().as_secs_f64();
    per_block[n - 1] = mark.elapsed().as_secs_f64();
    ctl.say(format!(
        "speed  : {n} blocks on {tokens} tokens in {total:.2} s ({:.1} ms per block), {:.1} of {:.1} GiB in use",
        total * 1e3 / n as f64,
        gib(dev.mem_used()),
        gib(dev.mem_cap())
    ));
    let moe_blocks: Vec<usize> = (0..n).filter(|i| e.model.moe.as_ref().is_some_and(|m| m.has(*i))).collect();
    if !moe_blocks.is_empty() {
        let in_moe: f64 = moe_blocks.iter().map(|i| per_block[*i]).sum();
        ctl.say(format!("moe    : the {} MoE blocks {:.1} ms per block, the other {} {:.1} ms per block; routing (tokens per expert, summed over the blocks): {:?}",
                        moe_blocks.len(), in_moe * 1e3 / moe_blocks.len() as f64, n - moe_blocks.len(),
                        (total - in_moe) * 1e3 / (n - moe_blocks.len()).max(1) as f64,
                        e.model.moe.as_ref().map(|m| m.take_routes().values().fold(vec![0u64; m.experts], |a, v| a.iter().zip(v).map(|(x, y)| x + y).collect::<Vec<u64>>()))));
    }

    // where it goes: the same again, waiting for the device after every stage
    x.buf.write(0, &xb)?;
    let mut stages: Vec<(String, f64)> = Vec::new();
    let mut mark = Instant::now();
    {
        let mut tap = |name: &str, t: &Tensor| -> Result<()> {
            t.buf.device().wait()?;
            let dt = mark.elapsed().as_secs_f64();
            match stages.iter_mut().find(|(n, _)| n == name) {
                Some(s) => s.1 += dt,
                None => stages.push((name.to_string(), dt)),
            }
            mark = Instant::now();
            Ok(())
        };
        for i in 0..n {
            ctl.check_at(dev)?;
            if let Some(p) = ctl.progress.as_mut() {
                p(n + i, 2 * n);
            }
            // a streamed block's matrices (or its MoE experts) and its LoRAs to the card, timed apart from the block's own stages
            e.model.stage(i)?;
            if let Some(m) = &e.model.moe {
                m.stage(i)?;
            }
            let l = staged(i)?;
            tap("stream", &x)?;
            match (&delta, &l) {
                (Some(d), Some(bl)) => {
                    e.model.merge(i, bl, d)?;
                    tap("merge", &x)?;
                    e.model.block(i, &x, &step, &scratch, None, Some(&mut tap))?;
                    e.model.forget_merged()?;
                }
                _ => e.model.block(i, &x, &step, &scratch, l.as_ref(), Some(&mut tap))?,
            }
        }
    }
    let sum: f64 = stages.iter().map(|s| s.1).sum();
    let chunked = mlp_rows.is_some_and(|m| m < tokens);
    let label = |n: &str| match n {
        "h1" | "h2" => "norm + scale/shift",
        "qkv" => "linear: q, k, v",
        "qkv_rotated" => "per-head norm + rotation (q, k)",
        "att" => "attention",
        "attn_out" => "linear: attention out",
        "x1" | "x2" => "gated add",
        "fc1" => "linear: MLP in",
        "mlp" if chunked => "MLP in row chunks (both linears)",
        "mlp" => "gated activation + linear: MLP out (MoE blocks: the experts' rows added back)",
        "route" => "MoE: router scores, read back",
        "shared" => "MoE: index lists, gather, shared expert",
        "experts" => "MoE: the routed experts",
        "stream" => "streamed block + LoRAs to the card",
        "merge" => "LoRAs merged into the block's int8 copy",
        _ => "other",
    };
    let mut merged: Vec<(&str, f64)> = Vec::new();
    for (n, s) in &stages {
        match merged.iter_mut().find(|(l, _)| *l == label(n)) {
            Some(m) => m.1 += s,
            None => merged.push((label(n), *s)),
        }
    }
    merged.sort_by(|a, b| b.1.total_cmp(&a.1));
    ctl.say("stages (a wait after each, so the sum is a little above the run without):".into());
    let mut out = serde_json::Map::new();
    for (l, s) in merged {
        ctl.say(format!("  {l:36} {:7.1} ms per block  {:4.1}%", s * 1e3 / n as f64, s / sum * 100.0));
        out.insert(l.to_string(), json!(s * 1e3 / n as f64));
    }
    Ok(json!({"tokens": tokens, "blocks": n, "seconds": total, "ms_per_block": total * 1e3 / n as f64,
              "gib_in_use": gib(dev.mem_used()), "stages_ms_per_block": out}))
}

/// A whole sampling run against a run dump of the reference pipeline (reference/h3x.py, H3X_DUMP_RUN): the same
/// text conditioning, starting noise and schedule; every step's denoised estimate compared with the reference's,
/// then the finished latents. `out`: where to write the latents (for the reference's decoders).
///
/// `gate`: the merge gate's quick run (tooling/gate.sh `--logits-out`, `--gen-out`) - the finished latents and the DWD
/// frames written as bytes to hash, and two `[prompt ...]` speed lines. A replayed dump is the deterministic H3 run: the
/// generate job's clips differ a little run to run (its latents cosine ~0.999 for the base model at 8 steps; a distilled
/// model carries that further), the denoise job's do not.
///
/// `trace`: (a file, blocks): instead of sampling, the first call alone, written as the reference checks of
/// reference/h3-moe/ref.py replay it (`denoiser::Trace`: the stream before every block, the stages of those blocks, each
/// MoE block's experts per token, the call's velocities).
pub fn denoise(e: &Engine, dump_path: &Path, out: Option<&Path>, gate: Option<(&Path, &Path)>, trace: Option<(&Path, Vec<usize>)>, ctl: &mut Ctl)
               -> Result<Value> {
    let t_all = Instant::now();
    let dump = Checkpoint::open(dump_path)?;
    let f32s = |name: &str| -> Result<Vec<f32>> { crate::dtype::bytes_to_f32(&dump.read(name)?, dump.get(name)?.dtype) };
    let meta = |k: &str, d: f32| -> f32 { dump.metadata.get(k).and_then(|v| v.parse().ok()).unwrap_or(d) };
    let schedule = Schedule { shift_video: meta("shift", 12.0), shift_audio: meta("audio_shift", 3.0), audio_scale: meta("audio_scale", 4.0) };
    if e.model.blocks.len() != e.model.cfg.blocks {
        return Err(Error("denoise needs every block loaded".into()));
    }
    let vs = &dump.get("noise.video")?.shape; // [1, C, T, H, W]
    let as_ = &dump.get("noise.audio")?.shape; // [1, C, 2, T]
    let shape = Shape { t: vs[2], h: vs[3], w: vs[4], audio_t: as_[3] };
    let cs = &dump.get("context")?.shape; // [1, L, text_dim]
    let (l, text_dim) = (cs[1], cs[2]);
    let tags: Option<Vec<i32>> = match dump.entries.contains_key("token_tags") {
        true => Some(dump.read("token_tags")?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        false => None,
    };
    let sigmas = f32s("sigmas")?;
    let own = denoiser::sigmas(sigmas.len() - 1, schedule.shift_video);
    let worst_sigma = own.iter().zip(&sigmas).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    ctl.say(format!("dump   : {l} text tokens, video latent {}x{}x{}, audio {} frames, {} steps (schedule differs by {worst_sigma:.1e})",
                    shape.t, shape.h, shape.w, shape.audio_t, sigmas.len() - 1));

    // the text: projection + refiner, loaded for this and dropped
    let t0 = Instant::now();
    let text = {
        let refiner = TextRefiner::load(&e.dev, &e.ck, e.threads)?;
        let ctx = Tensor::from_bytes(&e.dev, DType::BF16, &[l, text_dim], &denoiser::bf16_bytes(&f32s("context")?))?;
        let t = refiner.run(&e.model.cfg, &ctx, None)?;
        e.dev.wait()?;
        t
    };
    ctl.say(format!("text   : refined in {:.1} s (refiner loaded and freed)", t0.elapsed().as_secs_f64()));
    ctl.check()?;

    // the starting noise: drawn here as PyTorch draws it (same seed), checked against the dump's
    let seed: u64 = dump.metadata.get("seed").and_then(|v| v.parse().ok()).unwrap_or(0);
    let (want_v, want_a) = (f32s("noise.video")?, f32s("noise.audio")?);
    let (noise_v, noise_a) = crate::noise::clip_noise(seed, want_v.len(), want_a.len());
    let worst_noise = noise_v.iter().zip(&want_v).chain(noise_a.iter().zip(&want_a)).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    ctl.say(format!("noise  : seed {seed}, drawn by the engine; differs from the reference's by {worst_noise:.1e} at most"));
    if worst_noise > 1e-4 {
        return Err(Error("the engine's starting noise is not the reference's".into()));
    }

    // keyframes, as the reference's denoiser received them
    let mut cond = Conditions { seed, ..Conditions::default() };
    if let Some(v) = dump.metadata.get("visual_cond_noise_aug").and_then(|v| v.parse().ok()) {
        cond.visual_aug = v;
    }
    if let Some(v) = dump.metadata.get("audio_cond_noise_aug").and_then(|v| v.parse().ok()) {
        cond.audio_aug = v;
    }
    if let Some(list) = dump.metadata.get("keyframe_list") {
        let list: Value = serde_json::from_str(list).map_err(|e| Error(format!("keyframe_list: {e}")))?;
        for (i, k) in list.as_array().ok_or("keyframe_list is not a list")?.iter().enumerate() {
            let index = k["index"].as_u64().ok_or("a keyframe without an index")? as usize;
            let video = match k.get("video").is_some() {
                true => Some((f32s(&format!("kf.{i}.video"))?, dump.get(&format!("kf.{i}.video"))?.shape[2])),
                false => None,
            };
            let audio = match k.get("audio").is_some() {
                true => Some((f32s(&format!("kf.{i}.audio"))?, dump.get(&format!("kf.{i}.audio"))?.shape[3])),
                false => None,
            };
            ctl.say(format!("keyframe {i}: frame {index}{}{}", video.as_ref().map_or(String::new(), |v| format!(", video {} latent frames", v.1)),
                            audio.as_ref().map_or(String::new(), |a| format!(", audio {} latent frames", a.1))));
            cond.keyframes.push(KeyframeIn { frame_index: index, video, audio });
        }
    }
    if let Some(list) = dump.metadata.get("ref_list") {
        let list: Value = serde_json::from_str(list).map_err(|e| Error(format!("ref_list: {e}")))?;
        for (i, r) in list.as_array().ok_or("ref_list is not a list")?.iter().enumerate() {
            let audio = |i: usize| -> Result<Option<(Vec<f32>, usize)>> {
                let k = format!("ref.{i}.audio");
                if !dump.entries.contains_key(&k) {
                    return Ok(None);
                }
                Ok(Some((f32s(&k)?, dump.get(&k)?.shape[3])))
            };
            let video = |i: usize| -> Result<(Vec<f32>, [usize; 3])> {
                let k = format!("ref.{i}.video");
                let sh = &dump.get(&k)?.shape; // [1, 24, t, h, w]
                Ok((f32s(&k)?, [sh[2], sh[3], sh[4]]))
            };
            let r = match r["kind"].as_str() {
                Some("audio") => {
                    let (latent, t) = audio(i)?.ok_or("an audio reference without its latent")?;
                    RefIn::Audio { latent, t }
                }
                Some("image") => {
                    let (latent, [_, h, w]) = video(i)?;
                    RefIn::Image { latent, h, w }
                }
                Some("video" | "video_audio") => {
                    let (latent, [t, h, w]) = video(i)?;
                    RefIn::Video { latent, t, h, w, audio: audio(i)? }
                }
                other => return Err(Error(format!("reference {i}: a {other:?} reference?"))),
            };
            ctl.say(format!("ref {i}  : {}", match &r {
                RefIn::Audio { t, .. } => format!("audio, {t} latent frames"),
                RefIn::Image { h, w, .. } => format!("picture, {w}x{h} latent"),
                RefIn::Video { t, h, w, audio, .. } => format!("clip, {t} x {w}x{h} latent{}", audio.as_ref().map_or(String::new(), |a| format!(" + {} audio frames", a.1))),
            }));
            cond.refs.push(r);
        }
    }
    let mut d = Denoiser::new(&e.model, &e.outer, text, tags, shape, schedule, &cond)?;
    // a pi-H3 run (reference/pi-h3/ref.py): the adapter's LoRAs, the start from the noise itself, the DWD head's input kept
    let pure = dump.metadata.get("pure_noise").is_some_and(|v| v == "1");
    d.pure_noise = pure;
    if let Some(p) = e.pi.as_ref() {
        ctl.say(format!("pi-h3  : {}", p.describe()));
        d.base_lora = Some(&p.lora);
        if p.dwd.is_some() {
            d.dwd = Some(denoiser::DwdCapture { at: sigmas[sigmas.len() - 2], ..Default::default() });
        }
    }
    let steps = sigmas.len() - 1;
    let nblocks = e.model.blocks.len();
    ctl.say(format!("tokens : {}", d.tokens()));
    // the reference's block outputs at the first step (`tap.N`: the video rows after block N, reference/pi-h3/ref.py
    // --taps): the same first call here, the stream after each of those blocks compared - where a difference starts
    let mut taps: Vec<usize> = dump.entries.keys().filter_map(|k| k.strip_prefix("tap.")?.parse().ok()).collect();
    taps.sort_unstable();
    for b in taps {
        let s0 = sigmas[0];
        let s0_a = crate::layout::time_shift_sigma(s0 as f64, schedule.shift_video as f64, schedule.shift_audio as f64) as f32;
        let (xv, xa): (Vec<f32>, Vec<f32>) = match pure {
            true => (noise_v.clone(), noise_a.clone()),
            false => (noise_v.iter().map(|n| n * s0).collect(), noise_a.iter().map(|n| n * s0_a).collect()),
        };
        d.capture = Some((b, Vec::new()));
        d.net(&xv, &xa, s0, &mut |_| Ok(()))?;
        let got = d.capture.take().map(|c| c.1).unwrap_or_default();
        let (rel, cos) = reference::compare(&got, &f32s(&format!("tap.{b}"))?);
        ctl.say(format!("tap    : after block {b:2}: the video rows' stream against the reference's: rel err {rel:.2e}, cosine {cos:.6}"));
    }
    if let Some((path, stages)) = trace {
        let s0 = sigmas[0];
        let s0_a = crate::layout::time_shift_sigma(s0 as f64, schedule.shift_video as f64, schedule.shift_audio as f64) as f32;
        let (xv, xa): (Vec<f32>, Vec<f32>) = match pure {
            true => (noise_v.clone(), noise_a.clone()),
            false => (noise_v.iter().map(|n| n * s0).collect(), noise_a.iter().map(|n| n * s0_a).collect()),
        };
        d.trace = Some(denoiser::Trace { stages: stages.clone(), ..Default::default() });
        if let Some(m) = &e.model.moe {
            *m.keep.lock().unwrap_or_else(|x| x.into_inner()) = Some(BTreeMap::new());
        }
        let t0 = Instant::now();
        let (vv, va) = d.net(&xv, &xa, s0, &mut |_| Ok(()))?;
        let secs = t0.elapsed().as_secs_f64();
        let t = d.trace.take().ok_or("the trace went missing")?;
        let (tokens, c) = (t.rows.len(), e.model.cfg.hidden);
        let mut out: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        out.insert("rows".into(), (vec![tokens], t.rows.iter().map(|r| *r as f32).collect()));
        out.insert("positions".into(), (vec![tokens, 3], t.positions.iter().map(|p| *p as f32).collect()));
        out.insert("t_emb".into(), (vec![t.t_emb.len() / e.model.cfg.t_dim, e.model.cfg.t_dim], t.t_emb));
        for (i, x) in t.x.into_iter().enumerate() {
            out.insert(format!("x.{i:02}"), (vec![tokens, c], x));
        }
        for (name, shape, v) in t.taps {
            out.insert(name, (shape, v));
        }
        if let Some(m) = &e.model.moe {
            for (b, ch) in m.keep.lock().unwrap_or_else(|x| x.into_inner()).take().unwrap_or_default() {
                out.insert(format!("chosen.{b:02}"), (vec![ch.len()], ch.iter().map(|x| *x as f32).collect()));
            }
        }
        out.insert("velocity.video".into(), (vec![vv.len()], vv));
        out.insert("velocity.audio".into(), (vec![va.len()], va));
        let mut meta = BTreeMap::new();
        meta.insert("sigma".to_string(), s0.to_string());
        meta.insert("moe".to_string(), e.model.moe.as_ref().map_or("none".to_string(), |m| m.path.display().to_string()));
        meta.insert("denoiser".to_string(), e.ck.path.display().to_string());
        crate::safetensors::write_f32(path, &out, &meta)?;
        ctl.say(format!("trace  : the first call ({tokens} tokens, {secs:.1} s with the reads) written to {}", path.display()));
        return Ok(json!({"trace": path, "tokens": tokens}));
    }
    let mut per_step = Vec::new();
    let mut worst = 1f64;
    let mut t_step = Instant::now();
    let (v, a) = {
        let dev = e.dev.clone();
        let cancel = ctl.cancel;
        let mut progress = ctl.progress.take();
        let mut lines: Vec<String> = Vec::new();
        let r = denoiser::sample(
            &mut d,
            &noise_v,
            &noise_a,
            &sigmas,
            &mut |i, dv, da| {
                let secs = t_step.elapsed().as_secs_f64();
                t_step = Instant::now();
                let key = format!("x0.{:02}", i + 1);
                let (mut cv, mut ca) = (f64::NAN, f64::NAN);
                if dump.entries.contains_key(&format!("{key}.video")) {
                    let want = f32s(&format!("{key}.video"))?;
                    cv = reference::compare(dv, &want).1;
                    ca = reference::compare(da, &f32s(&format!("{key}.audio"))?).1;
                    worst = worst.min(cv).min(ca);
                    if i == 0 {
                        // the first call starts from the same x on both sides: its velocity (x - x0) / sigma compared too - the
                        // denoised estimate's error at a sigma near 1 is the velocity's, magnified
                        let s0 = if pure { 1.0 } else { sigmas[0] };
                        let v = |x0: &[f32]| -> Vec<f32> { noise_v.iter().zip(x0).map(|(n, d)| (n * s0 - d) / sigmas[0]).collect() };
                        let (rel, cos) = reference::compare(&v(dv), &v(&want));
                        lines.push(format!("  step 1: the video velocity against the reference's: rel err {rel:.2e}, cosine {cos:.6}"));
                    }
                }
                lines.push(format!("  step {}/{steps}  sigma {:.4}  {secs:6.2} s   cosine to the reference: video {cv:.5}  audio {ca:.5}", i + 1, sigmas[i]));
                per_step.push(json!({"step": i + 1, "seconds": secs, "cosine_video": cv, "cosine_audio": ca}));
                Ok(())
            },
            &mut |i, b| {
                if b == 0 || b == nblocks / 2 {
                    dev.wait()?;
                    if cancel.load(Ordering::Relaxed) {
                        return Err(Error("cancelled".into()));
                    }
                }
                if let Some(p) = progress.as_mut() {
                    p(i * nblocks + b, steps * nblocks);
                }
                Ok(())
            },
        );
        ctl.progress = progress;
        for s in lines {
            ctl.say(s);
        }
        r?
    };
    let sample_secs: f64 = per_step.iter().filter_map(|s| s["seconds"].as_f64()).sum();
    if let Some((lo, _)) = gate {
        let bytes = |x: &[f32]| x.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(lo, [bytes(&v), bytes(&a)].concat()).ctx(format!("writing {}", lo.display()))?;
        let tokens = d.tokens();
        ctl.say(format!("[prompt {tokens} tokens x {steps} steps in {sample_secs:.2} s ({:.1} tok/s)]", (tokens * steps) as f64 / sample_secs));
    }
    let cv = reference::compare(&v, &f32s("samples.video")?);
    let ca = reference::compare(&a, &f32s("samples.audio")?);
    ctl.say(format!("latents: video rel err {:.2e} cosine {:.5}; audio rel err {:.2e} cosine {:.5}", cv.0, cv.1, ca.0, ca.1));
    let mut report = json!({});
    // DWD: the last step's hidden states and the head's frames against the reference's; then the head alone on the
    // reference's own hidden states and curve point (teacher-forced: the head's parity apart from the sampler's drift)
    if let (Some(head), Some(cap)) = (e.pi.as_ref().and_then(|p| p.dwd.as_ref()), d.dwd.take()) {
        let cancel = ctl.cancel;
        let mut tick = || if cancel.load(Ordering::Relaxed) { Err(Error("cancelled".into())) } else { Ok(()) };
        let (h2, w2) = (shape.h / 2, shape.w / 2);
        let frames_cmp = |px: &[f32], frames: usize, want: &[f32]| -> (f64, f64, f64) {
            let plane = px.len() / (3 * frames);
            let mut ours = vec![0f32; px.len()];
            for c in 0..3 {
                for fi in 0..frames {
                    for i in 0..plane {
                        ours[(fi * plane + i) * 3 + c] = px[(c * frames + fi) * plane + i];
                    }
                }
            }
            let (rel, cos) = reference::compare(&ours, want);
            let mse = ours.iter().zip(want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / ours.len().max(1) as f64;
            (rel, cos, 10.0 * (1.0 / mse.max(1e-20)).log10())
        };
        if dump.entries.contains_key("dwd.hidden") {
            let want = f32s("dwd.hidden")?;
            let (rel, cos) = reference::compare(&cap.hidden, &want);
            ctl.say(format!("dwd    : the last step's final hidden states (video rows): rel err {rel:.2e}, cosine {cos:.6}"));
            let tw = f32s("dwd.temb")?;
            ctl.say(format!("dwd    : the curve point {:?} (the reference's {:?})", cap.temb, tw));
            report["dwd_hidden_cosine"] = json!(cos);
        }
        let t0 = Instant::now();
        let (px, frames) = head.decode(&cap.hidden, &cap.temb, shape.t, h2, w2, &mut tick)?;
        if let Some((_, go)) = gate {
            let sec = t0.elapsed().as_secs_f64();
            std::fs::write(go, px.iter().map(|x| (x * 255.0).round() as u8).collect::<Vec<u8>>()).ctx(format!("writing {}", go.display()))?;
            ctl.say(format!("[prompt {frames} frames of {}x{} by the DWD head in {sec:.2} s ({:.1} tok/s)] (the second: thousands of pixels a second)", shape.w * 16,
                            shape.h * 16, (frames * shape.w * shape.h * 256) as f64 / 1000.0 / sec));
        }
        ctl.say(format!("dwd    : {frames} frames in {:.1} s", t0.elapsed().as_secs_f64()));
        if dump.entries.contains_key("images") {
            let want = f32s("images")?;
            if want.len() == px.len() {
                let (rel, cos, psnr) = frames_cmp(&px, frames, &want);
                ctl.say(format!("check  : the frames (the run's own hidden states) against the reference's: rel err {rel:.2e}, cosine {cos:.6}, PSNR {psnr:.1} dB"));
                report["dwd_psnr"] = json!(psnr);
                report["dwd_cosine"] = json!(cos);
            } else {
                ctl.say(format!("check  : the reference's frames have {} values, ours {}", want.len(), px.len()));
            }
            if dump.entries.contains_key("dwd.hidden") {
                let (px2, f2) = head.decode(&f32s("dwd.hidden")?, &f32s("dwd.temb")?, shape.t, h2, w2, &mut tick)?;
                if f2 == frames && want.len() == px2.len() {
                    let (rel, cos, psnr) = frames_cmp(&px2, f2, &want);
                    ctl.say(format!("check  : the head on the reference's hidden states: rel err {rel:.2e}, cosine {cos:.6}, PSNR {psnr:.1} dB"));
                    report["dwd_head_psnr"] = json!(psnr);
                    report["dwd_head_cosine"] = json!(cos);
                }
            }
        }
        if let Some(p) = out {
            let o = p.with_extension("dwd.mp4");
            crate::media::write_mp4(&o, &crate::media::Frames { px: &px, count: frames, height: shape.h * 16, width: shape.w * 16, fps: 24 }, None, ctl.log)?;
            ctl.say(format!("written: {}", o.display()));
        }
    }
    if let Some(p) = out {
        let mut t = BTreeMap::new();
        t.insert("samples.video".to_string(), (dump.get("samples.video")?.shape.clone(), v));
        t.insert("samples.audio".to_string(), (dump.get("samples.audio")?.shape.clone(), a));
        crate::safetensors::write_f32(p, &t, &dump.metadata)?;
        ctl.say(format!("written: {}", p.display()));
    }
    let secs = t_all.elapsed().as_secs_f64();
    ctl.say(format!("total  : {secs:.1} s"));
    for (k, v) in [("tokens", json!(d.tokens())), ("steps", json!(per_step)), ("cosine_video", json!(cv.1)), ("cosine_audio", json!(ca.1)),
                   ("worst_step_cosine", json!(worst)), ("seconds", json!(secs))] {
        report[k] = v;
    }
    Ok(report)
}

/// The decoders' checkpoints: video, and audio (optional: a silent clip without it).
pub struct Vaes<'a> {
    pub video: &'a Path,
    pub audio: Option<&'a Path>,
    /// the latent upscaler and its factor (the video latents are upscaled before the video decoder)
    pub upscale: Option<(&'a Path, f32)>,
    /// instead: the pixel upscaler (an ESRGAN-type network, esrgan.rs) and the factor - the clip is decoded at its
    /// sampled size and the frames enlarged to the size the latent upscaler would give
    pub pixel: Option<(&'a Path, f32)>,
    /// Open-H3-Regenerate-2K's fast decoder (fastvae.rs) instead of the video decoder, when the engine has its silo and
    /// the card the room (else the video decoder, said in the log)
    pub fast: Option<&'a Path>,
}

/// Latents -> a clip: the video decoder (and the audio decoder) on the latents in `latents` (a `.safetensors` with
/// `samples.video` / `samples.audio`, as `denoise` writes it, or `latents.*`), written to `out` (.mp4). `check`: a
/// decode dump of the reference (h3x.py H3X_DUMP_DECODE) to compare the frames and the sound with.
pub fn decode(dev: &Arc<Device>, threads: usize, latents: &Path, vaes: &Vaes, out: Option<&Path>, check: Option<&Path>, ctl: &mut Ctl) -> Result<Value> {
    let lat = Checkpoint::open(latents)?;
    let key = ["samples.video", "latents.video"].into_iter().find(|k| lat.entries.contains_key(*k)).ok_or("the latents file has no samples.video")?;
    let shape = lat.get(key)?.shape.clone(); // [1, 24, T, H, W]
    let video = crate::dtype::bytes_to_f32(&lat.read(key)?, lat.get(key)?.dtype)?;
    let audio = match ["samples.audio", "latents.audio"].into_iter().find(|k| lat.entries.contains_key(*k)) {
        Some(k) => Some((crate::dtype::bytes_to_f32(&lat.read(k)?, lat.get(k)?.dtype)?, lat.get(k)?.shape[3])), // [1, 32, 2, T]
        None => None,
    };
    decode_latents(dev, threads, Latents { video, t: shape[2], h: shape[3], w: shape[4], audio, paste: None, dwd: None }, vaes, out, check, ctl)
}

/// A clip's finished latents: video [24, t, h, w], and audio [32, 2, T] with its T.
pub struct Latents {
    pub video: Vec<f32>,
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub audio: Option<(Vec<f32>, usize)>,
    /// MPEG-Diffusion's paste (mpeg.rs): the half-res track decoded too, enlarged and pasted under the full-res frames
    /// outside the region
    pub paste: Option<crate::mpeg::Paste>,
    /// the frames already made (pi-H3's DWD head: [3, frames, H, W] in [0, 1], and their count): no video decoder
    pub dwd: Option<(Vec<f32>, usize)>,
}

/// Latents in memory -> frames and sound (and an .mp4); see `decode`.
pub fn decode_latents(dev: &Arc<Device>, threads: usize, lat: Latents, vaes: &Vaes, out: Option<&Path>, check: Option<&Path>, ctl: &mut Ctl) -> Result<Value> {
    decode_latents_chain(dev, threads, lat, vaes, out, check, None, None, ctl)
}

/// The same; `chain`: also write the next clip's anchors beside it - `<base>.last.png` (the last frame, lossless)
/// and `<base>.lastaud.safetensors` (the last 2 s of sound at the model's own level).
#[allow(clippy::too_many_arguments)]
pub fn decode_latents_chain(dev: &Arc<Device>, threads: usize, lat: Latents, vaes: &Vaes, out: Option<&Path>, check: Option<&Path>, chain: Option<&Path>, exposure: Option<&crate::exposure::Exposure>, ctl: &mut Ctl) -> Result<Value> {
    let vae = vaes.video;
    let t_all = Instant::now();
    let (t, mut h, mut w) = (lat.t, lat.h, lat.w);
    let mut z = lat.video;
    let mut report = json!({});
    let latent_up = if vaes.pixel.is_some() || lat.paste.is_some() || lat.dwd.is_some() { None } else { vaes.upscale };
    if lat.dwd.is_some() && vaes.upscale.is_some() && vaes.pixel.is_none() {
        ctl.say("upscale: the DWD head made the frames - no latents to enlarge before a decode; the latent upscaler is skipped (pixel_upscaler enlarges frames)"
            .to_string());
    }
    if let Some((up, s)) = latent_up {
        let t0 = Instant::now();
        let u = crate::upscale::Upscaler::load(dev, &Checkpoint::open(up)?)?;
        let cancel = ctl.cancel;
        let (z2, ho, wo) = u.upscale(&z, t, h, w, s, &mut || {
            if cancel.load(Ordering::Relaxed) {
                return Err(Error("cancelled".into()));
            }
            Ok(())
        })?;
        let secs = t0.elapsed().as_secs_f64();
        ctl.say(format!("upscale: latents {w}x{h} -> {wo}x{ho} (x{s}) in {secs:.1} s"));
        report["upscale_seconds"] = json!(secs);
        if let Some(c) = check {
            let d = Checkpoint::open(c)?;
            let want = crate::dtype::bytes_to_f32(&d.read("latents.video")?, d.get("latents.video")?.dtype)?;
            if want.len() == z2.len() {
                let (rel, cos) = reference::compare(&z2, &want);
                ctl.say(format!("check  : against the reference's upscaled latents: rel err {rel:.2e}, cosine {cos:.6}"));
                report["upscale_cosine"] = json!(cos);
            } else {
                ctl.say(format!("check  : the reference's latents have {} values ({:?}), ours {}", want.len(), d.get("latents.video")?.shape, z2.len()));
            }
        }
        drop(u);
        (z, h, w) = (z2, ho, wo);
    }
    let cancel = ctl.cancel;
    // the fast decoder when asked for, its silo there and the card the room
    let fast = match vaes.fast.filter(|_| lat.dwd.is_none()) {
        Some(fp) => {
            let need = crate::fastvae::FastDecoder::need_bytes(t, h, w) as u64 + (7u64 << 29);
            match dev.mem_free() {
                Some(free) if free < need => {
                    ctl.say(format!("vae    : the fast decoder needs about {:.1} GiB, {:.1} GiB free: the video decoder instead", gib(need), gib(free)));
                    None
                }
                _ => match crate::fastvae::FastDecoder::load(dev.index, fp, vae, threads)? {
                    Some(d) => {
                        ctl.say(format!("vae    : the fast decoder {} ({} layers) loaded, {:.2} GiB read in {:.1} s", fp.display(), d.layers(), gib(d.load_bytes),
                                        d.load_seconds));
                        Some(d)
                    }
                    None => {
                        ctl.say("vae    : the fast decoder's kernels (the H3 video silo) are not here: the video decoder instead".to_string());
                        None
                    }
                },
            }
        }
        None => None,
    };
    let t0;
    let mut tiles = 0usize;
    // the video decoder, when it decoded the clip (MPEG-Diffusion's half-res track below reuses it)
    let mut std_dec = None;
    let dwd_frames = lat.dwd;
    let (px, frames) = match (dwd_frames, &fast) {
        // pi-H3's DWD head made the frames at the last step
        (Some(f), _) => {
            ctl.say(format!("latents: video {t}x{h}x{w} - the frames are the DWD head's, no video decoder"));
            t0 = Instant::now();
            report["vae"] = json!("dwd");
            f
        }
        (None, Some(d)) => {
            ctl.say(format!("latents: video {t}x{h}x{w}"));
            t0 = Instant::now();
            let r = d.decode(&z, t, h, w, &mut || {
                tiles += 1;
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error("cancelled".into()));
                }
                Ok(())
            })?;
            report["vae"] = json!("fast");
            r
        }
        (None, None) => {
            let ck = Checkpoint::open(vae)?;
            let dec = crate::vae::VideoDecoder::load(dev, &ck, threads)?;
            ctl.say(format!("vae    : {} loaded, {:.2} GiB in {:.1} s", vae.display(), gib(dec.load_bytes), dec.load_seconds));
            ctl.say(format!("latents: video {t}x{h}x{w}"));
            t0 = Instant::now();
            let r = dec.decode(&z, t, h, w, &mut || {
                tiles += 1;
                dev.wait()?;
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error("cancelled".into()));
                }
                Ok(())
            })?;
            let redone = std::mem::take(&mut *dec.redone.lock().unwrap());
            for r in &redone {
                ctl.say(format!("vae    : non-finite in half precision, decoded again in float32: {r}"));
            }
            report["vae_float32_tiles"] = json!(redone.len());
            report["vae"] = json!("standard");
            std_dec = Some(dec);
            r
        }
    };
    drop(fast);
    let secs = t0.elapsed().as_secs_f64();
    let (mut fh, mut fw) = (h * 16, w * 16);
    ctl.say(format!("decoded: {frames} frames of {fw}x{fh} in {secs:.1} s ({tiles} {})", if report["vae"] == "fast" { "temporal windows and frames" } else { "batches of tiles" }));
    let mut px = px;
    if let Some(p) = &lat.paste {
        // MPEG-Diffusion: the half-res track decoded at its own size, its pixels enlarged x2 (bicubic) and pasted under
        // the full-res frames with the region's ramp
        let t0 = Instant::now();
        let dec = match std_dec.take() {
            Some(d) => d,
            // the clip went through the fast decoder: the half-res track still takes the video decoder
            None => crate::vae::VideoDecoder::load(dev, &Checkpoint::open(vae)?, threads)?,
        };
        let (lp, lf) = dec.decode(&p.lr, t, p.lr_h, p.lr_w, &mut || {
            dev.wait()?;
            ctl.check()
        })?;
        if lf != frames || 2 * 16 * p.lr_h != fh || 2 * 16 * p.lr_w != fw {
            return Err(Error(format!("the half-res track decoded to {lf} frames of {}x{}, the clip {frames} of {fw}x{fh}", 16 * p.lr_w, 16 * p.lr_h)));
        }
        let up = crate::mpeg::bicubic2x(&lp, 3 * lf, 16 * p.lr_h, 16 * p.lr_w, 0.0, 1.0);
        drop(lp);
        crate::mpeg::paste(&mut px, &up, &p.weight, t, frames, fh, fw);
        let secs = t0.elapsed().as_secs_f64();
        ctl.say(format!("mpeg   : half-res track decoded ({}x{}), enlarged and pasted in {secs:.1} s", 16 * p.lr_w, 16 * p.lr_h));
        report["paste_seconds"] = json!(secs);
    }
    drop(std_dec);
    if let Some((pp, s)) = vaes.pixel {
        // the size the latent upscaler would have given: its latent size, in pixels
        let (ho, wo) = (((h as f32 * s).round() as usize) * 16, ((w as f32 * s).round() as usize) * 16);
        let t0 = Instant::now();
        let u = crate::esrgan::PixelUpscaler::load(dev, &Checkpoint::open(pp)?)?;
        px = u.upscale(&px, frames, fh, fw, ho, wo, &mut || ctl.check())?;
        let secs = t0.elapsed().as_secs_f64();
        ctl.say(format!("pixels : {fw}x{fh} -> {wo}x{ho} (x{s}, network x{} then area) by {} in {secs:.1} s", u.scale, pp.display()));
        report["pixel_upscale_seconds"] = json!(secs);
        (fh, fw) = (ho, wo);
    }
    for (k, v) in [("frames", json!(frames)), ("width", json!(fw)), ("height", json!(fh)), ("seconds", json!(secs)), ("tiles", json!(tiles))] {
        report[k] = v;
    }
    // H3_DECODE_FRAMES: the frames as a check dump (`images` [F, H, W, 3] in [0, 1]) - one decoder's against another's
    if let Some(p) = std::env::var_os("H3_DECODE_FRAMES").filter(|p| !p.is_empty()) {
        let plane = fh * fw;
        let mut v = vec![0f32; px.len()];
        for c in 0..3 {
            for fi in 0..frames {
                for i in 0..plane {
                    v[(fi * plane + i) * 3 + c] = px[(c * frames + fi) * plane + i];
                }
            }
        }
        crate::safetensors::write_f32(Path::new(&p), &BTreeMap::from([("images".to_string(), (vec![frames, fh, fw, 3], v))]), &BTreeMap::new())?;
        ctl.say(format!("frames : written to {}", Path::new(&p).display()));
    }
    if let Some(c) = check {
        let d = Checkpoint::open(c)?;
        let want = crate::dtype::bytes_to_f32(&d.read("images")?, d.get("images")?.dtype)?; // [.., F, H, W, 3]
        if want.len() != px.len() {
            return Err(Error(format!("the reference decoded {} values ({:?}), this engine {}", want.len(), d.get("images")?.shape, px.len())));
        }
        let plane = fh * fw;
        // ours planar [3, F, H, W] -> the reference's [F, H, W, 3]
        let mut ours = vec![0f32; px.len()];
        for c in 0..3 {
            for fi in 0..frames {
                for i in 0..plane {
                    ours[(fi * plane + i) * 3 + c] = px[(c * frames + fi) * plane + i];
                }
            }
        }
        let (rel, cos) = reference::compare(&ours, &want);
        let mse = ours.iter().zip(&want).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / ours.len() as f64;
        let psnr = 10.0 * (1.0 / mse.max(1e-20)).log10();
        ctl.say(format!("check  : against the reference's frames: rel err {rel:.2e}, cosine {cos:.6}, PSNR {psnr:.1} dB"));
        report["psnr"] = json!(psnr);
        report["cosine"] = json!(cos);
    }
    // the sound
    let mut sound = None;
    if let Some(ap) = vaes.audio {
        let (za, at) = lat.audio.as_ref().ok_or("the latents have no audio")?;
        let (za, at) = (za, *at);
        let t0 = Instant::now();
        let ad = crate::audio::AudioDecoder::load(dev, &Checkpoint::open(ap)?)?;
        let ch = ad.decode(za, at, &mut || ctl.check())?;
        let secs = t0.elapsed().as_secs_f64();
        ctl.say(format!("audio  : {at} latent frames -> {} samples x 2 in {secs:.1} s", ch[0].len()));
        report["audio_seconds"] = json!(secs);
        if let Some(c) = check {
            let d = Checkpoint::open(c)?;
            if d.entries.contains_key("waveform") {
                let want = crate::dtype::bytes_to_f32(&d.read("waveform")?, d.get("waveform")?.dtype)?; // [1, L, 2]
                let ours: Vec<f32> = (0..ch[0].len()).flat_map(|i| [ch[0][i], ch[1][i]]).collect();
                if want.len() == ours.len() {
                    let (rel, cos) = reference::compare(&ours, &want);
                    ctl.say(format!("check  : against the reference's sound: rel err {rel:.2e}, cosine {cos:.6}"));
                    report["audio_cosine"] = json!(cos);
                } else {
                    ctl.say(format!("check  : the reference's sound has {} values, ours {}", want.len(), ours.len()));
                }
            }
        }
        sound = Some(crate::media::Audio { channels: ch, sample_rate: crate::audio::SAMPLE_RATE });
    }
    if let Some(x) = exposure {
        let r = x.apply(&mut px, frames, fh * fw);
        let f = |v: &[f32]| v.iter().take(48).map(|l| format!("{:.0}", l * 255.0)).collect::<Vec<_>>().join(" ");
        ctl.say(format!("exposure: {} frames corrected; luma (first 48) before {} / after {}", r.corrected, f(&r.before), f(&r.after)));
        report["exposure"] = json!({"corrected": r.corrected, "luma_before": r.before, "luma_after": r.after});
    }
    if let Some(base) = chain {
        let plane = fh * fw;
        let last: Vec<f32> = (0..plane).flat_map(|i| (0..3).map(move |c| (c, i))).map(|(c, i)| px[(c * frames + frames - 1) * plane + i]).collect();
        let png = base.with_extension("last.png");
        crate::media::write_png(&png, &last, fw, fh)?;
        let mut written = vec![png.display().to_string()];
        if let Some(snd) = &sound {
            let keep = (2 * snd.sample_rate as usize).min(snd.channels[0].len());
            let n = snd.channels[0].len();
            let wav: Vec<f32> = snd.channels.iter().flat_map(|c| c[n - keep..].to_vec()).collect();
            let p = base.with_extension("lastaud.safetensors");
            crate::safetensors::write_f32(&p, &BTreeMap::from([("waveform".to_string(), (vec![1, 2, keep], wav))]),
                                            &BTreeMap::from([("sr".to_string(), snd.sample_rate.to_string())]))?;
            written.push(p.display().to_string());
        }
        ctl.say(format!("chain  : {}", written.join(", ")));
    }
    if let Some(o) = out {
        crate::media::write_mp4(o, &crate::media::Frames { px: &px, count: frames, height: fh, width: fw, fps: 24 }, sound.as_ref(), ctl.log)?;
        ctl.say(format!("written: {}", o.display()));
    }
    ctl.say(format!("total  : {:.1} s", t_all.elapsed().as_secs_f64()));
    Ok(report)
}

/// The encoders against a reference encoder dump (h3x.py encdump): the video encoder on a picture and on a clip's
/// last frames, the audio encoder on a stretch of sound - the same inputs, the latents compared.
pub fn check_encoders(dev: &Arc<Device>, vae: &Path, audio_vae: &Path, dump_path: &Path, ctl: &mut Ctl) -> Result<Value> {
    let d = Checkpoint::open(dump_path)?;
    let f = |k: &str| -> Result<Vec<f32>> { crate::dtype::bytes_to_f32(&d.read(k)?, d.get(k)?.dtype) };
    let mut report = serde_json::Map::new();
    let venc = crate::venc::VideoEncoder::load(dev, &Checkpoint::open(vae)?)?;
    for which in ["image", "clip"] {
        let key = format!("{which}.pixels");
        if !d.entries.contains_key(&key) {
            continue;
        }
        let sh = d.get(&key)?.shape.clone(); // [F, H, W, 3]
        let t0 = Instant::now();
        let (z, t) = venc.encode(&f(&key)?, sh[0], sh[1], sh[2], &mut || ctl.check())?;
        let secs = t0.elapsed().as_secs_f64();
        let want = f(&format!("{which}.latent"))?;
        let ws = d.get(&format!("{which}.latent"))?.shape.clone();
        if want.len() != z.len() {
            ctl.say(format!("{which:6}: {} frames -> {t} latent frames, the reference {:?}: sizes differ", sh[0], ws));
            continue;
        }
        let (rel, cos) = reference::compare(&z, &want);
        ctl.say(format!("{which:6}: {} frames {}x{} -> {t} latent frames in {secs:.2} s; against the reference: rel err {rel:.2e}, cosine {cos:.6}", sh[0], sh[2], sh[1]));
        report.insert(which.into(), json!({"cosine": cos, "seconds": secs}));
    }
    drop(venc);
    if d.entries.contains_key("audio.waveform") {
        let aenc = crate::audio::AudioEncoder::load(dev, &Checkpoint::open(audio_vae)?)?;
        let sh = d.get("audio.waveform")?.shape.clone(); // [1, C, L]
        let w = f("audio.waveform")?;
        let chans: Vec<Vec<f32>> = (0..2).map(|c| w[(c.min(sh[1] - 1)) * sh[2]..][..sh[2]].to_vec()).collect();
        let t0 = Instant::now();
        let (z, t) = aenc.encode(&chans)?;
        let secs = t0.elapsed().as_secs_f64();
        let want = f("audio.latent")?;
        if want.len() == z.len() {
            let (rel, cos) = reference::compare(&z, &want);
            ctl.say(format!("audio : {} samples -> {t} latent frames in {secs:.2} s; against the reference: rel err {rel:.2e}, cosine {cos:.6}", sh[2]));
            report.insert("audio".into(), json!({"cosine": cos, "seconds": secs}));
        } else {
            ctl.say(format!("audio : {t} latent frames, the reference {:?}: sizes differ", d.get("audio.latent")?.shape));
        }
    }
    Ok(Value::Object(report))
}

/// The text encoder's files: its GGUF weights, the tokenizer's directory, and its vision tower (pictures and clips in
/// the prompt need it).
pub struct TeFiles<'a> {
    pub te: &'a Path,
    pub tokenizer: &'a Path,
    pub visual: Option<&'a Path>,
    /// where `embedding:NAME` finds its rows (the effect embeddings)
    pub embeddings: Option<&'a Path>,
    /// a smaller model in the 32B's place through a Plato's Key (standin.rs: a request's `te_key`); a prompt that shows
    /// the encoder pictures or effect embeddings still takes the 32B
    pub standin: Option<crate::standin::Plan>,
}

/// A presentation the stand-in can read: no pictures or clips, no `embedding:NAME` (rows made for the 32B alone)
pub fn text_only(pieces: &[Piece]) -> bool {
    pieces.iter().all(|p| matches!(p, Piece::Text(t) if !t.contains("embedding:")))
}

/// The stand-in a job asks for (`te_key`, `te_donor`, `te_quant`; the model's files under te_donor_* / te_key_* /
/// te_sink): None for the 32B. With `te_key: auto` every stand-in the model has, best first
pub fn standin_of(spec: &Value) -> Result<Option<crate::standin::Plan>> {
    use crate::standin::{self, Choice};
    let s = |k: &str| spec.get(k).and_then(|d| d.as_str()).filter(|v| !v.is_empty()).map(str::to_string);
    let get = |k: &str| s(k);
    match standin::choice_of(s("te_key").as_deref(), s("te_donor").as_deref(), s("te_quant").as_deref())? {
        Choice::Native => Ok(None),
        Choice::StandIn { donor, quant, kind } => Ok(Some(standin::Plan { picks: vec![standin::standin_files(&get, &donor, &quant, Some(&kind), None)?], auto: false })),
        Choice::File { key, donor, quant } => Ok(Some(standin::Plan { picks: vec![standin::standin_files(&get, &donor, &quant, None, Some(&key))?], auto: false })),
        Choice::Auto => {
            let picks: Vec<standin::StandIn> = standin::auto_order().into_iter()
                .filter_map(|(d, q, k)| standin::standin_files(&get, d, q, Some(k), None).ok())
                .filter(|si| si.donor.exists() && si.key.exists())
                .collect();
            Ok(Some(standin::Plan { picks, auto: true }))
        }
    }
}

/// The stand-in that encodes this presentation, or None for the 32B (with the reason in the log and `why`): the one
/// asked, or with `auto` the 32B when it fits the card's room now, else the best stand-in that does
/// (nextsycl_diffusion::encoder_fit)
fn standin_pick(dev: &Arc<Device>, pieces: &[Piece], files: &TeFiles, ctl: &mut Ctl, why: &mut String) -> Result<Option<crate::standin::StandIn>> {
    use nextsycl_diffusion::encoder_fit::{pick, Fit};
    let Some(plan) = files.standin.as_ref() else { return Ok(None) };
    if !text_only(pieces) {
        *why = "the prompt shows the encoder pictures or effect embeddings: the 32B".into();
        ctl.say(format!("te     : {why}"));
        return Ok(None);
    }
    if !plan.auto {
        return Ok(plan.picks.first().cloned());
    }
    // what the 32B and each stand-in take on the card, against what can be had now (the card's free memory over the
    // reserve, and the kernels' book under its cap)
    let text: String = pieces.iter().filter_map(|p| match p {
        Piece::Text(t) => Some(t.as_str()),
        _ => None,
    }).collect();
    let tokens = crate::tokenizer::Tokenizer::load(files.tokenizer).and_then(|t| t.encode(&text)).map_or(512, |v| v.len().max(1));
    let native = crate::te::TextEncoder::open(files.te).map_or(u64::MAX, |t| t.card_bytes(tokens));
    let r = crate::budget::reserve();
    let book = crate::budget::room(dev.mem_cap(), dev.mem_used(), dev.mem_free(), r, dev.mem_scratch());
    // the 32B allocates in the kernels' book (capped), a stand-in through its own context: the card's free memory
    let free = dev.mem_free().map(|f| f.saturating_sub(r));
    let room = free.map_or(book, |f| f.min(book));
    let other_room = free.unwrap_or(book);
    let needs: Vec<u64> = plan.picks.iter().map(crate::standin::card_bytes).collect();
    let fit = pick(native, room, &needs, other_room);
    *why = match fit {
        Fit::Native => format!("auto: the 32B fits ({:.1} GiB of the {:.1} GiB that can be had)", gib(native), gib(room)),
        Fit::Other(i) => format!("auto: the 32B needs {:.1} GiB, {:.1} GiB can be had: the stand-in {} ({:.1} GiB of the card's {:.1} GiB free)", gib(native),
                                 gib(room), plan.picks[i].label, gib(needs[i]), gib(other_room)),
        Fit::None => format!("auto: neither the 32B ({:.1} GiB of {:.1}) nor a stand-in ({:.1} GiB free) fits: the 32B", gib(native), gib(room), gib(other_room)),
    };
    ctl.say(format!("te     : {why}"));
    Ok(match fit {
        Fit::Other(i) => plan.picks.get(i).cloned(),
        _ => None,
    })
}

/// The stand-in's conditioning for a text-only presentation, from the prompt cache when it has it (keyed on the
/// stand-in's files and the text): (conditioning, what it stands for: the rows' ids, no vision; seconds, the answer's
/// `text_encoder`)
fn standin_pieces(dev: &Arc<Device>, si: &crate::standin::StandIn, pieces: &[Piece], files: &TeFiles, why: &str, ctl: &mut Ctl)
                  -> Result<(Vec<f32>, crate::vision::Presented, usize, f64, Value)> {
    use crate::standin::TARGET;
    let text: String = pieces.iter().filter_map(|p| match p {
        Piece::Text(t) => Some(t.as_str()),
        _ => None,
    }).collect();
    let presented = |ids: Vec<u32>| crate::vision::Presented { tags: vec![1; ids.len()], ids, seen: Vec::new(), embeds: Vec::new() };
    let mut report = json!({"ran": "standin", "standin": si.label, "donor": si.donor.display().to_string(), "key": si.key.display().to_string()});
    if !why.is_empty() {
        report["why"] = json!(why);
    }
    // the prompt cache: the stand-in's files and the text
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (si.identity(), &text).hash(&mut h);
    let dir = std::env::var("H3_PROMPT_CACHE").map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())).join(".cache/nextsycl/h3-prompts"));
    let file = dir.join(format!("{:016x}.standin.f32", h.finish()));
    let ids_file = file.with_extension("ids");
    if let (Ok(b), Ok(ib)) = (std::fs::read(&file), std::fs::read(&ids_file)) {
        let ids: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if !ids.is_empty() && b.len() == ids.len() * TARGET * 4 {
            ctl.say(format!("encoded: {} x {TARGET} by the stand-in {}, from the prompt cache ({})", ids.len(), si.label, file.display()));
            let ctx = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            report["cached"] = json!(true);
            report["seconds"] = json!(0.0);
            return Ok((ctx, presented(ids), TARGET, 0.0, report));
        }
    }
    let cancel = ctl.cancel;
    let (ctx, ids, st) = crate::standin::encode(dev, si, &text, files.tokenizer, &|| cancel.load(Ordering::Relaxed), &mut |l| ctl.say(l))?;
    if std::fs::create_dir_all(&dir).is_ok() {
        let _ = std::fs::write(&file, ctx.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let _ = std::fs::write(&ids_file, ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    }
    report["seconds"] = json!(st.seconds);
    report["load_seconds"] = json!(st.load_s);
    report["pass_seconds"] = json!(st.pass_s);
    report["donor_tokens"] = json!(st.donor_tokens);
    if let Some(b) = st.card_used {
        report["card_used_gib"] = json!(gib(b));
    }
    Ok((ctx, presented(ids), TARGET, st.seconds, report))
}

/// A prompt -> the denoiser's text conditioning: the tokenizer and the text encoder, streamed layer by layer.
/// `check`: a run dump whose `context` is the reference's conditioning for the same prompt. `out`: a `.safetensors`
/// with `context` [1, L, 5120] and `token_tags`.
pub fn encode(dev: &Arc<Device>, threads: usize, prompt: &str, files: &TeFiles, out: Option<&Path>, check: Option<&Path>, ctl: &mut Ctl) -> Result<Value> {
    encode_with(dev, threads, &[], prompt, files, out, check, ctl)
}

/// The same with pictures ahead of the prompt (`<Picture i>: ` and each picture at its own size, sides rounded to 32),
/// as the image-to-video presentation shows its keyframes
#[allow(clippy::too_many_arguments)]
pub fn encode_with(dev: &Arc<Device>, threads: usize, pictures: &[&Path], prompt: &str, files: &TeFiles, out: Option<&Path>, check: Option<&Path>,
                   ctl: &mut Ctl) -> Result<Value> {
    let t_all = Instant::now();
    let mut pieces = Vec::new();
    for (i, p) in pictures.iter().enumerate() {
        let (pw, ph) = crate::media::size(p)?;
        let (w, h) = (round32(pw as f64), round32(ph as f64));
        let (px, _) = crate::media::read_frames_tail(p, 1, w, h, crate::media::Fit::Stretch)?;
        pieces.push(Piece::Text(format!("<Picture {}>: ", i + 1)));
        pieces.push(Piece::Vision(Frames { frames: vec![px], w, h }));
    }
    pieces.push(Piece::Text(prompt.to_string()));
    let (ctx, presented, hidden, secs, te) = encode_pieces_as(dev, threads, &pieces, files, ctl)?;
    let ids = presented.ids.clone();
    let mut report = json!({"tokens": ids.len(), "seconds": secs, "text_encoder": te});
    if let Some(c) = check {
        let d = Checkpoint::open(c)?;
        let want = crate::dtype::bytes_to_f32(&d.read("context")?, d.get("context")?.dtype)?;
        if want.len() == ctx.len() {
            let (rel, cos) = reference::compare(&ctx, &want);
            ctl.say(format!("check  : against the reference's conditioning: rel err {rel:.2e}, cosine {cos:.6}"));
            // per token, the worst
            let worst = ctx.chunks(hidden).zip(want.chunks(hidden)).map(|(a, b)| reference::compare(a, b).1).fold(1f64, f64::min);
            ctl.say(format!("check  : the worst token's cosine {worst:.6}"));
            report["cosine"] = json!(cos);
            report["worst_token_cosine"] = json!(worst);
        } else {
            ctl.say(format!("check  : the reference's conditioning has {} values ({:?}), ours {}", want.len(), d.get("context")?.shape, ctx.len()));
        }
    }
    if let Some(o) = out {
        let mut t = BTreeMap::new();
        t.insert("context".to_string(), (vec![1, ids.len(), hidden], ctx));
        t.insert("token_tags".to_string(), (vec![ids.len()], presented.tags.iter().map(|t| *t as f32).collect()));
        crate::safetensors::write_f32(o, &t, &BTreeMap::from([("prompt".to_string(), prompt.to_string())]))?;
        ctl.say(format!("written: {}", o.display()));
    }
    ctl.say(format!("total  : {:.1} s", t_all.elapsed().as_secs_f64()));
    Ok(report)
}

/// The tokenizer and the streamed text encoder: (conditioning [L, hidden], token ids, hidden, seconds).
pub fn encode_prompt(dev: &Arc<Device>, threads: usize, prompt: &str, files: &TeFiles, ctl: &mut Ctl) -> Result<(Vec<f32>, Vec<u32>, usize, f64)> {
    encode_presentation(dev, threads, &[], prompt, files, ctl)
}

/// The same with labels ahead of the prompt (`<Audio 1>: ` per reference audio): the reference tokenizes every
/// piece of the presentation on its own and joins the ids.
pub fn encode_presentation(dev: &Arc<Device>, threads: usize, labels: &[String], prompt: &str, files: &TeFiles, ctl: &mut Ctl) -> Result<(Vec<f32>, Vec<u32>, usize, f64)> {
    let mut pieces: Vec<Piece> = labels.iter().map(|l| Piece::Text(l.clone())).collect();
    pieces.push(Piece::Text(prompt.to_string()));
    let (ctx, p, hidden, secs) = encode_pieces(dev, threads, &pieces, files, ctl)?;
    Ok((ctx, p.ids, hidden, secs))
}

/// The presentation's pieces - text, and pictures through the vision tower - to the conditioning: (conditioning
/// [L, hidden], what was presented: ids, modality tags, vision blocks; hidden, seconds)
pub fn encode_pieces(dev: &Arc<Device>, threads: usize, pieces: &[Piece], files: &TeFiles, ctl: &mut Ctl) -> Result<(Vec<f32>, crate::vision::Presented, usize, f64)> {
    encode_pieces_as(dev, threads, pieces, files, ctl).map(|(c, p, h, s, _)| (c, p, h, s))
}

/// `encode_pieces`, and which encoder ran (the answer's `text_encoder`: the 32B or the stand-in, and why)
pub fn encode_pieces_as(dev: &Arc<Device>, threads: usize, pieces: &[Piece], files: &TeFiles, ctl: &mut Ctl)
                        -> Result<(Vec<f32>, crate::vision::Presented, usize, f64, Value)> {
    let mut why = String::new();
    if let Some(si) = standin_pick(dev, pieces, files, ctl, &mut why)? {
        return standin_pieces(dev, &si, pieces, files, &why, ctl);
    }
    let (te, tokenizer) = (files.te, files.tokenizer);
    let tok = crate::tokenizer::Tokenizer::load(tokenizer)?;
    let presented = crate::vision::present(pieces, &tok, files.visual, files.embeddings, dev.index, &mut |l| ctl.say(l))?;
    let ids = &presented.ids;
    ctl.say(format!("prompt : {} tokens{}", ids.len(), if presented.has_vision() {
        format!(" ({} in {} vision blocks)", presented.seen.iter().map(|s| s.grid.0 * s.grid.1 + 2).sum::<usize>(), presented.seen.len())
    } else {
        String::new()
    }));
    let enc = crate::te::TextEncoder::open(te)?;
    ctl.say(format!("te     : {} layers, hidden {}, {} query / {} key-value heads ({})", enc.layers, enc.hidden, enc.heads, enc.kv_heads, te.display()));
    let t0 = Instant::now();
    let cancel = ctl.cancel;
    let layers = enc.layers;
    let mut progress = ctl.progress.take();
    let r = enc.encode(dev, ids, &presented.seen, &presented.embeds, threads, &mut |i| {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error("cancelled".into()));
        }
        if let Some(p) = progress.as_mut() {
            p(i, layers);
        }
        Ok(())
    });
    ctl.progress = progress;
    let ctx = r?;
    let secs = t0.elapsed().as_secs_f64();
    ctl.say(format!("encoded: {} x {} in {secs:.1} s (layers from {}; {} attention)", ids.len(), enc.hidden, enc.source.lock().map(|s| s.clone()).unwrap_or_default(),
                    enc.attention.lock().map(|s| *s).unwrap_or_default()));
    let mut report = json!({"ran": "native", "seconds": secs});
    if !why.is_empty() {
        report["why"] = json!(why);
    }
    Ok((ctx, presented, enc.hidden, secs, report))
}

/// `f()` with the card's memory watched: (its result, the most the card's use rose over its level before, bytes) -
/// every process's use counted (the driver's free memory, polled every 10 ms)
fn watched<T>(dev: &Arc<Device>, f: impl FnOnce() -> Result<T>) -> Result<(T, u64)> {
    let before = dev.mem_free().unwrap_or(0);
    let low = std::sync::atomic::AtomicU64::new(before);
    let done = AtomicBool::new(false);
    let r = std::thread::scope(|sc| {
        sc.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                if let Some(f) = dev.mem_free() {
                    low.fetch_min(f, Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
        });
        let r = f();
        done.store(true, Ordering::Relaxed);
        r
    })?;
    Ok((r, before.saturating_sub(low.load(Ordering::Relaxed))))
}

/// Each token's end in bytes of the text, from its pieces
fn token_ends(pieces: &[Vec<u8>]) -> Vec<usize> {
    pieces.iter().scan(0, |o, p| {
        *o += p.len();
        Some(*o)
    }).collect()
}

/// For each target token (its end `t`), the donor row that covers its last byte: the first donor token ending at or
/// after it (a stand-in on the donor's own tokens - a ridge key - has other boundaries than the 32B's)
fn align_rows(target_ends: &[usize], donor_ends: &[usize]) -> Vec<usize> {
    target_ends.iter().map(|t| donor_ends.iter().position(|d| d >= t).unwrap_or(donor_ends.len().saturating_sub(1))).collect()
}

/// `te-check`: the stand-ins against the 32B on prompts (`prompts`: texts; `standins`: "donor:quant:kind" each), per
/// token: the cosine of each mapped row to the 32B's row of the same token (token 0 apart: the sink), the encode's time
/// and the card's peak use. `out`: each prompt's rows dumped there (`p<i>.native.f32`, `p<i>.<donor>-<quant>-<kind>.f32`,
/// with `.ids`), for the reference's check (reference/h3-platos-key)
fn te_check(e: &Engine, spec: &Value, ctl: &mut Ctl) -> Result<Value> {
    use crate::standin::{self, TARGET};
    let s = |k: &str| spec.get(k).and_then(|d| d.as_str()).filter(|v| !v.is_empty()).map(str::to_string);
    let prompts: Vec<String> = match (spec.get("prompts").and_then(Value::as_array), s("prompts_file")) {
        (Some(a), _) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        (None, Some(f)) => serde_json::from_str(&std::fs::read_to_string(&f).ctx(&f)?).map_err(|x| Error(format!("{f}: {x}")))?,
        _ => return Err("te-check needs \"prompts\" (texts) or \"prompts_file\" (a JSON list)".into()),
    };
    let standins: Vec<String> = spec.get("standins").and_then(Value::as_array).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    let te = s("te").ok_or("te-check needs \"te\": the 32B's GGUF")?;
    let tokenizer = s("tokenizer").ok_or("te-check needs \"tokenizer\"")?;
    let out = s("out").map(PathBuf::from);
    if let Some(o) = &out {
        std::fs::create_dir_all(o).ctx(o.display())?;
    }
    let write = |name: &str, rows: &[f32], ids: &[u32]| -> Result<()> {
        if let Some(o) = &out {
            std::fs::write(o.join(format!("{name}.f32")), rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            std::fs::write(o.join(format!("{name}.ids")), ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        Ok(())
    };
    let qwen = crate::tokenizer::Tokenizer::load_qwen(Path::new(&tokenizer))?;
    let get = |k: &str| s(k);
    let native_on = spec.get("native").and_then(Value::as_bool).unwrap_or(true);
    let mut table = Vec::new();
    for (i, prompt) in prompts.iter().enumerate() {
        let pieces = vec![Piece::Text(prompt.clone())];
        let files = TeFiles { te: Path::new(&te), tokenizer: Path::new(&tokenizer), visual: None, embeddings: None, standin: None };
        let (native, ids_n) = if native_on {
            let t0 = Instant::now();
            let ((ctx, p, _, _), peak) = watched(&e.dev, || encode_pieces(&e.dev, e.threads, &pieces, &files, ctl))?;
            let secs = t0.elapsed().as_secs_f64();
            write(&format!("p{i}.native"), &ctx, &p.ids)?;
            ctl.say(format!("te-check: prompt {i}: the 32B {} tokens in {secs:.2} s, the card up {:.2} GiB", p.ids.len(), gib(peak)));
            table.push(json!({"prompt": i, "encoder": "native", "tokens": p.ids.len(), "seconds": secs, "peak_gib": gib(peak)}));
            (ctx, p.ids)
        } else {
            (Vec::new(), Vec::new())
        };
        let t_ends = token_ends(&qwen.tokens_bytes(&ids_n));
        for one in &standins {
            let parts: Vec<&str> = one.split(':').collect();
            let [donor, quant, kind] = parts[..] else { return Err(Error(format!("standins: {one:?} is not donor:quant:kind"))) };
            let si = match standin::standin_files(&get, donor, quant, Some(kind), None) {
                Ok(x) => x,
                Err(x) => {
                    ctl.say(format!("te-check: {one}: {x}"));
                    table.push(json!({"prompt": i, "encoder": one, "error": x.0}));
                    continue;
                }
            };
            let cancel = ctl.cancel;
            let r = watched(&e.dev, || standin::encode(&e.dev, &si, prompt, Path::new(&tokenizer), &|| cancel.load(Ordering::Relaxed), &mut |l| ctl.say(l)));
            let ((ctx, ids, st), peak) = match r {
                Ok(x) => x,
                Err(x) => {
                    ctl.say(format!("te-check: {one}: {x}"));
                    table.push(json!({"prompt": i, "encoder": one, "error": x.0}));
                    continue;
                }
            };
            write(&format!("p{i}.{donor}-{quant}-{kind}"), &ctx, &ids)?;
            let mut row = json!({"prompt": i, "encoder": one, "rows": ids.len(), "seconds": st.seconds, "load_seconds": st.load_s, "pass_seconds": st.pass_s,
                                 "peak_gib": gib(peak), "card_used_gib": st.card_used.map(gib)});
            if native_on {
                // the rows each 32B token is compared with: the same token (one row a Qwen token), else the donor row over its
                // last byte
                let map: Vec<usize> = if ids == ids_n {
                    (0..ids.len()).collect()
                } else {
                    let tok = nextsycl_gguf::Gguf::open(&si.donor).map_err(|x| Error(x.0)).and_then(|f| nextsycl_tok::Tokenizer::from_gguf(&f).map_err(Error))?;
                    let d_ends = token_ends(&ids.iter().map(|d| tok.decode_bytes(&[*d])).collect::<Vec<_>>());
                    align_rows(&t_ends, &d_ends)
                };
                let cos: Vec<f64> = map.iter().enumerate().map(|(t, r)| {
                    reference::compare(&ctx[r * TARGET..(r + 1) * TARGET], &native[t * TARGET..(t + 1) * TARGET]).1
                }).collect();
                let rest: Vec<f64> = cos.iter().skip(1).copied().collect();
                let mut sorted = rest.clone();
                sorted.sort_by(|a, b| a.total_cmp(b));
                let mean = rest.iter().sum::<f64>() / rest.len().max(1) as f64;
                row["aligned"] = json!(if ids == ids_n { "same tokens" } else { "by last byte" });
                row["cos_token0"] = json!(cos.first());
                row["cos_mean"] = json!(mean);
                row["cos_min"] = json!(sorted.first());
                row["cos_p10"] = json!(sorted.get(sorted.len() / 10));
                ctl.say(format!("te-check: prompt {i}: {one}: cos mean {mean:.4} (p10 {:.4}, min {:.4}; token 0 {:.4}), {:.2} s, the card up {:.2} GiB",
                                sorted.get(sorted.len() / 10).unwrap_or(&0.0), sorted.first().unwrap_or(&0.0), cos.first().unwrap_or(&0.0), st.seconds, gib(peak)));
            }
            table.push(row);
        }
    }
    Ok(json!({"rows": table}))
}

/// What a `generate` job makes: the prompt, the canvas, the length, the sampling, the files it reads.
pub struct ClipSpec<'a> {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub seconds: f64,
    pub seed: u64,
    pub steps: usize,
    /// the sampler and the schedule (Euler on H3's own shifted schedule by default; the others are ComfyUI's)
    pub sampler: nextsycl_diffusion::Sampler,
    pub schedule: nextsycl_diffusion::Schedule,
    /// the noise levels of a distilled model's own schedule, as timesteps out of 1000 from 1000 down to 0 (Pika H3 Flex:
    /// 1000, 750, 500, 250, 100, 40, 0): each goes through the video shift, and the run takes one step between two
    /// (empty: `steps` on `schedule`)
    pub knots: Vec<f32>,
    /// a refine pass over a draft instead of a clip from noise (see `Refine`)
    pub refine: Option<Refine<'a>>,
    pub te: TeFiles<'a>,
    pub vaes: Vaes<'a>,
    /// LoRAs and their strengths (they stack)
    pub lora: Vec<(&'a Path, f32)>,
    pub inputs: ClipInputs<'a>,
    /// MPEG-Diffusion's two-track sampler (mpeg.rs) instead of the clip at full resolution all through
    pub mpeg: Option<crate::mpeg::Spec<'a>>,
    /// write the keyframes' rows as the denoiser is given them here (`cond_dump`: the conditioning checks)
    pub cond_dump: Option<&'a Path>,
    /// the merge gate's quick run (tooling/gate.sh `--logits-out`, `--gen-out`): the finished latents (video, then sound) and
    /// the frames (DWD's, else none) written as bytes to hash, and two `[prompt ...]` speed lines
    pub gate: Option<(&'a Path, &'a Path)>,
}

/// The request's `exposure_fix` settings
#[derive(Clone, Copy, Debug)]
pub struct ExposureOpts {
    pub offset: f32,
    pub ease: usize,
    pub target: Option<f32>,
}

/// What a clip is anchored to, as the reference's options name them (reference/h3x.py gen --help).
#[derive(Default)]
pub struct ClipInputs<'a> {
    /// a previous clip's `.lastlat.safetensors`: its last latent frame pinned at frame 0 (no decode, no codec)
    pub first_latent: Option<&'a Path>,
    /// a picture (or a video's last frame) pinned at frame 0 / at the last frame
    pub first_frame: Option<&'a Path>,
    pub last_frame: Option<&'a Path>,
    /// a picture whose exposure the keyframe pictures are matched to (a chain's drift fix)
    pub frame_ref: Option<&'a Path>,
    /// motion guides: the last N frames of a clip anchored as one moving keyframe at a frame (negative: from the end)
    pub guides: Vec<(&'a Path, usize, i64)>,
    /// the last seconds of a sound (`.lastaud.safetensors` or any media file) pinned at frame 0
    pub first_audio: Option<(&'a Path, f64)>,
    /// a driving soundtrack (a song) and the second of it at the clip's first frame: the clip's length of it is pinned
    /// under the whole clip as an audio keyframe (the picture is made to it) and laid under the finished clip
    pub soundtrack: Option<(&'a Path, f64)>,
    /// the exposure fixed after the decode (off by default; see exposure.rs): the lift, the ease-out frames, a luma
    /// (0..1) for the first frame when no guide gives one
    pub exposure_fix: Option<ExposureOpts>,
    /// how much to trust the video keyframes (0.999 by default; lower = trust a degraded anchor less)
    pub cond_noise_aug: Option<f32>,
    /// the flow shifts (12 and 3 by default)
    pub shift: Option<(f32, f32)>,
    /// reference audio, a voice to speak in: `<Audio 1>`, `<Audio 2>` ... in the prompt (up to 3)
    pub ref_audio: Vec<&'a Path>,
    /// reference pictures (identity, a look): `<Picture 1>` ... in the prompt (up to 9) - with references the clip is
    /// ref2va (the ref2va denoiser is the one trained for it)
    pub ref_images: Vec<&'a Path>,
    /// reference pictures at the reference pipeline's 2048-pixel short side instead of the clip's area (closer
    /// likeness, several times the tokens)
    pub ref_image_max: bool,
    /// reference clips (motion, a performance): `<Video 1>` ... (up to 3), 24 fps, their own sound as `<Audio j>`
    /// unless `ref_video_sound` is off
    pub ref_videos: Vec<&'a Path>,
    pub ref_video_sound: bool,
    /// the keyframe pictures also shown to the text encoder as `<Picture i>` (as ComfyUI's image-to-video node does;
    /// off: the latents alone, as before)
    pub te_pictures: bool,
    /// the Fun ControlNet-Union patch, and what it steers by: a control video (canny / depth / HED / MLSD / pose
    /// frames), and/or a mask video (white: regenerate) over a source video; its strength and the stretch of the
    /// schedule it acts on (start, end as fractions: 0, 1 = all of it)
    pub controlnet: Option<&'a Path>,
    pub control_video: Option<&'a Path>,
    pub control_mask: Option<&'a Path>,
    pub control_source: Option<&'a Path>,
    pub control_strength: f32,
    pub control_range: (f32, f32),
    /// the patch masks pixels after normalizing them (its `inpaint_masked_pixel_mode`)
    pub control_post_norm: bool,
    /// a checkpoint whose timestep curve (adaln_t_table) the ControlNet's blocks read instead of the denoiser's (the
    /// FL2VA denoiser's, under Ref2VA: the curve the patch was trained on)
    pub control_curve: Option<&'a Path>,
    /// the ControlNet's residuals on the references' rows too (ComfyUI's and nextcuda's placement; default on - false
    /// leaves the references' rows alone, an A/B)
    pub control_on_refs: bool,
    /// a masked run: a previous clip's `.latents.safetensors`; the parts not regenerated are kept from it (a source
    /// shorter than the clip is extended)
    pub source: Option<&'a Path>,
    /// the stretch to regenerate, in seconds [from, to)
    pub regen: Option<(f64, f64)>,
    /// and only inside this box, in pixels (x0, y0, x1, y1)
    pub regen_box: Option<(usize, usize, usize, usize)>,
}

/// A refine pass (NVlabs' Open-H3-Regenerate-2K, the refiner LoRA in `lora`): a draft's latents upscaled to this clip's
/// canvas, a little noise over them, and a few steps from a noise level below 1. The draft's sound is kept.
pub struct Refine<'a> {
    /// the draft's `.latents.safetensors`
    pub from: &'a Path,
    /// the latent upscaler
    pub upscaler: &'a Path,
    /// the noise levels, falling to 0 (NVlabs': 0.909375, 0.857143, 0.666667, 0)
    pub sigmas: Vec<f32>,
    /// set by `generate_windows`: this run is one window of a longer draft, and stops at its latents
    pub window: bool,
    /// and the whole draft already upscaled, so every window starts from the same upscale
    pub upscaled: Option<Vec<f32>>,
    /// the window's first latent frame in the draft (a multiple of 5, a group's start)
    pub start: usize,
    /// the window before this one: its finished latents, the frame there that lines up with this window's first, and
    /// how many of its frames this window keeps instead of generating
    pub keep: Option<(PathBuf, usize, usize)>,
}

/// The latent frames of one refine window: 3 s, what a 32 GB card holds at 2560x1472
const REFINE_WINDOW: usize = 22;
/// Latent frames between window starts (a group of 5 is 17 pixel frames)
const REFINE_STRIDE: usize = 15;

/// A draft's windows: (first latent frame, frames kept from the window before). The last two frames of a window are
/// replaced by the next one's, whose context reaches past them; the last window is moved back to end with the draft.
fn refine_windows(total: usize, win: usize, stride: usize) -> Vec<(usize, usize)> {
    let mut out = vec![(0, 0)];
    let mut s = 0;
    while s + win < total {
        let next = (s + stride).min(total - win);
        out.push((next, s + win - next - 2));
        s = next;
    }
    out
}

/// One latent frame range [start, start + t) of [C, T, H, W]
fn crop_frames(v: &[f32], channels: usize, total: usize, n: usize, start: usize, t: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(channels * t * n);
    for ch in 0..channels {
        out.extend_from_slice(&v[(ch * total + start) * n..(ch * total + start + t) * n]);
    }
    out
}

/// The "noise" a sampler that starts at `noise * s0` needs to start at `(1 - s0) * clean + s0 * noise`
fn refine_noise(noise: &[f32], clean: &[f32], s0: f32) -> Vec<f32> {
    noise.iter().zip(clean).map(|(n, c)| n + c * (1.0 - s0) / s0).collect()
}

/// The draft's video latents doubled
fn upscale_draft(dev: &Arc<Device>, r: &Refine, cancel: &AtomicBool) -> Result<Vec<f32>> {
    let ck = Checkpoint::open(r.from)?;
    let ev = ck.get("samples.video")?.clone();
    let v = crate::dtype::bytes_to_f32(&ck.read("samples.video")?, ev.dtype)?;
    Ok(crate::upscale::Upscaler::load(dev, &Checkpoint::open(r.upscaler)?)?.upscale(&v, ev.shape[2], ev.shape[3], ev.shape[4], 2.0, &mut || {
        if cancel.load(Ordering::Relaxed) {
            return Err(Error("cancelled".into()));
        }
        Ok(())
    })?.0)
}

/// A refine pass's start: the draft's video latents upscaled x2 to `shape`, every video latent generated, its sound kept
fn refine_inpaint(dev: &Arc<Device>, r: &Refine, shape: Shape, cancel: &AtomicBool, ctl: &mut Ctl) -> Result<denoiser::Inpaint> {
    let ck = Checkpoint::open(r.from)?;
    let (ev, ea) = (ck.get("samples.video")?.clone(), ck.get("samples.audio")?.clone());
    let (t, h, w) = (ev.shape[2], ev.shape[3], ev.shape[4]);
    if h * 2 != shape.h || w * 2 != shape.w || r.start + shape.t > t || (!r.window && (t != shape.t || ea.shape[3] != shape.audio_t)) {
        return Err(Error(format!("{}: a draft of {t} frames {w}x{h} does not double to {} frames {}x{}", r.from.display(), shape.t, shape.w, shape.h)));
    }
    // a window's sound starts where its first pixel frame does: 5 latent frames are 17 pixel frames, 40 audio latents a second
    let audio_start = ((r.start as f64 / 5.0 * 17.0 / 24.0 * 40.0).round() as usize).min(ea.shape[3].saturating_sub(shape.audio_t));
    let a = crate::dtype::bytes_to_f32(&ck.read("samples.audio")?, ea.dtype)?;
    let source_a = crop_frames(&a, 64, ea.shape[3], 1, audio_start, shape.audio_t);
    let t0 = Instant::now();
    let mut source_v = match &r.upscaled {
        Some(z) => crop_frames(z, 24, t, shape.h * shape.w, r.start, shape.t),
        None => upscale_draft(dev, r, cancel)?,
    };
    ctl.say(format!("refine : draft {w}x{h} -> {}x{} latents in {:.1} s, from sigma {}", shape.w, shape.h, t0.elapsed().as_secs_f64(), r.sigmas[0]));
    let n = shape.h * shape.w;
    let mut mask_v = vec![1.0; shape.t * n];
    if let Some((p, at, frames)) = &r.keep {
        let (at, frames) = (*at, *frames);
        let ck = Checkpoint::open(p)?;
        let e = ck.get("samples.video")?.clone();
        if e.shape[3] != shape.h || e.shape[4] != shape.w || at + frames > e.shape[2] || frames > shape.t {
            return Err(Error(format!("{}: no {frames} frames from {at} for a {}x{} window", p.display(), shape.w, shape.h)));
        }
        let prev = crate::dtype::bytes_to_f32(&ck.read("samples.video")?, e.dtype)?;
        for ch in 0..24 {
            source_v[ch * shape.t * n..(ch * shape.t + frames) * n].copy_from_slice(&prev[(ch * e.shape[2] + at) * n..(ch * e.shape[2] + at + frames) * n]);
        }
        mask_v[..frames * n].fill(0.0);
        ctl.say(format!("refine : keeping {frames} frames from {}", p.display()));
    }
    Ok(denoiser::Inpaint { source_v, source_a, mask_v, mask_a: vec![0.0; shape.audio_t] })
}

/// The masks of a masked run from the source latents and the stretch / box to regenerate.
fn clip_inpaint(inp: &ClipInputs, shape: Shape) -> Result<Option<denoiser::Inpaint>> {
    let Some(src) = inp.source else { return Ok(None) };
    let ck = Checkpoint::open(src)?;
    let (ev, ea) = (ck.get("samples.video")?.clone(), ck.get("samples.audio")?.clone());
    let (st, sh_, sw) = (ev.shape[2], ev.shape[3], ev.shape[4]);
    let sat = ea.shape[3];
    if sh_ != shape.h || sw != shape.w {
        return Err(Error(format!("{}: a {}x{} latent for a {}x{} clip", src.display(), sw, sh_, shape.w, shape.h)));
    }
    let v = crate::dtype::bytes_to_f32(&ck.read("samples.video")?, ev.dtype)?;
    let a = crate::dtype::bytes_to_f32(&ck.read("samples.audio")?, ea.dtype)?;
    let (t, n, at) = (shape.t, shape.h * shape.w, shape.audio_t);
    // the source fitted to the clip (cut, or padded with zeros where the clip extends it)
    let mut source_v = vec![0f32; 24 * t * n];
    for c in 0..24 {
        for ti in 0..t.min(st) {
            source_v[(c * t + ti) * n..][..n].copy_from_slice(&v[(c * st + ti) * n..][..n]);
        }
    }
    let mut source_a = vec![0f32; 32 * 2 * at];
    for c in 0..64 {
        let k = at.min(sat);
        source_a[c * at..c * at + k].copy_from_slice(&a[c * sat..c * sat + k]);
    }
    // 1 = generate: where the source ends, and the stretch / box asked for
    let mut mask_v: Vec<f32> = (0..t * n).map(|i| if i / n >= st { 1.0 } else { 0.0 }).collect();
    let mut mask_a: Vec<f32> = (0..at).map(|i| if i >= sat { 1.0 } else { 0.0 }).collect();
    if let Some((from, to)) = inp.regen {
        let (f0, f1) = (from * 24.0, to * 24.0);
        let (bx0, by0, bx1, by1) = inp.regen_box.map(|(x0, y0, x1, y1)| (x0 / 16, y0 / 16, x1.div_ceil(16), y1.div_ceil(16))).unwrap_or((0, 0, shape.w, shape.h));
        for ti in 0..t {
            // the pixel frames latent frame ti covers: frame 0 alone, then four each
            let (p0, p1) = if ti == 0 { (0.0, 1.0) } else { ((1 + 4 * (ti - 1)) as f64, (1 + 4 * ti) as f64) };
            if p1 <= f0 || p0 >= f1 {
                continue;
            }
            for y in by0..by1.min(shape.h) {
                for x in bx0..bx1.min(shape.w) {
                    mask_v[ti * n + y * shape.w + x] = 1.0;
                }
            }
        }
        for (j, m) in mask_a.iter_mut().enumerate() {
            let (s0, s1) = (j as f64 / 40.0, (j + 1) as f64 / 40.0);
            if s1 > from && s0 < to {
                *m = 1.0;
            }
        }
    }
    if mask_v.iter().all(|m| *m == 0.0) && mask_a.iter().all(|m| *m == 0.0) {
        return Err(Error("a source and nothing to regenerate: give regen (seconds) or a longer clip than the source".into()));
    }
    Ok(Some(denoiser::Inpaint { source_v, source_a, mask_v, mask_a }))
}

/// The frame a run of frames starts at and their luma (0..1)
type Anchor = (usize, Vec<f32>);

/// guide_clip -> the guides: "<clip or picture>[:frames[:at]]", several comma-separated (frames 22 and at 0 by default; a
/// picture or frames under 5: one frame, a keyframe for the pose alone)
fn parse_guides(g: &str) -> Vec<(&Path, usize, i64)> {
    g.split(',').map(str::trim).filter(|x| !x.is_empty()).map(|one| {
        let mut it = one.split(':');
        let p = it.next().unwrap_or(one);
        let n = it.next().and_then(|v| v.parse().ok()).unwrap_or(if is_still(Path::new(p)) { 1 } else { 22 });
        let i = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        (Path::new(p), n, i)
    }).collect()
}

fn is_still(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| ["png", "jpg", "jpeg", "webp"].contains(&e.to_lowercase().as_str()))
}

/// The conditioning checks' dump (`cond_dump`, docs/ports/mpeg-diffusion.md): each keyframe segment's rows as the
/// denoiser is given them (patches or stereo rows, augmented, before the patch projection), their positions and their
/// timesteps at `sigma` (the first step's), the layout's segments; for comparing two runs' conditioning exactly
fn write_cond_dump(path: &Path, d: &Denoiser, cond: &Conditions, sigma: f32) -> Result<()> {
    use crate::layout::Kind;
    let (sh, o) = (d.shape, d.outer);
    let ts = d.row_timesteps(sigma);
    let segs: Vec<_> = d.layout.segments.iter().filter(|s| matches!(s.kind, Kind::Cond | Kind::CondAudio)).collect();
    let mut rows = Vec::new();
    for k in &cond.keyframes {
        if let Some((v, vt)) = &k.video {
            rows.push(denoiser::keyframe_rows(v, o.video_c, (*vt, sh.h, sh.w), cond.visual_aug, cond.seed));
        }
        if let Some((a, rt)) = &k.audio {
            rows.push(denoiser::augment(denoiser::pack_audio(a, o.audio_c, *rt), cond.audio_aug, cond.seed + 1));
        }
    }
    if rows.len() != segs.len() {
        return Err(Error(format!("cond_dump: {} keyframe row sets for {} segments", rows.len(), segs.len())));
    }
    let mut m: BTreeMap<String, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    for (i, (s, r)) in segs.iter().zip(rows).enumerate() {
        let n = s.stop - s.start;
        m.insert(format!("seg{i}.rows"), (vec![n, r.len() / n.max(1)], r));
        m.insert(format!("seg{i}.positions"), (vec![n, 3], d.layout.positions[s.start * 3..s.stop * 3].iter().map(|x| *x as f32).collect()));
        m.insert(format!("seg{i}.t"), (vec![n], ts[s.start..s.stop].iter().map(|x| *x as f32).collect()));
    }
    let meta = BTreeMap::from([
        ("segments".to_string(), d.layout.segments.iter().map(|s| format!("{:?}:{}:{}", s.kind, s.start, s.stop)).collect::<Vec<_>>().join(",")),
        ("shape".to_string(), format!("{} {} {} {}", sh.t, sh.h, sh.w, sh.audio_t)),
        ("sigma".to_string(), format!("{sigma:.9}")),
    ]);
    crate::safetensors::write_f32(path, &m, &meta)
}

/// The video keyframes and audio keyframe of a clip, encoded (the encoders loaded only when a picture or sound
/// needs them). `video_only`: the pictures and guides alone (MPEG-Diffusion's half-size encodings, the sound being
/// the same at any size).
fn clip_keyframes(dev: &Arc<Device>, inp: &ClipInputs, vaes: &Vaes, (w, h, frames): (usize, usize, usize), video_only: bool, ctl: &mut Ctl)
                  -> Result<(Vec<KeyframeIn>, Vec<Frames>, Option<Anchor>)> {
    let mut kfs: Vec<KeyframeIn> = Vec::new();
    let pictures = std::cell::RefCell::new(Vec::new());
    // the luma of the frames the clip should start with (the exposure fix): a guide's, else the first picture's
    let mut anchor: Option<Anchor> = None;
    let needs_venc = inp.first_frame.is_some() || inp.last_frame.is_some() || !inp.guides.is_empty();
    let venc = match needs_venc {
        true => Some(crate::venc::VideoEncoder::load(dev, &Checkpoint::open(vaes.video)?)?),
        false => None,
    };
    let reference_luma = match inp.frame_ref {
        Some(p) => Some(crate::media::luma(&crate::media::read_frames_tail(p, 1, w, h, crate::media::Fit::Stretch)?.0)),
        None => None,
    };
    let picture = |path: &Path, index: usize, what: &str, ctl: &mut Ctl| -> Result<KeyframeIn> {
        let (mut px, _) = crate::media::read_frames_tail(path, 1, w, h, crate::media::Fit::Stretch)?;
        if let Some(rl) = reference_luma {
            let l = crate::media::luma(&px);
            if l > 1e-4 {
                // correct the drift, never re-grade the shot
                let g = (rl / l).clamp(0.75, 1.35);
                px.iter_mut().for_each(|v| *v = (*v * g).clamp(0.0, 1.0));
                ctl.say(format!("exposure: {what} Y {:.1} -> {:.1}, gain {g:.3}", l * 255.0, rl * 255.0));
            }
        }
        let (z, vt) = venc.as_ref().expect("encoder loaded").encode(&px, 1, h, w, &mut || Ok(()))?;
        ctl.say(format!("keyframe: {what} {} at frame {index}", path.display()));
        pictures.borrow_mut().push(Frames { frames: vec![px], w, h });
        Ok(KeyframeIn { frame_index: index, video: Some((z, vt)), audio: None })
    };
    if let Some(p) = inp.first_latent {
        let ck = Checkpoint::open(p)?;
        let e = ck.get("latent")?; // [1, 24, 1, H, W]
        if e.shape[3] != h / 16 || e.shape[4] != w / 16 {
            return Err(Error(format!("{}: a {:?} latent for a {w}x{h} clip", p.display(), e.shape)));
        }
        let z = crate::dtype::bytes_to_f32(&ck.read("latent")?, e.dtype)?;
        ctl.say(format!("keyframe: last latent of {} at frame 0", p.display()));
        kfs.push(KeyframeIn { frame_index: 0, video: Some((z, e.shape[2])), audio: None });
    } else if let Some(p) = inp.first_frame {
        kfs.push(picture(p, 0, "first frame", ctl)?);
    }
    if let Some(p) = inp.last_frame {
        kfs.push(picture(p, frames - 1, "last frame", ctl)?);
    }
    for (p, n, idx) in &inp.guides {
        // a still is fitted as first_frame / last_frame are (stretched), a clip's frames as before (cover)
        let still = is_still(p);
        let fit = if still { crate::media::Fit::Stretch } else { crate::media::Fit::Cover };
        let (mut px, mut got) = crate::media::read_frames_tail(p, *n, w, h, fit)?;
        // guide clips run 5, 22, 39 ... frames (17k + 5); fewer than 5: the first picture alone
        let fsz = w * h * 3;
        let mut start = 0;
        if got < 5 {
            got = 1;
        } else {
            while got % 17 != 5 {
                got -= 1;
                start += 1;
            }
        }
        let index = if *idx >= 0 { *idx as usize } else { (frames as i64 + idx).max(0) as usize };
        if index + got > frames {
            return Err(Error(format!("a {got}-frame guide at frame {idx} does not fit in the clip's {frames} frames")));
        }
        // a one-frame guide (a picture) takes exposure_ref's gain as a first_frame / last_frame picture does; a moving guide
        // is used as it is
        if let (1, Some(rl)) = (got, reference_luma) {
            let f = &mut px[start * fsz..(start + 1) * fsz];
            let l = crate::media::luma(f);
            if l > 1e-4 {
                let g = (rl / l).clamp(0.75, 1.35);
                f.iter_mut().for_each(|v| *v = (*v * g).clamp(0.0, 1.0));
                ctl.say(format!("exposure: guide {} Y {:.1} -> {:.1}, gain {g:.3}", p.display(), l * 255.0, rl * 255.0));
            }
        }
        if inp.exposure_fix.is_some() && anchor.is_none() {
            anchor = Some((index, (start..start + got).map(|f| crate::media::luma(&px[f * fsz..(f + 1) * fsz])).collect()));
        }
        let (z, vt) = venc.as_ref().expect("encoder loaded").encode(&px[start * fsz..(start + got) * fsz], got, h, w, &mut || ctl.check())?;
        ctl.say(format!("keyframe: motion guide, last {got} frames of {} ({vt} latent frames) at frame {index}", p.display()));
        kfs.push(KeyframeIn { frame_index: index, video: Some((z, vt)), audio: None });
    }
    drop(venc);
    if let Some((p, secs)) = inp.first_audio.filter(|_| !video_only) {
        // the audio encoder needs ~0.6 s at least (0.5 s fails in its convolutions); H3 held it to 1 s, which with a
        // 22-frame (0.917 s) motion guide carries 2 frames more sound than picture - so the floor is 0.75 s
        let secs = secs.max(0.75);
        let rate = crate::audio::SAMPLE_RATE;
        let chans: Vec<Vec<f32>> = if p.extension().is_some_and(|e| e == "safetensors") {
            let ck = Checkpoint::open(p)?;
            let e = ck.get("waveform")?; // [1, C, L]
            let w = crate::dtype::bytes_to_f32(&ck.read("waveform")?, e.dtype)?;
            let (c, l) = (e.shape[1], e.shape[2]);
            let keep = ((secs * rate as f64) as usize).min(l);
            (0..2).map(|ch| w[ch.min(c - 1) * l + l - keep..ch.min(c - 1) * l + l].to_vec()).collect()
        } else {
            crate::media::read_audio_tail(p, secs, rate)?
        };
        let aenc = crate::audio::AudioEncoder::load(dev, &Checkpoint::open(vaes.audio.ok_or("an audio keyframe needs the audio decoder's checkpoint (audio_vae)")?)?)?;
        let (z, rt) = aenc.encode(&chans)?;
        ctl.say(format!("keyframe: last {secs:.2} s of the sound of {} ({rt} latent frames) at frame 0", p.display()));
        // shares the frame-0 entry with a picture anchor, as the reference does
        match kfs.iter_mut().find(|k| k.frame_index == 0 && k.audio.is_none()) {
            Some(k) => k.audio = Some((z, rt)),
            None => kfs.push(KeyframeIn { frame_index: 0, video: None, audio: Some((z, rt)) }),
        }
    }
    if let Some((p, start)) = inp.soundtrack.filter(|_| !video_only) {
        // the clip's length of the song, encoded; fitted to the clip's audio latent length (cut, or its last frame repeated)
        let rate = crate::audio::SAMPLE_RATE;
        let at = (frames as f64 / 24.0 * 40.0).round() as usize;
        let chans = crate::media::read_audio_span(p, start, frames as f64 / 24.0, rate)?;
        let aenc = crate::audio::AudioEncoder::load(dev, &Checkpoint::open(vaes.audio.ok_or("a soundtrack needs the audio decoder's checkpoint (audio_vae)")?)?)?;
        let (z, rt) = aenc.encode(&chans)?;
        let fit: Vec<f32> = (0..64).flat_map(|c| (0..at).map(move |i| (c, i))).map(|(c, i)| z[c * rt + i.min(rt - 1)]).collect();
        ctl.say(format!("keyframe: the soundtrack {} from {start:.2} s ({} latent frames, {at} in the clip) under the whole clip", p.display(), rt));
        match kfs.iter_mut().find(|k| k.frame_index == 0 && k.audio.is_none()) {
            Some(k) => k.audio = Some((fit, at)),
            None => kfs.push(KeyframeIn { frame_index: 0, video: None, audio: Some((fit, at)) }),
        }
    }
    Ok((kfs, pictures.into_inner(), anchor))
}

/// A video's frames at the model's 24 fps fitted to `n` (the last repeated when it is shorter), at the clip's size
fn frames_for(p: &Path, (w, h, n): (usize, usize, usize)) -> Result<Vec<f32>> {
    let (px, got) = crate::media::read_frames_at(p, w, h, crate::media::Fit::Cover, Some((24.0, n)))?;
    if got == 0 {
        return Err(Error(format!("{}: no frames", p.display())));
    }
    let f = w * h * 3;
    Ok((0..n).flat_map(|i| px[i.min(got - 1) * f..(i.min(got - 1) + 1) * f].to_vec()).collect())
}

/// The ControlNet's hint on the clip's latent grid, [channels, T, H, W]: the control video's latent (24 channels);
/// with a mask, also the visibility (1) and the source with the masked part blacked out (24) - zeros for what is not
/// given (ComfyUI's MiniMaxH3FunControlPatch.prepare_control_latent)
fn clip_control_hint(dev: &Arc<Device>, inp: &ClipInputs, vaes: &Vaes, (w, h, frames): (usize, usize, usize), shape: Shape, ctl: &mut Ctl)
                     -> Result<Option<(Vec<f32>, usize)>> {
    if inp.control_video.is_none() && inp.control_mask.is_none() {
        return Ok(None);
    }
    let venc = crate::venc::VideoEncoder::load(dev, &Checkpoint::open(vaes.video)?)?;
    let n_lat = 24 * shape.t * shape.h * shape.w;
    let encode = |px: &[f32], what: &str, ctl: &mut Ctl| -> Result<Vec<f32>> {
        let (z, vt) = venc.encode(px, frames, h, w, &mut || ctl.check())?;
        if vt != shape.t || z.len() != n_lat {
            return Err(Error(format!("the {what}'s latent is {vt} frames, the clip's {}", shape.t)));
        }
        Ok(z)
    };
    let control = match inp.control_video {
        Some(p) => {
            ctl.say(format!("control: {} as the control video", p.display()));
            Some(encode(&frames_for(p, (w, h, frames))?, "control video", ctl)?)
        }
        None => None,
    };
    let Some(mp) = inp.control_mask else {
        return Ok(control.map(|z| (z, 24)));
    };
    // the mask: white (above half) regenerates; per pixel, every frame
    let m = frames_for(mp, (w, h, frames))?;
    let vis: Vec<f32> = m.chunks_exact(3).map(|p| if (p[0] + p[1] + p[2]) / 3.0 > 0.5 { 0.0 } else { 1.0 }).collect();
    let mut source = match inp.control_source {
        Some(p) => frames_for(p, (w, h, frames))?,
        None => vec![0f32; frames * w * h * 3],
    };
    // the masked pixels: zero after the [-1, 1] normalization - mid grey - for a patch that says "post_norm" (the 2.0
    // file); black as ComfyUI's node does otherwise
    let fill = if inp.control_post_norm { 0.5 } else { 0.0 };
    source.iter_mut().enumerate().for_each(|(i, v)| *v = *v * vis[i / 3] + fill * (1.0 - vis[i / 3]));
    let kept = (vis.iter().map(|v| *v as f64).sum::<f64>() / vis.len() as f64) as f32;
    ctl.say(format!("control: mask {} over {} (regenerating {:.0}% of the pixels)", mp.display(),
                    inp.control_source.map_or("nothing (black)".into(), |p| p.display().to_string()), (1.0 - kept) * 100.0));
    let masked = encode(&source, "masked source", ctl)?;
    let vis_lat = crate::control::trilinear(&vis, (frames, h, w), (shape.t, shape.h, shape.w));
    let mut hint = control.unwrap_or_else(|| vec![0f32; n_lat]);
    hint.extend(vis_lat);
    hint.extend(masked);
    Ok(Some((hint, 49)))
}

const CANVAS_MULTIPLE: usize = 32;

fn round32(x: f64) -> usize {
    ((x / CANVAS_MULTIPLE as f64).round() as usize * CANVAS_MULTIPLE).max(CANVAS_MULTIPLE)
}

/// A reference clip's canvas: a 768 short side within 768 x 1344 pixels, each side to a multiple of 32 (ComfyUI's
/// adapt_canvas); a smaller clip keeps its own size
fn ref_clip_canvas(vw: usize, vh: usize) -> (usize, usize) {
    let ratio = vw as f64 / vh as f64;
    let (mut w, mut h) = if ratio >= 1.0 { (768.0 * ratio, 768.0) } else { (768.0, 768.0 / ratio) };
    let max = 768.0 * 1344.0;
    if w * h > max {
        let s = (max / (w * h)).sqrt();
        (w, h) = (w * s, h * s);
    }
    let (cw, ch) = (round32(w), round32(h));
    if vw * vh < cw * ch {
        (round32(vw as f64), round32(vh as f64))
    } else {
        (cw, ch)
    }
}

/// The references (ref2va, ComfyUI's MiniMaxH3ReferenceToVideo): their pieces of the presentation - pictures first,
/// then clips (a clip's sound labelled `<Audio j>` right before its `<Video k>`), then sounds - and their latents in
/// the same order
fn clip_refs(dev: &Arc<Device>, inp: &ClipInputs, vaes: &Vaes, (w, h, frames): (usize, usize, usize), ctl: &mut Ctl) -> Result<(Vec<Piece>, Vec<RefIn>)> {
    let (mut pieces, mut refs) = (Vec::new(), Vec::new());
    if inp.ref_images.is_empty() && inp.ref_videos.is_empty() && inp.ref_audio.is_empty() {
        return Ok((pieces, refs));
    }
    let venc = match inp.ref_images.is_empty() && inp.ref_videos.is_empty() {
        true => None,
        false => Some(crate::venc::VideoEncoder::load(dev, &Checkpoint::open(vaes.video)?)?),
    };
    let aenc = std::cell::OnceCell::new();
    let audio_enc = || -> Result<&crate::audio::AudioEncoder> {
        if aenc.get().is_none() {
            let ck = Checkpoint::open(vaes.audio.ok_or("reference sound needs the audio decoder's checkpoint (audio_vae)")?)?;
            let _ = aenc.set(crate::audio::AudioEncoder::load(dev, &ck)?);
        }
        Ok(aenc.get().expect("set above"))
    };
    let rate = crate::audio::SAMPLE_RATE;
    let (mut n_audio, mut n_video) = (0, 0);
    for (i, p) in inp.ref_images.iter().enumerate() {
        let (pw, ph) = crate::media::size(p)?;
        let scale = if inp.ref_image_max { (2048.0 / pw.min(ph) as f64).min(1.0) } else { ((w * h) as f64 / (pw * ph) as f64).sqrt().min(1.0) };
        let (tw, th) = (round32(pw as f64 * scale), round32(ph as f64 * scale));
        let (px, _) = crate::media::read_frames_tail(p, 1, tw, th, crate::media::Fit::Stretch)?;
        let (z, _) = venc.as_ref().expect("loaded for pictures").encode(&px, 1, th, tw, &mut || ctl.check())?;
        ctl.say(format!("ref    : <Picture {}> = {} ({tw}x{th})", i + 1, p.display()));
        pieces.push(Piece::Text(format!("<Picture {}>: ", i + 1)));
        pieces.push(Piece::Vision(Frames { frames: vec![px], w: tw, h: th }));
        refs.push(RefIn::Image { latent: z, h: th / 16, w: tw / 16 });
    }
    for p in &inp.ref_videos {
        let (vw, vh) = crate::media::size(p)?;
        let (cw, ch) = ref_clip_canvas(vw, vh);
        let (px, got) = crate::media::read_frames_at(p, cw, ch, crate::media::Fit::Stretch, Some((24.0, frames)))?;
        if got < 5 {
            return Err(Error(format!("{}: a reference clip needs 5 frames at least (~0.2 s at 24 fps)", p.display())));
        }
        let mut n = got;
        while n % 17 != 5 {
            n -= 1;
        }
        let fsz = cw * ch * 3;
        let sound = if inp.ref_video_sound { crate::media::read_audio_tail(p, 0.0, rate).ok().filter(|c| !c[0].is_empty()) } else { None };
        let audio = match sound {
            Some(chans) => {
                n_audio += 1;
                pieces.push(Piece::Text(format!("<Audio {n_audio}>: ")));
                Some(audio_enc()?.encode(&chans)?)
            }
            None => None,
        };
        n_video += 1;
        pieces.push(Piece::Text(format!("<Video {n_video}>: ")));
        pieces.extend(ref_video_blocks(&px, n, cw, ch));
        let (z, vt) = venc.as_ref().expect("loaded for clips").encode(&px[..n * fsz], n, ch, cw, &mut || ctl.check())?;
        ctl.say(format!("ref    : <Video {n_video}> = {} ({cw}x{ch}, {n} frames{})", p.display(),
                        audio.as_ref().map_or(String::new(), |a| format!(", its sound as <Audio {n_audio}>: {} latent frames", a.1))));
        refs.push(RefIn::Video { latent: z, t: vt, h: ch / 16, w: cw / 16, audio });
    }
    for p in &inp.ref_audio {
        let chans = crate::media::read_audio_tail(p, 0.0, rate)?;
        let (z, t) = audio_enc()?.encode(&chans)?;
        n_audio += 1;
        ctl.say(format!("ref    : <Audio {n_audio}> = {} ({:.1} s, {t} latent frames)", p.display(), chans[0].len() as f64 / rate as f64));
        pieces.push(Piece::Text(format!("<Audio {n_audio}>: ")));
        refs.push(RefIn::Audio { latent: z, t });
    }
    Ok((pieces, refs))
}

/// A reference clip's vision blocks for the text encoder (frames [n, h, w, 3] at 24 fps): it sees the clip at 2 fps,
/// two frames a block (an odd last one repeated), each block labelled with its middle time
pub(crate) fn ref_video_blocks(px: &[f32], n: usize, w: usize, h: usize) -> Vec<Piece> {
    let fsz = w * h * 3;
    let mut pieces = Vec::new();
    let picks: Vec<usize> = (0..n).step_by(12).collect();
    for (j, pair) in picks.chunks(2).enumerate() {
        let (a, b) = (pair[0], *pair.last().expect("non-empty"));
        let t = if pair.len() == 2 { (2 * j) as f64 / 2.0 + 0.25 } else { (2 * j) as f64 / 2.0 };
        pieces.push(Piece::Text(format!("<{t:.1} seconds>")));
        pieces.push(Piece::Vision(Frames { frames: vec![px[a * fsz..(a + 1) * fsz].to_vec(), px[b * fsz..(b + 1) * fsz].to_vec()], w, h }));
    }
    pieces
}

/// The model's frame grid: frames at 24 fps snapped up to 17k + 5; (frames, video latent frames, audio latent frames).
pub fn temporal_shape(seconds: f64) -> (usize, usize, usize) {
    let mut n = ((seconds * 24.0).round() as usize).max(5);
    while n % 17 != 5 {
        n += 1;
    }
    let lt = if n <= 5 { 2 } else { (n - 5) / 17 * 5 + 2 };
    (n, lt, (n as f64 / 24.0 * 40.0).round() as usize)
}

/// A whole clip in the engine: the prompt through the text encoder, the sampler on the loaded denoiser, the
/// (upscaler and) decoders, an .mp4.
pub fn generate(e: &Engine, c: &ClipSpec, out: &Path, ctl: &mut Ctl) -> Result<Value> {
    let t_all = Instant::now();
    if !c.width.is_multiple_of(32) || !c.height.is_multiple_of(32) {
        return Err(Error(format!("the canvas must be a multiple of 32 on both sides, got {}x{}", c.width, c.height)));
    }
    let (frames, lt, at) = temporal_shape(c.seconds);
    if c.inputs.soundtrack.is_some() && (c.inputs.first_audio.is_some() || c.inputs.source.is_some()) {
        return Err(Error("a soundtrack is the clip's whole sound: not with first_audio or a source".into()));
    }
    let shape = Shape { t: lt, h: c.height / 16, w: c.width / 16, audio_t: at };
    // pi-H3 (piflow.rs): the adapted model runs its own steps, LakonLab's schedule from the noise itself, Euler, and with
    // DWD makes the frames at the last step; it is the FL2VA model distilled (text, a first and a last frame)
    let pi = e.pi.as_ref();
    let c_steps = pi.map_or(c.steps, |p| p.steps);
    if let Some(p) = pi {
        let i = &c.inputs;
        if !p.refs && (!i.ref_images.is_empty() || !i.ref_videos.is_empty() || !i.ref_audio.is_empty()) {
            return Err(Error("pi-H3 is H3's FL2VA model distilled: a prompt, a first frame, a last frame - no reference pictures, clips or voices \
                              (ref2va needs the full H3 models)".into()));
        }
        if c.mpeg.is_some() || c.refine.is_some() || i.source.is_some() || i.control_video.is_some() || i.control_mask.is_some() {
            return Err(Error("pi-H3 takes no MPEG-Diffusion, refine pass, masked regeneration or ControlNet (not what it was distilled for)".into()));
        }
        ctl.say(format!("pi-h3  : {}", p.describe()));
        if c.steps != p.steps {
            ctl.say(format!("pi-h3  : {} steps asked; this adapter runs the {} it was distilled for", c.steps, p.steps));
        }
        if c.sampler != nextsycl_diffusion::Sampler::Euler || c.knots.len() >= 2 || c.schedule != nextsycl_diffusion::Schedule::Shift {
            ctl.say("pi-h3  : the sampler, schedule and knots asked are set aside: LakonLab's Euler on its own schedule".to_string());
        }
    }
    ctl.say(format!("clip   : {}x{}, {frames} frames ({:.2} s), {c_steps} steps, seed {}", c.width, c.height, frames as f64 / 24.0, c.seed));
    // a clip too long for the card even without its text and references is refused before anything loads
    if c.mpeg.is_none() && c.refine.is_none() {
        fit_clip(e, frames, c.width, c.height, 0, c.vaes.video, false, ctl)?;
    }
    // MPEG-Diffusion: the denoiser runs at half resolution, the full-res rows join it after the switch (mpeg.rs)
    let run_shape = match &c.mpeg {
        Some(_) => {
            let i = &c.inputs;
            if !c.width.is_multiple_of(64) || !c.height.is_multiple_of(64) {
                return Err(Error(format!("MPEG-Diffusion: the canvas must be a multiple of 64 on both sides, got {}x{}", c.width, c.height)));
            }
            if c.refine.is_some() || c.knots.len() >= 2 || c.sampler != nextsycl_diffusion::Sampler::Euler || c.schedule != nextsycl_diffusion::Schedule::Shift {
                return Err(Error("MPEG-Diffusion runs Euler on H3's own schedule: no refine, knots, other samplers or schedules".into()));
            }
            // keyframes (first_frame, last_frame, guide_clip) and sound (first_audio, soundtrack) condition both tracks
            // (mpeg.rs `Keyframes`); the rest is not ported
            if !i.ref_images.is_empty() || !i.ref_videos.is_empty() {
                return Err(Error("REF2VA is not supported by MPEG yet: reference pictures and clips (ref_images, ref_videos) need the Ref2VA denoiser".into()));
            }
            if !i.ref_audio.is_empty() {
                return Err(Error("MPEG-Diffusion takes no voice references (ref_audios) yet: the full-res model does".into()));
            }
            if i.first_latent.is_some() {
                return Err(Error("MPEG-Diffusion takes a first picture, not a latent (first_latent is at full resolution only): give first_frame".into()));
            }
            if i.control_video.is_some() || i.control_mask.is_some() || i.source.is_some() {
                return Err(Error("MPEG-Diffusion takes no ControlNet, mask or source (masked runs): the full-res model does".into()));
            }
            if c.vaes.upscale.is_some() && c.vaes.pixel.is_none() {
                return Err(Error("MPEG-Diffusion pastes decoded pixels: no latent upscaler (a pixel_upscaler works)".into()));
            }
            Shape { h: shape.h / 2, w: shape.w / 2, ..shape }
        }
        None => shape,
    };
    // the keyframes and the references first (their pictures are part of the prompt's presentation)
    let mut cond = Conditions { seed: c.seed, ..Conditions::default() };
    if let Some(a) = c.inputs.cond_noise_aug {
        cond.visual_aug = a;
    }
    let (keyframes, kf_pictures, guide_luma) = clip_keyframes(&e.dev, &c.inputs, &c.vaes, (c.width, c.height, frames), false, ctl)?;
    // MPEG-Diffusion: the denoiser (the half-res track) gets the pictures and guides encoded at half size, as H3 at half
    // resolution would; the full-res encodings wait for the switch (mpeg::cond_rows); the sound is the same latent
    let mut mpeg_kfs = crate::mpeg::Keyframes { visual_aug: cond.visual_aug, seed: c.seed, frames, ..Default::default() };
    cond.keyframes = match &c.mpeg {
        Some(_) => {
            let mut half = match keyframes.iter().any(|k| k.video.is_some()) {
                true => {
                    ctl.say(format!("mpeg   : the keyframes again at half size ({}x{}) for the half-res track", c.width / 2, c.height / 2));
                    clip_keyframes(&e.dev, &c.inputs, &c.vaes, (c.width / 2, c.height / 2, frames), true, ctl)?.0.into_iter().filter_map(|k| k.video).collect()
                }
                false => Vec::new(),
            }.into_iter();
            let mut lr = Vec::with_capacity(keyframes.len());
            for k in keyframes {
                let v = match &k.video {
                    Some((_, vt)) => Some(half.next().filter(|h| h.1 == *vt).ok_or("the half-size keyframes do not match the full-size ones")?),
                    None => None,
                };
                mpeg_kfs.list.push(crate::layout::Keyframe { frame_index: k.frame_index as f64, video_latent_t: v.as_ref().map(|v| v.1),
                                                             audio_latent_t: k.audio.as_ref().map(|a| a.1) });
                mpeg_kfs.video_hr.push(k.video.map(|v| v.0));
                lr.push(KeyframeIn { frame_index: k.frame_index, video: v, audio: k.audio });
            }
            lr
        }
        None => keyframes,
    };
    // the exposure fix's anchor: the guide's frames' luma, else the request's, else the first picture's
    let exposure = c.inputs.exposure_fix.map(|o| {
        let first = c.inputs.first_frame.is_some().then(|| kf_pictures.first().map(|f| crate::media::luma(&f.frames[0]))).flatten();
        let (anchor_at, anchor) = match (guide_luma, o.target.or(first)) {
            (Some(g), _) => g,
            (None, Some(l)) => (0, vec![l]),
            (None, None) => (0, Vec::new()),
        };
        ctl.say(format!("exposure: fix on - lift {:.1}, ease {} frames, anchor {} frame(s) at {anchor_at}", o.offset, o.ease, anchor.len()));
        crate::exposure::Exposure { offset: o.offset, ease: o.ease, anchor, anchor_at }
    });
    let (mut pieces, refs) = clip_refs(&e.dev, &c.inputs, &c.vaes, (c.width, c.height, frames), ctl)?;
    cond.refs = refs;
    if pieces.is_empty() && c.inputs.te_pictures && !kf_pictures.is_empty() {
        if c.te.visual.is_some() {
            for (i, f) in kf_pictures.into_iter().enumerate() {
                pieces.push(Piece::Text(format!("<Picture {}>: ", i + 1)));
                pieces.push(Piece::Vision(f));
            }
        } else {
            ctl.say("vision : no vision tower file (te_visual): the keyframes' pictures reach the denoiser only".to_string());
        }
    }
    pieces.push(Piece::Text(c.prompt.clone()));
    let (ctx, presented, hidden, te_secs, te_report) = encode_pieces_as(&e.dev, e.threads, &pieces, &c.te, ctl)?;
    let ids = &presented.ids;
    ctl.check()?;
    let mut lora: Option<crate::lora::LoraSet> = None;
    for (p, strength) in &c.lora {
        let l = crate::lora::LoraSet::load(&e.dev, &Checkpoint::open(p)?, *strength, e.model.blocks.len(), 2)?;
        if l.max_rank > crate::dit::MAX_LORA_RANK {
            return Err(Error(format!("LoRA rank {} is over {}", l.max_rank, crate::dit::MAX_LORA_RANK)));
        }
        ctl.say(format!("lora   : {} @ {strength} ({} layers, rank {})", p.display(), l.layers, l.max_rank));
        match lora.as_mut() {
            Some(set) => set.stack(l),
            None => lora = Some(l),
        }
    }
    let t0 = Instant::now();
    let text = {
        let refiner = TextRefiner::load(&e.dev, &e.ck, e.threads)?;
        let t = Tensor::from_bytes(&e.dev, DType::BF16, &[ids.len(), hidden], &denoiser::bf16_bytes(&ctx))?;
        let r = refiner.run(&e.model.cfg, &t, lora.as_ref().map(|l| l.refiner.as_slice()))?;
        e.dev.wait()?;
        r
    };
    ctl.say(format!("text   : refined in {:.1} s", t0.elapsed().as_secs_f64()));
    let mut schedule = Schedule::default();
    if let Some((sv, sa)) = c.inputs.shift {
        schedule.shift_video = sv;
        schedule.shift_audio = sa;
    }
    let inpaint = match &c.refine {
        Some(r) => Some(refine_inpaint(&e.dev, r, shape, ctl.cancel, ctl)?),
        None => clip_inpaint(&c.inputs, shape)?,
    };
    // the ControlNet: its hint, and its blocks beside the denoiser's
    let hint = clip_control_hint(&e.dev, &c.inputs, &c.vaes, (c.width, c.height, frames), shape, ctl)?;
    let control = match (&hint, c.inputs.controlnet) {
        (None, _) => None,
        (Some(_), None) => return Err(Error("a control video or mask needs the ControlNet patch (\"controlnet\": its file)".into())),
        (Some(_), Some(p)) => {
            let t0 = Instant::now();
            // a fraction of the schedule -> a noise level on the video's shifted schedule (ComfyUI percent_to_sigma)
            let at = |f: f32| -> f32 {
                let s = schedule.shift_video;
                match f {
                    f if f <= 0.0 => 1.0,
                    f if f >= 1.0 => 0.0,
                    f => s * (1.0 - f) / (1.0 + (s - 1.0) * (1.0 - f)),
                }
            };
            let mut net = crate::control::Control::load(&e.dev, &Checkpoint::open(p)?, e.model.cfg, c.inputs.control_strength,
                                                        (at(c.inputs.control_range.0), at(c.inputs.control_range.1)), e.threads)?;
            net.on_refs = c.inputs.control_on_refs;
            if !net.on_refs && !cond.refs.is_empty() {
                ctl.say("control: its residuals kept off the references' rows (control_on_refs false)".to_string());
            }
            if let Some(cp) = c.inputs.control_curve {
                let t = crate::dit::host(&Checkpoint::open(cp)?, "adaln_t_table")?;
                if t.len() != e.outer.t_table.len() {
                    return Err(Error(format!("control_curve {}: a timestep curve of {} values, the denoiser's has {}", cp.display(), t.len(), e.outer.t_table.len())));
                }
                if t != e.outer.t_table {
                    ctl.say(format!("control: its blocks on the timestep curve of {}", cp.display()));
                    net.curve = Some(t);
                }
            }
            ctl.say(format!("control: {} blocks after layers {:?}, strength {}, loaded in {:.1} s", net.at.len(), net.at, c.inputs.control_strength,
                            t0.elapsed().as_secs_f64()));
            Some(net)
        }
    };
    // the card's room for the sequence, before any of it is made: refused here with the longest clip that fits, or
    // the MLP in row chunks when that is what fits
    if c.mpeg.is_none() {
        let tokens = cond.layout(ids.len(), run_shape)?.tokens();
        let other = tokens - clip_rows(run_shape);
        cond.mlp_rows = fit_clip(e, frames, c.width, c.height, other, c.vaes.video, true, ctl)?;
    }
    // vision blocks run on the video tables (tag 0), the rest on the text ones
    let tags = presented.has_vision().then(|| presented.tags.clone());
    let mut d = Denoiser::new(&e.model, &e.outer, text, tags, run_shape, schedule, &cond)?;
    d.lora = lora.as_ref();
    if let Some(p) = pi {
        d.base_lora = Some(&p.lora);
        d.pure_noise = true;
    }
    if let (Some(net), Some((h, ch))) = (control.as_ref(), hint.as_ref()) {
        d.set_control(net, h, *ch)?;
    }
    if let Some(p) = &inpaint {
        let gen_v = p.mask_v.iter().filter(|m| **m > 0.0).count() as f64 / p.mask_v.len() as f64;
        let gen_a = p.mask_a.iter().filter(|m| **m > 0.0).count() as f64 / p.mask_a.len() as f64;
        ctl.say(format!("masked : regenerating {:.0}% of the video, {:.0}% of the sound; the rest kept from the source", gen_v * 100.0, gen_a * 100.0));
        d.masks = Some(denoiser::RowMasks::new(p, shape));
    }
    let n_v = 24 * shape.t * shape.h * shape.w;
    let (noise_v, noise_a) = match &c.refine {
        // a window of a longer draft: its part of the whole draft's noise, so windows agree where they overlap
        Some(r) if r.window => {
            let total = Checkpoint::open(r.from)?.get("samples.video")?.shape[2];
            let (v, a) = crate::noise::clip_noise(c.seed, 24 * total * shape.h * shape.w, 32 * 2 * shape.audio_t);
            (crop_frames(&v, 24, total, shape.h * shape.w, r.start, shape.t), a)
        }
        _ => crate::noise::clip_noise(c.seed, n_v, 32 * 2 * shape.audio_t),
    };
    // H3's own schedule (the video shift), or one of ComfyUI's at that shift; pi-H3's own
    let sigmas = if let Some(p) = pi {
        crate::piflow::schedule(p.steps, crate::piflow::max_raw_t(p.steps).unwrap_or(1.0), crate::piflow::FINAL_STEP_SIZE_SCALE, schedule.shift_video)
    } else if let Some(r) = &c.refine {
        r.sigmas.clone()
    } else if c.knots.len() >= 2 {
        c.knots.iter().map(|k| denoiser::shifted(k / 1000.0, schedule.shift_video)).collect()
    } else if c.schedule == nextsycl_diffusion::Schedule::Shift {
        denoiser::sigmas(c.steps, schedule.shift_video)
    } else {
        nextsycl_diffusion::samplers::sigmas_for(c.sampler, c.schedule, c.steps as u32, schedule.shift_video)
    };
    if pi.is_some() {
        ctl.say(format!("sampler: euler from the noise itself on pi-Flow's schedule {:?} (shift {}; the audio at shift {})", sigmas, schedule.shift_video,
                        schedule.shift_audio));
    } else if c.knots.len() >= 2 {
        ctl.say(format!("sampler: {} on the knots {:?} ({} steps, shift {})", c.sampler.name(), c.knots, sigmas.len() - 1, schedule.shift_video));
    } else if c.sampler != nextsycl_diffusion::Sampler::Euler || c.schedule != nextsycl_diffusion::Schedule::Shift {
        ctl.say(format!("sampler: {} on the {} schedule ({} levels)", c.sampler.name(), c.schedule.name(), sigmas.len()));
    }
    let noise_v = match (&c.refine, &inpaint) {
        (Some(_), Some(p)) => refine_noise(&noise_v, &p.source_v, sigmas[0]),
        _ => noise_v,
    };
    ctl.say(format!("tokens : {} in the denoiser", d.tokens()));
    // DWD: the last step's call keeps the video rows' hidden states for the head
    if pi.is_some_and(|p| p.dwd.is_some()) {
        d.dwd = Some(denoiser::DwdCapture { at: sigmas[sigmas.len() - 2], ..Default::default() });
    }
    if let Some(p) = c.cond_dump {
        write_cond_dump(p, &d, &cond, sigmas[0])?;
        ctl.say(format!("dump   : the keyframes' rows written to {}", p.display()));
    }
    let nblocks = e.model.blocks.len();
    let mut steps = sigmas.len() - 1;
    let t0 = Instant::now();
    let mut paste = None;
    let mut mpeg_report = None;
    let mut mpeg_lr = None;
    let (v, a) = if let Some(m) = &c.mpeg {
        // the network calls: the half-res steps, then the tail's (the settings as this run's step count has them)
        let st = m.settings.for_steps(sigmas.len() - 1);
        steps = st.switch + st.tail(&sigmas).len() - 1;
        let dev = e.dev.clone();
        let cancel = ctl.cancel;
        let mut progress = ctl.progress.take();
        let mut times = Vec::new();
        let mut t_step = Instant::now();
        let r = crate::mpeg::sample(&mut d, m, &mpeg_kfs, &sigmas, c.vaes.video, e.threads, c.seed, &mut *ctl.log, &mut |i, b| {
            if b == 0 || b == nblocks / 2 {
                dev.wait()?;
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error("cancelled".into()));
                }
            }
            if let Some(p) = progress.as_mut() {
                p(i * nblocks + b, steps * nblocks);
            }
            Ok(())
        }, &mut |_| {
            times.push(t_step.elapsed().as_secs_f64());
            t_step = Instant::now();
            Ok(())
        });
        ctl.progress = progress;
        let r = r?;
        ctl.say(format!("sampled: {} steps ({} half-res, {} two-track) in {:.1} s ({})", r.calls.0 + r.calls.1, r.calls.0, r.calls.1,
                        t0.elapsed().as_secs_f64(), times.iter().map(|s| format!("{s:.2}")).collect::<Vec<_>>().join(" ")));
        let mut rep = r.report;
        rep["step_seconds"] = json!(times);
        mpeg_report = Some(rep);
        mpeg_lr = Some((r.paste.lr.clone(), r.paste.lr_h, r.paste.lr_w));
        paste = Some(r.paste);
        (r.video, r.audio)
    } else {
        let dev = e.dev.clone();
        let cancel = ctl.cancel;
        let mut progress = ctl.progress.take();
        let mut times = Vec::new();
        let mut t_step = Instant::now();
        let preview = out.with_extension("preview.png");
        let sampler = if pi.is_some() { nextsycl_diffusion::Sampler::Euler } else { c.sampler };
        let r = denoiser::sample_with(&mut d, sampler, &noise_v, &noise_a, &sigmas, inpaint.as_ref(), c.seed, &mut |_, dv, _| {
            times.push(t_step.elapsed().as_secs_f64());
            t_step = Instant::now();
            // the shot so far: the denoised estimate's middle frame (a failed write costs the preview only)
            let _ = write_preview(&preview, dv, shape);
            Ok(())
        }, &mut |i, b| {
            if b == 0 || b == nblocks / 2 {
                dev.wait()?;
                if cancel.load(Ordering::Relaxed) {
                    return Err(Error("cancelled".into()));
                }
            }
            if let Some(p) = progress.as_mut() {
                p(i * nblocks + b, steps * nblocks);
            }
            Ok(())
        });
        ctl.progress = progress;
        let (v, a) = r?;
        ctl.say(format!("sampled: {steps} steps in {:.1} s ({})", t0.elapsed().as_secs_f64(), times.iter().map(|s| format!("{s:.2}")).collect::<Vec<_>>().join(" ")));
        (v, a)
    };
    let sample_secs = t0.elapsed().as_secs_f64();
    let dwd_cap = d.dwd.take();
    drop(d);
    // the next clip's latent anchor: the last latent frame, before any upscaling
    {
        let n = shape.h * shape.w;
        let last: Vec<f32> = (0..24).flat_map(|ch| v[(ch * shape.t + shape.t - 1) * n..][..n].to_vec()).collect();
        let p = out.with_extension("lastlat.safetensors");
        crate::safetensors::write_f32(&p, &BTreeMap::from([("latent".to_string(), (vec![1, 24, 1, shape.h, shape.w], last))]), &BTreeMap::new())?;
        // and the whole clip's latents: a later masked run regenerates part of it or extends it
        let p = out.with_extension("latents.safetensors");
        let mut t = BTreeMap::from([
            ("samples.video".to_string(), (vec![1, 24, shape.t, shape.h, shape.w], v.clone())),
            ("samples.audio".to_string(), (vec![1, 32, 2, shape.audio_t], a.clone())),
        ]);
        // MPEG-Diffusion: its half-res track too (what an H3 run at half size would have made, until the switch)
        if let Some((lr, lh, lw)) = mpeg_lr {
            t.insert("mpeg.half_res_video".to_string(), (vec![1, 24, shape.t, lh, lw], lr));
        }
        crate::safetensors::write_f32(&p, &t, &BTreeMap::new())?;
    }
    if c.refine.as_ref().is_some_and(|r| r.window) {
        return Ok(json!({"sample_seconds": sample_secs}));
    }
    // DWD: the frames from the last step's hidden states, the video decoder skipped (without the room for the head, the
    // VAE decodes the last latents)
    let mut dwd_secs = None;
    let dwd = match (pi.and_then(|p| p.dwd.as_ref()), dwd_cap) {
        (Some(head), Some(cap)) if !cap.hidden.is_empty() => {
            let need = crate::dwd::DwdHead::need_bytes(shape.t, shape.h, shape.w) as u64;
            match e.dev.mem_free() {
                Some(free) if free < need + (3u64 << 29) => {
                    ctl.say(format!("dwd    : the head needs about {:.1} GiB, {:.1} GiB free: the video decoder instead", gib(need), gib(free)));
                    None
                }
                _ => {
                    let t0 = Instant::now();
                    let cancel = ctl.cancel;
                    let r = head.decode(&cap.hidden, &cap.temb, shape.t, shape.h / 2, shape.w / 2, &mut || match cancel.load(Ordering::Relaxed) {
                        true => Err(Error("cancelled".into())),
                        false => Ok(()),
                    })?;
                    let secs = t0.elapsed().as_secs_f64();
                    ctl.say(format!("dwd    : {} frames of {}x{} from the last step's hidden states in {secs:.1} s", r.1, shape.w * 16, shape.h * 16));
                    dwd_secs = Some(secs);
                    Some(r)
                }
            }
        }
        _ => None,
    };
    if let Some((lo, go)) = c.gate {
        let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(lo, [bytes(&v), bytes(&a)].concat()).ctx(format!("writing {}", lo.display()))?;
        std::fs::write(go, dwd.as_ref().map(|(px, _)| px.iter().map(|x| (x * 255.0).round() as u8).collect::<Vec<u8>>()).unwrap_or_default())
            .ctx(format!("writing {}", go.display()))?;
        let tokens = clip_rows(run_shape);
        ctl.say(format!("[prompt {tokens} clip tokens x {steps} steps in {sample_secs:.2} s ({:.1} tok/s)]", (tokens * steps) as f64 / sample_secs));
        if let (Some((_, f)), Some(sec)) = (&dwd, dwd_secs) {
            ctl.say(format!("[prompt {f} frames of {}x{} by the DWD head in {sec:.2} s ({:.1} tok/s)] (the second: thousands of pixels a second)", shape.w * 16,
                            shape.h * 16, (*f * shape.w * shape.h * 256) as f64 / 1000.0 / sec));
        }
    }
    let mut rep = decode_latents_chain(&e.dev, e.threads, Latents { video: v, t: shape.t, h: shape.h, w: shape.w, audio: Some((a, shape.audio_t)), paste, dwd },
                                       &c.vaes, Some(out), None, Some(out), exposure.as_ref(), ctl)?;
    if let Some(p) = pi {
        rep["pi"] = json!({"adapter": p.path.display().to_string(), "steps": p.steps, "dwd": dwd_secs.is_some(), "dwd_seconds": dwd_secs});
    }
    if let Some(m) = mpeg_report {
        rep["mpeg"] = m;
    }
    if let Some((p, start)) = c.inputs.soundtrack {
        // the clip carries the song itself, not the audio decoder's rendering of it
        crate::media::mux_sound(out, p, start, frames as f64 / 24.0)?;
        rep["soundtrack"] = json!({"path": p.display().to_string(), "start": start, "seconds": frames as f64 / 24.0});
    }
    let total = t_all.elapsed().as_secs_f64();
    rep["text_encoder_seconds"] = json!(te_secs);
    rep["text_encoder"] = te_report;
    rep["sample_seconds"] = json!(sample_secs);
    rep["total_seconds"] = json!(total);
    ctl.say(format!("clip   : {} in {total:.1} s", out.display()));
    ctl.say(memory_line(&e.dev, "after the clip"));
    trim_if_grown(&e.dev, ctl)?;
    Ok(rep)
}

/// After a clip: the kernels' caches given back when they hold more than `budget::OUTSIDE_LIMIT` of the card outside the
/// book (every clip's sequence is a new length and makes new primitives; they would otherwise pile up until the card
/// refuses memory)
fn trim_if_grown(dev: &Device, ctl: &mut Ctl) -> Result<()> {
    let total = crate::device::Device::list().ok().and_then(|l| l.into_iter().find(|g| g.index == dev.index)).map(|g| g.mem_bytes);
    if let (Some(total), Some(free)) = (total, dev.mem_free()) {
        let outside = crate::budget::outside_book(total, free, dev.mem_used());
        if crate::budget::should_trim(outside) {
            let t0 = Instant::now();
            dev.trim()?;
            ctl.say(format!("memory : {:.2} GiB outside the book: the kernels' caches given back in {:.1} s ({})", gib(outside), t0.elapsed().as_secs_f64(),
                            memory_line(dev, "now").trim_start_matches("memory : now: ")));
        }
    }
    Ok(())
}

/// The clip's own rows in the sequence: its video's 2x2 patches and its sound's two rows a latent frame
fn clip_rows(s: Shape) -> usize {
    s.t * (s.h / 2) * (s.w / 2) + 2 * s.audio_t
}

/// The card's memory as the engine sees it: its book, the cap, the card's free memory
pub fn memory_line(dev: &Device, when: &str) -> String {
    let free = dev.mem_free().map_or("-".into(), |f| format!("{:.2}", gib(f)));
    format!("memory : {when}: {:.2} GiB in the book (cap {:.2}), {free} GiB free on the card", gib(dev.mem_used()), gib(dev.mem_cap()))
}

/// Whether a clip of `frames` at `width` x `height`, with `other` tokens beside it, fits on the card now (the kernels'
/// caches given back first when that is what it takes): the MLP's rows at a time it runs with (None: all at once), or
/// the refusal with the longest clip that fits. `say`: report the plan.
#[allow(clippy::too_many_arguments)]
fn fit_clip(e: &Engine, frames: usize, width: usize, height: usize, other: usize, vae: &Path, say: bool, ctl: &mut Ctl) -> Result<Option<usize>> {
    use crate::budget;
    let dev = &e.dev;
    let cfg = &e.model.cfg;
    let vae_file = std::fs::metadata(vae).map_or(0, |m| m.len());
    let tokens = budget::clip_tokens(frames as f64 / 24.0, width, height, other);
    let r = budget::reserve();
    let room = || budget::room(dev.mem_cap(), dev.mem_used(), dev.mem_free(), r, dev.mem_scratch());
    let mut have = room();
    if budget::plan(cfg, tokens, vae_file, have).is_none() {
        dev.trim()?;
        have = room();
    }
    // this card with nothing on it but the model: what decides `too_long` (for good) against `no_room` (now)
    let empty = budget::room(dev.mem_cap(), dev.mem_used(), None, r, dev.mem_scratch());
    match budget::verdict(cfg, tokens, vae_file, have, empty) {
        budget::Verdict::NoRoom => {
            let total = Device::list().ok().and_then(|l| l.into_iter().find(|g| g.index == dev.index)).map_or(0, |g| g.mem_bytes);
            let others = dev.mem_free().map_or(0, |f| budget::outside_book(total, f, dev.mem_used()));
            Err(Error(budget::no_room(cfg, tokens, vae_file, have, others)))
        }
        budget::Verdict::TooLong => Err(Error(budget::too_long(cfg, frames, width, height, other, vae_file, empty))),
        budget::Verdict::Fits(p) => {
            if say {
                ctl.say(format!("memory : {tokens} tokens need about {:.1} GiB beside the model{}, {:.1} GiB can be had ({})", gib(p.need),
                                if p.mlp_rows < tokens { format!(" with the MLP {} rows at a time", p.mlp_rows) } else { String::new() }, gib(have),
                                memory_line(dev, "now").trim_start_matches("memory : now: ")));
            }
            Ok((p.mlp_rows < tokens).then_some(p.mlp_rows))
        }
    }
}

/// A refine pass over a draft too long for one card: overlapping windows, each keeping the frames it shares with the
/// window before, the finished latents joined and decoded once.
fn generate_windows(e: &Engine, mut c: ClipSpec, out: &Path, ctl: &mut Ctl) -> Result<Value> {
    let t_all = Instant::now();
    if c.inputs.soundtrack.is_some() || c.inputs.exposure_fix.is_some() {
        return Err(Error("a refine in windows takes no soundtrack or exposure_fix".into()));
    }
    let (frames, lt, at) = temporal_shape(c.seconds);
    let (h, w) = (c.height / 16, c.width / 16);
    let n = h * w;
    let (draft_a, draft_at) = {
        let r = c.refine.as_ref().ok_or("generate_windows needs a refine")?;
        let ck = Checkpoint::open(r.from)?;
        let (ev, ea) = (ck.get("samples.video")?.clone(), ck.get("samples.audio")?.clone());
        if ev.shape[2] != lt || ev.shape[3] * 2 != h || ev.shape[4] * 2 != w || ea.shape[3] != at {
            return Err(Error(format!("{}: a draft of {} frames {}x{} does not double to {lt} frames {w}x{h}", r.from.display(), ev.shape[2], ev.shape[4], ev.shape[3])));
        }
        (crate::dtype::bytes_to_f32(&ck.read("samples.audio")?, ea.dtype)?, ea.shape[3])
    };
    let t0 = Instant::now();
    let upscaled = upscale_draft(&e.dev, c.refine.as_ref().ok_or("generate_windows needs a refine")?, ctl.cancel)?;
    ctl.say(format!("refine : whole draft upscaled in {:.1} s", t0.elapsed().as_secs_f64()));
    c.refine.as_mut().ok_or("generate_windows needs a refine")?.upscaled = Some(upscaled);
    let plan = refine_windows(lt, REFINE_WINDOW, REFINE_STRIDE);
    let mut video = vec![0f32; 24 * lt * n];
    let part = |i: usize, ext: &str| out.with_extension(format!("w{i}.{ext}"));
    let mut prev_start = 0;
    c.seconds = (REFINE_WINDOW - 2) as f64 / 5.0 * 17.0 / 24.0 + 5.0 / 24.0;
    let mut sampled = 0.0;
    for (i, &(start, keep)) in plan.iter().enumerate() {
        ctl.say(format!("window : {}/{} from latent frame {start}, keeping {keep}", i + 1, plan.len()));
        let r = c.refine.as_mut().ok_or("generate_windows needs a refine")?;
        r.window = true;
        r.start = start;
        r.keep = (i > 0).then(|| (part(i - 1, "latents.safetensors"), start - prev_start, keep));
        let rep = generate(e, &c, &part(i, "mp4"), ctl)?;
        sampled += rep["sample_seconds"].as_f64().unwrap_or(0.0);
        let ck = Checkpoint::open(&part(i, "latents.safetensors"))?;
        let v = crate::dtype::bytes_to_f32(&ck.read("samples.video")?, ck.get("samples.video")?.dtype)?;
        for ch in 0..24 {
            for t in keep..REFINE_WINDOW {
                video[(ch * lt + start + t) * n..(ch * lt + start + t + 1) * n].copy_from_slice(&v[(ch * REFINE_WINDOW + t) * n..(ch * REFINE_WINDOW + t + 1) * n]);
            }
        }
        if i > 0 {
            let _ = std::fs::remove_file(part(i - 1, "latents.safetensors"));
        }
        for ext in ["lastlat.safetensors", "preview.png"] {
            let _ = std::fs::remove_file(part(i, ext));
        }
        prev_start = start;
    }
    let _ = std::fs::remove_file(part(plan.len() - 1, "latents.safetensors"));
    crate::safetensors::write_f32(&out.with_extension("latents.safetensors"), &BTreeMap::from([
        ("samples.video".to_string(), (vec![1, 24, lt, h, w], video.clone())),
        ("samples.audio".to_string(), (vec![1, 32, 2, draft_at], draft_a.clone())),
    ]), &BTreeMap::new())?;
    let mut rep = decode_latents_chain(&e.dev, e.threads, Latents { video, t: lt, h, w, audio: Some((draft_a, draft_at)), paste: None, dwd: None }, &c.vaes, Some(out), None, Some(out), None, ctl)?;
    let total = t_all.elapsed().as_secs_f64();
    rep["windows"] = json!(plan.len());
    rep["sample_seconds"] = json!(sampled);
    rep["total_seconds"] = json!(total);
    ctl.say(format!("clip   : {} ({frames} frames, {} windows) in {total:.1} s", out.display(), plan.len()));
    Ok(rep)
}

/// Latent channel -> RGB in [0, 1] (24 rows, then the offset): a least-squares fit of the clips' latents to their
/// decoded frames (held-out clip: r = 0.98, mean error 0.036) - a preview's colours, not the decoder's
const LATENT_RGB: [[f32; 3]; 25] = [
    [-0.0245, -0.05739, -0.05477], [0.03135, 0.05228, 0.02513], [0.1308, 0.07397, 0.01471], [0.09719, 0.0271, -0.07798],
    [0.05887, 0.07277, 0.01016], [0.08445, 0.06948, 0.03474], [0.02325, 0.02233, 0.03108], [0.0367, 0.0421, 0.04121],
    [0.01797, 0.0246, 0.03111], [0.14978, 0.12763, 0.14073], [-0.04545, -0.04475, -0.03529], [-0.03017, -0.02193, -0.00413],
    [0.0132, 0.01396, 0.02623], [-0.00713, 0.00399, 0.00554], [-0.00159, 0.01, 0.02435], [0.00283, -0.00604, -0.02108],
    [-0.00492, -0.0108, -0.01629], [-0.02036, -0.02123, -0.01064], [0.00093, -0.0006, -0.00354], [0.03749, 0.03516, 0.0389],
    [-0.00247, -0.0058, -0.00564], [-0.00975, -0.00785, -0.01178], [-0.00824, -0.00214, 0.0038], [7e-05, 0.00242, 0.00835],
    [0.49103, 0.45144, 0.42555],
];

/// The middle latent frame of `v` ([24, T, H, W]) as a picture [H, W, 3] by `LATENT_RGB`
pub fn latent_rgb(v: &[f32], shape: Shape) -> Vec<f32> {
    let n = shape.h * shape.w;
    let t = shape.t / 2;
    let mut px = vec![0.0f32; n * 3];
    for (i, p) in px.chunks_exact_mut(3).enumerate() {
        p.copy_from_slice(&LATENT_RGB[24]);
        for (ch, row) in LATENT_RGB[..24].iter().enumerate() {
            let x = v[(ch * shape.t + t) * n + i];
            p.iter_mut().zip(row).for_each(|(o, k)| *o += k * x);
        }
    }
    px
}

/// The preview beside the clip (written whole, then moved in: a reader never sees half of one)
fn write_preview(path: &Path, v: &[f32], shape: Shape) -> Result<()> {
    // four times the latent grid (a latent is 16 pixels): smooth enough to look at
    const UP: usize = 4;
    let (w, h) = (shape.w * UP, shape.h * UP);
    let small = latent_rgb(v, shape);
    let at = |x: usize, y: usize, c: usize| small[(y.min(shape.h - 1) * shape.w + x.min(shape.w - 1)) * 3 + c];
    let mut px = vec![0.0f32; w * h * 3];
    for y in 0..h {
        let fy = ((y as f32 + 0.5) / UP as f32 - 0.5).max(0.0);
        let (y0, ty) = (fy as usize, fy.fract());
        for x in 0..w {
            let fx = ((x as f32 + 0.5) / UP as f32 - 0.5).max(0.0);
            let (x0, tx) = (fx as usize, fx.fract());
            for c in 0..3 {
                let top = at(x0, y0, c) * (1.0 - tx) + at(x0 + 1, y0, c) * tx;
                let bot = at(x0, y0 + 1, c) * (1.0 - tx) + at(x0 + 1, y0 + 1, c) * tx;
                px[(y * w + x) * 3 + c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    let tmp = path.with_extension("tmp.png");
    crate::media::write_png(&tmp, &px, w, h)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// One job, as the daemon receives it: `{"kind": "bench-blocks", "tokens": 47173}` and so on.
pub fn run(e: &Engine, spec: &Value, ctl: &mut Ctl) -> Result<Value> {
    let kind = spec.get("kind").and_then(|k| k.as_str()).ok_or("a job needs a \"kind\"")?;
    // (`job --here` hands numbers over as floats: 177107 arrives as 177107.0)
    let num = |k: &str| spec.get(k).and_then(|v| v.as_u64().or_else(|| v.as_f64().filter(|f| *f >= 0.0 && f.fract() == 0.0).map(|f| f as u64))).map(|v| v as usize);
    match kind {
        "bench-blocks" => {
            let loras: Vec<&Path> = spec.get("loras").and_then(|v| v.as_str()).map(|v| v.split(',').filter(|p| !p.is_empty()).map(Path::new).collect())
                .unwrap_or_default();
            let merge = spec.get("merge").is_some_and(|v| v.as_bool() == Some(true) || v.as_f64() == Some(1.0));
            bench_blocks(e, num("tokens").unwrap_or(16500), num("blocks"), num("mlp_rows"), &loras, merge, ctl)
        }
        "check-block" => {
            let dump = spec.get("dump").and_then(|d| d.as_str()).ok_or("check-block needs \"dump\": a path the engine can read")?;
            check_block(e, Path::new(dump), ctl)
        }
        "denoise" => {
            let dump = spec.get("dump").and_then(|d| d.as_str()).ok_or("denoise needs \"dump\": a run dump the engine can read")?;
            let out = spec.get("out").and_then(|d| d.as_str()).map(Path::new);
            let s = |k: &str| spec.get(k).and_then(|d| d.as_str()).map(Path::new);
            // "trace": the first call written for reference/h3-moe/ref.py, with the stages of "trace_blocks" (comma-separated)
            let blocks: Vec<usize> = spec.get("trace_blocks").and_then(|v| v.as_str()).map(|v| v.split(',').filter_map(|b| b.trim().parse().ok()).collect())
                .unwrap_or_default();
            denoise(e, Path::new(dump), out, s("logits-out").zip(s("gen-out")), s("trace").map(|p| (p, blocks)), ctl)
        }
        "decode" => {
            let s = |k: &str| spec.get(k).and_then(|d| d.as_str()).map(Path::new);
            let latents = s("latents").ok_or("decode needs \"latents\": a latents file the engine can read")?;
            let video = s("vae").ok_or("decode needs \"vae\": the video decoder's checkpoint")?;
            let factor = spec.get("upscale").and_then(|v| v.as_f64()).unwrap_or(2.0) as f32;
            // "upscale": 1 decodes at the latents' own size, whatever upscaler the model's card names
            let upscale = s("upscaler").filter(|_| factor > 1.0).map(|p| (p, factor));
            let pixel = s("pixel_upscaler").map(|p| (p, factor));
            decode(&e.dev, e.threads, latents, &Vaes { video, audio: s("audio_vae"), upscale, pixel, fast: s("fast_vae") }, s("out"), s("check"), ctl)
        }
        "generate" => {
            let s = |k: &str| spec.get(k).and_then(|d| d.as_str());
            let n = |k: &str| spec.get(k).and_then(|d| d.as_f64());
            let prompt = match (s("prompt"), s("prompt_file")) {
                (Some(p), _) => p.to_string(),
                (None, Some(f)) => std::fs::read_to_string(f).map_err(|e| Error(format!("{f}: {e}")))?.trim().to_string(),
                _ => return Err(Error("generate needs \"prompt\" or \"prompt_file\"".into())),
            };
            let out = s("out").ok_or("generate needs \"out\": where to write the .mp4")?;
            let upscale = n("upscale").filter(|u| *u > 1.0);
            let c = ClipSpec {
                prompt,
                width: n("width").unwrap_or(384.0) as usize,
                height: n("height").unwrap_or(288.0) as usize,
                seconds: n("seconds").unwrap_or(2.0),
                seed: n("seed").unwrap_or(0.0) as u64,
                steps: n("steps").unwrap_or(8.0) as usize,
                sampler: match s("sampler") {
                    Some(x) => nextsycl_diffusion::Sampler::parse(x).ok_or_else(|| Error(format!("sampler {x}? ({})", nextsycl_diffusion::samplers::NAMES.join(", "))))?,
                    None => nextsycl_diffusion::Sampler::Euler,
                },
                schedule: match s("schedule") {
                    Some(x) => nextsycl_diffusion::Schedule::parse(x).ok_or_else(|| Error(format!("schedule {x}?")))?,
                    None => nextsycl_diffusion::Schedule::Shift,
                },
                knots: s("knots").map(|k| k.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default(),
                refine: match s("refine_from") {
                    Some(f) => Some(Refine {
                        from: Path::new(f),
                        upscaler: Path::new(s("refine_upscaler").ok_or("refine_from needs \"refine_upscaler\": the latent upscaler's file")?),
                        sigmas: s("refine_sigmas").unwrap_or("0.909375,0.857143,0.666667,0").split(',').filter_map(|x| x.trim().parse().ok()).collect(),
                        window: false,
                        upscaled: None,
                        start: 0,
                        keep: None,
                    }),
                    None => None,
                },
                te: TeFiles {
                    te: Path::new(s("te").unwrap_or("/models/teacher/qwen3vl_32b_minimax_h3-Q4_K_M.gguf")),
                    tokenizer: Path::new(s("tokenizer").unwrap_or("/app/tokenizer")),
                    visual: s("te_visual").map(Path::new).filter(|p| p.exists()),
                    embeddings: s("embeddings").map(Path::new).filter(|p| p.is_dir()),
                    standin: standin_of(spec)?,
                },
                vaes: Vaes {
                    video: Path::new(s("vae").unwrap_or("/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors")),
                    audio: Some(Path::new(s("audio_vae").unwrap_or("/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors"))),
                    upscale: upscale.map(|u| (Path::new(s("upscaler").unwrap_or("/models/upscaler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors")), u as f32)),
                    // "pixel_upscaler": an ESRGAN-type network's checkpoint - the frames enlarged instead of the latents
                    // (missing weights: a note in the log and the latent upscaler instead of a failed clip)
                    pixel: upscale.and_then(|u| s("pixel_upscaler").map(|p| (Path::new(p), u as f32))).filter(|(p, _)| {
                        let there = p.exists();
                        if !there {
                            ctl.say(format!("pixels : {} is not there - the latent upscaler instead", p.display()));
                        }
                        there
                    }),
                    fast: None,
                },
                lora: Vec::new(),
                inputs: ClipInputs {
                    first_latent: s("first_latent").map(Path::new),
                    first_frame: s("first_frame").map(Path::new),
                    last_frame: s("last_frame").map(Path::new),
                    frame_ref: s("first_frame_ref").map(Path::new),
                    guides: s("guide_clip").map(parse_guides).unwrap_or_default(),
                    first_audio: s("first_audio").map(|p| (Path::new(p), n("first_audio_s").unwrap_or(1.0))),
                    soundtrack: s("soundtrack").filter(|p| !p.is_empty()).map(|p| (Path::new(p), n("soundtrack_start").unwrap_or(0.0).max(0.0))),
                    exposure_fix: spec.get("exposure_fix").and_then(Value::as_bool).filter(|b| *b).map(|_| ExposureOpts {
                        offset: n("exposure_offset").unwrap_or(2.3) as f32,
                        ease: n("exposure_ease").unwrap_or(24.0).max(0.0) as usize,
                        target: n("exposure_target").map(|v| (v / 255.0) as f32),
                    }),
                    cond_noise_aug: n("cond_noise_aug").map(|v| v as f32),
                    shift: match (n("shift_video"), n("shift_audio")) {
                        (None, None) => None,
                        (v, a) => Some((v.unwrap_or(12.0) as f32, a.unwrap_or(3.0) as f32)),
                    },
                    ref_audio: s("ref_audio").map(|r| r.split(',').map(Path::new).take(3).collect()).unwrap_or_default(),
                    ref_images: s("ref_images").map(|r| r.split(',').filter(|x| !x.is_empty()).map(Path::new).take(9).collect()).unwrap_or_default(),
                    ref_image_max: s("ref_image_size") == Some("max"),
                    ref_videos: s("ref_videos").map(|r| r.split(',').filter(|x| !x.is_empty()).map(Path::new).take(3).collect()).unwrap_or_default(),
                    ref_video_sound: spec.get("ref_video_sound").and_then(Value::as_bool).unwrap_or(true),
                    te_pictures: spec.get("te_pictures").and_then(Value::as_bool).unwrap_or(true),
                    controlnet: s("controlnet").map(Path::new),
                    control_video: s("control_video").map(Path::new),
                    control_mask: s("control_mask").map(Path::new),
                    control_source: s("control_source").map(Path::new),
                    control_strength: n("control_strength").unwrap_or(1.0) as f32,
                    control_range: (n("control_start").unwrap_or(0.0) as f32, n("control_end").unwrap_or(1.0) as f32),
                    control_curve: s("control_curve").map(Path::new),
                    control_on_refs: spec.get("control_on_refs").and_then(Value::as_bool).unwrap_or(true),
                    control_post_norm: s("controlnet").and_then(|p| Checkpoint::open(Path::new(p)).ok())
                        .is_some_and(|ck| ck.metadata.get("inpaint_masked_pixel_mode").is_some_and(|m| m == "post_norm")),
                    source: s("source").map(Path::new),
                    regen: s("regen").and_then(|r| {
                        let (a, b) = r.split_once('-')?;
                        Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
                    }),
                    regen_box: s("regen_box").and_then(|r| {
                        let v: Vec<usize> = r.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                        (v.len() == 4).then(|| (v[0], v[1], v[2], v[3]))
                    }),
                },
                // MPEG-Diffusion (the model card's H3_MPEG: the engine adds "mpeg" and the card's files)
                mpeg: match spec.get("mpeg").and_then(Value::as_bool).unwrap_or(false) {
                    false => None,
                    true => Some(crate::mpeg::Spec {
                        maps: Path::new(s("mpeg_maps").ok_or("mpeg needs \"mpeg_maps\": the fitted K/V maps (up_maps_tt.safetensors)")?),
                        head: Path::new(s("region_head").ok_or("mpeg needs \"region_head\": the region head (region_head_tt.safetensors)")?),
                        dump: s("mpeg_dump").map(Path::new),
                        cond_dump: s("cond_dump").map(Path::new),
                        settings: crate::mpeg::Settings::from_env(&|k: &str| {
                            // a job's own key (mpeg_switch ...) over the variable (H3_MPEG_SWITCH ...)
                            let key = k.trim_start_matches("H3_").to_lowercase();
                            spec.get(&key).map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string)).or_else(|| std::env::var(k).ok())
                        }),
                    }),
                },
                // the conditioning checks: the keyframes' rows as the denoiser gets them (and, with mpeg, the switch's
                // two-track rows beside it: <cond_dump>.switch.safetensors)
                cond_dump: s("cond_dump").map(Path::new),
                gate: s("logits-out").zip(s("gen-out")).map(|(l, g)| (Path::new(l), Path::new(g))),
            };
            // "PATH[:STRENGTH][,PATH[:STRENGTH]...]"
            let lora: Vec<(&Path, f32)> = s("lora")
                .map(|l| {
                    l.split(',')
                        .filter(|x| !x.trim().is_empty())
                        .map(|x| {
                            let x = x.trim();
                            let (p, st) = x.rsplit_once(':').filter(|(_, st)| st.parse::<f32>().is_ok()).unwrap_or((x, "1"));
                            (Path::new(p), st.parse::<f32>().unwrap_or(1.0))
                        })
                        .collect()
                })
                .unwrap_or_default();
            let c = ClipSpec { lora, ..c };
            if c.refine.is_some() && temporal_shape(c.seconds).1 > REFINE_WINDOW {
                generate_windows(e, c, Path::new(out), ctl)
            } else {
                generate(e, &c, Path::new(out), ctl)
            }
        }
        "regen2k" => {
            let s = |k: &str| spec.get(k).and_then(|d| d.as_str());
            let n = |k: &str| spec.get(k).and_then(|d| d.as_f64());
            let need = |k: &str, what: &str| s(k).map(Path::new).ok_or_else(|| Error(format!("regen2k needs \"{k}\": {what}")));
            let out = need("out", "where to write the .mp4")?;
            let res = s("resolution").unwrap_or("2k");
            let (mut lw, mut lh, mut tw, mut th, mut keep) = crate::regen::resolution(res).ok_or_else(|| Error(format!("resolution {res}? (2k, 1080p)")))?;
            // other sizes ("WxH"), for checks at small sizes: the draft's canvas and the computed size
            let size = |k: &str| s(k).and_then(|v| v.split_once('x')).and_then(|(a, b)| Some((a.trim().parse::<usize>().ok()?, b.trim().parse::<usize>().ok()?)));
            if let Some((w, h)) = size("lq") {
                (lw, lh) = (w, h);
            }
            if let Some((w, h)) = size("size") {
                (tw, th, keep) = (w, h, h);
            }
            let caption = match (s("caption").or(s("prompt")), s("prompt_file")) {
                (Some(p), _) => p.to_string(),
                (None, Some(f)) => std::fs::read_to_string(f).map_err(|e| Error(format!("{f}: {e}")))?.trim().to_string(),
                _ => String::new(),
            };
            let sharp = n("sharp").unwrap_or(1.0) as f32;
            let r = crate::regen::RegenSpec {
                draft: need("draft", "the 768p draft clip (.mp4)")?,
                caption,
                seed: n("seed").unwrap_or(0.0) as u64,
                sampler: s("sampler").unwrap_or("up3").to_string(),
                sigmas: s("sigmas").map(|x| x.split(',').filter_map(|v| v.trim().parse().ok()).collect()),
                lq: (lw, lh),
                target: (tw, th),
                keep_h: keep,
                window: n("frames").map_or(crate::regen::FRAMES, |f| f as usize),
                limit: n("frames").map(|f| f as usize),
                te: TeFiles {
                    te: need("te", "the text encoder's GGUF")?,
                    tokenizer: Path::new(s("tokenizer").unwrap_or("/app/tokenizer")),
                    visual: s("te_visual").map(Path::new).filter(|p| p.exists()),
                    embeddings: None,
                    standin: None,
                },
                vae: need("vae", "the H3 video VAE")?,
                upscaler: need("upscaler", "the 3D-conv latent upscaler")?,
                ic_lora: need("ic_lora", "the IC LoRA")?,
                hyperflow: need("hyperflow", "HyperFlow's 8-step adapter")?,
                adaln: need("adaln", "the bf16 Ref2VA time embedder and AdaLN projections")?,
                sharp: s("sharp_lora").map(|p| (Path::new(p), sharp)),
                silence: need("silence", "the silence latent")?,
                // the decoder: "regen_vae" fast (the release's fast decoder, the card's regen_fast_vae file) or standard (the
                // H3 video decoder); the card's H3_REGEN_VAE sets it for the model, standard when neither says
                fast_vae: match s("regen_vae").unwrap_or("standard") {
                    "fast" => Some(need("regen_fast_vae", "the fast decoder (regen_vae fast)")?),
                    "standard" => None,
                    x => return Err(Error(format!("regen_vae {x}? (fast, standard)"))),
                },
                mlp_rows: n("mlp_rows").map_or(16384, |v| v as usize),
                check_dump: s("check_dump").map(Path::new),
                stop_after: s("stop_after"),
                merge_loras: match s("regen_loras").unwrap_or("side") {
                    "side" => false,
                    "merge" => true,
                    x => return Err(Error(format!("regen_loras {x}? (side, merge)"))),
                },
            };
            crate::regen::regen2k(e, &r, out, ctl)
        }
        "te-check" => te_check(e, spec, ctl),
        "encode" => {
            let s = |k: &str| spec.get(k).and_then(|d| d.as_str());
            let prompt = match (s("prompt"), s("prompt_file")) {
                (Some(p), _) => p.to_string(),
                (None, Some(f)) => std::fs::read_to_string(f).map_err(|e| Error(format!("{f}: {e}")))?.trim().to_string(),
                _ => return Err(Error("encode needs \"prompt\" or \"prompt_file\"".into())),
            };
            let te = s("te").ok_or("encode needs \"te\": the text encoder's GGUF file")?;
            let tokenizer = s("tokenizer").unwrap_or("/app/tokenizer");
            let pictures: Vec<&Path> = s("pictures").map(|r| r.split(',').filter(|x| !x.is_empty()).map(Path::new).collect()).unwrap_or_default();
            let files = TeFiles { te: Path::new(te), tokenizer: Path::new(tokenizer), visual: s("te_visual").map(Path::new), embeddings: s("embeddings").map(Path::new),
                                  standin: standin_of(spec)? };
            encode_with(&e.dev, e.threads, &pictures, &prompt, &files, s("out").map(Path::new), s("check").map(Path::new), ctl)
        }
        other => Err(Error(format!("unknown job kind {other:?} (known: bench-blocks, check-block, denoise, decode, encode, generate, regen2k, te-check)"))),
    }
}

#[cfg(test)]
mod standin_tests {
    use super::*;

    #[test]
    fn rows_align_by_the_byte_each_token_ends_on() {
        // target "a| big| dog" (ends 1, 5, 9) against donor "a big| do|g" (ends 5, 8, 9)
        assert_eq!(align_rows(&[1, 5, 9], &[5, 8, 9]), vec![0, 0, 2]);
        assert_eq!(token_ends(&[b"a".to_vec(), b" big".to_vec(), b" dog".to_vec()]), vec![1, 5, 9]);
    }

    #[test]
    fn pictures_and_embeddings_keep_the_32b() {
        assert!(text_only(&[Piece::Text("a fox".into())]));
        assert!(!text_only(&[Piece::Text("a fox embedding:bullet_time".into())]));
        assert!(!text_only(&[Piece::Text("<Picture 1>: ".into()), Piece::Vision(Frames { frames: vec![], w: 32, h: 32 })]));
    }

    #[test]
    fn a_job_names_its_stand_in_from_the_models_files() {
        let spec = json!({"te_key": "lora", "te_donor": "0.8b", "te_quant": "q4_k_m", "te_donor_0p8b_q4_k_m": "/m/d.gguf", "te_key_0p8b_lora": "/m/k.safetensors",
                          "te_sink": "/m/s.safetensors"});
        let p = standin_of(&spec).unwrap().unwrap();
        assert!(!p.auto);
        assert_eq!(p.picks[0].label, "0.8b-q4_k_m lora");
        assert!(standin_of(&json!({"te_key": "native"})).unwrap().is_none());
        assert!(standin_of(&json!({})).unwrap().is_none());
        assert!(standin_of(&json!({"te_key": "lora"})).is_err(), "no donor file");
        // auto: only the stand-ins whose files are there (none here)
        let a = standin_of(&json!({"te_key": "auto", "te_donor_9b_q8_0": "/nonexistent.gguf", "te_key_9b_lora": "/nonexistent.st"})).unwrap().unwrap();
        assert!(a.auto && a.picks.is_empty());
    }
}

#[cfg(test)]
mod refine_tests {
    #[test]
    fn guide_clip_takes_several_guides() {
        use std::path::Path;
        assert_eq!(super::parse_guides("/o/a.mp4"), vec![(Path::new("/o/a.mp4"), 22, 0)]);
        assert_eq!(super::parse_guides("/o/a.mp4:22:0,/o/b.png:1:120"), vec![(Path::new("/o/a.mp4"), 22, 0), (Path::new("/o/b.png"), 1, 120)]);
        // a picture alone is one frame at 0; at may be negative (from the end); empty pieces are dropped
        assert_eq!(super::parse_guides("/o/a.mp4:39, /o/b.PNG,,/o/c.jpg:1:-1"),
                   vec![(Path::new("/o/a.mp4"), 39, 0), (Path::new("/o/b.PNG"), 1, 0), (Path::new("/o/c.jpg"), 1, -1)]);
    }

    #[test]
    fn a_long_draft_is_cut_into_windows_that_end_with_it() {
        assert_eq!(super::refine_windows(22, 22, 15), vec![(0, 0)]);
        assert_eq!(super::refine_windows(37, 22, 15), vec![(0, 0), (15, 5)]);
        assert_eq!(super::refine_windows(87, 22, 15), vec![(0, 0), (15, 5), (30, 5), (45, 5), (60, 5), (65, 15)]);
    }

    #[test]
    fn a_window_is_cut_from_every_channel() {
        // 2 channels, 3 frames of 2 values
        let v: Vec<f32> = (0..12).map(|x| x as f32).collect();
        assert_eq!(super::crop_frames(&v, 2, 3, 2, 1, 2), vec![2.0, 3.0, 4.0, 5.0, 8.0, 9.0, 10.0, 11.0]);
    }

    #[test]
    fn a_refine_starts_on_the_upscaled_draft_under_its_noise() {
        let (noise, clean, s0) = ([0.5f32, -1.0], [2.0f32, 4.0], 0.909375f32);
        let n = super::refine_noise(&noise, &clean, s0);
        for i in 0..2 {
            let want = (1.0 - s0) * clean[i] + s0 * noise[i];
            assert!((n[i] * s0 - want).abs() < 1e-6, "{i}: {} vs {want}", n[i] * s0);
        }
    }
}
