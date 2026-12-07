//! Gepard (nineninesix.ai, 2026; arXiv 2609.04222) on Intel Arc (SYCL): real-time speech in English (US, UK), Spanish
//! (Mexico), Portuguese (Brazil) and Dutch at 22,050 Hz, in one of 42 preset voices or a voice cloned from a recording.
//!
//! ```text
//!   recording (any rate) -> 22,050 Hz, at most 15 s -> codec.rs: NanoCodec encoder + FSQ -> codes [T, 32]
//!   preset voice -> voices.rs: its codes [T, 32]
//!   codes -> compressor.rs: 8 speaker tokens (a Q-Former)
//!   text -> text.rs: [SOT text EOT] (repeated when short) SOS
//!   -> lm.rs: a Qwen3.5 backbone (14 full-attention layers of 1,024) over [speaker tokens, text]; a frame a step: the 32
//!      codebook heads' logits sampled each on its own (temperature 0.3), the frame fed back through the frame embedding;
//!      the stop head ends it
//!   -> codec.rs: NanoCodec decoder (causal HiFi-GAN), 1,024 samples a frame (21.53 frames a second)
//! ```
//!
//! The files: nineninesix/gepard-1.1's model.safetensors (bf16: half on the GPU) and tokenizer.json, NVIDIA's
//! nemo-nano-codec-22khz-1.89kbps-21.5fps.nemo, gepard-inference's ref_audio/platform_voices/ref_codes.pt (the presets).
//! `check` compares the stages with the reference's dumps (reference/gepard/ref.py: gepard_inference and NeMo's codec
//! modules, float32 on the CPU).

pub mod check;
pub mod codec;
pub mod compressor;
mod ffi;
pub mod lm;
pub mod ops;
pub mod text;
pub mod voices;

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, LoadOptions, ModelFiles, Result, Speech, Step};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_tok::Tokenizer;

use crate::codec::{Codec, HOP, RATE};
use crate::compressor::Compressor;
use crate::lm::{level, Lm, Session, CHANNELS, HIDDEN, LOGITS};
use crate::ops::{Kern, Ops, Weights};

pub const ARCH: &str = "gepard";
pub const ROLES: &[&str] = &["model", "tokenizer", "codec", "voices"];
/// frames a second (22,050 / 1,024)
pub const FPS: f32 = RATE as f32 / HOP as f32;
/// the most frames an utterance (the reference's max_frames)
const MAX_FRAMES: usize = 2000;
/// a cloned recording's longest part used (the reference's max_ref_seconds)
const REF_SECONDS: f32 = 15.0;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "temperature", env: "NS_GP_TEMPERATURE", value: "0.3", help: "the codebook heads' sampling temperature (0: the likeliest code each)", at: At::Request },
    EngineOption { name: "top-k", env: "NS_GP_TOP_K", value: "0", help: "sample each head from its k likeliest codes (0: all)", at: At::Request },
    EngineOption { name: "stop", env: "NS_GP_STOP", value: "0.5", help: "the stop head's threshold: an utterance ends when its sigmoid passes it", at: At::Request },
    EngineOption { name: "repetition-penalty", env: "NS_GP_REP_PENALTY", value: "1.0", help: "divide (multiply, when negative) the logits of codes a head drew in the last 32 frames (1: off)", at: At::Request },
    EngineOption { name: "cfg-frames", env: "NS_GP_CFG_FRAMES", value: "0", help: "with guidance (cfg > 1), guide only the first N frames (0: all of them)", at: At::Request },
    EngineOption { name: "split", env: "NS_GP_SPLIT", value: "0|1", help: "a long text said a group of sentences (about 30 words) at a time (the default 1; 0: one utterance)", at: At::Request },
    EngineOption { name: "gap-ms", env: "NS_GP_GAP_MS", value: "120", help: "the silence between the groups of sentences", at: At::Request },
    EngineOption { name: "stream-first", env: "NS_GP_STREAM_FIRST", value: "8", help: "streamed: the first sound after this many frames (46 ms each)", at: At::Request },
    EngineOption { name: "stream-every", env: "NS_GP_STREAM_EVERY", value: "32", help: "streamed: then a piece of sound every this many frames", at: At::Request },
    EngineOption { name: "warm", env: "NS_GP_WARM", value: "0|1", help: "1 (default): the first request's costs paid at load (the decoder's and the prompt's oneDNN primitives, the silo's sessions, the presets' speaker tokens)", at: At::Load },
];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "Gepard (real-time speech in English, Spanish, Portuguese and Dutch: 42 preset voices or a cloned one)", roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(Gepard::load(files, gpu, o, log)?))
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// Mono samples at `rate` to `to` (a windowed-sinc resampler: Hann, 32 zero crossings, cut at the lower Nyquist; each
/// output phase's weights made once - FireRedTTS3's)
pub fn resample(x: &[f32], rate: u32, to: u32) -> Vec<f32> {
    if rate == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = to as f64 / rate as f64;
    let cut = ratio.min(1.0);
    let zc = 32.0;
    let half = (zc / cut).ceil() as isize;
    let n = (x.len() as f64 * ratio).round() as usize;
    let g = {
        let (mut a, mut b) = (rate as u64, to as u64);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (period, step) = ((to as u64 / g) as usize, (rate as u64 / g) as isize);
    let tables: Vec<(isize, Vec<f64>)> = (0..period.min(n.max(1))).map(|p| {
        let center = p as f64 * rate as f64 / to as f64;
        let c0 = (p as u64 * rate as u64 / to as u64) as isize;
        let w = (c0 - half..=c0 + half).map(|j| {
            let d = (j as f64 - center) * cut;
            if d.abs() >= zc {
                return 0.0;
            }
            let sinc = if d == 0.0 { 1.0 } else { (std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d) };
            sinc * (0.5 + 0.5 * (std::f64::consts::PI * d / zc).cos()) * cut
        }).collect();
        (c0 - half, w)
    }).collect();
    (0..n).map(|i| {
        let (q, p) = (i / period, i % period);
        let (first, w) = &tables[p];
        let base = q as isize * step + first;
        let mut s = 0.0;
        for (t, wt) in w.iter().enumerate() {
            let j = base + t as isize;
            if j >= 0 && (j as usize) < x.len() {
                s += x[j as usize] as f64 * wt;
            }
        }
        s as f32
    }).collect()
}

/// splitmix64: the sampler's uniform draws from a seed
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x6765_7061_7264_0000)
    }

    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// How the frames are drawn
#[derive(Clone, Debug)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub stop: f32,
    pub repetition_penalty: f32,
    pub cfg: f32,
    pub cfg_frames: usize,
    pub max_frames: usize,
}

impl Default for Sampling {
    fn default() -> Sampling {
        Sampling { temperature: 0.3, top_k: 0, stop: 0.5, repetition_penalty: 1.0, cfg: 1.0, cfg_frames: 0, max_frames: MAX_FRAMES }
    }
}

/// One head's code from its logits (guided, penalized already): the likeliest at temperature 0, else a draw from the
/// softmax of logits / temperature over the top k
pub fn draw(logits: &[f32], s: &Sampling, rng: &mut Rng) -> usize {
    let argmax = || logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, v)| if *v > b.1 { (i, *v) } else { b }).0;
    if s.temperature <= 0.0 {
        return argmax();
    }
    let mut l: Vec<f32> = logits.iter().map(|v| v / s.temperature).collect();
    if s.top_k > 0 && s.top_k < l.len() {
        let mut sorted = l.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let th = sorted[s.top_k - 1];
        for v in l.iter_mut() {
            if *v < th {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    let mx = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let p: Vec<f64> = l.iter().map(|v| ((v - mx) as f64).exp()).collect();
    let total: f64 = p.iter().sum();
    let mut u = rng.uniform() * total;
    for (i, pi) in p.iter().enumerate() {
        u -= pi;
        if u < 0.0 {
            return i;
        }
    }
    argmax()
}

/// A frame from the heads' logits [225] (and the unguided branch's, with guidance), the recent frames for the penalty
pub fn frame(logits: &[f32], unguided: Option<&[f32]>, recent: &[[u8; CHANNELS]], s: &Sampling, rng: &mut Rng) -> [u8; CHANNELS] {
    let mut out = [0u8; CHANNELS];
    let mut o = 0;
    for (c, code) in out.iter_mut().enumerate() {
        let v = level(c);
        let mut l: Vec<f32> = logits[o..o + v].to_vec();
        if let Some(u) = unguided {
            for (x, y) in l.iter_mut().zip(&u[o..o + v]) {
                *x = y + s.cfg * (*x - y);
            }
        }
        if s.repetition_penalty != 1.0 {
            let mut seen = [false; 8];
            for f in recent.iter().rev().take(32) {
                seen[f[c] as usize] = true;
            }
            for (i, x) in l.iter_mut().enumerate() {
                if seen[i] {
                    *x = if *x > 0.0 { *x / s.repetition_penalty } else { *x * s.repetition_penalty };
                }
            }
        }
        *code = draw(&l, s, rng) as u8;
        o += v;
    }
    out
}

/// What `frames` can hand back for a check: each row drawn from, its logits
#[derive(Default)]
pub struct Trace {
    pub rows: Vec<Vec<f32>>,
    pub logits: Vec<Vec<f32>>,
}

/// The silo's path for one branch: a session kept between requests (its buffers fixed, so the step recorded once stays
/// valid), its position on the device, the recorded step (null: NS_GP_GRAPH=0, the silo's kernels run eager)
pub struct Fast {
    sess: Session,
    pos: DevBuf,
    exec: *mut c_void,
    kern: Kern,
}

// SAFETY: the graph handle is only used under the engine's lock, on its GPU's queue.
unsafe impl Send for Fast {}

impl Drop for Fast {
    fn drop(&mut self) {
        self.kern.free(self.exec);
    }
}

impl Fast {
    fn new(e: &Gepard, kern: &Kern, rows: usize, t: usize, graph: bool) -> Result<Fast> {
        let (ops, nsd, lm) = (&e.ops, &e.nsd, &e.lm);
        let sess = lm.session(ops, rows, t)?;
        let pos = DevBuf::new(&ops.gpu, 4)?;
        pos.write(0, &0i32.to_le_bytes())?;
        // one step eager first, so oneDNN's primitives exist before the recording (it writes position 0 of the caches, which
        // every prompt overwrites)
        lm.embed_first(&sess, &[0; CHANNELS])?;
        lm.step_fast(nsd, kern, &sess, &pos)?;
        ops.gpu.sync()?;
        let exec = if graph { kern.record(&mut || lm.step_fast(nsd, kern, &sess, &pos))? } else { std::ptr::null_mut() };
        Ok(Fast { sess, pos, exec, kern: kern.clone() })
    }
}

/// A branch's session: the silo's persistent one, or one of the request's size on the shared kernels
enum Side<'a> {
    Fast(&'a mut Fast),
    Plain(Box<Session>),
}

/// A branch (the guided one, or guidance's text-free one) and the row of s.out its last logits came from
struct Branch<'a> {
    side: Side<'a>,
    last: usize,
}

impl Branch<'_> {
    /// The prompt's rows prefilled; the heads' logits of its last row
    fn start(&mut self, e: &Gepard, rows: &[f32]) -> Result<Vec<f32>> {
        let n = rows.len() / HIDDEN;
        self.last = n - 1;
        // zero rows after the prompt to a whole bucket: a few shapes of products for every prompt (oneDNN's primitives
        // made at load). The prompt's rows never see them (causal); the steps write their cache positions before reading
        let mut padded = rows.to_vec();
        padded.resize(bucket(n) * HIDDEN, 0.0);
        let s = match &mut self.side {
            Side::Fast(f) => {
                f.pos.write(0, &(n as i32).to_le_bytes())?;
                &mut f.sess
            }
            Side::Plain(s) => &mut **s,
        };
        e.lm.prefill(&e.ops, &e.nsd, s, &padded)?;
        s.len = n;
        e.lm.logits(&e.ops, s, n - 1)
    }

    /// A frame fed back; the heads' logits of the new row
    fn step(&mut self, e: &Gepard, frame: &[usize]) -> Result<Vec<f32>> {
        self.last = 0;
        match &mut self.side {
            Side::Fast(f) => {
                e.lm.embed_first(&f.sess, frame)?;
                if f.exec.is_null() {
                    e.lm.step_fast(&e.nsd, &f.kern, &f.sess, &f.pos)?;
                } else {
                    f.kern.launch(f.exec)?;
                }
                f.sess.len += 1;
                e.lm.read_logits(&e.ops, &f.sess)
            }
            Side::Plain(s) => {
                e.lm.step(&e.ops, &e.nsd, s, frame)?;
                e.lm.logits(&e.ops, s, 0)
            }
        }
    }

    /// The row the last logits came from
    fn last_row(&self) -> Result<Vec<f32>> {
        match &self.side {
            Side::Fast(f) => f.sess.out_row(self.last),
            Side::Plain(s) => s.out_row(self.last),
        }
    }
}

pub struct Gepard {
    pub ops: Ops,
    pub nsd: Nsd,
    pub tok: Tokenizer,
    pub lm: Lm,
    pub compressor: Compressor,
    pub codec: Codec,
    pub weights: Weights,
    pub voices: BTreeMap<String, Vec<u8>>,
    loaded: Instant,
    load_s: f64,
    /// the speaker tokens of the voices used last (a preset by name, a recording by a hash of its samples)
    prefixes: Mutex<Vec<(String, Arc<Vec<f32>>)>>,
    /// the silo's kernels (None: no silo, NS_SILO=0 or NS_GP_FAST=0: the shared kernels, a launch at a time), whether the
    /// step is recorded (NS_GP_GRAPH=0: not), the branches' persistent sessions (the guided one, guidance's text-free one)
    kern: Option<Kern>,
    graph: bool,
    fast: Mutex<[Option<Fast>; 2]>,
    /// every preset's speaker tokens, made at load (warm)
    presets: Mutex<BTreeMap<String, Arc<Vec<f32>>>>,
}

/// The silo's sessions are made for at least this many prompt rows and positions (so one recording serves most requests)
const FAST_ROWS: usize = 256;
const FAST_POSITIONS: usize = MAX_FRAMES + 512;
/// A prompt's rows are prefilled in multiples of this (zeros after it); the buckets up to `WARM_ROWS` warmed at load
const BUCKET: usize = 32;
const WARM_ROWS: usize = 128;

fn bucket(rows: usize) -> usize {
    rows.max(1).next_multiple_of(BUCKET)
}

impl Gepard {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Gepard> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("audio");
        let (mp, tp, cp) = (role(files, "model")?, role(files, "tokenizer")?, role(files, "codec")?);
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        // the bf16 file as half less the token embeddings (read from the disk a row at a time), the float32 codec, 1.5 GiB of work
        let need = size(&mp).saturating_sub(248_320 * 1024 * 2) + size(&cp) + (3u64 << 29);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error(format!("{ARCH} needs about {:.1} GiB on {}; {:.1} GiB are free", need as f64 / (1u64 << 30) as f64, gpu.name, free as f64 / (1u64 << 30) as f64)));
        }
        let ops = Ops::new(gpu)?;
        let nsd = Nsd::new(gpu)?;
        let tok = Tokenizer::from_hf_json(&tp).map_err(Error)?;
        if tok.id("<|im_start|>").is_none() {
            return Err(Error(format!("{}: not Gepard's tokenizer (Qwen3.5's)", tp.display())));
        }
        let weights = Weights::open(&mp)?;
        let lm = Lm::load(&ops, &weights)?;
        let compressor = Compressor::load(&ops, &weights)?;
        let codec = Codec::load(&ops, &cp)?;
        let voices = match files.get("voices") {
            Some(p) => voices::load(p)?,
            None => BTreeMap::new(),
        };
        gpu.sync()?;
        let load_s = t0.elapsed().as_secs_f64();
        let used = gpu.memory().ok().and_then(|(t, f)| f.map(|f| t.saturating_sub(f))).unwrap_or(0);
        log(format!("{ARCH} on {} in {load_s:.1} s: backbone {:.0} MiB, compressor {:.0} MiB, codec {:.0} MiB, {} preset voices ({:.1} GiB in use on the card)", gpu.name,
                    lm.bytes() as f64 / (1u64 << 20) as f64, compressor.bytes() as f64 / (1u64 << 20) as f64, codec.bytes() as f64 / (1u64 << 20) as f64, voices.len(),
                    used as f64 / (1u64 << 30) as f64));
        let kern = if std::env::var("NS_GP_FAST").is_ok_and(|v| v == "0") { None } else { Kern::new(gpu)? };
        let graph = !std::env::var("NS_GP_GRAPH").is_ok_and(|v| v == "0");
        if kern.is_some() {
            log(format!("{ARCH}: the silo's fused step{}", if graph { ", recorded as a graph" } else { " (eager: NS_GP_GRAPH=0)" }));
        }
        let e = Gepard { ops, nsd, tok, lm, compressor, codec, weights, voices, loaded: Instant::now(), load_s, prefixes: Mutex::new(Vec::new()), kern, graph,
                         fast: Mutex::new([None, None]), presets: Mutex::new(BTreeMap::new()) };
        if o.setting("NS_GP_WARM").is_some_and(|v| v == "0") {
            return Ok(e);
        }
        let t1 = Instant::now();
        e.warm()?;
        log(format!("{ARCH}: the first request's costs paid at load in {:.2} s (the decoder's windows of {:?} frames, prompts of up to {WARM_ROWS} rows, the silo's session, {} presets' speaker tokens)",
                    t1.elapsed().as_secs_f64(), e.codec.windows(), e.presets.lock().map(|p| p.len()).unwrap_or(0)));
        Ok(Gepard { load_s: t0.elapsed().as_secs_f64(), ..e })
    }

    /// What a first request would pay, paid now: the decoder's window (oneDNN's primitives for its one shape), the prompt
    /// buckets' products, the silo's guided session (its step recorded), every preset's speaker tokens
    fn warm(&self) -> Result<()> {
        self.codec.warm(&self.ops)?;
        {
            let mut guard = self.fast.lock().unwrap_or_else(|e| e.into_inner());
            let mut b = self.branch(&mut guard[0], WARM_ROWS, 64)?;
            for rows in (BUCKET..=WARM_ROWS).step_by(BUCKET) {
                b.start(self, &vec![0f32; rows * HIDDEN])?;
            }
        }
        let mut p = BTreeMap::new();
        for (k, codes) in &self.voices {
            p.insert(k.clone(), Arc::new(self.compressor.prefix(&self.ops, &self.nsd, codes)?));
        }
        *self.presets.lock().unwrap_or_else(|e| e.into_inner()) = p;
        self.ops.gpu.sync()?;
        Ok(())
    }

    /// A branch for a prompt of `rows` rows and `max` frames: the silo's persistent session (made, or made again larger,
    /// when it does not fit), else a session of this size on the shared kernels
    fn branch<'a>(&self, slot: &'a mut Option<Fast>, rows: usize, max: usize) -> Result<Branch<'a>> {
        let t = rows + max + 1;
        let Some(kern) = &self.kern else { return Ok(Branch { side: Side::Plain(Box::new(self.lm.session(&self.ops, rows, t)?)), last: 0 }) };
        if slot.as_ref().is_none_or(|f| !f.sess.fits(rows, t)) {
            *slot = None;
            *slot = Some(Fast::new(self, kern, rows.max(FAST_ROWS), t.max(FAST_POSITIONS), self.graph)?);
        }
        Ok(Branch { side: Side::Fast(slot.as_mut().expect("just made")), last: 0 })
    }

    /// The prompt's text ids of a text
    pub fn ids(&self, text: &str) -> Vec<u32> {
        text::layout(&self.tok.encode(text))
    }

    /// A recording (`rate` Hz) as the codec's input: 22,050 Hz, its first 15 s, zeros to whole frames
    pub fn recording(samples: &[f32], rate: u32) -> Vec<f32> {
        let mut w = resample(samples, rate, RATE);
        w.truncate((REF_SECONDS * RATE as f32) as usize);
        let n = w.len().div_ceil(HOP) * HOP;
        w.resize(n, 0.0);
        w
    }

    /// A recording's codes [T, 32] (22,050 Hz samples, whole frames)
    pub fn codes(&self, wav: &[f32]) -> Result<Vec<u8>> {
        Ok(codec::quantize(&self.codec.encode(&self.ops, wav)?))
    }

    /// The speaker tokens [8, 1,024] of a voice's codes, kept for the last 8 voices under `key`
    pub fn prefix(&self, key: &str, codes: &dyn Fn() -> Result<Vec<u8>>) -> Result<Arc<Vec<f32>>> {
        if let Some((_, p)) = self.prefixes.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| k == key) {
            return Ok(p.clone());
        }
        let p = Arc::new(self.compressor.prefix(&self.ops, &self.nsd, &codes()?)?);
        let mut g = self.prefixes.lock().unwrap_or_else(|e| e.into_inner());
        g.insert(0, (key.to_string(), p.clone()));
        g.truncate(8);
        Ok(p)
    }

    /// The prompt's rows [n, 1,024]: the speaker tokens, then the text ids' embeddings (read from the file)
    fn rows(&self, prefix: Option<&[f32]>, ids: &[u32]) -> Result<Vec<f32>> {
        let mut rows = prefix.map(|p| p.to_vec()).unwrap_or_default();
        for t in ids {
            rows.extend(self.weights.rows_f32("model.embed_tokens.weight", *t as usize, *t as usize + 1)?);
        }
        Ok(rows)
    }

    /// The frames of one utterance: the prompt [speaker tokens, ids] prefilled, then a frame a step until the stop head
    /// ends it (or `s.max_frames`). `on_frame`: the frames so far, after each one (a stream's decoder takes them from
    /// there); `teacher`: a check's frames fed back in place of the drawn ones (the utterance then ends with them);
    /// `trace`: each row drawn from and its logits
    #[allow(clippy::too_many_arguments)]
    pub fn frames(&self, prefix: Option<&[f32]>, ids: &[u32], s: &Sampling, rng: &mut Rng, t0: Instant, progress: &mut dyn FnMut(Step) -> Result<()>,
                  on_frame: &mut dyn FnMut(&[[u8; CHANNELS]]) -> Result<()>, teacher: Option<&[[u8; CHANNELS]]>, mut trace: Option<&mut Trace>)
                  -> Result<Vec<[u8; CHANNELS]>> {
        let max = teacher.map_or(s.max_frames, |t| t.len());
        let rows = self.rows(prefix, ids)?;
        let guided = s.cfg != 1.0;
        let urows = if guided { Some(self.rows(prefix, &[text::SOT, text::EOT, text::SOS])?) } else { None };
        // the silo's persistent sessions (their recorded steps), or sessions of this request's size on the shared kernels
        let mut guard = self.fast.lock().unwrap_or_else(|e| e.into_inner());
        let (fc, fu) = guard.split_at_mut(1);
        let mut sess = self.branch(&mut fc[0], bucket(rows.len() / HIDDEN), max)?;
        let mut unc = match &urows {
            Some(r) => Some(self.branch(&mut fu[0], bucket(r.len() / HIDDEN), max)?),
            None => None,
        };
        let mut logits = sess.start(self, &rows)?;
        let mut ulogits = match (&mut unc, &urows) {
            (Some(u), Some(r)) => Some(u.start(self, r)?),
            _ => None,
        };
        if let Some(t) = trace.as_deref_mut() {
            t.rows.push(sess.last_row()?);
        }
        progress(Step { phase: "prompt", at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
        let mut out: Vec<[u8; CHANNELS]> = Vec::new();
        for step in 0.. {
            if let Some(t) = trace.as_deref_mut() {
                t.logits.push(logits.clone());
            }
            if step > 0 && 1.0 / (1.0 + (-logits[LOGITS - 1]).exp()) > s.stop {
                break;
            }
            if step >= max {
                break;
            }
            let guide = guided && (s.cfg_frames == 0 || step < s.cfg_frames);
            let f = match teacher {
                Some(t) => t[step],
                None => frame(&logits, if guide { ulogits.as_deref() } else { None }, &out, s, rng),
            };
            out.push(f);
            on_frame(&out)?;
            let codes: Vec<usize> = f.iter().map(|c| *c as usize).collect();
            logits = sess.step(self, &codes)?;
            if let Some(t) = trace.as_deref_mut() {
                t.rows.push(sess.last_row()?);
            }
            if guided && (s.cfg_frames == 0 || step + 1 < s.cfg_frames) {
                if let Some(u) = unc.as_mut() {
                    ulogits = Some(u.step(self, &codes)?);
                }
            }
            progress(Step { phase: "tokens", at: (step + 1) as u32, of: max as u32, seconds: t0.elapsed().as_secs_f64() })?;
        }
        Ok(out)
    }

    /// The request's voice as speaker tokens: a recording (cloned), a preset by name, or the default preset
    fn voice(&self, req: &AudioRequest) -> Result<Arc<Vec<f32>>> {
        if let Some(r) = &req.reference {
            if r.samples.is_empty() {
                return Err(Error("the recording is empty".into()));
            }
            let mut h = 0xcbf2_9ce4_8422_2325u64 ^ r.rate as u64;
            for v in &r.samples {
                h = (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
            }
            let wav = Gepard::recording(&r.samples, r.rate);
            return self.prefix(&format!("rec:{h:016x}"), &|| self.codes(&wav));
        }
        let name = req.voice.as_deref().map(str::trim).filter(|v| !v.is_empty()).unwrap_or(voices::DEFAULT);
        let Some((key, codes)) = voices::find(&self.voices, name) else {
            return Err(Error(format!("voice {name}: Gepard's presets are {} (or send a recording to clone)", self.voices.keys().cloned().collect::<Vec<_>>().join(", "))));
        };
        if let Some(p) = self.presets.lock().unwrap_or_else(|e| e.into_inner()).get(key) {
            return Ok(p.clone());
        }
        let codes = codes.to_vec();
        self.prefix(&format!("voice:{key}"), &|| Ok(codes.clone()))
    }

    /// The request's sampling
    fn sampling(&self, req: &AudioRequest) -> Result<Sampling> {
        let num = |k: &str, d: f32| -> Result<f32> { req.extra.get(k).map(|v| v.parse::<f32>().map_err(|_| Error(format!("{k}: {v}?")))).transpose().map(|v| v.unwrap_or(d)) };
        Ok(Sampling {
            temperature: num("temperature", 0.3)?.max(0.0),
            top_k: num("top-k", 0.0)?.max(0.0) as usize,
            stop: num("stop", 0.5)?,
            repetition_penalty: num("repetition-penalty", 1.0)?,
            cfg: req.cfg.unwrap_or(1.0),
            cfg_frames: num("cfg-frames", 0.0)?.max(0.0) as usize,
            max_frames: MAX_FRAMES,
        })
    }

    /// The text's utterances
    fn utterances(&self, req: &AudioRequest) -> Result<Vec<String>> {
        let text = req.prompt.trim();
        if text.is_empty() {
            return Err(Error("the text is empty".into()));
        }
        if req.extra.get("split").is_some_and(|v| v == "0") {
            return Ok(vec![text.split_whitespace().collect::<Vec<_>>().join(" ")]);
        }
        Ok(text::split(text, 30))
    }

    fn speak(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>, chunk: &mut dyn FnMut(&[f32]) -> Result<()>, stream: bool) -> Result<Audio> {
        let t0 = Instant::now();
        let d = self.defaults();
        if let Some(l) = req.language.as_deref().map(str::trim).filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("auto")) {
            if language(l).is_none() {
                return Err(Error(format!("language {l}: Gepard speaks {}", LANGUAGES.join(", "))));
            }
        }
        let utterances = self.utterances(req)?;
        progress(Step { phase: "prompt", at: 0, of: 1, seconds: 0.0 })?;
        let prefix = self.voice(req)?;
        let mut s = self.sampling(req)?;
        let gap_ms: f32 = req.extra.get("gap-ms").map(|v| v.parse().map_err(|_| Error(format!("gap-ms: {v}?")))).transpose()?.unwrap_or(120.0);
        let seconds = req.seconds.unwrap_or(d.seconds).min(d.max_seconds);
        let mut budget = ((seconds * FPS).ceil() as usize).max(4);
        let mut rng = Rng::new(req.seed);
        // a stream's sound as it is made: the first `first` frames decoded alone, then every `every` (the decoder is causal:
        // each window of frames with its context before it gives the same sound as the whole)
        let num = |k: &str, d: usize| -> Result<usize> { req.extra.get(k).map(|v| v.trim().parse::<usize>().map_err(|_| Error(format!("{k}: {v}?")))).transpose().map(|v| v.unwrap_or(d)) };
        let most = self.codec.window() - self.codec.context_frames();
        let (first, every) = (num("stream-first", 8)?.clamp(1, most), num("stream-every", 32)?.clamp(1, most));
        let mut wav: Vec<f32> = Vec::new();
        for (i, u) in utterances.iter().enumerate() {
            if budget == 0 {
                break;
            }
            s.max_frames = budget.min(MAX_FRAMES);
            if i > 0 {
                let gap = vec![0f32; (gap_ms / 1000.0 * RATE as f32) as usize];
                chunk(&gap)?;
                wav.extend(gap);
            }
            let mut done = 0;
            let mut sent: Vec<f32> = Vec::new();
            let frames = {
                let (codec, ops) = (&self.codec, &self.ops);
                let mut on_frame = |f: &[[u8; CHANNELS]]| -> Result<()> {
                    if stream && f.len() - done >= if done == 0 { first } else { every } {
                        let seg = codec.decode_window(ops, f, done, f.len())?;
                        chunk(&seg)?;
                        sent.extend(seg);
                        done = f.len();
                    }
                    Ok(())
                };
                self.frames(Some(&prefix), &self.ids(u), &s, &mut rng, t0, progress, &mut on_frame, None, None)?
            };
            budget = budget.saturating_sub(frames.len());
            progress(Step { phase: "decode", at: i as u32, of: utterances.len() as u32, seconds: t0.elapsed().as_secs_f64() })?;
            let rest = match stream {
                true if done < frames.len() => self.codec.decode_window(&self.ops, &frames, done, frames.len())?,
                true => Vec::new(),
                false => self.codec.decode(&self.ops, &frames)?,
            };
            if !rest.is_empty() {
                chunk(&rest)?;
            }
            wav.extend(sent);
            wav.extend(rest);
        }
        progress(Step { phase: "decode", at: utterances.len() as u32, of: utterances.len() as u32, seconds: t0.elapsed().as_secs_f64() })?;
        Ok(Audio { rate: RATE, channels: 1, samples: wav })
    }
}

/// The languages it speaks (the model reads the text alone: the name only checks a request)
pub const LANGUAGES: &[&str] = &["English", "Spanish", "Portuguese", "Dutch"];

fn language(l: &str) -> Option<&'static str> {
    let l = l.to_lowercase();
    let code = l.split(['-', '_']).next().unwrap_or("");
    LANGUAGES.iter().copied().zip(["en", "es", "pt", "nl"]).find(|(n, c)| n.to_lowercase() == l || *c == code).map(|(n, _)| n)
}

impl AudioEngine for Gepard {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: 60.0, max_seconds: 600.0, steps: 0, cfg: 1.0, rate: RATE }
    }
    fn speech(&self) -> Option<Speech> {
        Some(Speech { voices: self.voices.keys().cloned().collect(), languages: LANGUAGES.iter().map(|s| s.to_string()).collect(), instructions: false, design: false,
                      clone: true, clone_needs_text: false, clone_takes_text: false, direction: false, events: Vec::new(), requires: None, enrolled: false, speakers: 1 })
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        self.speak(req, progress, &mut |_| Ok(()), false)
    }
    fn streams(&self) -> bool {
        true
    }
    fn generate_streamed(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>, chunk: &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<Audio> {
        self.speak(req, progress, chunk, true)
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} on {} (half, loaded {:.0} s ago)", self.ops.gpu.name, self.loaded.elapsed().as_secs_f64())]
    }
}

/// A checkpoint's directory as downloaded (gepard-1.1's files, the codec's .nemo and ref_codes.pt beside them)
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    for (role, name) in [("model", "model.safetensors"), ("tokenizer", "tokenizer.json"), ("codec", "nemo-nano-codec-22khz-1.89kbps-21.5fps.nemo")] {
        let p = dir.join(name);
        if !p.exists() {
            return Err(Error(format!("{}: no {name}", dir.display())));
        }
        f.insert(role.into(), p);
    }
    if !dir.join("gepard_config.json").exists() {
        return Err(Error(format!("{}: no gepard_config.json (not a Gepard checkpoint)", dir.display())));
    }
    let v = dir.join("ref_codes.pt");
    if v.exists() {
        f.insert("voices".into(), v);
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_takes_each_heads_likeliest_code_at_temperature_zero() {
        let mut logits = vec![0f32; LOGITS];
        let mut o = 0;
        for c in 0..CHANNELS {
            logits[o + c % level(c)] = 5.0;
            o += level(c);
        }
        let s = Sampling { temperature: 0.0, ..Sampling::default() };
        let f = frame(&logits, None, &[], &s, &mut Rng::new(0));
        for (c, code) in f.iter().enumerate() {
            assert_eq!(*code as usize, c % level(c));
        }
        // guidance toward the guided branch: cond 5 at code 0, uncond 5 at code 1 -> cfg 3 picks code 0
        let (mut cond, mut unc) = (vec![0f32; LOGITS], vec![0f32; LOGITS]);
        cond[0] = 5.0;
        unc[1] = 5.0;
        let g = Sampling { temperature: 0.0, cfg: 3.0, ..Sampling::default() };
        assert_eq!(frame(&cond, Some(&unc), &[], &g, &mut Rng::new(0))[0], 0);
    }

    #[test]
    fn draws_follow_the_softmax() {
        // logits ln(1), ln(3): code 1 three times as often
        let s = Sampling { temperature: 1.0, ..Sampling::default() };
        let mut rng = Rng::new(7);
        let ones = (0..20000).filter(|_| draw(&[0.0, 3f32.ln()], &s, &mut rng) == 1).count();
        assert!((ones as f64 / 20000.0 - 0.75).abs() < 0.02, "{ones}");
    }

    #[test]
    fn languages_are_named_or_coded() {
        assert_eq!(language("en-US"), Some("English"));
        assert_eq!(language("pt"), Some("Portuguese"));
        assert_eq!(language("Dutch"), Some("Dutch"));
        assert_eq!(language("de"), None);
    }
}
