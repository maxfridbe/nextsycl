//! dots.tts (studio-dots-ai, Apache-2.0) on Intel Arc (SYCL): a 2B fully continuous autoregressive text-to-speech model
//! at 48 kHz - voice cloning from a recording and its transcript (continuation), or from the recording alone (its
//! speaker vector).
//!
//! ```text
//!   recording -> text.rs: trim, 48 kHz, padded to whole patches (7,680 samples)
//!             -> vae.rs: latents (25 a second, 128 wide), sampled; the last patch dropped     -> prompt patches
//!             -> CAM++ (16 kHz fbank) -> speaker [512] * 1.5 -> xvec_proj -> g [1,024]      (the flow head's condition)
//!   text.rs: "[文本]{transcript}\n{text}[文本对应语音]<|audio_gen_start|>" token ids, then a span a patch
//!   lm.rs: Qwen2.5-1.5B over [the ids' embeddings, pe.rs(prompt patches)], cached
//!   a patch (4 latents, 0.16 s): dit.rs over [hidden_proj(LLM row), latent_proj(4 latents)] per patch so far and the
//!             noisy patch, 10 Euler steps, guidance 1.2 against [hidden_proj(0), no speaker]; the patch through pe.rs
//!             into the LLM's next row; an EOS head on that row (softmax > 0.8: the next patch is the last)
//!   vae.rs: the made latents (the first, which regenerates the recording's last patch, dropped) -> 48 kHz
//! ```
//!
//! The weights are the checkpoint's own files (dots-studio/dots.tts-soar: model.safetensors bf16 -> half on the card,
//! vocoder.safetensors and speaker_encoder.safetensors float32, latent_stats.pt, tokenizer.json). `check` compares the
//! stages with the reference's dumps (reference/dotstts/ref.py: the package's own code on the CPU in float32).

pub mod check;
mod dit;
mod ffi;
mod lm;
pub mod ops;
mod pe;
pub mod text;
pub mod vae;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, LoadOptions, ModelFiles, Result, Speech, Step};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_speakerenc::{Campp, Tensor};
use nextsycl_tok::Tokenizer;

use crate::dit::{Dit, Kv, Mods, Solver, Work, BLOCK, HID};
use crate::lm::{Cache, Lm};
use crate::ops::{bytes, fp, Ops, Pos, Proj, Shards};
use crate::pe::{PatchEnc, PeState};
use crate::vae::{Vae, HOP, SAMPLE_RATE};

pub const ARCH: &str = "dotstts";
pub const ROLES: &[&str] = &["model", "vocoder", "speaker", "stats", "tokenizer"];
/// patches a second (25 latents a second, 4 a patch)
pub const PPS: f32 = 6.25;
/// latents a patch, their width
pub const PATCH: usize = 4;
pub const LATENT: usize = 128;
/// the schedule's audio spans (the reference's max_generate_length): the recording's patches and the made ones
pub const SPANS: usize = 500;
/// the speaker vector's weight (the reference's speaker_scale)
const SPEAKER_SCALE: f32 = 1.5;
/// the speaker encoder reads at most 10 s (the reference crops a random 10 s of a longer one; this engine the first)
const XVEC_SECONDS: usize = 10;

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "eos", env: "NS_DTS_EOS", value: "0.8", help: "the stop head's threshold: the patch after a row whose stop probability passes it is the last", at: At::Request },
    EngineOption { name: "speaker-scale", env: "NS_DTS_SPEAKER_SCALE", value: "1.5", help: "the speaker vector's weight in the flow head's condition", at: At::Request },
    EngineOption { name: "solver", env: "NS_DTS_SOLVER", value: "euler|scm",
                   help: "the checkpoint's sampler: euler (flow matching: SOAR, base, the one-step checkpoint) or scm (the two-step sCM checkpoint, dots.tts-mf-2steps); a MeanFlow checkpoint (dots.tts-mf) is told by its duration embedder", at: At::Load },
    EngineOption { name: "tau-mid", env: "NS_DTS_TAU_MID", value: "1.3", help: "sCM's second noise level (its checkpoint's config.json sampling.tau_mid)", at: At::Load },
    EngineOption { name: "fast", env: "NS_DTS_FAST", value: "0|1", help: "1 (default): a patch on the silo's kernels as two recorded graphs; 0: the shared kernels a launch at a time", at: At::Load },
    EngineOption { name: "graph", env: "NS_DTS_GRAPH", value: "0|1", help: "1 (default): the silo's patch recorded as graphs; 0: its kernels launched one at a time", at: At::Load },
];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "dots.tts (48 kHz voice cloning from a recording, with its transcript or without)", roles: ROLES, load, options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(DotsTts::load(files, gpu, o, log)?))
}

/// splitmix64 and Box-Muller: the noise from a seed
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x646f_7473_7474_7300)
    }

    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f32 {
        let (u, v) = (self.uniform().max(1e-300), self.uniform());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
}

/// The recording as the model takes it
pub struct Prompt {
    /// trimmed, 48 kHz, padded behind to whole patches
    pub wav: Vec<f32>,
    /// its latent distribution [t, 256] (128 means, 128 log stds)
    pub dist: Vec<f32>,
    /// the speaker condition g [1,024] (xvec_proj(speaker x 1.5))
    pub g: Vec<f32>,
    /// the speaker embedding [512]
    pub xvec: Vec<f32>,
}

/// What a generation keeps for a check
#[derive(Default)]
pub struct Trace {
    /// the LLM's last row after each patch
    pub rows: Vec<Vec<f32>>,
    /// the stop probability checked before each patch (none before the first with a prompt)
    pub eos: Vec<f32>,
    /// the flow sequence after the prefill (guided, unguided) [n, 1,024]
    pub fm0: Option<(Vec<f32>, Vec<f32>)>,
    /// the LLM's prefill rows [l, 1,536] and the patch encoder's prompt rows [p, 1,536]
    pub prefill: Option<Vec<f32>>,
    pub pe: Option<Vec<f32>>,
}

/// The kept modulations: their steps, speaker condition, and table
type ModsKey = (usize, Vec<f32>, Arc<Mods>);

pub struct DotsTts {
    pub ops: Ops,
    pub tok: Tokenizer,
    pub lm: Lm,
    pe: PatchEnc,
    dit: Dit,
    pub vae: Vae,
    pub speaker: Campp,
    hidden_proj: Proj,
    latent_proj: Proj,
    coord_proj: Proj,
    eos1: Proj,
    eos2: Proj,
    /// xvec_proj on the host: Linear(512, 1,024) and a LayerNorm (weight, bias)
    xv_w: Vec<f32>,
    xv_b: Vec<f32>,
    xv_lw: Vec<f32>,
    xv_lb: Vec<f32>,
    /// the latents' global mean and standard deviation [128]
    mean: Vec<f32>,
    std: Vec<f32>,
    weights: Shards,
    gen_start: u32,
    loaded: Instant,
    load_s: f64,
    mods: Mutex<Option<ModsKey>>,
    /// the checkpoint's sampler
    pub solver: Solver,
    /// the silo's patch recorded as graphs (NS_DTS_GRAPH)
    graph: bool,
    prompts: Mutex<Vec<(u64, Arc<Prompt>)>>,
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

/// latent_stats.pt: a torch.save (pickle protocol 2) of {"mean": ndarray [128], "var": ndarray [128]}. Protocol 2 has no
/// bytes type: each array's 512 bytes are pickled as `_codecs.encode(<the bytes as latin-1 text>, "latin1")`, a
/// BINUNICODE string (UTF-8) of 512 characters below 256 - the two such strings, in that order (the ZIP stores the
/// pickle uncompressed)
pub fn read_stats(path: &Path) -> Result<(Vec<f32>, Vec<f32>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let want = LATENT * 4;
    let mut found: Vec<Vec<f32>> = Vec::new();
    let mut i = 0;
    while i + 5 <= b.len() {
        let len = u32::from_le_bytes([b[i + 1], b[i + 2], b[i + 3], b[i + 4]]) as usize;
        if b[i] == b'X' && (want..=2 * want).contains(&len) && i + 5 + len <= b.len() {
            if let Ok(t) = std::str::from_utf8(&b[i + 5..i + 5 + len]) {
                let raw: Vec<u32> = t.chars().map(|c| c as u32).collect();
                if raw.len() == want && raw.iter().all(|c| *c < 256) {
                    let by: Vec<u8> = raw.iter().map(|c| *c as u8).collect();
                    found.push(by.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
                    i += 5 + len;
                    continue;
                }
            }
        }
        i += 1;
    }
    let mean_at = b.windows(4).position(|w| w == b"mean");
    let var_at = b.windows(3).position(|w| w == b"var");
    if found.len() != 2 || mean_at.is_none() || var_at.is_none() || mean_at > var_at || found[1].iter().any(|v| v.is_nan() || *v <= 0.0) {
        return Err(Error(format!("{}: not dots.tts's latent statistics (a mean and a variance of {LATENT}; {} arrays found)", path.display(), found.len())));
    }
    Ok((found[0].clone(), found[1].clone()))
}

/// The speaker encoder's safetensors (3D-Speaker CAM++ under `model.`) as the state dict the shared plan reads
fn campp_tensors(path: &Path) -> Result<HashMap<String, Tensor>> {
    let f = Shards::open(&[path])?;
    let mut t = HashMap::new();
    for name in f.names() {
        let Some(key) = name.strip_prefix("model.") else { continue };
        if key.ends_with("num_batches_tracked") {
            continue;
        }
        t.insert(key.to_string(), Tensor { shape: f.shape(&name)?, data: f.f32(&name)? });
    }
    Ok(t)
}

impl DotsTts {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<DotsTts> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("audio");
        let (mp, vp, sp, stp, tp) = (role(files, "model")?, role(files, "vocoder")?, role(files, "speaker")?, role(files, "stats")?, role(files, "tokenizer")?);
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        // bf16 as half less the token embeddings (read a row at a time from the disk), the float32 vocoder, 3 GiB of work
        let need = size(&mp).saturating_sub(151_672 * 1536 * 2) + size(&vp) + (3u64 << 30);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error(format!("{ARCH} needs about {:.1} GiB on {}; {:.1} GiB are free", need as f64 / (1u64 << 30) as f64, gpu.name, free as f64 / (1u64 << 30) as f64)));
        }
        let ops = Ops::new(gpu, !o.setting("NS_DTS_FAST").is_some_and(|v| v == "0"))?;
        if ops.kern.is_some() {
            log(format!("{ARCH}: the silo's patch ({})", if o.setting("NS_DTS_GRAPH").is_some_and(|v| v == "0") { "unrecorded" } else { "two recorded graphs" }));
        }
        let tok = Tokenizer::from_hf_json(&tp).map_err(Error)?;
        let gen_start = tok.id("<|audio_gen_start|>").ok_or_else(|| Error(format!("{}: no <|audio_gen_start|> (not dots.tts's tokenizer)", tp.display())))?;
        let weights = Shards::open(&[&mp])?;
        let lm = Lm::load(&ops, &weights, "llm.model.", 1_000_000.0)?;
        log(format!("{ARCH}: LLM {} layers of {} ({:.1} GiB) in {:.0} s", lm.layers(), lm.hidden, lm.bytes() as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64()));
        let pe = PatchEnc::load(&ops, &weights)?;
        let dit = Dit::load(&ops, &weights)?;
        log(format!("{ARCH}: patch encoder {:.2} GiB, flow head {:.2} GiB (half)", pe.bytes() as f64 / (1u64 << 30) as f64, dit.bytes() as f64 / (1u64 << 30) as f64));
        let solver = match (dit.meanflow(), o.setting("NS_DTS_SOLVER").as_deref().map(str::trim)) {
            (true, _) => Solver::MeanFlow,
            (false, Some("scm")) => {
                let tau_mid = o.setting("NS_DTS_TAU_MID").map(|v| v.trim().parse::<f32>().map_err(|_| Error(format!("NS_DTS_TAU_MID: {v}?")))).transpose()?.unwrap_or(1.3);
                if !(tau_mid > 0.0 && tau_mid < std::f32::consts::FRAC_PI_2) {
                    return Err(Error(format!("NS_DTS_TAU_MID {tau_mid}: strictly between 0 and pi / 2")));
                }
                Solver::Scm { tau_mid }
            }
            (false, None | Some("") | Some("euler")) => Solver::Euler,
            (false, Some(s)) => return Err(Error(format!("NS_DTS_SOLVER {s}: euler or scm"))),
        };
        if solver != Solver::Euler {
            log(format!("{ARCH}: sampler {solver:?}"));
        }
        let vae = Vae::load(&ops, &Shards::open(&[&vp])?)?;
        let mut speaker = Campp::from_state_dict(&campp_tensors(&sp)?)?;
        // the reference calls CAM++ with lengths: its masked pooling floors the variance at 0.01
        speaker.std_floor = 0.1;
        if speaker.attach_gpu(gpu)? {
            log(format!("{ARCH}: the speaker encoder runs on the card ({:.0} MiB)", speaker.card_bytes() as f64 / (1u64 << 20) as f64));
        }
        let (mean, var) = read_stats(&stp)?;
        let w = &weights;
        let e = DotsTts {
            hidden_proj: Proj::load(&ops, w, "hidden_proj")?,
            latent_proj: Proj::load(&ops, w, "latent_proj")?,
            coord_proj: Proj::load(&ops, w, "coordinate_proj")?,
            eos1: Proj::load(&ops, w, "eos_proj.0")?,
            eos2: Proj::load(&ops, w, "eos_proj.2")?,
            xv_w: w.f32("xvec_proj.0.weight")?,
            xv_b: w.f32("xvec_proj.0.bias")?,
            xv_lw: w.f32("xvec_proj.1.weight")?,
            xv_lb: w.f32("xvec_proj.1.bias")?,
            std: var.iter().map(|v| v.sqrt()).collect(),
            mean,
            ops,
            tok,
            lm,
            pe,
            dit,
            vae,
            speaker,
            weights,
            gen_start,
            loaded: Instant::now(),
            load_s: 0.0,
            mods: Mutex::new(None),
            solver,
            graph: !o.setting("NS_DTS_GRAPH").is_some_and(|v| v == "0"),
            prompts: Mutex::new(Vec::new()),
        };
        gpu.sync()?;
        let load_s = t0.elapsed().as_secs_f64();
        let used = gpu.memory().ok().and_then(|(t, f)| f.map(|f| t.saturating_sub(f))).unwrap_or(0);
        log(format!("{ARCH} on {} in {load_s:.0} s ({:.1} GiB in use on the card)", gpu.name, used as f64 / (1u64 << 30) as f64));
        Ok(DotsTts { load_s, ..e })
    }

    /// The schedule's ids up to and with `<|audio_gen_start|>`
    pub fn ids(&self, transcript: Option<&str>, text: &str, code: Option<&str>) -> Vec<u32> {
        let mut ids = self.tok.encode(text::TEXT_PREFIX);
        ids.extend(self.tok.encode(&text::template_text(transcript, text, code)));
        ids.extend(self.tok.encode(text::AUDIO_PREFIX));
        ids.push(self.gen_start);
        ids
    }

    /// xvec_proj of the speaker (x the scale): Linear(512, 1,024), LayerNorm (eps 1e-5)
    pub fn gcond(&self, xvec: &[f32], scale: f32) -> Vec<f32> {
        let k = xvec.len();
        let y: Vec<f64> = (0..HID).map(|o| self.xv_b[o] as f64 + (0..k).map(|i| self.xv_w[o * k + i] as f64 * (xvec[i] * scale) as f64).sum::<f64>()).collect();
        let m = y.iter().sum::<f64>() / HID as f64;
        let v = y.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / HID as f64;
        let inv = 1.0 / (v + 1e-5).sqrt();
        (0..HID).map(|o| ((y[o] - m) * inv * self.xv_lw[o] as f64 + self.xv_lb[o] as f64) as f32).collect()
    }

    /// The speaker embedding of 48 kHz samples (the first 10 s), on the card unless the encoder is on the host
    pub fn xvec(&self, wav48: &[f32]) -> Result<Vec<f32>> {
        let n = wav48.len().min(XVEC_SECONDS * SAMPLE_RATE as usize);
        self.speaker.embed(&text::to_16k(&wav48[..n]))
    }

    /// A recording (`rate` Hz) as the model's prompt
    pub fn prompt(&self, samples: &[f32], rate: u32, scale: f32) -> Result<Prompt> {
        let wav = text::to_48k(&text::trim(samples, 30.0), rate);
        self.prompt48(wav, scale)
    }

    /// The prompt from 48 kHz samples already trimmed (padded here)
    pub fn prompt48(&self, mut wav: Vec<f32>, scale: f32) -> Result<Prompt> {
        if wav.len() < HOP * PATCH {
            return Err(Error("the recording is too short (at least 0.16 s of sound)".into()));
        }
        let multiple = HOP * PATCH;
        wav.resize(wav.len().div_ceil(multiple) * multiple, 0.0);
        let dist = self.vae.encode(&self.ops, &wav)?;
        let xvec = self.xvec(&wav)?;
        let g = self.gcond(&xvec, scale);
        Ok(Prompt { wav, dist, g, xvec })
    }

    /// `prompt`, kept for the last 4 recordings (FNV-1a of their samples' bits, rate and scale)
    pub fn prompt_cached(&self, samples: &[f32], rate: u32, scale: f32) -> Result<Arc<Prompt>> {
        let mut h = 0xcbf2_9ce4_8422_2325u64 ^ rate as u64 ^ ((scale.to_bits() as u64) << 32);
        for v in samples {
            h = (h ^ v.to_bits() as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        if let Some((_, p)) = self.prompts.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == h) {
            return Ok(p.clone());
        }
        let p = Arc::new(self.prompt(samples, rate, scale)?);
        let mut g = self.prompts.lock().unwrap_or_else(|e| e.into_inner());
        g.insert(0, (h, p.clone()));
        g.truncate(4);
        Ok(p)
    }

    /// The modulations of `steps` steps in `branches` branches for the speaker condition `g`, kept while they stay the same
    fn mods_for(&self, steps: usize, branches: usize, g: Option<&[f32]>) -> Result<Arc<Mods>> {
        let key = g.map(|v| v.to_vec()).unwrap_or_default();
        let mut m = self.mods.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((s, k, md)) = m.as_ref() {
            if *s == steps && md.branches == branches && *k == key {
                return Ok(md.clone());
            }
        }
        let md = Arc::new(self.dit.mods(&self.ops, self.solver, steps, branches, g)?);
        *m = Some((steps, key, md.clone()));
        Ok(md)
    }

    /// The flow head's branches at guidance `cfg`: the unguided one only for flow matching with guidance
    pub fn branches(&self, cfg: f32) -> usize {
        if self.solver == Solver::Euler && cfg != 0.0 { 2 } else { 1 }
    }

    fn normalize(&self, x: &[f32]) -> Vec<f32> {
        x.iter().enumerate().map(|(i, v)| (v - self.mean[i % LATENT]) / self.std[i % LATENT]).collect()
    }

    pub fn denormalize(&self, x: &[f32]) -> Vec<f32> {
        x.iter().enumerate().map(|(i, v)| v * self.std[i % LATENT] + self.mean[i % LATENT]).collect()
    }

    /// The prompt's sampled latents (mean + noise x exp(log std)) less the last patch: raw [p x 4, 128]
    pub fn sample_latents(dist: &[f32], noise: &[f32]) -> Vec<f32> {
        let t = dist.len() / (2 * LATENT);
        let keep = (t / PATCH).saturating_sub(1) * PATCH;
        (0..keep * LATENT).map(|i| {
            let (r, c) = (i / LATENT, i % LATENT);
            dist[r * 2 * LATENT + c] + noise[i] * dist[r * 2 * LATENT + LATENT + c].exp()
        }).collect()
    }

    /// The made patches [n][4 x 128] (normalized, as the flow head makes them; the first regenerates the prompt's last
    /// patch when there is a prompt). `ids`: the schedule's ids through `<|audio_gen_start|>`; `lat`: the prompt's raw
    /// sampled latents [p x 4, 128] (empty: none); `g`: the speaker condition (None: none). `noise(i)`: patch i's
    /// starting noise; `teacher`: a check's patches fed back in place of the made ones (the run ends with them)
    #[allow(clippy::too_many_arguments)]
    pub fn generate_patches(&self, ids: &[u32], lat: &[f32], g: Option<&[f32]>, steps: usize, cfg: f32, eos: f32, max: usize,
                            noise: &mut dyn FnMut(usize) -> Vec<f32>, teacher: Option<&[Vec<f32>]>, mut trace: Option<&mut Trace>, t0: Instant,
                            progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Vec<Vec<f32>>> {
        let ops = &self.ops;
        let t_in = Instant::now();
        let gpu = &ops.gpu;
        let p = lat.len() / (PATCH * LATENT);
        let max = max.min(SPANS - p).max(1);
        let l0 = ids.len() + p;
        // the LLM: the ids' embeddings, then the prompt patches' rows
        let lc: Cache = self.lm.cache(ops, l0, l0 + max + 1)?;
        let mut emb = Vec::with_capacity(ids.len() * self.lm.hidden);
        for t in ids {
            emb.extend(self.weights.rows_f32("llm.model.embed_tokens.weight", *t as usize, *t as usize + 1)?);
        }
        lc.x.write(0, &bytes(&emb))?;
        let mut pes: PeState = self.pe.state(ops, p + max + 1, (4 * p).max(4))?;
        let raw = DevBuf::f32(gpu, (4 * p).max(4) * LATENT)?;
        if p > 0 {
            raw.write(0, &bytes(lat))?;
            self.pe.push(ops, &mut pes, &raw, 0, 4 * p, fp(&lc.x, ids.len() * self.lm.hidden))?;
            if let Some(t) = trace.as_deref_mut() {
                let v = lc.x.to_f32()?;
                t.pe = Some(v[ids.len() * self.lm.hidden..l0 * self.lm.hidden].to_vec());
            }
        }
        self.lm.pass(ops, &lc, l0, 0)?;
        let pprof = std::env::var("NS_DTS_PROFILE").is_ok_and(|v| v == "1" || v == "2");
        if pprof {
            gpu.sync()?;
            eprintln!("{ARCH} profile: the prompt through the patch encoder and the LLM ({l0} rows) {:.1} ms", t_in.elapsed().as_secs_f64() * 1e3);
        }
        if let Some(t) = trace.as_deref_mut() {
            t.prefill = Some(lc.out.to_f32()?[..l0 * self.lm.hidden].to_vec());
        }
        // the flow sequence: per prompt patch [hidden row, 4 latent rows], then the conditioning row
        let cap = BLOCK * (p + max + 1) + BLOCK;
        let fm_c = DevBuf::f32(gpu, cap * HID)?;
        let fm_u = DevBuf::f32(gpu, cap * HID)?;
        let xh = DevBuf::new(gpu, (p + 1).max(8) * 1536 * 2)?;
        let hrows = DevBuf::f32(gpu, (p + 1) * HID)?;
        let g0 = ids.len() - 1;
        self.hidden_proj.apply(ops, fp(&lc.out, g0 * self.lm.hidden), p + 1, &xh, hrows.fp())?;
        // the unguided branch's LLM rows: hidden_proj(0) = its bias
        let hp0 = self.hidden_proj.b.as_ref().ok_or_else(|| Error("hidden_proj has no bias".into()))?;
        let lrows = DevBuf::f32(gpu, (4 * p).max(4) * HID)?;
        if p > 0 {
            let normed = DevBuf::from_f32(gpu, &self.normalize(lat))?;
            let xl = DevBuf::new(gpu, 4 * p * LATENT * 2)?;
            self.latent_proj.apply(ops, normed.fp(), 4 * p, &xl, lrows.fp())?;
        }
        for i in 0..=p {
            let at = BLOCK * i * HID * 4;
            fm_c.copy_within(at, &hrows, i * HID * 4, HID * 4)?;
            fm_u.copy_within(at, hp0, 0, HID * 4)?;
            if i < p {
                fm_c.copy_within(at + HID * 4, &lrows, 4 * i * HID * 4, 4 * HID * 4)?;
                fm_u.copy_within(at + HID * 4, &lrows, 4 * i * HID * 4, 4 * HID * 4)?;
            }
        }
        let mut len = BLOCK * p + 1;
        if let Some(t) = trace.as_deref_mut() {
            t.fm0 = Some((fm_c.to_f32()?[..len * HID].to_vec(), fm_u.to_f32()?[..len * HID].to_vec()));
        }
        let branches = self.branches(cfg);
        let mods = self.mods_for(steps, branches, g)?;
        let conds = branches * steps;
        // the flow head's caches grow with the prompt and the length asked for: refuse what would crowd the card
        let need = self.dit.kv_bytes(conds, cap) as u64;
        let free = gpu.free_or_guess()?;
        if need + (3u64 << 29) > free {
            return Err(Error(format!("{} patches at {steps} steps need {:.1} GiB of caches; {:.1} GiB are free (ask for fewer seconds or steps)", p + max, need as f64 / (1u64 << 30) as f64,
                                     free as f64 / (1u64 << 30) as f64)));
        }
        let kv: Kv = self.dit.kv(ops, conds, cap)?;
        const CHUNK: usize = 40;
        let w = Work::new(ops, conds * CHUNK.max(BLOCK), self.dit.latent)?;
        let rows = DevBuf::f32(gpu, conds * CHUNK.max(BLOCK) * HID)?;
        // every row before the conditioning one, cached for every condition (the silo's kernels: their position from device
        // memory)
        let ppos = DevBuf::new(gpu, 4)?;
        let cache = |from: usize, n: usize| -> Result<()> {
            let mut a = from;
            while a < from + n {
                let s = (from + n - a).min(CHUNK);
                for c in 0..conds {
                    let src = if branches == 1 || c % 2 == 0 { &fm_c } else { &fm_u };
                    rows.copy_within(c * s * HID * 4, src, a * HID * 4, s * HID * 4)?;
                }
                if ops.kern.is_some() {
                    ppos.write(0, &(a as i32).to_le_bytes())?;
                    self.dit.cache_rows_fast(ops, &mods, &kv, &w, &rows, s, ppos.ptr() as *const i32)?;
                } else {
                    self.dit.cache_rows(ops, &mods, &kv, &w, &rows, s, a)?;
                }
                a += s;
            }
            Ok(())
        };
        let tc = Instant::now();
        cache(0, len - 1)?;
        if pprof {
            gpu.sync()?;
            eprintln!("{ARCH} profile: the prompt's {} flow rows cached for {conds} conditions {:.1} ms (caches for {cap} positions)", len - 1, tc.elapsed().as_secs_f64() * 1e3);
        }
        progress(Step { phase: "prompt", at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
        let lv = self.dit.latent;
        let renoise = (0..steps).any(|s| mods.renoise(s));
        if let Some(k) = ops.kern.as_ref() {
            // the silo's path: a patch is two recorded graphs (the flow; the patch fed back through the flow head's cache,
            // the patch encoder, the LLM and the stop head), the three positions in device memory
            let graph = self.graph;
            let pos = DevBuf::new(gpu, 16)?;
            let p3 = [(len - 1) as i32, pes.pos as i32, l0 as i32, 0];
            pos.write(0, &p3.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            let pp = |i: usize| (pos.ptr() as *const i32).wrapping_add(i);
            let cond_c = DevBuf::f32(gpu, HID)?;
            cond_c.copy_within(0, &fm_c, (len - 1) * HID * 4, HID * 4)?;
            let z = DevBuf::f32(gpu, PATCH * LATENT)?;
            let n2 = DevBuf::f32(gpu, PATCH * LATENT)?;
            let zh = DevBuf::new(gpu, PATCH * LATENT * 2)?;
            let zp = DevBuf::f32(gpu, PATCH * HID)?;
            let x0h = DevBuf::new(gpu, branches * BLOCK * HID * 2)?;
            let lat4 = DevBuf::f32(gpu, PATCH * HID)?;
            let rowsh = DevBuf::new(gpu, conds * BLOCK * HID * 2)?;
            // the patch encoder's window: the latent before the patch (the prompt's last, raw), then the patch's 4
            let win = DevBuf::f32(gpu, 5 * LATENT)?;
            win.fill(0)?;
            if p > 0 {
                win.write(4 * LATENT * 4, &bytes(&lat[(4 * p - 1) * LATENT..4 * p * LATENT]))?;
            }
            let (mean, std) = (DevBuf::from_f32(gpu, &self.mean)?, DevBuf::from_f32(gpu, &self.std)?);
            let eh = DevBuf::f32(gpu, self.lm.hidden)?;
            let e2 = DevBuf::f32(gpu, 2)?;
            let vu = if branches == 2 { fp(&w.v, (BLOCK + 1) * lv) as *const f32 } else { std::ptr::null() };
            let n = PATCH * LATENT;
            let flow = || -> Result<()> {
                ops.to_half(z.fp(), zh.ptr(), n)?;
                for s in 0..steps {
                    k.linear(zh.ptr(), PATCH, &self.coord_proj.m, self.coord_proj.bias(), zp.ptr(), false, false)?;
                    k.block_in(cond_c.fp(), hp0.fp(), zp.fp(), branches, BLOCK, HID, &x0h)?;
                    self.dit.eval_fast(ops, &mods, &kv, &w, &x0h, s, pp(0))?;
                    k.update(z.fp(), fp(&w.v, lv), vu, n, &mods.update(s, cfg), n2.fp(), &zh)?;
                }
                Ok(())
            };
            let adv = || -> Result<()> {
                // the patch fed back (a check's written over the made one): its latent rows and the conditioning row cached
                // for every condition, its raw latents through the patch encoder into the LLM, the next conditioning row,
                // the stop head
                ops.to_half(z.fp(), zh.ptr(), n)?;
                k.linear(zh.ptr(), PATCH, &self.latent_proj.m, self.latent_proj.bias(), lat4.ptr(), false, false)?;
                k.stage(cond_c.fp(), hp0.fp(), lat4.fp(), conds, branches, BLOCK, HID, &rowsh)?;
                self.dit.cache_fast(ops, &mods, &kv, &w, &rowsh, pp(0))?;
                k.pe_in(win.fp(), z.fp(), &mean, &std, LATENT)?;
                self.pe.push_win(ops, &pes, &win, pp(1), lc.x.fp())?;
                self.lm.pass_at(ops, &lc, 1, Pos::Dev(pp(2)))?;
                self.hidden_proj.apply(ops, lc.out.fp(), 1, &xh, cond_c.fp())?;
                self.eos1.apply(ops, lc.out.fp(), 1, &xh, eh.fp())?;
                ops.silu(eh.fp(), self.lm.hidden)?;
                self.eos2.apply(ops, eh.fp(), 1, &xh, e2.fp())?;
                k.pos_add(&pos, [BLOCK as i32, 2, 1])
            };
            let prof = std::env::var("NS_DTS_PROFILE").is_ok_and(|v| v == "1" || v == "2");
            let (mut tf, mut ta, mut trec) = (0f64, 0f64, 0f64);
            let (mut g1, mut g2): (*mut std::ffi::c_void, *mut std::ffi::c_void) = (std::ptr::null_mut(), std::ptr::null_mut());
            let mut use_graph = graph;
            let mut out: Vec<Vec<f32>> = Vec::new();
            let run = (|| -> Result<()> {
                for i in 0..max {
                    if teacher.is_some_and(|t| i >= t.len()) {
                        break;
                    }
                    let mut last = false;
                    if !(i == 0 && p > 0) {
                        if i == 0 {
                            self.eos1.apply(ops, fp(&lc.out, (l0 - 1) * self.lm.hidden), 1, &xh, eh.fp())?;
                            ops.silu(eh.fp(), self.lm.hidden)?;
                            self.eos2.apply(ops, eh.fp(), 1, &xh, e2.fp())?;
                        }
                        let l = e2.to_f32()?;
                        let pr = 1.0 / (1.0 + (l[0] - l[1]).exp());
                        if let Some(t) = trace.as_deref_mut() {
                            t.eos.push(pr);
                        }
                        last = pr > eos;
                    }
                    let nz: Vec<f32> = noise(i).iter().map(|v| v / mods.scale0).collect();
                    z.write(0, &bytes(&nz))?;
                    if renoise {
                        n2.write(0, &bytes(&noise(i)))?;
                    }
                    // recorded once both parts have run unrecorded (oneDNN's primitives made)
                    if use_graph && i == 1 && g1.is_null() {
                        let r0 = Instant::now();
                        match k.record(&mut || flow()).and_then(|a| k.record(&mut || adv()).map(|b| (a, b)).inspect_err(|_| k.free(a))) {
                            Ok((a, b)) => (g1, g2) = (a, b),
                            Err(e) => {
                                eprintln!("{ARCH}: the patch's graphs did not record ({}); running them unrecorded", e.0);
                                use_graph = false;
                            }
                        }
                        trec += r0.elapsed().as_secs_f64();
                    }
                    let mark = Instant::now();
                    if g1.is_null() { flow()? } else { k.launch(g1)? }
                    let made = z.to_f32()?;
                    tf += mark.elapsed().as_secs_f64();
                    out.push(made);
                    progress(Step { phase: "tokens", at: (i + 1) as u32, of: max as u32, seconds: t0.elapsed().as_secs_f64() })?;
                    if last || i + 1 == max {
                        break;
                    }
                    if let Some(t) = teacher {
                        z.write(0, &bytes(&t[i]))?;
                    }
                    let mark = Instant::now();
                    if g2.is_null() { adv()? } else { k.launch(g2)? }
                    if prof {
                        gpu.sync()?;
                    }
                    ta += mark.elapsed().as_secs_f64();
                    if let Some(t) = trace.as_deref_mut() {
                        t.rows.push(lc.out.to_f32()?[..self.lm.hidden].to_vec());
                    }
                }
                Ok(())
            })();
            let _ = gpu.sync();
            k.free(g1);
            k.free(g2);
            run?;
            if prof {
                let n = out.len().max(1) as f64 * 1e-3;
                eprintln!("{ARCH} profile (silo, graphs {}), ms a patch: flow {:.2}, the patch fed back (cache, patch encoder, LLM, stop) {:.2}; recording {:.0} ms ({} patches)",
                          use_graph, tf / n, ta / n, trec * 1e3, out.len());
            }
            return Ok(out);
        }
        let x0 = DevBuf::f32(gpu, branches * BLOCK * HID)?;
        let n2 = DevBuf::f32(gpu, PATCH * LATENT)?;
        let z = DevBuf::f32(gpu, PATCH * LATENT)?;
        let zp = DevBuf::f32(gpu, PATCH * HID)?;
        let zh = DevBuf::new(gpu, 8 * HID * 2)?;
        let eh = DevBuf::f32(gpu, self.lm.hidden)?;
        let e2 = DevBuf::f32(gpu, 2)?;
        let one = DevBuf::f32(gpu, PATCH * LATENT)?;
        let mut out: Vec<Vec<f32>> = Vec::new();
        // NS_DTS_PROFILE=1: each part of a patch timed (the queue drained after each), totals at the end
        let prof = std::env::var("NS_DTS_PROFILE").is_ok_and(|v| v == "1" || v == "2");
        dit::PROF.store(std::env::var("NS_DTS_PROFILE").is_ok_and(|v| v == "2"), std::sync::atomic::Ordering::Relaxed);
        *dit::TIMES.lock().unwrap_or_else(|e| e.into_inner()) = [0.0; 5];
        let mut tm = [0f64; 4];
        let mut mark = Instant::now();
        let mut lap = |k: usize, tm: &mut [f64; 4]| -> Result<()> {
            if prof {
                gpu.sync()?;
                tm[k] += mark.elapsed().as_secs_f64();
                mark = Instant::now();
            }
            Ok(())
        };
        for (i, pos) in (0..max).zip(l0..) {
            if teacher.is_some_and(|t| i >= t.len()) {
                break;
            }
            // the stop head on the LLM's last row (not before the first patch after a prompt)
            let mut last = false;
            if !(i == 0 && p > 0) {
                let row = if i == 0 { l0 - 1 } else { 0 };
                self.eos1.apply(ops, fp(&lc.out, row * self.lm.hidden), 1, &xh, eh.fp())?;
                ops.silu(eh.fp(), self.lm.hidden)?;
                self.eos2.apply(ops, eh.fp(), 1, &xh, e2.fp())?;
                let l = e2.to_f32()?;
                let pr = 1.0 / (1.0 + (l[0] - l[1]).exp());
                if let Some(t) = trace.as_deref_mut() {
                    t.eos.push(pr);
                }
                last = pr > eos;
            }
            // the block: each branch's conditioning row, then the noisy patch's rows
            x0.copy_within(0, &fm_c, (len - 1) * HID * 4, HID * 4)?;
            if branches == 2 {
                x0.copy_within(BLOCK * HID * 4, &fm_u, (len - 1) * HID * 4, HID * 4)?;
            }
            let nz: Vec<f32> = noise(i).iter().map(|v| v / mods.scale0).collect();
            z.write(0, &bytes(&nz))?;
            if renoise {
                n2.write(0, &bytes(&noise(i)))?;
            }
            let n = PATCH * LATENT;
            for s in 0..steps {
                self.coord_proj.apply(ops, z.fp(), PATCH, &zh, zp.fp())?;
                x0.copy_within(HID * 4, &zp, 0, PATCH * HID * 4)?;
                if branches == 2 {
                    x0.copy_within((BLOCK + 1) * HID * 4, &zp, 0, PATCH * HID * 4)?;
                }
                self.dit.eval(ops, &mods, &kv, &w, &x0, s, len - 1)?;
                let vc = fp(&w.v, lv);
                match mods.update(s, cfg) {
                    dit::Update::Euler { cfg, dt } if branches == 2 => ops.euler(z.fp(), vc, fp(&w.v, (BLOCK + 1) * lv), n, cfg, dt)?,
                    dit::Update::Euler { dt, .. } => ops.euler(z.fp(), vc, vc, n, 0.0, dt)?,
                    dit::Update::Affine { a, b, d } => {
                        ops.axpy(z.fp(), z.fp(), n, a - 1.0)?;
                        ops.axpy(z.fp(), vc, n, b)?;
                        if d != 0.0 {
                            ops.axpy(z.fp(), n2.fp(), n, d)?;
                        }
                    }
                }
            }
            lap(0, &mut tm)?;
            let made = z.to_f32()?;
            let fed = match teacher {
                Some(t) => t[i].clone(),
                None => made.clone(),
            };
            out.push(made);
            progress(Step { phase: "tokens", at: (i + 1) as u32, of: max as u32, seconds: t0.elapsed().as_secs_f64() })?;
            if last || i + 1 == max {
                break;
            }
            // the patch fed back: its latent rows into the sequence, its raw latents through the patch encoder into the LLM
            one.write(0, &bytes(&fed))?;
            self.latent_proj.apply(ops, one.fp(), PATCH, &zh, zp.fp())?;
            fm_c.copy_within(len * HID * 4, &zp, 0, PATCH * HID * 4)?;
            fm_u.copy_within(len * HID * 4, &zp, 0, PATCH * HID * 4)?;
            raw.write(0, &bytes(&self.denormalize(&fed)))?;
            self.pe.push(ops, &mut pes, &raw, 0, PATCH, lc.x.fp())?;
            lap(1, &mut tm)?;
            self.lm.pass(ops, &lc, 1, pos)?;
            lap(2, &mut tm)?;
            if let Some(t) = trace.as_deref_mut() {
                t.rows.push(lc.out.to_f32()?[..self.lm.hidden].to_vec());
            }
            self.hidden_proj.apply(ops, lc.out.fp(), 1, &xh, fp(&fm_c, (len + PATCH) * HID))?;
            fm_u.copy_within((len + PATCH) * HID * 4, hp0, 0, HID * 4)?;
            // the last conditioning row and the patch's latents are causal now
            cache(len - 1, BLOCK)?;
            lap(3, &mut tm)?;
            len += BLOCK;
        }
        gpu.sync()?;
        if prof {
            let n = out.len().max(1) as f64 * 1e-3;
            eprintln!("{ARCH} profile, ms a patch: flow {:.2}, patch encoder {:.2}, LLM {:.2}, caching {:.2} ({} patches)", tm[0] / n, tm[1] / n, tm[2] / n, tm[3] / n, out.len());
            let d = *dit::TIMES.lock().unwrap_or_else(|e| e.into_inner());
            if d.iter().any(|v| *v > 0.0) {
                eprintln!("{ARCH} profile, the flow's evaluations, ms a patch: norms and gates {:.2}, products {:.2}, q / k {:.2}, attention {:.2}, GELU {:.2}", d[0] / n, d[1] / n, d[2] / n,
                          d[3] / n, d[4] / n);
            }
        }
        Ok(out)
    }

    /// The kept patches (normalized; the first dropped after a prompt) to 48 kHz
    pub fn decode(&self, patches: &[Vec<f32>], prompt: bool) -> Result<Vec<f32>> {
        let keep = if prompt { &patches[patches.len().min(1)..] } else { patches };
        let lat: Vec<f32> = keep.iter().flat_map(|p| self.denormalize(p)).collect();
        self.vae.decode(&self.ops, &lat)
    }
}

impl AudioEngine for DotsTts {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        // the checkpoints' own: SOAR 10 steps guided 1.2, MeanFlow 4 (guidance fused into the student), sCM 2 (the one-step
        // checkpoint is flow matching at 1 step, guidance 0: its card says so)
        let (steps, cfg) = match self.solver {
            Solver::Euler => (10, 1.2),
            Solver::MeanFlow => (4, 0.0),
            Solver::Scm { .. } => (2, 0.0),
        };
        Defaults { seconds: 60.0, max_seconds: SPANS as f32 / PPS, steps, cfg, rate: SAMPLE_RATE }
    }
    fn speech(&self) -> Option<Speech> {
        Some(Speech { voices: Vec::new(), languages: text::LANGUAGES.iter().map(|(n, _)| n.to_string()).collect(), instructions: false, design: false, clone: true,
                      clone_needs_text: false, clone_takes_text: true, direction: false, events: Vec::new(), requires: Some("reference"), enrolled: false, speakers: 1 })
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        let t0 = Instant::now();
        let d = self.defaults();
        if req.voice.as_deref().is_some_and(|v| !v.is_empty()) {
            return Err(Error("voice: dots.tts has no built-in voices (send a recording, with its transcript for the closest clone)".into()));
        }
        let Some(r) = &req.reference else { return Err(Error("dots.tts clones a voice: send a recording (reference), with its transcript for the closest clone".into())) };
        if req.prompt.trim().is_empty() {
            return Err(Error("the text is empty".into()));
        }
        let code = match req.language.as_deref() {
            Some(l) => text::language_code(l).map_err(Error)?,
            None => None,
        };
        let opt = |k: &str, dv: f32| -> Result<f32> { req.extra.get(k).map(|v| v.parse::<f32>().map_err(|_| Error(format!("{k}: {v}?")))).transpose().map(|v| v.unwrap_or(dv)) };
        let eos = opt("eos", 0.8)?;
        let scale = opt("speaker-scale", SPEAKER_SCALE)?;
        progress(Step { phase: "prompt", at: 0, of: 1, seconds: 0.0 })?;
        let pr = self.prompt_cached(&r.samples, r.rate, scale)?;
        let transcript = r.text.as_deref().map(str::trim).filter(|t| !t.is_empty());
        let mut rng = Rng::new(req.seed);
        // continuation (a transcript): the recording's latents lead the generation; else its speaker vector alone
        let lat = match transcript {
            Some(_) => {
                let t = pr.dist.len() / (2 * LATENT);
                let noise: Vec<f32> = (0..t * LATENT).map(|_| rng.normal()).collect();
                DotsTts::sample_latents(&pr.dist, &noise)
            }
            None => Vec::new(),
        };
        let ids = self.ids(transcript, &req.prompt, code.as_deref());
        let steps = req.steps.unwrap_or(d.steps).clamp(1, 64) as usize;
        if matches!(self.solver, Solver::Scm { .. }) && steps != 2 {
            return Err(Error(format!("steps {steps}: this sCM checkpoint samples in 2 steps exactly")));
        }
        let cfg = req.cfg.unwrap_or(d.cfg);
        let seconds = req.seconds.unwrap_or(d.seconds);
        let max = ((seconds * PPS).ceil() as usize).max(2) + usize::from(!lat.is_empty());
        let patches = self.generate_patches(&ids, &lat, Some(&pr.g), steps, cfg, eos, max, &mut |_| (0..PATCH * LATENT).map(|_| rng.normal()).collect(), None, None, t0,
                                            progress)?;
        progress(Step { phase: "decode", at: 0, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
        let wav = self.decode(&patches, !lat.is_empty())?;
        progress(Step { phase: "decode", at: 1, of: 1, seconds: t0.elapsed().as_secs_f64() })?;
        Ok(Audio { rate: SAMPLE_RATE, channels: 1, samples: wav })
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} on {} (half, loaded {:.0} s ago)", self.ops.gpu.name, self.loaded.elapsed().as_secs_f64())]
    }
}

/// A checkpoint's directory as downloaded (Hugging Face's layout): its files by role
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    for (role, name) in [("model", "model.safetensors"), ("vocoder", "vocoder.safetensors"), ("speaker", "speaker_encoder.safetensors"), ("stats", "latent_stats.pt"),
                         ("tokenizer", "tokenizer.json")] {
        let p = dir.join(name);
        if !p.exists() {
            return Err(Error(format!("{}: no {name}", dir.display())));
        }
        f.insert(role.into(), p);
    }
    // the speaker encoder file alone tells dots.tts from another speech model with a model.safetensors
    if !dir.join("latent_stats.pt").exists() {
        return Err(Error(format!("{}: not dots.tts", dir.display())));
    }
    Ok(f)
}
