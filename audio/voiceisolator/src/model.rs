//! The network on one GPU, float32 throughout (the reference's own precision off CUDA): the checkpoint's config read
//! from its safetensors metadata, every weight checked by name and shape at load, and the forward pass over chunks of
//! spectra - the band encoders, the seven blocks (time attention with rotary positions and the exclusive projection,
//! then attention across the bands; or Mamba along time, then across the bands), the per-band decoder heads.
//!
//! A causal checkpoint (the realtime one) runs its time attention causally and its time Mamba forward only, from the
//! states a stream's previous lane left (`Carry`); its look-ahead position's embedding joins every token.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::path::Path;
use std::sync::Arc;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_gguf::safetensors::SafeTensors;
use serde_json::Value;

use crate::dsp;
use crate::ffi::{self, Api};

const EPS: f32 = 1e-5;

/// The checkpoint's architecture (model.py's VoiceIsolatorConfig), from its metadata
#[derive(Clone, Debug)]
pub struct Config {
    pub width: usize,
    pub blocks: Vec<bool>,
    pub heads: usize,
    pub n_fft: usize,
    pub hop: usize,
    pub rate: u32,
    pub band_plan: Vec<(f64, f64)>,
    pub bound: f32,
    pub chunk_seconds: f64,
    pub overlap_seconds: f64,
    pub exclusive_time: bool,
    pub exclusive_band: bool,
    pub state: usize,
    pub conv: usize,
    pub expand: usize,
    pub causal: bool,
    pub lookahead: usize,
    pub lookahead_choices: Vec<usize>,
    pub attention_window: usize,
}

impl Config {
    /// From the safetensors metadata's "config" JSON; what this engine does not implement is refused, not guessed
    pub fn parse(json: &str) -> Result<Config> {
        let v: Value = serde_json::from_str(json).map_err(|e| Error(format!("the checkpoint's config: {e}")))?;
        let n = |k: &str, d: u64| v.get(k).and_then(Value::as_u64).unwrap_or(d) as usize;
        let f = |k: &str, d: f64| v.get(k).and_then(Value::as_f64).unwrap_or(d);
        let b = |k: &str, d: bool| v.get(k).and_then(Value::as_bool).unwrap_or(d);
        for (k, want) in [("representation", "bands"), ("decoder_type", "complex_mask_residual")] {
            if let Some(x) = v.get(k).and_then(Value::as_str).filter(|x| *x != want) {
                return Err(Error(format!("the checkpoint's {k} is {x}; this engine implements {want}")));
            }
        }
        for k in ["dual_mode", "mode_film"] {
            if b(k, false) {
                return Err(Error(format!("the checkpoint uses {k}, which this engine does not implement (the released files do not)")));
            }
        }
        if n("offline_passes", 1) != 1 {
            return Err(Error("the checkpoint asks for several offline passes; this engine runs one (the released files' count)".into()));
        }
        let blocks: Vec<bool> = match v.get("block_types").and_then(Value::as_array) {
            Some(a) => a.iter().map(|x| match x.as_str() {
                Some("transformer") => Ok(true),
                Some("mamba") => Ok(false),
                o => Err(Error(format!("block type {o:?}: transformer or mamba"))),
            }).collect::<Result<_>>()?,
            None => vec![true, false, true, false, true, false, true],
        };
        let band_plan = match v.get("band_plan").and_then(Value::as_array) {
            Some(a) => a.iter().map(|p| {
                let p = p.as_array().filter(|p| p.len() == 2).ok_or_else(|| Error("band_plan: pairs".into()))?;
                Ok((p[0].as_f64().unwrap_or(0.0), p[1].as_f64().unwrap_or(0.0)))
            }).collect::<Result<_>>()?,
            None => vec![(100.0, 1000.0), (250.0, 4000.0), (500.0, 8000.0), (1000.0, 16000.0), (2000.0, 24000.0)],
        };
        let axes = v.get("exclusive_axes").and_then(Value::as_str).unwrap_or("time");
        let exclusive = b("exclusive_self_attention", true);
        let c = Config {
            width: n("width", 320),
            blocks,
            heads: n("num_heads", 8),
            n_fft: n("n_fft", 2048),
            hop: n("hop_length", 480),
            rate: n("sample_rate", 48000) as u32,
            band_plan,
            bound: f("correction_bound", 0.5) as f32,
            chunk_seconds: f("chunk_seconds", 12.0),
            overlap_seconds: f("overlap_seconds", 2.0),
            exclusive_time: exclusive && (axes == "both" || axes == "time"),
            exclusive_band: exclusive && (axes == "both" || axes == "band"),
            state: n("mamba_state", 16),
            conv: n("mamba_conv", 4),
            expand: n("mamba_expand", 2),
            causal: b("causal", false),
            lookahead: n("lookahead_frames", 0),
            lookahead_choices: v.get("lookahead_frames_choices").and_then(Value::as_array)
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect()).unwrap_or_default(),
            attention_window: n("attention_window_frames", 0),
        };
        if c.heads == 0 || c.width / c.heads != 64 || !c.width.is_multiple_of(c.heads) {
            return Err(Error(format!("heads of {} (width {} / {} heads): this engine's attention takes heads of 64", c.width / c.heads.max(1), c.width, c.heads)));
        }
        if c.conv != 4 || c.state > 16 || c.state == 0 {
            return Err(Error(format!("Mamba with convolution {} and state {}: this engine takes a convolution of 4 and a state of at most 16", c.conv, c.state)));
        }
        if c.n_fft.count_ones() != 1 || c.hop == 0 || c.hop > c.n_fft / 2 {
            return Err(Error(format!("n_fft {} and hop {}: a power of two and a hop within half of it", c.n_fft, c.hop)));
        }
        Ok(c)
    }

    pub fn inner(&self) -> usize {
        self.expand * self.width
    }
    pub fn dt_rank(&self) -> usize {
        self.width.div_ceil(16)
    }
    pub fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }
    /// samples a chunk of the offline render, and its crossfade (model.py's window_samples)
    pub fn chunk_samples(&self, chunk_s: f64, overlap_s: f64) -> (usize, usize) {
        let chunk = (chunk_s * self.rate as f64) as usize;
        (chunk, ((overlap_s * self.rate as f64) as usize).min(chunk / 2))
    }
}

/// A Linear's weight [n, k] and bias on the card
struct Lin {
    w: DevBuf,
    b: Option<DevBuf>,
    n: usize,
    k: usize,
}

struct Norm {
    w: DevBuf,
    b: DevBuf,
}

struct TimeAttn {
    norm1: Norm,
    qkv: Lin,
    proj: Lin,
    norm2: Norm,
    ffn1: Lin,
    ffn2: Lin,
}

struct BandAttn {
    norm1: Norm,
    qkv: Lin,
    out: Lin,
    norm2: Norm,
    lin1: Lin,
    lin2: Lin,
}

/// One direction of a Mamba layer
struct MambaDir {
    in_proj: Lin,
    conv_w: DevBuf,
    conv_b: DevBuf,
    x_proj: Lin,
    dt_proj: Lin,
    /// -exp(A_log) [inner, state]
    a: DevBuf,
    d: DevBuf,
    out_proj: Lin,
}

struct BiMamba {
    fwd: MambaDir,
    bwd: Option<MambaDir>,
    output_proj: Lin,
    norm: Norm,
}

enum Block {
    Attn(Box<TimeAttn>, Box<BandAttn>),
    Mamba(Box<BiMamba>, Box<BiMamba>),
}

/// The time Mamba's states a stream carries from one lane to the next: per Mamba block, the convolution's last three
/// inputs [bands, 3, inner] and the scan's state [bands, inner, state]
pub struct Carry {
    pub tails: Vec<DevBuf>,
    pub states: Vec<DevBuf>,
}

/// Work buffers for `rows` tokens (chunks x bands x frames) and the attention's scores
struct Work {
    rows: usize,
    frames: usize,
    x: DevBuf,
    h: DevBuf,
    qkv: DevBuf,
    o: DevBuf,
    big: DevBuf,
    xz: DevBuf,
    u: DevBuf,
    xp: DevBuf,
    dt: DevBuf,
    y: DevBuf,
    cat: DevBuf,
    scores: DevBuf,
    band_in: DevBuf,
    spec: DevBuf,
    dec: DevBuf,
    raw: DevBuf,
    cs: DevBuf,
}

pub struct Model {
    pub cfg: Config,
    pub gpu: Arc<Gpu>,
    k: &'static Api,
    pub edges: Vec<(usize, usize)>,
    edges_dev: DevBuf,
    /// the encoders' layer norms [bands, kmax] and matrices [bands, width, kmax], zero past each band's 2 w inputs
    enc_lnw: DevBuf,
    enc_lnb: DevBuf,
    enc_w: DevBuf,
    /// the encoders' biases plus the band embedding [bands, width], and per look-ahead position its embedding too
    enc_bias: Vec<DevBuf>,
    kmax: usize,
    blocks: Vec<Block>,
    /// the decoder: its modulation (1 + scale, shift folded: scale, shift [width] each), heads' norms [bands, width],
    /// first matrices [bands, width, width], second [bands, omax, width] zero past 4 w
    dec_scale: DevBuf,
    dec_shift: DevBuf,
    dec_lnw: DevBuf,
    dec_lnb: DevBuf,
    dec_w1: DevBuf,
    dec_b1: DevBuf,
    dec_w2: DevBuf,
    dec_b2: DevBuf,
    omax: usize,
    work: std::sync::Mutex<Option<Work>>,
    /// the products' compute mode: 0 float32 (the engine's own), else the silo's (2 bf16x2, 4 bf16)
    mode: std::sync::atomic::AtomicI32,
    /// bytes of weights on the card
    pub weight_bytes: u64,
}

/// A pointer `floats` floats into a buffer
fn at(b: &DevBuf, floats: usize) -> *mut f32 {
    b.fp().wrapping_add(floats)
}

struct Loader<'a> {
    st: &'a SafeTensors,
    gpu: &'a Arc<Gpu>,
    bytes: u64,
}

impl Loader<'_> {
    fn host(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.st.need(name).map_err(|e| Error(e.0))?;
        let got: Vec<usize> = t.shape.iter().map(|x| *x as usize).collect();
        if got != shape {
            return Err(Error(format!("{}: {name} is {got:?}, not {shape:?}", self.st.path.display())));
        }
        self.st.f32(name).map_err(|e| Error(e.0))
    }
    fn dev(&mut self, v: &[f32]) -> Result<DevBuf> {
        self.bytes += v.len() as u64 * 4;
        DevBuf::from_f32(self.gpu, v)
    }
    fn get(&mut self, name: &str, shape: &[usize]) -> Result<DevBuf> {
        let v = self.host(name, shape)?;
        self.dev(&v)
    }
    fn lin(&mut self, p: &str, n: usize, k: usize, bias: bool) -> Result<Lin> {
        let w = self.get(&format!("{p}.weight"), &[n, k])?;
        let b = if bias { Some(self.get(&format!("{p}.bias"), &[n])?) } else { None };
        Ok(Lin { w, b, n, k })
    }
    fn lin_named(&mut self, w: &str, b: &str, n: usize, k: usize) -> Result<Lin> {
        Ok(Lin { w: self.get(w, &[n, k])?, b: Some(self.get(b, &[n])?), n, k })
    }
    fn norm(&mut self, p: &str, c: usize) -> Result<Norm> {
        Ok(Norm { w: self.get(&format!("{p}.weight"), &[c])?, b: self.get(&format!("{p}.bias"), &[c])? })
    }
    fn mamba_dir(&mut self, p: &str, c: &Config) -> Result<MambaDir> {
        let (w, inner, n, r) = (c.width, c.inner(), c.state, c.dt_rank());
        let a = self.host(&format!("{p}.A_log"), &[inner, n])?.iter().map(|x| -x.exp()).collect::<Vec<f32>>();
        Ok(MambaDir {
            in_proj: self.lin(&format!("{p}.in_proj"), 2 * inner, w, false)?,
            conv_w: self.get(&format!("{p}.conv1d.weight"), &[inner, 1, c.conv])?,
            conv_b: self.get(&format!("{p}.conv1d.bias"), &[inner])?,
            x_proj: self.lin(&format!("{p}.x_proj"), r + 2 * n, inner, false)?,
            dt_proj: self.lin(&format!("{p}.dt_proj"), inner, r, true)?,
            a: self.dev(&a)?,
            d: self.get(&format!("{p}.D"), &[inner])?,
            out_proj: self.lin(&format!("{p}.out_proj"), w, inner, false)?,
        })
    }
    fn bimamba(&mut self, p: &str, c: &Config, causal: bool) -> Result<BiMamba> {
        let w = c.width;
        Ok(BiMamba {
            fwd: self.mamba_dir(&format!("{p}.forward_blocks"), c)?,
            bwd: if causal { None } else { Some(self.mamba_dir(&format!("{p}.backward_blocks"), c)?) },
            output_proj: self.lin(&format!("{p}.output_proj"), w, if causal { w } else { 2 * w }, true)?,
            norm: self.norm(&format!("{p}.norm"), w)?,
        })
    }
}

impl Model {
    pub fn load(path: &Path, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<Model> {
        let st = SafeTensors::open(path).map_err(|e| Error(e.0))?;
        let json = st.metadata.get("config").ok_or_else(|| Error(format!("{}: its metadata has no config (the release format carries one)", path.display())))?;
        let cfg = Config::parse(json)?;
        let k = ffi::api()?;
        let edges = dsp::band_edges(cfg.n_fft, cfg.rate, &cfg.band_plan);
        let nb = edges.len();
        let w = cfg.width;
        let widest = edges.iter().map(|e| e.1 - e.0).max().unwrap_or(1);
        let (kmax, omax) = (2 * widest, 4 * widest);
        let mut l = Loader { st: &st, gpu, bytes: 0 };
        // the encoders, packed: each band's norm and matrix padded to the widest band's inputs
        let (mut lnw, mut lnb, mut ew) = (vec![0f32; nb * kmax], vec![0f32; nb * kmax], vec![0f32; nb * w * kmax]);
        let mut bias = vec![0f32; nb * w];
        let emb = l.host("band_embedding", &[nb, w])?;
        for (b, &(s, e)) in edges.iter().enumerate() {
            let kin = 2 * (e - s);
            lnw[b * kmax..b * kmax + kin].copy_from_slice(&l.host(&format!("encoders.{b}.0.weight"), &[kin])?);
            lnb[b * kmax..b * kmax + kin].copy_from_slice(&l.host(&format!("encoders.{b}.0.bias"), &[kin])?);
            let m = l.host(&format!("encoders.{b}.1.weight"), &[w, kin])?;
            for o in 0..w {
                ew[(b * w + o) * kmax..(b * w + o) * kmax + kin].copy_from_slice(&m[o * kin..(o + 1) * kin]);
            }
            let bb = l.host(&format!("encoders.{b}.1.bias"), &[w])?;
            for o in 0..w {
                // the bias, then the band embedding added (features + band_embedding, in that order)
                bias[b * w + o] = bb[o] + emb[b * w + o];
            }
        }
        let mut enc_bias = Vec::new();
        if cfg.lookahead_choices.is_empty() {
            enc_bias.push(l.dev(&bias)?);
        } else {
            let le = l.host("lookahead_embedding.weight", &[cfg.lookahead_choices.len(), w])?;
            for p in 0..cfg.lookahead_choices.len() {
                let v: Vec<f32> = (0..nb * w).map(|i| bias[i] + le[p * w + i % w]).collect();
                enc_bias.push(l.dev(&v)?);
            }
        }
        let (enc_lnw, enc_lnb, enc_w) = (l.dev(&lnw)?, l.dev(&lnb)?, l.dev(&ew)?);
        let mut blocks = Vec::new();
        for (i, &attn) in cfg.blocks.clone().iter().enumerate() {
            let p = format!("blocks.{i}");
            if attn {
                let t = TimeAttn {
                    norm1: l.norm(&format!("{p}.time_transformer.norm1"), w)?,
                    qkv: l.lin(&format!("{p}.time_transformer.attn.qkv"), 3 * w, w, true)?,
                    proj: l.lin(&format!("{p}.time_transformer.attn.proj"), w, w, true)?,
                    norm2: l.norm(&format!("{p}.time_transformer.norm2"), w)?,
                    ffn1: l.lin(&format!("{p}.time_transformer.ffn.0"), 4 * w, w, true)?,
                    ffn2: l.lin(&format!("{p}.time_transformer.ffn.3"), w, 4 * w, true)?,
                };
                let b = BandAttn {
                    norm1: l.norm(&format!("{p}.band_transformer.norm1"), w)?,
                    qkv: l.lin_named(&format!("{p}.band_transformer.self_attn.in_proj_weight"), &format!("{p}.band_transformer.self_attn.in_proj_bias"), 3 * w, w)?,
                    out: l.lin(&format!("{p}.band_transformer.self_attn.out_proj"), w, w, true)?,
                    norm2: l.norm(&format!("{p}.band_transformer.norm2"), w)?,
                    lin1: l.lin(&format!("{p}.band_transformer.linear1"), 4 * w, w, true)?,
                    lin2: l.lin(&format!("{p}.band_transformer.linear2"), w, 4 * w, true)?,
                };
                blocks.push(Block::Attn(Box::new(t), Box::new(b)));
            } else {
                let tm = l.bimamba(&format!("{p}.time_mamba"), &cfg, cfg.causal)?;
                let fm = l.bimamba(&format!("{p}.freq_mamba"), &cfg, false)?;
                blocks.push(Block::Mamba(Box::new(tm), Box::new(fm)));
            }
        }
        // the decoder: condition(controls = [1, 0]) = W[:, 0] + b, its halves the scale and the shift
        let cw = l.host("denoise_decoder.condition.weight", &[2 * w, 2])?;
        let cb = l.host("denoise_decoder.condition.bias", &[2 * w])?;
        let cond: Vec<f32> = (0..2 * w).map(|i| cw[2 * i] * 1.0 + cw[2 * i + 1] * 0.0 + cb[i]).collect();
        let (mut dlw, mut dlb, mut dw1, mut db1) = (vec![0f32; nb * w], vec![0f32; nb * w], vec![0f32; nb * w * w], vec![0f32; nb * w]);
        let (mut dw2, mut db2) = (vec![0f32; nb * omax * w], vec![0f32; nb * omax]);
        for (b, &(s, e)) in edges.iter().enumerate() {
            let o = 4 * (e - s);
            let p = format!("denoise_decoder.heads.{b}");
            dlw[b * w..(b + 1) * w].copy_from_slice(&l.host(&format!("{p}.0.weight"), &[w])?);
            dlb[b * w..(b + 1) * w].copy_from_slice(&l.host(&format!("{p}.0.bias"), &[w])?);
            dw1[b * w * w..(b + 1) * w * w].copy_from_slice(&l.host(&format!("{p}.1.weight"), &[w, w])?);
            db1[b * w..(b + 1) * w].copy_from_slice(&l.host(&format!("{p}.1.bias"), &[w])?);
            dw2[b * omax * w..b * omax * w + o * w].copy_from_slice(&l.host(&format!("{p}.3.weight"), &[o, w])?);
            db2[b * omax..b * omax + o].copy_from_slice(&l.host(&format!("{p}.3.bias"), &[o])?);
        }
        let edges_i: Vec<i32> = edges.iter().map(|e| e.0 as i32).chain(std::iter::once(edges[nb - 1].1 as i32)).collect();
        let edges_dev = DevBuf::new(gpu, edges_i.len() * 4)?;
        // SAFETY: plain i32s viewed as their bytes.
        edges_dev.write(0, unsafe { std::slice::from_raw_parts(edges_i.as_ptr().cast::<u8>(), edges_i.len() * 4) })?;
        let m = Model {
            k,
            edges_dev,
            enc_lnw,
            enc_lnb,
            enc_w,
            enc_bias,
            kmax,
            blocks,
            dec_scale: l.dev(&cond[..w])?,
            dec_shift: l.dev(&cond[w..])?,
            dec_lnw: l.dev(&dlw)?,
            dec_lnb: l.dev(&dlb)?,
            dec_w1: l.dev(&dw1)?,
            dec_b1: l.dev(&db1)?,
            dec_w2: l.dev(&dw2)?,
            dec_b2: l.dev(&db2)?,
            omax,
            work: std::sync::Mutex::new(None),
            mode: std::sync::atomic::AtomicI32::new(0),
            weight_bytes: l.bytes,
            edges,
            gpu: gpu.clone(),
            cfg,
        };
        log(format!("voice-isolator: {} blocks, width {}, {} bands, {}{} - {:.0} MiB of weights on {}", m.blocks.len(), m.cfg.width, nb,
                    if m.cfg.causal { "causal" } else { "two-sided" },
                    if m.cfg.lookahead_choices.is_empty() { String::new() } else { format!(", look-ahead {:?} frames", m.cfg.lookahead_choices) },
                    m.weight_bytes as f64 / (1 << 20) as f64, gpu.name));
        Ok(m)
    }

    /// Bytes of card memory a pass over `chunks` chunks of `frames` frames takes beyond the weights
    pub fn work_bytes(&self, chunks: usize, frames: usize) -> u64 {
        let c = &self.cfg;
        let rows = (chunks * self.edges.len() * frames) as u64;
        let (w, inner) = (c.width as u64, c.inner() as u64);
        let per_row = 2 * w + 3 * w + w + 4 * w + 2 * inner + inner + 64 + inner + inner + 2 * w;
        let other = (chunks * frames) as u64 * (self.edges.len() as u64 * (self.kmax as u64 + w + self.omax as u64) + 2 * c.bins() as u64 * 3);
        4 * (rows * per_row + (chunks * self.edges.len() * frames * frames) as u64 + other + frames as u64 * 64)
    }

    fn work(&self, chunks: usize, frames: usize) -> Result<std::sync::MutexGuard<'_, Option<Work>>> {
        let mut g = self.work.lock().unwrap();
        let rows = chunks * self.edges.len() * frames;
        if g.as_ref().is_some_and(|w| w.rows >= rows && w.frames >= frames && w.scores.floats() >= chunks * self.edges.len() * frames * frames) {
            return Ok(g);
        }
        *g = None;
        let c = &self.cfg;
        let (w, inner) = (c.width, c.inner());
        let f = |n: usize| DevBuf::f32(&self.gpu, n.max(1));
        let cf = chunks * frames;
        *g = Some(Work {
            rows,
            frames,
            x: f(rows * w)?,
            h: f(rows * w)?,
            qkv: f(rows * 3 * w)?,
            o: f(rows * w)?,
            big: f(rows * 4 * w)?,
            xz: f(rows * 2 * inner)?,
            u: f(rows * inner)?,
            xp: f(rows * (c.dt_rank() + 2 * c.state))?,
            dt: f(rows * inner)?,
            y: f(rows * inner)?,
            cat: f(rows * 2 * w)?,
            scores: f(chunks * self.edges.len() * frames * frames)?,
            band_in: f(self.edges.len() * cf * self.kmax)?,
            spec: f(cf * c.bins() * 2)?,
            dec: f(self.edges.len() * cf * self.omax)?,
            raw: f(cf * c.bins() * 4)?,
            cs: f(frames * 64)?,
        });
        Ok(g)
    }

    /// The products' precision: "" (the default: bf16x2 when the silo runs it, else fp32), "fp32" (the engine's own float32 products: the reference's numbers), or one of the
    /// silo's XMX compute modes ("bf16x2": each float32 as two bfloat16 parts; "bf16"); an error when the silo is not
    /// there to run it. (oneMKL's bf16x3 measured no faster than float32 on the B70 and its tf32 changed no bit: left out)
    pub fn set_precision(&self, p: &str) -> Result<()> {
        if p.is_empty() {
            // the default: bf16x2 where the silo runs it (1.23x, the voice within 1e-5 of float32's), else float32
            let silo = ffi::silo()?;
            // SAFETY: a plain query.
            let two = silo.is_some_and(|s| unsafe { (s.supported)(2) } == 1);
            self.mode.store(default_mode(two), std::sync::atomic::Ordering::Relaxed);
            return Ok(());
        }
        let mode = match p {
            "fp32" => 0,
            "bf16x2" => 2,
            "bf16" => 4,
            o => return Err(Error(format!("precision {o}: fp32, bf16x2 or bf16"))),
        };
        if mode != 0 {
            let s = ffi::silo()?.ok_or_else(|| Error(format!("precision {p} runs on the engine's silo (dist/silo/libnextsycl-voiceisolator.so), which is not here")))?;
            // SAFETY: a plain query.
            if unsafe { (s.supported)(mode) } != 1 {
                return Err(Error(format!("precision {p}: the silo does not run it")));
            }
        }
        self.mode.store(mode, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    /// A product (vi.h's ns_audio_vi_gemm's arguments) in the precision set: the engine's float32, else the silo's
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm(&self, trans_b: i32, m: i64, n: i64, k: i64, a: *const f32, lda: i64, sa: i64, b: *const f32, ldb: i64, sb: i64, c: *mut f32, ldc: i64,
                   sc: i64, beta: f32, batch: i64) -> i32 {
        let mode = self.mode.load(std::sync::atomic::Ordering::Relaxed);
        let g = self.gpu.raw();
        if mode != 0 {
            if let Ok(Some(s)) = ffi::silo() {
                // SAFETY: the caller's buffers hold the sizes named (as for the engine's own product).
                return unsafe { (s.gemm)(g, mode, trans_b, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, beta, batch) };
            }
        }
        // SAFETY: as above.
        unsafe { (self.k.gemm)(g, trans_b, m, n, k, a, lda, sa, b, ldb, sb, c, ldc, sc, beta, batch) }
    }

    /// Drops the work buffers (made again on the next pass)
    pub fn trim(&self) {
        *self.work.lock().unwrap() = None;
    }

    /// Empty carried states (a stream's first lane), on the card
    pub fn carry(&self) -> Result<Carry> {
        let c = &self.cfg;
        let nb = self.edges.len();
        let (mut tails, mut states) = (Vec::new(), Vec::new());
        for b in &self.blocks {
            if let Block::Mamba(..) = b {
                let t = DevBuf::f32(&self.gpu, nb * 3 * c.inner())?;
                t.fill(0)?;
                let s = DevBuf::f32(&self.gpu, nb * c.inner() * c.state)?;
                s.fill(0)?;
                tails.push(t);
                states.push(s);
            }
        }
        Ok(Carry { tails, states })
    }

    /// The decoder's outputs [chunks, frames, bins, 4] for spectra `spec` [chunks, frames, bins, 2]: each chunk on its
    /// own (`causal`: the time attention causal, the time Mamba forward from `from`'s states; `keep`: their states
    /// after frame `keep.1` into `keep.0`); `lookahead`: the index of the look-ahead position's embedding.
    /// `taps`, when given, gets the tokens after the encoders and after each block (chunk 0) - the check's stages
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, spec: &[f32], chunks: usize, frames: usize, lookahead: usize, from: Option<&Carry>, keep: Option<(&Carry, usize)>,
                   mut taps: Option<&mut Vec<Vec<f32>>>) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let k = self.k;
        let g = self.gpu.raw();
        let nb = self.edges.len();
        let (w, bins) = (c.width as i64, c.bins());
        let (fr, ch, nbi) = (frames as i64, chunks as i64, nb as i64);
        let rows = ch * nbi * fr;
        if spec.len() != chunks * frames * bins * 2 {
            return Err(Error(format!("forward: {} spectrum values for {chunks} chunks of {frames} frames", spec.len())));
        }
        if (from.is_some() || keep.is_some()) && chunks != 1 {
            return Err(Error("forward: carried states go with one chunk at a time".into()));
        }
        let mut guard = self.work(chunks, frames)?;
        let wk = guard.as_mut().expect("made above");
        // SAFETY: plain floats as bytes.
        wk.spec.write(0, unsafe { std::slice::from_raw_parts(spec.as_ptr().cast::<u8>(), spec.len() * 4) })?;
        // rotary tables for positions 0 .. frames: cos, sin of t * 10000^(-i / 32), as model.py's rope_tables makes them
        let half = (c.width / c.heads) / 2;
        let mut cs = vec![0f32; frames * half * 2];
        for t in 0..frames {
            for i in 0..half {
                let inv = 10000f32.powf(-(i as f32) / half as f32);
                let a = t as f32 * inv;
                cs[(t * half + i) * 2] = a.cos();
                cs[(t * half + i) * 2 + 1] = a.sin();
            }
        }
        // SAFETY: plain floats as bytes.
        wk.cs.write(0, unsafe { std::slice::from_raw_parts(cs.as_ptr().cast::<u8>(), cs.len() * 4) })?;
        let ck = |rc: i32, what: &str| ffi::check(rc, what);
        let mut prof = Profile::new(&self.gpu)?;
        let kmax = self.kmax as i64;
        let cf = ch * fr;
        let edges = self.edges_dev.ptr().cast::<i32>();
        let bias = self.enc_bias.get(lookahead).ok_or_else(|| Error(format!("look-ahead position {lookahead} of {}", self.enc_bias.len())))?;
        // SAFETY (every call below): device buffers of this GPU sized by `work` for `chunks` x `frames`, the weights
        // as loaded; the kernels read and write only the rows and columns their sizes name.
        unsafe {
            // the encoders: each band's inputs normed, then its matrix, its bias and the band embedding
            ck((k.band_in)(g, wk.spec.fp(), cf, bins as i64, nbi, edges, self.enc_lnw.fp(), self.enc_lnb.fp(), kmax, EPS, wk.band_in.fp()), "band inputs")?;
            for cc in 0..ch {
                let x0 = at(&wk.x, (cc * nbi * fr * w) as usize);
                ck((k.fill_bias)(g, x0, nbi, fr, w, w, fr * w, bias.fp(), w), "encoder bias")?;
                ck(self.gemm(1, fr, w, kmax, at(&wk.band_in, (cc * fr * kmax) as usize), kmax, cf * kmax, self.enc_w.fp(), kmax, w * kmax, x0, w, fr * w, 1.0, nbi),
                   "encoders")?;
            }
            if let Some(t) = taps.as_deref_mut() {
                t.push(read(&wk.x, (nbi * fr * w) as usize)?);
            }
            prof.lap(5)?;
            // the geometries: time sequences (a band's frames), band sequences (a frame's bands)
            let time = (ch * nbi, fr, 1i64, 0i64, fr, 1i64);
            let band = (ch, nbi * fr, fr, 1i64, nbi, fr);
            let mut mamba_i = 0usize;
            for blk in &self.blocks {
                match blk {
                    Block::Attn(t, b) => {
                        self.time_attention(wk, t, rows, ch * nbi, fr, c.causal)?;
                        prof.lap(0)?;
                        self.band_attention(wk, b, rows, band)?;
                        prof.lap(1)?;
                    }
                    Block::Mamba(tm, fm) => {
                        let carry_in = from.map(|f| (&f.tails[mamba_i], &f.states[mamba_i]));
                        let carry_out = keep.map(|(f, at)| (&f.tails[mamba_i], &f.states[mamba_i], at));
                        self.bimamba(wk, tm, rows, time, carry_in, carry_out)?;
                        prof.lap(2)?;
                        self.bimamba(wk, fm, rows, band, None, None)?;
                        prof.lap(3)?;
                        mamba_i += 1;
                    }
                }
                if let Some(t) = taps.as_deref_mut() {
                    t.push(read(&wk.x, (nbi * fr * w) as usize)?);
                }
            }
            // the decoder: the modulation and each band's norm, first matrix and GELU, second matrix
            // (the heads' norms take a band's frames as one group: a chunk's band b is its rows b F ..)
            for cc in 0..ch {
                let off = (cc * nbi * fr * w) as usize;
                ck((k.layer_norm)(g, at(&wk.x, off), w, nbi * fr, w, self.dec_lnw.fp(), self.dec_lnb.fp(), fr, EPS, self.dec_scale.fp(), self.dec_shift.fp(),
                                  at(&wk.h, off), w), "decoder norms")?;
            }
            let om = self.omax as i64;
            for cc in 0..ch {
                let off = (cc * nbi * fr) as usize;
                let o1 = at(&wk.o, off * w as usize);
                ck((k.fill_bias)(g, o1, nbi, fr, w, w, fr * w, self.dec_b1.fp(), w), "decoder bias")?;
                ck(self.gemm(1, fr, w, w, at(&wk.h, off * w as usize), w, fr * w, self.dec_w1.fp(), w, w * w, o1, w, fr * w, 1.0, nbi), "decoder heads")?;
            }
            ck((k.gelu)(g, wk.o.fp(), rows * w), "decoder gelu")?;
            for cc in 0..ch {
                let off = (cc * nbi * fr) as usize;
                let d = at(&wk.dec, off * om as usize);
                ck((k.fill_bias)(g, d, nbi, fr, om, om, fr * om, self.dec_b2.fp(), om), "decoder bias")?;
                ck(self.gemm(1, fr, om, w, at(&wk.o, off * w as usize), w, fr * w, self.dec_w2.fp(), w, om * w, d, om, fr * om, 1.0, nbi), "decoder outputs")?;
                ck((k.gather_raw)(g, d, om, fr, bins as i64, nbi, edges, at(&wk.raw, (cc * fr) as usize * bins * 4)), "decoder gather")?;
            }
        }
        prof.lap(4)?;
        prof.report(chunks, frames);
        read(&wk.raw, chunks * frames * bins * 4)
    }

    /// x += time attention (pre-norm, rotary, exclusive) and its feed-forward, over `seqs` sequences of `len` rows
    fn time_attention(&self, wk: &Work, t: &TimeAttn, rows: i64, seqs: i64, len: i64, causal: bool) -> Result<()> {
        let (k, g, c) = (self.k, self.gpu.raw(), &self.cfg);
        let (w, heads) = (c.width as i64, c.heads as i64);
        let d = w / heads;
        let ck = |rc: i32, what: &str| ffi::check(rc, what);
        // SAFETY: as forward's.
        unsafe {
            ck((k.layer_norm)(g, wk.x.fp(), w, rows, w, t.norm1.w.fp(), t.norm1.b.fp(), rows, EPS, std::ptr::null(), std::ptr::null(), wk.h.fp(), w), "norm1")?;
            self.linear(wk.h.fp(), w, rows, &t.qkv, wk.qkv.fp(), 3 * w)?;
            ck((k.rope)(g, wk.qkv.fp(), 3 * w, rows, len, heads, d, w, wk.cs.fp()), "rope")?;
            for h in 0..heads {
                // scores [seqs, len, len] of this head, softmax, then its output columns
                ck(self.gemm(1, len, len, d, at(&wk.qkv, (h * d) as usize), 3 * w, len * 3 * w, at(&wk.qkv, (w + h * d) as usize), 3 * w, len * 3 * w,
                            wk.scores.fp(), len, len * len, 0.0, seqs), "scores")?;
                ck((k.softmax)(g, wk.scores.fp(), len, seqs * len, len, 1.0 / (d as f32).sqrt(), causal as i32), "softmax")?;
                ck(self.gemm(0, len, d, len, wk.scores.fp(), len, len * len, at(&wk.qkv, (2 * w + h * d) as usize), 3 * w, len * 3 * w,
                            at(&wk.o, (h * d) as usize), w, len * w, 0.0, seqs), "attention")?;
            }
            if c.exclusive_time {
                ck((k.exclusive)(g, wk.o.fp(), w, at(&wk.qkv, (2 * w) as usize), 3 * w, rows, heads, d), "exclusive")?;
            }
            self.linear(wk.o.fp(), w, rows, &t.proj, wk.h.fp(), w)?;
            ck((k.add)(g, wk.x.fp(), w, wk.h.fp(), w, rows, w), "residual")?;
            ck((k.layer_norm)(g, wk.x.fp(), w, rows, w, t.norm2.w.fp(), t.norm2.b.fp(), rows, EPS, std::ptr::null(), std::ptr::null(), wk.h.fp(), w), "norm2")?;
            self.linear(wk.h.fp(), w, rows, &t.ffn1, wk.big.fp(), 4 * w)?;
            ck((k.gelu)(g, wk.big.fp(), rows * 4 * w), "gelu")?;
            self.linear(wk.big.fp(), 4 * w, rows, &t.ffn2, wk.h.fp(), w)?;
            ck((k.add)(g, wk.x.fp(), w, wk.h.fp(), w, rows, w), "residual")
        }
    }

    /// x += attention across the bands of each frame and its feed-forward
    fn band_attention(&self, wk: &Work, b: &BandAttn, rows: i64, geo: (i64, i64, i64, i64, i64, i64)) -> Result<()> {
        let (k, g, c) = (self.k, self.gpu.raw(), &self.cfg);
        let (w, heads) = (c.width as i64, c.heads as i64);
        let d = w / heads;
        let ck = |rc: i32, what: &str| ffi::check(rc, what);
        let (na, sa, nc, sc, len, st) = geo;
        // SAFETY: as forward's.
        unsafe {
            ck((k.layer_norm)(g, wk.x.fp(), w, rows, w, b.norm1.w.fp(), b.norm1.b.fp(), rows, EPS, std::ptr::null(), std::ptr::null(), wk.h.fp(), w), "norm1")?;
            self.linear(wk.h.fp(), w, rows, &b.qkv, wk.qkv.fp(), 3 * w)?;
            ck((k.attention_short)(g, wk.qkv.fp(), 3 * w, w, wk.o.fp(), w, na, sa, nc, sc, len, st, heads, d, 1.0 / (d as f32).sqrt(), c.exclusive_band as i32),
               "band attention")?;
            self.linear(wk.o.fp(), w, rows, &b.out, wk.h.fp(), w)?;
            ck((k.add)(g, wk.x.fp(), w, wk.h.fp(), w, rows, w), "residual")?;
            ck((k.layer_norm)(g, wk.x.fp(), w, rows, w, b.norm2.w.fp(), b.norm2.b.fp(), rows, EPS, std::ptr::null(), std::ptr::null(), wk.h.fp(), w), "norm2")?;
            self.linear(wk.h.fp(), w, rows, &b.lin1, wk.big.fp(), 4 * w)?;
            ck((k.gelu)(g, wk.big.fp(), rows * 4 * w), "gelu")?;
            self.linear(wk.big.fp(), 4 * w, rows, &b.lin2, wk.h.fp(), w)?;
            ck((k.add)(g, wk.x.fp(), w, wk.h.fp(), w, rows, w), "residual")
        }
    }

    /// x += norm(output_proj(cat(forward(x) + x, backward(x) + x))) along the geometry's sequences (a causal layer:
    /// forward only), the time Mamba's states carried in and kept when given
    #[allow(clippy::type_complexity)]
    fn bimamba(&self, wk: &Work, m: &BiMamba, rows: i64, geo: (i64, i64, i64, i64, i64, i64), carry_in: Option<(&DevBuf, &DevBuf)>,
               carry_out: Option<(&DevBuf, &DevBuf, usize)>) -> Result<()> {
        let (k, g, c) = (self.k, self.gpu.raw(), &self.cfg);
        let w = c.width as i64;
        let parts = if m.bwd.is_some() { 2 } else { 1 };
        let ck = |rc: i32, what: &str| ffi::check(rc, what);
        self.mamba_dir(wk, &m.fwd, rows, geo, false, carry_in, carry_out, at(&wk.cat, 0), parts * w)?;
        if let Some(bwd) = &m.bwd {
            self.mamba_dir(wk, bwd, rows, geo, true, None, None, at(&wk.cat, w as usize), 2 * w)?;
        }
        // SAFETY: as forward's.
        unsafe {
            for p in 0..parts {
                ck((k.add)(g, at(&wk.cat, (p * w) as usize), parts * w, wk.x.fp(), w, rows, w), "mamba residual")?;
            }
            self.linear(wk.cat.fp(), parts * w, rows, &m.output_proj, wk.h.fp(), w)?;
            ck((k.layer_norm)(g, wk.h.fp(), w, rows, w, m.norm.w.fp(), m.norm.b.fp(), rows, EPS, std::ptr::null(), std::ptr::null(), wk.h.fp(), w), "mamba norm")?;
            ck((k.add)(g, wk.x.fp(), w, wk.h.fp(), w, rows, w), "residual")
        }
    }

    /// One Mamba direction over x (reverse: the flipped sequence's scan, flipped back), out_proj into `out` (rows ldo
    /// apart)
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn mamba_dir(&self, wk: &Work, m: &MambaDir, rows: i64, geo: (i64, i64, i64, i64, i64, i64), reverse: bool, carry_in: Option<(&DevBuf, &DevBuf)>,
                 carry_out: Option<(&DevBuf, &DevBuf, usize)>, out: *mut f32, ldo: i64) -> Result<()> {
        let (k, g, c) = (self.k, self.gpu.raw(), &self.cfg);
        let (w, inner, n, r) = (c.width as i64, c.inner() as i64, c.state as i64, c.dt_rank() as i64);
        let (na, sa, nc, sc, len, st) = geo;
        let ck = |rc: i32, what: &str| ffi::check(rc, what);
        let xpw = r + 2 * n;
        // SAFETY: as forward's; the carried states hold [seqs, 3, inner] and [seqs, inner, n].
        unsafe {
            self.linear(wk.x.fp(), w, rows, &m.in_proj, wk.xz.fp(), 2 * inner)?;
            if let Some((tail, _, at_)) = carry_out {
                ck((k.conv_tail)(g, wk.xz.fp(), 2 * inner, inner, na, sa, nc, sc, st, at_ as i64, tail.fp()), "conv tail")?;
            }
            let tail_in = carry_in.map_or(std::ptr::null(), |t| t.0.fp() as *const f32);
            ck((k.conv_silu)(g, wk.xz.fp(), 2 * inner, inner, m.conv_w.fp(), m.conv_b.fp(), na, sa, nc, sc, len, st, reverse as i32, tail_in, wk.u.fp(), inner),
               "mamba conv")?;
            self.linear(wk.u.fp(), inner, rows, &m.x_proj, wk.xp.fp(), xpw)?;
            self.linear(wk.xp.fp(), xpw, rows, &m.dt_proj, wk.dt.fp(), inner)?;
            let h_in = carry_in.map_or(std::ptr::null(), |t| t.1.fp() as *const f32);
            let (h_out, at_) = carry_out.map_or((std::ptr::null_mut(), -1), |t| (t.1.fp(), t.2 as i64));
            ck((k.scan)(g, wk.u.fp(), inner, wk.dt.fp(), inner, wk.xp.fp(), xpw, r, at(&wk.xz, inner as usize), 2 * inner, m.a.fp(), m.d.fp(), inner, n, na, sa, nc,
                        sc, len, st, reverse as i32, h_in, h_out, at_, wk.y.fp(), inner), "mamba scan")?;
            // (the carried tail must be read before this pass's in_proj of the next block overwrites xz: it was, above)
            self.linear(wk.y.fp(), inner, rows, &m.out_proj, out, ldo)
        }
    }

    /// out [rows, n] (rows ldo apart) = x [rows, k] (rows ldx apart, only the first k columns read) . W^T + b
    fn linear(&self, x: *const f32, ldx: i64, rows: i64, l: &Lin, out: *mut f32, ldo: i64) -> Result<()> {
        let (k, g) = (self.k, self.gpu.raw());
        let (n, kk) = (l.n as i64, l.k as i64);
        // SAFETY: as forward's.
        unsafe {
            let beta = match &l.b {
                Some(b) => {
                    ffi::check((k.fill_bias)(g, out, 1, rows, n, ldo, 0, b.fp(), 0), "bias")?;
                    1.0
                }
                None => 0.0,
            };
            ffi::check(self.gemm(1, rows, n, kk, x, ldx, 0, l.w.fp(), kk, 0, out, ldo, 0, beta, 1), "linear")
        }
    }
}

/// NS_VI_PROFILE=1: a pass's stages timed, the queue drained after each (slower: for the breakdown only)
struct Profile<'a> {
    gpu: Option<&'a Arc<Gpu>>,
    at: std::time::Instant,
    /// seconds: time attention, band attention, time Mamba, band Mamba, decoder, encoders
    t: [f64; 6],
}

impl<'a> Profile<'a> {
    fn new(gpu: &'a Arc<Gpu>) -> Result<Profile<'a>> {
        let on = std::env::var("NS_VI_PROFILE").is_ok_and(|v| v == "1");
        if on {
            gpu.sync()?;
        }
        Ok(Profile { gpu: on.then_some(gpu), at: std::time::Instant::now(), t: [0.0; 6] })
    }
    fn lap(&mut self, i: usize) -> Result<()> {
        if let Some(g) = self.gpu {
            g.sync()?;
            let now = std::time::Instant::now();
            self.t[i] += (now - self.at).as_secs_f64();
            self.at = now;
        }
        Ok(())
    }
    fn report(&self, chunks: usize, frames: usize) {
        if self.gpu.is_some() {
            let t = &self.t;
            let used = self.gpu.and_then(|g| g.memory().ok()).and_then(|(t, f)| f.map(|f| (t - f) as f64 / (1u64 << 30) as f64)).unwrap_or(0.0);
            eprintln!("voice-isolator: pass of {chunks} x {frames} frames: encoders {:.1} ms, time attention {:.1}, band attention {:.1}, time Mamba {:.1}, band Mamba {:.1}, decoder {:.1}; card memory in use {used:.2} GiB",
                      t[5] * 1e3, t[0] * 1e3, t[1] * 1e3, t[2] * 1e3, t[3] * 1e3, t[4] * 1e3);
        }
    }
}

/// The first `n` floats of a buffer, waiting
fn read(b: &DevBuf, n: usize) -> Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    // SAFETY: v is n floats viewed as bytes.
    b.read(0, unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * 4) })?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_released_configs_parse() {
        let off = r#"{"band_plan": [[100, 1000], [250, 4000], [500, 8000], [1000, 16000], [2000, 24000]], "block_types": ["transformer", "mamba", "transformer", "mamba", "transformer", "mamba", "transformer"], "causal": false, "chunk_seconds": 8.0, "correction_bound": 0.5, "dual_mode": false, "exclusive_axes": "time", "exclusive_self_attention": true, "hop_length": 480, "lookahead_frames": 0, "lookahead_frames_choices": [], "mamba_conv": 4, "mamba_expand": 2, "mamba_state": 16, "mode_film": false, "n_fft": 2048, "num_heads": 8, "overlap_seconds": 2.0, "sample_rate": 48000, "width": 512}"#;
        let c = Config::parse(off).unwrap();
        assert!(!c.causal && c.exclusive_time && !c.exclusive_band && c.blocks == [true, false, true, false, true, false, true]);
        assert_eq!((c.inner(), c.dt_rank(), c.chunk_samples(c.chunk_seconds, c.overlap_seconds)), (1024, 32, (384000, 96000)));
        let rt = r#"{"attention_window_frames": 1200, "causal": true, "chunk_seconds": 30.0, "lookahead_frames": 2, "lookahead_frames_choices": [0, 2, 4], "width": 512, "num_heads": 8, "n_fft": 2048, "hop_length": 480}"#;
        let c = Config::parse(rt).unwrap();
        assert!(c.causal && c.lookahead_choices == [0, 2, 4] && c.attention_window == 1200);
        assert!(Config::parse(r#"{"width": 512, "dual_mode": true}"#).is_err());
        assert!(Config::parse(r#"{"width": 320, "num_heads": 8}"#).is_err());
    }
}

/// The default products' mode: bf16x2 (2) when the silo runs it, else the engine's float32 (0)
pub fn default_mode(silo_runs_bf16x2: bool) -> i32 {
    if silo_runs_bf16x2 { 2 } else { 0 }
}

#[cfg(test)]
mod default_precision_tests {
    #[test]
    fn bf16x2_by_default_where_the_silo_runs_it() {
        assert_eq!(super::default_mode(true), 2);
        assert_eq!(super::default_mode(false), 0);
    }
}
