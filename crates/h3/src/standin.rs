//! A stand-in text encoder: a smaller language model's hidden states mapped into the 32B encoder's space by a "Plato's
//! Key" (Hazy Research's Plato's Key, a closed-form ridge map; H3's keys and the method that reads them are
//! ComfyUI-H3-Text-Encoders', https://github.com/alisson-anjos/ComfyUI-H3-Text-Encoders, the keys
//! https://huggingface.co/Alissonerdx/TE-PK-Minimax-H3). The denoiser is untouched: it reads [tokens, 5120] rows as it
//! reads the 32B's. Ported from nextcuda (crates/h3/src/standin.rs, 19ca0eb).
//!
//! ```text
//!   rows  = the donor's hidden states at the key's layers, side by side per token        [T, layers x d_donor]
//!   cond  = ((rows - donor_mean) R) scale + target_mean                                   [T, 5120]
//!   cond[0] = the 32B's own token-0 row (its attention sink) when the mapped row is weak (rms under 50)
//! ```
//!
//! Two kinds of key, as the reference reads them (`nodes.py`, `_HFPlatosKeyCLIP.encode_from_tokens_scheduled`):
//! - one layer (`donor_layer` / `tap_layer`, -1: the last hidden state, after the final norm) over the donor's own
//!   tokens of the prompt (Qwen3.5's tokens, no chat template, at most 512): the `ridge` keys;
//! - several (`donor_layers`, transformers' `hidden_states` indices: 0 the token embeddings, i the output of layer
//!   i - 1, the last the final norm's output), `alignment: forced_qwen_seg`: the prompt cut into Qwen's own tokens
//!   (Qwen2's byte-level BPE without MiniMax's additions), each piece encoded by the donor's tokenizer alone, the row of
//!   the piece's last donor token kept - one row a Qwen token. These keys carry a rank-32 LoRA on the donor's
//!   projections (`te_lora.layers.N.{self_attn.q_proj ... mlp.down_proj}`), added while it encodes: the `lora` keys.
//!
//! The donor is a Qwen3.5 / Qwen3.8 GGUF run by the language kind's qwen35 engine (its `load_encoder`, `hidden_rows`
//! and `set_lora`). This crate is the foundation and may not depend on an engine (CONTRIBUTING rule 4), so the program
//! installs the donor's opener (`install`, cli/nextsycl/src/video/standin.rs) and this file sees it as a `Donor`. The
//! donor loads on the clip's card for the encode and is dropped after, as the 32B's streamed layers are. The map runs on
//! the card as one product: `cond = rows W^T + b`, `W = scale R^T`, `b = target_mean - scale (donor_mean R)`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::device::{Device, Tensor};
use crate::dtype::{bytes_to_f32, DType};
use crate::safetensors::Checkpoint;
use crate::{Ctx, Error, Result};

/// The width of H3's conditioning (the 32B's hidden state)
pub const TARGET: usize = 5120;
/// The reference's tokenizer call for a one-layer key (`truncation=True, max_length=512`)
const MAX_TOKENS: usize = 512;
/// A mapped token 0 weaker than this (its rms) takes the 32B's sink row (the reference's `_inject_h3_token0_sink`; the
/// 32B's own is ~224)
const SINK_RMS: f32 = 50.0;

/// The projections a key's LoRA adds to: a full-attention layer's q (with its output gate), k, v and o; every layer's MLP
/// gate, up and down
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    Q,
    K,
    V,
    O,
    Gate,
    Up,
    Down,
}

/// One projection's LoRA: A [rank, inputs], B [outputs, rank], row-major float32; `scale` (alpha / rank) multiplies B
pub struct HostLora {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub rank: usize,
    pub scale: f32,
}

/// A donor model loaded for one encode (the program's opener makes it: a qwen35 engine as a text encoder)
pub trait Donor {
    /// its hidden width
    fn width(&self) -> usize;
    /// its layer count
    fn layers(&self) -> usize;
    /// LoRAs on its projections from now on (layer, projection, A / B): the bytes they take on the card
    fn set_lora(&self, adds: Vec<(usize, Proj, HostLora)>) -> Result<u64>;
    /// Every row's states at the named taps for `ids` from position 0, a tap's rows in order ([ids, width] each):
    /// `inp_embd` (the embeddings), `l_out-N` (layer N's output), `result_norm` (the final norm's output)
    fn hidden(&self, ids: &[u32], taps: &[String], cancel: &dyn Fn() -> bool) -> Result<Vec<Vec<f32>>>;
    /// The card's memory in use now, as the card reports it (total less free), when it can tell
    fn card_used(&self) -> Option<u64>;
}

/// The program's opener: the GGUF at `path` loaded as a text encoder on card `gpu` for sessions of `ctx` tokens, handed
/// to `run`, dropped after
pub type OpenDonor = fn(path: &Path, gpu: usize, ctx: usize, log: &mut dyn FnMut(String), run: &mut dyn FnMut(&dyn Donor) -> Result<()>) -> Result<()>;

static OPEN: OnceLock<OpenDonor> = OnceLock::new();

/// Installs the opener (the program does, before any job: it links the language kind's qwen35 engine)
pub fn install(open: OpenDonor) {
    let _ = OPEN.set(open);
}

/// Whether a donor opener is installed
pub fn installed() -> bool {
    OPEN.get().is_some()
}

/// The stand-in's files: the donor (a Qwen3.5 GGUF), its key, the 32B's token-0 row; `label` names the choice for the
/// log and the job's answer (`9b-q8_0 lora`)
#[derive(Clone, Debug)]
pub struct StandIn {
    pub donor: PathBuf,
    pub key: PathBuf,
    pub sink: Option<PathBuf>,
    pub label: String,
}

impl StandIn {
    /// What the prompt cache keys a stand-in's conditioning on: each file's path, size and time
    pub fn identity(&self) -> String {
        let id = |p: &Path| {
            let m = std::fs::metadata(p).ok();
            format!("{}:{}:{:?}", p.display(), m.as_ref().map_or(0, |m| m.len()), m.and_then(|m| m.modified().ok()))
        };
        format!("standin {} {} {}", id(&self.donor), id(&self.key), self.sink.as_deref().map(id).unwrap_or_default())
    }
}

/// A key, read and folded for the card
pub struct Key {
    /// [TARGET, d_in] = scale R^T
    w: Vec<f32>,
    /// [TARGET] = target_mean - scale (donor_mean R)
    bias: Vec<f32>,
    /// layers x the donor's width
    pub d_in: usize,
    /// transformers' hidden_states indices, in the order the key puts them side by side
    pub layers: Vec<i64>,
    /// one row a Qwen token (`alignment: forced_qwen_seg`), else the donor's own tokens
    pub forced_seg: bool,
    /// the donor's LoRA, (layer, projection, A / B)
    pub lora: Vec<(usize, Proj, HostLora)>,
    /// the key's file name and its method, for the log
    pub about: String,
}

/// A tensor of a key file as float32 (stored float32, half or bfloat16)
fn f32_of(ck: &Checkpoint, name: &str) -> Result<Vec<f32>> {
    let e = ck.get(name)?;
    bytes_to_f32(&ck.read(name)?, e.dtype).ctx(format!("{}: {name}", ck.path.display()))
}

impl Key {
    pub fn open(path: &Path) -> Result<Key> {
        let ck = Checkpoint::open(path)?;
        let meta = &ck.metadata;
        let r = ck.get("R")?;
        if r.shape.len() != 2 || r.shape[1] != TARGET {
            return Err(Error(format!("{}: R is {:?}; an H3 key maps into [.., {TARGET}]", path.display(), r.shape)));
        }
        let (d_in, d_t) = (r.shape[0], r.shape[1]);
        let rm = f32_of(&ck, "R")?;
        let scale = f32_of(&ck, "scale")?.first().copied().unwrap_or(1.0);
        let dmean = f32_of(&ck, "donor_mean")?;
        let tmean = f32_of(&ck, "target_mean")?;
        if dmean.len() != d_in || tmean.len() != d_t {
            return Err(Error(format!("{}: means of {} and {} values for R [{d_in}, {d_t}]", path.display(), dmean.len(), tmean.len())));
        }
        let (w, bias) = fold(&rm, scale, &dmean, &tmean, d_in, d_t);
        let layers: Vec<i64> = match meta.get("donor_layers") {
            Some(l) => serde_json::from_str(l).map_err(|e| Error(format!("{}: donor_layers {l:?}: {e}", path.display())))?,
            None => vec![meta.get("donor_layer").or(meta.get("tap_layer")).and_then(|v| v.parse().ok()).unwrap_or(-1)],
        };
        let forced_seg = meta.get("alignment").is_some_and(|a| a == "forced_qwen_seg");
        if let Some(a) = meta.get("alignment").filter(|a| !a.is_empty() && *a != "forced_qwen_seg") {
            return Err(Error(format!("{}: alignment {a:?} (this port reads one-layer keys on the donor's tokens and forced_qwen_seg keys)", path.display())));
        }
        if meta.get("align_mode").is_some_and(|a| a == "char_overlap_qwen") {
            return Err(Error(format!("{}: a char-overlap key (Gemma 4 / Inkling's), not a Qwen donor's", path.display())));
        }
        let lora = if meta.get("has_te_lora").is_some_and(|v| v == "true") { read_lora(&ck)? } else { Vec::new() };
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let about = format!("{name} ({}, layers {layers:?}{}{})", meta.get("method").map_or("ridge", |m| m.as_str()),
                            if forced_seg { ", Qwen-token rows" } else { "" },
                            if lora.is_empty() { String::new() } else { format!(", LoRA on {} projections", lora.len()) });
        Ok(Key { w, bias, d_in, layers, forced_seg, lora, about })
    }

    /// The map on the host (the reference's `apply_platos_key`, folded): rows [t, d_in] -> [t, TARGET]. The engine
    /// runs it on the card; this is the check's
    pub fn apply_host(&self, x: &[f32]) -> Vec<f32> {
        let t = x.len() / self.d_in;
        let mut out = vec![0f32; t * TARGET];
        for r in 0..t {
            let xr = &x[r * self.d_in..(r + 1) * self.d_in];
            for (n, o) in out[r * TARGET..(r + 1) * TARGET].iter_mut().enumerate() {
                let wr = &self.w[n * self.d_in..(n + 1) * self.d_in];
                *o = self.bias[n] + xr.iter().zip(wr).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
            }
        }
        out
    }
}

/// `((x - dmean) R) scale + tmean` as one product with a bias: (W [d_t, d_in] = scale R^T, b = tmean - scale (dmean R))
fn fold(r: &[f32], scale: f32, dmean: &[f32], tmean: &[f32], d_in: usize, d_t: usize) -> (Vec<f32>, Vec<f32>) {
    let mut w = vec![0f32; d_t * d_in];
    let mut acc = vec![0f64; d_t];
    for k in 0..d_in {
        let row = &r[k * d_t..(k + 1) * d_t];
        let m = dmean[k] as f64;
        for (n, v) in row.iter().enumerate() {
            w[n * d_in + k] = scale * v;
            acc[n] += m * *v as f64;
        }
    }
    let bias = tmean.iter().zip(&acc).map(|(t, a)| (*t as f64 - scale as f64 * a) as f32).collect();
    (w, bias)
}

/// The key's bundled donor LoRA: `te_lora.layers.N.<module>.lora_{A,B}`, scale alpha / rank
fn read_lora(ck: &Checkpoint) -> Result<Vec<(usize, Proj, HostLora)>> {
    let meta = &ck.metadata;
    let rank: f32 = meta.get("lora_rank").and_then(|v| v.parse().ok()).unwrap_or(32.0);
    let alpha: f32 = meta.get("lora_alpha").and_then(|v| v.parse().ok()).unwrap_or(rank);
    let scale = alpha / rank.max(1.0);
    let mut out = Vec::new();
    for (name, e) in ck.entries.iter().filter(|(n, _)| n.starts_with("te_lora.") && n.ends_with(".lora_A")) {
        let body = &name["te_lora.".len()..name.len() - ".lora_A".len()];
        let rest = body.strip_prefix("layers.").ok_or_else(|| Error(format!("{name}: not a layer's")))?;
        let (l, module) = rest.split_once('.').ok_or_else(|| Error(format!("{name}: no module")))?;
        let l: usize = l.parse().map_err(|_| Error(format!("{name}: layer {l:?}")))?;
        let p = proj_of(module).ok_or_else(|| Error(format!("{name}: a LoRA on {module} (this port takes the attention's and the MLP's projections)")))?;
        let a = f32_of(ck, name)?;
        let b = f32_of(ck, &format!("te_lora.{body}.lora_B"))?;
        out.push((l, p, HostLora { a, b, rank: e.shape[0], scale }));
    }
    Ok(out)
}

/// A transformers module name -> the projection
fn proj_of(module: &str) -> Option<Proj> {
    Some(match module {
        "self_attn.q_proj" => Proj::Q,
        "self_attn.k_proj" => Proj::K,
        "self_attn.v_proj" => Proj::V,
        "self_attn.o_proj" => Proj::O,
        "mlp.gate_proj" => Proj::Gate,
        "mlp.up_proj" => Proj::Up,
        "mlp.down_proj" => Proj::Down,
        _ => return None,
    })
}

/// A hidden_states index -> the donor's tap that gives it (0: the embeddings; i: layer i - 1's output; the last: the
/// final norm's)
pub fn tap_name(i: i64, layers: usize) -> Result<String> {
    let n = layers as i64 + 1;
    let i = if i < 0 { i + n } else { i };
    Ok(match i {
        0 => "inp_embd".to_string(),
        i if i == n - 1 => "result_norm".to_string(),
        i if (1..n - 1).contains(&i) => format!("l_out-{}", i - 1),
        _ => return Err(Error(format!("hidden state {i} of a {layers}-layer donor"))),
    })
}

/// The rows the donor reads and which of them the key keeps: (donor ids, the rows kept, the ids those rows stand for)
pub fn donor_tokens(text: &str, forced_seg: bool, donor: &nextsycl_tok::Tokenizer, qwen: &crate::tokenizer::Tokenizer) -> Result<(Vec<u32>, Vec<usize>, Vec<u32>)> {
    use unicode_normalization::UnicodeNormalization;
    let text: String = text.nfc().collect();
    if !forced_seg {
        let mut ids = donor.encode(&text);
        ids.truncate(MAX_TOKENS);
        let keep = (0..ids.len()).collect();
        return Ok((ids.clone(), keep, ids));
    }
    // Qwen's own tokens (no MiniMax additions: the reference's target tokenizer is ComfyUI's qwen25_tokenizer), each
    // piece through the donor's tokenizer alone; a piece the donor makes nothing of reads as a space
    let q = qwen.encode(&text)?;
    let space = donor.encode(" ");
    let mut d = Vec::new();
    let mut keep = Vec::with_capacity(q.len());
    for piece in qwen.tokens_bytes(&q) {
        let mut sub = donor.encode(&String::from_utf8_lossy(&piece));
        if sub.is_empty() {
            sub = if space.is_empty() { vec![0] } else { space.clone() };
        }
        d.extend(sub);
        keep.push(d.len() - 1);
    }
    Ok((d, keep, q))
}

/// What an encode measured
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// the whole encode (open, load, pass, map), seconds
    pub seconds: f64,
    /// the donor's load
    pub load_s: f64,
    /// the donor's pass over the prompt
    pub pass_s: f64,
    /// the card's memory in use after the donor's pass (its weights, LoRA, caches and the pass's buffers), bytes
    pub card_used: Option<u64>,
    /// the donor's tokens and the rows kept
    pub donor_tokens: usize,
}

/// The stand-in's conditioning for a prompt's text: ([T, TARGET], the ids its rows stand for, what it measured). The
/// donor loads on `dev`'s card for this encode and is dropped after; `qwen_dir`: H3's tokenizer directory (Qwen's files).
pub fn encode(dev: &Arc<Device>, si: &StandIn, text: &str, qwen_dir: &Path, cancel: &dyn Fn() -> bool, say: &mut dyn FnMut(String))
              -> Result<(Vec<f32>, Vec<u32>, Stats)> {
    let t0 = Instant::now();
    let open = OPEN.get().ok_or("the stand-in text encoder: no donor opener in this program (it runs in `nextsycl`)")?;
    let key = Key::open(&si.key)?;
    let f = nextsycl_gguf::Gguf::open(&si.donor).map_err(|e| Error(e.0)).ctx(si.donor.display())?;
    if f.architecture() != "qwen35" {
        return Err(Error(format!("{}: a {} file; the stand-in donor is Qwen3.5 / Qwen3.8 (qwen35)", si.donor.display(), f.architecture())));
    }
    let tok = nextsycl_tok::Tokenizer::from_gguf(&f).map_err(Error)?;
    drop(f);
    let qwen = crate::tokenizer::Tokenizer::load_qwen(qwen_dir)?;
    let (ids, keep, stands) = donor_tokens(text, key.forced_seg, &tok, &qwen)?;
    if ids.is_empty() {
        return Err(Error("the stand-in encoder: an empty prompt".into()));
    }
    let ctx_len = ids.len().next_multiple_of(256);
    let mut st = Stats { donor_tokens: ids.len(), ..Stats::default() };
    let mut at: Vec<Vec<f32>> = Vec::new();
    let mut width = 0;
    let mut lora_note = None;
    let t_load = Instant::now();
    open(&si.donor, dev.index, ctx_len, &mut |l| say(format!("donor  : {l}")), &mut |m: &dyn Donor| {
        st.load_s = t_load.elapsed().as_secs_f64();
        width = m.width();
        if key.d_in != key.layers.len() * width {
            return Err(Error(format!("{}: {} inputs for {} layer(s) of a {width}-wide donor ({})", si.key.display(), key.d_in, key.layers.len(),
                                     si.donor.display())));
        }
        if !key.lora.is_empty() {
            let n = key.lora.len();
            let lora: Vec<(usize, Proj, HostLora)> = key.lora.iter().map(|(l, p, h)| (*l, *p, HostLora { a: h.a.clone(), b: h.b.clone(), rank: h.rank, scale: h.scale }))
                .collect();
            let bytes = m.set_lora(lora)?;
            lora_note = Some(format!("donor  : LoRA on {n} projections ({:.0} MB)", bytes as f64 / 1e6));
        }
        let taps: Vec<String> = key.layers.iter().map(|i| tap_name(*i, m.layers())).collect::<Result<_>>()?;
        let t1 = Instant::now();
        at = m.hidden(&ids, &taps, cancel)?;
        st.pass_s = t1.elapsed().as_secs_f64();
        st.card_used = m.card_used();
        Ok(())
    })?;
    if let Some(l) = lora_note {
        say(l);
    }
    say(format!("te     : stand-in {} - {} over {} ({} donor tokens -> {} rows; donor loaded in {:.1} s, its pass {:.2} s)", si.label, key.about,
                si.donor.display(), ids.len(), keep.len(), st.load_s, st.pass_s));
    // the kept rows, the key's layers side by side
    let t = keep.len();
    let mut x = Vec::with_capacity(t * key.d_in);
    for r in &keep {
        for a in &at {
            x.extend_from_slice(&a[r * width..(r + 1) * width]);
        }
    }
    drop(at);
    // the map on the card: [t, d_in] x [TARGET, d_in]^T + b
    let lin = crate::ops::Linear {
        weight: Tensor::from_bytes(dev, DType::F32, &[TARGET, key.d_in], &f32_bytes(&key.w))?,
        bias: Some(Tensor::from_bytes(dev, DType::F32, &[TARGET], &f32_bytes(&key.bias))?),
    };
    let xt = Tensor::from_bytes(dev, DType::F32, &[t, key.d_in], &f32_bytes(&x))?;
    let out = Tensor::new(dev, DType::F32, &[t, TARGET])?;
    lin.forward(&xt, &out)?;
    let mut cond = out.to_f32()?;
    drop((lin, xt, out));
    if let Some(p) = &si.sink {
        if restore_sink(&mut cond, &sink_row(p)?) {
            say("te     : token 0 (weak) takes the 32B's sink row".to_string());
        }
    }
    st.seconds = t0.elapsed().as_secs_f64();
    say(format!("encoded: {t} x {TARGET} by the stand-in in {:.1} s{}", st.seconds,
                st.card_used.map_or(String::new(), |b| format!(", the card at {:.2} GiB after the donor's pass", b as f64 / (1u64 << 30) as f64))));
    Ok((cond, stands, st))
}

/// Token 0 the 32B's sink row when the mapped one is weak (rms under 50): whether it was
pub fn restore_sink(cond: &mut [f32], sink: &[f32]) -> bool {
    if cond.len() < 2 * TARGET || sink.len() != TARGET {
        // the reference restores it only for two rows or more
        return false;
    }
    let rms = (cond[..TARGET].iter().map(|v| v * v).sum::<f32>() / TARGET as f32).sqrt();
    if rms < SINK_RMS {
        cond[..TARGET].copy_from_slice(sink);
        return true;
    }
    false
}

/// The 32B's token-0 row ([5120], key `token0_sink`)
pub fn sink_row(p: &Path) -> Result<Vec<f32>> {
    let ck = Checkpoint::open(p)?;
    let name = if ck.entries.contains_key("token0_sink") { "token0_sink".to_string() } else { ck.entries.keys().next().cloned().unwrap_or_default() };
    let v = f32_of(&ck, &name)?;
    if v.len() != TARGET {
        return Err(Error(format!("{}: {} values; the sink row is {TARGET}", p.display(), v.len())));
    }
    Ok(v)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

// ---- choosing a stand-in: the request's keys, the model's files ---------------------------------------------------

/// The donors this port reads, by the request's `te_donor` (the key files name them so: qwen3.5_0.8b ... qwen3.8_27b)
pub const DONORS: &[&str] = &["0.8b", "2b", "4b", "9b", "27b"];

/// The donors' quantizations a card may list, by the request's `te_quant` (the GGUF's own names, lower case)
pub const QUANTS: &[&str] = &["bf16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m"];

/// The key kinds by the request's `te_key`: `ridge` (one layer, the final norm), `lora` (six taps and a LoRA on the
/// donor), `legacy` (Qwen3.8-27B's first key: one layer, fit to the 9B stand-in's own output - kept for its file, a
/// poor match)
pub const KINDS: &[&str] = &["ridge", "lora", "legacy"];

/// A job key's name for a donor file: `te_donor_9b_q8_0` (the card's role `te-donor-9b-q8_0`)
pub fn donor_key(donor: &str, quant: &str) -> String {
    format!("te_donor_{}_{}", donor.replace('.', "p"), quant)
}

/// A job key's name for a key file: `te_key_9b_lora` (the card's role `te-key-9b-lora`)
pub fn key_key(donor: &str, kind: &str) -> String {
    format!("te_key_{}_{}", donor.replace('.', "p"), kind)
}

/// What a job will encode with: the stand-in asked (one pick), or with `auto` the candidates best first
#[derive(Clone, Debug)]
pub struct Plan {
    pub picks: Vec<StandIn>,
    pub auto: bool,
}

/// A request's choice of encoder (`te_key`, `te_donor`, `te_quant`)
#[derive(Clone, Debug, PartialEq)]
pub enum Choice {
    /// the 32B (the default)
    Native,
    /// a stand-in: donor, quantization, key kind
    StandIn { donor: String, quant: String, kind: String },
    /// the 32B when it fits beside the model, else the best stand-in the model has that does (text-only prompts)
    Auto,
    /// a key file named outright (with `te_donor_file`, or the donor and quantization asked)
    File { key: PathBuf, donor: String, quant: String },
}

/// The request's choice, checked: `te_key` native | ridge | lora | legacy | auto | a key file; `te_donor` one of
/// `DONORS` (default 9b); `te_quant` one of `QUANTS` (default q8_0)
pub fn choice_of(te_key: Option<&str>, te_donor: Option<&str>, te_quant: Option<&str>) -> Result<Choice> {
    let donor = te_donor.unwrap_or("9b").to_ascii_lowercase();
    let quant = te_quant.unwrap_or("q8_0").to_ascii_lowercase();
    if !DONORS.contains(&donor.as_str()) {
        return Err(Error(format!("te_donor {donor:?}: one of {}", DONORS.join(", "))));
    }
    if !QUANTS.contains(&quant.as_str()) {
        return Err(Error(format!("te_quant {quant:?}: one of {}", QUANTS.join(", "))));
    }
    Ok(match te_key.map(str::to_ascii_lowercase).as_deref() {
        None | Some("") | Some("native") | Some("32b") => Choice::Native,
        Some("auto") => Choice::Auto,
        Some(k) if KINDS.contains(&k) => {
            if k == "legacy" && donor != "27b" {
                return Err(Error("te_key legacy: Qwen3.8-27B's first key (te_donor 27b)".into()));
            }
            Choice::StandIn { donor, quant, kind: k.to_string() }
        }
        Some(k) if k.ends_with(".safetensors") => Choice::File { key: PathBuf::from(te_key.unwrap_or_default()), donor, quant },
        Some(k) => return Err(Error(format!("te_key {k:?}: native, ridge, lora, legacy (te_donor 27b), auto, or a key's .safetensors file"))),
    })
}

/// A stand-in's files from the job's keys (the model's files under `donor_key` / `key_key`, `te_sink`, or
/// `te_donor_file` naming the donor outright); an error names the file the model lacks
pub fn standin_files(get: &dyn Fn(&str) -> Option<String>, donor: &str, quant: &str, kind: Option<&str>, key_file: Option<&Path>) -> Result<StandIn> {
    let dfile = get("te_donor_file").or_else(|| get(&donor_key(donor, quant)))
        .ok_or_else(|| Error(format!("te_donor {donor} te_quant {quant}: the model has no such donor file (pull it: its card's role te-donor-{}-{quant})",
                                     donor.replace('.', "p"))))?;
    let key = match (key_file, kind) {
        (Some(k), _) => k.to_path_buf(),
        (None, Some(kind)) => PathBuf::from(get(&key_key(donor, kind)).ok_or_else(|| {
            Error(format!("te_key {kind} for te_donor {donor}: the model has no such key (its card's role te-key-{}-{kind})", donor.replace('.', "p")))
        })?),
        (None, None) => return Err(Error("a stand-in without a key".into())),
    };
    let label = format!("{donor}-{quant} {}", kind.map_or_else(|| key.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), str::to_string));
    Ok(StandIn { donor: PathBuf::from(dfile), key, sink: get("te_sink").map(PathBuf::from), label })
}

/// The stand-ins `auto` tries, best first, by the per-token cosine to the 32B measured on hardac1 (four prompts,
/// docs/ports/h3-platos-key.md): every LoRA key before any ridge key (0.8B's LoRA 0.91 against the best ridge's 0.88);
/// among LoRA keys 9B (0.938) and 27B (0.939, three times the card) before 4B (0.933), 2B (0.926), 0.8B (0.911); among ridge
/// keys 2B and 9B (0.88) before 0.8B and 4B (0.87) and 27B (0.82). Within a donor the finer quantization first - the LoRA
/// keys hold to Q4_K_M (0.001 below Q8_0), bfloat16 equals Q8_0 in twice the card, Q3_K_M last
pub fn auto_order() -> Vec<(&'static str, &'static str, &'static str)> {
    let mut v = Vec::new();
    for (kind, donors) in [("lora", ["9b", "27b", "4b", "2b", "0.8b"]), ("ridge", ["2b", "9b", "0.8b", "4b", "27b"])] {
        for donor in donors {
            for quant in ["q8_0", "q6_k", "q5_k_m", "q4_k_m", "bf16", "q3_k_m"] {
                v.push((donor, quant, kind));
            }
        }
    }
    v
}

/// The card memory a stand-in takes while it encodes, before it runs: the donor's matrices (its file less the token
/// embedding, read a row a token, and the head, not read; a half or bfloat16 matrix is held as float32), the key's map
/// and LoRA in float32, and the pass's work (`WORK`, measured)
pub fn card_bytes(si: &StandIn) -> u64 {
    use nextsycl_gguf::GType;
    let donor = nextsycl_gguf::Gguf::open(&si.donor).ok().map_or(0, |f| {
        f.tensors.iter().filter(|t| t.name != "token_embd.weight" && t.name != "output.weight")
            .map(|t| if matches!(t.ty, GType::F16 | GType::BF16) { 2 * t.bytes } else { t.bytes }).sum::<u64>()
    });
    let key = std::fs::metadata(&si.key).map_or(0, |m| m.len());
    // the key's half R and LoRA as float32 on the card (twice its bytes, at most) and the donor's pass
    donor + 2 * key + WORK
}

/// The donor's pass beside its weights and key: the engine's prompt arena, a session's caches, the runtime's own - the
/// card's peak over that count measured 0.3-0.5 GiB from 0.8B to 27B (B65, docs/ports/h3-platos-key.md)
pub const WORK: u64 = 768 << 20;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_state_indices_name_the_donors_taps() {
        // a 32-layer donor: 33 hidden states, 0 the embeddings, -1 the final norm's output
        assert_eq!(tap_name(0, 32).unwrap(), "inp_embd");
        assert_eq!(tap_name(-1, 32).unwrap(), "result_norm");
        assert_eq!(tap_name(-2, 32).unwrap(), "l_out-30");
        assert_eq!(tap_name(-24, 32).unwrap(), "l_out-8");
        assert_eq!(tap_name(5, 32).unwrap(), "l_out-4");
        assert!(tap_name(-34, 32).is_err());
    }

    #[test]
    fn the_folded_map_is_the_references() {
        // ((x - dm) R) s + tm against W x + b, two inputs, three outputs
        let (d_in, d_t) = (2, 3);
        let r = vec![1.0, 2.0, 3.0, -1.0, 0.5, 4.0];
        let (dm, tm, s) = (vec![0.5, -1.0], vec![10.0, 20.0, 30.0], 2.0);
        let (w, b) = fold(&r, s, &dm, &tm, d_in, d_t);
        let x = [3.0f32, 2.0];
        for n in 0..d_t {
            let want = ((x[0] - dm[0]) * r[n] + (x[1] - dm[1]) * r[d_t + n]) * s + tm[n];
            let got = b[n] + x[0] * w[n * d_in] + x[1] * w[n * d_in + 1];
            assert!((want - got).abs() < 1e-4, "{n}: {want} {got}");
        }
    }

    #[test]
    fn the_sink_takes_a_weak_token_0_only() {
        let sink = vec![224.0; TARGET];
        let mut weak = vec![1.0; 3 * TARGET];
        assert!(restore_sink(&mut weak, &sink));
        assert_eq!(weak[0], 224.0);
        assert_eq!(weak[TARGET], 1.0);
        let mut strong = vec![100.0; 2 * TARGET];
        assert!(!restore_sink(&mut strong, &sink));
        // one row: left alone, as the reference does
        let mut one = vec![1.0; TARGET];
        assert!(!restore_sink(&mut one, &sink));
    }

    #[test]
    fn a_request_names_an_encoder() {
        assert_eq!(choice_of(None, None, None).unwrap(), Choice::Native);
        assert_eq!(choice_of(Some("native"), Some("0.8b"), None).unwrap(), Choice::Native);
        assert_eq!(choice_of(Some("auto"), None, None).unwrap(), Choice::Auto);
        assert_eq!(choice_of(Some("lora"), None, None).unwrap(), Choice::StandIn { donor: "9b".into(), quant: "q8_0".into(), kind: "lora".into() });
        assert_eq!(choice_of(Some("ridge"), Some("0.8B"), Some("Q4_K_M")).unwrap(),
                   Choice::StandIn { donor: "0.8b".into(), quant: "q4_k_m".into(), kind: "ridge".into() });
        assert!(choice_of(Some("lora"), Some("7b"), None).is_err());
        assert!(choice_of(Some("lora"), None, Some("q2_k")).is_err());
        assert!(choice_of(Some("legacy"), Some("9b"), None).is_err());
        assert!(choice_of(Some("legacy"), Some("27b"), None).is_ok());
        assert!(choice_of(Some("bogus"), None, None).is_err());
        assert!(matches!(choice_of(Some("/k/my.safetensors"), None, None).unwrap(), Choice::File { .. }));
    }

    #[test]
    fn job_keys_match_the_cards_roles() {
        // a card's role te-donor-0p8b-q8_0 reaches the job as te_donor_0p8b_q8_0 (video/h3 with_files)
        assert_eq!(donor_key("0.8b", "q8_0"), "te_donor_0p8b_q8_0");
        assert_eq!(key_key("9b", "lora"), "te_key_9b_lora");
        let get = |k: &str| match k {
            "te_donor_9b_q8_0" => Some("/m/d.gguf".to_string()),
            "te_key_9b_lora" => Some("/m/k.safetensors".to_string()),
            "te_sink" => Some("/m/s.safetensors".to_string()),
            _ => None,
        };
        let s = standin_files(&get, "9b", "q8_0", Some("lora"), None).unwrap();
        assert_eq!((s.donor.to_str(), s.key.to_str(), s.label.as_str()), (Some("/m/d.gguf"), Some("/m/k.safetensors"), "9b-q8_0 lora"));
        assert!(standin_files(&get, "9b", "q4_k_m", Some("lora"), None).unwrap_err().0.contains("te-donor-9b-q4_k_m"));
        assert!(standin_files(&get, "9b", "q8_0", Some("ridge"), None).unwrap_err().0.contains("te-key-9b-ridge"));
    }

    #[test]
    fn auto_tries_lora_keys_first_then_by_measured_cosine() {
        let o = auto_order();
        assert_eq!(o[0], ("9b", "q8_0", "lora"));
        assert!(o.iter().position(|x| *x == ("0.8b", "q4_k_m", "lora")) < o.iter().position(|x| *x == ("2b", "q8_0", "ridge")));
        assert!(o.iter().position(|x| *x == ("9b", "q8_0", "lora")) < o.iter().position(|x| *x == ("9b", "q8_0", "ridge")));
        assert!(o.iter().position(|x| *x == ("9b", "q4_k_m", "lora")) < o.iter().position(|x| *x == ("4b", "q8_0", "lora")));
    }
}
