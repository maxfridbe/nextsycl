//! Libra-TTS (Ekam/Libra-TTS, Apache-2.0) on Intel Arc: Qwen3-TTS-12Hz-1.7B-CustomVoice distilled to 0.3B - eight
//! voices, sixteen languages, twelve speaking styles read slower or faster, inline vocal tags - on the same 12 Hz
//! codec as Qwen3-TTS (its decoder: nextsycl-codec12hz, the speech tokenizer's own weights - Libra's codec.safetensors
//! is that decoder relaid, head float32 and body float16).
//!
//! ```text
//!   text -> the front end (front.rs: utterances of <= 20 s, English hints from the lexicon, Chinese rare tokens split)
//!   each utterance -> the prompt: [style] <|im_start|>assistant\n, six control positions (think, think_bos, the
//!      language, think_eos, the voice's codec row, pad - under tts_pad x5, tts_bos), the text + tts_eos (codec pad),
//!      tts_pad + codec bos; each row its text channel (text_emb A . B, fc1, SiLU, fc2) plus its codec channel
//!   -> the talker (14 low-rank layers, model.rs) draws a frame's first code, its predictor the other fifteen, the
//!      frame fed back with tts_pad's row; libra_tts' seeded Gumbel draws (draw.rs: the reference's codes for a seed)
//!   -> the codec's decoder; the run-on silence cut (end_run_on); utterances joined by 0.3 s
//! ```
//!
//! A voice is a row of codec_emb.W (ids 3062-3071). A cloned voice puts another row there: the x-vector of a
//! recording from Qwen3-TTS Base's speaker encoder (the card's `speaker` file: the Base checkpoint, only its
//! speaker_encoder tensors read), or a saved voice's enrolled row (`enrolled`, a [2048] .npy:
//! enrol.rs fits it on the GPU to the voice's recording through the frozen model, as reference/libratts/enroll.py). `check` compares the
//! stages with reference/libratts/ref.py's dumps (libra_tts' own code, float32 on the CPU).

pub mod check;
pub mod draw;
pub mod enrol;
pub mod front;
pub mod model;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nextsycl_audio::{At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, LoadOptions, ModelFiles, Result, Speech, Step};
use nextsycl_codec12hz::{Codec, Encoder};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_tok::Tokenizer;
use unicode_normalization::UnicodeNormalization;

use crate::codec;
use crate::ops::{Ops, Shards};
use crate::speaker::Speaker;
use draw::Sampling;
use front::Front;
use model::{Model, Session};

pub const ARCH: &str = "libra-tts";
/// its files by role; `speaker` (Qwen3-TTS Base's model.safetensors, for cloning from a recording) is optional
pub const ROLES: &[&str] = &["model", "config", "tokenizer", "lexicon", "acronyms", "zh-rare", "codec"];
pub const FPS: f32 = 12.5;
/// silence between utterances (api.py's gap)
const GAP_S: f32 = 0.3;

/// The inline vocal tags the model was trained on (config.json's `tags`), kept as written by the server's speech text
/// pass (the card's annotations' `keep`)
pub const TAGS: &[&str] = &["<laugh>", "<chuckle>", "<giggle>", "<snicker>", "<sigh>", "<gasp>", "<breath>", "<heavy breath>", "<exhales>", "<phew>", "<short pause>", "<long pause>", "<cough>", "<throat-clearing>", "<sneeze>", "<yawn>", "<sob>", "<cry>", "<whimper>", "<groan>", "<tsk>", "<shout>"];

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "greedy", env: "NS_LIBRA_GREEDY", value: "0|1", help: "always the most likely code (top-k 1, no repetition penalty): a deterministic read",
                   at: At::Request },
    EngineOption { name: "temperature", env: "NS_LIBRA_TEMPERATURE", value: "0.5", help: "the sampling temperature (both the first and the residual codes)", at: At::Request },
    EngineOption { name: "top-k", env: "NS_LIBRA_TOP_K", value: "50", help: "the first code's top-k", at: At::Request },
    EngineOption { name: "pace", env: "NS_LIBRA_PACE", value: "slow|fast", help: "with a style (instructions): read it slower or faster", at: At::Request },
    EngineOption { name: "enrolled", env: "NS_LIBRA_ENROLLED", value: "FILE.npy",
                   help: "a saved voice's enrolled voice row [2048] (nextsycl audio voice enroll NAME --arch libra-tts) in the voice's place", at: At::Both },
    EngineOption { name: "in-context", env: "NS_LIBRA_IN_CONTEXT", value: "0|1",
                   help: "a recording with its transcript: its codec frames ahead of the new ones, the model continuing them (default 1 for an enrolled saved voice, else 0)",
                   at: At::Request },
    EngineOption { name: "clone-scale", env: "NS_LIBRA_CLONE_SCALE", value: "1.0",
                   help: "a recording's x-vector scaled by this before it takes the voice's place (1: as the speaker encoder makes it)", at: At::Request },
];

pub fn kind() -> AudioKind {
    AudioKind { archs: &[ARCH], name: "Libra-TTS 0.3B (speech: 8 voices, 16 languages, 12 styles; distilled Qwen3-TTS on its 12 Hz codec)", roles: ROLES, load,
                options: OPTIONS }
}

fn load(files: &ModelFiles, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>> {
    let gpu = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    Ok(Box::new(Libra::load(files, gpu, o, log)?))
}

/// A language of config.json
#[derive(Clone, Debug)]
pub struct Language {
    pub name: String,
    pub id: i32,
    pub chars_per_second: f32,
}

/// config.json
#[derive(Clone, Debug)]
pub struct Config {
    pub max_frames: usize,
    pub groups: usize,
    pub im_start: u32,
    pub tts_pad: u32,
    pub tts_bos: u32,
    pub tts_eos: u32,
    pub pad: i32,
    pub bos: i32,
    pub eos: i32,
    pub think: i32,
    pub think_bos: i32,
    pub think_eos: i32,
    pub suppressed: (usize, usize),
    pub sampling: Sampling,
    /// by code ("en")
    pub languages: BTreeMap<String, Language>,
    /// by name, in the file's order
    pub voices: Vec<(String, i32)>,
    pub default_voice: String,
    /// name -> its trained phrasings (a name says the first)
    pub styles: Vec<(String, Vec<String>)>,
    pub paces: BTreeMap<String, String>,
    pub tags: Vec<String>,
}

impl Config {
    pub fn read(p: &Path) -> Result<Config> {
        let c: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).map_err(|e| Error(format!("{}: {e}", p.display())))?)
            .map_err(|e| Error(format!("{}: {e}", p.display())))?;
        if c["model_type"] != "libra-tts" {
            return Err(Error(format!("{}: not Libra-TTS's config (model_type {})", p.display(), c["model_type"])));
        }
        let int = |v: &serde_json::Value, k: &str| v[k].as_i64().ok_or_else(|| Error(format!("{}: no {k}", p.display())));
        let (t, ci, s) = (&c["tokens"], &c["codec_ids"], &c["sampling"]);
        let f = |k: &str| s[k].as_f64().map(|x| x as f32).ok_or_else(|| Error(format!("{}: no sampling.{k}", p.display())));
        let sup = c["suppressed_code0"].as_array().filter(|a| a.len() == 2).ok_or_else(|| Error(format!("{}: suppressed_code0", p.display())))?;
        let languages = c["languages"].as_object().into_iter().flatten().filter_map(|(k, v)| {
            Some((k.clone(), Language { name: v["name"].as_str()?.to_string(), id: v["id"].as_i64()? as i32, chars_per_second: v["chars_per_second"].as_f64()? as f32 }))
        }).collect();
        Ok(Config {
            max_frames: int(&c, "max_frames")? as usize,
            groups: int(&c, "num_code_groups")? as usize,
            im_start: int(t, "im_start")? as u32,
            tts_pad: int(t, "tts_pad")? as u32,
            tts_bos: int(t, "tts_bos")? as u32,
            tts_eos: int(t, "tts_eos")? as u32,
            pad: int(ci, "pad")? as i32,
            bos: int(ci, "bos")? as i32,
            eos: int(ci, "eos")? as i32,
            think: int(ci, "think")? as i32,
            think_bos: int(ci, "think_bos")? as i32,
            think_eos: int(ci, "think_eos")? as i32,
            suppressed: (sup[0].as_u64().unwrap_or(0) as usize, sup[1].as_u64().unwrap_or(0) as usize),
            sampling: Sampling {
                temperature: f("temperature")?,
                top_k: int(s, "top_k")? as usize,
                repetition_penalty: f("repetition_penalty")?,
                min_new_frames: int(s, "min_new_frames")? as usize,
                sub_temperature: f("sub_temperature")?,
                sub_top_k: int(s, "sub_top_k")? as usize,
            },
            languages,
            voices: c["voices"].as_array().into_iter().flatten().filter_map(|v| Some((v["name"].as_str()?.to_string(), v["id"].as_i64()? as i32))).collect(),
            default_voice: c["default_voice"].as_str().unwrap_or("nina").to_string(),
            styles: c["styles"].as_object().into_iter().flatten()
                .map(|(k, v)| (k.clone(), v.as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)).collect())).collect(),
            paces: c["paces"].as_object().into_iter().flatten().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect(),
            tags: c["tags"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        })
    }

    /// A language by its code or name ("en", "English"); None or "auto": each sentence by its script
    pub fn language(&self, l: Option<&str>) -> Result<Option<String>> {
        let Some(l) = l.map(|x| x.trim().to_lowercase()).filter(|x| !x.is_empty() && x != "auto") else { return Ok(None) };
        if self.languages.contains_key(&l) {
            return Ok(Some(l));
        }
        self.languages.iter().find(|(_, v)| v.name == l).map(|(k, _)| Some(k.clone())).ok_or_else(|| {
            Error(format!("language {l:?}: one of {} (or auto)", self.languages.keys().cloned().collect::<Vec<_>>().join(", ")))
        })
    }

    /// The instruction the model was trained on (Config.style_text): a style's name ("warm") says its first phrasing,
    /// a phrasing ("soft and kind") itself, with a pace ("slow" / "fast") ", slowly"
    pub fn style_text(&self, style: Option<&str>, pace: Option<&str>) -> Result<Option<String>> {
        let Some(style) = style.map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty()) else {
            return match pace {
                Some(_) => Err(Error("pace: with a style (instructions: warm, calm ...)".into())),
                None => Ok(None),
            };
        };
        let mut s = match self.styles.iter().find(|(n, _)| *n == style) {
            Some((_, ph)) => ph.first().cloned().unwrap_or(style),
            None if self.styles.iter().any(|(_, ph)| ph.contains(&style)) => style,
            None => return Err(Error(format!("instructions {style:?}: a style - one of {} (or one of their phrasings)",
                                              self.styles.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", ")))),
        };
        if let Some(p) = pace {
            let w = self.paces.get(p).ok_or_else(|| Error(format!("pace {p:?}: one of {}", self.paces.keys().cloned().collect::<Vec<_>>().join(", "))))?;
            s = format!("{s}, {w}");
        }
        Ok(Some(s))
    }

    pub fn voice_id(&self, v: &str) -> Result<i32> {
        let v = v.trim().to_lowercase();
        self.voices.iter().find(|(n, _)| *n == v).map(|(_, i)| *i).ok_or_else(|| {
            Error(format!("voice {v:?}: one of {}", self.voices.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(", ")))
        })
    }
}

/// Whose voice: a built-in one (its codec id), or a row in its place (a clone, an enrolled voice)
#[derive(Clone, Debug)]
pub enum Voice {
    Builtin(i32),
    Row(Vec<f32>),
}

/// One utterance's prompt, both channels (prompt.py's build_prompt): text ids, and codec ids where the codec channel
/// is on (None: the text alone; Some(-1): the voice's slot)
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub text: Vec<u32>,
    pub codec: Vec<Option<i32>>,
}

/// The voice slot's mark in a layout
pub(crate) const VOICE_SLOT: i32 = -1;

/// build_prompt: `ids` the template's (`<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`), `style`
/// the instruction's (`<|im_start|>user\n{style}<|im_end|>\n`)
pub fn layout(c: &Config, ids: &[u32], lang: i32, style: &[u32]) -> Result<Layout> {
    if ids.len() < 8 || ids[0] != c.im_start {
        return Err(Error("the text made no tokens".into()));
    }
    let role: Vec<u32> = style.iter().chain(&ids[..3]).copied().collect();
    let body = &ids[3..ids.len() - 5];
    let codec_ctrl = [c.think, c.think_bos, lang, c.think_eos, VOICE_SLOT, c.pad];
    let mut text = role.clone();
    text.extend(std::iter::repeat_n(c.tts_pad, codec_ctrl.len() - 1));
    text.push(c.tts_bos);
    text.extend_from_slice(body);
    text.extend([c.tts_eos, c.tts_pad]);
    let mut codec: Vec<Option<i32>> = vec![None; role.len()];
    codec.extend(codec_ctrl.iter().map(|x| Some(*x)));
    codec.extend(std::iter::repeat_n(Some(c.pad), body.len() + 1));
    codec.push(Some(c.bos));
    Ok(Layout { text, codec })
}

/// The template's ids of an utterance (`<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`, NFC first
/// as the tokenizer's normalizer; Chinese's rare tokens split)
pub fn template_ids(tok: &Tokenizer, front: &Front, utterance: &str, lang: &str) -> Vec<u32> {
    let t = format!("<|im_start|>assistant\n{utterance}<|im_end|>\n<|im_start|>assistant\n").nfc().collect::<String>();
    let ids = tok.encode(&t);
    if lang != "zh" {
        return ids;
    }
    front.split_rare(ids, &|t| tok.decode(&[t]), &|s| tok.encode_ordinary(s))
}

/// What a request asks for, resolved
#[derive(Clone, Debug)]
pub struct Spec {
    /// (language code, utterance as the model reads it)
    pub utterances: Vec<(String, String)>,
    pub style: Option<String>,
    pub voice: Voice,
    pub sampling: Sampling,
    /// in context: a recording's transcript and its codec frames, ahead of each utterance's text and frames
    pub prefix: Option<(String, Vec<Vec<i32>>)>,
}

/// Handed the samples as they are made (a streamed answer)
type Samples<'a> = Option<&'a mut dyn FnMut(&[f32]) -> Result<()>>;

pub struct Libra {
    pub ops: Ops,
    pub nsd: Nsd,
    pub tok: Tokenizer,
    pub conf: Config,
    pub model: Model,
    pub codec: Codec,
    pub front: Front,
    pub speaker: Option<Speaker>,
    /// the codec's encoder (an in-context clone's recording to codes)
    pub encoder: Encoder,
    pub weights: Shards,
    loaded: Instant,
    load_s: f64,
}

fn role(files: &ModelFiles, r: &str) -> Result<PathBuf> {
    files.get(r).cloned().ok_or_else(|| Error(format!("{ARCH}: no {r} file")))
}

fn given<'a>(req: &'a AudioRequest, name: &str) -> Option<&'a str> {
    req.extra.get(name).map(String::as_str)
}

/// A .npy of float32 [n] (an enrolled voice row)
pub fn read_row(p: &Path) -> Result<Vec<f32>> {
    let (shape, v) = crate::check::read_npy(p)?;
    if shape.iter().product::<usize>() != v.len() || v.is_empty() {
        return Err(Error(format!("{}: an empty or odd array", p.display())));
    }
    Ok(v.into_iter().map(|x| x as f32).collect())
}

/// Cloning (a recording's x-vector, a saved voice's enrolled row, a recording in context) is off by default: NS_LIBRA_CLONING=1
pub fn cloning() -> bool {
    std::env::var("NS_LIBRA_CLONING").is_ok_and(|v| v == "1")
}

impl Libra {
    pub fn load(files: &ModelFiles, gpu: &Arc<Gpu>, _o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Libra> {
        let t0 = Instant::now();
        nextsycl_core::use_kind("audio");
        let (model, codec_p) = (role(files, "model")?, role(files, "codec")?);
        let conf = Config::read(&role(files, "config")?)?;
        let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        // the bf16 file less its text embedding's A (left on disk) and with the residual tables made (126 MiB), half on
        // the GPU; the codec in float32; 1.5 GiB free
        let need = size(&model).saturating_sub(151_936 * 256 * 2) + (130u64 << 20) + size(&codec_p) + (2u64 << 30);
        let (total, free) = gpu.memory()?;
        let free = free.unwrap_or(total);
        if need > free {
            return Err(Error(format!("{ARCH} needs about {:.1} GiB on {}; {:.1} GiB are free", need as f64 / (1u64 << 30) as f64, gpu.name,
                                     free as f64 / (1u64 << 30) as f64)));
        }
        let ops = Ops::new(gpu)?;
        let nsd = Nsd::new(gpu)?;
        let tok = Tokenizer::from_hf_json(&role(files, "tokenizer")?).map_err(Error)?;
        if tok.id("<|im_start|>") != Some(conf.im_start) {
            return Err(Error("the tokenizer is not Libra's (no <|im_start|> at its id)".into()));
        }
        let front = Front::load(&role(files, "lexicon")?, &role(files, "acronyms")?, &role(files, "zh-rare")?)?;
        let weights = Shards::open(&[model])?;
        let model = Model::load(&ops, &nsd, &weights, conf.groups, log)?;
        let speaker = match files.get("speaker") {
            Some(p) => {
                let s = Speaker::load(&Shards::open(std::slice::from_ref(p))?, gpu, log)?;
                log(format!("{ARCH}: cloning from a recording by Qwen3-TTS Base's speaker encoder ({})", p.display()));
                Some(s)
            }
            None => None,
        };
        let codec_f = codec::Weights::open(&codec_p)?;
        let codec = Codec::load(gpu, &codec_f)?;
        let encoder = Encoder::load(gpu, &codec_f)?;
        let tw = Instant::now();
        codec.decode_bucketed(&nsd, &[vec![0; 16]])?;
        codec.decode_bucketed(&nsd, &vec![vec![0; 16]; 60])?;
        log(format!("{ARCH}: the codec's short chunks made ready in {:.1} s", tw.elapsed().as_secs_f64()));
        gpu.sync()?;
        let load_s = t0.elapsed().as_secs_f64();
        log(format!("{ARCH} on {} in {load_s:.1} s", gpu.name));
        Ok(Libra { ops, nsd, tok, conf, model, codec, front, speaker, encoder, weights, loaded: Instant::now(), load_s })
    }

    /// The template's ids of an utterance (NFC first, as the tokenizer's normalizer)
    pub fn ids(&self, utterance: &str, lang: &str) -> Vec<u32> {
        template_ids(&self.tok, &self.front, utterance, lang)
    }

    /// The style instruction's ids
    pub fn style_ids(&self, style: &str) -> Vec<u32> {
        self.tok.encode(&format!("<|im_start|>user\n{style}<|im_end|>\n").nfc().collect::<String>())
    }

    /// The request resolved: its utterances, style, voice and draws
    pub fn spec(&self, req: &AudioRequest) -> Result<Spec> {
        let c = &self.conf;
        if req.prompt.trim().is_empty() {
            return Err(Error("the text is empty".into()));
        }
        let style = c.style_text(req.instructions.as_deref(), given(req, "pace"))?;
        // cloning is off unless NS_LIBRA_CLONING=1 (the user's decision 2026-12-04: below Qwen3-TTS Base in likeness, and in
        // context it reads the recording's transcript aloud - docs/ports/libra-tts.md); the built-in voices only
        if !cloning() && (req.reference.is_some() || given(req, "enrolled").is_some()) {
            return Err(Error("Libra-TTS speaks its built-in voices only: cloning (a recording, a saved voice) is off (NS_LIBRA_CLONING=1 turns it on); \
                              clone with qwen3-tts-base".into()));
        }
        // in context by default for an enrolled voice whose recording and transcript come along (a saved voice)
        let said = req.reference.as_ref().is_some_and(|r| r.text.as_deref().is_some_and(|t| !t.trim().is_empty()));
        let in_context = match given(req, "in-context") {
            Some(v) => v == "1",
            None => said && given(req, "enrolled").is_some(),
        };
        let prefix = match (&req.reference, in_context) {
            (Some(r), true) => {
                let text = r.text.clone().filter(|t| !t.trim().is_empty()).ok_or_else(|| Error("in-context: the recording's transcript (ref_text)".into()))?;
                let wav = crate::speaker::resample(&r.samples, r.rate);
                Some((text, self.encoder.encode(&self.nsd, &wav)?))
            }
            (None, true) => return Err(Error("in-context: a recording (ref_audio) and its transcript".into())),
            _ => None,
        };
        let voice = if let Some(p) = given(req, "enrolled") {
            Voice::Row(read_row(Path::new(p))?)
        } else if let Some(r) = req.reference.as_ref().filter(|_| prefix.is_none() || self.speaker.is_some()) {
            let sp = self.speaker.as_ref().ok_or_else(|| {
                Error("reference: this model clones from a recording only with Qwen3-TTS Base's speaker encoder (the card's speaker file)".into())
            })?;
            let mut x = sp.embed(&crate::speaker::resample(&r.samples, r.rate))?;
            if let Some(s) = given(req, "clone-scale") {
                let s: f32 = s.parse().map_err(|_| Error(format!("clone-scale: {s}?")))?;
                x.iter_mut().for_each(|v| *v *= s);
            }
            Voice::Row(x)
        } else {
            Voice::Builtin(c.voice_id(req.voice.as_deref().filter(|v| !v.is_empty()).unwrap_or(&c.default_voice))?)
        };
        if let Voice::Row(r) = &voice {
            if r.len() != self.model.lm.hidden {
                return Err(Error(format!("a voice row of {}; the talker takes {}", r.len(), self.model.lm.hidden)));
            }
        }
        let runs = match c.language(req.language.as_deref())? {
            Some(l) => vec![(l, req.prompt.clone())],
            None => front::language_runs(&req.prompt),
        };
        let mut utterances = Vec::new();
        for (l, t) in runs {
            let lang = c.languages.get(&l).ok_or_else(|| Error(format!("language {l}: not in the model's config")))?;
            for u in self.front.utterances(&t, &l, lang.chars_per_second) {
                utterances.push((l.clone(), u));
            }
        }
        if utterances.is_empty() {
            return Err(Error("the text made no utterances".into()));
        }
        let mut s = if given(req, "greedy") == Some("1") { Sampling::GREEDY } else { c.sampling };
        if let Some(v) = given(req, "temperature") {
            let t: f32 = v.parse().map_err(|_| Error(format!("temperature: {v}?")))?;
            if t <= 0.0 {
                return Err(Error("temperature: above 0 (greedy: the most likely code)".into()));
            }
            s.temperature = t;
            s.sub_temperature = t;
        }
        if let Some(v) = given(req, "top-k") {
            s.top_k = v.parse().map_err(|_| Error(format!("top-k: {v}?")))?;
        }
        Ok(Spec { utterances, style, voice, sampling: s, prefix })
    }

    /// An utterance's prompt rows [P, hidden] (built on the GPU, read back) for `voice`
    pub fn rows(&self, s: &Session, lay: &Layout, voice: &Voice) -> Result<Vec<f32>> {
        let h = self.model.lm.hidden;
        let mut rows = self.model.text(&self.ops, &self.nsd, s, &self.weights, &lay.text)?;
        let mut cache: BTreeMap<i32, Vec<f32>> = BTreeMap::new();
        for (i, c) in lay.codec.iter().enumerate() {
            let Some(c) = c else { continue };
            let id = match (*c, voice) {
                (VOICE_SLOT, Voice::Row(r)) => {
                    rows[i * h..(i + 1) * h].iter_mut().zip(r).for_each(|(a, b)| *a += b);
                    continue;
                }
                (VOICE_SLOT, Voice::Builtin(v)) => *v,
                (id, _) => id,
            };
            if let std::collections::btree_map::Entry::Vacant(e) = cache.entry(id) {
                let r = self.model.codec_sum(&self.ops, s, &[self.model.index(0, id)])?;
                e.insert(r);
            }
            rows[i * h..(i + 1) * h].iter_mut().zip(&cache[&id]).for_each(|(a, b)| *a += b);
        }
        Ok(rows)
    }

    /// Frames as the talker reads them after the prompt: each its 16 codes' embeddings summed, plus tts_pad's row
    pub fn frame_rows(&self, s: &Session, frames: &[Vec<i32>]) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let pad = self.model.text(&self.ops, &self.nsd, s, &self.weights, &[self.conf.tts_pad])?;
        let mut out = Vec::with_capacity(frames.len() * pad.len());
        for f in frames {
            let idx: Vec<i32> = f.iter().enumerate().map(|(g, c)| self.model.index(g, *c)).collect();
            let mut r = self.model.codec_sum(&self.ops, s, &idx)?;
            r.iter_mut().zip(&pad).for_each(|(a, b)| *a += b);
            out.extend(r);
        }
        Ok(out)
    }

    /// An utterance's layout
    pub fn layout_of(&self, lang: &str, utterance: &str, style: Option<&str>) -> Result<Layout> {
        let l = self.conf.languages.get(lang).ok_or_else(|| Error(format!("language {lang}?")))?;
        let style_ids = style.map(|s| self.style_ids(s)).unwrap_or_default();
        layout(&self.conf, &self.ids(utterance, lang), l.id, &style_ids)
    }

    /// One utterance's frames [T][16]: from its prompt rows, up to `cap`, drawn with `seed` (or `force`d: a check's
    /// codes taken in turn, `misses` counting the frames whose first / other codes the model's own draw would not be).
    /// `keep`: the prompt's last hidden state and first logits
    #[allow(clippy::too_many_arguments)]
    pub fn frames(&self, rows: &[f32], s: &Session, cap: usize, seed: u32, smp: &Sampling, force: Option<&[Vec<i32>]>, misses: &mut [usize; 2],
                  keep: Option<&mut Vec<Vec<f32>>>, progress: &mut dyn FnMut(usize) -> Result<()>) -> Result<Vec<Vec<i32>>> {
        let (ops, nsd, m) = (&self.ops, &self.nsd, &self.model);
        let h = m.lm.hidden;
        let p = rows.len() / h;
        m.prefill(ops, nsd, s, rows)?;
        if let Some(k) = keep {
            k.push(m.hidden(s)?);
            k.push(m.logits0(ops, s)?);
        }
        let pad = DevBuf::from_f32(&ops.gpu, &m.text(ops, nsd, s, &self.weights, &[self.conf.tts_pad])?)?;
        let eos = self.conf.eos as usize;
        let mut seen = vec![false; m.vocab];
        let mut out: Vec<Vec<i32>> = Vec::new();
        for f in 0..cap {
            let forced = force.map(|fc| fc.get(f).cloned());
            if let Some(None) = forced {
                break;
            }
            let forced = forced.flatten();
            let mut l0 = m.logits0(ops, s)?;
            draw::first_code(&mut l0, &seen, f, smp, eos, self.conf.suppressed);
            let c0 = match &forced {
                Some(fc) => {
                    if draw::sample(&l0, seed, f as u32, 0) as i32 != fc[0] {
                        misses[0] += 1;
                    }
                    fc[0] as usize
                }
                None => draw::sample(&l0, seed, f as u32, 0),
            };
            if c0 == eos {
                break;
            }
            seen[c0] = true;
            let mut codes = vec![c0 as i32];
            m.predictor_start(ops, nsd, s, c0 as i32)?;
            for g in 1..m.groups {
                let mut lg = m.predictor_logits(ops, s, g, if g == 1 { 1 } else { 0 })?;
                draw::residual_code(&mut lg, smp);
                let c = match &forced {
                    Some(fc) => {
                        if draw::sample(&lg, seed, f as u32, g as u32) as i32 != fc[g] {
                            misses[1] += 1;
                        }
                        fc[g]
                    }
                    None => draw::sample(&lg, seed, f as u32, g as u32) as i32,
                };
                codes.push(c);
                if g + 1 < m.groups {
                    m.predictor_feed(ops, nsd, s, g, c)?;
                }
            }
            out.push(codes);
            progress(out.len())?;
            if f + 1 < cap {
                m.step(ops, nsd, s, &out[f], pad.fp(), p + f)?;
            }
        }
        ops.gpu.sync()?;
        Ok(out)
    }

    /// A request's speech; with `chunk`, each utterance handed out as it is made
    fn make(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>, mut chunk: Samples)
            -> Result<Audio> {
        let t0 = Instant::now();
        let sp = self.spec(req)?;
        let limit = req.seconds.unwrap_or(self.defaults().seconds);
        if limit <= 0.0 {
            return Err(Error(format!("{limit} s: a length above zero")));
        }
        let mut budget = ((limit * FPS) as usize).max(1);
        progress(Step { phase: "prompt", at: 0, of: sp.utterances.len() as u32, seconds: 0.0 })?;
        let gap = vec![0f32; (GAP_S * codec::RATE as f32) as usize];
        let mut samples: Vec<f32> = Vec::new();
        let n = sp.utterances.len();
        for (i, (lang, u)) in sp.utterances.iter().enumerate() {
            if budget == 0 {
                break;
            }
            let said = match &sp.prefix {
                Some((t, _)) => format!("{} {u}", t.trim()),
                None => u.clone(),
            };
            let lay = self.layout_of(lang, &said, sp.style.as_deref())?;
            let lead: &[Vec<i32>] = sp.prefix.as_ref().map_or(&[], |p| &p.1);
            let cps = self.conf.languages[lang].chars_per_second;
            let est = u.chars().count() as f32 / cps * FPS;
            let cap = self.conf.max_frames.min((est * 2.5) as usize + 75).min(budget);
            let s = self.model.session(&self.ops, lay.text.len() + lead.len(), cap)?;
            let mut rows = self.rows(&s, &lay, &sp.voice)?;
            rows.extend(self.frame_rows(&s, lead)?);
            let total = budget;
            let codes = self.frames(&rows, &s, cap, draw::utterance_seed(req.seed, i), &sp.sampling, None, &mut [0, 0], None, &mut |at| {
                progress(Step { phase: "tokens", at: at as u32, of: total as u32, seconds: t0.elapsed().as_secs_f64() })
            })?;
            budget = budget.saturating_sub(codes.len());
            progress(Step { phase: "decode", at: i as u32, of: n as u32, seconds: t0.elapsed().as_secs_f64() })?;
            let wav = match (codes.is_empty(), lead.is_empty()) {
                (true, _) => Vec::new(),
                (false, true) => self.codec.decode_bucketed(&self.nsd, &codes)?,
                (false, false) => {
                    let all: Vec<Vec<i32>> = lead.iter().chain(&codes).cloned().collect();
                    self.codec.decode_from(&self.nsd, &all, lead.len())?
                }
            };
            let mut part: Vec<f32> = Vec::new();
            if i > 0 {
                part.extend_from_slice(&gap);
            }
            part.extend_from_slice(front::end_run_on(&wav, est, codec::RATE, FPS));
            if let Some(out) = chunk.as_deref_mut() {
                out(&part)?;
            }
            samples.extend(part);
        }
        progress(Step { phase: "decode", at: n as u32, of: n as u32, seconds: t0.elapsed().as_secs_f64() })?;
        if samples.is_empty() {
            return Err(Error("the model ended the speech before its first frame".into()));
        }
        Ok(Audio { rate: codec::RATE, channels: 1, samples })
    }
}

impl AudioEngine for Libra {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn defaults(&self) -> Defaults {
        Defaults { seconds: 600.0, max_seconds: 3600.0, steps: 0, cfg: 1.0, rate: codec::RATE }
    }
    fn speech(&self) -> Option<Speech> {
        Some(Speech {
            voices: self.conf.voices.iter().map(|(n, _)| n.clone()).collect(),
            languages: self.conf.languages.keys().cloned().collect(),
            instructions: true,
            design: false,
            clone: cloning() && self.speaker.is_some(),
            clone_needs_text: false,
            // a transcript with the recording: its frames in context (by default with an enrolled saved voice)
            clone_takes_text: true,
            direction: self.speaker.is_some(),
            events: self.conf.tags.clone(),
            requires: None,
            enrolled: cloning(),
            speakers: 1,
        })
    }
    fn markup(&self) -> Vec<String> {
        // the vocal tags reach the model as written (the server's normalisation would make "<laugh>" a pause and a word)
        TAGS.iter().map(|t| t.to_string()).collect()
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        self.make(req, progress, None)
    }
    fn streams(&self) -> bool {
        true
    }
    fn generate_streamed(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>, chunk: &mut dyn FnMut(&[f32]) -> Result<()>)
                         -> Result<Audio> {
        self.make(req, progress, Some(chunk))
    }
    fn report(&self) -> Vec<String> {
        vec![format!("{ARCH} on {} ({:.0} MiB of weights, loaded {:.0} s ago)", self.ops.gpu.name, self.model.bytes as f64 / (1u64 << 20) as f64,
                     self.loaded.elapsed().as_secs_f64())]
    }
}

/// The checkpoint's directory as downloaded (Ekam/Libra-TTS): its files by role; the codec from it unless
/// `codec.safetensors` is Libra's relaid copy (it is: the 12 Hz speech tokenizer's model.safetensors is read instead,
/// beside it as `speech_tokenizer/model.safetensors` or named by NS_LIBRA_CODEC)
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let mut f = ModelFiles::new();
    for (role, name) in [("model", "model.safetensors"), ("config", "config.json"), ("tokenizer", "tokenizer.json"), ("lexicon", "frontend/en_lexicon.tsv"),
                         ("acronyms", "frontend/en_acronyms.txt"), ("zh-rare", "frontend/zh_rare_tokens.json")] {
        let p = dir.join(name);
        if !p.exists() {
            return Err(Error(format!("{}: no {name}", dir.display())));
        }
        f.insert(role.into(), p);
    }
    let codec = std::env::var("NS_LIBRA_CODEC").map(PathBuf::from).unwrap_or_else(|_| dir.join("speech_tokenizer/model.safetensors"));
    if !codec.exists() {
        return Err(Error(format!("{}: the 12 Hz speech tokenizer's model.safetensors (NS_LIBRA_CODEC)", codec.display())));
    }
    f.insert("codec".into(), codec);
    if let Ok(s) = std::env::var("NS_LIBRA_SPEAKER") {
        f.insert("speaker".into(), PathBuf::from(s));
    }
    Ok(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conf() -> Config {
        Config {
            max_frames: 1200, groups: 16, im_start: 151644, tts_pad: 151671, tts_bos: 151672, tts_eos: 151673, pad: 2148, bos: 2149, eos: 2150, think: 2154,
            think_bos: 2156, think_eos: 2157, suppressed: (2048, 3072), sampling: Sampling::DEFAULT,
            languages: [("en".to_string(), Language { name: "english".into(), id: 2050, chars_per_second: 13.8 })].into(),
            voices: vec![("nina".into(), 3062), ("bob".into(), 3069)], default_voice: "nina".into(),
            styles: vec![("warm".into(), vec!["warm and gentle".into(), "soft and kind".into()])],
            paces: [("slow".to_string(), "slowly".to_string())].into(), tags: vec![],
        }
    }

    #[test]
    fn the_prompt_is_laid_out_as_the_reference() {
        let c = conf();
        // <|im_start|> assistant \n  x1 x2  <|im_end|> \n <|im_start|> assistant \n
        let ids = [151644, 77091, 198, 11, 12, 151645, 198, 151644, 77091, 198];
        let l = layout(&c, &ids, 2050, &[1, 2]).unwrap();
        assert_eq!(l.text, vec![1, 2, 151644, 77091, 198, 151671, 151671, 151671, 151671, 151671, 151672, 11, 12, 151673, 151671]);
        let n = None;
        assert_eq!(l.codec, vec![n, n, n, n, n, Some(2154), Some(2156), Some(2050), Some(2157), Some(VOICE_SLOT), Some(2148), Some(2148), Some(2148), Some(2148),
                                 Some(2149)]);
    }

    #[test]
    fn the_kept_spans_are_the_cards() {
        let card = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../model-cards/audio/libra-tts.yml")).unwrap();
        for t in TAGS {
            assert!(card.contains(&format!("keep: '{t}'")), "the card states keep: '{t}'");
            assert!(fancy_regex::Regex::new(t).unwrap().find(&format!("so {t} then")).unwrap().is_some_and(|m| m.as_str() == *t), "{t} kept whole");
        }
    }

    #[test]
    fn styles_languages_voices() {
        let c = conf();
        assert_eq!(c.style_text(Some("Warm"), None).unwrap().as_deref(), Some("warm and gentle"));
        assert_eq!(c.style_text(Some("warm"), Some("slow")).unwrap().as_deref(), Some("warm and gentle, slowly"));
        assert_eq!(c.style_text(Some("soft and kind"), None).unwrap().as_deref(), Some("soft and kind"));
        assert!(c.style_text(Some("angry"), None).is_err());
        assert!(c.style_text(None, Some("slow")).is_err());
        assert_eq!(c.language(Some("English")).unwrap().as_deref(), Some("en"));
        assert_eq!(c.language(Some("auto")).unwrap(), None);
        assert!(c.language(Some("klingon")).is_err());
        assert_eq!(c.voice_id("Bob").unwrap(), 3069);
        assert!(c.voice_id("ryan").is_err());
    }
}
