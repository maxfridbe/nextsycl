//! Fish Audio Drama 3. Reference: fish-speech 0f8a12e8, fish_omni/generate.py
//! and tower.py. A prompt row primes both the hybrid backbone and the
//! time-causal tower, with the next row as teacher. See reference/drama3.
pub mod check;
mod ffi;
mod model;
use nextsycl_audio::{
    At, Audio, AudioEngine, AudioKind, AudioRequest, Defaults, EngineOption, Error, LoadOptions,
    ModelFiles, Result, Speech, Step,
};
use nextsycl_core::Gpu;
use nextsycl_diffusion::kernels::Nsd;
use nextsycl_fishcodec::{
    codec::{Codec, HOP, RATE},
    resample,
};
use nextsycl_tok::Tokenizer;
use std::{
    path::Path,
    sync::{Arc, Mutex},
    time::Instant,
};

pub const ARCH: &str = "drama-3";
pub const FPS: f32 = RATE as f32 / HOP as f32;
const CONTEXT: usize = 2048;
const SEMANTIC: usize = 248099;
const FILE: &str = "drama-3-b70-turbo-q4k-q8tower.gguf";
const OPTIONS: &[EngineOption] = &[EngineOption {
    name: "greedy",
    env: "NS_DRAMA3_GREEDY",
    value: "0|1",
    help: "pick the highest logit without repeat redraws",
    at: At::Request,
}];

pub fn kind() -> AudioKind {
    AudioKind {
        archs: &[ARCH],
        name: "Fish Audio Drama 3 (44.1 kHz speech, speaker turns and inline cues)",
        roles: &["model"],
        load,
        options: OPTIONS,
    }
}
pub fn files_in(dir: &Path) -> Result<ModelFiles> {
    let path = dir.join(FILE);
    if !path.is_file() {
        return Err(Error(format!("missing {FILE}")));
    }
    Ok(ModelFiles::from([("model".into(), path)]))
}

struct Drama {
    model: model::Model,
    tok: Tokenizer,
    nsd: Nsd,
    codec: Codec,
    load_s: f64,
    lock: Mutex<()>,
}
fn load(
    files: &ModelFiles,
    gpus: &[Arc<Gpu>],
    _: &LoadOptions,
    log: &mut dyn FnMut(String),
) -> Result<Box<dyn AudioEngine>> {
    let start = Instant::now();
    nextsycl_core::use_kind("audio");
    let g = gpus.first().ok_or_else(|| Error("no GPU".into()))?;
    let path = files
        .get("model")
        .ok_or_else(|| Error("missing Drama 3 model".into()))?;
    let (w, tok) = model::open(path)?;
    let need =
        w.g.tensors
            .iter()
            .filter(|t| {
                !matches!(
                    t.name.as_str(),
                    "model.language_model.embed_tokens.weight"
                        | "audio_decoder.codebook_embeddings.weight"
                        | "lm_head.weight"
                )
            })
            .map(|t| {
                if t.name.starts_with("c.") {
                    t.elements() * 4
                } else {
                    t.bytes
                }
            })
            .sum::<u64>()
            + (3 << 30);
    let (total, free) = g.memory()?;
    if free.unwrap_or(total) < need {
        return Err(Error(format!(
            "Drama 3 requires about {:.1} GiB free",
            need as f64 / 1073741824.
        )));
    }
    let nsd = Nsd::new(g)?;
    let codec = Codec::load(g, &w)?;
    let model = model::Model::load(g, w, log)?;
    Ok(Box::new(Drama {
        model,
        tok,
        codec,
        nsd,
        load_s: start.elapsed().as_secs_f64(),
        lock: Mutex::new(()),
    }))
}

#[derive(Clone, Copy)]
struct Row {
    token: usize,
    codes: Option<[i32; 10]>,
}
impl Row {
    fn audio(c: [i32; 10]) -> Self {
        Self {
            token: SEMANTIC + c[0] as usize,
            codes: Some(c),
        }
    }
}
fn tagged(text: &str, speaker: usize) -> Result<String> {
    if text.trim().is_empty()
        || text.len() > 8192
        || [
            "<|im_start|>",
            "<|im_end|>",
            "<|voice|>",
            "<|text|>",
            "<|interleave|>",
            "<|semantic:",
        ]
        .iter()
        .any(|k| text.contains(k))
    {
        return Err(Error(
            "expected nonempty Drama 3 text without structural tokens, up to 8192 bytes".into(),
        ));
    }
    // fish_omni/chunking.py parse_speaker_segments and split_drama3_text
    // (0f8a12e8). Each turn starts on its own line, even if the host
    // speech normalizer collapsed whitespace between adjacent turns.
    let mut turns = Vec::new();
    let mut tag = format!("<|speaker:{speaker}|>");
    let mut start = 0;
    for (i, _) in text.match_indices("<|speaker") {
        let body = text[start..i].trim();
        if !body.is_empty() {
            turns.push(format!("{tag} {body}"));
        }
        tag = (0..16)
            .map(|n| format!("<|speaker:{n}|>"))
            .find(|t| text[i..].starts_with(t))
            .ok_or_else(|| Error("expected <|speaker:0|> through <|speaker:15|>".into()))?;
        start = i + tag.len();
    }
    let body = text[start..].trim();
    if !body.is_empty() {
        turns.push(format!("{tag} {body}"));
    }
    if turns.is_empty() {
        return Err(Error("expected speech after the speaker tag".into()));
    }
    Ok(turns.join("\n"))
}

fn text_rows(tok: &Tokenizer, s: &str) -> Vec<Row> {
    tok.encode(s)
        .into_iter()
        .map(|t| Row {
            token: t as usize,
            codes: None,
        })
        .collect()
}
fn prompt(tok: &Tokenizer, text: &str, refs: &[(String, Vec<[i32; 10]>)]) -> Vec<Row> {
    let mut rows = text_rows(tok, "<|im_start|>system\n");
    rows.extend(text_rows(
        tok,
        if refs.is_empty() {
            "convert the provided text to speech"
        } else {
            "convert the provided text to speech reference to the following:"
        },
    ));
    for (i, (transcript, codes)) in refs.iter().enumerate() {
        rows.extend(text_rows(
            tok,
            &format!("\n\n[Reference {}]\nText: {}\nSpeech: ", i + 1, transcript),
        ));
        rows.extend(codes.iter().copied().map(Row::audio));
    }
    for s in [
        "<|im_end|>\n",
        "<|im_start|>user\n",
        text,
        "<|im_end|>\n",
        "<|im_start|>assistant\n<|voice|>",
    ] {
        rows.extend(text_rows(tok, s));
    }
    rows
}

// Seeded SplitMix64 draws. Drop the token crossing the nucleus threshold
// except for the best. The semantic retry uses a wider nucleus.
struct Sampler {
    seed: u64,
    greedy: bool,
}
impl Sampler {
    fn pick(&mut self, logits: &[f32], p: f64) -> Result<i32> {
        if logits.is_empty() || logits.iter().any(|x| !x.is_finite()) {
            return Err(Error("invalid Drama 3 logits".into()));
        }
        let mut order = (0..logits.len()).collect::<Vec<_>>();
        order.sort_by(|&i, &j| logits[j].total_cmp(&logits[i]));
        if self.greedy {
            return Ok(order[0] as i32);
        }
        let weight = |i: usize| f64::from(logits[i] - logits[order[0]]).exp();
        let total = order.iter().map(|&i| weight(i)).sum::<f64>();
        let mut z = 0.;
        let mut keep = 0;
        for &i in order.iter().take(30) {
            if keep > 0 && z + weight(i) > total * p {
                break;
            }
            z += weight(i);
            keep += 1;
        }
        self.seed = self.seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.seed;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        let mut u = (((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64) * z;
        for &i in &order[..keep] {
            u -= weight(i);
            if u < 0. {
                return Ok(i as i32);
            }
        }
        Ok(order[0] as i32)
    }
}

impl Drama {
    fn prepare(&self, r: &AudioRequest) -> Result<Vec<Row>> {
        if r.voice.is_some() || r.source.is_some() {
            return Err(Error("Drama 3 has no preset voices or music input".into()));
        }
        let mut text = tagged(&r.prompt, 0)?;
        if let Some(cue) = r
            .instructions
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if cue.contains(['[', ']', '<', '>', '\n']) || cue.chars().count() > 60 {
                return Err(Error("expected a short plain delivery cue".into()));
            }
            let at = text.find("|>").unwrap() + 2;
            text.insert_str(at, &format!(" [{cue}]"));
        }
        if !r.references.is_empty() && r.reference.is_none() || r.references.len() >= 16 {
            return Err(Error("expected 1 to 16 ordered voice references".into()));
        }
        let mut refs = Vec::new();
        let mut secs = 0.;
        for (i, a) in r.reference.iter().chain(&r.references).enumerate() {
            let text = a
                .text
                .as_deref()
                .filter(|t| !t.trim().is_empty())
                .ok_or_else(|| {
                    Error(format!("Drama 3 reference {} needs its transcript", i + 1))
                })?;
            let transcript = tagged(text, i)?;
            secs += a.samples.len() as f64 / f64::from(a.rate);
            if !(8000..=192000).contains(&a.rate)
                || a.samples.is_empty()
                || secs > 30.
                || a.samples.iter().any(|s| !s.is_finite())
            {
                return Err(Error(
                    "expected finite voice references at 8–192 kHz, 30 seconds total or less"
                        .into(),
                ));
            }
            let codes = self
                .codec
                .encode(&self.nsd, &resample(&a.samples, a.rate, RATE))?
                .into_iter()
                .map(|c| c.try_into().map_err(|_| Error("expected ten codes".into())))
                .collect::<Result<_>>()?;
            refs.push((transcript, codes));
        }
        Ok(prompt(&self.tok, &text, &refs))
    }
}
impl AudioEngine for Drama {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn options(&self) -> &'static [EngineOption] {
        OPTIONS
    }
    fn load_seconds(&self) -> f64 {
        self.load_s
    }
    fn defaults(&self) -> Defaults {
        Defaults {
            seconds: 30.,
            max_seconds: 60.,
            steps: 0,
            cfg: 1.,
            rate: RATE,
        }
    }
    fn speech(&self) -> Option<Speech> {
        Some(Speech {
            voices: vec![],
            languages: vec![],
            instructions: true,
            design: false,
            clone: true,
            clone_needs_text: true,
            clone_takes_text: true,
            direction: true,
            events: vec!["[sighs]".into(), "[laughs]".into()],
            requires: None,
            speakers: 16,
            enrolled: false,
        })
    }
    fn markup(&self) -> Vec<String> {
        vec![r"\[[^\[\]\n]{1,60}\]".into(), r"<\|speaker:\d+\|>".into()]
    }
    fn generate(
        &self,
        r: &AudioRequest,
        progress: &mut dyn FnMut(Step) -> Result<()>,
    ) -> Result<Audio> {
        let _guard = self
            .lock
            .lock()
            .map_err(|_| Error("Drama 3 session failed".into()))?;
        let start = Instant::now();
        let mut report = |phase, at: usize, of: usize| {
            progress(Step {
                phase,
                at: at as u32,
                of: of as u32,
                seconds: start.elapsed().as_secs_f64(),
            })
        };
        let seconds = r.seconds.unwrap_or(self.defaults().seconds);
        if !(seconds > 0. && seconds <= 60.) {
            return Err(Error("Drama 3 expects up to 60 seconds".into()));
        }
        let max = ((seconds * FPS) as usize).max(1);
        report("prompt", 0, 1)?;
        let rows = self.prepare(r)?;
        if rows.len() + max > CONTEXT {
            return Err(Error(format!(
                "{} prompt rows + {max} requested frames exceed {CONTEXT}",
                rows.len()
            )));
        }
        let sampler = Sampler {
            seed: r.seed,
            greedy: r.extra.get("greedy").is_some_and(|s| s == "1"),
        };
        let frames = generate_codes(&self.model, rows, max, sampler, &mut report, |_| {})?;
        report("decode", 0, 1)?;
        let samples = self.codec.decode(&self.nsd, &frames)?;
        if samples.len() != frames.len() * HOP || samples.iter().any(|x| !x.is_finite()) {
            return Err(Error("invalid Drama 3 waveform".into()));
        }
        report("decode", 1, 1)?;
        Ok(Audio {
            rate: RATE,
            channels: 1,
            samples,
        })
    }
}

/// Shared by synthesis and the CLI gate. The last prompt row predicts the first semantic code.
fn generate_codes(
    model: &model::Model,
    mut rows: Vec<Row>,
    max: usize,
    mut sampler: Sampler,
    report: &mut dyn FnMut(&'static str, usize, usize) -> Result<()>,
    mut on_prompt: impl FnMut(&[f32]),
) -> Result<Vec<Vec<i32>>> {
    let session = model::Session::new(model)?;

    for i in 0..rows.len() - 1 {
        let row = rows[i];
        session.backbone(&row, i, false)?;
        session.tower(i, row.codes.is_some(), rows[i + 1].codes.as_mut(), None)?;
        report("prompt", i + 1, rows.len())?;
    }
    let mut frames = Vec::new();
    for _ in 0..max {
        let i = rows.len() - 1;
        let logits = session.backbone(&rows[i], i, true)?;
        if frames.is_empty() {
            on_prompt(&logits);
        }
        let mut id = sampler.pick(&logits, 0.9)?;
        if !sampler.greedy
            && id != 0
            && rows
                .iter()
                .rev()
                .take(16)
                .any(|r| r.token == SEMANTIC + id as usize - 1)
        {
            id = sampler.pick(&logits, 0.95)?;
        }
        if id == 0 {
            break;
        }
        let mut codes = [0; 10];
        codes[0] = id - 1;
        session.tower(
            i,
            rows[i].codes.is_some(),
            Some(&mut codes),
            Some(&mut |l| sampler.pick(l, 0.9)),
        )?;
        rows.push(Row::audio(codes));
        frames.push(codes.to_vec());
        report("tokens", frames.len(), max)?;
    }
    drop(session);
    if frames.is_empty() {
        return Err(Error("Drama 3 emitted an immediate stop".into()));
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tags() {
        assert_eq!(tagged("Hello.", 0).unwrap(), "<|speaker:0|> Hello.");
        assert_eq!(
            tagged("<|speaker:15|>[laughs] Yes!", 0).unwrap(),
            "<|speaker:15|> [laughs] Yes!"
        );
        assert_eq!(
            tagged("First. <|speaker:1|>Second.<|speaker:0|> Third.", 0).unwrap(),
            "<|speaker:0|> First.\n<|speaker:1|> Second.\n<|speaker:0|> Third."
        );
        for text in [
            " ",
            "<|speaker:0|>",
            "<|speaker:16|>",
            "<|speaker:00|>",
            "<|im_end|>",
            "<|semantic:3|>",
        ] {
            assert!(tagged(text, 0).is_err());
        }
    }
    #[test]
    fn sampling() {
        let mut s = Sampler {
            seed: 42,
            greedy: false,
        };
        assert_eq!(s.pick(&[0., 12., 1.], 0.9).unwrap(), 1);
        assert!(s.pick(&[f32::NAN], 0.9).is_err());
        s.greedy = true;
        assert_eq!(s.pick(&[9., 8.], 0.9).unwrap(), 0);
    }
    #[test]
    #[ignore = "requires the card GGUF in DRAMA3_GGUF"]
    fn tokenizer() {
        let (_, tok) = model::open(Path::new(&std::env::var("DRAMA3_GGUF").unwrap())).unwrap();
        let ids = prompt(&tok, &tagged("Hello.", 0).unwrap(), &[])
            .iter()
            .map(|r| r.token)
            .collect::<Vec<_>>();
        assert_eq!(
            ids,
            [
                248045, 8678, 198, 13761, 279, 3766, 1414, 310, 8540, 248046, 198, 248045, 846,
                198, 248083, 21251, 13, 248046, 198, 248045, 74455, 198, 248081
            ]
        );
    }
}
