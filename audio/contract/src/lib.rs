//! The contract between the audio server / command line and the audio engines. An engine is one model architecture's
//! whole pipeline - from a description (and lyrics, for songs) to a waveform, or (a recogniser) from a recording to
//! its transcript - with its own kernels
//! (`kernels/audio/<arch>`) and memory plan. The program drives it only through `AudioEngine`; it is chosen by the
//! architecture its registry entry names (`AudioKind`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use nextsycl_core::options::Given;
pub use nextsycl_core::{At, EngineOption, Error, Gpu, Result};

/// One generation: what to make and its settings. `None` fields take the engine's defaults.
#[derive(Clone, Debug, Default)]
pub struct AudioRequest {
    /// the description: genre, mood, tempo and key, the voice, the instruments, the arrangement
    pub prompt: String,
    /// the words to sing, structure tags (`[verse]`, `[chorus]` ...) on lines of their own
    pub lyrics: Option<String>,
    /// at most this long (a song may end sooner: the model decides)
    pub seconds: Option<f32>,
    /// denoising steps (of each window, for a model that makes the sound in windows)
    pub steps: Option<u32>,
    /// guidance scale (1.0: none)
    pub cfg: Option<f32>,
    pub seed: u64,
    /// the engine's own options for this request, by name (`--opt-NAME`, an API request's `options`), checked
    /// against those it declares for requests
    pub extra: Given,
    /// speech (an engine whose `speech` is Some; `prompt` is then the text to say): a built-in voice
    pub voice: Option<String>,
    /// speech: the language of the text ("auto" or None: the engine's guess)
    pub language: Option<String>,
    /// speech: how to say it, or the voice to make up (a designed voice)
    pub instructions: Option<String>,
    /// speech: a recording whose voice to speak in (a clone; a multi-speaker script's first speaker)
    pub reference: Option<Reference>,
    /// speech, a multi-speaker script (an engine whose `Speech::speakers` is above 1): the other speakers' recordings,
    /// the second speaker's first
    pub references: Vec<Reference>,
    /// a song made from a recording (an engine whose `sources` is true: a cover, a repaint or an extension, new words
    /// over it): the recording, its channels kept
    pub source: Option<Audio>,
}

/// A recording to clone a voice from: mono samples, their rate, and what is said in it (a transcript makes a
/// closer clone; without one only the voice's timbre is taken)
#[derive(Clone, Debug, Default)]
pub struct Reference {
    pub samples: Vec<f32>,
    pub rate: u32,
    pub text: Option<String>,
    /// what is said when, word by word (a recogniser's word times: a saved voice transcribed by Whisper keeps them);
    /// empty: not known. An engine that keeps only the first seconds of a recording cuts it between two words and
    /// takes those words as that part's transcript
    pub words: Vec<Timed>,
}

/// A recording to write down (a recogniser: `AudioEngine::recogniser` Some)
#[derive(Clone, Debug, Default)]
pub struct TranscribeRequest {
    /// mono samples at `rate` (any rate: the engine resamples)
    pub samples: Vec<f32>,
    pub rate: u32,
    /// the language spoken (a code or a name; None or "auto": the engine's guess)
    pub language: Option<String>,
    /// translate into English instead of writing down what is said
    pub translate: bool,
    /// the words' times too (each word's start and end)
    pub words: bool,
    /// text that leads the first window (names, spelling, style) - the decoder's prompt
    pub prompt: Option<String>,
    /// the engine's own options for this request, by name (as `AudioRequest::extra`)
    pub extra: Given,
}

/// A stretch of a transcript: a segment, or a word
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timed {
    /// seconds from the start of the recording
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// a word: the model's mean probability of its tokens
    pub probability: Option<f32>,
}

/// What a recogniser heard
#[derive(Clone, Debug, Default)]
pub struct Transcript {
    pub text: String,
    /// the language it wrote down (a code: "en")
    pub language: String,
    pub segments: Vec<Timed>,
    /// empty unless asked for (`TranscribeRequest::words`)
    pub words: Vec<Timed>,
    /// seconds of recording
    pub duration: f64,
}

/// What a recogniser takes
#[derive(Clone, Debug, Default)]
pub struct Recogniser {
    /// the languages it writes down (codes)
    pub languages: Vec<String>,
    /// whether it times the words
    pub words: bool,
    /// whether it translates into English
    pub translate: bool,
}

/// What a speech engine takes
#[derive(Clone, Debug, Default)]
pub struct Speech {
    /// its built-in voices (`AudioRequest::voice`)
    pub voices: Vec<String>,
    /// the languages it speaks (besides "auto")
    pub languages: Vec<String>,
    /// whether it styles the speech by `instructions`
    pub instructions: bool,
    /// whether it makes a voice from `instructions` alone (no built-in voice, no recording)
    pub design: bool,
    /// whether it clones a `reference` recording (and whether it needs the recording's transcript)
    pub clone: bool,
    pub clone_needs_text: bool,
    /// whether a transcript of the recording makes a closer clone
    pub clone_takes_text: bool,
    /// whether it styles a cloned voice by `instructions` (a recording and an instruction together: voice direction)
    pub direction: bool,
    /// the vocal events it reads inline in the text ("(laugh)", "[笑]" ...); empty: none
    pub events: Vec<String>,
    /// what a request must carry: "voice" (a built-in one), "instructions" (the voice to make up), "reference" (a
    /// recording, or a saved voice); none: nothing besides the text
    pub requires: Option<&'static str>,
    /// whether it speaks a saved voice that was enrolled for its architecture (the voice's fitted codes,
    /// `<voice>/enrolled/<arch>.npy`, handed in as the request's `enrolled` option) - a model without an encoder
    /// (Voxtral TTS: experimental)
    pub enrolled: bool,
    /// the speakers a script may have, each its own voice ("Speaker 1: ...\nSpeaker 2: ..."; `reference` and
    /// `references` their recordings); 0 or 1: one voice
    pub speakers: usize,
}

/// The engine's own defaults, shown by `engines` and used for the request's `None` fields
#[derive(Clone, Copy, Debug)]
pub struct Defaults {
    pub seconds: f32,
    /// the longest it makes
    pub max_seconds: f32,
    pub steps: u32,
    pub cfg: f32,
    /// samples a second of what it returns
    pub rate: u32,
}

/// Progress, reported as the engine goes: `phase` is the engine's ("prompt", "tokens", "flow", "decode" ...), `at`
/// of `of` its units (frames, steps, windows)
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub phase: &'static str,
    pub at: u32,
    pub of: u32,
    /// seconds since the request started
    pub seconds: f64,
}

/// A waveform: `channels` interleaved, in [-1, 1]
#[derive(Clone, Debug, Default)]
pub struct Audio {
    pub rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl Audio {
    /// seconds of sound
    /// the channels mixed to one
    pub fn mono(&self) -> Vec<f32> {
        let ch = self.channels.max(1) as usize;
        if ch == 1 {
            return self.samples.clone();
        }
        self.samples.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect()
    }

    pub fn seconds(&self) -> f64 {
        self.samples.len() as f64 / self.channels.max(1) as f64 / self.rate.max(1) as f64
    }

    /// As a 16-bit PCM WAV file's bytes, `info` (name, text) pairs in a LIST INFO chunk (INAM, ICMT, ...)
    pub fn wav(&self, info: &[(&str, &str)]) -> Vec<u8> {
        let data = pcm16(&self.samples);
        let mut list = Vec::new();
        for (id, text) in info {
            let mut t = text.as_bytes().to_vec();
            t.push(0);
            if t.len() % 2 == 1 {
                t.push(0);
            }
            list.extend_from_slice(&id.as_bytes()[..4]);
            list.extend_from_slice(&(t.len() as u32).to_le_bytes());
            list.extend_from_slice(&t);
        }
        let ch = self.channels.max(1);
        let mut out = Vec::with_capacity(data.len() + list.len() + 64);
        let riff = 4 + (8 + 16) + (8 + data.len()) + if list.is_empty() { 0 } else { 12 + list.len() };
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&ch.to_le_bytes());
        out.extend_from_slice(&self.rate.to_le_bytes());
        out.extend_from_slice(&(self.rate * ch as u32 * 2).to_le_bytes());
        out.extend_from_slice(&(ch * 2).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        if !list.is_empty() {
            out.extend_from_slice(b"LIST");
            out.extend_from_slice(&((4 + list.len()) as u32).to_le_bytes());
            out.extend_from_slice(b"INFO");
            out.extend_from_slice(&list);
        }
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }

    pub fn write_wav(&self, path: &Path, info: &[(&str, &str)]) -> std::result::Result<(), String> {
        std::fs::write(path, self.wav(info)).map_err(|e| format!("{}: {e}", path.display()))
    }
}

impl Audio {
    /// As a 32-bit float WAV file's bytes (WAVE_FORMAT_IEEE_FLOAT): the samples as they are, past full scale too;
    /// `info` as `wav`'s
    pub fn wav_f32(&self, info: &[(&str, &str)]) -> Vec<u8> {
        let data: Vec<u8> = self.samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let mut list = Vec::new();
        for (id, text) in info {
            let mut t = text.as_bytes().to_vec();
            t.push(0);
            if t.len() % 2 == 1 {
                t.push(0);
            }
            list.extend_from_slice(&id.as_bytes()[..4]);
            list.extend_from_slice(&(t.len() as u32).to_le_bytes());
            list.extend_from_slice(&t);
        }
        let ch = self.channels.max(1);
        // a non-PCM format: an 18-byte fmt chunk (cbSize 0) and a fact chunk (the frames)
        let riff = 4 + (8 + 18) + (8 + 4) + (8 + data.len()) + if list.is_empty() { 0 } else { 12 + list.len() };
        let mut out = Vec::with_capacity(riff + 8);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(riff as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&18u32.to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes());
        out.extend_from_slice(&ch.to_le_bytes());
        out.extend_from_slice(&self.rate.to_le_bytes());
        out.extend_from_slice(&(self.rate * ch as u32 * 4).to_le_bytes());
        out.extend_from_slice(&(ch * 4).to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(b"fact");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&((self.samples.len() / ch as usize) as u32).to_le_bytes());
        if !list.is_empty() {
            out.extend_from_slice(b"LIST");
            out.extend_from_slice(&((4 + list.len()) as u32).to_le_bytes());
            out.extend_from_slice(b"INFO");
            out.extend_from_slice(&list);
        }
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);
        out
    }
}

/// A built-in voice named in a request: its key when the name is one (any case), else the one key whose first name (the
/// part before the first `_`) it is - `tara` for `tara_bay_area_f`, as the engines' own command lines take it. None:
/// no voice of that name, or a first name several voices share
pub fn builtin_voice(voices: &[String], name: &str) -> Option<String> {
    let n = name.trim().to_lowercase();
    if n.is_empty() {
        return None;
    }
    if let Some(v) = voices.iter().find(|v| v.to_lowercase() == n) {
        return Some(v.clone());
    }
    let mut hits = voices.iter().filter(|v| v.contains('_') && v.split('_').next().is_some_and(|f| f.to_lowercase() == n));
    match (hits.next(), hits.next()) {
        (Some(v), None) => Some(v.clone()),
        _ => None,
    }
}

/// Samples in [-1, 1] as 16-bit little-endian PCM (a WAV's data, a streamed answer's bytes)
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect()
}

/// The head of a WAV file streamed as it is made: 16-bit PCM, its lengths unknown (0xFFFFFFFF, as streaming
/// players take it); the samples follow (`pcm16`)
pub fn wav_stream_head(rate: u32, channels: u16) -> Vec<u8> {
    let ch = channels.max(1);
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&u32::MAX.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * ch as u32 * 2).to_le_bytes());
    out.extend_from_slice(&(ch * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&u32::MAX.to_le_bytes());
    out
}

/// A WAV file's samples (PCM 8 / 16 / 24 / 32-bit or float 32 / 64; the channels mixed to mono) and their rate
pub fn decode_wav(b: &[u8]) -> std::result::Result<(Vec<f32>, u32), String> {
    read_wav(b).map(|a| (a.mono(), a.rate))
}

/// A WAV file's sound, its channels kept (interleaved)
pub fn read_wav(b: &[u8]) -> std::result::Result<Audio, String> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let u16at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as usize;
    let u32at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize;
    let (mut fmt, mut ch, mut rate, mut bits) = (0, 0, 0, 0);
    let mut i = 12;
    while i + 8 <= b.len() {
        let (id, len) = (&b[i..i + 4], u32at(i + 4));
        let body = i + 8;
        match id {
            b"fmt " if body + 16 <= b.len() => {
                fmt = u16at(body);
                ch = u16at(body + 2);
                rate = u32at(body + 4);
                bits = u16at(body + 14);
                // WAVE_FORMAT_EXTENSIBLE: the sub-format's first two bytes
                if fmt == 0xFFFE && body + 26 <= b.len() {
                    fmt = u16at(body + 24);
                }
            }
            b"data" => {
                if ch == 0 || rate == 0 {
                    return Err("no fmt chunk ahead of the samples".into());
                }
                let end = (body + len).min(b.len());
                let d = &b[body..end];
                let one: fn(&[u8]) -> f32 = match (fmt, bits) {
                    (1, 8) => |c| (c[0] as f32 - 128.0) / 128.0,
                    (1, 16) => |c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0,
                    (1, 24) => |c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0,
                    (1, 32) => |c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0,
                    (3, 32) => |c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    (3, 64) => |c| f64::from_le_bytes(c.try_into().expect("8 bytes")) as f32,
                    _ => return Err(format!("format {fmt} at {bits} bits: PCM or float expected")),
                };
                let w = bits / 8;
                let samples = d.chunks_exact(w * ch).flat_map(|f| f.chunks_exact(w).map(one)).collect();
                return Ok(Audio { rate: rate as u32, channels: ch as u16, samples });
            }
            _ => {}
        }
        i = body + len + (len & 1);
    }
    Err("no data chunk".into())
}

/// A recording's samples (the channels mixed to mono) and their rate: WAV here, MP3 / FLAC / Ogg Vorbis / M4A (AAC)
/// through symphonia
pub fn decode_audio(b: &[u8]) -> std::result::Result<(Vec<f32>, u32), String> {
    read_audio(b).map(|a| (a.mono(), a.rate))
}

/// A recording's sound as `decode_audio` reads it, its channels kept (interleaved)
pub fn read_audio(b: &[u8]) -> std::result::Result<Audio, String> {
    if b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WAVE" {
        if let Ok(r) = read_wav(b) {
            return Ok(r);
        }
    }
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::errors::Error as E;
    let mss = symphonia::core::io::MediaSourceStream::new(Box::new(std::io::Cursor::new(b.to_vec())), Default::default());
    let probed = symphonia::default::get_probe()
        .format(&Default::default(), mss, &Default::default(), &Default::default())
        .map_err(|e| format!("not a recording this reads (WAV, MP3, FLAC, Ogg Vorbis, M4A): {e}"))?;
    let mut format = probed.format;
    let track = format.default_track().ok_or("no audio track")?;
    let (id, mut rate) = (track.id, track.codec_params.sample_rate.unwrap_or(0));
    let mut dec = symphonia::default::get_codecs().make(&track.codec_params, &Default::default()).map_err(|e| format!("its codec: {e}"))?;
    let mut out = Vec::new();
    let mut channels = 0usize;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(E::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(E::ResetRequired) => break,
            Err(e) => return Err(format!("reading it: {e}")),
        };
        if packet.track_id() != id {
            continue;
        }
        match dec.decode(&packet) {
            Ok(buf) => {
                let spec = *buf.spec();
                rate = spec.rate;
                let ch = spec.channels.count().max(1);
                if channels != 0 && ch != channels {
                    return Err(format!("its channels change ({channels} to {ch})"));
                }
                channels = ch;
                let mut sb = SampleBuffer::<f32>::new(buf.capacity() as u64, spec);
                sb.copy_interleaved_ref(buf);
                out.extend_from_slice(sb.samples());
            }
            // a damaged frame: skipped, as players do
            Err(E::DecodeError(_)) => continue,
            Err(e) => return Err(format!("decoding it: {e}")),
        }
    }
    if out.is_empty() || rate == 0 {
        return Err("no samples in it".into());
    }
    Ok(Audio { rate, channels: channels as u16, samples: out })
}

/// A WAV file's LIST INFO entries and its length in seconds (from the chunks ahead of its samples: what `Audio::wav`
/// writes; only the head of the file is read)
pub fn wav_info(path: &Path) -> std::result::Result<(Vec<(String, String)>, f64), String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut b = vec![0u8; 1 << 16];
    let n = f.read(&mut b).map_err(|e| format!("{}: {e}", path.display()))?;
    b.truncate(n);
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(format!("{}: not a WAV file", path.display()));
    }
    let u32at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize;
    let (mut info, mut rate, mut block, mut seconds) = (Vec::new(), 0usize, 0usize, 0f64);
    let mut i = 12;
    while i + 8 <= b.len() {
        let (id, len) = (&b[i..i + 4], u32at(i + 4));
        let body = i + 8;
        match id {
            b"fmt " if body + 16 <= b.len() => {
                rate = u32at(body + 4);
                block = u16::from_le_bytes([b[body + 12], b[body + 13]]) as usize;
            }
            b"LIST" if body + 4 <= b.len() && &b[body..body + 4] == b"INFO" => {
                let mut j = body + 4;
                while j + 8 <= (body + len).min(b.len()) {
                    let (k, l) = (String::from_utf8_lossy(&b[j..j + 4]).into_owned(), u32at(j + 4));
                    let end = (j + 8 + l).min(b.len());
                    let text = String::from_utf8_lossy(&b[j + 8..end]).trim_end_matches('\0').to_string();
                    info.push((k, text));
                    j = j + 8 + l + (l & 1);
                }
            }
            b"data" => {
                if rate > 0 && block > 0 {
                    seconds = len as f64 / (rate * block) as f64;
                }
                break;
            }
            _ => {}
        }
        i = body + len + (len & 1);
    }
    Ok((info, seconds))
}

/// A model's files by role (the engine says which it needs)
pub type ModelFiles = BTreeMap<String, PathBuf>;

/// How an engine is loaded
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// settings by name (a registry entry's `env`, the --opt-NAMEs taken at load): what the process environment would
    /// hold when the engine is served; an engine reads a setting here first, then from the environment
    pub settings: BTreeMap<String, String>,
}

impl LoadOptions {
    /// A setting: from `settings`, else the environment
    pub fn setting(&self, name: &str) -> Option<String> {
        self.settings.get(name).cloned().or_else(|| std::env::var(name).ok())
    }
}

/// A speech edit (`AudioEngine::edit`): a recording, the words it says, the words it should say
#[derive(Clone, Debug, Default)]
pub struct EditRequest {
    /// the recording (mono, any rate)
    pub samples: Vec<f32>,
    pub rate: u32,
    /// what the recording says (its transcript)
    pub original: String,
    /// what it should say
    pub target: String,
    pub language: Option<String>,
    pub seed: u64,
    /// the engine's own options for this request, by name (as `AudioRequest::extra`)
    pub extra: Given,
}

/// An edit's answer: the whole recording with the edit, and the changed regions
#[derive(Clone, Debug)]
pub struct Edited {
    pub audio: Audio,
    pub regions: Vec<EditedRegion>,
}

/// A region said anew: seconds in the recording sent, seconds in the answer, the words it held and holds now
#[derive(Clone, Debug)]
pub struct EditedRegion {
    pub original: (f64, f64),
    pub edited: (f64, f64),
    pub old_words: String,
    pub new_words: String,
}

/// A voice isolation (`AudioEngine::isolate`): a recording whose voice to take from its background
#[derive(Clone, Debug, Default)]
pub struct IsolateRequest {
    /// the recording (mono, any rate: the engine resamples to its own and back)
    pub samples: Vec<f32>,
    pub rate: u32,
    /// the answer's rate (the voice and the background resampled to it); None: the recording's own
    pub out_rate: Option<u32>,
    /// a streaming model's look-ahead in milliseconds (one of its trained positions; None: its default)
    pub lookahead_ms: Option<u32>,
    /// an offline model's render windows and their crossfade in seconds (None: the checkpoint's own)
    pub chunk_seconds: Option<f64>,
    pub overlap_seconds: Option<f64>,
    /// the engine's own options for this request, by name (as `AudioRequest::extra`)
    pub extra: Given,
}

/// What a voice isolator takes (`AudioEngine::isolator`)
#[derive(Clone, Debug, Default)]
pub struct Isolator {
    /// a streaming model's trained look-ahead positions in ms (empty: an offline model) and the one it takes by default
    pub lookahead_ms: Vec<u32>,
    pub default_lookahead_ms: Option<u32>,
    /// an offline model's render windows and crossfade in seconds (the checkpoint's)
    pub chunk_seconds: Option<f64>,
    pub overlap_seconds: Option<f64>,
}

/// An isolation's answer: the voice and the background (the recording less the voice), both mono at the recording's
/// rate and length, sample-aligned with it, at its own level (float: a voice may peak past full scale)
#[derive(Clone, Debug)]
pub struct Isolated {
    pub voice: Audio,
    pub background: Audio,
    /// the look-ahead a streaming model ran with (ms; None offline)
    pub lookahead_ms: Option<u32>,
}

/// A voice conversion (`AudioEngine::convert`, audio.styletransfer): a source recording's words and timing re-spoken in a target voice
#[derive(Clone, Debug, Default)]
pub struct ConvertRequest {
    /// the recording to re-speak (mono, any rate: the engine resamples)
    pub source: Reference,
    /// the voice to speak it in: a recording of it (`text`, `words` unused) or a saved voice's
    pub target: Reference,
    /// samples a second of the answer (None: the model's own)
    pub out_rate: Option<u32>,
    pub seed: u64,
    /// the engine's own options for this request, by name (as `AudioRequest::extra`)
    pub extra: Given,
}

/// What a voice converter takes (`AudioEngine::converter`)
#[derive(Clone, Debug, Default)]
pub struct Converter {
    /// the longest source it takes in one piece, in seconds
    pub max_source_seconds: f64,
    /// the longest target recording it uses (a longer one is cut), in seconds
    pub max_target_seconds: f64,
    /// the rate of what it returns
    pub rate: u32,
}

/// What a full-duplex speech model offers a live conversation (`AudioEngine::realtime`): the front door's
/// /v1/realtime WebSocket (OpenAI Realtime's events, docs/api/realtime.md) drives it through `Conversation`
#[derive(Clone, Debug, Default)]
pub struct Realtime {
    /// the rate it hears at (the server resamples what a client sends) and the rate it speaks at
    pub input_rate: u32,
    pub output_rate: u32,
    /// a lockstep model's frame (Haru-4B: every frame_ms one frame of the user's audio in, one of its own out, silence
    /// included); 0: free-running (it listens, decides when the user has finished, then answers - Sophon)
    pub frame_ms: u32,
    /// its built-in voices, and whether it clones a recording (a saved voice) for a session
    pub voices: Vec<String>,
    pub clone: bool,
    pub languages: Vec<String>,
    /// whether it calls the functions a session offers
    pub tools: bool,
}

/// A conversation's settings (OpenAI Realtime's session.update); None fields take the model's defaults
#[derive(Clone, Debug, Default)]
pub struct RealtimeSession {
    /// the system prompt (None: the model's own)
    pub instructions: Option<String>,
    /// a lockstep model's character card (Haru-4B: `nextsycl.card`), as JSON: an object of its fields (persona, name,
    /// gender, backchannel, other_name, relationship, situation) or a string (the card's text); None: the model's own
    pub card: Option<String>,
    /// a built-in voice
    pub voice: Option<String>,
    /// a recording whose voice to speak in (a saved voice's)
    pub reference: Option<Reference>,
    /// the language it speaks ("en", "zh" ...)
    pub language: Option<String>,
    pub temperature: Option<f32>,
    /// tokens a reply at most
    pub max_tokens: Option<u32>,
    /// the functions it may call: OpenAI's tool objects ({"type": "function", "name", "description", "parameters"}), as JSON
    pub tools: Vec<String>,
    /// earlier turns as text, (role, text): "user" / "assistant"
    pub history: Vec<(String, String)>,
    /// the server decides when the user has finished (turn_detection server_vad / semantic_vad); false: only the
    /// client's commit (input_audio_buffer.commit, response.create) ends a turn
    pub turn_detection: bool,
    /// the turn ends after this much silence at the latest (seconds)
    pub silence_s: Option<f32>,
    pub seed: u64,
    /// the engine's own options by name
    pub extra: Given,
}

/// What a conversation tells its client, in order
#[derive(Clone, Debug)]
pub enum RealtimeEvent {
    /// the user started / stopped speaking, at this many ms of the session's input
    SpeechStarted { audio_ms: u64 },
    SpeechStopped { audio_ms: u64 },
    /// the user's turn taken: the item that holds it
    Committed { item: String },
    /// a reply begins (its response id)
    ResponseStarted { id: String },
    /// its text as written (sound tags kept: [laughter], <strong>...</strong>)
    TextDelta { id: String, delta: String },
    /// its sound as spoken (mono, `Realtime::output_rate`)
    AudioDelta { id: String, samples: Vec<f32> },
    /// a function call it makes (arguments: JSON); the client answers with `Conversation::tool_output`
    ToolCall { id: String, call_id: String, name: String, arguments: String },
    /// the reply ended: "completed", "cancelled" (barge-in, a cancel) or "failed"; its whole text and sound length
    ResponseDone { id: String, status: String, text: String, audio_ms: u64 },
    Error { message: String },
}

/// A live conversation with a full-duplex model: the client's audio in as it is recorded, events out. Every method
/// returns at once; the model works on threads of its own
pub trait Conversation: Send + Sync {
    /// new settings (a later session.update)
    fn update(&self, s: &RealtimeSession) -> Result<()>;
    /// the user's audio, mono at any rate
    fn append(&self, samples: &[f32], rate: u32) -> Result<()>;
    /// the user's turn is over now (input_audio_buffer.commit)
    fn commit(&self) -> Result<()>;
    /// drop the user's audio not yet taken (input_audio_buffer.clear)
    fn clear(&self);
    /// answer now (response.create), the user's audio so far taken as the turn
    fn respond(&self) -> Result<()>;
    /// stop the reply being made (response.cancel)
    fn cancel(&self);
    /// the client played only `audio_ms` of a reply (conversation.item.truncate): what it heard is what is kept
    fn truncate(&self, response: &str, audio_ms: u64);
    /// a function call's result (conversation.item.create of a function_call_output); the model answers from it
    fn tool_output(&self, call_id: &str, output: &str) -> Result<()>;
    /// a turn given as text (conversation.item.create of a message): "user" or "assistant"
    fn add_text(&self, role: &str, text: &str) -> Result<()>;
    /// the next event, waiting at most `wait` (None: nothing yet)
    fn next(&self, wait: std::time::Duration) -> Option<RealtimeEvent>;
    /// the end of the conversation (its threads stop)
    fn close(&self);
}

/// The runtime one audio architecture brings
pub trait AudioEngine: Send + Sync {
    /// a full-duplex speech model's live conversation (None: it does not converse)
    fn realtime(&self) -> Option<Realtime> {
        None
    }
    /// a live conversation with these settings
    fn converse(&self, _s: &RealtimeSession) -> Result<Box<dyn Conversation>> {
        Err(Error(format!("{} does not hold live conversations (realtime needs a full-duplex speech model: sophon-realtime, haru)", self.arch())))
    }
    /// its architecture (the registry entry's "arch")
    fn arch(&self) -> &'static str;
    fn defaults(&self) -> Defaults;
    /// whether it sings words (`AudioRequest::lyrics`)
    fn lyrics(&self) -> bool {
        false
    }
    /// whether it makes a song from a recording (`AudioRequest::source`: a cover, a repaint, an extension)
    fn sources(&self) -> bool {
        false
    }
    /// a speech engine's voices and abilities (None: not speech - songs, sounds)
    fn speech(&self) -> Option<Speech> {
        None
    }
    /// inline markup in a speech text that the server passes through as written: regular expressions of the spans its
    /// speech normalisation (brackets as pauses, symbols as words) leaves alone - tags the model performs
    /// (`\[laughter\]`), as a model card's `annotations[].keep` states them; empty: none (the whole text normalised)
    fn markup(&self) -> Vec<String> {
        Vec::new()
    }
    /// the options it takes beyond the request's fields (its kind's `options`)
    fn options(&self) -> &'static [EngineOption] {
        &[]
    }
    /// seconds the load took
    fn load_seconds(&self) -> f64;
    /// make the request's sound, reporting as it goes; an error from `progress` stops it (a cancel)
    fn generate(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio>;
    /// whether it edits a recording's speech (`edit`: audio.edit, capability speech_edit)
    fn edits(&self) -> bool {
        false
    }
    /// change the words of a recording: the recording, what it says (the caller's transcript) and what it should say;
    /// the answer is the whole recording with the changed words said anew in its voice, the rest kept
    fn edit(&self, _req: &EditRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Edited> {
        Err(Error(format!("{} does not edit speech (audio.edit needs a speech model whose card says edit: zonos3-mini)", self.arch())))
    }
    /// a voice isolator's look-ahead positions (None: it does not take voices from recordings; `isolate`: audio.isolate)
    fn isolator(&self) -> Option<Isolator> {
        None
    }
    /// a voice converter's limits (None: it does not re-speak recordings; `convert`: audio.styletransfer)
    fn converter(&self) -> Option<Converter> {
        None
    }
    /// the source recording's words and timing re-spoken in the target's voice (a voice converter)
    fn convert(&self, _req: &ConvertRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Audio> {
        Err(Error(format!("{} does not convert voices (audio.styletransfer needs a voice converter: cosyvoice3-vc)", self.arch())))
    }
    /// the voice of a recording and its background, aligned with it at its rate (a voice isolator)
    fn isolate(&self, _req: &IsolateRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Isolated> {
        Err(Error(format!("{} does not isolate voices (audio.isolate needs a voice isolator: voice-isolator)", self.arch())))
    }
    /// a recogniser's languages and abilities (None: it makes sound, it does not listen)
    fn recogniser(&self) -> Option<Recogniser> {
        None
    }
    /// write a recording down (a recogniser), reporting as it goes; an error from `progress` stops it
    fn transcribe(&self, _req: &TranscribeRequest, _progress: &mut dyn FnMut(Step) -> Result<()>) -> Result<Transcript> {
        Err(Error(format!("{} makes sound; it does not transcribe (audio.transcribe needs a recogniser: whisper)", self.arch())))
    }
    /// the score (ABC) the last song was sung over, for an engine that writes one first (YuE2): given back with the
    /// same seed and style and new words, the song keeps its melody
    fn score(&self) -> Option<String> {
        None
    }
    /// how many requests it makes together: `generate` is then called from that many threads at once (an engine
    /// that batches advances them in the same steps - several clips a frame); 1: one at a time
    fn batch(&self) -> usize {
        1
    }
    /// whether `generate_streamed` hands the sound out as it is made (not all of it at the end)
    fn streams(&self) -> bool {
        false
    }
    /// `generate`, the samples handed to `chunk` as they are made, in order: together they are the answer's samples
    /// (the same as `generate` makes for the request); an error from `chunk` stops it (the client gone). An engine
    /// that does not stream hands out the whole sound at the end
    fn generate_streamed(&self, req: &AudioRequest, progress: &mut dyn FnMut(Step) -> Result<()>, chunk: &mut dyn FnMut(&[f32]) -> Result<()>)
                         -> Result<Audio> {
        let a = self.generate(req, progress)?;
        chunk(&a.samples)?;
        Ok(a)
    }
    /// lines for `status`: its GPUs, memory, what is loaded where
    fn report(&self) -> Vec<String> {
        Vec::new()
    }
}

/// How an engine loads: its files, its GPUs, the options, a log
pub type LoadFn = fn(&ModelFiles, &[Arc<Gpu>], &LoadOptions, &mut dyn FnMut(String)) -> Result<Box<dyn AudioEngine>>;

/// An engine's registry entry
pub struct AudioKind {
    /// the architectures it serves (a registry entry's "arch")
    pub archs: &'static [&'static str],
    /// what it is
    pub name: &'static str,
    /// the file roles it needs (a role ending in `*`: one or more, `<role>-1`, `<role>-2` ... - a sharded file)
    pub roles: &'static [&'static str],
    pub load: LoadFn,
    /// the options it takes (`--opt-NAME`: nextsycl_core::options) - at load as the variables they name (in
    /// `LoadOptions::settings` too), per request in `AudioRequest::extra`
    pub options: &'static [EngineOption],
}

/// The entry of `kinds` serving `arch`
pub fn kind_for<'k>(kinds: &'k [AudioKind], arch: &str) -> std::result::Result<&'k AudioKind, String> {
    kinds.iter().find(|k| k.archs.contains(&arch)).ok_or_else(|| {
        let known: Vec<&str> = kinds.iter().flat_map(|k| k.archs.iter().copied()).collect();
        format!("audio architecture {arch:?} has no engine here (known: {})", known.join(", "))
    })
}

/// The files of a sharded role, in order: `role` itself, or `role-1`, `role-2` ...
pub fn shards(files: &ModelFiles, role: &str) -> Vec<PathBuf> {
    if let Some(p) = files.get(role) {
        return vec![p.clone()];
    }
    (1..).map_while(|i| files.get(&format!("{role}-{i}")).cloned()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_builtin_voice_is_named_by_its_key_or_first_name() {
        let v: Vec<String> = ["tara_bay_area_f", "matt_boston_m", "mattheus_brazil_m", "Vivian", "leo_a", "leo_b"].iter().map(|s| s.to_string()).collect();
        assert_eq!(builtin_voice(&v, "tara").as_deref(), Some("tara_bay_area_f"));
        assert_eq!(builtin_voice(&v, "TARA_bay_area_f").as_deref(), Some("tara_bay_area_f"));
        assert_eq!(builtin_voice(&v, "Matt").as_deref(), Some("matt_boston_m"));
        assert_eq!(builtin_voice(&v, "vivian").as_deref(), Some("Vivian"));
        // shared first names and unknown names are no voice
        assert_eq!(builtin_voice(&v, "leo"), None);
        assert_eq!(builtin_voice(&v, "anna"), None);
        assert_eq!(builtin_voice(&v, " "), None);
    }

    #[test]
    fn a_wav_has_its_header_and_info() {
        let a = Audio { rate: 44100, channels: 2, samples: vec![0.0, 1.0, -1.0, 0.5] };
        let w = a.wav(&[("INAM", "x")]);
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([w[4], w[5], w[6], w[7]]) as usize, w.len() - 8);
        let d = w.windows(4).position(|x| x == b"data").unwrap();
        assert_eq!(u32::from_le_bytes([w[d + 4], w[d + 5], w[d + 6], w[d + 7]]), 8);
        assert_eq!(i16::from_le_bytes([w[d + 10], w[d + 11]]), 32767);
        assert!(w.windows(4).any(|x| x == b"INAM"));
        let p = std::env::temp_dir().join(format!("nsaudio-{}.wav", std::process::id()));
        a.write_wav(&p, &[("INAM", "a song"), ("ICMT", "{\"seed\":7}")]).unwrap();
        let (info, secs) = wav_info(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(info, vec![("INAM".to_string(), "a song".to_string()), ("ICMT".to_string(), "{\"seed\":7}".to_string())]);
        // and back: the two channels mixed
        let (s, rate) = decode_wav(&w).unwrap();
        assert_eq!(rate, 44100);
        assert_eq!(s.len(), 2);
        assert!((s[0] - 0.5).abs() < 1e-3 && (s[1] + 0.25).abs() < 1e-3);
        assert!((secs - 2.0 / 44100.0).abs() < 1e-9);
        // or kept
        let k = read_audio(&w).unwrap();
        assert_eq!((k.rate, k.channels, k.samples.len()), (44100, 2, 4));
        assert!((k.samples[1] - 1.0).abs() < 1e-3 && (k.samples[2] + 1.0).abs() < 1e-3);
    }

    #[test]
    fn a_float_wav_keeps_samples_past_full_scale() {
        let a = Audio { rate: 48000, channels: 1, samples: vec![0.0, 1.5, -2.25, 0.125] };
        let w = a.wav_f32(&[("ICMT", "{}")]);
        assert_eq!(u32::from_le_bytes([w[4], w[5], w[6], w[7]]) as usize, w.len() - 8);
        let back = read_wav(&w).unwrap();
        assert_eq!((back.rate, back.channels), (48000, 1));
        assert_eq!(back.samples, a.samples);
        let p = std::env::temp_dir().join(format!("nsaudio-f32-{}.wav", std::process::id()));
        std::fs::write(&p, &w).unwrap();
        let (info, secs) = wav_info(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(info, vec![("ICMT".to_string(), "{}".to_string())]);
        assert!((secs - 4.0 / 48000.0).abs() < 1e-12);
    }

    #[test]
    fn shards_are_found_in_order() {
        let mut f = ModelFiles::new();
        f.insert("lm-2".into(), "b".into());
        f.insert("lm-1".into(), "a".into());
        assert_eq!(shards(&f, "lm"), vec![PathBuf::from("a"), PathBuf::from("b")]);
        f.insert("v".into(), "c".into());
        assert_eq!(shards(&f, "v"), vec![PathBuf::from("c")]);
    }
}
