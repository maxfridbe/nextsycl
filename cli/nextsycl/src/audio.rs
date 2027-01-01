//! `nextsycl audio ...`: the audio commands. `gen` runs the engine in this process (inside the image); `check`
//! compares an engine's stages with a reference's dumps.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use nextsycl_audio::{AudioRequest, ModelFiles};
use nextsycl_models::{config::Config, registry as models};
use serde_json::Value;

const USAGE: &str = "nextsycl audio gen \"<description>\" [--lyrics TEXT | --lyrics-file FILE] [--model ID | --dir DIR] [--seconds N] [--steps N]
                   [--cfg X] [--seed N] [--set NAME=VALUE]... [--opt-NAME VALUE]... [--out FILE|DIR] [--gpu N | --gpus A,B]
nextsycl audio gen \"<text to say>\" --model qwen3-tts-... [--voice NAME] [--language L] [--instructions TEXT]
                   [--ref-audio FILE.wav [--ref-text TEXT]] [--cfg X] [--seconds N] [--seed N] [--out FILE|DIR]   (speech)
nextsycl audio gen \"Speaker 1: ...\\nSpeaker 2: ...\" --model vibevoice-1.5b [--ref-audio S1.wav --ref-audio S2.wav ... |
                   --voices NAME,NAME ...]   (a multi-speaker script: a recording or saved voice a speaker, in order)
nextsycl audio gen \"<style>\" --model yue2-3b-q8 --lyrics-file FILE [--opt-cot full|melody|off] [--abc-file SCORE.abc]   (a song over a
                   score: a cover's melody, or an earlier song's .abc with new words; its own score saved beside it)
nextsycl audio gen \"<new style>\" --model yue2-3b-q8 --source RECORDING --lyrics-file ITS-WORDS [--opt-cot melody|full]   (a cover: the
                   recording's score by SheetSage2 sung in the new style with the words given; --opt-score-only true: only the score, RECORDING's .abc)
nextsycl audio gen \"<description>\" --model acestep-1.5 --source FILE --opt-task cover | repaint | edit | lego [--opt-repaint-start S]
                   [--opt-repaint-end S] [--opt-cover-strength X] [--opt-source-lyrics TEXT] ...   (a song made from a recording)
nextsycl audio gen \"<persona or card>\" --model haru-4b --source USER.wav --ref-audio VOICE.wav [--opt-stereo 1]   (Haru-4B
                   offline: its side of a conversation with the recording, as long as it, in the voice given; no --source: --seconds of it alone)
nextsycl audio serve [MODEL] [--port 8087] [--host 127.0.0.1] [--gpu N | --gpus A,B] [--set NAME=VALUE]... [--wfe] [--out DIR] [--cors ORIGIN]
nextsycl audio start [serve's options] [--slot N]   (in the background; slot N: another server beside the first) | ps | logs [-f] | stop  [--slot N]
nextsycl audio voice list                                   the saved voices (spoken by name: --voice NAME, \"voice\": NAME)
nextsycl audio voice add NAME --sample FILE [--text \"what it says\"] [--description D] [--language L] [--replace]
                   a voice cloned from a recording (WAV, MP3, FLAC, Ogg, M4A; 3-15 s of one speaker)
nextsycl audio voice design NAME --instructions \"the voice\" [--text \"what the sample says\"] [--language L] [--seed N] [--replace]
                   a voice made up from a description (the front door's voice-design model reads a sample)
nextsycl audio voice enroll NAME [--arch voxtral-tts|libra-tts] [--gpu N] [--steps 2000] [--replace] [--direct]
                   a saved voice fitted for Voxtral TTS (experimental: no encoder in its open weights; its codes fitted through the
                   decoder on GPU N, Rust + SYCL; [--relax 0.5] [--lr 0.05] [--commit 0.25] [--seconds 15] [--seed 0]) - a front-door
                   job that waits for a card like a load (audio.voices.enroll); --direct: here, now (the door runs that). --arch libra-tts:
                   Libra-TTS's voice row fitted on GPU N in seconds (Rust + SYCL; [--lr 0.01] [--residual 0.5] [--init-voice V])
nextsycl audio voxtral-fit --audio FILE --out CODES.npy [--report R.json] [--steps 2000] [--relax 0.5] [--lr 0.05] [--seconds 15] [--seed 0]
                   [--mode 0] [--gpu N] [--dir D | --model ID | --gguf FILE]   (Voxtral's enrolment of any recording; CODES.wav: the decoder's
                   speech of the codes) | --decode CODES.npy --out FILE.wav [--audio REF] (the fit's decoder on given codes) | --check-kernels
nextsycl audio libra-fit --clips CLIPS.json --out ROW.npy [--report R.json] [--codes DIR] [--save-codes DIR] [--plan P.json] [--init X.npy | --init-voice V]
                   [--steps 150] [--lr 0.01] [--residual 0.5] [--frames-per-step 1500] [--seed 0] [--gpu N] [--dir D | --model ID]
                   (Libra's enrolment over recordings: the reference fit's command line, on the GPU)
nextsycl audio voice rm NAME            (addvoice / clonevoice NAME ... = voice add; designvoice = voice design)
nextsycl audio transcribe FILE [--model ID | --dir DIR] [--language L] [--translate] [--no-words] [--prompt TEXT] [--opt-NAME VALUE]...
                   [--json] [--gpu N]   (speech to text: a recogniser, whisper-large-v3-turbo; any rate, WAV, MP3, FLAC, Ogg, M4A)
nextsycl audio isolate FILE [--model ID | --dir DIR] [--lookahead-ms 0|20|40] [--chunk-seconds S] [--overlap-seconds S] [--out DIR]
                   [--repeat N] [--opt-NAME VALUE]... [--gpu N]   (a voice isolator: FILE-voice.wav and FILE-background.wav, float, at its rate)
nextsycl audio convert SOURCE (--target FILE | --voice NAME) [--model ID | --dir DIR] [--seed N] [--out FILE] [--repeat N] [--opt-NAME VALUE]... [--gpu N]
                   (a voice converter: SOURCE re-spoken in the target voice, SOURCE-converted.wav, float, 24 kHz)
nextsycl audio check --gate --dir DIR --logits-out FILE --gen-out FILE [--gpu N]  (Drama 3)
nextsycl audio check <dump dir> [--model ID | --dir DIR] [--stages ar,dit,voc,chunks | prompt,frames,codec,speed | mel,encoder,logits,transcribe | prompt,lm,head,codec,run | text,prompt,spk,venc,prefill,steps,decode | prompt,frames,flow,codec | tokens,speaker,redae,prefill,dit,patches,codec | tokens,speaker,frontend,vae,prefill,patches,free,codec,speed | ids,codes,prefix,prefill,frames,codec | mel,ear,lm,check,write | mel,tower,ids,text,vae,dit,sample | talker,speak | prompt,encode,pass,run,codec,post | codec,prompt,frames,speed | prompt,lm,forced,decoder,speaker,encoder,stream,align,edit | vaebench --source SONG [--against EARLIER-DIR]] [--gpu N | --gpus A,B]
nextsycl audio engines | selftest [--gpu N]";

/// The audio engines this program has (audio/<arch>)
pub fn engines() -> Vec<nextsycl_audio::AudioKind> {
    vec![nextsycl_audio_minimaxmusic3::kind(), nextsycl_audio_qwen3tts::kind(), nextsycl_audio_qwen3tts::libra::kind(), nextsycl_audio_voxcpm2::kind(), nextsycl_audio_auk::kind(), nextsycl_audio_ming3::kind(), nextsycl_audio_cosyvoice::kind(), nextsycl_audio_seedvc::kind(), nextsycl_audio_breezetts2::kind(),
         nextsycl_audio_vibevoice::kind(), nextsycl_audio_s2pro::kind(), nextsycl_audio_drama3::kind(), nextsycl_audio_omnivoice::kind(),
         nextsycl_audio_voxtraltts::kind(), nextsycl_audio_whisper::kind(), nextsycl_audio_acestep::kind(), nextsycl_audio_yue2::kind(), nextsycl_audio_sophon::kind(), nextsycl_audio_haru::kind(),
         nextsycl_audio_zonos3::kind(), nextsycl_audio_voiceisolator::kind(), nextsycl_audio_fireredtts3::kind(), nextsycl_audio_gepard::kind(), nextsycl_audio_dotstts::kind(), nextsycl_audio_mosssfx::kind(), nextsycl_audio_example::kind()]
}

fn opt<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// The registered audio model `id` (or the first one), or `--dir`: a checkpoint's directory as downloaded (MiniMax
/// Music 3's diffusers layout, or Qwen3-TTS's: its config.json and speech_tokenizer/): (entry, files by role)
fn model(cfg: &Config, args: &[String]) -> Result<(Value, ModelFiles), String> {
    if let Some(d) = opt(args, "--dir") {
        let dir = Path::new(d);
        let whisper = std::fs::read_to_string(dir.join("config.json")).is_ok_and(|c| c.contains("\"model_type\": \"whisper\""));
        let sophon = std::fs::read_to_string(dir.join("config.json")).is_ok_and(|c| c.contains("sophon_realtime"));
        let haru = std::fs::read_to_string(dir.join("config.json")).is_ok_and(|c| c.contains("\"model_type\": \"haru\""));
        let zonos3 = ["backbone-ptq-edit.gguf", "backbone-ptq.gguf", "backbone-f16.gguf"].iter().any(|f| dir.join(f).is_file());
        let isolator = ["denoiser.safetensors", "denoiser_realtime.safetensors"].iter().any(|f| dir.join(f).is_file());
        let libra = std::fs::read_to_string(dir.join("config.json")).is_ok_and(|c| c.contains("\"model_type\": \"libra-tts\""));
        let auk = dir.join("auk_base.safetensors").is_file();
        let ming3 = dir.join("campplus.onnx").is_file() && dir.join("model.safetensors").is_file();
        let cosyvoice = dir.join("flow.pt").is_file() && dir.join("hift.pt").is_file() && dir.join("speech_tokenizer_v3.onnx").is_file();
        let seedvc = dir.join("DiT_f0_44k.pth").is_file() && dir.join("rmvpe.pt").is_file();
        let gepard = dir.join("gepard_config.json").is_file();
        let dotstts = dir.join("latent_stats.pt").is_file() && dir.join("vocoder.safetensors").is_file();
        let mosssfx = dir.join("vae/vae_128d_48k.pth").is_file() && dir.join("transformer").is_dir();
        let (arch, files) = if mosssfx {
            (nextsycl_audio_mosssfx::ARCH, nextsycl_audio_mosssfx::files_in(dir).map_err(|e| e.0)?)
        } else if gepard {
            (nextsycl_audio_gepard::ARCH, nextsycl_audio_gepard::files_in(dir).map_err(|e| e.0)?)
        } else if dotstts {
            (nextsycl_audio_dotstts::ARCH, nextsycl_audio_dotstts::files_in(dir).map_err(|e| e.0)?)
        } else if auk {
            (nextsycl_audio_auk::ARCH, nextsycl_audio_auk::files_in(dir).map_err(|e| e.0)?)
        } else if seedvc {
            (nextsycl_audio_seedvc::ARCH, nextsycl_audio_seedvc::files_in(dir).map_err(|e| e.0)?)
        } else if cosyvoice {
            (nextsycl_audio_cosyvoice::ARCH, nextsycl_audio_cosyvoice::files_in(dir).map_err(|e| e.0)?)
        } else if ming3 {
            (nextsycl_audio_ming3::ARCH, nextsycl_audio_ming3::files_in(dir).map_err(|e| e.0)?)
        } else if libra {
            (nextsycl_audio_qwen3tts::libra::ARCH, nextsycl_audio_qwen3tts::libra::files_in(dir).map_err(|e| e.0)?)
        } else if isolator {
            (nextsycl_audio_voiceisolator::ARCH, nextsycl_audio_voiceisolator::files_in(dir).map_err(|e| e.0)?)
        } else if haru {
            (nextsycl_audio_haru::ARCH, nextsycl_audio_haru::files_in(dir).map_err(|e| e.0)?)
        } else if zonos3 {
            (nextsycl_audio_zonos3::ARCH, nextsycl_audio_zonos3::files_in(dir).map_err(|e| e.0)?)
        } else if whisper {
            (nextsycl_audio_whisper::ARCH, nextsycl_audio_whisper::files_in(dir).map_err(|e| e.0)?)
        } else if sophon {
            (nextsycl_audio_sophon::ARCH, nextsycl_audio_sophon::files_in(dir).map_err(|e| e.0)?)
        } else if std::fs::read_dir(dir).into_iter().flatten().flatten().any(|e| e.file_name().to_string_lossy().starts_with("yue2-lm-")) {
            (nextsycl_audio_yue2::ARCH, nextsycl_audio_yue2::files_in(dir).map_err(|e| e.0)?)
        } else if dir.join("acestep-v15-turbo").is_dir() {
            (nextsycl_audio_acestep::ARCH, nextsycl_audio_acestep::files_in(dir).map_err(|e| e.0)?)
        } else if let Ok(f) = nextsycl_audio_breezetts2::files_in(dir) {
            (nextsycl_audio_breezetts2::ARCH, f)
        } else if let Ok(f) = nextsycl_audio_vibevoice::files_in(dir) {
            (nextsycl_audio_vibevoice::ARCH, f)
        } else if let Ok(f) = nextsycl_audio_drama3::files_in(dir) {
            (nextsycl_audio_drama3::ARCH, f)
        } else if let Ok(f) = nextsycl_audio_s2pro::files_in(dir) {
            (nextsycl_audio_s2pro::ARCH, f)
        } else if let Ok(f) = nextsycl_audio_omnivoice::files_in(dir) {
            (nextsycl_audio_omnivoice::ARCH, f)
        } else if let Ok(f) = nextsycl_audio_voxtraltts::files_in(dir) {
            (nextsycl_audio_voxtraltts::ARCH, f)
        } else if let Ok(f) = nextsycl_audio_fireredtts3::files_in(dir) {
            (nextsycl_audio_fireredtts3::ARCH, f)
        } else if dir.join("audiovae.pth").exists() {
            (nextsycl_audio_voxcpm2::ARCH, nextsycl_audio_voxcpm2::files_in(dir).map_err(|e| e.0)?)
        } else if dir.join("speech_tokenizer").is_dir() {
            (nextsycl_audio_qwen3tts::ARCH, nextsycl_audio_qwen3tts::files_in(dir).map_err(|e| e.0)?)
        } else {
            (nextsycl_audio_minimaxmusic3::ARCH, nextsycl_audio_minimaxmusic3::files_in(dir).map_err(|e| e.0)?)
        };
        let id = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        return Ok((serde_json::json!({"id": id, "kind": "audio", "arch": arch, "env": {}}), files));
    }
    let all = models::all(cfg)?;
    let m = match opt(args, "--model") {
        Some(id) => all.into_iter().find(|m| m["id"] == id).ok_or_else(|| format!("no model {id} (nextsycl models search --kind audio)"))?,
        None => all.into_iter().find(|m| models::kind_of(m) == "audio").ok_or("no audio model (nextsycl models pull minimax-music3)")?,
    };
    if models::kind_of(&m) != "audio" {
        return Err(format!("{} is a {} model, not an audio one", m["id"].as_str().unwrap_or("?"), models::kind_of(&m)));
    }
    // not while its files move to another drive (nextsycl models move)
    crate::drives::not_moving(cfg, m["id"].as_str().unwrap_or(""))?;
    let files: ModelFiles = m["files"].as_object().into_iter().flatten().filter_map(|(r, p)| Some((r.clone(), PathBuf::from(p.as_str()?)))).collect();
    Ok((m, files))
}

/// The load options: the registry entry's settings, `--set NAME=VALUE`s, the --opt-NAMEs taken at load
fn options(m: &Value, args: &[String]) -> Result<nextsycl_audio::LoadOptions, String> {
    let mut settings = std::collections::BTreeMap::new();
    for (k, v) in m["env"].as_object().into_iter().flatten() {
        if let Some(v) = v.as_str() {
            settings.insert(k.clone(), v.to_string());
        }
    }
    for (i, a) in args.iter().enumerate() {
        if a == "--set" {
            let (k, v) = args.get(i + 1).and_then(|x| x.split_once('=')).ok_or("--set NAME=VALUE")?;
            settings.insert(k.to_string(), v.to_string());
        }
    }
    let ks = engines();
    let k = nextsycl_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    // the --opt-NAMEs for the load: a request's own (a song's bpm, task ...) are left for the request
    let request_only = |n: &str| k.options.iter().any(|o| (o.name == n || o.env == n) && o.at == nextsycl_core::At::Request);
    let load: nextsycl_core::options::Given = super::engine_opts().iter().filter(|(n, _)| !request_only(n)).map(|(a, b)| (a.clone(), b.clone())).collect();
    for (var, v) in nextsycl_core::options::resolve(&load, k.options, nextsycl_core::At::Load, k.name)? {
        settings.insert(var, v);
    }
    // the silo variant's settings (every GPU of the process matching it): below all of the above (CONTRIBUTING rule 6)
    for line in nextsycl_core::variant_settings_into(k.archs, &[], k.options, &mut settings).map_err(|e| e.0)? {
        eprintln!("{line}");
    }
    Ok(nextsycl_audio::LoadOptions { settings })
}

fn gpu(args: &[String]) -> Result<Arc<nextsycl_core::Gpu>, String> {
    let i: usize = opt(args, "--gpu").and_then(|v| v.parse().ok()).unwrap_or(0);
    nextsycl_core::Gpu::open(i).map_err(|e| e.0)
}

/// The GPUs an engine loads on: `--gpus A,B` (an engine that splits itself across cards: MiniMax Music's language
/// model on A, its flow and decoder on B), else `--gpu N`
fn gpus(args: &[String]) -> Result<Vec<Arc<nextsycl_core::Gpu>>, String> {
    match opt(args, "--gpus") {
        Some(l) => l.split(',').map(|x| {
            let i: usize = x.trim().parse().map_err(|_| format!("--gpus {l}: GPU indices, comma-separated"))?;
            nextsycl_core::Gpu::open(i).map_err(|e| e.0)
        }).collect(),
        None => Ok(vec![gpu(args)?]),
    }
}

fn num<T: std::str::FromStr>(args: &[String], k: &str) -> Result<Option<T>, String> {
    opt(args, k).map(|s| s.parse().map_err(|_| format!("{k}: {s}?"))).transpose()
}

fn gen(cfg: &Config, args: &[String]) -> Result<(), String> {
    let prompt = args.first().filter(|p| !p.starts_with("--")).ok_or(USAGE)?.clone();
    let lyrics = match (opt(args, "--lyrics"), opt(args, "--lyrics-file")) {
        (Some(l), _) => Some(l.replace("\\n", "\n")),
        (None, Some(f)) => Some(std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?),
        (None, None) => None,
    };
    nextsycl_core::use_kind("audio");
    let (m, files) = model(cfg, args)?;
    let ks = engines();
    let k = nextsycl_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let g = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    let seed: u64 = num(args, "--seed")?.unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_nanos() as u64 % 100_000).unwrap_or(0)
    });
    let mut voice = opt(args, "--voice").map(str::to_string);
    // a multi-speaker script's voices: --ref-audio once a speaker (speaker 1's first), or --voices NAME,NAME (saved)
    let recordings: Vec<&str> = args.windows(2).filter(|w| w[0] == "--ref-audio").map(|w| w[1].as_str()).collect();
    let read_ref = |f: &str, text: Option<String>| -> Result<nextsycl_audio::Reference, String> {
        let b = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
        let (samples, rate) = nextsycl_audio::decode_audio(&b).map_err(|e| format!("{f}: {e}"))?;
        Ok(nextsycl_audio::Reference { samples, rate, text, words: Vec::new() })
    };
    let mut references = Vec::new();
    let transcripts: Vec<_> = args.windows(2).filter(|w| w[0] == "--ref-text").map(|w| w[1].clone()).collect();
    if e.arch() == nextsycl_audio_drama3::ARCH && recordings.len() != transcripts.len() {
        return Err("Drama 3 needs one --ref-text for each --ref-audio, in speaker order".into());
    }
    for (i, f) in recordings.iter().enumerate().skip(1) {
        references.push(read_ref(f, transcripts.get(i).cloned())?);
    }
    let mut saved: Vec<String> = opt(args, "--voices").map(|v| v.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()).unwrap_or_default();
    if !saved.is_empty() {
        if !recordings.is_empty() || voice.is_some() {
            return Err("--voices names every speaker's saved voice: not with --voice or --ref-audio".into());
        }
        if e.speech().is_none_or(|sp| sp.speakers < saved.len()) {
            return Err(format!("--voices: {} voices, and {} speaks {} at most", saved.len(), m["id"].as_str().unwrap_or("this model"),
                               e.speech().map_or(0, |sp| sp.speakers.max(1))));
        }
        let lib = nextsycl_serve::voices::Library::of(&out_dir(cfg, &[]));
        for v in saved.iter().skip(1) {
            references.push(lib.reference(v)?);
        }
        voice = Some(saved.remove(0));
    }
    if !references.is_empty() && e.speech().is_none_or(|sp| sp.speakers < references.len() + 1) {
        return Err(format!("{} recordings, and {} speaks one voice (a model of several speakers: vibevoice-1.5b)", references.len() + 1,
                           m["id"].as_str().unwrap_or("this model")));
    }
    let reference = match recordings.first() {
        Some(f) => Some(read_ref(f, opt(args, "--ref-text").map(str::to_string))?),
        // a saved voice: its recording and transcript (for a model that clones)
        None => match (&voice, e.speech()) {
            (Some(v), Some(sp)) if !sp.voices.iter().any(|x| x.eq_ignore_ascii_case(v)) => {
                let lib = nextsycl_serve::voices::Library::of(&out_dir(cfg, &[]));
                if lib.get(v).is_none() {
                    return Err(format!("voice {v}: not one of the model's ({}) nor a saved one (nextsycl audio voice list)", sp.voices.join(", ")));
                }
                if !sp.clone {
                    return Err(format!("voice {v} is a saved voice: speak it with a model that clones (--model qwen3-tts-base)"));
                }
                let r = lib.reference(v)?;
                voice = None;
                Some(r)
            }
            _ => None,
        },
    };
    // the request's own --opt-NAMEs (those taken at load went into the load options)
    let mut given: nextsycl_core::options::Given = nextsycl_core::options::given(args).into_iter()
        .filter(|(n, _)| k.options.iter().any(|o| (o.name == n.as_str() || o.env == n.as_str()) && o.at != nextsycl_core::At::Load)).collect();
    // a score from a file (YuE2's abc: a cover's melody, or an earlier song's score with new words)
    if let Some(f) = opt(args, "--abc-file") {
        given.insert("abc".into(), std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?);
    }
    nextsycl_core::options::resolve(&given, k.options, nextsycl_core::At::Request, k.name)?;
    let mut req = AudioRequest {
        prompt: prompt.clone(),
        lyrics: lyrics.clone(),
        seconds: num(args, "--seconds")?,
        steps: num(args, "--steps")?,
        cfg: num(args, "--cfg")?,
        seed,
        extra: nextsycl_core::options::by_name(&given, k.options),
        voice: voice.clone(),
        language: opt(args, "--language").map(str::to_string),
        instructions: opt(args, "--instructions").map(str::to_string),
        reference,
        references,
        source: match opt(args, "--source") {
            Some(f) => Some(nextsycl_audio::read_audio(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?).map_err(|e| format!("{f}: {e}"))?),
            None => None,
        },
    };
    if req.source.is_some() && !e.sources() {
        return Err(format!("--source: {} makes no song from a recording (acestep does: --opt-task cover | repaint | edit; yue2 with its sheetsage file: a cover)", e.arch()));
    }
    // the card's steps and guidance are the model's settings (as the server applies them)
    let card = nextsycl_serve::audio::CardDefaults::from_entry(&m)?;
    card.fill(e.defaults(), &mut req);
    let t0 = std::time::Instant::now();
    // frames a second of sound: speech 12.5 (S2 Pro 21.5), songs 25
    let fps = match e.arch() {
        "voxcpm2" => 6.25,
        nextsycl_audio_auk::ARCH => nextsycl_audio_auk::LPS as f64,
        "vibevoice" => 7.5,
        nextsycl_audio_fireredtts3::ARCH => nextsycl_audio_fireredtts3::PPS as f64,
        nextsycl_audio_gepard::ARCH => nextsycl_audio_gepard::FPS as f64,
        nextsycl_audio_dotstts::ARCH => nextsycl_audio_dotstts::PPS as f64,
        nextsycl_audio_drama3::ARCH => nextsycl_audio_drama3::FPS as f64,
        nextsycl_audio_s2pro::ARCH => nextsycl_audio_s2pro::FPS as f64,
        nextsycl_audio_omnivoice::ARCH => nextsycl_audio_omnivoice::FPS as f64,
        nextsycl_audio_zonos3::ARCH => nextsycl_audio_zonos3::FPS as f64,
        _ if e.speech().is_some() => 12.5,
        _ => 25.0,
    };
    let mut phase = "";
    let mut mark = 0f64;
    // each phase's time (the time up to a report is its phase's) and its last count, in the order first seen
    let mut spans: Vec<(&'static str, f64, u32)> = Vec::new();
    let mut last = 0f64;
    let audio = e.generate(&req, &mut |s| {
        if s.phase != phase {
            if !phase.is_empty() {
                eprintln!();
            }
            phase = s.phase;
            mark = s.seconds;
        }
        let i = spans.iter().position(|x| x.0 == s.phase).unwrap_or_else(|| {
            spans.push((s.phase, 0.0, 0));
            spans.len() - 1
        });
        spans[i].1 += s.seconds - last;
        spans[i].2 = s.at;
        last = s.seconds;
        let rate = if s.phase == "tokens" && s.seconds > mark { s.at as f64 / (s.seconds - mark) } else { 0.0 };
        match s.phase {
            "tokens" => eprint!("\rtokens {}/{} ({:.1} s of sound)  {rate:.1} frames/s  {:.0} s   ", s.at, s.of, s.at as f64 / fps, s.seconds),
            _ => eprint!("\r{} {}/{}  {:.0} s   ", s.phase, s.at, s.of, s.seconds),
        }
        Ok(())
    }).map_err(|e| e.0)?;
    eprintln!();
    // no sound, a score (yue2's score-only: a recording's transcription): the score alone, named for the recording
    if audio.samples.is_empty() {
        let sc = e.score().ok_or("the engine made neither sound nor a score")?;
        let stem = opt(args, "--source").and_then(|f| Path::new(f).file_stem()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "score".into());
        let path = match opt(args, "--out").map(PathBuf::from) {
            Some(o) if o.is_dir() => o.join(format!("{stem}.abc")),
            Some(o) => o.with_extension("abc"),
            None => PathBuf::from(format!("{stem}.abc")),
        };
        std::fs::write(&path, &sc).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("score {}  ({} lines in {:.1} s)", path.display(), sc.lines().count(), t0.elapsed().as_secs_f64());
        return Ok(());
    }
    let parts: Vec<String> = spans.iter().map(|(p, t, n)| {
        let t = *t;
        match *p {
            "tokens" => format!("tokens {n} frames in {t:.1} s ({:.1} frames/s)", *n as f64 / t.max(1e-9)),
            "flow" => format!("flow {n} steps in {t:.1} s"),
            "decode" => format!("decode {n} windows in {t:.1} s"),
            p => format!("{p} {t:.1} s"),
        }
    }).collect();
    eprintln!("{}", parts.join(" · "));
    let id = m["id"].as_str().unwrap_or("audio");
    let name = format!("{id}-{seed}.wav");
    let path = match opt(args, "--out").map(PathBuf::from) {
        Some(o) if o.is_dir() => o.join(name),
        Some(o) => o,
        None => PathBuf::from(name),
    };
    let comment = match e.speech() {
        Some(_) => format!("model {id}, seed {seed}, voice {}, language {}, instructions {}", req.voice.as_deref().unwrap_or("-"),
                           req.language.as_deref().unwrap_or("auto"), req.instructions.as_deref().unwrap_or("-")),
        None => format!("model {id}, seed {seed}, steps {}, cfg {}", req.steps.unwrap_or(card.over(e.defaults()).steps), req.cfg.unwrap_or(card.over(e.defaults()).cfg)),
    };
    let lyr = lyrics.unwrap_or_default();
    audio.write_wav(&path, &[("INAM", &prompt), ("ICMT", &comment), ("ILYR", &lyr)])?;
    println!("saved {}  ({:.1} s of sound in {:.1} s)", path.display(), audio.seconds(), t0.elapsed().as_secs_f64());
    // the score it sang over, beside it (--abc-file it with the same seed and style and new lyrics: the same melody)
    if let Some(sc) = e.score() {
        let p = path.with_extension("abc");
        std::fs::write(&p, sc).map_err(|e| format!("{}: {e}", p.display()))?;
        println!("score {}", p.display());
    }
    Ok(())
}

/// `nextsycl audio transcribe FILE`: the recording written down by a recogniser in this process (inside the image)
fn transcribe(cfg: &Config, args: &[String]) -> Result<(), String> {
    let file = args.first().filter(|p| !p.starts_with("--")).ok_or(USAGE)?.clone();
    nextsycl_core::use_kind("audio");
    let mut margs = args.to_vec();
    let all = models::all(cfg)?;
    // no model named: the first registered recogniser
    if opt(args, "--model").is_none() && opt(args, "--dir").is_none() {
        let m = all.iter().find(|m| m["arch"] == nextsycl_audio_whisper::ARCH).ok_or("no recogniser registered (nextsycl models pull whisper-large-v3-turbo)")?;
        margs.extend(["--model".to_string(), m["id"].as_str().unwrap_or("").to_string()]);
    }
    let (m, files) = model(cfg, &margs)?;
    let ks = engines();
    let k = nextsycl_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &gs, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    if e.recogniser().is_none() {
        return Err(format!("{} makes sound; transcribe needs a recogniser (--model whisper-large-v3-turbo)", m["id"].as_str().unwrap_or("?")));
    }
    let b = std::fs::read(&file).map_err(|e| format!("{file}: {e}"))?;
    let (samples, rate) = nextsycl_audio::decode_audio(&b).map_err(|e| format!("{file}: {e}"))?;
    let given: nextsycl_core::options::Given = nextsycl_core::options::given(args).into_iter()
        .filter(|(n, _)| k.options.iter().any(|o| (o.name == n.as_str() || o.env == n.as_str()) && o.at != nextsycl_core::At::Load)).collect();
    nextsycl_core::options::resolve(&given, k.options, nextsycl_core::At::Request, k.name)?;
    let req = nextsycl_audio::TranscribeRequest {
        samples,
        rate,
        language: opt(args, "--language").map(str::to_string),
        translate: args.iter().any(|a| a == "--translate"),
        words: !args.iter().any(|a| a == "--no-words"),
        prompt: opt(args, "--prompt").map(str::to_string),
        extra: nextsycl_core::options::by_name(&given, k.options),
    };
    let t0 = std::time::Instant::now();
    let t = e.transcribe(&req, &mut |s| {
        eprint!("\r{} {}/{} frames  {:.1} s   ", s.phase, s.at, s.of, s.seconds);
        Ok(())
    }).map_err(|e| e.0)?;
    eprintln!();
    let took = t0.elapsed().as_secs_f64();
    if args.iter().any(|a| a == "--json") {
        let timed = |v: &[nextsycl_audio::Timed]| -> Vec<serde_json::Value> {
            v.iter().map(|x| serde_json::json!({"start": x.start, "end": x.end, "text": x.text, "probability": x.probability})).collect()
        };
        println!("{}", serde_json::json!({"text": t.text, "language": t.language, "duration": t.duration, "took": took,
                                          "segments": timed(&t.segments), "words": timed(&t.words)}));
    } else {
        for s in &t.segments {
            println!("[{:8.2} - {:8.2}] {}", s.start, s.end, s.text);
        }
        eprintln!("{:.1} s of recording ({}) in {took:.1} s, {} segments, {} words", t.duration, t.language, t.segments.len(), t.words.len());
    }
    Ok(())
}

/// `audio convert SOURCE (--target FILE | --voice NAME)`: the source recording re-spoken in another voice (a voice converter) as a float WAV
fn convert(cfg: &Config, args: &[String]) -> Result<(), String> {
    let file = args.first().filter(|p| !p.starts_with("--")).ok_or(USAGE)?.clone();
    nextsycl_core::use_kind("audio");
    let mut margs = args.to_vec();
    // no model named: the first registered voice converter
    if opt(args, "--model").is_none() && opt(args, "--dir").is_none() {
        let all = models::all(cfg)?;
        let m = all.iter().find(|m| m["arch"] == nextsycl_audio_cosyvoice::ARCH).or_else(|| all.iter().find(|m| m["arch"] == nextsycl_audio_seedvc::ARCH))
            .ok_or("no voice converter registered (nextsycl models pull cosyvoice3-vc, or seed-vc-sing for singing)")?;
        margs.extend(["--model".to_string(), m["id"].as_str().unwrap_or("").to_string()]);
    }
    let (m, files) = model(cfg, &margs)?;
    let ks = engines();
    let k = nextsycl_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &gs, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    if e.converter().is_none() {
        return Err(format!("{} does not convert voices (--model cosyvoice3-vc or seed-vc-sing)", m["id"].as_str().unwrap_or("?")));
    }
    let read = |f: &str| -> Result<nextsycl_audio::Reference, String> {
        let b = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
        let (samples, rate) = nextsycl_audio::decode_audio(&b).map_err(|e| format!("{f}: {e}"))?;
        Ok(nextsycl_audio::Reference { samples, rate, text: None, words: Vec::new() })
    };
    let target = match (opt(args, "--target"), opt(args, "--voice")) {
        (Some(t), _) => read(t)?,
        (None, Some(v)) => {
            let lib = nextsycl_serve::voices::Library::of(&out_dir(cfg, args));
            lib.reference(v)?
        }
        (None, None) => return Err("audio convert needs the voice: --target FILE (a recording of it) or --voice NAME (a saved voice)".into()),
    };
    let source = read(&file)?;
    let secs = source.samples.len() as f64 / source.rate.max(1) as f64;
    let given: nextsycl_core::options::Given = nextsycl_core::options::given(args).into_iter()
        .filter(|(n, _)| k.options.iter().any(|o| (o.name == n.as_str() || o.env == n.as_str()) && o.at != nextsycl_core::At::Load)).collect();
    nextsycl_core::options::resolve(&given, k.options, nextsycl_core::At::Request, k.name)?;
    let seed: u64 = opt(args, "--seed").map(|v| v.parse().map_err(|_| format!("--seed {v}: a whole number"))).transpose()?.unwrap_or(0);
    let req = nextsycl_audio::ConvertRequest { source, target, out_rate: None, seed, extra: nextsycl_core::options::by_name(&given, k.options) };
    // the passes timed: --repeat N runs it N times (the first pays the kernels' first use)
    let repeat: usize = opt(args, "--repeat").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let mut out = None;
    for i in 0..repeat {
        let t0 = std::time::Instant::now();
        let r = e.convert(&req, &mut |s| {
            eprint!("\r{} {}/{}  {:.1} s   ", s.phase, s.at, s.of, s.seconds);
            Ok(())
        }).map_err(|e| e.0)?;
        let took = t0.elapsed().as_secs_f64();
        eprintln!("\rrun {}: {secs:.2} s of source in {took:.3} s: {:.1}x real time (RTF {:.3})", i + 1, secs / took, took / secs);
        out = Some(r);
    }
    let r = out.expect("one run at least");
    let stem = Path::new(&file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "clip".into());
    let p = match opt(args, "--out") {
        Some(o) if o.ends_with(".wav") => PathBuf::from(o),
        Some(o) => PathBuf::from(o).join(format!("{stem}-converted.wav")),
        None => PathBuf::from(format!("{stem}-converted.wav")),
    };
    if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let meta = serde_json::json!({"model": m["id"], "seed": seed}).to_string();
    std::fs::write(&p, r.wav_f32(&[("ICMT", &meta)])).map_err(|e| format!("{}: {e}", p.display()))?;
    eprintln!("converted: {}", p.display());
    Ok(())
}

/// `audio isolate FILE`: the recording's voice and background (a voice isolator) as float WAVs beside each other
fn isolate(cfg: &Config, args: &[String]) -> Result<(), String> {
    let file = args.first().filter(|p| !p.starts_with("--")).ok_or(USAGE)?.clone();
    nextsycl_core::use_kind("audio");
    let mut margs = args.to_vec();
    // no model named: the first registered isolator
    if opt(args, "--model").is_none() && opt(args, "--dir").is_none() {
        let all = models::all(cfg)?;
        let m = all.iter().find(|m| m["arch"] == nextsycl_audio_voiceisolator::ARCH).ok_or("no voice isolator registered (nextsycl models pull voice-isolator)")?;
        margs.extend(["--model".to_string(), m["id"].as_str().unwrap_or("").to_string()]);
    }
    let (m, files) = model(cfg, &margs)?;
    let ks = engines();
    let k = nextsycl_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let gs = gpus(args)?;
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &gs, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
    if e.isolator().is_none() {
        return Err(format!("{} does not isolate voices (--model voice-isolator)", m["id"].as_str().unwrap_or("?")));
    }
    let b = std::fs::read(&file).map_err(|e| format!("{file}: {e}"))?;
    let (samples, rate) = nextsycl_audio::decode_audio(&b).map_err(|e| format!("{file}: {e}"))?;
    let given: nextsycl_core::options::Given = nextsycl_core::options::given(args).into_iter()
        .filter(|(n, _)| k.options.iter().any(|o| (o.name == n.as_str() || o.env == n.as_str()) && o.at != nextsycl_core::At::Load)).collect();
    nextsycl_core::options::resolve(&given, k.options, nextsycl_core::At::Request, k.name)?;
    let num = |k: &str| opt(args, k).map(|v| v.parse::<f64>().map_err(|_| format!("{k} {v}: a number"))).transpose();
    let req = nextsycl_audio::IsolateRequest {
        samples,
        rate,
        out_rate: None,
        lookahead_ms: num("--lookahead-ms")?.map(|v| v as u32),
        chunk_seconds: num("--chunk-seconds")?,
        overlap_seconds: num("--overlap-seconds")?,
        extra: nextsycl_core::options::by_name(&given, k.options),
    };
    let secs = req.samples.len() as f64 / rate.max(1) as f64;
    // the passes timed: --repeat N runs it N times (the first pays the kernels' first use)
    let repeat: usize = opt(args, "--repeat").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let mut out = None;
    for i in 0..repeat {
        let t0 = std::time::Instant::now();
        let r = e.isolate(&req, &mut |s| {
            eprint!("\r{} {}/{}  {:.1} s   ", s.phase, s.at, s.of, s.seconds);
            Ok(())
        }).map_err(|e| e.0)?;
        let took = t0.elapsed().as_secs_f64();
        eprintln!("\rrun {}: {secs:.2} s of audio in {took:.3} s: {:.2} s a minute of audio, {:.1}x real time", i + 1, took * 60.0 / secs, secs / took);
        out = Some(r);
    }
    let r = out.expect("one run at least");
    let stem = Path::new(&file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "clip".into());
    let dir = PathBuf::from(opt(args, "--out").unwrap_or("."));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let meta = serde_json::json!({"model": m["id"], "lookahead_ms": r.lookahead_ms}).to_string();
    for (what, a) in [("voice", &r.voice), ("background", &r.background)] {
        let p = dir.join(format!("{stem}-{what}.wav"));
        std::fs::write(&p, a.wav_f32(&[("ICMT", &meta)])).map_err(|e| format!("{}: {e}", p.display()))?;
        eprintln!("{what}: {}", p.display());
    }
    Ok(())
}

fn check(cfg: &Config, args: &[String]) -> Result<(), String> {
    nextsycl_core::use_kind("audio");
    let (m, files) = model(cfg, args)?;
    let g = gpu(args)?;
    let mut log = |s: String| eprintln!("{s}");
    if args.iter().any(|arg| arg == "--gate") {
        if m["arch"] != nextsycl_audio_drama3::ARCH {
            return Err("audio check --gate supports Drama 3".into());
        }
        let logits = opt(args, "--logits-out").ok_or("--gate requires --logits-out")?;
        let codes = opt(args, "--gen-out").ok_or("--gate requires --gen-out")?;
        return nextsycl_audio_drama3::check::gate(&files, &g, Path::new(logits), Path::new(codes), &mut log).map_err(|e| e.0);
    }
    let dir = Path::new(args.first().filter(|a| !a.starts_with("--")).ok_or(USAGE)?);
    let worst = if m["arch"] == nextsycl_audio_qwen3tts::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,codec").split(',').collect();
        let e = nextsycl_audio_qwen3tts::Qwen3Tts::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_qwen3tts::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_qwen3tts::libra::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,codec").split(',').collect();
        let e = nextsycl_audio_qwen3tts::libra::Libra::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_qwen3tts::libra::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_voxcpm2::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,prefill,patches,vae").split(',').collect();
        let e = nextsycl_audio_voxcpm2::VoxCpm2::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_voxcpm2::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_fireredtts3::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("tokens,speaker,redae,prefill,dit,patches,codec").split(',').collect();
        let e = nextsycl_audio_fireredtts3::FireRedTts3::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_fireredtts3::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_gepard::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("ids,codes,prefix,prefill,frames,codec").split(',').collect();
        let e = nextsycl_audio_gepard::Gepard::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_gepard::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_dotstts::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("tokens,speaker,vae,prefill,patches,codec").split(',').collect();
        let e = nextsycl_audio_dotstts::DotsTts::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_dotstts::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_mosssfx::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("tokens,noise,sigmas,te,ctx,time,dit,steps,vae").split(',').collect();
        let e = nextsycl_audio_mosssfx::MossSfx::load(&files, &gpus(args)?, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_mosssfx::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_auk::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("mel,tower,ids,text,vae,dit,sample").split(',').collect();
        let e = nextsycl_audio_auk::Auk::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_auk::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_cosyvoice::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("mel,tok,spk,feat,flow,hift").split(',').collect();
        let e = nextsycl_audio_cosyvoice::CosyVoice::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_cosyvoice::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_seedvc::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("feat,whisper,mel,spk,rmvpe,shift,reg,dit,voc").split(',').collect();
        let e = nextsycl_audio_seedvc::SeedVc::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_seedvc::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_ming3::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("text,prompt,spk,venc,prefill,steps,decode").split(',').collect();
        let e = nextsycl_audio_ming3::Ming3::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_ming3::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_breezetts2::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,codec").split(',').collect();
        let e = nextsycl_audio_breezetts2::BreezeTts2::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_breezetts2::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_vibevoice::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,lm,head,codec,run").split(',').collect();
        let e = nextsycl_audio_vibevoice::VibeVoice::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_vibevoice::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_drama3::ARCH {
        nextsycl_audio_drama3::check::run(&files, &g, dir, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_s2pro::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,codec").split(',').collect();
        let e = nextsycl_audio_s2pro::S2Pro::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_s2pro::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_omnivoice::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,encode,pass,run,codec,post").split(',').collect();
        let e = nextsycl_audio_omnivoice::OmniVoice::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_omnivoice::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_voxtraltts::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prompt,frames,flow,codec").split(',').collect();
        let e = nextsycl_audio_voxtraltts::VoxtralTts::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_voxtraltts::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_minimaxmusic3::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("ar,dit,voc").split(',').collect();
        let e = nextsycl_audio_minimaxmusic3::MiniMaxMusic3::load_on(&files, &gpus(args)?, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_minimaxmusic3::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_yue2::ARCH && opt(args, "--stages").is_some_and(|st| st.split(',').all(|x| nextsycl_audio_yue2::sheet::check::STAGES.contains(&x))) {
        // SheetSage2's stages alone: its file, on the first card given
        let g = gpus(args)?.into_iter().next().ok_or("no GPU")?;
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or_default().split(',').collect();
        let p = files.get("sheetsage").ok_or("the model has no sheetsage file (SheetSage2: a cover's score)")?;
        let e = nextsycl_audio_yue2::sheet::SheetSage::load(p, &g).map_err(|e| e.0)?;
        nextsycl_audio_yue2::sheet::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_yue2::ARCH {
        let gs = gpus(args)?;
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("tokens,ar,neg,noise,vel,steps,solve,vae").split(',').collect();
        let e = nextsycl_audio_yue2::Yue2::load(&files, &gs, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_yue2::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_acestep::ARCH && opt(args, "--stages") == Some("vaebench") {
        // the VAE alone on a recording, timed, against an earlier run's outputs (DIR: where this run's go)
        let src = opt(args, "--source").ok_or("vaebench: --source SONG")?;
        let e = nextsycl_audio_acestep::AceStep::load(&files, &gpus(args)?, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_acestep::check::vae_bench(&e, dir, Path::new(src), opt(args, "--against").map(Path::new), &mut log).map_err(|e| e.0)?;
        0.0
    } else if m["arch"] == nextsycl_audio_acestep::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("text,te,enc,velocity,sample,vae").split(',').collect();
        let e = nextsycl_audio_acestep::AceStep::load(&files, &gpus(args)?, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_acestep::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_sophon::ARCH {
        let stages: Vec<String> = opt(args, "--stages").map(|s| s.split(',').map(str::to_string).collect()).unwrap_or_default();
        if !stages.is_empty() && stages.iter().all(|s| nextsycl_audio_sophon::check::TALKER_STAGES.contains(&s.as_str())) {
            // the talker alone, on its own card (--gpu N): no brain loaded
            nextsycl_audio_sophon::check::talker(&files, &g, dir, &stages, &mut log).map_err(|e| e.0)?
        } else {
            // the brain and its ear alone
            let e = nextsycl_audio_sophon::Sophon::load_with(&files, &gpus(args)?, &options(&m, args)?, false, &mut log).map_err(|e| e.0)?;
            nextsycl_audio_sophon::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
        }
    } else if m["arch"] == nextsycl_audio_haru::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("codec,prompt,frames").split(',').collect();
        let e = nextsycl_audio_haru::Haru::load(&files, &gpus(args)?, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_haru::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_zonos3::ARCH {
        let stages: Vec<String> = opt(args, "--stages").unwrap_or("prompt,lm,decoder").split(',').map(str::to_string).collect();
        let e = nextsycl_audio_zonos3::Zonos3::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_zonos3::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?;
        // the comparisons are reference/zonos3/compare.py's (the stages write .npy beside the dumps)
        0.0
    } else if m["arch"] == nextsycl_audio_whisper::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("mel,encoder,logits,transcribe").split(',').collect();
        let e = nextsycl_audio_whisper::Whisper::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_whisper::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else if m["arch"] == nextsycl_audio_voiceisolator::ARCH {
        let stages: Vec<&str> = opt(args, "--stages").unwrap_or("prep,stft,blocks,raw,chunk,voice").split(',').collect();
        let e = nextsycl_audio_voiceisolator::VoiceIsolator::load(&files, &g, &options(&m, args)?, &mut log).map_err(|e| e.0)?;
        nextsycl_audio_voiceisolator::check::run(&e, dir, &stages, &mut log).map_err(|e| e.0)?
    } else {
        return Err(format!("check knows {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {} and {} only", nextsycl_audio_drama3::ARCH, nextsycl_audio_minimaxmusic3::ARCH, nextsycl_audio_qwen3tts::ARCH,
                           nextsycl_audio_qwen3tts::libra::ARCH,
                           nextsycl_audio_voxcpm2::ARCH, nextsycl_audio_ming3::ARCH, nextsycl_audio_cosyvoice::ARCH, nextsycl_audio_seedvc::ARCH, nextsycl_audio_breezetts2::ARCH, nextsycl_audio_vibevoice::ARCH, nextsycl_audio_s2pro::ARCH,
                           nextsycl_audio_omnivoice::ARCH,
                           nextsycl_audio_voxtraltts::ARCH, nextsycl_audio_whisper::ARCH, nextsycl_audio_acestep::ARCH, nextsycl_audio_yue2::ARCH,
                           nextsycl_audio_sophon::ARCH, nextsycl_audio_haru::ARCH, nextsycl_audio_zonos3::ARCH, nextsycl_audio_voiceisolator::ARCH));
    };
    println!("worst relative error {worst:.2e}");
    Ok(())
}

/// The music server's container (`audio serve` in the foreground, `audio start` in the background)
const SERVED: crate::served::Served = crate::served::Served { name: "nextsycl-audio", kind: "audio", port: "8087" };

/// Where songs go: --out, NS_AUDIO_OUT, ~/.local/share/nextsycl/audio
fn out_dir(cfg: &Config, args: &[String]) -> PathBuf {
    opt(args, "--out").map(PathBuf::from).or_else(|| cfg.get("NS_AUDIO_OUT").map(PathBuf::from)).unwrap_or_else(|| {
        PathBuf::from(format!("{}/.local/share/nextsycl/audio", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())))
    })
}

/// `nextsycl audio serve`: from the host, the build image as container `nextsycl-audio` (the GPU, the program and its
/// libraries, the registry, the model's files read-only, the output directory) running this command inside with
/// `--here`; there, the engine loaded and served (nextsycl_serve::audio)
fn serve(cfg: &Config, args: &[String], detach: bool) -> Result<(), String> {
    let id = args.first().filter(|a| !a.starts_with("--")).map(String::as_str);
    let mut margs = args.to_vec();
    if let Some(i) = id {
        margs.extend(["--model".to_string(), i.to_string()]);
    }
    let (m, files) = model(cfg, &margs)?;
    let model_id = m["id"].as_str().unwrap_or("audio").to_string();
    let out = out_dir(cfg, args);
    if args.iter().any(|a| a == "--here") {
        return serve_here(&m, files, args, out, cfg);
    }
    use crate::container::{mount, Ce};
    // the engine options checked here, before a container starts (they travel inside with the other arguments)
    options(&m, args)?;
    let ce = Ce::new(cfg)?;
    ce.need_image()?;
    for f in ["nextsycl", "libnextsycl-audio.so"] {
        if !cfg.dist.join(f).exists() {
            return Err(format!("{}: not built yet (./build.sh)", cfg.dist.join(f).display()));
        }
    }
    if args.iter().any(|a| a == "--wfe") && !nextsycl_serve::wfe::exists(&cfg.dist.join("wfe"), "audio/index.html") {
        return Err(format!("{}: the web front end is not built yet (./build.sh wfe)", cfg.dist.join("wfe").display()));
    }
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let name = SERVED.name_for(args)?;
    if ce.running(&name) {
        return Err(format!("{name} is running already ({} stop {name})", ce.bin));
    }
    ce.remove(&name);
    // --init: the server is not PID 1, so a stop's SIGTERM ends it (PID 1 ignores signals it does not handle)
    let mut a = SERVED.run_args(detach, args)?;
    a.extend(ce.user_args());
    a.extend(ce.gpu_args());
    a.extend(mount(&cfg.dist, "/app", true));
    let reg = models::registry(cfg);
    let mut dirs = std::collections::BTreeSet::new();
    let mut paths: Vec<PathBuf> = files.values().cloned().collect();
    if let Some(d) = opt(args, "--dir") {
        paths.push(PathBuf::from(d));
    }
    paths.push(reg.clone());
    for p in paths {
        let d = if p.is_dir() { p } else { p.parent().map(PathBuf::from).unwrap_or_default() };
        if !d.as_os_str().is_empty() && d.exists() && dirs.insert(d.clone()) {
            a.extend(mount(&d, &d.to_string_lossy(), true));
        }
    }
    a.extend(mount(&out, &out.to_string_lossy(), false));
    a.extend(crate::container::media_args(cfg, &out));
    a.extend(["-e".into(), format!("NS_REGISTRY={}", reg.display()), "-e".into(), "ONEAPI_DEVICE_SELECTOR=level_zero:*".into()]);
    // the engines' own settings from the configuration (NS_MM3_INT8=1 ...)
    for (k, v) in cfg.with_prefix("NS_MM3_").into_iter().chain(cfg.with_prefix("NS_Q3T_")).chain(cfg.with_prefix("NS_LIBRA_")).chain(cfg.with_prefix("NS_VCP_")).chain(cfg.with_prefix("NS_BZ2_")).chain(cfg.with_prefix("NS_WH_")).chain(cfg.with_prefix("NS_VI_")).chain(cfg.with_prefix("NS_SOPHON_")).chain(cfg.with_prefix("NS_HARU_"))
        .chain(cfg.with_prefix("NSD_")) {
        a.extend(["-e".into(), format!("{k}={v}")]);
    }
    a.extend([ce.image.clone(), "bash".into(), "-c".into(),
              "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /app/nextsycl audio serve \"$@\"".into(), "nextsycl".into()]);
    if opt(args, "--dir").is_none() {
        a.push(model_id);
    }
    let mut it = args.iter().skip(if id.is_some() { 1 } else { 0 });
    while let Some(x) = it.next() {
        if x == "--out" || x == "--model" || x == "--slot" {
            it.next();
            continue;
        }
        a.push(x.clone());
    }
    a.extend(["--out".into(), out.to_string_lossy().into_owned(), "--here".into()]);
    SERVED.launch(&ce, &a, detach)
}

fn serve_here(m: &Value, files: ModelFiles, args: &[String], out: PathBuf, cfg: &Config) -> Result<(), String> {
    nextsycl_core::use_kind("audio");
    let ks = engines();
    let k = nextsycl_audio::kind_for(&ks, m["arch"].as_str().unwrap_or(""))?;
    let gs = gpus(args)?;
    let g = gs[0].clone();
    let mut log = |s: String| eprintln!("{s}");
    let e = (k.load)(&files, &gs, &options(m, args)?, &mut log).map_err(|e| e.0)?;
    let wfe = args.iter().any(|a| a == "--wfe").then(|| cfg.dist.join("wfe"));
    let cors: Vec<String> = opt(args, "--cors").map(str::to_string).or(cfg.get("NS_CORS")).map(|c| c.split(',').map(|x| x.trim().to_string()).collect())
        .unwrap_or_default();
    let addr = format!("{}:{}", opt(args, "--host").unwrap_or("127.0.0.1"), opt(args, "--port").unwrap_or("8087"));
    let mut srv = nextsycl_serve::audio::AudioServer::new(m["id"].as_str().unwrap_or("audio").to_string(), g, e, Some(out), wfe, cors)?;
    // the card's steps and guidance are the model's settings (validated here: a card out of range does not load)
    srv.card = nextsycl_serve::audio::CardDefaults::from_entry(m)?;
    srv.idle = crate::served::idle_exit(args)?;
    Arc::new(srv).run(&addr)
}

/// `nextsycl audio voice ...`: the saved voices (beside the audio output: list, add and remove here; design through
/// the front door, whose voice-design model reads the sample)
fn voice(cfg: &Config, args: &[String]) -> Result<(), String> {
    let lib = nextsycl_serve::voices::Library::of(&out_dir(cfg, args));
    let name = args.get(1).filter(|a| !a.starts_with("--")).map(String::as_str).or_else(|| opt(args, "--name")).unwrap_or("");
    let replace = args.iter().any(|a| a == "--replace");
    match args.first().map(String::as_str) {
        Some("list" | "ls") | None => {
            let list = lib.list();
            if list.is_empty() {
                println!("no saved voices ({}); nextsycl audio voice add NAME --sample FILE", lib.dir.display());
            }
            for v in list {
                let s = |k: &str| v[k].as_str().unwrap_or("").to_string();
                let enrolled: Vec<&str> = v["enrolled"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).collect();
                println!("{:<16} {:<6} {:>5.1} s  {}{}{}", s("name"), s("kind"), v["seconds"].as_f64().unwrap_or(0.0),
                         if s("description").is_empty() { String::new() } else { format!("{} - ", s("description")) },
                         if s("text").is_empty() { "(no transcript: an x-vector clone)".into() } else { format!("\"{}\"", s("text")) },
                         if enrolled.is_empty() { String::new() } else { format!("  [enrolled: {}]", enrolled.join(", ")) });
            }
            Ok(())
        }
        Some("add") => {
            let f = opt(args, "--sample").ok_or("--sample FILE: the recording to clone")?;
            let b = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
            let v = lib.add(name, &b, opt(args, "--text"), opt(args, "--description"), opt(args, "--language"), "clone",
                            &format!("a recording ({})", Path::new(f).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()), replace)?;
            println!("saved voice {name}: {:.1} s at {} Hz{}", v["seconds"].as_f64().unwrap_or(0.0), v["rate"],
                     if v["text"].is_null() { " (no --text: cloned from its timbre alone; with the transcript the clone is closer)" } else { "" });
            Ok(())
        }
        Some("design") => {
            // through the front door: it loads the voice-design model and saves what it reads
            let ins = opt(args, "--instructions").or_else(|| opt(args, "--description")).ok_or("--instructions \"the voice: age, gender, timbre, pace ...\"")?;
            let mut b = serde_json::json!({"name": name, "instructions": ins, "replace": replace});
            for (k, f) in [("text", "--text"), ("language", "--language"), ("model", "--model")] {
                if let Some(v) = opt(args, f) {
                    b[k] = serde_json::json!(v);
                }
            }
            if let Some(n) = num::<u64>(args, "--seed")? {
                b["seed"] = serde_json::json!(n);
            }
            let (t, token) = door(cfg)?;
            eprintln!("designing {name} through the front door ...");
            let r = nextsycl_serve::http::rpc(&t, &token, "audio.voices.design", &b, 900)?;
            println!("saved voice {name}: {:.1} s, seed {}  - \"{}\"", r["voice"]["seconds"].as_f64().unwrap_or(0.0), r["seed"],
                     r["voice"]["text"].as_str().unwrap_or(""));
            Ok(())
        }
        Some("enroll") => enroll(cfg, &lib, name, args),
        Some("rm" | "remove" | "delete") => {
            lib.remove(name)?;
            println!("removed voice {name}");
            Ok(())
        }
        _ => Err(USAGE.into()),
    }
}

/// The front door (NS_SERVE_PORT on this machine) and its API token (NS_API_TOKEN, or serve.json beside the registry)
pub(crate) fn door(cfg: &Config) -> Result<(nextsycl_serve::http::Target, String), String> {
    let reg = models::registry(cfg);
    let token = cfg.get("NS_API_TOKEN").or_else(|| {
        std::fs::read_to_string(reg.with_file_name("serve.json")).ok()
            .and_then(|t| serde_json::from_str::<Value>(&t).ok()).and_then(|v| v["token"].as_str().map(str::to_string))
    }).ok_or("the front door's token (NS_API_TOKEN, or serve.json beside the registry): is nextsycl serve running?")?;
    let port = cfg.get("NS_SERVE_PORT").unwrap_or_else(|| "8000".into());
    Ok((nextsycl_serve::http::Target::Tcp(format!("127.0.0.1:{port}")), token))
}

/// `nextsycl audio voice enroll NAME` through the front door: its job (audio.voices.enroll), which waits for a card
/// like a load does, followed until it ends
fn enroll_via_door(cfg: &Config, name: &str, args: &[String]) -> Result<(), String> {
    let (t, token) = door(cfg)?;
    let label = format!("enroll-{name}-{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()));
    let mut b = serde_json::json!({"name": name, "wait": false, "label": label});
    if let Some(g) = num::<u64>(args, "--gpu")? {
        b["gpu"] = serde_json::json!(g);
    }
    if let Some(n) = num::<u64>(args, "--steps")? {
        b["steps"] = serde_json::json!(n);
    }
    if let Some(m) = opt(args, "--model") {
        b["model"] = serde_json::json!(m);
    }
    if args.iter().any(|a| a == "--replace") {
        b["replace"] = serde_json::json!(true);
    }
    nextsycl_serve::http::rpc(&t, &token, "audio.voices.enroll", &b, 60)?;
    eprintln!("enrolling {name} through the front door (job {label}) ...");
    let mut last = String::new();
    loop {
        std::thread::sleep(std::time::Duration::from_secs(2));
        let j = nextsycl_serve::http::rpc(&t, &token, "audio.status", &serde_json::json!({"label": label}), 30)?;
        let now = match j["state"].as_str().unwrap_or("") {
            "done" => {
                let r = &j["result"];
                println!("enrolled {name} for {} on GPU {} in {} s (experimental: Voxtral speaks it as \"voice\": \"{name}\")",
                         r["model"].as_str().unwrap_or("?"), r["gpu"], r["seconds"]);
                return Ok(());
            }
            "failed" | "cancelled" => return Err(j["error"]["message"].as_str().unwrap_or("the enrolment failed").to_string()),
            _ => j["waiting_for"].as_str().map(str::to_string).or_else(|| {
                let p = &j["progress"];
                p["at"].as_u64().map(|a| format!("step {a} of {}", p["of"]))
            }).unwrap_or_else(|| j["stage"].as_str().unwrap_or("").to_string()),
        };
        if now != last {
            eprintln!("  {now}");
            last = now;
        }
    }
}

/// Voxtral's files for an enrolment: --gguf FILE, --dir or --model, else the first registered voxtral-tts model
fn vxt_files(cfg: &Config, args: &[String]) -> Result<ModelFiles, String> {
    let arch = nextsycl_audio_voxtraltts::ARCH;
    if let Some(f) = opt(args, "--gguf") {
        return Ok([("model".to_string(), PathBuf::from(f))].into_iter().collect());
    }
    if opt(args, "--dir").is_some() || opt(args, "--model").is_some() {
        let (m, f) = model(cfg, args)?;
        if m["arch"] != arch {
            return Err(format!("{}: not a {arch} model", m["id"].as_str().unwrap_or("?")));
        }
        return Ok(f);
    }
    let m = models::all(cfg)?.into_iter().find(|m| m["arch"] == arch).ok_or_else(|| format!("no {arch} model: --gguf FILE, --dir DIR or --model ID"))?;
    Ok(m["files"].as_object().into_iter().flatten().filter_map(|(r, p)| Some((r.clone(), PathBuf::from(p.as_str()?)))).collect())
}

/// Voxtral's fit settings from the command line (enroll.py's flags)
fn vxt_options(args: &[String]) -> Result<nextsycl_audio_voxtraltts::enrol::Options, String> {
    let mut o = nextsycl_audio_voxtraltts::enrol::Options::default();
    o.steps = num(args, "--steps")?.unwrap_or(o.steps);
    o.relax = num(args, "--relax")?.unwrap_or(o.relax);
    o.lr = num(args, "--lr")?.unwrap_or(o.lr);
    o.commit = num(args, "--commit")?.unwrap_or(o.commit);
    o.seconds = num(args, "--seconds")?.unwrap_or(o.seconds);
    o.seed = num(args, "--seed")?.unwrap_or(o.seed);
    o.mode = num(args, "--mode")?.unwrap_or(o.mode);
    if o.steps == 0 || !(0.0..=1.0).contains(&o.relax) || o.lr <= 0.0 || o.seconds <= 0.0 || !(0..=3).contains(&o.mode) {
        return Err("--steps above 0, --relax 0 to 1, --lr and --seconds above 0, --mode 0 to 3".into());
    }
    Ok(o)
}

/// The GGUF of Voxtral's files
fn vxt_gguf(files: &ModelFiles) -> Result<PathBuf, String> {
    files.get("model").cloned().ok_or_else(|| format!("{}: no model file", nextsycl_audio_voxtraltts::ARCH))
}

/// `nextsycl audio voice enroll NAME`: a saved voice fitted for Voxtral TTS (experimental; no encoder in its open
/// weights) - its codes fitted through the codec's decoder on a GPU in Rust (voxtraltts::enrol: the frozen decoder's
/// backward pass on the voxtraltts silo's kernels), kept with the voice (`<voice>/enrolled/voxtral-tts.npy`, the report
/// and the decoder's reconstruction beside them). From a host without the GPU runtime: this command again in the image
/// as container nextsycl-enroll-<gpu> (the front door's job stops it by that name)
fn enroll(cfg: &Config, lib: &nextsycl_serve::voices::Library, name: &str, args: &[String]) -> Result<(), String> {
    let arch = opt(args, "--arch").unwrap_or(nextsycl_audio_voxtraltts::ARCH);
    if arch == nextsycl_audio_qwen3tts::libra::ARCH {
        return enroll_libra(cfg, lib, name, args);
    }
    if arch != nextsycl_audio_voxtraltts::ARCH {
        return Err(format!("--arch {arch}: only {} and {} enroll voices", nextsycl_audio_voxtraltts::ARCH, nextsycl_audio_qwen3tts::libra::ARCH));
    }
    // through the front door (a job that waits for a card as a load does) unless --direct (the door's own run)
    if !args.iter().any(|a| a == "--direct") {
        return enroll_via_door(cfg, name, args);
    }
    // (--direct is itself GPU work: the door runs it once it has the card; by hand, hold the GPU run lock around it)
    let sample = lib.sample_path(name).ok_or_else(|| format!("no saved voice {name:?} (nextsycl audio voice list)"))?;
    let o = vxt_options(args)?;
    let files = vxt_files(cfg, args)?;
    let gpu_n: usize = num(args, "--gpu")?.unwrap_or(0);
    if !gpu_here(cfg, args) {
        return enroll_in_image(cfg, lib, name, args, arch, &files, gpu_n);
    }
    let gguf = vxt_gguf(&files)?;
    let vdir = sample.parent().ok_or("the voice's directory")?.to_path_buf();
    let out = vdir.join("enrolled");
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let b = std::fs::read(&sample).map_err(|e| format!("{}: {e}", sample.display()))?;
    let (samples, rate) = nextsycl_audio::decode_audio(&b).map_err(|e| format!("{}: {e}", sample.display()))?;
    nextsycl_core::use_kind("audio");
    let g = gpu(args)?;
    eprintln!("enrolling {name} for {arch} on {} ({} steps) ...", g.name, o.steps);
    let t0 = std::time::Instant::now();
    let (codes, wave, rep) = nextsycl_audio_voxtraltts::enrol::enroll(&gguf, &g, &samples, rate, &o, &mut |s| eprintln!("{s}"), &mut |l| println!("{l}"))
        .map_err(|e| e.0)?;
    let (tmp, tmp_rep, tmp_wav) = (out.join(format!(".{arch}.npy")), out.join(format!(".{arch}.json")), out.join(format!(".{arch}.wav")));
    nextsycl_audio_voxtraltts::enrol::write_codes(&tmp, &codes).map_err(|e| e.0)?;
    std::fs::write(&tmp_rep, serde_json::to_string_pretty(&rep).unwrap_or_default()).map_err(|e| format!("{}: {e}", tmp_rep.display()))?;
    nextsycl_audio::Audio { rate: nextsycl_audio_voxtraltts::RATE, channels: 1, samples: wave }.write_wav(&tmp_wav, &[])?;
    for ext in ["npy", "json", "wav"] {
        let (from, to) = (out.join(format!(".{arch}.{ext}")), out.join(format!("{arch}.{ext}")));
        std::fs::rename(&from, &to).map_err(|e| format!("{}: {e}", to.display()))?;
    }
    println!("enrolled {name} for {arch} on {} in {:.1} s (fit {} s): {} (experimental: Voxtral speaks it as \"voice\": \"{name}\")", g.name,
             t0.elapsed().as_secs_f64(), rep["fit_s"], out.join(format!("{arch}.npy")).display());
    Ok(())
}

/// `nextsycl audio voxtral-fit ...`: Voxtral's enrolment of any recording (enroll.py's command line on the GPU: the
/// codes, the report, the decoder's speech of them), the fit's decoder on given codes (`--decode`: a check against
/// enroll.py's reconstruction), or the fit's kernels against the host's (`--check-kernels`)
fn voxtral_fit(cfg: &Config, args: &[String]) -> Result<(), String> {
    use nextsycl_audio_voxtraltts::enrol;
    nextsycl_core::use_kind("audio");
    let g = gpu(args)?;
    if args.iter().any(|a| a == "--check-kernels") {
        let r = enrol::check_kernels(&g, &mut |s| eprintln!("{s}")).map_err(|e| e.0)?;
        println!("{r}");
        return Ok(());
    }
    let read = |p: &str| -> Result<(Vec<f32>, u32), String> {
        let b = std::fs::read(p).map_err(|e| format!("{p}: {e}"))?;
        nextsycl_audio::decode_audio(&b).map_err(|e| format!("{p}: {e}"))
    };
    let gguf = vxt_gguf(&vxt_files(cfg, args)?)?;
    let out = PathBuf::from(opt(args, "--out").ok_or("--out FILE")?);
    if let Some(c) = opt(args, "--decode") {
        let codes = enrol::read_codes(Path::new(c)).map_err(|e| e.0)?;
        let reference = opt(args, "--audio").map(read).transpose()?;
        let (w, parts) = enrol::decode_codes(&gguf, &g, &codes, reference.as_ref().map(|(s, r)| (s.as_slice(), *r)), num(args, "--mode")?.unwrap_or(0))
            .map_err(|e| e.0)?;
        nextsycl_audio::Audio { rate: nextsycl_audio_voxtraltts::RATE, channels: 1, samples: w }.write_wav(&out, &[])?;
        if let Some(p) = parts {
            println!("{}", serde_json::json!({"wave": p.wave, "stft": p.stft, "mel": p.mel}));
        }
        return Ok(());
    }
    let (samples, rate) = read(opt(args, "--audio").ok_or("--audio FILE: the recording")?)?;
    let o = vxt_options(args)?;
    let (codes, wave, mut rep) = enrol::enroll(&gguf, &g, &samples, rate, &o, &mut |s| eprintln!("{s}"), &mut |l| println!("{l}")).map_err(|e| e.0)?;
    enrol::write_codes(&out, &codes).map_err(|e| e.0)?;
    nextsycl_audio::Audio { rate: nextsycl_audio_voxtraltts::RATE, channels: 1, samples: wave }.write_wav(&out.with_extension("wav"), &[])?;
    if let Some(r) = opt(args, "--report") {
        std::fs::write(r, serde_json::to_string_pretty(&rep).unwrap_or_default()).map_err(|e| format!("{r}: {e}"))?;
    }
    if let Some(h) = rep.as_object_mut() {
        h.remove("history");
    }
    eprintln!("{}: {rep}", out.display());
    Ok(())
}

/// A saved voice's language as Libra's code (English unless it says otherwise)
fn libra_lang(rec: &Value) -> &'static str {
    match rec["language"].as_str().unwrap_or("").to_lowercase().as_str() {
        "chinese" | "zh" => "zh",
        "japanese" | "ja" => "ja",
        "korean" | "ko" => "ko",
        "german" | "de" => "de",
        "french" | "fr" => "fr",
        "spanish" | "es" => "es",
        "italian" | "it" => "it",
        "portuguese" | "pt" => "pt",
        "russian" | "ru" => "ru",
        _ => "en",
    }
}

/// Libra's files for an enrolment: --dir or --model, else NS_LIBRA_CHECKPOINT's download, else the first registered
/// libra-tts model
fn libra_files(cfg: &Config, args: &[String]) -> Result<ModelFiles, String> {
    let arch = nextsycl_audio_qwen3tts::libra::ARCH;
    if opt(args, "--dir").is_some() || opt(args, "--model").is_some() {
        let (m, f) = model(cfg, args)?;
        if m["arch"] != arch {
            return Err(format!("{}: not a {arch} model", m["id"].as_str().unwrap_or("?")));
        }
        return Ok(f);
    }
    if let Some(d) = cfg.get("NS_LIBRA_CHECKPOINT").map(PathBuf::from).filter(|p| p.is_dir()) {
        return nextsycl_audio_qwen3tts::libra::files_in(&d).map_err(|e| e.0);
    }
    let m = models::all(cfg)?.into_iter().find(|m| m["arch"] == arch)
        .ok_or_else(|| format!("no {arch} model: --dir DOWNLOAD, --model ID or NS_LIBRA_CHECKPOINT"))?;
    Ok(m["files"].as_object().into_iter().flatten().filter_map(|(r, p)| Some((r.clone(), PathBuf::from(p.as_str()?)))).collect())
}

/// The fit's settings from the command line (enroll.py's flags) and the start row's file (--init)
fn libra_options(args: &[String], frames_per_step: usize) -> Result<(nextsycl_audio_qwen3tts::libra::enrol::Options, Option<Vec<f32>>), String> {
    use nextsycl_audio_qwen3tts::libra::{enrol, read_row};
    let mut o = enrol::Options { frames_per_step, ..Default::default() };
    o.steps = num(args, "--steps")?.unwrap_or(o.steps);
    o.lr = num(args, "--lr")?.unwrap_or(o.lr);
    o.residual = num(args, "--residual")?.unwrap_or(o.residual);
    o.frames_per_step = num(args, "--frames-per-step")?.unwrap_or(o.frames_per_step);
    o.seed = num(args, "--seed")?.unwrap_or(o.seed);
    o.init_scale = num(args, "--init-scale")?.unwrap_or(o.init_scale);
    o.init = opt(args, "--init-voice").map(str::to_string);
    if let Some(p) = opt(args, "--plan") {
        o.plan = Some(enrol::read_plan(Path::new(p)).map_err(|e| e.0)?);
    }
    let row = match opt(args, "--init") {
        Some(p) => {
            o.init = Some(p.to_string());
            Some(read_row(Path::new(p)).map_err(|e| e.0)?)
        }
        None => None,
    };
    Ok((o, row))
}

/// Whether the GPU runtime is in this process's reach (inside the image, or a host with oneAPI)
fn gpu_here(cfg: &Config, args: &[String]) -> bool {
    args.iter().any(|a| a == "--here") || std::env::var_os("NS_IN_IMAGE").is_some() || crate::container::runtime_here(cfg)
}

/// `nextsycl audio voice enroll NAME --arch libra-tts`: a saved voice's row fitted for Libra-TTS on a GPU, in Rust
/// (libra::enrol: the frozen model's backward pass on the qwen3tts silo's kernels) - its recording's codes from the
/// codec's encoder, its transcript as the prompt, started from the recording's x-vector when
/// `<voice>/enrolled/libra-tts.xvec.npy` is there, else from the nearest built-in voice; kept as
/// `<voice>/enrolled/libra-tts.npy` with its report beside it (enroll.py's). From a host without the GPU runtime: this
/// command again in the image as container nextsycl-enroll-<gpu> (the front door's job stops it by that name)
fn enroll_libra(cfg: &Config, lib: &nextsycl_serve::voices::Library, name: &str, args: &[String]) -> Result<(), String> {
    let arch = nextsycl_audio_qwen3tts::libra::ARCH;
    let sample = lib.sample_path(name).ok_or_else(|| format!("no saved voice {name:?} (nextsycl audio voice list)"))?;
    let rec = lib.get(name).ok_or_else(|| format!("no saved voice {name:?}"))?;
    let text = rec["text"].as_str().filter(|t| !t.trim().is_empty())
        .ok_or_else(|| format!("voice {name}: no transcript (nextsycl audio voice add {name} --sample ... --text ... --replace)"))?.to_string();
    let files = libra_files(cfg, args)?;
    let gpu_n: usize = num(args, "--gpu")?.unwrap_or(0);
    if !gpu_here(cfg, args) {
        return enroll_in_image(cfg, lib, name, args, arch, &files, gpu_n);
    }
    let vdir = sample.parent().ok_or("the voice's directory")?.to_path_buf();
    let out = vdir.join("enrolled");
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let (mut o, mut row) = libra_options(args, 400)?;
    let xvec = out.join(format!("{arch}.xvec.npy"));
    if row.is_none() && o.init.is_none() && xvec.is_file() {
        row = Some(nextsycl_audio_qwen3tts::libra::read_row(&xvec).map_err(|e| e.0)?);
        o.init = Some(xvec.display().to_string());
    }
    let b = std::fs::read(&sample).map_err(|e| format!("{}: {e}", sample.display()))?;
    let (samples, rate) = nextsycl_audio::decode_audio(&b).map_err(|e| format!("{}: {e}", sample.display()))?;
    let clips = vec![nextsycl_audio_qwen3tts::libra::enrol::ClipIn { wav: sample.display().to_string(), samples, rate, text, lang: libra_lang(&rec).into(), codes: None }];
    nextsycl_core::use_kind("audio");
    let g = gpu(args)?;
    eprintln!("enrolling {name} for {arch} on {} ({} steps) ...", g.name, o.steps);
    let t0 = std::time::Instant::now();
    let (v, rep) = nextsycl_audio_qwen3tts::libra::enrol::enroll(&files, &g, &clips, &o, row, &mut |s| eprintln!("{s}"), &mut |l| println!("{l}"))
        .map_err(|e| e.0)?;
    let (tmp, tmp_rep) = (out.join(format!(".{arch}.npy")), out.join(format!(".{arch}.json")));
    nextsycl_audio_qwen3tts::libra::enrol::write_row(&tmp, &v).map_err(|e| e.0)?;
    std::fs::write(&tmp_rep, serde_json::to_string_pretty(&rep).unwrap_or_default()).map_err(|e| format!("{}: {e}", tmp_rep.display()))?;
    for ext in ["npy", "json"] {
        let (from, to) = (out.join(format!(".{arch}.{ext}")), out.join(format!("{arch}.{ext}")));
        std::fs::rename(&from, &to).map_err(|e| format!("{}: {e}", to.display()))?;
    }
    println!("enrolled {name} for {arch} on {} in {:.1} s (fit {} s): {} (Libra speaks it as \"voice\": \"{name}\")", g.name, t0.elapsed().as_secs_f64(),
             rep["seconds"], out.join(format!("{arch}.npy")).display());
    Ok(())
}

/// The GPU enrolment from a host without the GPU runtime: this command in the image (container nextsycl-enroll-<gpu>,
/// that card alone, memory capped), the program, the model's files and the voices mounted at their own paths
fn enroll_in_image(cfg: &Config, lib: &nextsycl_serve::voices::Library, name: &str, args: &[String], arch: &str, files: &ModelFiles, gpu: usize)
                   -> Result<(), String> {
    use crate::container::{mount, Ce};
    let libra = arch == nextsycl_audio_qwen3tts::libra::ARCH;
    let ce = Ce::new(cfg)?;
    ce.need_image()?;
    let cname = format!("nextsycl-enroll-{gpu}");
    if ce.running(&cname) {
        return Err(format!("{cname} is running already (an enrolment on GPU {gpu})"));
    }
    let root = lib.dir.parent().ok_or("the voices' directory")?.to_path_buf();
    let model = files.get("model").ok_or_else(|| format!("{arch}: no model file"))?.clone();
    let mut a: Vec<String> = vec!["run".into(), "--rm".into(), "--name".into(), cname, "--memory".into(), "16g".into()];
    a.extend(ce.user_args());
    a.extend(ce.gpu_args());
    a.extend(mount(&cfg.dist, "/app", true));
    // the files where they really are (a download's links: Libra's codec is Qwen3-TTS's file); a directory inside one
    // mounted already is there (a mount under a read-only one could not be made)
    let codec = if libra { Some(files.get("codec").ok_or("libra-tts: no codec file")?.clone()) } else { None };
    let codec = codec.map(|c| c.canonicalize().unwrap_or(c));
    let mut dirs: Vec<PathBuf> = if libra { model.parent().map(Path::to_path_buf).into_iter().collect() } else { Vec::new() };
    for f in files.values().map(|p| p.canonicalize().unwrap_or(p.clone())).chain(codec.clone()) {
        if let Some(c) = f.parent().filter(|c| !dirs.iter().any(|d| c.starts_with(d))) {
            dirs.push(c.to_path_buf());
        }
    }
    for d in &dirs {
        a.extend(mount(d, &d.to_string_lossy(), true));
    }
    a.extend(mount(&root, &root.to_string_lossy(), false));
    a.extend(["-e".into(), format!("ONEAPI_DEVICE_SELECTOR=level_zero:{gpu}"), "-e".into(), "NS_IN_IMAGE=1".into()]);
    if let Some(c) = &codec {
        a.extend(["-e".into(), format!("NS_LIBRA_CODEC={}", c.display())]);
        for (k, v) in cfg.with_prefix("NS_LIBRA_") {
            if k != "NS_LIBRA_CODEC" {
                a.extend(["-e".into(), format!("{k}={v}")]);
            }
        }
    }
    a.extend([ce.image.clone(), "bash".into(), "-c".into(), "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /app/nextsycl audio voice enroll \"$@\"".into(),
              "nextsycl".into(), name.into(), "--arch".into(), arch.into(), "--direct".into(), "--here".into(), "--gpu".into(), "0".into(),
              "--out".into(), root.to_string_lossy().into_owned()]);
    let flags: &[&str] = if libra {
        a.extend(["--dir".into(), model.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()]);
        &["--steps", "--lr", "--residual", "--frames-per-step", "--seed", "--init-voice", "--init-scale"]
    } else {
        a.extend(["--gguf".into(), model.canonicalize().unwrap_or(model.clone()).to_string_lossy().into_owned()]);
        &["--steps", "--relax", "--lr", "--commit", "--seconds", "--seed", "--mode"]
    };
    for k in flags {
        if let Some(v) = opt(args, k) {
            a.extend([k.to_string(), v.to_string()]);
        }
    }
    let st = ce.cmd().args(&a).status().map_err(|e| e.to_string())?;
    if !st.success() {
        return Err(format!("the enrolment ended ({st})"));
    }
    Ok(())
}

/// `nextsycl audio libra-fit --clips CLIPS.json --out ROW.npy ...`: enroll.py's command line on the GPU (the report,
/// the losses, the same flags; --codes DIR reads each clip's codes from DIR/<i>.npy where there, --plan replays
/// enroll.py's draws) - for parity runs and recordings that are not saved voices
fn libra_fit(cfg: &Config, args: &[String]) -> Result<(), String> {
    use nextsycl_audio_qwen3tts::libra::enrol;
    let clips_p = opt(args, "--clips").ok_or("--clips CLIPS.json ([{\"wav\", \"text\", \"lang\"}, ...])")?;
    let out = PathBuf::from(opt(args, "--out").ok_or("--out ROW.npy")?);
    let list: Value = serde_json::from_str(&std::fs::read_to_string(clips_p).map_err(|e| format!("{clips_p}: {e}"))?).map_err(|e| format!("{clips_p}: {e}"))?;
    let codes_dir = opt(args, "--codes").map(PathBuf::from);
    let mut clips = Vec::new();
    for (i, c) in list.as_array().ok_or_else(|| format!("{clips_p}: a list of clips"))?.iter().enumerate() {
        let wav = c["wav"].as_str().ok_or_else(|| format!("{clips_p}: clip {i} has no wav"))?;
        let b = std::fs::read(wav).map_err(|e| format!("{wav}: {e}"))?;
        let (samples, rate) = nextsycl_audio::decode_audio(&b).map_err(|e| format!("{wav}: {e}"))?;
        let codes = match codes_dir.as_ref().map(|d| d.join(format!("{i}.npy"))).filter(|p| p.is_file()) {
            Some(p) => {
                let (shape, v) = nextsycl_audio_qwen3tts::check::read_npy(&p).map_err(|e| e.0)?;
                let w = *shape.last().unwrap_or(&16);
                Some(v.chunks(w).map(|r| r.iter().map(|x| *x as i32).collect()).collect())
            }
            None => None,
        };
        clips.push(enrol::ClipIn { wav: wav.to_string(), samples, rate, text: c["text"].as_str().unwrap_or("").to_string(),
                                   lang: c["lang"].as_str().unwrap_or("en").to_string(), codes });
    }
    let (o, row) = libra_options(args, 1500)?;
    let files = libra_files(cfg, args)?;
    nextsycl_core::use_kind("audio");
    let g = gpu(args)?;
    // --save-codes DIR: the codes (the encoder's where not given) kept as DIR/<i>.npy
    if let Some(d) = opt(args, "--save-codes").map(PathBuf::from) {
        std::fs::create_dir_all(&d).map_err(|e| format!("{}: {e}", d.display()))?;
        for (i, c) in enrol::encode(&files, &g, &clips).map_err(|e| e.0)?.into_iter().enumerate() {
            enrol::write_codes(&d.join(format!("{i}.npy")), &c).map_err(|e| e.0)?;
            clips[i].codes = Some(c);
        }
    }
    let (v, rep) = enrol::enroll(&files, &g, &clips, &o, row, &mut |s| eprintln!("{s}"), &mut |l| println!("{l}")).map_err(|e| e.0)?;
    enrol::write_row(&out, &v).map_err(|e| e.0)?;
    if let Some(r) = opt(args, "--report") {
        std::fs::write(r, serde_json::to_string_pretty(&rep).unwrap_or_default()).map_err(|e| format!("{r}: {e}"))?;
    }
    eprintln!("{}: fit {} s, all {} s on {}", out.display(), rep["seconds"], rep["total_s"], g.name);
    Ok(())
}

/// `nextsycl audio <command>`
pub fn cmd(cfg: &Config, args: &[String], selftest: impl Fn(&[String]) -> Result<(), String>) -> Result<(), String> {
    let rest = args.get(1..).unwrap_or(&[]);
    match args.first().map(String::as_str) {
        Some("engines") => {
            super::list_engines(engines().iter().map(|k| (k.archs.join(", "), k.name, k.options.to_vec())));
            Ok(())
        }
        Some("selftest") => selftest(rest),
        Some("gen") => gen(cfg, rest),
        Some("transcribe" | "stt") => transcribe(cfg, rest),
        Some("isolate") => isolate(cfg, rest),
        Some("convert" | "styletransfer") => convert(cfg, rest),
        Some("libra-fit") => libra_fit(cfg, rest),
        Some("voxtral-fit") => voxtral_fit(cfg, rest),
        Some("check") => check(cfg, rest),
        Some("voice" | "voices") => voice(cfg, rest),
        Some("addvoice" | "clonevoice") => voice(cfg, &[&["add".to_string()], rest].concat()),
        Some("designvoice") => voice(cfg, &[&["design".to_string()], rest].concat()),
        Some("serve") => serve(cfg, rest, false),
        Some("start") => SERVED.start(cfg, rest, |d| serve(cfg, rest, d)),
        Some("ps") => SERVED.ps(cfg, rest),
        Some("stop") => SERVED.stop(cfg, rest),
        Some("logs") => SERVED.logs(cfg, rest),
        _ => Err(USAGE.into()),
    }
}
