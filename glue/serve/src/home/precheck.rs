//! A job's request checked when it is submitted (wait: false answers at once): the values its server would refuse -
//! steps a few-step model does not run, a size, a sampler, a picture that does not decode, a file to carry on from -
//! are a 400 now, not a failed job later. The servers still check everything; this is what can be known without the
//! model loaded (the registry: its defaults and its own sigmas).

use serde_json::{json, Value};

use super::life::s;
use super::Home;

type Fail = (u16, String);

fn bad(m: String) -> Fail {
    (400, m)
}

/// A number field: none, or a number within [lo, hi]
fn number(b: &Value, k: &str, lo: f64, hi: f64) -> Result<Option<f64>, Fail> {
    match &b[k] {
        Value::Null => Ok(None),
        v => {
            let x = v.as_f64().ok_or_else(|| bad(format!("{k}: a number")))?;
            if !(lo..=hi).contains(&x) {
                return Err(bad(format!("{k} {x}: from {lo} to {hi}")));
            }
            Ok(Some(x))
        }
    }
}

/// A whole-number field within [lo, hi]
fn whole(b: &Value, k: &str, lo: u64, hi: u64) -> Result<Option<u64>, Fail> {
    match &b[k] {
        Value::Null => Ok(None),
        v => {
            let x = v.as_u64().ok_or_else(|| bad(format!("{k}: a whole number")))?;
            if !(lo..=hi).contains(&x) {
                return Err(bad(format!("{k} {x}: from {lo} to {hi}")));
            }
            Ok(Some(x))
        }
    }
}

/// The grid an image model's picture sides are multiples of: HunyuanImage's is 32, the others' 16
pub fn size_multiple(m: &Value) -> u32 {
    if m["arch"] == "hunyuanimage-2.1" { 32 } else { 16 }
}

/// The largest Z-Image-Turbo picture: 2048 x 2048 (nextcuda's cap is 2.36 MP for 12 GB cards; ours fit 4.19 MP: 23.7 GiB)
pub const Z_IMAGE_MAX_PIXELS: u64 = 4_194_304;

/// Z-Image-Turbo's request rules (the platform's shape, as nextcuda serves it): sides multiples of 16 from 256 to 2048,
/// at most Z_IMAGE_MAX_PIXELS; steps 1 to 50; shift above 0, at most 20; no guidance (cfg absent, 0 or 1; no negative
/// prompt); euler and shift only; no LoRAs, transparency or init picture; text to image only
pub fn z_image_rules(edit: bool, b: &Value) -> Result<(), String> {
    if edit {
        return Err("Z-Image-Turbo makes pictures from text only: no image.edit".into());
    }
    if !b["negative_prompt"].as_str().unwrap_or("").trim().is_empty() {
        return Err("Z-Image-Turbo takes no negative prompt: it is distilled from guidance (8 steps, one pass a step, no CFG)".into());
    }
    match &b["cfg"] {
        Value::Null => {}
        v if v.as_f64() == Some(0.0) || v.as_f64() == Some(1.0) => {}
        v => return Err(format!("cfg {v}: Z-Image-Turbo runs without guidance (leave cfg out, or 0 or 1)")),
    }
    if let Some(sz) = b["size"].as_str().filter(|s| *s != "auto") {
        let (w, h) = sz.split_once('x').and_then(|(w, h)| Some((w.parse::<u64>().ok()?, h.parse::<u64>().ok()?))).ok_or_else(|| format!("size {sz}: WIDTHxHEIGHT"))?;
        if w % 16 != 0 || h % 16 != 0 || !(256..=2048).contains(&w) || !(256..=2048).contains(&h) || w * h > Z_IMAGE_MAX_PIXELS {
            return Err(format!("size {sz}: sides multiples of 16 from 256 to 2048, at most {Z_IMAGE_MAX_PIXELS} pixels (2048 x 2048)"));
        }
    }
    if !b["steps"].is_null() && b["steps"].as_u64().is_none_or(|s| !(1..=50).contains(&s)) {
        return Err(format!("steps {}: from 1 to 50 (the Turbo's own: 8)", b["steps"]));
    }
    if !b["shift"].is_null() && b["shift"].as_f64().is_none_or(|s| !(s > 0.0 && s <= 20.0)) {
        return Err(format!("shift {}: above 0, at most 20 (the model's: 3)", b["shift"]));
    }
    let named = |k: &str| b[k].as_str().filter(|v| !v.is_empty() && *v != "default").map(str::to_ascii_lowercase);
    if let Some(v) = named("sampler").filter(|v| v != "euler") {
        return Err(format!("sampler {v}: Z-Image-Turbo runs euler only"));
    }
    if let Some(v) = named("schedule").filter(|v| v != "shift") {
        return Err(format!("schedule {v}: Z-Image-Turbo runs shift only"));
    }
    if b["loras"].as_array().is_some_and(|l| !l.is_empty()) {
        return Err("loras: Z-Image-Turbo takes none".into());
    }
    if b["rgba"] == true || b["transparent"] == true {
        return Err("rgba: Z-Image-Turbo makes opaque pictures".into());
    }
    if ["image", "init_image"].iter().any(|k| b[*k].as_str().is_some_and(|v| !v.is_empty())) {
        return Err("image: Z-Image-Turbo makes pictures from text only (no init picture)".into());
    }
    Ok(())
}

/// Jeveration's request rules: one pass, 512 x 512 only; no negative prompt, guidance, steps other than 1, LoRAs,
/// transparency or picture; text to image only
pub fn jeveration_rules(edit: bool, b: &Value) -> Result<(), String> {
    if edit {
        return Err("Jeveration makes pictures from text only: no image.edit".into());
    }
    if !b["negative_prompt"].as_str().unwrap_or("").trim().is_empty() {
        return Err("Jeveration takes no negative prompt: one forward pass, no guidance".into());
    }
    match &b["cfg"] {
        Value::Null => {}
        v if v.as_f64() == Some(0.0) || v.as_f64() == Some(1.0) => {}
        v => return Err(format!("cfg {v}: Jeveration runs without guidance (leave cfg out, or 0 or 1)")),
    }
    if let Some(sz) = b["size"].as_str().filter(|s| *s != "auto") {
        if sz != "512x512" {
            return Err(format!("size {sz}: Jeveration draws 512x512 only"));
        }
    }
    if !b["steps"].is_null() && b["steps"].as_u64() != Some(1) {
        return Err(format!("steps {}: Jeveration is one forward pass (steps 1)", b["steps"]));
    }
    if b["loras"].as_array().is_some_and(|l| !l.is_empty()) {
        return Err("loras: Jeveration takes none".into());
    }
    if b["rgba"] == true || b["transparent"] == true {
        return Err("rgba: Jeveration makes opaque pictures".into());
    }
    if ["image", "init_image"].iter().any(|k| b[*k].as_str().is_some_and(|v| !v.is_empty())) {
        return Err("image: Jeveration makes pictures from text only (no init picture)".into());
    }
    Ok(())
}

/// The steps an image model takes (image.info's steps): its default, and the only count a few-step model runs
pub fn steps_of(m: &Value) -> Value {
    let own = m["env"]["NS_QI_SIGMAS"].as_str().map(|v| v.split(',').filter(|x| !x.trim().is_empty()).count());
    let default = m["defaults"]["steps"].as_u64().or(own.map(|n| n as u64));
    match own {
        Some(n) => json!({"default": default, "locked": true, "allowed": [n], "min": n, "max": n,
                          "note": format!("a few-step model: its own {n} levels; another count is refused (other schedules than shift take any)")}),
        None => json!({"default": default, "locked": false, "allowed": Value::Null, "min": 1, "max": 100}),
    }
}

/// A job's queue keys: priority -9..9, held and queue true or false, project and batch text
fn queue_fields(b: &Value) -> Result<(), Fail> {
    if !b["priority"].is_null() && b["priority"].as_i64().is_none_or(|p| !(-9..=9).contains(&p)) {
        return Err(bad(format!("priority {}: a whole number from -9 to 9", b["priority"])));
    }
    for k in ["held", "queue"] {
        if !b[k].is_null() && !b[k].is_boolean() {
            return Err(bad(format!("{k} {}: true or false", b[k])));
        }
    }
    for k in ["project", "batch"] {
        if !b[k].is_null() && !b[k].is_string() {
            return Err(bad(format!("{k} {}: a name (text)", b[k])));
        }
    }
    Ok(())
}

impl Home {
    /// image.layers: the model (named: it must decompose), `layers` 2 to 10, `resolution` 640 or 1024, steps, cfg, the
    /// picture decoded
    fn precheck_layers(&self, b: &Value, all: &[Value]) -> Result<(), Fail> {
        self.decomposer_for(b, all)?;
        whole(b, "layers", 2, 10)?;
        whole(b, "steps", 10, 100)?;
        number(b, "cfg", 1.0, 20.0)?;
        if let Some(r) = whole(b, "resolution", 0, u64::MAX)? {
            if r != 640 && r != 1024 {
                return Err(bad(format!("resolution {r}: 640 or 1024")));
            }
        }
        for k in ["cfg_normalize", "use_en_prompt"] {
            if !b[k].is_null() && !b[k].is_boolean() {
                return Err(bad(format!("{k} {}: true or false", b[k])));
            }
        }
        if let Some(f) = b["response_format"].as_str() {
            if !["url", "b64_json", "blob"].contains(&f) {
                return Err(bad(format!("response_format {f}: url, b64_json or blob")));
            }
        }
        let bytes = crate::media::bytes(b["image"].as_str().unwrap_or("")).map_err(|e| bad(format!("image: {e}")))?;
        crate::image::picture(&bytes, "image").map(|_| ()).map_err(bad)
    }

    /// The checks for `name` (a job method) before it is queued
    pub(super) fn precheck(&self, name: &str, b: &Value, all: &[Value]) -> Result<(), Fail> {
        queue_fields(b)?;
        match name {
            "image.generate" | "image.edit" => self.precheck_image(name == "image.edit", b, all),
            "video.control" if super::control::by_model(name, b) => self.precheck_control(b, all),
            // a model that is not a remover, refused at submit (wait: false too) in the platform's words
            "image.remove_background" => match b["model"].as_str().and_then(|id| super::api::not_a_remover(id, all)) {
                Some(why) => Err(bad(why)),
                None => Ok(()),
            },
            // the remover named to cut the pictures out first
            "model3d.generate" => match b["remover"].as_str().and_then(|id| super::api::not_a_remover(id, all)) {
                Some(why) => Err(bad(format!("remover: {why}"))),
                None => Ok(()),
            },
            // a model that does not decompose, the layer count, the bucket and the picture, refused at submit (wait: false too)
            "image.layers" => self.precheck_layers(b, all),
            // the target, the settings and the describer known now; the picture decodes (wait: false too)
            "image.describe" => {
                let (family, target_model) = super::api::describe_target(b["target"].as_str().unwrap_or(""), all)?;
                crate::describe::Ask::from_body(b, family, target_model).map_err(bad)?;
                self.describer(b, all)?;
                let bytes = crate::media::bytes(b["image"].as_str().unwrap_or("")).map_err(|e| bad(format!("image: {e}")))?;
                crate::image::picture(&bytes, "image").map(|_| ()).map_err(bad)
            }
            "audio.speak" => self.precheck_speak(b, all),
            "audio.voices.enroll" => self.precheck_enroll(b, all),
            // a model that is not an isolator, and the numbers, refused at submit (wait: false too)
            "audio.isolate" => {
                if let Some(id) = b["model"].as_str().filter(|id| !id.is_empty()) {
                    if all.iter().any(|m| m["id"] == id) && !all.iter().any(|m| m["id"] == id && super::api::is_isolator(m)) {
                        return Err(bad(format!("{id} does not isolate voices (voice-isolator, voice-isolator-realtime do)")));
                    }
                }
                if b["audio"].as_str().is_none_or(|a| a.trim().is_empty()) {
                    return Err(bad("audio: the recording (base64, a data: URL or upload:<name>)".into()));
                }
                if let Some(ms) = number(b, "lookahead_ms", 0.0, 40.0)? {
                    if ![0.0, 20.0, 40.0].contains(&ms) {
                        return Err(bad(format!("lookahead_ms {ms}: 0, 20 or 40")));
                    }
                }
                number(b, "rate", 8000.0, 192000.0)?;
                number(b, "chunk_seconds", 0.05, 60.0)?;
                number(b, "overlap_seconds", 0.0, 30.0).map(|_| ())
            }
            // a model that is not a voice converter, a missing source or voice, and the numbers, refused at submit (wait: false too)
            "audio.styletransfer" => {
                if let Some(id) = b["model"].as_str().filter(|id| !id.is_empty()) {
                    if all.iter().any(|m| m["id"] == id) && !all.iter().any(|m| m["id"] == id && super::api::is_converter(m)) {
                        return Err(bad(format!("{id} does not convert voices (cosyvoice3-vc and seed-vc-sing do)")));
                    }
                }
                if b["source"].as_str().is_none_or(|a| a.trim().is_empty()) {
                    return Err(bad("source: the recording to re-speak (base64, a data: URL or upload:<name>)".into()));
                }
                let has = |k: &str| b[k].as_str().is_some_and(|a| !a.trim().is_empty());
                if !has("target") && !has("voice") {
                    return Err(bad("target (a recording of the voice: base64, a data: URL or upload:<name>) or voice (a saved voice's name): one is required".into()));
                }
                if has("voice") && !has("target") && self.voices().get(b["voice"].as_str().unwrap_or("")).is_none() {
                    return Err(bad(format!("voice {}: no saved voice of that name (audio.voices.list)", b["voice"].as_str().unwrap_or(""))));
                }
                number(b, "rate", 8000.0, 192000.0).map(|_| ())
            }
            "audio.generate" => {
                number(b, "seconds", 1.0, 600.0)?;
                whole(b, "steps", 1, 200)?;
                number(b, "cfg", 0.0, 30.0)?;
                self.precheck_song(b, all)
            }
            _ => Ok(()),
        }
    }

    /// A song's task: one made from a recording needs the recording and a model that takes one (acestep; yue2 a cover)
    fn precheck_song(&self, b: &Value, all: &[Value]) -> Result<(), Fail> {
        let task = b["task"].as_str().or(b["options"]["task"].as_str()).unwrap_or("text2music");
        if !["text2music", "cover", "repaint", "edit", "lego"].contains(&task) {
            return Err(bad(format!("task {task}: text2music, cover, repaint, edit or lego")));
        }
        let has_audio = b["audio"].as_str().is_some_and(|a| !a.trim().is_empty());
        if task != "text2music" && !has_audio {
            return Err(bad(format!("task {task}: the recording to make it from (audio: base64, a data: URL or upload:<name>)")));
        }
        if task == "edit" && b["source_lyrics"].as_str().or(b["options"]["source-lyrics"].as_str()).is_none_or(|l| l.trim().is_empty()) {
            return Err(bad("task edit: source_lyrics (the words the recording sings now)".into()));
        }
        for k in ["cover_strength", "cover_noise", "repaint_strength"] {
            number(b, k, 0.0, 1.0)?;
        }
        number(b, "repaint_start", -600.0, 600.0)?;
        number(b, "repaint_end", -1.0, 600.0)?;
        if has_audio || task != "text2music" {
            let id = self.pick("audio", b, all)?;
            if let Some(m) = all.iter().find(|m| m["id"] == id.as_str()) {
                match s(m, "arch").as_str() {
                    "acestep" => {}
                    // yue2: a cover - the recording's score (SheetSage2, its sheetsage file) sung in the new style
                    "yue2" if task == "text2music" || task == "cover" => {
                        if m["files"].is_object() && m["files"]["sheetsage"].is_null() {
                            return Err(bad(format!("{id} makes a cover with its sheetsage file (SheetSage2), which it has not: nextsycl models pull {id}")));
                        }
                        if b["abc"].as_str().is_some_and(|a| !a.trim().is_empty()) {
                            return Err(bad(format!("{id}: a recording (audio) or a score (abc) - the recording's score is its transcription")));
                        }
                        if b["cot"].as_str().or(b["options"]["cot"].as_str()) == Some("off") {
                            return Err(bad(format!("{id}: a cover sings over the recording's score - cot melody (the default) or full")));
                        }
                    }
                    "yue2" => return Err(bad(format!("{id} makes covers (a recording's melody sung anew); task {task} is acestep-1.5's"))),
                    _ => return Err(bad(format!("{id} makes no song from a recording: name a model that does (acestep-1.5; yue2-3b-q8 for a cover)"))),
                }
            }
        }
        Ok(())
    }

    fn precheck_image(&self, edit: bool, b: &Value, all: &[Value]) -> Result<(), Fail> {
        let id = self.pick("image", b, all)?;
        let m = all.iter().find(|x| x["id"] == id.as_str()).cloned().unwrap_or(Value::Null);
        if m["arch"] == "z-image" {
            z_image_rules(edit, b).map_err(bad)?;
        }
        if m["arch"] == "jeveration" {
            jeveration_rules(edit, b).map_err(bad)?;
        }
        whole(b, "n", 1, 8)?;
        if let Some(f) = b["response_format"].as_str() {
            if !["url", "b64_json", "blob"].contains(&f) {
                return Err(bad(format!("response_format {f}: url, b64_json or blob")));
            }
        }
        match b["size"].as_str() {
            None | Some("auto") => {}
            Some(sz) => {
                let wh = sz.split_once('x').and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)));
                match wh {
                    Some((w, h)) if w >= 64 && h >= 64 && w % size_multiple(&m) == 0 && h % size_multiple(&m) == 0 => {}
                    Some(_) => return Err(bad(format!("size {sz}: both sides multiples of {}, at least 64", size_multiple(&m)))),
                    None => return Err(bad(format!("size {sz}: WIDTHxHEIGHT"))),
                }
            }
        }
        if !b["size"].is_null() && !b["size"].is_string() {
            return Err(bad("size: \"WIDTHxHEIGHT\" or \"auto\"".into()));
        }
        let name = |k: &str| b[k].as_str().filter(|v| !v.is_empty() && *v != "default").map(str::to_string);
        if let Some(v) = name("sampler") {
            nextsycl_image::Sampler::parse(&v).ok_or_else(|| bad(format!("sampler {v}?")))?;
        }
        let schedule = name("schedule");
        if let Some(v) = &schedule {
            nextsycl_image::Schedule::parse(v).ok_or_else(|| bad(format!("schedule {v}?")))?;
        }
        let steps = whole(b, "steps", 1, 100)?;
        // a few-step model runs its own levels (unless another schedule, or the request's own sigmas)
        let own = m["env"]["NS_QI_SIGMAS"].as_str().map(|v| v.split(',').filter(|x| !x.trim().is_empty()).count());
        let shift = schedule.as_deref().is_none_or(|v| v.eq_ignore_ascii_case("shift"));
        if let (Some(n), Some(st), true, true) = (own, steps, shift, b["options"]["sigmas"].is_null()) {
            if st as usize != n {
                return Err(bad(format!("steps {st}: {id} runs its own {n} sigmas (a few-step distill) - send {n} or leave steps out")));
            }
        }
        // guidance above 1 without a negative prompt runs against an empty one (every engine here)
        number(b, "cfg", 0.0, 30.0)?;
        let strength = number(b, "strength", 0.05, 1.0)?.unwrap_or(1.0);
        let pics: Vec<(String, &str)> = if edit {
            let list: Vec<&Value> = match (&b["images"], &b["image"]) {
                (Value::Array(a), _) => a.iter().collect(),
                (_, v @ Value::String(_)) => vec![v],
                _ => Vec::new(),
            };
            if list.is_empty() {
                return Err(bad("images: one to 8 pictures (base64 or data: URLs)".into()));
            }
            if list.len() > 8 {
                return Err(bad(format!("images: {} pictures, at most 8", list.len())));
            }
            list.iter().enumerate().map(|(i, v)| v.as_str().map(|x| (format!("images[{i}]"), x)).ok_or_else(|| bad(format!("images[{i}]: a base64 string or data: URL"))))
                .collect::<Result<_, _>>()?
        } else {
            match ["image", "init_image"].iter().find_map(|k| b[*k].as_str().filter(|v| !v.is_empty())) {
                Some(x) => {
                    if strength >= 1.0 {
                        return Err(bad("image (an init picture) needs strength below 1: at 1 the picture would be ignored".into()));
                    }
                    vec![("image".to_string(), x)]
                }
                None if strength < 1.0 => return Err(bad("strength: needs a picture to start from (image, an init picture; or image.edit)".into())),
                None => Vec::new(),
            }
        };
        if edit && b["reference"] == false && strength >= 1.0 {
            return Err(bad("reference false (a plain img2img) needs strength below 1".into()));
        }
        for (what, data) in pics {
            let bytes = crate::media::bytes(data).map_err(|e| bad(format!("{what}: {e}")))?;
            crate::image::picture(&bytes, &what).map_err(bad)?;
        }
        Ok(())
    }

    fn precheck_speak(&self, b: &Value, all: &[Value]) -> Result<(), Fail> {
        if s(b, "input").trim().is_empty() && s(b, "text").trim().is_empty() {
            return Err(bad("input (the text to say): required".into()));
        }
        let id = self.speech_model(b, all)?;
        let m = all.iter().find(|x| x["id"] == id.as_str()).cloned().unwrap_or(Value::Null);
        let can = |c: &str| m["speech"].as_array().is_some_and(|a| a.iter().any(|x| x == c));
        number(b, "seconds", 0.5, 600.0)?;
        number(b, "cfg", 0.0, 30.0)?;
        let saved = |v: &str| self.voices().get(v).is_some();
        let carried = s(b, "continue_from");
        if !carried.is_empty() {
            if !can("clone") {
                return Err(bad(format!("continue_from: {id} does not clone a voice - use a model that does (qwen3-tts-base, voxcpm2) or leave model out")));
            }
            let name = carried.rsplit('/').next().unwrap_or(&carried).to_string();
            if !name.ends_with(".wav") || !name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) {
                return Err(bad(format!("continue_from {name}: a speech file's name (<name>.wav, as audio.speak answered)")));
            }
            let out = self.o.cfg.get("NS_AUDIO_OUT").unwrap_or_else(|| format!("{}/.local/share/nextsycl/audio", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())));
            let path = std::path::Path::new(&out).join(&name);
            let said = nextsycl_audio::wav_info(&path).map_err(|_| (404, format!("continue_from {name}: no speech file of that name here")))?.0;
            if !said.iter().any(|(k, v)| k == "INAM" && !v.trim().is_empty()) {
                return Err(bad(format!("continue_from {name}: the file does not say what it says (not speech made here)")));
            }
        }
        let voice = s(b, "voice");
        // the model's own voices and languages, from its config (Qwen3-TTS: talker_config); a model without lists
        // (VoxCPM2) takes any language
        let (own_voices, own_langs) = speech_lists(&m);
        let lang = s(b, "language").to_lowercase();
        if !lang.is_empty() && lang != "auto" && !own_langs.is_empty() && !own_langs.contains(&lang) {
            let shown: Vec<&str> = own_langs.iter().map(String::as_str).filter(|l| !l.ends_with("_dialect")).collect();
            return Err(bad(format!("language {lang}: not one {id} speaks ({}, or auto)", shown.join(", "))));
        }
        if !voice.is_empty() && carried.is_empty() && can("voices") && !saved(&voice) && !own_voices.is_empty() && nextsycl_audio::builtin_voice(&own_voices, &voice).is_none() {
            return Err(bad(format!("voice {voice}: not a built-in voice of {id} ({}) nor a saved one (audio.voices.list)", own_voices.join(", "))));
        }
        if !voice.is_empty() && carried.is_empty() && !can("voices") && !saved(&voice) {
            return Err(bad(format!("voice {voice}: not a saved voice (audio.voices.list), and {id} has no built-in voices")));
        }
        // a saved voice: a model that clones it, or one it is enrolled for (no recording or carry-on beside it)
        let enrolled = carried.is_empty() && s(b, "ref_audio").is_empty() && super::api::enrolled_for(&self.voices(), &voice, &m);
        if !voice.is_empty() && saved(&voice) && !can("clone") && !enrolled {
            return Err(bad(match can("enrolled") {
                true => format!("voice {voice} is a saved voice not enrolled for {id}: enroll it (nextsycl audio voice enroll {voice}, experimental) or \
                                 use a model that clones (qwen3-tts-base, voxcpm2)"),
                false => format!("voice {voice} is a saved voice: speak it with a model that clones (qwen3-tts-base, voxcpm2)"),
            }));
        }
        // a model that clones only with the transcript: a saved voice must have one, a recording its ref_text
        if can("transcript") {
            if !voice.is_empty() && carried.is_empty() && self.voices().get(&voice).is_some_and(|v| v["text"].as_str().is_none_or(|t| t.trim().is_empty())) {
                return Err(bad(format!("voice {voice}: {id} clones only with what the sample says, and this voice has no transcript - add it again with text, or leave model out")));
            }
            if b["ref_audio"].as_str().is_some_and(|a| !a.is_empty()) && s(b, "ref_text").trim().is_empty() {
                return Err(bad(format!("ref_text: {id} clones from a recording and its exact transcript")));
            }
        }
        // a multi-speaker script's voices (speakers; voices / ref_audios folded into it before): a saved voice, a
        // recording, or {ref_audio | voice, ref_text}, a speaker each
        let items: Vec<&Value> = b["speakers"].as_array().map(|a| a.iter().collect()).unwrap_or_default();
        if !items.is_empty() {
            if !can("speakers") {
                return Err(bad(format!("speakers: {id} speaks one voice - use a model of several speakers (vibevoice-1.5b) or leave model out")));
            }
            if !voice.is_empty() || b["ref_audio"].as_str().is_some_and(|a| !a.is_empty()) || !carried.is_empty() {
                return Err(bad("speakers name every speaker's voice: not with voice, ref_audio or continue_from".into()));
            }
            if items.len() > 4 {
                return Err(bad(format!("speakers: {} speakers, at most 4", items.len())));
            }
            for (i, v) in items.iter().enumerate() {
                let (x, _, as_voice) = crate::voices::speaker_item(v)
                    .ok_or_else(|| bad(format!("speakers[{i}]: a saved voice's name, a recording, or {{ref_audio | voice, ref_text}}")))?;
                if saved(x) {
                    continue;
                }
                if as_voice {
                    return Err(bad(format!("speakers[{i}]: {x:?} is not a saved voice (audio.voices.list)")));
                }
                let bytes = crate::media::bytes(x).map_err(|e| bad(format!("speakers[{i}]: not a saved voice (audio.voices.list), nor a recording ({e})")))?;
                nextsycl_audio::decode_audio(&bytes).map_err(|e| bad(format!("speakers[{i}]: {e}")))?;
            }
        }
        if let Some(a) = b["ref_audio"].as_str().filter(|a| !a.is_empty()) {
            if !can("clone") {
                return Err(bad(format!("ref_audio: {id} does not clone a voice")));
            }
            let wav = crate::media::bytes(a).map_err(|e| bad(format!("ref_audio: {e}")))?;
            nextsycl_audio::decode_wav(&wav).map_err(|e| bad(format!("ref_audio: {e} (a WAV)")))?;
        }
        Ok(())
    }
}

/// A speech model's built-in voices and languages (lower case), read from its config file, else from its entry's own
/// `voices` / `languages` (a card's, for a model whose file holds them: Voxtral TTS's GGUF); empty: no list (any)
pub fn speech_lists(m: &Value) -> (Vec<String>, Vec<String>) {
    let Some(c) = m["files"]["config"].as_str().and_then(|p| std::fs::read(p).ok()).and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else {
        let list = |k: &str| -> Vec<String> { m[k].as_array().into_iter().flatten().filter_map(|x| x.as_str()).map(str::to_lowercase).collect() };
        return (list("voices"), list("languages"));
    };
    let keys = |k: &str| -> Vec<String> { c["talker_config"][k].as_object().into_iter().flatten().map(|(n, _)| n.to_lowercase()).collect() };
    (keys("spk_id"), keys("codec_language_id"))
}


#[cfg(test)]
mod tests {
    use super::{number, size_multiple, speech_lists, steps_of, whole};

    #[test]
    fn each_engine_has_its_own_grid() {
        assert_eq!(size_multiple(&json!({"arch": "hunyuanimage-2.1"})), 32);
        assert_eq!(size_multiple(&json!({"arch": "moss-image"})), 16);
    }
    use serde_json::json;

    #[test]
    fn jeveration_takes_one_pass_at_512() {
        let ok = |b: serde_json::Value| super::jeveration_rules(false, &b);
        assert!(ok(json!({"prompt": "p", "size": "512x512", "steps": 1, "cfg": 1})).is_ok());
        for bad in [json!({"size": "1024x1024"}), json!({"steps": 8}), json!({"negative_prompt": "x"}), json!({"cfg": 4}), json!({"loras": [{"name": "a"}]}), json!({"rgba": true})] {
            assert!(ok(bad).is_err());
        }
        assert!(super::jeveration_rules(true, &json!({"prompt": "p"})).is_err());
    }

    #[test]
    fn z_image_turbo_takes_the_platforms_shape() {
        let ok = |b: serde_json::Value| super::z_image_rules(false, &b);
        assert!(ok(json!({"prompt": "p", "size": "1024x1024", "steps": 8, "shift": 3.0, "cfg": 0})).is_ok());
        assert!(ok(json!({"prompt": "p", "size": "2048x1152", "cfg": 1, "sampler": "euler", "schedule": "shift"})).is_ok());
        assert!(ok(json!({"prompt": "p", "size": "2048x2048"})).is_ok());
        assert_eq!(ok(json!({"negative_prompt": "blurry"})).unwrap_err(),
                   "Z-Image-Turbo takes no negative prompt: it is distilled from guidance (8 steps, one pass a step, no CFG)");
        assert!(ok(json!({"negative_prompt": "  "})).is_ok());
        for bad in [json!({"cfg": 3}), json!({"size": "1000x1000"}), json!({"size": "240x1024"}), json!({"size": "2064x1024"}), json!({"steps": 0}),
                    json!({"steps": 51}), json!({"shift": 0}), json!({"shift": 21}), json!({"sampler": "dpmpp_2m"}), json!({"schedule": "karras"}),
                    json!({"loras": ["x"]}), json!({"rgba": true}), json!({"image": "upload:x.png"})] {
            assert!(ok(bad.clone()).is_err(), "{bad}");
        }
        assert!(super::z_image_rules(true, &json!({"prompt": "p"})).is_err());
    }

    #[test]
    fn a_few_step_model_locks_its_steps() {
        let turbo = json!({"defaults": {"steps": 6}, "env": {"NS_QI_SIGMAS": "1,0.9375,0.875,0.75,0.5,0.25"}});
        let s = steps_of(&turbo);
        assert_eq!((s["locked"].as_bool(), s["allowed"].clone(), s["default"].as_u64()), (Some(true), json!([6]), Some(6)));
        let full = steps_of(&json!({"defaults": {"steps": 40}}));
        assert_eq!((full["locked"].as_bool(), full["max"].as_u64()), (Some(false), Some(100)));
        assert!(full["allowed"].is_null());
    }

    #[test]
    fn queue_keys_are_checked() {
        assert!(super::queue_fields(&json!({"priority": 3, "held": true, "queue": false, "project": "film"})).is_ok());
        for b in [json!({"priority": 10}), json!({"priority": 1.5}), json!({"held": "yes"}), json!({"project": 4})] {
            assert_eq!(super::queue_fields(&b).unwrap_err().0, 400, "{b}");
        }
    }

    #[test]
    fn numbers_are_checked_against_their_range() {
        let b = json!({"steps": 8, "cfg": "high", "strength": 0.01, "n": 2.5});
        assert_eq!(whole(&b, "steps", 1, 100).unwrap(), Some(8));
        assert!(whole(&b, "steps", 1, 6).unwrap_err().1.starts_with("steps 8:"));
        assert!(number(&b, "cfg", 0.0, 30.0).is_err());
        assert!(number(&b, "strength", 0.05, 1.0).unwrap_err().1.starts_with("strength"));
        assert!(whole(&b, "n", 1, 8).is_err(), "not a whole number");
        assert_eq!(whole(&b, "seed", 0, 9).unwrap(), None);
    }

    #[test]
    fn a_speech_model_lists_its_voices_from_its_config() {
        let dir = std::env::temp_dir().join(format!("ns-precheck-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("config.json");
        std::fs::write(&p, r#"{"talker_config": {"spk_id": {"Ryan": 1, "serena": 2}, "codec_language_id": {"english": 1, "beijing_dialect": 2}}}"#).unwrap();
        let (v, l) = speech_lists(&json!({"files": {"config": p.to_str().unwrap()}}));
        assert!(v.contains(&"ryan".to_string()) && v.contains(&"serena".to_string()));
        assert!(l.contains(&"english".to_string()));
        // no config (VoxCPM2's has no lists): any
        assert_eq!(speech_lists(&json!({})), (Vec::new(), Vec::new()));
        // no config but the entry's own lists (Voxtral TTS's card)
        let (v, l) = speech_lists(&json!({"voices": ["Neutral_Female", "fr_male"], "languages": ["french"]}));
        assert_eq!((v, l), (vec!["neutral_female".to_string(), "fr_male".to_string()], vec!["french".to_string()]));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
