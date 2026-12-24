//! A model's functionality tags (system.models rows' `tags`: the front door's page filters every kind's list by them):
//! derived from its registry entry, else its model card - tools and tasks, the context's size, vision, drafts, what an
//! image, speech or 3D model does, its silo, whether it streams its weights, one copy over several cards, the licence's
//! commercial use - then the card's own `tags` (model-cards/README.md: Family, release day and tags). Words a person
//! reads on a chip: lowercase, short, the same for every model that has the property.

use serde_json::Value;

use super::life::{capabilities, s};
use super::registry;

/// A field of the entry, else of its card
fn field<'a>(m: &'a Value, card: Option<&'a Value>, k: &str) -> &'a Value {
    match m.get(k) {
        Some(v) if !v.is_null() => v,
        _ => card.and_then(|c| c.get(k)).unwrap_or(&Value::Null),
    }
}

/// The largest context a chat model's sessions have (`ctx`: "131072,32768", a number, or "4096")
fn ctx_max(v: &Value) -> Option<u64> {
    v.as_u64().or_else(|| v.as_str().and_then(|t| t.split(',').filter_map(|x| x.trim().parse::<u64>().ok()).max()))
}

/// The context's size class: 1M, 512K, 256K, 128K, 64K, 32K, else short
pub(crate) fn ctx_class(n: u64) -> &'static str {
    match n {
        n if n >= 1_000_000 => "1M ctx",
        n if n >= 512 * 1024 => "512K ctx",
        n if n >= 256 * 1024 => "256K ctx",
        n if n >= 128 * 1024 => "128K ctx",
        n if n >= 64 * 1024 => "64K ctx",
        n if n >= 32 * 1024 => "32K ctx",
        _ => "short ctx",
    }
}

/// The file roles (files, optional files, made-locally parts) of the entry and its card
fn roles(m: &Value, card: Option<&Value>) -> Vec<String> {
    [Some(m), card].into_iter().flatten()
        .flat_map(|v| ["files", "optional_files", "local"].into_iter().filter_map(move |b| v[b].as_object()))
        .flat_map(|o| o.keys().cloned()).collect()
}

/// A model's tags: `m` its registry entry (or, for a model not downloaded, its card), `card` its model card
pub(crate) fn tags(m: &Value, card: Option<&Value>) -> Vec<String> {
    let mut t: Vec<String> = Vec::new();
    let mut add = |x: &str| {
        if !t.iter().any(|y| y == x) {
            t.push(x.to_string());
        }
    };
    let kind = registry::kind_of(m).to_string();
    let roles = roles(m, card);
    let role = |p: &str| roles.iter().any(|r| r.starts_with(p));
    // what it does, as the front door's capabilities say (from the entry merged over its card's fields)
    let mut merged = card.cloned().unwrap_or(Value::Null);
    if let (Some(o), Some(e)) = (merged.as_object_mut(), m.as_object()) {
        o.extend(e.iter().filter(|(_, v)| !v.is_null()).map(|(k, v)| (k.clone(), v.clone())));
    } else if merged.is_null() {
        merged = m.clone();
    }
    let (caps, _) = capabilities(&merged);
    let cap = |c: &str| caps.contains(&c);
    match kind.as_str() {
        "llm" => {
            if field(m, card, "tools") == true {
                add("tools");
            }
            if field(m, card, "tasks") == true {
                add("tasks");
            }
            if let Some(n) = ctx_max(field(m, card, "ctx")) {
                add(ctx_class(n));
            }
            if role("vision") || field(m, card, "sidecars").as_array().is_some_and(|a| a.iter().filter_map(Value::as_str).any(|x| x.contains("vision") || x.contains("mmproj"))) {
                add("vision");
            }
            if role("draft") || role("mtp") || role("dspine") {
                add("draft");
            }
            if role("loop_adapter") {
                add("looped");
            }
        }
        "image" => {
            let controls = field(m, card, "controls");
            if controls.is_object() {
                add("generate");
                if controls["edit"].is_object() {
                    add("edit");
                }
                if controls["steps"]["max"].as_u64().is_some_and(|n| n <= 8) {
                    add("few-step");
                }
            }
            for (c, tag) in [("describe", "describe"), ("ocr", "ocr"), ("upscale", "upscale"), ("upscale_video", "video upscale"),
                             ("vectorize", "svg"), ("remove_background", "cutout"), ("layers", "layers"), ("depth", "depth"), ("rgba", "transparent")] {
                if cap(c) {
                    add(tag);
                }
            }
        }
        "audio" => {
            for (c, tag) in [("speech", "speech"), ("clone", "clone"), ("voice_design", "design"), ("builtin_voices", "voices"),
                             ("voice_direction", "direction"), ("vocal_events", "events"), ("multi_speaker", "multi-speaker"),
                             ("speech_edit", "speech edit"), ("realtime", "realtime"), ("transcribe", "transcribe"), ("isolate", "isolate"), ("voice_conversion", "voice conversion"),
                             ("song", "music"), ("sound_effects", "sound effects")] {
                if cap(c) {
                    add(tag);
                }
            }
        }
        "video" => {
            if field(m, card, "defaults")["steps"].as_u64().is_some_and(|n| n <= 8) {
                add("few-step");
            }
            if field(m, card, "does").as_array().is_some_and(|a| a.iter().any(|x| x == "regen2k")) {
                add("2k regen");
            }
        }
        "model3d" => {
            let does = |c: &str| field(m, card, "does").as_array().is_some_and(|a| a.iter().any(|x| x == c));
            if does("generate") {
                add(if does("splat") { "splats" } else { "mesh" });
            }
            for c in ["texture", "paint", "rig", "animate", "refine"] {
                if does(c) {
                    add(c);
                }
            }
        }
        _ => {}
    }
    // how it runs: its own tuned kernels, its weights read from the drive while it serves, one copy over several cards
    if field(m, card, "silo").as_str().map_or(!field(m, card, "silo").is_null(), |x| x != "none") {
        add("silo");
    }
    if field(m, card, "streams") == true {
        add("streams");
    }
    let gpus = s(card.unwrap_or(m), "gpus");
    if (kind == "llm" && (gpus == "all" || gpus.contains(','))) || registry::spans(&merged) {
        add("multi-gpu");
    }
    match field(m, card, "commercial").as_bool() {
        Some(true) => add("commercial"),
        Some(false) => add("non-commercial"),
        None => {}
    }
    for x in field(m, card, "tags").as_array().into_iter().flatten().filter_map(Value::as_str) {
        add(x);
    }
    t
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_chat_models_tags_come_from_its_card() {
        let card = json!({"id": "q", "kind": "llm", "arch": "qwen35", "tools": true, "tasks": false, "ctx": "262144,32768", "gpus": "all",
                          "silo": {"name": "qwen35"}, "streams": true, "commercial": true, "tags": ["code"],
                          "files": {"model": "k", "mtp": "k2", "vision": {"key": "v"}}});
        let entry = json!({"id": "q", "kind": "llm", "catalog": "q", "gpus": "0,1", "files": {"model": "/m/q.gguf"}});
        assert_eq!(tags(&entry, Some(&card)), ["tools", "256K ctx", "vision", "draft", "silo", "streams", "multi-gpu", "commercial", "code"]);
        // a model not downloaded: its card is the entry
        assert_eq!(tags(&card, None), ["tools", "256K ctx", "vision", "draft", "silo", "streams", "multi-gpu", "commercial", "code"]);
        let one = json!({"id": "o", "kind": "llm", "ctx": 1048576, "gpus": "0|1", "silo": "none", "commercial": false});
        assert_eq!(tags(&one, None), ["1M ctx", "non-commercial"]);
        assert_eq!(ctx_class(4096), "short ctx");
        assert_eq!(ctx_class(131072), "128K ctx");
    }

    #[test]
    fn image_speech_and_3d_tags_say_what_it_does() {
        let img = json!({"id": "i", "kind": "image", "arch": "qwen-image-2.1", "controls": {"edit": {"images": 2}, "steps": {"max": 8}}, "gpus": "0,1"});
        assert_eq!(tags(&img, None), ["generate", "edit", "few-step", "transparent"]);
        let ocr = json!({"id": "o", "kind": "image", "arch": "unlimited-ocr"});
        assert_eq!(tags(&ocr, None), ["ocr"]);
        let tts = json!({"id": "t", "kind": "audio", "arch": "x", "speech": ["clone", "design", "voices"], "commercial": false, "spans": true, "gpus": "0,1"});
        assert_eq!(tags(&tts, None), ["speech", "clone", "design", "voices", "multi-gpu", "non-commercial"]);
        let song = json!({"id": "s", "kind": "audio", "arch": "acestep"});
        assert_eq!(tags(&song, None), ["music"]);
        let m3d = json!({"id": "m", "kind": "model3d", "arch": "x", "does": ["generate", "texture"]});
        assert_eq!(tags(&m3d, None), ["mesh", "texture"]);
        let vid = json!({"id": "v", "kind": "video", "arch": "minimax-h3", "defaults": {"steps": 4}});
        assert_eq!(tags(&vid, None), ["few-step"]);
    }
}
