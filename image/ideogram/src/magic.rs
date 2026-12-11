//! The magic prompt (Ideogram's `Qwen3VlLoraMagicPrompt`, from `ideogram-ai/Ideogram-4.6-dev`'s `magic_prompt_lora/`): the text
//! encoder's own Qwen3-VL-8B with a LoRA (rank 128, alpha 32, side paths on every projection) and its own `lm_head` writes the
//! JSON caption the DiT was trained on. The adapter and the head are read for a rewrite and dropped after it: they are 3.9 GB the
//! card does not hold between prompts (the load reserves their room: `plan_bytes`).
//!
//! ```text
//!   text to image: two calls, each  <|im_start|>system\n{system prompt}<|im_end|>\n<|im_start|>user\nAspect ratio: {W:H}\nPrompt: {text}<|im_end|>\n<|im_start|>assistant\n
//!     1. text_to_image_brief : the short prompt -> {"aspect_ratio": ..., "prompt": "<YAML-style brief>"}   (the brief is kept)
//!     2. text_to_image_caption: the brief -> the caption JSON, minified, its aspect_ratio and any bbox dropped,
//!        each element's keys in the verifier's order (type, bbox, text, desc, color_palette)
//!   sampled as generation_config.json says (temperature 0.7, top-k 20, top-p 0.8; the seed makes it repeatable), at most
//!   `max_new` tokens a call (a longer answer is an error, as Ideogram's: it would be cut off)
//! ```
//!
//! The system prompts, the sampling and the adapter are Ideogram's files under Ideogram's license: they are fetched with the model
//! (the card's `magic-*` files), never kept in this repository.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use nextsycl_image::{Error, Result};
use nextsycl_qwen3vl::chat::{Finish, WriteOptions};

use crate::json::{parse, J};
use crate::te::TextEncoder;

pub const BRIEF: &str = "text_to_image_brief";
pub const CAPTION: &str = "text_to_image_caption";
pub const EDIT: &str = "image_to_image";
/// Ideogram's default cap on one answer's tokens (`DEFAULT_MAX_NEW_TOKENS`); ours is smaller by default (`NS_IDEO_MAGIC_TOKENS`: the
/// key / value cache is on the card)
pub const MAX_NEW_TOKENS: usize = 4096;
/// rewrites kept (directive 1: a prompt seen before is not written again)
pub const KEPT: usize = 16;
/// the keys of a caption element, in the order Ideogram's verifier expects
const ELEMENT_KEYS: [&str; 5] = ["type", "bbox", "text", "desc", "color_palette"];

/// What the card's files give
#[derive(Clone, Debug)]
pub struct Files {
    /// the folder with `adapter_config.json` and `adapter_model.safetensors`
    pub adapter_dir: PathBuf,
    /// `lm_head.safetensors`: the language model's head (the text encoder file has none)
    pub head: PathBuf,
    /// `system_prompts.json`
    pub prompts: PathBuf,
    /// `generation_config.json`
    pub sampling: PathBuf,
}

/// The files the engine was given, if it was given the magic prompt's (`magic-adapter` and its siblings)
pub fn files_of(get: &dyn Fn(&str) -> Option<PathBuf>) -> Result<Option<Files>> {
    let Some(adapter) = get("magic-adapter") else { return Ok(None) };
    let need = |r: &str| get(r).ok_or_else(|| Error(format!("the magic prompt: no {r} file (the card's files name them all: magic-adapter, magic-config, magic-head, magic-prompts, magic-sampling)")));
    let config = need("magic-config")?;
    let dir = adapter.parent().map(Path::to_path_buf).unwrap_or_default();
    if config.parent() != adapter.parent() {
        return Err(Error(format!("the magic prompt: {} and {} are not in one folder (a PEFT adapter's files go together)", adapter.display(), config.display())));
    }
    Ok(Some(Files { adapter_dir: dir, head: need("magic-head")?, prompts: need("magic-prompts")?, sampling: need("magic-sampling")? }))
}

/// The three system prompts
#[derive(Clone, Debug)]
pub struct Prompts {
    pub brief: String,
    pub caption: String,
    pub edit: String,
}

pub fn read_prompts(path: &Path) -> Result<Prompts> {
    let text = std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let get = |k: &str| -> Result<String> {
        v[k]["text"].as_str().map(str::to_string).ok_or_else(|| Error(format!("{}: no {k} system prompt", path.display())))
    };
    Ok(Prompts { brief: get(BRIEF)?, caption: get(CAPTION)?, edit: get(EDIT)? })
}

/// generation_config.json: the sampling the adapter was trained with
#[derive(Clone, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub stop: Vec<u32>,
}

pub fn read_sampling(path: &Path) -> Result<Sampling> {
    let text = std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    sampling_of(&v).ok_or_else(|| Error(format!("{}: no eos_token_id", path.display())))
}

pub fn sampling_of(v: &serde_json::Value) -> Option<Sampling> {
    let stop: Vec<u32> = match &v["eos_token_id"] {
        serde_json::Value::Array(a) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
        x => x.as_u64().map(|x| vec![x as u32])?,
    };
    // do_sample false: greedy
    let sample = v["do_sample"].as_bool().unwrap_or(true);
    Some(Sampling {
        temperature: if sample { v["temperature"].as_f64().unwrap_or(1.0) as f32 } else { 0.0 },
        top_k: v["top_k"].as_u64().unwrap_or(0) as usize,
        top_p: v["top_p"].as_f64().unwrap_or(1.0) as f32,
        stop,
    })
}

/// One chat turn pair in Qwen3-VL's template (`chat_template.jinja`: a system message, one user message, the assistant's header)
pub fn chat(system: &str, user: &str) -> String {
    format!("<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
}

/// The user turn of the text-to-image calls
pub fn user_turn(aspect: &str, text: &str) -> String {
    format!("Aspect ratio: {aspect}\nPrompt: {text}")
}

/// `W:H` reduced by the gcd (the CLI's aspect_ratio_from_size)
pub fn aspect_of(w: usize, h: usize) -> String {
    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let g = gcd(w, h).max(1);
    format!("{}:{}", w / g, h / g)
}

/// A reply without the ```json fence a model may put around it
pub fn strip_fences(text: &str) -> String {
    let t = text.trim();
    if !t.starts_with("```") {
        return t.to_string();
    }
    let mut lines: Vec<&str> = t.lines().collect();
    if lines.first().is_some_and(|l| l.starts_with("```")) {
        lines.remove(0);
    }
    if lines.last().is_some_and(|l| l.trim() == "```") {
        lines.pop();
    }
    lines.join("\n").trim().to_string()
}

/// The brief of step 1's answer: its `prompt` string
pub fn parse_brief(answer: &str) -> Result<String> {
    let v = parse(&strip_fences(answer)).ok();
    match v.as_ref().and_then(|v| v.get("prompt")) {
        Some(J::Str(s)) if !s.trim().is_empty() => Ok(s.clone()),
        _ => Err(Error(format!("the magic prompt returned no brief: {}", head(answer)))),
    }
}

/// The caption the DiT reads from step 2's answer: no aspect ratio, no bounding boxes, each element's keys in the verifier's order
pub fn parse_caption(answer: &str) -> Result<String> {
    let text = strip_fences(answer);
    let mut v = match parse(&text) {
        Ok(v) if v.is_object() => v,
        _ => return Err(Error(format!("the magic prompt did not return a JSON caption: {}", head(&text)))),
    };
    v.remove("aspect_ratio");
    if let Some(J::Obj(_)) = v.get("compositional_deconstruction") {
        if let Some(J::Arr(els)) = v.get_mut("compositional_deconstruction").and_then(|c| c.get_mut("elements")) {
            for e in els.iter_mut() {
                if let J::Obj(kv) = e {
                    kv.retain(|(k, _)| k != "bbox");
                    let mut ordered: Vec<(String, J)> = Vec::with_capacity(kv.len());
                    for k in ELEMENT_KEYS {
                        if let Some(i) = kv.iter().position(|(a, _)| a == k) {
                            ordered.push(kv.remove(i));
                        }
                    }
                    ordered.append(kv);
                    *kv = ordered;
                }
            }
        }
    }
    Ok(v.dump())
}

fn head(s: &str) -> String {
    s.chars().take(500).collect()
}

/// A caption that came from a rewrite, and the brief it was written from
#[derive(Clone, Debug, PartialEq)]
pub struct Rewrite {
    pub caption: String,
    pub brief: Option<String>,
    /// tokens written, and seconds the calls took (a cached one reports what it cost the first time)
    pub tokens: usize,
    pub seconds: f64,
}

/// The rewrites kept (rule 1: every language model caches prompts - the same prompt at the same aspect with the same seed is
/// answered without the card's adapter being loaded)
#[derive(Default)]
pub struct Cache {
    list: Mutex<Vec<(String, Rewrite)>>,
}

impl Cache {
    pub fn key(prompt: &str, aspect: &str, seed: u64, max_new: usize) -> String {
        format!("{seed}|{aspect}|{max_new}|{prompt}")
    }

    pub fn get(&self, key: &str) -> Option<Rewrite> {
        let mut l = self.list.lock().unwrap();
        let i = l.iter().position(|(k, _)| k == key)?;
        // most recently used last
        let e = l.remove(i);
        let r = e.1.clone();
        l.push(e);
        Some(r)
    }

    pub fn put(&self, key: String, r: Rewrite) {
        let mut l = self.list.lock().unwrap();
        l.retain(|(k, _)| *k != key);
        l.push((key, r));
        if l.len() > KEPT {
            l.remove(0);
        }
    }
}

/// One writing of the magic prompt: `ask(system, user)` gives its answer and the tokens written
pub type Ask<'a> = dyn FnMut(&str, &str) -> Result<(String, usize)> + 'a;

/// The two calls of a text-to-image rewrite through `ask`
pub fn expand_text(ask: &mut Ask, p: &Prompts, prompt: &str, aspect: &str) -> Result<Rewrite> {
    let (a, n1) = ask(&p.brief, &user_turn(aspect, prompt))?;
    let brief = parse_brief(&a)?;
    let (b, n2) = ask(&p.caption, &user_turn(aspect, &brief))?;
    Ok(Rewrite { caption: parse_caption(&b)?, brief: Some(brief), tokens: n1 + n2, seconds: 0.0 })
}

/// A text-to-image rewrite on the text encoder's card: the adapter and the head loaded, the two calls written, both dropped.
/// `each(n)` is told of every 16th token (false stops: a cancel)
#[allow(clippy::too_many_arguments)]
pub fn rewrite(te: &TextEncoder, files: &Files, prompt: &str, aspect: &str, seed: u64, max_new: usize, each: &mut dyn FnMut(usize) -> bool,
               log: &mut dyn FnMut(String)) -> Result<Rewrite> {
    let t0 = std::time::Instant::now();
    let prompts = read_prompts(&files.prompts)?;
    let s = read_sampling(&files.sampling)?;
    let writer = te.writer(&files.adapter_dir, &files.head, log)?;
    let mut cancelled = false;
    let mut ask = |system: &str, user: &str| -> Result<(String, usize)> {
        let ids = te.tokenize(&chat(system, user));
        let o = WriteOptions { max_tokens: max_new, temperature: s.temperature, top_k: s.top_k, top_p: s.top_p, seed, stop: s.stop.clone() };
        let t1 = std::time::Instant::now();
        let mut seen = 0usize;
        let w = te.write(&writer, &ids, &o, &mut |text| {
            // the text grows by a token or so each call: the count of calls stands for the tokens
            seen += 1;
            if seen.is_multiple_of(16) && !each(seen) {
                cancelled = true;
                return false;
            }
            let _ = text;
            true
        })?;
        if cancelled {
            return Err(Error("cancelled".into()));
        }
        if w.finish == Finish::Length && !w.ids.iter().any(|t| s.stop.contains(t)) {
            return Err(Error(format!("the magic prompt hit its {max_new}-token cap: the answer is cut off (NS_IDEO_MAGIC_TOKENS raises it)")));
        }
        log(format!("magic prompt: {} prompt tokens in {:.2} s, {} written in {:.1} s ({:.1} tok/s)", w.prompt_tokens, w.prompt_seconds, w.ids.len(),
                    t1.elapsed().as_secs_f64() - w.prompt_seconds, w.ids.len() as f64 / w.write_seconds.max(1e-9)));
        Ok((w.text, w.ids.len()))
    };
    let mut r = expand_text(&mut ask, &prompts, prompt, aspect)?;
    r.seconds = t0.elapsed().as_secs_f64();
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_template_is_qwen3_vl_s_for_a_system_and_a_user_turn() {
        assert_eq!(chat("S", "U"), "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(user_turn("16:9", "a fox"), "Aspect ratio: 16:9\nPrompt: a fox");
        assert_eq!(aspect_of(1024, 1024), "1:1");
        assert_eq!(aspect_of(1344, 768), "7:4");
    }

    #[test]
    fn fences_are_dropped_and_a_brief_is_its_prompt_string() {
        assert_eq!(strip_fences("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_fences("  {\"a\":1} "), "{\"a\":1}");
        assert_eq!(parse_brief("```json\n{\"aspect_ratio\":\"1:1\",\"prompt\":\"medium: photograph\\nscene: x\"}\n```").unwrap(), "medium: photograph\nscene: x");
        assert!(parse_brief("{\"aspect_ratio\":\"1:1\"}").is_err());
        assert!(parse_brief("{\"prompt\":\"  \"}").is_err());
        assert!(parse_brief("not json").is_err());
    }

    #[test]
    fn a_caption_loses_its_ratio_and_boxes_and_orders_its_element_keys() {
        let a = r##"{"aspect_ratio":"1:1","high_level_description":"A fox.","compositional_deconstruction":{"background":"snow","elements":[{"desc":"a fox","bbox":[1,2,3,4],"type":"obj","extra":1},{"color_palette":["#fff"],"desc":"HI","text":"HI","type":"text"}]}}"##;
        assert_eq!(
            parse_caption(a).unwrap(),
            r##"{"high_level_description":"A fox.","compositional_deconstruction":{"background":"snow","elements":[{"type":"obj","desc":"a fox","extra":1},{"type":"text","text":"HI","desc":"HI","color_palette":["#fff"]}]}}"##
        );
        // a caption that is not an object is refused
        assert!(parse_caption("[1]").is_err() && parse_caption("fox").is_err());
    }

    #[test]
    fn the_sampling_is_the_generation_config_s() {
        let v: serde_json::Value = serde_json::from_str(r#"{"do_sample":true,"eos_token_id":[151645,151643],"temperature":0.7,"top_k":20,"top_p":0.8,"repetition_penalty":1.0}"#).unwrap();
        assert_eq!(sampling_of(&v).unwrap(), Sampling { temperature: 0.7, top_k: 20, top_p: 0.8, stop: vec![151645, 151643] });
        let g: serde_json::Value = serde_json::from_str(r#"{"do_sample":false,"eos_token_id":7}"#).unwrap();
        assert_eq!(sampling_of(&g).unwrap().temperature, 0.0);
    }

    #[test]
    fn a_rewrite_seen_before_is_not_written_again() {
        let c = Cache::default();
        let k = Cache::key("a fox", "1:1", 3, 2048);
        assert!(c.get(&k).is_none());
        let r = Rewrite { caption: "{}".into(), brief: Some("b".into()), tokens: 10, seconds: 1.0 };
        c.put(k.clone(), r.clone());
        assert_eq!(c.get(&k), Some(r));
        // another seed, aspect or prompt is another rewrite
        assert!(c.get(&Cache::key("a fox", "1:1", 4, 2048)).is_none() && c.get(&Cache::key("a fox", "16:9", 3, 2048)).is_none());
        // the oldest goes past KEPT
        for i in 0..KEPT {
            c.put(Cache::key("p", "1:1", i as u64, 1), Rewrite { caption: String::new(), brief: None, tokens: 0, seconds: 0.0 });
        }
        assert!(c.get(&k).is_none());
    }

    #[test]
    fn the_two_calls_feed_the_brief_to_the_second() {
        let p = Prompts { brief: "B".into(), caption: "C".into(), edit: "E".into() };
        let mut seen: Vec<(String, String)> = Vec::new();
        let mut ask = |s: &str, u: &str| -> Result<(String, usize)> {
            seen.push((s.into(), u.into()));
            Ok(if s == "B" { ("{\"aspect_ratio\":\"1:1\",\"prompt\":\"the brief\"}".to_string(), 5) } else { ("{\"aspect_ratio\":\"1:1\",\"high_level_description\":\"d\"}".to_string(), 7) })
        };
        let r = expand_text(&mut ask, &p, "a fox", "1:1").unwrap();
        assert_eq!(r.caption, "{\"high_level_description\":\"d\"}");
        assert_eq!((r.brief.as_deref(), r.tokens), (Some("the brief"), 12));
        assert_eq!(seen[0], ("B".to_string(), "Aspect ratio: 1:1\nPrompt: a fox".to_string()));
        assert_eq!(seen[1], ("C".to_string(), "Aspect ratio: 1:1\nPrompt: the brief".to_string()));
    }
}
