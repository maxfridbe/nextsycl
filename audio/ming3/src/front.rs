//! The text side of Ming-3.0-tts (ming's frontend/, tts_tasks.py, prompt_contract.py), as the reference runs it with no text
//! normalizer: markup cleaned, the text finished with a full stop, cut at punctuation into fragments of about 24 words or
//! characters, each fragment's token rows laid out as the checkpoint was trained (system / user turn, the speaker rows, the
//! recording's transcript, the text, the assistant turn, the caption, `<audio>`, one `<audioPatch>` a latent of the
//! recording).
//!
//! The reference's optional normalizer (WeTextProcessing's FSTs: numbers, dates, units spelled out) is not ported: text
//! reaches the model as written, which is the reference's own `--no_text_normalization` path.

use std::collections::HashMap;

use fancy_regex::Regex;
use nextsycl_audio::{Error, Result};
use nextsycl_tok::Tokenizer;
use unicode_normalization::UnicodeNormalization;

pub const DEFAULT_PROMPT: &str = "Please generate speech based on the following description.\n";
const SYSTEM: &str = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
const USER: &str = "<|im_start|>user\n";
const USER_END: &str = "<|im_end|>\n";
const ASSISTANT: &str = "<|im_start|>assistant\n";
const SPEAKER_START: &str = "<|vision_start|>";
const SPEAKER_PAD: &str = "<|vision_pad|>";
const SPEAKER_END: &str = "<|vision_end|>\n";
const INSTRUCTION_EOS: &str = "<|im_end|>";
const TEXT_PREFIX: &str = " Text input:\n";
pub const AUDIO_START: &str = "<audio>";
pub const AUDIO_PATCH: &str = "<audioPatch>";
const BGM_MARKERS: [&str; 5] = ["Genre: ", "Mood: ", "Instrument: ", "Theme: ", "Duration: "];

/// The inline tags the model reads (literal model input)
pub const TAGS: [&str; 14] = [
    "[Breathing]", "[Cough]", "[Sigh]", "[Laughter]", "[Surprise-ah]", "[Surprise-oh]", "[Dissatisfaction-hnn]", "[Uhm]", "[Confirmation-en]",
    "[Question-ei]", "[Question-ah]", "[Question-en]", "[Question-oh]", "[Question-huh]",
];

/// The token ids the checkpoint was trained with (a name alone does not pin an embedding row)
pub const TOKEN_IDS: [(&str, u32); 8] = [
    ("<|endoftext|>", 151643), ("<|im_start|>", 151644), ("<|im_end|>", 151645), ("<|vision_start|>", 151652), ("<|vision_end|>", 151653),
    ("<|vision_pad|>", 151654), ("<audioPatch>", 151705), ("<audio>", 151706),
];

fn rx(p: &str) -> Regex {
    Regex::new(p).expect("a fixed pattern")
}

/// The user-side prompt, with the target language's line when one is named (zh en ja ko de fr es, or a name)
pub fn tts_prompt(language: Option<&str>) -> String {
    let Some(l) = language.map(str::trim).filter(|l| !l.is_empty()) else { return DEFAULT_PROMPT.to_string() };
    let name = match l.to_lowercase().as_str() {
        "zh" | "zh-cn" | "chinese" | "yue" | "zh-yue" | "cantonese" => "Chinese",
        "en" | "english" => "English",
        "ja" | "japanese" => "Japanese",
        "ko" | "korean" => "Korean",
        "de" | "german" => "German",
        "fr" | "french" => "French",
        "es" | "spanish" => "Spanish",
        _ => l,
    };
    format!("{DEFAULT_PROMPT}Target language: {name}.\n")
}

/// Whether the text bypasses the Chinese / English normalizer and the full stop (any other target language)
pub fn preserve_text(language: Option<&str>) -> bool {
    match language.map(str::trim).filter(|l| !l.is_empty()) {
        None => false,
        Some(l) => !matches!(l.to_lowercase().replace('_', "-").as_str(), "zh" | "zh-cn" | "chinese" | "en" | "english"),
    }
}

/// The controls of a structured caption (BASIC, EMOTION, DIALECT, VOICE_DESIGN, IP)
#[derive(Clone, Debug, Default)]
pub struct Controls {
    pub dialect: Option<String>,
    pub style: Option<String>,
    pub speed: Option<String>,
    pub pitch: Option<String>,
    pub volume: Option<String>,
    pub emotion: Option<String>,
    pub ip: Option<String>,
}

impl Controls {
    pub fn is_empty(&self) -> bool {
        [&self.dialect, &self.style, &self.speed, &self.pitch, &self.volume, &self.emotion, &self.ip].iter().all(|v| v.is_none())
    }
}

fn json_str(v: &Option<String>) -> String {
    match v {
        Some(s) => serde_json::to_string(s).expect("a string"),
        None => "null".to_string(),
    }
}

/// The assistant-side caption (tts_tasks.build_structured_instruction): the model's SFT key order, `json.dumps` spacing,
/// non-ASCII kept; `zh` the Chinese field names (every task but DIALECT), else the English ones
pub fn structured_instruction(c: &Controls, zh: bool) -> String {
    let (f, ip_key) = if zh { (["序号", "说话人", "方言", "风格", "语速", "基频", "音量", "情感"], "IP") } else { (["id", "speaker", "dialect", "style", "speed", "pitch", "volume", "emotion"], "ip") };
    format!(
        "{{\"audio_sequence\": [{{\"{}\": 1, \"{}\": \"speaker_1\", \"{}\": {}, \"{}\": {}, \"{}\": {}, \"{}\": {}, \"{}\": {}, \"{}\": {}, \"BGM\": {{\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}}, \"{ip_key}\": {}}}]}}",
        f[0], f[1], f[2], json_str(&c.dialect), f[3], json_str(&c.style), f[4], json_str(&c.speed), f[5], json_str(&c.pitch), f[6], json_str(&c.volume), f[7],
        json_str(&c.emotion), json_str(&c.ip)
    )
}

// ---- the text

const ASCII_PUNCT: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";
const PY_SPACE: &str = " \t\n\r\x0b\x0c";

fn has_valid_content(t: &str) -> bool {
    t.chars().any(|c| !ASCII_PUNCT.contains(c) && !PY_SPACE.contains(c))
}

/// Python's `str.isalnum` for the characters that matter here
fn alnum(c: char) -> bool {
    c.is_alphanumeric()
}

/// Markdown wrappers removed, their contents kept (frontend/toolkit.py preprosess_text)
pub fn preprocess_text(text: &str) -> String {
    let mut t = rx(r"(?s)```[^\n`]*\n(.*?)```").replace_all(text, "$1").into_owned();
    t = rx(r"(?s)``(.+?)``").replace_all(&t, "$1").into_owned();
    t = rx(r"`(.+?)`").replace_all(&t, "$1").into_owned();
    t = t.replace('`', "");
    // links: [text](url) with balanced parentheses become their text; a tag followed by a phrase in parentheses is not one
    let link = rx(r"!?\[([^\]\n]*)\]\(");
    let chars: Vec<char> = t.chars().collect();
    let byte_at: Vec<usize> = t.char_indices().map(|(b, _)| b).chain(std::iter::once(t.len())).collect();
    let mut out = String::new();
    let mut offset = 0usize;
    let mut pos = 0usize;
    while let Ok(Some(c)) = link.captures_from_pos(&t, pos) {
        let m = c.get(0).expect("the match");
        if m.start() < byte_at[offset] {
            pos = m.start() + 1;
            continue;
        }
        let mut depth = 1i32;
        let mut end = byte_at.partition_point(|b| *b < m.end());
        while end < chars.len() && depth > 0 && chars[end] != '\n' {
            if chars[end] == '\\' {
                end += 2;
                continue;
            }
            depth += (chars[end] == '(') as i32 - (chars[end] == ')') as i32;
            end += 1;
        }
        if depth > 0 {
            pos = m.start() + 1;
            continue;
        }
        let end = end.min(chars.len());
        out.push_str(&t[byte_at[offset]..m.start()]);
        let inner = c.get(1).map_or("", |g| g.as_str());
        if TAGS.contains(&format!("[{inner}]").as_str()) {
            out.push_str(&t[m.start()..byte_at[end]]);
        } else {
            out.push_str(inner);
        }
        offset = end;
        pos = byte_at[end];
        if pos > t.len() {
            break;
        }
    }
    out.push_str(&t[byte_at[offset.min(chars.len())]..]);
    let t = rx(r"(?m)^\s{0,3}#{1,6}[ \t]+").replace_all(&out, "").into_owned();
    rx(r"(?s)\*\*(.+?)\*\*").replace_all(&t, "$1").into_owned().trim().to_string()
}

/// A full stop when the text ends without punctuation (a Chinese one after a Chinese character); a weak mark at the end
/// becomes the stop (frontend/toolkit.py add_period)
pub fn add_period(text: &str) -> String {
    let s = text.trim_end();
    let Some(last) = s.chars().last() else { return ".".to_string() };
    let chinese = |c: char| ('\u{4e00}'..='\u{9fff}').contains(&c);
    if "，,、;；".contains(last) {
        let has = s.chars().any(chinese);
        let mut t: String = s.chars().take(s.chars().count() - 1).collect();
        t.push(if has { '。' } else { '.' });
        return t;
    }
    if !alnum(last) {
        return s.to_string();
    }
    let is_chinese = chinese(last) || ('\u{3400}'..='\u{4dbf}').contains(&last);
    format!("{s}{}", if is_chinese { '。' } else { '.' })
}

fn printable(c: char) -> bool {
    !(c.is_control() || matches!(c, '\u{ad}' | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}' | '\u{e000}'..='\u{f8ff}'))
}

/// Controls and runs of whitespace cleaned, names and punctuation kept (toolkit.py normalize_text_kit)
pub fn normalize_text_kit(text: &str) -> String {
    let nfc: String = text.nfc().collect();
    let kept: String = nfc.chars().filter(|c| printable(*c) || c.is_whitespace() || *c == '\u{200c}' || *c == '\u{200d}').map(|c| if c.is_whitespace() { ' ' } else { c }).collect();
    rx(r"\s+").replace_all(&kept, " ").trim().to_string()
}

/// One for a Chinese character, a kana, a Hangul syllable or a Latin word (don't, mañana: one)
pub fn semantic_length(text: &str) -> usize {
    let t: String = text.nfc().collect();
    let cjk = t.chars().filter(|c| matches!(*c, '\u{4e00}'..='\u{9fff}' | '\u{3041}'..='\u{3096}' | '\u{309d}'..='\u{309f}' | '\u{30a1}'..='\u{30fa}' | '\u{30fc}'..='\u{30ff}' | '\u{ac00}'..='\u{d7a3}')).count();
    let l = r"A-Za-zÀ-ÖØ-öø-ɏḀ-ỿ";
    let words = rx(&format!(r"[{l}]+(?:['’][{l}]+)*")).find_iter(&t).filter(|m| m.is_ok()).count();
    cjk + words
}

fn append_fragment(fragments: &mut Vec<String>, new: &str, max: usize, min_tail: usize) {
    let new = new.trim_start_matches(|c: char| "，,:;".contains(c) || PY_SPACE.contains(c));
    if !has_valid_content(new) {
        return;
    }
    let Some(last) = fragments.last() else {
        fragments.push(new.to_string());
        return;
    };
    let (ll, nl) = (semantic_length(last), semantic_length(new));
    if ll + nl <= max {
        if (last.ends_with('。') || last.ends_with('！') || last.ends_with('？')) && nl < min_tail {
            fragments.push(new.to_string());
        } else {
            let sep = if !last.ends_with(' ') && new.chars().next().is_some_and(|c| c.is_ascii_alphanumeric()) { " " } else { "" };
            let n = fragments.len();
            fragments[n - 1].push_str(sep);
            fragments[n - 1].push_str(new);
        }
    } else {
        fragments.push(new.to_string());
    }
}

/// A long fragment cut along punctuation; a clause without any stays whole
fn split_long(fragment: &str, max: usize) -> Vec<String> {
    if semantic_length(fragment) <= max {
        return vec![fragment.to_string()];
    }
    let sep = rx(r"[，、；。！？,;.!?]|\s+[-•·]");
    let mut merged: Vec<String> = Vec::new();
    let mut at = 0;
    let push = |s: &str, is_sep: bool, merged: &mut Vec<String>| {
        if s.is_empty() {
            return;
        }
        if is_sep && !merged.is_empty() {
            merged.last_mut().expect("one").push_str(s);
        } else {
            merged.push(s.to_string());
        }
    };
    for m in sep.find_iter(fragment).flatten() {
        push(&fragment[at..m.start()], false, &mut merged);
        push(m.as_str(), true, &mut merged);
        at = m.end();
    }
    push(&fragment[at..], false, &mut merged);
    let mut out = Vec::new();
    let mut cur = String::new();
    for clause in merged {
        let cl = semantic_length(&clause);
        if cl > max {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(clause);
            continue;
        }
        if semantic_length(&cur) + cl <= max {
            cur.push_str(&clause);
        } else {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            cur = clause;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The text in fragments of about `max` semantic units, cut at sentence ends, then clause marks (text_segment_cut.py)
pub fn cut_text(text: &str, max: usize, min_tail: usize) -> Vec<String> {
    if !has_valid_content(text) {
        return Vec::new();
    }
    // punctuation inside a link, an address, a number or an abbreviation is shielded (a private-use character each)
    let punct = ".,;!?，。！？";
    let mut free = ('\u{e000}'..'\u{f900}').filter(|c| !text.contains(*c));
    let shields: HashMap<char, char> = punct.chars().map(|p| (p, free.next().unwrap_or(p))).collect();
    let restore: HashMap<char, char> = shields.iter().map(|(k, v)| (*v, *k)).collect();
    let structures = rx(r"(?i:https?://|www\.)[^\s，。！？]+|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|\d+(?:[.,]\d+)+|(?:[A-Za-z]\.){2,}|(?i:(?<![A-Za-z])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc)\.)");
    let mut processed = String::new();
    let mut at = 0;
    for m in structures.find_iter(text).flatten() {
        processed.push_str(&text[at..m.start()]);
        let mut token = m.as_str();
        let mut tail = String::new();
        let low = token.to_lowercase();
        if low.starts_with("http://") || low.starts_with("https://") || low.starts_with("www.") {
            while let Some(c) = token.chars().last().filter(|c| ".,;!?".contains(*c)) {
                tail.insert(0, c);
                token = &token[..token.len() - c.len_utf8()];
            }
        }
        processed.extend(token.chars().map(|c| shields.get(&c).copied().unwrap_or(c)));
        processed.push_str(&tail);
        at = m.end();
    }
    processed.push_str(&text[at..]);
    if semantic_length(&processed) <= max {
        return vec![text.to_string()];
    }
    // sentences
    let mut sentences: Vec<String> = Vec::new();
    let mut cur = String::new();
    for c in processed.chars() {
        cur.push(c);
        if "。！？.!?".contains(c) {
            let s = cur.trim().to_string();
            if !s.is_empty() {
                sentences.push(s);
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        sentences.push(cur.trim().to_string());
    }
    let mut result: Vec<String> = Vec::new();
    for sentence in &sentences {
        let mut clauses: Vec<String> = Vec::new();
        let mut cur = String::new();
        let close = |cur: &mut String, clauses: &mut Vec<String>| {
            let clause = cur.trim().to_string();
            if !clause.is_empty() {
                if has_valid_content(&clause) {
                    clauses.push(clause);
                } else if let Some(l) = clauses.last_mut() {
                    l.push_str(&clause);
                }
            }
            cur.clear();
        };
        for c in sentence.chars() {
            cur.push(c);
            if "，,;；".contains(c) {
                close(&mut cur, &mut clauses);
            }
        }
        if !cur.is_empty() {
            close(&mut cur, &mut clauses);
        }
        let mut i = 0;
        while i < clauses.len() {
            let clause = clauses[i].clone();
            let cl = semantic_length(&clause);
            if cl < min_tail && i + 1 < clauses.len() {
                let combined = format!("{clause}{}", clauses[i + 1]);
                if semantic_length(&combined) <= max {
                    append_fragment(&mut result, &combined, max, min_tail);
                    i += 2;
                    continue;
                }
            }
            if cl > max {
                for f in split_long(&clause, max) {
                    append_fragment(&mut result, &f, max, min_tail);
                }
            } else {
                append_fragment(&mut result, &clause, max, min_tail);
            }
            i += 1;
        }
    }
    result.into_iter().map(|f| f.chars().map(|c| restore.get(&c).copied().unwrap_or(c)).collect()).collect()
}

/// The text cleaned, finished and cut into the fragments each made on its own (text_processing.prepare_text + split_text)
pub fn fragments(text: &str, language: Option<&str>, dialect: bool, max: usize) -> Result<Vec<String>> {
    let mut t = preprocess_text(text).trim().to_string();
    if !(preserve_text(language) || dialect) {
        t = add_period(&t);
    }
    let f: Vec<String> = cut_text(&t, max, 5).into_iter().filter(|f| !f.trim().is_empty()).collect();
    if f.is_empty() || !f.iter().any(|p| p.chars().any(alnum)) {
        return Err(Error(format!("the text has nothing to say: {text:?}")));
    }
    Ok(f)
}

// ---- the rows

/// A fragment's token rows and where the features go
pub struct Layout {
    pub ids: Vec<u32>,
    /// the rows of the speaker embeddings (one per speaker)
    pub speakers: Vec<usize>,
    /// the first row of the recording's latents (None: no acoustic prompt)
    pub latent: Option<usize>,
}

/// The sequence the checkpoint learned (prompt_contract.build_input_ids), each piece encoded on its own
pub fn layout(tok: &Tokenizer, prompt: &str, text: &str, speakers: usize, instruction: Option<&str>, prompt_text: Option<&str>, latent_steps: usize) -> Result<Layout> {
    let enc = |s: &str| tok.encode(s);
    let id = |s: &str| tok.id(s).ok_or_else(|| Error(format!("the tokenizer has no {s}")));
    let mut speaker_block = Vec::new();
    for i in 0..speakers {
        speaker_block.extend(enc(&format!("  speaker_{}:", i + 1)));
        speaker_block.extend(enc(SPEAKER_START));
        speaker_block.extend(enc(SPEAKER_PAD));
        speaker_block.extend(enc(SPEAKER_END));
    }
    let instruction_block: Vec<u32> = match instruction {
        Some(i) => enc(i).into_iter().chain(enc(INSTRUCTION_EOS)).collect(),
        None => Vec::new(),
    };
    let (mut prompt_text_block, mut latent_block) = (Vec::new(), Vec::new());
    if latent_steps > 0 {
        if let Some(pt) = prompt_text {
            prompt_text_block = enc(pt);
            latent_block = enc(AUDIO_PATCH).repeat(latent_steps);
        }
    }
    let text_prefix = if BGM_MARKERS.iter().all(|m| text.contains(m)) { Vec::new() } else { enc(TEXT_PREFIX) };
    let mut ids: Vec<u32> = [enc(SYSTEM), enc(USER), enc(prompt), speaker_block, text_prefix, prompt_text_block, enc(text), enc(USER_END), enc(ASSISTANT), instruction_block, enc(AUDIO_START)].concat();
    let (start, pad) = (id(SPEAKER_START)?, id(SPEAKER_PAD)?);
    let positions: Vec<usize> = ids.iter().enumerate().filter(|(_, t)| **t == start).map(|(i, _)| i + 1).collect();
    if positions.len() != speakers || positions.iter().any(|p| ids.get(*p) != Some(&pad)) {
        return Err(Error(format!("expected {speakers} speaker slots, found {}", positions.len())));
    }
    let latent = (!latent_block.is_empty()).then_some(ids.len());
    ids.extend(latent_block);
    Ok(Layout { ids, speakers: positions, latent })
}

/// The tokenizer must give the trained ids (an embedding row each) and keep the markers whole
pub fn check_tokenizer(tok: &Tokenizer) -> Result<()> {
    for (name, want) in TOKEN_IDS {
        if tok.id(name) != Some(want) {
            return Err(Error(format!("the tokenizer's {name} is {:?}, the checkpoint was trained with {want}", tok.id(name))));
        }
        if tok.encode(name) != [want] {
            return Err(Error(format!("the tokenizer splits {name}")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_name_the_language() {
        assert_eq!(tts_prompt(None), DEFAULT_PROMPT);
        assert_eq!(tts_prompt(Some(" ")), DEFAULT_PROMPT);
        assert_eq!(tts_prompt(Some("ja")), format!("{DEFAULT_PROMPT}Target language: Japanese.\n"));
        assert_eq!(tts_prompt(Some("Cantonese")), format!("{DEFAULT_PROMPT}Target language: Chinese.\n"));
        assert!(preserve_text(Some("de")) && !preserve_text(Some("en")) && !preserve_text(None));
    }

    #[test]
    fn captions_keep_the_trained_key_order() {
        let c = Controls { style: Some("沉稳的男声".into()), ..Default::default() };
        assert_eq!(
            structured_instruction(&c, true),
            "{\"audio_sequence\": [{\"序号\": 1, \"说话人\": \"speaker_1\", \"方言\": null, \"风格\": \"沉稳的男声\", \"语速\": null, \"基频\": null, \"音量\": null, \"情感\": null, \"BGM\": {\"Genre\": null, \"Mood\": null, \"Instrument\": null, \"Theme\": null, \"ENV\": null, \"SNR\": null}, \"IP\": null}]}"
        );
        let d = Controls { dialect: Some("cantonese".into()), ..Default::default() };
        assert!(structured_instruction(&d, false).starts_with("{\"audio_sequence\": [{\"id\": 1, \"speaker\": \"speaker_1\", \"dialect\": \"cantonese\", \"style\": null"));
    }

    #[test]
    fn full_stops() {
        assert_eq!(add_period("Hello"), "Hello.");
        assert_eq!(add_period("你好"), "你好。");
        assert_eq!(add_period("Hello, "), "Hello.");
        assert_eq!(add_period("你好，"), "你好。");
        assert_eq!(add_period("Done!"), "Done!");
        assert_eq!(add_period("   "), ".");
    }

    #[test]
    fn markup_is_cleaned() {
        assert_eq!(preprocess_text("## Title\nSome **bold** and `code` and [a link](http://x.y/z_(1)) here"), "Title\nSome bold and code and a link here");
        assert_eq!(preprocess_text("[Laughter](ha) fine"), "[Laughter](ha) fine");
    }

    #[test]
    fn semantic_lengths() {
        assert_eq!(semantic_length("Hello, world."), 2);
        assert_eq!(semantic_length("don't stop"), 2);
        assert_eq!(semantic_length("雨后的山谷很安静。"), 8);
        assert_eq!(semantic_length("今日は天気がいいですね。"), 11);
    }

    #[test]
    fn short_text_is_one_fragment_and_long_text_is_cut_at_clauses() {
        assert_eq!(cut_text("Hello there.", 24, 5), vec!["Hello there."]);
        let long = "The garden will remain open until sunset, provided the weather stays clear, and the gate by the old mill will be locked at nine. Visitors may walk the lower path.";
        let f = cut_text(long, 24, 5);
        assert!(f.len() >= 2, "{f:?}");
        assert!(f.iter().all(|x| semantic_length(x) <= 24 || !x.contains(',')), "{f:?}");
        assert_eq!(f.join(" ").replace(' ', ""), long.replace(' ', ""));
    }

    #[test]
    fn decimals_and_addresses_are_not_cut() {
        let t = "Pi is 3.14159 and the page is www.example.com/a.b today. Then the second sentence follows here with more words to make it longer than the limit.";
        let f = cut_text(t, 10, 5);
        assert!(f[0].contains("3.14159"), "{f:?}");
        assert!(f.iter().any(|x| x.contains("www.example.com/a.b")), "{f:?}");
    }

    #[test]
    fn nothing_to_say_is_an_error() {
        assert!(fragments("...", None, false, 24).is_err());
        assert_eq!(fragments("Hello", None, false, 24).unwrap(), vec!["Hello."]);
        assert_eq!(fragments("Bonjour", Some("fr"), false, 24).unwrap(), vec!["Bonjour"]);
    }
}
