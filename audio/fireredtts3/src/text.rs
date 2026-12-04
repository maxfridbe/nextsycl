//! FireRedTTS3's text front end (fireredtts3/utils/text_normalize.py, core.py `TextFrontendMixin`): cleaning, the language tag,
//! splitting a paragraph into sentences of about 60-80 tokens (each its own generation, joined by a 50 ms cross-fade), and the
//! prompt's text tokens. What it leaves out: the reference's text normalization (wetext for Chinese and English, an LLM for
//! the other languages: "19:30" stays "19:30" here, where the reference says "nineteen thirty") and its fastText language
//! identification (the script of the text decides, as the reference's own fallback does: Han - Chinese, kana - Japanese,
//! else English; a request's `language` overrides it).

/// The language tags the checkpoint knows (`MULTI_LANG_TAGS`, `MULTI_DIALECT_TAGS`), in its order
pub const LANGUAGES: [&str; 24] = [
    "Chinese", "English", "Cantonese", "Japanese", "Korean", "Spanish", "French", "Russian", "Arabic", "Turkish", "Indonesian", "Portuguese", "Italian",
    "Dutch", "Vietnamese", "German", "Ukrainian", "Thai", "Polish", "Romanian", "Greek", "Czech", "Finnish", "Hindi",
];
pub const DIALECTS: [&str; 21] = [
    "ZH_Anhui", "ZH_Fujian", "ZH_Gansu", "ZH_Guizhou", "ZH_Hebei", "ZH_Henan", "ZH_Hubei", "ZH_Hunan", "ZH_Jiangxi", "ZH_Liaoning", "ZH_Minnan", "ZH_Ningxia",
    "ZH_Shaanxi", "ZH_Shandong", "ZH_Shanghai", "ZH_Shanxi", "ZH_Sichuan", "ZH_Tianjin", "ZH_Wenzhou", "ZH_Wu", "ZH_Yunnan",
];

/// The tokens the reference adds to the tokenizer (`load_text_tokenizer`), in its order: each gets the next id after the
/// tokenizer's own 151,669 (the reference adds those the vocabulary lacks, one by one)
pub fn added_tokens() -> Vec<String> {
    let mut v: Vec<String> = ["sosp", "eosp", "empty", "Human", "SpeechLM", "sostm", "eostm", "sot", "eot", "TEXT_ONLY", "AUDIO_ONLY", "ASR", "TTS", "INTERLEAVE",
                              "UNDERSTANDING"].iter().map(|s| format!("<|{s}|>")).collect();
    v.extend((1..=192).map(|i| format!("<|placeholder_{i:03}|>")));
    v.extend(LANGUAGES.iter().chain(DIALECTS.iter()).map(|s| format!("<|{s}|>")));
    v.extend(["edit", "frame_patch", "end_edit"].iter().map(|s| format!("<|{s}|>")));
    v
}

/// A request's language ("English", "en", "zh", "ZH_Sichuan", "auto" ...) as a tag name; None: decide from the text
pub fn language(name: &str) -> Option<String> {
    let n = name.trim();
    if n.is_empty() || n.eq_ignore_ascii_case("auto") {
        return None;
    }
    let low = n.to_ascii_lowercase();
    if let Some(l) = LANGUAGES.iter().chain(DIALECTS.iter()).find(|l| l.to_ascii_lowercase() == low) {
        return Some(l.to_string());
    }
    let code = low.split(['-', '_']).next().unwrap_or("");
    let tag = match code {
        "zh" | "cmn" => "Chinese",
        "en" => "English",
        "yue" => "Cantonese",
        "ja" => "Japanese",
        "ko" => "Korean",
        "es" => "Spanish",
        "fr" => "French",
        "ru" => "Russian",
        "ar" => "Arabic",
        "tr" => "Turkish",
        "id" => "Indonesian",
        "pt" => "Portuguese",
        "it" => "Italian",
        "nl" => "Dutch",
        "vi" => "Vietnamese",
        "de" => "German",
        "uk" => "Ukrainian",
        "th" => "Thai",
        "pl" => "Polish",
        "ro" => "Romanian",
        "el" => "Greek",
        "cs" => "Czech",
        "fi" => "Finnish",
        "hi" => "Hindi",
        _ => return None,
    };
    Some(tag.to_string())
}

fn is_han(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c) || ('\u{3400}'..='\u{4dbf}').contains(&c) || ('\u{f900}'..='\u{faff}').contains(&c)
}

/// The language of a text by its script (the reference's fallback when fastText is absent)
pub fn detect(text: &str) -> &'static str {
    if text.chars().any(|c| ('\u{3040}'..='\u{30ff}').contains(&c) || ('\u{31f0}'..='\u{31ff}').contains(&c)) {
        return "Japanese";
    }
    if text.chars().any(|c| ('\u{ac00}'..='\u{d7af}').contains(&c) || ('\u{1100}'..='\u{11ff}').contains(&c)) {
        return "Korean";
    }
    if text.chars().any(|c| ('\u{0e00}'..='\u{0e7f}').contains(&c)) {
        return "Thai";
    }
    if text.chars().any(|c| ('\u{0900}'..='\u{097f}').contains(&c)) {
        return "Hindi";
    }
    if text.chars().any(|c| ('\u{0600}'..='\u{06ff}').contains(&c)) {
        return "Arabic";
    }
    if text.chars().any(|c| ('\u{0370}'..='\u{03ff}').contains(&c)) {
        return "Greek";
    }
    if text.chars().any(|c| ('\u{0400}'..='\u{04ff}').contains(&c)) {
        return if text.chars().any(|c| matches!(c, 'є' | 'і' | 'ї' | 'ґ' | 'Є' | 'І' | 'Ї' | 'Ґ')) { "Ukrainian" } else { "Russian" };
    }
    if text.chars().any(is_han) {
        return "Chinese";
    }
    "English"
}

fn is_emoji(c: char) -> bool {
    matches!(c as u32, 0x1F300..=0x1FAFF | 0x2600..=0x27BF | 0x1F000..=0x1F2FF | 0xFE0F | 0x200D)
}

/// The first cleaning: zero-width and private-use characters out, odd spaces and line breaks made plain, Markdown marks (links,
/// headings, list bullets, emphasis at a line's start) and emoji removed, white space collapsed
pub fn clean_text(text: &str) -> String {
    let t: String = text.chars().filter(|c| {
        let u = *c as u32;
        !(matches!(u, 0x200b..=0x200c | 0x200e..=0x200f | 0x202a..=0x202e | 0x2060..=0x206f | 0xfeff | 0xfffd) || (0xe000..=0xf8ff).contains(&u)) && !is_emoji(*c)
    }).map(|c| match c {
        '\u{a0}' => ' ',
        '\u{2028}' | '\u{2029}' => '\n',
        c => c,
    }).collect();
    let t = strip_links(&t);
    let lines: Vec<String> = t.lines().map(markdown_line).filter(|l| !l.trim().is_empty()).collect();
    let joined = lines.join("\n");
    joined.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `![alt](url)` removed, `[text](url)` to `text`
fn strip_links(t: &str) -> String {
    let c: Vec<char> = t.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < c.len() {
        let image = c[i] == '!' && c.get(i + 1) == Some(&'[');
        let start = if image { i + 1 } else { i };
        if c[start] == '[' {
            if let Some(close) = c[start..].iter().position(|x| *x == ']').map(|p| start + p) {
                if c.get(close + 1) == Some(&'(') {
                    if let Some(end) = c[close + 2..].iter().position(|x| *x == ')').map(|p| close + 2 + p) {
                        if !image {
                            out.extend(&c[start + 1..close]);
                        }
                        i = end + 1;
                        continue;
                    }
                }
            }
        }
        out.push(c[i]);
        i += 1;
    }
    out
}

fn markdown_line(l: &str) -> String {
    let mut s = l.trim_start();
    let hashes = s.chars().take_while(|c| *c == '#').count();
    if (1..=6).contains(&hashes) {
        s = s[hashes..].trim_start();
    } else if let Some(r) = s.strip_prefix("- ") {
        s = r.trim_start();
    } else if let Some(r) = s.strip_prefix("* ").or_else(|| s.strip_prefix("~ ")) {
        s = r.trim_start();
    }
    for m in ["**", "__", "~~"] {
        if let Some(r) = s.strip_prefix(m) {
            if let Some(e) = r.find(m) {
                return format!("{}{}", &r[..e], &r[e + 2..]);
            }
        }
    }
    s.to_string()
}

/// Spaces between Han characters, and between a Han character and a Latin letter or digit, removed (a normalizer leaves them)
pub fn clean_tn_spaces(text: &str) -> String {
    let c: Vec<char> = text.chars().collect();
    let latin = |x: char| x.is_ascii_alphanumeric();
    let mut out = String::new();
    for (i, ch) in c.iter().enumerate() {
        if ch.is_whitespace() {
            let prev = out.chars().last();
            let next = c[i + 1..].iter().find(|x| !x.is_whitespace()).copied();
            if let (Some(p), Some(n)) = (prev, next) {
                if (is_han(p) && (is_han(n) || latin(n))) || (latin(p) && is_han(n)) {
                    continue;
                }
            }
        }
        out.push(*ch);
    }
    out
}

fn decimal_dot(c: &[char], i: usize) -> bool {
    i > 0 && i + 1 < c.len() && c[i - 1].is_ascii_digit() && c[i + 1].is_ascii_digit()
}

/// A paragraph into sentences at its punctuation (not a dot inside a number), packed so each is at most `max` long once it is
/// over `min`, a short last one joined to the one before (`merge`); `measure` is the length of a sentence (characters for
/// Chinese, tokens otherwise)
pub fn split_paragraph(text: &str, zh: bool, measure: &dyn Fn(&str) -> usize, max: usize, min: usize, merge: usize) -> Vec<String> {
    let pounc: &[char] = if zh { &['。', '？', '！', '；', '、', '.', '?', '!', ';'] } else { &['.', '?', '!', ';'] };
    let c: Vec<char> = text.chars().collect();
    let mut utts: Vec<String> = Vec::new();
    let mut st = 0;
    for (i, ch) in c.iter().enumerate() {
        if i < st || !pounc.contains(ch) || (*ch == '.' && decimal_dot(&c, i)) {
            continue;
        }
        if i > st {
            utts.push(c[st..=i].iter().collect());
        }
        if i + 1 < c.len() && (c[i + 1] == '"' || c[i + 1] == '”') {
            if let Some(last) = utts.last_mut() {
                last.push(c[i + 1]);
            }
            st = i + 2;
        } else {
            st = i + 1;
        }
    }
    if st < c.len() {
        utts.push(c[st..].iter().collect());
    } else if utts.is_empty() {
        utts.push(format!("{text}{}", if zh { "。" } else { "" }));
    }
    let mut fin: Vec<String> = Vec::new();
    let mut cur = String::new();
    for u in utts {
        if measure(&format!("{cur}{u}")) > max && measure(&cur) > min {
            fin.push(std::mem::take(&mut cur));
        }
        cur.push_str(&u);
    }
    if !cur.is_empty() {
        if measure(&cur) < merge && !fin.is_empty() {
            fin.last_mut().expect("one").push_str(&cur);
        } else {
            fin.push(cur);
        }
    }
    fin
}

/// 50 ms linear cross-fade of `b` onto the end of `a` (`fade` samples)
pub fn cross_fade(a: &mut Vec<f32>, b: &[f32], fade: usize) {
    let f = fade.min(a.len()).min(b.len());
    if f == 0 {
        a.extend_from_slice(b);
        return;
    }
    let at = a.len() - f;
    for i in 0..f {
        let r = if f > 1 { i as f32 / (f - 1) as f32 } else { 1.0 };
        a[at + i] = a[at + i] * (1.0 - r) + b[i] * r;
    }
    a.extend_from_slice(&b[f..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn added_tokens_are_the_references_list() {
        let t = added_tokens();
        assert_eq!(t.len(), 15 + 192 + 24 + 21 + 3);
        assert_eq!(t[7], "<|sot|>");
        assert_eq!(t[8], "<|eot|>");
        assert_eq!(t[15 + 192], "<|Chinese|>");
        assert_eq!(t[15 + 192 + 1], "<|English|>");
        // sot is 151,669 + 7, as the reference's tokenizer numbers it
        assert_eq!(151_669 + 7, 151_676);
    }

    #[test]
    fn languages_by_name_and_code() {
        assert_eq!(language("en").as_deref(), Some("English"));
        assert_eq!(language("English").as_deref(), Some("English"));
        assert_eq!(language("zh-CN").as_deref(), Some("Chinese"));
        assert_eq!(language("zh_sichuan").as_deref(), Some("ZH_Sichuan"));
        assert_eq!(language("auto"), None);
        assert_eq!(language("klingon"), None);
    }

    #[test]
    fn the_script_picks_the_language() {
        assert_eq!(detect("今天天气很好"), "Chinese");
        assert_eq!(detect("こんにちは"), "Japanese");
        assert_eq!(detect("Hello there"), "English");
        assert_eq!(detect("Привет, мир"), "Russian");
        assert_eq!(detect("Привіт, світе"), "Ukrainian");
    }

    #[test]
    fn cleaning() {
        assert_eq!(clean_text("  Hello \u{200b}world \u{1F600}\n\n# Title\n- an item "), "Hello world Title an item");
        assert_eq!(clean_text("see [the docs](http://x.y) and ![pic](a.png) now"), "see the docs and now");
        assert_eq!(clean_tn_spaces("今天 天气 很好 AI 助手"), "今天天气很好AI助手");
        assert_eq!(clean_tn_spaces("hello  world"), "hello  world");
    }

    #[test]
    fn sentences_split_and_merge() {
        let len = |s: &str| s.chars().count();
        let s = split_paragraph("One. Two. Three. Four.", false, &len, 12, 6, 3);
        assert_eq!(s.concat(), "One. Two. Three. Four.");
        assert!(s.len() >= 2, "{s:?}");
        // a dot inside a number is not an end
        let d = split_paragraph("It cost 1.25 euros", false, &len, 80, 60, 20);
        assert_eq!(d, vec!["It cost 1.25 euros"]);
        // one sentence
        assert_eq!(split_paragraph("你好吗", true, &len, 80, 60, 20), vec!["你好吗"]);
    }

    #[test]
    fn a_cross_fade_blends_the_overlap() {
        let mut a = vec![1.0f32; 10];
        cross_fade(&mut a, &[0.0; 10], 4);
        assert_eq!(a.len(), 16);
        assert_eq!(a[5], 1.0);
        assert_eq!(a[6], 1.0);
        assert!((a[7] - 2.0 / 3.0).abs() < 1e-6 && (a[8] - 1.0 / 3.0).abs() < 1e-6 && a[9] == 0.0);
    }
}
