//! Libra's text front end (libra_tts/frontend.py): what the model reads for each language.
//!
//! - **English**: names, brands and loanwords from the model's lexicon (frontend/en_lexicon.tsv) and abbreviations
//!   said letter by letter (frontend/en_acronyms.txt) become /IPA/ hints the model was trained to read ("Porsche" ->
//!   /pˈɔɹʃə/, "NIH" -> /ˌɛnˌaɪˈeɪtʃ/).
//! - **Chinese**: rare multi-character tokens (frontend/zh_rare_tokens.json) are read character by character.
//! - **Japanese**: as written (the reference turns kanji into kana with OpenJTalk, a C++ library this program does
//!   not bring; the reference without it reads as written too).
//! - Long text is cut at sentence ends into utterances of at most 20 s of speech; with no language given each
//!   sentence is read in the language of its script (`language_runs`; Latin script is English).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use fancy_regex::Regex;
use nextsycl_audio::{Error, Result};
use unicode_normalization::UnicodeNormalization;

/// An utterance's longest speech (MAX_SECONDS)
pub const MAX_SECONDS: f32 = 20.0;

fn re(p: &str) -> Regex {
    Regex::new(p).expect("a fixed pattern")
}

fn arpa_ipa(base: &str) -> &'static str {
    match base {
        "AA" => "ɑ", "AE" => "æ", "AH" => "ʌ", "AO" => "ɔ", "AW" => "aʊ", "AY" => "aɪ", "EH" => "ɛ", "ER" => "ɜɹ", "EY" => "eɪ",
        "IH" => "ɪ", "IY" => "i", "OW" => "oʊ", "OY" => "ɔɪ", "UH" => "ʊ", "UW" => "u",
        "B" => "b", "CH" => "tʃ", "D" => "d", "DH" => "ð", "F" => "f", "G" => "g", "HH" => "h", "JH" => "dʒ", "K" => "k", "L" => "l",
        "M" => "m", "N" => "n", "NG" => "ŋ", "P" => "p", "R" => "ɹ", "S" => "s", "SH" => "ʃ", "T" => "t", "TH" => "θ", "V" => "v",
        "W" => "w", "Y" => "j", "Z" => "z", "ZH" => "ʒ",
        _ => "",
    }
}

const VOWELS: [&str; 15] = ["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"];

fn letter_arpa(c: char) -> &'static str {
    match c {
        'A' => "EY", 'B' => "B IY", 'C' => "S IY", 'D' => "D IY", 'E' => "IY", 'F' => "EH F", 'G' => "JH IY", 'H' => "EY CH", 'I' => "AY",
        'J' => "JH EY", 'K' => "K EY", 'L' => "EH L", 'M' => "EH M", 'N' => "EH N", 'O' => "OW", 'P' => "P IY", 'Q' => "K Y UW", 'R' => "AA R",
        'S' => "EH S", 'T' => "T IY", 'U' => "Y UW", 'V' => "V IY", 'W' => "D AH B AH L Y UW", 'X' => "EH K S", 'Y' => "W AY", 'Z' => "Z IY",
        _ => "",
    }
}

/// ARPAbet -> the hint's IPA: one symbol a phone, the stress mark right before the stressed vowel
pub fn arpa_to_ipa(pron: &str) -> String {
    let mut out = String::new();
    for ph in pron.split_whitespace() {
        let base = ph.trim_end_matches(['0', '1', '2']);
        let st = &ph[base.len()..];
        out.push_str(match st {
            "1" => "ˈ",
            "2" => "ˌ",
            _ => "",
        });
        out.push_str(match (st, base) {
            ("0", "AH") => "ə",
            ("0", "ER") => "əɹ",
            _ => arpa_ipa(base),
        });
    }
    out
}

/// The ARPAbet of an abbreviation said letter by letter (the last letter stressed); a plural / possessive s ends in Z
pub fn spell_arpa(letters: &str, suffix: &str) -> String {
    let n = letters.chars().count();
    let mut out: Vec<String> = Vec::new();
    for (i, c) in letters.chars().enumerate() {
        let ph: Vec<&str> = letter_arpa(c).split_whitespace().collect();
        let v = ph.iter().position(|x| VOWELS.contains(x)).unwrap_or(0);
        for (j, x) in ph.iter().enumerate() {
            if VOWELS.contains(x) {
                out.push(format!("{x}{}", if i == n - 1 && j == v { "1" } else if j == v { "2" } else { "0" }));
            } else {
                out.push(x.to_string());
            }
        }
    }
    if !suffix.is_empty() {
        out.push("Z".into());
    }
    out.join(" ")
}

/// A word with its case and accents folded (NFKD, ASCII only, lower case)
pub fn fold(w: &str) -> String {
    w.replace('’', "'").nfkd().filter(char::is_ascii).collect::<String>().to_lowercase()
}

/// The text between inline tags (<laugh>, <short pause> ...) through `f`; the tags as written
fn outside_tags(text: &str, tag: &Regex, f: &dyn Fn(&str) -> String) -> String {
    let mut out = String::new();
    let mut p = 0;
    for m in tag.find_iter(text).flatten() {
        out.push_str(&f(&text[p..m.start()]));
        out.push_str(m.as_str());
        p = m.end();
    }
    out.push_str(&f(&text[p..]));
    out
}

/// The English lexicon: whole-word matches, the longest entry first; case and accents folded unless an entry is
/// marked `exact`; abbreviations from the list hinted letter by letter where written in capitals in mixed-case text
pub struct Lexicon {
    /// abbreviation -> one hint for the whole (joined) instead of one a letter
    acronyms: BTreeMap<String, bool>,
    /// words (folded, or "\u{0}exact" first) -> pronunciations (ARPAbet), a word each
    entries: BTreeMap<Vec<String>, Vec<Vec<String>>>,
    longest: usize,
    word: Regex,
    gap: Regex,
    acronym: Regex,
    libra: Regex,
    tts: Regex,
    possessive: Regex,
}

const EXACT: &str = "\u{0}exact";

impl Lexicon {
    pub fn parse(lexicon: &str, acronyms: &str) -> Lexicon {
        let word = re(r"[^\W\d_]+(?:['’][^\W\d_]+)*");
        let mut acr = BTreeMap::new();
        for line in acronyms.lines() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let mut it = line.split_whitespace();
            if let Some(name) = it.next() {
                let form: Vec<&str> = it.collect();
                acr.insert(name.to_string(), form == ["joined"]);
            }
        }
        let mut entries = BTreeMap::new();
        for line in lexicon.lines() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 3 {
                continue;
            }
            let words: Vec<String> = word.find_iter(f[0]).flatten().map(|m| m.as_str().to_string()).collect();
            let key = if f[2] == "exact" { std::iter::once(EXACT.to_string()).chain(words).collect() } else { words.iter().map(|w| fold(w)).collect() };
            entries.insert(key, f[1].split('|').map(|p| p.split_whitespace().map(str::to_string).collect()).collect());
        }
        // (as the reference counts it: an exact entry's marker too)
        let longest = entries.keys().map(Vec::len).max().unwrap_or(1);
        Lexicon {
            acronyms: acr,
            entries,
            longest,
            word,
            gap: re(r"^[ \-‐]$"),
            acronym: re(r"^([A-Z]{2,6})((?:['’]?s)?)$"),
            libra: re(r"(?i)\blibra(\s+)tts\b"),
            tts: re(r"(?i)\btts\b"),
            possessive: re(r"['’]s$"),
        }
    }

    pub fn load(lexicon: &Path, acronyms: &Path) -> Result<Lexicon> {
        let r = |p: &Path| std::fs::read_to_string(p).map_err(|e| Error(format!("{}: {e}", p.display())));
        Ok(Lexicon::parse(&r(lexicon)?, &r(acronyms)?))
    }

    fn spelled(&self, word: &str, text: &str) -> Option<Vec<String>> {
        let c = self.acronym.captures(word).ok().flatten()?;
        let name = c.get(1)?.as_str();
        let suffix = c.get(2).map_or("", |m| m.as_str());
        let joined = *self.acronyms.get(name)?;
        let letters: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
        if !letters.is_empty() && letters.iter().filter(|c| c.is_uppercase()).count() as f64 / letters.len() as f64 > 0.5 {
            // a heading or shouting: as written
            return None;
        }
        if joined {
            return Some(vec![arpa_to_ipa(&spell_arpa(name, suffix))]);
        }
        let n = name.chars().count();
        Some(name.chars().enumerate().map(|(i, c)| arpa_to_ipa(&spell_arpa(&c.to_string(), if i == n - 1 { suffix } else { "" }))).collect())
    }

    fn lookup(&self, words: &[&str]) -> Option<Vec<String>> {
        let mut tries: Vec<(Vec<String>, bool)> = vec![(words.iter().map(|w| w.to_string()).collect(), false)];
        let last = words.last()?;
        if self.possessive.is_match(last).unwrap_or(false) {
            let mut w: Vec<String> = words[..words.len() - 1].iter().map(|w| w.to_string()).collect();
            let cut: String = last.chars().take(last.chars().count() - 2).collect();
            w.push(cut);
            tries.push((w, true));
        }
        for (ws, suffix) in tries {
            let exact: Vec<String> = std::iter::once(EXACT.to_string()).chain(ws.iter().cloned()).collect();
            let folded: Vec<String> = ws.iter().map(|w| fold(w)).collect();
            let prons = self.entries.get(&exact).filter(|p| !p.is_empty()).or_else(|| self.entries.get(&folded).filter(|p| !p.is_empty()));
            if let Some(prons) = prons {
                let mut prons = prons.clone();
                if suffix {
                    if let Some(lp) = prons.last_mut() {
                        let end = lp.last().map(|x| x.trim_end_matches(['0', '1', '2']).to_string()).unwrap_or_default();
                        match end.as_str() {
                            "S" | "Z" | "SH" | "ZH" | "CH" | "JH" => lp.extend(["IH0".to_string(), "Z".to_string()]),
                            "P" | "T" | "K" | "F" | "TH" => lp.push("S".into()),
                            _ => lp.push("Z".into()),
                        }
                    }
                }
                return Some(prons.iter().map(|p| arpa_to_ipa(&p.join(" "))).collect());
            }
        }
        None
    }

    /// The utterance with its hints, the inline tags left as written
    pub fn apply(&self, text: &str) -> String {
        let tag = re(r"<[^<>]{1,40}>");
        outside_tags(text, &tag, &|t| self.apply_part(t))
    }

    fn apply_part(&self, text: &str) -> String {
        let text = self.libra.replace_all(text, "Libra${1}TTS").to_string();
        let text = self.tts.replace_all(&text, "TTS").to_string();
        let toks: Vec<(usize, usize)> = self.word.find_iter(&text).flatten().map(|m| (m.start(), m.end())).collect();
        let mut out = String::new();
        let (mut pos, mut i) = (0, 0);
        while i < toks.len() {
            let mut found = None;
            for n in (1..=self.longest.min(toks.len() - i)).rev() {
                let seq = &toks[i..i + n];
                if seq.windows(2).all(|w| self.gap.is_match(&text[w[0].1..w[1].0]).unwrap_or(false)) {
                    let words: Vec<&str> = seq.iter().map(|(a, b)| &text[*a..*b]).collect();
                    let ipa = self.lookup(&words).or_else(|| if n == 1 { self.spelled(words[0], &text) } else { None });
                    if let Some(ipa) = ipa.filter(|v| !v.is_empty()) {
                        found = Some((n, ipa));
                        break;
                    }
                }
            }
            let Some((n, ipa)) = found else {
                i += 1;
                continue;
            };
            let seq = &toks[i..i + n];
            out.push_str(&text[pos..seq[0].0]);
            if n == 1 {
                out.push_str(&ipa.iter().map(|p| format!("/{p}/")).collect::<Vec<_>>().join(" "));
            } else {
                for (j, (t, p)) in seq.iter().zip(&ipa).enumerate() {
                    if j > 0 {
                        out.push_str(&text[seq[j - 1].1..t.0]);
                    }
                    out.push_str(&format!("/{p}/"));
                }
            }
            pos = seq[n - 1].1;
            i += n;
        }
        out.push_str(&text[pos..]);
        out
    }
}

const ABBREV: [&str; 17] = ["mr", "mrs", "ms", "dr", "st", "prof", "sr", "jr", "vs", "etc", "e.g", "i.e", "no", "fig", "vol", "mt", "approx"];

/// A period that does not end a sentence: "Dr.", "J.", "e.g.", "U.S."
fn abbrev_end(s: &str) -> bool {
    if !s.ends_with('.') {
        return false;
    }
    let last = s.split_whitespace().last().unwrap_or("");
    let w: String = {
        let mut c: Vec<char> = last.chars().collect();
        c.pop();
        c.into_iter().collect()
    };
    let n = w.chars().count();
    (n == 1 && w.chars().all(char::is_uppercase)) || ABBREV.contains(&w.to_lowercase().as_str()) || (w.contains('.') && w.split('.').all(|x| x.chars().count() == 1))
}

/// The text's sentences (a period after an abbreviation does not end one)
pub fn sentences(text: &str) -> Vec<String> {
    let sent = re(r#"(?s).+?(?:[.!?…]+["'”’)\]]*(?=\s|$)|[。！？؟।॥]+[」』”’)）]*|$)"#);
    let mut out: Vec<String> = Vec::new();
    for m in sent.find_iter(text.trim()).flatten() {
        let s = m.as_str().trim();
        if s.is_empty() {
            continue;
        }
        match out.last_mut() {
            Some(l) if abbrev_end(l) => {
                l.push(' ');
                l.push_str(s);
            }
            _ => out.push(s.to_string()),
        }
    }
    out
}

fn len(s: &str) -> usize {
    s.chars().count()
}

/// A sentence longer than the budget, cut at clause punctuation, else between words
fn pieces(s: &str, budget: usize) -> Vec<String> {
    if len(s) <= budget {
        return vec![s.to_string()];
    }
    // re.split(r"(?<=[,;:，、；：])\s*"): after each clause mark, the spaces after it dropped
    let mut parts: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut skip = false;
    for c in s.chars() {
        if skip && c.is_whitespace() {
            continue;
        }
        skip = false;
        cur.push(c);
        if ",;:，、；：".contains(c) {
            parts.push(std::mem::take(&mut cur));
            skip = true;
        }
    }
    parts.push(cur);
    parts.retain(|p| !p.is_empty());
    if parts.len() == 1 {
        let spaced = s.contains(' ');
        let words: Vec<String> = if spaced { s.split(' ').map(str::to_string).collect() } else { s.chars().map(|c| c.to_string()).collect() };
        let joiner = if spaced { " " } else { "" };
        let mut out = Vec::new();
        let mut cur = String::new();
        for w in words {
            if !cur.is_empty() && len(&cur) + len(&w) + 1 > budget {
                out.push(std::mem::replace(&mut cur, w));
            } else if cur.is_empty() {
                cur = w;
            } else {
                cur = format!("{cur}{joiner}{w}");
            }
        }
        if !cur.is_empty() {
            out.push(cur);
        }
        return out;
    }
    parts.into_iter().flat_map(|p| if len(&p) > budget { pieces(&p, budget) } else { vec![p] }).collect()
}

/// The text cut into utterances of at most `max_seconds` of speech at `chars_per_second`
pub fn split_utterances(text: &str, chars_per_second: f32, max_seconds: f32) -> Vec<String> {
    let budget = 20usize.max((chars_per_second * max_seconds) as usize);
    let units: Vec<String> = sentences(text).iter().flat_map(|s| pieces(s, budget)).collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    for u in units {
        let cjk = u.chars().next().is_some_and(|c| ('\u{3040}'..='\u{30FF}').contains(&c) || ('\u{3400}'..='\u{9FFF}').contains(&c));
        let sep = if cjk { "" } else { " " };
        if !cur.is_empty() && len(&cur) + len(sep) + len(&u) > budget {
            out.push(std::mem::replace(&mut cur, u));
        } else if cur.is_empty() {
            cur = u;
        } else {
            cur = format!("{cur}{sep}{u}");
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The scripts a language is told by, in the reference's order
fn scripts() -> Vec<(&'static str, Regex)> {
    vec![("ja", re(r"[\u{3040}-\u{30FF}]")), ("ko", re(r"[\u{AC00}-\u{D7AF}\u{1100}-\u{11FF}]")), ("zh", re(r"[\u{3400}-\u{9FFF}\u{F900}-\u{FAFF}々]")),
         ("hi", re(r"[\u{0900}-\u{0963}\u{0966}-\u{097F}]")), ("pa", re(r"[\u{0A00}-\u{0A7F}]")), ("bn", re(r"[\u{0980}-\u{09FF}]")),
         ("ur", re(r"[ٹڈڑںےۓہھ]")), ("ar", re(r"[\u{0600}-\u{06FF}]")), ("ru", re(r"[\u{0400}-\u{04FF}]"))]
}

/// By script; Latin script counts as English
pub fn detect_language(text: &str) -> &'static str {
    scripts().into_iter().find(|(_, r)| r.is_match(text).unwrap_or(false)).map_or("en", |(l, _)| l)
}

fn count(r: &Regex, s: &str) -> usize {
    r.find_iter(s).count()
}

/// One sentence's language: the script most of its letters are in (Latin: English); None without letters. Han is
/// Japanese beside kana (in the sentence or, `ja`, anywhere in the text), else Chinese; Arabic script is Urdu when the
/// text has letters only Urdu uses (`ur`)
fn sentence_language(s: &str, ja: bool, ur: bool) -> Option<&'static str> {
    let sc: BTreeMap<&str, Regex> = scripts().into_iter().collect();
    let mut n: Vec<(&'static str, usize)> = ["ko", "hi", "pa", "bn", "ar", "ru"].iter().map(|l| (*l, count(&sc[l], s))).collect();
    let kana = count(&sc["ja"], s);
    n.push((if kana > 0 || ja { "ja" } else { "zh" }, kana + count(&sc["zh"], s)));
    n.push(("en", count(&re(r"[A-Za-z\u{00C0}-\u{024F}]"), s)));
    // max(n, key=n.get): the first of the largest, in the dict's order
    let order = ["ko", "hi", "pa", "bn", "ar", "ru", "ja", "zh", "en"];
    n.sort_by_key(|(l, _)| order.iter().position(|o| o == l));
    let (lang, c) = n.iter().fold(("", 0usize), |b, (l, c)| if *c > b.1 || b.0.is_empty() { (*l, *c) } else { b });
    if c == 0 {
        return None;
    }
    Some(if lang == "ar" && ur { "ur" } else { lang })
}

/// Text read with no language given, as (language, text) runs: each line's sentences, each in its own language,
/// neighbours in one language joined; a sentence without letters stays with the one before it
pub fn language_runs(text: &str) -> Vec<(String, String)> {
    let sc: BTreeMap<&str, Regex> = scripts().into_iter().collect();
    let (ja, ur) = (sc["ja"].is_match(text).unwrap_or(false), sc["ur"].is_match(text).unwrap_or(false));
    let mut runs: Vec<(&'static str, Vec<String>)> = Vec::new();
    let mut lead: Vec<String> = Vec::new();
    for line in text.lines() {
        for s in sentences(line) {
            let lang = sentence_language(&s, ja, ur);
            match (lang, runs.last_mut()) {
                (None, None) => lead.push(s),
                (None, Some(r)) => r.1.push(s),
                (Some(l), Some(r)) if r.0 == l => r.1.push(s),
                (Some(l), _) => {
                    let mut p = std::mem::take(&mut lead);
                    p.push(s);
                    runs.push((l, p));
                }
            }
        }
    }
    if runs.len() <= 1 {
        if text.trim().is_empty() {
            return Vec::new();
        }
        return vec![(runs.first().map_or_else(|| detect_language(text), |r| r.0).to_string(), text.to_string())];
    }
    runs.into_iter().map(|(l, p)| (l.to_string(), p.join(if l == "ja" || l == "zh" { "" } else { " " }))).collect()
}

/// A Han string of more than one character (a rare token read character by character)
fn han_multichar(s: &str) -> bool {
    s.chars().count() > 1 && s.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
}

/// The front end: the lexicon, the Chinese rare tokens, the inline tags the model knows
pub struct Front {
    pub en: Lexicon,
    rare: BTreeSet<u32>,
}

impl Front {
    pub fn load(lexicon: &Path, acronyms: &Path, zh_rare: &Path) -> Result<Front> {
        let t = std::fs::read_to_string(zh_rare).map_err(|e| Error(format!("{}: {e}", zh_rare.display())))?;
        let j: serde_json::Value = serde_json::from_str(&t).map_err(|e| Error(format!("{}: {e}", zh_rare.display())))?;
        let rare = j["ids"].as_array().ok_or_else(|| Error(format!("{}: no ids", zh_rare.display())))?.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect();
        Ok(Front { en: Lexicon::load(lexicon, acronyms)?, rare })
    }

    /// The text cut into utterances, each as the model reads it
    pub fn utterances(&self, text: &str, lang: &str, chars_per_second: f32) -> Vec<String> {
        // a tag is a word of its own, as in training
        let tag_space = re(r"(<[^<>]{1,40}>)(?=\S)");
        let text = tag_space.replace_all(text, "$1 ").to_string();
        let flat = if lang == "ja" || lang == "zh" { text.trim().to_string() } else { text.split_whitespace().collect::<Vec<_>>().join(" ") };
        split_utterances(&flat, chars_per_second, MAX_SECONDS).into_iter().map(|u| if lang == "en" { self.en.apply(&u) } else { u }).collect()
    }

    /// The template's ids (`<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`) with Chinese's rare
    /// multi-character tokens in the text replaced by their characters' (`piece`: a character's own ids)
    pub fn split_rare(&self, ids: Vec<u32>, decode: &dyn Fn(u32) -> String, piece: &dyn Fn(&str) -> Vec<u32>) -> Vec<u32> {
        if ids.len() < 8 {
            return ids;
        }
        let (head, body, tail) = (&ids[..3], &ids[3..ids.len() - 5], &ids[ids.len() - 5..]);
        let mut out = head.to_vec();
        for t in body {
            if self.rare.contains(t) {
                let s = decode(*t);
                if han_multichar(&s) {
                    out.extend(s.chars().flat_map(|c| piece(&c.to_string())));
                    continue;
                }
            }
            out.push(*t);
        }
        out.extend_from_slice(tail);
        out
    }
}

/// An utterance the voice has finished but kept padding with near-silence (api.py's end_run_on): once speech has
/// been heard, 3.5 s of frames at or below -50 dBFS end it - not before 30% of its estimated frames -, 0.35 s of the
/// silence after the last voiced frame kept
pub fn end_run_on(audio: &[f32], estimated_frames: f32, rate: u32, frame_rate: f32) -> &[f32] {
    let n = (rate as f32 / frame_rate).round() as usize;
    if n == 0 {
        return audio;
    }
    let k = audio.len() / n;
    let floor = 10f64.powf(-50.0 / 10.0);
    let need = ((3.5 * frame_rate).round() as usize).max(1);
    let (mut voiced, mut run, mut last) = (false, 0, 0);
    for i in 0..k {
        let loud = audio[i * n..(i + 1) * n].iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / n as f64 > floor;
        if loud {
            voiced = true;
            run = 0;
            last = i + 1;
        } else if voiced {
            run += 1;
            if run >= need && (i + 1) as f32 >= 0.3 * estimated_frames {
                let end = (last * n + (0.35 * rate as f32).round() as usize).min(audio.len());
                return &audio[..end];
            }
        }
    }
    audio
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hints() {
        assert_eq!(arpa_to_ipa("P AO1 R SH AH0"), "pˈɔɹʃə");
        assert_eq!(arpa_to_ipa(&spell_arpa("NIH", "")), "ˌɛnˌaɪˈeɪtʃ");
        assert_eq!(spell_arpa("W", ""), "D AH1 B AH0 L Y UW0");
        assert_eq!(arpa_to_ipa(&spell_arpa("W", "")), "dˈʌbəlju");
        assert_eq!(fold("Hermès’"), "hermes'");
        let lex = Lexicon::parse("Porsche\tP AO1 R SH AH0\ti\tbrand\nYves Saint Laurent\tIY1 V | S AE1 N | L AO0 R AA1 N\ti\tbrand\nVisa\tV IY1 Z AH0\texact\tbrand\n",
                                 "NIH\tjoined\nNASA\nFBI\n");
        assert_eq!(lex.apply("A porsche, please."), "A /pˈɔɹʃə/, please.");
        assert_eq!(lex.apply("Porsche's car"), "/pˈɔɹʃəz/ car");
        assert_eq!(lex.apply("at Yves Saint-Laurent today"), "at /ˈiv/ /sˈæn/-/lɔɹˈɑn/ today");
        // exact: as written only
        assert_eq!(lex.apply("a visa and a Visa"), "a visa and a /vˈizə/");
        // abbreviations: joined, or a letter each; not in a shouted line
        assert_eq!(lex.apply("The NIH and the FBI agree."), "The /ˌɛnˌaɪˈeɪtʃ/ and the /ˈɛf/ /bˈi/ /ˈaɪ/ agree.");
        assert_eq!(lex.apply("THE NIH AGREES"), "THE NIH AGREES");
        assert_eq!(lex.apply("Libra tts <laugh> NIH"), "Libra TTS <laugh> NIH");
    }

    #[test]
    fn sentences_and_utterances() {
        assert_eq!(sentences("Dr. Smith went home. He slept!  Then: 3.5 kg?"), vec!["Dr. Smith went home.", "He slept!", "Then: 3.5 kg?"]);
        assert_eq!(sentences("今天很好。我们走吧！好"), vec!["今天很好。", "我们走吧！", "好"]);
        assert_eq!(sentences("See the U.S. today. Yes."), vec!["See the U.S. today.", "Yes."]);
        let long = "One two three four five six seven eight nine ten, eleven twelve thirteen. Fourteen.";
        assert_eq!(split_utterances(long, 1.0, 30.0), vec!["One two three four five six", "seven eight nine ten,", "eleven twelve thirteen.", "Fourteen."]);
        assert_eq!(split_utterances("A. B. C.", 14.0, 20.0), vec!["A. B. C."]);
        assert_eq!(pieces("aaaa bbbb cccc dddd", 10), vec!["aaaa bbbb", "cccc dddd"]);
    }

    #[test]
    fn languages() {
        assert_eq!(detect_language("Hello"), "en");
        assert_eq!(detect_language("你好"), "zh");
        assert_eq!(detect_language("こんにちは世界"), "ja");
        assert_eq!(language_runs("Hello there. 你好。"), vec![("en".to_string(), "Hello there.".to_string()), ("zh".to_string(), "你好。".to_string())]);
        assert_eq!(language_runs("Привет, мир."), vec![("ru".to_string(), "Привет, мир.".to_string())]);
        assert!(language_runs("  ").is_empty());
    }

    #[test]
    fn run_on_cut() {
        let rate = 24000;
        let mut a = vec![0.5f32; 1920 * 10];
        a.extend(vec![0.0; 1920 * 60]);
        let cut = end_run_on(&a, 20.0, rate, 12.5);
        assert_eq!(cut.len(), 1920 * 10 + 8400);
        // not before 30% of the estimate
        assert_eq!(end_run_on(&a, 1000.0, rate, 12.5).len(), a.len());
    }
}
