//! The text side: Gepard reads raw text (no normalization, no language tag; the reference tokenizes the string as it is),
//! repeated when it is short (gepard_inference's TextRepeater, the training layout: a text of fewer than 13 tokens is
//! given ceil(16 / n) copies, at most 8, only the last ending in start-of-speech), and a long text is said a sentence
//! group at a time (the model was trained on utterances of a few seconds to about 20; the reference has no splitter).

/// Gepard's special tokens (gepard_config.json's special_tokens)
pub const SOT: u32 = 248_073;
pub const EOT: u32 = 248_074;
pub const SOS: u32 = 248_070;

/// The prompt's text ids for the text's tokens: [SOT text EOT] x (R - 1) then [SOT text EOT SOS]
pub fn layout(text: &[u32]) -> Vec<u32> {
    let n = text.len();
    let r = if n == 0 || n >= 13 { 1 } else { 16usize.div_ceil(n).clamp(1, 8) };
    let mut out = Vec::with_capacity(r * (n + 2) + 1);
    for _ in 0..r {
        out.push(SOT);
        out.extend_from_slice(text);
        out.push(EOT);
    }
    out.push(SOS);
    out
}

/// The text split into groups of sentences of about `words` words at most (a sentence longer than that is its own group,
/// cut at commas, then at words, past twice that)
pub fn split(text: &str, words: usize) -> Vec<String> {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut sentences: Vec<String> = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        cur.push(*c);
        let end = matches!(c, '.' | '!' | '?' | '…' | '。' | '！' | '？' | ';') && chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        if end {
            sentences.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        sentences.push(cur.trim().to_string());
    }
    // a long sentence cut at commas, then at words
    let count = |s: &str| s.split_whitespace().count();
    let mut pieces: Vec<String> = Vec::new();
    for s in sentences {
        if count(&s) <= 2 * words {
            pieces.push(s);
            continue;
        }
        let mut part = String::new();
        for w in s.split_inclusive(", ") {
            if !part.is_empty() && count(&part) + count(w) > words {
                pieces.push(part.trim().to_string());
                part.clear();
            }
            part.push_str(w);
        }
        for chunk in part.split_whitespace().collect::<Vec<_>>().chunks(2 * words) {
            pieces.push(chunk.join(" "));
        }
    }
    // short sentences joined up to `words`
    let mut out: Vec<String> = Vec::new();
    for p in pieces {
        match out.last_mut() {
            Some(last) if count(last) + count(&p) <= words => {
                last.push(' ');
                last.push_str(&p);
            }
            _ => out.push(p),
        }
    }
    out.retain(|s| !s.trim().is_empty());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_texts_are_repeated_as_in_training() {
        // 2 tokens: R = 8; 5 tokens: ceil(16 / 5) = 4; 13 and more: once
        assert_eq!(layout(&[1, 2]).len(), 8 * 4 + 1);
        assert_eq!(layout(&[1, 2, 3, 4, 5]), vec![vec![SOT, 1, 2, 3, 4, 5, EOT]; 4].concat().into_iter().chain([SOS]).collect::<Vec<_>>());
        let long: Vec<u32> = (0..13).collect();
        assert_eq!(layout(&long), [vec![SOT], long.clone(), vec![EOT, SOS]].concat());
    }

    #[test]
    fn sentences_are_grouped_and_long_ones_cut() {
        assert_eq!(split("Hello there. How are you? Fine.", 30), vec!["Hello there. How are you? Fine."]);
        assert_eq!(split("One two three. Four five six.", 4), vec!["One two three.", "Four five six."]);
        let long = (0..50).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ") + ".";
        let parts = split(&long, 10);
        assert!(parts.iter().all(|p| p.split_whitespace().count() <= 20), "{parts:?}");
        assert_eq!(parts.iter().map(|p| p.split_whitespace().count()).sum::<usize>(), 50);
        assert!(split("   ", 10).is_empty());
    }
}
