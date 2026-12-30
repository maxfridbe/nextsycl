//! Copy drafts (the "echo"): the glm5next engine's index of the conversation (llm/glm5next/src/echo.rs, as the qwen4 engine's -
//! after the museglimmer engine's, itself after Sneo's Muse Glimmer work, github.com/oscarsantanaarias/Sneo, linux-port, MIT;
//! the code is our own), copied whole for ling3 (an engine keeps its own code): every place a pair of tokens appeared in the
//! conversation, so the continuation of a repeated span (an edit of a given file, a quoted passage, code written again) is
//! guessed by following the earlier copy. A guess of the next token: each of the latest PLACES earlier places of the last
//! pair votes for the token that followed it, weighted by the square of how far its match reaches back (REACH tokens at
//! most). A chain: guesses one after another, each asked with the tokens guessed before it.
//!
//! The index keeps, per position i >= 1, the previous position with the same pair (text[i - 1], text[i]) and per pair its
//! latest position: 4 bytes a token plus a map entry a distinct pair, appended a step at a time.

use std::collections::HashMap;

/// How far back a match is followed (tokens)
pub const REACH: usize = 32;
/// The most earlier places a guess reads (the latest first)
pub const PLACES: usize = 64;
const NONE: u32 = u32::MAX;

/// The echo's guess of the next token: the token, its share of the votes, the longest match behind it, the places counted
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vote {
    pub tok: u32,
    pub share: f32,
    pub len: usize,
    pub count: usize,
}

#[derive(Default)]
pub struct Echo {
    text: Vec<u32>,
    prev: Vec<u32>,
    last: HashMap<u64, u32>,
}

fn pair(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

impl Echo {
    pub fn new(tokens: &[u32]) -> Echo {
        let mut e = Echo { text: Vec::with_capacity(tokens.len() + 1024), prev: Vec::with_capacity(tokens.len() + 1024), last: HashMap::with_capacity(tokens.len() / 2 + 64) };
        e.extend(tokens);
        e
    }

    /// The tokens after its text
    pub fn extend(&mut self, toks: &[u32]) {
        for &t in toks {
            let i = self.text.len();
            self.text.push(t);
            if i == 0 {
                self.prev.push(NONE);
                continue;
            }
            let key = pair(self.text[i - 1], t);
            let before = self.last.insert(key, i as u32).unwrap_or(NONE);
            self.prev.push(before);
        }
    }

    /// The next token after its text and then `branch`: each earlier place of the last pair votes for the token that
    /// followed it, by the square of how far the match goes back
    pub fn ask(&self, branch: &[u32]) -> Option<Vote> {
        let tl = self.text.len();
        let n = tl + branch.len();
        if n < 2 {
            return None;
        }
        let tok = |i: usize| if i < tl { self.text[i] } else { branch[i - tl] };
        let mut at = *self.last.get(&pair(tok(n - 2), tok(n - 1)))?;
        let mut votes: [(u32, f32); PLACES] = [(0, 0.0); PLACES];
        let mut nv = 0usize;
        let (mut all, mut longest, mut count) = (0f32, 0usize, 0usize);
        while at != NONE && count < PLACES {
            let a = at as usize;
            at = self.prev[a];
            // (a place whose follower is not in the text yet: the pair just written)
            if a + 1 >= tl {
                continue;
            }
            let mut len = 2;
            while len < REACH && a >= len && n > len && self.text[a - len] == tok(n - 1 - len) {
                len += 1;
            }
            let w = (len * len) as f32;
            let f = self.text[a + 1];
            match votes[..nv].iter_mut().find(|v| v.0 == f) {
                Some(v) => v.1 += w,
                None => {
                    votes[nv] = (f, w);
                    nv += 1;
                }
            }
            all += w;
            longest = longest.max(len);
            count += 1;
        }
        // (ties: the earliest voted - the latest place's token)
        let mut best = *votes[..nv].first()?;
        for v in &votes[1..nv] {
            if v.1 > best.1 {
                best = *v;
            }
        }
        Some(Vote { tok: best.0, share: best.1 / all, len: longest, count })
    }

    /// The echo's line of up to `depth` guesses after its text, each asked with the ones before it
    pub fn chain(&self, depth: usize) -> Vec<Vote> {
        let mut out: Vec<Vote> = Vec::with_capacity(depth);
        let mut branch: Vec<u32> = Vec::with_capacity(depth);
        while out.len() < depth {
            let Some(v) = self.ask(&branch) else { break };
            branch.push(v.tok);
            out.push(v);
        }
        out
    }
}

/// The chance a guess with this vote is the model's next token (the qwen4 engine's measurement, kept by glm5next): on the B70 over the round-11 bench's greedy texts
/// (edit, code, prose, Q&A, a 12K document question, chat, Chinese chat, Rust code, 16K / 61K summaries; 2,066 guesses with
/// the true prefix): a match of 2 tokens is right ~40% of the time when its votes agree (9% when they do not), 3 ~65%,
/// 4-5 ~75%, 6-11 ~90%, 12-23 ~98%, 24 and more 99.6-100% (677 guesses) (docs/ports/qwen4-35b-a3b.md round 11)
pub fn chance(v: &Vote) -> f32 {
    let base = match v.len {
        0..=2 => 0.42,
        3 => 0.65,
        4..=5 => 0.75,
        6..=11 => 0.9,
        12..=23 => 0.98,
        _ => 0.996,
    };
    base * (0.4 + 0.6 * v.share)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_span_is_followed() {
        // "a b c d e f" then "x a b c" again: the echo guesses d e f
        let mut e = Echo::new(&[1, 2, 3, 4, 5, 6, 9, 9, 1, 2, 3]);
        let c = e.chain(3);
        assert_eq!(c.iter().map(|v| v.tok).collect::<Vec<_>>(), vec![4, 5, 6]);
        assert_eq!(c[0].len, 3);
        assert!(c[2].len >= 5);
        e.extend(&[4]);
        assert_eq!(e.ask(&[]).map(|v| v.tok), Some(5));
    }

    #[test]
    fn the_longer_match_outvotes_the_later_one() {
        // the pair (2, 3) followed by 7 once (a match of 3: 1 2 3) and by 8 later (a match of 2: 0 2 3)
        let e = Echo::new(&[1, 2, 3, 7, 0, 2, 3, 8, 5, 1, 2, 3]);
        let v = e.ask(&[]).unwrap();
        assert_eq!(v.tok, 7);
        assert_eq!(v.count, 2);
        assert!((v.share - 9.0 / 13.0).abs() < 1e-6);
    }

    #[test]
    fn no_pair_no_guess() {
        let e = Echo::new(&[1, 2, 3, 4]);
        assert!(e.ask(&[]).is_none());
        assert!(e.chain(4).is_empty());
        assert!(Echo::new(&[5]).ask(&[]).is_none());
    }

    #[test]
    fn the_index_matches_a_plain_scan() {
        // pseudo-random text over a small alphabet: every guess equals the one a scan of all earlier places gives
        let mut x = 12345u64;
        let mut text = Vec::new();
        for _ in 0..600 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            text.push(((x >> 33) % 7) as u32);
        }
        let e = Echo::new(&text);
        let n = text.len();
        let want = {
            let mut votes: Vec<(u32, f32)> = Vec::new();
            let mut count = 0;
            for a in (1..n - 1).rev() {
                if text[a - 1] != text[n - 2] || text[a] != text[n - 1] {
                    continue;
                }
                let mut len = 2;
                while len < REACH && a >= len && text[a - len] == text[n - 1 - len] {
                    len += 1;
                }
                let w = (len * len) as f32;
                match votes.iter_mut().find(|v| v.0 == text[a + 1]) {
                    Some(v) => v.1 += w,
                    None => votes.push((text[a + 1], w)),
                }
                count += 1;
                if count >= PLACES {
                    break;
                }
            }
            let mut best = votes[0];
            for v in &votes[1..] {
                if v.1 > best.1 {
                    best = *v;
                }
            }
            best.0
        };
        assert_eq!(e.ask(&[]).unwrap().tok, want);
    }
}
