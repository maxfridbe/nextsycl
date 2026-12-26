//! Copy drafts' planner (NS_MM31_ECHO): per step, the echo's chain (`crate::echo`) cut where the tokens it is expected to keep a
//! millisecond are most - each guess's chance by its match (`echo::chance`) scaled by the echo's record in this conversation,
//! a pass's time the measured shape (COPY_SHAPE, a one-row pass = 1) times this conversation's measured one-row time - against
//! the other path's measured rate (the DSpark drafter's steps, or plain decode). A copy pass's rows each bring their own routed
//! experts, so a row costs a good part of a token here: only long, sure chains pay.

use crate::echo;

/// a copy pass's time against a one-row pass, by rows (B65 + B70, the IQ1_M card, the 900-token edit's copy steps at fixed 2 / 4 /
/// 8 rows, medians 185 / 316 / 755 ms against 116 ms a one-row step; 5-7 rows from the planner's steps: docs/ports/minimax-m31.md,
/// copy drafts); past the table, the last step's slope. Up to 4 rows a row costs ~0.57 of a one-row pass, past 4 nearly a whole
/// one (a multi-row pass reads no experts ahead, and its distinct experts outgrow the free places), so chains are cut at 3-5
pub const COPY_SHAPE: [f64; 9] = [0.0, 1.0, 1.59, 2.15, 2.72, 3.6, 4.6, 5.5, 6.5];
/// the DSpark drafter's pass against a one-row pass, before one is measured (its drafter steps' time holds it: the step is
/// timed whole)
const DRAFT_UNITS: f64 = 0.0;
/// the running means' weight for a new step
const EMA: f64 = 0.15;
/// a copy chain is verified instead of the other path when it is expected to keep this much more a millisecond (a copy
/// pass's rows cost most of a token each, and an early one brings cold experts: a conversation's first copies need a
/// clear win - a short repeated phrase is not a copy)
const COPY_MARGIN: f64 = 1.4;
/// the margin once the echo has been right COPY_PROVEN times in the conversation and as often as it claimed (a copy in
/// progress)
const COPY_MARGIN_PROVEN: f64 = 1.15;
/// a proven echo's first copy step, before any is measured
const COPY_MARGIN_FIRST: f64 = 0.75;
const COPY_PROVEN: f64 = 16.0;
/// a copy chain's first guess needs at least this chance (a match of 6+ tokens whose votes mostly agree)
const COPY_FIRST: f32 = 0.8;
/// a conversation's first copy chain has at most this many guesses, two more for every echo guess right in it so far
const COPY_RAMP: usize = 3;
/// the weight of the planner's prior trust in the echo (a claimed chance's worth of guesses right as claimed)
const ECHO_PRIOR: f64 = 3.0;
/// the guesses the echo's record counts: chances from this on (the ones a copy step is made of)
const RECORD_FROM: f32 = 0.5;

/// A conversation's planner measurements
#[derive(Clone, Copy, Debug, Default)]
pub struct Plan {
    /// the other path's steps (plain or the draft block's): tokens a step, the verify pass's ms, the draft block's ms after it
    pub base_tok: f64,
    pub base_ms: f64,
    pub draft_ms: f64,
    /// a one-row pass's ms, from the other path's steps (their verify ms over the shape)
    pub unit: f64,
    /// the same from copy steps, and how many were measured
    pub unit_copy: f64,
    pub n_copy: u32,
    /// the echo's record: the chances claimed for the guesses that were tested, and how many were right
    pub claimed: f64,
    pub right: f64,
}

fn ema(old: f64, x: f64) -> f64 {
    if old > 0.0 { old + EMA * (x - old) } else { x }
}

/// a pass of `t` rows against a one-row pass
pub fn shape(t: usize) -> f64 {
    if t < COPY_SHAPE.len() {
        COPY_SHAPE[t.max(1)]
    } else {
        let n = COPY_SHAPE.len() - 1;
        COPY_SHAPE[n] + (COPY_SHAPE[n] - COPY_SHAPE[n - 1]) * (t - n) as f64
    }
}

impl Plan {
    /// The echo's trust in this conversation: right guesses over the chances claimed, from a prior of ECHO_PRIOR as claimed
    pub fn trust(&self) -> f64 {
        (self.right + ECHO_PRIOR) / (self.claimed + ECHO_PRIOR)
    }

    /// A step measured: whether it verified a copy chain, the rows of its pass, the tokens it committed, the pass's ms
    pub fn note(&mut self, copy: bool, rows: usize, kept: usize, ms: f64) {
        if copy {
            self.unit_copy = ema(self.unit_copy, ms / shape(rows));
            self.n_copy += 1;
        } else {
            self.base_tok = ema(self.base_tok, kept as f64);
            self.base_ms = ema(self.base_ms, ms);
            self.unit = ema(self.unit, ms / shape(rows));
        }
    }

    /// The draft block's pass after a step (its drafts for the next one), ms
    pub fn note_draft(&mut self, ms: f64) {
        self.draft_ms = ema(self.draft_ms, ms);
    }

    /// The echo's record after a step: the chain's likelier guesses against the tokens the step committed (guess i is the
    /// token after out[..i]), while they agree
    pub fn record(&mut self, chain: &[echo::Vote], out: &[u32]) {
        for (v, &tk) in chain.iter().zip(out.iter()) {
            let c = echo::chance(v);
            if c < RECORD_FROM {
                break;
            }
            self.claimed += c as f64;
            if v.tok != tk {
                break;
            }
            self.right += 1.0;
        }
    }

    /// The cut of the echo's chain `ch` to verify (its number of guesses; 0: the other path), `most` guesses at most; `drafts`:
    /// the other path's steps run the draft block after them. Before any step of the other path is measured, a step of it is
    /// taken (nothing to compare with).
    pub fn cut(&self, ch: &[echo::Vote], most: usize, drafts: bool) -> usize {
        if self.base_ms <= 0.0 || self.unit <= 0.0 {
            return 0;
        }
        let trust = self.trust();
        let chance = |v: &echo::Vote| (echo::chance(v) as f64 * trust).min(1.0);
        let ch = &ch[..ch.len().min(most).min(COPY_RAMP + 2 * self.right as usize)];
        if ch.first().is_none_or(|v| chance(v) < COPY_FIRST as f64) {
            return 0;
        }
        let unit = if self.n_copy > 0 { self.unit_copy } else { self.unit };
        let (mut best, mut bk, mut reach, mut kept) = (0.0f64, 0usize, 1.0f64, 1.0f64);
        for (i, v) in ch.iter().enumerate() {
            reach *= chance(v);
            kept += reach;
            let rate = kept / (shape(i + 2) * unit);
            if rate > best {
                best = rate;
                bk = i + 1;
            }
        }
        let other = self.base_tok / (self.base_ms + if drafts { self.draft_ms.max(DRAFT_UNITS * self.unit) } else { 0.0 });
        // (a proven echo's first copy step is tried even at 3/4 of the other path's rate: until one is measured, a copy pass's
        // time comes from the other path's steps over the shape, and the -draft card's drafter steps - its pass, a 7-row verify,
        // the lazy feed - cost ~7.7 one-row passes against the shape's 5.5 for 7 rows: priced that way its copies were never
        // tried; once one is measured its own time decides)
        let proven = trust >= 0.95 && self.right >= COPY_PROVEN;
        let margin = match (proven, self.n_copy) {
            (true, 0) => COPY_MARGIN_FIRST,
            (true, _) => COPY_MARGIN_PROVEN,
            _ => COPY_MARGIN,
        };
        if bk > 0 && best > margin * other { bk } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vote(tok: u32, len: usize) -> echo::Vote {
        echo::Vote { tok, share: 1.0, len, count: 1 }
    }

    fn measured() -> Plan {
        let mut p = Plan::default();
        for _ in 0..4 {
            p.note(false, 1, 1, 45.0);
        }
        p
    }

    #[test]
    fn nothing_is_copied_before_the_other_path_is_measured() {
        assert_eq!(Plan::default().cut(&[vote(1, 32); 7], 7, true), 0);
    }

    #[test]
    fn a_sure_long_chain_is_copied_and_a_weak_one_is_not() {
        let mut p = measured();
        p.right = 40.0;
        p.claimed = 40.0;
        // (past 4 rows a row costs nearly a pass here: a sure chain is cut at 4 rows)
        assert_eq!(p.cut(&[vote(1, 32); 7], 7, false), 3);
        assert_eq!(p.cut(&[vote(1, 2); 7], 7, false), 0);
        assert_eq!(p.cut(&[vote(1, 32); 7], 2, false), 2);
    }

    #[test]
    fn a_first_chain_is_short_and_a_failing_record_stops_copies() {
        let mut p = measured();
        assert!(p.cut(&[vote(1, 32); 7], 7, false) <= COPY_RAMP);
        p.claimed = 30.0;
        p.right = 3.0;
        assert_eq!(p.cut(&[vote(1, 32); 7], 7, false), 0);
    }

    #[test]
    fn the_record_counts_likely_guesses_while_they_agree() {
        let mut p = Plan::default();
        p.record(&[vote(5, 32), vote(6, 32), vote(7, 32)], &[5, 6, 9]);
        assert_eq!(p.right, 2.0);
        let mut q = Plan::default();
        q.record(&[vote(5, 2)], &[5]);
        assert_eq!((q.claimed, q.right), (0.0, 0.0));
    }

    #[test]
    fn a_proven_echo_tries_a_first_copy() {
        // the drafter's 7-row steps keeping 7 tokens: a sure 4-row copy is expected 1.149x their rate by the shape - under the
        // 1.15 margin, over the first try's: tried once, then (measured at that speed) not again
        let mut p = Plan::default();
        p.note(false, 7, 7, shape(7) * 100.0);
        p.right = 40.0;
        p.claimed = 40.0;
        let ch = [vote(1, 32); 7];
        assert_eq!(p.cut(&ch, 7, false), 3);
        p.note(true, 4, 4, shape(4) * 100.0);
        assert_eq!(p.cut(&ch, 7, false), 0);
    }

    #[test]
    fn a_slow_copy_step_makes_copies_less_likely() {
        let mut p = measured();
        p.right = 40.0;
        p.claimed = 40.0;
        p.note(true, 8, 8, 2.0 * shape(8) * 45.0);
        assert_eq!(p.cut(&[vote(1, 32); 7], 7, false), 0);
    }
}
