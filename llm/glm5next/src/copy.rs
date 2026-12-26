//! Copy drafts' planner (NS_GLM_ECHO): per step, the echo's chain (`crate::echo`) cut where the tokens it is expected to keep a
//! millisecond are most - each guess's chance by its match (`echo::chance`) scaled by the echo's record in this conversation,
//! a pass's time the measured shape (COPY_SHAPE, a one-row pass = 1) times this conversation's measured one-row time - against
//! the other path's measured rate (the draft block's steps, or plain decode). A copy pass's rows each bring their own routed
//! experts, so a row costs a good part of a token here: only long, sure chains pay.

use crate::echo;

/// a copy pass's time against a one-row pass, by rows (B70 + B65, the uncensored IQ2 card, the 900-token edit's copy steps
/// at fixed 2 / 4 / 8 rows, medians 99 / 194 / 356 ms against 63 ms a one-row step: docs/ports/glm53-reap50.md, copy drafts);
/// past the table, the last step's slope. Each row brings its own routed experts: ~0.66 of a one-row pass a row
pub const COPY_SHAPE: [f64; 9] = [0.0, 1.0, 1.57, 2.32, 3.07, 3.73, 4.38, 5.04, 5.7];
/// the draft block's pass against a one-row pass, before one is measured (its drafter steps cost their verify and this:
/// a 2-row step with its draft 95-100 ms, a 2-row copy step 99)
const DRAFT_UNITS: f64 = 0.05;
/// the running means' weight for a new step
const EMA: f64 = 0.15;
/// a copy chain is verified instead of the other path when it is expected to keep this much more a millisecond (a copy
/// pass's rows cost most of a token each, and an early one brings cold experts: a conversation's first copies need a
/// clear win - a short repeated phrase is not a copy)
const COPY_MARGIN: f64 = 1.4;
/// the margin once the echo has been right COPY_PROVEN times in the conversation and as often as it claimed (a copy in
/// progress): none here - by the shape the draft block's two-row steps are nearly as cheap a token as an 8-row copy step, yet
/// the edit gained +6.7% with a 1.15 margin and +14.7% with the first planner, which priced copies lower and took more
const COPY_MARGIN_PROVEN: f64 = 1.0;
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
        let margin = if trust >= 0.95 && self.right >= COPY_PROVEN { COPY_MARGIN_PROVEN } else { COPY_MARGIN };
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
        assert_eq!(p.cut(&[vote(1, 32); 7], 7, false), 7);
        assert_eq!(p.cut(&[vote(1, 2); 7], 7, false), 0);
        assert_eq!(p.cut(&[vote(1, 32); 7], 3, false), 3);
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
    fn a_slow_copy_step_makes_copies_less_likely() {
        let mut p = measured();
        p.right = 40.0;
        p.claimed = 40.0;
        p.note(true, 8, 8, 2.0 * shape(8) * 45.0);
        assert_eq!(p.cut(&[vote(1, 32); 7], 7, false), 0);
    }
}
