//! Copy drafts' planner (NS_L3_ECHO; the glm5next engine's, llm/glm5next/src/copy.rs, with ling3's measured pass shape): per
//! step, the echo's chain (`crate::echo`) cut where the tokens it is expected to keep a millisecond are most - each guess's
//! chance by its match (`echo::chance`) scaled by the echo's record in this conversation, a pass's time the measured shape
//! (COPY_SHAPE, a one-row pass = 1) times this conversation's measured one-row time - against the other path's measured rate
//! (the DSpark drafter's steps with its pass after them, or plain decode). A pass's rows each bring their own routed experts
//! (8 of 512 on each of 68 layers, most of them off the cards), so a row costs most of a one-row pass: only long, sure chains
//! pay.

use crate::echo;

/// a verify pass's time against a one-row pass, by rows (B65 + B70, the Ling-3.3 IQ2_S card's settings, the drafter loaded:
/// `generate --score` over 256 prose tokens at 1-6 rows a pass, 91.3 / 156.0 / 218.6 / 261.5 / 314.0 / 371.5 ms:
/// docs/ports/ling33-dspark.md, widths); past the table, the last step's slope. Each row brings its own routed experts:
/// ~0.6 of a one-row pass a row
pub const COPY_SHAPE: [f64; 7] = [0.0, 1.0, 1.71, 2.39, 2.86, 3.44, 4.07];
/// the DSpark drafter's pass against a one-row pass, before one is measured (5.5-7 ms against ~91)
const DRAFT_UNITS: f64 = 0.07;
/// the running means' weight for a new step
const EMA: f64 = 0.15;
/// a copy chain is verified instead of the other path when it is expected to keep this much more a millisecond (a copy
/// pass's rows cost most of a token each, and an early one brings cold experts: a conversation's first copies need a
/// clear win - a short repeated phrase is not a copy; glm5next's figures, kept)
const COPY_MARGIN: f64 = 1.4;
/// the margin once the echo has been right COPY_PROVEN times in the conversation and as often as it claimed (a copy in
/// progress): none (glm5next's edit gained +6.7% with a 1.15 margin, +12.5% with none)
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
/// the other path's first steps of a conversation not counted: right after a prompt they read cold experts (ling3's first
/// one-row steps of the edit took 170-200 ms against 134 later), and a rate measured on them makes any copy look cheap
const BASE_WARM: u32 = 3;
/// after this many copy steps in a row a step of the other path, so its rate is measured again (a copy run never measures
/// it: the edit's copy steps went on at 819 ms a 5-row pass, 164 ms a token, against 134 for a plain step)
const PROBE: u32 = 16;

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
    /// the other path's steps seen (the first BASE_WARM not counted), copy steps since its last one
    pub n_base: u32,
    pub stale: u32,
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
            self.stale += 1;
        } else {
            self.stale = 0;
            self.n_base += 1;
            if self.n_base <= BASE_WARM {
                return;
            }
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
        if self.base_ms <= 0.0 || self.unit <= 0.0 || self.stale >= PROBE {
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
            p.note(false, 1, 1, 91.0);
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
        assert_eq!(p.cut(&[vote(1, 32); 4], 4, false), 4);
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
        p.note(true, 5, 5, 2.0 * shape(5) * 91.0);
        assert_eq!(p.cut(&[vote(1, 32); 4], 4, false), 0);
    }

    #[test]
    fn the_first_steps_are_not_the_rate_and_a_copy_run_measures_it_again() {
        let mut p = Plan::default();
        // cold steps right after the prompt: not counted
        for _ in 0..BASE_WARM {
            p.note(false, 1, 1, 200.0);
        }
        assert_eq!(p.base_ms, 0.0);
        p.note(false, 1, 1, 134.0);
        assert_eq!(p.base_ms, 134.0);
        p.right = 40.0;
        p.claimed = 40.0;
        let ch = [vote(1, 32); 4];
        for _ in 0..PROBE {
            assert!(p.cut(&ch, 4, false) > 0);
            p.note(true, 5, 5, 3.0 * 134.0);
        }
        // PROBE copy steps in a row: the next is the other path's, and it clears the count
        assert_eq!(p.cut(&ch, 4, false), 0);
        p.note(false, 1, 1, 134.0);
        assert_eq!(p.stale, 0);
    }

    #[test]
    fn the_shape_goes_on_past_its_table_by_the_last_step() {
        assert_eq!(shape(1), 1.0);
        assert!((shape(8) - (4.07 + 2.0 * 0.63)).abs() < 1e-9);
    }
}
