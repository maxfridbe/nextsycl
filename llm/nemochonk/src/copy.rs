//! Copy drafts' planner (NS_NC_ECHO): per step, the echo's chain (`crate::echo`) cut where the tokens it is expected to keep a
//! millisecond are most - each guess's chance by its match (`echo::chance`) scaled by the echo's record in this conversation,
//! a pass's time the measured shape (`shape`, a one-row pass = 1) times this conversation's measured one-row time - against
//! the other path's measured rate (plain decode, or the MTP block's steps with their draft passes). The deepseek41 /
//! minimaxm3 engines' planner, with this engine's shape: the dense products are read once for all of a pass's rows and
//! each row adds its own routed experts, so a row costs a small part of a pass and long sure chains pay.

use crate::echo;

/// a copy pass's time against a one-row pass at its rows (B70, the IQ2_XXS card, the whole edit's copy steps at fixed 2 / 4 /
/// 8 / 16 / 32 rows and the planner's steps between, medians against a 15.55 ms one-row step: docs/ports/nemochonk.md "Copy
/// drafts"); between the points linear, past the last its slope. Each group of 8 rows past the first reads the dense
/// products again (the decode products take 8 columns a launch): ~0.77 of a pass at rows 9, 17, 25; a row inside a group
/// ~0.16
pub const SHAPE_PTS: [(usize, f64); 10] = [(1, 1.0), (2, 1.23), (4, 1.54), (8, 2.17), (9, 2.94), (16, 3.91), (17, 4.75), (24, 6.46), (25, 6.70), (32, 7.60)];
/// the running means' weight for a new step
const EMA: f64 = 0.15;
/// a copy chain is verified instead of the other path when it is expected to keep this much more a millisecond (a short
/// repeated phrase is not a copy: a conversation's first copies need a clear win)
const COPY_MARGIN: f64 = 1.4;
/// the margin once the echo has been right COPY_PROVEN times in the conversation and as often as it claimed, and its copy steps
/// have yielded at least YIELD_PROVEN of what was expected of them (a copy in progress: a conversation's first copy step
/// clears COPY_MARGIN)
const COPY_MARGIN_PROVEN: f64 = 1.15;
const YIELD_PROVEN: f64 = 0.8;
const COPY_PROVEN: f64 = 16.0;
/// a copy chain's first guess needs at least this chance (a match of 6+ tokens whose votes mostly agree)
const COPY_FIRST: f32 = 0.8;
/// a copy chain has at most this many guesses, two more for each echo guess right since its last wrong one (a copy in progress
/// earns long chains; a phrase that only looks like one, or a copy that broke off, starts short again)
const COPY_RAMP: usize = 3;
/// the weight of the planner's prior trust in the echo (a claimed chance's worth of guesses right as claimed)
const ECHO_PRIOR: f64 = 3.0;
/// the guesses the echo's record counts: chances from this on (the ones a copy step is made of)
const RECORD_FROM: f32 = 0.5;
/// the copy steps' yield (the tokens they committed over the tokens the planner expected of them) starts from this many tokens
/// as expected
const YIELD_PRIOR: f64 = 8.0;

/// A conversation's planner measurements
#[derive(Clone, Copy, Debug, Default)]
pub struct Plan {
    /// the other path's steps (plain, or the MTP block's): tokens a step, the verify pass's ms, the draft passes' ms after it
    pub base_tok: f64,
    pub base_ms: f64,
    pub draft_ms: f64,
    /// a one-row pass's ms, from the other path's steps (their pass's ms over the shape)
    pub unit: f64,
    /// the same from copy steps, and how many were measured
    pub unit_copy: f64,
    pub n_copy: u32,
    /// the echo's record: the chances claimed for the guesses that were tested, and how many were right
    pub claimed: f64,
    pub right: f64,
    /// the copy steps' tokens: as the planner expected them (its chances, the record's trust), as committed
    pub expected: f64,
    pub got: f64,
    /// the guesses a chain may have past COPY_RAMP: two for each echo guess right since its last wrong one (the record's)
    pub earned: f64,
}

fn ema(old: f64, x: f64) -> f64 {
    if old > 0.0 { old + EMA * (x - old) } else { x }
}

/// a pass of `t` rows against a one-row pass
pub fn shape(t: usize) -> f64 {
    let t = t.max(1);
    let n = SHAPE_PTS.len();
    for w in SHAPE_PTS.windows(2) {
        let ((a, fa), (b, fb)) = (w[0], w[1]);
        if t <= b {
            return fa + (fb - fa) * (t - a) as f64 / (b - a) as f64;
        }
    }
    let ((a, fa), (b, fb)) = (SHAPE_PTS[n - 2], SHAPE_PTS[n - 1]);
    fb + (fb - fa) * (t - b) as f64 / (b - a) as f64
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

    /// The MTP block's draft passes after a step (its drafts for the next one), ms
    pub fn note_draft(&mut self, ms: f64) {
        self.draft_ms = ema(self.draft_ms, ms);
    }

    /// The echo's record after a step: the chain's likelier guesses against the tokens the step committed (guess i is the
    /// token after out[..i]), while they agree
    pub fn record(&mut self, chain: &[echo::Vote], out: &[u32]) {
        let right0 = self.right;
        for (v, &tk) in chain.iter().zip(out.iter()) {
            let c = echo::chance(v);
            if c < RECORD_FROM {
                break;
            }
            self.claimed += c as f64;
            if v.tok != tk {
                // (the ramp starts again from this step's right guesses)
                self.earned = 2.0 * (self.right - right0);
                break;
            }
            self.right += 1.0;
            self.earned += 2.0;
        }
    }

    /// A copy step's outcome: the tokens the planner expected it to commit (`expect`) and the tokens it committed
    pub fn note_copy(&mut self, expected: f64, committed: usize) {
        self.expected += expected;
        self.got += committed as f64;
    }

    /// The copy steps' yield in this conversation: their committed tokens over the planner's expectation (at most 1)
    pub fn yield_(&self) -> f64 {
        ((self.got + YIELD_PRIOR) / (self.expected + YIELD_PRIOR)).min(1.0)
    }

    /// The tokens a copy step of the chain's first `k` guesses is expected to commit (the chances, the record's trust)
    pub fn expect(&self, ch: &[echo::Vote], k: usize) -> f64 {
        let trust = self.trust();
        let (mut reach, mut kept) = (1.0f64, 1.0f64);
        for v in &ch[..k.min(ch.len())] {
            reach *= (echo::chance(v) as f64 * trust).min(1.0);
            kept += reach;
        }
        kept
    }

    /// Whether a chain whose first guess is `v` may be verified (`cut`'s first gate): else only its first guesses are worth
    /// asking for (the record)
    pub fn may_open(&self, v: &echo::Vote) -> bool {
        self.base_ms > 0.0 && self.unit > 0.0 && echo::chance(v) as f64 * self.trust() >= COPY_FIRST as f64
    }

    /// The most guesses `cut` takes now (the ramp: COPY_RAMP, two more for each echo guess right since its last wrong one)
    pub fn reach(&self) -> usize {
        COPY_RAMP + self.earned as usize
    }

    /// The cut of the echo's chain `ch` to verify (its number of guesses; 0: the other path), `most` guesses at most; `drafts`:
    /// the other path's steps run the MTP block after them. Before any step of the other path is measured, a step of it is
    /// taken (nothing to compare with).
    pub fn cut(&self, ch: &[echo::Vote], most: usize, drafts: bool) -> usize {
        if self.base_ms <= 0.0 || self.unit <= 0.0 {
            return 0;
        }
        let trust = self.trust();
        let chance = |v: &echo::Vote| (echo::chance(v) as f64 * trust).min(1.0);
        let ch = &ch[..ch.len().min(most).min(self.reach())];
        if ch.first().is_none_or(|v| chance(v) < COPY_FIRST as f64) {
            return 0;
        }
        let unit = if self.n_copy > 0 { self.unit_copy } else { self.unit };
        // (the guesses past the first token as many as the copy steps have yielded: a text whose long matches break off - code
        // or chat repeating a few names - costs its long passes once or twice, not every time)
        let yld = self.yield_();
        let (mut best, mut bk, mut reach, mut kept) = (0.0f64, 0usize, 1.0f64, 1.0f64);
        for (i, v) in ch.iter().enumerate() {
            reach *= chance(v);
            kept += reach;
            let rate = (1.0 + (kept - 1.0) * yld) / (shape(i + 2) * unit);
            if rate > best {
                best = rate;
                bk = i + 1;
            }
        }
        let other = self.base_tok / (self.base_ms + if drafts { self.draft_ms } else { 0.0 });
        let proven = trust >= 0.95 && self.right >= COPY_PROVEN && self.n_copy > 0 && yld >= YIELD_PROVEN;
        let margin = if proven { COPY_MARGIN_PROVEN } else { COPY_MARGIN };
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
            p.note(false, 1, 1, 16.0);
        }
        p
    }

    #[test]
    fn the_shape_runs_through_its_points_and_on_past_them() {
        assert_eq!(shape(1), 1.0);
        assert_eq!(shape(0), 1.0);
        for (t, f) in SHAPE_PTS {
            assert!((shape(t) - f).abs() < 1e-12);
        }
        assert!(shape(5) > shape(4) && shape(5) < shape(8));
        let (a, b) = (SHAPE_PTS[SHAPE_PTS.len() - 2], SHAPE_PTS[SHAPE_PTS.len() - 1]);
        assert!((shape(b.0 + 8) - (b.1 + (b.1 - a.1) * 8.0 / (b.0 - a.0) as f64)).abs() < 1e-12);
    }

    #[test]
    fn nothing_is_copied_before_the_other_path_is_measured() {
        assert_eq!(Plan::default().cut(&[vote(1, 32); 31], 31, false), 0);
    }

    #[test]
    fn a_sure_long_chain_is_cut_at_a_groups_end_and_a_weak_one_is_not_copied() {
        let mut p = measured();
        p.right = 100.0;
        p.claimed = 100.0;
        p.earned = 200.0;
        // (a row past a group of 8 reads the dense products again: a sure chain ends with a group)
        let k = p.cut(&[vote(1, 32); 31], 31, false);
        assert!(k >= 15 && (k + 1).is_multiple_of(8), "{k}");
        assert_eq!(p.cut(&[vote(1, 32); 8], 8, false), 7);
        assert_eq!(p.cut(&[vote(1, 2); 31], 31, false), 0);
        assert_eq!(p.cut(&[vote(1, 32); 31], 5, false), 5);
    }

    #[test]
    fn a_first_chain_is_short_and_a_failing_record_stops_copies() {
        let mut p = measured();
        assert!(p.cut(&[vote(1, 32); 31], 31, false) <= COPY_RAMP);
        p.claimed = 30.0;
        p.right = 3.0;
        assert_eq!(p.cut(&[vote(1, 32); 31], 31, false), 0);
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
    fn the_mtp_steps_drafts_count_against_them() {
        // MTP 3-row steps keeping all 3 tokens: a sure 2-guess copy (3 tokens in a 3-row pass as well) does not beat them by
        // the margin - unless their draft passes count
        let mut p = Plan::default();
        p.note(false, 3, 3, shape(3) * 10.0);
        p.right = 40.0;
        p.claimed = 40.0;
        p.n_copy = 1;
        p.unit_copy = 10.0;
        let ch = [vote(1, 32); 2];
        assert_eq!(p.cut(&ch, 2, true), 0);
        p.note_draft(10.0);
        assert_eq!(p.cut(&ch, 2, true), 2);
        assert_eq!(p.cut(&ch, 2, false), 0);
    }

    #[test]
    fn a_chain_that_broke_off_starts_short_and_grows_back() {
        let mut p = measured();
        p.right = 100.0;
        p.claimed = 100.0;
        // a conversation's first chain: COPY_RAMP guesses
        assert_eq!(p.reach(), COPY_RAMP);
        // the echo right 20 times in a row: 40 guesses more
        let ch = [vote(1, 32); 31];
        let toks: Vec<u32> = vec![1; 20];
        for t in toks.chunks(4) {
            p.record(&ch[..t.len()], t);
        }
        assert_eq!(p.reach(), COPY_RAMP + 40);
        assert!(p.cut(&ch, 31, false) >= 15);
        // a copy step that kept 2 of its 15 guesses: the next chains at most 3 + 2 x 2 guesses
        p.record(&ch[..15], &[1, 1, 9]);
        assert_eq!(p.reach(), COPY_RAMP + 4);
        assert!(p.cut(&ch, 31, false) <= 7);
        // three guesses right since: six more
        p.record(&ch[..3], &[1, 1, 1]);
        assert_eq!(p.reach(), COPY_RAMP + 10);
        // a plain step whose guess was wrong: back to the start
        p.record(&ch[..1], &[9]);
        assert_eq!(p.reach(), COPY_RAMP);
    }

    #[test]
    fn copy_steps_that_yield_less_than_expected_make_long_chains_dear() {
        let mut p = measured();
        p.right = 100.0;
        p.claimed = 100.0;
        p.earned = 200.0;
        p.note(true, 16, 16, shape(16) * 16.0);
        let ch = [vote(1, 32); 31];
        let before = p.cut(&ch, 31, false);
        assert!(before >= 15);
        // long chains that kept a quarter of what was expected (the ramp left alone: only the yield is tested)
        for _ in 0..6 {
            p.note_copy(16.0, 4);
        }
        assert!(p.yield_() < 0.4);
        assert!(p.cut(&ch, 31, false) < before);
    }

    #[test]
    fn a_conversations_first_copy_step_clears_the_full_margin() {
        // a proven echo: some strength of the other path lets a measured copy step through (the 1.15 margin) but not the
        // conversation's first (1.4), and a yield under YIELD_PROVEN takes the smaller margin away again
        let ch = [vote(1, 32); 7];
        let at = |n_copy: u32, got: f64, base_tok: f64| {
            let mut p = measured();
            p.right = 100.0;
            p.claimed = 100.0;
            p.earned = 200.0;
            p.base_tok = base_tok;
            if n_copy > 0 {
                p.n_copy = n_copy;
                p.unit_copy = p.unit;
                p.expected = 20.0;
                p.got = got;
            }
            p.cut(&ch, 7, false)
        };
        let between = (1..400).map(|i| 1.0 + i as f64 * 0.01).find(|&b| at(1, 20.0, b) > 0 && at(0, 0.0, b) == 0);
        let b = between.expect("a strength between the margins");
        assert_eq!(at(1, 8.0, b), 0);
    }

    #[test]
    fn a_slow_copy_step_makes_copies_less_likely() {
        let mut p = measured();
        p.right = 40.0;
        p.claimed = 40.0;
        p.note(true, 8, 8, 6.0 * shape(8) * 16.0);
        assert_eq!(p.cut(&[vote(1, 32); 31], 31, false), 0);
    }
}
