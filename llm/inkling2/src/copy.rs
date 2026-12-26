//! Copy drafts' planner (NS_INK2_ECHO): per step, the echo's chain (`crate::echo`) cut where the tokens it is expected to keep a
//! millisecond are most - each guess's chance by its match (`echo::chance`) scaled by the echo's record in this conversation,
//! a pass's time the measured shape (`shape`, a one-row pass = 1) times this conversation's measured one-row time - against
//! the other path's measured rate (the DSpark drafter's steps with their drafter passes, or plain decode). The deepseek41 /
//! minimaxm3 engines' planner, with this engine's shape: a decode pass of up to MAXV (16) rows reads the dense products once
//! and each row its own experts (48 layer applications a token), so a row costs a part of a pass and long sure chains pay.

use crate::echo;

/// a copy pass's time against a one-row pass at its rows (B70, UD-Q4_K_XL, the whole edit's copy steps at fixed 2 / 4 / 8 / 12
/// / 16 rows, medians against a 15.39 ms one-row step: docs/ports/inkling2.md "Copy drafts"); between the points linear,
/// past the last its slope. A row past the first ~0.24 of a pass (the B65's ~0.33: its copy steps' own time corrects the
/// scale once measured)
pub const SHAPE_PTS: [(usize, f64); 6] = [(1, 1.0), (2, 1.39), (4, 1.93), (8, 2.89), (12, 3.79), (16, 4.65)];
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
/// the step-time fit's weight for a new step: a + b (rows - 1) over the conversation's steps (every row of a pass reads the whole
/// context in the full-attention layers, so a row costs more as the context grows: ~0.24 of a pass at 1K, far more at 60K)
const LIN_EMA: f64 = 0.1;
/// the fit is read once its steps' rows vary this much (the variance of rows - 1)
const LIN_VAR: f64 = 0.5;
/// past this share of a pass a row costs (the fit's b / a: ~0.24 at 1K, ~0.33 at 11K, ~0.48 at 60K on the B70) every margin grows
/// by ROW_DEAR times the excess: a chain that breaks off wastes its rows, and there a row is half a pass
const ROW_SHARE: f64 = 0.3;
const ROW_DEAR: f64 = 2.0;

/// A conversation's planner measurements
#[derive(Clone, Copy, Debug, Default)]
pub struct Plan {
    /// the other path's steps (plain, or the drafter's): tokens a step, the verify pass's ms, the draft passes' ms after it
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
    /// the step-time fit's running sums (weight, x, y, x x, x y; x = rows - 1, y = ms) over every step, copy or not
    pub lin: [f64; 5],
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
        let x = rows.saturating_sub(1) as f64;
        for (s, v) in self.lin.iter_mut().zip([1.0, x, ms, x * x, x * ms]) {
            *s = *s * (1.0 - LIN_EMA) + v;
        }
    }

    /// A pass of `t` rows' expected ms: the shape times the one-row time (the copy steps' own once measured), or the
    /// conversation's steps fitted as a + b (rows - 1) when that is dearer (a long context: each row's attention)
    pub fn pass_ms(&self, t: usize) -> f64 {
        let unit = if self.n_copy > 0 { self.unit_copy } else { self.unit };
        let by_shape = shape(t) * unit;
        match self.fit() {
            Some((a, b)) => by_shape.max(a + b * t.saturating_sub(1) as f64),
            None => by_shape,
        }
    }

    /// The conversation's steps fitted as ms = a + b (rows - 1), once their rows vary enough
    pub fn fit(&self) -> Option<(f64, f64)> {
        let [w, sx, sy, sxx, sxy] = self.lin;
        if w <= 0.0 {
            return None;
        }
        let (mx, my) = (sx / w, sy / w);
        let var = sxx / w - mx * mx;
        if var < LIN_VAR {
            return None;
        }
        let b = (sxy / w - mx * my) / var;
        Some((my - b * mx, b))
    }

    /// The drafter's pass after a step (its drafts for the next one), ms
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
    /// the other path's steps run the drafter after them. Before any step of the other path is measured, a step of it is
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
        // (the guesses past the first token as many as the copy steps have yielded: a text whose long matches break off - code
        // or chat repeating a few names - costs its long passes once or twice, not every time)
        let yld = self.yield_();
        let (mut best, mut bk, mut reach, mut kept) = (0.0f64, 0usize, 1.0f64, 1.0f64);
        for (i, v) in ch.iter().enumerate() {
            reach *= chance(v);
            kept += reach;
            let rate = (1.0 + (kept - 1.0) * yld) / self.pass_ms(i + 2);
            if rate > best {
                best = rate;
                bk = i + 1;
            }
        }
        let other = self.base_tok / (self.base_ms + if drafts { self.draft_ms } else { 0.0 });
        let proven = trust >= 0.95 && self.right >= COPY_PROVEN && self.n_copy > 0 && yld >= YIELD_PROVEN;
        let dear = self.fit().filter(|(a, _)| *a > 0.0).map_or(0.0, |(a, b)| (b / a - ROW_SHARE).max(0.0));
        let margin = if proven { COPY_MARGIN_PROVEN } else { COPY_MARGIN } * (1.0 + ROW_DEAR * dear);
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
            p.note(false, 1, 1, 14.0);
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
        assert_eq!(Plan::default().cut(&[vote(1, 32); 15], 15, false), 0);
    }

    #[test]
    fn a_sure_long_chain_is_copied_whole_and_a_weak_one_is_not() {
        let mut p = measured();
        p.right = 100.0;
        p.claimed = 100.0;
        p.earned = 200.0;
        assert_eq!(p.cut(&[vote(1, 32); 15], 15, false), 15);
        assert_eq!(p.cut(&[vote(1, 2); 15], 15, false), 0);
        assert_eq!(p.cut(&[vote(1, 32); 15], 7, false), 7);
    }

    #[test]
    fn a_first_chain_is_short_and_a_failing_record_stops_copies() {
        let mut p = measured();
        assert!(p.cut(&[vote(1, 32); 15], 15, false) <= COPY_RAMP);
        p.claimed = 30.0;
        p.right = 3.0;
        assert_eq!(p.cut(&[vote(1, 32); 15], 15, false), 0);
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
    fn the_drafter_steps_drafts_count_against_them() {
        // drafter 3-row steps keeping all 3 tokens: a sure 2-guess copy (3 tokens in a 3-row pass as well) does not beat them by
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
        // the echo right 12 times in a row: 24 guesses more
        let ch = [vote(1, 32); 15];
        let toks: Vec<u32> = vec![1; 12];
        for t in toks.chunks(4) {
            p.record(&ch[..t.len()], t);
        }
        assert_eq!(p.reach(), COPY_RAMP + 24);
        assert_eq!(p.cut(&ch, 15, false), 15);
        // a copy step that kept 2 of its 15 guesses: the next chains at most 3 + 2 x 2 guesses
        p.record(&ch, &[1, 1, 9]);
        assert_eq!(p.reach(), COPY_RAMP + 4);
        assert!(p.cut(&ch, 15, false) <= 7);
        // a plain step whose guess was wrong: back to the start
        p.record(&ch[..1], &[9]);
        assert_eq!(p.reach(), COPY_RAMP);
    }

    #[test]
    fn copy_steps_that_yield_less_than_expected_lose_to_the_drafter() {
        // the drafter's steps: 2 tokens a one-row pass's time
        let mut p = measured();
        p.base_tok = 2.0;
        p.right = 100.0;
        p.claimed = 100.0;
        p.earned = 200.0;
        p.note(true, 16, 16, shape(16) * 14.0);
        let ch = [vote(1, 32); 15];
        assert_eq!(p.cut(&ch, 15, false), 15);
        // long chains that kept a quarter of what was expected (the ramp left alone: only the yield is tested)
        for _ in 0..6 {
            p.note_copy(16.0, 4);
        }
        assert!(p.yield_() < 0.4);
        assert_eq!(p.cut(&ch, 15, false), 0);
    }

    #[test]
    fn at_a_long_context_a_pass_costs_the_steps_fit() {
        // the drafter's steps of 1..6 rows at a short context (as the shape: 14 ms a pass, a row 0.24 of it) and at a long one
        // (27 ms, a row 0.6 of it): a 16-row pass is the shape's at the first, the fit's - dearer - at the second
        let run = |one: f64, row: f64| {
            let mut p = Plan::default();
            for i in 0..30 {
                let r = 1 + i % 6;
                p.note(false, r, r.min(3), one + row * (r - 1) as f64);
            }
            p
        };
        let short = run(14.0, 14.0 * 0.24);
        assert!((short.pass_ms(16) - shape(16) * short.unit).abs() < 0.2 * short.pass_ms(16));
        let long = run(27.0, 27.0 * 0.6);
        assert!(long.pass_ms(16) > 1.2 * shape(16) * long.unit);
        assert!((long.pass_ms(16) - (27.0 + 15.0 * 27.0 * 0.6)).abs() < 1.0);
        // too few kinds of steps: the shape
        let mut one = Plan::default();
        for _ in 0..10 {
            one.note(false, 1, 1, 20.0);
        }
        assert_eq!(one.pass_ms(8), shape(8) * 20.0);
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
    fn where_a_row_costs_half_a_pass_the_margin_grows() {
        // the drafter's steps keeping 2.5 tokens: 27 ms a pass and 16 ms a row (60K) against 15 ms and 3.6 a row (1K); a chain of
        // 6-11-token matches (each right ~0.9 of the time) is copied at the short context, not at the long one
        let ch = [echo::Vote { tok: 1, share: 1.0, len: 8, count: 1 }; 8];
        let run = |one: f64, row: f64| {
            let mut p = Plan::default();
            for i in 0..30 {
                let r = 1 + i % 6;
                p.note(false, r, 3, one + row * (r - 1) as f64);
            }
            p.base_tok = 2.5;
            p.right = 100.0;
            p.claimed = 100.0;
            p.earned = 200.0;
            p
        };
        let short = run(15.0, 3.6);
        let long = run(27.0, 16.0);
        assert!(short.cut(&ch, 8, true) > 0);
        assert_eq!(long.cut(&ch, 8, true), 0);
    }

    #[test]
    fn a_slow_copy_step_makes_copies_less_likely() {
        let mut p = measured();
        p.right = 40.0;
        p.claimed = 40.0;
        p.note(true, 8, 8, 6.0 * shape(8) * 14.0);
        assert_eq!(p.cut(&[vote(1, 32); 15], 15, false), 0);
    }
}
