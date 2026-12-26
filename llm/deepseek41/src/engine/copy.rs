//! Copy drafts (NS_DS41_ECHO): the conversation's own text as drafts (`crate::echo`), verified as the towers' are - one pass
//! of the pending token and the guesses, each kept exactly when the token drawn for its row is the guess (greedy: the
//! argmax; a temperature: the sampler's own draw), the pass rolled back to the rows kept. A verify row is a one-token pass's
//! row (NS_DS41_ROW_EXACT), so the text is plain decoding's.
//!
//! The planner (`Ds41::plan_copy`), per step: the echo's chain cut where the tokens it is expected to keep a millisecond are
//! most - each guess's chance by its match (`echo::chance`) scaled by the echo's record in this conversation, a pass's time
//! the measured shape (COPY_SHAPE, a one-row pass = 1) times this conversation's measured one-row time - against the other
//! path's measured rate (plain decode, or the towers' steps on the -draft card). A copy pass's rows each bring their own
//! routed experts (VRAM, pinned host memory or the drive), so a row costs most of a token here: only long, sure chains pay.

use super::{Decoder, Ds41, Session, MAX_VERIFY};
use crate::echo;

/// a copy pass's time against a one-row pass, by rows (B65 + B70, the exact card, the 900-token edit's copy steps at fixed
/// 2 / 4 / 8 rows, medians 86 / 156 / 288 ms against 62 ms a one-row step: docs/ports/deepseek41-1214.md, copy drafts); past the
/// table, the last step's slope. Each row brings its own routed experts: ~0.55 of a one-row pass a row
pub const COPY_SHAPE: [f64; MAX_VERIFY + 1] = [0.0, 1.0, 1.45, 2.0, 2.55, 3.1, 3.65, 4.2, 4.75];
/// the towers' draft pass against a one-row pass (the -draft card's drafter step costs its verify pass and this)
const TOWER_UNITS: f64 = 0.25;
/// the running means' weight for a new step
const EMA: f64 = 0.15;
/// a copy chain is verified instead of the other path when it is expected to keep this much more a millisecond (a copy
/// pass's rows cost most of a token each, and an early one brings cold experts: a conversation's first copies need a
/// clear win - a short repeated phrase is not a copy)
const COPY_MARGIN: f64 = 1.4;
/// the margin once the echo has been right COPY_PROVEN times in the conversation and as often as it claimed (a copy in
/// progress)
const COPY_MARGIN_PROVEN: f64 = 1.15;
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
    /// the other path's steps (plain or the towers'): tokens a step, the verify pass's ms, the towers' draft ms (0: none)
    pub base_tok: f64,
    pub base_ms: f64,
    pub draft_ms: f64,
    /// a one-row pass's ms, from the other path's steps (their verify ms over the shape)
    pub unit: f64,
    /// the same from copy steps (their ms over the shape), and how many were measured
    pub unit_copy: f64,
    pub n_copy: u32,
    /// the echo's record: the chances claimed for the guesses that were tested, and how many were right
    pub claimed: f64,
    pub right: f64,
}

/// The kinds of step the planner measures
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Plain,
    Towers,
    Copy,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Plain => "plain",
            Kind::Towers => "towers",
            Kind::Copy => "copy",
        }
    }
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

    /// A step measured: its kind, the rows of its verify pass, the tokens it committed, the verify pass's ms; the towers'
    /// draft ms after it (the -draft card's next drafts) separately
    pub fn note(&mut self, kind: Kind, rows: usize, kept: usize, ms: f64) {
        match kind {
            Kind::Copy => {
                self.unit_copy = ema(self.unit_copy, ms / shape(rows));
                self.n_copy += 1;
            }
            _ => {
                self.base_tok = ema(self.base_tok, kept as f64);
                self.base_ms = ema(self.base_ms, ms);
                self.unit = ema(self.unit, ms / shape(rows));
            }
        }
    }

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

    /// The cut of the echo's chain `ch` to verify (its number of guesses; 0: the other path), `most` guesses at most.
    /// Before any step of the other path is measured, a step of it is taken (the planner has nothing to compare with).
    pub fn cut(&self, ch: &[echo::Vote], most: usize, towers: bool) -> usize {
        if self.base_ms <= 0.0 || self.unit <= 0.0 {
            return 0;
        }
        let trust = self.trust();
        let chance = |v: &echo::Vote| (echo::chance(v) as f64 * trust).min(1.0);
        let ch = &ch[..ch.len().min(most).min(COPY_RAMP + 2 * self.right as usize)];
        if ch.first().is_none_or(|v| chance(v) < COPY_FIRST as f64) {
            return 0;
        }
        // a copy pass's one-row time: its own measured once there is one, else the other path's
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
        // the other path: its tokens a step over its verify pass and the towers' draft
        let other = self.base_tok / (self.base_ms + if towers { self.draft_ms.max(TOWER_UNITS * self.unit) } else { 0.0 });
        let margin = if trust >= 0.95 && self.right >= COPY_PROVEN { COPY_MARGIN_PROVEN } else { COPY_MARGIN };
        if bk > 0 && best > margin * other { bk } else { 0 }
    }
}

impl Ds41<'_> {
    /// The copy chain for the next step of `dec` (None: the towers' drafts or plain decode), its votes kept for the record
    pub(super) fn plan_copy(&self, sess: &Session, dec: &mut Decoder) -> Option<Vec<u32>> {
        dec.chain.clear();
        if self.echo_rows < 2 || self.in_stop.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let ec = dec.echo.as_ref()?;
        let room = sess.max_ctx.saturating_sub(sess.pos + 1);
        let depth = (self.echo_rows - 1).min(room);
        if depth == 0 {
            return None;
        }
        // (an image's positions are never guessed: a chain stops before one)
        let mut ch = ec.chain(depth);
        if let Some(i) = ch.iter().position(|v| crate::vision::is_image(v.tok)) {
            ch.truncate(i);
        }
        // NS_DS41_ECHO_FIX=N: every chain of at least N - 1 guesses verified at N rows (a timing aid)
        let k = match self.echo_fix {
            Some(fix) => if ch.len() + 1 >= fix { fix - 1 } else { 0 },
            None => dec.plan.cut(&ch, depth, dec.mtp),
        };
        let pick = (k > 0).then(|| ch[..k].iter().map(|v| v.tok).collect());
        dec.chain = ch;
        pick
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
            p.note(Kind::Plain, 1, 1, 50.0);
        }
        p
    }

    #[test]
    fn nothing_is_copied_before_the_other_path_is_measured() {
        let p = Plan::default();
        assert_eq!(p.cut(&[vote(1, 32); 7], 7, false), 0);
    }

    #[test]
    fn a_sure_long_chain_is_copied_and_a_weak_one_is_not() {
        let mut p = measured();
        // a proven echo: a long sure chain goes whole
        p.right = 40.0;
        p.claimed = 40.0;
        assert_eq!(p.cut(&[vote(1, 32); 7], 7, false), 7);
        // a two-token match is a guess, not a copy
        assert_eq!(p.cut(&[vote(1, 2); 7], 7, false), 0);
        // the chain is cut at `most`
        assert_eq!(p.cut(&[vote(1, 32); 7], 3, false), 3);
    }

    #[test]
    fn a_first_chain_is_short_and_grows_with_the_echos_record() {
        let mut p = measured();
        assert!(p.cut(&[vote(1, 32); 7], 7, false) <= COPY_RAMP);
        p.right = 2.0;
        p.claimed = 2.0;
        assert!(p.cut(&[vote(1, 32); 7], 7, false) <= COPY_RAMP + 4);
    }

    #[test]
    fn a_failing_record_stops_copies() {
        let mut p = measured();
        p.claimed = 30.0;
        p.right = 3.0;
        assert_eq!(p.cut(&[vote(1, 32); 7], 7, false), 0);
    }

    #[test]
    fn the_record_counts_likely_guesses_while_they_agree() {
        let mut p = Plan::default();
        p.record(&[vote(5, 32), vote(6, 32), vote(7, 32)], &[5, 6, 9]);
        assert_eq!(p.right, 2.0);
        assert!((p.claimed - 3.0 * echo::chance(&vote(0, 32)) as f64).abs() < 1e-6);
        // an unlikely first guess is not counted
        let mut q = Plan::default();
        q.record(&[vote(5, 2)], &[5]);
        assert_eq!((q.claimed, q.right), (0.0, 0.0));
    }

    #[test]
    fn copy_steps_set_their_own_unit() {
        let mut p = measured();
        assert_eq!(p.unit, 50.0);
        p.note(Kind::Copy, 8, 8, 2.0 * shape(8) * 50.0);
        assert_eq!(p.n_copy, 1);
        assert!((p.unit_copy - 100.0).abs() < 1e-9);
        // a slow copy step makes copies less likely: the same proven chain against the same plain rate
        p.right = 40.0;
        p.claimed = 40.0;
        assert_eq!(p.cut(&[vote(1, 32); 7], 7, false), 0);
    }

    #[test]
    fn the_shape_grows_past_its_table() {
        assert_eq!(shape(1), 1.0);
        assert!(shape(MAX_VERIFY + 2) > shape(MAX_VERIFY));
    }
}
