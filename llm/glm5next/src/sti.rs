//! The engine's side of the expert stand-ins (`crate::standin`, NS_GLM_STANDIN; nothing of it runs when unset), and the
//! plain baseline they are judged against: leaving a cold expert out.
//!
//! GLM-5.3's routed experts live in VRAM slots and pinned host memory (the IQ2 file's ~90 GiB and the REAP file's ~67 GiB do
//! not fit two 32 GB cards); a decode pass that routes to a host-slot expert copies it up first (`Part::ensure`). Under the
//! switch, a decode pass (up to 8 rows; not the MTP block's layer) treats an expert held only in host memory (or the file)
//! whose share of every row's routing weight is under the bar as cold: it is not fetched, and
//!   NS_GLM_STANDIN=zero  - it is left out (its weight's part of the routed sum is lost: cold skip, as deepseek41's -fast card);
//!                          copy drafts stay on (off with a FILE)
//!   NS_GLM_STANDIN=FILE  - its rank-k sketch from FILE (`nextsycl llm standins-fit --engine glm5next`) is added in its place
//! Sub-switches:
//!   NS_GLM_STANDIN_SKIP (default 0.2): the share bar (the share: the expert's weight over its row's routing weights' sum)
//!   NS_GLM_STANDIN_PRIO=1: the share is w^2 * left normalized over the row's experts (with a FILE)
//!   NS_GLM_STANDIN_PUFF (default 1): the stand-ins' scale
//!   NS_GLM_STANDIN_MAX_LEFT (default 1): a sketch whose held-out `left` is this or more is not used (the expert left out)
//!   NS_GLM_STANDIN_RANKS: the file's first K ranks only
//!   NS_GLM_STANDIN_AHEAD_BAR (default 0.75): decode's prefetch of the next layer's guessed experts skips a guess whose share
//!     is under bar x the share bar (it would be cold-handled, not fetched)
//! The mechanism is LocalMaxxer's DeepSeek "Turbo" (MIT); the code is a copy of deepseek41's (engine/sti.rs), cut to GLM's
//! two tiers (no anchors, no warm reads: a host-slot expert is always one copy away).

use std::sync::atomic::{AtomicU64, Ordering};

use crate::standin::{self, Rule, Standins, Where};

/// rows stood in, experts left out, host time
pub static STOOD: AtomicU64 = AtomicU64::new(0);
pub static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
pub static STI_NS: AtomicU64 = AtomicU64::new(0);
/// prefetch guesses skipped as cold
pub static AHEAD_SKIPPED: AtomicU64 = AtomicU64::new(0);

pub struct Sti {
    /// None: NS_GLM_STANDIN=zero (cold experts left out)
    pub st: Option<Standins>,
    pub rule: Rule,
    pub puff: f32,
    pub max_left: f32,
    pub ahead_bar: f32,
}

fn envf(k: &str) -> Option<f32> {
    std::env::var(k).ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite())
}

impl Sti {
    /// NS_GLM_STANDIN for a model of `layers` x `experts` x `dim` (None: unset)
    pub fn from_env(layers: usize, experts: usize, dim: usize) -> Result<Option<Sti>, String> {
        let Some(v) = std::env::var_os("NS_GLM_STANDIN").filter(|v| !v.is_empty()) else { return Ok(None) };
        let ranks = std::env::var("NS_GLM_STANDIN_RANKS").ok().and_then(|v| v.trim().parse().ok());
        let st = if v == "zero" { None } else { Some(Standins::load(std::path::Path::new(&v), layers, experts, dim, ranks)?) };
        let thr = envf("NS_GLM_STANDIN_SKIP").unwrap_or(0.2).clamp(0.0, 2.0);
        let prio = st.is_some() && std::env::var("NS_GLM_STANDIN_PRIO").is_ok_and(|v| v.trim() != "0");
        // host-slot experts and file ones alike are cold here: one bar for both
        let rule = Rule { thr, max_tokens: usize::MAX, keep: thr, prio, anchors: false, reading_is_file: true };
        Ok(Some(Sti { st, rule, puff: envf("NS_GLM_STANDIN_PUFF").unwrap_or(1.0).clamp(0.0, 4.0), max_left: envf("NS_GLM_STANDIN_MAX_LEFT").unwrap_or(1.0).clamp(0.0, 4.0),
                      ahead_bar: envf("NS_GLM_STANDIN_AHEAD_BAR").unwrap_or(0.75).clamp(0.0, 4.0) }))
    }

    pub fn describe(&self) -> String {
        match &self.st {
            None => format!("NS_GLM_STANDIN=zero: decode leaves out a host-memory expert under {} of its rows' routing weight (no copy up); prefetch bar {}",
                            self.rule.thr, self.ahead_bar),
            Some(s) => format!("NS_GLM_STANDIN: {} x {} expert stand-ins at rank {} of {} ({:.0} MiB in host memory{}); a host-memory expert under {} of its rows' routing weight \
                                runs as its sketch (priority {}, puff {}, sketches used under left {}); prefetch bar {}",
                               s.header.layers, s.header.experts, s.ranks, s.header.rank, s.bytes() as f64 / (1u64 << 20) as f64,
                               if s.header.tag.is_empty() { String::new() } else { format!(", {}", s.header.tag) }, self.rule.thr,
                               if self.rule.prio { "w^2 left" } else { "w" }, self.puff, self.max_left, self.ahead_bar),
        }
    }

    /// (stood in, left out) for a decode pass's routed experts: `exids` the lists' experts, `lists` their (row, weight) pairs,
    /// `wheres` their places. None is taken when all would be.
    pub fn choose(&self, l: usize, exids: &[u64], lists: &[Vec<(i32, f32)>], wheres: &[Where]) -> (Vec<bool>, Vec<bool>) {
        let left: Vec<f32> = exids.iter().map(|e| self.st.as_ref().map_or(1.0, |s| s.left(l, *e as usize))).collect();
        let rows = lists.iter().flat_map(|v| v.iter().map(|p| p.0 as usize + 1)).max().unwrap_or(0);
        let mut tot = vec![0f32; rows];
        for (k, list) in lists.iter().enumerate() {
            for (ti, w) in list {
                tot[*ti as usize] += if self.rule.prio { w * w * left[k] } else { *w };
            }
        }
        let share_of = |k: usize, i: usize| -> f32 {
            let (ti, w) = lists[k][i];
            let v = if self.rule.prio { w * w * left[k] } else { w };
            v / tot[ti as usize].max(1e-30)
        };
        let out = standin::decide(&self.rule, lists, wheres, share_of, |_| false, |_| false);
        let zero: Vec<bool> = out.iter().zip(&left).map(|(o, lf)| *o && (self.st.is_none() || *lf >= self.max_left)).collect();
        let stood: Vec<bool> = out.iter().zip(&zero).map(|(o, z)| *o && !*z).collect();
        LEFT_OUT.fetch_add(zero.iter().filter(|z| **z).count() as u64, Ordering::Relaxed);
        STOOD.fetch_add(lists.iter().zip(&stood).filter(|(_, s)| **s).map(|(v, _)| v.len() as u64).sum(), Ordering::Relaxed);
        (stood, zero)
    }

    /// The stood-in experts' sum per row (t rows of `d`): each pair's weight x puff x its expert's sketch of the row's input x
    #[allow(clippy::too_many_arguments)]
    pub fn sum(&self, l: usize, x: &[f32], t: usize, d: usize, exids: &[u64], lists: &[Vec<(i32, f32)>], stood: &[bool]) -> Vec<f32> {
        let mut y = vec![0f32; t * d];
        let Some(s) = &self.st else { return y };
        for (k, list) in lists.iter().enumerate().filter(|(k, _)| stood[*k]) {
            for (ti, w) in list {
                let ti = *ti as usize;
                if ti < t && (ti + 1) * d <= x.len() {
                    s.add(l, exids[k] as usize, &x[ti * d..(ti + 1) * d], w * self.puff, &mut y[ti * d..(ti + 1) * d]);
                }
            }
        }
        y
    }
}

/// NS_GLM_STI_CAPTURE=DIR: every exact decode / prompt layer pass's FFN inputs, routing and routed expert rows appended to DIR
pub fn capture_from_env() -> Result<Option<standin::Capture>, String> {
    match std::env::var_os("NS_GLM_STI_CAPTURE").filter(|v| !v.is_empty()) {
        Some(d) => standin::Capture::open(std::path::Path::new(&d)).map(Some),
        None => Ok(None),
    }
}

pub fn report() -> String {
    let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
    format!("[stand-ins (NS_GLM_STANDIN): {} rows stood in, {} experts left out, {} prefetch guesses skipped as cold; host {:.2} s]",
            ld(&STOOD), ld(&LEFT_OUT), ld(&AHEAD_SKIPPED), ld(&STI_NS) as f64 * 1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::standin::{Header, Record};

    fn sti(file: bool, max_left: f32) -> Sti {
        let d = 32;
        let st = file.then(|| {
            let h = Header { layers: 1, experts: 3, dim: d, rank: 1, first_layer: 0, ffn: 0, tag: String::new(), note: String::new() };
            let recs: Vec<Record> = (0..3).map(|e| {
                let mut r = Record::zero(1, d);
                r.m = vec![1; d];
                r.m_scale = 0.5;
                r.left = vec![if e == 1 { 1.2 } else { 0.5 }; 2];
                r.full = 1.0;
                r
            }).collect();
            Standins::from_records(h, &recs)
        });
        Sti { st, rule: Rule { thr: 0.3, max_tokens: usize::MAX, keep: 0.3, prio: false, anchors: false, reading_is_file: true }, puff: 1.0, max_left, ahead_bar: 0.75 }
    }

    #[test]
    fn host_experts_under_the_bar_are_taken_by_their_rows_share() {
        // one row, experts 0, 1, 2 with weights 2.0, 0.5, 0.5 (shares 0.67, 0.17, 0.17); 0 in VRAM, 1 and 2 in host memory
        let lists = vec![vec![(0, 2.0f32)], vec![(0, 0.5)], vec![(0, 0.5)]];
        let wh = [Where::Vram, Where::Host, Where::Host];
        // zero mode: both left out
        assert_eq!(sti(false, 1.0).choose(0, &[0, 1, 2], &lists, &wh), (vec![false; 3], vec![false, true, true]));
        // with a file: stood in, but expert 1's sketch (left 1.2) is over the bar: left out
        assert_eq!(sti(true, 1.0).choose(0, &[0, 1, 2], &lists, &wh), (vec![false, false, true], vec![false, true, false]));
        // an expert in VRAM is never taken; a host one over the bar neither
        let lists = vec![vec![(0, 1.0f32)], vec![(0, 1.0)]];
        assert_eq!(sti(false, 1.0).choose(0, &[0, 1], &lists, &[Where::Vram, Where::Host]), (vec![false; 2], vec![false; 2]));
    }

    #[test]
    fn the_sum_is_the_weighted_sketches() {
        let s = sti(true, 1.0);
        let lists = vec![vec![(0, 2.0f32)], vec![(0, 0.5), (1, 0.25)]];
        let x = vec![0f32; 64];
        let y = s.sum(0, &x, 2, 32, &[0, 2], &lists, &[false, true]);
        // row 0: 0.5 x (0.5 m), row 1: 0.25 x (0.5 m)
        assert!((y[3] - 0.25).abs() < 1e-6 && (y[32 + 3] - 0.125).abs() < 1e-6);
    }
}
