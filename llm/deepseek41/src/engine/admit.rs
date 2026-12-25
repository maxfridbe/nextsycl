//! Bounded admission (speed round 10): a prompt read while another session decodes stops between two layers once the
//! server says it is due, the other session's decode steps run, and the prompt's pass goes on with its next layer.
//!
//! The prompt's numbers are its solo numbers: its chunks are the same (`chunked` at the engine's chunk), each pass's layers
//! run the same kernels on the same rows; only the time between two layers changes. A prompt of more than one chunk runs
//! its chunks one after the other instead of pipelined over the two parts (the same result: each part keeps the chunks'
//! order, `feed_pipelined`). What a decode step between two layers would overwrite of the prompt's pass is put aside
//! first: every part's index picks (`sel`) and candidate blocks (`cand`, the second part's copied over at the mirror
//! layer) - the pass's own buffers (its streams ring, workspaces) are its own allocations, the arena is reset at each
//! layer anyway, and the prompt's expert reads ahead (`pre_reads`, `pre2`, the pinned prompt slots) are not touched by
//! decode (decode's swaps are awaited by `locate` before a prompt product reads a slot). The cards are drained before the
//! steps (no prompt kernel still reads a slot decode may swap) and the server holds the big arena meanwhile
//! (`hold_arena`: decode lends nothing back while a prompt is read).

use nextsycl_core::{DevBuf, Result};
use nextsycl_llm::Tap;

use super::{chunked, prefill_chunk, Ds41, Session};
use super::pair::PairFacts;

/// A prompt pass's stops: `due()` asked between two layers (and two parts, two chunks); true: `between()` runs there.
pub struct Yielder<'a> {
    due: &'a dyn Fn() -> bool,
    between: &'a mut dyn FnMut() -> Result<()>,
    /// each part's (picks, blocks) put aside, allocated at the first stop
    stash: Vec<(DevBuf, DevBuf)>,
    /// the stops made
    pub stops: usize,
}

impl<'a> Yielder<'a> {
    pub fn new(due: &'a dyn Fn() -> bool, between: &'a mut dyn FnMut() -> Result<()>) -> Yielder<'a> {
        Yielder { due, between, stash: Vec::new(), stops: 0 }
    }
}

/// Why prompt passes cannot stop between layers (None: they can). The pair rounds' exact-card settings (round 9) and nothing
/// else: plain passes, two parts in layer order
pub(crate) fn yield_refusal(f: &PairFacts) -> Option<&'static str> {
    [(!f.layout, "not two parts in layer order"), (f.gate, "the margin gate (NS_DS41_GATE)"), (f.dry, "DRY (NS_DS41_DRY)"), (f.towers, "the towers (MTP drafts)"),
     (f.looped, "the Looped adapter"), (f.vision, "the vision sidecar"), (f.cold_skip, "cold experts left out (NS_DS41_COLD_SKIP, the -fast card)"),
     (f.dense_q4k, "dense q4_K weights (NS_DS41_DENSE_Q4K, the -fast card)")]
        .into_iter().find(|(c, _)| *c).map(|(_, why)| why)
}

impl Ds41<'_> {
    /// Whether a prompt pass can stop between layers now (`Engine::yields`)
    pub fn serve_yields(&self) -> bool {
        yield_refusal(&self.pair_facts()).is_none()
    }

    /// `feed_until` with the pass stopping where `due()` says (`Engine::feed_beside`): the chunks one after the other,
    /// `stop(read)` asked between them as `feed_until` does. Refused settings read as `feed_until` (no stops).
    pub fn feed_beside(&self, sess: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), due: &dyn Fn() -> bool,
                       between: &mut dyn FnMut() -> Result<()>, tap: Tap) -> Result<(usize, Vec<f32>)> {
        if !self.serve_yields() {
            return self.feed_until(sess, tokens, stop, tap);
        }
        let mut y = Yielder::new(due, between);
        let (mut fed, mut logits) = (0, Vec::new());
        for (i, c) in chunked(tokens, prefill_chunk()).into_iter().enumerate() {
            if i > 0 {
                if stop(fed) {
                    break;
                }
                self.yield_if_due(&mut y)?;
            }
            logits = self.forward_pass_y(sess, c, 1, false, Some(&mut y), &mut *tap)?.0.pop().unwrap_or_default();
            fed += c.len();
        }
        sess.gen_from = sess.pos;
        Ok((fed, logits))
    }

    /// A stop when it is due: the cards drained, each part's picks and blocks put aside, the steps run, put back
    pub(crate) fn yield_if_due(&self, y: &mut Yielder<'_>) -> Result<()> {
        if !(y.due)() {
            return Ok(());
        }
        for p in &self.parts {
            p.ops.gpu.sync()?;
        }
        if y.stash.is_empty() {
            for p in &self.parts {
                y.stash.push((DevBuf::new(&p.ops.gpu, p.sel.len)?, DevBuf::new(&p.ops.gpu, p.cand.len)?));
            }
        }
        for (p, (s, c)) in self.parts.iter().zip(&y.stash) {
            p.ops.kcopy(s, 0, &p.sel, 0, p.sel.len)?;
            p.ops.kcopy(c, 0, &p.cand, 0, p.cand.len)?;
            p.ops.gpu.sync()?;
        }
        // (the steps at a stop take no copy drafts: a stop's decode is one-token passes, as measured in round 10)
        self.in_stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let r = (y.between)();
        self.in_stop.store(false, std::sync::atomic::Ordering::Relaxed);
        // put back even when the steps failed (the prompt's pass may still finish)
        for (p, (s, c)) in self.parts.iter().zip(&y.stash) {
            p.ops.gpu.sync()?;
            p.ops.kcopy(&p.sel, 0, s, 0, p.sel.len)?;
            p.ops.kcopy(&p.cand, 0, c, 0, p.cand.len)?;
        }
        y.stops += 1;
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain() -> PairFacts {
        PairFacts { on: false, layout: true, gate: false, dry: false, towers: false, looped: false, vision: false, cold_skip: false, dense_q4k: false,
                    tripped: false }
    }

    #[test]
    fn prompt_passes_stop_only_with_the_exact_cards_plain_settings() {
        // the pair option and its guard do not matter: admission is its own switch (the server's)
        assert_eq!(yield_refusal(&plain()), None);
        assert_eq!(yield_refusal(&PairFacts { on: true, tripped: true, ..plain() }), None);
        for (f, why) in [(PairFacts { layout: false, ..plain() }, "layer order"), (PairFacts { gate: true, ..plain() }, "margin gate"),
                         (PairFacts { dry: true, ..plain() }, "DRY"), (PairFacts { towers: true, ..plain() }, "towers"),
                         (PairFacts { looped: true, ..plain() }, "Looped"), (PairFacts { vision: true, ..plain() }, "vision"),
                         (PairFacts { cold_skip: true, ..plain() }, "COLD_SKIP"), (PairFacts { dense_q4k: true, ..plain() }, "DENSE_Q4K")] {
            assert!(yield_refusal(&f).is_some_and(|w| w.contains(why)), "{why}: {:?}", yield_refusal(&f));
        }
    }
}
