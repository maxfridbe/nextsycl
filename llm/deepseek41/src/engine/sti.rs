//! The engine's side of the expert stand-ins (`crate::standin`, NS_DS41_STANDIN=FILE; nothing of it runs when unset): the
//! switches, the per-layer choice of which routed experts a stand-in replaces, the rows the stand-ins write into the
//! products' buffer (`dn`, where the real expert's row would be: the combine weighs it like one), and the capture for the
//! fitter (NS_DS41_STI_CAPTURE=DIR).
//!
//! In place of the -fast card's cold skip (an expert neither in VRAM nor host memory, under a share of its token's routing
//! weight: left out, its row zero), the same experts get their sketch (the mechanism is LocalMaxxer's DeepSeek "Turbo", MIT;
//! see `crate::standin`). Sub-switches, each off or neutral by default:
//!   NS_DS41_STANDIN_DECODE / _PROMPT (default 1): in decode passes (up to 8 rows), in prompt passes
//!   NS_DS41_STANDIN_SKIP (decode; default NS_DS41_COLD_SKIP when set, else 0.2), NS_DS41_STANDIN_SKIP_PROMPT (default
//!     NS_DS41_COLD_SKIP_PROMPT when set, else 0.3) and _PROMPT_MAX (default NS_DS41_COLD_SKIP_PROMPT_MAX): the share bars
//!   NS_DS41_STANDIN_PRIO=1: the share is w^2 * left normalized over the token's experts (LocalMaxxer's priority), else w over
//!     the token's weight sum (cold skip's)
//!   NS_DS41_STANDIN_ANCHOR=1: anchor tokens (positions 0-1, states like the first token's from layer 2) and vital experts
//!     (typical output >= 8x the layer's median) always the real ones
//!   NS_DS41_STANDIN_PUFF (decode, default 1) / _PUFF_PROMPT (default 1): the stand-in's scale (LocalMaxxer's PUFF 0.4)
//!   NS_DS41_STANDIN_KEEP (default 0: never): a host-tier expert under this share is a stand-in too (no copy up)
//!   NS_DS41_STANDIN_WARM=N (default 0): decode reads up to N of a layer's stood-in file experts in the background, and an
//!     expert whose read finished is the real one next time (else a read ahead still counts as the file)
//!   NS_DS41_STANDIN_RANKS=K: the file's first K ranks only
//!   NS_DS41_STANDIN_MAX_LEFT (default 1): an expert whose sketch misses this much of its output or more (its held-out `left`
//!     at the ranks used) is left out as cold skip would (zero), not stood in - a sketch that explains nothing only adds noise

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::standin::{self, Rule, Standins, Where};

/// stand-ins in decode rows, in prompt rows; experts kept real by the anchors' rule; background reads started
pub static STOOD_DEC: AtomicU64 = AtomicU64::new(0);
pub static STOOD_PROMPT: AtomicU64 = AtomicU64::new(0);
pub static ANCHOR_REAL: AtomicU64 = AtomicU64::new(0);
pub static WARM_READS: AtomicU64 = AtomicU64::new(0);
/// experts the rule took but left out (their sketch's left at or over NS_DS41_STANDIN_MAX_LEFT)
pub static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
/// the host's time on stand-ins (choice, sketches, uploads)
pub static STI_NS: AtomicU64 = AtomicU64::new(0);

/// The stand-ins and their settings
pub struct Sti {
    pub st: Standins,
    pub decode: bool,
    pub prompt: bool,
    pub dec: Rule,
    pub pro: Rule,
    pub puff: f32,
    pub puff_prompt: f32,
    pub warm: usize,
    /// a sketch whose left is at least this is not used (the expert left out instead)
    pub max_left: f32,
    /// the first position's FFN input by layer (the anchors' reference), from the pass that read position 0
    pub first: Mutex<HashMap<u64, Vec<f32>>>,
}

fn envf(k: &str) -> Option<f32> {
    std::env::var(k).ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite())
}
fn envb(k: &str, d: bool) -> bool {
    std::env::var(k).map_or(d, |v| v.trim() != "0")
}
fn envu(k: &str) -> Option<usize> {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok())
}

impl Sti {
    /// NS_DS41_STANDIN's file for a model of `layers` x `experts` x `dim` (None: unset)
    pub fn from_env(layers: usize, experts: usize, dim: usize, cold_ahead: bool, cold_prompt_max: usize) -> Result<Option<Sti>, String> {
        let Some(path) = std::env::var_os("NS_DS41_STANDIN").filter(|v| !v.is_empty()) else { return Ok(None) };
        let st = Standins::load(std::path::Path::new(&path), layers, experts, dim, envu("NS_DS41_STANDIN_RANKS"))?;
        let thr = envf("NS_DS41_STANDIN_SKIP").or_else(|| envf("NS_DS41_COLD_SKIP").filter(|v| *v > 0.0)).unwrap_or(0.2).clamp(0.0, 2.0);
        let thr_p = envf("NS_DS41_STANDIN_SKIP_PROMPT").or_else(|| envf("NS_DS41_COLD_SKIP_PROMPT").filter(|v| *v > 0.0)).unwrap_or(0.3).clamp(0.0, 2.0);
        let max_p = envu("NS_DS41_STANDIN_SKIP_PROMPT_MAX").unwrap_or(cold_prompt_max).max(1);
        let keep = envf("NS_DS41_STANDIN_KEEP").unwrap_or(0.0).clamp(0.0, 2.0);
        let prio = envb("NS_DS41_STANDIN_PRIO", false);
        let anchors = envb("NS_DS41_STANDIN_ANCHOR", false);
        let dec = Rule { thr, max_tokens: usize::MAX, keep, prio, anchors, reading_is_file: cold_ahead };
        // a prompt pass reads host-tier experts in place (no copy up to save): only the file's are stood in
        let pro = Rule { thr: thr_p, max_tokens: max_p, keep: 0.0, prio, anchors, reading_is_file: true };
        Ok(Some(Sti { st, decode: envb("NS_DS41_STANDIN_DECODE", true), prompt: envb("NS_DS41_STANDIN_PROMPT", true), dec, pro,
                      puff: envf("NS_DS41_STANDIN_PUFF").unwrap_or(1.0).clamp(0.0, 4.0), puff_prompt: envf("NS_DS41_STANDIN_PUFF_PROMPT").unwrap_or(1.0).clamp(0.0, 4.0),
                      warm: envu("NS_DS41_STANDIN_WARM").unwrap_or(0).min(64), max_left: envf("NS_DS41_STANDIN_MAX_LEFT").unwrap_or(1.0).clamp(0.0, 4.0),
                      first: Mutex::new(HashMap::new()) }))
    }

    pub fn describe(&self) -> String {
        let h = &self.st.header;
        format!("NS_DS41_STANDIN: {} x {} expert stand-ins at rank {} of {} ({:.0} MiB in host memory{}); decode {} (bar {}, host keep {}, puff {}), prompt {} (bar {}, <= {} tokens, puff {}); \
                 priority {}, anchors and vital experts real {}, warm reads {}, sketches used under left {}",
                h.layers, h.experts, self.st.ranks, h.rank, self.st.bytes() as f64 / (1u64 << 20) as f64, if h.tag.is_empty() { String::new() } else { format!(", {}", h.tag) },
                self.decode, self.dec.thr, self.dec.keep, self.puff, self.prompt, self.pro.thr, self.pro.max_tokens, self.puff_prompt,
                if self.dec.prio { "w^2 left" } else { "w" }, self.dec.anchors, self.warm, self.max_left)
    }

    /// The anchors' reference for layer l (x: the pass's first row, read when the pass starts at position 0)
    pub fn set_first(&self, l: u64, x: &[f32]) {
        self.first.lock().unwrap().insert(l, x.to_vec());
    }
    pub fn wants_first(&self, l: u64) -> bool {
        self.dec.anchors && !self.first.lock().unwrap().contains_key(&l)
    }

    /// Which of a layer pass's routed experts a stand-in replaces: `exids` the lists' experts, `lists` their (row, weight)
    /// pairs, `wheres` their places, `scale` the routing weights' sum a token, `row(i)` the FFN input of row i when known (the
    /// anchors' cosine), `pos0` the pass's first position; `prompt`: the prompt rule. (stood in, left out): the experts the rule
    /// takes whose sketch misses `max_left` or more of their output are left out (zero) instead
    #[allow(clippy::too_many_arguments)]
    pub fn choose(&self, l: u64, prompt: bool, pos0: usize, exids: &[u64], lists: &[&Vec<(i32, f32)>], wheres: &[Where], scale: f32,
                  row: &dyn Fn(usize) -> Option<Vec<f32>>, anchors: bool) -> (Vec<bool>, Vec<bool>) {
        let rule = if prompt { Rule { anchors, ..self.pro } } else { Rule { anchors, ..self.dec } };
        let li = l as usize;
        let left: Vec<f32> = exids.iter().map(|e| self.st.left(li, *e as usize)).collect();
        let rows = lists.iter().flat_map(|v| v.iter().map(|p| p.0 as usize + 1)).max().unwrap_or(0);
        let tot: Vec<f32> = if rule.prio {
            let mut v = vec![0f32; rows];
            for (k, list) in lists.iter().enumerate() {
                for (ti, w) in list.iter() {
                    v[*ti as usize] += w * w * left[k];
                }
            }
            v
        } else {
            Vec::new()
        };
        let share_of = |k: usize, i: usize| -> f32 {
            let (ti, w) = lists[k][i];
            if rule.prio { w * w * left[k] / tot[ti as usize].max(1e-30) } else { w / scale.max(1e-30) }
        };
        let first = if rule.anchors { self.first.lock().unwrap().get(&l).cloned() } else { None };
        let anchor = |ti: usize| -> bool {
            let pos = pos0 + ti;
            if pos < 2 {
                return true;
            }
            match &first {
                Some(f) if li >= 2 => row(ti).is_some_and(|x| standin::is_anchor(li, pos, Some(&x), Some(f))),
                _ => false,
            }
        };
        let vital = |k: usize| self.st.vital(li, exids[k] as usize);
        let owned: Vec<Vec<(i32, f32)>> = lists.iter().map(|v| v.to_vec()).collect();
        let out = standin::decide(&rule, &owned, wheres, share_of, vital, anchor);
        if rule.anchors {
            // the experts the other conditions would have stood in, kept real by an anchor or as vital
            let loose = standin::decide(&Rule { anchors: false, ..rule }, &owned, wheres, share_of, |_| false, |_| false);
            ANCHOR_REAL.fetch_add(loose.iter().zip(&out).filter(|(a, b)| **a && !**b).count() as u64, Ordering::Relaxed);
        }
        let zero: Vec<bool> = out.iter().zip(&left).map(|(o, lf)| *o && *lf >= self.max_left).collect();
        let stood: Vec<bool> = out.iter().zip(&zero).map(|(o, z)| *o && !*z).collect();
        LEFT_OUT.fetch_add(zero.iter().filter(|z| **z).count() as u64, Ordering::Relaxed);
        (stood, zero)
    }

    /// The stand-in rows of list k (its pairs' rows, in order) scaled by `c`: `row(i)` each pair's FFN input
    pub fn rows(&self, l: u64, ex: u64, list: &[(i32, f32)], c: f32, row: &dyn Fn(usize) -> Option<Vec<f32>>) -> Vec<f32> {
        let d = self.st.header.dim;
        let mut out = vec![0f32; list.len() * d];
        for (i, (ti, _)) in list.iter().enumerate() {
            if let Some(x) = row(*ti as usize) {
                self.st.add(l as usize, ex as usize, &x, c, &mut out[i * d..(i + 1) * d]);
            }
        }
        out
    }
}

/// NS_DS41_STI_CAPTURE=DIR: every exact layer pass's FFN inputs, routing and routed expert rows appended to DIR (None: unset)
pub fn capture_from_env() -> Result<Option<standin::Capture>, String> {
    match std::env::var_os("NS_DS41_STI_CAPTURE").filter(|v| !v.is_empty()) {
        Some(d) => standin::Capture::open(std::path::Path::new(&d)).map(Some),
        None => Ok(None),
    }
}

pub fn report() -> String {
    let ld = |a: &AtomicU64| a.load(Ordering::Relaxed);
    format!("[stand-ins (NS_DS41_STANDIN): {} in decode rows, {} in prompt rows; {} experts left out for a sketch over the left bar; {} kept real as anchors' or vital; \
             {} background reads; host {:.2} s]",
            ld(&STOOD_DEC), ld(&STOOD_PROMPT), ld(&LEFT_OUT), ld(&ANCHOR_REAL), ld(&WARM_READS), ld(&STI_NS) as f64 * 1e-9)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::standin::{Header, Record};

    /// Three experts of one layer, width 32: expert 1's sketch misses a lot (left 4), expert 2 is vital
    fn sti(prio: bool, anchors: bool) -> Sti {
        let d = 32;
        let h = Header { layers: 3, experts: 3, dim: d, rank: 1, first_layer: 0, ffn: 0, tag: String::new(), note: String::new() };
        let mut recs = Vec::new();
        for _l in 0..3 {
            for e in 0..3 {
                let mut r = Record::zero(1, d);
                r.full = if e == 2 { 20.0 } else { 1.0 + e as f32 };
                r.left = vec![if e == 1 { 4.0 } else { 0.5 }; 2];
                r.m = vec![1; d];
                r.m_scale = 0.5;
                recs.push(r);
            }
        }
        let st = Standins::from_records(h, &recs);
        let rule = Rule { thr: 0.3, max_tokens: usize::MAX, keep: 0.0, prio, anchors, reading_is_file: true };
        Sti { st, decode: true, prompt: true, dec: rule, pro: Rule { max_tokens: 8, ..rule }, puff: 0.5, puff_prompt: 1.0, warm: 0, max_left: 5.0, first: Mutex::new(HashMap::new()) }
    }

    #[test]
    fn the_choice_by_weight_priority_and_anchors() {
        // one token at position 10 routed to experts 0, 1, 2 with weights 1.0, 0.3, 0.2 (sum 1.5), all only in the file
        let lists = [vec![(0, 1.0f32)], vec![(0, 0.3)], vec![(0, 0.2)]];
        let lr: Vec<&Vec<(i32, f32)>> = lists.iter().collect();
        let wh = [Where::File; 3];
        let none = |_: usize| -> Option<Vec<f32>> { None };
        // by weight: shares 0.67, 0.2, 0.13 under a bar of 0.3: experts 1 and 2
        let s = sti(false, false);
        assert_eq!(s.choose(1, false, 10, &[0, 1, 2], &lr, &wh, 1.5, &none, false).0, vec![false, true, true]);
        // a bar on the sketch's left: expert 1's (4) is over 1 - left out instead of stood in
        let mut sb = sti(false, false);
        sb.max_left = 1.0;
        assert_eq!(sb.choose(1, false, 10, &[0, 1, 2], &lr, &wh, 1.5, &none, false), (vec![false, false, true], vec![false, true, false]));
        // by w^2 left: 1 * 0.5, 0.09 * 4, 0.04 * 0.5 = 0.5, 0.36, 0.02 -> 0.57, 0.41, 0.02: only expert 2
        let s = sti(true, false);
        assert_eq!(s.choose(1, false, 10, &[0, 1, 2], &lr, &wh, 1.5, &none, false).0, vec![false, false, true]);
        // anchors: expert 2 is vital (20 against a median of 2) - kept real
        let s = sti(false, true);
        assert!(s.st.vital(1, 2));
        assert_eq!(s.choose(1, false, 10, &[0, 1, 2], &lr, &wh, 1.5, &none, true).0, vec![false, true, false]);
        // position 1 is an anchor: nothing stood in
        assert_eq!(s.choose(1, false, 1, &[0, 1, 2], &lr, &wh, 1.5, &none, true).0, vec![false; 3]);
        // from layer 2, a state like the first position's is an anchor
        let x = vec![1.0f32; 32];
        s.set_first(2, &x);
        assert!(!s.wants_first(2) && s.wants_first(1));
        let row = |_: usize| -> Option<Vec<f32>> { Some(vec![1.0f32; 32]) };
        assert_eq!(s.choose(2, false, 10, &[0, 1, 2], &lr, &wh, 1.5, &row, true).0, vec![false; 3]);
        let other = |_: usize| -> Option<Vec<f32>> { Some((0..32).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect()) };
        assert_eq!(s.choose(2, false, 10, &[0, 1, 2], &lr, &wh, 1.5, &other, true).0, vec![false, true, false]);
    }

    #[test]
    fn the_rows_are_the_sketch_scaled() {
        let s = sti(false, false);
        let lists = vec![(0, 0.3f32), (1, 0.2)];
        let row = |_: usize| -> Option<Vec<f32>> { Some(vec![0.0f32; 32]) };
        let r = s.rows(0, 1, &lists, 0.5, &row);
        assert_eq!(r.len(), 64);
        // m_scale 0.5 * m 1 * c 0.5
        assert!(r.iter().all(|v| (*v - 0.25).abs() < 1e-6));
    }
}
