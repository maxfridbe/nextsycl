//! Libra's draws (libra_tts/sampling.py): top-k and temperature, then the best of logits plus Gumbel noise from a
//! counter-based hash of (seed, frame, code group, token) - so a seed gives the same speech as the reference on every
//! backend, not only the same kind of speech. The first code of a frame first gets the repetition penalty over the
//! first codes used so far (once each), the end held back for the first frames and the control ids suppressed.

const K_SEED: u32 = 0x9E37_79B1;
const K_STEP: u32 = 0x85EB_CA77;
const K_GROUP: u32 = 0xC2B2_AE3D;
const K_TOK: u32 = 0x27D4_EB2F;

/// How a frame's codes are drawn (config.json's `sampling`)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// the first code of each frame
    pub temperature: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    /// no end of speech before this many frames
    pub min_new_frames: usize,
    /// the fifteen residual codes
    pub sub_temperature: f32,
    pub sub_top_k: usize,
}

impl Sampling {
    /// The checkpoint's own (config.json)
    pub const DEFAULT: Sampling = Sampling { temperature: 0.5, top_k: 50, repetition_penalty: 1.05, min_new_frames: 2, sub_temperature: 0.5, sub_top_k: 50 };
    /// Always the most likely code (top-k 1), no repetition penalty: a deterministic read
    pub const GREEDY: Sampling = Sampling { temperature: 1.0, top_k: 1, repetition_penalty: 1.0, min_new_frames: 2, sub_temperature: 1.0, sub_top_k: 1 };
}

fn fmix32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

/// Uniform (0, 1) of each token (hash_uniform): float32 as the reference makes them
pub fn uniform(seed: u32, frame: u32, group: u32, tok: u32) -> f32 {
    let h = fmix32(seed.wrapping_mul(K_SEED).wrapping_add(frame.wrapping_mul(K_STEP)).wrapping_add(group.wrapping_mul(K_GROUP)));
    let h = fmix32(fmix32(h ^ tok.wrapping_mul(K_TOK)).wrapping_add(0x6A09_E667));
    ((h >> 8) as f32 + 0.5) / (1u32 << 24) as f32
}

/// top_k_mask: everything below the k-th largest goes to -inf (ties with it kept)
pub fn top_k(x: &mut [f32], k: usize) {
    if k == 0 || k >= x.len() {
        return;
    }
    let mut s = x.to_vec();
    // np.partition's k-th from the top, -inf and all
    s.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let kth = s[k - 1];
    x.iter_mut().for_each(|v| if *v < kth { *v = f32::NEG_INFINITY });
}

/// sample: argmax(x - log(-log(u))), a NaN (a masked token drawn u == 1) never chosen, the first of equals
pub fn sample(x: &[f32], seed: u32, frame: u32, group: u32) -> usize {
    let mut best = (0usize, f32::NEG_INFINITY);
    let mut any = false;
    for (i, v) in x.iter().enumerate() {
        let y = *v - (-uniform(seed, frame, group, i as u32).ln()).ln();
        if y.is_nan() {
            continue;
        }
        if !any || y > best.1 {
            best = (i, y);
            any = true;
        }
    }
    best.0
}

/// The first code's logits made ready (first_code): repetition penalty over the codes in `seen`, no end before
/// `min_new_frames`, the ids [lo, hi) suppressed but the end, temperature, top-k
pub fn first_code(logits: &mut [f32], seen: &[bool], frame: usize, s: &Sampling, eos: usize, suppressed: (usize, usize)) {
    if s.repetition_penalty != 1.0 {
        for (x, seen) in logits.iter_mut().zip(seen) {
            if *seen {
                *x = if *x < 0.0 { *x * s.repetition_penalty } else { *x / s.repetition_penalty };
            }
        }
    }
    let keep = if frame >= s.min_new_frames { logits[eos] } else { f32::NEG_INFINITY };
    let (lo, hi) = (suppressed.0.min(logits.len()), suppressed.1.min(logits.len()));
    logits[lo..hi].iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
    logits[eos] = keep;
    logits.iter_mut().for_each(|v| *v /= s.temperature);
    top_k(logits, s.top_k);
}

/// A residual code's logits made ready (residual_code): temperature, top-k
pub fn residual_code(logits: &mut [f32], s: &Sampling) {
    logits.iter_mut().for_each(|v| *v /= s.sub_temperature);
    top_k(logits, s.sub_top_k);
}

/// The seed of utterance `i` of a request (api.py: `(seed * 1000003 + 7919 * i) & 0x7FFFFFFF`)
pub fn utterance_seed(seed: u64, i: usize) -> u32 {
    ((seed as u128 * 1_000_003 + 7919 * i as u128) & 0x7FFF_FFFF) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_matches_the_reference() {
        // libra_tts.sampling.hash_uniform(0, 0, 0, 4) and (12345, 7, 3, 4), from numpy
        let want = [[0.038885087_f32, 0.26088437, 0.64317274, 0.9690013], [0.4366311, 0.27692965, 0.810_350_2, 0.3214756]];
        for (row, (seed, frame, group)) in want.iter().zip([(0, 0, 0), (12345, 7, 3)]) {
            for (t, w) in row.iter().enumerate() {
                let u = uniform(seed, frame, group, t as u32);
                assert!((u - w).abs() < 1e-6, "seed {seed} frame {frame} group {group} token {t}: {u} vs {w}");
            }
        }
    }

    #[test]
    fn draws() {
        // top-1 always takes the best whatever the noise
        for f in 0..50 {
            assert_eq!(sample(&{
                let mut v = vec![0.1, 5.0, 0.3, 0.2];
                top_k(&mut v, 1);
                v
            }, 3, f, 0), 1);
        }
        // ties at the k-th are kept
        let mut v = vec![1.0, 2.0, 2.0, 0.5];
        top_k(&mut v, 2);
        assert_eq!(v, vec![f32::NEG_INFINITY, 2.0, 2.0, f32::NEG_INFINITY]);
        // the end held back, the controls suppressed, the penalty once
        let mut l = vec![1.0, -1.0, 3.0, 4.0, 2.0];
        let s = Sampling { temperature: 1.0, top_k: 0, repetition_penalty: 2.0, min_new_frames: 2, sub_temperature: 1.0, sub_top_k: 0 };
        first_code(&mut l, &[true, true, false, false, false], 0, &s, 4, (2, 5));
        assert_eq!(l, vec![0.5, -2.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        let mut l = vec![1.0, -1.0, 3.0, 4.0, 2.0];
        first_code(&mut l, &[false; 5], 2, &s, 4, (2, 5));
        assert_eq!(l[4], 2.0);
        assert_eq!(utterance_seed(0, 0), 0);
        assert_eq!(utterance_seed(1, 2), (1_000_003 + 2 * 7919) & 0x7FFF_FFFF);
        assert_eq!(utterance_seed(5000, 0), ((5000u64 * 1_000_003) & 0x7FFF_FFFF) as u32);
    }
}
