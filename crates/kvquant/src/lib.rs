//! TurboQuant KV caches: the host side every engine's silo kernels share.
//!
//! After Zandieh, Daliri, Hadian, Mirrokni, "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
//! (Google Research, arXiv 2504.19874, ICLR 2026), written from the paper (no code copied). A vector `x` of `d` values
//! (a key, a value, an indexer key) is rotated, `y = H D x / sqrt(d)` (D a fixed random sign a coordinate, H the
//! Walsh-Hadamard matrix: a randomized Hadamard transform, the paper's random rotation in O(d log d)); after it every
//! coordinate of `y / |y|` follows the same known distribution (a coordinate of a uniform point on the sphere), so each
//! is quantized on its own with that distribution's **Lloyd-Max codebook** of `b` bits (`codebook`): `z_i = sqrt(d)
//! y_i / |y|` -> the nearest of 2^b centroids. One float a vector, the least-squares scale `s = <y, c> / <c, c>`
//! (`y ~ s c`), is kept beside the codes. This is the paper's TurboQuant_mse; its second stage (TurboQuant_prod: one more
//! bit of a QJL sketch of the residual, for unbiased inner products) is not used - see docs/kv-quant.md for the
//! measurement that decided it.
//!
//! Attention never rotates a cached vector back: `q . k = (H D q) . (H D k)`, so a row's queries are rotated once
//! (`rotate`) and scored against `s c` in the rotated space; the values' weighted sum is made there too and rotated back
//! once a row (`unrotate`).
//!
//! - [`parse`] / [`from_env`]: the one switch, `NS_KV_QUANT` (docs/environment.md): `off` (the engine's exact caches,
//!   bit for bit as without this crate), `tq<N>` (keys and values N bits), `k<N>v<M>`, each optionally with `i<L>` (an
//!   engine's auxiliary keys - a DSA indexer's - at L bits; without it they stay exact). N, M, L each 2, 3, 4, 5, 6 or 8.
//! - [`codebook`]: the centroids and decision bounds for `bits` at dimension `d`.
//! - [`signs`]: the rotation's signs for a role (keys, values, indexer keys), fixed seeds - a checkpoint's codes stay
//!   readable by the next run.
//! - [`row_bytes`] / [`quantize`] / [`dequantize`]: the row layout the kernels share and a CPU reference of it.
//! - [`table`]: what a kernel reads, one float array a role: the signs, the centroids, the bounds.

use std::fmt;

/// The switch's environment variable (every engine reads it through [`from_env`])
pub const ENV: &str = "NS_KV_QUANT";

/// A quantized cache's bits: keys, values, and an engine's auxiliary keys (None: kept exact)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvQuant {
    pub keys: u8,
    pub values: u8,
    pub index: Option<u8>,
}

impl fmt::Display for KvQuant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.keys == self.values {
            write!(f, "tq{}", self.keys)?;
        } else {
            write!(f, "k{}v{}", self.keys, self.values)?;
        }
        if let Some(i) = self.index {
            write!(f, "i{i}")?;
        }
        Ok(())
    }
}

/// The bits a coordinate this crate's layout takes (a group's 16 codes in at most 128 bits; 7 left out: no kernel)
pub const BITS: &[u8] = &[2, 3, 4, 5, 6, 8];

/// A setting's value: `off` (also `0`, `none`, `exact`) -> None (exact caches); `tq<N>`, `k<N>v<M>`, either with
/// `i<L>` -> the bits. Case and surrounding blanks are ignored.
pub fn parse(s: &str) -> Result<Option<KvQuant>, String> {
    let t = s.trim().to_ascii_lowercase();
    if matches!(t.as_str(), "off" | "0" | "none" | "exact") {
        return Ok(None);
    }
    let bad = || format!("{ENV}={s:?}: off, tq<N>, k<N>v<M>, each with an optional i<L> (N, M, L each 2, 3, 4, 5, 6 or 8)");
    // the leading number of a string and the rest
    let num = |x: &str| -> Option<(u8, String)> {
        let d: String = x.chars().take_while(|c| c.is_ascii_digit()).collect();
        let n = d.parse::<u8>().ok().filter(|n| BITS.contains(n))?;
        Some((n, x[d.len()..].to_string()))
    };
    let (keys, values, rest) = if let Some(r) = t.strip_prefix("tq") {
        let (n, rest) = num(r).ok_or_else(bad)?;
        (n, n, rest)
    } else if let Some(r) = t.strip_prefix('k') {
        let (k, rest) = num(r).ok_or_else(bad)?;
        let r = rest.strip_prefix('v').ok_or_else(bad)?;
        let (v, rest) = num(r).ok_or_else(bad)?;
        (k, v, rest)
    } else {
        return Err(bad());
    };
    let index = if rest.is_empty() {
        None
    } else {
        let r = rest.strip_prefix('i').ok_or_else(bad)?;
        let (i, rest) = num(r).ok_or_else(bad)?;
        if !rest.is_empty() {
            return Err(bad());
        }
        Some(i)
    };
    Ok(Some(KvQuant { keys, values, index }))
}

/// The setting from the switch's value (`env`: unset, empty or `default` -> the engine's `default`, itself a value
/// [`parse`] takes, or exact when None)
pub fn resolve(env: Option<&str>, default: Option<&str>) -> Result<Option<KvQuant>, String> {
    match env.map(str::trim) {
        None | Some("") | Some("default") => default.map_or(Ok(None), parse),
        Some(v) => parse(v),
    }
}

/// The setting for this process: `NS_KV_QUANT`, else the engine's default (a card sets the variable in its `env`)
pub fn from_env(default: Option<&str>) -> Result<Option<KvQuant>, String> {
    resolve(std::env::var("NS_KV_QUANT").ok().as_deref(), default)
}

/// The key / value bits a silo's attention kernels are built for (the convention every engine's silo follows: the same,
/// or at most 2 apart) - an engine refuses others at load with this reason
pub fn pair_supported(q: &KvQuant) -> bool {
    q.keys.abs_diff(q.values) <= 2
}

/// A vector's role: each has its own rotation (a query and the keys it scores must share one)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Keys,
    Values,
    Index,
}

impl Role {
    /// The fixed seed of the role's signs (never change: checkpoints on disk hold codes made with them)
    pub fn seed(self) -> u64 {
        match self {
            Role::Keys => 0x7475_7262_6f6b_6579,   // "turbokey"
            Role::Values => 0x7475_7262_6f76_616c, // "turboval"
            Role::Index => 0x7475_7262_6f69_6478,  // "turboidx"
        }
    }
}

/// splitmix64's next value
fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The rotation's signs (+1 / -1) for `d` coordinates of a role
pub fn signs(d: usize, role: Role) -> Vec<f32> {
    let mut s = role.seed();
    let mut out = Vec::with_capacity(d);
    while out.len() < d {
        let w = splitmix(&mut s);
        for b in 0..64 {
            if out.len() < d {
                out.push(if (w >> b) & 1 == 1 { -1.0 } else { 1.0 });
            }
        }
    }
    out
}

/// In-place Walsh-Hadamard transform (Sylvester order, unnormalized); `x.len()` a power of two
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    assert!(n.is_power_of_two(), "fwht: {n} values, not a power of two");
    let mut h = 1;
    while h < n {
        for i in (0..n).step_by(2 * h) {
            for j in i..i + h {
                let (a, b) = (x[j], x[j + h]);
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
}

/// y = H D x / sqrt(d)
pub fn rotate(x: &[f32], signs: &[f32]) -> Vec<f32> {
    let mut y: Vec<f32> = x.iter().zip(signs).map(|(a, s)| a * s).collect();
    fwht(&mut y);
    let k = 1.0 / (x.len() as f32).sqrt();
    y.iter_mut().for_each(|v| *v *= k);
    y
}

/// x = D H y / sqrt(d) (the inverse of `rotate`)
pub fn unrotate(y: &[f32], signs: &[f32]) -> Vec<f32> {
    let mut x = y.to_vec();
    fwht(&mut x);
    let k = 1.0 / (y.len() as f32).sqrt();
    x.iter_mut().zip(signs).for_each(|(v, s)| *v *= k * s);
    x
}

/// A Lloyd-Max codebook for `z = sqrt(d) u_1`, u uniform on the unit sphere of dimension d: density proportional to
/// `(1 - z^2 / d)^((d - 3) / 2)` on |z| < sqrt(d) (near a standard normal for large d)
#[derive(Clone, Debug, PartialEq)]
pub struct Codebook {
    pub bits: u8,
    pub dim: usize,
    /// 2^bits centroids, ascending
    pub centroids: Vec<f32>,
    /// 2^bits - 1 decision bounds (the centroids' midpoints): code = how many bounds are below z
    pub bounds: Vec<f32>,
    /// the expected squared error of a coordinate of z (= the expected |u - u_hat|^2 of a unit vector)
    pub mse: f64,
}

/// The codebook for `bits` at dimension `d` (Lloyd's algorithm on the exact density, numerically integrated)
pub fn codebook(bits: u8, d: usize) -> Codebook {
    assert!((1..=8).contains(&bits) && d >= 4, "codebook: {bits} bits at d {d}");
    let n_lv = 1usize << bits;
    // the density on a fine grid over the support (cut where it is below 1e-30 of its peak)
    let lim = (d as f64).sqrt().min(14.0);
    let n = 200_001usize;
    let dz = 2.0 * lim / (n - 1) as f64;
    let e = (d as f64 - 3.0) / 2.0;
    let z: Vec<f64> = (0..n).map(|i| -lim + i as f64 * dz).collect();
    let mut w: Vec<f64> = z.iter().map(|&v| {
        let t = 1.0 - v * v / d as f64;
        if t <= 0.0 { 0.0 } else { (e * t.ln()).exp() }
    }).collect();
    let tot: f64 = w.iter().sum();
    w.iter_mut().for_each(|v| *v /= tot);
    // prefix sums of w and w z for the cells' masses and means
    let mut cw = vec![0.0f64; n + 1];
    let mut cz = vec![0.0f64; n + 1];
    for i in 0..n {
        cw[i + 1] = cw[i] + w[i];
        cz[i + 1] = cz[i] + w[i] * z[i];
    }
    let idx = |b: f64| -> usize { (((b + lim) / dz).ceil().max(0.0) as usize).min(n) };
    // start where the companding law puts the levels (Panter-Dite: the quantiles of density^(1/3), near the optimum at
    // many levels), then Lloyd's iterations
    let mut c3 = vec![0.0f64; n + 1];
    for i in 0..n {
        c3[i + 1] = c3[i] + w[i].cbrt();
    }
    let t3 = c3[n];
    let mut c: Vec<f64> = (0..n_lv).map(|k| {
        let target = (k as f64 + 0.5) / n_lv as f64 * t3;
        let i = c3.partition_point(|&v| v < target).clamp(1, n) - 1;
        z[i]
    }).collect();
    for _ in 0..5000 {
        let b: Vec<f64> = c.windows(2).map(|p| 0.5 * (p[0] + p[1])).collect();
        let mut moved = 0.0f64;
        for k in 0..n_lv {
            let lo = if k == 0 { 0 } else { idx(b[k - 1]) };
            let hi = if k + 1 == n_lv { n } else { idx(b[k]) };
            let m = cw[hi] - cw[lo];
            if m > 0.0 {
                let nc = (cz[hi] - cz[lo]) / m;
                moved = moved.max((nc - c[k]).abs());
                c[k] = nc;
            }
        }
        if moved < 1e-12 {
            break;
        }
    }
    // symmetric by construction; make it exactly so
    for k in 0..n_lv / 2 {
        let a = 0.5 * (c[n_lv - 1 - k] - c[k]);
        c[k] = -a;
        c[n_lv - 1 - k] = a;
    }
    let b: Vec<f64> = c.windows(2).map(|p| 0.5 * (p[0] + p[1])).collect();
    let mse: f64 = z.iter().zip(&w).map(|(&v, &p)| {
        let k = b.partition_point(|&x| x < v);
        p * (v - c[k]) * (v - c[k])
    }).sum();
    Codebook { bits, dim: d, centroids: c.iter().map(|&v| v as f32).collect(), bounds: b.iter().map(|&v| v as f32).collect(), mse }
}

/// A row's bytes: d x bits / 8 of codes, then the scale (float32). The codes in groups of 16 coordinates, a group's
/// 16 x bits bits little-endian (coordinate e at bit e x bits) as `bits` 2-byte words.
pub fn row_bytes(d: usize, bits: u8) -> usize {
    d * bits as usize / 8 + 4
}

/// The floats a kernel reads for a role: the d signs, then the 2^bits centroids, then 2^bits bounds (the 2^bits - 1
/// decision bounds and +inf)
pub fn table(d: usize, bits: u8, role: Role) -> Vec<f32> {
    let cb = codebook(bits, d);
    let mut t = signs(d, role);
    t.extend_from_slice(&cb.centroids);
    t.extend_from_slice(&cb.bounds);
    t.push(f32::INFINITY);
    t
}

/// The length of [`table`]
pub fn table_len(d: usize, bits: u8) -> usize {
    d + 2 * (1usize << bits)
}

/// The CPU reference of a row (what the kernels write, up to the rounding of a coordinate on a bound): x [d] -> its row
pub fn quantize(x: &[f32], cb: &Codebook, signs: &[f32]) -> Vec<u8> {
    let d = x.len();
    assert!(d.is_power_of_two() && d >= 16 && d == cb.dim && d == signs.len(), "quantize: {d} values");
    let y = rotate(x, signs);
    let norm = y.iter().map(|v| v * v).sum::<f32>().sqrt();
    let sd = (d as f32).sqrt();
    let codes: Vec<u8> = y.iter().map(|&v| {
        let z = if norm > 0.0 { v * sd / norm } else { 0.0 };
        cb.bounds.iter().filter(|&&b| b < z).count() as u8
    }).collect();
    let (mut yc, mut cc) = (0f32, 0f32);
    for (v, &k) in y.iter().zip(&codes) {
        let c = cb.centroids[k as usize];
        yc += v * c;
        cc += c * c;
    }
    let s = if cc > 0.0 { yc / cc } else { 0.0 };
    let b = cb.bits as usize;
    let mut row = vec![0u8; row_bytes(d, cb.bits)];
    for g in 0..d / 16 {
        let mut w = 0u128;
        for e in 0..16 {
            w |= (codes[16 * g + e] as u128) << (e * b);
        }
        for j in 0..b {
            let h = ((w >> (16 * j)) & 0xffff) as u16;
            row[g * 2 * b + 2 * j..g * 2 * b + 2 * j + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    row[d * b / 8..].copy_from_slice(&s.to_le_bytes());
    row
}

/// A row's vector in the rotated space (s c: what attention scores and sums)
pub fn dequantize_rotated(row: &[u8], cb: &Codebook) -> Vec<f32> {
    let (d, b) = (cb.dim, cb.bits as usize);
    let at = d * b / 8;
    let s = f32::from_le_bytes([row[at], row[at + 1], row[at + 2], row[at + 3]]);
    let mut out = Vec::with_capacity(d);
    for g in 0..d / 16 {
        let mut w = 0u128;
        for j in 0..b {
            w |= (u16::from_le_bytes([row[g * 2 * b + 2 * j], row[g * 2 * b + 2 * j + 1]]) as u128) << (16 * j);
        }
        for e in 0..16 {
            out.push(s * cb.centroids[((w >> (e * b)) & ((1 << b) - 1)) as usize]);
        }
    }
    out
}

/// A row's vector (the rotation undone)
pub fn dequantize(row: &[u8], cb: &Codebook, signs: &[f32]) -> Vec<f32> {
    unrotate(&dequantize_rotated(row, cb), signs)
}

/// The quality gate (docs/kv-quant.md "The gate"). Since 2026-12-20 it is **relative to the card's noise floor**: the
/// exact caches run another way (on the other card, or a layer moved across the split - rounding alone) against the
/// exact run. A width passes on a card when, against the exact caches on the same card and split, at every context
/// length of both held-out texts (the docs and source code) its mean KL is at most `KL_NOISE_MULT` times the noise run's
/// and its top-1 agreement at most `TOP1_NOISE_DROP` below the noise run's; and the greedy, needle, tool, picture and
/// prompt-caching checks hold. (The first gate's absolute thresholds - `FIRST_*` - sat below NemoChonk's own rounding
/// noise on the docs: nothing but bit-exact caches could pass them. The user accepted this revision after that run.)
pub mod gate {
    /// mean KL(exact || quantized) at most this times the noise run's, at each length
    pub const KL_NOISE_MULT: f64 = 1.25;
    /// top-1 agreement at most this below the noise run's (a fraction: 0.02 = 2 points), at each length
    pub const TOP1_NOISE_DROP: f64 = 0.02;
    /// greedy text: at least this many tokens the same on the code and story prompts, unless it parts at a near tie
    pub const GREEDY_SAME_MIN: usize = 64;
    /// a near tie of the exact run (its top-1 / top-2 logit gap below this) excuses an earlier parting
    pub const NEAR_TIE: f32 = 0.25;
    /// the first gate's absolute thresholds (2026-12-20, superseded the same day): KL mean, top-1, perplexity (relative)
    pub const FIRST_KL_MEAN_MAX: f64 = 0.02;
    pub const FIRST_TOP1_MIN: f64 = 0.95;
    pub const FIRST_PPL_REL_MAX: f64 = 0.01;

    /// Whether one context length's numbers pass, given the noise run's at the same length (top-1 as fractions)
    pub fn passes(kl_mean: f64, top1: f64, noise_kl_mean: f64, noise_top1: f64) -> bool {
        kl_mean <= KL_NOISE_MULT * noise_kl_mean && top1 >= noise_top1 - TOP1_NOISE_DROP
    }

    /// Whether greedy text that parts after `same` tokens, at a reference gap of `margin`, passes
    pub fn greedy_passes(same: usize, margin: f32) -> bool {
        same >= GREEDY_SAME_MIN || margin < NEAR_TIE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_every_form_and_off_is_exact() {
        assert_eq!(parse("off").unwrap(), None);
        assert_eq!(parse(" OFF ").unwrap(), None);
        assert_eq!(parse("0").unwrap(), None);
        assert_eq!(parse("tq4").unwrap(), Some(KvQuant { keys: 4, values: 4, index: None }));
        assert_eq!(parse("k4v3").unwrap(), Some(KvQuant { keys: 4, values: 3, index: None }));
        assert_eq!(parse("tq3i4").unwrap(), Some(KvQuant { keys: 3, values: 3, index: Some(4) }));
        assert_eq!(parse("k4v2i3").unwrap(), Some(KvQuant { keys: 4, values: 2, index: Some(3) }));
        assert_eq!(parse("k8v6i5").unwrap(), Some(KvQuant { keys: 8, values: 6, index: Some(5) }));
        for bad in ["tq7", "tq1", "tq9", "k4", "k4v", "tq4i", "tq4x", "q4", "", "tq4i4z", "k9v4"] {
            assert!(parse(bad).is_err(), "{bad:?} accepted");
        }
        for s in ["tq4", "k4v3", "tq3i4", "k2v4i2"] {
            assert_eq!(parse(s).unwrap().unwrap().to_string(), s, "the name round-trips");
        }
        assert_eq!(resolve(None, Some("tq4")).unwrap(), parse("tq4").unwrap(), "unset: the engine's default");
        assert_eq!(resolve(Some(""), Some("tq4")).unwrap(), parse("tq4").unwrap());
        assert_eq!(resolve(Some("default"), Some("tq3")).unwrap(), parse("tq3").unwrap());
        assert_eq!(resolve(Some("off"), Some("tq4")).unwrap(), None, "off wins over a default");
        assert_eq!(resolve(None, None).unwrap(), None, "no default: exact");
    }

    #[test]
    fn the_codebooks_reach_the_papers_distortion() {
        // TurboQuant's Theorem 1 / Table: the MSE of a unit vector ~0.36, 0.117, 0.03, 0.009 at 1..4 bits (large d)
        // (and Lloyd-Max's Gaussian values beyond: 2.50e-3, 6.4e-4, 4.1e-5 at 5, 6, 8 bits)
        for (b, want) in [(1u8, 0.363), (2, 0.1175), (3, 0.0345), (4, 0.0095), (5, 0.0025), (6, 0.00064), (8, 0.000041)] {
            let cb = codebook(b, 256);
            assert!((cb.mse - want).abs() < 0.15 * want, "{b} bits: mse {} against ~{want}", cb.mse);
            assert_eq!(cb.centroids.len(), 1 << b);
            assert!(cb.centroids.windows(2).all(|w| w[0] < w[1]), "ascending");
            for k in 0..cb.centroids.len() {
                assert!((cb.centroids[k] + cb.centroids[cb.centroids.len() - 1 - k]).abs() < 1e-6, "symmetric");
            }
        }
        // 1 bit: the centroids are +-E|z| = sqrt(2 / pi) for the normal limit
        let c1 = codebook(1, 1024);
        assert!((c1.centroids[1] as f64 - (2.0 / std::f64::consts::PI).sqrt()).abs() < 2e-3, "{:?}", c1.centroids);
    }

    #[test]
    fn the_rotation_is_orthogonal_and_inverts() {
        let s = signs(256, Role::Keys);
        assert!(s.iter().filter(|v| **v < 0.0).count().abs_diff(128) < 40, "about half negative");
        assert_ne!(signs(256, Role::Keys), signs(256, Role::Values), "the roles differ");
        let x: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
        let y = rotate(&x, &s);
        let n = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt();
        assert!((n(&x) - n(&y)).abs() < 1e-3 * n(&x), "the norm kept");
        let back = unrotate(&y, &s);
        assert!(x.iter().zip(&back).all(|(a, b)| (a - b).abs() < 1e-4), "inverts");
        // inner products kept
        let q: Vec<f32> = (0..256).map(|i| ((i * 13 % 29) as f32 - 14.0) / 3.0).collect();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        assert!((dot(&x, &q) - dot(&y, &rotate(&q, &s))).abs() < 1e-2);
    }

    #[test]
    fn a_row_round_trips_within_the_codebooks_error() {
        // a vector with an outlier channel (what keys look like): the rotation spreads it
        let mut st = 12345u64;
        for &d in &[128usize, 256] {
            for &b in BITS {
                let cb = codebook(b, d);
                let s = signs(d, Role::Values);
                let (mut err, mut tot) = (0f64, 0f64);
                for _ in 0..200 {
                    let mut x: Vec<f32> = (0..d).map(|_| ((splitmix(&mut st) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32).collect();
                    x[3] *= 20.0;
                    let row = quantize(&x, &cb, &s);
                    assert_eq!(row.len(), row_bytes(d, b));
                    let xr = dequantize(&row, &cb, &s);
                    err += x.iter().zip(&xr).map(|(a, c)| ((a - c) as f64).powi(2)).sum::<f64>();
                    tot += x.iter().map(|a| (*a as f64).powi(2)).sum::<f64>();
                }
                let rel = err / tot;
                // the least-squares scale does at least as well as the norm (the paper's bound)
                assert!(rel < 1.15 * cb.mse, "d {d}, {b} bits: relative error {rel} against the codebook's {}", cb.mse);
            }
        }
    }

    #[test]
    fn the_layout_packs_sixteen_codes_a_group() {
        assert_eq!(row_bytes(256, 4), 132);
        assert_eq!(row_bytes(256, 3), 100);
        assert_eq!(row_bytes(256, 2), 68);
        assert_eq!(row_bytes(128, 4), 68);
        // every row a multiple of 4 bytes (the kernels copy rows as 4-byte words)
        for d in [128, 256] {
            for &b in BITS {
                assert_eq!(row_bytes(d, b) % 4, 0);
            }
        }
        let t = table(256, 3, Role::Keys);
        assert_eq!(t.len(), table_len(256, 3));
        assert!(t[256..264].windows(2).all(|w| w[0] < w[1]), "8 centroids");
        assert!(t[264..271].windows(2).all(|w| w[0] < w[1]) && t[271].is_infinite(), "7 bounds, then +inf");
        assert_eq!(row_bytes(256, 8), 260);
        assert_eq!(row_bytes(256, 6), 196);
        assert_eq!(row_bytes(256, 5), 164);
    }

    #[test]
    fn the_gate_reads_its_thresholds() {
        // NemoChonk IQ2_XXS at 4K: the noise run 0.0547 / 93.0%
        assert!(gate::passes(0.053, 0.918, 0.0547, 0.930), "tq8i4");
        assert!(!gate::passes(0.088, 0.926, 0.0547, 0.930), "tq6i4: KL past 1.25x the noise");
        assert!(!gate::passes(0.05, 0.90, 0.0547, 0.930), "top-1 more than 2 points down");
        assert!(gate::greedy_passes(64, 9.0) && gate::greedy_passes(2, 0.2) && !gate::greedy_passes(12, 2.38));
    }
}
