//! Expert stand-ins for GLM-5.3 (NS_GLM_STANDIN=FILE; off when unset): a small affine sketch of every routed expert, computed
//! in place of an expert that is off the card (in pinned host memory: a copy up away) instead of fetching it.
//!
//! A copy of the deepseek41 engine's `standin.rs` (the same file format, sketch arithmetic, decision rule and capture blocks;
//! copied, not shared, so each engine's silo of code stays its own - docs/ports/glm53-reap50.md, Stand-ins).
//!
//! The idea is LocalMaxxer's DeepSeek "Turbo" (github.com/LocalMaxxer/LocalMaxxer, engine/src/deepseek/standin.rs and
//! live.rs, MIT): a rank-r affine sketch per expert, `y ~ m + sum_r v_r (u_r . x + b_r)`, int8 vectors with float scales,
//! "left" (how much of the expert's output the sketch misses) for the priority and "full" (its typical size) for the
//! vital experts. This file, its format, the fitter (`standin_fit.rs`: ours, LocalMaxxer ships prebuilt files and no
//! fitter) and the decision rule's form here are our own code.
//!
//! The sketch of expert e for a token's FFN input x (the normed input the router and the experts read):
//!
//!   s(x) = m_scale m + sum_{j < k} v_scale_j (u_scale_j (u_j . x) + b_j) v_j
//!
//! with m, u_j, v_j int8 vectors of the model's width and k <= the file's rank. The ranks are nested (the fitter's output
//! directions in order of what they explain), so the first k of a rank-R file are its best rank-k sketch.
//!
//! File: a 256-byte header, then the records of every (layer, expert), layer-major:
//!   header: b"NSSTI\0\0\x01", layers, experts, dim, rank R, head floats H, first layer, ffn width, flags (u32 each), the model
//!   tag (64 bytes, zero padded), the fit's note (120 bytes), zeros
//!   record: H float32 (head), then int8 m, then (u_0, v_0), (u_1, v_1), ... (dim bytes each)
//!   head: [0] m_scale, [1] full (RMS of the expert's output over its samples), [2] samples, [3] reserved,
//!         [4 + 3j] u_scale_j, [5 + 3j] b_j, [6 + 3j] v_scale_j (j < R), [4 + 3R + k] left at rank k (k = 0..=R; k = 0 the mean
//!         alone; 1.0 where it is not known)
//! An expert the calibration never routed has a zero record: its sketch is zero (as cold skip), left 1, full 0.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const MAGIC: &[u8; 8] = b"NSSTI\0\0\x01";
pub const HEADER: usize = 256;
pub const MAX_RANK: usize = 16;

/// Head floats of a rank-R record: the fixed four, three a rank, R + 1 lefts, rounded up to 16 (64 bytes)
pub fn head_floats(rank: usize) -> usize {
    (4 + 3 * rank + rank + 1).next_multiple_of(16)
}

/// A record's bytes at rank R and width d
pub fn record_bytes(rank: usize, d: usize) -> usize {
    head_floats(rank) * 4 + (1 + 2 * rank) * d
}

/// The file header's fields
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    pub layers: usize,
    pub experts: usize,
    pub dim: usize,
    pub rank: usize,
    pub first_layer: usize,
    pub ffn: usize,
    pub tag: String,
    pub note: String,
}

impl Header {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(HEADER);
        b.extend_from_slice(MAGIC);
        for v in [self.layers, self.experts, self.dim, self.rank, head_floats(self.rank), self.first_layer, self.ffn, 0] {
            b.extend_from_slice(&(v as u32).to_le_bytes());
        }
        let mut put = |s: &str, n: usize| {
            let mut v = s.as_bytes().to_vec();
            v.truncate(n);
            v.resize(n, 0);
            b.extend(v);
        };
        put(&self.tag, 64);
        put(&self.note, 120);
        b.resize(HEADER, 0);
        b
    }

    pub fn parse(b: &[u8]) -> Result<Header, String> {
        if b.len() < HEADER || &b[..8] != MAGIC {
            return Err("not a stand-in file (NSSTI header)".into());
        }
        let u = |i: usize| u32::from_le_bytes(b[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize;
        let s = |a: usize, n: usize| String::from_utf8_lossy(&b[a..a + n]).trim_end_matches('\0').to_string();
        let h = Header { layers: u(0), experts: u(1), dim: u(2), rank: u(3), first_layer: u(5), ffn: u(6), tag: s(40, 64), note: s(104, 120) };
        if h.rank > MAX_RANK || u(4) != head_floats(h.rank) || h.dim == 0 || !h.dim.is_multiple_of(32) || h.experts == 0 || h.layers == 0 {
            return Err(format!("a stand-in header out of range: {h:?}, head floats {}", u(4)));
        }
        Ok(h)
    }
}

/// One record's decoded floats and vectors (the fitter writes these; tests read them back)
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Record {
    pub m_scale: f32,
    pub full: f32,
    pub samples: f32,
    /// per rank: (u_scale, b, v_scale)
    pub ranks: Vec<(f32, f32, f32)>,
    /// left at rank 0..=R
    pub left: Vec<f32>,
    pub m: Vec<i8>,
    /// per rank: (u, v)
    pub uv: Vec<(Vec<i8>, Vec<i8>)>,
}

impl Record {
    /// A zero record (an expert without samples): sketch zero, left 1
    pub fn zero(rank: usize, d: usize) -> Record {
        Record { m_scale: 0.0, full: 0.0, samples: 0.0, ranks: vec![(0.0, 0.0, 0.0); rank], left: vec![1.0; rank + 1], m: vec![0; d],
                 uv: (0..rank).map(|_| (vec![0; d], vec![0; d])).collect() }
    }

    pub fn to_bytes(&self, rank: usize, d: usize) -> Vec<u8> {
        let hf = head_floats(rank);
        let mut head = vec![0f32; hf];
        head[0] = self.m_scale;
        head[1] = self.full;
        head[2] = self.samples;
        for j in 0..rank {
            let (us, b, vs) = self.ranks.get(j).copied().unwrap_or_default();
            head[4 + 3 * j] = us;
            head[5 + 3 * j] = b;
            head[6 + 3 * j] = vs;
        }
        for k in 0..=rank {
            head[4 + 3 * rank + k] = self.left.get(k).copied().unwrap_or(1.0);
        }
        let mut out: Vec<u8> = head.iter().flat_map(|v| v.to_le_bytes()).collect();
        let vec = |v: &[i8], out: &mut Vec<u8>| {
            out.extend(v.iter().map(|x| *x as u8));
            out.resize(out.len() + d - v.len().min(d), 0);
        };
        vec(&self.m, &mut out);
        for j in 0..rank {
            match self.uv.get(j) {
                Some((u, v)) => {
                    vec(u, &mut out);
                    vec(v, &mut out);
                }
                None => out.resize(out.len() + 2 * d, 0),
            }
        }
        out
    }

    pub fn parse(b: &[u8], rank: usize, d: usize) -> Record {
        let hf = head_floats(rank);
        let f = |i: usize| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
        let v = |k: usize| b[hf * 4 + k * d..hf * 4 + (k + 1) * d].iter().map(|x| *x as i8).collect::<Vec<i8>>();
        Record { m_scale: f(0), full: f(1), samples: f(2), ranks: (0..rank).map(|j| (f(4 + 3 * j), f(5 + 3 * j), f(6 + 3 * j))).collect(),
                 left: (0..=rank).map(|k| f(4 + 3 * rank + k)).collect(), m: v(0), uv: (0..rank).map(|j| (v(1 + 2 * j), v(2 + 2 * j))).collect() }
    }
}

/// int8 of a vector by its largest magnitude: (values, scale) with v ~ scale * q
pub fn quant_i8(v: &[f32]) -> (Vec<i8>, f32) {
    let amax = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    if amax == 0.0 || !amax.is_finite() {
        return (vec![0; v.len()], 0.0);
    }
    let s = amax / 127.0;
    (v.iter().map(|x| (x / s).round().clamp(-127.0, 127.0) as i8).collect(), s)
}

// ---- the sketch's arithmetic (the engine's host path)

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_avx2(a: &[i8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(x.len()) / 32 * 32;
    let mut s = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i < n {
        for (k, acc) in s.iter_mut().enumerate() {
            let q = _mm_loadl_epi64(a.as_ptr().add(i + 8 * k) as *const __m128i);
            let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            *acc = _mm256_fmadd_ps(v, _mm256_loadu_ps(x.as_ptr().add(i + 8 * k)), *acc);
        }
        i += 32;
    }
    let t = _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), t);
    let mut r: f32 = lanes.iter().sum();
    for j in n..a.len().min(x.len()) {
        r += a[j] as f32 * x[j];
    }
    r
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_i8_avx2(c: f32, a: &[i8], y: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = a.len().min(y.len()) / 8 * 8;
    let cv = _mm256_set1_ps(c);
    let mut i = 0;
    while i < n {
        let q = _mm_loadl_epi64(a.as_ptr().add(i) as *const __m128i);
        let v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
        let o = y.as_mut_ptr().add(i);
        _mm256_storeu_ps(o, _mm256_fmadd_ps(cv, v, _mm256_loadu_ps(o)));
        i += 8;
    }
    for j in n..a.len().min(y.len()) {
        y[j] += c * a[j] as f32;
    }
}

fn simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *V.get_or_init(|| std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// sum a[i] x[i]
pub fn dot_i8(a: &[i8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd() {
        // SAFETY: the CPU has AVX2 and FMA (checked); the loads stay within both slices' common length
        return unsafe { dot_i8_avx2(a, x) };
    }
    a.iter().zip(x).map(|(q, v)| *q as f32 * v).sum()
}

/// y += c a
pub fn axpy_i8(c: f32, a: &[i8], y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if simd() {
        // SAFETY: as dot_i8
        unsafe { axpy_i8_avx2(c, a, y) };
        return;
    }
    for (o, q) in y.iter_mut().zip(a) {
        *o += c * *q as f32;
    }
}

/// The stand-ins in memory: each record's head and its first `ranks` ranks (a file of a higher rank read at a lower one)
pub struct Standins {
    pub header: Header,
    /// the ranks used (<= header.rank)
    pub ranks: usize,
    /// bytes a record in memory: the file's head, m and the ranks used
    rec: usize,
    data: Vec<u8>,
    /// per (layer, expert): full / the layer's median (vital experts: >= VITAL)
    might: Vec<f32>,
}

/// An expert whose typical output is at least this many times its layer's median is vital: always the real one
/// (LocalMaxxer's VITAL)
pub const VITAL: f32 = 8.0;

impl Standins {
    /// The file at `path` for a model of `layers` x `experts` x `dim`, read at `ranks` (None: the file's rank)
    pub fn load(path: &Path, layers: usize, experts: usize, dim: usize, ranks: Option<usize>) -> Result<Standins, String> {
        let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut hb = vec![0u8; HEADER];
        f.read_exact(&mut hb).map_err(|e| format!("{}: {e}", path.display()))?;
        let h = Header::parse(&hb)?;
        if h.experts != experts || h.dim != dim || h.first_layer + h.layers < layers || h.first_layer != 0 {
            return Err(format!("{}: stand-ins for {} layers x {} experts x {} wide, this model {layers} x {experts} x {dim}", path.display(), h.layers, h.experts, h.dim));
        }
        let want = f.metadata().map_err(|e| e.to_string())?.len() as usize;
        let file_rec = record_bytes(h.rank, h.dim);
        if want != HEADER + h.layers * h.experts * file_rec {
            return Err(format!("{}: {want} bytes, the header says {}", path.display(), HEADER + h.layers * h.experts * file_rec));
        }
        let ranks = ranks.unwrap_or(h.rank).min(h.rank);
        let hf = head_floats(h.rank);
        let rec = hf * 4 + (1 + 2 * ranks) * h.dim;
        let n = layers * experts;
        let mut data = vec![0u8; n * rec];
        let mut buf = vec![0u8; file_rec * 64];
        let mut at = 0;
        while at < n {
            let k = (n - at).min(64);
            f.read_exact(&mut buf[..k * file_rec]).map_err(|e| format!("{}: {e}", path.display()))?;
            for i in 0..k {
                data[(at + i) * rec..(at + i + 1) * rec].copy_from_slice(&buf[i * file_rec..i * file_rec + rec]);
            }
            at += k;
        }
        let mut s = Standins { header: h, ranks, rec, data, might: Vec::new() };
        s.might = (0..layers).flat_map(|l| {
            let full: Vec<f32> = (0..experts).map(|e| s.full(l, e)).collect();
            let mut seen: Vec<f32> = full.iter().copied().filter(|v| *v > 0.0).collect();
            seen.sort_by(f32::total_cmp);
            let mid = seen.get(seen.len() / 2).copied().unwrap_or(0.0).max(1e-20);
            full.into_iter().map(move |f| f / mid)
        }).collect();
        Ok(s)
    }

    /// From records in memory (tests)
    pub fn from_records(h: Header, recs: &[Record]) -> Standins {
        let mut file = Vec::new();
        for r in recs {
            file.extend(r.to_bytes(h.rank, h.dim));
        }
        let rec = record_bytes(h.rank, h.dim);
        let n = recs.len();
        let mut s = Standins { ranks: h.rank, rec, data: file, might: Vec::new(), header: h };
        let experts = s.header.experts;
        s.might = (0..n / experts).flat_map(|l| {
            let full: Vec<f32> = (0..experts).map(|e| s.full(l, e)).collect();
            let mut seen: Vec<f32> = full.iter().copied().filter(|v| *v > 0.0).collect();
            seen.sort_by(f32::total_cmp);
            let mid = seen.get(seen.len() / 2).copied().unwrap_or(0.0).max(1e-20);
            full.into_iter().map(move |f| f / mid)
        }).collect();
        s
    }

    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    fn at(&self, l: usize, e: usize) -> Option<&[u8]> {
        let k = l.checked_mul(self.header.experts)?.checked_add(e)?;
        if e >= self.header.experts {
            return None;
        }
        self.data.get(k * self.rec..(k + 1) * self.rec)
    }
    fn head(&self, l: usize, e: usize, i: usize) -> f32 {
        self.at(l, e).map_or(0.0, |r| f32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap()))
    }
    fn vec(&self, r: &[u8], k: usize) -> &[i8] {
        let o = head_floats(self.header.rank) * 4 + k * self.header.dim;
        let b = &r[o..o + self.header.dim];
        // SAFETY: i8 and u8 have the same size and alignment
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const i8, b.len()) }
    }

    /// How much of the expert's output the sketch at the ranks used misses (1 when not known)
    pub fn left(&self, l: usize, e: usize) -> f32 {
        if self.at(l, e).is_none() {
            return 1.0;
        }
        let v = self.head(l, e, 4 + 3 * self.header.rank + self.ranks);
        if v.is_finite() && v > 0.0 { v.min(4.0) } else { 1.0 }
    }
    pub fn full(&self, l: usize, e: usize) -> f32 {
        self.head(l, e, 1)
    }
    /// The expert's output is at least VITAL times its layer's median
    pub fn vital(&self, l: usize, e: usize) -> bool {
        self.might.get(l * self.header.experts + e).is_some_and(|m| *m >= VITAL)
    }
    /// The vital experts of layer l
    pub fn vitals(&self, l: usize) -> Vec<usize> {
        (0..self.header.experts).filter(|e| self.vital(l, *e)).collect()
    }

    /// y += c s(x) for expert e of layer l (nothing for an expert out of range)
    pub fn add(&self, l: usize, e: usize, x: &[f32], c: f32, y: &mut [f32]) {
        let Some(r) = self.at(l, e) else { return };
        let d = self.header.dim;
        if x.len() < d || y.len() < d {
            return;
        }
        let f = |i: usize| f32::from_le_bytes(r[4 * i..4 * i + 4].try_into().unwrap());
        let ms = f(0);
        if ms != 0.0 {
            axpy_i8(c * ms, self.vec(r, 0), &mut y[..d]);
        }
        for j in 0..self.ranks {
            let (us, b, vs) = (f(4 + 3 * j), f(5 + 3 * j), f(6 + 3 * j));
            if vs == 0.0 {
                continue;
            }
            let z = us * dot_i8(self.vec(r, 1 + 2 * j), &x[..d]) + b;
            if z.is_finite() {
                axpy_i8(c * vs * z, self.vec(r, 2 + 2 * j), &mut y[..d]);
            }
        }
    }

    /// s(x) for expert e of layer l, as a new row
    pub fn sketch(&self, l: usize, e: usize, x: &[f32], c: f32) -> Vec<f32> {
        let mut y = vec![0f32; self.header.dim];
        self.add(l, e, x, c, &mut y);
        y
    }
}

// ---- the per-expert decision

/// Where a routed expert's weights are when its layer runs
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Where {
    Vram,
    /// the pinned host tier
    Host,
    /// a read ahead of it finished: its bytes are in a pinned staging slot (only a copy up away)
    Warm,
    /// a read ahead of it is on its way
    Reading,
    /// only the file
    File,
}

/// The rule's settings (the switches' values)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    /// a file expert (or one still being read) whose share is under this for every token is a stand-in
    pub thr: f32,
    /// ... with at most this many tokens (prompt passes; usize::MAX in decode)
    pub max_tokens: usize,
    /// a host-tier (or warm) expert whose share is under this for every token is a stand-in (0: never)
    pub keep: f32,
    /// the share is w^2 * left normalized per token (else w over the layer's weight sum, cold skip's)
    pub prio: bool,
    /// anchor tokens and vital experts are always the real ones
    pub anchors: bool,
    /// an expert still being read ahead counts as a file one (else it is waited for)
    pub reading_is_file: bool,
}

/// Per token, each routed expert's share (the token's picks: (expert, weight)); `left` by expert; `scale` the weights' sum
/// (the model's expert_scale: the routing weights of a token sum to it)
pub fn shares(picks: &[(usize, f32)], left: impl Fn(usize) -> f32, scale: f32, prio: bool) -> Vec<f32> {
    if prio {
        let p: Vec<f32> = picks.iter().map(|(e, w)| w * w * left(*e)).collect();
        let s: f32 = p.iter().sum::<f32>().max(1e-30);
        p.into_iter().map(|v| v / s).collect()
    } else {
        picks.iter().map(|(_, w)| w / scale.max(1e-30)).collect()
    }
}

/// Which of a layer's routed experts are stood in: `lists` each expert's (token, weight) pairs (expert order as the
/// engine's), `wheres` each expert's place, `share_of(k, i)` the share of the i-th pair of list k, `vital(k)`, `anchor(token)`.
/// None is stood in when all would be (a pass multiplies at least one real expert).
pub fn decide(rule: &Rule, lists: &[Vec<(i32, f32)>], wheres: &[Where], share_of: impl Fn(usize, usize) -> f32, vital: impl Fn(usize) -> bool,
              anchor: impl Fn(usize) -> bool) -> Vec<bool> {
    let mut out = vec![false; lists.len()];
    for (k, list) in lists.iter().enumerate() {
        if rule.anchors && (vital(k) || list.iter().any(|(t, _)| anchor(*t as usize))) {
            continue;
        }
        let bar = match wheres.get(k).copied().unwrap_or(Where::Vram) {
            Where::Vram => continue,
            Where::Host | Where::Warm => rule.keep,
            Where::Reading if !rule.reading_is_file => continue,
            Where::Reading | Where::File => {
                if list.len() > rule.max_tokens {
                    continue;
                }
                rule.thr
            }
        };
        if bar > 0.0 && (0..list.len()).all(|i| share_of(k, i) < bar) {
            out[k] = true;
        }
    }
    if !out.is_empty() && out.iter().all(|s| *s) {
        out.fill(false);
    }
    out
}

/// An anchor token (LocalMaxxer's attention-sink rule): position < 2, or from layer 2 on, a state whose cosine with the first
/// token's state at that layer is over 0.25
pub fn is_anchor(layer: usize, pos: usize, x: Option<&[f32]>, first: Option<&[f32]>) -> bool {
    if pos < 2 {
        return true;
    }
    if layer < 2 {
        return false;
    }
    match (x, first) {
        (Some(x), Some(f)) if x.len() == f.len() => {
            let (mut xy, mut xx, mut yy) = (0f64, 0f64, 0f64);
            for (a, b) in x.iter().zip(f) {
                xy += (*a as f64) * (*b as f64);
                xx += (*a as f64) * (*a as f64);
                yy += (*b as f64) * (*b as f64);
            }
            xy / (xx * yy).sqrt().max(1e-30) > 0.25
        }
        _ => false,
    }
}

// ---- the capture of expert inputs and outputs (NS_GLM_STI_CAPTURE=DIR): the fitter's data

pub const CAP_MAGIC: u32 = 0x4349_5453; // "STIC"

pub fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return 0x7fc0;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
pub fn from_bf16(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

/// One layer pass's block: its rows' FFN inputs, the routing (each expert's tokens and weights, expert order) and every
/// routed expert's output row (the products' rows, unweighted, in the lists' order)
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Block {
    /// the text it came from (a count of session resets) and its first position
    pub seq: u64,
    pub pos0: u64,
    pub d: usize,
    pub lists: Vec<(u32, Vec<(u32, f32)>)>,
    /// t x d and total x d, bf16
    pub x: Vec<u16>,
    pub y: Vec<u16>,
}

impl Block {
    pub fn rows(&self) -> usize {
        self.x.len() / self.d.max(1)
    }
    pub fn write_to(&self, w: &mut impl Write) -> std::io::Result<()> {
        let total: usize = self.lists.iter().map(|l| l.1.len()).sum();
        let mut b: Vec<u8> = Vec::with_capacity(48 + (self.x.len() + self.y.len()) * 2);
        b.extend(CAP_MAGIC.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend(self.seq.to_le_bytes());
        b.extend(self.pos0.to_le_bytes());
        for v in [self.rows(), self.lists.len(), total, self.d] {
            b.extend((v as u32).to_le_bytes());
        }
        for (e, l) in &self.lists {
            b.extend(e.to_le_bytes());
            b.extend((l.len() as u32).to_le_bytes());
            for (t, wt) in l {
                b.extend(t.to_le_bytes());
                b.extend(wt.to_le_bytes());
            }
        }
        b.extend(self.x.iter().flat_map(|v| v.to_le_bytes()));
        b.extend(self.y.iter().flat_map(|v| v.to_le_bytes()));
        w.write_all(&b)
    }

    /// The next block (None at the end)
    pub fn read_from(r: &mut impl Read) -> std::io::Result<Option<Block>> {
        let mut h = [0u8; 40];
        match r.read_exact(&mut h) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(e),
        }
        let u = |i: usize| u32::from_le_bytes(h[i..i + 4].try_into().unwrap());
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        if u(0) != CAP_MAGIC || u(4) != 1 {
            return Err(bad("not a stand-in capture block"));
        }
        let seq = u64::from_le_bytes(h[8..16].try_into().unwrap());
        let pos0 = u64::from_le_bytes(h[16..24].try_into().unwrap());
        let (t, nl, total, d) = (u(24) as usize, u(28) as usize, u(32) as usize, u(36) as usize);
        if d == 0 || d > 1 << 16 || t > 1 << 20 || total > 1 << 24 || nl > 1 << 16 {
            return Err(bad("a capture block out of range"));
        }
        // a block cut short (a capture stopped while writing it) ends the file
        let mut body = || -> std::io::Result<Block> {
            let mut lists = Vec::with_capacity(nl);
            let mut n = 0;
            for _ in 0..nl {
                let mut a = [0u8; 8];
                r.read_exact(&mut a)?;
                let (e, len) = (u32::from_le_bytes(a[..4].try_into().unwrap()), u32::from_le_bytes(a[4..].try_into().unwrap()) as usize);
                if len > t {
                    return Err(bad("a capture list longer than its rows"));
                }
                let mut p = vec![0u8; len * 8];
                r.read_exact(&mut p)?;
                lists.push((e, p.chunks_exact(8).map(|c| (u32::from_le_bytes(c[..4].try_into().unwrap()), f32::from_le_bytes(c[4..].try_into().unwrap()))).collect()));
                n += len;
            }
            if n != total {
                return Err(bad("a capture block's lists do not add up to its rows"));
            }
            let mut read16 = |k: usize| -> std::io::Result<Vec<u16>> {
                let mut b = vec![0u8; k * 2];
                r.read_exact(&mut b)?;
                Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
            };
            let x = read16(t * d)?;
            let y = read16(total * d)?;
            Ok(Block { seq, pos0, d, lists, x, y })
        };
        match body() {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e),
        }
    }
}

/// The capture's writer: a file a layer (L<nn>.bin) in its folder, appended to
pub struct Capture {
    dir: PathBuf,
    files: Mutex<HashMap<u64, std::io::BufWriter<std::fs::File>>>,
    pub seq: std::sync::atomic::AtomicU64,
}

impl Capture {
    pub fn open(dir: &Path) -> Result<Capture, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        Ok(Capture { dir: dir.to_path_buf(), files: Mutex::new(HashMap::new()), seq: std::sync::atomic::AtomicU64::new(0) })
    }
    pub fn layer_file(dir: &Path, l: u64) -> PathBuf {
        dir.join(format!("L{l:02}.bin"))
    }
    /// One layer pass: x (t x d floats), the lists (expert order), y (the lists' rows x d floats)
    pub fn write(&self, l: u64, pos0: u64, lists: &[(u32, Vec<(u32, f32)>)], x: &[f32], y: &[f32], d: usize) -> Result<(), String> {
        let b = Block { seq: self.seq.load(std::sync::atomic::Ordering::Relaxed), pos0, d, lists: lists.to_vec(), x: x.iter().map(|v| bf16(*v)).collect(),
                        y: y.iter().map(|v| bf16(*v)).collect() };
        let mut fs = self.files.lock().unwrap();
        let f = match fs.entry(l) {
            std::collections::hash_map::Entry::Occupied(o) => o.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                let p = Self::layer_file(&self.dir, l);
                let file = std::fs::OpenOptions::new().create(true).append(true).open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
                v.insert(std::io::BufWriter::with_capacity(8 << 20, file))
            }
        };
        b.write_to(f).map_err(|e| format!("capture layer {l}: {e}"))
    }
    pub fn flush(&self) {
        for f in self.files.lock().unwrap().values_mut() {
            let _ = f.flush();
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hdr(rank: usize, d: usize, experts: usize, layers: usize) -> Header {
        Header { layers, experts, dim: d, rank, first_layer: 0, ffn: 64, tag: "test".into(), note: "n".into() }
    }

    #[test]
    fn the_header_reads_back_and_refuses_others() {
        let h = hdr(4, 64, 3, 2);
        let b = h.to_bytes();
        assert_eq!(b.len(), HEADER);
        assert_eq!(Header::parse(&b).unwrap(), h);
        let mut bad = b.clone();
        bad[0] = b'X';
        assert!(Header::parse(&bad).is_err());
        let mut bad = b;
        bad[20] = 99; // rank out of range
        assert!(Header::parse(&bad).is_err());
    }

    #[test]
    fn record_sizes_follow_the_rank() {
        assert_eq!(head_floats(2), 16);
        assert_eq!(head_floats(4), 32);
        assert_eq!(head_floats(8), 48);
        // LocalMaxxer's rank-4 record is 46 KB at 5120; ours carries the lefts too
        assert_eq!(record_bytes(4, 5120), 128 + 9 * 5120);
        assert_eq!(record_bytes(2, 5120), 64 + 5 * 5120);
    }

    fn rec_of(d: usize, rank: usize, seed: u32) -> Record {
        let mut s = seed.wrapping_mul(2654435761) | 1;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            ((s % 255) as i32 - 127) as i8
        };
        Record { m_scale: 0.01, full: 2.0 + seed as f32, samples: 10.0, ranks: (0..rank).map(|j| (0.002 * (j + 1) as f32, 0.1, 0.03)).collect(),
                 left: (0..=rank).map(|k| 1.0 - 0.1 * k as f32).collect(), m: (0..d).map(|_| r()).collect(), uv: (0..rank).map(|_| ((0..d).map(|_| r()).collect(), (0..d).map(|_| r()).collect())).collect() }
    }

    #[test]
    fn a_record_reads_back() {
        let r = rec_of(64, 4, 3);
        let b = r.to_bytes(4, 64);
        assert_eq!(b.len(), record_bytes(4, 64));
        assert_eq!(Record::parse(&b, 4, 64), r);
    }

    #[test]
    fn the_sketch_is_the_formula_and_ranks_are_a_prefix() {
        let d = 64;
        let r = rec_of(d, 4, 1);
        let s = Standins::from_records(hdr(4, d, 1, 1), std::slice::from_ref(&r));
        let x: Vec<f32> = (0..d).map(|i| ((i * 7) % 11) as f32 * 0.1 - 0.5).collect();
        let want = |k: usize| -> Vec<f32> {
            let mut y: Vec<f32> = r.m.iter().map(|q| r.m_scale * *q as f32).collect();
            for j in 0..k {
                let (us, b, vs) = r.ranks[j];
                let z = us * r.uv[j].0.iter().zip(&x).map(|(q, v)| *q as f32 * v).sum::<f32>() + b;
                for (o, q) in y.iter_mut().zip(&r.uv[j].1) {
                    *o += vs * z * *q as f32;
                }
            }
            y
        };
        let got = s.sketch(0, 0, &x, 1.0);
        for (a, b) in got.iter().zip(want(4)) {
            assert!((a - b).abs() < 1e-4 * (1.0 + b.abs()), "{a} {b}");
        }
        // scaled
        let half = s.sketch(0, 0, &x, 0.5);
        assert!((half[3] - 0.5 * got[3]).abs() < 1e-5);
        // the same file read at rank 2 (from bytes as the engine's load does)
        let dir = std::env::temp_dir().join(format!("sti-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("s.bin");
        let mut f = hdr(4, d, 1, 1).to_bytes();
        f.extend(r.to_bytes(4, d));
        std::fs::write(&p, &f).unwrap();
        let s2 = Standins::load(&p, 1, 1, d, Some(2)).unwrap();
        assert_eq!(s2.ranks, 2);
        for (a, b) in s2.sketch(0, 0, &x, 1.0).iter().zip(want(2)) {
            assert!((a - b).abs() < 1e-4 * (1.0 + b.abs()), "{a} {b}");
        }
        assert!((s2.left(0, 0) - 0.8).abs() < 1e-6);
        assert!((s.left(0, 0) - 0.6).abs() < 1e-6);
        // a wrong shape is refused
        assert!(Standins::load(&p, 1, 2, d, None).is_err());
        std::fs::remove_dir_all(&dir).ok();
        // out of range: nothing added, left 1
        assert_eq!(s.sketch(0, 5, &x, 1.0), vec![0.0; d]);
        assert_eq!(s.left(3, 0), 1.0);
    }

    #[test]
    fn simd_and_scalar_agree() {
        let a: Vec<i8> = (0..100i32).map(|i| ((i * 37) % 255) as u8 as i8).collect();
        let x: Vec<f32> = (0..100).map(|i| (i as f32 * 0.37).sin()).collect();
        let scalar: f32 = a.iter().zip(&x).map(|(q, v)| *q as f32 * v).sum();
        assert!((dot_i8(&a, &x) - scalar).abs() < 1e-3);
        let mut y = x.clone();
        axpy_i8(0.5, &a, &mut y);
        for i in 0..100 {
            assert!((y[i] - (x[i] + 0.5 * a[i] as f32)).abs() < 1e-5);
        }
    }

    #[test]
    fn quant_keeps_the_largest_and_zero() {
        let (q, s) = quant_i8(&[0.0, 1.0, -2.0, 0.5]);
        assert_eq!(q[2], -127);
        assert!((s - 2.0 / 127.0).abs() < 1e-7);
        assert_eq!(quant_i8(&[0.0; 4]), (vec![0; 4], 0.0));
    }

    #[test]
    fn vital_is_eight_times_the_median() {
        let d = 32;
        let mut recs: Vec<Record> = (0..5).map(|_| Record::zero(2, d)).collect();
        for (i, f) in [1.0, 1.2, 0.9, 9.0, 0.0].iter().enumerate() {
            recs[i].full = *f;
        }
        let s = Standins::from_records(hdr(2, d, 5, 1), &recs);
        // median of the seen (0.9 1.0 1.2 9.0) is 1.2: 9.0 / 1.2 < 8; with a bigger one it is vital
        assert!(s.vitals(0).is_empty());
        recs[3].full = 10.0;
        let s = Standins::from_records(hdr(2, d, 5, 1), &recs);
        assert_eq!(s.vitals(0), vec![3]);
    }

    #[test]
    fn shares_by_weight_or_by_priority() {
        let picks = [(0usize, 1.0f32), (1, 0.4), (2, 0.1)];
        let w = shares(&picks, |_| 1.0, 1.5, false);
        assert!((w[0] - 1.0 / 1.5).abs() < 1e-6);
        let p = shares(&picks, |e| if e == 2 { 4.0 } else { 1.0 }, 1.5, true);
        // w^2 left: 1, 0.16, 0.04 -> normalized
        let s = 1.0 + 0.16 + 0.04;
        assert!((p[0] - 1.0 / s).abs() < 1e-6 && (p[2] - 0.04 / s).abs() < 1e-6);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn the_decision_rule() {
        let rule = Rule { thr: 0.2, max_tokens: usize::MAX, keep: 0.0, prio: false, anchors: true, reading_is_file: true };
        // five experts, one token each, shares 0.5 0.1 0.1 0.1 0.05
        let lists: Vec<Vec<(i32, f32)>> = (0..5).map(|_| vec![(0, 0.0)]).collect();
        let share = [0.5, 0.1, 0.1, 0.1, 0.05];
        let wh = [Where::Vram, Where::File, Where::Host, Where::Reading, Where::Warm];
        let d = decide(&rule, &lists, &wh, |k, _| share[k], |_| false, |_| false);
        assert_eq!(d, vec![false, true, false, true, false]);
        // host and warm experts under keep
        let d = decide(&Rule { keep: 0.08, ..rule }, &lists, &wh, |k, _| share[k], |_| false, |_| false);
        assert_eq!(d, vec![false, true, false, true, true]);
        // a read on its way waited for
        let d = decide(&Rule { reading_is_file: false, ..rule }, &lists, &wh, |k, _| share[k], |_| false, |_| false);
        assert_eq!(d, vec![false, true, false, false, false]);
        // vital experts and anchor tokens are real
        let d = decide(&rule, &lists, &wh, |k, _| share[k], |k| k == 1, |_| false);
        assert_eq!(d, vec![false, false, false, true, false]);
        let d = decide(&rule, &lists, &wh, |k, _| share[k], |_| false, |t| t == 0);
        assert_eq!(d, vec![false; 5]);
        // ... unless the anchors' rule is off
        let d = decide(&Rule { anchors: false, ..rule }, &lists, &wh, |k, _| share[k], |k| k == 1, |_| true);
        assert_eq!(d, vec![false, true, false, true, false]);
        // a list of two tokens: every share under the bar; a prompt's token limit
        let two = vec![vec![(0, 0.0), (1, 0.0)], vec![(0, 0.0)]];
        let d = decide(&rule, &two, &[Where::File, Where::Vram], |k, i| if k == 0 && i == 1 { 0.3 } else { 0.1 }, |_| false, |_| false);
        assert_eq!(d, vec![false, false]);
        let d = decide(&Rule { max_tokens: 1, ..rule }, &two, &[Where::File, Where::Vram], |_, _| 0.1, |_| false, |_| false);
        assert_eq!(d, vec![false, false]);
        // all would be stood in: none is
        let d = decide(&rule, &lists[..2], &[Where::File, Where::File], |_, _| 0.1, |_| false, |_| false);
        assert_eq!(d, vec![false, false]);
    }

    #[test]
    fn anchors_are_the_first_positions_and_sink_like_states() {
        assert!(is_anchor(0, 0, None, None));
        assert!(is_anchor(30, 1, None, None));
        assert!(!is_anchor(1, 5, Some(&[1.0, 0.0]), Some(&[1.0, 0.0])));
        assert!(is_anchor(2, 5, Some(&[1.0, 0.1]), Some(&[1.0, 0.0])));
        assert!(!is_anchor(2, 5, Some(&[0.0, 1.0]), Some(&[1.0, 0.0])));
        assert!(!is_anchor(2, 5, None, Some(&[1.0, 0.0])));
    }

    #[test]
    fn a_capture_block_reads_back() {
        let b = Block { seq: 3, pos0: 17, d: 4, lists: vec![(5, vec![(0, 0.5)]), (9, vec![(0, 0.25), (1, 0.75)])],
                        x: [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].iter().map(|v| bf16(*v)).collect(),
                        y: (0..12).map(|i| bf16(i as f32 * 0.5)).collect() };
        let mut v = Vec::new();
        b.write_to(&mut v).unwrap();
        b.write_to(&mut v).unwrap();
        let mut r = std::io::Cursor::new(v);
        assert_eq!(Block::read_from(&mut r).unwrap().unwrap(), b);
        assert_eq!(Block::read_from(&mut r).unwrap().unwrap(), b);
        assert!(Block::read_from(&mut r).unwrap().is_none());
        // a second block cut short reads as the end
        let mut v = Vec::new();
        b.write_to(&mut v).unwrap();
        let one = v.len();
        b.write_to(&mut v).unwrap();
        v.truncate(one + 50);
        let mut r = std::io::Cursor::new(v);
        assert_eq!(Block::read_from(&mut r).unwrap().unwrap(), b);
        assert!(Block::read_from(&mut r).unwrap().is_none());
        assert_eq!(from_bf16(bf16(1.5)), 1.5);
        assert!((from_bf16(bf16(0.1)) - 0.1).abs() < 1e-3);
    }
}
