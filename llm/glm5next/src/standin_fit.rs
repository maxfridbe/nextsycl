//! The stand-ins' fitter (`nextsycl llm standins-fit`): our own method (LocalMaxxer ships its stand-ins prebuilt, without a
//! fitter; this is a copy of the deepseek41 engine's, its samples' weights taken as shares of their token's routing weight).
//! Data: the capture of an exact run (`NS_GLM_STI_CAPTURE=DIR`: every layer pass's FFN inputs, routing and each
//! routed expert's output rows, `standin::Block`).
//!
//! Per expert, its samples (x_i, y_i) - the FFN inputs it was routed and its own outputs, unweighted - and a reduced-rank
//! ridge regression of y on x (centered), solved in the samples' dual (n x n: an expert has far fewer samples than the width):
//!
//!   K = Xc Xc^T, S = K + lambda I (lambda = rho tr(K) / n), F = I - lambda S^-1 (the ridge fit's hat matrix K S^-1)
//!   the ridge fit's outputs Yhat = F Yc; their top-R principal directions from M = Yhat Yhat^T = F (Yc Yc^T) F (subspace iteration)
//!   rank j: v_j = Yc^T F p_j / |.| (the output direction), u_j = Xc^T S^-1 (Yc v_j) (the ridge coefficient of y . v_j on x)
//!   s(x) = mean(y) + sum_j v_j (u_j . (x - mean(x)))
//!
//! The ranks are nested (the first k of a fit are its best rank-k one). Rare experts: the ridge term carries the few samples,
//! under MIN_RANKED samples the mean alone (shrunk by n / (n + 2)), none: a zero record (left 1, the sketch zero as cold skip).
//! Held out: the texts with seq % 8 == 7 (whole texts, so the held-out error is on text the fit never saw); "left" in the file
//! is the held-out sqrt(sum |y - s(x)|^2 / sum |y|^2) of the expert (its layer's when it has too few held-out samples), and the
//! final fit takes every sample.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::standin::{self, Block, Header, Record};

/// Under this many samples an expert's sketch is its mean only
pub const MIN_RANKED: usize = 8;

// ---- dense helpers

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tile2x4(a0: *const f32, a1: *const f32, b: [*const f32; 4], d: usize) -> [f32; 8] {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let mut k = 0;
    while k + 8 <= d {
        let x0 = _mm256_loadu_ps(a0.add(k));
        let x1 = _mm256_loadu_ps(a1.add(k));
        for j in 0..4 {
            let y = _mm256_loadu_ps(b[j].add(k));
            acc[j] = _mm256_fmadd_ps(x0, y, acc[j]);
            acc[4 + j] = _mm256_fmadd_ps(x1, y, acc[4 + j]);
        }
        k += 8;
    }
    let mut out = [0f32; 8];
    for (i, a) in acc.iter().enumerate() {
        let mut l = [0f32; 8];
        _mm256_storeu_ps(l.as_mut_ptr(), *a);
        out[i] = l.iter().sum();
    }
    for kk in k..d {
        for j in 0..4 {
            out[j] += *a0.add(kk) * *b[j].add(kk);
            out[4 + j] += *a1.add(kk) * *b[j].add(kk);
        }
    }
    out
}

fn dotf(a: &[f32], b: &[f32]) -> f32 {
    // four partial sums (vectorizes; the order is fixed)
    let mut s = [0f32; 8];
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= n {
        for k in 0..8 {
            s[k] += a[i + k] * b[i + k];
        }
        i += 8;
    }
    let mut r: f32 = s.iter().sum();
    while i < n {
        r += a[i] * b[i];
        i += 1;
    }
    r
}

fn avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// A B^T (A na x d, B nb x d, rows contiguous) as float64; `sym`: A is B, only the lower blocks computed and mirrored
pub fn abt(a: &[f32], na: usize, b: &[f32], nb: usize, d: usize, sym: bool) -> Vec<f64> {
    let mut c = vec![0f64; na * nb];
    let fast = avx2();
    let row = |m: &[f32], i: usize| -> *const f32 { m[i * d..].as_ptr() };
    // panels of 8 rows of A against quads of B's rows
    let mut i0 = 0;
    while i0 < na {
        let i1 = (i0 + 8).min(na);
        let mut j0 = 0;
        while j0 < nb {
            let j1 = (j0 + 4).min(nb);
            if sym && j0 >= i1 {
                break;
            }
            let mut i = i0;
            while i < i1 {
                if fast && i + 2 <= i1 && j1 - j0 == 4 {
                    #[cfg(target_arch = "x86_64")]
                    {
                        // SAFETY: rows i, i + 1 of A and j0..j0 + 4 of B exist and are d floats long; AVX2 and FMA checked
                        let t = unsafe { tile2x4(row(a, i), row(a, i + 1), [row(b, j0), row(b, j0 + 1), row(b, j0 + 2), row(b, j0 + 3)], d) };
                        for j in 0..4 {
                            c[i * nb + j0 + j] = t[j] as f64;
                            c[(i + 1) * nb + j0 + j] = t[4 + j] as f64;
                        }
                    }
                    i += 2;
                } else {
                    for j in j0..j1 {
                        c[i * nb + j] = dotf(&a[i * d..(i + 1) * d], &b[j * d..(j + 1) * d]) as f64;
                    }
                    i += 1;
                }
            }
            j0 = j1;
        }
        i0 = i1;
    }
    if sym {
        for i in 0..na {
            for j in 0..i {
                c[j * nb + i] = c[i * nb + j];
            }
        }
    }
    c
}

/// The lower Cholesky factor of a symmetric positive definite n x n matrix (None: not positive definite)
pub fn cholesky(s: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut v = s[i * n + j];
            for k in 0..j {
                v -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if v <= 0.0 || !v.is_finite() {
                    return None;
                }
                l[i * n + i] = v.sqrt();
            } else {
                l[i * n + j] = v / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// S^-1 B for S = L L^T (B n x m, row-major), in place
pub fn chol_solve(l: &[f64], n: usize, b: &mut [f64], m: usize) {
    for i in 0..n {
        let (done, rest) = b.split_at_mut(i * m);
        let bi = &mut rest[..m];
        for k in 0..i {
            let f = l[i * n + k];
            if f != 0.0 {
                for (x, y) in bi.iter_mut().zip(&done[k * m..(k + 1) * m]) {
                    *x -= f * y;
                }
            }
        }
        let p = 1.0 / l[i * n + i];
        bi.iter_mut().for_each(|x| *x *= p);
    }
    for i in (0..n).rev() {
        let (head, tail) = b.split_at_mut((i + 1) * m);
        let bi = &mut head[i * m..];
        for k in i + 1..n {
            let f = l[k * n + i];
            if f != 0.0 {
                for (x, y) in bi.iter_mut().zip(&tail[(k - i - 1) * m..(k - i) * m]) {
                    *x -= f * y;
                }
            }
        }
        let p = 1.0 / l[i * n + i];
        bi.iter_mut().for_each(|x| *x *= p);
    }
}

/// The eigenvalues and vectors (columns of the returned n x n, row-major) of a small symmetric matrix, by cyclic Jacobi,
/// largest first
pub fn jacobi(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..60 {
        let off: f64 = (0..n).flat_map(|i| (0..n).filter(move |j| *j != i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j] * a[i * n + j]).sum();
        let diag: f64 = (0..n).map(|i| a[i * n + i] * a[i * n + i]).sum();
        if off <= 1e-24 * diag.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|x, y| a[y * n + y].total_cmp(&a[x * n + x]));
    let vals: Vec<f64> = order.iter().map(|&i| a[i * n + i]).collect();
    let mut vecs = vec![0f64; n * n];
    for (c, &i) in order.iter().enumerate() {
        for k in 0..n {
            vecs[k * n + c] = v[k * n + i];
        }
    }
    (vals, vecs)
}

/// m x n row-major times n x b
fn matmul(a: &[f64], m: usize, n: usize, b: &[f64], bc: usize) -> Vec<f64> {
    let mut c = vec![0f64; m * bc];
    for i in 0..m {
        for k in 0..n {
            let f = a[i * n + k];
            if f != 0.0 {
                for (x, y) in c[i * bc..(i + 1) * bc].iter_mut().zip(&b[k * bc..(k + 1) * bc]) {
                    *x += f * y;
                }
            }
        }
    }
    c
}

/// Orthonormal columns (n x b, row-major) by modified Gram-Schmidt; a column that vanishes is replaced by a unit vector
fn orthonormalize(v: &mut [f64], n: usize, b: usize) {
    for j in 0..b {
        for k in 0..j {
            let d: f64 = (0..n).map(|i| v[i * b + j] * v[i * b + k]).sum();
            for i in 0..n {
                v[i * b + j] -= d * v[i * b + k];
            }
        }
        let nr: f64 = (0..n).map(|i| v[i * b + j] * v[i * b + j]).sum::<f64>().sqrt();
        if nr < 1e-12 {
            for i in 0..n {
                v[i * b + j] = if i == j % n { 1.0 } else { 0.0 };
            }
            for k in 0..j {
                let d: f64 = (0..n).map(|i| v[i * b + j] * v[i * b + k]).sum();
                for i in 0..n {
                    v[i * b + j] -= d * v[i * b + k];
                }
            }
            let nr: f64 = (0..n).map(|i| v[i * b + j] * v[i * b + j]).sum::<f64>().sqrt().max(1e-300);
            for i in 0..n {
                v[i * b + j] /= nr;
            }
        } else {
            for i in 0..n {
                v[i * b + j] /= nr;
            }
        }
    }
}

/// The top `r` eigenpairs of a symmetric PSD n x n matrix: (values, vectors n x r row-major)
pub fn top_eig(m: &[f64], n: usize, r: usize) -> (Vec<f64>, Vec<f64>) {
    let r = r.min(n);
    if n <= 48 {
        let (vals, vecs) = jacobi(m, n);
        let mut out = vec![0f64; n * r];
        for i in 0..n {
            out[i * r..(i + 1) * r].copy_from_slice(&vecs[i * n..i * n + r]);
        }
        return (vals[..r].to_vec(), out);
    }
    let b = (r + 6).min(n);
    // a fixed start (deterministic fits)
    let mut v: Vec<f64> = (0..n * b).map(|k| (((k as u64).wrapping_mul(0x9E3779B97F4A7C15) >> 11) as f64 / (1u64 << 53) as f64) - 0.5).collect();
    orthonormalize(&mut v, n, b);
    for _ in 0..24 {
        let mut w = matmul(m, n, n, &v, b);
        orthonormalize(&mut w, n, b);
        v = w;
    }
    // Rayleigh-Ritz
    let mv = matmul(m, n, n, &v, b);
    let mut h = vec![0f64; b * b];
    for p in 0..b {
        for q in 0..b {
            h[p * b + q] = (0..n).map(|i| v[i * b + p] * mv[i * b + q]).sum();
        }
    }
    for p in 0..b {
        for q in 0..p {
            let s = 0.5 * (h[p * b + q] + h[q * b + p]);
            h[p * b + q] = s;
            h[q * b + p] = s;
        }
    }
    let (vals, z) = jacobi(&h, b);
    let rot = matmul(&v, n, b, &z, b);
    let mut out = vec![0f64; n * r];
    for i in 0..n {
        out[i * r..(i + 1) * r].copy_from_slice(&rot[i * b..i * b + r]);
    }
    (vals[..r].to_vec(), out)
}

// ---- one expert's fit

/// A fitted sketch in floats: s(x) = mu_y + sum_j v_j (u_j . x + b_j)
#[derive(Clone, Debug, Default)]
pub struct Fit {
    pub mu_y: Vec<f32>,
    pub u: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub b: Vec<f32>,
}

impl Fit {
    /// The sketch at rank k into y (y = s(x))
    pub fn eval(&self, x: &[f32], k: usize, y: &mut [f32]) {
        y.copy_from_slice(&self.mu_y);
        for j in 0..k.min(self.u.len()) {
            let z = dotf(&self.u[j], x) + self.b[j];
            for (o, vv) in y.iter_mut().zip(&self.v[j]) {
                *o += z * vv;
            }
        }
    }
}

/// Reduced-rank ridge regression of y on x (rows of d floats, n of them): the module's method
pub fn fit(x: &[f32], y: &[f32], n: usize, d: usize, rank: usize, rho: f64) -> Fit {
    let mean = |m: &[f32]| -> Vec<f32> {
        let mut mu = vec![0f64; d];
        for i in 0..n {
            for (a, v) in mu.iter_mut().zip(&m[i * d..(i + 1) * d]) {
                *a += *v as f64;
            }
        }
        mu.iter().map(|v| (*v / n.max(1) as f64) as f32).collect()
    };
    let (mu_x, mu_y) = (mean(x), mean(y));
    if n < MIN_RANKED {
        let shrink = n as f32 / (n as f32 + 2.0);
        return Fit { mu_y: mu_y.iter().map(|v| v * shrink).collect(), ..Default::default() };
    }
    let center = |m: &[f32], mu: &[f32]| -> Vec<f32> {
        let mut c = m[..n * d].to_vec();
        for i in 0..n {
            for (a, v) in c[i * d..(i + 1) * d].iter_mut().zip(mu) {
                *a -= v;
            }
        }
        c
    };
    let (xc, yc) = (center(x, &mu_x), center(y, &mu_y));
    let k = abt(&xc, n, &xc, n, d, true);
    let tr: f64 = (0..n).map(|i| k[i * n + i]).sum::<f64>() / n as f64;
    let lam = (rho * tr).max(1e-12);
    let mut s = k.clone();
    for i in 0..n {
        s[i * n + i] += lam;
    }
    let Some(l) = cholesky(&s, n) else {
        return Fit { mu_y, ..Default::default() };
    };
    let g = abt(&yc, n, &yc, n, d, true);
    // F G = G - lam S^-1 G
    let mut sg = g.clone();
    chol_solve(&l, n, &mut sg, n);
    let fg: Vec<f64> = g.iter().zip(&sg).map(|(a, b)| a - lam * b).collect();
    // M = (F G) F = FG - lam (S^-1 (FG)^T)^T
    let mut fgt = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            fgt[j * n + i] = fg[i * n + j];
        }
    }
    chol_solve(&l, n, &mut fgt, n);
    let mut m = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            m[i * n + j] = fg[i * n + j] - lam * fgt[j * n + i];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let a = 0.5 * (m[i * n + j] + m[j * n + i]);
            m[i * n + j] = a;
            m[j * n + i] = a;
        }
    }
    let r = rank.min(n - 1);
    let (vals, p) = top_eig(&m, n, r);
    let mut out = Fit { mu_y, ..Default::default() };
    for j in 0..r {
        if vals[j] <= 1e-12 * vals[0].max(1e-30) {
            break;
        }
        // w = F p_j
        let pj: Vec<f64> = (0..n).map(|i| p[i * r + j]).collect();
        let mut sp = pj.clone();
        chol_solve(&l, n, &mut sp, 1);
        let w: Vec<f32> = pj.iter().zip(&sp).map(|(a, b)| (a - lam * b) as f32).collect();
        let mut v = vec![0f32; d];
        for i in 0..n {
            let f = w[i];
            for (o, yy) in v.iter_mut().zip(&yc[i * d..(i + 1) * d]) {
                *o += f * yy;
            }
        }
        let nv = dotf(&v, &v).sqrt();
        if nv.is_nan() || nv <= 0.0 || !nv.is_finite() {
            break;
        }
        v.iter_mut().for_each(|a| *a /= nv);
        // u = Xc^T S^-1 (Yc v)
        let mut c: Vec<f64> = (0..n).map(|i| dotf(&yc[i * d..(i + 1) * d], &v) as f64).collect();
        chol_solve(&l, n, &mut c, 1);
        let mut u = vec![0f32; d];
        for i in 0..n {
            let f = c[i] as f32;
            for (o, xx) in u.iter_mut().zip(&xc[i * d..(i + 1) * d]) {
                *o += f * xx;
            }
        }
        out.b.push(-dotf(&u, &mu_x));
        out.u.push(u);
        out.v.push(v);
    }
    out
}

/// The record of a fit at rank R (int8 vectors with their scales; v_j carries its size in its scale)
pub fn to_record(f: &Fit, rank: usize, d: usize, full: f32, samples: usize, left: &[f32]) -> Record {
    let mut r = Record::zero(rank, d);
    let (m, ms) = standin::quant_i8(&f.mu_y);
    r.m = m;
    r.m_scale = ms;
    r.full = full;
    r.samples = samples as f32;
    for j in 0..rank.min(f.u.len()) {
        let (u, us) = standin::quant_i8(&f.u[j]);
        let (v, vs) = standin::quant_i8(&f.v[j]);
        r.ranks[j] = (us, f.b[j], vs);
        r.uv[j] = (u, v);
    }
    for k in 0..=rank {
        r.left[k] = left.get(k).copied().unwrap_or(1.0);
    }
    r
}

// ---- the layer's data and the run

/// A sample: its x row, its y row, its share of the token's routing weight (its weight over the token's sum), its text (seq)
pub type Sample = (u32, u32, f32, u64);

/// One layer's samples: x rows (bf16), y rows (bf16), each expert's samples
pub struct LayerData {
    pub d: usize,
    pub x: Vec<u16>,
    pub y: Vec<u16>,
    pub by: Vec<Vec<Sample>>,
    /// the layer's MASSIVE channels of the largest mean square output (a few carry most of some layers' output energy):
    /// the report gives the error outside them too
    pub massive: Vec<bool>,
}

/// The channels a layer's report counts as massive
pub const MASSIVE: usize = 16;

pub fn read_layer(dir: &Path, l: usize, experts: usize) -> Result<LayerData, String> {
    let p = standin::Capture::layer_file(dir, l as u64);
    let f = std::fs::File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    // room for the rows at once (the file's bf16 values: x about 1 / 9 of them with 8 routed experts) - a doubling vector's
    // copies cost twice a layer's memory (GLM's ~2 GB a layer OOMed a 16 GB container)
    let words = f.metadata().map_or(0, |m| m.len() as usize / 2);
    let mut r = std::io::BufReader::with_capacity(16 << 20, f);
    let mut ld = LayerData { d: 0, x: Vec::with_capacity(words / 8), y: Vec::with_capacity(words), by: vec![Vec::new(); experts], massive: Vec::new() };
    while let Some(b) = Block::read_from(&mut r).map_err(|e| format!("{}: {e}", p.display()))? {
        if ld.d == 0 {
            ld.d = b.d;
        } else if ld.d != b.d {
            return Err(format!("{}: blocks of width {} and {}", p.display(), ld.d, b.d));
        }
        let (x0, y0) = (ld.x.len() / b.d, ld.y.len() / b.d);
        // each row's weights' sum (the share's denominator)
        let mut tsum = vec![0f32; b.rows()];
        for (_, list) in &b.lists {
            for (t, w) in list {
                if let Some(s) = tsum.get_mut(*t as usize) {
                    *s += *w;
                }
            }
        }
        let mut yi = 0;
        for (e, list) in &b.lists {
            for (t, w) in list {
                if (*e as usize) < experts && (*t as usize) < b.rows() {
                    ld.by[*e as usize].push(((x0 + *t as usize) as u32, (y0 + yi) as u32, *w / tsum[*t as usize].max(1e-30), b.seq));
                }
                yi += 1;
            }
        }
        ld.x.extend_from_slice(&b.x);
        ld.y.extend_from_slice(&b.y);
    }
    // the massive channels: by mean square over (up to) 4,096 rows spread over the layer
    let d = ld.d.max(1);
    let n = ld.y.len() / d;
    let mut ms = vec![0f64; d];
    for i in (0..n).step_by((n / 4096).max(1)) {
        for (a, v) in ms.iter_mut().zip(&ld.y[i * d..(i + 1) * d]) {
            let f = standin::from_bf16(*v) as f64;
            *a += f * f;
        }
    }
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|a, b| ms[*b].total_cmp(&ms[*a]));
    ld.massive = vec![false; d];
    for &c in order.iter().take(MASSIVE.min(d)) {
        ld.massive[c] = true;
    }
    Ok(ld)
}

/// Keep only the samples whose share of their token's routing weight is under `max_share`: a stand-in replaces small-share
/// uses only, and an expert's output there need not be its output at large (DeepSeek's layers 20-35)
pub fn keep_small_shares(ld: &mut LayerData, max_share: f32) {
    for v in ld.by.iter_mut() {
        v.retain(|s| s.2 < max_share);
    }
}

/// A capture's layers (those with a file), its width and its experts (the largest expert id routed + 1), from the first
/// layer's block headers (their payloads skipped)
pub fn capture_shape(dir: &Path) -> Result<(Vec<usize>, usize, usize), String> {
    use std::io::{Read, Seek, SeekFrom};
    let layers: Vec<usize> = (0..256).filter(|l| standin::Capture::layer_file(dir, *l as u64).exists()).collect();
    let first = *layers.first().ok_or_else(|| format!("{}: no capture (L<nn>.bin)", dir.display()))?;
    let path = standin::Capture::layer_file(dir, first as u64);
    let mut f = std::io::BufReader::new(std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?);
    let (mut d, mut emax) = (0usize, 0usize);
    loop {
        let mut h = [0u8; 40];
        if f.read_exact(&mut h).is_err() {
            break;
        }
        let u = |i: usize| u32::from_le_bytes(h[i..i + 4].try_into().unwrap()) as usize;
        if u(0) != standin::CAP_MAGIC as usize {
            return Err(format!("{}: not a capture", path.display()));
        }
        let (t, nl, total) = (u(24), u(28), u(32));
        d = u(36);
        for _ in 0..nl {
            let mut a = [0u8; 8];
            if f.read_exact(&mut a).is_err() {
                return Ok((layers, d, emax));
            }
            let (e, len) = (u32::from_le_bytes(a[..4].try_into().unwrap()) as usize, u32::from_le_bytes(a[4..].try_into().unwrap()) as i64);
            emax = emax.max(e + 1);
            f.seek(SeekFrom::Current(len * 8)).map_err(|e| e.to_string())?;
        }
        f.seek(SeekFrom::Current(((t + total) * d * 2) as i64)).map_err(|e| e.to_string())?;
    }
    Ok((layers, d, emax))
}

/// The held-out texts
pub fn held_out(seq: u64) -> bool {
    seq % 8 == 7
}

/// One expert's result: its record and the held-out sums (|y|^2, |y - s_k|^2 for k = 0..=R, int8 at R) and counts
pub struct ExpertOut {
    pub rec: Record,
    pub samples: usize,
    pub test: usize,
    pub yy: f64,
    pub res: Vec<f64>,
    pub res_q: f64,
    /// sum <y, s>, sum <s, s> at rank R (the held-out best scale of the whole sketch)
    pub ys: f64,
    pub ss: f64,
    pub full: f32,
    /// the same sums outside the layer's massive channels: |y|^2, |y - s_k|^2 (k = 0..=R), int8 at R
    pub yy_rest: f64,
    pub res_rest: Vec<f64>,
    pub res_rest_q: f64,
    /// the same sums over the held-out samples of a small share (the routing weight under LOW_SHARE of the token's: the ones
    /// a stand-in replaces at the -fast card's bar)
    pub yy_low: f64,
    pub res_low: Vec<f64>,
}

/// The share under which the report counts a sample as one a stand-in would replace (cold skip's 0.2)
pub const LOW_SHARE: f32 = 0.2;

fn rows_f32(src: &[u16], idx: &[u32], d: usize) -> Vec<f32> {
    let mut o = Vec::with_capacity(idx.len() * d);
    for &i in idx {
        o.extend(src[i as usize * d..(i as usize + 1) * d].iter().map(|v| standin::from_bf16(*v)));
    }
    o
}

/// Pick at most `cap` of `v`, spread evenly (deterministic)
fn spread<T: Copy>(v: &[T], cap: usize) -> Vec<T> {
    if v.len() <= cap {
        return v.to_vec();
    }
    (0..cap).map(|i| v[i * v.len() / cap]).collect()
}

/// Fit one expert of a layer: the held-out evaluation (when it has held-out samples) and the final fit on every sample
pub fn fit_expert(ld: &LayerData, e: usize, rank: usize, rho: f64, cap: usize, layer_left: Option<&[f32]>, eval_only: bool) -> ExpertOut {
    let d = ld.d;
    let all = &ld.by[e];
    let mut out = ExpertOut { rec: Record::zero(rank, d), samples: all.len(), test: 0, yy: 0.0, res: vec![0.0; rank + 1], res_q: 0.0, ys: 0.0, ss: 0.0, full: 0.0,
                              yy_rest: 0.0, res_rest: vec![0.0; rank + 1], res_rest_q: 0.0, yy_low: 0.0, res_low: vec![0.0; rank + 1] };
    let rest = |a: &[f32], b: Option<&[f32]>| -> f64 {
        a.iter().enumerate().filter(|(c, _)| !ld.massive.get(*c).copied().unwrap_or(false)).map(|(c, v)| {
            let e = v - b.map_or(0.0, |b| b[c]);
            (e * e) as f64
        }).sum()
    };
    if all.is_empty() {
        return out;
    }
    let yall: Vec<u32> = all.iter().map(|s| s.1).collect();
    out.full = {
        let ys = rows_f32(&ld.y, &spread(&yall, 256), d);
        let n = ys.len() / d;
        ((0..n).map(|i| dotf(&ys[i * d..(i + 1) * d], &ys[i * d..(i + 1) * d]) as f64).sum::<f64>() / n as f64).sqrt() as f32
    };
    let (train, test): (Vec<Sample>, Vec<Sample>) = all.iter().partition(|s| !held_out(s.3));
    let mut left: Option<Vec<f32>> = None;
    if test.len() >= 3 && train.len() >= MIN_RANKED {
        let tr = spread(&train, cap);
        let xs = rows_f32(&ld.x, &tr.iter().map(|s| s.0).collect::<Vec<_>>(), d);
        let ys = rows_f32(&ld.y, &tr.iter().map(|s| s.1).collect::<Vec<_>>(), d);
        let f = fit(&xs, &ys, tr.len(), d, rank, rho);
        let te = spread(&test, 256);
        let xt = rows_f32(&ld.x, &te.iter().map(|s| s.0).collect::<Vec<_>>(), d);
        let yt = rows_f32(&ld.y, &te.iter().map(|s| s.1).collect::<Vec<_>>(), d);
        // the int8 record as the engine computes it
        let q = standin::Standins::from_records(Header { layers: 1, experts: 1, dim: d, rank, first_layer: 0, ffn: 0, tag: String::new(), note: String::new() },
                                                &[to_record(&f, rank, d, 0.0, 0, &[])]);
        let mut s = vec![0f32; d];
        for i in 0..te.len() {
            let (xi, yi) = (&xt[i * d..(i + 1) * d], &yt[i * d..(i + 1) * d]);
            out.yy += dotf(yi, yi) as f64;
            out.yy_rest += rest(yi, None);
            let low = te[i].2 < LOW_SHARE;
            if low {
                out.yy_low += dotf(yi, yi) as f64;
            }
            for k in 0..=rank {
                f.eval(xi, k, &mut s);
                let r = yi.iter().zip(&s).map(|(a, b)| ((a - b) * (a - b)) as f64).sum::<f64>();
                out.res[k] += r;
                if low {
                    out.res_low[k] += r;
                }
                out.res_rest[k] += rest(yi, Some(&s));
                if k == rank {
                    out.ys += dotf(yi, &s) as f64;
                    out.ss += dotf(&s, &s) as f64;
                }
            }
            let sq = q.sketch(0, 0, xi, 1.0);
            out.res_q += yi.iter().zip(&sq).map(|(a, b)| ((a - b) * (a - b)) as f64).sum::<f64>();
            out.res_rest_q += rest(yi, Some(&sq));
        }
        out.test = te.len();
        if out.yy > 0.0 {
            left = Some(out.res.iter().map(|r| (r / out.yy).sqrt() as f32).collect());
        }
    }
    if eval_only {
        return out;
    }
    let left = left.or_else(|| if all.len() >= 2 * MIN_RANKED { layer_left.map(|v| v.to_vec()) } else { None }).unwrap_or_else(|| vec![1.0; rank + 1]);
    let pick = spread(all, cap);
    let xs = rows_f32(&ld.x, &pick.iter().map(|s| s.0).collect::<Vec<_>>(), d);
    let ys = rows_f32(&ld.y, &pick.iter().map(|s| s.1).collect::<Vec<_>>(), d);
    let f = fit(&xs, &ys, pick.len(), d, rank, rho);
    out.rec = to_record(&f, rank, d, out.full, all.len(), &left);
    out
}

/// Every expert of a layer on `threads` threads
pub fn fit_layer(ld: &LayerData, experts: usize, rank: usize, rho: f64, cap: usize, threads: usize, eval_only: bool) -> Vec<ExpertOut> {
    // pass 1: the held-out evaluations (the layer's left for the experts with too few held-out samples)
    let run = |layer_left: Option<&[f32]>, eval: bool| -> Vec<ExpertOut> {
        let next = AtomicUsize::new(0);
        let outs: Mutex<Vec<Option<ExpertOut>>> = Mutex::new((0..experts).map(|_| None).collect());
        std::thread::scope(|sc| {
            for _ in 0..threads.max(1) {
                sc.spawn(|| loop {
                    let e = next.fetch_add(1, Ordering::Relaxed);
                    if e >= experts {
                        break;
                    }
                    let o = fit_expert(ld, e, rank, rho, cap, layer_left, eval);
                    outs.lock().unwrap()[e] = Some(o);
                });
            }
        });
        outs.into_inner().unwrap().into_iter().map(|o| o.unwrap()).collect()
    };
    let ev = run(None, true);
    if eval_only {
        return ev;
    }
    let yy: f64 = ev.iter().map(|o| o.yy).sum();
    let layer_left: Vec<f32> = (0..=rank).map(|k| if yy > 0.0 { (ev.iter().map(|o| o.res[k]).sum::<f64>() / yy).sqrt() as f32 } else { 1.0 }).collect();
    let mut fin = run(Some(&layer_left), false);
    // the held-out sums are pass 1's (pass 2 did them again: the same)
    for (f, e) in fin.iter_mut().zip(ev) {
        f.yy = e.yy;
        f.res = e.res;
        f.res_q = e.res_q;
        f.ys = e.ys;
        f.ss = e.ss;
        f.test = e.test;
        f.yy_rest = e.yy_rest;
        f.res_rest = e.res_rest;
        f.res_rest_q = e.res_rest_q;
        f.yy_low = e.yy_low;
        f.res_low = e.res_low;
    }
    fin
}

/// A layer's line of the report: experts with samples, median samples, held-out left at each rank (all held-out samples
/// pooled), the int8 record's at R, the held-out best scale of the sketch, vital experts
pub fn layer_line(l: usize, outs: &[ExpertOut], rank: usize) -> String {
    let seen: Vec<usize> = outs.iter().map(|o| o.samples).filter(|n| *n > 0).collect();
    let mut s = seen.clone();
    s.sort();
    let med = s.get(s.len() / 2).copied().unwrap_or(0);
    let yy: f64 = outs.iter().map(|o| o.yy).sum();
    let left = |k: usize| if yy > 0.0 { (outs.iter().map(|o| o.res[k]).sum::<f64>() / yy).sqrt() } else { f64::NAN };
    let lq = if yy > 0.0 { (outs.iter().map(|o| o.res_q).sum::<f64>() / yy).sqrt() } else { f64::NAN };
    let (ys, ss): (f64, f64) = outs.iter().fold((0.0, 0.0), |a, o| (a.0 + o.ys, a.1 + o.ss));
    let mut fulls: Vec<f32> = outs.iter().map(|o| o.full).filter(|f| *f > 0.0).collect();
    fulls.sort_by(f32::total_cmp);
    let mid = fulls.get(fulls.len() / 2).copied().unwrap_or(0.0).max(1e-20);
    let vital = outs.iter().filter(|o| o.full / mid >= standin::VITAL).count();
    let tests: usize = outs.iter().map(|o| o.test).sum();
    let yr: f64 = outs.iter().map(|o| o.yy_rest).sum();
    let rest = |k: usize| if yr > 0.0 { (outs.iter().map(|o| o.res_rest[k]).sum::<f64>() / yr).sqrt() } else { f64::NAN };
    let rq = if yr > 0.0 { (outs.iter().map(|o| o.res_rest_q).sum::<f64>() / yr).sqrt() } else { f64::NAN };
    let yl: f64 = outs.iter().map(|o| o.yy_low).sum();
    let low = |k: usize| if yl > 0.0 { (outs.iter().map(|o| o.res_low[k]).sum::<f64>() / yl).sqrt() } else { f64::NAN };
    format!("layer {l:2}: {} experts seen, median {med} samples, {tests} held out; left {}; int8 at {rank} {lq:.4}; best scale {:.3}; vital {vital}; \
             outside the {MASSIVE} largest channels ({:.1}% of the energy): left {}; int8 at {rank} {rq:.4}; shares under {LOW_SHARE}: left {}",
            seen.len(), (0..=rank).map(|k| format!("r{k} {:.4}", left(k))).collect::<Vec<_>>().join(" "), if ss > 0.0 { ys / ss } else { f64::NAN },
            100.0 * yr / yy.max(1e-30), (0..=rank).map(|k| format!("r{k} {:.4}", rest(k))).collect::<Vec<_>>().join(" "),
            (0..=rank).map(|k| format!("r{k} {:.4}", low(k))).collect::<Vec<_>>().join(" "))
}

/// `nextsycl llm standins-fit --cap DIR --out FILE [--rank R (4)] [--rho X (0.3; a comma list with --eval-only)] [--cap-samples N (1024)]
///  [--max-share S (all)] [--threads N (16)] [--layers A..B] [--experts N (from the capture)] [--tag TEXT] [--eval-only] [--report FILE]`
/// (--max-share: fit and evaluate on the samples whose share of their token's routing weight is under S only). The capture's
/// files are its MoE layers' (GLM's first three layers are dense): the file covers layer 0 to the last captured one, a layer
/// without a capture as zero records
pub fn run(args: &[String]) -> Result<(), String> {
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let cap_dir = opt("--cap").ok_or("--cap DIR (the capture's folder)")?;
    let rank: usize = opt("--rank").and_then(|v| v.parse().ok()).unwrap_or(4).min(standin::MAX_RANK);
    let rhos: Vec<f64> = opt("--rho").unwrap_or_else(|| "0.3".into()).split(',').map(|v| v.trim().parse().map_err(|_| format!("--rho {v}"))).collect::<Result<_, _>>()?;
    let cap: usize = opt("--cap-samples").and_then(|v| v.parse().ok()).unwrap_or(1024).max(MIN_RANKED + 1);
    let threads: usize = opt("--threads").and_then(|v| v.parse().ok()).unwrap_or(16);
    let eval_only = args.iter().any(|a| a == "--eval-only");
    let max_share: f32 = opt("--max-share").and_then(|v| v.parse().ok()).unwrap_or(f32::INFINITY);
    let dir = Path::new(&cap_dir);
    let (present, d_cap, e_cap) = capture_shape(dir)?;
    let experts: usize = opt("--experts").and_then(|v| v.parse().ok()).unwrap_or(e_cap);
    let n_layers = present.last().map_or(0, |l| l + 1);
    eprintln!("[capture {cap_dir}: layers {present:?}, width {d_cap}, {experts} experts]");
    let layers: Vec<usize> = match opt("--layers") {
        Some(s) if s.contains("..") => {
            let (a, b) = s.split_once("..").unwrap();
            let r = a.parse().map_err(|_| format!("--layers {s}"))?..b.parse::<usize>().map_err(|_| format!("--layers {s}"))?.min(n_layers);
            r.filter(|l| present.contains(l)).collect()
        }
        Some(s) => s.split(',').map(|v| v.trim().parse().map_err(|_| format!("--layers {s}"))).collect::<Result<_, _>>()?,
        None => present.clone(),
    };
    let mut report: Vec<String> = Vec::new();
    let say = |s: String, report: &mut Vec<String>| {
        eprintln!("{s}");
        report.push(s);
    };
    if eval_only {
        for &rho in &rhos {
            let (mut yy, mut res, mut rq) = (0f64, vec![0f64; rank + 1], 0f64);
            for &l in &layers {
                let t0 = std::time::Instant::now();
                let mut ld = read_layer(dir, l, experts)?;
                if max_share.is_finite() {
                    keep_small_shares(&mut ld, max_share);
                }
                let outs = fit_layer(&ld, experts, rank, rho, cap, threads, true);
                say(format!("rho {rho} {} ({:.1} s)", layer_line(l, &outs, rank), t0.elapsed().as_secs_f64()), &mut report);
                yy += outs.iter().map(|o| o.yy).sum::<f64>();
                for (k, r) in res.iter_mut().enumerate() {
                    *r += outs.iter().map(|o| o.res[k]).sum::<f64>();
                }
                rq += outs.iter().map(|o| o.res_q).sum::<f64>();
            }
            say(format!("rho {rho}: all layers' held-out left {}; int8 at {rank} {:.4}", (0..=rank).map(|k| format!("r{k} {:.4}", (res[k] / yy.max(1e-30)).sqrt())).collect::<Vec<_>>().join(" "),
                        (rq / yy.max(1e-30)).sqrt()), &mut report);
        }
    } else {
        let out = opt("--out").ok_or("--out FILE")?;
        let rho = rhos[0];
        let d = d_cap;
        let mut body: Vec<u8> = Vec::new();
        let (mut yy, mut res, mut rq) = (0f64, vec![0f64; rank + 1], 0f64);
        for l in 0..n_layers {
            if !present.contains(&l) {
                // a layer without routed experts (GLM's dense ones) or not captured: zero records (left 1)
                for _ in 0..experts {
                    body.extend(Record::zero(rank, d).to_bytes(rank, d));
                }
                continue;
            }
            let t0 = std::time::Instant::now();
            let mut ld = read_layer(dir, l, experts)?;
            if max_share.is_finite() {
                keep_small_shares(&mut ld, max_share);
            }
            if ld.d != d {
                return Err(format!("layer {l}: width {} against {d}", ld.d));
            }
            let outs = fit_layer(&ld, experts, rank, rho, cap, threads, false);
            say(format!("{} ({:.1} s)", layer_line(l, &outs, rank), t0.elapsed().as_secs_f64()), &mut report);
            yy += outs.iter().map(|o| o.yy).sum::<f64>();
            for (k, r) in res.iter_mut().enumerate() {
                *r += outs.iter().map(|o| o.res[k]).sum::<f64>();
            }
            rq += outs.iter().map(|o| o.res_q).sum::<f64>();
            for o in &outs {
                body.extend(o.rec.to_bytes(rank, d));
            }
        }
        say(format!("all layers' held-out left {}; int8 at {rank} {:.4}", (0..=rank).map(|k| format!("r{k} {:.4}", (res[k] / yy.max(1e-30)).sqrt())).collect::<Vec<_>>().join(" "),
                    (rq / yy.max(1e-30)).sqrt()), &mut report);
        let h = Header { layers: n_layers, experts, dim: d, rank, first_layer: 0, ffn: 0, tag: opt("--tag").unwrap_or_default(),
                         note: format!("rho {rho} cap {cap} rank {rank} max-share {max_share} from {}", cap_dir) };
        let tmp = format!("{out}.part");
        let mut f = std::fs::File::create(&tmp).map_err(|e| format!("{tmp}: {e}"))?;
        use std::io::Write;
        f.write_all(&h.to_bytes()).and_then(|_| f.write_all(&body)).map_err(|e| format!("{tmp}: {e}"))?;
        drop(f);
        std::fs::rename(&tmp, &out).map_err(|e| format!("{out}: {e}"))?;
        say(format!("{out}: {} layers x {experts} experts, rank {rank}, {} bytes", n_layers, standin::HEADER + body.len()), &mut report);
    }
    if let Some(p) = opt("--report") {
        std::fs::write(&p, report.join("\n") + "\n").map_err(|e| format!("{p}: {e}"))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed | 1;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5
        }
    }

    #[test]
    fn abt_matches_the_plain_products() {
        let mut r = rng(5);
        let (na, nb, d) = (11, 7, 40);
        let a: Vec<f32> = (0..na * d).map(|_| r()).collect();
        let b: Vec<f32> = (0..nb * d).map(|_| r()).collect();
        let c = abt(&a, na, &b, nb, d, false);
        for i in 0..na {
            for j in 0..nb {
                let want: f32 = (0..d).map(|k| a[i * d + k] * b[j * d + k]).sum();
                assert!((c[i * nb + j] as f32 - want).abs() < 1e-4);
            }
        }
        let g = abt(&a, na, &a, na, d, true);
        for i in 0..na {
            for j in 0..na {
                let want: f32 = (0..d).map(|k| a[i * d + k] * a[j * d + k]).sum();
                assert!((g[i * na + j] as f32 - want).abs() < 1e-4, "{i} {j}");
            }
        }
    }

    #[test]
    fn cholesky_solves() {
        let n = 5;
        let mut r = rng(9);
        let a: Vec<f64> = (0..n * n).map(|_| r() as f64).collect();
        let mut s = matmul(&a, n, n, &(0..n * n).map(|k| a[(k % n) * n + k / n]).collect::<Vec<_>>(), n);
        for i in 0..n {
            s[i * n + i] += 1.0;
        }
        let l = cholesky(&s, n).unwrap();
        let b: Vec<f64> = (0..n * 2).map(|k| k as f64 - 3.0).collect();
        let mut x = b.clone();
        chol_solve(&l, n, &mut x, 2);
        let back = matmul(&s, n, n, &x, 2);
        for (p, q) in back.iter().zip(&b) {
            assert!((p - q).abs() < 1e-9);
        }
        assert!(cholesky(&[-1.0], 1).is_none());
    }

    #[test]
    fn eigenpairs_are_found() {
        // a diagonal in a rotated basis
        let n = 60;
        let mut r = rng(3);
        let mut q: Vec<f64> = (0..n * n).map(|_| r() as f64).collect();
        orthonormalize(&mut q, n, n);
        let lam: Vec<f64> = (0..n).map(|i| if i < 3 { 10.0 - i as f64 } else { 0.01 }).collect();
        let mut m = vec![0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                m[i * n + j] = (0..n).map(|k| q[i * n + k] * lam[k] * q[j * n + k]).sum();
            }
        }
        let (vals, vecs) = top_eig(&m, n, 3);
        for k in 0..3 {
            assert!((vals[k] - lam[k]).abs() < 1e-6, "{vals:?}");
            let dotv: f64 = (0..n).map(|i| vecs[i * 3 + k] * q[i * n + k]).sum();
            assert!((dotv.abs() - 1.0).abs() < 1e-6);
        }
        let (vals, _) = jacobi(&[2.0, 1.0, 1.0, 2.0], 2);
        assert!((vals[0] - 3.0).abs() < 1e-12 && (vals[1] - 1.0).abs() < 1e-12);
    }

    /// Samples of a known rank-2 affine map plus a little noise: the fit finds it, held out
    #[test]
    fn the_fit_recovers_a_low_rank_affine_map() {
        let (d, n) = (64, 400);
        let mut r = rng(11);
        let m: Vec<f32> = (0..d).map(|_| r()).collect();
        let a: Vec<Vec<f32>> = (0..2).map(|_| (0..d).map(|_| r()).collect()).collect();
        let v: Vec<Vec<f32>> = (0..2).map(|_| (0..d).map(|_| r()).collect()).collect();
        let x: Vec<f32> = (0..n * d).map(|_| r()).collect();
        let mut y = vec![0f32; n * d];
        for i in 0..n {
            let xi = &x[i * d..(i + 1) * d];
            for j in 0..2 {
                let z = dotf(&a[j], xi) * (3.0 - j as f32);
                for k in 0..d {
                    y[i * d + k] += z * v[j][k];
                }
            }
            for k in 0..d {
                y[i * d + k] += m[k] + 0.01 * r();
            }
        }
        let f = fit(&x[..300 * d], &y[..300 * d], 300, d, 4, 0.01);
        assert!(f.u.len() >= 2);
        let mut s = vec![0f32; d];
        let (mut res, mut res0, mut yy) = (0f64, 0f64, 0f64);
        for i in 300..n {
            let (xi, yi) = (&x[i * d..(i + 1) * d], &y[i * d..(i + 1) * d]);
            f.eval(xi, 2, &mut s);
            res += yi.iter().zip(&s).map(|(p, q)| ((p - q) * (p - q)) as f64).sum::<f64>();
            f.eval(xi, 0, &mut s);
            res0 += yi.iter().zip(&s).map(|(p, q)| ((p - q) * (p - q)) as f64).sum::<f64>();
            yy += dotf(yi, yi) as f64;
        }
        let (l2, l0) = ((res / yy).sqrt(), (res0 / yy).sqrt());
        assert!(l2 < 0.1 && l0 > 0.3, "rank 2 left {l2}, mean {l0}");
        // the int8 record keeps it
        let rec = to_record(&f, 4, d, 1.0, 300, &[l0 as f32, 0.5, l2 as f32, l2 as f32, l2 as f32]);
        let h = Header { layers: 1, experts: 1, dim: d, rank: 4, first_layer: 0, ffn: 0, tag: String::new(), note: String::new() };
        let st = standin::Standins::from_records(h, &[rec]);
        let mut rq = 0f64;
        for i in 300..n {
            let (xi, yi) = (&x[i * d..(i + 1) * d], &y[i * d..(i + 1) * d]);
            let sq = st.sketch(0, 0, xi, 1.0);
            rq += yi.iter().zip(&sq).map(|(p, q)| ((p - q) * (p - q)) as f64).sum::<f64>();
        }
        assert!((rq / yy).sqrt() < 0.15, "int8 left {}", (rq / yy).sqrt());
    }

    #[test]
    fn few_samples_give_the_shrunk_mean() {
        let d = 32;
        let x = vec![1.0f32; 3 * d];
        let y = vec![2.0f32; 3 * d];
        let f = fit(&x, &y, 3, d, 4, 0.3);
        assert!(f.u.is_empty());
        assert!((f.mu_y[0] - 2.0 * 3.0 / 5.0).abs() < 1e-6);
    }

    #[test]
    fn a_layer_from_a_capture_fits_end_to_end() {
        let dir = std::env::temp_dir().join(format!("sti-fit-{}", std::process::id()));
        let cap = standin::Capture::open(&dir).unwrap();
        let (d, experts) = (32, 3);
        let mut r = rng(2);
        // texts 0..16, 6 tokens each; expert 0 y = 2x, expert 1 y = -x + 1, expert 2 never routed
        for seq in 0..16u64 {
            cap.seq.store(seq, Ordering::Relaxed);
            let x: Vec<f32> = (0..6 * d).map(|_| r()).collect();
            let lists = vec![(0u32, (0..6u32).map(|t| (t, 0.5f32)).collect::<Vec<_>>()), (1u32, (0..6u32).map(|t| (t, 0.25f32)).collect())];
            let mut y = Vec::new();
            for t in 0..6 {
                y.extend(x[t * d..(t + 1) * d].iter().map(|v| 2.0 * v));
            }
            for t in 0..6 {
                y.extend(x[t * d..(t + 1) * d].iter().map(|v| 1.0 - v));
            }
            cap.write(0, 0, &lists, &x, &y, d).unwrap();
        }
        cap.flush();
        let ld = read_layer(&dir, 0, experts).unwrap();
        assert_eq!(ld.by[0].len(), 96);
        assert_eq!(ld.by[2].len(), 0);
        let outs = fit_layer(&ld, experts, 2, 0.001, 1024, 2, false);
        assert_eq!(outs[2].rec, Record::zero(2, d));
        // the small shares only: a row's weights 0.5 and 0.25, shares 2/3 and 1/3; under 0.4 expert 1's stay
        let mut small = read_layer(&dir, 0, experts).unwrap();
        keep_small_shares(&mut small, 0.4);
        assert_eq!(small.by[0].len(), 0);
        assert_eq!(small.by[1].len(), 96);
        assert!((small.by[1][0].2 - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(capture_shape(&dir).unwrap(), (vec![0], d, 2));
        // the identity map is full rank: rank 2 leaves most of it; the mean of expert 1 is a big part of its output
        assert!(outs[0].test > 0 && outs[1].test > 0);
        assert!(outs[1].rec.left[0] < outs[0].rec.left[0]);
        assert!(outs[0].rec.left[2] <= outs[0].rec.left[0] + 1e-6);
        let line = layer_line(0, &outs, 2);
        assert!(line.contains("2 experts seen"), "{line}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    #[test]
    #[ignore]
    fn fit_speed() {
        let d = 5120;
        for n in [300usize, 1024] {
            let mut s = 7u64;
            let mut r = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 11) as f64 / (1u64 << 53) as f64) as f32 - 0.5 };
            let x: Vec<f32> = (0..n * d).map(|_| r()).collect();
            let y: Vec<f32> = (0..n * d).map(|_| r()).collect();
            let t0 = std::time::Instant::now();
            let g = abt(&x, n, &x, n, d, true);
            let tg = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let f = fit(&x, &y, n, d, 8, 0.3);
            eprintln!("n {n}: gram {:.3} s ({:.1} GFLOPS), fit {:.3} s, ranks {} {}", tg, (n * n * d) as f64 / tg / 1e9, t1.elapsed().as_secs_f64(), f.u.len(), g[1]);
        }
    }
}
