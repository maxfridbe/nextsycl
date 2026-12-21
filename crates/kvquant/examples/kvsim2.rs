//! kvsim2 DIR Q K V LAYERS HQ HKV: TurboQuant variants for ~4 bits on a real pass's GQA rows (heads of 128), on the CPU.
//! The taps (`NS_TAP_SAVE`): DIR/<Q>-L.f32 [t][HQ][128], DIR/<K>-L.f32 and DIR/<V>-L.f32 [t][HKV][128] (e.g. museglimmer's
//! `Qcur_normed`, `Kcur_normed`, `Vcur`). Each sampled row attends causally to every key before it (scale 1/sqrt(128), no
//! sink, no bias); per scheme the mean KL(exact || quantized) of the attention weights and the output's relative error,
//! and the bits a coordinate the scheme stores (scales and side data included). Schemes:
//! - `tq<B>` / `k<B>v<C>`: the engines' rows;
//! - `c...`: keys less their mean (per layer, head and channel, over the pass's rows) before the rotation - exact for the
//!   softmax without a sink (a key's constant shifts a row's scores by q . mean); `C...`: values centred too;
//! - `o<M>...`: the M channels a head of largest mean |x| (calibrated on the pass: per layer and head) kept as half, the
//!   rest (those M zeroed) as a TurboQuant row; `p<M>...`: the same with each row's own M largest (their indices kept).
//!
//! e.g. `kvsim2 taps Qcur_normed Kcur_normed Vcur 3,7,11 32 2 tq8 tq4 k6v4 ctq4 o8tq4 co8k4v4`
use nextsycl_kvquant::{codebook, dequantize, quantize, signs, Codebook, Role};

const D: usize = 128;

/// x rounded to half's 10-bit mantissa (nearest even; the range of keys and values here is far from half's limits)
fn to_half(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(b.wrapping_add(0xfff + ((b >> 13) & 1)) & !0x1fff)
}

fn read(p: &std::path::Path) -> Vec<f32> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[derive(Clone, Copy, Debug)]
struct Side {
    bits: u8,
    center: bool,
    /// outlier channels kept as half: 0 none; `per_row`: each row's own
    out: usize,
    per_row: bool,
}

/// `[c|C][o<M>|p<M>]tq<B>` or `[c|C][o<M>|p<M>]k<B>v<C>` -> (keys, values)
fn parse(s: &str) -> (Side, Side) {
    let mut t = s;
    // c: keys centred; C: keys and values (a constant value comes back whole: the weights sum to 1 without a sink)
    let (center, vcenter) = (t.starts_with('c') || t.starts_with('C'), t.starts_with('C'));
    if center {
        t = &t[1..];
    }
    let (mut out, mut per_row) = (0, false);
    if t.starts_with('o') || t.starts_with('p') {
        per_row = t.starts_with('p');
        let n: String = t[1..].chars().take_while(|c| c.is_ascii_digit()).collect();
        out = n.parse().unwrap();
        t = &t[1 + n.len()..];
    }
    let (kb, vb) = if let Some(r) = t.strip_prefix("tq") {
        let b: u8 = r.parse().unwrap();
        (b, b)
    } else {
        let r = t.strip_prefix('k').unwrap();
        let (a, b) = r.split_once('v').unwrap();
        (a.parse().unwrap(), b.parse().unwrap())
    };
    (Side { bits: kb, center, out, per_row }, Side { bits: vb, center: vcenter, out, per_row })
}

fn bits_of(s: &Side) -> f64 {
    // codes, the scale, the outliers as half (and their indices, 7 bits each, when per row)
    (D as f64 * s.bits as f64 + 32.0 + s.out as f64 * (16.0 + if s.per_row { 7.0 } else { 0.0 })) / D as f64
}

/// rows x [t][D] of one head quantized as `s` (mu: the head's mean, chans: its calibrated outlier channels)
fn quant_rows(x: &[f32], t: usize, s: &Side, mu: &[f32], chans: &[usize], cb: &Codebook, sg: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * D);
    for i in 0..t {
        let mut r: Vec<f32> = x[i * D..(i + 1) * D].to_vec();
        if s.center {
            for d in 0..D {
                r[d] -= mu[d];
            }
        }
        let keep: Vec<usize> = if s.out == 0 {
            vec![]
        } else if s.per_row {
            let mut idx: Vec<usize> = (0..D).collect();
            idx.sort_by(|a, b| r[*b].abs().partial_cmp(&r[*a].abs()).unwrap());
            idx[..s.out].to_vec()
        } else {
            chans.to_vec()
        };
        let kept: Vec<f32> = keep.iter().map(|&c| to_half(r[c])).collect();
        for &c in &keep {
            r[c] = 0.0;
        }
        let mut y = dequantize(&quantize(&r, cb, sg), cb, sg);
        for (j, &c) in keep.iter().enumerate() {
            y[c] = kept[j];
        }
        if s.center {
            for d in 0..D {
                y[d] += mu[d];
            }
        }
        out.extend(y);
    }
    out
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 8 {
        eprintln!("kvsim2 DIR Q K V LAYERS HQ HKV SCHEME..");
        std::process::exit(2);
    }
    let dir = std::path::Path::new(&a[1]);
    let layers: Vec<usize> = a[5].split(',').map(|v| v.parse().unwrap()).collect();
    let (hq, hkv): (usize, usize) = (a[6].parse().unwrap(), a[7].parse().unwrap());
    let g = hq / hkv;
    let schemes: Vec<String> = a[8..].to_vec();
    let (sk, sv) = (signs(D, Role::Keys), signs(D, Role::Values));
    let scale = 1.0 / (D as f32).sqrt();
    let step: usize = std::env::var("KVSIM_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(41);
    println!("{:>12} {:>6} {:>6} {:>12} {:>10}", "scheme", "layer", "bits", "KL weights", "out err");
    let mut tot: Vec<(f64, f64, usize)> = vec![(0.0, 0.0, 0); schemes.len()];
    for &l in &layers {
        let q = read(&dir.join(format!("{}-{l}.f32", a[2])));
        let k = read(&dir.join(format!("{}-{l}.f32", a[3])));
        let v = read(&dir.join(format!("{}-{l}.f32", a[4])));
        let t = k.len() / (hkv * D);
        // per head: the rows, their mean, the calibrated outlier channels (largest mean |x|)
        let head = |x: &[f32], h: usize| -> Vec<f32> { (0..t).flat_map(|i| x[(i * hkv + h) * D..(i * hkv + h + 1) * D].to_vec()).collect() };
        let stats = |rows: &[f32], m: usize| -> (Vec<f32>, Vec<usize>) {
            let mut mu = vec![0f32; D];
            let mut ab = vec![0f32; D];
            for i in 0..t {
                for d in 0..D {
                    mu[d] += rows[i * D + d] / t as f32;
                    ab[d] += rows[i * D + d].abs() / t as f32;
                }
            }
            let mut idx: Vec<usize> = (0..D).collect();
            idx.sort_by(|x, y| ab[*y].partial_cmp(&ab[*x]).unwrap());
            (mu, idx[..m].to_vec())
        };
        for (si, sc) in schemes.iter().enumerate() {
            let (ks, vs) = parse(sc);
            let (cbk, cbv) = (codebook(ks.bits, D), codebook(vs.bits, D));
            let (mut kl, mut er, mut n) = (0f64, 0f64, 0usize);
            for h in 0..hkv {
                let (kh, vh) = (head(&k, h), head(&v, h));
                let (kmu, kch) = stats(&kh, ks.out);
                let (vmu, vch) = stats(&vh, vs.out);
                let kq = quant_rows(&kh, t, &ks, &kmu, &kch, &cbk, &sk);
                let vq = quant_rows(&vh, t, &vs, &vmu, &vch, &cbv, &sv);
                for row in (16..t).step_by(step) {
                    for qh in h * g..(h + 1) * g {
                        let qr = &q[(row * hq + qh) * D..(row * hq + qh + 1) * D];
                        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
                        let soft = |kk: &[f32]| -> Vec<f64> {
                            let s: Vec<f64> = (0..=row).map(|j| (dot(qr, &kk[j * D..(j + 1) * D]) * scale) as f64).collect();
                            let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                            let z: f64 = e.iter().sum();
                            e.iter().map(|x| x / z).collect()
                        };
                        let (pe, pq) = (soft(&kh), soft(&kq));
                        kl += pe.iter().zip(&pq).map(|(a, b)| if *a > 0.0 { a * (a / b.max(1e-300)).ln() } else { 0.0 }).sum::<f64>();
                        let out = |p: &[f64], vv: &[f32]| -> Vec<f64> {
                            let mut o = vec![0f64; D];
                            for (j, w) in p.iter().enumerate() {
                                for d in 0..D {
                                    o[d] += w * vv[j * D + d] as f64;
                                }
                            }
                            o
                        };
                        let oe = out(&pe, &vh);
                        let oq = out(&pq, &vq);
                        let nn = oe.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
                        er += oq.iter().zip(&oe).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt() / nn;
                        n += 1;
                    }
                }
            }
            let bits = (bits_of(&ks) + bits_of(&vs)) / 2.0;
            println!("{sc:>12} {l:>6} {bits:>6.2} {:>12.6} {:>10.5}", kl / n as f64, er / n as f64);
            tot[si].0 += kl;
            tot[si].1 += er;
            tot[si].2 += n;
        }
    }
    for (si, sc) in schemes.iter().enumerate() {
        let (ks, vs) = parse(sc);
        println!("{sc:>12} {:>6} {:>6.2} {:>12.6} {:>10.5}", "all", (bits_of(&ks) + bits_of(&vs)) / 2.0, tot[si].0 / tot[si].2 as f64, tot[si].1 / tot[si].2 as f64);
    }
}
