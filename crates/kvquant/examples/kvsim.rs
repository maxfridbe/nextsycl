//! kvsim DIR [LAYERS]: TurboQuant_mse against TurboQuant_prod for attention keys, on a real pass's rows (a model's
//! `NS_TAP_SAVE` taps `attn_q-L.f32` [t][16][256], `attn_k-L.f32` / `attn_v-L.f32` [t][256]; MQA, scale 1/16). Each row
//! attends to every key before it; per bits b: keys at b bits by the MSE codebook alone, or (prod) b - 1 bits + a 1-bit
//! QJL sketch of the residual (Gaussian S, the paper's unbiased inner-product estimator); values at b bits (MSE). Prints
//! the mean KL(exact || quantized) of the attention weights and the attention output's relative error.
use nextsycl_kvquant::{codebook, dequantize_rotated, quantize, rotate, signs, Role};

fn read(p: &std::path::Path) -> Vec<f32> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(a.get(1).expect("kvsim DIR [LAYERS]"));
    let layers: Vec<usize> = a.get(2).map_or(vec![3, 7, 12, 17, 22, 27, 32, 36], |s| s.split(',').map(|v| v.parse().unwrap()).collect());
    const D: usize = 256;
    let (sk, sv) = (signs(D, Role::Keys), signs(D, Role::Values));
    // S: Gaussian [D][D] (splitmix + Box-Muller)
    let mut st = 0x51u64;
    let mut u = || {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let s_mat: Vec<f32> = (0..D * D).map(|_| ((-2.0 * u().max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos()) as f32).collect();
    let sx = |x: &[f32]| -> Vec<f32> { (0..D).map(|i| (0..D).map(|j| s_mat[i * D + j] * x[j]).sum()).collect() };
    println!("{:>5} {:>4} {:>12} {:>12} {:>12} {:>12}", "layer", "bits", "KL mse", "KL prod", "out err mse", "out err prod");
    for b in [2u8, 3, 4] {
        let (cb, cbm, cbv) = (codebook(b, D), codebook(b - 1, D), codebook(b, D));
        let (mut tk, mut tp, mut to, mut top_, mut cnt) = (0f64, 0f64, 0f64, 0f64, 0usize);
        for &l in &layers {
            let q = read(&dir.join(format!("attn_q-{l}.f32")));
            let mut k = read(&dir.join(format!("attn_k-{l}.f32")));
            let mut v = read(&dir.join(format!("attn_v-{l}.f32")));
            let t = k.len() / D;
            // KVSIM_CENTER=N: keys and values less their mean over the first N rows (softmax ignores a constant added to
            // a row's scores; the weights sum to 1, so a constant value comes back whole) - exact transforms
            if let Some(nc) = std::env::var("KVSIM_CENTER").ok().and_then(|x| x.parse::<usize>().ok()) {
                for x in [&mut k, &mut v] {
                    let mut mu = vec![0f32; D];
                    for i in 0..nc.min(t) {
                        for d in 0..D {
                            mu[d] += x[i * D + d] / nc.min(t) as f32;
                        }
                    }
                    let (nm, nx) = (mu.iter().map(|a| a * a).sum::<f32>().sqrt(), (0..t).map(|i| x[i * D..(i + 1) * D].iter().map(|a| a * a).sum::<f32>().sqrt()).sum::<f32>() / t as f32);
                    eprintln!("layer {l}: |mean| {nm:.3}, mean |row| {nx:.3}");
                    for i in 0..t {
                        for d in 0..D {
                            x[i * D + d] -= mu[d];
                        }
                    }
                }
            }
            // keys and values in the rotated spaces: exact, mse b, prod (b-1 + qjl), values mse b
            let ky: Vec<Vec<f32>> = (0..t).map(|i| rotate(&k[i * D..(i + 1) * D], &sk)).collect();
            let km: Vec<Vec<f32>> = (0..t).map(|i| dequantize_rotated(&quantize(&k[i * D..(i + 1) * D], &cb, &sk), &cb)).collect();
            let kp: Vec<(Vec<f32>, Vec<f32>, f32)> = (0..t).map(|i| {
                let base = dequantize_rotated(&quantize(&k[i * D..(i + 1) * D], &cbm, &sk), &cbm);
                let r: Vec<f32> = ky[i].iter().zip(&base).map(|(a, c)| a - c).collect();
                let g = r.iter().map(|x| x * x).sum::<f32>().sqrt();
                (base, sx(&r).iter().map(|x| if *x >= 0.0 { 1.0 } else { -1.0 }).collect(), g)
            }).collect();
            let vy: Vec<Vec<f32>> = (0..t).map(|i| rotate(&v[i * D..(i + 1) * D], &sv)).collect();
            let vm: Vec<Vec<f32>> = (0..t).map(|i| dequantize_rotated(&quantize(&v[i * D..(i + 1) * D], &cbv, &sv), &cbv)).collect();
            let (mut lk, mut lp, mut lo, mut lop, mut ln) = (0f64, 0f64, 0f64, 0f64, 0usize);
            for row in (64..t).step_by(37) {
                for h in 0..16 {
                    let qy = rotate(&q[(row * 16 + h) * D..(row * 16 + h + 1) * D], &sk);
                    let sq = sx(&qy);
                    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
                    let c = std::f32::consts::FRAC_PI_2.sqrt() / D as f32;
                    let se: Vec<f32> = (0..=row).map(|j| dot(&qy, &ky[j]) / 16.0).collect();
                    let sm: Vec<f32> = (0..=row).map(|j| dot(&qy, &km[j]) / 16.0).collect();
                    let sp: Vec<f32> = (0..=row).map(|j| (dot(&qy, &kp[j].0) + c * kp[j].2 * dot(&sq, &kp[j].1)) / 16.0).collect();
                    let soft = |s: &[f32]| -> Vec<f64> {
                        let m = s.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                        let e: Vec<f64> = s.iter().map(|x| (*x as f64 - m).exp()).collect();
                        let z: f64 = e.iter().sum();
                        e.iter().map(|x| x / z).collect()
                    };
                    let (pe, pm, pp) = (soft(&se), soft(&sm), soft(&sp));
                    let kl = |p: &[f64], q: &[f64]| p.iter().zip(q).map(|(a, b)| if *a > 0.0 { a * (a / b.max(1e-300)).ln() } else { 0.0 }).sum::<f64>();
                    lk += kl(&pe, &pm);
                    lp += kl(&pe, &pp);
                    // outputs (rotated space; the error is the same after the rotation back)
                    let out = |p: &[f64], vv: &[Vec<f32>]| -> Vec<f64> {
                        let mut o = vec![0f64; D];
                        for (j, w) in p.iter().enumerate() {
                            for d in 0..D {
                                o[d] += w * vv[j][d] as f64;
                            }
                        }
                        o
                    };
                    let oe = out(&pe, &vy);
                    let n = oe.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
                    let err = |o: Vec<f64>| o.iter().zip(&oe).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt() / n;
                    lo += err(out(&pm, &vm));
                    lop += err(out(&pp, &vm));
                    ln += 1;
                }
            }
            println!("{l:>5} {b:>4} {:>12.6} {:>12.6} {:>12.5} {:>12.5}", lk / ln as f64, lp / ln as f64, lo / ln as f64, lop / ln as f64);
            tk += lk;
            tp += lp;
            to += lo;
            top_ += lop;
            cnt += ln;
        }
        println!("{:>5} {b:>4} {:>12.6} {:>12.6} {:>12.5} {:>12.5}", "all", tk / cnt as f64, tp / cnt as f64, to / cnt as f64, top_ / cnt as f64);
    }
}
