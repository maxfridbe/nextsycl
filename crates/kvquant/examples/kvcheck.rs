//! kvcheck Q K V OUT BITS [R0]: a GPU pass's attention output (`attn_out-L` tap, [t][16][256], MQA, scale 1/16, every causal
//! key; Q and OUT rows are positions R0.., K and V every position from 0) against this crate's CPU reference of the same TurboQuant caches (keys and values at BITS) and against exact
//! float attention: the kernels' check on a real layer.
use nextsycl_kvquant::{codebook, dequantize, quantize, signs, Role};

fn read(p: &str) -> Vec<f32> {
    std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}")).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (q, k, v, out) = (read(&a[1]), read(&a[2]), read(&a[3]), read(&a[4]));
    // BITS: keys and values, or KEYS,VALUES
    let bs: Vec<u8> = a.get(5).map_or(vec![4], |x| x.split(',').map(|v| v.parse().unwrap()).collect());
    let (b, bv) = (bs[0], *bs.last().unwrap());
    const D: usize = 256;
    let t = k.len() / D;
    let r0: usize = a.get(6).map_or(0, |x| x.parse().unwrap());
    let (cb, cbv, sk, sv) = (codebook(b, D), codebook(bv, D), signs(D, Role::Keys), signs(D, Role::Values));
    let kq: Vec<Vec<f32>> = (0..t).map(|i| dequantize(&quantize(&k[i * D..(i + 1) * D], &cb, &sk), &cb, &sk)).collect();
    let vq: Vec<Vec<f32>> = (0..t).map(|i| dequantize(&quantize(&v[i * D..(i + 1) * D], &cbv, &sv), &cbv, &sv)).collect();
    let ke: Vec<Vec<f32>> = (0..t).map(|i| k[i * D..(i + 1) * D].to_vec()).collect();
    let ve: Vec<Vec<f32>> = (0..t).map(|i| v[i * D..(i + 1) * D].to_vec()).collect();
    let attn = |row: usize, h: usize, kk: &[Vec<f32>], vv: &[Vec<f32>]| -> Vec<f64> {
        let qh = &q[((row - r0) * 16 + h) * D..((row - r0) * 16 + h + 1) * D];
        let s: Vec<f64> = (0..=row).map(|j| kk[j].iter().zip(qh).map(|(a, b)| (*a * *b) as f64).sum::<f64>() / 16.0).collect();
        let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        let mut o = vec![0f64; D];
        for (j, w) in e.iter().enumerate() {
            for d in 0..D {
                o[d] += w / z * vv[j][d] as f64;
            }
        }
        o
    };
    let (mut e_gq, mut e_ge, mut e_qe, mut n2) = (0f64, 0f64, 0f64, 0f64);
    for row in (r0..t).step_by(7) {
        for h in 0..16 {
            let oq = attn(row, h, &kq, &vq);
            let oe = attn(row, h, &ke, &ve);
            let g = &out[((row - r0) * 16 + h) * D..((row - r0) * 16 + h + 1) * D];
            for d in 0..D {
                e_gq += (g[d] as f64 - oq[d]).powi(2);
                e_ge += (g[d] as f64 - oe[d]).powi(2);
                e_qe += (oq[d] - oe[d]).powi(2);
                n2 += oe[d].powi(2);
            }
        }
    }
    println!("relative error: GPU vs the CPU TurboQuant reference {:.5}, GPU vs exact {:.5}, CPU TurboQuant vs exact {:.5}", (e_gq / n2).sqrt(), (e_ge / n2).sqrt(),
             (e_qe / n2).sqrt());
}
