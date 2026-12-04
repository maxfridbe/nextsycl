//! What the encoders' front ends and host paths share: an FFT, threads over rows, floats as bytes, the packed weights.

pub fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16)
}

/// Run `f(row, out_row)` for every row of `out` (rows of `len`) on the threads
pub fn par_rows(out: &mut [f32], len: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    let rows = out.len() / len.max(1);
    let per = rows.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * len).enumerate() {
            s.spawn(move || {
                for (r, row) in chunk.chunks_mut(len).enumerate() {
                    f(ci * per + r, row);
                }
            });
        }
    });
}

/// Floats as their bytes
pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// An in-place radix-2 FFT of `re`, `im` (a power of two long)
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for s in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (s + k, s + k + len / 2);
                let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// The weights of a plan packed for the card: every array 16-byte aligned (the kernels read vectors)
#[derive(Default)]
pub struct Pack {
    pub data: Vec<f32>,
}

impl Pack {
    pub fn push(&mut self, v: &[f32]) -> usize {
        while !self.data.len().is_multiple_of(4) {
            self.data.push(0.0);
        }
        let at = self.data.len();
        self.data.extend_from_slice(v);
        at
    }
}

/// w [co, ci, taps] as [ci][taps][co] x the per-output scale; the bias (the convolution's, scaled, plus the shift)
pub fn fold(w: &[f32], bias: Option<&[f32]>, co: usize, ci: usize, taps: usize, post: Option<(&[f32], &[f32])>) -> (Vec<f32>, Option<Vec<f32>>) {
    let mut out = vec![0f32; w.len()];
    for o in 0..co {
        let s = post.map_or(1.0, |p| p.0[o]);
        for c in 0..ci {
            for t in 0..taps {
                out[(c * taps + t) * co + o] = w[(o * ci + c) * taps + t] * s;
            }
        }
    }
    let b = match (bias, post) {
        (None, None) => None,
        (b, p) => Some((0..co).map(|o| b.map_or(0.0, |b| b[o]) * p.map_or(1.0, |p| p.0[o]) + p.map_or(0.0, |p| p.1[o])).collect()),
    };
    (out, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fft_matches_a_direct_transform() {
        let x: Vec<f64> = (0..16).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
        let (mut re, mut im) = (x.clone(), vec![0.0; 16]);
        fft(&mut re, &mut im);
        for k in 0..16 {
            let (mut r, mut i) = (0.0, 0.0);
            for (n, v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * n) as f64 / 16.0;
                r += v * a.cos();
                i += v * a.sin();
            }
            assert!((re[k] - r).abs() < 1e-9 && (im[k] - i).abs() < 1e-9, "bin {k}");
        }
    }

    #[test]
    fn folding_a_norm_into_a_convolution_keeps_its_layout_and_result() {
        // w [co 2, ci 2, taps 3]
        let w: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 2.0).collect();
        let (scale, shift) = ([2.0f32, -1.0], [0.25f32, 0.5]);
        let (f, b) = fold(&w, Some(&[1.0, 2.0]), 2, 2, 3, Some((&scale, &shift)));
        let x: Vec<f32> = (0..6).map(|i| (i as f32 * 0.7).sin()).collect(); // [ci 2, taps 3]
        for o in 0..2 {
            let direct: f32 = (0..6).map(|j| w[o * 6 + j] * x[j]).sum::<f32>() + [1.0, 2.0][o];
            let want = direct * scale[o] + shift[o];
            let got: f32 = (0..6).map(|j| f[j * 2 + o] * x[j]).sum::<f32>() + b.as_ref().expect("a bias")[o];
            assert!((want - got).abs() < 1e-5, "channel {o}: {want} vs {got}");
        }
        assert!(fold(&w, None, 2, 2, 3, None).1.is_none());
    }
}
