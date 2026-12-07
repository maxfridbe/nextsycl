//! The resampler the engine reads recordings through, on the host: torchaudio's windowed-sinc `resample` (`sinc_interp_hann`, 6 zero
//! crossings, roll-off 0.99), as the reference's `load_wav` applies it. The mels and the vocoder's source are `front.rs`.

use std::f64::consts::PI;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// torchaudio.functional.resample of mono samples (the kernel in float64, applied in float32 sums as torch's conv1d does)
pub fn resample(x: &[f32], rate: u32, to: u32) -> Vec<f32> {
    if rate == to || x.is_empty() {
        return x.to_vec();
    }
    let g = gcd(rate as u64, to as u64);
    let (orig, new) = ((rate as u64 / g) as usize, (to as u64 / g) as usize);
    let lw = 6.0f64;
    let base = orig.min(new) as f64 * 0.99;
    let width = (lw * orig as f64 / base).ceil() as usize;
    let len = 2 * width + orig;
    // kernels [new, len]
    let mut k = vec![0f32; new * len];
    let scale = base / orig as f64;
    for j in 0..new {
        for m in 0..len {
            let idx = (m as f64 - width as f64) / orig as f64;
            let mut t = (-(j as f64) / new as f64 + idx) * base;
            t = t.clamp(-lw, lw);
            let window = (t * PI / lw / 2.0).cos().powi(2);
            let tp = t * PI;
            let sinc = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            k[j * len + m] = (sinc * window * scale) as f32;
        }
    }
    let frames = (x.len() + 2 * width + orig - len) / orig + 1;
    let mut padded = vec![0f32; width];
    padded.extend_from_slice(x);
    padded.extend(std::iter::repeat_n(0.0, width + orig));
    let mut out = vec![0f32; frames * new];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
    let per = frames.div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * new).enumerate() {
            let (padded, k) = (&padded, &k);
            s.spawn(move || {
                for (fi, row) in chunk.chunks_mut(new).enumerate() {
                    let f = ci * per + fi;
                    let win = &padded[f * orig..f * orig + len];
                    for (j, o) in row.iter_mut().enumerate() {
                        *o = k[j * len..(j + 1) * len].iter().zip(win).map(|(a, b)| a * b).sum();
                    }
                }
            });
        }
    });
    out.truncate((new * x.len()).div_ceil(orig));
    out
}
