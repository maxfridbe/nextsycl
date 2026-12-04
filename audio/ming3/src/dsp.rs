//! The signal processing the clone path needs ahead of the models, on the host: torchaudio's windowed-sinc resampler
//! (`sinc_interp_hann`, 6 zero crossings, roll-off 0.99) and Kaldi's log mel filter bank (torchaudio.compliance.kaldi.fbank
//! with the speaker model's settings: 80 bins, no dither, 16 kHz, Povey window).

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

fn fft(re: &mut [f64], im: &mut [f64]) {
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
        let ang = -2.0 * PI / len as f64;
        for i in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (i + k, i + k + len / 2);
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

fn mel(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

/// Kaldi's log mel filter bank of 16 kHz samples: [frames, 80], each frame 25 ms every 10 ms, the mean of each bin over time
/// taken out (what the speaker model is fed)
pub fn fbank(x: &[f32]) -> Option<Vec<f32>> {
    const WIN: usize = 400;
    const SHIFT: usize = 160;
    const FFT: usize = 512;
    const BINS: usize = 80;
    if x.len() < WIN {
        return None;
    }
    let frames = 1 + (x.len() - WIN) / SHIFT;
    // Povey: a Hann window (symmetric) to the power 0.85
    let window: Vec<f64> = (0..WIN).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / (WIN - 1) as f64).cos()).powf(0.85)).collect();
    // the mel filters on the first 256 bins (the last column of the 257 is zero)
    let (ml, mh) = (mel(20.0), mel(8000.0));
    let delta = (mh - ml) / (BINS + 1) as f64;
    let mut banks = vec![0f64; BINS * 256];
    for b in 0..BINS {
        let (l, c, r) = (ml + b as f64 * delta, ml + (b + 1) as f64 * delta, ml + (b + 2) as f64 * delta);
        for k in 0..256 {
            let m = mel(16000.0 / FFT as f64 * k as f64);
            let (up, down) = ((m - l) / (c - l), (r - m) / (r - c));
            banks[b * 256 + k] = up.min(down).max(0.0);
        }
    }
    let mut out = vec![0f32; frames * BINS];
    let eps = f32::EPSILON as f64;
    for f in 0..frames {
        let mut s: Vec<f64> = x[f * SHIFT..f * SHIFT + WIN].iter().map(|v| *v as f64).collect();
        let mean = s.iter().sum::<f64>() / WIN as f64;
        s.iter_mut().for_each(|v| *v -= mean);
        let mut re = vec![0f64; FFT];
        let mut im = vec![0f64; FFT];
        re[0] = (s[0] - 0.97 * s[0]) * window[0];
        for i in 1..WIN {
            re[i] = (s[i] - 0.97 * s[i - 1]) * window[i];
        }
        fft(&mut re, &mut im);
        let power: Vec<f64> = (0..256).map(|k| re[k] * re[k] + im[k] * im[k]).collect();
        for b in 0..BINS {
            let e: f64 = banks[b * 256..(b + 1) * 256].iter().zip(&power).map(|(a, p)| a * p).sum();
            out[f * BINS + b] = e.max(eps).ln() as f32;
        }
    }
    for b in 0..BINS {
        let m = (0..frames).map(|f| out[f * BINS + b] as f64).sum::<f64>() / frames as f64;
        for f in 0..frames {
            out[f * BINS + b] -= m as f32;
        }
    }
    Some(out)
}

/// Trailing silence cut (frontend/audio_processing.py): 0.1 s frames scanned back for one whose mean magnitude is above
/// 1e-3, 0.3 s kept past it
pub fn trim_trailing_silence(x: &[f32], rate: u32) -> Vec<f32> {
    let frame = (rate as f64 * 0.1) as usize;
    let tail = (rate as f64 * 0.3) as usize;
    if x.is_empty() {
        return Vec::new();
    }
    if frame == 0 || x.len() < frame {
        return x[..tail.min(x.len())].to_vec();
    }
    let n = (x.len() - frame) / frame + 1;
    let x = &x[..n * frame];
    let score = |i: usize| x[i * frame..(i + 1) * frame].iter().map(|v| v.abs()).sum::<f32>() / frame as f32;
    let mut i = n as isize - 1;
    while i >= 0 && score(i as usize) <= 1e-3 {
        i -= 1;
    }
    if i < 0 {
        return x[..tail.min(x.len())].to_vec();
    }
    x[..((i as usize) * frame + frame + tail).min(x.len())].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_keeps_a_tone_and_the_length() {
        let x: Vec<f32> = (0..44100).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44100.0).sin()).collect();
        let y = resample(&x, 44100, 16000);
        assert_eq!(y.len(), 16000);
        for (i, v) in y.iter().enumerate().take(14000).skip(2000) {
            let want = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin();
            assert!((v - want).abs() < 2e-3, "{i}: {v} vs {want}");
        }
        let z = resample(&y, 16000, 44100);
        assert_eq!(z.len(), 44100);
    }

    #[test]
    fn fbank_frames_and_zero_mean() {
        let x: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let f = fbank(&x).unwrap();
        assert_eq!(f.len(), (1 + (16000 - 400) / 160) * 80);
        for b in 0..80 {
            let m: f32 = (0..98).map(|t| f[t * 80 + b]).sum::<f32>() / 98.0;
            assert!(m.abs() < 1e-4);
        }
        assert!(fbank(&x[..300]).is_none());
    }

    #[test]
    fn silence_is_trimmed_to_a_tail() {
        let mut x = vec![0.1f32; 4410 * 5];
        x.extend(vec![0.0; 44100 * 2]);
        let y = trim_trailing_silence(&x, 44100);
        assert_eq!(y.len(), 4410 * 5 + 13230);
        assert_eq!(trim_trailing_silence(&vec![0.0; 44100], 44100).len(), 13230);
    }
}
