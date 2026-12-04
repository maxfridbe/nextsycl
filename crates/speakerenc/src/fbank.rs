//! CAM++'s front end: Kaldi's fbank as torchaudio's `compliance.kaldi.fbank` makes it (25 / 10 ms frames at 16 kHz, Povey
//! window, pre-emphasis 0.97, a 512-point power spectrum, 80 mel banks from 20 Hz, a log floor at float32's epsilon; then
//! the mean over time removed). On the host, float64, a few threads (a few ms).

use crate::util::{fft, par_rows};

/// Kaldi's fbank of 16 kHz samples (floats as they are: not scaled to 16 bits), [frames, 80] row-major, the frames' mean removed
pub fn fbank(wav: &[f32]) -> Vec<f32> {
    let (win, shift, nfft, bins) = (400usize, 160usize, 512usize, 80usize);
    if wav.len() < win {
        return Vec::new();
    }
    let frames = 1 + (wav.len() - win) / shift;
    // the Povey window: a Hann window (symmetric) to the 0.85
    let window: Vec<f64> = (0..win).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (win as f64 - 1.0)).cos()).powf(0.85)).collect();
    let mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
    let (low, high) = (mel(20.0), mel(8000.0));
    let delta = (high - low) / (bins as f64 + 1.0);
    let bin_w = 16000.0 / nfft as f64;
    let banks: Vec<Vec<f64>> = (0..bins).map(|b| {
        let (l, c, r) = (low + b as f64 * delta, low + (b as f64 + 1.0) * delta, low + (b as f64 + 2.0) * delta);
        (0..nfft / 2).map(|k| {
            let m = mel(bin_w * k as f64);
            ((m - l) / (c - l)).min((r - m) / (r - c)).max(0.0)
        }).collect()
    }).collect();
    let eps = f32::EPSILON as f64;
    let mut out = vec![0f32; frames * bins];
    // the frames are independent: each thread's rows
    par_rows(&mut out, bins, &|f, row| {
        let mut buf = vec![0f64; nfft];
        let (mut re, mut im) = (vec![0f64; nfft], vec![0f64; nfft]);
        let x = &wav[f * shift..f * shift + win];
        let mean = x.iter().map(|v| *v as f64).sum::<f64>() / win as f64;
        let d: Vec<f64> = x.iter().map(|v| *v as f64 - mean).collect();
        for i in 0..win {
            // pre-emphasis against the previous sample (the first against itself)
            let prev = if i == 0 { d[0] } else { d[i - 1] };
            buf[i] = (d[i] - 0.97 * prev) * window[i];
        }
        re.copy_from_slice(&buf);
        fft(&mut re, &mut im);
        let power: Vec<f64> = (0..nfft / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect();
        for (b, bank) in banks.iter().enumerate() {
            let e: f64 = bank.iter().zip(&power).map(|(w, p)| w * p).sum();
            row[b] = e.max(eps).ln() as f32;
        }
    });
    for b in 0..bins {
        let m = (0..frames).map(|f| out[f * bins + b] as f64).sum::<f64>() / frames as f64;
        for f in 0..frames {
            out[f * bins + b] -= m as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fbank_frames_and_zero_mean() {
        let wav: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let fb = fbank(&wav);
        assert_eq!(fb.len(), (1 + (16000 - 400) / 160) * 80);
        for b in 0..80 {
            let m: f32 = (0..fb.len() / 80).map(|f| fb[f * 80 + b]).sum::<f32>() / (fb.len() / 80) as f32;
            assert!(m.abs() < 1e-3, "bin {b} mean {m}");
        }
        assert!(fbank(&wav[..100]).is_empty());
    }
}
