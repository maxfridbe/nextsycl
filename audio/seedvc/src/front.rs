//! The signal processing around the models, on the host: the Whisper feature extractor's 80-band log mel of a 30 s window (the content
//! encoder's input), the 44.1 kHz 128-band log mel of Seed-VC's `mel_spectrogram` (the diffusion's target and prompt) and RMVPE's 128-band
//! log mel (the pitch network's input). The transforms are float64 (Bluestein's chirp-z over a power-of-two FFT, any length), threaded
//! over frames; the filter banks are librosa's.

use std::f64::consts::PI;

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).min(16)
}

/// `f(i)` for i in 0..n over the cores, each result its own slot (chunks of consecutive i)
fn par_map<T: Send + Default + Clone>(n: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let mut out = vec![T::default(); n];
    let per = n.div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per).enumerate() {
            s.spawn(move || {
                for (j, o) in chunk.iter_mut().enumerate() {
                    *o = f(ci * per + j);
                }
            });
        }
    });
    out
}

/// In-place radix-2 FFT of a power-of-two length (float64)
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
        let (wr, wi): (Vec<f64>, Vec<f64>) = (0..len / 2).map(|k| ((ang * k as f64).cos(), (ang * k as f64).sin())).unzip();
        for i in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (a, b) = (i + k, i + k + len / 2);
                let (tr, ti) = (re[b] * wr[k] - im[b] * wi[k], re[b] * wi[k] + im[b] * wr[k]);
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// A real FFT of any length n (Bluestein's chirp-z over a power-of-two FFT): bins 0..=n/2
pub struct Rfft {
    n: usize,
    m: usize,
    cr: Vec<f64>,
    ci: Vec<f64>,
    br: Vec<f64>,
    bi: Vec<f64>,
}

impl Rfft {
    pub fn new(n: usize) -> Rfft {
        let m = (2 * n - 1).next_power_of_two();
        // the chirp w_k = exp(-i pi k^2 / n), k^2 taken mod 2n to keep the angle small
        let (cr, ci): (Vec<f64>, Vec<f64>) = (0..n).map(|k| {
            let a = -PI * ((k * k) % (2 * n)) as f64 / n as f64;
            (a.cos(), a.sin())
        }).unzip();
        let mut br = vec![0f64; m];
        let mut bi = vec![0f64; m];
        for k in 0..n {
            br[k] = cr[k];
            bi[k] = -ci[k];
            if k > 0 {
                br[m - k] = cr[k];
                bi[m - k] = -ci[k];
            }
        }
        fft(&mut br, &mut bi);
        Rfft { n, m, cr, ci, br, bi }
    }

    /// bins 0..=n/2 of the transform of `x` (n values): (re, im)
    pub fn run(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (n, m) = (self.n, self.m);
        let mut ar = vec![0f64; m];
        let mut ai = vec![0f64; m];
        for k in 0..n {
            ar[k] = x[k] * self.cr[k];
            ai[k] = x[k] * self.ci[k];
        }
        fft(&mut ar, &mut ai);
        // multiply by the chirp's transform, then the inverse transform through a conjugate: conj(fft(conj(y))) / m
        for i in 0..m {
            let (r, q) = (ar[i] * self.br[i] - ai[i] * self.bi[i], ar[i] * self.bi[i] + ai[i] * self.br[i]);
            ar[i] = r;
            ai[i] = -q;
        }
        fft(&mut ar, &mut ai);
        let bins = n / 2 + 1;
        let (mut re, mut im) = (vec![0f64; bins], vec![0f64; bins]);
        for k in 0..bins {
            let (r, q) = (ar[k] / m as f64, -ai[k] / m as f64);
            re[k] = r * self.cr[k] - q * self.ci[k];
            im[k] = r * self.ci[k] + q * self.cr[k];
        }
        (re, im)
    }
}

/// librosa.filters.mel (norm 'slaney'; the Slaney scale, or the HTK one with `htk`): [n_mels, n_fft / 2 + 1], float32 as librosa returns it
pub fn mel_filters(sr: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64, htk: bool) -> Vec<f32> {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    let hz_to_mel = |f: f64| {
        if htk {
            2595.0 * (1.0 + f / 700.0).log10()
        } else if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| {
        if htk {
            700.0 * (10f64.powf(m / 2595.0) - 1.0)
        } else if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            f_sp * m
        }
    };
    let (lo, hi) = (hz_to_mel(fmin), hz_to_mel(fmax));
    let mel_f: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64)).collect();
    let bins = n_fft / 2 + 1;
    let fft_f: Vec<f64> = (0..bins).map(|k| sr / 2.0 * k as f64 / (bins - 1) as f64).collect();
    let mut w = vec![0f32; n_mels * bins];
    for i in 0..n_mels {
        let (d0, d1) = (mel_f[i + 1] - mel_f[i], mel_f[i + 2] - mel_f[i + 1]);
        let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
        for (k, f) in fft_f.iter().enumerate() {
            let lower = (f - mel_f[i]) / d0;
            let upper = (mel_f[i + 2] - f) / d1;
            w[i * bins + k] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

/// torch.hann_window(n) (periodic)
pub fn hann(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()).collect()
}

/// torch's "reflect" padding: `pad` samples each side
pub fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    let at = |i: isize| -> f32 {
        // the index reflected into [0, n)
        let mut j = i;
        let period = 2 * (n as isize - 1).max(1);
        j = j.rem_euclid(period);
        if j >= n as isize {
            j = period - j;
        }
        x[(j as usize).min(n - 1)]
    };
    (-(pad as isize)..(n + pad) as isize).map(at).collect()
}

/// Whisper's frames in a 30 s window and its samples
pub const WINDOW_FRAMES: usize = 3000;
pub const WINDOW_SAMPLES: usize = 480_000;

/// The Whisper feature extractor (transformers' WhisperFeatureExtractor, 80 bands) of 16 kHz samples: zero padded (or cut) to 30 s, n_fft 400,
/// hop 160, centered (reflect), the last frame dropped, power, mel (Slaney), log10 floored at 1e-10, floored 8 below the peak, scaled:
/// [80, 3000] channel-first
pub fn whisper_features(x: &[f32], filters: &[f32]) -> Vec<f32> {
    let (n_fft, hop, bins) = (400usize, 160usize, 201usize);
    let mut w = x[..x.len().min(WINDOW_SAMPLES)].to_vec();
    w.resize(WINDOW_SAMPLES, 0.0);
    let padded = reflect_pad(&w, n_fft / 2);
    let frames = (padded.len() - n_fft) / hop;
    debug_assert_eq!(frames, WINDOW_FRAMES);
    let rf = Rfft::new(n_fft);
    let win = hann(n_fft);
    let power: Vec<Vec<f32>> = par_map(frames, &|f| {
        let seg: Vec<f64> = (0..n_fft).map(|i| padded[f * hop + i] as f64 * win[i]).collect();
        let (re, im) = rf.run(&seg);
        (0..bins).map(|k| (re[k] * re[k] + im[k] * im[k]) as f32).collect()
    });
    let n_mels = filters.len() / bins;
    let mut mel = vec![0f32; n_mels * frames];
    let mut mx = f32::MIN;
    for m in 0..n_mels {
        for f in 0..frames {
            let s: f32 = (0..bins).map(|k| filters[m * bins + k] * power[f][k]).sum();
            let l = s.max(1e-10).log10();
            mel[m * frames + f] = l;
            mx = mx.max(l);
        }
    }
    for v in mel.iter_mut() {
        *v = ((*v).max(mx - 8.0) + 4.0) / 4.0;
    }
    mel
}

/// Seed-VC's `mel_spectrogram` of 44.1 kHz samples (n_fft 2048, hop 512, window 2048, 128 Slaney bands to 22,050 Hz): the signal reflect padded
/// by 768 each side, not centered, magnitude with 1e-9 under the root, natural log floored at 1e-5: [128, frames] channel-first
pub fn mel_dit(x: &[f32], filters: &[f32]) -> (Vec<f32>, usize) {
    let (n_fft, hop, bins) = (2048usize, 512usize, 1025usize);
    if x.len() <= (n_fft - hop) / 2 {
        return (Vec::new(), 0);
    }
    let padded = reflect_pad(x, (n_fft - hop) / 2);
    if padded.len() < n_fft {
        return (Vec::new(), 0);
    }
    let frames = (padded.len() - n_fft) / hop + 1;
    let rf = Rfft::new(n_fft);
    let win = hann(n_fft);
    let rows: Vec<Vec<f32>> = par_map(frames, &|f| {
        let seg: Vec<f64> = (0..n_fft).map(|i| padded[f * hop + i] as f64 * win[i]).collect();
        let (re, im) = rf.run(&seg);
        let mag: Vec<f32> = (0..bins).map(|k| ((re[k] * re[k] + im[k] * im[k]) as f32 + 1e-9).sqrt()).collect();
        (0..128).map(|m| {
            let s: f32 = (0..bins).map(|k| filters[m * bins + k] * mag[k]).sum();
            s.max(1e-5).ln()
        }).collect()
    });
    let mut out = vec![0f32; 128 * frames];
    for (f, r) in rows.iter().enumerate() {
        for (m, v) in r.iter().enumerate() {
            out[m * frames + f] = *v;
        }
    }
    (out, frames)
}

/// RMVPE's mel of 16 kHz samples (n_fft 1024, hop 160, centered, 128 HTK bands from 30 to 8,000 Hz, magnitude, natural log floored at 1e-5):
/// [128, frames] channel-first, frames = len / 160 + 1
pub fn mel_rmvpe(x: &[f32], filters: &[f32]) -> (Vec<f32>, usize) {
    let (n_fft, hop, bins) = (1024usize, 160usize, 513usize);
    if x.len() <= n_fft / 2 {
        return (Vec::new(), 0);
    }
    let padded = reflect_pad(x, n_fft / 2);
    let frames = (padded.len() - n_fft) / hop + 1;
    let rf = Rfft::new(n_fft);
    let win = hann(n_fft);
    let rows: Vec<Vec<f32>> = par_map(frames, &|f| {
        let seg: Vec<f64> = (0..n_fft).map(|i| padded[f * hop + i] as f64 * win[i]).collect();
        let (re, im) = rf.run(&seg);
        let mag: Vec<f32> = (0..bins).map(|k| ((re[k] * re[k] + im[k] * im[k]) as f32).sqrt()).collect();
        (0..128).map(|m| {
            let s: f32 = (0..bins).map(|k| filters[m * bins + k] * mag[k]).sum();
            s.max(1e-5).ln()
        }).collect()
    });
    let mut out = vec![0f32; 128 * frames];
    for (f, r) in rows.iter().enumerate() {
        for (m, v) in r.iter().enumerate() {
            out[m * frames + f] = *v;
        }
    }
    (out, frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bluestein_matches_a_direct_transform() {
        for n in [400usize, 1024, 2048, 7] {
            let x: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 11) as f64 - 5.0).collect();
            let (re, im) = Rfft::new(n).run(&x);
            for k in [0, 1, n / 3, n / 2] {
                let (mut dr, mut di) = (0.0, 0.0);
                for (j, v) in x.iter().enumerate() {
                    let a = -2.0 * PI * ((k * j) % n) as f64 / n as f64;
                    dr += v * a.cos();
                    di += v * a.sin();
                }
                assert!((re[k] - dr).abs() < 1e-8 && (im[k] - di).abs() < 1e-8, "n {n} bin {k}: {} {} vs {dr} {di}", re[k], im[k]);
            }
        }
    }

    #[test]
    fn reflect_padding_mirrors_without_the_edge() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(reflect_pad(&x, 2), vec![3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0]);
    }

    #[test]
    fn filter_banks_have_their_librosa_shapes() {
        let w = mel_filters(16000.0, 400, 80, 0.0, 8000.0, false);
        assert_eq!(w.len(), 80 * 201);
        assert!(w.iter().all(|v| *v >= 0.0) && w[..201].iter().sum::<f32>() > 0.0);
        let h = mel_filters(16000.0, 1024, 128, 30.0, 8000.0, true);
        assert_eq!(h.len(), 128 * 513);
        // an HTK bank's first filter starts at 30 Hz: nothing below it
        assert!(h[..2].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn a_whisper_window_is_30_seconds_and_the_mels_have_a_frame_a_hop() {
        let x: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let f = whisper_features(&x, &mel_filters(16000.0, 400, 80, 0.0, 8000.0, false));
        assert_eq!(f.len(), 80 * WINDOW_FRAMES);
        let (m, n) = mel_rmvpe(&x, &mel_filters(16000.0, 1024, 128, 30.0, 8000.0, true));
        assert_eq!((n, m.len()), (101, 128 * 101));
        let y: Vec<f32> = (0..44100).map(|i| (i as f32 * 0.02).sin() * 0.3).collect();
        let (m, n) = mel_dit(&y, &mel_filters(44100.0, 2048, 128, 0.0, 22050.0, false));
        assert_eq!((n, m.len()), (86, 128 * 86));
    }
}
