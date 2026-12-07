//! The signal processing around the models, on the host: Whisper's 128-band log mel (the speech tokenizer's input), the 24 kHz
//! 80-band log mel of Matcha / CosyVoice (the flow's prompt condition) and the vocoder's source (a sine excitation from the F0) with its
//! 16-point STFT. The transforms are float64 (Bluestein's chirp-z over a power-of-two FFT, any length), threaded over frames.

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

/// librosa.filters.mel (Slaney scale and norm): [n_mels, n_fft / 2 + 1], float32 as librosa returns it
pub fn mel_filters(sr: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<f32> {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = (6.4f64).ln() / 27.0;
    let hz_to_mel = |f: f64| if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp };
    let mel_to_hz = |m: f64| if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m };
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
fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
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

/// Whisper's log-mel spectrogram of 16 kHz samples (whisper.log_mel_spectrogram: n_fft 400, hop 160, centered, the last frame
/// dropped, 128 bands, log10, floored 8 below the peak, scaled): [128, frames] channel-first
pub fn whisper_mel(x: &[f32], filters: &[f32]) -> (Vec<f32>, usize) {
    let (n_fft, hop, bins) = (400usize, 160usize, 201usize);
    if x.len() < hop {
        return (Vec::new(), 0);
    }
    let padded = reflect_pad(x, n_fft / 2);
    let frames = (padded.len() - n_fft) / hop;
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
    (mel, frames)
}

/// Matcha's mel (cosyvoice's feat_extractor: n_fft 1920, hop 480, 24 kHz, 80 bands from 0 to 12 kHz, reflect padded by 720, not
/// centered, magnitude + 1e-9 under the root, natural log floored at 1e-5): [frames, 80] time-major
pub fn matcha_mel(x: &[f32], filters: &[f32]) -> (Vec<f32>, usize) {
    let (n_fft, hop, bins) = (1920usize, 480usize, 961usize);
    if x.len() < hop {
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
        (0..80).map(|m| {
            let s: f32 = (0..bins).map(|k| filters[m * bins + k] * mag[k]).sum();
            s.max(1e-5).ln()
        }).collect()
    });
    (rows.into_iter().flatten().collect(), frames)
}

/// The vocoder's sine source (CosyVoice3's causal SineGen2 + SourceModuleHnNSF, as its checkpoint's buffers make it): from the F0
/// per mel frame, 480 samples a frame, 8 harmonics over the fundamental. `noise(n, k)` is the uniform [0, 1) the checkpoint keeps in
/// a buffer (sample n, harmonic k); `lin` the merge layer's weights and bias. The phase is held per frame (the causal mode
/// upsamples it nearest), accumulated in float64 and rounded to float32 per frame as torch's cumsum does.
pub fn source(f0: &[f32], lin: &[f32], bias: f32, noise: &(dyn Fn(usize, usize) -> f32 + Sync)) -> Vec<f32> {
    let t = f0.len();
    let hop = 480usize;
    let sr = 24000.0f32;
    let mut phase = vec![0f32; t * 9];
    for k in 0..9 {
        let mut acc = 0f64;
        for i in 0..t {
            let fnk = f0[i] * (k + 1) as f32;
            let rad = (fnk / sr) % 1.0;
            acc += rad as f64;
            let cs = acc as f32;
            phase[i * 9 + k] = ((cs * 2.0) * std::f32::consts::PI) * hop as f32;
        }
    }
    let mut out = vec![0f32; t * hop];
    let per = out.len().div_ceil(threads()).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per).enumerate() {
            let phase = &phase;
            s.spawn(move || {
                for (j, o) in chunk.iter_mut().enumerate() {
                    let n = ci * per + j;
                    let i = n / hop;
                    let voiced = f0[i] > 10.0;
                    let noise_amp = if voiced { 0.003f32 } else { 0.1f32 / 3.0 };
                    let mut a = bias;
                    for k in 0..9 {
                        let sine = if voiced { phase[i * 9 + k].sin() * 0.1 } else { 0.0 };
                        a += (sine + noise_amp * noise(n, k)) * lin[k];
                    }
                    *o = a.tanh();
                }
            });
        }
    });
    out
}

/// torch.stft(x, 16, 4, 16, hann window, center, reflect) of the source: real parts then imaginary parts, [18, frames] channel-first,
/// frames = len / 4 + 1
pub fn stft16(x: &[f32]) -> (Vec<f32>, usize) {
    let padded = reflect_pad(x, 8);
    let frames = (padded.len() - 16) / 4 + 1;
    let win = hann(16);
    let tw: Vec<(f64, f64)> = (0..9 * 16).map(|i| {
        let (k, j) = (i / 16, i % 16);
        let a = -2.0 * PI * ((k * j) % 16) as f64 / 16.0;
        (a.cos(), a.sin())
    }).collect();
    let mut out = vec![0f32; 18 * frames];
    for f in 0..frames {
        for k in 0..9 {
            let (mut re, mut im) = (0f64, 0f64);
            for j in 0..16 {
                let v = padded[f * 4 + j] as f64 * win[j];
                re += v * tw[k * 16 + j].0;
                im += v * tw[k * 16 + j].1;
            }
            out[k * frames + f] = re as f32;
            out[(9 + k) * frames + f] = im as f32;
        }
    }
    (out, frames)
}

/// A deterministic uniform [0, 1) from (seed, n, k): the vocoder's noise buffers without storing them
pub fn uniform(seed: u64, n: usize, k: usize) -> f32 {
    let mut z = seed ^ (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (k as u64 + 1).wrapping_mul(0xd1b5_4a32_d192_ed03);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bluestein_matches_a_direct_transform() {
        for n in [400usize, 1920, 16, 7] {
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
    fn mel_filters_are_slaney_normalised() {
        let w = mel_filters(16000.0, 400, 128, 0.0, 8000.0);
        assert_eq!(w.len(), 128 * 201);
        assert!(w.iter().all(|v| *v >= 0.0));
        assert!(w[..201].iter().sum::<f32>() > 0.0);
    }

    #[test]
    fn the_uniform_is_in_range_and_repeatable() {
        let a: Vec<f32> = (0..1000).map(|n| uniform(3, n, 2)).collect();
        assert!(a.iter().all(|v| (0.0..1.0).contains(v)));
        assert_eq!(a[17], uniform(3, 17, 2));
        let mean = a.iter().sum::<f32>() / 1000.0;
        assert!((mean - 0.5).abs() < 0.05);
    }

    #[test]
    fn the_16_point_stft_has_one_frame_per_hop() {
        let (s, f) = stft16(&vec![0.5f32; 480]);
        assert_eq!(f, 121);
        assert_eq!(s.len(), 18 * 121);
    }

    #[test]
    fn a_log_mel_has_a_frame_a_hop() {
        let x: Vec<f32> = (0..16000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let (m, f) = whisper_mel(&x, &mel_filters(16000.0, 400, 128, 0.0, 8000.0));
        assert_eq!(f, 100);
        assert_eq!(m.len(), 128 * 100);
        let (m24, f24) = matcha_mel(&vec![0.1f32; 24000], &mel_filters(24000.0, 1920, 80, 0.0, 12000.0));
        assert_eq!((f24, m24.len()), (50, 50 * 80));
    }
}
