//! The host's signal work, as the reference's PyTorch does it: the bands of the spectrum, the STFT and its inverse
//! (torch.stft / torch.istft, centred, a periodic Hann window), the decoder's bounded correction of each bin, the
//! offline render's overlapping chunks and their crossfade, and torchaudio's kaiser_best resampling.
//!
//! The transforms run in float64 (a radix-2 FFT) and round to float32 at the end: within float32 rounding of
//! PyTorch's, which is what the model was checked against.

use std::f64::consts::PI;

/// Bin ranges [start, end) of the bands, covering every bin once (model.py's band_edges)
pub fn band_edges(n_fft: usize, rate: u32, plan: &[(f64, f64)]) -> Vec<(usize, usize)> {
    let bins = n_fft / 2 + 1;
    let hz = rate as f64 / n_fft as f64;
    let mut out = Vec::new();
    let mut start = 0usize;
    for &(width_hz, upto_hz) in plan {
        // Python's round: halves to even
        let width = (round_even(width_hz / hz) as usize).max(1);
        let upto = bins.min(round_even(upto_hz / hz) as usize);
        while start < upto {
            let end = (start + width).min(upto);
            out.push((start, end));
            start = end;
        }
    }
    if start < bins {
        out.push((start, bins));
    }
    out
}

fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// torch.hann_window(n) (periodic), float32
pub fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()) as f32).collect()
}

/// A radix-2 complex FFT of one size, its twiddles made once
pub struct Fft {
    n: usize,
    cos: Vec<f64>,
    sin: Vec<f64>,
    rev: Vec<usize>,
}

impl Fft {
    pub fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two() && n >= 2, "an FFT of a power of two");
        let bits = n.trailing_zeros();
        let rev = (0..n).map(|i| i.reverse_bits() >> (usize::BITS - bits)).collect();
        let cos = (0..n / 2).map(|k| (2.0 * PI * k as f64 / n as f64).cos()).collect();
        let sin = (0..n / 2).map(|k| (2.0 * PI * k as f64 / n as f64).sin()).collect();
        Fft { n, cos, sin, rev }
    }

    /// In place: X[k] = sum x[j] e^{-2 pi i jk / n} (inverse: e^{+...}, not scaled)
    pub fn run(&self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let n = self.n;
        for i in 0..n {
            let j = self.rev[i];
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut len = 2;
        while len <= n {
            let step = n / len;
            for s in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (c, si) = (self.cos[k * step], sign * self.sin[k * step]);
                    let (a, b) = (s + k, s + k + len / 2);
                    let (tr, ti) = (re[b] * c - im[b] * si, re[b] * si + im[b] * c);
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    }
}

/// How a centred STFT pads the signal's ends
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pad {
    /// torch.stft's reflect (a clip longer than half a window)
    Reflect,
    /// zeros (a shorter clip, and the stream's analysis)
    Zero,
}

/// The STFT's frames of `x`: `frames` frames from `first`, frame f's window at samples [f hop - n / 2, + n), padded as
/// `pad` says outside [0, len); out [frames, n / 2 + 1, 2] (each bin's real and imaginary part)
#[allow(clippy::too_many_arguments)]
pub fn stft(x: &[f32], first: usize, frames: usize, n: usize, hop: usize, window: &[f32], pad: Pad, threads: usize) -> Vec<f32> {
    let bins = n / 2 + 1;
    let mut out = vec![0f32; frames * bins * 2];
    let len = x.len() as isize;
    let at = |i: isize| -> f32 {
        if (0..len).contains(&i) {
            x[i as usize]
        } else if pad == Pad::Reflect {
            // reflect without repeating the edge: x[-j] = x[j], x[len - 1 + j] = x[len - 1 - j]
            let r = if i < 0 { -i } else { 2 * (len - 1) - i };
            if (0..len).contains(&r) { x[r as usize] } else { 0.0 }
        } else {
            0.0
        }
    };
    let fft = Fft::new(n);
    let per = frames.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * bins * 2).enumerate() {
            let (fft, at) = (&fft, &at);
            s.spawn(move || {
                let (mut re, mut im) = (vec![0f64; n], vec![0f64; n]);
                for (k, o) in chunk.chunks_mut(bins * 2).enumerate() {
                    let f = first + ci * per + k;
                    let start = (f * hop) as isize - (n / 2) as isize;
                    for j in 0..n {
                        // the windowed sample in float32, as torch multiplies it
                        re[j] = (at(start + j as isize) * window[j]) as f64;
                        im[j] = 0.0;
                    }
                    fft.run(&mut re, &mut im, false);
                    for b in 0..bins {
                        o[2 * b] = re[b] as f32;
                        o[2 * b + 1] = im[b] as f32;
                    }
                }
            });
        }
    });
    out
}

/// The inverse of each frame (irfft: the imaginary parts of the first and last bins ignored), times the window:
/// frames [frames, n] in float32
pub fn inverse_frames(spec: &[f32], frames: usize, n: usize, window: &[f32], threads: usize) -> Vec<f32> {
    let bins = n / 2 + 1;
    let mut out = vec![0f32; frames * n];
    let fft = Fft::new(n);
    let per = frames.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per * n).enumerate() {
            let fft = &fft;
            s.spawn(move || {
                let (mut re, mut im) = (vec![0f64; n], vec![0f64; n]);
                for (k, o) in chunk.chunks_mut(n).enumerate() {
                    let sp = &spec[(ci * per + k) * bins * 2..][..bins * 2];
                    for b in 0..bins {
                        re[b] = sp[2 * b] as f64;
                        im[b] = if b == 0 || b == bins - 1 { 0.0 } else { sp[2 * b + 1] as f64 };
                    }
                    for b in bins..n {
                        re[b] = re[n - b];
                        im[b] = -im[n - b];
                    }
                    fft.run(&mut re, &mut im, true);
                    for j in 0..n {
                        o[j] = (re[j] / n as f64) as f32 * window[j];
                    }
                }
            });
        }
    });
    out
}

/// torch.istft (centred, `length` samples): the frames overlap-added `hop` apart, divided by the window's squared
/// envelope, the first n / 2 samples dropped
pub fn istft(spec: &[f32], frames: usize, n: usize, hop: usize, window: &[f32], length: usize, threads: usize) -> Vec<f32> {
    let fr = inverse_frames(spec, frames, n, window, threads);
    let total = n + hop * frames.saturating_sub(1);
    let (mut y, mut env) = (vec![0f32; total], vec![0f32; total]);
    for f in 0..frames {
        for j in 0..n {
            y[f * hop + j] += fr[f * n + j];
            env[f * hop + j] += window[j] * window[j];
        }
    }
    (0..length).map(|i| {
        let k = i + n / 2;
        if k < total && env[k] > 1e-11 { y[k] / env[k] } else { 0.0 }
    }).collect()
}

/// The decoder's change of each bin (model.py's correction): raw [frames, bins, 4], spec [frames, bins, 2] ->
/// spec * 2 tanh(raw[0] + i raw[1]) + the bounded residual tanh(raw[2..4]) / max(|.|, 1) * bound |spec|
pub fn correction(raw: &[f32], spec: &[f32], bound: f32) -> Vec<f32> {
    let cells = spec.len() / 2;
    let mut out = vec![0f32; cells * 2];
    for i in 0..cells {
        let r = &raw[i * 4..i * 4 + 4];
        let (a, b) = (spec[2 * i], spec[2 * i + 1]);
        let (mr, mi) = (2.0 * r[0].tanh(), 2.0 * r[1].tanh());
        let (c0, c1) = (r[2].tanh(), r[3].tanh());
        let norm = (c0 * c0 + c1 * c1).sqrt().max(1.0);
        let mag = bound * a.hypot(b);
        out[2 * i] = (a * mr - b * mi) + c0 / norm * mag;
        out[2 * i + 1] = (a * mi + b * mr) + c1 / norm * mag;
    }
    out
}

/// torch.linspace(start, end, steps) in float32 (its two halves, from each end)
pub fn linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    let half = steps / 2;
    (0..steps).map(|i| if i < half { start + step * i as f32 } else { end - step * (steps - i - 1) as f32 }).collect()
}

/// The offline render's windows (model.py's enhance): each chunk's start and its weights, `chunk` samples a window
/// overlapping by `overlap`, the last ending at the clip's end; one window when the clip fits in one
pub fn windows(n: usize, chunk: usize, overlap: usize) -> Vec<(usize, Vec<f32>)> {
    if n <= chunk {
        return vec![(0, vec![1.0; n])];
    }
    let stride = chunk - overlap;
    let mut starts: Vec<usize> = (0..n - chunk).step_by(stride.max(1)).collect();
    starts.push(n - chunk);
    let mut out = Vec::with_capacity(starts.len());
    for (i, &start) in starts.iter().enumerate() {
        let mut w = vec![1f32; chunk];
        if i > 0 {
            let fade_in = starts[i - 1] + chunk - overlap - start;
            w[..fade_in].fill(0.0);
            if overlap > 0 {
                w[fade_in..fade_in + overlap].copy_from_slice(&linspace(0.0, 1.0, overlap));
            }
        }
        if overlap > 0 && start + chunk < n {
            let l = linspace(1.0, 0.0, overlap);
            w[chunk - overlap..].copy_from_slice(&l);
        }
        out.push((start, w));
    }
    out
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// The modified Bessel function of the first kind, order 0 (its series)
fn i0(x: f64) -> f64 {
    let (mut sum, mut term, mut k) = (1.0f64, 1.0f64, 1.0f64);
    let q = x * x / 4.0;
    while term > sum * 1e-17 {
        term *= q / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// torchaudio.functional.resample with the package's kaiser_best settings (sinc_interp_kaiser, lowpass filter width
/// 64, rolloff 0.9475937167399596, beta 14.769656459379492): `x` at `from` Hz to `to` Hz, ceil(len * to / from)
/// samples. The filter is torchaudio's (its float32 arithmetic); the sums in float64
pub fn resample(x: &[f32], from: u32, to: u32, threads: usize) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    const WIDTH: f64 = 64.0;
    const ROLLOFF: f64 = 0.947_593_716_739_959_6;
    const BETA: f64 = 14.769_656_459_379_492;
    let g = gcd(from as u64, to as u64);
    let (orig, new) = ((from as u64 / g) as usize, (to as u64 / g) as usize);
    let base = orig.min(new) as f32 * ROLLOFF as f32;
    let width = (WIDTH as f32 * orig as f32 / base).ceil() as usize;
    let taps = 2 * width + orig;
    // kernels [new, taps], as torchaudio builds them (in the waveform's float32)
    let i0b = i0(BETA) as f32;
    let mut kern = vec![0f32; new * taps];
    for j in 0..new {
        for k in 0..taps {
            let idx = (k as f32 - width as f32) / orig as f32;
            let mut t = (-(j as f32)) / new as f32 + idx;
            t *= base;
            t = t.clamp(-WIDTH as f32, WIDTH as f32);
            let r = t / WIDTH as f32;
            let window = (i0((BETA as f32 * (1.0 - r * r).sqrt()) as f64) as f32) / i0b;
            let tp = t * std::f32::consts::PI;
            let sinc = if tp == 0.0 { 1.0 } else { tp.sin() / tp };
            kern[j * taps + k] = sinc * (window * (base / orig as f32));
        }
    }
    let len = x.len();
    let target = (new as u128 * len as u128).div_ceil(orig as u128) as usize;
    let mut out = vec![0f32; target];
    // padded[i] = x[i - width], zeros outside; output (frame i, phase j) = sum_k kern[j][k] padded[i orig + k]
    let per = target.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(per).enumerate() {
            let kern = &kern;
            s.spawn(move || {
                for (k0, o) in chunk.iter_mut().enumerate() {
                    let m = ci * per + k0;
                    let (i, j) = (m / new, m % new);
                    let mut acc = 0f64;
                    for (k, w) in kern[j * taps..(j + 1) * taps].iter().enumerate() {
                        let p = (i * orig + k) as isize - width as isize;
                        if p >= 0 && (p as usize) < len {
                            acc += *w as f64 * x[p as usize] as f64;
                        }
                    }
                    *o = acc as f32;
                }
            });
        }
    });
    out
}

/// Trims to `n` samples or pads with zeros
pub fn fit(mut x: Vec<f32>, n: usize) -> Vec<f32> {
    x.resize(n, 0.0);
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAN: &[(f64, f64)] = &[(100.0, 1000.0), (250.0, 4000.0), (500.0, 8000.0), (1000.0, 16000.0), (2000.0, 24000.0)];

    #[test]
    fn the_bands_are_the_cards() {
        let e = band_edges(2048, 48000, PLAN);
        assert_eq!(e.len(), 46);
        assert_eq!((e[0], e[10], e[11]), ((0, 4), (40, 43), (43, 54)));
        assert_eq!(*e.last().unwrap(), (1024, 1025));
        assert!(e.windows(2).all(|w| w[0].1 == w[1].0));
        assert_eq!(e.iter().map(|b| b.1 - b.0).max(), Some(85));
    }

    #[test]
    fn the_fft_matches_a_dft() {
        let n = 16;
        let x: Vec<f64> = (0..n).map(|i| ((i * 7 % 5) as f64 - 2.0) * 0.3 + (i as f64).sin()).collect();
        let (mut re, mut im) = (x.clone(), vec![0.0; n]);
        Fft::new(n).run(&mut re, &mut im, false);
        for k in 0..n {
            let (mut r, mut m) = (0.0, 0.0);
            for (j, v) in x.iter().enumerate() {
                let a = -2.0 * PI * (j * k) as f64 / n as f64;
                r += v * a.cos();
                m += v * a.sin();
            }
            assert!((r - re[k]).abs() < 1e-9 && (m - im[k]).abs() < 1e-9, "bin {k}");
        }
    }

    #[test]
    fn stft_then_istft_gives_the_signal_back() {
        let (n, hop) = (256, 60);
        let w = hann(n);
        let x: Vec<f32> = (0..2000).map(|i| ((i as f32) * 0.05).sin() * 0.5 + ((i * 13 % 7) as f32 - 3.0) * 0.01).collect();
        let frames = x.len() / hop + 1;
        let s = stft(&x, 0, frames, n, hop, &w, Pad::Reflect, 3);
        let y = istft(&s, frames, n, hop, &w, x.len(), 2);
        let worst = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-5, "{worst}");
    }

    #[test]
    fn the_crossfade_weights_add_to_one() {
        let (n, chunk, overlap) = (2500, 800, 200);
        let mut sum = vec![0f32; n];
        for (s, w) in windows(n, chunk, overlap) {
            for (i, v) in w.iter().enumerate() {
                sum[s + i] += v;
            }
        }
        assert!(sum.iter().all(|v| (v - 1.0).abs() < 1e-6));
        assert_eq!(windows(500, 800, 200).len(), 1);
        assert_eq!(linspace(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn a_tone_resampled_keeps_its_pitch_and_length() {
        let x: Vec<f32> = (0..44100).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 44100.0).sin()).collect();
        let y = resample(&x, 44100, 48000, 4);
        assert_eq!(y.len(), 48000);
        let worst = (2000..46000).map(|i| (y[i] - (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 48000.0).sin()).abs()).fold(0f32, f32::max);
        assert!(worst < 1e-3, "{worst}");
        assert_eq!(resample(&y, 48000, 44100, 3).len(), 44100);
    }

    #[test]
    fn the_correction_is_bounded() {
        let raw = [10.0f32, -10.0, 10.0, 10.0];
        let spec = [3.0f32, 4.0];
        let c = correction(&raw, &spec, 0.5);
        // the mask 2 (1 - i), the residual half of |5| along (1, 1) / sqrt 2
        let r = 2.5 / 2f32.sqrt();
        assert!((c[0] - (3.0 * 2.0 + 4.0 * 2.0 + r)).abs() < 1e-4 && (c[1] - (-3.0 * 2.0 + 4.0 * 2.0 + r)).abs() < 1e-4, "{c:?}");
    }
}
