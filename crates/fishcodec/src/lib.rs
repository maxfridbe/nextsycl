//! Fish Audio RVQ/DAC and GGUF operations shared by S2 Pro and Drama 3.
//! Extracted from audio/s2pro at d11c67da. The kernel ABI stays in kernels/audio/s2pro.
pub mod codec;
mod ffi;
pub mod ops;
pub mod weights;

/// the GGUF's general.architecture (s2.cpp's converter)
pub const ARCH_GGUF: &str = "fish-speech";

/// Mono samples at `rate` to `to` (a windowed-sinc resampler: Hann, 32 zero crossings, cut at the lower Nyquist)
pub fn resample(x: &[f32], rate: u32, to: u32) -> Vec<f32> {
    if rate == to || x.is_empty() || rate == 0 {
        return x.to_vec();
    }
    let ratio = to as f64 / rate as f64;
    let cut = ratio.min(1.0);
    let zc = 32.0;
    let half = (zc / cut).ceil() as isize;
    let n = (x.len() as f64 * ratio).round() as usize;
    (0..n).map(|i| {
        let center = i as f64 / ratio;
        let c0 = center.floor() as isize;
        let mut s = 0.0;
        for j in c0 - half..=c0 + half {
            if j < 0 || j as usize >= x.len() {
                continue;
            }
            let d = (j as f64 - center) * cut;
            if d.abs() >= zc {
                continue;
            }
            let sinc = if d == 0.0 { 1.0 } else { (std::f64::consts::PI * d).sin() / (std::f64::consts::PI * d) };
            let win = 0.5 + 0.5 * (std::f64::consts::PI * d / zc).cos();
            s += x[j as usize] as f64 * sinc * win * cut;
        }
        s as f32
    }).collect()
}

/// Floats as their bytes
pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}
