//! CorridorKey 2.0 video keying. See reference/corridorkey for the model license,
//! pinned reference, offline shape specialization and parity procedure.
mod ffi;
mod graph;
mod job;
pub use graph::selftest;
use graph::{Model, Prediction};
use image::RgbImage;
pub use job::kind;
use nextsycl_core::{Error, Result};
use std::sync::atomic::AtomicBool;

fn err(e: impl std::fmt::Display) -> Error {
    Error(e.to_string())
}

fn encode(v: f32) -> f32 {
    let linear = if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    };
    (linear / 0.008).asinh() / 2000_f32.asinh()
}
fn decode(v: f32) -> f32 {
    let x = ((v * 2000_f32.asinh()).sinh() * 0.008).clamp(0., 1.);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    }
}
fn reflect(i: isize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let j = i.rem_euclid(period as isize) as usize;
    j.min(period - j)
}

// Adaptive area pooling for MoGe and C-RADIO. RVM uses the four central samples
// of each 4x4 cell (bilinear with align_corners=false).
fn pool(x: &[f32], w: usize, h: usize, ow: usize, oh: usize, bilinear: bool) -> Vec<f32> {
    let edge = usize::from(bilinear);
    let mut out = Vec::with_capacity(ow * oh);
    for y in 0..oh {
        let top = y * h / oh + edge;
        let bottom = ((y + 1) * h).div_ceil(oh) - edge;
        for u in 0..ow {
            let left = u * w / ow + edge;
            let right = ((u + 1) * w).div_ceil(ow) - edge;
            let mut sum = 0.;
            for row in top..bottom {
                for v in &x[row * w + left..row * w + right] {
                    sum += v;
                }
            }
            out.push(sum / ((bottom - top) * (right - left)) as f32);
        }
    }
    out
}

impl Model {
    fn window(
        &self,
        frames: &[RgbImage],
        state: &[f32],
        cancel: &AtomicBool,
    ) -> Result<Prediction> {
        let g = &self.graph;
        let (w, h) = (g.width, g.height);
        let mut rgb = Vec::new();
        let mut radio = Vec::new();
        let mut moge = Vec::new();
        let mut rvm = Vec::new();
        for i in 0..g.frames {
            let im = &frames[i.min(frames.len() - 1)];
            let (iw, ih) = (im.width() as usize, im.height() as usize);
            if iw == 0
                || ih == 0
                || iw > w
                || ih > h
                || iw.div_ceil(128) * 128 != w
                || ih.div_ceil(128) * 128 != h
            {
                return Err(Error(format!(
                    "Expected input padding to {w}x{h}, got {iw}x{ih}"
                )));
            }
            for c in 0..3 {
                let mut plane = Vec::with_capacity(w * h);
                for y in 0..h {
                    let row = reflect(y as isize - ((h - ih) / 2) as isize, ih);
                    for x in 0..w {
                        let col = reflect(x as isize - ((w - iw) / 2) as isize, iw);
                        plane.push(im[(col as u32, row as u32)][c] as f32 / 255.);
                    }
                }
                rgb.extend(plane.iter().copied().map(encode));
                radio.extend(pool(&plane, w, h, w / 4, h / 4, false));
                moge.extend(pool(&plane, w, h, w * 7 / 32, h * 7 / 32, false));
                rvm.extend(pool(&plane, w, h, w / 4, h / 4, true));
            }
        }
        self.eval([&rgb, &radio, &moge, &rvm, state], cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn srgb_roundtrip() {
        for i in 0..=255 {
            let v = i as f32 / 255.;
            assert!((v - decode(encode(v))).abs() < 1e-6);
        }
    }
    #[test]
    fn borders_and_sampling() {
        assert_eq!(
            (-2..6).map(|i| reflect(i, 3)).collect::<Vec<_>>(),
            [2, 1, 0, 1, 2, 1, 0, 1]
        );
        assert_eq!(reflect(-34, 1), 0);
        let mut x = [0.; 16];
        x[5] = 1.;
        assert_eq!(pool(&x, 4, 4, 1, 1, true), [0.25]);
        assert_eq!(pool(&x, 4, 4, 1, 1, false), [0.0625]);
    }
    #[test]
    #[ignore = "requires the private converted checkpoint and an exclusive device"]
    fn parity() {
        compare("green", &["green", "blue"]);
    }

    #[test]
    #[ignore = "requires the wider graph and an exclusive device"]
    fn wide_window() {
        compare("wide", &["wide"]);
    }

    fn compare(bundle: &str, fixtures: &[&str]) {
        use std::{fs, path::Path};
        nextsycl_core::use_kind("video");
        let gpu = nextsycl_core::Gpu::open(0).unwrap();
        eprintln!("Device {}", gpu.name);
        selftest(&gpu).unwrap();
        let root = Path::new("../../.local/ck2");
        let model = Model::open(
            &gpu,
            &root.join(bundle).join("graph.json"),
            &root.join(bundle).join("weights.bin"),
        )
        .unwrap();
        for fixture in fixtures {
            let dir = root.join(fixture);
            let frames: Vec<_> = (0..model.graph.frames)
                .map(|i| {
                    image::open(dir.join(format!("{i:04}.png")))
                        .unwrap()
                        .to_rgb8()
                })
                .collect();
            let state = vec![0.; (model.graph.width * model.graph.height / 4096 + 1) * 384];
            let y = model
                .window(&frames, &state, &AtomicBool::new(false))
                .unwrap();
            let mut pass = true;
            for (key, actual) in [
                ("rvm_state", y.state),
                ("baton", y.baton),
                ("alpha", y.alpha),
                ("fg", y.fg),
            ] {
                let data = fs::read(dir.join(format!("{key}.f32"))).unwrap();
                assert_eq!(actual.len() * 4, data.len());
                let (mut max, mut diff, mut base) = (0f32, 0f64, 0f64);
                for (&v, b) in actual.iter().zip(data.as_chunks::<4>().0) {
                    let r = f32::from_le_bytes(*b);
                    max = max.max((v - r).abs());
                    diff += ((v - r) as f64).powi(2);
                    base += (r as f64).powi(2);
                }
                let rel = (diff / base.max(1e-12)).sqrt();
                eprintln!("{fixture} {key} max_abs={max} relative_l2={rel}");
                pass &= rel < 0.0001 && max < 0.001;
            }
            assert!(pass);
        }
    }
}
