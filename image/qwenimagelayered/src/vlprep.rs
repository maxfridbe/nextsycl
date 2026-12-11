//! The picture as the captioner's vision tower sees it: transformers' Qwen2-VL image processor (the PIL backend; the
//! pipeline hands it the working-size picture) and Qwen2.5-VL's window index - adapted from olmOCR-2's prep.rs
//! (image/olmocr2/src/prep.rs: the same model's processor), copied rather than shared because an engine depends on no
//! other engine (rule 4); olmOCR's own page fitting dropped, the alpha composite added.
//!
//! ```text
//!   RGBA composited over white (transformers' convert_to_rgb: PIL's alpha_composite)
//!   smart_resize: sides rounded to multiples of 28, the area within 3136 .. 12845056 pixels (PIL bicubic)
//!   values: (x / 255 - mean) / std, CLIP's
//!   patches of 14 x 14, a 2 x 2 block of them (a unit: one image token after the merger) together, (c, y, x) each
//!   units in windows of 4 x 4 (112 pixels) - window by window, row by row inside - for the blocks that attend
//!   within their window; the merger's rows go back to row order after the tower
//! ```

use nextsycl_image::Picture;

pub const PATCH: usize = 14;
pub const FACTOR: u32 = 28;
pub const MIN_PIXELS: u32 = 3136;
pub const MAX_PIXELS: u32 = 12845056;
/// a window's side in units (112 pixels / 28)
pub const WINDOW: usize = 4;
/// CLIP's mean and std (the processor's preprocessor_config.json)
pub const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const STD: [f32; 3] = [0.26862954, 0.2613026, 0.2757771];

/// What the tower sees of a picture
pub struct Seen {
    /// patch rows and columns (even)
    pub gh: usize,
    pub gw: usize,
    /// [n][3 * 14 * 14] in window order
    pub patches: Vec<f32>,
    /// each patch's (row, column) in the patch grid, window order
    pub pos: Vec<(u32, u32)>,
    /// each patch's window: the patches [lo, hi)
    pub lo: Vec<i32>,
    pub hi: Vec<i32>,
    /// for each unit in row order, its row in window order
    pub back: Vec<i32>,
}

/// smart_resize: the (height, width) the picture is resized to
pub fn smart_resize(height: u32, width: u32) -> (u32, u32) {
    let f = FACTOR as f64;
    let (h, w) = (height as f64, width as f64);
    let mut hb = ((h / f).round_ties_even() * f).max(f);
    let mut wb = ((w / f).round_ties_even() * f).max(f);
    if hb * wb > MAX_PIXELS as f64 {
        let beta = (h * w / MAX_PIXELS as f64).sqrt();
        hb = ((h / beta / f).floor() * f).max(f);
        wb = ((w / beta / f).floor() * f).max(f);
    } else if hb * wb < MIN_PIXELS as f64 {
        let beta = (MIN_PIXELS as f64 / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    (hb as u32, wb as u32)
}

/// RGB, an alpha composited over white as PIL's Image.alpha_composite does it (its integer arithmetic: 7 fraction bits)
pub fn over_white(p: &Picture) -> Picture {
    if p.channels != 4 && p.channels != 2 {
        return p.rgb();
    }
    let p = p.rgba();
    let mut out = Picture::new(p.width, p.height, 3);
    for (o, s) in out.data.chunks_exact_mut(3).zip(p.data.chunks_exact(4)) {
        let a = s[3] as u32;
        if a == 0 {
            o.copy_from_slice(&[255, 255, 255]);
            continue;
        }
        // dst alpha 255: blend = 255 (255 - a), outa255 = 255 * 255
        let outa255 = a * 255 + 255 * (255 - a);
        let coef1 = a * 255 * 255 * 128 / outa255;
        let coef2 = 255 * 128 - coef1;
        for c in 0..3 {
            let t = s[c] as u32 * coef1 + 255 * coef2 + (0x80 << 7);
            o[c] = ((((t >> 8) + t) >> 8) >> 7) as u8;
        }
    }
    out
}

/// A picture's values as the tower takes them: composited, resized (smart_resize), (x / 255 - mean) / std, planes [3][H][W]
pub fn planes(pic: &Picture) -> (Vec<f32>, usize, usize) {
    let p = over_white(pic);
    let (h, w) = smart_resize(p.height, p.width);
    let r = p.resize_bicubic(w, h);
    let n = (w * h) as usize;
    let mut out = vec![0f32; 3 * n];
    for (i, px) in r.data.chunks_exact(3).enumerate() {
        for c in 0..3 {
            // the processor's rescale (x * (1 / 255) in float32) then normalize
            out[c * n + i] = (px[c] as f32 * (1.0f32 / 255.0) - MEAN[c]) / STD[c];
        }
    }
    (out, h as usize, w as usize)
}

/// A picture's patches, window order
pub fn see(pic: &Picture) -> Seen {
    let (pl, h, w) = planes(pic);
    see_planes(&pl, h, w)
}

/// Planes [3][h][w] (sides multiples of 28) as patches, window order
pub fn see_planes(pl: &[f32], h: usize, w: usize) -> Seen {
    let (gh, gw) = (h / PATCH, w / PATCH);
    let (uh, uw) = (gh / 2, gw / 2);
    // the units, window by window
    let mut order = Vec::with_capacity(uh * uw);
    let mut windows = Vec::new();
    for wy in 0..uh.div_ceil(WINDOW) {
        for wx in 0..uw.div_ceil(WINDOW) {
            let start = order.len();
            for y in wy * WINDOW..((wy + 1) * WINDOW).min(uh) {
                for x in wx * WINDOW..((wx + 1) * WINDOW).min(uw) {
                    order.push((y, x));
                }
            }
            windows.push((start, order.len()));
        }
    }
    let k = 3 * PATCH * PATCH;
    let n = gh * gw;
    let mut patches = vec![0f32; n * k];
    let mut pos = Vec::with_capacity(n);
    let mut lo = vec![0i32; n];
    let mut hi = vec![0i32; n];
    let mut back = vec![0i32; uh * uw];
    for &(a, b) in &windows {
        for (u, &(uy, ux)) in order.iter().enumerate().take(b).skip(a) {
            back[uy * uw + ux] = u as i32;
            for s in 0..4 {
                let (py, px) = (2 * uy + s / 2, 2 * ux + s % 2);
                let i = u * 4 + s;
                pos.push((py as u32, px as u32));
                lo[i] = (a * 4) as i32;
                hi[i] = (b * 4) as i32;
                let o = &mut patches[i * k..(i + 1) * k];
                for y in 0..PATCH {
                    for x in 0..PATCH {
                        let at = (py * PATCH + y) * w + px * PATCH + x;
                        for c in 0..3 {
                            o[(c * PATCH + y) * PATCH + x] = pl[c * h * w + at];
                        }
                    }
                }
            }
        }
    }
    Seen { gh, gw, patches, pos, lo, hi, back }
}

/// The processor's pixel_values [units * 4][3 * 2 * 14 * 14] (row order of units, the two frames the same picture) as this
/// module's patches [n][3 * 14 * 14] in row order: frame 0 of each (to check the processing against the reference's dump)
pub fn processor_rows(seen: &Seen) -> Vec<f32> {
    let k = 3 * PATCH * PATCH;
    let uw = seen.gw / 2;
    let mut out = vec![0f32; seen.patches.len() * 2];
    for (unit_row, &w) in seen.back.iter().enumerate() {
        let (uy, ux) = (unit_row / uw, unit_row % uw);
        for s in 0..4 {
            let src = &seen.patches[(w as usize * 4 + s) * k..(w as usize * 4 + s + 1) * k];
            let dst = &mut out[((uy * uw + ux) * 4 + s) * 2 * k..((uy * uw + ux) * 4 + s + 1) * 2 * k];
            // (c, t, y, x): t = 0 and 1 the same
            for c in 0..3 {
                for t in 0..2 {
                    dst[(c * 2 + t) * PATCH * PATCH..(c * 2 + t + 1) * PATCH * PATCH].copy_from_slice(&src[c * PATCH * PATCH..(c + 1) * PATCH * PATCH]);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resized_as_the_processor_does() {
        // the working sizes of a square and a 4:3 picture at the 640 bucket
        assert_eq!(smart_resize(640, 640), (644, 644));
        assert_eq!(smart_resize(544, 736), (532, 728));
    }

    #[test]
    fn windows_of_four_units() {
        // 10 x 12 patches: 5 x 6 units, windows 4 x 4 / 4 x 2 / 1 x 4 / 1 x 2
        let p = vec![0f32; 3 * 140 * 168];
        let s = see_planes(&p, 140, 168);
        assert_eq!(s.pos.len(), 120);
        assert_eq!((s.lo[0], s.hi[0]), (0, 64));
        assert_eq!((s.lo[64], s.hi[64]), (64, 96));
        assert_eq!(s.back[4], 16);
        assert_eq!(s.pos[64], (0, 8));
    }

    #[test]
    fn alpha_over_white_as_pil() {
        // PIL: Image.alpha_composite(white, (200, 100, 0, a)) for a = 0, 128, 255
        let p = Picture { width: 3, height: 1, channels: 4, data: vec![200, 100, 0, 0, 200, 100, 0, 128, 200, 100, 0, 255] };
        let o = over_white(&p);
        assert_eq!(&o.data[0..3], &[255, 255, 255]);
        assert_eq!(&o.data[6..9], &[200, 100, 0]);
        // 200 * 128/255 + 255 * 127/255 = 227.4; 100 -> 177.2; 0 -> 127
        assert_eq!(&o.data[3..6], &[227, 177, 127]);
    }
}
