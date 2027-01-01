//! direct3d/utils/image.py and direct3d/models/image_encoder.py at 9e5dbb76.
//! Geometry and albedo intentionally use different framing and channel order.
use nextsycl_core::{Error, Result};
use nextsycl_diffusion::Picture;

fn bounds(p: &Picture, threshold: u8) -> Option<(usize, usize, usize, usize, usize)> {
    let w = p.width as usize;
    let (mut l, mut t, mut r, mut b, mut count) = (w, p.height as usize, 0, 0, 0);
    for (i, x) in p.data.as_chunks::<4>().0.iter().enumerate() {
        if x[3] >= threshold {
            count += 1;
            l = l.min(i % w);
            r = r.max(i % w + 1);
            t = t.min(i / w);
            b = b.max(i / w + 1);
        }
    }
    (count > 0).then(|| (l, t, r - l, b - t, count))
}
fn planes(p: &Picture) -> Vec<f32> {
    let area = p.width as usize * p.height as usize;
    let mut out = vec![0.; 3 * area];
    for (i, pixel) in p.data.as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            out[c * area + i] = pixel[c] as f32 / 255.;
        }
    }
    out
}

// Antialiased bicubic (a=-0.5) with half-pixel centers and clipped edges.
// Retain float precision after the publisher's first, 8-bit bilinear resize.
fn downsample(x: Vec<f32>, n: usize, m: usize) -> Vec<f32> {
    if n == m {
        return x;
    }
    let scale = n as f64 / m as f64;
    let mut weights = Vec::new();
    for i in 0..m {
        let center = (i as f64 + 0.5) * scale;
        let mut row = Vec::new();
        let mut sum = 0.;
        for k in ((center - 2. * scale) as usize)..n.min((center + 2. * scale).ceil() as usize) {
            let t = ((k as f64 + 0.5 - center) / scale).abs();
            let a = if t < 1. {
                1. + t * t * (1.5 * t - 2.5)
            } else if t < 2. {
                -0.5 * (t - 1.) * (t - 2.).powi(2)
            } else {
                0.
            };
            row.push((k, a as f32));
            sum += a;
        }
        for (_, v) in &mut row {
            *v /= sum as f32
        }
        weights.push(row);
    }
    let mut out = vec![0.; 3 * m * m];
    let mut tmp = vec![0.; n * m];
    for (src, dst) in x.chunks_exact(n * n).zip(out.chunks_exact_mut(m * m)) {
        for (a, b) in src.chunks_exact(n).zip(tmp.chunks_exact_mut(m)) {
            for (v, row) in b.iter_mut().zip(&weights) {
                *v = row.iter().map(|&(k, w)| a[k] * w).sum();
            }
        }
        for (a, row) in dst.chunks_exact_mut(m).zip(&weights) {
            for &(k, w) in row {
                for (v, &s) in a.iter_mut().zip(&tmp[k * m..][..m]) {
                    *v += w * s;
                }
            }
        }
    }
    out
}
pub fn prepare(p: &Picture, res: usize, texture: bool) -> Result<Vec<f32>> {
    if p.channels != 4
        || p.width == 0
        || p.height == 0
        || p.width.max(p.height) > 16384
        || p.data.len() != p.width as usize * p.height as usize * 4
    {
        return Err("Direct3D expects a non-empty RGBA cutout".into());
    }
    let w = p.width as usize;
    let h = p.height as usize;
    let (mut l, mut t, mut bw, mut bh, n) =
        bounds(p, 1).ok_or_else(|| Error("Fully transparent reference".into()))?;
    let opaque = p.data.as_chunks::<4>().0.iter().all(|v| v[3] == p.data[3]);
    if texture && !opaque {
        if let Some((a, b, c, d, _)) = bounds(p, 128) {
            (l, t, bw, bh) = (a, b, c, d);
        }
    } else if n * 1000 < w * h {
        (l, t, bw, bh) = (0, 0, w, h);
    }
    let side = bw.max(bh);
    if side > 8192 {
        return Err("Direct3D foreground exceeds 8192 pixels".into());
    }
    if texture {
        let scale = res as f64 / ((if opaque { 1.0 } else { 1.06 }) * side as f64);
        let rw = (bw as f64 * scale).round_ties_even().max(1.) as usize;
        let rh = (bh as f64 * scale).round_ties_even().max(1.) as usize;
        let mut rgb = Picture::new(bw as u32, bh as u32, 3);
        for (i, dst) in rgb.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let src = &p.data[4 * ((i / bw + t) * w + i % bw + l)..];
            for c in 0..3 {
                dst[c] = ((src[c] as u32 * src[3] as u32 + 127) / 255) as u8;
            }
        }
        let rgb = rgb.resize_bicubic(rw as u32, rh as u32);
        let mut canvas = Picture::new(res as u32, res as u32, 3);
        for (i, row) in rgb.data.chunks_exact(rw * 3).enumerate() {
            let at = ((i + (res - rh) / 2) * res + (res - rw) / 2) * 3;
            canvas.data[at..at + row.len()].copy_from_slice(row);
        }
        return Ok(planes(&canvas));
    }
    let mut sq = Picture::new(side as u32, side as u32, 3);
    sq.data.fill(255);
    for y in 0..bh {
        for x in 0..bw {
            let src = &p.data[4 * ((y + t) * w + x + l)..];
            let a = src[3] as u32;
            let off = 3 * ((y + (side - bh) / 2) * side + x + (side - bw) / 2);
            for c in 0..3 {
                sq.data[off + c] = ((127 * (255 - a) + src[2 - c] as u32 * a) / 255) as u8;
            }
        }
    }
    Ok(downsample(
        planes(&sq.resize_bilinear(1536, 1536)),
        1536,
        res,
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transparent_image_has_no_bounds() {
        let p = Picture::new(3, 4, 4);
        assert!(bounds(&p, 1).is_none());
        assert!(prepare(&p, 512, false).is_err());
        assert!(prepare(&p, 1024, true).is_err());
    }
    #[test]
    fn channels() {
        let p = Picture {
            width: 1,
            height: 1,
            channels: 4,
            data: vec![255, 0, 0, 255],
        };
        let t = prepare(&p, 512, true).unwrap();
        assert_eq!(t[0], 1.);
        let g = prepare(&p, 512, false).unwrap();
        assert_eq!(g[0], 0.);
        assert!((g[2 * 512 * 512] - 1.).abs() < 1e-5);
    }
}
