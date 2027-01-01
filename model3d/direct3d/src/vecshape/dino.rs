//! RGB preparation and DINOv2-Large. VecShape d92b1cb5 utils/image.py and models/image_encoder.py.
//! Uses the same SYCL path as NextSYCL 2b55de1a model3d/hunyuan3d/src/dino.rs, specialized
//! to the stored 37 × 37 position lattice and the public Dinov2Model checkpoint.
use super::ops::{Context, Mlp};
use nextsycl_core::{DevBuf, Error, Result};
use nextsycl_diffusion::{
    kernels::{none, Dt},
    Picture,
};

pub(super) const WIDTH: usize = 1024;
pub(super) const TOKENS: usize = 1370;

fn canvas(im: &Picture, segmented: bool) -> Result<Picture> {
    let (w, h) = (im.width as usize, im.height as usize);
    if im.channels != 4 || w == 0 || h == 0 || w.checked_mul(h).and_then(|n| n.checked_mul(4)) != Some(im.data.len()) {
        return Err(Error("VecShape requires nonempty RGBA pixels".into()));
    }
    let (mut x0, mut y0, mut x1, mut y1, mut count) = (w, h, 0, 0, 0);
    for (i, p) in im.data.as_chunks::<4>().0.iter().enumerate() {
        if p[3] > 0 {
            x0 = x0.min(i % w);
            y0 = y0.min(i / w);
            x1 = x1.max(i % w + 1);
            y1 = y1.max(i / w + 1);
            count += 1;
        }
    }
    if count < (w * h).div_ceil(1000) {
        (x0, y0, x1, y1) = (0, 0, w, h);
    }
    let side = (x1 - x0).max(y1 - y0);
    let (dx, dy) = ((side - (x1 - x0)) / 2, (side - (y1 - y0)) / 2);
    // Avoid an unbounded square allocation for extremely thin inputs.
    if side > 16384 {
        return Err(Error("VecShape foreground exceeds 16384 pixels on one side".into()));
    }
    let mut out = Picture::new(side as u32, side as u32, 3);
    out.data.fill(255);
    for y in y0..y1 {
        for x in x0..x1 {
            let i = (y * w + x) * 4;
            let a = im.data[i + 3] as f64 / 255.;
            let j = ((y - y0 + dy) * side + x - x0 + dx) * 3;
            for c in 0..3 {
                let color = im.data[i + if segmented { 2 - c } else { c }];
                out.data[j + c] = (255. * (1. - a) + a * color as f64) as u8;
            }
        }
    }
    Ok(out)
}

// torchvision's antialiased bilinear tensor resize, normalized directly into the
// patch projection's channels-first, 14-square rows. The first PIL resize is 8-bit.
fn patches(im: &Picture) -> Vec<f32> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let ratio = 1024. / 518.;
    let coefficients: Vec<Vec<_>> = (0..518)
        .map(|x| {
            let center = (x as f32 + 0.5) * ratio - 0.5;
            let mut coeffs: Vec<_> = ((center as usize).saturating_sub(2)..(center as usize + 3).min(1024))
                .map(|i| (i, (1.0 - (i as f32 - center).abs() / ratio).max(0.)))
                .collect();
            let norm = coeffs.iter().map(|x| x.1).sum::<f32>();
            for x in &mut coeffs {
                x.1 /= norm;
            }
            coeffs
        })
        .collect();
    let mut result = vec![0.; 518 * 518 * 3];
    for (y, ys) in coefficients.iter().enumerate() {
        for (x, xs) in coefficients.iter().enumerate() {
            let mut pixel = [0.; 3];
            for &(iy, wy) in ys {
                for &(ix, wx) in xs {
                    for (c, v) in pixel.iter_mut().enumerate() {
                        *v += im.data[(iy * 1024 + ix) * 3 + c] as f32 * wx * wy;
                    }
                }
            }
            let offset = ((y / 14) * 37 + x / 14) * 588 + (y % 14) * 14 + x % 14;
            for c in 0..3 {
                result[offset + c * 196] = (pixel[c] / 255. - MEAN[c]) / STD[c];
            }
        }
    }
    result
}

pub(super) fn encode(cx: &Context, path: &str, rgba: &Picture, segmented: bool) -> Result<DevBuf> {
    let pixels = canvas(rgba, segmented)?.resize_bilinear(1024, 1024);
    let f = cx.load(path)?;
    let (n, c, s) = (cx.nsd, WIDTH, TOKENS);
    let mut pos = f.values("embeddings.position_embeddings", &[1, s, c])?;
    for (v, b) in pos.iter_mut().zip(f.values("embeddings.cls_token", &[1, 1, c])?) {
        *v += b;
    }
    let x = DevBuf::from_f32(cx.gpu, &pos)?;
    let h = cx.half(s * c)?;
    let q = cx.half(s * c)?;
    let k = cx.half(s * c)?;
    let v = cx.half(s * c)?;
    let mid = cx.half(s * c * 4)?;
    let input = cx.upload(&patches(&pixels))?;
    let patch = f.projection("embeddings.patch_embeddings.projection", &[3, 14, 14], c, true)?;
    patch.run(n, &input, s - 1, &h)?;
    n.gate_add(x.view(4 * c, (s - 1) * c * 4)?.ptr(), Dt::F32, s - 1, c, h.ptr(), Dt::F16, none(), none())?;
    for i in 0..24 {
        let p = format!("encoder.layer.{i}");
        let norm1 = f.norm(&format!("{p}.norm1"), c)?;
        let norm2 = f.norm(&format!("{p}.norm2"), c)?;
        let ls1 = f.vec(&format!("{p}.layer_scale1.lambda1"), c)?;
        let ls2 = f.vec(&format!("{p}.layer_scale2.lambda1"), c)?;
        let proj = |name| f.linear(&format!("{p}.attention.attention.{name}"), c, c);
        let (wq, wk, wv) = (proj("query")?, proj("key")?, proj("value")?);
        let output = f.linear(&format!("{p}.attention.output.dense"), c, c)?;
        let ff = Mlp(f.linear(&format!("{p}.mlp.fc1"), c, 4 * c)?, f.linear(&format!("{p}.mlp.fc2"), 4 * c, c)?);
        norm1.with(n, &x, s, &h, Dt::F32, 1e-6)?;
        wq.run(n, &h, s, &q)?;
        wk.run(n, &h, s, &k)?;
        wv.run(n, &h, s, &v)?;
        n.attention_qk(q.ptr(), s, c, k.ptr(), v.ptr(), s, c, Dt::F16, 16, 64, h.ptr(), Dt::F16)?;
        output.run(n, &h, s, &q)?;
        n.gate_add(x.ptr(), Dt::F32, s, c, q.ptr(), Dt::F16, none(), ls1.ptr())?;
        norm2.with(n, &x, s, &h, Dt::F32, 1e-6)?;
        ff.run(n, &h, s, &mid, &q)?;
        n.gate_add(x.ptr(), Dt::F32, s, c, q.ptr(), Dt::F16, none(), ls2.ptr())?;
        n.wait()?;
    }
    let norm = f.norm("layernorm", c)?;
    norm.with(n, &x, s, &h, Dt::F32, 1e-6)?;
    n.wait()?;
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn segmented_rgb_and_rgba_have_distinct_channel_order() {
        let mut im = Picture::new(6, 4, 4);
        im.data[28..32].copy_from_slice(&[20, 40, 80, 255]);
        im.data[36..40].copy_from_slice(&[40, 50, 60, 255]);
        let a = canvas(&im, false).unwrap();
        assert_eq!((a.width, a.height), (3, 3));
        assert_eq!(&a.data[9..15], &[20, 40, 80, 255, 255, 255]);
        assert_eq!(&canvas(&im, true).unwrap().data[9..12], &[80, 40, 20]);
    }
}
