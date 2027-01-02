//! Pixal3D's conditioning (TencentARC/Pixal3D, "proj" mode): every block cross-attends only to DINOv3's CLS and 4
//! register tokens, and adds `proj_linear` of DINOv3 patch features sampled where its token's grid point projects into
//! the picture - a pinhole camera of the picture's field of view (Blender's sensor of 32 mm), looking along +y from
//! (0, -d, 0) with z up, d placing the unit grid's half-width at the picture's edge (the reference's distance_from_fov
//! at 512 pixels); the grid's points linspace(-1, 1, R) rotated (x, -z, y) and halved; bilinear grid_sample,
//! align_corners=False, border padding. Each stage has its own extractor: the structure 512 px on its 16^3 grid, the
//! 512 shape pass 512 px on 32^3, the 1024 shape and texture passes 1024 px on (res / 16)^3.
//!
//! The shape and texture stages were trained on [low-res patches | NAF-upsampled patches] (2048 channels). By default
//! NAF's half takes the low-res samples again (the fallback the ComfyUI route allows, at some loss of the finest
//! pixel-aligned detail); `--opt-naf` runs NAF (naf.rs) for it: the 512 shape pass upsampling the 512 px features to
//! 512, the 1024 shape pass the 1024 px ones to 512, the texture the 1024 px ones to 1024 (inference.py's settings).
//!
//! Several views (`--opt-multiview`, the `_mv` flows): each view a camera turned about the vertical axis by its azimuth
//! (DinoV3ProjMultiViewFeatureExtractor's calc_mat = F inv(C_0) C_i with every C_i the front camera turned), each
//! view's projected features and global tokens averaged over the views ("average" fusion: the single-view shapes).

use std::sync::Arc;

use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::Dt;
use nextsycl_diffusion::Picture;
use nextsycl_model3d::{Error, MeshRequest, Result};

use crate::{dino, naf, Trellis2};

/// Blender's default field of view (a 35 mm lens on a 32 mm sensor): the reference's default camera_angle_x
pub const DEFAULT_FOV: f64 = 0.8575560450553894;

/// The camera a picture was taken with
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    /// horizontal field of view, radians
    pub fov: f32,
    pub distance: f32,
    /// the camera turned about the vertical axis from the front view (radians; counter-clockwise seen from above:
    /// 90 degrees looks at the object's left side), Pixal3D's multi-view azimuth
    pub azimuth: f32,
}

/// The distance the reference derives from a field of view: distance_from_fov((-1, 0, 0), target (0, 511), mesh_scale
/// 1, 512 px) = f_pixels * xw / x_ndc - yw
pub fn distance_for(fov: f64) -> f32 {
    let f_px = (16.0f32 / ((fov / 2.0) as f32).tan()) * 512.0 / 32.0;
    f_px * -0.5 / -256.0
}

impl Camera {
    /// A field of view (radians) and the distance the reference derives from it, the front view
    pub fn new(fov: f64) -> Camera {
        Camera { fov: fov as f32, distance: distance_for(fov), azimuth: 0.0 }
    }

    /// The request's field of view in radians when it gives one in degrees (`fov`; None: "auto" or not given)
    pub fn request_fov(req: &MeshRequest) -> Result<Option<f64>> {
        let Some(v) = req.extra.get("fov") else { return Ok(None) };
        if v == "auto" {
            return Ok(None);
        }
        let fov = v.parse::<f64>().map_err(|_| Error(format!("fov: {v}? (degrees, or auto)")))?.to_radians();
        if !(0.01..3.0).contains(&fov) {
            return Err(Error(format!("fov: {:.1} degrees is not a camera's", fov.to_degrees())));
        }
        Ok(Some(fov))
    }

    /// From a request's `fov` (degrees), else the reference's default
    pub fn from_request(req: &MeshRequest) -> Result<Camera> {
        Ok(Camera::new(Camera::request_fov(req)?.unwrap_or(DEFAULT_FOV)))
    }

    /// The grid_sample coordinates ([-1, 1], x then y) of grid point (i, j, k) of an r^3 grid, seen in a picture of
    /// `px` pixels
    pub fn uv(&self, c: [i32; 3], r: usize, px: usize) -> [f32; 2] {
        let lin = |i: i32| -1.0 + 2.0 * i as f32 / (r - 1).max(1) as f32;
        let ([xp, yp], _) = self.pixel(c.map(|i| lin(i) * 0.5), px);
        [(xp + 0.5) / px as f32 * 2.0 - 1.0, (yp + 0.5) / px as f32 * 2.0 - 1.0]
    }

    /// Where a point of the mesh (y up, the front view's camera on its +z side) is in a picture of `px` pixels, and its
    /// depth from the camera
    pub fn pixel(&self, at: [f32; 3], px: usize) -> ([f32; 2], f32) {
        // rotated (x, -z, y)
        let mut p = [at[0], -at[2], at[1]];
        if self.azimuth != 0.0 {
            // a view turned by the azimuth sees the world turned back by it (about z)
            let (s, co) = (-self.azimuth).sin_cos();
            p = [p[0] * co - p[1] * s, p[0] * s + p[1] * co, p[2]];
        }
        // the camera's frame: x_cam = x', y_cam = z', z_cam = -y' - d
        let (xc, yc, zc) = (p[0], p[2], -p[1] - self.distance);
        let f = (16.0 / (self.fov / 2.0).tan()) * px as f32 / 32.0;
        let xn = f * xc / (-zc + 1e-8);
        let yn = f * yc / (-zc + 1e-8);
        ([xn + px as f32 / 2.0, -yn + px as f32 / 2.0], -zc)
    }
}

/// A stage's condition: the global tokens (half [5, 1024], 5) and the projected features (half [n, proj_ch])
pub type Cond = (Option<(DevBuf, usize)>, Option<DevBuf>);

/// A view's picture: the single picture's preparation (square, premultiplied RGB: resized as it is), or a multi-view
/// square (RGBA: resized, then premultiplied in float32, as inference_mv.py's to_cond_tensor does)
#[derive(Clone)]
pub enum Pic {
    Rgb(Picture),
    Rgba(Picture),
}

impl Pic {
    /// The picture at `size` in [0, 1], [size, size, 3] (black behind)
    pub fn rgb01(&self, size: usize) -> Vec<f32> {
        match self {
            Pic::Rgb(p) => naf::guide_rgb(p, size),
            Pic::Rgba(p) => {
                let r = nextsycl_remover::resize_rgba(&p.rgba(), size as u32, size as u32);
                r.data.chunks_exact(4).flat_map(|px| {
                    let a = px[3] as f32 / 255.0;
                    [px[0] as f32 / 255.0 * a, px[1] as f32 / 255.0 * a, px[2] as f32 / 255.0 * a]
                }).collect()
            }
        }
    }

    /// DINOv3's input at `size` ([3, size, size], normalized)
    pub fn dino_input(&self, size: usize) -> Vec<f32> {
        match self {
            Pic::Rgb(p) => dino::input(p, size),
            Pic::Rgba(_) => dino::normalize(&self.rgb01(size), size),
        }
    }

    /// The premultiplied RGB picture (MoGe-2's input)
    pub fn rgb(&self) -> Picture {
        match self {
            Pic::Rgb(p) => p.clone(),
            Pic::Rgba(p) => Picture { width: p.width, height: p.height, channels: 3, data: p.data.chunks_exact(4).flat_map(|px| {
                let a = px[3] as f32 / 255.0;
                [(px[0] as f32 / 255.0 * a * 255.0) as u8, (px[1] as f32 / 255.0 * a * 255.0) as u8, (px[2] as f32 / 255.0 * a * 255.0) as u8]
            }).collect() },
        }
    }
}

/// One view's features: DINOv3's at 512 (and 1024 for the cascade), [5 + p, 1024] float32 on the GPU; NAF's guide
/// encodings (host) when NAF runs
struct View {
    f512: DevBuf,
    f1024: Option<DevBuf>,
    g512: Option<naf::Guide>,
    g1024: Option<naf::Guide>,
    cam: Camera,
}

pub struct Conds {
    views: Vec<View>,
    naf: Option<Arc<naf::Naf>>,
}

impl Conds {
    /// The features of one picture (`pre`: the prepared object picture) seen by `cam`
    pub fn new(e: &Trellis2, pre: &Picture, cam: &Camera, cascade: bool) -> Result<Conds> {
        Conds::views(e, &[(Pic::Rgb(pre.clone()), *cam)], cascade, None)
    }

    /// The features of each view (its prepared picture and camera; the first is the main view), and NAF's guides when
    /// `naf` is given
    pub fn views(e: &Trellis2, views: &[(Pic, Camera)], cascade: bool, naf: Option<Arc<naf::Naf>>) -> Result<Conds> {
        if views.is_empty() {
            return Err(Error("pixal3d: no view".into()));
        }
        let d = e.dino()?;
        let mut out = Vec::new();
        for (pre, cam) in views {
            let f512 = d.encode(&e.cx, &pre.dino_input(512), 512)?;
            let f1024 = if cascade { Some(d.encode(&e.cx, &pre.dino_input(1024), 1024)?) } else { None };
            let (g512, g1024) = match &naf {
                Some(n) => (Some(n.encode(&e.cx, &pre.rgb01(512), 512)?), if cascade { Some(n.encode(&e.cx, &pre.rgb01(1024), 1024)?) } else { None }),
                None => (None, None),
            };
            out.push(View { f512, f1024, g512, g1024, cam: *cam });
        }
        Ok(Conds { views: out, naf })
    }

    pub fn naf(&self) -> bool {
        self.naf.is_some()
    }

    /// The global tokens and the features projected at `coords` of an r^3 grid from the picture's `size` features,
    /// `wide` (the NAF stages): [low-res | NAF's upsampling to `naf_o`, or low-res again] (2048), else 1024; averaged
    /// over the views
    pub fn project(&self, e: &Trellis2, size: usize, coords: &[[i32; 3]], r: usize, wide: bool, naf_o: usize) -> Result<Cond> {
        let g = &e.cx.gpu;
        let np = size / 16;
        let n = coords.len();
        let w = if wide { 2 * dino::DIM } else { dino::DIM };
        let nv = self.views.len();
        let out = DevBuf::f32(g, n * w)?;
        let tmp = if nv > 1 { Some(DevBuf::f32(g, n * w)?) } else { None };
        let mut globs = vec![0f32; 5 * dino::DIM];
        for (vi, v) in self.views.iter().enumerate() {
            let f = if size == 512 { &v.f512 } else { v.f1024.as_ref().ok_or_else(|| Error("pixal3d: no 1024 features".into()))? };
            let uv: Vec<f32> = coords.iter().flat_map(|c| v.cam.uv(*c, r, size)).collect();
            let uv = DevBuf::from_f32(g, &uv)?;
            let dst = if vi == 0 { &out } else { tmp.as_ref().unwrap() };
            // SAFETY: the patch tokens start after CLS and the 4 registers, rows of 1024.
            let patches = unsafe { f.fp().add(5 * dino::DIM) };
            e.cx.k.grid_sample2d(patches, np, np, dino::DIM, uv.fp(), n, dst.fp(), w)?;
            if wide {
                // SAFETY: the second half of each row of dst.
                let hi = unsafe { dst.fp().add(dino::DIM) };
                match (&self.naf, if size == 512 { &v.g512 } else { &v.g1024 }) {
                    (Some(nf), Some(gd)) => {
                        let (q, k) = nf.qk(&e.cx, gd, naf_o, np)?;
                        e.cx.k.naf_sample(q.fp(), naf_o, k.fp(), patches, np, np, naf::HEADS, naf::DQ, dino::DIM / naf::HEADS, naf::KS,
                                          1.0 / (naf::DQ as f32).sqrt(), uv.fp(), n, hi, w)?;
                    }
                    _ => e.cx.k.grid_sample2d(patches, np, np, dino::DIM, uv.fp(), n, hi, w)?,
                }
            }
            if vi > 0 {
                e.cx.k.add(out.ptr(), Dt::F32, dst.ptr(), Dt::F32, n * w)?;
            }
            if nv > 1 {
                let mut gl = vec![0u8; 5 * dino::DIM * 4];
                f.read(0, &mut gl)?;
                for (a, b) in globs.iter_mut().zip(gl.chunks_exact(4)) {
                    *a += f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                }
            }
        }
        if nv > 1 {
            e.cx.nsd.scale(out.ptr(), n * w, 1.0 / nv as f32)?;
        }
        let proj = DevBuf::new(g, n * w * 2)?;
        e.cx.k.convert(out.ptr(), Dt::F32, n * w, proj.ptr(), Dt::F16)?;
        let glob = DevBuf::new(g, 5 * dino::DIM * 2)?;
        if nv > 1 {
            let mean: Vec<f32> = globs.iter().map(|v| v / nv as f32).collect();
            glob.write(0, &crate::w::half_bytes(&mean))?;
        } else {
            e.cx.k.convert(self.views[0].f512_or(size).ptr(), Dt::F32, 5 * dino::DIM, glob.ptr(), Dt::F16)?;
        }
        Ok((Some((glob, 5)), Some(proj)))
    }

    pub fn structure(&self, e: &Trellis2, grid: &[[i32; 3]]) -> Result<Cond> {
        self.project(e, 512, grid, 16, false, 0)
    }
    pub fn shape(&self, e: &Trellis2, coords: &[[i32; 3]], res: usize) -> Result<Cond> {
        if res <= 512 { self.project(e, 512, coords, 32, true, 512) } else { self.project(e, 1024, coords, res / 16, true, 512) }
    }
    pub fn texture(&self, e: &Trellis2, coords: &[[i32; 3]], res: usize) -> Result<Cond> {
        self.project(e, 1024, coords, res / 16, true, 1024)
    }
}

impl View {
    fn f512_or(&self, size: usize) -> &DevBuf {
        if size == 512 { &self.f512 } else { self.f1024.as_ref().unwrap_or(&self.f512) }
    }
}

/// The views of a multi-view request, each (picture, azimuth in degrees): `sheet` N: the one picture is a turnaround
/// sheet of N panels side by side, left to right; else the request's pictures. Azimuths from `azimuths` ("0,90,180,270"),
/// else each picture's side (front 0, left 90, back 180, right 270, or degrees), else 360 i / N.
pub fn split_views(req: &MeshRequest, sheet: Option<usize>) -> Result<Vec<(Picture, f64)>> {
    let pics: Vec<(Picture, Option<String>)> = match sheet {
        Some(n) => {
            let v = req.views.first().ok_or_else(|| Error("no picture".into()))?;
            let t = &v.image;
            if !(2..=8).contains(&n) {
                return Err(Error(format!("multiview: a sheet of {n} panels (2 to 8)")));
            }
            let pw = t.width as usize / n;
            if pw < 32 {
                return Err(Error(format!("multiview: {} pixels wide is too narrow for {n} panels", t.width)));
            }
            (0..n).map(|i| {
                let mut data = Vec::with_capacity(pw * t.height as usize * 4);
                for y in 0..t.height as usize {
                    let row = (y * t.width as usize + i * pw) * 4;
                    data.extend_from_slice(&t.rgba[row..row + pw * 4]);
                }
                (Picture { width: pw as u32, height: t.height, channels: 4, data }, None)
            }).collect()
        }
        None => req.views.iter().map(|v| (Picture { width: v.image.width, height: v.image.height, channels: 4, data: v.image.rgba.clone() }, v.side.clone()))
            .collect(),
    };
    if pics.len() > 8 {
        return Err(Error(format!("multiview: {} views (8 at most)", pics.len())));
    }
    let given: Option<Vec<f64>> = req.extra.get("azimuths").map(|s| {
        s.split(',').map(|x| x.trim().parse::<f64>().map_err(|_| Error(format!("azimuths: {x}? (degrees, comma separated)")))).collect::<Result<Vec<_>>>()
    }).transpose()?;
    if let Some(a) = &given {
        if a.len() != pics.len() {
            return Err(Error(format!("azimuths: {} given for {} views", a.len(), pics.len())));
        }
    }
    let n = pics.len();
    pics.into_iter().enumerate().map(|(i, (p, side))| {
        let az = match (&given, side.as_deref()) {
            (Some(a), _) => a[i],
            (None, Some("front")) => 0.0,
            (None, Some("left")) => 90.0,
            (None, Some("back")) => 180.0,
            (None, Some("right")) => 270.0,
            (None, Some(s)) => s.parse::<f64>().map_err(|_| Error(format!("multiview: a view's side {s}? (front, left, back, right or degrees)")))?,
            (None, None) => 360.0 * i as f64 / n as f64,
        };
        Ok((p, az))
    }).collect()
}

/// The views' object pictures, squared at one scale: each cut out like a single picture (the long side at most 1024,
/// BiRefNet when opaque), its alpha > 0.8 box found, and the square around the box's centre `margin` times the views'
/// common extent - the object's height being the same in every view, a view's square is margin x max(its height,
/// each view's width at its height) - RGBA (premultiplied when resized: `Pic::Rgba`)
pub fn prepare_views(e: &Trellis2, pics: &[Picture], cut: bool, margin: f64) -> Result<Vec<Picture>> {
    let mut cut_pics = Vec::new();
    for pic in pics {
        let max = pic.width.max(pic.height) as f64;
        let scale = (1024.0 / max).min(1.0);
        let (w, h) = ((pic.width as f64 * scale) as u32, (pic.height as f64 * scale) as u32);
        let p = if scale >= 1.0 { pic.clone() } else { nextsycl_remover::resize_rgba(pic, w, h) };
        let p = if !nextsycl_remover::has_alpha(&p) && cut {
            match e.remover()? {
                Some(r) => r.cut_out(&p)?,
                None => p.rgba(),
            }
        } else {
            p.rgba()
        };
        cut_pics.push(p);
    }
    let boxes: Vec<[i64; 4]> = cut_pics.iter().map(solid_box).collect();
    let mut out = Vec::new();
    for (p, b) in cut_pics.iter().zip(&boxes) {
        let hi = (b[3] - b[1]).max(1) as f64;
        let ext = boxes.iter().map(|o| (o[2] - o[0]) as f64 * hi / (o[3] - o[1]).max(1) as f64).fold(hi, f64::max);
        out.push(crop_square_at(p, ((b[0] + b[2]) as f64 / 2.0, (b[1] + b[3]) as f64 / 2.0), ext * margin));
    }
    Ok(out)
}

/// The alpha > 0.8 box (x0, y0, x1, y1) of an RGBA picture, the whole picture when nothing is solid
fn solid_box(p: &Picture) -> [i64; 4] {
    let (w, h) = (p.width as i64, p.height as i64);
    let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
    for y in 0..h {
        for x in 0..w {
            if p.data[((y * w + x) * 4 + 3) as usize] as f64 > 0.8 * 255.0 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x0 > x1 { [0, 0, w - 1, h - 1] } else { [x0, y0, x1, y1] }
}

/// A `side` square of an RGBA picture around `c` (transparent outside), RGBA
fn crop_square_at(p: &Picture, c: (f64, f64), side: f64) -> Picture {
    let (w, h) = (p.width as i64, p.height as i64);
    let half = side as i64 / 2;
    let (bx0, by0) = ((c.0 - half as f64).round() as i64, (c.1 - half as f64).round() as i64);
    let ow = (2 * half).max(1);
    let mut out = Picture::new(ow as u32, ow as u32, 4);
    for y in 0..ow {
        for x in 0..ow {
            let (sx, sy) = (bx0 + x, by0 + y);
            if sx < 0 || sy < 0 || sx >= w || sy >= h {
                continue;
            }
            let s = ((sy * w + sx) * 4) as usize;
            let d = ((y * ow + x) * 4) as usize;
            out.data[d..d + 4].copy_from_slice(&p.data[s..s + 4]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_edge_lands_on_the_picture_edge() {
        let cam = Camera::new(DEFAULT_FOV);
        // the grid point (-1, 0 depth, 0 height) on the 512 picture's left edge (pixel 0's left side + half a pixel)
        let uv = cam.uv([0, 8, 8], 17, 512);
        assert!((uv[0] - (0.5 / 512.0 * 2.0 - 1.0)).abs() < 1e-4, "{uv:?}");
        // the centre column's middle: the picture's centre
        let c = cam.uv([8, 8, 8], 17, 512);
        assert!((c[0] - 1.0 / 512.0).abs() < 1e-5 && (c[1] - 1.0 / 512.0).abs() < 1e-5, "{c:?}");
        // up (grid y, the third world axis) is up in the picture: smaller row
        assert!(cam.uv([8, 16, 8], 17, 512)[1] < c[1]);
    }

    #[test]
    fn a_turned_view_sees_the_side() {
        // the camera at azimuth 90 stands on world +x (the grid's x): the grid's +x face is its centre, nearest; the
        // grid's front (world -y: grid z = +1 after (x, -z, y)) is on its left
        let mut cam = Camera::new(DEFAULT_FOV);
        cam.azimuth = std::f32::consts::FRAC_PI_2;
        let c = cam.uv([16, 8, 8], 17, 512);
        assert!(c[0].abs() < 3e-3 && c[1].abs() < 3e-3, "{c:?}");
        let front = cam.uv([8, 8, 16], 17, 512);
        assert!(front[0] < -0.5, "{front:?}");
        // and azimuth 0 is the front view, bit for bit
        let f0 = Camera::new(DEFAULT_FOV);
        assert_eq!(f0.uv([3, 5, 7], 17, 512), Camera { azimuth: 0.0, ..f0 }.uv([3, 5, 7], 17, 512));
    }

    #[test]
    fn views_take_their_sides_or_the_given_azimuths() {
        use nextsycl_model3d::{Texture, View};
        let pic = |w: u32| Texture { width: w, height: 64, rgba: vec![0; (w * 64 * 4) as usize] };
        let mut req = MeshRequest { views: vec![View { image: pic(64), side: Some("front".into()) }, View { image: pic(64), side: Some("left".into()) },
                                               View { image: pic(64), side: Some("135".into()) }], ..Default::default() };
        let az: Vec<f64> = split_views(&req, None).unwrap().iter().map(|v| v.1).collect();
        assert_eq!(az, vec![0.0, 90.0, 135.0]);
        // a sheet of 4 panels: evenly spaced unless given
        req.views = vec![View { image: pic(256), side: None }];
        let v = split_views(&req, Some(4)).unwrap();
        assert_eq!((v.len(), v[1].0.width, v[3].1), (4, 64, 270.0));
        req.extra.insert("azimuths".into(), "0,270,180,90".into());
        assert_eq!(split_views(&req, Some(4)).unwrap()[1].1, 270.0);
        req.extra.insert("azimuths".into(), "0,90".into());
        assert!(split_views(&req, Some(4)).is_err());
    }

    #[test]
    fn views_are_squared_at_one_scale() {
        // two views of an object 40 high: one 20 wide, one 60 wide - both squares 60 (x 1) at the same scale
        let view = |bw: u32| {
            let mut p = Picture::new(100, 100, 4);
            for y in 30..70u32 {
                for x in 50 - bw / 2..50 + bw / 2 {
                    let i = ((y * 100 + x) * 4) as usize;
                    p.data[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
            p
        };
        let (a, b) = (view(20), view(60));
        let (ba, bb) = (solid_box(&a), solid_box(&b));
        assert_eq!((ba[3] - ba[1], bb[2] - bb[0]), (39, 59));
        let ext = |me: &[i64; 4]| {
            let hi = (me[3] - me[1]) as f64;
            [ba, bb].iter().map(|o| (o[2] - o[0]) as f64 * hi / (o[3] - o[1]) as f64).fold(hi, f64::max)
        };
        assert_eq!(crop_square_at(&a, (50.0, 50.0), ext(&ba)).width, crop_square_at(&b, (50.0, 50.0), ext(&bb)).width);
    }
}
