//! The baked colours matched to the request's pictures (Pixal3D, whose cameras say where each surface point is in each
//! picture; `--opt-raw-colours` leaves them). The flows see a picture through DINOv3's features, which hold its colours only
//! roughly: brass came out copper (the hue 23 degrees off), a blue tabard violet. Here each texel a picture shows is
//! paired with the pixel it lands on, and the pairs are grouped by the texel's own colour: what the pictures say of a
//! paint as a whole (the median over its texels: a pixel's shading, a highlight, a part that is not quite where the
//! picture has it do not count) moves every texel of that paint, the ones no picture shows too.
//!
//! In Oklab, chroma over lightness (a / L, b / L: a paint's hue and saturation, the same in light and shade). The lightness
//! only rises: a surface looks no brighter than its colour but for its highlights, so a paint the pictures have brighter
//! (the median again) was made too dark; one they have darker stands in shade, which is not baked in.

use std::collections::{BTreeMap, HashMap};

use nextsycl_model3d::mesh::Mesh;

use crate::bake::{Texel, ATTRS};
use crate::pixal::{Camera, Pic};
use crate::sparse::par_rows;

/// The pictures are read at this size
const PX: usize = 512;
/// How far behind the nearest surface a texel may be and still be the one seen (the mesh is one unit)
const BEHIND: f32 = 0.006;
/// A group's width in chroma over lightness and in lightness, and how far a group's shift reaches (a Gaussian's sigmas)
const STEP: [f32; 2] = [0.04, 0.2];
const REACH: [f32; 2] = [0.04, 0.2];
/// Darker than this a colour's hue says little
const DARK: f32 = 0.12;
/// A group whose pairs disagree (median distance from its median shift) by this counts half
const DISAGREE: f32 = 0.06;

fn linear(v: f32) -> f32 {
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}
fn encoded(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

/// sRGB (0 .. 1) to Oklab (Ottosson's matrices)
pub fn oklab(c: [f32; 3]) -> [f32; 3] {
    let [r, g, b] = c.map(|v| linear(v.clamp(0.0, 1.0)));
    let l = (0.412_221_47 * r + 0.536_332_54 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s, 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
     0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s]
}

/// Oklab to sRGB, clipped to it
pub fn srgb(c: [f32; 3]) -> [f32; 3] {
    let [l, a, b] = c;
    let p = |x: f32| x * x * x;
    let (l, m, s) = (p(l + 0.396_337_78 * a + 0.215_803_76 * b), p(l - 0.105_561_346 * a - 0.063_854_17 * b), p(l - 0.089_484_18 * a - 1.291_485_5 * b));
    [4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s, -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
     -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s].map(encoded)
}

/// Chroma over lightness
fn paint(lab: [f32; 3]) -> [f32; 2] {
    let l = lab[0].max(0.08);
    [lab[1] / l, lab[2] / l]
}

/// What a picture shows, at PX: its colours, where the object surely is (3 pixels inside its edge)
struct Shown {
    rgb: Vec<[f32; 3]>,
    inside: Vec<bool>,
}

fn shown(pic: &Pic) -> Shown {
    let (rgb, solid): (Vec<[f32; 3]>, Vec<bool>) = match pic {
        Pic::Rgba(p) => nextsycl_remover::resize_rgba(&p.rgba(), PX as u32, PX as u32).data.chunks_exact(4)
            .map(|c| ([c[0], c[1], c[2]].map(|v| v as f32 / 255.0), c[3] > 250)).unzip(),
        // (premultiplied on black: what is not black is the object)
        Pic::Rgb(_) => pic.rgb01(PX).chunks_exact(3).map(|c| ([c[0], c[1], c[2]], c.iter().any(|v| *v > 0.05))).unzip(),
    };
    let at = |x: i32, y: i32| x >= 0 && y >= 0 && (x as usize) < PX && (y as usize) < PX && solid[y as usize * PX + x as usize];
    let inside = (0..PX * PX).map(|i| {
        let (x, y) = ((i % PX) as i32, (i / PX) as i32);
        solid[i] && (1..=3).all(|s| at(x - s, y) && at(x + s, y) && at(x, y - s) && at(x, y + s))
    }).collect();
    Shown { rgb, inside }
}

/// The nearest surface's depth at each pixel a camera sees `m` in, the nearest of the 3 x 3 around it
fn depths(m: &Mesh, cam: &Camera) -> Vec<f32> {
    let at: Vec<([f32; 2], f32)> = m.positions.iter().map(|p| cam.pixel(*p, PX)).collect();
    let mut inv = vec![0f32; PX * PX];
    let mut put = |x: usize, y: usize, v: f32| {
        if v > inv[y * PX + x] {
            inv[y * PX + x] = v;
        }
    };
    let n = PX as f32;
    for (q, z) in &at {
        if *z > 0.0 && (0.0..n).contains(&q[0]) && (0.0..n).contains(&q[1]) {
            put(q[0] as usize, q[1] as usize, 1.0 / z);
        }
    }
    for t in m.indices.chunks_exact(3) {
        let [(a, za), (b, zb), (c, zc)] = [0, 1, 2].map(|k| at[t[k] as usize]);
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if area.abs() < 1e-9 || za.min(zb).min(zc) <= 0.0 {
            continue;
        }
        let span = |k: usize| ((a[k].min(b[k]).min(c[k]) - 0.5).ceil().max(0.0) as usize, ((a[k].max(b[k]).max(c[k]) - 0.5).floor() + 1.0).clamp(0.0, n) as usize);
        let ((x0, x1), (y0, y1)) = (span(0), span(1));
        for y in y0..y1 {
            for x in x0..x1 {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                let w = |u: [f32; 2], v: [f32; 2]| ((v[0] - u[0]) * (p[1] - u[1]) - (p[0] - u[0]) * (v[1] - u[1])) / area;
                let (wa, wb, wc) = (w(b, c), w(c, a), w(a, b));
                if wa >= 0.0 && wb >= 0.0 && wc >= 0.0 {
                    put(x, y, wa / za + wb / zb + wc / zc);
                }
            }
        }
    }
    (0..PX * PX).map(|i| {
        let (x, y) = (i % PX, i / PX);
        let mut v = 0f32;
        for yy in y.saturating_sub(1)..(y + 2).min(PX) {
            for xx in x.saturating_sub(1)..(x + 2).min(PX) {
                v = v.max(inv[yy * PX + xx]);
            }
        }
        if v > 0.0 { 1.0 / v } else { f32::INFINITY }
    }).collect()
}

/// A texel's own colour and the one a picture has there, in Oklab
type Pair = ([f32; 3], [f32; 3]);

/// The pairs of every texel with every picture that shows it: not hidden, seen no flatter than 60 degrees, inside the object
fn pairs(m: &Mesh, texels: &[Texel], attrs: &[[f32; ATTRS]], views: &[(Pic, Camera)]) -> Vec<Pair> {
    let mut out = Vec::new();
    for (pic, cam) in views {
        let (pic, depth) = (shown(pic), depths(m, cam));
        let to = [cam.azimuth.sin(), 0.0, cam.azimuth.cos()];
        let mut got: Vec<Option<Pair>> = vec![None; texels.len()];
        par_rows(&mut got, 1, |r0, chunk| {
            for (i, g) in chunk.iter_mut().enumerate() {
                let (_, p, n) = &texels[r0 + i];
                if (n[0] * to[0] + n[2] * to[2]).abs() <= 0.5 {
                    continue;
                }
                let (q, z) = cam.pixel(*p, PX);
                if !(0.0..PX as f32).contains(&q[0]) || !(0.0..PX as f32).contains(&q[1]) {
                    continue;
                }
                let k = q[1] as usize * PX + q[0] as usize;
                if pic.inside[k] && z < depth[k] + BEHIND {
                    let a = &attrs[r0 + i];
                    *g = Some((oklab([a[0], a[1], a[2]]), oklab(pic.rgb[k])));
                }
            }
        });
        out.extend(got.into_iter().flatten());
    }
    out
}

fn median(v: &mut [f32]) -> f32 {
    let k = v.len() / 2;
    *v.select_nth_unstable_by(k, f32::total_cmp).1
}

/// The most a paint is brightened
const BRIGHTEN: f32 = 1.6;

/// A paint the pictures speak of: its colour (chroma over lightness, lightness), what they ask of it - a shift of the
/// chroma over lightness, a factor of the lightness -, its weight
struct Group {
    at: [f32; 3],
    shift: [f32; 2],
    light: f32,
    weight: f32,
}

/// The shifts found in `pairs`
struct Shifts {
    groups: Vec<Group>,
    /// the weight of staying put: a colour few texels speak for moves little
    stay: f32,
}

impl Shifts {
    fn new(pairs: &[Pair]) -> Shifts {
        let mut by: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
        for (i, (own, pic)) in pairs.iter().enumerate() {
            if own[0] > DARK && pic[0] > DARK {
                let r = paint(*own);
                by.entry([(r[0] / STEP[0]).floor() as i32, (r[1] / STEP[0]).floor() as i32, (own[0] / STEP[1]).floor() as i32]).or_default().push(i as u32);
            }
        }
        let least = (pairs.len() / 6000).max(20);
        let groups = by.into_values().filter(|v| v.len() >= least).map(|v| {
            let n = v.len() as f32;
            let mut at = [0f32; 3];
            let mut d: [Vec<f32>; 2] = [Vec::with_capacity(v.len()), Vec::with_capacity(v.len())];
            let mut light = Vec::with_capacity(v.len());
            for &i in &v {
                let (own, pic) = &pairs[i as usize];
                let (r, q) = (paint(*own), paint(*pic));
                for (a, x) in at.iter_mut().zip([r[0], r[1], own[0]]) {
                    *a += x / n;
                }
                d[0].push(q[0] - r[0]);
                d[1].push(q[1] - r[1]);
                light.push(pic[0] / own[0]);
            }
            let mut off: Vec<(f32, f32)> = d[0].iter().copied().zip(d[1].iter().copied()).collect();
            let shift = [median(&mut d[0]), median(&mut d[1])];
            let mut apart: Vec<f32> = off.drain(..).map(|(a, b)| (a - shift[0]).hypot(b - shift[1])).collect();
            let apart = median(&mut apart) / DISAGREE;
            Group { at, shift, light: median(&mut light).clamp(1.0, BRIGHTEN), weight: n / (1.0 + apart * apart) }
        }).collect();
        Shifts { groups, stay: pairs.len() as f32 * 0.005 }
    }

    /// What a paint (chroma over lightness) at a lightness takes, a shift and the lightness' factor: the groups' near it,
    /// weighed by how many texels speak
    fn of(&self, r: [f32; 2], l: f32) -> [f32; 3] {
        let (mut sum, mut w) = ([0.0, 0.0, self.stay], self.stay);
        for g in &self.groups {
            let d = ((r[0] - g.at[0]).powi(2) + (r[1] - g.at[1]).powi(2)) / (2.0 * REACH[0] * REACH[0]) + (l - g.at[2]).powi(2) / (2.0 * REACH[1] * REACH[1]);
            let k = g.weight * (-d).exp();
            w += k;
            sum[0] += k * g.shift[0];
            sum[1] += k * g.shift[1];
            sum[2] += k * g.light;
        }
        let w = w.max(1e-9);
        [sum[0] / w, sum[1] / w, sum[2] / w]
    }
}

/// What a match did: the pairs it used and the paints' median distance from the pictures (chroma over lightness), before
/// and after
#[derive(Clone, Copy, Debug)]
pub struct Matched {
    pub pairs: usize,
    pub before: f32,
    pub after: f32,
}

/// The texels' colours (`attrs`' first three) moved to what the pictures show of each paint; None: too little is seen
pub fn match_pictures(m: &Mesh, texels: &[Texel], attrs: &mut [[f32; ATTRS]], views: &[(Pic, Camera)]) -> Option<Matched> {
    let pairs = pairs(m, texels, attrs, views);
    if pairs.len() < 2000 {
        return None;
    }
    let shifts = Shifts::new(&pairs);
    // a shift for each colour there is, to a hundredth of chroma over lightness and a twentieth of lightness
    let cell = |lab: [f32; 3]| {
        let r = paint(lab);
        [(r[0] / 0.01).round() as i32, (r[1] / 0.01).round() as i32, (lab[0] / 0.05).round() as i32]
    };
    let mut table: HashMap<[i32; 3], [f32; 3]> = HashMap::new();
    let labs: Vec<[f32; 3]> = {
        let mut v = vec![[0f32; 3]; attrs.len()];
        let attrs = &*attrs;
        par_rows(&mut v, 1, |r0, c| c.iter_mut().enumerate().for_each(|(i, o)| *o = oklab([attrs[r0 + i][0], attrs[r0 + i][1], attrs[r0 + i][2]])));
        v
    };
    for lab in labs.iter().chain(pairs.iter().map(|p| &p.0)) {
        table.entry(cell(*lab)).or_insert_with_key(|c| shifts.of([c[0] as f32 * 0.01, c[1] as f32 * 0.01], c[2] as f32 * 0.05));
    }
    let moved = |lab: [f32; 3]| {
        let (d, l) = (table[&cell(lab)], lab[0].max(0.08));
        [lab[0] * d[2], (lab[1] + d[0] * l) * d[2], (lab[2] + d[1] * l) * d[2]]
    };
    let off = |f: &dyn Fn([f32; 3]) -> [f32; 3]| {
        let mut v: Vec<f32> = pairs.iter().map(|(own, pic)| {
            let o = f(*own);
            let (o, q) = (paint(o), paint(*pic));
            (o[0] - q[0]).hypot(o[1] - q[1])
        }).collect();
        median(&mut v)
    };
    let (before, after) = (off(&|x| x), off(&moved));
    // (a match that leaves the paints further off is not taken: sides named wrong, a picture of something else)
    if after > before + 1e-4 {
        return Some(Matched { pairs: pairs.len(), before, after: before });
    }
    par_rows(attrs, 1, |r0, chunk| {
        for (i, a) in chunk.iter_mut().enumerate() {
            let lab = labs[r0 + i];
            let to = moved(lab);
            if (to[1] - lab[1]).hypot(to[2] - lab[2]).max(to[0] - lab[0]) > 1e-4 {
                a[..3].copy_from_slice(&srgb(to));
            }
        }
    });
    Some(Matched { pairs: pairs.len(), before, after })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextsycl_diffusion::Picture;

    #[test]
    fn oklab_goes_there_and_back() {
        for c in [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.72, 0.45, 0.2], [0.1, 0.3, 0.9]] {
            let b = srgb(oklab(c));
            assert!(c.iter().zip(b).all(|(x, y)| (x - y).abs() < 2e-3), "{c:?} {b:?}");
        }
        // white: lightness 1, no chroma
        let w = oklab([1.0; 3]);
        assert!((w[0] - 1.0).abs() < 1e-3 && w[1].abs() < 1e-3 && w[2].abs() < 1e-3);
    }

    /// A unit-ish box (half width 0.3) as six walls, and its texels: 60 x 60 a wall
    fn cube() -> (Mesh, Vec<Texel>) {
        let mut m = Mesh::default();
        let mut t = Vec::new();
        for axis in 0..3 {
            for side in [-1f32, 1.0] {
                let p = |u: f32, v: f32| {
                    let mut p = [0f32; 3];
                    p[axis] = 0.3 * side;
                    p[(axis + 1) % 3] = u;
                    p[(axis + 2) % 3] = v;
                    p
                };
                let b = m.positions.len() as u32;
                m.positions.extend([p(-0.3, -0.3), p(0.3, -0.3), p(0.3, 0.3), p(-0.3, 0.3)]);
                m.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
                let mut n = [0f32; 3];
                n[axis] = side;
                for i in 0..3600 {
                    t.push((t.len(), p(-0.295 + 0.59 * (i % 60) as f32 / 59.0, -0.295 + 0.59 * (i / 60) as f32 / 59.0), n));
                }
            }
        }
        (m, t)
    }

    /// A square picture: `c`(x, y) in the middle, nothing around it
    fn picture(c: impl Fn(usize, usize) -> [u8; 3]) -> Pic {
        let mut p = Picture::new(512, 512, 4);
        for y in 110..402 {
            for x in 110..402 {
                let k = (y * 512 + x) * 4;
                p.data[k..k + 3].copy_from_slice(&c(x, y));
                p.data[k + 3] = 255;
            }
        }
        Pic::Rgba(p)
    }

    fn hue(c: [f32; 3]) -> f32 {
        let l = oklab(c);
        l[2].atan2(l[1]).to_degrees()
    }

    #[test]
    fn a_paint_takes_the_pictures_hue_everywhere_and_keeps_its_light() {
        let (m, t) = cube();
        // the made box: copper, its top dark copper, a white stripe; the pictures (front and left): brass, the stripe white and
        // lower than the box has it (some copper texels land on white)
        let (copper, dark, white) = ([0.72, 0.43, 0.3], [0.36, 0.2, 0.14], [0.9, 0.9, 0.9]);
        let stripe = |p: &[f32; 3]| p[1] > 0.2;
        let of = |p: &[f32; 3], n: &[f32; 3]| if n[1] == 1.0 { dark } else if stripe(p) { white } else { copper };
        let mut a: Vec<[f32; ATTRS]> = t.iter().map(|(_, p, n)| { let c = of(p, n); [c[0], c[1], c[2], 0.9, 0.3, 1.0] }).collect();
        let brass = |_: usize, y: usize| if y < 512 / 2 - 60 { [230, 230, 230] } else { [176, 130, 60] };
        let mut side = Camera::new(20f64.to_radians());
        side.azimuth = std::f32::consts::FRAC_PI_2;
        let r = match_pictures(&m, &t, &mut a, &[(picture(brass), Camera::new(20f64.to_radians())), (picture(brass), side)]).expect("seen");
        assert!(r.before > 0.05 && r.after < 0.015, "{r:?}");
        let brass = [176.0 / 255.0, 130.0 / 255.0, 60.0 / 255.0];
        let (want, brighter) = (hue(brass), oklab(brass)[0] / oklab(copper)[0]);
        assert!((1.0..1.08).contains(&brighter), "{brighter}");
        for (x, (_, p, n)) in a.iter().zip(&t) {
            let (c, was) = ([x[0], x[1], x[2]], of(p, n));
            let light = oklab(c)[0] / oklab(was)[0];
            // (the pictures' brass is a little brighter than the copper; the white is as it was)
            let most = if was == white { 1.01 } else { brighter + 0.01 };
            assert!((0.99..most).contains(&light), "the lightness went {light} of {most}: {was:?} -> {c:?}");
            if was == white {
                assert!(c.iter().all(|v| (v - 0.9).abs() < 0.03), "white moved: {c:?}");
            } else if was == copper {
                // the back and the far side too, which no picture shows
                assert!((hue(c) - want).abs() < 4.0, "hue {} for {want} at {p:?}", hue(c));
            }
            // the other attributes are not its business
            assert_eq!(x[3..], [0.9, 0.3, 1.0]);
        }
    }

    #[test]
    fn a_paint_made_too_dark_is_brightened_and_one_in_shade_is_not_darkened() {
        let (m, t) = cube();
        let cam = || Camera::new(20f64.to_radians());
        let made: Vec<[f32; ATTRS]> = t.iter().map(|_| [0.35, 0.25, 0.1, 0.0, 0.5, 1.0]).collect();
        let l0 = oklab([0.35, 0.25, 0.1])[0];
        let mut a = made.clone();
        match_pictures(&m, &t, &mut a, &[(picture(|_, _| [120, 88, 38]), cam())]).expect("seen");
        let want = oklab([120.0 / 255.0, 88.0 / 255.0, 38.0 / 255.0])[0];
        assert!(a.iter().all(|x| (oklab([x[0], x[1], x[2]])[0] - want).abs() < 0.02), "{} for {want} (was {l0})", oklab([a[0][0], a[0][1], a[0][2]])[0]);
        let mut a = made.clone();
        match_pictures(&m, &t, &mut a, &[(picture(|_, _| [50, 36, 14]), cam())]).expect("seen");
        assert!(a.iter().all(|x| (oklab([x[0], x[1], x[2]])[0] - l0).abs() < 0.01), "darkened");
    }

    #[test]
    fn what_no_picture_shows_well_changes_nothing() {
        let (m, t) = cube();
        let made: Vec<[f32; ATTRS]> = t.iter().map(|_| [0.7, 0.4, 0.3, 0.0, 0.5, 1.0]).collect();
        // no picture at all; a picture with nothing in it
        let mut a = made.clone();
        assert!(match_pictures(&m, &t, &mut a, &[]).is_none());
        let empty = Pic::Rgba(Picture::new(512, 512, 4));
        assert!(match_pictures(&m, &t, &mut a, &[(empty, Camera::new(20f64.to_radians()))]).is_none());
        assert_eq!(a, made);
        // a picture that agrees: nothing moves by more than rounding
        let same = picture(|_, _| [179, 102, 77]);
        let mut a = made.clone();
        match_pictures(&m, &t, &mut a, &[(same, Camera::new(20f64.to_radians()))]).expect("seen");
        assert!(a.iter().zip(&made).all(|(x, y)| x.iter().zip(y).all(|(p, q)| (p - q).abs() < 0.01)));
    }

    #[test]
    fn a_hidden_surface_is_not_paired() {
        // a wall behind the box, seen past it on no side: every pair of the front camera is the box's front wall
        let (mut m, mut t) = cube();
        let b = m.positions.len() as u32;
        m.positions.extend([[-0.2, -0.2, -0.45], [0.2, -0.2, -0.45], [0.2, 0.2, -0.45], [-0.2, 0.2, -0.45]]);
        m.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        let n0 = t.len();
        t.extend((0..3600).map(|i| (n0 + i, [-0.195 + 0.39 * (i % 60) as f32 / 59.0, -0.195 + 0.39 * (i / 60) as f32 / 59.0, -0.45], [0.0, 0.0, 1.0])));
        let a: Vec<[f32; ATTRS]> = (0..t.len()).map(|i| if i >= n0 { [0.0, 0.0, 1.0, 0.0, 0.0, 1.0] } else { [0.5, 0.5, 0.5, 0.0, 0.0, 1.0] }).collect();
        let p = pairs(&m, &t, &a, &[(picture(|_, _| [128, 128, 128]), Camera::new(20f64.to_radians()))]);
        assert!(p.len() > 2000 && p.len() <= 3600, "{} pairs", p.len());
        assert!(p.iter().all(|(own, _)| own[2].abs() < 0.01), "the wall behind was paired");
    }
}
