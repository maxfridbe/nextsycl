//! The pictures' fine detail laid onto the surface (Pixal3D, `--opt-raw-detail` leaves the model's own). The texture flow
//! draws on a grid of a few voxels what the pictures show to the pixel: a face came out blurred, an emblem in pieces, brick
//! as stripes. The mesh follows the pictures closely, and the cameras say where each texel is in each of them, so a texel a
//! picture shows plainly takes what the picture has there.
//!
//! Plainly: nothing before it, and nothing standing out before it close by (the outlines do not agree to the pixel, and a
//! railing would be printed on the wall behind), seen well from the front, a little inside the object's outline. Where two
//! pictures show it the plainer one has nearly all the say; towards the edge of what they show the model's own takes over.
//!
//! The light stays the model's, and only the light (its tint too, and brown hair went the grey the model had it): a picture's
//! shade is no part of the surface, and the next picture's would meet it in a seam. What the two differ by in the broad, around a place, is taken off - paint by paint, the white against the white and
//! the blue against the blue: a flower the model painted beside where the picture has it is no light (taken for it, it lay
//! about the picture's as a haze).

use nextsycl_model3d::mesh::Mesh;

use crate::bake::{Texel, ATTRS};
use crate::colour::{bell, depths, dist2, feature, oklab, paints, picture_at, srgb, BEHIND};
use crate::pixal::{Camera, Pic};
use crate::sparse::par_rows;

/// The pictures are read at this size
const PX: usize = 1024;
/// The light is compared on a grid of cells this wide, pixels, over this many of them around (a Gaussian's sigma)
const CELL: usize = 8;
const AROUND: f32 = 2.5;
/// How near a colour is to a paint to be it (chroma over lightness, and a third of the lightness: a Gaussian's sigma)
const SAME: f32 = 0.06;
/// How near something may stand out before a texel, pixels, and by how much (the mesh is one unit): up to the first it takes
/// all the same, from the second on nothing (a nose stands a fiftieth out of a standing figure's cheek; cut off sharply, the
/// cheek beside it kept a patch of the model's own)
const BESIDE: usize = 8;
const OUT: [f32; 2] = [0.02, 0.04];
/// Seen flatter than the first (the cosine to the look) a texel takes nothing, straighter than the second all
const LOOK: [f32; 2] = [0.35, 0.75];
/// The same from the outline inwards, pixels
const INSIDE: [f32; 2] = [4.0, 20.0];

/// Cells a side
const CELLS: usize = PX / CELL;

/// What the model's light and the picture's differ by, for each of the picture's paints in each cell
struct Light {
    paints: Vec<[f32; 3]>,
    /// [cells][paints]: the model's lightness less the picture's, and how sure that is (0 .. 1)
    less: Vec<[f32; 2]>,
}

impl Light {
    /// `made` and `shown` where there are both, by pixel
    fn new(made: &[Option<[f32; 3]>], shown: &[[f32; 3]]) -> Light {
        // (every other pixel each way is plenty)
        let picked: Vec<usize> = (0..PX * PX).filter(|i| made[*i].is_some() && (i % PX).is_multiple_of(2) && (i / PX).is_multiple_of(2)).collect();
        let (paints, _) = paints(&picked.iter().map(|i| feature(shown[*i])).collect::<Vec<_>>());
        let n = paints.len();
        // of each paint in each cell: how much the model has of it and the sum of its lightness, the picture's after
        let mut sums = vec![[0f32; 4]; CELLS * CELLS * n];
        for &i in &picked {
            let at = (i / PX / CELL * CELLS + i % PX / CELL) * n;
            for (c, o) in [(made[i].unwrap_or_default(), 0), (shown[i], 2)] {
                let f = feature(c);
                for (s, p) in sums[at..at + n].iter_mut().zip(&paints) {
                    let w = bell(dist2(f, *p), SAME);
                    if w > 1e-3 {
                        s[o] += w;
                        s[o + 1] += w * c[0];
                    }
                }
            }
        }
        let reach = (3.0 * AROUND).ceil() as i32;
        let near: Vec<f32> = (-reach..=reach).map(|d| bell((d * d) as f32, AROUND)).collect();
        for step in [1, CELLS] {
            let src = sums.clone();
            par_rows(&mut sums, n, |r0, out| {
                for (k, row) in out.chunks_exact_mut(n).enumerate() {
                    let c = r0 + k;
                    let along = (if step == 1 { c % CELLS } else { c / CELLS }) as i32;
                    row.fill([0.0; 4]);
                    for (w, d) in near.iter().zip(-reach..) {
                        if (0..CELLS as i32).contains(&(along + d)) {
                            let from = (c as i32 + d * step as i32) as usize * n;
                            for (o, v) in row.iter_mut().zip(&src[from..from + n]) {
                                (0..4).for_each(|q| o[q] += w * v[q]);
                            }
                        }
                    }
                }
            });
        }
        let less = sums.iter().map(|s| {
            let both = s[0].min(s[2]);
            if both <= 1e-3 { [0.0; 2] } else { [s[1] / s[0] - s[3] / s[2], both / (both + 4.0)] }
        }).collect();
        Light { paints, less }
    }

    /// The picture's colour `c` at a pixel in the model's light: its lightness moved, its hue and saturation as they are
    fn on(&self, q: [f32; 2], c: [f32; 3]) -> [f32; 3] {
        let n = self.paints.len();
        let g = q.map(|v| (v / CELL as f32 - 0.5).clamp(0.0, (CELLS - 1) as f32));
        let (x0, y0) = (g[0] as usize, g[1] as usize);
        let (x1, y1) = ((x0 + 1).min(CELLS - 1), (y0 + 1).min(CELLS - 1));
        let (fx, fy) = (g[0] - x0 as f32, g[1] - y0 as f32);
        let f = feature(c);
        let (mut sum, mut w) = (0f32, 0.05f32);
        for (j, p) in self.paints.iter().enumerate() {
            let k = bell(dist2(f, *p), SAME);
            if k < 1e-3 {
                continue;
            }
            for (x, y, a) in [(x0, y0, (1.0 - fx) * (1.0 - fy)), (x1, y0, fx * (1.0 - fy)), (x0, y1, (1.0 - fx) * fy), (x1, y1, fx * fy)] {
                let l = &self.less[(y * CELLS + x) * n + j];
                let t = k * a * l[1];
                w += t;
                sum += t * l[0];
            }
        }
        let to = (c[0] + sum / w).max(0.0);
        c.map(|v| v * to / c[0].max(0.02))
    }
}

/// How far each pixel is from the nearest one not in `a` (chamfer 1, 1.4; beyond the frame is not in it)
fn inwards(a: &[bool]) -> Vec<f32> {
    let mut d: Vec<f32> = a.iter().map(|v| if *v { f32::MAX } else { 0.0 }).collect();
    let n = PX as i32;
    let mut pass = |order: &mut dyn Iterator<Item = i32>, near: [(i32, i32, f32); 4]| {
        for i in order {
            let (x, y) = (i % n, i / n);
            for (dx, dy, c) in near {
                let (u, v) = (x + dx, y + dy);
                let o = if u < 0 || v < 0 || u >= n || v >= n { 0.0 } else { d[(v * n + u) as usize] };
                if o + c < d[i as usize] {
                    d[i as usize] = o + c;
                }
            }
        }
    };
    pass(&mut (0..n * n), [(-1, 0, 1.0), (0, -1, 1.0), (-1, -1, 1.4), (1, -1, 1.4)]);
    pass(&mut (0..n * n).rev(), [(1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.4), (-1, 1, 1.4)]);
    d
}

/// The nearest depth within BESIDE pixels (a square)
fn beside(depth: &[f32]) -> Vec<f32> {
    let along = |a: &[f32]| -> Vec<f32> {
        // (turned as it goes: twice is both ways)
        let mut out = vec![0f32; PX * PX];
        par_rows(&mut out, PX, |r0, rows| {
            for (k, row) in rows.chunks_exact_mut(PX).enumerate() {
                let c = r0 + k;
                for (y, o) in row.iter_mut().enumerate() {
                    *o = (c.saturating_sub(BESIDE)..(c + BESIDE + 1).min(PX)).map(|x| a[y * PX + x]).fold(f32::INFINITY, f32::min);
                }
            }
        });
        out
    };
    along(&along(depth))
}

fn ramp(v: f32, [lo, hi]: [f32; 2]) -> f32 {
    ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
}

/// The texels' colours (`attrs`' first three) with the pictures' detail where they show it plainly; each texel's lightness
/// in the picture that shows it straightest, however flat it is seen (None: none shows it), and how much of the surface took
/// the detail
pub fn lay_pictures(m: &Mesh, texels: &[Texel], attrs: &mut [[f32; ATTRS]], views: &[(Pic, Camera)]) -> (Vec<Option<f32>>, f32) {
    let n = texels.len();
    let mut own = vec![[0f32; 3]; n];
    {
        let attrs = &*attrs;
        par_rows(&mut own, 1, |r0, c| c.iter_mut().enumerate().for_each(|(i, o)| *o = oklab([attrs[r0 + i][0], attrs[r0 + i][1], attrs[r0 + i][2]])));
    }
    // each texel's sum of what the pictures have for it, its weight, and the plainest look's
    let mut got = vec![[0f32; 5]; n];
    // the straightest look at each (its cosine) and the lightness there
    let mut looked = vec![[0f32; 2]; n];
    for (pic, cam) in views {
        let (rgb, solid) = picture_at(pic, PX);
        let lab: Vec<[f32; 3]> = rgb.iter().map(|c| oklab(*c)).collect();
        let depth = depths(m, cam, PX);
        let nearest = beside(&depth);
        let to = [cam.azimuth.sin(), 0.0, cam.azimuth.cos()];
        // where each texel is: its pixel, how straight it is seen (0: not seen)
        let mut at = vec![([0f32; 2], 0f32, 0f32); n];
        par_rows(&mut at, 1, |r0, chunk| {
            for (i, o) in chunk.iter_mut().enumerate() {
                let (_, p, nn) = &texels[r0 + i];
                let (q, z) = cam.pixel(*p, PX);
                if (0.0..PX as f32).contains(&q[0]) && (0.0..PX as f32).contains(&q[1]) && z < depth[q[1] as usize * PX + q[0] as usize] + BEHIND {
                    *o = (q, (nn[0] * to[0] + nn[2] * to[2]).abs(), z);
                }
            }
        });
        // the model's own colours as this camera has them
        let mut made = vec![[0f32; 4]; PX * PX];
        for ((q, face, _), c) in at.iter().zip(&own) {
            if *face > 0.0 {
                let o = &mut made[q[1] as usize * PX + q[0] as usize];
                (0..3).for_each(|k| o[k] += c[k]);
                o[3] += 1.0;
            }
        }
        let made: Vec<Option<[f32; 3]>> = made.iter().zip(&solid).map(|(c, s)| (*s && c[3] > 0.0).then(|| [c[0], c[1], c[2]].map(|v| v / c[3]))).collect();
        let light = Light::new(&made, &lab);
        let inside = inwards(&solid.iter().zip(&depth).map(|(s, d)| *s && d.is_finite()).collect::<Vec<_>>());
        par_rows(&mut looked, 1, |r0, chunk| {
            for (i, o) in chunk.iter_mut().enumerate() {
                let (q, face, _) = at[r0 + i];
                let k = q[1] as usize * PX + q[0] as usize;
                if face > o[0].max(0.15) && inside[k] > INSIDE[0] {
                    *o = [face, lab[k][0]];
                }
            }
        });
        let focal = (16.0 / (cam.fov / 2.0).tan()) * PX as f32 / 32.0;
        par_rows(&mut got, 1, |r0, chunk| {
            for (i, g) in chunk.iter_mut().enumerate() {
                let (q, face, z) = at[r0 + i];
                let k = q[1] as usize * PX + q[0] as usize;
                let straight = ramp(face, LOOK);
                let mut w = straight * straight * ramp(inside[k], INSIDE);
                // (a slope is before itself by as much as it runs over those pixels)
                let slope = BESIDE as f32 * 1.5 * z / focal * (1.0 - face * face).max(0.0).sqrt() / face.max(0.1);
                w *= 1.0 - ramp(z - nearest[k] - slope, OUT);
                if w <= 0.0 {
                    continue;
                }
                let (x, y) = (q[0] - 0.5, q[1] - 0.5);
                let (x0, y0) = (x.floor().max(0.0) as usize, y.floor().max(0.0) as usize);
                let (x1, y1) = ((x0 + 1).min(PX - 1), (y0 + 1).min(PX - 1));
                let (fx, fy) = ((x - x0 as f32).clamp(0.0, 1.0), (y - y0 as f32).clamp(0.0, 1.0));
                // (the plainer picture nearly alone: two that do not quite agree smear where they share)
                let say = w.powi(8);
                let shown = [0, 1, 2].map(|c| {
                    let row = |y: usize| lab[y * PX + x0][c] * (1.0 - fx) + lab[y * PX + x1][c] * fx;
                    row(y0) * (1.0 - fy) + row(y1) * fy
                });
                let lit = light.on(q, shown);
                (0..3).for_each(|c| g[c] += say * lit[c]);
                g[3] += say;
                g[4] = g[4].max(w);
            }
        });
    }
    par_rows(attrs, 1, |r0, chunk| {
        for (i, a) in chunk.iter_mut().enumerate() {
            let (g, c) = (&got[r0 + i], own[r0 + i]);
            if g[3] > 0.0 {
                let t = (g[4] / 0.25).min(1.0);
                a[..3].copy_from_slice(&srgb([0, 1, 2].map(|k| c[k] * (1.0 - t) + t * g[k] / g[3])));
            }
        }
    });
    (looked.iter().map(|l| (l[0] > 0.0).then_some(l[1])).collect(), got.iter().filter(|g| g[4] > 0.25).count() as f32 / n.max(1) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nextsycl_diffusion::Picture;

    /// A wall facing the front camera, 0.6 across at depth `z`, and its texels, `side` x `side`
    fn wall(m: &mut Mesh, t: &mut Vec<Texel>, x: [f32; 2], z: f32, side: usize) {
        let b = m.positions.len() as u32;
        m.positions.extend([[x[0], -0.3, z], [x[1], -0.3, z], [x[1], 0.3, z], [x[0], 0.3, z]]);
        m.indices.extend([b, b + 1, b + 2, b, b + 2, b + 3]);
        for i in 0..side * side {
            let f = |k: usize| (k as f32 + 0.5) / side as f32;
            t.push((t.len(), [x[0] + (x[1] - x[0]) * f(i % side), -0.3 + 0.6 * f(i / side), z], [0.0, 0.0, 1.0]));
        }
    }

    /// The front camera's picture: `c` at each pixel, all of it the object
    fn picture(c: impl Fn(usize, usize) -> [u8; 3]) -> Pic {
        let mut p = Picture::new(1024, 1024, 4);
        for (i, px) in p.data.chunks_exact_mut(4).enumerate() {
            px[..3].copy_from_slice(&c(i % 1024, i / 1024));
            px[3] = 255;
        }
        Pic::Rgba(p)
    }

    fn cam() -> Camera {
        Camera::new(20f64.to_radians())
    }

    /// The colours (Oklab) of the wall's texels away from its edges, each with its pixel
    fn middle(t: &[Texel], a: &[[f32; ATTRS]]) -> Vec<([f32; 2], [f32; 3])> {
        t.iter().zip(a).filter(|(t, _)| t.1[0].abs() < 0.2 && t.1[1].abs() < 0.2).map(|(t, x)| (cam().pixel(t.1, 1024).0, oklab([x[0], x[1], x[2]]))).collect()
    }

    fn mean(v: impl Iterator<Item = f32>) -> f32 {
        let (s, n) = v.fold((0f32, 0f32), |(s, n), x| (s + x, n + 1.0));
        s / n.max(1.0)
    }

    #[test]
    fn fine_marks_come_over_and_the_pictures_shade_does_not() {
        let (mut m, mut t) = (Mesh::default(), Vec::new());
        wall(&mut m, &mut t, [-0.3, 0.3], 0.3, 300);
        // a plain wall; the picture has thin near-black lines on it every 32 pixels, and lies in shade to the left
        let made = [0.75, 0.55, 0.45];
        let mut a: Vec<[f32; ATTRS]> = t.iter().map(|_| [made[0], made[1], made[2], 0.1, 0.6, 1.0]).collect();
        let shade = |x: usize| if x < 512 { 0.72 } else { 1.0 };
        let (_, part) = lay_pictures(&m, &t, &mut a, &[(picture(|x, _| if x % 32 < 6 { [20, 12, 10] } else { made.map(|v| (v * shade(x) * 255.0) as u8) }), cam())]);
        assert!(part > 0.7, "{part}");
        let v = middle(&t, &a);
        let plain = |l: f32, r: f32| mean(v.iter().filter(|(q, _)| (l..r).contains(&q[0]) && (12..=26).contains(&(q[0] as usize % 32))).map(|(_, c)| c[0]));
        let dark = mean(v.iter().filter(|(q, _)| (2..=3).contains(&(q[0] as usize % 32))).map(|(_, c)| c[0]));
        let (left, right, own) = (plain(0.0, 440.0), plain(580.0, 1024.0), oklab(made)[0]);
        assert!(right - dark > 0.3, "the lines did not come over: {right} {dark}");
        assert!((left - own).abs() < 0.03 && (right - own).abs() < 0.03, "the shade came along: {left} {right}, made {own}");
        assert!(a.iter().all(|x| x[3..] == [0.1, 0.6, 1.0]));
    }

    #[test]
    fn the_models_tint_does_not_come_with_its_light() {
        let (mut m, mut t) = (Mesh::default(), Vec::new());
        wall(&mut m, &mut t, [-0.3, 0.3], 0.3, 300);
        // hair: the model has it a light grey-brown, the picture a darker brown
        let mut a: Vec<[f32; ATTRS]> = t.iter().map(|_| [0.42, 0.38, 0.35, 0.0, 0.5, 1.0]).collect();
        let brown = [78.0 / 255.0, 50.0 / 255.0, 32.0 / 255.0];
        lay_pictures(&m, &t, &mut a, &[(picture(|_, _| [78, 50, 32]), cam())]);
        let paint = |c: [f32; 3]| [c[1] / c[0], c[2] / c[0]];
        let want = paint(oklab(brown));
        for (_, c) in middle(&t, &a) {
            let p = paint(c);
            assert!((p[0] - want[0]).abs() < 0.01 && (p[1] - want[1]).abs() < 0.01, "{p:?} for {want:?}");
        }
    }

    #[test]
    fn a_mark_painted_elsewhere_leaves_no_haze() {
        let (mut m, mut t) = (Mesh::default(), Vec::new());
        wall(&mut m, &mut t, [-0.3, 0.3], 0.3, 300);
        // white with a blue patch: the model's large and to the left, the picture's small and to the right
        let (white, blue) = ([0.9, 0.9, 0.88], [0.15, 0.25, 0.6]);
        let mut a: Vec<[f32; ATTRS]> = t.iter().map(|(_, p, _)| {
            let c = if (p[0] + 0.05).hypot(p[1]) < 0.06 { blue } else { white };
            [c[0], c[1], c[2], 0.0, 0.5, 1.0]
        }).collect();
        let to = cam().pixel([0.05, 0.0, 0.3], 1024).0;
        let in_patch = |x: f32, y: f32| (x - to[0]).hypot(y - to[1]) < 20.0;
        lay_pictures(&m, &t, &mut a, &[(picture(|x, y| (if in_patch(x as f32, y as f32) { blue } else { white }).map(|v| (v * 255.0) as u8)), cam())]);
        let chroma = |c: &[f32; 3]| c[1].hypot(c[2]);
        for (q, c) in middle(&t, &a) {
            let d = (q[0] - to[0]).hypot(q[1] - to[1]);
            if d > 23.0 {
                assert!(chroma(&c) < 0.03 && c[0] > 0.85, "a haze {d} pixels off: {c:?}");
            } else if d < 17.0 {
                assert!(chroma(&c) > 0.1, "the patch is not blue: {c:?}");
            }
        }
    }

    #[test]
    fn what_stands_before_a_wall_is_not_printed_on_it() {
        // a post before a wall; the picture has the post 6 pixels to the right of where the model has it, white on brown
        let (mut m, mut t) = (Mesh::default(), Vec::new());
        wall(&mut m, &mut t, [-0.3, 0.3], -0.1, 300);
        let behind = t.len();
        wall(&mut m, &mut t, [-0.02, 0.02], 0.2, 60);
        let mut a: Vec<[f32; ATTRS]> = (0..t.len()).map(|i| if i < behind { [0.4, 0.25, 0.15, 0.0, 0.5, 1.0] } else { [0.9, 0.9, 0.9, 0.0, 0.5, 1.0] }).collect();
        let (l, r) = (cam().pixel([-0.02, 0.0, 0.2], 1024).0[0] + 6.0, cam().pixel([0.02, 0.0, 0.2], 1024).0[0] + 6.0);
        lay_pictures(&m, &t, &mut a, &[(picture(|x, _| if (l..r).contains(&(x as f32)) { [230, 230, 230] } else { [102, 64, 38] }), cam())]);
        let worst = a[..behind].iter().zip(&t).filter(|(_, t)| t.1[1].abs() < 0.2).map(|(x, _)| x[2]).fold(0f32, f32::max);
        assert!(worst < 0.3, "white on the wall behind: {worst}");
    }

    #[test]
    fn what_stands_out_a_little_does_not_keep_the_picture_off_beside_it() {
        // a nose on a cheek: 0.015 out
        let (mut m, mut t) = (Mesh::default(), Vec::new());
        wall(&mut m, &mut t, [-0.3, 0.3], 0.2, 300);
        let n = t.len();
        wall(&mut m, &mut t, [-0.02, 0.02], 0.215, 60);
        let mut a = vec![[0.8, 0.45, 0.35, 0.0, 0.5, 1.0]; t.len()];
        lay_pictures(&m, &t, &mut a, &[(picture(|_, _| [214, 160, 130]), cam())]);
        let want = oklab([214.0 / 255.0, 160.0 / 255.0, 130.0 / 255.0]);
        for (x, (_, p, _)) in a[..n].iter().zip(&t).filter(|(_, t)| t.1[1].abs() < 0.2 && (0.023..0.1).contains(&t.1[0].abs())) {
            let c = oklab([x[0], x[1], x[2]]);
            assert!((c[1] / c[0] - want[1] / want[0]).abs() < 0.01, "the model's own at {p:?}: {c:?}");
        }
    }

    #[test]
    fn a_side_no_picture_shows_is_left_alone() {
        let (mut m, mut t) = (Mesh::default(), Vec::new());
        wall(&mut m, &mut t, [-0.3, 0.3], 0.3, 50);
        let n = t.len();
        // behind the wall, and edge on to the camera
        t.extend((0..100).map(|i| (n + i, [0.0, -0.2 + 0.004 * i as f32, 0.0], [0.0, 0.0, 1.0])));
        t.extend((0..100).map(|i| (n + 100 + i, [0.0, -0.2 + 0.004 * i as f32, 0.3], [1.0, 0.0, 0.0])));
        let mut a = vec![[0.5, 0.5, 0.5, 0.0, 0.5, 1.0]; t.len()];
        let was = a.clone();
        lay_pictures(&m, &t, &mut a, &[(picture(|x, y| if (x / 8 + y / 8) % 2 == 0 { [0, 0, 0] } else { [255, 255, 255] }), cam())]);
        assert!(a[n..] == was[n..] && a[..n] != was[..n]);
    }
}
