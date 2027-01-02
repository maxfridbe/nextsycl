//! The texture decoder's voxels baked onto the final mesh: each texel's surface point (snapped to the decoded surface,
//! as the reference snaps to its BVH) samples the voxel attributes trilinearly - flex_gemm's grid_sample_3d: voxel c
//! centred at c + 0.5 in grid units g = (p + 0.5) res, the eight cells around g weighted 1 - |g - c - 0.5| per axis,
//! missing ones left out and the rest renormalized - into a base colour texture and a metallic-roughness one
//! (glTF's packing: roughness in G, metallic in B).

use nextsycl_model3d::mesh::tools::closest::Closest;
use nextsycl_model3d::mesh::{add, cross, dot, normalize, scale, sub, Material, Mesh, Texture};

use crate::colour::{match_pictures, Matched};
use crate::detail::lay_pictures;
use crate::pixal::{Camera, Pic};
use crate::sparse::CoordMap;
use crate::unseen::fill_unseen;

/// Voxel attributes at a resolution: base colour (3), metallic, roughness, alpha - in [0, 1]
pub struct Voxels {
    map: CoordMap,
    attrs: Vec<f32>,
    pub res: usize,
}

pub const ATTRS: usize = 6;

impl Voxels {
    pub fn new(coords: &[[i32; 3]], attrs: Vec<f32>, res: usize) -> Voxels {
        Voxels { map: CoordMap::new(coords), attrs, res }
    }

    /// The attributes at a point of [-0.5, 0.5]^3
    pub fn sample(&self, p: [f32; 3]) -> [f32; ATTRS] {
        let g = p.map(|v| (v + 0.5) * self.res as f32);
        let base = g.map(|v| (v - 0.5).floor() as i32);
        let mut out = [0f32; ATTRS];
        let mut wsum = 0f32;
        for i in 0..8 {
            let c = [base[0] + (i & 1), base[1] + ((i >> 1) & 1), base[2] + ((i >> 2) & 1)];
            if c.iter().any(|v| *v < 0 || *v >= self.res as i32) {
                continue;
            }
            let Some(row) = self.map.get(c) else { continue };
            let w = (0..3).map(|a| 1.0 - (g[a] - c[a] as f32 - 0.5).abs()).product::<f32>();
            wsum += w;
            for (o, v) in out.iter_mut().zip(&self.attrs[row as usize * ATTRS..(row as usize + 1) * ATTRS]) {
                *o += w * v;
            }
        }
        let k = 1.0 / wsum.max(1e-12);
        out.map(|v| v * k)
    }
}

/// The request's pictures and their cameras (none: nothing is taken from them), and what the bake takes from them: the
/// paints' colours, the fine detail
#[derive(Default)]
pub struct Pictures {
    pub views: Vec<(Pic, Camera)>,
    pub matching: bool,
    pub detail: bool,
}

/// The base colour and metallic-roughness textures of `mesh` (with an atlas) from the voxels, each texel's point
/// snapped onto the decoded mesh (before it was simplified: `near`, its closest-point tree) first. The texels are found as
/// `tools::uv::rasterize` finds them (texel centres inside a triangle in UV space; the barycentric surface point, the
/// triangle's normal), sampled on every thread, the colours matched to the pictures and their fine detail laid on as
/// `pictures` says, the empty ones grown from their neighbours.
pub fn bake(mesh: &Mesh, near: &Closest, vox: &Voxels, size: u32, push_voxels: f32, pictures: &Pictures) -> (Material, Option<Matched>, f32) {
    // the nearest point of the decoded surface, looked for from two voxels outside along the texel's normal: on a
    // thin shell the simplified surface sits between the two sheets, and the outer one is the one seen (`outward`: which
    // way along the normal is outside - a sheet wound inward, or the inner one of two that touch, pokes through the outer)
    let push = push_voxels / vox.res as f32;
    let s = size as usize;
    let mut texels = texels(mesh, size);
    let outside = outward(mesh, &mut texels, 1.5 / vox.res as f32);
    let texels = texels;
    let mut attrs = vec![[0f32; ATTRS]; texels.len()];
    crate::sparse::par_rows(&mut attrs, 1, |r0, chunk| {
        for (i, a) in chunk.iter_mut().enumerate() {
            let (_, p, n) = texels[r0 + i];
            let q = [p[0] + n[0] * push, p[1] + n[1] * push, p[2] + n[2] * push];
            *a = vox.sample(near.query(q).map_or(p, |(x, _, _)| x));
        }
    });
    let matched = if pictures.matching { match_pictures(mesh, &texels, &mut attrs, &pictures.views) } else { None };
    let mut laid = 0.0;
    if pictures.detail && !pictures.views.is_empty() {
        let pictured;
        (pictured, laid) = lay_pictures(mesh, &texels, &mut attrs, &pictures.views);
        fill_unseen(&texels, &outside, &pictured, &mut attrs);
    }
    // both textures' texels together (base colour RGBA, then metallic-roughness RGBA) and whether each is covered
    let mut cells = vec![Cell::default(); s * s];
    for ((t, _, _), a) in texels.iter().zip(&attrs) {
        cells[*t] = Cell { v: [a[0], a[1], a[2], 1.0, 0.0, a[4], a[3], 1.0], hit: true };
    }
    dilate(&mut cells, s, 8);
    let tex = |off: usize| {
        let mut t = Texture::new(size, size);
        for (px, c) in t.rgba.chunks_exact_mut(4).zip(&cells) {
            for (o, v) in px.iter_mut().zip(&c.v[off..off + 4]) {
                *o = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
        t
    };
    let m = Material { base_color: Some(tex(0)), metallic_roughness: Some(tex(4)), normal: None, base_color_factor: [1.0; 4], metallic: 1.0, roughness: 1.0, double_sided: false };
    (m, matched, laid)
}

/// A texel of both textures: base colour RGBA, metallic-roughness RGBA; covered (or grown into) yet
#[derive(Clone, Copy, Default)]
struct Cell {
    v: [f32; 8],
    hit: bool,
}

/// The ways the surface is looked at from outside: the axes' and the cube's corners'
const LOOKS: usize = 14;
/// A look's depths: this many pixels across the mesh
const LOOK_PX: usize = 1024;

/// The texels' normals turned to the side they are seen from: of the looks that see a texel (nothing more than `near`
/// before it, its surface no steeper than 60 degrees to the look) the one most straight on and with the least before it;
/// a texel no look sees keeps its own. (The two skins of a shell thinner than `near` are both seen from outside, so both
/// take the outer one's colour; an inner skin that some look sees in the open is seen best from there, and keeps its own.)
/// Which texels some look sees
fn outward(m: &Mesh, texels: &mut [Texel], near: f32) -> Vec<bool> {
    let looks: Vec<[f32; 3]> = (0..LOOKS).map(|i| {
        if i < 6 {
            let mut d = [0f32; 3];
            d[i / 2] = if i % 2 == 0 { 1.0 } else { -1.0 };
            d
        } else {
            normalize([0, 1, 2].map(|k| if ((i - 6) >> k) & 1 == 0 { 1.0 } else { -1.0 }))
        }
    }).collect();
    let maps: Vec<Look> = std::thread::scope(|sc| {
        let hs: Vec<_> = looks.iter().map(|d| sc.spawn(move || Look::new(m, *d))).collect();
        hs.into_iter().map(|h| h.join().expect("a look's thread panicked")).collect()
    });
    let mut turn = vec![0i8; texels.len()];
    let from = &*texels;
    crate::sparse::par_rows(&mut turn, 1, |r0, chunk| {
        for (o, (_, p, n)) in chunk.iter_mut().zip(&from[r0..]) {
            let mut best: Option<(f32, f32)> = None;
            for l in &maps {
                let along = dot(*n, l.d);
                if along.abs() <= 0.5 {
                    continue;
                }
                let before = l.before(*p, *n, along);
                if before < near {
                    let score = along.abs() - before.max(0.0) / near;
                    if best.is_none_or(|b| score > b.0) {
                        best = Some((score, along));
                    }
                }
            }
            *o = best.map_or(0, |b| if b.1 < 0.0 { -1 } else { 1 });
        }
    });
    for ((_, _, n), t) in texels.iter_mut().zip(&turn).filter(|(_, t)| **t < 0) {
        *n = scale(*n, *t as f32);
    }
    turn.iter().map(|t| *t != 0).collect()
}

/// The mesh seen from far away along -d: how far out along d its outermost surface is, at each pixel
struct Look {
    d: [f32; 3],
    u: [f32; 3],
    v: [f32; 3],
    lo: [f32; 2],
    px: f32,
    top: Vec<f32>,
}

impl Look {
    fn new(m: &Mesh, d: [f32; 3]) -> Look {
        let u = normalize(cross(if d[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }, d));
        let v = cross(d, u);
        let at: Vec<[f32; 3]> = m.positions.iter().map(|p| [dot(*p, u), dot(*p, v), dot(*p, d)]).collect();
        let (mut lo, mut hi) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for p in &at {
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let px = ((hi[0] - lo[0]).max(hi[1] - lo[1]) / (LOOK_PX - 1) as f32).max(1e-9);
        let mut top = vec![f32::NEG_INFINITY; LOOK_PX * LOOK_PX];
        for t in m.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| { let p = at[t[k] as usize]; [(p[0] - lo[0]) / px, (p[1] - lo[1]) / px, p[2]] });
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            if area.abs() < 1e-9 {
                continue;
            }
            let span = |k: usize| ((a[k].min(b[k]).min(c[k]) - 0.5).ceil().max(0.0) as usize, ((a[k].max(b[k]).max(c[k]) - 0.5).floor() + 1.0).clamp(0.0, LOOK_PX as f32) as usize);
            let ((x0, x1), (y0, y1)) = (span(0), span(1));
            for y in y0..y1 {
                for x in x0..x1 {
                    let q = [x as f32 + 0.5, y as f32 + 0.5];
                    let w = |i: [f32; 3], j: [f32; 3]| ((j[0] - i[0]) * (q[1] - i[1]) - (q[0] - i[0]) * (j[1] - i[1])) / area;
                    let (wa, wb, wc) = (w(b, c), w(c, a), w(a, b));
                    if wa >= 0.0 && wb >= 0.0 && wc >= 0.0 {
                        let h = wa * a[2] + wb * b[2] + wc * c[2];
                        let o = &mut top[y * LOOK_PX + x];
                        *o = o.max(h);
                    }
                }
            }
        }
        Look { d, u, v, lo, px, top }
    }

    /// How much lies before a surface point of normal `n` (`along`: n . d): the outermost surface's distance beyond the
    /// point's own plane at the middle of its pixel
    fn before(&self, p: [f32; 3], n: [f32; 3], along: f32) -> f32 {
        let (a, b) = (dot(p, self.u) - self.lo[0], dot(p, self.v) - self.lo[1]);
        let (x, y) = (((a / self.px) as usize).min(LOOK_PX - 1), ((b / self.px) as usize).min(LOOK_PX - 1));
        let (da, db) = ((x as f32 + 0.5) * self.px - a, (y as f32 + 0.5) * self.px - b);
        let own = dot(p, self.d) - (dot(n, self.u) * da + dot(n, self.v) * db) / along;
        self.top[y * LOOK_PX + x] - own
    }
}

/// A covered texel: its index, the surface point and its triangle's normal (not the corners' mean: where two skins share
/// corners theirs cancel out)
pub type Texel = (usize, [f32; 3], [f32; 3]);

/// Every texel a triangle covers (its centre inside, in UV space): (texel index, surface point, normal), the
/// triangles in order (a later one's texel after an earlier one's), found on every thread
fn texels(m: &Mesh, size: u32) -> Vec<Texel> {
    let nt = m.indices.len() / 3;
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get()).min(32);
    let per = nt.div_ceil(threads).max(4096);
    let parts: Vec<Vec<Texel>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..nt).step_by(per).map(|t0| sc.spawn(move || texels_of(m, size, t0, (t0 + per).min(nt)))).collect();
        hs.into_iter().map(|h| h.join().expect("a texel thread panicked")).collect()
    });
    parts.concat()
}

/// `texels` of triangles t0 .. t1
fn texels_of(m: &Mesh, size: u32, t0: usize, t1: usize) -> Vec<Texel> {
    let s = size as usize;
    let mut out = Vec::new();
    for t in m.indices[t0 * 3..t1 * 3].chunks_exact(3) {
        let uv = [0, 1, 2].map(|k| {
            let u = m.uvs[t[k] as usize];
            [u[0] * size as f32, u[1] * size as f32]
        });
        let x0 = uv.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
        let x1 = (uv.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max).ceil() as usize).min(s);
        let y0 = uv.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
        let y1 = (uv.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil() as usize).min(s);
        let area = (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1]) - (uv[2][0] - uv[0][0]) * (uv[1][1] - uv[0][1]);
        if area.abs() < 1e-12 {
            continue;
        }
        let p = [0, 1, 2].map(|k| m.positions[t[k] as usize]);
        let fnrm = normalize(cross(sub(p[1], p[0]), sub(p[2], p[0])));
        for y in y0..y1 {
            for x in x0..x1 {
                let c = [x as f32 + 0.5, y as f32 + 0.5];
                let w = |a: [f32; 2], b: [f32; 2]| ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / area;
                let (b0, b1, b2) = (w(uv[1], uv[2]), w(uv[2], uv[0]), w(uv[0], uv[1]));
                if b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4 {
                    continue;
                }
                let pos = add(add(scale(p[0], b0), scale(p[1], b1)), scale(p[2], b2));
                out.push((y * s + x, pos, fnrm));
            }
        }
    }
    out
}

/// Empty texels next to filled ones take their mean, `passes` times (the seams' gutters); rows on every thread
fn dilate(cells: &mut [Cell], s: usize, passes: usize) {
    for _ in 0..passes {
        let prev = cells.to_vec();
        let threads = std::thread::available_parallelism().map_or(4, |t| t.get()).min(32);
        let rows = s.div_ceil(threads).max(1);
        let pass = |y0: usize, chunk: &mut [Cell]| {
            for (yy, row) in chunk.chunks_exact_mut(s).enumerate() {
                let y = y0 + yy;
                for (x, c) in row.iter_mut().enumerate() {
                    if c.hit {
                        continue;
                    }
                    let mut sum = [0f32; 8];
                    let mut n = 0.0;
                    for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                        let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                        if nx >= 0 && ny >= 0 && (nx as usize) < s && (ny as usize) < s {
                            let p = &prev[ny as usize * s + nx as usize];
                            if p.hit {
                                sum.iter_mut().zip(p.v).for_each(|(a, b)| *a += b);
                                n += 1.0;
                            }
                        }
                    }
                    if n > 0.0 {
                        *c = Cell { v: sum.map(|v| v / n), hit: true };
                    }
                }
            }
        };
        std::thread::scope(|sc| {
            for (i, chunk) in cells.chunks_mut(rows * s).enumerate() {
                let pass = &pass;
                sc.spawn(move || pass(i * rows, chunk));
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A square sheet at height `z`, half width `h`, wound to face up (or down)
    fn sheet(m: &mut Mesh, z: f32, h: f32, up: bool) {
        let b = m.positions.len() as u32;
        m.positions.extend([[-h, -h, z], [h, -h, z], [h, h, z], [-h, h, z]]);
        m.indices.extend(if up { [b, b + 1, b + 2, b, b + 2, b + 3] } else { [b, b + 2, b + 1, b, b + 3, b + 2] });
    }

    #[test]
    fn a_normal_is_turned_to_the_side_it_is_seen_from() {
        // a closed box's top of two skins a voxel apart (at res 1024), the inner one wound inward; far below it a floor; the
        // box's walls are the look from above only
        let v = 1.0 / 1024.0;
        let mut m = Mesh::default();
        sheet(&mut m, 0.2, 0.3, true);
        sheet(&mut m, 0.2 - v, 0.3, false);
        sheet(&mut m, -0.2, 0.3, false);
        let (up, down) = ([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]);
        let mut t: Vec<Texel> = vec![(0, [0.05, 0.02, 0.2], up), (1, [0.05, 0.02, 0.2 - v], down), (2, [0.05, 0.02, -0.2], down), (3, [0.05, 0.02, 0.2], down)];
        outward(&m, &mut t, 1.5 * v);
        // the outer skin is seen from above whichever way it is wound
        assert_eq!((t[0].2, t[3].2), (up, up));
        // the floor from below
        assert_eq!(t[2].2, down);
        // (the inner skin is in the open here - the box has no walls - and is seen best from its own side)
        assert_eq!(t[1].2, down);
        // with the floor right under it nothing sees it from inside: it takes the outer skin's side
        let mut m = Mesh::default();
        sheet(&mut m, 0.2, 0.3, true);
        sheet(&mut m, 0.2 - v, 0.3, false);
        sheet(&mut m, 0.1, 0.3, false);
        let mut t: Vec<Texel> = vec![(0, [0.05, 0.02, 0.2 - v], down), (1, [0.05, 0.02, 0.2], up)];
        outward(&m, &mut t, 1.5 * v);
        assert_eq!((t[0].2, t[1].2), (up, up));
    }

    #[test]
    fn trilinear_samples_renormalize_over_present_voxels() {
        // two voxels along x at res 4: colours 0 and 1 in the first channel
        let coords = vec![[1, 1, 1], [2, 1, 1]];
        let mut attrs = vec![0f32; 2 * ATTRS];
        attrs[ATTRS] = 1.0;
        let v = Voxels::new(&coords, attrs, 4);
        let centre = |c: [i32; 3]| c.map(|x| (x as f32 + 0.5) / 4.0 - 0.5);
        // at a voxel's centre: its own value
        assert!((v.sample(centre([1, 1, 1]))[0] - 0.0).abs() < 1e-6);
        assert!((v.sample(centre([2, 1, 1]))[0] - 1.0).abs() < 1e-6);
        // half way: the mean, though the other six corners are empty (renormalized, not darkened)
        let mid = [(centre([1, 1, 1])[0] + centre([2, 1, 1])[0]) / 2.0, centre([1, 1, 1])[1] + 0.05, centre([1, 1, 1])[2]];
        assert!((v.sample(mid)[0] - 0.5).abs() < 1e-5, "{}", v.sample(mid)[0]);
        // far from every voxel: zero
        assert_eq!(v.sample([0.45, 0.45, 0.45])[0], 0.0);
    }
}
