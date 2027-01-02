//! A fresh UV atlas and textures baked into it. `unwrap`: charts grown from the largest triangles while their
//! normals stay within ~60 degrees of the chart's, each projected flat onto its own plane and cut apart where it would
//! lie on itself there (a thin shell's two skins joined round an edge, a spiral) or too steeply (the far side of a
//! belly): `flatten`; swung onto their neighbours and packed by their outline
//! with a gutter (`pack`), the vertices split along the chart seams. `rasterize`: every
//! texel a triangle covers in UV space, its surface point and normal handed to a sampler (an engine's voxel colours,
//! a paint model's views); `bake`: the old surface's texture or colours carried onto the new atlas through the
//! closest point. Empty texels next to filled ones are grown into (the gutter), so filtering never reads black.

use super::closest::Closest;
use super::pack::{self, Map, Shared, Tri};
use crate::{add, cross, dot, length, normalize, scale, sub, Material, Mesh, Texture};

/// The triangles on each edge (its two vertices, the lower first)
type Edges = std::collections::HashMap<(u32, u32), Vec<usize>>;

fn edges(tris: &[[u32; 3]]) -> Edges {
    let mut by_edge = Edges::new();
    for (i, t) in tris.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            by_edge.entry((a.min(b), a.max(b))).or_default().push(i);
        }
    }
    by_edge
}

/// Charts by region growing: each triangle's chart index (`fn_`: the triangles' normals, twice their area long)
fn charts(tris: &[[u32; 3]], fn_: &[[f32; 3]], by_edge: &Edges, cos_limit: f32) -> (Vec<usize>, usize) {
    let mut order: Vec<usize> = (0..tris.len()).collect();
    order.sort_by(|&a, &b| length(fn_[b]).total_cmp(&length(fn_[a])));
    let mut chart = vec![usize::MAX; tris.len()];
    let mut n = 0;
    for seed in order {
        if chart[seed] != usize::MAX {
            continue;
        }
        let mut axis = fn_[seed];
        let mut stack = vec![seed];
        chart[seed] = n;
        while let Some(f) = stack.pop() {
            let t = tris[f];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                for &g in &by_edge[&(a.min(b), a.max(b))] {
                    if chart[g] != usize::MAX {
                        continue;
                    }
                    let gn = fn_[g];
                    if length(gn) == 0.0 || dot(normalize(gn), normalize(axis)) >= cos_limit {
                        chart[g] = n;
                        axis = add(axis, gn);
                        stack.push(g);
                    }
                }
            }
        }
        n += 1;
    }
    (chart, n)
}

/// Which way the surface round each triangle faces: the normals of the triangles some four rings about it, weighted by area
fn facing(tris: &[[u32; 3]], fn_: &[[f32; 3]], by_edge: &Edges) -> Vec<[f32; 3]> {
    let mut n = fn_.to_vec();
    for _ in 0..4 {
        n = tris.iter().enumerate().map(|(f, t)| {
            let mut sum = n[f];
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                for &g in by_edge[&(a.min(b), a.max(b))].iter().filter(|g| **g != f) {
                    sum = add(sum, n[g]);
                }
            }
            sum
        }).collect();
    }
    n
}

/// Two axes across the plane of normal `a`
fn plane(a: [f32; 3]) -> Basis {
    let n = normalize(a);
    let helper = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    let u = normalize(cross(helper, n));
    (u, cross(n, u))
}

/// A chart's projection: the two axes across its plane (its normal: their cross product)
type Basis = ([f32; 3], [f32; 3]);

/// A triangle on its chart's plane: each vertex's place there, then its height over it
type Flat = [[f64; 3]; 3];

/// Twice a flat triangle's signed area
fn area2(t: &Flat) -> f64 {
    (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])
}

/// A flat triangle's height at a place on the plane
fn height(t: &Flat, p: [f64; 2]) -> f64 {
    let a = area2(t);
    let w = |i: usize, j: usize| ((t[j][0] - t[i][0]) * (p[1] - t[i][1]) - (p[0] - t[i][0]) * (t[j][1] - t[i][1])) / a;
    w(1, 2) * t[0][2] + w(2, 0) * t[1][2] + w(0, 1) * t[2][2]
}

/// Whether two flat triangles (counter-clockwise) lie on each other (by more than a rim `eps` wide) with more than
/// `gap` between them somewhere there
fn clash(a: &Flat, b: &Flat, eps: f64, gap: f64) -> bool {
    // the cheap test first: an edge of one with the other wholly on its outer side
    let side = |p: &[f64; 3], q: &[f64; 3], v: [f64; 2]| {
        let d = [q[0] - p[0], q[1] - p[1]];
        (d[0] * (v[1] - p[1]) - d[1] * (v[0] - p[0])) / d[0].hypot(d[1]).max(1e-300)
    };
    let apart = |a: &Flat, b: &Flat| (0..3).any(|k| b.iter().all(|v| side(&a[k], &a[(k + 1) % 3], [v[0], v[1]]) <= eps));
    if apart(a, b) || apart(b, a) {
        return false;
    }
    // what of b is inside a (Sutherland-Hodgman): the heights differ most at a corner of it
    let mut poly: Vec<[f64; 2]> = b.iter().map(|v| [v[0], v[1]]).collect();
    for k in 0..3 {
        let (p, q) = (&a[k], &a[(k + 1) % 3]);
        let mut cut = Vec::with_capacity(poly.len() + 1);
        for i in 0..poly.len() {
            let (v, w) = (poly[i], poly[(i + 1) % poly.len()]);
            let (dv, dw) = (side(p, q, v), side(p, q, w));
            if dv >= 0.0 {
                cut.push(v);
            }
            if (dv >= 0.0) != (dw >= 0.0) {
                let t = dv / (dv - dw);
                cut.push([v[0] + t * (w[0] - v[0]), v[1] + t * (w[1] - v[1])]);
            }
        }
        poly = cut;
    }
    poly.iter().any(|v| (height(a, *v) - height(b, *v)).abs() > gap)
}

/// The flat triangles placed so far, by the cells of a grid their boxes touch
struct Placed {
    lo: [f64; 2],
    cell: f64,
    dims: [usize; 2],
    cells: Vec<Vec<u32>>,
    tris: Vec<Flat>,
}

impl Placed {
    /// For `n` triangles inside the box lo .. hi: about a cell a triangle
    fn new(lo: [f64; 2], hi: [f64; 2], n: usize) -> Placed {
        let e = [hi[0] - lo[0], hi[1] - lo[1]];
        let cell = (e[0] * e[1] / n as f64).sqrt().max(e[0].max(e[1]) / (4 * n) as f64).max(1e-12);
        let dims = e.map(|x| (x / cell) as usize + 1);
        Placed { lo, cell, dims, cells: vec![Vec::new(); dims[0] * dims[1]], tris: Vec::new() }
    }

    /// Adds `t` unless it clashes with one already placed
    fn add(&mut self, t: Flat, eps: f64, gap: f64) -> bool {
        let at = |c: usize, v: f64| (((v - self.lo[c]) / self.cell) as usize).min(self.dims[c] - 1);
        let span = |c: usize| (at(c, t.iter().map(|p| p[c]).fold(f64::INFINITY, f64::min)), at(c, t.iter().map(|p| p[c]).fold(f64::NEG_INFINITY, f64::max)));
        let ((x0, x1), (y0, y1)) = (span(0), span(1));
        let w = self.dims[0];
        let touched = move || (y0..=y1).flat_map(move |y| (x0..=x1).map(move |x| y * w + x));
        if touched().any(|c| self.cells[c].iter().any(|&o| clash(&self.tris[o as usize], &t, eps, gap))) {
            return false;
        }
        for c in touched() {
            self.cells[c].push(self.tris.len() as u32);
        }
        self.tris.push(t);
        true
    }
}

/// The charts made flat without lying on themselves. Normals within a chart's limit do not keep it from folding back
/// under itself: a thin shell wound the same way on both skins is one chart, and both skins' texels were the same ones
/// (the last written, a car's black inside, showing outside). Each chart is laid out triangle by triangle from its
/// largest outwards; what would turn over, or land on a triangle already there more than `gap` above or below it, is left
/// for a chart of its own, laid out the same way (`gap`, a texel's width: surfaces nearer than that can share one, and a
/// crumpled surface is not cut to shreds). So is what lies too steeply on the chart's plane (`cos_limit`): a chart grows by
/// its normal so far, which turns with it round a belly, and its far end came to lie nearly edge-on, a flower's rows a
/// texel each. Steep is where the surface about a triangle is too, not one wrinkle's side. Each triangle's chart and each
/// chart's projection; a chart that is flat already stays as it was.
#[allow(clippy::too_many_arguments)]
fn flatten(m: &Mesh, tris: &[[u32; 3]], fn_: &[[f32; 3]], by_edge: &Edges, mut chart: Vec<usize>, nc: usize, gap: f64, cos_limit: f32) -> (Vec<usize>, Vec<Basis>) {
    let about = facing(tris, fn_, by_edge);
    let leans = |n: [f32; 3], axis: [f32; 3]| dot(n, axis) < cos_limit * length(n) * length(axis);
    let mut of = vec![Vec::new(); nc];
    for (f, c) in chart.iter().enumerate() {
        of[*c].push(f);
    }
    let ext = m.positions.iter().flatten().fold(0f32, |a, v| a.max(v.abs())) as f64;
    let eps = ext * 1e-6;
    let mut basis = vec![([0f32; 3], [0f32; 3]); nc];
    // the triangle waits for a place / the search for the piece, then the layout's, that last came to it
    let mut waits = vec![true; tris.len()];
    let mut mark = vec![0u32; tris.len()];
    let mut round = 0u32;
    for (c, all) in of.iter().enumerate() {
        let mut first = true;
        for &start in all {
            while waits[start] {
                // the piece of the chart still waiting that `start` is in
                round += 1;
                mark[start] = round;
                let mut piece = vec![start];
                let mut i = 0;
                while i < piece.len() {
                    let t = tris[piece[i]];
                    for k in 0..3 {
                        let (a, b) = (t[k], t[(k + 1) % 3]);
                        for &g in &by_edge[&(a.min(b), a.max(b))] {
                            if chart[g] == c && waits[g] && mark[g] != round {
                                mark[g] = round;
                                piece.push(g);
                            }
                        }
                    }
                    i += 1;
                }
                let largest = |it: &mut dyn Iterator<Item = usize>| it.reduce(|a, b| if length(fn_[b]) > length(fn_[a]) { b } else { a });
                // summed in the triangles' order
                piece.sort_unstable();
                let mut axis = piece.iter().fold([0f32; 3], |a, &f| add(a, fn_[f]));
                let steep = |f: usize, axis: [f32; 3]| leans(fn_[f], axis) && leans(about[f], axis);
                let seed = largest(&mut piece.iter().copied().filter(|&f| dot(axis, fn_[f]) > 0.0 && !steep(f, axis))).unwrap_or_else(|| {
                    let f = largest(&mut piece.iter().copied()).unwrap_or(start);
                    axis = fn_[f];
                    f
                });
                let (u, v) = plane(axis);
                let up = cross(u, v);
                let flat = |f: usize| tris[f].map(|i| {
                    let p = m.positions[i as usize];
                    [dot(p, u) as f64, dot(p, v) as f64, dot(p, up) as f64]
                });
                let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
                for p in piece.iter().flat_map(|&f| flat(f)) {
                    for k in 0..2 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                let mut placed = Placed::new(lo, hi, piece.len());
                let id = if first { c } else { basis.len() };
                if first {
                    basis[c] = (u, v);
                } else {
                    basis.push((u, v));
                }
                first = false;
                round += 1;
                mark[seed] = round;
                let mut queue = std::collections::VecDeque::from([seed]);
                let mut mine = Vec::new();
                while let Some(f) = queue.pop_front() {
                    let t = flat(f);
                    let a = area2(&t);
                    // a triangle seen edge-on covers nothing; one turned over does not belong here, nor one on a steep side
                    if f != seed && (a < -eps * ext || steep(f, axis) || (a > 0.0 && !placed.add(t, eps, gap))) {
                        continue;
                    }
                    if f == seed {
                        placed.add(t, eps, gap);
                    }
                    waits[f] = false;
                    mine.push(f);
                    let t = tris[f];
                    for k in 0..3 {
                        let (a, b) = (t[k], t[(k + 1) % 3]);
                        for &g in &by_edge[&(a.min(b), a.max(b))] {
                            if chart[g] == c && waits[g] && mark[g] != round {
                                mark[g] = round;
                                queue.push_back(g);
                            }
                        }
                    }
                }
                for f in mine {
                    chart[f] = id;
                }
            }
        }
    }
    (chart, basis)
}

/// The mesh with a new atlas in `uvs` (vertices split at chart seams; normals and colours follow, the skin and the
/// animation too); `size` and `gutter` (texels) set the spacing between charts
pub fn unwrap(m: &Mesh, size: u32, gutter: u32) -> Mesh {
    let tris: Vec<[u32; 3]> = m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    let fn_: Vec<[f32; 3]> = tris.iter().map(|t| cross(sub(m.positions[t[1] as usize], m.positions[t[0] as usize]), sub(m.positions[t[2] as usize], m.positions[t[0] as usize]))).collect();
    let by_edge = edges(&tris);
    let (chart, nc) = charts(&tris, &fn_, &by_edge, 0.5);
    // each chart's plane: across its area-weighted normal; a texel's width for the atlas half full, about what the
    // packing below makes of it
    let texel = (fn_.iter().map(|n| length(*n) as f64 / 2.0).sum::<f64>() * 2.0).sqrt() / size.max(1) as f64;
    let (chart, basis) = flatten(m, &tris, &fn_, &by_edge, chart, nc, texel, 0.5);
    let nc = basis.len();
    // new vertices: one per (chart, old vertex)
    let mut out = Mesh { material: m.material.clone(), ..Default::default() };
    let mut key: std::collections::HashMap<(usize, u32), u32> = std::collections::HashMap::new();
    let mut flat: Vec<[f32; 2]> = Vec::new();
    let mut of_chart: Vec<usize> = Vec::new();
    let mut src: Vec<u32> = Vec::new();
    for (f, t) in tris.iter().enumerate() {
        let c = chart[f];
        for &v in t {
            let id = *key.entry((c, v)).or_insert_with(|| {
                let p = m.positions[v as usize];
                flat.push([dot(p, basis[c].0), dot(p, basis[c].1)]);
                of_chart.push(c);
                src.push(v);
                (flat.len() - 1) as u32
            });
            out.indices.push(id);
        }
    }
    out.positions = src.iter().map(|&v| m.positions[v as usize]).collect();
    if !m.normals.is_empty() {
        out.normals = src.iter().map(|&v| m.normals[v as usize]).collect();
    }
    if !m.colors.is_empty() {
        out.colors = src.iter().map(|&v| m.colors[v as usize]).collect();
    }
    if let Some(s) = &m.skin {
        out.skin = Some(crate::Skin { joints: s.joints.clone(), weights: src.iter().map(|&v| s.weights[v as usize]).collect(), motion: s.motion.clone() });
    }
    if let Some(a) = &m.animation {
        out.animation = Some(crate::Morph { fps: a.fps, frames: a.frames.iter().map(|f| src.iter().map(|&v| f[v as usize]).collect()).collect() });
    }
    // the charts as they lie on their planes, and the edges two of them share
    let at = |c: usize, v: u32| flat[key[&(c, v)] as usize].map(f64::from);
    let mut charts: Vec<Vec<Tri>> = vec![Vec::new(); nc];
    let mut shared = Vec::new();
    for (f, t) in tris.iter().enumerate() {
        charts[chart[f]].push(t.map(|v| at(chart[f], v)));
        for k in 0..3 {
            let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
            let on = &by_edge[&(a, b)];
            // an edge once, by its first triangle
            for (i, &x) in on.iter().enumerate().filter(|_| on[0] == f) {
                for (x, y) in on[i + 1..].iter().map(|&y| (chart[x], chart[y])).filter(|(x, y)| x != y) {
                    shared.push(Shared { charts: [x as u32, y as u32], ends: [[at(x, a), at(x, b)], [at(y, a), at(y, b)]] });
                }
            }
        }
    }
    let (group, to) = pack::join(&charts, &shared, 0.5);
    let mut joined: Vec<Vec<Tri>> = vec![Vec::new(); nc];
    for (c, t) in charts.iter().enumerate() {
        joined[group[c] as usize].extend(t.iter().map(|t| t.map(|p| pack::go(&to[c], p))));
    }
    let used: Vec<usize> = (0..nc).filter(|g| !joined[*g].is_empty()).collect();
    joined.retain(|t| !t.is_empty());
    let places = pack::pack(&joined, size.max(1) as usize, gutter as usize).unwrap_or_else(|| shelves(&joined, size, gutter));
    let mut place = vec![[[0f64; 3]; 2]; nc];
    for (g, m) in used.into_iter().zip(places) {
        place[g] = m;
    }
    out.uvs = flat.iter().enumerate().map(|(i, p)| {
        let c = of_chart[i];
        pack::go(&place[group[c] as usize], pack::go(&to[c], p.map(f64::from))).map(|x| x.clamp(0.0, 1.0) as f32)
    }).collect();
    // keep each triangle's UV winding the same as its 3D one (a mirrored chart reads its texture backwards)
    out
}

/// More charts than an outline each can be found a place for: their boxes, in shelves in a square grown until they fit
fn shelves(charts: &[Vec<Tri>], size: u32, gutter: u32) -> Vec<Map> {
    let boxes: Vec<([f64; 2], [f64; 2])> = charts.iter().map(|c| {
        let all = |k: usize| c.iter().flatten().map(move |p| p[k]);
        let lo = [0, 1].map(|k| all(k).fold(f64::INFINITY, f64::min));
        (lo, [0, 1].map(|k| (all(k).fold(f64::NEG_INFINITY, f64::max) - lo[k]).max(1e-9)))
    }).collect();
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| boxes[b].1[1].total_cmp(&boxes[a].1[1]));
    let mut side = boxes.iter().map(|(_, d)| d[0] * d[1]).sum::<f64>().sqrt() * 1.15;
    loop {
        let pad = side * gutter as f64 / size.max(1) as f64;
        let (mut x, mut y, mut row_h) = (pad, pad, 0f64);
        let mut at = vec![[[0f64; 3]; 2]; charts.len()];
        let mut fits = true;
        for &c in &order {
            let (lo, d) = boxes[c];
            if x + d[0] + pad > side {
                x = pad;
                y += row_h + pad;
                row_h = 0.0;
            }
            if x + d[0] + pad > side {
                fits = false; // a chart wider than the square
                break;
            }
            at[c] = [[1.0 / side, 0.0, (x - lo[0]) / side], [0.0, 1.0 / side, (y - lo[1]) / side]];
            x += d[0] + pad;
            row_h = row_h.max(d[1]);
        }
        if fits && y + row_h + pad <= side {
            return at;
        }
        side *= 1.05;
    }
}

/// A texel a triangle covers in UV space: its index in the texture (row-major, v down), the triangle, the
/// barycentric weights of its centre, and the surface point and normal there
#[derive(Clone, Copy, Debug)]
pub struct Texel {
    pub index: usize,
    pub tri: usize,
    pub bary: [f32; 3],
    pub pos: [f32; 3],
    pub normal: [f32; 3],
}

/// Every texel a triangle covers in UV space (sampled at the texel centre; a texel two triangles cover is listed
/// for each)
pub fn texels(m: &Mesh, size: u32) -> Vec<Texel> {
    let s = size as usize;
    let mut out = Vec::new();
    let tri_n = |t: &[u32]| normalize(cross(sub(m.positions[t[1] as usize], m.positions[t[0] as usize]), sub(m.positions[t[2] as usize], m.positions[t[0] as usize])));
    for (ti, t) in m.indices.chunks_exact(3).enumerate() {
        let uv = [0, 1, 2].map(|k| { let u = m.uvs[t[k] as usize]; [u[0] * size as f32, u[1] * size as f32] });
        let x0 = uv.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
        let x1 = (uv.iter().map(|p| p[0]).fold(f32::NEG_INFINITY, f32::max).ceil() as usize).min(s);
        let y0 = uv.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min).floor().max(0.0) as usize;
        let y1 = (uv.iter().map(|p| p[1]).fold(f32::NEG_INFINITY, f32::max).ceil() as usize).min(s);
        let area = (uv[1][0] - uv[0][0]) * (uv[2][1] - uv[0][1]) - (uv[2][0] - uv[0][0]) * (uv[1][1] - uv[0][1]);
        if area.abs() < 1e-12 {
            continue;
        }
        let fnrm = tri_n(t);
        for y in y0..y1 {
            for x in x0..x1 {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                let w = |a: [f32; 2], b: [f32; 2]| ((b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])) / area;
                let (b0, b1, b2) = (w(uv[1], uv[2]), w(uv[2], uv[0]), w(uv[0], uv[1]));
                if b0 < -1e-4 || b1 < -1e-4 || b2 < -1e-4 {
                    continue;
                }
                let pos = add(add(scale(m.positions[t[0] as usize], b0), scale(m.positions[t[1] as usize], b1)), scale(m.positions[t[2] as usize], b2));
                let nrm = if m.normals.is_empty() { fnrm } else {
                    normalize(add(add(scale(m.normals[t[0] as usize], b0), scale(m.normals[t[1] as usize], b1)), scale(m.normals[t[2] as usize], b2)))
                };
                out.push(Texel { index: y * s + x, tri: ti, bary: [b0, b1, b2], pos, normal: nrm });
            }
        }
    }
    out
}

/// Every texel a triangle covers in UV space (sampled at the texel centre), with the surface point and normal
/// there, handed to `sample` (on up to 16 threads); the texture it fills (texels no triangle covers grown from their
/// neighbours)
pub fn rasterize(m: &Mesh, size: u32, sample: impl Fn([f32; 3], [f32; 3]) -> [f32; 4] + Sync) -> Texture {
    let s = size as usize;
    let mut acc = vec![[0f32; 4]; s * s];
    let mut hit = vec![false; s * s];
    let on = texels(m, size);
    let mut got = vec![[0f32; 4]; on.len()];
    let each = on.len().div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get()).min(16)).max(1);
    std::thread::scope(|scope| {
        for (t, g) in on.chunks(each).zip(got.chunks_mut(each)) {
            let sample = &sample;
            scope.spawn(move || t.iter().zip(g).for_each(|(t, g)| *g = sample(t.pos, t.normal)));
        }
    });
    for (t, c) in on.iter().zip(got) {
        acc[t.index] = c;
        hit[t.index] = true;
    }
    grow(&mut acc, &mut hit, s, 8);
    let mut t = Texture::new(size, size);
    for (px, c) in t.rgba.chunks_exact_mut(4).zip(&acc) {
        for (o, v) in px.iter_mut().zip(c) {
            *o = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }
    t
}

/// Empty texels (of an s x s texture) next to filled ones take their mean, `passes` times: a texture's gutter
pub fn grow(acc: &mut [[f32; 4]], hit: &mut [bool], s: usize, passes: usize) {
    for _ in 0..passes {
        let (prev, was) = (acc.to_vec(), hit.to_vec());
        for y in 0..s {
            for x in 0..s {
                if was[y * s + x] {
                    continue;
                }
                let mut sum = [0f32; 4];
                let mut n = 0.0;
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx >= 0 && ny >= 0 && (nx as usize) < s && (ny as usize) < s && was[ny as usize * s + nx as usize] {
                        let c = prev[ny as usize * s + nx as usize];
                        for k in 0..4 {
                            sum[k] += c[k];
                        }
                        n += 1.0;
                    }
                }
                if n > 0.0 {
                    acc[y * s + x] = sum.map(|v| v / n);
                    hit[y * s + x] = true;
                }
            }
        }
    }
}

/// `target` (with an atlas) textured from `source`: its base colour texture through its UVs, else its vertex
/// colours, at the closest point of the source surface; metallic-roughness too when the source has it
pub fn bake(target: &Mesh, source: &Mesh, size: u32) -> Result<Material, String> {
    if target.uvs.len() != target.positions.len() {
        return Err("the target has no atlas (unwrap it first)".into());
    }
    let near = Closest::new(&source.positions, &source.indices);
    let src_mat = source.material.clone().unwrap_or_default();
    let lerp_uv = |t: [u32; 3], bc: [f32; 3]| -> [f32; 2] {
        let mut u = [0f32; 2];
        for k in 0..3 {
            let s = source.uvs[t[k] as usize];
            u[0] += bc[k] * s[0];
            u[1] += bc[k] * s[1];
        }
        u
    };
    let has_uv = source.uvs.len() == source.positions.len();
    let color = |p: [f32; 3]| -> [f32; 4] {
        let Some((_, ti, bc)) = near.query(p) else { return [1.0; 4] };
        let t = near.triangle(ti);
        match (&src_mat.base_color, has_uv) {
            (Some(tex), true) => {
                let c = tex.sample(lerp_uv(t, bc)[0], lerp_uv(t, bc)[1]);
                [0, 1, 2, 3].map(|k| c[k] * src_mat.base_color_factor[k])
            }
            _ if !source.colors.is_empty() => {
                let mut c = [0f32; 4];
                for k in 0..3 {
                    for (ch, x) in c.iter_mut().enumerate() {
                        *x += bc[k] * source.colors[t[k] as usize][ch];
                    }
                }
                c
            }
            _ => src_mat.base_color_factor,
        }
    };
    let base = rasterize(target, size, |p, _| color(p));
    let mr = match (&src_mat.metallic_roughness, has_uv) {
        (Some(tex), true) => Some(rasterize(target, size, |p, _| {
            near.query(p).map_or([0.0, 1.0, 0.0, 1.0], |(_, ti, bc)| { let u = lerp_uv(near.triangle(ti), bc); tex.sample(u[0], u[1]) })
        })),
        _ => None,
    };
    Ok(Material { base_color: Some(base), metallic_roughness: mr, normal: None, base_color_factor: [1.0; 4], metallic: src_mat.metallic, roughness: src_mat.roughness,
                  double_sided: src_mat.double_sided })
}

#[cfg(test)]
mod tests {
    use super::super::testing::sphere;
    use super::*;

    #[test]
    fn an_atlas_covers_every_triangle_without_overlap() {
        let mut m = sphere(24, 48);
        m.compute_normals();
        let u = unwrap(&m, 512, 2);
        assert_eq!(u.triangles(), m.triangles());
        assert!(u.uvs.iter().all(|t| (0.0..=1.0).contains(&t[0]) && (0.0..=1.0).contains(&t[1])));
        assert_eq!(clashes(&u, 512), 0, "charts overlap in the atlas");
    }

    /// The texels well inside two triangles at once
    fn clashes(u: &Mesh, s: usize) -> usize {
        let mut owner = vec![false; s * s];
        texels(u, s as u32).iter().filter(|t| t.bary.iter().all(|b| *b > 0.01)).filter(|t| std::mem::replace(&mut owner[t.index], true)).count()
    }

    /// A 9 x 9 sheet over the unit square whose height is `z`(x), its edge x = 0 the vertices of `m` at x = 0 when it
    /// has any, wound to face up
    fn sheet(m: &mut Mesh, z: impl Fn(f32) -> f32) {
        let n = 9u32;
        let (had, base) = (!m.positions.is_empty(), m.positions.len() as u32);
        for j in 0..n {
            for i in 0..n {
                let x = i as f32 / (n - 1) as f32;
                m.positions.push([x, j as f32 / (n - 1) as f32, z(x)]);
            }
        }
        let at = |i: u32, j: u32| if had && i == 0 { j * n } else { base + j * n + i };
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                m.indices.extend([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
    }

    #[test]
    fn a_shells_two_skins_get_their_own_texels() {
        // two skins joined along x = 0 and wound the same way: their normals are 11 degrees apart (one chart by the
        // limit), and on its plane the lower one lies under the upper one
        let mut m = Mesh::default();
        sheet(&mut m, |_| 0.0);
        sheet(&mut m, |x| -0.2 * x);
        let tris: Vec<[u32; 3]> = m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let fn_: Vec<[f32; 3]> = tris.iter().map(|t| cross(sub(m.positions[t[1] as usize], m.positions[t[0] as usize]), sub(m.positions[t[2] as usize], m.positions[t[0] as usize]))).collect();
        let e = edges(&tris);
        let (chart, nc) = charts(&tris, &fn_, &e, 0.5);
        assert_eq!(nc, 1, "the case needs both skins in one chart");
        let (chart, basis) = flatten(&m, &tris, &fn_, &e, chart, nc, 0.01, 0.5);
        // whole skins, not a patchwork of both
        assert_eq!(basis.len(), 2);
        assert!(chart[..128].iter().all(|c| *c == chart[0]) && chart[128..].iter().all(|c| *c != chart[0]));
        let u = unwrap(&m, 256, 2);
        assert_eq!(u.triangles(), m.triangles());
        assert_eq!(clashes(&u, 256), 0);
        // the upper skin white, the lower one black: the upper one's texels are all white
        let tex = rasterize(&u, 256, |p, _| if p[2] > -1e-4 { [1.0; 4] } else { [0.0, 0.0, 0.0, 1.0] });
        for t in texels(&u, 256).iter().filter(|t| t.pos[2] > -1e-4 && t.pos[0] > 0.02) {
            assert_eq!(tex.rgba[t.index * 4], 255, "{:?}", t.pos);
        }
    }

    /// A wall `across` x `up` quads big, its vertices where `at` puts column i and row j
    fn wall(across: u32, up: u32, at: impl Fn(u32, u32) -> [f32; 3]) -> Mesh {
        let mut m = Mesh::default();
        for j in 0..=up {
            m.positions.extend((0..=across).map(|i| at(i, j)));
        }
        let v = |i: u32, j: u32| j * (across + 1) + i;
        for j in 0..up {
            for i in 0..across {
                m.indices.extend([v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j), v(i + 1, j + 1), v(i, j + 1)]);
            }
        }
        m
    }

    #[test]
    fn no_side_of_a_belly_lies_edge_on_in_the_atlas() {
        // a jar: a chart's normal turns with it as it grows round, up to where its far end is seen from the side
        let m = wall(96, 24, |i, j| {
            let (a, y) = (i as f32 / 96.0 * std::f32::consts::TAU, j as f32 / 24.0 * 2.0 - 1.0);
            let r = 1.0 - 0.4 * y * y;
            [r * a.cos(), y, -r * a.sin()]
        });
        let u = unwrap(&m, 1024, 2);
        let share: Vec<f32> = u.indices.chunks_exact(3).map(|t| {
            let (p, q) = ([0, 1, 2].map(|k| u.positions[t[k] as usize]), [0, 1, 2].map(|k| u.uvs[t[k] as usize]));
            let flat = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
            flat.abs() / length(cross(sub(p[1], p[0]), sub(p[2], p[0])))
        }).collect();
        let (least, most) = (share.iter().copied().fold(f32::INFINITY, f32::min), share.iter().copied().fold(0.0, f32::max));
        assert!(least > 0.45 * most, "a triangle has {:.2} of the texels another has for its size", least / most);
    }

    #[test]
    fn a_wrinkled_sheet_is_not_cut_to_shreds() {
        // folds of 65 degrees, a triangle a side: each side is steep, the sheet is not
        let m = wall(24, 12, |i, j| [i as f32, j as f32, if i % 2 == 0 { 0.0 } else { 65f32.to_radians().tan() }]);
        let tris: Vec<[u32; 3]> = m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let fn_: Vec<[f32; 3]> = tris.iter().map(|t| cross(sub(m.positions[t[1] as usize], m.positions[t[0] as usize]), sub(m.positions[t[2] as usize], m.positions[t[0] as usize]))).collect();
        let (chart, basis) = flatten(&m, &tris, &fn_, &edges(&tris), vec![0; tris.len()], 1, 0.01, 0.5);
        // a fold at the sheet's rim has little about it to go by
        let most = (0..basis.len()).map(|c| chart.iter().filter(|x| **x == c).count()).max().unwrap();
        assert!(most * 10 >= tris.len() * 9, "the largest of {} pieces has {most} of {} triangles", basis.len(), tris.len());
    }

    #[test]
    fn a_flat_chart_stays_as_it_was() {
        let m = sphere(24, 48);
        let tris: Vec<[u32; 3]> = m.indices.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
        let fn_: Vec<[f32; 3]> = tris.iter().map(|t| cross(sub(m.positions[t[1] as usize], m.positions[t[0] as usize]), sub(m.positions[t[2] as usize], m.positions[t[0] as usize]))).collect();
        let e = edges(&tris);
        let (chart, nc) = charts(&tris, &fn_, &e, 0.5);
        let (same, basis) = flatten(&m, &tris, &fn_, &e, chart.clone(), nc, 0.0, 0.0);
        assert_eq!((same, basis.len()), (chart, nc));
    }

    #[test]
    fn colours_bake_across() {
        let mut m = sphere(16, 32);
        // red above the equator, blue below
        m.colors = m.positions.iter().map(|p| if p[1] > 0.0 { [1.0, 0.0, 0.0, 1.0] } else { [0.0, 0.0, 1.0, 1.0] }).collect();
        let u = unwrap(&m, 256, 2);
        let mat = bake(&u, &m, 256).unwrap();
        let tex = mat.base_color.unwrap();
        // the top pole's texel is red
        let top = u.positions.iter().position(|p| p[1] > 0.999).unwrap();
        let c = tex.sample(u.uvs[top][0], u.uvs[top][1]);
        assert!(c[0] > 0.8 && c[2] < 0.2, "{c:?}");
    }
}
