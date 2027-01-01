//! direct3d/texture/surface.py and third_party/texture_voxelization/src/surface_cover.cu.
//! Clip each projected triangle to grid squares, then pick one oriented
//! surface sample per covered voxel. Coordinates stay in sorted XYZ order.

use super::{add, bounds, coord, cross, dot, key, scale, sub, Coord, Error, Mesh, Point, Result, XYZ};
use nextsycl_model3d::mesh::length;

type Projected = [f64; 3];

fn clip(input: &[Projected], out: &mut [Projected; 12], axis: usize, bound: f64, lower: bool) -> usize {
    let Some(&last) = input.last() else {
        return 0;
    };
    let mut a = last;
    let mut n = 0;
    let inside = |d: f64| if lower { d >= 0. } else { d <= 0. };
    for &b in input {
        let (da, db) = (a[axis] - bound, b[axis] - bound);
        if inside(da) != inside(db) {
            let t = da / (da - db);
            out[n] = XYZ.map(|d| a[d] + t * (b[d] - a[d]));
            n += 1;
        }
        if inside(db) {
            out[n] = b;
            n += 1;
        }
        a = b;
    }
    n
}

fn cover(tri: [Point; 3], r: usize, id: usize, pairs: &mut Vec<u64>) -> Result<()> {
    let (a, b) = (sub(tri[1], tri[0]).map(f64::from), sub(tri[2], tri[0]).map(f64::from));
    let normal = XYZ.map(|d| {
        let (i, j) = ((d + 1) % 3, (d + 2) % 3);
        (a[i] * b[j] - a[j] * b[i]).abs()
    });
    let mut z = 0;
    for i in 1..3 {
        if normal[i] > normal[z] {
            z = i;
        }
    }
    if normal[z] == 0. {
        return Ok(());
    }
    let (x, y) = ((z + 1) % 3, (z + 2) % 3);
    let projected = tri.map(|p| [x, y, z].map(|d| f64::from(p[d]) * r as f64));
    let cell = |p: f64| (p as usize).min(r - 1);
    let range = |i: usize| {
        let values = projected.map(|v| cell(v[i]));
        *values.iter().min().unwrap()..=*values.iter().max().unwrap()
    };
    let mut col = [[0.; 3]; 12];
    let mut tmp = col;
    let mut square = col;
    let limit = 10_000_000 * (r / 256).pow(2);
    for u in range(0) {
        let n = clip(&projected, &mut tmp, 0, u as f64, true);
        let count = clip(&tmp[..n], &mut col, 0, (u + 1) as f64, false);
        if count == 0 {
            continue;
        }
        for v in range(1) {
            let n = clip(&col[..count], &mut tmp, 1, v as f64, true);
            let n = clip(&tmp[..n], &mut square, 1, (v + 1) as f64, false);
            if n == 0 {
                continue;
            }
            let mut min = r;
            let mut max = 0;
            for p in &square[..n] {
                let w = cell(p[2]);
                min = min.min(w);
                max = max.max(w);
            }
            if pairs.len() + max - min + 1 > limit {
                return Err(Error(format!("Direct3D exceeds the {r} surface candidate budget ({limit})")));
            }
            for w in min..=max {
                let mut c = [0; 3];
                (c[x], c[y], c[z]) = (u, v, w);
                pairs.push(((key(c, r) as u64) << 32) | id as u64);
            }
        }
    }
    Ok(())
}

fn point(tri: [Point; 3], weights: Point) -> Point {
    add(
        add(scale(tri[0], weights[0]), scale(tri[1], weights[1])),
        scale(tri[2], weights[2]),
    )
}

fn closest(tri: [Point; 3], p: Point) -> Point {
    let [a, b, c] = tri;
    let (e, g, v) = (sub(b, a), sub(c, a), sub(p, a));
    let n = cross(e, g);
    let den = dot(n, n).max(1e-30);
    let u = dot(cross(v, g), n) / den;
    let w = dot(cross(e, v), n) / den;
    let mut bary = [1. - u - w, u, w];
    if bary.iter().any(|&t| t < 0.) {
        let mut best = f32::INFINITY;
        for i in XYZ {
            let j = (i + 1) % 3;
            let edge = sub(tri[j], tri[i]);
            let delta = sub(p, tri[i]);
            let s = (dot(delta, edge) / dot(edge, edge).max(1e-30)).clamp(0., 1.);
            let off = sub(delta, scale(edge, s));
            let d = dot(off, off);
            if d < best {
                best = d;
                bary = [0.; 3];
                bary[i] = 1. - s;
                bary[j] = s;
            }
        }
    }
    point(tri, bary)
}

#[derive(Clone, Copy)]
struct Owner {
    point: Point,
    normal: Point,
}

fn choose(candidates: &[Owner], center: Point, r: f32) -> Owner {
    if candidates.len() == 1 {
        return candidates[0];
    }
    let offset = |o: &Owner| sub(scale(o.point, r), center);
    let mut nearest = f32::INFINITY;
    let mut anchor = candidates[0].normal;
    for o in candidates {
        let delta = offset(o);
        let d = dot(delta, delta);
        if d < nearest {
            nearest = d;
            anchor = o.normal;
        }
    }
    // In an ambiguous cell choose the first parallel face by index, then
    // favor outward depth and penalize lateral distance to its normal.
    if candidates.iter().any(|o| dot(o.normal, anchor) < -0.995) {
        if let Some(first) = candidates.iter().find(|o| dot(o.normal, anchor).abs() > 0.995) {
            anchor = first.normal;
        }
    }
    let mut best = f32::NEG_INFINITY;
    let mut owner = candidates[0];
    for o in candidates {
        let d = offset(o);
        let depth = dot(d, anchor);
        let lateral = (dot(d, d) - depth * depth).max(0.).sqrt();
        let score = depth - 2. * lateral;
        if score > best {
            best = score;
            owner = *o;
        }
    }
    owner
}

// Each occupied 8³ brick owns one range in slots. Unallocated bricks share
// offset 0; empty cells in an allocated brick use the same missing sentinel.
struct Table {
    width: usize,
    directory: Vec<u32>,
    slots: Vec<u32>,
}

impl Table {
    fn new(r: usize) -> Self {
        let width = r / 8;
        Self {
            width,
            directory: vec![0; width.pow(3)],
            slots: vec![u32::MAX; 512],
        }
    }
    fn address(&self, c: Coord) -> (usize, usize) {
        let block = key(c.map(|i| i as usize / 8), self.width);
        let slot = key(c.map(|i| i as usize % 8), 8);
        (block, slot)
    }
    fn insert(&mut self, c: Coord, row: usize) {
        let (block, slot) = self.address(c);
        if self.directory[block] == 0 {
            self.directory[block] = self.slots.len() as u32;
            self.slots.resize(self.slots.len() + 512, u32::MAX);
        }
        self.slots[self.directory[block] as usize + slot] = row as u32;
    }
    fn get(&self, c: Coord) -> Option<usize> {
        if c.iter().any(|&i| i < 0 || i as usize >= self.width * 8) {
            return None;
        }
        let (block, slot) = self.address(c);
        let i = self.slots[self.directory[block] as usize + slot];
        (i != u32::MAX).then_some(i as usize)
    }
}

pub struct Surface {
    pub resolution: usize,
    pub coords: Vec<Coord>,
    pub xyz: Vec<Point>,
    indices: Vec<u32>,
    normals: Vec<Point>,
    owners: Vec<Owner>,
    table: Table,
}

impl Surface {
    pub fn new(mesh: &Mesh, resolution: usize) -> Result<Self> {
        if !matches!(resolution, 256 | 512 | 1024 | 1536) || mesh.triangles() >= 1 << 31 {
            return Err(Error("unsupported Direct3D texture voxel grid or face count".into()));
        }
        bounds(mesh)?;
        // trimesh.bounds considers only referenced vertices. The exported
        // coordinates remain unchanged, including unreferenced vertices.
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &id in &mesh.indices {
            let p = mesh.positions[id as usize];
            for d in XYZ {
                lo[d] = lo[d].min(f64::from(p[d]));
                hi[d] = hi[d].max(f64::from(p[d]));
            }
        }
        let extent = XYZ.map(|i| hi[i] - lo[i]).into_iter().fold(0f64, f64::max);
        if extent <= 0. {
            return Err(Error("Direct3D texture mesh has zero extent".into()));
        }
        let xyz: Vec<_> = mesh
            .positions
            .iter()
            .map(|v| XYZ.map(|i| ((f64::from(v[i]) - (lo[i] + hi[i]) * 0.5) * (0.99999 / extent)) as f32 + 0.5))
            .collect();
        let tri = |i: usize| XYZ.map(|d| xyz[mesh.indices[3 * i + d] as usize]);
        let mut pairs = Vec::new();
        let mut normals = Vec::with_capacity(mesh.triangles());
        for i in 0..mesh.triangles() {
            let [a, b, c] = tri(i);
            let n = cross(sub(b, a), sub(c, a));
            let len = length(n).max(1e-30);
            normals.push(n.map(|v| v / len));
            cover([a, b, c], resolution, i, &mut pairs)?;
        }
        if pairs.is_empty() {
            return Err(Error("no active Direct3D texture voxels".into()));
        }
        pairs.sort_unstable();
        let mut coords = Vec::new();
        let mut owners = Vec::new();
        let mut table = Table::new(resolution);
        let mut candidates = Vec::new();
        let r = resolution as f32;
        for group in pairs.chunk_by(|a, b| a >> 32 == b >> 32) {
            let c = coord((group[0] >> 32) as usize, resolution);
            let center = c.map(|i| i as f32 + 0.5);
            let p = center.map(|v| v / r);
            candidates.clear();
            for &pair in group {
                let id = pair as u32 as usize;
                candidates.push(Owner {
                    point: closest(tri(id), p),
                    normal: normals[id],
                });
            }
            table.insert(c, coords.len());
            coords.push(c);
            owners.push(choose(&candidates, center, r));
        }
        Ok(Self {
            resolution,
            coords,
            xyz,
            indices: mesh.indices.clone(),
            normals,
            owners,
            table,
        })
    }

    /// Surface-aware color interpolation followed by recovery on a 5³
    /// neighborhood and finally masked trilinear interpolation.
    pub fn interpolate(&self, colors: &[Point], face: usize, bary: Point) -> Option<Point> {
        let &normal = self.normals.get(face)?;
        if colors.len() != self.coords.len() || !bary.iter().all(|t| t.is_finite()) {
            return None;
        }
        let tri = XYZ.map(|i| self.xyz[self.indices[3 * face + i] as usize]);
        let r = self.resolution as f32;
        let grid = point(tri, bary).map(|v| v * r - 0.5);
        if grid.iter().any(|&v| !v.is_finite() || v < -2. || v > r + 1.) {
            return None;
        }
        let center = grid.map(|v| v + 0.5);
        let base = grid.map(|v| v.floor() as i32);
        let frac = XYZ.map(|d| grid[d] - base[d] as f32);
        let mut support = 0.;
        let mut primary = Blend::default();
        let mut fallback = Blend::default();
        for k in 0..8 {
            let bits = coord(k, 2);
            let cell = XYZ.map(|d| base[d] + bits[d]);
            let clamped = cell.map(|v| v.clamp(0, self.resolution as i32 - 1));
            let Some(i) = self.table.get(clamped) else {
                continue;
            };
            let w = XYZ
                .map(|d| if bits[d] == 1 { frac[d] } else { 1. - frac[d] })
                .iter()
                .product::<f32>();
            fallback.push(colors[i], w);
            if cell != clamped {
                continue;
            }
            let owner = self.owners[i];
            let delta = sub(scale(owner.point, r), center);
            let height = dot(delta, normal);
            let alignment = dot(owner.normal, normal);
            if alignment > 0.35 && height.abs() < 0.45 {
                support += w;
                let gap = (height + dot(delta, owner.normal)).abs() * 0.5;
                let error = (gap - 0.0625).max(0.) + (0.8 - alignment).max(0.) * 0.5;
                primary.push(colors[i], w / (1. + (error * 16.).powi(2)).powi(2));
            }
        }
        if support > 1e-8 {
            return Some(primary.rgb());
        }
        let origin = center.map(|v| v.floor() as i32);
        let mut recovered = Blend::default();
        for k in 0..125 {
            let offsets = coord(k, 5);
            let Some(i) = self.table.get(XYZ.map(|d| origin[d] + offsets[d] - 2)) else {
                continue;
            };
            let owner = self.owners[i];
            let delta = sub(scale(owner.point, r), center);
            let align = dot(owner.normal, normal);
            let height = dot(delta, normal);
            let distance2 = dot(delta, delta);
            if distance2 <= 8. && align > 0. && height.abs() < 0.45 {
                let cost = distance2 + 4. * (height * height + dot(delta, owner.normal).powi(2)) + 2. * (1. - align);
                recovered.push(colors[i], (-2. * cost).exp());
            }
        }
        if recovered.total > 0. {
            Some(recovered.rgb())
        } else if fallback.total > 1e-8 {
            Some(fallback.rgb())
        } else {
            None
        }
    }
}

#[derive(Default)]
struct Blend {
    value: Point,
    total: f32,
}
impl Blend {
    fn push(&mut self, color: Point, weight: f32) {
        self.value = add(self.value, scale(color, weight));
        self.total += weight;
    }
    fn rgb(&self) -> Point {
        self.value.map(|x| x / self.total)
    }
}
