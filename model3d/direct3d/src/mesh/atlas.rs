//! Preserve usable UVs. Otherwise chart a smoothed proxy with the native mesh
//! tools, then put the original positions and normals back on the seam splits.
//! Repair conflicting triangles and unsampled islands using the small square
//! patches of direct3d/texture/bake.py (see ../mesh.rs).

use nextsycl_model3d::{
    mesh::{add, scale, tools},
    Error, Mesh, Result,
};

pub(super) const EMPTY: u32 = u32::MAX;

pub(super) struct Patch {
    pub face: usize,
    pub x: usize,
    pub y: usize,
    pub width: usize,
}

pub(super) struct Atlas {
    pub mesh: Mesh,
    pub owners: Vec<u32>,
    pub patches: Vec<Patch>,
}

type Point = [f64; 2];

fn edge(a: Point, b: Point, p: Point) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

pub(super) struct Triangle {
    points: [Point; 3],
    area: f64,
}

impl Triangle {
    pub fn new(m: &Mesh, face: usize, size: usize) -> Self {
        let points = [0, 1, 2].map(|i| m.uvs[m.indices[3 * face + i] as usize].map(|q| q as f64 * size as f64));
        let [a, b, c] = points;
        Self { points, area: edge(a, b, c) }
    }
    fn bounds(&self, size: usize, padding: f64) -> [[usize; 2]; 2] {
        let [a, b, c] = self.points;
        [0, 1].map(|k| {
            [
                (a[k].min(b[k]).min(c[k]) - padding).floor() as usize,
                ((a[k].max(b[k]).max(c[k]) + padding).ceil() as usize).min(size),
            ]
        })
    }
    fn covers(&self, p: Point) -> bool {
        // Half-open edges let adjacent faces share an edge without claiming
        // the same texel, including the diagonal of a rectangular chart.
        (0..3).all(|k| {
            let mut a = self.points[k];
            let mut b = self.points[(k + 1) % 3];
            if self.area < 0.0 {
                std::mem::swap(&mut a, &mut b);
            }
            let e = edge(a, b, p);
            e > 0.0 || (e == 0.0 && (a[1] < b[1] || (a[1] == b[1] && a[0] > b[0])))
        })
    }
    pub fn bary(&self, x: usize, y: usize) -> [f32; 3] {
        let p = [x as f64 + 0.5, y as f64 + 0.5];
        let [a, b, c] = self.points;
        [edge(b, c, p), edge(c, a, p), edge(a, b, p)].map(|v| (v / self.area) as f32)
    }
}

fn unwrap(m: &Mesh, xyz: &[[f32; 3]], size: usize) -> Result<Mesh> {
    let mut proxy = Mesh { positions: xyz.to_vec(), indices: m.indices.clone(), ..Mesh::default() };
    let mut degree = vec![0u32; xyz.len()];
    for &v in &m.indices {
        degree[v as usize] += 1;
    }
    let mut sums = vec![[0.; 3]; xyz.len()];
    for _ in 0..3 {
        sums.fill([0.; 3]);
        for t in m.indices.as_chunks::<3>().0 {
            for i in 0..3 {
                let a = t[i] as usize;
                sums[a] = add(sums[a], proxy.positions[t[(i + 1) % 3] as usize]);
            }
        }
        for (i, p) in proxy.positions.iter_mut().enumerate() {
            *p = scale(add(*p, scale(sums[i], 1.0 / degree[i].max(1) as f32)), 0.5);
        }
    }
    let mut out = tools::unwrap(&proxy, size as u32, 2);
    // A failed shelf packing (too many charts) must never reach rasterization.
    if out.uvs.iter().flatten().any(|v| !(0.0..=1.0).contains(v)) {
        return Err(Error("UV chart packing failed. Increase texture size or reduce face count".into()));
    }
    out.normals.resize(out.positions.len(), [0.; 3]);
    for (&dest, &src) in out.indices.iter().zip(&m.indices) {
        out.positions[dest as usize] = m.positions[src as usize];
        out.normals[dest as usize] = m.normals[src as usize];
    }
    Ok(out)
}

fn root(parent: &mut [u32], mut v: u32) -> usize {
    while parent[v as usize] != v {
        let p = parent[v as usize];
        parent[v as usize] = parent[p as usize];
        v = p;
    }
    v as usize
}

// Removing a conflicting triangle can split an island. Establish connectivity
// only among the retained faces so all newly empty islands are found at once.
fn find_empty(m: &Mesh, owners: &[u32], bad: &mut [bool]) {
    let mut parent: Vec<u32> = (0..m.positions.len() as u32).collect();
    for (i, t) in m.indices.as_chunks::<3>().0.iter().enumerate() {
        if bad[i] {
            continue;
        }
        for k in 1..3 {
            let a = root(&mut parent, t[0]);
            let b = root(&mut parent, t[k]);
            parent[b] = a as u32;
        }
    }
    let mut visible = vec![false; m.positions.len()];
    for &id in owners {
        if id != EMPTY && !bad[id as usize] {
            visible[root(&mut parent, m.indices[3 * id as usize])] = true;
        }
    }
    for (i, t) in m.indices.as_chunks::<3>().0.iter().enumerate() {
        bad[i] |= !visible[root(&mut parent, t[0])];
    }
}

fn raster(m: &Mesh, size: usize, supplied: bool) -> Option<(Vec<u32>, Vec<bool>)> {
    let mut owners = vec![EMPTY; size * size];
    let mut bad = vec![false; m.triangles()];
    // Discard a pathological input atlas rather than scanning every texel
    // once per face. The regenerated atlas has a separate bounded pass.
    let mut budget = 64 * size * size + 64 * m.triangles();
    for f in 0..m.triangles() {
        let tri = Triangle::new(m, f, size);
        if tri.area == 0. {
            if supplied {
                return None;
            }
            bad[f] = true;
            continue;
        }
        let [[x0, x1], [y0, y1]] = tri.bounds(size, 0.);
        budget = budget.checked_sub((x1 - x0) * (y1 - y0))?;
        for y in y0..y1 {
            for x in x0..x1 {
                if !tri.covers([x as f64 + 0.5, y as f64 + 0.5]) {
                    continue;
                }
                let slot = &mut owners[y * size + x];
                if *slot != EMPTY {
                    if supplied {
                        return None;
                    }
                    bad[*slot as usize] = true;
                    bad[f] = true;
                }
                *slot = f as u32;
            }
        }
    }
    find_empty(m, &owners, &mut bad);
    Some((owners, bad))
}

fn blocks(m: &Mesh, bad: &[bool], size: usize) -> Result<Vec<Patch>> {
    let count = bad.iter().filter(|&&v| v).count();
    if count == 0 {
        return Ok(Vec::new());
    }
    // Reserve retained faces' bounding boxes and a texel of bilinear gutter.
    // Two cumulative sums turn four corner updates into each rectangle.
    let stride = size + 1;
    let mut cover = vec![0i32; stride * stride];
    for (face, &skip) in bad.iter().enumerate() {
        if skip {
            continue;
        }
        let [[x0, x1], [y0, y1]] = Triangle::new(m, face, size).bounds(size, 1.);
        cover[y0 * stride + x0] += 1;
        cover[y0 * stride + x1] -= 1;
        cover[y1 * stride + x0] -= 1;
        cover[y1 * stride + x1] += 1;
    }
    for y in 0..size {
        let mut sum = 0;
        for x in 0..size {
            let i = y * stride + x;
            sum += cover[i];
            cover[i] = sum + if y > 0 { cover[i - stride] } else { 0 };
        }
    }
    for width in [4, 2] {
        let mut patches = Vec::with_capacity(count.min(size * size / (width * width)));
        let mut faces = bad.iter().enumerate().filter_map(|(i, &v)| v.then_some(i));
        for y in (width..=size - 2 * width).step_by(width) {
            for x in (width..=size - 2 * width).step_by(width) {
                if (y..y + width).all(|row| cover[row * stride + x..row * stride + x + width].iter().all(|&n| n == 0)) {
                    patches.push(Patch { face: faces.next().unwrap(), x, y, width });
                    if patches.len() == count {
                        return Ok(patches);
                    }
                }
            }
        }
    }
    Err(Error("Insufficient free UV space for texture repair. Increase texture size or reduce face count".into()))
}

pub(super) fn prepare(input: &Mesh, xyz: &[[f32; 3]], size: usize) -> Result<Atlas> {
    let mut m = Mesh {
        positions: input.positions.clone(),
        normals: input.normals.clone(),
        uvs: input.uvs.clone(),
        indices: input.indices.clone(),
        ..Mesh::default()
    };
    if m.normals.is_empty() {
        m.compute_normals();
    }
    let supplied = !m.uvs.is_empty() && m.uvs.iter().flatten().all(|v| (0.0..=1.0).contains(v));
    let (mut owners, bad) = match supplied.then(|| raster(&m, size, true)).flatten() {
        Some(data) => data,
        None => {
            m = unwrap(&m, xyz, size)?;
            raster(&m, size, false).ok_or_else(|| Error("Excessive UV rasterization work".into()))?
        }
    };
    let patches = blocks(&m, &bad, size)?;
    if !patches.is_empty() {
        for f in &mut owners {
            if *f != EMPTY && bad[*f as usize] {
                *f = EMPTY;
            }
        }
        for &Patch { face, x, y, width } in &patches {
            let (lo, hi) = if width == 4 { (1.41, 2.59) } else { (0.495, 1.495) };
            for (k, [u, v]) in [[lo, lo], [hi, lo], [lo, hi]].into_iter().enumerate() {
                let index = &mut m.indices[3 * face + k];
                let old = *index as usize;
                *index = m.positions.len() as u32;
                m.positions.push(m.positions[old]);
                m.normals.push(m.normals[old]);
                m.uvs.push([(x as f32 + u) / size as f32, (y as f32 + v) / size as f32]);
            }
        }
        tools::compact(&mut m);
    }
    Ok(Atlas { mesh: m, owners, patches })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> Mesh {
        Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            uvs: vec![[0., 1.], [1., 1.], [1., 0.], [0., 0.]],
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Mesh::default()
        }
    }

    #[test]
    fn keep_shared_diagonal_and_rechart_overlap() {
        let mut m = square();
        let atlas = prepare(&m, &m.positions, 64).unwrap();
        assert_eq!(atlas.mesh.uvs, m.uvs);
        assert!(atlas.patches.is_empty());
        assert!(!atlas.owners.contains(&EMPTY));
        m.uvs[3] = m.uvs[1];
        let atlas = prepare(&m, &m.positions, 64).unwrap();
        assert_ne!(atlas.mesh.uvs, m.uvs);
        assert!(atlas.owners.contains(&0) && atlas.owners.contains(&1));
        for (&src, &dst) in m.indices.iter().zip(&atlas.mesh.indices) {
            assert_eq!(m.positions[src as usize], atlas.mesh.positions[dst as usize]);
        }
    }

    #[test]
    fn repair_subpixel_island_preserves_corner_order() {
        let mut m = square();
        m.uvs.iter_mut().for_each(|v| *v = v.map(|q| q * 0.5));
        m.indices.extend([4, 5, 6]);
        m.positions.extend([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]]);
        m.uvs.extend([[0.9, 0.9], [0.90001, 0.9], [0.9, 0.90001]]);
        let atlas = prepare(&m, &m.positions, 64).unwrap();
        assert_eq!(atlas.patches.len(), 1);
        assert_eq!(atlas.patches[0].face, 2);
        assert!(raster(&atlas.mesh, 64, true).unwrap().1.iter().all(|b| !b));
        for (&src, &dst) in m.indices.iter().zip(&atlas.mesh.indices) {
            assert_eq!(m.positions[src as usize], atlas.mesh.positions[dst as usize]);
        }
    }
}
