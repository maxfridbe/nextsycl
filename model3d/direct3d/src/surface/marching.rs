//! direct3d/utils/sparse_mc.py. Sweep in flat XYZ order, keeping just two x
//! slices of the field and three edge IDs per sample. Empty samples stay NaN.

use super::{classic::TRIANGLES, grid, holes, Coord, Error, Mesh, Result};

const EDGES: [(usize, usize); 12] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
];
const EMPTY: u32 = u32::MAX;

struct Plane {
    sdf: Vec<f32>,
    ids: Vec<[u32; 3]>,
    active: Vec<usize>,
}

impl Plane {
    fn new(r: usize) -> Self {
        Self {
            sdf: vec![f32::NAN; r * r],
            ids: vec![[EMPTY; 3]; r * r],
            active: Vec::new(),
        }
    }

    fn load(&mut self, rows: &[(Coord, usize)], sdf: &[f32], x: usize, r: usize, p: usize, threshold: f32) {
        for i in self.active.drain(..) {
            self.sdf[i] = f32::NAN;
            self.ids[i] = [EMPTY; 3];
        }
        if x >= r - 1 {
            return;
        }
        // The last lattice sample along each axis is excluded, as in sparse_mc_infer.
        for group in rows.chunk_by(|a, b| a.0[1] == b.0[1]) {
            let y0 = group[0].0[1] as usize * p;
            for y in y0..(y0 + p).min(r - 1) {
                for &([_, _, z], base) in group {
                    let z0 = z as usize * p;
                    let src = base + ((x % p) * p + (y - y0)) * p;
                    for z in z0..(z0 + p).min(r - 1) {
                        let i = y * r + z;
                        self.sdf[i] = sdf[src + z - z0] - threshold;
                        self.active.push(i);
                    }
                }
            }
        }
    }
}

/// Each row contains p³ signed distances, ordered first by X, then Y, then Z.
pub fn extract(sdf: &[f32], coords: &[Coord], resolution: usize, patch_size: usize, threshold: f32) -> Result<Mesh> {
    let (r, p) = (resolution, patch_size);
    let width = grid(r, p)?;
    if coords.is_empty()
        || coords.len() > width.pow(3)
        || coords.len() * p.pow(3) != sdf.len()
        || !threshold.is_finite()
        || !sdf.iter().all(|v| v.is_finite())
    {
        return Err(Error("invalid Direct3D sparse SDF size or non-finite values".into()));
    }
    let mut bands = vec![Vec::new(); width];
    for (i, &c) in coords.iter().enumerate() {
        if c.iter().any(|&v| v < 0 || v as usize >= width) {
            return Err(Error(format!("Direct3D patch {c:?} outside grid")));
        }
        bands[c[0] as usize].push((c, i * p.pow(3)));
    }
    for rows in &mut bands {
        rows.sort_unstable();
        if rows.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(Error("duplicate Direct3D patch".into()));
        }
    }

    let (mut near, mut far) = (Plane::new(r), Plane::new(r));
    let mut mesh = Mesh::default();
    let mut remap = Vec::new();
    near.load(&bands[0], sdf, 0, r, p, threshold);
    for x in 0..r - 1 {
        far.load(&bands[(x + 1) / p], sdf, x + 1, r, p, threshold);
        for &i in &near.active {
            let corners = [i, i + 1, i + r + 1, i + r];
            let samples = [
                near.sdf[i],
                near.sdf[i + 1],
                near.sdf[i + r + 1],
                near.sdf[i + r],
                far.sdf[i],
                far.sdf[i + 1],
                far.sdf[i + r + 1],
                far.sdf[i + r],
            ];
            if samples.iter().all(|v| v.is_finite()) {
                let mut case = 0;
                for (bit, v) in samples.iter().enumerate() {
                    case |= usize::from(*v < 0.) << bit;
                }
                for &edge in TRIANGLES[case] {
                    let (a, b) = EDGES[edge];
                    let (j, k) = (corners[a % 4], corners[b % 4]);
                    let dim = if j == k {
                        2
                    } else if j.abs_diff(k) == 1 {
                        0
                    } else {
                        1
                    };
                    let ids = if (4..8).contains(&edge) { &mut far.ids } else { &mut near.ids };
                    let id = &mut ids[j.min(k)][dim];
                    if *id == EMPTY {
                        if remap.len() >= u32::MAX as usize {
                            return Err(Error("Direct3D mesh exceeds 32-bit vertex limit".into()));
                        }
                        *id = remap.len() as u32;
                        remap.push(EMPTY);
                    }
                    mesh.indices.push(*id);
                }
            }

            // All cubes touching an edge starting here have now been visited.
            // Match torch.unique's sorted order by (lower sample, upper sample).
            for (dim, &id) in near.ids[i].iter().enumerate() {
                if id == EMPTY {
                    continue;
                }
                let a = samples[0];
                let b = samples[[1, 3, 4][dim]];
                let t = a / (a - b);
                let mut point = [x as f32, (i / r) as f32, (i % r) as f32];
                point[2 - dim] += t;
                remap[id as usize] = mesh.positions.len() as u32;
                mesh.positions.push(point.map(|v| v / (r - 1) as f32 - 0.5));
            }
        }
        std::mem::swap(&mut near, &mut far);
    }
    if mesh.indices.is_empty() {
        return Err(Error("no surface crosses the Direct3D marching cubes threshold".into()));
    }
    drop((near, far));
    for id in &mut mesh.indices {
        *id = remap[*id as usize];
    }
    drop(remap);
    holes::fill(&mut mesh);
    if mesh.indices.is_empty() {
        return Err(Error("Direct3D mesh has no triangles after boundary cleanup".into()));
    }
    mesh.compute_normals();
    Ok(mesh)
}
