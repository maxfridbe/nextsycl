//! Native CPU mesh operations adapted from DreamTechAI/Direct3D-V3
//! 9e5dbb7604f8e641735939c6b53a68f8d451c610. See each module for source paths.
//! Geometry uses lattice points at i / (r - 1) - 0.5. Albedo uses voxel centers
//! at (i + 0.5) / r, in the mesh's own frame.
//
// MIT License
//
// Copyright (c) 2026 Direct3D-V3 contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

use nextsycl_model3d::{
    mesh::{add, cross, dot, scale, sub},
    Error, Mesh, Result,
};

mod classic;
mod holes;
mod marching;
mod texture;
pub use marching::extract;
pub use texture::Surface;

type Point = [f32; 3];
type Coord = [i32; 3];
const XYZ: [usize; 3] = [0, 1, 2];

fn bounds(mesh: &Mesh) -> Result<(Point, Point, f32)> {
    if mesh.indices.is_empty()
        || !mesh.indices.len().is_multiple_of(3)
        || mesh.indices.iter().any(|&i| i as usize >= mesh.positions.len())
        || mesh.positions.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(Error("Direct3D needs a finite mesh with valid triangles".into()));
    }
    let (lo, hi) = mesh.bounds();
    let extent = sub(hi, lo).into_iter().fold(0f32, f32::max);
    if !extent.is_finite() || extent <= 0.0 {
        return Err(Error("Direct3D mesh has invalid extent".into()));
    }
    Ok((lo, hi, extent))
}

fn grid(resolution: usize, patch_size: usize) -> Result<usize> {
    if !(3..=1536).contains(&resolution)
        || patch_size == 0
        || !resolution.is_multiple_of(patch_size)
        || resolution / patch_size > 256
    {
        return Err(Error(format!("invalid Direct3D grid {resolution}, patch size {patch_size}")));
    }
    Ok(resolution / patch_size)
}

fn coord(key: usize, r: usize) -> Coord {
    [(key / r / r) as i32, (key / r % r) as i32, (key % r) as i32]
}

fn key([x, y, z]: [usize; 3], r: usize) -> usize {
    (x * r + y) * r + z
}

// Triangle/box separating axes as in third_party/voxelization/src/voxel_kernel.cu.
// AABB overlap has already been checked by the caller.
fn intersects(tri: [Point; 3], center: Point, half: f32) -> bool {
    let [a, b, c] = tri.map(|v| sub(v, center));
    let overlaps = |axis: Point| {
        let r = half * (axis[0].abs() + axis[1].abs() + axis[2].abs());
        let (u, v, w) = (dot(a, axis), dot(b, axis), dot(c, axis));
        u.min(v).min(w) <= r && u.max(v).max(w) >= -r
    };
    let edges = [sub(b, a), sub(c, b), sub(a, c)];
    overlaps(cross(edges[0], edges[1]))
        && edges
            .iter()
            .all(|&[x, y, z]| overlaps([0., -z, y]) && overlaps([z, 0., -x]) && overlaps([-y, x, 0.]))
}

/// direct3d/utils/voxelization.py. A patch is occupied if a triangle touches any
/// voxel in its block or in the one-voxel skirt on the negative faces. The union
/// is a single box, so test that box directly. No dense resolution³ allocation.
pub fn mesh_patches(mesh: &Mesh, resolution: usize, patch_size: usize, max_tokens: usize) -> Result<Vec<Coord>> {
    let width = grid(resolution, patch_size)?;
    if max_tokens == 0 {
        return Err(Error("Direct3D max_tokens must be positive".into()));
    }
    let (lo, hi, extent) = bounds(mesh)?;
    let center = scale(add(lo, hi), 0.5);
    let centered: Vec<_> = mesh.positions.iter().map(|&v| scale(sub(v, center), 1.9 / extent)).collect();
    if centered.iter().flatten().any(|x| !x.is_finite()) {
        return Err(Error("Direct3D mesh cannot be normalized".into()));
    }
    let p = patch_size as f32;
    let side = (resolution - 1) as f32;
    let mut occupied = vec![false; width.pow(3)];
    let mut shrink = 1f64;
    'retry: loop {
        occupied.fill(false);
        let mut count = 0;
        let vertices: Vec<_> = centered
            .iter()
            .map(|v| v.map(|c| (c * shrink as f32 * 0.5 + 0.5) * side))
            .collect();
        for face in mesh.indices.as_chunks::<3>().0 {
            let tri = XYZ.map(|d| vertices[face[d] as usize]);
            // Boxes inclusive at both ends, including exact grid-boundary hits.
            let start = XYZ.map(|d| ((tri[0][d].min(tri[1][d]).min(tri[2][d]) / p).ceil() as usize).saturating_sub(1));
            let end = XYZ.map(|d| (((tri[0][d].max(tri[1][d]).max(tri[2][d]) + 1.) / p) as usize).min(width - 1));
            for x in start[0]..=end[0] {
                for y in start[1]..=end[1] {
                    for z in start[2]..=end[2] {
                        let cell = [x, y, z];
                        let flag = &mut occupied[key(cell, width)];
                        if *flag {
                            continue;
                        }
                        let c = cell.map(|v| v as f32 * p + 0.5 * (p - 1.));
                        if start == end || intersects(tri, c, 0.5 * (p + 1.)) {
                            *flag = true;
                            count += 1;
                            if count > max_tokens {
                                if shrink < 1. / side as f64 {
                                    return Err(Error(format!(
                                        "Direct3D mesh cannot fit {max_tokens} tokens at {resolution}"
                                    )));
                                }
                                shrink *= 0.99;
                                continue 'retry;
                            }
                        }
                    }
                }
            }
        }
        if count == 0 {
            return Err(Error("Direct3D mesh occupies no patches".into()));
        }
        return Ok(occupied
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .map(|(i, _)| coord(i, width))
            .collect());
    }
}

#[cfg(test)]
mod tests;
