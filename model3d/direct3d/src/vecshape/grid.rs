//! Uniform sampling for the coarse mesh. Lay out coordinates in the same order
//! as the shared marching cubes implementation. A plane of queries fits on the
//! host even at the highest setting. The field evaluates it in bounded batches.
use super::decoder::Field;
use nextsycl_core::{Error, Result};
use nextsycl_model3d::{mesh::tools, Mesh};

const RADIUS: f32 = 1.01;

fn extract(samples: &[f32], n: usize, target: Option<usize>) -> Result<Mesh> {
    let step = 2. * RADIUS / (n - 1) as f32;
    let mesh = tools::mc::marching_cubes(samples, [n; 3], 0., [-RADIUS; 3], step);
    if mesh.indices.is_empty() {
        return Err(Error("VecShape field has no zero crossing".into()));
    }
    let (mut mesh, _) = tools::weld(&mesh, 1e-8);
    tools::compact(&mut mesh);
    if let Some(budget) = target.filter(|b| *b < mesh.triangles()) {
        mesh = tools::decimate(&mesh, budget);
    }
    mesh.compute_normals();
    Ok(mesh)
}

pub(super) fn sample(
    field: &Field,
    cells: usize,
    target: Option<usize>,
    progress: &mut dyn FnMut(usize) -> Result<()>,
) -> Result<Mesh> {
    let n = cells + 1;
    let axis: Vec<_> = (0..n)
        .map(|i| RADIUS * (2. * i as f32 / cells as f32 - 1.))
        .collect();
    let mut volume = Vec::with_capacity(n * n * n);
    let mut plane = Vec::with_capacity(n * n);
    for (i, &x) in axis.iter().enumerate() {
        plane.clear();
        for &y in &axis {
            plane.extend(axis.iter().map(|&z| [x, y, z]));
        }
        volume.extend(field.evaluate(&plane)?);
        // Preserve the four progress intervals after the diffusion steps.
        if 4 * (i + 1) / n != 4 * i / n {
            progress(4 * (i + 1) / n)?;
        }
    }
    extract(&volume, n, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_field_round_trips_coordinates() {
        let n = 25;
        let values: Vec<f32> = (0..n * n * n)
            .map(|i| {
                let [x, y, z] =
                    [i / (n * n), i / n % n, i % n].map(|j| RADIUS * (j as f32 / 12. - 1.));
                0.16 - (x - 0.25).powi(2) - y * y - z * z
            })
            .collect();
        let mesh = extract(&values, n, None).unwrap();
        mesh.validate().unwrap();
        for p in &mesh.positions {
            let r = ((p[0] - 0.25).powi(2) + p[1] * p[1] + p[2] * p[2]).sqrt();
            assert!((r - 0.4).abs() < 0.01);
        }
        assert!(extract(&[1.; 8], 2, None).is_err());
    }
}
