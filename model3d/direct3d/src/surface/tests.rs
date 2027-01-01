use super::*;
use std::collections::BTreeMap;

fn plane() -> Mesh {
    Mesh {
        positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Mesh::default()
    }
}

fn open_cube(width: f32) -> Mesh {
    let mut m = plane();
    m.positions.extend(m.positions.clone().iter().map(|&[x, y, _]| [x, y, 1.]));
    for v in &mut m.positions {
        *v = scale(*v, width);
    }
    m.indices = vec![2, 1, 0, 3, 2, 0];
    for i in 0..4 {
        let j = (i + 1) % 4;
        m.indices.extend([i, j, i + 4, j, j + 4, i + 4]);
    }
    m
}

fn closed(mesh: &Mesh) {
    mesh.validate().unwrap();
    let mut edges = BTreeMap::new();
    for t in mesh.indices.as_chunks::<3>().0 {
        for j in XYZ {
            let (a, b) = (t[j], t[(j + 1) % 3]);
            assert_ne!(a, b);
            let count = edges.entry([a.min(b), a.max(b)]).or_insert((0, 0));
            count.0 += 1;
            count.1 += if a > b { 1 } else { -1 };
        }
    }
    assert!(edges.values().all(|&v| v == (2, 0)));
}

#[test]
fn dilation_in_patch_space_matches_voxels() {
    // Explicitly build occupied unit cubes, then apply all eight positive
    // offsets. Includes the internal boundary hit of the axis-aligned plane.
    for skew in [0., 0.061, 0.214, 0.597] {
        let mut m = plane();
        m.positions[0][2] = -skew;
        m.positions[2][2] = skew * 0.51;
        let (lo, hi, extent) = bounds(&m).unwrap();
        let verts: Vec<_> = m
            .positions
            .iter()
            .map(|&v| scale(sub(v, scale(add(lo, hi), 0.5)), 1.9 / extent))
            .collect();
        let mut expected = [false; 64];
        for i in 0..16usize.pow(3) {
            let c = coord(i, 16);
            let center = c.map(|v| v as f32 + 0.5);
            for face in m.indices.as_chunks::<3>().0 {
                let tri = XYZ.map(|d| verts[face[d] as usize].map(|v| (v * 0.5 + 0.5) * 15.));
                let overlap = XYZ.into_iter().all(|d| {
                    let a = tri.map(|v| v[d]);
                    a.iter().any(|&v| v <= center[d] + 0.5) && a.iter().any(|&v| v >= center[d] - 0.5)
                });
                if overlap && intersects(tri, center, 0.5) {
                    for j in 0..8 {
                        let delta = coord(j, 2);
                        let patch = XYZ.map(|d| ((c[d] + delta[d]).min(15) / 4) as usize);
                        expected[key(patch, 4)] = true;
                    }
                }
            }
        }
        let patches: Vec<_> = (0..64).filter(|&i| expected[i]).map(|i| coord(i, 4)).collect();
        assert_eq!(mesh_patches(&m, 16, 4, 64).unwrap(), patches);
    }
}

#[test]
fn patch_budget_and_bad_mesh() {
    let mut m = plane();
    let a = mesh_patches(&m, 32, 4, 128).unwrap();
    assert_eq!(a.len(), 128);
    let b = mesh_patches(&m, 32, 4, 8).unwrap();
    assert_eq!(b.len(), 8);
    assert!(mesh_patches(&m, 32, 4, 7).is_err());
    assert!(mesh_patches(&m, 32, 0, 8).is_err());
    assert!(mesh_patches(&m, 32, 4, 0).is_err());
    m.positions[0][1] = f32::NAN;
    assert!(mesh_patches(&m, 32, 4, 128).is_err());
    m.positions[0][1] = 0.;
    m.indices[0] = 123;
    assert!(mesh_patches(&m, 32, 4, 128).is_err());
    assert!(Surface::new(&m, 256).is_err());
}

#[test]
fn sparse_seams_and_lattice_order() {
    // A single negative SDF sample at the intersection of eight patches
    // should make exactly one octahedron. Reverse patch order deliberately.
    let coords: Vec<_> = (0..8).rev().map(|i| coord(i, 2)).collect();
    let mut sdf = vec![1.; 8 * 64];
    sdf[0] = -1.;
    let mesh = extract(&sdf, &coords, 8, 4, 0.).unwrap();
    closed(&mesh);
    assert_eq!(mesh.triangles(), 8);
    let expected = [
        [3.5, 4., 4.],
        [4., 3.5, 4.],
        [4., 4., 3.5],
        [4., 4., 4.5],
        [4., 4.5, 4.],
        [4.5, 4., 4.],
    ];
    assert_eq!(mesh.positions, expected.map(|v| v.map(|x| x / 7. - 0.5)));
    for (v, n) in mesh.positions.iter().zip(&mesh.normals) {
        assert!(dot(sub(*v, [4. / 7. - 0.5; 3]), *n) > 0.);
    }
    assert!(extract(&sdf[64..], &coords[1..], 8, 4, 0.).is_err());
    let mut broken = coords;
    broken[1] = broken[0];
    assert!(extract(&sdf, &broken, 8, 4, 0.).is_err());
}

#[test]
fn sparse_sphere_and_threshold() {
    let coords: Vec<_> = (0..64).map(|i| coord(i, 4)).collect();
    let mut sdf = Vec::new();
    for c in &coords {
        for i in 0..512 {
            let local = coord(i, 8);
            let v = XYZ.map(|d| (8 * c[d] + local[d]) as f32 - 15.5);
            sdf.push(dot(v, v).sqrt() - 10.);
        }
    }
    let small = extract(&sdf, &coords, 32, 8, 0.).unwrap();
    let large = extract(&sdf, &coords, 32, 8, 0.5).unwrap();
    closed(&small);
    closed(&large);
    assert_eq!(small.triangles() + 4, 2 * small.positions.len());
    for v in &small.positions {
        let radius = dot(*v, *v).sqrt() * 31.;
        assert!((radius - 10.).abs() < 0.02);
    }
    assert!(large.bounds().1[0] > small.bounds().1[0]);
    assert!(extract(&sdf, &coords, 32, 8, 100.).is_err());
    sdf[0] = f32::NAN;
    assert!(extract(&sdf, &coords, 32, 8, 0.).is_err());
}

#[test]
fn only_complete_loops_with_short_diagonals() {
    let mut m = open_cube(0.2);
    holes::fill(&mut m);
    assert_eq!(m.triangles(), 12);
    closed(&m);
    let mut large = open_cube(0.25);
    holes::fill(&mut large);
    assert_eq!(large.triangles(), 10);
}

#[test]
fn texture_coverage_and_interpolation() {
    let mesh = plane();
    let surface = Surface::new(&mesh, 256).unwrap();
    assert_eq!(surface.coords.len(), 256 * 256);
    assert!(surface.coords.windows(2).all(|p| p[0] < p[1]));
    assert!(surface.coords.iter().all(|p| p[2] == 128));
    let colors: Vec<_> = surface
        .coords
        .iter()
        .map(|&[x, y, _]| [(x as f32 + 0.5) / 256., (y as f32 + 0.5) / 256., 0.4])
        .collect();
    let rgb = surface.interpolate(&colors, 0, [0.25, 0.50, 0.25]).unwrap();
    for (got, expected) in rgb.into_iter().zip([0.75, 0.25, 0.4]) {
        assert!((got - expected).abs() < 1e-5);
    }
    assert!(surface.interpolate(&colors, 1, [0., 0., 1.]).is_some());
    assert!(surface.interpolate(&colors, 2, [1., 0., 0.]).is_none());
    assert!(surface.interpolate(&[], 0, [0.; 3]).is_none());
    assert!(Surface::new(&mesh, 255).is_err());
}

#[test]
fn separate_sheets_do_not_bleed_albedo() {
    // Opposite-facing quads straddle the center of the volume. Both
    // participate in trilinear interpolation, only one supports the face.
    let mut mesh = plane();
    for i in 0..4 {
        let [x, y, _] = mesh.positions[i];
        mesh.positions.push([x, y, 0.001]);
    }
    mesh.indices.extend([6, 5, 4, 7, 6, 4]);
    let surface = Surface::new(&mesh, 256).unwrap();
    let colors: Vec<_> = surface
        .coords
        .iter()
        .map(|c| if c[2] == 127 { [1., 0., 0.] } else { [0., 1., 0.] })
        .collect();
    assert_eq!(surface.interpolate(&colors, 0, [0.25, 0.5, 0.25]), Some([1., 0., 0.]));
    assert_eq!(surface.interpolate(&colors, 2, [0.25, 0.5, 0.25]), Some([0., 1., 0.]));
}

#[test]
#[ignore = "full-resolution synthetic CPU sweep"]
fn full_resolution() {
    // A long octahedron uses both ends of the x range at a moderate
    // token count. The far side exceeds signed 32-bit flat keys at 1536.
    let m = Mesh {
        positions: vec![
            [1., 0., 0.],
            [-1., 0., 0.],
            [0., 0.1, 0.],
            [0., -0.1, 0.],
            [0., 0., 0.1],
            [0., 0., -0.1],
        ],
        indices: vec![0, 2, 4, 0, 4, 3, 0, 3, 5, 0, 5, 2, 1, 4, 2, 1, 3, 4, 1, 5, 3, 1, 2, 5],
        ..Mesh::default()
    };
    for r in [512, 1024, 1536] {
        let start = std::time::Instant::now();
        let coords = mesh_patches(&m, r, 8, 180_000).unwrap();
        let mut sdf = Vec::with_capacity(512 * coords.len());
        for c in &coords {
            for i in 0..512 {
                let offset = coord(i, 8);
                let [x, y, z] = XYZ.map(|d| ((c[d] * 8 + offset[d]) as f32 / (r - 1) as f32 - 0.5).abs());
                sdf.push(x + 10. * (y + z) - 0.475);
            }
        }
        let extracted = extract(&sdf, &coords, r, 8, 0.).unwrap();
        eprintln!(
            "geometry {r}: {} patches, {} vertices, {} triangles in {:?}",
            coords.len(),
            extracted.positions.len(),
            extracted.triangles(),
            start.elapsed()
        );
        closed(&extracted);
        assert_eq!(extracted.triangles() + 4, 2 * extracted.positions.len());
        let start = std::time::Instant::now();
        let surface = Surface::new(&m, r).unwrap();
        eprintln!("albedo {r}: {} samples in {:?}", surface.coords.len(), start.elapsed());
        assert!(surface.coords.last().unwrap()[0] > r as i32 - 2);
        let colors = vec![[0.75, 0.5, 0.25]; surface.coords.len()];
        for face in 0..8 {
            let rgb = surface.interpolate(&colors, face, [1. / 3.; 3]).unwrap();
            assert!((rgb[0] - 0.75).abs() < 1e-6);
        }
    }
}
