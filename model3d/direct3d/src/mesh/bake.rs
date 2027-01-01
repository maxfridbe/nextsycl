//! Surface-aware albedo samples on the original face, in display RGB. See
//! ../mesh.rs for the publisher source and license.

use super::atlas::{self, Patch, Triangle, EMPTY};
use crate::surface::Surface;
use nextsycl_model3d::{
    mesh::{add, scale, Material},
    Error, Mesh, Result, Texture,
};

type Rgb = [f32; 3];

struct Field<'a> {
    mesh: &'a Mesh,
    surface: &'a Surface,
    colors: &'a [Rgb],
}

impl Field<'_> {
    fn sample(&self, face: usize, bary: [f32; 3], corner: bool) -> Rgb {
        if let Some(c) = self.surface.interpolate(self.colors, face, bary) {
            return c;
        }
        if corner {
            if let Some(c) = self.surface.interpolate(self.colors, face, [1. / 3.; 3]) {
                return c;
            }
        }
        // A very thin part can have no interpolation support. Fall back to
        // the nearest occupied voxel center, breaking ties by XYZ key.
        let mut point = [0.; 3];
        for (k, b) in bary.into_iter().enumerate() {
            let v = self.mesh.indices[3 * face + k] as usize;
            point = add(point, scale(self.surface.xyz[v], b));
        }
        let grid = point.map(|v| v * self.surface.resolution as f32 - 0.5);
        self.colors[nearest(&self.surface.coords, grid)]
    }
}

// Search sorted XYZ rows on either side of the point, pruning by axial
// distance. Within each row only the two Z values straddling the query matter.
fn nearest(coords: &[[i32; 3]], point: [f32; 3]) -> usize {
    let [x, y, z] = point;
    let cell = [x.round() as i32, y.round() as i32, z.round() as i32];
    let mut best = (f32::INFINITY, 0usize);
    let mid = coords.partition_point(|c| *c < cell);
    let mut visit = |i: usize| {
        let [a, b, c] = coords[i];
        let d = (a as f32 - x).powi(2) + (b as f32 - y).powi(2) + (c as f32 - z).powi(2);
        if (d, i) < best {
            best = (d, i);
        }
    };
    if mid > 0 {
        visit(mid - 1);
    }
    if mid < coords.len() {
        visit(mid);
    }
    let radius = best.0.sqrt();
    let mut a = coords.partition_point(|c| (c[0] as f32) < x - radius);
    let end = coords.partition_point(|c| c[0] as f32 <= x + radius);
    while a < end {
        let key = coords[a][0];
        let b = a + coords[a..end].partition_point(|c| c[0] == key);
        let dx = (key as f32 - x).powi(2);
        if dx <= best.0 {
            let dy = (best.0 - dx).sqrt();
            let mut row = a + coords[a..b].partition_point(|c| (c[1] as f32) < y - dy);
            while row < b && coords[row][1] as f32 <= y + dy {
                let key = coords[row][1];
                let end_row = row + coords[row..b].partition_point(|c| c[1] == key);
                let at = row + coords[row..end_row].partition_point(|c| (c[2] as f32) < z);
                let dxy = dx + (key as f32 - y).powi(2);
                for i in [at.saturating_sub(1).max(row), at.min(end_row - 1)] {
                    let d = dxy + (coords[i][2] as f32 - z).powi(2);
                    if (d, i) < best {
                        best = (d, i);
                    }
                }
                row = end_row;
            }
        }
        a = b;
    }
    best.1
}

fn rgba(c: Rgb) -> [u8; 4] {
    let [r, g, b] = c.map(|x| (x.clamp(0., 1.) * 255.).round_ties_even() as u8);
    [r, g, b, 255]
}

fn paint_blocks(field: &Field, patches: &[Patch], texture: &mut Texture) {
    let size = texture.width as usize;
    for &Patch { face, x, y, width } in patches {
        let [a, b, c] = [0, 1, 2].map(|k| {
            let mut bary = [0.; 3];
            bary[k] = 1.;
            field.sample(face, bary, true)
        });
        let d = [0, 1, 2].map(|k| b[k] + c[k] - a[k]);
        let block = [a, b, c, d].map(rgba);
        for j in 0..width {
            for i in 0..width {
                let pixel = ((y + j) * size + x + i) * 4;
                texture.rgba[pixel..pixel + 4].copy_from_slice(&block[2 * (2 * j / width) + 2 * i / width]);
            }
        }
    }
}

// Fill the whole gutter with the exact closest covered texel. First find the
// nearest X in each row, then the lower envelope of squared distances down
// each column. Reuse the face-ID buffer. This takes linear time in atlas area.
fn pad(texture: &mut Texture, scratch: &mut [u32]) {
    let n = texture.width as usize;
    for (row, pixels) in scratch.chunks_exact_mut(n).zip(texture.rgba.chunks_exact(n * 4)) {
        let mut prev = EMPTY;
        for (x, p) in row.iter_mut().enumerate() {
            if pixels[4 * x + 3] != 0 {
                prev = x as u32;
            }
            *p = prev;
        }
        let mut next = EMPTY;
        for (x, p) in row.iter_mut().enumerate().rev() {
            let x = x as u32;
            if *p == x {
                next = x;
            }
            if *p == EMPTY || next - x < x - *p {
                *p = next;
            }
        }
    }
    let mut envelope: Vec<(i32, i32, i32)> = Vec::with_capacity(n);
    for x in 0..n {
        envelope.clear();
        for y in 0..n {
            let nearest = scratch[y * n + x];
            if nearest == EMPTY {
                continue;
            }
            let row = y as i32;
            let intercept = (x as i32 - nearest as i32).pow(2) + row * row;
            let mut start = 0;
            while let Some(&(r, b, s)) = envelope.last() {
                start = (intercept - b).div_euclid(2 * (row - r)) + 1;
                if start > s {
                    break;
                }
                envelope.pop();
            }
            if envelope.is_empty() {
                start = 0;
            }
            envelope.push((row, intercept, start));
        }
        let mut k = 0;
        for y in 0..n {
            while k + 1 < envelope.len() && envelope[k + 1].2 <= y as i32 {
                k += 1;
            }
            let i = (y * n + x) * 4;
            if texture.rgba[i + 3] != 0 {
                continue;
            }
            let row = envelope[k].0 as usize;
            let source = 4 * (row * n + scratch[row * n + x] as usize);
            texture.rgba.copy_within(source..source + 4, i);
        }
    }
}

/// Bake one RGB triplet per occupied surface cell to a rough, nonmetallic
/// base-color material. Build the surface from this same input mesh.
pub fn bake(mesh: &Mesh, surface: &Surface, colors: &[Rgb], size: u32) -> Result<Mesh> {
    if !(2048..=4096).contains(&size) {
        return Err(Error("Direct3D texture size must be 2048 to 4096".into()));
    }
    super::validate(mesh)?;
    if surface.xyz.len() != mesh.positions.len()
        || colors.is_empty()
        || colors.len() != surface.coords.len()
        || colors.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(Error("Expected a matching surface and one finite RGB color per voxel".into()));
    }
    let field = Field { mesh, surface, colors };
    let side = size as usize;
    let atlas::Atlas { mesh: mut out, mut owners, patches } = atlas::prepare(mesh, &surface.xyz, side)?;
    let mut texture = Texture::new(size, size);
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(32);
    let block = side.div_ceil(threads) * side;
    std::thread::scope(|scope| {
        for (chunk, pixels) in texture.rgba.chunks_mut(4 * block).enumerate() {
            let (owners, field, out) = (&owners, &field, &out);
            scope.spawn(move || {
                let mut cache = None;
                for (j, pixel) in pixels.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let i = chunk * block + j;
                    let f = owners[i];
                    if f == EMPTY {
                        continue;
                    }
                    if !matches!(cache,Some((id,_)) if id==f) {
                        cache = Some((f, Triangle::new(out, f as usize, side)));
                    }
                    let bary = cache.as_ref().unwrap().1.bary(i % side, i / side);
                    pixel.copy_from_slice(&rgba(field.sample(f as usize, bary, false)));
                }
            });
        }
    });
    paint_blocks(&field, &patches, &mut texture);
    if texture.rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 0) {
        return Err(Error("No texels covered by UV atlas".into()));
    }
    pad(&mut texture, &mut owners);
    out.material = Some(Material { base_color: Some(texture), ..Material::default() });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_fallback_matches_exhaustive_search() {
        let cells: Vec<_> =
            (0..300).map(|i| [i / 50, (i / 10) % 5, i % 10]).filter(|[x, y, z]| (x + y + z) % 7 == 0).collect();
        for i in 0..500 {
            let point = [23, 47, 71].map(|k| ((i * k) % 199) as f32 / 18. - 0.5);
            let distance = |c: [i32; 3]| (0..3).map(|k| (c[k] as f32 - point[k]).powi(2)).sum::<f32>();
            let expected = (0..cells.len()).min_by(|&a, &b| distance(cells[a]).total_cmp(&distance(cells[b]))).unwrap();
            assert_eq!(nearest(&cells, point), expected);
        }
    }

    #[test]
    fn gutter_uses_nearest_covered_texel() {
        let mut t = Texture::new(17, 17);
        let seeds = [1, 15, 24, 107, 112, 141, 175, 200, 247, 248];
        for (i, &s) in seeds.iter().enumerate() {
            t.rgba[4 * s..4 * s + 4].copy_from_slice(&[i as u8, 0, 0, 255]);
        }
        pad(&mut t, &mut [0; 17 * 17]);
        for (i, p) in t.rgba.as_chunks::<4>().0.iter().enumerate() {
            let d = |s: usize| (i % 17).abs_diff(s % 17).pow(2) + (i / 17).abs_diff(s / 17).pow(2);
            assert_eq!(d(seeds[p[0] as usize]), seeds.map(d).into_iter().min().unwrap());
            assert_eq!(p[3], 255);
        }
    }

    #[test]
    fn oriented_gradient_odd_size() {
        let mesh = Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
            uvs: vec![[0., 0.0625], [0.0625, 0.0625], [0.0625, 0.], [0., 0.]],
            indices: vec![0, 1, 2, 0, 2, 3],
            ..Mesh::default()
        };
        let surface = Surface::new(&mesh, 256).unwrap();
        let colors: Vec<_> = surface.coords.iter().map(|c| [c[0] as f32 / 255., c[1] as f32 / 255., 0.]).collect();
        assert!(bake(&mesh, &surface, &colors, 2047).is_err());
        assert!(bake(&mesh, &surface, &colors, 4097).is_err());
        assert!(bake(&mesh, &surface, &colors[1..], 2048).is_err());
        let baked = bake(&mesh, &surface, &colors, 2049).unwrap();
        assert_eq!(baked.positions, mesh.positions);
        assert_eq!(baked.indices, mesh.indices);
        let t = baked.material.unwrap().base_color.unwrap();
        assert_eq!((t.width, t.height), (2049, 2049));
        assert!(t.rgba[0] < 4 && t.rgba[1] > 251);
        let last = t.rgba.last_chunk::<4>().unwrap();
        assert!(last[0] > 251 && last[1] < 4 && last[3] == 255);
    }
}
