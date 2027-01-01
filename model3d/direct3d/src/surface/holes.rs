//! direct3d/utils/fill_holes.py and third_party/fill_holes/src/{fillhole.cpp,
//! fillhole_kernel.cu}. Remove spurs once, then triangulate complete boundary
//! loops with the publisher's angle score and maximum diagonal length.

use super::{add, cross, dot, scale, sub, Mesh, Point};
use nextsycl_model3d::mesh::length;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap, HashSet},
};

fn ends(a: u32, b: u32) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

struct Edges {
    // Two undirected endpoints and the side-major offset of the first face.
    all: Vec<[u32; 3]>,
    boundary: Vec<usize>,
    counts: Vec<u8>,
    nonmanifold: Vec<usize>,
}

impl Edges {
    fn group(mesh: &Mesh) -> Self {
        let n = mesh.triangles();
        let mut all = Vec::with_capacity(mesh.indices.len());
        for (i, t) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            for j in 0..3 {
                let [a, b] = ends(t[j], t[(j + 1) % 3]);
                all.push([a, b, (j * n + i) as u32]);
            }
        }
        all.sort_unstable();
        let mut counts = vec![0; n];
        let (mut boundary, mut nonmanifold) = (Vec::new(), Vec::new());
        for group in all.chunk_by(|a, b| a[..2] == b[..2]) {
            let first = group[0][2] as usize;
            match group.len() {
                1 => {
                    counts[first % n] += 1;
                    boundary.push(first);
                }
                2 => (),
                _ => nonmanifold.push(first % n),
            }
        }
        Self {
            all,
            boundary,
            counts,
            nonmanifold,
        }
    }

    fn has(&self, a: u32, b: u32) -> bool {
        self.all.binary_search_by_key(&ends(a, b), |e| [e[0], e[1]]).is_ok()
    }
}

pub(super) fn fill(mesh: &mut Mesh) {
    let mut edges = Edges::group(mesh);
    if edges.counts.contains(&2) || !edges.nonmanifold.is_empty() {
        for &i in &edges.nonmanifold {
            edges.counts[i] = 2;
        }
        let mut out = 0;
        for (i, &count) in edges.counts.iter().enumerate() {
            if count != 2 {
                mesh.indices.copy_within(3 * i..3 * i + 3, out);
                out += 3;
            }
        }
        mesh.indices.truncate(out);
        drop(edges);
        edges = Edges::group(mesh);
    }

    let n = mesh.triangles();
    let mut adj: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for &side in &edges.boundary {
        let (face, j) = (side % n, side / n);
        if edges.counts[face] < 3 {
            // Reverse boundary directions so new and existing faces agree.
            let t = &mesh.indices[3 * face..3 * face + 3];
            adj.entry(t[(j + 1) % 3]).or_default().push(t[j]);
        }
    }
    let mut visited = HashSet::new();
    let mut alternate = HashSet::new();
    for &start in adj.keys() {
        if !visited.insert(start) {
            continue;
        }
        let mut path = vec![start];
        let mut seen = HashSet::from([start]);
        let mut current = start;
        while let Some(neighbors) = adj.get(&current) {
            let branch = neighbors.len() > 1 && current != start && alternate.contains(&current);
            current = neighbors[usize::from(branch)];
            if !seen.insert(current) {
                if current == start && path.len() >= 3 {
                    for &v in &path {
                        visited.insert(v);
                        toggle(&mut alternate, v);
                    }
                    triangulate(mesh, &edges, &path);
                } else if current != start {
                    toggle(&mut alternate, current);
                }
                break;
            }
            path.push(current);
        }
    }
}

fn toggle(set: &mut HashSet<u32>, v: u32) {
    if !set.insert(v) {
        set.remove(&v);
    }
}

fn short(a: Point, b: Point) -> bool {
    let mut sum = 0.;
    for i in 0..3 {
        let d = a[i] as f64 - b[i] as f64;
        sum += d * d;
    }
    sum <= 0.30 * 0.30
}

fn triangulate(mesh: &mut Mesh, edges: &Edges, path: &[u32]) {
    let n = path.len();
    let v = |i: usize| mesh.positions[path[i] as usize];
    let mut normal = [0.; 3];
    let mut links = Vec::with_capacity(n);
    for i in 0..n {
        let j = (i + 1) % n;
        if !short(v(i), v(j)) {
            return;
        }
        normal = add(normal, cross(v(i), v(j)));
        links.push([(i + n - 1) % n, j]);
    }
    normal = scale(normal, 1. / (length(normal) + 1e-12));

    // Clipping an ear only changes the two neighbouring scores. Keep the
    // original loop order to break ties, and discard stale entries on pop.
    let score = |i: usize, [a, b]: [usize; 2]| {
        if !short(v(a), v(b)) {
            return None;
        }
        let (u, w) = (sub(v(i), v(a)), sub(v(b), v(i)));
        let cos = -dot(u, w) / ((length(u) + 1e-8) * (length(w) + 1e-8));
        let mut angle = cos.clamp(-1., 1.).acos();
        if dot(cross(u, w), normal) < 0. {
            angle = std::f32::consts::TAU - angle;
        }
        if edges.has(path[a], path[b]) {
            angle += 10.;
        }
        Some(Reverse((angle.to_bits(), i, [a, b])))
    };
    let mut heap: BinaryHeap<_> = (0..n).filter_map(|i| score(i, links[i])).collect();
    let old = mesh.indices.len();
    for _ in 0..n - 2 {
        let (i, a, b) = loop {
            let Some(Reverse((_, i, [a, b]))) = heap.pop() else {
                mesh.indices.truncate(old); // no admissible diagonal, discard partial fill
                return;
            };
            if links[i] == [a, b] {
                break (i, a, b);
            }
        };
        mesh.indices.extend([path[a], path[i], path[b]]);
        links[i] = [i, i];
        links[a][1] = b;
        links[b][0] = a;
        for j in [a, b] {
            if let Some(entry) = score(j, links[j]) {
                heap.push(entry);
            }
        }
    }
}
