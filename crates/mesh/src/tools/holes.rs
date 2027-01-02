//! Small holes filled. A surface cut from voxels lacks a quad here and there; such a pinhole is nothing by itself, but a
//! decimation cannot close it (its three or four corners may not meet) and carries its corners along while it thins the
//! surface around: on a flat face a hole of a voxel grew to the size of the largest triangles.

use std::collections::HashMap;

use crate::{add, length, scale, sub, Mesh};

/// Fills the holes of at most `perimeter` around: each loop of open edges (edges of one triangle) by a fan about its
/// middle, a loop of three by one triangle, wound as most of the triangles around it are. How many were filled; an edge
/// three triangles share is no hole's
pub fn fill_holes(m: &mut Mesh, perimeter: f32) -> usize {
    // every edge as (undirected key, its run), sorted: a key that is there once is an open edge
    let mut e: Vec<(u64, bool)> = Vec::with_capacity(m.indices.len());
    for t in m.indices.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            e.push(((a.min(b) as u64) << 32 | a.max(b) as u64, a < b));
        }
    }
    e.sort_unstable();
    // the open edges, against their triangle's winding (around the hole), and each vertex's
    let open: Vec<(u32, u32)> = (0..e.len()).filter(|&i| (i == 0 || e[i - 1].0 != e[i].0) && e.get(i + 1).is_none_or(|n| n.0 != e[i].0)).map(|i| {
        let (lo, hi) = ((e[i].0 >> 32) as u32, e[i].0 as u32);
        if e[i].1 { (hi, lo) } else { (lo, hi) }
    }).collect();
    drop(e);
    let mut at: HashMap<u32, Vec<u32>> = HashMap::new();
    for (i, (a, b)) in open.iter().enumerate() {
        at.entry(*a).or_default().push(i as u32);
        at.entry(*b).or_default().push(i as u32);
    }
    let mut used = vec![false; open.len()];
    let coloured = m.colors.len() == m.positions.len();
    let mut filled = 0;
    for &(s, _) in &open {
        // walked from s, by an edge that runs on around the hole when there is one, else by one that runs back (a
        // neighbour wound the other way); a vertex met again closes a loop (taken out of the walk: two holes that touch are
        // two loops). The path's vertices, each with whether the edge that left it ran on
        let mut path: Vec<(u32, bool)> = vec![(s, true)];
        while let Some(v) = path.last().map(|p| p.0) {
            let mine = |i: &&u32| !used[**i as usize];
            let Some(&i) = at[&v].iter().filter(mine).find(|i| open[**i as usize].0 == v).or_else(|| at[&v].iter().find(mine)) else { break };
            used[i as usize] = true;
            let (a, b) = open[i as usize];
            let (to, on) = if a == v { (b, true) } else { (a, false) };
            path.last_mut().unwrap().1 = on;
            let Some(k) = path.iter().position(|p| p.0 == to) else {
                path.push((to, true));
                continue;
            };
            let lap: Vec<(u32, bool)> = path.drain(k..).collect();
            path.push((to, true));
            let mut ring: Vec<u32> = lap.iter().map(|p| p.0).collect();
            if lap.iter().filter(|p| !p.1).count() * 2 > lap.len() {
                ring.reverse();
            }
            let p = |i: usize| m.positions[ring[i % ring.len()] as usize];
            if ring.len() < 3 || (0..ring.len()).map(|i| length(sub(p(i + 1), p(i)))).sum::<f32>() > perimeter {
                continue;
            }
            filled += 1;
            if let [a, b, c] = ring[..] {
                m.indices.extend([a, b, c]);
                continue;
            }
            let k = 1.0 / ring.len() as f32;
            let mid = ring.iter().fold([0f32; 3], |s, v| add(s, scale(m.positions[*v as usize], k)));
            if coloured {
                let c = ring.iter().fold([0f32; 4], |s, v| [0, 1, 2, 3].map(|j| s[j] + m.colors[*v as usize][j] * k));
                m.colors.push(c);
            }
            let centre = m.positions.len() as u32;
            m.positions.push(mid);
            for i in 0..ring.len() {
                m.indices.extend([ring[i], ring[(i + 1) % ring.len()], centre]);
            }
        }
    }
    if filled > 0 {
        // (they no longer go with the vertices)
        m.normals.clear();
        m.uvs.clear();
    }
    filled
}

#[cfg(test)]
mod tests {
    use super::super::testing::{is_closed_manifold, sphere};
    use super::*;
    use crate::{cross, dot};

    /// A sphere without the triangles `cut` names
    fn cut(cut: impl Fn(usize, &[u32]) -> bool) -> Mesh {
        let mut m = sphere(40, 60);
        m.indices = m.indices.chunks_exact(3).enumerate().filter(|(i, t)| !cut(*i, t)).flat_map(|(_, t)| t.to_vec()).collect();
        m
    }

    fn outward(m: &Mesh) -> bool {
        m.indices.chunks_exact(3).all(|t| {
            let [a, b, c] = [0, 1, 2].map(|k| m.positions[t[k] as usize]);
            dot(cross(sub(b, a), sub(c, a)), a) > 0.0
        })
    }

    #[test]
    fn pinholes_close_wound_as_their_surroundings() {
        // one triangle gone; two neighbours gone (a loop of four); every triangle about a vertex gone (a loop of six)
        let about = 1500u32;
        let mut m = cut(|i, t| i == 700 || i == 2000 || i == 2001 || t.contains(&about));
        assert!(!is_closed_manifold(&m));
        assert_eq!(fill_holes(&mut m, 2.0), 3);
        crate::tools::compact(&mut m);
        assert!(is_closed_manifold(&m) && outward(&m));
        // nothing left to fill
        assert_eq!(fill_holes(&mut m, 2.0), 0);
    }

    #[test]
    fn two_holes_that_touch_are_two() {
        // the triangles on both sides of a vertex, not next to each other
        let about = 1500u32;
        let at: Vec<usize> = sphere(40, 60).indices.chunks_exact(3).enumerate().filter(|(_, t)| t.contains(&about)).map(|(i, _)| i).collect();
        let m0 = sphere(40, 60);
        let tri = |i: usize| &m0.indices[i * 3..i * 3 + 3];
        let first = at[0];
        let other = *at.iter().find(|&&i| tri(i).iter().filter(|v| tri(first).contains(v)).count() == 1).unwrap();
        let mut m = cut(|i, _| i == first || i == other);
        assert_eq!(fill_holes(&mut m, 2.0), 2);
        assert!(is_closed_manifold(&m) && outward(&m));
    }

    #[test]
    fn a_neighbour_wound_the_other_way_does_not_keep_a_hole_open() {
        let m0 = sphere(40, 60);
        let has = |i: usize, v: u32| m0.indices[i * 3..i * 3 + 3].contains(&v);
        let gone = 2000usize;
        let (a, b) = (m0.indices[gone * 3], m0.indices[gone * 3 + 1]);
        let beside = (0..m0.triangles()).find(|&i| i != gone && has(i, a) && has(i, b)).unwrap();
        let mut m = m0.clone();
        m.indices.swap(beside * 3 + 1, beside * 3 + 2);
        m.indices.drain(gone * 3..gone * 3 + 3);
        assert_eq!(fill_holes(&mut m, 2.0), 1);
        // closed, the filling wound as its two other neighbours
        assert!(crate::tools::edge_counts(&m.indices).values().all(|c| *c == 2));
        let t = &m.indices[m.indices.len() - 3..];
        let [p, q, r] = [0, 1, 2].map(|k| m.positions[t[k] as usize]);
        assert!(dot(cross(sub(q, p), sub(r, p)), p) > 0.0);
    }

    #[test]
    fn a_wide_opening_stays() {
        let mut m = sphere(40, 60);
        m.indices = m.indices.chunks_exact(3).filter(|t| t.iter().all(|v| m.positions[*v as usize][1] < 0.3)).flat_map(|t| t.to_vec()).collect();
        let n = m.triangles();
        assert_eq!(fill_holes(&mut m, 2.0), 0);
        assert_eq!(m.triangles(), n);
    }

    #[test]
    fn a_filled_surface_decimates_closed() {
        let mut m = cut(|i, _| i % 97 == 5);
        fill_holes(&mut m, 2.0);
        crate::tools::compact(&mut m);
        let d = crate::tools::decimate(&m, 400);
        assert!(d.triangles() <= 400 && is_closed_manifold(&d), "the decimation left holes");
    }
}
