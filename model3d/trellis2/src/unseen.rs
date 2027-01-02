//! Black patches where no picture looks. What the pictures do not show the texture flow often leaves black: a patch of a porch
//! roof, a bed's floor, the slab it put under a house. Nothing says it is black; the surface around it is the better guess.
//!
//! A patch is what near-black texels make that touch (in cells of the unit cube). One the pictures show some of as dark is
//! black (a tyre, its top in the wheel arch too) and stays. The others are filled from their rim inwards, all but what faces
//! down (nobody lights an underside).

use std::collections::{HashMap, HashSet};

use crate::bake::{Texel, ATTRS};
use crate::colour::{oklab, srgb};

/// A cell of the unit cube: its side is one part in this many
const CELLS: f32 = 160.0;
/// Near black: this light or darker wholly, from the second on not at all
const BLACK: [f32; 2] = [0.2, 0.27];
/// A picture has it dark, below this lightness
const DARK: f32 = 0.33;
/// A patch is black when the pictures show this share of it to be (a truck's underside with its tyres: 4%, a window: 89%;
/// the black of a porch roof, which touches a shadow or two: under 1%)
const SHOWN: f32 = 0.02;
/// How far down a texel may face and still be filled
const DOWN: f32 = -0.3;

type Cell = [i16; 3];

fn cell(p: [f32; 3]) -> Cell {
    p.map(|v| ((v + 0.5) * CELLS).floor() as i16)
}

fn around(c: Cell) -> impl Iterator<Item = Cell> {
    (0..27).filter(|i| *i != 13).map(move |i| [c[0] + i % 3 - 1, c[1] + i / 3 % 3 - 1, c[2] + i / 9 - 1])
}

/// Fills the black patches no picture shows. `outside`: the texels seen from outside; `pictured`: each texel's lightness in
/// the picture that shows it (None: none does). How many texels were filled
pub fn fill_unseen(texels: &[Texel], outside: &[bool], pictured: &[Option<f32>], attrs: &mut [[f32; ATTRS]]) -> usize {
    let lab = |a: &[f32; ATTRS]| oklab([a[0], a[1], a[2]]);
    // the near-black cells, how many texels are in each and how many a picture has dark; the colour of the others
    let mut black: HashMap<Cell, [usize; 2]> = HashMap::new();
    let mut lit: HashMap<Cell, ([f32; 3], f32)> = HashMap::new();
    for (i, (_, p, _)) in texels.iter().enumerate().filter(|(i, _)| outside[*i]) {
        let (c, l) = (cell(*p), lab(&attrs[i]));
        if l[0] < BLACK[1] {
            let e = black.entry(c).or_default();
            e[0] += 1;
            e[1] += pictured[i].is_some_and(|v| v < DARK) as usize;
        } else {
            let e = lit.entry(c).or_insert(([0.0; 3], 0.0));
            (0..3).for_each(|k| e.0[k] += l[k]);
            e.1 += 1.0;
        }
    }
    let mut from: HashMap<Cell, [f32; 3]> = HashMap::new();
    let mut done: HashSet<Cell> = HashSet::new();
    let mut starts: Vec<Cell> = black.keys().copied().collect();
    starts.sort_unstable();
    for s in starts {
        if !done.insert(s) {
            continue;
        }
        let (mut patch, mut all, mut dark, mut i) = (vec![s], 0, 0, 0);
        while i < patch.len() {
            let [n, d] = black[&patch[i]];
            all += n;
            dark += d;
            for c in around(patch[i]) {
                if black.contains_key(&c) && done.insert(c) {
                    patch.push(c);
                }
            }
            i += 1;
        }
        if dark as f32 >= SHOWN * all as f32 {
            continue;
        }
        // from the rim inwards, ring by ring: each cell the mean of what is known beside it
        let mut left = patch;
        while !left.is_empty() {
            let ring: Vec<(Cell, [f32; 3])> = left.iter().filter_map(|c| {
                let (mut sum, mut n) = ([0f32; 3], 0f32);
                for b in around(*c).chain([*c]) {
                    if let Some(v) = from.get(&b).copied().or_else(|| lit.get(&b).map(|(s, k)| s.map(|v| v / k))) {
                        (0..3).for_each(|k| sum[k] += v[k]);
                        n += 1.0;
                    }
                }
                (n > 0.0).then(|| (*c, sum.map(|v| v / n)))
            }).collect();
            if ring.is_empty() {
                break;
            }
            from.extend(ring);
            left.retain(|c| !from.contains_key(c));
        }
    }
    let mut filled = 0;
    for (i, (_, p, n)) in texels.iter().enumerate() {
        if !outside[i] || n[1] < DOWN || pictured[i].is_some_and(|v| v < DARK) {
            continue;
        }
        let l = lab(&attrs[i]);
        let t = ((BLACK[1] - l[0]) / (BLACK[1] - BLACK[0])).clamp(0.0, 1.0);
        if let (true, Some(c)) = (t > 0.0, from.get(&cell(*p))) {
            attrs[i][..3].copy_from_slice(&srgb([0, 1, 2].map(|k| l[k] * (1.0 - t) + c[k] * t)));
            filled += 1;
        }
    }
    filled
}

#[cfg(test)]
mod tests {
    use super::*;

    const GREY: [f32; ATTRS] = [0.5, 0.5, 0.52, 0.0, 0.8, 1.0];
    const BLACK_: [f32; ATTRS] = [0.01, 0.01, 0.01, 0.0, 0.8, 1.0];

    /// A level roof of 200 x 200 texels, 0.5 across, with a black patch in the middle, facing `up`
    fn roof(up: f32) -> (Vec<Texel>, Vec<[f32; ATTRS]>, Vec<bool>) {
        let t: Vec<Texel> = (0..40_000).map(|i| (i, [(i % 200) as f32 / 400.0 - 0.25, 0.1, (i / 200) as f32 / 400.0 - 0.25], [0.0, up, 0.0])).collect();
        let patch: Vec<bool> = t.iter().map(|(_, p, _)| p[0].hypot(p[2]) < 0.08).collect();
        let a = patch.iter().map(|b| if *b { BLACK_ } else { GREY }).collect();
        (t, a, patch)
    }

    #[test]
    fn a_black_patch_nobody_shows_takes_the_roof_around_it() {
        let (t, mut a, patch) = roof(1.0);
        let n = fill_unseen(&t, &vec![true; t.len()], &vec![None; t.len()], &mut a);
        assert_eq!(n, patch.iter().filter(|b| **b).count());
        assert!(a.iter().all(|x| (0..3).all(|k| (x[k] - GREY[k]).abs() < 0.02) && x[3..] == GREY[3..]));
    }

    #[test]
    fn what_a_picture_shows_black_stays_black_all_of_it() {
        // a picture shows one end of the patch, a twentieth of it, and it is dark there
        let (t, mut a, patch) = roof(1.0);
        let was = a.clone();
        let pictured: Vec<Option<f32>> = t.iter().zip(&patch).map(|((_, p, _), b)| (*b && p[0] > 0.065).then_some(0.15)).collect();
        let part = pictured.iter().flatten().count() as f32 / patch.iter().filter(|b| **b).count() as f32;
        assert!((0.03..0.08).contains(&part), "{part}");
        assert_eq!(fill_unseen(&t, &vec![true; t.len()], &pictured, &mut a), 0);
        assert!(a == was);
        // a texel or two of shadow at its rim are no proof
        let pictured: Vec<Option<f32>> = t.iter().zip(&patch).map(|((_, p, _), b)| (*b && p[0] > 0.0765).then_some(0.15)).collect();
        assert!(pictured.iter().flatten().count() > 5);
        assert!(fill_unseen(&t, &vec![true; t.len()], &pictured, &mut a) > 3000);
    }

    #[test]
    fn an_underside_and_what_nobody_can_see_stay() {
        let (t, mut a, _) = roof(-1.0);
        let was = a.clone();
        assert_eq!(fill_unseen(&t, &vec![true; t.len()], &vec![None; t.len()], &mut a), 0);
        let (t, _, _) = roof(1.0);
        assert_eq!(fill_unseen(&t, &vec![false; t.len()], &vec![None; t.len()], &mut a), 0);
        assert!(a == was);
    }
}
