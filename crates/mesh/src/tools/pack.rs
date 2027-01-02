//! An atlas's charts brought close together: swung onto their neighbours where nothing stretches (`join`), then packed
//! by their real outline rather than their box (`pack`), so a small chart lands in the opening of a big one. The same
//! texture holds twice the texels shelves of boxes gave it. From the platform's uvremap (atlas.rs: MIT, the same
//! author), made quick for tens of thousands of charts: an engine's mesh has that many crumbs.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

pub type P2 = [f64; 2];
/// A triangle on its chart's plane
pub type Tri = [P2; 3];
/// Where a chart goes: x' = m[0] . (x, y, 1), y' = m[1] . (x, y, 1)
pub type Map = [[f64; 3]; 2];

const STAY: Map = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

pub fn go(m: &Map, p: P2) -> P2 {
    [0, 1].map(|k| m[k][0] * p[0] + m[k][1] * p[1] + m[k][2])
}

/// `a` after `b`
pub fn after(a: &Map, b: &Map) -> Map {
    [0, 1].map(|k| [a[k][0] * b[0][0] + a[k][1] * b[1][0], a[k][0] * b[0][1] + a[k][1] * b[1][1], a[k][0] * b[0][2] + a[k][1] * b[1][2] + a[k][2]])
}

fn area2(t: &Tri) -> f64 {
    (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])
}

/// The box round some points
fn bounds<'a>(p: impl IntoIterator<Item = &'a P2>) -> (P2, P2) {
    p.into_iter().fold(([f64::MAX; 2], [f64::MIN; 2]), |(l, h), p| ([l[0].min(p[0]), l[1].min(p[1])], [h[0].max(p[0]), h[1].max(p[1])]))
}

/// A cell's own bits, mixed: a set of cells needs no better hash
#[derive(Default)]
struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for x in b {
            self.write_u64(*x as u64);
        }
    }
    fn write_u64(&mut self, x: u64) {
        let h = (self.0 ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
}

type Cells = HashSet<u64, BuildHasherDefault<Mix>>;

/// The cells of a grid whose middles the triangle covers; of one that covers none, the cell its own middle is in
fn covered(t: &Tri, cell: f64, mut each: impl FnMut(u64)) {
    let q = t.map(|p| [p[0] / cell, p[1] / cell]);
    let key = |x: i32, y: i32| (x as u32 as u64) << 32 | y as u32 as u64;
    let det = area2(&q);
    let (l, h) = bounds(&q);
    let mut none = true;
    if det.abs() > 1e-9 {
        for y in l[1].floor() as i32..=h[1].ceil() as i32 {
            for x in l[0].floor() as i32..=h[0].ceil() as i32 {
                let (px, py) = (x as f64 + 0.5 - q[0][0], y as f64 + 0.5 - q[0][1]);
                let u = (px * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * py) / det;
                let v = ((q[1][0] - q[0][0]) * py - px * (q[1][1] - q[0][1])) / det;
                if u > 1e-6 && v > 1e-6 && u + v < 1.0 - 1e-6 {
                    none = false;
                    each(key(x, y));
                }
            }
        }
    }
    if none {
        each(key(((q[0][0] + q[1][0] + q[2][0]) / 3.0).floor() as i32, ((q[0][1] + q[1][1] + q[2][1]) / 3.0).floor() as i32));
    }
}

/// An edge two charts share: the charts, and where its ends are on each
pub struct Shared {
    pub charts: [u32; 2],
    pub ends: [[P2; 2]; 2],
}

/// Charts swung round the edges they share into one, rigidly: only where the edge is as long on both sides and the two
/// do not land on one another. `most` bounds a joined chart's extent, in units of the square root of the whole area, so
/// four walls do not become a strip no atlas can hold. Each chart's group and where the chart goes in it.
pub fn join(charts: &[Vec<Tri>], shared: &[Shared], most: f64) -> (Vec<u32>, Vec<Map>) {
    let n = charts.len();
    let total: f64 = charts.iter().flatten().map(|t| area2(t).abs() * 0.5).sum();
    let cell = (total / 1.5e6).sqrt().max(1e-12); // about a texel of a 2048 atlas
    let most = most * total.sqrt();
    let cells_of = |c: usize, m: &Map, out: &mut Vec<u64>| charts[c].iter().for_each(|t| covered(&t.map(|p| go(m, p)), cell, |k| out.push(k)));
    let mut cells: Vec<Cells> = (0..n).map(|c| { let mut v = Vec::new(); cells_of(c, &STAY, &mut v); v.into_iter().collect() }).collect();
    let mut boxes: Vec<(P2, P2)> = charts.iter().map(|c| bounds(c.iter().flatten())).collect();
    let (mut group, mut map): (Vec<u32>, Vec<Map>) = ((0..n as u32).collect(), vec![STAY; n]);
    let mut members: Vec<Vec<u32>> = (0..n as u32).map(|c| vec![c]).collect();
    // the last round a group grew in: two that did not since they were tried will not join now either
    let mut grew = vec![0u32; n];
    let long = |s: &Shared| s.ends.map(|e| (e[0][0] - e[1][0]).hypot(e[0][1] - e[1][1]));
    let edges: Vec<(&Shared, f64)> = shared.iter().filter_map(|s| {
        let [a, b] = long(s);
        (s.charts[0] != s.charts[1] && a > 1e-12 && b > 1e-12 && (a - b).abs() <= cell.max(a * 0.01)).then_some((s, a))
    }).collect();
    let mut new = Vec::new();
    // most joins are made at once; after these rounds a few in a hundred are left
    for round in 1..=8u32 {
        // the edges between each two groups: how long they are together, the longest one
        let mut pairs: HashMap<(u32, u32), (f64, usize), BuildHasherDefault<Mix>> = HashMap::default();
        for (i, (s, len)) in edges.iter().enumerate() {
            let [a, b] = s.charts.map(|c| group[c as usize]);
            if a == b || (grew[a as usize] + 1 < round && grew[b as usize] + 1 < round) {
                continue;
            }
            let e = pairs.entry((a.min(b), a.max(b))).or_insert((0.0, i));
            e.0 += len;
            if *len > edges[e.1].1 {
                e.1 = i;
            }
        }
        let mut order: Vec<((u32, u32), (f64, usize))> = pairs.into_iter().collect();
        order.sort_unstable_by(|a, b| b.1.0.total_cmp(&a.1.0).then(a.0.cmp(&b.0)));
        let mut any = false;
        for ((a, b), (_, edge)) in order {
            let (a, b) = (a as usize, b as usize);
            if grew[a] == round || grew[b] == round {
                continue;
            }
            // the smaller swings
            let (big, little) = if cells[b].len() <= cells[a].len() { (a, b) } else { (b, a) };
            let s = edges[edge].0;
            let side = usize::from(group[s.charts[0] as usize] as usize != big);
            let at = |k: usize| { let c = s.charts[k] as usize; s.ends[k].map(|p| go(&map[c], p)) };
            let ([t0, t1], [s0, s1]) = (at(side), at(1 - side));
            let turn = (t1[1] - t0[1]).atan2(t1[0] - t0[0]) - (s1[1] - s0[1]).atan2(s1[0] - s0[0]);
            let (sn, cs) = turn.sin_cos();
            let mid = |p: P2, q: P2| [(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5];
            let (t, f) = (mid(t0, t1), mid(s0, s1));
            let swing: Map = [[cs, -sn, t[0] - cs * f[0] + sn * f[1]], [sn, cs, t[1] - sn * f[0] - cs * f[1]]];
            let (bl, bh) = boxes[big];
            let (ll, lh) = bounds(members[little].iter().flat_map(|c| charts[*c as usize].iter().flatten().map(|p| go(&map[*c as usize], *p))).map(|p| go(&swing, p)).collect::<Vec<_>>().iter());
            let both = ([bl[0].min(ll[0]), bl[1].min(ll[1])], [bh[0].max(lh[0]), bh[1].max(lh[1])]);
            let size = |(l, h): (P2, P2)| (h[0] - l[0]).hypot(h[1] - l[1]);
            if size(both) > most.max(size(boxes[big]) * 1.02) {
                continue;
            }
            new.clear();
            for c in &members[little] {
                cells_of(*c as usize, &after(&swing, &map[*c as usize]), &mut new);
            }
            if new.iter().any(|c| cells[big].contains(c)) {
                continue;
            }
            cells[big].extend(new.iter().copied());
            cells[little] = Cells::default();
            boxes[big] = both;
            for c in std::mem::take(&mut members[little]) {
                map[c as usize] = after(&swing, &map[c as usize]);
                group[c as usize] = big as u32;
                members[big].push(c);
            }
            (grew[big], grew[little], any) = (round, round, true);
        }
        if !any {
            break;
        }
    }
    (group, map)
}

/// The turn that gives the smallest box round some points, its corner then at the origin; and that box's size
fn upright(p: &[P2]) -> (Map, P2) {
    let mut p = p.to_vec();
    p.sort_unstable_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    let side = |p: &mut dyn Iterator<Item = &P2>| {
        let mut h: Vec<P2> = Vec::new();
        for &q in p {
            while h.len() > 1 && area2(&[h[h.len() - 2], h[h.len() - 1], q]) <= 0.0 {
                h.pop();
            }
            h.push(q);
        }
        h
    };
    let mut hull = side(&mut p.iter());
    hull.pop();
    hull.extend(side(&mut p.iter().rev()));
    let turned = |t: f64| {
        let m: Map = [[t.cos(), t.sin(), 0.0], [-t.sin(), t.cos(), 0.0]];
        let (l, h) = bounds(hull.iter().map(|q| go(&m, *q)).collect::<Vec<_>>().iter());
        ([[m[0][0], m[0][1], -l[0]], [m[1][0], m[1][1], -l[1]]], [h[0] - l[0], h[1] - l[1]])
    };
    hull.windows(2).map(|w| turned((w[1][1] - w[0][1]).atan2(w[1][0] - w[0][0]))).min_by(|a, b| (a.1[0] * a.1[1]).total_cmp(&(b.1[0] * b.1[1]))).unwrap_or_else(|| turned(0.0))
}

/// The runs of cells a chart touches, row by row, with `ring` cells round it; cell (0, 0) holds its corner
struct Stamp {
    w: usize,
    rows: Vec<Vec<(usize, usize)>>,
}

impl Stamp {
    /// The largest box of cells wholly inside it: its width and height, and the row it begins in
    fn heart(&self) -> (usize, usize, usize) {
        let (mut best, mut tall) = ((1, 1, 0), vec![0usize; self.w + 1]);
        let mut open: Vec<(usize, usize)> = Vec::new();
        for (y, runs) in self.rows.iter().enumerate() {
            let mut was = 0;
            for &(from, len) in runs {
                tall[was..from].fill(0);
                tall[from..from + len].iter_mut().for_each(|t| *t += 1);
                was = from + len;
            }
            tall[was..].fill(0);
            // the columns' heights so far: each box that ends at this row, closed where a lower column comes
            for (x, &t) in tall.iter().enumerate() {
                let mut at = x;
                while let Some(&(from, high)) = open.last().filter(|o| o.1 >= t) {
                    open.pop();
                    at = from;
                    if high * (x - from) > best.0 * best.1 {
                        best = (x - from, high, y + 1 - high);
                    }
                }
                if t > 0 {
                    open.push((at, t));
                }
            }
        }
        best
    }
}

fn stamp(tris: &[Tri], h: P2, ring: usize) -> Stamp {
    let (w, rows) = (h[0].max(0.0) as usize + 1 + 2 * ring, h[1].max(0.0) as usize + 1 + 2 * ring);
    let mut on = vec![false; w * rows];
    for t in tris {
        let (l, h) = bounds(t);
        for y in l[1].max(0.0) as usize..=(h[1].max(0.0) as usize).min(rows - 1 - 2 * ring) {
            // the span of the triangle within this row of cells
            let (y0, y1) = (y as f64, y as f64 + 1.0);
            let (mut a, mut b) = (f64::MAX, f64::MIN);
            for k in 0..3 {
                let (p, q) = (t[k], t[(k + 1) % 3]);
                for c in [y0, y1] {
                    if (p[1] - c) * (q[1] - c) < 0.0 {
                        let x = p[0] + (q[0] - p[0]) * (c - p[1]) / (q[1] - p[1]);
                        (a, b) = (a.min(x), b.max(x));
                    }
                }
                if p[1] >= y0 && p[1] <= y1 {
                    (a, b) = (a.min(p[0]), b.max(p[0]));
                }
            }
            if a > b {
                continue;
            }
            for yy in y..=y + 2 * ring {
                on[yy * w + a.max(0.0) as usize..=yy * w + (b.max(0.0) as usize + 2 * ring).min(w - 1)].fill(true);
            }
        }
    }
    let rows = on.chunks(w).map(|r| {
        let (mut runs, mut x) = (Vec::new(), 0);
        while x < w {
            let s = x;
            while x < w && r[x] {
                x += 1;
            }
            if x > s {
                runs.push((s, x - s));
            }
            x += 1;
        }
        runs
    }).collect();
    Stamp { w, rows }
}

/// A square of cells, a bit each: set where something is
struct Grid {
    n: usize,
    words: usize,
    bits: Vec<u64>,
    /// rooms' search: the lowest row that may still have one of w x h cells (what is set stays set)
    from: HashMap<(usize, usize), usize>,
    /// where the last chart with a box of w x h cells went: the next one, hardly larger, seldom finds a place far below it
    last: HashMap<(usize, usize), usize>,
}

impl Grid {
    fn new(n: usize) -> Grid {
        Grid { n, words: n / 64, bits: vec![0; n * (n / 64)], from: HashMap::new(), last: HashMap::new() }
    }

    fn row(&self, y: usize) -> &[u64] {
        &self.bits[y * self.words..(y + 1) * self.words]
    }

    fn set(&mut self, x: usize, y: usize, len: usize) {
        for c in x..x + len {
            self.bits[y * self.words + c / 64] |= 1 << (c % 64);
        }
    }

    /// The lowest and leftmost room of w x h cells
    fn room(&mut self, w: usize, h: usize) -> Option<(usize, usize)> {
        if w > self.n || h > self.n {
            return None;
        }
        let mut no = vec![0u64; self.words];
        for y in *self.from.get(&(w, h)).unwrap_or(&0)..=self.n - h {
            no.fill(0);
            for r in y..y + h {
                no.iter_mut().zip(self.row(r)).for_each(|(o, b)| *o |= b);
            }
            smear(&mut no, w);
            edge(&mut no, self.n, w);
            if let Some(x) = first(&no) {
                self.from.insert((w, h), y);
                return Some((x, y));
            }
        }
        self.from.insert((w, h), self.n);
        None
    }

    /// The lowest row up to `below`, and the leftmost place in it, where the stamp is clear of everything set
    fn place(&mut self, s: &Stamp, below: usize) -> Option<(usize, usize)> {
        if s.w > self.n || s.rows.len() > self.n {
            return None;
        }
        // no lower than where the largest box inside it has room
        let (w, h, up) = s.heart();
        let from = self.room(w, h)?.1.saturating_sub(up);
        let size = (s.w, s.rows.len());
        let from = from.max(self.last.get(&size).map_or(0, |y| y.saturating_sub(size.1)));
        let (mut no, mut run) = (vec![0u64; self.words], vec![0u64; self.words]);
        // the widest rows refuse the most places: they are tried first
        let mut order: Vec<usize> = (0..s.rows.len()).collect();
        order.sort_by_key(|&r| std::cmp::Reverse(s.rows[r].iter().map(|r| r.1).sum::<usize>()));
        'rows: for y in from..=(self.n - s.rows.len()).min(below) {
            no.fill(0);
            edge(&mut no, self.n, s.w);
            for &r in &order {
                let line = self.row(y + r);
                if line.iter().all(|w| *w == 0) {
                    continue;
                }
                for &(from, len) in &s.rows[r] {
                    run.copy_from_slice(line);
                    smear(&mut run, len);
                    or_down(&mut no, &run, from);
                }
                if no.iter().all(|w| *w == !0) {
                    continue 'rows;
                }
            }
            self.last.insert(size, y);
            return first(&no).map(|x| (x, y));
        }
        None
    }
}

/// The places from which `w` cells would reach past the edge
fn edge(no: &mut [u64], n: usize, w: usize) {
    for x in n - w + 1..n {
        no[x / 64] |= 1 << (x % 64);
    }
}

fn first(no: &[u64]) -> Option<usize> {
    no.iter().position(|w| *w != !0).map(|i| i * 64 + (!no[i]).trailing_zeros() as usize)
}

/// out |= bits >> by, toward lower x
fn or_down(out: &mut [u64], bits: &[u64], by: usize) {
    let (w, s) = (by / 64, by % 64);
    for i in 0..bits.len().saturating_sub(w) {
        let hi = if s > 0 && i + w + 1 < bits.len() { bits[i + w + 1] << (64 - s) } else { 0 };
        out[i] |= bits[i + w] >> s | hi;
    }
}

/// Each bit set where any of the `len` from it on was, by doubling
fn smear(bits: &mut [u64], len: usize) {
    let mut have = 1;
    while have < len {
        let by = have.min(len - have);
        let (w, s) = (by / 64, by % 64);
        // upwards: what is read is not written yet
        for i in 0..bits.len().saturating_sub(w) {
            let hi = if s > 0 && i + w + 1 < bits.len() { bits[i + w + 1] << (64 - s) } else { 0 };
            bits[i] |= bits[i + w] >> s | hi;
        }
        have += by;
    }
}

/// Up to this many cells across, a chart takes a box: its outline saves nothing, and a box's room is found at once
const CRUMB: f64 = 5.0;

/// Everything at this scale (cells a unit), where each chart goes; none when it does not fit
fn fit(charts: &[Vec<Tri>], boxes: &[(Map, P2)], order: &[usize], scale: f64, n: usize, thin: f64, ring: usize) -> Option<Vec<Map>> {
    let mut grid = Grid::new(n);
    let mut out = vec![STAY; charts.len()];
    for &i in order {
        // no chart thinner than `thin` cells: one that holds no texel's middle would show its neighbour's
        let (up, size) = &boxes[i];
        let f = size.map(|s| scale * (thin / (s * scale).max(thin / 64.0)).max(1.0));
        let h = [size[0] * f[0], size[1] * f[1]];
        let to = after(&[[f[0], 0.0, 0.0], [0.0, f[1], 0.0]], up);
        let quarter = |q: usize| -> (Map, P2) {
            match q {
                0 => (STAY, h),
                1 => ([[0.0, -1.0, h[1]], [1.0, 0.0, 0.0]], [h[1], h[0]]),
                2 => ([[-1.0, 0.0, h[0]], [0.0, -1.0, h[1]]], h),
                _ => ([[0.0, 1.0, 0.0], [-1.0, 0.0, h[0]]], [h[1], h[0]]),
            }
        };
        let (turn, x, y, inset) = if h[0].max(h[1]) <= CRUMB {
            // lying down; its ring on two sides only, the next one's is on the others
            let (turn, h) = quarter(usize::from(h[1] > h[0]));
            let cells = |x: f64| (x - 1e-6).ceil().max(1.0) as usize + ring;
            let (w, h) = (cells(h[0]), cells(h[1]));
            let (x, y) = grid.room(w, h)?;
            (y..y + h).for_each(|r| grid.set(x, r, w));
            (turn, x, y, 0)
        } else {
            let mut best: Option<(usize, (usize, usize), Stamp, Map)> = None;
            for q in 0..4 {
                let (turn, h) = quarter(q);
                let m = after(&turn, &to);
                let s = stamp(&charts[i].iter().map(|t| t.map(|p| go(&m, p))).collect::<Vec<_>>(), h, ring);
                let below = match &best {
                    Some(b) => match b.0.checked_sub(s.rows.len() + 1) {
                        Some(v) => v,
                        None => continue,
                    },
                    None => n,
                };
                if let Some(at) = grid.place(&s, below) {
                    best = Some((at.1 + s.rows.len(), at, s, turn));
                }
            }
            let (_, (x, y), s, turn) = best?;
            for (r, runs) in s.rows.iter().enumerate() {
                runs.iter().for_each(|&(from, len)| grid.set(x + from, y + r, len));
            }
            (turn, x, y, ring)
        };
        let k = 1.0 / n as f64;
        out[i] = after(&[[k, 0.0, (x + inset) as f64 * k], [0.0, k, (y + inset) as f64 * k]], &after(&turn, &to));
    }
    Some(out)
}

/// Where each chart goes in an atlas `size` texels a side, [0, 1] both ways, `gutter` texels between charts (half that
/// between crumbs): one density for all, the largest at which every chart finds a place. None: more charts than it has
/// places for
pub fn pack(charts: &[Vec<Tri>], size: usize, gutter: usize) -> Option<Vec<Map>> {
    let boxes: Vec<(Map, P2)> = charts.iter().map(|c| upright(c.as_flattened())).collect();
    let area: f64 = charts.iter().flatten().map(|t| area2(t).abs() * 0.5).sum();
    let big: Vec<f64> = boxes.iter().map(|(_, h)| h[0].max(h[1]) + h[0].min(h[1]) * 0.5).collect();
    let mut order: Vec<usize> = (0..charts.len()).collect();
    order.sort_by(|&a, &b| big[b].total_cmp(&big[a]).then(a.cmp(&b)));
    let n = (size / 2).clamp(256, 1024) / 64 * 64;
    let cells = n as f64 / size as f64; // a texel's
    let (thin, ring) = (2.0 * cells, (gutter as f64 / 2.0 * cells).ceil().max(1.0) as usize);
    let full = n as f64 / area.max(1e-18).sqrt();
    // many scales at once, then finer between the last that fits and the first that does not
    let (mut lo, mut hi, mut best) = (0.0, full, None);
    for round in 0..8 {
        const K: usize = 10;
        let from = if round == 0 { full * 0.5 } else { lo };
        let at: Vec<f64> = (0..K).map(|k| from + (hi - from) * (k as f64 + 0.5) / K as f64).collect();
        let mut got: Vec<Option<Vec<Map>>> = std::thread::scope(|t| {
            let (b, o) = (&boxes, &order);
            let h: Vec<_> = at.iter().map(|&s| t.spawn(move || fit(charts, b, o, s, n, thin, ring))).collect();
            h.into_iter().map(|h| h.join().ok().flatten()).collect()
        });
            match (0..K).rev().find(|k| got[*k].is_some()) {
            Some(k) => {
                (lo, best) = (at[k], got[k].take());
                if k + 1 < K {
                    hi = at[k + 1];
                }
            }
            None => hi = at[0],
        }
        if best.is_some() && hi - lo < lo * 0.01 {
            break;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(x: f64, y: f64, w: f64, h: f64) -> Vec<Tri> {
        vec![[[x, y], [x + w, y], [x + w, y + h]], [[x, y], [x + w, y + h], [x, y + h]]]
    }

    fn put(c: &[Tri], m: &Map) -> Vec<Tri> {
        c.iter().map(|t| t.map(|p| go(m, p))).collect()
    }

    #[test]
    fn walls_round_a_corner_swing_into_one() {
        // the second wall lies turned, far off: its left edge is the first one's right edge
        let walls = [quad(0.0, 0.0, 1.0, 1.0), quad(0.0, 0.0, 1.0, 1.0).iter().map(|t| t.map(|[x, y]| [7.0 - y, 3.0 + x])).collect()];
        let edge = || vec![Shared { charts: [0, 1], ends: [[[1.0, 0.0], [1.0, 1.0]], [[7.0, 3.0], [6.0, 3.0]]] }];
        let (group, map) = join(&walls, &edge(), 3.0);
        assert_eq!(group[0], group[1]);
        let all: Vec<P2> = (0..2).flat_map(|c| put(&walls[c], &map[c])).flatten().collect();
        let (l, h) = bounds(&all);
        let mut e = [h[0] - l[0], h[1] - l[1]];
        e.sort_by(f64::total_cmp);
        assert!((e[0] - 1.0).abs() < 1e-9 && (e[1] - 2.0).abs() < 1e-9, "{e:?}");
        assert!((0..2).flat_map(|c| put(&walls[c], &map[c])).all(|t| (area2(&t) - 1.0).abs() < 1e-9), "turned over or stretched");
        // not where it would grow past the bound, nor where the edge is longer on one side
        let (group, _) = join(&walls, &edge(), 0.5);
        assert_ne!(group[0], group[1]);
        let (group, _) = join(&walls, &[Shared { charts: [0, 1], ends: [[[1.0, 0.0], [1.0, 1.0]], [[7.0, 3.0], [6.2, 3.0]]] }], 3.0);
        assert_ne!(group[0], group[1]);
    }

    #[test]
    fn a_wall_is_not_swung_onto_another() {
        // three quarters round a point, and a fourth wall too wide for what is left
        let c = [quad(0.0, 0.0, 1.0, 1.0), quad(-1.0, 0.0, 1.0, 1.0), quad(-1.0, -1.0, 1.0, 1.0), quad(0.0, -1.5, 1.2, 1.0)];
        let s = |a: u32, b: u32, e: [P2; 2], f: [P2; 2]| Shared { charts: [a, b], ends: [e, f] };
        let down = [[0.0, 0.0], [0.0, 1.0]];
        let (group, map) = join(&c, &[s(0, 1, down, down), s(1, 2, [[-1.0, 0.0], [0.0, 0.0]], [[-1.0, 0.0], [0.0, 0.0]]), s(2, 3, [[0.0, -1.0], [0.0, 0.0]], [[0.0, -1.5], [0.0, -0.5]]),
                                      s(3, 0, [[0.0, -0.5], [1.0, -0.5]], [[0.0, 0.0], [1.0, 0.0]])], 9.0);
        let mut seen = Cells::default();
        for g in group.iter().collect::<HashSet<_>>() {
            seen.clear();
            for k in (0..4).filter(|k| group[*k] == *g) {
                let mut own = Cells::default();
                put(&c[k], &map[k]).iter().for_each(|t| covered(t, 0.05, |x| { own.insert(x); }));
                assert!(own.iter().all(|x| seen.insert(*x)), "chart {k} lies on another");
            }
        }
    }

    /// No texel belongs to two charts, every chart is inside, every one has a texel, and a frame's opening is used
    #[test]
    fn charts_pack_apart_and_inside_one_another() {
        let frame = [quad(0.0, 0.0, 10.0, 1.0), quad(0.0, 9.0, 10.0, 1.0), quad(0.0, 1.0, 1.0, 8.0), quad(9.0, 1.0, 1.0, 8.0)].concat();
        let mut c = vec![frame, quad(0.0, 0.0, 7.0, 7.0)];
        c.extend((0..20).map(|_| quad(0.0, 0.0, 0.9, 0.3)));
        c.extend((0..300).map(|k| quad(0.0, 0.0, 0.02 + k as f64 * 1e-4, 0.0005)));
        let at = pack(&c, 1024, 4).unwrap();
        let mut owner: HashMap<u64, usize> = HashMap::new();
        for (i, t) in c.iter().enumerate() {
            let t = put(t, &at[i]);
            let (l, h) = bounds(t.iter().flatten());
            assert!(l[0] >= 0.0 && l[1] >= 0.0 && h[0] <= 1.0 && h[1] <= 1.0, "{i}: {l:?} {h:?}");
            assert!((h[0] - l[0]).min(h[1] - l[1]) > 1.9 / 1024.0, "chart {i} may hold no texel's middle: {l:?} {h:?}");
            t.iter().for_each(|t| covered(t, 1.0 / 1024.0, |k| assert_eq!(*owner.entry(k).or_insert(i), i)));
        }
        let b = |i: usize| bounds(put(&c[i], &at[i]).iter().flatten().collect::<Vec<_>>());
        let (f, q) = (b(0), b(1));
        assert!(q.0[0] > f.0[0] && q.1[0] < f.1[0] && q.0[1] > f.0[1] && q.1[1] < f.1[1], "the square sits in the frame: {f:?} {q:?}");
    }

    #[test]
    fn a_stamps_heart_is_its_largest_box() {
        // an L three wide at its foot, and a cell apart from it
        let s = Stamp { w: 6, rows: vec![vec![(0, 2), (5, 1)], vec![(0, 2)], vec![(0, 2)], vec![(0, 5)], vec![(0, 5)]] };
        assert_eq!(s.heart(), (2, 5, 0));
        let s = Stamp { w: 6, rows: vec![vec![(0, 1)], vec![(0, 1)], vec![(1, 5)], vec![(1, 5)]] };
        assert_eq!(s.heart(), (5, 2, 2));
    }

    #[test]
    fn more_charts_than_places_is_said() {
        assert!(pack(&vec![quad(0.0, 0.0, 1.0, 1.0); 30_000], 256, 4).is_none());
    }
}
