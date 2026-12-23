//! Farthest point sampling on the CPU, as the kernels do it (pytorch3d's: start at row 0, each next pick the row
//! farthest from those taken by squared distance summed feature by feature, one rounding a step; the first row on
//! ties): `check` (stage `kernels`) holds the GPU's picks to it.

/// The squared distance of rows a and b of x [*, d], summed in order, one rounding a step (the kernels' sum)
fn dist2(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for (p, q) in a.iter().zip(b) {
        let e = p - q;
        s += e * e;
    }
    s
}

/// The first k picks of x [n, d] (k <= n), the plain walk
pub fn plain(x: &[f32], n: usize, d: usize, k: usize) -> Vec<i32> {
    let mut dist = vec![f32::MAX; n];
    let mut out = Vec::with_capacity(k);
    let mut cur = 0usize;
    for _ in 0..k {
        out.push(cur as i32);
        let sel = &x[cur * d..cur * d + d];
        let mut best = (-1.0f32, usize::MAX);
        for (p, dp) in dist.iter_mut().enumerate() {
            *dp = dist2(sel, &x[p * d..p * d + d]).min(*dp);
            if *dp > best.0 {
                best = (*dp, p);
            }
        }
        cur = best.1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_go_to_the_first_row() {
        // four corners of a square, each twice: every second pick has a tie
        let pts = [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
        let x: Vec<f32> = (0..8).flat_map(|i| pts[i % 4]).collect();
        let want = plain(&x, 8, 2, 8);
        assert_eq!(&want[..4], &[0, 3, 1, 2]);
        // then every distance is 0: row 0 again and again, as the kernels' first-row rule gives
        assert!(want[4..].iter().all(|&r| r == 0));
    }
}
