//! The pipeline's scheduler, diffusers' UniPCMultistepScheduler as Cosmos3-Nano's scheduler_config.json sets it:
//! karras sigmas between sigma_max 200 and sigma_min 0.147 (rho 7) mapped to flow sigmas s / (s + 1) (flow_shift has
//! no effect on that branch), the last sigma 0, x0 prediction from a flow velocity, solver order 2 with B(h) = e^h - 1
//! (bh2), the corrector on every step after the first, lower order at the end. The timestep the model sees is the
//! flow sigma x 1000 truncated to an integer (torch's int64 cast). Coefficients in float64 over the float32 sigmas.

/// The schedule of one run
#[derive(Clone, Debug)]
pub struct Schedule {
    /// n + 1 flow sigmas (float32 values), the last 0
    pub sigmas: Vec<f32>,
    /// n integer timesteps
    pub timesteps: Vec<i64>,
}

/// set_timesteps(n) of the shipped config
pub fn schedule(n: usize) -> Schedule {
    let (smin, smax, rho) = (0.147f64, 200.0f64, 7.0f64);
    let (lo, hi) = (smin.powf(1.0 / rho), smax.powf(1.0 / rho));
    let mut sigmas = Vec::with_capacity(n + 1);
    let mut timesteps = Vec::with_capacity(n);
    for i in 0..n {
        let ramp = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
        let s = (hi + ramp * (lo - hi)).powf(rho);
        let f = s / (s + 1.0);
        timesteps.push((f * 1000.0) as i64);
        sigmas.push(f as f32);
    }
    sigmas.push(0.0);
    Schedule { sigmas, timesteps }
}

/// The flow branch (use_karras_sigmas off, as nextcuda's Cosmos3-Edge card and the served defaults): sigmas
/// linspace(1, 1/1000, n + 1)[:-1] shifted by `shift` (s' = k s / (1 + (k - 1) s)), the first nudged under 1
pub fn schedule_flow(n: usize, shift: f64) -> Schedule {
    let mut sigmas = Vec::with_capacity(n + 1);
    let mut timesteps = Vec::with_capacity(n);
    for i in 0..n {
        let s = 1.0 + (1.0 / 1000.0 - 1.0) * i as f64 / n as f64;
        let mut f = shift * s / (1.0 + (shift - 1.0) * s);
        if i == 0 && (f - 1.0).abs() < 1e-6 {
            f -= 1e-6;
        }
        timesteps.push((f * 1000.0) as i64);
        sigmas.push(f as f32);
    }
    sigmas.push(0.0);
    Schedule { sigmas, timesteps }
}

fn lambda(sigma: f64) -> f64 {
    // alpha = 1 - sigma (flow): log(alpha) - log(sigma)
    (1.0 - sigma).ln() - sigma.ln()
}

/// UniPC's state for one latent (vision and sound each have their own, as the pipeline's deep copies)
pub struct UniPc {
    sig: Vec<f64>,
    n: usize,
    /// the converted outputs (x0) of the last two steps, oldest first
    outs: [Option<Vec<f32>>; 2],
    last: Option<Vec<f32>>,
    lower: usize,
    this_order: usize,
    pub step: usize,
}

impl UniPc {
    pub fn new(s: &Schedule) -> UniPc {
        UniPc { sig: s.sigmas.iter().map(|v| *v as f64).collect(), n: s.timesteps.len(), outs: [None, None], last: None, lower: 0, this_order: 1, step: 0 }
    }

    /// The (R, b) system of UniPC's B(h) update of `order` with the ratios rks (the last 1)
    fn rb(hh: f64, rks: &[f64], order: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
        let h_phi_1 = hh.exp_m1();
        let mut h_phi_k = h_phi_1 / hh - 1.0;
        let mut fact = 1.0f64;
        let b_h = hh.exp_m1();
        let mut r = Vec::new();
        let mut b = Vec::new();
        for i in 1..=order {
            r.push(rks.iter().map(|x| x.powi(i as i32 - 1)).collect::<Vec<f64>>());
            b.push(h_phi_k * fact / b_h);
            fact *= (i + 1) as f64;
            h_phi_k = h_phi_k / hh - 1.0 / fact;
        }
        (r, b)
    }

    /// One scheduler step: the model's velocity `v` at `sample` -> the next sample (both [n] float32)
    pub fn step(&mut self, v: &[f32], sample: &[f32]) -> Vec<f32> {
        let k = self.step;
        let sig = &self.sig;
        let s_k = sig[k];
        // x0 = sample - sigma v (flow_prediction)
        let x0: Vec<f32> = sample.iter().zip(v).map(|(x, v)| (*x as f64 - s_k * *v as f64) as f32).collect();
        // the corrector (UniC) of the last prediction, with this step's x0
        let mut sample = sample.to_vec();
        if k > 0 {
            if let (Some(last), Some(m0)) = (self.last.as_ref(), self.outs[1].as_ref()) {
                let order = self.this_order;
                let (st, ss0) = (sig[k], sig[k - 1]);
                let (at, lt, ls0) = (1.0 - st, lambda(st), lambda(ss0));
                let h = lt - ls0;
                let mut rks = Vec::new();
                let mut d1: Vec<(f64, &Vec<f32>)> = Vec::new();
                for i in 1..order {
                    let si = k - (i + 1);
                    let mi = self.outs[1 - i].as_ref().expect("an older output");
                    let rk = (lambda(sig[si]) - ls0) / h;
                    rks.push(rk);
                    d1.push((rk, mi));
                }
                rks.push(1.0);
                let hh = -h;
                let h_phi_1 = hh.exp_m1();
                let b_h = hh.exp_m1();
                let (r, b) = Self::rb(hh, &rks, order);
                let rhos_c: Vec<f64> = if order == 1 { vec![0.5] } else { solve(&r, &b) };
                let c0 = st / ss0;
                let c1 = at * h_phi_1;
                let cb = at * b_h;
                let rl = *rhos_c.last().unwrap_or(&0.5);
                for (i, o) in sample.iter_mut().enumerate() {
                    let m0i = m0[i] as f64;
                    let mut corr = 0.0f64;
                    for (j, (rk, mi)) in d1.iter().enumerate() {
                        corr += rhos_c[j] * ((mi[i] as f64 - m0i) / rk);
                    }
                    let d1t = x0[i] as f64 - m0i;
                    *o = (c0 * last[i] as f64 - c1 * m0i - cb * (corr + rl * d1t)) as f32;
                }
            }
        }
        self.outs[0] = self.outs[1].take();
        self.outs[1] = Some(x0);
        let this_order = 2usize.min(self.n - k).min(self.lower + 1);
        self.this_order = this_order;
        // the predictor (UniP)
        let m0 = self.outs[1].as_ref().expect("this step's output");
        let (st, ss0) = (sig[k + 1], sig[k]);
        let at = 1.0 - st;
        let ls0 = lambda(ss0);
        let lt = if st > 0.0 { lambda(st) } else { f64::INFINITY };
        let h = lt - ls0;
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = hh.exp_m1();
        let c0 = st / ss0;
        let mut out = vec![0f32; sample.len()];
        if this_order == 2 {
            let m1 = self.outs[0].as_ref().expect("the last step's output");
            let rk = (lambda(sig[k - 1]) - ls0) / h;
            let rho = 0.5f64;
            for i in 0..out.len() {
                let d1 = (m1[i] as f64 - m0[i] as f64) / rk;
                out[i] = (c0 * sample[i] as f64 - at * h_phi_1 * m0[i] as f64 - at * b_h * rho * d1) as f32;
            }
        } else {
            for i in 0..out.len() {
                out[i] = (c0 * sample[i] as f64 - at * h_phi_1 * m0[i] as f64) as f32;
            }
        }
        self.last = Some(sample);
        if self.lower < 2 {
            self.lower += 1;
        }
        self.step += 1;
        out
    }
}

#[allow(clippy::needless_range_loop)]
/// Gaussian elimination with partial pivoting (the 2 x 2 systems of order 2)
fn solve(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut m: Vec<Vec<f64>> = a.iter().zip(b).map(|(r, v)| r.iter().copied().chain(std::iter::once(*v)).collect()).collect();
    for c in 0..n {
        let p = (c..n).max_by(|x, y| m[*x][c].abs().total_cmp(&m[*y][c].abs())).unwrap_or(c);
        m.swap(c, p);
        for r in c + 1..n {
            let f = m[r][c] / m[c][c];
            for j in c..=n {
                m[r][j] -= f * m[c][j];
            }
        }
    }
    let mut x = vec![0f64; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|j| m[c][j] * x[j]).sum();
        x[c] = (m[c][n] - s) / m[c][c];
    }
    x
}

#[cfg(test)]
mod tests {
    #[test]
    fn karras_flow_sigmas_from_200_to_0147() {
        let s = super::schedule(35);
        assert_eq!(s.timesteps.len(), 35);
        assert_eq!(s.sigmas.len(), 36);
        assert!((s.sigmas[0] as f64 - 200.0 / 201.0).abs() < 1e-6);
        assert!((s.sigmas[34] as f64 - 0.147 / 1.147).abs() < 1e-6);
        assert_eq!(s.sigmas[35], 0.0);
        assert_eq!(s.timesteps[0], 995);
        assert_eq!(s.timesteps[34], 128);
    }

    /// against diffusers' UniPCMultistepScheduler on random velocities (C3_UNIPC=a JSON of its sigmas, inputs and
    /// outputs: docs/ports/cosmos3-nano.md)
    #[test]
    #[ignore]
    fn unipc_matches_diffusers() {
        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(std::env::var("C3_UNIPC").expect("C3_UNIPC")).expect("file")).expect("json");
        let f = |v: &serde_json::Value| v.as_array().expect("list").iter().map(|x| x.as_f64().expect("num") as f32).collect::<Vec<f32>>();
        let n = j["timesteps"].as_array().expect("t").len();
        let s = super::schedule(n);
        assert_eq!(s.sigmas, f(&j["sigmas"]));
        let mut u = super::UniPc::new(&s);
        let mut x = f(&j["x0"]);
        for i in 0..n {
            x = u.step(&f(&j["v"][i]), &x);
            let want = f(&j["x"][i]);
            let err = x.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 1e-4, "step {i}: {x:?} vs {want:?}");
        }
    }

    #[test]
    fn the_last_step_lands_on_x0() {
        // one step from sigma s to 0 is x0 = x - s v
        let s = super::schedule(1);
        let mut u = super::UniPc::new(&s);
        let out = u.step(&[1.0, -2.0], &[0.5, 0.25]);
        let sg = s.sigmas[0] as f64;
        assert!((out[0] as f64 - (0.5 - sg)).abs() < 1e-6);
        assert!((out[1] as f64 - (0.25 + 2.0 * sg)).abs() < 1e-6);
    }
}
