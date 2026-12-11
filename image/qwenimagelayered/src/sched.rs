//! The flow-matching Euler schedule as QwenImageLayeredPipeline sets it: sigmas from 1 down in even steps, shifted by the
//! dynamic `mu` of the picture's token count (time_shift_type linear, so sigma' = mu / (mu + 1 / sigma - 1)), timesteps =
//! 1000 sigma', a last sigma of 0; each step x += (sigma_next - sigma) v.

/// `mu` for a picture of `cond_tokens` tokens (the pipeline: sqrt(tokens / (256 x 256 / 16 / 16)))
pub fn mu(cond_tokens: usize) -> f64 {
    (cond_tokens as f64 / 256.0).sqrt()
}

/// The `steps` + 1 sigmas (the last 0): float32 values, as the scheduler keeps them
pub fn sigmas(steps: usize, mu: f64) -> Vec<f32> {
    let mut s: Vec<f32> = (0..steps)
        .map(|i| {
            // numpy.linspace(1.0, 0, steps + 1)[:-1], as float32
            let t = (1.0 - i as f64 / steps as f64) as f32 as f64;
            (mu / (mu + (1.0 / t - 1.0))) as f32
        })
        .collect();
    s.push(0.0);
    s
}

/// The timestep the transformer is shown for sigma
pub fn timestep(sigma: f32) -> f32 {
    sigma * 1000.0
}

/// The guided prediction: `u + scale (c - u)`, optionally rescaled to the conditional prediction's norm per token row of 64
pub fn combine(c: &[f32], u: &[f32], scale: f32, normalize: bool, row: usize) -> Vec<f32> {
    let mut o: Vec<f32> = c.iter().zip(u).map(|(c, u)| u + scale * (c - u)).collect();
    if normalize {
        for (orow, crow) in o.chunks_mut(row).zip(c.chunks(row)) {
            let cn = crow.iter().map(|x| x * x).sum::<f32>().sqrt();
            let on = orow.iter().map(|x| x * x).sum::<f32>().sqrt();
            let f = cn / on;
            orow.iter_mut().for_each(|x| *x *= f);
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_sigma_is_one_and_the_last_zero() {
        let s = sigmas(50, mu(1600));
        assert_eq!(s.len(), 51);
        assert!((s[0] - 1.0).abs() < 1e-6);
        assert_eq!(s[50], 0.0);
        assert!(s.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn mu_is_two_and_a_half_at_640() {
        assert!((mu(1600) - 2.5).abs() < 1e-12);
        // sigma 0.5 with mu 2.5 shifts to 2.5 / 3.5
        let s = sigmas(2, 2.5);
        assert!((s[1] as f64 - 2.5 / 3.5).abs() < 1e-6);
    }

    #[test]
    fn a_normalized_guidance_keeps_the_conditional_norm() {
        let c = [3.0f32, 4.0, 0.0, 1.0];
        let u = [0.0f32, 0.0, 1.0, 0.0];
        let o = combine(&c, &u, 4.0, true, 2);
        assert!((o[0].hypot(o[1]) - 5.0).abs() < 1e-5);
        assert!((o[2].hypot(o[3]) - 1.0).abs() < 1e-5);
        assert_eq!(combine(&c, &u, 1.0, false, 2), c.to_vec());
    }
}
