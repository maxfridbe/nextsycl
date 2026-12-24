//! The request's pieces outside the networks, each as the reference computes it: the prompt text (the pipeline's
//! duration suffix and the prompter's cleaning), the flow-match schedule (FlowMatchScheduler with extra_one_step, in
//! float32), and the starting noise - torch's CPU `randn` with a seeded generator (mt19937, its normal_fill), so a seed
//! gives the reference's own noise.

/// Python's round(x, 1): to one decimal, halves to even (on the float's exact value, as Python does)
pub fn round1(x: f64) -> f64 {
    let s = x * 10.0;
    let r = s.round();
    let v = if (s - s.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 { r - s.signum() } else { r };
    v / 10.0
}

/// html.unescape for the entities a prompt carries (named: amp, lt, gt, quot, apos, nbsp; numeric &#N; and &#xH;)
pub fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest.find(';').filter(|e| *e <= 10);
        let ent = end.map(|e| &rest[1..e]);
        let ch = ent.and_then(|e| match e {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some('\u{a0}'),
            _ if e.starts_with("#x") || e.starts_with("#X") => u32::from_str_radix(&e[2..], 16).ok().and_then(char::from_u32),
            _ if e.starts_with('#') => e[1..].parse::<u32>().ok().and_then(char::from_u32),
            _ => None,
        });
        match (ch, end) {
            (Some(c), Some(e)) => {
                out.push(c);
                rest = &rest[e + 1..];
            }
            _ => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The text the tokenizer is given: the pipeline's `"{prompt.strip()} duration: {seconds:.1f}s"` (when the suffix is
/// on), then the prompter's whitespace clean (html.unescape twice, runs of whitespace to one space, stripped; ftfy's
/// fix_text is not applied - it leaves plain text as it is)
pub fn prompt_text(prompt: &str, seconds: f64, suffix: bool) -> String {
    let p = prompt.trim();
    let t = if suffix { format!("{p} duration: {:.1}s", round1(seconds)) } else { p.to_string() };
    let t = unescape(&unescape(&t));
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// torch.linspace(start, end, steps) in float32 (ATen's CPU kernel: the first half from the start, the second from
/// the end)
pub fn linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    let half = steps / 2;
    (0..steps).map(|i| if i < half { start + step * i as f32 } else { end - step * (steps - i - 1) as f32 }).collect()
}

/// The sigmas of `steps` (sigma_max 1, sigma_min 0, extra_one_step: linspace(1, 0, steps + 1) without its last), shifted
/// s' = shift s / (1 + (shift - 1) s), in float32; the timesteps are the sigmas x 1000
pub fn sigmas(steps: usize, shift: f32) -> Vec<f32> {
    let mut s = linspace(1.0, 0.0, steps + 1);
    s.pop();
    s.into_iter().map(|x| shift * x / (1.0 + (shift - 1.0) * x)).collect()
}

/// torch's mt19937 (at::mt19937: the standard generator, seeded with the seed's low 32 bits)
pub struct Mt19937 {
    state: [u32; 624],
    i: usize,
}

impl Mt19937 {
    pub fn new(seed: u64) -> Mt19937 {
        let mut state = [0u32; 624];
        state[0] = (seed & 0xffff_ffff) as u32;
        for j in 1..624 {
            state[j] = 1_812_433_253u32.wrapping_mul(state[j - 1] ^ (state[j - 1] >> 30)).wrapping_add(j as u32);
        }
        Mt19937 { state, i: 624 }
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = (self.state[k] & 0x8000_0000) | (self.state[(k + 1) % 624] & 0x7fff_ffff);
                let mut v = self.state[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.state[k] = v;
            }
            self.i = 0;
        }
        let mut y = self.state[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }
}

/// torch.randn(n, generator=torch.Generator("cpu").manual_seed(seed)) in float32 for n >= 16: every value a uniform of
/// 24 bits first, then Box-Muller over blocks of 16 (values j and j + 8 from uniforms j and j + 8), the last 16 made
/// again from fresh uniforms when n is not a multiple of 16 (ATen's normal_fill)
pub fn torch_randn(seed: u64, n: usize) -> Vec<f32> {
    let mut g = Mt19937::new(seed);
    let uni = |g: &mut Mt19937| (g.next_u32() & 0x00ff_ffff) as f32 / 16_777_216.0;
    let mut d: Vec<f32> = (0..n).map(|_| uni(&mut g)).collect();
    let fill16 = |d: &mut [f32]| {
        for j in 0..8 {
            let u1 = 1.0 - d[j];
            let u2 = d[j + 8];
            let radius = (-2.0 * u1.ln()).sqrt();
            let theta = (2.0 * std::f64::consts::PI * u2 as f64) as f32;
            d[j] = radius * theta.cos();
            d[j + 8] = radius * theta.sin();
        }
    };
    let mut i = 0;
    while i + 16 <= n {
        fill16(&mut d[i..i + 16]);
        i += 16;
    }
    if !n.is_multiple_of(16) && n >= 16 {
        let tail = n - 16;
        for v in d[tail..].iter_mut() {
            *v = uni(&mut g);
        }
        fill16(&mut d[tail..]);
    }
    d
}

/// The starting latents of `frames` frames for `seed`: torch's noise of shape (1, 128, frames), as frames x 128
/// (token-major, the engine's layout)
pub fn noise(seed: u64, frames: usize) -> Vec<f32> {
    let c = 128;
    let n = torch_randn(seed, c * frames);
    let mut out = vec![0f32; n.len()];
    for ch in 0..c {
        for t in 0..frames {
            out[t * c + ch] = n[ch * frames + t];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_is_the_pipelines() {
        assert_eq!(prompt_text("  A dog barking loudly in a park. ", 10.0, true), "A dog barking loudly in a park. duration: 10.0s");
        assert_eq!(prompt_text("rain\n\n on  a &amp; roof", 2.25, true), "rain on a & roof duration: 2.2s");
        assert_eq!(prompt_text("x", 2.35, true), "x duration: 2.4s");
        assert_eq!(prompt_text("x &lt;b&gt; &#65;", 1.0, false), "x <b> A");
        assert_eq!(unescape("a & b &unknown; c"), "a & b &unknown; c");
    }

    #[test]
    fn the_schedule_is_the_schedulers() {
        let s = sigmas(10, 5.0);
        assert_eq!(s.len(), 10);
        assert_eq!(s[0], 1.0);
        // sigma 0.9 shifted: 4.5 / 4.6
        assert!((s[1] - 4.5 / 4.6).abs() < 1e-6);
        assert_eq!(linspace(1.0, 0.0, 11)[10], 0.0);
        assert_eq!(linspace(1.0, 0.0, 11)[5], 0.5);
    }

    #[test]
    fn mt19937_is_the_standard_one() {
        // std::mt19937 seeded with 5489: the 10000th output is 4123659995 (C++ [rand.predef])
        let mut g = Mt19937::new(5489);
        let mut v = 0;
        for _ in 0..10000 {
            v = g.next_u32();
        }
        assert_eq!(v, 4_123_659_995);
    }

    #[test]
    fn torchs_randn_for_seed_0() {
        // torch.randn(16, generator=torch.Generator().manual_seed(0))[:4] (torch 2.x CPU)
        let n = torch_randn(0, 16);
        let want = [-1.125_839_8, -1.152_360_2, -0.250_578_6, -0.433_878_8, 0.848_710_4, 0.692_009_15];
        for (a, b) in n.iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "{n:?}");
        }
        // a length that is not whole blocks of 16: the last 16 made again (seed 7, n 20: the last five)
        let n = torch_randn(7, 20);
        for (a, b) in n[15..].iter().zip([-1.359_769, -0.866_701_6, -0.564_006_7, -2.056_462_5, -0.356_722_53]) {
            assert!((a - b).abs() < 1e-6, "{n:?}");
        }
        // the pipeline's shape (1, 128, 1500), seed 0, token-major here
        let z = noise(0, 1500);
        assert!((z[0] + 1.125_839_8).abs() < 1e-6 && (z[128] + 1.152_360_2).abs() < 1e-6);
        assert!((z[1498 * 128 + 127] + 0.774_364_35).abs() < 1e-6 && (z[1499 * 128 + 127] - 1.089_775_4).abs() < 1e-6);
    }
}
