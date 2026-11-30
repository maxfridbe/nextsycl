//! Jeveration's own parts around the backbone (`jeveration.pt`'s "ema" dict): the decision tokens' inputs, drawn from
//! one random state, and the image head that turns their final hidden states into a code distribution at each of the
//! 128 positions.
//!
//! ```text
//!   random state: each position masked with p 0.6 (mask_emb) or a uniformly drawn code's standardised codebook row,
//!     then sqrt(1 - 0.1^2) state + 0.1 noise;  t = the masked share
//!   decision rows (into the backbone after the prompt) = z_in(state) + z_pos + t_mlp(t) + h_mlp(0)
//!   head: x = inp(h) + zin(state) + pos;  8 adaLN-Zero blocks of 2048 (16 heads, both ways, tanh GELU) on
//!     c = cond(t);  u = adaLN(x);  logits = code_head(out(u)) + code_wide(u)
//! ```
//!
//! The scalar MLPs (t, the condition, the adaLN vectors' inputs) run on the host; the head's blocks on the card in
//! float32.

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{Dt, Nsd};

use crate::weights::{silu, through_bf16, through_half, HostLin, Lin, Src, Up};

pub const CODES: usize = 128;
pub const CODE_DIM: usize = 64;
pub const CODEBOOK: usize = 8192;
const WIDTH: usize = 2048;
const HEADS: usize = 16;
const TIME_DIM: usize = 256;
const MASK_PROB: f32 = 0.6;
const NOISE: f32 = 0.1;
const EPS: f32 = 1e-6;

/// sines then cosines of t at frequencies 1 ... 1/10000 (dim / 2 of each)
fn sinusoid(t: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let f: Vec<f32> = (0..half).map(|i| (-(10000f32).ln() * i as f32 / half as f32).exp()).collect();
    f.iter().map(|w| (t * w).sin()).chain(f.iter().map(|w| (t * w).cos())).collect()
}

/// Linear, SiLU, Linear on the host
struct Mlp(HostLin, HostLin);

impl Mlp {
    fn load(s: &Src, p: &str) -> Result<Mlp> {
        Ok(Mlp(HostLin::load(s, &format!("{p}.0"))?, HostLin::load(s, &format!("{p}.2"))?))
    }
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let h: Vec<f32> = self.0.apply(x).into_iter().map(silu).collect();
        self.1.apply(&h)
    }
}

struct Block {
    qkv: Lin,
    proj: Lin,
    fc1: Lin,
    fc2: Lin,
    /// [6 x 2048, 512] with 1 added to the scales' biases: (shift, 1 + scale, gate) twice
    ada: Lin,
}

/// A draw of the random state: the state [128, 64] and its masked share
pub struct State {
    pub state: Vec<f32>,
    pub t: f32,
}

/// A small generator (xoshiro256**, seeded by splitmix64) for the random state and the code draws
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        Rng([next(), next(), next(), next()])
    }
    pub fn u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    /// uniform in [0, 1)
    pub fn uniform(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize % n
    }
    /// a standard normal (Box-Muller)
    pub fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

pub struct Head {
    /// the standardised codebook [8192, 64] ((half(codebook) - lat_mean) / lat_std) and the mask embedding [64]
    codebook_std: Vec<f32>,
    mask_emb: Vec<f32>,
    z_in: HostLin,
    z_pos: Vec<f32>,
    t_mlp: Mlp,
    /// h_mlp(0), the same for every draw
    h0: Vec<f32>,
    cond: Mlp,
    inp: Lin,
    zin: Lin,
    pos: DevBuf,
    blocks: Vec<Block>,
    /// [2 x 2048, 512], 1 added to the scale's bias
    ada_f: Lin,
    out: Lin,
    code_head: Lin,
    /// code_wide without its bias (code_head's carries both)
    code_wide: Lin,
    pub hidden: usize,
    pub bytes: usize,
}

impl Head {
    /// `s`: the checkpoint's "ema." tensors; `stats`: its top level (lat_mean, lat_std); `codebook` [8192, 64]: TA-TiTok's
    pub fn load(s: &Src, stats: &Src, codebook: &[f32], gpu: &Arc<Gpu>) -> Result<Head> {
        let mut up = Up { gpu, bytes: 0 };
        let mean = stats.f32_n("lat_mean", CODE_DIM)?;
        let std = stats.f32_n("lat_std", CODE_DIM)?;
        if codebook.len() != CODEBOOK * CODE_DIM {
            return Err(Error(format!("the codebook: {} values (8192 x 64 wanted)", codebook.len())));
        }
        let codebook_std = codebook.iter().enumerate().map(|(i, v)| (through_half(*v) - mean[i % CODE_DIM]) / std[i % CODE_DIM]).collect();
        let z_in = HostLin::load(s, "z_in")?;
        let hidden = z_in.n;
        let h_mlp = Mlp::load(s, "h_mlp.net")?;
        let h0 = h_mlp.apply(&sinusoid(0.0, TIME_DIM));
        let mut blocks = Vec::new();
        while s.has(&format!("head.blocks.{}.qkv.weight", blocks.len())) {
            let p = format!("head.blocks.{}.", blocks.len());
            let mut ab = s.f32_n(&format!("{p}ada.bias"), 6 * WIDTH)?;
            for i in 0..WIDTH {
                ab[WIDTH + i] += 1.0;
                ab[4 * WIDTH + i] += 1.0;
            }
            blocks.push(Block {
                qkv: up.lin(s, &format!("{p}qkv"))?,
                proj: up.lin(s, &format!("{p}proj"))?,
                fc1: up.lin(s, &format!("{p}mlp.0"))?,
                fc2: up.lin(s, &format!("{p}mlp.2"))?,
                ada: up.lin_of(&s.f32(&format!("{p}ada.weight"))?, Some(&ab), 6 * WIDTH, s.shape(&format!("{p}ada.weight"))?[1])?,
            });
        }
        if blocks.len() != 8 {
            return Err(Error(format!("the image head: {} blocks (8 wanted)", blocks.len())));
        }
        let mut fb = s.f32_n("head.ada_f.bias", 2 * WIDTH)?;
        for v in &mut fb[WIDTH..] {
            *v += 1.0;
        }
        let ada_f = up.lin_of(&s.f32("head.ada_f.weight")?, Some(&fb), 2 * WIDTH, s.shape("head.ada_f.weight")?[1])?;
        let ch = s.f32_n("code_head.bias", CODEBOOK)?;
        let cw = s.f32_n("code_wide.bias", CODEBOOK)?;
        let both: Vec<f32> = ch.iter().zip(&cw).map(|(a, b)| a + b).collect();
        let code_head = up.lin_of(&s.f32("code_head.weight")?, Some(&both), CODEBOOK, CODE_DIM)?;
        let code_wide = up.lin_of(&s.f32("code_wide.weight")?, None, CODEBOOK, WIDTH)?;
        Ok(Head {
            codebook_std,
            mask_emb: s.f32_n("mask_emb", CODE_DIM)?,
            z_in,
            z_pos: s.f32_n("z_pos", CODES * hidden)?,
            t_mlp: Mlp::load(s, "t_mlp.net")?,
            h0,
            cond: Mlp::load(s, "cond.net")?,
            inp: up.lin(s, "head.inp")?,
            zin: up.lin(s, "head.zin")?,
            pos: up.vec(s, "head.pos")?,
            blocks,
            ada_f,
            out: up.lin(s, "head.out")?,
            code_head,
            code_wide,
            hidden,
            bytes: up.bytes,
        })
    }

    /// One draw of the random state
    pub fn draw(&self, rng: &mut Rng) -> State {
        let mut state = vec![0f32; CODES * CODE_DIM];
        let mut masked = 0usize;
        let keep = (1.0 - NOISE * NOISE).sqrt();
        for r in 0..CODES {
            let m = rng.uniform() < MASK_PROB as f64;
            let code = rng.below(CODEBOOK);
            masked += m as usize;
            let src = if m { &self.mask_emb[..] } else { &self.codebook_std[code * CODE_DIM..(code + 1) * CODE_DIM] };
            for c in 0..CODE_DIM {
                state[r * CODE_DIM + c] = keep * src[c] + NOISE * rng.normal();
            }
        }
        State { state, t: masked as f32 / CODES as f32 }
    }

    /// The decision rows [128, hidden] the backbone reads after the prompt (rounded to bfloat16, as the reference puts
    /// them in the embeddings' type)
    pub fn decision_rows(&self, st: &State) -> Vec<f32> {
        let tc: Vec<f32> = self.t_mlp.apply(&sinusoid(st.t, TIME_DIM)).iter().zip(&self.h0).map(|(a, b)| a + b).collect();
        let z = self.z_in.apply_rows(&st.state, CODES);
        let h = self.hidden;
        (0..CODES * h).map(|i| {
            through_bf16(z[i] + self.z_pos[i] + tc[i % h])
        }).collect()
    }

    /// The code logits [128, 8192] (host) from the decision tokens' final hidden states hq [128, hidden] (card)
    pub fn logits(&self, nsd: &Nsd, hq: &DevBuf, st: &State) -> Result<Vec<f32>> {
        let gpu = &nsd.gpu;
        let p = |b: &DevBuf| b.ptr() as *const std::ffi::c_void;
        let n = CODES;
        // the condition: cond(t) from the masked share and four constants (0, 0, 0, 1); the adaLN layers read silu(c)
        let mut feats = sinusoid(st.t, TIME_DIM);
        for v in [0.0, 0.0, 0.0, 1.0] {
            feats.extend(sinusoid(v, TIME_DIM));
        }
        let c: Vec<f32> = self.cond.apply(&feats).into_iter().map(silu).collect();
        let cb = DevBuf::from_f32(gpu, &c)?;
        let x = DevBuf::f32(gpu, n * WIDTH)?;
        let tmp = DevBuf::f32(gpu, n * WIDTH)?;
        self.inp.run(nsd, p(hq), n, &x)?;
        let sb = DevBuf::from_f32(gpu, &st.state)?;
        self.zin.run(nsd, p(&sb), n, &tmp)?;
        let zeros = DevBuf::new(gpu, n * 4)?;
        zeros.fill(0)?;
        let z = p(&zeros).cast::<i32>();
        nsd.gate_add(x.ptr(), Dt::F32, n, WIDTH, p(&tmp), Dt::F32, z.cast(), std::ptr::null())?;
        nsd.gate_add(x.ptr(), Dt::F32, n, WIDTH, p(&self.pos), Dt::F32, z.cast(), std::ptr::null())?;
        let ada = DevBuf::f32(gpu, 6 * WIDTH)?;
        let h = DevBuf::f32(gpu, n * WIDTH)?;
        let qkv = DevBuf::f32(gpu, n * 3 * WIDTH)?;
        let att = DevBuf::f32(gpu, n * WIDTH)?;
        let mid = DevBuf::f32(gpu, n * 4 * WIDTH)?;
        let a = |i: usize| ada.fp().wrapping_add(i * WIDTH) as *const std::ffi::c_void;
        let d = WIDTH / HEADS;
        for b in &self.blocks {
            b.ada.run(nsd, p(&cb), 1, &ada)?;
            // h = LN(x) (1 + scale) + shift: the norm's weight and bias
            nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, a(1), a(0), EPS, h.ptr(), Dt::F32)?;
            b.qkv.run(nsd, p(&h), n, &qkv)?;
            let q = qkv.fp();
            nsd.attention(q.cast(), q.wrapping_add(WIDTH).cast(), q.wrapping_add(2 * WIDTH).cast(), Dt::F32, n, HEADS, d, 3 * WIDTH, att.ptr(), Dt::F32)?;
            b.proj.run(nsd, p(&att), n, &tmp)?;
            nsd.gate_add(x.ptr(), Dt::F32, n, WIDTH, p(&tmp), Dt::F32, z.cast(), a(2).cast())?;
            nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, a(4), a(3), EPS, h.ptr(), Dt::F32)?;
            b.fc1.run(nsd, p(&h), n, &mid)?;
            nsd.gelu(mid.ptr(), Dt::F32, n * 4 * WIDTH, true)?;
            b.fc2.run(nsd, p(&mid), n, &tmp)?;
            nsd.gate_add(x.ptr(), Dt::F32, n, WIDTH, p(&tmp), Dt::F32, z.cast(), a(5).cast())?;
        }
        self.ada_f.run(nsd, p(&cb), 1, &ada)?;
        let u = h;
        nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, a(1), a(0), EPS, u.ptr(), Dt::F32)?;
        let proj = DevBuf::f32(gpu, n * CODE_DIM)?;
        self.out.run(nsd, p(&u), n, &proj)?;
        let logits = DevBuf::f32(gpu, n * CODEBOOK)?;
        self.code_head.run(nsd, p(&proj), n, &logits)?;
        nsd.linear_acc(p(&u), Dt::F32, n, WIDTH, self.code_wide.w.ptr(), CODEBOOK, logits.ptr())?;
        logits.to_f32()
    }
}

/// One code a position, drawn from softmax(logits) [128, 8192]
pub fn sample(logits: &[f32], rng: &mut Rng) -> Vec<usize> {
    // the draws in row order first, then the rows in parallel (1M exponentials): the same codes as one row at a time
    let rows: Vec<&[f32]> = logits.chunks_exact(CODEBOOK).collect();
    let us: Vec<f64> = rows.iter().map(|_| rng.uniform()).collect();
    let one = |row: &[f32], u: f64| -> usize {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let w: Vec<f64> = row.iter().map(|v| ((v - m) as f64).exp()).collect();
        let total: f64 = w.iter().sum();
        let mut u = u * total;
        for (i, x) in w.iter().enumerate() {
            u -= x;
            if u < 0.0 {
                return i;
            }
        }
        CODEBOOK - 1
    };
    let mut out = vec![0usize; rows.len()];
    let per = rows.len().div_ceil(8).max(1);
    std::thread::scope(|sc| {
        for (i, chunk) in out.chunks_mut(per).enumerate() {
            let (rows, us, one) = (&rows, &us, &one);
            sc.spawn(move || {
                for (j, o) in chunk.iter_mut().enumerate() {
                    *o = one(rows[i * per + j], us[i * per + j]);
                }
            });
        }
    });
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn sinusoid_is_sines_then_cosines() {
        let s = super::sinusoid(0.0, 8);
        assert_eq!(s, vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
        let s = super::sinusoid(1.0, 4);
        assert!((s[0] - 1f32.sin()).abs() < 1e-7 && (s[1] - 0.01f32.sin()).abs() < 1e-7 && (s[2] - 1f32.cos()).abs() < 1e-7);
    }
}
