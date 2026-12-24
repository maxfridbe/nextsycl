//! The denoiser: MOSS-SoundEffect's `WanAudioModel` - Wan 2.1's 1.3B DiT (30 blocks of 1,536 features, 12 heads x 128,
//! an MLP of 8,960) over the DAC latents' frames as tokens (patch 1: a frame of 128 is a token), rotary positions in one
//! dimension.
//!
//! ```text
//!   t:      sinusoid(256) of the timestep -> time_embedding (Linear, SiLU, Linear) = t;  t_mod = time_projection(SiLU t) [6, 1536]
//!   ctx:    text_embedding (Linear 2048 -> 1536, GELU-tanh, Linear) of the 512 context rows
//!   tokens: patch_embedding (a 1x1 convolution 128 -> 1536) of the latents [T, 128]
//!   block:  (shift1, scale1, gate1, shift2, scale2, gate2) = modulation + t_mod
//!           x += gate1 * o(attention(rope(rms(q h)), rope(rms(k h)), v h)),  h = LN(x) (1 + scale1) + shift1
//!           x += o(attention(rms(q LN3(x)), rms(k ctx), v ctx))                (LN3 affine; no positions)
//!           x += gate2 * W2 gelu_tanh(W1 h),  h = LN(x) (1 + scale2) + shift2
//!   head:   (shift, scale) = modulation + t;  Linear(LN(x) (1 + scale) + shift) -> the velocity [T, 128]
//! ```
//!
//! The q / k RMS norms are over all 1,536 features (Wan's, not per head). The rotary positions are Wan's: theta 1e4 over
//! the whole head, on adjacent pairs (2i, 2i + 1); the shared kernel rotates the halves (i, 64 + i), so the self
//! attention's q and k rows (their weights, biases and norm weights) are reordered within each head at load - each
//! head's even features first, then its odd ones - which leaves q . k, and so the attention, unchanged.
//!
//! The matrices are 16-bit on the card (half by default; the checkpoint is float32), the residual stream float32, every
//! norm and modulation float32; the time embedding and the patch embedding are float32 products. The two guidance
//! branches (the prompt's context and the empty one's) run as one batch of 2 x T rows through the products and the self
//! attention; each attends to its own context, whose keys and values are made once a request.

use std::path::Path;
use std::sync::Arc;

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::nn::{at, f32_bytes, read_f32, silu, size_of, upload, Lin, Scratch, Shards, M, P};

pub const DIM: usize = 1536;
pub const HEADS: usize = 12;
pub const HEAD: usize = 128;
pub const FFN: usize = 8960;
pub const IN: usize = 128;
pub const TEXT: usize = 2048;
pub const FREQ: usize = 256;
/// context rows (the prompter's text_len)
pub const CTX: usize = 512;
const EPS: f32 = 1e-6;

struct Block {
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    norm_q: DevBuf,
    norm_k: DevBuf,
    cq: Lin,
    ck: Lin,
    cv: Lin,
    co: Lin,
    cnorm_q: DevBuf,
    cnorm_k: DevBuf,
    n3_w: DevBuf,
    n3_b: DevBuf,
    w1: Lin,
    w2: Lin,
    /// the block's modulation table [6, 1536] (host)
    modulation: Vec<f32>,
}

pub struct Dit {
    pub dt: Dt,
    blocks: Vec<Block>,
    patch: Lin,
    txt1: Lin,
    txt2: Lin,
    temb1: Lin,
    temb2: Lin,
    tproj: Lin,
    head: Lin,
    /// the head's modulation [2, 1536] (host)
    head_mod: Vec<f32>,
    pub bytes: u64,
}

/// A request's context on the card: each block's cross-attention keys (normed) and values for each branch,
/// [branch][block] -> ([CTX, 1536], [CTX, 1536]) in the DiT's type
pub struct Context {
    kv: Vec<Kv>,
}

/// One branch's cross-attention keys and values, a block each
pub type Kv = Vec<(DevBuf, DevBuf)>;

/// One step's conditioning: the timestep's t [1536] and t_mod [6 x 1536] (host, float32)
#[derive(Clone)]
pub struct Time {
    pub t: Vec<f32>,
    pub t_mod: Vec<f32>,
}

/// The order of each head's features after the reordering: new feature j of a head is old feature `rope_perm(j)`
/// (the even ones, then the odd ones)
pub fn rope_perm(j: usize) -> usize {
    let half = HEAD / 2;
    if j < half { 2 * j } else { 2 * (j - half) + 1 }
}

/// rows [n, k] reordered within each head (n = heads x 128)
fn permute_rows(w: &[f32], k: usize) -> Vec<f32> {
    let n = w.len() / k;
    let mut out = vec![0f32; w.len()];
    for r in 0..n {
        let (h, j) = (r / HEAD, r % HEAD);
        let src = h * HEAD + rope_perm(j);
        out[r * k..(r + 1) * k].copy_from_slice(&w[src * k..(src + 1) * k]);
    }
    out
}

/// Wan's rotary table for positions [0, n) as the shared kernel reads it (cos, sin per row and pair i): the angle
/// p x theta^(-2i / 128) in float64 (precompute_freqs_cis: torch.polar of float64), rounded to float32
pub fn rope_table(n: usize) -> Vec<f32> {
    let half = HEAD / 2;
    let inv: Vec<f64> = (0..half).map(|i| 1.0 / 10000f64.powf((2 * i) as f64 / HEAD as f64)).collect();
    let mut cs = Vec::with_capacity(n * HEAD);
    for p in 0..n {
        for f in &inv {
            let a = p as f64 * f;
            cs.push(a.cos() as f32);
            cs.push(a.sin() as f32);
        }
    }
    cs
}

/// sinusoidal_embedding_1d(256, t): [cos(t w_i), sin(t w_i)], w_i = 10000^(-i / 128), in float64 from the float32
/// timestep, rounded to float32
pub fn sinusoid(t: f32) -> Vec<f32> {
    let half = FREQ / 2;
    let mut cos = Vec::with_capacity(FREQ);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let a = t as f64 * 10000f64.powf(-(i as f64) / half as f64);
        cos.push(a.cos() as f32);
        sin.push(a.sin() as f32);
    }
    cos.extend(sin);
    cos
}

impl Dit {
    pub fn load(path: &Path, dt: Dt, gpu: &Arc<Gpu>) -> Result<Dit> {
        let w = Shards::open(&[path.to_path_buf()])?;
        let mut c = 0u64;
        let lin = |name: &str, dt: Dt, perm: bool, c: &mut u64| -> Result<Lin> {
            let shape = w.shape(&format!("{name}.weight"))?;
            let (n, k) = (shape[0] as usize, shape[1..].iter().product::<u64>() as usize);
            let mut wv = w.f32(&format!("{name}.weight"))?;
            let mut bv = w.f32(&format!("{name}.bias"))?;
            if perm {
                wv = permute_rows(&wv, k);
                bv = permute_rows(&bv, 1);
            }
            Lin::new(gpu, &wv, Some(&bv), n, k, dt, c)
        };
        let vec = |name: &str, perm: bool, c: &mut u64| -> Result<DevBuf> {
            let mut v = w.f32(name)?;
            if perm {
                v = permute_rows(&v, 1);
            }
            upload(gpu, f32_bytes(&v), c)
        };
        let mut blocks = Vec::new();
        for i in 0.. {
            let p = format!("blocks.{i}");
            if w.find(&format!("{p}.attn1.to_q.weight")).is_none() {
                break;
            }
            let modulation = w.f32(&format!("{p}.scale_shift_table"))?;
            if modulation.len() != 6 * DIM {
                return Err(Error(format!("{}: {p}.scale_shift_table has {} values, not 6 x {DIM}", path.display(), modulation.len())));
            }
            blocks.push(Block {
                q: lin(&format!("{p}.attn1.to_q"), dt, true, &mut c)?,
                k: lin(&format!("{p}.attn1.to_k"), dt, true, &mut c)?,
                v: lin(&format!("{p}.attn1.to_v"), dt, false, &mut c)?,
                o: lin(&format!("{p}.attn1.to_out.0"), dt, false, &mut c)?,
                norm_q: vec(&format!("{p}.attn1.norm_q.weight"), true, &mut c)?,
                norm_k: vec(&format!("{p}.attn1.norm_k.weight"), true, &mut c)?,
                cq: lin(&format!("{p}.attn2.to_q"), dt, false, &mut c)?,
                ck: lin(&format!("{p}.attn2.to_k"), dt, false, &mut c)?,
                cv: lin(&format!("{p}.attn2.to_v"), dt, false, &mut c)?,
                co: lin(&format!("{p}.attn2.to_out.0"), dt, false, &mut c)?,
                cnorm_q: vec(&format!("{p}.attn2.norm_q.weight"), false, &mut c)?,
                cnorm_k: vec(&format!("{p}.attn2.norm_k.weight"), false, &mut c)?,
                n3_w: vec(&format!("{p}.norm2.weight"), false, &mut c)?,
                n3_b: vec(&format!("{p}.norm2.bias"), false, &mut c)?,
                w1: lin(&format!("{p}.ffn.net.0.proj"), dt, false, &mut c)?,
                w2: lin(&format!("{p}.ffn.net.2"), dt, false, &mut c)?,
                modulation,
            });
            let b = blocks.last().expect("pushed");
            if b.q.n != DIM || b.q.k != DIM || b.w1.n != FFN {
                return Err(Error(format!("{}: block {i} is {} x {} with an MLP of {} ({DIM} x {DIM}, {FFN} expected)", path.display(), b.q.n, b.q.k, b.w1.n)));
            }
        }
        if blocks.is_empty() {
            return Err(Error(format!("{}: no DiT blocks (blocks.N.attn1.to_q.weight): not MOSS-SoundEffect's transformer", path.display())));
        }
        let head_mod = w.f32("scale_shift_table")?;
        if head_mod.len() != 2 * DIM {
            return Err(Error(format!("{}: scale_shift_table has {} values, not 2 x {DIM}", path.display(), head_mod.len())));
        }
        let patch = lin("patch_embedding", Dt::F32, false, &mut c)?;
        let txt1 = lin("condition_embedder.text_embedder.linear_1", dt, false, &mut c)?;
        if patch.k != IN || txt1.k != TEXT {
            return Err(Error(format!("{}: the patch embedding takes {} channels and the text embedder {} ({IN}, {TEXT} expected)", path.display(), patch.k, txt1.k)));
        }
        Ok(Dit {
            dt,
            patch,
            txt1,
            txt2: lin("condition_embedder.text_embedder.linear_2", dt, false, &mut c)?,
            temb1: lin("condition_embedder.time_embedder.linear_1", Dt::F32, false, &mut c)?,
            temb2: lin("condition_embedder.time_embedder.linear_2", Dt::F32, false, &mut c)?,
            tproj: lin("condition_embedder.time_proj", Dt::F32, false, &mut c)?,
            head: lin("proj_out", dt, false, &mut c)?,
            head_mod,
            blocks,
            bytes: c,
        })
    }

    pub fn layers(&self) -> usize {
        self.blocks.len()
    }

    /// Each timestep's t and t_mod (float32 products on the card, the SiLUs on the host)
    pub fn times(&self, nsd: &Nsd, s: &mut Scratch, timesteps: &[f32]) -> Result<Vec<Time>> {
        let n = timesteps.len();
        let g = nsd.gpu.clone();
        let sin: Vec<f32> = timesteps.iter().flat_map(|t| sinusoid(*t)).collect();
        let x = s.put(&g, "t_in", &sin)?;
        let h = s.get(&g, "t_h", n * DIM * 4)?;
        self.temb1.run(nsd, x, n, h, Dt::F32)?;
        let a: Vec<f32> = read_f32(s.buf("t_h"), n * DIM)?.into_iter().map(silu).collect();
        let a = s.put(&g, "t_a", &a)?;
        self.temb2.run(nsd, a, n, h, Dt::F32)?;
        let t = read_f32(s.buf("t_h"), n * DIM)?;
        let st: Vec<f32> = t.iter().map(|v| silu(*v)).collect();
        let a = s.put(&g, "t_a", &st)?;
        let m = s.get(&g, "t_mod", n * 6 * DIM * 4)?;
        self.tproj.run(nsd, a, n, m, Dt::F32)?;
        let tm = read_f32(s.buf("t_mod"), n * 6 * DIM)?;
        Ok((0..n).map(|i| Time { t: t[i * DIM..(i + 1) * DIM].to_vec(), t_mod: tm[i * 6 * DIM..(i + 1) * 6 * DIM].to_vec() }).collect())
    }

    /// The text embedding of a context (float32 [CTX, 2048] on the host) and each block's cross keys and values
    pub fn context_branch(&self, nsd: &Nsd, s: &mut Scratch, ctx: &[f32]) -> Result<(Kv, Vec<f32>)> {
        if ctx.len() != CTX * TEXT {
            return Err(Error(format!("a context of {} values ({CTX} x {TEXT} expected)", ctx.len())));
        }
        let g = nsd.gpu.clone();
        let e = size_of(self.dt);
        let cin = s.get(&g, "c_in", CTX * TEXT * e)?;
        s.buf("c_in").write(0, &crate::nn::bytes_as(ctx, self.dt))?;
        let h = s.get(&g, "c_h", CTX * DIM * e)?;
        self.txt1.run(nsd, cin, CTX, h, self.dt)?;
        nsd.gelu(h, self.dt, CTX * DIM, true)?;
        let emb = s.get(&g, "c_emb", CTX * DIM * 4.max(e))?;
        self.txt2.run(nsd, h, CTX, emb, Dt::F32)?;
        let emb_host = read_f32(s.buf("c_emb"), CTX * DIM)?;
        let embd = s.get(&g, "c_embd", CTX * DIM * e)?;
        s.buf("c_embd").write(0, &crate::nn::bytes_as(&emb_host, self.dt))?;
        let tmp = s.get(&g, "c_tmp", CTX * DIM * e)?;
        let mut out = Vec::with_capacity(self.blocks.len());
        for b in &self.blocks {
            let k = DevBuf::new(&g, CTX * DIM * e)?;
            let v = DevBuf::new(&g, CTX * DIM * e)?;
            b.ck.run(nsd, embd, CTX, tmp, self.dt)?;
            nsd.rms_norm_mod(tmp, self.dt, CTX, DIM, b.cnorm_k.ptr(), EPS, none(), none(), none(), k.ptr(), self.dt)?;
            b.cv.run(nsd, embd, CTX, v.ptr(), self.dt)?;
            out.push((k, v));
        }
        Ok((out, emb_host))
    }

    pub fn context(&self, nsd: &Nsd, s: &mut Scratch, branches: &[&[f32]]) -> Result<Context> {
        let mut kv = Vec::new();
        for c in branches {
            kv.push(self.context_branch(nsd, s, c)?.0);
        }
        Ok(Context { kv })
    }

    /// The velocity of each branch for latents `x` (float32 [T, 128], the same for every branch) at `time`: float32
    /// [branches, T, 128] on the host. `dump`: the intermediate states of branch 0 (patch, block 0, the last block,
    /// the head) for a check
    pub fn forward(&self, nsd: &Nsd, s: &mut Scratch, ctx: &Context, x: &[f32], time: &Time, dump: Option<&mut Vec<(String, Vec<f32>)>>) -> Result<Vec<f32>> {
        let t = x.len() / IN;
        let nb = ctx.kv.len();
        let r = nb * t;
        let (g, dt, e) = (nsd.gpu.clone(), self.dt, size_of(self.dt));
        let lat = s.put(&g, "x_lat", x)?;
        let xs = s.get(&g, "x", r * DIM * 4)?;
        for b in 0..nb {
            self.patch.run(nsd, lat, t, at(xs, b * t * DIM * 4), Dt::F32)?;
        }
        let mut dump = dump;
        let snap = |name: &str, s: &Scratch, dump: &mut Option<&mut Vec<(String, Vec<f32>)>>| -> Result<()> {
            if let Some(d) = dump.as_deref_mut() {
                d.push((name.to_string(), read_f32(s.buf("x"), t * DIM)?));
            }
            Ok(())
        };
        snap("x0", s, &mut dump)?;
        // the rotary table, repeated for each branch's rows
        let mut cs = rope_table(t);
        let one = cs.clone();
        for _ in 1..nb {
            cs.extend_from_slice(&one);
        }
        let cs = s.put(&g, "cs", &cs)?;
        // the modulations of every block for this timestep: shift1, 1 + scale1, gate1, shift2, 1 + scale2, gate2
        let mut mods = Vec::with_capacity(self.blocks.len() * 6 * DIM);
        for blk in &self.blocks {
            for (j, (m, tm)) in blk.modulation.iter().zip(&time.t_mod).enumerate() {
                let one_plus = matches!(j / DIM, 1 | 4);
                mods.push(m + tm + if one_plus { 1.0 } else { 0.0 });
            }
        }
        let mods = s.put(&g, "mods", &mods)?;
        let h = s.get(&g, "h", r * DIM * e)?;
        let q = s.get(&g, "q", r * DIM * e)?;
        let k = s.get(&g, "k", r * DIM * e)?;
        let v = s.get(&g, "v", r * DIM * e)?;
        let q2 = s.get(&g, "q2", r * DIM * e)?;
        let k2 = s.get(&g, "k2", r * DIM * e)?;
        let o = s.get(&g, "o", r * DIM * e)?;
        let y = s.get(&g, "y", r * DIM * e)?;
        let f = s.get(&g, "f", r * FFN * e)?;
        let row = DIM * e;
        let last = self.blocks.len() - 1;
        for (i, blk) in self.blocks.iter().enumerate() {
            let mv = |j: usize| -> P { at(mods, ((i * 6 + j) * DIM) * 4) as P };
            nsd.layer_norm(xs, Dt::F32, r, DIM, mv(1), mv(0), EPS, h, dt)?;
            blk.q.run(nsd, h, r, q, dt)?;
            blk.k.run(nsd, h, r, k, dt)?;
            blk.v.run(nsd, h, r, v, dt)?;
            nsd.rms_norm_mod(q, dt, r, DIM, blk.norm_q.ptr(), EPS, none(), none(), none(), q2, dt)?;
            nsd.rms_norm_mod(k, dt, r, DIM, blk.norm_k.ptr(), EPS, none(), none(), none(), k2, dt)?;
            nsd.rope(q2, dt, r, HEADS, HEAD, DIM, cs, HEAD)?;
            nsd.rope(k2, dt, r, HEADS, HEAD, DIM, cs, HEAD)?;
            nsd.attention_batch(q2, k2, v, dt, nb, t, HEADS, HEAD, DIM, o, dt)?;
            blk.o.run(nsd, o, r, y, dt)?;
            nsd.gate_add(xs, Dt::F32, r, DIM, y, dt, none(), mv(2))?;
            nsd.layer_norm(xs, Dt::F32, r, DIM, blk.n3_w.ptr(), blk.n3_b.ptr(), EPS, h, dt)?;
            blk.cq.run(nsd, h, r, q, dt)?;
            nsd.rms_norm_mod(q, dt, r, DIM, blk.cnorm_q.ptr(), EPS, none(), none(), none(), q2, dt)?;
            for (b, kv) in ctx.kv.iter().enumerate() {
                let (ck, cv) = &kv[i];
                nsd.attention_qk(at(q2, b * t * row), t, DIM, ck.ptr(), cv.ptr(), CTX, DIM, dt, HEADS, HEAD, at(o, b * t * row), dt)?;
            }
            blk.co.run(nsd, o, r, y, dt)?;
            nsd.gate_add(xs, Dt::F32, r, DIM, y, dt, none(), none())?;
            nsd.layer_norm(xs, Dt::F32, r, DIM, mv(4), mv(3), EPS, h, dt)?;
            ffn(nsd, blk, h, r, f, y, dt)?;
            nsd.gate_add(xs, Dt::F32, r, DIM, y, dt, none(), mv(5))?;
            if i == 0 {
                snap("blk0", s, &mut dump)?;
            }
            if i == last {
                snap("blk_last", s, &mut dump)?;
            }
        }
        // the head: LN(x) (1 + scale) + shift, (shift, scale) = modulation + t
        let hm: Vec<f32> = (0..2 * DIM).map(|j| self.head_mod[j] + time.t[j % DIM] + if j >= DIM { 1.0 } else { 0.0 }).collect();
        let hm = s.put(&g, "hmod", &hm)?;
        nsd.layer_norm(xs, Dt::F32, r, DIM, at(hm, DIM * 4) as P, hm as P, EPS, h, dt)?;
        let out = s.get(&g, "out", r * IN * 4)?;
        self.head.run(nsd, h, r, out, Dt::F32)?;
        let v = read_f32(s.buf("out"), r * IN)?;
        if let Some(d) = dump {
            d.push(("head0".into(), v[..t * IN].to_vec()));
        }
        Ok(v)
    }
}

/// y = W2 gelu_tanh(W1 h) over r rows (the hidden layer [r, 8960] in the DiT's type)
fn ffn(nsd: &Nsd, blk: &Block, h: M, r: usize, f: M, y: M, dt: Dt) -> Result<()> {
    blk.w1.run(nsd, h, r, f, dt)?;
    nsd.gelu(f, dt, r * FFN, true)?;
    blk.w2.run(nsd, f, r, y, dt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rope_reordering_puts_evens_first() {
        assert_eq!((0..4).map(rope_perm).collect::<Vec<_>>(), vec![0, 2, 4, 6]);
        assert_eq!(rope_perm(64), 1);
        assert_eq!(rope_perm(127), 127);
        let mut seen = [false; HEAD];
        for j in 0..HEAD {
            seen[rope_perm(j)] = true;
        }
        assert!(seen.iter().all(|s| *s));
        // rows of a second head move within it
        let w: Vec<f32> = (0..2 * HEAD).map(|i| i as f32).collect();
        let p = permute_rows(&w, 1);
        assert_eq!((p[0], p[1], p[64], p[128], p[129], p[192]), (0.0, 2.0, 1.0, 128.0, 130.0, 129.0));
    }

    #[test]
    fn the_tables_are_wans() {
        let cs = rope_table(2);
        assert_eq!((cs[0], cs[1]), (1.0, 0.0));
        assert!((cs[128] - 1f32.cos()).abs() < 1e-7 && (cs[129] - 1f32.sin()).abs() < 1e-7);
        let s = sinusoid(1000.0);
        assert_eq!(s.len(), FREQ);
        assert!((s[0] - (1000f64.cos() as f32)).abs() < 1e-7 && (s[128] - (1000f64.sin() as f32)).abs() < 1e-7);
        // the last frequency: 10000^(-127 / 128)
        assert!((s[127] - ((1000.0 * 10000f64.powf(-127.0 / 128.0)).cos() as f32)).abs() < 1e-7);
    }
}
