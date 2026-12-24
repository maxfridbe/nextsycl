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
//! the whole head, on adjacent pairs (2i, 2i + 1); the kernels rotate the halves (i, 64 + i), so the self attention's q
//! and k rows (their weights, biases and norm weights) are reordered within each head at load - each head's even
//! features first, then its odd ones - which leaves q . k, and so the attention, unchanged.
//!
//! The matrices are 16-bit on the card (half by default; the checkpoint is float32) or, as an option, int8 rows (the
//! step's products; the context's keys and values stay half), the residual stream float32, every norm and modulation
//! float32; the time embedding and the patch embedding are float32 products. The two guidance branches (the prompt's
//! context and the empty one's) run as one batch of 2 x T rows through the products and the self attention; each
//! attends to its own context, whose keys and values are made once a request.
//!
//! A step's kernels (`Plan`): with the silo (half matrices) the q k v product is one, the products' GELU and gated
//! residual adds are their epilogues, the layer norms a sub-group a row and the q / k norms with the rotary positions
//! one pass (kernels/audio/mosssfx/silo/dit.cpp); without it the shared nsd kernels, a pass each. The self-attention
//! runs through the flash kernel a branch at a time (nsd_attention_qk, reading q k v where the product left them) or
//! oneDNN's batched one; the step can be recorded once a request as a command graph and replayed (an option: no faster on
//! the B65, where the step's device work hides its launches).

use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};

use nextsycl_audio::{Error, Result};
use nextsycl_core::{DevBuf, Gpu};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::ffi::{self, Silo};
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

/// How a step runs (made at load from the options; lib.rs)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// the activations' (and 16-bit matrices') type
    pub dt: Dt,
    /// the step's matrices as int8 rows (the activations half, quantized a row at a time)
    pub int8: bool,
    /// the silo's step kernels (half activations only)
    pub silo: bool,
    /// the self-attention through nsd_attention_qk a branch at a time (the flash kernel) instead of the batched kernel
    pub flash: bool,
    /// the step recorded as a command graph once a request and replayed (needs the silo's library)
    pub graph: bool,
}

/// The self-attention's q k v: three products (the shared path), or one of 4,608 (the silo's)
enum Qkv {
    Split(Box<[Lin; 3]>),
    Fused(Lin),
}

struct Block {
    qkv: Qkv,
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

/// The command graph of a request's step (`Plan::graph`): warming (the first step runs as it is, making every
/// primitive and scratch buffer), recorded at the second and replayed after; off for good when recording fails
enum Graph {
    Warm,
    Record,
    Ready(GraphExec),
    Failed,
}

struct GraphExec {
    exec: *mut c_void,
    silo: &'static Silo,
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        // SAFETY: made by graph_end, freed once (after the queue's work: the engine syncs every step's result).
        unsafe { (self.silo.graph_free)(self.exec) };
    }
}

// SAFETY: the executable graph is used only under the engine's one-request-at-a-time lock.
unsafe impl Send for GraphExec {}

pub struct Dit {
    pub dt: Dt,
    pub plan: Plan,
    silo: Option<&'static Silo>,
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
    /// NS_MSFX_PROFILE: (steps, seconds in each of PARTS) since the last report
    pub profile: Option<Mutex<(usize, [f64; PARTS.len()])>>,
    graph: Mutex<Graph>,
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

/// Wan's rotary table for positions [0, n) as the kernels read it (cos, sin per row and pair i): the angle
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

/// Where a product's result goes: a 16-bit buffer, the same through GELU-tanh, or added (times a gate, float32 [n] or
/// null) into the float32 residual stream (`tmp`: the 16-bit product first, when the epilogue is not fused)
enum Out {
    Half(M),
    Gelu(M),
    Resid { x: M, gate: P, tmp: M },
}

/// A step's buffers on the card (all sized before the step runs: a recorded graph names them)
struct Bufs {
    t: usize,
    nb: usize,
    lat: M,
    xs: M,
    cs: M,
    mods: M,
    hm: M,
    h: M,
    /// fused: [r, 4608]; split: q, k, v, q2, k2
    qkv: M,
    q: M,
    k: M,
    v: M,
    q2: M,
    k2: M,
    cq: M,
    o: M,
    y: M,
    f: M,
    out: M,
}

impl Dit {
    pub fn load(path: &Path, plan: Plan, gpu: &Arc<Gpu>) -> Result<Dit> {
        let dt = plan.dt;
        let silo = if plan.silo || plan.graph { ffi::silo().map_err(|e| Error(e.0))? } else { None };
        if (plan.silo || plan.graph) && silo.is_none() {
            return Err(Error("the DiT's silo kernels asked for, and no mosssfx silo".into()));
        }
        if plan.silo && dt != Dt::F16 {
            return Err(Error("the DiT's silo kernels take half activations".into()));
        }
        let w = Shards::open(&[path.to_path_buf()])?;
        let mut c = 0u64;
        // a matrix [n, k] and its bias, the rows reordered within heads (`perm`)
        let read = |name: &str, perm: bool| -> Result<(Vec<f32>, Vec<f32>, usize, usize)> {
            let shape = w.shape(&format!("{name}.weight"))?;
            let (n, k) = (shape[0] as usize, shape[1..].iter().product::<u64>() as usize);
            let mut wv = w.f32(&format!("{name}.weight"))?;
            let mut bv = w.f32(&format!("{name}.bias"))?;
            if perm {
                wv = permute_rows(&wv, k);
                bv = permute_rows(&bv, 1);
            }
            Ok((wv, bv, n, k))
        };
        let lin = |name: &str, dt: Dt, perm: bool, c: &mut u64| -> Result<Lin> {
            let (wv, bv, n, k) = read(name, perm)?;
            Lin::new(gpu, &wv, Some(&bv), n, k, dt, c)
        };
        // a step's product: int8 rows when the plan says
        let step_lin = |wv: &[f32], bv: &[f32], n: usize, k: usize, c: &mut u64| -> Result<Lin> {
            if plan.int8 { Lin::int8(gpu, wv, Some(bv), n, k, c) } else { Lin::new(gpu, wv, Some(bv), n, k, dt, c) }
        };
        let step = |name: &str, c: &mut u64| -> Result<Lin> {
            let (wv, bv, n, k) = read(name, false)?;
            step_lin(&wv, &bv, n, k, c)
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
            let (qw, qb, qn, qk) = read(&format!("{p}.attn1.to_q"), true)?;
            let (kw, kb, kn, _) = read(&format!("{p}.attn1.to_k"), true)?;
            let (vw, vb, vn, _) = read(&format!("{p}.attn1.to_v"), false)?;
            if qn != DIM || qk != DIM || kn != DIM || vn != DIM {
                return Err(Error(format!("{}: block {i}'s q / k / v are not {DIM} x {DIM}", path.display())));
            }
            let qkv = if plan.silo {
                Qkv::Fused(step_lin(&[qw, kw, vw].concat(), &[qb, kb, vb].concat(), 3 * DIM, DIM, &mut c)?)
            } else {
                Qkv::Split(Box::new([step_lin(&qw, &qb, DIM, DIM, &mut c)?, step_lin(&kw, &kb, DIM, DIM, &mut c)?, step_lin(&vw, &vb, DIM, DIM, &mut c)?]))
            };
            blocks.push(Block {
                qkv,
                o: step(&format!("{p}.attn1.to_out.0"), &mut c)?,
                norm_q: vec(&format!("{p}.attn1.norm_q.weight"), true, &mut c)?,
                norm_k: vec(&format!("{p}.attn1.norm_k.weight"), true, &mut c)?,
                cq: step(&format!("{p}.attn2.to_q"), &mut c)?,
                ck: lin(&format!("{p}.attn2.to_k"), dt, false, &mut c)?,
                cv: lin(&format!("{p}.attn2.to_v"), dt, false, &mut c)?,
                co: step(&format!("{p}.attn2.to_out.0"), &mut c)?,
                cnorm_q: vec(&format!("{p}.attn2.norm_q.weight"), false, &mut c)?,
                cnorm_k: vec(&format!("{p}.attn2.norm_k.weight"), false, &mut c)?,
                n3_w: vec(&format!("{p}.norm2.weight"), false, &mut c)?,
                n3_b: vec(&format!("{p}.norm2.bias"), false, &mut c)?,
                w1: step(&format!("{p}.ffn.net.0.proj"), &mut c)?,
                w2: step(&format!("{p}.ffn.net.2"), &mut c)?,
                modulation,
            });
            let b = blocks.last().expect("pushed");
            if b.w1.n != FFN || b.w1.k != DIM {
                return Err(Error(format!("{}: block {i} has an MLP of {} x {} ({FFN} x {DIM} expected)", path.display(), b.w1.n, b.w1.k)));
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
            plan,
            silo,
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
            profile: None,
            graph: Mutex::new(Graph::Warm),
        })
    }

    pub fn layers(&self) -> usize {
        self.blocks.len()
    }

    /// What the step runs on, in words (the load's log)
    pub fn describe(&self) -> String {
        let m = if self.plan.int8 { "int8 rows" } else if self.dt == Dt::F16 { "half" } else { "bfloat16" };
        format!("{m}; {} kernels, self-attention {}{}", if self.plan.silo { "the silo's" } else { "the shared" }, if self.plan.flash { "flash" } else { "batched" },
                if self.plan.graph { ", the step a command graph" } else { "" })
    }

    /// A new request: its step's graph is recorded again (its context's keys and values are new buffers)
    pub fn new_request(&self) {
        if let Ok(mut g) = self.graph.lock() {
            if !matches!(*g, Graph::Failed) {
                *g = Graph::Warm;
            }
        }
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

    /// The silo's ops when the step uses its kernels
    fn sk(&self) -> Option<&'static Silo> {
        self.silo.filter(|_| self.plan.silo)
    }

    /// A product into `out` (its epilogue fused when the silo's product takes this half matrix, else a pass after it)
    fn product(&self, nsd: &Nsd, l: &Lin, x: P, m: usize, out: Out) -> Result<()> {
        if let (Some(k), None) = (self.sk(), &l.scale) {
            let (o, odt, epi, gate) = match out {
                Out::Half(o) => (o, 1, ffi::PLAIN, none()),
                Out::Gelu(o) => (o, 1, ffi::GELU, none()),
                Out::Resid { x, gate, .. } => (x, 0, ffi::RESID, gate),
            };
            let bias = l.b.as_ref().map_or(std::ptr::null(), |b| b.fp());
            // SAFETY: device buffers of the sizes named (x [m, k], w [n, k], out [m, n]).
            let rc = unsafe { (k.linear)(nsd.gpu.raw(), x, m as i64, l.k as i64, l.w.ptr(), l.n as i64, bias, o, odt, epi, gate.cast()) };
            return ffi::check(rc, "the silo's product").map_err(|e| Error(e.0));
        }
        match out {
            Out::Half(o) => l.run(nsd, x, m, o, self.dt),
            Out::Gelu(o) => {
                l.run(nsd, x, m, o, self.dt)?;
                nsd.gelu(o, self.dt, m * l.n, true)
            }
            Out::Resid { x: xs, gate, tmp } => {
                l.run(nsd, x, m, tmp, self.dt)?;
                nsd.gate_add(xs, Dt::F32, m, l.n, tmp, self.dt, none(), gate)
            }
        }
    }

    /// out (16-bit) = LN(x float32 [m, 1536]) * w + b
    fn ln(&self, nsd: &Nsd, x: M, m: usize, w: P, b: P, out: M) -> Result<()> {
        match self.sk() {
            Some(k) => {
                // SAFETY: device buffers of the sizes named.
                let rc = unsafe { (k.ln)(nsd.gpu.raw(), x.cast(), m as i64, DIM as i64, EPS, w.cast(), b.cast(), out) };
                ffi::check(rc, "the silo's layer norm").map_err(|e| Error(e.0))
            }
            None => nsd.layer_norm(x, Dt::F32, m, DIM, w, b, EPS, out, self.dt),
        }
    }

    /// The velocity of each branch for latents `x` (float32 [T, 128], the same for every branch) at `time`: float32
    /// [branches, T, 128] on the host. `dump`: the intermediate states of branch 0 (patch, block 0, the last block,
    /// the head) for a check
    pub fn forward(&self, nsd: &Nsd, s: &mut Scratch, ctx: &Context, x: &[f32], time: &Time, dump: Option<&mut Vec<(String, Vec<f32>)>>) -> Result<Vec<f32>> {
        let t = x.len() / IN;
        let nb = ctx.kv.len();
        let r = nb * t;
        let (g, e) = (nsd.gpu.clone(), size_of(self.dt));
        let fused = matches!(self.blocks[0].qkv, Qkv::Fused(_));
        // the rotary table, made once a shape: one row a position (the silo's pass reads row % T), or repeated for each
        // branch's rows (the shared kernel)
        let reps = if self.sk().is_some() { 1 } else { nb };
        if s.rope_for != Some((t, reps)) {
            let one = rope_table(t);
            let cs: Vec<f32> = (0..reps).flat_map(|_| one.iter().copied()).collect();
            s.put(&g, "cs", &cs)?;
            s.rope_for = Some((t, reps));
        }
        // the modulations of every block for this timestep: shift1, 1 + scale1, gate1, shift2, 1 + scale2, gate2
        let mut mods = Vec::with_capacity(self.blocks.len() * 6 * DIM);
        for blk in &self.blocks {
            for (j, (m, tm)) in blk.modulation.iter().zip(&time.t_mod).enumerate() {
                let one_plus = matches!(j / DIM, 1 | 4);
                mods.push(m + tm + if one_plus { 1.0 } else { 0.0 });
            }
        }
        // the head's: LN(x) (1 + scale) + shift, (shift, scale) = modulation + t
        let hm: Vec<f32> = (0..2 * DIM).map(|j| self.head_mod[j] + time.t[j % DIM] + if j >= DIM { 1.0 } else { 0.0 }).collect();
        let small = |s: &mut Scratch, name: &'static str, on: bool| -> Result<M> { s.get(&g, name, if on { r * DIM * e } else { 16 }) };
        let b = Bufs {
            t,
            nb,
            lat: s.put(&g, "x_lat", x)?,
            xs: s.get(&g, "x", r * DIM * 4)?,
            cs: s.get(&g, "cs", 16)?,
            mods: s.put(&g, "mods", &mods)?,
            hm: s.put(&g, "hmod", &hm)?,
            h: s.get(&g, "h", r * DIM * e)?,
            qkv: s.get(&g, "qkv", if fused { r * 3 * DIM * e } else { 16 })?,
            q: small(s, "q", !fused)?,
            k: small(s, "k", !fused)?,
            v: small(s, "v", !fused)?,
            q2: small(s, "q2", !fused)?,
            k2: small(s, "k2", !fused)?,
            cq: small(s, "cq", fused)?,
            o: s.get(&g, "o", r * DIM * e)?,
            y: s.get(&g, "y", r * DIM * e)?,
            f: s.get(&g, "f", r * FFN * e)?,
            out: s.get(&g, "out", r * IN * 4)?,
        };
        let mut lap = Lap::new(nsd, self.profile.is_some())?;
        match dump {
            Some(d) => {
                let xs = s.buf("x");
                self.device(nsd, ctx, &b, &mut lap, &mut |name| {
                    d.push((name.to_string(), read_f32(xs, t * DIM)?));
                    Ok(())
                })?;
                let v = read_f32(s.buf("out"), r * IN)?;
                d.push(("head0".into(), v[..t * IN].to_vec()));
                return Ok(v);
            }
            None => self.step(nsd, ctx, &b, &mut lap)?,
        }
        let v = read_f32(s.buf("out"), r * IN)?;
        lap.at(PART_HOST)?;
        if let Some(p) = &self.profile {
            let mut p = p.lock().map_err(|_| Error("the profile is poisoned".into()))?;
            p.0 += 1;
            for (a, b) in p.1.iter_mut().zip(lap.acc) {
                *a += b;
            }
        }
        Ok(v)
    }

    /// The step's device work: as it is, or through its command graph (`Plan::graph`, not while profiling)
    fn step(&self, nsd: &Nsd, ctx: &Context, b: &Bufs, lap: &mut Lap) -> Result<()> {
        let silo = match self.silo {
            Some(k) if self.plan.graph && !lap.on => k,
            _ => return self.device(nsd, ctx, b, lap, &mut |_| Ok(())),
        };
        let mut g = self.graph.lock().map_err(|_| Error("the step's graph is poisoned".into()))?;
        match &*g {
            Graph::Ready(x) => {
                // SAFETY: an executable graph of this request's step, its buffers alive.
                let rc = unsafe { (silo.graph_launch)(nsd.gpu.raw(), x.exec) };
                return ffi::check(rc, "launching the step's graph").map_err(|e| Error(e.0));
            }
            Graph::Warm => {
                *g = Graph::Record;
                return self.device(nsd, ctx, b, lap, &mut |_| Ok(()));
            }
            Graph::Failed => return self.device(nsd, ctx, b, lap, &mut |_| Ok(())),
            Graph::Record => {}
        }
        let gpu = nsd.gpu.raw();
        let mut rec: *mut c_void = std::ptr::null_mut();
        // SAFETY: the card's queue begins recording into a new graph.
        let begun = ffi::check(unsafe { (silo.graph_begin)(gpu, &mut rec) }, "recording the step");
        let made = begun.and_then(|_| {
            let work = self.device(nsd, ctx, b, lap, &mut |_| Ok(())).map_err(|e| nextsycl_core::Error(e.0));
            let mut exec: *mut c_void = std::ptr::null_mut();
            let want = if work.is_ok() { &mut exec as *mut *mut c_void } else { std::ptr::null_mut() };
            // SAFETY: the graph begun above; its recording ends (finalized only when the work recorded whole).
            let ended = ffi::check(unsafe { (silo.graph_end)(gpu, rec, want) }, "finishing the step's graph");
            work.and(ended).map(|_| exec)
        });
        match made {
            Ok(exec) => {
                *g = Graph::Ready(GraphExec { exec, silo });
                let Graph::Ready(x) = &*g else { unreachable!() };
                // SAFETY: as above.
                let rc = unsafe { (silo.graph_launch)(gpu, x.exec) };
                ffi::check(rc, "launching the step's graph").map_err(|e| Error(e.0))
            }
            Err(e) => {
                eprintln!("{ARCH_NAME}: the step runs without a command graph ({})", e.0);
                *g = Graph::Failed;
                self.device(nsd, ctx, b, lap, &mut |_| Ok(()))
            }
        }
    }

    /// The step's kernels, queued (`snap`: after the patch embedding, block 0 and the last block - a check's dumps)
    fn device(&self, nsd: &Nsd, ctx: &Context, b: &Bufs, lap: &mut Lap, snap: &mut dyn FnMut(&str) -> Result<()>) -> Result<()> {
        let (dt, t, nb) = (self.dt, b.t, b.nb);
        let r = nb * t;
        let e = size_of(dt);
        let gpu = nsd.gpu.raw();
        for br in 0..nb {
            self.patch.run(nsd, b.lat, t, at(b.xs, br * t * DIM * 4), Dt::F32)?;
        }
        lap.at(PART_HOST)?;
        snap("x0")?;
        let last = self.blocks.len() - 1;
        for (i, blk) in self.blocks.iter().enumerate() {
            let mv = |j: usize| -> P { at(b.mods, ((i * 6 + j) * DIM) * 4) as P };
            self.ln(nsd, b.xs, r, mv(1), mv(0), b.h)?;
            lap.at(PART_SMALL)?;
            // the self-attention's q, k (normed, rotated) and v, and their row stride
            let (q, k, v, ld) = match &blk.qkv {
                Qkv::Fused(l) => {
                    self.product(nsd, l, b.h, r, Out::Half(b.qkv))?;
                    lap.at(PART_QKV)?;
                    let sk = self.sk().ok_or_else(|| Error("a fused q k v without the silo".into()))?;
                    // SAFETY: the q k v rows [r, 4608] (half), the norms' weights [1536], the table [t, 128].
                    let rc = unsafe { (sk.rms_rope)(gpu, b.qkv, r as i64, 3 * DIM as i64, DIM as i64, 2, blk.norm_q.fp(), blk.norm_k.fp(), EPS, b.cs.cast(), t as i64) };
                    ffi::check(rc, "the q / k norms and rotary positions").map_err(|e| Error(e.0))?;
                    (b.qkv, at(b.qkv, DIM * e), at(b.qkv, 2 * DIM * e), 3 * DIM)
                }
                Qkv::Split(l) => {
                    let [q, k, v] = &**l;
                    q.run(nsd, b.h, r, b.q, dt)?;
                    k.run(nsd, b.h, r, b.k, dt)?;
                    v.run(nsd, b.h, r, b.v, dt)?;
                    lap.at(PART_QKV)?;
                    nsd.rms_norm_mod(b.q, dt, r, DIM, blk.norm_q.ptr(), EPS, none(), none(), none(), b.q2, dt)?;
                    nsd.rms_norm_mod(b.k, dt, r, DIM, blk.norm_k.ptr(), EPS, none(), none(), none(), b.k2, dt)?;
                    nsd.rope(b.q2, dt, r, HEADS, HEAD, DIM, b.cs, HEAD)?;
                    nsd.rope(b.k2, dt, r, HEADS, HEAD, DIM, b.cs, HEAD)?;
                    (b.q2, b.k2, b.v, DIM)
                }
            };
            lap.at(PART_SMALL)?;
            if self.plan.flash {
                for br in 0..nb {
                    let off = br * t * ld * e;
                    nsd.attention_qk(at(q, off), t, ld, at(k, off), at(v, off), t, ld, dt, HEADS, HEAD, at(b.o, br * t * DIM * e), dt)?;
                }
            } else {
                nsd.attention_batch(q, k, v, dt, nb, t, HEADS, HEAD, ld, b.o, dt)?;
            }
            lap.at(PART_SELF)?;
            self.product(nsd, &blk.o, b.o, r, Out::Resid { x: b.xs, gate: mv(2), tmp: b.y })?;
            lap.at(PART_O)?;
            self.ln(nsd, b.xs, r, blk.n3_w.ptr(), blk.n3_b.ptr(), b.h)?;
            lap.at(PART_SMALL)?;
            // the cross-attention's q, normed
            let cq = if fused_q(&blk.qkv) {
                self.product(nsd, &blk.cq, b.h, r, Out::Half(b.cq))?;
                lap.at(PART_CQ)?;
                let sk = self.sk().ok_or_else(|| Error("a fused q k v without the silo".into()))?;
                // SAFETY: the q rows [r, 1536] (half), the norm's weight [1536].
                let rc = unsafe { (sk.rms_rope)(gpu, b.cq, r as i64, DIM as i64, DIM as i64, 1, blk.cnorm_q.fp(), std::ptr::null(), EPS, std::ptr::null(), 0) };
                ffi::check(rc, "the cross q norm").map_err(|e| Error(e.0))?;
                b.cq
            } else {
                self.product(nsd, &blk.cq, b.h, r, Out::Half(b.q))?;
                lap.at(PART_CQ)?;
                nsd.rms_norm_mod(b.q, dt, r, DIM, blk.cnorm_q.ptr(), EPS, none(), none(), none(), b.q2, dt)?;
                b.q2
            };
            lap.at(PART_SMALL)?;
            let row = DIM * e;
            for (br, kv) in ctx.kv.iter().enumerate() {
                let (ck, cv) = &kv[i];
                nsd.attention_qk(at(cq, br * t * row), t, DIM, ck.ptr(), cv.ptr(), CTX, DIM, dt, HEADS, HEAD, at(b.o, br * t * row), dt)?;
            }
            lap.at(PART_CROSS)?;
            self.product(nsd, &blk.co, b.o, r, Out::Resid { x: b.xs, gate: none(), tmp: b.y })?;
            lap.at(PART_CO)?;
            self.ln(nsd, b.xs, r, mv(4), mv(3), b.h)?;
            lap.at(PART_SMALL)?;
            self.product(nsd, &blk.w1, b.h, r, Out::Gelu(b.f))?;
            lap.at(PART_W1)?;
            self.product(nsd, &blk.w2, b.f, r, Out::Resid { x: b.xs, gate: mv(5), tmp: b.y })?;
            lap.at(PART_W2)?;
            if i == 0 {
                snap("blk0")?;
            }
            if i == last {
                snap("blk_last")?;
            }
        }
        self.ln(nsd, b.xs, r, at(b.hm, DIM * 4) as P, b.hm as P, b.h)?;
        self.head.run(nsd, b.h, r, b.out, Dt::F32)?;
        lap.at(PART_HOST)
    }

    /// NS_MSFX_PROFILE: the steps timed since the last call, each part's milliseconds a step, and the profile reset
    pub fn profile_report(&self) -> Option<String> {
        let p = self.profile.as_ref()?;
        let mut p = p.lock().ok()?;
        let (n, acc) = (p.0, p.1);
        *p = (0, [0.0; PARTS.len()]);
        if n == 0 {
            return None;
        }
        let total: f64 = acc.iter().sum();
        let parts: Vec<String> = PARTS.iter().zip(acc).map(|(name, s)| format!("{name} {:.1}", s * 1e3 / n as f64)).collect();
        Some(format!("{ARCH_NAME} profile: a step {:.1} ms (each part synced, {n} steps; {}): {}", total * 1e3 / n as f64, self.describe(), parts.join(", ")))
    }
}

fn fused_q(q: &Qkv) -> bool {
    matches!(q, Qkv::Fused(_))
}

const ARCH_NAME: &str = "mosssfx";

/// NS_MSFX_PROFILE's parts of a step (ms each)
pub const PARTS: [&str; 10] = ["small kernels (norms, rope)", "q k v products", "self-attention", "o product (+ residual)", "cross q product",
                               "cross-attention", "cross o product (+ residual)", "MLP up (+ GELU)", "MLP down (+ residual)", "patch, head, copies and the host"];
const PART_SMALL: usize = 0;
const PART_QKV: usize = 1;
const PART_SELF: usize = 2;
const PART_O: usize = 3;
const PART_CQ: usize = 4;
const PART_CROSS: usize = 5;
const PART_CO: usize = 6;
const PART_W1: usize = 7;
const PART_W2: usize = 8;
const PART_HOST: usize = 9;

/// A step's clock for NS_MSFX_PROFILE: each `at` waits for the queue and adds the time since the last to a part
struct Lap<'a> {
    nsd: &'a Nsd,
    on: bool,
    t: std::time::Instant,
    acc: [f64; PARTS.len()],
}

impl<'a> Lap<'a> {
    fn new(nsd: &'a Nsd, on: bool) -> Result<Lap<'a>> {
        if on {
            nsd.wait()?;
        }
        Ok(Lap { nsd, on, t: std::time::Instant::now(), acc: [0.0; PARTS.len()] })
    }
    fn at(&mut self, part: usize) -> Result<()> {
        if self.on {
            self.nsd.wait()?;
            let now = std::time::Instant::now();
            self.acc[part] += (now - self.t).as_secs_f64();
            self.t = now;
        }
        Ok(())
    }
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
