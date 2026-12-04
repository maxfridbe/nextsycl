//! The flow transformer (Flux2Edit: 1,536 wide, 24 heads of 64): ten double-stream blocks (the text and the audio each with
//! its own weights, one joint attention), then twenty single-stream blocks over the text and audio rows together.
//!
//! ```text
//!   audio rows = [the reference's latents | the noised latents], each: Linear(64 -> 1536), + a positional convolution
//!                (two grouped convolutions of 31, Mish) - the reference's embedded as a zero when the guidance drops it
//!   text rows  = RMSNorm(Linear(2048 -> 1536)) of the Thinker's fused rows (zeros for the unconditional pass)
//!   every block: adaptive layer norm from the time embedding (shift, scale, gate), joint attention with RoPE on each
//!   stream's own positions, a SwiGLU MLP (1536 -> 6144 -> 3072 -> 1536); the single-stream blocks' rows are
//!   [text | audio] with positions of the whole
//!   out        = the noised latents' rows -> adaptive layer norm -> Linear(1536 -> 64): the velocity
//! ```
//!
//! The reference's RoPE rotates interleaved pairs (2i, 2i + 1); the shared kernel's pairs are (i, 32 + i), so each
//! head's q and k rows (and their norms' weights) are reordered once at load. The matrices are half on the card with
//! float32 sums, the residual streams float32.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{none, Dt};

use crate::llm::rope_table;
use crate::ops::{deinterleave_heads, fp, hp, Lin, Ops, Shards};

pub const DIM: usize = 1536;
const HEADS: usize = 24;
const HD: usize = 64;
const FF: usize = 3072;
const LATENT: usize = 64;
const TEXT: usize = 2048;
const QKV: usize = 3 * DIM;
/// the RMS norms' epsilon: finfo(float32).eps
const RMS_EPS: f32 = 1.192_092_9e-7;
const LN_EPS: f32 = 1e-6;
const MOD: usize = 6 * DIM;
const P: &str = "transformer.";

struct F32Lin {
    w: DevBuf,
    b: DevBuf,
    n: usize,
    k: usize,
}

struct Attn {
    qkv: Lin,
    out: Lin,
    q_norm: DevBuf,
    k_norm: DevBuf,
}

struct Mm {
    mod_x: Lin,
    mod_c: Lin,
    x: Attn,
    c: Attn,
    ff_x: (Lin, Lin),
    ff_c: (Lin, Lin),
}

struct Single {
    modl: Lin,
    attn: Attn,
    ff: (Lin, Lin),
}

pub struct Dit {
    time1: F32Lin,
    time2: F32Lin,
    txt_proj: F32Lin,
    txt_norm: DevBuf,
    embed: F32Lin,
    conv: [(DevBuf, DevBuf); 2],
    mm: Vec<Mm>,
    single: Vec<Single>,
    norm_out: Lin,
    proj_out: F32Lin,
    pub bytes: u64,
}

/// A request's state: the text and the reference embedded once (the unconditional pass's too), and the buffers
pub struct Ctx {
    pub lc: usize,
    pub lr: usize,
    pub lg: usize,
    c: [DevBuf; 2],
    refe: [Option<DevBuf>; 2],
    cs: DevBuf,
    mods: DevBuf,
    xa: DevBuf,
    cc: DevBuf,
    xs: DevBuf,
    xn: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    mid: DevBuf,
    act: DevBuf,
    tmp: DevBuf,
}

/// The sampling times: `steps` + 1 points of 0 to 1, bent by the sway coefficient (t + sway (cos(pi t / 2) - 1 + t))
pub fn time_grid(steps: usize, sway: Option<f32>) -> Vec<f32> {
    (0..=steps).map(|i| {
        let t = i as f32 / steps as f32;
        match sway {
            Some(s) => t + s * ((std::f32::consts::FRAC_PI_2 * t).cos() - 1.0 + t),
            None => t,
        }
    }).collect()
}

/// The time embedding's sinusoids: [sin | cos] of 1000 t exp(-ln(10000) i / 127)
pub fn time_sinusoids(t: f32) -> Vec<f32> {
    let half = 128;
    let inc = (10000f32).ln() / (half - 1) as f32;
    let args: Vec<f32> = (0..half).map(|i| 1000.0 * t * (i as f32 * -inc).exp()).collect();
    args.iter().map(|a| a.sin()).chain(args.iter().map(|a| a.cos())).collect()
}

fn f32_lin(ops: &Ops, f: &Shards, w: &str, b: &str) -> Result<F32Lin> {
    let s = f.shape(w)?;
    Ok(F32Lin { w: f.dev_f32(ops, w)?, b: f.dev_f32(ops, b)?, n: s[0], k: s[1] })
}

/// The row order that makes a fused qkv matrix's q and k rows' interleaved rotary pairs into halves
fn qkv_order() -> Vec<usize> {
    let head = deinterleave_heads(HEADS, HD);
    head.iter().copied().chain(head.iter().map(|i| DIM + i)).chain(2 * DIM..3 * DIM).collect()
}

fn attn(ops: &Ops, f: &Shards, pre: &str, ctx: bool) -> Result<Attn> {
    let order = qkv_order();
    let (qkv_n, out_n, qn, kn) = if ctx {
        ("to_qkv_c", "to_out_c", "c_q_norm", "c_k_norm")
    } else {
        ("to_qkv", "to_out.0", "q_norm", "k_norm")
    };
    let (wq, bq) = (format!("{pre}attn.{qkv_n}.weight"), format!("{pre}attn.{qkv_n}.bias"));
    let qkv = f.half_mat(ops, &[(&wq, Some(&order))], Some(&[(&bq, Some(&order))]))?;
    let out = f.half_mat(ops, &[(&format!("{pre}attn.{out_n}.weight"), None)], Some(&[(&format!("{pre}attn.{out_n}.bias"), None)]))?;
    let head = crate::ops::deinterleave(HD);
    let perm = |name: &str| -> Result<DevBuf> {
        let w = f.f32(&format!("{pre}attn.{name}.weight"))?;
        DevBuf::from_f32(&ops.gpu, &head.iter().map(|j| w[*j]).collect::<Vec<_>>())
    };
    Ok(Attn { qkv, out, q_norm: perm(qn)?, k_norm: perm(kn)? })
}

fn ff(ops: &Ops, f: &Shards, pre: &str) -> Result<(Lin, Lin)> {
    Ok((f.half_mat(ops, &[(&format!("{pre}.linear_in.weight"), None)], None)?, f.half_mat(ops, &[(&format!("{pre}.linear_out.weight"), None)], None)?))
}

impl Dit {
    pub fn load(ops: &Ops, f: &Shards, log: &mut dyn FnMut(String)) -> Result<Dit> {
        let n_mm = (0..).take_while(|i| f.has(&format!("{P}transformer_blocks.{i}.attn.to_qkv.weight"))).count();
        let n_single = (0..).take_while(|i| f.has(&format!("{P}single_transformer_blocks.{i}.attn.to_qkv.weight"))).count();
        if n_mm == 0 || n_single == 0 {
            return Err(Error("the flow checkpoint has no transformer blocks (transformer.transformer_blocks.*)".into()));
        }
        let mut bytes = 0u64;
        let mut mm = Vec::new();
        for i in 0..n_mm {
            let pre = format!("{P}transformer_blocks.{i}.");
            let lin = |n: &str| f.half_mat(ops, &[(&format!("{pre}{n}.weight"), None)], Some(&[(&format!("{pre}{n}.bias"), None)]));
            let b = Mm {
                mod_x: lin("attn_norm_x.linear")?,
                mod_c: lin("attn_norm_c.linear")?,
                x: attn(ops, f, &pre, false)?,
                c: attn(ops, f, &pre, true)?,
                ff_x: ff(ops, f, &format!("{pre}ff_x"))?,
                ff_c: ff(ops, f, &format!("{pre}ff_c"))?,
            };
            bytes += [&b.mod_x, &b.mod_c, &b.x.qkv, &b.x.out, &b.c.qkv, &b.c.out, &b.ff_x.0, &b.ff_x.1, &b.ff_c.0, &b.ff_c.1].iter().map(|l| l.bytes() as u64).sum::<u64>();
            mm.push(b);
            ops.gpu.sync()?;
        }
        let mut single = Vec::new();
        for i in 0..n_single {
            let pre = format!("{P}single_transformer_blocks.{i}.");
            let b = Single {
                modl: f.half_mat(ops, &[(&format!("{pre}attn_norm.linear.weight"), None)], Some(&[(&format!("{pre}attn_norm.linear.bias"), None)]))?,
                attn: attn(ops, f, &pre, false)?,
                ff: ff(ops, f, &format!("{pre}ff"))?,
            };
            bytes += [&b.modl, &b.attn.qkv, &b.attn.out, &b.ff.0, &b.ff.1].iter().map(|l| l.bytes() as u64).sum::<u64>();
            single.push(b);
            ops.gpu.sync()?;
        }
        log(format!("the flow transformer: {n_mm} double-stream and {n_single} single-stream blocks"));
        let norm_out = f.half_mat(ops, &[(&format!("{P}norm_out.linear.weight"), None)], Some(&[(&format!("{P}norm_out.linear.bias"), None)]))?;
        let conv = |i: usize| -> Result<(DevBuf, DevBuf)> {
            Ok((f.dev_f32(ops, &format!("{P}audio_embed.conv_pos_embed.conv1d.{i}.weight"))?, f.dev_f32(ops, &format!("{P}audio_embed.conv_pos_embed.conv1d.{i}.bias"))?))
        };
        let d = Dit {
            time1: f32_lin(ops, f, &format!("{P}time_embed.time_mlp.0.weight"), &format!("{P}time_embed.time_mlp.0.bias"))?,
            time2: f32_lin(ops, f, &format!("{P}time_embed.time_mlp.2.weight"), &format!("{P}time_embed.time_mlp.2.bias"))?,
            txt_proj: f32_lin(ops, f, &format!("{P}txt_proj.weight"), &format!("{P}txt_proj.bias"))?,
            txt_norm: f.dev_f32(ops, &format!("{P}txt_norm.weight"))?,
            embed: f32_lin(ops, f, &format!("{P}audio_embed.linear.weight"), &format!("{P}audio_embed.linear.bias"))?,
            conv: [conv(0)?, conv(2)?],
            mm,
            single,
            bytes: bytes + norm_out.bytes() as u64,
            norm_out,
            proj_out: f32_lin(ops, f, &format!("{P}proj_out.weight"), &format!("{P}proj_out.bias"))?,
        };
        ops.gpu.sync()?;
        if d.embed.k != LATENT || d.txt_proj.k != TEXT || d.proj_out.n != LATENT || d.txt_proj.n != DIM {
            return Err(Error("the flow checkpoint's shapes are not AuK's (64 latents, 2048 text, 1536 wide)".into()));
        }
        Ok(d)
    }

    fn lin32(&self, ops: &Ops, x: &DevBuf, m: usize, l: &F32Lin, out: &DevBuf) -> Result<()> {
        ops.nsd.linear(x.ptr(), Dt::F32, m, l.k, l.w.ptr(), l.n, l.b.ptr(), out.ptr(), Dt::F32)
    }

    /// Latents [n, 64] -> audio rows [n, 1536]: the linear, and the positional convolution added
    pub fn embed(&self, ops: &Ops, x: &DevBuf, n: usize) -> Result<DevBuf> {
        let g = &ops.gpu;
        let h = DevBuf::f32(g, n * DIM)?;
        self.lin32(ops, x, n, &self.embed, &h)?;
        let c1 = DevBuf::f32(g, n * DIM)?;
        ops.gconv(h.fp(), n, DIM, 16, 31, &self.conv[0].0, self.conv[0].1.fp(), true, c1.fp())?;
        let c2 = DevBuf::f32(g, n * DIM)?;
        ops.gconv(c1.fp(), n, DIM, 16, 31, &self.conv[1].0, self.conv[1].1.fp(), true, c2.fp())?;
        ops.add(h.fp(), c2.fp(), n * DIM)?;
        Ok(h)
    }

    /// The request's state: `text` the Thinker's fused rows [lc, 2048], `reference` the reference's normalised latents
    /// [lr, 64] on the host (none: lr 0), `lg` latents to make
    pub fn context(&self, ops: &Ops, text: &DevBuf, lc: usize, reference: &[f32], lg: usize) -> Result<Ctx> {
        let g = &ops.gpu;
        let lr = reference.len() / LATENT;
        let ltot = lc + lr + lg;
        // the text: Linear, RMSNorm; the unconditional pass's rows are zeros
        let tp = DevBuf::f32(g, lc * DIM)?;
        self.lin32(ops, text, lc, &self.txt_proj, &tp)?;
        let c_cond = DevBuf::f32(g, lc * DIM)?;
        ops.nsd.rms_norm_mod(tp.ptr(), Dt::F32, lc, DIM, self.txt_norm.ptr(), RMS_EPS, none(), none(), none(), c_cond.ptr(), Dt::F32)?;
        let c_unc = DevBuf::f32(g, lc * DIM)?;
        c_unc.fill(0)?;
        // the reference embedded; the unconditional pass's is the embedding of zeros
        let refe = if lr == 0 {
            [None, None]
        } else {
            let r = DevBuf::from_f32(g, reference)?;
            let z = DevBuf::f32(g, lr * LATENT)?;
            z.fill(0)?;
            [Some(self.embed(ops, &r, lr)?), Some(self.embed(ops, &z, lr)?)]
        };
        let cs = DevBuf::from_f32(g, &rope_table(ltot, HD, 10000.0))?;
        let nmod = (self.mm.len() * 2 + self.single.len()) * MOD + 2 * DIM;
        let ctx = Ctx {
            lc,
            lr,
            lg,
            c: [c_cond, c_unc],
            refe,
            cs,
            mods: DevBuf::f32(g, nmod)?,
            xa: DevBuf::f32(g, (lr + lg) * DIM)?,
            cc: DevBuf::f32(g, lc * DIM)?,
            xs: DevBuf::f32(g, ltot * DIM)?,
            xn: DevBuf::new(g, ltot * DIM * 2)?,
            qkv: DevBuf::new(g, ltot * QKV * 2)?,
            att: DevBuf::new(g, ltot * DIM * 2)?,
            mid: DevBuf::new(g, ltot * 2 * FF * 2)?,
            act: DevBuf::new(g, ltot * FF * 2)?,
            tmp: DevBuf::f32(g, ltot * DIM)?,
        };
        g.sync()?;
        Ok(ctx)
    }

    /// The modulations of every block for time t: Linear(silu(time embedding))
    fn modulations(&self, ops: &Ops, ctx: &Ctx, t: f32) -> Result<()> {
        let g = &ops.gpu;
        let s = DevBuf::from_f32(g, &time_sinusoids(t))?;
        let h = DevBuf::f32(g, DIM)?;
        self.lin32(ops, &s, 1, &self.time1, &h)?;
        // SiLU, then the second linear
        let act = DevBuf::f32(g, DIM)?;
        ops.silu_f32(h.fp(), DIM, act.fp())?;
        let temb = DevBuf::f32(g, DIM)?;
        self.lin32(ops, &act, 1, &self.time2, &temb)?;
        let ts = DevBuf::new(g, DIM * 2)?;
        ops.silu_half(temb.fp(), DIM, ts.ptr())?;
        let mut at = 0;
        let mut one = |l: &Lin, n: usize| -> Result<()> {
            ops.nsd.linear(ts.ptr(), Dt::F16, 1, DIM, l.w.ptr(), n, l.bias(), fp(&ctx.mods, at).cast(), Dt::F32)?;
            at += n;
            Ok(())
        };
        for b in &self.mm {
            one(&b.mod_x, MOD)?;
            one(&b.mod_c, MOD)?;
        }
        for b in &self.single {
            one(&b.modl, MOD)?;
        }
        one(&self.norm_out, 2 * DIM)?;
        g.sync()
    }

    #[allow(clippy::too_many_arguments)]
    fn ff_part(&self, ops: &Ops, ctx: &Ctx, x: *mut f32, rows: usize, m: *const f32, ffn: &(Lin, Lin), xn_at: usize) -> Result<()> {
        let nsd = &ops.nsd;
        let xn = hp(&ctx.xn, xn_at);
        // shift_mlp, scale_mlp, gate_mlp
        ops.adaln(x, rows, DIM, m.wrapping_add(3 * DIM), m.wrapping_add(4 * DIM), LN_EPS, xn, true)?;
        nsd.linear(xn, Dt::F16, rows, DIM, ffn.0.w.ptr(), 2 * FF, std::ptr::null(), ctx.mid.ptr(), Dt::F16)?;
        nsd.swiglu(ctx.mid.ptr(), Dt::F16, rows, FF, ctx.act.ptr(), Dt::F16)?;
        nsd.linear(ctx.act.ptr(), Dt::F16, rows, FF, ffn.1.w.ptr(), DIM, std::ptr::null(), ctx.tmp.ptr(), Dt::F32)?;
        nsd.gate_add(x.cast(), Dt::F32, rows, DIM, ctx.tmp.ptr(), Dt::F32, none(), m.wrapping_add(5 * DIM).cast())
    }

    fn mm_block(&self, ops: &Ops, ctx: &Ctx, b: &Mm, mx: *const f32, mc: *const f32) -> Result<()> {
        let nsd = &ops.nsd;
        let (lx, lc) = (ctx.lr + ctx.lg, ctx.lc);
        let s = lx + lc;
        let xa = ctx.xa.fp();
        let cc = ctx.cc.fp();
        ops.adaln(xa, lx, DIM, mx, mx.wrapping_add(DIM), LN_EPS, ctx.xn.ptr(), true)?;
        ops.adaln(cc, lc, DIM, mc, mc.wrapping_add(DIM), LN_EPS, hp(&ctx.xn, lx * DIM), true)?;
        nsd.linear(ctx.xn.ptr(), Dt::F16, lx, DIM, b.x.qkv.w.ptr(), QKV, b.x.qkv.bias(), ctx.qkv.ptr(), Dt::F16)?;
        nsd.linear(hp(&ctx.xn, lx * DIM), Dt::F16, lc, DIM, b.c.qkv.w.ptr(), QKV, b.c.qkv.bias(), hp(&ctx.qkv, lx * QKV), Dt::F16)?;
        // each stream's q and k: the head norm, then RoPE at the stream's own positions (0 ..)
        nsd.rms_rope(ctx.qkv.ptr(), Dt::F16, lx, HEADS, HD, QKV, b.x.q_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
        nsd.rms_rope(hp(&ctx.qkv, DIM), Dt::F16, lx, HEADS, HD, QKV, b.x.k_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
        nsd.rms_rope(hp(&ctx.qkv, lx * QKV), Dt::F16, lc, HEADS, HD, QKV, b.c.q_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
        nsd.rms_rope(hp(&ctx.qkv, lx * QKV + DIM), Dt::F16, lc, HEADS, HD, QKV, b.c.k_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
        nsd.attention(ctx.qkv.ptr(), hp(&ctx.qkv, DIM), hp(&ctx.qkv, 2 * DIM), Dt::F16, s, HEADS, HD, QKV, ctx.att.ptr(), Dt::F16)?;
        nsd.linear(ctx.att.ptr(), Dt::F16, lx, DIM, b.x.out.w.ptr(), DIM, b.x.out.bias(), ctx.tmp.ptr(), Dt::F32)?;
        nsd.gate_add(xa.cast(), Dt::F32, lx, DIM, ctx.tmp.ptr(), Dt::F32, none(), mx.wrapping_add(2 * DIM).cast())?;
        nsd.linear(hp(&ctx.att, lx * DIM), Dt::F16, lc, DIM, b.c.out.w.ptr(), DIM, b.c.out.bias(), ctx.tmp.ptr(), Dt::F32)?;
        nsd.gate_add(cc.cast(), Dt::F32, lc, DIM, ctx.tmp.ptr(), Dt::F32, none(), mc.wrapping_add(2 * DIM).cast())?;
        self.ff_part(ops, ctx, cc, lc, mc, &b.ff_c, 0)?;
        self.ff_part(ops, ctx, xa, lx, mx, &b.ff_x, 0)
    }

    fn single_block(&self, ops: &Ops, ctx: &Ctx, b: &Single, m: *const f32) -> Result<()> {
        let nsd = &ops.nsd;
        let s = ctx.lc + ctx.lr + ctx.lg;
        let x = ctx.xs.fp();
        ops.adaln(x, s, DIM, m, m.wrapping_add(DIM), LN_EPS, ctx.xn.ptr(), true)?;
        nsd.linear(ctx.xn.ptr(), Dt::F16, s, DIM, b.attn.qkv.w.ptr(), QKV, b.attn.qkv.bias(), ctx.qkv.ptr(), Dt::F16)?;
        nsd.rms_rope(ctx.qkv.ptr(), Dt::F16, s, HEADS, HD, QKV, b.attn.q_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
        nsd.rms_rope(hp(&ctx.qkv, DIM), Dt::F16, s, HEADS, HD, QKV, b.attn.k_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
        nsd.attention(ctx.qkv.ptr(), hp(&ctx.qkv, DIM), hp(&ctx.qkv, 2 * DIM), Dt::F16, s, HEADS, HD, QKV, ctx.att.ptr(), Dt::F16)?;
        nsd.linear(ctx.att.ptr(), Dt::F16, s, DIM, b.attn.out.w.ptr(), DIM, b.attn.out.bias(), ctx.tmp.ptr(), Dt::F32)?;
        nsd.gate_add(x.cast(), Dt::F32, s, DIM, ctx.tmp.ptr(), Dt::F32, none(), m.wrapping_add(2 * DIM).cast())?;
        self.ff_part(ops, ctx, x, s, m, &b.ff, 0)
    }

    /// The velocity of pass `p` (0 conditional, 1 unconditional) at the noised latents' audio rows `xe` [lg, 1536]:
    /// [lg, 64]
    fn pass(&self, ops: &Ops, ctx: &Ctx, p: usize, xe: &DevBuf) -> Result<DevBuf> {
        let g = &ops.gpu;
        let (lr, lg, lc) = (ctx.lr, ctx.lg, ctx.lc);
        if let Some(r) = &ctx.refe[p] {
            ctx.xa.copy_within(0, r, 0, lr * DIM * 4)?;
        }
        ctx.xa.copy_within(lr * DIM * 4, xe, 0, lg * DIM * 4)?;
        ctx.cc.copy_within(0, &ctx.c[p], 0, lc * DIM * 4)?;
        let mods = ctx.mods.fp().cast_const();
        let mut at = 0;
        for b in &self.mm {
            self.mm_block(ops, ctx, b, mods.wrapping_add(at), mods.wrapping_add(at + MOD))?;
            at += 2 * MOD;
            g.sync()?;
        }
        ctx.xs.copy_within(0, &ctx.cc, 0, lc * DIM * 4)?;
        ctx.xs.copy_within(lc * DIM * 4, &ctx.xa, 0, (lr + lg) * DIM * 4)?;
        for b in &self.single {
            self.single_block(ops, ctx, b, mods.wrapping_add(at))?;
            at += MOD;
            g.sync()?;
        }
        // the noised latents' rows: the final adaptive norm (scale first), the projection
        let fm = mods.wrapping_add(at);
        let xn = DevBuf::f32(g, lg * DIM)?;
        ops.adaln(fp(&ctx.xs, (lc + lr) * DIM), lg, DIM, fm.wrapping_add(DIM), fm, LN_EPS, xn.ptr(), false)?;
        let v = DevBuf::f32(g, lg * LATENT)?;
        self.lin32(ops, &xn, lg, &self.proj_out, &v)?;
        g.sync()?;
        Ok(v)
    }

    /// The conditional and unconditional velocities at latents `x` [lg, 64] and time t
    pub fn velocities(&self, ops: &Ops, ctx: &Ctx, x: &DevBuf, t: f32) -> Result<(DevBuf, DevBuf)> {
        self.modulations(ops, ctx, t)?;
        let xe = self.embed(ops, x, ctx.lg)?;
        let vc = self.pass(ops, ctx, 0, &xe)?;
        let vu = self.pass(ops, ctx, 1, &xe)?;
        Ok((vc, vu))
    }

    /// Euler from the noise to the latents: x += dt (vc + cfg (vc - vu)) over the time grid; `at` is called after each
    /// step with the latents so far (a check's tap) and may stop the sampling
    pub fn sample(&self, ops: &Ops, ctx: &Ctx, noise: &[f32], grid: &[f32], cfg: f32, at: &mut dyn FnMut(usize, &DevBuf) -> Result<()>) -> Result<DevBuf> {
        let g = &ops.gpu;
        if noise.len() != ctx.lg * LATENT {
            return Err(Error(format!("{} noise values for {} latents", noise.len(), ctx.lg)));
        }
        let x = DevBuf::from_f32(g, noise)?;
        for i in 0..grid.len() - 1 {
            let (vc, vu) = self.velocities(ops, ctx, &x, grid[i])?;
            ops.euler(x.fp(), vc.fp(), vu.fp(), ctx.lg * LATENT, cfg, grid[i + 1] - grid[i])?;
            g.sync()?;
            at(i + 1, &x)?;
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_time_grid_is_swayed_toward_the_start() {
        let g = time_grid(8, Some(-1.0));
        assert_eq!(g.len(), 9);
        assert_eq!(g[0], 0.0);
        assert!((g[8] - 1.0).abs() < 1e-6);
        // the reference's request.json (steps 8, sway -1): 0.0192146897..., 0.0761204957...
        assert!((g[1] - 0.019_214_69).abs() < 1e-6, "{}", g[1]);
        assert!((g[2] - 0.076_120_5).abs() < 1e-6);
        assert!(g.windows(2).all(|w| w[1] > w[0]));
        assert_eq!(time_grid(4, None), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn time_sinusoids_at_zero() {
        let s = time_sinusoids(0.0);
        assert_eq!(s.len(), 256);
        assert!(s[..128].iter().all(|v| *v == 0.0) && s[128..].iter().all(|v| *v == 1.0));
    }

    #[test]
    fn qkv_order_reorders_q_and_k_heads_and_keeps_v() {
        let o = qkv_order();
        assert_eq!(o.len(), 3 * DIM);
        // head 0's q: pairs (0,1), (2,3) .. become (0..31 even) then (odd)
        assert_eq!(&o[..4], &[0, 2, 4, 6]);
        assert_eq!(o[32], 1);
        // k starts at DIM, v is untouched
        assert_eq!(o[DIM], DIM);
        assert_eq!(o[DIM + 1], DIM + 2);
        assert_eq!(o[2 * DIM + 5], 2 * DIM + 5);
        let mut s = o.clone();
        s.sort();
        assert!(s.iter().enumerate().all(|(i, v)| i == *v));
    }
}
