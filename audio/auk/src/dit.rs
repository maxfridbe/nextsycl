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
use crate::prof::timed;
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
/// the positional convolutions: 16 groups of 96 channels, 31 taps
const GROUPS: usize = 16;
const KCONV: usize = 31;
/// the time embedding's sinusoids: [sin | cos] of this many
const HALF: usize = 128;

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
    /// the positional convolutions' weights laid out for the silo's kernel (None: the shared kernel's)
    conv_t: Option<[DevBuf; 2]>,
    mm: Vec<Mm>,
    single: Vec<Single>,
    norm_out: Lin,
    proj_out: F32Lin,
    pub bytes: u64,
    /// the silo's fused element-wise kernels (a gated add and the next adaptive norm in one pass, q and k's norm and rotation in one)
    pub fuse: bool,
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
    /// the step's own buffers: its time sinusoids, the latents being made, their embedding and its scratch, the last
    /// norm's rows, the two velocities, the time MLP's
    cur: DevBuf,
    x: DevBuf,
    xe: DevBuf,
    emb: [DevBuf; 2],
    xf: DevBuf,
    v: [DevBuf; 2],
    tm: [DevBuf; 3],
    ts: DevBuf,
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

/// A grouped convolution's weights [c, c / groups, k] as the silo's kernel reads them: [groups, k, in, out]
pub fn gconv_layout(w: &[f32], c: usize, groups: usize, k: usize) -> Vec<f32> {
    let cg = c / groups;
    let mut out = vec![0f32; w.len()];
    for grp in 0..groups {
        for tap in 0..k {
            for ci in 0..cg {
                for co in 0..cg {
                    out[((grp * k + tap) * cg + ci) * cg + co] = w[((grp * cg + co) * cg + ci) * k + tap];
                }
            }
        }
    }
    out
}

/// The row order that makes a fused qkv matrix's q and k rows' interleaved rotary pairs into halves
fn qkv_order() -> Vec<usize> {
    let head = deinterleave_heads(HEADS, HD);
    head.iter().copied().chain(head.iter().map(|i| DIM + i)).chain(2 * DIM..3 * DIM).collect()
}

/// A block matrix: half, or (`had`: the Hadamard matrix) int8 ConvRot
#[allow(clippy::type_complexity)]
fn blk_mat(ops: &Ops, f: &Shards, parts: &[(&str, Option<&[usize]>)], bias: Option<&[(&str, Option<&[usize]>)]>, had: Option<&DevBuf>) -> Result<Lin> {
    match had {
        Some(h) => f.int8_mat(ops, parts, bias, h),
        None => f.half_mat(ops, parts, bias),
    }
}

fn attn(ops: &Ops, f: &Shards, pre: &str, ctx: bool, had: Option<&DevBuf>) -> Result<Attn> {
    let order = qkv_order();
    let (qkv_n, out_n, qn, kn) = if ctx {
        ("to_qkv_c", "to_out_c", "c_q_norm", "c_k_norm")
    } else {
        ("to_qkv", "to_out.0", "q_norm", "k_norm")
    };
    let (wq, bq) = (format!("{pre}attn.{qkv_n}.weight"), format!("{pre}attn.{qkv_n}.bias"));
    let qkv = blk_mat(ops, f, &[(&wq, Some(&order))], Some(&[(&bq, Some(&order))]), had)?;
    let out = blk_mat(ops, f, &[(&format!("{pre}attn.{out_n}.weight"), None)], Some(&[(&format!("{pre}attn.{out_n}.bias"), None)]), had)?;
    let head = crate::ops::deinterleave(HD);
    let perm = |name: &str| -> Result<DevBuf> {
        let w = f.f32(&format!("{pre}attn.{name}.weight"))?;
        DevBuf::from_f32(&ops.gpu, &head.iter().map(|j| w[*j]).collect::<Vec<_>>())
    };
    Ok(Attn { qkv, out, q_norm: perm(qn)?, k_norm: perm(kn)? })
}

fn ff(ops: &Ops, f: &Shards, pre: &str, had: Option<&DevBuf>) -> Result<(Lin, Lin)> {
    Ok((blk_mat(ops, f, &[(&format!("{pre}.linear_in.weight"), None)], None, had)?, blk_mat(ops, f, &[(&format!("{pre}.linear_out.weight"), None)], None, had)?))
}

impl Dit {
    /// `int8`: the blocks' attention and MLP matrices as int8 ConvRot (the modulations' and the embeddings' stay as they are)
    pub fn load(ops: &Ops, f: &Shards, int8: bool, log: &mut dyn FnMut(String)) -> Result<Dit> {
        let had = if int8 { Some(DevBuf::from_f32(&ops.gpu, &nextsycl_qwen3vl::hadamard(crate::ops::GROUP))?) } else { None };
        let had = had.as_ref();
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
                x: attn(ops, f, &pre, false, had)?,
                c: attn(ops, f, &pre, true, had)?,
                ff_x: ff(ops, f, &format!("{pre}ff_x"), had)?,
                ff_c: ff(ops, f, &format!("{pre}ff_c"), had)?,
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
                attn: attn(ops, f, &pre, false, had)?,
                ff: ff(ops, f, &format!("{pre}ff"), had)?,
            };
            bytes += [&b.modl, &b.attn.qkv, &b.attn.out, &b.ff.0, &b.ff.1].iter().map(|l| l.bytes() as u64).sum::<u64>();
            single.push(b);
            ops.gpu.sync()?;
        }
        log(format!("the flow transformer: {n_mm} double-stream and {n_single} single-stream blocks{}", if int8 { " (int8 ConvRot)" } else { "" }));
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
            conv_t: if ops.silo.is_some() && crate::ffi::gconv_supported(DIM, GROUPS, KCONV) {
                Some([DevBuf::from_f32(&ops.gpu, &gconv_layout(&f.f32(&format!("{P}audio_embed.conv_pos_embed.conv1d.0.weight"))?, DIM, GROUPS, KCONV))?,
                      DevBuf::from_f32(&ops.gpu, &gconv_layout(&f.f32(&format!("{P}audio_embed.conv_pos_embed.conv1d.2.weight"))?, DIM, GROUPS, KCONV))?])
            } else {
                None
            },
            conv: [conv(0)?, conv(2)?],
            mm,
            single,
            bytes: bytes + norm_out.bytes() as u64,
            norm_out,
            proj_out: f32_lin(ops, f, &format!("{P}proj_out.weight"), &format!("{P}proj_out.bias"))?,
            fuse: false,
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
        let c1 = DevBuf::f32(g, n * DIM)?;
        let c2 = DevBuf::f32(g, n * DIM)?;
        self.embed_into(ops, x, n, &h, [&c1, &c2])?;
        Ok(h)
    }

    /// `embed` into `h` [n, 1536], with two scratch buffers of the same size
    fn embed_into(&self, ops: &Ops, x: &DevBuf, n: usize, h: &DevBuf, c: [&DevBuf; 2]) -> Result<()> {
        self.lin32(ops, x, n, &self.embed, h)?;
        match &self.conv_t {
            Some(wt) => {
                ops.gconv_silo(h.fp(), n, DIM, GROUPS, KCONV, &wt[0], self.conv[0].1.fp(), true, c[0].fp())?;
                ops.gconv_silo(c[0].fp(), n, DIM, GROUPS, KCONV, &wt[1], self.conv[1].1.fp(), true, c[1].fp())?;
            }
            None => {
                ops.gconv(h.fp(), n, DIM, GROUPS, KCONV, &self.conv[0].0, self.conv[0].1.fp(), true, c[0].fp())?;
                ops.gconv(c[0].fp(), n, DIM, GROUPS, KCONV, &self.conv[1].0, self.conv[1].1.fp(), true, c[1].fp())?;
            }
        }
        ops.add(h.fp(), c[1].fp(), n * DIM)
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
            cur: DevBuf::f32(g, 2 * HALF)?,
            x: DevBuf::f32(g, lg * LATENT)?,
            xe: DevBuf::f32(g, lg * DIM)?,
            emb: [DevBuf::f32(g, lg * DIM)?, DevBuf::f32(g, lg * DIM)?],
            xf: DevBuf::f32(g, lg * DIM)?,
            v: [DevBuf::f32(g, lg * LATENT)?, DevBuf::f32(g, lg * LATENT)?],
            tm: [DevBuf::f32(g, DIM)?, DevBuf::f32(g, DIM)?, DevBuf::f32(g, DIM)?],
            ts: DevBuf::new(g, DIM * 2)?,
        };
        g.sync()?;
        Ok(ctx)
    }

    /// The modulations of every block for the step's time (in ctx.cur): Linear(silu(time embedding))
    fn modulations(&self, ops: &Ops, ctx: &Ctx) -> Result<()> {
        let [h, act, temb] = &ctx.tm;
        self.lin32(ops, &ctx.cur, 1, &self.time1, h)?;
        // SiLU, then the second linear
        ops.silu_f32(h.fp(), DIM, act.fp())?;
        self.lin32(ops, act, 1, &self.time2, temb)?;
        ops.silu_half(temb.fp(), DIM, ctx.ts.ptr())?;
        let ts = &ctx.ts;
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
        one(&self.norm_out, 2 * DIM)
    }

    /// A stream's MLP: `x` [rows, 1536] (modulations `m`). Unfused: the adaptive norm of x first, a gated add after. Fused
    /// (`self.fuse`): the normalised rows are already in ctx.xn at `xn_at` (the gate add before them made them), and the
    /// gated add that ends the MLP is followed at once by the next block's norm (`next`: its shift, the scale DIM after),
    /// written back to ctx.xn at `xn_at`; without a next block it is a plain gated add
    #[allow(clippy::too_many_arguments)]
    fn ff_part(&self, ops: &Ops, ctx: &Ctx, x: *mut f32, rows: usize, m: *const f32, ffn: &(Lin, Lin), xn_at: usize, next: Option<*const f32>) -> Result<()> {
        let nsd = &ops.nsd;
        let xn = hp(&ctx.xn, xn_at);
        // shift_mlp, scale_mlp, gate_mlp
        let g = &ops.gpu;
        let r = rows as f64;
        if !self.fuse {
            timed(g, "adaln", 0.0, || ops.adaln(x, rows, DIM, m.wrapping_add(3 * DIM), m.wrapping_add(4 * DIM), LN_EPS, xn, true))?;
        }
        timed(g, "ff up", 2.0 * r * (DIM * 2 * FF) as f64, || ffn.0.apply(nsd, xn, rows, ctx.mid.ptr(), Dt::F16))?;
        timed(g, "swiglu", 0.0, || nsd.swiglu(ctx.mid.ptr(), Dt::F16, rows, FF, ctx.act.ptr(), Dt::F16))?;
        // fused, the product stays the half the matrix multiply made (the widening to float32 is a pass the silo's kernel reads through)
        let out_dt = if self.fuse { Dt::F16 } else { Dt::F32 };
        timed(g, "ff down", 2.0 * r * (DIM * FF) as f64, || ffn.1.apply(nsd, ctx.act.ptr(), rows, ctx.tmp.ptr(), out_dt))?;
        let gate = m.wrapping_add(5 * DIM);
        if self.fuse {
            let (sh, sc, out) = match next {
                Some(n) => (n, n.wrapping_add(DIM), xn),
                None => (std::ptr::null(), std::ptr::null(), std::ptr::null_mut()),
            };
            return timed(g, "gate adaln", 0.0, || ops.gate_adaln(x, ctx.tmp.ptr(), true, gate, rows, DIM, sh, sc, LN_EPS, out));
        }
        timed(g, "gate add", 0.0, || nsd.gate_add(x.cast(), Dt::F32, rows, DIM, ctx.tmp.ptr(), Dt::F32, none(), gate.cast()))
    }

    /// The double-stream block's two adaptive norms (the attention's inputs): the audio rows into ctx.xn at 0, the text rows after
    fn mm_norm(&self, ops: &Ops, ctx: &Ctx, mx: *const f32, mc: *const f32) -> Result<()> {
        let (lx, lc) = (ctx.lr + ctx.lg, ctx.lc);
        timed(&ops.gpu, "adaln", 0.0, || {
            ops.adaln(ctx.xa.fp(), lx, DIM, mx, mx.wrapping_add(DIM), LN_EPS, ctx.xn.ptr(), true)?;
            ops.adaln(ctx.cc.fp(), lc, DIM, mc, mc.wrapping_add(DIM), LN_EPS, hp(&ctx.xn, lx * DIM), true)
        })
    }

    /// A double-stream block. Fused: ctx.xn already holds the attention's normalised rows (`mm_norm`, or the previous block's
    /// last fused add), and `next` is the next block's (audio, text) modulations
    fn mm_block(&self, ops: &Ops, ctx: &Ctx, b: &Mm, mx: *const f32, mc: *const f32, next: Option<(*const f32, *const f32)>) -> Result<()> {
        let nsd = &ops.nsd;
        let (lx, lc) = (ctx.lr + ctx.lg, ctx.lc);
        let s = lx + lc;
        let xa = ctx.xa.fp();
        let cc = ctx.cc.fp();
        let g = &ops.gpu;
        let rs = s as f64;
        if !self.fuse {
            self.mm_norm(ops, ctx, mx, mc)?;
        }
        timed(g, "qkv", 2.0 * rs * (DIM * QKV) as f64, || {
            b.x.qkv.apply(nsd, ctx.xn.ptr(), lx, ctx.qkv.ptr(), Dt::F16)?;
            b.c.qkv.apply(nsd, hp(&ctx.xn, lx * DIM), lc, hp(&ctx.qkv, lx * QKV), Dt::F16)
        })?;
        timed(g, "rms rope", 0.0, || {
            if self.fuse {
                return ops.qk_rope(ctx.qkv.ptr(), lx, lx, lc, HEADS, QKV, (&b.x.q_norm, &b.x.k_norm), (&b.c.q_norm, &b.c.k_norm), RMS_EPS, &ctx.cs);
            }
            nsd.rms_rope(ctx.qkv.ptr(), Dt::F16, lx, HEADS, HD, QKV, b.x.q_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
            nsd.rms_rope(hp(&ctx.qkv, DIM), Dt::F16, lx, HEADS, HD, QKV, b.x.k_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
            nsd.rms_rope(hp(&ctx.qkv, lx * QKV), Dt::F16, lc, HEADS, HD, QKV, b.c.q_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
            nsd.rms_rope(hp(&ctx.qkv, lx * QKV + DIM), Dt::F16, lc, HEADS, HD, QKV, b.c.k_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)
        })?;
        timed(g, "attention", 4.0 * rs * rs * DIM as f64, || nsd.attention_qk(ctx.qkv.ptr(), s, QKV, hp(&ctx.qkv, DIM), hp(&ctx.qkv, 2 * DIM), s, QKV, Dt::F16, HEADS, HD, ctx.att.ptr(), Dt::F16))?;
        let out_dt = if self.fuse { Dt::F16 } else { Dt::F32 };
        timed(g, "attn out", 2.0 * rs * (DIM * DIM) as f64, || {
            b.x.out.apply(nsd, ctx.att.ptr(), lx, ctx.tmp.ptr(), out_dt)?;
            if self.fuse {
                ops.gate_adaln(xa, ctx.tmp.ptr(), true, mx.wrapping_add(2 * DIM), lx, DIM, mx.wrapping_add(3 * DIM), mx.wrapping_add(4 * DIM), LN_EPS, ctx.xn.ptr())?;
            } else {
                nsd.gate_add(xa.cast(), Dt::F32, lx, DIM, ctx.tmp.ptr(), Dt::F32, none(), mx.wrapping_add(2 * DIM).cast())?;
            }
            b.c.out.apply(nsd, hp(&ctx.att, lx * DIM), lc, ctx.tmp.ptr(), out_dt)?;
            if self.fuse {
                ops.gate_adaln(cc, ctx.tmp.ptr(), true, mc.wrapping_add(2 * DIM), lc, DIM, mc.wrapping_add(3 * DIM), mc.wrapping_add(4 * DIM), LN_EPS, hp(&ctx.xn, lx * DIM))
            } else {
                nsd.gate_add(cc.cast(), Dt::F32, lc, DIM, ctx.tmp.ptr(), Dt::F32, none(), mc.wrapping_add(2 * DIM).cast())
            }
        })?;
        // fused, the text's normalised rows sit after the audio's in ctx.xn; the MLPs end by writing the next block's there
        let (c_at, x_at) = if self.fuse { (lx * DIM, 0) } else { (0, 0) };
        self.ff_part(ops, ctx, cc, lc, mc, &b.ff_c, c_at, next.map(|n| n.1))?;
        self.ff_part(ops, ctx, xa, lx, mx, &b.ff_x, x_at, next.map(|n| n.0))
    }

    /// A single-stream block over the [text | audio] rows in ctx.xs. Fused: ctx.xn already
    /// holds the block's normalised rows, and `next` is the next block's modulations
    fn single_block(&self, ops: &Ops, ctx: &Ctx, b: &Single, m: *const f32, next: Option<*const f32>) -> Result<()> {
        let nsd = &ops.nsd;
        let s = ctx.lc + ctx.lr + ctx.lg;
        let x = ctx.xs.fp();
        let g = &ops.gpu;
        let r = s as f64;
        if !self.fuse {
            timed(g, "adaln", 0.0, || ops.adaln(x, s, DIM, m, m.wrapping_add(DIM), LN_EPS, ctx.xn.ptr(), true))?;
        }
        timed(g, "qkv", 2.0 * r * (DIM * QKV) as f64, || b.attn.qkv.apply(nsd, ctx.xn.ptr(), s, ctx.qkv.ptr(), Dt::F16))?;
        timed(g, "rms rope", 0.0, || {
            if self.fuse {
                return ops.qk_rope(ctx.qkv.ptr(), s, s, 0, HEADS, QKV, (&b.attn.q_norm, &b.attn.k_norm), (&b.attn.q_norm, &b.attn.k_norm), RMS_EPS, &ctx.cs);
            }
            nsd.rms_rope(ctx.qkv.ptr(), Dt::F16, s, HEADS, HD, QKV, b.attn.q_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)?;
            nsd.rms_rope(hp(&ctx.qkv, DIM), Dt::F16, s, HEADS, HD, QKV, b.attn.k_norm.ptr(), RMS_EPS, ctx.cs.ptr(), HD)
        })?;
        timed(g, "attention", 4.0 * r * r * DIM as f64, || nsd.attention_qk(ctx.qkv.ptr(), s, QKV, hp(&ctx.qkv, DIM), hp(&ctx.qkv, 2 * DIM), s, QKV, Dt::F16, HEADS, HD, ctx.att.ptr(), Dt::F16))?;
        let out_dt = if self.fuse { Dt::F16 } else { Dt::F32 };
        timed(g, "attn out", 2.0 * r * (DIM * DIM) as f64, || b.attn.out.apply(nsd, ctx.att.ptr(), s, ctx.tmp.ptr(), out_dt))?;
        if self.fuse {
            timed(g, "gate adaln", 0.0, || ops.gate_adaln(x, ctx.tmp.ptr(), true, m.wrapping_add(2 * DIM), s, DIM, m.wrapping_add(3 * DIM), m.wrapping_add(4 * DIM), LN_EPS, ctx.xn.ptr()))?;
        } else {
            timed(g, "gate add", 0.0, || nsd.gate_add(x.cast(), Dt::F32, s, DIM, ctx.tmp.ptr(), Dt::F32, none(), m.wrapping_add(2 * DIM).cast()))?;
        }
        self.ff_part(ops, ctx, x, s, m, &b.ff, 0, next)
    }

    /// Pass `p` (0 conditional, 1 unconditional) through the double-stream blocks, its rows left in ctx.xs at float `at`
    fn pass_mm(&self, ops: &Ops, ctx: &Ctx, p: usize, at: usize) -> Result<()> {
        let (lr, lg, lc) = (ctx.lr, ctx.lg, ctx.lc);
        let g = &ops.gpu;
        timed(g, "copies", 0.0, || {
            if let Some(r) = &ctx.refe[p] {
                ctx.xa.copy_within(0, r, 0, lr * DIM * 4)?;
            }
            ctx.xa.copy_within(lr * DIM * 4, &ctx.xe, 0, lg * DIM * 4)?;
            ctx.cc.copy_within(0, &ctx.c[p], 0, lc * DIM * 4)
        })?;
        let mods = ctx.mods.fp().cast_const();
        if self.fuse {
            self.mm_norm(ops, ctx, mods, mods.wrapping_add(MOD))?;
        }
        let n = self.mm.len();
        for (i, b) in self.mm.iter().enumerate() {
            let m = i * 2 * MOD;
            let next = (i + 1 < n).then(|| (mods.wrapping_add(m + 2 * MOD), mods.wrapping_add(m + 3 * MOD)));
            self.mm_block(ops, ctx, b, mods.wrapping_add(m), mods.wrapping_add(m + MOD), next)?;
        }
        timed(g, "copies", 0.0, || {
            ctx.xs.copy_within(at * 4, &ctx.cc, 0, lc * DIM * 4)?;
            ctx.xs.copy_within((at + lc * DIM) * 4, &ctx.xa, 0, (lr + lg) * DIM * 4)
        })
    }

    /// The single-stream blocks over the rows in ctx.xs
    fn pass_single(&self, ops: &Ops, ctx: &Ctx) -> Result<()> {
        let mods = ctx.mods.fp().cast_const();
        let base = self.mm.len() * 2 * MOD;
        let n = self.single.len();
        if self.fuse {
            let s = ctx.lc + ctx.lr + ctx.lg;
            let m = mods.wrapping_add(base);
            timed(&ops.gpu, "adaln", 0.0, || ops.adaln(ctx.xs.fp(), s, DIM, m, m.wrapping_add(DIM), LN_EPS, ctx.xn.ptr(), true))?;
        }
        for (i, b) in self.single.iter().enumerate() {
            let next = (i + 1 < n).then(|| mods.wrapping_add(base + (i + 1) * MOD));
            self.single_block(ops, ctx, b, mods.wrapping_add(base + i * MOD), next)?;
        }
        Ok(())
    }

    /// Pass `p`'s velocity (ctx.v[p]) from its rows in ctx.xs at float `at`: the noised latents' rows, the final adaptive
    /// norm (scale first), the projection
    fn pass_final(&self, ops: &Ops, ctx: &Ctx, p: usize, at: usize) -> Result<()> {
        let (lr, lg, lc) = (ctx.lr, ctx.lg, ctx.lc);
        let g = &ops.gpu;
        let fm = ctx.mods.fp().cast_const().wrapping_add((self.mm.len() * 2 + self.single.len()) * MOD);
        timed(g, "final", 0.0, || {
            ops.adaln(fp(&ctx.xs, at + (lc + lr) * DIM), lg, DIM, fm.wrapping_add(DIM), fm, LN_EPS, ctx.xf.ptr(), false)?;
            self.lin32(ops, &ctx.xf, lg, &self.proj_out, &ctx.v[p])
        })
    }

    /// Both velocities at the noised latents' audio rows `ctx.xe` [lg, 1536]: into ctx.v [lg, 64] each, one pass after the other
    fn passes(&self, ops: &Ops, ctx: &Ctx) -> Result<()> {
        for p in 0..2 {
            self.pass_mm(ops, ctx, p, 0)?;
            self.pass_single(ops, ctx)?;
            self.pass_final(ops, ctx, p, 0)?;
        }
        Ok(())
    }

    /// The step's time into ctx.cur: the sinusoids
    fn set_time(ctx: &Ctx, t: f32) -> Result<()> {
        ctx.cur.write(0, &time_sinusoids(t).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }

    /// One Euler step of ctx.x by `dt` at the time in ctx.cur, queued: the modulations, the latents embedded, both passes,
    /// the update
    fn step(&self, ops: &Ops, ctx: &Ctx, cfg: f32, dt: f32) -> Result<()> {
        let g = &ops.gpu;
        timed(g, "modulations", 0.0, || self.modulations(ops, ctx))?;
        timed(g, "embed", 0.0, || self.embed_into(ops, &ctx.x, ctx.lg, &ctx.xe, [&ctx.emb[0], &ctx.emb[1]]))?;
        self.passes(ops, ctx)?;
        timed(g, "euler", 0.0, || ops.euler(ctx.x.fp(), ctx.v[0].fp(), ctx.v[1].fp(), ctx.lg * LATENT, cfg, dt))
    }

    /// The conditional and unconditional velocities at latents `x` [lg, 64] and time t
    pub fn velocities(&self, ops: &Ops, ctx: &Ctx, x: &DevBuf, t: f32) -> Result<(DevBuf, DevBuf)> {
        let g = &ops.gpu;
        ctx.x.copy_within(0, x, 0, ctx.lg * LATENT * 4)?;
        Self::set_time(ctx, t)?;
        self.modulations(ops, ctx)?;
        self.embed_into(ops, &ctx.x, ctx.lg, &ctx.xe, [&ctx.emb[0], &ctx.emb[1]])?;
        self.passes(ops, ctx)?;
        let mut out = Vec::new();
        for p in 0..2 {
            let v = DevBuf::f32(g, ctx.lg * LATENT)?;
            v.copy_within(0, &ctx.v[p], 0, ctx.lg * LATENT * 4)?;
            out.push(v);
        }
        g.sync()?;
        let vu = out.pop().expect("two velocities");
        Ok((out.pop().expect("two velocities"), vu))
    }

    /// Euler from the noise to the latents: x += dt (vc + cfg (vc - vu)) over the time grid; `at` is called after each
    /// step with the latents so far (a check's tap) and may stop the sampling
    pub fn sample(&self, ops: &Ops, ctx: &Ctx, noise: &[f32], grid: &[f32], cfg: f32, at: &mut dyn FnMut(usize, &DevBuf) -> Result<()>) -> Result<DevBuf> {
        let g = &ops.gpu;
        if noise.len() != ctx.lg * LATENT {
            return Err(Error(format!("{} noise values for {} latents", noise.len(), ctx.lg)));
        }
        ctx.x.write(0, &noise.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let mut times = Vec::new();
        for i in 0..grid.len() - 1 {
            let t0 = std::time::Instant::now();
            Self::set_time(ctx, grid[i])?;
            self.step(ops, ctx, cfg, grid[i + 1] - grid[i])?;
            g.sync()?;
            times.push(t0.elapsed().as_secs_f64());
            at(i + 1, &ctx.x)?;
        }
        if crate::prof::any() {
            let mut sorted = times.clone();
            sorted.sort_by(f64::total_cmp);
            eprintln!("auk flow steps: first {:.3} s, median {:.3} s, total {:.3} s ({} rows a pass)", times[0], sorted[sorted.len() / 2],
                      times.iter().sum::<f64>(), ctx.lc + ctx.lr + ctx.lg);
        }
        let out = DevBuf::f32(g, ctx.lg * LATENT)?;
        out.copy_within(0, &ctx.x, 0, ctx.lg * LATENT * 4)?;
        g.sync()?;
        Ok(out)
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
    fn the_silos_convolution_layout_is_a_permutation_of_the_checkpoints() {
        // 2 groups of 3 channels, 5 taps: w[(group, out), in, tap]
        let (c, groups, k) = (6, 2, 5);
        let w: Vec<f32> = (0..c * (c / groups) * k).map(|i| i as f32).collect();
        let t = gconv_layout(&w, c, groups, k);
        let mut sorted = t.clone();
        sorted.sort_by(f32::total_cmp);
        assert_eq!(sorted, w);
        // group 1, tap 2, in 1, out 2 <- row (3 + 2), in 1, tap 2
        assert_eq!(t[(k + 2) * 9 + 3 + 2], w[((3 + 2) * 3 + 1) * k + 2]);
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
