//! FireRedTTS3-Base's generator (fireredtts3/llm/fireredtts3_base.py `FireRedTTS3BaseCore.generate`): no audio tokens -
//! each step makes a patch of 4 RedAE latents (64 wide, 25 a second) by flow matching, conditioned on a Qwen3 backbone.
//!
//! ```text
//!   prompt rows: [spk_proj_llm(speaker)] [text embeddings] [patch_encoder(the recording's latents), a row per 4]
//!   backbone (Qwen3, 28 layers of 2,048) -> its last rows           stop head on the last one (sigmoid >= 0.5, after 6 patches)
//!   a patch:  DiT (11 layers of 1,024: attention, a convolution, an MLP, each time-modulated) over 12 rows -
//!             [the last 8 latents, the patch (noise)], conditioned on [dit_head(backbone rows 2 back .. now), speaker],
//!             10 Euler steps (t = 1 - cos(pi t / 2)), guided 2.0 against the zeroed condition;
//!             the patch through the patch encoder (8 layers over [cls, 4 latents]) into the backbone's next row
//! ```
//!
//! The attention of the patch encoder and the DiT rotates feature pairs (2i, 2i + 1); their query and key matrices'
//! rows are permuted at load so that the pairs are halves (i, i + 32) - the same scores - and the kernels rotate halves.

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

mod fast;
pub use fast::Fast;

use crate::lm::{Cache, Lm};
use crate::ops::{fp, Kern, Mat, Ops, Shards};

/// latents a patch, their width
pub const PATCH: usize = 4;
pub const FEAT: usize = 64;
/// latents of history a flow evaluation sees (2 patches)
const HIST: usize = 8;
const HID: usize = 1024;
const LLM: usize = 2048;
const SPK: usize = 512;
const HEADS: usize = 16;
const HD: usize = 64;
const EPS: f32 = 1e-6;
const DIT_LAYERS_ROWS: usize = HIST + PATCH;

/// A projection with its bias
pub struct Proj {
    m: Mat,
    b: DevBuf,
}

impl Proj {
    pub fn load(ops: &Ops, f: &Shards, name: &str) -> Result<Proj> {
        Ok(Proj { m: f.mat1(ops, &format!("{name}.weight"), false)?, b: f.dev_f32(ops, &format!("{name}.bias"))? })
    }

    pub fn apply(&self, ops: &Ops, nsd: &Nsd, x: *const f32, m: usize, xh: &DevBuf, out: *mut f32) -> Result<()> {
        self.m.apply(ops, nsd, x, m, Some(xh), None, self.b.ptr(), out)
    }

    /// The product of rows already half (`xh`, [m, k]) on the silo's oneDNN matmul: out [m, n] float32
    pub fn apply_half(&self, k: &Kern, xh: &DevBuf, m: usize, out: *mut f32) -> Result<()> {
        k.linear(xh, m, &self.m, self.b.ptr(), out.cast(), false, false)
    }

    /// The same, GELU applied and the result half into `out`
    pub fn apply_half_gelu(&self, k: &Kern, xh: &DevBuf, m: usize, out: &DevBuf) -> Result<()> {
        k.linear(xh, m, &self.m, self.b.ptr(), out.ptr(), true, true)
    }
}

/// A width-3 convolution [co, ci, 3] as a product over K = 3 ci (its input unfolded by the kernel before it: row r =
/// [x[r - 1], x[r], x[r + 1]]), half, with its bias
fn conv_prod(ops: &Ops, f: &Shards, name: &str) -> Result<Proj> {
    let w = f.f32(&format!("{name}.weight"))?;
    let b = f.f32(&format!("{name}.bias"))?;
    let (co, ci) = (b.len(), w.len() / b.len() / 3);
    // new [co, tap, ci] from [co, ci, tap]
    let mut t = vec![0f32; w.len()];
    for o in 0..co {
        for c in 0..ci {
            for k in 0..3 {
                t[(o * 3 + k) * ci + c] = w[(o * ci + c) * 3 + k];
            }
        }
    }
    Ok(Proj { m: Mat::from_host(ops, &t, co, 3 * ci)?, b: DevBuf::from_f32(&ops.gpu, &b)? })
}

/// q, k, v of an attention as one matrix (rows q, k, v), q and k with each head's rows in pairs-as-halves order, and the bias
fn qkv_pairs(ops: &Ops, f: &Shards, pre: &str) -> Result<Proj> {
    let mut w: Vec<f32> = Vec::new();
    let mut b: Vec<f32> = Vec::new();
    for (i, part) in ["to_q", "to_k", "to_v"].iter().enumerate() {
        let (wm, bm) = (f.f32(&format!("{pre}{part}.weight"))?, f.f32(&format!("{pre}{part}.bias"))?);
        let k = wm.len() / bm.len();
        // new row j of each head <- the old row 2j (j < 32) or 2(j - 32) + 1
        let order: Vec<usize> = (0..bm.len()).map(|r| {
            let (h, j) = (r / HD, r % HD);
            if i == 2 { r } else { h * HD + if j < HD / 2 { 2 * j } else { 2 * (j - HD / 2) + 1 } }
        }).collect();
        for &o in &order {
            w.extend_from_slice(&wm[o * k..(o + 1) * k]);
            b.push(bm[o]);
        }
    }
    let n = b.len();
    Ok(Proj { m: Mat::from_host(ops, &w, n, w.len() / n)?, b: DevBuf::from_f32(&ops.gpu, &b)? })
}

/// Buffers for a stack of `rows` rows of 1,024 (the patch encoder's and the flow head's)
pub struct Work {
    x: DevBuf,
    hb: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    gu: DevBuf,
    tmp: DevBuf,
    t2: DevBuf,
    xh: DevBuf,
}

impl Work {
    pub fn new(ops: &Ops, rows: usize) -> Result<Work> {
        let g = &ops.gpu;
        let r = rows.max(2);
        Ok(Work {
            x: DevBuf::f32(g, r * HID)?,
            hb: DevBuf::f32(g, r * HID)?,
            qkv: DevBuf::f32(g, r * 3 * HID)?,
            att: DevBuf::f32(g, r * HID)?,
            gu: DevBuf::f32(g, r * 4 * HID)?,
            tmp: DevBuf::f32(g, r * HID)?,
            t2: DevBuf::f32(g, r * HID)?,
            xh: DevBuf::new(g, r * 4 * HID * 2)?,
        })
    }
}

fn rope_pairs(ops: &Ops) -> Result<DevBuf> {
    DevBuf::from_f32(&ops.gpu, &(0..HD / 2).map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / HD as f32)).collect::<Vec<f32>>())
}

struct PeBlock {
    n1: DevBuf,
    qkv: Proj,
    o: Proj,
    n2: DevBuf,
    up: Proj,
    down: Proj,
}

/// The patch encoder: 4 latents to one backbone row
pub struct PatchEnc {
    in_proj: Proj,
    cls: DevBuf,
    blocks: Vec<PeBlock>,
    out_norm: DevBuf,
    out: Proj,
    rope: DevBuf,
}

impl PatchEnc {
    fn load(ops: &Ops, f: &Shards) -> Result<PatchEnc> {
        let mut blocks = Vec::new();
        for l in 0..8 {
            let p = format!("patch_encoder.blocks.{l}.");
            blocks.push(PeBlock {
                n1: f.dev_f32(ops, &format!("{p}norm1.weight"))?,
                qkv: qkv_pairs(ops, f, &format!("{p}attn."))?,
                o: Proj::load(ops, f, &format!("{p}attn.to_out.0"))?,
                n2: f.dev_f32(ops, &format!("{p}norm2.weight"))?,
                up: Proj::load(ops, f, &format!("{p}mlp.ff.0.0"))?,
                down: Proj::load(ops, f, &format!("{p}mlp.ff.2"))?,
            });
        }
        Ok(PatchEnc {
            in_proj: Proj::load(ops, f, "patch_encoder.in_proj")?,
            cls: f.dev_f32(ops, "patch_encoder.cls_tok")?,
            blocks,
            out_norm: f.dev_f32(ops, "patch_encoder.out_proj.norm_final.weight")?,
            out: Proj::load(ops, f, "patch_encoder.out_proj.linear")?,
            rope: rope_pairs(ops)?,
        })
    }

    /// `p` patches: lat [p * 4, 64] to out [p, 2,048]; `w` of at least 5 p rows
    pub fn forward(&self, ops: &Ops, nsd: &Nsd, w: &Work, lat: *const f32, p: usize, out: *mut f32) -> Result<()> {
        let n = 5 * p;
        self.in_proj.apply(ops, nsd, lat, p * PATCH, &w.xh, w.tmp.fp())?;
        ops.group_in(w.tmp.fp(), &self.cls, p, PATCH, HID, true, w.x.fp())?;
        for b in &self.blocks {
            nsd.rms_norm_mod(w.x.ptr(), Dt::F32, n, HID, b.n1.ptr(), EPS, none(), none(), none(), w.hb.ptr(), Dt::F32)?;
            b.qkv.apply(ops, nsd, w.hb.fp(), n, &w.xh, w.qkv.fp())?;
            ops.qk_rope(w.qkv.fp(), 3 * HID, n, 5, HEADS, HD, None, 0.0, Some(&self.rope), 0)?;
            ops.qk_rope(fp(&w.qkv, HID), 3 * HID, n, 5, HEADS, HD, None, 0.0, Some(&self.rope), 0)?;
            ops.local_attn(w.qkv.fp(), fp(&w.qkv, HID), fp(&w.qkv, 2 * HID), p, 5, HEADS, HEADS, HD, 3 * HID, 3 * HID, w.att.fp())?;
            b.o.apply(ops, nsd, w.att.fp(), n, &w.xh, w.tmp.fp())?;
            ops.add(w.x.fp(), w.tmp.fp(), n * HID)?;
            nsd.rms_norm_mod(w.x.ptr(), Dt::F32, n, HID, b.n2.ptr(), EPS, none(), none(), none(), w.hb.ptr(), Dt::F32)?;
            b.up.apply(ops, nsd, w.hb.fp(), n, &w.xh, w.gu.fp())?;
            nsd.gelu(w.gu.ptr(), Dt::F32, n * 4 * HID, true)?;
            b.down.apply(ops, nsd, w.gu.fp(), n, &w.xh, w.tmp.fp())?;
            ops.add(w.x.fp(), w.tmp.fp(), n * HID)?;
        }
        nsd.rms_norm_mod(w.x.ptr(), Dt::F32, n, HID, self.out_norm.ptr(), EPS, none(), none(), none(), w.hb.ptr(), Dt::F32)?;
        ops.rows(w.hb.fp(), w.tmp.fp(), p, HID, 5, 0)?;
        self.out.apply(ops, nsd, w.tmp.fp(), p, &w.xh, out)
    }
}

struct DitBlock {
    n1: DevBuf,
    n2: DevBuf,
    n3: DevBuf,
    qkv: Proj,
    o: Proj,
    /// the convolutions: float32 [co, ci, 3] on the shared path, half products on the silo's
    c1: Option<DevBuf>,
    c1_b: Option<DevBuf>,
    c2: Option<DevBuf>,
    c2_b: Option<DevBuf>,
    c1p: Option<Proj>,
    c2p: Option<Proj>,
    up: Proj,
    down: Proj,
    ada: Proj,
}

/// The flow head
pub struct Dit {
    in_proj: Proj,
    t_in: Proj,
    t_out: Proj,
    blocks: Vec<DitBlock>,
    fin_ada: Proj,
    fin: Proj,
    rope: DevBuf,
    rows0: DevBuf,
}

/// The time-dependent modulations of every evaluation of a request (the same for every patch): per step, per layer, 9 x 1,024
/// (shift / scale / gate of the attention, the MLP, the convolution), and the final layer's 2 x 1,024
pub struct Mods {
    table: DevBuf,
    fin: DevBuf,
    pub t: Vec<f32>,
}

/// The flow head's buffers: two evaluations of 12 rows
pub struct DitWork {
    w: Work,
    xin: DevBuf,
    pub xt: DevBuf,
    v: DevBuf,
    t1: DevBuf,
    /// the MLP's hidden rows, half
    gh: DevBuf,
}

impl DitWork {
    pub fn new(ops: &Ops) -> Result<DitWork> {
        let g = &ops.gpu;
        Ok(DitWork {
            w: Work::new(ops, 2 * DIT_LAYERS_ROWS)?,
            xin: DevBuf::f32(g, 2 * DIT_LAYERS_ROWS * (FEAT + HID + SPK))?,
            xt: DevBuf::f32(g, DIT_LAYERS_ROWS * FEAT)?,
            v: DevBuf::f32(g, 2 * DIT_LAYERS_ROWS * FEAT)?,
            t1: DevBuf::f32(g, 2 * DIT_LAYERS_ROWS * HID)?,
            gh: DevBuf::new(g, 2 * DIT_LAYERS_ROWS * 3 * HID * 2)?,
        })
    }
}

impl Dit {
    fn load(ops: &Ops, f: &Shards, fast: bool, log: &mut dyn FnMut(String)) -> Result<Dit> {
        let mut blocks = Vec::new();
        for l in 0..11 {
            let p = format!("dit.blocks.{l}.");
            let (c1p, c2p) = if fast { (Some(conv_prod(ops, f, &format!("{p}conv.block.0"))?), Some(conv_prod(ops, f, &format!("{p}conv.block.2"))?)) } else { (None, None) };
            let dev = |n: &str| -> Result<Option<DevBuf>> { if fast { Ok(None) } else { Ok(Some(f.dev_f32(ops, &format!("{p}{n}"))?)) } };
            blocks.push(DitBlock {
                n1: f.dev_f32(ops, &format!("{p}norm1.weight"))?,
                n2: f.dev_f32(ops, &format!("{p}norm2.weight"))?,
                n3: f.dev_f32(ops, &format!("{p}norm3.weight"))?,
                qkv: qkv_pairs(ops, f, &format!("{p}attn."))?,
                o: Proj::load(ops, f, &format!("{p}attn.to_out.0"))?,
                c1: dev("conv.block.0.weight")?,
                c1_b: dev("conv.block.0.bias")?,
                c2: dev("conv.block.2.weight")?,
                c2_b: dev("conv.block.2.bias")?,
                c1p,
                c2p,
                up: Proj::load(ops, f, &format!("{p}mlp.ff.0.0"))?,
                down: Proj::load(ops, f, &format!("{p}mlp.ff.2"))?,
                ada: Proj::load(ops, f, &format!("{p}adaLN_modulation.1"))?,
            });
            if l == 0 {
                log("flow head: layer 0 loaded".into());
            }
        }
        let rows0 = DevBuf::new(&ops.gpu, 2 * DIT_LAYERS_ROWS * 4)?;
        rows0.fill(0)?;
        Ok(Dit {
            in_proj: Proj::load(ops, f, "dit.in_proj")?,
            t_in: Proj::load(ops, f, "dit.t_embedder.time_mlp.0")?,
            t_out: Proj::load(ops, f, "dit.t_embedder.time_mlp.2")?,
            blocks,
            fin_ada: Proj::load(ops, f, "dit.final_layer.adaLN_modulation.1")?,
            fin: Proj::load(ops, f, "dit.final_layer.linear")?,
            rope: rope_pairs(ops)?,
            rows0,
        })
    }

    /// The modulations for the times `t` (the sampler's, one per step)
    pub fn mods(&self, ops: &Ops, nsd: &Nsd, t: &[f32]) -> Result<Mods> {
        let g = &ops.gpu;
        let l = self.blocks.len();
        let table = DevBuf::f32(g, t.len() * l * 9 * HID)?;
        let fin = DevBuf::f32(g, t.len() * 2 * HID)?;
        let xh = DevBuf::new(g, 1024 * 2)?;
        let (sin, c1, c) = (DevBuf::f32(g, 256)?, DevBuf::f32(g, HID)?, DevBuf::f32(g, HID)?);
        let s = DevBuf::f32(g, HID)?;
        for (i, tv) in t.iter().enumerate() {
            let half = 128;
            let e = (10000f32).ln() / (half as f32 - 1.0);
            let a: Vec<f32> = (0..half).map(|j| 1000.0 * tv * (-(j as f32) * e).exp()).collect();
            let emb: Vec<f32> = a.iter().map(|x| x.sin()).chain(a.iter().map(|x| x.cos())).collect();
            sin.write(0, &crate::talker_bytes(&emb))?;
            self.t_in.apply(ops, nsd, sin.fp(), 1, &xh, c1.fp())?;
            ops.silu(c1.fp(), HID)?;
            self.t_out.apply(ops, nsd, c1.fp(), 1, &xh, c.fp())?;
            for (li, b) in self.blocks.iter().enumerate() {
                s.copy_within(0, &c, 0, HID * 4)?;
                ops.silu(s.fp(), HID)?;
                b.ada.apply(ops, nsd, s.fp(), 1, &xh, fp(&table, (i * l + li) * 9 * HID))?;
            }
            s.copy_within(0, &c, 0, HID * 4)?;
            ops.silu(s.fp(), HID)?;
            self.fin_ada.apply(ops, nsd, s.fp(), 1, &xh, fp(&fin, i * 2 * HID))?;
        }
        g.sync()?;
        Ok(Mods { table, fin, t: t.to_vec() })
    }

    /// One evaluation (step `step` of the modulations): xt [12, 64] (the history, the patch), the backbone condition `bb3`
    /// [3, 1,024] (each row for 4 latents) and the speaker `spk` [512]; the velocities in w.v [2, 12, 64] (guided, unguided)
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&self, ops: &Ops, nsd: &Nsd, d: &DitWork, m: &Mods, step: usize, bb3: &DevBuf, spk: &DevBuf) -> Result<()> {
        let w = &d.w;
        let n = 2 * DIT_LAYERS_ROWS;
        let r = DIT_LAYERS_ROWS;
        ops.dit_in(d.xt.fp(), bb3.fp(), spk.fp(), r, FEAT, HID, SPK, PATCH, d.xin.fp())?;
        self.in_proj.apply(ops, nsd, d.xin.fp(), n, &w.xh, w.x.fp())?;
        let l = self.blocks.len();
        let chunk = |li: usize, j: usize| -> *const f32 { fp(&m.table, (step * l + li) * 9 * HID + j * HID) };
        let z = self.rows0.ptr() as *const i32;
        for (li, b) in self.blocks.iter().enumerate() {
            // attention: shift, scale, gate = 0, 1, 2
            nsd.rms_norm_mod(w.x.ptr(), Dt::F32, n, HID, b.n1.ptr(), EPS, z.cast(), chunk(li, 1).cast(), chunk(li, 0).cast(), w.hb.ptr(), Dt::F32)?;
            b.qkv.apply(ops, nsd, w.hb.fp(), n, &w.xh, w.qkv.fp())?;
            ops.qk_rope(w.qkv.fp(), 3 * HID, n, r, HEADS, HD, None, 0.0, Some(&self.rope), 0)?;
            ops.qk_rope(fp(&w.qkv, HID), 3 * HID, n, r, HEADS, HD, None, 0.0, Some(&self.rope), 0)?;
            ops.local_attn(w.qkv.fp(), fp(&w.qkv, HID), fp(&w.qkv, 2 * HID), 2, r, HEADS, HEADS, HD, 3 * HID, 3 * HID, w.att.fp())?;
            b.o.apply(ops, nsd, w.att.fp(), n, &w.xh, w.tmp.fp())?;
            nsd.gate_add(w.x.ptr(), Dt::F32, n, HID, w.tmp.ptr(), Dt::F32, none(), chunk(li, 2).cast())?;
            // the convolution: shift, scale, gate = 6, 7, 8
            nsd.rms_norm_mod(w.x.ptr(), Dt::F32, n, HID, b.n2.ptr(), EPS, z.cast(), chunk(li, 7).cast(), chunk(li, 6).cast(), w.hb.ptr(), Dt::F32)?;
            for bi in 0..2 {
                ops.transpose(fp(&w.hb, bi * r * HID), r, HID, fp(&d.t1, bi * r * HID))?;
            }
            let (c1, c1_b, c2, c2_b) = (b.c1.as_ref(), b.c1_b.as_ref(), b.c2.as_ref(), b.c2_b.as_ref());
            let (Some(c1), Some(c1_b), Some(c2), Some(c2_b)) = (c1, c1_b, c2, c2_b) else { return Err(Error("the flow head's float32 convolutions are not loaded (silo path)".into())) };
            ops.conv_same(d.t1.fp(), 2, HID, r, c1, HID, 3, c1_b.fp(), w.t2.fp())?;
            ops.mish(w.t2.fp(), 2 * HID * r)?;
            ops.conv_same(w.t2.fp(), 2, HID, r, c2, HID, 3, c2_b.fp(), d.t1.fp())?;
            for bi in 0..2 {
                ops.transpose(fp(&d.t1, bi * r * HID), HID, r, fp(&w.tmp, bi * r * HID))?;
            }
            nsd.gate_add(w.x.ptr(), Dt::F32, n, HID, w.tmp.ptr(), Dt::F32, none(), chunk(li, 8).cast())?;
            // the MLP: shift, scale, gate = 3, 4, 5
            nsd.rms_norm_mod(w.x.ptr(), Dt::F32, n, HID, b.n3.ptr(), EPS, z.cast(), chunk(li, 4).cast(), chunk(li, 3).cast(), w.hb.ptr(), Dt::F32)?;
            b.up.apply(ops, nsd, w.hb.fp(), n, &w.xh, w.gu.fp())?;
            nsd.gelu(w.gu.ptr(), Dt::F32, n * 3 * HID, true)?;
            b.down.apply(ops, nsd, w.gu.fp(), n, &w.xh, w.tmp.fp())?;
            nsd.gate_add(w.x.ptr(), Dt::F32, n, HID, w.tmp.ptr(), Dt::F32, none(), chunk(li, 5).cast())?;
        }
        nsd.layer_norm(w.x.ptr(), Dt::F32, n, HID, none(), none(), EPS, w.hb.ptr(), Dt::F32)?;
        let (shift, scale) = (fp(&m.fin, step * 2 * HID), fp(&m.fin, step * 2 * HID + HID));
        ops.modulate(w.hb.fp(), n, HID, scale, shift, w.x.fp())?;
        self.fin.apply(ops, nsd, w.x.fp(), n, &w.xh, d.v.fp())
    }

    /// `forward` on the silo's kernels (kernels/audio/fireredtts3/silo/frd.cpp): a block's steps fused, every product's input
    /// written half by the kernel before it, the convolutions as products over K = 3 x 1,024; half convolution weights
    #[allow(clippy::too_many_arguments)]
    pub fn forward_fast(&self, ops: &Ops, nsd: &Nsd, k: &Kern, d: &DitWork, m: &Mods, step: usize, bb3: &DevBuf, spk: &DevBuf) -> Result<()> {
        let w = &d.w;
        let n = 2 * DIT_LAYERS_ROWS;
        let r = DIT_LAYERS_ROWS;
        ops.dit_in(d.xt.fp(), bb3.fp(), spk.fp(), r, FEAT, HID, SPK, PATCH, d.xin.fp())?;
        self.in_proj.apply(ops, nsd, d.xin.fp(), n, &w.xh, w.x.fp())?;
        let l = self.blocks.len();
        let chunk = |li: usize, j: usize| -> *const f32 { fp(&m.table, (step * l + li) * 9 * HID + j * HID) };
        let mut pend: Option<(*const f32, *const f32)> = None;
        for (li, b) in self.blocks.iter().enumerate() {
            let (Some(c1), Some(c2)) = (&b.c1p, &b.c2p) else { return Err(Error("the flow head's half convolutions are not loaded".into())) };
            // attention: shift, scale, gate = 0, 1, 2 (the previous block's last gated add first)
            k.norm_mod(w.x.fp(), pend, Some(&b.n1), chunk(li, 1), chunk(li, 0), EPS, n, &w.xh, 0, false)?;
            b.qkv.apply_half(k, &w.xh, n, w.qkv.fp())?;
            k.dit_attn(w.qkv.fp(), &self.rope, 2, &w.xh)?;
            b.o.apply_half(k, &w.xh, n, w.tmp.fp())?;
            // the convolution: shift, scale, gate = 6, 7, 8
            k.norm_mod(w.x.fp(), Some((w.tmp.fp(), chunk(li, 2))), Some(&b.n2), chunk(li, 7), chunk(li, 6), EPS, n, &w.xh, r, false)?;
            c1.apply_half(k, &w.xh, n, w.t2.fp())?;
            k.mish_unfold(w.t2.fp(), n, HID, &w.xh, r)?;
            c2.apply_half(k, &w.xh, n, w.tmp.fp())?;
            // the MLP: shift, scale, gate = 3, 4, 5
            k.norm_mod(w.x.fp(), Some((w.tmp.fp(), chunk(li, 8))), Some(&b.n3), chunk(li, 4), chunk(li, 3), EPS, n, &w.xh, 0, false)?;
            b.up.apply_half_gelu(k, &w.xh, n, &d.gh)?;
            b.down.apply_half(k, &d.gh, n, w.tmp.fp())?;
            pend = Some((w.tmp.fp(), chunk(li, 5)));
        }
        let (shift, scale) = (fp(&m.fin, step * 2 * HID), fp(&m.fin, step * 2 * HID + HID));
        k.norm_mod(w.x.fp(), pend, None, scale, shift, EPS, n, &w.xh, 0, true)?;
        self.fin.apply_half(k, &w.xh, n, d.v.fp())
    }

    pub fn velocity<'a>(&self, d: &'a DitWork) -> &'a DevBuf {
        &d.v
    }
}

pub struct Model {
    pub base: Lm,
    pub pe: PatchEnc,
    pub dit: Dit,
    spk_llm: Proj,
    spk_dit: Proj,
    dit_head: Proj,
    /// the stop head, on the host
    stop_w: Vec<f32>,
    stop_b: f32,
}

/// A generation's buffers
pub struct Session {
    pub bb: Cache,
    /// the latents so far (8 zero rows of history, the recording's, then the made ones)
    pub lat: DevBuf,
    pub lat_n: usize,
    /// the backbone's rows that condition the flow head (2 zero rows, then a row a patch)
    bc: DevBuf,
    pub bc_n: usize,
    pub dw: DitWork,
    pe1: Work,
    pub pe_out: DevBuf,
    pub spk: DevBuf,
    spk_d: DevBuf,
    bb3: DevBuf,
    xh: DevBuf,
    /// the prompt's rows
    pub n: usize,
}

/// The sampler's times: 0 to 1 in n steps, t = 1 - cos(pi t / 2)
pub fn t_span(n: usize) -> Vec<f32> {
    (0..=n).map(|i| 1.0 - (i as f32 / n as f32 * std::f32::consts::FRAC_PI_2).cos()).collect()
}

impl Model {
    pub fn load(ops: &Ops, f: &Shards, fast: bool, log: &mut dyn FnMut(String)) -> Result<Model> {
        let t0 = std::time::Instant::now();
        let base = Lm::load(ops, f, "backbone_llm.", 1e-6, 1_000_000.0)?;
        log(format!("backbone: {} layers of {} in {:.0} s", base.layers(), base.hidden, t0.elapsed().as_secs_f64()));
        let pe = PatchEnc::load(ops, f)?;
        let dit = Dit::load(ops, f, fast, log)?;
        let sw = f.f32("stop_head.weight")?;
        Ok(Model {
            base,
            pe,
            dit,
            spk_llm: Proj::load(ops, f, "spk_proj_llm")?,
            spk_dit: Proj::load(ops, f, "spk_proj_dit")?,
            dit_head: Proj::load(ops, f, "dit_head")?,
            stop_w: sw,
            stop_b: f.f32("stop_head.bias")?[0],
        })
    }

    /// The stop head's logit of a backbone row
    pub fn stop_logit(&self, row: &[f32]) -> f32 {
        row.iter().zip(&self.stop_w).map(|(a, b)| a * b).sum::<f32>() + self.stop_b
    }

    /// Buffers for a prompt of `n` rows and up to `max` patches after it, `p` of them the recording's
    pub fn session(&self, ops: &Ops, n: usize, p: usize, max: usize) -> Result<Session> {
        let g = &ops.gpu;
        Ok(Session {
            bb: self.base.cache(ops, n, n + max + 1)?,
            lat: DevBuf::f32(g, (HIST + (p + max) * PATCH) * FEAT)?,
            lat_n: HIST,
            bc: DevBuf::f32(g, (2 + p + max + 1) * LLM)?,
            bc_n: 2,
            dw: DitWork::new(ops)?,
            pe1: Work::new(ops, 5)?,
            pe_out: DevBuf::f32(g, LLM)?,
            spk: DevBuf::f32(g, SPK)?,
            spk_d: DevBuf::f32(g, SPK)?,
            bb3: DevBuf::f32(g, 3 * HID)?,
            xh: DevBuf::new(g, 4 * LLM * 2)?,
            n,
        })
    }

    /// The prompt through the backbone: `tokens` (their embedding rows `emb`, [L, 2,048] host floats), the recording's
    /// latents [P * 4, 64] and the speaker [512]; the backbone's rows are in s.bb.out afterwards
    pub fn prefill(&self, ops: &Ops, nsd: &Nsd, s: &mut Session, emb: &[f32], lat: &[f32], spk: &[f32]) -> Result<()> {
        let l = emb.len() / LLM;
        let p = lat.len() / (PATCH * FEAT);
        if 1 + l + p != s.n {
            return Err(Error(format!("a prompt of {} rows, the session {}", 1 + l + p, s.n)));
        }
        s.spk.write(0, &crate::talker_bytes(spk))?;
        self.spk_llm.apply(ops, nsd, s.spk.fp(), 1, &s.xh, s.bb.x.fp())?;
        s.bb.x.write(LLM * 4, &crate::talker_bytes(emb))?;
        // the recording's latents: history of zeros, then them
        s.lat.write(0, &vec![0u8; HIST * FEAT * 4])?;
        s.lat.write(HIST * FEAT * 4, &crate::talker_bytes(lat))?;
        s.lat_n = HIST + p * PATCH;
        if p > 0 {
            let w = Work::new(ops, 5 * p)?;
            let pe = DevBuf::f32(&ops.gpu, p * LLM)?;
            self.pe.forward(ops, nsd, &w, fp(&s.lat, HIST * FEAT), p, pe.fp())?;
            s.bb.x.copy_within((1 + l) * LLM * 4, &pe, 0, p * LLM * 4)?;
        }
        self.base.pass(ops, nsd, &s.bb, s.n, 0)?;
        // the flow head's backbone condition: 2 zero rows, then the rows of the recording's patches
        s.bc.fill(0)?;
        if p > 0 {
            s.bc.copy_within(2 * LLM * 4, &s.bb.out, (s.n - p) * LLM * 4, p * LLM * 4)?;
        }
        s.bc_n = 2 + p;
        Ok(())
    }

    /// The backbone row `r` of its last pass, on the host
    pub fn row(&self, s: &Session, r: usize) -> Result<Vec<f32>> {
        let mut b = vec![0u8; LLM * 4];
        s.bb.out.read(r * LLM * 4, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Append backbone rows [r0, r0 + k) of the last pass to the flow head's condition
    pub fn push_cond(&self, s: &mut Session, r0: usize, k: usize) -> Result<()> {
        s.bc.copy_within(s.bc_n * LLM * 4, &s.bb.out, r0 * LLM * 4, k * LLM * 4)?;
        s.bc_n += k;
        Ok(())
    }

    /// One patch [4 x 64] by flow matching from `noise` [4 x 64] (patch-major), `steps` Euler steps, guidance `cfg`; the patch
    /// joins the latents
    pub fn sample(&self, ops: &Ops, nsd: &Nsd, s: &Session, m: &Mods, noise: &[f32], cfg: f32) -> Result<Vec<f32>> {
        // the condition: dit_head over the last 3 rows, the speaker through spk_proj_dit
        self.dit_head.apply(ops, nsd, fp(&s.bc, (s.bc_n - 3) * LLM), 3, &s.xh, s.bb3.fp())?;
        let d = &s.dw;
        d.xt.copy_within(0, &s.lat, (s.lat_n - HIST) * FEAT * 4, HIST * FEAT * 4)?;
        d.xt.write(HIST * FEAT * 4, &crate::talker_bytes(noise))?;
        let steps = m.t.len() - 1;
        for i in 0..steps {
            self.dit.forward(ops, nsd, d, m, i, &s.bb3, &s.spk_d)?;
            ops.euler(d.xt.fp(), self.dit.velocity(d).fp(), DIT_LAYERS_ROWS, PATCH, FEAT, m.t[i + 1] - m.t[i], cfg)?;
        }
        let mut b = vec![0u8; PATCH * FEAT * 4];
        d.xt.read(HIST * FEAT * 4, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// One flow evaluation on host arrays (a check's): xt [12, 64], bb3 [3, 1,024], spk [512] (after the projections), step
    /// `step` of `m`; the velocities [2, 12, 64]
    #[allow(clippy::too_many_arguments)]
    pub fn flow_eval(&self, ops: &Ops, nsd: &Nsd, kern: Option<&Kern>, m: &Mods, step: usize, xt: &[f32], bb3: &[f32], spk: &[f32]) -> Result<Vec<f32>> {
        let d = DitWork::new(ops)?;
        d.xt.write(0, &crate::talker_bytes(xt))?;
        let (b, k) = (DevBuf::from_f32(&ops.gpu, bb3)?, DevBuf::from_f32(&ops.gpu, spk)?);
        match kern {
            Some(kern) => self.dit.forward_fast(ops, nsd, kern, &d, m, step, &b, &k)?,
            None => self.dit.forward(ops, nsd, &d, m, step, &b, &k)?,
        }
        d.v.to_f32()
    }

    /// The speaker's condition of the flow head (once a request)
    pub fn set_speaker(&self, ops: &Ops, nsd: &Nsd, s: &Session) -> Result<()> {
        self.spk_dit.apply(ops, nsd, s.spk.fp(), 1, &s.xh, s.spk_d.fp())
    }

    /// The patch [4 x 64] (the made one, or a check's forced one) fed back: into the latents, through the patch encoder, and
    /// one backbone row at position `p0`
    pub fn advance(&self, ops: &Ops, nsd: &Nsd, s: &mut Session, patch: &[f32], p0: usize) -> Result<()> {
        s.lat.write(s.lat_n * FEAT * 4, &crate::talker_bytes(patch))?;
        self.pe.forward(ops, nsd, &s.pe1, fp(&s.lat, s.lat_n * FEAT), 1, s.pe_out.fp())?;
        s.lat_n += PATCH;
        s.bb.x.copy_within(0, &s.pe_out, 0, LLM * 4)?;
        self.base.pass(ops, nsd, &s.bb, 1, p0)
    }
}

