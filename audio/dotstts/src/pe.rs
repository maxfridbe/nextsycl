//! The semantic (patch) encoder (dots_tts/modules/backbone/encoder.py `VAESemanticEncoder`): each patch of 4 raw VAE
//! latents to one LLM row.
//!
//! ```text
//!   latents [4, 128] -> causal conv (k 2, stride 2) -> 2 rows -> in_proj (1,024)
//!   -> 24 layers: RMS norm, causal attention over every row so far (16 heads of 64, no positions), RMS norm, MLP (SiLU, 4,096)
//!   -> the 2 rows side by side (2,048) -> out_proj (1,536)
//! ```
//!
//! The causal convolution reads the latent before each pair and the pair: as a product it is [W0 W1] over two rows
//! side by side, which a latent buffer with one zero row ahead holds contiguously (rows 2j, 2j + 1 of it are latents
//! 2j - 1, 2j).

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;

use crate::ops::{fp, nul, Mat, Ops, Pos, Proj, Shards};

pub const HID: usize = 1024;
const HEADS: usize = 16;
const HD: usize = 64;
const FFN: usize = 4096;
/// nn.RMSNorm without an eps: float32's epsilon
pub const EPS32: f32 = f32::EPSILON;

struct Layer {
    n1: DevBuf,
    qkv: Mat,
    o: Proj,
    n2: DevBuf,
    fc1: Proj,
    fc2: Proj,
}

pub struct PatchEnc {
    ds: Proj,
    in_proj: Proj,
    layers: Vec<Layer>,
    out: Proj,
    pub latent: usize,
}

/// A generation's encoder state: the raw latents so far (one zero row ahead), the caches, work buffers
pub struct PeState {
    /// [1 + rows, 128]: a zero row, then the latents
    pub lat: DevBuf,
    pub lat_n: usize,
    k: Vec<DevBuf>,
    v: Vec<DevBuf>,
    t: usize,
    /// rows through the layers so far (2 a patch)
    pub pos: usize,
    w: Work,
}

struct Work {
    x: DevBuf,
    hb: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    f1: DevBuf,
    tmp: DevBuf,
    xh: DevBuf,
    rows: usize,
}

impl Work {
    fn new(ops: &Ops, rows: usize) -> Result<Work> {
        let g = &ops.gpu;
        let r = rows.max(2);
        Ok(Work {
            x: DevBuf::f32(g, r * HID)?,
            hb: DevBuf::f32(g, r * HID)?,
            qkv: DevBuf::f32(g, r * 3 * HID)?,
            att: DevBuf::f32(g, r * HID)?,
            f1: DevBuf::f32(g, r * FFN)?,
            tmp: DevBuf::f32(g, r * HID)?,
            xh: DevBuf::new(g, r * FFN * 2)?,
            rows: r,
        })
    }
}

impl PatchEnc {
    pub fn load(ops: &Ops, f: &Shards) -> Result<PatchEnc> {
        let p = "patch_encoder.";
        // the causal conv [co, ci, 2] as a product over [x(2j - 1), x(2j)]: W'[co][k * ci + c] = w[co][c][k]
        let w = f.f32(&format!("{p}ds_proj.weight"))?;
        let s = f.shape(&format!("{p}ds_proj.weight"))?;
        let (co, ci, kk) = (s[0], s[1], s[2]);
        if kk != 2 {
            return Err(Error(format!("patch encoder: a downsample of {kk} taps, not 2")));
        }
        let mut t = vec![0f32; co * ci * 2];
        for o in 0..co {
            for c in 0..ci {
                for k in 0..2 {
                    t[o * 2 * ci + k * ci + c] = w[(o * ci + c) * 2 + k];
                }
            }
        }
        let ds = Proj { m: Mat::from_host(ops, &t, co, 2 * ci)?, b: Some(f.dev_f32(ops, &format!("{p}ds_proj.bias"))?) };
        let mut layers = Vec::new();
        for l in 0.. {
            let q = format!("{p}encoder.layers.{l}.");
            if !f.has(&format!("{q}attn_norm.weight")) {
                break;
            }
            layers.push(Layer {
                n1: f.dev_f32(ops, &format!("{q}attn_norm.weight"))?,
                qkv: f.mat(ops, &[&format!("{q}attn.q_proj.weight"), &format!("{q}attn.k_proj.weight"), &format!("{q}attn.v_proj.weight")])?,
                o: Proj::load(ops, f, &format!("{q}attn.o_proj"))?,
                n2: f.dev_f32(ops, &format!("{q}ffn_norm.weight"))?,
                fc1: Proj::load(ops, f, &format!("{q}ffn.fc1"))?,
                fc2: Proj::load(ops, f, &format!("{q}ffn.fc2"))?,
            });
        }
        if f.has(&format!("{p}encoder.layers.0.attn.q_norm.weight")) {
            return Err(Error("patch encoder: q / k norms in the checkpoint (this engine's encoder has none)".into()));
        }
        let out = Proj::load(ops, f, &format!("{p}out_proj"))?;
        Ok(PatchEnc { ds, in_proj: Proj::load(ops, f, &format!("{p}in_proj"))?, layers, out, latent: ci })
    }

    pub fn bytes(&self) -> usize {
        self.layers.iter().map(|l| l.qkv.bytes() + l.o.m.bytes() + l.fc1.m.bytes() + l.fc2.m.bytes()).sum()
    }

    /// State for up to `patches` patches (4 latents each), work buffers for `rows` latents at once
    pub fn state(&self, ops: &Ops, patches: usize, rows: usize) -> Result<PeState> {
        let g = &ops.gpu;
        let t = 2 * patches;
        let lat = DevBuf::f32(g, (1 + 4 * patches) * self.latent)?;
        lat.fill(0)?;
        Ok(PeState {
            lat,
            lat_n: 0,
            k: (0..self.layers.len()).map(|_| DevBuf::new(g, HEADS * t * HD * 4)).collect::<Result<_>>()?,
            v: (0..self.layers.len()).map(|_| DevBuf::new(g, HEADS * t * HD * 4)).collect::<Result<_>>()?,
            t,
            pos: 0,
            w: Work::new(ops, rows.div_ceil(2).max(2))?,
        })
    }

    /// `n` raw latents (n a multiple of 4: whole patches; floats from `src_at` of `src`, [n, 128]) appended and encoded:
    /// their n / 4 LLM rows into out [n / 4, 1,536]
    pub fn push(&self, ops: &Ops, s: &mut PeState, src: &DevBuf, src_at: usize, n: usize, out: *mut f32) -> Result<()> {
        if !n.is_multiple_of(4) || n == 0 {
            return Err(Error(format!("{n} latents: whole patches of 4")));
        }
        let rows = n / 2;
        if rows > s.w.rows || s.pos + rows > s.t {
            return Err(Error(format!("patch encoder: {rows} rows at {} (room for {} / {})", s.pos, s.w.rows, s.t)));
        }
        let c = self.latent;
        // the latents after the zero row
        s.lat.copy_within((1 + s.lat_n) * c * 4, src, src_at * 4, n * c * 4)?;
        // pairs (x(2j - 1), x(2j)) start at buffer row 2j: row j of a [*, 2c] view from the first new pair
        self.encode(ops, s, fp(&s.lat, s.lat_n * c), rows, Pos::Host(s.pos), out)?;
        s.lat_n += n;
        s.pos += rows;
        Ok(())
    }

    /// One patch from the silo's window [5, 128] (the latent before the patch, then its 4: pe_in) at the device position
    /// `pos` (the caller advances it and keeps it inside the cache): its LLM row into out [1,536]
    pub fn push_win(&self, ops: &Ops, s: &PeState, win: &DevBuf, pos: *const i32, out: *mut f32) -> Result<()> {
        self.encode(ops, s, win.fp(), 2, Pos::Dev(pos), out)
    }

    /// The pairs at `pairs` ([rows, 2 x 128]) through the encoder at `pos`: their rows / 2 LLM rows into out
    fn encode(&self, ops: &Ops, s: &PeState, pairs: *const f32, rows: usize, pos: Pos, out: *mut f32) -> Result<()> {
        let w = &s.w;
        self.ds.apply(ops, pairs, rows, &w.xh, w.tmp.fp())?;
        self.in_proj.apply(ops, w.tmp.fp(), rows, &w.xh, w.x.fp())?;
        for (li, l) in self.layers.iter().enumerate() {
            ops.rms(w.x.fp(), rows, HID, &l.n1, EPS32, w.hb.fp())?;
            l.qkv.apply(ops, w.hb.fp(), rows, &w.xh, nul(), w.qkv.fp())?;
            // no positions: the rotary step of a zero-frequency table is none (only the cache's store and the attention)
            ops.store_attend(w.qkv.fp(), 3 * HID, rows, HEADS, HD, pos, &s.k[li], &s.v[li], s.t, w.att.fp())?;
            l.o.apply(ops, w.att.fp(), rows, &w.xh, w.tmp.fp())?;
            ops.add(w.x.fp(), w.tmp.fp(), rows * HID)?;
            ops.rms(w.x.fp(), rows, HID, &l.n2, EPS32, w.hb.fp())?;
            l.fc1.apply(ops, w.hb.fp(), rows, &w.xh, w.f1.fp())?;
            ops.silu(w.f1.fp(), rows * FFN)?;
            l.fc2.apply(ops, w.f1.fp(), rows, &w.xh, w.tmp.fp())?;
            ops.add(w.x.fp(), w.tmp.fp(), rows * HID)?;
        }
        // two rows side by side: [rows / 2, 2,048]
        self.out.apply(ops, w.x.fp(), rows / 2, &w.xh, out)
    }
}
