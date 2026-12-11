//! The captioner's vision tower and merger (transformers' Qwen2_5_VisionTransformerPretrainedModel, the text encoder's
//! `visual.*` tensors in its bf16 safetensors) - olmOCR-2's tower (image/olmocr2/src/vision.rs, the same model read from an
//! mmproj GGUF) adapted to these files; a copy, as an engine depends on no other engine (rule 4):
//!
//! ```text
//!   patches (14 x 14, two frames of the same picture: the convolution's two temporal kernels summed into one linear, no bias)
//!   32 blocks of 1280: RMS norm -> q, k, v (bias) -> 2D rotary positions (each head of 80: 20 frequencies of the
//!     patch's row, 20 of its column, NEOX halves; base 10000) -> attention within the patch's window (blocks 7, 15,
//!     23, 31: over the whole picture; 16 heads) -> out (bias) -> residual; RMS norm -> SwiGLU of 3420 (biases) ->
//!     residual                                                              (RMS eps 1e-6)
//!   merger: RMS norm -> a unit's 4 patches into one row of 5120 -> linear -> GELU (erf) -> linear to 3584
//! ```
//!
//! Patches are computed in window order (vlprep.rs) and the merger's rows put back in row order. Weights float32 on the card
//! (2.7 GB), activations float32.

use std::sync::Arc;

use nextsycl_core::{DevBuf, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::te::TextEncoder;
use crate::{vlffi as ffi, vlprep};

const THETA: f64 = 10000.0;
const C: usize = 1280;
const HEADS: usize = 16;
const FF: usize = 3420;
const OUT: usize = 3584;
const BLOCKS: usize = 32;
const EPS: f32 = 1e-6;
/// the blocks that attend over the whole picture (vision_config.fullatt_block_indexes)
const FULL: [usize; 4] = [7, 15, 23, 31];

struct Block {
    ln1: DevBuf,
    ln2: DevBuf,
    qkv: DevBuf,
    qkv_b: DevBuf,
    o: DevBuf,
    o_b: DevBuf,
    gu: DevBuf,
    gu_b: DevBuf,
    down: DevBuf,
    down_b: DevBuf,
}

pub struct Vision {
    gpu: Arc<Gpu>,
    patch: DevBuf,
    blocks: Vec<Block>,
    post: DevBuf,
    mm0: DevBuf,
    mm0_b: DevBuf,
    mm2: DevBuf,
    mm2_b: DevBuf,
    pub weight_bytes: u64,
}

impl Vision {
    pub fn load(te: &TextEncoder, gpu: &Arc<Gpu>) -> Result<Vision> {
        let stack = |names: &[&str]| -> Result<DevBuf> {
            let mut v = Vec::new();
            for n in names {
                v.extend(te.f32s(n)?);
            }
            DevBuf::from_f32(gpu, &v)
        };
        let mut blocks = Vec::with_capacity(BLOCKS);
        for l in 0..BLOCKS {
            let n = |s: &str| format!("visual.blocks.{l}.{s}");
            blocks.push(Block {
                ln1: stack(&[&n("norm1.weight")])?,
                ln2: stack(&[&n("norm2.weight")])?,
                qkv: stack(&[&n("attn.qkv.weight")])?,
                qkv_b: stack(&[&n("attn.qkv.bias")])?,
                o: stack(&[&n("attn.proj.weight")])?,
                o_b: stack(&[&n("attn.proj.bias")])?,
                gu: stack(&[&n("mlp.gate_proj.weight"), &n("mlp.up_proj.weight")])?,
                gu_b: stack(&[&n("mlp.gate_proj.bias"), &n("mlp.up_proj.bias")])?,
                down: stack(&[&n("mlp.down_proj.weight")])?,
                down_b: stack(&[&n("mlp.down_proj.bias")])?,
            });
        }
        // the convolution [1280][3][2][14][14]: the two frames' kernels summed (the same picture in both)
        let pw = te.f32s("visual.patch_embed.proj.weight")?;
        let pp = vlprep::PATCH * vlprep::PATCH;
        let mut sum = vec![0f32; C * 3 * pp];
        for o in 0..C {
            for c in 0..3 {
                for i in 0..pp {
                    sum[(o * 3 + c) * pp + i] = pw[((o * 3 + c) * 2) * pp + i] + pw[((o * 3 + c) * 2 + 1) * pp + i];
                }
            }
        }
        let patch = DevBuf::from_f32(gpu, &sum)?;
        let post = stack(&["visual.merger.ln_q.weight"])?;
        let mm0 = stack(&["visual.merger.mlp.0.weight"])?;
        let mm0_b = stack(&["visual.merger.mlp.0.bias"])?;
        let mm2 = stack(&["visual.merger.mlp.2.weight"])?;
        let mm2_b = stack(&["visual.merger.mlp.2.bias"])?;
        let bytes = blocks.iter().flat_map(|b| [&b.ln1, &b.ln2, &b.qkv, &b.qkv_b, &b.o, &b.o_b, &b.gu, &b.gu_b, &b.down, &b.down_b]).chain([&patch, &post, &mm0, &mm0_b, &mm2, &mm2_b])
            .map(|b| b.len as u64).sum();
        Ok(Vision { gpu: gpu.clone(), patch, blocks, post, mm0, mm0_b, mm2, mm2_b, weight_bytes: bytes })
    }

    /// The card bytes `see` holds beside the weights for `n` patches
    pub fn pass_bytes(n: usize) -> u64 {
        (n * (3 * vlprep::PATCH * vlprep::PATCH + C * 6 + 2 * FF + FF) * 4 + n / 4 * (4 * C + 2 * OUT) * 4) as u64
    }

    /// A picture's patches (vlprep.rs, window order) to its image tokens [units][3584] in row order; `tap` sees each stage
    pub fn see(&self, nsd: &Nsd, s: &vlprep::Seen, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<DevBuf> {
        let k = ffi::api()?;
        let gpu = &self.gpu;
        let n = s.pos.len();
        let hd = C / HEADS;
        let kp = s.patches.len() / n;
        let px = DevBuf::from_f32(gpu, &s.patches)?;
        let x = DevBuf::f32(gpu, n * C)?;
        nsd.linear(px.ptr(), Dt::F32, n, kp, self.patch.ptr(), C, none(), x.ptr(), Dt::F32)?;
        drop(px);
        // the rotary table: (cos, sin) a patch and pair - pairs 0..20 its row, 20..40 its column
        let half = hd / 2;
        let q4 = half / 2;
        let mut cs = vec![0f32; n * half * 2];
        for (r, &(y, xx)) in s.pos.iter().enumerate() {
            for i in 0..half {
                let (p, j) = if i < q4 { (y as f64, i) } else { (xx as f64, i - q4) };
                let a = p / THETA.powf(2.0 * j as f64 / half as f64);
                cs[(r * half + i) * 2] = a.cos() as f32;
                cs[(r * half + i) * 2 + 1] = a.sin() as f32;
            }
        }
        let cs = DevBuf::from_f32(gpu, &cs)?;
        let i32buf = |v: &[i32]| -> Result<DevBuf> {
            let b = DevBuf::new(gpu, v.len() * 4)?;
            b.write(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            Ok(b)
        };
        let (lo, hi) = (i32buf(&s.lo)?, i32buf(&s.hi)?);
        let h = DevBuf::f32(gpu, n * C)?;
        let qkv = DevBuf::f32(gpu, n * 3 * C)?;
        let att = DevBuf::f32(gpu, n * C)?;
        let wide = DevBuf::f32(gpu, n * 2 * FF)?;
        let act = DevBuf::f32(gpu, n * FF)?;
        for (l, b) in self.blocks.iter().enumerate() {
            nsd.rms_norm_mod(x.ptr(), Dt::F32, n, C, b.ln1.ptr(), EPS, none(), none(), none(), h.ptr(), Dt::F32)?;
            nsd.linear(h.ptr(), Dt::F32, n, C, b.qkv.ptr(), 3 * C, b.qkv_b.ptr(), qkv.ptr(), Dt::F32)?;
            nsd.rope(qkv.ptr(), Dt::F32, n, HEADS, hd, 3 * C, cs.ptr(), hd)?;
            nsd.rope(qkv.fp().wrapping_add(C).cast(), Dt::F32, n, HEADS, hd, 3 * C, cs.ptr(), hd)?;
            let (qp, kp_, vp) = (qkv.fp(), qkv.fp().wrapping_add(C), qkv.fp().wrapping_add(2 * C));
            if FULL.contains(&l) {
                nsd.attention(qp.cast(), kp_.cast(), vp.cast(), Dt::F32, n, HEADS, hd, 3 * C, att.ptr(), Dt::F32)?;
            } else {
                // SAFETY: n rows of q / k / v (stride 3 C), each attending within [lo, hi); out [n][C].
                ffi::check(unsafe { (k.seg_attn)(gpu.raw(), qp, kp_, vp, (3 * C) as i64, n as i64, HEADS as i64, hd as i64, lo.ptr().cast(), hi.ptr().cast(), att.fp()) },
                           "window attention")?;
            }
            nsd.linear(att.ptr(), Dt::F32, n, C, b.o.ptr(), C, b.o_b.ptr(), h.ptr(), Dt::F32)?;
            nsd.gate_add(x.ptr(), Dt::F32, n, C, h.ptr(), Dt::F32, none(), none())?;
            nsd.rms_norm_mod(x.ptr(), Dt::F32, n, C, b.ln2.ptr(), EPS, none(), none(), none(), h.ptr(), Dt::F32)?;
            nsd.linear(h.ptr(), Dt::F32, n, C, b.gu.ptr(), 2 * FF, b.gu_b.ptr(), wide.ptr(), Dt::F32)?;
            nsd.swiglu(wide.ptr(), Dt::F32, n, FF, act.ptr(), Dt::F32)?;
            nsd.linear(act.ptr(), Dt::F32, n, FF, b.down.ptr(), C, b.down_b.ptr(), h.ptr(), Dt::F32)?;
            nsd.gate_add(x.ptr(), Dt::F32, n, C, h.ptr(), Dt::F32, none(), none())?;
            tap(&format!("block-{l}"), &x)?;
        }
        // the merger: a unit's 4 patches are 4 rows in a row already
        nsd.rms_norm_mod(x.ptr(), Dt::F32, n, C, self.post.ptr(), EPS, none(), none(), none(), h.ptr(), Dt::F32)?;
        let m = n / 4;
        let mid = DevBuf::f32(gpu, m * 4 * C)?;
        nsd.linear(h.ptr(), Dt::F32, m, 4 * C, self.mm0.ptr(), 4 * C, self.mm0_b.ptr(), mid.ptr(), Dt::F32)?;
        nsd.gelu(mid.ptr(), Dt::F32, m * 4 * C, false)?;
        let win = DevBuf::f32(gpu, m * OUT)?;
        nsd.linear(mid.ptr(), Dt::F32, m, 4 * C, self.mm2.ptr(), OUT, self.mm2_b.ptr(), win.ptr(), Dt::F32)?;
        let back = i32buf(&s.back)?;
        let out = DevBuf::f32(gpu, m * OUT)?;
        // SAFETY: m rows of `out` values gathered back to row order.
        ffi::check(unsafe { (k.gather)(gpu.raw(), win.fp(), OUT as i64, back.ptr().cast(), m as i64, out.fp()) }, "unwindow")?;
        tap("image_tokens", &out)?;
        // the temporaries go when this returns: their work first (sycl::free does not wait for queued work)
        nsd.wait()?;
        Ok(out)
    }
}
