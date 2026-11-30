//! TA-TiTok's text-aware decoder, Jeveration's 512-px fine-tune (`decoder512.pt`, its "ema_plain" dict): 128 code
//! vectors and the CLIP text's 77 states -> RGB 512 x 512. A ViT-L (24 layers of 1024, 16 heads, exact GELU,
//! nn.MultiheadAttention) over [class, 32 x 32 mask tokens, 128 latents, 77 text] = 1,230 rows, float32 on the card.
//!
//! ```text
//!   x = [class + pos[0]; mask + pos[1..]; decoder_embed(z) + latent_pos; text_guidance_proj(text) + text_pos]
//!   ln_pre, 24 x: x += out_proj(attention(ln_1(x)));  x += c_proj(gelu(c_fc(ln_2(x))))
//!   the mask tokens' rows, ln_post -> ffn (1 x 1 to 16 x 16 x 3) -> pixels (einops) -> conv_out 3 x 3 -> clamp -> bytes
//! ```

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{Dt, Nsd};

use crate::ffi::{self, check};
use crate::weights::{Lin, Src, Up};

const WIDTH: usize = 1024;
const HEADS: usize = 16;
const PATCH: usize = 16;
pub const GRID: usize = 32;
pub const SIZE: usize = GRID * PATCH;
const TEXT: usize = 77;
const EPS: f32 = 1e-5;

struct Block {
    ln1w: DevBuf,
    ln1b: DevBuf,
    qkv: Lin,
    out: Lin,
    ln2w: DevBuf,
    ln2b: DevBuf,
    fc: Lin,
    proj: Lin,
}

pub struct Decoder {
    /// the class and mask rows with their positions, [1 + 32 x 32, 1024] (they do not change)
    head_rows: DevBuf,
    embed: Lin,
    latent_pos: DevBuf,
    text_proj: Lin,
    text_pos: DevBuf,
    ln_pre: (DevBuf, DevBuf),
    blocks: Vec<Block>,
    ln_post: (DevBuf, DevBuf),
    ffn: Lin,
    conv_w: DevBuf,
    conv_b: DevBuf,
    pub codes: usize,
    pub bytes: usize,
    /// the 24 blocks' products and attention in bfloat16 (the default), else float32 throughout (NS_JV_DECODER=f32)
    pub bf16: bool,
}

impl Decoder {
    pub fn load(s: &Src, gpu: &Arc<Gpu>, bf16: bool) -> Result<Decoder> {
        let mut up = Up { gpu, bytes: 0 };
        let g2 = GRID * GRID;
        let cls = s.f32_n("class_embedding", WIDTH)?;
        let pos = s.f32_n("positional_embedding", (g2 + 1) * WIDTH)?;
        let mask = s.f32_n("mask_token", WIDTH)?;
        let mut head = Vec::with_capacity((g2 + 1) * WIDTH);
        for r in 0..=g2 {
            let base = if r == 0 { &cls } else { &mask };
            head.extend((0..WIDTH).map(|c| base[c] + pos[r * WIDTH + c]));
        }
        let head_rows = up.buf(&head)?;
        let lp = s.shape("latent_token_positional_embedding")?;
        let codes = lp[0];
        let mut blocks = Vec::new();
        while s.has(&format!("transformer.{}.ln_1.weight", blocks.len())) {
            let p = format!("transformer.{}.", blocks.len());
            blocks.push(Block {
                ln1w: up.vec(s, &format!("{p}ln_1.weight"))?,
                ln1b: up.vec(s, &format!("{p}ln_1.bias"))?,
                qkv: up.lin_of(&s.f32(&format!("{p}attn.in_proj_weight"))?, Some(&s.f32(&format!("{p}attn.in_proj_bias"))?), 3 * WIDTH, WIDTH)?,
                out: up.lin(s, &format!("{p}attn.out_proj"))?,
                ln2w: up.vec(s, &format!("{p}ln_2.weight"))?,
                ln2b: up.vec(s, &format!("{p}ln_2.bias"))?,
                fc: up.lin(s, &format!("{p}mlp.c_fc"))?,
                proj: up.lin(s, &format!("{p}mlp.c_proj"))?,
            });
        }
        if blocks.len() != 24 {
            return Err(Error(format!("the decoder: {} layers (TA-TiTok's large decoder has 24)", blocks.len())));
        }
        if bf16 {
            for b in &mut blocks {
                for l in [&mut b.qkv, &mut b.out, &mut b.fc, &mut b.proj] {
                    up.bytes -= l.n * l.k * 2;
                    l.to_bf16(gpu)?;
                }
            }
        }
        let ffn = up.lin(s, "ffn.0")?;
        if ffn.n != PATCH * PATCH * 3 || s.shape("conv_out.weight")? != [3, 3, 3, 3] {
            return Err(Error(format!("the decoder's pixel end: {} channels (RGB patches of 16 x 16 want 768)", ffn.n)));
        }
        Ok(Decoder {
            head_rows,
            embed: up.lin(s, "decoder_embed")?,
            latent_pos: up.vec(s, "latent_token_positional_embedding")?,
            text_proj: up.lin(s, "text_guidance_proj")?,
            text_pos: up.vec(s, "text_guidance_positional_embedding")?,
            ln_pre: (up.vec(s, "ln_pre.weight")?, up.vec(s, "ln_pre.bias")?),
            blocks,
            ln_post: (up.vec(s, "ln_post.weight")?, up.vec(s, "ln_post.bias")?),
            ffn,
            conv_w: up.vec(s, "conv_out.weight")?,
            conv_b: up.vec(s, "conv_out.bias")?,
            codes,
            bytes: up.bytes,
            bf16,
        })
    }

    /// z [codes, 64] (the codebook's rows of the sampled codes, host) and the text's states [77, 768] (card) -> RGB
    /// bytes [512, 512, 3]
    pub fn decode(&self, nsd: &Nsd, z: &[f32], text: &DevBuf) -> Result<Vec<u8>> {
        self.decode_ex(nsd, z, text, false).map(|r| r.0)
    }

    /// `decode`, and the picture before the clamp (float32 [512, 512, 3]) when `raw`
    pub fn decode_ex(&self, nsd: &Nsd, z: &[f32], text: &DevBuf, raw: bool) -> Result<(Vec<u8>, Vec<f32>)> {
        let gpu = &nsd.gpu;
        let k = ffi::api()?;
        let g2 = GRID * GRID;
        let n = 1 + g2 + self.codes + TEXT;
        let row = WIDTH * 4;
        let p = |b: &DevBuf| b.ptr() as *const std::ffi::c_void;
        let add = |x: &DevBuf, y: &DevBuf, len: usize| -> Result<()> {
            // SAFETY: both hold len floats.
            check(unsafe { (k.add)(gpu.raw(), x.fp(), y.fp(), len as i64) }, "decoder add")
        };
        let x = DevBuf::f32(gpu, n * WIDTH)?;
        x.copy_within(0, &self.head_rows, 0, (1 + g2) * row)?;
        let zb = DevBuf::from_f32(gpu, z)?;
        let lat = x.view((1 + g2) * row, self.codes * row)?;
        self.embed.run(nsd, p(&zb), self.codes, &lat)?;
        add(&lat, &self.latent_pos, self.codes * WIDTH)?;
        let tg = x.view((1 + g2 + self.codes) * row, TEXT * row)?;
        self.text_proj.run(nsd, p(text), TEXT, &tg)?;
        add(&tg, &self.text_pos, TEXT * WIDTH)?;
        let h = DevBuf::f32(gpu, n * WIDTH)?;
        nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, p(&self.ln_pre.0), p(&self.ln_pre.1), EPS, h.ptr(), Dt::F32)?;
        // (x is the normed rows from here: ln_pre's output is the residual stream)
        x.copy_within(0, &h, 0, n * row)?;
        let qkv = DevBuf::f32(gpu, n * 3 * WIDTH)?;
        let att = DevBuf::f32(gpu, n * WIDTH)?;
        let tmp = DevBuf::f32(gpu, n * WIDTH)?;
        let mid = DevBuf::f32(gpu, n * 4 * WIDTH)?;
        let d = WIDTH / HEADS;
        if self.bf16 {
            // the blocks' products and attention in bfloat16 on XMX (float32's are compute-bound: 0.75 TFLOP a picture), the
            // residual stream and the norms in float32
            let hb = DevBuf::new(gpu, n * WIDTH * 2)?;
            let qkvb = DevBuf::new(gpu, n * 3 * WIDTH * 2)?;
            let attb = DevBuf::new(gpu, n * WIDTH * 2)?;
            let midb = DevBuf::new(gpu, n * 4 * WIDTH * 2)?;
            for b in &self.blocks {
                nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, p(&b.ln1w), p(&b.ln1b), EPS, hb.ptr(), Dt::BF16)?;
                b.qkv.run_dt(nsd, p(&hb), Dt::BF16, n, &qkvb, Dt::BF16)?;
                let q = qkvb.ptr().cast::<u16>();
                nsd.attention(q.cast(), q.wrapping_add(WIDTH).cast(), q.wrapping_add(2 * WIDTH).cast(), Dt::BF16, n, HEADS, d, 3 * WIDTH, attb.ptr(), Dt::BF16)?;
                b.out.run_dt(nsd, p(&attb), Dt::BF16, n, &tmp, Dt::F32)?;
                add(&x, &tmp, n * WIDTH)?;
                nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, p(&b.ln2w), p(&b.ln2b), EPS, hb.ptr(), Dt::BF16)?;
                b.fc.run_dt(nsd, p(&hb), Dt::BF16, n, &midb, Dt::BF16)?;
                nsd.gelu(midb.ptr(), Dt::BF16, n * 4 * WIDTH, false)?;
                b.proj.run_dt(nsd, p(&midb), Dt::BF16, n, &tmp, Dt::F32)?;
                add(&x, &tmp, n * WIDTH)?;
            }
        }
        for b in self.blocks.iter().filter(|_| !self.bf16) {
            nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, p(&b.ln1w), p(&b.ln1b), EPS, h.ptr(), Dt::F32)?;
            b.qkv.run(nsd, p(&h), n, &qkv)?;
            let q = qkv.fp();
            nsd.attention(q.cast(), q.wrapping_add(WIDTH).cast(), q.wrapping_add(2 * WIDTH).cast(), Dt::F32, n, HEADS, d, 3 * WIDTH, att.ptr(), Dt::F32)?;
            b.out.run(nsd, p(&att), n, &tmp)?;
            add(&x, &tmp, n * WIDTH)?;
            nsd.layer_norm(p(&x), Dt::F32, n, WIDTH, p(&b.ln2w), p(&b.ln2b), EPS, h.ptr(), Dt::F32)?;
            b.fc.run(nsd, p(&h), n, &mid)?;
            nsd.gelu(mid.ptr(), Dt::F32, n * 4 * WIDTH, false)?;
            b.proj.run(nsd, p(&mid), n, &tmp)?;
            add(&x, &tmp, n * WIDTH)?;
        }
        // the mask tokens' rows (the class row dropped), ln_post, the 1 x 1 to patches' pixels
        let img = x.view(row, g2 * row)?;
        nsd.layer_norm(p(&img), Dt::F32, g2, WIDTH, p(&self.ln_post.0), p(&self.ln_post.1), EPS, h.ptr(), Dt::F32)?;
        let lin = DevBuf::f32(gpu, g2 * self.ffn.n)?;
        self.ffn.run(nsd, p(&h), g2, &lin)?;
        let out = DevBuf::new(gpu, SIZE * SIZE * 3)?;
        let rawf = if raw { Some(DevBuf::f32(gpu, SIZE * SIZE * 3)?) } else { None };
        // SAFETY: lin [g2, 768], the 3 x 3 x 3 x 3 weight and its bias, out SIZE x SIZE x 3 bytes (and as many floats).
        check(unsafe { (k.unpatch_conv)(gpu.raw(), lin.fp(), GRID as i64, PATCH as i64, self.conv_w.fp(), self.conv_b.fp(), out.ptr().cast(), rawf.as_ref().map_or(std::ptr::null_mut(), |b| b.fp())) }, "pixels")?;
        let mut rgb = vec![0u8; SIZE * SIZE * 3];
        out.read(0, &mut rgb)?;
        Ok((rgb, match rawf { Some(b) => b.to_f32()?, None => Vec::new() }))
    }
}
