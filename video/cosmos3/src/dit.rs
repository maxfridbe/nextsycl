//! The Cosmos3 omni transformer (Cosmos3OmniTransformer: 36 MoT decoder layers on a Qwen3-VL-8B text backbone) as the
//! clip needs it:
//!
//! ```text
//!   understanding pathway (the prompt, causal):  x = embed(ids); per layer: rms -> to_q/k/v -> per-head rms + mRoPE ->
//!       causal GQA attention -> to_out (+x) -> rms -> SwiGLU MLP (+x).  Its keys and values (after the norm and the
//!       rotation) are all the generation pathway reads, and they never depend on the latents: they are made once a
//!       prompt (cond and uncond) and kept, so a step runs the generation pathway alone.
//!   generation pathway (vision + sound tokens, full attention over [prompt keys | own keys]): the same layer with the
//!       *_moe_gen / add_* weights; in: proj_in(patchified latents) + t_emb, audio_proj_in(sound) + modality + t_emb;
//!       out: norm_moe_gen -> proj_out (vision velocity) / audio_proj_out (sound velocity)
//! ```
//!
//! Weights: the packed file's int8 rows (cosmos3pack), dequantized on the card to half after a bfloat16 rounding (the
//! reference's `--weights int8` values). The generation pathway stays dequantized (13.9 GB); the understanding
//! pathway stays int8 (7.0 GB) and is dequantized a layer at a time when a prompt runs. Activations: the residual
//! stream float32, matrix inputs and attention half (the reference runs bfloat16 throughout).

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::safetensors::SafeTensors;

use crate::ffi::{K, M, P};
use crate::prompt;

pub const LAYERS: usize = 36;
pub const HID: usize = 4096;
pub const HEADS: usize = 32;
pub const KV: usize = 8;
pub const HD: usize = 128;
pub const FF: usize = 12288;
/// q | k | v of one row
pub const QKV: usize = HID + 2 * KV * HD;
pub const EPS: f32 = 1e-6;
/// the latent's channels, the patch (2 x 2) and a patch token's width
pub const LAT: usize = 48;
pub const PATCH_DIM: usize = 192;
pub const SOUND: usize = 64;

fn se(e: nextsycl_gguf::Error) -> Error {
    Error(e.0)
}

fn bytes_of<T>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// A matrix on the card: half [n, k] (and its float32 bias)
pub struct Mat {
    pub w: DevBuf,
    pub n: usize,
    pub k: usize,
    pub bias: Option<DevBuf>,
    /// int8 rows and their scales instead of `w`: products on the int8 matrix engine, the activations quantized a row
    /// at a time (nsd_int8_linear; NS_C3_MM=int8)
    pub q8: Option<(DevBuf, DevBuf)>,
}

/// int8 rows on the card and their scales
pub struct Mat8 {
    pub q: DevBuf,
    pub s: DevBuf,
    pub n: usize,
    pub k: usize,
}

/// One pathway of one layer: its norms and matrices (half, or int8 to dequantize)
pub struct Pw<W> {
    pub ln_in: DevBuf,
    pub ln_post: DevBuf,
    pub q_norm: DevBuf,
    pub k_norm: DevBuf,
    pub qkv: W,
    pub o: W,
    pub gu: W,
    pub down: W,
}

/// The packed file
pub struct Packed(pub SafeTensors);

impl Packed {
    pub fn open(path: &std::path::Path) -> Result<Packed> {
        Ok(Packed(SafeTensors::open(path).map_err(se)?))
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        self.0.f32(name).map_err(se)
    }

    /// int8 rows of several matrices stacked (by rows), and their scales
    pub fn rows(&self, names: &[String]) -> Result<(Vec<u8>, Vec<f32>, usize, usize)> {
        let mut q = Vec::new();
        let mut s = Vec::new();
        let mut n = 0;
        let mut k = 0;
        for name in names {
            let t = self.0.need(name).map_err(se)?;
            if t.dtype != "I8" || t.shape.len() != 2 {
                return Err(Error(format!("{name}: {} {:?}, not int8 rows (a cosmos3pack file?)", t.dtype, t.shape)));
            }
            if k != 0 && t.shape[1] as usize != k {
                return Err(Error(format!("{name}: {} columns, not {k}", t.shape[1])));
            }
            k = t.shape[1] as usize;
            n += t.shape[0] as usize;
            q.extend_from_slice(&self.0.read(t).map_err(se)?);
            s.extend(self.f32(&format!("{name}_scale"))?);
        }
        Ok((q, s, n, k))
    }
}

/// The official bfloat16 shards (beside their index): the generation pathway's matrices read exactly, as half
pub struct Shards {
    map: std::collections::BTreeMap<String, String>,
    files: std::collections::BTreeMap<String, SafeTensors>,
}

impl Shards {
    pub fn open(index: &std::path::Path) -> Result<Shards> {
        let dir = index.parent().ok_or_else(|| Error("the index's folder".into()))?;
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(index).map_err(|e| Error(format!("{}: {e}", index.display())))?)
            .map_err(|e| Error(format!("{}: {e}", index.display())))?;
        let mut map = std::collections::BTreeMap::new();
        let mut files = std::collections::BTreeMap::new();
        for (k, f) in v["weight_map"].as_object().ok_or_else(|| Error("the index has no weight_map".into()))? {
            let f = f.as_str().unwrap_or_default().to_string();
            if !files.contains_key(&f) {
                files.insert(f.clone(), SafeTensors::open(&dir.join(&f)).map_err(se)?);
            }
            map.insert(k.clone(), f);
        }
        Ok(Shards { map, files })
    }

    /// Several matrices stacked by rows, as half (bfloat16 values: exact in half within its range)
    pub fn half_rows(&self, names: &[String]) -> Result<(Vec<u16>, usize, usize)> {
        let mut out = Vec::new();
        let (mut n, mut k) = (0, 0);
        for name in names {
            let f = self.map.get(name).ok_or_else(|| Error(format!("the shards have no {name}")))?;
            let st = &self.files[f];
            let t = st.need(name).map_err(se)?;
            k = t.shape[1] as usize;
            n += t.shape[0] as usize;
            out.extend(st.f32(name).map_err(se)?.iter().map(|v| f32_to_f16(*v)));
        }
        Ok((out, n, k))
    }
}

/// The generation pathway's ends and the shared parts
pub struct Heads {
    pub proj_in: Mat,
    pub proj_out: Mat,
    pub a_in: Mat,
    pub a_out: Mat,
    pub norm_gen: DevBuf,
}

/// The time embedding (Timesteps(256, flip_sin_to_cos) -> linear -> SiLU -> linear, float32 on the host) and the
/// token embedding's int8 rows (read per prompt)
pub struct Host {
    t1: Vec<f32>,
    t1b: Vec<f32>,
    t2: Vec<f32>,
    t2b: Vec<f32>,
    pub audio_mod: Vec<f32>,
    embed: (u64, u64),
    embed_scale: Vec<f32>,
    file: Arc<Packed>,
}

impl Host {
    /// t_emb of a timestep (the model's integer timestep x 0.001), rounded to bfloat16 as the pipeline casts it
    pub fn temb(&self, timestep: i64) -> Vec<f32> {
        let t = timestep as f32 * 0.001f32;
        let mut e = vec![0f32; 256];
        for i in 0..128 {
            let f = (-(10000f32.ln()) * i as f32 / 128.0).exp();
            let a = t * f;
            e[i] = a.cos();
            e[128 + i] = a.sin();
        }
        let mut h = vec![0f32; HID];
        for (o, hv) in h.iter_mut().enumerate() {
            let mut s = self.t1b[o] as f64;
            for (i, ev) in e.iter().enumerate() {
                s += self.t1[o * 256 + i] as f64 * *ev as f64;
            }
            let s = s as f32;
            *hv = s / (1.0 + (-s).exp());
        }
        (0..HID).map(|o| {
            let mut s = self.t2b[o] as f64;
            let row = &self.t2[o * HID..][..HID];
            for (w, x) in row.iter().zip(&h) {
                s += *w as f64 * *x as f64;
            }
            prompt::bf16(s as f32)
        }).collect()
    }

    /// The prompt's rows of the token embedding: [n, 4096] float32 (the int8 rows' bfloat16 values)
    pub fn embed(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let (off, rows) = self.embed;
        let mut out = vec![0f32; ids.len() * HID];
        let mut row = vec![0u8; HID];
        let t = self.file.0.need("embed_tokens.weight").map_err(se)?;
        for (r, id) in ids.iter().enumerate() {
            if *id as u64 >= rows {
                return Err(Error(format!("token {id} past the embedding's {rows} rows")));
            }
            self.file.0.read_into(t, *id as u64 * HID as u64, &mut row).map_err(se)?;
            let s = self.embed_scale[*id as usize];
            for (o, q) in out[r * HID..][..HID].iter_mut().zip(&row) {
                *o = prompt::bf16(*q as i8 as f32 * s);
            }
        }
        let _ = off;
        Ok(out)
    }
}

/// A prompt's keys and values, every layer: half [LAYERS][n][KV x HD] each
pub struct UndCache {
    pub k: DevBuf,
    pub v: DevBuf,
    pub n: usize,
}

/// The transformer on one card
pub struct Dit {
    pub nsd: Nsd,
    pub k: K,
    pub gen: Vec<Pw<Mat>>,
    pub und: Vec<Pw<Mat8>>,
    pub heads: Heads,
    pub bytes: u64,
    /// the int8 rows' products weight-only (the silo's: half activations) rather than int8 x int8
    pub w8: bool,
}

fn half_of(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| f32_to_f16(*x)).collect()
}

/// IEEE half from float32, rounded to nearest even
pub fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let r = if rem > mid || (rem == mid && half & 1 == 1) { half + 1 } else { half };
        return sign | r as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

impl Dit {
    /// The transformer from the packed file onto `gpu`: the generation pathway dequantized, the understanding int8
    /// `shards`: the generation pathway from the official bfloat16 shards (exact) instead of the packed int8 rows
    /// `int8_mm`: the generation pathway's products in int8 (its packed rows kept, no half copy)
    pub fn load(file: &Arc<Packed>, shards: Option<&Shards>, int8_mm: bool, gpu: &Arc<Gpu>, log: &mut dyn FnMut(String)) -> Result<(Dit, Host)> {
        let t0 = std::time::Instant::now();
        let nsd = Nsd::new(gpu)?;
        let k = K::new(gpu)?;
        let f = &file;
        let mut bytes = 0u64;
        let f32buf = |name: &str| -> Result<DevBuf> { DevBuf::from_f32(gpu, &f.f32(name)?) };
        let mat8 = |names: &[String]| -> Result<Mat8> {
            let (q, s, n, kk) = f.rows(names)?;
            let qb = DevBuf::new(gpu, q.len())?;
            qb.write(0, &q)?;
            Ok(Mat8 { q: qb, s: DevBuf::from_f32(gpu, &s)?, n, k: kk })
        };
        let mut gen = Vec::with_capacity(LAYERS);
        let mut und = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let p = |s: &str| format!("layers.{l}.{s}");
            // the generation pathway: int8 up, half kept
            let deq = |m: Mat8| -> Result<Mat> {
                let w = DevBuf::new(gpu, m.n * m.k * 2)?;
                k.i8_rows_half(m.q.ptr(), m.s.ptr(), m.n, m.k, w.ptr())?;
                gpu.sync()?;
                Ok(Mat { w, n: m.n, k: m.k, bias: None, q8: None })
            };
            let gm = |names: &[String]| -> Result<Mat> {
                if int8_mm {
                    let m = mat8(names)?;
                    return Ok(Mat { w: DevBuf::new(gpu, 2)?, n: m.n, k: m.k, bias: None, q8: Some((m.q, m.s)) });
                }
                match shards {
                    Some(sh) => {
                        let (h, n, kk) = sh.half_rows(names)?;
                        let w = DevBuf::new(gpu, h.len() * 2)?;
                        w.write(0, bytes_of(&h))?;
                        Ok(Mat { w, n, k: kk, bias: None, q8: None })
                    }
                    None => deq(mat8(names)?),
                }
            };
            let g = Pw {
                ln_in: f32buf(&p("input_layernorm_moe_gen.weight"))?,
                ln_post: f32buf(&p("post_attention_layernorm_moe_gen.weight"))?,
                q_norm: f32buf(&p("self_attn.norm_added_q.weight"))?,
                k_norm: f32buf(&p("self_attn.norm_added_k.weight"))?,
                qkv: gm(&[p("self_attn.add_q_proj.weight"), p("self_attn.add_k_proj.weight"), p("self_attn.add_v_proj.weight")])?,
                o: gm(&[p("self_attn.to_add_out.weight")])?,
                gu: gm(&[p("mlp_moe_gen.gate_proj.weight"), p("mlp_moe_gen.up_proj.weight")])?,
                down: gm(&[p("mlp_moe_gen.down_proj.weight")])?,
            };
            bytes += ((g.qkv.n * g.qkv.k + g.o.n * g.o.k + g.gu.n * g.gu.k + g.down.n * g.down.k) * 2) as u64;
            let u = Pw {
                ln_in: f32buf(&p("input_layernorm.weight"))?,
                ln_post: f32buf(&p("post_attention_layernorm.weight"))?,
                q_norm: f32buf(&p("self_attn.norm_q.weight"))?,
                k_norm: f32buf(&p("self_attn.norm_k.weight"))?,
                qkv: mat8(&[p("self_attn.to_q.weight"), p("self_attn.to_k.weight"), p("self_attn.to_v.weight")])?,
                o: mat8(&[p("self_attn.to_out.weight")])?,
                gu: mat8(&[p("mlp.gate_proj.weight"), p("mlp.up_proj.weight")])?,
                down: mat8(&[p("mlp.down_proj.weight")])?,
            };
            bytes += (u.qkv.n * u.qkv.k + u.o.n * u.o.k + u.gu.n * u.gu.k + u.down.n * u.down.k) as u64;
            gen.push(g);
            und.push(u);
        }
        let mat16 = |w: &str, b: &str| -> Result<Mat> {
            let t = f.0.need(w).map_err(se)?;
            let (n, kk) = (t.shape[0] as usize, t.shape[1] as usize);
            let wb = DevBuf::new(gpu, n * kk * 2)?;
            wb.write(0, bytes_of(&half_of(&f.f32(w)?)))?;
            Ok(Mat { w: wb, n, k: kk, bias: Some(f32buf(b)?), q8: None })
        };
        let heads = Heads {
            proj_in: mat16("proj_in.weight", "proj_in.bias")?,
            proj_out: mat16("proj_out.weight", "proj_out.bias")?,
            a_in: mat16("audio_proj_in.weight", "audio_proj_in.bias")?,
            a_out: mat16("audio_proj_out.weight", "audio_proj_out.bias")?,
            norm_gen: f32buf("norm_moe_gen.weight")?,
        };
        let et = f.0.need("embed_tokens.weight").map_err(se)?;
        let host = Host {
            t1: f.f32("time_embedder.linear_1.weight")?,
            t1b: f.f32("time_embedder.linear_1.bias")?,
            t2: f.f32("time_embedder.linear_2.weight")?,
            t2b: f.f32("time_embedder.linear_2.bias")?,
            audio_mod: f.f32("audio_modality_embed")?,
            embed: (et.offset, et.shape[0]),
            embed_scale: f.f32("embed_tokens.weight_scale")?,
            file: file.clone(),
        };
        gpu.sync()?;
        log(format!("cosmos3 dit: {LAYERS} layers on {} - generation pathway {:.1} GiB half, understanding int8 - {:.1} GiB in {:.1} s", gpu.name,
                    LAYERS as f64 * 193.0e6 * 2.0 / (1u64 << 30) as f64, bytes as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64()));
        Ok((Dit { nsd, k, gen, und, heads, bytes, w8: false }, host))
    }

    fn lin(&self, x: P, m: usize, w: &Mat, out: M, out_dt: Dt) -> Result<()> {
        let bias = w.bias.as_ref().map_or(none(), |b| b.ptr() as P);
        if let Some((q, sc)) = &w.q8 {
            if self.w8 {
                return self.k.linear_w8(x, m, w.k, q.ptr(), sc.ptr(), w.n, out, out_dt == Dt::F32);
            }
            return self.nsd.int8_linear(x, Dt::F16, m, w.k, q.ptr(), w.n, sc.ptr(), w.n, bias, out, out_dt, 0);
        }
        self.nsd.linear(x, Dt::F16, m, w.k, w.w.ptr(), w.n, bias, out, out_dt)
    }

    /// One layer of either pathway on `m` rows of x (float32 [m, HID], updated in place). `kv`: the joint attention's
    /// keys / values of the prompt rows before these (generation), or None (understanding: causal over its own rows,
    /// its keys and values copied out to `store`)
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, p: &Pw<Mat>, x: &DevBuf, m: usize, cs: &DevBuf, s: &Scratch, und_kv: Option<(&UndCache, usize)>, store: Option<(&UndCache, usize)>,
             mlp: bool) -> Result<()> {
        let n = &self.nsd;
        n.rms_norm_mod(x.ptr(), Dt::F32, m, HID, p.ln_in.ptr(), EPS, none(), none(), none(), s.h.ptr(), Dt::F16)?;
        self.lin(s.h.ptr(), m, &p.qkv, s.qkv.ptr(), Dt::F16)?;
        n.rms_rope(s.qkv.ptr(), Dt::F16, m, HEADS, HD, QKV, p.q_norm.ptr(), EPS, cs.ptr(), HD)?;
        // SAFETY: inside qkv (m rows of QKV halves).
        let kp = unsafe { s.qkv.ptr().cast::<u16>().add(HID) } as M;
        let vp = unsafe { s.qkv.ptr().cast::<u16>().add(HID + KV * HD) } as M;
        n.rms_rope(kp, Dt::F16, m, KV, HD, QKV, p.k_norm.ptr(), EPS, cs.ptr(), HD)?;
        if let Some((c, l)) = store {
            let at = l * c.n * KV * HD * 2;
            c.k.copy_2d(at, KV * HD * 2, &s.qkv, HID * 2, QKV * 2, KV * HD * 2, m)?;
            c.v.copy_2d(at, KV * HD * 2, &s.qkv, (HID + KV * HD) * 2, QKV * 2, KV * HD * 2, m)?;
        }
        match und_kv {
            None => self.k.attn_causal(s.qkv.ptr(), QKV, kp, vp, QKV, m, HEADS, KV, s.att.ptr(), HID)?,
            Some((c, l)) => {
                // [prompt keys | own keys] spread to the 32 query heads
                let nu = c.n;
                // SAFETY: layer l's block of the caches.
                let (ck, cv) = unsafe { (c.k.ptr().cast::<u16>().add(l * nu * KV * HD), c.v.ptr().cast::<u16>().add(l * nu * KV * HD)) };
                self.k.kv_expand(ck as P, KV * HD, nu, KV, HEADS / KV, HD, s.jk.ptr(), HID)?;
                self.k.kv_expand(cv as P, KV * HD, nu, KV, HEADS / KV, HD, s.jv.ptr(), HID)?;
                // SAFETY: rows nu.. of the joint buffers.
                let (jk, jv) = unsafe { (s.jk.ptr().cast::<u16>().add(nu * HID), s.jv.ptr().cast::<u16>().add(nu * HID)) };
                self.k.kv_expand(kp, QKV, m, KV, HEADS / KV, HD, jk as M, HID)?;
                self.k.kv_expand(vp, QKV, m, KV, HEADS / KV, HD, jv as M, HID)?;
                n.attention_qk(s.qkv.ptr(), m, QKV, s.jk.ptr(), s.jv.ptr(), nu + m, HID, Dt::F16, HEADS, HD, s.att.ptr(), Dt::F16)?;
            }
        }
        self.lin(s.att.ptr(), m, &p.o, s.f.ptr(), Dt::F32)?;
        self.k.add_f32(x.ptr(), s.f.ptr(), m * HID)?;
        if !mlp {
            return Ok(());
        }
        n.rms_norm_mod(x.ptr(), Dt::F32, m, HID, p.ln_post.ptr(), EPS, none(), none(), none(), s.h.ptr(), Dt::F16)?;
        self.lin(s.h.ptr(), m, &p.gu, s.gu.ptr(), Dt::F16)?;
        n.swiglu(s.gu.ptr(), Dt::F16, m, FF, s.act.ptr(), Dt::F16)?;
        self.lin(s.act.ptr(), m, &p.down, s.f.ptr(), Dt::F32)?;
        self.k.add_f32(x.ptr(), s.f.ptr(), m * HID)
    }

    /// The understanding pathway over a prompt's ids: its keys and values, every layer
    pub fn understand(&self, host: &Host, ids: &[u32]) -> Result<UndCache> {
        let gpu = &self.nsd.gpu;
        let m = ids.len();
        let x = DevBuf::from_f32(gpu, &host.embed(ids)?)?;
        let pos = prompt::positions(m, (0, 0, 0), 24.0, 0);
        let cs = DevBuf::from_f32(gpu, &prompt::rope(&pos, 0, m))?;
        let s = Scratch::new(gpu, m, 0, false)?;
        let c = UndCache { k: DevBuf::new(gpu, LAYERS * m * KV * HD * 2)?, v: DevBuf::new(gpu, LAYERS * m * KV * HD * 2)?, n: m };
        // one layer's matrices dequantized at a time
        let w = Pw {
            ln_in: DevBuf::new(gpu, 4)?,
            ln_post: DevBuf::new(gpu, 4)?,
            q_norm: DevBuf::new(gpu, 4)?,
            k_norm: DevBuf::new(gpu, 4)?,
            qkv: Mat { w: DevBuf::new(gpu, QKV * HID * 2)?, n: QKV, k: HID, bias: None, q8: None },
            o: Mat { w: DevBuf::new(gpu, HID * HID * 2)?, n: HID, k: HID, bias: None, q8: None },
            gu: Mat { w: DevBuf::new(gpu, 2 * FF * HID * 2)?, n: 2 * FF, k: HID, bias: None, q8: None },
            down: Mat { w: DevBuf::new(gpu, HID * FF * 2)?, n: HID, k: FF, bias: None, q8: None },
        };
        for (l, u) in self.und.iter().enumerate() {
            let last = l + 1 == LAYERS;
            for (src, dst) in [(&u.qkv, &w.qkv), (&u.o, &w.o), (&u.gu, &w.gu), (&u.down, &w.down)] {
                if last && (std::ptr::eq(src, &u.gu) || std::ptr::eq(src, &u.down)) {
                    continue;
                }
                self.k.i8_rows_half(src.q.ptr(), src.s.ptr(), src.n, src.k, dst.w.ptr())?;
            }
            let p = Pw { ln_in: u.ln_in.view(0, u.ln_in.len)?, ln_post: u.ln_post.view(0, u.ln_post.len)?, q_norm: u.q_norm.view(0, u.q_norm.len)?,
                           k_norm: u.k_norm.view(0, u.k_norm.len)?, qkv: w.qkv.alias()?, o: w.o.alias()?, gu: w.gu.alias()?, down: w.down.alias()? };
            // the last layer's MLP feeds nothing the generation pathway reads
            self.layer(&p, &x, m, &cs, &s, None, Some((&c, l)), !last)?;
        }
        gpu.sync()?;
        Ok(c)
    }

    /// The generation pathway's velocity: vision tokens [nv, 192] (patchified latents, bfloat16 values) and sound
    /// tokens [ns, 64], their rotary table [nv + ns, 64, 2], the timestep's embedding; out: vision [nv, 192] and sound
    /// [ns, 64] float32
    #[allow(clippy::too_many_arguments)]
    /// `noisy`: the vision rows that take the timestep (the frames being made: [start, end) ranges; held frames -
    /// an image or video's - take none, as the pipeline's _apply_timestep_embeds_to_noisy_tokens)
    /// `step`: step caching's layers (a, b) and what this step does (Scratch::new with `cache` holds its buffers)
    #[allow(clippy::too_many_arguments)]
    pub fn velocity(&self, host: &Host, c: &UndCache, vis: &[f32], nv: usize, noisy: &[(usize, usize)], snd: &[f32], ns: usize, cs: &DevBuf,
                    temb: &[f32], scratch: &Scratch, step: Option<(usize, usize, StepCache)>) -> Result<(Vec<f32>, Vec<f32>)> {
        let gpu = &self.nsd.gpu;
        let m = nv + ns;
        let x = DevBuf::new(gpu, m * HID * 4)?;
        // the vision rows: proj_in + t_emb; the sound rows: audio_proj_in + modality + t_emb
        let tin = DevBuf::new(gpu, (nv * PATCH_DIM).max(ns * SOUND) * 2)?;
        tin.write(0, bytes_of(&half_of(vis)))?;
        self.lin(tin.ptr(), nv, &self.heads.proj_in, x.ptr(), Dt::F32)?;
        let te = DevBuf::from_f32(gpu, temb)?;
        for &(a, b) in noisy {
            // SAFETY: rows a..b of x (b <= nv).
            let xr = unsafe { x.ptr().cast::<f32>().add(a * HID) } as M;
            self.k.add_row(xr, b.min(nv) - a, HID, te.ptr())?;
        }
        if ns > 0 {
            gpu.sync()?;
            tin.write(0, bytes_of(&half_of(snd)))?;
            // SAFETY: rows nv.. of x.
            let xs = unsafe { x.ptr().cast::<f32>().add(nv * HID) } as M;
            self.lin(tin.ptr(), ns, &self.heads.a_in, xs, Dt::F32)?;
            let am: Vec<f32> = host.audio_mod.iter().zip(temb).map(|(a, b)| a + b).collect();
            let amb = DevBuf::from_f32(gpu, &am)?;
            self.k.add_row(xs, ns, HID, amb.ptr())?;
            gpu.sync()?;
        }
        let n = &self.nsd;
        let bytes = m * HID * 4;
        let mut l = 0;
        while l < LAYERS {
            // step caching (DeepCache over the layer stack): a full step keeps the middle layers' change of the
            // residual stream, a cached step adds it back instead of running them
            if let (Some((xa, d)), Some((a, b, mode))) = (scratch.cache.as_ref(), step) {
                if l == a && mode == StepCache::Reuse {
                    self.k.add_f32(x.ptr(), d.ptr(), m * HID)?;
                    l = b;
                    continue;
                }
                if l == a && mode == StepCache::Store {
                    xa.copy_within(0, &x, 0, bytes)?;
                }
                if l == b && mode == StepCache::Store {
                    d.copy_within(0, &x, 0, bytes)?;
                    n.scale(xa.ptr(), m * HID, -1.0)?;
                    self.k.add_f32(d.ptr(), xa.ptr(), m * HID)?;
                }
            }
            self.layer(&self.gen[l], &x, m, cs, scratch, Some((c, l)), None, true)?;
            l += 1;
        }
        n.rms_norm_mod(x.ptr(), Dt::F32, m, HID, self.heads.norm_gen.ptr(), EPS, none(), none(), none(), scratch.h.ptr(), Dt::F16)?;
        let ov = DevBuf::new(gpu, nv * PATCH_DIM * 4)?;
        self.lin(scratch.h.ptr(), nv, &self.heads.proj_out, ov.ptr(), Dt::F32)?;
        let mut sv = Vec::new();
        if ns > 0 {
            let os = DevBuf::new(gpu, ns * SOUND * 4)?;
            // SAFETY: rows nv.. of h.
            let hs = unsafe { scratch.h.ptr().cast::<u16>().add(nv * HID) } as P;
            self.lin(hs, ns, &self.heads.a_out, os.ptr(), Dt::F32)?;
            sv = os.to_f32()?;
        }
        let vv = ov.to_f32()?;
        Ok((vv, sv))
    }
}

impl Mat {
    /// The same matrix through a second handle (the buffer is not owned twice: a view)
    fn alias(&self) -> Result<Mat> {
        Ok(Mat { w: self.w.view(0, self.w.len)?, n: self.n, k: self.k, bias: None, q8: None })
    }
}

/// What a step does with step caching
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepCache {
    /// runs every layer and keeps the middle layers' change
    Store,
    /// adds the kept change instead of running the middle layers
    Reuse,
}

/// One pass's activations
pub struct Scratch {
    /// step caching's two float32 [m, HID] buffers (the stream before the middle layers, their change)
    pub cache: Option<(DevBuf, DevBuf)>,
    pub h: DevBuf,
    pub qkv: DevBuf,
    pub att: DevBuf,
    pub f: DevBuf,
    pub gu: DevBuf,
    pub act: DevBuf,
    pub jk: DevBuf,
    pub jv: DevBuf,
}

impl Scratch {
    /// For m rows (and joint keys of nu + m rows when nu > 0)
    pub fn new(gpu: &Arc<Gpu>, m: usize, nu: usize, cache: bool) -> Result<Scratch> {
        let j = if nu > 0 { (nu + m) * HID * 2 } else { 2 };
        Ok(Scratch {
            cache: if cache { Some((DevBuf::new(gpu, m * HID * 4)?, DevBuf::new(gpu, m * HID * 4)?)) } else { None },
            h: DevBuf::new(gpu, m * HID * 2)?,
            qkv: DevBuf::new(gpu, m * QKV * 2)?,
            att: DevBuf::new(gpu, m * HID * 2)?,
            f: DevBuf::new(gpu, m * HID * 4)?,
            gu: DevBuf::new(gpu, m * 2 * FF * 2)?,
            act: DevBuf::new(gpu, m * FF * 2)?,
            jk: DevBuf::new(gpu, j)?,
            jv: DevBuf::new(gpu, j)?,
        })
    }
}
