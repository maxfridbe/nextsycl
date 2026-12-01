//! The decoder (modeling_deepseekv2.py, `mha_eager`: SlidingWindowLlamaAttention), from the language GGUF
//! (`deepseek2-ocr`): 12 layers of 1280 - attention of 10 heads of 128 with rotary positions over the whole head (NEOX
//! pairs, base 10000), then layer 0 a SwiGLU of 6848, layers 1..11 a mixture of 64 experts of 896 (softmax gate, top 6,
//! weights not renormalized) beside 2 shared experts (one SwiGLU of 1792). RMS norms (eps 1e-6). Weights are expanded
//! to half once at load (oneDNN's half linears); the residual stream, the caches and the attention are float32.
//!
//! Unlimited-OCR's cache keeps the whole prompt (pictures and text) and, of what is written, only the last 128 tokens:
//! a ring the reference keeps the same way (`_ring_window`: generated token g at slot prompt + g % 128), so a page of any
//! length is read in fixed memory. Rotary positions keep counting. Unlimited-SVG's attends to everything (transformers'
//! LlamaAttention, a whole cache): `Cache::ring` None, the cache sized for the prompt and the most it may write.

use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use nextsycl_diffusion::kernels::{none, Dt, Nsd};
use nextsycl_gguf::GType;

use crate::ffi;
use crate::src::Weights;

pub const RING: usize = 128;
const THETA: f64 = 10000.0;

pub struct Geometry {
    pub layers: usize,
    pub n_embd: usize,
    pub heads: usize,
    pub head: usize,
    pub n_ff: usize,
    pub experts: usize,
    pub used: usize,
    pub n_ff_exp: usize,
    pub shared: usize,
    pub dense: usize,
    pub vocab: usize,
    pub eps: f32,
}

enum Ffn {
    /// gate | up stacked [2 n_ff][n_embd], down [n_embd][n_ff] (half)
    Dense { gu: DevBuf, down: DevBuf },
    Moe {
        /// the gate's scores [experts][n_embd] (float32)
        router: DevBuf,
        /// each expert's gate | up [experts][2 n_ff_exp][n_embd], down [experts][n_embd][n_ff_exp] (half)
        gu: DevBuf,
        down: DevBuf,
        sgu: DevBuf,
        sdown: DevBuf,
    },
}

struct Layer {
    attn_norm: DevBuf,
    ffn_norm: DevBuf,
    /// q | k | v stacked [3 n_embd][n_embd], o [n_embd][n_embd] (half)
    qkv: DevBuf,
    o: DevBuf,
    ffn: Ffn,
}

pub struct Decoder {
    gpu: Arc<Gpu>,
    pub g: Geometry,
    /// the token embedding's stored blocks (rows expanded as they are needed)
    embd: DevBuf,
    embd_ty: GType,
    layers: Vec<Layer>,
    out_norm: DevBuf,
    head: DevBuf,
    pub loaded_bytes: u64,
    /// the silo's writing step, when it is built and runs this geometry (None: NS_SILO=0, no file: the shared path)
    silo: Option<&'static ffi::Silo>,
    /// a written token's buffers, kept from one token to the next
    step: std::sync::Mutex<Option<Bufs>>,
    /// the `weights q8` option's copies
    q8: Option<Q8>,
}

/// A matrix's Q8_0 copy: values int8 [rows][K], a half scale a block of 32
struct Q8Mat {
    qs: DevBuf,
    d: DevBuf,
}

/// The writing step's Q8_0 copies: each MoE layer's (gate | up, down) stacks, the head
struct Q8 {
    experts: Vec<Option<(Q8Mat, Q8Mat)>>,
    head: Q8Mat,
}

/// A pass's working buffers for `t` rows
struct Bufs {
    cs: DevBuf,
    h: DevBuf,
    hh: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    o: DevBuf,
    wide: DevBuf,
    act: DevBuf,
    /// the activations in half (swiglu's), the gathered rows, the router's scores and choice: made once a pass, so no
    /// buffer goes while work on it is queued (sycl::free does not wait) and nothing waits inside the layers
    ah: DevBuf,
    gx: DevBuf,
    scores: DevBuf,
    ids: DevBuf,
    wts: DevBuf,
}

/// A reading's caches: per layer K and V [prompt + RING (or + the most written)][n_embd] float32
pub struct Cache {
    k: Vec<DevBuf>,
    v: Vec<DevBuf>,
    /// the prompt's length (fixed after the prompt pass) and tokens written since
    pub prompt: usize,
    pub written: usize,
    /// the ring of written tokens (Unlimited-OCR: 128), or None: every token kept (Unlimited-SVG)
    pub ring: Option<usize>,
    /// slots the cache holds
    pub cap: usize,
    /// K and V stored as half (the silo's, for a whole-sequence cache), else float32
    pub half: bool,
}

impl Cache {
    /// The written token `g`'s slot (0 = the first written; the prompt's rows come first)
    pub fn slot(&self, g: usize) -> usize {
        match self.ring {
            Some(r) => self.prompt + g % r,
            None => self.prompt + g,
        }
    }
    /// The keys a written token attends to once `written` tokens are in (the prompt's and the cached written ones)
    pub fn keys(&self) -> usize {
        match self.ring {
            Some(r) => self.prompt + self.written.min(r),
            None => self.prompt + self.written,
        }
    }
}

impl Geometry {
    /// From the decoder GGUF's metadata
    pub fn from_gguf(f: &nextsycl_gguf::Gguf) -> Result<Geometry> {
        let u = |k: &str| f.arch_meta(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| Error(format!("the model has no {k}")));
        let n_embd = u("embedding_length")?;
        let heads = u("attention.head_count")?;
        Ok(Geometry {
            layers: u("block_count")?,
            n_embd,
            heads,
            head: n_embd / heads,
            n_ff: u("feed_forward_length")?,
            experts: u("expert_count")?,
            used: u("expert_used_count")?,
            n_ff_exp: u("expert_feed_forward_length")?,
            shared: u("expert_shared_count")?,
            dense: u("leading_dense_block_count").unwrap_or(1),
            vocab: u("vocab_size")?,
            eps: f.arch_meta("attention.layer_norm_rms_epsilon").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32,
        })
    }

    /// From the release's config.json (its language_config: DeepseekV2Config)
    pub fn from_config(c: &serde_json::Value) -> Result<Geometry> {
        let l = if c["language_config"].is_object() { &c["language_config"] } else { c };
        let u = |k: &str| l[k].as_u64().map(|v| v as usize).ok_or_else(|| Error(format!("config.json: no language_config.{k}")));
        let n_embd = u("hidden_size")?;
        let heads = u("num_attention_heads")?;
        if l["use_mla"].as_bool() == Some(true) || u("num_key_value_heads")? != heads {
            return Err(Error("config.json: this decoder is plain multi-head attention (no MLA, as many key heads as query heads)".into()));
        }
        Ok(Geometry {
            layers: u("num_hidden_layers")?,
            n_embd,
            heads,
            head: n_embd / heads,
            n_ff: u("intermediate_size")?,
            experts: u("n_routed_experts")?,
            used: u("num_experts_per_tok")?,
            n_ff_exp: u("moe_intermediate_size")?,
            shared: u("n_shared_experts")?,
            dense: u("first_k_dense_replace").unwrap_or(1),
            vocab: u("vocab_size")?,
            eps: l["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        })
    }
}

/// The GGUF type code nsd_dequant takes
fn qcode(t: GType) -> Result<u32> {
    match t {
        GType::Q8_0 | GType::Q4K | GType::Q6K | GType::BF16 => Ok(t.code()),
        other => Err(Error(format!("{} weights are not read here (Q8_0, Q5_0, Q4_K, Q6_K, BF16)", other.name()))),
    }
}

impl Decoder {
    /// From the decoder GGUF (`g` its metadata's geometry) or the release's safetensors (config.json's)
    /// `q8`: Q8_0 copies of the routed experts and the head for the writing step (with the silo)
    pub fn load(f: &Weights, g: Geometry, q8: bool, gpu: &Arc<Gpu>, nsd: &Nsd, log: &mut dyn FnMut(String)) -> Result<Decoder> {
        let t0 = std::time::Instant::now();
        let n_embd = g.n_embd;
        let mut loaded = 0u64;
        // a tensor's rows [r0, r0 + rows) of `cols` values expanded to half into `dst` at row `at`
        let mut expand = |name: &str, r0: usize, rows: usize, cols: usize, dst: &DevBuf, at: usize| -> Result<()> {
            let (raw, t) = f.rows(name, r0, rows, cols)?;
            loaded += raw.len() as u64;
            let src = DevBuf::new(gpu, raw.len())?;
            src.write(0, &raw)?;
            let out = dst.view(at * cols * 2, rows * cols * 2)?;
            if t.ty == GType::Q5_0 {
                let k = ffi::api()?;
                // SAFETY: rows x cols values of Q5_0 blocks into as many halfs.
                ffi::check(unsafe { (k.q5_0_half)(gpu.raw(), src.ptr(), (rows * cols) as i64, out.ptr()) }, name)?;
            } else {
                nsd.dequant(src.ptr(), qcode(t.ty)?, rows * cols, out.ptr(), Dt::F16)?;
            }
            nsd.wait()
        };
        let f32buf = |name: &str| -> Result<DevBuf> { DevBuf::from_f32(gpu, &f.f32s(name)?) };
        let half = |rows: usize, cols: usize| DevBuf::new(gpu, rows * cols * 2);
        let (e, ffe) = (n_embd, g.n_ff_exp);
        let mut layers = Vec::with_capacity(g.layers);
        for l in 0..g.layers {
            let n = |s: &str| format!("blk.{l}.{s}.weight");
            let qkv = half(3 * e, e)?;
            expand(&n("attn_q"), 0, e, e, &qkv, 0)?;
            expand(&n("attn_k"), 0, e, e, &qkv, e)?;
            expand(&n("attn_v"), 0, e, e, &qkv, 2 * e)?;
            let o = half(e, e)?;
            expand(&n("attn_output"), 0, e, e, &o, 0)?;
            let ffn = if l < g.dense {
                let gu = half(2 * g.n_ff, e)?;
                expand(&n("ffn_gate"), 0, g.n_ff, e, &gu, 0)?;
                expand(&n("ffn_up"), 0, g.n_ff, e, &gu, g.n_ff)?;
                let down = half(e, g.n_ff)?;
                expand(&n("ffn_down"), 0, e, g.n_ff, &down, 0)?;
                Ffn::Dense { gu, down }
            } else {
                let gu = half(g.experts * 2 * ffe, e)?;
                let down = half(g.experts * e, ffe)?;
                for x in 0..g.experts {
                    expand(&n("ffn_gate_exps"), x * ffe, ffe, e, &gu, x * 2 * ffe)?;
                    expand(&n("ffn_up_exps"), x * ffe, ffe, e, &gu, x * 2 * ffe + ffe)?;
                    expand(&n("ffn_down_exps"), x * e, e, ffe, &down, x * e)?;
                }
                let sf = ffe * g.shared;
                let sgu = half(2 * sf, e)?;
                expand(&n("ffn_gate_shexp"), 0, sf, e, &sgu, 0)?;
                expand(&n("ffn_up_shexp"), 0, sf, e, &sgu, sf)?;
                let sdown = half(e, sf)?;
                expand(&n("ffn_down_shexp"), 0, e, sf, &sdown, 0)?;
                Ffn::Moe { router: f32buf(&n("ffn_gate_inp"))?, gu, down, sgu, sdown }
            };
            layers.push(Layer { attn_norm: f32buf(&n("attn_norm"))?, ffn_norm: f32buf(&n("ffn_norm"))?, qkv, o, ffn });
        }
        let mut head = half(g.vocab, e)?;
        let hn = if f.has("output.weight") { "output.weight" } else { "token_embd.weight" };
        expand(hn, 0, g.vocab, e, &head, 0)?;
        let (raw, et) = f.whole("token_embd.weight")?;
        let embd = DevBuf::new(gpu, raw.len())?;
        embd.write(0, &raw)?;
        // the silo's writing step, when its sizes are this decoder's (every FFN width it runs: the dense, the shared, an expert's)
        let silo = ffi::silo()?.filter(|sl| {
            [g.n_ff, g.n_ff_exp * g.shared, g.n_ff_exp].iter().all(|&ff| {
                // SAFETY: a plain query of the silo's sizes.
                unsafe { (sl.decode_supported)(gpu.raw(), n_embd as i64, g.experts as i64, g.used as i64, ff as i64, g.head as i64) == 1 }
            })
        });
        // weights q8: Q8_0 copies of the routed experts and the head for the writing step (half the bytes a token); the
        // prompt's products keep the half experts, the head is only Q8_0
        let q8 = match silo {
            // SAFETY: plain queries of the silo's sizes.
            Some(sl) if q8 && unsafe { (sl.q8_supported)(gpu.raw(), e as i64) == 1 && (sl.q8_supported)(gpu.raw(), g.n_ff_exp as i64) == 1 } => {
                let quant = |src: &DevBuf, rows: usize, k: usize| -> Result<Q8Mat> {
                    let m = Q8Mat { qs: DevBuf::new(gpu, rows * k)?, d: DevBuf::new(gpu, rows * (k / 32) * 2)? };
                    // SAFETY: src half [rows][k] -> qs int8 [rows][k], d half [rows][k / 32].
                    ffi::check(unsafe { (sl.quant_q8)(gpu.raw(), src.ptr(), rows as i64, k as i64, m.qs.ptr().cast(), m.d.ptr()) }, "q8")?;
                    Ok(m)
                };
                let mut experts = Vec::with_capacity(layers.len());
                for ly in &layers {
                    experts.push(match &ly.ffn {
                        Ffn::Moe { gu, down, .. } => Some((quant(gu, g.experts * 2 * g.n_ff_exp, e)?, quant(down, g.experts * e, g.n_ff_exp)?)),
                        Ffn::Dense { .. } => None,
                    });
                }
                let hq = quant(&head, g.vocab, e)?;
                nsd.wait()?;
                head = DevBuf::new(gpu, 16)?;
                Some(Q8 { experts, head: hq })
            }
            _ => None,
        };
        let d = Decoder { gpu: gpu.clone(), embd_ty: et.ty, embd, layers, out_norm: f32buf("output_norm.weight")?, head, g, loaded_bytes: loaded, silo,
                          step: std::sync::Mutex::new(None), q8 };
        log(format!("unlimitedocr decoder: {} layers of {} ({} experts, {} used, {} shared), expanded to half on {} in {:.1} s; writing step: {}{}", d.g.layers,
                    d.g.n_embd, d.g.experts, d.g.used, d.g.shared, gpu.name, t0.elapsed().as_secs_f64(),
                    if d.silo.is_some() { "the silo's (routing and experts on the GPU, flash-decoding)" } else { "the shared kernels (routing on the host)" },
                    if d.q8.is_some() { "; the routed experts and the head as Q8_0 copies" } else { "" }));
        Ok(d)
    }

    /// Unlimited-OCR's cache: the prompt and a ring of the last 128 written
    pub fn cache(&self, prompt: usize) -> Result<Cache> {
        self.cache_with(prompt, Some(RING), RING)
    }

    /// A cache for the prompt and `ring` (a ring of that many written tokens) or every one of `most` written tokens
    pub fn cache_with(&self, prompt: usize, ring: Option<usize>, most: usize) -> Result<Cache> {
        let slots = prompt + ring.unwrap_or(most);
        let cap = slots * self.g.n_embd;
        // a whole-sequence cache on the silo is kept in half: the decode attention reads it all every token (30000 keys:
        // 3.7 GB in float32 a token), half the bytes; a ring stays float32 (Unlimited-OCR's cache as it was)
        let half = ring.is_none() && self.silo.is_some();
        let size = if half { 2 } else { 4 };
        let mut k = Vec::with_capacity(self.g.layers);
        let mut v = Vec::with_capacity(self.g.layers);
        for _ in 0..self.g.layers {
            k.push(DevBuf::new(&self.gpu, cap * size)?);
            v.push(DevBuf::new(&self.gpu, cap * size)?);
        }
        Ok(Cache { k, v, prompt, written: 0, ring, cap: slots, half })
    }

    /// The tokens' embeddings [n][n_embd]
    pub fn embed(&self, nsd: &Nsd, tokens: &[u32]) -> Result<DevBuf> {
        let e = self.g.n_embd;
        let rb = self.embd_ty.bytes(e as u64).ok_or_else(|| Error("the embedding's rows".into()))? as usize;
        let x = DevBuf::f32(&self.gpu, tokens.len() * e)?;
        for (i, t) in tokens.iter().enumerate() {
            if *t as usize >= self.g.vocab {
                return Err(Error(format!("token {t} is past the vocabulary")));
            }
            nsd.dequant(self.embd.view(*t as usize * rb, rb)?.ptr(), qcode(self.embd_ty)?, e, x.view(i * e * 4, e * 4)?.ptr(), Dt::F32)?;
        }
        Ok(x)
    }

    /// A pass's buffers for `t` rows
    fn bufs(&self, t: usize) -> Result<Bufs> {
        let (gpu, g, e) = (&self.gpu, &self.g, self.g.n_embd);
        let ff = g.n_ff.max(g.n_ff_exp * g.shared);
        Ok(Bufs {
            cs: DevBuf::f32(gpu, t * g.head)?,
            h: DevBuf::f32(gpu, t * e)?,
            hh: DevBuf::new(gpu, t * g.n_ff.max(2 * g.n_ff_exp * g.shared).max(e) * 2)?,
            qkv: DevBuf::f32(gpu, t * 3 * e)?,
            att: DevBuf::f32(gpu, t * e)?,
            o: DevBuf::f32(gpu, t * e)?,
            wide: DevBuf::f32(gpu, t * 2 * ff.max(g.n_ff_exp * g.used))?,
            act: DevBuf::f32(gpu, t * ff)?,
            ah: DevBuf::new(gpu, t * ff * 2)?,
            gx: DevBuf::f32(gpu, t * e)?,
            scores: DevBuf::f32(gpu, t * g.experts)?,
            ids: DevBuf::new(gpu, g.used.max(1) * 4)?,
            wts: DevBuf::f32(gpu, g.used.max(1))?,
        })
    }

    fn to_half(&self, x: &DevBuf, n: usize, out: &DevBuf) -> Result<()> {
        let k = ffi::api()?;
        // SAFETY: n floats in, n halfs out.
        ffi::check(unsafe { (k.to_half)(self.gpu.raw(), x.fp(), out.ptr(), n as i64) }, "to half")
    }

    /// One pass over `t` rows of embeddings `x` [t][n_embd]: the prompt (cache empty: the rows at slots 0..t, causal)
    /// or one written token (its slot in the ring, attending to everything cached). The last row's logits.
    pub fn pass(&self, nsd: &Nsd, c: &mut Cache, x: &DevBuf, t: usize, tap: &mut dyn FnMut(&str, &DevBuf) -> Result<()>) -> Result<Vec<f32>> {
        let k = ffi::api()?;
        let gpu = &self.gpu;
        let g = &self.g;
        let (e, hd) = (g.n_embd, g.head);
        let prompt = c.written == 0 && c.prompt == t;
        if !prompt && t != 1 {
            return Err(Error("a pass is the prompt or one token".into()));
        }
        // positions and slots
        let (p0, slot) = if prompt { (0, 0) } else { (c.prompt + c.written - 1, c.slot(c.written - 1)) };
        let keys = if prompt { t } else { c.keys() };
        if slot + t > c.cap {
            return Err(Error(format!("the cache holds {} tokens: no room for another", c.cap)));
        }
        let mut cs = vec![0f32; t * hd];
        for r in 0..t {
            for i in 0..hd / 2 {
                let a = (p0 + r) as f64 / THETA.powf(2.0 * i as f64 / hd as f64);
                cs[r * hd + 2 * i] = a.cos() as f32;
                cs[r * hd + 2 * i + 1] = a.sin() as f32;
            }
        }
        // the pass's buffers: a written token's kept from one token to the next (made once: 15 allocations a token
        // otherwise), the prompt's made for it
        let mut kept;
        let made;
        let b: &Bufs = if t == 1 {
            kept = self.step.lock().unwrap();
            if kept.is_none() {
                *kept = Some(self.bufs(1)?);
            }
            kept.as_ref().unwrap()
        } else {
            made = self.bufs(t)?;
            &made
        };
        b.cs.write(0, &cs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        let (cs, h, hh, qkv, att, o, wide, act) = (&b.cs, &b.h, &b.hh, &b.qkv, &b.att, &b.o, &b.wide, &b.act);
        let (ah, gx, scores, ids, wts) = (&b.ah, &b.gx, &b.scores, &b.ids, &b.wts);
        // a written token on the silo: the router and experts on the GPU, flash-decoding attention
        let sl = if prompt { None } else { self.silo };
        let none_rows = none();
        for (l, ly) in self.layers.iter().enumerate() {
            if l == 0 {
                tap("inp_embd", x)?;
            }
            nsd.rms_norm_mod(x.ptr(), Dt::F32, t, e, ly.attn_norm.ptr(), g.eps, none_rows, none(), none(), h.ptr(), Dt::F32)?;
            tap(&format!("attn_norm-{l}"), h)?;
            self.to_half(h, t * e, hh)?;
            nsd.linear(hh.ptr(), Dt::F16, t, e, ly.qkv.ptr(), 3 * e, none(), qkv.ptr(), Dt::F32)?;
            tap(&format!("qkv-{l}"), qkv)?;
            nsd.rope(qkv.ptr(), Dt::F32, t, g.heads, hd, 3 * e, cs.ptr(), hd)?;
            nsd.rope(qkv.fp().wrapping_add(e).cast(), Dt::F32, t, g.heads, hd, 3 * e, cs.ptr(), hd)?;
            match (c.half, self.silo) {
                // a half cache (the silo's): the rows stored as half
                (true, Some(s)) => {
                    let hk = c.k[l].ptr().wrapping_byte_add(slot * e * 2);
                    let hv = c.v[l].ptr().wrapping_byte_add(slot * e * 2);
                    // SAFETY: the rows' k and v [t][n_embd] (stride 3 n_embd) into their half cache slots.
                    unsafe {
                        ffi::check((s.kv_store)(gpu.raw(), qkv.fp().add(e), 3 * e as i64, hk, e as i64, t as i64, e as i64), "k cache")?;
                        ffi::check((s.kv_store)(gpu.raw(), qkv.fp().add(2 * e), 3 * e as i64, hv, e as i64, t as i64, e as i64), "v cache")?;
                    }
                }
                // SAFETY: the rows' k and v into their cache slots (row stride n_embd).
                _ => unsafe {
                    ffi::check((k.copy_rows)(gpu.raw(), qkv.fp().add(e), 3 * e as i64, c.k[l].fp().add(slot * e), e as i64, t as i64, e as i64), "k cache")?;
                    ffi::check((k.copy_rows)(gpu.raw(), qkv.fp().add(2 * e), 3 * e as i64, c.v[l].fp().add(slot * e), e as i64, t as i64, e as i64), "v cache")?;
                },
            }
            if prompt && c.half {
                // the prompt's own rows (the same values the half cache keeps, unrounded)
                nsd.attention_causal(qkv.ptr(), qkv.fp().wrapping_add(e).cast(), qkv.fp().wrapping_add(2 * e).cast(), Dt::F32, t, g.heads, g.heads, hd, 3 * e, 3 * e,
                                     att.ptr())?;
            } else if prompt {
                nsd.attention_causal(qkv.ptr(), c.k[l].ptr(), c.v[l].ptr(), Dt::F32, t, g.heads, g.heads, hd, 3 * e, e, att.ptr())?;
            } else if let (Some(sl), true) = (sl, c.half) {
                // SAFETY: the row's query [heads][head] (roped), the half caches [keys][n_embd], att [n_embd].
                ffi::check(unsafe { (sl.decode_attn_half)(gpu.raw(), qkv.fp(), c.k[l].ptr(), c.v[l].ptr(), keys as i64, g.heads as i64, hd as i64, att.fp()) },
                           "decode attention")?;
            } else if let Some(sl) = sl {
                // SAFETY: the row's query [heads][head] (roped), the caches [keys][n_embd], att [n_embd].
                ffi::check(unsafe { (sl.decode_attn)(gpu.raw(), qkv.fp(), c.k[l].fp(), c.v[l].fp(), keys as i64, g.heads as i64, hd as i64, att.fp()) }, "decode attention")?;
            } else {
                nsd.attention_qk(qkv.ptr(), 1, 3 * e, c.k[l].ptr(), c.v[l].ptr(), keys, e, Dt::F32, g.heads, hd, att.ptr(), Dt::F32)?;
            }
            self.to_half(att, t * e, hh)?;
            nsd.linear(hh.ptr(), Dt::F16, t, e, ly.o.ptr(), e, none(), o.ptr(), Dt::F32)?;
            tap(&format!("attn_out-{l}"), o)?;
            nsd.gate_add(x.ptr(), Dt::F32, t, e, o.ptr(), Dt::F32, none(), none())?;
            tap(&format!("ffn_inp-{l}"), x)?;
            nsd.rms_norm_mod(x.ptr(), Dt::F32, t, e, ly.ffn_norm.ptr(), g.eps, none_rows, none(), none(), h.ptr(), Dt::F32)?;
            self.to_half(h, t * e, hh)?;
            if let Some(sl) = sl {
                // one written token, every product on the GPU: (gate | up) then down weighted into x
                let ffn = |w_gu: &DevBuf, w_down: &DevBuf, ff: usize, ids: *const i32, ws: *const f32, n: usize| -> Result<()> {
                    // SAFETY: hh [n_embd] half, the stacks [E][2 ff][n_embd] / [E][n_embd][ff] half, wide [n][2 ff], x [n_embd].
                    unsafe {
                        ffi::check((sl.moe_gate_up)(gpu.raw(), hh.ptr(), w_gu.ptr(), e as i64, ff as i64, ids, n as i64, wide.fp()), "experts' gate | up")?;
                        ffi::check((sl.moe_down)(gpu.raw(), wide.fp(), w_down.ptr(), e as i64, ff as i64, ids, ws, n as i64, x.fp()), "experts' down")
                    }
                };
                match &ly.ffn {
                    Ffn::Dense { gu, down } => ffn(gu, down, g.n_ff, std::ptr::null(), std::ptr::null(), 1)?,
                    Ffn::Moe { router, gu, down, sgu, sdown } => {
                        ffn(sgu, sdown, g.n_ff_exp * g.shared, std::ptr::null(), std::ptr::null(), 1)?;
                        nsd.linear(h.ptr(), Dt::F32, 1, e, router.ptr(), g.experts, none(), scores.ptr(), Dt::F32)?;
                        // SAFETY: scores [E] -> ids [used], wts [used].
                        ffi::check(unsafe { (sl.route)(gpu.raw(), scores.fp(), g.experts as i64, g.used as i64, ids.ptr().cast(), wts.fp()) }, "route")?;
                        match self.q8.as_ref().and_then(|q| q.experts[l].as_ref()) {
                            // SAFETY: hh [n_embd] half; the Q8_0 copies [E][2 ffe][n_embd] / [E][n_embd][ffe]; wide [used][2 ffe]; x [n_embd].
                            Some((qg, qd)) => unsafe {
                                let ffe = g.n_ff_exp;
                                ffi::check((sl.gemv_q8)(gpu.raw(), hh.ptr(), qg.qs.ptr().cast(), qg.d.ptr(), 2 * ffe as i64, e as i64, ids.ptr().cast(), g.used as i64,
                                                        wide.fp()), "experts' gate | up (q8)")?;
                                ffi::check((sl.moe_down_q8)(gpu.raw(), wide.fp(), qd.qs.ptr().cast(), qd.d.ptr(), e as i64, ffe as i64, ids.ptr().cast(), wts.fp(),
                                                            g.used as i64, x.fp()), "experts' down (q8)")?;
                            },
                            None => ffn(gu, down, g.n_ff_exp, ids.ptr().cast(), wts.fp(), g.used)?,
                        }
                    }
                }
                tap(&format!("l_out-{l}"), x)?;
                continue;
            }
            match &ly.ffn {
                Ffn::Dense { gu, down } => {
                    self.swiglu(nsd, hh, t, gu, down, g.n_ff, wide, act, ah, o)?;
                    nsd.gate_add(x.ptr(), Dt::F32, t, e, o.ptr(), Dt::F32, none(), none())?;
                }
                Ffn::Moe { router, gu, down, sgu, sdown } => {
                    // the shared experts, then each routed expert over its rows, weighted into the residual
                    self.swiglu(nsd, hh, t, sgu, sdown, g.n_ff_exp * g.shared, wide, act, ah, o)?;
                    nsd.gate_add(x.ptr(), Dt::F32, t, e, o.ptr(), Dt::F32, none(), none())?;
                    nsd.linear(h.ptr(), Dt::F32, t, e, router.ptr(), g.experts, none(), scores.ptr(), Dt::F32)?;
                    nsd.wait()?;
                    let s = scores.to_f32()?;
                    let mut by: Vec<(Vec<i32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); g.experts];
                    for r in 0..t {
                        let row = &s[r * g.experts..(r + 1) * g.experts];
                        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let ex: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
                        let sum: f32 = ex.iter().sum();
                        let mut idx: Vec<usize> = (0..g.experts).collect();
                        // torch.topk: the largest first (ties: the lower index)
                        idx.sort_by(|a, b| ex[*b].partial_cmp(&ex[*a]).unwrap().then(a.cmp(b)));
                        for &xi in &idx[..g.used] {
                            by[xi].0.push(r as i32);
                            by[xi].1.push(ex[xi] / sum);
                        }
                    }
                    // every expert's rows and weights in one upload (their offsets), then the experts one after another
                    // with no wait between them (the queue keeps their order; the buffers live to the pass's end)
                    let mut all_rows: Vec<i32> = Vec::with_capacity(t * g.used);
                    let mut all_w: Vec<f32> = Vec::with_capacity(t * g.used);
                    let mut at = Vec::with_capacity(g.experts);
                    for (rows, w) in &by {
                        at.push(all_rows.len());
                        all_rows.extend_from_slice(rows);
                        all_w.extend_from_slice(w);
                    }
                    let idx_all = DevBuf::new(gpu, all_rows.len().max(1) * 4)?;
                    idx_all.write(0, &all_rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                    let w_all = DevBuf::from_f32(gpu, &if all_w.is_empty() { vec![0.0] } else { all_w })?;
                    for (xi, (rows, _)) in by.iter().enumerate() {
                        if rows.is_empty() {
                            continue;
                        }
                        let m = rows.len();
                        let idx = idx_all.view(at[xi] * 4, m * 4)?;
                        let wb = w_all.view(at[xi] * 4, m * 4)?;
                        // SAFETY: m of the normed rows gathered [m][n_embd].
                        ffi::check(unsafe { (k.gather)(gpu.raw(), h.fp(), e as i64, idx.ptr().cast(), m as i64, gx.fp()) }, "gather")?;
                        self.to_half(gx, m * e, hh)?;
                        let (ffe, w2) = (g.n_ff_exp, 2 * g.n_ff_exp * e);
                        let guv = gu.view(xi * w2 * 2, w2 * 2)?;
                        let dv = down.view(xi * e * ffe * 2, e * ffe * 2)?;
                        self.swiglu(nsd, hh, m, &guv, &dv, ffe, wide, act, ah, o)?;
                        // SAFETY: o [m][n_embd] weighted into x's rows.
                        ffi::check(unsafe { (k.scatter_add)(gpu.raw(), x.fp(), e as i64, o.fp(), idx.ptr().cast(), wb.fp(), m as i64) }, "scatter")?;
                    }
                    // the uploads go when this arm ends: their work first
                    nsd.wait()?;
                }
            }
            tap(&format!("l_out-{l}"), x)?;
        }
        // the last row's logits
        let last = x.view((t - 1) * e * 4, e * 4)?;
        nsd.rms_norm_mod(last.ptr(), Dt::F32, 1, e, self.out_norm.ptr(), g.eps, none_rows, none(), none(), h.ptr(), Dt::F32)?;
        tap("result_norm", &h.view(0, e * 4)?)?;
        self.to_half(h, e, hh)?;
        let logits = DevBuf::f32(gpu, g.vocab)?;
        match (&self.q8, self.silo) {
            // SAFETY: hh [n_embd] half, the head's Q8_0 copy [vocab][n_embd], logits [vocab].
            (Some(q), Some(sl)) => ffi::check(unsafe { (sl.gemv_q8)(gpu.raw(), hh.ptr(), q.head.qs.ptr().cast(), q.head.d.ptr(), g.vocab as i64, e as i64, std::ptr::null(), 1,
                                                                     logits.fp()) }, "head (q8)")?,
            _ => nsd.linear(hh.ptr(), Dt::F16, 1, e, self.head.ptr(), g.vocab, none(), logits.ptr(), Dt::F32)?,
        }
        nsd.wait()?;
        if prompt {
            c.written = 0;
        }
        logits.to_f32()
    }

    /// out [m][n_embd] = down(silu(gate(x)) * up(x)) for x [m][n_embd] in half, gate | up stacked
    #[allow(clippy::too_many_arguments)]
    fn swiglu(&self, nsd: &Nsd, xh: &DevBuf, m: usize, gu: &DevBuf, down: &DevBuf, ff: usize, wide: &DevBuf, act: &DevBuf, ah: &DevBuf, out: &DevBuf) -> Result<()> {
        let e = self.g.n_embd;
        nsd.linear(xh.ptr(), Dt::F16, m, e, gu.ptr(), 2 * ff, none(), wide.ptr(), Dt::F32)?;
        nsd.swiglu(wide.ptr(), Dt::F32, m, ff, act.ptr(), Dt::F32)?;
        // the activations to half in the pass's own buffer (it lives to the pass's end: no wait here)
        self.to_half(act, m * ff, ah)?;
        nsd.linear(ah.ptr(), Dt::F16, m, ff, down.ptr(), e, none(), out.ptr(), Dt::F32)
    }
}
