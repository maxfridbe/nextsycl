//! Qwen2's decoder as Ming-3.0-tts uses it, four times over: the language model (24 layers of 896, 14 query heads over 2
//! key heads of 64, SwiGLU 4,864, q / k / v biases, RoPE 1e6, full attention, a cache), the AudioVAE encoder's 24 layers
//! and its 4-layer aggregator and the decoder's 24 (each a sliding window of 64 keys, whole sequences, no cache).

use std::time::Instant;

use nextsycl_audio::{Error, Result};
use nextsycl_core::DevBuf;
use nextsycl_diffusion::kernels::{none, Dt, Nsd};

use crate::ops::{fp, Lin, Ops, Weights};

pub const HEAD: usize = 64;

pub(crate) struct Layer {
    pub(crate) in_norm: DevBuf,
    pub(crate) post_norm: DevBuf,
    pub(crate) qkv: Lin,
    pub(crate) o: Lin,
    pub(crate) gu: Lin,
    pub(crate) down: Lin,
}

pub struct Lm {
    pub(crate) layers: Vec<Layer>,
    pub(crate) norm: DevBuf,
    pub hidden: usize,
    pub heads: usize,
    pub kv: usize,
    ffn: usize,
    pub(crate) eps: f32,
    pub(crate) rope: DevBuf,
    /// the keys a query sees (0: all of them)
    pub window: usize,
}

/// Work buffers for up to `rows` rows a pass; a language model's key / value caches for `t` positions (0: none)
pub struct Cache {
    pub t: usize,
    pub(crate) k: Vec<DevBuf>,
    pub(crate) v: Vec<DevBuf>,
    pub x: DevBuf,
    pub hb: DevBuf,
    qkv: DevBuf,
    att: DevBuf,
    gu: DevBuf,
    act: DevBuf,
    pub tmp: DevBuf,
    pub xh: DevBuf,
    pub out: DevBuf,
    pub rows: usize,
}

/// The rotary frequencies of a head of `d` with `theta`
pub fn rope_freqs(theta: f64, d: usize) -> Vec<f32> {
    (0..d / 2).map(|i| (1.0 / theta.powf((2 * i) as f64 / d as f64)) as f32).collect()
}

impl Lm {
    /// The decoder under `p` (`<p>layers.N.`, `<p>norm.weight`)
    pub fn load(ops: &Ops, w: &Weights, p: &str, eps: f32, theta: f64, window: usize) -> Result<Lm> {
        let mut layers = Vec::new();
        for l in 0.. {
            let pre = format!("{p}layers.{l}.");
            if !w.has(&format!("{pre}input_layernorm.weight")) {
                break;
            }
            let n = |s: &str| format!("{pre}{s}");
            layers.push(Layer {
                in_norm: w.dev_f32(ops, &n("input_layernorm.weight"))?,
                post_norm: w.dev_f32(ops, &n("post_attention_layernorm.weight"))?,
                qkv: w.stacked(ops, &[&n("self_attn.q_proj"), &n("self_attn.k_proj"), &n("self_attn.v_proj")], true)?,
                o: w.lin(ops, &n("self_attn.o_proj"), false)?,
                gu: w.stacked(ops, &[&n("mlp.gate_proj"), &n("mlp.up_proj")], false)?,
                down: w.lin(ops, &n("mlp.down_proj"), false)?,
            });
        }
        let Some(first) = layers.first() else { return Err(Error(format!("no {p}layers in the checkpoint"))) };
        let (hidden, q) = (first.o.n, first.o.k);
        let (heads, kv, ffn) = (q / HEAD, (first.qkv.n - q) / 2 / HEAD, first.gu.n / 2);
        let rope = DevBuf::from_f32(&ops.gpu, &rope_freqs(theta, HEAD))?;
        Ok(Lm { norm: w.dev_f32(ops, &format!("{p}norm.weight"))?, layers, hidden, heads, kv, ffn, eps, rope, window })
    }

    fn qkv_width(&self) -> usize {
        (self.heads + 2 * self.kv) * HEAD
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    pub fn bytes(&self) -> usize {
        self.layers.iter().flat_map(|l| [&l.qkv, &l.o, &l.gu, &l.down]).map(Lin::bytes).sum()
    }

    /// Buffers for `rows` rows a pass, and caches of `t` positions (0: none)
    pub fn cache(&self, ops: &Ops, rows: usize, t: usize) -> Result<Cache> {
        let g = &ops.gpu;
        let kv = || -> Result<Vec<DevBuf>> {
            if t == 0 {
                return Ok(Vec::new());
            }
            (0..self.layers.len()).map(|_| DevBuf::f32(g, self.kv * t * HEAD)).collect()
        };
        let (r, w) = (rows.max(2), self.qkv_width());
        let widest = self.hidden.max(self.heads * HEAD).max(self.ffn);
        Ok(Cache {
            t,
            k: kv()?,
            v: kv()?,
            x: DevBuf::f32(g, r * self.hidden)?,
            hb: DevBuf::f32(g, r * self.hidden)?,
            qkv: DevBuf::f32(g, r * w)?,
            att: DevBuf::f32(g, r * self.heads * HEAD)?,
            gu: DevBuf::f32(g, r * 2 * self.ffn)?,
            act: DevBuf::f32(g, r * self.ffn)?,
            tmp: DevBuf::f32(g, r * self.hidden.max(self.ffn))?,
            xh: DevBuf::new(g, r * widest * 2)?,
            out: DevBuf::f32(g, r * self.hidden)?,
            rows: r,
        })
    }

    /// The layers over c.x: `n` rows from position p0, against the cache (c.t > 0) or among themselves (the window); the
    /// normed output in c.out. `upto`: the layers run (all by default; a check's)
    pub fn run(&self, ops: &Ops, nsd: &Nsd, c: &Cache, n: usize, p0: usize, upto: Option<usize>) -> Result<()> {
        if n > c.rows {
            return Err(Error(format!("{n} rows; the buffers take {}", c.rows)));
        }
        if c.t > 0 && p0 + n > c.t {
            return Err(Error(format!("the cache holds {} positions, not {}", c.t, p0 + n)));
        }
        let (h, w, q) = (self.hidden, self.qkv_width(), self.heads * HEAD);
        let kvw = self.kv * HEAD;
        let prof = n > 1 && std::env::var("NS_MG3_PROFILE").is_ok_and(|v| v == "1");
        let mut acc: std::collections::BTreeMap<&str, f64> = Default::default();
        let mut last = Instant::now();
        for (li, l) in self.layers.iter().enumerate().take(upto.unwrap_or(usize::MAX)) {
            nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, l.in_norm.ptr(), self.eps, none(), none(), none(), c.hb.ptr(), Dt::F32)?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("norm1").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            l.qkv.apply(ops, nsd, c.hb.fp(), n, &c.xh, &c.tmp, c.qkv.fp(), false)?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("qkv").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            let pos = if c.t > 0 { p0 } else { 0 };
            ops.rope(c.qkv.fp(), w, n, n, self.heads, HEAD, &self.rope, pos)?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("rope q").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            ops.rope(fp(&c.qkv, q), w, n, n, self.kv, HEAD, &self.rope, pos)?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("rope k").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            if c.t > 0 {
                ops.kv_store(fp(&c.qkv, q), fp(&c.qkv, q + kvw), w, n, self.kv, HEAD, c.t, p0, &c.k[li], &c.v[li])?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("kvstore").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
                ops.attn(c.qkv.fp(), w, c.k[li].fp(), c.v[li].fp(), c.t * HEAD, HEAD, n, self.heads, self.kv, HEAD, p0, self.window, c.att.fp())?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("attn").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            } else {
                ops.attn(c.qkv.fp(), w, fp(&c.qkv, q), fp(&c.qkv, q + kvw), HEAD, w, n, self.heads, self.kv, HEAD, 0, self.window, c.att.fp())?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("o").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            }
            l.o.apply(ops, nsd, c.att.fp(), n, &c.xh, &c.tmp, c.x.fp(), true)?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("norm2").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, l.post_norm.ptr(), self.eps, none(), none(), none(), c.hb.ptr(), Dt::F32)?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("gu").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            l.gu.apply(ops, nsd, c.hb.fp(), n, &c.xh, &c.tmp, c.gu.fp(), false)?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("swiglu").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            nsd.swiglu(c.gu.ptr(), Dt::F32, n, self.ffn, c.act.ptr(), Dt::F32)?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("down").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
            l.down.apply_wide(ops, c.act.fp(), n, c.x.fp(), true)?;
            if prof { ops.gpu.sync()?; let t = Instant::now(); *acc.entry("x").or_insert(0.0) += (t - last).as_secs_f64(); last = t; }
        }
        let r = nsd.rms_norm_mod(c.x.ptr(), Dt::F32, n, h, self.norm.ptr(), self.eps, none(), none(), none(), c.out.ptr(), Dt::F32);
        if prof {
            ops.gpu.sync()?;
            for (k, v) in &acc {
                eprintln!("ming3 prefill {n} rows: {k:<8} {:7.2} ms", v * 1e3);
            }
        }
        r
    }
}
