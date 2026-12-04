//! The silo's latent step (kernels/audio/ming3/silo/mgs.h): the same frame as `Model::step`, in fused kernels - the language
//! model's decode step with an RMS norm read into each product, SwiGLU out of the gate / up product and the rotary
//! positions, the cache's store and the position all read on the device; the flow's ten Euler steps with the norm into
//! the product, GELU out of it, one attention kernel per block and one kernel for the final norm, projection and guided
//! update; the aggregator - and the two halves recorded once as SYCL command graphs (the step's position and noise come
//! from a device buffer the host writes before each launch, so one recording serves every frame), the host queueing two
//! launches a frame. The prompt's pass (more than one row) stays on the shared path, then the same tail.
//!
//! NS_MG3_FAST=0: the shared kernels (`Model::step`'s own path); NS_MG3_GRAPH=0: these kernels, queued one by one.

use std::ffi::c_void;
use std::sync::Mutex;

use super::*;
use crate::dit::Blocks;
use crate::ffi;
use crate::silo::{self, Silo, ACC, GELU, NORM, SWIGLU};

/// frames' recorded graphs and the cfg they were recorded with
struct Graphs {
    lm: *mut c_void,
    tail: *mut c_void,
    cfg: f32,
}

// SAFETY: opaque executable-graph handles used under the mutex, on one queue.
unsafe impl Send for Graphs {}

/// the profile's clock and each kernel's (seconds, calls)
type Prof = (std::time::Instant, std::collections::BTreeMap<&'static str, (f64, u32)>);

pub struct Fast {
    k: &'static Silo,
    /// the host's writes each step: the latent's noise (64 floats), then the position (i32)
    inb: DevBuf,
    wr: DevBuf,
    fqkv: DevBuf,
    qrot: DevBuf,
    att: DevBuf,
    act: DevBuf,
    cz: DevBuf,
    /// the step's results: the latent (64) and the stop head's two logits
    res: DevBuf,
    /// the final-normed language-model row (a check's)
    zb: DevBuf,
    dx: DevBuf,
    dqkv: DevBuf,
    datt: DevBuf,
    dff: DevBuf,
    /// the matrix-engine product's packed half activations (32 bytes a value of K, K up to 4,096)
    xs: DevBuf,
    graphs: Mutex<Graphs>,
    use_graph: bool,
    /// the flow's and the aggregator's products on the matrix engines (NS_MG3_XMX; int8 weights imply it)
    xmx: bool,
    /// NS_MG3_PROFILE=1: seconds and calls by kernel, the card waited on after each (the step runs ungraphed)
    prof: Option<Mutex<Prof>>,
}

impl Drop for Fast {
    fn drop(&mut self) {
        if let Some(p) = &self.prof {
            if let Ok(p) = p.lock() {
                let total: f64 = p.1.values().map(|v| v.0).sum();
                for (k, v) in &p.1 {
                    eprintln!("ming3 profile {k:<14} {:8.3} ms/frame-set  {:5} calls  {:6.1} us each  {:4.1} %", v.0 * 1e3, v.1, v.0 * 1e6 / v.1.max(1) as f64, 100.0 * v.0 / total.max(1e-9));
                }
            }
        }
        if let Ok(g) = self.graphs.lock() {
            for h in [g.lm, g.tail] {
                if !h.is_null() {
                    // SAFETY: executable graphs this silo made; their step is over (every step ends in a wait).
                    unsafe { (self.k.graph_free)(h) };
                }
            }
        }
    }
}

const HEADS: usize = WIDTH / 64;
const FFN: usize = 4 * WIDTH;
const LM_FFN: usize = 4864;
const LM_QKV: usize = 1152;

impl Fast {
    /// The silo path for a session, or None (no silo, NS_MG3_FAST=0, or shapes the silo does not take)
    pub fn build(m: &Model, ops: &Ops, s: &Session) -> Result<Option<Fast>> {
        let Some(k) = silo::silo()? else { return Ok(None) };
        if std::env::var("NS_MG3_FAST").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        let int8 = m.dit.blocks[0].qkv.q.is_some();
        let shapes = [(1, HID, LM_QKV), (1, HID, HID), (1, HID, 2 * LM_FFN), (1, LM_FFN, HID), (1, HID, WIDTH), (1, HID, 2), (6, WIDTH, 3 * WIDTH), (6, WIDTH, WIDTH),
                      (6, WIDTH, FFN), (6, FFN, WIDTH), (2, WIDTH, 3 * WIDTH), (2, WIDTH, WIDTH), (2, WIDTH, FFN), (2, FFN, WIDTH), (1, WIDTH, HID)];
        // SAFETY: arithmetic only.
        if shapes.iter().any(|(mm, kk, nn)| unsafe { (k.supported)(*mm as i64, *kk as i64, *nn as i64) } != 1) || s.lmc.t > 1024 || m.lm.layers() != 24 {
            if int8 {
                return Err(Error("ming3: the int8 weights need the silo's fast path, which does not take this session".into()));
            }
            return Ok(None);
        }
        // the matrix-engine products (opt-in): every flow / aggregator shape must be one the silo's kernel takes
        let xshapes = [(6, WIDTH, 3 * WIDTH), (6, WIDTH, WIDTH), (6, WIDTH, FFN), (6, FFN, WIDTH), (2, WIDTH, 3 * WIDTH), (2, WIDTH, WIDTH), (2, WIDTH, FFN), (2, FFN, WIDTH)];
        // SAFETY: arithmetic only.
        let xmx = super::xmx_option() && xshapes.iter().all(|(mm, kk, nn)| unsafe { (k.xsupported)(*mm as i64, *kk as i64, *nn as i64) } == 1);
        if int8 && !xmx {
            return Err(Error("ming3: the int8 weights need the silo's matrix-engine product, which does not take the flow's shapes".into()));
        }
        let g = &ops.gpu;
        let inb = DevBuf::f32(g, 128)?;
        let wr = inb.view(0, (LATENT + 1) * 4)?;
        Ok(Some(Fast {
            k,
            wr,
            inb,
            fqkv: DevBuf::f32(g, LM_QKV)?,
            qrot: DevBuf::f32(g, HID)?,
            att: DevBuf::f32(g, HID)?,
            act: DevBuf::f32(g, LM_FFN)?,
            cz: DevBuf::f32(g, WIDTH)?,
            res: DevBuf::f32(g, LATENT + 2)?,
            zb: DevBuf::f32(g, HID)?,
            dx: DevBuf::f32(g, 6 * WIDTH)?,
            dqkv: DevBuf::f32(g, 6 * 3 * WIDTH)?,
            datt: DevBuf::f32(g, 6 * WIDTH)?,
            dff: DevBuf::f32(g, 6 * FFN)?,
            xs: DevBuf::new(g, FFN * 32)?,
            graphs: Mutex::new(Graphs { lm: std::ptr::null_mut(), tail: std::ptr::null_mut(), cfg: f32::NAN }),
            xmx,
            use_graph: std::env::var("NS_MG3_GRAPH").map_or(true, |v| v != "0") && !std::env::var("NS_MG3_PROFILE").is_ok_and(|v| v == "1"),
            prof: std::env::var("NS_MG3_PROFILE").is_ok_and(|v| v == "1").then(|| Mutex::new((std::time::Instant::now(), Default::default()))),
        }))
    }

    /// Profiling: waits for the card and charges the time since the last tick to `what`
    fn tick(&self, ops: &Ops, what: &'static str) -> Result<()> {
        if let Some(p) = &self.prof {
            ops.gpu.sync()?;
            let mut p = p.lock().map_err(|_| Error("ming3: profile poisoned".into()))?;
            let now = std::time::Instant::now();
            let dt = (now - p.0).as_secs_f64();
            let e = p.1.entry(what).or_default();
            e.0 += dt;
            e.1 += 1;
            p.0 = std::time::Instant::now();
        }
        Ok(())
    }

    fn noise(&self) -> *const f32 {
        self.inb.fp()
    }

    fn pos(&self) -> *const i32 {
        fp(&self.inb, LATENT).cast::<i32>()
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, ops: &Ops, x: *const f32, m: usize, l: &Lin, out: *mut f32, ldo: usize, flags: i32, norm: Option<(&DevBuf, f32)>) -> Result<()> {
        let bias = l.b.as_ref().map_or(std::ptr::null(), |b| b.fp().cast_const());
        let (nw, eps) = norm.map_or((std::ptr::null(), 0.0), |(w, e)| (w.fp().cast_const(), e));
        if m > 1 && (self.xmx || l.q.is_some()) {
            // the matrix engines: half activations; int8 weights when the matrix has them
            let (w, sc) = l.q.as_ref().map_or((l.w.ptr(), std::ptr::null()), |(q, s)| (q.ptr(), s.fp().cast_const()));
            // SAFETY: the caller's buffers hold the sizes of `l`'s shape.
            return ffi::check(unsafe { (self.k.xgemv)(ops.gpu.raw(), x, m as i64, l.k as i64, w, sc, l.n as i64, bias, out, ldo as i64, flags, nw, eps, self.xs.ptr()) }, "silo xmx gemv");
        }
        // SAFETY: the caller's buffers hold the sizes of `l`'s shape.
        ffi::check(unsafe { (self.k.gemv)(ops.gpu.raw(), x, m as i64, l.k as i64, l.w.ptr(), l.n as i64, bias, out, ldo as i64, flags, nw, eps) }, "silo gemv")
    }

    /// Queues `body` as a graph (recorded, not run), the executable handle
    fn record(&self, ops: &Ops, body: &dyn Fn() -> Result<()>) -> Result<*mut c_void> {
        let mut graph = std::ptr::null_mut();
        // SAFETY: the GPU's handle; an out-pointer to a local.
        ffi::check(unsafe { (self.k.graph_begin)(ops.gpu.raw(), &mut graph) }, "ming3 graph")?;
        let rec = body();
        let mut exec = std::ptr::null_mut();
        // SAFETY: the graph begun above (ended even when the recording failed).
        let end = ffi::check(unsafe { (self.k.graph_end)(ops.gpu.raw(), graph, &mut exec) }, "ming3 graph");
        rec.and(end).map(|()| exec)
    }

    fn launch(&self, ops: &Ops, exec: *mut c_void) -> Result<()> {
        // SAFETY: an executable graph of this session's buffers.
        ffi::check(unsafe { (self.k.graph_launch)(ops.gpu.raw(), exec) }, "ming3 graph launch")
    }
}


impl Model {
    /// The language model's decode step (one row, in lmc.x row 0; the position from the device) - the silo's kernels
    fn lm_decode(&self, ops: &Ops, s: &Session, f: &Fast) -> Result<()> {
        let x = s.lmc.x.fp();
        let (heads, kv) = (self.lm.heads, self.lm.kv);
        let eps = self.lm.eps;
        for (li, l) in self.lm.layers.iter().enumerate() {
            f.gemv(ops, x, 1, &l.qkv, f.fqkv.fp(), l.qkv.n, NORM, Some((&l.in_norm, eps)))?;
            f.tick(ops, "lm qkv")?;
            // SAFETY: the row, caches [kv, t, 64] and the position buffer of this session.
            ffi::check(unsafe { (f.k.rope_store)(ops.gpu.raw(), f.fqkv.fp(), f.pos(), heads as i64, kv as i64, self.lm.rope.fp(), f.qrot.fp(), s.lmc.k[li].fp(),
                                                 s.lmc.v[li].fp(), s.lmc.t as i64) }, "silo rope")?;
            f.tick(ops, "lm rope")?;
            // SAFETY: as above.
            ffi::check(unsafe { (f.k.attn1)(ops.gpu.raw(), f.qrot.fp(), s.lmc.k[li].fp(), s.lmc.v[li].fp(), s.lmc.t as i64, heads as i64, kv as i64, f.pos(), f.att.fp()) },
                       "silo attention")?;
            f.tick(ops, "lm attn")?;
            f.gemv(ops, f.att.fp(), 1, &l.o, x, HID, ACC, None)?;
            f.tick(ops, "lm o")?;
            f.gemv(ops, x, 1, &l.gu, f.act.fp(), LM_FFN, NORM | SWIGLU, Some((&l.post_norm, eps)))?;
            f.tick(ops, "lm gu")?;
            f.gemv(ops, f.act.fp(), 1, &l.down, x, HID, ACC, None)?;
            f.tick(ops, "lm down")?;
        }
        Ok(())
    }

    /// The blocks over f.dx: `m` rows in groups of `group`
    fn blocks_fast(&self, ops: &Ops, f: &Fast, b: &Blocks, m: usize, group: usize) -> Result<()> {
        for blk in &b.blocks {
            f.gemv(ops, f.dx.fp(), m, &blk.qkv, f.dqkv.fp(), 3 * WIDTH, NORM, Some((&blk.norm1, 1e-6)))?;
            f.tick(ops, "dit qkv")?;
            // SAFETY: m rows of 3 * 1,024 in dqkv, the rotary table of this block stack.
            ffi::check(unsafe { (f.k.dit_attn)(ops.gpu.raw(), f.dqkv.fp(), m as i64, group as i64, HEADS as i64, b.rope.fp(), f.datt.fp()) }, "silo flow attention")?;
            f.tick(ops, "dit attn")?;
            f.gemv(ops, f.datt.fp(), m, &blk.out, f.dx.fp(), WIDTH, ACC, None)?;
            f.tick(ops, "dit out")?;
            f.gemv(ops, f.dx.fp(), m, &blk.f1, f.dff.fp(), FFN, NORM | GELU, Some((&blk.norm2, 1e-6)))?;
            f.tick(ops, "dit f1")?;
            f.gemv(ops, f.dff.fp(), m, &blk.f2, f.dx.fp(), WIDTH, ACC, None)?;
            f.tick(ops, "dit f2")?;
        }
        Ok(())
    }

    /// The stop head, the condition and the ten Euler steps of the flow: the latent in s.y, the stop logits in res[64..]
    fn flow_fast(&self, ops: &Ops, s: &Session, f: &Fast, cfg: f32) -> Result<()> {
        let g = ops.gpu.raw();
        let eps = self.lm.eps;
        f.gemv(ops, s.lmc.x.fp(), 1, &self.ce, f.cz.fp(), WIDTH, NORM, Some((&self.lm.norm, eps)))?;
        f.gemv(ops, s.lmc.x.fp(), 1, &self.stop, fp(&f.res, LATENT), 2, NORM, Some((&self.lm.norm, eps)))?;
            f.tick(ops, "head")?;
        let (xb, fb) = (self.xe.b.as_ref().ok_or_else(|| Error("x_embedder has no bias".into()))?, self.fin.b.as_ref().ok_or_else(|| Error("final layer has no bias".into()))?);
        for i in 0..s.tmb.len() {
            let dt = s.times[i + 1] - s.times[i];
            let yin = if i == 0 { f.noise() } else { s.y.fp().cast_const() };
            // SAFETY: the session's rows (1,024 floats each), y and hist (64), the half weights of x_embedder [1,024, 64].
            ffi::check(unsafe { (f.k.flow_in)(g, s.tmb[i].fp(), f.cz.fp(), s.tyu[i].fp(), s.hist.fp(), yin, self.xe.w.ptr(), xb.fp(), f.dx.fp()) }, "silo flow rows")?;
            f.tick(ops, "flow in")?;
            self.blocks_fast(ops, f, &self.dit, 6, 3)?;
            // SAFETY: x [6, 1,024], the final norm, the projection [64, 1,024] half, y (64) in and out.
            ffi::check(unsafe { (f.k.flow_out)(g, f.dx.fp(), self.fnorm.fp(), 1e-6, self.fin.w.ptr(), fb.fp(), yin, s.y.fp(), cfg + 1.0, dt) }, "silo flow step")?;
            f.tick(ops, "flow out")?;
        }
        Ok(())
    }

    /// The latent through the aggregator: the next input row in lmc.x row 0, the history and the step's result row
    fn agg_fast(&self, ops: &Ops, s: &Session, f: &Fast) -> Result<()> {
        let g = ops.gpu.raw();
        let xb = self.axe.b.as_ref().ok_or_else(|| Error("x_embedder has no bias".into()))?;
        // SAFETY: y (64), the class row and x_embedder of the aggregator, two rows in dx.
        ffi::check(unsafe { (f.k.agg_in)(g, self.cls.fp(), s.y.fp(), self.axe.w.ptr(), xb.fp(), f.dx.fp()) }, "silo aggregator rows")?;
            f.tick(ops, "agg in")?;
        self.blocks_fast(ops, f, &self.agg, 2, 2)?;
        f.gemv(ops, f.dx.fp(), 1, &self.afin, s.lmc.x.fp(), HID, NORM, Some((&self.anorm, 1e-6)))?;
            f.tick(ops, "agg out")?;
        // SAFETY: y, hist (64) and the result row (66).
        ffi::check(unsafe { (f.k.finish)(g, s.y.fp(), s.hist.fp(), f.res.fp()) }, "silo finish")
    }

    /// `step` on the silo's kernels (see the module's text)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_fast(&self, ops: &Ops, nsd: &Nsd, s: &Session, f: &Fast, n: usize, p0: usize, noise: &[f32], cfg: f32, teacher: Option<&[f32]>,
                            trace: Option<&mut Trace>) -> Result<(Vec<f32>, f32)> {
        let g = &ops.gpu;
        let mut b = f32_bytes(noise);
        b.extend_from_slice(&(p0 as i32).to_le_bytes());
        f.wr.write_async(0, &b)?;
        let direct = teacher.is_some() || trace.is_some() || !f.use_graph;
        let mut guard = f.graphs.lock().map_err(|_| Error("ming3: the graph state is poisoned".into()))?;
        let gr = &mut *guard;
        if gr.cfg != cfg && (!gr.lm.is_null() || !gr.tail.is_null()) {
            for h in [&mut gr.lm, &mut gr.tail] {
                if !h.is_null() {
                    // SAFETY: executable graphs this silo made; no step is in flight (each ends in a wait).
                    unsafe { (f.k.graph_free)(*h) };
                    *h = std::ptr::null_mut();
                }
            }
        }
        gr.cfg = cfg;
        // the language model: the prompt's pass on the shared kernels (its last row's residual to row 0, where the decode
        // keeps its row), a decode step on the silo's
        if n > 1 {
            self.lm.run(ops, nsd, &s.lmc, pass_rows(n), p0, None)?;
            s.lmc.x.copy_within(0, &s.lmc.x, (n - 1) * HID * 4, HID * 4)?;
        } else if direct {
            self.lm_decode(ops, s, f)?;
        } else {
            if gr.lm.is_null() {
                gr.lm = f.record(ops, &|| self.lm_decode(ops, s, f))?;
            }
            f.launch(ops, gr.lm)?;
        }
        let mut made = None;
        if direct {
            if trace.is_some() {
                // SAFETY: row 0 of lmc.x (896), the final norm, zb (896).
                ffi::check(unsafe { (f.k.rms)(g.raw(), s.lmc.x.fp(), 1, HID as i64, self.lm.norm.fp(), self.lm.eps, f.zb.fp()) }, "silo rms")?;
            }
            self.flow_fast(ops, s, f, cfg)?;
            if trace.is_some() {
                g.sync()?;
                made = Some(s.y.to_f32()?);
            }
            if let Some(t) = teacher {
                s.y.write_async(0, &f32_bytes(t))?;
            }
            self.agg_fast(ops, s, f)?;
        } else {
            if gr.tail.is_null() {
                gr.tail = f.record(ops, &|| self.flow_fast(ops, s, f, cfg).and_then(|()| self.agg_fast(ops, s, f)))?;
            }
            f.launch(ops, gr.tail)?;
        }
        g.sync()?;
        let r = f.res.to_f32()?;
        let lat = r[..LATENT].to_vec();
        let p1 = {
            let m = r[LATENT].max(r[LATENT + 1]);
            let (a, b) = ((r[LATENT] - m).exp(), (r[LATENT + 1] - m).exp());
            b / (a + b)
        };
        if let Some(t) = trace {
            t.z = f.zb.to_f32()?;
            t.lat = made.unwrap_or_else(|| lat.clone());
            t.stop = vec![1.0 - p1, p1];
            t.agg = s.lmc.x.to_f32()?[..HID].to_vec();
        }
        Ok((lat, p1))
    }
}
