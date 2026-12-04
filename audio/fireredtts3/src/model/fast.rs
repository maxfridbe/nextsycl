//! The silo's path (kernels/audio/fireredtts3/silo): a patch on the device without the host in between. Everything a patch
//! needs from the one before it stays in device memory - the flow head's rows (the history shifts up, the noise comes
//! in), the backbone's last three rows through `dit_head` (a ring), the backbone's position - so the work is two
//! command graphs, recorded once and replayed for every patch of every request:
//!
//! ```text
//!   graph 1: the flow head's start (history, noise), the backbone's newest row through dit_head into the ring,
//!            10 guided evaluations with their Euler steps                                       -> the patch
//!   graph 2: the patch through the patch encoder, one backbone step (the silo's five launches a layer)  -> its row
//! ```
//!
//! The host writes the noise, launches both and reads the patch and the backbone's row (for the stop head). A check's
//! teacher-forced patch is written between them. The buffers are sized once (`cap` rows of prompt, up to `max` patches)
//! and kept, so the graphs' pointers stay valid across sentences; a longer prompt rebuilds them.

use std::ffi::c_void;

use super::*;
use crate::ops::Kern;

pub struct Fast {
    kern: Kern,
    s: Session,
    cap: usize,
    pos: DevBuf,
    part: DevBuf,
    counters: DevBuf,
    noise: DevBuf,
    /// [3 zero rows, the recording's backbone rows]: the flow head's first conditions
    bcz: DevBuf,
    g1: *mut c_void,
    g2: *mut c_void,
    /// a patch has run unrecorded (the products' primitives are made): the graphs can be recorded
    primed: bool,
    /// what the graphs were recorded for: the modulation table, its times, the guidance
    key: Option<(usize, Vec<f32>, u32)>,
    graph: bool,
}

// SAFETY: the graphs are opaque handles of this GPU's queue, used under the engine's lock.
unsafe impl Send for Fast {}

impl Drop for Fast {
    fn drop(&mut self) {
        let _ = self.s.bb.out.gpu().sync();
        self.kern.free(self.g1);
        self.kern.free(self.g2);
    }
}

impl Fast {
    /// Buffers for prompts of up to `cap` rows and `max` patches
    pub fn new(m: &Model, ops: &Ops, kern: Kern, cap: usize, max: usize, graph: bool) -> Result<Fast> {
        let g = &ops.gpu;
        let s = m.session(ops, cap, cap, max)?;
        let (scratch, keys) = m.base.step_scratch(&kern);
        let counters = DevBuf::new(g, keys)?;
        counters.fill(0)?;
        let fast = Fast {
            kern,
            cap,
            pos: DevBuf::new(g, 4)?,
            part: DevBuf::f32(g, scratch.max(1))?,
            counters,
            noise: DevBuf::f32(g, PATCH * FEAT)?,
            bcz: DevBuf::f32(g, (cap + 3) * LLM)?,
            s,
            g1: std::ptr::null_mut(),
            g2: std::ptr::null_mut(),
            primed: false,
            key: None,
            graph,
        };
        Ok(fast)
    }

    /// Rows of prompt it was sized for
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// The prompt through the backbone (see `Model::prefill`) and the state a patch starts from
    pub fn start(&mut self, m: &Model, ops: &Ops, nsd: &Nsd, emb: &[f32], lat: &[f32], spk: &[f32]) -> Result<()> {
        let l = emb.len() / LLM;
        let p = lat.len() / (PATCH * FEAT);
        let n = 1 + l + p;
        if n > self.cap || p == 0 {
            return Err(Error(format!("a prompt of {n} rows, {p} patches; sized for {}", self.cap)));
        }
        self.s.n = n;
        self.counters.fill(0)?;
        m.prefill(ops, nsd, &mut self.s, emb, lat, spk)?;
        m.set_speaker(ops, nsd, &self.s)?;
        let s = &self.s;
        // the flow head's conditions: rows [p - 2, p + 1) of [2 zero rows, the recording's p rows] through dit_head; the
        // backbone's newest row (the last of them) is the first the graph pushes
        self.bcz.fill(0)?;
        self.bcz.copy_within(3 * LLM * 4, &s.bb.out, (n - p) * LLM * 4, p * LLM * 4)?;
        m.dit_head.apply(ops, nsd, fp(&self.bcz, (p - 1) * LLM), 3, &s.xh, s.bb3.fp())?;
        s.bb.out.copy_within(0, &s.bb.out, (n - 1) * LLM * 4, LLM * 4)?;
        // the flow head's history: the last 8 latents, as xt's rows 4.. (the graph shifts them up)
        s.dw.xt.copy_within(PATCH * FEAT * 4, &s.lat, (s.lat_n - HIST) * FEAT * 4, HIST * FEAT * 4)?;
        self.pos.write(0, &(n as i32).to_le_bytes())?;
        Ok(())
    }

    /// The backbone's row of its last step on the host (row 0: the stop head's input)
    pub fn row(&self, m: &Model) -> Result<Vec<f32>> {
        m.row(&self.s, 0)
    }

    /// One patch [4 x 64] from `noise` (patch-major) and the backbone's step with it fed back (`forced`: a check's patch fed
    /// back in place of the made one)
    #[allow(clippy::too_many_arguments)]
    pub fn patch(&mut self, m: &Model, ops: &Ops, nsd: &Nsd, mods: &Mods, cfg: f32, noise: &[f32], forced: Option<&[f32]>) -> Result<Vec<f32>> {
        self.noise.write(0, &crate::talker_bytes(noise))?;
        let key = (mods.table.ptr() as usize, mods.t.clone(), cfg.to_bits());
        if self.key.as_ref() != Some(&key) {
            ops.gpu.sync()?;
            self.kern.free(self.g1);
            self.kern.free(self.g2);
            self.g1 = std::ptr::null_mut();
            self.g2 = std::ptr::null_mut();
            self.key = Some(key);
        }
        if self.graph && self.primed && self.g1.is_null() {
            let (k, this) = (self.kern.clone(), &*self);
            let g1 = k.record(&mut || this.flow_ops(m, ops, nsd, mods, cfg));
            let g2 = g1.as_ref().ok().map(|_| k.record(&mut || this.adv_ops(m, ops, nsd)));
            match (g1, g2) {
                (Ok(a), Some(Ok(b))) => {
                    self.g1 = a;
                    self.g2 = b;
                }
                (a, b) => {
                    k.free(a.as_ref().copied().unwrap_or(std::ptr::null_mut()));
                    k.free(b.as_ref().and_then(|r| r.as_ref().ok().copied()).unwrap_or(std::ptr::null_mut()));
                    eprintln!("fireredtts3: the patch's graphs did not record; running them unrecorded");
                    self.graph = false;
                }
            }
        }
        let tail = HIST * FEAT * 4;
        let mut made = None;
        if self.g1.is_null() {
            self.flow_ops(m, ops, nsd, mods, cfg)?;
            if let Some(f) = forced {
                made = Some(self.read_patch()?);
                self.s.dw.xt.write(tail, &crate::talker_bytes(f))?;
            }
            self.adv_ops(m, ops, nsd)?;
        } else {
            self.kern.launch(self.g1)?;
            if let Some(f) = forced {
                made = Some(self.read_patch()?);
                self.s.dw.xt.write(tail, &crate::talker_bytes(f))?;
            }
            self.kern.launch(self.g2)?;
        }
        self.primed = true;
        match made {
            Some(p) => Ok(p),
            None => self.read_patch(),
        }
    }

    /// The flow head's patch (xt's last rows), waiting for the work queued
    fn read_patch(&self) -> Result<Vec<f32>> {
        let mut b = vec![0u8; PATCH * FEAT * 4];
        self.s.dw.xt.read(HIST * FEAT * 4, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// Graph 1's work queued
    fn flow_ops(&self, m: &Model, ops: &Ops, nsd: &Nsd, mods: &Mods, cfg: f32) -> Result<()> {
        let (s, d) = (&self.s, &self.s.dw);
        self.kern.flow_in(d.xt.fp(), self.noise.fp(), DIT_LAYERS_ROWS, HIST, FEAT)?;
        self.kern.ring_push(s.bb3.fp(), 3, HID)?;
        m.dit_head.apply(ops, nsd, s.bb.out.fp(), 1, &s.xh, fp(&s.bb3, 2 * HID))?;
        for i in 0..mods.t.len() - 1 {
            m.dit.forward_fast(ops, nsd, &self.kern, d, mods, i, &s.bb3, &s.spk_d)?;
            ops.euler(d.xt.fp(), m.dit.velocity(d).fp(), DIT_LAYERS_ROWS, PATCH, FEAT, mods.t[i + 1] - mods.t[i], cfg)?;
        }
        Ok(())
    }

    /// Graph 2's work queued
    fn adv_ops(&self, m: &Model, ops: &Ops, nsd: &Nsd) -> Result<()> {
        let (s, d) = (&self.s, &self.s.dw);
        m.pe.forward(ops, nsd, &s.pe1, fp(&d.xt, HIST * FEAT), 1, s.bb.x.fp())?;
        m.base.step(nsd, &self.kern, &s.bb, &self.pos, &self.part, &self.counters)
    }
}
