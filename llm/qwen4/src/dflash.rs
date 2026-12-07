//! The DFlash2 block drafter (NS_Q4_DFLASH; RadixArk/Qwen4-35B-A3B-Dflash2, a GGUF of it e.g. dzannotti/Qwen4-35B-A3B-DFlash2-GGUF):
//! 5 transformer layers of hidden 2048 that read the target's hidden states (the mean of the 4 hyper-connection streams after
//! layers 19, 23, 27, 31 and 35) as context and, from the pending token plus 7 mask tokens, guess the next 7 tokens in one
//! pass; a candidate selector (the head's top 16 a row, a rank-256 bilinear score between the previous pick and each
//! candidate) picks the path left to right.
//!
//!   context  taps (5 x 2048 a committed row) -> fc (10240 -> 2048) -> hidden_norm -> per layer K (norm + rope) and V -> the
//!            ring of its 2,048-position window (slot pos % 2064)
//!   block    8 rows at s .. s + 7: embed(x), embed(mask) x 7; per layer rms -> conv (prepare) -> q k v -> q / k norm + rope ->
//!            attention over the ring and the block's rows -> o -> conv (finish) + residual -> rms -> conv (prepare) -> gate /
//!            up -> silu x up -> down -> conv (finish) + residual
//!   select   final norm -> the target's head on rows 1 .. -> top 16 -> the walk
//!
//! Only committed rows enter the ring (a verify pass's kept rows, after it), so a rejected guess leaves nothing to undo.
//! The verify pass is the MTP drafter's (one pass of drafts + 1 rows, DeltaNet snapshots, rolled back to the rows kept):
//! the tokens are those without drafts.

use std::sync::Arc;

use nextsycl_core::{DevBuf, Gpu, Result};
use nextsycl_gguf::Gguf;

use super::{e, ffi, load_f32, load_mat, Mat, Qwen4, Session};

/// ring slots a layer: the 2,048-position window and slack
pub(super) const DF_RING: usize = 2064;
/// a block's rows: the pending token and 7 masks
pub(super) const DF_ROWS: usize = 8;
const RANK: usize = 256;

pub(super) struct DfLayer {
    attn_norm: DevBuf,
    ffn_norm: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    attn_base: DevBuf,
    ffn_base: DevBuf,
    attn_proj: Mat,
    ffn_proj: Mat,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    up: Mat,
    down: Mat,
}

pub(super) struct Dflash {
    fc: Mat,
    hnorm: DevBuf,
    onorm: DevBuf,
    layers: Vec<DfLayer>,
    sel_hidden: Mat,
    pred: DevBuf,
    succ: DevBuf,
    /// the target layers tapped (0-based: the output of layer l)
    pub(super) taps: Vec<usize>,
    mask_emb: Vec<f32>,
    /// guesses a step (NS_Q4_DFLASH_DRAFTS, 1 ..= 7)
    pub(super) drafts: usize,
    causal: bool,
    window: usize,
    n_head: usize,
    n_kv: usize,
    eps: f32,
    theta: f32,
    group: usize,
    ff: usize,
    /// the last pass's taps [rows][taps][n] (the rows of a prompt chunk or a verify pass)
    pub(super) tap_buf: DevBuf,
    pub(super) bytes: u64,
}

/// A session's drafter state: the ring of each layer ([kv heads][DF_RING][128] K and V) and the positions below `hi` it holds
pub(super) struct DfState {
    ring: Vec<(DevBuf, DevBuf)>,
    pub(super) hi: usize,
}

impl Dflash {
    /// The drafter's file, its tensors on the card; `mask_emb` the target's embedding of its mask token
    pub(super) fn load(path: &std::path::Path, gpu: &Arc<Gpu>, n: usize, chunk: usize, embed: &dyn Fn(u32) -> Result<Vec<f32>>) -> Result<Dflash> {
        let f = Gguf::open(path).map_err(|x| e(format!("{}: {}", path.display(), x.0)))?;
        let u = |k: &str| f.meta(&format!("dflash.{k}")).and_then(|v| v.as_u64()).map(|v| v as usize);
        let fl = |k: &str| f.meta(&format!("dflash.{k}")).and_then(|v| v.as_f64());
        if u("embedding_length") != Some(n) {
            return Err(e(format!("{}: not a drafter of hidden {n}", path.display())));
        }
        let nl = u("block_count").ok_or_else(|| e("dflash.block_count"))?;
        // (the file counts the hidden states as HF does: entry l + 1 is layer l's output)
        let taps: Vec<usize> = f
            .meta("dflash.target_layers")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize - 1).collect())
            .ok_or_else(|| e("dflash.target_layers"))?;
        let mask = f.meta("tokenizer.ggml.mask_token_id").and_then(|v| v.as_u64()).ok_or_else(|| e("mask token"))? as u32;
        let mut bytes = 0u64;
        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = format!("blk.{l}.");
            let m = |s: &str, b: &mut u64| load_mat(&f, gpu, &format!("{p}{s}"), b);
            layers.push(DfLayer {
                attn_norm: load_f32(&f, gpu, &format!("{p}attn_norm.weight"), n, &mut bytes)?,
                ffn_norm: load_f32(&f, gpu, &format!("{p}ffn_norm.weight"), n, &mut bytes)?,
                q_norm: load_f32(&f, gpu, &format!("{p}attn_q_norm.weight"), 128, &mut bytes)?,
                k_norm: load_f32(&f, gpu, &format!("{p}attn_k_norm.weight"), 128, &mut bytes)?,
                attn_base: load_f32(&f, gpu, &format!("{p}attn_conv_base"), 4 * n, &mut bytes)?,
                ffn_base: load_f32(&f, gpu, &format!("{p}ffn_conv_base"), 4 * n, &mut bytes)?,
                attn_proj: m("attn_conv_proj.weight", &mut bytes)?,
                ffn_proj: m("ffn_conv_proj.weight", &mut bytes)?,
                q: m("attn_q.weight", &mut bytes)?,
                k: m("attn_k.weight", &mut bytes)?,
                v: m("attn_v.weight", &mut bytes)?,
                o: m("attn_output.weight", &mut bytes)?,
                gate: m("ffn_gate.weight", &mut bytes)?,
                up: m("ffn_up.weight", &mut bytes)?,
                down: m("ffn_down.weight", &mut bytes)?,
            });
        }
        let raw = |name: &str, b: &mut u64| -> Result<DevBuf> {
            let t = super::tensor(&f, name)?;
            let r = super::load_raw(&f, t)?;
            let buf = DevBuf::new(gpu, r.len() + 64)?;
            buf.write(0, &r)?;
            *b += r.len() as u64;
            Ok(buf)
        };
        let pred = raw("selector_predecessor.weight", &mut bytes)?;
        let succ = raw("selector_successor.weight", &mut bytes)?;
        let n_head = u("attention.head_count").unwrap_or(16);
        let n_kv = u("attention.head_count_kv").unwrap_or(2);
        let ff = layers.first().map_or(0, |l| l.gate.rows);
        let drafts = super::env_f64("NS_Q4_DFLASH_DRAFTS").map_or(DF_ROWS - 1, |v| v as usize).clamp(1, DF_ROWS - 1);
        let tap_buf = DevBuf::new(gpu, chunk.max(DF_ROWS) * taps.len() * n * 4)?;
        Ok(Dflash {
            fc: load_mat(&f, gpu, "fc.weight", &mut bytes)?,
            hnorm: load_f32(&f, gpu, "enc.output_norm.weight", n, &mut bytes)?,
            onorm: load_f32(&f, gpu, "output_norm.weight", n, &mut bytes)?,
            sel_hidden: load_mat(&f, gpu, "selector_hidden.weight", &mut bytes)?,
            pred,
            succ,
            mask_emb: embed(mask)?,
            drafts,
            causal: super::env_str("NS_Q4_DFLASH_CAUSAL").is_some_and(|v| v != "0"),
            window: u("attention.sliding_window").unwrap_or(2048),
            n_head,
            n_kv,
            eps: fl("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            theta: fl("rope.freq_base").unwrap_or(1e7) as f32,
            group: u("conv_group_size").unwrap_or(16),
            ff,
            bytes: bytes + tap_buf.len as u64,
            tap_buf,
            taps,
            layers,
        })
    }

    pub(super) fn state(&self, gpu: &Arc<Gpu>) -> Result<DfState> {
        let per = self.n_kv * DF_RING * 128 * 4;
        let ring = (0..self.layers.len())
            .map(|_| {
                let (k, v) = (DevBuf::new(gpu, per)?, DevBuf::new(gpu, per)?);
                k.fill(0)?;
                v.fill(0)?;
                Ok((k, v))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DfState { ring, hi: 0 })
    }

    pub(super) fn state_bytes(&self) -> usize {
        self.layers.len() * 2 * self.n_kv * DF_RING * 128 * 4
    }
}

impl<'g> Qwen4<'g> {
    fn dfk(&self) -> Result<&ffi::DFlash> {
        self.k.silo.as_ref().and_then(|s| s.dflash.as_ref()).ok_or_else(|| e("the silo has no DFlash2 kernels"))
    }

    /// rms norm of `rows` rows of n with weight w
    fn df_rms(&self, x: *const f32, w: &DevBuf, out: *mut f32, rows: usize, eps: f32) -> Result<()> {
        // SAFETY: x / out rows * n floats, w n.
        ffi::check(unsafe { (self.k.hc_norm)(self.raw(), x, w.fp(), out, rows as i64, 1, self.g.n_embd as i64, eps) }, "df rms")
    }

    /// After a pass's layers: the taps of rows [r0, r0 + n) of the pass (tap_buf) into the ring as positions p0 .. (only the
    /// window's last rows matter: older ones are skipped)
    pub(super) fn df_context(&self, s: &mut Session, r0: usize, n_rows: usize, p0: usize) -> Result<()> {
        let (Some(d), Some(st)) = (self.dflash.as_ref(), s.df.as_mut()) else { return Ok(()) };
        if n_rows == 0 {
            return Ok(());
        }
        let k = self.dfk()?;
        let n = self.g.n_embd;
        let nt = d.taps.len();
        let skip = n_rows.saturating_sub(DF_RING - DF_ROWS);
        let (r0, rows, p0) = (r0 + skip, n_rows - skip, p0 + skip);
        let ar = self.ar();
        let mk = ar.mark();
        let raw = self.raw();
        // SAFETY: tap_buf holds the pass's rows of nt * n floats.
        let x = unsafe { d.tap_buf.fp().add(r0 * nt * n) };
        let y = ar.f32(rows * n)?;
        self.prod(d.fc.ty, d.fc.ptr(), d.fc.rows, d.fc.cols, x, rows, y.fp())?;
        let xn = ar.f32(rows * n)?;
        self.df_rms(y.fp(), &d.hnorm, xn.fp(), rows, d.eps)?;
        let kv = d.n_kv * 128;
        let kb = ar.f32(rows * kv)?;
        let vb = ar.f32(rows * kv)?;
        let kn = ar.f32(rows * kv)?;
        for (l, (kr, vr)) in d.layers.iter().zip(&st.ring) {
            self.prod(l.k.ty, l.k.ptr(), l.k.rows, l.k.cols, xn.fp(), rows, kb.fp())?;
            self.prod(l.v.ty, l.v.ptr(), l.v.rows, l.v.cols, xn.fp(), rows, vb.fp())?;
            // SAFETY: kb / kn rows of kv floats, the norm 128; the rings [kv heads][DF_RING][128].
            unsafe {
                ffi::check((self.k.qk_norm_rope)(raw, kb.fp(), kv as i64, 128, kn.fp(), kv as i64, rows as i64, d.n_kv as i64, 128, l.k_norm.fp(), d.eps, 128, d.theta, p0 as i64), "df k rope")?;
                ffi::check((k.ring)(raw, kn.fp(), vb.fp(), rows as i64, d.n_kv as i64, p0 as i64, kr.fp(), vr.fp(), DF_RING as i64), "df ring")?;
            }
        }
        ar.rewind(mk);
        st.hi = st.hi.max(p0 + rows);
        Ok(())
    }

    /// The drafter's `nd` guesses after the pending token x at s.pos (its context up to s.pos already in the ring): one
    /// block pass, the selector's walk on the card, the guesses read back
    pub(super) fn df_draft(&self, s: &mut Session, x: u32, nd: usize) -> Result<Vec<u32>> {
        let _w = self.work.lock().unwrap();
        let d = self.dflash.as_ref().ok_or_else(|| e("no dflash"))?;
        let st = s.df.as_ref().ok_or_else(|| e("no dflash state"))?;
        let k = self.dfk()?;
        let (n, r) = (self.g.n_embd, DF_ROWS);
        let p = s.pos;
        let raw = self.raw();
        let ar = self.ar();
        ar.reset();
        let mut emb = self.embed(&[x])?;
        for _ in 1..r {
            emb.extend_from_slice(&d.mask_emb);
        }
        let h = ar.f32(r * n)?;
        // SAFETY: plain floats as bytes.
        h.write_async(0, unsafe { std::slice::from_raw_parts(emb.as_ptr().cast::<u8>(), emb.len() * 4) })?;
        let (hq, kv) = (d.n_head * 128, d.n_kv * 128);
        let xn = ar.f32(r * n)?;
        let xc = ar.f32(r * n)?;
        let dy = ar.f32(r * 512)?;
        let q = ar.f32(r * hq)?;
        let qn = ar.f32(r * hq)?;
        let kb = ar.f32(r * kv)?;
        let kn = ar.f32(r * kv)?;
        let vb = ar.f32(r * kv)?;
        let att = ar.f32(r * hq)?;
        let o = ar.f32(r * n)?;
        let g1 = ar.f32(r * d.ff)?;
        let u1 = ar.f32(r * d.ff)?;
        let pr = |m: &Mat, x: *const f32, y: *mut f32| self.prod(m.ty, m.ptr(), m.rows, m.cols, x, r, y);
        let dyn_w = d.layers.first().map_or(512, |l| l.attn_proj.rows);
        let half = dyn_w / 2;
        self.df_rms(h.fp(), &d.layers[0].attn_norm, xn.fp(), r, d.eps)?;
        for (li, l) in d.layers.iter().enumerate() {
            let (kr, vr) = &st.ring[li];
            // SAFETY: the buffers as allocated above (r rows each); the bases [2][2][n].
            unsafe {
                pr(&l.attn_proj, xn.fp(), dy.fp())?;
                ffi::check((k.conv)(raw, xn.fp(), dy.fp(), dyn_w as i64, l.attn_base.fp(), std::ptr::null_mut(), xc.fp(), r as i64, n as i64, d.group as i64), "df conv")?;
                pr(&l.q, xc.fp(), q.fp())?;
                pr(&l.k, xc.fp(), kb.fp())?;
                pr(&l.v, xc.fp(), vb.fp())?;
                ffi::check((self.k.qk_norm_rope)(raw, q.fp(), hq as i64, 128, qn.fp(), hq as i64, r as i64, d.n_head as i64, 128, l.q_norm.fp(), d.eps, 128, d.theta, p as i64), "df q rope")?;
                ffi::check((self.k.qk_norm_rope)(raw, kb.fp(), kv as i64, 128, kn.fp(), kv as i64, r as i64, d.n_kv as i64, 128, l.k_norm.fp(), d.eps, 128, d.theta, p as i64), "df k rope")?;
                ffi::check(
                    (k.attn)(raw, qn.fp(), kr.fp(), vr.fp(), DF_RING as i64, kn.fp(), vb.fp(), r as i64, d.n_head as i64, d.n_kv as i64, p as i64, d.window as i64, i32::from(d.causal), att.fp()),
                    "df attn",
                )?;
                pr(&l.o, att.fp(), o.fp())?;
                ffi::check((k.conv)(raw, o.fp(), dy.fp().add(half), dyn_w as i64, l.attn_base.fp().add(2 * n), h.fp(), std::ptr::null_mut(), r as i64, n as i64, d.group as i64), "df conv")?;
                self.df_rms(h.fp(), &l.ffn_norm, xn.fp(), r, d.eps)?;
                pr(&l.ffn_proj, xn.fp(), dy.fp())?;
                ffi::check((k.conv)(raw, xn.fp(), dy.fp(), dyn_w as i64, l.ffn_base.fp(), std::ptr::null_mut(), xc.fp(), r as i64, n as i64, d.group as i64), "df conv")?;
                pr(&l.gate, xc.fp(), g1.fp())?;
                pr(&l.up, xc.fp(), u1.fp())?;
                ffi::check((k.swiglu)(raw, g1.fp(), u1.fp(), g1.fp(), (r * d.ff) as i64), "df swiglu")?;
                pr(&l.down, g1.fp(), o.fp())?;
                ffi::check((k.conv)(raw, o.fp(), dy.fp().add(half), dyn_w as i64, l.ffn_base.fp().add(2 * n), h.fp(), std::ptr::null_mut(), r as i64, n as i64, d.group as i64), "df conv")?;
            }
            let next = d.layers.get(li + 1).map_or(&d.onorm, |x| &x.attn_norm);
            self.df_rms(h.fp(), next, xn.fp(), r, d.eps)?;
        }
        // rows 1 .. nd: the target's head (whole), the top 16, the selector
        let v = self.g.n_vocab;
        let o2 = &self.output;
        // SAFETY: xn's rows 1 .. nd.
        let rows1 = unsafe { xn.fp().add(n) };
        let lg = ar.f32(nd * v)?;
        self.prod(o2.ty, o2.ptr(), o2.rows, o2.cols, rows1, nd, lg.fp())?;
        let tv = ar.f32(nd * 16)?;
        let ti = ar.bytes(nd * 16 * 4)?;
        let scratch = ar.bytes(nd * 64 * 16 * 8)?;
        let hp = ar.f32(nd * RANK)?;
        self.prod(d.sel_hidden.ty, d.sel_hidden.ptr(), d.sel_hidden.rows, d.sel_hidden.cols, rows1, nd, hp.fp())?;
        let out = ar.bytes(nd * 8)?;
        // SAFETY: lg nd rows of v logits, tv / ti nd x 16, scratch nd x 8 KiB, hp nd x 256; out nd ids then nd probabilities.
        unsafe {
            ffi::check((k.topk)(raw, lg.fp(), v as i64, nd as i64, scratch.ptr(), tv.fp(), ti.ptr().cast()), "df topk")?;
            ffi::check(
                (k.select)(raw, hp.fp(), tv.fp(), ti.ptr().cast(), std::ptr::null(), d.pred.ptr(), d.succ.ptr(), nd as i64, x as i32, out.ptr().cast(), out.ptr().cast::<f32>().add(nd)),
                "df select",
            )?;
        }
        let mut b = vec![0u8; nd * 4];
        out.read(0, &mut b)?;
        Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]).min(v as u32 - 1)).collect())
    }

    /// The pass's taps (`tap_buf` rows [t]) after layer l when it is one the drafter reads
    pub(super) fn df_tap(&self, s: &Session, l: usize, r: &DevBuf, t: usize) -> Result<()> {
        let (Some(d), Some(_)) = (self.dflash.as_ref(), s.df.as_ref()) else { return Ok(()) };
        let Some(slot) = d.taps.iter().position(|x| *x == l) else { return Ok(()) };
        if t * d.taps.len() * self.g.n_embd * 4 > d.tap_buf.len {
            return Err(e("a pass longer than the drafter's tap buffer"));
        }
        let k = self.dfk()?;
        // SAFETY: r t * 4 * n floats, tap_buf t * taps * n.
        ffi::check(unsafe { (k.tap)(self.raw(), r.fp(), t as i64, self.g.hc as i64, self.g.n_embd as i64, d.tap_buf.fp(), d.taps.len() as i64, slot as i64) }, "df tap")
    }
}
