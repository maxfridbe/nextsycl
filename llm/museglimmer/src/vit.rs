//! The vision tower on the card (the model's mmproj file: Meta's ViT, 50 blocks of 1536, the adapter to the trunk's 6,656;
//! `vision.rs` has the host half and the layout). Its weights are read from the file (the page cache) a matrix at a time
//! into the prompt arena in their stored blocks and expanded to half there, so the tower costs no VRAM between pictures
//! beyond the arena the prompt passes have. The products are the shared half GEMMs (oneMKL), the attention batched float32
//! products with a row softmax (a block of rows at a time, inside each window of 32 x 32 patches or over the whole
//! picture), the rest small kernels of the engine's own (mg.cpp); a picture's rows come back to the host (float32,
//! [span][6656]) and are kept with the picture, so a later pass over the same ids writes them over the embedding rows
//! without running the tower again.

use std::sync::Arc;
use std::time::Instant;

use nextsycl_core::{DevBuf, Result};

use super::{e, ffi, MuseGlimmer};
use crate::vision;

/// The arena a picture of `n` patches needs: its six streams of rows (x, h, q, k, v, the heads' keys), the inputs, and the
/// largest matrix in half with its row blocks (`VIT_FIXED`)
pub(crate) fn vit_bytes(c: &vision::Cfg, n: usize) -> usize {
    const VIT_FIXED: usize = 160 << 20;
    n * (c.dim * 6 + 3 * c.patch * c.patch) * 4 + VIT_FIXED
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl MuseGlimmer<'_> {
    /// The rows of every picture among `tokens` made (`image_rows`)
    pub(crate) fn image_rows_for(&self, tokens: &[u32]) -> Result<()> {
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's span, and no vision tower (NS_MG_VISION: the model's mmproj file)"))?;
        let mut seen = Vec::new();
        for &t in tokens.iter().filter(|t| vision::is_image(**t)) {
            let key = vision::key_of(t);
            if !seen.contains(&key) {
                seen.push(key);
                self.image_rows(&*vis.image(t)?)?;
            }
        }
        Ok(())
    }

    /// A picture's input rows [span][n_embd]: the vision tower over its patches, kept with the picture once made. Runs on
    /// the first layer's GPU in its prompt arena (reset first: the caller holds the work lock and has nothing in it)
    pub(crate) fn image_rows(&self, img: &vision::Img) -> Result<Arc<Vec<f32>>> {
        if let Some(r) = img.rows.lock().unwrap().as_ref() {
            return Ok(r.clone());
        }
        let vis = self.vision.as_ref().ok_or_else(|| e("a picture's span, and no vision tower"))?;
        let px = img.patches.lock().unwrap().clone().ok_or_else(|| e("a picture without its patches"))?;
        let t0 = Instant::now();
        let (c, pl, k) = (&vis.cfg, img.plan, self.k);
        let (n, dim, nh, ff) = (pl.n(), c.dim, c.heads, c.ff);
        let hd = dim / nh;
        let kp = 3 * c.patch * c.patch;
        let dev = self.layer_dev[0];
        self.on(dev);
        let a = &self.devs[dev].arena;
        a.reset();
        let raw = self.devs[dev].gpu.raw();
        if a.len() < vit_bytes(c, n) {
            return Err(e(format!("a picture of {n} patches needs {} MiB of the prompt arena ({} MiB): NS_MG_IMAGE_TOKENS lower", vit_bytes(c, n) >> 20, a.len() >> 20)));
        }
        // NS_MG_VISION_F32=1: the matrices and products in float32 (a check of the half path; slower, more memory)
        let f32w = std::env::var("NS_MG_VISION_F32").is_ok_and(|v| v == "1");
        // a matrix in half (float32): its stored blocks read into the arena, expanded there (the caller rewinds)
        let half = |name: &str, rows: usize, cols: usize| -> Result<DevBuf> {
            let t = vis.file.tensor(name).ok_or_else(|| e(format!("the vision file has no {name}")))?;
            if t.dims().iter().product::<u64>() as usize != rows * cols {
                return Err(e(format!("{name}: {:?}, {rows} x {cols} expected", t.dims())));
            }
            let b = vis.file.read(t).map_err(|x| e(x.0))?;
            let src = a.bytes(b.len())?;
            src.write(0, &b)?;
            let h = a.bytes(rows * cols * if f32w { 4 } else { 2 })?;
            // SAFETY: src holds the tensor's blocks, h rows x cols halfs (floats).
            ffi::check(unsafe {
                if f32w { (k.expand_f32)(raw, t.ty.code() as i32, src.ptr(), (rows * cols) as i64, h.fp()) } else { (k.expand_f16)(raw, t.ty.code() as i32, src.ptr(), (rows * cols) as i64, h.ptr().cast()) }
            }, name)?;
            Ok(h)
        };
        let float = |name: &str, len: usize| -> Result<DevBuf> {
            let v = vision::floats(&vis.file, name)?;
            if v.len() != len {
                return Err(e(format!("{name}: {} values, {len} expected", v.len())));
            }
            let d = a.f32(len)?;
            d.write(0, &f32_bytes(&v))?;
            Ok(d)
        };
        // y [rows, nn] = x [rows, kk] . w^T (+ bias, then act), w half [nn, kk]; x's rows go to half scaled into its range
        // (a few patches carry activations past 65,504 in the later blocks) and the product's rows are scaled back
        let lin = |x: &DevBuf, rows: usize, kk: usize, w: &DevBuf, nn: usize, b: Option<&DevBuf>, act: i32, y: &DevBuf| -> Result<()> {
            if f32w {
                // SAFETY: y [rows, nn] = x . w^T in float32, then the bias and act.
                unsafe {
                    ffi::check((k.gemm)(raw, rows as i64, nn as i64, kk as i64, x.fp(), kk as i64, w.fp(), y.fp(), nn as i64, 0), "vit gemm f32")?;
                    ffi::check((k.bias_act)(raw, y.fp(), std::ptr::null(), b.map_or(std::ptr::null(), |b| b.fp()), rows as i64, nn as i64, act), "vit bias")?;
                }
                return Ok(());
            }
            let m = a.mark();
            let xh = a.bytes(rows * kk * 2)?;
            let mul = a.f32(rows)?;
            // SAFETY: x [rows, kk] float32 -> half and its row scales; y [rows, nn] = xh . w^T; then y's scales, bias and act.
            unsafe {
                ffi::check((k.to_f16_rows)(raw, x.fp(), xh.ptr().cast(), mul.fp(), rows as i64, kk as i64), "vit to half")?;
                ffi::check((k.gemm_f16)(raw, rows as i64, nn as i64, kk as i64, xh.ptr().cast(), kk as i64, w.ptr().cast(), y.fp(), nn as i64, 0), "vit gemm")?;
                ffi::check((k.bias_act)(raw, y.fp(), mul.fp(), b.map_or(std::ptr::null(), |b| b.fp()), rows as i64, nn as i64, act), "vit bias")?;
            }
            a.rewind(m);
            Ok(())
        };
        let ln = |x: &DevBuf, w: &DevBuf, b: &DevBuf, y: &DevBuf, rows: usize| -> Result<()> {
            // SAFETY: rows of dim floats each.
            ffi::check(unsafe { (k.layer_norm)(raw, x.fp(), w.fp(), b.fp(), y.fp(), rows as i64, dim as i64, c.eps) }, "vit norm")
        };
        let add = |y: &DevBuf, x: &DevBuf, len: usize| -> Result<()> {
            // SAFETY: len floats each.
            ffi::check(unsafe { (k.add)(raw, y.fp(), x.fp(), len as i64) }, "vit add")
        };
        // NS_MG_VISION_DUMP=PREFIX: the stream after the embedding and some blocks, and the rows, as raw float32
        let dump = std::env::var("NS_MG_VISION_DUMP").ok();
        let tap = |name: &str, d: &DevBuf, len: usize| -> Result<()> {
            if let Some(pre) = &dump {
                let v = d.view(0, len * 4)?.to_f32()?;
                std::fs::write(format!("{pre}.{name}.f32"), f32_bytes(&v)).map_err(|x| e(format!("NS_MG_VISION_DUMP: {x}")))?;
            }
            Ok(())
        };
        let (perm, lens) = vision::windows(&pl, c.grid);
        let mut inv = vec![0i32; n];
        for (i, &o) in perm.iter().enumerate() {
            inv[o as usize] = i as i32;
        }
        let units = vision::units(&pl, c.merge);
        let x = a.f32(n * dim)?;
        let h = a.f32(n * dim)?;
        let q = a.f32(n * dim)?;
        let kk = a.f32(n * dim)?;
        let v = a.f32(n * dim)?;
        let kh = a.f32(n * dim)?;
        let up = |vals: &[i32]| -> Result<DevBuf> {
            let d = a.bytes(vals.len() * 4)?;
            d.write(0, &i32_bytes(vals))?;
            Ok(d)
        };
        let (perm_d, inv_d, units_d) = (up(&perm)?, up(&inv)?, up(&units)?);
        let cs = a.f32(n * hd)?;
        cs.write(0, &f32_bytes(&vision::rotary(&pl, c, &perm)))?;
        // the patches: one product with both temporal kernels summed (one picture), the learned positions; then the rows in
        // window order and the pre norm
        {
            let m = a.mark();
            let mut w = vision::floats(&vis.file, "v.patch_embd.weight")?;
            if vis.file.tensor("v.patch_embd.weight.1").is_some() {
                for (p, q) in w.iter_mut().zip(vision::floats(&vis.file, "v.patch_embd.weight.1")?) {
                    *p += q;
                }
            }
            if w.len() != dim * kp {
                return Err(e(format!("v.patch_embd.weight: {} values, {} expected", w.len(), dim * kp)));
            }
            let wf = a.f32(w.len())?;
            wf.write(0, &f32_bytes(&w))?;
            let pw = a.bytes(w.len() * 2)?;
            // SAFETY: wf float32 -> pw half, dim x kp.
            ffi::check(unsafe { (k.to_f16)(raw, wf.fp(), pw.ptr().cast(), w.len() as i64) }, "vit kernel to half")?;
            let xin = a.f32(n * kp)?;
            xin.write(0, &f32_bytes(&px))?;
            lin(&xin, n, kp, if f32w { &wf } else { &pw }, dim, None, 0, &h)?;
            let pe = a.f32(n * dim)?;
            pe.write(0, &f32_bytes(&vision::positions(&vis.table, &pl, c)))?;
            add(&h, &pe, n * dim)?;
            tap("embed", &h, n * dim)?;
            // SAFETY: h [n][dim] rows gathered by perm into q.
            ffi::check(unsafe { (k.gather)(raw, h.fp(), perm_d.ptr().cast(), q.fp(), n as i64, dim as i64) }, "vit windows")?;
            let (w0, b0) = (float("v.pre_ln.weight", dim)?, float("v.pre_ln.bias", dim)?);
            ln(&q, &w0, &b0, &x, n)?;
            a.rewind(m);
        }
        let lm = a.mark();
        let scale = 1.0 / (hd as f32).sqrt();
        // the largest attention span (a window, or the whole picture)
        let global = |l: usize| l + 1 == c.layers || (l + 1).is_multiple_of(4);
        for l in 0..c.layers {
            a.rewind(lm);
            let p = |s: &str| format!("v.blk.{l}.{s}");
            let (n1w, n1b) = (float(&p("ln1.weight"), dim)?, float(&p("ln1.bias"), dim)?);
            let (n2w, n2b) = (float(&p("ln2.weight"), dim)?, float(&p("ln2.bias"), dim)?);
            let (bq, bk, bv, bo) = (float(&p("attn_q.bias"), dim)?, float(&p("attn_k.bias"), dim)?, float(&p("attn_v.bias"), dim)?, float(&p("attn_out.bias"), dim)?);
            let (bu, bd) = (float(&p("ffn_up.bias"), ff)?, float(&p("ffn_down.bias"), dim)?);
            ln(&x, &n1w, &n1b, &h, n)?;
            for (name, b, y) in [("attn_q.weight", &bq, &q), ("attn_k.weight", &bk, &kk), ("attn_v.weight", &bv, &v)] {
                let m = a.mark();
                let w = half(&p(name), dim, dim)?;
                lin(&h, n, dim, &w, dim, Some(b), 0, y)?;
                a.rewind(m);
            }
            // SAFETY: q, kk [n][dim] turned in place by cs [n][hd / 2][2]; kk's heads into kh [nh][n][hd].
            unsafe {
                ffi::check((k.vit_rope)(raw, q.fp(), dim as i64, n as i64, nh as i64, hd as i64, cs.fp()), "vit rope q")?;
                ffi::check((k.vit_rope)(raw, kk.fp(), dim as i64, n as i64, nh as i64, hd as i64, cs.fp()), "vit rope k")?;
                ffi::check((k.vit_heads)(raw, kk.fp(), kh.fp(), n as i64, nh as i64, hd as i64, 0), "vit heads")?;
            }
            // the spans attended: each window, or the whole picture
            let spans: Vec<(usize, usize)> = if global(l) {
                vec![(0, n)]
            } else {
                let mut off = 0;
                lens.iter().map(|&s| {
                    off += s;
                    (off - s, s)
                }).collect()
            };
            let smax = spans.iter().map(|s| s.1).max().unwrap_or(1);
            let bm = a.mark();
            let left = a.len().saturating_sub(bm + (4 << 20));
            let rb = (left / (4 * nh * (smax + hd))).clamp(1, smax);
            let sc = a.f32(nh * rb * smax)?;
            let ob = a.f32(nh * rb * hd)?;
            for &(off, s) in &spans {
                for r0 in (0..s).step_by(rb) {
                    let r = rb.min(s - r0);
                    let row = off + r0;
                    // per head: scores = q (its columns of the rows) . k^T (its keys of the span), softmax, then . v (its
                    // columns of the span's rows) -> ob [nh][r][hd] -> the rows' columns, over q's rows (read already)
                    // SAFETY: the batch products over the views named; sc [nh][r][s], ob [nh][r][hd].
                    unsafe {
                        ffi::check((k.gemm_batch)(raw, nh as i64, r as i64, s as i64, hd as i64, q.fp().add(row * dim), dim as i64, hd as i64,
                                                  kh.fp().add(off * hd), (n * hd) as i64, sc.fp(), s as i64, (r * s) as i64, 0), "vit scores")?;
                        ffi::check((k.softmax_rows)(raw, sc.fp(), (nh * r) as i64, s as i64, scale), "vit softmax")?;
                        ffi::check((k.gemm_batch_nn)(raw, nh as i64, r as i64, hd as i64, s as i64, sc.fp(), s as i64, (r * s) as i64,
                                                     v.fp().add(off * dim), dim as i64, hd as i64, ob.fp(), hd as i64, (r * hd) as i64, 0), "vit values")?;
                        ffi::check((k.vit_heads)(raw, ob.fp(), q.fp().add(row * dim), r as i64, nh as i64, hd as i64, 1), "vit rows")?;
                    }
                }
            }
            a.rewind(bm);
            {
                let m = a.mark();
                let w = half(&p("attn_out.weight"), dim, dim)?;
                lin(&q, n, dim, &w, dim, Some(&bo), 0, &h)?;
                a.rewind(m);
            }
            add(&x, &h, n * dim)?;
            ln(&x, &n2w, &n2b, &h, n)?;
            let m = a.mark();
            let wu = half(&p("ffn_up.weight"), ff, dim)?;
            let wd = half(&p("ffn_down.weight"), dim, ff)?;
            let left = a.len().saturating_sub(a.mark() + (4 << 20));
            let mb = (left / (6 * ff + 2 * dim)).clamp(1, n);
            let mid = a.f32(mb * ff)?;
            for r0 in (0..n).step_by(mb) {
                let r = mb.min(n - r0);
                lin(&h.view(r0 * dim * 4, r * dim * 4)?, r, dim, &wu, ff, Some(&bu), 1, &mid)?;
                lin(&mid, r, ff, &wd, dim, Some(&bd), 0, &kk.view(r0 * dim * 4, r * dim * 4)?)?;
            }
            a.rewind(m);
            add(&x, &kk, n * dim)?;
            if dump.is_some() && (l == 0 || l == 3 || (l + 1).is_multiple_of(8) || l + 1 == c.layers) {
                tap(&format!("blk{l}"), &x, n * dim)?;
            }
        }
        a.rewind(lm);
        // the post norm, raster order again, each unit's 4 rows as one (feature-major), the adapter's three products
        let (pw, pb) = (float("v.post_ln.weight", dim)?, float("v.post_ln.bias", dim)?);
        ln(&x, &pw, &pb, &h, n)?;
        let (u, ku) = (n / 4, 4 * dim);
        // SAFETY: h rows gathered by inv into x (raster order); x's units into q [u][4 dim].
        unsafe {
            ffi::check((k.gather)(raw, h.fp(), inv_d.ptr().cast(), x.fp(), n as i64, dim as i64), "vit raster")?;
            ffi::check((k.vit_shuffle)(raw, x.fp(), units_d.ptr().cast(), q.fp(), u as i64, dim as i64), "vit shuffle")?;
        }
        tap("encoder_out", &q, u * ku)?;
        let (m0, m1, m2) = (vis.file.tensor("mm.0.weight"), vis.file.tensor("mm.1.weight"), vis.file.tensor("mm.2.weight"));
        let (Some(m0), Some(m1), Some(m2)) = (m0, m1, m2) else { return Err(e("the vision file lacks mm.0 / mm.1 / mm.2")) };
        let (mid0, mid1, out) = (m0.dims()[0] as usize, m1.dims()[0] as usize, m2.dims()[0] as usize);
        if m0.dims()[1] as usize != ku || m1.dims()[1] as usize != mid0 || m2.dims()[1] as usize != mid1 || out != c.out || mid0.max(mid1) > 4 * dim {
            return Err(e(format!("the adapter's shapes {:?} {:?} {:?}", m0.dims(), m1.dims(), m2.dims())));
        }
        // (the adapter's hidden rows in the k and h streams: u x 4096 within n x 1536)
        let hid0 = kk.view(0, u * mid0 * 4)?;
        let m = a.mark();
        let w = half("mm.0.weight", mid0, ku)?;
        lin(&q, u, ku, &w, mid0, None, 1, &hid0)?;
        a.rewind(m);
        let hid1 = h.view(0, u * mid1 * 4)?;
        let w = half("mm.1.weight", mid1, mid0)?;
        lin(&hid0, u, mid0, &w, mid1, None, 1, &hid1)?;
        a.rewind(m);
        let rows_d = a.f32(u * out)?;
        let w = half("mm.2.weight", out, mid1)?;
        lin(&hid1, u, mid1, &w, out, None, 0, &rows_d)?;
        let rows = Arc::new(rows_d.to_f32()?);
        a.reset();
        if let Some(pre) = &dump {
            std::fs::write(format!("{pre}.rows.f32"), f32_bytes(&rows)).map_err(|x| e(format!("NS_MG_VISION_DUMP: {x}")))?;
            eprintln!("[the picture's rows [{u}][{out}] in {pre}.*.f32 (patch grid {} x {}, {} x {} pixels)]", pl.gw, pl.gh, pl.w, pl.h);
        }
        eprintln!("[a picture of {} x {} patches -> {} x {} positions in {:.2} s]", pl.gw, pl.gh, pl.lw, pl.lh, t0.elapsed().as_secs_f64());
        *img.rows.lock().unwrap() = Some(rows.clone());
        *img.patches.lock().unwrap() = None;
        Ok(rows)
    }
}
