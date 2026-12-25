//! `nextsycl llm kernels <model.gguf> [--gpu N]`: the silo's decode products timed on the model's own matrices (every
//! distinct type and shape the file has, repacked: a layer's, the head; a drafter's file its own), at the column counts a
//! pass has - one row, a verify pass's 2 .. 16 and a draft tree's 24 and 32 - as GB/s of weights (NS_MG_XMX_SHAPE picks
//! Q8_0's shape, NS_MG_KQ_SHAPE the K-quants': run it once a shape), the default kernels' and the reference kernels'
//! (`ref`: the products the defaults must equal). Checked too: the default's output against the reference's at every
//! column count 1..32, bit for bit; a K-quant's product against the dequantized matrix times the quantized columns on
//! the host (its first rows); a 16-column pass's first column against the one-column pass's, and 32 columns against two
//! passes of 16 (bit for bit).

use std::os::raw::c_int;
use std::path::Path;
use std::time::Instant;

use nextsycl_core::DevBuf;
use nextsycl_gguf::{GType, Gguf};

use crate::ffi;

fn f16(b: u16) -> f32 {
    let (e, m) = (((b >> 10) & 31) as i32, (b & 1023) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if b >> 15 == 1 { -v } else { v }
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

pub fn kernels(model: &Path, gpu: usize) -> Result<(), String> {
    let e = |x: nextsycl_core::Error| x.0;
    let f = Gguf::open(model).map_err(|e| e.0)?;
    let g = nextsycl_core::Gpu::open(gpu).map_err(e)?;
    let k = ffi::api().map_err(e)?;
    let s = ffi::silo().map_err(e)?.ok_or("the silo is not built")?;
    println!("gpu: {}  shape {} (Q8_0) / {} (K-quants)", g.name, std::env::var("NS_MG_XMX_SHAPE").unwrap_or_else(|_| "7".into()),
             std::env::var("NS_MG_KQ_SHAPE").unwrap_or_else(|_| "0".into()));
    let widths = [1usize, 2, 4, 8, 16, 24, 32];
    println!("{:<32} {:>5} {:>16} {:>4} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}", "matrix", "type", "rows x cols", "", "1", "2", "4", "8", "16", "24", "32");
    // every distinct matrix: the first of each type and shape (the token table excepted: its rows are read a token)
    let mut names: Vec<String> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for t in &f.tensors {
        let d = t.dims();
        if d.len() != 2 || !t.name.ends_with(".weight") || t.name == "token_embd.weight" || !matches!(t.ty, GType::Q8_0 | GType::Q4K | GType::Q6K) {
            continue;
        }
        if seen.insert((t.ty.code(), d[0], d[1])) {
            names.push(t.name.clone());
        }
    }
    let mut all_same = true;
    for name in &names {
        let Some(t) = f.tensor(name) else { continue };
        let (rows, cols) = (t.dims()[0] as usize, t.dims()[1] as usize);
        let ty = t.ty.code() as c_int;
        // SAFETY: arithmetic only.
        let kq = unsafe { (s.kr_supported)(ty, cols as i64) } != 0;
        if (t.ty == GType::Q8_0 && (cols % 32 != 0 || rows % 8 != 0)) || (t.ty != GType::Q8_0 && (!kq || rows % 16 != 0)) {
            println!("{name:<32} {:>5?}  not the silo's", t.ty);
            continue;
        }
        let raw = f.read(t).map_err(|x| x.0)?;
        let src = DevBuf::new(&g, raw.len()).map_err(e)?;
        src.write(0, &raw).map_err(e)?;
        let (w, at, wb) = if t.ty == GType::Q8_0 {
            // SAFETY: arithmetic only.
            let (bytes, at) = unsafe { ((s.q8r_bytes)(rows as i64, cols as i64), (s.q8r_scales_at)(rows as i64, cols as i64)) };
            let w = DevBuf::new(&g, bytes).map_err(e)?;
            // SAFETY: src holds the matrix's Q8_0 blocks, w its repacked size.
            ffi::check(unsafe { (s.q8r_pack)(g.raw(), src.ptr(), rows as i64, cols as i64, w.ptr()) }, name).map_err(e)?;
            (w, at, rows * cols + rows * (cols / 32) * 2)
        } else {
            // SAFETY: arithmetic only.
            let rb = unsafe { (s.kr_row_bytes)(ty, cols as i64) };
            let w = DevBuf::new(&g, rows * rb).map_err(e)?;
            // SAFETY: src holds the matrix's blocks, w its repacked rows.
            ffi::check(unsafe { (s.kr_pack)(g.raw(), ty, src.ptr(), rows as i64, cols as i64, w.ptr()) }, name).map_err(e)?;
            (w, 0, raw.len())
        };
        let x = DevBuf::f32(&g, 32 * cols).map_err(e)?;
        let xv: Vec<u8> = (0..32 * cols).flat_map(|i| (((i * 7919) % 1000) as f32 / 500.0 - 1.0).to_le_bytes()).collect();
        x.write(0, &xv).map_err(e)?;
        let y = DevBuf::f32(&g, 32 * rows).map_err(e)?;
        // SAFETY: arithmetic only.
        let xq = DevBuf::new(&g, unsafe { (s.xq_bytes)(cols as i64, 32) }).map_err(e)?;
        // the product of n columns of x's split form, the default kernels' or the reference's (false: there is none)
        let run = |n: usize, reference: bool| -> Result<bool, String> {
            // SAFETY: the repacked matrix (Q8_0: quants, scales at `at`), x's form, y.
            let rc = unsafe {
                let ws = w.ptr().cast::<u8>().add(at).cast();
                match (kq, reference) {
                    (true, false) => (s.kr_mmvq)(g.raw(), ty, w.ptr(), xq.ptr(), y.fp(), cols as i64, rows as i64, n as i64),
                    (false, false) => (s.mmvq)(g.raw(), w.ptr(), ws, xq.ptr(), y.fp(), cols as i64, rows as i64, n as i64),
                    (true, true) => match s.kr_mmvq_ref {
                        Some(r) => r(g.raw(), ty, w.ptr(), xq.ptr(), y.fp(), cols as i64, rows as i64, n as i64),
                        None => return Ok(false),
                    },
                    (false, true) => match s.mmvq_ref {
                        Some(r) => r(g.raw(), w.ptr(), ws, xq.ptr(), y.fp(), cols as i64, rows as i64, n as i64),
                        None => return Ok(false),
                    },
                }
            };
            ffi::check(rc, "mmvq").map_err(e)?;
            Ok(true)
        };
        let read = |n: usize| -> Result<Vec<f32>, String> {
            g.sync().map_err(e)?;
            let mut yb = vec![0u8; n * rows * 4];
            y.read(0, &mut yb).map_err(e)?;
            Ok(floats(&yb))
        };
        let quant = |xs: &DevBuf, n: usize| -> Result<(), String> {
            // SAFETY: x [n, cols] -> its split form.
            ffi::check(unsafe { (s.xq)(g.raw(), xs.fp(), std::ptr::null(), 0, xq.ptr(), cols as i64, n as i64) }, "xq").map_err(e)
        };
        // the default against the reference at every column count, bit for bit
        let mut differ = Vec::new();
        let mut have_ref = true;
        for n in 1..=32usize {
            quant(&x, n)?;
            run(n, false)?;
            let a = read(n)?;
            if !run(n, true)? {
                have_ref = false;
                break;
            }
            if !same_bits(&a, &read(n)?) {
                differ.push(n);
            }
        }
        all_same &= differ.is_empty();
        let refcheck = if !have_ref {
            "  (no reference kernels)".to_string()
        } else if differ.is_empty() {
            "  default == ref at 1..32 columns".to_string()
        } else {
            format!("  default != ref at {differ:?} columns")
        };
        // 32 columns against two passes of 16; the 16-column pass's first column against the one-column pass's; a
        // K-quant's against the host
        let wide = {
            quant(&x, 32)?;
            run(32, false)?;
            let y32 = read(32)?;
            let mut same = true;
            for half in 0..2 {
                let xh = x.view(half * 16 * cols * 4, 16 * cols * 4).map_err(e)?;
                quant(&xh, 16)?;
                run(16, false)?;
                same &= same_bits(&read(16)?, &y32[half * 16 * rows..(half + 1) * 16 * rows]);
            }
            format!("  32 == 2 x 16: {same}")
        };
        let mut check = String::new();
        if kq {
            quant(&x, 1)?;
            run(1, false)?;
            let one = read(1)?;
            quant(&x, 16)?;
            run(16, false)?;
            let yv = read(16)?;
            let same = same_bits(&yv[..rows], &one);
            // the host's: the first rows dequantized, the columns' quants and scales read back
            let rr = rows.min(256);
            let wf = DevBuf::f32(&g, rr * cols).map_err(e)?;
            // SAFETY: src's first rr rows -> float32.
            ffi::check(unsafe { (k.dequant)(g.raw(), ty, src.ptr(), rr * cols, wf.fp()) }, "dequant").map_err(e)?;
            g.sync().map_err(e)?;
            let mut wb2 = vec![0u8; rr * cols * 4];
            wf.read(0, &mut wb2).map_err(e)?;
            let wv = floats(&wb2);
            let mut qb = vec![0u8; xq.len];
            xq.read(0, &mut qb).map_err(e)?;
            let nb = cols / 32;
            let sc_at = (nb * 512).div_ceil(256) * 256;
            let xs = floats(&qb[sc_at..sc_at + 16 * nb * 4]);
            let mut worst = 0f64;
            for c in 0..16 {
                let xd: Vec<f32> = (0..cols).map(|i| {
                    let q = qb[(i / 32) * 512 + ((i % 32) / 4) * 64 + c * 4 + (i % 4)] as i8;
                    q as f32 * xs[(i / 32) * 16 + c]
                }).collect();
                let (mut num, mut den) = (0f64, 0f64);
                for r in 0..rr {
                    let rf: f64 = (0..cols).map(|i| wv[r * cols + i] as f64 * xd[i] as f64).sum();
                    let d = yv[c * rows + r] as f64 - rf;
                    num += d * d;
                    den += rf * rf;
                }
                worst = worst.max((num / den.max(1e-30)).sqrt());
            }
            // its expansion to half (a prompt pass's) against the same rows
            let hb = DevBuf::new(&g, rr * cols * 2).map_err(e)?;
            // SAFETY: w's first rr rows -> rr x cols halfs.
            ffi::check(unsafe { (s.kr_f16)(g.raw(), ty, w.ptr(), rr as i64, cols as i64, hb.ptr().cast()) }, "kr f16").map_err(e)?;
            g.sync().map_err(e)?;
            let mut hh = vec![0u8; rr * cols * 2];
            hb.read(0, &mut hh).map_err(e)?;
            let mut hw = 0f32;
            for (i, c) in hh.chunks_exact(2).enumerate() {
                let h = f16(u16::from_le_bytes([c[0], c[1]]));
                let r = wv[i];
                hw = hw.max((h - r).abs() / r.abs().max(1e-3));
            }
            check = format!("  rel err {worst:.1e}, 16-column first == 1-column: {same}, half expansion {hw:.1e}");
        }
        // the timings: the default's and the reference's, interleaved a width at a time
        let reps = 20;
        let mut line = format!("{name:<32} {:>5} {:>16} {:>4}", format!("{:?}", t.ty), format!("{rows} x {cols}"), "");
        let mut lref = format!("{:<32} {:>5} {:>16} {:>4}", "", "", "", "ref");
        for n in widths {
            quant(&x, n)?;
            for (reference, out) in [(false, &mut line), (true, &mut lref)] {
                if !run(n, reference)? {
                    continue;
                }
                g.sync().map_err(e)?;
                let t0 = Instant::now();
                for _ in 0..reps {
                    run(n, reference)?;
                }
                g.sync().map_err(e)?;
                let dt = t0.elapsed().as_secs_f64() / reps as f64;
                *out += &format!(" {:>7.0}", wb as f64 / dt / 1e9);
            }
        }
        println!("{line}  GB/s{refcheck}{check}{wide}");
        if have_ref {
            println!("{lref}  GB/s");
        }
    }
    println!("default == reference at every column count, every matrix: {all_same}");
    top16_check(&g, k, s)?;
    fuse_check(&g, k, s)?;
    Ok(())
}

/// The joined kernels (fuse.cpp) against the launches they join, bit for bit, on random rows of Muse Glimmer's shapes
/// (32 / 2 heads of 128, the stacked q / k / v / gate product's width, n_embd 6656, n_ff 19968): ns_mg_qkv_rope against
/// ns_mg_qk_norm_rope twice and ns_mg_kv_store (rows at p0 + t, then at depths), ns_mg_xq_s against the columns copied
/// out and ns_mg_xq, ns_mg_post_rms_xq_r against ns_mg_post_rms_xq; 1, 16 and 32 rows
fn fuse_check(g: &std::sync::Arc<nextsycl_core::Gpu>, k: &ffi::Api, s: &ffi::Silo) -> Result<(), String> {
    let e = |x: nextsycl_core::Error| x.0;
    let (Some(qkv), Some(xqs), Some(post_r)) = (s.qkv_rope, s.xq_s, s.post_rms_xq_r) else {
        println!("joined kernels: not in this silo");
        return Ok(());
    };
    let mut seed = 0x2545f4914f6cdd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let put = |v: &[f32]| -> Result<DevBuf, String> {
        let b = DevBuf::new(g, v.len().max(1) * 4).map_err(e)?;
        b.write(0, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(e)?;
        Ok(b)
    };
    let get = |b: &DevBuf, n: usize| -> Result<Vec<u8>, String> {
        g.sync().map_err(e)?;
        let mut v = vec![0u8; n];
        b.read(0, &mut v).map_err(e)?;
        Ok(v)
    };
    let (hq, hk, d, ne, nff) = (32usize, 2usize, 128usize, 6656usize, 19968usize);
    let (qd, kd) = (hq * d, hk * d);
    let ys = qd + 2 * kd + qd;
    let (cap, p0) = (2048 + 64, 2100usize);
    let mut all = true;
    for t in [1usize, 16, 32] {
        let y = put(&(0..t * ys).map(|_| rnd() * 6.0).collect::<Vec<f32>>())?;
        let (qw, kw) = (put(&(0..d).map(|_| 1.0 + rnd()).collect::<Vec<f32>>())?, put(&(0..d).map(|_| 1.0 + rnd()).collect::<Vec<f32>>())?);
        let dep: Vec<i32> = (0..t as i32).map(|r| (r + 1) / 2).collect();
        let depb = put(&dep.iter().map(|x| f32::from_bits(*x as u32)).collect::<Vec<f32>>())?;
        for (rope, with_dep) in [(1, false), (0, false), (1, true)] {
            let dp = if with_dep { depb.ptr() as *const i32 } else { std::ptr::null() };
            // the joined launch
            let (q1, k1, v1) = (DevBuf::new(g, t * qd * 4).map_err(e)?, DevBuf::new(g, t * kd * 4).map_err(e)?, DevBuf::new(g, t * kd * 4).map_err(e)?);
            let (kc1, vc1) = (put(&vec![0f32; hk * cap * d / 2])?, put(&vec![0f32; hk * cap * d / 2])?);
            // SAFETY: y [t, ys], the norms d floats, the outputs and caches as sized above.
            ffi::check(unsafe { qkv(g.raw(), y.fp(), ys as i64, t as i64, hq as i64, hk as i64, d as i64, qw.fp(), kw.fp(), 1e-6, rope, 5e5, p0 as i64, dp, q1.fp(),
                                    k1.fp(), v1.fp(), kc1.ptr(), vc1.ptr(), cap as i64) }, "qkv rope").map_err(e)?;
            // the launches before: q and k normed (at depths: the tree's rope), v copied out, the store
            let (q0, k0, v0) = (DevBuf::new(g, t * qd * 4).map_err(e)?, DevBuf::new(g, t * kd * 4).map_err(e)?, DevBuf::new(g, t * kd * 4).map_err(e)?);
            let (kc0, vc0) = (put(&vec![0f32; hk * cap * d / 2])?, put(&vec![0f32; hk * cap * d / 2])?);
            // SAFETY: as above; the separate kernels' arguments as the engine passes them.
            unsafe {
                // SAFETY: y's k columns from qd on.
                let ky = y.fp().add(qd);
                if with_dep {
                    ffi::check((s.tree_rope)(g.raw(), y.fp(), ys as i64, q0.fp(), qd as i64, t as i64, hq as i64, d as i64, qw.fp(), 1e-6, rope, 5e5, p0 as i64, dp),
                               "tree rope").map_err(e)?;
                    ffi::check((s.tree_rope)(g.raw(), ky, ys as i64, k0.fp(), kd as i64, t as i64, hk as i64, d as i64, kw.fp(), 1e-6, rope, 5e5, p0 as i64, dp),
                               "tree rope").map_err(e)?;
                } else {
                    ffi::check((k.qk_norm_rope)(g.raw(), y.fp(), ys as i64, q0.fp(), qd as i64, t as i64, hq as i64, d as i64, qw.fp(), 1e-6, rope, 5e5, p0 as i64),
                               "qk norm rope").map_err(e)?;
                    ffi::check((k.qk_norm_rope)(g.raw(), ky, ys as i64, k0.fp(), kd as i64, t as i64, hk as i64, d as i64, kw.fp(), 1e-6, rope, 5e5, p0 as i64),
                               "qk norm rope").map_err(e)?;
                }
                ffi::check((k.get_cols)(g.raw(), y.fp(), v0.fp(), t as i64, kd as i64, ys as i64, (qd + kd) as i64), "cols").map_err(e)?;
                ffi::check((k.kv_store)(g.raw(), k0.fp(), v0.fp(), t as i64, hk as i64, d as i64, cap as i64, p0 as i64, kc0.ptr(), vc0.ptr()), "kv store").map_err(e)?;
            }
            let same = get(&q1, t * qd * 4)? == get(&q0, t * qd * 4)? && get(&k1, t * kd * 4)? == get(&k0, t * kd * 4)? && get(&v1, t * kd * 4)? == get(&v0, t * kd * 4)?
                && get(&kc1, hk * cap * d * 2)? == get(&kc0, hk * cap * d * 2)? && get(&vc1, hk * cap * d * 2)? == get(&vc0, hk * cap * d * 2)?;
            all &= same;
            println!("joined qkv rope, {t} rows, rope {rope}{}: {same}", if with_dep { ", at depths" } else { "" });
        }
        // the quantize of strided rows: the gate (op 1, with att) and SwiGLU (op 2) against the columns copied out
        for (op, n, stride, at) in [(1, qd, ys, qd + 2 * kd), (2, nff, 2 * nff, nff)] {
            let src = put(&(0..t * stride).map(|_| rnd() * 4.0).collect::<Vec<f32>>())?;
            let a = if op == 1 { put(&(0..t * n).map(|_| rnd() * 4.0).collect::<Vec<f32>>())? } else { DevBuf::new(g, 4).map_err(e)? };
            // SAFETY: arithmetic only.
            let xb = unsafe { (s.xq_bytes)(n as i64, t as i64) };
            let (x1, x0) = (put(&vec![0f32; xb / 4])?, put(&vec![0f32; xb / 4])?);
            let (ac, bc) = (DevBuf::new(g, t * n * 4).map_err(e)?, DevBuf::new(g, t * n * 4).map_err(e)?);
            // SAFETY: src [t, stride], a [t, n] (op 1), the copies [t, n], xq buffers of xq_bytes.
            unsafe {
                if op == 1 {
                    ffi::check(xqs(g.raw(), a.fp(), n as i64, src.fp().add(at), stride as i64, 1, x1.ptr(), n as i64, t as i64), "xq s").map_err(e)?;
                    ffi::check((k.get_cols)(g.raw(), src.fp(), bc.fp(), t as i64, n as i64, stride as i64, at as i64), "cols").map_err(e)?;
                    ffi::check((s.xq)(g.raw(), a.fp(), bc.fp(), 1, x0.ptr(), n as i64, t as i64), "xq").map_err(e)?;
                } else {
                    ffi::check(xqs(g.raw(), src.fp(), stride as i64, src.fp().add(at), stride as i64, 2, x1.ptr(), n as i64, t as i64), "xq s").map_err(e)?;
                    ffi::check((k.get_cols)(g.raw(), src.fp(), ac.fp(), t as i64, n as i64, stride as i64, 0), "cols").map_err(e)?;
                    ffi::check((k.get_cols)(g.raw(), src.fp(), bc.fp(), t as i64, n as i64, stride as i64, at as i64), "cols").map_err(e)?;
                    ffi::check((s.xq)(g.raw(), ac.fp(), bc.fp(), 2, x0.ptr(), n as i64, t as i64), "xq").map_err(e)?;
                }
            }
            let same = get(&x1, xb)? == get(&x0, xb)?;
            all &= same;
            println!("joined xq of strided rows, op {op}, {t} rows: {same}");
        }
        // the post norm in registers
        let out = put(&(0..t * ne).map(|_| rnd() * 3.0).collect::<Vec<f32>>())?;
        let xv: Vec<f32> = (0..t * ne).map(|_| rnd() * 8.0).collect();
        let (wp, wn) = (put(&(0..ne).map(|_| 1.0 + rnd()).collect::<Vec<f32>>())?, put(&(0..ne).map(|_| 1.0 + rnd()).collect::<Vec<f32>>())?);
        // SAFETY: arithmetic only.
        let xb = unsafe { (s.xq_bytes)(ne as i64, t as i64) };
        let (xa, xc, q1, q0) = (put(&xv)?, put(&xv)?, put(&vec![0f32; xb / 4])?, put(&vec![0f32; xb / 4])?);
        // SAFETY: out, x [t, ne], the weights ne floats, xq buffers of xq_bytes.
        unsafe {
            ffi::check(post_r(g.raw(), out.fp(), wp.fp(), 1e-8, xa.fp(), wn.fp(), 1e-6, q1.ptr(), t as i64, ne as i64), "post rms xq r").map_err(e)?;
            ffi::check((s.post_rms_xq)(g.raw(), out.fp(), wp.fp(), 1e-8, xc.fp(), wn.fp(), 1e-6, q0.ptr(), t as i64, ne as i64), "post rms xq").map_err(e)?;
        }
        let same = get(&xa, t * ne * 4)? == get(&xc, t * ne * 4)? && get(&q1, xb)? == get(&q0, xb)?;
        all &= same;
        println!("joined post norm, {t} rows: {same}");
    }
    println!("joined kernels == the launches they join, every case: {all}");
    Ok(())
}

/// The drafter's top 16 (ns_mg_top16) against the shared radix select and pick (ns_topk, ns_mg_pick) on rows of the
/// vocabulary's width: random values, rows with many ties at the 16th, a row of one value (the long path), timed
fn top16_check(g: &std::sync::Arc<nextsycl_core::Gpu>, k: &ffi::Api, s: &ffi::Silo) -> Result<(), String> {
    let e = |x: nextsycl_core::Error| x.0;
    let Some((scratch, top16)) = s.top16 else {
        println!("top16: not in this silo");
        return Ok(());
    };
    let (t, n) = (15usize, 202_048usize);
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut x = vec![0f32; t * n];
    for (r, row) in x.chunks_mut(n).enumerate() {
        match r {
            // a row of one value: every position ties
            0 => row.fill(1.5),
            // values on a coarse grid: many ties at the 16th
            1 | 2 => row.iter_mut().for_each(|v| *v = (rnd() * 40.0).floor()),
            // logits-like: a few large, the rest small, signs mixed
            _ => row.iter_mut().for_each(|v| *v = (rnd() - 0.5) * 8.0 + if rnd() < 0.0002 { 12.0 } else { 0.0 }),
        }
    }
    let xb = DevBuf::new(g, x.len() * 4).map_err(e)?;
    xb.write(0, &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(e)?;
    let (ia, va, ib, vb) = (DevBuf::new(g, t * 16 * 4).map_err(e)?, DevBuf::new(g, t * 16 * 4).map_err(e)?, DevBuf::new(g, t * 16 * 4).map_err(e)?,
                            DevBuf::new(g, t * 16 * 4).map_err(e)?);
    // SAFETY: arithmetic only.
    let sc = DevBuf::new(g, unsafe { scratch(t as i64) }).map_err(e)?;
    let new = || -> Result<(), String> {
        // SAFETY: x [t][n] -> ids / vals [t][16]; the scratch as asked.
        ffi::check(unsafe { top16(g.raw(), xb.fp(), ia.ptr().cast(), va.fp(), t as i64, n as i64, sc.ptr()) }, "top16").map_err(e)
    };
    let old = || -> Result<(), String> {
        // SAFETY: x [t][n] -> sel [t][16], then their values.
        ffi::check(unsafe { (k.topk)(g.raw(), xb.fp(), ib.ptr().cast(), t as i64, n as i64, n as i64, 16) }, "topk").map_err(e)?;
        ffi::check(unsafe { (k.pick)(g.raw(), xb.fp(), ib.ptr().cast(), vb.fp(), t as i64, n as i64, 16) }, "pick").map_err(e)
    };
    new()?;
    old()?;
    g.sync().map_err(e)?;
    let rd = |b: &DevBuf| -> Result<Vec<u8>, String> {
        let mut v = vec![0u8; t * 16 * 4];
        b.read(0, &mut v).map_err(e)?;
        Ok(v)
    };
    let same = rd(&ia)? == rd(&ib)? && rd(&va)? == rd(&vb)?;
    // timed on the logits-like rows alone (the tied rows take the long path)
    let (lt, off) = (t - 3, 3 * n);
    // SAFETY (both): rows 3.. of x [t][n] -> ids / vals; the scratch as asked.
    let new = || ffi::check(unsafe { top16(g.raw(), xb.fp().add(off), ia.ptr().cast(), va.fp(), lt as i64, n as i64, sc.ptr()) }, "top16").map_err(e);
    let old = || -> Result<(), String> {
        ffi::check(unsafe { (k.topk)(g.raw(), xb.fp().add(off), ib.ptr().cast(), lt as i64, n as i64, n as i64, 16) }, "topk").map_err(e)?;
        ffi::check(unsafe { (k.pick)(g.raw(), xb.fp().add(off), ib.ptr().cast(), vb.fp(), lt as i64, n as i64, 16) }, "pick").map_err(e)
    };
    let mut ms = [0f64; 2];
    for (i, f) in [&new as &dyn Fn() -> Result<(), String>, &old].iter().enumerate() {
        g.sync().map_err(e)?;
        let t0 = Instant::now();
        for _ in 0..20 {
            f()?;
        }
        g.sync().map_err(e)?;
        ms[i] = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
    }
    println!("top16 ({t} rows of {n}, ties and one value among them): == ns_topk + ns_mg_pick: {same}; {lt} logits-like rows {:.3} ms (was {:.3})", ms[0], ms[1]);
    Ok(())
}
