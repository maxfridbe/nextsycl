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
    Ok(())
}
