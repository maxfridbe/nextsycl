//! `nextsycl llm kernels PACK.basalt` for Muse Glimmer's NVFP4 pack: its silo against plain float32 on the file's own matrices, then its times.
//!
//! - the repacking: every value of a layer's matrices (a slice of the head's) read back from the tiles - by plain code, by the
//!   products' own decoder, as half rows - against the plain expansion of the file's bytes, bit for bit; a hash of the float32 values
//!   a line (NS_MGN_HASH=1), which reference/museglimmernvfp4/decode.py computes from the file on its own (the sum of the values' bits
//!   x (2 i + 1), mod 2^64)
//! - a few rows' products: against float32 GEMMs of the expanded matrices on the activations rounded to half as the silo rounds them
//!   (what is left is the order of the sums) and on the activations themselves; a row's bits in a pass of several rows against the
//!   row alone
//! - a prompt's W8A8 products: against float32 GEMMs of the int8 values they are given (the arithmetic), and against the exact
//!   weights and activations (the rounding to int8); a full chunk's, whole matrices, in exact halves through the shared GEMM against W8A8
//! - a prompt's attention against the museglimmer silo's: windowed and full, half and tq8 caches, up to NS_MGN_ATTN_P0 positions before
//! - the times (NS_MGN_TIMES=0: none), over the layers loaded (NS_MGN_LAYERS, default 4), so that no launch finds its weights in the
//!   cache of the one before

use super::*;

type Res<T> = std::result::Result<T, String>;
const TS: [usize; 10] = [1, 2, 3, 4, 7, 8, 12, 16, 24, 32];
/// rows of a matrix checked at a time
const SLICE: usize = 2048;

fn s<T>(r: Result<T>) -> Res<T> {
    r.map_err(|x| x.0)
}
fn chk(rc: c_int, what: &str) -> Res<()> {
    s(ffi::check(rc, what))
}

/// Pseudo-random activations with a few large values a row, as the model's rows have
struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn rows(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let v = (self.unit() + self.unit() + self.unit() + self.unit() - 2.0) * 0.8;
                if i % 257 == 3 { v * 40.0 } else { v }
            })
            .collect()
    }
}

fn f16(b: u16) -> f32 {
    let (x, m) = (i32::from(b >> 10 & 31), f32::from(b & 1023));
    let v = if x == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(x - 15) };
    if b >> 15 == 1 { -v } else { v }
}

/// the relative error of a against b
fn err(a: &[f32], b: &[f32]) -> f64 {
    let (mut dd, mut bb) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = f64::from(*x) - f64::from(*y);
        dd += d * d;
        bb += f64::from(*y) * f64::from(*y);
    }
    (dd / bb.max(1e-300)).sqrt()
}

/// The values whose bits differ (+0 and -0 the same: the repacking has no NVFP4 -0)
fn differ(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| (**x + 0.0).to_bits() != (**y + 0.0).to_bits()).count()
}

struct Bench<'a> {
    gpu: &'a Arc<Gpu>,
    k: &'static ffi::Api,
    p: &'static ffi::PackFns,
}

impl Bench<'_> {
    fn f32(&self, n: usize) -> Res<DevBuf> {
        s(DevBuf::f32(self.gpu, n))
    }
    fn bytes(&self, n: usize) -> Res<DevBuf> {
        s(DevBuf::new(self.gpu, n))
    }
    fn read(&self, b: &DevBuf, n: usize) -> Res<Vec<f32>> {
        s(self.gpu.sync())?;
        let mut v = vec![0u8; n * 4];
        s(b.read(0, &mut v))?;
        Ok(v.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn raw(&self, b: &DevBuf) -> Res<Vec<u8>> {
        s(self.gpu.sync())?;
        let mut v = vec![0u8; b.len];
        s(b.read(0, &mut v))?;
        Ok(v)
    }
    /// y [t, rows] = x . W^T in float32
    fn gold(&self, w: &DevBuf, rows: usize, cols: usize, x: &DevBuf, t: usize) -> Res<Vec<f32>> {
        let y = self.f32(t * rows)?;
        // SAFETY: the buffers' sizes.
        chk(unsafe { (self.k.gemm)(self.gpu.raw(), t as i64, rows as i64, cols as i64, x.fp(), cols as i64, w.fp(), y.fp(), rows as i64, 0) }, "gemm")?;
        self.read(&y, t * rows)
    }
    /// rows of x in a form
    fn form(&self, form: c_int, x: *const f32, cols: usize, t: usize) -> Res<DevBuf> {
        // SAFETY: arithmetic only.
        let xa = self.bytes(unsafe { (self.p.x_bytes)(form, cols as i64, t as i64) })?;
        // SAFETY: t rows of cols floats at x; the form's bytes.
        chk(unsafe { (self.p.x)(self.gpu.raw(), form, x, cols as i64, std::ptr::null(), 0, 0, xa.ptr(), cols as i64, t as i64) }, "x form")?;
        Ok(xa)
    }
    fn mv(&self, w: &Mat, xa: &DevBuf, y: *mut f32, t: usize, split: usize) -> Res<()> {
        let sc = w.nv.map_or(1.0, |n| n.scale);
        // SAFETY: the repacked matrix, the tiles of t rows, y [t, rows].
        chk(unsafe { (self.p.mv)(self.gpu.raw(), w.buf.ptr(), sc, xa.ptr(), y, w.cols as i64, w.rows as i64, t as i64, split as c_int) }, "mv")
    }
    /// The least wall time of `reps` runs of `f` over the n items, a sync at each run's end: microseconds an item
    fn time(&self, reps: usize, n: usize, mut f: impl FnMut(usize) -> Res<()>) -> Res<f64> {
        let mut best = f64::MAX;
        for _ in 0..reps {
            s(self.gpu.sync())?;
            let t0 = Instant::now();
            for i in 0..n {
                f(i)?;
            }
            s(self.gpu.sync())?;
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        }
        Ok(best)
    }
}

/// A repacked matrix's float32 values (without its scale) against the file's, every slice of `from`; returns the last slice's checked
/// values x the scale on the card. `plain(r0, n)`: rows r0.. of the matrix as NVFP4 blocks
fn values(b: &Bench, name: &str, m: &Mat, ranges: &[(usize, usize)], plain: &dyn Fn(usize, usize) -> Vec<u8>, hashes: bool) -> Res<()> {
    let (mut h, mut i, mut n, mut bad) = (0u64, 0u64, 0usize, 0usize);
    for &(from, count) in ranges {
        let mut r0 = from;
        while r0 < from + count {
            let nr = SLICE.min(from + count - r0);
            let v = nr * m.cols;
            let w = s(part(m, r0, nr))?;
            let blk = plain(r0, nr);
            let src = b.bytes(blk.len())?;
            s(src.write(0, &blk))?;
            let (tiles, vec, want, half) = (b.f32(v)?, b.f32(v)?, b.f32(v)?, b.bytes(v * 2)?);
            // SAFETY: nr rows of the matrix in its tiles and as blocks; v values each.
            unsafe {
                let (g, rw, cl) = (b.gpu.raw(), nr as i64, m.cols as i64);
                chk((b.p.unpack_f32)(g, w.buf.ptr(), rw, cl, tiles.fp()), "unpack")?;
                chk((b.p.decode_f32)(g, w.buf.ptr(), rw, cl, vec.fp()), "decode")?;
                chk((b.p.f16)(g, w.buf.ptr(), rw, cl, half.ptr().cast()), "f16")?;
                chk((b.k.nvfp4_f32)(g, GType::NVFP4.code() as c_int, src.ptr(), v as i64, want.fp()), "blocks")?;
            }
            let want: Vec<f32> = b.read(&want, v)?;
            let hv: Vec<f32> = b.raw(&half)?.chunks_exact(2).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect();
            // (ink.h's NVFP4: twice the code times half the scale, the value itself)
            bad += differ(&b.read(&tiles, v)?, &want) + differ(&b.read(&vec, v)?, &want) + differ(&hv, &want);
            for x in &want {
                h = h.wrapping_add(u64::from((x + 0.0).to_bits()).wrapping_mul(2 * i + 1));
                i += 1;
            }
            n += v;
            r0 += nr;
        }
    }
    if hashes {
        println!("hash {name} {h:016x} {}", ranges.iter().map(|(a, c)| format!("{a}+{c}")).collect::<Vec<_>>().join(","));
    }
    println!("{name:<24} {:>15}  {n} values: {}", format!("{} x {}", m.rows, m.cols), if bad == 0 { "exact (plain code, the products' decoder, half rows)".into() } else { format!("{bad} DIFFER") });
    if bad > 0 { Err(format!("{name}: {bad} values differ after the repacking")) } else { Ok(()) }
}

/// The products of the first rows of a matrix against float32
fn products(b: &Bench, name: &str, whole: &Mat, act: bool, rng: &mut Rng) -> Res<usize> {
    let cols = whole.cols;
    let m = s(part(whole, 0, 1024))?;
    let (rows, n) = (m.rows, 1024 * cols);
    let sc = m.nv.map_or(1.0, |x| x.scale);
    let w = b.f32(n)?;
    // SAFETY: n values, then x the scale.
    unsafe {
        chk((b.p.unpack_f32)(b.gpu.raw(), m.buf.ptr(), rows as i64, cols as i64, w.fp()), "unpack")?;
        chk((b.k.softcap)(b.gpu.raw(), w.fp(), n as i64, sc, 0.0), "scale")?;
    }
    let tp = 130;
    let xs = rng.rows(tp * cols);
    let x = b.f32(tp * cols)?;
    s(x.write(0, &xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()))?;
    // the activations as half rounds them (the half rows' values)
    let hv: Vec<u8> = b.raw(&b.form(ffi::HALF, x.fp(), cols, tp)?)?.chunks_exact(2).flat_map(|c| f16(u16::from_le_bytes([c[0], c[1]])).to_le_bytes()).collect();
    let xh = b.f32(tp * cols)?;
    s(xh.write(0, &hv))?;
    // each row alone
    let y = b.f32(tp * rows)?;
    let mut alone = Vec::new();
    for r in 0..32 {
        // SAFETY: row r of x.
        b.mv(&m, &b.form(ffi::TILES, unsafe { x.fp().add(r * cols) }, cols, 1)?, y.fp(), 1, 0)?;
        alone.extend(b.read(&y, rows)?);
    }
    let (gh, gx) = (b.gold(&w, rows, cols, &xh, 32)?, b.gold(&w, rows, cols, &x, 32)?);
    let (mut on_half, mut on_x, mut apart, mut joined) = (0f64, 0f64, 0usize, 0f64);
    for t in TS {
        b.mv(&m, &b.form(ffi::TILES, x.fp(), cols, t)?, y.fp(), t, 0)?;
        let v = b.read(&y, t * rows)?;
        apart += v.iter().zip(&alone).filter(|(a, c)| a.to_bits() != c.to_bits()).count();
        on_half = on_half.max(err(&v, &gh[..t * rows]));
        on_x = on_x.max(err(&v, &gx[..t * rows]));
    }
    // SwiGLU's joined launch (the rows' first half gate, the second up) against the product and the activation's own launch, bit for bit
    if act {
        for t in TS {
            let xa = b.form(ffi::TILES, x.fp(), cols, t)?;
            b.mv(&m, &xa, y.fp(), t, 0)?;
            // SAFETY: arithmetic only.
            let hb = unsafe { (b.p.x_bytes)(ffi::TILES, rows as i64 / 2, t as i64) };
            let (h0, h1) = (b.bytes(hb)?, b.bytes(hb)?);
            // SAFETY: y [t, rows]; the tiles of t rows of rows / 2.
            unsafe {
                chk((b.p.x)(b.gpu.raw(), ffi::TILES, y.fp(), rows as i64, y.fp().add(rows / 2), rows as i64, 2, h0.ptr(), rows as i64 / 2, t as i64), "x")?;
                chk((b.p.gu)(b.gpu.raw(), m.buf.ptr(), sc, xa.ptr(), h1.ptr(), cols as i64, rows as i64, t as i64, 0), "gu")?;
            }
            // (t rows of the tiles; a last tile's spare rows are not written)
            let (r0, r1) = (b.raw(&h0)?, b.raw(&h1)?);
            let rc = if t > 4 { 8 } else { t.next_power_of_two() };
            let hv = |v: &[u8], r: usize, c: usize| {
                let i = r / 8 * 8 * (rows / 2) + c / 16 * rc * 16 + r % 8 * 16 + c % 16;
                f16(u16::from_le_bytes([v[2 * i], v[2 * i + 1]]))
            };
            let (a, c): (Vec<f32>, Vec<f32>) = (0..t * rows / 2).map(|i| (hv(&r1, i / (rows / 2), i % (rows / 2)), hv(&r0, i / (rows / 2), i % (rows / 2)))).unzip();
            joined = joined.max(err(&a, &c));
        }
    }
    // a prompt's: the int8 values the product is given, as float32
    let xa = b.form(ffi::INT8, x.fp(), cols, tp)?;
    // SAFETY: arithmetic only.
    let (wb, wsc, xsc) = unsafe { ((b.p.w8_bytes)(rows as i64, cols as i64), (b.p.w8_scales_at)(rows as i64, cols as i64), (b.p.x_scales_at)(cols as i64, tp as i64)) };
    let w8 = b.bytes(wb)?;
    // SAFETY: the repacked matrix -> its int8 form.
    chk(unsafe { (b.p.w8)(b.gpu.raw(), m.buf.ptr(), sc, rows as i64, cols as i64, w8.ptr()) }, "w8")?;
    let fl = |v: &[u8], at: usize| f32::from_le_bytes([v[at], v[at + 1], v[at + 2], v[at + 3]]);
    let (wq, xq, nb) = (b.raw(&w8)?, b.raw(&xa)?, cols / 256);
    // (a four's inputs in the order 0, 2, 1, 3)
    let four = |k: usize| [0, 2, 1, 3][k % 4];
    let wv: Vec<u8> = (0..n)
        .flat_map(|i| {
            let (r, k) = (i / cols, i % cols);
            let q = wq[r / 16 * 16 * cols + k / 32 * 512 + k % 32 / 4 * 64 + r % 16 * 4 + four(k)] as i8;
            (f32::from(q) * fl(&wq, wsc + ((r / 16 * nb + k / 256) * 16 + r % 16) * 4)).to_le_bytes()
        })
        .collect();
    let xv: Vec<u8> = (0..tp * cols)
        .flat_map(|i| {
            let (r, k) = (i / cols, i % cols);
            let q = xq[(r / 8 * (cols / 32) + k / 32) * 256 + r % 8 * 32 + k % 32 / 4 * 4 + four(k)] as i8;
            (f32::from(q) * fl(&xq, xsc + ((r / 8 * nb + k / 256) * 8 + r % 8) * 4)).to_le_bytes()
        })
        .collect();
    let (wd, xd) = (b.f32(n)?, b.f32(tp * cols)?);
    s(wd.write(0, &wv))?;
    s(xd.write(0, &xv))?;
    let (g8, gw) = (b.gold(&wd, rows, cols, &xd, tp)?, b.gold(&w, rows, cols, &x, tp)?);
    // SAFETY: the int8 forms, y [tp, rows].
    chk(unsafe { (b.p.gemm8)(b.gpu.raw(), w8.ptr(), xa.ptr(), y.fp(), rows as i64, cols as i64, rows as i64, tp as i64, 0) }, "gemm8")?;
    let v = b.read(&y, tp * rows)?;
    let (e8, ex) = (err(&v, &g8), err(&v, &gw));
    // with SwiGLU: the rows' first half gate, the second up
    let mut ea = 0.0;
    if act {
        let want: Vec<f32> = v.chunks_exact(rows).flat_map(|r| (0..rows / 2).map(move |c| r[c] / (1.0 + (-r[c]).exp()) * r[rows / 2 + c])).collect();
        // SAFETY: as above, y [tp, rows / 2].
        chk(unsafe { (b.p.gemm8)(b.gpu.raw(), w8.ptr(), xa.ptr(), y.fp(), rows as i64 / 2, cols as i64, rows as i64, tp as i64, 1) }, "gemm8 swiglu")?;
        ea = err(&b.read(&y, tp * rows / 2)?, &want);
    }
    println!("{name:<24} few rows (worst of {TS:?}): rel err {on_half:.2e} on half x, {on_x:.2e} on x, {apart} values not the row's alone | {tp} prompt rows W8A8: {e8:.2e} on its int8 values, {ex:.2e} \
              on the exact ones{}", if act { format!(", SwiGLU {ea:.2e}; the few rows' joined SwiGLU {joined:.2e} from its two launches") } else { String::new() });
    Ok(usize::from(!(on_half < 5e-6 && on_x < 1e-3 && e8 < 5e-6 && ex < 0.05 && ea < 1e-5 && joined < 1e-4) || apart > 0))
}

pub(crate) fn kernels(model: &std::path::Path, gpu: usize) -> Res<()> {
    let f = Gguf::open(model).map_err(|x| x.0)?;
    let g = Geometry::read(&f)?;
    let dev = s(Gpu::open(gpu))?;
    let p = s(ffi::pack_silo())?.ok_or("no silo museglimmernvfp4 (dist/silo/libnextsycl-museglimmernvfp4.so; NS_SILO=0?)")?;
    let b = Bench { gpu: &dev, k: s(ffi::api())?, p };
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let hashes = var("NS_MGN_HASH").is_some();
    let count = var("NS_MGN_LAYERS").and_then(|v| v.parse().ok()).unwrap_or(4usize).clamp(1, g.layers);
    let pk = Some(Pack { p, a8: true, attn: true });
    let mut loaded = 0u64;
    let t0 = Instant::now();
    let layers: Vec<Layer> = s((0..count).map(|l| load_layer(&f, &dev, &g, l, pk, &mut loaded)).collect())?;
    let head = s(load_head(&f, &dev, &g, pk, &mut loaded))?.1;
    println!("gpu: {}; {count} layers and the head loaded and repacked, {:.2} GiB in {:.1} s", dev.name, loaded as f64 / (1u64 << 30) as f64, t0.elapsed().as_secs_f64());
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut failed = 0;
    if var("NS_MGN_CHECK").is_none_or(|v| v != "0") {
        let l0 = &layers[0];
        let (qkvg, gu) = (l0.qkvg.as_ref().ok_or("q | k | v | gate")?, l0.gu.as_ref().ok_or("gate | up")?);
        let map = qkvg_map(g.heads, g.heads_kv, g.head);
        // rows r0.. of the matrix as blocks, from the file's bytes
        let plain = |stems: Vec<String>, map: Option<Vec<i32>>| {
            let f = &f;
            let raws: Vec<(Vec<u8>, usize, usize)> = stems.iter().filter_map(|n| f.tensor(&format!("{n}.weight"))).filter_map(|t| Some((f.read(t).ok()?, t.shape[0] as usize, t.shape[1] as usize))).collect();
            move |r0: usize, n: usize| -> Vec<u8> {
                (r0..r0 + n)
                    .flat_map(|r| {
                        let mut r = map.as_ref().map_or(r, |m| m[r] as usize);
                        let mut i = 0;
                        while r >= raws[i].1 {
                            r -= raws[i].1;
                            i += 1;
                        }
                        blocks(&raws[i].0, raws[i].1, raws[i].2, Some(&[r as i32]), 1)
                    })
                    .collect()
            }
        };
        let all = |m: &Mat| vec![(0, m.rows)];
        values(&b, "blk.0.qkvg", qkvg, &all(qkvg), &plain(vec!["blk.0.attn_qgkv".into()], Some(map)), hashes)?;
        values(&b, "blk.0.attn_output", &l0.o, &all(&l0.o), &plain(vec!["blk.0.attn_output".into()], None), hashes)?;
        values(&b, "blk.0.ffn_gate_up", gu, &all(gu), &plain(vec!["blk.0.ffn_gate".into(), "blk.0.ffn_up".into()], None), hashes)?;
        values(&b, "blk.0.ffn_down", &l0.ffn_down, &all(&l0.ffn_down), &plain(vec!["blk.0.ffn_down".into()], None), hashes)?;
        values(&b, "output", &head, &[(0, 4096), (g.vocab - 4096, 4096)], &plain(vec!["output".into()], None), hashes)?;
        println!();
        println!("a prompt chunk's products, exact halves (the shared GEMM) against W8A8, the worst 512 outputs:");
        // SAFETY: arithmetic only.
        let work = unsafe { (b.p.w8_bytes)(gu.rows as i64, gu.cols as i64) };
        for (name, m) in [("qkvg", qkvg), ("gate | up", gu), ("down", &l0.ffn_down), ("o", &l0.o)] {
            failed += large_half(&b, name, m, work, &mut rng)?;
        }
        for (name, m, act) in [("blk.0.qkvg", qkvg, false), ("blk.0.attn_output", &l0.o, false), ("blk.0.ffn_gate_up", gu, true), ("blk.0.ffn_down", &l0.ffn_down, false), ("output", &head, false)] {
            failed += products(&b, name, m, act, &mut rng)?;
        }
    }
    if var("NS_MGN_CHECK").is_none_or(|v| v != "0") || var("NS_MGN_TIMES").is_none_or(|v| v != "0") {
        failed += attention(&b, &g, &mut rng)?;
    }
    if failed > 0 {
        return Err(format!("{failed} checks failed"));
    }
    if var("NS_MGN_TIMES").is_none_or(|v| v != "0") {
        times(&b, &layers, &head, &mut rng)?;
    }
    Ok(())
}

/// A prompt chunk's product in exact halves (the shared GEMM) at its full size - 2,048 rows, as many outputs at a time as the engine's work
/// buffer holds - against the W8A8 product of the same: far apart only when one of them is wrong at a size the small checks do not reach
fn large_half(b: &Bench, name: &str, m: &Mat, work: usize, rng: &mut Rng) -> Res<usize> {
    let (t, rows, cols) = (2048usize, m.rows, m.cols);
    let sc = m.nv.map_or(1.0, |x| x.scale);
    let x = s(put_f32(b.gpu, &rng.rows(t * cols)))?;
    let (y0, y1) = (b.f32(t * rows)?, b.f32(t * rows)?);
    let (rw, cl, ti) = (rows as i64, cols as i64, t as i64);
    let per = (work / (cols * 2)) / 16 * 16;
    // SAFETY: arithmetic only.
    let (w8, wh) = (b.bytes(unsafe { (b.p.w8_bytes)(rw, cl) })?, b.bytes(per.min(rows) * cols * 2)?);
    let (x8, xh) = (b.form(ffi::INT8, x.fp(), cols, t)?, b.form(ffi::HALF, x.fp(), cols, t)?);
    // SAFETY: the matrix's rows, their int8 and half forms, y [t, rows].
    unsafe {
        chk((b.p.w8)(b.gpu.raw(), m.buf.ptr(), sc, rw, cl, w8.ptr()), "w8")?;
        chk((b.p.gemm8)(b.gpu.raw(), w8.ptr(), x8.ptr(), y0.fp(), rw, cl, rw, ti, 0), "gemm8")?;
        for r0 in (0..rows).step_by(per) {
            let nr = per.min(rows - r0);
            let v = s(m.buf.view(r0 * (cols / 64 * 36), nr * (cols / 64 * 36)))?;
            chk((b.p.f16)(b.gpu.raw(), v.ptr(), nr as i64, cl, wh.ptr().cast()), "f16")?;
            chk((b.k.gemm_f16)(b.gpu.raw(), ti, nr as i64, cl, xh.ptr().cast(), cl, wh.ptr().cast(), y1.fp().add(r0), rw, 0), "gemm f16")?;
        }
        chk((b.k.softcap)(b.gpu.raw(), y1.fp(), ti * rw, sc, 0.0), "scale")?;
    }
    let (a, c) = (b.read(&y0, t * rows)?, b.read(&y1, t * rows)?);
    let bad = c.iter().filter(|v| !v.is_finite()).count();
    // (the worst part of the outputs, so that one wrong launch is seen)
    let part = |r0: usize| {
        let nr = 512.min(rows - r0);
        let f = |v: &[f32]| (0..t).step_by(7).flat_map(|i| v[i * rows + r0..i * rows + r0 + nr].to_vec()).collect::<Vec<f32>>();
        (err(&f(&c), &f(&a)), r0)
    };
    let (e, at) = (0..rows).step_by(512).map(part).fold((0.0, 0), |m, x| if x.0 > m.0 || x.0.is_nan() { x } else { m });
    println!("  {name:<10} {t} rows x {rows}, {per} outputs at a time: {e:.2e} at outputs {at}.., {bad} values not finite");
    Ok(usize::from(e.is_nan() || e > 0.05 || bad > 0))
}

/// The prompt attention against the museglimmer silo's on random queries and caches of the model's shapes, a windowed layer (half caches,
/// the ring wrapped) and a full one (tq8 rows), after 0 .. NS_MGN_ATTN_P0 positions (default 40,000), both timed
fn attention(b: &Bench, g: &Geometry, rng: &mut Rng) -> Res<usize> {
    let sl = s(ffi::silo())?.ok_or("no museglimmer silo")?;
    let (hq, hk, d) = (g.heads, g.heads_kv, g.head);
    let long: usize = std::env::var("NS_MGN_ATTN_P0").ok().and_then(|v| v.parse().ok()).unwrap_or(40_000);
    let tab = |r: Role| -> Res<DevBuf> { s(put_f32(b.gpu, &nextsycl_kvquant::table(d, 8, r))) };
    let (kt, vt) = (tab(Role::Keys)?, tab(Role::Values)?);
    let mut failed = 0;
    println!("\na prompt's attention against the museglimmer silo's: rows, positions before them: rel err; ms (theirs)");
    for (win, t, p0) in [(2048usize, 40usize, 0usize), (2048, 100, 500), (2048, 2048, 0), (2048, 2048, 6144), (2048, 700, 5000), (0, 40, 0), (0, 130, 90), (0, 2048, 2048), (0, 2048, long)] {
        let tq = win == 0;
        let cap = if tq { p0 + t + 5 } else { win + 2048 - 1 };
        let row = if tq { d + 4 } else { 2 * d };
        let mut cache = || -> Res<DevBuf> {
            let mut v = vec![0u8; hk * cap * row];
            for r in v.chunks_exact_mut(row) {
                if tq {
                    r[..d].iter_mut().for_each(|x| *x = (rng.unit() * 255.99) as u8);
                    r[d..].copy_from_slice(&(0.2 + rng.unit() * 0.3).to_le_bytes());
                } else {
                    r.chunks_exact_mut(2).for_each(|h| h.copy_from_slice(&nextsycl_gguf::quant::f32_to_f16(rng.unit() * 2.0 - 1.0).to_le_bytes()));
                }
            }
            let c = b.bytes(v.len())?;
            s(c.write(0, &v))?;
            Ok(c)
        };
        let (kc, vc) = (cache()?, cache()?);
        let q = s(put_f32(b.gpu, &(0..t * hq * d).map(|_| rng.unit() * 4.0 - 2.0).collect::<Vec<f32>>()))?;
        let (o1, o2) = (b.f32(t * hq * d)?, b.f32(t * hq * d)?);
        let (ti, hqi, hki, di, ci, pi, wi) = (t as i64, hq as i64, hk as i64, d as i64, cap as i64, p0 as i64, win as i64);
        // SAFETY: arithmetic only.
        let sc = b.bytes(unsafe { (b.p.pattn_scratch)(ti, hqi, hki, pi, wi) } as usize)?;
        // SAFETY: the tables' centroids after their signs; q and out [t, hq d]; the caches [hk][cap] rows.
        let ours = || unsafe {
            let cb = |x: &DevBuf| if tq { x.fp().cast_const().add(d) } else { std::ptr::null() };
            chk((b.p.pattn)(b.gpu.raw(), q.fp(), kc.ptr(), vc.ptr(), cb(&kt), cb(&vt), ti, hqi, hki, ci, pi, wi, o1.fp(), sc.ptr()), "pattn")
        };
        // SAFETY: as above.
        let theirs = || unsafe {
            if tq {
                chk((sl.tq_attn_prompt)(b.gpu.raw(), 8, 8, q.fp(), kc.ptr(), vc.ptr(), ti, hqi, hki, di, ci, pi, wi, o2.fp(), kt.fp(), vt.fp()), "attention tq")
            } else {
                chk((sl.attn_prompt)(b.gpu.raw(), q.fp(), kc.ptr(), vc.ptr(), ti, hqi, hki, di, ci, pi, wi, o2.fp()), "attention")
            }
        };
        ours()?;
        theirs()?;
        let x = err(&b.read(&o1, t * hq * d)?, &b.read(&o2, t * hq * d)?);
        let (m1, m2) = (b.time(3, 3, |_| ours())? / 1e3, b.time(3, 3, |_| theirs())? / 1e3);
        println!("  {} {t:>5} {p0:>7}: {x:.2e}; {m1:.3} ({m2:.3})", if tq { "full, tq8     " } else { "window of 2048" });
        failed += usize::from(x.is_nan() || x > 2e-3);
    }
    Ok(failed)
}

fn times(b: &Bench, layers: &[Layer], head: &Mat, rng: &mut Rng) -> Res<()> {
    let whole: Vec<(&str, Vec<&Mat>)> = vec![("qkvg", layers.iter().filter_map(|l| l.qkvg.as_ref()).collect()), ("gate | up", layers.iter().filter_map(|l| l.gu.as_ref()).collect()),
                                              ("down", layers.iter().map(|l| &l.ffn_down).collect()), ("o", layers.iter().map(|l| &l.o).collect()), ("head", vec![head])];
    println!("\na few rows, GB/s of weights over {} layers' matrices in turn, by the split of a group's inputs (0: the default)", layers.len());
    println!("{:<10} {:>15} {:>6} {}", "matrix", "rows x cols", "split", [1, 2, 4, 8, 16, 24, 32].map(|t| format!("{t:>7}")).concat());
    let splits: Vec<usize> = std::env::var("NS_MGN_SPLITS").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![0]);
    for (name, ms) in &whole {
        let (rows, cols) = (ms[0].rows, ms[0].cols);
        let x = b.f32(32 * cols)?;
        s(x.write(0, &rng.rows(32 * cols).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()))?;
        let y = b.f32(32 * rows)?;
        for &sp in &splits {
            if sp > 0 && cols / 64 % sp != 0 {
                continue;
            }
            let mut line = String::new();
            for t in [1usize, 2, 4, 8, 16, 24, 32] {
                let xa = b.form(ffi::TILES, x.fp(), cols, t)?;
                // (the clock up first)
                let us = b.time(4, 24, |i| b.mv(ms[i % ms.len()], &xa, y.fp(), t, sp))?;
                line += &format!("{:>7.0}", (rows * cols) as f64 * 9.0 / 16.0 / us / 1e3);
            }
            println!("{name:<10} {:>15} {sp:>6} {line}", format!("{rows} x {cols}"));
        }
    }
    let t = 2048;
    println!("\n{t} prompt rows, ms a launch");
    for (name, ms) in whole.iter().take(4) {
        let (rows, cols) = (ms[0].rows, ms[0].cols);
        let x = b.f32(t * cols)?;
        s(x.write(0, &rng.rows(t * cols).iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()))?;
        let y = b.f32(t * rows)?;
        // SAFETY: arithmetic only.
        let w8 = b.bytes(unsafe { (b.p.w8_bytes)(rows as i64, cols as i64) })?;
        let xa = b.form(ffi::INT8, x.fp(), cols, t)?;
        let n = ms.len();
        let sc = |m: &Mat| m.nv.map_or(1.0, |x| x.scale);
        // SAFETY (each): the forms and buffers as made above.
        let tw = b.time(3, 2 * n, |i| chk(unsafe { (b.p.w8)(b.gpu.raw(), ms[i % n].buf.ptr(), sc(ms[i % n]), rows as i64, cols as i64, w8.ptr()) }, "w8"))? / 1e3;
        let tx = b.time(3, 4, |_| chk(unsafe { (b.p.x)(b.gpu.raw(), ffi::INT8, x.fp(), cols as i64, std::ptr::null(), 0, 0, xa.ptr(), cols as i64, t as i64) }, "x"))? / 1e3;
        let mut line = format!("  {name:<10} {rows} x {cols}: to int8 {tw:.3} ({:.0} GB/s written), rows to int8 {tx:.3}", (rows * cols) as f64 / tw / 1e6);
        for act in if *name == "gate | up" { vec![0, 1] } else { vec![0] } {
            let tg = b.time(3, 4, |_| chk(unsafe { (b.p.gemm8)(b.gpu.raw(), w8.ptr(), xa.ptr(), y.fp(), if act == 1 { rows / 2 } else { rows } as i64, cols as i64, rows as i64, t as i64, act) }, "gemm8"))? / 1e3;
            line += &format!("; product{} {tg:.3} ({:.0} TOPS)", if act == 1 { " + SwiGLU" } else { "" }, 2.0 * (t * rows * cols) as f64 / tg / 1e9);
        }
        // the exact path: half rows in the shared GEMM
        if rows * cols * 2 <= 1 << 30 {
            let (wh, xh) = (b.bytes(rows * cols * 2)?, b.form(ffi::HALF, x.fp(), cols, t)?);
            let te = b.time(3, 2 * n, |i| chk(unsafe { (b.p.f16)(b.gpu.raw(), ms[i % n].buf.ptr(), rows as i64, cols as i64, wh.ptr().cast()) }, "f16"))? / 1e3;
            let tg = b.time(3, 4, |_| chk(unsafe { (b.k.gemm_f16)(b.gpu.raw(), t as i64, rows as i64, cols as i64, xh.ptr().cast(), cols as i64, wh.ptr().cast(), y.fp(), rows as i64, 0) }, "gemm f16"))? / 1e3;
            line += &format!("; to half {te:.3} ({:.0} GB/s written), half GEMM {tg:.3} ({:.0} TFLOPS)", (rows * cols * 2) as f64 / te / 1e6, 2.0 * (t * rows * cols) as f64 / tg / 1e9);
        }
        println!("{line}");
    }
    Ok(())
}
