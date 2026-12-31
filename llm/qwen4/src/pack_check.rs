//! `nextsycl llm kernels PACK.basalt`: the NVFP4 pack's silo against plain float32 on the file's own matrices, then its times.
//!
//! - the repacking: every value of each matrix read back from the tiles against the plain expansion of the file's bytes, bit
//!   for bit; a hash of the float32 values a line (NS_Q4N_HASH=1), which reference/qwen4nvfp4/decode.py computes from the file on
//!   its own (values hashed as the sum of bits x (2 i + 1), mod 2^64)
//! - the products: against float32 GEMMs of the expanded matrices on the activations rounded to half as the silo rounds them
//!   (what is left is the order of the sums) and on the activations themselves; a row's bits in a pass of several rows
//!   against the row alone
//! - the times: each product over the layers loaded (NS_Q4N_LAYERS of them, default 4), so that no launch finds its weights in
//!   the cache of the one before

use super::*;

const TS_FEW: [usize; 9] = [1, 2, 3, 4, 7, 8, 12, 16, 32];

fn chk(rc: i32, what: &str) -> std::result::Result<(), String> {
    ffi::check(rc, what).map_err(|x| x.0)
}

/// Pseudo-random activations with a few large values a row, as the model's rows have
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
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

/// (relative error of the whole, the largest |difference| over the largest |value|)
fn err(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dd, mut bb, mut md, mut mb) = (0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let d = f64::from(*x) - f64::from(*y);
        dd += d * d;
        bb += f64::from(*y) * f64::from(*y);
        md = md.max(d.abs());
        mb = mb.max(f64::from(y.abs()));
    }
    ((dd / bb.max(1e-300)).sqrt(), md / mb.max(1e-300))
}

fn hash(v: &[f32]) -> u64 {
    v.iter().enumerate().fold(0u64, |h, (i, x)| h.wrapping_add(u64::from(x.to_bits()).wrapping_mul(2 * i as u64 + 1)))
}

/// The values that differ (+0 and -0 the same: the repacking has no NVFP4 -0), the first few said
fn differ(what: &str, a: &[f32], b: &[f32]) -> usize {
    let mut n = 0;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if (x + 0.0).to_bits() != (y + 0.0).to_bits() {
            if n < 4 {
                println!("  {what}: value {i}: {x} for {y}");
            }
            n += 1;
        }
    }
    n
}

struct Bench<'a> {
    gpu: &'a Arc<Gpu>,
    k: &'static ffi::Api,
    p: &'static PackFns,
}

impl Bench<'_> {
    fn sync(&self) -> std::result::Result<(), String> {
        self.gpu.sync().map_err(|x| x.0)
    }
    fn f32(&self, n: usize) -> std::result::Result<DevBuf, String> {
        DevBuf::f32(self.gpu, n).map_err(|x| x.0)
    }
    fn dev(&self, v: &[f32]) -> std::result::Result<DevBuf, String> {
        DevBuf::from_f32(self.gpu, v).map_err(|x| x.0)
    }
    fn read(&self, b: &DevBuf, n: usize) -> std::result::Result<Vec<f32>, String> {
        let mut v = b.to_f32().map_err(|x| x.0)?;
        v.truncate(n);
        Ok(v)
    }
    /// x rounded to half, as float32
    fn halved(&self, x: &DevBuf, n: usize) -> std::result::Result<DevBuf, String> {
        let y = self.f32(n)?;
        // SAFETY: n floats each.
        chk(unsafe { (self.k.round)(self.gpu.raw(), x.fp(), y.fp(), n as i64, 0) }, "round")?;
        Ok(y)
    }
    /// the few-row product of up to 4 matrices over t rows of x (more than 8 as row tiles)
    fn mv(&self, segs: &[Seg], x: *const f32, xs: usize, t: usize, xa: &DevBuf) -> std::result::Result<(), String> {
        let xp = self.tiles(x, xs, t, xa)?;
        // SAFETY: t rows of xs floats at x; xa holds 32 rows' halves; the segs' results (the callers').
        chk(unsafe { (self.p.mv)(self.gpu.raw(), segs.len() as i32, segs.as_ptr(), x, xs as i64, xp, xs as i64, t as i64) }, "mv")
    }
    /// the rows as row tiles in xa when there are more than 8 (else none: a null pointer)
    fn tiles(&self, x: *const f32, xs: usize, t: usize, xa: &DevBuf) -> std::result::Result<*const std::ffi::c_void, String> {
        if t <= 8 {
            return Ok(std::ptr::null());
        }
        // SAFETY: as in mv.
        chk(unsafe { (self.p.rowtiles)(self.gpu.raw(), x, xs as i64, std::ptr::null(), t as i64, xs as i64, xa.ptr()) }, "rowtiles")?;
        Ok(xa.ptr().cast_const())
    }
    /// y [t, rows] = x . W^T in float32
    fn gold(&self, w: &DevBuf, rows: usize, cols: usize, x: &DevBuf, t: usize) -> std::result::Result<DevBuf, String> {
        let y = self.f32(t * rows)?;
        // SAFETY: the buffers' sizes.
        chk(unsafe { (self.k.gemm)(self.gpu.raw(), t as i64, rows as i64, cols as i64, x.fp().cast_const(), cols as i64, w.fp().cast_const(), y.fp(), rows as i64, 0) }, "gemm")?;
        Ok(y)
    }
    /// the least wall time of `reps` runs of `f` (each `n` launches or more, then a sync), microseconds a call of the n
    fn time(&self, reps: usize, n: usize, mut f: impl FnMut(usize) -> std::result::Result<(), String>) -> std::result::Result<f64, String> {
        let mut best = f64::MAX;
        for _ in 0..reps {
            self.sync()?;
            let t0 = std::time::Instant::now();
            for i in 0..n {
                f(i)?;
            }
            self.sync()?;
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        }
        Ok(best)
    }
}

/// A matrix's float32 values with its scales, from the tiles; checked against the file's bytes expanded plainly
fn values(b: &Bench, f: &Gguf, name: &str, m: &Mat, raw: Option<Vec<u8>>, hashes: bool) -> std::result::Result<DevBuf, String> {
    let (n, form) = (m.rows * m.cols, form_of(m.ty));
    let (tiles, plain, vec) = (b.f32(n)?, b.f32(n)?, b.f32(n)?);
    let raw = match raw {
        Some(r) => r,
        None => load_raw(f, tensor(f, name).map_err(|x| x.0)?).map_err(|x| x.0)?,
    };
    let src = DevBuf::new(b.gpu, raw.len()).map_err(|x| x.0)?;
    src.write(0, &raw).map_err(|x| x.0)?;
    // SAFETY: the matrix in its tiles and as the file has it; n floats each.
    unsafe {
        chk((b.p.unpack_f32)(b.gpu.raw(), form, m.ptr().cast(), m.rows as i64, m.cols as i64, tiles.fp()), "unpack")?;
        chk((b.k.pack_expand)(b.gpu.raw(), form, src.ptr(), n as i64, plain.ptr(), 0), "expand")?;
    }
    let (a, c) = (b.read(&tiles, n)?, b.read(&plain, n)?);
    let mut bad = differ(name, &a, &c);
    if m.rows.is_multiple_of(16) {
        // SAFETY: as above.
        chk(unsafe { (b.p.decode_f32)(b.gpu.raw(), form, m.ptr().cast(), m.rows as i64, m.cols as i64, vec.fp()) }, "decode")?;
        bad += differ(&format!("{name}, the products' decoder"), &b.read(&vec, n)?, &c);
    }
    if hashes {
        println!("hash {name} {:016x}", hash(&c));
    }
    if bad > 0 {
        return Err(format!("{name}: {bad} of {n} values differ after the repacking"));
    }
    // the rows' scales on the values: W as the model has it
    let mut s = vec![0u8; m.rows * 4];
    m.buf.read(m.sc.unwrap_or(0), &mut s).map_err(|x| x.0)?;
    let s = s.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    let w: Vec<f32> = a.chunks_exact(m.cols).zip(s).flat_map(|(r, s)| r.iter().map(move |v| v * s)).collect();
    b.dev(&w)
}

pub fn kernels(model: &std::path::Path, gpu: usize) -> std::result::Result<(), String> {
    let f = Gguf::open(model).map_err(|x| x.0)?;
    let g = Geometry::from_gguf(&f).map_err(|x| x.0)?;
    g.check(&f).map_err(|x| x.0)?;
    if !is_pack(&f) {
        return Err("a check of the Basalt pack's silo: not a .basalt pack (the GGUF's kernels are checked by `llm check`)".into());
    }
    let dev = Gpu::open(gpu).map_err(|x| x.0)?;
    let p = ffi::pack_silo().ok_or("no silo qwen4nvfp4 (dist/silo/libnextsycl-qwen4nvfp4.so; NS_SILO=0?)")?;
    let b = Bench { gpu: &dev, k: ffi::api().map_err(|x| x.0)?, p };
    let (n, ff, nu, ne) = (g.n_embd, g.ff_exp, g.n_used, g.n_expert);
    let hashes = env_str("NS_Q4N_HASH").is_some();
    let count = env_f64("NS_Q4N_LAYERS").map_or(4, |v| v as usize).clamp(1, g.n_layer);
    // (both kinds of layer: 0 .. count - 1, the fourth is a QSA one)
    let mut bytes = 0u64;
    let t0 = std::time::Instant::now();
    let layers: Vec<Layer> = (0..count).map(|l| load_layer(&f, &dev, &g, l, Some(p), &mut bytes)).collect::<Result<_>>().map_err(|x| x.0)?;
    let mtp = load_mtp(&f, &dev, &g, Some(p), &mut bytes).map_err(|x| x.0)?;
    println!("gpu: {}; {count} layers and the draft layer loaded and repacked, {:.2} GiB in {:.1} s", dev.name, gib(bytes as usize), t0.elapsed().as_secs_f64());
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);

    // ---- the row-scaled matrices
    let l0 = &layers[0];
    let Mixer::Gdn(gdn) = &l0.mix else { return Err("layer 0 is not a DeltaNet layer".into()) };
    let inj = l0.hc_attn.inj.as_ref().ok_or("no inject rows")?;
    let half_raw = |name: &str, rows: usize, cols: usize| -> std::result::Result<Vec<u8>, String> { Ok(half_rows(&floats(&f, name, rows * cols).map_err(|x| x.0)?, cols).0) };
    let mats: Vec<(&str, &Mat, Option<Vec<u8>>)> = vec![
        ("blk.0.attn_qkv.weight", &gdn.qkv, None),
        ("blk.0.ssm_out.weight", &gdn.out, None),
        ("blk.0.ssm_beta.weight", &gdn.beta, Some(half_raw("blk.0.ssm_beta.weight", g.gdn_v, n)?)),
        ("blk.0.hc_attn_down.weight", &l0.hc_attn.down_inject, None),
        ("blk.0.hc_attn_inject.weight", inj, Some(half_raw("blk.0.hc_attn_inject.weight", g.hc, g.hc * n)?)),
        ("blk.0.hc_attn_up.weight", &l0.hc_attn.up, None),
        ("blk.0.ffn_down_shexp.weight", &l0.moe.sh_down, None),
    ];
    println!("\n{:<30} {:>13} {:>6} | few rows, worst of T in {TS_FEW:?}: rel err on half x, on x, rows not the row's alone | 130 rows: on half x", "matrix", "rows x cols", "tiles");
    let mut failed = 0;
    for (name, m, raw) in mats {
        let w = values(&b, &f, name, m, raw, hashes)?;
        let (mut on_half, mut on_x, mut differ) = (0f64, 0f64, 0usize);
        let xs = rng.rows(130 * m.cols);
        let x = b.dev(&xs)?;
        let xh = b.halved(&x, 130 * m.cols)?;
        let xa = DevBuf::new(&dev, 160 * m.cols * 2).map_err(|x| x.0)?;
        // each row alone
        let y = b.f32(130 * m.rows)?;
        let seg = |y: *mut f32| m.seg(0, m.rows, y, m.rows, 0);
        for r in 0..32 {
            // SAFETY: row r of x and of y.
            unsafe { b.mv(&[seg(y.fp().add(r * m.rows))], x.fp().add(r * m.cols), m.cols, 1, &xa)? };
        }
        let alone = b.read(&y, 32 * m.rows)?;
        for t in TS_FEW {
            b.mv(&[seg(y.fp())], x.fp(), m.cols, t, &xa)?;
            let v = b.read(&y, t * m.rows)?;
            differ += v.iter().zip(&alone).filter(|(a, c)| a.to_bits() != c.to_bits()).count();
            on_half = on_half.max(err(&v, &b.read(&b.gold(&w, m.rows, m.cols, &xh, t)?, t * m.rows)?).0);
            on_x = on_x.max(err(&v, &b.read(&b.gold(&w, m.rows, m.cols, &x, t)?, t * m.rows)?).0);
        }
        // a prompt's rows (130: two blocks and a tail)
        let s = seg(y.fp());
        // SAFETY: xa the rows rounded up to 32.
        unsafe {
            chk((p.rowtiles)(dev.raw(), x.fp(), m.cols as i64, std::ptr::null(), 130, m.cols as i64, xa.ptr()), "rowtiles")?;
            chk((p.gemm)(dev.raw(), 1, &s, xa.ptr(), m.cols as i64, 130), "gemm")?;
        }
        let pr = err(&b.read(&y, 130 * m.rows)?, &b.read(&b.gold(&w, m.rows, m.cols, &xh, 130)?, 130 * m.rows)?).0;
        println!("{name:<30} {:>13} {:>6} | {on_half:.2e} {on_x:.2e} {differ:>6} | {pr:.2e}", format!("{} x {}", m.rows, m.cols), "exact");
        failed += usize::from(on_half > 2e-6 || pr > 2e-6 || differ > 0);
    }

    // ---- the hyper-connection mix of a few rows: the down rows' SiLU and inject weights, the up rows' sigmoid and mean
    {
        let hc = &l0.hc_attn;
        let (s, rank) = (g.hc, g.hc_rank);
        let (wd, wi, wu) = (values(&b, &f, "blk.0.hc_attn_down.weight", &hc.down_inject, None, false)?, values(&b, &f, "blk.0.hc_attn_inject.weight", inj, Some(half_raw("blk.0.hc_attn_inject.weight", s, s * n)?), false)?,
                            values(&b, &f, "blk.0.hc_attn_up.weight", &hc.up, None, false)?);
        let xn = b.dev(&rng.rows(32 * s * n))?;
        let xh = b.halved(&xn, 32 * s * n)?;
        let (lo, ij, mixed) = (b.f32(32 * rank)?, b.f32(32 * s)?, b.f32(32 * n)?);
        let (xa, la) = (DevBuf::new(&dev, 32 * s * n * 2).map_err(|x| x.0)?, DevBuf::new(&dev, 32 * rank * 2).map_err(|x| x.0)?);
        let run = |row: usize, t: usize| -> std::result::Result<(), String> {
            // SAFETY: t rows from `row` of every buffer.
            unsafe {
                let segs = [hc.down_inject.seg(0, rank, lo.fp().add(row * rank), rank, 1), inj.seg(0, s, ij.fp().add(row * s), s, 2)];
                let x = xn.fp().add(row * s * n);
                b.mv(&segs, x, s * n, t, &xa)?;
                let lp = b.tiles(lo.fp().add(row * rank), rank, t, &la)?;
                let u = hc.up.seg(0, s * n, std::ptr::null_mut(), 0, 0);
                chk((p.hc_upmix)(dev.raw(), u.w, u.s, lo.fp().add(row * rank), lp, x, mixed.fp().add(row * n), rank as i64, n as i64, t as i64), "hc upmix")
            }
        };
        for r in 0..32 {
            run(r, 1)?;
        }
        let all = |t: usize| -> std::result::Result<Vec<f32>, String> { Ok([b.read(&lo, t * rank)?, b.read(&ij, t * s)?, b.read(&mixed, t * n)?].concat()) };
        let pick = |v: &[f32], t: usize| -> Vec<f32> { [&v[..t * rank], &v[32 * rank..32 * rank + t * s], &v[32 * (rank + s)..32 * (rank + s) + t * n]].concat() };
        let alone = all(32)?;
        let mut differ = 0;
        for t in TS_FEW {
            run(0, t)?;
            differ += all(t)?.iter().zip(&pick(&alone, t)).filter(|(a, c)| a.to_bits() != c.to_bits()).count();
        }
        // float32: li, its SiLU (rounded to half as the up rows take it), the gates, the mean
        let (ld, li) = (rank + s, b.f32(32 * (rank + s))?);
        let (a, c) = (b.read(&b.gold(&wd, rank, s * n, &xh, 32)?, 32 * rank)?, b.read(&b.gold(&wi, s, s * n, &xh, 32)?, 32 * s)?);
        let joined: Vec<f32> = a.chunks_exact(rank).zip(c.chunks_exact(s)).flat_map(|(a, c)| a.iter().chain(c).copied()).collect();
        // SAFETY: plain floats as bytes.
        li.write(0, as_bytes(&joined)).map_err(|x| x.0)?;
        let (glo, gij, gmix) = (b.f32(32 * rank)?, b.f32(32 * s)?, b.f32(32 * n)?);
        // SAFETY: 32 rows of each.
        unsafe {
            chk((b.k.hc_lo)(dev.raw(), li.fp(), ld as i64, glo.fp(), gij.fp(), 32, rank as i64, s as i64), "hc_lo")?;
            let gate = b.gold(&wu, s * n, rank, &b.halved(&glo, 32 * rank)?, 32)?;
            chk((b.k.hc_mix)(dev.raw(), xn.fp(), gate.fp(), gmix.fp(), 32, s as i64, n as i64), "hc_mix")?;
        }
        let e3 = [err(&alone[..32 * rank], &b.read(&glo, 32 * rank)?).0, err(&alone[32 * rank..32 * (rank + s)], &b.read(&gij, 32 * s)?).0, err(&alone[32 * (rank + s)..], &b.read(&gmix, 32 * n)?).0];
        println!("\nhyper-connection mix, few rows: rel err {:.2e} (SiLU of the down rows), {:.2e} (inject weights), {:.2e} (mixed); {differ} values not the row's alone", e3[0], e3[1], e3[2]);
        failed += usize::from(e3.iter().any(|x| *x > 1e-4 || x.is_nan()) || differ > 0);
    }

    // ---- a prompt pass's hyper-connections (phc.cpp): the streams' update, their norm as row tiles, the fused mix - against the
    // engine's separate kernels and float32 products of the same halves (130 rows: four blocks and a tail)
    {
        let hc = &l0.hc_attn;
        let (s, rank, t) = (g.hc, g.hc_rank, 130usize);
        let (wd, wi, wu) = (values(&b, &f, "blk.0.hc_attn_down.weight", &hc.down_inject, None, false)?, values(&b, &f, "blk.0.hc_attn_inject.weight", inj, Some(half_raw("blk.0.hc_attn_inject.weight", s, s * n)?), false)?,
                            values(&b, &f, "blk.0.hc_attn_up.weight", &hc.up, None, false)?);
        let streams = rng.rows(t * s * n);
        let (r, r2) = (b.dev(&streams)?, b.dev(&streams)?);
        let (blk, ij0) = (b.dev(&rng.rows(t * n))?, b.dev(&rng.rows(t * s))?);
        let xa = DevBuf::new(&dev, t.div_ceil(32) * 32 * s * n * 2).map_err(|x| x.0)?;
        let la = DevBuf::new(&dev, t.div_ceil(32) * 32 * rank * 2).map_err(|x| x.0)?;
        let (ij, mixed) = (b.f32(t * s)?, b.f32(t * n)?);
        let none = std::ptr::null_mut();
        let (d, u, i) = (hc.down_inject.seg(0, rank, none, 0, 0), hc.up.seg(0, s * n, none, 0, 0), inj.seg(0, s, none, 0, 0));
        // SAFETY: t rows of every buffer, xa and la rounded up to 32 rows.
        unsafe {
            chk((p.phc_norm)(dev.raw(), r.fp(), blk.fp(), ij0.fp(), hc.norm.fp(), xa.ptr(), t as i64, s as i64, n as i64, g.eps), "phc_norm")?;
            chk((p.phc_mix)(dev.raw(), &d, &i, &u, xa.ptr(), la.ptr(), ij.fp(), mixed.fp(), t as i64, s as i64, n as i64, rank as i64), "phc_mix")?;
        }
        let (xn, li, glo, gij, gmix) = (b.f32(t * s * n)?, b.f32(t * (rank + s))?, b.f32(t * rank)?, b.f32(t * s)?, b.f32(t * n)?);
        // SAFETY: t rows of each.
        unsafe {
            chk((b.k.hc_combine)(dev.raw(), r2.fp(), blk.fp(), ij0.fp(), t as i64, s as i64, n as i64), "hc_combine")?;
            chk((b.k.hc_norm)(dev.raw(), r2.fp(), hc.norm.fp(), xn.fp(), t as i64, s as i64, n as i64, g.eps), "hc_norm")?;
        }
        // the row tiles back in rows
        let mut raw = vec![0u8; t.div_ceil(8) * 8 * s * n * 2];
        b.sync()?;
        xa.read(0, &mut raw).map_err(|x| x.0)?;
        let half = |i: usize| ple::f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
        let tiled: Vec<f32> = (0..t * s * n).map(|i| (i / (s * n), i % (s * n))).map(|(row, c)| half(((row / 8 * (s * n / 16) + c / 16) * 8 + row % 8) * 16 + c % 16)).collect();
        let xh = b.dev(&tiled)?;
        let (a, c) = (b.read(&b.gold(&wd, rank, s * n, &xh, t)?, t * rank)?, b.read(&b.gold(&wi, s, s * n, &xh, t)?, t * s)?);
        let joined: Vec<f32> = a.chunks_exact(rank).zip(c.chunks_exact(s)).flat_map(|(a, c)| a.iter().chain(c).copied()).collect();
        li.write(0, as_bytes(&joined)).map_err(|x| x.0)?;
        // SAFETY: t rows of each.
        unsafe {
            chk((b.k.hc_lo)(dev.raw(), li.fp(), (rank + s) as i64, glo.fp(), gij.fp(), t as i64, rank as i64, s as i64), "hc_lo")?;
            let gate = b.gold(&wu, s * n, rank, &b.halved(&glo, t * rank)?, t)?;
            chk((b.k.hc_mix)(dev.raw(), xh.fp(), gate.fp(), gmix.fp(), t as i64, s as i64, n as i64), "hc_mix")?;
        }
        let e4 = [err(&b.read(&r, t * s * n)?, &b.read(&r2, t * s * n)?).0, err(&tiled, &b.read(&xn, t * s * n)?).0, err(&b.read(&ij, t * s)?, &b.read(&gij, t * s)?).0, err(&b.read(&mixed, t * n)?, &b.read(&gmix, t * n)?).0];
        println!("hyper-connections of a prompt pass, {t} rows: rel err {:.2e} (updated streams), {:.2e} (their norm, rounded to half), {:.2e} (inject weights), {:.2e} (mixed)", e4[0], e4[1], e4[2], e4[3]);
        failed += usize::from(e4[0].is_nan() || e4[0] > 1e-6 || e4[1].is_nan() || e4[1] > 6e-4 || e4[2..].iter().any(|x| *x > 1e-4 || x.is_nan()));
    }

    // ---- the routed experts: a layer's and the draft layer's
    for (name, moe, ty) in [("blk.0.ffn_exps.blob", Some(&l0.moe), GType::NVFP4), ("mtp.experts.blob", mtp.as_ref().map(|m| &m.layer.moe), GType::Q2_0)] {
        let Some(moe) = moe else { continue };
        let tails = moe.pk.as_ref().ok_or("no scales")?;
        failed += check_experts(&b, &f, name, moe, tails, ty, (n, ff, nu, ne), &mut rng, hashes)?;
    }
    if failed > 0 {
        return Err(format!("{failed} checks failed"));
    }
    if env_str("NS_Q4N_TIMES").is_none_or(|v| v != "0") {
        times(&b, &layers, &g, &mut rng)?;
    }
    Ok(())
}

/// The experts' products against float32 ones of the same values: few rows (each distinct expert read once) and a prompt's
#[allow(clippy::too_many_arguments)]
fn check_experts(b: &Bench, f: &Gguf, name: &str, moe: &Moe, tails: &Tails, ty: GType, (n, ff, nu, ne): (usize, usize, usize, usize), rng: &mut Rng, hashes: bool) -> std::result::Result<usize, String> {
    let (dev, p, form) = (b.gpu, b.p, form_of(ty));
    let t = tensor(f, name).map_err(|x| x.0)?;
    let blob = t.shape[1] as usize;
    let mb = ty.bytes((ff * n) as u64).ok_or("matrix size")? as usize;
    // float32 weights with their scale, a few experts
    let some: Vec<usize> = vec![0, 1, 7, 100, 101, ne - 1];
    let mut w: Vec<[DevBuf; 3]> = Vec::new();
    for &ex in &some {
        let mut raw = vec![0u8; blob];
        f.read_into(t, (ex * blob) as u64, &mut raw).map_err(|x| x.0)?;
        if ty == GType::Q2_0 {
            let mut v = Vec::with_capacity(blob);
            q2_blocks(&raw, ff, n, &mut v);
            raw = v;
        }
        let mut three = Vec::new();
        for (i, (m, rows)) in [(&moe.gate, ff), (&moe.up, ff), (&moe.down, n)].iter().enumerate() {
            let vals = rows * m.cols;
            let (tiles, plain, vec) = (b.f32(vals)?, b.f32(vals)?, b.f32(vals)?);
            let src = DevBuf::new(dev, mb).map_err(|x| x.0)?;
            src.write(0, &raw[i * mb..(i + 1) * mb]).map_err(|x| x.0)?;
            // SAFETY: expert ex's matrix in its tiles; the file's bytes of the same.
            unsafe {
                chk((p.unpack_f32)(dev.raw(), form, m.ptr(ex).cast(), *rows as i64, m.cols as i64, tiles.fp()), "unpack")?;
                chk((b.k.pack_expand)(dev.raw(), form, src.ptr(), vals as i64, plain.ptr(), 0), "expand")?;
                chk((p.decode_f32)(dev.raw(), form, m.ptr(ex).cast(), *rows as i64, m.cols as i64, vec.fp()), "decode")?;
            }
            let (a, c) = (b.read(&tiles, vals)?, b.read(&plain, vals)?);
            let what = format!("{name} expert {ex} matrix {i}");
            let bad = differ(&what, &a, &c) + differ(&format!("{what}, the products' decoder"), &b.read(&vec, vals)?, &c);
            if hashes {
                println!("hash {name}[{ex}].{} {:016x} scale {:08x}", ["gate", "up", "down"][i], hash(&c), tails.host[ex][i].to_bits());
            }
            if bad > 0 {
                return Err(format!("{name}: expert {ex} matrix {i}: {bad} of {vals} values differ after the repacking"));
            }
            three.push(b.dev(&a.iter().map(|v| v * tails.host[ex][i]).collect::<Vec<f32>>())?);
        }
        w.push(three.try_into().map_err(|_| "three matrices")?);
    }
    println!("\n{name}: experts {some:?} exact after the repacking");
    let gold = |x: &DevBuf, rows: usize, pick: &dyn Fn(usize) -> usize| -> std::result::Result<(Vec<f32>, Vec<f32>), String> {
        // slot by slot: silu(g) u rounded to half, then down
        let xh = b.halved(x, rows * n)?;
        let (mut out, mut hs) = (Vec::new(), Vec::new());
        for s in 0..rows * nu {
            let ex = pick(s);
            let xr = xh.view(s / nu * n * 4, n * 4).map_err(|x| x.0)?;
            let (gv, uv) = (b.gold(&w[ex][0], ff, n, &xr, 1)?, b.gold(&w[ex][1], ff, n, &xr, 1)?);
            let h = b.f32(ff)?;
            // SAFETY: ff floats each.
            chk(unsafe { (b.k.swiglu)(dev.raw(), gv.fp(), uv.fp(), h.fp(), ff as i64) }, "swiglu")?;
            let hh = b.halved(&h, ff)?;
            hs.extend(b.read(&hh, ff)?);
            out.extend(b.read(&b.gold(&w[ex][2], n, ff, &hh, 1)?, n)?);
        }
        Ok((hs, out))
    };
    let mut failed = 0;
    // few rows
    let x = b.dev(&rng.rows(32 * n))?;
    let picks: Vec<usize> = (0..32 * nu).map(|_| (rng.next() % some.len() as u64) as usize).collect();
    let ids: Vec<i32> = picks.iter().map(|i| some[*i] as i32).collect();
    let idb = DevBuf::new(dev, ids.len() * 4).map_err(|x| x.0)?;
    // SAFETY: plain ints as bytes.
    idb.write(0, unsafe { std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), ids.len() * 4) }).map_err(|x| x.0)?;
    let (hh, ys, uni) = (DevBuf::new(dev, 32 * nu * ff * 2).map_err(|x| x.0)?, b.f32(32 * nu * n)?, DevBuf::new(dev, (1 + 32 * nu * 10) * 4).map_err(|x| x.0)?);
    let run = |row: usize, t: usize, at: usize| -> std::result::Result<(), String> {
        let k = (t * nu) as i64;
        // SAFETY: t rows from `row`, their ids; the results from slot `at`.
        unsafe {
            let (idp, up) = (idb.ptr().cast::<i32>().cast_const().add(row * nu), uni.ptr().cast::<i32>());
            let u = if t > 1 { up.cast_const() } else { std::ptr::null() };
            if t > 1 {
                chk((p.experts_index)(dev.raw(), idp, k, up), "index")?;
            }
            let ts = tails.buf.fp().cast_const();
            let g = &moe.gate;
            chk((p.experts_gu)(dev.raw(), form, g.buf.ptr(), g.stride as i64, moe.up.off as i64, ts, idp, u, x.fp().add(row * n), nu as i64, hh.ptr(), n as i64, ff as i64, k), "gate | up")?;
            chk((p.experts_down)(dev.raw(), form, g.buf.ptr(), g.stride as i64, moe.down.off as i64, ts, idp, u, hh.ptr(), ys.fp().add(at * n), n as i64, ff as i64, k), "down")?;
        }
        Ok(())
    };
    for r in 0..32 {
        run(r, 1, r * nu)?;
    }
    let alone = b.read(&ys, 32 * nu * n)?;
    let (wh, want) = gold(&x, 4, &|s| picks[s])?;
    run(0, 4, 0)?;
    let mut hb = vec![0u8; wh.len() * 2];
    hh.read(0, &mut hb).map_err(|x| x.0)?;
    let hv: Vec<f32> = hb.chunks_exact(2).map(|c| ple::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
    println!("  the activation (gate | up | SwiGLU) of 4 rows: rel err {:.2e}; not finite: {} of ours, {} of the reference's", err(&hv, &wh).0, hv.iter().filter(|v| !v.is_finite()).count(),
             wh.iter().filter(|v| !v.is_finite()).count());
    let e1 = err(&alone[..want.len()], &want).0;
    let mut differ = 0;
    for t in TS_FEW {
        run(0, t, 0)?;
        let v = b.read(&ys, t * nu * n)?;
        differ += v.iter().zip(&alone).filter(|(a, c)| a.to_bits() != c.to_bits()).count();
    }
    println!("  few rows: rel err {e1:.2e} against float32 on the same halves; {differ} values of {TS_FEW:?}-row passes not the row's alone");
    failed += usize::from(e1 > 1e-3 || e1.is_nan() || differ > 0);
    // a prompt's rows: 100 tokens, uneven experts
    let t = 100;
    let xs = b.dev(&rng.rows(t * n))?;
    let pk: Vec<usize> = (0..t * nu).map(|i| if i % 3 == 0 { 0 } else { (rng.next() % some.len() as u64) as usize }).collect();
    let idv: Vec<usize> = pk.iter().map(|i| some[*i]).collect();
    // SAFETY: plain query.
    let (plan, rows) = plan_tiles(&idv, nu, ne, unsafe { (p.tile_rows)() } as usize);
    let ntiles = plan.tiles.len() / 3;
    let mut l = plan.token;
    l.extend_from_slice(&plan.slot);
    l.extend_from_slice(&plan.tiles);
    let lists = DevBuf::new(dev, l.len() * 4).map_err(|x| x.0)?;
    // SAFETY: plain ints as bytes.
    lists.write(0, unsafe { std::slice::from_raw_parts(l.as_ptr().cast::<u8>(), l.len() * 4) }).map_err(|x| x.0)?;
    let (xa, ha, yh, out) = (DevBuf::new(dev, rows * n * 2).map_err(|x| x.0)?, DevBuf::new(dev, rows * ff * 2).map_err(|x| x.0)?, DevBuf::new(dev, t * nu * n * 2).map_err(|x| x.0)?, b.f32(t * n)?);
    let wts: Vec<f32> = (0..t * nu).map(|_| rng.unit() / nu as f32).collect();
    let wd = b.dev(&wts)?;
    // SAFETY: as in pack_experts_prompt.
    unsafe {
        let lp = lists.ptr().cast::<i32>().cast_const();
        let (slot, tiles, ts, g) = (lp.add(rows), lp.add(2 * rows), tails.buf.fp().cast_const(), &moe.gate);
        chk((p.rowtiles)(dev.raw(), xs.fp(), n as i64, lp, rows as i64, n as i64, xa.ptr()), "rowtiles")?;
        chk((p.pexperts_gu)(dev.raw(), form, g.buf.ptr(), g.stride as i64, moe.up.off as i64, ts, tiles, ntiles as i64, xa.ptr(), ha.ptr(), n as i64, ff as i64), "prompt gate | up")?;
        chk((p.pexperts_down)(dev.raw(), form, g.buf.ptr(), g.stride as i64, moe.down.off as i64, ts, tiles, ntiles as i64, ha.ptr(), slot, yh.ptr(), n as i64, ff as i64), "prompt down")?;
        chk((p.pcombine)(dev.raw(), yh.ptr(), wd.fp(), out.fp(), t as i64, nu as i64, n as i64), "combine")?;
    }
    let (_, slots) = gold(&xs, t, &|s| pk[s])?;
    let mut want = vec![0f32; t * n];
    for (s, y) in slots.chunks_exact(n).enumerate() {
        for (o, v) in want[s / nu * n..].iter_mut().zip(y) {
            *o += v * wts[s];
        }
    }
    let ep = err(&b.read(&out, t * n)?, &want).0;
    println!("  a prompt's {t} rows in {ntiles} tiles: rel err {ep:.2e}");
    failed += usize::from(ep > 1e-3 || ep.is_nan());
    Ok(failed)
}

fn times(b: &Bench, layers: &[Layer], g: &Geometry, rng: &mut Rng) -> std::result::Result<(), String> {
    let (dev, p) = (b.gpu, b.p);
    let (n, ff, nu, ne, s, rank) = (g.n_embd, g.ff_exp, g.n_used, g.n_expert, g.hc, g.hc_rank);
    let tp = 2048usize;
    let x = b.dev(&rng.rows(tp * n))?;
    let big = b.f32(tp * (g.conv_dim() + g.inner() + 64).max(s * n))?;
    let xn = b.dev(&rng.rows(32 * s * n))?;
    let ids: Vec<i32> = (0..64 * tp * nu).map(|_| (rng.next() % ne as u64) as i32).collect();
    let idb = DevBuf::new(dev, ids.len() * 4).map_err(|x| x.0)?;
    // SAFETY: plain ints as bytes.
    idb.write(0, unsafe { std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), ids.len() * 4) }).map_err(|x| x.0)?;
    let nl = layers.len();
    let gdn: Vec<&Gdn> = layers.iter().filter_map(|l| if let Mixer::Gdn(a) = &l.mix { Some(&**a) } else { None }).collect();
    let mb = |ms: &[&Mat]| ms.iter().map(|m| m.rows * m.cols * if m.ty == GType::F16 { 2 } else { 1 }).sum::<usize>() as f64;
    println!("\nfew rows, us a launch (GB/s of weights), over {nl} layers' matrices in turn, 64 launches a run");
    println!("{:>4} {:>22} {:>20} {:>20} {:>20} {:>24} {:>20}", "T", "qkv | z | beta | alpha", "DeltaNet out", "hc down | inject", "hc up + mix", "experts gate | up (GB/s)", "experts down");
    let (hh, ys, uni) = (DevBuf::new(dev, 32 * nu * ff * 2).map_err(|x| x.0)?, b.f32(32 * nu * n)?, DevBuf::new(dev, (1 + 32 * nu * 10) * 4).map_err(|x| x.0)?);
    let (fa, la) = (DevBuf::new(dev, 32 * s * n * 2).map_err(|x| x.0)?, DevBuf::new(dev, 32 * rank * 2).map_err(|x| x.0)?);
    let (lo, mixed, inj) = (b.f32(32 * rank)?, b.f32(32 * n)?, b.f32(32 * s)?);
    for t in [1usize, 2, 4, 8, 16, 32] {
        let ti = t as i64;
        let run = |ws: &[Prod], x: *const f32| -> std::result::Result<(), String> {
            let segs: Vec<Seg> = ws.iter().map(|(m, y, ys, post)| m.seg(0, m.rows, *y, *ys, *post)).collect();
            b.mv(&segs, x, ws[0].0.cols, t, &fa)
        };
        let y = big.fp();
        let a = b.time(3, 64, |i| {
            let m = gdn[i % gdn.len()];
            // SAFETY: rows of the results one matrix after another.
            unsafe { run(&[(&m.qkv, y, m.qkv.rows, 0), (&m.z, y.add(t * m.qkv.rows), m.z.rows, 0), (&m.beta, y.add(t * (m.qkv.rows + m.z.rows)), 32, 0), (&m.alpha, y.add(t * (m.qkv.rows + m.z.rows + 32)), 32, 0)], x.fp()) }
        })?;
        let o = b.time(3, 64, |i| run(&[(&gdn[i % gdn.len()].out, y, n, 0)], x.fp()))?;
        let hc = |i: usize| if i.is_multiple_of(2) { &layers[i / 2 % nl].hc_attn } else { &layers[i / 2 % nl].hc_ffn };
        let d = b.time(3, 64, |i| run(&[(&hc(i).down_inject, lo.fp(), rank, 1), (hc(i).inj.as_ref().ok_or("inj")?, inj.fp(), s, 2)], xn.fp()))?;
        let u = b.time(3, 64, |i| {
            let m = hc(i).up.seg(0, hc(i).up.rows, std::ptr::null_mut(), 0, 0);
            // SAFETY: the buffers hold 32 rows.
            let lp = b.tiles(lo.fp(), rank, t, &la)?;
            // SAFETY: as above.
            chk(unsafe { (p.hc_upmix)(dev.raw(), m.w, m.s, lo.fp(), lp, xn.fp(), mixed.fp(), rank as i64, n as i64, ti) }, "upmix")
        })?;
        let k = (t * nu) as i64;
        let ex = |i: usize, part: u8| -> std::result::Result<(), String> {
            let m = &layers[i % nl].moe;
            let ts = m.pk.as_ref().ok_or("scales")?.buf.fp().cast_const();
            // SAFETY: ids in range; the buffers hold 32 rows' slots.
            unsafe {
                let idp = idb.ptr().cast::<i32>().cast_const().add(i * 32 * nu);
                let up = uni.ptr().cast::<i32>();
                let un = if t > 1 { up.cast_const() } else { std::ptr::null() };
                if t > 1 {
                    chk((p.experts_index)(dev.raw(), idp, k, up), "index")?;
                }
                if part & 1 != 0 {
                    chk((p.experts_gu)(dev.raw(), NVFP4, m.gate.buf.ptr(), m.gate.stride as i64, m.up.off as i64, ts, idp, un, x.fp(), nu as i64, hh.ptr(), n as i64, ff as i64, k), "gu")?;
                }
                if part & 2 != 0 {
                    chk((p.experts_down)(dev.raw(), NVFP4, m.down.buf.ptr(), m.down.stride as i64, m.down.off as i64, ts, idp, un, hh.ptr(), ys.fp(), n as i64, ff as i64, k), "down")?;
                }
            }
            Ok(())
        };
        let idx = if t > 1 { b.time(3, 64, |i| ex(i, 0))? } else { 0.0 };
        let gu = b.time(3, 64, |i| ex(i, 1))? - idx;
        let dn = b.time(3, 64, |i| ex(i, 2))? - idx;
        // the distinct experts of the passes
        let uniq = (0..64).map(|i| { let mut v: Vec<i32> = ids[i * 32 * nu..i * 32 * nu + t * nu].to_vec(); v.sort_unstable(); v.dedup(); v.len() }).sum::<usize>() as f64 / 64.0;
        let xb = (ff * n) as f64 * 0.5625;
        let m0 = gdn[0];
        let hc0 = &layers[0].hc_attn;
        let r = |us: f64, bytes: f64| format!("{us:.1} ({:.0})", bytes / us / 1e3);
        println!("{t:>4} {:>22} {:>20} {:>20} {:>20} {:>24} {:>20}   index {idx:.1}, {uniq:.1} experts", r(a, mb(&[&m0.qkv, &m0.z, &m0.beta, &m0.alpha])), r(o, mb(&[&m0.out])),
                 r(d, mb(&[&hc0.down_inject, hc0.inj.as_ref().ok_or("inj")?])), r(u, mb(&[&hc0.up])), r(gu, uniq * 2.0 * xb), r(dn, uniq * xb));
    }
    // a prompt pass's
    println!("\n{tp} rows, ms a launch (TFLOPS):");
    let xa = DevBuf::new(dev, tp * n * 2 * 2).map_err(|x| x.0)?;
    let fl = |rows: usize, cols: usize, ms: f64| 2.0 * tp as f64 * rows as f64 * cols as f64 / ms / 1e9;
    let rt = b.time(3, 8, |_| {
        // SAFETY: tp rows.
        chk(unsafe { (p.rowtiles)(dev.raw(), x.fp(), n as i64, std::ptr::null(), tp as i64, n as i64, xa.ptr()) }, "rowtiles")
    })? / 1e3;
    let gm = |m: &Mat| -> std::result::Result<f64, String> {
        let sg = m.seg(0, m.rows, big.fp(), m.rows, 0);
        // SAFETY: xa holds tp rows of up to 2 n inputs; big the results.
        Ok(b.time(3, 4, |_| chk(unsafe { (p.gemm)(dev.raw(), 1, &sg, xa.ptr(), m.cols as i64, tp as i64) }, "gemm"))? / 1e3)
    };
    let (q, o) = (gm(&gdn[0].qkv)?, gm(&gdn[0].out)?);
    // the same with int8 activations: their time and their distance from float32
    let (x8, sx) = (DevBuf::new(dev, tp * n * 2).map_err(|x| x.0)?, b.f32(tp * 2 * n / 256)?);
    let qz = b.time(3, 8, |_| {
        // SAFETY: tp rows.
        chk(unsafe { (p.rowtiles_i8)(dev.raw(), x.fp(), n as i64, tp as i64, n as i64, x8.ptr(), sx.fp()) }, "int8 row tiles")
    })? / 1e3;
    let g8 = |m: &Mat| -> std::result::Result<f64, String> {
        let sg = m.seg(0, m.rows, big.fp(), m.rows, 0);
        // SAFETY: x8 holds tp rows of up to 2 n inputs; big the results.
        Ok(b.time(3, 4, |_| chk(unsafe { (p.gemm_i8)(dev.raw(), 1, &sg, x8.ptr(), sx.fp(), m.cols as i64, tp as i64) }, "int8 gemm"))? / 1e3)
    };
    let (q8, o8) = (g8(&gdn[0].qkv)?, g8(&gdn[0].out)?);
    let rows8 = |i8_form: bool| -> std::result::Result<Vec<f32>, String> {
        let m = &gdn[0].z;
        let sg = m.seg(0, m.rows, big.fp(), m.rows, 0);
        // SAFETY: as above, the matrix over n inputs.
        unsafe {
            if i8_form {
                chk((p.rowtiles_i8)(dev.raw(), x.fp(), n as i64, 130, n as i64, x8.ptr(), sx.fp()), "int8 row tiles")?;
                chk((p.gemm_i8)(dev.raw(), 1, &sg, x8.ptr(), sx.fp(), n as i64, 130), "int8 gemm")?;
            } else {
                chk((p.rowtiles)(dev.raw(), x.fp(), n as i64, std::ptr::null(), 130, n as i64, xa.ptr()), "rowtiles")?;
                chk((p.gemm)(dev.raw(), 1, &sg, xa.ptr(), n as i64, 130), "gemm")?;
            }
        }
        b.read(&big, 130 * m.rows)
    };
    let (h, i) = (rows8(false)?, rows8(true)?);
    println!("  with int8 activations: row tiles {qz:.3}; qkv {q8:.3} ({:.0}); out {o8:.3} ({:.0}); rel err against the half form {:.2e} (z, 130 rows)", fl(g.conv_dim(), n, q8), fl(n, g.inner(), o8), err(&i, &h).0);
    println!("  row tiles of {tp} x {n}: {rt:.3}; qkv {} x {n}: {q:.3} ({:.0}); out {n} x {}: {o:.3} ({:.0})", g.conv_dim(), fl(g.conv_dim(), n, q), g.inner(), fl(n, g.inner(), o));
    let idv: Vec<usize> = ids[..tp * nu].iter().map(|i| *i as usize).collect();
    // SAFETY: plain query.
    let (plan, rows) = plan_tiles(&idv, nu, ne, unsafe { (p.tile_rows)() } as usize);
    let ntiles = plan.tiles.len() / 3;
    let mut l = plan.token;
    l.extend_from_slice(&plan.slot);
    l.extend_from_slice(&plan.tiles);
    let lists = DevBuf::new(dev, l.len() * 4).map_err(|x| x.0)?;
    // SAFETY: plain ints as bytes.
    lists.write(0, unsafe { std::slice::from_raw_parts(l.as_ptr().cast::<u8>(), l.len() * 4) }).map_err(|x| x.0)?;
    let (ea, ha, yh, out, wd) = (DevBuf::new(dev, rows * n * 2).map_err(|x| x.0)?, DevBuf::new(dev, rows * ff * 2).map_err(|x| x.0)?, DevBuf::new(dev, tp * nu * n * 2).map_err(|x| x.0)?, b.f32(tp * n)?, b.dev(&vec![0.125; tp * nu])?);
    let lp = lists.ptr().cast::<i32>().cast_const();
    // SAFETY: as in pack_experts_prompt.
    let (slot, tiles) = unsafe { (lp.add(rows), lp.add(2 * rows)) };
    let part = |i: usize, which: u8| -> std::result::Result<(), String> {
        let m = &layers[i % nl].moe;
        let ts = m.pk.as_ref().ok_or("scales")?.buf.fp().cast_const();
        let (gt, dn) = (&m.gate, &m.down);
        // SAFETY: as in pack_experts_prompt.
        chk(unsafe {
            match which {
                0 => (p.rowtiles)(dev.raw(), x.fp(), n as i64, lp, rows as i64, n as i64, ea.ptr()),
                1 => (p.pexperts_gu)(dev.raw(), NVFP4, gt.buf.ptr(), gt.stride as i64, m.up.off as i64, ts, tiles, ntiles as i64, ea.ptr(), ha.ptr(), n as i64, ff as i64),
                2 => (p.pexperts_down)(dev.raw(), NVFP4, dn.buf.ptr(), dn.stride as i64, dn.off as i64, ts, tiles, ntiles as i64, ha.ptr(), slot, yh.ptr(), n as i64, ff as i64),
                _ => (p.pcombine)(dev.raw(), yh.ptr(), wd.fp(), out.fp(), tp as i64, nu as i64, n as i64),
            }
        }, "prompt experts")
    };
    let v: Vec<f64> = (0..4u8).map(|w| b.time(3, 8, |i| part(i, w)).map(|x| x / 1e3)).collect::<std::result::Result<_, _>>()?;
    let whole = b.time(3, 8, |i| (0..4u8).try_for_each(|w| part(i, w)))? / 1e3;
    println!("  routed experts, {ntiles} tiles, {rows} rows: gather {:.3}; gate | up {:.3} ({:.0}); down {:.3} ({:.0}); combine {:.3}; all four {whole:.3}", v[0], v[1], fl(nu * 2 * ff, n, v[1]), v[2],
             fl(nu * n, ff, v[2]), v[3]);
    Ok(())
}
