//! GLM-5.3's tools behind the command line's `info` and `kernels`.

use std::fmt::Write as _;
use std::path::Path;

use nextsycl_gguf::Gguf;

use crate::model::{Group, Model, Role};

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// A tiny deterministic generator (xorshift64*)
struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }
}

fn compare(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let (mut ab, mut aa, mut bb, mut dd, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
        dd += (x - y) * (x - y);
        mx = mx.max((x - y).abs());
    }
    (ab / (aa.sqrt() * bb.sqrt()).max(1e-30), (dd / bb.max(1e-30)).sqrt(), mx)
}

/// `nextsycl info`: the architecture and geometry, every tensor checked by role, bytes by group
pub fn info(f: &Gguf) -> Result<String, String> {
    let mut out = String::new();
    let _ = writeln!(out, "arch     : glm5-next ({})", f.meta("general.name").and_then(|v| v.as_str()).unwrap_or("?"));
    let m = Model::open(f).map_err(|e| e.0)?;
    let g = &m.g;
    let _ = writeln!(out, "scheme   : {:?} names", m.scheme);
    let _ = writeln!(out, "layers   : {} ({} dense, {} MoE; MLA at {:?}){}", g.n_layer, g.n_dense, g.n_layer - g.n_dense,
             (0..g.n_layer).filter(|l| g.is_mla(*l)).collect::<Vec<_>>(), if g.n_mtp > 0 { format!(" + {} MTP block", g.n_mtp) } else { " - no MTP block".into() });
    let _ = writeln!(out, "width    : hidden {}, vocab {}, dense FFN {}", g.n_embd, g.n_vocab, g.ffn_dense);
    let _ = writeln!(out, "experts  : {} of {} per token + {} shared, FFN {}, scale {} {}, SwiGLU limit {}", g.n_expert_used, g.n_expert, g.n_expert_shared, g.ffn_expert,
             g.expert_scale, if g.expert_norm { "(normalized)" } else { "" }, g.swiglu_limit);
    let _ = writeln!(out, "MLA      : {} heads of {}, q LoRA {}, kv LoRA {}; indexer {} heads of {}, top {}, pool {}", g.n_head, g.head_dim, g.q_lora, g.kv_lora,
             g.idx_heads, g.idx_dim, g.idx_top_k, g.idx_pool);
    let _ = writeln!(out, "KDA      : {} heads of {}, conv {}, gate rank {}, gate floor {}", g.kda_heads, g.kda_dim, g.kda_conv, g.kda_rank, g.kda_gate_low);
    let _ = writeln!(out, "hc       : {} streams, {} Sinkhorn iterations, eps {:e}; rms eps {:e}", g.hc, g.hc_iters, g.hc_eps, g.rms_eps);

    let errs = m.check();
    if errs.is_empty() {
        let _ = writeln!(out, "check    : every tensor present with the shape the runtime needs, none left over");
    } else {
        let _ = writeln!(out, "check    : {} problem{}", errs.len(), if errs.len() > 1 { "s" } else { "" });
        for e in errs.iter().take(40) {
            let _ = writeln!(out, "  {e}");
        }
    }

    let _ = writeln!(out, "bytes    :");
    let by = m.bytes();
    let mut groups: std::collections::BTreeMap<Group, u64> = std::collections::BTreeMap::new();
    for ((grp, ty), (b, n)) in &by {
        *groups.entry(*grp).or_default() += b;
        let _ = writeln!(out, "  {:<10} {:<8} {:>8.2} GiB  {:>4} tensors", format!("{grp:?}"), ty.name(), gib(*b), n);
    }
    for (grp, b) in &groups {
        let _ = writeln!(out, "  {:<19} {:>8.2} GiB", format!("{grp:?}"), gib(*b));
    }
    let e = (g.n_dense..g.n_layer).map(|l| m.expert_bytes(l)).collect::<Vec<_>>();
    let (lo, hi) = (e.iter().min().copied().unwrap_or(0), e.iter().max().copied().unwrap_or(0));
    let _ = writeln!(out, "expert   : {:.1}-{:.1} MiB each (gate + up + down), {:.2}-{:.2} GiB per layer; a token reads {:.2} GiB of routed experts",
             lo as f64 / 1048576.0, hi as f64 / 1048576.0, gib(lo * g.n_expert), gib(hi * g.n_expert),
             gib(e.iter().sum::<u64>() * g.n_expert_used));
    if !errs.is_empty() {
        print!("{out}");
        return Err(format!("{} layout problem(s)", errs.len()));
    }
    Ok(out)
}


/// `nextsycl kernels`: each stored weight type of the file through the decode kernels against the exact path (expand
/// to float32, multiply), on a real matrix of that type; and the decode kernel's rate.
pub fn kernels(model: &Path, gpu: usize) -> Result<(), String> {
    use crate::ops::Ops;
    use nextsycl_core::DevBuf;
    let e = |x: nextsycl_core::Error| x.0;
    let f = Gguf::open(model).map_err(|e| e.0)?;
    let m = Model::open(&f).map_err(|e| e.0)?;
    let g = nextsycl_core::Gpu::open(gpu).map_err(e)?;
    let o = Ops::new(g.clone()).map_err(e)?;
    println!("gpu: {}", g.name);
    // one matrix per (type, role kind): routed experts' expert 0, else the whole matrix
    let mut picks: Vec<(String, nextsycl_gguf::GType, usize, usize, Vec<u8>)> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for l in 0..m.g.n_layer {
        for r in m.roles(l) {
            let Some(t) = m.tensor(l, r) else { continue };
            if t.shape.len() < 2 || t.ty == nextsycl_gguf::GType::F32 || !seen.insert((t.ty, matches!(r, Role::ExpGate | Role::ExpUp | Role::ExpDown))) {
                continue;
            }
            let (rows, cols) = (t.shape[t.shape.len() - 2] as usize, t.shape[t.shape.len() - 1] as usize);
            let bytes = t.ty.bytes((rows * cols) as u64).unwrap_or(0) as usize;
            let mut b = vec![0u8; bytes];
            f.read_into(t, 0, &mut b).map_err(|e| e.0)?;
            picks.push((t.name.clone(), t.ty, rows, cols, b));
        }
    }
    let mut rng = Rng(12345);
    println!("{:<34} {:<8} {:>12} {:>10} {:>10} {:>11}", "matrix", "type", "rows x cols", "1 col err", "4 col err", "1 col rate");
    for (name, ty, rows, cols, bytes) in picks {
        let w = DevBuf::new(&g, bytes.len()).map_err(e)?;
        w.write(0, &bytes).map_err(e)?;
        // copies of the matrix past the caches (512 MB in all): the "cold" rates cycle through them, as a token's
        // pass reads each matrix once (the hot rates rerun one matrix, mostly from L2)
        let copies: Vec<DevBuf> = (0..(512 << 20) / bytes.len().max(1)).map(|_| {
            let c = DevBuf::new(&g, bytes.len()).map_err(e)?;
            c.write(0, &bytes).map_err(e)?;
            Ok::<_, String>(c)
        }).collect::<Result<_, String>>()?;
        let wf = DevBuf::f32(&g, rows * cols).map_err(e)?;
        o.dequant(ty.code(), &w, 0, bytes.len(), rows * cols, &wf).map_err(e)?;
        if !o.mmvq_supported(ty.code()) {
            println!("{name:<34} {:<8} {:>12} no decode kernel", ty.name(), format!("{rows}x{cols}"));
            continue;
        }
        let mut errs = Vec::new();
        let (mut rate, mut cold) = (0.0, 0.0);
        for nc in [1usize, 4] {
            let xs: Vec<f32> = (0..nc * cols).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let x = DevBuf::from_f32(&g, &xs).map_err(e)?;
            let yr = DevBuf::f32(&g, nc * rows).map_err(e)?;
            o.gemm(nc, rows, cols, &x, &wf, &yr, false).map_err(e)?;
            let q = DevBuf::new(&g, o.q8_1_bytes(cols, nc)).map_err(e)?;
            o.quantize_q8_1((&x, 0), &q, cols, nc).map_err(e)?;
            let y = DevBuf::f32(&g, nc * rows).map_err(e)?;
            o.mmvq(ty.code(), (&w, 0), bytes.len(), &q, (&y, 0), cols, rows, nc).map_err(e)?;
            let (_, rel, _) = compare(&y.to_f32().map_err(e)?, &yr.to_f32().map_err(e)?);
            errs.push(rel);
            if nc == 1 {
                g.sync().map_err(e)?;
                let n = 50;
                let t0 = std::time::Instant::now();
                for _ in 0..n {
                    o.mmvq(ty.code(), (&w, 0), bytes.len(), &q, (&y, 0), cols, rows, 1).map_err(e)?;
                }
                g.sync().map_err(e)?;
                rate = bytes.len() as f64 * n as f64 / t0.elapsed().as_secs_f64() / 1e9;
                g.sync().map_err(e)?;
                let t0 = std::time::Instant::now();
                for c in &copies {
                    o.mmvq(ty.code(), (c, 0), bytes.len(), &q, (&y, 0), cols, rows, 1).map_err(e)?;
                }
                g.sync().map_err(e)?;
                cold = bytes.len() as f64 * copies.len() as f64 / t0.elapsed().as_secs_f64() / 1e9;
            }
        }
        println!("{name:<34} {:<8} {:>12} {:>10.2e} {:>10.2e} {:>8.0} GB/s hot, {cold:.0} cold", ty.name(), format!("{rows}x{cols}"), errs[0], errs[1], rate);
        // the silo's product of the type too (float activations): its error against the exact path, its rate, and
        // whether a 4-column call's first row equals the 1-column call (verify passes must equal one-token passes)
        if o.silo_mmv(ty.code()) {
            let xs: Vec<f32> = (0..4 * cols).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
            let x = DevBuf::from_f32(&g, &xs).map_err(e)?;
            let yr = DevBuf::f32(&g, 4 * rows).map_err(e)?;
            o.gemm(4, rows, cols, &x, &wf, &yr, false).map_err(e)?;
            let y4 = DevBuf::f32(&g, 4 * rows).map_err(e)?;
            o.mmv_silo(ty.code(), (&w, 0), bytes.len(), (&x, 0), (&y4, 0), cols, rows, 4).map_err(e)?;
            let y1 = DevBuf::f32(&g, rows).map_err(e)?;
            o.mmv_silo(ty.code(), (&w, 0), bytes.len(), (&x, 0), (&y1, 0), cols, rows, 1).map_err(e)?;
            let (v4, v1) = (y4.to_f32().map_err(e)?, y1.to_f32().map_err(e)?);
            let (_, rel, _) = compare(&v4, &yr.to_f32().map_err(e)?);
            let same = v4[..rows].iter().zip(&v1).all(|(a, b)| a.to_bits() == b.to_bits());
            g.sync().map_err(e)?;
            let n = 50;
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                o.mmv_silo(ty.code(), (&w, 0), bytes.len(), (&x, 0), (&y1, 0), cols, rows, 1).map_err(e)?;
            }
            g.sync().map_err(e)?;
            let srate = bytes.len() as f64 * n as f64 / t0.elapsed().as_secs_f64() / 1e9;
            g.sync().map_err(e)?;
            let t0 = std::time::Instant::now();
            for c in &copies {
                o.mmv_silo(ty.code(), (c, 0), bytes.len(), (&x, 0), (&y1, 0), cols, rows, 1).map_err(e)?;
            }
            g.sync().map_err(e)?;
            let scold = bytes.len() as f64 * copies.len() as f64 / t0.elapsed().as_secs_f64() / 1e9;
            println!("{:<34} {:<8} {:>12} {:>10} {:>10.2e} {:>8.0} GB/s hot, {scold:.0} cold  (silo; 1 col = 4 col row 0: {same})", "", "", "", "", rel, srate);
        }
    }
    fusion_proofs(&f, &m, &g, &o, &mut rng)
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The silo's launch fusions (kda.cpp) against the launches they replace, bit for bit, on the file's real matrices
/// (a KDA layer's, an MoE layer's expert) at 1..8 columns; and their time hot (what a token's launches cost apart or fused)
#[allow(clippy::type_complexity)]
fn fusion_proofs(f: &Gguf, m: &Model, g: &std::sync::Arc<nextsycl_core::Gpu>, o: &crate::ops::Ops, rng: &mut Rng) -> Result<(), String> {
    use nextsycl_core::DevBuf;
    let e = |x: nextsycl_core::Error| x.0;
    let load = |l: u64, r: Role| -> Result<Option<(nextsycl_gguf::GType, usize, usize, DevBuf, usize)>, String> {
        let Some(t) = m.tensor(l, r) else { return Ok(None) };
        let (rows, cols) = (t.shape[t.shape.len() - 2] as usize, t.shape[t.shape.len() - 1] as usize);
        let bytes = t.ty.bytes((rows * cols) as u64).unwrap_or(0) as usize;
        let mut b = vec![0u8; bytes];
        f.read_into(t, 0, &mut b).map_err(|x| x.0)?;
        let d = DevBuf::new(g, bytes).map_err(e)?;
        d.write(0, &b).map_err(e)?;
        Ok(Some((t.ty, rows, cols, d, bytes)))
    };
    let timeit = |n: usize, mut run: Box<dyn FnMut() -> Result<(), String> + '_>| -> Result<f64, String> {
        g.sync().map_err(e)?;
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            run()?;
        }
        g.sync().map_err(e)?;
        Ok(t0.elapsed().as_secs_f64() / n as f64 * 1e6)
    };
    let rand = |rng: &mut Rng, n: usize| -> Vec<f32> { (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * 3.0).collect() };
    let Some(kl) = (0..m.g.n_layer).find(|l| !m.g.is_mla(*l)) else { return Ok(()) };
    // ---- the IQ3_S float grid (mmv.cpp / kda.cpp iq3s_group_f) against the byte grid, on the products that read it
    if o.silo_mmv(21) {
        let was = o.iq3s_fgrid(-1);
        let el = m.g.n_dense;
        let mut mats = Vec::new();
        for (l, r) in [(kl, Role::KdaQ), (el, Role::ExpGate), (el, Role::ShDown)] {
            if let Some(w) = load(l, r)?.filter(|w| w.0.code() == 21) {
                mats.push((format!("{r:?} {}x{}", w.1, w.2), w));
            }
        }
        let roles = [Role::KdaQ, Role::KdaK, Role::KdaV, Role::KdaFA, Role::KdaGA, Role::KdaBeta];
        let ws: Vec<_> = roles.iter().filter_map(|r| load(kl, *r).ok().flatten()).collect();
        let types: Vec<(u32, usize)> = ws.iter().map(|w| (w.0.code(), w.1)).collect();
        let inproj = ws.len() == 6 && o.kda_inproj_ok(&types, ws[0].2, 1);
        let mut ok = true;
        for nc in 1..=8usize {
            for (name, w) in &mats {
                let x = DevBuf::from_f32(g, &rand(rng, nc * w.2)).map_err(e)?;
                let mut out = Vec::new();
                for fg in [0, 1, 2] {
                    o.iq3s_fgrid(fg);
                    let y = DevBuf::f32(g, nc * w.1).map_err(e)?;
                    o.mmv_silo(21, (&w.3, 0), w.4, (&x, 0), (&y, 0), w.2, w.1, nc).map_err(e)?;
                    out.push(y.to_f32().map_err(e)?);
                }
                if !bits_equal(&out[0], &out[1]) || !bits_equal(&out[0], &out[2]) {
                    ok = false;
                    println!("  float grid, {name}, {nc} columns: DIFFERENT");
                }
            }
            if inproj {
                let cols = ws[0].2;
                let x = DevBuf::from_f32(g, &rand(rng, nc * cols)).map_err(e)?;
                let q = DevBuf::new(g, o.q8_1_bytes(cols, nc)).map_err(e)?;
                o.quantize_q8_1((&x, 0), &q, cols, nc).map_err(e)?;
                let mut out = Vec::new();
                for fg in [0, 1, 2] {
                    o.iq3s_fgrid(fg);
                    let ys: Vec<DevBuf> = ws.iter().map(|w| DevBuf::f32(g, nc * w.1)).collect::<Result<_, _>>().map_err(e)?;
                    let table: Vec<(u32, &DevBuf, &DevBuf, usize)> = ws.iter().zip(&ys).map(|(w, y)| (w.0.code(), &w.3, y, w.1)).collect();
                    o.kda_inproj(&table, &x, Some(&q), cols, nc).map_err(e)?;
                    let mut all = Vec::new();
                    for y in &ys {
                        all.extend(y.to_f32().map_err(e)?);
                    }
                    out.push(all);
                }
                if !bits_equal(&out[0], &out[1]) || !bits_equal(&out[0], &out[2]) {
                    ok = false;
                    println!("  float grid, the six input products, {nc} columns: DIFFERENT");
                }
            }
        }
        let mut times = Vec::new();
        for (name, w) in &mats {
            let x = DevBuf::from_f32(g, &rand(rng, w.2)).map_err(e)?;
            let y = DevBuf::f32(g, w.1).map_err(e)?;
            let mut t = [0f64; 3];
            for fg in [0, 1, 2] {
                o.iq3s_fgrid(fg);
                t[fg as usize] = timeit(200, Box::new(|| o.mmv_silo(21, (&w.3, 0), w.4, (&x, 0), (&y, 0), w.2, w.1, 1).map_err(e)))?;
            }
            times.push(format!("{name} {:.1} / {:.1} / {:.1} us", t[0], t[1], t[2]));
        }
        if inproj {
            let cols = ws[0].2;
            let x = DevBuf::from_f32(g, &rand(rng, cols)).map_err(e)?;
            let q = DevBuf::new(g, o.q8_1_bytes(cols, 1)).map_err(e)?;
            let ys: Vec<DevBuf> = ws.iter().map(|w| DevBuf::f32(g, w.1)).collect::<Result<_, _>>().map_err(e)?;
            let table: Vec<(u32, &DevBuf, &DevBuf, usize)> = ws.iter().zip(&ys).map(|(w, y)| (w.0.code(), &w.3, y, w.1)).collect();
            let mut t = [0f64; 3];
            for fg in [0, 1, 2] {
                o.iq3s_fgrid(fg);
                t[fg as usize] = timeit(100, Box::new(|| o.kda_inproj(&table, &x, Some(&q), cols, 1).map_err(e)))?;
            }
            times.push(format!("six input products {:.1} / {:.1} / {:.1} us", t[0], t[1], t[2]));
        }
        o.iq3s_fgrid(was);
        println!("IQ3_S weight decode variants 1 (float grid + sign flip) and 2 (byte grid + sign flip) against 0 (silo mmv.cpp, kda.cpp), 1..8 columns: {}   hot, 1 column, 0 / 1 / 2: {}", if ok { "bit-identical" } else { "DIFFERENT" },
                 times.join(", "));
    }
    println!("fusion proofs (silo kda.cpp), KDA layer {kl}:");
    // ---- f_b + g_b
    if let (Some(fb), Some(gb)) = (load(kl, Role::KdaFB)?, load(kl, Role::KdaGB)?) {
        let (ty, rows, cols) = (fb.0.code(), fb.1, fb.2);
        if o.kda_fbgb_ok(ty, cols, rows, 1) && gb.0 == fb.0 {
            let mut ok = true;
            for nc in 1..=8usize {
                let (xf, xg) = (DevBuf::from_f32(g, &rand(rng, nc * cols)).map_err(e)?, DevBuf::from_f32(g, &rand(rng, nc * cols)).map_err(e)?);
                let q = DevBuf::new(g, o.q8_1_bytes(cols, nc)).map_err(e)?;
                let (rf, rg) = (DevBuf::f32(g, nc * rows).map_err(e)?, DevBuf::f32(g, nc * rows).map_err(e)?);
                o.quantize_q8_1((&xf, 0), &q, cols, nc).map_err(e)?;
                o.mmvq(ty, (&fb.3, 0), fb.4, &q, (&rf, 0), cols, rows, nc).map_err(e)?;
                o.quantize_q8_1((&xg, 0), &q, cols, nc).map_err(e)?;
                o.mmvq(ty, (&gb.3, 0), gb.4, &q, (&rg, 0), cols, rows, nc).map_err(e)?;
                let (yf, yg) = (DevBuf::f32(g, nc * rows).map_err(e)?, DevBuf::f32(g, nc * rows).map_err(e)?);
                o.kda_fbgb(&fb.3, &gb.3, &xf, &xg, &yf, &yg, cols, rows, nc).map_err(e)?;
                let same = bits_equal(&yf.to_f32().map_err(e)?, &rf.to_f32().map_err(e)?) && bits_equal(&yg.to_f32().map_err(e)?, &rg.to_f32().map_err(e)?);
                ok &= same;
                if !same {
                    println!("  f_b + g_b {rows}x{cols}, {nc} columns: DIFFERENT");
                }
            }
            let (xf, xg) = (DevBuf::from_f32(g, &rand(rng, cols)).map_err(e)?, DevBuf::from_f32(g, &rand(rng, cols)).map_err(e)?);
            let q = DevBuf::new(g, o.q8_1_bytes(cols, 1)).map_err(e)?;
            let (yf, yg) = (DevBuf::f32(g, rows).map_err(e)?, DevBuf::f32(g, rows).map_err(e)?);
            let sep = timeit(200, Box::new(|| {
                o.quantize_q8_1((&xf, 0), &q, cols, 1).map_err(e)?;
                o.mmvq(ty, (&fb.3, 0), fb.4, &q, (&yf, 0), cols, rows, 1).map_err(e)?;
                o.quantize_q8_1((&xg, 0), &q, cols, 1).map_err(e)?;
                o.mmvq(ty, (&gb.3, 0), gb.4, &q, (&yg, 0), cols, rows, 1).map_err(e)
            }))?;
            let fused = timeit(200, Box::new(|| o.kda_fbgb(&fb.3, &gb.3, &xf, &xg, &yf, &yg, cols, rows, 1).map_err(e)))?;
            println!("  f_b + g_b {rows}x{cols} IQ4_NL, 1..8 columns: {}   hot, 1 column: {sep:.1} us apart (4 launches), {fused:.1} us fused (1)", if ok { "bit-identical" } else { "DIFFERENT" });
        } else {
            println!("  f_b + g_b: not supported on this file's shape / type");
        }
    }
    // ---- the six input products
    let roles = [Role::KdaQ, Role::KdaK, Role::KdaV, Role::KdaFA, Role::KdaGA, Role::KdaBeta];
    let ws: Vec<_> = roles.iter().map(|r| load(kl, *r)).collect::<Result<Vec<_>, String>>()?;
    if ws.iter().all(|w| w.is_some()) {
        let ws: Vec<_> = ws.into_iter().map(|w| w.unwrap()).collect();
        let cols = ws[0].2;
        let types: Vec<(u32, usize)> = ws.iter().map(|w| (w.0.code(), w.1)).collect();
        if o.kda_inproj_ok(&types, cols, 1) && ws.iter().all(|w| w.2 == cols) {
            let q4 = ws.iter().any(|w| w.0.code() == 12);
            let mut ok = true;
            // the separate path as the engine runs it (matmul: the silo's float product for IQ3_S, quantize + mmvq else)
            let separate = |x: &DevBuf, nc: usize, q: &DevBuf, ys: &[DevBuf]| -> Result<(), String> {
                for (w, y) in ws.iter().zip(ys) {
                    if w.0.code() == 21 && o.silo_mmv(21) {
                        o.mmv_silo(21, (&w.3, 0), w.4, (x, 0), (y, 0), cols, w.1, nc).map_err(e)?;
                    } else {
                        o.quantize_q8_1((x, 0), q, cols, nc).map_err(e)?;
                        o.mmvq(w.0.code(), (&w.3, 0), w.4, q, (y, 0), cols, w.1, nc).map_err(e)?;
                    }
                }
                Ok(())
            };
            for nc in 1..=8usize {
                let x = DevBuf::from_f32(g, &rand(rng, nc * cols)).map_err(e)?;
                let q = DevBuf::new(g, o.q8_1_bytes(cols, nc)).map_err(e)?;
                let refs: Vec<DevBuf> = ws.iter().map(|w| DevBuf::f32(g, nc * w.1)).collect::<Result<_, _>>().map_err(e)?;
                separate(&x, nc, &q, &refs)?;
                let ys: Vec<DevBuf> = ws.iter().map(|w| DevBuf::f32(g, nc * w.1)).collect::<Result<_, _>>().map_err(e)?;
                if q4 {
                    o.quantize_q8_1((&x, 0), &q, cols, nc).map_err(e)?;
                }
                let table: Vec<(u32, &DevBuf, &DevBuf, usize)> = ws.iter().zip(&ys).map(|(w, y)| (w.0.code(), &w.3, y, w.1)).collect();
                o.kda_inproj(&table, &x, q4.then_some(&q), cols, nc).map_err(e)?;
                for (i, (a, b)) in ys.iter().zip(&refs).enumerate() {
                    if !bits_equal(&a.to_f32().map_err(e)?, &b.to_f32().map_err(e)?) {
                        ok = false;
                        println!("  input product {} ({} {}x{}), {nc} columns: DIFFERENT", i, ws[i].0.name(), ws[i].1, cols);
                    }
                }
            }
            let x = DevBuf::from_f32(g, &rand(rng, cols)).map_err(e)?;
            let q = DevBuf::new(g, o.q8_1_bytes(cols, 1)).map_err(e)?;
            let ys: Vec<DevBuf> = ws.iter().map(|w| DevBuf::f32(g, w.1)).collect::<Result<_, _>>().map_err(e)?;
            let sep = timeit(100, Box::new(|| separate(&x, 1, &q, &ys)))?;
            let table: Vec<(u32, &DevBuf, &DevBuf, usize)> = ws.iter().zip(&ys).map(|(w, y)| (w.0.code(), &w.3, y, w.1)).collect();
            let fused = timeit(100, Box::new(|| {
                if q4 {
                    o.quantize_q8_1((&x, 0), &q, cols, 1).map_err(e)?;
                }
                o.kda_inproj(&table, &x, q4.then_some(&q), cols, 1).map_err(e)
            }))?;
            let names: Vec<String> = ws.iter().map(|w| format!("{} {}", w.0.name(), w.1)).collect();
            println!("  six input products ({}): {}   hot, 1 column: {sep:.1} us apart, {fused:.1} us fused", names.join(", "), if ok { "bit-identical" } else { "DIFFERENT" });
        } else {
            println!("  six input products: not supported on this file's types");
        }
    }
    // ---- routed experts: gate | up + SwiGLU + q8_1
    let Some(el) = (m.g.n_dense..m.g.n_layer).next() else { return Ok(()) };
    if let (Some(gt), Some(up), Some(dn)) = (load(el, Role::ExpGate)?, load(el, Role::ExpUp)?, load(el, Role::ExpDown)?) {
        let (n_ff, n_embd) = (gt.1, gt.2);
        let (gu, dty) = (gt.0.code(), dn.0.code());
        if gt.0 == up.0 && o.moe_guq_ok(gu, n_embd, n_ff) && o.moe_grouped_supported(gu, dty, n_embd, n_ff) {
            // one expert's blob [gate | up | down] shared by every group of the table
            let mut blob = vec![0u8; gt.4 + up.4 + dn.4];
            let bufs = [(&gt.3, gt.4), (&up.3, up.4), (&dn.3, dn.4)];
            let mut at = 0;
            let mut host = vec![0u8; 0];
            for (b, n) in bufs {
                host.resize(n, 0);
                b.read(0, &mut host).map_err(e)?;
                blob[at..at + n].copy_from_slice(&host);
                at += n;
            }
            let bd = DevBuf::new(g, blob.len()).map_err(e)?;
            bd.write(0, &blob).map_err(e)?;
            let mut ok = true;
            // groups of 1, 2, 3 and 8 entries (a decode pass of up to 8 tokens), tokens 0..8
            let counts = [1usize, 2, 3, 8];
            let entries: usize = counts.iter().sum();
            let groups = counts.len();
            let mut tb: Vec<u8> = Vec::new();
            for _ in 0..groups {
                tb.extend((bd.ptr() as u64).to_le_bytes());
            }
            let mut start = 0i32;
            tb.extend(start.to_le_bytes());
            for c in counts {
                start += c as i32;
                tb.extend(start.to_le_bytes());
            }
            tb.extend((groups as i32).to_le_bytes());
            for i in 0..entries as i32 {
                tb.extend(i.to_le_bytes());
            }
            for i in 0..entries {
                tb.extend(((i * 3) as i32 % 8).to_le_bytes());
            }
            let table = DevBuf::new(g, tb.len()).map_err(e)?;
            table.write(0, &tb).map_err(e)?;
            let x = DevBuf::from_f32(g, &rand(rng, 8 * n_embd)).map_err(e)?;
            let xq = DevBuf::new(g, o.q8_1_bytes(n_embd, 8)).map_err(e)?;
            o.quantize_q8_1((&x, 0), &xq, n_embd, 8).map_err(e)?;
            let sb = o.moe_scratch_bytes(entries, n_ff);
            let (s_ref, s_new) = (DevBuf::new(g, sb).map_err(e)?, DevBuf::new(g, sb).map_err(e)?);
            let out = DevBuf::f32(g, entries * n_embd).map_err(e)?;
            let al = |b: usize| (b + 255) & !255;
            for limit in [0.0f32, 10.0] {
                o.moe_grouped(gu, dty, n_embd, n_ff, &table, groups, entries, &xq, &s_ref, &out, limit, 4, 1, false).map_err(e)?;
                o.moe_guq(gu, n_embd, n_ff, &table, groups, entries, &xq, &s_new, limit).map_err(e)?;
                let (mut a, mut b) = (vec![0u8; sb], vec![0u8; sb]);
                s_ref.read(0, &mut a).map_err(e)?;
                s_new.read(0, &mut b).map_err(e)?;
                let f1 = al(entries * n_ff * 4);
                let hq = o.q8_1_bytes(n_ff, entries);
                let hf = entries * n_ff * 4;
                let same = a[2 * f1..2 * f1 + hf] == b[2 * f1..2 * f1 + hf] && a[3 * f1..3 * f1 + hq] == b[3 * f1..3 * f1 + hq];
                ok &= same;
                if !same {
                    println!("  experts gate | up + SwiGLU + q8_1, limit {limit}: DIFFERENT");
                }
            }
            let t_sep = timeit(100, Box::new(|| o.moe_grouped(gu, dty, n_embd, n_ff, &table, groups, entries, &xq, &s_ref, &out, 10.0, 4, 1, false).map_err(e)))?;
            let t_new = timeit(100, Box::new(|| o.moe_guq(gu, n_embd, n_ff, &table, groups, entries, &xq, &s_new, 10.0).map_err(e)))?;
            println!("  experts gate | up + SwiGLU + q8_1 ({} {n_ff}x{n_embd}, groups of 1, 2, 3, 8 entries): {}   hot: {t_sep:.1} us apart (2 launches), {t_new:.1} us fused (1)",
                     gt.0.name(), if ok { "bit-identical" } else { "DIFFERENT" });
        } else {
            println!("  experts gate | up + q8_1: not supported on this file's types");
        }
    }
    Ok(())
}

