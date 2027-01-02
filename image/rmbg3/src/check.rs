//! The engine against reference/rmbg3/ref.py's dumps (diffusers' BriaFibo2Pipeline): each stage fed the reference's own
//! input, so a stage's error is its own.
//!
//! ```text
//!   picture  the picture, the reference's crop          -> vae_in, te_pic and its patches
//!   ids      the instruction around the picture         -> ids (exactly)
//!   encoder  te_pic                                     -> te_LL (the layers the bundles are made of)
//!   vae in   vae_in                                     -> ctx
//!   text     te_LL (the reference's)                    -> gist
//!   step     lat_i (the reference's)                    -> nr_out, l*_out (step 0), vel_i
//!   vae out  lat_final (the reference's)                -> rgb
//!   matte    the picture alone, all ours                -> matte.png
//! ```

use std::path::Path;

use nextsycl_core::DevBuf;
use nextsycl_diffusion::torch_rng::Mt19937;
use nextsycl_image::{Error, Picture, Result};
use nextsycl_qwen3vl::vision::patches;

use crate::dit::{self, patchify, TEXT};
use crate::encoder::{BUNDLES, HIDDEN};
use crate::ffi;
use crate::{seen_copy, sigmas, Rmbg3, Times, STEPS};

/// A .npy file: its shape and values (float32 or int32)
pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let bad = |m: &str| Error(format!("{}: {m}", path.display()));
    let b = std::fs::read(path).map_err(|e| bad(&e.to_string()))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" || b[6] != 1 {
        return Err(bad("not a version 1 .npy"));
    }
    let at = 10 + u16::from_le_bytes([b[8], b[9]]) as usize;
    let head = String::from_utf8_lossy(&b[10..at]).to_string();
    let shape = head.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let four = b[at..].chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]);
    let v = if head.contains("'<f4'") {
        four.map(f32::from_le_bytes).collect()
    } else if head.contains("'<i4'") {
        four.map(|c| i32::from_le_bytes(c) as f32).collect()
    } else {
        return Err(bad(&head));
    };
    Ok((shape, v))
}

/// A stage's relative L2 error, largest difference and cosine, logged; the relative error back
fn note(name: &str, got: &[f32], want: &[f32], log: &mut dyn FnMut(String)) -> f64 {
    let (mut e2, mut w2, mut g2, mut dot, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let (g, w) = (*g as f64, *w as f64);
        e2 += (g - w) * (g - w);
        w2 += w * w;
        g2 += g * g;
        dot += g * w;
        mx = mx.max((g - w).abs());
    }
    let rel = (e2 / w2.max(1e-30)).sqrt();
    let odd = if got.len() != want.len() { format!("  LENGTHS {} vs {}", got.len(), want.len()) } else { String::new() };
    log(format!("{name:<12} rel {rel:.2e}  max {mx:.3e}  cos {:.6}  ({} values){odd}", dot / (w2.sqrt() * g2.sqrt()).max(1e-30), want.len()));
    if got.len() != want.len() { f64::INFINITY } else { rel }
}

/// Two mattes: the mean difference, and the share of pixels more than 8 levels apart
pub fn mattes(name: &str, a: &Picture, b: &Picture, log: &mut dyn FnMut(String)) -> f64 {
    let n = a.data.len().min(b.data.len()).max(1) as f64;
    let d: Vec<u8> = a.data.iter().zip(&b.data).map(|(x, y)| x.abs_diff(*y)).collect();
    let mad = d.iter().map(|v| *v as f64).sum::<f64>() / n;
    log(format!("{name:<12} mean difference {mad:.3} of 255, {:.4}% of pixels off by more than 8, max {}", d.iter().filter(|v| **v > 8).count() as f64 * 100.0 / n, d.iter().max().unwrap_or(&0)));
    if a.data.len() != b.data.len() { f64::INFINITY } else { mad }
}

/// [3, h, w] as [h, w, 3]
fn last(v: &[f32], h: usize, w: usize) -> Vec<f32> {
    (0..h * w).flat_map(|p| (0..3).map(move |c| v[c * h * w + p])).collect()
}

/// The reference's picture: scaled to cover the working size, the middle cut out
fn cover(p: &Picture, w: u32, h: u32) -> Picture {
    let s = (h as f64 / p.height as f64).max(w as f64 / p.width as f64);
    let (rw, rh) = ((p.width as f64 * s).ceil() as u32, (p.height as f64 * s).ceil() as u32);
    let r = p.resize_lanczos(rw, rh);
    let (x0, y0) = (((rw - w) / 2) as usize, ((rh - h) / 2) as usize);
    let data = (0..h as usize).flat_map(|y| {
        let at = ((y0 + y) * rw as usize + x0) * 3;
        r.data[at..at + w as usize * 3].iter().copied()
    }).collect();
    Picture { width: w, height: h, channels: 3, data }
}

impl Rmbg3 {
    /// `n` halves on the card as floats here
    fn floats(&self, b: &DevBuf, n: usize) -> Result<Vec<f32>> {
        let f = DevBuf::f32(&self.nsd.gpu, n)?;
        b.bounds(0, n * 2)?;
        // SAFETY: n halves in (checked), n floats out.
        ffi::check(unsafe { (ffi::api()?.to_float)(self.nsd.gpu.raw(), b.ptr(), f.fp(), n as i64) }, "to float")?;
        f.to_f32()
    }

    fn halves(&self, v: &[f32]) -> Result<DevBuf> {
        let (f, h) = (DevBuf::from_f32(&self.nsd.gpu, v)?, DevBuf::new(&self.nsd.gpu, v.len() * 2)?);
        // SAFETY: as many floats in as halves out.
        ffi::check(unsafe { (ffi::api()?.to_half)(self.nsd.gpu.raw(), f.fp(), h.ptr(), v.len() as i64) }, "to half")?;
        self.nsd.gpu.sync()?;
        Ok(h)
    }
}

/// Every stage against the dumps in `dir`, of the picture `dir`/picture.png (ours.png written to `out`); an error when one
/// is further off than its bound. The bounds catch a mistake, not a drift: docs/ports/rmbg-3.0.md has what was measured
pub fn run(e: &Rmbg3, dir: &Path, out: &Path, log: &mut dyn FnMut(String)) -> Result<()> {
    let npy = |n: &str| read_npy(&dir.join(format!("{n}.npy")));
    let mut worst: Vec<(String, f64, f64)> = Vec::new();
    let (s, vae_in) = npy("vae_in")?;
    let (h, w) = (s[1], s[2]);
    let (ph, pw) = (h / 16, w / 16);
    let pic = Picture::read_png(&dir.join("picture.png")).map_err(Error)?.rgb();
    let cut = cover(&pic, w as u32, h as u32);
    let rgb: Vec<f32> = cut.data.iter().map(|v| *v as f32 / 127.5 - 1.0).collect();
    let want_in = last(&vae_in, h, w);
    worst.push(("picture".into(), note("picture", &rgb, &want_in, log), 2e-3));
    let grid = npy("grid")?.1;
    let seen = seen_copy(&cut);
    let (sh, sw) = (grid[1] as usize * 16, grid[2] as usize * 16);
    if (seen.height as usize, seen.width as usize) != (sh, sw) {
        return Err(Error(format!("the encoder's copy is {}x{}, the reference's {sw}x{sh}", seen.width, seen.height)));
    }
    let bytes: Vec<f32> = seen.data.iter().map(|v| *v as f32).collect();
    worst.push(("patches".into(), note("patches", &patches(&bytes, sh, sw)?.0, &npy("patches")?.1, log), 1e-2));
    let ids: Vec<u32> = npy("ids")?.1.iter().map(|v| *v as u32).collect();
    let same = ids == e.enc.ids(sh * sw / 1024);
    log(format!("ids          {} tokens, {}", ids.len(), if same { "the same" } else { "DIFFERENT" }));
    if !same {
        return Err(Error("the instruction's tokens differ".into()));
    }
    let n = ids.len();
    // the encoder's states as the bundles hold them (half, unit RMS), a layer at a time
    let (ours, ..) = e.enc.encode(&e.nsd, &seen)?;
    let mut te = std::collections::BTreeMap::new();
    for (b, layers) in ours.iter().zip(&BUNDLES) {
        let v = e.floats(b, n * TEXT)?;
        for (i, l) in layers.iter().enumerate() {
            te.entry(*l).or_insert_with(|| (0..n).flat_map(|t| v[t * TEXT + i * HIDDEN..][..HIDDEN].iter().copied()).collect::<Vec<f32>>());
        }
    }
    drop(ours);
    for (l, v) in &mut te {
        let want = npy(&format!("te_{l:02}"))?.1;
        worst.push((format!("te_{l:02}"), note(&format!("te_{l:02}"), v, &want, log), 0.25));
        *v = want;
    }
    let bundles = BUNDLES.iter().map(|b| {
        let v: Vec<f32> = (0..n).flat_map(|t| b.iter().flat_map(move |l| (0..HIDDEN).map(move |i| (*l, t * HIDDEN + i)))).map(|(l, i)| te[&l][i]).collect();
        e.halves(&v)
    }).collect::<Result<Vec<_>>>()?;
    let ctx = patchify(&npy("ctx")?.1, h / 8, w / 8);
    worst.push(("ctx".into(), note("ctx", &e.vae.encode(&e.nsd, &want_in, h, w)?, &ctx, log), 2e-2));
    let text = e.dit.text(&e.nsd, &bundles, n)?;
    worst.push(("gist".into(), note("gist", &text.gist.to_f32()?, &npy("gist")?.1, log), 5e-2));
    let sig = sigmas(ph * pw);
    worst.push(("sigmas".into(), note("sigmas", &sig, &npy("sigmas")?.1, log), 1e-5));
    let noise = Mt19937::new(0).randn(32 * (h / 8) * (w / 8));
    worst.push(("noise".into(), note("noise", &noise, &npy("lat_0")?.1, log), 1e-5));
    let gpu = &e.nsd.gpu;
    let pass = e.dit.pass(&text, (ph, pw), &sig[..STEPS])?;
    let pc = DevBuf::from_f32(gpu, &ctx)?;
    for i in 0..STEPS {
        let lat = DevBuf::from_f32(gpu, &patchify(&npy(&format!("lat_{i}"))?.1, h / 8, w / 8))?;
        let mut grabs = dit::Grabs::new();
        let v = e.dit.velocity(&e.nsd, &pass, &text, &lat, &pc, i, (i == 0).then_some(&mut grabs))?.to_f32()?;
        for (name, g) in &grabs {
            worst.push((name.clone(), note(name, g, &npy(name)?.1, log), 0.2));
        }
        let want = patchify(&npy(&format!("vel_{i}"))?.1, h / 8, w / 8);
        worst.push((format!("vel_{i}"), note(&format!("vel_{i}"), &v, &want, log), 0.1));
    }
    let lat = DevBuf::from_f32(gpu, &patchify(&noise, h / 8, w / 8))?;
    let prof = e.dit.profile(&e.nsd, &pass, &text, &lat, &pc)?;
    log(format!("a step's parts, ms, each waited for: {} (together {:.0})", prof.iter().map(|(n, s)| format!("{n} {:.0}", s * 1e3)).collect::<Vec<_>>().join(", "),
                prof.iter().map(|p| p.1).sum::<f64>() * 1e3));
    drop(pass);
    let end = patchify(&npy("lat_final")?.1, h / 8, w / 8);
    let ours = e.sample(&text, &ctx, &patchify(&noise, h / 8, w / 8), (ph, pw), &mut Times::default())?;
    worst.push(("lat_final".into(), note("lat_final", &ours, &end, log), 0.1));
    let rgb = e.vae.decode(&e.nsd, &end, ph, pw)?;
    worst.push(("rgb".into(), note("rgb", &rgb, &last(&npy("rgb")?.1, h, w), log), 2e-2));
    let (m, t) = e.matte(&cut, 0)?;
    log(format!("times        {t:.3?}"));
    let m = m.resize_lanczos(pic.width, pic.height);
    std::fs::create_dir_all(out).map_err(|e| Error(format!("{}: {e}", out.display())))?;
    m.write_png(&out.join("ours.png"), &[]).map_err(Error)?;
    // read as RGB, whatever it was written as: one of its three equal channels
    let mut want = Picture::read_png(&dir.join("matte.png")).map_err(Error)?;
    let ch = want.data.len() / (want.width as usize * want.height as usize).max(1);
    want.data = want.data.chunks_exact(ch.max(1)).map(|c| c[0]).collect();
    worst.push(("matte".into(), mattes("matte", &m, &want, log), 2.0));
    let off: Vec<String> = worst.iter().filter(|(_, r, tol)| r > tol || r.is_nan()).map(|(n, r, tol)| format!("{n} {r:.2e} (at most {tol:.0e})")).collect();
    if off.is_empty() { Ok(()) } else { Err(Error(format!("off the reference: {}", off.join(", ")))) }
}
