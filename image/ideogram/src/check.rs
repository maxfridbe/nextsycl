//! The engine against reference/ideogram46's dumps (ComfyUI's DiT classes on the CPU in float32 on the same GGUF - ref.py;
//! diffusers' FLUX.2 VAE with ComfyUI's latent math - ref_vae.py; transformers' Qwen3-VL - ref_te.py): each stage fed
//! the reference's own input, so a stage's error is its own.
//!
//! ```text
//!   sigmas  steps, size                          -> sigmas (Ideogram4Scheduler)
//!   rope    the grids                            -> rope [tokens, 128, 2] (cos, sin)
//!   dit     ctx (the encoder's taps, stand-in)   -> emb, blk_B [text + references + image, 4608]; at every step lat_i -> vel_i
//!   steps   lat_0 through every step             -> lat_final
//!   vae     vae_z [128, h, w]                    -> vae_rgb [3, H, W]
//!   vaeenc  vae_img [3, H, W]                    -> vae_enc [128, H/16, W/16] (the DiT's normalization)
//!   te      prompt.txt                           -> te_taps [L, 53248] (ids exactly)
//!   magic   mp_call.txt, mp_aspect.txt, mp_text.txt -> mp_ids (the call's prompt tokens, exactly), mp_gen (the greedy tokens),
//!           mp_logits [N, vocab] (the head's logits at each token): the magic prompt's LoRA and head, one call
//! ```

use std::path::Path;

use nextsycl_image::{Error, Picture, Result};

use crate::{dit, Ideogram};

pub fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f64>)> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(Error(format!("{}: not a .npy", path.display())));
    }
    let (hl, at) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let head = String::from_utf8_lossy(&b[at..at + hl]).to_string();
    if head.contains("'fortran_order': True") {
        return Err(Error(format!("{}: Fortran order", path.display())));
    }
    let shape: Vec<usize> = head.split("'shape': (").nth(1).and_then(|s| s.split(')').next())
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    let d = &b[at + hl..];
    let v: Vec<f64> = if head.contains("'<f4'") {
        d.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
    } else if head.contains("'<i4'") {
        d.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
    } else if head.contains("'<i8'") {
        d.chunks_exact(8).map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f64).collect()
    } else {
        return Err(Error(format!("{}: {head}", path.display())));
    };
    Ok((shape, v))
}

fn f32s(v: Vec<f64>) -> Vec<f32> {
    v.into_iter().map(|x| x as f32).collect()
}

/// (relative L2 error, max |difference|, cosine)
pub fn compare(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    let (mut e2, mut w2, mut g2, mut dot, mut mx) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let (g, w) = (*g as f64, *w as f64);
        e2 += (g - w) * (g - w);
        w2 += w * w;
        g2 += g * g;
        dot += g * w;
        mx = mx.max((g - w).abs());
    }
    ((e2 / w2.max(1e-30)).sqrt(), mx, dot / (w2.sqrt() * g2.sqrt()).max(1e-30))
}

fn note(name: &str, got: &[f32], want: &[f32], log: &mut dyn FnMut(String)) -> f64 {
    let (rel, mx, cos) = compare(got, want);
    let n = want.len().min(got.len());
    log(format!("{name:<28} rel {rel:.2e}  max {mx:.3e}  cos {cos:.6}  ({n} values{})", if got.len() != want.len() { format!(", {} vs {}", got.len(), want.len()) } else { String::new() }));
    if got.len() != want.len() {
        return 1.0;
    }
    rel
}

/// The reference's grids: `ref_K.npy` [128, h, w] while they exist
fn ref_grids(dir: &Path) -> Vec<(Vec<f32>, usize, usize)> {
    (0..).map_while(|k| read_npy(&dir.join(format!("ref_{k}.npy"))).ok()).map(|(s, v)| (f32s(v), s[1], s[2])).collect()
}

/// The magic prompt's writer against transformers' greedy generate with the LoRA hooked on (reference/ideogram46/ref_magic.py): the
/// prompt's tokens must be identical, and the engine's greedy tokens and logits are compared while they agree
fn magic(m: &Ideogram, dir: &Path, log: &mut dyn FnMut(String)) -> Result<f64> {
    use nextsycl_qwen3vl::chat::WriteOptions;
    let files = m.magic.as_ref().ok_or_else(|| Error("magic: the engine has no magic prompt files".into()))?;
    let te = m.encoder()?;
    let read = |n: &str| std::fs::read_to_string(dir.join(n)).map_err(|e| Error(format!("{n}: {e}")));
    let prompts = crate::magic::read_prompts(&files.prompts)?;
    let s = crate::magic::read_sampling(&files.sampling)?;
    let call = read("mp_call.txt")?;
    let system = if call.trim() == "caption" { &prompts.caption } else { &prompts.brief };
    let rendered = crate::magic::chat(system, &crate::magic::user_turn(read("mp_aspect.txt")?.trim(), &read("mp_text.txt")?));
    let ids = te.tokenize(&rendered);
    let want_ids: Vec<u32> = read_npy(&dir.join("mp_ids.npy"))?.1.iter().map(|x| *x as u32).collect();
    let same = ids == want_ids;
    log(format!("magic prompt tokens         {} ({} vs {} ids)", if same { "identical" } else { "DIFFER" }, ids.len(), want_ids.len()));
    let mut worst: f64 = if same { 0.0 } else { 1.0 };
    let want_gen: Vec<u32> = read_npy(&dir.join("mp_gen.npy"))?.1.iter().map(|x| *x as u32).collect();
    let (shape, want_logits) = read_npy(&dir.join("mp_logits.npy"))?;
    let vocab = shape[1];
    let t0 = std::time::Instant::now();
    let writer = te.writer(&files.adapter_dir, &files.head, log)?;
    log(format!("magic: adapter and head loaded in {:.1} s", t0.elapsed().as_secs_f64()));
    *writer.trace.lock().unwrap() = Some(Vec::new());
    let o = WriteOptions { max_tokens: want_gen.len(), temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0, stop: s.stop.clone() };
    let w = te.write(&writer, &ids, &o, &mut |_| true)?;
    log(format!("magic: {} prompt tokens in {:.2} s, {} written in {:.2} s ({:.1} tok/s)", w.prompt_tokens, w.prompt_seconds, w.ids.len(), w.write_seconds,
                w.ids.len() as f64 / w.write_seconds.max(1e-9)));
    let agree = w.ids.iter().zip(&want_gen).take_while(|(a, b)| a == b).count();
    log(format!("greedy tokens               {agree} of {} agree{}", want_gen.len(), if agree == want_gen.len() && w.ids.len() == want_gen.len() { " (all)" } else { "" }));
    if agree < want_gen.len().min(8) {
        worst = worst.max(1.0);
    }
    let trace = writer.trace.lock().unwrap().take().unwrap_or_default();
    let mut errs = Vec::new();
    let mut coss = Vec::new();
    for (i, lg) in trace.iter().enumerate().take(agree + 1) {
        if (i + 1) * vocab > want_logits.len() {
            break;
        }
        let want: Vec<f32> = want_logits[i * vocab..(i + 1) * vocab].iter().map(|x| *x as f32).collect();
        let (rel, _, cos) = compare(lg, &want);
        errs.push(rel);
        coss.push(cos);
    }
    // the first step's error is the prompt's pass alone
    let first = errs.first().copied();
    errs.sort_by(|a, b| a.total_cmp(b));
    if let (Some(first), Some(med), Some(last)) = (first, errs.get(errs.len() / 2), errs.last()) {
        let cmin = coss.iter().copied().fold(1.0f64, f64::min);
        log(format!("logits, {} steps while the tokens agree: rel L2 first {first:.2e}, median {med:.2e}, worst {last:.2e}; cosine at worst {cmin:.5}", errs.len()));
        worst = worst.max(*last);
    }
    Ok(worst)
}

pub fn run(m: &Ideogram, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let get = |name: &str| -> Result<(Vec<usize>, Vec<f32>)> { read_npy(&dir.join(format!("{name}.npy"))).map(|(s, v)| (s, f32s(v))) };
    let mut worst = 0f64;
    if stages.contains(&"te") {
        let te = m.encoder()?;
        let prompt = std::fs::read_to_string(dir.join("prompt.txt")).map_err(|e| Error(format!("prompt.txt: {e}")))?;
        let ids: Vec<u32> = read_npy(&dir.join("te_ids.npy"))?.1.iter().map(|x| *x as u32).collect();
        let ours = te.ids(&prompt);
        let same = ours == ids;
        log(format!("tokens                       {} ({} vs {} ids)", if same { "identical" } else { "DIFFER" }, ours.len(), ids.len()));
        if !same {
            worst = worst.max(1.0);
        }
        let t0 = std::time::Instant::now();
        let taps = te.encode_ids(&ids)?;
        log(format!("te: {} tokens in {:.3} s", ids.len(), t0.elapsed().as_secs_f64()));
        let want = get("te_taps")?.1;
        worst = worst.max(note("te taps [L, 53248]", &taps, &want, log));
        // each tap alone
        for (k, t) in crate::te::TAPS.iter().enumerate() {
            let pick = |v: &[f32]| -> Vec<f32> { (0..ids.len()).flat_map(|r| (0..crate::te::HIDDEN).map(move |h| (r, h))).map(|(r, h)| v[r * crate::dit::CAP + h * 13 + k]).collect() };
            if [0, 6, 12].contains(&k) {
                note(&format!("  tap after layer {t}"), &pick(&taps), &pick(&want), log);
            }
        }
    }
    if stages.contains(&"magic") {
        worst = worst.max(magic(m, dir, log)?);
    }
    if stages.contains(&"vae") || stages.contains(&"vaeenc") {
        let vae = m.decoder()?;
        if stages.contains(&"vae") {
            let (s, z) = get("vae_z")?;
            let (gh, gw) = (s[1], s[2]);
            let t0 = std::time::Instant::now();
            let (img, pw, ph) = vae.decode_half(&m.nsd, &dit::patchify(&z, gh, gw), gh, gw)?;
            let f = nextsycl_core::DevBuf::f32(&m.nsd.gpu, pw * ph * 3)?;
            let k = crate::ffi::api()?;
            // SAFETY: ph x pw x 3 halves in, as many floats out.
            crate::ffi::check(unsafe { (k.to_float)(m.nsd.gpu.raw(), img.ptr(), f.fp(), (pw * ph * 3) as i64) }, "to float")?;
            let v = f.to_f32()?;
            log(format!("vae decode: {pw}x{ph} in {:.2} s", t0.elapsed().as_secs_f64()));
            let planes: Vec<f32> = (0..3).flat_map(|c| (0..pw * ph).map(move |p| (c, p))).map(|(c, p)| v[p * 3 + c]).collect();
            worst = worst.max(note("vae decode (rgb)", &planes, &get("vae_rgb")?.1, log));
        }
        if stages.contains(&"vaeenc") {
            let (s, img) = get("vae_img")?;
            let (h, w) = (s[1], s[2]);
            // [3, H, W] in [-1, 1] back to bytes: the reference quantized its input the same way
            let data: Vec<u8> = (0..h * w).flat_map(|p| (0..3).map(move |c| (c, p))).map(|(c, p)| ((img[c * h * w + p] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8).collect();
            let pic = Picture { width: w as u32, height: h as u32, channels: 3, data };
            let t0 = std::time::Instant::now();
            let (lat, gh, gw) = vae.encode(&m.nsd, &pic)?;
            log(format!("vae encode: {gh}x{gw} grid in {:.2} s", t0.elapsed().as_secs_f64()));
            worst = worst.max(note("vae encode (DiT latents)", &lat, &get("vae_enc")?.1, log));
        }
    }
    if !stages.iter().any(|s| ["sigmas", "rope", "dit", "steps", "bench", "full", "oneblock"].contains(s)) {
        return Ok(worst);
    }
    let sig = get("sigmas")?.1;
    let (lshape, lat0) = get("lat_0")?;
    let (gh, gw) = (lshape[1], lshape[2]);
    let hw = (gh, gw);
    let refs_in = ref_grids(dir);
    let (_, ctx) = get("ctx")?;
    if stages.contains(&"sigmas") {
        worst = worst.max(note("sigmas", &crate::sigmas(sig.len() - 1, gw * 16, gh * 16, crate::MU, crate::STD, crate::ALPHA), &sig, log));
        // the noise: ours from the seed against torch.randn's (seed.txt, when the dump has it)
        if let Some(seed) = std::fs::read_to_string(dir.join("seed.txt")).ok().and_then(|s| s.trim().parse::<u64>().ok()) {
            worst = worst.max(note(&format!("noise from seed {seed}"), &crate::noise(seed, lat0.len()), &lat0, log));
        }
    }
    let text_all = ctx.len() / dit::CAP;
    let refs = if refs_in.is_empty() { None } else { Some(m.dit.refs(&m.nsd, &refs_in)?) };
    let grids: Vec<(usize, usize)> = refs.as_ref().map(|r| r.grids.clone()).unwrap_or_default();
    if stages.contains(&"rope") {
        let text = if refs.is_some() { text_all - dit::ASSISTANT_TOKENS } else { text_all };
        let ours = dit::rope_table(&dit::positions(text, &grids, hw));
        let (cos, sin) = (get("rope_cos")?.1, get("rope_sin")?.1);
        let want: Vec<f32> = cos.iter().zip(&sin).flat_map(|(c, s)| [*c, *s]).collect();
        worst = worst.max(note("rope table (cos, sin)", &ours, &want, log));
    }
    if stages.contains(&"dit") || stages.contains(&"oneblock") || stages.contains(&"steps") || stages.contains(&"bench") {
        let pre = m.dit.prefix(&m.nsd, &ctx)?;
        let mods = m.dit.mods(&m.nsd, &sig)?;
        if stages.contains(&"dit") || stages.contains(&"oneblock") {
            log(format!("text rows {} (+ {} reference rows), image {} rows", pre.rows, refs.as_ref().map_or(0, |r| r.rows), gh * gw));
            for (i, md) in mods.iter().enumerate() {
                let (_, li) = get(&format!("lat_{i}"))?;
                let lat = nextsycl_core::DevBuf::from_f32(&m.nsd.gpu, &dit::patchify(&li, gh, gw))?;
                let mut g = dit::Grabs { want: if i == 0 { vec![0, 1, 16, 17, 31, 32, 33] } else { Vec::new() }, ..Default::default() };
                let v = m.dit.velocity(&m.nsd, &pre, refs.as_ref(), &lat, hw, md, if i == 0 { Some(&mut g) } else { None })?.to_f32()?;
                if i == 0 {
                    worst = worst.max(note("packed rows before the blocks", &g.emb, &get("emb")?.1, log));
                    for (b, x) in &g.blocks {
                        if let Ok((_, want)) = get(&format!("blk_{b}")) {
                            worst = worst.max(note(&format!("block {b} (all rows)"), x, &want, log));
                        }
                    }
                }
                // one block alone: block b from the reference's stream after block b - 1 (the dump keeps blocks 0, 1, 16, 17, 31, 32, last)
                if i == 0 && stages.contains(&"oneblock") {
                    let last = m.dit.blocks() - 1;
                    for (b, from) in [(1usize, 0usize), (17, 16), (32, 31), (last, last - 1)] {
                        let (Ok((_, prev)), Ok((_, want))) = (get(&format!("blk_{from}")), get(&format!("blk_{b}"))) else { continue };
                        if from + 1 != b {
                            continue;
                        }
                        let mut g = dit::Grabs { want: vec![b], inject: Some((b, prev)), ..Default::default() };
                        m.dit.velocity(&m.nsd, &pre, refs.as_ref(), &lat, hw, md, Some(&mut g))?;
                        if let Some((_, x)) = g.blocks.first() {
                            worst = worst.max(note(&format!("block {b} alone (from block {from}'s output)"), x, &want, log));
                        }
                    }
                }
                // ComfyUI's velocity is minus the model's output, in its latent layout
                let ours: Vec<f32> = dit::unpatchify(&v, gh, gw).into_iter().map(|x| -x).collect();
                worst = worst.max(note(&format!("velocity, step {i}"), &ours, &get(&format!("vel_{i}"))?.1, log));
            }
        }
        if stages.contains(&"steps") {
            let t0 = std::time::Instant::now();
            let lat = m.sample(&pre, refs.as_ref(), &dit::patchify(&lat0, gh, gw), hw, &sig, &mut |_| Ok(()))?;
            log(format!("{} steps in {:.2} s", sig.len() - 1, t0.elapsed().as_secs_f64()));
            worst = worst.max(note("latents after the steps", &dit::unpatchify(&lat, gh, gw), &get("lat_final")?.1, log));
        }
        if stages.contains(&"bench") {
            fn time(log: &mut dyn FnMut(String), what: &str, f: &mut dyn FnMut() -> Result<()>) -> Result<f64> {
                f()?;
                let t0 = std::time::Instant::now();
                f()?;
                let s = t0.elapsed().as_secs_f64();
                log(format!("bench {what:<26} {s:.3} s"));
                Ok(s)
            }
            let rows = pre.rows + refs.as_ref().map_or(0, |r| r.rows) + gh * gw;
            log(format!("bench prompt of {} tokens, latents {gh} x {gw} ({} image tokens), {rows} rows", pre.rows, gh * gw));
            let lat = nextsycl_core::DevBuf::from_f32(&m.nsd.gpu, &dit::patchify(&lat0, gh, gw))?;
            time(log, "DiT forward", &mut || m.dit.velocity(&m.nsd, &pre, refs.as_ref(), &lat, hw, &mods[0], None).map(|_| ()))?;
            let mut g = dit::Grabs { profile: true, ..Default::default() };
            m.dit.velocity(&m.nsd, &pre, refs.as_ref(), &lat, hw, &mods[0], Some(&mut g))?;
            let total: f64 = g.prof.iter().map(|(_, t)| t).sum();
            for (name, t) in &g.prof {
                log(format!("bench   DiT part {name:<18} {t:.3} s  {:4.1} %", 100.0 * t / total));
            }
            for (what, t, fl) in m.dit.gemm_probe(&m.nsd, rows)? {
                log(format!("bench product {what:<12} {:.2} ms  ({:.0} TFLOPS)", t * 1e3, fl / t / 1e12));
            }
            if let Some(vae) = &m.vae {
                time(log, "VAE decode", &mut || vae.decode(&m.nsd, &dit::patchify(&lat0, gh, gw), gh, gw).map(|_| ()))?;
            }
        }
    }
    Ok(worst)
}
