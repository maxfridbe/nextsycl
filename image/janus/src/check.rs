//! The engine against its references, stage by stage, each stage fed the reference's own input so a stage's error is its
//! own (DIR is `reference/janus-pro/`'s output):
//!
//! ```text
//!   tokens  DIR/prompt.txt through the template     -> ids vs DIR/lm/tokens.txt (llama.cpp's own tokenizer, run by llama-ns-dump)
//!   lm      DIR/lm/tokens.txt (the conditional row) -> llama.cpp's inp_embd, l_out-N, result_norm (reference/llama-dump)
//!   head    DIR/head_in.npy [2, 4096]               -> DIR/head_logits.npy [2, 16384]   (the generation head, float32)
//!   aligner DIR/align_ids.npy                       -> DIR/align_rows.npy                (the table's rows for those codes)
//!   vq      DIR/codes.npy [576]                     -> DIR/vq_*.npy (channels last) and DIR/rgb.npy [384, 384, 3]; our picture of
//!                                                      the codes written as DIR/ours_vq.png
//!   full    DIR/prompt.txt                          -> our picture of the prompt at seed 1, DIR/ours_full.png, with the
//!                                                      per-stage seconds
//! ```
//!
//! A line: the stage, its cosine to the reference, its relative L2 error, the largest difference. The worst relative error
//! is returned (the program prints it).

use std::path::Path;
use std::time::Instant;

use nextsycl_core::DevBuf;
use nextsycl_image::{Error, ImageEngine, ImageRequest, Picture, Result};

use crate::lm::{self, Session};
use crate::Janus;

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

fn npy_f32(path: &Path) -> Result<Vec<f32>> {
    Ok(read_npy(path)?.1.into_iter().map(|x| x as f32).collect())
}

/// (cosine, relative L2 error, max |difference|)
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
    (dot / (w2.sqrt() * g2.sqrt()).max(1e-30), (e2 / w2.max(1e-30)).sqrt(), mx)
}

fn show(stage: &str, got: &[f32], want: &[f32], worst: &mut f64) {
    if got.len() != want.len() {
        println!("{stage:<24} sizes differ: ours {}, the reference {}", got.len(), want.len());
        *worst = f64::INFINITY;
        return;
    }
    let (cos, rel, mx) = compare(got, want);
    println!("{stage:<24} cos {cos:.6}  rel {rel:.2e}  max {mx:.3e}");
    *worst = worst.max(rel);
}

/// PSNR of two byte pictures (peak 255)
fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len().max(1) as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

pub fn run(e: &Janus, dir: &Path, stages: &[&str], log: &mut dyn FnMut(String)) -> Result<f64> {
    let mut worst = 0f64;
    let read = |p: &str| std::fs::read_to_string(dir.join(p)).map_err(|x| Error(format!("{}: {x}", dir.join(p).display())));
    for stage in stages {
        let t0 = Instant::now();
        match *stage {
            "tokens" => {
                let prompt = read("prompt.txt")?;
                let (cond, uncond) = e.prompt_ids(prompt.trim_end_matches('\n'))?;
                let theirs: Vec<u32> = read("lm/tokens.txt")?.split_whitespace().filter_map(|t| t.parse().ok()).collect();
                println!("tokens                   ours {} ids, llama.cpp {}: {}", cond.len(), theirs.len(), if cond == theirs { "identical" } else { "DIFFERENT" });
                if cond != theirs {
                    println!("  ours   {cond:?}\n  theirs {theirs:?}");
                    worst = f64::INFINITY;
                }
                println!("  the unconditional prompt: {} ids, the same length: {}", uncond.len(), uncond.len() == cond.len());
            }
            "lm" => {
                let tokens: Vec<u32> = read("lm/tokens.txt")?.split_whitespace().filter_map(|t| t.parse().ok()).collect();
                let total = tokens.len();
                let mut index = std::collections::BTreeMap::new();
                for line in read("lm/index.tsv")?.lines() {
                    let c: Vec<&str> = line.split('\t').collect();
                    if c.len() >= 6 {
                        index.insert(c[0].to_string(), c[2..6].iter().map(|v| v.parse::<usize>().unwrap_or(1)).product::<usize>());
                    }
                }
                let mut s: Session = e.lm.session(total + 8)?;
                let x = e.lm.embed(&e.nsd, &tokens)?;
                let mut tap = |name: &str, b: &DevBuf, rows: usize| -> Result<()> {
                    let Some(&n) = index.get(name) else { return Ok(()) };
                    let raw = std::fs::read(dir.join(format!("lm/{name}.f32"))).map_err(|x| Error(format!("{name}: {x}")))?;
                    let theirs: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    let mut mine = b.to_f32()?;
                    mine.truncate(rows * (b.len / 4 / rows.max(1)));
                    let _ = n;
                    // llama.cpp keeps only the output row in the last layer
                    if theirs.len() < mine.len() && mine.len() % theirs.len() == 0 {
                        mine = mine[mine.len() - theirs.len()..].to_vec();
                    }
                    show(&format!("lm {name}"), &mine, &theirs, &mut worst);
                    Ok(())
                };
                let h = e.lm.run(&e.nsd, &mut [&mut s], &[total], &x, &mut tap)?;
                // the head on our last row against the head on llama.cpp's (head_logits row 0: the reference ran on it)
                if let Ok(want) = npy_f32(&dir.join("head_logits.npy")) {
                    let ours = e.head(&h, 1)?;
                    let w = &want[..ours.len()];
                    let arg = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
                    let (cos, rel, _) = compare(&ours, w);
                    println!("lm -> head logits        cos {cos:.6}  rel {rel:.2e}  top-1 {} vs {}: {}", arg(&ours), arg(w), if arg(&ours) == arg(w) { "same" } else { "DIFFERENT" });
                }
                let _ = lm::quiet;
            }
            "head" => {
                let h = npy_f32(&dir.join("head_in.npy"))?;
                let want = npy_f32(&dir.join("head_logits.npy"))?;
                let n = h.len() / e.lm.g.n_embd;
                let hb = DevBuf::from_f32(&e.nsd.gpu, &h)?;
                let got = e.head(&hb, n)?;
                show("head logits", &got, &want, &mut worst);
            }
            "aligner" => {
                let ids = read_npy(&dir.join("align_ids.npy"))?.1;
                let want = npy_f32(&dir.join("align_rows.npy"))?;
                let ne = e.lm.g.n_embd;
                let table = e.table.to_f32()?;
                let got: Vec<f32> = ids.iter().flat_map(|i| table[*i as usize * ne..(*i as usize + 1) * ne].iter().copied()).collect();
                show("aligner rows", &got, &want, &mut worst);
            }
            "vq" => {
                let codes: Vec<u32> = read_npy(&dir.join("codes.npy"))?.1.into_iter().map(|c| c as u32).collect();
                let side = (codes.len() as f64).sqrt() as usize;
                let mut names = Vec::new();
                let (v, px) = e.vq.decode_traced(&e.nsd, &codes, side, &mut |name, b, n| {
                    let p = dir.join(format!("vq_{}.npy", name.replace(' ', "_")));
                    if p.exists() {
                        let want = npy_f32(&p)?;
                        // half maps to float32 for the comparison
                        let mut raw = vec![0u8; n * 2];
                        b.read(0, &mut raw)?;
                        let got: Vec<f32> = raw.chunks_exact(2).map(|c| nextsycl_gguf::safetensors::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
                        names.push((name.to_string(), got, want));
                    }
                    Ok(())
                })?;
                let mut w2 = 0f64;
                for (name, got, want) in &names {
                    show(&format!("vq {name}"), got, want, &mut w2);
                }
                let want = npy_f32(&dir.join("rgb.npy"))?;
                show("vq rgb [-1, 1]", &v, &want, &mut worst);
                let ours = crate::vq::to_bytes(&v);
                let theirs = crate::vq::to_bytes(&want);
                println!("vq picture               PSNR {:.1} dB against the reference's, {} of {} bytes differ by more than 2", psnr(&ours, &theirs),
                         ours.iter().zip(&theirs).filter(|(a, b)| (**a as i32 - **b as i32).abs() > 2).count(), ours.len());
                Picture { width: px as u32, height: px as u32, channels: 3, data: ours }.write_png(&dir.join("ours_vq.png"), &[]).map_err(Error)?;
            }
            "full" => {
                let prompt = read("prompt.txt")?;
                let req = ImageRequest { prompt: prompt.trim().to_string(), seed: 1, n: 1, ..Default::default() };
                let pics = e.generate(&req, &mut |_| Ok(()))?;
                pics[0].write_png(&dir.join("ours_full.png"), &[]).map_err(Error)?;
                let codes = e.codes.lock().unwrap_or_else(|p| p.into_inner()).iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" ");
                std::fs::write(dir.join("ours_codes.txt"), codes).map_err(|x| Error(x.to_string()))?;
                let t = e.times();
                println!("full                     prefill {:.2} s, lm steps {:.2} s, head {:.2} s, vq {:.2} s, card in use {:.2} GiB; picture {}", t.prefill, t.lm, t.head, t.vq, t.used as f64 / (1u64 << 30) as f64,
                         dir.join("ours_full.png").display());
            }
            other => return Err(Error(format!("janus check: no stage {other} (tokens, lm, head, aligner, vq, full)"))),
        }
        log(format!("stage {stage}: {:.1} s", t0.elapsed().as_secs_f64()));
    }
    Ok(worst)
}
