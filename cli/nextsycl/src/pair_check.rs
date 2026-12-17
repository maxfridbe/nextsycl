//! `nextsycl llm pair-check`: speed round 8's pilot for DeepSeek-V4.1 (deepseek41) - two greedy conversations, their prompts
//! read one after the other, then decoded together pipelined over the two cards (`--mode pair`, the engine's `decode_pair`),
//! or the same two jobs serially for comparison: a decode step of both at a time through `forward_batch` (`--mode batch`), or
//! one conversation after the other as `generate` runs them (`--mode seq`). Each conversation's text is written as
//! `generate` prints it (its md5 the solo run's), with its ids and every commit's time, and a summary for the harness.
//! A measurement tool: nothing else (the server, `generate`) reaches the pilot.

use std::path::Path;
use std::time::Instant;

use nextsycl_gguf::Gguf;
use nextsycl_llm::LoadOptions;
use nextsycl_llm_deepseek41::engine::{self as ds, Ds41, PairEndKind, PairJob};

use crate::{chat_of, load_env, Rng, TempSampler};

/// one conversation's job
struct Job {
    name: &'static str,
    ids: Vec<u32>,
    max: usize,
    /// cancel after this many committed tokens (--cancel-a)
    cancel: Option<usize>,
}

/// what a conversation did
#[derive(Default)]
struct Got {
    ids: Vec<u32>,
    /// seconds from the run's start to each token's commit (the prompt's own token first)
    at: Vec<f64>,
    prefill: (f64, f64),
    end: String,
    /// per pass (pair mode): the streams read back on the first card, copied up on the second (s)
    xfer: Vec<(f64, f64)>,
}

/// the text as `generate` prints it: "<think>", each token's bytes as far as they are valid UTF-8 (the rest carried), the
/// tail lossily and a newline
fn text_of(tok: &nextsycl_tok::Tokenizer, ids: &[u32]) -> String {
    let mut s = String::from("<think>");
    let mut pending: Vec<u8> = Vec::new();
    for id in ids {
        pending.extend(tok.decode_bytes(&[*id]));
        let valid = match std::str::from_utf8(&pending) {
            Ok(v) => v.len(),
            Err(err) => err.valid_up_to(),
        };
        s.push_str(&String::from_utf8_lossy(&pending[..valid]));
        pending.drain(..valid);
    }
    s.push_str(&String::from_utf8_lossy(&pending));
    s.push('\n');
    s
}

fn sampler(rng: &mut Rng) -> TempSampler<'_> {
    TempSampler { temp: 0.0, top_p: 0.95, rng, seed: 1, top_k: 256 }
}

fn new_rng() -> Rng {
    Rng((0x9E3779B97F4A7C15u64 ^ 1u64.wrapping_mul(0xBF58476D1CE4E5B9)) | 1)
}

/// `nextsycl llm pair-check <model.gguf> --prompt-file A --prompt-file-b B [--max N] [--max-b M] [--mode pair|batch|seq]
/// [--first a|b] [--ctx C] [--gpu 0,1] [--ignore-eos] [--cancel-a K] [--fail-a K] [--restart] [--min-free-gib G] --out PREFIX`
pub(crate) fn run(args: &[String]) -> Result<(), String> {
    let e = |x: nextsycl_core::Error| x.0;
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let model = args.get(1).ok_or("pair-check <model.gguf> --prompt-file A --prompt-file-b B --out PREFIX")?;
    let read = |k: &str| -> Result<String, String> {
        let f = opt(k).ok_or(format!("pair-check: {k} PATH"))?;
        std::fs::read_to_string(&f).map_err(|x| format!("{f}: {x}"))
    };
    let (pa, pb) = (read("--prompt-file")?, read("--prompt-file-b")?);
    let max: usize = opt("--max").and_then(|v| v.parse().ok()).unwrap_or(256);
    let max_b: usize = opt("--max-b").and_then(|v| v.parse().ok()).unwrap_or(max);
    let mode = opt("--mode").unwrap_or_else(|| "pair".into());
    if !["pair", "batch", "seq"].contains(&mode.as_str()) {
        return Err(format!("--mode {mode}: pair, batch or seq"));
    }
    let b_first = opt("--first").as_deref() == Some("b");
    let ignore_eos = args.iter().any(|a| a == "--ignore-eos");
    let cancel_a: Option<usize> = opt("--cancel-a").and_then(|v| v.parse().ok());
    let fail_a: Option<usize> = opt("--fail-a").and_then(|v| v.parse().ok());
    let restart = args.iter().any(|a| a == "--restart");
    let min_free = (opt("--min-free-gib").and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.5) * (1u64 << 30) as f64) as u64;
    let out = opt("--out").ok_or("pair-check: --out PREFIX")?;
    if mode != "pair" && (cancel_a.is_some() || fail_a.is_some()) {
        return Err("--cancel-a / --fail-a: --mode pair only".into());
    }
    let gpus: Vec<usize> = opt("--gpu").unwrap_or_else(|| "0,1".into()).split(',').map(|v| v.trim().parse().map_err(|_| format!("--gpu {v}"))).collect::<Result<_, _>>()?;
    let f = Gguf::open(Path::new(model)).map_err(|x| x.0)?;
    let tok = nextsycl_tok::Tokenizer::from_gguf(&f)?;
    let chat = chat_of(&f)?;
    let enc = |p: &str| tok.encode(&chat(&[nextsycl_tok::Message { role: "user", content: p, ..Default::default() }], nextsycl_tok::Effort::Low, &[]));
    let mut jobs = [Job { name: "a", ids: enc(&pa), max, cancel: cancel_a }, Job { name: "b", ids: enc(&pb), max: max_b, cancel: None }];
    if b_first {
        jobs.reverse();
    }
    let longest = jobs.iter().map(|j| j.ids.len() + j.max + 1).max().unwrap_or(0);
    let ctx = opt("--ctx").and_then(|v| v.parse().ok()).unwrap_or(longest).max(longest);
    let gs: Vec<std::sync::Arc<nextsycl_core::Gpu>> = gpus.iter().map(|i| nextsycl_core::Gpu::open(*i)).collect::<Result<_, _>>().map_err(e)?;
    let mut log = |l: String| eprintln!("[{l}]");
    load_env(&f, &gs, &mut log)?;
    let eng: Ds41 = nextsycl_llm_deepseek41::load_ds41(&f, &gs, &LoadOptions { expert_bytes: None, mirror_bytes: None, draft: true, kv: (ctx, 2) }, &mut log)
        .map_err(e)?;
    eprintln!("[pair-check {mode}: {} + {} prompt tokens, {} / {} to generate, {} first, ctx {ctx}, loaded in {:.1} s]", jobs[0].ids.len(), jobs[1].ids.len(),
              jobs[0].max, jobs[1].max, jobs[0].name, eng.load_seconds);
    let stops: Vec<u32> = if ignore_eos { Vec::new() } else { tok.stop.clone() };
    let mut none = |_: &str, _: &nextsycl_core::DevBuf| -> nextsycl_core::Result<()> { Ok(()) };
    let mut got: Vec<Got> = jobs.iter().map(|_| Got::default()).collect();
    let mut min_free_seen = eng.free_vram();
    let mut see_free = |eng: &Ds41, k: usize| -> Result<(), String> {
        if !k.is_multiple_of(32) {
            return Ok(());
        }
        let v = eng.free_vram();
        for (m, x) in min_free_seen.iter_mut().zip(&v) {
            *m = (*m).min(*x);
        }
        match v.iter().position(|x| *x < min_free) {
            Some(c) => Err(format!("pair-check: card {c} has {:.2} GiB free, under the limit: aborted", v[c] as f64 / (1u64 << 30) as f64)),
            None => Ok(()),
        }
    };
    let counters = || -> Vec<(&'static str, u64)> {
        let o = std::sync::atomic::Ordering::Relaxed;
        [("file_ns", &ds::FILE_NS), ("ahead_wait_ns", &ds::ENS_AHEAD_NS), ("staged_ns", &ds::ENS_STAGE_NS), ("slot_wait_ns", &ds::ENS_SLOT_NS),
         ("swap_submit_ns", &ds::ENS_SWAP_NS), ("copy_wait_ns", &ds::ENS_COPY_NS), ("router_wait_ns", &ds::ROUTER_WAIT_NS), ("turn_ns", &ds::TURN_NS),
         ("ahead_taken", &ds::AHEAD_TAKEN), ("staged_reads", &ds::STAGED_READS)]
            .iter().map(|(n, a)| (*n, a.load(o))).collect()
    };
    let t0 = Instant::now();
    let since = |t: Instant| t.duration_since(t0).as_secs_f64();
    let mut c0 = Vec::new();
    let mut decode_start = 0.0;
    let mut ticks = Vec::new();
    let mut sessions = Vec::new();
    let mut rngs: Vec<Rng> = jobs.iter().map(|_| new_rng()).collect();
    let mut partial: Option<(Vec<u32>, String)> = None;
    match mode.as_str() {
        "seq" => {
            // as `generate`: a job's prompt, its decode through `step`, then the next job
            for (j, (job, g)) in jobs.iter().zip(got.iter_mut()).enumerate() {
                let mut s = eng.session(ctx).map_err(e)?;
                let tp = since(Instant::now());
                let logits = eng.feed(&mut s, &job.ids, &mut none).map_err(e)?;
                g.prefill = (tp, since(Instant::now()));
                if j == 0 {
                    c0 = counters();
                    decode_start = since(Instant::now());
                }
                let mut smp = sampler(&mut rngs[j]);
                let mut dec = eng.decoder(logits, false);
                'gen: while g.ids.len() < job.max {
                    for y in eng.step(&mut s, &mut dec, &mut smp, &mut none).map_err(e)? {
                        if stops.contains(&y) || g.ids.len() >= job.max {
                            break 'gen;
                        }
                        g.ids.push(y);
                        g.at.push(since(Instant::now()));
                        see_free(&eng, g.ids.len())?;
                    }
                }
                g.end = "done".into();
            }
        }
        _ => {
            // both prompts read, one after the other (no prompt beside a decode)
            let mut firsts = Vec::new();
            for (j, (job, g)) in jobs.iter().zip(got.iter_mut()).enumerate() {
                let mut s = eng.session(ctx).map_err(e)?;
                let tp = since(Instant::now());
                let logits = eng.feed(&mut s, &job.ids, &mut none).map_err(e)?;
                g.prefill = (tp, since(Instant::now()));
                let y = eng.pair_commit(&mut sampler(&mut rngs[j]), &logits, &s);
                firsts.push(y);
                sessions.push(s);
            }
            c0 = counters();
            decode_start = since(Instant::now());
            // the prompt's own token: committed from its logits (as `step`'s first call)
            let mut live = Vec::new();
            for (j, y) in firsts.iter().enumerate() {
                if stops.contains(y) || jobs[j].max == 0 {
                    got[j].end = "done".into();
                    continue;
                }
                got[j].ids.push(*y);
                got[j].at.push(decode_start);
                live.push(j);
            }
            if mode == "batch" {
                // a decode step of every live conversation at a time, each its own pass (forward_batch, serial)
                let mut next: Vec<u32> = firsts.clone();
                let mut k = 0usize;
                while !live.is_empty() {
                    live.retain(|j| got[*j].ids.len() < jobs[*j].max);
                    if live.is_empty() {
                        break;
                    }
                    let toks: Vec<u32> = live.iter().map(|j| next[*j]).collect();
                    let mut refs: Vec<&mut ds::Session> = sessions.iter_mut().enumerate().filter(|(i, _)| live.contains(i)).map(|(_, s)| s).collect();
                    let rows = eng.forward_batch(&mut refs, &toks, &mut none).map_err(e)?;
                    drop(refs);
                    let mut ended = Vec::new();
                    for (r, j) in rows.iter().zip(live.clone()) {
                        let y = eng.pair_commit(&mut sampler(&mut rngs[j]), r, &sessions[j]);
                        k += 1;
                        see_free(&eng, k)?;
                        if stops.contains(&y) {
                            ended.push(j);
                            continue;
                        }
                        got[j].ids.push(y);
                        got[j].at.push(since(Instant::now()));
                        next[j] = y;
                    }
                    live.retain(|j| !ended.contains(j));
                }
                for g in got.iter_mut().filter(|g| g.end.is_empty()) {
                    g.end = "done".into();
                }
            } else {
                let mut smps: Vec<TempSampler<'_>> = rngs.iter_mut().map(sampler).collect();
                let fail = jobs.iter().position(|j| j.name == "a").zip(fail_a);
                let mut pj = Vec::new();
                let mut idx = Vec::new();
                for (j, (s, smp)) in sessions.iter_mut().zip(smps.iter_mut()).enumerate() {
                    if !live.contains(&j) {
                        continue;
                    }
                    idx.push(j);
                    pj.push(PairJob { sess: s, next: firsts[j], smp, left: jobs[j].max - 1, stop: stops.clone(), cancel_after: jobs[j].cancel.map(|c| c.saturating_sub(1)) });
                }
                // the failure hook names a conversation by its place among the jobs that run
                let fail = fail.and_then(|(j, k)| idx.iter().position(|x| *x == j).map(|p| (p, k)));
                let (ends, tk, mf) = eng.decode_pair(pj, min_free, fail).map_err(e)?;
                for (m, x) in min_free_seen.iter_mut().zip(&mf) {
                    *m = (*m).min(*x);
                }
                for (p, en) in ends.into_iter().enumerate() {
                    let j = idx[p];
                    got[j].ids.extend(&en.ids);
                    got[j].at.extend(en.at.iter().map(|t| since(*t)));
                    got[j].xfer = en.xfer;
                    got[j].end = match en.end {
                        PairEndKind::Done => "done".into(),
                        PairEndKind::Cancelled => "cancelled".into(),
                        PairEndKind::Failed(m) => format!("failed: {m}"),
                        PairEndKind::Paused(t) => format!("paused at {t}"),
                    };
                }
                ticks = tk.into_iter().map(|t| (jobs[idx[t.sid]].name, t.pos, since(t.t0), since(t.t1), since(t.t2), since(t.t3), since(t.t4))).collect::<Vec<_>>();
                // a cancelled or failed conversation: its session discarded, read again from its prompt and decoded alone
                if let Some(j) = (0..jobs.len()).find(|j| got[*j].end != "done") {
                    partial = Some((got[j].ids.clone(), got[j].end.clone()));
                    if restart {
                        drop(smps);
                        // the dirty session goes before the new one is made (its VRAM back)
                        drop(sessions.remove(j));
                        let mut s2 = eng.session(ctx).map_err(e)?;
                        let logits = eng.feed(&mut s2, &jobs[j].ids, &mut none).map_err(e)?;
                        let mut rng = new_rng();
                        let mut smp = sampler(&mut rng);
                        let y = eng.pair_commit(&mut smp, &logits, &s2);
                        let g = &mut got[j];
                        (g.ids, g.at, g.xfer) = (vec![y], vec![since(Instant::now())], Vec::new());
                        let job = PairJob { sess: &mut s2, next: y, smp: &mut smp, left: jobs[j].max - 1, stop: stops.clone(), cancel_after: None };
                        let (ends, _, _) = eng.decode_pair(vec![job], min_free, None).map_err(e)?;
                        let en = ends.into_iter().next().ok_or("pair-check: the restart returned nothing")?;
                        g.ids.extend(&en.ids);
                        g.at.extend(en.at.iter().map(|t| since(*t)));
                        g.end = match en.end {
                            PairEndKind::Done => "done (restarted)".into(),
                            other => format!("restart {other:?}"),
                        };
                    }
                }
            }
        }
    }
    let end = since(Instant::now());
    let c1 = counters();
    for (job, g) in jobs.iter().zip(&got) {
        let p = format!("{out}-{}", job.name);
        let w = |suffix: &str, s: String| std::fs::write(format!("{p}{suffix}"), s).map_err(|x| format!("{p}{suffix}: {x}"));
        w(".txt", text_of(&tok, &g.ids))?;
        w(".ids", g.ids.iter().map(|t| format!("{t}\n")).collect())?;
        w(".ts", g.at.iter().map(|t| format!("{t:.6}\n")).collect())?;
        w(".xfer", g.xfer.iter().map(|(b, u)| format!("{b:.6} {u:.6}\n")).collect())?;
    }
    if let Some((ids, why)) = &partial {
        std::fs::write(format!("{out}-partial.ids"), format!("# {why}\n{}", ids.iter().map(|t| format!("{t}\n")).collect::<String>())).map_err(|x| x.to_string())?;
    }
    if !ticks.is_empty() {
        let s: String = ticks.iter().map(|(n, pos, a, b, c, d, f)| format!("{n} {pos} {a:.6} {b:.6} {c:.6} {d:.6} {f:.6}\n")).collect();
        std::fs::write(format!("{out}.ticks"), s).map_err(|x| x.to_string())?;
    }
    let gib = |x: u64| if x == u64::MAX { -1.0 } else { x as f64 / (1u64 << 30) as f64 };
    let lanes: Vec<serde_json::Value> = jobs.iter().zip(&got).map(|(j, g)| serde_json::json!({
        "name": j.name, "prompt_tokens": j.ids.len(), "max": j.max, "generated": g.ids.len(), "end": g.end,
        "prefill_start": g.prefill.0, "prefill_end": g.prefill.1, "first_commit": g.at.first(), "last_commit": g.at.last(),
    })).collect();
    let deltas: serde_json::Map<String, serde_json::Value> = c1.iter().zip(&c0).map(|((n, b), (_, a))| (n.to_string(), serde_json::json!(b.saturating_sub(*a)))).collect();
    let sum = serde_json::json!({
        "mode": mode, "first": jobs[0].name, "ctx": ctx, "load_s": eng.load_seconds, "decode_start": decode_start, "end": end,
        "lanes": lanes, "min_free_gib": min_free_seen.iter().map(|x| gib(*x)).collect::<Vec<_>>(), "decode_counters": deltas,
    });
    std::fs::write(format!("{out}.json"), serde_json::to_string_pretty(&sum).unwrap_or_default()).map_err(|x| x.to_string())?;
    let n_all: usize = got.iter().map(|g| g.ids.len()).sum();
    eprintln!("[pair-check {mode}: {n_all} tokens in {:.2} s of decode ({:.2} tok/s in all), the run {end:.1} s; ends: {}; least free VRAM {} GiB]",
              end - decode_start, n_all as f64 / (end - decode_start).max(1e-9), got.iter().map(|g| g.end.as_str()).collect::<Vec<_>>().join(", "),
              min_free_seen.iter().map(|x| format!("{:.2}", gib(*x))).collect::<Vec<_>>().join(" / "));
    for line in nextsycl_llm::Engine::report(&eng, n_all) {
        eprintln!("{line}");
    }
    Ok(())
}
