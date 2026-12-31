//! `nextsycl llm quality MODEL REF.safetensors --out FILE.tsv`: a model's distance from its full-precision original on
//! conversations the original wrote itself - the measure of Basalt's quality suite (docs/precision/quality-suite.md there), so
//! numbers here compare with the ones Basalt publishes for its packs. The reference file holds, for every token the original
//! generated, its likeliest tokens' log-probabilities (at most 256) and the leftover probability; here the same token streams
//! are fed to the engine and each such row's own log-probabilities at those tokens, its leftover and its best token are taken.
//! A row: KLD (reference to test, the leftovers as one more token), whether the best tokens agree, and the next token's
//! log-probability under both.
//!
//! The rows scored go through the passes that generate (`--rows` at a time, 8 the most a few-row pass takes: an engine's
//! verify passes are one-token decode bit for bit; more, up to 64, score the prompt path instead), everything between them through
//! prompt passes. Error bars resample whole
//! conversations. `nextsycl llm quality --pair A.tsv B.tsv` compares two runs row by row (a run in parts: A1.tsv,A2.tsv).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};

use nextsycl_gguf::safetensors::SafeTensors;
use nextsycl_gguf::Gguf;
use nextsycl_llm::LoadOptions;

use crate::load_engine;

/// A row's scores
#[derive(Clone, Copy, Debug, PartialEq)]
struct Row {
    conv: usize,
    /// the row's place in the reference's token stream
    at: usize,
    kld: f64,
    same: bool,
    /// the next token's negative log-probability in the reference and here, when it is among the stored ones
    nll: Option<(f64, f64)>,
}

struct Reference {
    tokens: Vec<u32>,
    conv: Vec<usize>,
    row: Vec<usize>,
    leftover: Vec<f32>,
    lp: Vec<f32>,
    ids: Vec<u32>,
    /// a conversation's kind: its id up to the first '-' (chat, code, reason, multi, tools, long)
    kinds: Vec<String>,
}

impl Reference {
    fn open(p: &Path) -> Result<Reference, String> {
        let f = SafeTensors::open(p).map_err(|x| x.0)?;
        let ints = |n: &str, w: usize| -> Result<Vec<usize>, String> {
            let b = f.read(f.need(n).map_err(|x| x.0)?).map_err(|x| x.0)?;
            Ok(b.chunks_exact(w).map(|c| c.iter().rev().fold(0usize, |a, x| a << 8 | usize::from(*x))).collect())
        };
        let floats = |n: &str| f.f32(n).map_err(|x| x.0);
        let u32s = |n: &str| -> Result<Vec<u32>, String> { Ok(ints(n, 4)?.into_iter().map(|x| x as u32).collect()) };
        let r = Reference { tokens: u32s("tokens")?, conv: ints("conv_off", 8)?, row: ints("row_off", 8)?, leftover: floats("leftover")?, lp: floats("topk_lp")?, ids: u32s("topk_ids")?,
                            kinds: f.metadata.get("ids").and_then(|s| serde_json::from_str::<Vec<String>>(s).ok()).unwrap_or_default().iter()
                                .map(|s| s.split('-').next().unwrap_or(s).to_string()).collect() };
        let n = r.tokens.len();
        let ascending = |v: &[usize], end: usize| v.windows(2).all(|w| w[0] <= w[1]) && v.last().is_some_and(|x| *x <= end);
        if r.row.len() != n + 1 || r.leftover.len() != n || r.lp.len() != r.ids.len() || !ascending(&r.row, r.lp.len()) || !ascending(&r.conv, n) || r.conv.len() < 2 {
            return Err(format!("{}: not a quality-suite reference (tokens, conv_off, row_off, topk_lp, topk_ids, leftover)", p.display()));
        }
        Ok(r)
    }
    fn convs(&self) -> usize {
        self.conv.len() - 1
    }
    fn scored(&self, i: usize) -> bool {
        self.row[i + 1] > self.row[i]
    }
    fn kind(&self, c: usize) -> &str {
        self.kinds.get(c).map_or("all", String::as_str)
    }

    /// Row i from the engine's logits after token i
    fn score(&self, conv: usize, i: usize, logits: &[f32]) -> Row {
        let mut best = 0;
        for (j, v) in logits.iter().enumerate() {
            if *v > logits[best] {
                best = j;
            }
        }
        let m = logits[best];
        // log of the sum of e^(x - m), in chunks of float32 sums (float64 over them)
        let sum: f64 = logits.chunks(256).map(|c| f64::from(c.iter().map(|v| (v - m).exp()).sum::<f32>())).sum();
        let ln = f64::from(m) + sum.ln();
        let (a, b) = (self.row[i], self.row[i + 1]);
        let next = self.tokens[i + 1];
        let (mut kld, mut seen, mut nll) = (0f64, 0f64, None);
        for k in a..b {
            let (id, r) = (self.ids[k] as usize, f64::from(self.lp[k]));
            let q = logits.get(id).map_or(f64::NEG_INFINITY, |v| f64::from(*v) - ln);
            kld += r.exp() * (r - q);
            seen += q.exp();
            if self.ids[k] == next {
                nll = Some((-r, -q));
            }
        }
        let left = f64::from(self.leftover[i]);
        if left > 0.0 {
            kld += left * (left / (1.0 - seen).max(1e-12)).ln();
        }
        Row { conv, at: i, kld, same: self.ids[a] as usize == best, nll }
    }
}

/// A fixed generator (splitmix64), so an error bar is the same every time
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

const BOOT: usize = 2000;

/// The mean of `f` over the rows (sum of its first over the sum of its second), and its error resampling conversations
fn mean(rows: &[Row], f: impl Fn(&Row) -> (f64, f64)) -> (f64, f64) {
    let mut by: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for r in rows {
        let (a, n) = f(r);
        let x = by.entry(r.conv).or_default();
        x.0 += a;
        x.1 += n;
    }
    let c: Vec<(f64, f64)> = by.into_values().collect();
    let total = c.iter().fold((0.0, 0.0), |a, x| (a.0 + x.0, a.1 + x.1));
    let mut rng = Rng(1);
    let draws: Vec<f64> = (0..BOOT)
        .map(|_| {
            let s = (0..c.len()).map(|_| c[rng.below(c.len())]).fold((0.0, 0.0), |a, x| (a.0 + x.0, a.1 + x.1));
            s.0 / s.1.max(1e-300)
        })
        .collect();
    let m = draws.iter().sum::<f64>() / BOOT as f64;
    let sd = (draws.iter().map(|d| (d - m) * (d - m)).sum::<f64>() / (BOOT - 1) as f64).sqrt();
    (total.0 / total.1.max(1e-300), sd)
}

fn report(rows: &[Row], kind: impl Fn(usize) -> String) {
    let mut kinds: Vec<String> = Vec::new();
    for r in rows {
        let k = kind(r.conv);
        if !kinds.contains(&k) {
            kinds.push(k);
        }
    }
    println!("{:<14} {:>5} {:>8} {:>20} {:>10} {:>9} {:>18} {:>18}", "kind", "convs", "rows", "KLD mean", "median", "p99", "top-1 %", "PPL ratio");
    for k in kinds.iter().map(String::as_str).chain(["all"]) {
        let v: Vec<Row> = rows.iter().filter(|r| k == "all" || kind(r.conv) == k).copied().collect();
        let mut s: Vec<f64> = v.iter().map(|r| r.kld).collect();
        s.sort_by(f64::total_cmp);
        let q = |p: f64| s[((s.len() - 1) as f64 * p) as usize];
        let mut cs: Vec<usize> = v.iter().map(|r| r.conv).collect();
        cs.dedup();
        let (a, ae) = mean(&v, |r| (r.kld, 1.0));
        let (t, te) = mean(&v, |r| (f64::from(u8::from(r.same)), 1.0));
        let (l, le) = mean(&v, |r| r.nll.map_or((0.0, 0.0), |(b, x)| (x - b, 1.0)));
        println!("{k:<14} {:>5} {:>8} {a:>11.5} ± {ae:.5} {:>10.6} {:>9.4} {:>10.2} ± {:.2} {:>9.4} ± {:.4}", cs.len(), v.len(), q(0.5), q(0.99), 100.0 * t, 100.0 * te, l.exp(), l.exp() * le);
    }
}

/// The rows of one run's files (comma-separated: a run in parts), in the reference's order
fn read_tsv(files: &str) -> Result<(Vec<Row>, BTreeMap<usize, String>), String> {
    let (mut rows, mut kinds) = (Vec::new(), BTreeMap::new());
    for p in files.split(',') {
        read_part(p, &mut rows, &mut kinds)?;
    }
    rows.sort_by_key(|r: &Row| r.at);
    if let Some(w) = rows.windows(2).find(|w| w[0].at == w[1].at) {
        return Err(format!("{files}: row {} twice", w[0].at));
    }
    Ok((rows, kinds))
}

fn read_part(p: &str, rows: &mut Vec<Row>, kinds: &mut BTreeMap<usize, String>) -> Result<(), String> {
    let t = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
    for l in t.lines().filter(|l| !l.starts_with('#')) {
        let w: Vec<&str> = l.split('\t').collect();
        let bad = || format!("{p}: {l}");
        let [conv, kind, at, kld, same, a, b] = w[..] else { return Err(bad()) };
        let conv = conv.parse().map_err(|_| bad())?;
        let nll = match (a.parse(), b.parse()) {
            (Ok(a), Ok(b)) => Some((a, b)),
            _ => None,
        };
        kinds.insert(conv, kind.to_string());
        rows.push(Row { conv, at: at.parse().map_err(|_| bad())?, kld: kld.parse().map_err(|_| bad())?, same: same == "1", nll });
    }
    Ok(())
}

fn pair(a: &str, b: &str) -> Result<(), String> {
    let ((ra, kinds), (rb, _)) = (read_tsv(a)?, read_tsv(b)?);
    let other: BTreeMap<usize, Row> = rb.iter().map(|r| (r.at, *r)).collect();
    let both: Vec<(Row, Row)> = ra.iter().filter_map(|r| other.get(&r.at).map(|o| (*r, *o))).collect();
    println!("{} rows of {} and {} in both\nA = {a}", both.len(), ra.len(), rb.len());
    let kind = |c: usize| kinds.get(&c).cloned().unwrap_or_default();
    report(&both.iter().map(|x| x.0).collect::<Vec<_>>(), kind);
    println!("B = {b}");
    report(&both.iter().map(|x| x.1).collect::<Vec<_>>(), kind);
    // the differences on the same rows (as a row's own kld and top-1 share)
    let d: Vec<Row> = both.iter().map(|(x, y)| Row { kld: x.kld - y.kld, ..*x }).collect();
    let t: Vec<Row> = both.iter().map(|(x, y)| Row { kld: f64::from(u8::from(x.same)) - f64::from(u8::from(y.same)), ..*x }).collect();
    let ((k, ke), (s, se)) = (mean(&d, |r| (r.kld, 1.0)), mean(&t, |r| (r.kld, 1.0)));
    println!("A - B on the same rows: KLD {k:+.5} ± {ke:.5}; top-1 {:+.3} ± {:.3} points", 100.0 * s, 100.0 * se);
    Ok(())
}

/// `nextsycl llm quality MODEL REF.safetensors --out FILE.tsv [--gpu N] [--max-ctx 5120] [--every K] [--from J] [--rows 8] [--limit-s S]`, or
/// `--pair A.tsv B.tsv`
pub(crate) fn run(args: &[String]) -> Result<(), String> {
    const HOW: &str = "quality MODEL REF.safetensors --out FILE.tsv [--gpu N] [--max-ctx 5120] [--every K] [--from J] [--rows 8] [--limit-s S] | quality --pair A.tsv B.tsv";
    let e = |x: nextsycl_core::Error| x.0;
    let opt = |k: &str| args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned();
    let num = |k: &str, d: usize| -> Result<usize, String> { opt(k).map_or(Ok(d), |v| v.parse().map_err(|_| format!("{k} {v}"))) };
    if args.get(1).is_some_and(|a| a == "--pair") {
        return pair(args.get(2).ok_or(HOW)?, args.get(3).ok_or(HOW)?);
    }
    let (model, refp) = (args.get(1).ok_or(HOW)?, args.get(2).ok_or(HOW)?);
    let out = opt("--out").ok_or(HOW)?;
    let (max_ctx, every, from, rows_at, limit) = (num("--max-ctx", 5120)?, num("--every", 1)?.max(1), num("--from", 0)?, num("--rows", 8)?.clamp(1, 64), num("--limit-s", usize::MAX)?);
    let r = Arc::new(Reference::open(Path::new(refp))?);
    let f = Gguf::open(Path::new(model)).map_err(|x| x.0)?;
    let gpu = nextsycl_core::Gpu::open(num("--gpu", 0)?).map_err(e)?;
    let mut log = |l: String| eprintln!("[{l}]");
    let eng = load_engine(&f, &[gpu], LoadOptions { expert_bytes: None, mirror_bytes: None, draft: false, kv: (max_ctx + 8, 1) }, &mut log)?;
    let mut sess = eng.session(max_ctx + 8).map_err(e)?;
    let picked: Vec<usize> = (from..r.convs()).step_by(every).filter(|c| r.conv[c + 1] - r.conv[*c] <= max_ctx).collect();
    println!("{}: {} of {} conversations (up to {max_ctx} tokens, every {every} from {from}), {rows_at} rows a pass", refp, picked.len(), r.convs());
    // the host's half: a row's log-probabilities over the vocabulary, on threads of their own
    let (tx, rx) = mpsc::sync_channel::<(usize, usize, Vec<f32>)>(64);
    let rx = Arc::new(Mutex::new(rx));
    let done = Arc::new(Mutex::new(Vec::<Row>::new()));
    let workers: Vec<_> = (0..8)
        .map(|_| {
            let (rx, r, done) = (rx.clone(), r.clone(), done.clone());
            std::thread::spawn(move || loop {
                let m = rx.lock().unwrap().recv();
                let Ok((c, i, logits)) = m else { return };
                let row = r.score(c, i, &logits);
                done.lock().unwrap().push(row);
            })
        })
        .collect();
    let t0 = std::time::Instant::now();
    let mut none = |_: &str, _: &nextsycl_core::DevBuf| -> nextsycl_core::Result<()> { Ok(()) };
    let (mut fed, mut ran) = (0usize, 0usize);
    for (n, &c) in picked.iter().enumerate() {
        if t0.elapsed().as_secs() as usize >= limit {
            println!("stopped after {limit} s: {n} conversations");
            break;
        }
        eng.reset_session(&mut sess).map_err(e)?;
        let (mut i, end) = (r.conv[c], r.conv[c + 1]);
        // (the last token has no row: nothing follows it)
        while i + 1 < end {
            let run = (i..end - 1).take_while(|k| r.scored(*k) == r.scored(i)).count();
            if r.scored(i) {
                let k = run.min(rows_at);
                let v = eng.forward_rows(&mut sess, &r.tokens[i..i + k], k, &mut none).map_err(e)?;
                for (j, l) in v.into_iter().enumerate() {
                    tx.send((c, i + j, l)).map_err(|_| "a scoring thread ended")?;
                }
                i += k;
            } else {
                // (the tail after the last scored row is not needed)
                if (i..end - 1).all(|k| !r.scored(k)) {
                    break;
                }
                eng.feed(&mut sess, &r.tokens[i..i + run], &mut none).map_err(e)?;
                i += run;
            }
        }
        fed += i - r.conv[c];
        ran += 1;
        if n % 50 == 49 {
            eprintln!("[{} conversations, {fed} tokens, {:.0} s]", n + 1, t0.elapsed().as_secs_f64());
        }
    }
    drop(tx);
    for w in workers {
        w.join().map_err(|_| "a scoring thread failed")?;
    }
    let mut rows = std::mem::take(&mut *done.lock().unwrap());
    rows.sort_by_key(|x| x.at);
    println!("{ran} conversations, {fed} tokens in {:.0} s", t0.elapsed().as_secs_f64());
    if rows.is_empty() {
        return Err("no rows scored".into());
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(&out).map_err(|x| format!("{out}: {x}"))?);
    writeln!(w, "# {model} against {refp}\n# conv\tkind\trow\tkld\tsame top\tnll reference\tnll test").map_err(|x| x.to_string())?;
    for x in &rows {
        let nll = x.nll.map_or("-\t-".to_string(), |(a, b)| format!("{a:.6}\t{b:.6}"));
        writeln!(w, "{}\t{}\t{}\t{:.8}\t{}\t{nll}", x.conv, r.kind(x.conv), x.at, x.kld, u8::from(x.same)).map_err(|x| x.to_string())?;
    }
    w.flush().map_err(|x| x.to_string())?;
    report(&rows, |c| r.kind(c).to_string());
    for l in eng.report(fed) {
        eprintln!("{l}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Reference {
        // two conversations of 3 tokens, rows after the first token of each
        Reference { tokens: vec![5, 1, 2, 5, 0, 3], conv: vec![0, 3, 6], row: vec![0, 2, 2, 2, 4, 4, 4], leftover: vec![0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
                    lp: vec![0.6f32.ln(), 0.3f32.ln(), 0.5f32.ln(), 0.5f32.ln()], ids: vec![1, 0, 0, 2], kinds: vec!["chat".into(), "code".into()] }
    }

    #[test]
    fn a_row_against_itself_is_zero_and_another_is_not() {
        let r = tiny();
        // p = .3, .6, then .1 over two others
        let lg: Vec<f32> = [0.3f32, 0.6, 0.05, 0.05].iter().map(|p| p.ln() + 7.0).collect();
        let x = r.score(0, 0, &lg);
        assert!(x.kld.abs() < 1e-6 && x.same, "{x:?}");
        let (a, b) = x.nll.unwrap();
        assert!((a - b).abs() < 1e-6 && (a + 0.6f64.ln()).abs() < 1e-6);
        // the uniform: sum p ln(p / .25), the leftover against .5
        let u = r.score(0, 0, &[0.0; 4]);
        let want = 0.6 * (0.6f64 / 0.25).ln() + 0.3 * (0.3f64 / 0.25).ln() + 0.1 * (0.1f64 / 0.5).ln();
        assert!((u.kld - want).abs() < 1e-6 && !u.same);
    }

    #[test]
    fn a_run_in_parts_is_read_as_one() {
        let d = std::env::temp_dir().join(format!("nsq-quality-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let (a, b) = (d.join("a.tsv"), d.join("b.tsv"));
        std::fs::write(&a, "# head\n0\tchat\t7\t0.5\t1\t-\t-\n").unwrap();
        std::fs::write(&b, "1\tcode\t3\t0.25\t0\t1.0\t2.0\n").unwrap();
        let (rows, kinds) = read_tsv(&format!("{},{}", a.display(), b.display())).unwrap();
        assert_eq!(rows.iter().map(|r| r.at).collect::<Vec<_>>(), [3, 7]);
        assert_eq!((rows[0].nll, rows[1].nll, kinds.len()), (Some((1.0, 2.0)), None, 2));
        // a row in two of the parts: a run counted twice
        assert!(read_tsv(&format!("{},{}", a.display(), a.display())).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn means_weigh_rows_and_resample_conversations() {
        let row = |conv, kld| Row { conv, at: 0, kld, same: true, nll: None };
        let v = vec![row(0, 1.0), row(0, 1.0), row(0, 1.0), row(1, 5.0)];
        let (m, e) = mean(&v, |r| (r.kld, 1.0));
        assert_eq!(m, 2.0);
        assert!(e > 0.5);
        // one conversation: nothing to resample
        assert!(mean(&v[..3], |r| (r.kld, 1.0)).1 < 1e-12);
    }
}
