//! The second card's guidance pass in a process of its own (NS_C3_SPLIT=process): two cards' passes in one process
//! slow each other down (docs/ports/cosmos3-nano.md, "Two cards"), two processes do not. The engine starts its own
//! program again with NS_C3_WORKER=1 (a program that runs this engine calls `serve_if_worker` first thing) and talks
//! to it over the pipes: a frame is a JSON header (u32 length + bytes) and a float32 payload (u64 count + values).
//!
//! ```text
//!   load   {files, gpu, settings}               -> the transformer on that card
//!   prompt {ids}                                -> the prompt's keys and values (the understanding pathway)
//!   prep   {m, cache} + the rotary table         -> the pass's rows, scratch
//!   step   {nv, ns, noisy, step} + vis|snd|temb -> velocity vis|snd
//! ```

use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;

use nextsycl_core::{DevBuf, Error, Gpu, Result};
use serde_json::{json, Value};

use crate::dit;

fn put(w: &mut impl Write, head: &Value, data: &[f32]) -> std::io::Result<()> {
    let h = serde_json::to_vec(head).unwrap_or_default();
    w.write_all(&(h.len() as u32).to_le_bytes())?;
    w.write_all(&h)?;
    w.write_all(&(data.len() as u64).to_le_bytes())?;
    // SAFETY: floats viewed as bytes.
    w.write_all(unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) })?;
    w.flush()
}

fn get(r: &mut impl Read) -> std::io::Result<(Value, Vec<f32>)> {
    let mut n4 = [0u8; 4];
    r.read_exact(&mut n4)?;
    let mut h = vec![0u8; u32::from_le_bytes(n4) as usize];
    r.read_exact(&mut h)?;
    let mut n8 = [0u8; 8];
    r.read_exact(&mut n8)?;
    let n = u64::from_le_bytes(n8) as usize;
    let mut d = vec![0f32; n];
    // SAFETY: floats filled as bytes.
    r.read_exact(unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), n * 4) })?;
    Ok((serde_json::from_slice(&h).unwrap_or(Value::Null), d))
}

/// The worker's end: when NS_C3_WORKER is set, serve the pipes and exit (a program that runs this engine calls this
/// before anything else)
pub fn serve_if_worker() {
    if std::env::var("NS_C3_WORKER").is_err() {
        return;
    }
    let code = match serve() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("cosmos3 worker: {}", e.0);
            1
        }
    };
    std::process::exit(code);
}

fn serve() -> Result<()> {
    let io = |e: std::io::Error| Error(format!("the pipe: {e}"));
    let mut r = BufReader::with_capacity(8 << 20, std::io::stdin().lock());
    let mut w = BufWriter::with_capacity(8 << 20, std::io::stdout().lock());
    let mut d: Option<(dit::Dit, dit::Host)> = None;
    let mut cache: Option<dit::UndCache> = None;
    let mut pass: Option<(DevBuf, dit::Scratch)> = None;
    loop {
        let (h, data) = match get(&mut r) {
            Ok(x) => x,
            Err(_) => return Ok(()), // the engine went
        };
        let reply = (|| -> Result<(Value, Vec<f32>)> {
            match h["cmd"].as_str() {
                Some("load") => {
                    let f = |k: &str| h["files"][k].as_str().map(PathBuf::from);
                    let packed = Arc::new(dit::Packed::open(&f("denoiser").ok_or_else(|| Error("no denoiser".into()))?)?);
                    let shards = match f("transformer-index").filter(|p| p.exists()) {
                        Some(ix) if h["exact"] != false => Some(dit::Shards::open(&ix)?),
                        _ => None,
                    };
                    let gpu = Gpu::open(h["gpu"].as_u64().unwrap_or(1) as usize)?;
                    let int8 = h["int8"] == true;
                    let (mut x, host) = dit::Dit::load(&packed, shards.as_ref(), int8, &gpu, &mut |l| eprintln!("{l}"))?;
                    x.w8 = h["w8"] == true;
                    d = Some((x, host));
                    Ok((json!({"ok": true}), Vec::new()))
                }
                Some("prompt") => {
                    let (x, host) = d.as_ref().ok_or_else(|| Error("not loaded".into()))?;
                    let ids: Vec<u32> = h["ids"].as_array().map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect()).unwrap_or_default();
                    pass = None;
                    cache = Some(x.understand(host, &ids)?);
                    Ok((json!({"ok": true}), Vec::new()))
                }
                Some("prep") => {
                    let (x, _) = d.as_ref().ok_or_else(|| Error("not loaded".into()))?;
                    let c = cache.as_ref().ok_or_else(|| Error("no prompt".into()))?;
                    let gpu = &x.nsd.gpu;
                    let m = h["m"].as_u64().unwrap_or(0) as usize;
                    pass = Some((DevBuf::from_f32(gpu, &data)?, dit::Scratch::new(gpu, m, c.n, h["cache"] == true)?));
                    Ok((json!({"ok": true}), Vec::new()))
                }
                Some("step") => {
                    let (x, host) = d.as_ref().ok_or_else(|| Error("not loaded".into()))?;
                    let c = cache.as_ref().ok_or_else(|| Error("no prompt".into()))?;
                    let (cs, sc) = pass.as_ref().ok_or_else(|| Error("no prep".into()))?;
                    let nv = h["nv"].as_u64().unwrap_or(0) as usize;
                    let ns = h["ns"].as_u64().unwrap_or(0) as usize;
                    let noisy: Vec<(usize, usize)> = h["noisy"].as_array().map(|a| a.iter().map(|p| (p[0].as_u64().unwrap_or(0) as usize, p[1].as_u64().unwrap_or(0) as usize)).collect()).unwrap_or_default();
                    let step = h["step"].as_array().map(|s| (s[0].as_u64().unwrap_or(0) as usize, s[1].as_u64().unwrap_or(0) as usize,
                                                              if s[2] == "store" { dit::StepCache::Store } else { dit::StepCache::Reuse }));
                    let (vis, rest) = data.split_at(nv * dit::PATCH_DIM);
                    let (snd, temb) = rest.split_at(ns * dit::SOUND);
                    let (v, s) = x.velocity(host, c, vis, nv, &noisy, snd, ns, cs, temb, sc, step)?;
                    let mut out = v;
                    out.extend(s);
                    Ok((json!({"ok": true}), out))
                }
                Some("exit") => Ok((json!({"exit": true}), Vec::new())),
                k => Err(Error(format!("no command {k:?}"))),
            }
        })();
        match reply {
            Ok((v, data)) => {
                put(&mut w, &v, &data).map_err(io)?;
                if v["exit"] == true {
                    return Ok(());
                }
            }
            Err(e) => put(&mut w, &json!({"ok": false, "error": e.0}), &[]).map_err(io)?,
        }
    }
}

/// The engine's end: the worker process and its pipes
pub struct Remote {
    child: Child,
    to: BufWriter<ChildStdin>,
    from: BufReader<ChildStdout>,
    pub gpu: usize,
}

impl Remote {
    /// Start the worker (this program again, NS_C3_WORKER=1) and load the transformer on `gpu`
    pub fn start(files: &crate::ModelFiles, packed: &std::path::Path, gpu: usize, exact: bool, int8: bool, w8: bool) -> Result<Remote> {
        let exe = std::env::var("NS_C3_WORKER_EXE").map(PathBuf::from).or_else(|_| std::env::current_exe())
            .map_err(|e| Error(format!("the worker's program: {e}")))?;
        let mut child = Command::new(&exe).env("NS_C3_WORKER", "1").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn()
            .map_err(|e| Error(format!("starting the worker ({}): {e}", exe.display())))?;
        let to = BufWriter::with_capacity(8 << 20, child.stdin.take().ok_or_else(|| Error("the worker has no stdin".into()))?);
        let from = BufReader::with_capacity(8 << 20, child.stdout.take().ok_or_else(|| Error("the worker has no stdout".into()))?);
        let mut r = Remote { child, to, from, gpu };
        let mut fl: serde_json::Map<String, Value> = files.iter().map(|(k, v)| (k.clone(), json!(v))).collect();
        fl.insert("denoiser".into(), json!(packed));
        r.call(&json!({"cmd": "load", "files": fl, "gpu": gpu, "exact": exact, "int8": int8, "w8": w8}), &[])?;
        Ok(r)
    }

    pub fn call(&mut self, head: &Value, data: &[f32]) -> Result<Vec<f32>> {
        put(&mut self.to, head, data).map_err(|e| Error(format!("the worker's pipe: {e}")))?;
        let (h, d) = get(&mut self.from).map_err(|e| Error(format!("the worker's pipe: {e} (it ended?)")))?;
        if h["ok"] == false {
            return Err(Error(format!("the worker: {}", h["error"].as_str().unwrap_or("?"))));
        }
        Ok(d)
    }
}

impl Drop for Remote {
    fn drop(&mut self) {
        let _ = put(&mut self.to, &json!({"cmd": "exit"}), &[]);
        let _ = self.child.wait();
    }
}
