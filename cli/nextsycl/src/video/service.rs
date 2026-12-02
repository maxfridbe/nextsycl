//! The video service from the host (H3's `sycl-h3 start | stop | gpus | logs`): the daemon in its container
//! (`nextsycl-video`), the GPUs, the logs. The models are registry entries; their files, the registry and the output
//! directory are mounted at their own paths, so a job's paths are the same inside and out. A file registered after the
//! container was made can be in a folder it does not mount: `nextsycl video mounts` says so, and the front door makes
//! the container again when the studio is idle (glue/serve/src/home/life.rs `video_mounts`).
//!
//! Settings (environment, or nextsycl.conf):
//!
//! ```text
//!   NS_VIDEO_MODEL        the model jobs get unless they name one ("engine"): a registry id (default: the first video
//!                         model)
//!   NS_VIDEO_ENGINES      the other models a job may name, space-separated ids (e.g. "minimax-h3-q4km minimax-h3-q6k")
//!   NS_VIDEO_OUT          where clips go (default ~/.local/share/nextsycl/video)
//!   NS_VIDEO_GPUS         GPUs to serve, e.g. "0 1" (default all)   NS_VIDEO_SHARED_GPUS  GPUs the hooks are about
//!   NS_VIDEO_IDLE         seconds without a job before an engine unloads; 0 = never (default 600)
//!   NS_VIDEO_GPU_LOCK     a lock file shared with the GPU's other users
//!   NS_VIDEO_LLM_SWITCHER a front end's model switcher URL: its model stops before loading, comes back after
//!   NS_VIDEO_MODELS_DIR   a directory seen as /models in the container: what clips, templates and scene files name
//!                         as /models/... (the pixel upscalers, LoRAs - H3's paths)
//!   the studio (`serve`):  NS_VIDEO_LISTEN, NS_VIDEO_PORT (127.0.0.1, 8095), NS_VIDEO_STUDIO_DIR (its queue and
//!                         state, ~/.local/share/nextsycl/studio), NS_VIDEO_LLM_MODES (the language models it
//!                         switches), NS_VIDEO_GPUSTAT (/run/gpustat.json), NS_VIDEO_TEMPLATES
//! ```

use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant};

use nextsycl_models::{config::Config, registry as models};
use serde_json::Value;

use super::client;
use crate::container::{mount, Ce, SOCKET_DIR_IN};

/// The video engine's container: `nextsycl-video` after NS_CONTAINER_PREFIX (a build copy's test daemon beside production's)
pub fn engine() -> String {
    format!("{}nextsycl-video", std::env::var("NS_CONTAINER_PREFIX").unwrap_or_default())
}

pub fn socket(cfg: &Config) -> PathBuf {
    cfg.socket_dir().join("video.sock")
}

fn socket_ready(cfg: &Config) -> bool {
    std::os::unix::net::UnixStream::connect(socket(cfg)).is_ok()
}

/// Where clips go: NS_VIDEO_OUT, else ~/.local/share/nextsycl/video
pub fn out_dir(cfg: &Config) -> PathBuf {
    cfg.get("NS_VIDEO_OUT").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(format!("{}/.local/share/nextsycl/video", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())))
    })
}

fn wait_until(what: &str, secs: u64, mut ok: impl FnMut() -> bool) -> Result<(), String> {
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(secs) {
        if ok() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    Err(format!("{what} did not come up in {secs} s (nextsycl video logs)"))
}

fn repeated(raw: &[String], name: &str) -> Vec<String> {
    let mut v = Vec::new();
    let mut it = raw.iter();
    while let Some(a) = it.next() {
        if a == name {
            if let Some(x) = it.next() {
                v.push(x.clone());
            }
        }
    }
    v
}

/// `nextsycl video start [--model ID] [--engine ID]... [--all | --gpu N ...] [--shared-gpu N ...]`: the daemon's
/// container
pub fn start(cfg: &Config, raw: &[String]) -> Result<(), String> {
    let all = raw.iter().any(|a| a == "--all");
    let gpus = repeated(raw, "--gpu");
    if all && !gpus.is_empty() {
        return Err("give --all or --gpu N ..., not both".into());
    }
    let gpus: Vec<String> = if all || !gpus.is_empty() { gpus } else { cfg.or("NS_VIDEO_GPUS", "").split_whitespace().map(String::from).collect() };
    let shared = repeated(raw, "--shared-gpu");
    let shared: Vec<String> = if shared.is_empty() { cfg.or("NS_VIDEO_SHARED_GPUS", "").split_whitespace().map(String::from).collect() } else { shared };
    for g in gpus.iter().chain(&shared) {
        g.parse::<usize>().map_err(|_| format!("{g}: not a GPU number (nextsycl video gpus)"))?;
    }
    // the models: the default and the others a job may name, every one a registry entry
    let model_id = super::opt(raw, "--model").map(str::to_string).or_else(|| cfg.get("NS_VIDEO_MODEL"));
    let (m, _) = super::model(cfg, model_id.as_deref())?;
    let id = m["id"].as_str().unwrap_or("").to_string();
    let mut others = repeated(raw, "--engine");
    if others.is_empty() {
        others = cfg.or("NS_VIDEO_ENGINES", "").split_whitespace().map(String::from).collect();
    }
    let mut entries: Vec<Value> = vec![m.clone()];
    for o in &others {
        entries.push(super::model(cfg, Some(o))?.0);
    }
    // not while one's files move to another drive (nextsycl models move)
    for e in &entries {
        crate::drives::not_moving(cfg, e["id"].as_str().unwrap_or(""))?;
    }
    // the --opt-NAMEs the engine takes at load: checked here, passed as the variables they set
    let (_, opts) = super::kind_and_options(&m)?;

    let ce = Ce::new(cfg)?;
    if ce.running(&engine()) {
        println!("the video engine is already running");
        return client::status(&["--no-stream".into()], &|| String::new());
    }
    ce.need_image()?;
    for f in ["nextsycl", "libnextsycl-video.so"] {
        if !cfg.dist.join(f).exists() {
            return Err(format!("{}: not built yet (./build.sh)", cfg.dist.join(f).display()));
        }
    }
    ce.remove(&engine()); // a stopped one from before
    let out = out_dir(cfg);
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let sock_dir = cfg.socket_dir();
    std::fs::create_dir_all(&sock_dir).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(socket(cfg));

    let mut args: Vec<String> = vec!["run".into(), "-d".into(), "--init".into(), "--name".into(), engine(), "--network".into(), "host".into()];
    // a stop waits for the running job's next step boundary (about a second at production size), then unloads
    args.extend(["--stop-timeout".into(), "150".into()]);
    args.extend(ce.user_args());
    args.extend(ce.gpu_args());
    args.extend(mount(&cfg.dist, "/app", true));
    // the registry, the models' and their LoRAs' files, read-only at their own paths; the clips, writable
    let reg = models::registry(cfg);
    for d in model_dirs(cfg, &entries)? {
        args.extend(mount(&d, &d.to_string_lossy(), true));
    }
    args.extend(mount(&out, &out.to_string_lossy(), false));
    if let Some(m) = cfg.get("NS_VIDEO_MODELS_DIR") {
        args.extend(mount(&PathBuf::from(m), "/models", true));
    }
    args.extend(mount(&sock_dir, SOCKET_DIR_IN, false));
    let mut daemon_args: Vec<String> = vec!["--socket".into(), format!("{SOCKET_DIR_IN}/video.sock"), "--model".into(), id.clone(),
                                           "--idle".into(), cfg.or("NS_VIDEO_IDLE", "600")];
    for o in &others {
        daemon_args.extend(["--engine".into(), o.clone()]);
    }
    for g in &gpus {
        daemon_args.extend(["--gpu".into(), g.clone()]);
    }
    for g in &shared {
        daemon_args.extend(["--shared-gpu".into(), g.clone()]);
    }
    if let Some(lock) = cfg.get("NS_VIDEO_GPU_LOCK") {
        let dir = PathBuf::from(&lock).parent().map(|d| d.to_path_buf()).unwrap_or_default();
        args.extend(mount(&dir, &dir.to_string_lossy(), false));
        daemon_args.extend(["--gpu-lock".into(), lock]);
    }
    if let Some(sw) = cfg.get("NS_VIDEO_LLM_SWITCHER") {
        // a nextsycl.conf written before the studio's methods moved (2026-12-01) names /rpc/llm.mode: the same method now
        daemon_args.extend(["--llm-switcher".into(), sw.replace("/rpc/llm.mode", "/internal_api/studio/llm.mode")]);
    }
    // serve says where it is (--door); a daemon started by hand has no door to ask
    if let Some(door) = super::opt(raw, "--door") {
        daemon_args.extend(["--door".into(), door.to_string()]);
    }
    args.extend(["-e".into(), format!("NS_REGISTRY={}", reg.display()), "-e".into(), "ONEAPI_DEVICE_SELECTOR=level_zero:*".into()]);
    // the engine's own settings: from the configuration (NSD_*, H3_*), then the --opt-NAMEs
    for (k, v) in cfg.with_prefix("NSD_").into_iter().chain(cfg.with_prefix("H3_")) {
        args.extend(["-e".into(), format!("{k}={v}")]);
    }
    for (k, v) in &opts.settings {
        args.extend(["-e".into(), format!("{k}={v}")]);
    }
    args.extend([ce.image.clone(), "bash".into(), "-c".into(),
                 "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /app/nextsycl video daemon \"$@\"".into(), "nextsycl".into()]);
    args.extend(daemon_args);
    let st = ce.cmd().args(&args).stdout(Stdio::null()).status().map_err(|e| e.to_string())?;
    if !st.success() {
        return Err(format!("{} run failed", ce.bin));
    }
    wait_until("the video engine", 60, || socket_ready(cfg))?;
    client::status(&["--no-stream".into()], &|| String::new())
}

/// The folders the daemon's container mounts for its models (read-only, at their own paths): the registry's, each
/// entry's files' (the optional ones too: a stand-in text encoder's donors and keys), and the LoRAs of the first
/// entry's architecture
pub fn model_dirs(cfg: &Config, entries: &[Value]) -> Result<std::collections::BTreeSet<PathBuf>, String> {
    let mut paths = vec![models::registry(cfg)];
    for e in entries {
        paths.extend(models::paths(e));
    }
    if let Some(m) = entries.first() {
        for l in models::all(cfg)?.iter().filter(|l| models::kind_of(l) == "lora" && l["arch"] == m["arch"]) {
            paths.extend(models::paths(l));
        }
    }
    let mut dirs = std::collections::BTreeSet::new();
    for p in paths {
        let d = if p.is_dir() { p } else { p.parent().map(PathBuf::from).unwrap_or_default() };
        if !d.as_os_str().is_empty() && d.exists() {
            dirs.insert(d);
        }
    }
    Ok(dirs)
}

/// The folders `needed` that no mount in `mounted` (a container's mount sources) covers: the same folder or one above it
pub fn uncovered(needed: &std::collections::BTreeSet<PathBuf>, mounted: &[PathBuf]) -> Vec<PathBuf> {
    needed.iter().filter(|d| !mounted.iter().any(|m| d.starts_with(m))).cloned().collect()
}

/// The models a running daemon was started with, from its container's command (`--model ID`, `--engine ID`...)
pub fn models_of_cmd(cmd: &[String]) -> Vec<String> {
    cmd.windows(2).filter(|w| w[0] == "--model" || w[0] == "--engine").map(|w| w[1].clone()).collect()
}

/// `nextsycl video mounts`: whether the running daemon's container sees every folder its models' registry entries name
/// now - a file registered after the container was made (a model pulled, an optional file refreshed) is in a folder it
/// may not mount. Prints `ok`, `stopped`, or `stale` and the folders, one a line (the front door recreates the daemon
/// when it is idle: glue/serve/src/home/life.rs `video_mounts`)
pub fn mounts(cfg: &Config) -> Result<(), String> {
    let ce = Ce::new(cfg)?;
    if !ce.running(&engine()) {
        println!("stopped");
        return Ok(());
    }
    let inspect = |fmt: &str| -> Result<String, String> {
        let o = ce.cmd().args(["container", "inspect", "-f", fmt, &engine()]).stderr(Stdio::null()).output().map_err(|e| e.to_string())?;
        Ok(String::from_utf8_lossy(&o.stdout).into_owned())
    };
    let cmd: Vec<String> = serde_json::from_str(inspect("{{json .Config.Cmd}}")?.trim()).unwrap_or_default();
    let mounted: Vec<PathBuf> = inspect("{{range .Mounts}}{{.Source}}\n{{end}}")?.lines().filter(|l| !l.is_empty()).map(PathBuf::from).collect();
    let mut entries = Vec::new();
    for id in models_of_cmd(&cmd) {
        // a model gone from the registry: nothing of it to mount
        if let Ok((m, _)) = super::model(cfg, Some(&id)) {
            entries.push(m);
        }
    }
    let missing = uncovered(&model_dirs(cfg, &entries)?, &mounted);
    if missing.is_empty() {
        println!("ok");
    } else {
        println!("stale");
        for d in missing {
            println!("{}", d.display());
        }
    }
    Ok(())
}

/// `nextsycl video stop`: the running jobs stop at their next step boundary, the engines unload, the daemon ends
pub fn stop(cfg: &Config) -> Result<(), String> {
    let ce = Ce::new(cfg)?;
    if ce.running(&engine()) {
        let _ = client::post("/internal_api/engine/shutdown", None);
        let t0 = Instant::now();
        while ce.running(&engine()) && t0.elapsed() < Duration::from_secs(150) {
            std::thread::sleep(Duration::from_millis(500));
        }
        if ce.running(&engine()) {
            ce.stop(&engine(), 150); // the backstop: SIGTERM means the same to the daemon
        }
        ce.remove(&engine());
        println!("video engine: stopped");
    } else {
        println!("video engine: not running");
    }
    Ok(())
}

/// `nextsycl video gpus`: from the running daemon, or a short-lived container
pub fn gpus(cfg: &Config, raw: &[String]) -> Result<(), String> {
    if raw.iter().any(|a| a == "--json") {
        return super::gpus(raw); // in the container (the daemon asks it so)
    }
    let list = match client::get("/internal_api/engine/gpus") {
        Ok(v) => v,
        Err(_) => {
            let ce = Ce::new(cfg)?;
            ce.need_image()?;
            let mut args: Vec<String> = vec!["run".into(), "--rm".into()];
            args.extend(ce.user_args());
            args.extend(ce.gpu_args());
            args.extend(mount(&cfg.dist, "/app", true));
            args.extend(["-e".into(), "ONEAPI_DEVICE_SELECTOR=level_zero:*".into()]);
            args.extend([ce.image.clone(), "bash".into(), "-c".into(),
                         "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /app/nextsycl video gpus --json".into()]);
            let out = ce.cmd().args(&args).stderr(Stdio::inherit()).output().map_err(|e| e.to_string())?;
            if !out.status.success() {
                return Err("could not list the GPUs".into());
            }
            serde_json::from_slice(&out.stdout).map_err(|e| format!("nextsycl video gpus: {e}"))?
        }
    };
    println!("{:<4} {:<34} {:>8}  {:<14} SERVED", "GPU", "NAME", "MEMORY", "PCI");
    for g in list.as_array().cloned().unwrap_or_default() {
        println!("{:<4} {:<34} {:>5.1}GiB  {:<14} {}", g["index"].to_string(), g["name"].as_str().unwrap_or("?"), g["mem_gib"].as_f64().unwrap_or(0.0),
                 g["pci"].as_str().unwrap_or(""), match g["served"].as_bool() { Some(true) => "yes", Some(false) => "no", None => "-" });
    }
    Ok(())
}

/// `nextsycl video logs`: the daemon's, followed
pub fn logs(cfg: &Config) -> Result<(), String> {
    let ce = Ce::new(cfg)?;
    let st = ce.cmd().args(["logs", "-f", &engine()]).status().map_err(|e| e.to_string())?;
    if st.success() {
        Ok(())
    } else {
        Err(format!("no log for {} (is it running?)", engine()))
    }
}

// ---- the studio: the web front end and its clip queue, a host process -------------------------------------------

/// The studio's process files: its pid, where it listens, its log - beside the daemon's socket
fn studio_files(cfg: &Config) -> (PathBuf, PathBuf, PathBuf) {
    let d = cfg.socket_dir();
    (d.join("studio.pid"), d.join("studio.listen"), d.join("studio.log"))
}

pub fn studio_pid(cfg: &Config) -> Option<u32> {
    let pid: u32 = std::fs::read_to_string(studio_files(cfg).0).ok()?.trim().parse().ok()?;
    let cmd = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    String::from_utf8_lossy(&cmd).contains("studio").then_some(pid)
}

/// "studio: http://..." or "not running", under status
pub fn web_line(cfg: &Config) -> String {
    if studio_pid(cfg).is_none() {
        return "studio: not running (nextsycl video serve)".into();
    }
    let listen = std::fs::read_to_string(studio_files(cfg).1).unwrap_or_default();
    let shown = match listen.split_once(':') {
        Some(("0.0.0.0", port)) => format!("{}:{port}", std::fs::read_to_string("/etc/hostname").unwrap_or_default().trim()),
        _ => listen,
    };
    format!("studio: http://{shown}/")
}

/// The front end's denoiser names for the daemon's models (INT8 -> minimax-h3, Q6_K -> minimax-h3-q6k, ...)
pub fn engine_names(cfg: &Config) -> Vec<(String, String)> {
    let mut ids: Vec<String> = cfg.get("NS_VIDEO_MODEL").into_iter().collect();
    ids.extend(cfg.or("NS_VIDEO_ENGINES", "").split_whitespace().map(String::from));
    if ids.is_empty() {
        if let Ok((m, _)) = super::model(cfg, None) {
            ids.push(m["id"].as_str().unwrap_or("").to_string());
        }
    }
    ids.into_iter().map(|id| (nextsycl_serve::video::studio::queue::quant_of(&id).to_string(), id)).collect()
}

/// `nextsycl video serve [--bind ADDR] [--port N]`: the studio, as a host process of its own (setsid: it outlives
/// this command). On the host, not in a container: the language models it switches (NS_VIDEO_LLM_MODES) are the
/// host's own programs.
pub fn serve(cfg: &Config, raw: &[String]) -> Result<(), String> {
    let bind = super::opt(raw, "--bind").map(str::to_string).unwrap_or_else(|| cfg.or("NS_VIDEO_LISTEN", "127.0.0.1"));
    let port: u16 = super::opt(raw, "--port").map(str::to_string).unwrap_or_else(|| cfg.or("NS_VIDEO_PORT", "8095")).parse()
        .map_err(|_| "--port: not a port")?;
    if studio_pid(cfg).is_some() {
        println!("the studio is already running ({})", web_line(cfg));
        return Ok(());
    }
    if !nextsycl_serve::wfe::exists(&cfg.dist.join("wfe"), "video/index.html") {
        return Err(format!("{}: the front end is not built yet (./build.sh wfe)", cfg.dist.join("wfe").display()));
    }
    let sock_dir = cfg.socket_dir();
    std::fs::create_dir_all(&sock_dir).map_err(|e| e.to_string())?;
    let listen = if bind.contains(':') && !bind.starts_with('[') { format!("[{bind}]:{port}") } else { format!("{bind}:{port}") };
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    let dir = cfg.get("NS_VIDEO_STUDIO_DIR").unwrap_or_else(|| format!("{home}/.local/share/nextsycl/studio"));
    let out = out_dir(cfg);
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let (pidf, listenf, logf) = studio_files(cfg);
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut c = std::process::Command::new("setsid");
    c.arg(exe).args(["video", "studio", "--listen", &listen, "--socket"]).arg(socket(cfg)).arg("--ui").arg(cfg.dist.join("wfe"))
        .arg("--out").arg(&out).args(["--dir", &dir, "--gpustat", &cfg.or("NS_VIDEO_GPUSTAT", "/run/gpustat.json"), "--logs", &format!("{dir}/logs")]);
    if let Some(t) = cfg.get("NS_VIDEO_TEMPLATES") {
        c.args(["--templates", &t]);
    }
    if let Some(m) = cfg.get("NS_VIDEO_LLM_MODES") {
        c.args(["--llm-modes", &m]);
    }
    c.args(["--https-port", &serve_https_port(cfg, port).to_string()]);
    for (q, id) in engine_names(cfg) {
        c.args(["--engine-name", &format!("{q}={id}")]);
    }
    let log = std::fs::OpenOptions::new().create(true).append(true).open(&logf).map_err(|e| format!("{}: {e}", logf.display()))?;
    let child = c.stdin(Stdio::null()).stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log).spawn().map_err(|e| e.to_string())?;
    std::fs::write(&pidf, format!("{}\n", child.id())).map_err(|e| e.to_string())?;
    std::fs::write(&listenf, &listen).map_err(|e| e.to_string())?;
    let reach = match bind.as_str() {
        "0.0.0.0" => format!("127.0.0.1:{port}"),
        "::" | "[::]" => format!("[::1]:{port}"),
        _ => listen.clone(),
    };
    wait_until("the studio", 20, || std::net::TcpStream::connect(&reach).is_ok())?;
    // setsid forks: the studio's own pid is the listener's
    if let Ok(o) = std::process::Command::new("pgrep").args(["-f", &format!("video studio --listen {listen}")]).output() {
        if let Some(p) = String::from_utf8_lossy(&o.stdout).lines().last() {
            std::fs::write(&pidf, format!("{p}\n")).map_err(|e| e.to_string())?;
        }
    }
    println!("{}", web_line(cfg));
    Ok(())
}

/// The studio's own process (`serve` starts it): its options as `sycl-h3 studio` took them
pub fn studio(raw: &[String]) -> Result<(), String> {
    use nextsycl_serve::video::studio;
    let need = |k: &str| super::opt(raw, k).map(str::to_string).ok_or_else(|| format!("studio needs {k}"));
    let dir = PathBuf::from(need("--dir")?);
    let out = need("--out")?;
    let engines = repeated(raw, "--engine-name").iter().filter_map(|e| e.split_once('=').map(|(q, i)| (q.to_string(), i.to_string()))).collect();
    let listen = need("--listen")?;
    let https = https_beside(&listen, super::opt(raw, "--https-port").map(str::to_string).or_else(|| std::env::var("NS_VIDEO_HTTPS_PORT").ok()))?;
    studio::run(studio::Options {
        https,
        listen,
        socket: need("--socket")?.into(),
        ui: need("--ui")?.into(),
        out: out.clone().into(),
        // the clips' directory is mounted at its own path in the daemon's container: the same path both sides
        out_in: out,
        logs: super::opt(raw, "--logs").map(PathBuf::from).unwrap_or_else(|| dir.join("logs")),
        dir,
        templates: super::opt(raw, "--templates").map(PathBuf::from),
        gpustat: super::opt(raw, "--gpustat").unwrap_or("/run/gpustat.json").into(),
        llm_modes: super::opt(raw, "--llm-modes").map(PathBuf::from),
        engines,
        worker_ram: worker_ram(),
        // its cards and host memory by the front door's word: this machine's, unless told otherwise ("off": none)
        door: Some(super::opt(raw, "--door").map(str::to_string).or_else(|| std::env::var("NS_VIDEO_DOOR").ok()).unwrap_or_else(|| "127.0.0.1:8000".to_string())).filter(|d| d != "off"),
    })
    .map_err(|e| e.0)
}

/// Each video model's worker drop in host memory, MiB, by registry id: its entry's ram_gib, else its card's (the slot rule's
/// figure for a further worker: glue/serve/src/video/studio/slots.rs); none readable: empty (every worker at the flat figure)
fn worker_ram() -> Vec<(String, u64)> {
    let cfg = nextsycl_models::config::Config::load();
    let entries = nextsycl_models::registry::all(&cfg).unwrap_or_default();
    let cards = nextsycl_models::catalog::Catalog::load(&cfg).map(|c| c.models).unwrap_or_default();
    nextsycl_serve::video::studio::slots::ram_table(&entries, &cards)
}

/// `video serve`'s HTTPS port for the studio: NS_VIDEO_HTTPS_PORT, else its port + 1 - unless another of this box's
/// services has that port (8095 + 1 is the second image server's 8096): then none, said
fn serve_https_port(cfg: &Config, port: u16) -> u16 {
    if let Some(p) = cfg.get("NS_VIDEO_HTTPS_PORT").and_then(|p| p.trim().parse().ok()) {
        return p;
    }
    let want = port.saturating_add(1);
    let others = [("NS_SERVE_PORT", 8000), ("NS_SERVE_HTTPS_PORT", 8443), ("NS_SWITCH_PORT", 8001), ("NS_CHAT_UI_PORT", 8080), ("NS_PORT", 8085),
                  ("NS_IMAGE_PORT", 8086), ("NS_AUDIO_PORT", 8087), ("NS_MODEL3D_PORT", 8088), ("NS_IMAGE_PORT2", 8096), ("NS_AUDIO_PORT2", 8097),
                  ("NS_MODEL3D_PORT2", 8098)];
    match others.iter().find(|(k, d)| cfg.get(k).and_then(|v| v.trim().parse::<u16>().ok()).unwrap_or(*d) == want) {
        Some((k, _)) => {
            println!("the studio's HTTPS is off: {want} (its port + 1) is {k}'s; NS_VIDEO_HTTPS_PORT names another");
            0
        }
        None => want,
    }
}

/// The studio's HTTPS address:`--https-port N` (or NS_VIDEO_HTTPS_PORT) on the plain port's host, by default the plain
/// port + 1 (0.0.0.0:8090 -> 0.0.0.0:8091); 0: none
fn https_beside(listen: &str, asked: Option<String>) -> Result<Option<String>, String> {
    let plain: u16 = listen.rsplit_once(':').and_then(|(_, p)| p.parse().ok()).ok_or_else(|| format!("--listen {listen}: host:port"))?;
    let port: u16 = match asked {
        Some(p) => p.trim().parse().map_err(|_| format!("--https-port {p}: a port (0: no HTTPS)"))?,
        None => plain.checked_add(1).unwrap_or(0),
    };
    Ok((port != 0).then(|| nextsycl_serve::tls::beside(listen, port)))
}

/// `nextsycl video stop --web | --all`: the studio (gracefully)
pub fn stop_web(cfg: &Config) {
    match studio_pid(cfg) {
        Some(pid) => {
            let _ = std::process::Command::new("kill").args(["-TERM", &pid.to_string()]).status();
            let t0 = Instant::now();
            while studio_pid(cfg).is_some() && t0.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(200));
            }
            let _ = std::fs::remove_file(studio_files(cfg).0);
            println!("studio: stopped");
        }
        None => println!("studio: not running"),
    }
}

/// `nextsycl video logs --web`: the studio's log, followed
pub fn logs_web(cfg: &Config) -> Result<(), String> {
    let f = studio_files(cfg).2;
    let st = std::process::Command::new("tail").args(["-n", "60", "-f"]).arg(&f).status().map_err(|e| e.to_string())?;
    if st.success() { Ok(()) } else { Err(format!("no log at {}", f.display())) }
}

#[cfg(test)]
mod mount_tests {
    use super::*;

    #[test]
    fn a_folder_registered_after_the_container_was_made_is_uncovered() {
        let needed: std::collections::BTreeSet<PathBuf> =
            ["/m/minimax-h3/vae", "/m/minimax-h3/te-standin", "/d2/qwen3.5-donors", "/var/lib/nextsycl"].iter().map(PathBuf::from).collect();
        let mounted = [PathBuf::from("/m/minimax-h3/vae"), PathBuf::from("/var/lib/nextsycl"), PathBuf::from("/d2")];
        // a folder under a mounted one is seen; the new te-standin folder is not
        assert_eq!(uncovered(&needed, &mounted), vec![PathBuf::from("/m/minimax-h3/te-standin")]);
        // /m/minimax-h3/vae2 is not under /m/minimax-h3/vae (whole components)
        let n2: std::collections::BTreeSet<PathBuf> = [PathBuf::from("/m/minimax-h3/vae2")].into_iter().collect();
        assert_eq!(uncovered(&n2, &mounted).len(), 1);
    }

    #[test]
    fn the_daemons_models_come_from_its_command() {
        let cmd: Vec<String> = ["bash", "-c", "...", "nextsycl", "--socket", "/run/nextsycl/video.sock", "--model", "minimax-h3", "--idle", "120", "--engine",
                                "minimax-h3-q6k", "--engine", "minimax-h3-ref2va", "--gpu", "0"].iter().map(|s| s.to_string()).collect();
        assert_eq!(models_of_cmd(&cmd), vec!["minimax-h3", "minimax-h3-q6k", "minimax-h3-ref2va"]);
    }
}
