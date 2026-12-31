//! The server as a service (sycl-h3's start / stop / logs): `nextsycl start` runs `nextsycl serve` in a container
//! with the GPUs, the models and the control socket's directory mounted; `stop` asks it to end once no request runs.
//!
//! ```text
//!   nextsycl (you) ---- start/stop (podman) ----> [nextsycl]   nextsycl serve: the model on the GPUs
//!        |                                             ^ Unix socket (JSON over HTTP): status, ps, cache, chat
//!        +---------- status/ps/cache/chat -------------+
//!   clients (Open WebUI, ...) ------------ OpenAI API on TCP (NS_HOST:NS_PORT) ------^
//! ```

use std::path::PathBuf;
use std::process::Stdio;
use std::time::{Duration, Instant};

use crate::client;
use nextsycl_models::Config;
use crate::container::{mount, Ce, SERVER, SOCKET_DIR_IN};

fn need_dist(cfg: &Config, file: &str) -> Result<PathBuf, String> {
    let p = cfg.dist.join(file);
    if p.exists() {
        Ok(p)
    } else {
        Err(format!("{}: not built yet (./build.sh)", p.display()))
    }
}

fn socket_ready(cfg: &Config) -> bool {
    std::os::unix::net::UnixStream::connect(cfg.socket()).is_ok()
}

/// `--name value` from the arguments, else the setting, else the default
fn arg(raw: &[String], flag: &str, cfg: &Config, setting: &str, default: &str) -> String {
    raw.iter().position(|a| a == flag).and_then(|i| raw.get(i + 1)).cloned().unwrap_or_else(|| cfg.or(setting, default))
}

/// `nextsycl start [--gpu N ...] [--model PATH] [--port N] [--host H] [--ctx N] [--name ID] [--effort E]
/// [--prompt-cache-mib N] [--no-mtp]`
pub fn start(cfg: &Config, raw: &[String]) -> Result<(), String> {
    run(cfg, raw, false)
}

/// `nextsycl llm serve <id>`: the same server in the foreground - its log on this terminal, ended with Ctrl-C
pub fn serve_foreground(cfg: &Config, raw: &[String]) -> Result<(), String> {
    run(cfg, raw, true)
}

/// A one-of entry's card (`gpus: '0|1'`): the one the front door chose for it (its chat_room, handed over beside the
/// registry), else the first of its cards with the room for it now (its model card's vram_gib, else its files and a
/// tenth), else the one with the most free
fn one_of_gpu(cfg: &Config, m: &serde_json::Value, id: &str) -> usize {
    let cands = nextsycl_serve::home::registry::gpu_list(m["gpus"].as_str().unwrap_or(""));
    if let Some(g) = nextsycl_serve::home::registry::chat_gpu_in(&nextsycl_models::registry::registry(cfg), id).filter(|g| cands.contains(g)) {
        return g;
    }
    let need = m["vram_gib"].as_f64().map_or((nextsycl_models::registry::bytes_of(m) / 10 * 11) >> 20, |g| (g * 1024.0) as u64);
    let pcis = nextsycl_serve::gpustat::find_cards();
    let free = |g: usize| pcis.get(g).map_or(0, |p| {
        let r = nextsycl_serve::gpustat::Card::open(p, None).sample(Duration::from_secs(1)).0;
        r["vram_total_mb"].as_u64().unwrap_or(0).saturating_sub(r["vram_used_mb"].as_u64().unwrap_or(0))
    });
    first_with_room(&cands, &free, need)
}

/// Of `cands` (in order of preference), the first with `need` MiB free, else the one with the most
fn first_with_room(cands: &[usize], free: &dyn Fn(usize) -> u64, need: u64) -> usize {
    let free: Vec<(usize, u64)> = cands.iter().map(|g| (*g, free(*g))).collect();
    free.iter().find(|(_, f)| *f >= need).or_else(|| free.iter().max_by_key(|(g, f)| (*f, std::cmp::Reverse(*g)))).map_or(0, |(g, _)| *g)
}

fn run(cfg: &Config, raw: &[String], foreground: bool) -> Result<(), String> {
    // `nextsycl start <id>`: a registry entry (nextsycl models) - its file, GPUs, contexts, name and settings; the
    // flags given beside it win
    let mut raw: Vec<String> = raw.to_vec();
    let mut entry_env: Vec<(String, String)> = Vec::new();
    let mut entry_paths: Vec<PathBuf> = Vec::new();
    let mut entry_arch = String::new();
    if let Some(id) = raw.first().filter(|a| !a.starts_with("--")).cloned() {
        let m = nextsycl_models::registry::find(cfg, &id)?.ok_or_else(|| format!("no model {id} (nextsycl models list)"))?;
        if m["enabled"] == false {
            return Err(format!("{id} is disabled (nextsycl models enable {id})"));
        }
        // not while its files move to another drive (nextsycl models move)
        crate::drives::not_moving(cfg, &id)?;
        raw.remove(0);
        let get = |k: &str| m.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        for (flag, key) in [("--model", "file"), ("--ctx", "ctx"), ("--name", "id")] {
            if !raw.iter().any(|a| a == flag) {
                raw.extend([flag.to_string(), get(key)]);
            }
        }
        if !raw.iter().any(|a| a == "--gpu") {
            if nextsycl_serve::home::registry::one_of(&m) {
                // one of its cards (`gpus: '0|1'`), the whole model there
                raw.extend(["--gpu".to_string(), one_of_gpu(cfg, &m, &id).to_string()]);
            } else {
                for g in get("gpus").split(',').filter(|g| !g.is_empty()) {
                    raw.extend(["--gpu".to_string(), g.to_string()]);
                }
            }
        }
        if let Some(env) = m.get("env").and_then(|e| e.as_object()) {
            entry_env = env.iter().filter_map(|(k, v)| v.as_str().map(|v| (k.clone(), v.to_string()))).collect();
        }
        entry_paths = nextsycl_models::registry::paths(&m);
        entry_arch = get("arch");
    }
    let raw = &raw[..];
    let ce = Ce::new(cfg)?;
    if ce.running(SERVER) {
        println!("the server is already running");
        return client::status(&["--no-stream".into()]);
    }
    ce.need_image()?;
    need_dist(cfg, "nextsycl")?;
    need_dist(cfg, "libnextsycl-llm.so")?;
    let models = cfg.get("NS_MODELS").ok_or("set NS_MODELS (the host directory with the model files, seen as /models)")?;
    // --gpu 0 --gpu 1, or NS_GPUS="0 1", or every GPU
    let mut gpus: Vec<String> = Vec::new();
    let mut it = raw.iter();
    while let Some(a) = it.next() {
        if a == "--gpu" {
            gpus.push(it.next().ok_or("--gpu N")?.clone());
        }
    }
    if gpus.is_empty() {
        gpus = cfg.or("NS_GPUS", "all").split([' ', ',']).filter(|s| !s.is_empty()).map(String::from).collect();
    }
    ce.remove(SERVER); // a stopped one from before
    let sock_dir = cfg.socket_dir();
    std::fs::create_dir_all(&sock_dir).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(cfg.socket());

    let mut args: Vec<String> = vec!["run".into(), if foreground { "--rm".into() } else { "-d".into() }, "--name".into(), SERVER.into(),
                                     "--network".into(), "host".into()];
    // a stop waits for the request running to finish (a long answer: minutes)
    args.extend(["--stop-timeout".into(), "300".into()]);
    args.extend(ce.user_args());
    args.extend(ce.gpu_args());
    args.extend(mount(&cfg.dist, "/app", true));
    args.extend(mount(&PathBuf::from(&models), "/models", true));
    // a registry entry's files, at their own paths (its directory, read-only)
    let mut seen = std::collections::BTreeSet::new();
    for p in &entry_paths {
        let d = if p.is_dir() { p.clone() } else { p.parent().map(PathBuf::from).unwrap_or_default() };
        if !d.as_os_str().is_empty() && seen.insert(d.clone()) {
            args.extend(mount(&d, &d.to_string_lossy(), true));
        }
    }
    // NS_MOUNTS="host:inside,...": more read-only directories (another model folder, a draft layer, a profile)
    for m in cfg.get("NS_MOUNTS").unwrap_or_default().split(',').filter(|m| !m.trim().is_empty()) {
        let (host, inside) = m.trim().split_once(':').ok_or_else(|| format!("NS_MOUNTS: {m:?} is not host:inside"))?;
        args.extend(mount(&PathBuf::from(host), inside, true));
    }
    args.extend(mount(&sock_dir, SOCKET_DIR_IN, false));
    // the prompt cache's disk tier (NS_CACHE_DIR, default ~/.cache/nextsycl/prompts; NS_CACHE_DISK_GIB, default 32,
    // 0 = none): checkpoints pushed out of memory - a 256K prompt's is ~3.5 GiB
    let disk_gib = cfg.or("NS_CACHE_DISK_GIB", "32");
    let cache_dir = (disk_gib.trim() != "0").then(|| {
        PathBuf::from(cfg.get("NS_CACHE_DIR").unwrap_or_else(|| format!("{}/.cache/nextsycl/prompts", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()))))
    });
    if let Some(d) = &cache_dir {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
        args.extend(mount(d, "/cache", false));
        // the expert profile beside the checkpoints: decode's requests, the next load's VRAM fill order - a model's own
        // (one file for all of them mixed every model's layer / expert numbers into each one's fill order); a model
        // without one starts from the profile its port measured (reference/<arch>/expert-profile-<id>.txt beside the
        // model cards), else from the shared file it used before
        let name: String = arg(raw, "--name", cfg, "NS_NAME", "model").chars().map(|c| if c.is_ascii_alphanumeric() || "-._".contains(c) { c } else { '_' }).collect();
        let own = format!("expert-profile-{name}.txt");
        if !d.join(&own).exists() {
            let reference = nextsycl_models::catalog::cards_dir(cfg).join("../reference");
            if let Some(seed) = profile_seed(&reference, &own, &d.join("expert-profile.txt")) {
                match std::fs::copy(&seed, d.join(&own)) {
                    Ok(_) => eprintln!("[expert profile for {name}: started from {}]", seed.display()),
                    Err(e) => eprintln!("[expert profile for {name}: copying {} failed: {e}]", seed.display()),
                }
            }
        }
        args.extend(["-e".into(), format!("NS_EXPERT_PROFILE=/cache/{own}")]);
        // the dense weights the deepseek41 engine requantizes to q4_K (NS_DS41_DENSE_Q4K), kept between loads
        args.extend(["-e".into(), "NS_DS41_Q4K_CACHE=/cache/q4k".into()]);
    }
    // the kernel library is the binary's own (embedded; else /app/libnextsycl-llm.so beside it)
    args.extend(["-e".into(), "ONEAPI_DEVICE_SELECTOR=level_zero:*".into()]);
    // engine settings the server reads from its environment (NS_KV=q8: the latent cache in q8; NS_SILO=0: no silos)
    for k in ["NS_KV", "NS_PREFILL_CHUNK", "NS_PIPE_TRACE", "NS_VRAM_GUARD_GIB", "NS_SILO"] {
        if let Some(v) = cfg.get(k) {
            args.extend(["-e".into(), format!("{k}={v}")]);
        }
    }
    // the qwen4exp and deepseek2 engines' (draft layer, expert profile, control vector, chunk, the CPU's share ...)
    for (k, v) in cfg.with_prefix("NS_QW_").into_iter().chain(cfg.with_prefix("NS_DS2_")) {
        if !entry_env.iter().any(|(e, _)| *e == k) {
            args.extend(["-e".into(), format!("{k}={v}")]);
        }
    }
    // a registry entry's own settings
    for (k, v) in &entry_env {
        args.extend(["-e".into(), format!("{k}={v}")]);
    }
    // the --opt-NAMEs, checked against the entry's engine (by its architecture) and passed as the variables they set
    if !crate::engine_opts().is_empty() {
        let kinds = crate::engines();
        let k = kinds.iter().find(|k| k.archs.contains(&entry_arch.as_str()))
            .ok_or_else(|| format!("--opt-...: which engine takes them? (no registry entry, or its arch {entry_arch:?} has none here)"))?;
        for (var, v) in crate::opt_env(&crate::llm_options(k), nextsycl_core::At::Load, k.name)? {
            args.extend(["-e".into(), format!("{var}={v}")]);
        }
    }
    args.extend([ce.image.clone(), "bash".into(), "-c".into(),
                 "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec /app/nextsycl llm serve \"$@\"".into(), "nextsycl".into()]);
    args.push(arg(raw, "--model", cfg, "NS_MODEL", "/models/glm53-iq2/GLM-5.3-Flash-Uncensored-IQ2-imatrix-MTP-ds4.gguf"));
    args.extend(["--gpu".into(), gpus.join(",")]);
    for (flag, setting, default) in [("--host", "NS_HOST", "127.0.0.1"), ("--port", "NS_PORT", "8085"), ("--ctx", "NS_CTX", "65536"),
                                     ("--name", "NS_NAME", "glm-5.3-flash-uncensored"), ("--effort", "NS_EFFORT", "low"),
                                     ("--prompt-cache-mib", "NS_PROMPT_CACHE_MIB", "4096"), ("--keep-requests", "NS_KEEP_REQUESTS", "100"),
                                     ("--parallel", "NS_PARALLEL", "2")] {
        // the model's registry entry may set its own default effort (a card's NS_EFFORT: a thinking model Open WebUI
        // asks without one); the command line still wins
        let own = (setting == "NS_EFFORT" && !raw.iter().any(|a| a == flag)).then(|| entry_env.iter().find(|(k, _)| k == setting).map(|(_, v)| v.clone())).flatten();
        args.extend([flag.into(), own.unwrap_or_else(|| arg(raw, flag, cfg, setting, default))]);
    }
    if raw.iter().any(|a| a == "--no-mtp") || cfg.get("NS_NO_MTP").is_some_and(|v| v == "1") {
        args.push("--no-mtp".into());
    }
    if let Some(m) = cfg.get("NS_MAX_TOKENS") {
        args.extend(["--max-tokens".into(), m]);
    }
    if let Some(c) = cfg.get("NS_CORS") {
        args.extend(["--cors".into(), c]);
    }
    if cache_dir.is_some() {
        args.extend(["--cache-dir".into(), "/cache".into(), "--cache-disk-gib".into(), disk_gib, "--cache-ttl-hours".into(), cfg.or("NS_CACHE_TTL_HOURS", "24")]);
    }
    args.extend(["--socket".into(), format!("{SOCKET_DIR_IN}/nextsycl.sock")]);
    if foreground {
        let st = ce.cmd().args(&args).status().map_err(|e| e.to_string())?;
        return if st.success() { Ok(()) } else { Err(format!("the server ended ({st})")) };
    }
    let st = ce.cmd().args(&args).stdout(Stdio::null()).status().map_err(|e| e.to_string())?;
    if !st.success() {
        return Err(format!("{} run failed", ce.bin));
    }
    // the model loads before the socket answers (~20 s for the IQ2 file on two cards)
    let t0 = Instant::now();
    while !socket_ready(cfg) {
        if !ce.running(SERVER) {
            return Err("the server ended while loading (nextsycl logs)".into());
        }
        if t0.elapsed() > Duration::from_secs(600) {
            return Err("the server did not come up in 600 s (nextsycl logs)".into());
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    client::status(&["--no-stream".into()])
}

/// `nextsycl stop`: the server ends once no request runs (never inside a GPU kernel); SIGTERM after 300 s means the
/// same to it.
pub fn stop(cfg: &Config) -> Result<(), String> {
    let ce = Ce::new(cfg)?;
    if !ce.running(SERVER) {
        ce.remove(SERVER);
        println!("server: not running");
        return Ok(());
    }
    let _ = client::post("/internal_api/server/shutdown", None);
    let t0 = Instant::now();
    while ce.running(SERVER) && t0.elapsed() < Duration::from_secs(300) {
        std::thread::sleep(Duration::from_millis(500));
    }
    if ce.running(SERVER) {
        ce.stop(SERVER, 300);
    }
    ce.remove(SERVER);
    println!("server: stopped");
    Ok(())
}

/// `nextsycl logs [--no-follow]`
pub fn logs(cfg: &Config, raw: &[String]) -> Result<(), String> {
    let ce = Ce::new(cfg)?;
    let mut a = vec!["logs".to_string()];
    if !raw.iter().any(|x| x == "--no-follow") {
        a.push("-f".into());
    }
    a.push(SERVER.into());
    let st = ce.cmd().args(&a).status().map_err(|e| e.to_string())?;
    if st.success() {
        Ok(())
    } else {
        Err(format!("no log for {SERVER} (is it running?)"))
    }
}

/// The file a model's expert profile (`own`, a file name) starts from when the model has none: the one its port measured
/// (`reference/<arch>/<own>`: the model's own layer and expert numbers), else `shared` (other models' numbers mixed in: a
/// new model's experts placed by them ran Ling-3.3 at half its tg), else none
fn profile_seed(reference: &std::path::Path, own: &str, shared: &std::path::Path) -> Option<PathBuf> {
    let mut measured: Vec<PathBuf> = std::fs::read_dir(reference).into_iter().flatten().flatten().map(|e| e.path().join(own)).filter(|p| p.is_file()).collect();
    measured.sort();
    measured.into_iter().next().or_else(|| shared.is_file().then(|| shared.to_path_buf()))
}

#[cfg(test)]
mod tests {
    use super::{first_with_room, profile_seed};

    #[test]
    fn a_new_models_expert_profile_starts_from_its_ports_then_the_shared_one() {
        let root = std::env::temp_dir().join(format!("ns-profile-seed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (reference, cache) = (root.join("reference"), root.join("cache"));
        for d in [reference.join("ling3"), reference.join("minimaxm3"), cache.clone()] {
            std::fs::create_dir_all(d).unwrap();
        }
        let own = "expert-profile-ling-3.3-x.txt";
        let shared = cache.join("expert-profile.txt");
        assert_eq!(profile_seed(&reference, own, &shared), None, "nothing to start from");
        std::fs::write(&shared, "0 1 1.0\n").unwrap();
        assert_eq!(profile_seed(&reference, own, &shared), Some(shared.clone()), "no measured one: the shared file");
        std::fs::write(reference.join("minimaxm3").join("expert-profile-other.txt"), "0 2 1.0\n").unwrap();
        assert_eq!(profile_seed(&reference, own, &shared), Some(shared.clone()), "another model's measured profile is not this one's");
        std::fs::write(reference.join("ling3").join(own), "0 3 1.0\n").unwrap();
        assert_eq!(profile_seed(&reference, own, &shared), Some(reference.join("ling3").join(own)), "the port's measured profile first");
        assert_eq!(profile_seed(&root.join("missing"), own, &shared), Some(shared.clone()), "no reference folder (a release): the shared file");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_one_of_model_takes_the_first_card_with_room_else_the_freest() {
        let free = |g: usize| [20_000u64, 30_000][g];
        assert_eq!(first_with_room(&[0, 1], &free, 18_000), 0, "both fit: the first listed");
        assert_eq!(first_with_room(&[0, 1], &free, 25_000), 1, "only the second fits");
        assert_eq!(first_with_room(&[1, 0], &free, 18_000), 1, "the order is the preference");
        assert_eq!(first_with_room(&[0, 1], &free, 40_000), 1, "neither fits: the freest");
    }
}
