//! The directives (CONTRIBUTING.md's rules), checked on every `cargo test`, each by the tests named here:
//!
//! 1. Every language model caches prompts: `every_llm_template_keeps_a_cacheable_prefix` (each engine's chat template
//!    has a user-turn marker the server checkpoints at, and a later turn's prompt begins with the earlier one's up to
//!    its last user turn) and `every_llm_engine_saves_checkpoints` (each served engine's save / restore / read); a
//!    language model inside another kind's engine too: `the_layered_caption_is_cached_and_gives_the_card_back` (the
//!    Qwen-Image-Layered caption: the same picture is not captioned twice, and the transformer it moves off comes back).
//! 2. SYCL is the only GPU runtime: `sycl_is_the_only_gpu_runtime` (no crate that brings another anywhere in
//!    Cargo.lock) and `own_kernels_include_no_other_runtime` (kernels/ns, kernels/<kind>/<arch>); `./build.sh test`
//!    checks the libraries link against no other runtime.
//! 3. Third-party crates bring no other GPU runtime: `sycl_is_the_only_gpu_runtime`.
//! 4. The architecture: `layers_depend_only_downward` (the foundation on the foundation, a contract on the
//!    foundation, an engine on the foundation and its own kind's contract, the glue never on an engine).
//! 5. Exact before fast: a review rule (the pull request's parity check and measurements), not a test.
//! 6. Tuning in silos: `silos_are_their_engines_own` (a silo is opened by its engine, included by nothing outside
//!    its arch, and gates its ops with `_supported` checks), `silo_variants_are_deltas_off_their_silo` (a variant for
//!    other cards has a manifest that reads and only ops its silo has), `variant_settings_are_options_their_engine_takes`
//!    (a variant's `settings` are its engine's load options, values their shapes take, no memory size),
//!    `variants_of_one_silo_never_match_the_same_card`, `every_silo_variant_has_a_gate_baseline_on_a_card_it_matches`
//!    and `engines_plan_from_the_device_not_a_cards_name_or_size` (no GPU name, no card size as a number, but a short list).
//! 7. A front-door method is its handler: `home::api_files_tests` (the client and the document agree with the table).
//! 8. One backplane: `every_model_method_takes_the_backplanes_fields`, `the_page_has_no_start_or_stop`,
//!    `room_passes_over_pins_and_holds`, `the_door_schedules_through_the_crate_and_the_crate_stands_alone` (and the
//!    behaviour in glue/serve/tests/backplane.rs and crates/scheduler/tests).
//! 9. Every model's runs are recorded: `every_models_runs_are_recorded` (every kind's completion path hands its run to
//!    the recorder - the door's finish_request with the answer, the chat server's log, the studio's clips -, one
//!    statistics.db in WAL mode with the last 100 runs a model, system.stats in the table and the document, the page's
//!    graph icon only for a model with runs, the privacy test present) and glue/serve home::stats's own tests (pruning,
//!    old rows, nothing identifiable stored).
//!
//! And the KV caches have one quantization switch (docs/kv-quant.md): `the_kv_quant_switch_is_one_and_off_is_exact` (the
//! user's directive of 2026-12-20: TurboQuant caches by default where the gate passes - `NS_KV_QUANT` read only through
//! `crates/kvquant`, `off` exact over any engine default, each engine that adopts it declares the option and records its
//! gate and its exactness with `off` in its port notes).
//!
//! And every environment variable the code reads has a row in docs/environment.md:
//! `every_environment_variable_is_documented`.
//!
//! And every HTTP route follows the user's API standard (docs/api-standard.md): `every_route_follows_the_api_standard`
//! (public /rpc, OpenAI's served paths, /openapi.yml, /health, /cert.pem, pages; the rest under /internal_api/; the
//! deprecated file links by name until their removal step) and `the_route_scan_reads_each_shape`.
//!
//! And a model that decomposes pictures into layers says so in its card: `a_model_that_decomposes_declares_layers_and_resolution`.
//!
//! And every model card has a summary of two sentences (model-cards/README.md), shown on the front door's page:
//! `every_model_card_has_a_two_sentence_summary` (and `the_sentence_count_reads_versions_and_abbreviations`).
//!
//! And no runtime path runs PyTorch (the user's directive of 2026-12-23: every command, engine and front-door job is Rust +
//! SYCL; Python - torch included - lives only in reference/'s check scripts): `no_runtime_path_runs_python` (no Rust outside
//! reference/ launches python or an enroll.py, sets a PYTHONPATH, or reads an NS_*_TORCH / NS_*_PYTHON setting) and
//! `the_python_scan_reads_each_shape`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

/// Every workspace crate: its directory (relative to the root) and its package name
fn crates() -> BTreeMap<String, String> {
    let root = root();
    let ws = std::fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let members = ws.split("members = [").nth(1).unwrap().split(']').next().unwrap();
    let mut out = BTreeMap::new();
    for dir in members.split(',').map(|m| m.trim().trim_matches('"')).filter(|m| !m.is_empty()) {
        let toml = std::fs::read_to_string(root.join(dir).join("Cargo.toml")).unwrap();
        let name = toml.lines().find_map(|l| l.strip_prefix("name = \"")).unwrap().trim_end_matches('"').to_string();
        out.insert(name, dir.to_string());
    }
    out
}

/// A crate's dependencies' names (the [dependencies] table)
fn deps(dir: &str) -> Vec<String> {
    let toml = std::fs::read_to_string(root().join(dir).join("Cargo.toml")).unwrap();
    let mut on = false;
    let mut out = Vec::new();
    for l in toml.lines() {
        let l = l.trim();
        if l.starts_with('[') {
            on = l == "[dependencies]";
            continue;
        }
        if on && !l.is_empty() && !l.starts_with('#') {
            out.push(l.split(['=', '.', ' ']).next().unwrap().to_string());
        }
    }
    out
}

/// The layer of a crate directory: ("foundation" | "contract" | "engine" | "glue" | "program", its kind)
fn layer(dir: &str) -> (&'static str, String) {
    let mut parts = dir.split('/');
    let (top, sub) = (parts.next().unwrap(), parts.next().unwrap_or(""));
    match top {
        "crates" => ("foundation", String::new()),
        "glue" => ("glue", String::new()),
        "cli" => ("program", String::new()),
        kind if sub == "contract" => ("contract", kind.to_string()),
        kind => ("engine", kind.to_string()),
    }
}

#[test]
fn layers_depend_only_downward() {
    let crates = crates();
    let mut bad = Vec::new();
    for (name, dir) in &crates {
        let (l, kind) = layer(dir);
        for d in deps(dir) {
            let Some(ddir) = crates.get(&d) else { continue }; // a third-party crate (rule 3 checks those)
            let (dl, dkind) = layer(ddir);
            let ok = match l {
                "foundation" => dl == "foundation",
                "contract" => dl == "foundation",
                "engine" => dl == "foundation" || (dl == "contract" && dkind == kind),
                "glue" => dl == "foundation" || dl == "contract",
                _ => true,
            };
            if !ok {
                bad.push(format!("{name} ({l}{}) depends on {d} ({dl}{})", if kind.is_empty() { String::new() } else { format!(" {kind}") },
                                 if dkind.is_empty() { String::new() } else { format!(" {dkind}") }));
            }
        }
    }
    assert!(bad.is_empty(), "layering broken (CONTRIBUTING.md):\n  {}", bad.join("\n  "));
}

#[test]
fn sycl_is_the_only_gpu_runtime() {
    const OTHERS: &[&str] = &["wgpu", "vulkano", "ash", "cudarc", "cust", "cuda-sys", "opencl3", "ocl", "cl-sys", "metal", "candle-core", "tch",
                              "torch-sys", "ort", "onnxruntime", "burn", "burn-wgpu", "burn-cuda", "hip-sys", "rocm", "vulkanalia", "naga"];
    let lock = std::fs::read_to_string(root().join("Cargo.lock")).unwrap();
    let found: Vec<&str> = lock.lines().filter_map(|l| l.strip_prefix("name = \"")).map(|n| n.trim_end_matches('"'))
        .filter(|n| OTHERS.contains(n)).collect();
    assert!(found.is_empty(), "crates that bring another GPU runtime (only SYCL is allowed: CONTRIBUTING.md): {found:?}");
}

#[test]
fn own_kernels_include_no_other_runtime() {
    const OTHERS: &[&str] = &["cuda", "vulkan", "CL/", "hip/", "Metal/", "level_zero/"];
    let k = root().join("kernels");
    let mut dirs = vec![k.join("ns")];
    for kind in ["llm", "image", "video", "audio", "model3d"] {
        if let Ok(rd) = std::fs::read_dir(k.join(kind)) {
            dirs.extend(rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()));
        }
    }
    let mut bad = Vec::new();
    for d in dirs {
        for f in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = f.path();
            if !matches!(p.extension().and_then(|e| e.to_str()), Some("cpp" | "hpp" | "h")) {
                continue;
            }
            for (n, line) in std::fs::read_to_string(&p).unwrap_or_default().lines().enumerate() {
                let l = line.trim_start();
                if let Some(inc) = l.strip_prefix("#include") {
                    let inc = inc.trim().trim_start_matches(['<', '"']);
                    if OTHERS.iter().any(|o| inc.starts_with(o)) {
                        bad.push(format!("{}:{}: {}", p.display(), n + 1, line.trim()));
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "another runtime's headers in the project's kernels (SYCL only: CONTRIBUTING.md):\n  {}", bad.join("\n  "));
}

/// Every environment variable the code reads, each with the first place it is read (file:line): `env::var("X")`,
/// `getenv("X")`, `option_env!("X")`, the settings file's `cfg.get("X")` / `cfg.or("X", ..)` / `with_prefix(..)`,
/// an engine's `setting("X")` and its option table's `env: "X"`, the settings page's `st("X", ..)`, the helpers that
/// wrap those (`port`, `peak`, `env_on`, `env_flag`, `lanes_env`, `cfg, "X"`, `("--flag", "X", ..)`), and the build
/// scripts' `${X:-default}`. Over *.rs, *.cpp, *.hpp, *.h and *.sh, kernels/strata included; target/ (build output),
/// dist/ (the built program) and node_modules/ are not sources. reference/ is ours (the parity tools) and is scanned.
fn env_reads() -> BTreeMap<String, String> {
    const CALLS: &[&str] = &["env::var(", "env::var_os(", "getenv(", "option_env!(", ".get(", ".or(", ".setting(", "with_prefix(",
                             "env_on(", "env_flag(", "lanes_env(", "port(", "peak(", "st(", "env:", "cfg,"];
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let name_at = |s: &str| -> String { s.chars().take_while(|&c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_').collect() };
    let root = root();
    let mut out = BTreeMap::new();
    let mut stack = vec![root.clone()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            let file = e.file_name().to_string_lossy().to_string();
            if p.is_dir() {
                if !matches!(file.as_str(), "target" | "dist" | "node_modules") && !file.starts_with('.') {
                    stack.push(p);
                }
                continue;
            }
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            if !matches!(ext, "rs" | "cpp" | "hpp" | "h" | "sh") {
                continue;
            }
            let rel = p.strip_prefix(&root).unwrap_or(&p).display().to_string();
            for (n, line) in std::fs::read_to_string(&p).unwrap_or_default().lines().enumerate() {
                let mut found = Vec::new();
                if ext == "sh" {
                    for (i, _) in line.match_indices("${") {
                        let name = name_at(&line[i + 2..]);
                        // not ${1:-all}: an argument
                        if name.starts_with(|c: char| c.is_ascii_uppercase()) && line[i + 2 + name.len()..].starts_with([':', '-', '+', '=']) {
                            found.push(name);
                        }
                    }
                } else {
                    for (i, _) in line.match_indices('"') {
                        let name = name_at(&line[i + 1..]);
                        if name.len() < 2 || !name.starts_with(|c: char| c.is_ascii_uppercase()) || !line[i + 1 + name.len()..].starts_with('"') {
                            continue;
                        }
                        let before = line[..i].trim_end();
                        let call = CALLS.iter().any(|&c| {
                            before.strip_suffix(c).is_some_and(|b| c.starts_with(['.', ':']) || !b.ends_with(ident))
                        });
                        // ("--flag", "X", default): a flag and the setting it falls back to
                        let flag = before.strip_suffix(',').map(str::trim_end).and_then(|b| b.strip_suffix('"'))
                            .and_then(|b| b.rfind('"').map(|q| &b[q + 1..])).is_some_and(|f| f.starts_with("--"));
                        if call || flag {
                            found.push(name);
                        }
                    }
                }
                for name in found {
                    out.entry(name).or_insert_with(|| format!("{rel}:{}", n + 1));
                }
            }
        }
    }
    out
}

#[test]
fn every_environment_variable_is_documented() {
    let doc = std::fs::read_to_string(root().join("docs/environment.md")).unwrap();
    // the doc's words: a variable is documented when its name is one (NS_QW_ matches the pattern row `NS_QW_*`)
    let words: std::collections::BTreeSet<&str> = doc.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).filter(|w| !w.is_empty()).collect();
    let reads = env_reads();
    assert!(reads.len() > 100, "the scan found only {} variables: is the pattern list broken?", reads.len());
    let missing: Vec<String> = reads.iter().filter(|(name, _)| !words.contains(name.as_str())).map(|(name, at)| format!("{name} ({at})")).collect();
    assert!(missing.is_empty(), "environment variables read but not in docs/environment.md (a row each: CONTRIBUTING.md):\n  {}", missing.join("\n  "));
}

/// Every language engine's registry entry (the program's own list: `engines()` in main.rs)
fn llm_kinds() -> Vec<nextsycl_llm::EngineKind> {
    vec![nextsycl_llm_glm5next::kind(), nextsycl_llm_qwen4exp::kind(), nextsycl_llm_qwen4::kind(), nextsycl_llm_qwen35::kind(), nextsycl_llm_deepseek2::kind(),
         nextsycl_llm_deepseek4::kind(), nextsycl_llm_deepseek4::kind_0731(), nextsycl_llm_deepseek41::kind(), nextsycl_llm_deepseek41::kind_1214(), nextsycl_llm_museglimmer::kind(), nextsycl_llm_museglimmer::kind_15(), nextsycl_llm_inkling2::kind(), nextsycl_llm_nemotronh::kind(), nextsycl_llm_nemochonk::kind(), nextsycl_llm_minimaxm3::kind(), nextsycl_llm_ling3::kind(), nextsycl_llm_mistrallarge4::kind(), nextsycl_llm_ricursive::kind(), nextsycl_llm_llama::kind(), nextsycl_llm_example::kind()]
}

/// The engines under llm/ (each but the contract)
fn llm_arch_dirs() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(root().join("llm")).unwrap().flatten().filter(|e| e.path().join("Cargo.toml").exists())
        .map(|e| e.file_name().to_string_lossy().to_string()).filter(|n| n != "contract").collect();
    v.sort();
    v
}

#[test]
fn every_llm_template_keeps_a_cacheable_prefix() {
    use nextsycl_tok::{Effort, Message, USER_TURNS};
    let main = std::fs::read_to_string(root().join("cli/nextsycl/src/main.rs")).unwrap();
    for arch in llm_arch_dirs() {
        let krate = format!("nextsycl_llm_{arch}::kind()");
        assert!(main.contains(&krate), "llm/{arch} is not in main.rs's engines()");
        assert!(std::fs::read_to_string(root().join(file!()).canonicalize().unwrap_or_else(|_| root().join("cli/nextsycl/tests/architecture.rs")))
                    .unwrap().contains(&krate), "llm/{arch} is not in this test's llm_kinds()");
    }
    let tool = r#"{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}"#.to_string();
    let m = |role, content| Message { role, content, ..Default::default() };
    let answer = |content| Message { role: "assistant", content, reasoning: Some("Let me think about it."), ..Default::default() };
    let sys = m("system", "You are a careful assistant. Keep answers short.");
    let turns: [Vec<Message>; 3] = [
        vec![m("system", sys.content), m("user", "What is a nebula?")],
        vec![m("system", sys.content), m("user", "What is a nebula?"), answer("A cloud of gas and dust."), m("user", "And a pulsar?")],
        vec![m("system", sys.content), m("user", "What is a nebula?"), answer("A cloud of gas and dust."), m("user", "And a pulsar?"),
             answer("A spinning neutron star."), m("user", "Thanks.")],
    ];
    // where the server checkpoints a prompt for the next turn: the start of its last user turn
    let last_user = |p: &str| USER_TURNS.iter().filter_map(|u| p.rfind(u)).max();
    let mut bad = Vec::new();
    for k in llm_kinds() {
        for effort in [Effort::Low, Effort::Medium, Effort::High, Effort::Max] {
            for tools in [vec![], vec![tool.clone()]] {
                let p: Vec<String> = turns.iter().map(|t| (k.chat)(t, effort, &tools)).collect();
                let tag = format!("{} ({effort:?}{})", k.name, if tools.is_empty() { "" } else { ", tools" });
                let mut prev = 0;
                for i in 0..2 {
                    let Some(at) = last_user(&p[i]) else {
                        bad.push(format!("{tag}: turn {} has no user-turn marker the server knows (nextsycl_tok::USER_TURNS)", i + 1));
                        break;
                    };
                    if !p[i + 1].starts_with(&p[i][..at]) {
                        let same = p[i].bytes().zip(p[i + 1].bytes()).take_while(|(a, b)| a == b).count();
                        bad.push(format!("{tag}: turn {} does not begin with turn {}'s prompt up to its last user turn (they part at byte {same} of {at}: {:?} / {:?})",
                                         i + 2, i + 1, &p[i][same..(same + 40).min(p[i].len())], &p[i + 1][same..(same + 40).min(p[i + 1].len())]));
                    }
                    if at <= prev || !p[i][..at].contains(sys.content) {
                        bad.push(format!("{tag}: turn {}'s checkpoint ({at}) does not move past the system prompt and the turns before", i + 1));
                    }
                    prev = at;
                }
            }
        }
    }
    assert!(bad.is_empty(), "prompt caching broken (rule 1, CONTRIBUTING.md):\n  {}", bad.join("\n  "));
}

#[test]
fn every_llm_engine_saves_checkpoints() {
    let mut bad = Vec::new();
    for arch in llm_arch_dirs().into_iter().filter(|a| a != "example") {
        let lib = std::fs::read_to_string(root().join(format!("llm/{arch}/src/lib.rs"))).unwrap();
        for f in ["fn cache_fingerprint(", "fn save(", "fn restore(", "fn read_checkpoint("] {
            let Some(at) = lib.find(f) else {
                bad.push(format!("llm/{arch}: no {f}..)"));
                continue;
            };
            let body = &lib[at..];
            let body = &body[..body[1..].find("\n    fn ").map_or(body.len(), |e| e + 1)];
            // a refusal: the body is an error outright (an error under a condition - a verify pass open - is fine)
            let first = body.split_once('{').map_or("", |b| b.1).trim_start();
            if ["Err(", "Ok(Err", "unimplemented!", "todo!", "panic!"].iter().any(|r| first.starts_with(r)) || body.contains("not supported") {
                bad.push(format!("llm/{arch}: {f}..) refuses: {}", body.lines().take(4).collect::<Vec<_>>().join(" ")));
            }
        }
    }
    assert!(bad.is_empty(), "engines without prompt-cache checkpoints (rule 1, CONTRIBUTING.md):\n  {}", bad.join("\n  "));
}

#[test]
fn silos_are_their_engines_own() {
    let root = root();
    let mut bad = Vec::new();
    let mut silos = Vec::new();
    for kind in ["llm", "image", "video", "audio", "model3d"] {
        for e in std::fs::read_dir(root.join("kernels").join(kind)).into_iter().flatten().flatten() {
            if e.path().join("silo").is_dir() {
                silos.push((kind, e.file_name().to_string_lossy().to_string()));
            }
        }
    }
    assert!(!silos.is_empty(), "no silos found: is the scan broken?");
    // every C / C++ file of the kernels: (its path relative to the root, its text)
    let mut files = Vec::new();
    let mut stack = vec![root.join("kernels")];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if matches!(p.extension().and_then(|x| x.to_str()), Some("cpp" | "hpp" | "h")) {
                files.push((p.strip_prefix(&root).unwrap().display().to_string(), std::fs::read_to_string(&p).unwrap_or_default()));
            }
        }
    }
    for (kind, arch) in &silos {
        // its engine opens it (nextsycl_core::silo, or silo_for a GPU's variant), so it runs without it on the shared kernels.
        // An engine may keep a second silo for another file format of its model: an engine without a crate of the silo's name is
        // the crate of the kind that names it (`..SILO: &str = "NAME"`)
        let texts = |src: &Path| -> Vec<String> { std::fs::read_dir(src).into_iter().flatten().flatten().map(|f| std::fs::read_to_string(f.path()).unwrap_or_default()).collect() };
        let named = format!("SILO: &str = \"{arch}\"");
        let engine = Some(root.join(kind).join(arch).join("src")).filter(|p| p.is_dir()).or_else(|| {
            std::fs::read_dir(root.join(kind)).into_iter().flatten().flatten().map(|e| e.path().join("src")).find(|p| texts(p).iter().any(|t| t.contains(&named)))
        });
        let opens = engine.is_some_and(|src| texts(&src).iter().any(|t| t.contains("nextsycl_core::silo(") || t.contains("nextsycl_core::silo_for(")));
        if !opens {
            bad.push(format!("{kind}/{arch}: kernels/{kind}/{arch}/silo exists but no engine opens it (nextsycl_core::silo in {kind}/{arch}/src, or in the crate whose source has {named})"));
        }
        // nothing outside its arch includes it
        let own = format!("kernels/{kind}/{arch}/");
        for (path, text) in &files {
            if !path.starts_with(&own) && text.lines().any(|l| l.trim_start().starts_with("#include") && l.contains(&format!("{arch}/silo/"))) {
                bad.push(format!("{path} includes {arch}'s silo (a silo is its engine's own)"));
            }
        }
        // its header gates its ops
        let gated = files.iter().any(|(p, t)| p.starts_with(&format!("{own}silo/")) && p.ends_with(".h") && t.contains("_supported("));
        if !gated {
            bad.push(format!("kernels/{kind}/{arch}/silo: no `_supported` check in its header"));
        }
    }
    assert!(bad.is_empty(), "silos broken (rule 6, CONTRIBUTING.md):\n  {}", bad.join("\n  "));
}

/// Rule 8: every method named in RUNS_MODEL declares the two fields in its request struct
#[test]
fn every_model_method_takes_the_backplanes_fields() {
    let src = std::fs::read_to_string(root().join("glue/serve/src/home/backplane.rs")).unwrap();
    let list = src.split("RUNS_MODEL: &[&str] = &[").nth(1).unwrap().split("];").next().unwrap();
    let names: Vec<&str> = list.split('"').skip(1).step_by(2).collect();
    assert!(names.len() >= 15 && names.contains(&"video.generate") && names.contains(&"llm.chat"), "{names:?}");
    let methods = std::fs::read_to_string(root().join("glue/serve/src/home/methods.rs")).unwrap();
    for name in names {
        let st: String = name.split(['.', '_']).map(|w| { let mut c = w.chars(); c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect()) }).collect::<String>() + "Req";
        let body = methods.split(&format!("pub struct {st} {{")).nth(1).unwrap_or_else(|| panic!("{name}: no struct {st}")).split("\n}").next().unwrap();
        for f in ["pub rsvp_s:", "pub max_willing_to_wait_s:"] {
            assert!(body.contains(f), "{name} ({st}) does not declare {f}");
        }
    }
}

/// Rule 8: requests load and idle unloads; the page offers no start or load, and its only stop is a force unload of an
/// idle model (system.unload with force_when_idle: true, refused while the model works); the other RPCs stay, for tools
#[test]
fn the_page_has_no_start_or_stop() {
    let src = root().join("wfe/home/src");
    let page = std::fs::read_to_string(src.join("components/App.tsx")).unwrap();
    for b in ["btn(\"load\"", "btn(\"unload\"", "\"start\"", "\"stop\""] {
        assert!(!page.contains(b), "the page has {b}");
    }
    // every source of the page but the generated client (which lists every method)
    let mut files = Vec::new();
    let mut dirs = vec![src.clone()];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n != "gen") {
                    dirs.push(p);
                }
            } else if p.extension().is_some_and(|x| x == "ts" || x == "tsx") {
                files.push(p);
            }
        }
    }
    let mut unloads = 0;
    for f in &files {
        let text = std::fs::read_to_string(f).unwrap();
        for b in ["act(\"load\"", "act(\"unload\"", "do: \"load\"", "do: \"unload\"", "\"system.load\""] {
            assert!(!text.contains(b), "{}: the page starts or stops with {b}", f.display());
        }
        for l in text.lines().filter(|l| l.contains("\"system.unload\"")) {
            assert!(l.contains("force_when_idle: true"), "{}: system.unload without force_when_idle: true (the page unloads only an idle model): {l}", f.display());
            unloads += 1;
        }
    }
    assert!(unloads >= 1 && page.contains("\"system.unload\"]({ model, force_when_idle: true"), "the page's × is system.unload with force_when_idle");
}

/// The backplane's main page (wfe/home) shows the box: status, API, config. No model's functionality lives there - a
/// model's own features (describe, generate, speak ...) belong on its sub page (/open/<id>/). User directive 2026-12-09.
#[test]
fn the_main_page_has_no_model_functionality() {
    let src = root().join("wfe/home/src");
    let mut dirs = vec![src];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n != "gen") {
                    dirs.push(p);
                }
                continue;
            }
            if !p.extension().is_some_and(|x| x == "ts" || x == "tsx") {
                continue;
            }
            let text = std::fs::read_to_string(&p).unwrap();
            for kind in ["llm", "image", "audio", "video", "model3d", "chat"] {
                let call = format!("[\"{kind}.");
                assert!(!text.contains(&call), "{}: the main page calls a model method ({call}...): put it on the model's sub page", p.display());
            }
        }
    }
}

/// A model that takes a picture apart into layers (`image.layers`; its engine's `decomposes()`, the card's arch
/// `qwen-image-layered`) says so in its card - the layer counts and the resolution buckets (`controls.layers`,
/// `controls.resolution`: model-cards/README.md, Image controls) - and no other card does; the method is declared and its
/// contract documented, and the backplane's main page has no layers UI (the main-page test above).
#[test]
fn a_model_that_decomposes_declares_layers_and_resolution() {
    let dir = root().join("model-cards/image");
    let (mut seen, mut bad) = (0, Vec::new());
    for f in std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "yml")) {
        let card: serde_json::Value = serde_yaml::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        let decomposes = card["arch"] == "qwen-image-layered";
        let has = card["controls"]["layers"].is_object() && card["controls"]["resolution"].is_object();
        if decomposes {
            seen += 1;
            if !has {
                bad.push(format!("{name}: a model that decomposes declares controls.layers and controls.resolution"));
            }
            if card["controls"]["edit"] != serde_json::Value::Null || card["controls"]["transparent"] != true {
                bad.push(format!("{name}: a model that decomposes takes no edits and makes RGBA pictures"));
            }
            for role in ["transformer", "text-encoder", "vae", "tokenizer"] {
                if card["files"][role].is_null() {
                    bad.push(format!("{name}: no {role} file"));
                }
            }
        } else if card["controls"].get("layers").is_some() || card["controls"].get("resolution").is_some() {
            bad.push(format!("{name}: layers / resolution controls are for a model that decomposes"));
        }
    }
    assert!(seen >= 2, "the Qwen-Image-Layered cards were not found ({seen})");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // the method, its contract page and the capability tag are in place
    let methods = std::fs::read_to_string(root().join("glue/serve/src/home/methods.rs")).unwrap();
    assert!(methods.contains("#[rpc(name = \"image.layers\""), "image.layers is declared in home/methods.rs");
    assert!(root().join("docs/api/image-layers.md").is_file(), "docs/api/image-layers.md is the method's contract");
    let tags = std::fs::read_to_string(root().join("glue/serve/src/home/tags.rs")).unwrap();
    assert!(tags.contains("(\"layers\", \"layers\")"), "the layers capability has its tag");
    // it is a job: its queue, backplane and maintenance lists name it
    for (file, what) in [("jobs.rs", "METHODS"), ("backplane.rs", "RUNS_MODEL"), ("maint.rs", "starts_work")] {
        let src = std::fs::read_to_string(root().join("glue/serve/src/home").join(file)).unwrap();
        assert!(src.contains("\"image.layers\""), "{file}: {what} names image.layers");
    }
}

/// Rule 1 for a language model inside an image engine: Qwen-Image-Layered's automatic caption (its Qwen2.5-VL writes one when
/// a request has none) answers a picture it captioned before from its cache - the request path asks the cache before it
/// writes and keeps what it wrote (the cache's own behaviour: caption.rs's unit test) - and the transformer the caption
/// takes off the card is loaded back whether the caption worked or not (the reload sits outside the fallible part)
#[test]
fn the_layered_caption_is_cached_and_gives_the_card_back() {
    let lib = std::fs::read_to_string(root().join("image/qwenimagelayered/src/lib.rs")).unwrap();
    let cap = fn_body(&lib, "caption");
    let (get, write, put) = (cap.find(".get(k)"), cap.find("self.write_caption("), cap.find(".put(k,"));
    assert!(matches!((get, write, put), (Some(g), Some(w), Some(p)) if g < w && w < p), "caption: the cache is asked before writing and given what was written");
    assert!(fn_body(&lib, "decompose").contains("self.caption("), "decompose captions through the cached path");
    let w = fn_body(&lib, "write_caption");
    let (out, closure_end, back) = (w.find("drop(g.take())"), w.find("})();"), w.find("self.load_transformer()"));
    assert!(matches!((out, closure_end, back), (Some(o), Some(c), Some(b)) if o < c && c < b), "write_caption: the transformer is loaded back after the caption, on every path");
    let src = std::fs::read_to_string(root().join("image/qwenimagelayered/src/caption.rs")).unwrap();
    assert!(src.contains("fn a_caption_seen_before_is_not_written_again"), "the caption cache's unit test is gone");
}

/// Rule 8: the two places a holder is chosen for room look at its pin and hold first
#[test]
fn room_passes_over_pins_and_holds() {
    let dir = root().join("crates/scheduler/src");
    let room = std::fs::read_to_string(dir.join("room.rs")).unwrap();
    assert!(room.contains("evictable(idle, &snap.kept)"), "room_plan must pass over pinned and held models");
    let place = std::fs::read_to_string(dir.join("place.rs")).unwrap();
    assert!(place.contains("x.model.is_some() && !kept(x)"), "a server's slot must not go to another model while its model is pinned or held");
}

#[test]
fn the_door_schedules_through_the_crate_and_the_crate_stands_alone() {
    // the only wait for a server is the crate's driver
    let life = std::fs::read_to_string(root().join("glue/serve/src/home/life.rs")).unwrap();
    // (ensure_for and ensure_quiet are ensure_with's: a request of the model or not, timing.rs)
    let ensure_for = life.split("fn ensure_for(").nth(1).unwrap().split("\n    }\n").next().unwrap();
    assert!(ensure_for.contains("self.ensure_with(") && !ensure_for.contains("loop {"), "ensure_for must be ensure_with's");
    let ensure = life.split("fn ensure_with(").nth(1).unwrap().split("\n    }\n").next().unwrap();
    assert!(ensure.contains("place::ensure(") && !ensure.contains("loop {"), "ensure_with must drive place::ensure, with no wait loop of its own");
    for gone in ["fn place(", "fn drain(", "fn idle_on(", "fn pick_plan("] {
        assert!(!life.contains(gone), "{gone}: the scheduler's, not life.rs's");
    }
    // pure: no other crate of ours, serde_json only
    assert_eq!(deps("crates/scheduler"), vec!["serde_json".to_string()]);
    assert!(!std::fs::read_to_string(root().join("crates/scheduler/Cargo.toml")).unwrap().contains("features = [\"preserve_order"), "it would reorder the whole workspace's JSON");
    // the suite that says the copy is intact is still there, and the patches are written down
    assert!(root().join("crates/scheduler/tests/scenarios.rs").is_file());
    assert!(std::fs::read_to_string(root().join("crates/scheduler/CHANGELOG.md")).unwrap().contains("nextsycl.1"));
}

/// Directive 2026-10-31: the studio makes one clip per usable card, a re-entry is answered before a limit, and a chain's
/// anchors are its own
#[test]
fn clips_run_per_card_and_a_re_entry_is_asked_before_the_limit() {
    let read = |p: &str| std::fs::read_to_string(root().join(p)).unwrap();
    let back = read("glue/serve/src/home/backplane.rs");
    let admit = back.split("fn video_admit(").nth(1).unwrap().split("\n    }\n").next().unwrap();
    let (again, limit) = (admit.find("video_admission(").expect("the door asks about re-entry"), admit.find("self.admit(").expect("and weighs the limit"));
    assert!(again < limit, "re-entry before the limit");
    let studio = read("glue/serve/src/video/studio/mod.rs");
    assert!(studio.contains("pub running: Vec<Job>") && !studio.contains("pub job: Option<Job>"), "no single current job");
    let runner = read("glue/serve/src/video/studio/runner.rs");
    assert!(runner.contains("slots::plan(") && runner.contains("project_of(&side[\"job\"]) == p"), "the queue goes through slots.rs, prev is the project's own");
    let slots = read("glue/serve/src/video/studio/slots.rs");
    assert!(slots.contains("WORKER_RAM_MB: u64 = 15 * 1024") && slots.contains("RAM_FLOOR_MB: u64 = 8 * 1024"), "the host memory rule");
    assert!(read("docs/host-services.md").contains("Re-entry before the limit"));
}

/// The Rust sources of the engines and the glue (llm/, image/, video/, audio/, model3d/, glue/), each with its lines
/// up to its test module (`#[cfg(test)]` then `mod`), comments cut: (path relative to the root, [(line number, code)])
fn engine_and_glue_code() -> Vec<(String, Vec<(usize, String)>)> {
    let root = root();
    let mut out = Vec::new();
    let mut stack: Vec<PathBuf> = ["llm", "image", "video", "audio", "model3d", "glue"].iter().map(|d| root.join(d)).collect();
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if p.is_dir() {
                // (tests/ and examples/ are not engine code; benches and parity tools print what they measure)
                if !matches!(name.as_str(), "target" | "tests" | "examples" | "node_modules") && !name.starts_with('.') {
                    stack.push(p);
                }
                continue;
            }
            if p.extension().and_then(|x| x.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(&p).unwrap_or_default();
            let lines: Vec<&str> = text.lines().collect();
            let mut code = Vec::new();
            for (n, l) in lines.iter().enumerate() {
                if l.trim() == "#[cfg(test)]" && lines.get(n + 1).is_some_and(|x| x.trim_start().starts_with("mod ")) {
                    break;
                }
                // the line without its comment: `//` outside a string literal
                let (mut in_str, mut cut) = (false, l.len());
                let b = l.as_bytes();
                for i in 0..b.len() {
                    match b[i] {
                        b'"' if i == 0 || b[i - 1] != b'\\' => in_str = !in_str,
                        b'/' if !in_str && b.get(i + 1) == Some(&b'/') => {
                            cut = i;
                            break;
                        }
                        _ => {}
                    }
                }
                code.push((n + 1, l[..cut].to_string()));
            }
            out.push((p.strip_prefix(&root).unwrap().display().to_string(), code));
        }
    }
    out
}

/// The string literals of a line of code
fn literals(code: &str) -> Vec<&str> {
    code.split('"').skip(1).step_by(2).collect()
}

/// What the device reports, not a card's name or size: no GPU name in a string literal of the engines' and the glue's
/// code, and no VRAM size written as a number, outside comments, tests and this list (each with why)
const CARD_ALLOWED: &[(&str, &str)] = &[
    // the GPU monitor names a card by its PCI device id (sysfs has no marketing name; lspci's database is the fallback):
    // a display table, read by nothing that plans
    ("glue/serve/src/gpustat.rs", "NAMES"),
    // an offline estimate the inspect tool prints ("estimate, no GPU read") for the two cards the port was made on; the
    // engine's own load sizes from what the driver reports
    ("llm/deepseek41/src/tools.rs", "32u64 << 30"),
    ("llm/deepseek41/src/tools.rs", "two 32 GiB cards"),
];

#[test]
fn engines_plan_from_the_device_not_a_cards_name_or_size() {
    const NAMES: &[&str] = &["B70", "B65", "B60", "B580", "B570", "A770", "A750", "A380", "Arc(TM)", "Arc Pro", "Battlemage", "Alchemist"];
    // a card's size as a number: MiB on a line of card memory (`vram`, `_mb`), GiB shifted or multiplied on a line that
    // reads the card's memory (a model's own need, or a host-memory figure, is on neither)
    const MIB: &[&str] = &["12288", "16384", "20480", "24576", "32768", "49152"];
    let mib_line = |l: &str| { let l = l.to_lowercase(); l.contains("vram") || l.contains("_mb") };
    let gib_line = |l: &str| { let l = l.to_lowercase(); ["vram", ".memory()", "card_mb", "total_mb", "mem_gib", "free_or_guess"].iter().any(|h| l.contains(h)) };
    let gib = |code: &str| -> bool {
        let c = code.replace(' ', "");
        (8..=96).any(|n: u32| ["<<30", "*GIB", "u64<<30", "usize<<30"].iter().any(|op| {
            c.match_indices(&format!("{n}{op}")).any(|(i, _)| i == 0 || !c.as_bytes()[i - 1].is_ascii_alphanumeric())
        })) || c.contains("31.9")
    };
    let allowed = |path: &str, code: &str| CARD_ALLOWED.iter().any(|(p, what)| *p == path && code.contains(what));
    let mut bad = Vec::new();
    for (path, lines) in engine_and_glue_code() {
        for (n, code) in &lines {
            if allowed(&path, code) {
                continue;
            }
            if let Some(name) = literals(code).iter().find_map(|s| NAMES.iter().find(|x| s.contains(*x))) {
                bad.push(format!("{path}:{n}: the card name {name:?} (plan from gpu_units / gpu.memory(), not a name)"));
            }
            let mib = MIB.iter().find(|m| code.match_indices(*m).any(|(i, _)| {
                let b = code.as_bytes();
                (i == 0 || !b[i - 1].is_ascii_alphanumeric()) && b.get(i + m.len()).is_none_or(|c| !c.is_ascii_digit())
            }));
            if (mib.is_some() && mib_line(code)) || (gib(code) && gib_line(code)) {
                bad.push(format!("{path}:{n}: a card's memory as a number: {}", code.trim()));
            }
        }
    }
    assert!(bad.is_empty(), "engines and the glue plan from what the device reports (CONTRIBUTING rule 6, docs/architecture.md); \
                             a needed exception goes in CARD_ALLOWED with why:\n  {}", bad.join("\n  "));
}

/// Rule 6: a silo variant is a delta off its silo - a manifest that reads, a name of [a-z0-9-], and only ops its silo has
/// (each `extern "C"` on its own line, kernels in a namespace of its own)
#[test]
fn silo_variants_are_deltas_off_their_silo() {
    let root = root();
    let mut bad = Vec::new();
    let mut seen = 0;
    for kind in ["llm", "image", "video", "audio", "model3d"] {
        for e in std::fs::read_dir(root.join("kernels").join(kind)).into_iter().flatten().flatten() {
            let silo = e.path().join("silo");
            let arch = e.file_name().to_string_lossy().to_string();
            // the silo's ops: every ns_* its headers declare or its sources define
            let mut ops = std::collections::BTreeSet::new();
            for f in std::fs::read_dir(&silo).into_iter().flatten().flatten() {
                let t = std::fs::read_to_string(f.path()).unwrap_or_default();
                for (i, _) in t.match_indices("ns_") {
                    let id: String = t[i..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                    if t[i + id.len()..].starts_with('(') {
                        ops.insert(id);
                    }
                }
            }
            for v in std::fs::read_dir(silo.join("variants")).into_iter().flatten().flatten() {
                seen += 1;
                let name = v.file_name().to_string_lossy().to_string();
                let at = format!("kernels/{kind}/{arch}/silo/variants/{name}");
                if name.is_empty() || !name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-') {
                    bad.push(format!("{at}: a variant's name is [a-z0-9-] (it is part of the library's file name)"));
                }
                match std::fs::read_to_string(v.path().join("variant.yml")) {
                    Ok(t) => {
                        if let Err(x) = nextsycl_core::variant::parse_manifest(&t) {
                            bad.push(format!("{at}/variant.yml: {x}"));
                        }
                    }
                    Err(_) => bad.push(format!("{at}: no variant.yml")),
                }
                let mut exports = 0;
                for f in std::fs::read_dir(v.path()).into_iter().flatten().flatten() {
                    let p = f.path();
                    if !matches!(p.extension().and_then(|x| x.to_str()), Some("cpp" | "hpp" | "h")) {
                        continue;
                    }
                    let t = std::fs::read_to_string(&p).unwrap_or_default();
                    let file = format!("{at}/{}", f.file_name().to_string_lossy());
                    if t.lines().any(|l| l.trim_start().starts_with("extern \"C\" {")) {
                        bad.push(format!("{file}: each export as `extern \"C\" <type> ns_...(` on its own line (no extern \"C\" block)"));
                    }
                    if t.contains("parallel_for") && !t.lines().any(|l| l.starts_with("namespace ") && !l.starts_with("namespace {")) {
                        bad.push(format!("{file}: its kernels in a namespace of its own (the silo's op of the same name has a kernel of the same name)"));
                    }
                    for l in t.lines().filter(|l| l.starts_with("extern \"C\"")) {
                        let Some(i) = l.find("ns_") else { continue };
                        let id: String = l[i..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
                        exports += 1;
                        if !ops.contains(&id) {
                            bad.push(format!("{file}: {id} is not an op of the {arch} silo (a variant is a delta, not a fork)"));
                        }
                    }
                }
                if exports == 0 {
                    bad.push(format!("{at}: no op (an empty variant)"));
                }
            }
        }
    }
    assert!(seen > 0, "no silo variant found: is the scan broken? (kernels/llm/qwen35/silo/variants/b65 is the example)");
    assert!(bad.is_empty(), "silo variants broken (rule 6, CONTRIBUTING.md):\n  {}", bad.join("\n  "));
}

/// Every silo variant: (kind, the silo's arch, its name, its manifest) - a manifest that does not read is left to
/// `silo_variants_are_deltas_off_their_silo`
fn silo_variants() -> Vec<(String, String, String, nextsycl_core::variant::Manifest)> {
    let root = root();
    let mut out = Vec::new();
    for kind in ["llm", "image", "video", "audio", "model3d"] {
        for e in std::fs::read_dir(root.join("kernels").join(kind)).into_iter().flatten().flatten() {
            let arch = e.file_name().to_string_lossy().to_string();
            for v in std::fs::read_dir(e.path().join("silo/variants")).into_iter().flatten().flatten() {
                let Ok(t) = std::fs::read_to_string(v.path().join("variant.yml")) else { continue };
                let Ok(m) = nextsycl_core::variant::parse_manifest(&t) else { continue };
                out.push((kind.to_string(), arch.clone(), v.file_name().to_string_lossy().to_string(), m));
            }
        }
    }
    out.sort_by(|a, b| (&a.0, &a.1, &a.2).cmp(&(&b.0, &b.1, &b.2)));
    out
}

/// The options an engine declares, read from its sources (every `EngineOption { name: "..", env: "..", value: "..",
/// .. at: At::.. }`) - the engine of silo `kernels/<kind>/<arch>`: the crate `<kind>/<arch>`, else the crates of that
/// kind that open the silo by that name - with its kind's common ones (`<kind>/contract`). None: no engine found.
fn engine_options_of(kind: &str, arch: &str) -> Option<Vec<nextsycl_core::EngineOption>> {
    let root = root();
    let sources = |dir: &Path| -> Vec<String> {
        let mut out = Vec::new();
        let mut stack = vec![dir.join("src")];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") {
                    out.push(std::fs::read_to_string(&p).unwrap_or_default());
                }
            }
        }
        out
    };
    let mut crates: Vec<PathBuf> = Vec::new();
    if root.join(kind).join(arch).join("Cargo.toml").exists() {
        crates.push(root.join(kind).join(arch));
    } else {
        for e in std::fs::read_dir(root.join(kind)).into_iter().flatten().flatten() {
            if e.path().join("Cargo.toml").exists()
                && sources(&e.path()).iter().any(|t| t.contains(&format!("silo(\"{arch}\")")) || t.contains(&format!("SILO: &str = \"{arch}\""))) {
                crates.push(e.path());
            }
        }
    }
    if crates.is_empty() {
        return None;
    }
    crates.push(root.join(kind).join("contract"));
    // a string literal's text from just after its opening quote
    let quoted = |s: &str| -> String {
        let mut out = String::new();
        let mut esc = false;
        for c in s.chars() {
            match (esc, c) {
                (true, c) => {
                    out.push(c);
                    esc = false;
                }
                (false, '\\') => esc = true,
                (false, '"') => break,
                (false, c) => out.push(c),
            }
        }
        out
    };
    let field = |block: &str, f: &str| block.find(&format!("{f}: \"")).map(|i| quoted(&block[i + f.len() + 3..]));
    let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
    let mut out = Vec::new();
    for c in &crates {
        for t in sources(c) {
            for (i, _) in t.match_indices("EngineOption {") {
                let block = &t[i..];
                // the block ends at its `at: At::..`
                let Some(a) = block.find("at: At::") else { continue };
                let at = match block[a + 8..].get(..4) {
                    Some("Load") => nextsycl_core::At::Load,
                    Some("Requ") => nextsycl_core::At::Request,
                    _ => nextsycl_core::At::Both,
                };
                let block = &block[..a];
                let Some(name) = field(block, "name") else { continue };
                out.push(nextsycl_core::EngineOption { name: leak(name), env: leak(field(block, "env").unwrap_or_default()),
                                                       value: leak(field(block, "value").unwrap_or_default()), help: "", at });
            }
        }
    }
    Some(out)
}

/// Rule 6: a variant's `settings` are options its engine declares, at load, with values their shapes take and no
/// memory size (`nextsycl_core::options::variant_settings`, what the load itself checks)
#[test]
fn variant_settings_are_options_their_engine_takes() {
    let mut bad = Vec::new();
    let mut seen = 0;
    for (kind, arch, name, m) in &silo_variants() {
        if m.settings.is_empty() {
            continue;
        }
        seen += 1;
        let at = format!("kernels/{kind}/{arch}/silo/variants/{name}/variant.yml");
        match engine_options_of(kind, arch) {
            None => bad.push(format!("{at}: settings, but no engine of the {arch} silo found ({kind}/{arch}/, or a {kind} crate that opens it)")),
            Some(opts) => {
                if let Err(e) = nextsycl_core::options::variant_settings(&m.settings, &opts, name) {
                    bad.push(format!("{at}: {e}"));
                }
            }
        }
    }
    assert!(seen > 0, "no variant with settings found: is the scan broken? (kernels/llm/qwen35/silo/variants/b65 sets drafts)");
    // the scan reads the engine's table as the program has it
    let q = engine_options_of("llm", "qwen35").unwrap();
    let real = nextsycl_llm_qwen35::kind().options;
    for o in real {
        assert!(q.iter().any(|x| x.name == o.name && x.env == o.env && x.value == o.value && x.at == o.at), "the option scan misread {}", o.name);
    }
    assert!(q.iter().any(|o| o.name == "vram-guard-gib"), "the option scan misses the kind's common options");
    assert!(bad.is_empty(), "silo variant settings broken (rule 6, CONTRIBUTING.md):\n  {}", bad.join("\n  "));
}

/// Rule 6: two variants of one silo never match the same card - their `match` ranges must not meet on some number
/// (`Match::overlaps`: a sub-group size or a name never separates two rules). The fix is a tighter `match`.
#[test]
fn variants_of_one_silo_never_match_the_same_card() {
    let vs = silo_variants();
    let mut bad = Vec::new();
    for (i, a) in vs.iter().enumerate() {
        for b in &vs[i + 1..] {
            if (&a.0, &a.1) == (&b.0, &b.1) && a.3.rule.overlaps(&b.3.rule) {
                bad.push(format!("kernels/{}/{}/silo/variants: {} and {} can both match one card ({:?} / {:?})", a.0, a.1, a.2, b.2, a.3.rule, b.3.rule));
            }
        }
    }
    assert!(bad.is_empty(), "ambiguous silo variants (rule 6, CONTRIBUTING.md: give one a tighter match):\n  {}", bad.join("\n  "));
}

/// The gate: every variant has a baseline (tooling/gate-baselines.json, its engine `<kind>/<arch>`) on at least one
/// card its `match` accepts - recorded on that card (`NS_GATE_RECORD=1 tooling/gate.sh`) with what the card reports
/// (`device`), and committed in the variant's pull request
#[test]
fn every_silo_variant_has_a_gate_baseline_on_a_card_it_matches() {
    let b: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root().join("tooling/gate-baselines.json")).unwrap()).unwrap();
    let mut bad = Vec::new();
    // every card recorded says what it is, under the id the gate gives it
    for (eng, e) in b["engines"].as_object().unwrap() {
        for (id, c) in e["cards"].as_object().into_iter().flatten() {
            let d = &c["device"];
            if !d["name"].is_string() || !d["units"].is_u64() {
                bad.push(format!("gate-baselines.json {eng} card {id}: no device (what the card reports: tooling/gate.sh records it)"));
                continue;
            }
            if device(d).card_id() != *id {
                bad.push(format!("gate-baselines.json {eng} card {id}: its device's id is {}", device(d).card_id()));
            }
        }
    }
    let mut seen = 0;
    for (kind, arch, name, m) in silo_variants() {
        seen += 1;
        let cards: Vec<&String> = b["engines"][format!("{kind}/{arch}")]["cards"].as_object().into_iter().flatten()
            .filter(|(_, c)| c["device"]["units"].is_u64() && m.rule.matches(&device(&c["device"]))).map(|(id, _)| id).collect();
        if cards.is_empty() {
            bad.push(format!("kernels/{kind}/{arch}/silo/variants/{name}: no gate baseline for {kind}/{arch} on a card it matches \
                              (record one on that card: NS_GATE_HOST=local NS_GATE_RECORD=1 tooling/gate.sh HEAD HEAD {kind}/{arch})"));
        }
    }
    assert!(seen > 0, "no silo variant found: is the scan broken?");
    assert!(bad.is_empty(), "gate baselines missing (CONTRIBUTING.md, the merge gate):\n  {}", bad.join("\n  "));
}

/// A baseline card's `device` as a variant's rule reads it
fn device(d: &serde_json::Value) -> nextsycl_core::variant::DeviceInfo {
    nextsycl_core::variant::DeviceInfo {
        index: 0,
        name: d["name"].as_str().unwrap_or("").to_string(),
        units: d["units"].as_u64().unwrap_or(0) as u32,
        mhz: d["mhz"].as_u64().unwrap_or(0) as u32,
        vram_mb: d["vram_mb"].as_u64(),
        sub_groups: d["sub_groups"].as_array().into_iter().flatten().filter_map(|s| s.as_u64()).map(|s| s as u32).collect(),
    }
}

/// The user's API standard (docs/api-standard.md): what a server may answer outside /internal_api/. Public: POST
/// /rpc/<kind>.<method>; the established standards - OpenAI's routes the box serves, the OpenAPI document; /health and
/// /cert.pem (the user's word, 2026-12-01); the pages (what a browser navigates to) and their static files
const PUBLIC_ROUTES: &[&str] = &[
    "/rpc/",
    // OpenAI's own paths (only those served: no /v1/completions)
    "/v1/models", "/v1/chat/completions", "/v1/images/generations", "/v1/images/edits", "/v1/audio/speech",
    "/v1/audio/transcriptions", "/v1/realtime",
    "/openapi.yml",
    "/health", "/cert.pem",
    // pages and their static files; /open/<id>/ is a model's page through the front door
    "/", "/index.html", "/ui/", "/static/", "/roll", "/cosmos3", "/open/",
];

/// Deprecated aliases, kept only until the brainiac-nvidia platform reads files through system.files.get: removal
/// step R1 in docs/api-standard.md deletes the routes and these names
const DEPRECATED_ROUTES: &[&str] = &[
    "/v1/images/files/", "/v1/audio/files/", "/v1/video/files/", "/v1/video/thumbs/", "/v1/model3d/files/", "/v1/audio/voices/",
];

/// The sources that answer HTTP: every file of glue/serve that binds a listener must be here, so its routes are read
const SERVERS: &[&str] = &[
    "glue/serve/src/home/mod.rs", "glue/serve/src/home/api.rs", "glue/serve/src/image.rs", "glue/serve/src/audio.rs",
    "glue/serve/src/model3d.rs", "glue/serve/src/serve.rs", "glue/serve/src/switch.rs", "glue/serve/src/video/studio/mod.rs",
    "glue/serve/src/video/daemon.rs", "glue/serve/src/describe.rs", "glue/serve/src/realtime.rs",
];

/// The paths a line of a server's code answers: the literals of a match arm on (method, path) or on the path, and the
/// prefixes and paths it compares the request's path with
fn routes_of(code: &str) -> Vec<String> {
    let c = code.trim_start();
    let arm = ["(\"GET\"", "(\"POST\"", "(\"PUT\"", "(\"DELETE\"", "(\"PATCH\"", "(\"HEAD\"", "(\"OPTIONS\"", "(_,", "(\"GET\" |", "| (\""]
        .iter().any(|k| c.contains(k)) && c.contains("=>");
    let compared = ["path ==", "path.starts_with(", "path.strip_prefix(", "p.starts_with(", "p.strip_prefix(", "req.path ==",
                    "req.path.starts_with(", "req.path.strip_prefix(", "req.path.as_str(),", "p @ ("].iter().any(|k| c.contains(k));
    let bare_arm = c.starts_with("\"/") && c.contains("=>");
    // a typed route: `#[route(get = "/internal_api/info", alias = "/x", ...)]` (rpcgen's route macro, `nextsycl gen-api`)
    if c.starts_with("#[route(") {
        return c.split('"').skip(1).step_by(2).filter(|l| l.starts_with('/')).map(str::to_string).collect();
    }
    if !(arm || compared || bare_arm) {
        return Vec::new();
    }
    code.split('"').skip(1).step_by(2).filter(|l| l.starts_with('/')).map(str::to_string).collect()
}

/// The files whose routes are read: the servers that bind a listener, and every file that declares a typed route
/// (`#[route(...)]`: glue/serve's routes.rs files, where most routes live)
fn route_files(code: &[(String, Vec<(usize, String)>)]) -> Vec<String> {
    let mut v: Vec<String> = SERVERS.iter().map(|s| s.to_string()).collect();
    for (path, lines) in code.iter().filter(|(p, _)| p.starts_with("glue/serve/src/")) {
        if lines.iter().any(|(_, l)| l.trim_start().starts_with("#[route(")) && !v.contains(path) {
            v.push(path.clone());
        }
    }
    v
}

/// Every route a server registers is public by the standard, a deprecated alias by name, or under /internal_api/
#[test]
fn every_route_follows_the_api_standard() {
    let code = engine_and_glue_code();
    // a server not listed would go unread
    for (path, lines) in code.iter().filter(|(p, _)| p.starts_with("glue/serve/src/")) {
        if lines.iter().any(|(_, l)| l.contains("TcpListener::bind") || l.contains("UnixListener::bind") || l.contains("listen_with(")) {
            assert!(SERVERS.contains(&path.as_str()) || path.ends_with("tls.rs") || path.ends_with("http.rs"),
                    "{path} listens: add it to SERVERS so its routes are checked");
        }
    }
    let mut bad = Vec::new();
    let mut seen = 0;
    let files = route_files(&code);
    assert!(files.iter().any(|f| f.ends_with("/routes.rs")), "no #[route] table found: has the way servers declare routes changed?");
    for (path, lines) in code.iter().filter(|(p, _)| files.contains(p)) {
        for (n, l) in lines {
            for r in routes_of(l) {
                seen += 1;
                let ok = r.starts_with("/internal_api/")
                    || PUBLIC_ROUTES.iter().any(|p| if p.ends_with('/') && p.len() > 1 { r.starts_with(p) } else { r == *p })
                    || DEPRECATED_ROUTES.iter().any(|p| r.starts_with(p));
                if !ok {
                    bad.push(format!("{path}:{n}: {r}"));
                }
            }
        }
    }
    assert!(seen > 50, "the route scan found only {seen} routes: has the way servers match paths changed?");
    assert!(bad.is_empty(), "routes outside the API standard (docs/api-standard.md: public /rpc, OpenAI's served paths, \
            /openapi.yml, /health, /cert.pem, pages; everything else under /internal_api/):\n{}", bad.join("\n"));
}

/// The scan reads the shapes the servers use (a guard that the guard sees)
#[test]
fn the_route_scan_reads_each_shape() {
    assert_eq!(routes_of(r#"            ("GET", "/api/gpu") => http::respond(s),"#), vec!["/api/gpu"]);
    assert_eq!(routes_of(r#"            ("GET", p) if p.starts_with("/v1/x/files/") => self.file(&mut s, &p["/v1/x/files/".len()..]),"#),
               vec!["/v1/x/files/", "/v1/x/files/"]);
    assert_eq!(routes_of(r#"            ("POST", p @ ("/a" | "/b")) => {"#), vec!["/a", "/b"]);
    assert_eq!(routes_of(r#"            "/api/summary" => respond_json(&x),"#), vec!["/api/summary"]);
    assert_eq!(routes_of(r#"        if req.method == "GET" && req.path == "/keep" {"#), vec!["/keep"]);
    assert_eq!(routes_of(r#"        if let Some(m) = path.strip_prefix("/rpc/") {"#), vec!["/rpc/"]);
    assert!(routes_of(r#"    let v = call_for(&t, "GET", "/api/info", None, 5);"#).is_empty(), "a call is not a route");
    assert_eq!(routes_of(r#"#[route(post = "/internal_api/images/vectorize", alias = "/internal_api/svg", tags = "internal")]"#),
               vec!["/internal_api/images/vectorize", "/internal_api/svg"]);
}

/// Words ending in a full stop that end no sentence ("e.g.", "vs.", a single initial)
const NOT_SENTENCE_ENDS: &[&str] = &["e.g.", "i.e.", "etc.", "al.", "vs.", "cf.", "approx.", "ca.", "st.", "dr.", "mr.", "ms.", "inc.", "ltd.", "co."];

/// The sentences of a text: a sentence ends in . ! or ? before whitespace or the text's end - not a decimal or a
/// version (no space after the stop), an abbreviation (NOT_SENTENCE_ENDS), an initial ("J. R.") or an ellipsis
fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for w in text.split_whitespace() {
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(w);
        let bare = w.trim_end_matches(['"', '\'', ')', ']', '\u{201d}', '\u{2019}']);
        let ends = bare.ends_with(['.', '!', '?']) && !bare.ends_with("..");
        let lower = bare.to_lowercase();
        let abbrev = NOT_SENTENCE_ENDS.iter().any(|a| lower.strip_suffix(a).is_some_and(|before| !before.ends_with(char::is_alphanumeric)));
        let initial = bare.len() == 2 && bare.starts_with(char::is_uppercase) && bare.ends_with('.');
        if ends && !abbrev && !initial {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Every model card has a summary of exactly two sentences - what it is (against its base model or siblings) and
/// what that buys or costs - which the front door's model rows show folded under the name (model-cards/README.md)
#[test]
fn every_model_card_has_a_two_sentence_summary() {
    let dir = root().join("model-cards");
    let mut bad = Vec::new();
    let mut seen = 0;
    for kind in std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.path().is_dir()) {
        for f in std::fs::read_dir(kind.path()).unwrap().flatten().map(|e| e.path()) {
            if !f.extension().is_some_and(|x| x == "yml" || x == "yaml") {
                continue;
            }
            seen += 1;
            let card: serde_json::Value = serde_yaml::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
            let name = f.strip_prefix(&dir).unwrap().display().to_string();
            match card["summary"].as_str().map(str::trim) {
                None | Some("") => bad.push(format!("{name}: no summary")),
                Some(t) => {
                    let s = sentences(t);
                    let last_ends = s.last().is_some_and(|l| l.trim_end_matches(['"', '\'', ')']).ends_with(['.', '!', '?']));
                    if s.len() != 2 || !last_ends {
                        bad.push(format!("{name}: {} sentence(s), two wanted: {t}", s.len()));
                    }
                }
            }
        }
    }
    assert!(seen > 100, "only {seen} model cards found under {}", dir.display());
    assert!(bad.is_empty(), "every model card's summary is two sentences (model-cards/README.md):\n{}", bad.join("\n"));
}

/// Every model card names its model's family, and its release day, when it gives one, is a real day (YYYY-MM-DD) no
/// later than today and the same for every card of one model (cards sharing their main file's repository say one
/// day); its own tags are short lowercase words (model-cards/README.md: Family, release day and tags). The page shows
/// the day above each model's name and sorts and filters by the three (wfe/home/src/components/Sort.tsx).
#[test]
fn every_model_card_has_a_family_and_a_real_release_day() {
    let dir = root().join("model-cards");
    let mut bad = Vec::new();
    let (mut seen, mut dated) = (0, 0);
    let today = {
        let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64 / 86400;
        // days since 1970-01-01 to a civil date (Howard Hinnant's algorithm)
        let z = d + 719468;
        let era = z.div_euclid(146097);
        let doe = z - era * 146097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let day = doy - (153 * mp + 2) / 5 + 1;
        let month = if mp < 10 { mp + 3 } else { mp - 9 };
        let year = yoe + era * 400 + i64::from(month <= 2);
        format!("{year:04}-{month:02}-{day:02}")
    };
    for kind in std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.path().is_dir()) {
        for f in std::fs::read_dir(kind.path()).unwrap().flatten().map(|e| e.path()) {
            if !f.extension().is_some_and(|x| x == "yml" || x == "yaml") {
                continue;
            }
            seen += 1;
            let card: serde_json::Value = serde_yaml::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
            let name = f.strip_prefix(&dir).unwrap().display().to_string();
            if !card["family"].as_str().is_some_and(|x| !x.trim().is_empty()) {
                bad.push(format!("{name}: no family"));
            }
            if let Err(e) = nextsycl_models::catalog::meta_check(&card) {
                bad.push(format!("{name}: {e}"));
            }
            if let Some(r) = card.get("released") {
                dated += 1;
                let r = r.as_str().unwrap_or_default().to_string();
                if r > today {
                    bad.push(format!("{name}: released {r}, after today ({today})"));
                }
                // a variant of another card's model (its context, its card, its drafter, its speed settings) says its day
                let base = ["-fast", "-256k", "-512k", "-1m", "-128k", "-b70", "-b65", "-draft", "-int8"].iter()
                    .find_map(|s| f.file_stem().and_then(|x| x.to_str()).and_then(|x| x.strip_suffix(s)));
                if let Some(b) = base {
                    let sib = f.with_file_name(format!("{b}.yml"));
                    if let Ok(t) = std::fs::read_to_string(&sib) {
                        let other: serde_json::Value = serde_yaml::from_str(&t).unwrap();
                        if other["released"].as_str() != Some(r.as_str()) {
                            bad.push(format!("{name}: released {r}, but {} (the same model) says {}", sib.file_name().unwrap().to_string_lossy(), other["released"]));
                        }
                    }
                }
            }
        }
    }
    assert!(seen > 100 && dated > seen / 2, "{seen} model cards, {dated} with a release day under {}", dir.display());
    assert!(bad.is_empty(), "every model card's family and release day (model-cards/README.md: Family, release day and tags):\n{}", bad.join("\n"));
    // the page: the day above the name, a sort per kind, the tag filter over every list
    let sort = std::fs::read_to_string(root().join("wfe/home/src/components/Sort.tsx")).unwrap();
    let app = std::fs::read_to_string(root().join("wfe/home/src/components/App.tsx")).unwrap();
    assert!(sort.contains("export function Above(") && app.contains("{Above(m)}\n        <div class=\"name\">"), "the release day above a model's name");
    let main = std::fs::read_to_string(root().join("wfe/home/src/main.ts")).unwrap();
    assert!(app.contains("SortPick(k.kind)") && app.contains("sorted(k.kind,") && main.contains("localStorage.setItem(\"ns-sort\""), "each kind's sort, kept across reloads");
    assert!(app.contains("TagBar(") && app.contains(".filter(passes)"), "the tag filter over the lists");
}

/// The sentence count reads versions, decimals, abbreviations and initials as no sentence end
#[test]
fn the_sentence_count_reads_versions_and_abbreviations() {
    assert_eq!(sentences("Qwen3.8-27B at 4-bit, v1.5 of it. It is about 2.5x faster, e.g. on code.").len(), 2);
    assert_eq!(sentences("Made by J. R. Smith et al. for speech. Fast!").len(), 2);
    assert_eq!(sentences("One sentence... still one.").len(), 1);
    assert_eq!(sentences("A. B. C").len(), 1);
    assert_eq!(sentences("One. Two. Three.").len(), 3);
    assert_eq!(sentences("No end mark").len(), 1);
}

/// The text of `fn name` in `src`: from its signature to the next item at its indentation
fn fn_body<'a>(src: &'a str, name: &str) -> &'a str {
    let at = src.find(&format!("fn {name}(")).unwrap_or_else(|| panic!("no fn {name}"));
    let rest = &src[at..];
    let end = ["\n    pub", "\n    fn ", "\n    ///", "\n}\n"].iter().filter_map(|m| rest[1..].find(m)).min().unwrap_or(rest.len() - 1);
    &rest[..end + 1]
}

/// Rule 9: every kind's runs reach the recorder (home/stats.rs) from where they end, kept in one statistics.db (WAL,
/// one writer), the last 100 a model; system.stats reads them; the page shows a model's chart only when it has runs
#[test]
fn every_models_runs_are_recorded() {
    let home = root().join("glue/serve/src/home");
    let read = |f: &str| std::fs::read_to_string(home.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
    let (bp, stats, methods, spec, modrs) = (read("backplane.rs"), read("stats.rs"), read("methods.rs"), read("spec.rs"), read("mod.rs"));
    // image, audio, 3D and upscale methods (jobs and on the request's thread): the door's one completion path
    assert!(fn_body(&bp, "finish_request").contains("self.stats.door_run("), "finish_request no longer records the run (stats.door_run)");
    let mut calls = 0;
    for f in ["api.rs", "jobs.rs", "backplane.rs", "life.rs", "methods.rs"] {
        for l in read(f).lines().filter(|l| l.contains("finish_request(") && !l.contains("fn finish_request")) {
            assert!(l.contains(".ok())"), "{f}: finish_request without the run's answer (its metrics): {l}");
            calls += 1;
        }
    }
    assert!(calls >= 2, "the jobs' and the request thread's completions both call finish_request");
    // chats (every way they come) from the chat server's log; clips from the studio's records
    assert!(fn_body(&bp, "ingest_chat").contains("self.stats.chat_runs("), "ingest_chat no longer records chats");
    assert!(fn_body(&bp, "backplane_loop").contains("self.ingest_chat()"), "the backplane loop no longer reads the chat log");
    assert!(fn_body(&bp, "ingest_clips").contains("self.stats.record(") && fn_body(&bp, "ingest_clips").contains("clip_metrics"), "clips are no longer recorded");
    // one file for the service, WAL, one writer, the last 100 runs a model, the snapshot sampled with the cards
    assert!(modrs.contains("with_file_name(\"statistics.db\")"), "statistics.db beside serve.json");
    assert!(stats.contains("pub const KEEP: usize = 100;") && stats.contains("\"journal_mode\", \"WAL\"") && stats.contains("sync_channel"), "statistics.db: WAL, a channel to one writer, 100 a model");
    assert!(modrs.contains("self.stats.sample(self.activity("), "the system snapshot is no longer sampled");
    assert!(stats.contains("fn nothing_identifiable_is_stored"), "the privacy test is gone");
    // read by system.stats: in the table and the document
    assert!(methods.contains("name = \"system.stats\"") && spec.contains("\"system.stats\" =>"), "system.stats: its handler and its answer's schema");
    // the page: a graph icon only for a model with runs, its chart
    let page = std::fs::read_to_string(root().join("wfe/home/src/components/Stats.tsx")).unwrap();
    assert!(page.contains("if (!m.stats_runs) return null;") && page.contains("\"system.stats\""), "the page's graph icon: only with runs, from system.stats");
    assert!(std::fs::read_to_string(root().join("wfe/home/src/components/App.tsx")).unwrap().contains("StatsIcon(m)"), "every model row has its graph icon");
}

/// Archived models (docs/registry.md): the rule lives once, in nextsycl-models' archive.rs (its unit tests: a registered
/// card is never archived, partly archived is not archived); the front door asks the program through `Store::archived`
/// and carries the record on a not-downloaded row; the page shows the tag with where and when, and never downloads an
/// archived model without asking
#[test]
fn an_archived_model_is_shown_where_its_files_went() {
    let read = |p: &str| std::fs::read_to_string(root().join(p)).unwrap();
    let rule = read("glue/models/src/archive.rs");
    for t in ["fn a_card_is_archived_only_unregistered_and_with_every_file_recorded", "fn archive_records_a_cards_folders_refuses_one_in_service_and_unarchive_removes_it"] {
        assert!(rule.contains(t), "archive.rs lost its test {t}");
    }
    assert!(read("cli/nextsycl/src/host.rs").contains("nextsycl_models::archive::state(false, files, &records)"), "the front door's archived state is the program's rule");
    let pulls = read("glue/serve/src/home/pulls.rs");
    assert!(pulls.contains("\"archived\": archived") && pulls.contains("if !nd[\"archived\"].is_null()"), "a not-downloaded row carries archived, and an archived model is not pulled on its own");
    assert!(read("glue/serve/src/home/spec.rs").contains("\"archived\": {\"type\": [\"object\", \"null\"]"), "system.models documents archived");
    let page = read("wfe/home/src/components/App.tsx");
    assert!(page.contains("\"archived\"") && page.contains("archivedText(arch)") && page.contains("window.confirm(`${a.id} is archived"), "the page's archived tag, where and when, and its asking download");
    assert!(read("docs/environment.md").contains("| `NS_ARCHIVE` |") && read("docs/registry.md").contains("## Archived models"), "documented");
}

/// Binary transfers by id (docs/api/blob.md): no /rpc answer carries base64 unless `response_format` asked for it. The front
/// door (glue/serve/src/home) makes base64 in exactly these places: the answers' `b64_json` (only under `if wav`, which is
/// response_format "wav"), the internal hop to a kind's server (a blob or upload read in; a voice's recording for the
/// recogniser), and the older system.files.get's `data_base64`. A new one fails here: answer with a blob id instead.
#[test]
fn no_rpc_answer_carries_base64_unless_asked() {
    let dir = root().join("glue/serve/src/home");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "rs")).collect();
    files.sort();
    let mut bad = Vec::new();
    let mut seen_b64 = 0;
    for f in files {
        let name = f.file_name().unwrap().to_string_lossy().to_string();
        if matches!(name.as_str(), "spec.rs" | "methods.rs" | "blob.rs") {
            continue;
        }
        let text = std::fs::read_to_string(&f).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for (i, l) in lines.iter().enumerate() {
            let t = l.trim_start();
            if t.starts_with("//") || !(l.contains("::base64(") || l.contains("[\"b64_json\"] =")) {
                continue;
            }
            if l.contains("[\"b64_json\"] =") {
                seen_b64 += 1;
                // asked for: the branch of `wav` (response_format wav), a few lines up
                let gated = lines[i.saturating_sub(6)..i].iter().any(|p| p.contains("if wav"));
                if !gated {
                    bad.push(format!("{name}:{}: b64_json outside `if wav`: {t}", i + 1));
                }
                continue;
            }
            // only the older system.files.get's chunk: the internal hop to a kind's server names a file (crate::media)
            if !l.contains("\"data_base64\"") {
                bad.push(format!("{name}:{}: base64 made here: {t}", i + 1));
            }
        }
    }
    assert!(seen_b64 >= 2, "the scan found {seen_b64} b64_json assignments: has the way an answer carries them changed?");
    assert!(bad.is_empty(), "base64 in a front-door answer that response_format did not ask for (answer a blob id: docs/api/blob.md):\n{}", bad.join("\n"));
    // and the format that asks for ids: `blob` is asked of the kind's server as `url`, and every answer's files get their ids
    let api = std::fs::read_to_string(dir.join("api.rs")).unwrap();
    assert!(api.contains("b[\"response_format\"] == \"blob\""), "work() maps response_format blob to url");
    assert!(api.contains("self.with_blob_ids(v)"), "every answer's files get their blob ids in work()");
}

/// The internal hop (the front door to a kind's server) carries no base64 for what a blob, an upload or an inline file
/// is: the field becomes `nsfile:<path>` (glue/serve/src/media.rs), which the server reads from the shared files inside
/// its roots - and a caller cannot send that form.
#[test]
fn the_internal_hop_names_files_instead_of_carrying_them() {
    let home = root().join("glue/serve/src/home");
    let blob = std::fs::read_to_string(home.join("blob.rs")).unwrap();
    let api = std::fs::read_to_string(home.join("api.rs")).unwrap();
    // read_for / spool_for / uploads_in make a file's name, never its base64
    for (what, start, end) in [("read_for", "pub(super) fn read_for", "pub(super) fn spool_for"), ("spool_for", "pub(super) fn spool_for", "impl Home {")] {
        let a = blob.find(start).unwrap_or_else(|| panic!("{what} moved"));
        let body = &blob[a..a + blob[a..].find(end).unwrap_or(blob.len() - a)];
        assert!(body.contains("media::reference"), "{what} must answer the file's name");
        assert!(!body.contains("http::base64("), "{what} carries base64 on the internal hop");
    }
    let a = api.find("fn uploads_in").expect("uploads_in moved");
    let body = &api[a..a + api[a..].find("fn owned").unwrap()];
    assert!(body.contains("media::reference") && body.contains("Ref::Inline") && !body.contains("base64("), "uploads_in: names files, no base64");
    // every server decodes a media field through media::bytes (file or base64), never http::unbase64 directly
    for f in ["audio.rs", "image.rs", "model3d.rs", "home/precheck.rs", "home/api.rs"] {
        let text = std::fs::read_to_string(root().join("glue/serve/src").join(f)).unwrap();
        for (i, l) in text.lines().enumerate() {
            let t = l.trim_start();
            if !t.starts_with("//") && l.contains("http::unbase64(") && !(f == "home/api.rs" && l.contains("s(b, \"data\")")) {
                panic!("{f}:{}: a media field decoded without media::bytes: {t}", i + 1);
            }
        }
    }
    // the guard: a caller's body is refused when it holds the internal form
    assert!(api.contains("crate::media::body_smuggles(&req.body)"), "the front door must refuse nsfile: from callers");
    // the servers' containers can see the files: the store and the output directories, and the roots they may read
    for k in ["audio.rs", "image.rs", "model3d.rs"] {
        let text = std::fs::read_to_string(root().join("cli/nextsycl/src").join(k)).unwrap();
        assert!(text.contains("container::media_args(cfg, &out)"), "{k}: the server's container must mount the shared files");
    }
}

/// Every /rpc route is POST (docs/api/blob.md: the binary methods too): the front door's /rpc branch refuses any other verb,
/// the blob methods are named blob.upload / blob.download / blob.stat / blob.delete, and no code names a blob route by a
/// verb or by a path with an id (/rpc/blob, /rpc/blob/<id>) - except the deprecated facade of the first routes
/// (blob_legacy.rs), which must mark every answer deprecated and name the method that replaces it
#[test]
fn every_rpc_route_is_post_the_blobs_included() {
    let home = root().join("glue/serve/src/home");
    let api = std::fs::read_to_string(home.join("api.rs")).unwrap();
    assert!(api.contains("if req.method != \"POST\" || req.target.contains('?')"), "the /rpc branch must refuse a verb other than POST");
    let blob = std::fs::read_to_string(home.join("blob.rs")).unwrap();
    let code: String = blob.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
    let tests_at = code.find("#[cfg(test)]").unwrap_or(code.len());
    for verb in ["\"GET\"", "\"PUT\"", "\"HEAD\"", "\"DELETE\"", "\"PATCH\"", "\"range\""] {
        assert!(!code[..tests_at].contains(verb), "blob.rs names {verb}: the blob methods are POST only (offset and length, not Range)");
    }
    let legacy = std::fs::read_to_string(home.join("blob_legacy.rs")).unwrap();
    assert!(legacy.contains("Deprecation: true") && legacy.contains("rel=\\\"successor-version\\\"") && legacy.contains("Warning: 299"),
            "blob_legacy.rs: every answer of the old routes says it is deprecated and what replaces it");
    assert!(api.contains("blob_legacy::is_legacy(&req.path)"), "api.rs sends the old paths to the facade, nothing else");
    for f in std::fs::read_dir(&home).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "rs") && !p.ends_with("blob_legacy.rs")) {
        let text = std::fs::read_to_string(&f).unwrap();
        for (i, l) in text.lines().enumerate() {
            for old in ["/rpc/blob\"", "/rpc/blob/", "/rpc/blob ", "/rpc/blob<", "/rpc/blob'"] {
                assert!(!l.contains(old), "{}:{}: the old blob route {old:?} (the methods are /rpc/blob.upload, .download, .stat, .delete)", f.display(), i + 1);
            }
        }
    }
    let methods = std::fs::read_to_string(home.join("methods.rs")).unwrap();
    for m in ["blob.stat", "blob.delete"] {
        assert!(methods.contains(&format!("#[rpc(name = \"{m}\"")), "{m} is declared like every JSON method");
    }
    assert!(api.contains("\"blob.upload\"") && api.contains("\"blob.download\""), "api.rs routes the two raw methods");
}

/// Ideogram-4.6 (docs/ports/ideogram-4.6.md): its text is encoded once a prompt (the engine keeps the encoded rows of
/// the last prompts - directive 1's caching, for an image model's encoder), its cards say their license and that the
/// model is non-commercial, and the reference tools carry no copy of ComfyUI (GPL-3.0): they import a pinned clone
#[test]
fn ideogram_caches_prompts_names_its_license_and_copies_no_gpl_code() {
    let root = root();
    let lib = std::fs::read_to_string(root.join("image/ideogram/src/lib.rs")).unwrap();
    assert!(lib.contains("conds: Mutex<Vec<(String, Arc<dit::Prefix>)>>") && lib.contains("fn condition("), "the engine keeps the encoded prompts");
    let mut cards = 0;
    for e in std::fs::read_dir(root.join("model-cards/image")).unwrap().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if !name.starts_with("ideogram-4.6") {
            continue;
        }
        let t = std::fs::read_to_string(e.path()).unwrap();
        assert!(t.contains("license: ideogram-4-6-non-commercial") && t.contains("commercial: false"), "{name}: the license");
        assert!(t.contains("LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL"), "{name}: the license's text is linked");
        cards += 1;
    }
    assert!(cards >= 2, "the Ideogram cards");
    let dir = root.join("reference/ideogram46");
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        assert!(!name.starts_with("comfy"), "{name}: ComfyUI is GPL-3.0; the reference imports a pinned clone instead of carrying its files");
        if name.ends_with(".py") {
            let t = std::fs::read_to_string(e.path()).unwrap();
            assert!(!t.contains("class Ideogram4") && !t.contains("def precompute_freqs_cis"), "{name}: no ComfyUI code copied in");
            assert!(t.contains("c21722a1c0b596629d055ac5f55490f42859ecdb"), "{name}: names the pinned ComfyUI commit");
        }
    }
}

/// Ideogram's magic prompt (docs/ports/ideogram-4.6.md): rule 1 for a language model inside an image engine - the rewrite of a prompt
/// is asked of the cache before the adapter is loaded and written, and kept after (the cache's own unit test is there); the
/// adapter, the head and Ideogram's system prompts come with the card's files (their license: none of it is kept in this repository);
/// the server answers what the engine really ran as `revised_prompt`
#[test]
fn the_magic_prompt_is_cached_and_ideograms_files_stay_out_of_the_repository() {
    let root = root();
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
    let lib = read("image/ideogram/src/lib.rs");
    let body = fn_body(&lib, "rewrite");
    let (get, write, put) = (body.find(".get(&key)"), body.find("magic::rewrite("), body.find(".put(key,"));
    assert!(matches!((get, write, put), (Some(g), Some(w), Some(p)) if g < w && w < p), "rewrite: the cache is asked before writing and given what was written");
    assert!(fn_body(&lib, "generate").contains("self.rewrite("), "generate rewrites through the cached path");
    assert!(read("image/ideogram/src/magic.rs").contains("fn a_rewrite_seen_before_is_not_written_again"), "the rewrite cache's unit test is gone");
    for q in ["q6k", "q4km"] {
        let card = read(&format!("model-cards/image/ideogram-4.6-dev-{q}.yml"));
        for role in ["magic-adapter", "magic-config", "magic-head", "magic-prompts", "magic-sampling"] {
            assert!(card.contains(&format!("  {role}:")), "{q}: the card names {role}");
        }
    }
    // Ideogram's system prompts are theirs: not quoted anywhere in the sources, the cards or the docs
    for dir in ["image/ideogram/src", "model-cards", "docs", "reference/ideogram46"] {
        let mut dirs = vec![root.join(dir)];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    dirs.push(p);
                } else if p.extension().is_some_and(|x| ["rs", "yml", "md", "py"].contains(&x.to_string_lossy().as_ref())) {
                    let t = std::fs::read_to_string(&p).unwrap_or_default();
                    assert!(!t.contains("You receive short prompts and expand them") && !t.contains("You are a v4 JSON composer"), "{}: Ideogram's system prompt is not kept here", p.display());
                }
            }
        }
    }
    let serve = read("glue/serve/src/image.rs");
    assert!(serve.contains("engine.revised_prompt()") && serve.contains("\"revised_prompt\": revised"), "the image server answers the rewritten prompt as revised_prompt");
}

/// The sources of one wfe page (ts, tsx), the generated client left out: (path under the repo, text)
fn wfe_sources(app: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut dirs = vec![root().join("wfe").join(app).join("src")];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().is_some_and(|n| n != "gen") {
                    dirs.push(p);
                }
            } else if p.extension().is_some_and(|x| x == "ts" || x == "tsx") {
                out.push((p.strip_prefix(root()).unwrap().display().to_string(), std::fs::read_to_string(&p).unwrap()));
            }
        }
    }
    out
}

/// Every wfe app (a folder with an index.html) is built by wfe/build.sh, and a page that is a model's own (a sub page of
/// /open/<id>/) has its generated client in the list api_files writes and its choice in the server that serves it
#[test]
fn every_wfe_page_is_built_and_the_layers_page_is_registered() {
    let build = std::fs::read_to_string(root().join("wfe/build.sh")).unwrap();
    let list = build.lines().find(|l| l.starts_with("[ ${#apps[@]} -eq 0 ] && apps=(")).expect("build.sh's default app list");
    for e in std::fs::read_dir(root().join("wfe")).unwrap().flatten() {
        let p = e.path();
        if p.join("index.html").is_file() {
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            assert!(list.split(['(', ')', ' ']).any(|w| w == name), "wfe/{name} is not in build.sh's apps");
        }
    }
    let mod_rs = std::fs::read_to_string(root().join("glue/serve/src/home/mod.rs")).unwrap();
    assert!(mod_rs.contains("\"wfe/layers/src/gen/routes.ts\""), "the layers page's client is generated from the image server's routes (home/mod.rs route_tables)");
    let image = std::fs::read_to_string(root().join("glue/serve/src/image.rs")).unwrap();
    assert!(image.contains("else if decomposes { \"layers\" }") && image.contains("\"qwen-image-layered\" => \"layers\""), "the image server serves wfe/layers for an engine that decomposes, and for qwen-image-layered by its arch");
    assert!(root().join("wfe/layers/src/gen/routes.ts").is_file(), "wfe/layers/src/gen/routes.ts (nextsycl gen-api)");
}

/// The layers page is a model's page, not the main one: wfe/home names neither the method nor the page (the more general
/// `the_main_page_has_no_model_functionality` covers every `["image.` call)
#[test]
fn the_main_page_does_not_carry_the_layers_feature() {
    for (path, text) in wfe_sources("home") {
        for w in ["image.layers", "decompose", "LayerStack", "layerkit"] {
            assert!(!text.contains(w), "{path}: the main page mentions {w:?}: the layers feature lives on the model's own page (wfe/layers)");
        }
    }
}

/// The layers page talks to the server through the generated client (api.ts) alone: no fetch of its own and no route
/// spelled outside it (the one fetch is decode.ts's, of a file the answer linked), and its generic parts (layerkit/) know
/// no model and reach no page state
#[test]
fn the_layers_page_uses_the_generated_client_and_its_parts_are_generic() {
    for (path, text) in wfe_sources("layers") {
        let code: String = text.lines().filter(|l| !l.trim_start().starts_with("//") && !l.trim_start().starts_with('*') && !l.trim_start().starts_with("/*")).collect::<Vec<_>>().join("\n");
        if !path.ends_with("src/api.ts") && !path.ends_with("layerkit/decode.ts") {
            assert!(!code.contains("fetch("), "{path}: a fetch outside api.ts (the page calls the generated client)");
        }
        if !path.ends_with("src/api.ts") {
            assert!(!code.contains("/rpc/") && !code.contains("internal_api"), "{path}: a route spelled outside api.ts");
        }
        if path.contains("/layerkit/") {
            for w in ["qwen", "Qwen", "state.js", "actions.js", "api.js", "localStorage"] {
                assert!(!code.contains(w), "{path}: the generic layer parts name {w:?}");
            }
            for l in code.lines().filter(|l| l.trim_start().starts_with("import ")) {
                assert!(l.contains("\"./") || l.contains("\"../jsx.js\"") || l.contains("vendor/snabbdom"), "{path}: layerkit imports outside itself: {l}");
            }
        }
    }
    let api = std::fs::read_to_string(root().join("wfe/layers/src/api.ts")).unwrap();
    assert!(api.contains("from \"./gen/routes.js\""), "api.ts is the generated client's user");
}

/// What is logic on the layers page is tested (wfe/build.sh --test runs it with node): the zip writer, the compositor's
/// alpha-over, the trail of levels
#[test]
fn the_layers_page_logic_has_its_tests() {
    let t = std::fs::read_to_string(root().join("wfe/layers/test/layerkit.test.mjs")).unwrap();
    for name in ["alphaOver", "composite", "zipStore", "crc32", "Trail"] {
        assert!(t.contains(&format!("test(\"{name}")), "wfe/layers/test: no test of {name}");
    }
}

/// The layers answer is one contract everywhere: `data[]` holds the layers only (the engine drops the model's frame 0, the
/// read-back of the picture), the bottom one first. The engine's doc, the API doc, the OpenAPI text, the model guide and the
/// page's adapter all say so, and none speaks of a composite item.
#[test]
fn the_layers_answer_is_the_layers_only_bottom_first_in_every_place_that_describes_it() {
    let r = root();
    let read = |p: &str| std::fs::read_to_string(r.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
    let api = read("docs/api/image-layers.md");
    assert!(api.contains("**`layers` items**") && api.contains("the bottom one first"), "docs/api/image-layers.md states it");
    for p in ["docs/api/image-layers.md", "glue/serve/src/home/spec.rs", "model-cards/guides/qwen-image-layered.md", "glue/serve/src/home/methods.rs", "wfe/layers/src/api.ts"] {
        let t = read(p);
        assert!(!t.contains("layers + 1") && !t.contains("composite first") && !t.contains("read-back of the picture first"), "{p} describes a composite item the engine does not return");
    }
    let spec = read("glue/serve/src/home/spec.rs");
    assert!(spec.contains("the bottom one first"), "the OpenAPI text says the order");
    let engine = read("image/qwenimagelayered/src/lib.rs");
    assert!(engine.contains("frame 0 is the combined picture"), "the engine says it drops the model's frame 0");
}

#[test]
fn the_kv_quant_switch_is_one_and_off_is_exact() {
    use nextsycl_kvquant::{parse, resolve};
    // off is exact whatever an engine's default: no bits, so the engine keeps its own half caches
    for off in ["off", "OFF", " off ", "0", "none", "exact"] {
        assert_eq!(parse(off).unwrap(), None, "{off:?} is not exact");
        for default in [None, Some("tq4"), Some("k4v3i4"), Some("tq2")] {
            assert_eq!(resolve(Some(off), default).unwrap(), None, "{off:?} over the default {default:?}");
        }
    }
    let root = root();
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
    assert!(read("docs/environment.md").contains("| `NS_KV_QUANT` |"), "NS_KV_QUANT has no row in docs/environment.md");
    assert!(read("docs/kv-quant.md").contains("## The gate"), "docs/kv-quant.md describes the gate");
    // the switch is read in one place; an engine reads it through the crate (its option table names it for --opt-kv-quant)
    let mut bad = Vec::new();
    for (file, lines) in engine_and_glue_code() {
        for (n, l) in lines {
            if l.contains("\"NS_KV_QUANT\"") && !l.trim_start().starts_with("EngineOption") && !l.contains("env: \"NS_KV_QUANT\"") {
                bad.push(format!("{file}:{n}: reads NS_KV_QUANT itself (use nextsycl_kvquant::from_env)"));
            }
        }
    }
    // each engine that adopts it: the option declared, the crate's reader used, its gate and exactness written down
    for arch in llm_arch_dirs() {
        let toml = std::fs::read_to_string(root.join(format!("llm/{arch}/Cargo.toml"))).unwrap();
        if !toml.contains("nextsycl-kvquant") {
            continue;
        }
        let src: String = std::fs::read_dir(root.join(format!("llm/{arch}/src"))).unwrap().flatten()
            .map(|e| std::fs::read_to_string(e.path()).unwrap_or_default()).collect();
        if !src.contains("env: \"NS_KV_QUANT\"") {
            bad.push(format!("llm/{arch}: adopts kvquant without declaring the kv-quant option (env: \"NS_KV_QUANT\")"));
        }
        if !src.contains("nextsycl_kvquant::from_env(") {
            bad.push(format!("llm/{arch}: adopts kvquant without reading the switch through nextsycl_kvquant::from_env"));
        }
        let ports: String = std::fs::read_dir(root.join("docs/ports")).unwrap().flatten()
            .map(|e| std::fs::read_to_string(e.path()).unwrap_or_default()).filter(|t| t.contains(&format!("`llm/{arch}`"))).collect();
        if !ports.contains("## KV quantization") || !ports.contains("NS_KV_QUANT=off") {
            bad.push(format!("llm/{arch}: its port notes (docs/ports, naming `llm/{arch}`) have no \"## KV quantization\" section with its gate and NS_KV_QUANT=off's exactness"));
        }
    }
    assert!(bad.is_empty(), "the KV quantization switch (docs/kv-quant.md):\n  {}", bad.join("\n  "));
}

/// Why a line of Rust (its comment cut) would run Python, if it would: a python interpreter launched (a literal naming
/// it in a command - `Command::new`, an argument list, a shell line), a script `.py` handed to one, an enroll.py, a
/// PYTHONPATH, or an NS_*_TORCH / NS_*_PYTHON setting
fn python_launch(code: &str) -> Option<String> {
    let is_python = |w: &str| {
        let base = w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '/').rsplit('/').next().unwrap_or("");
        base.strip_prefix("python").is_some_and(|v| v.chars().all(|c| c.is_ascii_digit() || c == '.'))
    };
    // a literal in a command: the program, an argument, a line of an argument list
    let launching = ["Command::new(", ".arg(", ".args(", ".into()", ".to_string()", ".push(", "extend(", "vec!["].iter().any(|t| code.contains(t));
    for lit in literals(code) {
        let words: Vec<&str> = lit.split_whitespace().collect();
        if words.len() > 1 && words.iter().any(|w| is_python(w)) {
            return Some(format!("a shell line runs python: {lit:?}"));
        }
        if launching && words.len() == 1 && (is_python(words[0]) || words[0].ends_with(".py")) {
            return Some(format!("a command runs {lit:?}"));
        }
    }
    if code.contains("enroll.py") {
        return Some("names an enroll.py".into());
    }
    if code.contains("PYTHONPATH") {
        return Some("sets a PYTHONPATH".into());
    }
    let b = code.as_bytes();
    for (i, _) in code.match_indices("NS_") {
        if i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_') {
            continue;
        }
        let name: String = code[i..].chars().take_while(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || *c == '_').collect();
        if name.split('_').any(|w| w == "TORCH" || w == "PYTHON") {
            return Some(format!("reads {name}"));
        }
    }
    None
}

/// The user's rule (2026-12-23): no PyTorch in any runtime path. Every CLI command, engine and front-door job is Rust +
/// SYCL (Voxtral's and Libra's enrolments fit on the GPU in Rust: audio/voxtraltts/src/enrol.rs, audio/qwen3tts/src/libra/enrol.rs);
/// the Python check scripts under reference/ may import torch and are the only Python. Over every Rust source outside
/// reference/ and vendor/ (tests included, this file aside: it spells the patterns out)
#[test]
fn no_runtime_path_runs_python() {
    let root = root();
    let mut bad = Vec::new();
    let mut files = 0;
    let mut stack = vec![root.clone()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if p.is_dir() {
                if !matches!(name.as_str(), "target" | "dist" | "node_modules" | "reference" | "vendor") && !name.starts_with('.') {
                    stack.push(p);
                }
                continue;
            }
            let rel = p.strip_prefix(&root).unwrap().display().to_string();
            if p.extension().and_then(|x| x.to_str()) != Some("rs") || rel == "cli/nextsycl/tests/architecture.rs" {
                continue;
            }
            files += 1;
            for (n, l) in std::fs::read_to_string(&p).unwrap_or_default().lines().enumerate() {
                // the line without its comment: `//` outside a string literal
                let (mut in_str, mut cut) = (false, l.len());
                let b = l.as_bytes();
                for i in 0..b.len() {
                    match b[i] {
                        b'"' if i == 0 || b[i - 1] != b'\\' => in_str = !in_str,
                        b'/' if !in_str && b.get(i + 1) == Some(&b'/') => {
                            cut = i;
                            break;
                        }
                        _ => {}
                    }
                }
                if let Some(why) = python_launch(&l[..cut]) {
                    bad.push(format!("{rel}:{}: {why}", n + 1));
                }
            }
        }
    }
    assert!(files > 500, "only {files} Rust files found: is the scan broken?");
    assert!(bad.is_empty(), "Python in a runtime path (the user's rule: Rust + SYCL only; Python only in reference/):\n  {}", bad.join("\n  "));
}

/// The scan's shapes: the PyTorch enrolments it replaced are caught, a process table naming python is not
#[test]
fn the_python_scan_reads_each_shape() {
    for line in [
        r#"    a.extend([ce.image.clone(), "python3".into(), "/tool/enroll.py".into(), "/model".into()]);"#,
        r#"    a.extend([ce.image.clone(), "bash".into(), "-c".into(), "source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; exec python3 \"$@\"".into()]);"#,
        r#"    let site = dir("NS_LIBRA_PYTHON", "PyTorch installed with pip --target")?;"#,
        r#"    let torch = dir("NS_VXT_TORCH", "PyTorch with XPU")?;"#,
        r#"    for e in ["PYTHONPATH=/site", "OMP_NUM_THREADS=16"] {"#,
        r#"    let st = std::process::Command::new("python").arg("x.py").status();"#,
        r#"    let c = std::process::Command::new("/usr/bin/python3.12");"#,
        r#"    cmd.args(["run", "ref.py"]);"#,
    ] {
        assert!(python_launch(line).is_some(), "not caught: {line}");
    }
    for line in [
        r#"        let what = if matches!(prog.as_str(), "python" | "python3" | "node") { args.get(1).map(|a| base(a)).unwrap_or(prog) } else { prog };"#,
        r#"    log(format!("bake: no texture.npy yet - run ref_paint.py bake --mesh {}", obj.display()));"#,
        r#"    fn json_as_python_dumps_it() {"#,
        r#"    let mut o = Options { steps: 800, ..Default::default() };"#,
    ] {
        assert!(python_launch(line).is_none(), "caught wrongly: {line} ({:?})", python_launch(line));
    }
}
