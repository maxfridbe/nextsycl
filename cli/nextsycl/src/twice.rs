//! An option given twice on one command line. The commands look an option up by its first match (a few by its last), so
//! of `--seed 42 ... --seed 43` one was dropped without a word - two "other seeds" that were the same mesh. Said here,
//! once for every command, before it runs: an option with a value is given once, except those a command reads each
//! time they are given (`AGAIN`), and except a flag without a value, which says the same twice.

use nextsycl_core::options::PREFIX;
use std::collections::BTreeMap;
use std::path::Path;

/// The options a command reads each time they are given: the command (its first word alone: every command of that
/// kind), and they
const AGAIN: &[(&str, &[&str])] = &[
    ("llm start", &["--gpu"]),
    ("llm serve", &["--gpu"]),
    ("llm generate", &["--image", "--ref"]),
    ("image", &["--set", "--lora"]),
    ("image gen", &["--image", "--request-lora"]),
    ("image edit", &["--image", "--request-lora"]),
    ("audio", &["--set"]),
    ("audio gen", &["--ref-audio"]),
    ("model3d", &["--set"]),
    ("video start", &["--engine", "--gpu", "--shared-gpu"]),
    ("video daemon", &["--engine", "--gpu", "--shared-gpu"]),
    ("video studio", &["--engine-name"]),
    ("video plan", &["--engine", "--gpu"]),
    ("video speech", &["--lora", "--voice-ref"]),
    ("models add", &["--set"]),
    ("models download", &["--set"]),
    ("models pull", &["--set", "--from"]),
    ("models refresh", &["--keep", "--reset"]),
    ("switch", &["--alias"]),
];

/// The llm commands' names from before the kinds (`nextsycl start` is `nextsycl llm start`)
const OLD_LLM: &[&str] = &["start", "stop", "logs", "status", "ps", "inspect", "bench", "cache", "chat", "generate", "spec-check", "batch-check",
                           "kernels", "check", "tokenize", "info"];

/// The command `args` name, as `AGAIN` writes it ("" none)
fn command(args: &[String]) -> String {
    let word = |i: usize| args.get(i).map(String::as_str).filter(|a| !a.starts_with('-')).unwrap_or("");
    match word(0) {
        "3d" => format!("model3d {}", word(1)),
        "llm" | "image" | "audio" | "video" | "model3d" | "models" => format!("{} {}", word(0), word(1)),
        w if OLD_LLM.contains(&w) => format!("llm {w}"),
        w => w.to_string(),
    }
}

/// Whether `a` has an option's form: `--name`, not a text that begins with dashes
fn is_option(a: &str) -> bool {
    a.strip_prefix("--").is_some_and(|n| n.starts_with(|c: char| c.is_ascii_alphabetic()) && n.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)))
}

/// An error naming an option of `args` (the command line after the program) given more than once where the command
/// takes one; of `--set NAME=VALUE`, which may be repeated, a NAME set twice
pub fn check(args: &[String]) -> Result<(), String> {
    let cmd = command(args);
    // `llm serve FILE` takes its cards as one list (`--gpu 0,1`), `llm serve ID` as `start` does
    let file = cmd == "llm serve" && args.get(2).is_some_and(|m| Path::new(m).exists());
    let kind = cmd.split(' ').next().unwrap_or("");
    let again = |k: &str| !file && AGAIN.iter().any(|(c, o)| (*c == cmd || *c == kind) && o.contains(&k));
    // by option: how often, and whether a value came with it
    let mut seen: BTreeMap<String, (usize, bool)> = BTreeMap::new();
    for (i, a) in args.iter().enumerate() {
        let (name, inline) = match a.split_once('=') {
            Some((n, _)) if n.starts_with(PREFIX) => (n, true),
            _ => (a.as_str(), false),
        };
        if !is_option(name) {
            continue;
        }
        let value = args.get(i + 1).filter(|v| !is_option(v) && !v.starts_with(PREFIX));
        let key = match value.and_then(|v| v.split_once('=')) {
            Some((n, _)) if name == "--set" => format!("--set {n}"),
            _ if again(name) => continue,
            // `chat` takes its text as words, any of them
            _ if cmd == "llm chat" && !["--effort", "--max", "--temp"].contains(&name) => continue,
            _ => name.to_string(),
        };
        let s = seen.entry(key).or_default();
        s.0 += 1;
        s.1 |= inline || value.is_some();
    }
    match seen.iter().find(|(_, (n, value))| *n > 1 && *value) {
        Some((k, (2, _))) => Err(format!("{k} is given twice: give it once")),
        Some((k, (n, _))) => Err(format!("{k} is given {n} times: give it once")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(s: &str) -> Vec<String> {
        s.split_whitespace().map(str::to_string).collect()
    }

    fn ok(s: &str) {
        assert_eq!(check(&a(s)), Ok(()), "{s}");
    }

    fn twice(s: &str, what: &str) {
        assert_eq!(check(&a(s)), Err(format!("{what} is given twice: give it once")), "{s}");
    }

    #[test]
    fn an_option_with_a_value_is_given_once() {
        twice("model3d gen a.png --seed 42 --out x.glb --seed 43", "--seed");
        twice("3d gen a.png --seed 42 --seed 42", "--seed");
        twice("image gen fox --seed 1 --steps 4 --seed 2", "--seed");
        twice("audio gen hello --voice a --voice b", "--voice");
        twice("video job generate --prompt x --seed 1 --seed 2", "--seed");
        twice("models search --kind llm --kind image", "--kind");
        twice("start qwen --ctx 8192 --ctx 65536", "--ctx");
        twice("serve --port 8000 --port 8001", "--port");
        // the value missing once, and a shift below zero
        twice("model3d gen a.png --seed 4 --seed", "--seed");
        twice("image gen fox --shift -1 --shift -2", "--shift");
        assert_eq!(check(&a("image gen fox --seed 1 --seed 2 --seed 3")), Err("--seed is given 3 times: give it once".into()));
    }

    #[test]
    fn an_engine_option_and_a_setting_are_given_once_by_name() {
        twice("model3d gen a.png --opt-fov 20 --opt-fov 49", "--opt-fov");
        twice("model3d gen a.png --opt-fov=20 --opt-fov 49", "--opt-fov");
        twice("model3d gen a.png --opt-naf --opt-naf 0", "--opt-naf");
        twice("model3d gen a.png --set NS_A=1 --set NS_B=1 --set NS_A=2", "--set NS_A");
        ok("model3d gen a.png --opt-fov 20 --opt-naf --set NS_A=1 --set NS_B=1");
    }

    #[test]
    fn what_a_command_reads_each_time_may_be_repeated() {
        for (c, options) in AGAIN {
            let c = if c.contains(' ') || *c == "switch" { c.to_string() } else { format!("{c} gen") };
            for o in *options {
                let (x, y) = if *o == "--set" { ("A=1", "B=2") } else { ("0", "1") };
                ok(&format!("{c} what {o} {x} {o} {y}"));
            }
        }
        ok("start glm --gpu 0 --gpu 1");
        ok("generate m.gguf --image a.png --image b.png");
        // only there: one card for a picture, one picture to take layers off
        twice("image gen fox --gpu 0 --gpu 1", "--gpu");
        twice("audio start qwen3-tts --ref-audio a.wav --ref-audio b.wav", "--ref-audio");
        // a file served takes its cards as a list
        let me = file!().rsplit('/').next().map(|f| format!("{}/src/{f}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        twice(&format!("llm serve {me} --gpu 0 --gpu 1"), "--gpu");
        ok(&format!("llm serve {me} --gpu 0,1 --port 8085"));
    }

    #[test]
    fn flags_and_texts_are_left_alone() {
        ok("video ps --all --all");
        ok("model3d gen a.png b.png --texture --wfe --texture");
        ok("chat what does --seed 4 do beside --seed 5");
        twice("chat hello --max 4 --max 5", "--max");
        let text = ["image", "gen", "--seed twice, a fox", "--negative-prompt", "--seed twice, a fox"].map(str::to_string);
        assert_eq!(check(&text), Ok(()));
        assert_eq!(check(&[]), Ok(()));
    }

    /// Every `[--name VALUE]...` and `[--name VALUE ...]` of the usage texts may be repeated
    #[test]
    fn the_usage_texts_repeated_options_may_be_repeated() {
        let mut found = 0;
        for usage in [crate::USAGE, crate::image::USAGE, crate::audio::USAGE, crate::model3d::USAGE, crate::video::USAGE] {
            let mut cmd = String::new();
            for line in usage.lines() {
                if let Some(i) = line.find("nextsycl ") {
                    cmd = line[i + 9..].split_whitespace().take(2).collect::<Vec<_>>().join(" ");
                }
                let mut rest = line;
                while let Some(i) = rest.find("[--") {
                    rest = &rest[i + 1..];
                    let Some(end) = rest.find(']') else { break };
                    let (item, after) = (&rest[..end], &rest[end + 1..]);
                    let name = item.split([' ', '[']).next().unwrap_or("");
                    // `[--dir ...]`: some value, not a repeat
                    let more = item.ends_with(" ...") && item.split_whitespace().count() > 2;
                    if (after.starts_with("...") || more) && name != "--opt-NAME" && name != "--KEY" && !item.contains('|') {
                        let (x, y) = if name == "--set" { ("A=1", "B=2") } else { ("0", "1") };
                        ok(&format!("{cmd} {name} {x} {name} {y}"));
                        found += 1;
                    }
                }
            }
        }
        assert!(found >= 15, "{found} repeated options in the usage texts");
    }
}
