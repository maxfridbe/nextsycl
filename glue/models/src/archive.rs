//! Archived models: a model no longer in service whose files were moved off this machine (to another box's hard disk,
//! by hand: rsync, a copy with its SHA256SUMS). This machine cannot see where they went, so the move is recorded here,
//! in a small JSON beside the registry (`NS_ARCHIVE`; default `archive.json` beside `NS_REGISTRY`):
//!
//! ```text
//!   {"archived": [{"path": "deepseek-v4.1-flash-1017-unsloth-q3kxl", "where": "brainiac HDD /var/mnt/24tb/...",
//!                  "date": "2026-12-03", "note": "...", "cards": ["deepseek-v4.1-flash-q3kxl"]}]}
//! ```
//!
//! `path` is a folder or a file under the models folders, as a card's files name them (`files.<role>.path`). A card is
//! **archived** when it is not registered and every file it needs (its `files`, not its optional ones) lies under a
//! recorded path: `nextsycl models search` says so, and the front door's page shows it with where and when instead of
//! offering a plain download (a pull would fetch it again from the internet).
//!
//! ```text
//!   nextsycl models archive                                      the records
//!   nextsycl models archive <card-id | folder>... --where TEXT [--note TEXT] [--force]
//!   nextsycl models unarchive <card-id | folder>...
//! ```
//!
//! `archive` only records: it moves and deletes nothing. A card id records the folders its files are in (one record a
//! folder). It refuses a card or folder a registered model still uses (in service) unless `--force`.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::catalog::Catalog;
use crate::config::Config;

/// The record's file: `NS_ARCHIVE`, else `archive.json` beside the registry
pub fn file(cfg: &Config) -> PathBuf {
    cfg.get("NS_ARCHIVE").map(PathBuf::from).unwrap_or_else(|| crate::registry::registry(cfg).with_file_name("archive.json"))
}

/// Every record (none when the file is not there)
pub fn load(path: &Path) -> Result<Vec<Value>, String> {
    match std::fs::read_to_string(path) {
        Ok(t) => {
            let v: Value = serde_json::from_str(&t).map_err(|e| format!("{}: {e}", path.display()))?;
            Ok(v.get("archived").and_then(Value::as_array).cloned().unwrap_or_default())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// The records written (through a temporary file, renamed)
pub fn save(path: &Path, records: &[Value]) -> Result<(), String> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    let tmp = path.with_extension("json.tmp");
    let text = serde_json::to_string_pretty(&json!({ "archived": records })).map_err(|e| e.to_string())?;
    std::fs::write(&tmp, text + "\n").map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// A recorded path in one form: no leading `./` or `/`, no trailing `/`
fn norm(p: &str) -> String {
    p.trim().trim_start_matches("./").trim_matches('/').to_string()
}

/// Whether `rel` (a file under the models folders) lies under the recorded path `rec` (that file, or a folder holding it)
fn under(rel: &str, rec: &str) -> bool {
    let (rel, rec) = (norm(rel), norm(rec));
    !rec.is_empty() && (rel == rec || rel.strip_prefix(&rec).is_some_and(|r| r.starts_with('/')))
}

/// The record holding `rel`, if one does
pub fn record_of<'a>(records: &'a [Value], rel: &str) -> Option<&'a Value> {
    records.iter().find(|r| r["path"].as_str().is_some_and(|p| under(rel, p)))
}

/// The archived-state rule: a card (its files, as paths under the models folders) is archived when it is not
/// registered and every one of its files is under a record - the record of its first file, else None (registered,
/// no files, or some file not recorded: partly archived is not archived)
pub fn state<'a>(registered: bool, files: &[String], records: &'a [Value]) -> Option<&'a Value> {
    if registered || files.is_empty() || !files.iter().all(|f| record_of(records, f).is_some()) {
        return None;
    }
    record_of(records, &files[0])
}

/// A card's archive record, as the page and the API show it ({path, where, date, note}), when it is archived
pub fn card_state(cat: &Catalog, installed: &[Value], records: &[Value], id: &str) -> Option<Value> {
    let m = cat.model(id)?;
    let files: Vec<String> = cat.file_list(m).into_iter().map(|f| f.0).collect();
    let registered = installed.iter().any(|x| x["id"] == id);
    state(registered, &files, records).map(|r| json!({"path": r["path"], "where": r["where"], "date": r["date"], "note": r["note"]}))
}

/// The folders (or, for a file at the top, the file) a card's files are in, each once, in the card's order
fn folders_of(cat: &Catalog, m: &Value) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    for (rel, _) in cat.file_list(m) {
        let rel = norm(&rel);
        let f = rel.rsplit_once('/').map_or(rel.clone(), |(d, _)| d.to_string());
        if !v.contains(&f) {
            v.push(f);
        }
    }
    v
}

/// The registered models that use a file under the recorded path `rec` (their files are absolute: matched by the
/// path's folders anywhere in theirs)
fn in_service(installed: &[Value], rec: &str) -> Vec<String> {
    let rec = norm(rec);
    installed.iter().filter(|m| {
        crate::registry::paths(m).iter().any(|p| {
            let p = p.to_string_lossy();
            p.ends_with(&format!("/{rec}")) || p.contains(&format!("/{rec}/"))
        })
    }).filter_map(|m| m["id"].as_str().map(str::to_string)).collect()
}

/// Today, YYYY-MM-DD (UTC)
fn today() -> String {
    let days = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() / 86_400) as i64;
    // civil from days (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + i64::from(m <= 2))
}

/// `archive`: the records for `targets` (card ids or folders) added to `records` - each target's folders recorded
/// (one already recorded is replaced); refused for one a registered model uses unless `force`. Returns what it says.
#[allow(clippy::too_many_arguments)]
pub fn add(cat: &Catalog, installed: &[Value], records: &mut Vec<Value>, targets: &[String], place: &str, note: Option<&str>, date: &str, force: bool)
           -> Result<Vec<String>, String> {
    if place.trim().is_empty() {
        return Err("--where TEXT: where the files went (as: \"brainiac HDD /var/mnt/24tb/nextsycl-models-archive\")".into());
    }
    let mut said = Vec::new();
    // every target checked before anything is recorded
    let mut plan: Vec<(String, Vec<String>)> = Vec::new();
    for t in targets {
        let (paths, cards) = match cat.model(t) {
            Some(m) => {
                if installed.iter().any(|x| x["id"] == t.as_str()) && !force {
                    return Err(format!("{t} is registered (in service): nextsycl models remove {t} first, or --force"));
                }
                (folders_of(cat, m), vec![t.clone()])
            }
            None => {
                let p = norm(t);
                if p.is_empty() || p.starts_with("..") || p.contains("/../") {
                    return Err(format!("{t:?}: a card id or a folder under the models folders"));
                }
                // the cards whose files are in it
                let cards = cat.models.iter().filter(|m| cat.file_list(m).iter().any(|f| under(&f.0, &p))).filter_map(|m| m["id"].as_str().map(str::to_string)).collect();
                (vec![p], cards)
            }
        };
        for p in &paths {
            let using = in_service(installed, p);
            if !using.is_empty() && !force {
                return Err(format!("{p}: in service - {} use{} it (nextsycl models remove ... first, or --force)", using.join(", "), if using.len() == 1 { "s" } else { "" }));
            }
            plan.push((p.clone(), cards.clone()));
        }
    }
    for (p, cards) in plan {
        let mut r = json!({"path": p, "where": place.trim(), "date": date});
        if let Some(n) = note.filter(|n| !n.trim().is_empty()) {
            r["note"] = json!(n.trim());
        }
        // the cards it held, merged with an earlier record's
        let mut all: Vec<String> = records.iter().filter(|x| x["path"] == p.as_str()).flat_map(|x| x["cards"].as_array().cloned().unwrap_or_default())
            .filter_map(|c| c.as_str().map(str::to_string)).collect();
        for c in cards {
            if !all.contains(&c) {
                all.push(c);
            }
        }
        if !all.is_empty() {
            r["cards"] = json!(all);
        }
        records.retain(|x| x["path"] != p.as_str());
        said.push(format!("archived {p} ({})", place.trim()));
        records.push(r);
    }
    Ok(said)
}

/// `unarchive`: the records of `targets` (card ids: the records holding their files; folders: that record) removed.
/// Returns what it says; a target with no record is an error.
pub fn remove(cat: &Catalog, records: &mut Vec<Value>, targets: &[String]) -> Result<Vec<String>, String> {
    let mut said = Vec::new();
    for t in targets {
        let gone: Vec<String> = match cat.model(t) {
            Some(m) => {
                let files: Vec<String> = cat.file_list(m).into_iter().map(|f| f.0).collect();
                records.iter().filter_map(|r| r["path"].as_str()).filter(|p| files.iter().any(|f| under(f, p))).map(str::to_string).collect()
            }
            None => records.iter().filter_map(|r| r["path"].as_str()).filter(|p| norm(p) == norm(t)).map(str::to_string).collect(),
        };
        if gone.is_empty() {
            return Err(format!("{t}: no archive record (nextsycl models archive lists them)"));
        }
        records.retain(|r| !r["path"].as_str().is_some_and(|p| gone.iter().any(|g| g == p)));
        said.extend(gone.into_iter().map(|p| format!("unarchived {p}")));
    }
    Ok(said)
}

/// `nextsycl models archive ...` / `nextsycl models unarchive ...` (`pos`: the positional arguments after the verb)
pub fn cmd(cfg: &Config, installed: &[Value], raw: &[String], pos: &[String]) -> Result<(), String> {
    let opt = |k: &str| raw.iter().position(|a| a == k).and_then(|i| raw.get(i + 1)).cloned();
    let path = file(cfg);
    let mut records = load(&path)?;
    let cat = Catalog::load(cfg)?;
    let verb = raw.first().map(String::as_str).unwrap_or("archive");
    if verb == "archive" && pos.is_empty() {
        if records.is_empty() {
            println!("nothing archived ({})", path.display());
            return Ok(());
        }
        println!("{:<52} {:<10} {:<40} CARDS", "PATH", "DATE", "WHERE");
        for r in &records {
            let cards: Vec<String> = cat.models.iter().filter_map(|m| m["id"].as_str()).filter(|id| card_state(&cat, installed, &records, id).is_some_and(|x| x["path"] == r["path"]))
                .map(str::to_string).collect();
            println!("{:<52} {:<10} {:<40} {}", r["path"].as_str().unwrap_or(""), r["date"].as_str().unwrap_or(""), r["where"].as_str().unwrap_or(""), cards.join(", "));
        }
        return Ok(());
    }
    if pos.is_empty() {
        return Err(format!("nextsycl models {verb} <card-id | folder>...{}", if verb == "archive" { " --where TEXT [--note TEXT] [--force]" } else { "" }));
    }
    let said = if verb == "archive" {
        let place = opt("--where").ok_or("--where TEXT: where the files went (as: \"brainiac HDD /var/mnt/24tb/nextsycl-models-archive\")")?;
        add(&cat, installed, &mut records, pos, &place, opt("--note").as_deref(), &today(), raw.iter().any(|a| a == "--force"))?
    } else {
        remove(&cat, &mut records, pos)?
    };
    save(&path, &records)?;
    for l in said {
        println!("{l}");
    }
    // a file still on this machine: the record says it is elsewhere (archive moves nothing)
    if verb == "archive" {
        for r in &records {
            let p = r["path"].as_str().unwrap_or("");
            for root in crate::refresh::model_roots(cfg) {
                if pos.iter().any(|t| norm(t) == norm(p) || cat.model(t).is_some_and(|m| folders_of(&cat, m).iter().any(|f| f == p))) && root.join(p).exists() {
                    println!("  note: {} is still here (archive records only; it moves and deletes nothing)", root.join(p).display());
                }
            }
        }
    }
    let now: Vec<&str> = cat.models.iter().filter_map(|m| m["id"].as_str()).filter(|id| card_state(&cat, installed, &records, id).is_some()).collect();
    println!("archived cards now: {}", if now.is_empty() { "none".to_string() } else { now.join(", ") });
    println!("wrote {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(p: &str) -> Value {
        json!({"path": p, "where": "brainiac HDD", "date": "2026-12-03"})
    }

    /// A catalog of two cards sharing a folder (a model and its -fast form) and one in another folder
    fn cat() -> (Catalog, PathBuf) {
        let d = std::env::temp_dir().join(format!("nextsycl-archive-cards-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("llm")).unwrap();
        let file = |key: &str, path: &str| format!("  {key}:\n    key: {key}\n    url: https://example.com/{key}\n    size: 10\n    sha256: {}\n    path: {path}\n", "0".repeat(64));
        let card = |id: &str, files: &str| format!("id: {id}\nkind: llm\narch: a\ntitle: {id}\nsummary: 'One. Two.'\ngpus: '0'\nfiles:\n{files}");
        std::fs::write(d.join("llm/big.yml"), card("big", &(file("big-1", "bigdir/big-1.gguf") + &file("big-2", "bigdir/big-2.gguf")))).unwrap();
        std::fs::write(d.join("llm/big-fast.yml"), card("big-fast", "  model: big-1\n  shard-2: big-2\n")).unwrap();
        std::fs::write(d.join("llm/small.yml"), card("small", &file("small-1", "smalldir/small.gguf"))).unwrap();
        (Catalog::from_dir(&d).unwrap_or_else(|e| panic!("{e}")), d)
    }

    #[test]
    fn a_card_is_archived_only_unregistered_and_with_every_file_recorded() {
        let files = vec!["bigdir/big-1.gguf".to_string(), "bigdir/big-2.gguf".to_string()];
        let all = vec![rec("bigdir")];
        assert_eq!(state(false, &files, &all).map(|r| r["path"].clone()), Some(json!("bigdir")), "every file under a recorded folder");
        assert!(state(true, &files, &all).is_none(), "a registered card is never archived");
        let part = vec![rec("bigdir/big-1.gguf")];
        assert!(state(false, &files, &part).is_none(), "partly archived is not archived");
        let both = vec![rec("bigdir/big-1.gguf"), rec("./bigdir/big-2.gguf/")];
        assert!(state(false, &files, &both).is_some(), "each file recorded on its own (paths in any form)");
        assert!(state(false, &files, &[rec("big")]).is_none(), "a folder's name prefix is not the folder");
        assert!(state(false, &[], &all).is_none(), "a card with no files");
        assert!(state(false, &files, &[]).is_none());
    }

    #[test]
    fn archive_records_a_cards_folders_refuses_one_in_service_and_unarchive_removes_it() {
        let (cat, d) = cat();
        let mut records = Vec::new();
        // a registered model using the folder (the -fast form): refused, nothing recorded
        let installed = vec![json!({"id": "big-fast", "file": "/m/bigdir/big-1.gguf"})];
        let e = add(&cat, &installed, &mut records, &["big".into()], "brainiac HDD", None, "2026-12-03", false).unwrap_err();
        assert!(e.contains("in service") && e.contains("big-fast"), "{e}");
        assert!(records.is_empty());
        let e = add(&cat, &installed, &mut records, &["big-fast".into()], "brainiac HDD", None, "2026-12-03", false).unwrap_err();
        assert!(e.contains("registered"), "{e}");
        assert!(add(&cat, &[], &mut records, &["big".into()], " ", None, "2026-12-03", false).is_err(), "--where is required");
        // nothing registered: the card's folder recorded once, both cards on it archived, the other not
        add(&cat, &[], &mut records, &["big".into(), "big-fast".into()], "brainiac HDD", Some("retired"), "2026-12-03", false).unwrap();
        assert_eq!(records.len(), 1, "{records:?}");
        assert_eq!((records[0]["path"].clone(), records[0]["note"].clone(), records[0]["date"].clone()), (json!("bigdir"), json!("retired"), json!("2026-12-03")));
        assert_eq!(records[0]["cards"], json!(["big", "big-fast"]));
        assert_eq!(card_state(&cat, &[], &records, "big").map(|r| r["where"].clone()), Some(json!("brainiac HDD")));
        assert!(card_state(&cat, &[], &records, "big-fast").is_some());
        assert!(card_state(&cat, &[], &records, "small").is_none());
        assert!(card_state(&cat, &installed, &records, "big-fast").is_none(), "registered again: in service, not archived");
        // with --force over a model in service
        add(&cat, &installed, &mut records, &["smalldir".into()], "elsewhere", None, "2026-12-04", false).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[1]["cards"], json!(["small"]), "a folder's cards are found");
        assert!(add(&cat, &installed, &mut records, &["big".into()], "brainiac HDD", None, "2026-12-05", true).is_ok());
        assert_eq!(records.iter().filter(|r| r["path"] == "bigdir").count(), 1, "recorded again: replaced, not doubled");
        // the file round trip
        let f = d.join("archive.json");
        save(&f, &records).unwrap();
        assert_eq!(load(&f).unwrap(), records);
        assert!(load(&d.join("none.json")).unwrap().is_empty(), "no file: nothing archived");
        // unarchive by card, then by folder; one with no record is an error
        assert_eq!(remove(&cat, &mut records, &["big-fast".into()]).unwrap(), vec!["unarchived bigdir"]);
        assert!(card_state(&cat, &[], &records, "big").is_none());
        assert!(remove(&cat, &mut records, &["bigdir".into()]).is_err());
        remove(&cat, &mut records, &["smalldir/".into()]).unwrap();
        assert!(records.is_empty());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_record_sits_beside_the_registry() {
        let cfg = Config::load();
        if cfg.get("NS_ARCHIVE").is_none() {
            assert_eq!(file(&cfg), crate::registry::registry(&cfg).with_file_name("archive.json"));
        }
    }
}
