//! The files the servers make, as the API reports them: size, SHA-256 (to check a download against), modified time.

use std::io::Read;
use std::path::Path;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// The most system.files.get sends in one answer (and its default): 16 MiB, 22 MiB as base64 in the envelope. A clip
/// is read in a loop on offset
pub const CHUNK: u64 = 16 << 20;

/// A file's name, bytes, sha256 (hex) and mtime (unix seconds)
pub fn stat(p: &Path) -> Result<Value, String> {
    let meta = std::fs::metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
    if !meta.is_file() {
        return Err(format!("{}: not a file", p.display()));
    }
    let mut f = std::fs::File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let sha: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0.0, |d| d.as_secs_f64());
    Ok(json!({"name": p.file_name().map(|n| n.to_string_lossy().into_owned()), "bytes": meta.len(), "sha256": sha, "mtime": mtime.round()}))
}

/// A plain file name (no directory, not hidden): what a delete or stat may name
pub fn plain(name: &str) -> Option<&str> {
    (!name.is_empty() && !name.contains('/') && !name.contains('\\') && !name.starts_with('.') && name != "..").then_some(name)
}

/// A file name's start no other request has: the second, this process, a count and random bits (two requests in one
/// second, or two servers in containers sharing an output directory - and the same pid there - once took one name, and
/// the first to fail deleted the other's clip)
pub fn unique() -> String {
    use std::hash::{BuildHasher, Hasher};
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let r = std::collections::hash_map::RandomState::new().build_hasher().finish() as u32;
    format!("{}-{}-{}-{r:08x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()), std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}

/// Create `path` only when nothing is there (O_EXCL): a name `unique` gave stays one request's
pub fn claim(path: &std::path::Path) -> Result<std::fs::File, (u16, String)> {
    std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e| (500u16, format!("{}: {e}", path.display())))
}

/// Write a result to a new file (`claim`): two results never end in one
pub fn write_new(path: &Path, bytes: &[u8]) -> Result<(), (u16, String)> {
    use std::io::Write;
    claim(path)?.write_all(bytes).map_err(|e| (500u16, format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_requests_in_one_second_get_their_own_files() {
        let (a, b) = (unique(), unique());
        assert_ne!(a, b);
        let dir = std::env::temp_dir().join(format!("ns-claim-{}", unique()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("x.mp4");
        assert!(claim(&f).is_ok() && claim(&f).is_err(), "a claimed name is not taken twice");
        // a second result under a taken name is an error and leaves the first one's bytes
        let g = dir.join("x.glb");
        assert!(write_new(&g, b"robot").is_ok() && write_new(&g, b"ship").is_err());
        assert_eq!(std::fs::read(&g).unwrap(), b"robot");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
