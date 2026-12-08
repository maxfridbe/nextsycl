//! A file named instead of carried: the internal hop between the front door and a kind's server. The two run on one host
//! and see one filesystem (the servers' containers mount the blob store and the kinds' output directories), so a
//! request's picture, recording or mesh is the text `nsfile:<absolute path>` - not its bytes as base64 (a 10 MB WAV was
//! 13 MB of text, copied, parsed, decoded and held several times over).
//!
//! The form is internal. The front door refuses it from callers (`body_smuggles`), and a server reads a path only inside
//! the roots (`NS_MEDIA_ROOTS`: the blob store and the kinds' output directories; the front door and each server add
//! their own): no other file can be read by naming it.

use std::path::{Path, PathBuf};
use std::sync::RwLock;

use serde_json::Value;

/// What a request field holds when it names a file
pub const PREFIX: &str = "nsfile:";

/// The directories a path may be read from
static ROOTS: RwLock<Vec<PathBuf>> = RwLock::new(Vec::new());

/// Allows reads under this directory (it may not exist yet)
pub fn allow_root(dir: impl Into<PathBuf>) {
    let dir = dir.into();
    let mut r = ROOTS.write().unwrap();
    if !r.contains(&dir) {
        r.push(dir);
    }
}

/// The directories the servers share, from the configuration: the blob store and each kind's output directory
pub fn standard_roots(get: &dyn Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    [("NS_BLOB_OUT", "blobs"), ("NS_IMAGE_OUT", "images"), ("NS_AUDIO_OUT", "audio"), ("NS_MODEL3D_OUT", "model3d")].iter()
        .map(|(k, d)| PathBuf::from(get(k).filter(|v| !v.is_empty()).unwrap_or_else(|| format!("{home}/.local/share/nextsycl/{d}")))).collect()
}

/// The roots as a colon-separated list: what a launcher puts in NS_MEDIA_ROOTS for the server it starts
pub fn roots_env(dirs: &[PathBuf]) -> String {
    dirs.iter().map(|d| d.to_string_lossy().into_owned()).collect::<Vec<_>>().join(":")
}

fn allowed(real: &Path) -> bool {
    let mut roots: Vec<PathBuf> = ROOTS.read().unwrap().clone();
    if let Ok(e) = std::env::var("NS_MEDIA_ROOTS") {
        roots.extend(e.split(':').filter(|d| !d.is_empty()).map(PathBuf::from));
    }
    roots.iter().filter_map(|d| std::fs::canonicalize(d).ok()).any(|d| real.starts_with(d))
}

/// The field value that names this file
pub fn reference(path: &Path) -> String {
    format!("{PREFIX}{}", path.display())
}

/// A value a field holds, as the file it names (None: it is not that form)
pub fn path_of(s: &str) -> Option<&str> {
    s.strip_prefix(PREFIX)
}

/// The bytes of a field's value: the file it names (inside the roots), or its base64 / data: URL
pub fn bytes(s: &str) -> Result<Vec<u8>, String> {
    let Some(p) = path_of(s) else { return crate::http::unbase64(s) };
    let real = std::fs::canonicalize(p).map_err(|_| "no such file".to_string())?;
    if !allowed(&real) {
        return Err("a file outside the blob store and the output directories".into());
    }
    std::fs::read(&real).map_err(|e| format!("{e}"))
}

/// Whether a JSON value holds the internal form anywhere (a caller must not send it)
pub fn smuggles(v: &Value) -> bool {
    match v {
        Value::String(s) => s.starts_with(PREFIX),
        Value::Array(a) => a.iter().any(smuggles),
        Value::Object(o) => o.values().any(smuggles),
        _ => false,
    }
}

/// Whether a request body may hold the form: cheap on the common body (no escape, no mention), parsed only when it could
pub fn body_smuggles(body: &[u8]) -> bool {
    let named = body.windows(PREFIX.len()).any(|w| w == PREFIX.as_bytes());
    if !named && !body.contains(&b'\\') {
        return false;
    }
    serde_json::from_slice::<Value>(body).is_ok_and(|v| smuggles(&v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_inside_the_roots_only() {
        let d = std::env::temp_dir().join(format!("ns-media-{}", std::process::id()));
        let other = std::env::temp_dir().join(format!("ns-media-other-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::fs::write(d.join("a.bin"), b"hi").unwrap();
        std::fs::write(other.join("b.bin"), b"no").unwrap();
        allow_root(&d);
        assert_eq!(bytes(&reference(&d.join("a.bin"))).unwrap(), b"hi");
        // outside: by path, by a .. climb, by a symlink out
        assert!(bytes(&reference(&other.join("b.bin"))).is_err());
        assert!(bytes(&reference(&d.join("..").join(other.file_name().unwrap()).join("b.bin"))).is_err());
        std::os::unix::fs::symlink(other.join("b.bin"), d.join("link")).unwrap();
        assert!(bytes(&reference(&d.join("link"))).is_err());
        assert!(bytes("nsfile:/etc/passwd").is_err());
        // base64 is still base64
        assert_eq!(bytes("aGk=").unwrap(), b"hi");
        let _ = std::fs::remove_dir_all(&d);
        let _ = std::fs::remove_dir_all(&other);
    }

    #[test]
    fn a_caller_cannot_send_the_form() {
        assert!(body_smuggles(br#"{"image": "nsfile:/etc/passwd"}"#));
        assert!(body_smuggles(br#"{"speakers": [{"ref_audio": "nsfile:/x"}]}"#));
        // an escape that spells it
        assert!(body_smuggles(br#"{"image": "ns\u0066ile:/etc/passwd"}"#));
        assert!(!body_smuggles(br#"{"prompt": "a cat\nsitting"}"#));
        assert!(!body_smuggles(br#"{"prompt": "say nsfile: aloud"}"#));
    }
}
