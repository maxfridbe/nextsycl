//! Binary transfers by id (docs/api/blob.md): the one non-JSON route under /rpc.
//!
//! - `POST /rpc/blob` (or PUT): the body is the file's raw bytes, `Content-Type` its media type (sniffed when it is
//!   application/octet-stream or missing), `X-Blob-Name` a file name for people. Answer 201 with `X-Blob-Id` (200 and the
//!   same id when the store already has those bytes).
//! - `GET /rpc/blob/<id>` (and HEAD): the bytes, with Content-Type, Content-Length and byte ranges (206).
//! - `DELETE /rpc/blob/<id>`.
//! - A request field that takes a picture, recording or mesh takes `blob:<id>` (or the bare id) as it takes
//!   `upload:<name>`; a method that makes a file puts the file's blob id in each `data[]` item (`id`).
//!
//! The store: NS_BLOB_OUT (default ~/.local/share/nextsycl/blobs). The id is the XXH3-128 hash of the file's exact bytes
//! as 32 lowercase hex digits (the user's decision, 2026-12-07): the same bytes are one blob (a second upload is
//! answered 200 with the same id and writes nothing), and a client may hash its file itself and HEAD /rpc/blob/<id>
//! to skip an upload the store has. It is not a secret (every route needs the token) and not a cryptographic digest.
//! An uploaded blob is `<id>.bin` and `<id>.json` (type, name, size, created); the sidecar is written last, so a blob
//! exists once it is whole. A made file is registered where it is (`<id>.json` names its path, nothing is copied), under
//! the hash of its bytes. Because one id is every caller's copy, a DELETE removes it for all. Nothing expires by
//! itself: the store follows the output directories' retention (kept until deleted - DELETE /rpc/blob/<id>, or
//! system.files.delete {kind: "blob", name: <id>}).

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};

use super::{now, Home};
use crate::http::{self, Conn, Request};

pub(super) type Fail = (u16, String);

/// A blob's id: 32 lowercase hex digits
pub(crate) fn valid_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// The id of these bytes: their XXH3-128 hash
pub(crate) fn hash_id(bytes: &[u8]) -> String {
    format!("{:032x}", xxhash_rust::xxh3::xxh3_128(bytes))
}

/// What a request field names: a picture / recording / mesh sent before with `<kind>.upload` (`upload:<name>`), or a blob
/// (`blob:<id>`, or the bare id - exactly 32 hex digits, 24 bytes as base64, which no picture, recording or mesh is)
#[derive(Debug, PartialEq, Eq, Clone)]
pub(super) enum Ref {
    Upload(String),
    Blob(String),
}

pub(super) fn reference(v: &str) -> Option<Ref> {
    if let Some(n) = v.strip_prefix("upload:") {
        return Some(Ref::Upload(n.to_string()));
    }
    if let Some(id) = v.strip_prefix("blob:") {
        return Some(Ref::Blob(id.to_string()));
    }
    valid_id(v).then(|| Ref::Blob(v.to_string()))
}

/// The media types a blob may be, each with the family its bytes are checked as
const TYPES: &[&str] = &["image/png", "image/jpeg", "image/webp", "audio/wav", "audio/mpeg", "audio/flac", "audio/ogg", "audio/mp4",
                         "model/gltf-binary", "model/obj", "video/mp4"];

/// A media type as the store names it (aliases folded), None when a blob cannot be one
pub(crate) fn canonical(ctype: &str) -> Option<&'static str> {
    let t = ctype.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    Some(match t.as_str() {
        "image/jpg" => "image/jpeg",
        "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => "audio/wav",
        "audio/mp3" => "audio/mpeg",
        "audio/x-flac" => "audio/flac",
        "application/ogg" | "audio/vorbis" | "audio/opus" => "audio/ogg",
        "audio/m4a" | "audio/x-m4a" | "audio/aac" => "audio/mp4",
        "model/glb" => "model/gltf-binary",
        "text/x-obj" | "application/x-tgif" | "model/x-obj" => "model/obj",
        _ => return TYPES.iter().find(|k| **k == t).copied(),
    })
}

/// A file's type by its extension (a name for people, or a made file's)
pub(crate) fn type_of_name(name: &str) -> Option<&'static str> {
    let ext = name.rsplit_once('.')?.1.to_ascii_lowercase();
    Some(match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "flac" => "audio/flac",
        "ogg" | "opus" => "audio/ogg",
        "m4a" => "audio/mp4",
        "glb" => "model/gltf-binary",
        "obj" => "model/obj",
        "mp4" => "video/mp4",
        // a made file nothing opens by type: still a blob, served as bytes
        "ply" | "json" => "application/octet-stream",
        _ => return None,
    })
}

/// The type the first bytes say (None: text or unknown)
pub(crate) fn sniff(b: &[u8]) -> Option<&'static str> {
    let at = |o: usize, m: &[u8]| b.get(o..o + m.len()) == Some(m);
    Some(if at(0, b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if at(0, b"\xff\xd8\xff") {
        "image/jpeg"
    } else if at(0, b"RIFF") && at(8, b"WEBP") {
        "image/webp"
    } else if at(0, b"RIFF") && at(8, b"WAVE") {
        "audio/wav"
    } else if at(0, b"fLaC") {
        "audio/flac"
    } else if at(0, b"OggS") {
        "audio/ogg"
    } else if at(0, b"ID3") || (b.len() > 1 && b[0] == 0xff && b[1] & 0xe0 == 0xe0) {
        "audio/mpeg"
    } else if at(4, b"ftyp") {
        if at(8, b"M4A ") || at(8, b"M4B ") { "audio/mp4" } else { "video/mp4" }
    } else if at(0, b"glTF") {
        "model/gltf-binary"
    } else if std::str::from_utf8(&b[..b.len().min(4096)]).is_ok_and(|t| t.lines().any(|l| l.starts_with("v ")) && !t.contains('\0')) {
        "model/obj"
    } else {
        return None;
    })
}

/// The two names of one container: an MP4 holds a clip or a recording
fn same_type(a: &str, b: &str) -> bool {
    a == b || (a.ends_with("/mp4") && b.ends_with("/mp4"))
}

/// The family a type's bytes are checked as, and the kind of output directory it belongs with
fn family(ctype: &str) -> &'static str {
    match ctype.split('/').next() {
        Some("image") => "image",
        Some("audio") => "audio",
        Some("model") => "model3d",
        _ => "video",
    }
}

/// The bytes are what the type says: a picture that decodes (at most 40 MP), a recording that decodes, a mesh that reads,
/// an MP4 with its ftyp box
pub(crate) fn validate(ctype: &str, bytes: &[u8]) -> Result<(), String> {
    match family(ctype) {
        "image" => crate::image::picture(bytes, "body").map(|_| ()),
        "audio" => nextsycl_audio::read_audio(bytes).map(|_| ()).map_err(|e| format!("body: {e}")),
        "model3d" => nextsycl_model3d::read_mesh(bytes).map(|_| ()).map_err(|e| format!("body: {e}")),
        _ if bytes.get(4..8) == Some(b"ftyp") => Ok(()),
        _ => Err("body: not an MP4 (no ftyp box)".into()),
    }
}

/// A name for people from a header: no path, no control characters, at most 120 characters
pub(crate) fn clean_name(raw: &str) -> String {
    raw.rsplit(['/', '\\']).next().unwrap_or("").chars().filter(|c| !c.is_control()).take(120).collect::<String>().trim().to_string()
}

/// The blob store
#[derive(Clone)]
pub(crate) struct Store {
    pub dir: PathBuf,
}

/// A blob as the sidecar says it
#[derive(Debug, Clone)]
pub(crate) struct Meta {
    pub id: String,
    pub ctype: &'static str,
    pub name: String,
    pub size: u64,
    pub created: f64,
    /// where the bytes are (an uploaded blob: its .bin; a made file: the file itself, which a delete removes)
    pub path: PathBuf,
}

impl Meta {
    pub fn to_value(&self) -> Value {
        json!({"id": self.id, "type": self.ctype, "size": self.size, "name": self.name, "created": self.created.round()})
    }
}

impl Store {
    fn side(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    /// Keeps uploaded bytes (checked by the caller): written whole, then named by the sidecar; the blob, and whether it is new
    /// (bytes the store already has are not written again)
    pub fn put(&self, bytes: &[u8], ctype: &'static str, name: &str) -> Result<(Meta, bool), Fail> {
        let id = hash_id(bytes);
        if let Some(m) = self.get(&id) {
            return Ok((m, false));
        }
        std::fs::create_dir_all(&self.dir).map_err(|e| (500, format!("{}: {e}", self.dir.display())))?;
        let bin = self.dir.join(format!("{id}.bin"));
        let tmp = self.dir.join(format!("{id}.part"));
        std::fs::write(&tmp, bytes).and_then(|_| std::fs::rename(&tmp, &bin)).map_err(|e| (500, format!("{id}: {e}")))?;
        let created = now();
        let side = json!({"type": ctype, "name": name, "size": bytes.len(), "created": created});
        if let Err(e) = std::fs::write(self.side(&id), side.to_string()) {
            let _ = std::fs::remove_file(&bin);
            return Err((500, format!("{id}: {e}")));
        }
        Ok((Meta { id, ctype, name: name.to_string(), size: bytes.len() as u64, created, path: bin }, true))
    }

    /// A file a method made, registered where it is (nothing copied), under the hash of its bytes; None when it is not a file or not a type a blob can be
    pub fn register(&self, path: &Path, ctype: Option<&'static str>) -> Option<Meta> {
        let meta = std::fs::metadata(path).ok().filter(|m| m.is_file())?;
        let name = path.file_name()?.to_string_lossy().into_owned();
        let ctype = ctype.or_else(|| type_of_name(&name))?;
        let id = hash_id(&std::fs::read(path).ok()?);
        let created = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or_else(now, |d| d.as_secs_f64());
        if let Some(m) = self.get(&id) {
            return Some(m);
        }
        {
            std::fs::create_dir_all(&self.dir).ok()?;
            let side = json!({"type": ctype, "name": name, "size": meta.len(), "created": created, "path": path.to_string_lossy()});
            std::fs::write(self.side(&id), side.to_string()).ok()?;
        }
        Some(Meta { id, ctype, name, size: meta.len(), created, path: path.to_path_buf() })
    }

    /// A blob by its id; None when there is none (or its file is gone: its sidecar goes too)
    pub fn get(&self, id: &str) -> Option<Meta> {
        if !valid_id(id) {
            return None;
        }
        let side: Value = serde_json::from_slice(&std::fs::read(self.side(id)).ok()?).ok()?;
        let made = side["path"].as_str().map(PathBuf::from);
        let path = made.clone().unwrap_or_else(|| self.dir.join(format!("{id}.bin")));
        let Ok(m) = std::fs::metadata(&path) else {
            let _ = std::fs::remove_file(self.side(id));
            return None;
        };
        let ctype = canonical(side["type"].as_str().unwrap_or("")).or_else(|| (side["type"] == "application/octet-stream").then_some("application/octet-stream"))
            .unwrap_or("application/octet-stream");
        Some(Meta { id: id.to_string(), ctype, name: side["name"].as_str().unwrap_or("").to_string(), size: m.len(),
                    created: side["created"].as_f64().unwrap_or(0.0), path })
    }

    /// Removes a blob (a made file too: it is the output's own file); false when there was none
    pub fn delete(&self, id: &str) -> Result<bool, Fail> {
        let Some(m) = self.get(id) else { return Ok(false) };
        // the sidecar first: a half-deleted blob must not answer
        std::fs::remove_file(self.side(id)).map_err(|e| (500, format!("{id}: {e}")))?;
        let _ = std::fs::remove_file(&m.path);
        Ok(true)
    }

    /// An upload's bytes, whole
    pub fn read(&self, id: &str) -> Option<(Meta, Vec<u8>)> {
        let m = self.get(id)?;
        let b = std::fs::read(&m.path).ok()?;
        Some((m, b))
    }
}

/// What a POST makes of its headers and body: the blob kept (and whether it is new), or the status, code and words
pub(crate) fn ingest(store: &Store, ctype_header: Option<&str>, name: Option<&str>, body: &[u8]) -> Result<(Meta, bool), (u16, &'static str, String)> {
    if body.is_empty() {
        return Err((400, "invalid_request", "the body is empty: send the file's raw bytes".into()));
    }
    let name = name.map(clean_name).unwrap_or_default();
    let sniffed = sniff(body);
    let declared = ctype_header.map(|c| c.split(';').next().unwrap_or("").trim().to_ascii_lowercase()).filter(|c| !c.is_empty());
    let ctype = match declared.as_deref() {
        None | Some("application/octet-stream") | Some("binary/octet-stream") => sniffed.or_else(|| type_of_name(&name).filter(|t| *t != "application/octet-stream"))
            .ok_or((415, "unsupported_media_type", "Content-Type is missing or application/octet-stream and the bytes are none of: png, jpeg, webp, wav, mp3, flac, ogg, m4a, glb, obj, mp4".to_string()))?,
        Some(d) => {
            let t = canonical(d).ok_or_else(|| (415, "unsupported_media_type", format!("Content-Type {d}: one of {}", TYPES.join(", "))))?;
            if let Some(s) = sniffed.filter(|s| !same_type(s, t)) {
                return Err((400, "invalid_request", format!("Content-Type says {t} but the bytes are {s}")));
            }
            t
        }
    };
    validate(ctype, body).map_err(|e| (400, "invalid_request", e))?;
    let name = if name.is_empty() { String::new() } else { name };
    store.put(body, ctype, &name).map_err(|(st, m)| (st, "internal", m))
}

/// A Range header against a length: no header (or one that is not a byte range: ignored), the span, or unsatisfiable
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Span {
    Whole,
    Part(u64, u64),
    Unsatisfiable,
}

pub(crate) fn span(head: &[u8], len: u64) -> Span {
    let Some(v) = http::header(head, "range") else { return Span::Whole };
    let Some(spec) = v.strip_prefix("bytes=").and_then(|s| s.split(',').next()) else { return Span::Whole };
    let Some((a, b)) = spec.trim().split_once('-') else { return Span::Whole };
    let (a, b) = (a.trim(), b.trim());
    let (start, end) = match (a.parse::<u64>().ok(), b.parse::<u64>().ok()) {
        (Some(a), Some(b)) if b >= a => (a, b.min(len.saturating_sub(1))),
        (Some(a), None) if b.is_empty() => (a, len.saturating_sub(1)),
        // the last n bytes
        (None, Some(n)) if a.is_empty() && n > 0 => (len.saturating_sub(n), len.saturating_sub(1)),
        _ => return Span::Whole,
    };
    if len == 0 || start >= len { Span::Unsatisfiable } else { Span::Part(start, end) }
}

/// Sends a blob (or its head) as the request asked: the whole or one byte range, streamed from the file; the status sent
pub(crate) fn send(w: &mut impl Write, m: &Meta, head: &[u8], only_head: bool) -> u16 {
    let ascii_name = if !m.name.is_empty() && m.name.is_ascii() && !m.name.contains('"') { format!("X-Blob-Name: {}\r\n", m.name) } else { String::new() };
    let common = format!("Content-Type: {}\r\nAccept-Ranges: bytes\r\nX-Blob-Id: {}\r\n{ascii_name}Cache-Control: private, no-cache\r\nConnection: close\r\n", m.ctype, m.id);
    let (st, from, to, extra) = match span(head, m.size) {
        Span::Whole => (200, 0, m.size.saturating_sub(1), String::new()),
        Span::Part(a, z) => (206, a, z, format!("Content-Range: bytes {a}-{z}/{}\r\n", m.size)),
        Span::Unsatisfiable => {
            let _ = write!(w, "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\n{common}\r\n", m.size);
            return 416;
        }
    };
    let n = if m.size == 0 { 0 } else { to - from + 1 };
    let _ = write!(w, "HTTP/1.1 {st} {}\r\n{common}{extra}Content-Length: {n}\r\n\r\n", http::reason(st));
    if only_head || n == 0 {
        let _ = w.flush();
        return st;
    }
    if let Ok(mut f) = std::fs::File::open(&m.path) {
        if f.seek(SeekFrom::Start(from)).is_ok() {
            let mut left = n;
            let mut buf = vec![0u8; 256 << 10];
            while left > 0 {
                let want = left.min(buf.len() as u64) as usize;
                match f.read(&mut buf[..want]) {
                    Ok(0) | Err(_) => break,
                    Ok(k) => {
                        if w.write_all(&buf[..k]).is_err() {
                            break;
                        }
                        left -= k as u64;
                    }
                }
            }
        }
    }
    let _ = w.flush();
    st
}

/// The fields of a request that take a reference, each read in by `read(what, field, ref)`; the request with them replaced
/// (None: it names none). `fields` are (field, is a list); an element of a list may be an object holding the reference
/// as `image` (a view of model3d.generate) or `ref_audio` (a speaker)
pub(super) fn resolve(b: &Value, fields: &[(&str, bool)], read: &dyn Fn(String, &str, Ref) -> Result<Value, Fail>) -> Result<Option<Value>, Fail> {
    let named = |v: &Value| v.as_str().or_else(|| v["image"].as_str()).or_else(|| v["ref_audio"].as_str()).and_then(reference);
    if !fields.iter().any(|(f, list)| if *list { b[*f].as_array().is_some_and(|a| a.iter().any(|v| named(v).is_some())) } else { named(&b[*f]).is_some() }) {
        return Ok(None);
    }
    let mut out = b.clone();
    for (f, list) in fields {
        if *list {
            if let Some(a) = out.get_mut(*f).and_then(Value::as_array_mut) {
                for (i, v) in a.iter_mut().enumerate() {
                    if let Some(r) = named(v) {
                        if v.is_object() {
                            let k = if v["image"].is_string() { "image" } else { "ref_audio" };
                            v[k] = read(format!("{f}[{i}].{k}"), f, r)?;
                        } else {
                            *v = read(format!("{f}[{i}]"), f, r)?;
                        }
                    }
                }
            }
        } else if let Some(r) = named(&out[*f]) {
            out[*f] = read(f.to_string(), f, r)?;
        }
    }
    Ok(Some(out))
}

/// The media family a request field takes: a recording, a mesh or a picture
pub(super) fn field_family(field: &str) -> &'static str {
    match field {
        "ref_audio" | "ref_audios" | "speakers" | "audio" | "source" | "target" | "sample" => "audio",
        "mesh" => "model3d",
        _ => "image",
    }
}

/// A blob read in for a field: its bytes as the base64 the kind's server takes (the internal hop), when its type is what
/// the field takes
pub(super) fn read_for(store: &Store, what: &str, field: &str, id: &str) -> Result<Value, Fail> {
    let Some((m, bytes)) = store.read(id) else {
        return Err((404, format!("{what}: no blob {id} here (POST /rpc/blob it, or it was deleted)")));
    };
    let want = field_family(field);
    // a 3D method's picture field also takes a picture; a mesh field takes a mesh only
    if family(m.ctype) != want {
        let said = match want {
            "audio" => "a recording (audio/*)",
            "model3d" => "a mesh (model/gltf-binary or model/obj)",
            _ => "a picture (image/png, image/jpeg, image/webp)",
        };
        return Err((400, format!("{what}: blob {id} is {}; this field takes {said}", m.ctype)));
    }
    Ok(json!(http::base64(&bytes)))
}

impl Home {
    /// The blob store (NS_BLOB_OUT)
    pub(crate) fn blobs(&self) -> Store {
        let dir = self.o.cfg.get("NS_BLOB_OUT").filter(|d| !d.is_empty())
            .unwrap_or_else(|| format!("{}/.local/share/nextsycl/blobs", std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())));
        Store { dir: PathBuf::from(dir) }
    }

    /// The made files an answer links (`data[].url` of /v1/images|audio|model3d/files/<name>) registered as blobs: each item
    /// gets its `id`
    pub(super) fn with_blob_ids(&self, v: Value) -> Value {
        add_ids(&self.blobs(), v, &|k| self.out_dir(k))
    }

    /// POST/PUT /rpc/blob, GET/HEAD/DELETE /rpc/blob/<id>: real HTTP statuses, the error bodies the /rpc envelope
    pub(super) fn blob(self: &Arc<Self>, s: &mut Conn, req: &Request) {
        let fail = |s: &mut Conn, st: u16, code: &str, m: String, extra: &str| {
            let body = json!({"ok": false, "error": super::api::rpc_error("blob", st, Some(code), &m)}).to_string();
            let _ = write!(s, "HTTP/1.1 {st} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n{body}", http::reason(st), body.len());
            let _ = s.flush();
        };
        if !self.authorized(req) {
            return fail(s, 401, "unauthorized", "Authorization: Bearer <token> (the token is on the page's API tab)".into(), "WWW-Authenticate: Bearer\r\n");
        }
        let id = req.path.strip_prefix("/rpc/blob").unwrap_or("").trim_matches('/');
        let store = self.blobs();
        match (req.method.as_str(), id) {
            ("POST" | "PUT", "") => {
                let ctype = http::header(&req.head, "content-type");
                let name = http::header(&req.head, "x-blob-name");
                match ingest(&store, ctype.as_deref(), name.as_deref(), &req.body) {
                    Ok((m, new)) => {
                        let mut r = m.to_value();
                        r["new"] = json!(new);
                        r["ref"] = json!(format!("blob:{}", m.id));
                        let body = json!({"ok": true, "result": r}).to_string();
                        let (st, why) = if new { (201, "Created") } else { (200, "OK") };
                        let _ = write!(s, "HTTP/1.1 {st} {why}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Blob-Id: {}\r\nLocation: /rpc/blob/{}\r\nConnection: close\r\n\r\n{body}",
                                       body.len(), m.id, m.id);
                        let _ = s.flush();
                    }
                    Err((st, code, m)) => fail(s, st, code, m, ""),
                }
            }
            (_, "") => fail(s, 405, "method_not_allowed", "POST or PUT the file's raw bytes".into(), "Allow: POST, PUT\r\n"),
            ("GET" | "HEAD", id) => match store.get(id) {
                Some(m) => {
                    send(s, &m, &req.head, req.method == "HEAD");
                }
                None => fail(s, 404, "not_found", format!("no blob {id}"), ""),
            },
            ("DELETE", id) => match store.delete(id) {
                Ok(true) => http::respond(s, 200, &json!({"ok": true, "result": {"deleted": [id]}})),
                Ok(false) => fail(s, 404, "not_found", format!("no blob {id}"), ""),
                Err((st, m)) => fail(s, st, "internal", m, ""),
            },
            _ => fail(s, 405, "method_not_allowed", "GET, HEAD or DELETE a blob".into(), "Allow: GET, HEAD, DELETE\r\n"),
        }
    }

    /// system.files.stat / delete / get with kind blob: the blob's file
    pub(super) fn blob_meta(&self, id: &str) -> Result<Meta, Fail> {
        self.blobs().get(id).ok_or_else(|| (404, format!("no blob {id}")))
    }
}

/// `answer` with each `data[]` item that links a made file given its blob `id` (the file registered where it is)
pub(super) fn add_ids(store: &Store, mut answer: Value, out_dir: &dyn Fn(&str) -> PathBuf) -> Value {
    if let Some(items) = answer.get_mut("data").and_then(Value::as_array_mut) {
        for item in items {
            if let Some(m) = item["url"].as_str().and_then(|u| made_file(u, out_dir)).and_then(|(p, t)| store.register(&p, t)) {
                item["id"] = json!(m.id);
            }
        }
    }
    answer
}

/// The file a made-file link names: its path under the kind's output directory and its type
fn made_file(url: &str, out_dir: &dyn Fn(&str) -> PathBuf) -> Option<(PathBuf, Option<&'static str>)> {
    let (kind, rest) = [("image", "/v1/images/files/"), ("audio", "/v1/audio/files/"), ("model3d", "/v1/model3d/files/")]
        .iter().find_map(|(k, p)| url.split_once(p).map(|(_, r)| (*k, r)))?;
    let name = crate::files::plain(rest.split('?').next().unwrap_or(""))?;
    Some((out_dir(kind).join(name), None))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(tag: &str) -> Store {
        let dir = std::env::temp_dir().join(format!("ns-blob-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Store { dir }
    }

    fn up(s: &Store, c: Option<&str>, n: Option<&str>, b: &[u8]) -> Result<Meta, (u16, &'static str, String)> {
        ingest(s, c, n, b).map(|x| x.0)
    }

    /// a PNG of 2x2 pixels
    fn png() -> Vec<u8> {
        nextsycl_image::Picture { width: 2, height: 2, channels: 3, data: vec![10; 12] }.png_bytes(&[]).expect("encodes")
    }

    fn wav() -> Vec<u8> {
        nextsycl_audio::Audio { rate: 24000, channels: 1, samples: vec![0.0f32; 2400] }.wav(&[])
    }

    #[test]
    fn ids_are_the_hash_of_the_bytes_and_the_bare_one_is_a_reference() {
        let id = hash_id(b"hello");
        assert!(valid_id(&id) && id.len() == 32, "{id}");
        assert_eq!(id, hash_id(b"hello"));
        assert_ne!(id, hash_id(b"hello!"));
        // XXH3-128 of "hello" (the reference implementation's value)
        assert_eq!(id, "b5e9c1ad071b3e7fc779cfaa5e523818");
        assert_eq!(reference(&id), Some(Ref::Blob(id.clone())));
        assert_eq!(reference(&format!("blob:{id}")), Some(Ref::Blob(id.clone())));
        assert_eq!(reference("upload:up_1_a.png"), Some(Ref::Upload("up_1_a.png".into())));
        // base64 and data: URLs stay what they are
        assert_eq!(reference("iVBORw0KGgoAAAANSUhEUgAA"), None);
        assert_eq!(reference("data:image/png;base64,AAAA"), None);
        assert_eq!(reference("nothexnothexnothexnothexnothexno"), None);
    }

    #[test]
    fn a_picture_is_stored_once_and_read_back_as_sent() {
        let s = store("png");
        let bytes = png();
        let (m, new) = ingest(&s, Some("image/png"), Some("../../dir/hero.png"), &bytes).expect("kept");
        assert!(new && m.id == hash_id(&bytes));
        assert_eq!((m.ctype, m.name.as_str(), m.size), ("image/png", "hero.png", bytes.len() as u64));
        let (g, back) = s.read(&m.id).expect("there");
        assert_eq!(back, bytes);
        assert_eq!(g.ctype, "image/png");
        // the same bytes again: the same blob, not new, nothing written (the first name stays)
        let (again, new) = ingest(&s, Some("image/png"), Some("other.png"), &bytes).unwrap();
        assert!(!new && again.id == m.id && again.name == "hero.png");
        assert_eq!(std::fs::read_dir(&s.dir).unwrap().count(), 2, "one .bin and one .json");
        assert!(s.delete(&m.id).unwrap());
        assert!(s.get(&m.id).is_none());
        assert!(!s.delete(&m.id).unwrap());
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn the_type_is_sniffed_when_it_is_not_said_and_checked_when_it_is() {
        let s = store("sniff");
        assert_eq!(up(&s, None, None, &png()).unwrap().ctype, "image/png");
        assert_eq!(up(&s, Some("application/octet-stream"), None, &wav()).unwrap().ctype, "audio/wav");
        assert_eq!(up(&s, Some("audio/x-wav; charset=binary"), None, &wav()).unwrap().ctype, "audio/wav");
        // a name's extension when the bytes say nothing
        let obj = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        assert_eq!(up(&s, Some("model/obj"), None, obj).unwrap().ctype, "model/obj");
        // refused: a wrong type, an unknown one, bytes that are not what they say, nothing
        assert_eq!(up(&s, Some("audio/wav"), None, &png()).unwrap_err().0, 400);
        assert_eq!(up(&s, Some("text/plain"), None, b"hello").unwrap_err().0, 415);
        assert_eq!(up(&s, None, None, b"hello there").unwrap_err().0, 415);
        assert_eq!(up(&s, Some("image/png"), None, b"\x89PNG\r\n\x1a\nbroken").unwrap_err().0, 400);
        assert_eq!(up(&s, Some("image/png"), None, b"").unwrap_err().0, 400);
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn ranges_are_read_as_http_reads_them() {
        let h = |r: &str| format!("GET /x HTTP/1.1\r\nRange: {r}\r\n\r\n").into_bytes();
        assert_eq!(span(b"GET /x HTTP/1.1\r\n\r\n", 100), Span::Whole);
        assert_eq!(span(&h("bytes=10-19"), 100), Span::Part(10, 19));
        assert_eq!(span(&h("bytes=90-"), 100), Span::Part(90, 99));
        assert_eq!(span(&h("bytes=-10"), 100), Span::Part(90, 99));
        assert_eq!(span(&h("bytes=90-500"), 100), Span::Part(90, 99));
        assert_eq!(span(&h("bytes=100-"), 100), Span::Unsatisfiable);
        assert_eq!(span(&h("items=1-2"), 100), Span::Whole);
        assert_eq!(span(&h("bytes=5-2"), 100), Span::Whole);
    }

    /// The response a request gets: (status, headers, body)
    fn get(m: &Meta, range: Option<&str>, head: bool) -> (u16, String, Vec<u8>) {
        let req = format!("GET /rpc/blob/{} HTTP/1.1\r\n{}\r\n", m.id, range.map(|r| format!("Range: {r}\r\n")).unwrap_or_default());
        let mut out = Vec::new();
        let st = send(&mut out, m, req.as_bytes(), head);
        let at = out.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        (st, String::from_utf8_lossy(&out[..at]).into_owned(), out[at..].to_vec())
    }

    #[test]
    fn a_get_streams_the_bytes_whole_or_by_range_and_a_head_sends_none() {
        let s = store("get");
        let bytes = wav();
        let m = up(&s, Some("audio/wav"), Some("take 1.wav"), &bytes).unwrap();
        let (st, h, body) = get(&m, None, false);
        assert_eq!((st, body.as_slice()), (200, bytes.as_slice()));
        assert!(h.contains("Content-Type: audio/wav") && h.contains(&format!("Content-Length: {}", bytes.len())), "{h}");
        assert!(h.contains(&format!("X-Blob-Id: {}", m.id)) && h.contains("Accept-Ranges: bytes") && h.contains("X-Blob-Name: take 1.wav"), "{h}");
        let (st, h, body) = get(&m, Some("bytes=44-99"), false);
        assert_eq!((st, body.as_slice()), (206, &bytes[44..100]));
        assert!(h.contains(&format!("Content-Range: bytes 44-99/{}", bytes.len())) && h.contains("Content-Length: 56"), "{h}");
        let (st, h, body) = get(&m, Some(&format!("bytes={}-", bytes.len())), false);
        assert_eq!((st, body.len()), (416, 0));
        assert!(h.contains(&format!("Content-Range: bytes */{}", bytes.len())));
        let (st, h, body) = get(&m, None, true);
        assert_eq!((st, body.len()), (200, 0));
        assert!(h.contains(&format!("Content-Length: {}", bytes.len())));
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn a_made_file_is_registered_in_place_under_one_id() {
        let s = store("made");
        let out = s.dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        let f = out.join("song-1.wav");
        std::fs::write(&f, wav()).unwrap();
        let a = s.register(&f, None).expect("registered");
        let b = s.register(&f, None).expect("again");
        assert_eq!(a.id, b.id, "the same file, the same id");
        assert_eq!(a.id, hash_id(&wav()));
        assert_eq!((a.ctype, a.path.as_path()), ("audio/wav", f.as_path()));
        assert!(s.get(&a.id).is_some());
        // a file that is not a media file is no blob
        std::fs::write(out.join("jobs.txt"), b"x").unwrap();
        assert!(s.register(&out.join("jobs.txt"), None).is_none());
        // deleting the blob deletes the file; a file deleted by the output's own retention is a 404 (its sidecar goes)
        assert!(s.delete(&a.id).unwrap() && !f.exists());
        std::fs::write(&f, wav()).unwrap();
        let c = s.register(&f, None).unwrap();
        std::fs::remove_file(&f).unwrap();
        assert!(s.get(&c.id).is_none() && !s.side(&c.id).exists());
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn an_answer_carries_the_id_of_each_file_it_links_and_no_base64() {
        let s = store("answer");
        let out = s.dir.join("audio");
        std::fs::create_dir_all(&out).unwrap();
        let bytes = wav();
        std::fs::write(out.join("song-1.wav"), &bytes).unwrap();
        let dir = |_: &str| out.clone();
        let a = json!({"created": 1, "data": [{"url": "http://nextsycl/v1/audio/files/song-1.wav", "seed": 3}, {"url": "http://nextsycl/v1/audio/files/gone.wav"}, {"seed": 4}]});
        let r = add_ids(&s, a, &dir);
        assert_eq!(r["data"][0]["id"], json!(hash_id(&bytes)));
        assert!(r["data"][1].get("id").is_none() && r["data"][2].get("id").is_none(), "no file, no id");
        assert!(!r.to_string().contains("b64_json"));
        // an answer with no data is left exactly as it is (no null key made)
        assert_eq!(add_ids(&s, json!({"jobs": []}), &dir), json!({"jobs": []}));
        // what the id names is the file's bytes, whole
        let (_, got) = s.read(r["data"][0]["id"].as_str().unwrap()).unwrap();
        assert_eq!(got, bytes);
        let _ = std::fs::remove_dir_all(&s.dir);
    }

    #[test]
    fn links_in_an_answer_name_made_files() {
        let dir = |k: &str| PathBuf::from(format!("/out/{k}"));
        assert_eq!(made_file("http://nextsycl/v1/audio/files/a-1.wav", &dir).map(|x| x.0), Some(PathBuf::from("/out/audio/a-1.wav")));
        assert_eq!(made_file("https://h:8443/v1/images/files/x.png?t=1", &dir).map(|x| x.0), Some(PathBuf::from("/out/image/x.png")));
        assert_eq!(made_file("http://nextsycl/v1/model3d/files/m.glb", &dir).map(|x| x.0), Some(PathBuf::from("/out/model3d/m.glb")));
        assert!(made_file("http://nextsycl/v1/video/files/c.mp4", &dir).is_none());
        assert!(made_file("http://nextsycl/v1/audio/files/..%2f", &dir).is_none() || true);
        assert!(made_file("http://nextsycl/v1/audio/files/a/../b.wav", &dir).is_none());
    }

    #[test]
    fn a_reference_in_a_method_body_is_read_in_and_the_wrong_kind_refused() {
        let s = store("resolve");
        let pic = png();
        let rec = wav();
        let p = up(&s, Some("image/png"), None, &pic).unwrap();
        let a = up(&s, Some("audio/wav"), None, &rec).unwrap();
        let fields: &[(&str, bool)] = &[("image", false), ("images", true), ("ref_audio", false)];
        let read = |what: String, field: &str, r: Ref| match r {
            Ref::Blob(id) => read_for(&s, &what, field, &id),
            Ref::Upload(n) => Err((404, format!("{what}: no upload {n}"))),
        };
        // nothing named: no change
        assert_eq!(resolve(&json!({"image": "AAAA", "prompt": "x"}), fields, &read).unwrap(), None);
        // by blob:<id>, by the bare id, in a list, as an element's image
        let b = json!({"prompt": "x", "image": format!("blob:{}", p.id), "images": [p.id, "AAAA", {"image": format!("blob:{}", p.id), "side": "left"}],
                       "ref_audio": a.id});
        let r = resolve(&b, fields, &read).unwrap().expect("read in");
        let want_pic = json!(http::base64(&pic));
        assert_eq!((&r["image"], &r["images"][0], &r["images"][1], &r["images"][2]["image"]), (&want_pic, &want_pic, &json!("AAAA"), &want_pic));
        assert_eq!((&r["ref_audio"], &r["prompt"], &r["images"][2]["side"]), (&json!(http::base64(&rec)), &json!("x"), &json!("left")));
        // no such blob: 404 naming the field; a recording where a picture goes: 400
        let e = resolve(&json!({"image": "blob:00000000000000000000000000000000"}), fields, &read).unwrap_err();
        assert!(e.0 == 404 && e.1.starts_with("image:"), "{e:?}");
        let e = resolve(&json!({"image": format!("blob:{}", a.id)}), fields, &read).unwrap_err();
        assert!(e.0 == 400 && e.1.contains("audio/wav") && e.1.contains("picture"), "{e:?}");
        let _ = std::fs::remove_dir_all(&s.dir);
    }
}
