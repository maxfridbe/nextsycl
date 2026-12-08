//! The first blob routes, kept as a deprecated facade over the same store (docs/api/blob.md, "Deprecated routes"):
//! clients written against 41a5677d keep working while they move to the POST methods (blob.rs).
//!
//! - `POST|PUT /rpc/blob`: = blob.upload, but 201 Created (200 when the store had the bytes) and `Location`.
//! - `GET|HEAD /rpc/blob/<id>`: = blob.download, with HTTP `Range` (206, 416) in place of offset and length.
//! - `DELETE /rpc/blob/<id>`: = blob.delete.
//!
//! Real HTTP statuses (the error bodies are still the /rpc envelope), as they were. Every answer says it is deprecated:
//! `Deprecation: true`, `Link: </rpc/blob.METHOD>; rel="successor-version"` and a `Warning: 299` naming the method to
//! use. No new behaviour goes here, and nothing else may name these paths; the routes leave with removal step R2.

use std::io::Write;
use std::sync::Arc;

use serde_json::json;

use super::blob::{ingest, stream, valid_id, Meta};
use super::Home;
use crate::http::{self, Conn, Request};

/// Whether a /rpc path is one of the deprecated routes: `/rpc/blob` or `/rpc/blob/<anything>` (never blob.<method>)
pub(super) fn is_legacy(path: &str) -> bool {
    path.strip_prefix("/rpc/blob").is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// The headers that mark an answer deprecated, pointing at the method that replaces the route
fn deprecated(successor: &str) -> String {
    format!("Deprecation: true\r\nLink: </rpc/{successor}>; rel=\"successor-version\"\r\nWarning: 299 - \"deprecated route: use POST /rpc/{successor}\"\r\n")
}

/// A byte range of a GET: the whole file, one part (first, last), or none that fits
#[derive(Debug, PartialEq)]
pub(super) enum Span {
    Whole,
    Part(u64, u64),
    Unsatisfiable,
}

/// The first range of a `Range: bytes=...` header, read as HTTP reads it (a range that does not parse is the whole file)
pub(super) fn span(range: Option<&str>, len: u64) -> Span {
    let Some(spec) = range.and_then(|v| v.strip_prefix("bytes=")).and_then(|s| s.split(',').next()) else { return Span::Whole };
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

/// A GET or HEAD of a blob: the whole file or one range, streamed; the status sent
fn send_ranged(w: &mut impl Write, m: &Meta, range: Option<&str>, only_head: bool) -> u16 {
    let ascii_name = if !m.name.is_empty() && m.name.is_ascii() && !m.name.contains('"') && !m.name.contains(['\r', '\n']) { format!("X-Blob-Name: {}\r\n", m.name) } else { String::new() };
    let common = format!("Content-Type: {}\r\nAccept-Ranges: bytes\r\nX-Blob-Id: {}\r\n{ascii_name}{}Cache-Control: private, no-cache\r\nConnection: close\r\n",
                         m.ctype, m.id, deprecated("blob.download"));
    let (st, from, to, extra) = match span(range, m.size) {
        Span::Whole => (200, 0, m.size.saturating_sub(1), String::new()),
        Span::Part(a, z) => (206, a, z, format!("Content-Range: bytes {a}-{z}/{}\r\n", m.size)),
        Span::Unsatisfiable => {
            let _ = write!(w, "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{}\r\nContent-Length: 0\r\n{common}\r\n", m.size);
            let _ = w.flush();
            return 416;
        }
    };
    let n = if m.size == 0 { 0 } else { to - from + 1 };
    let _ = write!(w, "HTTP/1.1 {st} {}\r\n{common}{extra}Content-Length: {n}\r\n\r\n", http::reason(st));
    stream(w, &m.path, from, if only_head { 0 } else { n });
    st
}

impl Home {
    /// POST/PUT /rpc/blob, GET/HEAD/DELETE /rpc/blob/<id> (deprecated): real HTTP statuses, the error bodies the /rpc envelope
    pub(super) fn blob_legacy(self: &Arc<Self>, s: &mut Conn, req: &Request) {
        let id = req.path.strip_prefix("/rpc/blob").unwrap_or("").trim_matches('/');
        let successor = match (req.method.as_str(), id) {
            (_, "") => "blob.upload",
            ("DELETE", _) => "blob.delete",
            _ => "blob.download",
        };
        let dep = deprecated(successor);
        let fail = |s: &mut Conn, st: u16, code: &str, m: String, extra: &str| {
            let body = json!({"ok": false, "error": super::api::rpc_error("blob", st, Some(code), &m)}).to_string();
            let _ = write!(s, "HTTP/1.1 {st} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{dep}{extra}Connection: close\r\n\r\n{body}", http::reason(st), body.len());
            let _ = s.flush();
        };
        if !self.authorized(req) {
            return fail(s, 401, "unauthorized", "Authorization: Bearer <token> (the token is on the page's API tab)".into(), "WWW-Authenticate: Bearer\r\n");
        }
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
                        let _ = write!(s, "HTTP/1.1 {st} {why}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nX-Blob-Id: {}\r\nLocation: /rpc/blob/{}\r\n{dep}Connection: close\r\n\r\n{body}",
                                       body.len(), m.id, m.id);
                        let _ = s.flush();
                    }
                    Err((st, code, m)) => fail(s, st, code, m, ""),
                }
            }
            (_, "") => fail(s, 405, "method_not_allowed", "POST /rpc/blob.upload the file's raw bytes".into(), "Allow: POST, PUT\r\n"),
            (_, id) if !valid_id(id) => fail(s, 404, "not_found", format!("no blob {id}"), ""),
            ("GET" | "HEAD", id) => match store.get(id) {
                Some(m) => {
                    send_ranged(s, &m, http::header(&req.head, "range").as_deref(), req.method == "HEAD");
                }
                None => fail(s, 404, "not_found", format!("no blob {id}"), ""),
            },
            ("DELETE", id) => match store.delete(id) {
                Ok(true) => {
                    let body = json!({"ok": true, "result": {"deleted": [id]}}).to_string();
                    let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{dep}Connection: close\r\n\r\n{body}", body.len());
                    let _ = s.flush();
                }
                Ok(false) => fail(s, 404, "not_found", format!("no blob {id}"), ""),
                Err((st, m)) => fail(s, st, "internal", m, ""),
            },
            _ => fail(s, 405, "method_not_allowed", "POST /rpc/blob.download {id} (or blob.delete)".into(), "Allow: GET, HEAD, DELETE\r\n"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_old_paths_are_legacy() {
        for p in ["/rpc/blob", "/rpc/blob/", "/rpc/blob/0123456789abcdef0123456789abcdef"] {
            assert!(is_legacy(p), "{p}");
        }
        for p in ["/rpc/blob.upload", "/rpc/blob.download", "/rpc/blob.stat", "/rpc/blobs", "/rpc/image.generate"] {
            assert!(!is_legacy(p), "{p}");
        }
    }

    #[test]
    fn ranges_are_read_as_http_reads_them() {
        assert_eq!(span(None, 100), Span::Whole);
        assert_eq!(span(Some("bytes=0-9"), 100), Span::Part(0, 9));
        assert_eq!(span(Some("bytes=90-"), 100), Span::Part(90, 99));
        assert_eq!(span(Some("bytes=-10"), 100), Span::Part(90, 99));
        assert_eq!(span(Some("bytes=50-500"), 100), Span::Part(50, 99));
        assert_eq!(span(Some("bytes=100-"), 100), Span::Unsatisfiable);
        assert_eq!(span(Some("items=0-9"), 100), Span::Whole);
    }

    #[test]
    fn every_answer_names_the_method_that_replaces_it() {
        let h = deprecated("blob.download");
        assert!(h.contains("Deprecation: true\r\n") && h.contains("</rpc/blob.download>; rel=\"successor-version\"") && h.contains("Warning: 299"), "{h}");
    }
}
