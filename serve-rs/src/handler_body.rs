//! Reading a request's body: the size limits, the chunked decode, and the body validations the
//! routes share. The Rust counterpart of the pure half of `serve/handler_body.py` (`BadBody`,
//! `_size_text`, `_checked_max_tokens`, `_clean_log_token`, the chunked/Content-Length body rules).
//!
//! Deviations from the Python, documented:
//! - Python's `http.server` reads the socket by hand, so `_Deadline` (the per-read deadline),
//!   `_client_gone`/`_watch_client` (hang-up detection) and the wire framing all live there. The
//!   Rust HTTP stack (hyper/axum) decodes `Transfer-Encoding: chunked` transparently and ends the
//!   request when the client hangs up, so the production handler uses the stack's body extraction
//!   and body limit. The [`BodySource`] seam keeps the chunked decoder testable without a socket
//!   and preserves its exact semantics — the 413 before allocation, the trailer rules, the 400s —
//!   for any route that reads a body itself.
//! - The `TimeoutError`/`OSError` → `BadBody(408, "the request body stopped arriving")` mapping of
//!   Python's `_read`/`_readline` is the stack's job (a stalled connection ends the request);
//!   [`read_body`] surfaces a source error as it is.
//! - `Content-Length` header values arrive trimmed from the HTTP parser (hyper trims them), so
//!   the parse does not re-trim; Python's `int()` also accepts an internal `+` sign, which
//!   [`parse_chunk_size`] reproduces for chunk sizes.

use std::fmt;

use axum::http::HeaderMap;
use serde_json::Value;

/// A request body that cannot be read (malformed or oversized): the status and the sentence.
/// Python's `BadBody`.
#[derive(Debug, Clone, PartialEq)]
pub struct BadBody {
    /// The HTTP status the handler answers with (Python's `BadBody.status`).
    pub status: u16,
    /// The sentence the client reads.
    pub message: String,
}

impl BadBody {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

impl fmt::Display for BadBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BadBody {}

/// Wait before re-peeking a socket that still holds unread bytes (Python's `_UNREAD_BACKOFF_S`).
/// The Rust stack's equivalent lives with the connection watcher (p4-handler).
#[allow(dead_code)] // staged: the connection watcher (p4-handler) reads it
pub const UNREAD_BACKOFF_S: f64 = 0.5;

/// The whole time a request line and its headers have to arrive in, from the connection's start
/// (Python's `HTTP_HEAD_S`). They come before any authentication and a client has no reason to
/// send them slowly; the per-read deadline alone lets one that sends a byte per read hold its
/// connection for as long as it likes. The Rust stack enforces it as a connection-level timeout.
#[allow(dead_code)] // staged: the connection-level timeout (p4-handler) reads it
pub const HTTP_HEAD_S: f64 = 30.0;

/// The default bound on an identifier printed from a request (Python's `_clean_log_token` limit).
pub const LOG_TOKEN_LIMIT: usize = 64;

/// The size of `n` bytes in the unit a 413 names (Python's `_size_text`): MiB at or above 1 MiB,
/// KiB below it. Both shift, so a sub-KiB limit reads "0 KiB" — the Python quirk kept as-is.
#[allow(dead_code)] // staged: a route that reads its own body answers 413 with this size wording.
pub fn size_text(n: i64) -> String {
    if n >= 1 << 20 {
        format!("{} MiB", n >> 20)
    } else {
        format!("{} KiB", n >> 10)
    }
}

/// Validate `max_completion_tokens` / `max_tokens` (Python's `_checked_max_tokens`): an integer,
/// not a bool; `None`/`0`/`-1` mean the rest of the context. The first key carrying a non-zero
/// value wins (Python's `if not picked and v`), so a `0` key rides through and `-1` is picked as
/// itself — the caller reads both as "the rest of the context".
pub fn checked_max_tokens(req: &Value, keys: &[&str]) -> Result<i64, BadBody> {
    let mut picked: i64 = 0;
    for key in keys {
        let v = match req.get(*key) {
            None | Some(Value::Null) => continue,
            Some(v) => v,
        };
        // Python's `isinstance(v, bool) or not isinstance(v, int)`: a JSON bool is not an int,
        // and neither is a float, a string or a list.
        if v.is_boolean() || !v.is_i64() {
            return Err(BadBody::new(
                400,
                format!("{key}: expected an integer, not {}", crate::qwen4::py_repr(v)),
            ));
        }
        let n = v.as_i64().unwrap_or(0);
        if n < -1 {
            return Err(BadBody::new(
                400,
                format!("{key}: expected an integer >= -1, not {}", crate::qwen4::py_repr(v)),
            ));
        }
        if picked == 0 && n != 0 {
            picked = n;
        }
    }
    Ok(picked)
}

/// Strip ASCII control characters and bound the length before printing an untrusted identifier
/// (Python's `_clean_log_token`): each run of `[\x00-\x1f\x7f]` collapses to one space, the ends
/// are stripped, and anything past `limit` characters is cut and marked with "...".
pub fn clean_log_token(text: &str, limit: usize) -> String {
    let mut collapsed = String::with_capacity(text.len());
    let mut in_run = false;
    for c in text.chars() {
        // Python's character class is the C0 controls plus DEL.
        if c.is_control() && c.is_ascii() {
            in_run = true;
            continue;
        }
        if in_run && !collapsed.is_empty() {
            collapsed.push(' ');
        }
        in_run = false;
        collapsed.push(c);
    }
    if in_run && !collapsed.is_empty() {
        collapsed.push(' ');
    }
    // Python's `.strip()`: leading and trailing whitespace (Unicode whitespace in both dialects).
    let trimmed = collapsed.trim();
    let count = trimmed.chars().count();
    let head: String = trimmed.chars().take(limit).collect();
    if count > limit {
        format!("{head}...")
    } else {
        head
    }
}

/// The body is sent as `Transfer-Encoding: chunked` (Python's `_chunked`): the LAST encoding
/// token decides (RFC 9112), so it wins over a `Content-Length` and over an earlier `gzip`.
#[allow(dead_code)] // staged: a route that reads its own body detects chunked encoding with this.
pub fn is_chunked(headers: &HeaderMap) -> bool {
    let te = headers
        .get(axum::http::header::TRANSFER_ENCODING)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    te.rsplit(',')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case("chunked")
}

/// The request declares itself JSON (Python's `_is_json_content_type`): the content type without
/// its parameters, case-insensitively `application/json`.
#[allow(dead_code)] // staged: a route that reads its own body detects a JSON declaration with this.
pub fn is_json_content_type(headers: &HeaderMap) -> bool {
    let ct = headers
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    ct.split(';').next().unwrap_or("").trim().eq_ignore_ascii_case("application/json")
}

/// The byte source a body reader draws from — Python's `self.rfile` reads (`_readline`/`_read`).
/// `read_line` returns at most `limit` bytes up to and including `\n`, empty at end of stream;
/// `read` returns up to `n` bytes, short only at end of stream (Python's `read` blocks until `n`
/// bytes or EOF, and a timeout surfaces as the source's error).
#[allow(dead_code)] // staged: the chunked decoder stays testable behind this seam for any route that reads a body itself.
pub trait BodySource {
    /// One line, at most `limit` bytes (Python's `_readline`).
    fn read_line(&mut self, limit: usize) -> Result<Vec<u8>, BadBody>;
    /// Up to `n` bytes (Python's `_read`); short only at end of stream.
    fn read(&mut self, n: usize) -> Result<Vec<u8>, BadBody>;
}

/// A chunk size as Python's `int(text, 16)` reads it: surrounding whitespace gone, an optional
/// sign, an optional `0x` prefix (base 16 allows it), then hex digits. `None` is Python's
/// `ValueError`.
#[allow(dead_code)] // staged: a route that reads a chunked body parses its chunk sizes with this.
fn parse_chunk_size(text: &[u8]) -> Option<i64> {
    let s = std::str::from_utf8(text).ok()?.trim();
    let (sign, s) = if let Some(rest) = s.strip_prefix('-') {
        (-1, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (1, rest)
    } else {
        (1, s)
    };
    let s = if s.len() >= 2 && (s.starts_with("0x") || s.starts_with("0X")) {
        &s[2..]
    } else {
        s
    };
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    i64::from_str_radix(s, 16).ok().map(|v| sign * v)
}

/// Decode a chunked body (Python's `_read_chunked`): at most `limit` bytes — the announced size
/// is checked BEFORE the chunk is read, so a huge announced chunk is never allocated (413 beyond
/// it) — 400 for a malformed one, 400 for a body that ends early. `keep` = false drops the
/// payload (the drain case: read it, do not hold it).
#[allow(dead_code)] // staged: a route that reads a chunked body decodes it with this.
pub fn read_chunked(src: &mut dyn BodySource, limit: i64, keep: bool) -> Result<Vec<u8>, BadBody> {
    let mut parts: Vec<Vec<u8>> = Vec::new();
    let mut total: i64 = 0;
    loop {
        let line = src.read_line(1025)?;
        if !line.ends_with(b"\n") {
            return Err(BadBody::new(400, "malformed chunked request body"));
        }
        let head: &[u8] = line.split(|b| *b == b';').next().unwrap_or(b"");
        let size = match parse_chunk_size(head) {
            Some(v) => v,
            None => return Err(BadBody::new(400, "malformed chunk size in the request body")),
        };
        if size < 0 {
            return Err(BadBody::new(400, "malformed chunk size in the request body"));
        }
        if size == 0 {
            // At most 64 trailer fields and the terminator blank line.
            for i in 0..65 {
                let trailer = src.read_line(8193)?;
                if trailer == b"\r\n" {
                    return Ok(parts.concat());
                }
                if i == 64 || trailer.len() > 8192 || !trailer.ends_with(b"\r\n") {
                    break;
                }
            }
            return Err(BadBody::new(400, "incomplete or oversized chunk trailers"));
        }
        total += size;
        if total > limit {
            return Err(BadBody::new(
                413,
                format!("the request body is larger than {}", size_text(limit)),
            ));
        }
        let mut left = size as usize;
        while left > 0 {
            let piece = src.read(std::cmp::min(left, 1 << 20))?;
            if piece.is_empty() {
                return Err(BadBody::new(400, "the chunked request body ended early"));
            }
            left -= piece.len();
            if keep {
                parts.push(piece);
            }
        }
        if src.read(2)? != b"\r\n" {
            return Err(BadBody::new(400, "malformed chunked request body"));
        }
    }
}

/// The request body, chunked or by `Content-Length`, at most `limit` bytes — the smaller of the
/// caller's `limit` and the server's `max_payload` cap (Python's `_body`). An absent
/// `Content-Length` reads nothing (Python's `headers.get("Content-Length", 0)`); a malformed or
/// negative one is a 400; a short body is a 400 even when what arrived is valid JSON.
#[allow(dead_code)] // staged: a route that reads its own body draws the bytes with this.
pub fn read_body(
    src: &mut dyn BodySource,
    chunked: bool,
    content_length: Option<&str>,
    max_payload: i64,
    limit: Option<i64>,
) -> Result<Vec<u8>, BadBody> {
    let limit = match limit {
        Some(l) => std::cmp::min(l, max_payload),
        None => max_payload,
    };
    if chunked {
        return read_chunked(src, limit, true);
    }
    let length: i64 = match content_length {
        None => 0,
        Some(h) => match h.trim().parse::<i64>() {
            Ok(v) => v,
            Err(_) => return Err(BadBody::new(400, "invalid Content-Length")),
        },
    };
    if length < 0 {
        return Err(BadBody::new(400, "invalid Content-Length"));
    }
    if length > limit {
        return Err(BadBody::new(
            413,
            format!("the request body is larger than {}", size_text(limit)),
        ));
    }
    let body = src.read(length as usize)?;
    if body.len() as i64 != length {
        return Err(BadBody::new(
            400,
            "the request body ended before Content-Length bytes arrived",
        ));
    }
    Ok(body)
}

// ---------------------------------------------------------------------------
// Tests — the HTTP-free mirror of serve/tests/test_chunked_body.py's decoder semantics. The
// wire-level half of that file (raw sockets through the handler) lands with p4-handler.
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "../test/test_handler_body.rs"]
mod tests;
