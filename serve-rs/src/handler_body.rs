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
mod tests {
    use super::*;
    use serde_json::json;

    /// An in-memory [`BodySource`]: the bytes a test hands the reader, drawn from a slice.
    struct MemSource {
        data: Vec<u8>,
        pos: usize,
    }

    impl MemSource {
        fn new(data: Vec<u8>) -> Self {
            Self { data, pos: 0 }
        }
    }

    impl BodySource for MemSource {
        fn read_line(&mut self, limit: usize) -> Result<Vec<u8>, BadBody> {
            // Up to and including `\n`, at most `limit` bytes; empty at end of stream.
            let mut out = Vec::new();
            while self.pos < self.data.len() && out.len() < limit {
                let b = self.data[self.pos];
                self.pos += 1;
                out.push(b);
                if b == b'\n' {
                    break;
                }
            }
            Ok(out)
        }

        fn read(&mut self, n: usize) -> Result<Vec<u8>, BadBody> {
            let end = std::cmp::min(self.pos + n, self.data.len());
            let out = self.data[self.pos..end].to_vec();
            self.pos = end;
            Ok(out)
        }
    }

    const CRLF: &[u8] = b"\r\n";

    /// test_chunked_body.py's `chunked` helper: the data as chunked transfer encoding, each chunk
    /// announced with an extension, then the zero chunk and the trailers.
    fn chunked(data: &[u8], size: usize, trailers: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0;
        while i < data.len() {
            let end = std::cmp::min(i + size, data.len());
            let piece = &data[i..end];
            out.extend_from_slice(format!("{:x};ext=1", piece.len()).as_bytes());
            out.extend_from_slice(CRLF);
            out.extend_from_slice(piece);
            out.extend_from_slice(CRLF);
            i = end;
        }
        out.extend_from_slice(b"0");
        out.extend_from_slice(CRLF);
        out.extend_from_slice(trailers);
        out.extend_from_slice(CRLF);
        out
    }

    /// Mirrors test_chunked_body.py::test_a_chunked_chat_request_is_read: the decoded body is the
    /// request the client sent.
    #[test]
    fn a_chunked_body_is_decoded() {
        let req = br#"{"model": "basalt", "messages": []}"#.to_vec();
        let body = chunked(&req, 7, b"");
        let mut src = MemSource::new(body);
        let got = read_chunked(&mut src, 256 << 20, true).expect("the body decodes");
        assert_eq!(got, req);
    }

    /// Mirrors test_chunked_body.py::test_chunked_trailers_require_a_blank_line_within_the_limit:
    /// a trailer block ends only at a blank line, and at most 64 trailer fields are allowed.
    #[test]
    fn chunked_trailers_require_a_blank_line_within_the_limit() {
        let req = br#"{"model": "basalt", "max_tokens": 20}"#.to_vec();
        let base = chunked(&req, 7, b"");
        let head = &base[..base.len() - 2]; // strip the trailing CRLF; each case appends its own
        let mut cases: Vec<(Vec<u8>, bool)> = Vec::new();
        cases.push((b"X-Trailer: 1\r\n".to_vec(), false));
        cases.push((Vec::new(), false));
        let mut many = Vec::new();
        for _ in 0..65 {
            many.extend_from_slice(b"X-Trailer: 1\r\n");
        }
        many.extend_from_slice(CRLF);
        cases.push((many, false));
        let mut enough = Vec::new();
        for _ in 0..64 {
            enough.extend_from_slice(b"X-Trailer: 1\r\n");
        }
        enough.extend_from_slice(CRLF);
        cases.push((enough, true));
        for (trailers, ok) in cases {
            let mut body = head.to_vec();
            body.extend_from_slice(&trailers);
            let mut src = MemSource::new(body);
            let got = read_chunked(&mut src, 256 << 20, true);
            if ok {
                assert_eq!(got.expect("the trailers end at the blank line"), req);
            } else {
                assert_eq!(got.unwrap_err().status, 400, "trailers={trailers:?}");
            }
        }
    }

    /// Mirrors test_chunked_body.py::test_a_bad_chunk_size_is_a_400.
    #[test]
    fn a_bad_chunk_size_is_a_400() {
        let body: Vec<u8> = b"zz\r\n{}\r\n0\r\n\r\n".to_vec();
        let mut src = MemSource::new(body);
        let err = read_chunked(&mut src, 256 << 20, true).unwrap_err();
        assert_eq!(err.status, 400);
        assert!(err.message.contains("chunk"), "{}", err.message);
    }

    /// Mirrors test_chunked_body.py::test_a_truncated_chunked_body_is_a_400: the announced size
    /// never arrives.
    #[test]
    fn a_truncated_chunked_body_is_a_400() {
        let body: Vec<u8> = b"10\r\n{}".to_vec(); // announces 16 bytes, sends 2
        let mut src = MemSource::new(body);
        let err = read_chunked(&mut src, 256 << 20, true).unwrap_err();
        assert_eq!(err.status, 400);
        assert!(err.message.contains("ended early"), "{}", err.message);
    }

    /// Mirrors test_chunked_body.py::test_an_oversized_chunked_body_is_a_413_and_is_never_allocated:
    /// the announced size is checked before the chunk is read — a 4 GiB announcement against a
    /// 1000-byte cap is a 413 even though the source holds no chunk data at all.
    #[test]
    fn an_oversized_chunked_body_is_a_413_and_is_never_allocated() {
        let mut src = MemSource::new(b"FFFFFFFF\r\n".to_vec());
        let err = read_chunked(&mut src, 1000, true).unwrap_err();
        assert_eq!(err.status, 413, "the announced size alone is refused");
        // A body over the cap across chunks: refused at the chunk that crosses it.
        let body = chunked(&vec![b'x'; 3000], 500, b"");
        let mut src = MemSource::new(body);
        let err = read_chunked(&mut src, 1000, true).unwrap_err();
        assert_eq!(err.status, 413);
    }

    /// Mirrors test_chunked_body.py::test_an_oversized_content_length_body_is_a_413.
    #[test]
    fn an_oversized_content_length_body_is_a_413() {
        let mut src = MemSource::new(b"{}".to_vec());
        let err = read_body(&mut src, false, Some("5000"), 1000, None).unwrap_err();
        assert_eq!(err.status, 413);
        assert!(err.message.contains("larger than"), "{}", err.message);
    }

    /// Mirrors test_chunked_body.py::test_the_body_cap_defaults_to_256_mib_and_the_413_names_a_custom_one.
    #[test]
    fn the_size_text_names_the_units() {
        assert_eq!(size_text(3 << 20), "3 MiB");
        assert_eq!(size_text(1 << 20), "1 MiB");
        assert_eq!(size_text((1 << 20) - 1), "1023 KiB"); // the shift floors, as Python's does
        assert_eq!(size_text(1000), "0 KiB"); // the Python shift quirk, kept
    }

    /// Mirrors test_chunked_body.py::test_a_bad_content_length_is_a_400.
    #[test]
    fn a_bad_content_length_is_a_400() {
        for value in ["abc", "-5"] {
            let mut src = MemSource::new(b"{}".to_vec());
            let err = read_body(&mut src, false, Some(value), 256 << 20, None).unwrap_err();
            assert_eq!(err.status, 400, "value={value}");
        }
    }

    /// Mirrors test_chunked_body.py::test_a_short_content_length_body_is_rejected_even_when_it_is_valid_json.
    #[test]
    fn a_short_content_length_body_is_rejected_even_when_it_is_valid_json() {
        let req = br#"{"model": "basalt"}"#.to_vec();
        let mut src = MemSource::new(req.clone());
        let announced = (req.len() + 10).to_string();
        let err = read_body(&mut src, false, Some(&announced), 256 << 20, None).unwrap_err();
        assert_eq!(err.status, 400);
        assert!(err.message.contains("Content-Length"), "{}", err.message);
    }

    /// The happy path plus the absent-header case (Python's `headers.get("Content-Length", 0)`).
    #[test]
    fn a_content_length_body_is_read() {
        let req = br#"{"model": "basalt"}"#.to_vec();
        let announced = req.len().to_string();
        let mut src = MemSource::new(req.clone());
        let got = read_body(&mut src, false, Some(&announced), 256 << 20, None).expect("the body reads");
        assert_eq!(got, req);
        // An absent Content-Length reads nothing.
        let mut src = MemSource::new(b"leftover".to_vec());
        let got = read_body(&mut src, false, None, 256 << 20, None).expect("an absent length reads nothing");
        assert!(got.is_empty());
    }

    /// Mirrors test_chunked_body.py::test_chunked_wins_over_content_length at the header level:
    /// the LAST Transfer-Encoding token decides (RFC 9112).
    #[test]
    fn chunked_is_the_last_transfer_encoding_token() {
        let mut headers = HeaderMap::new();
        headers.insert("transfer-encoding", "chunked".parse().unwrap());
        assert!(is_chunked(&headers));
        headers.insert("transfer-encoding", "gzip, chunked".parse().unwrap());
        assert!(is_chunked(&headers), "chunked last, it wins");
        headers.insert("transfer-encoding", "chunked, gzip".parse().unwrap());
        assert!(!is_chunked(&headers), "gzip last, it wins");
        headers.insert("transfer-encoding", "gzip".parse().unwrap());
        assert!(!is_chunked(&headers));
        assert!(!is_chunked(&HeaderMap::new()), "absent: not chunked");
    }

    /// Mirrors handler.py's `_is_json_content_type` gate.
    #[test]
    fn the_json_content_type_check() {
        let mut headers = HeaderMap::new();
        headers.insert("content-type", "application/json".parse().unwrap());
        assert!(is_json_content_type(&headers));
        headers.insert("content-type", "application/json; charset=utf-8".parse().unwrap());
        assert!(is_json_content_type(&headers), "parameters do not change the type");
        headers.insert("content-type", "APPLICATION/JSON".parse().unwrap());
        assert!(is_json_content_type(&headers), "case-insensitive");
        headers.insert("content-type", "text/plain".parse().unwrap());
        assert!(!is_json_content_type(&headers));
        assert!(!is_json_content_type(&HeaderMap::new()), "absent: not JSON");
    }

    /// Mirrors openai::checked_max_tokens' tests over the raw request value, plus the raw-value
    /// rules test_raw_api.py's bad bodies exercise (a bool, a float, a string, below -1).
    #[test]
    fn checked_max_tokens_picks_the_first_non_zero() {
        let keys = ["max_completion_tokens", "max_tokens"];
        assert_eq!(checked_max_tokens(&json!({}), &keys).unwrap(), 0);
        assert_eq!(checked_max_tokens(&json!({"max_tokens": 20}), &keys).unwrap(), 20);
        assert_eq!(
            checked_max_tokens(&json!({"max_completion_tokens": 10, "max_tokens": 20}), &keys).unwrap(),
            10,
            "the first key carrying a value wins"
        );
        assert_eq!(
            checked_max_tokens(&json!({"max_tokens": 0, "max_completion_tokens": 7}), &keys).unwrap(),
            7,
            "a 0 is falsy: the first NON-zero key wins"
        );
        assert_eq!(
            checked_max_tokens(&json!({"max_tokens": -1}), &keys).unwrap(),
            -1,
            "-1 is truthy and >= -1: it rides through as itself"
        );
        assert_eq!(
            checked_max_tokens(&json!({"max_tokens": null}), &keys).unwrap(),
            0,
            "a JSON null counts as absent"
        );
    }

    /// Mirrors test_raw_api.py's bad max_tokens bodies: every non-integer and everything below -1
    /// is a 400 naming the key.
    #[test]
    fn a_bad_max_tokens_is_a_400() {
        for bad in [json!(true), json!(false), json!(1.5), json!("3"), json!(-5), json!([1])] {
            let req = json!({"max_tokens": bad});
            let err = checked_max_tokens(&req, &["max_tokens"]).unwrap_err();
            assert_eq!(err.status, 400, "bad={bad}");
            assert!(err.message.starts_with("max_tokens:"), "{}", err.message);
            assert!(err.message.contains("expected an integer"), "{}", err.message);
        }
    }

    /// Mirrors handler_chat's use of `_clean_log_token`: an untrusted identifier in a log line.
    #[test]
    fn clean_log_token_strips_controls_and_bounds_length() {
        assert_eq!(clean_log_token("model\x00\x01name", LOG_TOKEN_LIMIT), "model name");
        assert_eq!(clean_log_token("a\x00\x01\x02b", LOG_TOKEN_LIMIT), "a b", "a run collapses to one space");
        assert_eq!(clean_log_token("  spaced \x7f ", LOG_TOKEN_LIMIT), "spaced");
        let long = "x".repeat(100);
        let cleaned = clean_log_token(&long, 64);
        assert_eq!(cleaned.chars().count(), 67, "64 characters plus the ellipsis");
        assert!(cleaned.ends_with("..."));
        let exact = "x".repeat(64);
        assert_eq!(clean_log_token(&exact, 64), exact, "exactly the limit: no ellipsis");
        assert_eq!(clean_log_token("", LOG_TOKEN_LIMIT), "");
    }
}