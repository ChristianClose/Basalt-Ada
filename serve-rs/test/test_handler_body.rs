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
