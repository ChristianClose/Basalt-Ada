#[allow(unused_imports)]
use super::*;

thread_local! {
    /// The image-source policy of the request this thread is turning into messages — Python's
    /// `_request = threading.local()`. `None` outside a request, so such documents fall back to the default
    /// (remote) policy exactly as `_fetch` does.
    pub(super) static REQUEST_ALLOWED: std::cell::RefCell<Option<crate::image_source::ImageSources>> =
        std::cell::RefCell::new(None);
}

/// Set the image-source policy for the documents this thread fetches while it turns one request into messages
/// (Python's `documents.sources(allowed)` context manager). `None` restores the default (remote) policy.
pub fn set_request_allowed(allowed: Option<crate::image_source::ImageSources>) {
    REQUEST_ALLOWED.with(|cell| *cell.borrow_mut() = allowed);
}

/// A document named by URL or path, read under the request's image-source policy (`_fetch` in
/// `api/documents.py`): `image_source.load_image` under this thread's policy, a refusal logged for the operator,
/// and every failure re-raised naming the document.
pub(super) fn fetch(source: &str, name: &str) -> Result<Vec<u8>, String> {
    let result = REQUEST_ALLOWED.with(|cell| {
        let allowed = cell.borrow();
        crate::image_source::load_image(source, allowed.as_ref(), &crate::image_source::IMAGE)
    });
    match result {
        Ok(bytes) => Ok(bytes),
        Err(e) => {
            if let crate::image_source::ImageError::Refused { .. } = e {
                println!("[server] error: document {}: {}", quoted(name), e.log_line());
            }
            Err(format!("document {}: {}", repr_str(name), e.message()))
        }
    }
}

/// The 0-based pages `want` names ("3", "1-5", "1-5,8", or a number), in order without repeats, and the 1-based
/// ranges as text; None names every page (`_page_list` in `api/documents.py`).
pub(super) fn page_list(want: Option<&Value>, n: i64, name: &str) -> Result<(Vec<i64>, Option<String>), String> {
    let Some(want) = want else {
        return Ok(((0..n).collect(), None));
    };
    // A number that is not a bool is read as its decimal text; a bool, a list and a float are usage errors.
    let want = match want {
        Value::Number(num) if num.is_i64() || num.is_u64() => Value::String(num.to_string()),
        other => other.clone(),
    };
    let usage = || {
        format!(
            "document {}: pages must name pages and ranges such as \"1-5,8\", not {}",
            repr_str(name),
            py_repr(&want)
        )
    };
    let want_text = match &want {
        Value::String(s) if !s.trim().is_empty() => s.clone(),
        _ => return Err(usage()),
    };
    let mut chosen = std::collections::BTreeSet::new();
    for piece in want_text.split(',') {
        let Some(caps) = PIECE_RE.captures(piece) else {
            return Err(usage());
        };
        let Ok(first): Result<i64, _> = caps[1].parse() else {
            return Err(usage());
        };
        let last: i64 = match caps.get(2) {
            Some(m) => m.as_str().parse().map_err(|_| usage())?,
            None => first,
        };
        if first < 1 || last < first {
            return Err(usage());
        }
        if last > n {
            return Err(format!(
                "document {}: page {last} is past its end ({n} pages)",
                repr_str(name)
            ));
        }
        for page in (first - 1)..last {
            chosen.insert(page);
        }
    }
    let pages: Vec<i64> = chosen.into_iter().collect();
    let Some(&start0) = pages.first() else {
        return Ok((pages, Some(String::new())));
    };
    // Build the 1-based run text: "3" or "2-3" per contiguous run, joined with ",".
    let mut runs: Vec<String> = Vec::new();
    let mut start = start0;
    let nexts: Vec<Option<i64>> = pages[1..].iter().map(|&p| Some(p)).chain(std::iter::once(None)).collect();
    for (a, b) in pages.iter().zip(nexts) {
        if b != Some(a + 1) {
            runs.push(if start == *a {
                format!("{}", start + 1)
            } else {
                format!("{}-{}", start + 1, a + 1)
            });
            start = b.unwrap_or(start);
        }
    }
    Ok((pages, Some(runs.join(","))))
}

/// The column a cell reference names, counted from 0 ("C7" is 2); -1 when it names none a sheet has
/// (`_column` in `api/documents.py`).
pub(super) fn column(reference: Option<&str>) -> i64 {
    let letters = match reference.and_then(|r| COLUMN_RE.captures(r)) {
        Some(caps) => caps.get(1).map_or("", |m| m.as_str()),
        None => "",
    };
    let mut n: i64 = 0;
    for letter in letters.chars() {
        n = n * 26 + letter as i64 - 64;
    }
    if n <= 16384 {
        n - 1
    } else {
        -1
    }
}

// ------------------------------------------------------------------------------------------------ Office helpers (pure)
/// Resolve an OOXML relationship Target against `base` (handling ./, ../, leading /, and backslashes).
pub(super) fn resolve_ooxml_target(base: &str, target: &str) -> String {
    let target = target.replace('\\', "/");
    let raw = if target.starts_with('/') {
        target.trim_start_matches('/').to_string()
    } else {
        format!("{base}{target}")
    };
    let norm = posix_normpath(&raw).trim_start_matches('/').to_string();
    if norm.is_empty() || norm == "." || norm == ".." || norm.starts_with("../") {
        return String::new();
    }
    norm
}

/// `posixpath.normpath` in Python: collapse `.`/`..`/repeated slashes, keeping a leading `//` meaningful.
pub(super) fn posix_normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".to_string();
    }
    let mut initial_slashes = if path.starts_with('/') { 1 } else { 0 };
    if initial_slashes == 1 && path.starts_with("//") && !path.starts_with("///") {
        initial_slashes = 2;
    }
    let mut new_comps: Vec<&str> = Vec::new();
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        let keep = comp != ".."
            || (initial_slashes == 0 && new_comps.is_empty())
            || new_comps.last().is_some_and(|last| *last == "..");
        if keep {
            new_comps.push(comp);
        } else if !new_comps.is_empty() {
            new_comps.pop();
        }
    }
    let comps: Vec<&str> = if new_comps.is_empty() { vec![""] } else { new_comps };
    let mut joined = comps.join("/");
    if initial_slashes > 0 {
        joined = format!("{}{joined}", "/".repeat(initial_slashes));
    }
    if joined.is_empty() {
        ".".to_string()
    } else {
        joined
    }
}

// ------------------------------------------------------------------------------------------------ text and framing
/// Normalise a document's text: newlines to `\n`, no NULs, no trailing spaces, no runs of blank lines
/// (`_clean` in `api/documents.py`).
pub(super) fn clean(text: &str) -> String {
    let text = text.replace("\r\n", "\n").replace('\r', "\n").replace('\0', "");
    let text: Vec<String> = text.split('\n').map(|line| line.trim_end().to_string()).collect();
    let joined = text.join("\n");
    let collapsed = NEWLINE_RUN_RE.replace_all(&joined, "\n\n");
    collapsed.trim().to_string()
}

/// A client-given name as one quoted line: control runs to a space, `"` to `'`, wrapped in `"` (`_quoted`).
pub(super) fn quoted(name: &str) -> String {
    format!("\"{}\"", CONTROL_RUN_RE.replace_all(name, " ").replace('"', "'"))
}

/// The opening frame line(s) of a document (`_header` in `api/documents.py`).
pub(super) fn header(name: &str, pages: Option<i64>, context: Option<&str>, read: Option<&str>) -> String {
    let mut head = format!("<document name={}", quoted(name));
    if let Some(pages) = pages {
        head.push_str(&format!(" pages=\"{pages}\""));
    }
    if let Some(read) = read.filter(|r| !r.is_empty()) {
        head.push_str(&format!(" read=\"{read}\""));
    }
    head.push_str(">\n");
    let mut out = head;
    if let Some(context) = context.filter(|c| !c.is_empty()) {
        out.push_str(&format!("<context>{context}</context>\n"));
    }
    out
}

/// A text body inside its document frame, optionally with a count attribute on the frame line (`_wrap`).
pub(super) fn wrap(name: &str, pages: Option<i64>, context: Option<&str>, body: &str, count: &str) -> String {
    let mut head = header(name, pages, context, None);
    if !count.is_empty() {
        head = head.replacen(">\n", &format!(" {count}>\n"), 1);
    }
    format!("{head}{body}\n</document>")
}

/// A PDF's cached page items inside its document frame (`_framed` in `api/documents.py`).
pub(super) fn framed(name: &str, pages: i64, read: Option<&str>, context: Option<&str>, items: &[Value]) -> Vec<Value> {
    let mut items: Vec<Value> = items.to_vec();
    let head = header(name, Some(pages), context, read);
    let first_is_text = items
        .first()
        .is_some_and(|i| i.get("type").and_then(Value::as_str) == Some("text"));
    if !items.is_empty() && first_is_text {
        if let Some(text) = text_field(&mut items[0]) {
            text.insert_str(0, &head);
        }
    } else {
        items.insert(0, text_item(&head));
    }
    let last_is_text = items
        .last()
        .is_some_and(|i| i.get("type").and_then(Value::as_str) == Some("text"));
    if !items.is_empty() && last_is_text {
        let last = items.len() - 1;
        if let Some(text) = text_field(&mut items[last]) {
            let trimmed = text.trim_end_matches('\n').to_string();
            *text = format!("{trimmed}\n</document>");
        }
    } else {
        items.push(text_item("</document>"));
    }
    items
}

pub(super) fn text_item(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

// ------------------------------------------------------------------------------------------------ names and URLs
/// The file name a URL or a path ends in (either separator) (`_url_name` in `api/documents.py`).
pub(super) fn url_name(source: &str) -> String {
    let mut path = source.to_string();
    if SCHEME_RE.is_match(source) {
        path = match urlsplit_path(source) {
            Some((scheme, path_part, netloc)) => {
                let chosen = if !path_part.is_empty() {
                    path_part
                } else if scheme == "file" {
                    netloc
                } else {
                    String::new()
                };
                unquote(&chosen)
            }
            None => String::new(),
        };
    }
    let rstripped: String = path.trim_end_matches(|c| c == '\\' || c == '/').to_string();
    let last = rstripped.split(['\\', '/']).next_back().unwrap_or("");
    if last.is_empty() {
        "document".to_string()
    } else {
        last.to_string()
    }
}

/// A minimal `urllib.parse.urlsplit`: (lowercased scheme, path, netloc) of a `scheme://...` source.
pub(super) fn urlsplit_path(source: &str) -> Option<(String, String, String)> {
    let idx = source.find("://")?;
    let scheme = source[..idx].to_lowercase();
    let rest = &source[idx + 3..];
    let netloc_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let netloc = rest[..netloc_end].to_string();
    let after = &rest[netloc_end..];
    let path_end = after.find(['?', '#']).unwrap_or(after.len());
    let path = after[..path_end].to_string();
    Some((scheme, path, netloc))
}

/// Percent-decode to bytes; an invalid `%XX` is kept literally, as `urllib.parse.unquote_to_bytes` does.
pub(super) fn unquote_to_bytes(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let high = (bytes[i + 1] as char).to_digit(16);
            let low = (bytes[i + 2] as char).to_digit(16);
            if let (Some(high), Some(low)) = (high, low) {
                out.push((high * 16 + low) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

pub(super) fn unquote(text: &str) -> String {
    String::from_utf8_lossy(&unquote_to_bytes(text)).into_owned()
}

/// `data.decode("utf-8-sig")`: strip one leading BOM, then decode UTF-8.
pub(super) fn decode_utf8_sig(data: &[u8]) -> Result<String, ()> {
    let data = data.strip_prefix(&[0xEF, 0xBB, 0xBF][..]).unwrap_or(data);
    String::from_utf8(data.to_vec()).map_err(|_| ())
}

/// Python's `repr` of a string, for the error messages that name a document or a value.
pub(super) fn repr_str(value: &str) -> String {
    py_repr(&Value::String(value.to_string()))
}

// ------------------------------------------------------------------------------------------------ regexes
pub(super) static DATA_URL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)^data:([^;,]*)(;[^,]*)?,").unwrap());
pub(super) static PIECE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(\d+)\s*(?:-\s*(\d+)\s*)?$").unwrap());
pub(super) static COLUMN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^([A-Z]{1,3})[0-9]").unwrap());
pub(super) static NEWLINE_RUN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\n{3,}").unwrap());
pub(super) static CONTROL_RUN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\x00-\x1f\x7f]+").unwrap());
pub(super) static SCHEME_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[a-zA-Z][a-zA-Z0-9+.-]+://").unwrap());

