#[allow(unused_imports)]
use super::*;

pub const BOS: &str = "<|begin_of_text|>";
pub const START: &str = "<|start|>";
pub const MESSAGE: &str = "<|message|>";
pub const EOM: &str = "<|eom|>";
pub const EOT: &str = "<|eot|>";
pub const END_TEXT: &str = "<|end_of_text|>";
pub const ROLE: &str = "assistant";
pub const CALLS: &str = "<atem:function_calls>";
pub const CALLS_END: &str = "</atem:function_calls>";
pub const INVOKE_END: &str = "</atem:invoke>";
pub const PARAM_END: &str = "</atem:parameter>";
pub const IMAGE_PAD: &str = "<|patch|>";
pub const VIDEO_PAD: &str = "<|video|>";
pub const IMAGE_START: &str = "<|image_start|>";
pub const IMAGE_END: &str = "<|image_end|>";
pub const VID_START: &str = "<|vid_start|>";
pub const VID_END: &str = "<|vid_end|>";
pub const VID_SEP: &str = "<|vid_frame_separator|>";
pub(super) const INVOKE_START: &str = "<atem:invoke";
pub(super) const PARAM_START: &str = "<atem:parameter";

/// The dialect's own tokens, in the order their marks are handed out (Python's `OWN_TOKENS`).
pub const OWN_TOKENS: [&str; 8] = [
    BOS, END_TEXT, START, MESSAGE, EOM, EOT, IMAGE_PAD, VIDEO_PAD,
];

/// The marks of the dialect's own tokens while a message is rendered (Python's `MARK0`).
pub(super) const MARK0: u32 = 0xF2600;

/// The reply's framing tokens, which its parser reads by id (Python's `FRAMING`).
pub const FRAMING: [&str; 4] = [START, MESSAGE, EOM, EOT];

/// Each framing token as the Detokenizer writes it (Python's `MARK`, then `M_START`..`M_EOT`). The marks are
/// U+F2602..U+F2605, four-byte UTF-8 chars held here as their string form for the parser's needle searches.
pub const M_START: &str = "\u{F2602}";
pub const M_MESSAGE: &str = "\u{F2603}";
pub const M_EOM: &str = "\u{F2604}";
pub const M_EOT: &str = "\u{F2605}";

/// The template's reasoning strengths (Python's `EFFORTS`).
pub(super) const EFFORTS: [(&str, i64); 4] = [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)];

/// The mark of the `index`-th own token, as the Detokenizer writes it (Python's `MARK[tag]`).
pub(super) fn own_mark(tag: &str) -> char {
    let index = OWN_TOKENS
        .iter()
        .position(|t| *t == tag)
        .unwrap_or_else(|| panic!("control_mark: {tag} is not one of the dialect's own tokens"));
    char::from_u32(MARK0 + index as u32).expect("the marks stay inside the private-use plane")
}

// ─── the reply's regular expressions ─────────────────────────────────────────────────────────────────────────────

pub(super) const RECIPIENT: &str = r"[A-Za-z_][A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]+)*";
pub(super) const IDENT: &str = r"[A-Za-z0-9_\-]+";
pub(super) const CONSTRAINT: &str = " constrain=";
/// A header without `<|eom|><|start|>assistant` before it (Meta's framing makes `<|start|>assistant` optional).
pub(super) const BARE_HEADER_MAX: usize = 512;

pub(super) static INVOKE: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#"<atem:invoke\b[^>]*?\bname="([^"]+)">"#).unwrap());
// Python compiles `_PARAM` with `re.S`, so `.` crosses newlines: the `(?s)` flag.
pub(super) static PARAM: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r#"(?s)<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>"#)
        .unwrap()
});
// `^`-anchored, so `captures`/`is_match` give Python's `.match` (match-at-start) semantics.
pub(super) static INVOKE_HEAD: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#"^<atem:invoke\b[^>]*?\bname="([^"]+)">"#).unwrap());
pub(super) static PARAM_HEAD: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#"^<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>"#).unwrap());
pub(super) static BARE_RECIP: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(&format!(r"\s?to={RECIPIENT}")).unwrap());
pub(super) static BARE_IDENT: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(IDENT).unwrap());

// The two bare-header patterns carry a lookbehind / `\Z`, so they use fancy-regex.
pub(super) static BARE_HEADER: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(&format!(
        r"\s?(?<![A-Za-z0-9_])to={RECIPIENT}(?:{CONSTRAINT}{IDENT})?{M_MESSAGE}",
        M_MESSAGE = "\u{F2603}"
    ))
    .expect("the bare-header pattern compiles")
});
pub(super) static BARE_START: LazyLock<fancy_regex::Regex> =
    LazyLock::new(|| fancy_regex::Regex::new(r"\s\z|\s?(?<![A-Za-z0-9_])t").expect("compiles"));

// ─── small helpers ───────────────────────────────────────────────────────────────────────────────────────────────

/// Python's `_is_word`: an ASCII letter, digit or underscore.
pub(super) fn is_word(ch: char) -> bool {
    ch.is_ascii() && (ch.is_alphanumeric() || ch == '_')
}

/// Byte offset of the `n`-th character of `s` (or its length when `n` is past the end).
pub(super) fn byte_of_char(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map(|(b, _)| b).unwrap_or(s.len())
}

/// Python's `_json`: `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`.
pub(super) fn json_compact(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\"")),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(json_compact).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(obj) => {
            let parts: Vec<String> = obj
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap_or_else(|_| format!("\"{k}\"")),
                        json_compact(v)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// The escaped interior of `json.dumps(text, ensure_ascii=False)` — its text between the quotes.
pub(super) fn escaped_inner(text: &str) -> String {
    let encoded = serde_json::to_string(text).unwrap_or_else(|_| format!("\"{text}\""));
    encoded[1..encoded.len() - 1].to_string()
}

/// Python's `_partial_tag`: `s` could still grow into `tag` (a tag prefix of `s`, or `s` a prefix of `tag` without
/// its `>` yet).
pub(super) fn partial_tag(s: &str, tag: &str) -> bool {
    tag.starts_with(s) || (s.starts_with(tag) && !s.contains('>'))
}

/// Python's `_unattr`: a name as the template's `esc_attr` wrote it, back to its text.
pub(super) fn unattr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Python's `parse_calls`: the calls of a tool message's body — `[(name, arguments)]`, or `None` when it holds no
/// whole invoke. `tools` is the `{name: tool}` map the parser holds.
pub(super) fn parse_calls(body: &str, tools: &Map<String, Value>) -> Option<Vec<(String, Map<String, Value>)>> {
    let mut calls: Vec<(String, Map<String, Value>)> = Vec::new();
    for m in INVOKE.captures_iter(body) {
        let invoke_end = m.get(0).unwrap().end();
        let Some(close) = body[invoke_end..].find(INVOKE_END) else {
            break;
        };
        let end = invoke_end + close;
        let name = unattr(m.get(1).unwrap().as_str());
        let props = tool_properties(tools.get(&name));
        let mut args: Map<String, Value> = Map::new();
        for p in PARAM.captures_iter(&body[invoke_end..end]) {
            let key = unattr(p.get(1).unwrap().as_str());
            let schema = props.get(&key);
            args.insert(key, decode_param(p.get(2).unwrap().as_str(), schema));
        }
        calls.push((name, args));
    }
    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

// ─── the bare-header streaming lookback ───────────────────────────────────────────────────────────────────────────

/// Python's `_find_bare_header`: start BYTE index of the earliest bare header at/after `after` whose `to=...<|message|>`
/// core is at most [`BARE_HEADER_MAX`] characters, or `None`. The spelled-out marker is counted even though the
/// detokenizer sends it as one character.
pub(super) fn find_bare_header(buf: &str, after: usize) -> Option<usize> {
    for m in BARE_HEADER.find_iter(buf) {
        let Ok(m) = m else { break };
        if m.start() < after {
            continue;
        }
        let match_chars = buf[m.start()..m.end()].chars().count() as i64;
        let leading_space = buf[m.start()..].chars().next().is_some_and(char::is_whitespace);
        let core_len = match_chars + MESSAGE.chars().count() as i64 - 1 - i64::from(leading_space);
        if core_len <= BARE_HEADER_MAX as i64 {
            return Some(m.start());
        }
    }
    None
}

/// Python's `_bare_tail`: how many CHARACTERS at the end of `buf` may still grow into a bare header of at most
/// [`BARE_HEADER_MAX`] core characters (held back while they stream; bounded so the buffer never grows past the cap).
pub(super) fn bare_tail(buf: &str, prev_word: bool) -> usize {
    let len_chars = buf.chars().count();
    let window_byte = byte_of_char(buf, len_chars.saturating_sub(BARE_HEADER_MAX));
    let mut best: Option<usize> = None;
    for m in BARE_START.find_iter(buf) {
        let Ok(m) = m else { break };
        if m.start() < window_byte {
            continue;
        }
        let rest = &buf[m.start()..];
        let rest_chars = rest.chars().count();
        let rest_first_space = rest.chars().next().is_some_and(char::is_whitespace);
        if m.start() == 0 && prev_word && !rest_first_space {
            continue;
        }
        if rest.trim().is_empty() || "to=".starts_with(rest.trim_start()) {
            return rest_chars;
        }
        // Python's `_BARE_RECIP.match(rest)`: an anchored match at the start of `rest`.
        let Some(r) = BARE_RECIP.find(rest).filter(|f| f.start() == 0) else {
            continue;
        };
        let core = rest_chars as i64 - i64::from(rest_first_space);
        let tail = &rest[r.end()..];
        let need: i64;
        if tail == "." {
            need = 1 + MESSAGE.chars().count() as i64;
        } else if tail.is_empty() {
            need = MESSAGE.chars().count() as i64;
        } else if CONSTRAINT.starts_with(tail) {
            need = CONSTRAINT.chars().count() as i64 - tail.chars().count() as i64 + 1
                + MESSAGE.chars().count() as i64;
        } else if let Some(after) = tail.strip_prefix(CONSTRAINT) {
            // Python's `_BARE_IDENT.match(tail, len(_CONSTRAIN))`: the identifier must consume the rest of the tail.
            let Some(c) = BARE_IDENT
                .find(after)
                .filter(|f| f.start() == 0 && f.end() == after.len())
            else {
                continue;
            };
            let _ = c;
            need = MESSAGE.chars().count() as i64;
        } else {
            continue;
        }
        if core + need <= BARE_HEADER_MAX as i64 {
            best = Some(rest_chars);
            break;
        }
    }
    best.unwrap_or(0)
}

// ─── the reply parser ─────────────────────────────────────────────────────────────────────────────────────────────

/// Where the parser is in the reply (Python's `state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Header,
    Reasoning,
    Content,
    Call,
}

/// Where the parser is inside a tool call's body (Python's `sub`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Sub {
    Between,
    Invoke,
    Value,
}

impl State {
    pub(super) fn as_event_kind(self) -> EventKind {
        match self {
            State::Reasoning => EventKind::Reasoning,
            _ => EventKind::Content,
        }
    }
}
