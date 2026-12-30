#[allow(unused_imports)]
use super::*;

/// The openers that begin text which may be a call.
pub(super) const XML_OPENERS: [&str; 5] = ["<tool_call>", "<function_calls>", "<invoke name=", "<functions.", "{"];

/// `<invoke name="NAME">`: a backreference, so `fancy_regex`.
pub(super) static INVOKE_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r#"^<invoke\s+name=(["'])([^"'<>]*)\1\s*>"#).expect("compiles")
});
/// `<parameter name="KEY" string="true|false">`: backreferences, so `fancy_regex`.
pub(super) static PARAM_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r#"^<parameter\s+name=(["'])([^"'<>]*)\1(?:\s+string=(["'])(true|false)\3)?\s*>"#)
        .expect("compiles")
});
/// `<functions.edit_file>`: the XML form with the tool in the tag.
pub(super) static FUNCTION_RE: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#"^<functions\.([^"'<>\s]+)>"#).expect("compiles"));

/// `pos` moved past the whitespace there.
pub(super) fn skip(s: &str, pos: usize) -> usize {
    let mut j = pos;
    let bytes = s.as_bytes();
    while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') {
        j += 1;
    }
    j
}

/// Whether `s` (JSON that does not parse yet) may still become JSON: a string or a bracket is still open.
pub(super) fn json_may_grow(s: &str) -> bool {
    let mut depth: i32 = 0;
    let mut quote = false;
    let mut esc = false;
    for ch in s.chars() {
        if quote {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                quote = false;
            }
        } else if ch == '"' {
            quote = true;
        } else if matches!(ch, '{' | '[' | '(') {
            depth += 1;
        } else if matches!(ch, '}' | ']' | ')') {
            depth -= 1;
        }
    }
    quote || depth > 0
}

/// The result of [`parse_xml`] / [`params`] / [`json_call`]: a value plus a consumed offset, a "may still grow", or
/// a "no". Python returns `(value, pos)` / `(MORE[, ">"])` / `(NO,)`; the `MORE` flag carries the `>` wait.
pub(super) enum Parsed<T> {
    Ok((T, usize)),
    More { wait_gt: bool },
    No,
}

/// A parsed XML call: a name with either `<parameter>` values or a JSON argument object.
pub(super) struct XmlCall {
    pub(super) name: String,
    pub(super) args: XmlArgs,
}

pub(super) enum XmlArgs {
    Params(Vec<(String, String, Option<String>)>),
    Value(Value),
}

/// Where the JSON value at the start of `s` ends (a byte offset).
pub(super) fn value_end(s: &str) -> usize {
    // Re-parse a prefix to find the value's extent: grow until it no longer parses as a standalone value is wrong;
    // instead use a streaming scan. The simplest faithful approach: try prefixes from the full length down.
    let bytes = s.as_bytes();
    let mut depth: i32 = 0;
    let mut quote = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if quote {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                quote = false;
                if depth == 0 {
                    return i + 1; // a top-level string ends here
                }
            }
        } else if b == b'"' {
            quote = true;
            depth += 1;
        } else if matches!(b, b'{' | b'[') {
            depth += 1;
        } else if matches!(b, b'}' | b']') {
            depth -= 1;
            if depth == 0 {
                return i + 1;
            }
        } else if depth == 0 && (b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' || b == b',' ) {
            // a bare value (number/literal) ended by a delimiter
            return i;
        }
    }
    s.len()
}

/// The call written as a JSON object at the start of `s`.
pub(super) fn json_call(s: &str, tools: &IndexMap<String, Value>, final_: bool) -> Parsed<XmlCall> {
    let _ = final_; // a JSON call is whole or it grows; the end of the text changes nothing here
    let value = match serde_json::from_str::<Value>(s) {
        Ok(value) => value,
        Err(_) => {
            // more text may still complete it: no closing bracket yet, or a string/bracket is open
            if (!s.contains('}') && !s.contains(']')) || json_may_grow(s) {
                return Parsed::More { wait_gt: false };
            }
            return Parsed::No;
        }
    };
    let value = match value {
        Value::Object(_) => value,
        _ => return Parsed::No,
    };
    let name = value.get("name").and_then(Value::as_str);
    let args = value.get("arguments").or_else(|| value.get("args"));
    if let (Some(name), Some(args)) = (name, args) {
        if args.is_object() && tools.contains_key(name) {
            let end = value_end(s);
            return Parsed::Ok((
                XmlCall {
                    name: name.to_string(),
                    args: XmlArgs::Value(args.clone()),
                },
                end,
            ));
        }
    }
    Parsed::No
}

/// The `<parameter name=...>` values up to `close` (which is consumed).
pub(super) fn params(s: &str, pos: usize, close: &str, final_: bool) -> Parsed<Vec<(String, String, Option<String>)>> {
    let mut params: Vec<(String, String, Option<String>)> = Vec::new();
    let mut pos = pos;
    loop {
        pos = skip(s, pos);
        if s[pos..].starts_with(close) {
            return Parsed::Ok((params, pos + close.len()));
        }
        if close.starts_with(&s[pos..]) {
            return if final_ { Parsed::No } else { Parsed::More { wait_gt: false } };
        }
        let rest = &s[pos..];
        let caps = match PARAM_RE.captures(rest) {
            Ok(Some(c)) => c,
            _ => {
                // _open_tag: a match, else MORE while it may still arrive, else NO
                let head = "<parameter name=";
                let wait_more = head.starts_with(rest)
                    || (rest.starts_with(head) && !rest.contains('>') && rest.len() < 400);
                return if final_ || !wait_more {
                    Parsed::No
                } else {
                    Parsed::More { wait_gt: false }
                };
            }
        };
        let key = caps.get(2).expect("key").as_str().to_string();
        let flag = caps.get(4).map(|m| m.as_str().to_string());
        let start = pos + caps.get(0).expect("m").end();
        let mut at = start;
        let end_at;
        loop {
            // a close counts when a parameter or the close of the call follows it
            match s[at..].find("</parameter>") {
                None => {
                    return if final_ {
                        Parsed::No
                    } else {
                        Parsed::More { wait_gt: false }
                    }
                }
                Some(off) => {
                    let i = at + off;
                    let tail_start = skip(s, i + "</parameter>".len());
                    let tail = &s[tail_start..];
                    if tail.starts_with("<parameter ") || tail.starts_with(close) {
                        end_at = i;
                        break;
                    }
                    if tail.is_empty() {
                        return if final_ {
                            Parsed::No
                        } else {
                            Parsed::More { wait_gt: false }
                        };
                    }
                    if "<parameter ".starts_with(tail) || close.starts_with(tail) {
                        return if final_ {
                            Parsed::No
                        } else {
                            Parsed::More { wait_gt: false }
                        };
                    }
                    at = i + 1; // quoted inside the value
                }
            }
        }
        params.push((key, s[start..end_at].to_string(), flag));
        pos = end_at + "</parameter>".len();
    }
}

/// The calls written at the start of `s` (which begins with an opener).
pub(super) fn parse_xml(s: &str, tools: &IndexMap<String, Value>, final_: bool) -> Parsed<Vec<XmlCall>> {
    let mut pos = 0usize;
    let mut wrap: Vec<&str> = Vec::new();
    let mut calls: Vec<XmlCall> = Vec::new();
    for tag in ["<tool_call>", "<function_calls>"] {
        if s[pos..].starts_with(tag) {
            wrap.push(tag);
            pos = skip(s, pos + tag.len());
        } else if tag.starts_with(&s[pos..]) {
            return if final_ { Parsed::No } else { Parsed::More { wait_gt: false } };
        }
    }
    loop {
        if s[pos..].starts_with('{') {
            // a call written as JSON
            let r = json_call(&s[pos..], tools, final_);
            match r {
                Parsed::Ok((call, end)) => {
                    calls.push(call);
                    pos = skip(s, pos + end);
                    if pos >= s.len() {
                        if !final_ {
                            return Parsed::More { wait_gt: false };
                        }
                        break;
                    }
                    continue;
                }
                Parsed::More { .. } => return Parsed::More { wait_gt: false },
                Parsed::No => {
                    if !calls.is_empty() {
                        break;
                    }
                    return Parsed::No;
                }
            }
        }
        let rest = &s[pos..];
        let head = "<invoke name=";
        let (name, at, close): (String, usize, String) = match INVOKE_RE.captures(rest) {
            Ok(Some(caps)) => {
                let name = caps.get(2).expect("name").as_str().to_string();
                (name, pos + caps.get(0).expect("m").end(), "</invoke>".to_string())
            }
            _ => {
                match FUNCTION_RE.captures(rest) {
                    Some(caps) => {
                        let name = caps.get(1).expect("name").as_str().to_string();
                        let close = format!("</functions.{name}>");
                        (name, pos + caps.get(0).expect("m").end(), close)
                    }
                    None => {
                        // _open_tag returned NO; try _function_wait
                        let wait = function_wait(rest);
                        if !calls.is_empty() {
                            if wait && !final_ {
                                return Parsed::More { wait_gt: true };
                            }
                            break;
                        }
                        return if final_ {
                            Parsed::No
                        } else if wait {
                            Parsed::More { wait_gt: true }
                        } else {
                            Parsed::No
                        };
                    }
                }
            }
        };
        let _ = head;
        if !tools.contains_key(&name) {
            return Parsed::No;
        }
        let r = params(s, at, &close, final_);
        let (plist, new_pos) = match r {
            Parsed::Ok((p, np)) => (p, np),
            other => return other.map_no(),
        };
        calls.push(XmlCall {
            name,
            args: XmlArgs::Params(plist),
        });
        pos = skip(s, new_pos);
        if pos >= s.len() {
            if !final_ {
                return Parsed::More { wait_gt: false };
            }
            break;
        }
    }
    for tag in wrap.iter().rev() {
        let close = tag.replacen('<', "</", 1);
        let rest = &s[pos..];
        if rest.starts_with(&close) {
            pos = skip(s, pos + close.len());
        } else if close.starts_with(rest) && !final_ {
            return Parsed::More { wait_gt: false };
        }
        // a wrapper left open: the calls inside it are whole, taken as they are
    }
    Parsed::Ok((calls, pos))
}

impl<T> Parsed<T> {
    pub(super) fn map_no<U>(self) -> Parsed<U> {
        match self {
            Parsed::Ok(..) => unreachable!("a params Ok is handled before map_no"),
            Parsed::More { wait_gt } => Parsed::More { wait_gt },
            Parsed::No => Parsed::No,
        }
    }
}

/// NO when `rest` cannot open a `<functions.name>`, MORE while it may still arrive.
pub(super) fn function_wait(rest: &str) -> bool {
    if rest.starts_with("<functions.") && !rest.contains('>') && rest.len() < 400 {
        return true;
    }
    "<functions.".starts_with(rest)
}

/// Turns the XML-written calls in the answer text into call events; every other text goes on as it came.
pub struct XmlCalls {
    pub(super) tools: IndexMap<String, Value>,
    pub(super) stream_tools: bool,
    pub(super) buf: String,
    /// buf starts (after whitespace) with an opener that begins a call's text.
    pub(super) pend: bool,
    /// inside a parameter value: nothing can change until a closing '>' arrives.
    pub(super) wait_gt: bool,
    /// a call just ended: the whitespace after it is dropped.
    pub(super) lead: bool,
    pub(super) tracker: CodeTracker,
}

impl XmlCalls {
    pub fn new(tools: IndexMap<String, Value>, stream_tools: bool) -> Self {
        let mut tracker = CodeTracker::new();
        tracker.reset_track(false);
        Self {
            tools,
            stream_tools,
            buf: String::new(),
            pend: false,
            wait_gt: false,
            lead: false,
            tracker,
        }
    }

    pub(super) fn call(&mut self, name: &str, args: XmlArgs) -> Vec<Event> {
        let arguments: Map<String, Value> = match args {
            XmlArgs::Value(value) => value.as_object().cloned().unwrap_or_default(),
            XmlArgs::Params(plist) => {
                let props = tool_properties(self.tools.get(name));
                let mut map = Map::new();
                for (key, text, flag) in plist {
                    match flag.as_deref() {
                        Some("true") => {
                            map.insert(key, Value::String(text));
                        }
                        Some("false") => {
                            map.insert(key, serde_json::from_str::<Value>(&text).unwrap_or(Value::String(text)));
                        }
                        _ => {
                            let schema = props.get(&key);
                            map.insert(key, decode_param(&text, schema));
                        }
                    }
                }
                map
            }
        };
        let call = ToolCall::new(name.to_string(), arguments);
        let mut out = Vec::new();
        if self.stream_tools {
            let args_text = serde_json::to_string(&Value::Object(call.arguments.clone())).expect("serialises");
            out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
            out.push(Event::with_call(EventKind::ToolArgs, args_text, Some(call.clone())));
        }
        out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(call)));
        out
    }

    pub(super) fn content(&mut self, out: &mut Vec<Event>, t: &str) {
        if !t.is_empty() {
            self.tracker.track(t);
            out.push(Event::content(t.to_string()));
        }
    }

    pub fn push(&mut self, text: &str, final_: bool) -> Vec<Event> {
        if self.pend && self.wait_gt && !final_ && !text.contains('>') {
            // inside a parameter value: wait for '>'
            self.buf.push_str(text);
            return Vec::new();
        }
        self.buf.push_str(text);
        let mut out: Vec<Event> = Vec::new();
        while !self.buf.is_empty() {
            if self.lead && !self.pend {
                self.buf = self.buf.trim_start().to_string();
                self.lead = self.buf.is_empty();
                if self.buf.is_empty() {
                    break;
                }
            }
            if !self.pend {
                // the opener with the smallest index
                let mut found: Option<(usize, &str)> = None;
                for op in XML_OPENERS {
                    if let Some(i) = self.buf.find(op) {
                        if found.is_none_or(|(j, _)| i < j) {
                            found = Some((i, op));
                        }
                    }
                }
                let (i, op) = match found {
                    Some(f) => f,
                    None => {
                        // a call drops the whitespace before it
                        let hb = hold_back(&self.buf, &XML_OPENERS);
                        let head = &self.buf[..self.buf.len() - hb];
                        let keep = head.trim_end().len();
                        let t = self.buf[..keep].to_string();
                        self.content(&mut out, &t);
                        self.buf = self.buf[keep..].to_string();
                        break;
                    }
                };
                let snap = self.tracker.snap();
                self.tracker.track(&self.buf[..i]);
                let quoted = self.tracker.in_code(true);
                self.tracker.restore(&snap);
                if quoted {
                    // an example in code (a fence or backticks) is text
                    let t = self.buf[..i + op.len()].to_string();
                    self.content(&mut out, &t);
                    self.buf = self.buf[i + op.len()..].to_string();
                    continue;
                }
                let cut = self.buf[..i].trim_end().len();
                let t = self.buf[..cut].to_string();
                self.content(&mut out, &t);
                self.buf = self.buf[cut..].to_string();
                self.pend = true;
                self.wait_gt = false;
            }
            let body = self.buf.trim_start();
            let ws = self.buf.len() - body.len();
            let r = parse_xml(body, &self.tools, final_);
            match r {
                Parsed::More { wait_gt } => {
                    self.wait_gt = wait_gt;
                    break;
                }
                Parsed::No => {
                    self.pend = false;
                    self.wait_gt = false;
                    // text after all: the whitespace and the opener
                    let opener = XML_OPENERS.iter().find(|o| body.starts_with(**o)).copied().unwrap();
                    let take = ws + opener.len();
                    let t = self.buf[..take].to_string();
                    self.content(&mut out, &t);
                    self.buf = self.buf[take..].to_string();
                    continue;
                }
                Parsed::Ok((calls, consumed)) => {
                    self.pend = false;
                    self.wait_gt = false;
                    let rest = body[consumed..].to_string();
                    for call in calls {
                        out.extend(self.call(&call.name, call.args));
                    }
                    self.buf = rest;
                    self.lead = true;
                    self.tracker.reset_track(false);
                }
            }
        }
        if final_ && !self.buf.is_empty() {
            let t = self.buf.clone();
            self.content(&mut out, &t);
            self.buf = String::new();
            self.pend = false;
            self.wait_gt = false;
        }
        out
    }
}

// ─── Inkling2Parser (serve/models/inkling2.py:548-576) ───────────────────────────────────────────────────────────
