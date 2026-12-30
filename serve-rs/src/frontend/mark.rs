#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------- marking

/// Python's `_mark_with`: swap every literal tag in `text` for its mark.
pub fn mark_with(text: &str, m: &TagMatcher) -> String {
    let pat = match &m.pat {
        Some(p) => p,
        None => return text.to_string(),
    };
    if !m.prefix.is_empty() && !text.contains(m.prefix.as_str()) {
        return text.to_string();
    }
    if m.single_pass {
        return pat
            .replace_all(text, |caps: &Captures| {
                let matched = caps.get(0).expect("a match").as_str();
                m.mark_of(matched)
            })
            .into_owned();
    }
    if !pat.is_match(text) {
        return text.to_string();
    }
    let mut out = text.to_string();
    for (tag, mark) in &m.pairs {
        if out.contains(tag.as_str()) {
            out = out.replace(tag.as_str(), mark.as_str());
        }
    }
    out
}

/// Python's `_mark` (public so the service + tests can mark a bare string).
pub fn mark(text: &str, tags: &[(String, String)]) -> String {
    let m = matcher_for(tags);
    mark_with(text, &m)
}

/// Python's `_is_source`: an image/video item's source never reaches the prompt as text.
pub(super) fn is_source(item: &Map<String, Value>, key: &str) -> bool {
    key == "source"
        && item
            .get("type")
            .and_then(|t| t.as_str())
            .is_some_and(|t| t == "image" || t == "video")
}

/// Python's `_mark_deep_with`: mark every string inside a JSON value, sparing sources.
pub(super) fn mark_deep_with(v: &Value, m: &TagMatcher) -> Value {
    match v {
        Value::String(s) => Value::String(mark_with(s, m)),
        Value::Object(obj) => Value::Object(
            obj.iter()
                .map(|(k, x)| {
                    if is_source(obj, k) {
                        (k.clone(), x.clone())
                    } else {
                        (k.clone(), mark_deep_with(x, m))
                    }
                })
                .collect(),
        ),
        Value::Array(arr) => Value::Array(arr.iter().map(|x| mark_deep_with(x, m)).collect()),
        other => other.clone(),
    }
}

pub fn mark_deep(v: &Value, tags: &[(String, String)]) -> Value {
    let m = matcher_for(tags);
    mark_deep_with(v, &m)
}

/// Python's `_has_tag_with`: does any string inside `v` carry a literal tag?
pub(super) fn has_tag_with(v: &Value, m: &TagMatcher) -> bool {
    let pat = match &m.pat {
        Some(p) => p,
        None => return false,
    };
    match v {
        Value::String(s) => {
            (m.prefix.is_empty() || s.contains(m.prefix.as_str())) && pat.is_match(s)
        }
        Value::Object(obj) => obj
            .iter()
            .any(|(k, x)| !is_source(obj, k) && has_tag_with(x, m)),
        Value::Array(arr) => arr.iter().any(|x| has_tag_with(x, m)),
        _ => false,
    }
}

/// Python's `_has_tag` (public so the service + tests can probe a value).
pub fn has_tag(v: &Value, tags: &[(String, String)]) -> bool {
    let m = matcher_for(tags);
    has_tag_with(v, &m)
}

// ------------------------------------------------------------------------- the tool-result wrap

pub(super) fn wrapped_tool_result(text: &str) -> bool {
    let body = text.trim();
    body.chars().count() >= TOOL_RESULT_OPEN.chars().count() + TOOL_RESULT_CLOSE.chars().count()
        && body.starts_with(TOOL_RESULT_OPEN)
        && body.ends_with(TOOL_RESULT_CLOSE)
}

/// Python's `wrap` inside `_keep_tool_result_wrap`: mark the text around a kept `<tool_response>`/`</tool_response>`
/// pair, leaving the outer pair as the real markers.
pub(super) fn wrap_tool_result(text: &str, first: bool, last: bool, m: &TagMatcher) -> String {
    let i: usize = if first {
        text.find(TOOL_RESULT_OPEN).expect("the body starts with the open marker") + TOOL_RESULT_OPEN.len()
    } else {
        0
    };
    let j: usize = if last {
        text.rfind(TOOL_RESULT_CLOSE).expect("the body ends with the close marker")
    } else {
        text.len()
    };
    let mut out = String::new();
    if first {
        out.push_str(&mark_with(&text[..i - TOOL_RESULT_OPEN.len()], m));
        out.push_str(TOOL_RESULT_OPEN);
    }
    out.push_str(&mark_with(&text[i..j], m));
    if last {
        out.push_str(TOOL_RESULT_CLOSE);
        out.push_str(&mark_with(&text[j + TOOL_RESULT_CLOSE.len()..], m));
    }
    out
}

/// Python's `_keep_tool_result_wrap`: a user message whose whole text is `<tool_response>...</tool_response>` keeps
/// that outer pair as the real markers (the template tells such a turn from a question by exactly that pair); only
/// the text inside is marked. `None`: not such a message.
pub fn keep_tool_result_wrap(content: &Value, m: &TagMatcher) -> Option<Value> {
    if let Value::String(text) = content {
        return wrapped_tool_result(text)
            .then(|| Value::String(wrap_tool_result(text, true, true, m)));
    }
    let arr = match content {
        Value::Array(a) => a,
        _ => return None,
    };
    if arr.is_empty() {
        return None;
    }
    for x in arr {
        let obj = match x {
            Value::Object(o) => o,
            _ => return None,
        };
        let text_ok = obj.get("text").is_some_and(|t| t.is_string());
        let image = obj.get("type").and_then(|t| t.as_str()) == Some("image");
        if !text_ok && !image {
            return None;
        }
    }
    let texts: Vec<&str> = arr
        .iter()
        .map(|x| x.as_object().and_then(|o| o.get("text")).and_then(|t| t.as_str()).unwrap_or(""))
        .collect();
    let joined: String = texts.concat();
    if !wrapped_tool_result(&joined) {
        return None;
    }
    if !(texts[0].trim_start().starts_with(TOOL_RESULT_OPEN)
        && texts[texts.len() - 1].trim_end().ends_with(TOOL_RESULT_CLOSE))
    {
        return None; // the pair is split inside a part: mark it all
    }
    if arr.len() == 1 {
        let mut obj = arr[0].as_object().expect("an object").clone();
        obj.insert("text".to_string(), Value::String(wrap_tool_result(texts[0], true, true, m)));
        return Some(Value::Array(vec![Value::Object(obj)]));
    }
    let mut out: Vec<Value> = Vec::new();
    let mut first_obj = arr[0].as_object().expect("an object").clone();
    first_obj.insert("text".to_string(), Value::String(wrap_tool_result(texts[0], true, false, m)));
    out.push(Value::Object(first_obj));
    for x in &arr[1..arr.len() - 1] {
        out.push(mark_deep_with(x, m));
    }
    let mut last_obj = arr[arr.len() - 1].as_object().expect("an object").clone();
    last_obj.insert(
        "text".to_string(),
        Value::String(wrap_tool_result(texts[texts.len() - 1], false, true, m)),
    );
    out.push(Value::Object(last_obj));
    Some(Value::Array(out))
}

// ------------------------------------------------------------------------- the message-level entry points

/// Python's `mark_think_literals`: `(messages, tools, changed)` with the literal tags in their text swapped for the
/// marks. An assistant message opening with a whole `<think>...</think>` block keeps it, and its answer keeps the
/// tool tags of a call a client replays; its thinking keeps every tag as text.
pub fn mark_think_literals(
    messages: &[Value],
    tools: Option<&Value>,
    tags: &[(String, String)],
) -> (Vec<Value>, Option<Value>, bool) {
    let tags_m = matcher_for(tags);
    let unchanged = messages.is_empty()
        && tools.is_none_or(|t| !has_tag_with(t, &tags_m))
        && !has_tag_with(&Value::Array(messages.to_vec()), &tags_m);
    // The early-out: no matcher, or no tag anywhere in the messages or tools.
    if tags_m.pat.is_none()
        || (!has_tag_with(&Value::Array(messages.to_vec()), &tags_m)
            && !tools.is_some_and(|t| has_tag_with(t, &tags_m)))
    {
        return (messages.to_vec(), tools.cloned(), false);
    }
    let _ = unchanged;
    // What an assistant message keeps as written: the literal tags minus the tool tags.
    let own: Vec<(String, String)> = tags
        .iter()
        .filter(|(t, _)| !TOOL_LITERAL_TAGS.iter().any(|(tt, _)| tt == t))
        .cloned()
        .collect();
    let own_m = matcher_for(&own);
    let mut out: Vec<Value> = Vec::new();
    for msg in messages {
        let mut m: Map<String, Value> = match msg {
            Value::Object(o) => o.clone(),
            _ => continue,
        };
        let content = m.get("content").cloned();
        let assistant = m.get("role").and_then(|r| r.as_str()) == Some("assistant");
        let mine: &TagMatcher = if assistant { &own_m } else { &tags_m };
        let keys: Vec<String> = m.keys().cloned().collect();
        for k in keys {
            if k == "role" {
                continue;
            }
            if let Some(v) = m.get(&k) {
                let marked = if assistant && k == "reasoning_content" {
                    mark_deep_with(v, &tags_m) // its thinking is private text: every tag is markup
                } else {
                    mark_deep_with(v, mine)
                };
                m.insert(k, marked);
            }
        }
        if m.get("role").and_then(|r| r.as_str()) == Some("user") {
            if let Some(c) = &content {
                if let Some(kept) = keep_tool_result_wrap(c, &tags_m) {
                    m.insert("content".to_string(), kept);
                }
            }
        }
        if assistant {
            if let Some(Value::String(cs)) = &content {
                if cs.trim_start().starts_with("<think>") && cs.contains("</think>") {
                    let think = "<think>";
                    let ithink = "</think>";
                    let i = cs.find(think).expect("starts with it") + think.len();
                    let j = cs.find(ithink).expect("it is contained");
                    let inner = if j >= i { mark_with(&cs[i..j], mine) } else { String::new() };
                    let tail = mark_with(&cs[j + ithink.len()..], mine);
                    m.insert(
                        "content".to_string(),
                        Value::String(format!("{}{}{}{}", &cs[..i], inner, ithink, tail)),
                    );
                }
            }
        }
        out.push(Value::Object(m));
    }
    let marked_tools = tools.map(|t| mark_deep_with(t, &tags_m));
    (out, marked_tools, true)
}

/// Python's `unmark_think_literals`: the prompt with marks restored to tag text, and those tags' (start, end)
/// CHARACTER spans to encode as plain text.
pub fn unmark_think_literals(prompt: &str, tags: &[(String, String)]) -> (String, Vec<(usize, usize)>) {
    let um = unmark_matcher_for(tags);
    let pat = match &um.pat {
        Some(p) => p,
        None => return (prompt.to_string(), Vec::new()),
    };
    if um.all_non_ascii && prompt.is_ascii() {
        return (prompt.to_string(), Vec::new());
    }
    let mut out = String::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize; // byte offset in the prompt
    let mut n = 0usize; // character offset in the result
    for caps in pat.captures_iter(prompt) {
        let m = caps.get(0).expect("a match");
        let start = m.start();
        let verbatim = &prompt[pos..start];
        out.push_str(verbatim);
        n += verbatim.chars().count();
        let mark = m.as_str();
        let tag = um
            .map
            .get(mark)
            .cloned()
            .unwrap_or_else(|| panic!("the mark regex only matches its own marks: {mark}"));
        out.push_str(&tag);
        let tag_len = tag.chars().count();
        spans.push((n, n + tag_len));
        n += tag_len;
        pos = m.end();
    }
    if spans.is_empty() {
        return (prompt.to_string(), Vec::new());
    }
    out.push_str(&prompt[pos..]);
    (out, spans)
}

