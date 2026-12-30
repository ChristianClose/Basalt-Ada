#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The --debug request line
// ---------------------------------------------------------------------------

/// `--debug`: one compact line per request. Mirrors `_debug_req` in `serve/service.py`. The DEBUG gate
/// is `crate::service_core::DEBUG`; the line itself is [`debug_req_line`], pure so its format is
/// testable while the gate is off. `max_new` and `prompt_tokens` stand in for Python's ints (the
/// callers cast their counts).
#[allow(dead_code)] // staged: the chat handlers' orchestration (p4-handler) calls it, as handler_chat.py does.
pub(crate) fn debug_req(
    api: &str,
    req: &Value,
    messages: &[Value],
    tools: Option<&[Value]>,
    max_new: i64,
    thinking: bool,
    prompt_tokens: i64,
) {
    if !crate::service_core::DEBUG.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    println!(
        "{}",
        debug_req_line(api, req, messages, tools, max_new, thinking, prompt_tokens)
    );
}

/// The one compact line, as `_debug_req` prints it: the request's shape, its raw token caps, and a
/// preview of the last message's content. Deviations from Python, both on paths the handlers do not
/// reach today: a non-string `content` reads as its JSON form where `str(body)` would render Python's
/// own spelling (a bool body would read `true`, not `True`), and a part's non-string `text` reads as
/// its JSON form where Python's `" ".join` would raise.
pub(super) fn debug_req_line(
    api: &str,
    req: &Value,
    messages: &[Value],
    tools: Option<&[Value]>,
    max_new: i64,
    thinking: bool,
    prompt_tokens: i64,
) -> String {
    // `last = messages[-1] if messages else {}`; a null stands in for the empty dict, whose `.get`
    // reads None exactly as `{}`'s does.
    let last = messages.last().unwrap_or(&Value::Null);
    let body_text = match last.get("content") {
        // `" ".join(p.get("text", "") for p in body if isinstance(p, dict))`
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|part| match part {
                Value::Object(_) => Some(match part.get("text") {
                    Some(Value::String(text)) => text.clone(),
                    Some(other) => other.to_string(),
                    None => String::new(),
                }),
                _ => None,
            })
            .collect::<Vec<String>>()
            .join(" "),
        // `str(body or "")`: an empty string, an empty list and None all preview as nothing.
        Some(Value::String(text)) if !text.is_empty() => text.clone(),
        Some(other) if !other.is_null() => other.to_string(),
        _ => String::new(),
    };
    // `preview = (str(body or "")[:80]).replace("\n", " ")` — the slice is by characters, as Python's is.
    let preview: String = body_text
        .chars()
        .take(DEBUG_PREVIEW_CHARS)
        .collect::<String>()
        .replace('\n', " ");

    let field = |key: &str| py_repr(req.get(key).unwrap_or(&Value::Null));
    let py_bool = |value: bool| if value { "True" } else { "False" };
    format!(
        "[server] req {api}: msgs={} tools={} max_tokens_raw={}/{} max_new={max_new} \
         thinking={} stream={} prompt_tokens={prompt_tokens} last={}:{}",
        messages.len(),
        tools.map_or(0, <[Value]>::len),
        field("max_tokens"),
        field("max_completion_tokens"),
        py_bool(thinking),
        py_bool(py_truthy(req.get("stream").unwrap_or(&Value::Null))),
        py_repr(last.get("role").unwrap_or(&Value::Null)),
        py_repr(&Value::String(preview)),
    )
}

/// How many characters of the last message's content the debug line previews, matching `[:80]` in
/// `_debug_req`.
pub(super) const DEBUG_PREVIEW_CHARS: usize = 80;


