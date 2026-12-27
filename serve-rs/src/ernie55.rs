//! The ERNIE 5.5 Flash dialect: a pure-Python prompt renderer matching Baidu's `encoding_ernie.py`,
//! `<ernie:think>` reasoning and `<ernie:tool_call>` XML-parameter tool calls.
//!
//! A reply is optional reasoning ending in `</ernie:think>` (or in the start of a call block), the answer,
//! then `<ernie:tool_call>` holding `<invoke name="N"><parameter name="K">V</parameter>...</invoke>`
//! elements: string values are written raw, non-string values as JSON (resolved via tool schema when present).
//!
//! Python→Rust correspondence (`serve/models/ernie55.py`):
//! - The renderer is not Jinja: [`Ernie55Template::render`] reproduces `Ernie55Template.render` over the
//!   request's JSON messages, taking the Python signature's named options (`enable_thinking`,
//!   `reasoning_effort`, `preserve_thinking`, `parallel_tool_calls`, `sort_keys`) from the kwargs map —
//!   the same seam [`ChatTemplate::render`] presents, so the service layer drives either the same way.
//!   Its `ValueError`s become [`TemplateRequestError`]s; a malformed tool-call arguments string is
//!   `json.loads`'s `JSONDecodeError` and a non-object one its `TypeError`, also refused as
//!   `TemplateRequestError`s. A non-object message entry would raise `AttributeError` in Python; here a
//!   missing `role`/`content` reads as absent.
//! - `_json(value, sort_keys)` is `json.dumps(..., ensure_ascii=False, sort_keys=...)`: [`py_json_dumps`].
//!   The parser's insertion-order dumps (`json.dumps(key)`, `json.dumps(value)`) are [`py_json_dump`]; a
//!   string's `json.dumps(s)[1:-1]` is the escaped content, [`py_json_dump`] of the string minus its
//!   surrounding quotes.
//! - Python's `str(value)` (`str(fn["name"])`, `str(k)`, `str(item.get("text", ""))`) is [`py_str`]: a
//!   string verbatim, anything else in its [`py_repr`] spelling, absent text as `""`. Python truthiness
//!   (`preserve_thinking or …`, `call.get("function") or call`, `if calls:`) is [`is_truthy`]; the
//!   `in (False, 0, "false")` off-switch check is [`is_disabled`].
//! - Python's `isinstance(level, int)` guard in `effort_level` also catches JSON bools, as the base's does.
//! - Python's `Ernie55` does not override `video_text`: the base `Dialect` raises `NotImplementedError`,
//!   so [`Dialect::video_text`] is `unimplemented!` here.
//!
//! Staged like the other dialects: `template()`/`parser()` are inherent methods (the common
//! `Template`/`Parser` trait lands with the service layer, p4-router-service), and `dialect_for` accepts
//! `ernie55`. The service-level tests of `test_ernie55_dialect.py` (the effort vocabulary through
//! `Service.render_prompt`, the literal-tag encoding through `Service.encode_prompt`) land with
//! p4-router-service.
#![allow(dead_code)] // TODO(p5-dialects + p4-router-service): no production caller until the service layer drives it.

use crate::chat_template::{py_json_dumps, TemplateRequestError};
use crate::dialect::{Caps, Dialect};
use crate::qwen4::{is_truthy, py_json_dump, py_repr};
use crate::tool_calls::{
    decode_param, hold_back, text_kinds, tool_properties, Event, EventKind, ToolCall,
};
use regex::Regex;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::LazyLock;

// ---------------------------------------------------------------- the protocol's tokens

pub const PAD: &str = "<|ERNIE_PAD|>";
pub const BEGIN: &str = "<|ERNIE_BEGIN|>";
pub const MASK: &str = "<|ERNIE_MASK|>";
pub const START: &str = "<|ernie:im_start|>";
pub const END: &str = "<|ernie:im_end|>";
pub const SYS_START: &str = "<ernie:system_setting>";
pub const SYS_END: &str = "</ernie:system_setting>";
pub const GLOBAL_START: &str = "<ernie:global_setting>";
pub const GLOBAL_END: &str = "</ernie:global_setting>";
pub const TOOL_LIST_START: &str = "<ernie:tool_list>";
pub const TOOL_LIST_END: &str = "</ernie:tool_list>";
pub const OUTPUT: &str = "<ernie:tool_output>";
pub const OUTPUT_END: &str = "</ernie:tool_output>";
pub const CALL: &str = "<ernie:tool_call>";
pub const CALL_END: &str = "</ernie:tool_call>";
pub const THINK: &str = "<ernie:think>";
pub const THINK_END: &str = "</ernie:think>";

/// Python's `OWN_TOKENS`, in the order their marks are dealt from [`MARK0`].
pub const OWN_TOKENS: [&str; 17] = [
    PAD,
    BEGIN,
    MASK,
    START,
    END,
    SYS_START,
    SYS_END,
    GLOBAL_START,
    GLOBAL_END,
    TOOL_LIST_START,
    TOOL_LIST_END,
    OUTPUT,
    OUTPUT_END,
    CALL,
    CALL_END,
    THINK,
    THINK_END,
];

/// Python's `MARK0`: the private-use marks standing for ERNIE tokens while rendering.
const MARK0: u32 = 0xF2500;

pub const INVOKE_START: &str = "<invoke";
pub const INVOKE_END: &str = "</invoke>";
pub const PARAM_START: &str = "<parameter";
pub const PARAM_END: &str = "</parameter>";

/// Python's `INVOKE_HEAD`: an invoke's opening, capturing the tool name in group 1.
static INVOKE_HEAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"^<invoke[ \t]+name="([^">\r\n]*)">"#).expect("the invoke head pattern compiles"));

/// Python's `PARAM_HEAD`: a parameter's opening, capturing its name in group 1.
static PARAM_HEAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"^<parameter[ \t]+name="([^">\r\n]*)">"#).expect("the parameter head pattern compiles"));

/// Python's `REASONING_EFFORTS`: the effort levels the renderer accepts.
const REASONING_EFFORTS: [&str; 3] = ["low", "medium", "high"];

// ---------------------------------------------------------------- helpers

/// Python's `_json(value, sort_keys)`: `json.dumps(value, ensure_ascii=False, sort_keys=sort_keys)`.
fn json_dumps(value: &Value, sort_keys: bool) -> String {
    py_json_dumps(value, sort_keys)
}

/// A string's `json.dumps(s, ensure_ascii=False)[1:-1]`: its JSON-escaped content without the quotes.
fn escaped_inner(s: &str) -> String {
    let dumped = py_json_dump(&Value::String(s.to_string()));
    dumped[1..dumped.len() - 1].to_string()
}

/// Python's `str(value)`: a string verbatim, anything else in its Python spelling, absent as `""`.
fn py_str(value: Option<&Value>) -> String {
    match value {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => py_repr(other),
    }
}

/// Python's `value in (False, 0, "false")` — the off-switch of a boolean template option.
fn is_disabled(value: &Value) -> bool {
    match value {
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s == "false",
        _ => false,
    }
}

/// Python's `_content_text(content)`: a string content as it is; a list of `{type: text, text: …}`
/// parts joined; anything else (including a missing content) the empty string.
fn content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut parts: Vec<String> = Vec::new();
            for item in items {
                if let Some(obj) = item.as_object() {
                    if obj.get("type").and_then(|v| v.as_str()) == Some("text") {
                        parts.push(py_str(obj.get("text")));
                    }
                }
            }
            parts.concat()
        }
        _ => String::new(),
    }
}

/// Python's `_head_prefix(s, start)`: true when `s` may still grow into `<start name="...">`.
fn head_prefix(s: &str, start: &str) -> bool {
    if start.starts_with(s) {
        return true;
    }
    if !s.starts_with(start) || s.contains('>') || s.contains('\n') || s.contains('\r') {
        return false;
    }
    // `s` is longer than `start` here (`start.starts_with(s)` above caught the equal case), so `rest`
    // is non-empty.
    let rest = &s[start.len()..];
    match rest.chars().next() {
        Some(c) if c == ' ' || c == '\t' => {}
        _ => return false,
    }
    let attr = rest.trim_start_matches([' ', '\t']);
    if attr.is_empty() || "name=\"".starts_with(attr) {
        return true;
    }
    if !attr.starts_with("name=\"") {
        return false;
    }
    let tail = &attr["name=\"".len()..];
    match tail.find('"') {
        // The name is either not closed yet or closed exactly at the end: still a possible head.
        None => true,
        Some(q) => q + 1 == tail.len(),
    }
}

// ---------------------------------------------------------------- the renderer

/// Python's `Ernie55Template`: renders conversations in ERNIE 5.5's chat protocol without Jinja,
/// matching `encoding_ernie.py`.
#[derive(Default)]
pub struct Ernie55Template;

impl Ernie55Template {
    /// Python's `Ernie55Template.render`. The named options the Python signature takes as parameters
    /// (`enable_thinking`, `reasoning_effort`, `preserve_thinking`, `parallel_tool_calls`, `sort_keys`)
    /// are read from `kwargs`; unknown keys are ignored, like Python's `**_`.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        let messages = messages
            .as_array()
            .filter(|messages| !messages.is_empty())
            .ok_or_else(|| TemplateRequestError {
                message: "messages must be a non-empty list of message dictionaries".to_string(),
            })?;

        let enable_thinking = kwargs.get("enable_thinking").cloned().unwrap_or(Value::Bool(true));
        let thinking_off = is_disabled(&enable_thinking);
        let reasoning_effort = kwargs.get("reasoning_effort").cloned().unwrap_or(Value::Null);
        let preserve_thinking =
            kwargs.get("preserve_thinking").cloned().unwrap_or(Value::Bool(true));
        let parallel_tool_calls =
            kwargs.get("parallel_tool_calls").cloned().unwrap_or(Value::Bool(true));
        let sort_keys = match kwargs.get("sort_keys") {
            Some(v) => is_truthy(v),
            None => true,
        };

        // Python's per-tool wrap: a bare function object (no "function" and no "type" key) gets the
        // envelope; anything else passes through untouched.
        let mut wrapped_tools: Vec<Value> = Vec::new();
        if let Some(tools) = tools.and_then(|t| t.as_array()) {
            for t in tools {
                let bare = t
                    .as_object()
                    .map(|o| !o.contains_key("function") && !o.contains_key("type"))
                    .unwrap_or(false);
                if bare {
                    wrapped_tools.push(serde_json::json!({"type": "function", "function": t}));
                } else {
                    wrapped_tools.push(t.clone());
                }
            }
        }

        // System header block
        let mut parts: Vec<String> =
            vec![MASK.to_string(), START.to_string(), "system\n".to_string()];
        if messages[0].get("role").and_then(|v| v.as_str()) == Some("system") {
            let sys_text = content_text(messages[0].get("content"));
            parts.extend([
                SYS_START.to_string(),
                "\n".to_string(),
                sys_text,
                "\n".to_string(),
                SYS_END.to_string(),
                "\n".to_string(),
            ]);
        }

        parts.push(GLOBAL_START.to_string());
        if !thinking_off {
            let effort = if reasoning_effort.is_null() {
                Value::String("high".to_string())
            } else {
                reasoning_effort.clone()
            };
            match &effort {
                Value::String(text) if REASONING_EFFORTS.contains(&text.as_str()) => {
                    parts.push(format!("\nreasoning_effort={text}"));
                }
                other => {
                    return Err(TemplateRequestError {
                        message: format!(
                            "reasoning_effort must be one of ('low', 'medium', 'high'), got {}",
                            py_repr(other)
                        ),
                    });
                }
            }
        }
        if !wrapped_tools.is_empty() && !is_disabled(&parallel_tool_calls) {
            parts.push("\nparallel_tool_calls=True".to_string());
        }
        parts.push("\n".to_string());
        parts.push(GLOBAL_END.to_string());

        if !wrapped_tools.is_empty() {
            let rendered: Vec<String> = wrapped_tools
                .iter()
                .map(|t| json_dumps(t, sort_keys))
                .collect();
            parts.push("\n".to_string());
            parts.push(TOOL_LIST_START.to_string());
            parts.push("\n[".to_string());
            parts.push(rendered.join(", "));
            parts.push("]\n".to_string());
            parts.push(TOOL_LIST_END.to_string());
        }
        parts.push(END.to_string());
        parts.push("\n".to_string());

        // Index of the last user message so preserve_thinking=False drops earlier turns' thoughts
        let mut last_user: i64 = -1;
        for (i, m) in messages.iter().enumerate() {
            if m.get("role").and_then(|v| v.as_str()) == Some("user") {
                last_user = i as i64;
            }
        }

        // Conversation turns
        let mut body: Vec<String> = Vec::new();
        let n = messages.len();
        for (i, msg) in messages.iter().enumerate() {
            let role = msg.get("role");
            let role_name = match role.and_then(|v| v.as_str()) {
                Some(r @ ("system" | "user" | "assistant" | "tool")) => r,
                _ => {
                    return Err(TemplateRequestError {
                        message: format!("unsupported role {}", py_str(role)),
                    });
                }
            };
            let mut text = content_text(msg.get("content"));
            if role_name == "user" || (role_name == "system" && i > 0) {
                body.push(START.to_string());
                body.push(role_name.to_string());
                body.push("\n".to_string());
                body.push(text);
                body.push(END.to_string());
                body.push("\n".to_string());
            } else if role_name == "assistant" {
                // The reasoning text: `thoughts`, else `reasoning_content`, else split out of the
                // content text at the think tags.
                let mut reasoning: Option<String> = None;
                for key in ["thoughts", "reasoning_content"] {
                    if let Some(Value::String(s)) = msg.get(key) {
                        reasoning = Some(s.clone());
                        break;
                    }
                }
                if reasoning.is_none() {
                    if let Some(first) = text.find(THINK_END) {
                        let start = text[..first].rfind(THINK);
                        reasoning = Some(match start {
                            Some(at) => text[at + THINK.len()..first].to_string(),
                            None => text[..first].to_string(),
                        });
                        let after =
                            text.rfind(THINK_END).expect("the first close is a close") + THINK_END.len();
                        text = text[after..].to_string();
                    } else {
                        reasoning = Some(String::new());
                    }
                }
                let reasoning = reasoning.unwrap_or_default();
                let keep_thought =
                    !thinking_off && (is_truthy(&preserve_thinking) || i as i64 > last_user);
                body.push(START.to_string());
                body.push("assistant\n".to_string());
                body.push(THINK.to_string());
                if keep_thought && !reasoning.trim().is_empty() {
                    body.push(reasoning);
                }
                body.push(THINK_END.to_string());
                body.push(text);

                let calls = msg.get("tool_calls").and_then(|v| v.as_array());
                if let Some(calls) = calls.filter(|calls| !calls.is_empty()) {
                    body.push(format!("{CALL}\n"));
                    for call in calls {
                        // Python's `fn = call.get("function") or call`: the function envelope when
                        // present and truthy, else the call itself.
                        let fn_obj = match call.get("function") {
                            Some(f) if is_truthy(f) => f,
                            _ => call,
                        };
                        // Python's `str(fn["name"])` raises KeyError on a missing name; here it reads
                        // as the empty string.
                        body.push(format!("<invoke name=\"{}\">", py_str(fn_obj.get("name"))));
                        // Python's arguments resolution: absent → {}, a string → JSON-parsed (blank →
                        // {}), and whatever remains must be an object.
                        let arguments = match fn_obj.get("arguments") {
                            None | Some(Value::Null) => Value::Object(Map::new()),
                            Some(Value::String(s)) => {
                                if s.trim().is_empty() {
                                    Value::Object(Map::new())
                                } else {
                                    serde_json::from_str::<Value>(s).map_err(|e| {
                                        TemplateRequestError {
                                            message: format!(
                                                "tool call arguments must be a JSON object or JSON object string: {e}"
                                            ),
                                        }
                                    })?
                                }
                            }
                            Some(other) => other.clone(),
                        };
                        let arguments = arguments.as_object().ok_or_else(|| TemplateRequestError {
                            message: "tool call arguments must be a JSON object or JSON object string"
                                .to_string(),
                        })?;
                        let mut keys: Vec<&String> = arguments.keys().collect();
                        if sort_keys {
                            keys.sort();
                        }
                        for k in keys {
                            let val = &arguments[k];
                            let val_text = match val {
                                Value::String(s) => s.clone(),
                                other => json_dumps(other, sort_keys),
                            };
                            body.push(format!("<parameter name=\"{k}\">"));
                            body.push(val_text);
                            body.push(PARAM_END.to_string());
                        }
                        body.push(format!("{INVOKE_END}\n"));
                    }
                    body.push(CALL_END.to_string());
                }
                body.push(END.to_string());
                body.push("\n".to_string());
            } else if role_name == "tool" {
                // Consecutive tool messages share one tool turn block.
                if i == 0 || messages[i - 1].get("role").and_then(|v| v.as_str()) != Some("tool") {
                    body.push(format!("{START}tool"));
                }
                body.push("\n".to_string());
                body.push(OUTPUT.to_string());
                body.push(text);
                body.push(OUTPUT_END.to_string());
                if i == n - 1 || messages[i + 1].get("role").and_then(|v| v.as_str()) != Some("tool") {
                    body.push(format!("{END}\n"));
                }
            }
            // A system message at index 0 contributes nothing here: the header block carries it.
        }

        let body_str = body.concat();
        let body_str = body_str.trim_matches('\n');
        if !body_str.is_empty() {
            parts.push(body_str.to_string());
        }

        if add_generation_prompt {
            let prefix = if thinking_off {
                format!("{THINK}{THINK_END}")
            } else {
                THINK.to_string()
            };
            parts.push("\n".to_string());
            parts.push(START.to_string());
            parts.push("assistant\n".to_string());
            parts.push(prefix);
        }

        Ok(parts.concat())
    }
}

// ---------------------------------------------------------------- the parser

/// The parser's channel state: Python's `"reasoning"` / `"content"` / `"call"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    Call,
}

/// Where inside a call block the parser is: Python's `"between"` / `"invoke"` / `"value"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sub {
    Between,
    Invoke,
    Value,
}

/// Python's `Ernie55Parser`: incremental parser of ERNIE 5.5 assistant output. `state` is reasoning,
/// content or call; text is held back while it may still be the prefix of a protocol marker.
pub struct Ernie55Parser {
    state: State,
    buf: String,
    stream_tools: bool,
    /// The tools' parameter schemas by name: `self.props` in Python.
    props: HashMap<String, Map<String, Value>>,
    sub: Sub,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    first: bool,
    key: String,
    schema: Option<Value>,
    text_value: bool,
    raw: String,
    block_called: bool,
}

impl Ernie55Parser {
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let mut props: HashMap<String, Map<String, Value>> = HashMap::new();
        if let Some(tools) = tools {
            for t in tools {
                // Python's dict comprehension: `{t.get("name"): _tool_properties(t) for t in tools
                // if isinstance(t, dict)}`. A tool without a string name can never be looked up by a
                // call's name, so it is skipped; a repeated name keeps the last, like the dict.
                if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
                    props.insert(name.to_string(), tool_properties(Some(t)));
                }
            }
        }
        Self {
            state: if thinking { State::Reasoning } else { State::Content },
            buf: String::new(),
            stream_tools,
            props,
            sub: Sub::Between,
            call: None,
            args: Map::new(),
            first: true,
            key: String::new(),
            schema: None,
            text_value: false,
            raw: String::new(),
            block_called: false,
        }
    }

    /// Python's `_args`: one streamed argument piece, only while tool streaming is on.
    fn args_event(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            out.push(Event::with_call(EventKind::ToolArgs, piece.to_string(), self.call.clone()));
        }
    }

    /// Python's `_end_call`: close the streamed JSON, emit the completed call, clear it.
    fn end_call(&mut self, out: &mut Vec<Event>) {
        self.args_event(out, "}");
        if let Some(call) = &self.call {
            let done = ToolCall {
                name: call.name.clone(),
                arguments: self.args.clone(),
                id: call.id.clone(),
            };
            out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(done)));
        }
        self.call = None;
    }

    /// The earliest of (THINK, THINK_END, CALL) in the buffer with its position: Python's
    /// `min([(i, tag) for tag in (…) if (i := buf.find(tag)) >= 0], key=lambda x: x[0])` — the first
    /// tag in the tuple order wins ties (Python's stable min). The three tags never start at the same
    /// position, so the tie-break is belt-and-braces.
    fn earliest_mark(&self) -> Option<(usize, &'static str)> {
        let mut best: Option<(usize, &'static str)> = None;
        for tag in [THINK, THINK_END, CALL] {
            if let Some(at) = self.buf.find(tag) {
                match best {
                    Some((best_at, _)) if best_at <= at => {}
                    _ => best = Some((at, tag)),
                }
            }
        }
        best
    }

    /// Python's `_reasoning`: the earliest mark decides. A THINK mark inside reasoning is only consumed
    /// (the state stays reasoning — a reopened think tag never leaks), THINK_END opens the content, and
    /// CALL opens a call block.
    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        if let Some((at, tag)) = self.earliest_mark() {
            if at > 0 {
                out.push(Event::reasoning(self.buf[..at].to_string()));
            }
            self.buf = self.buf[at + tag.len()..].to_string();
            if tag == THINK_END {
                self.state = State::Content;
            } else if tag == CALL {
                self.state = State::Call;
                self.sub = Sub::Between;
                self.block_called = false;
            }
            return true;
        }
        let keep = hold_back(&self.buf, &[THINK, THINK_END, CALL]);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event::reasoning(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python's `_content`: like [`Ernie55Parser::reasoning`], but a THINK mark opens reasoning and a
    /// stray THINK_END is only consumed.
    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        if let Some((at, tag)) = self.earliest_mark() {
            if at > 0 {
                out.push(Event::content(self.buf[..at].to_string()));
            }
            self.buf = self.buf[at + tag.len()..].to_string();
            if tag == THINK {
                self.state = State::Reasoning;
            } else if tag == CALL {
                self.state = State::Call;
                self.sub = Sub::Between;
                self.block_called = false;
            }
            return true;
        }
        let keep = hold_back(&self.buf, &[THINK, THINK_END, CALL]);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event::content(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python's `_call`: the call-block state machine — between the invokes, inside one, or inside a
    /// parameter's value.
    fn call(&mut self, out: &mut Vec<Event>) -> bool {
        if self.sub == Sub::Between {
            let s = self.buf.trim_start();
            if let Some(rest) = s.strip_prefix(CALL_END) {
                self.buf = rest.to_string();
                self.state = State::Content;
                return true;
            }
            if let Some(caps) = INVOKE_HEAD.captures(s) {
                let name = caps
                    .get(1)
                    .map(|m| m.as_str().to_string())
                    .unwrap_or_default();
                self.call = Some(ToolCall::new(name, Map::new()));
                self.args = Map::new();
                self.first = true;
                self.sub = Sub::Invoke;
                self.block_called = true;
                let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
                self.buf = s[end..].to_string();
                if self.stream_tools {
                    out.push(Event::with_call(EventKind::ToolStart, String::new(), self.call.clone()));
                }
                self.args_event(out, "{");
                return true;
            }
            if !s.is_empty() && !(CALL_END.starts_with(s) || head_prefix(s, INVOKE_START)) {
                if !self.block_called {
                    // A block that never invoked keeps its opener as literal text.
                    out.push(Event::content(CALL.to_string()));
                } else {
                    self.buf = s.to_string();
                }
                self.state = State::Content;
                self.sub = Sub::Between;
                return true;
            }
            return false;
        }

        if self.sub == Sub::Invoke {
            let s = self.buf.trim_start();
            if let Some(rest) = s.strip_prefix(INVOKE_END) {
                self.buf = rest.to_string();
                self.sub = Sub::Between;
                self.end_call(out);
                return true;
            }
            if let Some(rest) = s.strip_prefix(CALL_END) {
                // Materialize first: `end_call` takes `&mut self` while `rest` still borrows `self.buf`.
                let rest = rest.to_string();
                self.end_call(out);
                self.buf = rest;
                self.state = State::Content;
                self.sub = Sub::Between;
                return true;
            }
            if let Some(caps) = PARAM_HEAD.captures(s) {
                let key = caps
                    .get(1)
                    .map(|m| m.as_str().to_string())
                    .unwrap_or_default();
                self.key = key.clone();
                let call_name = self.call.as_ref().map(|c| c.name.clone());
                self.schema = call_name
                    .and_then(|name| self.props.get(&name).cloned())
                    .and_then(|props| props.get(&key).cloned());
                let (text, null) = text_kinds(self.schema.as_ref());
                self.text_value = text && !null;
                self.raw = String::new();
                let separator = if self.first { "" } else { "," };
                self.args_event(
                    out,
                    &format!("{separator}{}:", py_json_dump(&Value::String(key))),
                );
                self.first = false;
                if self.text_value {
                    self.args_event(out, "\"");
                }
                let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
                self.buf = s[end..].to_string();
                self.sub = Sub::Value;
                return true;
            }
            if s.is_empty()
                || INVOKE_END.starts_with(s)
                || CALL_END.starts_with(s)
                || head_prefix(s, PARAM_START)
            {
                return false;
            }
            // Malformed tag or unexpected text inside an invoke: close streamed JSON (no tool_call)
            // and recover — back to a possible next invoke, or out to the content.
            self.args_event(out, "}");
            self.call = None;
            if INVOKE_HEAD.captures(s).is_some() || head_prefix(s, INVOKE_START) {
                self.buf = s.to_string();
                self.sub = Sub::Between;
                return true;
            }
            self.buf = s.to_string();
            self.state = State::Content;
            self.sub = Sub::Between;
            return true;
        }

        // Sub::Value: the parameter's text until its close.
        if let Some(end) = self.buf.find(PARAM_END) {
            let chunk = self.buf[..end].to_string();
            self.raw.push_str(&chunk);
            let decoded = decode_param(&self.raw, self.schema.as_ref());
            let key = self.key.clone();
            self.args.insert(key, decoded.clone());
            if self.text_value {
                // The opening quote streamed at the parameter's head; only this piece's end re-quotes.
                self.args_event(out, &format!("{}\"", escaped_inner(&chunk)));
            } else {
                self.args_event(out, &py_json_dump(&decoded));
            }
            self.buf = self.buf[end + PARAM_END.len()..].to_string();
            self.sub = Sub::Invoke;
            return true;
        }
        let keep = hold_back(&self.buf, &[PARAM_END]);
        let cut = self.buf.len() - keep;
        let text = self.buf[..cut].to_string();
        self.buf = self.buf[cut..].to_string();
        self.raw.push_str(&text);
        if self.text_value {
            self.args_event(out, &escaped_inner(&text));
        }
        false
    }

    /// Python's `feed`: buffer the delta, then process until nothing more can be said.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                State::Reasoning => self.reasoning(&mut out),
                State::Content => self.content(&mut out),
                State::Call => self.call(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// Python's `finish`: flush what the buffers hold. A call still open at the end closes its streamed
    /// JSON but emits no tool_call; a block that never invoked keeps its text as content.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.state == State::Call {
            if self.call.is_some() {
                if self.sub == Sub::Value {
                    self.raw.push_str(&self.buf);
                    if self.text_value {
                        self.args_event(
                            &mut out,
                            &format!("{}\"", escaped_inner(&self.buf)),
                        );
                    } else {
                        let decoded = decode_param(&self.raw, self.schema.as_ref());
                        self.args_event(&mut out, &py_json_dump(&decoded));
                    }
                }
                self.args_event(&mut out, "}");
                self.call = None;
            } else if !self.block_called {
                out.push(Event::content(format!("{CALL}{}", self.buf)));
            }
        } else if !self.buf.is_empty() {
            let text = self.buf.clone();
            out.push(if self.state == State::Reasoning {
                Event::reasoning(text)
            } else {
                Event::content(text)
            });
        }
        self.buf = String::new();
        out
    }
}

// ---------------------------------------------------------------- the dialect

/// Python's `Ernie55`: the ERNIE 5.5 Flash dialect. Implements [`Dialect`] directly; every method below
/// is the override the Python class makes, the rest are the base's.
#[derive(Default)]
pub struct Ernie55;

impl Ernie55 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Ernie55.template`: the pure-Python renderer — the supplied source is not read
    /// (`uses_template_source` is false). Infallible, unlike the Jinja-backed dialects'.
    pub fn template(&self, _source: &str) -> Ernie55Template {
        Ernie55Template
    }

    /// Python's `Ernie55.parser`: the model's own incremental parser.
    pub fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Ernie55Parser {
        Ernie55Parser::new(thinking, tools, stream_tools)
    }
}

impl Dialect for Ernie55 {
    /// Python's `Ernie55.parser`: the ERNIE 5.5 reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Ernie55Parser::new(thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "ernie55"
    }

    fn uses_template_source(&self) -> bool {
        false
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        // the end of a reply and the mask token
        &[END, MASK]
    }

    fn reasoning_close(&self) -> &'static str {
        THINK_END
    }

    fn forced_call_ends_reply(&self) -> bool {
        true
    }

    fn call_newlines(&self) -> usize {
        // the template writes the calls with nothing between
        0
    }

    fn caps(&self) -> Caps {
        // encoding_ernie.py: tools and several calls per turn, an effort of low/medium/high, a leading
        // system turn, and `preserve_thinking`.
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: true,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the template takes it: high, max and xhigh are the template's `high`,
        // everything else passes through. Python's `isinstance(level, int)` admits a bool too.
        let is_int = level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some();
        if is_int {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(match level {
            Value::String(text) if text == "high" || text == "max" || text == "xhigh" => {
                Value::String("high".to_string())
            }
            other => other.clone(),
        })
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        // The frontend's literal tags plus the dialect's own tokens (each marked from MARK0 in
        // `OWN_TOKENS` order; Python's `{**frontend.literal_tags(controls), **own}` — the own marks win);
        // then the whole thing sorts longest first.
        let mut tags: Vec<(String, String)> = crate::dialect::literal_tags(controls);
        for (k, token) in OWN_TOKENS.iter().enumerate() {
            let mark = char::from_u32(MARK0 + k as u32)
                .expect("the dialect's marks stay inside the private-use plane")
                .to_string();
            tags.retain(|(tag, _)| tag != token);
            tags.push((token.to_string(), mark));
        }
        tags.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        tags
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        // Python's Ernie55 does not override video_text: the base Dialect raises NotImplementedError.
        let _ = (times, rows);
        unimplemented!("Ernie55 has no video_text: the base Dialect raises NotImplementedError")
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        let head = format!("{CALL}\n<invoke name=\"");
        match name {
            // Python's `if name` — an empty name is falsy, like None.
            Some(name) if !name.is_empty() => format!("{head}{name}\">"),
            _ => head,
        }
    }
}

// ---------------------------------------------------------------- tests

impl crate::output_parser::ReplyParserState for Ernie55Parser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
}

impl crate::output_parser::Parser for Ernie55Parser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // Inherent methods shadow trait methods of the same name, so this is the inherent `feed`.
        self.feed(delta)
    }
    fn finish(&mut self, _capped: bool) -> Vec<Event> {
        // Python's `finish()` takes no capped flag; the trait's `capped` is ignored.
        self.finish()
    }
    fn buf(&self) -> &str {
        &self.buf
    }
    fn is_base(&self) -> bool {
        // Python: a standalone parser, not an OutputParser subclass.
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect::{dialect_for, Dialect};
    use serde_json::json;

    /// Python's `render` call shape: the kwargs as a map.
    fn render(
        messages: &Value,
        tools: Option<Value>,
        add_generation_prompt: bool,
        kwargs: &[(&str, Value)],
    ) -> Result<String, TemplateRequestError> {
        let kwargs: Map<String, Value> = kwargs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        Ernie55Template.render(messages, tools.as_ref(), add_generation_prompt, &kwargs)
    }

    /// Python's `ParserTests.TOOLS`: the calc schema kitchen sink.
    fn tools() -> Vec<Value> {
        vec![json!({
            "name": "calc",
            "parameters": {
                "type": "object",
                "properties": {
                    "expr": {"type": "string"},
                    "precision": {"type": "integer"},
                    "verbose": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
            },
        })]
    }

    /// Python's `parse`: feed `text` in the pieces the `cuts` (character indices) name, then finish;
    /// return (reasoning, content, completed calls, the streamed argument JSON per call in tool_start
    /// order).
    fn parse(
        text: &str,
        thinking: bool,
        cuts: &[usize],
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> (String, String, Vec<ToolCall>, Vec<String>) {
        let mut p = Ernie55Parser::new(thinking, tools, stream_tools);
        let chars: Vec<char> = text.chars().collect();
        let mut cut_points: Vec<usize> = cuts.to_vec();
        cut_points.push(chars.len());
        let mut events: Vec<Event> = Vec::new();
        let mut last = 0;
        for &c in &cut_points {
            let c = c.min(chars.len());
            let piece: String = if c > last {
                chars[last..c].iter().collect()
            } else {
                String::new()
            };
            events.extend(p.feed(&piece));
            last = c;
        }
        events.extend(p.finish());
        let reasoning: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Reasoning)
            .map(|e| e.text.clone())
            .collect();
        let content: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.clone())
            .collect();
        let done: Vec<ToolCall> = events
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.clone())
            .collect();
        let mut streamed: HashMap<String, String> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        for e in &events {
            match e.kind {
                EventKind::ToolStart => {
                    if let Some(c) = &e.call {
                        streamed.insert(c.id.clone(), String::new());
                        order.push(c.id.clone());
                    }
                }
                EventKind::ToolArgs => {
                    if let Some(c) = &e.call {
                        streamed
                            .entry(c.id.clone())
                            .or_default()
                            .push_str(&e.text);
                    }
                }
                _ => {}
            }
        }
        let streamed_list: Vec<String> = order
            .iter()
            .map(|id| streamed.get(id).cloned().unwrap_or_default())
            .collect();
        (reasoning, content, done, streamed_list)
    }

    /// Every cut point from 1 to len-1: Python's `list(range(1, len(text)))`.
    fn all_cuts(text: &str) -> Vec<usize> {
        let len = text.chars().count();
        (1..len).collect()
    }

    /// A deterministic stand-in for Python's `random.Random(42).sample`: `count` scattered cut points
    /// in `(1, len)`. The test's point is that any split boundary parses identically; a fixed scatter
    /// covers the interesting boundaries.
    fn scattered_cuts(text: &str, count: usize) -> Vec<usize> {
        let len = text.chars().count();
        let mut state: u64 = 42;
        let mut seen: Vec<usize> = Vec::new();
        let mut guard = 0;
        while seen.len() < count && guard < 10_000 {
            guard += 1;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let candidate = 1 + ((state >> 33) as usize) % len.saturating_sub(1).max(1);
            if (1..len).contains(&candidate) && !seen.contains(&candidate) {
                seen.push(candidate);
            }
        }
        seen.sort();
        seen
    }

    // ---- RenderTests ----

    #[test]
    fn simple_thinking_default() {
        let out = render(&json!([{"role": "user", "content": "hi"}]), None, true, &[]).unwrap();
        let want = format!(
            "{MASK}{START}system\n{GLOBAL_START}\nreasoning_effort=high\n{GLOBAL_END}{END}\n{START}user\nhi{END}\n{START}assistant\n{THINK}"
        );
        assert_eq!(out, want);
    }

    #[test]
    fn thinking_off() {
        let out = render(
            &json!([{"role": "user", "content": "hi"}]),
            None,
            true,
            &[("enable_thinking", json!(false))],
        )
        .unwrap();
        let want = format!(
            "{MASK}{START}system\n{GLOBAL_START}\n{GLOBAL_END}{END}\n{START}user\nhi{END}\n{START}assistant\n{THINK}{THINK_END}"
        );
        assert_eq!(out, want);
    }

    #[test]
    fn system_and_efforts() {
        let msgs = json!([
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "2+2?"},
        ]);
        for eff in ["low", "medium", "high"] {
            let out = render(&msgs, None, true, &[("reasoning_effort", json!(eff))]).unwrap();
            assert!(out.contains(&format!("{SYS_START}\nBe terse.\n{SYS_END}\n")));
            assert!(out.contains(&format!("{GLOBAL_START}\nreasoning_effort={eff}\n{GLOBAL_END}")));
        }
        assert!(render(&msgs, None, true, &[("reasoning_effort", json!("bogus"))]).is_err());
    }

    #[test]
    fn tools_and_round_trip() {
        let tools = json!([{
            "name": "get_weather",
            "description": "Weather lookup",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            },
        }]);
        let msgs = json!([
            {"role": "user", "content": "Weather in Berlin and Munich?"},
            {
                "role": "assistant",
                "content": "Checking.",
                "reasoning_content": "call both cities",
                "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": {"city": "Berlin", "days": 2}}},
                    {"function": {"name": "get_weather", "arguments": "{\"city\": \"Munich\", \"days\": 1}"}},
                ],
            },
            {"role": "tool", "content": "15C"},
            {"role": "tool", "content": "17C"},
        ]);
        let out = render(&msgs, Some(tools), true, &[]).unwrap();
        assert!(out.contains("\nparallel_tool_calls=True\n"));
        assert!(out.contains(&format!("\n{TOOL_LIST_START}\n[")));
        assert!(out.contains(&format!("]\n{TOOL_LIST_END}{END}\n")));
        let frag = format!(
            "{START}assistant\n{THINK}call both cities{THINK_END}Checking.{}\n<invoke name=\"get_weather\"><parameter name=\"city\">Berlin</parameter><parameter name=\"days\">2</parameter></invoke>\n<invoke name=\"get_weather\"><parameter name=\"city\">Munich</parameter><parameter name=\"days\">1</parameter></invoke>\n{CALL_END}{END}\n",
            CALL
        );
        assert!(out.contains(&frag), "the assistant round trip is missing; got:\n{out}");
        // Consecutive tool messages share one tool turn block
        assert!(out.contains(&format!(
            "{START}tool\n{OUTPUT}15C{OUTPUT_END}\n{OUTPUT}17C{OUTPUT_END}{END}\n{START}assistant\n{THINK}"
        )));
    }

    #[test]
    fn preserve_thinking_switch() {
        let msgs = json!([
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "ans1", "reasoning_content": "THOUGHT-ONE"},
            {"role": "user", "content": "second"},
        ]);
        let kept = render(&msgs, None, true, &[("preserve_thinking", json!(true))]).unwrap();
        let dropped =
            render(&msgs, None, true, &[("preserve_thinking", json!(false))]).unwrap();
        assert!(kept.contains("THOUGHT-ONE"));
        assert!(!dropped.contains("THOUGHT-ONE"));
        assert!(dropped.contains(&format!("{START}assistant\n{THINK}{THINK_END}ans1{END}\n")));
    }

    #[test]
    fn no_generation_prompt() {
        let out =
            render(&json!([{"role": "user", "content": "hi"}]), None, false, &[]).unwrap();
        assert!(out.ends_with(&format!("{START}user\nhi{END}")));
    }

    #[test]
    fn empty_and_whitespace_string_tool_arguments() {
        let base_msg = |args: Option<Value>| {
            let mut function = json!({"name": "ping"});
            if let Some(a) = args {
                function["arguments"] = a;
            }
            json!([
                {"role": "user", "content": "ping"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": function}]},
            ])
        };
        let expected =
            render(&base_msg(None), None, true, &[("enable_thinking", json!(false))]).unwrap();
        assert!(expected.contains(&format!(
            "{CALL}\n<invoke name=\"ping\"></invoke>\n{CALL_END}"
        )));
        for empty_args in [json!(""), json!("   "), json!("\t\n "), json!(null)] {
            let out = render(
                &base_msg(Some(empty_args)),
                None,
                true,
                &[("enable_thinking", json!(false))],
            )
            .unwrap();
            assert_eq!(out, expected);
        }
        // A string that is not JSON, and one that is not an object: both refused.
        assert!(render(
            &base_msg(Some(json!("{invalid"))),
            None,
            true,
            &[("enable_thinking", json!(false))]
        )
        .is_err());
        assert!(render(
            &base_msg(Some(json!([1, 2]))),
            None,
            true,
            &[("enable_thinking", json!(false))]
        )
        .is_err());
    }

    // ---- ParserTests ----

    #[test]
    fn reasoning_and_content() {
        let text = format!("step 1\nstep 2{THINK_END}The answer is 42.");
        let (r, c, calls, _) = parse(&text, true, &[], None, true);
        assert_eq!(r, "step 1\nstep 2");
        assert_eq!(c, "The answer is 42.");
        assert!(calls.is_empty());
    }

    #[test]
    fn no_thinking_mode() {
        let (r, c, calls, _) = parse("Direct answer.", false, &[], None, true);
        assert_eq!(r, "");
        assert_eq!(c, "Direct answer.");
        assert!(calls.is_empty());
    }

    #[test]
    fn parallel_tool_calls_streaming_all_splits() {
        let text = format!(
            "let me compute{THINK_END}Running tools.{}<invoke name=\"calc\"><parameter name=\"expr\">123</parameter><parameter name=\"precision\">4</parameter><parameter name=\"verbose\">true</parameter><parameter name=\"tags\">[\"a\", \"b\"]</parameter></invoke>\n<invoke name=\"calc\"><parameter name=\"expr\">2+2</parameter></invoke>\n{CALL_END}",
            CALL
        );
        let tool_list = tools();
        for cuts in [vec![], all_cuts(&text), scattered_cuts(&text, 25)] {
            let (r, c, calls, streamed) = parse(&text, true, &cuts, Some(&tool_list), true);
            assert_eq!(r, "let me compute", "{} cuts", cuts.len());
            assert_eq!(c, "Running tools.");
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].name, "calc");
            assert_eq!(
                Value::Object(calls[0].arguments.clone()),
                json!({"expr": "123", "precision": 4, "verbose": true, "tags": ["a", "b"]})
            );
            assert_eq!(Value::Object(calls[1].arguments.clone()), json!({"expr": "2+2"}));
            assert_eq!(
                serde_json::from_str::<Value>(&streamed[0]).unwrap(),
                json!({"expr": "123", "precision": 4, "verbose": true, "tags": ["a", "b"]})
            );
            assert_eq!(
                serde_json::from_str::<Value>(&streamed[1]).unwrap(),
                json!({"expr": "2+2"})
            );
        }
    }

    #[test]
    fn thinking_directly_into_call() {
        let text = format!(
            "need calc{}<invoke name=\"calc\"><parameter name=\"expr\">x</parameter></invoke>\n{CALL_END}",
            CALL
        );
        let (r, c, calls, _) = parse(&text, true, &[], Some(&tools()), true);
        assert_eq!(r, "need calc");
        assert_eq!(c, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(Value::Object(calls[0].arguments.clone()), json!({"expr": "x"}));
    }

    #[test]
    fn non_call_block_falls_back_to_content() {
        let text = format!("{THINK_END}{CALL}not an invoke");
        let (r, c, calls, _) = parse(&text, true, &[], None, true);
        assert_eq!(r, "");
        assert_eq!(c, format!("{CALL}not an invoke"));
        assert!(calls.is_empty());
    }

    #[test]
    fn truncated_call_closes_streamed_json() {
        let text = format!(
            "{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">hel"
        );
        let (r, c, calls, streamed) = parse(&text, true, &[], Some(&tools()), true);
        let _ = (r, c);
        assert!(calls.is_empty());
        assert_eq!(
            serde_json::from_str::<Value>(&streamed[0]).unwrap(),
            json!({"expr": "hel"})
        );
    }

    #[test]
    fn reopened_and_stray_think_tags_never_leak() {
        // Redundant opening <ernie:think> inside reasoning, reopened <ernie:think> in content, and
        // stray </ernie:think>.
        let cases: Vec<(bool, String, String, String)> = vec![
            (
                true,
                format!("{THINK}thought 1{THINK_END}part 1{THINK}thought 2{THINK_END}part 2{THINK_END}"),
                "thought 1thought 2".to_string(),
                "part 1part 2".to_string(),
            ),
            (
                false,
                format!("pre{THINK}hidden thought{THINK_END}post{THINK_END}"),
                "hidden thought".to_string(),
                "prepost".to_string(),
            ),
            (
                true,
                format!("r1{THINK_END}c1{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{CALL_END}{THINK}r2{THINK_END}c2"),
                "r1r2".to_string(),
                "c1c2".to_string(),
            ),
            // Malformed tool-call opener followed by a think block must parse identically across any
            // split boundary.
            (
                false,
                format!("{CALL}not-a-call{THINK}hidden{THINK_END}after"),
                "hidden".to_string(),
                format!("{CALL}not-a-callafter"),
            ),
            (
                false,
                format!("{CALL}<invoke name=\"broken\"{THINK}hidden{THINK_END}after"),
                "hidden".to_string(),
                format!("{CALL}<invoke name=\"broken\"after"),
            ),
        ];
        let tool_list = tools();
        for (thinking, text, exp_r, exp_c) in &cases {
            for step in [1, 2, 3, 7, 1000] {
                let len = text.chars().count();
                let cuts: Vec<usize> = (step..len).step_by(step).collect();
                let (r, c, _, _) = parse(text, *thinking, &cuts, Some(&tool_list), true);
                assert_eq!(&r, exp_r, "step {step}");
                assert_eq!(&c, exp_c, "step {step}");
                assert!(!r.contains(THINK) && !c.contains(THINK), "the think opener never leaks");
                assert!(!r.contains(THINK_END) && !c.contains(THINK_END), "the think close never leaks");
            }
        }

        // Explicit split vs. unsplit comparison right after the malformed call prefix.
        let malformed = format!("{CALL}not-a-call{THINK}hidden{THINK_END}after");
        let split_at = format!("{CALL}not-a-call").chars().count();
        let (r_one, c_one, _, _) = parse(&malformed, false, &[], Some(&tool_list), true);
        let (r_two, c_two, _, _) =
            parse(&malformed, false, &[split_at], Some(&tool_list), true);
        let expected_content = format!("{CALL}not-a-callafter");
        assert_eq!(
            (r_one.as_str(), c_one.as_str()),
            ("hidden", expected_content.as_str())
        );
        assert_eq!(
            (r_one.as_str(), c_one.as_str()),
            (r_two.as_str(), c_two.as_str())
        );
    }

    #[test]
    fn missing_invoke_end_before_call_end_emits_call_and_trailing_content() {
        let cases: Vec<(String, Vec<(String, Value)>, String)> = vec![
            (
                format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">2+2</parameter>\n{CALL_END}Hello"),
                vec![("calc".to_string(), json!({"expr": "2+2"}))],
                "Hello".to_string(),
            ),
            (
                format!("{THINK_END}{CALL}\n<invoke name=\"ping\">\n{CALL_END}Hello"),
                vec![("ping".to_string(), json!({}))],
                "Hello".to_string(),
            ),
            (
                format!(
                    "{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n<invoke name=\"calc\"><parameter name=\"expr\">2</parameter>{CALL_END}Hello"
                ),
                vec![
                    ("calc".to_string(), json!({"expr": "1"})),
                    ("calc".to_string(), json!({"expr": "2"})),
                ],
                "Hello".to_string(),
            ),
        ];
        let tool_list = tools();
        for (text, want_calls, want_content) in &cases {
            let cut_sets: Vec<Vec<usize>> =
                vec![vec![], all_cuts(text), (3..text.chars().count()).step_by(3).collect()];
            for cuts in &cut_sets {
                let (_, c, calls, streamed) =
                    parse(text, true, cuts, Some(&tool_list), true);
                let got: Vec<(String, Value)> = calls
                    .iter()
                    .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
                    .collect();
                assert_eq!(&got, want_calls, "{} cuts", cuts.len());
                let streamed_parsed: Vec<Value> =
                    streamed.iter().map(|s| serde_json::from_str(s).unwrap()).collect();
                let want_streamed: Vec<Value> =
                    want_calls.iter().map(|(_, a)| a.clone()).collect();
                assert_eq!(streamed_parsed, want_streamed);
                assert_eq!(&c, want_content);
                assert!(!c.contains(CALL));
                assert!(!c.contains(CALL_END));
            }
            let (_, c_ns, calls_ns, streamed_ns) =
                parse(text, true, &[], Some(&tool_list), false);
            let got: Vec<(String, Value)> = calls_ns
                .iter()
                .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
                .collect();
            assert_eq!(&got, want_calls);
            assert!(streamed_ns.is_empty());
            assert_eq!(&c_ns, want_content);
        }
    }

    #[test]
    fn stray_or_malformed_text_inside_invoke_recovers_without_stall() {
        let stray_cases: Vec<(String, Value, String)> = vec![
            (
                format!("{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1+1</parameter>oops stray text"),
                json!({"expr": "1+1"}),
                "oops stray text".to_string(),
            ),
            (
                format!("{CALL}\n<invoke name=\"calc\"><parameter bad=\"1\">1</parameter>Hello after."),
                json!({}),
                "<parameter bad=\"1\">1</parameter>Hello after.".to_string(),
            ),
            (
                format!("{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></extra>Hello"),
                json!({"expr": "1"}),
                "</extra>Hello".to_string(),
            ),
            (
                format!("{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invalid>Hello"),
                json!({"expr": "1"}),
                "</invalid>Hello".to_string(),
            ),
            (
                format!("{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter><impossible>Hello"),
                json!({"expr": "1"}),
                "<impossible>Hello".to_string(),
            ),
        ];
        let tool_list = tools();
        for (text, want_streamed, want_content) in &stray_cases {
            let cut_sets: Vec<Vec<usize>> = vec![
                vec![],
                all_cuts(text),
                (4..text.chars().count()).step_by(4).collect(),
            ];
            for cuts in &cut_sets {
                let (_, c, calls, streamed) = parse(text, false, cuts, Some(&tool_list), true);
                assert!(calls.is_empty(), "{} cuts", cuts.len());
                assert_eq!(streamed.len(), 1);
                assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), *want_streamed);
                assert_eq!(&c, want_content);
                assert!(!c.contains(CALL));
            }
            let (r, c_ns, calls_ns, streamed_ns) =
                parse(text, false, &[], Some(&tool_list), false);
            assert!(r.is_empty());
            assert!(calls_ns.is_empty());
            assert!(streamed_ns.is_empty());
            assert_eq!(&c_ns, want_content);
        }

        // An unclosed invoke followed immediately by a valid second invoke still parses the second.
        let second = format!(
            "{CALL}\n<invoke name=\"broken\">\n<invoke name=\"calc\"><parameter name=\"expr\">2</parameter></invoke>\n{CALL_END}"
        );
        let cut_sets: Vec<Vec<usize>> =
            vec![vec![], vec![10, 35], all_cuts(&second)];
        for cuts in &cut_sets {
            let (_, c, calls, streamed) = parse(&second, false, cuts, Some(&tool_list), true);
            let got: Vec<(String, Value)> = calls
                .iter()
                .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
                .collect();
            assert_eq!(got, vec![("calc".to_string(), json!({"expr": "2"}))], "{} cuts", cuts.len());
            let streamed_parsed: Vec<Value> =
                streamed.iter().map(|s| serde_json::from_str(s).unwrap()).collect();
            assert_eq!(streamed_parsed, vec![json!({}), json!({"expr": "2"})]);
            assert_eq!(c, "");
        }
    }

    #[test]
    fn missing_call_end_after_invoke_does_not_leak_opener() {
        let cases: Vec<(String, String, String)> = vec![
            (
                format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\nAnswer text"),
                "".to_string(),
                "Answer text".to_string(),
            ),
            (
                format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>Answer text"),
                "".to_string(),
                "Answer text".to_string(),
            ),
            (
                format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n"),
                "".to_string(),
                "".to_string(),
            ),
            (
                format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{THINK}more thought{THINK_END}Answer text"),
                "more thought".to_string(),
                "Answer text".to_string(),
            ),
        ];
        let tool_list = tools();
        for (text, want_r, want_c) in &cases {
            let cut_sets: Vec<Vec<usize>> = vec![
                vec![],
                all_cuts(text),
                (5..text.chars().count()).step_by(5).collect(),
            ];
            for cuts in &cut_sets {
                let (r, c, calls, streamed) = parse(text, true, cuts, Some(&tool_list), true);
                assert_eq!(&r, want_r, "{} cuts", cuts.len());
                assert_eq!(&c, want_c);
                assert!(!c.contains(CALL));
                let got: Vec<(String, Value)> = calls
                    .iter()
                    .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
                    .collect();
                assert_eq!(got, vec![("calc".to_string(), json!({"expr": "1"}))]);
                let streamed_parsed: Vec<Value> =
                    streamed.iter().map(|s| serde_json::from_str(s).unwrap()).collect();
                assert_eq!(streamed_parsed, vec![json!({"expr": "1"})]);
            }
        }
    }

    #[test]
    fn uncalled_block_preserves_literal_text_and_resets_per_block() {
        let tool_list = tools();
        // An uncalled block preserves literal text across all splits
        let uncalled = format!("{THINK_END}{CALL}not a call");
        for cuts in [vec![], all_cuts(&uncalled)] {
            let (_, c, calls, _) = parse(&uncalled, true, &cuts, None, true);
            assert_eq!(c, format!("{CALL}not a call"));
            assert!(calls.is_empty());
        }

        // Prose opener before a real call block preserves the prose and parses the real call
        let mixed = format!(
            "Use {CALL} to call tools.\n{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{CALL_END}"
        );
        for cuts in [vec![], all_cuts(&mixed)] {
            let (_, c, calls, _) = parse(&mixed, false, &cuts, Some(&tool_list), true);
            assert_eq!(c, format!("Use {CALL} to call tools.\n"), "{} cuts", cuts.len());
            let got: Vec<(String, Value)> = calls
                .iter()
                .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
                .collect();
            assert_eq!(got, vec![("calc".to_string(), json!({"expr": "1"}))]);
        }

        // A trailing non-call opener after a completed call block is preserved even at EOF
        let trailing = format!(
            "{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{CALL_END} see {CALL}<inv"
        );
        for cuts in [vec![], all_cuts(&trailing)] {
            let (_, c, calls, _) = parse(&trailing, false, &cuts, Some(&tool_list), true);
            assert_eq!(c, format!(" see {CALL}<inv"), "{} cuts", cuts.len());
            let got: Vec<(String, Value)> = calls
                .iter()
                .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
                .collect();
            assert_eq!(got, vec![("calc".to_string(), json!({"expr": "1"}))]);
        }
    }

    // ---- DialectAndServiceTests (the service-level tests land with p4-router-service) ----

    #[test]
    fn registry_and_properties() {
        let d = dialect_for(Some("ernie55"), None, None).expect("ernie55 resolves");
        assert_eq!(d.name(), "ernie55");
        assert!(!d.uses_template_source());
        assert_eq!(d.stop_texts(), &[END, MASK]);
        assert_eq!(d.reasoning_close(), THINK_END);
        assert!(d.forced_call_ends_reply());
        assert_eq!(d.call_newlines(), 0);
        assert_eq!(d.effort_level(&json!("low")).unwrap(), json!("low"));
        assert_eq!(d.effort_level(&json!("medium")).unwrap(), json!("medium"));
        assert_eq!(d.effort_level(&json!("high")).unwrap(), json!("high"));
        assert_eq!(d.effort_level(&json!("max")).unwrap(), json!("high"));
        assert_eq!(d.effort_level(&json!("xhigh")).unwrap(), json!("high"));
        let err = d.effort_level(&json!(50)).unwrap_err();
        assert_eq!(err, "unknown reasoning effort 50: use none, low, medium, high or max");
        assert_eq!(
            d.forced_opening(Some("foo")),
            format!("{CALL}\n<invoke name=\"foo\">")
        );
        assert_eq!(d.forced_opening(None), format!("{CALL}\n<invoke name=\""));
        let caps = d.caps();
        assert!(caps.supports_tool_calls && caps.supports_parallel_tool_calls);
        assert!(caps.supports_reasoning_effort && caps.supports_system_role);
        assert!(caps.supports_preserve_reasoning);
    }

    #[test]
    fn the_dialect_marks_its_own_tokens_from_f2500() {
        let d = Ernie55::new();
        let tags = d.literal_tags(&[]);
        // The own tokens carry marks F2500.. in OWN_TOKENS order, longest first like the tokenizer.
        for (k, token) in OWN_TOKENS.iter().enumerate() {
            let mark = char::from_u32(MARK0 + k as u32).unwrap();
            assert!(
                tags.contains(&(token.to_string(), mark.to_string())),
                "{token} is marked"
            );
        }
        let lengths: Vec<usize> = tags.iter().map(|(t, _)| t.len()).collect();
        let mut sorted = lengths.clone();
        sorted.sort_by(|a, b| b.cmp(a));
        assert_eq!(lengths, sorted, "longest first");
    }

    #[test]
    fn video_text_is_refused_like_the_base() {
        let d = Ernie55::new();
        let result = std::panic::catch_unwind(|| Dialect::video_text(&d, &[0.0, 1.0], 4));
        assert!(result.is_err(), "Python's base Dialect raises NotImplementedError");
    }
}