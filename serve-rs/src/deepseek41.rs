//! The DeepSeek-V4.1 dialect: prompts from DeepSeek's own encoder, `<think>` reasoning and DSML tool calls.
//!
//! A faithful Rust port of `serve/models/deepseek41.py`. The call format follows the encoder
//! (`deepseek41_encoding.rs`) and llama.cpp's parser: a reply is optional reasoning ending in `</think>` (or in
//! the start of a call block), the answer, then `<｜DSML｜ calls>` holding `<｜DSML｜ invoke name="N">` elements
//! whose `<｜DSML｜ parameter name="P" string="true|false">` values are text or JSON.
//!
//! There is no Jinja template: `DeepseekTemplate.render` delegates to the encoder, so `uses_template_source` is
//! false. The streaming `DeepseekParser` mirrors the Python state machine exactly, including the ambiguous
//! empty-close resolution in `after_empty`.
#![allow(dead_code)] // TODO(p5-dialects + p4-router-service): no production caller until the service layer drives it.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{json, Map, Value};

use crate::deepseek41_encoding as enc;
use crate::dialect::{Caps, Dialect};
use crate::tool_calls::{hold_back, Event, EventKind, ToolCall};

// ─── the DSML vocabulary (serve/models/deepseek41.py:19-35) ────────────────────────────────────────────────

/// `enc.eos_token` — the end-of-sentence stop.
const EOS: &str = enc::EOS_TOKEN;
/// `enc.thinking_end_token`.
const THINK_END: &str = enc::THINKING_END;
/// `f"<{enc.dsml_token}{enc.tool_calls_block_name}>"` — `<｜DSML｜ calls>`.
const CALLS_START: &str = "<\u{ff5c}DSML\u{ff5c} calls>";
/// `f"</{enc.dsml_token}{enc.tool_calls_block_name}>"` — `</｜DSML｜ calls>`.
const CALLS_END: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
/// `f"<{enc.dsml_token}{enc.tool_call_tag_name}"` — `<｜DSML｜ invoke`.
const INVOKE_START: &str = "<\u{ff5c}DSML\u{ff5c} invoke";
/// `f"</{enc.dsml_token}{enc.tool_call_tag_name}>"` — `</｜DSML｜ invoke>`.
const INVOKE_END: &str = "</\u{ff5c}DSML\u{ff5c} invoke>";
/// `f"<{enc.dsml_token}{enc.tool_parameter_tag_name}"` — `<｜DSML｜ parameter`.
const PARAM_START: &str = "<\u{ff5c}DSML\u{ff5c} parameter";
/// `f"</{enc.dsml_token}{enc.tool_parameter_tag_name}>"` — `</｜DSML｜ parameter>`.
const PARAM_END: &str = "</\u{ff5c}DSML\u{ff5c} parameter>";
/// Between the answer and the call block.
const CALLS_GAP: &str = "\n\n";
/// `CALLS_GAP + CALLS_START`.
const CALLS_GAP_START: &str = "\n\n<\u{ff5c}DSML\u{ff5c} calls>";
/// `INVOKE_START + ' name="'`.
const INVOKE_PREFIX: &str = "<\u{ff5c}DSML\u{ff5c} invoke name=\"";
/// `PARAM_START + ' name="'`.
const PARAM_PREFIX: &str = "<\u{ff5c}DSML\u{ff5c} parameter name=\"";
/// `"\U000F2000"` — stands in for the DSML marker while a message is rendered.
const DSML_MARK: &str = "\u{f2000}";
/// `_REASONING_HOLD`.
const REASONING_HOLD: [&str; 3] = [THINK_END, CALLS_GAP_START, CALLS_START];
/// `_CONTENT_HOLD`.
const CONTENT_HOLD: [&str; 2] = [CALLS_GAP_START, CALLS_START];
/// `_VALUE_HOLD`.
const VALUE_HOLD: [&str; 1] = [PARAM_END];

/// `INVOKE_HEAD = re.compile(r'^' + re.escape(INVOKE_START) + r' name="([^"]*)">')`.
static INVOKE_HEAD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!("^{} name=\"([^\"]*)\">", regex::escape(INVOKE_START))).expect("INVOKE_HEAD")
});
/// `PARAM_HEAD = re.compile(r'^' + re.escape(PARAM_START) + r' name="([^"]*)" string="(true|false)">')`.
static PARAM_HEAD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!("^{} name=\"([^\"]*)\" string=\"(true|false)\">", regex::escape(PARAM_START)))
        .expect("PARAM_HEAD")
});

/// Python's `_value`: a string parameter's text as it is, else JSON-decoded (the raw text on a parse failure).
fn value(text: &str, is_string: bool) -> Value {
    if is_string {
        Value::String(text.to_string())
    } else {
        serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
    }
}

/// Python's `_encode_str(x)[1:-1]`: `encode_basestring` without the surrounding quotes.
fn encode_inner(s: &str) -> String {
    let quoted = enc::encode_basestring(s);
    quoted[1..quoted.len() - 1].to_string()
}

/// Python's `EFFORTS.get(reasoning_effort, reasoning_effort)`: the frontend's words map onto the encoder's scale
/// and anything else passes through. A null and an absent effort are both the encoder's `None`.
fn mapped_effort(reasoning_effort: Option<&Value>) -> Option<Value> {
    match reasoning_effort {
        None => None,
        Some(v) if v.is_null() => None,
        Some(Value::String(s)) if s.as_str() == "low" => Some(Value::String("low".into())),
        Some(Value::String(s)) if s.as_str() == "medium" => None,
        Some(Value::String(s)) if s.as_str() == "high" => Some(Value::String("high".into())),
        Some(Value::String(s)) if s.as_str() == "max" => Some(Value::String("max".into())),
        Some(other) => Some(other.clone()),
    }
}

// ─── the template (serve/models/deepseek41.py:42-64) ───────────────────────────────────────────────────────

/// Python's `DeepseekTemplate`: renders messages with DeepSeek's encoder, taking the same keyword arguments as
/// the Jinja template. There is no Jinja source (`uses_template_source` is false).
#[derive(Default)]
pub struct DeepseekTemplate;

impl DeepseekTemplate {
    pub fn new() -> Self {
        Self
    }

    /// Python's `DeepseekTemplate.render`. The named keyword arguments (`add_generation_prompt`,
    /// `enable_thinking`, `reasoning_effort`, `drop_thinking`) are read from `kwargs` with the Python defaults;
    /// every other key is ignored (Python's `**_`).
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<String, String> {
        let messages = messages
            .as_array()
            .ok_or_else(|| "messages must be a list".to_string())?;
        let mut msgs: Vec<Value> = messages.to_vec();
        if let Some(tools) = tools.and_then(|t| t.as_array()).filter(|t| !t.is_empty()) {
            let wrapped: Vec<Value> = tools
                .iter()
                .map(|t| json!({"type": "function", "function": t}))
                .collect();
            let first_is_system =
                msgs.first().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("system");
            if first_is_system {
                if let Some(obj) = msgs[0].as_object_mut() {
                    obj.insert("tools".to_string(), Value::Array(wrapped));
                }
            } else {
                msgs.insert(0, json!({"role": "system", "content": "", "tools": wrapped}));
            }
        }
        // `mode = "thinking" if enable_thinking is not False else "chat"`: only the exact boolean false turns it off.
        let mode = if kwargs.get("enable_thinking") == Some(&Value::Bool(false)) {
            "chat"
        } else {
            "thinking"
        };
        let effort = mapped_effort(kwargs.get("reasoning_effort"));
        let drop_thinking = kwargs.get("drop_thinking").and_then(Value::as_bool).unwrap_or(true);
        let add_generation_prompt =
            kwargs.get("add_generation_prompt").and_then(Value::as_bool).unwrap_or(true);
        let mut text = enc::encode_messages(&msgs, mode, &[], drop_thinking, effort.as_ref())?;
        if !add_generation_prompt {
            if let Some(last) = msgs.last() {
                let role = last.get("role").and_then(Value::as_str);
                if role == Some("user") || role == Some("tool") || role == Some("system") {
                    let head = enc::ASSISTANT_SP;
                    if let Some(cut) = text.rfind(head) {
                        let tail = &text[cut + head.len()..];
                        if tail == enc::THINKING_START || tail == THINK_END {
                            text = text[..cut].to_string();
                        }
                    }
                }
            }
        }
        Ok(text)
    }
}

// ─── the streaming parser (serve/models/deepseek41.py:76-360) ──────────────────────────────────────────────

/// Python's `DeepseekParser`: an incremental parser of the model's text. `state` is `"reasoning"`, `"content"` or
/// `"call"`; text is held back while it may still be the start of a marker.
pub struct DeepseekParser {
    /// `"reasoning"`, `"content"` or `"call"`.
    pub state: &'static str,
    reasoned: bool,
    /// Text held while an empty close's ambiguity settles (`None`: not pending).
    pending: Option<Vec<String>>,
    buf: String,
    tools_offered: bool,
    stream_tools: bool,
    /// Inside a call block: `"between"` | `"invoke"` | `"value"` | `"orphan"`.
    sub: &'static str,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    /// No argument written yet.
    first: bool,
    pname: String,
    pstring: bool,
    pvalue_parts: Vec<String>,
    block_called: bool,
}

impl DeepseekParser {
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        Self {
            state: if thinking { "reasoning" } else { "content" },
            reasoned: false,
            pending: None,
            buf: String::new(),
            tools_offered: tools.map_or(false, |t| !t.is_empty()),
            stream_tools,
            sub: "between",
            call: None,
            args: Map::new(),
            first: true,
            pname: String::new(),
            pstring: true,
            pvalue_parts: Vec::new(),
            block_called: false,
        }
    }

    /// Python's `_args`: emit one streamed argument-text piece (only when there is one and tools stream).
    fn emit_args(&mut self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            out.push(Event::with_call(EventKind::ToolArgs, piece.to_string(), self.call.clone()));
        }
    }

    /// Python's `_end_call`: close the streamed JSON and emit the completed tool call.
    fn end_call(&mut self, out: &mut Vec<Event>) {
        self.emit_args(out, "}");
        if let Some(call) = self.call.clone() {
            let tool_call = ToolCall {
                name: call.name,
                arguments: std::mem::take(&mut self.args),
                id: call.id,
            };
            out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(tool_call)));
        }
        self.call = None;
    }

    // ---- text outside the call block ----

    /// Python's `_reasoning`: advance the reasoning channel; true when the state changed.
    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        if buf.is_empty() {
            return false;
        }
        if !buf.contains('<') && !buf.ends_with('\n') {
            self.reasoned = self.reasoned || !buf.trim().is_empty();
            out.push(Event::reasoning(buf));
            self.buf = String::new();
            return false;
        }
        let end = buf.find(THINK_END);
        let calls = buf.find(CALLS_START);
        if let Some(end) = end {
            if calls.is_none() || end < calls.unwrap() {
                if end > 0 {
                    out.push(Event::reasoning(buf[..end].to_string()));
                    self.reasoned = self.reasoned || !buf[..end].trim().is_empty();
                }
                if !self.reasoned {
                    // A close before any reasoning (whitespace counts as none) can precede the reasoning itself.
                    // Do not publish ambiguous text yet.
                    self.pending = Some(Vec::new());
                }
                self.buf = buf[end + THINK_END.len()..].to_string();
                self.state = "content";
                return true;
            }
        }
        if let Some(calls) = calls {
            // The thinking ran straight into the calls.
            let text = buf[..calls].trim_end();
            if !text.is_empty() {
                out.push(Event::reasoning(text.to_string()));
            }
            self.buf = buf[calls + CALLS_START.len()..].to_string();
            self.state = "call";
            self.sub = "between";
            self.block_called = false;
            return true;
        }
        let keep = hold_back(&buf, &REASONING_HOLD);
        if buf.len() > keep {
            let cut = buf.len() - keep;
            self.reasoned = self.reasoned || !buf[..cut].trim().is_empty();
            out.push(Event::reasoning(buf[..cut].to_string()));
            self.buf = buf[cut..].to_string();
        }
        false
    }

    /// Python's `_after_empty`: after a close with no reasoning before it, a second close settles the channel —
    /// the text between the two is the reasoning, and what follows is the answer. A call or the end of the reply
    /// settles it as ordinary text. A second close that may be a literal tag in the answer keeps the whole prefix
    /// as text. The characters around it decide, because the markers cannot tell the two apart:
    ///   - a quote mark or backtick before it, and a quote, punctuation or space after it: literal;
    ///   - a space or tab before it, and a space, tab, quote or punctuation after it: literal;
    ///   - anything else, including a space on one side only: a boundary.
    /// A second close that ends the reply after a space or quote waits for the next character.
    fn after_empty(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        let end = buf.find(THINK_END);
        let calls = buf.find(CALLS_START);
        if let Some(calls) = calls {
            if end.is_none() || calls < end.unwrap() {
                let joined = self.pending.take().map(|v| v.join("")).unwrap_or_default();
                self.buf = format!("{joined}{buf}");
                return true;
            }
        }
        if let Some(end) = end {
            let joined = self.pending.as_ref().map(|v| v.join("")).unwrap_or_default();
            let prefix = format!("{joined}{}", &buf[..end]);
            let rest = &buf[end + THINK_END.len()..];
            // A quoted tag or a literal tag pair can be part of an answer about the format.
            if prefix.ends_with(['"', '\'', '`', ' ', '\t']) && rest.is_empty() {
                return false;
            }
            let first = rest.chars().next();
            let quoted =
                prefix.ends_with(['"', '\'', '`']) && first.is_some_and(|c| "\"'`.,;:!? )]".contains(c));
            let standalone =
                prefix.ends_with([' ', '\t']) && first.is_some_and(|c| " \t.,;:!?)\"'`".contains(c));
            if quoted || standalone || prefix.contains(enc::THINKING_START) {
                self.buf = format!("{prefix}{}", &buf[end..]);
            } else {
                if !prefix.is_empty() {
                    out.push(Event::reasoning(prefix));
                }
                self.buf = rest.to_string();
            }
            self.pending = None;
            return true;
        }
        let keep = hold_back(&buf, &REASONING_HOLD);
        if buf.len() > keep {
            let cut = buf.len() - keep;
            self.pending.get_or_insert_with(Vec::new).push(buf[..cut].to_string());
            self.buf = buf[cut..].to_string();
        }
        false
    }

    /// Python's `_content`: advance the answer channel; true when the state changed.
    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        if self.pending.is_some() {
            return self.after_empty(out);
        }
        let buf = self.buf.clone();
        if buf.is_empty() {
            return false;
        }
        if !buf.contains('<') && !buf.ends_with('\n') {
            out.push(Event::content(buf));
            self.buf = String::new();
            return false;
        }
        if let Some(calls) = buf.find(CALLS_START) {
            let text = buf[..calls].trim_end_matches('\n');
            if !text.is_empty() {
                out.push(Event::content(text.to_string()));
            }
            self.buf = buf[calls + CALLS_START.len()..].to_string();
            self.state = "call";
            self.sub = "between";
            self.block_called = false;
            return true;
        }
        let keep = hold_back(&buf, &CONTENT_HOLD);
        if buf.len() > keep {
            let cut = buf.len() - keep;
            out.push(Event::content(buf[..cut].to_string()));
            self.buf = buf[cut..].to_string();
        }
        false
    }

    // ---- the call block ----

    /// Python's `_call`: advance inside the call block; true when more may follow in the buffer.
    fn call_block(&mut self, out: &mut Vec<Event>) -> bool {
        let buf = self.buf.clone();
        if self.sub == "value" {
            if !buf.contains('<') {
                if !buf.is_empty() {
                    self.pvalue_parts.push(buf.clone());
                    if self.pstring && self.stream_tools {
                        out.push(Event::with_call(
                            EventKind::ToolArgs,
                            encode_inner(&buf),
                            self.call.clone(),
                        ));
                    }
                    self.buf = String::new();
                }
                return false;
            }
            if let Some(end) = buf.find(PARAM_END) {
                let text = &buf[..end];
                if !text.is_empty() {
                    self.pvalue_parts.push(text.to_string());
                }
                let pvalue = self.pvalue_parts.join("");
                self.pvalue_parts = Vec::new();
                let decoded = value(&pvalue, self.pstring);
                self.args.insert(self.pname.clone(), decoded.clone());
                if self.stream_tools {
                    if self.pstring {
                        self.emit_args(out, &format!("{}\"", encode_inner(text)));
                    } else {
                        self.emit_args(out, &enc::to_json(&decoded));
                    }
                }
                self.buf = buf[end + PARAM_END.len()..].to_string();
                self.sub = "invoke";
                return true;
            }
            let keep = hold_back(&buf, &VALUE_HOLD);
            let cut = buf.len() - keep;
            if cut > 0 {
                let text = &buf[..cut];
                self.buf = buf[cut..].to_string();
                self.pvalue_parts.push(text.to_string());
                if self.pstring && self.stream_tools {
                    out.push(Event::with_call(
                        EventKind::ToolArgs,
                        encode_inner(text),
                        self.call.clone(),
                    ));
                }
            }
            return false;
        }
        if self.sub == "orphan" {
            if let Some(end) = buf.find(CALLS_END) {
                self.buf = buf[end + CALLS_END.len()..].to_string();
                self.state = "content";
                return true;
            }
            let keep = hold_back(&buf, &[CALLS_END]);
            self.buf =
                if keep > 0 { buf[buf.len() - keep..].to_string() } else { String::new() };
            return false;
        }
        if self.sub == "between" {
            let s = buf.trim_start();
            if s.starts_with(CALLS_END) {
                self.buf = s[CALLS_END.len()..].to_string();
                self.state = "content";
                return true;
            }
            // A parameter outside an invoke has no recipient. Never infer a tool from its arguments.
            if self.tools_offered && !s.is_empty() {
                if s.starts_with(PARAM_PREFIX) {
                    self.sub = "orphan";
                    return true;
                }
                if PARAM_PREFIX.starts_with(s) {
                    return false;
                }
            }
            if let Some(caps) = INVOKE_HEAD.captures(s) {
                let name = caps.get(1).expect("name group").as_str().to_string();
                let end = caps.get(0).expect("full match").end();
                self.call = Some(ToolCall::new(name, Map::new()));
                self.args = Map::new();
                self.first = true;
                self.sub = "invoke";
                self.block_called = true;
                self.buf = s[end..].to_string();
                if self.stream_tools {
                    out.push(Event::with_call(
                        EventKind::ToolStart,
                        String::new(),
                        self.call.clone(),
                    ));
                }
                self.emit_args(out, "{");
                return true;
            }
            if !s.is_empty()
                && !(CALLS_END.starts_with(s)
                    || INVOKE_PREFIX.starts_with(s)
                    || (s.starts_with(INVOKE_PREFIX) && !s.contains('>') && !s.contains('\n')))
            {
                if !self.block_called {
                    // Not a call block: the opener is text.
                    out.push(Event::content(CALLS_START.to_string()));
                } else {
                    self.buf = s.to_string();
                }
                self.state = "content";
                self.sub = "between";
                return true;
            }
            return false;
        }
        // The invoke substate.
        let s = buf.trim_start();
        if s.starts_with(INVOKE_END) {
            self.buf = s[INVOKE_END.len()..].to_string();
            self.sub = "between";
            self.end_call(out);
            return true;
        }
        if let Some(caps) = PARAM_HEAD.captures(s) {
            let pname = caps.get(1).expect("name group").as_str().to_string();
            let pstring = caps.get(2).expect("string group").as_str() == "true";
            let end = caps.get(0).expect("full match").end();
            self.pname = pname.clone();
            self.pstring = pstring;
            self.pvalue_parts = Vec::new();
            if self.stream_tools {
                let separator = if self.first { "" } else { "," };
                self.emit_args(out, &format!("{separator}{}:", enc::encode_basestring(&pname)));
            }
            self.first = false;
            if self.pstring {
                self.emit_args(out, "\"");
            }
            self.buf = s[end..].to_string();
            self.sub = "value";
            return true;
        }
        if s.is_empty()
            || INVOKE_END.starts_with(s)
            || PARAM_PREFIX.starts_with(s)
            || (s.starts_with(PARAM_PREFIX) && !s.contains('>') && !s.contains('\n'))
        {
            return false; // A tag still arriving.
        }
        // A malformed tag or unexpected text inside an invoke: close the streamed JSON (no tool call) and recover.
        self.emit_args(out, "}");
        self.call = None;
        if s.starts_with(CALLS_END)
            || CALLS_END.starts_with(s)
            || s.starts_with(INVOKE_START)
            || INVOKE_START.starts_with(s)
        {
            self.buf = s.to_string();
            self.sub = "between";
            return true;
        }
        self.state = "content";
        self.sub = "between";
        true
    }

    // ---- interface ----

    /// Python's `feed`: consume one delta and return the events it produced.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        if self.buf.is_empty() && !delta.is_empty() && !delta.contains('<') {
            if self.state == "call" {
                if self.sub == "value" {
                    self.pvalue_parts.push(delta.to_string());
                    if self.pstring && self.stream_tools {
                        return vec![Event::with_call(
                            EventKind::ToolArgs,
                            encode_inner(delta),
                            self.call.clone(),
                        )];
                    }
                    return vec![];
                }
            } else if !delta.ends_with('\n') {
                if self.pending.is_some() {
                    self.pending.as_mut().expect("pending").push(delta.to_string());
                    return vec![];
                }
                if self.state == "reasoning" {
                    self.reasoned = self.reasoned || !delta.trim().is_empty();
                }
                let event = if self.state == "reasoning" {
                    Event::reasoning(delta.to_string())
                } else {
                    Event::content(delta.to_string())
                };
                return vec![event];
            }
        }
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = if self.state == "reasoning" {
                self.reasoning(&mut out)
            } else if self.state == "content" {
                self.content(&mut out)
            } else {
                self.call_block(&mut out)
            };
            if !more {
                return out;
            }
        }
    }

    /// Python's `finish`: end of generation — flush what is held. A call cut off mid-way is closed without a
    /// `tool_call`; text that was only the start of a marker is text.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.pending.is_some() {
            let joined = self.pending.take().map(|v| v.join("")).unwrap_or_default();
            let held = std::mem::take(&mut self.buf);
            self.buf = format!("{joined}{held}");
        }
        if self.state == "call" {
            if self.call.is_some() {
                if self.sub == "value" {
                    if !self.buf.is_empty() {
                        self.pvalue_parts.push(self.buf.clone());
                    }
                    if self.stream_tools {
                        if self.pstring {
                            self.emit_args(&mut out, &format!("{}\"", encode_inner(&self.buf)));
                        } else {
                            let joined = self.pvalue_parts.join("");
                            self.emit_args(&mut out, &enc::to_json(&Value::String(joined)));
                        }
                    }
                    self.pvalue_parts = Vec::new();
                }
                self.emit_args(&mut out, "}");
                self.call = None;
            } else if !self.block_called && self.sub != "orphan" {
                out.push(Event::content(format!("{CALLS_START}{}", self.buf)));
            }
        } else if !self.buf.is_empty() {
            let held = std::mem::take(&mut self.buf);
            out.push(if self.state == "reasoning" {
                Event::reasoning(held)
            } else {
                Event::content(held)
            });
        }
        self.buf = String::new();
        out
    }
}

// ─── the dialect (serve/models/deepseek41.py:363-400) ──────────────────────────────────────────────────────

/// The DeepSeek-V4.1 dialect.
#[derive(Default)]
pub struct DeepSeek41;

impl DeepSeek41 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `DeepSeek41.template`: there is no Jinja source; the encoder renders.
    pub fn template(&self, _source: &str) -> DeepseekTemplate {
        DeepseekTemplate
    }

    /// Python's `DeepSeek41.parser`.
    pub fn parser(&self, thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> DeepseekParser {
        DeepseekParser::new(thinking, tools, stream_tools)
    }
}

impl Dialect for DeepSeek41 {
    /// Python's `DeepSeek41.parser`: the DeepSeek 4.1 reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(DeepseekParser::new(thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "deepseek41"
    }

    fn uses_template_source(&self) -> bool {
        false
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        &[EOS]
    }

    fn reasoning_close(&self) -> &'static str {
        "\n</think>"
    }

    fn forced_call_ends_reply(&self) -> bool {
        true
    }

    fn nothink_lead(&self) -> &'static str {
        CALLS_GAP
    }

    fn image_pad(&self) -> &'static str {
        enc::IMAGE_PLACEHOLDER
    }

    fn image_start(&self) -> &'static str {
        ""
    }

    fn in_engine_vision(&self) -> bool {
        true
    }

    fn caps(&self) -> Caps {
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: true,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    /// Python's `DeepSeek41.effort_level`: the encoder takes the frontend's level as it is.
    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        Ok(level.clone())
    }

    /// Python's `DeepSeek41.template_kwargs`: `preserve_reasoning` becomes the encoder's `drop_thinking`.
    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        if !kwargs.contains_key("preserve_reasoning") {
            return kwargs.clone();
        }
        let mut out = kwargs.clone();
        if let Some(preserve) = out.shift_remove("preserve_reasoning") {
            out.insert("drop_thinking".to_string(), Value::Bool(!enc::py_truthy(&preserve)));
        }
        out
    }

    /// Python's `DeepSeek41.literal_tags`: the frontend's literal tags plus the DSML marker, longest first.
    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        let mut tags = crate::dialect::literal_tags(controls);
        tags.push((enc::DSML_TOKEN.to_string(), DSML_MARK.to_string()));
        tags.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        tags
    }

    fn video_text(&self, _times: &[f64], _rows: usize) -> String {
        // Python's DeepSeek41 does not override video_text: the base raises NotImplementedError.
        unimplemented!("DeepSeek41 has no video protocol")
    }

    /// Python's `DeepSeek41.forced_opening`: the text that opens a call to a tool for a forced tool choice.
    fn forced_opening(&self, name: Option<&str>) -> String {
        let mut head = String::with_capacity(64);
        head.push_str(CALLS_START);
        head.push('\n');
        head.push_str(INVOKE_START);
        head.push_str(" name=\"");
        if let Some(name) = name {
            head.push_str(name);
            head.push_str("\">\n");
        }
        head
    }
}

/// Python's `DeepseekParser` keeps `state` as the strings "reasoning" / "content" / "call"; the
/// Rust parser does the same, so this returns it directly.
impl crate::output_parser::ReplyParserState for DeepseekParser {
    fn state(&self) -> &'static str {
        self.state
    }
}

impl crate::output_parser::Parser for DeepseekParser {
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
        // Python: `isinstance(DeepseekParser(...), OutputParser)` — a standalone parser.
        false
    }
}

#[cfg(test)]
#[path = "../test/test_deepseek41.rs"]
mod tests;
