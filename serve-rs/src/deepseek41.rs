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
mod tests {
    use super::*;

    /// Mirror of `test_deepseek41.py::_parse`: feed `text` in the given cuts, then finish; concatenate each
    /// channel and reassemble the streamed tool arguments per tool (the streamed JSON must equal the parsed one).
    fn parse(text: &str, thinking: bool, cuts: Option<&[usize]>, tools: Option<&[Value]>) -> (String, String, Vec<ToolCall>, Vec<String>) {
        let mut parser = DeepseekParser::new(thinking, tools, true);
        let mut events: Vec<Event> = Vec::new();
        let mut pieces: Vec<&str> = Vec::new();
        let mut start = 0;
        for cut in cuts.unwrap_or(&[]) {
            pieces.push(&text[start..*cut]);
            start = *cut;
        }
        pieces.push(&text[start..]);
        for piece in pieces {
            events.extend(parser.feed(piece));
        }
        events.extend(parser.finish());
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<ToolCall> = Vec::new();
        let mut order: Vec<String> = Vec::new();
        let mut streamed: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for event in &events {
            match event.kind {
                EventKind::Reasoning => reasoning.push_str(&event.text),
                EventKind::Content => content.push_str(&event.text),
                EventKind::ToolStart => {
                    if let Some(call) = &event.call {
                        streamed.insert(call.id.clone(), String::new());
                        order.push(call.id.clone());
                    }
                }
                EventKind::ToolArgs => {
                    if let Some(call) = &event.call {
                        streamed.entry(call.id.clone()).or_default().push_str(&event.text);
                    }
                }
                EventKind::ToolCall => {
                    if let Some(call) = &event.call {
                        calls.push(call.clone());
                    }
                }
            }
        }
        let out: Vec<String> = order.iter().map(|id| streamed.get(id).cloned().unwrap_or_default()).collect();
        (reasoning, content, calls, out)
    }

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments: args.as_object().cloned().unwrap_or_default(),
            id: String::new(),
        }
    }

    // ─── Template (test_deepseek41.py::Template) ───────────────────────────────────────────────────────────

    #[test]
    fn a_user_message_is_its_own_block() {
        let text = DeepseekTemplate::new().render(&json!([{"role": "user", "content": "hi"}]), None, &Map::new()).unwrap();
        let expect = enc::encode_messages(&[json!({"role": "user", "content": "hi"})], "thinking", &[], true, None).unwrap();
        assert_eq!(text, expect);
        assert!(text.ends_with(enc::THINKING_START));
    }

    #[test]
    fn a_chat_prompt_is_just_the_user_block_and_a_close() {
        // Mirrors the encoder's own chat prompt: BOS + user + "hi" + assistant + </think>, and no system message —
        // render does not invent one.
        let text = DeepseekTemplate::new()
            .render(&json!([{"role": "user", "content": "hi"}]), None, json!({"enable_thinking": false}).as_object().unwrap())
            .unwrap();
        let expect = format!("{}{}hi{}{}", enc::BOS_TOKEN, enc::USER_SP, enc::ASSISTANT_SP, enc::THINKING_END);
        assert_eq!(text, expect);
    }

    #[test]
    fn an_existing_system_message_is_the_system_prompt() {
        let messages = json!([{"role": "system", "content": "Speak like a pirate."}, {"role": "user", "content": "hi"}]);
        let text = DeepseekTemplate::new().render(&messages, None, &Map::new()).unwrap();
        let expect = enc::encode_messages(messages.as_array().unwrap(), "thinking", &[], true, None).unwrap();
        assert_eq!(text, expect);
    }

    #[test]
    fn tools_are_wrapped_as_function_definitions() {
        let messages = json!([{"role": "user", "content": "hi"}]);
        let tools = json!([{"name": "search", "description": "Search the web.", "parameters": {"type": "object"}}]);
        let text = DeepseekTemplate::new().render(&messages, Some(&tools), &Map::new()).unwrap();
        let wrapped = vec![json!({"type": "function", "function": tools[0]})];
        let with_tools = json!([{"role": "system", "content": "", "tools": wrapped}, {"role": "user", "content": "hi"}]);
        let expect = enc::encode_messages(with_tools.as_array().unwrap(), "thinking", &[], true, None).unwrap();
        assert_eq!(text, expect);
        assert!(text.contains("search"));
    }

    #[test]
    fn tools_go_on_the_first_system_message_when_there_is_one() {
        let messages = json!([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}]);
        let tools = json!([{"name": "search"}]);
        let text = DeepseekTemplate::new().render(&messages, Some(&tools), &Map::new()).unwrap();
        let mut first = messages[0].clone();
        first.as_object_mut().unwrap().insert("tools".to_string(), Value::Array(vec![json!({"type": "function", "function": tools[0]})]));
        let expect = enc::encode_messages(&[first, messages[1].clone()], "thinking", &[], true, None).unwrap();
        assert_eq!(text, expect);
        assert_eq!(text.matches("Be brief").count(), 1);
    }

    #[test]
    fn disabling_thinking_switches_the_mode_to_chat() {
        let messages = json!([{"role": "user", "content": "hi"}]);
        let text = DeepseekTemplate::new().render(&messages, None, json!({"enable_thinking": false}).as_object().unwrap()).unwrap();
        let expect = enc::encode_messages(messages.as_array().unwrap(), "chat", &[], true, None).unwrap();
        assert_eq!(text, expect);
        assert!(!text.contains(enc::THINKING_START));
    }

    #[test]
    fn a_reasoning_effort_reaches_the_encoder() {
        let messages = json!([{"role": "user", "content": "hi"}]);
        for (word, effort) in [("low", Some(Value::String("low".into()))), ("medium", None), ("high", Some(Value::String("high".into()))), ("max", Some(Value::String("max".into())))] {
            let text = DeepseekTemplate::new().render(&messages, None, json!({"reasoning_effort": word}).as_object().unwrap()).unwrap();
            let expect = enc::encode_messages(messages.as_array().unwrap(), "thinking", &[], true, effort.as_ref()).unwrap();
            assert_eq!(text, expect);
        }
    }

    #[test]
    fn dropping_history_stops_the_reasoning_of_old_turns() {
        let messages = json!([{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}, {"role": "user", "content": "three"}]);
        let text = DeepseekTemplate::new().render(&messages, None, json!({"drop_thinking": false}).as_object().unwrap()).unwrap();
        let expect = enc::encode_messages(messages.as_array().unwrap(), "thinking", &[], false, None).unwrap();
        assert_eq!(text, expect);
    }

    #[test]
    fn an_empty_tool_list_changes_nothing() {
        let messages = json!([{"role": "user", "content": "hi"}]);
        let plain = DeepseekTemplate::new().render(&messages, None, &Map::new()).unwrap();
        let with_empty = DeepseekTemplate::new().render(&messages, Some(&json!([])), &Map::new()).unwrap();
        assert_eq!(plain, with_empty);
    }

    #[test]
    fn from_openai_request_matches_rendering_its_own_messages() {
        let req = json!({"messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"}
        ]});
        let (messages, _tools, _kwargs) = crate::frontend::openai_to_messages(&req, false).unwrap();
        let text = DeepseekTemplate::new().render(&Value::Array(messages), None, &Map::new()).unwrap();
        assert!(text.contains("You are helpful."));
        assert!(text.ends_with(enc::THINKING_START));
    }

    #[test]
    fn no_generation_prompt_strips_a_trailing_assistant_opening() {
        // Mirrors the Python test: chat mode with no generation prompt is just BOS + user + "hi".
        let messages = json!([{"role": "user", "content": "hi"}]);
        let text = DeepseekTemplate::new()
            .render(&messages, None, json!({"add_generation_prompt": false, "enable_thinking": false}).as_object().unwrap())
            .unwrap();
        let expect = format!("{}{}hi", enc::BOS_TOKEN, enc::USER_SP);
        assert_eq!(text, expect);
    }

    #[test]
    fn the_dialect_reports_its_own_capabilities() {
        let dialect = DeepSeek41::new();
        assert!(!dialect.uses_template_source());
        let caps = dialect.caps();
        assert!(caps.supports_tool_calls && caps.supports_parallel_tool_calls);
        assert!(caps.supports_reasoning_effort && caps.supports_system_role && caps.supports_preserve_reasoning);
        assert_eq!(dialect.reasoning_close(), "\n</think>");
        assert_eq!(dialect.stop_texts(), &[EOS]);
        assert!(dialect.forced_call_ends_reply());
        assert_eq!(dialect.nothink_lead(), "\n\n");
        assert_eq!(DeepSeek41::forced_opening(&dialect, None), "<\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} invoke name=\"");
        assert_eq!(DeepSeek41::forced_opening(&dialect, Some("run")), "<\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} invoke name=\"run\">\n");
        assert_eq!(DeepSeek41::image_pad(&dialect), enc::IMAGE_PLACEHOLDER);
        assert_eq!(DeepSeek41::image_start(&dialect), "");
        assert!(DeepSeek41::in_engine_vision(&dialect));
        assert_eq!(DeepSeek41::effort_level(&dialect, &Value::String("high".into())).unwrap(), Value::String("high".into()));
        assert_eq!(DeepSeek41::effort_level(&dialect, &json!(30)).unwrap(), json!(30));
    }

    // ─── Parser: reasoning and answers (test_deepseek41_dialect.py::Parse) ───────────────────────────────────

    const CALLS: &str = "<\u{ff5c}DSML\u{ff5c} calls>\n";

    /// Python's `invoke`: one invoke element. A parameter is (name, value, is_string).
    fn invoke(name: &str, params: &[(&str, &str, bool)]) -> String {
        let mut out = format!("<\u{ff5c}DSML\u{ff5c} invoke name=\"{name}\">\n");
        for (k, v, is_str) in params {
            out.push_str(&format!(
                "<\u{ff5c}DSML\u{ff5c} parameter name=\"{k}\" string=\"{}\">{v}</\u{ff5c}DSML\u{ff5c} parameter>\n",
                if *is_str { "true" } else { "false" }
            ));
        }
        out.push_str("</\u{ff5c}DSML\u{ff5c} invoke>\n");
        out
    }

    /// The byte offsets of every character start in `text` — Python cuts by character, Rust slices by byte.
    fn boundaries(text: &str) -> Vec<usize> {
        text.char_indices().map(|(i, _)| i).collect()
    }

    /// Python-style character-index cuts translated to byte offsets.
    fn byte_cuts(text: &str, char_cuts: &[usize]) -> Vec<usize> {
        let b = boundaries(text);
        char_cuts.iter().filter_map(|&c| b.get(c).copied()).collect()
    }

    /// Python's `all_splits` cut plans: none, all at once, forty deterministic "random" samples (an LCG stands
    /// in for `random.Random(s)`), and every single cut.
    fn cut_plans(n: usize) -> Vec<Vec<usize>> {
        let mut plans: Vec<Vec<usize>> = vec![vec![], (1..n).collect()];
        for seed in 0..40u64 {
            let len = n - 1; // the cut positions are 1..n, i.e. `len` of them
            let k = len.min(6);
            let mut picks: Vec<usize> = (1..n).collect();
            let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            for i in 0..k {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let j = i + (state >> 33) as usize % (len - i);
                picks.swap(i, j);
            }
            let mut plan = picks[..k].to_vec();
            plan.sort();
            plans.push(plan);
        }
        for i in 1..n {
            plans.push(vec![i]);
        }
        plans
    }

    /// Python's `all_splits`: the same result for one piece, every single cut, one character at a time and
    /// random cuts — compared by (reasoning, content, (name, arguments) per call), and the streamed argument
    /// JSON must equal the parsed arguments.
    fn all_splits(text: &str, thinking: bool, want: (&str, &str, Vec<(&str, Value)>)) {
        let b = boundaries(text);
        for plan in &cut_plans(b.len()) {
            let cuts: Vec<usize> = plan.iter().map(|&c| b[c]).collect();
            let (reasoning, content, calls, streamed) = parse(text, thinking, Some(&cuts), None);
            let got: Vec<(&str, Value)> = calls.iter().map(|c| (c.name.as_str(), Value::Object(c.arguments.clone()))).collect();
            let shown: Vec<usize> = cuts.iter().take(10).copied().collect();
            assert_eq!((reasoning.as_str(), content.as_str(), got), want, "cuts {shown:?}");
            for (args, c) in streamed.iter().zip(calls.iter()) {
                assert_eq!(serde_json::from_str::<Value>(args).unwrap_or(Value::Null), Value::Object(c.arguments.clone()), "cuts {shown:?}");
            }
        }
    }

    /// The Python event log: one (kind name, text) pair per event — the shape the event-level tests pin.
    fn event_log(events: &[Event]) -> Vec<(String, String)> {
        events
            .iter()
            .map(|e| {
                let kind = match e.kind {
                    EventKind::Reasoning => "reasoning",
                    EventKind::Content => "content",
                    EventKind::ToolStart => "tool_start",
                    EventKind::ToolArgs => "tool_args",
                    EventKind::ToolCall => "tool_call",
                };
                (kind.to_string(), e.text.clone())
            })
            .collect()
    }

    #[test]
    fn a_plain_answer_is_content() {
        all_splits("Hello, world!\nWhat's up?", false, ("", "Hello, world!\nWhat's up?", vec![]));
    }

    #[test]
    fn reasoning_then_an_answer() {
        all_splits("I'm\nthinking</think>Hello, world!", true, ("I'm\nthinking", "Hello, world!", vec![]));
    }

    #[test]
    fn empty_reasoning_is_no_reasoning() {
        all_splits("</think>answer", true, ("", "answer", vec![]));
    }

    #[test]
    fn a_close_before_the_reasoning_does_not_swallow_it() {
        all_splits("</think>draft</think>answer", true, ("draft", "answer", vec![]));
        all_splits("</think></think>answer", true, ("", "answer", vec![]));
        all_splits("</think>answer</thi", true, ("", "answer</thi", vec![]));
        // The draft is held while the ambiguity settles; the second close publishes it as reasoning.
        let mut p = DeepseekParser::new(true, None, true);
        for ch in "</think>draft".chars() {
            assert!(p.feed(&ch.to_string()).is_empty());
        }
        assert_eq!(
            event_log(&p.feed("</think>answer")),
            vec![("reasoning".to_string(), "draft".to_string()), ("content".to_string(), "answer".to_string())]
        );
    }

    #[test]
    fn whitespace_only_reasoning_is_no_reasoning() {
        // Whitespace before the first close is not reasoning: the text after it is held like an empty close's.
        for lead in ["\n", " ", "\n\n", " \t\n"] {
            let text = format!("{lead}</think>draft</think>answer");
            let want = format!("{lead}draft");
            all_splits(&text, true, (&want, "answer", vec![]));
            let text = format!("{lead}</think>answer");
            all_splits(&text, true, (lead, "answer", vec![]));
            let text = format!("{lead}</think></think>answer");
            all_splits(&text, true, (lead, "answer", vec![]));
        }
        let mut p = DeepseekParser::new(true, None, true);
        let mut events = Vec::new();
        for ch in "\n</think>draft".chars() {
            events.extend(p.feed(&ch.to_string()));
        }
        // The draft is not published: only the whitespace reasoning so far.
        assert_eq!(event_log(&events), vec![("reasoning".to_string(), "\n".to_string())]);
        // Nonempty reasoning is not held: its close ends the thinking, and a later tag is text.
        all_splits("\nthought</think>draft</think>answer", true, ("\nthought", "draft</think>answer", vec![]));
    }

    #[test]
    fn a_literal_tag_next_to_punctuation_stays_in_the_answer() {
        for answer in [
            "Use </think>.",
            "Use </think>, then stop",
            "Is it </think>?",
            "Call (see </think>)",
            "Use </think> now",
            "The tag </think> closes thinking.",
        ] {
            all_splits(&format!("</think>{answer}"), true, ("", answer, vec![]));
        }
    }

    #[test]
    fn spaced_delimiter_resolution() {
        // A space on both sides of the second close reads as a literal tag in the answer, with the text before
        // it. A space on one side only, or none, is a boundary.
        all_splits("</think>draft </think> answer", true, ("", "draft </think> answer", vec![]));
        all_splits("</think>draft </think>answer", true, ("draft ", "answer", vec![]));
        all_splits("</think>draft</think> answer", true, ("draft", " answer", vec![]));
        all_splits("</think>draft\n</think>\nanswer", true, ("draft\n", "\nanswer", vec![]));
        all_splits("</think>draft </think>", true, ("", "draft </think>", vec![]));
    }

    #[test]
    fn an_empty_close_does_not_publish_a_long_ambiguous_prefix() {
        let mut p = DeepseekParser::new(true, None, true);
        assert!(p.feed("</think>").is_empty());
        for _ in 0..1024 {
            assert!(p.feed("word ").is_empty());
        }
        let expected = format!("{}end", "word ".repeat(1024));
        assert_eq!(
            event_log(&p.feed("end</think>answer")),
            vec![("reasoning".to_string(), expected), ("content".to_string(), "answer".to_string())]
        );
    }

    #[test]
    fn an_empty_close_with_calls() {
        let call = format!("{}{}{}", CALLS, invoke("f", &[("x", "</think>", true)]), CALLS_END);
        for (prefix, reason) in [("", ""), ("draft</think>", "draft")] {
            let text = format!("</think>{prefix}answer\n\n{call}");
            all_splits(&text, true, (reason, "answer", vec![("f", json!({"x": "</think>"}))]));
        }
    }

    #[test]
    fn empty_close_literals_and_normal_streaming() {
        for answer in [
            "Use `</think>` here",
            "Print \"</think>\"",
            "Example: <think>x</think>",
            "The tag </think> closes thinking.",
            "Use \"</think>.\" to close",
        ] {
            all_splits(&format!("</think>{answer}"), true, ("", answer, vec![]));
        }
        all_splits("text</think>answer", false, ("", "text</think>answer", vec![]));
        for thinking in [true, false] {
            let mut p = DeepseekParser::new(thinking, None, true);
            if thinking {
                assert_eq!(event_log(&p.feed("draft"))[0].0, "reasoning");
                assert!(p.feed("</think>").is_empty());
            }
            assert_eq!(event_log(&p.feed("answer"))[0].1, "answer");
        }
    }

    #[test]
    fn an_answer_without_reasoning_stays_an_answer() {
        let text = "thinking hard\n</think>\nThe answer is 42.";
        let (_, content, calls, _) = parse(text, false, None, None);
        assert_eq!(content, "thinking hard\n</think>\nThe answer is 42.");
        assert!(calls.is_empty());
    }

    #[test]
    fn a_reasoned_reply_without_an_answer() {
        let (reasoning, content, calls, _) = parse("thinking hard\n</think>", true, None, None);
        assert_eq!(reasoning, "thinking hard\n");
        assert_eq!(content, "");
        assert!(calls.is_empty());
    }

    // ─── Parser: calls (test_deepseek41_dialect.py::Parse) ────────────────────────────────────────────────────

    #[test]
    fn a_call_block_alone_is_a_call() {
        let text = format!("{}{}{}", CALLS, invoke("run", &[("cmd", "ls -la", true)]), CALLS_END);
        let (reasoning, content, calls, streamed) = parse(&text, false, None, Some(&[json!({"name": "run"})]));
        assert_eq!(reasoning, "");
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "run");
        assert_eq!(calls[0].arguments["cmd"], Value::String("ls -la".into()));
        assert_eq!(streamed, vec![r#"{"cmd":"ls -la"}"#.to_string()]);
    }

    #[test]
    fn a_single_call_after_reasoning() {
        let text = format!("Let me check</think>\n\n{}{}{}", CALLS, invoke("get_time", &[("city", "Tokyo", true)]), CALLS_END);
        all_splits(&text, true, ("Let me check", "", vec![("get_time", json!({"city": "Tokyo"}))]));
    }

    #[test]
    fn content_then_a_call() {
        let text = format!("Checking.\n\n{}{}{}", CALLS, invoke("get_time", &[("city", "Tokyo", true)]), CALLS_END);
        all_splits(&text, false, ("", "Checking.", vec![("get_time", json!({"city": "Tokyo"}))]));
    }

    #[test]
    fn a_call_with_no_closing_think() {
        let text = format!("Let me check\n\n{}{}{}", CALLS, invoke("get_time", &[("city", "Tokyo", true)]), CALLS_END);
        all_splits(&text, true, ("Let me check", "", vec![("get_time", json!({"city": "Tokyo"}))]));
    }

    #[test]
    fn multiple_calls_in_one_block() {
        let text = format!(
            "{}{}{}{}",
            CALLS,
            invoke("get_time", &[("city", "Paris", true)]),
            invoke("get_weather", &[("city", "Paris", true), ("days", "3", false)]),
            CALLS_END
        );
        all_splits(
            &text,
            false,
            ("", "", vec![("get_time", json!({"city": "Paris"})), ("get_weather", json!({"city": "Paris", "days": 3}))]),
        );
    }

    #[test]
    fn value_types() {
        let text = format!(
            "{}{}{}",
            CALLS,
            invoke("f", &[
                ("a", "{\"k\": [1, 2]}", false),
                ("b", "true", false),
                ("c", "12", true),
                ("d", "null", false),
                ("e", "not json", true),
            ]),
            CALLS_END
        );
        all_splits(
            &text,
            false,
            ("", "", vec![("f", json!({"a": {"k": [1, 2]}, "b": true, "c": "12", "d": null, "e": "not json"}))]),
        );
    }

    #[test]
    fn a_string_value_keeps_markup_and_newlines() {
        let value = "line1\n  <b>\"x\"</b> \\ tab\t</\u{ff5c}DSML\u{ff5c} invoke text\nend";
        let text = format!("{}{}{}", CALLS, invoke("write", &[("body", value, true)]), CALLS_END);
        all_splits(&text, false, ("", "", vec![("write", json!({"body": value}))]));
    }

    #[test]
    fn a_union_of_string_and_escaped_close_tag_in_a_json_object() {
        // The string branch via string="true" and the object branch via string="false" with a \u003c-escaped close tag.
        let plain = format!(
            "{}{}{}",
            CALLS,
            invoke("SendMessage", &[("to", "alice", true), ("message", "line1\nline2", true)]),
            CALLS_END
        );
        all_splits(&plain, false, ("", "", vec![("SendMessage", json!({"to": "alice", "message": "line1\nline2"}))]));
        let escaped_obj = "{\"type\":\"shutdown_response\",\"request_id\":\"r1\",\"approve\":true,\"reason\":\"keep \\u003c/\u{ff5c}DSML\u{ff5c} parameter> intact\"}";
        let structured = format!(
            "{}{}{}",
            CALLS,
            invoke("SendMessage", &[("to", "alice", true), ("message", escaped_obj, false)]),
            CALLS_END
        );
        all_splits(
            &structured,
            false,
            ("", "", vec![("SendMessage", json!({
                "to": "alice",
                "message": {
                    "type": "shutdown_response",
                    "request_id": "r1",
                    "approve": true,
                    "reason": "keep </\u{ff5c}DSML\u{ff5c} parameter> intact"
                }
            }))]),
        );
    }

    #[test]
    fn a_unicode_value() {
        let text = format!("{}{}{}", CALLS, invoke("f", &[("s", "你好 😀", true)]), CALLS_END);
        all_splits(&text, false, ("", "", vec![("f", json!({"s": "你好 😀"}))]));
    }

    #[test]
    fn a_call_without_parameters() {
        let text = format!("{}{}{}", CALLS, invoke("ping", &[]), CALLS_END);
        all_splits(&text, false, ("", "", vec![("ping", json!({}))]));
    }

    #[test]
    fn a_namespaced_name_is_kept() {
        let text = format!("{}{}{}", CALLS, invoke("ns::f", &[("x", "1", true)]), CALLS_END);
        all_splits(&text, false, ("", "", vec![("ns::f", json!({"x": "1"}))]));
    }

    #[test]
    fn an_answer_after_the_call_block_is_text() {
        let text = format!("{}{}{}tail", CALLS, invoke("f", &[("x", "1", true)]), CALLS_END);
        all_splits(&text, false, ("", "tail", vec![("f", json!({"x": "1"}))]));
    }

    #[test]
    fn angle_text_is_not_held_forever() {
        all_splits("a < b and <\u{ff5c}D not a tag", false, ("", "a < b and <\u{ff5c}D not a tag", vec![]));
    }

    #[test]
    fn tool_events_stream_in_order() {
        let mut p = DeepseekParser::new(false, None, true);
        let text = format!("{}{}{}", CALLS, invoke("f", &[("s", "ab", true), ("n", "1", false)]), CALLS_END);
        let mut events: Vec<Event> = Vec::new();
        for ch in text.chars() {
            events.extend(p.feed(&ch.to_string()));
        }
        events.extend(p.finish());
        let log = event_log(&events);
        assert_eq!(log.first().map(|(k, _)| k.as_str()), Some("tool_start"));
        assert_eq!(log.last().map(|(k, _)| k.as_str()), Some("tool_call"));
        let args: String = events
            .iter()
            .filter(|e| matches!(e.kind, EventKind::ToolArgs))
            .map(|e| e.text.clone())
            .collect();
        assert_eq!(args, "{\"s\":\"ab\",\"n\":1}");
        let ids: std::collections::HashSet<String> = events.iter().filter_map(|e| e.call.as_ref()).map(|c| c.id.clone()).collect();
        assert_eq!(ids.len(), 1);
    }

    #[test]
    fn state_follows_the_reply() {
        let mut p = DeepseekParser::new(true, None, true);
        assert_eq!(p.state, "reasoning");
        p.feed("hmm</think>");
        assert_eq!(p.state, "content");
    }

    #[test]
    fn a_cut_off_call_is_closed_without_a_tool_call() {
        let text = format!(
            "{}<\u{ff5c}DSML\u{ff5c} invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"s\" string=\"true\">abc",
            CALLS
        );
        let (reasoning, content, calls, streamed) = parse(&text, false, None, None);
        assert_eq!((reasoning.as_str(), content.as_str()), ("", ""));
        assert!(calls.is_empty());
        assert_eq!(streamed, vec![r#"{"s":"abc"}"#.to_string()]);
    }

    #[test]
    fn a_cut_off_non_string_parameter_yields_streamed_json_only() {
        let text = format!(
            "{}<\u{ff5c}DSML\u{ff5c} invoke name=\"run\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"cmd\" string=\"false\">ab",
            CALLS
        );
        let (_, _, calls, streamed) = parse(&text, false, None, None);
        assert!(calls.is_empty());
        assert_eq!(streamed, vec![r#"{"cmd":"ab"}"#.to_string()]);
    }

    #[test]
    fn a_json_parameter_cut_off_mid_value_yields_streamed_json_only() {
        let text = format!(
            "{}<\u{ff5c}DSML\u{ff5c} invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"n\" string=\"false\">{{\"a\": ",
            CALLS
        );
        let (_, _, calls, streamed) = parse(&text, false, None, None);
        assert!(calls.is_empty());
        assert_eq!(streamed, vec![r#"{"n":"{\"a\": "}"#.to_string()]);
    }

    #[test]
    fn a_parameter_tag_cut_off_mid_tag_yields_no_call() {
        let text = format!(
            "{}<\u{ff5c}DSML\u{ff5c} invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"s\" string=\"tru",
            CALLS
        );
        let (_, _, calls, streamed) = parse(&text, false, None, None);
        assert!(calls.is_empty());
        assert_eq!(streamed, vec!["{}".to_string()]);
    }

    #[test]
    fn an_unfinished_block_header_is_text() {
        let (_, content, calls, _) = parse("hello <\u{ff5c}DSML\u{ff5c} ca", false, None, None);
        assert_eq!(content, "hello <\u{ff5c}DSML\u{ff5c} ca");
        assert!(calls.is_empty());
    }

    #[test]
    fn it_matches_the_encoders_own_parser() {
        // The encoder writes the assistant turn and the parser reads it back: reasoning, content and calls agree.
        let msg = json!({"role": "assistant", "content": "Looking.", "reasoning_content": "hmm",
                         "tool_calls": [
                             {"function": {"name": "f", "arguments": {"a": "x\ny", "b": [1, {"c": null}], "d": 2.5}}},
                             {"function": {"name": "g", "arguments": {}}}
                         ]});
        let text = enc::encode_messages(&[json!({"role": "user", "content": "q"}), msg], "thinking", &[], false, None).unwrap();
        let marker = format!("{}{}", enc::ASSISTANT_SP, enc::THINKING_START);
        let start = text.find(&marker).expect("assistant think marker") + marker.len();
        let completion = &text[start..];
        let reference = enc::parse_message_from_completion_text(completion, "thinking");
        let trimmed = completion.strip_suffix(EOS).unwrap_or(completion);
        let cuts = byte_cuts(trimmed, &[7, 40, 90]);
        let (reasoning, content, calls, _) = parse(trimmed, true, Some(&cuts), None);
        assert_eq!(Value::String(reasoning), reference["reasoning_content"]);
        assert_eq!(Value::String(content), reference["content"]);
        let want: Vec<(String, Value)> = reference["tool_calls"]
            .as_array()
            .expect("tool_calls array")
            .iter()
            .map(|c| {
                (
                    c["function"]["name"].as_str().expect("name").to_string(),
                    serde_json::from_str(c["function"]["arguments"].as_str().expect("arguments")).unwrap(),
                )
            })
            .collect();
        let got: Vec<(String, Value)> = calls.iter().map(|c| (c.name.clone(), Value::Object(c.arguments.clone()))).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn a_parameter_without_invoke_is_neither_a_call_nor_answer_text() {
        let broken = format!(
            "{}<\u{ff5c}DSML\u{ff5c} parameter name=\"code\">private</\u{ff5c}DSML\u{ff5c} parameter>\n</\u{ff5c}DSML\u{ff5c} invoke>\n",
            CALLS
        );
        let tools = [json!({"name": "run"})];
        for (text, expected) in [
            (broken.clone(), String::new()),
            (format!("{broken}{CALLS_END}After."), "After.".to_string()),
        ] {
            let b = boundaries(&text);
            let mut plans: Vec<Vec<usize>> = vec![vec![]];
            for i in 1..b.len() {
                plans.push(vec![i]);
            }
            for plan in &plans {
                let cuts: Vec<usize> = plan.iter().map(|&c| b[c]).collect();
                let result = parse(&text, false, Some(&cuts), Some(&tools));
                let shown: Vec<usize> = cuts.iter().take(10).copied().collect();
                assert_eq!(
                    (result.0.as_str(), result.1.as_str(), result.2.len(), result.3.len()),
                    ("", expected.as_str(), 0, 0),
                    "cuts {shown:?}"
                );
            }
        }
        // Without tools offered the whole broken block is just answer text.
        let (_, content, _, _) = parse(&broken, false, None, None);
        assert_eq!(content, broken);
    }

    #[test]
    fn a_malformed_invoke_does_not_stall_or_drop_its_tail() {
        // A malformed parameter tag inside an invoke recovers cleanly and preserves trailing text.
        let bad_param = format!(
            "{}<\u{ff5c}DSML\u{ff5c} invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"x\">1</\u{ff5c}DSML\u{ff5c} parameter>\nHello after.",
            CALLS
        );
        let b = boundaries(&bad_param);
        let mut plans: Vec<Vec<usize>> = vec![vec![], byte_cuts(&bad_param, &[5, 25, 60])];
        for i in 1..b.len() {
            plans.push(vec![i]);
        }
        for plan in &plans {
            let cuts: Vec<usize> = plan.iter().map(|&c| b[c]).collect();
            let (_, content, calls, _) = parse(&bad_param, false, Some(&cuts), None);
            assert!(calls.is_empty(), "cuts {plan:?}");
            assert!(content.contains("Hello after."), "cuts {plan:?}");
        }
        // An unclosed invoke followed directly by </\u{ff5c}DSML\u{ff5c} calls> still emits trailing answer text.
        let closed_early = format!("{}<\u{ff5c}DSML\u{ff5c} invoke name=\"f\">\n{CALLS_END}After calls.", CALLS);
        let b = boundaries(&closed_early);
        let mut plans: Vec<Vec<usize>> = vec![vec![]];
        for i in 1..b.len() {
            plans.push(vec![i]);
        }
        for plan in &plans {
            let cuts: Vec<usize> = plan.iter().map(|&c| b[c]).collect();
            let (_, content, calls, _) = parse(&closed_early, false, Some(&cuts), None);
            assert_eq!((content.as_str(), calls.len()), ("After calls.", 0), "cuts {plan:?}");
        }
        // An unclosed invoke followed by a valid second invoke still parses the second invoke.
        let second = format!("{}<\u{ff5c}DSML\u{ff5c} invoke name=\"broken\">\n{}{}", CALLS, invoke("good", &[("x", "1", true)]), CALLS_END);
        let b = boundaries(&second);
        let mut plans: Vec<Vec<usize>> = vec![vec![], byte_cuts(&second, &[10, 40])];
        for i in 1..b.len() {
            plans.push(vec![i]);
        }
        for plan in &plans {
            let cuts: Vec<usize> = plan.iter().map(|&c| b[c]).collect();
            let (_, _, calls, _) = parse(&second, false, Some(&cuts), None);
            let got: Vec<(&str, Value)> = calls.iter().map(|c| (c.name.as_str(), Value::Object(c.arguments.clone()))).collect();
            assert_eq!(got, vec![("good", json!({"x": "1"}))], "cuts {plan:?}");
        }
    }

    #[test]
    fn a_prose_calls_tag_and_a_second_block_preserve_text_and_calls() {
        // Prose <\u{ff5c}DSML\u{ff5c} calls> followed by a real call block, in one chunk and split.
        let mixed = format!(
            "Use <\u{ff5c}DSML\u{ff5c} calls> to call tools.\n\n{}{}{}",
            CALLS,
            invoke("f", &[("x", "1", true)]),
            CALLS_END
        );
        all_splits(&mixed, false, ("", "Use <\u{ff5c}DSML\u{ff5c} calls> to call tools.", vec![("f", json!({"x": "1"}))]));
        // A completed call followed by prose without </\u{ff5c}DSML\u{ff5c} calls> must not prepend a bogus CALLS_START.
        let unclosed = format!("{}{}Done.", CALLS, invoke("f", &[("x", "1", true)]));
        all_splits(&unclosed, false, ("", "Done.", vec![("f", json!({"x": "1"}))]));
        // A trailing non-call <\u{ff5c}DSML\u{ff5c} calls> after a completed call block is not dropped at finish().
        let trailing = format!("{}{}{} see <\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} inv", CALLS, invoke("f", &[("x", "1", true)]), CALLS_END);
        let (_, content, calls, _) = parse(&trailing, false, None, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(content, " see <\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} inv");
    }

    #[test]
    fn stream_tools_false_drops_a_cut_call_and_keeps_a_complete_call() {
        let mut p = DeepseekParser::new(false, None, false);
        let text = format!(
            "{}<\u{ff5c}DSML\u{ff5c} invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"s\" string=\"true\">abc",
            CALLS
        );
        let mut events = p.feed(&text);
        events.extend(p.finish());
        assert!(events.iter().all(|e| !matches!(e.kind, EventKind::ToolStart | EventKind::ToolArgs | EventKind::ToolCall)));
        let mut p2 = DeepseekParser::new(false, None, false);
        let text2 = format!("{}{}{}", CALLS, invoke("f", &[("s", "abc", true)]), CALLS_END);
        let mut events2 = p2.feed(&text2);
        events2.extend(p2.finish());
        assert_eq!(events2.len(), 1);
        assert_eq!(events2[0].kind, EventKind::ToolCall);
        let c = events2[0].call.as_ref().expect("tool call");
        assert_eq!(c.name, "f");
        assert_eq!(c.arguments["s"], json!("abc"));
    }

    // ─── Kept from the original suite: blocks that need no blank line, junk, empty names ─────────────────────

    #[test]
    fn an_empty_call_block_is_an_answer() {
        let text = format!("{}{CALLS_END}", CALLS);
        let (_, content, calls, _) = parse(&text, false, None, None);
        assert_eq!(content, "");
        assert!(calls.is_empty());
    }

    #[test]
    fn a_json_parameter_keeps_its_type() {
        let text = format!(
            "{}{}{}",
            CALLS,
            invoke("run", &[("n", "7", false), ("f", "1.5", false), ("b", "true", false), ("z", "null", false)]),
            CALLS_END
        );
        let (_, _, calls, _) = parse(&text, false, None, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["n"], json!(7));
        assert_eq!(calls[0].arguments["f"], json!(1.5));
        assert_eq!(calls[0].arguments["b"], json!(true));
        assert_eq!(calls[0].arguments["z"], Value::Null);
    }

    #[test]
    fn a_parameter_which_is_not_json_stays_text() {
        let text = format!("{}{}{}", CALLS, invoke("run", &[("bad", "{oops", false)]), CALLS_END);
        let (_, _, calls, _) = parse(&text, false, None, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["bad"], Value::String("{oops".into()));
    }

    #[test]
    fn two_calls_in_one_block() {
        let text = format!("{}{}{}", CALLS, invoke("a", &[("x", "1", true)]), invoke("b", &[("y", "2", true)]) + &CALLS_END);
        let (_, _, calls, streamed) = parse(&text, false, None, None);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "a");
        assert_eq!(calls[1].name, "b");
        assert_eq!(streamed.len(), 2);
    }

    #[test]
    fn a_value_containing_a_tag_start_survives() {
        // The value's own text contains the parameter tag's first character, so the parser must not cut early.
        let text = format!("{}{}{}", CALLS, invoke("run", &[("cmd", "a<b>c", true)]), CALLS_END);
        let (_, _, calls, _) = parse(&text, false, None, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["cmd"], Value::String("a<b>c".into()));
    }

    #[test]
    fn a_call_block_needs_no_blank_line_before_it() {
        let text = format!("answer{}{}{}", CALLS, invoke("run", &[("cmd", "ls", true)]), CALLS_END);
        let (_, content, calls, _) = parse(&text, false, None, None);
        assert_eq!(content, "answer");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments["cmd"], Value::String("ls".into()));
    }

    #[test]
    fn text_that_only_looks_like_a_call_is_answer_text() {
        let text = "<\u{ff5c}DSML\u{ff5c} calls and invokes>";
        let (_, content, calls, _) = parse(text, false, None, None);
        assert_eq!(content, text);
        assert!(calls.is_empty());
    }

    #[test]
    fn a_call_block_with_junk_inside_is_an_answer() {
        let text = format!("{}some junk here\n{CALLS_END}", CALLS);
        let (_, content, calls, _) = parse(&text, false, None, None);
        assert_eq!(content, format!("{CALLS}some junk here\n{CALLS_END}"));
        assert!(calls.is_empty());
    }

    #[test]
    fn an_invoke_name_may_be_empty() {
        let text = format!("{}{}{}", CALLS, invoke("", &[]), CALLS_END);
        let (_, _, calls, _) = parse(&text, false, None, None);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "");
    }

    #[test]
    fn a_call_block_that_starts_with_something_else_is_answer_text() {
        let text = format!("{}garbage\n{}{}", CALLS, invoke("f", &[]), CALLS_END);
        let (_, content, calls, _) = parse(&text, false, None, None);
        assert!(content.contains("<\u{ff5c}DSML\u{ff5c} calls>"));
        assert!(calls.is_empty());
    }

    #[test]
    fn the_reasoning_channel_ends_before_the_answer_starts() {
        // There is no "reasoning end" event: the channel switch is the state change, and the answer arrives as
        // content events once the state is "content".
        let mut parser = DeepseekParser::new(true, None, true);
        let mut content_after_close = false;
        for ch in "thinking\n</think>\nThe answer.".chars() {
            for event in parser.feed(&ch.to_string()) {
                if parser.state == "content" && event.kind == EventKind::Content {
                    content_after_close = true;
                }
            }
        }
        assert!(content_after_close);
    }

    #[test]
    fn chunk_boundaries_never_change_the_result() {
        // A reply with reasoning, content and a call: every cut plan gives the same channels and the same calls.
        let text = format!("thinking hard\n</think>\nLet me check.\n\n{}{}{}", CALLS, invoke("run", &[("cmd", "ls -la", true)]), CALLS_END);
        let reference = parse(&text, true, None, None);
        let reference_tuple = (
            reference.0.clone(),
            reference.1.clone(),
            reference.2.iter().map(|c| (c.name.clone(), c.arguments.clone())).collect::<Vec<_>>(),
        );
        let b = boundaries(&text);
        for plan in &cut_plans(b.len()) {
            let cuts: Vec<usize> = plan.iter().map(|&c| b[c]).collect();
            let got = parse(&text, true, Some(&cuts), None);
            let got_tuple = (
                got.0.clone(),
                got.1.clone(),
                got.2.iter().map(|c| (c.name.clone(), c.arguments.clone())).collect::<Vec<_>>(),
            );
            let shown: Vec<usize> = cuts.iter().take(10).copied().collect();
            assert_eq!(got_tuple, reference_tuple, "cuts {shown:?}");
        }
    }

    // ─── Dialect seams (test_deepseek41_dialect.py::Seam) ─────────────────────────────────────────────────────

    #[test]
    fn forced_openings_parse_back() {
        let d = DeepSeek41::new();
        let text = format!(
            "{}{}<\u{ff5c}DSML\u{ff5c} parameter name=\"city\" string=\"true\">X</\u{ff5c}DSML\u{ff5c} parameter>\n</\u{ff5c}DSML\u{ff5c} invoke>\n{}",
            d.nothink_lead(),
            DeepSeek41::forced_opening(&d, Some("get_time")),
            CALLS_END
        );
        let mut p = DeepseekParser::new(false, None, true);
        let mut events = p.feed(&text);
        events.extend(p.finish());
        let names: Vec<&str> = events
            .iter()
            .filter(|e| matches!(e.kind, EventKind::ToolCall))
            .filter_map(|e| e.call.as_ref())
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(names, vec!["get_time"]);
        let text = format!("{}f\">\n</\u{ff5c}DSML\u{ff5c} invoke>\n{}", DeepSeek41::forced_opening(&d, None), CALLS_END);
        let mut p = DeepseekParser::new(false, None, true);
        let mut events = p.feed(&text);
        events.extend(p.finish());
        let names: Vec<&str> = events
            .iter()
            .filter(|e| matches!(e.kind, EventKind::ToolCall))
            .filter_map(|e| e.call.as_ref())
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(names, vec!["f"]);
    }

    #[test]
    fn tool_result_images_render_in_the_encoder_format() {
        let messages = json!([
            {"role": "user", "content": "go"},
            {"role": "tool", "content": [{"type": "text", "text": "seen"}, {"type": "image", "source": "x.png"}]}
        ]);
        let text = DeepseekTemplate::new()
            .render(&messages, None, json!({"enable_thinking": false}).as_object().unwrap())
            .unwrap();
        assert!(text.contains(&format!("<tool_result>seen\n\n{}</tool_result>", enc::IMAGE_PLACEHOLDER)));
    }

    #[test]
    fn an_image_block_renders_the_pad_text_once() {
        let d = DeepSeek41::new();
        let messages = json!([{"role": "user", "content": [
            {"type": "image", "source": "x.png"},
            {"type": "text", "text": "What is this?"}
        ]}]);
        let text = DeepseekTemplate::new()
            .render(&messages, None, json!({"enable_thinking": false}).as_object().unwrap())
            .unwrap();
        let pad = DeepSeek41::image_pad(&d).to_string();
        assert_eq!(text.matches(pad.as_str()).count(), 1);
        assert_eq!(DeepSeek41::image_start(&d), "");
    }

    // ─── openai_to_messages (test_deepseek41.py::OpenAI) ───────────────────────────────────────────────────

    #[test]
    fn roles_map_onto_encoder_roles() {
        let (messages, _tools, _kwargs) = crate::frontend::openai_to_messages(&json!({"messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "tool", "content": "t", "tool_call_id": "c1"}
        ]}), false).unwrap();
        let roles: Vec<&str> = messages.iter().filter_map(|m| m.get("role").and_then(Value::as_str)).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "tool"]);
    }

    #[test]
    fn tool_results_follow_their_calls_by_id() {
        // The private _call_id keys drive the ordering and are then dropped: the results come back in the
        // assistant's call order and no private key survives.
        let (messages, _tools, _kwargs) = crate::frontend::openai_to_messages(&json!({"messages": [
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c2", "content": "result_b"},
            {"role": "tool", "tool_call_id": "c1", "content": "result_a"}
        ]}), false).unwrap();
        let contents: Vec<Value> = messages[1..].iter().map(|m| m["content"].clone()).collect();
        assert_eq!(contents, vec![json!("result_a"), json!("result_b")]);
        for m in &messages {
            assert!(m.get("_call_id").is_none());
            if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                for c in calls {
                    assert!(c.get("_call_id").is_none());
                }
            }
        }
    }

    #[test]
    fn a_full_request_renders_with_calls_and_results() {
        // The Python `test_from_openai_request` mirror: the whole request round-trips through the frontend and
        // the dialect's renderer — the call, the result and the closing tags land where the encoder puts them.
        let req = json!({"messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": \"y\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}
        ],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "reasoning_effort": "none"});
        let (messages, tools, kwargs) = crate::frontend::openai_to_messages(&req, false).unwrap();
        let text = DeepseekTemplate::new()
            .render(&Value::Array(messages), tools.as_ref(), kwargs.as_object().unwrap())
            .unwrap();
        let invoke_f = "<\u{ff5c}DSML\u{ff5c} invoke name=\"f\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"x\" string=\"true\">y</\u{ff5c}DSML\u{ff5c} parameter>\n</\u{ff5c}DSML\u{ff5c} invoke>\n";
        let expected = format!(
            "{CALLS}{invoke_f}{CALLS_END}{EOS}{}<tool_result>ok</tool_result>{}{}",
            enc::USER_SP,
            enc::ASSISTANT_SP,
            enc::THINKING_END
        );
        assert!(text.contains(&expected), "the rendered prompt does not contain {expected:?}");
    }

    // ─── Controls (test_deepseek41.py::Controls) ───────────────────────────────────────────────────────────

    #[test]
    fn preserve_reasoning_becomes_the_encoder_s_drop_thinking() {
        let dialect = DeepSeek41::new();
        let kwargs = json!({"preserve_reasoning": true}).as_object().unwrap().clone();
        let out = DeepSeek41::template_kwargs(&dialect, &kwargs);
        assert_eq!(out.get("drop_thinking"), Some(&json!(false)));
        assert!(!out.contains_key("preserve_reasoning"));
        let kwargs = json!({"preserve_reasoning": false}).as_object().unwrap().clone();
        let out = DeepSeek41::template_kwargs(&dialect, &kwargs);
        assert_eq!(out.get("drop_thinking"), Some(&json!(true)));
    }

    #[test]
    fn kwargs_without_the_flag_pass_through_untouched() {
        let dialect = DeepSeek41::new();
        let kwargs = json!({"enable_thinking": false}).as_object().unwrap().clone();
        assert_eq!(DeepSeek41::template_kwargs(&dialect, &kwargs), kwargs);
    }

    #[test]
    fn literal_tags_are_the_dsml_marker_plus_the_controls_longest_first() {
        let dialect = DeepSeek41::new();
        let tags = DeepSeek41::literal_tags(&dialect, &["<tool>".to_string(), "<think>".to_string()]);
        let names: Vec<&str> = tags.iter().map(|(name, _)| name.as_str()).collect();
        assert!(names.contains(&enc::DSML_TOKEN));
        assert!(names.contains(&"<tool>"));
        assert!(names.contains(&"<think>"));
        let lengths: Vec<usize> = tags.iter().map(|(name, _)| name.len()).collect();
        let sorted = {
            let mut copy = lengths.clone();
            copy.sort_by(|a, b| b.cmp(a));
            copy
        };
        assert_eq!(lengths, sorted);
    }

    #[test]
    fn the_dsml_marker_is_marked_like_a_control_literal() {
        // The Python `test_dsml_marker_in_a_message_is_marked` mirror: the bare DSML marker is a literal tag —
        // mapped to its private-use placeholder — alongside whatever controls the caller passes.
        let dialect = DeepSeek41::new();
        let tags = DeepSeek41::literal_tags(&dialect, &["<\u{ff5c}User\u{ff5c}>".to_string()]);
        let names: Vec<&str> = tags.iter().map(|(name, _)| name.as_str()).collect();
        assert!(names.contains(&enc::DSML_TOKEN));
        assert!(names.contains(&"<\u{ff5c}User\u{ff5c}>"));
        let marker_placeholder = tags.iter().find(|(name, _)| name == enc::DSML_TOKEN).map(|(_, mark)| mark.as_str());
        assert_eq!(marker_placeholder, Some(DSML_MARK));
    }
}