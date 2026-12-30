//! The GLM-5.3-Flash dialect — a port of `serve/models/glm5next.py`.
//!
//! Two pieces, both faithful to the Python module:
//!
//! * [`GlmParser`] — the model's own incremental text parser. It is NOT an [`OutputParser`]
//!   subclass (Python's `GlmParser` subclasses nothing): it is a standalone state machine over
//!   `reasoning` / `content` / `call` that holds back any text that may still be the start of a
//!   marker, so a tag split across two deltas is never read as the answer. It emits the same
//!   [`Event`] / [`ToolCall`] vocabulary as the base parser (reasoning, content, tool_start,
//!   tool_args, tool_call), decoding each argument per its JSON schema via
//!   [`crate::tool_calls::decode_param`].
//! * [`Glm5Next`] — the [`Dialect`]. Unlike `Qwen4`, which composes `Qwen`, `Glm5Next` implements
//!   the trait directly (Python's `Glm5Next(Dialect)`), overriding only what differs from the base
//!   class: its stop texts, thinking close, image/video tokens, capability flags, effort vocabulary
//!   (`low`/`high` plus a numbered budget), `preserve_reasoning` → `clear_thinking`, its `video_text`
//!   and its tight `forced_opening`.
//!
//! Python's `Glm5Next.template` returns the plain `frontend.ChatTemplate` (no tool wrapping, unlike
//! Qwen's `_Renderer`), and `Glm5Next.parser` returns a [`GlmParser`]; both are inherent methods here
//! because the [`Dialect`] trait does not carry `template`/`parser` yet (they land with the service
//! layer, which needs one common type per family).
//!
//! Staged module: [`Glm5Next`] and [`crate::dialect::dialect_for`] are ahead of their consumer — the
//! service layer (p4-router-service) picks a dialect and renders/parses through it — so the
//! dead-code warnings they would raise are owned by that task.

// TODO(p4-router-service): the service holds the dialect `dialect_for` selects and drives its parser.
#![allow(dead_code)]

use std::collections::HashMap;

use serde_json::{Map, Value};

use crate::chat_template::{ChatTemplate, TemplateRequestError};
use crate::dialect::{Caps, Dialect};
use crate::qwen4::{is_truthy, py_json_dump, py_repr};
use crate::output_parser::{Parser, ReplyParserState};
use crate::tool_calls::{decode_param, hold_back, tool_properties, Event, EventKind, ToolCall};

// ---------------------------------------------------------------- the marker spellings
//
// Every marker is a single token of the release's vocabulary; the spellings live here, once.

pub const CALL: &str = "<tool_call>";
pub const CALL_END: &str = "</tool_call>";
pub const KEY: &str = "<arg_key>";
pub const KEY_END: &str = "</arg_key>";
pub const VALUE: &str = "<arg_value>";
pub const VALUE_END: &str = "</arg_value>";
pub const THINK: &str = "<think>";
pub const THINK_END: &str = "</think>";
/// The template wraps a tool result in these; the parser needs no state for them, the prompt tests
/// assert the pair around a result.
pub const RESPONSE: &str = "<tool_response>";
pub const RESPONSE_END: &str = "</tool_response>";

/// The reply's end token and the two role tokens that open the next turn (the three eos ids of
/// generation_config.json: 154820, 154827, 154829).
const END_OF_TEXT: &str = "<|endoftext|>";
const USER_TURN: &str = "<|user|>";
const OBSERVATION_TURN: &str = "<|observation|>";

/// The image pad the template's `emit_image()` writes, between its own pair, and the pair's opener.
const IMAGE_PAD: &str = "<|image|>";
const IMAGE_START: &str = "<|begin_of_image|>";
/// The video pad and the whole marker the template's `emit_video()` writes.
const VIDEO_PAD: &str = "<|video|>";
const VIDEO_MARKER: &str = "<|begin_of_video|><|video|><|end_of_video|>";

/// What a held tail is tested against: the parser's own markers, and the reply's end token and the
/// two role tokens the server stops on (Python's `HOLD`).
const HOLD: &[&str] = &[
    CALL,
    CALL_END,
    KEY,
    KEY_END,
    VALUE,
    VALUE_END,
    THINK,
    THINK_END,
    END_OF_TEXT,
    USER_TURN,
    OBSERVATION_TURN,
];
/// A held tail is only ever tested against the call's own end (Python's `_CALL_END_HOLD`).
const CALL_END_HOLD: &[&str] = &[CALL_END];
/// A held argument value is only ever tested against its own end (Python's `_VALUE_HOLD`).
const VALUE_HOLD: &[&str] = &[VALUE_END];

/// The numbered reasoning budget at or below which the effort is `low` (Python's `level <= 2048`).
const EFFORT_LOW_BUDGET: i64 = 2048;

// ---------------------------------------------------------------- the parser

/// The parser's position: inside a reasoning block, inside the answer, or inside a tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    Call,
}

/// Incremental parser of the model's text. Text is held back while it may still be the start of a
/// marker, so a tag split across deltas is never read as the answer. Python's `GlmParser`.
pub struct GlmParser {
    state: State,
    buf: String,
    stream_tools: bool,
    /// Each tool's name → its parameter schemas, so an argument can be decoded per its own type.
    props: HashMap<String, Map<String, Value>>,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    /// The parameter whose value is being read ("" when none is).
    key: String,
    /// The current parameter's JSON schema, for decoding its value.
    schema: Option<Value>,
    /// The raw pieces of the current argument's value, joined then decoded at its close.
    raw_parts: Vec<String>,
    /// No argument written yet: the next one opens the streamed JSON object with `{`.
    first: bool,
    /// Nothing of the answer written yet: its leading newlines are the format's, not text.
    lead: bool,
    /// A call has been seen this turn.
    #[allow(dead_code)]
    calls_seen: bool,
}

impl GlmParser {
    /// Python's `GlmParser.__init__`. `tools` are bare function objects (the function, not its
    /// `{"type": "function", ...}` wrapper), as the frontend supplies them.
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let mut props = HashMap::new();
        if let Some(tools) = tools {
            for tool in tools {
                let name = tool
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                props.insert(name, tool_properties(Some(tool)));
            }
        }
        Self {
            state: if thinking { State::Reasoning } else { State::Content },
            buf: String::new(),
            stream_tools,
            props,
            call: None,
            args: Map::new(),
            key: String::new(),
            schema: None,
            raw_parts: Vec::new(),
            first: true,
            lead: true,
            calls_seen: false,
        }
    }

    /// Python's `raw` property: the raw pieces of the current argument joined.
    pub fn raw(&self) -> String {
        self.raw_parts.concat()
    }

    // -- outside a call ------------------------------------------------------------

    /// Python's `_text`: report `buf[:upto]` as `kind`, consuming it.
    fn text_event(&mut self, out: &mut Vec<Event>, kind: EventKind, upto: usize) {
        if upto > 0 {
            let text = self.buf[..upto].to_string();
            out.push(Event { kind, text, call: None });
            self.buf.drain(..upto);
        }
    }

    /// Python's `_emit`: report `buf[:upto]` as the current state's text. Once the answer has begun
    /// (`content`), its leading-newline hold is released.
    fn emit(&mut self, out: &mut Vec<Event>, upto: usize) {
        if upto > 0 && self.state == State::Content {
            self.lead = false;
        }
        // `_emit` is only reached while reasoning or content: `finish` resets a call to content
        // before emitting, and the two step methods emit only in those states.
        let kind = if self.state == State::Content {
            EventKind::Content
        } else {
            EventKind::Reasoning
        };
        self.text_event(out, kind, upto);
    }

    /// Python's `_start`: the client gets the call's index before its argument pieces stream into it.
    fn start_call(&mut self, out: &mut Vec<Event>) {
        if self.stream_tools {
            out.push(Event::with_call(EventKind::ToolStart, String::new(), self.call.clone()));
        }
    }

    /// Python's `_frag`: one argument as a piece of the JSON object the client is streamed; the
    /// pieces of a call join into it.
    fn frag(&mut self, out: &mut Vec<Event>, name: &str, value: &Value) {
        if !self.stream_tools {
            return;
        }
        let encoded_name = py_json_dump(&Value::String(name.to_string()));
        let encoded_value = py_json_dump(value);
        let prefix = if self.first { "{" } else { ", " };
        let text = format!("{prefix}{encoded_name}: {encoded_value}");
        out.push(Event::with_call(EventKind::ToolArgs, text, self.call.clone()));
        self.first = false;
    }

    /// Python's `_commit`: close the current argument — a string stays as written, anything else the
    /// schema's type reads it as.
    fn commit(&mut self, out: &mut Vec<Event>) {
        let raw = self.raw_parts.concat();
        let text = raw.trim_matches('\n').to_string();
        let value = match &self.schema {
            Some(schema) if schema.as_object().map_or(false, |m| !m.is_empty()) => {
                decode_param(&text, Some(schema))
            }
            _ => Value::String(text),
        };
        let key = self.key.clone();
        self.args.insert(key.clone(), value.clone());
        self.frag(out, &key, &value);
        self.key = String::new();
        self.schema = None;
        self.raw_parts = Vec::new();
    }

    /// Python's `_end_call`: close the current argument and report the call.
    fn end_call(&mut self, out: &mut Vec<Event>) {
        if let Some(call) = self.call.clone() {
            if self.stream_tools {
                let text = if self.first { "{}" } else { "}" }.to_string();
                out.push(Event::with_call(EventKind::ToolArgs, text, Some(call.clone())));
            }
            let final_call = ToolCall {
                name: call.name.clone(),
                arguments: self.args.clone(),
                id: call.id.clone(),
            };
            out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(final_call)));
        }
        self.call = None;
        self.args = Map::new();
        self.first = true;
    }

    /// Python's `_drop_open`: a model that writes the `<think>` the prompt already opened itself —
    /// that opener is not reasoning text.
    fn drop_open(&mut self) {
        if self.buf.starts_with(THINK) {
            self.buf.drain(..THINK.len());
        }
    }

    /// Python's `_reasoning`: advance the reasoning state; true when the state changed and the buffer
    /// is worth looking at again.
    fn reasoning_step(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if !self.buf.contains('<') {
            out.push(Event::reasoning(std::mem::take(&mut self.buf)));
            return false;
        }
        self.drop_open();
        if let Some(end) = self.buf.find(THINK_END) {
            self.emit(out, end);
            self.buf.drain(..THINK_END.len());
            self.state = State::Content;
            return true;
        }
        let keep = hold_back(&self.buf, HOLD);
        let cut = self.buf.len() - keep;
        self.emit(out, cut);
        false
    }

    /// Python's `_content`: advance the answer state; true when a `<think>` or a call was found.
    fn content_step(&mut self, out: &mut Vec<Event>) -> bool {
        if self.lead {
            // the newlines the template puts after the thinking are not text
            let head = self.buf.trim_start_matches('\n').to_string();
            self.buf = head;
        }
        if self.buf.is_empty() {
            return false;
        }
        if !self.buf.contains('<') {
            if !self.buf.ends_with('\n') {
                self.lead = false;
                out.push(Event::content(std::mem::take(&mut self.buf)));
                return false;
            }
            // a run of newlines at the end: emit what precedes them, keep the rest for context
            let upto = self.buf.trim_end_matches('\n').len();
            if upto > 0 {
                self.lead = false;
                let text = self.buf[..upto].to_string();
                out.push(Event::content(text));
                self.buf.drain(..upto);
            }
            return false;
        }
        let call_at = self.buf.find(CALL);
        let think_at = self.buf.find(THINK);
        if let Some(think) = think_at {
            if call_at.is_none_or(|call| think < call) {
                self.emit(out, think);
                self.buf.drain(..THINK.len());
                self.state = State::Reasoning;
                return true;
            }
        }
        if let Some(call) = call_at {
            // the newline ahead of a call is the format's, not text
            let head = self.buf[..call].trim_end_matches('\n').to_string();
            if !head.is_empty() {
                self.lead = false;
            }
            out.push(Event::content(head));
            self.buf.drain(..call + CALL.len());
            self.state = State::Call;
            self.calls_seen = true;
            return true;
        }
        // a run of newlines at the end may be the one the format puts ahead of a call: it waits
        let keep = hold_back(&self.buf, HOLD);
        let upto = self.buf[..self.buf.len() - keep].trim_end_matches('\n').len();
        self.emit(out, upto);
        false
    }

    /// Python's `_call`: advance inside a call — the name, then each parameter between its own pair
    /// of markers, then the call's own end. True when the buffer moved on.
    fn call_step(&mut self, out: &mut Vec<Event>) -> bool {
        // the argument's value, up to its own end marker
        if !self.key.is_empty() {
            if !self.buf.contains('<') {
                if !self.buf.is_empty() {
                    self.raw_parts.push(std::mem::take(&mut self.buf));
                }
                return false;
            }
            return match self.buf.find(VALUE_END) {
                None => {
                    let keep = hold_back(&self.buf, VALUE_HOLD);
                    let cut = self.buf.len() - keep;
                    if cut > 0 {
                        let part = self.buf[..cut].to_string();
                        self.raw_parts.push(part);
                        self.buf.drain(..cut);
                    }
                    false
                }
                Some(end) => {
                    if end > 0 {
                        let part = self.buf[..end].to_string();
                        self.raw_parts.push(part);
                    }
                    self.buf.drain(..end + VALUE_END.len());
                    self.commit(out);
                    true
                }
            };
        }

        let key_at = self.buf.find(KEY);
        let call_end_at = self.buf.find(CALL_END);
        // the tail may still grow into this call's end: not decided yet
        if call_end_at.is_none() {
            if let Some(key) = key_at {
                let keep = hold_back(&self.buf, CALL_END_HOLD);
                if key >= self.buf.len() - keep {
                    return false;
                }
            }
        }

        if self.call.is_none() {
            if key_at.is_none() && call_end_at.is_none() {
                return false;
            }
            // the call's end wins when it is there and no parameter opener precedes it
            let call_wins = match (call_end_at, key_at) {
                (Some(end), Some(key)) => end < key,
                (Some(_), None) => true,
                (None, _) => false,
            };
            if call_wins {
                // a call that takes no arguments
                let end = call_end_at.expect("the call's end is there");
                let name = self.buf[..end].trim().to_string();
                self.call = Some(ToolCall::new(name, Map::new()));
                self.buf.drain(..end + CALL_END.len());
                self.start_call(out);
                self.end_call(out);
                self.state = State::Content;
                return true;
            }
            // the function name, up to the first parameter; the parameter's opener stays for the
            // step that reads it
            let key = key_at.expect("a parameter opener or the call's end is there");
            let name = self.buf[..key].trim().to_string();
            self.call = Some(ToolCall::new(name, Map::new()));
            self.start_call(out);
            self.buf.drain(..key);
            return true;
        }

        // the next parameter, or the end of the call
        let call_wins = match (call_end_at, key_at) {
            (Some(end), Some(key)) => end < key,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if call_wins {
            let end = call_end_at.expect("the call's end is there");
            self.buf.drain(..end + CALL_END.len());
            self.end_call(out);
            self.state = State::Content;
            return true;
        }
        let key = match key_at {
            Some(key) => key,
            // nothing of the next parameter has arrived to choose from
            None => return false,
        };
        // the name's close, then the value's opener: from the name's end marker, so a split marker
        // is not passed by
        let name_close = match self.buf[key + KEY.len()..].find(KEY_END) {
            Some(at) => key + KEY.len() + at,
            None => return false,
        };
        let name = self.buf[key + KEY.len()..name_close].trim().to_string();
        let value_open = match self.buf[name_close..].find(VALUE) {
            Some(at) => name_close + at,
            // the value has not opened yet: the name stays unread as well
            None => return false,
        };
        self.key = name;
        let call_name = self
            .call
            .as_ref()
            .map(|call| call.name.clone())
            .unwrap_or_default();
        self.schema = self
            .props
            .get(&call_name)
            .and_then(|props| props.get(&self.key))
            .cloned();
        self.buf.drain(..value_open + VALUE.len());
        true
    }

    // -- interface -----------------------------------------------------------------

    /// Python's `feed`: one delta of the model's text, as the events it completes.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        // a fast path for text that cannot start or continue a marker
        if self.buf.is_empty() && !delta.is_empty() && !delta.contains('<') {
            match self.state {
                State::Call => {
                    if !self.key.is_empty() {
                        self.raw_parts.push(delta.to_string());
                        return Vec::new();
                    }
                }
                State::Reasoning => {
                    return vec![Event::reasoning(delta.to_string())];
                }
                State::Content => {
                    if !self.lead && !delta.ends_with('\n') {
                        return vec![Event::content(delta.to_string())];
                    }
                }
            }
        }
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let moved = match self.state {
                State::Reasoning => self.reasoning_step(&mut out),
                State::Content => self.content_step(&mut out),
                State::Call => self.call_step(&mut out),
            };
            if !moved {
                return out;
            }
        }
    }

    /// Python's `finish`: end of generation, flush what is held. A call cut off mid-way is dropped
    /// rather than reported, so an incomplete argument never reaches the client as a call.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        while self.state == State::Call && self.call_step(&mut out) {}
        if self.state == State::Call {
            if self.stream_tools {
                if let Some(call) = &self.call {
                    if !self.first {
                        out.push(Event::with_call(
                            EventKind::ToolArgs,
                            "}".to_string(),
                            Some(call.clone()),
                        ));
                    }
                }
            }
            self.call = None;
            self.args = Map::new();
            self.key = String::new();
            self.schema = None;
            self.raw_parts = Vec::new();
            self.first = true;
            self.buf = String::new();
            self.state = State::Content;
        }
        if !self.buf.is_empty() {
            let len = self.buf.len();
            self.emit(&mut out, len);
        }
        out
    }
}

// ---------------------------------------------------------------- the dialect

/// Python's `Glm5Next`: the GLM-5.3-Flash dialect. Implements [`Dialect`] directly (it composes
/// nothing); every method below is the override the Python class makes, the rest are the base's.
#[derive(Default)]
pub struct Glm5Next;

impl Glm5Next {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Glm5Next.template`: the plain chat-template renderer — no tool wrapping, unlike
    /// Qwen's `_Renderer`.
    pub fn template(&self, source: &str) -> Result<ChatTemplate, TemplateRequestError> {
        ChatTemplate::new(source)
    }

    /// Python's `Glm5Next.parser`: the model's own incremental parser.
    pub fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> GlmParser {
        GlmParser::new(thinking, tools, stream_tools)
    }
}

impl Dialect for Glm5Next {
    /// Python's `Glm5Next.parser`: the GLM reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(GlmParser::new(thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "glm5next"
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        // generation_config.json's eos ids: the end of a reply and the two role tokens that open
        // the next turn when the model stops speaking
        &[END_OF_TEXT, USER_TURN, OBSERVATION_TURN]
    }

    fn reasoning_close(&self) -> &'static str {
        // closes a <think> the model left open
        THINK_END
    }

    fn call_newlines(&self) -> usize {
        // one newline between the answer and the first call, none inside
        1
    }

    fn image_pad(&self) -> &'static str {
        IMAGE_PAD
    }

    fn image_start(&self) -> &'static str {
        IMAGE_START
    }

    fn video_pad(&self) -> &'static str {
        VIDEO_PAD
    }

    fn video_marker(&self) -> &'static str {
        VIDEO_MARKER
    }

    fn caps(&self) -> Caps {
        // chat_template.jinja: tools and several calls per turn, a leading system turn, and a
        // `reasoning_effort` of only `low` and `high`. Its `clear_thinking` switches the thinking of
        // turns before the last user one; there is no thinking switch.
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: true,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as this template names it: it knows only `low` and `high`, `max` is
        // its own default, and a numbered budget splits the way the frontend's automatic effort does.
        // Python's `isinstance(level, int)` admits a bool too (isinstance(True, int)).
        let as_int: Option<i64> = match level.as_bool() {
            Some(b) => Some(b as i64),
            None => level.as_i64().or_else(|| level.as_u64().map(|u| u as i64)),
        };
        if let Some(budget) = as_int {
            return Ok(Value::String(if budget <= EFFORT_LOW_BUDGET {
                "low".to_string()
            } else {
                "high".to_string()
            }));
        }
        let mapped = match level.as_str() {
            Some("minimal") | Some("low") => "low",
            Some("medium") | Some("high") => "high",
            Some("max") => "max",
            _ => {
                return Err(format!(
                    "unknown reasoning effort {}",
                    py_repr(level)
                ))
            }
        };
        Ok(Value::String(mapped.to_string()))
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        // `preserve_reasoning` (keep earlier turns' thinking) is this template's `clear_thinking`,
        // inverted; the renamed key is appended last, as Python's `out.pop` + re-insert does.
        if !kwargs.contains_key("preserve_reasoning") {
            return kwargs.clone();
        }
        let mut out = kwargs.clone();
        if let Some(value) = out.shift_remove("preserve_reasoning") {
            out.insert(
                "clear_thinking".to_string(),
                Value::Bool(!is_truthy(&value)),
            );
        }
        out
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        crate::dialect::literal_tags(controls)
    }

    fn video_text(&self, times: &[f64], _rows: usize) -> String {
        // the template's emit_video() writes one group's marker; each group keeps its own time
        // ahead of it (the row count is this model's own, not the marker's)
        let marker = self.video_marker();
        times
            .iter()
            .map(|t| format!("<{t:.1} seconds>{marker}"))
            .collect()
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        // The template's own form, tight: the engine replays its tool grammar over these tokens
        // before the model is asked, and that grammar is built from the adapter's ToolForm, which
        // puts nothing between the opening, the name and the first <arg_key>.
        match name {
            Some(name) if !name.is_empty() => format!("{CALL}{name}{KEY}"),
            _ => CALL.to_string(),
        }
    }
}

// ---------------------------------------------------------------- tests

/// Python's `GlmParser` keeps its state as the strings "reasoning" / "content" / "call"; the Rust
/// parser uses a `State` enum, so this maps it back to those exact names (what `run` compares
/// against).
impl ReplyParserState for GlmParser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
}

impl Parser for GlmParser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // Inherent methods shadow trait methods of the same name, so this is the inherent `feed`.
        self.feed(delta)
    }
    fn finish(&mut self, _capped: bool) -> Vec<Event> {
        // GlmParser's `finish` takes no `capped` flag (Python's `finish()`); the trait's `capped`
        // is ignored, mirroring that the standalone parser has no capped finish.
        self.finish()
    }
    fn buf(&self) -> &str {
        &self.buf
    }
    fn is_base(&self) -> bool {
        // Python: `isinstance(GlmParser(...), OutputParser)` — it is a standalone parser.
        false
    }
}

#[cfg(test)]
#[path = "../test/test_glm5next.rs"]
mod tests;
