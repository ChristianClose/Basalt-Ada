#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------- the incremental parser

/// The parser's channel: `state` is reasoning, content or the call block (Python's string `state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Reasoning,
    Content,
    Call,
}

/// Where inside a call block the parser is: between | name | args | key | open | value (Python's string `sub`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Sub {
    Between,
    Name,
    Args,
    Key,
    Open,
    Value,
}

/// Python's `Hy4Parser`: incremental parser of the model's text. Text is held back while it may still be the
/// start of a marker, so a tag split across deltas is never read as the answer.
pub struct Hy4Parser {
    /// The dialect's tokens for the suffix (a clone: the parser outlives the dialect that made it).
    pub(super) t: Tags,
    pub(super) state: State,
    pub(super) buf: String,
    pub(super) stream_tools: bool,
    /// Each tool's name → its parameter schemas, so an argument can be decoded per its own type.
    pub(super) props: HashMap<String, Map<String, Value>>,
    /// Inside a call block: between | name | args | key | open | value.
    pub(super) sub: Sub,
    pub(super) call: Option<ToolCall>,
    pub(super) args: Map<String, Value>,
    /// No argument written yet: the next one opens the streamed JSON object without a comma.
    pub(super) first: bool,
    /// The parameter whose value is being read ("" when none is).
    pub(super) key: String,
    /// The current parameter's JSON schema, for decoding its value.
    pub(super) schema: Option<Value>,
    /// Whether the current value is streamed as the text it is (a string value); any other is decoded whole.
    pub(super) text_value: bool,
    /// The raw pieces of the current argument's value, joined then decoded at its close.
    pub(super) raw_parts: Vec<String>,
    /// A call has been seen in this block: a stray `<tool_calls...>` opener is text only before the first.
    pub(super) block_called: bool,
}

impl Hy4Parser {
    /// Python's `Hy4Parser.__init__`. `tools` are bare function objects (the function, not its
    /// `{"type": "function", ...}` wrapper), as the frontend supplies them.
    pub fn new(tags: &Tags, thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let mut props: HashMap<String, Map<String, Value>> = HashMap::new();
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
            t: tags.clone(),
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
            raw_parts: Vec::new(),
            block_called: false,
        }
    }

    /// Python's `raw` property: the raw pieces of the current argument joined.
    pub fn raw(&self) -> String {
        self.raw_parts.concat()
    }

    /// Python's `_args`: one streamed argument piece, only while streaming is on.
    pub(super) fn args_event(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            out.push(Event::with_call(
                EventKind::ToolArgs,
                piece.to_string(),
                self.call.clone(),
            ));
        }
    }

    /// Python's `_end_call`: close the streamed JSON and report the call (with the arguments read so far).
    pub(super) fn end_call(&mut self, out: &mut Vec<Event>) {
        self.args_event(out, "}");
        if let Some(call) = &self.call {
            let final_call = ToolCall {
                name: call.name.clone(),
                arguments: self.args.clone(),
                id: call.id.clone(),
            };
            out.push(Event::with_call(
                EventKind::ToolCall,
                String::new(),
                Some(final_call),
            ));
        }
        self.call = None;
    }

    /// Python's `_reasoning`: advance reasoning; true when the state changed and the buffer is worth re-reading.
    pub(super) fn reasoning_step(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if !self.buf.contains('<') {
            out.push(Event::reasoning(self.buf.clone()));
            self.buf.clear();
            return false;
        }
        let think_end = self.t.think_end.clone();
        let calls = self.t.calls.clone();
        let end = self.buf.find(think_end.as_str()).map(|i| i as i64).unwrap_or(-1);
        let calls_at = self.buf.find(calls.as_str()).map(|i| i as i64).unwrap_or(-1);
        if end >= 0 && (calls_at < 0 || end < calls_at) {
            let end = end as usize;
            if end > 0 {
                out.push(Event::reasoning(self.buf[..end].to_string()));
            }
            self.buf = self.buf[end + think_end.len()..].to_string();
            self.state = State::Content;
            return true;
        }
        if calls_at >= 0 {
            // the thinking ran straight into the calls
            let calls_at = calls_at as usize;
            if calls_at > 0 {
                out.push(Event::reasoning(self.buf[..calls_at].to_string()));
            }
            self.buf = self.buf[calls_at + calls.len()..].to_string();
            self.state = State::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let holds = [think_end.as_str(), calls.as_str()];
        let keep = hold_back(&self.buf, &holds);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event::reasoning(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python's `_content`: advance the answer; true when the state changed and the buffer is worth re-reading.
    pub(super) fn content_step(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if !self.buf.contains('<') {
            out.push(Event::content(self.buf.clone()));
            self.buf.clear();
            return false;
        }
        let calls = self.t.calls.clone();
        let calls_at = self.buf.find(calls.as_str()).map(|i| i as i64).unwrap_or(-1);
        if calls_at >= 0 {
            let calls_at = calls_at as usize;
            if calls_at > 0 {
                out.push(Event::content(self.buf[..calls_at].to_string()));
            }
            self.buf = self.buf[calls_at + calls.len()..].to_string();
            self.state = State::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let holds = [calls.as_str()];
        let keep = hold_back(&self.buf, &holds);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event::content(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python's `_call`: advance inside the call block; true when more may follow in the buffer.
    pub(super) fn call_step(&mut self, out: &mut Vec<Event>) -> bool {
        match self.sub {
            Sub::Value => self.call_value_step(out),
            Sub::Between => self.call_between_step(out),
            Sub::Name => self.call_name_step(out),
            Sub::Args => self.call_args_step(out),
            Sub::Key => self.call_key_step(out),
            Sub::Open => self.call_open_step(out),
        }
    }

    /// Python's `_call`, the `sub == "value"` branch: read one argument's value.
    pub(super) fn call_value_step(&mut self, out: &mut Vec<Event>) -> bool {
        if !self.buf.contains('<') {
            if !self.buf.is_empty() {
                self.raw_parts.push(self.buf.clone());
                if self.text_value && self.stream_tools {
                    out.push(Event::with_call(
                        EventKind::ToolArgs,
                        encode_str_inner(&self.buf),
                        self.call.clone(),
                    ));
                }
                self.buf.clear();
            }
            return false;
        }
        let value_end = self.t.value_end.clone();
        if let Some(end) = self.buf.find(value_end.as_str()) {
            let end = end as usize;
            let text = &self.buf[..end];
            if !text.is_empty() {
                self.raw_parts.push(text.to_string());
            }
            let raw = self.raw_parts.concat();
            self.raw_parts = Vec::new();
            let decoded = decode_param(&raw, self.schema.as_ref());
            self.args.insert(self.key.clone(), decoded.clone());
            if self.stream_tools {
                if self.text_value {
                    self.args_event(out, &(encode_str_inner(text) + "\""));
                } else {
                    self.args_event(out, &py_json_dump(&decoded));
                }
            }
            self.buf = self.buf[end + value_end.len()..].to_string();
            self.sub = Sub::Args;
            return true;
        }
        let holds = [value_end.as_str()];
        let keep = hold_back(&self.buf, &holds);
        let cut = self.buf.len() - keep;
        if cut > 0 {
            let text = self.buf[..cut].to_string();
            self.buf = self.buf[cut..].to_string();
            self.raw_parts.push(text.clone());
            if self.text_value && self.stream_tools {
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    encode_str_inner(&text),
                    self.call.clone(),
                ));
            }
        }
        false
    }

    /// Python's `_call`, the `sub == "between"` branch: the close of the block, a new call, or stray text.
    pub(super) fn call_between_step(&mut self, out: &mut Vec<Event>) -> bool {
        let calls_end = self.t.calls_end.clone();
        let call = self.t.call.clone();
        let calls = self.t.calls.clone();
        let s = self.buf.trim_start();
        if let Some(rest) = s.strip_prefix(calls_end.as_str()) {
            self.buf = rest.to_string();
            self.state = State::Content;
            return true;
        }
        if let Some(rest) = s.strip_prefix(call.as_str()) {
            self.buf = rest.to_string();
            self.sub = Sub::Name;
            return true;
        }
        if !s.is_empty() && !(calls_end.starts_with(s) || call.starts_with(s)) {
            if !self.block_called {
                // not a call block: the opener is text
                out.push(Event::content(calls));
            } else {
                self.buf = s.to_string();
            }
            self.state = State::Content;
            self.sub = Sub::Between;
            return true;
        }
        false
    }

    /// Python's `_call`, the `sub == "name"` branch: the name ends at the first argument or at the call's close.
    pub(super) fn call_name_step(&mut self, out: &mut Vec<Event>) -> bool {
        let key = self.t.key.clone();
        let call_end = self.t.call_end.clone();
        let calls_end = self.t.calls_end.clone();
        let call = self.t.call.clone();
        let mut marks: Vec<(usize, String)> = Vec::new();
        for tag in [&key, &call_end, &calls_end, &call] {
            if let Some(i) = self.buf.find(tag.as_str()) {
                marks.push((i, tag.clone()));
            }
        }
        if marks.is_empty() {
            return false;
        }
        marks.sort();
        let (end, tag) = marks.remove(0);
        if tag == calls_end {
            // the block closed before any valid call header: recover to content
            self.buf = self.buf[end + calls_end.len()..].to_string();
            self.state = State::Content;
            self.sub = Sub::Between;
            return true;
        }
        if tag == call {
            // a new call opened before this one ended: skip the broken name
            self.buf = self.buf[end + call.len()..].to_string();
            return true;
        }
        let name = self.buf[..end].trim().to_string();
        self.call = Some(ToolCall::new(name, Map::new()));
        self.args = Map::new();
        self.first = true;
        self.sub = Sub::Args;
        self.block_called = true;
        self.buf = self.buf[end..].to_string();
        if self.stream_tools {
            out.push(Event::with_call(
                EventKind::ToolStart,
                String::new(),
                self.call.clone(),
            ));
        }
        self.args_event(out, "{");
        true
    }

    /// Python's `_call`, the `sub == "args"` branch: a call's close, the next argument, or malformed text.
    pub(super) fn call_args_step(&mut self, out: &mut Vec<Event>) -> bool {
        let call_end = self.t.call_end.clone();
        let key = self.t.key.clone();
        let calls_end = self.t.calls_end.clone();
        let call = self.t.call.clone();
        let s = self.buf.trim_start();
        if let Some(rest) = s.strip_prefix(call_end.as_str()) {
            self.buf = rest.to_string();
            self.sub = Sub::Between;
            self.end_call(out);
            return true;
        }
        if let Some(rest) = s.strip_prefix(key.as_str()) {
            self.buf = rest.to_string();
            self.sub = Sub::Key;
            self.key = String::new();
            return true;
        }
        if s.is_empty() || call_end.starts_with(s) || key.starts_with(s) {
            return false; // a tag is still arriving
        }
        // a malformed tag or unexpected text inside a call: close the streamed JSON (no tool_call) and recover
        self.args_event(out, "}");
        self.call = None;
        if s.starts_with(calls_end.as_str())
            || calls_end.starts_with(s)
            || s.starts_with(call.as_str())
            || call.starts_with(s)
        {
            self.buf = s.to_string();
            self.sub = Sub::Between;
            return true;
        }
        self.state = State::Content;
        self.sub = Sub::Between;
        true
    }

    /// Python's `_call`, the `sub == "key"` branch: the key's close, or a recovery.
    pub(super) fn call_key_step(&mut self, out: &mut Vec<Event>) -> bool {
        let key_end = self.t.key_end.clone();
        let call_end = self.t.call_end.clone();
        let calls_end = self.t.calls_end.clone();
        let mut marks: Vec<(usize, String)> = Vec::new();
        for tag in [&key_end, &call_end, &calls_end] {
            if let Some(i) = self.buf.find(tag.as_str()) {
                marks.push((i, tag.clone()));
            }
        }
        if marks.is_empty() {
            return false;
        }
        marks.sort();
        let (end, tag) = marks.remove(0);
        if tag == key_end {
            self.key = self.buf[..end].to_string();
            self.buf = self.buf[end + key_end.len()..].to_string();
            self.sub = Sub::Open;
            return true;
        }
        self.args_event(out, "}");
        self.call = None;
        if tag == calls_end {
            self.buf = self.buf[end + calls_end.len()..].to_string();
            self.state = State::Content;
            self.sub = Sub::Between;
        } else {
            self.buf = self.buf[end + call_end.len()..].to_string();
            self.sub = Sub::Between;
        }
        true
    }

    /// Python's `_call`, the `open` branch: the value's opening follows the key.
    pub(super) fn call_open_step(&mut self, out: &mut Vec<Event>) -> bool {
        let value = self.t.value.clone();
        let s = self.buf.trim_start();
        if let Some(rest) = s.strip_prefix(value.as_str()) {
            self.buf = rest.to_string();
            self.sub = Sub::Value;
            self.raw_parts = Vec::new();
            let schema = match self.call.as_ref() {
                Some(c) => {
                    let key = self.key.clone();
                    self.props
                        .get(&c.name)
                        .and_then(|props| props.get(&key))
                        .cloned()
                }
                None => None,
            };
            self.schema = schema.clone();
            let (text, null) = text_kinds(schema.as_ref());
            self.text_value = text && !null;
            if self.stream_tools {
                let prefix = if self.first { "" } else { "," };
                let encoded_key = py_json_dump(&Value::String(self.key.clone()));
                self.args_event(out, &format!("{prefix}{encoded_key}:"));
            }
            self.first = false;
            if self.text_value {
                self.args_event(out, "\"");
            }
            true
        } else if !s.is_empty() && !value.starts_with(s) {
            // a key with no value: skip it
            self.buf = s.to_string();
            self.sub = Sub::Args;
            true
        } else {
            false
        }
    }

    /// Python's `feed`: one delta of the model's text, as the events it completes.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        if self.buf.is_empty() && !delta.is_empty() && !delta.contains('<') {
            if self.state == State::Call {
                if self.sub == Sub::Value {
                    self.raw_parts.push(delta.to_string());
                    if self.text_value && self.stream_tools {
                        return vec![Event::with_call(
                            EventKind::ToolArgs,
                            encode_str_inner(delta),
                            self.call.clone(),
                        )];
                    }
                    return Vec::new();
                }
                // a call block in any other sub-state: the text goes through the buffer and the call machine
            } else {
                let event = match self.state {
                    State::Content => Event::content(delta.to_string()),
                    _ => Event::reasoning(delta.to_string()),
                };
                return vec![event];
            }
        }
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                State::Reasoning => self.reasoning_step(&mut out),
                State::Content => self.content_step(&mut out),
                State::Call => self.call_step(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// Python's `finish`: end of generation, flush what is held. A call cut off mid-way is closed without a
    /// "tool_call"; text that was only the start of a marker is text.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.state == State::Call {
            if self.call.is_some() {
                if self.sub == Sub::Value {
                    if !self.buf.is_empty() {
                        self.raw_parts.push(self.buf.clone());
                    }
                    if self.stream_tools {
                        if self.text_value {
                            self.args_event(&mut out, &(encode_str_inner(&self.buf) + "\""));
                        } else {
                            let raw = self.raw_parts.concat();
                            let decoded = decode_param(&raw, self.schema.as_ref());
                            self.args_event(&mut out, &py_json_dump(&decoded));
                        }
                    }
                    self.raw_parts = Vec::new();
                }
                self.args_event(&mut out, "}");
                self.call = None;
            } else if !self.block_called {
                let calls = self.t.calls.clone();
                let call = self.t.call.clone();
                let prefix = if self.sub == Sub::Name {
                    format!("{calls}{call}")
                } else {
                    calls
                };
                out.push(Event::content(format!("{prefix}{}", self.buf)));
            }
        } else if !self.buf.is_empty() {
            let kind = if self.state == State::Reasoning {
                EventKind::Reasoning
            } else {
                EventKind::Content
            };
            out.push(Event {
                kind,
                text: self.buf.clone(),
                call: None,
            });
        }
        self.buf.clear();
        out
    }
}
