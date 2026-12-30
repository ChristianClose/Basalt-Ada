#[allow(unused_imports)]
use super::*;

/// The reply's messages (Python's `GlimmerParser`). Fed the Detokenizer's marks for the framing tokens
/// ([`FRAMING`]); the same characters written as ordinary text are text, so a message that quotes a marker keeps it.
pub struct GlimmerParser {
    pub(super) state: State,
    pub(super) buf: String,
    pub(super) stream_tools: bool,
    pub(super) tools: Map<String, Value>,
    pub(super) recipient: String,
    /// A JSON format: the answer is the value alone, so an update is not part of it.
    pub(super) json_answer: bool,
    pub(super) prev_word: bool,
    /// The initial prompt already ends in `<|start|>assistant`.
    pub(super) header_prefix: String,
    // the in-flight call's sub-state (Python's `_reset_call`)
    pub(super) sub: Sub,
    pub(super) call: Option<ToolCall>,
    pub(super) args: Map<String, Value>,
    pub(super) first: bool,
    pub(super) key: String,
    pub(super) schema: Option<Value>,
    pub(super) text_value: bool,
    pub(super) raw: String,
    pub(super) block_called: bool,
    pub(super) after_calls: bool,
    pub(super) started: bool,
}

impl crate::output_parser::ReplyParserState for GlimmerParser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Header => "header",
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
    fn message_prefix(&self) -> Option<String> {
        Some(self.message_prefix())
    }
}

impl crate::output_parser::Parser for GlimmerParser {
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

impl GlimmerParser {
    /// Python's `GlimmerParser.__init__`. `tools` is the OpenAI tool list (each with a `name`).
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let _ = thinking; // the parser's thinking flag does not change its behaviour here (Python keeps it unused)
        let mut map: Map<String, Value> = Map::new();
        if let Some(tools) = tools {
            for t in tools {
                if let Some(name) = t.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    map.insert(name.to_string(), t.clone());
                }
            }
        }
        let mut parser = Self {
            state: State::Header,
            buf: String::new(),
            stream_tools,
            tools: map,
            recipient: String::new(),
            json_answer: false,
            prev_word: false,
            header_prefix: String::new(),
            sub: Sub::Between,
            call: None,
            args: Map::new(),
            first: true,
            key: String::new(),
            schema: None,
            text_value: false,
            raw: String::new(),
            block_called: false,
            after_calls: false,
            started: false,
        };
        parser.recipient = String::new();
        parser
    }

    /// Python's `message_prefix`: finish a truncated header before inserting the required tool recipient.
    pub fn message_prefix(&self) -> String {
        if self.buf.is_empty() {
            return self.header_prefix.clone();
        }
        if ROLE.starts_with(&self.buf) {
            return ROLE[self.buf.len()..].to_string();
        }
        // A recipient was already started. Close its empty message and open a fresh one for the call.
        format!("{MESSAGE}{EOM}{START}{ROLE}")
    }

    pub(super) fn reset_call(&mut self) {
        self.sub = Sub::Between;
        self.call = None;
        self.args = Map::new();
        self.first = true;
        self.key = String::new();
        self.schema = None;
        self.text_value = false;
        self.raw = String::new();
        self.block_called = false;
        self.after_calls = false;
        self.started = false;
    }

    /// Python's `_args`: stream one argument piece (only with `stream_tools`).
    pub(super) fn args_event(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            if let Some(call) = &self.call {
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    piece.to_string(),
                    Some(call.clone()),
                ));
            }
        }
    }

    /// Python's `_emit_call_end`.
    pub(super) fn emit_call_end(&mut self, out: &mut Vec<Event>) {
        let Some(call) = self.call.clone() else { return };
        if !self.started {
            out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
            self.args_event(out, "{");
        }
        self.args_event(out, "}");
        // The completed call keeps the id the in-flight call was given.
        let done = ToolCall {
            name: call.name.clone(),
            arguments: self.args.clone(),
            id: call.id.clone(),
        };
        out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(done)));
        self.call = None;
        self.sub = Sub::Between;
        self.raw = String::new();
        self.started = false;
    }

    /// Python's `_close_cut`.
    pub(super) fn close_cut(&mut self, out: &mut Vec<Event>, tail: &str) {
        if self.call.is_none() {
            return;
        }
        if !self.started {
            self.call = None;
            self.sub = Sub::Between;
            self.raw = String::new();
            return;
        }
        if self.sub == Sub::Value {
            self.raw.push_str(tail);
            if self.text_value {
                let piece = format!("{}\"", escaped_inner(tail));
                self.args_event(out, &piece);
            } else {
                let value = decode_param(&self.raw, self.schema.as_ref());
                self.args.insert(self.key.clone(), value.clone());
                self.args_event(out, &json_compact(&value));
            }
        }
        self.args_event(out, "}");
        self.call = None;
        self.sub = Sub::Between;
        self.raw = String::new();
    }

    /// Python's `_end`: where the current message ends — `(byte index, marker byte length)`, or `(-1, 0)` while it
    /// goes on.
    pub(super) fn end(&self) -> (i64, i64) {
        let mut ends: Vec<(i64, i64)> = Vec::new();
        for mark in [M_EOM, M_EOT, M_START] {
            if let Some(i) = self.buf.find(mark) {
                ends.push((i as i64, mark.len() as i64));
            }
        }
        let after: i64 = if self.state == State::Call {
            // A bare header follows the block's end; once that end is consumed (after_calls), the next CALLS_END in
            // buf belongs to a later block, so the search must start at 0.
            if self.after_calls {
                0
            } else {
                match self.buf.find(CALLS_END) {
                    Some(i) => i as i64,
                    None => -1,
                }
            }
        } else if self.prev_word && !self.buf.is_empty() && !self.buf.chars().next().unwrap().is_whitespace() {
            byte_of_char(&self.buf, 1) as i64
        } else {
            0
        };
        if after >= 0 {
            if let Some(h) = find_bare_header(&self.buf, after as usize) {
                ends.push((h as i64, -1)); // a bare header: the message ends here, the header stays for `header`
            }
        }
        if ends.is_empty() {
            return (-1, 0);
        }
        let (i, n) = *ends.iter().min().unwrap();
        let n = if n < 0 || self.buf[i as usize..].starts_with(M_START) {
            0
        } else {
            n
        };
        (i, n)
    }

    /// Python's `_end_message`: ends the in-flight message, reporting whether it found one.
    pub(super) fn end_message(&mut self, out: &mut Vec<Event>) -> bool {
        let (i, n) = self.end();
        if i < 0 {
            return false;
        }
        let i = i as usize;
        let n = n.max(0) as usize;
        if self.call.is_some() {
            self.close_cut(out, "");
        } else if !self.block_called && !self.buf[..i].is_empty() {
            out.push(Event::content(self.buf[..i].to_string()));
        }
        self.buf = self.buf[i + n..].to_string();
        self.state = State::Header;
        self.reset_call();
        self.header_prefix = format!("{START}{ROLE}");
        true
    }
}
