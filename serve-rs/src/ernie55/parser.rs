#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------- the parser

/// The parser's channel state: Python's `"reasoning"` / `"content"` / `"call"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Reasoning,
    Content,
    Call,
}

/// Where inside a call block the parser is: Python's `"between"` / `"invoke"` / `"value"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Sub {
    Between,
    Invoke,
    Value,
}

/// Python's `Ernie55Parser`: incremental parser of ERNIE 5.5 assistant output. `state` is reasoning,
/// content or call; text is held back while it may still be the prefix of a protocol marker.
pub struct Ernie55Parser {
    pub(super) state: State,
    pub(super) buf: String,
    pub(super) stream_tools: bool,
    /// The tools' parameter schemas by name: `self.props` in Python.
    pub(super) props: HashMap<String, Map<String, Value>>,
    pub(super) sub: Sub,
    pub(super) call: Option<ToolCall>,
    pub(super) args: Map<String, Value>,
    pub(super) first: bool,
    pub(super) key: String,
    pub(super) schema: Option<Value>,
    pub(super) text_value: bool,
    pub(super) raw: String,
    pub(super) block_called: bool,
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
    pub(super) fn args_event(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            out.push(Event::with_call(EventKind::ToolArgs, piece.to_string(), self.call.clone()));
        }
    }

    /// Python's `_end_call`: close the streamed JSON, emit the completed call, clear it.
    pub(super) fn end_call(&mut self, out: &mut Vec<Event>) {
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
    pub(super) fn earliest_mark(&self) -> Option<(usize, &'static str)> {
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
    pub(super) fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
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
    pub(super) fn content(&mut self, out: &mut Vec<Event>) -> bool {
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
    pub(super) fn call(&mut self, out: &mut Vec<Event>) -> bool {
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
