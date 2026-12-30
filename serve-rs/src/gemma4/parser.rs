#[allow(unused_imports)]
use super::*;

/// The parser's place in a reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    /// Before an optional thought channel.
    Between,
    Reasoning,
    Content,
    Call,
}

/// The parser's place inside a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Sub {
    Name,
    Key,
    Value,
    String,
    After,
    Tail,
    Skip,
}

/// Python's `_thought_opening`: the consumed length and next state, or `None` to wait for an incomplete marker. The
/// state is `None` for the empty string (the caller keeps its current state).
pub(super) fn thought_opening(text: &str) -> Option<(usize, Option<State>)> {
    if text.starts_with(HEAD) {
        return Some((HEAD.len(), Some(State::Reasoning)));
    }
    if HEAD.starts_with(text) {
        return None;
    }
    if text.starts_with(THOUGHT) {
        let following = &text[THOUGHT.len()..];
        for (marker, is_call) in [(CLOSE, false), (CALL, true), (CALL_END, false)] {
            if following.starts_with(marker) {
                // Keep an opening call for the usual content parser to handle.
                let len = THOUGHT.len() + if is_call { 0 } else { marker.len() };
                return Some((len, Some(State::Content)));
            }
            if marker.starts_with(following) {
                return None;
            }
        }
    }
    Some((0, None))
}

/// The incremental parser of the model's text. See the module doc.
pub struct Gemma4Parser {
    pub(super) state: State,
    pub(super) buf: String,
    pub(super) stream_tools: bool,
    /// No tools offered (none in the request, or tool_choice "none"): no calls.
    pub(super) calls: bool,
    /// The thinking's own opening may still arrive.
    pub(super) fresh: bool,
    pub(super) sub: Sub,
    pub(super) call: Option<ToolCall>,
    pub(super) args: Map<String, Value>,
    /// No argument written yet.
    pub(super) first: bool,
    pub(super) key: String,
    pub(super) str_chunks: Vec<String>,
}

impl Gemma4Parser {
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool, reply_opens_think: bool) -> Self {
        let calls = tools.map_or(false, |t| !t.is_empty());
        let mut state = if thinking { State::Reasoning } else { State::Content };
        if thinking && reply_opens_think {
            state = State::Between;
        }
        let fresh = state == State::Reasoning;
        Self {
            state,
            buf: String::new(),
            stream_tools,
            calls,
            fresh,
            sub: Sub::Name,
            call: None,
            args: Map::new(),
            first: true,
            key: String::new(),
            str_chunks: Vec::new(),
        }
    }

    /// Feed the next slice of the reply; the events it completes.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                State::Between => self.between(),
                State::Reasoning => self.reasoning(&mut out),
                State::Content => self.content(&mut out),
                State::Call => self.call(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// End of generation: flush what is held. A call cut off mid-way is closed into valid JSON without a `tool_call`
    /// (a string value keeps the text it has; a key or a nested value not yet whole is left out); text that was only
    /// the start of a marker is text.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.state == State::Call {
            if self.call.is_some() {
                if self.sub == Sub::String {
                    if !self.buf.is_empty() {
                        self.str_chunks.push(self.buf.clone());
                    }
                    self.args
                        .insert(self.key.clone(), Value::String(self.str_chunks.concat()));
                    self.str_chunks.clear();
                    self.args_event(&mut out, &format!("{}\"", escaped_inner(&self.buf)));
                }
                self.args_event(&mut out, "}");
                self.call = None;
            } else if self.sub == Sub::Name && !self.buf.trim().is_empty() {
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

    // ─── helpers ──────────────────────────────────────────────────────────────────────────────

    /// Python's `_args`: stream one argument piece (only with `stream_tools`).
    pub(super) fn args_event(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            out.push(Event::with_call(
                EventKind::ToolArgs,
                piece.to_string(),
                self.call.clone(),
            ));
        }
    }

    /// Python's `_put`: write the pending key and `value` into the arguments.
    pub(super) fn put(&mut self, out: &mut Vec<Event>, value: Value) {
        self.args.insert(self.key.clone(), value.clone());
        let piece = format!(
            "{}{}:{}",
            if self.first { "" } else { "," },
            encode_json_str(&self.key),
            compact_json(&value),
        );
        self.args_event(out, &piece);
        self.first = false;
    }

    /// Python's `_close`: the call's arguments closed into valid JSON; no `tool_call` follows.
    pub(super) fn close(&mut self, out: &mut Vec<Event>) {
        if self.sub == Sub::String {
            self.args
                .insert(self.key.clone(), Value::String(self.str_chunks.concat()));
            self.str_chunks.clear();
        }
        if self.call.is_some() {
            self.args_event(out, "}");
            self.call = None;
        }
        self.sub = Sub::Skip;
    }

    /// Python's `_begin`.
    pub(super) fn begin(&mut self, out: &mut Vec<Event>, name: &str) {
        self.call = Some(ToolCall::new(name.to_string(), Map::new()));
        self.args = Map::new();
        self.first = true;
        self.str_chunks.clear();
        if self.stream_tools {
            out.push(Event::with_call(
                EventKind::ToolStart,
                String::new(),
                self.call.clone(),
            ));
        }
        self.args_event(out, "{");
    }

    /// Python's `_end`.
    pub(super) fn end_call(&mut self, out: &mut Vec<Event>) {
        self.args_event(out, "}");
        if let Some(call) = &self.call {
            let done = ToolCall {
                name: call.name.clone(),
                arguments: self.args.clone(),
                id: call.id.clone(),
            };
            out.push(Event::with_call(
                EventKind::ToolCall,
                String::new(),
                Some(done),
            ));
        }
        self.call = None;
        self.sub = Sub::Tail;
    }

    // ─── text outside a call ──────────────────────────────────────────────────────────────────

    /// Python's `_between`.
    pub(super) fn between(&mut self) -> bool {
        let opening = match thought_opening(&self.buf) {
            None => return false,
            Some(o) => o,
        };
        let (length, state) = opening;
        self.buf = self.buf[length..].to_string();
        self.state = state.unwrap_or(State::Content);
        true
    }

    /// Python's `_reasoning`.
    pub(super) fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        if self.fresh {
            let opening = match thought_opening(&self.buf) {
                None => return false,
                Some(o) => o,
            };
            let (length, state) = opening;
            self.buf = self.buf[length..].to_string();
            self.fresh = false;
            if state == Some(State::Content) {
                self.state = State::Content;
                return true;
            }
        }
        if let Some(end) = self.buf.find(CLOSE) {
            if end > 0 {
                out.push(Event::reasoning(self.buf[..end].to_string()));
            }
            self.buf = self.buf[end + CLOSE.len()..].to_string();
            self.state = State::Content;
            return true;
        }
        let keep = hold_back(&self.buf, &[CLOSE]);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event::reasoning(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python's `_content`.
    pub(super) fn content(&mut self, out: &mut Vec<Event>) -> bool {
        let tags: &[&str] = if self.calls { &[CHANNEL, CALL] } else { &[CHANNEL] };
        let mut found: Vec<(usize, &'static str)> = Vec::new();
        for t in tags {
            if let Some(i) = self.buf.find(t) {
                found.push((i, t));
            }
        }
        if found.is_empty() {
            let keep = hold_back(&self.buf, tags);
            if self.buf.len() > keep {
                let cut = self.buf.len() - keep;
                out.push(Event::content(self.buf[..cut].to_string()));
                self.buf = self.buf[cut..].to_string();
            }
            return false;
        }
        let (at, tag) = *found
            .iter()
            .min_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)))
            .unwrap();
        if at > 0 {
            out.push(Event::content(self.buf[..at].to_string()));
        }
        let rest = self.buf[at..].to_string();
        if tag == CALL {
            self.buf = rest[CALL.len()..].to_string();
            self.state = State::Call;
            self.sub = Sub::Name;
            return true;
        }
        let opening = match thought_opening(&rest) {
            None => {
                self.buf = rest;
                return false;
            }
            Some(o) => o,
        };
        let (length, state) = opening;
        if length > 0 {
            self.buf = rest[length..].to_string();
            self.state = state.unwrap_or(State::Content);
            self.fresh = false;
            return true;
        }
        // A channel of another name is text.
        out.push(Event::content(CHANNEL.to_string()));
        self.buf = rest[CHANNEL.len()..].to_string();
        true
    }

    // ─── inside a call ────────────────────────────────────────────────────────────────────────

    /// Python's `_call`: advance inside a call; true when more may follow in the buffer.
    pub(super) fn call(&mut self, out: &mut Vec<Event>) -> bool {
        match self.sub {
            Sub::Name => self.call_name(out),
            Sub::Key => self.call_key(out),
            Sub::Value => self.call_value(out),
            Sub::String => self.call_string(out),
            Sub::After => self.call_after(out),
            Sub::Tail => self.call_tail(),
            Sub::Skip => self.call_skip(),
        }
    }

    pub(super) fn call_name(&mut self, out: &mut Vec<Event>) -> bool {
        if !self.buf.starts_with("call:") {
            if "call:".starts_with(&self.buf) {
                return false;
            }
            out.push(Event::content(CALL.to_string())); // not a call: text
            self.state = State::Content;
            return true;
        }
        let mut ends: Vec<usize> = Vec::new();
        if let Some(i) = self.buf.find('{') {
            ends.push(i);
        }
        if let Some(i) = self.buf.find(CALL_END) {
            ends.push(i);
        }
        if ends.is_empty() {
            return false;
        }
        let at = *ends.iter().min().unwrap();
        let name = self.buf["call:".len()..at].trim().to_string();
        if name.is_empty() {
            self.buf = self.buf[at..].to_string();
            self.sub = Sub::Skip;
            return true;
        }
        self.begin(out, &name);
        if self.buf[at..].starts_with('{') {
            self.buf = self.buf[at + 1..].to_string();
            self.sub = Sub::Key;
        } else {
            // No braces: a call with no arguments.
            self.buf = self.buf[at..].to_string();
            self.end_call(out);
        }
        true
    }

    pub(super) fn call_key(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.starts_with('}') {
            self.buf = self.buf[1..].to_string();
            self.end_call(out);
            return true;
        }
        let key: String;
        let colon: usize;
        if self.buf.starts_with(QUOTE) {
            let search_from = QUOTE.len();
            let j = match self.buf[search_from..].find(QUOTE) {
                None => return false,
                Some(rel) => search_from + rel,
            };
            colon = j + QUOTE.len();
            if colon >= self.buf.len() {
                return false;
            }
            key = self.buf[QUOTE.len()..j].to_string();
        } else if QUOTE.starts_with(&self.buf) {
            return false;
        } else {
            match colon_fn(&self.buf, 0) {
                Err(_) => {
                    self.close(out);
                    return true;
                }
                Ok(None) => return false,
                Ok(Some(c)) => {
                    colon = c;
                    key = self.buf[..c].to_string();
                }
            }
        }
        if !self.buf[colon..].starts_with(':') {
            self.close(out);
            return true;
        }
        self.key = key;
        self.buf = self.buf[colon + 1..].to_string();
        self.sub = Sub::Value;
        true
    }

    pub(super) fn call_value(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.starts_with(QUOTE) {
            let piece = format!(
                "{}{}:{}",
                if self.first { "" } else { "," },
                encode_json_str(&self.key),
                '"',
            );
            self.args_event(out, &piece);
            self.first = false;
            self.buf = self.buf[QUOTE.len()..].to_string();
            self.sub = Sub::String;
            self.str_chunks.clear();
            return true;
        }
        if QUOTE.starts_with(&self.buf) {
            return false;
        }
        match value(&self.buf, 0) {
            Err(_) => {
                self.close(out);
                true
            }
            Ok(None) => false,
            Ok(Some(r)) => {
                self.put(out, r.0);
                self.buf = self.buf[r.1..].to_string();
                self.sub = Sub::After;
                true
            }
        }
    }

    pub(super) fn call_string(&mut self, out: &mut Vec<Event>) -> bool {
        let end = self.buf.find(QUOTE);
        let keep = if end.is_some() {
            0
        } else {
            hold_back(&self.buf, &[QUOTE])
        };
        let text: String = match end {
            Some(e) => self.buf[..e].to_string(),
            None => self.buf[..self.buf.len() - keep].to_string(),
        };
        if !text.is_empty() {
            self.str_chunks.push(text.clone());
        }
        if self.stream_tools {
            if !text.is_empty() {
                let mut piece = escaped_inner(&text);
                if end.is_some() {
                    piece.push('"');
                }
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    piece,
                    self.call.clone(),
                ));
            } else if end.is_some() {
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    "\"".to_string(),
                    self.call.clone(),
                ));
            }
        }
        if end.is_none() {
            self.buf = self.buf[self.buf.len() - keep..].to_string();
            return false;
        }
        let e = end.unwrap();
        self.args
            .insert(self.key.clone(), Value::String(self.str_chunks.concat()));
        self.str_chunks.clear();
        self.buf = self.buf[e + QUOTE.len()..].to_string();
        self.sub = Sub::After;
        true
    }

    pub(super) fn call_after(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        let first_char = self.buf.chars().next().unwrap();
        if first_char == ',' {
            self.buf = self.buf[1..].to_string();
            self.sub = Sub::Key;
        } else if first_char == '}' {
            self.buf = self.buf[1..].to_string();
            self.end_call(out);
        } else {
            self.close(out);
        }
        true
    }

    /// Python's `_call` tail: the call's own end follows its closing brace.
    pub(super) fn call_tail(&mut self) -> bool {
        if self.buf.starts_with(CALL_END) {
            self.buf = self.buf[CALL_END.len()..].to_string();
        } else if CALL_END.starts_with(&self.buf) {
            return false;
        }
        self.state = State::Content;
        true
    }

    /// Python's `_call` skip: the rest of a call that made no sense.
    pub(super) fn call_skip(&mut self) -> bool {
        if let Some(end) = self.buf.find(CALL_END) {
            self.buf = self.buf[end + CALL_END.len()..].to_string();
            self.state = State::Content;
            return true;
        }
        let keep = hold_back(&self.buf, &[CALL_END]);
        self.buf = self.buf[self.buf.len() - keep..].to_string();
        false
    }
}

// ─── the renderer ─────────────────────────────────────────────────────────────────────────────
