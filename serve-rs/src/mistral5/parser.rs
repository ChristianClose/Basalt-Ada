#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------- the parser

/// Python's `Mistral5Parser.state`: `"content"`, `"reasoning"` or `"call"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParserState {
    #[default]
    Content,
    Reasoning,
    Call,
}

/// Python's `_finite_number` applied to every float and constant: a non-finite value fails the
/// whole parse, so the arguments fall back to the model's own text.
pub(super) fn parse_json_args(raw: &str) -> Option<Value> {
    let value: Value = serde_json::from_str(raw).ok()?;
    if all_finite(&value) {
        Some(value)
    } else {
        None
    }
}

pub(super) fn all_finite(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().map(|f| f.is_finite()).unwrap_or(true),
        Value::Array(items) => items.iter().all(all_finite),
        Value::Object(map) => map.values().all(all_finite),
        _ => true,
    }
}

/// Python's `_unmark`: the reply's private-use control marks back as the literal tags the events
/// carry. In unmarked mode the marks never occur and this is the identity.
pub(super) fn unmark(text: &str) -> String {
    text.replace(CALL_MARK, CALL).replace(ARGS_MARK, ARGS)
}

/// Python's `Mistral5Parser`: incremental parser of the model's text. The model opens its thinking
/// with `[THINK]` and closes it with `[/THINK]`; a call is `[TOOL_CALLS]NAME[ARGS]` then its
/// arguments as one JSON object, up to the next call or the reply's end. Text that may still grow
/// into a marker is held back.
pub struct Mistral5Parser {
    /// Python's `state`.
    pub state: ParserState,
    pub(super) buf: String,
    /// Python's `_opener`: the marked character or the literal `[TOOL_CALLS]`.
    pub(super) opener: String,
    /// Python's `_separator`: the marked character or the literal `[ARGS]`.
    pub(super) separator: String,
    pub(super) marked: bool,
    /// Stream the call's opening and argument text as their own events (Python's `stream_tools`).
    pub stream_tools: bool,
    pub(super) call: Option<ToolCall>,
    pub(super) name_done: bool,
    pub(super) args_parts: Vec<String>,
    /// Inside a JSON string of the call's arguments (its text is data, never a marker).
    pub(super) in_str: bool,
    pub(super) esc: bool,
    /// Nothing of the answer written yet: leading newlines are format.
    pub(super) lead: bool,
}

impl Mistral5Parser {
    /// Python's `Mistral5Parser.__init__`. `thinking` and `tools` are accepted and unused, as in
    /// Python; `marked` selects the Detokenizer's private-use marks over the literal tags.
    pub fn new(_thinking: bool, _tools: Option<&Value>, stream_tools: bool, marked: bool) -> Self {
        let (opener, separator) = if marked {
            (
                CALL_MARK.to_string(),
                ARGS_MARK.to_string(),
            )
        } else {
            (CALL.to_string(), ARGS.to_string())
        };
        Self {
            state: ParserState::default(),
            buf: String::new(),
            opener,
            separator,
            marked,
            stream_tools,
            call: None,
            name_done: false,
            args_parts: Vec::new(),
            in_str: false,
            esc: false,
            lead: true,
        }
    }

    /// Python's `_emit`: an event for `text`, the leading newlines of the first content dropped
    /// while nothing of the answer is written yet.
    pub(super) fn emit(&mut self, out: &mut Vec<Event>, kind: EventKind, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut text = text.to_string();
        if kind == EventKind::Content && self.lead {
            let trimmed = text.trim_start_matches('\n');
            if trimmed.is_empty() {
                return;
            }
            text = trimmed.to_string();
            self.lead = false;
        }
        out.push(Event::with_call(kind, unmark(&text), None));
    }

    /// Python's `_end_call`: the call in flight ends here. `cut`: the token cap ended the output
    /// inside it, and a call that is not whole is dropped.
    pub(super) fn end_call(&mut self, out: &mut Vec<Event>, cut: bool) {
        let Some(call) = self.call.clone() else {
            self.call = None;
            self.name_done = false;
            self.args_parts = Vec::new();
            self.in_str = false;
            self.esc = false;
            return;
        };
        let marked: String = self.args_parts.concat().trim().to_string();
        let raw = unmark(&marked);
        // A missing quote can swallow another call header and accidentally form valid JSON.
        // Leave the whole span as text rather than executing either fragment.
        let embedded = EMBEDDED_CALL.is_match(&marked).unwrap_or(false);
        let parsed = parse_json_args(&raw);
        if parsed.as_ref().is_some_and(|args| args.is_object()) && !embedded {
            let arguments = match parsed.unwrap() {
                Value::Object(map) => map,
                _ => Map::new(),
            };
            // A client cannot retract a streamed call if the arguments later turn out to be
            // plain text.
            if self.stream_tools {
                out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
                out.push(Event::with_call(EventKind::ToolArgs, raw.clone(), Some(call.clone())));
            }
            let finished = ToolCall {
                name: call.name.clone(),
                arguments,
                id: call.id.clone(),
            };
            out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(finished)));
        } else if !cut {
            // arguments that do not parse, or a whole JSON object holding an embedded call header:
            // the text as the model wrote it
            let text = format!("{CALL}{}{ARGS}{raw}", call.name);
            self.emit(out, EventKind::Content, &text);
        }
        self.call = None;
        self.name_done = false;
        self.args_parts = Vec::new();
        self.in_str = false;
        self.esc = false;
    }

    /// Python's `_next_call`: where the next call starts in a call's arguments — the first opener
    /// outside a JSON string (`-1`: none). The same characters inside a string are the arguments'
    /// own text, as when a tool is given code that quotes them. Keeps the string state across
    /// calls of this method for the text it has passed.
    pub(super) fn next_call(&mut self, buf: &str) -> isize {
        let mut in_str = self.in_str;
        let mut esc = self.esc;
        let opener = self.opener.clone();
        // The opener is never empty: it is one mark or one literal tag.
        let opener_first = opener.chars().next().expect("the opener is never empty");
        for (i, c) in buf.char_indices() {
            if in_str {
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    in_str = false;
                }
            } else if c == '"' {
                in_str = true;
            } else if c == opener_first && buf[i..].starts_with(&opener) {
                self.in_str = false;
                self.esc = false;
                return i as isize;
            }
        }
        self.in_str = in_str;
        self.esc = esc;
        -1
    }

    /// Python's `_step`: one step of the state machine; `true` when the buffer still holds text
    /// that may change what is emitted.
    pub(super) fn step(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        match self.state {
            ParserState::Reasoning => {
                if let Some(end) = self.buf.find(THINK_END) {
                    let head = self.buf[..end].to_string();
                    self.emit(out, EventKind::Reasoning, &head);
                    self.buf = self.buf[end + THINK_END.len()..].to_string();
                    self.state = ParserState::Content;
                    return true;
                }
                let keep = hold_back(&self.buf, &HOLD);
                let cut = self.buf.len() - keep;
                let head = self.buf[..cut].to_string();
                self.emit(out, EventKind::Reasoning, &head);
                self.buf = self.buf[cut..].to_string();
                false
            }
            ParserState::Content => {
                let think = self.buf.find(THINK);
                let call = self.buf.find(self.opener.as_str());
                if let Some(think) = think {
                    if call.map_or(true, |at| think < at) {
                        let head = self.buf[..think].to_string();
                        self.emit(out, EventKind::Content, &head);
                        self.buf = self.buf[think + THINK.len()..].to_string();
                        self.state = ParserState::Reasoning;
                        return true;
                    }
                }
                if let Some(at) = call {
                    let head = &self.buf[..at];
                    let head = if self.lead {
                        head.trim_end_matches('\n').to_string()
                    } else {
                        head.to_string()
                    };
                    self.emit(out, EventKind::Content, &head);
                    self.buf = self.buf[at + self.opener.len()..].to_string();
                    self.state = ParserState::Call;
                    return true;
                }
                let keep = hold_back(&self.buf, &HOLD);
                let cut = self.buf.len() - keep;
                let head = self.buf[..cut].to_string();
                self.emit(out, EventKind::Content, &head);
                self.buf = self.buf[cut..].to_string();
                false
            }
            ParserState::Call => {
                // its name up to the separator, then the arguments up to the next call
                if !self.name_done {
                    if let Some(at) = self.buf.find(self.separator.as_str()) {
                        let name = unmark(self.buf[..at].trim());
                        self.call = Some(ToolCall::new(name, Map::new()));
                        self.name_done = true;
                        self.buf = self.buf[at + self.separator.len()..].to_string();
                        return true;
                    }
                    return false;
                }
                let buf = self.buf.clone();
                let nxt = self.next_call(&buf);
                let piece = if nxt >= 0 {
                    buf[..nxt as usize].to_string()
                } else {
                    let keep = hold_back(&buf, &CALL_HOLD);
                    buf[..buf.len() - keep].to_string()
                };
                if !piece.is_empty() {
                    self.args_parts.push(piece.clone());
                }
                self.buf = buf[piece.len()..].to_string();
                if nxt >= 0 {
                    self.end_call(out, false);
                    self.buf = self.buf[self.opener.len()..].to_string();
                    return true;
                }
                false
            }
        }
    }

    /// Python's `feed`: one delta of the model's text; the events it completes.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        while self.step(&mut out) {}
        out
    }

    /// Python's `finish`: end of generation. `capped`: the token cap ended the output, so a call
    /// it cut is dropped, not sent as text.
    pub fn finish(&mut self, capped: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        while self.step(&mut out) {}
        if self.state == ParserState::Call {
            if self.name_done {
                self.args_parts.push(self.buf.clone());
                self.end_call(&mut out, capped);
            } else if !capped {
                let buf = self.buf.clone();
                let text = format!("{CALL}{buf}");
                self.emit(&mut out, EventKind::Content, &text);
            }
            self.buf = String::new();
            self.state = ParserState::Content;
        }
        if !self.buf.is_empty() {
            let kind = match self.state {
                ParserState::Reasoning => EventKind::Reasoning,
                _ => EventKind::Content,
            };
            let buf = std::mem::take(&mut self.buf);
            self.emit(&mut out, kind, &buf);
        }
        out
    }
}
