#[allow(unused_imports)]
use super::*;

/// Python's `DeepseekParser`: an incremental parser of the model's text. `state` is `"reasoning"`, `"content"` or
/// `"call"`; text is held back while it may still be the start of a marker.
pub struct DeepseekParser {
    /// `"reasoning"`, `"content"` or `"call"`.
    pub state: &'static str,
    pub(super) reasoned: bool,
    /// Text held while an empty close's ambiguity settles (`None`: not pending).
    pub(super) pending: Option<Vec<String>>,
    pub(super) buf: String,
    pub(super) tools_offered: bool,
    pub(super) stream_tools: bool,
    /// Inside a call block: `"between"` | `"invoke"` | `"value"` | `"orphan"`.
    pub(super) sub: &'static str,
    pub(super) call: Option<ToolCall>,
    pub(super) args: Map<String, Value>,
    /// No argument written yet.
    pub(super) first: bool,
    pub(super) pname: String,
    pub(super) pstring: bool,
    pub(super) pvalue_parts: Vec<String>,
    pub(super) block_called: bool,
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
    pub(super) fn emit_args(&mut self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            out.push(Event::with_call(EventKind::ToolArgs, piece.to_string(), self.call.clone()));
        }
    }

    /// Python's `_end_call`: close the streamed JSON and emit the completed tool call.
    pub(super) fn end_call(&mut self, out: &mut Vec<Event>) {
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
    pub(super) fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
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
    pub(super) fn after_empty(&mut self, out: &mut Vec<Event>) -> bool {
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
    pub(super) fn content(&mut self, out: &mut Vec<Event>) -> bool {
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
    pub(super) fn call_block(&mut self, out: &mut Vec<Event>) -> bool {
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
