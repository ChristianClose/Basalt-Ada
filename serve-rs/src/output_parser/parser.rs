#[allow(unused_imports)]
use super::*;

/// Incremental parser of model text: feed deltas, get events; a split tag is held until it is
/// complete.
pub struct OutputParser {
    pub(crate) tracker: CodeTracker,
    pub(crate) state: ParserState,
    pub(crate) buf: String,
    pub(super) lead: bool,
    /// A call ended the thinking before its `</think>` (Qwen's own parsers take one).
    pub(crate) think_open: bool,
    /// The last reasoning characters sent (the mention check's context).
    pub(super) rtail: String,
    pub(crate) schemas: HashMap<String, Value>,
    /// Also report a call while it is written (tool_start / tool_args) before tool_call.
    pub(super) stream_tools: bool,
    // The tags as the fed text spells them; a dialect may replace them with control-token marks.
    pub(crate) think_close: String,
    pub(crate) call_open: String,
    pub(crate) call_close: String,
    /// Newlines after `</think>` and before a call are not the answer's text.
    pub(crate) trim_newlines: bool,
    /// The tags are the Detokenizer's marks of control tokens, so each one is the model's token.
    pub(crate) by_id: bool,
    /// Deltas held back from `buf` (Python's `_call_parts`): the Qwen4 parser appends a held
    /// call's text here across feeds; `flush_call_parts` joins it into `buf` on the next read,
    /// exactly as Python's `buf` property getter does. The base itself appends call-state deltas
    /// straight to `buf`, so only a subclass ever fills this.
    pub(crate) call_parts: Vec<String>,
    /// Python's `_hold` is a virtual method; `Qwen4Parser` overrides it (its orphan-close hold).
    /// The base's hold sites call `hold`, which consults this hook when a subclass installs one.
    /// `+ Send`: the parser is held across an await in the streaming handler's spawned task.
    pub(crate) hold_hook: Option<Box<dyn Fn(&OutputParser, &str, &[&str]) -> usize + Send>>,
    // Streaming tool-call scan state.
    pub(super) sp: usize,
    pub(super) ss: ScanState,
    pub(crate) scall: Option<ToolCall>,
    pub(super) sfirst: bool,
    pub(super) sval_started: bool,
    pub(super) sdeclared: Map<String, Value>,
    pub(super) spname: String,
    pub(super) svstart: usize,
    pub(super) call_has_end: bool,
    pub(super) call_check: bool,
    pub(super) call_tail: String,
    pub(super) call_open_tail: String,
    pub(super) scan_tail: Option<String>,
    pub(super) param_has_end: bool,
    pub(super) param_wait_tags: bool,
    pub(super) param_tail: String,
}

impl OutputParser {
    /// A parser for a reply. `thinking`: the reply opens in the reasoning channel. `tools`: the
    /// offered tool schemas (each carrying its `name`). `stream_tools`: report a call's pieces
    /// as they are written.
    pub fn new(thinking: bool, tools: &[Value], stream_tools: bool) -> Self {
        let mut schemas = HashMap::new();
        for tool in tools {
            if let Some(name) = tool.get("name").and_then(|v| v.as_str()) {
                schemas.insert(name.to_string(), tool.clone());
            }
        }
        let mut parser = Self {
            tracker: CodeTracker::new(),
            state: if thinking { ParserState::Reasoning } else { ParserState::Content },
            buf: String::new(),
            lead: false,
            think_open: false,
            rtail: String::new(),
            schemas,
            stream_tools,
            think_close: THINK_END.to_string(),
            call_open: CALL_START.to_string(),
            call_close: CALL_END.to_string(),
            trim_newlines: true,
            by_id: false,
            call_parts: Vec::new(),
            hold_hook: None,
            sp: 0,
            ss: ScanState::Name,
            scall: None,
            sfirst: true,
            sval_started: false,
            sdeclared: Map::new(),
            spname: String::new(),
            svstart: 0,
            call_has_end: false,
            call_check: false,
            call_tail: String::new(),
            call_open_tail: String::new(),
            scan_tail: None,
            param_has_end: false,
            param_wait_tags: false,
            param_tail: String::new(),
        };
        parser.tracker.reset_track(false);
        parser.reset_scan();
        parser
    }

    /// Reset the streaming tool-call scan state.
    pub(super) fn reset_scan(&mut self) {
        self.sp = 0;
        self.ss = ScanState::Name;
        self.scall = None;
        self.sfirst = true;
        self.sval_started = false;
        self.sdeclared = Map::new();
        self.spname = String::new();
        self.svstart = 0;
        self.call_parts.clear();
        self.call_has_end = false;
        self.call_check = false;
        self.call_tail = String::new();
        self.call_open_tail = String::new();
        self.scan_tail = None;
        self.param_has_end = false;
        self.param_wait_tags = false;
        self.param_tail = String::new();
    }

    /// A reasoning event for text going out; remembers its last characters for the mention check,
    /// and tracks its fences and inline spans.
    pub(crate) fn reasoning(&mut self, text: &str) -> Event {
        if !text.is_empty() {
            self.rtail.push_str(text);
            if let Some((drop_bytes, _)) = self
                .rtail
                .char_indices()
                .rev()
                .nth(THINK_QUOTE_WINDOW)
            {
                let next = self.rtail[drop_bytes..].chars().next().map_or(0, char::len_utf8);
                self.rtail.drain(..drop_bytes + next);
            }
            self.tracker.track(text);
        }
        Event::reasoning(text.to_string())
    }

    /// Whether the `</think>` at `self.buf[i]` is the model mentioning the tag while it thinks:
    /// inside a pair of quotes, right after a quote that opens a quotation, or after a typed
    /// `\n` with a quote just before it. `None` while the character after it has not arrived.
    pub(super) fn quoted_think_end(&self, i: usize) -> Option<bool> {
        let buf_head = &self.buf[..i];
        let context: String = if i >= 2 {
            buf_head.to_string()
        } else {
            let mut c = self.rtail.clone();
            c.push_str(buf_head);
            c
        };
        let line_full = {
            let mut s = self.tracker.line();
            s.push_str(buf_head);
            s
        };
        let line: String = line_full.rsplit('\n').next().unwrap_or("").to_string();
        if !line.trim_matches(|c| c == ' ' || c == '\t').is_empty()
            && self.tracker.fence.is_empty()
            && (line.matches('"').count() % 2 == 1 || line.matches('\'').count() % 2 == 1)
        {
            let after_here = &self.buf[i + self.think_close.len()..];
            if after_here.is_empty() || r"\n".starts_with(after_here) {
                return None;
            }
            if after_here.starts_with(r"\n") {
                return Some(true);
            }
        }
        let context_chars: Vec<char> = context.chars().collect();
        let before: Option<char> = context_chars.last().copied();
        if !matches!(before, Some('"') | Some('\'') | Some('`')) {
            let last2: String = context_chars.iter().rev().take(2).copied().collect::<Vec<_>>().into_iter().rev().collect();
            let has_quote_in_window = context_chars
                .iter()
                .rev()
                .take(THINK_QUOTE_WINDOW)
                .any(|&c| c == '"' || c == '\'' || c == '`');
            if last2 == r"\n" && has_quote_in_window {
                let after = &self.buf[i + self.think_close.len()..];
                if after.is_empty() {
                    return None;
                }
                let first = after.chars().next().unwrap();
                return Some(first != '\r' && first != '\n');
            }
            return Some(false);
        }
        let before = before.unwrap();
        let after = &self.buf[i + self.think_close.len()..];
        if after.is_empty() {
            return None;
        }
        let after_first = after.chars().next().unwrap();
        if after_first == before {
            if before == '`' {
                let after_chars: Vec<char> = after.chars().collect();
                let run = after_chars.iter().take_while(|&&c| c == '`').count();
                if run == after_chars.len() && run < 3 {
                    return None;
                }
                if run >= 3 {
                    return Some(false);
                }
            }
            return Some(true);
        }
        // opens = context[-2:-1] in ("", "\n", *_QUOTE_OPENERS)
        let second_last: Option<char> = if context_chars.len() >= 2 {
            Some(context_chars[context_chars.len() - 2])
        } else {
            None
        };
        let opens = match second_last {
            None => true,
            Some(c) => c == '\n' || QUOTE_OPENERS.contains(&c),
        };
        Some(opens && after_first != '\r' && after_first != '\n')
    }

    /// The length to hold back from `text` so a split tag is not mistaken for text. Python's
    /// `_hold` is a virtual method; `Qwen4Parser` overrides it (its orphan-close hold), so the
    /// base consults the hook a subclass installs in `hold_hook` when there is one.
    pub(super) fn hold(&self, text: &str, tags: &[&str]) -> usize {
        if let Some(hook) = &self.hold_hook {
            return hook(self, text, tags);
        }
        hold_back(text, tags)
    }

    /// Python's `buf` getter flush: the deltas a subclass held in `call_parts` join `buf` here.
    /// The base appends call-state deltas straight to `buf`, so only a subclass ever fills
    /// `call_parts`; this is the single place its held text becomes visible.
    pub(crate) fn flush_call_parts(&mut self) {
        if !self.call_parts.is_empty() {
            let held: String = self.call_parts.concat();
            self.buf.push_str(&held);
            self.call_parts.clear();
        }
    }

    /// Where the open call's body ends in `self.buf` (at its close tag); `None`: not yet.
    pub(super) fn call_end_at(&self, final_: bool) -> Option<usize> {
        if self.by_id {
            self.buf.find(&self.call_close)
        } else {
            call_end(&self.buf, final_)
        }
    }

    /// Enter the call whose opening tag is at `self.buf[i]`.
    pub(super) fn open_call(&mut self, i: usize) {
        let open_len = self.call_open.len();
        self.buf = self.buf[i + open_len..].to_string();
        self.state = ParserState::Call;
        self.call_has_end = self.buf.contains(&self.call_close);
        self.call_check = self.call_has_end;
        self.call_tail = tail(&self.buf, &self.call_close).to_string();
        self.call_open_tail = tail(&self.buf, &self.call_open).to_string();
        self.scan_tail = Some(self.buf.clone());
    }

    /// Close the JSON of a streamed call that ended without a clean `</function>`.
    pub(super) fn close_scan(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        let scall = match &self.scall {
            Some(c) => c.clone(),
            None => return out,
        };
        if self.ss == ScanState::Done {
            return out;
        }
        let mut tail = String::new();
        if self.ss == ScanState::Str {
            tail.push('"');
        } else if self.ss == ScanState::Raw {
            let rest = self.buf[self.sp..].trim_matches('\n').to_string();
            tail.push_str(&serde_json::to_string(&rest).unwrap_or_default());
        }
        tail.push('}');
        out.push(Event::with_call(EventKind::ToolArgs, tail, Some(scall)));
        self.ss = ScanState::Done;
        out
    }

    /// Advance the streaming view of the call body, emitting `tool_start` / `tool_args` pieces.
    pub(super) fn scan(&mut self, final_: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if !final_ && self.param_wait_tags {
            return out;
        }
        loop {
            if self.ss == ScanState::Done {
                return out;
            }
            if self.ss == ScanState::Name {
                let rest: String = self
                    .scan_tail
                    .clone()
                    .unwrap_or_else(|| self.buf[self.sp..].to_string());
                let a = match rest.find(FUNC_START) {
                    Some(p) => p,
                    None => return out,
                };
                let b = match rest[a + FUNC_START.len()..].find('>') {
                    Some(p) => a + FUNC_START.len() + p,
                    None => return out,
                };
                let name = rest[a + FUNC_START.len()..b].to_string();
                let had_tail = self.scan_tail.is_some();
                let new_tail = rest[b + 1..].to_string();

                self.scall = Some(ToolCall::new(name.clone(), Map::new()));
                self.sdeclared = tool_properties(self.schemas.get(&name));
                let call = self.scall.clone();
                out.push(Event::with_call(EventKind::ToolStart, String::new(), call));
                let call = self.scall.clone();
                out.push(Event::with_call(EventKind::ToolArgs, "{".to_string(), call));
                self.sp += b + 1;
                self.ss = ScanState::Between;
                if had_tail {
                    self.scan_tail = Some(new_tail);
                }
            } else if self.ss == ScanState::Between {
                let rest: String = self
                    .scan_tail
                    .clone()
                    .unwrap_or_else(|| self.buf[self.sp..].to_string());
                let stripped = rest.trim_start().to_string();
                self.sp += rest.len() - stripped.len();
                if self.scan_tail.is_some() {
                    self.scan_tail = Some(stripped.clone());
                }
                if stripped.starts_with(PARAM_START) {
                    let b = match stripped.find('>') {
                        Some(p) => p,
                        None => return out,
                    };
                    let pname = stripped[PARAM_START.len()..b].to_string();
                    let separator = if self.sfirst { "" } else { "," };
                    let piece = format!("{}{}:", separator, serde_json::to_string(&pname).unwrap_or_default());
                    let call = self.scall.clone();
                    out.push(Event::with_call(EventKind::ToolArgs, piece, call));
                    self.sfirst = false;
                    self.sp += b + 1;
                    self.spname = pname.clone();
                    let after_hdr = stripped[b + 1..].to_string();
                    let (text, null) = text_kinds(self.sdeclared.get(&pname));
                    if text && !null {
                        let call = self.scall.clone();
                        out.push(Event::with_call(EventKind::ToolArgs, "\"".to_string(), call));
                        self.ss = ScanState::Str;
                        self.sval_started = false;
                        self.param_has_end = false;
                        self.param_wait_tags = false;
                        self.scan_tail = Some(after_hdr);
                    } else {
                        self.ss = ScanState::Raw;
                        self.scan_tail = None;
                        self.param_has_end = after_hdr.contains(PARAM_END);
                        self.param_wait_tags = false;
                        self.param_tail = tail(&after_hdr, PARAM_END).to_string();
                    }
                } else if stripped.starts_with(FUNC_END) {
                    let call = self.scall.clone();
                    out.push(Event::with_call(EventKind::ToolArgs, "}".to_string(), call));
                    self.sp += FUNC_END.len();
                    self.ss = ScanState::Done;
                    self.scan_tail = None;
                    self.param_has_end = false;
                    self.param_wait_tags = false;
                    self.param_tail = String::new();
                } else {
                    return out; // a tag still arriving: wait
                }
            } else if self.ss == ScanState::Str {
                if !final_ && self.scan_tail.is_some() && !self.param_has_end {
                    let mut rest = self.scan_tail.clone().unwrap_or_default();
                    if !self.sval_started {
                        if rest.is_empty() {
                            return out;
                        }
                        if rest.starts_with('\n') {
                            self.sp += 1;
                            rest = rest[1..].to_string();
                        }
                        self.sval_started = true;
                        self.svstart = self.sp;
                    }
                    if !rest.contains(PARAM_END) {
                        let mut safe = rest.len() - self.hold(&rest, &[PARAM_END]);
                        if safe > 0 && rest[..safe].chars().next_back() == Some('\n') {
                            safe -= 1;
                        }
                        if safe > 0 {
                            let call = self.scall.clone();
                            out.push(Event::with_call(EventKind::ToolArgs, json_str_inner(&rest[..safe]), call));
                            self.sp += safe;
                            rest = rest[safe..].to_string();
                        }
                        self.scan_tail = Some(rest);
                        return out;
                    }
                }
                let buf = self.buf.clone();
                let mut rest: String = buf[self.sp..].to_string();
                if !self.sval_started {
                    if rest.is_empty() {
                        return out;
                    }
                    if rest.starts_with('\n') {
                        self.sp += 1;
                        rest = rest[1..].to_string();
                    }
                    self.sval_started = true;
                    self.svstart = self.sp;
                }
                let (mut end, wait_tags) = if rest.contains(PARAM_END) {
                    let name = self.spname.as_str();
                    let close = self.call_close.as_str();
                    let opener = self.call_open.as_str();
                    param_end_info(&buf[self.svstart..], final_, Some(name), close, opener)
                } else {
                    (CLOSE_NONE, false)
                };
                if end >= 0 {
                    end -= (self.sp - self.svstart) as i64;
                }
                if end >= 0 {
                    let end_usize = end as usize;
                    let mut value = &rest[..end_usize];
                    if let Some(v) = value.strip_suffix('\n') {
                        value = v;
                    }
                    let call = self.scall.clone();
                    out.push(Event::with_call(
                        EventKind::ToolArgs,
                        format!("{}\"", json_str_inner(value)),
                        call,
                    ));
                    self.sp += end_usize + PARAM_END.len();
                    self.ss = ScanState::Between;
                    self.param_has_end = false;
                    self.param_wait_tags = false;
                    self.scan_tail = Some(self.buf[self.sp..].to_string());
                    continue;
                }
                // an undecided </parameter> is held from its start
                let mut safe: usize = if end == CLOSE_PENDING {
                    rest.find(PARAM_END).unwrap_or(0)
                } else {
                    rest.len() - self.hold(&rest, &[PARAM_END])
                };
                if safe > 0 && rest[..safe].chars().next_back() == Some('\n') {
                    safe -= 1;
                }
                if safe > 0 {
                    let call = self.scall.clone();
                    out.push(Event::with_call(EventKind::ToolArgs, json_str_inner(&rest[..safe]), call));
                    self.sp += safe;
                }
                let rem = buf[self.sp..].to_string();
                self.param_has_end = rem.contains(PARAM_END);
                self.param_wait_tags = !final_ && end == CLOSE_PENDING && wait_tags;
                self.param_tail = tail(&rem, PARAM_END).to_string();
                self.scan_tail = if self.param_has_end { None } else { Some(rem) };
                return out;
            } else if self.ss == ScanState::Raw {
                if !final_ && !self.param_has_end {
                    return out;
                }
                let buf = self.buf.clone();
                let rest: String = buf[self.sp..].to_string();
                let keep_reopen = may_reopen(self.sdeclared.get(&self.spname), &rest);
                let (end, wait_tags) = {
                    let name: Option<&str> = if keep_reopen {
                        Some(self.spname.as_str())
                    } else {
                        None
                    };
                    if rest.contains(PARAM_END) {
                        param_end_info(&rest, final_, name, &self.call_close, &self.call_open)
                    } else {
                        (CLOSE_NONE, false)
                    }
                };
                if end < 0 {
                    if !final_ {
                        if end == CLOSE_NONE {
                            self.param_has_end = false;
                            self.param_wait_tags = false;
                            self.param_tail = tail(&rest, PARAM_END).to_string();
                        } else if wait_tags {
                            self.param_wait_tags = true;
                            self.param_tail = tail(&rest, PARAM_END).to_string();
                        }
                    }
                    return out;
                }
                let end_usize = end as usize;
                let mut value = &rest[..end_usize];
                if let Some(v) = value.strip_prefix('\n') {
                    value = v;
                }
                if let Some(v) = value.strip_suffix('\n') {
                    value = v;
                }
                let decoded = decode_param(value, self.sdeclared.get(&self.spname));
                let call = self.scall.clone();
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    serde_json::to_string(&decoded).unwrap_or_default(),
                    call,
                ));
                self.sp += end_usize + PARAM_END.len();
                self.ss = ScanState::Between;
                self.param_has_end = false;
                self.param_wait_tags = false;
                self.scan_tail = Some(self.buf[self.sp..].to_string());
            } else {
                return out;
            }
        }
    }
}
