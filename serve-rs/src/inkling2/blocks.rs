#[allow(unused_imports)]
use super::*;

/// The state of [`Blocks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BlockState {
    /// A block may open.
    Between,
    Reasoning,
    Content,
    /// A tool call's name.
    Name,
    /// Its JSON.
    Call,
    /// The JSON of a call the request cannot make, passed on as text.
    LiteralCall,
}

/// The smallest index of any marker in `buf`, -1 when none is present.
pub(super) fn min_find(buf: &str, markers: &[&str]) -> i64 {
    let mut best = -1i64;
    for m in markers {
        if let Some(i) = buf.find(m) {
            let i = i as i64;
            if best < 0 || i < best {
                best = i;
            }
        }
    }
    best
}

/// The block structure of the model's text. Text is held back while it may still be the start of a marker.
pub struct Blocks {
    pub(super) state: BlockState,
    pub(super) buf: String,
    pub(super) stream_tools: bool,
    /// No tools offered (none in the request, or tool_choice "none"): no calls.
    pub(super) calls: bool,
    pub(super) call: Option<ToolCall>,
    /// The call's `{"name":...,"args":` prefix, once read.
    pub(super) head: String,
    /// The call's JSON so far.
    pub(super) raw: String,
    /// Characters of its arguments already streamed.
    pub(super) streamed: usize,
    /// The arguments read: up to where they can be closed.
    pub(super) json: JsonPrefix,
    /// Bytes of the arguments fed to it.
    pub(super) fed: usize,
    /// Its "tool_start" sent (a call with no name in its header waits for its JSON's).
    pub(super) started: bool,
}

impl Blocks {
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let _ = thinking; // the block parser's state starts in "between"; thinking only seeds the first block's kind
        Self {
            state: BlockState::Between,
            buf: String::new(),
            stream_tools,
            calls: tools.is_some_and(|t| !t.is_empty()),
            call: None,
            head: String::new(),
            raw: String::new(),
            streamed: 0,
            json: JsonPrefix::new(),
            fed: 0,
            started: false,
        }
    }

    // ---- a block's text ----
    pub(super) fn text(&mut self, out: &mut Vec<Event>, kind: EventKind) -> bool {
        let end = self.buf.find(END);
        // a header or a call marker before the block's end: the model opened the next block without closing this one
        let cut = min_find(&self.buf, &[HEADER, TOOL_JSON]);
        if cut >= 0 && (end.is_none() || cut < end.unwrap() as i64) {
            let cut = cut as usize;
            if cut > 0 {
                out.push(Event::with_call(kind, self.buf[..cut].to_string(), None));
            }
            self.buf = self.buf[cut..].to_string();
            self.state = BlockState::Between;
            return true;
        }
        if let Some(end) = end {
            if end > 0 {
                out.push(Event::with_call(kind, self.buf[..end].to_string(), None));
            }
            self.buf = self.buf[end + END.len()..].to_string();
            self.state = BlockState::Between;
            return true;
        }
        let keep = hold_back(&self.buf, &[END, HEADER, TOOL_JSON]);
        if self.buf.len() > keep {
            out.push(Event::with_call(
                kind,
                self.buf[..self.buf.len() - keep].to_string(),
                None,
            ));
            self.buf = self.buf[self.buf.len() - keep..].to_string();
        }
        false
    }

    pub(super) fn between(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(END) {
            // the end of a block already closed
            self.buf = self.buf[END.len()..].to_string();
            return true;
        }
        if self.buf.starts_with(TOOL_JSON) {
            // a call with no header: its name is in its JSON
            self.open_call(out, "");
            self.buf = self.buf[TOOL_JSON.len()..].to_string();
            return true;
        }
        if !self.buf.starts_with(HEADER) {
            if [HEADER, TOOL_JSON, END].iter().any(|m| m.starts_with(&self.buf)) {
                return false; // a header, a call marker or an end still arriving
            }
            let stray = min_find(&self.buf, &[HEADER, TOOL_JSON, END]);
            let text = if stray < 0 {
                self.buf.clone()
            } else {
                self.buf[..stray as usize].to_string()
            };
            let keep = if stray >= 0 {
                0
            } else {
                hold_back(&text, &[HEADER, TOOL_JSON, END])
            };
            if text.len() > keep {
                // text outside a block: shown as it is
                out.push(Event::content(text[..text.len() - keep].to_string()));
            }
            self.buf = self.buf[text.len() - keep..].to_string();
            return stray >= 0;
        }
        let rest = self.buf[HEADER.len()..].to_string();
        if rest.starts_with(TOOL_JSON) {
            // a header with no name: the name is in the call's JSON
            self.open_call(out, "");
            self.buf = rest[TOOL_JSON.len()..].to_string();
            return true;
        }
        for (tag, state) in [
            (THINK, BlockState::Reasoning),
            (TEXT, BlockState::Content),
            (TOOL_ERROR, BlockState::Content),
            (TOOL_TEXT, BlockState::Content),
        ] {
            if rest.starts_with(tag) {
                self.buf = rest[tag.len()..].to_string();
                self.state = state;
                return true;
            }
            if tag.starts_with(&rest) {
                return false;
            }
        }
        if rest.starts_with("<|") {
            // another block's marker: not a call
            if [TOOL_JSON, END].iter().any(|t| t.starts_with(&rest)) {
                return false;
            }
            self.buf = rest.clone();
            self.state = BlockState::Content;
            return true;
        }
        self.buf = rest.clone();
        self.state = if self.calls { BlockState::Name } else { BlockState::Content };
        true
    }

    // ---- a tool call ----
    pub(super) fn name(&mut self, out: &mut Vec<Event>) -> bool {
        let at = self.buf.find(TOOL_JSON);
        let end = self.buf.find(END);
        let hdr = self.buf.find(HEADER);
        // this block ended (or a new one opened) with no call: text
        let (cut, cut_is_end) = match (end, hdr) {
            (Some(e), Some(h)) => {
                if e <= h {
                    (e, true)
                } else {
                    (h, false)
                }
            }
            (Some(e), None) => (e, true),
            (None, Some(h)) => (h, false),
            (None, None) => (usize::MAX, false),
        };
        if cut != usize::MAX && (at.is_none() || cut < at.unwrap()) {
            if cut > 0 {
                out.push(Event::content(self.buf[..cut].to_string()));
            }
            let skip = if cut_is_end { END.len() } else { 0 };
            self.buf = self.buf[cut + skip..].to_string();
            self.state = BlockState::Between;
            return true;
        }
        let at = match at {
            Some(a) => a,
            None => return false,
        };
        let nm = self.buf[..at].trim().to_string();
        self.open_call(out, &nm);
        self.buf = self.buf[at + TOOL_JSON.len()..].to_string();
        true
    }

    pub(super) fn open_call(&mut self, out: &mut Vec<Event>, name: &str) {
        if !self.calls {
            // the request offers no tools: the call is text, its marker and JSON as written
            out.push(Event::content(TOOL_JSON.to_string()));
            self.state = BlockState::LiteralCall;
            return;
        }
        self.call = Some(ToolCall::new(name.to_string(), Map::new()));
        self.state = BlockState::Call;
        self.head = String::new();
        self.raw = String::new();
        self.streamed = 0;
        self.started = false;
        self.json = JsonPrefix::new();
        self.fed = 0;
        self.start(out);
    }

    /// Sends "tool_start" once the call has a name: its header's, or the one its JSON opens with.
    pub(super) fn start(&mut self, out: &mut Vec<Event>) {
        if self.started {
            return;
        }
        {
            let call = self.call.as_mut().expect("a call is open");
            if call.name.is_empty() {
                let caps = match NAME_RE.captures(&self.raw) {
                    Some(c) => c,
                    None => return,
                };
                let name_str = caps.get(1).expect("group").as_str();
                match serde_json::from_str::<String>(name_str) {
                    Ok(name) => call.name = name,
                    Err(_) => return,
                }
            }
        }
        if !self.stream_tools {
            return;
        }
        self.started = true;
        if let Some(call) = self.call.clone() {
            out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call)));
        }
    }

    /// The arguments' JSON text read so far, once the `{"name":...,"args":` prefix has passed.
    pub(super) fn ensure_head(&mut self) -> bool {
        if !self.head.is_empty() {
            return true;
        }
        match ARGS_RE.find(&self.raw) {
            Some(m) => {
                self.head = self.raw[..m.end()].to_string();
                true
            }
            None => false,
        }
    }

    /// Streams the arguments up to where they can be closed into valid JSON.
    pub(super) fn stream_args(&mut self, out: &mut Vec<Event>) {
        if !self.ensure_head() {
            return;
        }
        let head_len = self.head.len();
        let total = self.raw.len();
        let new_start = head_len + self.fed;
        if new_start < total {
            self.json.feed(&self.raw[new_start..total]);
        }
        self.fed = total - head_len;
        if self.started && self.json.safe > self.streamed {
            let piece = self.raw[head_len + self.streamed..head_len + self.json.safe].to_string();
            let call = self.call.clone();
            out.push(Event::with_call(EventKind::ToolArgs, piece, call));
            self.streamed = self.json.safe;
        }
    }

    pub(super) fn call(&mut self, out: &mut Vec<Event>) -> bool {
        let end = self.buf.find(END);
        let keep = if end.is_some() {
            0
        } else {
            hold_back(&self.buf, &[END])
        };
        let take = match end {
            Some(e) => self.buf[..e].to_string(),
            None => self.buf[..self.buf.len() - keep].to_string(),
        };
        self.buf = match end {
            Some(e) => self.buf[e + END.len()..].to_string(),
            None => self.buf[self.buf.len() - keep..].to_string(),
        };
        if self.state == BlockState::LiteralCall {
            if !take.is_empty() {
                out.push(Event::content(take));
            }
            if end.is_some() {
                self.state = BlockState::Between;
                return true;
            }
            return false;
        }
        self.raw.push_str(&take);
        self.start(out);
        self.stream_args(out);
        if end.is_none() {
            return false;
        }
        self.end_call(out);
        self.state = BlockState::Between;
        true
    }

    pub(super) fn end_call(&mut self, out: &mut Vec<Event>) {
        let obj = serde_json::from_str::<Value>(&self.raw).ok();
        let obj_name = obj.as_ref().and_then(|o| o.get("name")).and_then(Value::as_str);
        let mut name = obj_name.unwrap_or("").to_string();
        if name.is_empty() {
            name = self.call.as_ref().map(|c| c.name.clone()).unwrap_or_default();
        }
        let mut args: Option<&Value> = obj.as_ref().and_then(|o| o.get("args"));
        if !args.is_some_and(Value::is_object) {
            args = None;
        }
        let obj_is_dict = obj.as_ref().is_some_and(Value::is_object);
        if name.is_empty() || (!self.call.as_ref().map(|c| c.name.is_empty()).unwrap_or(true) && !obj_is_dict) {
            // a marker whose JSON names no function: text
            out.push(Event::content(format!("{TOOL_JSON}{}", self.raw)));
            self.call = None;
            return;
        }
        let call_id = self.call.as_ref().map(|c| c.id.clone()).unwrap_or_default();
        if let Some(call) = self.call.as_mut() {
            call.name = name.clone();
        }
        if self.stream_tools {
            if !self.started {
                // the name came with the end: the call is told whole
                self.started = true;
                if let Some(call) = self.call.clone() {
                    out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call)));
                }
            }
            if self.streamed == 0 {
                // zero-arg call (no "args" key) or args never reached a safe prefix before end
                let args_value = args.cloned().unwrap_or_else(|| json!({}));
                let args_text = serde_json::to_string(&args_value).expect("serialises");
                if let Some(call) = self.call.clone() {
                    out.push(Event::with_call(EventKind::ToolArgs, args_text, Some(call)));
                }
            }
        }
        let arguments = match args {
            Some(Value::Object(map)) => map.clone(),
            _ => Map::new(),
        };
        out.push(Event::with_call(
            EventKind::ToolCall,
            String::new(),
            Some(ToolCall {
                name: name.clone(),
                arguments,
                id: call_id,
            }),
        ));
        self.call = None;
    }

    /// The call's JSON parses whole: a name and an object of arguments.
    pub(super) fn whole(&self) -> bool {
        let obj = match serde_json::from_str::<Value>(&self.raw) {
            Ok(o) => o,
            Err(_) => return false,
        };
        let has_args = obj.get("args").is_some_and(Value::is_object);
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .is_some()
            || self.call.as_ref().map(|c| !c.name.is_empty()).unwrap_or(false);
        obj.is_object() && has_args && name
    }

    // ---- interface ----
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                BlockState::Between => self.between(&mut out),
                BlockState::Reasoning => self.text(&mut out, EventKind::Reasoning),
                BlockState::Content => self.text(&mut out, EventKind::Content),
                BlockState::Name => self.name(&mut out),
                BlockState::Call | BlockState::LiteralCall => self.call(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// End of generation: flush what is held. A call cut off mid-way gets no "tool_call", and the arguments it
    /// streamed are closed into valid JSON; text that was only the start of a marker is text.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        match self.state {
            BlockState::Call => {
                let pending = std::mem::take(&mut self.buf); // at most the start of an end marker: not the call's
                if self.whole() {
                    self.start(&mut out);
                    self.stream_args(&mut out);
                    self.end_call(&mut out);
                } else if self.stream_tools && self.call.is_some() && self.started {
                    self.stream_args(&mut out);
                    let close = if self.streamed > 0 {
                        self.json.closer.clone()
                    } else {
                        "{}".to_string()
                    };
                    if !close.is_empty() {
                        if let Some(call) = self.call.clone() {
                            out.push(Event::with_call(EventKind::ToolArgs, close, Some(call)));
                        }
                    }
                } else if self
                    .call
                    .as_ref()
                    .map(|c| c.name.is_empty())
                    .unwrap_or(true)
                    && !self.started
                {
                    out.push(Event::content(format!("{TOOL_JSON}{}{pending}", self.raw)));
                }
                self.call = None;
            }
            BlockState::Name => {
                if !self.buf.trim().is_empty() {
                    out.push(Event::content(std::mem::take(&mut self.buf)));
                }
            }
            _ => {
                if !self.buf.is_empty() && self.buf != HEADER {
                    let kind = if self.state == BlockState::Reasoning {
                        EventKind::Reasoning
                    } else {
                        EventKind::Content
                    };
                    let text = if let Some(rest) = self.buf.strip_prefix(HEADER) {
                        rest.to_string()
                    } else {
                        std::mem::take(&mut self.buf)
                    };
                    out.push(Event::with_call(kind, text, None));
                }
            }
        }
        self.buf = String::new();
        out
    }
}

// ─── calls written as XML (serve/models/inkling2.py:277-545) ─────────────────────────────────────────────────────
