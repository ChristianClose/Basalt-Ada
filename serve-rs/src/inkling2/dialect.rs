#[allow(unused_imports)]
use super::*;

/// The block parser, and the XML-written calls of the answer text read as calls when the request offers tools. A
/// request that offers none (tool_choice "none" offers none) gets no calls in either notation.
pub struct Inkling2Parser {
    pub(super) blocks: Blocks,
    pub(super) xml: Option<XmlCalls>,
}

impl crate::output_parser::ReplyParserState for Inkling2Parser {
    fn state(&self) -> &'static str {
        match self.blocks.state {
            BlockState::Between => "between",
            BlockState::Reasoning => "reasoning",
            BlockState::Content => "content",
            BlockState::Name => "name",
            BlockState::Call => "call",
            BlockState::LiteralCall => "literal_call",
        }
    }
}

impl crate::output_parser::Parser for Inkling2Parser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // Inherent methods shadow trait methods of the same name, so this is the inherent `feed`.
        self.feed(delta)
    }
    fn finish(&mut self, _capped: bool) -> Vec<Event> {
        // Python's `finish()` takes no capped flag; the trait's `capped` is ignored.
        self.finish()
    }
    fn buf(&self) -> &str {
        &self.blocks.buf
    }
    fn is_base(&self) -> bool {
        // Python: `Inkling2Parser(_Blocks)` — standalone, not an OutputParser subclass.
        false
    }
}

impl Inkling2Parser {
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let mut names = IndexMap::new();
        for t in tools.unwrap_or(&[]) {
            if let Some(name) = t.get("name").and_then(Value::as_str) {
                if !name.is_empty() {
                    names.insert(name.to_string(), t.clone());
                }
            }
        }
        let xml = if names.is_empty() {
            None
        } else {
            Some(XmlCalls::new(names, stream_tools))
        };
        Self {
            blocks: Blocks::new(thinking, tools, stream_tools),
            xml,
        }
    }

    pub(super) fn through(&mut self, events: Vec<Event>, final_: bool) -> Vec<Event> {
        let xml = match self.xml.as_mut() {
            Some(xml) => xml,
            None => return events,
        };
        let mut out: Vec<Event> = Vec::new();
        for mut e in events {
            if e.kind == EventKind::Content {
                let text = std::mem::take(&mut e.text);
                out.extend(xml.push(&text, false));
            } else {
                // another kind of event ends the text before it
                out.extend(xml.push("", true));
                out.push(e);
            }
        }
        if final_ {
            out.extend(xml.push("", true));
        }
        out
    }

    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        let events = self.blocks.feed(delta);
        self.through(events, false)
    }

    pub fn finish(&mut self) -> Vec<Event> {
        let events = self.blocks.finish();
        self.through(events, true)
    }
}

// ─── the renderer (serve/models/inkling2.py:579-600) ─────────────────────────────────────────────────────────────

/// The pack's template, each tool result named after its call so its header names the tool: the server orders a
/// turn's results by their calls (when their ids allow it) and drops the ids, so the n-th result of a run answers the
/// turn's n-th call.
pub struct InklingRenderer {
    pub(super) inner: ChatTemplate,
    #[allow(dead_code)]
    pub(super) source: String,
}

impl InklingRenderer {
    pub fn new(source: &str) -> Result<Self, TemplateRequestError> {
        Ok(Self {
            inner: ChatTemplate::new(source)?,
            source: source.to_string(),
        })
    }

    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        let messages = messages.as_array().ok_or_else(|| TemplateRequestError {
            message: "messages must be a list".to_string(),
        })?;
        let mut out: Vec<Value> = Vec::new();
        let mut calls: Vec<Value> = Vec::new();
        let mut n = 0usize;
        for m in messages {
            let role = m.get("role").and_then(Value::as_str);
            if role == Some("tool") {
                let has_name = m.get("name").and_then(Value::as_str).is_some_and(|s| !s.is_empty());
                let has_id = m
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty());
                let mut m2 = m.as_object().cloned().unwrap_or_default();
                if !has_name && !has_id && n < calls.len() {
                    let name = calls[n]
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    if let Some(name) = name.filter(|s| !s.is_empty()) {
                        m2.insert("name".to_string(), Value::String(name));
                    }
                }
                out.push(Value::Object(m2));
                n += 1;
            } else {
                calls = if role == Some("assistant") {
                    m.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default()
                } else {
                    Vec::new()
                };
                n = 0;
                out.push(m.clone());
            }
        }
        self.inner
            .render(&Value::Array(out), tools, add_generation_prompt, kwargs)
    }
}

// ─── the tokenizer (serve/tests/test_inkling2_dialect.py:23-25) ──────────────────────────────────────────────────

/// One id per byte, and the dialect's tokens as specials: Python's `InkTokenizer(ByteTokenizer)`.
#[derive(Default)]
pub struct InkTokenizer;

impl InkTokenizer {
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        crate::text::byte_encode(text, parse_special, &[], &OWN_TOKENS)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        // Python's `ByteTokenizer.decode`: an id >= 256 is the special's UTF-8, an id < 256 is the single
        // byte `t`; the concatenation is UTF-8 decoded with invalid bytes replaced.
        let mut raw: Vec<u8> = Vec::new();
        for &t in ids {
            if t >= 256 {
                if let Some(s) = OWN_TOKENS.get((t - 256) as usize) {
                    raw.extend_from_slice(s.as_bytes());
                }
            } else {
                raw.push(t as u8);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

// ─── the dialect (serve/models/inkling2.py:603-649) ──────────────────────────────────────────────────────────────

/// The Inkling 2 dialect.
#[derive(Default)]
pub struct Inkling2;

impl Inkling2 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Inkling2.template`: the model's Jinja chat template.
    pub fn template(&self, source: &str) -> Result<InklingRenderer, TemplateRequestError> {
        InklingRenderer::new(source)
    }

    /// Python's `Inkling2.parser`.
    pub fn parser(&self, thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Inkling2Parser {
        Inkling2Parser::new(thinking, tools, stream_tools)
    }
}

impl Dialect for Inkling2 {
    /// Python's `Inkling2.parser`: the Inkling 2 reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Inkling2Parser::new(thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "inkling2"
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        &[END_TURN]
    }

    fn reasoning_close(&self) -> &'static str {
        END // a thinking block closes with its own end; the model opens the next block
    }

    fn answer_lead(&self) -> &'static str {
        HEADER // after a forced close, open the model turn; model picks text or tool call (#588)
    }

    fn reasoning_ban(&self) -> &'static str {
        THINK // ban <|content_thinking|> for the rest of the request so it cannot reopen thinking
    }

    fn call_newlines(&self) -> usize {
        0
    }

    fn image_pad(&self) -> &'static str {
        IMAGE_PAD
    }

    fn image_start(&self) -> &'static str {
        IMAGE
    }

    fn in_engine_vision(&self) -> bool {
        true // the engine's encoder reads the picture at its own size: no sidecar
    }

    fn thinks_in_blocks(&self) -> bool {
        true // the grammar guard lets its thinking blocks through, unless thinking is off
    }

    fn minimal_effort(&self) -> bool {
        true // the template's effort map has minimal (0.1)
    }

    fn none_effort(&self) -> bool {
        true // its none level (0.0) still opens a short thinking block: the level, not a ban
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

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the template takes it: the level names are the template's own; a number from 1 to
        // 100 is that many hundredths, at most 0.99. Python's `isinstance(level, int)` admits a JSON bool too.
        let as_int = level
            .as_i64()
            .or_else(|| level.as_u64().map(|u| u as i64))
            .or_else(|| level.as_bool().map(|b| i64::from(b)));
        if let Some(i) = as_int {
            let v = (i as f64) / 100.0;
            return Ok(json!(v.min(MAX_EFFORT)));
        }
        Ok(level.clone())
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        let mut out = kwargs.clone();
        // Python: `if out.pop("enable_thinking", True) is False: out["reasoning_effort"] = "none"`
        let enable_thinking = out
            .shift_remove("enable_thinking")
            .unwrap_or(Value::Bool(true));
        if enable_thinking == Value::Bool(false) {
            out.insert("reasoning_effort".to_string(), Value::String("none".to_string()));
        }
        // the template keeps every message's reasoning_content
        out.shift_remove("preserve_reasoning");
        out
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        let mut tags: IndexMap<String, String> = IndexMap::new();
        for (tag, mark) in crate::dialect::literal_tags(controls) {
            tags.insert(tag, mark);
        }
        for (k, tok) in OWN_TOKENS.iter().enumerate() {
            let mark = char::from_u32(MARK0 + k as u32)
                .expect("the marks stay inside the private-use plane")
                .to_string();
            tags.insert((*tok).to_string(), mark);
        }
        let mut out: Vec<(String, String)> = tags.into_iter().collect();
        out.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        out
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        match name {
            None => HEADER.to_string(),
            Some(name) => format!(
                "{HEADER}{name}{TOOL_JSON}{{\"name\":{},\"args\":",
                serde_json::to_string(name).expect("a string serialises")
            ),
        }
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        let _ = (times, rows); // the model reads no video
        String::new()
    }
}

// ─── tests (serve/tests/test_inkling2_dialect.py) ─────────────────────────────────────────────────────────────────
