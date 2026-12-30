#[allow(unused_imports)]
use super::*;

/// The pack's template, with the template's own `bos_token`, each tool result named after its call (the server orders
/// a turn's results by their calls and drops the ids, so the n-th result of a run answers the turn's n-th call), and
/// each call's arguments as an object (the template has no JSON parser). Python's `_Renderer`.
pub struct GlimmerRenderer {
    pub(super) inner: ChatTemplate,
    #[allow(dead_code)]
    pub(super) source: String,
}

impl GlimmerRenderer {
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
            let has_name = |map: &Map<String, Value>| {
                map.get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
            };
            if role == Some("tool") {
                let mut m2 = m.as_object().cloned().unwrap_or_default();
                if !has_name(&m2) && n < calls.len() {
                    let name = calls[n]
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    if let Some(name) = name.filter(|s| !s.is_empty()) {
                        m2.insert("name".to_string(), Value::String(name));
                    }
                }
                if !has_name(&m2) {
                    m2.insert("name".to_string(), Value::String("tool".to_string()));
                }
                out.push(Value::Object(m2));
                n += 1;
            } else if role == Some("assistant")
                && m
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty())
            {
                calls = Vec::new();
                let tool_calls = m.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
                for c in tool_calls {
                    let mut c2 = c.as_object().cloned().unwrap_or_default();
                    let mut fn2 = c.get("function").and_then(Value::as_object).cloned().unwrap_or_default();
                    if let Some(Value::String(arguments)) = fn2.get("arguments").cloned() {
                        // Python: `json.loads(arguments or "{}")`, keeping the string on a ValueError.
                        match serde_json::from_str::<Value>(if arguments.is_empty() { "{}" } else { &arguments }) {
                            Ok(parsed) => {
                                fn2.insert("arguments".to_string(), parsed);
                            }
                            Err(_) => {}
                        }
                    }
                    c2.insert("function".to_string(), Value::Object(fn2));
                    calls.push(Value::Object(c2));
                }
                let mut m2 = m.as_object().cloned().unwrap_or_default();
                m2.insert("tool_calls".to_string(), Value::Array(calls.clone()));
                n = 0;
                out.push(Value::Object(m2));
            } else {
                calls.clear();
                n = 0;
                out.push(m.clone());
            }
        }
        let mut kw = kwargs.clone();
        // Python hands the template a `strftime_now` lambda; minijinja takes no closures, so default the date here.
        // The template reads the day's date through `current_date` only, so this is equivalent.
        if !kw.get("current_date").is_some_and(|v| !v.is_null()) {
            kw.insert("current_date".to_string(), Value::String(today()));
        }
        kw.insert("bos_token".to_string(), Value::String(BOS.to_string()));
        self.inner
            .render(&Value::Array(out), tools, add_generation_prompt, &kw)
    }
}

/// Today's date as `YYYY-MM-DD` (the template's `strftime_now('%Y-%m-%d')`). Python uses the local day; the tests pin
/// `current_date`, so this UTC day is unobserved.
pub(super) fn today() -> String {
    let now = time::OffsetDateTime::now_utc();
    format!("{:04}-{:02}-{:02}", now.year(), now.month() as u8, now.day())
}

// ─── the dialect ──────────────────────────────────────────────────────────────────────────────────────────────────

/// The Muse Glimmer dialect.
#[derive(Default)]
pub struct MuseGlimmer;

impl MuseGlimmer {
    pub fn new() -> Self {
        Self
    }

    /// Python's `MuseGlimmer.template`: the model's Jinja chat template.
    pub fn template(&self, source: &str) -> Result<GlimmerRenderer, TemplateRequestError> {
        GlimmerRenderer::new(source)
    }

    /// Python's `MuseGlimmer.parser`.
    pub fn parser(&self, thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> GlimmerParser {
        GlimmerParser::new(thinking, tools, stream_tools)
    }

    /// Python's `MuseGlimmer.parser_for_prompt`: a parser whose `json_answer` follows the grammar.
    pub fn parser_for_prompt(
        &self,
        prompt: &Value,
        tokenizer: Option<&crate::tokenizer::Tokenizer>,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        grammar: Option<&Value>,
    ) -> GlimmerParser {
        let _ = (prompt, tokenizer);
        let mut parser = self.parser(thinking, tools, stream_tools);
        parser.json_answer = grammar
            .and_then(|g| g.get("kind"))
            .and_then(Value::as_str)
            .is_some_and(|k| k == "json_schema" || k == "json_object");
        parser
    }
}

impl Dialect for MuseGlimmer {
    /// Python's `MuseGlimmer.parser`: the Muse Glimmer reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(GlimmerParser::new(thinking, tools, stream_tools))
    }

    /// Python's `MuseGlimmer.parser_for_prompt`: a JSON grammar makes the reply a JSON answer
    /// (`json_answer`), which the parser then reports as such.
    fn parser_for_prompt(
        &self,
        prompt: &crate::prompt::PromptText,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        grammar: Option<&Value>,
    ) -> Box<dyn crate::output_parser::Parser> {
        let _ = prompt;
        let mut parser = GlimmerParser::new(thinking, tools, stream_tools);
        parser.json_answer = grammar
            .and_then(|g| g.get("kind"))
            .and_then(Value::as_str)
            .is_some_and(|k| k == "json_schema" || k == "json_object");
        Box::new(parser)
    }

    fn name(&self) -> &'static str {
        "museglimmer"
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        &[EOT, END_TEXT]
    }

    fn reasoning_close(&self) -> &'static str {
        // reasoning that reached its budget ends its message; the next message opens and the model names its recipient
        "<|eom|><|start|>assistant" // EOM + START + ROLE
    }

    fn reasoning_wrap_up(&self) -> &'static str {
        "\n\nI have thought about this long enough; time to give my answer.<|eom|><|start|>assistant"
    }

    fn answer_lead(&self) -> &'static str {
        ""
    }

    fn call_newlines(&self) -> usize {
        0
    }

    fn image_pad(&self) -> &'static str {
        IMAGE_PAD
    }

    fn image_start(&self) -> &'static str {
        ""
    }

    fn video_pad(&self) -> &'static str {
        VIDEO_PAD
    }

    fn video_marker(&self) -> &'static str {
        VIDEO_PAD
    }

    fn in_engine_vision(&self) -> bool {
        true
    }

    fn vision_layers_key(&self) -> &'static str {
        "museglimmer.vision.block_count"
    }

    fn none_effort(&self) -> bool {
        true
    }

    fn closes_message_for_call(&self) -> bool {
        true
    }

    fn marked_controls(&self) -> &'static [&'static str] {
        &[START, MESSAGE, EOM, EOT]
    }

    fn late_system(&self) -> bool {
        true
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
        // The frontend's level as the template takes it: low, medium and high are its own, max is its xhigh; a number
        // is the level of the nearest reasoning strength (8, 32, 256, 512). Python's `isinstance(level, int)` admits
        // a JSON bool too.
        let is_int = level.is_boolean() || level.is_i64() || level.is_u64();
        if is_int {
            let number: i64 = if let Some(b) = level.as_bool() {
                i64::from(b)
            } else {
                level.as_i64().unwrap_or(0)
            };
            let nearest = EFFORTS
                .iter()
                .min_by_key(|(_, strength)| (strength - number).abs())
                .map(|(name, _)| *name)
                .unwrap_or("low");
            return Ok(Value::String(nearest.to_string()));
        }
        if let Value::String(text) = level {
            if text == "max" || text == "xhigh" {
                return Ok(Value::String("xhigh".to_string()));
            }
            if text == "none" || text == "minimal" {
                return Ok(Value::String("low".to_string()));
            }
        }
        Ok(level.clone())
    }

    fn openai_to_messages(&self, req: &Value) -> Result<(Vec<Value>, Option<Vec<Value>>, Value), String> {
        let (messages, tools, mut kwargs) = crate::frontend::openai_to_messages(req, self.late_system())?;
        let current = req
            .get("chat_template_kwargs")
            .and_then(|v| v.get("current_date"));
        if let Some(current) = current.filter(|v| !v.is_null()) {
            // This value goes straight into the system message. Accept only a calendar date.
            let text = current.as_str().ok_or_else(|| {
                "chat_template_kwargs.current_date must be a date in YYYY-MM-DD format".to_string()
            })?;
            if !is_calendar_date(text) {
                return Err(
                    "chat_template_kwargs.current_date must be a date in YYYY-MM-DD format".to_string()
                );
            }
            let obj = kwargs
                .as_object_mut()
                .ok_or_else(|| "template kwargs must be an object".to_string())?;
            obj.insert("current_date".to_string(), Value::String(text.to_string()));
        }
        let tools = tools.map(|v| v.as_array().cloned().unwrap_or_default());
        Ok((messages, tools, kwargs))
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        // The template has no switch that turns the reasoning off: off is its lowest strength.
        let mut out = kwargs.clone();
        let enable = out.shift_remove("enable_thinking").unwrap_or(Value::Bool(true));
        if enable == Value::Bool(false) {
            out.insert("reasoning_effort".to_string(), Value::String("low".to_string()));
        }
        // the template keeps every message's reasoning_content
        out.shift_remove("preserve_reasoning");
        out
    }

    fn format_kwargs(&self, response_format: &Value) -> Map<String, Value> {
        // A json_schema format goes to the template, which states its schema in the system message.
        let kind = response_format.get("type").and_then(Value::as_str);
        if kind == Some("json_schema") {
            let mut out = Map::new();
            out.insert("response_format".to_string(), response_format.clone());
            out
        } else {
            Map::new()
        }
    }

    fn image_ids(&self, tok: &dyn crate::service_core::EncodeView, pad: u32, rows: usize) -> Vec<u32> {
        // One picture as MuseGlimmerProcessor writes it in place of the template's <|patch|>: <|image_start|>, a
        // <|patch|> per row, <|image_end|>. Python indexes `[0]` of each encode, which raises on an empty encode;
        // a missing boundary is dropped here instead — the encode view yields an empty run for one, too.
        let start = tok.encode(IMAGE_START, true, &[], &[]).into_iter().next();
        let end = tok.encode(IMAGE_END, true, &[], &[]).into_iter().next();
        let mut out: Vec<u32> = Vec::with_capacity(rows + 2);
        if let Some(start) = start {
            out.push(start);
        }
        out.extend(std::iter::repeat(pad).take(rows));
        if let Some(end) = end {
            out.push(end);
        }
        out
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        let mut out = String::from(VID_START);
        for (i, t) in times.iter().enumerate() {
            if i > 0 {
                out.push_str(VID_SEP);
            }
            out.push_str(&format!("Time: {t:.1}s"));
            out.push_str(&VIDEO_PAD.repeat(rows));
        }
        out.push_str(VID_END);
        out
    }

    fn control_mark(&self, tag: &str) -> String {
        own_mark(tag).to_string()
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        // the template breaks "<|", "<image>" and "<video>" in every text ("< |", "< video>") to keep it from reading
        // as a marker; marked, they are encoded as text anyway, and code and HTML arrive as they were written.
        // Python's `{**frontend.literal_tags(controls), **own}` — the own marks win a repeated tag — then longest-first.
        let mut tags: IndexMap<String, String> = IndexMap::new();
        for (tag, mark) in crate::dialect::literal_tags(controls) {
            tags.insert(tag, mark);
        }
        for (k, token) in OWN_TOKENS
            .iter()
            .chain(["<|", "<image>", "<video>"].iter())
            .enumerate()
        {
            let mark = char::from_u32(MARK0 + k as u32)
                .expect("the dialect's marks stay inside the private-use plane")
                .to_string();
            tags.insert(token.to_string(), mark);
        }
        let mut result: Vec<(String, String)> = tags.into_iter().collect();
        result.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        result
    }

    /// Python's `MuseGlimmer.forced_opening`: after the prompt's (or a closed reasoning's) `<|start|>assistant`, the
    /// header of a message to the tool.
    fn forced_opening(&self, name: Option<&str>) -> String {
        match name {
            None => " to=".to_string(),
            Some(name) => format!(" to={name}{MESSAGE}{CALLS}\n<atem:invoke name=\"{name}\">\n"),
        }
    }

    fn answer_lead_for(&self, tools: Option<&[Value]>) -> String {
        // without tools the only answer recipient is user; with tools the model still chooses user, commentary, or a tool
        match tools {
            Some(t) if !t.is_empty() => String::new(),
            _ => format!(" to=user{MESSAGE}"),
        }
    }
}

/// Python's `date.fromisoformat(current).isoformat() == current`: a `YYYY-MM-DD` calendar date that round-trips.
pub(super) fn is_calendar_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    let (Some(y), Some(mo), Some(d)) = (
        text.get(0..4).and_then(|s| s.parse::<i32>().ok()),
        text.get(5..7).and_then(|s| s.parse::<u32>().ok()),
        text.get(8..10).and_then(|s| s.parse::<u32>().ok()),
    ) else {
        return false;
    };
    if !text.chars().all(|c| c.is_ascii_digit() || c == '-') {
        return false;
    }
    if !(1..=12).contains(&mo) || d < 1 || d > days_in_month(y, mo) {
        return false;
    }
    // Re-serialise and compare, as Python's `date.fromisoformat(...).isoformat()` does.
    format!("{y:04}-{mo:02}-{d:02}") == text
}

pub(super) fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}
