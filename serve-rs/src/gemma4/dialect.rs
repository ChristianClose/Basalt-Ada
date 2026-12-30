#[allow(unused_imports)]
use super::*;

/// The model's template, with three things done for it (Python's `_Renderer`). Each tool result is tied to its call:
/// the template names a result after the call whose id it carries, and the server drops the ids after ordering a
/// turn's results by their calls, so the n-th result of a run gets the id of the turn's n-th call (a call with no id
/// gets one made up). The server hands the template each tool as its bare function object; this template reads the
/// OpenAI wrapper around it. Every image the template writes as `<|image|>` becomes the block the model reads.
pub struct Gemma4Renderer {
    pub(super) inner: ChatTemplate,
    #[allow(dead_code)]
    pub(super) source: String,
}

impl Gemma4Renderer {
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
                let has_id = m.get("tool_call_id").is_some_and(is_truthy);
                if !has_id && n < calls.len() {
                    let mut m2 = m.as_object().cloned().unwrap_or_default();
                    let id = calls[n].get("id").cloned().unwrap_or(Value::Null);
                    m2.insert("tool_call_id".to_string(), id);
                    out.push(Value::Object(m2));
                } else {
                    out.push(m.clone());
                }
                n += 1;
            } else if role == Some("assistant") && m.get("tool_calls").is_some_and(is_truthy) {
                let tool_calls = m
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                calls = tool_calls
                    .iter()
                    .enumerate()
                    .map(|(k, c)| {
                        let mut c2 = c.as_object().cloned().unwrap_or_default();
                        let existing = c.get("id").cloned().unwrap_or(Value::Null);
                        let id = if is_truthy(&existing) {
                            existing
                        } else {
                            Value::String(format!("call_{k}"))
                        };
                        c2.insert("id".to_string(), id);
                        Value::Object(c2)
                    })
                    .collect();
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
        let wrapped: Option<Value> = match tools {
            Some(t) if t.as_array().is_some_and(|a| !a.is_empty()) => {
                let arr: Vec<Value> = t
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|tool| serde_json::json!({"type": "function", "function": tool}))
                    .collect();
                Some(Value::Array(arr))
            }
            other => other.cloned(),
        };
        let text = self
            .inner
            .render(&Value::Array(out), wrapped.as_ref(), add_generation_prompt, kwargs)?;
        Ok(text.replace(IMAGE_PAD, &format!("{IMAGE}{IMAGE_PAD}{IMAGE_END}")))
    }
}

// ─── the dialect ──────────────────────────────────────────────────────────────────────────────

/// The Gemma 4 dialect.
#[derive(Default)]
pub struct Gemma4;

impl Gemma4 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Gemma4.template`: the model's Jinja chat template, with the renderer's three adjustments.
    pub fn template(&self, source: &str) -> Result<Gemma4Renderer, TemplateRequestError> {
        Gemma4Renderer::new(source)
    }

    /// Python's `Gemma4.parser`.
    pub fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Gemma4Parser {
        Gemma4Parser::new(thinking, tools, stream_tools, false)
    }

    /// Python's `Gemma4.parser_for_prompt`: with a JSON grammar and thinking on, the model may open a thought channel
    /// or answer directly, so the reply opens thinking unless the prompt is already prefilled with the thought
    /// channel's opening.
    pub fn parser_for_prompt(
        &self,
        prompt: &crate::prompt::PromptText,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        grammar: Option<&Value>,
    ) -> Gemma4Parser {
        let wants_json = thinking
            && grammar
                .and_then(|g| g.get("kind"))
                .and_then(Value::as_str)
                .is_some_and(|k| k == "json_schema" || k == "json_object");
        if wants_json {
            let prefilled = prompt.text.ends_with(HEAD);
            Gemma4Parser::new(thinking, tools, stream_tools, !prefilled)
        } else {
            self.parser(thinking, tools, stream_tools)
        }
    }
}

impl Dialect for Gemma4 {
    /// Python's `Gemma4.parser`: the Gemma 4 reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Gemma4Parser::new(thinking, tools, stream_tools, false))
    }

    /// Python's `Gemma4.parser_for_prompt`: with a JSON grammar and thinking on, the reply may have already
    /// opened its thought channel (the template wrote HEAD after a tool result), so a JSON-looking first token
    /// stays reasoning until CLOSE.
    fn parser_for_prompt(
        &self,
        prompt: &crate::prompt::PromptText,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        grammar: Option<&Value>,
    ) -> Box<dyn crate::output_parser::Parser> {
        let wants_json = thinking
            && grammar
                .and_then(|g| g.get("kind"))
                .and_then(Value::as_str)
                .is_some_and(|k| k == "json_schema" || k == "json_object");
        if wants_json {
            let prefilled = prompt.text.ends_with(HEAD);
            Box::new(Gemma4Parser::new(thinking, tools, stream_tools, !prefilled))
        } else {
            Box::new(Gemma4Parser::new(thinking, tools, stream_tools, false))
        }
    }

    fn name(&self) -> &'static str {
        "gemma4"
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        // the turn's end, the end of text, and the wait for the calls' results
        &[END_TURN, EOS, RESPONSE]
    }

    fn reasoning_close(&self) -> &'static str {
        CLOSE
    }

    fn grammar_bans_thinking(&self) -> bool {
        true
    }

    fn call_newlines(&self) -> usize {
        // a call follows the thinking's close or the answer directly
        0
    }

    fn image_pad(&self) -> &'static str {
        IMAGE_PAD
    }

    fn image_start(&self) -> &'static str {
        IMAGE
    }

    fn in_engine_vision(&self) -> bool {
        true
    }

    fn caps(&self) -> Caps {
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: false,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the model takes it: every level thinks, `none` is the thinking switch's. Python's
        // `isinstance(level, int)` admits a bool too.
        let is_int = level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some();
        if is_int {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(level.clone())
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        // The template's thinking switch, on unless the request turned it off (the template's own default is off);
        // it has no levels. The template's `bos_token` too, which opens the prompt. The base renames
        // `preserve_reasoning` to the template's `preserve_thinking`.
        let mut out = kwargs.clone();
        if let Some(value) = out.shift_remove("preserve_reasoning") {
            out.insert("preserve_thinking".to_string(), value);
        }
        out.shift_remove("reasoning_effort");
        out.entry("enable_thinking".to_string())
            .or_insert(Value::Bool(true));
        out.insert("bos_token".to_string(), Value::String(BOS.to_string()));
        out
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        // The frontend's literal tags plus the dialect's own tokens (each marked from MARK0 in `OWN_TOKENS` order;
        // Python's `{**frontend.literal_tags(controls), **own}` — the own marks win a repeated tag); then the whole
        // thing sorts longest first.
        let mut tags: IndexMap<String, String> = IndexMap::new();
        for (tag, mark) in crate::dialect::literal_tags(controls) {
            tags.insert(tag, mark);
        }
        for (k, token) in OWN_TOKENS.iter().enumerate() {
            let mark = char::from_u32(MARK0 + k as u32)
                .expect("the dialect's marks stay inside the private-use plane")
                .to_string();
            tags.insert(token.to_string(), mark);
        }
        let mut result: Vec<(String, String)> = tags.into_iter().collect();
        result.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        result
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        // Gemma 4 reads no video (its `video_pad` is empty), so the base's NotImplementedError stands.
        let _ = (times, rows);
        unimplemented!("Gemma4 has no video_text: the base Dialect raises NotImplementedError")
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        format!(
            "{CALL}call:{}",
            match name {
                Some(name) if !name.is_empty() => format!("{name}{{"),
                _ => String::new(),
            }
        )
    }
}

// ─── tests ────────────────────────────────────────────────────────────────────────────────────

impl crate::output_parser::ReplyParserState for Gemma4Parser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Between => "between",
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
}

impl crate::output_parser::Parser for Gemma4Parser {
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
