#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------- the dialect

/// Python's `Glm5Next`: the GLM-5.3-Flash dialect. Implements [`Dialect`] directly (it composes
/// nothing); every method below is the override the Python class makes, the rest are the base's.
#[derive(Default)]
pub struct Glm5Next;

impl Glm5Next {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Glm5Next.template`: the plain chat-template renderer — no tool wrapping, unlike
    /// Qwen's `_Renderer`.
    pub fn template(&self, source: &str) -> Result<ChatTemplate, TemplateRequestError> {
        ChatTemplate::new(source)
    }

    /// Python's `Glm5Next.parser`: the model's own incremental parser.
    pub fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> GlmParser {
        GlmParser::new(thinking, tools, stream_tools)
    }
}

impl Dialect for Glm5Next {
    /// Python's `Glm5Next.parser`: the GLM reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(GlmParser::new(thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "glm5next"
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        // generation_config.json's eos ids: the end of a reply and the two role tokens that open
        // the next turn when the model stops speaking
        &[END_OF_TEXT, USER_TURN, OBSERVATION_TURN]
    }

    fn reasoning_close(&self) -> &'static str {
        // closes a <think> the model left open
        THINK_END
    }

    fn call_newlines(&self) -> usize {
        // one newline between the answer and the first call, none inside
        1
    }

    fn image_pad(&self) -> &'static str {
        IMAGE_PAD
    }

    fn image_start(&self) -> &'static str {
        IMAGE_START
    }

    fn video_pad(&self) -> &'static str {
        VIDEO_PAD
    }

    fn video_marker(&self) -> &'static str {
        VIDEO_MARKER
    }

    fn caps(&self) -> Caps {
        // chat_template.jinja: tools and several calls per turn, a leading system turn, and a
        // `reasoning_effort` of only `low` and `high`. Its `clear_thinking` switches the thinking of
        // turns before the last user one; there is no thinking switch.
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: true,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as this template names it: it knows only `low` and `high`, `max` is
        // its own default, and a numbered budget splits the way the frontend's automatic effort does.
        // Python's `isinstance(level, int)` admits a bool too (isinstance(True, int)).
        let as_int: Option<i64> = match level.as_bool() {
            Some(b) => Some(b as i64),
            None => level.as_i64().or_else(|| level.as_u64().map(|u| u as i64)),
        };
        if let Some(budget) = as_int {
            return Ok(Value::String(if budget <= EFFORT_LOW_BUDGET {
                "low".to_string()
            } else {
                "high".to_string()
            }));
        }
        let mapped = match level.as_str() {
            Some("minimal") | Some("low") => "low",
            Some("medium") | Some("high") => "high",
            Some("max") => "max",
            _ => {
                return Err(format!(
                    "unknown reasoning effort {}",
                    py_repr(level)
                ))
            }
        };
        Ok(Value::String(mapped.to_string()))
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        // `preserve_reasoning` (keep earlier turns' thinking) is this template's `clear_thinking`,
        // inverted; the renamed key is appended last, as Python's `out.pop` + re-insert does.
        if !kwargs.contains_key("preserve_reasoning") {
            return kwargs.clone();
        }
        let mut out = kwargs.clone();
        if let Some(value) = out.shift_remove("preserve_reasoning") {
            out.insert(
                "clear_thinking".to_string(),
                Value::Bool(!is_truthy(&value)),
            );
        }
        out
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        crate::dialect::literal_tags(controls)
    }

    fn video_text(&self, times: &[f64], _rows: usize) -> String {
        // the template's emit_video() writes one group's marker; each group keeps its own time
        // ahead of it (the row count is this model's own, not the marker's)
        let marker = self.video_marker();
        times
            .iter()
            .map(|t| format!("<{t:.1} seconds>{marker}"))
            .collect()
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        // The template's own form, tight: the engine replays its tool grammar over these tokens
        // before the model is asked, and that grammar is built from the adapter's ToolForm, which
        // puts nothing between the opening, the name and the first <arg_key>.
        match name {
            Some(name) if !name.is_empty() => format!("{CALL}{name}{KEY}"),
            _ => CALL.to_string(),
        }
    }
}

// ---------------------------------------------------------------- tests

/// Python's `GlmParser` keeps its state as the strings "reasoning" / "content" / "call"; the Rust
/// parser uses a `State` enum, so this maps it back to those exact names (what `run` compares
/// against).
impl ReplyParserState for GlmParser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
}

impl Parser for GlmParser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // Inherent methods shadow trait methods of the same name, so this is the inherent `feed`.
        self.feed(delta)
    }
    fn finish(&mut self, _capped: bool) -> Vec<Event> {
        // GlmParser's `finish` takes no `capped` flag (Python's `finish()`); the trait's `capped`
        // is ignored, mirroring that the standalone parser has no capped finish.
        self.finish()
    }
    fn buf(&self) -> &str {
        &self.buf
    }
    fn is_base(&self) -> bool {
        // Python: `isinstance(GlmParser(...), OutputParser)` — it is a standalone parser.
        false
    }
}
