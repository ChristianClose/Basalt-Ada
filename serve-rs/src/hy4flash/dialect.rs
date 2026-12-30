#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------- the dialect

/// Python's `Hy4Flash`: the Hy4-flash dialect. Implements [`Dialect`] directly (it composes nothing).
pub struct Hy4Flash {
    /// The template's tokens for the suffix it was built (or `template()`d) with.
    pub tags: Tags,
    // Leaked `&'static` views for the Dialect trait's `&'static` accessors: the tokens are suffix-dynamic, so
    // they are leaked once per construction/`template()` and handed out as `&'static` (Python's `_tokens`).
    pub(super) stop_texts: &'static [&'static str],
    pub(super) reasoning_close: &'static str,
    pub(super) image_pad: &'static str,
    pub(super) image_start: &'static str,
}

impl Hy4Flash {
    /// Python's `Hy4Flash()`: the official suffix.
    pub fn new() -> Self {
        Self::with_suffix(OFFICIAL_SUFFIX)
    }

    /// Build the dialect for one token suffix.
    pub fn with_suffix(suffix: &str) -> Self {
        let mut d = Hy4Flash {
            tags: Tags::new(suffix),
            stop_texts: &[],
            reasoning_close: "",
            image_pad: "",
            image_start: "",
        };
        d.leak_tokens();
        d
    }

    /// Python's `_tokens`: the reply's turn-end, thinking close and image tokens follow the template's own.
    pub(super) fn leak_tokens(&mut self) {
        let end: &'static str = Box::leak(self.tags.end.clone().into_boxed_str());
        let think_end: &'static str = Box::leak(self.tags.think_end.clone().into_boxed_str());
        let image_pad: &'static str = Box::leak(self.tags.image_pad.clone().into_boxed_str());
        let image_start: &'static str = Box::leak(self.tags.image_start.clone().into_boxed_str());
        self.stop_texts = Box::leak(vec![end].into_boxed_slice());
        self.reasoning_close = think_end;
        self.image_pad = image_pad;
        self.image_start = image_start;
    }

    /// Python's `Hy4Flash.template`: read the suffix the template names, then the plain chat-template renderer.
    pub fn template(&mut self, source: &str) -> Result<ChatTemplate, TemplateRequestError> {
        let suffix = suffix_of(source).map_err(|message| TemplateRequestError { message })?;
        self.tags = Tags::new(&suffix);
        self.leak_tokens();
        ChatTemplate::new(source)
    }

    /// Python's `Hy4Flash.parser`: the model's own incremental parser.
    pub fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Hy4Parser {
        Hy4Parser::new(&self.tags, thinking, tools, stream_tools)
    }
}

impl Dialect for Hy4Flash {
    /// Python's `Hy4Flash.parser`: the HY4 reply parser (carries the dialect's literal tags).
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Hy4Parser::new(&self.tags, thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "hy4flash"
    }

    fn in_engine_vision(&self) -> bool {
        // the encoder places its rows by the model's own grid (a newline column per line): no sidecar
        true
    }

    fn call_newlines(&self) -> usize {
        // the template writes the answer and the calls with nothing between
        0
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        self.stop_texts
    }

    fn reasoning_close(&self) -> &'static str {
        self.reasoning_close
    }

    fn image_pad(&self) -> &'static str {
        self.image_pad
    }

    fn image_start(&self) -> &'static str {
        self.image_start
    }

    fn caps(&self) -> Caps {
        // chat_template.jinja: tools and several calls per turn, an effort of no_think/high/max, a leading system
        // turn, and `preserved_thinking`.
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: true,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the template takes it: `no_think` is the thinking switch's, `max` is its own,
        // and every other level is `high`. Python's `isinstance(level, int)` admits a bool too.
        let is_int = level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some();
        if is_int {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(Value::String(match level {
            Value::String(text) if text == "max" => "max".to_string(),
            _ => "high".to_string(),
        }))
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        // `enable_thinking` false is the template's `reasoning_effort: no_think`; `preserve_reasoning` (keep
        // earlier turns' thinking) is the template's `preserved_thinking`. Each renamed key is appended last.
        let mut out = kwargs.clone();
        let enable = out
            .shift_remove("enable_thinking")
            .unwrap_or(Value::Bool(true));
        if enable == Value::Bool(false) {
            out.insert(
                "reasoning_effort".to_string(),
                Value::String("no_think".to_string()),
            );
        }
        if let Some(value) = out.shift_remove("preserve_reasoning") {
            out.insert("preserved_thinking".to_string(), value);
        }
        out
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        // The frontend's literal tags plus the dialect's own tokens (each marked from MARK0 in `tags.all()`
        // order); a repeated tag keeps the dialect's own mark, then the whole thing sorts longest first.
        let mut tags: Vec<(String, String)> = crate::dialect::literal_tags(controls);
        for (k, token) in self.tags.all().iter().enumerate() {
            let mark = char::from_u32(MARK0 + k as u32)
                .expect("the dialect's marks stay inside the private-use plane")
                .to_string();
            tags.retain(|(tag, _)| tag != token);
            tags.push((token.to_string(), mark));
        }
        tags.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        tags
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        // Python's Hy4-flash does not override video_text: the base Dialect raises NotImplementedError.
        let _ = (times, rows);
        unimplemented!("Hy4-flash has no video_text: the base Dialect raises NotImplementedError")
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        format!("{}{}{}", self.tags.calls, self.tags.call, name.unwrap_or(""))
    }
}

// ---------------------------------------------------------------- tests

impl crate::output_parser::ReplyParserState for Hy4Parser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
}

impl crate::output_parser::Parser for Hy4Parser {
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
