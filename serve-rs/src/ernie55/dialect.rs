#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------- the dialect

/// Python's `Ernie55`: the ERNIE 5.5 Flash dialect. Implements [`Dialect`] directly; every method below
/// is the override the Python class makes, the rest are the base's.
#[derive(Default)]
pub struct Ernie55;

impl Ernie55 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Ernie55.template`: the pure-Python renderer — the supplied source is not read
    /// (`uses_template_source` is false). Infallible, unlike the Jinja-backed dialects'.
    pub fn template(&self, _source: &str) -> Ernie55Template {
        Ernie55Template
    }

    /// Python's `Ernie55.parser`: the model's own incremental parser.
    pub fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Ernie55Parser {
        Ernie55Parser::new(thinking, tools, stream_tools)
    }
}

impl Dialect for Ernie55 {
    /// Python's `Ernie55.parser`: the ERNIE 5.5 reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Ernie55Parser::new(thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "ernie55"
    }

    fn uses_template_source(&self) -> bool {
        false
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        // the end of a reply and the mask token
        &[END, MASK]
    }

    fn reasoning_close(&self) -> &'static str {
        THINK_END
    }

    fn forced_call_ends_reply(&self) -> bool {
        true
    }

    fn call_newlines(&self) -> usize {
        // the template writes the calls with nothing between
        0
    }

    fn caps(&self) -> Caps {
        // encoding_ernie.py: tools and several calls per turn, an effort of low/medium/high, a leading
        // system turn, and `preserve_thinking`.
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: true,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the template takes it: high, max and xhigh are the template's `high`,
        // everything else passes through. Python's `isinstance(level, int)` admits a bool too.
        let is_int = level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some();
        if is_int {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(match level {
            Value::String(text) if text == "high" || text == "max" || text == "xhigh" => {
                Value::String("high".to_string())
            }
            other => other.clone(),
        })
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        // The frontend's literal tags plus the dialect's own tokens (each marked from MARK0 in
        // `OWN_TOKENS` order; Python's `{**frontend.literal_tags(controls), **own}` — the own marks win);
        // then the whole thing sorts longest first.
        let mut tags: Vec<(String, String)> = crate::dialect::literal_tags(controls);
        for (k, token) in OWN_TOKENS.iter().enumerate() {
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
        // Python's Ernie55 does not override video_text: the base Dialect raises NotImplementedError.
        let _ = (times, rows);
        unimplemented!("Ernie55 has no video_text: the base Dialect raises NotImplementedError")
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        let head = format!("{CALL}\n<invoke name=\"");
        match name {
            // Python's `if name` — an empty name is falsy, like None.
            Some(name) if !name.is_empty() => format!("{head}{name}\">"),
            _ => head,
        }
    }
}

// ---------------------------------------------------------------- tests

impl crate::output_parser::ReplyParserState for Ernie55Parser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
}

impl crate::output_parser::Parser for Ernie55Parser {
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
