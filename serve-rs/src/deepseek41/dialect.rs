#[allow(unused_imports)]
use super::*;

/// The DeepSeek-V4.1 dialect.
#[derive(Default)]
pub struct DeepSeek41;

impl DeepSeek41 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `DeepSeek41.template`: there is no Jinja source; the encoder renders.
    pub fn template(&self, _source: &str) -> DeepseekTemplate {
        DeepseekTemplate
    }

    /// Python's `DeepSeek41.parser`.
    pub fn parser(&self, thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> DeepseekParser {
        DeepseekParser::new(thinking, tools, stream_tools)
    }
}

impl Dialect for DeepSeek41 {
    /// Python's `DeepSeek41.parser`: the DeepSeek 4.1 reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(DeepseekParser::new(thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "deepseek41"
    }

    fn uses_template_source(&self) -> bool {
        false
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        &[EOS]
    }

    fn reasoning_close(&self) -> &'static str {
        "\n</think>"
    }

    fn forced_call_ends_reply(&self) -> bool {
        true
    }

    fn nothink_lead(&self) -> &'static str {
        CALLS_GAP
    }

    fn image_pad(&self) -> &'static str {
        enc::IMAGE_PLACEHOLDER
    }

    fn image_start(&self) -> &'static str {
        ""
    }

    fn in_engine_vision(&self) -> bool {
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

    /// Python's `DeepSeek41.effort_level`: the encoder takes the frontend's level as it is.
    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        Ok(level.clone())
    }

    /// Python's `DeepSeek41.template_kwargs`: `preserve_reasoning` becomes the encoder's `drop_thinking`.
    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        if !kwargs.contains_key("preserve_reasoning") {
            return kwargs.clone();
        }
        let mut out = kwargs.clone();
        if let Some(preserve) = out.shift_remove("preserve_reasoning") {
            out.insert("drop_thinking".to_string(), Value::Bool(!enc::py_truthy(&preserve)));
        }
        out
    }

    /// Python's `DeepSeek41.literal_tags`: the frontend's literal tags plus the DSML marker, longest first.
    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        let mut tags = crate::dialect::literal_tags(controls);
        tags.push((enc::DSML_TOKEN.to_string(), DSML_MARK.to_string()));
        tags.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        tags
    }

    fn video_text(&self, _times: &[f64], _rows: usize) -> String {
        // Python's DeepSeek41 does not override video_text: the base raises NotImplementedError.
        unimplemented!("DeepSeek41 has no video protocol")
    }

    /// Python's `DeepSeek41.forced_opening`: the text that opens a call to a tool for a forced tool choice.
    fn forced_opening(&self, name: Option<&str>) -> String {
        let mut head = String::with_capacity(64);
        head.push_str(CALLS_START);
        head.push('\n');
        head.push_str(INVOKE_START);
        head.push_str(" name=\"");
        if let Some(name) = name {
            head.push_str(name);
            head.push_str("\">\n");
        }
        head
    }
}

/// Python's `DeepseekParser` keeps `state` as the strings "reasoning" / "content" / "call"; the
/// Rust parser does the same, so this returns it directly.
impl crate::output_parser::ReplyParserState for DeepseekParser {
    fn state(&self) -> &'static str {
        self.state
    }
}

impl crate::output_parser::Parser for DeepseekParser {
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
        // Python: `isinstance(DeepseekParser(...), OutputParser)` — a standalone parser.
        false
    }
}
