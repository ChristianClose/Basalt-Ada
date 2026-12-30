#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------- the dialect

/// Python's `Mistral5`.
#[derive(Debug, Default)]
pub struct Mistral5;

impl Mistral5 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Mistral5.template`: the instruct tokenizer's own renderer (no Jinja source).
    pub fn template(&self) -> Mistral5Template {
        Mistral5Template
    }

    /// Python's `Mistral5.parser`: the reply parser reads the Detokenizer's marks for its two
    /// control IDs.
    pub fn parser(&self, thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Mistral5Parser {
        Mistral5Parser::new(thinking, tools, stream_tools, true)
    }
}

impl Dialect for Mistral5 {
    /// Python's `Mistral5.parser`: the Mistral 5 reply parser. Its `tools` is accepted and unused (as in
    /// Python), so `None` rides along; `marked` selects the Detokenizer's private-use marks.
    fn parser(
        &self,
        thinking: bool,
        _tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Mistral5Parser::new(thinking, None, stream_tools, true))
    }

    fn name(&self) -> &'static str {
        "mistral5"
    }

    fn uses_template_source(&self) -> bool {
        false
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        &[EOS]
    }

    fn reasoning_close(&self) -> &'static str {
        THINK_END
    }

    fn reasoning_ban(&self) -> &'static str {
        THINK
    }

    fn call_newlines(&self) -> usize {
        // the template writes the calls with nothing between
        0
    }

    fn image_pad(&self) -> &'static str {
        IMAGE
    }

    fn image_start(&self) -> &'static str {
        // every [IMG] the template writes is a picture: the server expands it to its rows
        ""
    }

    fn in_engine_vision(&self) -> bool {
        true
    }

    fn vision_layers_key(&self) -> &'static str {
        "mistral5.vision.block_count"
    }

    fn none_effort(&self) -> bool {
        // thinking off renders as the lowest level, and the model still opens its block
        true
    }

    fn capped_finish(&self) -> bool {
        true
    }

    fn late_system(&self) -> bool {
        // the instruct tokenizer writes a system prompt wherever the conversation holds one
        true
    }

    fn marked_controls(&self) -> &'static [&'static str] {
        &[CALL, ARGS]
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
        // The frontend's level as the settings name it: low, high (also medium, the release's
        // default) and max. Python's `isinstance(level, int)` admits a bool too.
        let is_int = level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some();
        if is_int {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(match level {
            Value::String(text) => match text.as_str() {
                "minimal" | "low" => Value::String("low".to_string()),
                "medium" | "high" => Value::String("high".to_string()),
                "xhigh" | "max" => Value::String("max".to_string()),
                other => Value::String(other.to_string()),
            },
            other => other.clone(),
        })
    }

    fn format_kwargs(&self, response_format: &Value) -> Map<String, Value> {
        // The schema the settings state for a JSON response format: the request's own, or any
        // object or array. Python's `response_format["json_schema"]["schema"]` raises KeyError on
        // a json_schema format without one; this panics, the counterpart of an uncaught one.
        let kind = if response_format.is_object() {
            response_format.get("type").and_then(Value::as_str)
        } else {
            None
        };
        let mut out = Map::new();
        match kind {
            Some("json_schema") => {
                let schema = response_format
                    .get("json_schema")
                    .and_then(|js| js.get("schema"))
                    .expect("a json_schema response format without a schema")
                    .clone();
                out.insert("json_schema".to_string(), schema);
            }
            Some("json_object") => {
                out.insert("json_schema".to_string(), json_value_schema());
            }
            _ => {}
        }
        out
    }

    fn control_mark(&self, tag: &str) -> String {
        match tag {
            CALL => CALL_MARK.to_string(),
            ARGS => ARGS_MARK.to_string(),
            other => panic!("control_mark: {other} is not a marked control"),
        }
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        crate::dialect::literal_tags(controls)
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        match name {
            Some(name) => format!("{CALL}{name}{ARGS}"),
            None => CALL.to_string(),
        }
    }

    fn video_text(&self, _times: &[f64], _rows: usize) -> String {
        // Python's Mistral5 does not override video_text: the base raises NotImplementedError.
        unimplemented!("Mistral5 has no video protocol")
    }
}

impl crate::output_parser::ReplyParserState for Mistral5Parser {
    fn state(&self) -> &'static str {
        match self.state {
            ParserState::Content => "content",
            ParserState::Reasoning => "reasoning",
            ParserState::Call => "call",
        }
    }
}

impl crate::output_parser::Parser for Mistral5Parser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // Inherent methods shadow trait methods of the same name, so this is the inherent `feed`.
        self.feed(delta)
    }
    fn finish(&mut self, capped: bool) -> Vec<Event> {
        self.finish(capped)
    }
    fn buf(&self) -> &str {
        &self.buf
    }
    fn is_base(&self) -> bool {
        // Python: a standalone parser, not an OutputParser subclass.
        false
    }
}
