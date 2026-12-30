//! The Qwen dialect — a port of `serve/models/qwen.py`. Every Qwen model's dialect (the MoE
//! Flash-Next and the dense hybrids): the model's Jinja chat template and `<tool_call><function=...>`
//! calls.
//!
//! Python's `Qwen4` subclasses `Qwen`; here `Qwen4` (`crate::qwen4`) COMPOSES a `Qwen` and delegates
//! the behaviour it inherits to it, the counterpart of Python's `super()` calls. The inherited
//! methods (`stop_texts`, `video_pad`, `video_marker`, `caps`, `grammar_bans_thinking`,
//! `forced_opening`, `literal_tags`, and the base of `video_text`) are therefore read off `self.base`
//! there rather than redefined.
//!
//! Staged module: `Qwen`, [`QwenRenderer`] and [`crate::dialect::dialect_for`] are ahead of their
//! consumer — the service layer (p4-router-service) picks a dialect and renders/parses through it —
//! so the dead-code warnings they would raise are owned by that task.

// TODO(p4-router-service): the service holds the dialect `dialect_for` selects and drives it.
#![allow(dead_code)]

use serde_json::{Map, Value};

use crate::chat_template::{ChatTemplate, TemplateRequestError};
use crate::dialect::{Caps, Dialect};
use crate::output_parser::OutputParser;
use crate::qwen4::IM_END;
use crate::tokenizer::Tokenizer;
use crate::tool_calls::CALL_START;

// ---------------------------------------------------------------- the Qwen renderer

/// Python's `_Renderer`: a [`ChatTemplate`] that wraps bare tool functions in the OpenAI
/// `{"type": "function", "function": <tool>}` envelope. The Qwen Jinja template serializes OpenAI
/// tool objects; the frontend supplies bare functions, so each is wrapped here before rendering.
pub struct QwenRenderer {
    inner: ChatTemplate,
}

impl QwenRenderer {
    /// Python's `_Renderer(source)`: the inherited `ChatTemplate` construction.
    pub fn new(source: &str) -> Result<Self, TemplateRequestError> {
        Ok(Self {
            inner: ChatTemplate::new(source)?,
        })
    }

    /// Python's `_Renderer.render`: wrap the tools, then render. A tool that already carries the
    /// `{"type": "function", "function": {...}}` shape is passed through; a bare function is wrapped.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        let tools = tools.map(|t| wrap_openai_tools(t.clone()));
        self.inner
            .render(messages, tools.as_ref(), add_generation_prompt, kwargs)
    }
}

/// `_Renderer.render`'s tool wrapping, as a pure value transform: an array element that is not
/// already `{"type": "function", "function": <object>}` becomes that envelope around itself.
fn wrap_openai_tools(tools: Value) -> Value {
    let Some(items) = tools.as_array() else {
        return tools;
    };
    Value::Array(
        items
            .iter()
            .map(|tool| {
                let already_wrapped = tool.get("type").and_then(Value::as_str) == Some("function")
                    && matches!(tool.get("function"), Some(field) if field.is_object());
                if already_wrapped {
                    tool.clone()
                } else {
                    serde_json::json!({ "type": "function", "function": tool })
                }
            })
            .collect(),
    )
}

// ---------------------------------------------------------------- the Qwen dialect

/// Python's `Qwen`: every Qwen model's dialect. `native_high`/`native_medium` are Python's
/// `_native_high`/`_native_medium`, set by [`Qwen::template`] from the supplied template's source;
/// they select the effort vocabulary the loaded template understands (see [`Dialect::effort_level`]).
#[derive(Default)]
pub struct Qwen {
    native_high: bool,
    native_medium: bool,
}

impl Qwen {
    pub fn new() -> Self {
        Self::default()
    }

    /// Python's `Qwen.template`: read the template's effort vocabulary off its source, and hand back
    /// a renderer that wraps bare tools. A template mentioning `'high'`/`"high"` has a native high
    /// level; one mentioning `'medium'`/`"medium"` has a native medium level.
    pub fn template(&mut self, source: &str) -> Result<QwenRenderer, TemplateRequestError> {
        self.native_high = source.contains("'high'") || source.contains("\"high\"");
        self.native_medium = source.contains("'medium'") || source.contains("\"medium\"");
        QwenRenderer::new(source)
    }

    /// Python's `Qwen.parser`: the base incremental output parser.
    pub fn parser(&self, thinking: bool, tools: &[Value], stream_tools: bool) -> OutputParser {
        OutputParser::new(thinking, tools, stream_tools)
    }

    /// Python's `Qwen.parser_for_prompt`: a parser for a rendered prompt. Some templates may have
    /// already opened the reasoning channel, but the base parser starts where the prompt left off, so
    /// this is just [`Qwen::parser`]. (`prompt`/`tokenizer` are the Python signature's; the base
    /// ignores them, as does Python.)
    pub fn parser_for_prompt(
        &self,
        prompt: &str,
        tokenizer: &Tokenizer,
        thinking: bool,
        tools: &[Value],
        stream_tools: bool,
    ) -> OutputParser {
        let _ = (prompt, tokenizer);
        self.parser(thinking, tools, stream_tools)
    }
}

impl Dialect for Qwen {
    fn name(&self) -> &'static str {
        "qwen"
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        &[IM_END, "<|endoftext|>"]
    }

    fn reasoning_close(&self) -> &'static str {
        "\n</think>\n\n"
    }

    fn reasoning_wrap_up(&self) -> &'static str {
        "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
    }

    fn effort_turn(&self) -> &'static str {
        "<|im_start|>system\n{}<|im_end|>\n"
    }

    fn video_pad(&self) -> &'static str {
        "<|video_pad|>"
    }

    fn video_marker(&self) -> &'static str {
        "<|vision_start|><|video_pad|><|vision_end|>"
    }

    fn grammar_bans_thinking(&self) -> bool {
        // a prompt with thinking off already holds its <think></think>
        true
    }

    fn caps(&self) -> Caps {
        // chat_template.jinja: tools and several calls per turn, the efforts xhigh/medium/low, a
        // leading system turn, and `preserve_thinking`.
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: true,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // Map frontend effort names to the loaded template's effort vocabulary.
        if level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some() {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                crate::qwen4::py_repr(level)
            ));
        }
        if self.native_high {
            return Ok(match level {
                Value::String(text) if text == "max" => Value::String("xhigh".to_string()),
                Value::String(text) if text == "medium" && !self.native_medium => {
                    Value::String("high".to_string())
                }
                other => other.clone(),
            });
        }
        // The base's mapping: high and max become xhigh, everything else passes through.
        Ok(match level {
            Value::String(text) if text == "high" || text == "max" => {
                Value::String("xhigh".to_string())
            }
            other => other.clone(),
        })
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        crate::dialect::literal_tags(controls)
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        // Qwen3-VL's processor at the model's release replaces the whole marker: per group "<t
        // seconds>", then the group's pads between its own start and end.
        let pads = self.video_pad().repeat(rows);
        times
            .iter()
            .map(|t| format!("<{t:.1} seconds><|vision_start|>{pads}<|vision_end|>"))
            .collect()
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        let open = match name {
            Some(name) => format!("\n<function={name}>\n"),
            None => "\n".to_string(),
        };
        format!("{CALL_START}{open}")
    }
}

#[cfg(test)]
#[path = "../test/test_qwen.rs"]
mod dialect_tests;
