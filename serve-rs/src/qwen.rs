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
mod dialect_tests {
    use super::*;
    use crate::dialect::dialect_for;
    use crate::qwen4::{is_qwen4_template, Qwen4};
    use serde_json::json;

    const SOURCE: &str = include_str!("../../serve/chat_template.jinja");

    /// The weather tool the QwenRenderer tests serialize, as the frontend's bare function object.
    fn weather_fn() -> Value {
        json!({
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        })
    }

    /// `test_qwen_dialect.py::declared_tools`: parse the JSON lines inside `<tools>...</tools>`.
    fn declared_tools(prompt: &str) -> Vec<Value> {
        let body = prompt
            .split("<tools>\n")
            .nth(1)
            .expect("a tools block")
            .split("\n</tools>")
            .next()
            .expect("a tools close");
        body.lines()
            .filter(|line| !line.is_empty())
            .map(|line| serde_json::from_str(line).expect("a tool schema line"))
            .collect()
    }

    // -- test_qwen_dialect.py::QwenRendererTest -------------------------------------------

    #[test]
    fn no_tool_inputs_render_no_tools_block() {
        let msgs = json!([{"role": "user", "content": "hi"}]);
        let baseline = ChatTemplate::new(SOURCE)
            .expect("the template compiles")
            .render(&msgs, None, true, &Map::new())
            .expect("the baseline renders");
        let mut template = Qwen::new().template(SOURCE).expect("the renderer builds");
        // tools=None
        let rendered = template
            .render(&msgs, None, true, &Map::new())
            .expect("renders with no tools");
        assert_eq!(rendered, baseline, "tools=None");
        assert!(!rendered.contains("<tools>"));
        // tools=[]
        let empty = json!([]);
        let rendered = template
            .render(&msgs, Some(&empty), true, &Map::new())
            .expect("renders with an empty tool list");
        assert_eq!(rendered, baseline, "tools=[]");
        assert!(!rendered.contains("<tools>"));
    }

    #[test]
    fn bare_and_wrapped_direct_calls_render_single_openai_wrapper() {
        let msgs = json!([{"role": "user", "content": "Weather in Tokyo?"}]);
        let expected = vec![json!({"type": "function", "function": weather_fn()})];
        let mut template = Qwen::new().template(SOURCE).expect("the renderer builds");
        // A bare function object is wrapped into the OpenAI envelope.
        let bare = json!([weather_fn()]);
        let snapshot = bare.clone();
        let prompt = template
            .render(&msgs, Some(&bare), true, &Map::new())
            .expect("renders a bare tool");
        assert_eq!(declared_tools(&prompt), expected);
        assert_eq!(bare, snapshot, "the caller's tools are not mutated");
        // An already-wrapped tool passes through unchanged.
        let wrapped = json!(expected);
        let snapshot = wrapped.clone();
        let prompt = template
            .render(&msgs, Some(&wrapped), true, &Map::new())
            .expect("renders a wrapped tool");
        assert_eq!(declared_tools(&prompt), expected);
        assert_eq!(wrapped, snapshot, "the caller's tools are not mutated");
    }

    // -- test_qwen4_dialect.py::TestQwen4ForcedOpening ------------------------------------

    #[test]
    fn required_tool_choice_opens_an_unnamed_call() {
        assert_eq!(Qwen::new().forced_opening(None), "<tool_call>\n");
        assert_eq!(Qwen4::new().forced_opening(None), "<tool_call>\n");
    }

    #[test]
    fn named_tool_choice_keeps_its_function_line() {
        assert_eq!(
            Qwen::new().forced_opening(Some("search")),
            "<tool_call>\n<function=search>\n"
        );
        assert_eq!(
            Qwen4::new().forced_opening(Some("search")),
            "<tool_call>\n<function=search>\n"
        );
    }

    // -- test_qwen4_dialect.py::SelectionTest ---------------------------------------------

    // The shape of the Qwen4-35B-A3B template, reduced to what the dialect depends on
    // (test_qwen4_dialect.py's QWEN4). `\n` here is Jinja's own escape, as in the Python fixture.
    const QWEN4: &str = r#"{%- set effort = 'off' if enable_thinking is false else (reasoning_effort | default('high', true)) -%}
{%- if effort not in ('xhigh', 'high', 'low', 'off') -%}{{- raise_exception('Unexpected reasoning effort ' ~ effort) -}}{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}{{- '\n\n# Tools\n<tools>\n' -}}{%- for tool in tools -%}{{- tool | tojson -}}{{- '\n' -}}{%- endfor -%}{{- '</tools>' -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for message in messages -%}
{%- if message.role in ('system', 'user') -%}{{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}
{%- elif message.role == 'assistant' -%}
{{- '<|im_start|>assistant\n<think>' + (message.get('reasoning_content') or '') + '</think>' + (message.content or '') -}}
{%- for call in message.get('tool_calls') or [] -%}
{{- '<tool_call>\n<function=' ~ call.function.name ~ '>\n' -}}
{%- for k, v in call.function.arguments | items -%}{{- '<parameter=' ~ k ~ '>\n' ~ (v if v is string else v | tojson) ~ '\n</parameter>\n' -}}{%- endfor -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{{- '<|im_end|>\n' -}}
{%- elif message.role == 'tool' -%}{{- '<|im_start|>tool\n' + message.content + '\n<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}
"#;
    // Qwen3.5's way of writing thinking off (test_qwen4_dialect.py's QWEN35).
    const QWEN35: &str = r#"{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\n\n</think>\n\n' -}}{%- else -%}{{- '<think>\n' -}}{%- endif -%}{%- endif -%}"#;

    #[test]
    fn the_template_picks_the_dialect() {
        assert!(is_qwen4_template(QWEN4), "the Qwen4 template writes thinking off compactly");
        assert!(!is_qwen4_template(QWEN35), "Qwen3.5's writes it with newlines");
        assert!(!is_qwen4_template("{{ broken"), "a template that cannot render is not Qwen4's");
        // isinstance(dialect_for("qwen4exp", QWEN4), Qwen4)
        assert_eq!(
            dialect_for(Some("qwen4exp"), Some(QWEN4), None).unwrap().name(),
            "qwen4"
        );
        // assertNotIsInstance(dialect_for("qwen4exp", QWEN35), Qwen4); assertIsInstance(..., Qwen)
        assert_eq!(
            dialect_for(Some("qwen4exp"), Some(QWEN35), None).unwrap().name(),
            "qwen"
        );
        // no template: Flash-Next's dialect, as before
        assert_eq!(
            dialect_for(Some("qwen4exp"), None, None).unwrap().name(),
            "qwen"
        );
        // None architecture (the mock engine): the plain chat-template one
        assert_eq!(dialect_for(None, None, None).unwrap().name(), "qwen");
    }

    #[test]
    fn closing_is_compact() {
        let d = Qwen4::new();
        assert_eq!(d.reasoning_close(), "</think>");
        assert!(
            d.reasoning_wrap_up().ends_with("</think>") && !d.reasoning_wrap_up().ends_with("\n\n")
        );
        assert_eq!(Qwen::new().reasoning_close(), "\n</think>\n\n");
    }

    // -- test_qwen4_dialect.py::VideoTextTest --------------------------------------------

    #[test]
    fn qwen4_keeps_the_templates_own_delimiters_around_the_groups() {
        // the sequence Qwen4VLProcessor builds for 6 sampled frames of a 30 fps clip: only the pad
        // is replaced
        let got = Qwen4::new().video_text(&[0.3, 1.6], 2);
        let want = concat!(
            "<|vision_start|><0.3 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>",
            "<1.6 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|><|vision_end|>",
        );
        assert_eq!(got, want);
    }

    #[test]
    fn qwen35_replaces_the_whole_marker() {
        assert_eq!(
            Qwen::new().video_text(&[0.3], 1),
            "<0.3 seconds><|vision_start|><|video_pad|><|vision_end|>"
        );
    }

    // -- test_qwen4_dialect.py::EffortTest::test_levels_the_template_takes ---------------

    #[test]
    fn qwen4_effort_levels() {
        let d = Qwen4::new();
        let levels: Vec<Value> = ["low", "medium", "high", "max"]
            .iter()
            .map(|x| d.effort_level(&json!(x)).expect("a known level"))
            .collect();
        assert_eq!(
            levels,
            vec![json!("low"), json!("high"), json!("high"), json!("xhigh")]
        );
        // an int (the Python `isinstance(level, int)` guard, which admits a bool too)
        assert!(d.effort_level(&json!(40)).is_err());
        assert!(d.effort_level(&json!(true)).is_err());
    }
}