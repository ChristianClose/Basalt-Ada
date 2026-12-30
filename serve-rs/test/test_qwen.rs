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
    let template = Qwen::new().template(SOURCE).expect("the renderer builds");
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
    let template = Qwen::new().template(SOURCE).expect("the renderer builds");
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
