use super::*;
use std::collections::HashMap;

/// The three required methods, trivially implemented — the concrete dialects replace these bodies.
/// `openai_to_messages` is no longer stubbed: it is a defaulted method (it delegates to the frontend
/// converter), so the fixtures inherit the real base behaviour.
macro_rules! required_for_test {
    () => {
        fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
            super::literal_tags(controls)
        }
        fn video_text(&self, times: &[f64], rows: usize) -> String {
            let _ = (times, rows);
            String::new()
        }
        fn forced_opening(&self, name: Option<&str>) -> String {
            let _ = name;
            String::new()
        }
    };
}

/// A dialect that overrides nothing: every method must answer with the base class's default.
struct Fixture;
impl Dialect for Fixture {
    required_for_test!();
}

/// A dialect that overrides a few configuration values: the rest still come from the base.
struct Overridden;
impl Dialect for Overridden {
    required_for_test!();
    fn name(&self) -> &'static str {
        "overridden"
    }
    fn reasoning_close(&self) -> &'static str {
        "</think>"
    }
    fn marked_controls(&self) -> &'static [&'static str] {
        &["<think>", "</think>"]
    }
}

fn kv(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

// ---- chat_protocol ----

#[test]
fn the_pack_key_names_the_protocol() {
    let kv = kv(&[("tokenizer.chat_protocol", Value::String("qwen4".into()))]);
    assert_eq!(chat_protocol(&kv).as_deref(), Some("qwen4"));
}

#[test]
fn without_the_key_the_pretokenizer_says() {
    let kv = kv(&[("tokenizer.ggml.pre", Value::String("qwen4".into()))]);
    assert_eq!(chat_protocol(&kv).as_deref(), Some("qwen4"));
}

#[test]
fn an_unknown_or_absent_pretokenizer_is_no_protocol() {
    let kv = kv(&[("tokenizer.ggml.pre", Value::String("qwen35".into()))]);
    assert_eq!(chat_protocol(&kv), None);
    assert_eq!(chat_protocol(&Map::new()), None);
}

#[test]
fn an_empty_key_falls_through_to_the_pretokenizer() {
    // Python's `or`: an empty-string key is falsy.
    let kv = kv(&[
        ("tokenizer.chat_protocol", Value::String(String::new())),
        ("tokenizer.ggml.pre", Value::String("qwen4".into())),
    ]);
    assert_eq!(chat_protocol(&kv).as_deref(), Some("qwen4"));
}

// ---- the literal tags ----

#[test]
fn literal_tags_are_the_ten_marks_longest_first() {
    let tags = literal_tags(&[]);
    assert_eq!(tags.len(), LITERAL_TAGS.len());
    let lengths: Vec<usize> = tags.iter().map(|(tag, _)| tag.len()).collect();
    let mut sorted = lengths.clone();
    sorted.sort_by(|a, b| b.cmp(a));
    assert_eq!(lengths, sorted, "longest first, like the tokenizer");
    assert!(tags.contains(&(
        "<think>".to_string(),
        "\u{F0E01}".to_string()
    )));
    assert!(tags.contains(&(
        "</tool_response>".to_string(),
        "\u{F0E0A}".to_string()
    )));
}

#[test]
fn controls_are_marked_from_f0e10_in_order() {
    let tags = literal_tags(&["<|im_end|>".to_string(), "<|extra|>".to_string()]);
    assert!(tags.contains(&("<|im_end|>".to_string(), "\u{F0E10}".to_string())));
    assert!(tags.contains(&("<|extra|>".to_string(), "\u{F0E11}".to_string())));
    assert_eq!(tags.len(), 12);
}

#[test]
fn a_control_that_is_already_a_literal_tag_keeps_its_mark() {
    // <|image_pad|> is a vision tag: no control mark is spent on it, so the next control takes F0E10.
    let tags = literal_tags(&["<|image_pad|>".to_string(), "<|im_end|>".to_string()]);
    assert!(tags.contains(&("<|image_pad|>".to_string(), "\u{F0E04}".to_string())));
    assert!(tags.contains(&("<|im_end|>".to_string(), "\u{F0E10}".to_string())));
    assert_eq!(tags.len(), 11);
}

#[test]
fn a_repeated_control_collapses_to_one_entry_with_the_last_mark() {
    // Python's dict comprehension: one key, the last mark wins, but the enumerate index still advances.
    let tags = literal_tags(&[
        "<|x|>".to_string(),
        "<|y|>".to_string(),
        "<|x|>".to_string(),
    ]);
    let x_marks: Vec<&String> = tags
        .iter()
        .filter(|(tag, _)| tag == "<|x|>")
        .map(|(_, mark)| mark)
        .collect();
    assert_eq!(x_marks.len(), 1);
    assert_eq!(x_marks[0], "\u{F0E12}", "the third occurrence's mark");
    assert_eq!(tags.len(), 12, "ten literal tags + two distinct controls");
}

#[test]
fn literal_marks_look_up_both_ways() {
    assert_eq!(literal_mark("<think>"), Some('\u{F0E01}'));
    assert_eq!(literal_mark("<tool_call>"), Some('\u{F0E08}'));
    assert_eq!(literal_mark("<|nope|>"), None);
    assert_eq!(think_mark('\u{F0E05}'), Some("<|vision_end|>"));
    assert_eq!(think_mark('\u{F0E10}'), None);
}

// ---- the base Dialect ----

#[test]
fn the_base_defaults_are_the_bases_class_attributes() {
    let d = Fixture;
    assert_eq!(d.name(), "");
    assert!(d.uses_template_source());
    assert!(d.stop_texts().is_empty());
    assert_eq!(d.reasoning_close(), "");
    assert_eq!(d.reasoning_wrap_up(), "");
    assert_eq!(d.answer_lead(), "");
    assert_eq!(d.reasoning_ban(), "");
    assert!(!d.forced_call_ends_reply());
    assert_eq!(d.nothink_lead(), "");
    assert_eq!(d.call_newlines(), 2);
    assert_eq!(d.image_pad(), "<|image_pad|>");
    assert_eq!(d.image_start(), "<|vision_start|>");
    assert_eq!(d.video_pad(), "");
    assert_eq!(d.video_marker(), "");
    assert_eq!(d.video_max_tokens(), 0);
    assert!(!d.in_engine_vision());
    assert_eq!(d.vision_layers_key(), "");
    assert_eq!(d.effort_turn(), "");
    assert!(d.marked_controls().is_empty());
    assert!(!d.thinks_in_blocks());
    assert!(!d.closes_message_for_call());
    assert!(!d.grammar_bans_thinking());
    assert!(!d.minimal_effort());
    assert!(!d.none_effort());
    assert!(!d.late_system());
    assert!(!d.capped_finish());
    assert_eq!(d.caps(), Caps::default());
    assert!(!d.caps().supports_tool_calls);
    assert!(!d.caps().supports_parallel_tool_calls);
    assert!(!d.caps().supports_reasoning_effort);
    assert!(!d.caps().supports_system_role);
    assert!(!d.caps().supports_preserve_reasoning);
}

#[test]
fn a_dialect_overrides_only_what_it_differs_on() {
    let d = Overridden;
    assert_eq!(d.name(), "overridden");
    assert_eq!(d.reasoning_close(), "</think>");
    assert_eq!(d.marked_controls(), &["<think>", "</think>"]);
    // everything else still answers with the base default
    assert_eq!(d.image_pad(), "<|image_pad|>");
    assert_eq!(d.call_newlines(), 2);
    assert_eq!(d.control_mark("<think>"), "\u{F0E01}");
    assert_eq!(d.control_mark("</think>"), "\u{F0E02}");
}

#[test]
fn answer_lead_for_is_the_answer_lead() {
    let d = Fixture;
    assert_eq!(d.answer_lead_for(None), "");
    assert_eq!(d.answer_lead_for(Some(&[])), "");
}

#[test]
fn control_mark_renders_literal_marks_and_panics_otherwise() {
    let d = Fixture;
    assert_eq!(d.control_mark("<|vision_end|>"), "\u{F0E05}");
    let result = std::panic::catch_unwind(|| Fixture.control_mark("<|nope|>"));
    assert!(result.is_err(), "Python's LITERAL_TAGS[tag] raises KeyError");
}

#[test]
fn template_kwargs_rename_preserve_reasoning_last() {
    let d = Fixture;
    let kwargs = kv(&[
        ("preserve_reasoning", Value::Bool(true)),
        ("keep", Value::Number(1.into())),
    ]);
    let out = d.template_kwargs(&kwargs);
    assert_eq!(out.get("preserve_thinking"), Some(&Value::Bool(true)));
    assert!(!out.contains_key("preserve_reasoning"));
    assert_eq!(out.get("keep"), Some(&Value::Number(1.into())));
    let keys: Vec<&str> = out.keys().map(String::as_str).collect();
    assert_eq!(keys, vec!["keep", "preserve_thinking"], "the renamed key is appended");
    // without the key it passes through untouched
    let plain = kv(&[("a", Value::Bool(false))]);
    assert_eq!(d.template_kwargs(&plain), plain);
}

#[test]
fn format_kwargs_is_empty_by_default() {
    let d = Fixture;
    assert!(d.format_kwargs(&Value::Null).is_empty());
    let response = Value::Object(kv(&[("type", Value::String("json_schema".into()))]));
    assert!(d.format_kwargs(&response).is_empty());
}

#[test]
fn effort_level_maps_high_and_max_to_xhigh() {
    let d = Fixture;
    for level in ["high", "max"] {
        assert_eq!(
            d.effort_level(&Value::String(level.into())).unwrap(),
            Value::String("xhigh".into()),
            "{level} becomes xhigh"
        );
    }
    for level in ["none", "minimal", "low", "medium"] {
        assert_eq!(
            d.effort_level(&Value::String(level.into())).unwrap(),
            Value::String(level.into()),
            "{level} passes through"
        );
    }
}

#[test]
fn effort_level_rejects_ints_and_bools_like_python() {
    let d = Fixture;
    let err = d.effort_level(&Value::Number(5.into())).unwrap_err();
    assert_eq!(err, "unknown reasoning effort 5: use none, low, medium, high or max");
    // Python's isinstance(True, int) is true, so a bool raises too — repr'd as Python prints it.
    let err = d.effort_level(&Value::Bool(true)).unwrap_err();
    assert_eq!(err, "unknown reasoning effort True: use none, low, medium, high or max");
    // a float is not an int: it passes through unchanged
    let float = serde_json::from_str::<Value>("1.5").unwrap();
    assert_eq!(d.effort_level(&float).unwrap(), float);
}

#[test]
fn image_ids_are_a_run_of_pads() {
    let mut vocab = HashMap::new();
    vocab.insert("a".to_string(), 0u32);
    let tok =
        crate::tokenizer::Tokenizer::from_full(vocab, vec![1], &[], "qwen35").expect("builds");
    let d = Fixture;
    assert_eq!(d.image_ids(&tok, 7, 3), vec![7, 7, 7]);
    assert_eq!(d.image_ids(&tok, 7, 0), Vec::<u32>::new());
}

#[test]
fn the_base_openai_to_messages_delegates_to_the_frontend_converter() {
    let d = Fixture;
    let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
    let (messages, tools, kwargs) = d.openai_to_messages(&req).unwrap();
    let (expected_messages, expected_tools, expected_kwargs) =
        crate::frontend::openai_to_messages(&req, d.late_system()).unwrap();
    assert_eq!(messages, expected_messages);
    assert_eq!(tools, expected_tools.map(|v| v.as_array().cloned().unwrap_or_default()));
    assert_eq!(kwargs, expected_kwargs);

    // a request with tools returns the unwrapped tools as a list
    let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}],
                                 "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]});
    let (_, tools, _) = d.openai_to_messages(&req).unwrap();
    let tools = tools.unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], serde_json::json!("f"));
}

/// The `Dialect::parser` wiring: every architecture's dialect produces its own reply parser, with
/// Python's `isinstance(parser, OutputParser)` (`is_base`) and the parser's own initial state. Qwen and
/// Qwen4 subclass OutputParser (`is_base` true); the other eight are standalone. The initial state is
/// each parser's own constructor's: most open in "reasoning" when thinking, but Mistral5 ignores the
/// thinking flag (starts "content"), Glimmer starts in "header", and Inkling2 in "between".
#[test]
fn every_dialect_produces_its_own_parser() {
    // (arch, protocol, is_base, state when thinking, state when plain).
    let cases: &[(&str, Option<&str>, bool, &str, &str)] = &[
        ("qwen35", None, true, "reasoning", "content"),
        ("qwen4exp", Some(crate::qwen4::QWEN4_PROTOCOL), true, "reasoning", "content"),
        ("glm5next", None, false, "reasoning", "content"),
        ("deepseek41", None, false, "reasoning", "content"),
        ("ernie55", None, false, "reasoning", "content"),
        ("gemma4", None, false, "reasoning", "content"),
        ("hy4flash", None, false, "reasoning", "content"),
        ("mistral5", None, false, "content", "content"),
        ("museglimmer", None, false, "header", "header"),
        ("inkling2", None, false, "between", "between"),
    ];
    for &(arch, protocol, base, thinking_state, plain_state) in cases {
        let dialect = dialect_for(Some(arch), None, protocol).unwrap();
        let thinking = dialect.parser(true, None, true);
        assert_eq!(thinking.is_base(), base, "{arch} is_base");
        assert_eq!(thinking.state(), thinking_state, "{arch} thinking state");
        assert_eq!(thinking.buf(), "", "{arch} initial buf");
        let plain = dialect.parser(false, None, true);
        assert_eq!(plain.state(), plain_state, "{arch} plain state");
        assert_eq!(plain.buf(), "", "{arch} initial buf");
    }
}
