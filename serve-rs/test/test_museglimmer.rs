use super::*;
use crate::dialect::Dialect;
use serde_json::json;

/// Python's `TEMPLATE` — the model's official Jinja chat template.
const TEMPLATE: &str = include_str!("../../serve/tests/fixtures/museglimmer_chat_template.jinja");

/// Python's `WEATHER`.
fn weather() -> Vec<Value> {
    vec![json!({
        "name": "get_weather", "description": "w",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}, "n": {"type": "integer"},
                                      "opts": {"type": "object"}},
                       "required": ["city"]}})]
}

// ─── shared helpers ─────────────────────────────────────────────────────────────────────────

/// Python's `serve.tests.support.merged`: the events collapsed the way the tests compare them.
#[derive(Debug, Clone, PartialEq)]
enum Merged {
    Reasoning(String),
    Content(String),
    Args(String),
    Call(String, Value),
}

fn merged(events: &[Event]) -> Vec<Merged> {
    let mut out: Vec<Merged> = Vec::new();
    for e in events {
        match e.kind {
            EventKind::Reasoning => match out.last_mut() {
                Some(Merged::Reasoning(t)) => t.push_str(&e.text),
                _ => out.push(Merged::Reasoning(e.text.clone())),
            },
            EventKind::Content => match out.last_mut() {
                Some(Merged::Content(t)) => t.push_str(&e.text),
                _ => out.push(Merged::Content(e.text.clone())),
            },
            EventKind::ToolCall => {
                if let Some(c) = &e.call {
                    out.push(Merged::Call(c.name.clone(), Value::Object(c.arguments.clone())));
                }
            }
            EventKind::ToolArgs => match out.last_mut() {
                Some(Merged::Args(t)) => t.push_str(&e.text),
                _ => out.push(Merged::Args(e.text.clone())),
            },
            EventKind::ToolStart => {}
        }
    }
    out
}

/// Python's `[x for x in merged(...) if x[0] != "args"]`.
fn no_args(v: Vec<Merged>) -> Vec<Merged> {
    v.into_iter().filter(|m| !matches!(m, Merged::Args(_))).collect()
}

/// Python's `written`: the framing tokens' spellings as the Detokenizer's marks.
fn written(text: &str) -> String {
    text.replace(START, M_START)
        .replace(MESSAGE, M_MESSAGE)
        .replace(EOM, M_EOM)
        .replace(EOT, M_EOT)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Chunking {
    Whole,
    Fixed(usize),
}

fn chunkings(spec: &[Option<usize>]) -> Vec<Chunking> {
    spec.iter()
        .map(|&c| match c {
            None => Chunking::Whole,
            Some(n) => Chunking::Fixed(n),
        })
        .collect()
}

fn feed_written(
    text: &str,
    chunk: Chunking,
    tools: Option<&[Value]>,
    thinking: bool,
    stream_tools: bool,
) -> Vec<Event> {
    let mut p = GlimmerParser::new(thinking, tools, stream_tools);
    let mut events = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    match chunk {
        Chunking::Whole => events.extend(p.feed(text)),
        Chunking::Fixed(n) => {
            let mut i = 0;
            while i < chars.len() {
                let end = (i + n).min(chars.len());
                let piece: String = chars[i..end].iter().collect();
                events.extend(p.feed(&piece));
                i = end;
            }
        }
    }
    events.extend(p.finish());
    events
}

/// Python's `parse(text, chunk, tools, thinking, stream_tools)` (applies `written` first).
fn parse_with(
    text: &str,
    chunk: Chunking,
    tools: Option<&[Value]>,
    thinking: bool,
    stream_tools: bool,
) -> Vec<Event> {
    feed_written(&written(text), chunk, tools, thinking, stream_tools)
}
fn parse(text: &str, chunk: Chunking) -> Vec<Event> {
    parse_with(text, chunk, None, true, true)
}
fn parse_t(text: &str, chunk: Chunking, tools: Option<&[Value]>) -> Vec<Event> {
    parse_with(text, chunk, tools, true, true)
}
fn parse_ts(text: &str, chunk: Chunking, tools: Option<&[Value]>, stream_tools: bool) -> Vec<Event> {
    parse_with(text, chunk, tools, true, stream_tools)
}
/// Python's `parse_written(text, chunk, tools, ...)` (the text is already marked).
fn parse_written(text: &str, chunk: Chunking, tools: Option<&[Value]>) -> Vec<Event> {
    feed_written(text, chunk, tools, true, true)
}

/// Python's `state` as the tests name it.
fn state_name(s: State) -> &'static str {
    match s {
        State::Header => "header",
        State::Reasoning => "reasoning",
        State::Content => "content",
        State::Call => "call",
    }
}

/// Python's `Template.render`.
fn render_full(
    messages: &Value,
    tools: Option<&Value>,
    kwargs: &Map<String, Value>,
) -> Result<String, TemplateRequestError> {
    let d = MuseGlimmer::new();
    let mut base: Map<String, Value> = Map::new();
    base.insert("current_date".to_string(), json!("2026-01-02"));
    for (k, v) in kwargs {
        base.insert(k.clone(), v.clone());
    }
    let kw = d.template_kwargs(&base);
    let renderer = d.template(TEMPLATE)?;
    renderer.render(messages, tools, true, &kw)
}
fn render(
    messages: &Value,
    tools: Option<&Value>,
    extra: &[(&str, Value)],
) -> Result<String, TemplateRequestError> {
    let mut kwargs: Map<String, Value> = Map::new();
    for (k, v) in extra {
        kwargs.insert(k.to_string(), v.clone());
    }
    render_full(messages, tools, &kwargs)
}

// ─── Template ───────────────────────────────────────────────────────────────────────────────

/// Python's `test_effort_levels`.
#[test]
fn test_effort_levels() {
    let msgs = json!([{"role": "user", "content": "hi"}]);
    let text = render(&msgs, None, &[]).unwrap();
    assert!(text.starts_with("<|begin_of_text|><|start|>system<|message|>"));
    assert!(text.contains("<|start|>user<|message|>hi<|eot|><|start|>assistant"));
    for (level, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)] {
        let t = render(&msgs, None, &[("reasoning_effort", json!(level))]).unwrap();
        assert!(t.contains(&format!("Reasoning strength: {strength}.")), "{level}");
    }
    assert!(text.contains("Reasoning strength: 512."));
    let t = render(&msgs, None, &[("enable_thinking", json!(false))]).unwrap();
    assert!(t.contains("Reasoning strength: 8."));
    assert!(render(&msgs, None, &[("reasoning_effort", json!("none"))]).is_err());
}

/// Python's `test_reasoning_and_tool_round`.
#[test]
fn test_reasoning_and_tool_round() {
    let w = weather();
    let msgs = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "reasoning_content": "think",
         "tool_calls": [{"id": "c1", "function": {"name": "get_weather",
                                                   "arguments": {"city": "Paris", "n": 3}}}]},
        {"role": "tool", "content": "sunny", "tool_call_id": "c1"}]);
    let text = render(&msgs, Some(&Value::Array(w)), &[]).unwrap();
    assert!(text.contains("<|start|>assistant to=self<|message|>think<|eom|>"));
    assert!(text.contains(
        "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
             <atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n\
             <atem:parameter name=\"n\">3</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls><|eot|>"));
    assert!(text.contains(
        "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nsunny\n\
             </tool_output><|eot|><|start|>assistant"));
}

/// Python's `test_openai_messages_render_the_tool_round`.
#[test]
fn test_openai_messages_render_the_tool_round() {
    let w = weather();
    let body = json!({
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "get_weather",
                                          "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"}],
        "tools": [{"type": "function", "function": w[0].clone()}]});
    let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&body, false).unwrap();
    let msgs_val = Value::Array(msgs);
    let kwargs_map = kwargs.as_object().cloned().unwrap_or_default();
    let text = render_full(&msgs_val, tools.as_ref(), &kwargs_map).unwrap();
    assert!(text.contains("<atem:parameter name=\"city\">Paris</atem:parameter>"));
    assert!(text.contains(
        "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nsunny\n</tool_output>"));
}

/// Python's `test_openai_unmatched_tool_result_uses_fallback_name`.
#[test]
fn test_openai_unmatched_tool_result_uses_fallback_name() {
    let body = json!({"messages": [
        {"role": "user", "content": "turn on the desk lamp"},
        {"role": "assistant", "content": "I checked the room state."},
        {"role": "tool", "tool_call_id": "ctx-1", "content": "light.desk_lamp: off"},
        {"role": "user", "content": "what about now?"}]});
    let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&body, false).unwrap();
    let msgs_val = Value::Array(msgs);
    let kwargs_map = kwargs.as_object().cloned().unwrap_or_default();
    let text = render_full(&msgs_val, tools.as_ref(), &kwargs_map).unwrap();
    assert!(text.contains("turn on the desk lamp"));
    assert!(text.contains("I checked the room state."));
    assert!(text.contains(
        "<|start|>tool tool<|message|><tool_output name=\"tool\">\nlight.desk_lamp: off\n</tool_output>"));
    assert!(text.contains("what about now?"));
}

// ─── Controls ───────────────────────────────────────────────────────────────────────────────

/// Python's `test_forced_opening_parses_as_a_call`.
#[test]
fn test_forced_opening_parses_as_a_call() {
    let w = weather();
    let d = MuseGlimmer::new();
    let opening = d.forced_opening(Some("get_weather"));
    assert!(opening.starts_with(&format!(" to=get_weather{MESSAGE}<atem:function_calls>")));
    let full = format!(
        "{opening}<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>{EOT}");
    let events = parse_t(&full, Chunking::Whole, Some(&w));
    assert_eq!(
        merged(&events).last().unwrap(),
        &Merged::Call("get_weather".to_string(), json!({"city": "Paris"})));
}

/// Python's `test_registry_and_vision_placeholders`.
#[test]
fn test_registry_and_vision_placeholders() {
    let d = crate::dialect::dialect_for(Some("museglimmer"), None, None).unwrap();
    assert_eq!(d.name(), "museglimmer");
    assert_eq!(d.image_pad(), IMAGE_PAD);
    assert_eq!(d.video_pad(), VIDEO_PAD);
    assert_eq!(d.stop_texts(), [EOT, END_TEXT]);
}

// ─── Parse ──────────────────────────────────────────────────────────────────────────────────

/// Python's `test_reasoning_then_content`.
#[test]
fn test_reasoning_then_content() {
    let reply = format!(" to=self{MESSAGE}Let me see.{EOM}{START}assistant to=user{MESSAGE}Four.{EOT}");
    for chunk in chunkings(&[None, Some(1), Some(2), Some(5), Some(11)]) {
        assert_eq!(
            merged(&parse(&reply, chunk)),
            vec![Merged::Reasoning("Let me see.".into()), Merged::Content("Four.".into())],
            "{chunk:?}");
    }
}

/// Python's `test_typed_tool_values_and_chunks`.
#[test]
fn test_typed_tool_values_and_chunks() {
    let w = weather();
    let reply = format!(
        " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n\
             <atem:parameter name=\"n\">3</atem:parameter>\n\
             <atem:parameter name=\"opts\">{{\"a\": 1}}</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>{EOT}");
    for chunk in chunkings(&[None, Some(1), Some(3), Some(7), Some(13)]) {
        let events = parse_t(&reply, chunk, Some(&w));
        assert_eq!(
            merged(&events).last().unwrap(),
            &Merged::Call("get_weather".to_string(), json!({"city": "Paris", "n": 3, "opts": {"a": 1}})),
            "{chunk:?}");
    }
}

/// Python's `test_tool_call_flushed_without_the_turn_end`.
#[test]
fn test_tool_call_flushed_without_the_turn_end() {
    let w = weather();
    let reply = format!(
        " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
    let events = parse_t(&reply, Chunking::Whole, Some(&w));
    assert_eq!(
        merged(&events).last().unwrap(),
        &Merged::Call("get_weather".to_string(), json!({"city": "Paris"})));
}

/// Python's `test_a_call_cut_in_the_middle_is_not_text`.
#[test]
fn test_a_call_cut_in_the_middle_is_not_text() {
    let w = weather();
    let whole = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                     <atem:parameter name=\"city\">Paris</atem:parameter>\n\
                     </atem:invoke>\n</atem:function_calls>";
    let head = format!(" to=commentary{MESSAGE}Looking.{EOM}{START}assistant to=get_weather{MESSAGE}");
    let paris_idx = whole.find("Paris").unwrap() + 2;
    let invoke_close_idx = whole.find("</atem:invoke>").unwrap();
    for stream_tools in [true, false] {
        for end in [0usize, 10, paris_idx, invoke_close_idx] {
            for chunk in chunkings(&[None, Some(1), Some(7)]) {
                let piece: String = whole.chars().take(end).collect();
                let reply = format!("{head}{piece}");
                let events = parse_ts(&reply, chunk, Some(&w), stream_tools);
                let content: String = events
                    .iter()
                    .filter(|e| e.kind == EventKind::Content)
                    .map(|e| e.text.as_str())
                    .collect();
                assert_eq!(content, "Looking.", "{stream_tools} {end} {chunk:?}");
                assert!(!events.iter().any(|e| e.kind == EventKind::ToolCall), "{stream_tools} {end} {chunk:?}");
                if !stream_tools {
                    assert!(
                        !events
                            .iter()
                            .any(|e| matches!(e.kind, EventKind::ToolStart | EventKind::ToolArgs)),
                        "{stream_tools} {end} {chunk:?}");
                }
            }
        }
    }
}

/// Python's `test_streams_tool_start_and_arguments_before_the_message_ends`.
#[test]
fn test_streams_tool_start_and_arguments_before_the_message_ends() {
    let w = weather();
    let mut p = GlimmerParser::new(true, Some(&w), true);
    let first = p.feed(&written(&format!(
        " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">")));
    assert!(first.is_empty());
    let events = p.feed("<atem:parameter name=\"city\">Par");
    assert!(events.iter().any(|e| e.kind == EventKind::ToolArgs && e.text.contains("Par")));
}

/// Python's `test_streamed_arguments_match_for_every_chunking`.
#[test]
fn test_streamed_arguments_match_for_every_chunking() {
    let w = weather();
    let reply = format!(
        " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n\
             <atem:parameter name=\"n\">3</atem:parameter>\n\
             <atem:parameter name=\"opts\">{{\"a\": 1}}</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>{EOT}");
    for n in 1..=reply.chars().count() {
        let events = parse_t(&reply, Chunking::Fixed(n), Some(&w));
        let streamed: String = events
            .iter()
            .filter(|e| e.kind == EventKind::ToolArgs)
            .map(|e| e.text.as_str())
            .collect();
        let call = events
            .iter()
            .find(|e| e.kind == EventKind::ToolCall)
            .unwrap()
            .call
            .clone()
            .unwrap();
        let parsed: Value = serde_json::from_str(&streamed).unwrap();
        assert_eq!(parsed, Value::Object(call.arguments.clone()), "{n}");
        assert_eq!(streamed, json_compact(&Value::Object(call.arguments.clone())), "{n}");
    }
}

/// Python's `test_first_parameter_close_wins_inside_a_string_value`.
#[test]
fn test_first_parameter_close_wins_inside_a_string_value() {
    let tools = vec![json!({"name": "get_weather", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}}}})];
    let reply = format!(
        " to=get_weather{MESSAGE}<atem:function_calls><atem:invoke name=\"get_weather\">\
             <atem:parameter name=\"city\">before</atem:parameter>after</atem:parameter>\
             </atem:invoke></atem:function_calls>{EOT}");
    for chunk in std::iter::once(Chunking::Whole).chain((1..=reply.chars().count()).map(Chunking::Fixed)) {
        let events = parse_t(&reply, chunk, Some(&tools));
        let calls: Vec<&ToolCall> = events
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.as_ref())
            .collect();
        let args: Vec<Value> = calls.iter().map(|c| Value::Object(c.arguments.clone())).collect();
        assert_eq!(args, vec![json!({"city": "before"})], "{chunk:?}");
        let streamed: String = events
            .iter()
            .filter(|e| e.kind == EventKind::ToolArgs)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(streamed, json_compact(&Value::Object(calls[0].arguments.clone())), "{chunk:?}");
        assert!(!events.iter().any(|e| e.kind == EventKind::Content), "{chunk:?}");
    }
}

/// Python's `test_multiple_calls_nullable_and_verbatim_strings`.
#[test]
fn test_multiple_calls_nullable_and_verbatim_strings() {
    let tools = vec![json!({"name": "get_weather", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}, "maybe": {"type": ["string", "null"]},
                       "n": {"type": "integer"}}}})];
    let reply = format!(
        " to=get_weather{MESSAGE}<atem:function_calls>\n\
             <atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">A \"quoted\" \\ path\nnext</atem:parameter>\n\
             <atem:parameter name=\"maybe\">null</atem:parameter>\n\
             </atem:invoke>\n\
             <atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"n\">3</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>{EOT}");
    for chunk in std::iter::once(Chunking::Whole).chain((1..=reply.chars().count()).map(Chunking::Fixed)) {
        let events = parse_t(&reply, chunk, Some(&tools));
        let calls: Vec<&ToolCall> = events
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.as_ref())
            .collect();
        let args: Vec<Value> = calls.iter().map(|c| Value::Object(c.arguments.clone())).collect();
        assert_eq!(
            args,
            vec![
                json!({"city": "A \"quoted\" \\ path\nnext", "maybe": null}),
                json!({"n": 3})
            ],
            "{chunk:?}");
        let mut streamed: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        for e in &events {
            if e.kind == EventKind::ToolStart {
                if let Some(c) = &e.call {
                    streamed.insert(c.id.clone(), String::new());
                }
            } else if e.kind == EventKind::ToolArgs {
                if let Some(c) = &e.call {
                    streamed.entry(c.id.clone()).or_default().push_str(&e.text);
                }
            }
        }
        for c in &calls {
            let s = streamed.get(&c.id).unwrap();
            let parsed: Value = serde_json::from_str(s).unwrap();
            assert_eq!(parsed, Value::Object(c.arguments.clone()), "{chunk:?}");
            assert_eq!(*s, json_compact(&Value::Object(c.arguments.clone())), "{chunk:?}");
        }
    }
}

/// Python's `test_non_streaming_keeps_whole_call_events`.
#[test]
fn test_non_streaming_keeps_whole_call_events() {
    let w = weather();
    let reply = format!(
        " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>{EOT}");
    let mut p = GlimmerParser::new(true, Some(&w), false);
    let mut events = p.feed(&written(&reply));
    events.extend(p.finish());
    assert!(!events.iter().any(|e| matches!(e.kind, EventKind::ToolStart | EventKind::ToolArgs)));
    assert_eq!(
        merged(&events).last().unwrap(),
        &Merged::Call("get_weather".to_string(), json!({"city": "Paris"})));
}

/// Python's `test_no_invoke_is_content`.
#[test]
fn test_no_invoke_is_content() {
    let w = weather();
    let events = parse_t(
        &format!(" to=get_weather{MESSAGE}<atem:function_calls>hello</atem:function_calls>{EOT}"),
        Chunking::Whole,
        Some(&w));
    assert_eq!(
        merged(&events),
        vec![Merged::Content("<atem:function_calls>hello</atem:function_calls>".into())]);
}

/// Python's `test_plain_text_and_cut_off`.
#[test]
fn test_plain_text_and_cut_off() {
    assert_eq!(merged(&parse("plain words", Chunking::Whole)), vec![Merged::Content("plain words".into())]);
    assert_eq!(
        merged(&parse(&format!(" to=user{MESSAGE}cut off"), Chunking::Whole)),
        vec![Merged::Content("cut off".into())]);
}

/// Python's `test_without_tools_the_call_body_is_content`.
#[test]
fn test_without_tools_the_call_body_is_content() {
    let events = parse(&format!(" to=get_weather{MESSAGE}<atem:function_calls>{EOT}"), Chunking::Whole);
    assert!(!events.iter().any(|e| matches!(e.kind, EventKind::ToolStart | EventKind::ToolCall)));
    assert_eq!(merged(&events), vec![Merged::Content("<atem:function_calls>".into())]);
}

/// Python's `test_bare_header_opens_tool_call_after_text_or_reasoning`.
#[test]
fn test_bare_header_opens_tool_call_after_text_or_reasoning() {
    let w = weather();
    let call = format!(
        "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>{EOT}");
    for (opener, is_reasoning, body) in [(" to=commentary", false, "Checking."), (" to=self", true, "Plan.")] {
        for sep in [" ", ""] {
            let reply = format!("{opener}{MESSAGE}{body}{sep}to=get_weather{MESSAGE}{call}");
            for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
                let m = no_args(merged(&parse_t(&reply, chunk, Some(&w))));
                let want = vec![
                    if is_reasoning {
                        Merged::Reasoning(body.into())
                    } else {
                        Merged::Content(body.into())
                    },
                    Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
                ];
                assert_eq!(m, want, "{opener} {sep:?} {chunk:?}");
            }
        }
    }
}

/// Python's `test_bare_header_switches_text_and_reasoning_recipients`.
#[test]
fn test_bare_header_switches_text_and_reasoning_recipients() {
    let reply = format!(
        " to=self{MESSAGE}Think. to=commentary{MESSAGE}Working.to=self{MESSAGE}More. to=user{MESSAGE}Done.{EOT}");
    for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
        assert_eq!(
            merged(&parse(&reply, chunk)),
            vec![
                Merged::Reasoning("Think.".into()),
                Merged::Content("Working.".into()),
                Merged::Reasoning("More.".into()),
                Merged::Content("Done.".into())
            ],
            "{chunk:?}");
    }
}

/// Python's `test_back_to_back_tool_calls_and_trailing_text_with_bare_header`.
#[test]
fn test_back_to_back_tool_calls_and_trailing_text_with_bare_header() {
    let w = weather();
    let c1 = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                  <atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    let c2 = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                  <atem:parameter name=\"city\">London</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    let reply = format!(" to=get_weather{MESSAGE}{c1} to=get_weather{MESSAGE}{c2}{EOT}");
    for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
        assert_eq!(
            no_args(merged(&parse_t(&reply, chunk, Some(&w)))),
            vec![
                Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
                Merged::Call("get_weather".to_string(), json!({"city": "London"}))
            ],
            "{chunk:?}");
    }
    // First call is emitted as soon as the second bare header finishes, before <|eot|>.
    let mut p = GlimmerParser::new(true, Some(&w), true);
    let early = p.feed(&format!(" to=get_weather{M_MESSAGE}{c1} to=get_weather{M_MESSAGE}"));
    assert_eq!(
        no_args(merged(&early)),
        vec![Merged::Call("get_weather".to_string(), json!({"city": "Paris"}))]);
    assert_eq!(p.recipient, "get_weather");
    let mut more = p.feed(&format!("{c2}{M_EOT}"));
    more.extend(p.finish());
    assert_eq!(
        no_args(merged(&more)),
        vec![Merged::Call("get_weather".to_string(), json!({"city": "London"}))]);
    let reply_with_text = format!(" to=get_weather{MESSAGE}{c1} to=user{MESSAGE}Sunny.{EOT}");
    for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
        assert_eq!(
            no_args(merged(&parse_t(&reply_with_text, chunk, Some(&w)))),
            vec![
                Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
                Merged::Content("Sunny.".into())
            ],
            "{chunk:?}");
    }
}

/// Python's `test_bare_header_with_constrain_routes_and_holds_back_partials`.
#[test]
fn test_bare_header_with_constrain_routes_and_holds_back_partials() {
    let w = weather();
    let call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                    <atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    let reply = format!(
        " to=commentary{MESSAGE}Checking. to=get_weather constrain=json{MESSAGE}{call}\
             to=self constrain=json{MESSAGE}Think. to=commentary constrain=json{MESSAGE}Almost.\
             to=self constrain=json{MESSAGE}Again. to=user constrain=json{MESSAGE}Done.{EOT}");
    for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
        assert_eq!(
            no_args(merged(&parse_t(&reply, chunk, Some(&w)))),
            vec![
                Merged::Content("Checking.".into()),
                Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
                Merged::Reasoning("Think.".into()),
                Merged::Content("Almost.".into()),
                Merged::Reasoning("Again.".into()),
                Merged::Content("Done.".into())
            ],
            "{chunk:?}");
    }
    for (header, want_state, want_recipient) in [
        (format!(" to=get_weather constrain=json{MESSAGE}"), "call", "get_weather"),
        (format!(" to=user constrain=json{MESSAGE}"), "content", "user"),
        (format!(" to=commentary constrain=json{MESSAGE}"), "content", "commentary"),
        (format!(" to=self constrain=json{MESSAGE}"), "reasoning", "self"),
    ] {
        let mut p = GlimmerParser::new(true, Some(&w), true);
        p.feed(&written(&header));
        assert_eq!((state_name(p.state), p.recipient.as_str()), (want_state, want_recipient), "{header}");
    }
    // While streaming 1 char at a time, partial constrain= prefixes stay buffered.
    for partial in [
        " to=get_weather ",
        " to=get_weather c",
        " to=get_weather con",
        " to=get_weather constrain",
        " to=get_weather constrain=",
        " to=get_weather constrain=json",
    ] {
        let mut p = GlimmerParser::new(true, Some(&w), true);
        let mut emitted: Vec<Event> = Vec::new();
        for ch in format!(" to=commentary{M_MESSAGE}Hi.{partial}").chars() {
            emitted.extend(p.feed(&ch.to_string()));
        }
        assert_eq!(merged(&emitted), vec![Merged::Content("Hi.".into())], "{partial}");
        let fin = p.finish();
        assert_eq!(merged(&fin), vec![Merged::Content(partial.to_string())], "{partial}");
    }
}

/// Python's `test_quoted_bare_header_stays_in_reasoning`.
#[test]
fn test_quoted_bare_header_stays_in_reasoning() {
    let quoted = format!("Literal to=user{MESSAGE} secret");
    let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOT}");
    for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
        assert_eq!(
            merged(&parse_written(&reply, chunk, None)),
            vec![Merged::Reasoning(quoted.clone())],
            "{chunk:?}");
    }
}

/// Python's `test_bare_header_quoted_tool_stays_in_reasoning`.
#[test]
fn test_bare_header_quoted_tool_stays_in_reasoning() {
    let w = weather();
    let quoted = format!(" to=get_weather{MESSAGE}{CALLS}\n<atem:invoke name=\"get_weather\"></atem:invoke>{CALLS_END}");
    let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOT}");
    for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
        assert_eq!(
            merged(&parse_written(&reply, chunk, Some(&w))),
            vec![Merged::Reasoning(quoted.clone())],
            "{chunk:?}");
    }
}

/// Python's `test_bare_header_negative_plain_text_and_eof_tails`.
#[test]
fn test_bare_header_negative_plain_text_and_eof_tails() {
    let w = weather();
    for text in [
        "I want to go to the shop, to=be or not to be.",
        "walk over to",
        "hello to=",
        "hello to=get_weather con",
        "`--set-upstream to=origin`",
        "Photo=Bild und auto=Wagen",
        "x = dict(to=1)",
    ] {
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                merged(&parse_t(text, chunk, Some(&w))),
                vec![Merged::Content(text.to_string())],
                "{text} {chunk:?}");
        }
    }
    for tail in ["to", "to=", " to=get_weather con"] {
        let reply = format!(" to=user{MESSAGE}end {tail}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                merged(&parse_t(&reply, chunk, Some(&w))),
                vec![Merged::Content(format!("end {tail}"))],
                "{tail} {chunk:?}");
        }
    }
    // A bare header stuck onto a word inside a text message stays text.
    let glued = format!("xto=get_weather{MESSAGE}nope");
    let reply = format!(" to=user{MESSAGE}{glued}");
    for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
        assert_eq!(
            merged(&parse_t(&reply, chunk, Some(&w))),
            vec![Merged::Content(glued.clone())],
            "{chunk:?}");
    }
}

/// Python's `test_bare_header_length_limit_matches_full_and_streaming`.
#[test]
fn test_bare_header_length_limit_matches_full_and_streaming() {
    let w = weather();
    let prefix = "to=user constrain=";
    let exact_n = BARE_HEADER_MAX - prefix.chars().count() - MESSAGE.chars().count();
    // Exact limit (with and without leading space): recognized identically whole and chunked.
    for lead in ["", " "] {
        let reply = format!(
            " to=self{MESSAGE}plan.{lead}{prefix}{}{MESSAGE}answer{EOT}",
            "a".repeat(exact_n));
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                merged(&parse_t(&reply, chunk, Some(&w))),
                vec![Merged::Reasoning("plan.".into()), Merged::Content("answer".into())],
                "{lead:?} {chunk:?}");
        }
    }
    // One character past limit: stays reasoning identically whole and chunked.
    for lead in ["", " "] {
        let over = format!("{lead}{prefix}{}{MESSAGE}answer", "a".repeat(exact_n + 1));
        let reply = format!(" to=self{MESSAGE}plan.{over}{EOT}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                merged(&parse_t(&reply, chunk, Some(&w))),
                vec![Merged::Reasoning(format!("plan.{over}"))],
                "{lead:?} {chunk:?}");
        }
    }
    // A 500-char constrain value exceeds the 512-char core cap in both modes.
    let review_reply = format!(" to=self{MESSAGE}plan. to=user constrain={}{}answer{EOT}", "a".repeat(500), MESSAGE);
    assert_eq!(
        merged(&parse_t(&review_reply, Chunking::Fixed(1), Some(&w))),
        merged(&parse_t(&review_reply, Chunking::Whole, Some(&w))));
    // An overlong false bare header does not mask a valid short bare header after it.
    let after = format!(" to=a-{}-to=user{MESSAGE}ok", "b".repeat(500));
    let reply_after = format!(" to=self{MESSAGE}plan.{after}{EOT}");
    for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
        assert_eq!(
            merged(&parse_t(&reply_after, chunk, Some(&w))),
            merged(&parse_t(&reply_after, Chunking::Whole, Some(&w))),
            "{chunk:?}");
    }
    // The streaming holdback buffer stays strictly bounded at BARE_HEADER_MAX.
    let mut p = GlimmerParser::new(true, Some(&w), true);
    for ch in format!(" to=self{M_MESSAGE}plan. to=user constrain={} ", "a".repeat(2000))
        .chars()
    {
        p.feed(&ch.to_string());
        assert!(p.buf.chars().count() <= BARE_HEADER_MAX);
    }
}

// ─── JsonAnswer ─────────────────────────────────────────────────────────────────────────────

/// Python's `test_an_update_is_not_part_of_a_json_answer`.
#[test]
fn test_an_update_is_not_part_of_a_json_answer() {
    let reply = format!(
        " to=self{MESSAGE}Add them.{EOM}{START}assistant to=commentary{MESSAGE}Adding.{EOM}\
             {START}assistant to=user{MESSAGE}{{\"n\": 5}}{EOT}");
    for (grammar, want) in [
        (
            Some(json!({"kind": "json_schema", "schema": {}})),
            vec![Merged::Reasoning("Add them.Adding.".into()), Merged::Content("{\"n\": 5}".into())],
        ),
        (
            Some(json!({"kind": "tools"})),
            vec![Merged::Reasoning("Add them.".into()), Merged::Content("Adding.{\"n\": 5}".into())],
        ),
        (
            None,
            vec![Merged::Reasoning("Add them.".into()), Merged::Content("Adding.{\"n\": 5}".into())],
        ),
    ] {
        let mut parser = MuseGlimmer::new().parser_for_prompt(&json!([]), None, true, None, true, grammar.as_ref());
        let mut events = parser.feed(&written(&reply));
        events.extend(parser.finish());
        assert_eq!(merged(&events), want, "{grammar:?}");
    }
}

// ─── QuotedMarkers ──────────────────────────────────────────────────────────────────────────

fn text_of(events: &[Event]) -> (String, String) {
    let reasoning: String = events
        .iter()
        .filter(|e| e.kind == EventKind::Reasoning)
        .map(|e| e.text.as_str())
        .collect();
    let content: String = events
        .iter()
        .filter(|e| e.kind == EventKind::Content)
        .map(|e| e.text.as_str())
        .collect();
    (reasoning, content)
}

const Q_CHUNKS: [Option<usize>; 5] = [None, Some(1), Some(2), Some(5), Some(11)];

/// Python's `test_quoted_markers_stay_in_the_reasoning`.
#[test]
fn test_quoted_markers_stay_in_the_reasoning() {
    let quoted = "format: `<|eom|><|start|>assistant` suffix";
    let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOM}{M_START}assistant to=user{M_MESSAGE}OK{M_EOT}");
    for chunk in chunkings(&Q_CHUNKS) {
        assert_eq!(text_of(&parse_written(&reply, chunk, None)), (quoted.to_string(), "OK".to_string()), "{chunk:?}");
    }
}

/// Python's `test_a_quoted_message_marker_stays_in_the_reasoning`.
#[test]
fn test_a_quoted_message_marker_stays_in_the_reasoning() {
    let quoted = "the header ends at `<|message|>`";
    let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOM}{M_START}assistant to=user{M_MESSAGE}OK{M_EOT}");
    for chunk in chunkings(&Q_CHUNKS) {
        assert_eq!(text_of(&parse_written(&reply, chunk, None)), (quoted.to_string(), "OK".to_string()), "{chunk:?}");
    }
}

/// Python's `test_reasoning_that_quotes_markers_before_a_call`.
#[test]
fn test_reasoning_that_quotes_markers_before_a_call() {
    let w = weather();
    let quoted = "Key: reasoning_close = EOM + START + ROLE  i.e. `<|eom|><|start|>assistant` . That should work?";
    let call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                    <atem:parameter name=\"city\">Paris</atem:parameter>\n\
                    </atem:invoke>\n</atem:function_calls>";
    let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOM}{M_START}assistant to=get_weather{M_MESSAGE}{call}{M_EOT}");
    for chunk in chunkings(&Q_CHUNKS) {
        let events = parse_written(&reply, chunk, Some(&w));
        assert_eq!(text_of(&events), (quoted.to_string(), String::new()), "{chunk:?}");
        assert_eq!(
            merged(&events).last().unwrap(),
            &Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
            "{chunk:?}");
    }
}

/// Python's `test_quoted_markers_stay_in_the_answer_and_in_a_call`.
#[test]
fn test_quoted_markers_stay_in_the_answer_and_in_a_call() {
    let w = weather();
    let answer = "End the turn with `<|eot|>`, not `<|eom|>`.";
    let call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                    <atem:parameter name=\"city\">a<|eom|><|start|>b</atem:parameter>\n\
                    </atem:invoke>\n</atem:function_calls>";
    let reply = format!(" to=user{M_MESSAGE}{answer}{M_EOM}{M_START}assistant to=get_weather{M_MESSAGE}{call}{M_EOT}");
    for chunk in chunkings(&Q_CHUNKS) {
        let events = parse_written(&reply, chunk, Some(&w));
        assert_eq!(text_of(&events), (String::new(), answer.to_string()), "{chunk:?}");
        assert_eq!(
            merged(&events).last().unwrap(),
            &Merged::Call("get_weather".to_string(), json!({"city": "a<|eom|><|start|>b"})),
            "{chunk:?}");
    }
}
