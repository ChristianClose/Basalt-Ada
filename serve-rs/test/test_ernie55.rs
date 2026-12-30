use super::*;
use crate::dialect::{dialect_for, Dialect};
use serde_json::json;

/// Python's `render` call shape: the kwargs as a map.
fn render(
    messages: &Value,
    tools: Option<Value>,
    add_generation_prompt: bool,
    kwargs: &[(&str, Value)],
) -> Result<String, TemplateRequestError> {
    let kwargs: Map<String, Value> = kwargs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    Ernie55Template.render(messages, tools.as_ref(), add_generation_prompt, &kwargs)
}

/// Python's `ParserTests.TOOLS`: the calc schema kitchen sink.
fn tools() -> Vec<Value> {
    vec![json!({
        "name": "calc",
        "parameters": {
            "type": "object",
            "properties": {
                "expr": {"type": "string"},
                "precision": {"type": "integer"},
                "verbose": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
        },
    })]
}

/// Python's `parse`: feed `text` in the pieces the `cuts` (character indices) name, then finish;
/// return (reasoning, content, completed calls, the streamed argument JSON per call in tool_start
/// order).
fn parse(
    text: &str,
    thinking: bool,
    cuts: &[usize],
    tools: Option<&[Value]>,
    stream_tools: bool,
) -> (String, String, Vec<ToolCall>, Vec<String>) {
    let mut p = Ernie55Parser::new(thinking, tools, stream_tools);
    let chars: Vec<char> = text.chars().collect();
    let mut cut_points: Vec<usize> = cuts.to_vec();
    cut_points.push(chars.len());
    let mut events: Vec<Event> = Vec::new();
    let mut last = 0;
    for &c in &cut_points {
        let c = c.min(chars.len());
        let piece: String = if c > last {
            chars[last..c].iter().collect()
        } else {
            String::new()
        };
        events.extend(p.feed(&piece));
        last = c;
    }
    events.extend(p.finish());
    let reasoning: String = events
        .iter()
        .filter(|e| e.kind == EventKind::Reasoning)
        .map(|e| e.text.clone())
        .collect();
    let content: String = events
        .iter()
        .filter(|e| e.kind == EventKind::Content)
        .map(|e| e.text.clone())
        .collect();
    let done: Vec<ToolCall> = events
        .iter()
        .filter(|e| e.kind == EventKind::ToolCall)
        .filter_map(|e| e.call.clone())
        .collect();
    let mut streamed: HashMap<String, String> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for e in &events {
        match e.kind {
            EventKind::ToolStart => {
                if let Some(c) = &e.call {
                    streamed.insert(c.id.clone(), String::new());
                    order.push(c.id.clone());
                }
            }
            EventKind::ToolArgs => {
                if let Some(c) = &e.call {
                    streamed
                        .entry(c.id.clone())
                        .or_default()
                        .push_str(&e.text);
                }
            }
            _ => {}
        }
    }
    let streamed_list: Vec<String> = order
        .iter()
        .map(|id| streamed.get(id).cloned().unwrap_or_default())
        .collect();
    (reasoning, content, done, streamed_list)
}

/// Every cut point from 1 to len-1: Python's `list(range(1, len(text)))`.
fn all_cuts(text: &str) -> Vec<usize> {
    let len = text.chars().count();
    (1..len).collect()
}

/// A deterministic stand-in for Python's `random.Random(42).sample`: `count` scattered cut points
/// in `(1, len)`. The test's point is that any split boundary parses identically; a fixed scatter
/// covers the interesting boundaries.
fn scattered_cuts(text: &str, count: usize) -> Vec<usize> {
    let len = text.chars().count();
    let mut state: u64 = 42;
    let mut seen: Vec<usize> = Vec::new();
    let mut guard = 0;
    while seen.len() < count && guard < 10_000 {
        guard += 1;
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let candidate = 1 + ((state >> 33) as usize) % len.saturating_sub(1).max(1);
        if (1..len).contains(&candidate) && !seen.contains(&candidate) {
            seen.push(candidate);
        }
    }
    seen.sort();
    seen
}

// ---- RenderTests ----

#[test]
fn simple_thinking_default() {
    let out = render(&json!([{"role": "user", "content": "hi"}]), None, true, &[]).unwrap();
    let want = format!(
        "{MASK}{START}system\n{GLOBAL_START}\nreasoning_effort=high\n{GLOBAL_END}{END}\n{START}user\nhi{END}\n{START}assistant\n{THINK}"
    );
    assert_eq!(out, want);
}

#[test]
fn thinking_off() {
    let out = render(
        &json!([{"role": "user", "content": "hi"}]),
        None,
        true,
        &[("enable_thinking", json!(false))],
    )
    .unwrap();
    let want = format!(
        "{MASK}{START}system\n{GLOBAL_START}\n{GLOBAL_END}{END}\n{START}user\nhi{END}\n{START}assistant\n{THINK}{THINK_END}"
    );
    assert_eq!(out, want);
}

#[test]
fn system_and_efforts() {
    let msgs = json!([
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "2+2?"},
    ]);
    for eff in ["low", "medium", "high"] {
        let out = render(&msgs, None, true, &[("reasoning_effort", json!(eff))]).unwrap();
        assert!(out.contains(&format!("{SYS_START}\nBe terse.\n{SYS_END}\n")));
        assert!(out.contains(&format!("{GLOBAL_START}\nreasoning_effort={eff}\n{GLOBAL_END}")));
    }
    assert!(render(&msgs, None, true, &[("reasoning_effort", json!("bogus"))]).is_err());
}

#[test]
fn tools_and_round_trip() {
    let tools = json!([{
        "name": "get_weather",
        "description": "Weather lookup",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        },
    }]);
    let msgs = json!([
        {"role": "user", "content": "Weather in Berlin and Munich?"},
        {
            "role": "assistant",
            "content": "Checking.",
            "reasoning_content": "call both cities",
            "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Berlin", "days": 2}}},
                {"function": {"name": "get_weather", "arguments": "{\"city\": \"Munich\", \"days\": 1}"}},
            ],
        },
        {"role": "tool", "content": "15C"},
        {"role": "tool", "content": "17C"},
    ]);
    let out = render(&msgs, Some(tools), true, &[]).unwrap();
    assert!(out.contains("\nparallel_tool_calls=True\n"));
    assert!(out.contains(&format!("\n{TOOL_LIST_START}\n[")));
    assert!(out.contains(&format!("]\n{TOOL_LIST_END}{END}\n")));
    let frag = format!(
        "{START}assistant\n{THINK}call both cities{THINK_END}Checking.{}\n<invoke name=\"get_weather\"><parameter name=\"city\">Berlin</parameter><parameter name=\"days\">2</parameter></invoke>\n<invoke name=\"get_weather\"><parameter name=\"city\">Munich</parameter><parameter name=\"days\">1</parameter></invoke>\n{CALL_END}{END}\n",
        CALL
    );
    assert!(out.contains(&frag), "the assistant round trip is missing; got:\n{out}");
    // Consecutive tool messages share one tool turn block
    assert!(out.contains(&format!(
        "{START}tool\n{OUTPUT}15C{OUTPUT_END}\n{OUTPUT}17C{OUTPUT_END}{END}\n{START}assistant\n{THINK}"
    )));
}

#[test]
fn preserve_thinking_switch() {
    let msgs = json!([
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ans1", "reasoning_content": "THOUGHT-ONE"},
        {"role": "user", "content": "second"},
    ]);
    let kept = render(&msgs, None, true, &[("preserve_thinking", json!(true))]).unwrap();
    let dropped =
        render(&msgs, None, true, &[("preserve_thinking", json!(false))]).unwrap();
    assert!(kept.contains("THOUGHT-ONE"));
    assert!(!dropped.contains("THOUGHT-ONE"));
    assert!(dropped.contains(&format!("{START}assistant\n{THINK}{THINK_END}ans1{END}\n")));
}

#[test]
fn no_generation_prompt() {
    let out =
        render(&json!([{"role": "user", "content": "hi"}]), None, false, &[]).unwrap();
    assert!(out.ends_with(&format!("{START}user\nhi{END}")));
}

#[test]
fn empty_and_whitespace_string_tool_arguments() {
    let base_msg = |args: Option<Value>| {
        let mut function = json!({"name": "ping"});
        if let Some(a) = args {
            function["arguments"] = a;
        }
        json!([
            {"role": "user", "content": "ping"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": function}]},
        ])
    };
    let expected =
        render(&base_msg(None), None, true, &[("enable_thinking", json!(false))]).unwrap();
    assert!(expected.contains(&format!(
        "{CALL}\n<invoke name=\"ping\"></invoke>\n{CALL_END}"
    )));
    for empty_args in [json!(""), json!("   "), json!("\t\n "), json!(null)] {
        let out = render(
            &base_msg(Some(empty_args)),
            None,
            true,
            &[("enable_thinking", json!(false))],
        )
        .unwrap();
        assert_eq!(out, expected);
    }
    // A string that is not JSON, and one that is not an object: both refused.
    assert!(render(
        &base_msg(Some(json!("{invalid"))),
        None,
        true,
        &[("enable_thinking", json!(false))]
    )
    .is_err());
    assert!(render(
        &base_msg(Some(json!([1, 2]))),
        None,
        true,
        &[("enable_thinking", json!(false))]
    )
    .is_err());
}

// ---- ParserTests ----

#[test]
fn reasoning_and_content() {
    let text = format!("step 1\nstep 2{THINK_END}The answer is 42.");
    let (r, c, calls, _) = parse(&text, true, &[], None, true);
    assert_eq!(r, "step 1\nstep 2");
    assert_eq!(c, "The answer is 42.");
    assert!(calls.is_empty());
}

#[test]
fn no_thinking_mode() {
    let (r, c, calls, _) = parse("Direct answer.", false, &[], None, true);
    assert_eq!(r, "");
    assert_eq!(c, "Direct answer.");
    assert!(calls.is_empty());
}

#[test]
fn parallel_tool_calls_streaming_all_splits() {
    let text = format!(
        "let me compute{THINK_END}Running tools.{}<invoke name=\"calc\"><parameter name=\"expr\">123</parameter><parameter name=\"precision\">4</parameter><parameter name=\"verbose\">true</parameter><parameter name=\"tags\">[\"a\", \"b\"]</parameter></invoke>\n<invoke name=\"calc\"><parameter name=\"expr\">2+2</parameter></invoke>\n{CALL_END}",
        CALL
    );
    let tool_list = tools();
    for cuts in [vec![], all_cuts(&text), scattered_cuts(&text, 25)] {
        let (r, c, calls, streamed) = parse(&text, true, &cuts, Some(&tool_list), true);
        assert_eq!(r, "let me compute", "{} cuts", cuts.len());
        assert_eq!(c, "Running tools.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "calc");
        assert_eq!(
            Value::Object(calls[0].arguments.clone()),
            json!({"expr": "123", "precision": 4, "verbose": true, "tags": ["a", "b"]})
        );
        assert_eq!(Value::Object(calls[1].arguments.clone()), json!({"expr": "2+2"}));
        assert_eq!(
            serde_json::from_str::<Value>(&streamed[0]).unwrap(),
            json!({"expr": "123", "precision": 4, "verbose": true, "tags": ["a", "b"]})
        );
        assert_eq!(
            serde_json::from_str::<Value>(&streamed[1]).unwrap(),
            json!({"expr": "2+2"})
        );
    }
}

#[test]
fn thinking_directly_into_call() {
    let text = format!(
        "need calc{}<invoke name=\"calc\"><parameter name=\"expr\">x</parameter></invoke>\n{CALL_END}",
        CALL
    );
    let (r, c, calls, _) = parse(&text, true, &[], Some(&tools()), true);
    assert_eq!(r, "need calc");
    assert_eq!(c, "");
    assert_eq!(calls.len(), 1);
    assert_eq!(Value::Object(calls[0].arguments.clone()), json!({"expr": "x"}));
}

#[test]
fn non_call_block_falls_back_to_content() {
    let text = format!("{THINK_END}{CALL}not an invoke");
    let (r, c, calls, _) = parse(&text, true, &[], None, true);
    assert_eq!(r, "");
    assert_eq!(c, format!("{CALL}not an invoke"));
    assert!(calls.is_empty());
}

#[test]
fn truncated_call_closes_streamed_json() {
    let text = format!(
        "{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">hel"
    );
    let (r, c, calls, streamed) = parse(&text, true, &[], Some(&tools()), true);
    let _ = (r, c);
    assert!(calls.is_empty());
    assert_eq!(
        serde_json::from_str::<Value>(&streamed[0]).unwrap(),
        json!({"expr": "hel"})
    );
}

#[test]
fn reopened_and_stray_think_tags_never_leak() {
    // Redundant opening <ernie:think> inside reasoning, reopened <ernie:think> in content, and
    // stray </ernie:think>.
    let cases: Vec<(bool, String, String, String)> = vec![
        (
            true,
            format!("{THINK}thought 1{THINK_END}part 1{THINK}thought 2{THINK_END}part 2{THINK_END}"),
            "thought 1thought 2".to_string(),
            "part 1part 2".to_string(),
        ),
        (
            false,
            format!("pre{THINK}hidden thought{THINK_END}post{THINK_END}"),
            "hidden thought".to_string(),
            "prepost".to_string(),
        ),
        (
            true,
            format!("r1{THINK_END}c1{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{CALL_END}{THINK}r2{THINK_END}c2"),
            "r1r2".to_string(),
            "c1c2".to_string(),
        ),
        // Malformed tool-call opener followed by a think block must parse identically across any
        // split boundary.
        (
            false,
            format!("{CALL}not-a-call{THINK}hidden{THINK_END}after"),
            "hidden".to_string(),
            format!("{CALL}not-a-callafter"),
        ),
        (
            false,
            format!("{CALL}<invoke name=\"broken\"{THINK}hidden{THINK_END}after"),
            "hidden".to_string(),
            format!("{CALL}<invoke name=\"broken\"after"),
        ),
    ];
    let tool_list = tools();
    for (thinking, text, exp_r, exp_c) in &cases {
        for step in [1, 2, 3, 7, 1000] {
            let len = text.chars().count();
            let cuts: Vec<usize> = (step..len).step_by(step).collect();
            let (r, c, _, _) = parse(text, *thinking, &cuts, Some(&tool_list), true);
            assert_eq!(&r, exp_r, "step {step}");
            assert_eq!(&c, exp_c, "step {step}");
            assert!(!r.contains(THINK) && !c.contains(THINK), "the think opener never leaks");
            assert!(!r.contains(THINK_END) && !c.contains(THINK_END), "the think close never leaks");
        }
    }

    // Explicit split vs. unsplit comparison right after the malformed call prefix.
    let malformed = format!("{CALL}not-a-call{THINK}hidden{THINK_END}after");
    let split_at = format!("{CALL}not-a-call").chars().count();
    let (r_one, c_one, _, _) = parse(&malformed, false, &[], Some(&tool_list), true);
    let (r_two, c_two, _, _) =
        parse(&malformed, false, &[split_at], Some(&tool_list), true);
    let expected_content = format!("{CALL}not-a-callafter");
    assert_eq!(
        (r_one.as_str(), c_one.as_str()),
        ("hidden", expected_content.as_str())
    );
    assert_eq!(
        (r_one.as_str(), c_one.as_str()),
        (r_two.as_str(), c_two.as_str())
    );
}

#[test]
fn missing_invoke_end_before_call_end_emits_call_and_trailing_content() {
    let cases: Vec<(String, Vec<(String, Value)>, String)> = vec![
        (
            format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">2+2</parameter>\n{CALL_END}Hello"),
            vec![("calc".to_string(), json!({"expr": "2+2"}))],
            "Hello".to_string(),
        ),
        (
            format!("{THINK_END}{CALL}\n<invoke name=\"ping\">\n{CALL_END}Hello"),
            vec![("ping".to_string(), json!({}))],
            "Hello".to_string(),
        ),
        (
            format!(
                "{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n<invoke name=\"calc\"><parameter name=\"expr\">2</parameter>{CALL_END}Hello"
            ),
            vec![
                ("calc".to_string(), json!({"expr": "1"})),
                ("calc".to_string(), json!({"expr": "2"})),
            ],
            "Hello".to_string(),
        ),
    ];
    let tool_list = tools();
    for (text, want_calls, want_content) in &cases {
        let cut_sets: Vec<Vec<usize>> =
            vec![vec![], all_cuts(text), (3..text.chars().count()).step_by(3).collect()];
        for cuts in &cut_sets {
            let (_, c, calls, streamed) =
                parse(text, true, cuts, Some(&tool_list), true);
            let got: Vec<(String, Value)> = calls
                .iter()
                .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
                .collect();
            assert_eq!(&got, want_calls, "{} cuts", cuts.len());
            let streamed_parsed: Vec<Value> =
                streamed.iter().map(|s| serde_json::from_str(s).unwrap()).collect();
            let want_streamed: Vec<Value> =
                want_calls.iter().map(|(_, a)| a.clone()).collect();
            assert_eq!(streamed_parsed, want_streamed);
            assert_eq!(&c, want_content);
            assert!(!c.contains(CALL));
            assert!(!c.contains(CALL_END));
        }
        let (_, c_ns, calls_ns, streamed_ns) =
            parse(text, true, &[], Some(&tool_list), false);
        let got: Vec<(String, Value)> = calls_ns
            .iter()
            .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
            .collect();
        assert_eq!(&got, want_calls);
        assert!(streamed_ns.is_empty());
        assert_eq!(&c_ns, want_content);
    }
}

#[test]
fn stray_or_malformed_text_inside_invoke_recovers_without_stall() {
    let stray_cases: Vec<(String, Value, String)> = vec![
        (
            format!("{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1+1</parameter>oops stray text"),
            json!({"expr": "1+1"}),
            "oops stray text".to_string(),
        ),
        (
            format!("{CALL}\n<invoke name=\"calc\"><parameter bad=\"1\">1</parameter>Hello after."),
            json!({}),
            "<parameter bad=\"1\">1</parameter>Hello after.".to_string(),
        ),
        (
            format!("{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></extra>Hello"),
            json!({"expr": "1"}),
            "</extra>Hello".to_string(),
        ),
        (
            format!("{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invalid>Hello"),
            json!({"expr": "1"}),
            "</invalid>Hello".to_string(),
        ),
        (
            format!("{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter><impossible>Hello"),
            json!({"expr": "1"}),
            "<impossible>Hello".to_string(),
        ),
    ];
    let tool_list = tools();
    for (text, want_streamed, want_content) in &stray_cases {
        let cut_sets: Vec<Vec<usize>> = vec![
            vec![],
            all_cuts(text),
            (4..text.chars().count()).step_by(4).collect(),
        ];
        for cuts in &cut_sets {
            let (_, c, calls, streamed) = parse(text, false, cuts, Some(&tool_list), true);
            assert!(calls.is_empty(), "{} cuts", cuts.len());
            assert_eq!(streamed.len(), 1);
            assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), *want_streamed);
            assert_eq!(&c, want_content);
            assert!(!c.contains(CALL));
        }
        let (r, c_ns, calls_ns, streamed_ns) =
            parse(text, false, &[], Some(&tool_list), false);
        assert!(r.is_empty());
        assert!(calls_ns.is_empty());
        assert!(streamed_ns.is_empty());
        assert_eq!(&c_ns, want_content);
    }

    // An unclosed invoke followed immediately by a valid second invoke still parses the second.
    let second = format!(
        "{CALL}\n<invoke name=\"broken\">\n<invoke name=\"calc\"><parameter name=\"expr\">2</parameter></invoke>\n{CALL_END}"
    );
    let cut_sets: Vec<Vec<usize>> =
        vec![vec![], vec![10, 35], all_cuts(&second)];
    for cuts in &cut_sets {
        let (_, c, calls, streamed) = parse(&second, false, cuts, Some(&tool_list), true);
        let got: Vec<(String, Value)> = calls
            .iter()
            .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
            .collect();
        assert_eq!(got, vec![("calc".to_string(), json!({"expr": "2"}))], "{} cuts", cuts.len());
        let streamed_parsed: Vec<Value> =
            streamed.iter().map(|s| serde_json::from_str(s).unwrap()).collect();
        assert_eq!(streamed_parsed, vec![json!({}), json!({"expr": "2"})]);
        assert_eq!(c, "");
    }
}

#[test]
fn missing_call_end_after_invoke_does_not_leak_opener() {
    let cases: Vec<(String, String, String)> = vec![
        (
            format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\nAnswer text"),
            "".to_string(),
            "Answer text".to_string(),
        ),
        (
            format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>Answer text"),
            "".to_string(),
            "Answer text".to_string(),
        ),
        (
            format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n"),
            "".to_string(),
            "".to_string(),
        ),
        (
            format!("{THINK_END}{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{THINK}more thought{THINK_END}Answer text"),
            "more thought".to_string(),
            "Answer text".to_string(),
        ),
    ];
    let tool_list = tools();
    for (text, want_r, want_c) in &cases {
        let cut_sets: Vec<Vec<usize>> = vec![
            vec![],
            all_cuts(text),
            (5..text.chars().count()).step_by(5).collect(),
        ];
        for cuts in &cut_sets {
            let (r, c, calls, streamed) = parse(text, true, cuts, Some(&tool_list), true);
            assert_eq!(&r, want_r, "{} cuts", cuts.len());
            assert_eq!(&c, want_c);
            assert!(!c.contains(CALL));
            let got: Vec<(String, Value)> = calls
                .iter()
                .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
                .collect();
            assert_eq!(got, vec![("calc".to_string(), json!({"expr": "1"}))]);
            let streamed_parsed: Vec<Value> =
                streamed.iter().map(|s| serde_json::from_str(s).unwrap()).collect();
            assert_eq!(streamed_parsed, vec![json!({"expr": "1"})]);
        }
    }
}

#[test]
fn uncalled_block_preserves_literal_text_and_resets_per_block() {
    let tool_list = tools();
    // An uncalled block preserves literal text across all splits
    let uncalled = format!("{THINK_END}{CALL}not a call");
    for cuts in [vec![], all_cuts(&uncalled)] {
        let (_, c, calls, _) = parse(&uncalled, true, &cuts, None, true);
        assert_eq!(c, format!("{CALL}not a call"));
        assert!(calls.is_empty());
    }

    // Prose opener before a real call block preserves the prose and parses the real call
    let mixed = format!(
        "Use {CALL} to call tools.\n{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{CALL_END}"
    );
    for cuts in [vec![], all_cuts(&mixed)] {
        let (_, c, calls, _) = parse(&mixed, false, &cuts, Some(&tool_list), true);
        assert_eq!(c, format!("Use {CALL} to call tools.\n"), "{} cuts", cuts.len());
        let got: Vec<(String, Value)> = calls
            .iter()
            .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
            .collect();
        assert_eq!(got, vec![("calc".to_string(), json!({"expr": "1"}))]);
    }

    // A trailing non-call opener after a completed call block is preserved even at EOF
    let trailing = format!(
        "{CALL}\n<invoke name=\"calc\"><parameter name=\"expr\">1</parameter></invoke>\n{CALL_END} see {CALL}<inv"
    );
    for cuts in [vec![], all_cuts(&trailing)] {
        let (_, c, calls, _) = parse(&trailing, false, &cuts, Some(&tool_list), true);
        assert_eq!(c, format!(" see {CALL}<inv"), "{} cuts", cuts.len());
        let got: Vec<(String, Value)> = calls
            .iter()
            .map(|x| (x.name.clone(), Value::Object(x.arguments.clone())))
            .collect();
        assert_eq!(got, vec![("calc".to_string(), json!({"expr": "1"}))]);
    }
}

// ---- DialectAndServiceTests (the service-level tests land with p4-router-service) ----

#[test]
fn registry_and_properties() {
    let d = dialect_for(Some("ernie55"), None, None).expect("ernie55 resolves");
    assert_eq!(d.name(), "ernie55");
    assert!(!d.uses_template_source());
    assert_eq!(d.stop_texts(), &[END, MASK]);
    assert_eq!(d.reasoning_close(), THINK_END);
    assert!(d.forced_call_ends_reply());
    assert_eq!(d.call_newlines(), 0);
    assert_eq!(d.effort_level(&json!("low")).unwrap(), json!("low"));
    assert_eq!(d.effort_level(&json!("medium")).unwrap(), json!("medium"));
    assert_eq!(d.effort_level(&json!("high")).unwrap(), json!("high"));
    assert_eq!(d.effort_level(&json!("max")).unwrap(), json!("high"));
    assert_eq!(d.effort_level(&json!("xhigh")).unwrap(), json!("high"));
    let err = d.effort_level(&json!(50)).unwrap_err();
    assert_eq!(err, "unknown reasoning effort 50: use none, low, medium, high or max");
    assert_eq!(
        d.forced_opening(Some("foo")),
        format!("{CALL}\n<invoke name=\"foo\">")
    );
    assert_eq!(d.forced_opening(None), format!("{CALL}\n<invoke name=\""));
    let caps = d.caps();
    assert!(caps.supports_tool_calls && caps.supports_parallel_tool_calls);
    assert!(caps.supports_reasoning_effort && caps.supports_system_role);
    assert!(caps.supports_preserve_reasoning);
}

#[test]
fn the_dialect_marks_its_own_tokens_from_f2500() {
    let d = Ernie55::new();
    let tags = d.literal_tags(&[]);
    // The own tokens carry marks F2500.. in OWN_TOKENS order, longest first like the tokenizer.
    for (k, token) in OWN_TOKENS.iter().enumerate() {
        let mark = char::from_u32(MARK0 + k as u32).unwrap();
        assert!(
            tags.contains(&(token.to_string(), mark.to_string())),
            "{token} is marked"
        );
    }
    let lengths: Vec<usize> = tags.iter().map(|(t, _)| t.len()).collect();
    let mut sorted = lengths.clone();
    sorted.sort_by(|a, b| b.cmp(a));
    assert_eq!(lengths, sorted, "longest first");
}

#[test]
fn video_text_is_refused_like_the_base() {
    let d = Ernie55::new();
    let result = std::panic::catch_unwind(|| Dialect::video_text(&d, &[0.0, 1.0], 4));
    assert!(result.is_err(), "Python's base Dialect raises NotImplementedError");
}
