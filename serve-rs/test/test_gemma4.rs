use super::*;
use serde_json::json;

fn tols() -> Vec<Value> {
    vec![
        json!({"name": "get_weather", "description": "Get weather",
               "parameters": {"type": "object",
                              "properties": {"city": {"type": "string", "description": "City"},
                                             "n": {"type": "integer"}},
                              "required": ["city"]}}),
        json!({"name": "f", "description": "A function"}),
    ]
}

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
                    out.push(Merged::Call(
                        c.name.clone(),
                        Value::Object(c.arguments.clone()),
                    ));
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

#[derive(Debug, Clone, Copy)]
enum Chunking {
    Whole,
    Fixed(usize),
    Random(u64),
}

/// Python's `splits`: the whole reply, fixed chunk sizes, and random.Random-seeded chunkings.
fn splits() -> Vec<Chunking> {
    let mut v = vec![Chunking::Whole];
    for n in [1, 2, 3, 5, 8, 13] {
        v.push(Chunking::Fixed(n));
    }
    for seed in 0..20 {
        v.push(Chunking::Random(seed));
    }
    v
}

fn feed_chunks(
    text: &str,
    chunk: Chunking,
    tools: Option<&[Value]>,
    thinking: bool,
    stream_tools: bool,
    reply_opens_think: bool,
) -> Vec<Event> {
    let mut p = Gemma4Parser::new(thinking, tools, stream_tools, reply_opens_think);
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
        Chunking::Random(seed) => {
            // A deterministic LCG stands in for Python's random.Random(seed).randint(1, 9): the point is varied
            // chunk sizes, and the parser must be chunk-invariant.
            let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut i = 0;
            while i < chars.len() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let n = 1 + ((state >> 33) as usize) % 9;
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

/// Python's `parse` with its default options (tools=TOOLS, thinking=False, stream_tools=True).
fn parse(text: &str, chunk: Chunking) -> Vec<Event> {
    feed_chunks(text, chunk, Some(&tols()), false, true, false)
}

#[derive(Clone, Debug, Default)]
struct Opts {
    no_tools: bool,
    empty_tools: bool,
    thinking: bool,
    no_stream: bool,
    reply_opens_think: bool,
}

impl Opts {
    fn tools(&self) -> Option<Vec<Value>> {
        if self.no_tools {
            None
        } else if self.empty_tools {
            Some(vec![])
        } else {
            Some(tols())
        }
    }
}

fn agree_opts(reply: &str, want: Vec<Merged>, o: Opts) {
    let tools = o.tools();
    let tools_ref = tools.as_deref();
    for chunk in splits() {
        let events = feed_chunks(
            reply,
            chunk,
            tools_ref,
            o.thinking,
            !o.no_stream,
            o.reply_opens_think,
        );
        assert_eq!(
            merged(&events),
            want,
            "reply={reply:?} chunk={chunk:?} opts={o:?}"
        );
    }
}

/// Python's `self.agree(reply, want)` with the default options.
fn agree(reply: &str, want: Vec<Merged>) {
    agree_opts(reply, want, Opts::default());
}

/// Python's `call(name, body)`.
fn call(name: &str, body: &str) -> String {
    format!("{CALL}call:{name}{{{body}}}{CALL_END}")
}

/// The streamed `tool_args` text of a set of events.
fn streamed(events: &[Event]) -> String {
    events
        .iter()
        .filter(|e| e.kind == EventKind::ToolArgs)
        .map(|e| e.text.as_str())
        .collect()
}

/// The `(name, arguments)` of each `tool_call` event.
fn calls_of(events: &[Event]) -> Vec<(String, Value)> {
    events
        .iter()
        .filter(|e| e.kind == EventKind::ToolCall)
        .map(|e| {
            let c = e.call.as_ref().unwrap();
            (c.name.clone(), Value::Object(c.arguments.clone()))
        })
        .collect()
}

// ─── Parse: the reply's thinking, answer and calls, whole and streamed in pieces ──────────

/// Python's `test_a_plain_answer`.
#[test]
fn test_a_plain_answer() {
    agree("Four.", vec![Merged::Content("Four.".to_string())]);
}

/// Python's `test_thinking_then_the_answer`.
#[test]
fn test_thinking_then_the_answer() {
    let reply = format!("{HEAD}Let me see.\nTwo and two.{CLOSE}Four.");
    agree(
        &reply,
        vec![
            Merged::Reasoning("Let me see.\nTwo and two.".to_string()),
            Merged::Content("Four.".to_string()),
        ],
    );
    // thinking=True
    let tools = tols();
    agree_opts(
        &reply,
        vec![
            Merged::Reasoning("Let me see.\nTwo and two.".to_string()),
            Merged::Content("Four.".to_string()),
        ],
        Opts {
            thinking: true,
            ..Default::default()
        },
    );
    let _ = tools;
}

/// Python's `test_thinking_the_prompt_already_opened`.
#[test]
fn test_thinking_the_prompt_already_opened() {
    let reply = format!("Got it.{CLOSE}Sunny.");
    agree_opts(
        &reply,
        vec![
            Merged::Reasoning("Got it.".to_string()),
            Merged::Content("Sunny.".to_string()),
        ],
        Opts {
            thinking: true,
            ..Default::default()
        },
    );
}

/// Python's `test_an_empty_thought_channel`.
#[test]
fn test_an_empty_thought_channel() {
    let reply = format!("{HEAD}{CLOSE}Four.");
    let want = vec![Merged::Content("Four.".to_string())];
    agree_opts(
        &reply,
        want.clone(),
        Opts {
            thinking: true,
            ..Default::default()
        },
    );
    agree(&reply, want);
}

/// Python's `test_thinking_the_model_opens_when_it_was_not_asked`.
#[test]
fn test_thinking_the_model_opens_when_it_was_not_asked() {
    let reply = format!("{HEAD}hm{CLOSE}Four.");
    agree(
        &reply,
        vec![
            Merged::Reasoning("hm".to_string()),
            Merged::Content("Four.".to_string()),
        ],
    );
}

/// Python's `test_markup_that_is_not_a_marker_is_text`.
#[test]
fn test_markup_that_is_not_a_marker_is_text() {
    agree(
        "a <b> and <|chan",
        vec![Merged::Content("a <b> and <|chan".to_string())],
    );
    agree(
        &(CHANNEL.to_string() + "other\nx"),
        vec![Merged::Content(format!("{CHANNEL}other\nx"))],
    );
    agree(
        &("1 < 2 ".to_string() + CHANNEL + "tho"),
        vec![Merged::Content(format!("1 < 2 {CHANNEL}tho"))],
    );
    agree_opts(
        "why <|tool_call>x",
        vec![Merged::Content("why <|tool_call>x".to_string())],
        Opts {
            no_tools: true,
            ..Default::default()
        },
    );
}

/// Python's `test_an_empty_thought_without_a_newline`.
#[test]
fn test_an_empty_thought_without_a_newline() {
    let header = THOUGHT; // HEAD.rstrip("\n")
    let weather = call("get_weather", "city:<|\"|>Paris<|\"|>");
    let want = vec![
        Merged::Args("{\"city\":\"Paris\"}".to_string()),
        Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
    ];
    let option_sets = [
        Opts::default(),
        Opts {
            thinking: true,
            ..Default::default()
        },
        Opts {
            thinking: true,
            reply_opens_think: true,
            ..Default::default()
        },
    ];
    for o in option_sets {
        agree_opts(&format!("{header}{weather}"), want.clone(), o.clone());
        agree_opts(&format!("{header}{CLOSE}{weather}"), want.clone(), o.clone());
        agree_opts(&format!("{header}{CALL_END}"), vec![], o.clone());
    }
    let mut want2 = vec![Merged::Content("On it.".to_string())];
    want2.extend(want.clone());
    agree(&format!("On it.{header}{weather}"), want2);
}

/// Python's `test_an_empty_thought_keeps_unoffered_calls_as_text`.
#[test]
fn test_an_empty_thought_keeps_unoffered_calls_as_text() {
    let header = THOUGHT;
    agree_opts(
        &format!("{header}{CALL}x"),
        vec![Merged::Content(format!("{CALL}x"))],
        Opts {
            no_tools: true,
            ..Default::default()
        },
    );
    agree(
        &format!("{header}s\nx"),
        vec![Merged::Content(format!("{header}s\nx"))],
    );
    agree(
        &format!("{header} {CLOSE}"),
        vec![Merged::Content(format!("{header} {CLOSE}"))],
    );
    agree(
        &format!("{header}<|too"),
        vec![Merged::Content(format!("{header}<|too"))],
    );
}

/// Python's `test_one_call`.
#[test]
fn test_one_call() {
    let reply = format!(
        "{HEAD}Search.{CLOSE}{}",
        call("get_weather", "city:<|\"|>Paris<|\"|>,n:3")
    );
    let want = vec![
        Merged::Reasoning("Search.".to_string()),
        Merged::Args("{\"city\":\"Paris\",\"n\":3}".to_string()),
        Merged::Call(
            "get_weather".to_string(),
            json!({"city": "Paris", "n": 3}),
        ),
    ];
    agree_opts(
        &reply,
        want,
        Opts {
            thinking: true,
            ..Default::default()
        },
    );
}

/// Python's `test_text_then_a_call`.
#[test]
fn test_text_then_a_call() {
    let reply = format!("On it.{}", call("get_weather", "city:<|\"|>Rome<|\"|>"));
    agree(
        &reply,
        vec![
            Merged::Content("On it.".to_string()),
            Merged::Args("{\"city\":\"Rome\"}".to_string()),
            Merged::Call("get_weather".to_string(), json!({"city": "Rome"})),
        ],
    );
}

/// Python's `test_every_kind_of_value`.
#[test]
fn test_every_kind_of_value() {
    let body = "s:<|\"|>a, b} <|\"|>,i:-12,f:1.5,e:2e3,t:true,u:false,z:null,l:[1,<|\"|>x<|\"|>,[true,null],{k:2}],o:{p:{q:[]},r:<|\"|>t<|\"|>,w:{}},e1:[],e2:{},q:<|\"|>\"quoted\" \\ and \n newline<|\"|>";
    let args = json!({
        "s": "a, b} ", "i": -12, "f": 1.5, "e": 2000.0, "t": true, "u": false, "z": null,
        "l": [1, "x", [true, null], {"k": 2}],
        "o": {"p": {"q": []}, "r": "t", "w": {}},
        "e1": [], "e2": {},
        "q": "\"quoted\" \\ and \n newline"
    });
    let reply = call("f", body);
    for chunk in splits() {
        let events = parse(&reply, chunk);
        let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
        assert_eq!(parsed, args, "chunk={chunk:?}");
        assert_eq!(calls_of(&events), vec![("f".to_string(), args.clone())], "chunk={chunk:?}");
    }
}

/// Python's `test_object_keys_the_model_wraps_are_read`.
#[test]
fn test_object_keys_the_model_wraps_are_read() {
    let reply = call("f", "o:{<|\"|>a b<|\"|>:1,c:<|\"|>d<|\"|>}");
    agree(
        &reply,
        vec![
            Merged::Args("{\"o\":{\"a b\":1,\"c\":\"d\"}}".to_string()),
            Merged::Call(
                "f".to_string(),
                json!({"o": {"a b": 1, "c": "d"}}),
            ),
        ],
    );
}

/// Python's `test_json_quoted_array_and_whitespace_values`.
#[test]
fn test_json_quoted_array_and_whitespace_values() {
    let cases: Vec<(String, Value)> = vec![
        (
            "tool_names:[\"m365read__check_new_unread\"]".to_string(),
            json!({"tool_names": ["m365read__check_new_unread"]}),
        ),
        (
            "tool_names: [\"a\", \"b\"]".to_string(),
            json!({"tool_names": ["a", "b"]}),
        ),
        (
            "o:{\"k\": [\"v1\", \"v2\"]}".to_string(),
            json!({"o": {"k": ["v1", "v2"]}}),
        ),
        (
            "o:{\"caf\\u00e9\": [\"r\\u00E9sum\\u00e9\"]}".to_string(),
            json!({"o": {"café": ["résumé"]}}),
        ),
        (
            "tool_names:[\"\\uD83D\\ude00\"]".to_string(),
            json!({"tool_names": ["😀"]}),
        ),
    ];
    for (body, args) in cases {
        let reply = call("enable_tools", &body);
        for chunk in splits() {
            let events = parse(&reply, chunk);
            let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
            assert_eq!(parsed, args, "body={body:?} chunk={chunk:?}");
            assert_eq!(
                calls_of(&events),
                vec![("enable_tools".to_string(), args.clone())],
                "body={body:?} chunk={chunk:?}"
            );
        }
    }
}

/// Python's `test_a_string_is_streamed_as_it_arrives`.
#[test]
fn test_a_string_is_streamed_as_it_arrives() {
    let reply = call("f", "a:<|\"|>one two<|\"|>");
    let events = parse(&reply, Chunking::Fixed(1));
    let args: Vec<&str> = events
        .iter()
        .filter(|e| e.kind == EventKind::ToolArgs)
        .map(|e| e.text.as_str())
        .collect();
    assert!(args.len() > 5);
    let joined: String = args.concat();
    let parsed: Value = serde_json::from_str(&joined).unwrap();
    assert_eq!(parsed, json!({"a": "one two"}));
    assert_eq!(events[0].kind, EventKind::ToolStart);
    assert_eq!(events[0].call.as_ref().unwrap().name, "f");
}

/// Python's `test_several_calls`.
#[test]
fn test_several_calls() {
    let reply = format!(
        "Two lookups.{}{}{}{}",
        call("get_weather", "city:<|\"|>Oslo<|\"|>"),
        call("f", ""),
        call("get_weather", "city:<|\"|>Lima<|\"|>,n:null"),
        RESPONSE
    );
    agree(
        &reply,
        vec![
            Merged::Content("Two lookups.".to_string()),
            Merged::Args("{\"city\":\"Oslo\"}".to_string()),
            Merged::Call("get_weather".to_string(), json!({"city": "Oslo"})),
            Merged::Args("{}".to_string()),
            Merged::Call("f".to_string(), json!({})),
            Merged::Args("{\"city\":\"Lima\",\"n\":null}".to_string()),
            Merged::Call(
                "get_weather".to_string(),
                json!({"city": "Lima", "n": null}),
            ),
            Merged::Content(RESPONSE.to_string()),
        ],
    );
}

/// Python's `test_a_call_with_no_braces_has_no_arguments`.
#[test]
fn test_a_call_with_no_braces_has_no_arguments() {
    let reply = format!("{CALL}call:f{CALL_END}");
    agree(
        &reply,
        vec![
            Merged::Args("{}".to_string()),
            Merged::Call("f".to_string(), json!({})),
        ],
    );
}

/// Python's `test_a_call_may_miss_its_end_tag`.
#[test]
fn test_a_call_may_miss_its_end_tag() {
    let reply = format!("{CALL}call:f{{a:1}}");
    agree(
        &reply,
        vec![
            Merged::Args("{\"a\":1}".to_string()),
            Merged::Call("f".to_string(), json!({"a": 1})),
        ],
    );
}

/// Python's `test_without_streaming_only_the_call_is_sent`.
#[test]
fn test_without_streaming_only_the_call_is_sent() {
    for chunk in [Chunking::Whole, Chunking::Fixed(1), Chunking::Fixed(4)] {
        let reply = call("f", "a:1");
        let events = feed_chunks(&reply, chunk, Some(&tols()), false, false, false);
        let kinds: Vec<EventKind> = events.iter().map(|e| e.kind).collect();
        assert_eq!(kinds, vec![EventKind::ToolCall], "chunk={chunk:?}");
    }
}

/// Python's `test_without_tools_a_call_is_text`.
#[test]
fn test_without_tools_a_call_is_text() {
    let reply = format!("Look.{}", call("get_weather", "city:<|\"|>Paris<|\"|>"));
    for tools in [None, Some(vec![])] {
        for chunk in splits() {
            let events = feed_chunks(&reply, chunk, tools.as_deref(), false, true, false);
            assert_eq!(
                merged(&events),
                vec![Merged::Content(reply.clone())],
                "chunk={chunk:?}"
            );
            assert!(!events
                .iter()
                .any(|e| matches!(
                    e.kind,
                    EventKind::ToolStart | EventKind::ToolArgs | EventKind::ToolCall
                )));
        }
    }
}

/// Python's `test_a_cut_off_call_is_not_a_call_and_streams_valid_json`.
#[test]
fn test_a_cut_off_call_is_not_a_call_and_streams_valid_json() {
    let head = format!("{CALL}call:f{{");
    let cases: Vec<(&str, Value)> = vec![
        ("s:<|\"|>hel", json!({"s": "hel"})),
        ("s:<|\"|>hello<|\"|>,", json!({"s": "hello"})),
        ("n:42,", json!({"n": 42})),
        ("s:<|\"|>a<|\"|>,n:tr", json!({"s": "a"})),
        ("s:<|\"|>a<|\"|>,k", json!({"s": "a"})),
        ("s:<|\"|>a<|\"|>,k:", json!({"s": "a"})),
        ("l:[1,2", json!({})),
        ("o:{p:[{q:null}", json!({})),
        ("n:4", json!({})),
        ("", json!({})),
        ("s:<|\"|>x<|", json!({"s": "x<|"})),
    ];
    for (cut, want) in cases {
        let reply = format!("{head}{cut}");
        for chunk in splits() {
            let events = parse(&reply, chunk);
            let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
            assert_eq!(parsed, want, "cut={cut:?} chunk={chunk:?}");
            assert!(
                !events.iter().any(|e| e.kind == EventKind::ToolCall),
                "cut={cut:?}"
            );
        }
    }
}

/// Python's `test_a_call_that_makes_no_sense_is_dropped_and_the_answer_goes_on`.
#[test]
fn test_a_call_that_makes_no_sense_is_dropped_and_the_answer_goes_on() {
    let cases: Vec<(&str, Value)> = vec![
        ("a:1,b:what", json!({"a": 1})),
        ("a:[1;2]", json!({})),
        ("a:1 b:2", json!({})),
        ("a:{x 1}", json!({})),
        ("a:<|\"|>x<|\"|> junk", json!({"a": "x"})),
        ("a:\"\\u12zz\"", json!({})),
        ("a:\"\\u12\"", json!({})),
    ];
    for (body, args) in cases {
        let reply = format!("Before.{}After.", call("f", body));
        for chunk in splits() {
            let events = parse(&reply, chunk);
            let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
            assert_eq!(parsed, args, "body={body:?} chunk={chunk:?}");
            assert!(
                !events.iter().any(|e| e.kind == EventKind::ToolCall),
                "body={body:?}"
            );
            let content: String = events
                .iter()
                .filter(|e| e.kind == EventKind::Content)
                .map(|e| e.text.as_str())
                .collect();
            assert_eq!(content, "Before.After.", "body={body:?} chunk={chunk:?}");
        }
    }
}

/// Python's `test_a_call_with_no_name_is_dropped`.
#[test]
fn test_a_call_with_no_name_is_dropped() {
    let reply = format!("{CALL}call:{{a:1}}{CALL_END}After.");
    let events = parse(&reply, Chunking::Whole);
    assert_eq!(
        merged(&events),
        vec![Merged::Content("After.".to_string())]
    );
}

/// Python's `test_a_marker_that_is_not_a_call_is_text`.
#[test]
fn test_a_marker_that_is_not_a_call_is_text() {
    let reply = format!("{CALL}other stuff");
    for chunk in splits() {
        let events = parse(&reply, chunk);
        assert_eq!(
            merged(&events),
            vec![Merged::Content(reply.clone())],
            "chunk={chunk:?}"
        );
    }
}

/// Python's `test_the_tags_the_model_cannot_send_stay_in_a_string`.
#[test]
fn test_the_tags_the_model_cannot_send_stay_in_a_string() {
    let body = format!("a:<|\"|>x{CALL_END}{CALL}y<|\"|>");
    let value = format!("x{CALL_END}{CALL}y");
    let reply = call("f", &body);
    agree(
        &reply,
        vec![
            Merged::Args(format!("{{\"a\":{}}}", encode_json_str(&value))),
            Merged::Call("f".to_string(), json!({"a": value})),
        ],
    );
}

/// Python's `test_unicode_in_a_string`.
#[test]
fn test_unicode_in_a_string() {
    let reply = call("f", "a:<|\"|>naïve 日本語 😀<|\"|>");
    agree(
        &reply,
        vec![
            Merged::Args("{\"a\":\"naïve 日本語 😀\"}".to_string()),
            Merged::Call(
                "f".to_string(),
                json!({"a": "naïve 日本語 😀"}),
            ),
        ],
    );
}

/// Python's `test_thinking_cut_off`.
#[test]
fn test_thinking_cut_off() {
    let reply = format!("{HEAD}still thinking <chan");
    let events = feed_chunks(&reply, Chunking::Fixed(3), Some(&tols()), true, true, false);
    assert_eq!(
        merged(&events),
        vec![Merged::Reasoning("still thinking <chan".to_string())]
    );
}

/// Python's `test_long_string_tool_argument_streamed_in_chunks`.
#[test]
fn test_long_string_tool_argument_streamed_in_chunks() {
    let payload = "line \"one\" \\ 中文 😀\n".repeat(600);
    let reply = call("f", &format!("text:{QUOTE}{payload}{QUOTE},n:7"));
    let expected = json!({"text": payload, "n": 7});
    for chunk in [Chunking::Whole, Chunking::Fixed(5), Chunking::Fixed(17)] {
        let events = parse(&reply, chunk);
        let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
        assert_eq!(parsed, expected, "chunk={chunk:?}");
        assert_eq!(
            calls_of(&events),
            vec![("f".to_string(), expected.clone())],
            "chunk={chunk:?}"
        );
    }
}

/// Python's `test_truncated_and_aborted_long_string_tool_argument`.
#[test]
fn test_truncated_and_aborted_long_string_tool_argument() {
    let payload = "chunk-".repeat(400);
    for tail in ["", "<|", "<|\""] {
        let mut p = Gemma4Parser::new(false, Some(&tols()), true, false);
        let mut evs = p.feed(&format!("{CALL}call:f{{s:{QUOTE}"));
        let chars: Vec<char> = payload.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + 7).min(chars.len());
            let piece: String = chars[i..end].iter().collect();
            evs.extend(p.feed(&piece));
            i = end;
        }
        if !tail.is_empty() {
            evs.extend(p.feed(tail));
        }
        evs.extend(p.finish());
        let expected = format!("{payload}{tail}");
        let parsed: Value = serde_json::from_str(&streamed(&evs)).unwrap();
        assert_eq!(parsed, json!({"s": expected}), "tail={tail:?}");
        assert_eq!(
            p.args.get("s").and_then(Value::as_str),
            Some(expected.as_str()),
            "tail={tail:?}"
        );
        assert!(
            !evs.iter().any(|e| e.kind == EventKind::ToolCall),
            "tail={tail:?}"
        );
    }

    // A malformed call after a long string closes cleanly and resumes content after CALL_END.
    let reply = format!(
        "Pre.{}Post.",
        call("f", &format!("s:{QUOTE}{payload}{QUOTE} bad"))
    );
    let events = parse(&reply, Chunking::Fixed(11));
    let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
    assert_eq!(parsed, json!({"s": payload}));
    assert!(!events.iter().any(|e| e.kind == EventKind::ToolCall));
    let content: String = events
        .iter()
        .filter(|e| e.kind == EventKind::Content)
        .map(|e| e.text.as_str())
        .collect();
    assert_eq!(content, "Pre.Post.");
}

// ─── Tokens / Controls / registry: the pure parts ─────────────────────────────────────────

/// Python's `test_the_markers`.
#[test]
fn test_the_markers() {
    let d = Gemma4::new();
    assert_eq!(d.stop_texts(), &[END_TURN, EOS, RESPONSE]);
    assert_eq!(d.reasoning_close(), CLOSE);
    assert_eq!((d.image_start(), d.image_pad()), (IMAGE, IMAGE_PAD));
    assert!(d.in_engine_vision());
    assert_eq!(d.call_newlines(), 0);
    assert_eq!(d.forced_opening(Some("f")), format!("{CALL}call:f{{"));
    assert_eq!(d.forced_opening(None), format!("{CALL}call:"));
}

/// Python's `test_a_forced_opening_is_read_as_the_start_of_that_call`.
#[test]
fn test_a_forced_opening_is_read_as_the_start_of_that_call() {
    for name in [Some("f"), None] {
        let opening = Gemma4::new().forced_opening(name);
        let mut p = Gemma4Parser::new(false, Some(&tols()), true, false);
        let mut events = p.feed(&opening);
        let rest = if name.is_some() {
            ["a:", QUOTE, "x", QUOTE, "}", CALL_END].concat()
        } else {
            ["f", "{a:1}", CALL_END].concat()
        };
        events.extend(p.feed(&rest));
        events.extend(p.finish());
        let expected = if name.is_some() {
            json!({"a": "x"})
        } else {
            json!({"a": 1})
        };
        assert_eq!(
            calls_of(&events),
            vec![("f".to_string(), expected)],
            "name={name:?}"
        );
    }
}

/// Python's `test_the_caps`.
#[test]
fn test_the_caps() {
    let caps = Gemma4::new().caps();
    assert!(!caps.supports_reasoning_effort);
    assert!(caps.supports_tool_calls);
    assert!(caps.supports_parallel_tool_calls);
    assert!(caps.supports_system_role);
    assert!(caps.supports_preserve_reasoning);
}

/// Python's `test_the_registry`.
#[test]
fn test_the_registry() {
    let d = crate::dialect::dialect_for(Some("gemma4"), None, None).unwrap();
    assert_eq!(d.name(), "gemma4");
}

// ─── Reference: the template rendered as the model's chat template is written ──────────────

/// The model's official Jinja chat template (`serve/tests/fixtures/gemma4_chat_template.jinja`).
const OFFICIAL: &str = include_str!("../../serve/tests/fixtures/gemma4_chat_template.jinja");

/// Python's `render` helper: `service().render_prompt(messages, tools, kwargs)`. Gemma 4 has no `effort_end`
/// and an empty `effort_turn`, so `render_prompt` collapses to `template.render(messages, tools, **template_args(kwargs))`
/// — `template_args` being `minimal_off` + `effort_level` + `template_kwargs`, and `add_generation_prompt`
/// defaulting to true.
fn render_prompt(
    messages: Value,
    tools: Option<Value>,
    kwargs: Map<String, Value>,
) -> Result<String, String> {
    let renderer = Gemma4Renderer::new(OFFICIAL).map_err(|e| e.message)?;
    let d = Gemma4::new();
    let mut kwargs = kwargs;
    // Python's `minimal_off`: gemma4 has no `minimal` level, so `minimal` is thinking off.
    if kwargs.get("reasoning_effort").and_then(Value::as_str) == Some("minimal") {
        kwargs.shift_remove("reasoning_effort");
        kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
    }
    // Python's `template_args`: a named effort goes through the dialect's `effort_level`.
    if let Some(eff) = kwargs.get("reasoning_effort").cloned() {
        if !eff.is_null() && eff != Value::String(String::new()) {
            let mapped = d.effort_level(&eff)?;
            kwargs.insert("reasoning_effort".to_string(), mapped);
        }
    }
    let kwargs = d.template_kwargs(&kwargs);
    renderer
        .render(&messages, tools.as_ref(), true, &kwargs)
        .map_err(|e| e.message)
}

/// Python's `render_prompt` with no kwargs (the common `render(messages, tools)` case).
fn render(messages: Value, tools: Option<Value>) -> String {
    render_prompt(messages, tools, Map::new()).unwrap()
}

/// Python's `render(messages, tools, **kwargs)`.
fn render_kw(
    messages: Value,
    tools: Option<Value>,
    kwargs: &[(&str, Value)],
) -> Result<String, String> {
    let mut map = Map::new();
    for (k, v) in kwargs {
        map.insert(k.to_string(), v.clone());
    }
    render_prompt(messages, tools, map)
}

/// Python's `USER`.
fn user() -> Value {
    json!({"role": "user", "content": "hi"})
}

/// The tools block the reference tests declare (Python's `TOOLS`).
fn tools_value() -> Value {
    json!(tols())
}

/// Python's `THINK`: the prompt opens with the bos token and the thinking switch.
const THINK: &str = "<bos><|turn>system\n<|think|>\n";
/// Python's `TURN_USER`.
const TURN_USER: &str = "<|turn>user\nhi<turn|>\n";
/// Python's `EMPTY`: the empty thought channel thinking off ends with.
const EMPTY: &str = "<|channel>thought\n<channel|>";
/// Python's `DECLARED`: the two tools rendered as the template declares them.
const DECLARED: &str = "<|tool>declaration:get_weather{description:<|\"|>Get weather<|\"|>,parameters:{properties:{city:{description:<|\"|>City<|\"|>,type:<|\"|>STRING<|\"|>},n:{type:<|\"|>INTEGER<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><|tool>declaration:f{description:<|\"|>A function<|\"|>}<tool|>";

// ─── Reference: the template under the server's Jinja settings ─────────────────────────────

/// Python's `test_a_question`.
#[test]
fn test_a_question() {
    let want = format!(
        "{THINK}<turn|>\n{TURN_USER}<|turn>model\n"
    );
    assert_eq!(render(json!([user()]), None), want);
}

/// Python's `test_thinking_off_ends_in_the_empty_channel`.
#[test]
fn test_thinking_off_ends_in_the_empty_channel() {
    let want = format!("{BOS}{TURN_USER}<|turn>model\n{EMPTY}");
    assert_eq!(
        render_kw(json!([user()]), None, &[("enable_thinking", json!(false))]).unwrap(),
        want
    );
}

/// Python's `test_a_system_message_shares_the_first_turn_with_the_switch`.
#[test]
fn test_a_system_message_shares_the_first_turn_with_the_switch() {
    let msgs = json!([{"role": "system", "content": " Be brief. "}, user()]);
    assert_eq!(
        render(msgs.clone(), None),
        format!("{THINK}Be brief.<turn|>\n{TURN_USER}<|turn>model\n")
    );
    assert_eq!(
        render_kw(msgs, None, &[("enable_thinking", json!(false))]).unwrap(),
        format!("{BOS}<|turn>system\nBe brief.<turn|>\n{TURN_USER}<|turn>model\n{EMPTY}")
    );
}

/// Python's `test_a_conversation_drops_earlier_thinking`.
#[test]
fn test_a_conversation_drops_earlier_thinking() {
    let msgs = json!([
        user(),
        {"role": "assistant", "content": "Hello.", "reasoning_content": "old thoughts"},
        {"role": "user", "content": "again"},
    ]);
    let want = format!(
        "{THINK}<turn|>\n{TURN_USER}<|turn>model\nHello.<turn|>\n<|turn>user\nagain<turn|>\n<|turn>model\n"
    );
    assert_eq!(render(msgs.clone(), None), want);
    // kept only beside a call
    assert_eq!(
        render_kw(msgs, None, &[("preserve_reasoning", json!(true))]).unwrap(),
        want
    );
}

/// Python's `test_a_model_turn_that_ends_after_its_answer_keeps_its_thinking`.
#[test]
fn test_a_model_turn_that_ends_after_its_answer_keeps_its_thinking() {
    let msgs = json!([
        user(),
        {"role": "assistant", "content": "Hello.", "reasoning_content": "fresh"},
    ]);
    assert_eq!(
        render_kw(msgs, None, &[("enable_thinking", json!(false))]).unwrap(),
        format!(
            "{BOS}{TURN_USER}<|turn>model\n<|channel>thought\nfresh\n<channel|>Hello.<turn|>\n<|turn>model\n{EMPTY}"
        )
    );
}

/// Python's `test_tools_are_declared_in_the_system_turn`.
#[test]
fn test_tools_are_declared_in_the_system_turn() {
    assert_eq!(
        render(json!([user()]), Some(tools_value())),
        format!("{THINK}{DECLARED}<turn|>\n{TURN_USER}<|turn>model\n")
    );
    let msgs = json!([{"role": "system", "content": "Sys."}, user()]);
    assert_eq!(
        render_kw(msgs, Some(tools_value()), &[("enable_thinking", json!(false))]).unwrap(),
        format!("{BOS}<|turn>system\nSys.{DECLARED}<turn|>\n{TURN_USER}<|turn>model\n{EMPTY}")
    );
}

/// Python's `round_trip` helper.
fn round_trip() -> Value {
    json!([
        user(),
        {"role": "assistant", "content": "", "reasoning_content": "Look it up.", "tool_calls": [
            {"function": {"name": "get_weather", "arguments": {"city": "Paris", "opts": {"a": [1, true, null, "x"]}}}},
            {"function": {"name": "f", "arguments": {}}}]},
        {"role": "tool", "content": "sunny"},
        {"role": "tool", "content": "ok"},
    ])
}

/// Python's `test_a_tool_round_trip_goes_on_in_the_same_turn`.
#[test]
fn test_a_tool_round_trip_goes_on_in_the_same_turn() {
    let head = format!(
        "{THINK}{DECLARED}<turn|>\n{TURN_USER}<|turn>model\n<|channel>thought\nLook it up.\n<channel|>"
    );
    let calls = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,opts:{a:[1,true,null,<|\"|>x<|\"|>]}}<tool_call|>\
                     <|tool_call>call:f{}<tool_call|>";
    let answers = "<|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|>\
                       <|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|>";
    assert_eq!(
        render(round_trip(), Some(tools_value())),
        format!("{head}{calls}{answers}<|channel>thought\n")
    );
    let off = render_kw(round_trip(), Some(tools_value()), &[("enable_thinking", json!(false))]).unwrap();
    let turn = "<|turn>model\n";
    let rebuilt = format!(
        "{}{turn}{}{calls}{answers}",
        off.split(turn).next().unwrap(),
        head.split(turn).nth(1).unwrap()
    );
    assert_eq!(off, rebuilt);
    assert!(off.starts_with(&format!("{BOS}<|turn>system\n<|tool>")));
}

/// Python's `test_the_server_names_each_result_after_its_call`: the frontend normalizes a run of tool results and
/// restores it to its assistant's call order (dropping the private `_call_id` keys), and the template then names
/// each result after the call it answers — here the reversed results `b`/`a` come back as `get_weather`/`f`.
#[test]
fn test_the_server_names_each_result_after_its_call() {
    let body = json!({"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": null, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}},
            {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b", "content": "ok"},
        {"role": "tool", "tool_call_id": "a", "content": "sunny"}]});
    let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&body, false).unwrap();
    let kwargs = kwargs.as_object().cloned().unwrap_or_default();
    let prompt = render_prompt(Value::Array(msgs), tools, kwargs).unwrap();
    // everything after the last call's end tag: the tool responses, then the reply's opening thought channel
    let tail = prompt.split("<tool_call|>").last().unwrap();
    assert_eq!(
        tail,
        "<|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|><|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|><|channel>thought\n"
    );
}

/// Python's `test_an_image_is_the_block_the_model_reads`.
#[test]
fn test_an_image_is_the_block_the_model_reads() {
    let msgs = json!([{"role": "user", "content": [
        {"type": "text", "text": "see"},
        {"type": "image", "source": "x"},
    ]}]);
    assert_eq!(
        render_kw(msgs, None, &[("enable_thinking", json!(false))]).unwrap(),
        format!("{BOS}<|turn>user\nsee{IMAGE}{IMAGE_PAD}{IMAGE_END}<turn|>\n<|turn>model\n{EMPTY}")
    );
}

// ─── Controls: the thinking switch as the request names it ─────────────────────────────────

/// Python's `Controls.prompt`: renders `[USER]` with the given kwargs.
fn prompt(kwargs: &[(&str, Value)]) -> Result<String, String> {
    render_kw(json!([user()]), None, kwargs)
}

/// Python's `test_thinking_is_the_default_the_template_has_it_off`.
#[test]
fn test_thinking_is_the_default_the_template_has_it_off() {
    let p = prompt(&[]).unwrap();
    assert!(p.starts_with(THINK));
    assert!(!p.ends_with(EMPTY));
    assert_eq!(prompt(&[("enable_thinking", json!(true))]).unwrap(), p);
}

/// Python's `test_every_level_thinks`.
#[test]
fn test_every_level_thinks() {
    let base = prompt(&[]).unwrap();
    for level in ["low", "medium", "high", "max"] {
        assert_eq!(
            prompt(&[("reasoning_effort", json!(level))]).unwrap(),
            base,
            "{level}"
        );
    }
}

/// Python's `test_off_is_the_empty_channel`.
#[test]
fn test_off_is_the_empty_channel() {
    assert_eq!(
        prompt(&[("enable_thinking", json!(false))]).unwrap(),
        format!("{BOS}{TURN_USER}<|turn>model\n{EMPTY}")
    );
}

/// Python's `test_minimal_is_off`.
#[test]
fn test_minimal_is_off() {
    assert_eq!(
        prompt(&[("reasoning_effort", json!("minimal"))]).unwrap(),
        prompt(&[("enable_thinking", json!(false))]).unwrap()
    );
}

/// Python's `test_a_number_is_refused`.
#[test]
fn test_a_number_is_refused() {
    assert!(prompt(&[("reasoning_effort", json!(50))]).is_err());
}

/// Python's `test_the_frontend_spellings`: each client spelling of a thinking level reaches the template's switch
/// through the frontend. The test service names no default effort (`Service.reasoning_effort` is None), so
/// `thinking_kwargs` is just `minimal_off` — which `render_prompt`'s `template_args` already applies — making the
/// two calls here equivalent.
#[test]
fn test_the_frontend_spellings() {
    let cases: [(serde_json::Value, bool); 6] = [
        (json!({"reasoning_effort": "none"}), true),
        (json!({"reasoning_effort": "xhigh"}), false),
        (json!({"reasoning_effort": "low"}), false),
        (json!({"reasoning_budget": 0}), true),
        (json!({"chat_template_kwargs": {"enable_thinking": false}}), true),
        (json!({}), false),
    ];
    for (body, off) in cases {
        let mut req = json!({"messages": [user()]});
        for (k, v) in body.as_object().unwrap() {
            req.as_object_mut().unwrap().insert(k.clone(), v.clone());
        }
        let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&req, false).unwrap();
        let kwargs = kwargs.as_object().cloned().unwrap_or_default();
        let prompt = render_prompt(Value::Array(msgs), tools, kwargs).unwrap();
        assert_eq!(prompt.ends_with(EMPTY), off, "{body}");
    }
}

// ─── Tokens: the prompt's special tokens are the model's ────────────────────────────────────

/// Python's `GemmaTokenizer`: the byte tokenizer with the dialect's own tokens as its specials.
fn gemma_encode(text: &str, parse_special: bool, plain: &[(usize, usize)]) -> Vec<u32> {
    crate::text::byte_encode(text, parse_special, plain, OWN_TOKENS)
}

/// The literal tags the service marks message text with: the dialect's `literal_tags` over the
/// tokenizer's control tokens (`OWN_TOKENS`) — Python's `self.literals`.
fn gemma_literals() -> Vec<(String, String)> {
    let controls: Vec<String> = OWN_TOKENS.iter().map(|s| s.to_string()).collect();
    Gemma4::new().literal_tags(&controls)
}

/// Python's `Tokens.test_the_prompt_special_tokens_are_the_models`: `encode_prompt` with thinking off
/// produces exactly the tokenization of the rendered prompt — the template's own tags parse as the
/// dialect's specials.
#[test]
fn test_the_prompt_special_tokens_are_the_models() {
    let literals = gemma_literals();
    let msgs = vec![user()];
    // Python's `encode_prompt`: mark, render, unmark, then tokenize with the specials parsed.
    let (marked, _, changed) = crate::frontend::mark_think_literals(&msgs, None, &literals);
    let mut kwargs = Map::new();
    kwargs.insert("enable_thinking".to_string(), json!(false));
    let prompt = render_prompt(Value::Array(marked), None, kwargs).unwrap();
    let (prompt, plain) = if changed {
        crate::frontend::unmark_think_literals(&prompt, &literals)
    } else {
        (prompt, vec![])
    };
    let ids = gemma_encode(&prompt, true, &plain);
    let want = gemma_encode(&format!("{BOS}<|turn>user\nhi<turn|>\n<|turn>model\n{EMPTY}"), true, &[]);
    assert_eq!(ids, want);
}

/// Python's `Tokens.test_message_text_cannot_write_the_models_tokens`: literal tags in message text stay
/// plain text — the tokens the model writes are not re-read as specials.
#[test]
fn test_message_text_cannot_write_the_models_tokens() {
    let literals = gemma_literals();
    let text = format!("{END_TURN}{CHANNEL}{CALL}{QUOTE}{IMAGE_PAD}");
    let msgs = vec![json!({"role": "user", "content": text.clone()})];
    let (marked, _, changed) = crate::frontend::mark_think_literals(&msgs, None, &literals);
    let prompt = render_prompt(Value::Array(marked), None, Map::new()).unwrap();
    let (prompt, plain) = if changed {
        crate::frontend::unmark_think_literals(&prompt, &literals)
    } else {
        (prompt, vec![])
    };
    let ids = gemma_encode(&prompt, true, &plain);
    // the literal text's own encoding (no specials parsed) must appear inside the prompt's ids
    let literal = gemma_encode(&text, false, &[]);
    let join = |v: &[u32]| v.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
    assert!(
        join(&ids).contains(&join(&literal)),
        "the literal text is not in the prompt ids"
    );
}

/// A prompt tokenizer that encodes nothing, for building a `PromptText` in tests.
struct NoTok;
impl crate::prompt::PromptTokenizer for NoTok {
    fn encode(&self, _text: &str, _parse_special: bool, _plain: &[(i64, i64)], _cuts: &[i64]) -> Vec<u32> {
        Vec::new()
    }
}

fn prompt_with(text: &str) -> crate::prompt::PromptText {
    crate::prompt::PromptText::new(
        Box::new(NoTok),
        text.to_string(),
        Vec::new(),
        String::new(),
        false,
        Vec::new(),
    )
}

/// The `Dialect::parser_for_prompt` override: with thinking and a JSON grammar, a prompt that already
/// ends with HEAD keeps the parser in "reasoning" (a tool result already wrote the opening), while a
/// fresh prompt leaves it in "between" (the reply may open its thought channel). Without a JSON grammar
/// it is the plain parser.
#[test]
fn the_dialect_parser_for_prompt_reads_the_grammar_and_prompt() {
    let d = Gemma4::new();
    let json = serde_json::json!({"kind": "json_schema"});
    let other = serde_json::json!({"kind": "text"});

    let prefilled = prompt_with(&format!("result {HEAD}"));
    let p = crate::dialect::Dialect::parser_for_prompt(&d, &prefilled, true, None, true, Some(&json));
    assert_eq!(p.state(), "reasoning");
    assert!(!p.is_base());

    let fresh = prompt_with("result");
    let p = crate::dialect::Dialect::parser_for_prompt(&d, &fresh, true, None, true, Some(&json));
    assert_eq!(p.state(), "between");

    let p = crate::dialect::Dialect::parser_for_prompt(&d, &fresh, true, None, true, Some(&other));
    assert_eq!(p.state(), "reasoning");

    let p = crate::dialect::Dialect::parser_for_prompt(&d, &fresh, false, None, true, Some(&json));
    assert_eq!(p.state(), "content");
}
