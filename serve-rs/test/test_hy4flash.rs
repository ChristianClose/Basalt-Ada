use super::*;
use crate::dialect::dialect_for;
use crate::qwen::Qwen;
use serde_json::json;

const OFFICIAL: &str = include_str!("../../serve/tests/fixtures/hy4_flash_chat_template.jinja");
const GOLDEN: &str = include_str!("../../serve/tests/fixtures/hy4_flash_golden.json");
const PACK_SUFFIX: &str = ":6124c78e";

/// Python's `pack_template()`: the same text with its own token suffix, and `low` accepted.
fn pack_template() -> String {
    OFFICIAL
        .replace(OFFICIAL_SUFFIX, PACK_SUFFIX)
        .replace("['max', 'high', 'no_think']", "['max', 'high', 'low', 'no_think']")
        .replace("should be no_think/high/max", "should be no_think/low/high/max")
}

fn tags() -> Tags {
    Tags::new(OFFICIAL_SUFFIX)
}

/// Python's `tool`: a bare function object with its parameter schemas.
fn tool(name: &str, properties: Value) -> Value {
    json!({"name": name, "parameters": {"type": "object", "properties": properties}})
}

/// The `WEATHER` tool: the schema kitchen sink the value tests lean on.
fn weather() -> Value {
    tool(
        "get_weather",
        json!({
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "note": {"type": "string"},
            "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "units": {"enum": ["c", "f"]},
            "free": {}
        }),
    )
}

/// Python's `call`: one call element as the model writes it; a value is text.
fn call(t: &Tags, name: &str, args: &[(&str, &str)]) -> String {
    let mut out = format!("{}{}", t.call, name);
    for (k, v) in args {
        out.push_str(&format!(
            "{}{}{}{}{}{}",
            t.key, k, t.key_end, t.value, v, t.value_end
        ));
    }
    out.push_str(&t.call_end);
    out
}

/// Python's `calls`: a call block holding the given call elements.
fn calls(t: &Tags, items: &[String]) -> String {
    format!("{}{}{}", t.calls, items.concat(), t.calls_end)
}

/// Python's `parse`: feed `text` in the pieces the `cuts` (character indices) name, then finish; return
/// (reasoning, content, completed calls, the streamed argument JSON per call in tool_start order).
fn parse(
    t: &Tags,
    text: &str,
    thinking: bool,
    cuts: &[usize],
    tools: Option<&[Value]>,
) -> (String, String, Vec<ToolCall>, Vec<String>) {
    let mut p = Hy4Parser::new(t, thinking, tools, true);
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

/// Python's `norm`: compare parses by meaning (names + arguments + the parsed streamed JSON).
fn norm(w: &(String, String, Vec<ToolCall>, Vec<String>)) -> (String, String, Vec<(String, Value)>, Vec<Value>) {
    (
        w.0.clone(),
        w.1.clone(),
        w.2
            .iter()
            .map(|c| (c.name.clone(), Value::Object(c.arguments.clone())))
            .collect(),
        w.3.iter().map(|s| serde_json::from_str(s).unwrap()).collect(),
    )
}

/// A deterministic PRNG (xorshift64) for the split-invariance test; the exact cuts need not match Python's
/// `random.Random(7)` — the test's point is that ANY split reads the same.
struct XorShift64(u64);
impl XorShift64 {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

// ---- Parse ----

#[test]
fn reasoning_then_answer() {
    let t = tags();
    let (r, c, ..) = parse(&t, &format!("let me think{}The answer.", t.think_end), true, &[], None);
    assert_eq!((r.as_str(), c.as_str()), ("let me think", "The answer."));
}

#[test]
fn no_thinking_starts_in_the_answer() {
    let t = tags();
    let (r, c, ..) = parse(&t, "Just the answer.", false, &[], None);
    assert_eq!((r.as_str(), c.as_str()), ("", "Just the answer."));
}

#[test]
fn a_call_after_the_answer() {
    let t = tags();
    let tools = [weather()];
    let text = format!(
        "why{}Checking.{}",
        t.think_end,
        calls(&t, &[call(&t, "get_weather", &[("city", "Paris"), ("days", "2")])])
    );
    let (r, c, done, streamed) = parse(&t, &text, true, &[], Some(&tools));
    assert_eq!((r.as_str(), c.as_str()), ("why", "Checking."));
    assert_eq!(
        done.iter().map(|x| (x.name.as_str(), json!(x.arguments))).collect::<Vec<_>>(),
        vec![("get_weather", json!({"city": "Paris", "days": 2}))]
    );
    assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), json!({"city": "Paris", "days": 2}));
}

#[test]
fn the_thinking_may_run_straight_into_the_calls() {
    let t = tags();
    let text = format!("hmm{}", calls(&t, &[call(&t, "f", &[("a", "1")])]));
    let (r, c, done, _) = parse(&t, &text, true, &[], None);
    assert_eq!(r.as_str(), "hmm");
    assert_eq!(c.as_str(), "");
    assert_eq!(
        done.iter().map(|x| (x.name.as_str(), json!(x.arguments))).collect::<Vec<_>>(),
        vec![("f", json!({"a": 1}))]
    );
}

#[test]
fn parallel_calls_keep_their_order_and_ids() {
    let t = tags();
    let tools = [weather()];
    let text = calls(
        &t,
        &[
            call(&t, "get_weather", &[("city", "A")]),
            call(&t, "get_weather", &[("city", "B")]),
        ],
    );
    let (_, _, done, streamed) = parse(&t, &text, false, &[], Some(&tools));
    assert_eq!(
        done.iter().map(|x| x.arguments.get("city").unwrap().as_str().unwrap()).collect::<Vec<_>>(),
        vec!["A", "B"]
    );
    let ids: std::collections::HashSet<_> = done.iter().map(|x| x.id.as_str()).collect();
    assert_eq!(ids.len(), 2);
    assert_eq!(
        streamed
            .iter()
            .map(|s| serde_json::from_str::<Value>(s).unwrap()["city"]
                .as_str()
                .unwrap()
                .to_string())
            .collect::<Vec<_>>(),
        vec!["A", "B"]
    );
}

#[test]
fn a_call_with_no_arguments() {
    let t = tags();
    let text = calls(&t, &[call(&t, "ping", &[])]);
    let (_, _, done, streamed) = parse(&t, &text, false, &[], None);
    assert_eq!(
        done.iter().map(|x| (x.name.as_str(), json!(x.arguments))).collect::<Vec<_>>(),
        vec![("ping", json!({}))]
    );
    assert_eq!(streamed, vec!["{}"]);
}

#[test]
fn values_follow_the_declared_schema() {
    let t = tags();
    let tools = [weather()];
    let text = calls(
        &t,
        &[call(
            &t,
            "get_weather",
            &[
                ("city", "42"),
                ("days", "7"),
                ("note", "say \"hi\"\nnow"),
                ("opt", "null"),
                ("units", "c"),
                ("free", "[1, \"a\"]"),
            ],
        )],
    );
    let (_, _, done, streamed) = parse(&t, &text, false, &[], Some(&tools));
    let want = json!({"city": "42", "days": 7, "note": "say \"hi\"\nnow", "opt": null, "units": "c", "free": [1, "a"]});
    assert_eq!(json!(done[0].arguments), want);
    assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), want);
}

#[test]
fn without_a_schema_a_value_is_json_when_it_parses() {
    let t = tags();
    let text = calls(
        &t,
        &[call(
            &t,
            "f",
            &[("a", "3"), ("b", "true"), ("c", "plain text"), ("d", "{\"x\": 1}")],
        )],
    );
    let (_, _, done, streamed) = parse(&t, &text, false, &[], None);
    let want = json!({"a": 3, "b": true, "c": "plain text", "d": {"x": 1}});
    assert_eq!(json!(done[0].arguments), want);
    assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), want);
}

#[test]
fn unicode_and_markup_in_values() {
    let t = tags();
    let tools = [weather()];
    let text = calls(&t, &[call(&t, "get_weather", &[("city", "Zürich <b>&</b> 你好")])]);
    let (_, _, done, _) = parse(&t, &text, false, &[], Some(&tools));
    assert_eq!(done[0].arguments["city"].as_str().unwrap(), "Zürich <b>&</b> 你好");
}

#[test]
fn text_that_looks_like_a_tag_stays_text() {
    let t = tags();
    let (r, c, done, _) = parse(&t, "a < b and <tool_calls> are tags", false, &[], None);
    assert_eq!(c.as_str(), "a < b and <tool_calls> are tags");
    assert!(done.is_empty());
    assert_eq!(r.as_str(), "");
}

#[test]
fn a_cut_call_is_closed_without_a_tool_call() {
    let t = tags();
    let tools = [weather()];
    // Python: T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + T.value + "Par"
    let text = format!(
        "{}{}get_weather{}city{}{}Par",
        t.calls, t.call, t.key, t.key_end, t.value
    );
    let (_, _, done, streamed) = parse(&t, &text, false, &[], Some(&tools));
    assert!(done.is_empty());
    assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), json!({"city": "Par"}));
}

#[test]
fn a_held_start_that_never_completes_is_text() {
    let t = tags();
    let (_, c, ..) = parse(&t, "answer <tool_c", false, &[], None);
    assert_eq!(c.as_str(), "answer <tool_c");
}

#[test]
fn the_answer_after_the_calls() {
    let t = tags();
    let text = format!("{}done", calls(&t, &[call(&t, "ping", &[])]));
    let (_, c, done, _) = parse(&t, &text, false, &[], None);
    assert_eq!(done.len(), 1);
    assert_eq!(c.as_str(), "done");
}

#[test]
fn no_split_of_the_stream_changes_what_it_means() {
    let t = tags();
    let tools = [weather()];
    let text = format!(
        "I think {}Let me check.{}{}",
        t.think_end,
        calls(
            &t,
            &[
                call(&t, "get_weather", &[("city", "Zürich"), ("days", "2"), ("note", "\nx")]),
                call(&t, "ping", &[]),
            ],
        ),
        "Done."
    );
    let want = norm(&parse(&t, &text, true, &[], Some(&tools)));
    let n = text.chars().count();
    let mut rng = XorShift64(7);
    for _ in 0..300 {
        let k = 1 + (rng.next() % 12) as usize;
        let mut cuts: Vec<usize> = (0..k)
            .map(|_| 1 + (rng.next() % (n as u64 - 1)) as usize)
            .collect();
        cuts.sort();
        cuts.dedup();
        assert_eq!(norm(&parse(&t, &text, true, &cuts, Some(&tools))), want, "{cuts:?}");
    }
    let all: Vec<usize> = (1..n).collect();
    assert_eq!(norm(&parse(&t, &text, true, &all, Some(&tools))), want);
}

#[test]
fn a_forced_opening_reads_as_the_model_s_own() {
    let t = tags();
    let tools = [weather()];
    let d = Hy4Flash::new();
    let mut p = d.parser(false, Some(&tools), true);
    let mut ev = p.feed(&format!("{}{}", d.nothink_lead(), d.forced_opening(Some("get_weather"))));
    ev.extend(p.feed(&format!(
        "{}city{}{}Oslo{}{}{}",
        t.key,
        t.key_end,
        t.value,
        t.value_end,
        t.call_end,
        t.calls_end
    )));
    ev.extend(p.finish());
    let got: Vec<_> = ev
        .iter()
        .filter(|e| e.kind == EventKind::ToolCall)
        .filter_map(|e| e.call.clone())
        .collect();
    assert_eq!(
        got.iter().map(|c| (c.name.as_str(), json!(c.arguments))).collect::<Vec<_>>(),
        vec![("get_weather", json!({"city": "Oslo"}))]
    );
}

#[test]
fn malformed_call_block_recovers_without_stalling_or_dropping_tail() {
    let t = tags();
    let tools = [weather()];
    for (text, tail) in [
        // Python: T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + "oops prose after key"
        (
            format!(
                "{}{}get_weather{}city{}oops prose after key",
                t.calls, t.call, t.key, t.key_end
            ),
            "oops prose after key",
        ),
        // Python: T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + T.value + "Oslo" + T.value_end + "oops prose"
        (
            format!(
                "{}{}get_weather{}city{}{}Oslo{}oops prose",
                t.calls, t.call, t.key, t.key_end, t.value, t.value_end
            ),
            "oops prose",
        ),
        // Python: T.calls + T.call + "get_weather" + T.calls_end + "After empty calls."
        (
            format!("{}{}get_weather{}After empty calls.", t.calls, t.call, t.calls_end),
            "After empty calls.",
        ),
        // Python: T.calls + T.call + "get_weather" + T.key + "unclosed" + T.calls_end + "After unclosed key."
        (
            format!(
                "{}{}get_weather{}unclosed{}After unclosed key.",
                t.calls, t.call, t.key, t.calls_end
            ),
            "After unclosed key.",
        ),
    ] {
        let n = text.chars().count();
        let mut cut_sets: Vec<Vec<usize>> = vec![vec![], vec![3, 17, 40]];
        cut_sets.push((1..n).collect());
        for cuts in &cut_sets {
            let cuts: Vec<usize> = cuts.iter().copied().filter(|c| *c < n).collect();
            let (_, content, done, _) = parse(&t, &text, false, &cuts, Some(&tools));
            assert!(done.is_empty(), "{text:?} {cuts:?}");
            assert!(content.ends_with(tail), "{text:?} {cuts:?} {content:?}");
        }
    }
    // prose <tool_calls:...> followed by a real call block in one chunk and split
    let mixed = format!("Use {} to call tools.{}", t.calls, calls(&t, &[call(&t, "ping", &[])]));
    let n = mixed.chars().count();
    for cuts in [vec![], vec![10, 35], (1..n).collect()] {
        let cuts: Vec<usize> = cuts.iter().copied().filter(|c| *c < n).collect();
        let (_, content, done, _) = parse(&t, &mixed, false, &cuts, None);
        assert_eq!(content.as_str(), &format!("Use {} to call tools.", t.calls), "{cuts:?}");
        assert_eq!(
            done.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            vec!["ping"],
            "{cuts:?}"
        );
    }
    // a second non-call <tool_calls:...> at EOF after an earlier call block is not dropped
    let trailing = format!("{} see {}partial", calls(&t, &[call(&t, "ping", &[])]), t.calls);
    let (_, content, done, _) = parse(&t, &trailing, false, &[], None);
    assert_eq!(
        done.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
        vec!["ping"]
    );
    assert_eq!(content.as_str(), &format!(" see {}partial", t.calls));
}

#[test]
fn stream_tools_false_drops_cut_call() {
    let t = tags();
    let tools = [weather()];
    let mut p = Hy4Parser::new(&t, false, Some(&tools), false);
    // Python: p.feed(T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + T.value + "Par") + p.finish()
    let text = format!(
        "{}{}get_weather{}city{}{}Par",
        t.calls, t.call, t.key, t.key_end, t.value
    );
    let mut evs = p.feed(&text);
    evs.extend(p.finish());
    assert!(evs
        .iter()
        .all(|e| !matches!(e.kind, EventKind::ToolStart | EventKind::ToolArgs | EventKind::ToolCall)));
}

// ---- Tokens ----

#[test]
fn the_stop_and_the_close_follow_the_template() {
    for suffix in [OFFICIAL_SUFFIX, PACK_SUFFIX] {
        let mut d = Hy4Flash::new();
        d.template(&OFFICIAL.replace(OFFICIAL_SUFFIX, suffix)).unwrap();
        assert_eq!(d.tags.suffix, suffix);
        let end = format!("<｜hy_end{suffix}｜>");
        assert_eq!(d.stop_texts().len(), 1);
        assert_eq!(d.stop_texts()[0], end.as_str());
        assert_eq!(d.reasoning_close(), format!("</think{suffix}>").as_str());
        assert_eq!(d.image_pad(), format!("<｜hy_image▁pad{suffix}｜>").as_str());
        assert_eq!(d.image_start(), format!("<｜hy_image▁start{suffix}｜>").as_str());
        assert_eq!(
            d.forced_opening(Some("f")),
            format!("<tool_calls{suffix}><tool_call{suffix}>f")
        );
        assert_eq!(
            d.forced_opening(None),
            format!("<tool_calls{suffix}><tool_call{suffix}>")
        );
    }
}

#[test]
fn the_images_are_encoded_in_the_engine() {
    let d = Hy4Flash::new();
    assert!(d.in_engine_vision());
    assert_eq!(d.video_pad(), "");
    assert!(!d.image_start().is_empty() && !d.image_pad().is_empty());
}

#[test]
fn the_caps_are_what_the_template_has() {
    for needle in ["tool_calls", "reasoning_effort", "preserved_thinking", "'system'"] {
        assert!(OFFICIAL.contains(needle), "{needle}");
    }
    let d = Hy4Flash::new();
    let caps = d.caps();
    assert!(caps.supports_tool_calls
        && caps.supports_parallel_tool_calls
        && caps.supports_reasoning_effort
        && caps.supports_system_role
        && caps.supports_preserve_reasoning);
}

// ---- Registry ----

#[test]
fn both_architecture_names_reach_the_dialect() {
    for arch in ["hy4flash", "hy_v4_flash"] {
        let d = dialect_for(Some(arch), None, None).unwrap();
        assert_eq!(d.name(), "hy4flash");
    }
    // `Box<dyn Dialect>` is not Debug, so take the error side without `unwrap_err`
    let err = dialect_for(Some("hy5"), None, None).err().expect("hy5 is refused");
    assert!(err.contains("no dialect"), "{err}");
}

#[test]
fn the_server_marks_no_newlines_between_thinking_and_a_call() {
    let d = Hy4Flash::new();
    assert_eq!(d.call_newlines(), 0);
    assert_eq!(Qwen::new().call_newlines(), 2);
}

#[test]
fn a_template_without_the_suffix_is_refused() {
    let mut d = Hy4Flash::new();
    // `ChatTemplate` is not Debug, so take the error side without `unwrap_err`
    let err = d.template("{{ messages }}").err().expect("no suffix is refused");
    assert!(err.message.contains("no HYTK token suffix"), "{}", err.message);
    assert_eq!(suffix_of(&pack_template()).unwrap(), PACK_SUFFIX);
}

#[test]
fn the_corpus_covers_the_template() {
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    let names: Vec<&str> = golden["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["name"].as_str().unwrap())
        .collect();
    for need in [
        "tools",
        "tool_round_trip",
        "image",
        "history_preserved",
        "no_think",
        "max",
        "low",
        "late_system",
    ] {
        assert!(names.contains(&need), "{need}");
    }
}

// ---- Reference: the golden corpus renders under the server's Jinja settings ----

fn golden_cases() -> Vec<Value> {
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    golden["cases"].as_array().unwrap().clone()
}

/// Render every corpus case against `template` and diff it against the golden `key` column.
fn check(template: &ChatTemplate, key: &str) {
    for case in golden_cases() {
        let name = case["name"].as_str().unwrap();
        let want = &case[key];
        let messages = &case["messages"];
        let tools = if case["tools"].is_array() {
            Some(&case["tools"])
        } else {
            None
        };
        let mut kwargs = case["kwargs"].as_object().cloned().unwrap_or_default();
        let agp = kwargs
            .shift_remove("add_generation_prompt")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let result = template.render(messages, tools, agp, &kwargs);
        if want.is_object() {
            let err = result.unwrap_err();
            assert!(
                err.message.contains("reasoning_effort error"),
                "{name}: {}",
                err.message
            );
        } else {
            let got = result.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(got, want.as_str().unwrap(), "{name}");
        }
    }
}

#[test]
fn the_official_template_renders_every_case() {
    let mut d = Hy4Flash::new();
    let template = d.template(OFFICIAL).unwrap();
    assert_eq!(d.tags.suffix, OFFICIAL_SUFFIX);
    check(&template, "official");
}

#[test]
fn the_template_a_quantized_release_carries_renders_every_case() {
    let pack = pack_template();
    let mut d = Hy4Flash::new();
    let template = d.template(&pack).unwrap();
    assert_eq!(d.tags.suffix, PACK_SUFFIX);
    check(&template, "pack");
}
