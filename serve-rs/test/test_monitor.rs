use super::*;

struct TestSvc {
    model: String,
}

impl MonitorHost for TestSvc {
    fn model(&self) -> String {
        self.model.clone()
    }
    fn live_reqs(&self) -> usize {
        0
    }
    fn last_timings(&self) -> Option<Value> {
        None
    }
}

fn svc(model: &str) -> Arc<TestSvc> {
    Arc::new(TestSvc {
        model: model.to_string(),
    })
}

fn monitor(model: &str) -> Monitor {
    Monitor::new(svc(model))
}

fn monitor_chars(model: &str, chars: usize) -> Monitor {
    Monitor::with_chars(svc(model), chars)
}

fn rec_field<T>(handle: &RecordHandle, f: impl FnOnce(&Record) -> T) -> T {
    f(&handle.lock().unwrap())
}

fn rec_id(handle: &RecordHandle) -> String {
    handle.lock().unwrap().id.clone()
}

fn rec_state(handle: &RecordHandle) -> String {
    handle.lock().unwrap().state.clone()
}

fn rec_str(handle: &RecordHandle, field: &str) -> String {
    let rec = handle.lock().unwrap();
    match field {
        "output" => rec.output.clone(),
        "reasoning" => rec.reasoning.clone(),
        _ => panic!("unknown field {}", field),
    }
}

fn rec_tool_calls(handle: &RecordHandle) -> Vec<Value> {
    let rec = handle.lock().unwrap();
    rec.tool_calls
        .iter()
        .map(|c| json!({ "id": c.id, "name": c.name, "arguments": c.arguments }))
        .collect()
}

fn rec_usage(handle: &RecordHandle) -> Value {
    handle.lock().unwrap().usage.clone()
}

// -- the suite's tests, one per Python test -------------------------------

#[test]
fn without_a_request_it_is_transparent() {
    let mon = monitor("test-model"); // no begin() on this thread: nothing to record into
    let chunks = vec![json!({"choices": [{"delta": {"content": "hi"}}]})];
    let got: Vec<Value> = mon.capture(chunks.clone(), "openai").collect();
    assert_eq!(got, chunks);
    mon.json(200, &json!({"ok": true}));
    mon.finish();
    assert_eq!(mon.snapshot()["requests"].as_array().unwrap().len(), 0);
}

#[test]
fn openai_stream_records_reasoning_and_answer() {
    let mon = monitor("test-model");
    let rec = mon.begin(
        "/v1/chat/completions",
        &json!({"model": "test-model", "stream": true, "messages": []}),
    );
    assert_eq!(rec_state(&rec), "queued");
    let chunks = vec![
        json!({"choices": [{"delta": {"reasoning_content": "think"}}]}),
        json!({"choices": [{"delta": {"content": "Hel"}}]}),
        json!({"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]}),
        json!({"usage": {"completion_tokens": 2}, "timings": {"generated": 2, "decode_ms": 40.0}}),
    ];
    let got: Vec<Value> = mon.capture(chunks.clone(), "openai").collect();
    assert_eq!(got, chunks);
    assert_eq!(rec_str(&rec, "reasoning"), "think");
    assert_eq!(rec_str(&rec, "output"), "Hello");
    assert_eq!(rec_usage(&rec), json!({"completion_tokens": 2}));
    // raw timings as the engine sent them; the read side adds the rate
    assert!(rec_field(&rec, |r| r.timings.clone())
        .as_object()
        .map_or(true, |t| !t.contains_key("predicted_per_second")));
    assert_eq!(rec_state(&rec), "generating");
    assert!(rec.lock().unwrap().first_token_s.is_some());
    mon.finish();
    assert_eq!(rec_state(&rec), "completed");
    assert_eq!(rec_field(&rec, |r| opt_i64(r.http_status)), json!(200)); // SSE never goes through _json
}

#[test]
fn responses_and_anthropic_shapes() {
    let mon = monitor("test-model");
    let rec = mon.begin("/v1/responses", &json!({"model": "test-model", "input": "hi"}));
    let events = vec![
        json!({"type": "response.reasoning_text.delta", "delta": "r1"}),
        json!({"type": "response.output_text.delta", "delta": "a1"}),
        json!({"type": "response.completed", "response": {"usage": {"output_tokens": 1}}}),
    ];
    let _: Vec<Value> = mon.capture(events, "responses").collect();
    assert_eq!(rec_str(&rec, "reasoning"), "r1");
    assert_eq!(rec_str(&rec, "output"), "a1");
    assert_eq!(rec_usage(&rec), json!({"output_tokens": 1}));
    mon.finish();

    let mon = monitor("test-model");
    let rec = mon.begin("/v1/messages", &json!({"model": "test-model", "messages": []}));
    // Anthropic items are two-element `[name, data]` arrays (Python tuples).
    let events = vec![
        json!(["content_block_delta", {"delta": {"type": "thinking_delta", "thinking": "tt"}}]),
        json!(["content_block_delta", {"delta": {"type": "text_delta", "text": "tx"}}]),
        json!(["message_delta", {"usage": {"output_tokens": 3}}]),
    ];
    let _: Vec<Value> = mon.capture(events, "anthropic").collect();
    assert_eq!(rec_str(&rec, "reasoning"), "tt");
    assert_eq!(rec_str(&rec, "output"), "tx");
    assert_eq!(rec_usage(&rec), json!({"output_tokens": 3}));
    mon.finish();
}

#[test]
fn json_reply_captures_body_usage_and_errors() {
    let mon = monitor("test-model");
    let rec = mon.begin("/v1/chat/completions", &json!({"model": "test-model", "messages": []}));
    let _: Vec<Value> = mon
        .capture(
            vec![json!({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                         "usage": {"completion_tokens": 1}})],
            "openai",
        )
        .collect();
    mon.json(200, &json!({"choices": [], "usage": {"completion_tokens": 1}}));
    assert_eq!(rec_field(&rec, |r| opt_i64(r.http_status)), json!(200));
    assert_eq!(rec_usage(&rec), json!({"completion_tokens": 1}));
    mon.finish();

    let mon = monitor("test-model");
    let rec = mon.begin("/v1/chat/completions", &json!({"model": "test-model"}));
    mon.json(400, &json!({"error": {"message": "bad request"}}));
    mon.finish();
    assert_eq!(rec_state(&rec), "error");
    assert_eq!(rec_field(&rec, |r| r.error.clone().unwrap()), json!({"message": "bad request"}));
}

#[test]
fn snapshot_order_detail_and_truncation() {
    let mon = monitor("test-model");
    let first = mon.begin("/v1/chat/completions", &json!({"model": "test-model", "messages": []}));
    mon.finish();
    let long = "x".repeat(CHARS + 10);
    let second = mon.begin(
        "/v1/chat/completions",
        &json!({"model": "test-model", "messages": [{"role": "user", "content": long}]}),
    );
    mon.finish();
    let snap = mon.snapshot();
    let requests = snap["requests"].as_array().unwrap();
    let ids: Vec<String> = requests
        .iter()
        .map(|r| r["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, vec![rec_id(&second), rec_id(&first)]);
    assert!(requests[0].get("input").is_none()); // the list is summaries only
    let detail = mon.snapshot_id(&rec_id(&second)).unwrap();
    assert_eq!(detail["input_truncated"], json!(true));
    assert_eq!(detail["input"].as_str().unwrap().chars().count(), CHARS);
    assert!(mon.snapshot_id("deadbeef0000").is_none());
}

#[test]
fn openai_stream_assembles_tool_calls_by_index() {
    let mon = monitor("test-model");
    let rec = mon.begin(
        "/v1/chat/completions",
        &json!({"model": "test-model", "stream": true, "messages": []}),
    );
    let part = |kw: Value| json!({"choices": [{"delta": {"tool_calls": [kw]}}]});
    let chunks = vec![
        part(json!({"index": 0, "id": "call_a", "type": "function",
                    "function": {"name": "get_weather", "arguments": ""}})),
        part(json!({"index": 1, "id": "call_b", "type": "function",
                    "function": {"name": "search", "arguments": "{\"q\":"}})),
        part(json!({"index": 0, "function": {"arguments": "{\"city\":"}})),
        part(json!({"index": 0, "function": {"arguments": " \"Oslo\"}"}})),
        part(json!({"index": 1, "function": {"arguments": " \"x\"}"}})),
    ];
    let _: Vec<Value> = mon.capture(chunks, "openai").collect();
    assert_eq!(
        rec_tool_calls(&rec),
        vec![
            json!({"id": "call_a", "name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}),
            json!({"id": "call_b", "name": "search", "arguments": "{\"q\": \"x\"}"}),
        ]
    );
    mon.finish();
}

#[test]
fn anthropic_stream_records_tool_use() {
    let mon = monitor("test-model");
    let rec = mon.begin(
        "/v1/messages",
        &json!({"model": "test-model", "stream": true, "messages": []}),
    );
    let chunks = vec![
        json!(["content_block_start", {"index": 1, "content_block": {"type": "tool_use",
                 "id": "toolu_1", "name": "search", "input": {}}}]),
        json!(["content_block_delta", {"index": 1, "delta": {"type": "input_json_delta",
                 "partial_json": "{\"q\": \"a"}}]),
        json!(["content_block_delta", {"index": 1, "delta": {"type": "input_json_delta",
                 "partial_json": "b\"}"}}]),
        json!(["content_block_stop", {"index": 1}]),
    ];
    let _: Vec<Value> = mon.capture(chunks, "anthropic").collect();
    assert_eq!(
        rec_tool_calls(&rec),
        vec![json!({"id": "toolu_1", "name": "search", "arguments": "{\"q\": \"ab\"}"})]
    );
    mon.finish();

    let mon = monitor("test-model");
    let rec = mon.begin(
        "/v1/responses",
        &json!({"model": "test-model", "stream": true, "input": "hi"}),
    );
    let chunks = vec![
        json!({"type": "response.output_item.added", "output_index": 0,
               "item": {"type": "function_call", "call_id": "c1", "name": "f"}}),
        json!({"type": "response.function_call_arguments.delta", "output_index": 0,
               "delta": "{\"a\":1}"}),
    ];
    let _: Vec<Value> = mon.capture(chunks, "responses").collect();
    assert_eq!(
        rec_tool_calls(&rec),
        vec![json!({"id": "c1", "name": "f", "arguments": "{\"a\":1}"})]
    );
    mon.finish();
}

#[test]
fn non_streamed_tool_call_is_read_from_the_body() {
    let mon = monitor("test-model");
    let rec = mon.begin("/v1/chat/completions", &json!({"model": "test-model", "messages": []}));
    mon.json(
        200,
        &json!({"choices": [{"message": {"tool_calls": [
            {"id": "call_1", "type": "function",
             "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}]}}]}),
    );
    mon.finish();
    assert_eq!(
        rec_tool_calls(&rec),
        vec![json!({"id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"})]
    );

    let mon = monitor("test-model");
    let rec = mon.begin("/v1/messages", &json!({"model": "test-model", "messages": []}));
    mon.json(
        200,
        &json!({"content": [{"type": "text", "text": "ok"},
                            {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]}),
    );
    mon.finish();
    let calls = rec_tool_calls(&rec);
    assert_eq!(calls[0]["id"], json!("t1"));
    assert_eq!(calls[0]["name"], json!("f"));
    assert_eq!(serde_json::from_str::<Value>(&calls[0]["arguments"].as_str().unwrap().to_string()).unwrap(), json!({"a": 1}));
}

#[test]
fn offered_tools_are_recorded_with_their_parameters() {
    let mon = monitor("test-model");
    let schema = json!({"type": "object", "required": ["city"], "properties": {
        "city": {"type": "string", "description": "Where\nto look"},
        "days": {"type": "integer"}}});
    let req = json!({"model": "test-model", "messages": [], "tools": [
        {"type": "function", "function": {"name": "get_weather",
            "description": "Weather.\nSecond line.", "parameters": schema}},
        {"name": "search", "description": "x".repeat(1000),
            "input_schema": {"type": "object", "properties": {}}}]});
    let rec = mon.begin("/v1/chat/completions", &req);
    mon.finish();
    let detail = mon.snapshot_id(&rec_id(&rec)).unwrap();
    let tools = detail["tools"].as_array().unwrap();
    let weather = &tools[0];
    let search = &tools[1];
    assert_eq!(weather["name"], json!("get_weather"));
    assert_eq!(weather["description"], json!("Weather. Second line."));
    assert_eq!(
        weather["params"],
        json!([
            {"name": "city", "type": "string", "required": true, "description": "Where to look"},
            {"name": "days", "type": "integer", "required": false, "description": ""}])
    );
    assert!(search["description"].as_str().unwrap().chars().count() < 300);
    // the list is summaries only; the detail carries the tools
    assert!(mon.snapshot()["requests"][0].get("tools").is_none());
    assert_eq!(mon.snapshot_id(&rec_id(&rec)).unwrap()["tools"].as_array().unwrap().len(), 2);
}

#[test]
fn gather_merges_every_model_newest_first() {
    let a = monitor("alpha");
    let b = monitor("beta");
    let one = a.begin("/v1/chat/completions", &json!({"messages": []}));
    a.finish();
    let two = b.begin("/v1/messages", &json!({"messages": []}));
    b.finish();
    one.lock().unwrap().started_at = 1.0;
    two.lock().unwrap().started_at = 2.0;
    let got = gather(&[&a, &b], None).unwrap();
    assert!(got.get("enabled").is_none());
    let requests = got["requests"].as_array().unwrap();
    let pairs: Vec<(String, String)> = requests
        .iter()
        .map(|r| {
            (
                r["model"].as_str().unwrap().to_string(),
                r["id"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    assert_eq!(pairs, vec![("beta".to_string(), rec_id(&two)), ("alpha".to_string(), rec_id(&one))]);
    assert_eq!(gather(&[&a, &b], Some(&rec_id(&two))).unwrap()["id"], json!(rec_id(&two)));
    assert!(gather(&[&a, &b], Some("deadbeef0000")).is_none());
}

#[test]
fn clear_drops_finished_keeps_running_until_they_finish() {
    let a = monitor("alpha");
    let b = monitor("beta");
    let done = a.begin("/v1/chat/completions", &json!({"messages": []}));
    a.finish();
    let running = b.begin("/v1/chat/completions", &json!({"stream": true, "messages": []}));
    assert_eq!(clear(&[&a, &b]), json!({"remaining": 1}));
    assert_eq!(a.snapshot()["requests"].as_array().unwrap().len(), 0);
    let ids: Vec<String> = b
        .snapshot()["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(ids, vec![rec_id(&running)]);
    let _: Vec<Value> = mon_capture_content(&b, &running, "still recorded");
    assert_eq!(rec_str(&running, "output"), "still recorded");
    b.finish();
    assert_eq!(b.snapshot()["requests"].as_array().unwrap().len(), 0);
    assert!(!a
        .snapshot()["requests"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r["id"] == json!(rec_id(&done))));
}

// Helper mirroring the suite's `list(b.capture(iter([{"choices": [{"delta":
// {"content": "still recorded"}}]}]), "openai"))`.
fn mon_capture_content(mon: &Monitor, _rec: &RecordHandle, content: &str) -> Vec<Value> {
    let chunks = vec![json!({"choices": [{"delta": {"content": content}}]})];
    mon.capture(chunks, "openai").collect()
}

#[test]
fn stream_truncation_boundaries_output_and_reasoning() {
    for limit in [32, CHARS] {
        for unit in ["a", "\u{6c49}", "\u{1f600}"] {
            for (field, key) in [("output", "content"), ("reasoning", "reasoning_content")] {
                // Build chunks that land on limit - 1, then +1 to limit, then empty, then +1 over limit
                let mon = monitor_chars("test-model", limit);
                let rec = mon.begin(
                    "/v1/chat/completions",
                    &json!({"model": "test-model", "stream": true, "messages": []}),
                );
                let step = if limit == 32 { 7 } else { 4093 };
                let base_len = limit - 1;
                let mut chunks: Vec<Value> = Vec::new();
                let mut made = 0;
                while made + step <= base_len {
                    chunks.push(json!({"choices": [{"delta": {key: unit.repeat(step)}}]}));
                    made += step;
                }
                if base_len % step != 0 {
                    chunks.push(json!({"choices": [{"delta": {key: unit.repeat(base_len % step)}}]}));
                }
                for chunk in &chunks {
                    mon.eat(&rec, "openai", chunk);
                }
                let d_under = mon.snapshot_id(&rec_id(&rec)).unwrap();
                assert_eq!(d_under[field].as_str().unwrap(), unit.repeat(limit - 1));
                assert_eq!(d_under[format!("{}_truncated", field)], json!(false));

                mon.eat(&rec, "openai", &json!({"choices": [{"delta": {key: unit}}]}));
                let d_exact = mon.snapshot_id(&rec_id(&rec)).unwrap();
                assert_eq!(d_exact[field].as_str().unwrap(), unit.repeat(limit));
                assert_eq!(d_exact[format!("{}_truncated", field)], json!(false));

                // Empty delta at exact limit must not mark truncated
                mon.eat(&rec, "openai", &json!({"choices": [{"delta": {key: ""}}]}));
                assert_eq!(mon.snapshot_id(&rec_id(&rec)).unwrap()[format!("{}_truncated", field)], json!(false));

                // One more character tips over the limit and stops appending
                mon.eat(&rec, "openai", &json!({"choices": [{"delta": {key: unit}}]}));
                mon.eat(&rec, "openai", &json!({"choices": [{"delta": {key: unit.repeat(5)}}]}));
                let d_over = mon.snapshot_id(&rec_id(&rec)).unwrap();
                assert_eq!(d_over[field].as_str().unwrap(), unit.repeat(limit));
                assert_eq!(d_over[format!("{}_truncated", field)], json!(true));

                mon.finish();
                assert!(rec_field(&rec, |r| r.bufs.is_none()));
                assert_eq!(rec_str(&rec, field), unit.repeat(limit));
                assert!(rec_field(&rec, |r| match field {
                    "output" => r.output_truncated,
                    _ => r.reasoning_truncated,
                }));
                let d_final = mon.snapshot_id(&rec_id(&rec)).unwrap();
                let s_final = &mon.snapshot()["requests"][0];
                assert!(!d_final
                    .as_object()
                    .unwrap()
                    .keys()
                    .any(|k| k.starts_with('_')));
                assert!(!s_final
                    .as_object()
                    .unwrap()
                    .keys()
                    .any(|k| k.starts_with('_')));
                assert_eq!(d_final[field].as_str().unwrap(), unit.repeat(limit));
                assert_eq!(d_final[format!("{}_truncated", field)], json!(true));
            }
        }
    }

    // Multi-character chunk straddling the exact boundary
    let mon = monitor_chars("test-model", 10);
    let rec = mon.begin(
        "/v1/chat/completions",
        &json!({"model": "test-model", "stream": true, "messages": []}),
    );
    let chunks = vec![
        json!({"choices": [{"delta": {"content": "\u{4f60}\u{597d}\u{4e16}\u{754c}\u{4f60}\u{597d}\u{4e16}\u{754c}",
                                        "reasoning_content": "\u{1f600}\u{1f680}\u{1f525}\u{2728}\u{1f600}\u{1f680}\u{1f525}\u{2728}"}}]}),
        json!({"choices": [{"delta": {"content": "\u{7532}\u{4e59}\u{4e19}\u{4e36}",
                                        "reasoning_content": "\u{1f389}\u{1f38a}\u{1f388}\u{1f381}"}}]}),
        json!({"choices": [{"delta": {"content": "\u{620a}\u{5df1}", "reasoning_content": "\u{1f31f}"}}]}),
    ];
    let _: Vec<Value> = mon.capture(chunks, "openai").collect();
    assert_eq!(
        rec_str(&rec, "output"),
        "\u{4f60}\u{597d}\u{4e16}\u{754c}\u{4f60}\u{597d}\u{4e16}\u{754c}\u{7532}\u{4e59}"
    );
    assert!(rec_field(&rec, |r| r.output_truncated));
    assert_eq!(
        rec_str(&rec, "reasoning"),
        "\u{1f600}\u{1f680}\u{1f525}\u{2728}\u{1f600}\u{1f680}\u{1f525}\u{2728}\u{1f389}\u{1f38a}"
    );
    assert!(rec_field(&rec, |r| r.reasoning_truncated));
    mon.finish();
}

#[test]
fn tool_call_arguments_truncation_incremental_and_whole() {
    let chars = 16;
    for unit in ["x", "\u{4e2d}", "\u{1f680}"] {
        // Incremental streaming across CHARS - 1, CHARS, CHARS + 1
        let mon = monitor_chars("test-model", chars);
        let rec = mon.begin(
            "/v1/chat/completions",
            &json!({"model": "test-model", "stream": true, "messages": []}),
        );
        let part = |args: &str, with_id: bool| {
            let mut fn_obj = json!({"arguments": args});
            if with_id {
                fn_obj["name"] = json!("fn");
            }
            let mut delta_call = json!({"index": 0, "function": fn_obj});
            if with_id {
                delta_call["id"] = json!("c0");
            }
            json!({"choices": [{"delta": {"tool_calls": [delta_call]}}]})
        };
        mon.eat(&rec, "openai", &part(&unit.repeat(10), true));
        mon.eat(&rec, "openai", &part(&unit.repeat(5), false));
        let d1 = mon.snapshot_id(&rec_id(&rec)).unwrap();
        assert_eq!(
            d1["tool_calls"],
            json!([{ "id": "c0", "name": "fn", "arguments": unit.repeat(15) }])
        );
        assert_eq!(d1["tool_calls_truncated"], json!(false));

        mon.eat(&rec, "openai", &part(&unit.repeat(1), false));
        let d2 = mon.snapshot_id(&rec_id(&rec)).unwrap();
        assert_eq!(
            d2["tool_calls"],
            json!([{ "id": "c0", "name": "fn", "arguments": unit.repeat(16) }])
        );
        assert_eq!(d2["tool_calls_truncated"], json!(false));

        // Empty fragment at exact CHARS must not set truncated
        mon.eat(&rec, "openai", &part("", false));
        assert_eq!(mon.snapshot_id(&rec_id(&rec)).unwrap()["tool_calls_truncated"], json!(false));

        // Exceeding CHARS caps arguments and sets truncated
        mon.eat(&rec, "openai", &part(&unit.repeat(3), false));
        let d3 = mon.snapshot_id(&rec_id(&rec)).unwrap();
        assert_eq!(
            d3["tool_calls"],
            json!([{ "id": "c0", "name": "fn", "arguments": unit.repeat(16) }])
        );
        assert_eq!(d3["tool_calls_truncated"], json!(true));
        mon.finish();
        assert_eq!(
            rec_tool_calls(&rec),
            vec![json!({ "id": "c0", "name": "fn", "arguments": unit.repeat(16) })]
        );

        // whole=True via Responses output_item.done at CHARS - 1, CHARS, CHARS + 1
        for (count, expected_cut) in [(15, false), (16, false), (17, true)] {
            let mon = monitor_chars("test-model", chars);
            let rec = mon.begin(
                "/v1/responses",
                &json!({"model": "test-model", "stream": true, "input": "hi"}),
            );
            let payload: String = "\u{4f60}".repeat(count);
            let chunks = vec![
                json!({"type": "response.output_item.added", "output_index": 0,
                       "item": {"type": "function_call", "call_id": "fc1", "name": "run"}}),
                json!({"type": "response.function_call_arguments.delta", "output_index": 0,
                       "delta": "ab"}),
                json!({"type": "response.output_item.done", "output_index": 0,
                       "item": {"type": "function_call", "call_id": "fc1", "name": "run",
                                "arguments": payload}}),
            ];
            let _: Vec<Value> = mon.capture(chunks, "responses").collect();
            let expected: String = payload.chars().take(16).collect();
            assert_eq!(
                rec_tool_calls(&rec),
                vec![json!({ "id": "fc1", "name": "run", "arguments": expected })]
            );
            assert_eq!(
                rec_field(&rec, |r| r.tool_calls_truncated),
                expected_cut
            );
            mon.finish();
        }

        // whole=True shorter replacement preserves earlier truncation flag and resets buffer length
        let mon = monitor_chars("test-model", chars);
        let rec = mon.begin(
            "/v1/responses",
            &json!({"model": "test-model", "stream": true, "input": "hi"}),
        );
        mon.eat(
            &rec,
            "responses",
            &json!({"type": "response.output_item.added", "output_index": 0,
                    "item": {"type": "function_call", "call_id": "fc2", "name": "run"}}),
        );
        mon.eat(
            &rec,
            "responses",
            &json!({"type": "response.function_call_arguments.delta", "output_index": 0,
                    "delta": "\u{1f680}".repeat(20)}),
        );
        assert!(mon.snapshot_id(&rec_id(&rec)).unwrap()["tool_calls_truncated"] == json!(true));
        mon.eat(
            &rec,
            "responses",
            &json!({"type": "response.output_item.done", "output_index": 0,
                    "item": {"type": "function_call", "call_id": "fc2", "name": "run",
                             "arguments": "ok"}}),
        );
        let d_done = mon.snapshot_id(&rec_id(&rec)).unwrap();
        assert_eq!(
            d_done["tool_calls"],
            json!([{ "id": "fc2", "name": "run", "arguments": "ok" }])
        );
        assert_eq!(d_done["tool_calls_truncated"], json!(true));
        mon.eat(
            &rec,
            "responses",
            &json!({"type": "response.function_call_arguments.delta", "output_index": 0,
                    "delta": "!"}),
        );
        assert_eq!(
            mon.snapshot_id(&rec_id(&rec)).unwrap()["tool_calls"][0]["arguments"],
            json!("ok!")
        );
        mon.finish();
    }
}

#[test]
fn detail_and_summary_return_detached_copies() {
    let mon = monitor("test-model");
    let rec = mon.begin(
        "/v1/chat/completions",
        &json!({"model": "test-model", "stream": true, "messages": []}),
    );
    mon.eat(
        &rec,
        "openai",
        &json!({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_1", "type": "function",
             "function": {"name": "search", "arguments": "{\"q\": \"a"}}]}}],
            "usage": {"completion_tokens": 1},
            "timings": {"generated": 1, "decode_ms": 50.0}}),
    );

    let mut before_detail = mon.snapshot_id(&rec_id(&rec)).unwrap();
    let mut before_summary = mon.snapshot()["requests"][0].clone();
    assert_eq!(
        before_detail["tool_calls"],
        json!([{ "id": "call_1", "name": "search", "arguments": "{\"q\": \"a" }])
    );

    // Subsequent _call() updates slot 0 and adds slot 1
    mon.eat(
        &rec,
        "openai",
        &json!({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "b\"}"}},
            {"index": 1, "id": "call_2", "type": "function",
             "function": {"name": "fetch", "arguments": "{}"}}]}}]}),
    );

    // Previously returned detail must be completely unchanged
    assert_eq!(
        before_detail["tool_calls"],
        json!([{ "id": "call_1", "name": "search", "arguments": "{\"q\": \"a" }])
    );

    // Mutating returned snapshots must not leak back into the monitor's stored record
    before_detail["tool_calls"][0]["arguments"] = json!("mutated");
    before_detail["tool_calls"]
        .as_array_mut()
        .unwrap()
        .push(json!({"id": "fake", "name": "fake", "arguments": ""}));
    before_detail["usage"]["completion_tokens"] = json!(999);
    before_detail["timings"]["generated"] = json!(999);
    before_summary["usage"]["completion_tokens"] = json!(888);
    before_summary["timings"]["generated"] = json!(888);

    let after_detail = mon.snapshot_id(&rec_id(&rec)).unwrap();
    assert_eq!(
        after_detail["tool_calls"],
        json!([
            { "id": "call_1", "name": "search", "arguments": "{\"q\": \"ab\"}" },
            { "id": "call_2", "name": "fetch", "arguments": "{}" },
        ])
    );
    assert_eq!(after_detail["usage"], json!({"completion_tokens": 1}));
    assert_eq!(after_detail["timings"]["generated"], json!(1));
    mon.finish();
}

#[test]
fn concurrent_snapshot_clear_eat_and_call_are_thread_safe() {
    let mon = Arc::new(monitor("test-model"));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let active_ids: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    // Python wraps each thread body in try/except and appends the exception to `errors`; the
    // Rust counterpart catches the panic and records its message, so a failed assertion in a
    // worker fails the test instead of dying silently.
    fn record(errors: &Arc<Mutex<Vec<String>>>, payload: Box<dyn std::any::Any + Send>) {
        let msg = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "panic".to_string());
        errors.lock().unwrap().push(msg);
    }

    let mut handles = Vec::new();
    for worker_idx in 0..3 {
        let mon = mon.clone();
        let errors_t = errors.clone();
        let active_ids = active_ids.clone();
        handles.push(std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                for i in 0..40 {
                    let rec = mon.begin(
                        "/v1/chat/completions",
                        &json!({"model": "test-model", "stream": true,
                                "messages": [{"role": "user", "content": format!("w{}-{}", worker_idx, i)}]}),
                    );
                    {
                        let mut ids = active_ids.lock().unwrap();
                        ids.push(rec_id(&rec));
                        if ids.len() > 16 {
                            let trim = ids.len() - 16;
                            ids.drain(..trim);
                        }
                    }
                    for step in 0..25 {
                        mon.eat(
                            &rec,
                            "openai",
                            &json!({"choices": [{"delta": {
                                "reasoning_content": "\u{601d}",
                                "content": format!("t{} ", step),
                                "tool_calls": [
                                    {"index": 0, "id": format!("c_{}_{}", worker_idx, i),
                                     "type": "function",
                                     "function": {"name": "calc", "arguments": format!("{},", step)}},
                                ],
                            }}]}),
                        );
                    }
                    {
                        let _g = mon.lock();
                        mon.call(
                            &rec,
                            SlotKey::Index(1),
                            Some(&format!("w_{}_{}", worker_idx, i)),
                            Some("done"),
                            &format!("{{\"ok\":true}}"),
                            true,
                        );
                    }
                    mon.finish();
                }
            }));
            if let Err(payload) = result {
                record(&errors_t, payload);
            }
        }));
    }
    let reader_handles: Vec<_> = (0..2)
        .map(|_| {
            let mon = mon.clone();
            let stop = stop.clone();
            let errors_t = errors.clone();
            let active_ids = active_ids.clone();
            std::thread::spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        let snap = mon.snapshot();
                        let encoded = serde_json::to_string(&snap).unwrap();
                        assert!(encoded.contains("requests"));
                        for item in snap["requests"].as_array().unwrap() {
                            assert!(!item
                                .as_object()
                                .unwrap()
                                .keys()
                                .any(|k| k.starts_with('_')));
                        }
                        let ids: Vec<String> = {
                            let ids = active_ids.lock().unwrap();
                            ids.iter().rev().take(4).rev().cloned().collect()
                        };
                        for rid in ids {
                            if let Some(det) = mon.snapshot_id(&rid) {
                                serde_json::to_string(&det).unwrap();
                                assert!(!det.as_object().unwrap().keys().any(|k| k.starts_with('_')));
                                for call in det["tool_calls"].as_array().unwrap() {
                                    let mut keys: Vec<&String> = call.as_object().unwrap().keys().collect();
                                    keys.sort();
                                    assert_eq!(keys, vec!["arguments", "id", "name"]);
                                }
                            }
                        }
                    }
                }));
                if let Err(payload) = result {
                    record(&errors_t, payload);
                }
            })
        })
        .collect();
    let cleaner = {
        let mon = mon.clone();
        let stop = stop.clone();
        let errors_t = errors.clone();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    mon.clear();
                }
            }));
            if let Err(payload) = result {
                record(&errors_t, payload);
            }
        })
    };
    for h in handles {
        let _ = h.join();
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for h in reader_handles.into_iter().chain(std::iter::once(cleaner)) {
        let _ = h.join();
    }
    assert!(errors.lock().unwrap().is_empty());
}
