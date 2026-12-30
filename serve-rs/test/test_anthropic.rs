mod tests {
    use super::super::*;
    use crate::logprobs::LpEntry;
    use crate::tool_calls::ToolCall;

    /// A logprob entry as the service delivers it: one token at the pinned logprob.
    fn lpe(token: &str) -> LpEntry {
        LpEntry {
            token: token.to_string(),
            logprob: -0.25,
            bytes: token.as_bytes().to_vec(),
            top_logprobs: vec![],
        }
    }

    /// The same entry as its OpenAI JSON shape, for expected values.
    fn lp(token: &str) -> Value {
        lpe(token).to_json()
    }

    fn call(name: &str, arguments: Value, id: &str) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments: arguments.as_object().cloned().unwrap_or_default(),
            id: id.to_string(),
        }
    }

    fn ev(name: &str, value: Value) -> AnthropicEvent {
        AnthropicEvent::new(name, value)
    }

    /// Serialize with the map's insertion order, the counterpart of Python's `_canonical`.
    fn canonical(value: &Value) -> String {
        serde_json::to_string(value).unwrap()
    }

    fn feed_all(emitter: &mut Emitter, items: &[ServiceItem]) -> Vec<AnthropicEvent> {
        let mut events = Vec::new();
        for item in items {
            events.extend(emitter.feed(item));
        }
        events
    }

    /// The opening `message_start` the collect edge cases build their streams on.
    fn msg_start(mid: &str) -> AnthropicEvent {
        ev(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": mid, "type": "message", "role": "assistant", "model": "m",
                    "content": [], "stop_reason": null, "stop_sequence": null,
                    "usage": { "input_tokens": 4, "output_tokens": 0 },
                },
            }),
        )
    }

    fn block_start(index: i64, block: Value) -> AnthropicEvent {
        ev("content_block_start", json!({ "type": "content_block_start", "index": index, "content_block": block }))
    }

    fn json_delta(index: i64, piece: &str) -> AnthropicEvent {
        ev(
            "content_block_delta",
            json!({
                "type": "content_block_delta", "index": index,
                "delta": { "type": "input_json_delta", "partial_json": piece },
            }),
        )
    }

    fn text_delta(index: i64, text: &str) -> AnthropicEvent {
        ev(
            "content_block_delta",
            json!({
                "type": "content_block_delta", "index": index,
                "delta": { "type": "text_delta", "text": text },
            }),
        )
    }

    fn thinking_delta(index: i64, text: &str) -> AnthropicEvent {
        ev(
            "content_block_delta",
            json!({
                "type": "content_block_delta", "index": index,
                "delta": { "type": "thinking_delta", "thinking": text },
            }),
        )
    }

    fn block_stop(index: i64) -> AnthropicEvent {
        ev("content_block_stop", json!({ "type": "content_block_stop", "index": index }))
    }

    /// `AnthropicEventsTests.test_multi_block_stream_events_and_key_order`: the block start/stop
    /// sequence and the exact key ordering of the block dicts, then the collected message.
    #[test]
    fn the_multi_block_stream_events_and_key_order() {
        let c0 = call("lookup", json!({ "q": "alpha" }), "call_0");
        let c1 = call("calc", json!({ "x": 1, "y": 2 }), "call_1");
        let items = vec![
            ServiceItem::Ping,
            ServiceItem::Logprobs(Channel::Reasoning, lpe("th"), None),
            ServiceItem::Event(Event::reasoning("th".into())),
            ServiceItem::Event(Event::reasoning(String::new())),
            ServiceItem::Logprobs(Channel::Reasoning, lpe("ink"), None),
            ServiceItem::Event(Event::reasoning("ink".into())),
            ServiceItem::Logprobs(Channel::Content, lpe("Hi"), None),
            ServiceItem::Event(Event::content("Hi".into())),
            ServiceItem::Event(Event::content(String::new())),
            ServiceItem::Logprobs(Channel::Content, lpe("!"), None),
            ServiceItem::Event(Event::content("!".into())),
            ServiceItem::Logprobs(Channel::Tool, lpe("{"), Some(0)),
            ServiceItem::Event(Event::with_call(EventKind::ToolStart, String::new(), Some(c0.clone()))),
            ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "{\"q\":".into(), Some(c0.clone()))),
            ServiceItem::Logprobs(Channel::Tool, lpe("}"), Some(0)),
            ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "\"alpha\"}".into(), Some(c0.clone()))),
            ServiceItem::Event(Event::with_call(EventKind::ToolCall, String::new(), Some(c0.clone()))),
            ServiceItem::Logprobs(Channel::Tool, lpe("c1"), Some(1)),
            ServiceItem::Event(Event::with_call(EventKind::ToolCall, String::new(), Some(c1.clone()))),
            ServiceItem::Logprobs(Channel::Tool, lpe("end"), Some(1)),
            ServiceItem::Done(Box::new(DoneFacts {
                finish: "stop".into(),
                completion_tokens: 12,
                reused: Some(2),
                stop_sequence: None,
                timings: Some(json!({ "predicted_n": 12 })),
                reasoning_wrap_up: None,
                ..Default::default()
            })),
        ];
        let mut emitter = Emitter::new("test-model", 5, true, true, true, Some("msg_fixed"));
        let events = feed_all(&mut emitter, &items);

        // The block start/stop sequence and the exact key ordering of the block dicts.
        let starts: Vec<Value> = events
            .iter()
            .filter(|event| event.name == "content_block_start")
            .map(|event| event.value["content_block"].clone())
            .collect();
        let key_orders: Vec<Vec<&str>> = starts
            .iter()
            .map(|block| block.as_object().unwrap().keys().map(String::as_str).collect())
            .collect();
        assert_eq!(
            key_orders,
            vec![
                vec!["type", "thinking", "signature"],
                vec!["type", "text"],
                vec!["type", "id", "name", "input"],
                vec!["type", "id", "name", "input"],
            ]
        );
        let block_types: Vec<&str> =
            starts.iter().map(|block| block["type"].as_str().unwrap()).collect();
        assert_eq!(block_types, ["thinking", "text", "tool_use", "tool_use"]);

        let collected = collect(&events);
        let expected = json!({
            "id": "msg_fixed",
            "type": "message",
            "role": "assistant",
            "model": "test-model",
            "content": [
                { "type": "thinking", "thinking": "think", "signature": "" },
                { "type": "text", "text": "Hi!" },
                { "type": "tool_use", "id": "call_0", "name": "lookup", "input": { "q": "alpha" } },
                { "type": "tool_use", "id": "call_1", "name": "calc", "input": { "x": 1, "y": 2 } },
            ],
            "stop_reason": "tool_use",
            "stop_sequence": null,
            "usage": { "input_tokens": 3, "output_tokens": 12, "cache_read_input_tokens": 2 },
            "timings": { "predicted_n": 12 },
            "logprobs": {
                "content": [lp("Hi"), lp("!")],
                "reasoning_content": [lp("th"), lp("ink")],
                "tool_calls": [
                    { "index": 0, "content": [lp("{"), lp("}")] },
                    { "index": 1, "content": [lp("c1"), lp("end")] },
                ],
            },
        });
        assert_eq!(canonical(&collected), canonical(&expected));
    }

    /// `test_events_without_logprobs_and_stop_sequence`: no logprobs anywhere, and a stream that
    /// ended on a stop sequence reports it.
    #[test]
    fn events_without_logprobs_and_a_stop_sequence() {
        let items = vec![
            ServiceItem::Event(Event::reasoning("step".into())),
            ServiceItem::Event(Event::content("ans".into())),
            ServiceItem::Done(Box::new(DoneFacts {
                finish: "stop".into(),
                completion_tokens: 3,
                reused: None,
                stop_sequence: Some("END".into()),
                timings: None,
                reasoning_wrap_up: None,
                ..Default::default()
            })),
        ];
        let mut emitter = Emitter::new("test-model", 2, true, false, true, Some("msg_seq"));
        let events = feed_all(&mut emitter, &items);
        for event in &events {
            assert!(event.value.get("logprobs").is_none(), "{} carried logprobs", event.name);
        }
        let collected = collect(&events);
        assert_eq!(collected["stop_reason"], json!("stop_sequence"));
        assert_eq!(collected["stop_sequence"], json!("END"));
        assert_eq!(
            collected["content"],
            json!([
                { "type": "thinking", "thinking": "step", "signature": "" },
                { "type": "text", "text": "ans" },
            ])
        );
    }

    /// A ping before the engine has counted the prompt opens nothing: the `message_start` waits for
    /// the first counted item.
    #[test]
    fn a_ping_before_the_prompt_is_counted_opens_nothing() {
        let mut emitter = Emitter::new("test-model", 5, false, false, true, Some("msg_late"));
        let pinged = feed_all(&mut emitter, &[ServiceItem::Ping]);
        assert!(pinged.is_empty());
        let opened = feed_all(&mut emitter, &[ServiceItem::Event(Event::content("hi".into()))]);
        assert_eq!(opened[0].name, "message_start");
        assert_eq!(opened[0].value["message"]["id"], json!("msg_late"));
    }

    /// `test_events_large_stream`: 40k events accumulate linearly into three blocks.
    #[test]
    fn the_large_stream_accumulates() {
        let total: usize = 40_000;
        let c0 = call("write", json!({ "data": "" }), "call_big");
        let mut items: Vec<ServiceItem> = Vec::new();
        for _ in 0..10_000 {
            items.push(ServiceItem::Event(Event::reasoning("r".into())));
        }
        for _ in 0..15_000 {
            items.push(ServiceItem::Event(Event::content("t".into())));
        }
        items.push(ServiceItem::Event(Event::with_call(EventKind::ToolStart, String::new(), Some(c0.clone()))));
        items.push(ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "{\"s\":\"".into(), Some(c0.clone()))));
        for _ in 0..total - 25_002 {
            items.push(ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "x".into(), Some(c0.clone()))));
        }
        items.push(ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "\"}".into(), Some(c0.clone()))));
        items.push(ServiceItem::Event(Event::with_call(EventKind::ToolCall, String::new(), Some(c0.clone()))));
        items.push(ServiceItem::Done(Box::new(DoneFacts {
            finish: "stop".into(),
            completion_tokens: total as u64,
            ..Default::default()
        })));

        let mut emitter = Emitter::new("test-model", 1, true, false, true, Some("msg_big"));
        let events = feed_all(&mut emitter, &items);
        let collected = collect(&events);
        let blocks = collected["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0]["thinking"], json!("r".repeat(10_000)));
        assert_eq!(blocks[1]["text"], json!("t".repeat(15_000)));
        assert_eq!(blocks[2]["input"], json!({ "s": "x".repeat(total - 25_002) }));
        assert_eq!(collected["stop_reason"], json!("tool_use"));
    }

    /// `test_partial_json_empty_invalid_and_unclosed`: an empty call parses as an empty object, a
    /// broken one is dropped, an unclosed-then-completed one is kept.
    #[test]
    fn partial_json_empty_invalid_and_unclosed() {
        let events = vec![
            msg_start("msg_1"),
            block_start(
                0,
                json!({ "type": "tool_use", "id": "t0", "name": "noop", "input": {} }),
            ),
            json_delta(0, ""),
            block_stop(0),
            block_start(
                1,
                json!({ "type": "tool_use", "id": "t1", "name": "bad", "input": {} }),
            ),
            json_delta(1, "{\"broken"),
            block_stop(1),
            block_start(
                2,
                json!({ "type": "tool_use", "id": "t2", "name": "ok", "input": {} }),
            ),
            json_delta(2, "{\"k\":"),
            json_delta(2, ""),
            json_delta(2, "\"v\"}"),
            block_stop(2),
            ev(
                "message_delta",
                json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": "end_turn", "stop_sequence": null },
                    "usage": { "output_tokens": 5 },
                }),
            ),
            ev("message_stop", json!({ "type": "message_stop" })),
        ];
        let msg = collect(&events);
        assert_eq!(
            canonical(&msg["content"]),
            canonical(&json!([
                { "type": "tool_use", "id": "t0", "name": "noop", "input": {} },
                { "type": "tool_use", "id": "t2", "name": "ok", "input": { "k": "v" } },
            ]))
        );
    }

    /// `test_empty_partial_json_without_stop_drops_block`: a call the output ended inside has no
    /// input to give, so the block is dropped rather than served half-built.
    #[test]
    fn empty_partial_json_without_stop_drops_block() {
        let events = vec![
            msg_start("msg_1"),
            block_start(
                0,
                json!({ "type": "tool_use", "id": "t0", "name": "f", "input": {} }),
            ),
            json_delta(0, ""),
        ];
        let msg = collect(&events);
        assert_eq!(msg["content"], json!([]));
        assert_eq!(msg["stop_reason"], json!("end_turn"));
    }

    /// `test_tool_block_without_deltas_kept_when_unclosed`: a call with no argument pieces at all
    /// keeps its empty input.
    #[test]
    fn a_tool_block_without_deltas_is_kept_when_unclosed() {
        let events = vec![
            msg_start("msg_1"),
            block_start(
                0,
                json!({ "type": "tool_use", "id": "t0", "name": "f", "input": {} }),
            ),
        ];
        let msg = collect(&events);
        assert_eq!(
            canonical(&msg["content"]),
            canonical(&json!([
                { "type": "tool_use", "id": "t0", "name": "f", "input": {} },
            ]))
        );
    }

    /// `test_unclosed_text_and_thinking_and_initial_values_preserved`: held pieces flush into the
    /// open block when the next block starts, and the block's own initial text is kept.
    #[test]
    fn unclosed_text_and_thinking_are_flushed() {
        let events = vec![
            msg_start("msg_1"),
            block_start(
                0,
                json!({ "type": "thinking", "thinking": "pre:", "signature": "sig1" }),
            ),
            thinking_delta(0, "a"),
            thinking_delta(0, ""),
            thinking_delta(0, "b"),
            // The next block starts without a content_block_stop on the previous one.
            block_start(1, json!({ "type": "text", "text": "hello " })),
            text_delta(1, "world"),
        ];
        let msg = collect(&events);
        assert_eq!(
            canonical(&msg["content"]),
            canonical(&json!([
                { "type": "thinking", "thinking": "pre:ab", "signature": "sig1" },
                { "type": "text", "text": "hello world" },
            ]))
        );
    }

    /// `test_message_delta_without_message_start_and_empty_logprobs`: a stream without a
    /// `message_start` collects into the default shell, and empty logprobs still produce the
    /// `logprobs` object.
    #[test]
    fn message_delta_without_message_start_and_empty_logprobs() {
        let mut json_event = json_delta(0, "{}");
        json_event.value["logprobs"] = json!([]);
        let events = vec![
            ev("ping", json!({ "type": "ping" })),
            block_start(
                0,
                json!({ "type": "tool_use", "id": "t0", "name": "f", "input": {} }),
            ),
            json_event,
            block_stop(0),
            ev(
                "message_delta",
                json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": "tool_use", "stop_sequence": null },
                    "usage": { "output_tokens": 1 },
                }),
            ),
        ];
        let msg = collect(&events);
        let expected = json!({
            "id": "",
            "type": "message",
            "role": "assistant",
            "model": "",
            "content": [{ "type": "tool_use", "id": "t0", "name": "f", "input": {} }],
            "stop_reason": "tool_use",
            "stop_sequence": null,
            "usage": { "input_tokens": 0, "output_tokens": 1 },
            "logprobs": { "content": [], "tool_calls": [{ "index": 0, "content": [] }] },
        });
        assert_eq!(canonical(&msg), canonical(&expected));
    }
}

mod route_tests {
    use super::super::*;

    fn app_state(grammar: crate::GrammarOptions) -> Arc<AppState> {
        Arc::new(AppState {
            models: vec![crate::ModelInfo {
                name: "m".into(),
            }],
            engines: Arc::new(std::sync::Mutex::new(Vec::new())),
            tokenizers: vec![],
            router: crate::router::Router::new(Vec::new(), crate::router::RouterConfig::default())
                .expect("an empty router builds"),
            grammar,
            api_key: String::new(),
            cors_origins: Vec::new(),
            host_names: Vec::new(),
            session_headers: Vec::new(),
            logs: Arc::new(crate::logbuf::LogBuffer::new()),
            ui_state: std::sync::OnceLock::new(),
            config_text: None,
            settings_view: None,
            health_loading_503: false,
        })
    }

    fn state() -> Arc<AppState> {
        app_state(crate::GrammarOptions::default())
    }

    /// The response as its status and parsed body.
    async fn split(response: Response) -> (StatusCode, Value) {
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    /// A minimal unit for the prepare-phase tests: the validation half reads the model's forced
    /// opening and format kwargs off it, both of which default to empty, so the defaults carry it.
    struct TestUnit;

    impl RouterUnit for TestUnit {
        fn model(&self) -> String {
            "m".to_string()
        }
        fn gpu_indices(&self) -> Option<Vec<i64>> {
            None
        }
        fn gpu_index(&self) -> Option<i64> {
            None
        }
        fn vision_card(&self) -> Option<i64> {
            None
        }
        fn reading(&self) -> usize {
            0
        }
        fn expected_slots(&self) -> Option<usize> {
            None
        }
        fn batch(&self) -> usize {
            0
        }
        fn load(&self) -> Result<(), ServerFailure> {
            Ok(())
        }
        fn stop(&self) {}
    }

    fn test_unit() -> Arc<dyn RouterUnit> {
        Arc::new(TestUnit)
    }

    #[tokio::test]
    async fn the_anthropic_error_body_has_the_handler_shape() {
        // handler.py answers /v1/messages failures with {"error": {"type", "message"}}.
        let (status, body) = split(client_error("something went wrong")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["message"], "something went wrong");
    }

    #[test]
    fn the_prepare_phase_validates_the_request() {
        let state = state();
        let unit = test_unit();
        // An explicit cap rides as the request's own.
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 7});
        let prep = prepare_anthropic(&state, &unit, &req).expect("prepare");
        assert_eq!(prep.requested, 7);
        assert!(!prep.stream);
        // Without a cap the request leaves it to the server: the rest of the context.
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let prep = prepare_anthropic(&state, &unit, &req).expect("prepare");
        assert_eq!(prep.requested, 0);
        // The valid stops ride the sampling, where the run's StopMatcher cuts the answer.
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "stop": ["END"]});
        let prep = prepare_anthropic(&state, &unit, &req).expect("prepare");
        assert_eq!(prep.sampling.get("stop"), Some(&json!(["END"])));
    }

    #[tokio::test]
    async fn a_bad_tool_choice_is_a_400() {
        let state = state();
        let unit = test_unit();
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                         "tools": [{"type": "function", "name": "lookup", "parameters": {}}],
                         "tool_choice": {"type": "function", "name": "missing"}});
        let response = match prepare_anthropic(&state, &unit, &req) {
            Ok(_) => panic!("an unknown tool_choice should be refused"),
            Err(response) => response,
        };
        let (status, body) = split(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].as_str().unwrap().contains("tool_choice"));
    }

    #[test]
    fn the_thinking_switch_rides_the_template_kwargs() {
        let state = state();
        let unit = test_unit();
        // A request that turns thinking off carries the switch into the template kwargs, where the
        // service's prepare resolves it; one that turns it on leaves the template default to stand.
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                         "thinking": {"type": "disabled"}});
        let prep = prepare_anthropic(&state, &unit, &req).expect("prepare");
        assert_eq!(prep.kw.get("enable_thinking"), Some(&Value::Bool(false)));
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                         "thinking": {"type": "enabled"}});
        let prep = prepare_anthropic(&state, &unit, &req).expect("prepare");
        assert_ne!(prep.kw.get("enable_thinking"), Some(&Value::Bool(false)));
    }

    #[tokio::test]
    async fn structured_output_without_grammar_is_refused_in_anthropic_words() {
        // `--no-grammar`: a JSON response format the engine would not enforce is refused, worded
        // for the Messages API (handler_chat.py:270-273).
        let state = app_state(crate::GrammarOptions {
            enabled: false,
            gbnf: false,
            engine: true,
        });
        let unit = test_unit();
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                         "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}});
        let response = match prepare_anthropic(&state, &unit, &req) {
            Ok(_) => panic!("a JSON format without grammar should be refused"),
            Err(response) => response,
        };
        let (status, body) = split(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("output_config.format json_schema"),
            "{}",
            body["error"]["message"]
        );
    }

    #[test]
    fn engine_errors_map_to_their_status() {
        // A coded context refusal is a 400 in the Messages API's wording; the engine's own
        // failure a 500 (handler.py:857-875).
        let overflow = crate::engine_lines::request_err(
            "context_overflow prompt=100 context=4096 max_new=200: the prompt is too long",
            None,
        );
        let (status, kind, message) = request_error_failure(&overflow);
        assert_eq!(status, 400);
        assert_eq!(kind, "invalid_request_error");
        assert!(message.contains("exceed context limit"), "{message}");
        let (status, kind, message) =
            request_error_failure(&RequestError::Engine("the engine died unexpectedly".into()));
        assert_eq!(status, 500);
        assert_eq!(kind, "server_error");
        assert_eq!(message, "the engine died unexpectedly");
    }
}
