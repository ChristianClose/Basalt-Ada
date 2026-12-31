mod debug_req_tests {
    use super::super::*;

    #[test]
    fn the_debug_line_names_the_request_and_the_last_message() {
        let req = json!({"max_tokens": 100, "stream": true});
        let messages = vec![json!({"role": "user", "content": "hello\nworld"})];
        let line = debug_req_line("openai", &req, &messages, Some(&[]), 50, true, 7);
        assert_eq!(
            line,
            "[server] req openai: msgs=1 tools=0 max_tokens_raw=100/None max_new=50 \
             thinking=True stream=True prompt_tokens=7 last='user':'hello world'"
        );
    }

    #[test]
    fn the_debug_line_survives_an_empty_message_list() {
        let req = json!({"max_completion_tokens": 5, "stream": false});
        let line = debug_req_line("openai", &req, &[], None, 1, true, 2);
        assert_eq!(
            line,
            "[server] req openai: msgs=0 tools=0 max_tokens_raw=None/5 max_new=1 \
             thinking=True stream=False prompt_tokens=2 last=None:''"
        );
    }

    #[test]
    fn the_debug_line_previews_multimodal_content_and_truncates() {
        // A list content joins the parts' text; parts that are not dicts are skipped and a part
        // without text reads as nothing, as the generator's `p.get("text", "")` does.
        let messages = vec![json!({"role": "user", "content": [
            {"type": "text", "text": "aa"},
            {"type": "image_url"},
            "not-a-dict",
            {"type": "text"},
            {"type": "text", "text": "bb"},
        ]})];
        let req = json!({});
        let line = debug_req_line("responses", &req, &messages, None, 0, false, 0);
        assert!(line.contains("msgs=1 tools=0"), "{line}");
        // The empty texts of the two text-less parts still take their join separators, as
        // `" ".join` gives them: "aa", "", "", "bb" join to "aa   bb".
        assert!(line.contains("last='user':'aa   bb'"), "{line}");

        // The preview is cut at 80 characters, as `[:80]` does.
        let long = "x".repeat(200);
        let messages = vec![json!({"role": "user", "content": long})];
        let line = debug_req_line("anthropic", &req, &messages, None, 0, false, 0);
        assert!(line.contains(&format!(":'{}'", "x".repeat(80))), "{line}");
        assert!(!line.contains(&"x".repeat(81)), "{line}");
    }

    #[test]
    fn the_debug_line_quotes_the_raw_caps_python_style() {
        // The raw caps print as Python reprs: an absent key reads None, a string keeps its quotes.
        // A null content previews as the empty string — `str(body or "")` — not as None.
        let req = json!({"max_tokens": "many", "max_completion_tokens": 7, "stream": "yes"});
        let messages = vec![json!({"role": "assistant", "content": null})];
        let line = debug_req_line("openai", &req, &messages, Some(&[json!({}), json!({})]), 3, false, 4);
        // Python renders the empty preview as `''` — `str(body or "")` is the empty string.
        let want = "[server] req openai: msgs=1 tools=2 max_tokens_raw='many'/7 max_new=3 \
                    thinking=False stream=True prompt_tokens=4 last='assistant':''";
        assert_eq!(line, want);
    }
}

mod retry_tests {
    use super::super::*;
    use crate::qwen::Qwen;
    use crate::text::ByteTokenizer;

    /// Python's `TOOLS`: the one declared tool (bash).
    fn default_tools() -> Vec<Value> {
        vec![json!({"name": "bash", "parameters": {"properties": {"command": {"type": "string"}}}})]
    }

    /// Python's `CALL`: a complete, well-formed tool call.
    const CALL: &str = "<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n</tool_call>";

    /// Python's `STRAY`: prose, a code fence left open, a dead `<tool_call>...`, then a real call.
    /// Four fence marks (an even count), so its tail is "unreadable", not "fence".
    const STRAY: &str = "the reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nso the call is read.\n\n<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n</tool_call>";

    /// A scripted engine mirroring serve/engine/mock.py's `MockEngine`: it replays each script
    /// (the tokenised reply plus `IM_END`) as the token stream and records every prompt it is
    /// handed. A list of scripts gives one per pass, the last repeating (Python's turn counter).
    struct ReplayEngine {
        max_context: u64,
        scripts: Vec<Vec<u32>>,
        turns: Mutex<usize>,
        prompts: Mutex<Vec<Vec<u32>>>,
    }

    impl ReplayEngine {
        fn new(tok: &ByteTokenizer, scripts: &[&str], max_context: u64) -> Arc<Self> {
            let end = tok.encode_simple(IM_END, true);
            let encoded: Vec<Vec<u32>> = scripts
                .iter()
                .map(|s| {
                    let mut v = tok.encode_simple(s, true);
                    v.extend_from_slice(&end);
                    v
                })
                .collect();
            Arc::new(Self {
                max_context,
                scripts: encoded,
                turns: Mutex::new(0),
                prompts: Mutex::new(Vec::new()),
            })
        }

        fn prompts(&self) -> Vec<Vec<u32>> {
            self.prompts.lock().unwrap().clone()
        }
    }

    impl EngineFacts for ReplayEngine {
        fn max_context(&self) -> u64 {
            self.max_context
        }

        fn generate(
            &self,
            pass: &mut EnginePass<'_>,
            emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
        ) -> Result<(), SoloFailure> {
            // Record the prompt (Python's `Rec.generate` appends `list(ids)`).
            let ids: Vec<u32> = match &mut pass.prompt {
                PassPrompt::Ids(v) => v.to_vec(),
                PassPrompt::Text(pt) => pt.ids(),
            };
            self.prompts.lock().unwrap().push(ids);
            let cap = pass.cap.max(0) as usize;
            let cancel = pass.cancel;
            // Python's turn counter: `scripts[min(turns, len - 1)]`, the last repeating.
            let script: Vec<u32> = {
                let mut turns = self.turns.lock().unwrap();
                let idx = (*turns).min(self.scripts.len().saturating_sub(1));
                *turns += 1;
                self.scripts[idx].clone()
            };
            for &tok in script.iter().take(cap) {
                if cancel.is_set() {
                    return Ok(());
                }
                if emit(SoloYield::Token(PickToken { id: tok as i64, lp: None })) == SoloFlow::Stop {
                    return Ok(());
                }
            }
            Ok(())
        }
    }

    /// Python's `Retry.run_reply`: run one request against a scripted engine and collect its
    /// events, tool calls and done line. Returns the engine's prompts, the answer text, the
    /// tool-call names and the done facts.
    fn run_reply(
        scripts: &[&str],
        max_tokens: i64,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> (Vec<Vec<u32>>, String, Vec<String>, DoneFacts) {
        let tok = ByteTokenizer;
        let prompt_ids = tok.encode_simple("hi", false);
        let engine = ReplayEngine::new(&tok, scripts, 200000);
        let facts: Arc<dyn EngineFacts> = engine.clone();
        let mut svc = ServiceCore::new(facts, tok, Box::new(Qwen::new()), "basalt", None);
        let cancel = Arc::new(WakeEvent::new());
        let tool_list: Vec<Value> = match tools {
            Some(t) => t.to_vec(),
            None => default_tools(),
        };
        let sampling = Map::new();
        let req = RunRequest {
            ids: PassPrompt::Ids(&prompt_ids),
            thinking: false,
            tools: Some(&tool_list),
            max_new: max_tokens,
            sampling: Some(&sampling),
            cancel: &cancel,
            force: None,
            session: None,
            live: None,
            stream_tools,
            pin_session: false,
        };
        let mut evs: Vec<Event> = Vec::new();
        let mut done: Option<DoneFacts> = None;
        let _ = svc.run(req, &mut |item| match item {
            ServiceItem::Event(ev) => {
                evs.push(ev);
                ServiceFlow::Continue
            }
            ServiceItem::Done(d) => {
                done = Some(*d);
                ServiceFlow::Continue
            }
            ServiceItem::Ping => ServiceFlow::Continue,
            ServiceItem::Logprobs(..) => ServiceFlow::Continue,
        });
        let text: String = evs
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.clone())
            .collect();
        let calls: Vec<String> = evs
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.as_ref().map(|c| c.name.clone()))
            .collect();
        (engine.prompts(), text, calls, done.expect("the run emits a done line"))
    }

    #[test]
    fn a_reply_that_ends_in_stray_markup_is_written_again_once() {
        let (prompts, text, calls, done) = run_reply(&[STRAY, CALL], 2000, None, true);
        assert_eq!(prompts.len(), 2, "one retry, no more");
        assert_eq!(calls, vec!["bash".to_string()], "the rewritten call came through");
        assert!(!text.contains("<function="), "the dead markup was held back");
        let reason = done
            .tool_markup_retry
            .as_ref()
            .expect("tool_markup_retry is reported")
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        assert!(reason == "fence" || reason == "unreadable", "reason={reason}");
        let tok = ByteTokenizer;
        let second = tok.decode(&prompts[1]);
        assert!(
            second.contains("Your last reply ended with a tool call that was not run"),
            "the retry read the note: {second}"
        );
    }

    #[test]
    fn the_prose_before_the_dead_markup_goes_out() {
        // The hold keeps everything from the first opener, so the retry gives back the answer's
        // own prose and drops only the block that is no call.
        let reply = format!(
            "first part of the answer.\nthe reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nsecond part of the answer.\n\n{CALL}"
        );
        let (_prompts, text, calls, done) = run_reply(&[&reply, CALL], 2000, None, true);
        assert_eq!(calls, vec!["bash".to_string()], "calls={calls:?}");
        assert!(text.contains("first part of the answer."), "text={text}");
        assert!(text.contains("second part of the answer."), "text={text}");
        let report = done.tool_markup_retry.expect("tool_markup_retry is reported");
        let reason = report.get("reason").and_then(Value::as_str).unwrap_or("");
        assert!(reason == "fence" || reason == "unreadable", "reason={reason}");
        let chars = report.get("chars").and_then(Value::as_u64).unwrap_or(u64::MAX);
        assert!(chars < (CALL.chars().count() + 40) as u64, "chars={chars}");
        assert!(
            text.trim_end().ends_with("second part of the answer."),
            "the dead block is gone: text={text}"
        );
    }

    #[test]
    fn an_ordinary_call_is_untouched() {
        let (prompts, _text, calls, done) = run_reply(&[CALL], 2000, None, true);
        assert_eq!(prompts.len(), 1);
        assert_eq!(calls, vec!["bash".to_string()], "calls={calls:?}");
        assert!(done.tool_markup_retry.is_none(), "no retry was forced");
        assert!(done.unread_tool_markup.is_none(), "nothing ends in dead markup");
    }

    #[test]
    fn a_fenced_example_is_not_retried() {
        let example = format!("the format is:\n```xml\n{CALL}\n```\nDone.");
        let (prompts, text, calls, done) = run_reply(&[&example], 2000, None, true);
        assert_eq!(prompts.len(), 1);
        assert!(calls.is_empty(), "the fenced example is text, not a call: {calls:?}");
        assert!(text.contains("<tool_call>"), "text={text}");
        assert!(done.tool_markup_retry.is_none(), "no retry");
    }

    #[test]
    fn a_call_cut_at_max_tokens_is_no_answer_text() {
        // The token cap ends the reply inside a call: no room to write it again, and its markup
        // is no answer. Mirrors the Python `itertools.product` over (earlier call, streaming).
        let head = "answer text.\n\n";
        let earlier = format!("second call:\n{CALL}\n");
        for earlier_call in [false, true] {
            for stream in [false, true] {
                let reply = if earlier_call {
                    format!("{CALL}\n{earlier}{CALL}")
                } else {
                    format!("{head}{CALL}")
                };
                let (prompts, text, calls, done) =
                    run_reply(&[&reply], reply.chars().count() as i64 - 40, None, stream);
                assert_eq!(done.finish, "length", "earlier_call={earlier_call} stream={stream}");
                assert_eq!(prompts.len(), 1, "no retry: no room");
                assert!(!text.contains("<function="), "text={text}");
                if earlier_call {
                    assert_eq!(
                        calls,
                        vec!["bash".to_string(), "bash".to_string()],
                        "calls={calls:?}"
                    );
                } else {
                    assert!(calls.is_empty(), "calls={calls:?}");
                    assert_eq!(text.trim(), "answer text.", "text={text}");
                }
            }
        }
    }

    #[test]
    fn the_report_names_what_the_retry_could_not_fix() {
        // No room for the note: the reply goes out as it is, and the done line says what it ends in.
        let (prompts, _text, _calls, done) = run_reply(&[STRAY], 300, None, true);
        assert_eq!(prompts.len(), 1);
        let report = done.unread_tool_markup.expect("unread_tool_markup is reported");
        let reason = report.get("reason").and_then(Value::as_str).unwrap_or("");
        assert!(reason == "fence" || reason == "unreadable", "reason={reason}");
    }

    #[test]
    fn req_prompt_len_estimates_without_encoding_text_prompt() {
        struct CountingTok(std::sync::Arc<std::sync::atomic::AtomicUsize>);
        impl crate::prompt::PromptTokenizer for CountingTok {
            fn encode(
                &self,
                text: &str,
                _parse_special: bool,
                _plain: &[(i64, i64)],
                _cuts: &[i64],
            ) -> Vec<u32> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                vec![1; text.len()]
            }
        }
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut pt = PromptText::new(
            Box::new(CountingTok(std::sync::Arc::clone(&calls))),
            "hello world!".to_string(),
            vec![],
            String::new(),
            false,
            vec![],
        );
        let prompt = ReqPrompt::Text(&mut pt);
        assert_eq!(prompt.len(), 3);
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(!pt.tokens_known());
    }

    #[test]
    fn gent_text_prompt_run_never_invokes_server_side_bpe_encode() {
        struct CountingTok(std::sync::Arc<std::sync::atomic::AtomicUsize>);
        impl crate::prompt::PromptTokenizer for CountingTok {
            fn encode(
                &self,
                text: &str,
                _parse_special: bool,
                _plain: &[(i64, i64)],
                _cuts: &[i64],
            ) -> Vec<u32> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                vec![1; text.len()]
            }
        }
        struct GentEngine;
        impl EngineFacts for GentEngine {
            fn max_context(&self) -> u64 {
                4096
            }
            fn generate(
                &self,
                pass: &mut EnginePass<'_>,
                emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
            ) -> Result<(), SoloFailure> {
                if let PassPrompt::Text(pt) = &mut pass.prompt {
                    pt.n = Some(42);
                }
                let _ = emit(SoloYield::Token(PickToken {
                    id: b'!' as i64,
                    lp: None,
                }));
                Ok(())
            }
        }
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut pt = PromptText::new(
            Box::new(CountingTok(std::sync::Arc::clone(&calls))),
            "a long GENT prompt that the engine tokenizes".to_string(),
            vec![],
            String::new(),
            false,
            vec![],
        );
        let tok = ByteTokenizer;
        let mut svc = ServiceCore::new(
            Arc::new(GentEngine),
            tok,
            Box::new(Qwen::new()),
            "test-gent",
            None,
        );
        let cancel = Arc::new(WakeEvent::new());
        let req = RunRequest {
            ids: PassPrompt::Text(&mut pt),
            thinking: false,
            tools: None,
            max_new: 16,
            sampling: None,
            cancel: &cancel,
            force: None,
            session: None,
            live: None,
            stream_tools: false,
            pin_session: false,
        };
        let mut done: Option<DoneFacts> = None;
        svc.run(req, &mut |item| {
            if let ServiceItem::Done(d) = item {
                done = Some(*d);
            }
            ServiceFlow::Continue
        })
        .expect("GENT run succeeds");
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "GENT text prompt run must not eagerly invoke server-side PromptTokenizer::encode"
        );
        assert_eq!(done.expect("done emitted").prompt_tokens, 42);
    }
}
