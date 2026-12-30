mod tests {
    // Mirrors the Python tests named in the module header.
    use super::super::*;
    use serde_json::json;

    /// A complete `<tool_call>` block the parser read as text — not needed here; the done-line tests below
    /// build their own figures. (Kept out: this module has no tool markup.)

    #[test]
    fn constants_match_the_python_module() {
        assert_eq!(REASONING_CLOSE, "\n</think>\n\n");
        assert_eq!(REASONING_WRAP_UP, "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n");
        assert_eq!(GREEDY_DROPS, ["presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n"]);
        assert_eq!(ANSWER_ROOM_MIN_CAP, 32);
        assert_eq!(ANSWER_RESERVE_MIN, 512);
        assert_eq!(WRAP_SOFT_MAX, 32);
        assert_eq!(QUOTE_CONTINUE_MAX, 8);
        assert_eq!(RATE_SAMPLES, 1024);
        assert_eq!(LOG_FIRST_LINES, 300);
        assert_eq!(LOG_MAX_LINES, 500);
        assert_eq!(REQUESTS_SHOWN, 12);
        assert_eq!(BEST_MIN_OUT, 256);
        assert_eq!(BEST_MIN_READ, 4096);
        assert_eq!(MIN_RATE_TOKENS, 16);
        assert_eq!(MIN_PP_RATE_TOKENS, 512);
        assert!(KV_GROW_ERR.starts_with("the KV pool had no room for this conversation"));
        assert_eq!(effort_text("low").unwrap(), "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.");
        assert_eq!(effort_text("medium").unwrap(), "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary elaboration.");
        assert_eq!(effort_text("high"), None);
    }

    #[test]
    fn slot_tag_names_the_slot() {
        assert_eq!(slot_tag(None), "s?");
        assert_eq!(slot_tag(Some(0)), "s1");
        assert_eq!(slot_tag(Some(1)), "s2");
    }

    #[test]
    fn refuse_images_carries_the_reason() {
        // Python's `_refuse_images`: the log line is the side effect; the `Err` is the ValueError.
        let err: Result<Value, String> = refuse_images("the prompt and its images do not match");
        assert_eq!(err.unwrap_err(), "the prompt and its images do not match");
    }

    #[test]
    fn outcome_carries_the_status_reason_and_fields() {
        let mut fields = Map::new();
        fields.insert("ram_free_mib".into(), Value::from(100));
        let outcome = Outcome::new("no ram", Some("the GPU state does not fit"), fields);
        assert_eq!(outcome, "no ram");
        assert_eq!(outcome.status, "no ram");
        assert_eq!(outcome.reason.as_deref(), Some("the GPU state does not fit"));
        assert_eq!(outcome.fields["ram_free_mib"], Value::from(100));
        assert_eq!(Outcome::new("busy", None, Map::new()).reason, None);
    }

    #[test]
    fn the_ram_refusal_names_the_numbers() {
        // test_parking.py::test_a_floor_refusal_names_the_floor + test_sleep.py's assertions.
        let refusal = RamShort::new(100, 3000, 3072, true);
        assert_eq!(
            refusal.to_string(),
            "RAM: 100 MiB free, 3000 MiB of GPU state to hold and the 3072 MiB floor to keep"
        );
        assert!(refusal.to_string().contains("MiB floor"));
        assert_eq!(refusal.fields()["ram_free_mib"], Value::from(100));
        assert_eq!(refusal.fields()["state_mib"], Value::from(3000));
        assert_eq!(refusal.fields()["keep_mib"], Value::from(3072));
        let plain = RamShort::new(100, 3000, 2048, false);
        assert_eq!(
            plain.to_string(),
            "RAM: 100 MiB free, 3000 MiB of GPU state to hold and 2048 MiB to keep"
        );
    }

    #[test]
    fn prompt_tokens_seen_counts_a_cancelled_read() {
        // test_load_progress.py::test_prompt_tokens_seen
        let mut last = RunStats::default();
        last.finish = Some("cancel".into());
        last.reused = Some(1000);
        last.prompt_read = Some(2000);
        assert_eq!(prompt_tokens_seen(98179, &last), 3000);

        last.finish = Some("stop".into());
        assert_eq!(prompt_tokens_seen(98179, &last), 98179); // read in full: all of it

        let older = RunStats { finish: Some("cancel".into()), reused: Some(0), ..Default::default() };
        assert_eq!(prompt_tokens_seen(98179, &older), 98179); // an older engine

        assert_eq!(prompt_tokens_seen(98179, &RunStats::default()), 98179); // no DONE at all
        assert_eq!(prompt_tokens_seen(10, &last_with_read(50, 1000)), 10); // never past the prompt
    }

    fn last_with_read(prompt_read: i64, reused: i64) -> RunStats {
        RunStats { finish: Some("cancel".into()), prompt_read: Some(prompt_read), reused: Some(reused), ..Default::default() }
    }

    #[test]
    fn spill_of_takes_the_expert_words_and_leaves_them_out() {
        // test_engine_events.py::test_spill_in_metrics
        let mut info = json!({"expert_slots": 9, "spill_experts": 320, "spill_total": 15360, "spill_bytes": 2751463424_i64})
            .as_object()
            .unwrap()
            .clone();
        let spill = spill_of(&mut info).unwrap();
        assert_eq!(spill["experts"], json!(320));
        assert_eq!(spill["total"], json!(15360));
        assert_eq!(spill["bytes"], json!(2751463424_i64));
        assert_eq!(info, json!({"expert_slots": 9}).as_object().unwrap().clone()); // the raw words leave the engine block

        let mut none = json!({"spill_experts": 0, "spill_total": 15360, "spill_bytes": 0})
            .as_object()
            .unwrap()
            .clone();
        assert!(spill_of(&mut none).is_none());

        let empty = Map::new();
        assert!(spill_of(&mut empty.clone()).is_none()); // an engine that reports no spill
    }

    #[test]
    fn done_line_leaves_the_fields_out_without_a_tally() {
        // test_done_line_tallies.py
        let line = done_line(Some(0), 10, 5, "stop", false, None, None, 0.0, None, None, None, None);
        assert!(line.starts_with("[server] s1 done  "));
        assert!(!line.contains("hit="));
        assert!(!line.contains("pcie="));

        let line = done_line(Some(1), 10, 5, "stop", false, None, None, 0.0, None, Some(0.5), Some(0.25), None);
        assert!(line.contains("hit=50.0%  pcie=25.0%"));
        assert!(line.starts_with("[server] s2 done  "));

        let line = done_line(Some(0), 10, 5, "stop", false, None, None, 0.0, None, Some(0.9), None, None);
        assert!(line.contains("hit=90.0%"));
        assert!(!line.contains("pcie="));

        let line = done_line(Some(0), 10, 5, "stop", false, None, None, 0.0, None, None, Some(0.25), None);
        assert!(line.contains("pcie=25.0%"));
        assert!(!line.contains("hit="));

        let line = done_line(Some(0), 10, 5, "stop", false, None, None, 0.0, None, None, None, Some(0.1));
        assert!(line.contains("ssd=10.0%"));
        assert!(!line.contains("hit="));
    }

    #[test]
    fn the_done_line_formats_every_figure() {
        // test_live_usage.py::test_done_line_formats
        let mut last = RunStats::default();
        last.prompt_ms = Some(1200.0);
        last.decode_ms = Some(8560.0);
        last.generated = Some(412);
        last.reused = Some(3700);
        last.drafts_offered = Some(100);
        last.drafts_accepted = Some(65);
        let tm = request_timings(3838, 412, &last, 0, 0).unwrap();
        // 138 newly read tokens: the time, no rate; drafts give acc and dl
        assert_eq!(
            done_line(Some(0), 3838, 412, "stop", false, Some(&tm), Some(1.3), 40.0, Some(2.9), Some(0.897), Some(0.393), None),
            "[server] s1 done  pp=3838/3700c 1.2s  tg=412 48.1t/s acc=65% dl=2.9  ttft=1.3s  end=stop  hit=89.7%  pcie=39.3%"
        );

        // 512 or more newly read tokens: the read rate, and no cache
        let mut last = RunStats::default();
        last.prompt_ms = Some(4000.0);
        last.decode_ms = Some(500.0);
        last.generated = Some(5);
        let tm = request_timings(2000, 5, &last, 0, 0).unwrap();
        assert_eq!(
            done_line(Some(2), 2000, 5, "length", false, Some(&tm), Some(4.1), 9.0, None, None, None, None),
            "[server] s3 done  pp=2000/0c 4.0s 500t/s  tg=5 10.0t/s  ttft=4.1s  end=length"
        );

        let mut last = RunStats::default();
        last.prompt_ms = Some(1000.0);
        last.decode_ms = Some(500.0);
        last.generated = Some(5);
        let tm = request_timings(512, 5, &last, 0, 0).unwrap();
        assert!(done_line(Some(0), 512, 5, "stop", false, Some(&tm), Some(1.0), 9.0, None, None, None, None).contains(" 1.0s 512t/s"));

        let mut last = RunStats::default();
        last.prompt_ms = Some(1000.0);
        last.decode_ms = Some(500.0);
        last.generated = Some(5);
        let tm = request_timings(511, 5, &last, 0, 0).unwrap();
        assert!(done_line(Some(0), 511, 5, "stop", false, Some(&tm), Some(1.0), 9.0, None, None, None, None).contains("pp=511/0c 1.0s  "));

        // no drafting: no acc, no dl; a cancel
        let mut last = RunStats::default();
        last.prompt_ms = Some(30.0);
        last.decode_ms = Some(200.0);
        last.generated = Some(10);
        last.reused = Some(3838);
        let tm = request_timings(3839, 10, &last, 0, 0).unwrap();
        assert_eq!(
            done_line(Some(0), 3839, 10, "cancel", true, Some(&tm), Some(0.2), 50.0, Some(3.0), None, None, None),
            "[server] s1 done  pp=3839/3838c 0.0s  tg=10 50.0t/s  ttft=0.2s  end=cancelled"
        );

        // no engine clock: the wall rate from 16 tokens, no prompt timing
        assert_eq!(
            done_line(Some(0), 100, 0, "stop", false, None, None, 0.0, None, None, None, None),
            "[server] s1 done  pp=100/0c  tg=0  end=stop"
        );
        assert_eq!(
            done_line(None, 100, 7, "error", false, None, Some(0.5), 21.0, None, None, None, None),
            "[server] s? done  pp=100/0c  tg=7  ttft=0.5s  end=error"
        );
        assert!(done_line(Some(0), 100, 20, "stop", false, None, Some(0.5), 21.0, None, None, None, None).contains("tg=20 21.0t/s"));
    }

    #[test]
    fn the_read_figures_come_from_the_runs_that_reported_them() {
        // test_net_read_ms.py::OneDone
        let mut state = crate::engine_stats::RunState::default();
        state.parse_done("DONE 4 20 40.0 30.0 stop 0 0 0 0 0 0 0 0.0 20 0 2 12.5", None, None);
        let t = request_timings(20, 4, &state.last, 0, 0).unwrap();
        assert_eq!(t.read_ms, Some(12.5));
        assert_eq!(t.read_per_second, Some(1600.0)); // 20 newly read tokens over 12.5 ms
        // the figures an existing consumer reads are as they were
        assert_eq!(t.prompt_ms, 40.0);
        assert_eq!(t.prompt_per_second, Some(500.0)); // 20 / 0.040 s

        state.parse_done("DONE 4 20 40.0 30.0 stop 0 0 12 0 0 0 0 0.0 8 0 2 10.0", None, None);
        let t = request_timings(20, 4, &state.last, 0, 0).unwrap();
        assert_eq!(t.cache_n, 12);
        assert_eq!(t.prompt_n, 8);
        assert_eq!(t.read_per_second, Some(800.0)); // the 8 read tokens, not the 20

        // test_net_read_ms.py::YieldedResumed — the merged request figures (the engine-side carry is
        // engine_stats' own; here the merged `last` is what request_timings reads).
        let mut last = RunStats::default();
        last.prompt_ms = Some(420.0);
        last.reused = Some(100);
        last.prompt_read = Some(350);
        last.read_ms = Some(330.0);
        last.read_n = Some(750);
        let t = request_timings(800, 3, &last, 0, 0).unwrap();
        assert_eq!(t.read_ms, Some(330.0));
        assert_eq!(t.prompt_n, 700);
        assert_eq!(t.read_per_second, Some(py_round(750.0 / 0.330, 1)));
    }

    #[test]
    fn windows_and_drafts_join_the_timings_only_when_reported() {
        let mut last = RunStats::default();
        last.prompt_ms = Some(100.0);
        last.decode_ms = Some(10.0);
        last.generated = Some(2);
        last.drafts_offered = Some(4);
        last.drafts_accepted = Some(1);
        let t = request_timings(10, 2, &last, 3, 6).unwrap();
        assert_eq!(t.decode_windows, Some((3, 6)));
        assert_eq!(t.draft_n, Some(4));
        assert_eq!(t.draft_n_accepted, Some(1));

        let t = request_timings(10, 2, &last, 0, 0).unwrap();
        assert_eq!(t.decode_windows, None);
    }

    #[test]
    fn the_effective_cap_follows_the_live_or_the_recorded_figures() {
        // test_resume_effective_cap.py's handoff computation, with the engine's pieces handed in directly.
        let pp = ProgressState { cap: Some(482), prompt: Some(7702), ..Default::default() };
        // Live: the progress state's cap is the pass's cap; the room is what is left of the cap.
        assert_eq!(pass_effective(None, &pp, 8192, 482, 482, 326, 326, true, false, true), (482, 156, false));

        // Recorded: the last run's effective cap wins over the progress state's.
        let fresh = RunStats { effective_cap: Some(200), effective_prompt: Some(100), ..Default::default() };
        let pp2 = ProgressState { cap: Some(482), ..Default::default() };
        let (pass_cap, room, hit) = pass_effective(Some(&fresh), &pp2, 0, 482, 482, 0, 0, false, false, false);
        assert_eq!((pass_cap, room, hit), (200, 200, false));

        // rest_of_ctx: the context's room past the slack and the effective prompt.
        let (pass_cap, room, _) = pass_effective(Some(&fresh), &pp2, 200, 482, 482, 0, 0, true, false, false);
        assert_eq!((pass_cap, room), (200, 92)); // 200 - 8 - 100 - 0

        // A drained pass whose last run ended on the cap has hit it.
        let drained = RunStats { finish: Some("length".into()), ..Default::default() };
        let (_, _, hit) = pass_effective(Some(&drained), &ProgressState::default(), 0, 482, 100, 50, 50, false, true, false);
        assert!(hit);

        // The room never goes negative.
        let (_, room, hit) = pass_effective(None, &ProgressState::default(), 0, 100, 40, 90, 90, false, false, false);
        assert_eq!((room, hit), (0, true));
    }

    #[test]
    fn the_reasoning_budget_reads_every_field_and_rejects_the_rest() {
        let req = json!({"reasoning_budget_tokens": 100, "thinking_budget_tokens": 200});
        assert_eq!(reasoning_budget(&req, 0, true).unwrap(), Some(100));

        let req = json!({"reasoning_budget_tokens": null, "thinking_budget_tokens": 7});
        assert_eq!(reasoning_budget(&req, 0, true).unwrap(), Some(7)); // a null field falls through

        let req = json!({"thinking": {"budget_tokens": 50}});
        assert_eq!(reasoning_budget(&req, 0, false).unwrap(), Some(50)); // Anthropic's

        assert_eq!(reasoning_budget(&json!({}), 300, true).unwrap(), Some(300)); // the default
        assert_eq!(reasoning_budget(&json!({}), 300, false).unwrap(), None);

        assert_eq!(reasoning_budget(&json!({"reasoning_budget_tokens": 0}), 0, true).unwrap(), None);
        assert_eq!(reasoning_budget(&json!({"reasoning_budget": -1}), 0, true).unwrap(), None); // llama.cpp's no-cap

        assert_eq!(reasoning_budget(&json!({"reasoning_budget_tokens": 64.0}), 0, true).unwrap(), Some(64)); // a whole float

        assert!(reasoning_budget(&json!({"reasoning_budget_tokens": 3.5}), 0, true).is_err());
        assert!(reasoning_budget(&json!({"reasoning_budget_tokens": "abc"}), 0, true).is_err());
        assert!(reasoning_budget(&json!({"reasoning_budget_tokens": true}), 0, true).is_err());
        let err = reasoning_budget(&json!({"reasoning_budget_tokens": "abc"}), 0, true).unwrap_err();
        assert_eq!(err, "reasoning_budget_tokens: expected a whole number (0 = none), not 'abc'");
    }

    #[test]
    fn the_defaults_fill_what_the_request_leaves_out() {
        let defaults: Map<String, Value> = json!({"temperature": 0.7, "top_p": 0.9, "presence_penalty": 0.1})
            .as_object()
            .unwrap()
            .clone();

        // A greedy request (temperature 0) takes no default penalty.
        let out = with_defaults(Some(&json!({"temperature": 0})), &defaults);
        assert_eq!(out, json!({"temperature": 0, "top_p": 0.9}));

        // None values in the request are ignored; the request's fields win, the rest of the defaults stay
        // (the penalty is only dropped for a greedy request).
        let out = with_defaults(Some(&json!({"temperature": 0.5, "top_p": null})), &defaults);
        assert_eq!(out, json!({"temperature": 0.5, "top_p": 0.9, "presence_penalty": 0.1}));

        // No defaults: the request as it is.
        assert_eq!(with_defaults(Some(&json!({"a": 1})), &Map::new()), json!({"a": 1}));

        // No request: the defaults alone (Python answers None; this answers Null).
        assert_eq!(with_defaults(None, &defaults), json!({"temperature": 0.7, "top_p": 0.9, "presence_penalty": 0.1}));
        assert_eq!(with_defaults(None, &Map::new()), Value::Null);
    }

    #[test]
    fn the_answer_reserve_splits_the_cap() {
        assert_eq!(answer_reserve(&AnswerRoom::Auto, 10), 0); // too small to split
        assert_eq!(answer_reserve(&AnswerRoom::Auto, 100), 50); // min(max(512, 25), 50)
        assert_eq!(answer_reserve(&AnswerRoom::Auto, 400), 200); // min(max(512, 100), 200)
        assert_eq!(answer_reserve(&AnswerRoom::Auto, 4000), 1000); // min(max(512, 1000), 2000)
        assert_eq!(answer_reserve(&AnswerRoom::Tokens(300), 1000), 300);
        assert_eq!(answer_reserve(&AnswerRoom::Tokens(2000), 1000), 999); // thinking keeps one token
        assert_eq!(answer_reserve(&AnswerRoom::Tokens(0), 1000), 0);
    }

    #[test]
    fn the_answer_budget_leaves_room_for_the_answer() {
        let room = AnswerRoom::Auto;
        let reserve = answer_reserve(&room, 4000); // 1000
        assert_eq!(reserve, 1000);

        // No reserve: the budget stands.
        assert_eq!(answer_budget(&json!({}), 100, Some(50), 0, false, 0, &room.label()).unwrap(), Some(50));

        // An explicit non-positive budget opts out.
        let req = json!({"reasoning_budget_tokens": 0});
        assert_eq!(answer_budget(&req, 4000, Some(3000), reserve, false, 0, &room.label()).unwrap(), Some(3000));

        // Without an explicit budget the room caps it.
        let req = json!({});
        assert_eq!(answer_budget(&req, 4000, Some(3500), reserve, false, 0, &room.label()).unwrap(), Some(3000));
        assert_eq!(answer_budget(&req, 4000, None, reserve, false, 0, &room.label()).unwrap(), Some(3000));

        // A smaller budget stands.
        assert_eq!(answer_budget(&req, 4000, Some(100), reserve, false, 0, &room.label()).unwrap(), Some(100));

        // The wrap-up comes out of the thinking's share when it fits.
        assert_eq!(answer_budget(&req, 4000, None, reserve, true, 100, &room.label()).unwrap(), Some(2900));
    }
}

mod service_core_state_tests {
    use super::super::*;
    use serde_json::json;

    // A scripted engine double. Python's MockEngine carries no `alive`, so `loaded()` is true for it;
    // the router tests' SwapEngine does, and this models both.
    struct FakeEngine {
        max_context: u64,
        alive: Option<bool>,
        model_path: Option<String>,
        /// Python's `engine.starting`: a restart is under way, so the engine has no context size yet.
        starting: bool,
        /// Python's `engine.takes_text`: the engine tokenizes a text prompt itself (INFO text_prompt).
        takes_text: bool,
    }
    impl EngineFacts for FakeEngine {
        fn max_context(&self) -> u64 {
            self.max_context
        }
        fn alive(&self) -> Option<bool> {
            self.alive
        }
        fn model_path(&self) -> Option<String> {
            self.model_path.clone()
        }
        fn starting(&self) -> bool {
            self.starting
        }
        fn takes_text(&self) -> bool {
            self.takes_text
        }
    }

    // Python's test_thinking_literals TagTokenizer: the byte tokenizer with the thinking and call markers
    // as control tokens, as Qwen's tokenizer has them.
    #[derive(Clone, Copy)]
    struct TagTokenizer;
    const TAG_SPECIALS: [&str; 11] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    impl CoreTokenizer for TagTokenizer {
        fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], _cuts: &[usize]) -> Vec<u32> {
            crate::text::byte_encode(text, parse_special, plain, &TAG_SPECIALS)
        }
    }
    impl ControlSource for TagTokenizer {
        fn control_literals(&self) -> Vec<String> {
            TAG_SPECIALS.iter().map(|s| s.to_string()).collect()
        }
    }
    impl DetokSource for TagTokenizer {
        const HAS_TOKEN_BYTES: bool = false;
        fn decode_all(&self, ids: &[u32]) -> String {
            let mut raw: Vec<u8> = Vec::new();
            for &t in ids {
                if t >= 256 {
                    if let Some(s) = TAG_SPECIALS.get((t - 256) as usize) {
                        raw.extend_from_slice(s.as_bytes());
                    }
                } else {
                    raw.push(t as u8);
                }
            }
            String::from_utf8_lossy(&raw).into_owned()
        }
    }

    fn qwen() -> Box<dyn Dialect + Send + Sync> {
        Box::new(crate::qwen::Qwen::new())
    }
    fn qwen4() -> Box<dyn Dialect + Send + Sync> {
        Box::new(crate::qwen4::Qwen4::new())
    }
    fn engine() -> Arc<dyn EngineFacts> {
        Arc::new(FakeEngine {
            max_context: 4096,
            alive: None,
            model_path: None,
            starting: false,
            takes_text: false,
        })
    }

    fn core() -> ServiceCore<ByteTokenizer> {
        ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None)
    }

    #[test]
    fn share_model_state_shares_the_status_lock_and_the_pool_gpus() {
        // Python's `Service.share_model_state` (serve/service.py:40-49): each side records its
        // own GPU as the pool's, and the replica takes the primary's status lock.
        let mut primary = core();
        let mut replica = core();
        primary.gpu_index = 3;
        replica.gpu_index = 7;
        assert_eq!(primary.pool_gpu, None);
        assert_eq!(replica.pool_gpu, None);
        replica.share_model_state(&mut primary);
        assert_eq!(replica.pool_gpu, Some(7));
        assert_eq!(primary.pool_gpu, Some(3));
        assert!(
            std::sync::Arc::ptr_eq(&replica.status_lock, &primary.status_lock),
            "the replica shares the primary's status lock"
        );
    }

    fn jmap(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    // ─── ServicePrompt: continued_reply ──────────────────────────────────────

    #[test]
    fn continued_reply_lifts_a_begun_assistant_reply() {
        let user = json!({"role": "user", "content": "hi"});
        let assistant = json!({"role": "assistant", "content": "三匹の猫が"});
        let (messages, lead) = continued_reply(&[user.clone(), assistant], false);
        assert_eq!(messages, vec![user]);
        assert_eq!(lead, "三匹の猫が");
    }

    #[test]
    fn continued_reply_joins_a_segmented_assistant_reply() {
        let user = json!({"role": "user", "content": "hi"});
        let segmented = json!({"role": "assistant",
            "content": [{"type": "text", "text": "三匹"}, {"type": "output_text", "text": "の猫"}]});
        let (messages, lead) = continued_reply(&[user, segmented], false);
        assert_eq!(messages.len(), 1);
        assert_eq!(lead, "三匹の猫");
    }

    #[test]
    fn continued_reply_leaves_calls_thinking_and_non_text_alone() {
        let user = json!({"role": "user", "content": "hi"});
        // thinking on: left alone
        let assistant = json!({"role": "assistant", "content": "begun"});
        let (messages, lead) = continued_reply(&[user.clone(), assistant], true);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // tool calls: not a begun reply
        let with_calls = json!({"role": "assistant", "content": "",
            "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]});
        let (messages, lead) = continued_reply(&[user.clone(), with_calls], false);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // a non-assistant last message: left alone
        let (messages, lead) = continued_reply(&[user.clone(), user.clone()], false);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // a non-text part: left alone
        let with_image = json!({"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "x"}}]});
        let (messages, lead) = continued_reply(&[user.clone(), with_image], false);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // content that is not a string: left alone
        let numeric = json!({"role": "assistant", "content": 42});
        let (messages, lead) = continued_reply(&[user, numeric], false);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // an empty conversation: left alone
        let (messages, lead) = continued_reply(&[], false);
        assert!(messages.is_empty());
        assert_eq!(lead, "");
    }

    // ─── ServicePrompt: the template-kwargs decision methods ────────────────

    #[test]
    fn thinking_on_follows_the_thinking_switch() {
        let core = core();
        assert!(core.thinking_on(&jmap(json!({})), false)); // no switch: thinking on
        assert!(core.thinking_on(&jmap(json!({"enable_thinking": true})), false));
        assert!(core.thinking_on(&jmap(json!({"enable_thinking": 0})), false)); // 0 is not the False literal
        assert!(!core.thinking_on(&jmap(json!({"enable_thinking": false})), true)); // off + a forced call
        assert!(!core.thinking_on(&jmap(json!({"enable_thinking": false})), false)); // Qwen has no none level
    }

    #[test]
    fn minimal_off_renames_minimal_to_thinking_off() {
        let core = core();
        let out = core.minimal_off(&jmap(json!({"reasoning_effort": "minimal"})));
        assert_eq!(out.get("enable_thinking"), Some(&json!(false)));
        assert!(!out.contains_key("reasoning_effort"));
        // another effort is left alone
        let keep = core.minimal_off(&jmap(json!({"reasoning_effort": "low"})));
        assert_eq!(keep.get("reasoning_effort"), Some(&json!("low")));
        assert!(!keep.contains_key("enable_thinking"));
    }

    #[test]
    fn thinking_kwargs_injects_the_server_default_effort() {
        let mut core = core();
        // no server default: nothing injected
        assert_eq!(core.thinking_kwargs(&jmap(json!({}))).unwrap(), jmap(json!({})));
        // a server default is injected when the request names no effort and no switch
        core.reasoning_effort = Some("low".to_string());
        assert_eq!(
            core.thinking_kwargs(&jmap(json!({}))).unwrap(),
            jmap(json!({"reasoning_effort": "low"}))
        );
        // a request naming an effort is left alone
        assert_eq!(
            core.thinking_kwargs(&jmap(json!({"reasoning_effort": "high"}))).unwrap(),
            jmap(json!({"reasoning_effort": "high"}))
        );
        // a request with a thinking switch is left alone
        assert_eq!(
            core.thinking_kwargs(&jmap(json!({"enable_thinking": false}))).unwrap(),
            jmap(json!({"enable_thinking": false}))
        );
    }

    #[test]
    fn template_args_renders_the_dialects_effort_level() {
        let core = core();
        // Qwen maps high to xhigh; low passes through
        assert_eq!(
            core.template_args(&jmap(json!({"reasoning_effort": "high"}))).unwrap(),
            jmap(json!({"reasoning_effort": "xhigh"}))
        );
        assert_eq!(
            core.template_args(&jmap(json!({"reasoning_effort": "low"}))).unwrap(),
            jmap(json!({"reasoning_effort": "low"}))
        );
        // minimal is thinking off for a template without that level
        assert_eq!(
            core.template_args(&jmap(json!({"reasoning_effort": "minimal"}))).unwrap(),
            jmap(json!({"enable_thinking": false}))
        );
        // no effort: passed through
        assert_eq!(core.template_args(&jmap(json!({}))).unwrap(), jmap(json!({})));
    }

    // ─── ServicePrompt: the render pipeline + effort tiers ──────────────────

    fn qwen_templated() -> ServiceCore<ByteTokenizer> {
        let template =
            ChatTemplate::new(include_str!("../../serve/chat_template.jinja")).expect("the qwen template compiles");
        ServiceCore::new(engine(), ByteTokenizer, qwen(), "qwen", None).with_template(template, false)
    }

    // Python's test_reasoning_effort.rendered: the prompt a request naming `spelling` renders.
    fn rendered_prompt(core: &mut ServiceCore<ByteTokenizer>, spelling: Option<&str>) -> String {
        let base = match spelling {
            Some(spelling) => effort_kwargs_to_map(&json!(spelling)).unwrap(),
            None => Map::new(),
        };
        let kwargs = core.thinking_kwargs(&base).unwrap();
        core.render_text(&[json!({"role": "user", "content": "hi"})], None, &kwargs).unwrap().0
    }

    // ─── ServicePrompt.encode_prompt + _splice_videos ────────────────────────

    #[test]
    fn encode_prompt_encodes_the_rendered_prompt() {
        let mut core = qwen_templated();
        let messages = [json!({"role": "user", "content": "hi"})];
        let kwargs = jmap(json!({}));
        let ids = core.encode_prompt(&messages, None, &kwargs, None, None).expect("the prompt encodes");
        // The ids are exactly the rendered prompt's: render_text, then encode the same spans.
        let rendered = core.thinking_kwargs(&kwargs).unwrap();
        let (prompt, plain, cuts) = core.render_text(&messages, None, &rendered).unwrap();
        let expected = CoreTokenizer::encode(&core.tok, &prompt, true, &plain, &cuts);
        assert_eq!(ids, expected);
        assert!(!ids.is_empty(), "a rendered prompt is never empty");
    }

    #[test]
    fn the_forced_opening_is_appended_only_with_thinking_off() {
        let mut core = qwen_templated();
        let messages = [json!({"role": "user", "content": "hi"})];
        let off = jmap(json!({"enable_thinking": false}));
        let on = jmap(json!({"enable_thinking": true}));
        let off_plain = core.encode_prompt(&messages, None, &off, None, None).unwrap();
        let off_forced = core.encode_prompt(&messages, None, &off, None, Some("<call>")).unwrap();
        let on_plain = core.encode_prompt(&messages, None, &on, None, None).unwrap();
        let on_forced = core.encode_prompt(&messages, None, &on, None, Some("<call>")).unwrap();
        // Thinking off: the forced opening extends the prompt. Thinking on: it is not appended.
        assert!(
            off_forced.len() > off_plain.len(),
            "the forced opening extends the prompt with thinking off"
        );
        assert_eq!(on_forced, on_plain, "the forced opening is not appended with thinking on");
    }

    #[test]
    fn splice_videos_replaces_the_marker_and_moves_the_spans() {
        let prompt = "hello<VID>world";
        let marker = "<VID>"; // character indices 5..=9
        let video = "abcdefg"; // 7 characters, 2 longer than the marker
        let (out, plain, cuts) =
            splice_videos(marker, prompt, &[(10, 15)], &[12], &[video.to_string()]).unwrap();
        assert_eq!(out, "helloabcdefgworld");
        let growth = video.chars().count() - marker.chars().count();
        assert_eq!(plain, vec![(10 + growth, 15 + growth)]);
        assert_eq!(cuts, vec![12 + growth]);
    }

    #[test]
    fn splice_videos_refuses_a_marker_count_that_does_not_match() {
        let err = splice_videos("<VID>", "<VID> and <VID>", &[], &[], &[String::from("v")]).unwrap_err();
        assert_eq!(err, "the prompt and its videos do not match");
    }

    #[test]
    fn a_marker_inside_a_plain_range_is_message_text_not_a_video() {
        // The only marker sits inside the plain span, so it is not a video's; with one video supplied and
        // no counted marker, the counts do not match and it is refused.
        let err = splice_videos("<VID>", "a<VID>b", &[(1, 5)], &[], &[String::from("v")]).unwrap_err();
        assert_eq!(err, "the prompt and its videos do not match");
    }

    #[test]
    fn apply_template_renders_the_chat_prompt() {
        let mut core = qwen_templated();
        let req = json!({"messages": [{"role": "user", "content": "hi"}]});
        let prompt = core.apply_template(&req).expect("the request renders");
        assert!(!prompt.is_empty(), "the rendered prompt is not empty");
        // The same as rendering the messages directly: no tools, no response_format (qwen's format_kwargs is empty).
        let (messages, _tools, kw) = core.dialect.openai_to_messages(&req).unwrap();
        let kw_map: Map<String, Value> = kw.as_object().cloned().unwrap_or_default();
        let kwargs = core.thinking_kwargs(&kw_map).unwrap();
        let expected = core.render_text(&messages, None, &kwargs).unwrap().0;
        assert_eq!(prompt, expected);
    }

    #[test]
    fn apply_template_refuses_a_tool_choice_the_request_cannot_honour() {
        let mut core = qwen_templated();
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"});
        let err = core.apply_template(&req).unwrap_err();
        assert!(err.contains("required needs at least one tool"), "got: {err}");
    }

    #[test]
    fn apply_template_refuses_a_bad_response_format() {
        let mut core = qwen_templated();
        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "bogus"},
        });
        let err = core.apply_template(&req).unwrap_err();
        assert!(err.contains("response_format.type"), "got: {err}");
    }

    // ─── RawRoutes._count_tokens (the text half) ────────────────────────────

    #[test]
    fn count_tokens_counts_a_text_prompt() {
        let mut core = qwen_templated();
        let count = core
            .count_tokens(&json!({"messages": [{"role": "user", "content": "hello there"}]}))
            .expect("a text request counts");
        assert!(count > 0, "the rendered prompt encodes to at least one token");
        // More text means more tokens: the byte tokenizer encodes every character.
        let longer = core
            .count_tokens(&json!({"messages": [{"role": "user", "content": "hello there friend"}]}))
            .expect("a text request counts");
        assert!(longer > count, "more text encodes to more tokens");
    }

    #[test]
    fn count_tokens_refuses_a_request_carrying_media() {
        // With a vision engine attached the image gate passes and the encode runs: the image is read
        // (its data: URL decodes to a PNG), but this build's encoder seam is the "no sidecar running"
        // shape — an empty answer — so the count is refused with the encoder's own reason rather than
        // silently undercounted.
        let mut core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let req = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
                ]
            }]
        });
        let err = core.count_tokens(&req).unwrap_err();
        assert!(
            err.contains("the vision encoder stopped"),
            "the refusal names the stopped encoder: {err}"
        );
    }

    #[test]
    fn count_tokens_counts_a_media_request() {
        // With an encoder that answers, a media request is encoded and counted: the image's pad
        // expands to the encoder's row count, so the count exceeds the same prompt's text-only tokens.
        // The encoder answers `OK 7 2 2 5` — an image of 7 rows, as the orchestration tests' sidecar does.
        let mut vision = Vision::new(false);
        vision.load_image = Arc::new(|src, _allowed| Ok(src.as_bytes().to_vec()));
        vision.normalize = Box::new(|raw| Ok(raw.to_vec()));
        vision.enc = Box::new(|_img, out| {
            std::fs::write(out, b"sve").unwrap();
            Ok("OK 7 2 2 5".to_string())
        });
        let mut core = qwen_templated().with_vision(Arc::new(Mutex::new(vision)));
        let with_image = core
            .count_tokens(&json!({"messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
                ]
            }]}))
            .expect("a media request with a working encoder counts");
        let without = core
            .count_tokens(&json!({"messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "look"}]
            }]}))
            .expect("a text request counts");
        assert!(
            with_image > without,
            "the encoded image adds tokens: {with_image} vs {without}"
        );
    }

    #[test]
    fn count_tokens_refuses_media_without_a_vision_engine() {
        // A server started `--vision off` carries no vision engine, so the image gate refuses the
        // request before rendering, with the --vision reason (Python's `_check_images`).
        let mut core = qwen_templated();
        let req = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
                ]
            }]
        });
        let err = core.count_tokens(&req).unwrap_err();
        assert!(
            err.contains("started without image input (--vision)"),
            "the refusal names the missing vision engine: {err}"
        );
    }

    #[test]
    fn count_tokens_refuses_a_tool_choice_the_request_cannot_honour() {
        let mut core = qwen_templated();
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"});
        let err = core.count_tokens(&req).unwrap_err();
        assert!(err.contains("required needs at least one tool"), "got: {err}");
    }

    // ─── ServicePrompt._expand_images ────────────────────────────

    #[test]
    fn expand_images_expands_a_pad_after_its_start() {
        let core = qwen_templated();
        // <|vision_start|> is 259 and <|image_pad|> is 260 for the byte tokenizer.
        let ids = vec![259u32, 260, 999];
        let out = core.expand_images(&ids, &[3]).expect("the pad matches its image");
        // The pad after the start becomes a run of three pads (the qwen image_ids default).
        assert_eq!(out, vec![259, 260, 260, 260, 999]);
    }

    #[test]
    fn expand_images_expands_each_image_in_order() {
        let core = qwen_templated();
        let ids = vec![259u32, 260, 259, 260];
        let out = core.expand_images(&ids, &[1, 2]).expect("each pad matches an image");
        assert_eq!(out, vec![259, 260, 259, 260, 260]);
    }

    #[test]
    fn expand_images_refuses_more_markers_than_images() {
        let core = qwen_templated();
        let ids = vec![259u32, 260, 259, 260];
        let err = core.expand_images(&ids, &[1]).unwrap_err();
        assert!(err.contains("the prompt and its images do not match"), "{err}");
    }

    #[test]
    fn expand_images_refuses_fewer_markers_than_images() {
        let core = qwen_templated();
        let ids = vec![259u32, 260];
        let err = core.expand_images(&ids, &[1, 2]).unwrap_err();
        assert!(err.contains("the prompt and its images do not match"), "{err}");
    }

    #[test]
    fn expand_images_keeps_a_pad_that_is_message_text() {
        let core = qwen_templated();
        // A pad that does not follow <|vision_start|> is literal text: the byte tokenizer's encoding of
        // "<|image_pad|>" without special parsing.
        let bt = ByteTokenizer;
        let literal = bt.encode("<|image_pad|>", false, &[]);
        let ids = vec![998u32, 260, 999];
        let out = core.expand_images(&ids, &[]).expect("no images, so no mismatch");
        let mut expected = vec![998u32];
        expected.extend(literal.iter().copied());
        expected.push(999);
        assert_eq!(out, expected);
    }

    // ─── ServicePrompt._check_images ────────────────────────────

    #[test]
    fn check_images_refuses_a_system_image() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let messages = vec![json!({"role": "system", "content": [
            {"type": "text", "text": "you are helpful"},
            {"type": "image", "source": "data:image/png;base64,AAA"}
        ]})];
        let images = vec![json!("data:image/png;base64,AAA")];
        let err = core.check_images(&messages, &images).unwrap_err();
        assert_eq!(err, "a system prompt cannot hold an image");
    }

    #[test]
    fn check_images_refuses_an_empty_source() {
        // Python's `not all(images)`: a missing or empty source is the usage refusal.
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let messages = vec![json!({"role": "user", "content": [
            {"type": "image", "source": ""}
        ]})];
        let images = vec![json!("")];
        let err = core.check_images(&messages, &images).unwrap_err();
        assert_eq!(err, crate::image_source::IMAGE.usage);
    }

    #[test]
    fn check_images_accepts_a_user_image_with_a_source() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let messages = vec![json!({"role": "user", "content": [
            {"type": "image", "source": "data:image/png;base64,AAA"}
        ]})];
        let images = vec![json!("data:image/png;base64,AAA")];
        core.check_images(&messages, &images).expect("the image can reach the prompt");
    }

    // ─── ServicePrompt._check_videos ────────────────────────────

    #[test]
    fn check_videos_refuses_without_a_vision_engine() {
        // Python's test_refusals: a server started `--vision off` carries no vision engine, so the video
        // gate refuses the request before anything is read.
        let core = qwen_templated();
        let videos = vec![json!({"role": "user", "type": "video", "source": "clip.mp4"})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(
            err,
            "this server was started without image input (--vision), so it cannot read videos"
        );
    }

    #[test]
    fn check_videos_refuses_a_model_that_reads_no_video() {
        // DeepSeek41 overrides no `video_pad`, so the model reads no video — Python's test_refusals uses
        // `DeepSeek41()` for exactly this refusal.
        let core = ServiceCore::new(
            engine(),
            ByteTokenizer,
            Box::new(crate::deepseek41::DeepSeek41::new()),
            "qwen",
            None,
        )
        .with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({"role": "user", "type": "video", "source": "clip.mp4"})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(err, "this model reads no video");
    }

    #[test]
    fn check_videos_refuses_a_system_video() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({"role": "system", "type": "video", "source": "clip.mp4"})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(err, "a system prompt cannot hold a video");
    }

    #[test]
    fn check_videos_refuses_a_tool_video() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({"role": "tool", "type": "video", "source": "clip.mp4"})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(err, "a tool result cannot hold a video");
    }

    #[test]
    fn check_videos_refuses_an_empty_source() {
        // Python's `not item.get("source")`: a missing or empty source is the usage refusal.
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({"role": "user", "type": "video", "source": ""})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(err, crate::image_source::VIDEO.usage);
    }

    #[test]
    fn check_videos_refuses_an_out_of_range_fps() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        // Python's test_refusals: {"fps": 0}, {"fps": 61} and {"fps": "2"} are all refused.
        for bad in [json!(0), json!(61), json!("2")] {
            let videos =
                vec![json!({"role": "user", "type": "video", "source": "clip.mp4", "fps": bad})];
            let err = core.check_videos(&videos).unwrap_err();
            assert!(err.contains("fps"), "the refusal names fps: {err}");
        }
    }

    #[test]
    fn check_videos_refuses_an_out_of_range_max_frames() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        // Python's test_refusals: {"max_frames": 3}, {"max_frames": 769} and {"max_frames": 8.5}.
        for bad in [json!(3), json!(769), json!(8.5)] {
            let videos =
                vec![json!({"role": "user", "type": "video", "source": "clip.mp4", "max_frames": bad})];
            let err = core.check_videos(&videos).unwrap_err();
            assert!(err.contains("max_frames"), "the refusal names max_frames: {err}");
        }
    }

    #[test]
    fn check_videos_accepts_a_video_in_range() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({
            "role": "user", "type": "video", "source": "clip.mp4", "fps": 1, "max_frames": 8
        })];
        core.check_videos(&videos).expect("the video can reach the prompt");
    }

    // ─── ServicePrompt._video_state_check ────────────────────────────

    /// A `VisionEngine` whose only job is to answer `video_state` — the engine's video capability, as
    /// `--vision dynamic` reads it from the engine's start lines.
    struct VideoOnEngine {
        state: &'static str,
    }

    impl crate::vision::VisionEngine for VideoOnEngine {
        fn encode_images(
            &mut self,
            _jobs: &[(std::path::PathBuf, std::path::PathBuf)],
            _register: bool,
        ) -> Result<Vec<String>, String> {
            Ok(Vec::new())
        }
        fn encode_video(
            &mut self,
            _video: &std::path::Path,
            _out: &std::path::Path,
            _words: &str,
        ) -> Result<String, String> {
            Ok(String::new())
        }
        fn video_state(&self) -> Option<String> {
            Some(self.state.to_string())
        }
    }

    #[test]
    fn video_state_check_refuses_when_the_encoder_has_not_said() {
        // A vision with no engine (the sidecar before it has run) has not said whether it reads video,
        // so Python's default "off ..." state refuses with its own reason.
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let err = core.video_state_check().unwrap_err();
        assert_eq!(
            err,
            "this server cannot read video: its encoder has not said whether it reads video"
        );
    }

    #[test]
    fn video_state_check_refuses_with_the_encoders_reason() {
        // Python's test_refusals: a state of "off no FFmpeg libraries found ..." refuses with "cannot
        // read video: no FFmpeg libraries found".
        let mut vision = Vision::engine(false);
        vision.attach(Box::new(VideoOnEngine {
            state: "off no FFmpeg libraries found (tried libavformat.so.62)",
        }));
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(vision)));
        let err = core.video_state_check().unwrap_err();
        assert_eq!(
            err,
            "this server cannot read video: no FFmpeg libraries found (tried libavformat.so.62)"
        );
    }

    #[test]
    fn video_state_check_accepts_when_the_encoder_reads_video() {
        let mut vision = Vision::engine(false);
        vision.attach(Box::new(VideoOnEngine { state: "on FFmpeg 8 (test)" }));
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(vision)));
        core.video_state_check().expect("the encoder reads video");
    }

    #[test]
    fn effort_tiers_none_is_last_and_the_levels_are_distinct() {
        let mut core = qwen_templated();
        let tiers = core.supported_efforts();
        // Qwen can turn thinking off, so `none` is listed last.
        assert_eq!(tiers.last().map(String::as_str), Some("none"));
        let levels: Vec<String> = tiers.iter().filter(|t| t.as_str() != "none").cloned().collect();
        // each listed level renders a distinct prompt
        let rendered: Vec<String> = levels.iter().map(|t| rendered_prompt(&mut core, Some(t.as_str()))).collect();
        let distinct: std::collections::HashSet<String> = rendered.into_iter().collect();
        assert_eq!(distinct.len(), levels.len());
        // the listed levels are the client tiers, highest first
        let ordered: Vec<String> = EFFORT_TIERS
            .iter()
            .map(|t| t.to_string())
            .filter(|t| tiers.iter().any(|listed| listed == t))
            .collect();
        assert_eq!(ordered, levels);
        // minimal is listed only where the template has the level
        assert_eq!(tiers.contains(&"minimal".to_string()), core.dialect.minimal_effort());
    }

    #[test]
    fn the_default_effort_is_listed_and_renders_as_no_effort() {
        let mut core = qwen_templated();
        let default = core.default_effort().expect("qwen names a default effort");
        assert!(core.supported_efforts().contains(&default));
        if default != "none" {
            assert_eq!(rendered_prompt(&mut core, Some(&default)), rendered_prompt(&mut core, None));
        }
    }

    #[test]
    fn reasoning_entry_reports_the_effort_levels() {
        let mut core = qwen_templated();
        let tiers = core.supported_efforts();
        let default = core.default_effort();
        let entry = core.reasoning_entry();
        assert_eq!(entry.get("supported_efforts"), Some(&json!(tiers)));
        assert_eq!(entry.get("default_effort"), Some(&json!(default)));
    }

    #[test]
    fn construction_takes_the_python_defaults() {
        let core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "basalt", None);
        assert_eq!(core.model, "basalt");
        assert_eq!(core.video_max_tokens, 8192); // VIDEO_MAX_TOKENS
        assert!(core.grammar); // GRAMMAR_DEFAULT
        assert_eq!(core.reasoning_wrap_up_mode, "model");
        assert!(matches!(core.answer_room, AnswerRoom::Auto));
        assert_eq!(core.reasoning_budget_tokens, 0);
        assert_eq!(core.thinking_loop_tokens, 256);
        assert!(core.anthropic_think_unasked);
        assert_eq!(core.totals.get("prompt").unwrap().as_i64(), Some(0));
        assert!(core.totals_path.is_none());
        // loaded() is true: the engine (Python's MockEngine) has no `alive`.
        assert!(core.loaded());
    }

    #[test]
    fn served_names_adds_the_model_file_basename() {
        let eng: Arc<dyn EngineFacts> = Arc::new(FakeEngine {
            max_context: 4096,
            alive: None,
            model_path: Some("/models/some/where/qwen.gguf".to_string()),
            starting: false,
            takes_text: false,
        });
        let core = ServiceCore::new(eng, ByteTokenizer, qwen(), "mymodel", None);
        assert_eq!(core.served_names(), vec!["mymodel", "qwen.gguf"]);
    }

    #[test]
    fn loaded_follows_the_engine_alive() {
        let up: Arc<dyn EngineFacts> = Arc::new(FakeEngine {
            max_context: 4096,
            alive: Some(true),
            model_path: None,
            starting: false,
            takes_text: false,
        });
        let down: Arc<dyn EngineFacts> = Arc::new(FakeEngine {
            max_context: 4096,
            alive: Some(false),
            model_path: None,
            starting: false,
            takes_text: false,
        });
        assert!(ServiceCore::new(up, ByteTokenizer, qwen(), "m", None).loaded());
        assert!(!ServiceCore::new(down, ByteTokenizer, qwen(), "m", None).loaded());
    }

    #[test]
    fn marks_map_the_marked_controls_to_their_literal_marks() {
        let mut core = ServiceCore::new(engine(), TagTokenizer, qwen4(), "m", None);
        let marks = core.marks().unwrap();
        // Qwen4's marked_controls are <think> </think> <tool_call> </tool_call>, specials 7..=10.
        assert_eq!(marks.get(&263).map(String::as_str), Some("\u{F0E01}"));
        assert_eq!(marks.get(&264).map(String::as_str), Some("\u{F0E02}"));
        assert_eq!(marks.get(&265).map(String::as_str), Some("\u{F0E08}"));
        assert_eq!(marks.get(&266).map(String::as_str), Some("\u{F0E07}"));
        assert_eq!(marks.len(), 4);
    }

    #[test]
    fn a_marked_control_the_tokenizer_lacks_is_an_error() {
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen4(), "m", None);
        // ByteTokenizer carries no <think> special: it encodes to bytes, not one token.
        let err = core.marks().unwrap_err();
        assert!(err.contains("<think>"));
    }

    #[test]
    fn the_default_qwen_dialect_has_no_marks_and_qwen_stop_ids() {
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        assert!(core.marks().unwrap().is_empty());
        // as_written leaves the text alone when there are no marks.
        assert_eq!(core.as_written("hello").unwrap(), "hello");
        // Qwen's stop_texts are <|im_end|> and <|endoftext|>, ids 257 and 258.
        let im_end = ByteTokenizer.encode_simple("<|im_end|>", true)[0];
        let eot = ByteTokenizer.encode_simple("<|endoftext|>", true)[0];
        let stops = core.stop_ids();
        assert!(stops.contains(&im_end));
        assert!(stops.contains(&eot));
        assert_eq!(stops.len(), 2);
    }

    #[test]
    fn as_written_replaces_control_tokens_with_their_marks() {
        let mut core = ServiceCore::new(engine(), TagTokenizer, qwen4(), "m", None);
        // "hi" + </tool_call>: the bytes h,i then token 266, which the Detokenizer writes as its mark.
        assert_eq!(
            core.as_written("hi</tool_call>").unwrap(),
            format!("hi\u{F0E07}")
        );
    }

    #[test]
    fn budgets_use_the_server_state() {
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        // reasoning_budget: the server default when the request names none.
        core.reasoning_budget_tokens = 1000;
        assert_eq!(core.reasoning_budget(&json!({}), true).unwrap(), Some(1000));
        assert_eq!(core.reasoning_budget(&json!({}), false).unwrap(), None);
        assert_eq!(
            core.reasoning_budget(&json!({"reasoning_budget_tokens": 50}), true).unwrap(),
            Some(50)
        );
        // with_defaults: the request's sampling over the server's defaults.
        let mut defaults = Map::new();
        defaults.insert("temperature".into(), json!(0.7));
        core.sampling_defaults = defaults;
        let out = core.with_defaults(Some(&json!({"temperature": 0.1})));
        assert_eq!(out.get("temperature").unwrap().as_f64().unwrap(), 0.1);
        // answer_reserve reads the server's answer_room.
        core.answer_room = AnswerRoom::Tokens(200);
        assert_eq!(core.answer_reserve(4000), 200);
    }

    #[test]
    fn totals_save_and_load_round_trip() {
        let path = std::env::temp_dir().join(format!("basalt_sc_totals_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        core.totals_path = Some(path.clone());
        core.totals.insert("prompt".into(), json!(100));
        core.totals.insert("reused".into(), json!(20));
        core.requests_done = 3;
        core.cost_input_per_million = 2.5;
        core.save_totals();
        let mut loaded = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        loaded.totals_path = Some(path.clone());
        loaded.load_totals(None);
        assert_eq!(loaded.totals.get("prompt").unwrap().as_i64(), Some(100));
        assert_eq!(loaded.totals.get("reused").unwrap().as_i64(), Some(20));
        assert_eq!(loaded.requests_done, 3);
        assert_eq!(loaded.cost_input_per_million, 2.5);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_totals_lets_the_cli_win_over_the_file() {
        let path = std::env::temp_dir().join(format!("basalt_sc_pricing_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut snap = Map::new();
        snap.insert("cost_input_per_million".into(), json!(9.0));
        snap.insert("prompt".into(), json!(5));
        snap.insert("requests".into(), json!(1));
        snap.insert("since".into(), json!(1000));
        totals_write_file(&path, &snap).unwrap();
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        core.totals_path = Some(path.clone());
        core.cost_input_per_million = 1.0; // the CLI set it
        let cli: HashSet<String> = ["cost_in".to_string()].into_iter().collect();
        core.load_totals(Some(&cli));
        // The CLI set cost_in, so the file's 9.0 does not override the CLI's 1.0; the counts still load.
        assert_eq!(core.cost_input_per_million, 1.0);
        assert_eq!(core.totals.get("prompt").unwrap().as_i64(), Some(5));
        let _ = std::fs::remove_file(&path);
    }

    // ─── ServicePrompt: prepare (Python's `ServicePrompt.prepare`, service_prompt.py:240) ───────

    /// The borrowed inputs of a plain text request's preparation: no tools, no forced opening.
    fn prepare_args<'a>(messages: &'a [Value], kwargs: &'a Map<String, Value>, max_new: i64) -> ChatPrepareArgs<'a> {
        ChatPrepareArgs {
            messages,
            tools: None,
            kwargs,
            max_new,
            force: None,
        }
    }

    #[test]
    fn prepare_refuses_a_cap_that_exceeds_the_context() {
        // Python's `_fit` (service_prompt.py:356): an over-room cap is a 400 — a ContextOverflow —
        // while `fit_max_tokens` is false, the server's default. The refusal carries the counts the
        // API-specific error messages need.
        let mut core = qwen_templated();
        assert!(!core.fit_max_tokens, "fit_max_tokens defaults to false");
        let messages = [json!({"role": "user", "content": "hi"})];
        let kwargs = jmap(json!({}));
        let failure = core
            .prepare(&prepare_args(&messages, &kwargs, 100_000))
            .expect_err("the cap exceeds the room the context leaves");
        match failure {
            PrepareFailure::Request(RequestError::Overflow(overflow)) => {
                assert_eq!(overflow.context, 4096, "the refusal names the context");
                assert_eq!(overflow.max_new, Some(100_000), "the refusal names the asked cap");
                assert!(overflow.prompt > 0, "the refusal names the prompt's token count");
            }
            PrepareFailure::Starting(text) => panic!("the engine is not starting: {text}"),
            PrepareFailure::Request(other) => panic!("not an overflow: {}", other.message()),
        }
    }

    #[test]
    fn prepare_reports_an_engine_that_is_starting() {
        // Python's `EngineStarting` (service_prompt.py:267): an engine with no context size yet is a
        // retryable 503, never a 400 — the request is fine, the engine is not ready to plan with it.
        let eng: Arc<dyn EngineFacts> = Arc::new(FakeEngine {
            max_context: 0,
            alive: None,
            model_path: None,
            starting: true,
            takes_text: false,
        });
        let template =
            ChatTemplate::new(include_str!("../../serve/chat_template.jinja")).expect("the template compiles");
        let mut core = ServiceCore::new(eng, ByteTokenizer, qwen(), "qwen", None).with_template(template, false);
        let messages = [json!({"role": "user", "content": "hi"})];
        let kwargs = jmap(json!({}));
        let failure = core
            .prepare(&prepare_args(&messages, &kwargs, 100))
            .expect_err("the engine has no context to plan with yet");
        match failure {
            PrepareFailure::Starting(text) => {
                assert!(text.contains("starting"), "the refusal says the engine is starting: {text}");
            }
            PrepareFailure::Request(other) => panic!("not a starting refusal: {}", other.message()),
        }
    }

    #[test]
    fn prepare_fits_an_over_room_cap_when_the_server_fits_caps() {
        // Python's `_fit` with `fit_max_tokens` on: the over-room cap is shortened to the room the
        // context leaves (and the shortening logged), not refused with a 400.
        let mut core = qwen_templated();
        core.fit_max_tokens = true;
        let messages = [json!({"role": "user", "content": "hi"})];
        let kwargs = jmap(json!({}));
        let prepared = core
            .prepare(&prepare_args(&messages, &kwargs, 100_000))
            .expect("the over-room cap is fitted, not refused");
        let n = match &prepared.prompt {
            ChatPrompt::Ids(ids) => ids.len() as i64,
            ChatPrompt::Text { text, .. } => panic!("the ids path returned a text prompt: {text}"),
        };
        assert_eq!(
            prepared.max_new,
            (4096 - CTX_SLACK - n).max(1),
            "the cap is the room the context leaves"
        );
        assert!(prepared.max_new < 100_000, "the cap was cut, not kept");
    }

    #[test]
    fn prepare_encodes_a_media_request_through_the_vision_encoder() {
        // The image's source rides as a base64 dict. The prepare path's converter (`image_source`,
        // applied by `parts_of` in frontend.rs) turns it into a `data:` URL string before
        // `encode_items` reads the source, so the media path encodes the image and its pad expands
        // to the encoder's row count — the ids come out longer than the same prompt's text-only ones.
        let mut vision = Vision::new(false);
        vision.load_image = Arc::new(|src, _allowed| Ok(src.as_bytes().to_vec()));
        vision.normalize = Box::new(|raw| Ok(raw.to_vec()));
        vision.enc = Box::new(|_img, out| {
            std::fs::write(out, b"sve").unwrap();
            Ok("OK 7 2 2 5".to_string())
        });
        let mut core = qwen_templated().with_vision(Arc::new(Mutex::new(vision)));
        let kwargs = jmap(json!({}));
        // The request as the client sent it: the image's source a base64 dict. The converter
        // (`openai_to_messages` -> `parts_of` -> `image_source`) turns it into a `data:` URL string
        // before `encode_items` reads the source, as Python's handler converts before `prepare`.
        let req = json!({"messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
            ]
        }]});
        let (with_image, _tools, _kw) =
            crate::frontend::openai_to_messages(&req, false).expect("the request converts");
        let prepared = core
            .prepare(&prepare_args(&with_image, &kwargs, 0))
            .expect("the media request prepares");
        let (ids, max_new) = match &prepared.prompt {
            ChatPrompt::Ids(ids) => (ids.clone(), prepared.max_new),
            ChatPrompt::Text { text, .. } => panic!("the media path returned a text prompt: {text}"),
        };
        // The text-only baseline: the same request without the image part.
        let text_req = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "look"}]}]});
        let (text_only, _tools, _kw) =
            crate::frontend::openai_to_messages(&text_req, false).expect("the baseline converts");
        let plain = core
            .prepare(&prepare_args(&text_only, &kwargs, 0))
            .expect("the text request prepares");
        let base_n = match plain.prompt {
            ChatPrompt::Ids(ids) => ids.len(),
            ChatPrompt::Text { text, .. } => panic!("the text path returned a text prompt: {text}"),
        };
        assert!(
            ids.len() > base_n,
            "the encoded image expands its pad: {} vs {}",
            ids.len(),
            base_n
        );
        // The unset cap settled against the context (Python's `_fit`'s unset branch): the rest of it.
        assert_eq!(max_new, 4096 - CTX_SLACK - ids.len() as i64);
    }
}
