mod tests {
    use super::super::*;

    /// Feed `text` to a thinking parser in `width`-character chunks, then finish it.
    fn run(text: &str, width: usize) -> Vec<Event> {
        let mut p = OutputParser::new(true, &[], false);
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + width).min(chars.len());
            let chunk: String = chars[i..end].iter().collect();
            out.extend(p.feed(&chunk, false));
            i = end;
        }
        out.extend(p.finish(false));
        out
    }

    /// The text of a run's events of one kind, concatenated.
    fn joined(evs: &[Event], kind: EventKind) -> String {
        evs.iter().filter(|e| e.kind == kind).map(|e| e.text.as_str()).collect()
    }

    /// Assert a run splits into the expected reasoning and content at every feed width.
    fn assert_split(text: &str, reasoning: &str, content: &str) {
        for &width in &[1usize, 2, 3, 7, 100_000] {
            let evs = run(text, width);
            assert_eq!(joined(&evs, EventKind::Reasoning), reasoning, "reasoning @ width {width}");
            assert_eq!(joined(&evs, EventKind::Content), content, "content @ width {width}");
        }
    }

    fn bash_tools() -> Vec<Value> {
        vec![serde_json::json!({
            "name": "bash",
            "parameters": {"properties": {"command": {"type": "string"}}}
        })]
    }

    fn call_text() -> String {
        format!(
            "{CALL_START}\n{FUNC_START}bash>\n<parameter=command>\necho hi\n</parameter>\n{FUNC_END}\n{CALL_END}"
        )
    }

    // ── CodeTracker ───────────────────────────────────────────────────────────

    #[test]
    fn tracker_line_snap_and_restore() {
        let mut c = CodeTracker::new();
        assert_eq!(c.line(), "");
        c.track("abc");
        assert_eq!(c.line(), "abc");
        c.track("def");
        assert_eq!(c.line(), "abcdef");
        let snap = c.snap();
        c.track("ghi\njkl");
        assert_eq!(c.line(), "jkl");
        c.restore(&snap);
        assert_eq!(c.line(), "abcdef");
        c.set_line("");
        assert_eq!(c.line(), "");
        c.set_line("xyz");
        assert_eq!(c.line(), "xyz");
    }

    #[test]
    fn backtick_runs_edge_cases() {
        let cases = [
            ("", 0),
            ("plain text", 0),
            ("`", 1),
            ("```", 1),
            ("a `b` c", 2),
            ("``x``", 2),
            ("``x", 1),
            ("`a` ``b`` ```c```", 6),
        ];
        for (s, want) in cases {
            assert_eq!(backtick_runs(s), want, "backtick_runs({s:?})");
        }
    }

    // ── quoted `</think>` (test_quoted_think_end.py) ─────────────────────────

    #[test]
    fn a_quoted_tag_stays_reasoning() {
        for quote in [
            "a `</think>` could arrive here",
            r#"the engine returns "</think>\n\n2", no call"#,
            "split it on '</think>' first",
        ] {
            let text = format!("plan\n{quote}\ndone\n{THINK_END}\n\nanswer");
            let reasoning = format!("plan\n{quote}\ndone\n");
            assert_split(&text, &reasoning, "answer");
        }
    }

    #[test]
    fn the_end_after_a_quote_still_ends_the_thinking() {
        for thought in [r#"she said "yes""#, "it is `x`", "it is 'x'"] {
            let text = format!("{thought}{THINK_END}\n\nanswer");
            assert_split(&text, thought, "answer");
        }
    }

    #[test]
    fn an_output_that_ends_on_the_tag() {
        assert_split(r#"say "</think>"#, r#"say ""#, "");
    }

    #[test]
    fn an_unquoted_tag_ends_the_thinking() {
        assert_split(&format!("plan{THINK_END}answer"), "plan", "answer");
    }

    #[test]
    fn a_typed_escape_before_the_tag_is_a_mention() {
        let mention = format!("the marker `\\n{}\\n\\n` appears once", THINK_END);
        let text = format!("plan\n{mention}\ndone\n{THINK_END}\n\nanswer");
        let reasoning = format!("plan\n{mention}\ndone\n");
        assert_split(&text, &reasoning, "answer");
    }

    #[test]
    fn a_real_end_after_a_typed_escape_and_a_line_break() {
        let text = format!("the flag `\\n{}\n\nanswer", THINK_END);
        assert_split(&text, "the flag `\\n", "answer");
    }

    #[test]
    fn a_quoted_string_holds_the_tag_as_a_mention() {
        let thought = format!(
            "Test B2b earlier: \"plan\\n<tool_call>\\nand then write the name\\n{THINK_END}\\n\\n\
             answer\" -> in Strata, output resumed at the close, so yes, held.\n\n",
        );
        let text = format!("{thought}the real end follows\n{THINK_END}\n\nanswer");
        let reasoning = format!("{thought}the real end follows\n");
        assert_split(&text, &reasoning, "answer");
    }

    #[test]
    fn a_closing_quote_before_the_tag_is_a_real_end() {
        let thought = "The user said \"only.\"";
        let text = format!("{thought}{THINK_END}2");
        assert_split(&text, thought, "2");
    }

    #[test]
    fn an_opening_quote_before_the_tag_quotes_it() {
        let mention = format!("and he wrote \"{}\" in the log", THINK_END);
        let text = format!("plan\n{mention}\ndone\n{THINK_END}\n\nanswer");
        let reasoning = format!("plan\n{mention}\ndone\n");
        assert_split(&text, &reasoning, "answer");
    }

    #[test]
    fn a_fence_behind_the_tag_starts_the_answer() {
        let cases: [(&str, &str); 3] = [
            (
                "We need crontab line: `30 2 * * 0 /opt/backup.sh`",
                "```\n30 2 * * 0 /opt/backup.sh\n```",
            ),
            (
                "Commands:\n```\nadb shell pm uninstall --user 0 x\n```",
                "```\nadb shell pm list packages -3\n```",
            ),
            ("That's it.\n```", "```bash\nadb shell pm list packages -3\n```"),
        ];
        for (thought, answer) in cases {
            let text = format!("{thought}{THINK_END}{answer}");
            assert_split(&text, thought, answer);
        }
    }

    #[test]
    fn a_pair_of_backticks_around_the_tag_is_still_a_mention() {
        let bt = "`";
        let mention = format!("the marker {bt}{THINK_END}{bt} appears once");
        let text = format!("plan\n{mention}\ndone\n{THINK_END}\n\nanswer");
        let reasoning = format!("plan\n{mention}\ndone\n");
        assert_split(&text, &reasoning, "answer");
    }

    #[test]
    fn a_single_backtick_behind_the_tag_holds_until_the_rest_arrives() {
        let text = format!("plan\n```{}```\ncode\n```", THINK_END);
        assert_split(&text, "plan\n```", "```\ncode\n```");
    }

    // ── streaming pipeline parity (test_streaming_pipeline_parity.py) ────────

    #[test]
    fn large_single_line_stream() {
        let mut p = OutputParser::new(false, &bash_tools(), false);
        let tok = "abcd";
        let n = 40_000;
        let mut out_len = 0;
        for _ in 0..n {
            for ev in p.feed(tok, false) {
                if ev.kind == EventKind::Content {
                    out_len += ev.text.chars().count();
                }
            }
        }
        for ev in p.finish(false) {
            if ev.kind == EventKind::Content {
                out_len += ev.text.chars().count();
            }
        }
        assert_eq!(out_len, n * tok.chars().count());
        assert_eq!(p.tracker.line().chars().count(), n * tok.chars().count());
        assert!(!ends_in_a_quote(&p.tracker));
        p.feed("\"", false);
        assert!(ends_in_a_quote(&p.tracker));
    }

    #[test]
    fn large_multiline_code_fences_quotes_and_backticks() {
        let call = call_text();
        let call_first_line = call.lines().next().unwrap().to_string();
        let unit = format!(
            "Regular prose with \"quoted text\" and `inline` spans.\n\
             Another line with escaped \\\"quote\\\" and plain words.\n\
             ```python\n\
             {call}\n\
             ```\n\
             \n\
                 {call_first_line}\n\
             \n\
             Stray `backtick in prose line.\n"
        );
        let text = unit.repeat(200) + &call;

        let calls_of = |evs: &[Event]| -> Vec<(String, Map<String, Value>)> {
            evs.iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| {
                    let c = e.call.as_ref().unwrap();
                    (c.name.clone(), c.arguments.clone())
                })
                .collect()
        };

        // Whole text in one feed.
        let mut whole = OutputParser::new(false, &bash_tools(), false);
        let mut whole_evs = whole.feed(&text, false);
        whole_evs.extend(whole.finish(false));
        let whole_content = joined(&whole_evs, EventKind::Content);
        let whole_calls = calls_of(&whole_evs);
        let mut want_args = Map::new();
        want_args.insert("command".to_string(), Value::String("echo hi".to_string()));
        assert_eq!(whole_calls, vec![("bash".to_string(), want_args)]);

        // The same text in 4-character chunks must agree, snapshot included.
        let mut chunked = OutputParser::new(false, &bash_tools(), false);
        let mut chunked_evs: Vec<Event> = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + 4).min(chars.len());
            let piece: String = chars[i..end].iter().collect();
            chunked_evs.extend(chunked.feed(&piece, false));
            i = end;
        }
        chunked_evs.extend(chunked.finish(false));
        assert_eq!(joined(&chunked_evs, EventKind::Content), whole_content);
        assert_eq!(calls_of(&chunked_evs), whole_calls);
        assert_eq!(chunked.tracker.snap(), whole.tracker.snap());
    }

    // ── tool-call parsing ─────────────────────────────────────────────────────

    #[test]
    fn parses_a_plain_tool_call() {
        let mut p = OutputParser::new(false, &bash_tools(), false);
        let call = call_text();
        let mut evs = p.feed(&call, false);
        evs.extend(p.finish(false));
        let calls: Vec<_> = evs.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        let c = calls[0].call.as_ref().unwrap();
        assert_eq!(c.name, "bash");
        assert_eq!(c.arguments.get("command").and_then(|v| v.as_str()), Some("echo hi"));
    }

    #[test]
    fn streaming_tool_call_emits_pieces_and_a_call() {
        let mut p = OutputParser::new(false, &bash_tools(), true);
        let call = call_text();
        let mut evs: Vec<Event> = Vec::new();
        let chars: Vec<char> = call.chars().collect();
        for w in [3usize] {
            let mut i = 0;
            while i < chars.len() {
                let end = (i + w).min(chars.len());
                let piece: String = chars[i..end].iter().collect();
                evs.extend(p.feed(&piece, false));
                i = end;
            }
        }
        evs.extend(p.finish(false));
        let kinds: Vec<EventKind> = evs.iter().map(|e| e.kind).collect();
        assert!(kinds.contains(&EventKind::ToolStart), "no tool_start in {kinds:?}");
        assert!(kinds.contains(&EventKind::ToolArgs), "no tool_args in {kinds:?}");
        assert!(kinds.contains(&EventKind::ToolCall), "no tool_call in {kinds:?}");
        let call_evt = evs.iter().rev().find(|e| e.kind == EventKind::ToolCall).unwrap();
        let c = call_evt.call.as_ref().unwrap();
        assert_eq!(c.name, "bash");
        assert_eq!(c.arguments.get("command").and_then(|v| v.as_str()), Some("echo hi"));
    }
}

mod debug_probe {
    use super::super::*;
    #[test]
    fn one_unit_events() {
        let call = format!(
            "{CALL_START}\n{FUNC_START}bash>\n<parameter=command>\necho hi\n</parameter>\n{FUNC_END}\n{CALL_END}"
        );
        let call_first_line = call.lines().next().unwrap().to_string();
        let unit = format!(
            "Regular prose with \"quoted text\" and `inline` spans.\n\
             Another line with escaped \\\"quote\\\" and plain words.\n\
             ```python\n\
             {call}\n\
             ```\n\
             \n\
             {call_first_line}\n\
             \n\
             Stray `backtick in prose line.\n"
        );
        let tools = vec![serde_json::json!({
            "name": "bash",
            "parameters": {"properties": {"command": {"type": "string"}}}
        })];
        let mut p = OutputParser::new(false, &tools, false);
        let chars: Vec<char> = unit.chars().collect();
        let mut last_fence = String::new();
        for i in (0..chars.len()).step_by(1) {
            let end = (i + 4).min(chars.len());
            let piece: String = chars[i..end].iter().collect();
            p.feed(&piece, false);
            if p.tracker.fence != last_fence {
                println!("fence -> {:?} after feeding {:?}", p.tracker.fence, piece);
                last_fence = p.tracker.fence.clone();
            }
        }
        let evs = p.finish(false);
        let n_calls = evs.iter().filter(|e| e.kind == EventKind::ToolCall).count();
        println!("END fence={:?} par_runs={} calls_in_finish={}", p.tracker.fence, p.tracker.par_runs, n_calls);
    }
}
