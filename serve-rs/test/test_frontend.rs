mod tests {
    use super::super::*;
    use crate::dialect;
    use serde_json::json;

    /// The reference marking the Python parity test uses: sequential `str.replace` in tag order.
    fn seq_mark(s: &str, tags: &[(String, String)]) -> String {
        let mut out = s.to_string();
        for (tag, mark) in tags {
            out = out.replace(tag.as_str(), mark.as_str());
        }
        out
    }

    fn s(v: &str) -> Value {
        Value::String(v.to_string())
    }

    #[test]
    fn custom_tag_and_unmark_matchers_are_cached_across_calls() {
        let tags = vec![
            ("<|custom_a|>".to_string(), "\u{F0E10}".to_string()),
            ("<|custom_b|>".to_string(), "\u{F0E11}".to_string()),
        ];
        let m1 = matcher_for(&tags);
        let m2 = matcher_for(&tags);
        assert!(Arc::ptr_eq(&m1, &m2), "matcher_for reuses cached Arc<TagMatcher>");

        let u1 = unmark_matcher_for(&tags);
        let u2 = unmark_matcher_for(&tags);
        assert!(Arc::ptr_eq(&u1, &u2), "unmark_matcher_for reuses cached Arc<UnmarkMatcher>");
    }

    /// The nasty tag sets + samples of test_quoted_tool_tags.py::test_custom_and_overlapping_tags_parity.
    fn parity_tag_sets() -> Vec<Vec<(String, String)>> {
        vec![
            Vec::new(),
            dialect::literal_tags(&[
                "<|im_start|>".to_string(),
                "<|im_end|>".to_string(),
                "[BOS]".to_string(),
                "[EOS]".to_string(),
            ]),
            // suffix/prefix overlap
            vec![("ab".into(), "\u{F0E01}".into()), ("bc".into(), "\u{F0E02}".into())],
            // containment
            vec![("<|end|>\n".into(), "\u{F0E01}".into()), ("<|end|>".into(), "\u{F0E02}".into())],
            // reverse containment
            vec![("<|end|>".into(), "\u{F0E01}".into()), ("<|end|>\n".into(), "\u{F0E02}".into())],
            // the mark feeds the next tag
            vec![("x".into(), "a".into()), ("ab".into(), "Z".into())],
            // an empty mark joins neighbours
            vec![("x".into(), String::new()), ("ab".into(), "Z".into())],
            // regex-metacharacter marks
            vec![
                ("<t>".into(), "-".into()),
                ("</t>".into(), "]".into()),
                ("<x>".into(), "^".into()),
                ("</x>".into(), "\\".into()),
            ],
            // multi-character marks
            vec![("<m1>".into(), "[[M1]]".into()), ("<m2>".into(), "[[M2]]".into())],
        ]
    }

    const PARITY_SAMPLES: [&str; 4] = [
        "plain ascii text without markers",
        "中文文本没有任何标记",
        "abc xbc axb <|end|>\n<|end|> [BOS] <t>hi</t> <x>y</x> <m1> <m2>",
        "if a < b and c < d: return x < y",
    ];

    #[test]
    fn marking_matches_the_substring_and_sequential_replace_contract() {
        for tags in parity_tag_sets() {
            for sample in PARITY_SAMPLES {
                // _has_tag agrees with "any tag is a substring"
                assert_eq!(
                    has_tag(&s(sample), &tags),
                    tags.iter().any(|(t, _)| sample.contains(t.as_str())),
                    "has_tag parity for {tags:?} on {sample:?}"
                );
                // _mark agrees with sequential str.replace
                assert_eq!(mark(sample, &tags), seq_mark(sample, &tags), "mark parity for {tags:?} on {sample:?}");
            }
        }
    }

    #[test]
    fn empty_tags_change_nothing() {
        let tags: Vec<(String, String)> = Vec::new();
        assert_eq!(mark("a <think> b", &tags), "a <think> b");
        assert!(!has_tag(&s("a <think> b"), &tags));
        let (msgs, tools, changed) = mark_think_literals(&[json!({"role": "user", "content": "<think>"})], None, &tags);
        assert!(!changed);
        assert_eq!(msgs[0]["content"], json!("<think>"));
        assert!(tools.is_none());
    }

    #[test]
    fn a_quoted_tool_tag_in_a_user_message_stays_text() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let text = "output verbatim: </tool_call>.";
        let (msgs, _, changed) =
            mark_think_literals(&[json!({"role": "user", "content": text})], None, &tags);
        assert!(changed);
        let marked = msgs[0]["content"].as_str().expect("a string");
        // the tool tag is now its private-use mark, not the literal text
        assert!(!marked.contains("</tool_call>"));
        assert!(marked.contains('\u{F0E07}')); // </tool_call>'s mark
        // unmarking restores it, with the tag's span
        let (restored, spans) = unmark_think_literals(marked, &tags);
        assert_eq!(restored, text);
        let start = spans[0].0;
        assert_eq!(&restored.chars().collect::<Vec<_>>()[start..spans[0].1].iter().collect::<String>(), "</tool_call>");
    }

    #[test]
    fn an_assistant_replay_keeps_its_tool_tags_as_written() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let text = "<tool_call>x</tool_call> then <tool_response>y</tool_response>";
        let (msgs, _, _) =
            mark_think_literals(&[json!({"role": "assistant", "content": text})], None, &tags);
        let marked = msgs[0]["content"].as_str().expect("a string");
        // the assistant keeps the tool tags literal (its answer replays what the model wrote)
        assert!(marked.contains("<tool_call>"));
        assert!(marked.contains("</tool_call>"));
        assert!(marked.contains("<tool_response>"));
        assert!(marked.contains("</tool_response>"));
    }

    #[test]
    fn an_assistants_thinking_keeps_every_tag_as_text() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let (msgs, _, _) = mark_think_literals(
            &[json!({"role": "assistant", "reasoning_content": "use <tool_call> here", "content": "answer"})],
            None,
            &tags,
        );
        // reasoning_content is marked with the FULL tag set (every tag is markup in private text)
        assert!(msgs[0]["reasoning_content"]
            .as_str()
            .expect("a string")
            .contains('\u{F0E08}')); // <tool_call>'s mark
    }

    #[test]
    fn an_assistant_opening_with_a_whole_think_block_keeps_it() {
        let tags = dialect::literal_tags(&[]);
        let text = "<think>inner <tool_call> text</think> then <tool_call> again";
        let (msgs, _, changed) =
            mark_think_literals(&[json!({"role": "assistant", "content": text})], None, &tags);
        assert!(changed);
        let marked = msgs[0]["content"].as_str().expect("a string");
        // the think block's opening/closing stay literal; the inner + trailing tool tags are marked (own = non-tool tags,
        // but here tags is empty beyond LITERAL_TAGS, so tool tags are NOT in `own` and stay literal)
        assert!(marked.starts_with("<think>"));
        assert!(marked.contains("</think>"));
        // with the base literal tags minus tool tags as `own`, "<tool_call>" is not marked for the assistant
        assert!(marked.contains("<tool_call>"));
    }

    #[test]
    fn the_tool_list_is_marked() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let tools = json!([{"name": "t", "description": "prints </tool_call>", "parameters": {}}]);
        let (_, marked, changed) = mark_think_literals(
            &[json!({"role": "user", "content": "x"})],
            Some(&tools),
            &tags,
        );
        assert!(changed);
        let desc = marked.as_ref().expect("tools")[0]["description"].as_str().expect("a string");
        assert!(!desc.contains("</tool_call>"));
        assert!(desc.contains('\u{F0E07}'));
    }

    #[test]
    fn a_request_with_no_literal_tag_is_unchanged() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let (msgs, tools, changed) = mark_think_literals(
            &[json!({"role": "user", "content": "plain text"})],
            Some(&json!([{"name": "t", "description": "plain", "parameters": {}}])),
            &tags,
        );
        assert!(!changed);
        assert_eq!(msgs[0]["content"], json!("plain text"));
        assert_eq!(tools, Some(json!([{"name": "t", "description": "plain", "parameters": {}}])));
    }

    #[test]
    fn a_user_tool_result_keeps_its_outer_markers() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let inner = "\nthe log says </tool_call> and <tool_response>\n";
        // a whole-text tool_result string
        let content = format!("<tool_response>{inner}</tool_response>");
        let (msgs, _, _) =
            mark_think_literals(&[json!({"role": "user", "content": content.clone()})], None, &tags);
        let kept = msgs[0]["content"].as_str().expect("a string");
        // the outer pair stays the real markers (literal text), the inner tool tag is marked
        assert!(kept.starts_with("<tool_response>"));
        assert!(kept.ends_with("</tool_response>"));
        assert!(kept.contains('\u{F0E07}')); // the inner </tool_call> is marked
        // the split-across-parts list form
        let list = json!([
            {"type": "text", "text": "<tool_response>\nthe log"},
            {"type": "text", "text": " says </tool_call> and <tool_response>\n</tool_response>"}
        ]);
        let (msgs2, _, _) = mark_think_literals(&[json!({"role": "user", "content": list})], None, &tags);
        let kept2 = &msgs2[0]["content"];
        assert!(kept2.is_array());
        assert!(kept2[0]["text"].as_str().expect("a string").starts_with("<tool_response>"));
        assert!(kept2[1]["text"].as_str().expect("a string").ends_with("</tool_response>"));
    }

    #[test]
    fn keep_tool_result_wrap_rejects_non_wrapped_content() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let m = matcher_for(&tags);
        // a plain string that is not wrapped
        assert!(keep_tool_result_wrap(&s("just text"), &m).is_none());
        // a string too short to hold both markers
        assert!(keep_tool_result_wrap(&s("<tool_response>"), &m).is_none());
        // a list with a non-text non-image part
        let bad = json!([{"type": "image_url", "image_url": {"url": "x"}}]);
        assert!(keep_tool_result_wrap(&bad, &m).is_none());
        // an empty list
        assert!(keep_tool_result_wrap(&json!([]), &m).is_none());
    }

    #[test]
    fn unmark_fast_paths_leave_clean_prompts_alone() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        for clean in ["pure ascii prompt", "纯中文提示词"] {
            assert_eq!(unmark_think_literals(clean, &tags), (clean.to_string(), Vec::new()));
            assert_eq!(unmark_think_literals(clean, &tags), (clean.to_string(), Vec::new()));
        }
    }

    #[test]
    fn mark_then_unmark_round_trips_with_character_spans() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let original = "quote: </tool_response> and <tool_call> here";
        let marked = mark(original, &tags);
        assert_ne!(marked, original);
        let (restored, spans) = unmark_think_literals(&marked, &tags);
        assert_eq!(restored, original);
        let rchars: Vec<char> = restored.chars().collect();
        assert_eq!(spans.len(), 2, "both tool tags are restored");
        for (a, b) in spans {
            let piece: String = rchars[a..b].iter().collect();
            assert!(tags.iter().any(|(t, _)| *t == piece), "the span holds a real tag: {piece}");
        }
    }

    #[test]
    fn the_literal_matcher_covers_all_ten_tags() {
        let m = matcher_for(&base_literal_pairs());
        let probe = "<think>a</think><|vision_start|><|image_pad|><|vision_end|><|video_pad|></tool_call><tool_call><tool_response></tool_response>";
        let marked = mark_with(probe, &m);
        // every literal tag is gone, replaced by a private-use mark
        for (tag, _) in LITERAL_TAGS {
            assert!(!marked.contains(*tag), "{tag} should be marked");
        }
        assert_eq!(marked.chars().filter(|&c| (0xF0E01u32..=0xF0E0A).contains(&(c as u32))).count(), LITERAL_TAGS.len());
    }
}

mod converter_tests {
    use super::super::*;
    use serde_json::json;

    /// Serialises the tests that touch the global tool-order memory, mirroring the
    /// `frontend._TOOL_ORDERS.clear()` in the Python tests' setUp (Rust runs tests in parallel).
    static TOOL_ORDER_LOCK: Mutex<()> = Mutex::new(());

    fn with_tool_orders<T>(f: impl FnOnce() -> T) -> T {
        let _guard = TOOL_ORDER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_tool_orders();
        f()
    }

    const NAMES: [&str; 10] =
        ["read", "write", "edit", "bash", "grep", "glob", "fetch", "todo", "task", "ctx7"];

    fn names_list() -> Vec<String> {
        NAMES.iter().map(|s| s.to_string()).collect()
    }

    /// An OpenAI tool list: one wrapped function tool per name.
    fn oa(names: &[String]) -> Value {
        Value::Array(
            names
                .iter()
                .map(|n| {
                    json!({
                        "type": "function",
                        "function": {"name": n, "description": format!("does {n}"),
                                     "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}
                    })
                })
                .collect(),
        )
    }

    /// An Anthropic tool list: one tool per name.
    fn an(names: &[String]) -> Value {
        Value::Array(
            names
                .iter()
                .map(|n| {
                    json!({"name": n, "description": format!("does {n}"),
                           "input_schema": {"type": "object", "properties": {}}})
                })
                .collect(),
        )
    }

    fn tool_names(tools: &Value) -> Vec<String> {
        tools
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_string())
            .collect()
    }

    /// Runs openai_to_messages over a standard user message + the given tool list, returning the
    /// (unwrapped) tool list.
    fn openai_tools(tools: Value) -> Value {
        let req = json!({"messages": [{"role": "user", "content": "x"}], "tools": tools});
        let (_, t, _) = openai_to_messages(&req, false).unwrap();
        t.unwrap()
    }

    // ----------------------------------------------------------- stable_tool_order

    #[test]
    fn first_sight_is_as_sent() {
        with_tool_orders(|| {
            let mut names = names_list();
            names.reverse(); // a permutation that is not the identity
            let sent = names.clone();
            let tools = openai_tools(oa(&names));
            assert_eq!(tool_names(&tools), sent);
        });
    }

    #[test]
    fn reordered_list_is_reordered_to_the_remembered_order() {
        with_tool_orders(|| {
            let names = names_list();
            let _ = openai_tools(oa(&names)); // seed the remembered order
            let mut rev = names.clone();
            rev.reverse();
            let tools = openai_tools(oa(&rev));
            assert_eq!(tool_names(&tools), names);
        });
    }

    #[test]
    fn duplicates_and_singles_are_left_alone() {
        with_tool_orders(|| {
            let dup: Vec<Value> = ["d", "d"].iter().map(|n| json!({"name": n})).collect();
            let out = stable_tool_order(dup.clone(), tool_name);
            assert_eq!(
                out.iter().map(|t| t["name"].as_str().unwrap()).collect::<Vec<_>>(),
                vec!["d", "d"]
            );
            let one = vec![json!({"name": "solo"})];
            let out = stable_tool_order(one.clone(), tool_name);
            assert_eq!(out, one);
        });
    }

    #[test]
    fn unrelated_set_is_left_alone() {
        with_tool_orders(|| {
            let names = names_list();
            let _ = openai_tools(oa(&names));
            let other: Vec<String> = ["p1", "p2", "p3"].iter().map(|s| s.to_string()).collect();
            let mut rev = other.clone();
            rev.reverse();
            let tools = openai_tools(oa(&rev));
            assert_eq!(tool_names(&tools), rev);
        });
    }

    #[test]
    fn added_tool_follows_the_known_order() {
        with_tool_orders(|| {
            let names = names_list();
            let _ = openai_tools(oa(&names));
            // NAMES[3:] + ["extra"] + NAMES[:3]: shares all ten names, "extra" is new
            let mut sent: Vec<String> = names[3..].to_vec();
            sent.push("extra".to_string());
            sent.extend_from_slice(&names[..3]);
            let tools = openai_tools(oa(&sent));
            let mut expected = names.clone();
            expected.push("extra".to_string());
            assert_eq!(tool_names(&tools), expected);
        });
    }

    #[test]
    fn removed_tool_keeps_the_order() {
        with_tool_orders(|| {
            let names = names_list();
            let _ = openai_tools(oa(&names));
            // drop one tool and send the rest in reverse
            let mut sent: Vec<String> = names.iter().filter(|n| **n != "edit").cloned().collect();
            sent.reverse();
            let tools = openai_tools(oa(&sent));
            let expected: Vec<String> = names.iter().filter(|n| *n != "edit").cloned().collect();
            assert_eq!(tool_names(&tools), expected);
        });
    }

    // ----------------------------------------------------------- MCP inputSchema

    #[test]
    fn mixed_mcp_tools_keep_their_input_schema() {
        with_tool_orders(|| {
            let names: Vec<String> = (0..12)
                .map(|i| format!("business_{i}"))
                .chain((0..9).map(|i| format!("filesystem_{i}")))
                .collect();
            let mut tools: Vec<Value> = names[..12]
                .iter()
                .map(|n| {
                    json!({
                        "type": "function",
                        "function": {"name": n, "description": format!("does {n}"),
                                     "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}
                    })
                })
                .collect();
            let schema = json!({"type": "object", "properties": {"path": {"type": "string"}}});
            for n in &names[12..] {
                tools.push(json!({"name": n, "inputSchema": schema}));
            }
            let req = json!({"tools": Value::Array(tools.clone())});
            let (_, functions, _) = openai_to_messages(&req, false).unwrap();
            let functions = functions.unwrap();
            assert_eq!(tool_names(&functions), names);
            // the MCP tool's schema moved to "parameters"; the raw key is gone
            assert_eq!(functions[13]["parameters"], schema);
            assert!(functions[13].get("inputSchema").is_none());
            assert!(tools[13].get("parameters").is_none());

            // the Anthropic path reads the same MCP tool
            let req = json!({"tools": Value::Array(tools[12..].to_vec())});
            let (_, anthropic, _) = anthropic_to_messages(&req, true, false).unwrap();
            let anthropic_tools = anthropic.list.unwrap();
            assert_eq!(anthropic_tools[1]["parameters"], schema);

            // a single wrapped MCP tool
            let wrapped = json!({"type": "function", "function": tools[13].clone()});
            let req = json!({"tools": [wrapped]});
            let (_, one, _) = openai_to_messages(&req, false).unwrap();
            let one = one.unwrap();
            assert_eq!(one[0]["parameters"], schema);
        });
    }

    // ----------------------------------------------------------- pin_billing_stamp

    fn billing_header(v: &str, c: &str) -> String {
        format!("x-anthropic-billing-header: cc_version=2.1.170.{v}; cc_entrypoint=sdk-cli; cch={c};")
    }

    /// The system content `anthropic_to_messages` produces for a given system value (the Python
    /// test's `system_of`).
    fn system_of(system: Value) -> Value {
        let req = json!({"system": system, "messages": [{"role": "user", "content": "u"}]});
        let (msgs, _, _) = anthropic_to_messages(&req, true, false).unwrap();
        msgs[0]["content"].clone()
    }

    fn blocks(v: &str, c: &str) -> Value {
        json!([{"type": "text", "text": billing_header(v, c)},
               {"type": "text", "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK."}])
    }

    #[test]
    fn cch_is_pinned() {
        assert_eq!(system_of(blocks("bf4", "b145e")), system_of(blocks("bf4", "db3bf")));
        assert!(system_of(blocks("bf4", "b145e")).to_string().contains("cch=fffff;"));
    }

    #[test]
    fn cc_version_tail_is_pinned() {
        assert_eq!(system_of(blocks("bf4", "b145e")), system_of(blocks("473", "b145e")));
        assert!(system_of(blocks("bf4", "b145e")).to_string().contains("cc_version=2.1.170.fff;"));
        // newer Claude Code: no cch, the stamp only in the version tail
        let newer = |v: &str| format!("x-anthropic-billing-header: cc_version=2.1.220.{v};  cc_entrypoint=cli;You are");
        assert_eq!(system_of(json!(newer("473"))), system_of(json!(newer("9c1"))));
        assert!(system_of(json!(newer("473"))).to_string().contains("cc_version=2.1.220.fff;"));
    }

    #[test]
    fn a_plain_version_is_kept() {
        let text = "x-anthropic-billing-header: cc_version=2.1.220; cc_entrypoint=cli;You are";
        assert_eq!(system_of(json!(text)), json!(text));
    }

    #[test]
    fn string_system_is_pinned() {
        let text = billing_header("bf4", "e4157") + "You are a Claude agent.";
        assert_eq!(
            system_of(json!(text)),
            json!("x-anthropic-billing-header: cc_version=2.1.170.fff; cc_entrypoint=sdk-cli; cch=fffff;You are a Claude agent.")
        );
    }

    #[test]
    fn only_at_the_start_of_the_system_prompt() {
        let later = format!("Hello.\n{}", billing_header("bf4", "e4157"));
        assert_eq!(system_of(json!(later.clone())), json!(later));
        // a header in a user message is not pinned
        let user = billing_header("bf4", "e4157");
        let req = json!({"messages": [{"role": "user", "content": user.clone()}]});
        let (msgs, _, _) = anthropic_to_messages(&req, true, false).unwrap();
        assert_eq!(msgs[0]["content"], json!(user));
        let plain = "You are a helpful assistant. cch=abc; cc_version=1.2.3.4;";
        assert_eq!(system_of(json!(plain)), json!(plain));
    }

    #[test]
    fn billing_stamp_bounds() {
        let long_stamp = format!("x-anthropic-billing-header: cch={};", "a".repeat(17) + "You are");
        assert_eq!(system_of(json!(long_stamp.clone())), json!(long_stamp));
        let far = format!("x-anthropic-billing-header: {} cch=abcde;You are", "x".repeat(160));
        assert_eq!(system_of(json!(far.clone())), json!(far));
        let unterminated = "x-anthropic-billing-header: cc_version=2.1.170.bf4 cch=abcde";
        assert_eq!(system_of(json!(unterminated)), json!(unterminated));
    }

    // ----------------------------------------------------------- place_late_system

    #[test]
    fn a_late_system_message_becomes_a_user_turn_in_place() {
        let req = json!({"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "developer", "content": "Start every answer with OK."},
            {"role": "user", "content": "3+3?"}
        ]});
        let (messages, _, _) = openai_to_messages(&req, false).unwrap();
        let roles: Vec<&str> = messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "user", "user"]);
        assert_eq!(messages[3]["content"], json!("Start every answer with OK."));
    }

    #[test]
    fn a_late_system_keeps_its_role_where_the_template_takes_one_anywhere() {
        let req = json!({"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "system", "content": "Start every answer with OK."},
            {"role": "user", "content": "3+3?"}
        ]});
        let (messages, _, _) = openai_to_messages(&req, true).unwrap();
        let roles: Vec<&str> = messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "system", "user"]);
    }

    #[test]
    fn a_late_system_holding_a_picture_is_the_users_even_when_kept() {
        let req = json!({"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "system", "content": [
                {"type": "text", "text": "The screen now:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
            ]}
        ]});
        let (messages, _, _) = openai_to_messages(&req, true).unwrap();
        let roles: Vec<&str> = messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, vec!["system", "user"]);
    }

    // ----------------------------------------------------------- tool-result ordering

    fn history() -> Value {
        json!([
            {"role": "user", "content": "Read a.txt and b.txt."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.txt\"}"}},
                {"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"b.txt\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_b", "content": "RESULT_FROM_B"},
            {"role": "tool", "tool_call_id": "call_a", "content": "RESULT_FROM_A"}
        ])
    }

    fn normalized(messages: Value) -> Vec<Value> {
        openai_to_messages(&json!({"messages": messages}), false).unwrap().0
    }

    #[test]
    fn reversed_results_of_the_same_function_follow_call_ids() {
        let raw = history();
        let messages = normalized(raw);
        let contents: Vec<Value> = messages[2..].iter().map(|m| m["content"].clone()).collect();
        assert_eq!(contents, vec![json!("RESULT_FROM_A"), json!("RESULT_FROM_B")]);
        // the private _call_id keys are gone from the tool messages and the calls
        for m in &messages[2..] {
            let keys: Vec<&String> = m.as_object().unwrap().keys().collect();
            assert_eq!(keys, vec!["role", "content"]);
        }
        for c in messages[1]["tool_calls"].as_array().unwrap() {
            let keys: Vec<&String> = c.as_object().unwrap().keys().collect();
            assert_eq!(keys, vec!["function"]);
        }
    }

    #[test]
    fn ambiguous_or_incomplete_ids_preserve_received_order() {
        // a result with no matching call keeps the received order
        let mut raw = history();
        raw[2]["tool_call_id"] = json!("unknown");
        let messages = normalized(raw.clone());
        let contents: Vec<Value> = messages[2..].iter().map(|m| m["content"].clone()).collect();
        assert_eq!(contents, vec![raw[2]["content"].clone(), raw[3]["content"].clone()]);

        // a duplicate call id is ambiguous, order preserved
        let mut raw = history();
        raw[1]["tool_calls"][1]["id"] = json!("call_a");
        let messages = normalized(raw.clone());
        let contents: Vec<Value> = messages[2..].iter().map(|m| m["content"].clone()).collect();
        assert_eq!(contents, vec![raw[2]["content"].clone(), raw[3]["content"].clone()]);

        // an empty id is not a usable key
        let mut raw = history();
        raw[2]["tool_call_id"] = json!("");
        let messages = normalized(raw.clone());
        let contents: Vec<Value> = messages[2..].iter().map(|m| m["content"].clone()).collect();
        assert_eq!(contents, vec![raw[2]["content"].clone(), raw[3]["content"].clone()]);
    }

    #[test]
    fn each_tool_run_is_scoped_to_its_assistant_turn() {
        let mut raw = history();
        raw.as_array_mut().unwrap().extend(history().as_array().unwrap().clone());
        let messages = normalized(raw);
        let contents: Vec<Value> = messages
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].clone())
            .collect();
        assert_eq!(
            contents,
            vec![json!("RESULT_FROM_A"), json!("RESULT_FROM_B"), json!("RESULT_FROM_A"), json!("RESULT_FROM_B")]
        );

        // an intervening message breaks the run: the second run has no assistant, order preserved
        let mut raw = history();
        raw.as_array_mut().unwrap().insert(2, json!({"role": "user", "content": "intervening message"}));
        let messages = normalized(raw);
        let contents: Vec<Value> = messages
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].clone())
            .collect();
        assert_eq!(contents, vec![json!("RESULT_FROM_B"), json!("RESULT_FROM_A")]);
    }

    // ----------------------------------------------------------- validation

    #[test]
    fn openai_malformed_inputs_raise() {
        let bad_reqs = vec![
            json!({"messages": [{"content": "missing role"}]}),
            json!({"messages": [{"role": null, "content": "null role"}]}),
            json!({"messages": [{"role": 123, "content": "int role"}]}),
            json!({"messages": [{"role": "user", "content": 12345}]}),
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": 42}]}]}),
            json!({"messages": [{"role": "assistant", "content": "hi", "reasoning_content": 99}]}),
            json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "not-a-dict"}),
            json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": [1, 2]}),
            json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": 42}),
            json!({"messages": [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": 123, "arguments": "{}"}}]}]}),
        ];
        for req in bad_reqs {
            assert!(openai_to_messages(&req, false).is_err(), "expected an error for {req}");
        }
    }

    #[test]
    fn anthropic_malformed_inputs_raise() {
        let bad_reqs = vec![
            json!({"messages": [{"content": "missing role"}]}),
            json!({"messages": [{"role": "", "content": "empty role"}]}),
            json!({"messages": [{"role": "user", "content": 123}]}),
            json!({"messages": [{"role": "user", "content": ["not-a-dict"]}]}),
            json!({"messages": [{"role": "user", "content": [123]}]}),
            json!({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": 123}]}]}),
            json!({"messages": [{"role": "assistant", "content": [{"type": "tool_use", "name": null, "input": {}}]}]}),
            json!({"system": 123, "messages": [{"role": "user", "content": "hi"}]}),
        ];
        for req in bad_reqs {
            assert!(anthropic_to_messages(&req, true, false).is_err(), "expected an error for {req}");
        }
    }

    #[test]
    fn non_dict_tool_properties_raise() {
        for bad in [json!(["a"]), json!("foo"), json!(true)] {
            let req = json!({"messages": [{"role": "user", "content": "hi"}],
                             "tools": [{"type": "function", "function": {
                                 "name": "f", "parameters": {"type": "object", "properties": bad.clone()}}}]});
            assert!(openai_to_messages(&req, false).is_err(), "openai properties {bad}");
            let req = json!({"messages": [{"role": "user", "content": "hi"}],
                             "tools": [{"name": "f", "input_schema": {
                                 "type": "object", "properties": bad.clone()}}]});
            assert!(anthropic_to_messages(&req, true, false).is_err(), "anthropic properties {bad}");
        }
    }

    #[test]
    fn anthropic_null_thinking_and_non_dict_tool_args_normalize() {
        // thinking: null must not crash; a non-dict tool_use input normalises to {"arguments": value}
        let msgs = anthropic_to_messages(&json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": null},
                {"type": "tool_use", "id": "t1", "name": "f", "input": [1, 2, 3]}
            ]}
        ]}), true, false)
        .unwrap()
        .0;
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], json!({"arguments": [1, 2, 3]}));
    }

    #[test]
    fn openai_nondict_tool_call_arguments_normalize() {
        for (raw_args, expected) in [
            (json!("[1, 2]"), json!({"arguments": [1, 2]})),
            (json!("123"), json!({"arguments": 123})),
            (json!([1, 2]), json!({"arguments": [1, 2]})),
            (json!(false), json!({"arguments": false})),
            (json!(null), json!({})),
            (json!(""), json!({})),
        ] {
            let msgs = openai_to_messages(&json!({"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": raw_args.clone()}}]}
            ]}), false)
            .unwrap()
            .0;
            assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], expected, "raw_args {raw_args}");
        }
    }

    #[test]
    fn an_unparsable_tool_call_in_history_is_kept_as_written() {
        let cut = "{\"path\": \"dungeon.html\", \"content\": \"<html>unterminated";
        let msgs = openai_to_messages(&json!({"messages": [
            {"role": "user", "content": "write it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "write", "arguments": cut}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "arguments are not valid JSON"}
        ]}), false)
        .unwrap()
        .0;
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], json!({"arguments": cut}));
    }

    // ----------------------------------------------------------- reasoning enabled

    fn openai_kw(req: Value) -> Value {
        openai_to_messages(&req, false).unwrap().2
    }

    #[test]
    fn reasoning_disabled_turns_thinking_off() {
        let messages = json!([{"role": "user", "content": "answer in one word"}]);
        let kw = openai_kw(json!({"messages": messages.clone(), "reasoning": {"enabled": false}}));
        assert_eq!(kw, json!({"enable_thinking": false}));

        // enabled true leaves the route default
        let kw = openai_kw(json!({"messages": messages.clone(), "reasoning": {"enabled": true}}));
        assert!(kw.get("enable_thinking").is_none());

        // an effort alongside disabled stays off
        let kw = openai_kw(json!({"messages": messages.clone(), "reasoning": {"enabled": false, "effort": "low"}}));
        assert_eq!(kw.get("enable_thinking"), Some(&json!(false)));

        // a non-dict reasoning is untouched
        let kw = openai_kw(json!({"messages": messages.clone(), "reasoning": "high"}));
        assert!(kw.get("enable_thinking").is_none());
    }

    #[test]
    fn top_level_enable_thinking_false_turns_thinking_off() {
        let messages = json!([{"role": "user", "content": "answer in one word"}]);
        let kw = openai_kw(json!({"messages": messages.clone(), "enable_thinking": false}));
        assert_eq!(kw, json!({"enable_thinking": false}));

        // it beats an effort
        let kw = openai_kw(json!({"messages": messages.clone(), "enable_thinking": false, "reasoning_effort": "high"}));
        assert_eq!(kw, json!({"enable_thinking": false}));

        // true leaves the route default
        let kw = openai_kw(json!({"messages": messages, "enable_thinking": true}));
        assert!(kw.get("enable_thinking").is_none());
    }

    // ----------------------------------------------------------- deferred tools

    fn eager_deferred() -> Value {
        json!([
            {"name": "Read", "defer_loading": false},
            {"name": "ToolSearch"},
            {"name": "TaskCreate", "description": "Create a task", "defer_loading": true,
             "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}}},
            {"name": "TaskUpdate", "description": "Update a task", "defer_loading": true}
        ])
    }

    fn tool_ref(name: impl Into<Value>) -> Value {
        json!({"type": "tool_reference", "tool_name": name.into()})
    }

    fn deferred_result(parts: Value) -> Value {
        json!([
            {"role": "user", "content": "Add a task and start it."},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "c1", "name": "ToolSearch", "input": {"query": "tasks"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": parts}]}
        ])
    }

    #[test]
    fn references_only_expand_deferred_names_and_keep_surrounding_parts() {
        let parts = json!([
            {"type": "text", "text": "before"},
            tool_ref("Read"), tool_ref("missing"), tool_ref(json!([])), tool_ref("TaskCreate"),
            {"type": "image", "source": {"type": "url", "url": "https://example.org/a.png"}},
            tool_ref("TaskUpdate"),
            {"type": "text", "text": "after"}
        ]);
        let req = json!({"messages": deferred_result(parts.clone()), "tools": eager_deferred()});
        let (messages, tools, _) = anthropic_to_messages(&req, true, false).unwrap();
        let content = messages[messages.len() - 1]["content"].clone();
        let kinds: Vec<&str> = content.as_array().unwrap().iter().map(|p| p["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, vec!["text", "text", "image", "text", "text"]);
        assert_eq!(content[0], parts[0]);
        assert_eq!(*content.as_array().unwrap().last().unwrap(), parts[7]);
        let tool_list = tools.list.unwrap();
        // the references expand to the deferred definitions in result order
        assert_eq!(serde_json::from_str::<Value>(content[1]["text"].as_str().unwrap()).unwrap(), json!([tool_list[2]]));
        assert_eq!(serde_json::from_str::<Value>(content[3]["text"].as_str().unwrap()).unwrap(), json!([tool_list[3]]));
    }

    #[test]
    fn references_expand_in_result_order() {
        let parts = json!([tool_ref("TaskUpdate"), tool_ref("TaskCreate")]);
        let req = json!({"messages": deferred_result(parts), "tools": eager_deferred()});
        let (messages, tools, _) = anthropic_to_messages(&req, true, false).unwrap();
        let content = messages[messages.len() - 1]["content"].clone();
        let tool_list = tools.list.unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(content.as_str().unwrap()).unwrap(),
            json!([tool_list[3], tool_list[2]])
        );
    }

    #[test]
    fn repeated_references_share_one_expansion_limit_across_results() {
        let deferred = vec![json!({"name": "TaskCreate", "description": "Create a task", "defer_loading": true,
                                   "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}}})];
        let ref_content = json!([tool_ref("TaskCreate")]);
        // measure one expansion's size
        let mut probe = DeferredTools::new(&deferred);
        let expanded = probe.result(&ref_content).unwrap();
        let size = expanded.as_str().unwrap().len() as i64;
        // a budget of exactly one expansion: the first result fits, the second overflows
        let mut dt = DeferredTools::with_budget(&deferred, size);
        assert!(dt.result(&ref_content).is_ok());
        let err = dt.result(&ref_content).unwrap_err();
        assert!(err.contains("tool_reference"), "unexpected error: {err}");
    }
}
