mod tests {
    use super::super::*;
    use serde_json::json;

    /// A one-model config from a raw model-entry object, for unit-testing config resolution
    /// without hand-building the whole `Config`.
    fn model_from(entry: &str) -> ConfiguredModel {
        let config =
            from_text(&format!("{{ \"models\": [ {entry} ] }}"), Path::new("/srv")).unwrap();
        config.models.into_iter().next().unwrap()
    }

    /// A fresh temp directory for one vision test, so parallel tests never share a pack or sidecar.
    fn vision_test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("basalt_rs_config_vision_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn vision_card_of_is_the_sidecar_card_or_nothing() {
        assert_eq!(vision_card_of(&model_from(r#"{ "model": "/srv/q.basalt" }"#)), None);
        assert_eq!(
            vision_card_of(&model_from(r#"{ "model": "/srv/q.basalt", "vision": "off" }"#)),
            None
        );
        assert_eq!(
            vision_card_of(&model_from(r#"{ "model": "/srv/q.basalt", "vision": "cpu" }"#)),
            None
        );
        assert_eq!(
            vision_card_of(&model_from(r#"{ "model": "/srv/q.basalt", "vision": "dynamic" }"#)),
            None
        );
        assert_eq!(
            vision_card_of(&model_from(r#"{ "model": "/srv/q.basalt", "vision": "0" }"#)),
            Some(0)
        );
        assert_eq!(
            vision_card_of(&model_from(r#"{ "model": "/srv/q.basalt", "vision": "2" }"#)),
            Some(2)
        );
    }

    #[test]
    fn vision_plan_dispatches_off_and_dynamic_and_refuses_a_bad_mode() {
        let engine = Path::new("/srv/bin/basalt");
        // An absent or "off" setting carries no encoder.
        assert!(matches!(
            vision_plan(&model_from(r#"{ "model": "/srv/q.basalt" }"#), engine),
            Ok(VisionPlan::Off)
        ));
        assert!(matches!(
            vision_plan(&model_from(r#"{ "model": "/srv/q.basalt", "vision": "off" }"#), engine),
            Ok(VisionPlan::Off)
        ));
        // "dynamic" encodes over the engine's own pipe; no sidecar is resolved, so no pack is read.
        assert!(matches!(
            vision_plan(
                &model_from(r#"{ "model": "/srv/q.basalt", "vision": "dynamic" }"#),
                engine
            ),
            Ok(VisionPlan::Dynamic)
        ));
        // A mode that is neither a known word nor a GPU number is refused before any engine starts.
        assert!(vision_plan(
            &model_from(r#"{ "model": "/srv/q.basalt", "vision": "bogus" }"#),
            engine
        )
        .is_err());
    }

    #[test]
    fn a_cpu_vision_resolves_a_sidecar_over_the_model_pack() {
        let dir = vision_test_dir("sidecar_cpu");
        let pack = crate::model_file::tests::write_pack(&dir, &[("vision/mmproj", b"projector")]);
        let side = dir.join("basalt-vision");
        std::fs::write(&side, b"#!/bin/sh\n").unwrap();
        let model = model_from(&format!(
            r#"{{ "model": "{}", "vision": "cpu", "vision-exe": "{}" }}"#,
            pack.display(),
            side.display()
        ));
        let plan = vision_plan(&model, Path::new("/srv/bin/basalt")).expect("a resolvable sidecar");
        let spec = match plan {
            VisionPlan::Sidecar(spec) => spec,
            VisionPlan::Off => panic!("cpu vision must build an encoder"),
            VisionPlan::Dynamic => panic!("cpu vision must not use the engine's own encoder"),
        };
        assert_eq!(spec.args[0], side.display().to_string());
        assert_eq!(spec.args[1], "--model");
        assert_eq!(spec.args[2], model.pack.display().to_string());
        assert!(
            !spec.args.contains(&"--gpu".to_string()),
            "cpu runs the sidecar without --gpu"
        );
        assert!(spec.env.is_some(), "the sidecar carries a resolved environment");
    }

    #[test]
    fn a_numbered_vision_pins_its_sidecar_to_that_card() {
        let dir = vision_test_dir("sidecar_gpu");
        let pack = crate::model_file::tests::write_pack(&dir, &[("vision/mmproj", b"projector")]);
        let side = dir.join("basalt-vision");
        std::fs::write(&side, b"#!/bin/sh\n").unwrap();
        let model = model_from(&format!(
            r#"{{ "model": "{}", "vision": "0", "vision-exe": "{}" }}"#,
            pack.display(),
            side.display()
        ));
        let plan = vision_plan(&model, Path::new("/srv/bin/basalt")).expect("a resolvable sidecar");
        let spec = match plan {
            VisionPlan::Sidecar(spec) => spec,
            VisionPlan::Off | VisionPlan::Dynamic => panic!("a numbered vision must build a sidecar"),
        };
        assert!(
            spec.args.contains(&"--gpu".to_string()),
            "a numbered mode runs --gpu"
        );
        let env = spec.env.expect("the sidecar carries a resolved environment");
        assert_eq!(env.get("CUDA_VISIBLE_DEVICES").map(String::as_str), Some("0"));
        assert_eq!(
            env.get("CUDA_DEVICE_ORDER").map(String::as_str),
            Some("PCI_BUS_ID")
        );
    }

    #[test]
    fn a_model_without_a_projector_is_refused_before_any_engine_starts() {
        let dir = vision_test_dir("no_projector");
        // A pack with no vision/mmproj section: the sidecar would have nothing to open.
        let pack = crate::model_file::tests::write_pack(&dir, &[("meta", b"{}")]);
        let model = model_from(&format!(r#"{{ "model": "{}", "vision": "cpu" }}"#, pack.display()));
        let err = vision_plan(&model, Path::new("/srv/bin/basalt")).unwrap_err();
        assert!(err.contains("no vision projector"), "unexpected error: {err}");
    }

    #[test]
    fn a_missing_sidecar_binary_is_refused() {
        let dir = vision_test_dir("missing_sidecar");
        let pack = crate::model_file::tests::write_pack(&dir, &[("vision/mmproj", b"projector")]);
        let model = model_from(&format!(
            r#"{{ "model": "{}", "vision": "cpu", "vision-exe": "{}" }}"#,
            pack.display(),
            dir.join("no-such-sidecar").display()
        ));
        let err = vision_plan(&model, Path::new("/srv/bin/basalt")).unwrap_err();
        assert!(err.contains("not found"), "unexpected error: {err}");
    }

    #[test]
    fn strips_line_and_block_comments_outside_strings() {
        let source = "{\n // a line comment\n \"a\": 1 /* inline */\n}";
        let parsed: Value = serde_json::from_str(&strip_jsonc_comments(source)).unwrap();
        assert_eq!(parsed["a"], 1);
    }

    #[test]
    fn preserves_comment_markers_inside_strings() {
        let source = r#"{"path": "models/x.basalt", "note": "a // not a comment"}"#;
        let parsed: Value = serde_json::from_str(&strip_jsonc_comments(source)).unwrap();
        assert_eq!(parsed["path"], "models/x.basalt");
        assert_eq!(parsed["note"], "a // not a comment");
    }

    #[test]
    fn resolves_relative_model_paths_against_the_config_dir() {
        let config = from_text(
            r#"{ "version": 2, "models": [ { "model": "models/q4.basalt", "alias": "qwen4" } ] }"#,
            Path::new("/srv/basalt"),
        )
        .unwrap();
        assert_eq!(
            config.models[0].pack,
            PathBuf::from("/srv/basalt/models/q4.basalt")
        );
        assert_eq!(config.models[0].model_name, "qwen4");
        assert_eq!(config.version, 2);
    }

    #[test]
    fn model_name_falls_back_to_the_pack_file_stem() {
        let config = from_text(r#"{ "models": [ { "model": "/srv/qwen4.basalt" } ] }"#, Path::new("/srv"))
            .unwrap();
        assert_eq!(config.models[0].model_name, "qwen4");
    }

    #[test]
    fn a_config_with_no_models_is_rejected() {
        assert!(from_text(r#"{ "version": 2 }"#, Path::new("/srv")).is_err());
    }

    #[test]
    fn engine_args_maps_keys_to_flags_and_keeps_alias_off_the_command_line() {
        let config = from_text(
            r#"{
                 "engine": { "spec": 4, "resident-experts": true },
                 "models": [ { "model": "/srv/q4.basalt", "alias": "qwen4", "gpu": 0, "vision": "dynamic" } ]
               }"#,
            Path::new("/srv"),
        )
        .unwrap();

        let args = engine_args(&config.models[0], &config.engine).unwrap();
        assert_eq!(args[0], "--model");
        assert_eq!(args[1], "/srv/q4.basalt");
        assert!(args.windows(2).any(|w| w[0] == "--spec" && w[1] == "4"));
        assert!(args.contains(&"--resident-experts".to_string()));
        assert!(!args.contains(&"qwen4".to_string()), "alias must not reach the engine");
        assert!(args.contains(&"--vision".to_string()));
        assert!(args.windows(2).any(|w| w[0] == "--gpu" && w[1] == "0"));
        assert!(args.windows(2).any(|w| w[0] == "--grammar" && w[1] == "on"));
    }

    #[test]
    fn a_model_entry_overrides_a_shared_engine_key() {
        let config = from_text(
            r#"{
                 "engine": { "spec": 4 },
                 "models": [ { "model": "/srv/q4.basalt", "spec": 8 } ]
               }"#,
            Path::new("/srv"),
        )
        .unwrap();

        let args = engine_args(&config.models[0], &config.engine).unwrap();
        assert!(args.windows(2).any(|w| w[0] == "--spec" && w[1] == "8"));
        assert!(!args.windows(2).any(|w| w[0] == "--spec" && w[1] == "4"));
        assert_eq!(args.iter().filter(|a| *a == "--spec").count(), 1);
    }

    #[test]
    fn push_engine_word_handles_scalars_bools_and_integer_lists() {
        let mut words = Vec::new();
        push_engine_word(&mut words, "spec", &json!(4)).unwrap();
        push_engine_word(&mut words, "resident_experts", &json!(true)).unwrap();
        push_engine_word(&mut words, "off_switch", &json!(false)).unwrap();
        push_engine_word(&mut words, "layers", &json!([1, 2, 3])).unwrap();

        assert!(words.windows(2).any(|w| w[0] == "--spec" && w[1] == "4"));
        assert!(words.contains(&"--resident-experts".to_string()));
        assert!(!words.contains(&"--off-switch".to_string()), "a false switch is omitted");
        assert!(words.windows(2).any(|w| w[0] == "--layers" && w[1] == "1,2,3"));
    }

    #[test]
    fn push_engine_word_rejects_nested_structures() {
        let mut words = Vec::new();
        assert!(push_engine_word(&mut words, "obj", &json!({ "a": 1 })).is_err());
        assert!(push_engine_word(&mut words, "list", &json!(["x", "y"])).is_err());
    }

    #[test]
    fn default_conversation_dir_only_when_a_disk_tier_is_configured() {
        let with_disk = vec![
            "--conversation-cache-disk-mib".to_string(),
            "512".to_string(),
        ];
        assert!(wants_default_conversation_dir(&with_disk));

        let zero_disk = vec![
            "--conversation-cache-disk-mib".to_string(),
            "0".to_string(),
        ];
        assert!(!wants_default_conversation_dir(&zero_disk));

        let explicit_dir = vec![
            "--conversation-cache-disk-mib".to_string(),
            "512".to_string(),
            "--conversation-cache-dir".to_string(),
            "/srv/conv".to_string(),
        ];
        assert!(!wants_default_conversation_dir(&explicit_dir));
    }

    #[test]
    fn engine_entries_keep_config_order_despite_server_side_key_removal() {
        let raw = r#"{
  "version": 2,
  "models": [
    {
      "model": "models/q.basalt",
      "alias": "qwen4",
      "gpu": "0",
      "max-context": 262144,
      "kv": "int8",
      "kv-resident": 32768,
      "resident-experts": true,
      "vision": "dynamic",
      "spec": 4,
      "ple-io": "direct",
      "expert-profile-save": "q.prof"
    }
  ],
  "engine": {
    "release-vram-commit": true,
    "vram-reserve-mib": 600
  }
}"#;
        let config = from_text(raw, Path::new("/srv")).unwrap();
        let entry_keys: Vec<&str> = config.models[0].engine_entries.keys().map(String::as_str).collect();
        assert_eq!(
            entry_keys,
            vec![
                "max-context",
                "kv",
                "kv-resident",
                "resident-experts",
                "spec",
                "ple-io",
                "expert-profile-save"
            ],
            "removing server-side keys must not reorder the engine flags (Map::remove is a swap-remove)"
        );
    }
}

mod sampling_tests {
    use super::super::*;
    use serde_json::json;

    fn req(v: serde_json::Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }
    fn ok(v: serde_json::Value) {
        assert!(checked_sampling(&req(v.clone())).is_ok(), "expected a pass for {v}");
    }
    fn err(v: serde_json::Value) -> String {
        match checked_sampling(&req(v.clone())) {
            Ok(()) => panic!("expected a refusal for {v}"),
            Err(message) => message,
        }
    }

    // test_thinking_temperature.py::test_out_of_range_is_refused
    #[test]
    fn thinking_temperature_out_of_range_is_refused() {
        assert!(err(json!({"thinking_temperature": -1})).starts_with("thinking_temperature: expected"));
        ok(json!({"thinking_temperature": 0}));
        ok(json!({"thinking_temperature": 0.9}));
    }

    // test_think_close_seq_valid_and_invalid
    #[test]
    fn think_close_valid_values_pass() {
        ok(json!({"think_close": -1}));
        ok(json!({"think_close": 0}));
        ok(json!({"think_close": 2147483647})); // 2^31 - 1
        ok(json!({"think_close_seq": "623,411,30"}));
        ok(json!({"think_close_seq": "1,2,3,4"}));
        ok(json!({"think_close_seq": "0,2147483647"}));
    }

    #[test]
    fn think_close_invalid_values_are_refused() {
        for bad in [json!(-2), json!("100"), json!(true), json!(1.5), json!(2147483648i64)] {
            let message = err(json!({"think_close": bad.clone()}));
            assert!(message.starts_with("think_close: expected"), "{bad} -> {message}");
        }
    }

    #[test]
    fn think_close_seq_invalid_values_are_refused() {
        for bad in [
            json!("1,2,3,4,5"),
            json!("-1"),
            json!("2147483648"),
            json!("1,2147483648"),
            json!([100, 200]),
            json!(100),
            json!("100 200"),
            json!(""),
        ] {
            let message = err(json!({"think_close_seq": bad.clone()}));
            assert!(message.starts_with("think_close_seq: expected"), "{bad} -> {message}");
        }
    }

    // a field left out or null takes the defaults
    #[test]
    fn null_and_absent_fields_pass() {
        ok(json!({}));
        ok(json!({"temperature": null, "think_close": null, "think_close_seq": null}));
    }

    // the range table: a few representative keys across the converters
    #[test]
    fn sampling_key_ranges_are_enforced() {
        // top_p: 0 < top_p <= 1
        assert!(err(json!({"top_p": 0})).starts_with("top_p: expected"));
        assert!(err(json!({"top_p": 1.5})).starts_with("top_p: expected"));
        ok(json!({"top_p": 1}));
        ok(json!({"top_p": 0.5}));
        // top_k: an integer >= -1
        assert!(err(json!({"top_k": -2})).starts_with("top_k: expected"));
        ok(json!({"top_k": -1}));
        ok(json!({"top_k": 40}));
        // repetition_penalty: a number > 0
        assert!(err(json!({"repetition_penalty": 0})).starts_with("repetition_penalty: expected"));
        ok(json!({"repetition_penalty": 1.1}));
        // penalty_last_n: an integer 0..4096
        assert!(err(json!({"penalty_last_n": 4097})).starts_with("penalty_last_n: expected"));
        ok(json!({"penalty_last_n": 4096}));
        // seed: an integer (a non-whole float is refused)
        assert!(err(json!({"seed": 1.5})).starts_with("seed: expected"));
        ok(json!({"seed": 12345}));
    }

    // the special checks
    #[test]
    fn relaxed_drafting_takes_false_or_a_number_0_to_1() {
        ok(json!({"relaxed_drafting": false}));
        ok(json!({"relaxed_drafting": 0.5}));
        ok(json!({"relaxed_drafting": 0}));
        assert!(err(json!({"relaxed_drafting": 2})).starts_with("relaxed_drafting: expected"));
        assert!(err(json!({"relaxed_drafting": true})).starts_with("relaxed_drafting: expected"));
    }

    #[test]
    fn script_filter_takes_one_of_four_names() {
        for good in ["off", "auto", "ban-cjk", "ban-latin"] {
            ok(json!({"script_filter": good}));
        }
        assert!(err(json!({"script_filter": "bogus"})).starts_with("script_filter: expected"));
        assert!(err(json!({"script_filter": 5})).starts_with("script_filter: expected"));
    }

    #[test]
    fn mirostat_above_zero_is_refused() {
        ok(json!({"mirostat": 0}));
        ok(json!({"mirostat": -1}));
        assert!(err(json!({"mirostat": 2})).starts_with("mirostat: not supported"));
    }

    #[test]
    fn samplers_order_takes_only_the_default() {
        // the default by names, and by koboldcpp enum indices
        ok(json!({"samplers_order": ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"]}));
        ok(json!({"samplers_order": [6, 0, 1, 3, 4, 2, 5]}));
        // a non-default order is refused, whether by names or indices
        assert!(
            err(json!({"samplers_order": ["top_k", "top_a", "top_p", "tfs", "typical", "temp", "rep_pen"]}))
                .starts_with("samplers_order: only")
        );
        assert!(err(json!({"samplers_order": [0, 1, 2, 3, 4, 5, 6]})).starts_with("samplers_order: only"));
        assert!(err(json!({"samplers_order": []})).starts_with("samplers_order: only"));
    }

    #[test]
    fn rep_pen_slope_is_ignored_not_refused() {
        ok(json!({"rep_pen_slope": 0}));
        ok(json!({"rep_pen_slope": 1}));
        ok(json!({"rep_pen_slope": 0.5})); // warns, but passes
    }

    // more_samplers_on
    #[test]
    fn more_samplers_lists_what_the_request_switches_on() {
        assert!(more_samplers_on(&req(json!({}))).is_empty());
        assert_eq!(more_samplers_on(&req(json!({"tfs": 0.5}))), vec!["tfs"]);
        assert_eq!(more_samplers_on(&req(json!({"tfs": 0.0}))), Vec::<String>::new()); // 0 or 1 = off
        assert_eq!(more_samplers_on(&req(json!({"tfs": 1.0}))), Vec::<String>::new());
        assert_eq!(more_samplers_on(&req(json!({"top_a": 0.2}))), vec!["top_a"]);
        // table order: tfs, typical, top_a, ...
        assert_eq!(
            more_samplers_on(&req(json!({"top_a": 0.2, "tfs": 0.5, "typical": 0.5}))),
            vec!["tfs", "typical", "top_a"]
        );
    }

    #[test]
    fn dynatemp_min_is_on_when_it_differs_from_max() {
        // equal: off
        assert!(more_samplers_on(&req(json!({"dynatemp_min": 0.5, "dynatemp_max": 0.5}))).is_empty());
        // differing: dynatemp_min on
        assert_eq!(
            more_samplers_on(&req(json!({"dynatemp_min": 0.3, "dynatemp_max": 0.7}))),
            vec!["dynatemp_min"]
        );
        // differing plus another sampler: dynatemp_min lands at its table position (Python's insert past the end
        // appends), so top_a (earlier in the table) stays first
        assert_eq!(
            more_samplers_on(&req(json!({"dynatemp_min": 0.3, "dynatemp_max": 0.7, "top_a": 0.2}))),
            vec!["top_a", "dynatemp_min"]
        );
    }

    // ─── sampling_defaults_from_config / unfiltered_penalty / sampling_items ───

    fn defaults(v: serde_json::Value) -> Result<Map<String, Value>, String> {
        sampling_defaults_from_config(&req(v))
    }

    // test_config.py::test_top_k_minus_one_is_off_and_the_message_says_so + test_the_model_file_check_is_the_same
    #[test]
    fn a_bad_model_file_top_k_names_the_key_and_the_rule() {
        let message = defaults(json!({"sampling": {"top_k": -2}})).unwrap_err();
        assert!(message.contains("sampling.top_k=-2: expected an integer >= -1 (0 or -1 = off"), "{message}");
        let message = defaults(json!({"sampling": {"top_k": -5}})).unwrap_err();
        assert!(message.contains("sampling.top_k=-5"), "{message}");
    }

    #[test]
    fn a_good_model_file_top_k_passes_through_converted() {
        let out = defaults(json!({"sampling": {"top_k": 100}})).unwrap();
        assert_eq!(out.get("top_k").and_then(|v| v.as_i64()), Some(100));
    }

    // test_config.py::test_top_k_zero_in_the_model_file_means_no_cut
    #[test]
    fn top_k_zero_in_the_model_file_is_left_out() {
        let out = defaults(json!({"sampling": {"top_k": 0, "temperature": 1.0}})).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out.get("temperature").and_then(|v| v.as_f64()), Some(1.0));
    }

    #[test]
    fn null_values_and_unknown_keys_are_left_out() {
        let out = defaults(json!({"sampling": {"temperature": null, "bogus": 5}})).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn experimental_speed_projection_must_be_a_bool() {
        let out = defaults(json!({"sampling": {"experimental_speed_projection": true}})).unwrap();
        assert_eq!(out.get("experimental_speed_projection"), Some(&json!(true)));
        let message = defaults(json!({"sampling": {"experimental_speed_projection": 1}})).unwrap_err();
        assert!(message.contains("expected true or false"), "{message}");
    }

    // test_config.py::test_unfiltered_penalty
    #[test]
    fn unfiltered_penalty_needs_a_penalty_with_nothing_else_filtering() {
        let base = json!({"temperature": 1, "repetition_penalty": 1.1, "penalty_last_n": 128, "top_k": -1});
        assert!(unfiltered_penalty(&req(base.clone())));
        for change in [
            json!({"top_k": 40}),
            json!({"top_p": 0.95}),
            json!({"min_p": 0.1}),
            json!({"temperature": 0}),
            json!({"repetition_penalty": 1}),
            json!({"penalty_last_n": 0}),
        ] {
            let mut merged = req(base.clone());
            for (k, v) in change.as_object().unwrap() {
                merged.insert(k.clone(), v.clone());
            }
            assert!(!unfiltered_penalty(&merged), "{change} should filter");
        }
    }

    // test_config.py::test_startup_items_leave_out_what_changes_nothing
    #[test]
    fn sampling_items_use_short_names_and_drop_what_changes_nothing() {
        let items = sampling_items(&req(json!({"temperature": 0.8, "top_k": 20, "top_p": 0.9, "min_p": 0.0,
                                             "presence_penalty": 0.0, "repetition_penalty": 1.0})));
        assert_eq!(items, vec!["temp=0.8", "top_k=20", "top_p=0.9"]);
        assert_eq!(sampling_items(&req(json!({"top_k": 0, "presence_penalty": 1.5}))), vec!["pres=1.5"]);
    }
}

mod start_line_tests {
    use super::super::*;

    fn items(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    // test_config.py::test_model_line_pads_the_name
    #[test]
    fn model_line_pads_the_name_to_the_column() {
        assert_eq!(
            model_line("Qwen", 12, &items(&["kv=int8", "ctx=8192"])),
            format!("[server] Qwen{}kv=int8 ctx=8192", " ".repeat(9))
        );
        assert_eq!(model_line("Qwen", 4, &[]), "[server] Qwen");
        // a name longer than the column is kept whole
        assert_eq!(model_line("A Very Long Name", 4, &items(&["kv=int8"])), "[server] A Very Long Name kv=int8");
    }

    // test_config.py::test_the_slot_line_shows_each_slots_reach + test_kv_pool_setting's slots_text lines
    #[test]
    fn slots_text_shows_each_slots_reach() {
        // a non-"full" KV pool reaches "up to" the context; Python's `True` and an empty string both take this branch
        assert_eq!(slots_text(8, 262144, "", None), "slots 8 \u{d7} up to 262144 ctx");
        assert_eq!(slots_text(4, 65536, "on", None), "slots 4 \u{d7} up to 65536 ctx");
        assert_eq!(slots_text(4, 65536, "300000", None), "slots 4 \u{d7} up to 65536 ctx");
        // --kv-pool full holds the whole context per slot
        assert_eq!(slots_text(4, 65536, "full", None), "slots 4 \u{d7} 65536 ctx");
        // a request above the slots appends the note
        assert_eq!(
            slots_text(4, 65536, "full", Some(8)),
            "slots 4 \u{d7} 65536 ctx (requested --max-running 8, check KV capacity with --kv-pool full)"
        );
        // a request at or below the slots, or zero, says nothing
        assert_eq!(slots_text(8, 65536, "full", Some(8)), "slots 8 \u{d7} 65536 ctx");
        assert_eq!(slots_text(8, 65536, "full", Some(0)), "slots 8 \u{d7} 65536 ctx");
    }

    // test_start_lines.py::test_spec_is_the_engine_s_window
    #[test]
    fn with_spec_replaces_spec_with_the_engine_window() {
        assert_eq!(
            with_spec(&items(&["ctx=1048576", "pool=12"]), Some(3)),
            items(&["ctx=1048576", "pool=12", "verify-window=3"])
        );
        assert_eq!(
            with_spec(&items(&["spec=7", "pool=8"]), Some(8)),
            items(&["pool=8", "verify-window=8", "requested-spec=7"])
        );
        assert_eq!(
            with_spec(&items(&["spec=7", "pool=8"]), Some(0)),
            items(&["pool=8", "verify-window=0", "requested-spec=7"])
        );
        // equal: said once
        assert_eq!(with_spec(&items(&["spec=7", "pool=8"]), Some(7)), items(&["pool=8", "verify-window=7"]));
        // an engine with no answer leaves the items exactly as they are
        assert_eq!(with_spec(&items(&["pool=8"]), None), items(&["pool=8"]));
        assert_eq!(with_spec(&items(&["spec=7", "pool=8"]), None), items(&["spec=7", "pool=8"]));
    }

    // test_start_lines.py::test_a_shared_sleep_is_said_once
    #[test]
    fn a_shared_sleep_is_said_once() {
        assert_eq!(
            shared_line(&items(&["reserve=500MiB"]), &[Some(300.0), Some(300.0)]),
            ("reserve=500MiB sleep=300s".to_string(), true)
        );
        assert_eq!(
            shared_line(&items(&["reserve=500MiB"]), &[Some(300.0), Some(60.0)]),
            ("reserve=500MiB".to_string(), false)
        );
        assert_eq!(shared_line(&items(&[]), &[None, None]), ("".to_string(), false));
        // one model says it itself
        assert_eq!(shared_line(&items(&[]), &[Some(300.0)]), ("".to_string(), false));
        // The table types --idle-sleep as float (data/flags.toml :627), and Python's `:g` prints it:
        // a fraction bare, a million seconds in the exponent form.
        assert_eq!(
            shared_line(&items(&[]), &[Some(30.5), Some(30.5)]),
            ("sleep=30.5s".to_string(), true)
        );
        assert_eq!(
            shared_line(&items(&[]), &[Some(1000000.0), Some(1000000.0)]),
            ("sleep=1e+06s".to_string(), true)
        );
    }
}

mod pure_helper_tests {
    use super::super::*;

    fn words(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    // config_name
    #[test]
    fn config_name_normalises_a_key_to_its_flag_name() {
        assert_eq!(config_name("  Max_Running  "), "max-running");
        assert_eq!(config_name("--gpu"), "gpu");
        assert_eq!(config_name("apiKey"), "apikey");
    }

    // secret_name — the engine-flag exemption is the subtle case (turn-token holds a token's number)
    #[test]
    fn a_secret_word_in_a_name_is_a_secret_unless_the_engine_uses_it() {
        assert!(secret_name("apiKey"));
        assert!(secret_name("api_key"));
        assert!(secret_name("api-key"));
        assert!(secret_name("secret"));
        assert!(!secret_name("max-running"));
        assert!(!secret_name("vision-exe"));
        // turn-token is an engine flag, so its "token" does not make it a secret
        assert!(!secret_name("turn-token"));
    }

    // without_secrets
    #[test]
    fn without_secrets_hides_every_secret_field_at_any_depth() {
        let value = serde_json::json!({
            "server": {"api-key": "sk-1", "port": 8080},
            "models": [{"name": "m", "token": "***"}],
            "plain": [1, 2]
        });
        let hidden = without_secrets(&value);
        assert_eq!(hidden["server"]["api-key"], serde_json::json!(HIDDEN));
        assert_eq!(hidden["server"]["port"], serde_json::json!(8080));
        assert_eq!(hidden["models"][0]["token"], serde_json::json!(HIDDEN));
        assert_eq!(hidden["models"][0]["name"], serde_json::json!("m"));
        assert_eq!(hidden["plain"], serde_json::json!([1, 2]));
    }

    // words_without_secrets
    #[test]
    fn words_without_secrets_hides_a_following_value_and_an_equals_value() {
        assert_eq!(
            words_without_secrets(&words(&["--api-key", "sk-1", "--other"])),
            words(&["--api-key", "(hidden)", "--other"])
        );
        assert_eq!(
            words_without_secrets(&words(&["--api-key=sk-1"])),
            words(&["--api-key=(hidden)"])
        );
        // a non-secret flag keeps its value
        assert_eq!(
            words_without_secrets(&words(&["--port", "8080"])),
            words(&["--port", "8080"])
        );
    }

    // test_grammar.py::grammar_words
    #[test]
    fn grammar_words_only_when_the_engine_has_the_flag() {
        assert_eq!(grammar_words(Some(&words(&["--kv"]))), Vec::<String>::new());
        assert_eq!(grammar_words(None), Vec::<String>::new());
        assert_eq!(grammar_words(Some(&words(&["--grammar"]))), words(&["--grammar", "on"]));
    }

    // test_config.py::test_extras
    #[test]
    fn split_engine_extras_splits_equals_forms_and_refuses_a_stray() {
        assert_eq!(
            split_engine_extras(&words(&["--kv", "int8", "--resident-experts", "--seed=3", "--x", "-1"])).unwrap(),
            words(&["--kv", "int8", "--resident-experts", "--seed", "3", "--x", "-1"])
        );
        assert_eq!(split_engine_extras(&words(&[])).unwrap(), Vec::<String>::new());
        for bad in [vec!["stray".to_string()], words(&["-1", "--x"]), words(&["--"])] {
            assert!(split_engine_extras(&bad).is_err(), "{bad:?}");
        }
    }

    // budget_count / answer_room / cost_rate / video_tokens — the argparse converters
    #[test]
    fn budget_count_is_a_whole_number_at_least_zero() {
        assert_eq!(budget_count("7").unwrap(), 7);
        assert_eq!(budget_count("0").unwrap(), 0);
        assert_eq!(budget_count("abc").unwrap_err(), "expected a whole number >= 0, not 'abc'");
        assert_eq!(budget_count("-1").unwrap_err(), "expected a whole number >= 0, not -1");
    }

    #[test]
    fn answer_room_is_auto_or_a_whole_number() {
        assert_eq!(answer_room("auto").unwrap(), AnswerRoom::Auto);
        assert_eq!(answer_room("7").unwrap(), AnswerRoom::Tokens(7));
        assert_eq!(
            answer_room("abc").unwrap_err(),
            "expected auto or a whole number of tokens >= 0, not 'abc'"
        );
        assert_eq!(
            answer_room("-1").unwrap_err(),
            "expected auto or a whole number of tokens >= 0, not -1"
        );
    }

    #[test]
    fn cost_rate_is_a_finite_non_negative_number() {
        assert_eq!(cost_rate("0.25").unwrap(), 0.25);
        assert_eq!(cost_rate("0").unwrap(), 0.0);
        assert_eq!(cost_rate("-1").unwrap_err(), "expected a non-negative number, not '-1'");
        assert_eq!(cost_rate("abc").unwrap_err(), "expected a non-negative number, not 'abc'");
        assert_eq!(cost_rate("inf").unwrap_err(), "expected a non-negative number, not 'inf'");
    }

    #[test]
    fn video_tokens_is_a_whole_number_from_64_to_262144() {
        assert_eq!(video_tokens("1024").unwrap(), 1024);
        assert_eq!(video_tokens("64").unwrap(), 64);
        assert_eq!(video_tokens("262144").unwrap(), 262144);
        assert_eq!(
            video_tokens("63").unwrap_err(),
            "expected a whole number from 64 to 262144, not 63"
        );
        assert_eq!(video_tokens("abc").unwrap_err(), "expected a whole number from 64 to 262144, not 'abc'");
    }
}

mod engine_flag_tests {
    use super::super::*;

    fn words(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn known(flags: &[&str]) -> HashSet<String> {
        flags.iter().map(|s| s.to_string()).collect()
    }

    // check_engine_flags — mirrors test_config.py::test_unknown_engine_key / test_negative_value_words /
    // test_gpu_is_a_server_setting. These read the real data/flags.toml.
    #[test]
    fn an_unknown_engine_key_is_named() {
        let known = known(&["--spec", "--kv"]);
        // a flag the table does not carry is not an engine flag
        let err = check_engine_flags(&words(&["--spc", "1"]), Some(&known), "--config c.json").unwrap_err();
        assert!(err.contains("--spc is not an engine flag"), "{err}");
        // a known flag passes, and its value words are not names
        check_engine_flags(&words(&["--kv", "int8"]), Some(&known), "x").unwrap();
        check_engine_flags(&words(&["--spec", "-1", "--kv", "int8"]), Some(&known), "x").unwrap();
        // no readable binary: unchecked
        check_engine_flags(&words(&["--anything", "1"]), None, "x").unwrap();
        // the first bad flag is named, with the caller's where
        let err =
            check_engine_flags(&words(&["--kv", "int8", "--kvv", "1"]), Some(&known), "command line").unwrap_err();
        assert!(err.contains("command line: --kvv is not an engine flag"), "{err}");
    }

    #[test]
    fn a_flag_of_a_model_this_build_left_out_is_said() {
        let known = known(&["--spec", "--kv"]);
        // --kv-resident is in the table, for models this build left out
        let err = check_engine_flags(&words(&["--kv-resident", "40960"]), Some(&known), "x").unwrap_err();
        assert!(
            err.contains("--kv-resident is for qwen4exp, qwen35, qwen35moe, which this engine build left out"),
            "{err}"
        );
    }

    #[test]
    fn negative_value_words_are_not_names() {
        let known = known(&["--vram-reserve-mib", "--x"]);
        check_engine_flags(
            &words(&["--vram-reserve-mib", "-1", "--x", "-2"]),
            Some(&known),
            "cli",
        )
        .unwrap();
    }

    #[test]
    fn gpu_is_a_server_setting() {
        let err =
            check_engine_flags(&words(&["--peer-device", "1"]), Some(&known(&["--gpu"])), "cli").unwrap_err();
        assert!(err.contains("cli: --peer-device is not an engine flag"), "{err}");
        let err =
            check_engine_flags(&words(&["--gpu", "0,1"]), Some(&known(&["--gpu"])), "--config c.json").unwrap_err();
        assert!(err.contains("gpu is a server setting"), "{err}");
        for flag in ["--gpu-mode", "--gpu-share"] {
            let err =
                check_engine_flags(&words(&[flag, "peer"]), Some(&known(&[flag])), "--config c.json").unwrap_err();
            assert!(err.contains(&format!("{} is a server setting", &flag[2..])), "{err}");
        }
    }

    // check_engine_values — no direct Python test (exercised through config_check); mirrors the source and the
    // test_config_check.py cases.
    #[test]
    fn a_whole_number_out_of_range_is_refused_in_the_engine_s_words() {
        // --max-context is i64: "8k" is not a whole number
        let err = check_engine_values(&words(&["--max-context", "8k"]), "engine").unwrap_err();
        assert_eq!(err, "engine: --max-context needs an integer within range");
        // in range: accepted
        check_engine_values(&words(&["--max-context", "8192"]), "engine").unwrap();
        check_engine_values(&words(&["--max-running", "4"]), "engine").unwrap();
        // a value below an int flag's minimum is accepted (the engine raises it)
        check_engine_values(&words(&["--prompt-cache", "-4"]), "engine").unwrap();
        // an i64 flag past i64, or not a whole word, is out of range
        for bad in ["999999999999999999999999", "+2", "1_000"] {
            let err = check_engine_values(&words(&["--max-new", bad]), "engine").unwrap_err();
            assert_eq!(err, "engine: --max-new needs an integer within range");
        }
    }

    #[test]
    fn a_flag_without_an_integer_type_is_not_checked() {
        // --kv takes a string, not a whole number
        check_engine_values(&words(&["--kv", "int8"]), "engine").unwrap();
        // a group that is not [flag, value] is not checked
        check_engine_values(&words(&["--resident-experts"]), "engine").unwrap();
    }

    // engine_groups + engine_item + start_items — mirrors test_config.py::test_startup_items and test_start_lines.
    #[test]
    fn groups_start_at_each_flag() {
        assert_eq!(
            engine_groups(&words(&["--a", "1", "2", "--b", "3"])),
            vec![words(&["--a", "1", "2"]), words(&["--b", "3"])]
        );
        // a leading value word still starts a group
        assert_eq!(engine_groups(&words(&["1", "2"])), vec![words(&["1", "2"])]);
        assert_eq!(engine_groups(&[] as &[String]), Vec::<Vec<String>>::new());
    }

    #[test]
    fn one_flag_with_its_values_is_named_value_and_a_switch_is_its_name() {
        assert_eq!(engine_item(&words(&["--kv", "int8"])), "kv=int8");
        assert_eq!(engine_item(&words(&["--resident-experts"])), "resident-experts");
        // a -mib flag's unit follows its value; the label names it
        assert_eq!(engine_item(&words(&["--vram-reserve-mib", "500"])), "reserve=500MiB");
        assert_eq!(
            engine_item(&words(&["--conversation-cache-disk-mib", "32768"])),
            "disk-cache=32768MiB"
        );
        // a labelled flag is shown under its label
        assert_eq!(engine_item(&words(&["--max-context", "32768"])), "ctx=32768");
        // several values are joined
        assert_eq!(
            engine_item(&words(&["--control-vector-layer-range", "4", "44"])),
            "control-vector-layer-range=4,44"
        );
    }

    #[test]
    fn the_start_line_shows_each_flag_once_with_the_value_that_wins() {
        assert_eq!(
            start_items(
                &words(&[
                    "--max-context", "32768", "--resident-experts", "--kv", "int8",
                    "--control-vector-layer-range", "4", "44", "--pool-workers", "8", "--vram-reserve-mib", "500",
                    "--conversation-cache-disk-mib", "32768"
                ]),
                &words(&["--spec", "7", "--pool-workers", "12"]),
                None,
                false,
            ),
            words(&[
                "ctx=32768",
                "resident-experts",
                "kv=int8",
                "control-vector-layer-range=4,44",
                "reserve=500MiB",
                "disk-cache=32768MiB",
                "spec=7",
                "pool=12"
            ])
        );
        // grammar is appended as on/off
        assert_eq!(
            start_items(&[], &[], Some((false, "cli".into())), false),
            words(&["grammar=off"])
        );
        assert_eq!(start_items(&[], &[], None, false), Vec::<String>::new());
        // the conversation folder shows only with --debug
        assert_eq!(
            start_items(&words(&["--conversation-cache-dir", "/x"]), &[], None, false),
            Vec::<String>::new()
        );
        assert_eq!(
            start_items(&words(&["--conversation-cache-dir", "/x"]), &[], None, true),
            words(&["conversation-cache-dir=/x"])
        );
    }

    // test_start_lines.py::test_requested_spec_is_the_winning_flag — start_items feeding with_spec.
    #[test]
    fn the_requested_spec_is_the_winning_flag() {
        assert_eq!(
            with_spec(&start_items(&words(&["--spec", "5"]), &words(&["--spec", "7"]), None, false), Some(8)),
            words(&["verify-window=8", "requested-spec=7"])
        );
        assert_eq!(
            with_spec(&start_items(&words(&["--spec", "5"]), &words(&["--spec", "8"]), None, false), Some(8)),
            words(&["verify-window=8"])
        );
        assert_eq!(
            with_spec(&start_items(&words(&["--spec", "7"]), &[], None, false), Some(8)),
            words(&["verify-window=8", "requested-spec=7"])
        );
    }
}

mod cli_converter_tests {
    use super::super::*;

    // kv_pool_setting — test_config.py::test_kv_pool_setting's valid/bad values, plus the source's regex bounds.
    #[test]
    fn kv_pool_accepts_on_full_and_a_token_count() {
        for good in ["on", "full", "300000", "300k", "1M", "1K", "999999999999"] {
            assert_eq!(kv_pool_setting(good).unwrap(), good);
        }
        // surrounding whitespace is stripped
        assert_eq!(kv_pool_setting(" 300k ").unwrap(), "300k");
        assert_eq!(kv_pool_setting(" 12 ").unwrap(), "12");
    }

    #[test]
    fn kv_pool_refuses_what_is_not_a_token_count() {
        // a leading zero, too many digits, a lowercase multiplier, a decimal, or a non-count word
        for bad in ["0", "012", "-5", "12x", "fulll", "1.5M", "", "off", "1000000000000", "1234567890123"] {
            let err = kv_pool_setting(bad).unwrap_err();
            assert!(
                err.starts_with("expected on, full or a count of tokens (300000, 300k, 1M; k is x1000, M is x1000000), not "),
                "{err}"
            );
            assert!(err.ends_with(&format!("'{}'", bad)), "{err}");
        }
    }

    // running_count — test_config.py::test_max_running_takes_up_to_64's bounds and the per-card list form.
    #[test]
    fn running_max_is_the_flag_tables_ceiling() {
        assert_eq!(running_max(), 64);
    }

    #[test]
    fn running_count_keeps_one_number_and_a_list_apart() {
        assert_eq!(running_count("5").unwrap(), RunningCount::One(5));
        assert_eq!(running_count("64").unwrap(), RunningCount::One(64));
        assert_eq!(running_count("16,8").unwrap(), RunningCount::Many(vec![16, 8]));
        // each part is stripped
        assert_eq!(running_count(" 5 , 8 ").unwrap(), RunningCount::Many(vec![5, 8]));
    }

    #[test]
    fn running_count_refuses_out_of_range_and_non_numbers() {
        // below 1 or above RUNNING_MAX names the offending number
        assert_eq!(running_count("0").unwrap_err(), "expected 1..64, not 0");
        assert_eq!(running_count("65").unwrap_err(), "expected 1..64, not 65");
        assert_eq!(running_count("-1").unwrap_err(), "expected 1..64, not -1");
        assert_eq!(running_count("5,0").unwrap_err(), "expected 1..64, not 0");
        // a part that is not a whole number names the whole input
        for bad in ["abc", "1.5", "", "5,", ",5"] {
            let err = running_count(bad).unwrap_err();
            assert_eq!(
                err,
                format!("expected a whole number 1..64, or one per pool card (16,8), not '{bad}'")
            );
        }
    }
}

mod engine_words_tests {
    use super::super::*;
    use serde_json::json;

    fn words(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    // test_config.py::test_peer_reserve_mib_list_and_scalar — a comma-list flag takes a scalar or a list of
    // nonnegative integers, and a string passes through as typed.
    #[test]
    fn a_comma_list_flag_takes_a_scalar_or_a_list() {
        assert_eq!(engine_words("peer-reserve-mib", &json!(450), None).unwrap(), words(&["--peer-reserve-mib", "450"]));
        assert_eq!(engine_words("peer-reserve-mib", &json!([450]), None).unwrap(), words(&["--peer-reserve-mib", "450"]));
        assert_eq!(engine_words("peer-reserve-mib", &json!([0, 0]), None).unwrap(), words(&["--peer-reserve-mib", "0,0"]));
        assert_eq!(engine_words("peer-reserve-mib", &json!("450,2600"), None).unwrap(), words(&["--peer-reserve-mib", "450,2600"]));
        assert_eq!(engine_words("peer-reserve-mib", &json!([450, 2600]), None).unwrap(), words(&["--peer-reserve-mib", "450,2600"]));
        // an empty list, a negative, a bool, a string element or a float element is refused
        for bad in [json!([]), json!([-1, 450]), json!([true, 450]), json!(["450", 2600]), json!([450.5, 2600])] {
            assert!(engine_words("peer-reserve-mib", &bad, None).is_err(), "{bad}");
        }
    }

    // Derived from the source: a boolean toggles a switch.
    #[test]
    fn a_boolean_toggles_a_switch() {
        assert_eq!(engine_words("resident-experts", &json!(true), None).unwrap(), words(&["--resident-experts"]));
        assert_eq!(engine_words("resident-experts", &json!(false), None).unwrap(), Vec::<String>::new());
    }

    // Derived from the source and test_config.py::test_errors: a two-value flag takes a list of the right length;
    // a wrong length or a non-list is named as such, quoting the value the way json.dumps does.
    #[test]
    fn a_two_value_flag_takes_its_list() {
        assert_eq!(
            engine_words("control-vector-layer-range", &json!([4, 44]), None).unwrap(),
            words(&["--control-vector-layer-range", "4", "44"])
        );
        let err = engine_words("control-vector-layer-range", &json!([]), None).unwrap_err();
        assert_eq!(err, "control-vector-layer-range must be a list [start, end], got []");
        let err = engine_words("control-vector-layer-range", &json!("4 44"), None).unwrap_err();
        assert_eq!(err, "control-vector-layer-range must be a list [start, end], got \"4 44\"");
    }

    #[test]
    fn a_one_value_flag_refuses_a_list() {
        let err = engine_words("kv", &json!(["int8", "x"]), None).unwrap_err();
        assert_eq!(err, "kv takes one value, got [\"int8\", \"x\"]");
    }

    // Derived from test_config.py::test_ablate_bank: an ENGINE_PATHS value resolves against the config directory.
    #[test]
    fn a_path_flag_resolves_against_the_config_directory() {
        let here = std::path::Path::new("/cfg");
        assert_eq!(
            engine_words("ablate", &json!("banks/refusal.gguf"), Some(here)).unwrap(),
            words(&["--ablate", "/cfg/banks/refusal.gguf"])
        );
    }
}

mod parser_tests {
    use super::super::*;
    use serde_json::json;

    fn words(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    /// `test_config.py::parse` with no config file: `parse_settings(build_parser(), cli)`.
    fn parse(cli: &[&str]) -> Parsed {
        parse_settings(&build_parser(), &words(cli), &[], &[], &[]).expect("parse")
    }

    fn parse_err(cli: &[&str]) -> String {
        parse_settings(&build_parser(), &words(cli), &[], &[], &[]).expect_err("refused")
    }

    fn arg(p: &Parsed, key: &str) -> Value {
        p.args.get(key).cloned().unwrap_or(Value::Null)
    }

    /// Order-independent object equality (the parse order is the flag table's, not the test's).
    fn assert_obj_eq(actual: &Value, expected: Value) {
        let (Value::Object(a), Value::Object(b)) = (actual, &expected) else {
            panic!("not objects: {actual} vs {expected}");
        };
        assert_eq!(a.len(), b.len(), "key count");
        for (k, v) in b {
            assert_eq!(a.get(k), Some(v), "key {k}");
        }
    }

    // test_config.py::Precedence::test_server_options (the default).
    #[test]
    fn a_port_defaults_to_8080() {
        assert_eq!(arg(&parse(&[]), "port"), json!(8080));
    }

    // test_config.py::SamplingOptions::test_command_line_values
    #[test]
    fn sampling_command_line_values() {
        let p = parse(&[
            "--temperature", "0.8", "--top-k", "20", "--top-p=0.95", "--min-p", "0.05",
            "--presence-penalty", "0.5", "--frequency-penalty", "0.1",
            "--repetition-penalty", "1.1", "--penalty-last-n", "128", "--seed", "7",
        ]);
        assert_obj_eq(
            &arg(&p, "sampling_launch"),
            json!({"temperature": 0.8, "top_k": 20, "top_p": 0.95, "min_p": 0.05,
                   "presence_penalty": 0.5, "frequency_penalty": 0.1,
                   "repetition_penalty": 1.1, "penalty_last_n": 128, "seed": 7}),
        );
        let launch = arg(&p, "sampling_launch");
        let top_k = &launch.as_object().unwrap()["top_k"];
        assert!(top_k.is_i64() || top_k.is_u64(), "top_k must be a whole number");
        assert!(p.cli_words.is_empty(), "the sampling keys are consumed here, never passed on");
    }

    // test_config.py::SamplingOptions::test_none_given_sets_nothing
    #[test]
    fn none_given_sets_nothing() {
        assert_obj_eq(&arg(&parse(&[]), "sampling_launch"), json!({}));
    }

    // test_config.py::SamplingOptions::test_bad_values (the command line).
    #[test]
    fn bad_sampling_values_are_refused() {
        for (flag, bad) in [
            ("--temperature", "-1"),
            ("--temperature", "hot"),
            ("--temperature", "nan"),
            ("--top-p", "0"),
            ("--top-p", "1.5"),
            ("--min-p", "2"),
            ("--top-k", "-2"),
            ("--top-k", "2.5"),
            ("--presence-penalty", "inf"),
            ("--repetition-penalty", "0"),
            ("--penalty-last-n", "-1"),
            ("--penalty-last-n", "4097"),
            ("--seed", "1.5"),
        ] {
            let err = parse_err(&[flag, bad]);
            assert!(err.contains("argument"), "{flag} {bad}: {err}");
        }
    }

    // test_config.py::SamplingOptions::test_top_k_minus_one_is_off.
    #[test]
    fn top_k_minus_one_is_off() {
        assert_obj_eq(
            &arg(&parse(&["--top-k", "-1"]), "sampling_launch"),
            json!({"top_k": -1}),
        );
    }

    // test_config.py::SamplingOptions::test_values_the_engine_honours.
    #[test]
    fn values_the_engine_honours() {
        assert_obj_eq(
            &arg(
                &parse(&["--top-k", "0", "--seed", "0", "--presence-penalty", "-0.5", "--penalty-last-n", "4096"]),
                "sampling_launch",
            ),
            json!({"top_k": 0, "seed": 0, "presence_penalty": -0.5, "penalty_last_n": 4096}),
        );
        assert_obj_eq(&arg(&parse(&["--top-k", "1000"]), "sampling_launch"), json!({"top_k": 1000}));
    }

    // test_config.py::SamplingOptions::test_seed_keeps_full_64bit_precision.
    #[test]
    fn seed_keeps_full_64bit_precision() {
        let p = parse(&["--seed", "9007199254740993"]); // 2^53 + 1
        assert_eq!(arg(&p, "seed").as_i64(), Some(9007199254740993));
        let p = parse(&["--seed", "18446744073709551615"]); // 2^64 - 1
        assert_eq!(arg(&p, "seed").as_u64(), Some(18446744073709551615));
        let p = parse(&["--seed", "-9223372036854775808"]); // -(2^63)
        assert_eq!(arg(&p, "seed").as_i64(), Some(i64::MIN));
        for huge in ["18446744073709551616", "-9223372036854775809", &"1".repeat(401)] {
            let err = parse_err(&["--seed", huge]);
            assert!(err.contains("argument"), "{huge}: {err}");
        }
    }

    // test_config.py::ThinkingBudget::test_left_out_the_request_decides.
    #[test]
    fn reasoning_budget_left_out_is_none() {
        assert!(arg(&parse(&[]), "reasoning_budget_tokens").is_null());
    }

    // test_config.py::ThinkingBudget::test_a_bad_budget_is_refused.
    #[test]
    fn bad_budget_refused() {
        for bad in ["-1", "-3072", "lots", "1.5", ""] {
            let err = parse_err(&["--reasoning-budget-tokens", bad]);
            assert!(err.contains("argument"), "{bad}: {err}");
        }
    }

    // test_config.py::ThinkingBudget::test_reasoning_wrap_up (default + refusal).
    #[test]
    fn reasoning_wrap_up_default_and_refusal() {
        assert_eq!(arg(&parse(&[]), "reasoning_wrap_up"), json!("model"));
        let err = parse_err(&["--reasoning-wrap-up", "unknown"]);
        assert!(err.contains("invalid choice"), "{err}");
    }

    // test_config.py::SlotContext::test_max_running_takes_up_to_64.
    #[test]
    fn max_running_takes_up_to_64() {
        let p = parse(&["--max-running", "64", "--max-context", "262144"]);
        assert_eq!(arg(&p, "max_running"), json!(64));
        for bad in ["0", "65"] {
            let err = parse_err(&["--max-running", bad]);
            assert!(err.contains("expected 1..64"), "{bad}: {err}");
        }
    }

    // test_config.py::Precedence::test_negative_value_words.
    #[test]
    fn negative_value_words_go_to_the_engine() {
        let p = parse(&["--vram-reserve-mib", "-1", "--x=-2"]);
        assert_eq!(p.cli_words, words(&["--vram-reserve-mib", "-1", "--x", "-2"]));
        // argv is the config-file words followed by the command line; with no config
        // file it is exactly the command line, `-x=-2` still whole.
        assert_eq!(p.argv, words(&["--vram-reserve-mib", "-1", "--x=-2"]));
    }

    // test_config.py::Precedence::test_former_server_options_are_engine_flags.
    #[test]
    fn former_server_options_are_engine_flags() {
        let options = server_options(&build_parser());
        for name in ["spec", "mtp-max-t", "max-context", "peer-exclusive"] {
            assert!(!options.contains_key(name), "{name} should be an engine flag now");
        }
        let p = parse(&["--spec", "5", "--peer-exclusive", "--max-context=8192"]);
        assert_eq!(p.cli_words, words(&["--spec", "5", "--peer-exclusive", "--max-context", "8192"]));
    }

    // test_config.py::Precedence::test_cli_passes_a_two_value_flag_as_typed.
    #[test]
    fn a_two_value_flag_is_passed_as_typed() {
        let p = parse(&["--control-vector-layer-range", "4", "44", "--resident-experts"]);
        assert_eq!(p.cli_words, words(&["--control-vector-layer-range", "4", "44", "--resident-experts"]));
    }

    // test_config.py::SlotContext::test_kv_pool_setting (the command line).
    #[test]
    fn kv_pool_validation_and_words() {
        let p = parse(&["--max-running", "4", "--max-context", "65536"]);
        let mut all = p.file_words.clone();
        all.extend(p.cli_words.clone());
        assert!(!all.iter().any(|w| w == "--kv-pool"), "on by default: no engine word");
        for given in ["full", "300000", "300k", "1M"] {
            let p = parse(&["--kv-pool", given]);
            assert_eq!(arg(&p, "kv_pool"), json!(given));
            assert_eq!(crate::flags::flag_value(&p.cli_words, "--kv-pool"), Some(given));
        }
        let p = parse(&["--kv-pool", "on"]);
        let mut all = p.file_words.clone();
        all.extend(p.cli_words.clone());
        assert!(!all.iter().any(|w| w == "--kv-pool"));
        for bad in ["0", "-5", "12x", "fulll", "1.5M", "", "off"] {
            let err = parse_err(&["--kv-pool", bad]);
            assert!(
                err.contains("argument --kv-pool: expected on, full or a count of tokens"),
                "{bad}: {err}"
            );
        }
    }
}

mod config_file_tests {
    use super::super::*;
    use serde_json::json;

    fn words(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn load(text: &str) -> Result<ConfigFile, String> {
        load_config_file("/cfg/basalt_config.json", &build_parser(), None, Some(text))
    }

    fn load_err(text: &str) -> String {
        load(text).expect_err("refused")
    }

    fn load_all(text: &str) -> Vec<String> {
        let mut errors = Vec::new();
        let _ = load_config_file("/cfg/basalt_config.json", &build_parser(), Some(&mut errors), Some(text));
        errors
    }

    // test_config_check.py::test_a_good_file_has_no_errors (the read half).
    #[test]
    fn read_config_accepts_a_good_file() {
        let raw = read_config("/cfg/x.json", Some(r#"{"version": 2, "server": {"port": 8081}, "models": []}"#)).unwrap();
        assert_eq!(raw["server"]["port"], json!(8081));
    }

    #[test]
    fn read_config_refuses_bad_json_and_says_so() {
        let err = read_config("/cfg/x.json", Some("{")).unwrap_err();
        assert!(err.contains("not valid JSON"), "{err}");
    }

    #[test]
    fn read_config_names_a_file_it_cannot_read() {
        let err = read_config("/cfg/gone.json", None).unwrap_err();
        assert!(err.contains("cannot read"), "{err}");
    }

    #[test]
    fn read_config_names_an_unexpected_key() {
        let err = read_config("/cfg/x.json", Some(r#"{"version": 2, "models": [], "nope": 1}"#)).unwrap_err();
        assert!(err.contains("unexpected key"), "{err}");
        assert!(err.contains("nope"), "{err}");
    }

    #[test]
    fn read_config_refuses_a_newer_version() {
        let err = read_config("/cfg/x.json", Some(r#"{"version": 3, "models": []}"#)).unwrap_err();
        assert!(err.contains("this is a v3 config"), "{err}");
    }

    #[test]
    fn config_dir_is_the_files_directory() {
        assert_eq!(config_dir("/cfg/sub/basalt_config.json"), PathBuf::from("/cfg/sub"));
    }

    #[test]
    fn a_good_file_loads() {
        let cfg = load(r#"{"version": 2, "server": {"port": 8081}, "models": [{"model": "m.basalt"}]}"#).unwrap();
        assert_eq!(cfg.server_argv, words(&["--port", "8081"]));
        assert_eq!(cfg.models.len(), 1);
        assert_eq!(cfg.models[0].path, "/cfg/m.basalt");
    }

    #[test]
    fn an_unknown_server_key_is_named() {
        let err = load_err(r#"{"version": 2, "server": {"nope": 1}, "models": [{"model": "m"}]}"#);
        assert!(err.contains("server.nope"), "{err}");
        assert!(err.contains("not a server option"), "{err}");
    }

    #[test]
    fn engine_bin_in_server_is_refused() {
        let err = load_err(r#"{"version": 2, "server": {"engine-bin": "/x"}, "models": [{"model": "m"}]}"#);
        assert!(err.contains("engine-bin is set by basalt serve"), "{err}");
    }

    #[test]
    fn a_model_setting_in_server_is_refused() {
        let err = load_err(r#"{"version": 2, "server": {"max-running": 4}, "models": [{"model": "m"}]}"#);
        assert!(err.contains("a model setting"), "{err}");
    }

    #[test]
    fn a_model_entry_without_a_model_is_named() {
        let errors = load_all(r#"{"version": 2, "models": [{}]}"#);
        assert!(
            errors.iter().any(|e| e.contains("models[0]") && e.contains("names the model file")),
            "{errors:?}"
        );
    }

    #[test]
    fn models_must_be_a_list() {
        let err = load_err(r#"{"version": 2, "models": {"model": "m"}}"#);
        assert!(err.contains("must be a list"), "{err}");
    }

    #[test]
    fn an_api_key_in_a_file_is_refused() {
        let errors = load_all(r#"{"version": 2, "server": {"api-key": "x"}, "models": [{"model": "m"}]}"#);
        assert!(
            errors.iter().any(|e| e.contains("api-key can't be set in a config file")),
            "{errors:?}"
        );
    }

    // option_words (the config-file value forms).
    #[test]
    fn option_words_vision_takes_a_mode() {
        let here = Path::new("/cfg");
        assert_eq!(
            option_words("server", "vision", &json!("off"), Action::Store, here).unwrap(),
            words(&["--vision", "off"])
        );
        let err = option_words("server", "vision", &json!(true), Action::Store, here).unwrap_err();
        assert!(err.contains("server.vision"), "{err}");
    }

    #[test]
    fn option_words_switch_needs_a_bool() {
        let here = Path::new("/cfg");
        assert_eq!(option_words("server", "grammar", &json!(true), Action::Switch, here).unwrap(), words(&["--grammar"]));
        assert_eq!(
            option_words("server", "grammar", &json!(false), Action::Switch, here).unwrap(),
            words(&[] as &[&str])
        );
        let err = option_words("server", "grammar", &json!("yes"), Action::Switch, here).unwrap_err();
        assert!(err.contains("true or false"), "{err}");
    }

    #[test]
    fn option_words_on_off_false_writes_the_negative() {
        let here = Path::new("/cfg");
        assert_eq!(
            option_words("server", "grammar", &json!(false), Action::OnOff, here).unwrap(),
            words(&["--no-grammar"])
        );
    }

    #[test]
    fn option_words_answer_room_is_auto_or_a_number() {
        let here = Path::new("/cfg");
        assert_eq!(
            option_words("server", "answer-room", &json!("auto"), Action::Store, here).unwrap(),
            words(&["--answer-room", "auto"])
        );
        assert_eq!(
            option_words("server", "answer-room", &json!(7), Action::Store, here).unwrap(),
            words(&["--answer-room", "7"])
        );
        let err = option_words("server", "answer-room", &json!(1.5), Action::Store, here).unwrap_err();
        assert!(err.contains("server.answer-room"), "{err}");
    }

    #[test]
    fn option_words_kv_pool_true_is_on() {
        let here = Path::new("/cfg");
        assert_eq!(
            option_words("engine", "kv-pool", &json!(true), Action::Store, here).unwrap(),
            words(&["--kv-pool", "on"])
        );
        assert_eq!(
            option_words("engine", "kv-pool", &json!("300k"), Action::Store, here).unwrap(),
            words(&["--kv-pool", "300k"])
        );
        let err = option_words("engine", "kv-pool", &json!(1.5), Action::Store, here).unwrap_err();
        assert!(err.contains("kv-pool"), "{err}");
    }

    #[test]
    fn option_words_gpu_list_joins_numbers() {
        let here = Path::new("/cfg");
        assert_eq!(
            option_words("server", "gpu", &json!([0, 1]), Action::Store, here).unwrap(),
            words(&["--gpu", "0,1"])
        );
        let err = option_words("server", "gpu", &json!(["a"]), Action::Store, here).unwrap_err();
        assert!(err.contains("a number, a list of numbers or a string"), "{err}");
    }

    #[test]
    fn option_words_a_list_needs_an_append_action() {
        let here = Path::new("/cfg");
        let err = option_words("server", "port", &json!([1, 2]), Action::Store, here).unwrap_err();
        assert!(err.contains("one value, not a list"), "{err}");
    }

    #[test]
    fn option_words_a_path_resolves_against_the_config_dir() {
        let here = Path::new("/cfg");
        assert_eq!(
            option_words("server", "image-dir", &json!("imgs"), Action::Append, here).unwrap(),
            words(&["--image-dir", "/cfg/imgs"])
        );
    }

    #[test]
    fn settings_view_hides_secrets() {
        let view = settings_view(None, &words(&["--api-key", "secret", "--port", "8081"])).unwrap();
        let cmd = view["command_line"].as_array().unwrap();
        let texts: Vec<&str> = cmd.iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(texts, words(&["--api-key", "(hidden)", "--port", "8081"]));
    }

    // `bench_args` reads the file it is given (no text seam), so these write a real one.
    fn write_config(text: &str) -> String {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!("bench_config_{}_{}.json", std::process::id(), n));
        std::fs::write(&path, text).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn flag_set(items: &[&str]) -> HashSet<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    // test_config.py::test_bench_takes_only_engine_settings_and_gpu_selection.
    #[test]
    fn bench_takes_only_engine_settings_and_gpu_selection() {
        let path = write_config(
            &json!({"server": {"port": 9000, "open": true},
                    "engine": {"gpu": [0, 1], "gpu-mode": "split", "gpu-share": [3, 1], "kv": "int8",
                               "resident-experts": true, "control-vector-layer-range": [3, 9]},
                    "models": [{"model": "my pack.basalt", "alias": "demo", "seed": 7, "vision": "cpu",
                                "max-running": 2, "kv-pool": "full", "resident-experts": false, "kv": "fp16"}]})
                .to_string(),
        );
        let known = flag_set(&["--control-vector-layer-range", "--kv", "--max-running", "--kv-pool"]);
        let source = |_: &str| -> Result<Option<HashSet<String>>, String> { Ok(Some(known.clone())) };
        let expected_model = Path::new(&path).parent().unwrap().join("my pack.basalt");
        assert_eq!(
            bench_args(&path, "basalt", &source).unwrap(),
            vec![
                "--model".to_string(),
                expected_model.to_string_lossy().into_owned(),
                "--gpu".into(),
                "0,1".into(),
                "--gpu-mode".into(),
                "split".into(),
                "--gpu-share".into(),
                "3,1".into(),
                "--control-vector-layer-range".into(),
                "3".into(),
                "9".into(),
                "--kv".into(),
                "fp16".into(),
                "--max-running".into(),
                "2".into(),
                "--kv-pool".into(),
                "full".into(),
            ]
        );
    }

    // test_config.py::test_bench_requires_a_working_flag_check.
    #[test]
    fn bench_requires_a_working_flag_check() {
        let path = write_config(&json!({"models": [{"model": "m.basalt", "typo": 42}]}).to_string());
        // an engine that cannot run: bench says it cannot list its flags
        let unrunnable = |_: &str| -> Result<Option<HashSet<String>>, String> { Ok(None) };
        let err = bench_args(&path, "basalt", &unrunnable).unwrap_err();
        assert!(err.contains("--list-flags"), "{err}");
        // an engine that lists only --spec: the model's --typo is not one of them
        let limited = |_: &str| -> Result<Option<HashSet<String>>, String> { Ok(Some(flag_set(&["--spec"]))) };
        let err = bench_args(&path, "basalt", &limited).unwrap_err();
        assert!(err.contains("--typo is not an engine flag"), "{err}");
    }
}

mod config_check_tests {
    use super::super::*;
    use serde_json::json;

    fn flags(items: &[&str]) -> HashSet<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn check(doc: &str, engine_flags: Option<HashSet<String>>) -> Vec<Problem> {
        let source = |_: &str| -> Result<Option<HashSet<String>>, String> { Ok(engine_flags.clone()) };
        let bin = if engine_flags.is_some() { Some("engine") } else { None };
        problems("/cfg/basalt_config.json", bin, Some(doc), &source)
    }

    fn paths(problems: &[Problem]) -> Vec<Option<String>> {
        problems.iter().map(|p| p.path.clone()).collect()
    }

    // test_config_check.py::test_a_good_file_has_no_errors.
    #[test]
    fn a_good_file_has_no_errors() {
        let doc = json!({"version": 2, "server": {"port": 8081}, "engine": {"kv": "int8"},
                         "models": [{"model": "m.basalt"}]}).to_string();
        assert_eq!(check(&doc, Some(flags(&["--kv"]))), vec![]);
    }

    #[test]
    fn every_unknown_key_is_named_with_its_place() {
        let doc = json!({"version": 2, "server": {"nope": 1, "also": 2},
                         "models": [{"model": "m", "gpu-mode": 1, "x": true}]}).to_string();
        let errors = check(&doc, Some(flags(&["--gpu"])));
        assert_eq!(
            paths(&errors),
            vec![Some("server.nope".into()), Some("server.also".into()), Some("models[0]".into())]
        );
        assert!(errors[0].message.contains("not a server option"), "{}", errors[0].message);
        assert!(errors[2].message.contains("--x is not an engine flag"), "{}", errors[2].message);
    }

    #[test]
    fn an_engine_flag_is_checked_once_however_many_models_have_it() {
        let doc = json!({"version": 2, "engine": {"nonesuch": 1}, "models": [{"model": "a"}, {"model": "b"}]}).to_string();
        let errors = check(&doc, Some(flags(&["--kv"])));
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].path.as_deref(), Some("engine"));
        assert_eq!(errors[0].message, "--nonesuch is not an engine flag");
    }

    #[test]
    fn invalid_values_are_named_with_their_flag() {
        let doc = json!({"version": 2, "server": {"port": "abc"}, "models": [{"model": "m"}]}).to_string();
        let errors = check(&doc, None);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].path.as_deref(), Some("--port"));
        assert_eq!(errors[0].message, "invalid int value: 'abc'");
    }

    #[test]
    fn a_value_of_the_wrong_kind_in_the_file() {
        let doc = json!({"version": 2, "server": {"port": [1, 2]}, "models": [{"model": "m"}, {"model": ""}]}).to_string();
        let errors = check(&doc, None);
        assert_eq!(paths(&errors), vec![Some("server.port".into()), Some("models[1]".into())]);
    }

    #[test]
    fn an_engine_integer_that_is_not_one_is_named_with_its_flag() {
        let doc = json!({"version": 2, "engine": {"max-context": "8k", "kv": "int8"},
                         "models": [{"model": "m"}]}).to_string();
        let errors = check(&doc, None);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].path.as_deref(), Some("engine"));
        assert_eq!(errors[0].message, "--max-context needs an integer within range");
        let ok = json!({"version": 2, "engine": {"max-context": 8192, "max-running": 4},
                        "models": [{"model": "m"}]}).to_string();
        assert_eq!(check(&ok, None), vec![]);
    }

    #[test]
    fn a_model_entrys_own_integer_is_checked_too() {
        let doc = json!({"version": 2, "models": [{"model": "m", "max-context": "1.5"}]}).to_string();
        let errors = check(&doc, None);
        assert_eq!(paths(&errors), vec![Some("models[0]".into())]);
    }

    #[test]
    fn a_negative_int_is_left_to_the_engines_minimum() {
        let doc = json!({"version": 2, "engine": {"prompt-cache": -4}, "models": [{"model": "m"}]}).to_string();
        assert_eq!(check(&doc, None), vec![]);
    }

    #[test]
    fn an_engine_integer_overflow_or_non_decimal_word_is_refused() {
        for bad in json!(["999999999999999999999999", "+2", "1_000"]).as_array().unwrap() {
            let doc = json!({"version": 2, "engine": {"max-new": bad}, "models": [{"model": "m"}]}).to_string();
            let errors = check(&doc, None);
            assert_eq!(errors.len(), 1, "{bad}");
            assert_eq!(errors[0].path.as_deref(), Some("engine"));
            assert_eq!(errors[0].message, "--max-new needs an integer within range");
        }
    }

    #[test]
    fn an_engine_count_uses_the_nonnegative_message() {
        for bad in json!(["8k", -1, 9999999999999i64]).as_array().unwrap() {
            let doc = json!({"version": 2, "engine": {"ram-reserve-mib": bad}, "models": [{"model": "m"}]}).to_string();
            let errors = check(&doc, None);
            assert_eq!(errors.len(), 1, "{bad}");
            assert_eq!(errors[0].path.as_deref(), Some("engine"));
            assert_eq!(errors[0].message, "--ram-reserve-mib needs a nonnegative integer within range");
        }
        let ok = json!({"version": 2, "engine": {"ram-reserve-mib": 0, "conversation-cache-slots": 4},
                        "models": [{"model": "m"}]}).to_string();
        assert_eq!(check(&ok, None), vec![]);
    }

    #[test]
    fn a_file_that_cannot_be_read() {
        let source = |_: &str| -> Result<Option<HashSet<String>>, String> { Ok(None) };
        let errors = problems("/cfg/gone.json", None, None, &source);
        assert_eq!(errors[0].path, None);
        assert!(errors[0].message.contains("cannot read"), "{}", errors[0].message);
        let errors = problems("/cfg/bad.json", None, Some("{"), &source);
        assert!(errors[0].message.contains("not valid JSON"), "{}", errors[0].message);
    }

    // The engine probes over real temp scripts.
    fn write_script(body: &str) -> String {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!("probe_engine_{}_{}.sh", std::process::id(), n));
        std::fs::write(&path, body).unwrap();
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).unwrap();
        path.to_string_lossy().into_owned()
    }

    #[test]
    fn engine_flags_of_reads_the_flags_a_binary_lists() {
        let script = write_script("#!/bin/sh\necho '--kv --max-context --gpu'\n");
        let got = engine_flags_of_bin(&script).unwrap().unwrap();
        assert_eq!(got, flags(&["--kv", "--max-context", "--gpu"]));
    }

    #[test]
    fn engine_flags_of_refuses_a_binary_that_lists_nothing() {
        let script = write_script("#!/bin/sh\nexit 1\n");
        let err = engine_flags_of_bin(&script).unwrap_err();
        assert!(err.contains("does not list its flags"), "{err}");
    }

    #[test]
    fn engine_build_of_reads_the_version_a_binary_reports() {
        let script = write_script("#!/bin/sh\necho 'v0.10.0 (2b6848c5cb)'\n");
        let build = engine_build_of_bin(&script).unwrap();
        assert_eq!(build.version, "0.10.0");
        assert_eq!(build.commit.as_deref(), Some("2b6848c5cb"));
    }

    #[test]
    fn engine_build_of_is_none_when_it_cannot_run() {
        assert_eq!(engine_build_of_bin("/no/such/engine"), None);
    }

    // `config_check.main` reads the file it is given (no text seam), so these write a real one.
    fn write_config(text: &str) -> String {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("config_check_main_{}_{}.json", std::process::id(), n));
        std::fs::write(&path, text).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn no_flags(_bin: &str) -> Result<Option<HashSet<String>>, String> {
        Ok(None)
    }

    // test_config_check.py::test_json_output_and_exit_codes.
    #[test]
    fn json_output_and_exit_codes() {
        let path = write_config(
            &json!({"version": 2, "server": {"nope": 1}, "models": [{"model": "m"}]}).to_string(),
        );
        let outcome = run_config_check(&[path.clone(), "--json".to_string()], &no_flags);
        assert_eq!(outcome.code, 1);
        assert!(outcome.stderr.is_empty(), "{}", outcome.stderr);
        let doc: Value = serde_json::from_str(&outcome.stdout).unwrap();
        assert_eq!(doc.get("ok"), Some(&json!(false)));
        assert_eq!(doc["errors"][0].get("path"), Some(&json!("server.nope")));
        // a file with nothing wrong exits 0
        let clean = write_config(&json!({"version": 2, "models": [{"model": "m"}]}).to_string());
        let outcome = run_config_check(&[clean, "--json".to_string()], &no_flags);
        assert_eq!(outcome.code, 0);
        let doc: Value = serde_json::from_str(&outcome.stdout).unwrap();
        assert_eq!(doc.get("ok"), Some(&json!(true)));
        assert_eq!(doc.get("errors"), Some(&json!([])));
    }

    // test_config_check.py::test_text_output_is_one_line_per_error.
    #[test]
    fn text_output_is_one_line_per_error() {
        let path = write_config(
            &json!({"version": 2, "server": {"nope": 1}, "models": [{"model": "m"}]}).to_string(),
        );
        let outcome = run_config_check(&[path.clone()], &no_flags);
        assert_eq!(outcome.code, 1);
        assert!(outcome.stdout.is_empty(), "{}", outcome.stdout);
        assert_eq!(
            outcome.stderr,
            format!("{path}: server.nope: not a server option (engine flags go under \"engine\")\n")
        );
    }
}
