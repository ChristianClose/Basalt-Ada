mod allowed_tests {
    // The proposal-validation half's test authority: `serve/tests/test_config_edit.py::Allowed`
    // (and `find_target`'s cases from `File::test_targets`, exercised directly until the ConfigEditor
    // file half lands).
    use super::super::*;
    use crate::config::read_config;
    use serde_json::json;

    fn changes_for(given: &str, value: Value) -> Value {
        let mut map = serde_json::Map::new();
        map.insert(given.to_string(), value);
        Value::Object(map)
    }

    fn changes_many(entries: &[(&str, Value)]) -> Value {
        let mut map = serde_json::Map::new();
        for (key, value) in entries {
            map.insert(key.to_string(), value.clone());
        }
        Value::Object(map)
    }

    /// `Allowed.refused`: the changes must be refused, the message mentioning `why`.
    fn refused(why: &str, block: &str, changes: Value) -> String {
        match checked_changes(block, &changes) {
            Ok(out) => panic!("accepted {changes} in {block}: {out:?}, wanted a refusal mentioning {why:?}"),
            Err(message) => {
                assert!(message.contains(why), "the refusal {message:?} does not mention {why:?}");
                message
            }
        }
    }

    #[test]
    fn every_key_is_either_open_or_refused_with_where_to_set_it() {
        for (block, keys) in [
            ("server", SERVER_KEYS.clone()),
            ("engine", ENGINE_KEYS.clone()),
            ("entry", ENTRY_KEYS.clone()),
        ] {
            for key in keys {
                let key = key.as_str();
                if BY_HAND.contains(key) {
                    let where_to = if block == "server" {
                        "under \"server\""
                    } else {
                        "in the model's entry or under \"engine\""
                    };
                    let message = refused(
                        "can't be changed from the chat",
                        block,
                        changes_for(key, json!("x")),
                    );
                    assert_eq!(
                        message,
                        format!(
                            "{key} can't be changed from the chat. Tell the user to set it by hand in the config \
file {where_to}, or on the command line with --{key}"
                        ),
                        "{block}/{key}"
                    );
                    refused("can't be changed from the chat", block, changes_for(key, Value::Null));
                } else if key != "model" {
                    // `model` refuses a null (an entry needs its model), so the Python test's comparison
                    // for it is the tautology it reads as.
                    let out = checked_changes(block, &changes_for(key, Value::Null)).unwrap();
                    assert_eq!(out, vec![(key.to_string(), Value::Null)], "{block}/{key}");
                }
            }
        }
        for block in ["server", "engine", "entry"] {
            for key in API_KEYS {
                refused(
                    &format!(
                        "{key} can't be changed from the chat. Tell the user to set it by hand only on the command \
line, with --api-key or --api-key-file; a config file can't hold an API key"
                    ),
                    block,
                    changes_for(key, json!("x")),
                );
            }
            refused(
                "engine-bin can't be changed from the chat. Tell the user to set it by hand on the command line only",
                block,
                changes_for("engine-bin", json!("x")),
            );
        }
        // who gets in, programs and diagnostics, by name: a mark that goes missing shows here
        let table = flag_table::load();
        let mut expected: HashSet<String> = [
            "api-key",
            "api-key-file",
            "host",
            "web-host",
            "listen-fd",
            "allowed-host",
            "cors-origin",
            "image-url-host",
            "image-dir",
            "image-remote-only",
            "vision-exe",
            "engine-bin",
            "debug",
            "trace-dir",
            "draft-log",
            "exp",
            "totals-file",
        ]
        .iter()
        .map(|key| key.to_string())
        .collect();
        if let Some(engine) = table.get("engine") {
            for key in engine.keys() {
                if key.starts_with("diag-") || key.starts_with("dump-") || key.starts_with("trace-") {
                    expected.insert(key.clone());
                }
            }
        }
        for key in &expected {
            assert!(BY_HAND.contains(key), "{key} is no longer by hand");
        }
        for key in [
            "port",
            "conversation-cache-disk-mib",
            "conversation-cache-dir",
            "idle-unload",
            "kv",
            "alias",
            "model",
            "max-context",
            "gpu",
            "spec",
            "max-queue",
            "request-lines",
        ] {
            assert!(!BY_HAND.contains(key), "{key} should stay open to Salty");
        }
        // spellings the config reader accepts do not get around it
        for given in ["--host", "HOST", " vision_exe ", "Cors_Origin", "--API-KEY"] {
            refused("can't be changed from the chat", "server", changes_for(given, json!("x")));
        }
    }

    fn toml_from_json(value: &Value) -> Toml {
        match value {
            Value::Bool(b) => Toml::Boolean(*b),
            Value::Number(n) => n
                .as_i64()
                .map(Toml::Integer)
                .or_else(|| n.as_f64().map(Toml::Float))
                .unwrap_or(Toml::Integer(0)),
            Value::String(text) => Toml::String(text.clone()),
            Value::Array(items) => Toml::Array(items.iter().map(toml_from_json).collect()),
            Value::Object(map) => Toml::Table(
                map.iter()
                    .map(|(key, value)| (key.clone(), toml_from_json(value)))
                    .collect(),
            ),
            Value::Null => Toml::String(String::new()),
        }
    }

    #[test]
    fn a_new_path_access_or_diagnostic_flag_needs_a_mark_and_is_refused_until_then() {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/flags.toml"),
        )
        .unwrap();
        let models: Vec<String> = vec!["x".to_string()];
        for section in ["server", "engine"] {
            for (key, flag) in [
                ("new-exe", json!({"value": "PATH"})),
                ("extra-origin", json!({"value": "X"})),
                ("dump-new", json!({})),
                ("notes", json!({"value": "FILE"})),
            ] {
                let mut table = flag_table::load_from(&text).unwrap();
                // An engine entry with a value needs a type; the server's value is its metavar.
                let mut facts = flag.clone();
                if section == "engine" && facts.as_object().map_or(false, |o| !o.is_empty()) {
                    facts["type"] = json!("string");
                }
                let mut entry = serde_json::Map::new();
                entry.insert("flag".to_string(), facts);
                entry.insert("help".to_string(), json!("x"));
                table
                    .get_mut(section)
                    .unwrap()
                    .insert(key.to_string(), toml_from_json(&Value::Object(entry)));
                {
                    let entry = table.get_mut(section).unwrap().get_mut(key).unwrap();
                    assert!(flag_table::by_hand(key, entry), "{section}/{key} should be by hand without a mark");
                }
                let found = flag_table::problems(&table, &models);
                assert!(
                    found.iter().any(|line| line.contains(key) && line.contains("by_hand")),
                    "{section}/{key}: no by_hand problem in {found:?}"
                );
                // the mark clears the problem
                let facts_table = table
                    .get_mut(section)
                    .unwrap()
                    .get_mut(key)
                    .unwrap()
                    .get_mut("flag")
                    .unwrap()
                    .as_table_mut()
                    .unwrap();
                facts_table.insert("by_hand".to_string(), Toml::Boolean(false));
                let entry = table.get(section).unwrap().get(key).unwrap();
                assert!(!flag_table::by_hand(key, entry), "{section}/{key}");
                let found = flag_table::problems(&table, &models);
                assert!(
                    !found.iter().any(|line| line.contains(key) && line.contains("by_hand")),
                    "{section}/{key}: the mark did not clear it: {found:?}"
                );
            }
        }
    }

    #[test]
    fn wrong_keys_are_explained() {
        refused("did you mean max-context", "entry", changes_for("max-contxt", json!(1)));
        refused("target server", "entry", changes_for("max-queue", json!(1)));
        refused("target engine", "server", changes_for("kv", json!("int8")));
        refused("object of config keys", "entry", json!("{\"kv\": \"int8\"}"));
        refused("object of config keys", "entry", json!({}));
        refused(
            "given twice",
            "entry",
            changes_many(&[("max-context", json!(1)), ("max_context", json!(2))]),
        );
        let many: Value = (0..65)
            .map(|i| (format!("k{i}"), json!(1)))
            .collect::<serde_json::Map<_, _>>()
            .into();
        refused("at most", "entry", many);
        refused("use its name as target", "engine", changes_for("alias", json!("x")));
        refused("remove: true", "entry", changes_for("model", Value::Null));
    }

    #[test]
    fn wrong_values() {
        for value in ["--no-pool", "-x", "- a", "--model=/x"] {
            refused("can't start with a dash", "entry", changes_for("alias", json!(value)));
        }
        for value in ["a\nb", "a\0", "a\u{202e}b", "a\u{200b}b", "a\u{2028}b"] {
            refused("does not show", "entry", changes_for("alias", json!(value)));
        }
        for value in ["", "  ", &"a".repeat(5000)] {
            refused("empty or too long", "entry", changes_for("alias", json!(value)));
        }
        // A serde_json::Value cannot hold a NaN or an infinity (Number::from_f64 refuses them), so
        // Python's float("nan")/float("inf") refusals have no JSON counterpart here; the finiteness
        // guard in checked_value stays for values built another way.
        for value in [json!({"a": 1}), json!([]), json!([["x"]]), json!([true])] {
            refused("give a number", "entry", changes_for("gpu", value));
        }
        for value in [
            json!("x\", \"vision-exe\": \"/bin/sh"),
            json!("a // b"),
            json!("C:\\x\\y"),
            json!("/m/Modèle (1).basalt"),
            json!("http://a"),
            json!("-1"),
        ] {
            // One value, whatever it holds: it survives the check and the text edit.
            let out = checked_changes("entry", &changes_for("alias", value.clone())).unwrap();
            assert_eq!(out, vec![("alias".to_string(), value.clone())]);
            let text = edit_text(
                "{\"models\": [{\"model\": \"m\"}]}",
                &Target::Index(0),
                &[("alias".to_string(), value.clone())],
            );
            let config = read_config("x", Some(&text)).unwrap();
            assert_eq!(config["models"], json!([{ "model": "m", "alias": value }]));
        }
        refused("is not one of fp16", "entry", changes_for("kv", json!("q8_0")));
        refused("is not one of", "entry", changes_for("drafter", json!("eagle")));
        refused("takes a value", "entry", changes_for("max-context", json!(true)));
        refused("is a switch", "entry", changes_for("resident-experts", json!("yes")));
        refused("takes a number", "entry", changes_for("rope-scale", json!("two")));
        let out = checked_changes(
            "entry",
            &changes_many(&[
                ("--Max_Context", json!(65536)),
                ("gpu", json!([0, 1])),
                ("relaxed-drafting", json!(true)),
                ("kv", Value::Null),
            ]),
        )
        .unwrap();
        assert_eq!(
            out,
            vec![
                ("max-context".to_string(), json!(65536)),
                ("gpu".to_string(), json!([0, 1])),
                ("relaxed-drafting".to_string(), json!(true)),
                ("kv".to_string(), Value::Null),
            ]
        );
    }

    #[test]
    fn the_invisible_set_covers_the_python_test_characters() {
        // Rust's White_Space covers the line/paragraph separators; Python's isspace adds the four
        // C0/C1 separators FS/GS/RS/US.
        assert!(char::is_whitespace('\u{2028}') && char::is_whitespace('\u{2029}'));
        assert!(py_is_space('\u{1c}') && py_is_space('\u{1f}') && !char::is_whitespace('\u{1c}'));
        assert!(is_invisible('\n')
            && is_invisible('\u{200b}')
            && is_invisible('\u{202e}')
            && is_invisible('\u{2028}')
            && is_invisible('\u{2029}'));
        assert!(!is_invisible('x') && !is_invisible(' ') && !is_invisible('\u{a0}'));
    }

    #[test]
    fn find_target_names_the_block() {
        let models: Vec<Value> = vec![
            json!({ "model": "a/Big.basalt", "alias": "big", "gpu": 0 }),
            json!({ "model": "b/Small.basalt", "temperature": 0.6 }),
            json!({ "model": "b/Small.basalt", "alias": "twin" }),
        ];
        let served = vec![
            ("Served Big".to_string(), "Big.basalt".to_string()),
            ("s1".to_string(), "Small.basalt".to_string()),
            ("twin".to_string(), "Small.basalt".to_string()),
        ];
        for (name, want) in [
            ("BIG", Target::Index(0)),
            ("a/Big.basalt", Target::Index(0)),
            ("Big.basalt", Target::Index(0)),
            ("big", Target::Index(0)),
            ("served big", Target::Index(0)),
            ("s1", Target::Index(1)),
            ("models[1]", Target::Index(1)),
            ("twin", Target::Index(2)),
            ("engine", Target::Block("engine".to_string())),
            ("new", Target::New),
            ("server", Target::Block("server".to_string())),
        ] {
            assert_eq!(find_target(&json!(name), &models, &served).unwrap(), want, "{name}");
        }
        let message = find_target(&json!("Small.basalt"), &models, &served).unwrap_err();
        assert!(
            message.contains("2 entries are called Small.basalt")
                && message.contains("models[1] (Small.basalt), models[2] (twin)"),
            "{message}"
        );
        let message = find_target(&json!("models[7]"), &models, &served).unwrap_err();
        assert!(
            message.contains(
                "no model is called 'models[7]'. Use one of these as target: engine, server, big, Small.basalt, twin"
            ),
            "{message}"
        );
        for bad in [Value::Null, json!(""), json!(3), json!(["engine"])] {
            let message = find_target(&bad, &models, &served).unwrap_err();
            assert!(message.contains("target must be"), "{message}");
        }
    }
}

mod text_tests {
    use super::super::*;
    use serde_json::json;

    const TEXT: &str = r#"// my box
{
  "version": 2,
  "engine": {
    "kv": "int8", // half of fp16
    "max-context": 32768 // plenty
  },
  "models": [
    // the big one
    { "model": "a/Big.basalt", "alias": "big", "gpu": 0 },
    {
      "model": "b/Small.basalt",
      "temperature": 0.6   // calm

      // a note at the end
    },
    { "model": "b/Small.basalt", "alias": "twin" }
  ]
}
"#;

    fn sv(v: &str) -> Value {
        Value::String(v.to_string())
    }
    fn iv(v: i64) -> Value {
        Value::Number(v.into())
    }
    fn bv(v: bool) -> Value {
        Value::Bool(v)
    }
    fn nv() -> Value {
        Value::Null
    }
    fn chg(pairs: &[(&str, Value)]) -> Vec<(String, Value)> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }
    fn edit_in(text: &str, target: &Target, changes: &[(String, Value)]) -> String {
        let new = edit_text(text, target, changes);
        if text.contains("models") {
            crate::config::read_config("x.json", Some(&new)).unwrap();
        }
        new
    }
    fn edit(target: &Target, changes: &[(String, Value)]) -> String {
        edit_in(TEXT, target, changes)
    }

    // test_config_edit.py::test_a_value_changes_alone
    #[test]
    fn a_value_changes_alone() {
        assert_eq!(
            edit(&Target::Block("engine".into()), &chg(&[("kv", sv("nvfp4"))])),
            TEXT.replace("\"int8\", // half", "\"nvfp4\", // half")
        );
        assert_eq!(
            edit(&Target::Index(0), &chg(&[("gpu", iv(1))])),
            TEXT.replace("\"gpu\": 0 }", "\"gpu\": 1 }")
        );
    }

    // test_config_edit.py::test_a_new_key_joins_the_block_the_way_it_is_written
    #[test]
    fn a_new_key_joins_the_block_the_way_it_is_written() {
        assert_eq!(
            edit(&Target::Block("engine".into()), &chg(&[("spec", iv(6))])),
            TEXT.replace("32768 // plenty\n", "32768, // plenty\n    \"spec\": 6\n")
        );
        assert_eq!(
            edit(
                &Target::Index(0),
                &chg(&[("gpu", sv("0,1")), ("gpu-mode", sv("peer"))])
            ),
            TEXT.replace(
                "\"gpu\": 0 }",
                "\"gpu\": \"0,1\", \"gpu-mode\": \"peer\" }"
            )
        );
        assert_eq!(
            edit(&Target::Index(1), &chg(&[("top-k", iv(40))])),
            TEXT.replace("0.6   // calm\n", "0.6,   // calm\n      \"top-k\": 40\n")
        );
        assert_eq!(
            edit(&Target::Index(2), &chg(&[("top-k", iv(40))])),
            TEXT.replace("\"twin\" }", "\"twin\", \"top-k\": 40 }")
        );
    }

    // test_config_edit.py::test_removing_a_key
    #[test]
    fn removing_a_key() {
        assert_eq!(
            edit(&Target::Block("engine".into()), &chg(&[("kv", nv())])),
            TEXT.replace("    \"kv\": \"int8\", // half of fp16\n", "")
        );
        assert_eq!(
            edit(&Target::Block("engine".into()), &chg(&[("max-context", nv())])),
            TEXT.replace("\"int8\", //", "\"int8\" //").replace("    \"max-context\": 32768 // plenty\n", "")
        );
        assert_eq!(
            edit(&Target::Index(0), &chg(&[("gpu", nv())])),
            TEXT.replace(", \"gpu\": 0 }", " }")
        );
        assert_eq!(
            edit_text(
                "{\"engine\": {\"kv\": \"int8\", \"spec\": 4}}",
                &Target::Block("engine".into()),
                &chg(&[("kv", nv())])
            ),
            "{\"engine\": {\"spec\": 4}}"
        );
        assert_eq!(
            edit_text(
                "{\"engine\": {\"kv\": \"int8\"}}",
                &Target::Block("engine".into()),
                &chg(&[("kv", nv())])
            ),
            "{\"engine\": {}}"
        );
        let got = edit_text(
            "{\"engine\": {\"kv\": \"int8\",\n \"spec\": 4}}",
            &Target::Block("engine".into()),
            &chg(&[("spec", nv())]),
        );
        assert_eq!(serde_json::from_str::<Value>(&got).unwrap(), json!({"engine": {"kv": "int8"}}));
    }

    // test_config_edit.py::test_missing_and_empty_blocks
    #[test]
    fn missing_and_empty_blocks() {
        assert_eq!(
            edit(
                &Target::Block("server".into()),
                &chg(&[("lazy", bv(true)), ("max-queue", iv(4))])
            ),
            TEXT.replace(
                "\n  ]\n}",
                "\n  ],\n  \"server\": { \"lazy\": true, \"max-queue\": 4 }\n}"
            )
        );
        let one = "{\"version\":2,\"models\":[{\"model\":\"m\"}]}";
        assert_eq!(
            edit_in(one, &Target::Block("engine".into()), &chg(&[("kv", sv("int8"))])),
            format!("{}, \"engine\": {{ \"kv\": \"int8\" }}}}", &one[..one.len() - 1])
        );
        assert_eq!(
            edit_text(
                "{\"engine\": {}}",
                &Target::Block("engine".into()),
                &chg(&[("kv", sv("int8"))])
            ),
            "{\"engine\": { \"kv\": \"int8\" }}"
        );
        assert_eq!(
            edit_text(
                "{\n  \"engine\": {\n    // none yet\n  }\n}",
                &Target::Block("engine".into()),
                &chg(&[("kv", sv("int8"))])
            ),
            "{\n  \"engine\": {\n    \"kv\": \"int8\"\n    // none yet\n  }\n}"
        );
        assert_eq!(
            edit_text(
                "{\n  \"engine\": {\n    \"a\": 1 }\n}",
                &Target::Block("engine".into()),
                &chg(&[("kv", sv("int8"))])
            ),
            "{\n  \"engine\": {\n    \"a\": 1,\n    \"kv\": \"int8\" }\n}"
        );
    }

    // test_config_edit.py::test_windows_line_ends_and_paths
    #[test]
    fn windows_line_ends_and_paths() {
        let text = "{\r\n  \"models\": [\r\n    {\r\n      \"model\": \"C:\\\\packs\\\\{Big}, \\\"v2\\\" // x.basalt\", // drive C\r\n      \"kv\": \"int8\"\r\n    }\r\n  ]\r\n}\r\n";
        let new = edit_in(
            text,
            &Target::Index(0),
            &chg(&[("spec", iv(6)), ("kv", sv("fp8"))]),
        );
        assert_eq!(
            new,
            text.replace(
                "\"kv\": \"int8\"\r\n",
                "\"kv\": \"fp8\",\r\n      \"spec\": 6\r\n"
            )
        );
        assert!(!new.replace("\r\n", "").contains('\n'));
    }

    // test_config_edit.py::test_other_spellings_of_a_key
    #[test]
    fn other_spellings_of_a_key() {
        assert_eq!(
            edit_text(
                "{\"engine\": {\"max_context\": 1}}",
                &Target::Block("engine".into()),
                &chg(&[("max-context", iv(2))])
            ),
            "{\"engine\": {\"max_context\": 2}}"
        );
        let twice = "{\"engine\": {\"max_context\": 1, \"max-context\": 3}}";
        assert_eq!(
            edit_text(
                twice,
                &Target::Block("engine".into()),
                &chg(&[("max-context", iv(2))])
            ),
            "{\"engine\": {\"max-context\": 2}}"
        );
        assert_eq!(
            edit_text(
                twice,
                &Target::Block("engine".into()),
                &chg(&[("max-context", nv())])
            ),
            "{\"engine\": {}}"
        );
    }

    // test_config_edit.py::test_adding_an_entry
    #[test]
    fn adding_an_entry() {
        let new_entry = chg(&[("model", sv("c/N\u{eb}//w {1}.basalt")), ("alias", sv("n"))]);
        let line = "{ \"model\": \"c/N\u{eb}//w {1}.basalt\", \"alias\": \"n\" }";
        assert_eq!(
            edit(&Target::New, &new_entry),
            TEXT.replace("\"twin\" }\n", &format!("\"twin\" }},\n    {line}\n"))
        );
        for (before, after) in [
            ("{\"models\": []}", format!("{{\"models\": [{line}]}}")),
            (
                "{\n  \"models\": [] // none\n}",
                format!("{{\n  \"models\": [\n    {line}\n  ] // none\n}}"),
            ),
            (
                "{\r\n  \"models\": [\r\n    // none\r\n  ]\r\n}",
                format!("{{\r\n  \"models\": [\r\n    {line}\r\n    // none\r\n  ]\r\n}}"),
            ),
            (
                "{\"models\": [{\"model\": \"a\"}]}",
                format!("{{\"models\": [{{\"model\": \"a\"}}, {line}]}}"),
            ),
        ] {
            assert_eq!(edit_in(before, &Target::New, &new_entry), after);
        }
    }

    // test_config_edit.py::test_a_new_entry_is_written_like_the_one_before_it
    #[test]
    fn a_new_entry_is_written_like_the_one_before_it() {
        let new_entry = chg(&[("model", sv("n.basalt")), ("alias", sv("n"))]);
        for nl in ["\n", "\r\n"] {
            for (before, after) in [
                (
                    "{\n  \"models\": [\n    { // big\n      \"model\": \"a\" // x\n    } // last\n  ]\n}",
                    "{\n  \"models\": [\n    { // big\n      \"model\": \"a\" // x\n    }, // last\n    {\n      \"model\": \"n.basalt\",\n      \"alias\": \"n\"\n    }\n  ]\n}",
                ),
                (
                    "{ \"models\": [{\n\t\"model\": \"a\"\n}] }",
                    "{ \"models\": [{\n\t\"model\": \"a\"\n}, {\n\t\"model\": \"n.basalt\",\n\t\"alias\": \"n\"\n}] }",
                ),
                (
                    "{\n  \"models\": [\n    { \"model\": \"a\",\n      \"gpu\": 0 }\n  ]\n}",
                    "{\n  \"models\": [\n    { \"model\": \"a\",\n      \"gpu\": 0 },\n    { \"model\": \"n.basalt\", \"alias\": \"n\" }\n  ]\n}",
                ),
            ] {
                let b = before.replace('\n', nl);
                let a = after.replace('\n', nl);
                assert_eq!(edit_in(&b, &Target::New, &new_entry), a);
            }
        }
    }

    // test_config_edit.py::test_removing_an_entry_or_a_block
    #[test]
    fn removing_an_entry_or_a_block() {
        assert_eq!(
            remove_block(TEXT, &Target::Index(0)),
            TEXT.replace("    { \"model\": \"a/Big.basalt\", \"alias\": \"big\", \"gpu\": 0 },\n", "")
        );
        let i = TEXT.find("    {\n      \"model\": \"b/Small").unwrap();
        let j = TEXT
            .find("    { \"model\": \"b/Small.basalt\", \"alias\": \"twin\"")
            .unwrap();
        assert_eq!(remove_block(TEXT, &Target::Index(1)), format!("{}{}", &TEXT[..i], &TEXT[j..]));
        assert_eq!(
            remove_block(TEXT, &Target::Index(2)),
            TEXT.replace(
                "    },\n    { \"model\": \"b/Small.basalt\", \"alias\": \"twin\" }\n",
                "    }\n"
            )
        );
        assert_eq!(
            remove_block("{\"models\": [{\"model\": \"a\"}, {\"model\": \"b\"}]}", &Target::Index(0)),
            "{\"models\": [{\"model\": \"b\"}]}"
        );
        assert_eq!(
            remove_block("{\"models\": [{\"model\": \"a\"}, {\"model\": \"b\"}]}", &Target::Index(1)),
            "{\"models\": [{\"model\": \"a\"}]}"
        );
        for i in 0..3 {
            let mut left = crate::config::read_config("x", Some(TEXT)).unwrap()["models"]
                .as_array()
                .unwrap()
                .clone();
            left.remove(i);
            let got = crate::config::read_config("x", Some(&remove_block(TEXT, &Target::Index(i))))
                .unwrap()["models"]
                .as_array()
                .unwrap()
                .clone();
            assert_eq!(got, left);
        }
        let gone = remove_block(TEXT, &Target::Block("engine".into()));
        assert!(!crate::config::read_config("x", Some(&gone)).unwrap().as_object().unwrap().contains_key("engine"));
        assert!(gone.contains("// my box"));
    }

    // test_config_edit.py::test_every_edit_keeps_the_rest
    #[test]
    fn every_edit_keeps_the_rest() {
        let before = crate::config::read_config("x", Some(TEXT)).unwrap();
        let targets = [
            Target::Block("engine".into()),
            Target::Block("server".into()),
            Target::Index(0),
            Target::Index(1),
            Target::Index(2),
        ];
        let all_changes = [
            chg(&[("kv", sv("fp8"))]),
            chg(&[("spec", iv(3)), ("kv", nv())]),
            chg(&[("gpu", nv())]),
            chg(&[("temperature", nv()), ("a", iv(1)), ("b", iv(2))]),
        ];
        for target in &targets {
            for changes in &all_changes {
                let after = crate::config::read_config("x", Some(&edit_in(TEXT, target, changes)))
                    .unwrap();
                // The block the edit touched, with the changes applied.
                let mut block = match target {
                    Target::Index(i) => before["models"][*i].as_object().unwrap().clone(),
                    Target::Block(name) => before
                        .get(name.as_str())
                        .and_then(|v| v.as_object())
                        .cloned()
                        .unwrap_or_default(),
                    Target::New => Default::default(),
                };
                for (k, v) in changes {
                    if v.is_null() {
                        block.remove(k);
                    } else {
                        block.insert(k.clone(), v.clone());
                    }
                }
                let mut want = before.clone();
                match target {
                    Target::Index(i) => {
                        want.as_object_mut()
                            .unwrap()
                            .get_mut("models")
                            .unwrap()
                            .as_array_mut()
                            .unwrap()[*i] = Value::Object(block);
                    }
                    Target::Block(name) => {
                        let obj = want.as_object_mut().unwrap();
                        if !block.is_empty() || obj.contains_key(name.as_str()) {
                            obj.insert(name.as_str().to_string(), Value::Object(block));
                        }
                    }
                    Target::New => {}
                }
                assert_eq!(after, want, "target {target:?} changes {changes:?}");
            }
        }
    }
}

mod file_tests {
    use super::super::*;
    use crate::config::settings_view;
    use serde_json::json;
    use std::sync::Mutex as StdMutex;

    /// The `TEXT` fixture of test_config_edit.py (the `0.6,   // calm` spacing fix applied).
    const TEXT: &str = "// my box\n{\n  \"version\": 2,\n  \"engine\": {\n    \"kv\": \"int8\", // half of fp16\n    \"max-context\": 32768 // plenty\n  },\n  \"models\": [\n    // the big one\n    { \"model\": \"a/Big.basalt\", \"alias\": \"big\", \"gpu\": 0 },\n    {\n      \"model\": \"b/Small.basalt\",\n      \"temperature\": 0.6   // calm\n\n      // a note at the end\n    },\n    { \"model\": \"b/Small.basalt\", \"alias\": \"twin\" }\n  ]\n}\n";

    struct Fixture {
        dir: PathBuf,
        path: PathBuf,
    }

    fn fixture(name: &str) -> Fixture {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "basalt-config-edit-{name}-{}-{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("basalt_config.json");
        std::fs::write(&path, TEXT).unwrap();
        Fixture { dir, path }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// `self.editor(*cli)`: a server started on the fixture file with a mock engine.
    fn mock_editor(fx: &Fixture, extra: &[&str]) -> ConfigEditor {
        let path = fx.path.to_string_lossy().into_owned();
        let mut cli = vec!["--mock-engine".to_string(), "--config".to_string(), path.clone()];
        cli.extend(extra.iter().map(|s| s.to_string()));
        ConfigEditor::new(Some(&path), cli, None)
    }

    /// `self.save(e, target, changes)`: propose, then save with the proposal's own revision.
    fn save_via(e: &ConfigEditor, target: &Value, changes: Option<&Value>) -> Value {
        let proposal = e.propose(target, changes, true, false).unwrap();
        let revision = proposal
            .get("revision")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        e.save(target, changes, &revision, false).unwrap()
    }

    fn cards_value() -> Vec<Value> {
        vec![
            json!({"index": 0, "name": "RTX 5090", "gib": 32}),
            json!({"index": 1, "name": "RTX 5060 Ti", "gib": 16}),
        ]
    }

    fn cards_seam() -> Arc<dyn Fn() -> Vec<Value> + Send + Sync> {
        Arc::new(cards_value)
    }

    fn no_flags_seam() -> Arc<dyn Fn(&str) -> Result<Option<HashSet<String>>, String> + Send + Sync> {
        Arc::new(|_: &str| -> Result<Option<HashSet<String>>, String> { Ok(None) })
    }

    fn value_at(proposal: &Value, at: usize) -> Value {
        proposal
            .get("changes")
            .and_then(|v| v.as_array())
            .and_then(|a| a.get(at))
            .cloned()
            .unwrap_or(Value::Null)
    }

    // test_a_proposal_writes_nothing
    #[test]
    fn a_proposal_writes_nothing() {
        let fx = fixture("writes-nothing");
        let p = mock_editor(&fx, &[])
            .propose(&json!("big"), Some(&json!({"gpu": [0, 1], "gpu-mode": "peer"})), true, false)
            .unwrap();
        assert_eq!(
            (
                p["target"].as_str(),
                p["block"].as_str(),
                p["name"].as_str(),
                p["file"].as_str()
            ),
            (Some("models[0]"), Some("entry"), Some("big"), Some("basalt_config.json"))
        );
        assert!(p.get("paste").is_none());
        assert_eq!(
            p["changes"],
            json!([
                {"key": "gpu", "from": 0, "to": [0, 1]},
                {"key": "gpu-mode", "from": null, "to": "peer"}
            ])
        );
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), TEXT);
        let entries: Vec<String> = std::fs::read_dir(&fx.dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["basalt_config.json".to_string()]);
    }

    // test_targets
    #[test]
    fn targets() {
        let fx = fixture("targets");
        let path = fx.path.to_string_lossy().into_owned();
        let mut cli = vec!["--mock-engine".to_string(), "--config".to_string(), path.clone()];
        cli.extend(Vec::<String>::new());
        let served = Arc::new(|| {
            vec![
                ("Served Big".to_string(), "Big.basalt".to_string()),
                ("s1".to_string(), "Small.basalt".to_string()),
                ("twin".to_string(), "Small.basalt".to_string()),
            ]
        });
        let e = ConfigEditor::with_seams(Some(&path), cli, None, Some(served), None, None, None);
        for (name, want) in [
            ("BIG", "models[0]"),
            ("a/Big.basalt", "models[0]"),
            ("Big.basalt", "models[0]"),
            ("big", "models[0]"),
            ("served big", "models[0]"),
            ("s1", "models[1]"),
            ("models[1]", "models[1]"),
            ("twin", "models[2]"),
            ("engine", "engine"),
        ] {
            let got = e
                .propose(&json!(name), Some(&json!({"spec": 3})), true, false)
                .unwrap();
            assert_eq!(got["target"].as_str(), Some(want), "target {name}");
        }
        let err = e
            .propose(&json!("Small.basalt"), Some(&json!({"spec": 3})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("2 entries are called Small.basalt"), "{err}");
        assert!(err.contains("models[1] (Small.basalt), models[2] (twin)"), "{err}");
        let err = e
            .propose(&json!("models[7]"), Some(&json!({"spec": 3})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no model is called"), "{err}");
        assert!(err.contains("engine, server, big, Small.basalt, twin"), "{err}");
        for bad in [json!(null), json!(""), json!(3), json!(["engine"])] {
            let err = e
                .propose(&bad, Some(&json!({"spec": 3})), true, false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("target must be"), "{err}");
        }
    }

    // test_the_starts_own_checks
    #[test]
    fn the_starts_own_checks() {
        let fx = fixture("starts-own-checks");
        let e = mock_editor(&fx, &[]);
        for (target, changes, why) in [
            ("big", json!({"gpu": [0, 1]}), "set gpu-mode"),
            ("engine", json!({"max-context": "lots"}), "integer"),
            ("engine", json!({"max-context": 32768.0}), "integer"),
            ("big", json!({"top-p": 3}), "top_p"),
            ("server", json!({"max-loaded-models": 0}), "at least 1"),
            ("big", json!({"max-running": 999}), "1..64"),
            ("server", json!({"model-cache-mib": 1000}), "model-cache"),
        ] {
            let err = e
                .propose(&json!(target), Some(&changes), true, false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("would not start"), "{err}");
            assert!(err.contains(why), "{err} for {target} {changes}");
        }
        let err = e
            .propose(&json!("engine"), Some(&json!({"kv": "int8"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("already says so"), "{err}");
        let err = e
            .propose(&json!("engine"), Some(&json!({"spec": null})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("already says so"), "{err}");

        std::fs::write(&fx.path, TEXT.replace("\"gpu\": 0", "\"gpu\": \"0,1\"")).unwrap();
        let err = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("already has an error"), "{err}");
        assert!(err.contains("gpu-mode"), "{err}");

        // the reader takes no trailing comma
        std::fs::write(&fx.path, TEXT.replace("\"twin\" }", "\"twin\", }")).unwrap();
        let err = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not valid JSON"), "{err}");

        std::fs::remove_file(&fx.path).unwrap();
        let err = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("can't be read"), "{err}");
    }

    // test_add_rename_and_remove_a_model
    #[test]
    fn add_rename_and_remove_a_model() {
        let fx = fixture("add-rename-remove");
        let e = mock_editor(&fx, &[]);
        let p = e
            .propose(
                &json!("new"),
                Some(&json!({"alias": "third", "kv": "int8", "model": "c/Third.basalt"})),
                true, false)
            .unwrap();
        assert_eq!(p["op"].as_str(), Some("add"));
        assert_eq!(p["target"].as_str(), Some("new"));
        assert_eq!(p["name"].as_str(), Some("third"));
        let keys: Vec<&str> = p["changes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["key"].as_str().unwrap())
            .collect();
        assert_eq!(keys, vec!["model", "alias", "kv"]);
        let changes: Value = p["changes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c["key"].as_str().unwrap().to_string(), c["to"].clone()))
            .collect::<Map<String, Value>>()
            .into();
        let revision = p["revision"].as_str().unwrap().to_string();
        e.save(&json!("new"), Some(&changes), &revision, false).unwrap();
        let text = std::fs::read_to_string(&fx.path).unwrap();
        assert!(
            text.contains("\n    { \"model\": \"c/Third.basalt\", \"alias\": \"third\", \"kv\": \"int8\" }\n"),
            "{text}"
        );

        // a rename keeps the entry's other keys
        let p = e
            .propose(
                &json!("third"),
                Some(&json!({"alias": "coder", "model": "d/Other.basalt"})),
                true, false)
            .unwrap();
        let revision = p["revision"].as_str().unwrap().to_string();
        e.save(&json!("third"), Some(&json!({"alias": "coder", "model": "d/Other.basalt"})), &revision, false)
            .unwrap();
        let raw = read_config(&fx.path.to_string_lossy(), None).unwrap();
        assert_eq!(
            raw["models"][3],
            json!({"model": "d/Other.basalt", "alias": "coder", "kv": "int8"})
        );

        let err = e
            .propose(&json!("coder"), Some(&json!({"alias": "big"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("names two models"), "{err}");

        for name in ["coder", "twin", "big"] {
            let p = e
                .propose(&json!(name), None, true, true)
                .unwrap();
            assert_eq!(p["op"].as_str(), Some("remove"));
            let tos: Vec<&Value> = p["changes"].as_array().unwrap().iter().map(|c| &c["to"]).collect();
            assert!(tos.iter().all(|t| t.is_null()));
            let revision = p["revision"].as_str().unwrap().to_string();
            e.save(&json!(name), None, &revision, true).unwrap();
        }
        let raw = read_config(&fx.path.to_string_lossy(), None).unwrap();
        let models: Vec<&str> = raw["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["model"].as_str().unwrap())
            .collect();
        assert_eq!(models, vec!["b/Small.basalt"]);
        assert!(std::fs::read_to_string(&fx.path).unwrap().contains("// the big one"));

        let err = e
            .propose(&json!("Small.basalt"), None, true, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("only model"), "{err}");

        let err = e
            .propose(&json!("new"), Some(&json!({"alias": "x"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("needs \"model\""), "{err}");
        let err = e
            .propose(&json!("new"), Some(&json!({"model": null})), true, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("remove: true"), "{err}");
        let err = e
            .propose(&json!("nope"), None, true, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no model is called"), "{err}");

        for (target, changes) in [
            ("new", json!(null)),
            ("server", json!(null)),
            ("Small.basalt", json!({"kv": "int8"})),
        ] {
            let changes = if changes.is_null() {
                None
            } else {
                Some(&changes)
            };
            let err = e
                .propose(&json!(target), changes, true, true)
                .unwrap_err()
                .to_string();
            assert!(!err.is_empty());
        }
    }

    // test_adding_to_an_empty_list
    #[test]
    fn adding_to_an_empty_list() {
        let fx = fixture("empty-list");
        std::fs::write(&fx.path, "{\n  \"version\": 2,\n  \"models\": []\n}\n").unwrap();
        save_via(&mock_editor(&fx, &[]), &json!("new"), Some(&json!({"model": "a.basalt"})));
        assert_eq!(
            std::fs::read_to_string(&fx.path).unwrap(),
            "{\n  \"version\": 2,\n  \"models\": [\n    { \"model\": \"a.basalt\" }\n  ]\n}\n"
        );
    }

    // test_a_block_with_settings_only_a_person_changes_stays
    #[test]
    fn a_block_with_settings_only_a_person_changes_stays() {
        let fx = fixture("by-hand-block");
        std::fs::write(
            &fx.path,
            TEXT.replace(
                "  \"engine\": {",
                "  \"server\": { \"port\": 81, \"host\": \"0.0.0.0\" },\n  \"engine\": {",
            ),
        )
        .unwrap();
        let err = mock_editor(&fx, &[])
            .propose(&json!("server"), None, true, true)
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("host can't be changed"), "{err}");
        let p = mock_editor(&fx, &[])
            .propose(&json!("server"), Some(&json!({"port": 82})), true, false)
            .unwrap();
        assert_eq!(p["changes"], json!([{"key": "port", "from": 81, "to": 82}]));
    }

    // test_packs_on_disk
    #[test]
    fn packs_on_disk() {
        let fx = fixture("packs");
        std::fs::create_dir(fx.dir.join("a")).unwrap();
        for n in ["Big.basalt", "Other.basalt", "Split-01.basalt", "Split-02.basalt", "notes.txt"] {
            std::fs::write(fx.dir.join("a").join(n), b"").unwrap();
        }
        let e = mock_editor(&fx, &[]);
        let started = settings_view(Some(&fx.path.to_string_lossy()), &[]).unwrap();
        let v = e.view(&started);
        let a = fx.dir.join("a").to_string_lossy().into_owned();
        assert_eq!(v["packs"], json!([format!("{a}/Other.basalt"), format!("{a}/Split-01.basalt")]));
        // a name alone finds the one pack it can mean; not for a caller who may not save, who
        // learns nothing about the disk
        let p = e
            .propose(&json!("new"), Some(&json!({"model": "other"})), true, false)
            .unwrap();
        assert_eq!(value_at(&p, 0)["to"], json!(format!("{a}/Other.basalt")));
        let p = e
            .propose(&json!("new"), Some(&json!({"model": "other"})), false, false)
            .unwrap();
        assert_eq!(value_at(&p, 0)["to"], json!("other"));
    }

    // test_a_model_file_that_is_not_there
    #[test]
    fn a_model_file_that_is_not_there() {
        let fx = fixture("file-not-there");
        std::fs::create_dir(fx.dir.join("a")).unwrap();
        std::fs::create_dir(fx.dir.join("b")).unwrap();
        std::fs::write(fx.dir.join("a/Big.basalt"), b"").unwrap();
        std::fs::write(fx.dir.join("b/Small.basalt"), b"").unwrap();
        let path = fx.path.to_string_lossy().into_owned();
        let cli = vec![
            "--config".to_string(),
            path.clone(),
            "--engine-bin".to_string(),
            "basalt".to_string(),
        ];
        let e = ConfigEditor::with_seams(Some(&path), cli, Some("basalt"), None, None, Some(no_flags_seam()), None);

        let err = e
            .propose(&json!("big"), Some(&json!({"model": "a/gone.basalt"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("would not start"), "{err}");
        assert!(err.contains("file not found"), "{err}");
        assert!(err.contains("gone.basalt"), "{err}");

        let p = e
            .propose(
                &json!("big"),
                Some(&json!({"model": "/etc/gone", "kv": "int8"})),
                false, false)
            .unwrap();
        assert_eq!(p["paste"].as_str(), Some("remote"));

        let p = e
            .propose(&json!("big"), Some(&json!({"spec": 6})), true, false)
            .unwrap();
        assert_eq!(value_at(&p, 0)["to"], json!(6));
    }

    // test_a_card_this_machine_does_not_have
    #[test]
    fn a_card_this_machine_does_not_have() {
        let fx = fixture("cards");
        let e = ConfigEditor::with_seams(
            Some(&fx.path.to_string_lossy()),
            {
                let path = fx.path.to_string_lossy().into_owned();
                vec!["--mock-engine".to_string(), "--config".to_string(), path]
            },
            None,
            None,
            Some(cards_seam()),
            None,
            None,
        );
        for (changes, n) in [
            (json!({"gpu": [0, 2], "gpu-mode": "peer"}), "2"),
            (json!({"gpu": "3"}), "3"),
            (json!({"gpu": 7}), "7"),
        ] {
            let err = e
                .propose(&json!("big"), Some(&changes.clone()), true, false)
                .unwrap_err()
                .to_string();
            assert_eq!(
                err,
                format!("gpu: this machine has no card {n}. Its cards: 0 (RTX 5090, 32 GiB), 1 (RTX 5060 Ti, 16 GiB)")
            );
            // who may not save is told nothing
            let p = e.propose(&json!("big"), Some(&changes.clone()), false, false).unwrap();
            assert_eq!(p["paste"].as_str(), Some("remote"));
        }
        // cards not known: nothing to say
        let p = mock_editor(&fx, &[])
            .propose(&json!("big"), Some(&json!({"gpu": [0, 2], "gpu-mode": "peer"})), true, false)
            .unwrap();
        assert!(p.get("paste").is_none());

        let p = e
            .propose(&json!("big"), Some(&json!({"gpu": "0,1", "gpu-mode": "peer"})), true, false)
            .unwrap();
        assert_eq!(p["op"].as_str(), Some("set"));
        let p = e
            .propose(&json!("big"), Some(&json!({"gpu": "all", "gpu-mode": "peer"})), true, false)
            .unwrap();
        assert_eq!(p["op"].as_str(), Some("set"));

        assert_eq!(e.view(&json!({}))["cards"], json!(cards_value()));

        // the vision key follows CUDA_VISIBLE_DEVICES when it is set
        let had = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        std::env::remove_var("CUDA_VISIBLE_DEVICES");
        let err = e
            .propose(&json!("big"), Some(&json!({"vision": 4})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("vision: this machine has no card 4"), "{err}");
        if let Some(v) = had {
            std::env::set_var("CUDA_VISIBLE_DEVICES", v);
        }
    }

    // test_the_size_of_a_new_pack
    #[test]
    fn the_size_of_a_new_pack() {
        let fx = fixture("pack-size");
        std::fs::create_dir(fx.dir.join("p")).unwrap();
        fn sparse(path: &Path, bytes: u64) {
            let f = std::fs::File::create(path).unwrap();
            f.set_len(bytes).unwrap();
        }
        sparse(&fx.dir.join("p/One.basalt"), 3 * 2_u64.pow(30));
        sparse(&fx.dir.join("p/Two-01.basalt"), 2 * 2_u64.pow(30));
        sparse(&fx.dir.join("p/Two-02.basalt"), 3 * 2_u64.pow(29));
        sparse(&fx.dir.join("p/Twofold-02.basalt"), 9 * 2_u64.pow(30));
        let e = ConfigEditor::with_seams(
            Some(&fx.path.to_string_lossy()),
            {
                let path = fx.path.to_string_lossy().into_owned();
                vec!["--mock-engine".to_string(), "--config".to_string(), path]
            },
            None,
            None,
            Some(cards_seam()),
            None,
            None,
        );
        for (name, gib) in [("One", json!(3.0)), ("Two-01", json!(3.5))] {
            let p = e
                .propose(&json!("new"), Some(&json!({"model": format!("p/{name}.basalt")})), true, false)
                .unwrap();
            assert_eq!(
                p["pack"],
                json!({"gib": gib, "cards": cards_value()}),
                "pack of {name}"
            );
        }
        let p = e
            .propose(&json!("new"), Some(&json!({"model": "p/One.basalt"})), false, false)
            .unwrap();
        assert!(p.get("pack").is_none());
        let p = e
            .propose(&json!("big"), Some(&json!({"spec": 6})), true, false)
            .unwrap();
        assert!(p.get("pack").is_none());
    }

    // test_a_flag_the_model_lacks
    #[test]
    fn a_flag_the_model_lacks() {
        let fx = fixture("flag-lacks");
        let calls: Arc<StdMutex<Vec<Vec<String>>>> = Arc::new(StdMutex::new(Vec::new()));
        let record = calls.clone();
        let run = Arc::new(move |cmd: &[String]| {
            record.lock().unwrap().push(cmd.to_vec());
            Ok(PlanRun {
                returncode: 2,
                stdout: String::new(),
                stderr: "unknown argument: --drafter".to_string(),
            })
        });
        let path = fx.path.to_string_lossy().into_owned();
        let cli = vec!["--mock-engine".to_string(), "--config".to_string(), path.clone()];
        let e = ConfigEditor::with_seams(
            Some(&path),
            cli,
            Some("basalt"),
            None,
            None,
            Some(no_flags_seam()),
            Some(run),
        );
        let err = e
            .propose(&json!("big"), Some(&json!({"drafter": "mtp"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("this model has no setting drafter"), "{err}");
        let seen = calls.lock().unwrap();
        assert_eq!(
            seen[0],
            vec![
                "basalt",
                "--model",
                &fx.dir.join("a/Big.basalt").to_string_lossy(),
                "--gpu-plan",
                "--drafter",
                "mtp",
                "--help",
            ]
        );
    }

    // test_what_keeps_a_change_from_working
    #[test]
    fn what_keeps_a_change_from_working() {
        let fx = fixture("notes");
        let e = mock_editor(&fx, &["--max-context=8192", "--kv", "fp8"]);
        let p = e
            .propose(
                &json!("engine"),
                Some(&json!({"kv": "nvfp4", "max-context": 65536, "temperature": 1})),
                true, false)
            .unwrap();
        assert_eq!(
            p["notes"],
            json!([
                {"kind": "command-line", "key": "kv"},
                {"kind": "command-line", "key": "max-context"},
                {"kind": "own", "key": "temperature", "names": ["Small.basalt"]}
            ])
        );
    }

    // test_save_keeps_the_file_and_a_backup
    #[test]
    fn save_keeps_the_file_and_a_backup() {
        let fx = fixture("save-backup");
        std::fs::set_permissions(&fx.path, std::fs::Permissions::from_mode(0o640)).unwrap();
        let mut raw = BOM.to_vec();
        raw.extend_from_slice(TEXT.as_bytes());
        std::fs::write(&fx.path, &raw).unwrap();
        let e = mock_editor(&fx, &[]);
        let done = save_via(&e, &json!("engine"), Some(&json!({"max-context": 65536})));
        assert_eq!(done["status"].as_str(), Some("saved"));
        assert_eq!(done["backup"].as_str(), Some("basalt_config.prev.json"));
        let mut expected = raw.clone();
        let at = expected
            .windows(b"32768".len())
            .position(|w| w == b"32768")
            .unwrap();
        expected[at..at + 5].copy_from_slice(b"65536");
        assert_eq!(std::fs::read(&fx.path).unwrap(), expected);
        let prev = fx.dir.join("basalt_config.prev.json");
        assert_eq!(std::fs::read(&prev).unwrap(), raw);
        for f in [&fx.path, &prev] {
            assert_eq!(std::fs::metadata(f).unwrap().mode() & 0o7777, 0o640);
        }
        let mut entries: Vec<String> = std::fs::read_dir(&fx.dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        entries.sort();
        assert_eq!(entries, vec!["basalt_config.json".to_string(), "basalt_config.prev.json".to_string()]);

        // a second save keeps the version from before the first; an edit by hand in between is kept instead
        save_via(&e, &json!("engine"), Some(&json!({"spec": 6})));
        assert_eq!(std::fs::read(&prev).unwrap(), raw);
        let body = std::fs::read(&fx.path).unwrap();
        let body: &[u8] = if body.starts_with(&BOM) {
            &body[BOM.len()..]
        } else {
            &body
        };
        let mut mine = String::from_utf8(body.to_vec()).unwrap();
        mine.push_str("// by hand\n");
        std::fs::write(&fx.path, mine.as_bytes()).unwrap();
        save_via(&e, &json!("engine"), Some(&json!({"spec": 7})));
        assert_eq!(std::fs::read_to_string(&prev).unwrap(), mine);
        // and so is the file a new start read
        let now = std::fs::read_to_string(&fx.path).unwrap();
        save_via(&mock_editor(&fx, &[]), &json!("engine"), Some(&json!({"spec": 8})));
        assert_eq!(std::fs::read_to_string(&prev).unwrap(), now);
    }

    // test_a_file_changed_since_is_a_conflict
    #[test]
    fn a_file_changed_since_is_a_conflict() {
        let fx = fixture("conflict");
        let e = mock_editor(&fx, &[]);
        let revision = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap()["revision"]
            .as_str()
            .unwrap()
            .to_string();
        std::fs::write(&fx.path, format!("{TEXT}\n")).unwrap();
        // Python also tries None, which behaves as any revision that is not the file's sha
        for r in [revision.clone(), String::new(), "5".to_string()] {
            let err = e
                .save(&json!("engine"), Some(&json!({"spec": 6})), &r, false)
                .unwrap_err();
            assert!(matches!(err, EditError::Conflict(_)), "{err}");
        }
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), format!("{TEXT}\n"));
        let entries: Vec<String> = std::fs::read_dir(&fx.dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries.len(), 1);
    }

    // test_a_change_between_the_check_and_the_write_is_a_conflict
    // Python mocks `_edit` to change the file after the edit; the guard under test is `write`'s sha
    // check, so this drives it directly.
    #[test]
    fn a_change_between_the_check_and_the_write_is_a_conflict() {
        let fx = fixture("late-change");
        let e = mock_editor(&fx, &[]);
        let revision = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap()["revision"]
            .as_str()
            .unwrap()
            .to_string();
        std::fs::write(&fx.path, "other").unwrap();
        let err = e.write("anything", &revision).unwrap_err();
        assert!(matches!(err, EditError::Conflict(_)), "{err}");
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), "other");
    }

    // test_a_read_only_file_or_folder_gives_lines_to_paste
    #[test]
    fn a_read_only_file_or_folder_gives_lines_to_paste() {
        let fx = fixture("read-only");
        for what in [&fx.path, &fx.dir] {
            let mode = std::fs::metadata(what).unwrap().mode();
            std::fs::set_permissions(what, std::fs::Permissions::from_mode(mode & !0o222)).unwrap();
            let p = mock_editor(&fx, &[])
                .propose(&json!("engine"), Some(&json!({"spec": 6, "kv": null})), true, false)
                .unwrap();
            std::fs::set_permissions(what, std::fs::Permissions::from_mode(mode)).unwrap();
            assert_eq!(p["paste"].as_str(), Some("read-only"));
            assert!(p.get("revision").is_none());
            assert_eq!(p["add"].as_str(), Some("\"spec\": 6"));
            assert_eq!(
                p["changes"],
                json!([
                    {"key": "spec", "from": null, "to": 6},
                    {"key": "kv", "from": "int8", "to": null}
                ])
            );
        }
    }

    // test_a_proposal_carries_no_other_text_of_the_file
    #[test]
    fn a_proposal_carries_no_other_text_of_the_file() {
        let fx = fixture("no-other-text");
        std::fs::write(&fx.path, TEXT.replace("half of fp16", "token s3cret")).unwrap();
        let p = mock_editor(&fx, &[])
            .propose(&json!("engine"), Some(&json!({"kv": "fp8"})), true, false)
            .unwrap();
        assert!(!serde_json::to_string(&p).unwrap().contains("s3cret"));
        let p = mock_editor(&fx, &[])
            .propose(&json!("engine"), Some(&json!({"kv": "fp8", "spec": 6})), false, false)
            .unwrap();
        assert_eq!(p["paste"].as_str(), Some("remote"));
        assert_eq!(p["add"].as_str(), Some("\"kv\": \"fp8\",\n\"spec\": 6"));
        assert!(!serde_json::to_string(&p).unwrap().contains("s3cret"));
    }

    // test_a_symlink_stays_and_its_target_changes
    #[test]
    fn a_symlink_stays_and_its_target_changes() {
        let fx = fixture("symlink");
        std::fs::create_dir(fx.dir.join("dots")).unwrap();
        let real = fx.dir.join("dots/basalt.json");
        std::fs::rename(&fx.path, &real).unwrap();
        std::os::unix::fs::symlink(&real, &fx.path).unwrap();
        save_via(&mock_editor(&fx, &[]), &json!("engine"), Some(&json!({"spec": 6})));
        assert!(std::fs::symlink_metadata(&fx.path).unwrap().file_type().is_symlink());
        assert!(std::fs::read_to_string(&real).unwrap().contains("\"spec\": 6"));
        assert_eq!(
            std::fs::read_to_string(fx.dir.join("dots/basalt.prev.json")).unwrap(),
            TEXT
        );
    }

    // test_no_config_file
    #[test]
    fn no_config_file() {
        let fx = fixture("no-config");
        std::fs::write(fx.dir.join("m.basalt"), b"").unwrap();
        let pack = fx.dir.join("m.basalt").to_string_lossy().into_owned();
        let cli = vec![
            "--model".to_string(),
            pack,
            "--engine-bin".to_string(),
            "basalt".to_string(),
        ];
        let e = ConfigEditor::new(None, cli, None);
        let p = e
            .propose(
                &json!("m"),
                Some(&json!({"gpu": [0, 1], "gpu-mode": "peer", "kv": "int8", "resident-experts": true})),
                true, false)
            .unwrap();
        assert_eq!(p["paste"].as_str(), Some("no-file"));
        assert_eq!(
            p["add"].as_str(),
            Some("--gpu 0,1 --gpu-mode peer --kv int8 --resident-experts")
        );
        let err = e
            .propose(&json!("m"), Some(&json!({"gpu": [0, 1]})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("set gpu-mode"), "{err}");
        let err = e
            .propose(&json!("m"), Some(&json!({"max-context": "lots"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("integer"), "{err}");
        let err = e
            .propose(&json!("m"), Some(&json!({"kv": null})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("leave out"), "{err}");
        let p = e
            .propose(&json!("m"), Some(&json!({"alias": "my model"})), true, false)
            .unwrap();
        assert_eq!(p["add"].as_str(), Some("--alias 'my model'"));
        for (target, changes, remove) in [
            (json!("new"), json!({"model": "x"}), false),
            (json!("m"), json!(null), true),
        ] {
            let changes = if changes.is_null() { None } else { Some(&changes) };
            let err = e
                .propose(&target, changes, true, remove)
                .unwrap_err()
                .to_string();
            assert!(err.contains("without a config file"), "{err}");
        }
        let err = e
            .save(&json!("m"), Some(&json!({"kv": "int8"})), "x", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("without a config file"), "{err}");
    }

    // test_the_view_shows_a_saved_change_beside_the_running_settings
    #[test]
    fn the_view_shows_a_saved_change_beside_the_running_settings() {
        let fx = fixture("view");
        let e = mock_editor(&fx, &[]);
        let started = settings_view(Some(&fx.path.to_string_lossy()), &[]).unwrap();
        let v = e.view(&started);
        assert!(v.get("config_on_disk").is_none());
        save_via(&e, &json!("engine"), Some(&json!({"spec": 6})));
        let v = e.view(&started);
        assert_eq!(v["config"]["engine"]["spec"], Value::Null);
        assert_eq!(v["config_on_disk"]["engine"]["spec"], json!(6));
    }
}
