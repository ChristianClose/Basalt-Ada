mod tests {
    use super::super::*;
    use serde_json::json;

    /// The test's config text, `test_config_text.py`'s `TEXT`.
    const TEXT: &str = r#"{
  "version": 2, // two
  "server": { "port": 8080 },
  "engine": {
    "kv": "fp8"
  },
  // "api-key": "s3cret",
  "models": [
    { "model": "m.basalt", "alias": "a" }
  ]
}
"#;

    #[test]
    fn secrets_are_dots_and_come_back() {
        // test_config_text.py::test_secrets_are_dots_and_come_back, the pure hide/unhide loop.
        for text in [
            r#"{"key": ["a", "b"], "token": 12, "turn-token": 5}"#,
            r#"{"password": "a\"b", "secret": "x"}"#,
        ] {
            let (hidden, values) = hide(text);
            assert_eq!(unhide(&hidden, &values), text, "the dots come back under their key");
            assert_eq!(values.len(), 2, "both secret values are collected");
            assert!(hidden.contains(DOTS), "the secret shows as dots");
            assert!(
                !hidden.replace('}', "]").contains("12]"),
                "the number 12 is not left visible beside a closer"
            );
        }
    }

    #[test]
    fn dots_under_another_key_stay_dots() {
        // unhide restores only under a key that hides its value; elsewhere the dots stay.
        let text = r#"{"api-key": "s3cret"}"#;
        let (hidden, values) = hide(text);
        assert_eq!(values, vec!["\"s3cret\"".to_string()]);
        assert_eq!(unhide(&hidden, &values), text);
        let moved = hidden.replace("\"api-key\"", "\"alias\"");
        assert_eq!(unhide(&moved, &values), moved, "under a non-secret key the dots stay");
    }

    #[test]
    fn dots_are_stable_and_say_nothing() {
        assert_eq!(dots("s3cret"), dots("s3cret"), "the same value gets the same dots");
        assert_ne!(dots("s3cret"), dots("n3w"), "a different value gets different dots");
        assert!(dots("s3cret").starts_with(DOTS));
        assert_eq!(dots("s3cret").chars().count(), DOTS.chars().count() + 6);
    }

    #[test]
    fn hides_is_the_secret_name_test() {
        assert!(hides("api-key"));
        assert!(hides("apiKey"));
        assert!(hides("token"));
        assert!(hides("password"));
        assert!(hides("secret"));
        assert!(!hides("turn-token"), "the engine's token flags are token ids");
        assert!(!hides("port"));
        assert!(!hides("alias"));
    }

    #[test]
    fn a_browser_that_may_not_save_gets_no_comments() {
        // test_config_text.py::test_a_browser_that_may_not_save_gets_no_comments, the bare() half.
        let bare_text = bare(TEXT);
        assert!(!bare_text.contains("//"), "the comments are gone");
        let parsed: Value = serde_json::from_str(&bare_text).expect("the comment-free text is valid JSON");
        assert_eq!(parsed["version"], json!(2));
        assert_eq!(parsed["server"]["port"], json!(8080));
        assert_eq!(parsed["engine"]["kv"], json!("fp8"));
        assert!(parsed["models"].is_array());
    }

    #[test]
    fn commas_fixes_missing_and_extra_commas() {
        assert_eq!(commas("{\"a\": 1\n\"b\": 2}"), "{\"a\": 1,\n\"b\": 2}");
        assert_eq!(commas("{\"abc\": 1}"), "{\"abc\": 1}");
        assert_eq!(commas("{\"a\": \"\"}"), "{\"a\": \"\"}");
        assert_eq!(commas("{\"a\": 1,}"), "{\"a\": 1}");
        assert_eq!(commas("{\"a\": [1,2], \"b\": 3}"), "{\"a\": [1,2], \"b\": 3}");
        assert_eq!(commas("{\"a\": 1,\n \"b\": 2,\n}"), "{\"a\": 1,\n \"b\": 2\n}");
        assert_eq!(commas("{\"ab\": 1\n\"cd\": 2}"), "{\"ab\": 1,\n\"cd\": 2}");
        assert_eq!(commas("[1 2]"), "[1, 2]");
    }

    #[test]
    fn commas_keeps_character_positions_across_multibyte_comments() {
        // without_comments blanks a multi-byte comment code point with one space: character
        // positions survive, so the fixes still land on the right characters.
        let text = "{\n  \"a\": 1 // 你\n}\n";
        assert_eq!(commas(text), "{\n  \"a\": 1 // 你\n}\n");
        let text = "{\n  \"a\": 1\n  \"b\": 2 // 你\n}\n";
        assert_eq!(commas(text), "{\n  \"a\": 1,\n  \"b\": 2 // 你\n}\n");
    }

    #[test]
    fn reads_recognises_a_json_object() {
        assert!(reads(TEXT));
        assert!(!reads("{"));
        assert!(!reads("[1]"), "a list is not an object");
        assert!(!reads("123"), "a number is not an object");
    }
}

mod text_tests {
    //! The `ConfigText` tests: `test_config_text.py`'s `Text` class, case for case.

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{json, Map, Value};

    use super::super::*;

    /// The test's config text, `test_config_text.py`'s `TEXT`.
    const TEXT: &str = r#"{
  "version": 2, // two
  "server": { "port": 8080 },
  "engine": {
    "kv": "fp8"
  },
  // "api-key": "s3cret",
  "models": [
    { "model": "m.basalt", "alias": "a" }
  ]
}
"#;

    struct Fixture {
        dir: PathBuf,
        path: PathBuf,
    }

    fn fixture(name: &str) -> Fixture {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("basalt-config-text-{name}-{}-{nanos}", std::process::id()));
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

    /// `setUp`: a config file holding `TEXT` and a `ConfigText` over it with a mock engine.
    fn setup() -> (Fixture, ConfigText) {
        let fx = fixture("text");
        let path = fx.path.to_string_lossy().into_owned();
        let editor = ConfigEditor::new(
            Some(&path),
            vec!["--mock-engine".to_string(), "--config".to_string(), path.clone()],
            None,
        );
        let tab = ConfigText::new(editor);
        (fx, tab)
    }

    /// `self.read(local, revision)`.
    fn read(tab: &ConfigText, local: bool, revision: Option<&str>) -> Value {
        tab.read(revision, local).unwrap()
    }

    /// `self.problems(old, new, here)`: the problems of `TEXT` with `old` replaced by `new`.
    fn problems_of(tab: &ConfigText, old: &str, new: &str, here: bool) -> Vec<(u64, String)> {
        assert!(TEXT.contains(old), "{old} is not in the test's config text");
        let text = TEXT.replace(old, new);
        let got = tab.check(&json!(text), true, here).unwrap();
        got["problems"]
            .as_array()
            .expect("the check answers its problems")
            .iter()
            .map(|p| (p["line"].as_u64().unwrap(), p["message"].as_str().unwrap().to_string()))
            .collect()
    }

    /// `self.merged(mine, disk, *picks)`: what becomes of an edit of `TEXT` when the file changed
    /// to `disk`.
    fn merged(
        fx: &Fixture,
        tab: &ConfigText,
        mine: &dyn Fn(&str) -> String,
        disk: &dyn Fn(&str) -> String,
        picks: &[&str],
    ) -> Value {
        std::fs::write(&fx.path, TEXT).unwrap();
        let base = read(tab, true, None)["text"].as_str().unwrap().to_string();
        std::fs::write(&fx.path, disk(TEXT)).unwrap();
        let picks_json: Vec<Value> = picks.iter().map(|p| json!(p)).collect();
        let got = tab
            .merge(&json!(base), &json!(mine(&base)), &json!(picks_json), true, None)
            .unwrap();
        assert_eq!(got["revision"], read(tab, true, None)["revision"]);
        got
    }

    /// Python's `str.title()`: each word's first letter upper case, the rest lower.
    fn py_title(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut start = true;
        for c in text.chars() {
            if c.is_alphabetic() {
                if start {
                    out.extend(c.to_uppercase());
                } else {
                    out.extend(c.to_lowercase());
                }
                start = false;
            } else {
                out.push(c);
                start = true;
            }
        }
        out
    }

    #[test]
    fn problems_by_line() {
        // test_config_text.py::test_problems_by_line.
        let (_fx, tab) = setup();
        assert_eq!(problems_of(&tab, "8080", "8081", true), Vec::<(u64, String)>::new());
        assert_eq!(
            problems_of(&tab, "\"port\"", "\"prot\"", true),
            vec![(3, "prot: not a setting; did you mean port?".to_string())]
        );
        assert_eq!(
            problems_of(&tab, "\"alias\": \"a\"", "\"gpu-mod\": \"peer\"", true),
            vec![(9, "gpu-mod: not a setting; did you mean gpu-mode?".to_string())]
        );
        assert_eq!(
            problems_of(&tab, "2, //", "2 //", true),
            vec![(2, "a comma is missing after this".to_string())]
        );
        assert_eq!(
            problems_of(&tab, "\"fp8\"", "\"fp8", true),
            vec![(5, "this text has no closing quote".to_string())]
        );
        assert_eq!(problems_of(&tab, "8080", "\"x\"", true)[0].0, 3);
        let lines: Vec<u64> = problems_of(&tab, "\"kv\": \"fp8\"", "\"port\": 1,\n\"nonsense-key\": 1", true)
            .into_iter()
            .map(|(line, _)| line)
            .collect();
        assert_eq!(lines, vec![5, 6]);
        assert_eq!(
            problems_of(&tab, "\"kv\": \"fp8\"", "\"kv\": \"fp8\",\n\"kv\": \"int8\"", true),
            vec![(6, "kv: already set in this block".to_string())]
        );
    }

    #[test]
    fn a_missing_model_file() {
        // test_config_text.py::test_a_missing_model_file.
        let (fx, mut tab) = setup();
        let path = fx.path.to_string_lossy().into_owned();
        tab.editor.cli = vec![
            "--engine-bin".to_string(),
            "/no/basalt".to_string(),
            "--config".to_string(),
            path,
        ];
        tab.editor.engine_bin = None;
        let missing = fx.path.parent().unwrap().join("m.basalt");
        assert_eq!(
            problems_of(&tab, "8080", "8081", true),
            vec![(9, format!("model: file not found: {}", missing.display()))]
        );
    }

    #[test]
    fn secrets_are_dots_and_come_back() {
        // test_config_text.py::test_secrets_are_dots_and_come_back.
        let (fx, tab) = setup();
        let got = read(&tab, true, None);
        assert!(!got.to_string().contains("s3cret"), "the secret is not in the page's field");
        let text = got["text"].as_str().unwrap().to_string();
        assert!(text.contains(DOTS), "the secret shows as dots");
        let saved = tab
            .save(&json!(text.replace("8080", "8081")), got["revision"].as_str().unwrap(), true)
            .unwrap();
        assert_eq!(saved["status"], json!("saved"));
        assert_eq!(
            std::fs::read_to_string(&fx.path).unwrap(),
            TEXT.replace("8080", "8081"),
            "the saved text carries the real secret"
        );
        // under another key the dots stay dots, and the text is refused
        let dots = text.split("\"api-key\": ").nth(1).unwrap().split(',').next().unwrap().to_string();
        let moved = text.replace("\"alias\": \"a\"", &format!("\"alias\": {dots}"));
        let checked = tab.check(&json!(moved), true, true).unwrap();
        assert_eq!(
            checked["problems"],
            json!([{"line": 9, "message": "a hidden value can't move to another key"}])
        );
        for text in [
            r#"{"key": ["a", "b"], "token": 12, "turn-token": 5}"#,
            r#"{"password": "a\"b", "secret": "x"}"#,
        ] {
            let (hidden, values) = hide(text);
            assert_eq!(unhide(&hidden, &values), text, "the dots come back under their key");
            assert_eq!(values.len(), 2, "both secret values are collected");
            assert!(
                !hidden.replace('}', "]").contains("12]"),
                "the number 12 is not left visible beside a closer"
            );
        }
        // a value that changed on disk is the new one, not what the dots stood for
        let got = merged(&fx, &tab, &|t| t.replace("8080", "8082"), &|t| t.replace("s3cret", "n3w"), &[]);
        let saved = tab
            .save(&got["text"], got["revision"].as_str().unwrap(), true)
            .unwrap();
        assert_eq!(saved["status"], json!("saved"));
        assert_eq!(
            std::fs::read_to_string(&fx.path).unwrap(),
            TEXT.replace("8080", "8082").replace("s3cret", "n3w")
        );
    }

    #[test]
    fn a_browser_that_may_not_save_gets_no_comments() {
        // test_config_text.py::test_a_browser_that_may_not_save_gets_no_comments.
        let (_fx, tab) = setup();
        let got = read(&tab, false, None);
        assert_eq!(got["why"], json!("remote"));
        assert!(!got["text"].as_str().unwrap().contains("//"), "no comments for a remote browser");
        let expected: Value = serde_json::from_str(&bare(TEXT)).unwrap();
        let seen: Value = serde_json::from_str(got["text"].as_str().unwrap()).unwrap();
        assert_eq!(seen, expected);
        assert!(tab.check(&json!(TEXT), false, false).is_err(), "a remote browser cannot check");
        assert!(
            tab.merge(&json!(TEXT), &json!(TEXT), &json!([]), false, None).is_err(),
            "a remote browser cannot merge"
        );
    }

    #[test]
    fn a_change_of_saltys() {
        // test_config_text.py::test_a_change_of_saltys.
        let (_fx, tab) = setup();
        let got = tab
            .preview(&json!("engine"), &json!({"kv": "int8", "max-context": 4096}), false, true)
            .unwrap();
        let (_, values) = hide(TEXT);
        assert_eq!(
            unhide(got["text"].as_str().unwrap(), &values),
            TEXT.replace("\"fp8\"", "\"int8\",\n    \"max-context\": 4096")
        );
        assert_eq!(got["revision"], read(&tab, true, None)["revision"]);
    }

    #[test]
    fn an_edit_and_salty_on_the_lines_beside_it() {
        // test_config_text.py::test_an_edit_and_salty_on_the_lines_beside_it.
        let (fx, tab) = setup();
        let got = merged(
            &fx,
            &tab,
            &|t| t.replace("fp8", "nvfp4"),
            &|t| t.replace("\"fp8\"", "\"fp8\",\n    \"max-context\": 4096"),
            &[],
        );
        assert!(
            got["text"].as_str().unwrap().contains("    \"kv\": \"nvfp4\",\n    \"max-context\": 4096\n  },"),
            "{}",
            got["text"]
        );
        assert_eq!(got["base"], read(&tab, true, None)["text"]);
        // both add at one place
        let got = merged(
            &fx,
            &tab,
            &|t| t.replace("\"fp8\"", "\"fp8\",\n    \"spec\": 4"),
            &|t| t.replace("\"fp8\"", "\"fp8\",\n    \"max-context\": 4096"),
            &[],
        );
        assert!(
            got["text"].as_str().unwrap().contains("    \"kv\": \"fp8\",\n    \"max-context\": 4096,\n    \"spec\": 4\n  },"),
            "{}",
            got["text"]
        );
        // a file that says what the edit says leaves nothing to save
        let got = merged(&fx, &tab, &|t| t.replace("8080", "1"), &|t| t.replace("8080", "1"), &[]);
        assert_eq!(got["text"], got["base"]);
    }

    #[test]
    fn saltys_change_on_an_unsaved_edit() {
        // test_config_text.py::test_saltys_change_on_an_unsaved_edit.
        let (fx, tab) = setup();
        let base = read(&tab, true, None)["text"].as_str().unwrap().to_string();
        let change = (json!("engine"), json!({"kv": "int8", "max-context": 4096}), false);
        let got = tab
            .merge(&json!(base), &json!(base.replace("8080", "1")), &json!([]), true, Some(change.clone()))
            .unwrap();
        let text = got["text"].as_str().unwrap().to_string();
        assert!(text.contains("\"port\": 1"), "{text}");
        assert!(
            text.contains("    \"kv\": \"int8\",\n    \"max-context\": 4096\n  },"),
            "{text}"
        );
        assert_eq!(got["base"], json!(base), "the base is the file as it was");
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), TEXT, "nothing is written");
        // both changed the kv line
        let both = base.replace("fp8", "nvfp4");
        let asked = tab
            .merge(&json!(base), &json!(both), &json!([]), true, Some(change.clone()))
            .unwrap();
        let rows: Vec<Value> = asked["rows"].as_array().unwrap().clone();
        assert!(rows.contains(&json!(["?", "0"])), "{rows:?}");
        let picked = tab
            .merge(&json!(base), &json!(both), &json!(["mine"]), true, Some(change.clone()))
            .unwrap();
        assert!(
            picked["text"].as_str().unwrap().contains("\"kv\": \"nvfp4\",\n    \"max-context\": 4096"),
            "{}",
            picked["text"]
        );
        // the file changed too: all three
        std::fs::write(&fx.path, TEXT.replace("two", "zwei")).unwrap();
        let got = tab
            .merge(
                &json!(base),
                &json!(base.replace("8080", "1")),
                &json!([]),
                true,
                Some((json!("engine"), json!({"kv": "int8", "max-context": 4096}), false)),
            )
            .unwrap();
        let text = got["text"].as_str().unwrap().to_string();
        for x in ["zwei", "\"port\": 1", "int8"] {
            assert!(text.contains(x), "{x} is in the merged text: {text}");
        }
    }

    #[test]
    fn the_same_line_changed_twice() {
        // test_config_text.py::test_the_same_line_changed_twice.
        let (fx, tab) = setup();
        let mine = |t: &str| t.replace("fp8", "nvfp4").replace("8080", "1");
        let disk = |t: &str| t.replace("fp8", "int8");
        let got = merged(&fx, &tab, &mine, &disk, &[]);
        let rows: Vec<Value> = got["rows"].as_array().unwrap().clone();
        let at = rows
            .iter()
            .position(|r| *r == json!(["?", "0"]))
            .expect("an open place is asked about");
        assert_eq!(
            &rows[at - 2..at],
            &[
                json!(["-", "    \"kv\": \"int8\""]),
                json!(["+", "    \"kv\": \"nvfp4\""])
            ][..]
        );
        assert!(
            rows.contains(&json!([" ", "  \"server\": { \"port\": 1 },"])),
            "{rows:?}"
        );
        for (pick, kv) in [("mine", "nvfp4"), ("file", "int8")] {
            let got = merged(&fx, &tab, &mine, &disk, &[pick]);
            let text = got["text"].as_str().unwrap();
            assert!(text.contains(&format!("\"kv\": \"{kv}\"")), "{text}");
            assert!(text.contains("\"port\": 1"), "{text}");
        }
    }

    #[test]
    fn an_edit_inside_what_went_is_asked_about() {
        // test_config_text.py::test_an_edit_inside_what_went_is_asked_about.
        let (fx, tab) = setup();
        let two = TEXT.replace(
            "\"a\" }",
            "\"a\" },\n    {\n      \"model\": \"n.basalt\",\n      \"spec\": 3\n    }",
        );
        std::fs::write(&fx.path, &two).unwrap();
        let base = read(&tab, true, None)["text"].as_str().unwrap().to_string();
        std::fs::write(&fx.path, TEXT).unwrap();
        let got = tab
            .merge(
                &json!(base),
                &json!(base.replace("\"spec\": 3", "\"spec\": 4")),
                &json!([]),
                true,
                None,
            )
            .unwrap();
        let rows: Vec<Value> = got["rows"].as_array().unwrap().clone();
        assert_eq!(
            rows.iter().filter(|r| r[0] == json!("?")).count(),
            1,
            "{rows:?}"
        );
    }

    #[test]
    fn an_edit_that_cannot_be_read_waits() {
        // test_config_text.py::test_an_edit_that_cannot_be_read_waits.
        let (fx, tab) = setup();
        let got = merged(
            &fx,
            &tab,
            &|t| t.replace("2, //", "2 //"),
            &|t| t.replace("fp8", "int8"),
            &[],
        );
        assert_eq!(got["wait"], json!(true));
    }

    /// CPython's `random.Random`, the MT19937 behind `test_random_edits_keep_both_sides`: the same
    /// seed, the same draws, in the same order, so the test's sequence is the test's sequence.
    struct PyRandom {
        mt: [u32; 624],
        index: usize,
    }

    impl PyRandom {
        /// `random.Random(seed)`: init_genrand(19650218), then init_by_array over the seed's
        /// 32-bit words. Seeds under 2^32 use a single word.
        fn new(seed: u32) -> Self {
            const N: usize = 624;
            let mut mt = [0u32; N];
            mt[0] = 19650218;
            for i in 1..N {
                mt[i] = 1812433253u32
                    .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                    .wrapping_add(i as u32);
            }
            let key = [seed];
            let keyused = key.len();
            let (mut i, mut j) = (1usize, 0usize);
            for _ in 0..N.max(keyused) {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525)))
                    .wrapping_add(key[j])
                    .wrapping_add(j as u32);
                i += 1;
                j += 1;
                if i == N {
                    mt[0] = mt[N - 1];
                    i = 1;
                }
                if j == keyused {
                    j = 0;
                }
            }
            for _ in 0..N - 1 {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941)))
                    .wrapping_sub(i as u32);
                i += 1;
                if i == N {
                    mt[0] = mt[N - 1];
                    i = 1;
                }
            }
            mt[0] = 0x8000_0000;
            Self { mt, index: N }
        }

        /// `genrand_uint32`: twist when the block is spent, then temper.
        fn gen(&mut self) -> u32 {
            if self.index >= 624 {
                for i in 0..624 {
                    let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                    self.mt[i] = self.mt[(i + 397) % 624]
                        ^ (y >> 1)
                        ^ if y & 1 != 0 { 0x9908_b0df } else { 0 };
                }
                self.index = 0;
            }
            let mut y = self.mt[self.index];
            self.index += 1;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            y ^= y >> 18;
            y
        }

        /// `random()`: 53 bits from two draws.
        fn random(&mut self) -> f64 {
            let a = (self.gen() >> 5) as f64;
            let b = (self.gen() >> 6) as f64;
            (a * 67108864.0 + b) / 9007199254740992.0
        }

        /// `randrange(n)`: getrandbits(n.bit_length()) until it is below n.
        fn randrange_below(&mut self, n: u32) -> u32 {
            let bits = 32 - n.leading_zeros();
            loop {
                let v = self.gen() >> (32 - bits);
                if v < n {
                    return v;
                }
            }
        }
    }

    #[test]
    fn random_edits_keep_both_sides() {
        // test_config_text.py::test_random_edits_keep_both_sides: edits of different keys both
        // stand after the merge, and the text reads.
        let keys: Vec<String> = (0..12).map(|i| format!("k{i}")).collect();
        let mut rnd = PyRandom::new(3);
        for it in 0..200 {
            let mut cfg: Map<String, Value> = Map::new();
            for k in &keys {
                cfg.insert(k.clone(), json!(rnd.randrange_below(9) as i64));
            }
            let base = serde_json::to_string_pretty(&Value::Object(cfg.clone())).unwrap();
            let mut sides: Vec<(Vec<String>, Value)> = Vec::new();
            for own in [
                keys.iter().step_by(2).cloned().collect::<Vec<_>>(),
                keys.iter().skip(1).step_by(2).cloned().collect::<Vec<_>>(),
            ] {
                let mut new: Map<String, Value> = Map::new();
                for (k, v) in &cfg {
                    if !own.contains(k) || rnd.random() > 0.2 {
                        new.insert(k.clone(), v.clone());
                    }
                }
                for k in &own {
                    if new.contains_key(k) && rnd.random() < 0.4 {
                        new.insert(k.clone(), json!(99));
                    }
                }
                sides.push((own, Value::Object(new)));
            }
            let parts = merge(
                &base,
                &serde_json::to_string_pretty(&sides[0].1).unwrap(),
                &serde_json::to_string_pretty(&sides[1].1).unwrap(),
            );
            if parts.iter().any(|p| p.marker() == "?") {
                continue;
            }
            let joined: Vec<String> = parts.iter().flat_map(|p| p.lines().to_vec()).collect();
            let got: Value = serde_json::from_str(&commas(&joined.join("\n"))).unwrap();
            for (own, new) in &sides {
                let got_keys: Vec<Value> = own
                    .iter()
                    .map(|k| got.get(k).cloned().unwrap_or(Value::Null))
                    .collect();
                let new_keys: Vec<Value> = own
                    .iter()
                    .map(|k| new.get(k).cloned().unwrap_or(Value::Null))
                    .collect();
                assert_eq!(
                    got_keys, new_keys,
                    "iteration {it}: the edits of {own:?} stand after the merge\nBASE:\n{base}\nMINE:\n{}\nDISK:\n{}\nGOT:\n{}\nPARTS:\n{:?}",
                    serde_json::to_string_pretty(&sides[0].1).unwrap(),
                    serde_json::to_string_pretty(&sides[1].1).unwrap(),
                    serde_json::to_string_pretty(&got).unwrap(),
                    parts,
                );
            }
        }
    }

    #[test]
    fn save() {
        // test_config_text.py::test_save.
        let (fx, tab) = setup();
        let first = read(&tab, true, None)["revision"].as_str().unwrap().to_string();
        let new = TEXT.replace("fp8", "int8");
        let refused = tab.save(&json!(TEXT.replace("\"port\"", "\"prot\"")), &first, true);
        assert!(matches!(refused, Err(EditError::Value(_))), "{refused:?}");
        assert!(!read(&tab, true, Some(&first))["restart"].as_bool().unwrap());
        let done = tab.save(&json!(new), &first, true).unwrap();
        assert_eq!(done["status"], json!("saved"));
        assert_eq!(done["file"], json!("basalt_config.json"));
        assert_eq!(done["backup"], json!("basalt_config.prev.json"));
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), new);
        assert_eq!(
            std::fs::read_to_string(fx.path.parent().unwrap().join(done["backup"].as_str().unwrap())).unwrap(),
            TEXT,
            "the file the save replaced is the backup"
        );
        let conflict = tab.save(&json!(TEXT), &first, true);
        assert!(matches!(conflict, Err(EditError::Conflict(_))), "{conflict:?}");
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), new);
        assert!(read(&tab, true, Some(&first))["restart"].as_bool().unwrap());
        std::fs::write(&fx.path, format!("// new\n{TEXT}")).unwrap();
        assert!(
            !read(&tab, true, None)["restart"].as_bool().unwrap(),
            "a comment needs no restart"
        );
    }

    #[test]
    fn a_restart_is_pending_while_the_file_sets_other_things() {
        // test_config_text.py::test_a_restart_is_pending_while_the_file_sets_other_things.
        let (fx, mut tab) = setup();
        let reads = Arc::new(AtomicUsize::new(0));
        let path = fx.path.to_string_lossy().into_owned();
        let counter = reads.clone();
        tab.settings = Arc::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
            read_config(&path, None).ok()
        });
        let mut answers = Vec::new();
        for _ in 0..5 {
            answers.push(tab.pending());
        }
        assert_eq!(answers, vec![false; 5]);
        assert_eq!(reads.load(Ordering::SeqCst), 1, "read once for one state of the file");
        for (text, want) in [
            (TEXT.replace("8080", "80801"), true),
            (format!("// a comment\n{TEXT}"), false),
            (format!("{TEXT}x"), true),
            (TEXT.to_string(), false),
        ] {
            std::fs::write(&fx.path, &text).unwrap();
            assert_eq!((tab.pending(), tab.pending()), (want, want));
        }
        assert_eq!(reads.load(Ordering::SeqCst), 5);
        std::fs::remove_file(&fx.path).unwrap();
        assert!(tab.pending(), "a file gone is other things than it set");
        let mut no_file = ConfigText::new(ConfigEditor::new(None, vec![], None));
        assert!(!no_file.pending());
    }

    #[test]
    fn windows_line_ends_stay() {
        // test_config_text.py::test_windows_line_ends_stay.
        let (fx, tab) = setup();
        std::fs::write(&fx.path, TEXT.replace("\n", "\r\n")).unwrap();
        let got = read(&tab, true, None);
        assert!(!got["text"].as_str().unwrap().contains('\r'));
        let saved = tab
            .save(
                &json!(got["text"].as_str().unwrap().replace("8080", "8081")),
                got["revision"].as_str().unwrap(),
                true,
            )
            .unwrap();
        assert_eq!(saved["status"], json!("saved"));
        assert_eq!(
            std::fs::read_to_string(&fx.path).unwrap(),
            TEXT.replace("8080", "8081").replace("\n", "\r\n")
        );
    }

    #[test]
    fn what_only_the_servers_machine_changes() {
        // test_config_text.py::test_what_only_the_servers_machine_changes: every by_hand flag, in
        // every block and spelling, set, changed and taken out.
        let (_fx, tab) = setup();
        let places: [(&str, &str, &str); 3] = [
            ("server", "\"port\": 8080", "\"port\": 8080, "),
            ("engine", "\"kv\": \"fp8\"", "\"kv\": \"fp8\", "),
            ("entry", "\"alias\": \"a\"", "\"alias\": \"a\", "),
        ];
        for expected in [
            "host",
            "allowed-host",
            "cors-origin",
            "image-dir",
            "vision-exe",
            "engine-bin",
            "totals-file",
            "trace-dir",
            "dump-final-r",
        ] {
            assert!(BY_HAND.contains(expected), "{expected} is no longer by hand");
        }
        let mut by_hand_keys: Vec<&String> = BY_HAND.iter().collect();
        by_hand_keys.sort();
        for key in by_hand_keys {
            for (block, old, new) in places {
                let line = match block {
                    "server" => 3,
                    "engine" => 5,
                    "entry" => 9,
                    _ => unreachable!(),
                };
                for name in [key.clone(), format!("--{}", py_title(key).replace('-', "_"))] {
                    let one = TEXT.replace(old, &format!("{new}\"{name}\": \"x\""));
                    let two = TEXT.replace(old, &format!("{new}\"{name}\": \"y\""));
                    let refused = json!({
                        "line": line,
                        "by_hand": key,
                        "message": format!("{key} can only be changed on the server's machine"),
                    });
                    for (before, after) in [(TEXT, one.as_str()), (one.as_str(), two.as_str())] {
                        let found = tab.problems(after, before, false);
                        assert!(found.contains(&refused), "{refused} is among {found:?}");
                        let found = tab.problems(after, before, true);
                        assert!(!found.contains(&refused), "{refused} is not among {found:?} here");
                    }
                    let found = tab.problems(TEXT, &one, false);
                    assert!(
                        found.iter().any(|p| p["by_hand"] == json!(key.as_str())),
                        "{key} is named by hand in {found:?}"
                    );
                    let found = tab.problems(&one, &one.replace("two", "2"), false);
                    assert!(
                        !found.iter().any(|p| p["by_hand"] == json!(key.as_str())),
                        "{key} is not named by hand in {found:?}"
                    );
                }
            }
        }
        // a save from a browser that is not here refuses the by-hand setting
        let got = read(&tab, true, None);
        let refused = tab.save(
            &json!(got["text"].as_str().unwrap().replace("8080", "8080, \"host\": \"0.0.0.0\"")),
            got["revision"].as_str().unwrap(),
            false,
        );
        let why = match refused {
            Err(EditError::Value(why)) => why,
            other => panic!("{other:?} refuses the by-hand setting"),
        };
        assert!(why.contains("only be changed"), "{why}");
        assert_eq!(problems_of(&tab, "8080", "8081", false), Vec::<(u64, String)>::new());
    }

    #[test]
    fn no_file_and_read_only() {
        // test_config_text.py::test_no_file_and_read_only. The test's
        // mock.patch.object(ConfigEditor, "writable") becomes a chmod: the tests run
        // unprivileged, so access(2) honours the mode.
        let no_file = ConfigText::new(ConfigEditor::new(None, vec![], None));
        assert_eq!(no_file.read(None, true).unwrap(), json!({"why": "no-file"}));
        let (fx, tab) = setup();
        std::fs::set_permissions(&fx.path, std::os::unix::fs::PermissionsExt::from_mode(0o444)).unwrap();
        assert_eq!(read(&tab, true, None)["why"], json!("read-only"));
        std::fs::set_permissions(&fx.path, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
    }
}
