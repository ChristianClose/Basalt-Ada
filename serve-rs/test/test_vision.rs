mod sidecar_tests {
    use super::super::*;

    /// A sidecar pipe backed by an in-memory queue: `answers` are the lines the encoder gives back, one per read —
    /// `Some(line)` answers, `None` is a silent encoder (a timeout), and an exhausted script means end of output.
    /// Every written line is recorded for inspection.
    struct FakePipe {
        answers: std::collections::VecDeque<Option<String>>,
        written: Arc<Mutex<Vec<String>>>,
        alive: bool,
    }

    impl FakePipe {
        fn new(answers: Vec<Option<String>>, written: Arc<Mutex<Vec<String>>>) -> Self {
            FakePipe {
                answers: answers.into(),
                written,
                alive: true,
            }
        }
    }

    impl SidecarPipe for FakePipe {
        fn write(&mut self, line: &str) -> Result<(), ()> {
            if !self.alive {
                return Err(());
            }
            self.written.lock().unwrap().push(line.to_string());
            Ok(())
        }
        fn read(&mut self, _timeout: Duration) -> Result<Option<String>, ()> {
            match self.answers.pop_front() {
                Some(Some(line)) => Ok(Some(line)),
                Some(None) => Err(()),
                None => Ok(None),
            }
        }
        fn alive(&mut self) -> bool {
            self.alive
        }
        fn close_stdin(&mut self) {
            // The real encoder sees end of input on its stdin and exits; the fake is done once its stdin closes.
            self.alive = false;
        }
        fn wait_exit(&mut self, _timeout: Duration) -> bool {
            self.alive = false;
            true
        }
        fn cleanup(&mut self) {
            self.alive = false;
        }
    }

    fn test_spawn() -> SpawnSpec {
        SpawnSpec {
            args: vec![
                "basalt-vision".to_string(),
                "--model".to_string(),
                "m".to_string(),
            ],
            env: None,
        }
    }

    /// A sidecar on a fake pipe, already past its handshake, plus the handle to its written lines.
    fn started_sidecar(answers: Vec<Option<String>>) -> (Sidecar, Arc<Mutex<Vec<String>>>) {
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sidecar = Sidecar::with_pipe(
            test_spawn(),
            Box::new(FakePipe::new(answers, Arc::clone(&written))),
        );
        sidecar.stopped = false;
        (sidecar, written)
    }

    #[test]
    fn the_start_handshake_reads_ready() {
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sidecar = Sidecar::new(test_spawn());
        sidecar
            .start_with(Box::new(FakePipe::new(
                vec![Some("READY".to_string())],
                Arc::clone(&written),
            )))
            .unwrap();
        assert!(sidecar.alive());
        assert_eq!(sidecar.video_state(), None);
    }

    #[test]
    fn the_start_handshake_reads_a_video_line_before_ready() {
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sidecar = Sidecar::new(test_spawn());
        sidecar
            .start_with(Box::new(FakePipe::new(
                vec![
                    Some("VIDEO on 1.2.3".to_string()),
                    Some("READY".to_string()),
                ],
                Arc::clone(&written),
            )))
            .unwrap();
        assert_eq!(sidecar.video_state(), Some("on 1.2.3".to_string()));
        assert!(sidecar.alive());
    }

    #[test]
    fn a_sidecar_that_does_not_say_ready_is_refused() {
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sidecar = Sidecar::new(test_spawn());
        let message = sidecar
            .start_with(Box::new(FakePipe::new(
                vec![Some("BOOM".to_string())],
                Arc::clone(&written),
            )))
            .unwrap_err();
        assert_eq!(message, "the vision encoder did not start: BOOM");
        assert!(!sidecar.alive());
    }

    #[test]
    fn one_enc_round_trip_returns_the_encoders_line() {
        let (mut sidecar, written) = started_sidecar(vec![Some("OK 7 2 2 5".to_string())]);
        let line = sidecar
            .enc(Path::new("/tmp/a img"), Path::new("/tmp/out"))
            .unwrap();
        assert_eq!(line, "OK 7 2 2 5");
        assert_eq!(
            written.lock().unwrap().as_slice(),
            ["ENC \"/tmp/a img\" /tmp/out\n"]
        );
        assert!(sidecar.alive());
    }

    #[test]
    fn one_encv_round_trip_quotes_and_joins_its_words() {
        let (mut sidecar, written) = started_sidecar(vec![Some("OK 3 4 5".to_string())]);
        let line = sidecar
            .encv(Path::new("/tmp/v.mp4"), Path::new("/tmp/out"), "fps 2")
            .unwrap();
        assert_eq!(line, "OK 3 4 5");
        assert_eq!(
            written.lock().unwrap().as_slice(),
            ["ENCV /tmp/v.mp4 /tmp/out fps 2\n"]
        );
    }

    #[test]
    fn a_silent_encoder_times_out_and_is_killed() {
        let (mut sidecar, _written) = started_sidecar(vec![None]);
        let message = sidecar
            .enc(Path::new("/tmp/img"), Path::new("/tmp/out"))
            .unwrap_err();
        assert_eq!(message, "the image could not be read: it said nothing for 300 s");
        assert!(!sidecar.alive());
    }

    #[test]
    fn a_stopped_encoder_answers_with_an_empty_line() {
        let (mut sidecar, _written) = started_sidecar(vec![Some(String::new())]);
        let line = sidecar
            .enc(Path::new("/tmp/img"), Path::new("/tmp/out"))
            .unwrap();
        assert_eq!(line, "");
        assert!(!sidecar.alive());
    }

    #[test]
    fn unloading_a_sidecar_quits_it() {
        let (mut sidecar, written) = started_sidecar(vec![]);
        sidecar.unload();
        assert!(!sidecar.alive());
        assert_eq!(written.lock().unwrap().as_slice(), ["QUIT\n"]);
    }

    #[test]
    fn a_vision_routes_its_encoder_seams_through_the_sidecar() {
        let mut vision = Vision::new(false);
        let written = Arc::new(Mutex::new(Vec::new()));
        let mut sidecar = Sidecar::with_pipe(
            test_spawn(),
            Box::new(FakePipe::new(
                vec![Some("OK 7 2 2 5".to_string())],
                Arc::clone(&written),
            )),
        );
        sidecar.stopped = false;
        vision.attach_sidecar(sidecar);
        let line = (vision.enc)(Path::new("/tmp/img"), Path::new("/tmp/out")).unwrap();
        assert_eq!(line, "OK 7 2 2 5");
        assert!(vision.alive());
        assert_eq!(
            written.lock().unwrap().as_slice(),
            ["ENC /tmp/img /tmp/out\n"]
        );
    }
}

mod tests {
    use super::super::*;
    use serde_json::json;

    #[test]
    fn gpu_text_reads_numbers_lists_and_unset() {
        assert_eq!(gpu_text(&json!([0, 1])), "0,1");
        assert_eq!(gpu_text(&json!(1)), "1");
        assert_eq!(gpu_text(&json!(null)), "");
        assert_eq!(gpu_text(&json!("0,1")), "0,1");
        assert_eq!(gpu_text(&json!(" all ")), "all");
    }

    #[test]
    fn check_gpu_accepts_what_the_engine_reads() {
        let good: Vec<(Value, Value, Value)> = vec![
            (json!(null), json!(null), json!(null)),
            (json!(""), json!(null), json!(null)),
            (json!("0"), json!(null), json!(null)),
            (json!("1,0"), json!("peer"), json!(null)),
            (json!([0, 1]), json!("split"), json!(null)),
            (json!("all"), json!("tensor"), json!(null)),
            (json!("all"), json!(null), json!(null)),
            (json!(0), json!(null), json!(null)),
            (json!("0,1"), json!("peer"), json!("3,1")),
            (json!([0, 1]), json!("split"), json!([3, 1])),
            (json!("all"), json!("peer"), json!("1,1,1")),
            (json!("0,1"), json!("pool"), json!(null)),
            (json!("all"), json!("pool"), json!(null)),
        ];
        for (value, mode, share) in good {
            assert!(check_gpu(&value, &mode, &share).is_ok(), "{value} {mode} {share}");
        }
    }

    #[test]
    fn check_gpu_reproduces_the_engine_wording() {
        let cases: Vec<(Value, Value, Value, &str)> = vec![
            (
                json!("auto"),
                json!(null),
                json!(null),
                "gpu \"auto\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md",
            ),
            (
                json!("a,b"),
                json!(null),
                json!(null),
                "gpu \"a,b\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md",
            ),
            (
                json!("0,0"),
                json!(null),
                json!(null),
                "gpu \"0,0\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md",
            ),
            (
                json!("-1"),
                json!(null),
                json!(null),
                "gpu \"-1\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md",
            ),
            (
                json!("0,"),
                json!(null),
                json!(null),
                "gpu \"0,\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see docs/configuration/gpus.md",
            ),
            (
                json!("0,1"),
                json!(null),
                json!(null),
                "gpu 0,1 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md",
            ),
            (
                json!("0,1,2"),
                json!(null),
                json!("1,1,1"),
                "gpu 0,1,2 names 3 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md",
            ),
            (
                json!("0,1"),
                json!("auto"),
                json!(null),
                "gpu-mode \"auto\": expected peer, split, tensor or pool; see docs/configuration/gpus.md",
            ),
            (
                json!("0"),
                json!("pool"),
                json!(null),
                "gpu-mode pool: gpu names one card (gpu \"0\"); a mode needs two or more",
            ),
            (
                json!("0,1"),
                json!("pool"),
                json!("1,1"),
                "gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica",
            ),
            (
                json!("0"),
                json!("peer"),
                json!(null),
                "gpu-mode peer: gpu names one card (gpu \"0\"); a mode needs two or more",
            ),
            (
                json!(null),
                json!("split"),
                json!(null),
                "gpu-mode split: gpu names one card (gpu \"0\"); a mode needs two or more",
            ),
            (
                json!("0"),
                json!(null),
                json!("1"),
                "gpu-share: gpu names one card (gpu \"0\"); shares need two or more",
            ),
            (
                json!("0,1"),
                json!("peer"),
                json!("3"),
                "gpu-share \"3\": expected one positive number per card of gpu (2 cards), like 3,1",
            ),
            (
                json!("0,1"),
                json!("peer"),
                json!("0,1"),
                "gpu-share \"0,1\": expected one positive number per card of gpu (2 cards), like 3,1",
            ),
            (
                json!("0,1"),
                json!("peer"),
                json!("a,b"),
                "gpu-share \"a,b\": expected one positive number per card of gpu (2 cards), like 3,1",
            ),
            (
                json!("all"),
                json!("peer"),
                json!("-1,1"),
                "gpu-share \"-1,1\": expected one positive number per card of gpu, like 3,1",
            ),
        ];
        for (value, mode, share, text) in cases {
            let error = check_gpu(&value, &mode, &share).unwrap_err();
            assert_eq!(error, text, "for {value} {mode} {share}");
        }
    }

    #[test]
    fn gpu_list_names_cards_main_first() {
        assert_eq!(gpu_list(&json!({"gpu": "0,1"})), vec![GpuCard::Int(0), GpuCard::Int(1)]);
        assert_eq!(gpu_list(&json!({"gpu": "all"})), Vec::<GpuCard>::new());
        assert_eq!(gpu_list(&json!({})), Vec::<GpuCard>::new());
        assert_eq!(
            gpu_list(&json!({"gpu": "GPU-abc,1"})),
            vec![GpuCard::Text("GPU-abc".to_string()), GpuCard::Int(1)]
        );
    }

    #[test]
    fn gpus_in_play_defaults_to_the_main_card() {
        assert_eq!(gpus_in_play(&json!({"gpu": "0,1"})), vec![0, 1]);
        assert_eq!(gpus_in_play(&json!({})), vec![0]);
        assert_eq!(gpus_in_play(&json!({"gpu_smi": [2, 3]})), vec![2, 3]);
        // gpu_smi wins when present
        assert_eq!(gpus_in_play(&json!({"gpu": "0,1", "gpu_smi": [5]})), vec![5]);
    }

    #[test]
    fn engine_args_copies_the_model_arguments() {
        assert_eq!(
            engine_args(&json!({"args": ["--kv", "int8"]})),
            vec!["--kv".to_string(), "int8".to_string()]
        );
        assert_eq!(engine_args(&json!({})), Vec::<String>::new());
    }

    #[test]
    fn child_env_pins_only_the_chosen_cards() {
        let base = BTreeMap::new();
        let env = child_env(&json!({"gpu": "0,1"}), &base);
        assert_eq!(env.get("CUDA_VISIBLE_DEVICES").map(String::as_str), Some("0,1"));
        assert_eq!(env.get("CUDA_DEVICE_ORDER").map(String::as_str), Some("PCI_BUS_ID"));
        assert!(!env.contains_key("BASALT_RAM_TABLE_SHARE"));
        // no cards chosen: nothing pinned
        let env = child_env(&json!({"gpu": "all"}), &base);
        assert!(!env.contains_key("CUDA_VISIBLE_DEVICES"));
        // ram_table_share is forwarded when set
        let env = child_env(&json!({"gpu": "0", "ram_table_share": 2}), &base);
        assert_eq!(env.get("BASALT_RAM_TABLE_SHARE").map(String::as_str), Some("2"));
    }

    #[test]
    fn vision_mode_reads_the_setting() {
        for (given, want) in [
            (json!(null), "off"),
            (json!("off"), "off"),
            (json!("dynamic"), "dynamic"),
            (json!("cpu"), "cpu"),
            (json!("2"), "2"),
            (json!(1), "1"),
            (json!("01"), "1"),
        ] {
            assert_eq!(vision_mode(&given).unwrap(), want);
        }
        for bad in [
            json!(true),
            json!(false),
            json!("true"),
            json!("false"),
            json!("gpu"),
            json!("on"),
            json!("peer"),
            json!("-1"),
            json!("1.5"),
            json!("\u{662}"),  // ٢
            json!("\u{b2}"),   // ²
        ] {
            let error = vision_mode(&bad).unwrap_err();
            assert!(
                error.starts_with("vision: use one of off, dynamic, cpu or a GPU number"),
                "{bad} gave {error}"
            );
        }
    }

    #[test]
    fn vision_card_is_the_number_or_nothing() {
        assert_eq!(vision_card(&json!("off")), None);
        assert_eq!(vision_card(&json!("3")), Some(3));
        assert_eq!(vision_card(&json!(2)), Some(2));
        assert_eq!(vision_card(&json!("dynamic")), None);
    }

    #[test]
    fn vision_env_pins_the_sidecar_card_alone() {
        let base = BTreeMap::new();
        let env = child_env(&json!({"gpu": "0,1"}), &base);
        let pinned = vision_env(&env, &json!("2"));
        assert_eq!(pinned.get("CUDA_VISIBLE_DEVICES").map(String::as_str), Some("2"));
        assert_eq!(pinned.get("CUDA_DEVICE_ORDER").map(String::as_str), Some("PCI_BUS_ID"));
        // a number as well as a string
        assert_eq!(
            vision_env(&env, &json!(2)).get("CUDA_VISIBLE_DEVICES").map(String::as_str),
            Some("2")
        );
        // the engine's environment is untouched by the other modes
        assert_eq!(env.get("CUDA_VISIBLE_DEVICES").map(String::as_str), Some("0,1"));
        assert_eq!(vision_env(&env, &json!("cpu")), env);
        assert_eq!(vision_env(&env, &json!("dynamic")), env);
    }

    #[test]
    fn vision_item_names_where_the_encoder_runs() {
        assert_eq!(vision_item(None, &json!({})), None);
        assert_eq!(
            vision_item(Some(&json!({"gpu": false, "mode": "cpu"})), &json!({})),
            Some("vision=cpu".to_string())
        );
        assert_eq!(
            vision_item(Some(&json!({"gpu": true, "mode": "1"})), &json!({"gpu": "0,1"})),
            Some("vision=gpu1".to_string())
        );
        assert_eq!(
            vision_item(Some(&json!({"gpu": true, "mode": "dynamic"})), &json!({"gpu": "0,1"})),
            Some("vision=gpu0".to_string())
        );
    }

    #[test]
    fn enc_path_quotes_only_what_the_sidecar_would_split() {
        assert_eq!(enc_path("/srv/models/q4.basalt").unwrap(), "/srv/models/q4.basalt");
        assert_eq!(enc_path("/srv/my model.sve").unwrap(), "\"/srv/my model.sve\"");
        // a backslash alone, or a Windows path with no spaces, is returned untouched: the sidecar only
        // needs quoting when whitespace or a quote would split the line
        assert_eq!(enc_path("C:\\models\\q4.basalt").unwrap(), "C:\\models\\q4.basalt");
        // a path with both a backslash and a space is quoted and its backslashes escaped
        assert_eq!(enc_path("C:\\my models\\q4").unwrap(), "\"C:\\\\my models\\\\q4\"");
        assert_eq!(enc_path("say \"hi\"").unwrap(), "\"say \\\"hi\\\"\"");
        assert_eq!(
            enc_path("line\nbreak").unwrap_err(),
            "encoder paths cannot contain CR, LF or NUL"
        );
        assert!(enc_path("nul\0byte").is_err());
    }
}

mod cache_tests {
    use super::super::*;
    use crate::media_file::{Media, Rows, VideoRows};

    fn write_sve(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, b"sve").unwrap();
        path
    }

    #[test]
    fn remember_publishes_the_verified_bytes() {
        let mut v = Vision::new(false);
        let out = write_sve(&v.dir, "a.sve");
        let (blob, tokens) = v.remember("aa", &out, 7, None).unwrap();
        assert_eq!(blob, b"sve".to_vec());
        assert_eq!(tokens, 7);
        assert_eq!(v.cached_keys(), vec!["aa".to_string()]);
        assert_eq!(v.cache_bytes, 3);
        assert_eq!(v.read_verified("aa"), Some(b"sve".to_vec()));
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn remember_overwrite_updates_cache_bytes_without_leaking_old_size() {
        let mut v = Vision::new(false);
        let out = write_sve(&v.dir, "a.sve");
        v.remember("aa", &out, 7, None).unwrap();
        assert_eq!(v.cache_bytes, 3);
        std::fs::write(&out, b"12345").unwrap();
        v.remember("aa", &out, 7, None).unwrap();
        assert_eq!(v.cache_bytes, 5);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn a_tampered_cached_file_is_detected_and_forgotten() {
        let mut v = Vision::new(false);
        let out = write_sve(&v.dir, "a.sve");
        v.remember("aa", &out, 7, None).unwrap();
        std::fs::write(&out, b"evil").unwrap(); // swap the cached answer on disk
        assert!(v.read_verified("aa").is_none()); // the digest no longer matches
        assert!(v.cached_keys().is_empty()); // and the entry is forgotten
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn the_memory_cache_retains_the_publish_bytes_without_reading_disk() {
        let mut v = Vision::new(true);
        let out = write_sve(&v.dir, "a.sve");
        v.remember("aa", &out, 7, None).unwrap();
        std::fs::write(&out, b"evil").unwrap();
        // The verified bytes are kept in memory, so a swapped file cannot poison the request.
        assert_eq!(v.read_verified("aa"), Some(b"sve".to_vec()));
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn least_recently_used_goes_first() {
        let mut v = Vision::new(false);
        v.cache_limit = 2 * 3; // room for two 3-byte answers
        for name in ["a", "b", "c"] {
            let out = write_sve(&v.dir, &format!("{name}.sve"));
            v.remember(name, &out, 7, None).unwrap();
        }
        // "a" is the oldest and goes; "b" and "c" remain, and "a"'s file is unlinked with it.
        assert_eq!(v.cached_keys(), vec!["b".to_string(), "c".to_string()]);
        assert_eq!(v.cache_bytes, 6);
        assert!(!v.dir.join("a.sve").exists());
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn a_pin_holds_an_entry_against_eviction() {
        let mut v = Vision::new(false);
        v.cache_limit = 2 * 3;
        let a = write_sve(&v.dir, "a.sve");
        v.remember("a", &a, 7, None).unwrap();
        let mut pins = Vec::new();
        v.pin("a", &mut pins);
        let b = write_sve(&v.dir, "b.sve");
        v.remember("b", &b, 7, None).unwrap();
        let c = write_sve(&v.dir, "c.sve");
        v.remember("c", &c, 7, None).unwrap(); // over budget: the unpinned oldest ("b") goes
        assert!(v.cached_keys().contains(&"a".to_string())); // pinned: it holds
        assert!(!v.cached_keys().contains(&"b".to_string())); // unpinned: it went
        v.unpin(&pins);
        assert!(!v.pinned.contains_key("a"));
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn forget_cleans_up_the_entry_and_its_file() {
        let mut v = Vision::new(true);
        let out = write_sve(&v.dir, "a.sve");
        v.remember("aa", &out, 7, Some((10, 20))).unwrap();
        v.videos.insert("aa".into(), VideoRows { groups: 1, rows: 2, times: vec![] });
        v.media_handles.lock().unwrap().insert("aa".into(), "h".into());
        assert!(v.verified_blobs.contains_key("aa"));
        v.forget("aa");
        assert!(v.cached_keys().is_empty());
        assert_eq!(v.cache_bytes, 0);
        assert!(!out.exists());
        assert!(!v.verified_blobs.contains_key("aa"));
        assert!(!v.media_handles.lock().unwrap().contains_key("aa"));
        assert!(!v.fits.contains_key("aa"));
        assert!(!v.videos.contains_key("aa"));
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn named_returns_what_the_engine_read() {
        let mut v = Vision::new(false);
        let media = Media {
            key: "aa".into(),
            name: "aa-name".into(),
            rows: Rows::Image(7),
            blob: None,
            fit: None,
        };
        v.seen.note(&[media]);
        assert_eq!(v.named("aa", false).unwrap().name, "aa-name");
        assert!(v.named("aa", true).is_none()); // its bytes have to go with it: nothing
        v.media_cache = true;
        assert!(v.named("aa", false).is_none()); // a memory cache always carries the bytes
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn carried_keeps_the_name_the_engine_read_and_the_video_rows() {
        let mut v = Vision::new(false);
        let out = write_sve(&v.dir, "a.sve");
        v.remember("aa", &out, 7, Some((4, 5))).unwrap();
        let media = Media {
            key: "aa".into(),
            name: "aa-name".into(),
            rows: Rows::Image(7),
            blob: None,
            fit: None,
        };
        v.seen.note(&[media]);
        v.videos.insert(
            "aa".into(),
            VideoRows { groups: 3, rows: 6, times: vec![0.5] },
        );
        let carried = v.carried("aa", b"sve".to_vec()).unwrap();
        assert_eq!(carried.name, "aa-name"); // the name the engine read it under
        assert_eq!(carried.blob, Some(b"sve".to_vec()));
        assert_eq!(carried.fit, Some((4, 5)));
        match carried.rows {
            Rows::Video(rows) => assert_eq!((rows.groups, rows.rows), (3, 6)),
            other => panic!("expected video rows, got {other:?}"),
        }
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn carried_falls_back_to_the_digest_without_a_seen_name() {
        let mut v = Vision::new(false);
        let out = write_sve(&v.dir, "a.sve");
        v.remember("aa", &out, 7, None).unwrap();
        let carried = v.carried("aa", b"sve".to_vec()).unwrap();
        assert_eq!(carried.name, sha256_hex(b"sve")); // the publish digest
        assert!(matches!(carried.rows, Rows::Image(7)));
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn the_workdir_is_recreated_and_the_close_shuts_it_down() {
        let mut v = Vision::new(false);
        let dir = v.ensure_workdir().unwrap();
        assert!(dir.is_dir());
        std::fs::remove_dir_all(&dir).unwrap();
        let recreated = v.ensure_workdir().unwrap();
        assert!(recreated.is_dir());
        assert_ne!(recreated, dir);
        v.close_workdir();
        assert_eq!(v.ensure_workdir().unwrap_err(), "the vision encoder has shut down");
    }
}

mod orchestration_tests {
    use super::super::*;
    use crate::media_file::{unpack_media_head, MEDIA_HEAD_SIZE, MEDIA_MAGIC};
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    const SVE: &[u8] = b"sve";
    const BUDGET: usize = 64 * SVE.len();

    /// The bytes a request's file holds per picture or video; None for one sent by name. `carried` in the tests.
    fn carried(path: &Path) -> Vec<Option<Vec<u8>>> {
        let data = std::fs::read(path).unwrap();
        let mut out = Vec::new();
        let mut at = 0;
        while at < data.len() {
            let (_, _, rows, _, _) = unpack_media_head(&data[at..]).expect("a media head");
            at += MEDIA_HEAD_SIZE;
            if rows != 0 {
                out.push(None); // named by its head alone
            } else {
                out.push(Some(data[at..at + SVE.len()].to_vec()));
                at += SVE.len();
            }
        }
        out
    }

    /// A request's file, per head: its identity, its (parts, rows) or None, and its bytes or None. `heads` in the tests.
    fn heads(path: &Path) -> Vec<(u64, Option<(i32, i32)>, Option<Vec<u8>>)> {
        let data = std::fs::read(path).unwrap();
        let mut out = Vec::new();
        let mut at = 0;
        while at < data.len() {
            let (magic, parts, rows, _, identity) = unpack_media_head(&data[at..]).expect("a media head");
            assert_eq!(magic, MEDIA_MAGIC);
            at += MEDIA_HEAD_SIZE;
            if rows != 0 {
                out.push((identity, Some((parts, rows)), None));
            } else {
                let blob = data[at..at + SVE.len()].to_vec();
                at += SVE.len();
                out.push((identity, None, Some(blob)));
            }
        }
        out
    }

    fn blobs<T: AsRef<str>>(names: &[T]) -> Vec<Vec<u8>> {
        names
            .iter()
            .map(|n| n.as_ref().as_bytes().to_vec())
            .collect()
    }

    fn key(name: &str) -> String {
        cache_key(name.as_bytes())
    }

    /// A Vision on the test budget with a sidecar fake answering `OK 7 2 2 5` with SVE, as `sidecar()` does.
    fn sidecar() -> Vision {
        let mut v = Vision::new(false);
        v.cache_limit = BUDGET;
        v.enc = Box::new(|_img, out| {
            std::fs::write(out, SVE).unwrap();
            Ok("OK 7 2 2 5".to_string())
        });
        v
    }

    /// `readable`: the request encodes and its file carries every answer.
    fn readable(v: &mut Vision, names: &[impl AsRef<str>]) -> bool {
        let images = blobs(names);
        let (combined, counts) = v.encode(&images).unwrap();
        carried(combined.path()) == vec![Some(SVE.to_vec()); names.len()]
            && counts.len() == names.len()
            && counts.iter().all(|r| matches!(r, Rows::Image(7)))
    }

    /// The encoder's answer fake, recording the bytes it is handed, as `handed` does.
    fn recording_enc(v: &mut Vision) -> Rc<RefCell<Vec<Vec<u8>>>> {
        let seen: Rc<RefCell<Vec<Vec<u8>>>> = Rc::new(RefCell::new(Vec::new()));
        let s = Rc::clone(&seen);
        v.enc = Box::new(move |img, out| {
            s.borrow_mut().push(std::fs::read(img).unwrap());
            std::fs::write(out, SVE).unwrap();
            Ok("OK 7 2 2 5".to_string())
        });
        seen
    }

    /// A normalizer prepending `norm:`, recording what it was called with, as the tests' fakes do.
    fn recording_normalize(v: &mut Vision) -> Rc<RefCell<Vec<Vec<u8>>>> {
        let calls: Rc<RefCell<Vec<Vec<u8>>>> = Rc::new(RefCell::new(Vec::new()));
        let n = Rc::clone(&calls);
        v.normalize = Box::new(move |raw| {
            n.borrow_mut().push(raw.to_vec());
            let mut out = b"norm:".to_vec();
            out.extend_from_slice(raw);
            Ok(out)
        });
        calls
    }

    /// The `load_image` fake reading a source's own name as its bytes, as the tests' fakes do.
    fn fake_load_image(v: &mut Vision) {
        v.load_image = Box::new(|src, _allowed| Ok(src.as_bytes().to_vec()));
    }

    #[test]
    fn each_attempt_writes_scratch_files_of_its_own() {
        let mut v = sidecar();
        let names: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        let s = Rc::clone(&names);
        v.enc = Box::new(move |img, out| {
            s.borrow_mut().push(img.file_name().unwrap().to_string_lossy().to_string());
            std::fs::write(out, SVE).unwrap();
            Ok("OK 7 2 2 5".to_string())
        });
        assert!(readable(&mut v, &["a"]));
        v.cache.clear();
        v.cache_bytes = 0; // the same image encoded again: a second attempt
        assert!(readable(&mut v, &["a"]));
        let seen = names.borrow();
        assert_eq!(seen.len(), 2);
        assert_ne!(seen[0], seen[1]); // a scratch file of its own each time
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn least_recently_used_goes_first() {
        let mut v = sidecar();
        let many: Vec<String> = (0..64).map(|n| format!("i{n}")).collect();
        v.encode(&blobs(&many)).unwrap();
        v.encode(&blobs(&["i0"])).unwrap(); // a hit: its entry moves to the end
        v.encode(&blobs(&["new"])).unwrap(); // over budget: the unpinned oldest goes
        assert!(v.cached_keys().contains(&key("i0")));
        assert!(!v.cached_keys().contains(&key("i1")));
        assert!(!v.dir.join(format!("{}.sve", key("i1"))).exists());
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn the_budget_is_bytes() {
        let mut v = sidecar();
        v.cache_limit = 10 * SVE.len();
        let many: Vec<String> = (0..30).map(|n| format!("i{n}")).collect();
        v.encode(&blobs(&many)).unwrap();
        assert_eq!(v.cache.len(), 10);
        let bytes: usize = v.cache.iter().map(|(_, e)| e.bytes).sum();
        assert_eq!(bytes, 10 * SVE.len());
        assert_eq!(v.cache_bytes, 10 * SVE.len());
        let sve_files = std::fs::read_dir(&v.dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                name.ends_with(".sve") && !name.starts_with("req-")
            })
            .count();
        assert_eq!(sve_files, 10);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn a_request_with_more_images_than_fit_stays_within_the_cache() {
        let mut v = sidecar();
        let images: Vec<String> = (0..80).map(|i| format!("a{i}")).collect();
        for _ in 0..3 {
            assert!(readable(&mut v, &images));
        }
        assert!(v.cache.len() <= 64);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn one_chat_past_the_old_cap() {
        let mut v = sidecar();
        let mut history: Vec<String> = Vec::new();
        for turn in 1..=66 {
            history.push(format!("c{turn}"));
            assert!(readable(&mut v, &history), "turn {turn}");
        }
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn a_missing_workdir_is_replaced_before_the_next_encode() {
        let mut v = sidecar();
        let missing = v.dir.clone();
        std::fs::remove_dir_all(&missing).unwrap();
        let (combined, counts) = v.encode(&blobs(&["first image"])).unwrap();
        assert!(counts.iter().all(|r| matches!(r, Rows::Image(7))));
        assert_ne!(v.dir, missing);
        assert!(!missing.exists());
        assert_eq!(carried(combined.path()), vec![Some(SVE.to_vec())]);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn a_request_the_engine_never_read_names_nothing() {
        let mut v = sidecar();
        v.encode(&blobs(&["a"])).unwrap();
        let (again, _) = v.encode(&blobs(&["a"])).unwrap();
        assert_eq!(carried(again.path()), vec![Some(SVE.to_vec())]);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn only_a_new_picture_carries_its_rows() {
        let mut v = sidecar();
        let (first, _) = v.encode(&blobs(&["a", "b"])).unwrap();
        assert_eq!(
            carried(first.path()),
            vec![Some(SVE.to_vec()), Some(SVE.to_vec())]
        );
        // The engine has read the request's prompt: from now on its media can be named.
        if let Combined::File(mf) = &first {
            mf.read(&v.seen);
        }
        let seen = recording_enc(&mut v);
        let (second, counts) = v.encode(&blobs(&["a", "b", "c"])).unwrap();
        // "a" and "b" go by name; only "c" is encoded, and all three report their rows.
        assert_eq!(*seen.borrow(), vec![b"c".to_vec()]);
        assert_eq!(
            counts,
            vec![Rows::Image(7), Rows::Image(7), Rows::Image(7)]
        );
        assert_eq!(
            carried(second.path()),
            vec![None, None, Some(SVE.to_vec())]
        );
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn a_tampered_cached_sve_is_detected_on_the_raw_hash_fast_path() {
        let mut v = sidecar();
        v.raw_keys = RawKeys::new();
        recording_normalize(&mut v);
        fake_load_image(&mut v);
        // Normalize once, cache under the normalized key.
        let images = v.read(&[String::from("img")], None).unwrap();
        v.encode(&images).unwrap();
        let rkey = key("img");
        let nkey = key("norm:img");
        assert_eq!(v.raw_keys.get(&rkey), Some(nkey.as_str())); // the fast path is live, keyed by the raw bytes
        assert_eq!(v.cached_keys(), vec![nkey.clone()]);
        // Tamper the cached answer on disk.
        std::fs::write(v.dir.join(format!("{nkey}.sve")), b"evil").unwrap();
        // The raw source takes the fast path: verified / re-encoded, never the tampered evil.
        let images = v.read(&[String::from("img")], None).unwrap();
        let (combined, counts) = v.encode(&images).unwrap();
        assert_eq!(carried(combined.path()), vec![Some(SVE.to_vec())]);
        assert!(counts.iter().all(|r| matches!(r, Rows::Image(7))));
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn raw_hash_cache_skips_repeat_normalize_and_recovers_after_eviction() {
        let mut v = sidecar();
        v.raw_keys = RawKeys::new();
        let norm_calls = recording_normalize(&mut v);
        fake_load_image(&mut v);
        let imgs1 = v.read(&[String::from("img1")], None).unwrap();
        assert_eq!(norm_calls.borrow().len(), 1);
        assert_eq!(imgs1, vec![b"norm:img1".to_vec()]);
        v.encode(&imgs1).unwrap();
        // A second turn with the same raw source hits raw_keys without re-normalizing.
        let imgs2 = v.read(&[String::from("img1")], None).unwrap();
        assert_eq!(norm_calls.borrow().len(), 1);
        assert_eq!(imgs2, vec![b"img1".to_vec()]);
        v.encode(&imgs2).unwrap();
        // Evict from the cache while raw_keys still has the mapping: re-normalizes cleanly.
        v.cache.clear();
        v.cache_bytes = 0;
        v.encode(&imgs2).unwrap();
        assert_eq!(norm_calls.borrow().len(), 2);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn raw_keys_map_stays_bounded() {
        let mut v = sidecar();
        v.raw_keys = RawKeys::new();
        recording_normalize(&mut v);
        fake_load_image(&mut v);
        for i in 0..300 {
            v.read(&[format!("img-{i}")], None).unwrap();
        }
        assert!(v.raw_keys.len() <= 256);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn a_lost_cached_answer_is_encoded_again_from_the_normalized_image() {
        let mut v = sidecar();
        v.raw_keys = RawKeys::new();
        recording_normalize(&mut v);
        fake_load_image(&mut v);
        let seen = recording_enc(&mut v);
        let imgs1 = v.read(&[String::from("img")], None).unwrap();
        v.encode(&imgs1).unwrap();
        // The cached answer is lost.
        std::fs::remove_file(v.dir.join(format!("{}.sve", key("norm:img")))).unwrap();
        let imgs2 = v.read(&[String::from("img")], None).unwrap();
        let (combined, counts) = v.encode(&imgs2).unwrap();
        // The encoder is handed the normalized image again, never the raw bytes.
        let handed = seen.borrow();
        assert_eq!(handed[0], b"norm:img".to_vec());
        assert_eq!(handed[handed.len() - 1], b"norm:img".to_vec());
        assert!(!handed.contains(&b"img".to_vec()));
        assert_eq!(carried(combined.path()), vec![Some(SVE.to_vec())]);
        assert!(counts.iter().all(|r| matches!(r, Rows::Image(7))));
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn a_video_is_named_whole() {
        let mut v = sidecar();
        let encv_calls: Rc<RefCell<usize>> = Rc::new(RefCell::new(0));
        let c = Rc::clone(&encv_calls);
        v.encv = Box::new(move |_video, out, _words| {
            *c.borrow_mut() += 1;
            std::fs::write(out, SVE).unwrap();
            Ok("OK 3 3 2 12 0.3,1.5,2.4".to_string())
        });
        let jobs: Vec<Job> = vec![
            ("video".to_string(), b"clip".to_vec(), None),
            ("image".to_string(), b"a".to_vec(), None),
        ];
        let (first, rows) = v.encode_media(&jobs).unwrap();
        assert_eq!(*encv_calls.borrow(), 1);
        assert_eq!(
            rows[0],
            Rows::Video(VideoRows {
                groups: 3,
                rows: 6,
                times: vec![0.3, 1.5, 2.4],
            })
        );
        // The engine has read the request: from now on both can be named.
        if let Combined::File(mf) = &first {
            mf.read(&v.seen);
        }
        v.cache_limit = 0; // everything that is not pinned goes
        v.evict();
        let (again, same) = v.encode_media(&jobs).unwrap();
        assert_eq!(*encv_calls.borrow(), 1); // the video was not encoded again
        assert_eq!(same, rows);
        let heads = heads(again.path());
        assert_eq!(heads[0].1, Some((3, 6))); // the video is named by its rows
        assert_eq!(heads[1].1, Some((1, 7))); // the image is named by its rows
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn video_reuse_obeys_encoder_budget() {
        let mut v = sidecar();
        let encv_calls: Rc<RefCell<usize>> = Rc::new(RefCell::new(0));
        let c = Rc::clone(&encv_calls);
        v.encv = Box::new(move |_video, out, _words| {
            *c.borrow_mut() += 1;
            std::fs::write(out, SVE).unwrap();
            Ok("OK 3 3 2 12 0.3,1.5,2.4".to_string())
        });
        let jobs: Vec<Job> = vec![("video".to_string(), b"clip".to_vec(), None)];
        for (budget, calls) in [(SVE.len(), 1), (0, 1), (0, 2)] {
            v.cache_limit = budget;
            let (path, _) = v.encode_media(&jobs).unwrap();
            assert_eq!(carried(path.path()), vec![Some(SVE.to_vec())]);
            assert_eq!(*encv_calls.borrow(), calls);
            assert!(v.cache_bytes <= budget);
        }
        std::fs::remove_dir_all(&v.dir).ok();
    }

    // ---- EngineVision (`--vision dynamic`) and supply -------------------------------------------

    /// The engine's fake, as `Eng` in the tests: `encode_images` writes `transform(image)` to each part and answers
    /// `OK 7 2 2 5` per job; `encode_video` answers the video's rows. `seen`/`registered`/`handle` are the observation
    /// hooks `RecordingEng`/`CachedEng` add.
    struct FakeEng {
        transform: Box<dyn Fn(&[u8]) -> Vec<u8>>,
        video_line: String,
        registers: bool,
        video: Option<String>,
        seen: Option<Rc<RefCell<Vec<String>>>>,
        registered: Option<Rc<Cell<bool>>>,
        handle: Option<Box<dyn Fn(usize) -> String>>,
    }

    impl FakeEng {
        fn new() -> Self {
            FakeEng {
                transform: Box::new(|_image| SVE.to_vec()),
                video_line: "OK 3 3 2 12 0.3,1.5,2.4".to_string(),
                registers: false,
                video: None,
                seen: None,
                registered: None,
                handle: None,
            }
        }
    }

    impl VisionEngine for FakeEng {
        fn encode_images(&mut self, jobs: &[(PathBuf, PathBuf)], register: bool) -> Result<Vec<String>, String> {
            if let Some(reg) = &self.registered {
                reg.set(register);
            }
            let mut lines = Vec::with_capacity(jobs.len());
            for (i, (img, part)) in jobs.iter().enumerate() {
                if let Some(seen) = &self.seen {
                    seen.borrow_mut().push(img.file_name().unwrap().to_string_lossy().to_string());
                }
                let image = std::fs::read(img).unwrap();
                std::fs::write(part, (self.transform)(&image)).unwrap();
                let mut line = "OK 7 2 2 5".to_string();
                if let Some(handle) = &self.handle {
                    line.push_str(&format!(" media={}", handle(i)));
                }
                lines.push(line);
            }
            Ok(lines)
        }
        fn encode_video(&mut self, _video: &Path, out: &Path, _words: &str) -> Result<String, String> {
            std::fs::write(out, SVE).unwrap();
            Ok(self.video_line.clone())
        }
        fn registers_media(&self) -> bool {
            self.registers
        }
        fn video_state(&self) -> Option<String> {
            self.video.clone()
        }
    }

    /// `dynamic()`: an in-engine Vision with the fake attached, as the tests' `EngineVision({}) + attach(Eng())`.
    fn dynamic(media_cache: bool, eng: FakeEng) -> Vision {
        let mut v = Vision::engine(media_cache);
        v.cache_limit = BUDGET;
        v.attach(Box::new(eng));
        v
    }

    /// A sidecar whose encoder hands back `rows(image)` per image, as `encodes_as(v, rows)`.
    fn sidecar_rows(rows: impl Fn(&[u8]) -> Vec<u8> + 'static) -> Vision {
        let mut v = sidecar();
        v.enc = Box::new(move |img, out| {
            let image = std::fs::read(img).unwrap();
            std::fs::write(out, rows(&image)).unwrap();
            Ok("OK 7 2 2 5".to_string())
        });
        v
    }

    #[test]
    fn the_engine_path_encodes_and_carries_like_the_sidecar() {
        let mut v = dynamic(false, FakeEng::new());
        let (combined, counts) = v.encode(&blobs(&["a", "b"])).unwrap();
        assert_eq!(
            carried(combined.path()),
            vec![Some(SVE.to_vec()), Some(SVE.to_vec())]
        );
        assert_eq!(counts, vec![Rows::Image(7), Rows::Image(7)]);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn the_engine_batch_writes_scratch_files_of_its_own_each_attempt() {
        let mut v = dynamic(false, FakeEng::new());
        let seen: Rc<RefCell<Vec<String>>> = Rc::new(RefCell::new(Vec::new()));
        v.engine = Some(Box::new(FakeEng {
            seen: Some(Rc::clone(&seen)),
            ..FakeEng::new()
        }));
        assert!(readable(&mut v, &["a"]));
        v.cache.clear();
        v.cache_bytes = 0; // the same image encoded again: a second attempt
        assert!(readable(&mut v, &["a"]));
        let names = seen.borrow();
        assert_eq!(names.len(), 2);
        assert_ne!(names[0], names[1]); // a scratch file of its own each time
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn a_closed_engine_does_not_replace_its_workdir() {
        let mut v = dynamic(false, FakeEng::new());
        v.close();
        let missing = v.dir.clone();
        let err = match v.encode(&blobs(&["late image"])) {
            Err(e) => e,
            Ok(_) => panic!("expected the closed encoder to refuse"),
        };
        assert_eq!(err, "the vision encoder has shut down");
        assert_eq!(v.dir, missing);
        assert!(!missing.exists());
    }

    #[test]
    fn the_engine_manifest_has_opaque_handles_and_a_verified_fallback() {
        let registered = Rc::new(Cell::new(false));
        let mut v = dynamic(true, FakeEng {
            registers: true,
            registered: Some(Rc::clone(&registered)),
            handle: Some(Box::new(|i| format!("epoch:{i}"))),
            ..FakeEng::new()
        });
        let (combined, counts) = v.encode(&blobs(&["a", "b"])).unwrap();
        assert!(registered.get()); // the batch ENC ran with register=True
        assert_eq!(counts, vec![Rows::Image(7), Rows::Image(7)]);
        match &combined {
            Combined::Manifest(mf) => assert_eq!(std::fs::read(&mf.path).unwrap(), b"SVM1\nepoch:0\nepoch:1\n"),
            _ => panic!("expected a manifest"),
        }
        // Tamper the cached answers on disk; the manifest's verified fallback ignores them.
        for (_, entry) in v.cache.iter_mut() {
            std::fs::write(&entry.path, b"evil").unwrap();
        }
        let legacy = match &combined {
            Combined::Manifest(mf) => mf.legacy_path().unwrap().to_path_buf(),
            _ => unreachable!(),
        };
        assert_eq!(std::fs::read(&legacy).unwrap(), [SVE, SVE].concat());
        // A second request: legacy_path invalidated the handles, so it carries the bytes, not handles.
        let (again, _) = v.encode(&blobs(&["b", "a"])).unwrap();
        assert!(matches!(again, Combined::Path(_)));
        assert_eq!(std::fs::read(again.path()).unwrap(), [SVE, SVE].concat());
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn reattaching_discards_the_handles_but_keeps_the_verified_bytes() {
        let mut v = dynamic(true, FakeEng {
            registers: true,
            handle: Some(Box::new(|_| "old:1".to_string())),
            ..FakeEng::new()
        });
        let (old, _) = v.encode(&blobs(&["a"])).unwrap();
        match &old {
            Combined::Manifest(mf) => assert_eq!(std::fs::read(&mf.path).unwrap(), b"SVM1\nold:1\n"),
            _ => panic!("expected a manifest"),
        }
        // Reattach a plain engine: its handles and read-media notes are gone; the verified bytes stay.
        v.attach(Box::new(FakeEng::new()));
        let (current, _) = v.encode(&blobs(&["a"])).unwrap();
        assert!(matches!(current, Combined::Path(_)));
        assert_eq!(std::fs::read(current.path()).unwrap(), SVE);
        // The old manifest's verified fallback still serves the published bytes.
        let legacy = match &old {
            Combined::Manifest(mf) => mf.legacy_path().unwrap().to_path_buf(),
            _ => unreachable!(),
        };
        assert_eq!(std::fs::read(&legacy).unwrap(), SVE);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn another_engine_has_read_nothing() {
        let mut v = dynamic(false, FakeEng::new());
        let (first, _) = v.encode(&blobs(&["a"])).unwrap();
        if let Combined::File(mf) = &first {
            mf.read(&v.seen);
        }
        // A fresh engine has read nothing: "a" is encoded and carried again, not named.
        v.attach(Box::new(FakeEng::new()));
        let (again, _) = v.encode(&blobs(&["a"])).unwrap();
        assert_eq!(carried(again.path()), vec![Some(SVE.to_vec())]);
        assert_eq!(v.video_state(), None);
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn supply_puts_the_rows_the_engine_asks_for_in_the_file() {
        let mut v = sidecar();
        // The engine has read a, b, c; then the cache is dropped.
        let (first, _) = v.encode(&blobs(&["a", "b", "c"])).unwrap();
        if let Combined::File(mf) = &first {
            mf.read(&v.seen);
        }
        v.cache_limit = 0;
        v.evict();
        v.cache_limit = BUDGET; // the budget is restored, as the tests' temporary `VISION_CACHE_BYTES` patch reverts
        // a, b, c go by name; d is encoded and carried.
        let (mut request, _) = v.encode(&blobs(&["a", "b", "c", "d"])).unwrap();
        let jobs: Vec<Job> = blobs(&["a", "b", "c", "d"])
            .iter()
            .map(|d| ("image".to_string(), d.clone(), None))
            .collect();
        let before = request.path().to_path_buf();
        assert_eq!(carried(&before), vec![None, None, None, Some(SVE.to_vec())]);
        // Only the supply's re-encodes are observed, as `handed(v)` after the encode.
        let seen = recording_enc(&mut v);
        let supplied = {
            let mf = match &mut request {
                Combined::File(mf) => mf,
                _ => panic!("expected a file"),
            };
            v.supply(mf, &jobs, "media rows needed 1,2").unwrap()
        };
        assert!(supplied);
        let after = request.path().to_path_buf();
        assert_eq!(
            carried(&after),
            vec![None, Some(SVE.to_vec()), Some(SVE.to_vec()), Some(SVE.to_vec())]
        );
        assert_eq!(*seen.borrow(), vec![b"b".to_vec(), b"c".to_vec()]);
        assert!(!before.exists()); // the old file went with the rewrite
        // It has them: no second try; and a non-refusal is not a supply.
        let no_second = {
            let mf = match &mut request {
                Combined::File(mf) => mf,
                _ => panic!("expected a file"),
            };
            v.supply(mf, &jobs, "media rows needed 2").unwrap()
        };
        assert!(!no_second);
        let not_refusal = {
            let mf = match &mut request {
                Combined::File(mf) => mf,
                _ => panic!("expected a file"),
            };
            v.supply(mf, &jobs, "the prompt and its images do not match").unwrap()
        };
        assert!(!not_refusal);
        assert!(v.pinned.is_empty());
        std::fs::remove_dir_all(&v.dir).ok();
    }

    #[test]
    fn supply_one_picture_in_two_places() {
        let mut v = sidecar_rows(|image| [image, image, image].concat()); // the encoder answers image * 3
        let (first, _) = v.encode(&blobs(&["a"])).unwrap();
        if let Combined::File(mf) = &first {
            mf.read(&v.seen);
        }
        let (mut request, _) = v.encode(&blobs(&["a", "b", "a"])).unwrap();
        let jobs: Vec<Job> = blobs(&["a", "b", "a"])
            .iter()
            .map(|d| ("image".to_string(), d.clone(), None))
            .collect();
        assert_eq!(carried(request.path()), vec![None, Some(b"bbb".to_vec()), None]);
        let supplied = {
            let mf = match &mut request {
                Combined::File(mf) => mf,
                _ => panic!("expected a file"),
            };
            v.supply(mf, &jobs, "media rows needed 2").unwrap()
        };
        assert!(supplied);
        assert_eq!(
            carried(request.path()),
            vec![None, Some(b"bbb".to_vec()), Some(b"aaa".to_vec())]
        );
        // The same picture in two places keeps one identity, and the pins are all released.
        let heads = heads(request.path());
        assert_eq!(heads[0].0, heads[2].0);
        assert!(v.pinned.is_empty());
        std::fs::remove_dir_all(&v.dir).ok();
    }
}

mod plan_tests {
    use super::super::*;
    use serde_json::json;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::rc::Rc;

    fn words(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    fn cmd(values: &[&str]) -> Vec<String> {
        words(values)
    }

    // test_request_shapes.py::test_model_plan — the command it builds and the plan it reads
    #[test]
    fn model_plan_builds_the_command_and_reads_the_plan() {
        let seen: Rc<RefCell<Vec<Vec<String>>>> = Rc::new(RefCell::new(Vec::new()));
        let ok = PlanRun {
            returncode: 0,
            stderr: String::new(),
            stdout: "{\"devices\":\"1,0\",\"cards\":[{\"smi\":1},{\"smi\":0}],\"notes\":[],\"warning\":\"\",\"error\":\"\"}\n"
                .to_string(),
        };
        let s = Rc::clone(&seen);
        let ok = ok.clone();
        let mut run = move |c: &[String]| -> Result<PlanRun, String> {
            s.borrow_mut().push(c.to_vec());
            Ok(ok.clone())
        };
        let plan = model_plan(
            &mut run,
            "/x/basalt",
            "/m.basalt",
            &json!("1,0"),
            &words(&["--kv", "int8"]),
            &json!(null),
            &json!(null),
        )
        .unwrap();
        assert_eq!(plan.get("devices"), Some(&json!("1,0")));
        assert_eq!(
            seen.borrow().last().unwrap(),
            &cmd(&["/x/basalt", "--model", "/m.basalt", "--kv", "int8", "--gpu-plan", "--gpu", "1,0"])
        );
        // mode and share join the command; the cards come from the list
        model_plan(
            &mut run,
            "/x/basalt",
            "/m.basalt",
            &json!([1, 0]),
            &words(&[]),
            &json!("peer"),
            &json!([3, 1]),
        )
        .unwrap();
        assert_eq!(
            seen.borrow().last().unwrap(),
            &cmd(&[
                "/x/basalt", "--model", "/m.basalt", "--gpu-plan", "--gpu", "1,0", "--gpu-mode", "peer",
                "--gpu-share", "3,1"
            ])
        );
        // no gpu setting: no --gpu flags at all
        model_plan(
            &mut run,
            "/x/basalt",
            "/m.basalt",
            &json!(null),
            &words(&[]),
            &json!(null),
            &json!(null),
        )
        .unwrap();
        assert_eq!(
            seen.borrow().last().unwrap(),
            &cmd(&["/x/basalt", "--model", "/m.basalt", "--gpu-plan"])
        );

        // an error in the plan is raised as it came
        let bad = PlanRun {
            returncode: 2,
            stderr: String::new(),
            stdout: "{\"devices\":\"\",\"cards\":[],\"notes\":[],\"warning\":\"\",\"error\":\"gpu 2: 2 GPUs are visible (0-1)\"}"
                .to_string(),
        };
        let mut run_bad = move |_c: &[String]| -> Result<PlanRun, String> { Ok(bad.clone()) };
        let error = model_plan(
            &mut run_bad,
            "/x/basalt",
            "/m.basalt",
            &json!("2"),
            &words(&[]),
            &json!(null),
            &json!(null),
        )
        .unwrap_err();
        assert!(error.contains("2 GPUs are visible"), "{error}");

        // a refused flag: the engine's `error: ` line is the refusal
        let refused = PlanRun {
            returncode: 2,
            stdout: String::new(),
            stderr: "basalt: error: unknown argument: --kv\nusage: basalt\n".to_string(),
        };
        let mut run_refused = move |_c: &[String]| -> Result<PlanRun, String> { Ok(refused.clone()) };
        let error = model_plan(
            &mut run_refused,
            "/x/basalt",
            "/m.basalt",
            &json!(null),
            &words(&["--kv", "int8"]),
            &json!(null),
            &json!(null),
        )
        .unwrap_err();
        assert!(error.contains("unknown argument: --kv"), "{error}");

        // the engine could not be run at all
        let mut run_os = |_c: &[String]| -> Result<PlanRun, String> { Err("os error".to_string()) };
        let error = model_plan(
            &mut run_os,
            "/x/basalt",
            "/m.basalt",
            &json!("auto"),
            &words(&[]),
            &json!(null),
            &json!(null),
        )
        .unwrap_err();
        assert!(error.contains("could not check"), "{error}");
    }

    // test_request_shapes.py::test_inherited_flag_probe_stops_before_gpu_planning
    #[test]
    fn flag_refused_asks_the_engine_with_help() {
        let seen: Rc<RefCell<Vec<Vec<String>>>> = Rc::new(RefCell::new(Vec::new()));
        let supported = PlanRun {
            returncode: 0,
            stdout: String::new(),
            stderr: "usage: basalt\n".to_string(),
        };
        let refused = PlanRun {
            returncode: 2,
            stdout: String::new(),
            stderr: "basalt: error: unknown argument: --kv-resident\n".to_string(),
        };
        let answers: Rc<RefCell<VecDeque<PlanRun>>> =
            Rc::new(RefCell::new(VecDeque::from([supported, refused])));
        let s = Rc::clone(&seen);
        let a = Rc::clone(&answers);
        let mut run = move |c: &[String]| -> Result<PlanRun, String> {
            s.borrow_mut().push(c.to_vec());
            a.borrow_mut().pop_front().ok_or_else(|| "no answer".to_string())
        };
        let group = words(&["--kv-resident", "65536"]);
        assert!(!flag_refused(&mut run, "/x/basalt", "/qwen.basalt", &group));
        assert!(flag_refused(&mut run, "/x/basalt", "/gemma.basalt", &group));
        assert_eq!(
            seen.borrow()[0],
            cmd(&["/x/basalt", "--model", "/qwen.basalt", "--gpu-plan", "--kv-resident", "65536", "--help"])
        );
        assert_eq!(
            seen.borrow()[1],
            cmd(&["/x/basalt", "--model", "/gemma.basalt", "--gpu-plan", "--kv-resident", "65536", "--help"])
        );
        // the engine could not be run: not a refusal
        let mut run_err = |_c: &[String]| -> Result<PlanRun, String> { Err("os".to_string()) };
        assert!(!flag_refused(&mut run_err, "/x/basalt", "/m.basalt", &group));
    }
}
