mod tests {
    use super::super::*;

    #[test]
    fn load_progress_reads_only_the_weights_line() {
        assert_eq!(load_progress("basalt load: weights 10 100"), Some(("weights", 10, 100)));
        assert_eq!(load_progress("basalt load: ngram 1073741824 3221225472"), None);
        assert_eq!(load_progress("basalt load: total 100"), None);
        assert_eq!(load_progress("basalt load: weights ten 100"), None);
        assert_eq!(load_progress("basalt load: cuda0 10 100"), None);
        assert_eq!(load_progress("basalt generate: loaded 3 GiB"), None);
        assert_eq!(load_progress("basalt load: share cuda0 0 9"), None);
        assert_eq!(load_progress("basalt load: kv cuda0 100 5"), None);
    }

    #[test]
    fn load_total_reads_only_the_total_line() {
        assert_eq!(load_total("basalt load: total 4096"), Some(4096));
        assert_eq!(load_total("basalt load: total many"), None);
        assert_eq!(load_total("basalt load: weights 1 2"), None);
    }

    #[test]
    fn load_kv_reads_solo_slots_and_draft() {
        assert_eq!(
            load_kv("basalt load: kv cuda0 4509715660 262144"),
            Some(("cuda0", 4509715660, 262144, ""))
        );
        assert_eq!(load_kv("basalt load: kv slot cuda1 100 5"), Some(("cuda1", 100, 5, "slot")));
        assert_eq!(load_kv("basalt load: kv draft cuda0 100 5"), Some(("cuda0", 100, 5, "draft")));
        assert_eq!(load_kv("basalt load: kv cuda0 x 1"), None);
        assert_eq!(load_kv("basalt load: kv other cuda0 1 2"), None);
        assert_eq!(load_kv("basalt load: kv slot cuda1 100 5 900"), None);
    }

    #[test]
    fn load_planning_is_the_planning_line() {
        assert!(load_planning("basalt load: planning"));
        assert!(!load_planning("basalt load: total 4096"));
    }

    #[test]
    fn load_stages_reads_the_plan() {
        assert_eq!(
            load_stages("basalt load: stages cuda0, cuda1, cuda2, cuda3, ram").unwrap(),
            vec!["cuda0", "cuda1", "cuda2", "cuda3", "ram"]
        );
        assert_eq!(
            load_stages("basalt load: stages cuda0, n-gram table, ram").unwrap(),
            vec!["cuda0", "n-gram table", "ram"]
        );
        assert_eq!(load_stages("basalt load: stages 5"), None);
    }

    #[test]
    fn load_share_reads_each_part_by_name() {
        assert_eq!(
            load_share("basalt load: share cuda0 0 13421772800"),
            Some(("cuda0".to_string(), 0, 13421772800))
        );
        assert_eq!(load_share("basalt load: share ram 5 9"), Some(("ram".to_string(), 5, 9)));
        assert_eq!(
            load_share("basalt load: share n-gram table 5 9"),
            Some(("n-gram table".to_string(), 5, 9))
        );
        assert_eq!(load_share("basalt load: share 5 9"), None);
        assert_eq!(load_share("basalt load: share cuda0 x 9"), None);
        assert_eq!(load_share("basalt load: share cuda0 9"), None);
    }

    #[test]
    fn load_into_reads_where_the_engine_places() {
        assert_eq!(load_into("basalt load: into cuda0").as_deref(), Some("cuda0"));
        assert_eq!(load_into("basalt load: into ram").as_deref(), Some("ram"));
        assert_eq!(load_into("basalt load: into n-gram table").as_deref(), Some("n-gram table"));
        assert_eq!(load_into("basalt load: into 5"), None);
        assert_eq!(load_into("basalt load: weights 1 2"), None);
        assert_eq!(load_into("basalt load: into"), None);
    }

    #[test]
    fn engine_error_reads_the_error_marker() {
        assert_eq!(engine_error("basalt error: x y").as_deref(), Some("x y"));
        assert_eq!(engine_error("basalt error: "), None);
        assert_eq!(engine_error("basalt warning: x"), None);
        assert_eq!(engine_error("basalt generate: error: the weight arena failed").as_deref(), Some("the weight arena failed"));
        assert_eq!(engine_error("basalt: error: dec_moe_vram: formats 1 / 2").as_deref(), Some("dec_moe_vram: formats 1 / 2"));
        assert_eq!(engine_error("basalt generate: warning: x"), None);
        assert_eq!(engine_error("basalt generate: no error here, nothing failed"), None);
        assert_eq!(engine_error("CUDA error: out of memory"), None);
    }

    #[test]
    fn engine_warning_reads_the_warning_marker() {
        assert_eq!(
            engine_warning("basalt: warning: --route-tail-skip 9 drops low-ranked missed experts").as_deref(),
            Some("--route-tail-skip 9 drops low-ranked missed experts")
        );
        assert_eq!(
            engine_warning("basalt: warning: --route-prior 0.5 changes expert routing").as_deref(),
            Some("--route-prior 0.5 changes expert routing")
        );
        assert_eq!(engine_warning("basalt serve: warning: model 60.0 GiB").as_deref(), Some("model 60.0 GiB"));
        assert_eq!(engine_warning("basalt warning: older form").as_deref(), Some("older form"));
        assert_eq!(
            engine_warning("basalt warning: model 60.0 GiB, free 40.0 GiB").as_deref(),
            Some("model 60.0 GiB, free 40.0 GiB")
        );
        assert_eq!(engine_warning("basalt generate: WARNING: not a marker"), None);
        assert_eq!(engine_warning("basalt serve: warning: "), None);
    }

    #[test]
    fn engine_ram_floor_reads_the_floor_line() {
        let text = "9.3 GiB (2.0 margin + 7.3 cache), 20.0 GiB experts on SSD, RAM copy <= 12.0 of 30.0 GiB";
        assert_eq!(engine_ram_floor(&format!("basalt generate: RAM floor {text}")).as_deref(), Some(text));
        assert_eq!(engine_ram_floor("basalt generate: RAM floor 4.0 GiB").as_deref(), Some("4.0 GiB"));
        assert_eq!(engine_ram_floor("basalt serve: RAM floor 4.0 GiB"), None);
        assert_eq!(engine_ram_floor("basalt generate: RAM floor "), None);
        assert_eq!(engine_ram_floor("basalt generate: session is up"), None);
    }

    fn temp_log(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("basalt_progress_test");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn start_last_line_reads_the_last_meaningful_line() {
        let p = temp_log("last_line.log");
        let before = "basalt serve: an earlier start's line\n";
        std::fs::write(
            &p,
            format!(
                "{before}basalt serve: line 1\nbasalt generate: cannot open the pack\n\
                 basalt warning: slow disk\n\n"
            ),
        )
        .unwrap();
        let path = p.to_str().unwrap();
        assert_eq!(start_last_line(Some(path), before.len() as i64), "cannot open the pack");
        let size = std::fs::metadata(&p).unwrap().len() as i64;
        assert_eq!(start_last_line(Some(path), size), ""); // nothing from this start
        assert_eq!(start_last_line(None, 0), "");
        assert_eq!(start_last_line(Some("/nonexistent/basalt_progress_missing.log"), 0), "");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn start_errors_and_last_line_skip_earlier_starts() {
        let p = temp_log("start_errors.log");
        std::fs::write(&p, "basalt generate: error: an earlier start\n").unwrap();
        let off = std::fs::metadata(&p).unwrap().len() as i64;
        {
            use std::io::Write;
            std::fs::OpenOptions::new()
                .append(true)
                .open(&p)
                .unwrap()
                .write_all(
                    b"basalt generate: GPU 0\nbasalt generate: warning: slow\n\
                      basalt generate: error: first\nbasalt serve: error: second\n\
                      basalt serve: no error\n",
                )
                .unwrap();
        }
        let path = p.to_str().unwrap();
        assert_eq!(
            start_errors(Some(path), off),
            vec!["first".to_string(), "second".to_string()]
        );
        assert_eq!(start_last_line(Some(path), off), "no error");
        assert!(start_errors(None, 0).is_empty());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn start_failure_hint_reads_the_mtp_lines() {
        let p = temp_log("draft_head.log");
        std::fs::write(
            &p,
            "basalt mtp: warning: the draft head over 106299 tokens needs 348 MiB of VRAM \
             and 120 MiB is free.\nbasalt mtp: hint: free VRAM (...)\n\
             basalt serve: error: mtp: the draft head does not fit\n",
        )
        .unwrap();
        let path = p.to_str().unwrap();
        let h = start_failure_hint(Some(path), 0);
        assert!(h.contains("348 MiB"), "{h}");
        assert!(h.contains("free VRAM"), "{h}");
        assert!(h.starts_with(". mtp: the draft head does not fit. "), "{h}");
        // A log with no draft-head failure gives no hint; a missing log gives none either.
        assert_eq!(start_failure_hint(None, 0), "");
        assert_eq!(start_failure_hint(Some("/nonexistent/basalt_progress_missing.log"), 0), "");
        let _ = std::fs::remove_file(&p);
    }
}

mod bars_tests {
    use super::super::*;
    use std::sync::{Arc, Mutex};

    const G: i64 = 1 << 30;

    /// A stream that keeps what was written to it: Python's `io.StringIO` / `Tty`.
    struct MemOut {
        sink: Arc<Mutex<String>>,
        tty: bool,
        columns: Option<usize>,
    }

    impl MemOut {
        fn new(tty: bool) -> (MemOut, Arc<Mutex<String>>) {
            let sink = Arc::new(Mutex::new(String::new()));
            (
                MemOut {
                    sink: sink.clone(),
                    tty,
                    columns: None,
                },
                sink,
            )
        }
        fn text(sink: &Arc<Mutex<String>>) -> String {
            sink.lock().unwrap().clone()
        }
    }

    impl Out for MemOut {
        fn isatty(&self) -> bool {
            self.tty
        }
        fn write(&mut self, text: &str) {
            self.sink.lock().unwrap().push_str(text);
        }
        fn flush(&mut self) {}
        fn columns(&self) -> Option<usize> {
            self.columns
        }
    }

    /// What a terminal shows after `raw`: cursor-up and erase-line moves applied to the written
    /// lines. Python's `test_load_progress.py::_screen`.
    fn screen(raw: &str) -> Vec<String> {
        let mut rows = vec![String::new()];
        let mut r = 0usize;
        let bytes = raw.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if raw[i..].starts_with('\n') {
                r += 1;
                while rows.len() <= r {
                    rows.push(String::new());
                }
                i += 1;
            } else if raw[i..].starts_with("\x1b[1A") {
                r = r.saturating_sub(1);
                i += 4;
            } else if raw[i..].starts_with("\x1b[2K") {
                while rows.len() <= r {
                    rows.push(String::new());
                }
                rows[r] = String::new();
                i += 4;
            } else {
                let mut j = i;
                while j < bytes.len()
                    && !(raw[j..].starts_with('\n')
                        || raw[j..].starts_with("\x1b[1A")
                        || raw[j..].starts_with("\x1b[2K"))
                {
                    j += 1;
                }
                while rows.len() <= r {
                    rows.push(String::new());
                }
                rows[r].push_str(&raw[i..j]);
                i = j;
            }
        }
        rows.into_iter().filter(|x| !x.is_empty()).collect()
    }

    /// A start as the engine reads it out: the total, each destination's share at 0, then the
    /// cards in turn and RAM, each share line beside the weights line of its stage. `overlap`:
    /// RAM reads land during the card sweep. Returns the weights rows drawn per stage. Python's
    /// `test_load_progress.py::_start`.
    fn a_start(
        out: MemOut,
        gpus: Vec<i64>,
        shares: Vec<(&str, i64)>,
        overlap: bool,
    ) -> IndexMap<String, Vec<String>> {
        let bars = LoadBars::new(Box::new(out), gpus);
        let total: i64 = shares.iter().map(|(_, b)| *b).sum();
        bars.set_total(total);
        bars.update(WEIGHTS, 0, total);
        for (t, b) in &shares {
            bars.set_share(t, 0, *b);
        }
        bars.set_stages(&shares.iter().map(|(t, _)| t.to_string()).collect::<Vec<_>>());
        let mut have: IndexMap<&str, i64> = shares.iter().map(|(t, _)| (*t, 0)).collect();
        let mut seen: IndexMap<String, Vec<String>> = IndexMap::new();
        for (t, b) in &shares {
            bars.set_into(t);
            for k in [1, 2] {
                if overlap && *t != "ram" && k == 1 {
                    // a RAM read lands beside the card read
                    let ram = *have.get("ram").unwrap();
                    let ram_total = shares.iter().find(|(s, _)| *s == "ram").unwrap().1;
                    have.insert("ram", ram + G / 4);
                    bars.set_share("ram", ram + G / 4, ram_total);
                }
                let h = (*have.get(t).unwrap()).max(b * k / 2);
                have.insert(t, h);
                bars.set_share(t, h, *b);
                let sum: i64 = have.values().sum();
                bars.update(WEIGHTS, sum, total);
                seen.entry(t.to_string()).or_default().push(bars.lines()[0].clone());
            }
        }
        bars.update(WEIGHTS, total, total);
        bars.finish();
        seen
    }

    /// test_load_progress.py::test_log_output_prints_only_the_result.
    #[test]
    fn log_output_prints_only_the_result() {
        let (out, sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        bars.set_total(100 << 30);
        for d in (0..=100).step_by(5) {
            bars.update(WEIGHTS, (d as i64) << 30, 100 << 30);
        }
        assert_eq!(MemOut::text(&sink), "");
        bars.finish();
        let text = MemOut::text(&sink);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].starts_with("[server] loaded   100.0GiB "), "{lines:?}");
    }

    /// test_load_progress.py::test_unfinished_start_is_not_reported.
    #[test]
    fn unfinished_start_is_not_reported() {
        let (out, sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        bars.set_total(4 << 30);
        bars.update(WEIGHTS, 1 << 30, 4 << 30);
        bars.finish();
        assert_eq!(MemOut::text(&sink), "");
    }

    /// test_load_progress.py::test_one_bar_for_the_whole_model.
    #[test]
    fn one_bar_for_the_whole_model() {
        let (out, sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.update(WEIGHTS, 1 << 30, 0); // no total yet: a count
        let last = MemOut::text(&sink).lines().last().unwrap().to_string();
        assert_eq!(
            last.split("\x1b[2K").last().unwrap(),
            "[server] loading model weights    1.0 GiB"
        );
        bars.update(WEIGHTS, 3 << 30, 4 << 30);
        assert_eq!(bars.lines().len(), 1);
        assert_eq!(
            bars.lines()[0],
            format!(
                "[server] loading model weights [{}>{}]   3.0/4.0 GiB",
                "=".repeat(18),
                " ".repeat(5)
            )
        );
        bars.say("[server] warning: x");
        assert!(MemOut::text(&sink).contains("\x1b[1A\x1b[2K[server] warning: x\n"));
    }

    /// test_load_progress.py::test_the_one_bar_says_where_the_engine_places.
    #[test]
    fn the_one_bar_says_where_the_engine_places() {
        let (out, _sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]); // CUDA ordinals 0, 1 are nvidia-smi 2, 3
        bars.set_total(4 << 30);
        bars.set_stages(&["cuda0".to_string(), "cuda1".to_string(), "ram".to_string()]);
        bars.set_into("cuda0"); // each card's share in turn, first
        bars.update(WEIGHTS, 1 << 30, 4 << 30);
        assert_eq!(
            bars.lines(),
            vec![format!(
                "[server] loading model weights: cuda2 [{}>{}]   1.0/4.0 GiB",
                "=".repeat(6),
                " ".repeat(17)
            )]
        );
        bars.set_into("cuda1");
        bars.update(WEIGHTS, 2 << 30, 4 << 30);
        assert_eq!(
            bars.lines(),
            vec![format!(
                "[server] loading model weights: cuda3 [{}>{}]   2.0/4.0 GiB",
                "=".repeat(12),
                " ".repeat(11)
            )]
        );
        bars.set_into("ram"); // then RAM, on the same bar, which stays put
        assert_eq!(
            bars.lines(),
            vec![format!(
                "[server] loading model weights: ram   [{}>{}]   2.0/4.0 GiB",
                "=".repeat(12),
                " ".repeat(11)
            )]
        );
        // off a terminal: a change prints nothing, a sample of the whole load is no stage's
        let (log_out, log_sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(log_out), vec![]);
        bars.set_total(4 << 30);
        bars.set_into("cuda0");
        bars.update(WEIGHTS, 3 << 30, 4 << 30);
        bars.set_into("ram");
        assert_eq!(MemOut::text(&log_sink), "");
        assert_eq!(
            bars.lines(),
            vec![format!(
                "[server] loading model weights [{}>{}]   3.0/4.0 GiB",
                "=".repeat(18),
                " ".repeat(5)
            )]
        );
    }

    /// test_load_progress.py::test_four_cards_then_ram_on_one_bar_that_never_shifts.
    #[test]
    fn four_cards_then_ram_on_one_bar_that_never_shifts() {
        let stages: Vec<String> = ["cuda0", "cuda1", "cuda2", "cuda3", "ram"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (out, _sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![3, 10, 1, 0]); // nvidia-smi numbers: cuda10 is the widest
        bars.set_total(10 << 30);
        bars.set_stages(&stages);
        let mut seen: Vec<String> = Vec::new();
        for (i, target) in stages.iter().enumerate() {
            bars.set_into(target);
            bars.update(WEIGHTS, ((2 * i + 1) as i64) << 30, 10 << 30);
            seen.push(bars.lines()[0].clone());
        }
        let heads: Vec<&str> = seen.iter().map(|line| line.split(" [").next().unwrap()).collect();
        assert_eq!(
            heads,
            vec![
                "[server] loading model weights: cuda3 ",
                "[server] loading model weights: cuda10",
                "[server] loading model weights: cuda1 ",
                "[server] loading model weights: cuda0 ",
                "[server] loading model weights: ram   ",
            ]
        );
        // the bar starts in one column throughout
        let cols: std::collections::HashSet<usize> = seen
            .iter()
            .map(|line| line[9..].find(" [").unwrap() + 9)
            .collect();
        assert_eq!(cols.len(), 1);
        assert!(seen.last().unwrap().ends_with("]   9.0/10.0 GiB"));
    }

    /// test_load_progress.py::test_one_card_the_label_carries_the_stages_own_part_and_the_result_splits_the_total.
    #[test]
    fn one_card_the_label_carries_the_stages_own_part_and_the_result_splits_the_total() {
        let (out, sink) = MemOut::new(true);
        let seen = a_start(
            out,
            vec![0],
            vec![("cuda0", (12.5 * G as f64) as i64), ("ram", (64.3 * G as f64) as i64)],
            false,
        );
        assert!(
            seen["cuda0"][0].starts_with("[server] loading model weights: cuda0  6.2/12.5 ["),
            "{seen:?}"
        );
        assert!(
            seen["cuda0"][1].starts_with("[server] loading model weights: cuda0 12.5/12.5 ["),
            "{seen:?}"
        );
        assert!(
            seen["ram"][1].starts_with("[server] loading model weights: ram   64.3/64.3 ["),
            "{seen:?}"
        );
        let rows: Vec<&String> = seen.values().flatten().collect();
        let cols: std::collections::HashSet<usize> =
            rows.iter().map(|r| r.find(" [").unwrap()).collect();
        assert_eq!(cols.len(), 1, "{rows:?}"); // the bar starts in one column throughout
        let text = MemOut::text(&sink);
        let loaded: Vec<&str> = text
            .lines()
            .filter(|x| x.contains("[server] loaded"))
            .map(|x| x.split("\x1b[2K").last().unwrap())
            .collect();
        assert_eq!(loaded.len(), 1, "{loaded:?}");
        let loaded = loaded[0];
        assert!(
            loaded.starts_with("[server] loaded   76.8GiB ")
                && loaded.ends_with("  cuda0=12.5GiB ram=64.3GiB"),
            "{loaded:?}"
        );
        assert!(loaded.contains("s  "), "{loaded:?}"); // the elapsed time sits between
    }

    /// test_load_progress.py::test_two_cards_the_result_names_each_card_as_nvidia_smi_numbers_it.
    #[test]
    fn two_cards_the_result_names_each_card_as_nvidia_smi_numbers_it() {
        let (out, sink) = MemOut::new(true);
        a_start(
            out,
            vec![2, 3],
            vec![("cuda0", 23 * G), ("cuda1", 9 * G), ("ram", 40 * G)],
            true,
        );
        let text = MemOut::text(&sink);
        let loaded: Vec<&str> = text
            .lines()
            .filter(|x| x.contains("[server] loaded"))
            .map(|x| x.split("\x1b[2K").last().unwrap())
            .collect();
        assert_eq!(loaded.len(), 1, "{loaded:?}");
        let loaded = loaded[0];
        assert!(loaded.ends_with("  cuda2=23.0GiB cuda3=9.0GiB ram=40.0GiB"), "{loaded}");
        assert!(!text.contains("placed")); // a terminal keeps its one bar
    }

    /// test_load_progress.py::test_four_cards_and_ram_keep_one_bar_column_and_a_zero_card_prints_zero.
    #[test]
    fn four_cards_and_ram_keep_one_bar_column_and_a_zero_card_prints_zero() {
        let (out, sink) = MemOut::new(true);
        let seen = a_start(
            out,
            vec![3, 10, 1, 0],
            vec![
                ("cuda0", 30 * G),
                ("cuda1", 14 * G),
                ("cuda2", 0),
                ("cuda3", 7 * G),
                ("ram", 101 * G),
            ],
            false,
        );
        let rows: Vec<&String> = seen.values().flatten().collect();
        let cols: std::collections::HashSet<usize> =
            rows.iter().map(|r| r.find(" [").unwrap()).collect();
        assert_eq!(cols.len(), 1, "{rows:?}");
        assert!(
            seen["cuda1"][0].starts_with("[server] loading model weights: cuda10    7.0/14.0 ["),
            "{seen:?}"
        );
        let text = MemOut::text(&sink);
        let loaded: Vec<&str> = text
            .lines()
            .filter(|x| x.contains("[server] loaded"))
            .map(|x| x.split("\x1b[2K").last().unwrap())
            .collect();
        assert_eq!(loaded.len(), 1, "{loaded:?}");
        let loaded = loaded[0];
        assert!(
            loaded.ends_with("  cuda3=30.0GiB cuda10=14.0GiB cuda1=0.0GiB cuda0=7.0GiB ram=101.0GiB"),
            "{loaded}"
        );
    }

    /// test_load_progress.py::test_off_a_terminal_each_stage_prints_once_with_its_own_total.
    #[test]
    fn off_a_terminal_each_stage_prints_once_with_its_own_total() {
        let (out, sink) = MemOut::new(false);
        a_start(
            out,
            vec![0, 1],
            vec![
                ("cuda0", (23.25 * G as f64) as i64),
                ("cuda1", 0),
                ("ram", (55.6 * G as f64) as i64),
            ],
            true,
        );
        let text = MemOut::text(&sink);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{lines:?}"); // no sample of the whole load reads as a stage
        assert!(lines[0].starts_with("[server] placed   cuda0 23.2GiB "), "{lines:?}");
        assert!(lines[1].starts_with("[server] placed   ram 55.6GiB "), "{lines:?}");
        assert!(
            lines[2].starts_with("[server] loaded   78.8GiB ")
                && lines[2].ends_with("  cuda0=23.2GiB cuda1=0.0GiB ram=55.6GiB"),
            "{lines:?}"
        );
        assert!(!text.contains('\x1b'));
    }

    /// test_load_progress.py::test_the_result_parts_add_up_to_the_total_as_printed.
    #[test]
    fn the_result_parts_add_up_to_the_total_as_printed() {
        for parts in [
            vec![1.25, 1.25, 1.25],
            vec![12.45, 64.45],
            vec![0.04, 0.04, 0.04, 9.88],
            vec![3.0, 0.0, 5.0],
        ] {
            let (out, _sink) = MemOut::new(false);
            let bars = LoadBars::new(Box::new(out), vec![]);
            let sizes: Vec<i64> = parts.iter().map(|p| (*p * G as f64) as i64).collect();
            for (i, b) in sizes.iter().enumerate() {
                bars.set_share(&format!("cuda{i}"), 0, *b);
            }
            let split = bars.split(sizes.iter().sum());
            let got: Vec<f64> = split
                .split(' ')
                .map(|x| x.split('=').nth(1).unwrap()[..x.split('=').nth(1).unwrap().len() - 3]
                    .parse::<f64>()
                    .unwrap())
                .collect();
            assert_eq!(got.len(), parts.len(), "{split}");
            let want: f64 = format!("{:.1}", sizes.iter().map(|&x| x as f64).sum::<f64>() / G as f64)
                .parse()
                .unwrap();
            let sum: f64 = got.iter().sum();
            assert!((sum - want).abs() < 1e-6, "{split} vs {want}");
            for (g, p) in got.iter().zip(parts.iter()) {
                assert!((g - p).abs() <= 0.1 + 1e-9, "{split}");
            }
        }
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        assert_eq!(bars.split(10), ""); // an engine that announced no split
    }

    /// test_load_progress.py::test_a_total_that_grows_or_shrinks_moves_the_bar.
    #[test]
    fn a_total_that_grows_or_shrinks_moves_the_bar() {
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        bars.update(WEIGHTS, 2 << 30, 4 << 30);
        bars.update(WEIGHTS, 3 << 30, 8 << 30); // a stage's share was added
        assert_eq!(bars.progress(), (Some(37), 3.0));
        bars.update(WEIGHTS, 4 << 30, 4 << 30); // a part was left on the file
        assert_eq!(bars.progress().1, 4.0);
    }

    /// test_load_progress.py::test_a_named_part_is_a_share_of_the_one_bar.
    #[test]
    fn a_named_part_is_a_share_of_the_one_bar() {
        let (out, sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.set_total(5 << 30);
        for (target, total) in [("cuda0", 2 << 30), ("n-gram table", 3 << 30)] {
            bars.set_share(target, 0, total);
        }
        bars.set_into("cuda0");
        bars.set_share("cuda0", 2 << 30, 2 << 30);
        bars.update(WEIGHTS, 2 << 30, 5 << 30);
        bars.set_into("n-gram table");
        bars.set_share("n-gram table", 1 << 30, 3 << 30);
        bars.update(WEIGHTS, 3 << 30, 5 << 30);
        let rows = screen(&MemOut::text(&sink));
        assert_eq!(
            rows,
            vec![format!(
                "[server] loading model weights: n-gram table 1.0/3.0 [{}>{}]   3.0/5.0 GiB",
                "=".repeat(14),
                " ".repeat(9)
            )]
        );
        assert_eq!(bars.progress(), (Some(60), 3.0));
        bars.set_share("n-gram table", 3 << 30, 3 << 30);
        bars.update(WEIGHTS, 5 << 30, 5 << 30);
        bars.finish();
        let text = MemOut::text(&sink);
        assert!(
            text.contains("[server] loaded   5.0GiB ") && text.contains("cuda2=2.0GiB n-gram table=3.0GiB\n"),
            "{text}"
        );
    }

    /// test_load_progress.py::test_kv_is_a_line_after_the_result_and_not_a_load (the bars half;
    /// the `load_kv` parse assertions live with the parsers above).
    #[test]
    fn kv_is_a_line_after_the_result_and_not_a_load() {
        let (out, sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.set_total(2 << 30);
        bars.set_kv("cuda0", 4 << 30, 262144, "");
        bars.update(WEIGHTS, 2 << 30, 2 << 30);
        bars.finish();
        let text = MemOut::text(&sink);
        let mut lines = text.lines();
        let first = lines.next().unwrap();
        let second = lines.next().unwrap();
        assert!(first.starts_with("[server] loaded   2.0GiB "), "{first}"); // the allocation is not in the total
        assert_eq!(second, "[server] kv       4.0GiB cuda2 tokens=262144");
    }

    /// test_load_progress.py::test_kv_line_sums_solo_slots_and_draft_per_device.
    #[test]
    fn kv_line_sums_solo_slots_and_draft_per_device() {
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.set_kv("cuda0", 4 << 30, 262144, "");
        bars.set_kv("cuda0", 4 << 30, 262144, "slot");
        bars.set_kv("cuda0", 4 << 30, 262144, "slot");
        bars.set_kv("cuda0", 1 << 29, 262144, "draft");
        bars.set_kv("cuda1", 1 << 30, 1000, "slot");
        assert_eq!(
            bars.kv_lines(),
            vec![
                "[server] kv       12.5GiB cuda2 solo=262144 slots=2x262144 draft=0.5GiB",
                "[server] kv       1.0GiB cuda3 slots=1x1000",
            ]
        );
    }

    /// test_load_progress.py::test_an_elastic_kv_line_reads_backed_over_the_ceiling (the bars
    /// half; `info_kv_rooms` parses the engine's INFO facts and lands with the engine slice).
    #[test]
    fn an_elastic_kv_line_reads_backed_over_the_ceiling() {
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.set_kv("cuda0", 536870912, 262144, "");
        bars.set_kv("cuda0", 107374182, 262144, "draft");
        bars.set_kv_room("cuda0", 4080218931, 262144);
        assert_eq!(
            bars.kv_lines(),
            vec!["[server] kv       0.6/4.4GiB cuda2 elastic ceiling=262144"]
        );
        let (out, _sink) = MemOut::new(false);
        let slots = LoadBars::new(Box::new(out), vec![]);
        for _ in 0..16 {
            // 16 slots of a 1M context each: 12 GiB a slot when full
            slots.set_kv("cuda0", 1 << 26, 1048576, "slot");
        }
        slots.set_kv_room("cuda0", 10 << 30, 962560);
        assert_eq!(
            slots.kv_lines(),
            vec!["[server] kv       1.0/11.0GiB cuda0 elastic slots=16 ceiling=962560"]
        );
    }

    /// test_load_progress.py::test_a_held_kv_floor_reads_held_over_the_ceiling (the bars half;
    /// `info_kv_floors` lands with the engine slice).
    #[test]
    fn a_held_kv_floor_reads_held_over_the_ceiling() {
        let (out, _sink) = MemOut::new(false);
        let full = LoadBars::new(Box::new(out), vec![]);
        full.set_kv("cuda0", 1 << 28, 262144, "");
        full.set_kv("cuda0", 1 << 28, 262144, "slot");
        full.set_kv("cuda0", 1 << 28, 262144, "slot");
        full.set_kv_room("cuda0", (4 << 30) - (3 << 28), 1310720);
        full.set_kv_floor("cuda0", 4 << 30);
        assert_eq!(
            full.kv_lines(),
            vec!["[server] kv       held 4.0/4.0GiB cuda0 solo=262144 slots=2 ceiling=1310720"]
        );
        let (out, _sink) = MemOut::new(false);
        let part = LoadBars::new(Box::new(out), vec![]);
        part.set_kv("cuda0", 1 << 28, 262144, "");
        part.set_kv_room("cuda0", (10 << 30) + (1 << 28), 1310720);
        part.set_kv_floor("cuda0", 4 << 30);
        assert_eq!(
            part.kv_lines(),
            vec!["[server] kv       held 4.0/10.5GiB cuda0 elastic ceiling=1310720"]
        );
    }

    /// test_load_progress.py::test_a_kv_room_marks_only_its_own_device.
    #[test]
    fn a_kv_room_marks_only_its_own_device() {
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        bars.set_kv("cuda0", 1 << 29, 262144, "");
        bars.set_kv("cuda1", 1 << 30, 262144, "");
        bars.set_kv_room("cuda0", 5 << 29, 200000);
        bars.set_kv_room("cuda2", 2 << 30, 150000); // a device whose state backs nothing at start
        assert_eq!(
            bars.kv_lines(),
            vec![
                "[server] kv       0.5/3.0GiB cuda0 elastic ceiling=200000",
                "[server] kv       1.0GiB cuda1 tokens=262144",
                "[server] kv       0.0/2.0GiB cuda2 elastic ceiling=150000",
            ]
        );
    }

    /// test_load_progress.py::test_names_follow_the_picked_cards.
    #[test]
    fn names_follow_the_picked_cards() {
        let (out, _sink) = MemOut::new(false);
        assert_eq!(LoadBars::new(Box::new(out), vec![2, 3]).key("cuda1"), "cuda3");
        let (out, _sink) = MemOut::new(false);
        assert_eq!(LoadBars::new(Box::new(out), vec![]).key("cuda1"), "cuda1");
    }

    /// The rate/beat helpers the narrator reads, pinned directly: a row that stands still
    /// unfinished carries no rate; the beat mean never reads the first beat.
    #[test]
    fn rates_follow_the_row_rules() {
        let (out, _sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![]);
        // A row read once and left alone: no honest rate yet.
        bars.update(WEIGHTS, 1 << 30, 4 << 30);
        assert_eq!(bars.lines()[0], format!(
            "[server] loading model weights [{}>{}]   1.0/4.0 GiB",
            "=".repeat(6),
            " ".repeat(17)
        ));
        // The beat rate: no earlier read, so the first beat reads blank.
        assert_eq!(beat_rate(3 << 30, 2.0, 2.0, 3 << 30), ""); // now <= since
        assert_eq!(beat_rate(3 << 30, 2.0, 1.0, 3 << 30), ""); // no bytes moved
        assert_eq!(beat_rate((3 << 30) + 1_000_000, 2.0, 1.0, 3 << 30), "  1 MB/s");
        assert_eq!(beat_rate((3 << 30) + 2_000_000, 3.0, 1.0, 3 << 30), "  1 MB/s");
        assert_eq!(beat_rate(4 << 30, 2.0, 1.0, 3 << 30), "  1074 MB/s"); // 1 GiB over 1 s
    }
}

mod narrator_tests {
    use super::super::*;
    use std::fs::OpenOptions;

    const G: i64 = 1 << 30;

    /// The ACTIVE global is a process global (Python's `_active`), and cargo test runs tests in
    /// parallel threads where Python's unittest is serial: every test that registers bars takes
    /// this lock for its duration, so no two narrators or `server_line` calls interleave.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A stream that keeps what was written to it: Python's `io.StringIO` / `Tty`.
    struct MemOut {
        sink: Arc<Mutex<String>>,
        tty: bool,
    }

    impl MemOut {
        fn new(tty: bool) -> (MemOut, Arc<Mutex<String>>) {
            let sink = Arc::new(Mutex::new(String::new()));
            (MemOut { sink: sink.clone(), tty }, sink)
        }
    }

    impl Out for MemOut {
        fn isatty(&self) -> bool {
            self.tty
        }
        fn write(&mut self, text: &str) {
            self.sink.lock().unwrap_or_else(|e| e.into_inner()).push_str(text);
        }
        fn flush(&mut self) {}
        fn columns(&self) -> Option<usize> {
            None // Python's StringIO has no fileno: width 0, no fitting
        }
    }

    fn text(sink: &Arc<Mutex<String>>) -> String {
        sink.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn temp_log(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("basalt_progress_test");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// Append to the log, as the engine reads its lines out.
    fn append(log: &Path, line: &str) {
        let mut file = OpenOptions::new().append(true).open(log).unwrap();
        file.write_all(line.as_bytes()).unwrap();
        file.flush().unwrap();
    }

    /// Start the narrator on a log: Python's `narrate` helper in the heartbeat tests.
    fn narrate(log: &Path, out: Box<dyn Out>) -> (std::thread::JoinHandle<()>, Arc<ThreadEvent>) {
        let done = ThreadEvent::new();
        let d = Arc::clone(&done);
        let path = log.to_path_buf();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).heartbeat(0.5).out(out).gpus(vec![0]).run(&*d)
        });
        (handle, done)
    }

    /// The weights rows of a capture: Python's `weights_rows`.
    fn weights_rows(cap: &str) -> Vec<String> {
        let re = Regex::new(r"\d+\.\d/\d+\.\d GiB").unwrap();
        cap.lines()
            .filter(|l| l.contains("model weights") && re.is_match(l))
            .map(str::to_string)
            .collect()
    }

    /// What a terminal of `cols` columns shows: cursor-up, erase-line and line feeds applied,
    /// long lines wrapped. Python's `test_load_heartbeat_bars.py::screen`.
    fn screen_at(raw: &str, cols: usize) -> Vec<String> {
        // Split on the control sequences, keeping the separators (Python's re.split with a
        // capturing group).
        let mut parts: Vec<&str> = Vec::new();
        let mut start = 0;
        let bytes = raw.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let seq = if bytes[i..].starts_with(b"\x1b[1A") {
                "\x1b[1A"
            } else if bytes[i..].starts_with(b"\x1b[2K") {
                "\x1b[2K"
            } else if bytes[i..].starts_with(b"\n") {
                "\n"
            } else {
                i += 1;
                continue;
            };
            parts.push(&raw[start..i]);
            parts.push(seq);
            start = i + seq.len();
            i = start;
        }
        parts.push(&raw[start..]);

        let mut rows = vec![String::new()];
        let mut r = 0usize;
        let mut c = 0usize;
        for part in parts {
            if part == "\x1b[1A" {
                r = r.saturating_sub(1);
                c = 0;
            } else if part == "\x1b[2K" {
                while rows.len() <= r {
                    rows.push(String::new());
                }
                rows[r] = String::new();
            } else if part == "\n" {
                r += 1;
                c = 0;
            } else {
                for ch in part.chars() {
                    if c == cols {
                        r += 1;
                        c = 0;
                    }
                    while rows.len() <= r {
                        rows.push(String::new());
                    }
                    let truncated: String = rows[r].chars().take(c).collect();
                    rows[r] = format!("{}{ch}", ljust(&truncated, c));
                    c += 1;
                }
            }
            while rows.len() <= r {
                rows.push(String::new());
            }
        }
        rows.into_iter().filter(|x| !x.is_empty()).collect()
    }

    /// (time, rows) of every redraw of the bars: Python's `TerminalRates._frames`.
    fn frames(writes: &[(f64, String)]) -> Vec<(f64, Vec<String>)> {
        let mut frames: Vec<(f64, Vec<String>, bool)> = Vec::new();
        for (at, s) in writes {
            if s.starts_with("\x1b[2K") && s.ends_with('\n') {
                if frames.is_empty() || frames.last().unwrap().2 {
                    frames.push((*at, Vec::new(), false));
                }
                let last = frames.len() - 1;
                frames[last].1.push(s[4..s.len() - 1].to_string());
            } else if !frames.is_empty() {
                let last = frames.len() - 1;
                frames[last].2 = true;
            }
        }
        frames.into_iter().map(|(at, rows, _)| (at, rows)).collect()
    }

    /// The line sequence of a start with the n-gram table in RAM: the table is a part of the one
    /// total. Python's `test_load_progress.py::_ple_ram_start`.
    fn ple_ram_start(out: Box<dyn Out>, foreign: bool) {
        let bars = Arc::new(LoadBars::new(out, vec![0, 1]));
        set_active(Some(Arc::clone(&bars)));
        bars.set_total(58 * G);
        bars.set_share("cuda0", 0, 40 * G);
        bars.set_share("n-gram table", 0, 18 * G);
        bars.set_into("cuda0");
        for k in 1..=8 {
            bars.set_share("cuda0", 5 * G * k, 40 * G);
            bars.update(WEIGHTS, 5 * G * k, 58 * G);
        }
        bars.set_into("n-gram table");
        for k in 1..=3 {
            bars.set_share("n-gram table", 6 * G * k, 18 * G);
            bars.update(WEIGHTS, (40 + 6 * k) * G, 58 * G);
        }
        if foreign {
            server_line("[server] auto flags: spec 7");
        }
        bars.finish();
        set_active(None);
    }

    /// test_load_progress.py::test_no_live_row_is_left_after_the_loaded_line.
    #[test]
    fn no_live_row_is_left_after_the_loaded_line() {
        let _serial = serial();
        for foreign in [false, true] {
            let (out, sink) = MemOut::new(true); // Tty
            ple_ram_start(Box::new(out), foreign);
            let shown = screen_at(&text(&sink), 200);
            assert_eq!(shown.iter().filter(|x| x.contains("loading")).count(), 0, "{shown:?}");
            let head = if foreign { "[server] auto " } else { "[server] loaded" };
            assert!(shown[0].starts_with(head), "{shown:?}");
            assert!(shown.iter().any(|x| x.starts_with("[server] loaded")), "{shown:?}");
        }
    }

    /// test_load_progress.py::test_off_a_terminal_only_the_result_line_prints.
    #[test]
    fn off_a_terminal_only_the_result_line_prints() {
        let _serial = serial();
        let (out, sink) = MemOut::new(false);
        ple_ram_start(Box::new(out), true);
        let text = text(&sink);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert!(lines[0].starts_with("[server] placed   cuda0 40.0GiB "), "{lines:?}");
        assert!(lines[1].starts_with("[server] placed   n-gram table 18.0GiB "), "{lines:?}");
        assert!(lines[2].starts_with("[server] auto "), "{lines:?}");
        let re = Regex::new(
            r"^\[server\] loaded   58\.0GiB \S+s  cuda0=40\.0GiB n-gram table=18\.0GiB$",
        )
        .unwrap();
        assert!(re.is_match(lines[3]), "{lines:?}");
        assert!(!text.contains('\x1b'), "{lines:?}");
    }

    /// test_load_progress.py::test_the_kv_room_said_before_ready_reaches_the_kv_line.
    #[test]
    fn the_kv_room_said_before_ready_reaches_the_kv_line() {
        let _serial = serial();
        let log = temp_log("narrator_kv_room.log");
        std::fs::write(&log, "basalt load: kv slot cuda0 120712704 1048576\nbasalt load: kv slot cuda0 0 1048576\n").unwrap();
        let done = ThreadEvent::new();
        done.set(); // the whole log is already there
        let (out, sink) = MemOut::new(false);
        Narrator::new(&log, 0)
            .out(Box::new(out))
            .kv_rooms(vec![("cuda0".to_string(), 11282677760, 936960)])
            .run(&*done);
        assert_eq!(
            text(&sink).lines().collect::<Vec<_>>(),
            vec!["[server] kv       0.1/10.6GiB cuda0 elastic slots=2 ceiling=936960"]
        );
        let (plain, plain_sink) = MemOut::new(false);
        Narrator::new(&log, 0).out(Box::new(plain)).run(&*done);
        assert_eq!(
            text(&plain_sink).lines().collect::<Vec<_>>(),
            vec!["[server] kv       0.1GiB cuda0 slots=2x1048576"]
        );
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_progress.py::test_narrator_shows_warnings_and_the_result. Deviation: the Python
    /// test redirects `sys.stdout` and lets the narrator default to it; here the stream is named
    /// explicitly (the default-stdout path is [`StdoutOut`], which a test cannot capture).
    #[test]
    fn narrator_shows_warnings_and_the_result() {
        let _serial = serial();
        let log = temp_log("narrator_warning.log");
        std::fs::write(
            &log,
            "basalt load: total 200\nbasalt warning: model 1.0 GiB, free VRAM + RAM 0.5 GiB: slow\nbasalt load: weights 0 200\nbasalt generate: expert arena: resident, 31.64 GiB\nbasalt load: weights 100 200\nbasalt load: weights 200 200\nbasalt generate: session is up (engine 1)\n",
        )
        .unwrap();
        let done = ThreadEvent::new();
        let (out, sink) = MemOut::new(false);
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).run(&*d)
        });
        std::thread::sleep(Duration::from_millis(600));
        done.set();
        handle.join().unwrap();
        let cap = text(&sink);
        let lines: Vec<&str> = cap.lines().collect();
        assert_eq!(
            lines[0],
            "[server] warning: model 1.0 GiB, free VRAM + RAM 0.5 GiB: slow"
        );
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[1].starts_with("[server] loaded   0.0GiB "), "{lines:?}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_progress.py::test_narrator_shows_the_ram_floor_line.
    #[test]
    fn narrator_shows_the_ram_floor_line() {
        let _serial = serial();
        let line = "9.3 GiB (2.0 margin + 7.3 cache), 20.0 GiB experts on SSD, RAM copy <= 12.0 of 30.0 GiB";
        assert_eq!(
            engine_ram_floor(&format!("basalt generate: RAM floor {line}")).as_deref(),
            Some(line)
        );
        assert_eq!(engine_ram_floor("basalt generate: RAM floor "), None);
        assert_eq!(engine_ram_floor("basalt generate: session is up"), None);
        let log = temp_log("narrator_ram_floor.log");
        std::fs::write(&log, format!("basalt generate: RAM floor {line}\nbasalt generate: session is up (engine 1)\n")).unwrap();
        let done = ThreadEvent::new();
        let (out, sink) = MemOut::new(false);
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).run(&*d)
        });
        std::thread::sleep(Duration::from_millis(600));
        done.set();
        handle.join().unwrap();
        let cap = text(&sink);
        let lines: Vec<&str> = cap.lines().collect();
        assert_eq!(lines[0], &format!("[server] ram      floor {line}"), "{lines:?}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_progress.py::test_planning_is_said_before_the_bar.
    #[test]
    fn planning_is_said_before_the_bar() {
        let _serial = serial();
        assert!(load_planning("basalt load: planning"));
        assert!(!load_planning("basalt load: total 4096"));
        let log = temp_log("narrator_planning.log");
        std::fs::write(&log, "basalt load: planning\nbasalt load: total 4096\nbasalt load: weights 0 4096\n").unwrap();
        let done = ThreadEvent::new();
        let (out, sink) = MemOut::new(true); // Tty
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).run(&*d)
        });
        std::thread::sleep(Duration::from_millis(600));
        done.set();
        handle.join().unwrap();
        let text = text(&sink);
        assert!(text.contains("[server] planning weight allocation"), "{text}");
        assert!(
            text.find("planning weight allocation") < text.find("loading model weights"),
            "{text}"
        );
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_progress.py::test_an_engine_without_a_total_counts_bytes.
    #[test]
    fn an_engine_without_a_total_counts_bytes() {
        let _serial = serial();
        let log = temp_log("narrator_no_total.log");
        std::fs::write(&log, "basalt load: weights 0 0\nbasalt load: weights 100 0\n").unwrap();
        let done = ThreadEvent::new();
        let (out, sink) = MemOut::new(true); // Tty
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).run(&*d)
        });
        std::thread::sleep(Duration::from_millis(600));
        done.set();
        handle.join().unwrap();
        let text = text(&sink);
        assert!(text.contains("[server] loading model weights    0.0 GiB"), "{text}");
        assert!(!text.contains("[="), "{text}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::BusyHeartbeat::test_off_a_terminal_moved_rows_rates_and_the_idle_heartbeat_all_print.
    #[test]
    fn off_a_terminal_moved_rows_rates_and_the_idle_heartbeat_all_print() {
        let _serial = serial();
        let total: i64 = 12 * 1024 * 1024 * 1024;
        let log = temp_log("heartbeat_moved.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=16i64 {
            // a stream: 4 s in 16 steps
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / 16));
            std::thread::sleep(Duration::from_millis(250));
        }
        std::thread::sleep(Duration::from_millis(1300)); // silence: the idle heartbeat must still fire
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let rows = weights_rows(&cap);
        let idle: Vec<&str> = cap.lines().filter(|l| l.starts_with("[server] starting")).collect();
        let fin: Vec<&str> = cap.lines().filter(|l| l.starts_with("[server] loaded")).collect();
        assert!(rows.len() >= 3, "{cap}");
        assert!(rows.iter().any(|l| l.contains(" MB/s")), "{cap}");
        assert!(idle.len() >= 1, "{cap}");
        assert_eq!(fin.len(), 1, "{cap}");
        assert!(fin[0].contains(&format!("loaded   {:.1}GiB", total as f64 / G as f64)), "{cap}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::BusyHeartbeat::test_off_a_terminal_stages_print_their_own_totals_and_heartbeats_name_no_stage.
    #[test]
    fn off_a_terminal_stages_print_their_own_totals_and_heartbeats_name_no_stage() {
        let _serial = serial();
        let card: i64 = 3 * G;
        let ram: i64 = 9 * G;
        let total = card + ram;
        let log = temp_log("heartbeat_stages.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(
            &log,
            &format!(
                "basalt load: total {total}\nbasalt load: weights 0 {total}\nbasalt load: share cuda0 0 {card}\nbasalt load: share ram 0 {ram}\nbasalt load: stages cuda0, ram\nbasalt load: into cuda0\n"
            ),
        );
        for i in 1..=12i64 {
            // 3 s in 12 steps; RAM reads land during the card's too
            let c = (card * i / 4).min(card);
            let r = ram * i / 12;
            let stage = if c < card || i == 4 { "cuda0" } else { "ram" };
            if i == 5 {
                append(&log, "basalt load: into ram\n");
            }
            append(&log, &format!("basalt load: weights {} {total}\n", c + r));
            append(
                &log,
                &format!(
                    "basalt load: share {stage} {} {}\n",
                    if stage == "cuda0" { c } else { r },
                    if stage == "cuda0" { card } else { ram }
                ),
            );
            std::thread::sleep(Duration::from_millis(250));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let lines: Vec<&str> = cap.lines().collect();
        let placed: Vec<&str> = lines
            .iter()
            .filter(|l| l.starts_with("[server] placed"))
            .copied()
            .collect();
        // Python's `l.rsplit(" ", 1)[0]`: the placed line's elapsed time is not part of the figure.
        let heads: Vec<&str> = placed
            .iter()
            .map(|l| l.rsplit_once(' ').map_or(*l, |(h, _)| h))
            .collect();
        assert_eq!(
            heads,
            vec!["[server] placed   cuda0 3.0GiB", "[server] placed   ram 9.0GiB"],
            "{cap}"
        );
        let rows = weights_rows(&cap);
        assert!(rows.len() >= 2, "{cap}");
        assert!(!rows.iter().any(|l| l.contains("weights:")), "{cap}"); // a sample of the whole load names no stage
        let fin: Vec<&&str> = lines.iter().filter(|l| l.starts_with("[server] loaded")).collect();
        assert_eq!(fin.len(), 1, "{cap}");
        let re = Regex::new(r"loaded   12\.0GiB \d+\.\ds  cuda0=3\.0GiB ram=9\.0GiB$").unwrap();
        assert!(re.is_match(fin[0]), "{cap}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::BusyHeartbeat::test_on_a_terminal_the_heartbeat_adds_no_rows.
    #[test]
    fn on_a_terminal_the_heartbeat_adds_no_rows() {
        let _serial = serial();
        let total: i64 = 12 * 1024 * 1024 * 1024;
        let log = temp_log("heartbeat_tty.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(true); // Tty
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=8i64 {
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / 8));
            std::thread::sleep(Duration::from_millis(250));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        // the live bars redraw with an erase prefix; a heartbeat row would sit bare on its own line
        let bare: Vec<&str> = cap
            .lines()
            .filter(|l| {
                l.starts_with("[server]")
                    && l.contains(" GiB")
                    && !l.starts_with("\x1b[2K")
                    && !l.starts_with("[server] loaded")
            })
            .collect();
        assert_eq!(bare, Vec::<&str>::new(), "{cap}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::SparseLines::test_off_a_terminal_a_row_read_out_slower_than_STILL_keeps_its_rate.
    #[test]
    fn off_a_terminal_a_row_read_out_slower_than_still_keeps_its_rate() {
        let _serial = serial();
        let gap = 1.3f64;
        let steps = 4i64;
        let total: i64 = 100 * G;
        let log = temp_log("heartbeat_sparse.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=steps {
            // one 1%-line per gap, the last completes the row
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / steps));
            std::thread::sleep(Duration::from_secs_f64(gap));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let rows = weights_rows(&cap);
        assert!(rows.len() > 1, "{cap}"); // the load printed rows while it moved
        let want = total as f64 / steps as f64 / 1e6 / gap; // the rate its lines actually carry
        let have_re = Regex::new(r"(\d+\.\d)/").unwrap();
        let rate_re = Regex::new(r"(\d+) MB/s").unwrap();
        for l in &rows {
            let have: f64 = have_re.captures(l).unwrap()[1].parse().unwrap();
            if have < 2.0 * (total as f64 / steps as f64) / G as f64 - 0.05 {
                continue; // before the first line interval no honest rate exists
            }
            let m = rate_re.captures(l);
            assert!(m.is_some(), "{l}"); // a moving row is not read as standing still
            let rate: f64 = m.unwrap()[1].parse().unwrap();
            assert!((rate / want - 1.0).abs() < 0.35, "{l} vs {want}");
        }
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::BurstyLines::test_off_a_terminal_a_clustered_start_leaves_the_moving_rows_their_rate.
    #[test]
    fn off_a_terminal_a_clustered_start_leaves_the_moving_rows_their_rate() {
        let _serial = serial();
        let gap = 2.1f64;
        let burst = 0.02f64;
        let total: i64 = 100 * G;
        let log = temp_log("heartbeat_bursty.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=3i64 {
            // the first percent fills in one cluster of reads
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / 16));
            std::thread::sleep(Duration::from_secs_f64(burst));
        }
        for i in 5..=7i64 {
            // then the size rule reads the row out, interval apart
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / 8));
            std::thread::sleep(Duration::from_secs_f64(gap));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let rows = weights_rows(&cap);
        assert!(rows.len() > 2, "{cap}");
        let want = total as f64 / 8.0 / gap; // the steady rate its interval-spaced lines carry
        let have_re = Regex::new(r"(\d+\.\d)/").unwrap();
        let rate_re = Regex::new(r"(\d+) MB/s").unwrap();
        let moved: Vec<&String> = rows[1..]
            .iter()
            .filter(|l| {
                let have: f64 = have_re.captures(l).unwrap()[1].parse().unwrap();
                have > total as f64 / G as f64 / 16.0
            })
            .collect();
        assert!(moved.len() > 1, "{cap}");
        for l in moved {
            // the cluster must never read as standing still
            let m = rate_re.captures(l);
            assert!(m.is_some(), "{l}");
            let rate: f64 = m.unwrap()[1].parse().unwrap();
            assert!(rate <= 3.0 * want, "{l} vs {want}");
        }
        let _ = std::fs::remove_file(&log);
    }

    /// A clock the test drives: Python's `mock.Mock()` clock in DroughtLockLines.
    #[derive(Default)]
    struct FakeClock {
        now: Mutex<f64>,
    }

    impl Clock for FakeClock {
        fn now(&self) -> f64 {
            *self.now.lock().unwrap_or_else(|e| e.into_inner())
        }
        fn monotonic(&self) -> f64 {
            *self.now.lock().unwrap_or_else(|e| e.into_inner())
        }
    }

    /// The done signal the drought test replaces: its `wait` advances the fake clock 0.125 s and
    /// writes the sample that lands at that time. Python's `done.wait.side_effect = poll`.
    struct PollDone {
        clock: Arc<FakeClock>,
        log: PathBuf,
        total: i64,
        stop_at: f64,
        /// (fake time, bytes): the first reads land tighter than the engine's later steady
        /// spacing, then interval-spaced reads.
        samples: [(f64, i64); 6],
    }

    impl DoneEvent for PollDone {
        fn wait(&self, _timeout: Duration) -> bool {
            let mut now = self.clock.now.lock().unwrap_or_else(|e| e.into_inner());
            *now += 0.125;
            let now = *now;
            if now > self.stop_at {
                return true;
            }
            if let Some(&(_, bytes)) = self.samples.iter().find(|(at, _)| *at == now) {
                let text = format!("basalt load: weights {bytes} {}\n", self.total);
                let mut file = OpenOptions::new().append(true).open(&self.log).unwrap();
                file.write_all(text.as_bytes()).unwrap();
            }
            false
        }
    }

    /// test_load_heartbeat_bars.py::DroughtLockLines::test_off_a_terminal_gaps_past_twice_the_cadence_still_rate.
    #[test]
    fn off_a_terminal_gaps_past_twice_the_cadence_still_rate() {
        let _serial = serial();
        let total: i64 = 100 * G;
        let gap = 1.5f64;
        let log = temp_log("heartbeat_drought.log");
        std::fs::write(&log, format!("basalt load: total {total}\n")).unwrap();
        let clock = Arc::new(FakeClock::default());
        let done = PollDone {
            clock: Arc::clone(&clock),
            log: log.clone(),
            total,
            stop_at: 6.25,
            samples: [
                (0.125, total / 20),
                (0.75, total / 10),
                (1.375, total * 3 / 8),
                (2.875, total * 4 / 8),
                (4.375, total * 5 / 8),
                (5.875, total * 6 / 8),
            ],
        };
        let (out, sink) = MemOut::new(false);
        Narrator::new(&log, 0)
            .heartbeat(0.375)
            .out(Box::new(out))
            .clock(clock)
            .run(&done);
        let cap = text(&sink);
        let rows = weights_rows(&cap);
        let want = total as f64 / 8.0 / 1e6 / gap;
        for amount in [62.5f64, 75.0] {
            let row: Vec<&String> = rows
                .iter()
                .filter(|line| line.contains(&format!("{amount:.1}/100.0 GiB")))
                .collect();
            assert_eq!(row.len(), 1, "{cap}");
            let tail = row[0]
                .rsplit_once("  ")
                .map_or(row[0].as_str(), |(_, t)| t);
            assert_eq!(tail, &format!("{:.0} MB/s", want), "{}", row[0]);
        }
        let _ = std::fs::remove_file(&log);
    }

    /// A terminal of `cols` columns that keeps when each write came: Python's `Terminal`.
    struct TermOut {
        sink: Arc<Mutex<String>>,
        writes: Arc<Mutex<Vec<(f64, String)>>>,
        cols: usize,
    }

    impl Out for TermOut {
        fn isatty(&self) -> bool {
            true
        }
        fn write(&mut self, text: &str) {
            self.writes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((SystemClock.monotonic(), text.to_string()));
            self.sink.lock().unwrap_or_else(|e| e.into_inner()).push_str(text);
        }
        fn flush(&mut self) {}
        fn columns(&self) -> Option<usize> {
            Some(self.cols)
        }
    }

    /// A start streamed on a terminal; returns the sink, the timestamped writes and the first and
    /// last write times of the stream. Python's `TerminalRates._run`.
    fn terminal_start(cols: usize) -> (Arc<Mutex<String>>, Arc<Mutex<Vec<(f64, String)>>>, f64, f64) {
        let size: i64 = 8 * G;
        let steps = 20i64;
        let log = temp_log(&format!("heartbeat_terminal_{cols}.log"));
        std::fs::write(&log, "").unwrap();
        let sink = Arc::new(Mutex::new(String::new()));
        let writes = Arc::new(Mutex::new(Vec::<(f64, String)>::new()));
        let out = TermOut {
            sink: Arc::clone(&sink),
            writes: Arc::clone(&writes),
            cols,
        };
        let done = ThreadEvent::new();
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).gpus(vec![0, 1]).run(&*d)
        });
        append(&log, &format!("basalt load: total {size}\n"));
        let first = SystemClock.monotonic();
        for i in 0..=steps {
            append(&log, &format!("basalt load: weights {} {size}\n", size * i / steps));
            if i < steps {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        let last = SystemClock.monotonic();
        std::thread::sleep(Duration::from_millis(300));
        done.set();
        handle.join().unwrap();
        let _ = std::fs::remove_file(&log);
        (sink, writes, first, last)
    }

    /// test_load_heartbeat_bars.py::TerminalRates::test_every_redraw_keeps_a_right_rate_on_the_moving_and_the_finished_row.
    #[test]
    fn every_redraw_keeps_a_right_rate_on_the_moving_and_the_finished_row() {
        let _serial = serial();
        let (_sink, writes, first, last) = terminal_start(200);
        let frames = frames(&writes.lock().unwrap_or_else(|e| e.into_inner()));
        assert!(!frames.is_empty());
        for (_at, rows) in &frames {
            for row in rows {
                assert!(!row.contains(" 0 MB/s"), "{row}"); // a finished row is not read as 0
            }
        }
        let moving: Vec<&Vec<String>> = frames
            .iter()
            .filter(|(at, _)| first + 1.0 <= *at && *at <= last)
            .map(|(_, rows)| rows)
            .collect();
        assert!(moving.len() > 5);
        for rows in moving {
            // no blinking rate
            let weights: Vec<&String> = rows
                .iter()
                .filter(|r| r.contains("model weights"))
                .collect();
            assert_eq!(weights.len(), 1, "{rows:?}");
            assert!(weights[0].contains(" MB/s"), "{rows:?}");
        }
        let last_rows = &frames.last().unwrap().1;
        let weights: Vec<&String> = last_rows
            .iter()
            .filter(|r| r.contains("model weights"))
            .collect();
        assert_eq!(weights.len(), 1, "{last_rows:?}");
        let rate_re = Regex::new(r"(\d+) MB/s$").unwrap();
        let m = rate_re.captures(weights[0]);
        assert!(m.is_some(), "{}", weights[0]);
        let rate: f64 = m.unwrap()[1].parse().unwrap();
        let size = 8f64 * G as f64;
        let want = size / 1e6 / (20.0 * 0.1);
        assert!((rate / want - 1.0).abs() < 0.35, "{} vs {want}", weights[0]);
    }

    /// test_load_heartbeat_bars.py::TerminalRates::test_on_a_narrow_terminal_the_bar_does_not_wrap_or_pile_up.
    #[test]
    fn on_a_narrow_terminal_the_bar_does_not_wrap_or_pile_up() {
        let _serial = serial();
        let (sink, _writes, _, _) = terminal_start(60);
        let raw = text(&sink);
        // Python's re.search(r"(?:\x1b\[1A\x1b\[2K)*\[server\] loaded", raw).start(): the screen
        // before the result line, the result line's erase prefix walked back over it.
        let marker = raw.find("[server] loaded").expect("no result line");
        let mut end = marker;
        while end >= 8 && &raw[end - 8..end] == "\x1b[1A\x1b[2K" {
            end -= 8;
        }
        let bars = screen_at(&raw[..end], 60);
        assert_eq!(bars.len(), 1, "{}", bars.join("\n"));
        assert!(bars.iter().all(|r| r.chars().count() < 60), "{bars:?}");
        assert!(bars[0].contains("model weights"), "{bars:?}");
    }

    /// test_load_heartbeat_bars.py::TotalMovesMidLoad::test_off_a_terminal_a_raised_total_keeps_the_rate.
    #[test]
    fn off_a_terminal_a_raised_total_keeps_the_rate() {
        let _serial = serial();
        let total: i64 = 12 * G;
        let more: i64 = 14 * G;
        let log = temp_log("heartbeat_raised_total.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=6i64 {
            append(&log, &format!("basalt load: weights {} {total}\n", G * i));
            std::thread::sleep(Duration::from_millis(300));
        }
        append(&log, &format!("basalt load: total {more}\n"));
        for i in 7..=14i64 {
            append(&log, &format!("basalt load: weights {} {more}\n", G * i));
            std::thread::sleep(Duration::from_millis(300));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let past: Vec<String> = weights_rows(&cap)
            .into_iter()
            .filter(|l| l.contains("/14.0 GiB"))
            .collect();
        assert!(!past.is_empty(), "{cap}");
        let rate_re = Regex::new(r"(\d+) MB/s").unwrap();
        for l in &past {
            assert!(rate_re.is_match(l), "{l} vs {cap}");
        }
        let _ = std::fs::remove_file(&log);
    }
}
