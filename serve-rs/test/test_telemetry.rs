use super::*;

/// test_metrics.py's `FakeGpu`, trimmed to what `machine_cards` reads: a card that is ok or not,
/// with a vendor-prefixed name and a memory total.
struct FakeGpu {
    index: u32,
    ok: bool,
    name: String,
    mem_total: Option<u64>,
}
impl GpuReader for FakeGpu {
    fn ok(&self) -> bool {
        self.ok
    }
    fn name(&self) -> Option<String> {
        Some(self.name.clone())
    }
    fn read(&self) -> GpuReadings {
        GpuReadings {
            mem_total: self.mem_total,
            ..Default::default()
        }
    }
    fn driver_version(&self) -> Option<String> {
        Some("610.57.04".to_string())
    }
    fn cuda_version(&self) -> Option<String> {
        Some("13.3".to_string())
    }
    fn bus_id(&self) -> Option<String> {
        None
    }
}

/// test_config_edit.py::test_the_cards_of_this_machine's `Card`: ok unless index 2, named
/// "NVIDIA GeForce RTX {i}", 32 GiB minus five bytes.
fn fake_card(i: u32) -> Box<dyn GpuReader> {
    Box::new(FakeGpu {
        index: i,
        ok: i != 2,
        name: format!("NVIDIA GeForce RTX {i}"),
        mem_total: Some(32 * (1u64 << 30) - 5),
    })
}

#[test]
fn r2_rounds_to_two_places() {
    assert_eq!(r2(12.3456), 12.35);
    assert_eq!(r2(1.234), 1.23);
    assert_eq!(r2(0.0), 0.0);
    assert_eq!(r2(5.0), 5.0);
    assert_eq!(r2(-1.235).abs(), 1.24); // halves away from zero, documented deviation
}

#[test]
fn the_cpu_name_is_the_model_name_line() {
    // test_metrics.py::test_proc_fallbacks_close_file_handles feeds "model name\t: Test CPU"
    assert_eq!(cpu_name_in("model name\t: Test CPU\n"), Some("Test CPU".to_string()));
    assert_eq!(cpu_name_in("processor\t: 0\nvendor_id\t: GenuineIntel\n"), None);
}

#[test]
fn the_proc_stat_parser_reads_idle_and_total_jiffies() {
    // "cpu  10 20 30 40 50 0 0 0": idle+iowait = fields[3]+fields[4] = 40+50 = 90, total = 150
    assert_eq!(times_in("cpu  10 20 30 40 50 0 0 0\n"), Some((90, 150)));
    assert_eq!(times_in("garbage\n"), None); // fewer than five numeric fields
    assert_eq!(times_in(""), None);
}

#[test]
fn the_cpu_formula_is_the_idle_share_clamped() {
    // 5 of 10 ticks idle -> 50% busy
    assert_eq!(cpu_between((90, 150), (95, 160)), Some(50.0));
    // no ticks passed between the readings -> unknown
    assert_eq!(cpu_between((90, 150), (90, 150)), None);
}

#[test]
fn the_meminfo_parser_reports_used_and_total() {
    // test_metrics.py feeds "MemTotal: 1000 kB\nMemAvailable: 400 kB"
    assert_eq!(
        ram_in("MemTotal: 1000 kB\nMemAvailable: 400 kB\n"),
        (Some(600 * 1024), Some(1000 * 1024))
    );
    // a missing MemAvailable makes the whole answer unknown
    assert_eq!(ram_in("MemTotal: 1000 kB\n"), (None, None));
}

#[test]
fn the_environment_numbers_are_the_cards_to_read() {
    assert_eq!(visible_numbers(Some("3,0"), 0), Some(vec![3, 0]));
    assert_eq!(visible_numbers(Some("0,1"), 0), Some(vec![0, 1]));
    // unset -> ask NVML how many there are
    assert_eq!(visible_numbers(None, 4), Some(vec![0, 1, 2, 3]));
    // empty, or named by UUID -> not known
    assert_eq!(visible_numbers(Some(""), 4), None);
    assert_eq!(visible_numbers(Some("GPU-1234"), 4), None);
}

/// test_config_edit.py::test_the_cards_of_this_machine: the vendor prefixes come off, the
/// unreadable card is skipped, and the index is the position in the list.
#[test]
fn machine_cards_trim_the_names_and_skip_unreadable() {
    let cards = machine_cards_in(&[0, 1, 2, 3], fake_card);
    let gib32 = 32u64;
    assert_eq!(
        cards,
        vec![
            CardInfo { index: 0, name: "RTX 0".into(), gib: Some(gib32) },
            CardInfo { index: 1, name: "RTX 1".into(), gib: Some(gib32) },
            CardInfo { index: 3, name: "RTX 3".into(), gib: Some(gib32) },
        ]
    );
}

/// The numbers count within the list: "3,0" reads card 3 at position 0 and card 0 at position 1.
#[test]
fn machine_cards_numbers_count_within_the_list() {
    let cards = machine_cards_in(&[3, 0], fake_card);
    assert_eq!(
        cards,
        vec![
            CardInfo { index: 0, name: "RTX 3".into(), gib: Some(32) },
            CardInfo { index: 1, name: "RTX 0".into(), gib: Some(32) },
        ]
    );
}

// ---- live /proc (this is a Linux host); they pass trivially without one ----

#[test]
fn the_proc_reader_reports_this_machine() {
    let mut fb = CpuRamFallback::new();
    if let (Some(used), Some(total)) = fb.ram() {
        assert!(total > 0, "RAM total must be positive, got {total}");
        assert!(used <= total, "RAM used {used} must not exceed total {total}");
    }
    let _ = fb.cpu(); // first call after priming; None when no tick elapsed, which is fine
}

// ---- the sampler (test_metrics.py::PerGpu + the disk test) ----

/// test_metrics.py's sampler `FakeGpu`: a card that is ok or not, and whose `read()` either
/// returns fixed per-index figures or fails. The failure is `GpuReadings::default()` here,
/// because Rust's `read()` returns readings rather than raising — every figure `None`, which is
/// exactly what Python's per-card `except` appends.
struct FakeCard {
    index: u32,
    ok: bool,
    fail: bool,
}
impl GpuReader for FakeCard {
    fn ok(&self) -> bool {
        self.ok
    }
    fn name(&self) -> Option<String> {
        Some(format!("Card {}", self.index))
    }
    fn read(&self) -> GpuReadings {
        if self.fail {
            return GpuReadings::default();
        }
        let i = self.index as f64;
        GpuReadings {
            util: Some(10 + self.index),
            mem_used: Some((100 * (self.index + 1)) as u64),
            mem_total: Some(1000),
            temp: Some(40 + self.index),
            power: Some(50.5 + i),
            power_limit: Some(400.0 + 200.0 * i),
            pcie_gen: Some(5),
            pcie_gen_max: Some(5),
            pcie_width: Some(16),
            pcie_rx_mb: Some(1.5),
            pcie_tx_mb: Some(0.5),
            ..Default::default()
        }
    }
    fn driver_version(&self) -> Option<String> {
        Some("610.57.04".to_string())
    }
    fn cuda_version(&self) -> Option<String> {
        Some("13.3".to_string())
    }
    fn bus_id(&self) -> Option<String> {
        None
    }
}

fn card(i: u32) -> Box<dyn GpuReader> {
    Box::new(FakeCard { index: i, ok: true, fail: false })
}

/// A sampler whose thread ends with the test — Python's `self.addCleanup(tel.stop)`.
struct Sampled(Telemetry);
impl Drop for Sampled {
    fn drop(&mut self) {
        self.0.stop();
        self.0.join();
    }
}

fn key_set(value: &Value) -> BTreeSet<String> {
    value.as_object().unwrap().keys().cloned().collect()
}

#[test]
fn stop_ends_the_sampling_thread() {
    let tel = Sampled(Telemetry::build(Some(vec![0]), None, None, card));
    assert!(!tel.0.stopped());
    tel.0.stop();
    tel.0.join();
    assert!(tel.0.stopped());
    assert!(tel.0.snapshot().get("now").is_some());
}

#[test]
fn one_entry_per_card_with_its_own_figures() {
    let tel = Sampled(Telemetry::build(Some(vec![0, 1]), None, None, card));
    let s = tel.0.sample();
    let gpus = s["gpus"].as_array().unwrap();
    let idx: Vec<u64> = gpus.iter().map(|g| g["index"].as_u64().unwrap()).collect();
    assert_eq!(idx, vec![0, 1]);
    for g in gpus {
        let mut expected: BTreeSet<String> = BTreeSet::new();
        expected.insert("index".to_string());
        expected.extend(GPU_KEYS.iter().map(|k| k.to_string()));
        assert_eq!(key_set(g), expected);
    }
    // not summed: each card carries its own power limit
    assert_eq!(gpus[0]["power_limit"].as_f64(), Some(400.0));
    assert_eq!(gpus[1]["power_limit"].as_f64(), Some(600.0));
    assert_eq!(gpus[0]["mem_used"].as_u64(), Some(100));
    assert_eq!(gpus[1]["mem_used"].as_u64(), Some(200));
    assert!(s.get("gpu_power").is_none());
    assert!(gpus[0].get("unlisted").is_none());
}

#[test]
fn a_single_card_is_still_a_list() {
    let tel = Sampled(Telemetry::build(Some(vec![0]), None, None, card));
    let s = tel.0.sample();
    let gpus = s["gpus"].as_array().unwrap();
    assert_eq!(gpus.len(), 1);
    assert_eq!(gpus[0]["index"].as_u64(), Some(0));
}

#[test]
fn static_and_snapshot() {
    let tel = Sampled(Telemetry::build(Some(vec![0, 1]), None, None, card));
    let snap = tel.0.snapshot();
    let sg = snap["static"]["gpus"].as_array().unwrap();
    assert_eq!(sg.len(), 2);
    assert_eq!((sg[0]["index"].as_u64(), sg[0]["name"].as_str(), sg[0]["bus"].is_null()), (Some(0), Some("Card 0"), true));
    assert_eq!((sg[1]["index"].as_u64(), sg[1]["name"].as_str(), sg[1]["bus"].is_null()), (Some(1), Some("Card 1"), true));
    assert_eq!(
        (snap["static"]["driver"].as_str(), snap["static"]["cuda"].as_str()),
        (Some("610.57.04"), Some("13.3"))
    );
    assert_eq!(
        key_set(&snap["static"]),
        ["gpus", "cpu_name", "cores", "threads", "driver", "cuda"].map(String::from).into()
    );
    assert_eq!(
        key_set(&snap["history"]),
        ["tok_s", "prefill_tok_s_mean", "slot_tok_s", "gpus"].map(String::from).into()
    );
    assert_eq!(
        key_set(&snap["now"]),
        ["gpus", "cpu", "cpu_cores", "ram_used", "ram_total", "ram_cached", "disk_read_mb", "disk_hist"]
            .map(String::from)
            .into()
    );
}

#[test]
fn history_keeps_the_speeds_slots_and_cards() {
    let extra: ExtraFn = Arc::new(|| {
        let mut m = Map::new();
        m.insert("tok_s".into(), serde_json::json!(12.3456));
        m.insert("prefill_tok_s_mean".into(), Value::Null);
        m.insert("tok_s_mean".into(), serde_json::json!(9));
        m.insert("slot_tok_s".into(), serde_json::json!([1.234, 0.0]));
        m
    });
    let tel = Sampled(Telemetry::build(Some(vec![0, 1]), Some(extra), None, card));
    for _ in 0..70 {
        let s = tel.0.sample();
        tel.0.record(s);
    }
    let snap = tel.0.snapshot();
    assert_eq!(
        key_set(&snap["history"]),
        ["tok_s", "prefill_tok_s_mean", "slot_tok_s", "gpus"].map(String::from).into()
    );
    let tok = snap["history"]["tok_s"].as_array().unwrap();
    assert_eq!(tok.len(), HISTORY);
    assert_eq!(tok.last().unwrap().as_f64(), Some(12.35));
    // one series per slot
    let slot = snap["history"]["slot_tok_s"].as_array().unwrap();
    assert_eq!(slot.len(), 2);
    assert!(slot[0].as_array().unwrap().iter().all(|v| v.as_f64() == Some(1.23)));
    assert!(slot[1].as_array().unwrap().iter().all(|v| v.as_f64() == Some(0.0)));
    let gpus_hist = snap["history"]["gpus"].as_array().unwrap();
    let gidx: Vec<u64> = gpus_hist.iter().map(|g| g["index"].as_u64().unwrap()).collect();
    assert_eq!(gidx, vec![0, 1]);
    let g1 = &gpus_hist[1];
    let mut expected: BTreeSet<String> = BTreeSet::new();
    expected.insert("index".to_string());
    expected.extend(GPU_SERIES.iter().map(|k| k.to_string()));
    assert_eq!(key_set(g1), expected);
    let util = g1["util"].as_array().unwrap();
    assert_eq!(util.len(), HISTORY);
    assert_eq!(util.last().unwrap().as_u64(), Some(11));
    assert_eq!(g1["power"].as_array().unwrap().last().unwrap().as_f64(), Some(51.5));
    assert_eq!(g1["temp"].as_array().unwrap().last().unwrap().as_u64(), Some(41));
    assert!(snap["now"].get("slot_tok_s").is_none());
}

#[test]
fn slot_series_starts_when_the_slot_appears() {
    let tel = Sampled(Telemetry::build(Some(vec![0]), None, None, card));
    for rates in [vec![5.0], vec![5.0], vec![6.0, 2.0]] {
        let mut s = Map::new();
        s.insert("gpus".into(), Value::Array(vec![]));
        s.insert(
            "slot_tok_s".into(),
            Value::Array(
                rates
                    .into_iter()
                    .map(|r| serde_json::Number::from_f64(r).map(Value::Number).unwrap())
                    .collect(),
            ),
        );
        tel.0.record(Value::Object(s));
    }
    let slot = tel.0.snapshot()["history"]["slot_tok_s"].as_array().unwrap().clone();
    assert_eq!(slot.len(), 2);
    let s0: Vec<Option<f64>> = slot[0].as_array().unwrap().iter().map(|v| v.as_f64()).collect();
    let s1: Vec<Value> = slot[1].as_array().unwrap().clone();
    assert_eq!(s0, vec![Some(5.0), Some(5.0), Some(6.0)]);
    assert_eq!(
        (s1[0].is_null(), s1[1].is_null(), s1[2].as_f64()),
        (true, true, Some(2.0))
    );
}

#[test]
fn what_cannot_be_read_is_none_and_nothing_raises() {
    let tel = Sampled(Telemetry::build(
        Some(vec![0, 1, 2]),
        None,
        None,
        |i| Box::new(FakeCard { index: i, ok: i != 1, fail: i == 2 }),
    ));
    let s = tel.0.sample();
    let idx: Vec<u64> = s["gpus"].as_array().unwrap().iter().map(|g| g["index"].as_u64().unwrap()).collect();
    assert_eq!(idx, vec![0, 2]); // card 1 cannot be read
    for g in s["gpus"].as_array().unwrap()[1..].iter() {
        for k in GPU_KEYS {
            assert!(g[k].is_null(), "{k} must be None for the card that failed to read");
        }
    }
    let none = Sampled(Telemetry::build(
        Some(vec![0]),
        None,
        None,
        |i| Box::new(FakeCard { index: i, ok: false, fail: false }),
    ));
    assert_eq!(none.0.sample()["gpus"].as_array().unwrap().len(), 0);
    assert_eq!(none.0.snapshot()["static"]["gpus"].as_array().unwrap().len(), 0);
    assert!(none.0.snapshot()["static"]["driver"].is_null());
}

#[test]
fn disk_rate_uses_monotonic_clock_and_clamps_counter_wrap() {
    // test_metrics.py::test_disk_uses_monotonic_clock_and_clamps_counter_wrap
    let (prev, rate) = disk_rate(None, 100.0, 10 << 20);
    assert!(rate.is_none());
    assert_eq!(prev, Some((100.0, 10 << 20)));
    let (prev, rate) = disk_rate(prev, 102.0, 14 << 20);
    assert_eq!(rate, Some(2.0));
    let (_prev, rate) = disk_rate(prev, 104.0, 2 << 20);
    assert_eq!(rate, Some(0.0)); // the counter wrapped: clamped, not negative
}

// ---- the sampler's pure helpers ----

#[test]
fn r2_value_rounds_floats_and_keeps_integers_and_null() {
    assert_eq!(r2_value(&serde_json::json!(12.3456)).as_f64(), Some(12.35));
    assert_eq!(r2_value(&serde_json::json!(11)).as_u64(), Some(11)); // an int stays an int
    assert!(r2_value(&Value::Null).is_null());
    assert_eq!(r2_value(&serde_json::json!(0.0)).as_f64(), Some(0.0));
}

#[test]
fn push_hist_truncates_at_history() {
    let mut dq: VecDeque<Value> = VecDeque::new();
    for i in 1..=65 {
        push_hist(&mut dq, Value::from(i as u64));
    }
    assert_eq!(dq.len(), HISTORY);
    assert_eq!(dq.front().unwrap().as_u64(), Some(6)); // the oldest five dropped
    assert_eq!(dq.back().unwrap().as_u64(), Some(65));
}

#[test]
fn physical_cores_count_unique_socket_core_pairs() {
    let mut text = String::new();
    for socket in 0..2 {
        for core in 0..4 {
            text.push_str(&format!(
                "processor\t: {}\nphysical id\t: {}\ncore id\t: {}\n",
                socket * 4 + core,
                socket,
                core
            ));
        }
    }
    assert_eq!(physical_cores_in(&text), Some(8));
    assert_eq!(physical_cores_in("model name\t: Test CPU\n"), None);
}

#[test]
fn ram_cached_reads_the_meminfo_cached_line() {
    assert_eq!(ram_cached_in("Cached:\t12345 kB\n"), Some(12345 * 1024));
    assert_eq!(ram_cached_in("MemTotal:  16384 kB\n"), None);
}

#[test]
fn diskstats_counts_whole_disks_not_partitions_or_virtual() {
    // sda (whole) + sda1 (partition) + nvme0n1 (whole) + nvme0n1p1 (partition) + loop0 (virtual);
    // only the whole disks' sectors-read (field 6) count.
    let text = "\
   8       0 sda 1 0 100 0 0 0 0 0 0 0 0
   8       1 sda1 1 0 200 0 0 0 0 0 0 0 0
 259       0 nvme0n1 1 0 300 0 0 0 0 0 0 0 0
 259       1 nvme0n1p1 1 0 400 0 0 0 0 0 0 0 0
   7       0 loop0 1 0 500 0 0 0 0 0 0 0 0
";
    assert_eq!(diskstats_read_bytes_in(text), Some((100 + 300) * 512));
    assert_eq!(diskstats_read_bytes_in("   7 0 loop0 0 0 0 0 0 0 0 0 0 0 0\n"), None);
}
