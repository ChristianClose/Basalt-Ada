use super::*;
use std::sync::Arc;

/// The XGAP line the Python tests use (test_console_lines.py's `XGAP`).
const XGAP: &str = "XGAP v=1 enabled=1 bar_ms=50 now_ms=5000 start_ms=1000 counts=window_gpu:3,cpu_offload:0,kv:7,emit:1,idle:2,command:0,other:0 gap_max_ms=12.5 decode_busy_s=3.250 decode_tokens=812 last=2:4900:60.0:window_gpu:decode_window;0:4000:51.5:emit:batch_window slots=0:12.5,2:9.0";

fn close(a: f64, b: f64, places: u32) -> bool {
    (a - b).abs() < 10f64.powi(-(places as i32)) / 2.0
}

// ---- test_parse (Lines.test_parse) ----

#[test]
fn parse_reads_the_slot_and_map_lines() {
    assert_eq!(
        parse_xslot("XSLOT 2 10 25 80 100 20 3 9/10,5/9,1/4").unwrap(),
        (
            2,
            SlotRun {
                counts: Counts {
                    windows: 10,
                    tokens: 25,
                    hits: 80,
                    lookups: 100,
                    offloaded: 20,
                    files: 3,
                },
                accept: vec![(9, 10), (5, 9), (1, 4)],
            }
        )
    );
    assert_eq!(parse_xslot("XSLOT 0 3 3 0 0 0 0 -").unwrap().1.accept, vec![]);
    assert!(parse_xslot("XSLOT 0 x").is_none());
    assert_eq!(
        parse_xmap("XMAP experts 20480 0123 4,0,1,2").unwrap(),
        ("experts", 20480, vec![0, 1, 2, 3], vec![4, 0, 1, 2])
    );
    assert!(parse_xmap("XMAP experts 20480 012 4,0").is_none(), "home/routed length mismatch");
    assert_eq!(
        parse_xmap("XMAP weights 900 0012 0,0,0,0").unwrap(),
        ("weights", 900, vec![0, 0, 1, 2], vec![0, 0, 0, 0])
    );
    assert!(parse_xmap("XMAP 20480 0123 4,0,1,2").is_none(), "no kind");
}

// ---- Lines.test_a_slots_acceptance_split_and_rates ----

#[test]
fn a_slots_acceptance_split_and_rates() {
    let c = ConsoleLines::new();
    assert!(!c.feed("T 5", 1000.0), "not one of the families");
    assert_eq!(
        c.slot(0, None, 1000.0),
        json!({"accept_pos": null, "accept_hist": null, "hit": null})
    );
    c.feed("XSLOT 0 10 30 60 90 10 0 8/10,4/8", 1000.0);
    c.feed("XSLOT 0 20 60 120 180 20 0 16/20,8/16", 1001.0);
    let v = c.slot(0, None, 1001.0);
    assert_eq!(v["accept_pos"], json!([0.8, 0.5]));
    assert_eq!(
        v["hit"],
        json!({"vram": 0.6, "peer": 0.1, "cpu": 0.3, "lookups_s": 100, "peer_s": 10, "ram_s": 30})
    );
    assert_eq!(v["accept_hist"].as_array().unwrap().last().unwrap(), &json!(3.0), "30 tokens over 10 windows this second");
    assert_eq!(v["accept_hist"].as_array().unwrap().len(), HISTORY);
    // its windows stopped: no rate
    let v = c.slot(0, None, 1006.0);
    assert_eq!(v["hit"]["lookups_s"], json!(0));
    assert_eq!(v["hit"]["ram_s"], json!(0));
    assert_eq!(v["hit"]["vram"], json!(0.6), "the request's split stays");
}

// ---- Lines.test_a_new_request_counts_from_zero ----

#[test]
fn a_new_request_counts_from_zero() {
    let c = ConsoleLines::new();
    c.feed("XSLOT 1 50 100 10 10 0 0 -", 1000.0);
    c.feed("XSLOT 1 0 0 0 0 0 0 -", 1001.0); // the next request's start
    c.feed("XSLOT 1 4 12 0 0 0 0 8/8", 1002.0);
    let v = c.slot(1, None, 1002.0);
    assert_eq!(v["accept_hist"].as_array().unwrap().last().unwrap(), &json!(3.0));
    assert_eq!(v["accept_pos"], json!([1.0]));
    assert!(v["hit"].is_null(), "no lookups: a dense model");
}

// ---- Lines.test_a_request_in_several_engine_runs_adds_them_up ----

#[test]
fn a_request_in_several_engine_runs_adds_them_up() {
    let c = ConsoleLines::new();
    c.feed("XSLOT 0 9 9 9 10 0 0 4/8", 1000.0); // the previous request
    let started = 1010.0;
    c.feed("XSLOT 0 0 0 0 0 0 0 -", 1010.1);
    c.feed("XSLOT 0 10 30 60 90 10 0 8/10,4/8", 1010.1); // its first run
    c.feed("XSLOT 0 0 0 0 0 0 0 -", 1010.6); // the next pass, a run of its own
    c.feed("XSLOT 0 5 10 30 40 0 0 2/4", 1010.6);
    let v = c.slot(0, Some(started), 1010.6);
    assert_eq!(v["accept_pos"], json!([py_round(10.0 / 14.0, 3), 0.5]));
    assert_eq!(v["hit"]["vram"], json!(py_round(90.0 / 140.0, 3)));
    assert_eq!(v["hit"]["cpu"], json!(py_round(40.0 / 140.0, 3)));
    assert_eq!(v["drafts_accepted"], json!(14), "every run's drafts");
    assert_eq!(v["drafts_offered"], json!(22));
    assert_eq!(c.slot(0, None, 1010.6)["accept_pos"], json!([0.5]), "no start given: the last run");
    // still reading: no run of its own since `clk.t - 1`
    assert_eq!(
        c.slot(0, Some(1015.6 - 1.0), 1015.6),
        json!({"accept_pos": null, "accept_hist": null, "hit": null})
    );
}

// ---- Lines.test_the_expert_map_fades ----

#[test]
fn the_expert_map_fades() {
    let c = ConsoleLines::new();
    assert!(c.expert_map(1000.0).is_null());
    c.feed("XMAP experts 8 0123 2,0,0,4", 1000.0);
    let m = c.expert_map(1000.0);
    assert_eq!(m["kind"], json!("experts"));
    assert_eq!(m["total"], json!(8));
    assert_eq!(m["tier"], json!([0, 1, 2, 3]));
    assert_eq!(m["routed"], json!([2.0, 0.0, 0.0, 4.0]), "Python's 0 == 0.0; the wire form is a float");
    assert_eq!(m["recent"], json!([2.0, 0.0, 0.0, 4.0]));
    c.feed("XMAP experts 8 0123 1,0,0,0", 1000.5);
    let m = c.expert_map(1000.5);
    assert_eq!(m["routed"], json!([2.0, 0.0, 0.0, 2.67]), "a second over this line and the one before");
    assert!(close(m["recent"][0].as_f64().unwrap(), 2.0 * DECAY.powf(0.5) + 1.0, 2));
    // nothing since: no lookups now, faded
    let m = c.expert_map(1010.5);
    assert_eq!(m["routed"], json!([0, 0, 0, 0]));
    assert!(m["recent"][3].as_f64().unwrap() < 1.0);
}

// ---- Lines.test_expert_map_is_thread_safe_under_concurrent_xmap_feeds ----

#[test]
fn the_expert_map_is_thread_safe_under_concurrent_xmap_feeds() {
    let c = Arc::new(ConsoleLines::new());
    c.feed("XMAP experts 8 0123 1,2,3,4", 1000.0);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let writer = {
        let c = c.clone();
        let stop = stop.clone();
        std::thread::spawn(move || {
            for i in 0..1000 {
                c.feed(&format!("XMAP experts 8 0123 {},1,2,3", i % 5), 1000.0 + i as f64 * 0.001);
            }
            stop.store(true, std::sync::atomic::Ordering::SeqCst);
        })
    };
    let readers: Vec<_> = (0..3)
        .map(|_| {
            let c = c.clone();
            let stop = stop.clone();
            let errors = errors.clone();
            std::thread::spawn(move || {
                while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                    let m = c.expert_map(1000.5);
                    if !m.is_null() && m["total"] != json!(8) {
                        errors.lock().unwrap().push(format!("total {}", m["total"]));
                    }
                }
            })
        })
        .collect();
    writer.join().unwrap();
    for r in readers {
        r.join().unwrap();
    }
    assert!(errors.lock().unwrap().is_empty());
}

// ---- Lines.test_xgap_parsing ----

#[test]
fn xgap_parsing() {
    let h = parse_xgap(XGAP).unwrap();
    assert_eq!((h.v, h.enabled, h.bar_ms, h.now_ms, h.start_ms), (1, true, 50.0, 5000, 1000));
    assert_eq!(
        h.counts,
        [("window_gpu", 3), ("cpu_offload", 0), ("kv", 7), ("emit", 1), ("idle", 2), ("command", 0), ("other", 0)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<IndexMap<_, _>>()
    );
    assert_eq!((h.gap_max_ms, h.decode_busy_s, h.decode_tokens), (12.5, 3.25, 812));
    assert_eq!(
        h.last,
        vec![
            GapLast {
                slot: 2,
                t_ms: 4900,
                gap_ms: 60.0,
                cause: "window_gpu".into(),
                site: "decode_window".into()
            },
            GapLast {
                slot: 0,
                t_ms: 4000,
                gap_ms: 51.5,
                cause: "emit".into(),
                site: "batch_window".into()
            }
        ]
    );
    assert_eq!(
        h.slots,
        [("0", 12.5), ("2", 9.0)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect::<IndexMap<_, _>>()
    );
    let empty = parse_xgap(
        &XGAP
            .replace(
                "last=2:4900:60.0:window_gpu:decode_window;0:4000:51.5:emit:batch_window",
                "last=-",
            )
            .replace("slots=0:12.5,2:9.0", "slots=-"),
    )
    .unwrap();
    assert_eq!((empty.enabled, empty.last.is_empty(), empty.slots.is_empty()), (true, true, true));
    assert!(parse_xgap("XSLOT 0 1 1 0 0 0 0 -").is_none());
    assert!(parse_xgap(&XGAP.replace("now_ms=5000", "now_ms=5x00")).is_none());
    assert!(parse_xgap(&XGAP.replace("v=1", "v=2")).is_none(), "a later version is not this format");
}

// ---- Lines.test_the_xgap_parser_names_the_counts_and_keeps_sites_whole ----

#[test]
fn the_xgap_parser_names_the_counts_and_keeps_sites_whole() {
    let shuffled = XGAP.replace(
        "counts=window_gpu:3,cpu_offload:0,kv:7,emit:1,idle:2,command:0,other:0",
        "counts=other:0,command:0,idle:2,emit:1,kv:7,cpu_offload:0,window_gpu:3",
    );
    assert_eq!(parse_xgap(&shuffled).unwrap().counts, parse_xgap(XGAP).unwrap().counts);
    assert!(
        parse_xgap(&XGAP.replace("window_gpu:3", "gpu_window:3")).is_none(),
        "a known name gone: missing"
    );
    let future = XGAP.replace("other:0", "other:0,future_cause:3");
    assert_eq!(parse_xgap(&future).unwrap().counts, parse_xgap(XGAP).unwrap().counts, "a newer engine's cause: ignored");
    assert_eq!(parse_xgap(&format!("{} newkey=1", XGAP)).unwrap().now_ms, 5000, "a newer engine's key: ignored");
    assert!(parse_xgap(&XGAP.replace("other:0", "other:0,other:1")).is_none(), "a known name repeated");
    assert_eq!(
        parse_xgap(&XGAP.replace("decode_window", "a:b")).unwrap().last[0].site,
        "a:b"
    );
}

// ---- Lines.test_the_gaps_place_the_engine_clock_on_the_receive_time ----

#[test]
fn the_gaps_place_the_engine_clock_on_the_receive_time() {
    let c = ConsoleLines::new();
    assert!(c.gaps().is_null());
    assert!(c.feed(XGAP, 1000.0));
    assert_eq!(
        c.gaps(),
        json!({
            "v": 1, "enabled": true, "bar_ms": 50.0,
            "counts": {"window_gpu": 3, "cpu_offload": 0, "kv": 7, "emit": 1, "idle": 2, "command": 0, "other": 0},
            "gap_max_ms": 12.5,
            "last": [{"slot": 2, "card": null, "t": 999.9, "gap_ms": 60.0, "cause": "window_gpu", "site": "decode_window"},
                     {"slot": 0, "card": null, "t": 999.0, "gap_ms": 51.5, "cause": "emit", "site": "batch_window"}],
            "slots": {"0": 12.5, "2": 9.0}, "decode_busy_s": 3.25, "decode_tokens": 812, "engine_start": 996.0
        })
    );
}

// ---- Hardware.test_peer_slots_follow_the_card_bus ----

#[test]
fn peer_slots_follow_the_card_bus() {
    let mut info: Map<String, Value> = serde_json::from_value(json!({
        "cards": "0000:01:00.0/2/-/1/0;0000:08:00.0/4/-/2/0",
        "peer_slots": "00000000:08:00.0/4/3/1/0/1/2/3/4/5/0;bad/3;0000:01:00.0/2/x/0/0/0/0/0/0/0/0"
    }))
    .unwrap();
    let (cards, l3) = engine_facts(&mut info);
    let current = json!({"gpus": [{"index": 1}, {"index": 0}]});
    let static_ = json!({"gpus": [{"index": 0, "bus": "0000:01:00.0"}, {"index": 1, "bus": "0000:08:00.0"}]});
    let hw = hardware_view(&current, &static_, &info, &cards, &l3);
    let gpus = hw["gpus"].as_array().unwrap();
    // gpus[0] is index 1 (the peer card), gpus[1] is index 0 (the main card).
    let (peer, main) = (&gpus[0], &gpus[1]);
    assert!(main.get("peer_slots").is_none());
    assert_eq!(
        peer["peer_slots"],
        json!({"allocated": 4, "mapped": 3, "in_flight": 1, "loaned": 0, "unaccounted": 0,
               "skipped_refills": {"no_source_mapping": 1, "source_in_flight": 2, "destination_mapped": 3,
                                   "missing_host_copy": 4, "destination_in_flight": 5}})
    );
}

// ---- Hardware.test_a_kv_floor_shows_in_the_kv_part ----

#[test]
fn a_kv_floor_shows_in_the_kv_part() {
    let mut info: Map<String, Value> =
        serde_json::from_value(json!({"cards": "0000:01:00.0/6348/-/6348/20480;0000:08:00.0/9000/-/28000/0"}))
            .unwrap();
    let (cards, l3) = engine_facts(&mut info);
    let mem0 = (30.8f64 * (1u64 << 30) as f64) as i64;
    let now = json!({"gpus": [{"index": 0, "mem_used": mem0}, {"index": 1, "mem_used": 29i64 << 30}]});
    let static_ = json!({"gpus": [{"index": 0, "bus": "0000:01:00.0"}, {"index": 1, "bus": "0000:08:00.0"}]});
    let hw = hardware_view(&now, &static_, &Map::new(), &cards, &l3);
    let gpus = hw["gpus"].as_array().unwrap();
    let (main, peer) = (&gpus[0], &gpus[1]);
    assert_eq!(main["vram_parts"]["kv"], json!(20i64 << 30));
    assert_eq!(main["vram_parts"]["other"], json!(mem0 - (6348i64 << 20) - (20i64 << 30)));
    assert_eq!(peer["vram_parts"]["kv"], json!(0));
}

// ---- Hardware.test_cards_and_groups ----

#[test]
fn cards_and_groups() {
    let cards = parse_cards("0000:01:00.0/9052/52.1/23869/512;0000:08:00.0/5497/-/14500/0;bad/1/2");
    assert_eq!(cards.len(), 2);
    let c = cards.get("0:1:0.0").unwrap();
    assert_eq!(c.expert_slots, 9052);
    assert_eq!(c.h2d_gbps, Some(52.1));
    assert_eq!(c.experts, 23869i64 << 20);
    assert_eq!(c.kv, Some(512i64 << 20));
    let c = cards.get("0:8:0.0").unwrap();
    assert_eq!(c.h2d_gbps, None);
    assert_eq!(c.kv, Some(0));
    assert_eq!(parse_l3("0-2,8;3-4"), vec![vec![0, 1, 2, 8], vec![3, 4]]);

    let mut info: Map<String, Value> = serde_json::from_value(json!({
        "cards": "0000:01:00.0/9052/52.1/20480/-;0000:08:00.0/5497/-/10240/0",
        "cpu_l3": "0-1;2-3",
        "expert_slots": 388
    }))
    .unwrap();
    let (cards, l3) = engine_facts(&mut info);
    assert_eq!(info, serde_json::from_value::<Map<String, Value>>(json!({"expert_slots": 14549})).unwrap(), "every card's experts, one count");
    let now = json!({
        "gpus": [{"index": 0, "mem_used": 30i64 << 30}, {"index": 1, "mem_used": 12i64 << 30}],
        "cpu_cores": [10.0, 30.0, 50.0, 50.0], "ram_used": 100i64 << 30, "ram_cached": 20i64 << 30
    });
    let static_ = json!({"gpus": [{"index": 0, "bus": "0000:01:00.0"}, {"index": 1, "bus": "00000000:08:00.0"}]});
    let info2: Map<String, Value> =
        serde_json::from_value(json!({"ram_experts_mib": 60i64 << 10})).unwrap();
    let hw = hardware_view(&now, &static_, &info2, &cards, &l3);
    let gpus = hw["gpus"].as_array().unwrap();
    assert_eq!(
        [
            (gpus[0]["expert_slots"].as_i64().unwrap(), gpus[0]["h2d_gbps"].as_f64().unwrap()),
            (gpus[1]["expert_slots"].as_i64().unwrap(), gpus[1]["h2d_gbps"].as_f64().unwrap_or(-1.0)),
        ],
        [(9052, 52.1), (5497, -1.0)]
    );
    assert_eq!(
        vec![gpus[0]["vram_parts"].clone(), gpus[1]["vram_parts"].clone()],
        vec![
            json!({"experts": 20i64 << 30, "kv": null, "other": 10i64 << 30}),
            json!({"experts": 10i64 << 30, "kv": 0, "other": 2i64 << 30}),
        ]
    );
    assert_eq!(hw["cpu_ccd"], json!([20.0, 50.0]));
    assert_eq!(hw["ram_parts"], json!({"experts": 60i64 << 30, "page_cache": 20i64 << 30, "other": 40i64 << 30}));
    assert!(hw.get("cpu_cores").is_none());
    let bare = hardware_view(
        &json!({"gpus": [{"index": 0}], "ram_used": 1, "ram_cached": null}),
        &json!({}),
        &Map::new(),
        &IndexMap::new(),
        &[],
    );
    assert_eq!(
        (
            bare["cpu_ccd"].is_null(),
            bare["ram_parts"].is_null(),
            bare["gpus"][0]["expert_slots"].is_null()
        ),
        (true, true, true)
    );
}
