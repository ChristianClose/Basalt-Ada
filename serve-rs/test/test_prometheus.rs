use super::*;
use regex::Regex;
use serde_json::json;

// The Python suite's own validity check, ported from test_prometheus.py's `assert_valid_prometheus`.
fn sample_re() -> &'static Regex {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"^[a-zA-Z_:][a-zA-Z0-9_:]*(\{[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*"(?:,[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*")*\})? [-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|Inf|NaN)$"#,
        )
        .unwrap()
    })
}

fn assert_valid_prometheus(text: &str) {
    assert!(text.ends_with('\n'));
    let mut seen_help: Vec<String> = Vec::new();
    let mut seen_type: Vec<String> = Vec::new();
    let mut cur: Option<String> = None;
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("# HELP ") {
            // Python's `line.split(" ", 3)[2]`: the metric name is the first token after
            // "# HELP ".
            let name = rest.split(' ').next().unwrap_or("").to_string();
            assert!(!seen_help.contains(&name), "duplicate # HELP for {}", name);
            seen_help.push(name.clone());
            cur = Some(name);
        } else if let Some(rest) = line.strip_prefix("# TYPE ") {
            let parts: Vec<&str> = rest.split(' ').collect();
            // Python asserts len(parts) == 4 after splitting "# TYPE name kind" — here `rest`
            // is "name kind", so two parts.
            assert_eq!(parts.len(), 2, "{}", line);
            let (name, kind) = (parts[0], parts[1]);
            assert!(!seen_type.iter().any(|t| t == name), "duplicate # TYPE for {}", name);
            assert!(
                ["counter", "gauge", "histogram", "summary", "untyped"].contains(&kind),
                "{}",
                line
            );
            seen_type.push(name.to_string());
        } else {
            assert!(sample_re().is_match(line), "invalid sample line: {}", line);
            assert!(cur.is_some());
        }
    }
    let mut h = seen_help.clone();
    let mut t = seen_type.clone();
    h.sort();
    t.sort();
    assert_eq!(h, t);
}

fn count_lines(text: &str, prefix: &str) -> usize {
    text.lines().filter(|l| l.starts_with(prefix)).count()
}

// -- ContentNegotiation --------------------------------------------------

#[test]
fn the_exposition_content_type() {
    // The wire value the handler answers GET /metrics with (test_prometheus.py asserts it too).
    assert_eq!(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8");
}

#[test]
fn query_format_overrides_accept() {
    assert!(wants_prometheus(Some("application/json"), Some("prometheus")));
    assert!(wants_prometheus(None, Some("prometheus")));
    assert!(wants_prometheus(None, Some("openmetrics")));
}

#[test]
fn accept_header_negotiation() {
    // Standard Prometheus scraper header
    let prom_accept = "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,\
                           application/openmetrics-text;version=0.0.1;q=0.5,\
                           text/plain;version=0.0.4;q=0.4,*/*;q=0.2";
    assert!(wants_prometheus(Some(prom_accept), None));
    assert!(wants_prometheus(Some("text/plain; version=0.0.4"), None));
    assert!(wants_prometheus(Some("text/plain"), None));
    // Browsers / stats page / JSON clients keep JSON
    assert!(!wants_prometheus(None, None));
    assert!(!wants_prometheus(Some("*/*"), None));
    assert!(!wants_prometheus(Some("application/json"), None));
    assert!(!wants_prometheus(Some("application/json, text/plain;q=0.5"), None));
}

// -- UnitPrometheus ------------------------------------------------------

#[test]
fn histogram_monotonic_and_inf() {
    let mut h = Histogram::new(&[0.1, 0.5, 1.0]);
    h.observe(0.05);
    h.observe(0.5);
    h.observe(2.0);
    h.observe(-1.0); // ignored
    h.observe(f64::NAN); // ignored
    let snap = h.snapshot();
    assert_eq!(snap.count, 3);
    assert_eq!(snap.counts, vec![1, 2, 2, 3]);
    assert!((snap.sum - 2.55).abs() < 1e-9);
}

#[test]
fn label_escaping() {
    let p = PromStats::new().snapshot();
    let m = json!({
        "engine": {"model": "a\"b\\c\nd", "max_context": 4096},
        "live": {"state": "idle"},
        "totals": {},
    });
    let text = render_prometheus(&[(m, p)]);
    assert_valid_prometheus(&text);
    assert!(text.contains(r#"model_name="a\"b\\c\nd""#));
}

#[test]
fn the_refused_parking_counter() {
    let p = PromStats::new().snapshot();
    let mut m = json!({
        "engine": {"model": "M", "max_context": 4096},
        "live": {"state": "idle"},
        "totals": {},
        "conversation": {"parked": 0, "bytes": 0, "evictions": 0, "refused": 942},
    });
    let text = render_prometheus(&[(m.clone(), p.clone())]);
    assert_valid_prometheus(&text);
    assert!(text.contains("basalt_conversation_parking_refused_total{model_name=\"M\"} 942"));
    m.as_object_mut().unwrap().remove("conversation");
    assert!(!render_prometheus(&[(m, p)]).contains("parking_refused"));
}

#[test]
fn the_lock_figures_and_park_decisions() {
    // the keys are the engine's own: parse the CONV line protocol.cpp emits and export what it carries
    let facts = crate::engine_lines::conversation_facts(
        "CONV parked=1 bytes=2 evictions=3 refused=3 locked_mib=4 lock_skipped_mib=3 \
             refused_no_telemetry=0 refused_guard=0 refused_short=2 not_stored=1 yield_short=0",
    );
    let conv: Map<String, Value> = facts.into_iter().collect();
    let p = PromStats::new().snapshot();
    let mut m = json!({
        "engine": {"model": "M", "max_context": 4096},
        "live": {"state": "idle"},
        "totals": {},
    });
    m.as_object_mut().unwrap().insert("conversation".into(), Value::Object(conv.clone()));
    let text = render_prometheus(&[(m.clone(), p.clone())]);
    assert_valid_prometheus(&text);
    assert!(text.contains("basalt_conversation_cache_locked_bytes{model_name=\"M\"} 4194304"));
    assert!(text.contains("basalt_conversation_cache_lock_skipped_bytes_total{model_name=\"M\"} 3145728"));
    assert!(text.contains("basalt_conversation_parking_decisions_total{model_name=\"M\",decision=\"refused_short\"} 2"));
    assert!(text.contains("basalt_conversation_parking_decisions_total{model_name=\"M\",decision=\"not_stored\"} 1"));
    assert!(text.contains("basalt_conversation_parking_decisions_total{model_name=\"M\",decision=\"yield_short\"} 0"));
    assert_eq!(
        count_lines(&text, "basalt_conversation_parking_decisions_total{"),
        5
    );
    // an engine that says nothing about the lock or the gates: none of these lines
    let quiet: Map<String, Value> = conv
        .into_iter()
        .filter(|(k, _)| {
            !k.ends_with("_mib")
                && !k.starts_with("refused_no")
                && !k.starts_with("refused_guard")
                && !k.starts_with("refused_short")
                && !k.starts_with("not_stored")
                && !k.starts_with("yield_short")
        })
        .collect();
    m.as_object_mut().unwrap().insert("conversation".into(), Value::Object(quiet));
    let text = render_prometheus(&[(m, p)]);
    assert!(!text.contains("conversation_cache_locked"));
    assert!(!text.contains("lock_skipped"));
    assert!(!text.contains("parking_decisions"));
}

#[test]
fn the_disk_tier_figures() {
    let p = PromStats::new().snapshot();
    let conv = json!({
        "parked": 0, "bytes": 0, "evictions": 0, "refused": 0,
        "disk_files": 7, "disk_bytes": 3082856832_i64, "disk_counted": 16647847936_i64,
        "disk_budget": 68719476736_i64,
        "disk_written": 11, "disk_written_bytes": 24117248000_i64,
        "disk_whole_bytes": 26018865152_i64,
        "disk_read_bytes": 4692988416_i64, "disk_restored": 9, "disk_evicted": 2,
        "disk_dropped": 1,
        "disk_streamed": 6, "disk_streamed_bytes": 17179869184_i64, "disk_kv_in_files": 5,
        "disk_refused_budget": 0, "disk_refused_volume": 3, "disk_refused_queue": 0,
    });
    let m = json!({
        "engine": {"model": "M", "max_context": 4096},
        "live": {"state": "idle"},
        "totals": {},
        "conversation": conv,
    });
    let text = render_prometheus(&[(m.clone(), p.clone())]);
    assert_valid_prometheus(&text);
    assert!(text.contains("basalt_conversation_disk_conversations{model_name=\"M\"} 7"));
    assert!(text.contains("basalt_conversation_disk_bytes{model_name=\"M\"} 3082856832"));
    assert!(text.contains("basalt_conversation_disk_counted_bytes{model_name=\"M\"} 16647847936"));
    assert!(text.contains("basalt_conversation_disk_budget_bytes{model_name=\"M\"} 68719476736"));
    assert!(text.contains("basalt_conversation_disk_writes_total{model_name=\"M\"} 11"));
    assert!(text.contains("basalt_conversation_disk_written_bytes_total{model_name=\"M\"} 24117248000"));
    assert!(text.contains("basalt_conversation_disk_streamed_writes_total{model_name=\"M\"} 6"));
    assert!(text.contains("basalt_conversation_disk_streamed_written_bytes_total{model_name=\"M\"} 17179869184"));
    assert!(text.contains("basalt_conversation_disk_kv_in_files_reads_total{model_name=\"M\"} 5"));
    assert!(text.contains("basalt_conversation_disk_refusals_total{model_name=\"M\",gate=\"volume\"} 3"));
    assert!(text.contains("basalt_conversation_disk_refusals_total{model_name=\"M\",gate=\"budget\"} 0"));
    assert_eq!(count_lines(&text, "basalt_conversation_disk_refusals_total{"), 3);
    // no disk tier: none of these lines
    let mut quiet = m.clone();
    quiet["conversation"]
        .as_object_mut()
        .unwrap()
        .retain(|k, _| !k.starts_with("disk_"));
    assert!(!render_prometheus(&[(quiet, p)]).contains("basalt_conversation_disk"));
}

#[test]
fn the_decode_gap_metrics() {
    let p = PromStats::new().snapshot();
    let mut m = json!({
        "engine": {"model": "M", "max_context": 4096},
        "live": {"state": "idle"},
        "totals": {},
        "gaps": {"v": 1, "enabled": true, "bar_ms": 50.0,
                 "counts": {"window_gpu": 3, "cpu_offload": 1, "kv": 7, "emit": 0, "idle": 2,
                            "command": 0, "other": 0},
                 "gap_max_ms": 12.5,
                 "last": [{"slot": 2, "card": null, "t": 999.0, "gap_ms": 60.0,
                           "cause": "window_gpu", "site": "decode_window"}],
                 "slots": {"0": 12.5, "2": 9.0}, "decode_busy_s": 3.25, "decode_tokens": 812,
                 "engine_start": 996.0},
    });
    let text = render_prometheus(&[(m.clone(), p.clone())]);
    assert_valid_prometheus(&text);
    assert!(text.contains("basalt_decode_gaps_over_bar_total{model_name=\"M\",cause=\"window_gpu\"} 3"));
    assert!(text.contains("basalt_decode_gaps_over_bar_total{model_name=\"M\",cause=\"other\"} 0"));
    assert_eq!(count_lines(&text, "basalt_decode_gaps_over_bar_total{"), 7);
    assert!(text.contains("basalt_decode_gap_last_ms{model_name=\"M\",slot=\"0\"} 12.5"));
    assert!(text.contains("basalt_decode_gap_last_ms{model_name=\"M\",slot=\"2\"} 9"));
    assert!(text.contains("basalt_decode_gap_max_ms{model_name=\"M\"} 12.5"));
    assert!(text.contains("basalt_engine_decode_busy_seconds_total{model_name=\"M\"} 3.25"));
    assert!(text.contains("basalt_engine_decode_tokens_total{model_name=\"M\"} 812"));
    m.as_object_mut().unwrap().remove("gaps");
    assert!(!render_prometheus(&[(m.clone(), p.clone())]).contains("decode_gap"));
    m.as_object_mut().unwrap().insert("gaps".into(), Value::Null);
    assert!(!render_prometheus(&[(m, p)]).contains("engine_decode"));
}

#[test]
fn large_counters_keep_subsecond_precision() {
    let mut stats = PromStats::new();
    stats.e2e.observe(100000.0);
    stats.e2e.observe(0.125);
    let m = json!({
        "engine": {"model": "TestModel", "max_context": 4096},
        "live": {"state": "idle"},
        "totals": {"prompt_ms": 1_000_000_250.0, "decode_ms": 1_234_567_890.0},
    });
    let text = render_prometheus(&[(m, stats.snapshot())]);
    assert_valid_prometheus(&text);
    assert!(text.contains("basalt_prompt_seconds_total{model_name=\"TestModel\"} 1000000.25"));
    assert!(text.contains("basalt_decode_seconds_total{model_name=\"TestModel\"} 1234567.89"));
    assert!(text.contains("basalt_request_duration_seconds_sum{model_name=\"TestModel\"} 100000.125"));
    assert!(text.contains("le=\"1\""));
    assert!(text.contains("le=\"0.01\""));
}

// -- PromStats::record and Peaks -----------------------------------------
// The Python suite exercises these through the handler; these pin the same semantics at the
// unit: the finish-reason fallback, the tpot computation, the draft truthiness and the
// high-water monotonicity.

#[test]
fn record_falls_back_to_unknown_and_computes_tpot() {
    let mut stats = PromStats::new();
    stats.record(Record {
        finish: None,
        ttft_s: Some(0.5),
        duration_s: Some(1.5),
        decode_ms: Some(1000.0),
        output_tokens: 10,
        drafts_offered: Some(4),
        drafts_accepted: Some(0), // a zero count is skipped
        queue_s: Some(-1.0),      // clamped to 0
        kv_refused: Some("admit"),
    });
    let snap = stats.snapshot();
    assert_eq!(snap.finished.get("unknown"), Some(&1));
    assert_eq!(snap.kv_refused.get("admit"), Some(&1));
    assert_eq!(snap.kv_refused.get("grow"), Some(&0));
    assert_eq!(snap.drafts_offered, 4);
    assert_eq!(snap.drafts_accepted, 0);
    // tpot = (1000 ms / 1000) / 10 tokens = 0.1 s per token
    assert_eq!(snap.tpot.count, 1);
    assert!((snap.tpot.sum - 0.1).abs() < 1e-9);
    assert_eq!(snap.queue.count, 1);
    assert!((snap.queue.sum - 0.0).abs() < 1e-9);
}

#[test]
fn peaks_keep_the_high_water_mark() {
    let peaks = Peaks::new();
    let first = peaks.note("M", &[("running", Some(3)), ("waiting", Some(1)), ("kv_used_tokens", None)]);
    assert_eq!(first.get("running"), Some(&3));
    assert_eq!(first.get("waiting"), Some(&1));
    assert!(!first.contains_key("kv_used_tokens")); // a missing figure is skipped
    let second = peaks.note("M", &[("running", Some(2)), ("waiting", Some(5))]);
    assert_eq!(second.get("running"), Some(&3)); // 2 does not lower the mark
    assert_eq!(second.get("waiting"), Some(&5));
    // another model starts fresh
    let other = peaks.note("N", &[("running", Some(9))]);
    assert_eq!(other.get("running"), Some(&9));
}

/// The JSON bridge: `PromSnapshot::from_value` reads back the snapshot the report seams state
/// — `hist_value`'s `[buckets, counts, sum, count]` arrays, the counter blocks, and the
/// optional facts — and a figure the snapshot does not state reads as its default, exactly as
/// handler.py's `p.get` reads a missing key.
#[test]
fn from_value_reads_the_json_snapshot_back() {
    let value = json!({
        "ttft": [[0.01, 0.025], [1, 3], 0.5, 3],
        "e2e": [[1.0], [2], 2.0, 2],
        "tpot": [[0.05], [1], 0.05, 1],
        "queue": [[0.1], [4], 0.4, 4],
        "kv_refused": { "admit": 1, "grow": 2 },
        "finished": { "stop": 5 },
        "drafts_offered": 10,
        "drafts_accepted": 4,
        "expert_lookups": { "vram": 1, "peer": 2, "ram": 3, "ssd": 4 },
        "accept_pos": [[3, 5], [1, 2]],
        "preemptions": { "count": 7, "seconds": 1.5 },
        "conversation_totals": { "restores": 2, "restored_tokens": 100, "restored_ms": 25.0 },
    });
    let snapshot = PromSnapshot::from_value(&value);
    assert_eq!(snapshot.ttft.buckets, vec![0.01, 0.025]);
    assert_eq!(snapshot.ttft.counts, vec![1, 3]);
    assert!((snapshot.ttft.sum - 0.5).abs() < f64::EPSILON);
    assert_eq!(snapshot.ttft.count, 3);
    assert_eq!(snapshot.queue.count, 4);
    assert_eq!(snapshot.kv_refused.get("admit"), Some(&1));
    assert_eq!(snapshot.kv_refused.get("grow"), Some(&2));
    assert_eq!(snapshot.finished.get("stop"), Some(&5));
    assert_eq!(snapshot.drafts_offered, 10);
    assert_eq!(snapshot.drafts_accepted, 4);
    assert_eq!(
        snapshot.expert_lookups.as_ref().unwrap().get("vram"),
        Some(&1)
    );
    assert_eq!(snapshot.accept_pos, Some(vec![[3, 5], [1, 2]]));
    let preemptions = snapshot.preemptions.unwrap();
    assert_eq!(preemptions.count, 7);
    assert!((preemptions.seconds - 1.5).abs() < f64::EPSILON);
    let totals = snapshot.conversation_totals.unwrap();
    assert_eq!(totals.restores, 2);
    assert_eq!(totals.restored_tokens, 100);
    assert!((totals.restored_ms - 25.0).abs() < f64::EPSILON);

    // A snapshot that states nothing reads as the defaults, as Python's `p.get` does.
    let bare = PromSnapshot::from_value(&json!({}));
    assert_eq!(bare.ttft.count, 0);
    assert!(bare.ttft.buckets.is_empty());
    assert!(bare.kv_refused.is_empty());
    assert!(bare.finished.is_empty());
    assert_eq!(bare.drafts_offered, 0);
    assert!(bare.preemptions.is_none());
    assert!(bare.expert_lookups.is_none());
    assert!(bare.accept_pos.is_none());
    assert!(bare.conversation_totals.is_none());
}

/// The bridge feeds the renderer: the text exposition states the figures the JSON snapshot
/// carries — the KV refusal counters per reason, as test_kv_metrics.py reads them.
#[test]
fn the_bridge_renders_the_figures_the_json_snapshot_states() {
    let value = json!({
        "ttft": [[0.05], [1], 0.05, 1],
        "e2e": [[1.0], [1], 1.0, 1],
        "tpot": [[0.05], [1], 0.05, 1],
        "queue": [[0.1], [0], 0.0, 0],
        "kv_refused": { "admit": 1, "grow": 2 },
        "finished": { "stop": 1 },
        "drafts_offered": 0,
        "drafts_accepted": 0,
    });
    let report = json!({
        "engine": { "model": "M" },
        "live": { "state": "idle", "queued": 0, "slots": { "total": 1, "active": 0 } },
    });
    let text = render_prometheus(&[(report, PromSnapshot::from_value(&value))]);
    assert!(text.contains("basalt_kv_refused_total{model_name=\"M\",reason=\"admit\"} 1"));
    assert!(text.contains("basalt_kv_refused_total{model_name=\"M\",reason=\"grow\"} 2"));
    assert!(text.contains("basalt_requests_running{model_name=\"M\"} 0"));
}
