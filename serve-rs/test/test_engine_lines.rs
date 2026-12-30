use std::collections::BTreeMap;
use std::io::Write;

use serde_json::{json, Value};

use super::*;

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

fn fact_map(facts: Vec<(String, Value)>) -> BTreeMap<String, Value> {
    facts.into_iter().collect()
}

fn info_map(facts: Vec<(String, InfoFact)>) -> BTreeMap<String, InfoFact> {
    facts.into_iter().collect()
}

// -- conversation_facts -------------------------------------------------

const PARK: &str = "CONV parked=6 bytes=13314398618 evictions=3";
const RESTORE: &str = "CONV parked=5 bytes=12000000000 evictions=1 restored=187342 restored_ms=912.3";

#[test]
fn a_park_line() {
    let facts = fact_map(conversation_facts(PARK));
    assert_eq!(facts["parked"], json!(6));
    assert_eq!(facts["bytes"], json!(13314398618i64));
    assert_eq!(facts["evictions"], json!(3));
    assert_eq!(facts.len(), 3);
}

#[test]
fn a_restore_line() {
    let facts = fact_map(conversation_facts(RESTORE));
    assert_eq!(facts["parked"], json!(5));
    assert_eq!(facts["bytes"], json!(12000000000i64));
    assert_eq!(facts["evictions"], json!(1));
    assert_eq!(facts["restored"], json!(187342));
    assert_eq!(facts["restored_ms"], json!(912.3));
    assert_eq!(facts.len(), 5);
}

#[test]
fn a_word_that_is_not_a_number_is_skipped() {
    let facts = fact_map(conversation_facts("CONV parked=2 bytes=x"));
    assert_eq!(facts.len(), 1);
    assert_eq!(facts["parked"], json!(2));
}

#[test]
fn the_retained_and_lost_figures_come_under_their_own_names() {
    let facts = fact_map(conversation_facts(
        "CONV parked=0 bytes=322122547 retained=322122547 evictions=8 dropped=3 refused=0",
    ));
    assert_eq!(facts.len(), 6);
    assert_eq!(facts["bytes"], json!(322122547));
    assert_eq!(facts["retained"], json!(322122547));
    assert_eq!(facts["dropped"], json!(3));
    assert_eq!(facts["refused"], json!(0));
}

#[test]
fn the_conversation_config_reads_the_tiers() {
    let args = words(&["--conversation-cache-mib", "512", "--conversation-cache-slots", "8"]);
    let config = conversation_config(&args).unwrap();
    assert_eq!(
        (config.cache_mib, config.cache_slots, config.disk_mib),
        (512, 8, 0)
    );

    // Absent flags take the engine's own defaults (0 mib, 4 slots, 0 disk mib).
    let config = conversation_config(&words(&[])).unwrap();
    assert_eq!(
        (config.cache_mib, config.cache_slots, config.disk_mib),
        (0, 4, 0)
    );

    // A value that is not an integer is the engine's ValueError, re-raised.
    let bad = words(&["--conversation-cache-mib", "abc"]);
    assert_eq!(
        conversation_config(&bad).unwrap_err(),
        "invalid literal for int() with base 10: 'abc'"
    );
}

// -- engine_line / info_facts ------------------------------------------

#[test]
fn engine_line_drops_a_cr_before_the_final_nl() {
    assert_eq!(engine_line("a\r\n"), "a\n");
    assert_eq!(engine_line("a\n"), "a\n");
    assert_eq!(engine_line("a"), "a");
    assert_eq!(engine_line("\r\n"), "\n");
}

#[test]
fn the_facts_parse_as_numbers_where_they_are() {
    let facts = info_map(info_facts("INFO a=1 b=-2 kv=int8 c=\n"));
    assert_eq!(facts["a"], InfoFact::Int(1));
    assert_eq!(facts["b"], InfoFact::Int(-2));
    assert_eq!(facts["kv"], InfoFact::Text("int8".into()));
    assert_eq!(facts["c"], InfoFact::Text("".into()));
}

#[test]
fn the_speculation_words_of_the_session_banner_keep_their_values() {
    let facts = info_map(info_facts(
        "INFO logit_bias=151936 context=32768 spec=8 mtp_max=6 lookup=3 batch_slots=2 engine=0.7.2\n",
    ));
    assert_eq!(facts["mtp_max"], InfoFact::Int(6));
    assert_eq!(facts["lookup"], InfoFact::Int(3));
    assert_eq!(facts["spec"], InfoFact::Int(8));
    assert_eq!(facts["engine"], InfoFact::Text("0.7.2".into()));
}

#[test]
fn the_kv_rooms_and_floors_parse() {
    assert_eq!(
        info_kv_rooms("INFO engine=fake context=4096 kv_room=cuda0:2147483648:150000\n"),
        vec![("cuda0".to_string(), 2147483648i64, 150000)]
    );
    assert_eq!(
        info_kv_rooms(
            "INFO kv_room=cuda0:2147483648:150000 kv_room=cuda1:1073741824:150000\n"
        )
        .len(),
        2
    );
    assert_eq!(
        info_kv_floors("INFO kv_room=cuda0:4026531840:1310720 kv_floor=cuda0:4294967296\n"),
        vec![("cuda0".to_string(), 4294967296i64)]
    );
    // A malformed room is skipped; the well-formed one beside it is kept.
    assert_eq!(
        info_kv_rooms("INFO kv_room=cuda0:2147483648 kv_room=cuda0:x:5\n").len(),
        0
    );
}

// -- PreemptClock -------------------------------------------------------

#[test]
fn the_preempt_clock_counts_slot_seconds() {
    let mut c = PreemptClock::new();
    assert_eq!(c.seconds_at(100.0), 0.0);
    c.note_at(2, 100.0);
    assert_eq!(c.seconds_at(103.0), 6.0); // the open stretch counts up to the read
    c.note_at(1, 103.0);
    c.note_at(0, 104.5);
    assert_eq!(c.seconds_at(200.0), 7.5);
}

#[test]
fn a_negative_preempted_count_is_clamped() {
    let mut c = PreemptClock::new();
    c.note_at(-3, 0.0);
    assert_eq!(c.seconds_at(10.0), 0.0);
}

// -- relay_auto_flags / tagged -----------------------------------------

#[test]
fn the_auto_flags_line_relays_under_console_names() {
    let line = "auto flags: peer-exclusive off, resident 51.2 GB, pool-affinity all, pool-workers 15";
    assert_eq!(
        auto_flag_pairs(line),
        Some("peer-excl=off ram-experts=51.2GB pool-affinity=all pool=15".to_string())
    );
    assert_eq!(auto_flag_pairs("something else"), None);
}

#[test]
fn the_relayed_line_is_tagged() {
    assert_eq!(tagged("auto", "peer-excl=off"), "[server] auto     peer-excl=off");
}

// -- log_unparsed -------------------------------------------------------

struct FailingWrite;
impl Write for FailingWrite {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::new(std::io::ErrorKind::Other, "gone"))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn the_helper_skips_protocol_and_blank_lines_and_a_missing_log() {
    let mut buf: Vec<u8> = Vec::new();
    for line in [
        "T 5\n",
        "DONE 1 2 3 4 stop\n",
        "ERR x\n",
        "BT 0 1\n",
        "PROMPT 1 128\n",
        "PROMPT ERR bad\n",
        "PMATCH 1 64:64 0:0\n",
        "auto flags: a 1\n",
        "TRACE path=/tmp/x.json\n",
        "TRACE ERR off\n",
        "\n",
        "  \n",
    ] {
        log_unparsed(line, Some(&mut buf));
    }
    assert_eq!(buf, b"");

    log_unparsed("trap", Some(&mut buf));
    assert_eq!(String::from_utf8(buf).unwrap(), "trap\n");

    // No log file: nothing to write, nothing panics.
    log_unparsed("trap", None);
    // A log that is gone is not an error.
    log_unparsed("trap", Some(&mut FailingWrite));
}

// -- pump_lines / stamped_writer ---------------------------------------

#[test]
fn the_pump_passes_every_line_and_stops_at_the_close() {
    let mut stream = std::io::Cursor::new("a\r\nb\nc".to_string().into_bytes());
    let mut seen = Vec::new();
    pump_lines(&mut stream, &mut |line: String| seen.push(line));
    assert_eq!(seen, vec!["a\n".to_string(), "b\n".to_string(), "c".to_string()]);
}

#[test]
fn the_stderr_sink_stamps_each_line_with_the_local_time() {
    let mut out: Vec<u8> = Vec::new();
    let mut write = stamped_writer(&mut out);
    write("parking refused\n".to_string());
    drop(write);
    let text = String::from_utf8(out).unwrap();
    assert!(text.ends_with("parking refused\n"));
    let stamp = &text[..text.len() - "parking refused\n".len()];
    // "MM-DD HH:MM:SS " — fifteen characters.
    assert_eq!(stamp.len(), 15, "{stamp:?}");
    assert!(
        stamp
            .bytes()
            .all(|b| b.is_ascii_digit() || b == b'-' || b == b':' || b == b' '),
        "{stamp:?}"
    );
    assert_eq!(&stamp[2..3], "-");
    assert_eq!(&stamp[5..6], " ");
    assert_eq!(&stamp[8..9], ":");
    assert_eq!(&stamp[11..12], ":");
}

// -- request_err --------------------------------------------------------

const OVERFLOW: &str = "context_overflow prompt=5000 max_new=20 context=4096: prompt (5000 tokens) + max_new (20) exceeds the context (4096)";
const SLOT: &str = "context_overflow prompt=5000 max_new=20 context=4096 slot=1: prompt (5000 tokens) + max_new (20) exceeds slot 1's context (4096)";
const KV_WHY: &str = "elastic KV: 700416 cells of KV (+8017 MiB) would take the expert cache below the 452 slots the next prompt chunk needs (9734 now, 112 MiB free above the reserve)";
const KV_ROOM: &str = "context_kv_room prompt=700000: prompt (700000 tokens) exceeds the context the KV pool has room for (elastic KV: 700416 cells of KV (+8017 MiB) would take the expert cache below the 452 slots the next prompt chunk needs (9734 now, 112 MiB free above the reserve))";
const FAILED: &str = "verify: a device wait timed out (mid chain: kind 2, line 69, block 3); the window is discarded; restart the engine";

#[test]
fn a_coded_request_error_is_a_400_with_the_human_message() {
    let e = request_err(SLOT, None);
    assert!(!e.is_engine());
    assert!(matches!(e, RequestError::Overflow(_)));
    assert_eq!(
        e.message(),
        "prompt (5000 tokens) + max_new (20) exceeds slot 1's context (4096)"
    );
    assert!(matches!(request_err(OVERFLOW, None), RequestError::Overflow(_)));
}

#[test]
fn a_prompt_the_kv_pool_cannot_back_is_a_400_with_the_pools_reason() {
    let e = request_err(KV_ROOM, None);
    assert!(matches!(e, RequestError::KvRoom(_)));
    assert!(e.message().starts_with(
        "request exceeds the context window: prompt (700000 tokens) exceeds the context the KV pool has room for (elastic KV: 700416 cells"
    ));
    assert!(e.message().contains(KV_WHY));

    // `shown` replaces the wording.
    let shown = request_err(KV_ROOM, Some("custom words"));
    assert!(matches!(shown, RequestError::KvRoom(_)));
    assert_eq!(shown.message(), "custom words");
}

#[test]
fn a_refusal_without_the_code_is_the_engines_failure() {
    // The pool's sentence alone (no code) is not a request error: only the coded line is the
    // protocol.
    assert!(matches!(
        request_err("the KV pool has no room and no running slot to preempt", None),
        RequestError::Engine(_)
    ));
    assert!(matches!(request_err(FAILED, None), RequestError::Engine(_)));
    assert!(matches!(
        request_err("verify: launch: an illegal instruction was encountered", None),
        RequestError::Engine(_)
    ));
}

#[test]
fn the_request_errs_are_the_requests_fault() {
    for text in [
        "prompt (5000 tokens) + max_new (20) exceeds the context (4096)",
        "grammar: bad rule",
        "logit_bias: id out of range",
        "bad request: max_new",
        "ppl: text only",
        "sampling temperature: bad",
    ] {
        let e = request_err(text, None);
        assert!(matches!(e, RequestError::Client(_)), "{text}");
    }
}

#[test]
fn shown_replaces_the_message_the_client_sees() {
    let e = request_err(FAILED, Some("the engine died"));
    assert!(matches!(e, RequestError::Engine(_)));
    assert_eq!(e.message(), "the engine died");
}
