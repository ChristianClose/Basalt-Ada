//! The engine's stdout lines: the facts they carry, the pumps that read them, and a request's
//! ERR text.
//!
//! Mirrors `serve/engine/process_lines.py`. The fact parsers (`conversation_facts`, `info_facts`,
//! `info_kv_rooms`, `info_kv_floors`) and the classification (`request_err`) are pure; the line
//! pumps (`pump_lines`, `stamped_writer`) are blocking-IO helpers for a child's pipes.
//!
//! Python's `frame_pipes` reconfigures Popen's text-mode wrappers so a pipe is framed on `\n`
//! alone; Rust's pipes are byte streams with no newline translation, so there is nothing to
//! reconfigure — [`engine_line`] covers a `\r\n` a line still carries. `tagged` mirrors
//! `util/console.py`; `server_line` is `progress.py`'s: while the load bars are on screen it goes
//! above them.
#![allow(dead_code)] // TODO(p4-engine-mgmt): the engine start-up (p4-engine-run) and the handler wire these in.

use std::io::{BufRead, Write};

use serde_json::Value;

use crate::errors::{self, RequestError};
use crate::flags;

// ---------------------------------------------------------------------------
// The conversation cache's figures (CONV lines)
// ---------------------------------------------------------------------------

/// The facts of a `CONV` line (`CONV parked=N bytes=N retained=N evictions=N dropped=N refused=N[
/// locked_mib=N][ refused_*][ not_stored=N yield_short=N][ restored=N restored_ms=X][ disk_*]`):
/// the cache's figures after a park or, with `restored`/`restored_ms`, after a restore. A fact
/// whose text is not a number is skipped; a `*_ms` fact is a float, the rest integers.
pub fn conversation_facts(line: &str) -> Vec<(String, Value)> {
    let mut facts = Vec::new();
    for word in line.split_whitespace().skip(1) {
        // Python's `k, _, v = word.partition("=")`: a word without `=` leaves v empty, and
        // `int("")` raises, so the word is skipped.
        let (key, value) = match word.split_once('=') {
            Some(pair) => pair,
            None => continue,
        };
        let fact = if key.ends_with("_ms") {
            value.parse::<f64>().ok().map(Value::from)
        } else {
            flags::py_int(value).map(Value::from)
        };
        if let Some(fact) = fact {
            facts.push((key.to_string(), fact));
        }
    }
    facts
}

/// The tiers the engine was started with, as the page reads them: `cache_mib`/`cache_slots` for
/// the RAM tier and `disk_mib` for the disk tier, 0 meaning that tier is off. An absent flag takes
/// the engine's own default (options.hpp: 0 mib, 4 slots, 0 disk mib), so a config that never
/// mentions the cache reports it off.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversationConfig {
    pub cache_mib: i64,
    pub cache_slots: i64,
    pub disk_mib: i64,
}

/// Mirrors `conversation_config` in `process_lines.py`. A flag value that is not an integer is the
/// engine's `ValueError`, re-raised unchanged.
pub fn conversation_config(args: &[String]) -> Result<ConversationConfig, String> {
    fn tier(args: &[String], flag: &str, default: i64) -> Result<i64, String> {
        match flags::flag_value(args, flag) {
            None | Some("") => Ok(default),
            Some(value) => flags::py_int(value).ok_or_else(|| flags::py_int_error(value)),
        }
    }
    Ok(ConversationConfig {
        cache_mib: tier(args, "--conversation-cache-mib", 0)?,
        cache_slots: tier(args, "--conversation-cache-slots", 4)?,
        disk_mib: tier(args, "--conversation-cache-disk-mib", 0)?,
    })
}

// ---------------------------------------------------------------------------
// Line framing and INFO facts
// ---------------------------------------------------------------------------

/// Drop the `\r` a text-mode stream puts before a line's final `\n`; the line keeps its `\n`.
pub fn engine_line(line: &str) -> String {
    match line.strip_suffix("\r\n") {
        Some(stripped) => format!("{stripped}\n"),
        None => line.to_string(),
    }
}

/// Python `info_facts` typing (`process_lines.py`): a fact is an integer exactly when its text is
/// digits with an optional run of leading minus signs (`v.lstrip("-").isdigit()`). Shared with
/// `logit_bias::checked`, which applies the same typing to the engine's INFO facts.
pub(crate) fn int_fact(value: &str) -> Option<i64> {
    let digits = value.trim_start_matches('-');
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    value.parse().ok()
}

/// One `INFO` fact: an integer when its text is all digits (with an optional run of leading minus
/// signs), else the text as it came.
#[derive(Clone, Debug, PartialEq)]
pub enum InfoFact {
    Int(i64),
    Text(String),
}

/// The key=value facts of an `INFO` line, integers as ints.
pub fn info_facts(line: &str) -> Vec<(String, InfoFact)> {
    let mut facts = Vec::new();
    for word in line.split_whitespace().skip(1) {
        let (key, value) = word.split_once('=').unwrap_or((word, ""));
        let fact = match int_fact(value) {
            Some(number) => InfoFact::Int(number),
            None => InfoFact::Text(value.to_string()),
        };
        facts.push((key.to_string(), fact));
    }
    facts
}

/// (target, bytes, tokens) of each `kv_room=<target>:<bytes>:<tokens>` word of an `INFO` line.
pub fn info_kv_rooms(line: &str) -> Vec<(String, i64, i64)> {
    let mut rooms = Vec::new();
    for word in line.split_whitespace().skip(1) {
        let Some((key, value)) = word.split_once('=') else { continue };
        let mut parts = value.split(':');
        // Python requires exactly three colon-separated fields, a non-empty target, and digit-only
        // byte and token counts.
        let (Some(target), Some(bytes), Some(tokens)) =
            (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if key == "kv_room" && parts.next().is_none() && !target.is_empty() && all_digits(bytes) && all_digits(tokens) {
            if let (Ok(bytes), Ok(tokens)) = (bytes.parse::<i64>(), tokens.parse::<i64>()) {
                rooms.push((target.to_string(), bytes, tokens));
            }
        }
    }
    rooms
}

/// (target, bytes) of each `kv_floor=<target>:<bytes>` word of an `INFO` line.
pub fn info_kv_floors(line: &str) -> Vec<(String, i64)> {
    let mut floors = Vec::new();
    for word in line.split_whitespace().skip(1) {
        let Some((key, value)) = word.split_once('=') else { continue };
        let mut parts = value.split(':');
        let (Some(target), Some(bytes)) = (parts.next(), parts.next()) else { continue };
        if key == "kv_floor" && parts.next().is_none() && !target.is_empty() && all_digits(bytes) {
            if let Ok(bytes) = bytes.parse::<i64>() {
                floors.push((target.to_string(), bytes));
            }
        }
    }
    floors
}

/// One or more ASCII digits, the whole string. Python's `str.isdigit` also accepts Unicode digits;
/// the engine's INFO lines are ASCII, so it does not.
fn all_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

// ---------------------------------------------------------------------------
// The engine's preempted-slot clock
// ---------------------------------------------------------------------------

/// Slot-seconds spent preempted, from the engine's `INFO running=N preempted=N ...` lines: each
/// line says how many slots sit preempted (their cells in RAM, waiting for KV room) from then on,
/// so the time to the next line counts that many times. The open stretch counts up to the moment
/// it is read.
///
/// Python takes the clock as a constructor argument; the Rust seams are the `*_at` methods, which
/// take the reading explicitly, and the plain methods, which read a monotonic clock.
///
/// `Clone`: the engine's `preempts` clock rides the `EngineFacts` seam by value (the clock is a
/// few scalars and an `Instant`), so a service can hold its own copy.
#[derive(Debug, Clone, Default)]
pub struct PreemptClock {
    n: i64,
    since: Option<f64>,
    total: f64,
}

impl PreemptClock {
    pub fn new() -> Self {
        Self::default()
    }

    /// A line says `preempted` slots are preempted from now on.
    pub fn note(&mut self, preempted: i64) {
        let now = now_secs();
        self.note_at(preempted, now);
    }

    /// The slot-seconds spent preempted so far.
    pub fn seconds(&self) -> f64 {
        let now = now_secs();
        self.seconds_at(now)
    }

    pub fn note_at(&mut self, preempted: i64, now: f64) {
        if let Some(since) = self.since {
            self.total += self.n as f64 * (now - since);
        }
        self.n = preempted.max(0);
        self.since = Some(now);
    }

    pub fn seconds_at(&self, now: f64) -> f64 {
        self.total
            + match self.since {
                Some(since) => self.n as f64 * (now - since),
                None => 0.0,
            }
    }
}

fn now_secs() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

// ---------------------------------------------------------------------------
// The engine's auto-picked flags, relayed as a server line
// ---------------------------------------------------------------------------

pub const AUTO_FLAGS: &str = "auto flags: ";

/// The console's names: short ones, and `resident` is only the experts held in RAM, not the model.
const AUTO_NAMES: [(&str, &str); 3] = [
    ("peer-exclusive", "peer-excl"),
    ("pool-workers", "pool"),
    ("resident", "ram-experts"),
];

/// The width `util/console.py` pads a startup line's label to.
const LABEL_WIDTH: usize = 8;

/// The `k=v` words an `auto flags: ...` line relays, under the console's names; None when the line
/// is not that line. The pure half of [`relay_auto_flags`], so it is testable.
fn auto_flag_pairs(line: &str) -> Option<String> {
    let body = line.strip_prefix(AUTO_FLAGS)?;
    let mut pairs = Vec::new();
    for item in body.trim_end_matches('\n').split(", ") {
        let (name, value) = match item.split_once(' ') {
            Some((name, value)) => (name, value),
            None => (item, ""),
        };
        if value.is_empty() {
            pairs.push(name.to_string());
        } else {
            let mapped = AUTO_NAMES
                .iter()
                .find(|(key, _)| *key == name)
                .map_or(name, |(_, short)| *short);
            pairs.push(format!("{mapped}={}", value.replace(' ', "")));
        }
    }
    Some(pairs.join(" "))
}

/// Print the engine's auto-picked flags as a server line; False when the line is not that line.
pub fn relay_auto_flags(line: &str) -> bool {
    match auto_flag_pairs(line) {
        None => false,
        Some(text) => {
            server_line(&tagged("auto", &text));
            true
        }
    }
}

/// A startup line: the label padded to a column, then the text (`util/console.py`'s `tagged`).
fn tagged(label: &str, text: &str) -> String {
    format!("[server] {:<width$} {}", label, text, width = LABEL_WIDTH)
}

/// Print a `[server]` line (`progress.py`'s `server_line`); while the load bars are on screen
/// this goes above them, so they are redrawn in place.
fn server_line(text: &str) {
    crate::progress::server_line(text);
}

// ---------------------------------------------------------------------------
// The protocol lines the server reads (or knowingly ignores)
// ---------------------------------------------------------------------------

/// First words of the stdout lines the server reads (or knowingly ignores); any other line is the
/// engine talking to its log, such as a device-side trap message. The last three are the console's
/// lines (`console.py`'s `LINES`).
pub const PROTOCOL_LINES: [&str; 31] = [
    AUTO_FLAGS,
    "INFO ",
    "CONV ",
    "READY",
    "T ",
    "P ",
    "PP ",
    "PL ",
    "PT ",
    "RESUME ",
    "REUSED ",
    "DONE",
    "ERR",
    "PROMPT ",
    "PMATCH ",
    "BADM ",
    "BWAIT ",
    "WAIT ",
    "BT ",
    "BP ",
    "BDONE ",
    "YIELDED ",
    "VRAM ",
    "TRIM ",
    "TRACE ",
    "CACHE ",
    "ENC ",
    "VIDEO ",
    "XSLOT ",
    "XMAP ",
    "XGAP ",
];

/// Write an engine stdout line the server does not parse to the engine log, as it came. `log` is
/// None when there is no log file (Python's `hasattr(log, "write")` check); a log that is gone (the
/// engine is being replaced) is not an error.
pub fn log_unparsed(line: &str, log: Option<&mut (dyn Write + 'static)>) {
    if PROTOCOL_LINES.iter().any(|prefix| line.starts_with(prefix)) || line.trim().is_empty() {
        return;
    }
    let Some(log) = log else { return };
    let text = if line.ends_with('\n') {
        line.to_string()
    } else {
        format!("{line}\n")
    };
    let _ = log.write_all(text.as_bytes());
    let _ = log.flush();
}

/// Python's `frame_pipes` reconfigures Popen's text-mode wrappers so a child's pipes are framed on
/// `\n` alone (the text-mode default writes `\r\n` on Windows and ends a line at a `\r` that
/// belongs to the line rather than ending it). Rust's pipes are byte streams with no newline
/// translation, so there is nothing to reconfigure; [`engine_line`] covers a `\r\n` a line still
/// carries. Kept so the sidecar's start-up mirrors Python's.
pub fn frame_pipes(_stderr_pipe: bool) {}

/// Pass each line of a child's pipe to `sink` until it closes. Python closes the stream when the
/// pump ends; the Rust caller owns the stream and drops it.
pub fn pump_lines<R: BufRead, S: FnMut(String)>(stream: &mut R, sink: &mut S) {
    let mut line = String::new();
    loop {
        line.clear();
        match stream.read_line(&mut line) {
            Ok(0) => break, // the pipe closed
            Ok(_) => sink(engine_line(&line)),
            Err(_) => break, // OSError / ValueError: the pipe is gone
        }
    }
}

/// The stamp `util/loglevel.py`'s `STAMP_FORMAT` (`"%m-%d %H:%M:%S "`) puts before each engine
/// line it writes to engine.log: the local time the line arrived.
fn local_stamp() -> String {
    let now = time::OffsetDateTime::now_local().unwrap_or_else(|_| time::OffsetDateTime::now_utc());
    format!(
        "{:02}-{:02} {:02}:{:02}:{:02} ",
        now.month() as u8,
        now.day(),
        now.hour(),
        now.minute(),
        now.second()
    )
}

/// The sink that writes each engine stderr line to `log` after the local time it arrived. Python
/// swallows the write errors (the log is gone, the engine is being replaced); so does this.
pub fn stamped_writer<'a>(log: &'a mut dyn Write) -> impl FnMut(String) + 'a {
    move |line: String| {
        let stamp = local_stamp();
        let _ = log.write_all(stamp.as_bytes());
        let _ = log.write_all(line.as_bytes());
        let _ = log.flush();
    }
}

// ---------------------------------------------------------------------------
// A request's ERR text, classified
// ---------------------------------------------------------------------------

/// Engine ERR texts that are the request's fault (a 400); any other ERR of a request is an engine
/// failure (a 500).
pub const REQUEST_ERRS: [&str; 9] = [
    "prompt (",
    "bad request:",
    "sampling ",
    "logit_bias:",
    "grammar:",
    "ppl:",
    "a token id is outside the vocabulary",
    "this engine was started without --vision",
    "the prompt cannot end in an image",
];

/// The error for a request's ERR text, with `shown` when given: the request's fault
/// ([`RequestError::Client`]/[`RequestError::KvRoom`]/[`RequestError::Overflow`]) when the request
/// caused it, else [`RequestError::Engine`]. A prompt the KV pool cannot back is worded as the API
/// words a prompt over the context on every path (a slot's admission has no text prompt to explain
/// it).
///
/// Mirrors `request_err` in `serve/engine/process_lines.py`.
pub fn request_err(err: &str, shown: Option<&str>) -> RequestError {
    let (code, fields, message) = errors::split_err(err);
    let code = code.as_deref().unwrap_or("");
    let field =
        |name: &str| fields.iter().find(|(key, _)| key.as_str() == name).map(|(_, value)| *value);

    if code == "context_kv_room" {
        return match shown {
            Some(text) => RequestError::KvRoom(text.to_string()),
            None => errors::kv_room_error(&message),
        };
    }
    let shown_text = shown.unwrap_or(message.as_str());
    if code == "context_overflow" {
        if let (Some(prompt), Some(context), Some(max_new)) =
            (field("prompt"), field("context"), field("max_new"))
        {
            return RequestError::Overflow(errors::ContextOverflow {
                message: shown_text.to_string(),
                prompt,
                context,
                max_new: Some(max_new),
            });
        }
    }
    if code == "context_no_room" {
        if let (Some(prompt), Some(context)) = (field("prompt"), field("context")) {
            return RequestError::Overflow(errors::ContextOverflow {
                message: shown_text.to_string(),
                prompt,
                context,
                max_new: None,
            });
        }
    }
    if REQUEST_ERRS.iter().any(|prefix| message.starts_with(prefix)) {
        RequestError::Client(shown_text.to_string())
    } else {
        RequestError::Engine(shown_text.to_string())
    }
}

#[cfg(test)]
mod tests {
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
}