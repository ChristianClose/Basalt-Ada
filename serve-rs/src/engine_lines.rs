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
#[path = "../test/test_engine_lines.rs"]
mod tests;
