//! The service's constants and small helpers, and its state: construction, the model's properties, totals and budgets.
//!
//! Faithful Rust port of the PURE half of `serve/service_core.py`: the constants, `Outcome`, `RamShort`,
//! `prompt_tokens_seen`, `spill_of`, `slot_tag`, `request_timings`, `done_line`, `pass_effective`,
//! `reasoning_budget`, `with_defaults`, `answer_reserve` and `answer_budget`. The stateful `ServiceCore`
//! class itself (engine/tokenizer/template/dialect wiring, totals files, the monitor) lands with the
//! router/service port (p4-router-service).
//!
//! Python's tests are the authority; the mirrors:
//! - `test_done_line_tallies.py` + `test_live_usage.py::test_done_line_formats` -> `done_line`/`request_timings`
//! - `test_net_read_ms.py` -> `request_timings`'s read figures
//! - `test_load_progress.py::test_prompt_tokens_seen` -> `prompt_tokens_seen`
//! - `test_engine_events.py::test_spill_in_metrics` -> `spill_of`
//! - `test_resume_effective_cap.py` -> `pass_effective`
//! - `test_parking.py`/`test_sleep.py` -> `RamShort`
//!
//! Deviations from Python, all documented at the site:
//! - Python's `round(x, n)` is correctly-rounded ties-to-even; Rust's `format!("{:.*}", n, x)` matches it, so
//!   `py_round` goes through that formatting and parses back.
//! - Python's dict `or` chains (`pp.get("cap") or last_cap`) become `py_or` over `Option`s: `None`/`0` falsy.
//! - `pass_effective` takes the engine-derived pieces as arguments (`fresh_last`, the progress state, the
//!   resolved context) — the `getattr`/identity half stays with the caller, which has the `RunState`.
#![allow(dead_code)] // staged module: the Service that consumes these is not ported yet.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use serde_json::{json, Map, Value};

use crate::chat_template::ChatTemplate;
use crate::dialect::Dialect;
use crate::engine_console::ConsoleLines;
use crate::engine_control::WakeEvent;
use crate::engine_lines::PreemptClock;
use crate::engine_run::ConversationTotals;
use crate::engine_slots::SlotView;
use crate::engine_solo::{SoloFlow, SoloFailure, SoloYield};
use crate::engine_stats::{ProgressState, RunState, RunStats};
use crate::errors::{
    overflow_error, room_error, ControlFailure, RequestError, ServerFailure, CTX_SLACK,
};
use crate::frontend::{anthropic_to_messages, mark_think_literals, media_of, unmark_think_literals};
use crate::live::LiveRequest;
use crate::prompt::{log_shortening, PromptText};
use crate::prometheus::PromStats;
use crate::qwen4::{effort_kwargs, EffortChoice};
use crate::router::TotalsResetError;
use crate::service_finish::{HistoryRow, LiveEntry, RequestCtx, RequestStatus, SlotLast, WaitingRow};
use crate::service_run::{ChatPrepared, ChatPrepareArgs, ChatPrompt, PrepareFailure};
use crate::service_status::BestBook;

// `run` (service_run.rs) reaches the clock and the debug switch through here, mirroring how Python's
// `service.py` imports `now` and reads its module-level `DEBUG`.
pub(crate) use crate::service_finish::now;
/// Python's `serve/service.py` module-level `DEBUG`, which server.py:591 sets from the launch's
/// `--debug` (`service.DEBUG = a.debug`). A launch switch the start writes once and the request
/// paths read, so it is atomic rather than a const; unset reads as Python's `False` default.
pub(crate) static DEBUG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
use crate::service_turn::{Fifo, VramQueue};
use crate::structured::{anthropic_format, check_format};
use crate::text::{control_literals, stop_strings, ByteTokenizer, ControlSource, Detokenizer, DetokSource};
use crate::tool_calls::forced_call;
use crate::totals::{totals_add_saved, totals_load_file, totals_reset_file, totals_with_cost, totals_write_file};
use crate::vision::Vision;

// ─── Constants (mirrors of the Python module) ────────────────────────────────

/// Trailing effort turn (effort_end): sentences for the non-default efforts.
pub fn effort_text(effort: &str) -> Option<&'static str> {
    match effort {
        "low" => Some("Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the \
                      conclusion without unnecessary elaboration."),
        "medium" => Some("Reasoning effort is set to medium. Think as much as the task needs, without unnecessary \
                         elaboration."),
        _ => None,
    }
}

/// The effort tiers a client names, highest first. Mirrors `EFFORT_TIERS` in `serve/frontend.py`.
pub const EFFORT_TIERS: [&str; 6] = ["max", "xhigh", "high", "medium", "low", "minimal"];

/// An [`EffortChoice`] as the template kwargs it renders with — Python's `frontend.effort_kwargs`'s dict.
pub(crate) fn effort_choice_to_map(choice: EffortChoice) -> Map<String, Value> {
    let mut out = Map::new();
    match choice {
        EffortChoice::None => {}
        EffortChoice::Off => {
            out.insert("enable_thinking".into(), json!(false));
        }
        EffortChoice::Tier(tier) => {
            out.insert("reasoning_effort".into(), json!(tier));
        }
        EffortChoice::Number(number) => {
            out.insert("reasoning_effort".into(), json!(number));
        }
    }
    out
}

/// A client's `reasoning_effort` as template kwargs (Python's `frontend.effort_kwargs`). An unknown value is an
/// `Err` (Python's `ValueError`).
pub(crate) fn effort_kwargs_to_map(value: &Value) -> Result<Map<String, Value>, String> {
    Ok(effort_choice_to_map(effort_kwargs(value)?))
}

/// Python's `service_prompt.continued_reply`: (the messages to render, the begun reply). A conversation that ends
/// with the assistant's own text, no calls in it, with thinking off, asks the model to go on writing that reply
/// (llama.cpp's prefill), so the last message is no turn of its own but the start of the reply after its header.
/// Anything else renders as it is, with no begun reply. Thinking on is left alone.
///
/// Deviation: Python's `str(p.get("text") or "")` maps a falsy non-string (0, False) to the empty string; here a
/// non-string text is rendered with its JSON form. Only the empty string and a missing/`null` text are common.
pub fn continued_reply(messages: &[Value], thinking: bool) -> (Vec<Value>, String) {
    let unchanged = || (messages.to_vec(), String::new());
    if messages.is_empty() || thinking {
        return unchanged();
    }
    let last = match messages.last().and_then(|m| m.as_object()) {
        Some(obj) => obj,
        None => return unchanged(),
    };
    if last.get("role").and_then(|v| v.as_str()) != Some("assistant") {
        return unchanged();
    }
    // A truthy `tool_calls` means the turn carries calls, not a begun reply.
    if let Some(calls) = last.get("tool_calls") {
        let truthy = match calls {
            Value::Null => false,
            Value::Array(items) => !items.is_empty(),
            Value::Bool(b) => *b,
            Value::String(s) => !s.is_empty(),
            Value::Number(_) | Value::Object(_) => true,
        };
        if truthy {
            return unchanged();
        }
    }
    let content = match last.get("content") {
        Some(c) => c,
        None => return unchanged(),
    };
    let text = if let Some(parts) = content.as_array() {
        // Every part must be a text-ish object; otherwise it renders as it is.
        for part in parts {
            let ok = part.as_object().is_some_and(|obj| match obj.get("type") {
                None => true,
                Some(v) => v.as_str().is_some_and(|s| s == "text" || s == "output_text"),
            });
            if !ok {
                return unchanged();
            }
        }
        let mut joined = String::new();
        for part in parts {
            if let Some(obj) = part.as_object() {
                match obj.get("text") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(s)) => joined.push_str(s),
                    Some(other) => joined.push_str(&other.to_string()),
                }
            }
        }
        joined
    } else {
        match content.as_str() {
            Some(s) => s.to_string(),
            None => return unchanged(),
        }
    };
    (messages[..messages.len() - 1].to_vec(), text)
}

/// The Qwen dialect's closer of thinking; other dialects carry their own.
pub const REASONING_CLOSE: &str = "\n</think>\n\n";
/// The wrap-up the server writes when thinking reaches its budget (the Qwen dialect's).
pub const REASONING_WRAP_UP: &str =
    "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n";

/// Defaults a greedy request skips.
pub const GREEDY_DROPS: [&str; 4] = ["presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n"];
/// A cap below this is too small to split for answer room; it is left as it is.
pub const ANSWER_ROOM_MIN_CAP: i64 = 32;
/// The automatic answer reserve's floor.
pub const ANSWER_RESERVE_MIN: i64 = 512;
/// Tokens a budget wrap that stops the engine softly may keep past the budget.
pub const WRAP_SOFT_MAX: i64 = 32;
/// Markers the answer may end on inside a quote that the reply goes on past.
pub const QUOTE_CONTINUE_MAX: usize = 8;
/// A request waiting for the single turn sends a keep-alive this often (seconds).
pub const QUEUE_BEAT_S: f64 = 10.0;
/// A stream quiet this long (a held-back tool argument) gets a keep-alive (seconds).
pub const KEEPALIVE_S: f64 = 10.0;
/// The engine ended a running request with finish `room`: the KV pool could not back its next tokens.
pub const KV_GROW_ERR: &str = "the KV pool had no room for this conversation to grow while every running request \
                               waited for room; the conversation is kept, so asking again continues it";
/// The live tok/s rate window (seconds).
pub const RATE_WINDOW_S: f64 = 2.0;
/// (time, generated) samples kept per request: the window at up to ~500 tok/s, one per token.
pub const RATE_SAMPLES: usize = 1024;
/// Lines /api/logs returns to a client with none.
pub const LOG_FIRST_LINES: usize = 300;
/// ... and its maximum per answer.
pub const LOG_MAX_LINES: usize = 500;
/// Finished requests /metrics lists.
pub const REQUESTS_SHOWN: usize = 12;
/// Output tokens, for the best decode rate: the fastest whole request counts only when big enough that
/// fixed costs do not decide it.
pub const BEST_MIN_OUT: i64 = 256;
/// Newly read prompt tokens, for the best prefill rate.
pub const BEST_MIN_READ: i64 = 4096;
/// A prompt read faster than this pairs the wrong token count with the wrong time.
pub const BEST_MAX_READ_TOK_S: f64 = 200000.0;
/// Below this span there is no rate yet: use the mean with the span floored.
pub const RATE_MIN_SPAN_S: f64 = 0.25;
/// Seconds between the prompt-reading lines.
pub const READ_PRINT_EVERY: f64 = 5.0;
/// Seconds between the live lines.
pub const LIVE_EVERY_S: f64 = 2.0;
/// Seconds of generation before the live line shows a slot's rate.
pub const LIVE_MIN_S: f64 = 0.5;
/// A reply of fewer tokens shows no wall-clock rate.
pub const MIN_RATE_TOKENS: i64 = 16;
/// A prompt read of fewer newly read tokens shows its time, not a rate.
pub const MIN_PP_RATE_TOKENS: i64 = 512;

// ─── Python string/number semantics helpers ──────────────────────────────────

/// Python's `round(x, places)`: correctly rounded, ties to even — via the decimal formatting Python's
/// round uses, parsed back.
pub(crate) fn py_round(x: f64, places: usize) -> f64 {
    format!("{:.*}", places, x).parse().unwrap_or(x)
}

/// Python's `a or b` over optional numbers: `None`/`0` are falsy, so the fallback answers.
fn py_or(a: Option<i64>, b: Option<i64>) -> Option<i64> {
    match a {
        Some(v) if v != 0 => Some(v),
        _ => b,
    }
}

/// Python's `{value!r}` for the ValueError's message: strings quoted, floats as repr, `True`/`False`/`None`.
fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => format!("'{}'", s),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Null => "None".to_string(),
        other => other.to_string(),
    }
}

// ─── Outcome and RamShort ────────────────────────────────────────────────────

/// A refusal's status (still comparable to its plain status string: "busy", "no ram", ...) with its reason
/// and numbers, which the HTTP body carries: `reason` text and `fields` (e.g. ram_free_mib, state_mib,
/// keep_mib). Python's `Outcome(str)`.
#[derive(Debug, Clone)]
pub struct Outcome {
    pub status: String,
    pub reason: Option<String>,
    pub fields: Map<String, Value>,
}

impl Outcome {
    pub fn new(status: &str, reason: Option<&str>, fields: Map<String, Value>) -> Self {
        Self {
            status: status.to_string(),
            reason: reason.map(|r| r.to_string()),
            fields,
        }
    }
}

impl PartialEq<str> for Outcome {
    fn eq(&self, other: &str) -> bool {
        self.status == other
    }
}

impl PartialEq<&str> for Outcome {
    fn eq(&self, other: &&str) -> bool {
        self.status == *other
    }
}

impl std::fmt::Display for Outcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.status)
    }
}

/// The RAM check's refusal to hold a sleeping engine's GPU state: the message and the numbers in `fields`
/// (Python's `RamShort(ValueError)`).
#[derive(Debug, Clone, PartialEq)]
pub struct RamShort {
    pub free_mib: i64,
    pub state_mib: i64,
    pub keep_mib: i64,
    pub floor: bool,
}

impl RamShort {
    pub fn new(free_mib: i64, state_mib: i64, keep_mib: i64, floor: bool) -> Self {
        Self { free_mib, state_mib, keep_mib, floor }
    }

    /// The refusal's numbers (Python's `.fields`): ram_free_mib, state_mib, keep_mib.
    pub fn fields(&self) -> Map<String, Value> {
        let mut fields = Map::new();
        fields.insert("ram_free_mib".into(), Value::from(self.free_mib));
        fields.insert("state_mib".into(), Value::from(self.state_mib));
        fields.insert("keep_mib".into(), Value::from(self.keep_mib));
        fields
    }
}

impl std::fmt::Display for RamShort {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let article = if self.floor { "the " } else { "" };
        let floor_word = if self.floor { "floor " } else { "" };
        write!(
            f,
            "RAM: {} MiB free, {} MiB of GPU state to hold and {}{} MiB {}to keep",
            self.free_mib, self.state_mib, article, self.keep_mib, floor_word
        )
    }
}

// ─── The pure readers ────────────────────────────────────────────────────────

/// Prompt tokens a request got through: all, unless the DONE line shows a cancel mid-read (reused + read).
pub fn prompt_tokens_seen(prompt_tokens: i64, last: &RunStats) -> i64 {
    let read = last.prompt_read;
    if read.is_none() || last.finish.as_deref() != Some("cancel") {
        return prompt_tokens;
    }
    prompt_tokens.min(last.reused.unwrap_or(0) + read.unwrap_or(0))
}

/// The experts only the file holds, from the engine's INFO words: {experts, total, bytes}, `None` when none
/// are. The raw `spill_*` words leave the engine block either way (Python's `info.pop`).
pub fn spill_of(info: &mut Map<String, Value>) -> Option<Map<String, Value>> {
    let mut words = Map::new();
    for key in ["experts", "total", "bytes"] {
        let taken = info.remove(&format!("spill_{key}"));
        words.insert(key.to_string(), taken.unwrap_or(Value::Null));
    }
    let experts = words.get("experts")?;
    match experts.as_i64() {
        Some(n) if n > 0 => Some(words),
        _ => None,
    }
}

/// A slot as the console names it: s1, s2, ...
pub fn slot_tag(slot: Option<usize>) -> String {
    match slot {
        None => "s?".to_string(),
        Some(s) => format!("s{}", s + 1),
    }
}

/// Python's `_refuse_images`: a request refused for its images — the client gets the 400, the log says
/// why. The `Err` carries the reason (Python's `ValueError(why)`); the caller propagates it with
/// `return refuse_images(why);` (or `?`), so the print and the raise stay one call.
pub fn refuse_images<T>(why: &str) -> Result<T, String> {
    println!("[server] error: {why}");
    Err(why.to_string())
}

/// The character index of `needle` in `haystack` at or after `start`, as Python's `str.find` (a character
/// index), or `None`. Python's `find` reports an empty needle at `start`.
fn find_chars(haystack: &[char], needle: &[char], start: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(start.min(haystack.len()));
    }
    if needle.len() > haystack.len() {
        return None;
    }
    (start..=haystack.len() - needle.len()).find(|&i| haystack[i..i + needle.len()] == *needle)
}

/// Python's `ServicePrompt._splice_videos`: each of the template's video markers replaced by its video's
/// text, in order; the plain spans and cuts after each move with it. A marker inside message text is plain
/// text, not a video's (`render_text` marked it), so only markers outside a `plain` range are counted.
/// Python reads the marker off `self.dialect.video_marker`; here it is a parameter, making the function
/// pure. Offsets are character indices, as Python's `str` offsets and `render_text`'s spans are.
pub fn splice_videos(
    marker: &str,
    prompt: &str,
    plain: &[(usize, usize)],
    cuts: &[usize],
    videos: &[String],
) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), String> {
    let chars: Vec<char> = prompt.chars().collect();
    let mark: Vec<char> = marker.chars().collect();
    let mut found: Vec<usize> = Vec::new();
    let mut at = 0usize;
    // Python: `while (j := prompt.find(marker, at)) >= 0`.
    while let Some(j) = find_chars(&chars, &mark, at) {
        // A marker overlapping a plain range is message text, not a video's.
        if !plain.iter().any(|&(a, b)| a < j + mark.len() && j < b) {
            found.push(j);
        }
        at = j + 1;
    }
    if found.len() != videos.len() {
        return refuse_images("the prompt and its videos do not match");
    }
    let mut out: Vec<char> = Vec::new();
    let mut at = 0usize;
    for (j, text) in found.iter().zip(videos.iter()) {
        out.extend_from_slice(&chars[at..*j]);
        out.extend(text.chars());
        at = j + mark.len();
    }
    out.extend_from_slice(&chars[at..]);
    // Each replacement grows the prompt by its text's length minus the marker's; every offset after a
    // marker moves by the total growth of the markers before it.
    let growth: Vec<(usize, isize)> = found
        .iter()
        .zip(videos.iter())
        .map(|(&j, text)| (j, text.chars().count() as isize - mark.len() as isize))
        .collect();
    let moved = |x: usize| -> isize {
        x as isize + growth.iter().filter(|&&(j, _)| j < x).map(|&(_, d)| d).sum::<isize>()
    };
    let plain: Vec<(usize, usize)> = plain
        .iter()
        .map(|&(a, b)| {
            let ma = moved(a);
            (ma as usize, (b as isize + ma - a as isize) as usize)
        })
        .collect();
    let cuts: Vec<usize> = cuts.iter().map(|&c| moved(c) as usize).collect();
    Ok((out.into_iter().collect(), plain, cuts))
}

// ─── The request's timings and closing log line ──────────────────────────────

/// A request's `timings` in llama.cpp's names (Python's `request_timings` result dict). The `Option`s model
/// both "key absent" and "key present but None" exactly as the Python dict does: `read_ms`/`read_per_second`
/// are absent unless the engine reported a read time; `decode_windows` absent without windows; the draft
/// counts absent without `drafts_offered`; `prompt_per_token_ms`/`prompt_per_second`/`predicted_*` are
/// always keys, with `None` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Timings {
    pub cache_n: i64,
    pub prompt_n: i64,
    pub prompt_ms: f64,
    pub prompt_per_token_ms: Option<f64>,
    pub prompt_per_second: Option<f64>,
    pub predicted_n: i64,
    pub predicted_ms: f64,
    pub predicted_per_token_ms: Option<f64>,
    pub predicted_per_second: Option<f64>,
    pub read_ms: Option<f64>,
    pub read_per_second: Option<f64>,
    /// (decode_windows, decode_window_tokens).
    pub decode_windows: Option<(i64, i64)>,
    pub draft_n: Option<i64>,
    pub draft_n_accepted: Option<i64>,
}

/// A request's `timings` in llama.cpp's names from the engine's DONE figures; `None` without an engine
/// clock (Python's `request_timings`). `windows`/`window_tokens` are the request's window tallies (0: none).
pub fn request_timings(prompt_tokens: i64, generated: i64, last: &RunStats, windows: i64, window_tokens: i64) -> Option<Timings> {
    let prompt_ms = last.prompt_ms?; // Python: `if last.get("prompt_ms") is None: return None`
    let cache_n = last.reused.unwrap_or(0);
    let prompt_n = (prompt_tokens - cache_n).max(0);
    let decode_ms = last.decode_ms.unwrap_or(0.0);
    // The engine's count gives the rate (Python's `int(last.get("generated") or generated)`).
    let decoded = last.generated.filter(|g| *g != 0).unwrap_or(generated);
    let read_ms = last.read_ms;
    // The rate's numerator: the tokens read by exactly the runs whose times sum into read_ms — the merged
    // request figure (`read_n`), or, in a line no merge touched, the last run's own `prompt_read`, which
    // pairs with its own `read_ms`.
    let read_n = last.read_n.unwrap_or_else(|| last.prompt_read.unwrap_or(0));
    Some(Timings {
        cache_n,
        prompt_n,
        prompt_ms: py_round(prompt_ms, 1),
        prompt_per_token_ms: if prompt_n != 0 { Some(py_round(prompt_ms / prompt_n as f64, 3)) } else { None },
        prompt_per_second: if prompt_n != 0 && prompt_ms > 0.0 {
            Some(py_round(prompt_n as f64 / (prompt_ms / 1000.0), 1))
        } else {
            None
        },
        predicted_n: generated,
        predicted_ms: py_round(decode_ms, 1),
        predicted_per_token_ms: if decoded != 0 { Some(py_round(decode_ms / decoded as f64, 3)) } else { None },
        predicted_per_second: if decoded != 0 && decode_ms > 0.0 {
            Some(py_round(decoded as f64 / (decode_ms / 1000.0), 1))
        } else {
            None
        },
        // The net read only when the engine reported it, over the tokens those same runs read (never the reused ones).
        read_ms: read_ms.map(|ms| py_round(ms, 1)),
        read_per_second: read_ms.and_then(|ms| {
            if read_n != 0 && ms > 0.0 {
                Some(py_round(read_n as f64 / (ms / 1000.0), 1))
            } else {
                None
            }
        }),
        decode_windows: if windows != 0 { Some((windows, window_tokens)) } else { None },
        // Draft counts only when reported.
        draft_n: last.drafts_offered,
        draft_n_accepted: last.drafts_accepted,
    })
}

/// The request's closing log line: slot, prompt (total, cached, read time, read rate), reply (count, rate,
/// drafts accepted, tokens per window), time to the first token, end, expert cache hit and PCIe share.
/// `timings` is `request_timings`'s answer; `None` when the engine gave no clock (Python's `done_line`).
#[allow(clippy::too_many_arguments)]
pub fn done_line(
    slot: Option<usize>,
    prompt_total: i64,
    generated: i64,
    finish: &str,
    cancelled: bool,
    timings: Option<&Timings>,
    ttft: Option<f64>,
    wall_rate: f64,
    dl: Option<f64>,
    hit: Option<f64>,
    pcie: Option<f64>,
    ssd: Option<f64>,
) -> String {
    let t = timings;
    // The cached figure an absent timings dict reports as 0 (Python's `t.get('cache_n') or 0` on `{}`).
    let cache_n = t.map(|t| t.cache_n).unwrap_or(0);
    let mut pp = format!("pp={prompt_total}/{cache_n}c");
    if let Some(t) = t {
        pp += &format!(" {:.1}s", t.prompt_ms / 1000.0);
        if t.prompt_n >= MIN_PP_RATE_TOKENS && t.prompt_per_second.map_or(false, |r| r != 0.0) {
            pp += &format!(" {:.0}t/s", t.prompt_per_second.unwrap_or(0.0));
        }
    }
    // The rate: the engine's predicted rate, else the wall rate once the reply is big enough to mean it.
    let rate = t
        .and_then(|t| t.predicted_per_second)
        .filter(|r| *r != 0.0)
        .unwrap_or_else(|| if generated >= MIN_RATE_TOKENS { wall_rate } else { 0.0 });
    let mut tg = format!("tg={generated}");
    if generated != 0 && rate != 0.0 {
        tg += &format!(" {rate:.1}t/s");
    }
    if let Some(draft_n) = t.and_then(|t| t.draft_n).filter(|n| *n != 0) {
        let accepted = t.and_then(|t| t.draft_n_accepted).unwrap_or(0);
        tg += &format!(" acc={:.0}%", accepted as f64 / draft_n as f64 * 100.0);
        if let Some(dl) = dl {
            tg += &format!(" dl={dl:.1}");
        }
    }
    let mut groups = vec![pp, tg];
    if let Some(ttft) = ttft {
        groups.push(format!("ttft={ttft:.1}s"));
    }
    groups.push(format!(
        "end={}",
        if cancelled || finish == "cancel" { "cancelled" } else { finish }
    ));
    if let Some(hit) = hit {
        groups.push(format!("hit={:.1}%", hit * 100.0));
    }
    if let Some(pcie) = pcie {
        groups.push(format!("pcie={:.1}%", pcie * 100.0));
    }
    if let Some(ssd) = ssd {
        groups.push(format!("ssd={:.1}%", ssd * 100.0));
    }
    format!("[server] {} done  {}", slot_tag(slot), groups.join("  "))
}

// ─── The pass's effective cap and remaining room ─────────────────────────────

/// Effective pass cap, remaining physical room, and whether the pass reached its cap (Python's
/// `pass_effective`). `fresh_last` is the engine's `last` when this pass rebound it (Python's
/// `run_last is not pass_last0`; the caller compares `RunState::last_gen`), `pp` is the engine's
/// `prompt_progress()`, `ctx_now` the engine's `max_context or known_ctx`.
#[allow(clippy::too_many_arguments)]
pub fn pass_effective(
    fresh_last: Option<&RunStats>,
    pp: &ProgressState,
    ctx_now: i64,
    cap: i64,
    max_new: i64,
    n: i64,
    seg_len: i64,
    rest_of_ctx: bool,
    drained: bool,
    live: bool,
) -> (i64, i64, bool) {
    let last_cap = fresh_last.and_then(|l| l.effective_cap);
    let last_prompt = fresh_last.and_then(|l| l.effective_prompt);
    // The live figures come first while a pass runs; the recorded ones otherwise.
    let eff_cap = if live { py_or(pp.cap, last_cap) } else { py_or(last_cap, pp.cap) };
    let eff_prompt = if live { py_or(pp.prompt, last_prompt) } else { py_or(last_prompt, pp.prompt) };
    let pass_cap = match eff_cap {
        Some(v) if v > 0 => cap.min(v),
        _ => cap,
    };
    let mut room_left = max_new - n;
    if pass_cap < cap {
        room_left = room_left.min(pass_cap - seg_len);
    }
    if rest_of_ctx && eff_prompt.map_or(false, |v| v != 0) && ctx_now > 0 {
        room_left = room_left.min(ctx_now - CTX_SLACK - eff_prompt.unwrap_or(0) - seg_len);
    }
    let room_left = room_left.max(0);
    let hit_cap = room_left == 0
        || (drained && fresh_last.map_or(false, |l| l.finish.as_deref() == Some("length")));
    (pass_cap, room_left, hit_cap)
}

// ─── The budgets ─────────────────────────────────────────────────────────────

/// The answer reserve when thinking: `"auto"` or a fixed token count (0: none) (Python's `answer_room`).
#[derive(Debug, Clone, PartialEq)]
pub enum AnswerRoom {
    Auto,
    Tokens(i64),
}

impl AnswerRoom {
    /// The label the server's log line prints for this setting.
    pub fn label(&self) -> String {
        match self {
            AnswerRoom::Auto => "auto".to_string(),
            AnswerRoom::Tokens(n) => n.to_string(),
        }
    }
}

/// The request's thinking budget in tokens, or `None` (0 or less: none); `Err` for a non-integer
/// (Python's `reasoning_budget`). Several fields: `reasoning_budget_tokens`, `thinking_budget_tokens`,
/// llama.cpp's `reasoning_budget` (-1: no cap; 0 also turns thinking off), then Anthropic's
/// `thinking.budget_tokens`. `default_budget` is the server's `reasoning_budget_tokens`.
pub fn reasoning_budget(req: &Value, default_budget: i64, use_default: bool) -> Result<Option<i64>, String> {
    let get = |key: &str| req.get(key).filter(|v| !v.is_null());
    let mut value = get("reasoning_budget_tokens")
        .or_else(|| get("thinking_budget_tokens"))
        .or_else(|| get("reasoning_budget"));
    if value.is_none() {
        // Anthropic's, which also names a level by its size.
        if let Some(thinking) = req.get("thinking").filter(|v| v.is_object()) {
            value = thinking.get("budget_tokens").filter(|v| !v.is_null());
        }
    }
    let value = match value {
        Some(v) => v.clone(),
        None => {
            if !use_default {
                return Ok(None);
            }
            Value::from(default_budget)
        }
    };
    // A float that names a whole number is that number (Python's `value.is_integer()`).
    let as_whole = match &value {
        Value::Bool(_) => None, // Python's `isinstance(value, bool)` guard rejects bools first.
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|f| f.is_finite() && f.fract() == 0.0)
                .map(|f| f as i64)
        }),
        _ => None,
    };
    match as_whole {
        Some(v) => Ok(if v > 0 { Some(v) } else { None }),
        None => Err(format!(
            "reasoning_budget_tokens: expected a whole number (0 = none), not {}",
            py_repr(&value)
        )),
    }
}

/// The request's sampling with the server's defaults in the fields it leaves out. A greedy request
/// (temperature 0) takes no default penalty: its own penalties stay, a preset's would still move its
/// argmax (Python's `with_defaults`). `None` sampling answers `Value::Null` (Python's `None`).
pub fn with_defaults(sampling: Option<&Value>, sampling_defaults: &Map<String, Value>) -> Value {
    if sampling_defaults.is_empty() {
        return sampling.cloned().unwrap_or(Value::Null);
    }
    let mut req_values = Map::new();
    if let Some(Value::Object(obj)) = sampling {
        for (k, v) in obj {
            if !v.is_null() {
                req_values.insert(k.clone(), v.clone());
            }
        }
    }
    let mut defaults = sampling_defaults.clone();
    let greedy = req_values
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map_or(false, |t| t == 0.0);
    if greedy {
        for key in GREEDY_DROPS {
            defaults.remove(key);
        }
    }
    let mut out = defaults;
    out.extend(req_values);
    Value::Object(out)
}

/// The tokens of a thinking reply's cap `max_new` kept for its answer (0: none) (Python's `answer_reserve`).
pub fn answer_reserve(room: &AnswerRoom, max_new: i64) -> i64 {
    match room {
        AnswerRoom::Auto => {
            if max_new < ANSWER_ROOM_MIN_CAP {
                return 0;
            }
            // Thinking leaves the answer max(512, cap // 4) tokens, at most half the cap.
            ANSWER_RESERVE_MIN
                .max(max_new.div_euclid(4))
                .min(max_new.div_euclid(2))
        }
        AnswerRoom::Tokens(n) => {
            if *n > 0 {
                (*n).min(max_new - 1) // thinking keeps at least one token
            } else {
                0
            }
        }
    }
}

/// Limit thinking to leave answer space; an explicit non-positive request budget opts out. The wrap-up
/// written at the limit is the thinking's: it comes out of the thinking's share, so the answer keeps its
/// whole reserve (Python's `answer_budget`). `reserve`/`wrap_up_fits`/`wrap_up_cost` are the service's
/// computed answers (its tokenizer and dialect decide the last two); `room_label` is the answer-room
/// setting as the log line prints it.
pub fn answer_budget(
    req: &Value,
    max_new: i64,
    budget: Option<i64>,
    reserve: i64,
    wrap_up_fits: bool,
    wrap_up_cost: i64,
    room_label: &str,
) -> Result<Option<i64>, String> {
    if reserve == 0 {
        return Ok(budget);
    }
    let request_budget = reasoning_budget(req, 0, false)?;
    // An explicit field (even 0: opt out) with no positive budget means the request chose its own.
    let explicit = ["reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"]
        .iter()
        .any(|k| req.get(*k).map_or(false, |v| !v.is_null()))
        || req
            .get("thinking")
            .map_or(false, |t| t.is_object() && t.get("budget_tokens").map_or(false, |v| !v.is_null()));
    if explicit && request_budget.is_none() {
        return Ok(budget);
    }
    let mut room = max_new - reserve;
    if wrap_up_fits {
        room -= wrap_up_cost;
    }
    if budget.map_or(true, |b| b > room) {
        println!("[server] thinking budget {room} tokens, output cap {max_new} (answer-room {room_label})");
        return Ok(Some(room));
    }
    Ok(budget)
}

// ─── Stateful ServiceCore (Python's `service_core.ServiceCore` class) ─────────
//
// The service's state: what it is built with, the loaded model's properties, the saved totals, the
// budgets. The other service mixins (ServicePrompt, ServiceTurn, ServiceLoad, ...) read and write these
// fields and land with the router/service port; this is the foundation they compose on. Python's
// `ServiceCore` is a mixin composed into `Service` (nine bases share one `self`); in Rust the state is
// one struct and the mixins become further `impl` blocks once ported.
//
// Python duck-types the engine, the tokenizer and the template off `self`. The seams here:
// - the engine is read through [`EngineFacts`] (its `getattr` defaults become trait defaults);
// - the tokenizer is [`CoreTokenizer`] (Python's `tok.encode(text, parse_special=...)`);
// - the dialect is a `Box<dyn Dialect>`, chosen by `dialect_for` exactly as Python's is.
// The cached model properties (`marks`/`stop_ids`/`literals`) take `&mut self` because Python relies on
// the GIL for their lazy caching; the composing `Service` will hold this behind interior mutability.
//
// Deviations, all noted at the site: `model_entry` (needs ServicePrompt's `reasoning_entry`/`video_on`),
// the `Monitor`, the `template`/`vision` fields and the runtime state (FIFO, VRAM queue, live requests,
// history, rate windows, Prometheus stats) land with the router/service port.

/// The tokenizer ServiceCore's model properties use: Python's `tok.encode(text, parse_special=..., plain=...,
/// cuts=...)`. Python duck-types it; [`ByteTokenizer`] and the real `Tokenizer` stand in for it. `plain` lists
/// (start, end) CHARACTER spans kept as ordinary text and `cuts` are CHARACTER offsets where pre-tokenizing
/// starts afresh; empty spans are the plain `tok.encode(text, parse_special=...)` call.
pub trait CoreTokenizer: Clone + Send + Sync {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], cuts: &[usize]) -> Vec<u32>;
}

/// The object-safe encode view of [`CoreTokenizer`]: the same `encode` without the `Clone` supertrait,
/// which is what keeps `CoreTokenizer` out of a vtable. A `dyn Dialect` method that needs the service's
/// tokenizer — [`Dialect::image_ids`](crate::dialect::Dialect::image_ids) — takes this instead, so a
/// `ServiceCore` whose tokenizer is generic can hand it `&self.tok`; every `CoreTokenizer` is an
/// `EncodeView`, forwarded by the blanket impl below.
pub trait EncodeView {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], cuts: &[usize]) -> Vec<u32>;
}

impl<T: CoreTokenizer + ?Sized> EncodeView for T {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], cuts: &[usize]) -> Vec<u32> {
        CoreTokenizer::encode(self, text, parse_special, plain, cuts)
    }
}

impl CoreTokenizer for ByteTokenizer {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], _cuts: &[usize]) -> Vec<u32> {
        // Python's `ByteTokenizer.encode` takes `cuts`, but they change nothing for a byte tokenizer.
        self.encode(text, parse_special, plain)
    }
}

/// The raw path's encode view of the byte stand-in: a raw prompt's `PromptText` holds a boxed
/// [`PromptTokenizer`](crate::prompt::PromptTokenizer), and the service builds that `PromptText` from
/// its own tokenizer, so the byte tokenizer implements the prompt seam as well. The `plain`/`cuts`
/// character spans narrow from the `i64` the prompt seam reads to the `usize` the byte encode takes;
/// `cuts` change nothing for a byte tokenizer, as above.
impl crate::prompt::PromptTokenizer for ByteTokenizer {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(i64, i64)], _cuts: &[i64]) -> Vec<u32> {
        let plain: Vec<(usize, usize)> = plain.iter().map(|&(a, b)| (a as usize, b as usize)).collect();
        self.encode(text, parse_special, &plain)
    }
}

/// The engine facts ServiceCore reads. Python reads these off the engine with `getattr` defaults; the
/// defaults here are those. `alive` returns `None` when the engine has no `alive` attribute (Python's
/// `hasattr(engine, "alive")`), which makes [`ServiceCore::loaded`] true.
pub trait EngineFacts: Send + Sync {
    fn max_context(&self) -> u64;
    fn alive(&self) -> Option<bool> {
        None
    }
    fn model_path(&self) -> Option<String> {
        None
    }
    /// The engine's `last` figures after its most recent DONE (Python's `getattr(engine, "last",
    /// None)`); `None` when the engine has no `last` or has not completed a run. The request
    /// accounting reads it to count each pass.
    fn last(&self) -> Option<RunState> {
        None
    }
    /// The engine process's generation (Python's `getattr(engine, "gen", ...)`): a best belongs to the
    /// engine that made it, so a restarted engine starts its own book. `None` when the engine has no
    /// `gen` attribute.
    fn gen(&self) -> Option<i64> {
        None
    }
    /// The engine's slot count (Python's `getattr(engine, "batch", 0)`): the slots a request can hold.
    fn batch(&self) -> u64 {
        0
    }
    /// The engine's own admission-queue depth (Python's `queue_depth()` callable): the requests
    /// waiting for a slot inside the engine. `None`: the engine has no such callable (Python's
    /// `getattr(self.engine, "queue_depth", None)`).
    fn queue_depth(&self) -> Option<i64> {
        None
    }
    /// The engine's mean prefill speed over newly read tokens, excluding the cached prefix (Python's
    /// `prefill_tok_s_mean`). `None`: the engine has not stated one.
    fn prefill_tok_s_mean(&self) -> Option<f64> {
        None
    }
    /// This thread's prompt-read state (Python's `engine.prompt_progress()`: the `tl.state` dict the
    /// PP/PL/RESUME lines fill). `None`: the engine has no such callable.
    fn prompt_progress(&self) -> Option<ProgressState> {
        None
    }
    /// The context the engine states when it has not stated `max_context` (Python's
    /// `getattr(engine, "known_ctx", 0)`); the settle and the rest-of-context checks read
    /// `max_context or known_ctx`.
    fn known_ctx(&self) -> u64 {
        0
    }
    /// Python's `getattr(engine, "takes_text", False)` (`service_prompt.py:300`): whether the engine
    /// tokenizes a text prompt itself (its `INFO text_prompt` fact). A text-only prompt is sent to the
    /// engine as text only when this is true; otherwise even a text prompt is encoded to ids here (the
    /// media path). The default is false — an engine that does not answer the seam takes ids only.
    fn takes_text(&self) -> bool {
        false
    }
    /// Python's `getattr(engine, "starting", False)` (`service_prompt.py:267`): the engine is
    /// starting (a restart is under way), so it has no context size to plan a prompt with yet. A
    /// prompt prepared meanwhile gets Python's `EngineStarting` (a retryable 503). The default is
    /// false — an engine that does not answer the seam is never mid-start.
    fn starting(&self) -> bool {
        false
    }
    /// The engine's info dict (Python's `getattr(engine, "info", None)`): the slot/logit-bias
    /// capabilities the reasoning ban checks. `None`: the engine has no `info` attribute.
    fn info(&self) -> Option<Map<String, Value>> {
        None
    }
    // ─── the model lifecycle commands (the Python `EngineControl` surface `service_load` drives) ───
    // Python reaches each as `getattr(engine, ...)`, so every one defaults to "the engine cannot /
    // is not". These are the mutating counterpart to the facts above; the production `impl` lands
    // with p4-engine-control. Each `Err` is the Python exception the command raises.

    /// Python's `getattr(engine, "asleep", False)`: the engine gave its VRAM back and is parked.
    fn asleep(&self) -> bool {
        false
    }
    /// Python's `engine.restart(tries=...)`: start it again; `None` tries is Python's argument-less
    /// `restart()` (the engine's own default). `Err` is Python's `EngineStartError`.
    fn restart(&self, _tries: Option<i64>) -> Result<(), ServerFailure> {
        Ok(())
    }
    /// Python's `engine.reap()`: collect a child that ended but still holds GPU/RAM. `Err` is Python's
    /// `EngineStuck` (it is genuinely still exiting).
    fn reap(&self) -> Result<(), ServerFailure> {
        Ok(())
    }
    /// Python's `engine.wake(vram_check=...)`: restore a sleeping engine. `vram_check` asks the
    /// service whether the VRAM the engine's state needs is free again on each card (`gpu -> MiB`);
    /// `Some(who)` is "not free, here is who holds it". `Err(WakeBlocked)` is Python's `WakeBlocked`;
    /// any other `Err` stands in for Python's `(ValueError, EngineDied)`, both of which make the
    /// caller load the engine again.
    fn wake(&self, _vram_check: &dyn Fn(Option<&HashMap<u32, u64>>) -> Option<String>) -> Result<(), ServerFailure> {
        Ok(())
    }
    /// Python's `engine.restore_s`: the seconds the driver's state restore took.
    fn restore_s(&self) -> f64 {
        0.0
    }
    /// Python's `engine.vram(reserve_mib)`: reapply a VRAM reserve. `Err` is Python's
    /// `(ValueError, EngineDied)`.
    fn apply_vram_reserve(&self, _reserve_mib: i64) -> Result<(), ServerFailure> {
        Ok(())
    }
    /// Python's `engine.death_note()`: why the engine last ended, "" when unknown.
    fn death_note(&self) -> String {
        String::new()
    }
    /// Python's `engine.log_path`: the engine's log, None when unknown.
    fn log_path(&self) -> Option<String> {
        None
    }
    /// Python's `engine.exit_code`: the exit code of an engine that ended, None while it runs or unknown.
    fn exit_code(&self) -> Option<i64> {
        None
    }
    /// Python's `getattr(engine, "unloaded", False)`: the engine was explicitly unloaded, not crashed.
    fn unloaded(&self) -> bool {
        false
    }
    /// Python's `engine.load_status`: the running load's progress from the engine's log, None when
    /// unknown.
    fn load_status(&self) -> Option<Map<String, Value>> {
        None
    }
    // ─── the engine's control commands (Python's engine `can_sleep`/`sleep`/`trim`/`trace`/
    // ─── `clear_cache`/`vram`/`unload`/`discard`/`close`/`held_mib`/`pid`) ───
    // Python reaches these with `hasattr(engine, ...)` and raises `ValueError` for an engine without
    // the command; the defaults here are those. The `supports_*` booleans are the `hasattr` reads the
    // service makes BEFORE its own load/asleep/busy checks (Python's check order stands: an engine
    // without the command refuses before the service reads its state); the command seams themselves
    // answer the engine's figures, or the refusal/timeout/death the control endpoints map. The
    // production engine implements them over its command channel.

    /// Python's `engine.can_sleep`: whether this engine can be slept at all. The default says no —
    /// an engine that does not answer the seam keeps the "cannot sleep" behaviour.
    fn can_sleep(&self) -> bool {
        false
    }
    /// Python's `engine.sleep(ram_check=...)`: the SLEEP command (the expert cache's VRAM back), then
    /// the driver moves the rest of the GPU state to host memory and releases the VRAM. `ram_check`,
    /// asked once the cache is down, says why the rest would not fit in RAM (`Ok(())`: it fits); on
    /// `Err` the engine wakes itself back and returns the refusal, keeping the engine as it was. The
    /// default refuses — `can_sleep` says no by default too, so an engine that does not answer the
    /// seam never reaches it.
    fn sleep(&self, _ram_check: &dyn Fn() -> Result<(), ControlFailure>) -> Result<(), ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine has no sleep command".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "trim")`: the service reads it before its own load/asleep checks.
    fn supports_trim(&self) -> bool {
        false
    }
    /// Python's `engine.trim()`: parked and live conversations go to the disk tier and the engine
    /// gives back the RAM it can; the answer carries its `before_mib`/`after_mib` free-RAM figures.
    fn trim(&self) -> Result<Map<String, Value>, ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine cannot trim its memory".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "trace")`: the service reads it before calling the engine.
    fn supports_trace(&self) -> bool {
        false
    }
    /// Python's `engine.trace()`: the flight recorder dump's answer, `{"path": the file}`.
    fn trace(&self) -> Result<Map<String, Value>, ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine cannot dump a trace".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "clear_cache")`: the service reads it after its loaded/asleep checks.
    fn supports_clear_cache(&self) -> bool {
        false
    }
    /// Python's `engine.clear_cache()`: the conversation cache's emptied figures.
    fn clear_cache(&self) -> Result<Map<String, Value>, ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine has no conversation cache".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "vram")`: the service reads it before queueing a resize.
    fn supports_vram(&self) -> bool {
        false
    }
    /// Python's `engine.vram(reserve_mib)`: resize the expert cache to leave `reserve_mib` free
    /// (None: the starting reserve); the answer is the engine's figures.
    fn vram(&self, _reserve_mib: Option<i64>) -> Result<Map<String, Value>, ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine cannot resize its VRAM use".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "unload")`: the unload path reads it before taking the turn.
    fn supports_unload(&self) -> bool {
        false
    }
    /// Python's `hasattr(engine, "restart")` (`process.py:660`): an engine that can be restarted
    /// reloads the model by itself, so the console's `/props` reports `models_autoload`. The
    /// default is false — an engine that does not report a `restart` does not autoload.
    fn supports_restart(&self) -> bool {
        false
    }
    /// Python's `engine.unload()`: release a loaded engine's resources without restarting it. The
    /// `Err` is the engine's own answer (`EngineStuck` stands in for Python's `close` failing).
    fn unload(&self) -> Result<(), ServerFailure> {
        Err(ServerFailure::EngineStuck(
            "this engine has no unload command".to_string(),
        ))
    }
    /// Python's `engine.discard()`: release a parked engine's resources. The default is a no-op —
    /// an engine that does not answer the seam keeps the state the park left behind, which the
    /// router's swap teardown tolerates.
    fn discard(&self) -> Result<(), String> {
        Ok(())
    }
    /// Python's `engine.close()`: stop the engine process. The default is a no-op, like `discard`.
    fn close(&self) -> Result<(), String> {
        Ok(())
    }
    /// Python's `engine.held_mib()`: the RAM the engine's process holds besides file-backed pages
    /// (anonymous + shared, from /proc/PID/status); None where that is unreadable.
    fn held_mib(&self) -> Option<i64> {
        None
    }
    /// Python's `engine.proc.pid` (via `engine.proc`): the engine process's PID, for the sleep's
    /// RAM check and the unload's accounting. None for an engine without a process.
    fn pid(&self) -> Option<u32> {
        None
    }
    // ─── the live progress reads (the `getattr(engine, ...)` figures the live line reports) ───
    // Python reaches each as `getattr(engine, ...)` and skips it when the engine does not carry it,
    // so every one defaults to "the engine does not report it". The production `impl` lands with
    // p4-engine-control.

    /// Python's `getattr(engine, "window_stats", None)` and its call: the running engine's windows
    /// and the tokens they hold, `(windows, tokens)`. `None`: the engine reports no windows.
    fn window_stats(&self) -> Option<(i64, i64)> {
        None
    }
    /// Python's `getattr(engine, "progress", None)`: the engine's `(read, total)` of the prompt it is
    /// reading — the last PP/PL line of any request. `None`: the engine reports no progress.
    fn progress(&self) -> Option<(i64, i64)> {
        None
    }

    // ─── the status port's engine reads (service_status.py's `getattr` figures) ───
    // Python reaches each as `getattr(engine, ...)` and degrades when the engine does not carry it,
    // so every one defaults to "the engine does not report it". The production `impl` lands with
    // p4-engine-control; until then a scripted double drives them.

    /// Python's `getattr(engine, "slot_view", None)` call (`engine/process_slots.py:488`): the
    /// engine's own view of its slots, one row per slot — `{"owner": thread_id_or_None, "held":
    /// tokens}`. `slot_table` matches each running request's thread ([`RequestStatus::thread`])
    /// against `owner` to decide which slot it holds; `_engine_slots` ignores the view unless its
    /// length equals the slot total. `None`: the engine has no such callable.
    fn slot_view(&self) -> Option<Vec<SlotView>> {
        None
    }
    /// Python's `getattr(engine, "get_slot_drafts", None)` call (`engine/process.py:866`): each
    /// slot's draft counts `(accepted, offered, time)` for the request that last ran in it. Python
    /// falls back to the engine's `slot_drafts` attribute when the callable is absent
    /// (`engine/process.py:145`); that fallback is the production `impl`'s business, so the seam
    /// states one answer or none. `None`: the engine reports no drafts.
    fn get_slot_drafts(&self) -> Option<HashMap<usize, (Option<i64>, Option<i64>, f64)>> {
        None
    }
    /// Python's `engine.console` (`engine/process.py:172`): the console the slot table, the metrics
    /// and the Prometheus snapshot read their per-slot and per-expert figures from. `None`: the
    /// engine has no console — every figure they read from it degrades to null.
    fn console(&self) -> Option<Arc<ConsoleLines>> {
        None
    }
    /// Python's `getattr(engine, "conv_cfg", None)` (`engine/process.py:341`): the conversation's
    /// configured tier sizes, which the metrics' `conversation` block reports. `None`: the engine
    /// does not report one.
    fn conv_cfg(&self) -> Option<Map<String, Value>> {
        None
    }
    /// Python's `getattr(engine, "conversation", None)` (`engine/process.py:175`): the conversation's
    /// live figures, merged over `conv_cfg` in the metrics' `conversation` block. `None`: the engine
    /// does not report one.
    fn conversation(&self) -> Option<Map<String, Value>> {
        None
    }
    /// Python's `getattr(engine, "conversation_totals", None)` (`engine/process.py:176`): the
    /// restores and the tokens and milliseconds they saved, as the Prometheus snapshot reports them.
    /// `None`: the engine does not report totals.
    fn conversation_totals(&self) -> Option<ConversationTotals> {
        None
    }
    /// Python's `getattr(engine, "preempts", None)` (`engine/process_lines.py`'s [`PreemptClock`]):
    /// the preemption clock the Prometheus snapshot reads `seconds()` from, beside `info`'s
    /// `preemptions` count. `None`: the engine has no such clock.
    fn preempts(&self) -> Option<PreemptClock> {
        None
    }

    /// Python's `engine.generate(prompt, cap, sampling, cancel, embeddings=..., session=..., **more)`:
    /// drive one pass, yielding its tokens and heartbeats to `emit`. [`SoloFlow::Stop`] is the consumer
    /// closing the pass (Python's `gen.close()`: STOP the engine, then drain its lines to the DONE).
    /// The `Err` is the Python exception the generator raises — [`SoloFailure::Died`]/
    /// [`SoloFailure::Silent`] (the EngineDied family) or [`SoloFailure::Request`] (the engine's ERR
    /// line, a `ValueError`). The production `impl` lands with p4-engine-control (it bridges the
    /// engine to `engine_solo::generate_once`); until then a scripted double drives it, and the
    /// default is an engine that generates nothing and drains at once.
    fn generate(
        &self,
        _pass: &mut EnginePass<'_>,
        _emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        Ok(())
    }
}

/// A pass's prompt: text the engine tokenizes (a [`PromptText`]), or token ids. Python's `ids`
/// argument of `engine.generate`, which is one or the other; [`PromptText::add_ids`] and `__add__`
/// make a text prompt's continuation a plain id list, which [`PassPrompt::Ids`] then carries.
pub enum PassPrompt<'a> {
    /// A text prompt the engine tokenizes (Python's `PromptText`); the engine settles its count.
    Text(&'a mut PromptText),
    /// Token ids (Python's id list).
    Ids(&'a [u32]),
}

/// One engine pass's request — Python's `engine.generate(prompt, cap, pass_sampling, cancel,
/// embeddings=emb, session=session, **more)` arguments bundled. `stop_soon` is the answer-now
/// signal (Python's `soft`), `stamps` the request's timing stamps the engine fills with `admitted`,
/// and `pin_session` pins the request to its session's slot.
pub struct EnginePass<'a> {
    /// The prompt (Python's `prompt`): text or ids.
    pub prompt: PassPrompt<'a>,
    /// This pass's answer cap (Python's `cap`).
    pub cap: i64,
    /// The pass's sampling keys (Python's `pass_sampling or {}`); `None` sends no keys.
    pub sampling: Option<&'a Map<String, Value>>,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: &'a Arc<WakeEvent>,
    /// The answer-now signal (Python's `stop_soon`/`soft`); `None` when the engine takes none.
    pub stop_soon: Option<&'a Arc<WakeEvent>>,
    /// The embeddings file path (Python's `emb`); `Some` sends a `GENI` line.
    pub embeddings: Option<&'a str>,
    /// The session key (Python's `session`).
    pub session: Option<&'a str>,
    /// The request's timing stamps (Python's `stamps`); the engine sets `admitted`.
    pub stamps: Option<&'a mut HashMap<String, f64>>,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
}

/// Python's `load_kind`: what the running load is — loading weights from disk, or waking a parked
/// engine back into VRAM. The load's progress report branches on it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LoadKind {
    /// `load_kind == "weights"`: the engine is loading its model.
    #[default]
    Weights,
    /// `load_kind == "wake"`: a sleeping engine is being restored.
    Wake,
}

impl LoadKind {
    /// The string Python compares against (`"weights"` / `"wake"`).
    pub fn as_str(self) -> &'static str {
        match self {
            LoadKind::Weights => "weights",
            LoadKind::Wake => "wake",
        }
    }
}

/// Python's `ServiceCore`: the service's state. See the section note above for the seams and what is
/// deferred to the router/service port.
pub struct ServiceCore<T: CoreTokenizer + ControlSource + DetokSource> {
    // identity + construction (Python's `__init__`)
    pub model: String,
    pub tok: T,
    pub dialect: Box<dyn Dialect + Send + Sync>,
    pub sampling_defaults: Map<String, Value>,
    pub fit_max_tokens: bool,
    pub video_max_tokens: i64,
    pub grammar: bool,
    pub grammar_engine: bool,
    pub more_samplers: bool,
    pub gbnf_grammar: bool,
    // reasoning / budget configuration
    pub reasoning_budget_tokens: i64,
    pub reasoning_wrap_up_mode: String,
    pub answer_room: AnswerRoom,
    pub reasoning_effort: Option<String>,
    pub thinking_loop_tokens: i64,
    pub thinking_max_codeblocks: i64,
    pub force_call_on_reopen: bool,
    pub anthropic_think_unasked: bool,
    // totals + pricing
    pub totals: Map<String, Value>,
    pub totals_path: Option<PathBuf>,
    pub requests_done: i64,
    pub totals_since: f64,
    pub cost_input_per_million: f64,
    pub cost_output_per_million: f64,
    pub cost_cache_write_per_million: Option<f64>,
    pub cost_cache_hit_per_million: Option<f64>,
    pub totals_broken: bool,
    pub totals_warned: bool,
    // the lazily-cached model properties (Python's `_marks`/`_stop_ids`/`_literals`)
    marks: Option<HashMap<u32, String>>,
    stop_ids: Option<HashSet<u32>>,
    literals: Option<Vec<(String, String)>>,
    // the engine, read live through the seam
    pub(crate) engine: Arc<dyn EngineFacts>,
    // Python's `status_lock`: the Monitor and the totals save take it.
    pub status_lock: Arc<Mutex<()>>,
    // the model's chat template + the effort-end switch (Python's ServicePrompt `template`/`effort_end`);
    // `with_template` sets them and the render methods require a template.
    pub template: Option<ChatTemplate>,
    pub effort_end: bool,
    /// The vision engine (Python's `self.vision`): it reads and encodes a request's images and videos.
    /// `None` when the server was started without image input (`--vision off`), so a request carrying
    /// media is refused before rendering. A service touches it under one lock, one request at a time
    /// (hence [`Vision`]'s forced `Send`).
    pub vision: Option<Arc<Mutex<Vision>>>,
    /// The image sources a request may name (Python's `self.image_sources`, default `ImageSources()`):
    /// the data: URLs, local directories and remote hosts the encoder's `read`/`read_video` accept. A
    /// request's own connection policy is not on this seam yet, so the service's default answers.
    pub image_sources: crate::image_source::ImageSources,
    /// The bytes of images read and waiting for their turn to encode, across every request (Python's
    /// `images_waiting`, under `images_lock`); bounded by `IMAGE_WAITING_BYTES`, over which a request
    /// is told the model is busy rather than queueing behind an unbounded pile of decoded images.
    images_waiting: Mutex<usize>,
    // the cached effort probe (Python's `_effort_probe`), keyed by the server's default effort.
    effort_probe: Option<(Option<String>, (Vec<String>, Option<String>))>,
    // ─── the runtime request state (Python's `service_core.ServiceCore.__init__` runtime half) ───
    // The service's own status and rate window, and the books the request accounting (`service_finish`)
    // writes. The Monitor, the FIFO and the VRAM queue land with the router/service port; Python's
    // `self.accounting` indirection is deferred the same way (a service accounts for itself).
    /// The service's own status; in the serial case it IS the running request's status (Python's
    /// `st = self.status`), so it is shared by reference; in the parallel case it mirrors the newest
    /// running request.
    pub status: Arc<Mutex<RequestStatus>>,
    /// The service's own rate window (Python's `self.rate`, `deque(maxlen=RATE_SAMPLES)`); each
    /// parallel request keeps its own in its [`LiveEntry`]. The window trims on push where the token
    /// stream lands.
    pub rate: Arc<Mutex<VecDeque<(f64, i64)>>>,
    /// One combined live line per [`LIVE_EVERY_S`], whichever request is first (Python's
    /// `live_lock`): guards [`Self::live_at`].
    pub live_lock: Arc<Mutex<()>>,
    /// When the combined live line was last printed (Python's `live_at`; 0.0: never).
    pub live_at: f64,
    /// The running requests (Python's `live_reqs`, insertion-ordered): each keeps its own status and
    /// rate window; the newest is the last entry.
    pub live_reqs: Vec<LiveEntry>,
    /// `id(st) -> LiveRequest` outside the serialized status (Python's `slot_requests`), keyed by the
    /// status's address; the answer-now state of the request, when it registered one.
    pub slot_requests: Vec<(usize, Option<Arc<LiveRequest>>)>,
    /// Python's `self.fifo = threading.Lock()`: the single turn of a single-stream engine; the
    /// requests wait for it in turn (see [`crate::service_turn`]).
    pub fifo: Arc<Fifo>,
    /// Python's `self.vram_cv` + `self.vram_queued`: a condition guarding a queued VRAM resize;
    /// new requests wait while one is queued.
    pub vram_cv: Arc<VramQueue>,
    /// Python's `self.stopping = threading.Event()`: set at shutdown, nothing starts the engine
    /// again; a reply the engine's QUIT ends short of its cap is an error, not a length.
    pub stopping: Arc<AtomicBool>,
    /// The requests waiting for the VRAM gate or the FIFO (Python's `waiting`), keyed by the wait
    /// key's identity.
    pub waiting: HashMap<usize, WaitingRow>,
    /// Per slot: the context held and the draft counts of its last request (Python's `slot_last`).
    pub slot_last: HashMap<usize, SlotLast>,
    /// The fastest whole request of this engine (Python's `best` + `_best_gen`).
    pub best: BestBook,
    /// The finished requests, newest last (Python's `history`, `maxlen=500`).
    pub history: VecDeque<HistoryRow>,
    /// Latency histograms & finish/draft totals for /metrics (Python's `prom`).
    pub prom: PromStats,
    /// The last request's timings and when they were taken (Python's `last_timings`).
    pub last_timings: Option<(Timings, i64)>,
    /// The last request start or finish (Python's `last_request_at`).
    pub last_request_at: Option<f64>,
    /// The pool's GPU index when this service shares a pool's GPU (Python's `pool_gpu`).
    pub pool_gpu: Option<i64>,
    /// The API path, model and arrival of the request being served (Python's `request_ctx`, a
    /// `threading.local`; here a per-request field the handler sets).
    pub request_ctx: RequestCtx,
    /// This request's image embeddings file path (Python's `self.embeddings`, a `threading.local`
    /// whose `.path` the handler sets and [`ServiceCore::run`] reads, passing it to the engine and
    /// unlinking it after). `None`: the request names no embeddings.
    pub embeddings: RefCell<Option<String>>,
    // ─── the model lifecycle state (Python's `service_load.ServiceLoad.__init__`) ───
    /// Python's `external_sleep`: POST /sleep parked the model by hand; POST /wake before using it
    /// (`load`/`ensure_loaded` refuse while it is set).
    pub external_sleep: bool,
    /// Python's `sleep_refused_at`: when the engine's RAM check last refused to hold a sleeping
    /// engine's GPU state. A refusal is only reported while the caller is still the same one —
    /// Python compares this against `last_request_at or started_at` (`sleep_refused_at == (...)`);
    /// a request that started since the refusal clears it. `None`: never refused.
    pub sleep_refused_at: Option<f64>,
    /// Python's `idle_unload_s` (config): the seconds an idle model is unloaded after, 0 when the
    /// operator has not set one. The sleep refusal's hint reads it to point at the flag.
    pub idle_unload_s: f64,
    /// Python's `idle_sleep_s` (server.py:478's `svc.idle_sleep_s = a.idle_sleep or 0`): the
    /// seconds an idle model sleeps after, 0 when the operator has not set one.
    #[allow(dead_code)] // staged: service_load's start_idle_sleep task reads it; the task is not ported.
    pub idle_sleep_s: f64,
    /// The failed start-up's error, kept for the requests queued behind it (Python's `boot_error`):
    /// they get its `EngineStartError` instead of a second try.
    pub boot_error: Option<ServerFailure>,
    /// What the running load is (Python's `load_kind`): weights or a wake.
    pub load_kind: LoadKind,
    /// A load or a wake is running (Python's `loading`); `load_progress` reports it.
    pub loading: bool,
    /// The start-up load is running (Python's `booting`): a failure is kept in `boot_error`.
    pub booting: bool,
    /// Called after a successful load (Python's `on_loaded`); the router sets it.
    pub on_loaded: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Free VRAM the model needs before it loads (Python's `min_free_vram_mib`; 0: no check).
    pub min_free_vram_mib: i64,
    /// A command run before the load (Python's `before_load`, the shell-command form).
    pub before_load: Option<String>,
    /// Tries for a load other than the start-up's (Python's `start_tries`; None: the engine's own).
    pub start_tries: Option<i64>,
    /// The last POST /v1/vram reserve, reapplied after every load (Python's `vram_reserve`).
    pub vram_reserve: Option<i64>,
    /// The GPU this service's VRAM checks read (Python's `gpu_index`).
    pub gpu_index: i64,
}

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Share request bookkeeping across replicas of one model (Python's `Service.share_model_state`,
    /// serve/service.py:40-49): each side records its own GPU as the pool's (`pool_gpu`,
    /// service.py:42-43) and the replica takes the primary's status lock (service.py:44) — the
    /// lock the Monitor and the totals save take, so a pool's replicas serialise their totals
    /// writes instead of racing on the one file.
    ///
    /// DEFERRED (service.py:45-48): Python also points the replica's `accounting`, `history`,
    /// `monitor` and `request_ctx` at the primary. `accounting` is the indirection this crate
    /// defers (see the note above `status_lock`); `history` is a per-core `VecDeque` and the
    /// `monitor` lives on the `ServiceUnit` — sharing them needs those behind an `Arc`, which
    /// lands with the accounting port. Until then a replica keeps its own history and monitor,
    /// and requests it serves record on the replica (whose totals are not saved: only the
    /// primary carries `totals_path`, server.py:786-796).
    pub fn share_model_state(&mut self, primary: &mut ServiceCore<T>) {
        self.pool_gpu = Some(self.gpu_index);
        primary.pool_gpu = Some(primary.gpu_index);
        self.status_lock = Arc::clone(&primary.status_lock);
    }

    /// Python's `ServiceCore.__init__` with its default arguments. The `template`/`vision` arguments and
    /// the runtime state are deferred (see the section note); `grammar` takes `GRAMMAR_DEFAULT` (true) and
    /// `video_max_tokens` `VIDEO_MAX_TOKENS` (8192).
    pub fn new(
        engine: Arc<dyn EngineFacts>,
        tok: T,
        dialect: Box<dyn Dialect + Send + Sync>,
        model: &str,
        sampling_defaults: Option<Map<String, Value>>,
    ) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        // Python's `self._best_gen = getattr(self.engine, "gen", 0)`: the engine process the best
        // figures came from.
        let best_gen = engine.gen().unwrap_or(0);
        let mut totals = Map::new();
        totals.insert("prompt".into(), serde_json::json!(0));
        totals.insert("reused".into(), serde_json::json!(0));
        totals.insert("written".into(), serde_json::json!(0));
        totals.insert("prompt_ms".into(), serde_json::json!(0.0));
        totals.insert("decode_ms".into(), serde_json::json!(0.0));
        Self {
            model: model.to_string(),
            tok,
            dialect,
            sampling_defaults: sampling_defaults.unwrap_or_default(),
            fit_max_tokens: false,
            video_max_tokens: 8192,
            grammar: true,
            grammar_engine: true,
            more_samplers: false,
            gbnf_grammar: false,
            reasoning_budget_tokens: 0,
            reasoning_wrap_up_mode: "model".to_string(),
            answer_room: AnswerRoom::Auto,
            reasoning_effort: None,
            thinking_loop_tokens: 256,
            thinking_max_codeblocks: 0,
            force_call_on_reopen: false,
            anthropic_think_unasked: true,
            totals,
            totals_path: None,
            requests_done: 0,
            totals_since: now,
            cost_input_per_million: 0.0,
            cost_output_per_million: 0.0,
            cost_cache_write_per_million: None,
            cost_cache_hit_per_million: None,
            totals_broken: false,
            totals_warned: false,
            marks: None,
            stop_ids: None,
            literals: None,
            engine,
            status_lock: Arc::new(Mutex::new(())),
            template: None,
            effort_end: false,
            vision: None,
            image_sources: crate::image_source::ImageSources::default(),
            images_waiting: Mutex::new(0),
            effort_probe: None,
            status: Arc::new(Mutex::new(RequestStatus::default())),
            rate: Arc::new(Mutex::new(VecDeque::new())),
            live_reqs: Vec::new(),
            slot_requests: Vec::new(),
            fifo: Fifo::new(),
            vram_cv: VramQueue::new(),
            stopping: Arc::new(AtomicBool::new(false)),
            waiting: HashMap::new(),
            slot_last: HashMap::new(),
            best: BestBook::new(best_gen),
            history: VecDeque::new(),
            prom: PromStats::new(),
            last_timings: None,
            last_request_at: None,
            pool_gpu: None,
            request_ctx: RequestCtx::default(),
            embeddings: RefCell::new(None),
            external_sleep: false,
            sleep_refused_at: None,
            idle_unload_s: 0.0,
            idle_sleep_s: 0.0,
            boot_error: None,
            load_kind: LoadKind::default(),
            loading: false,
            booting: false,
            on_loaded: None,
            min_free_vram_mib: 0,
            before_load: None,
            start_tries: None,
            vram_reserve: None,
            gpu_index: 0,
            live_lock: Arc::new(Mutex::new(())),
            live_at: 0.0,
        }
    }

    /// Python's `loaded()`: `not hasattr(engine, "alive") or engine.alive()`.
    pub fn loaded(&self) -> bool {
        self.engine.alive().unwrap_or(true)
    }

    /// Python's `served_names()`: the name `/v1/models` lists, and the engine's model file's own name.
    pub fn served_names(&self) -> Vec<String> {
        let mut names = vec![self.model.clone()];
        if let Some(path) = self.engine.model_path() {
            if !path.is_empty() {
                let normalized = path.replace('\\', "/");
                let base = normalized.rsplit('/').next().unwrap_or("");
                names.push(base.to_string());
            }
        }
        names
    }

    /// Python's `model_entry()`: this model's row in /v1/models — the OpenAI model object, plus
    /// the context as `context_length` beside `meta.n_ctx` and the dialect's effort tiers as
    /// `reasoning`.
    ///
    /// Deviations, all from facts the Rust core does not carry yet: the `n_ctx` fallback chain
    /// stops at `known_ctx` (Python also reads `configured_ctx`); `vision`/`video_on()` are not
    /// wired, so the input modalities read `["text"]`; `kv_formats` and `card` (the engine's
    /// `--kv` list and the console's model-menu facts) are not set, so Python's `kv` and `basalt`
    /// keys are absent exactly as they are when those fields are falsy. `created` reads
    /// `totals_since`, the core's start figure — the same field `ServiceUnit::started_at` states
    /// (Python keeps a separate `started_at`, set to the same value).
    pub fn model_entry(&mut self) -> Value {
        let value = if self.loading {
            "loading"
        } else if self.loaded() {
            "loaded"
        } else {
            "unloaded"
        };
        // Python's `or` chain: the first non-zero figure wins.
        let stated = self.engine.max_context();
        let n_ctx = if stated > 0 { stated } else { self.engine.known_ctx() };
        let mut row = json!({
            "id": self.model,
            "object": "model",
            "created": self.totals_since as i64,
            "owned_by": "basalt",
            "source": "preset",
            "status": { "value": value },
            "asleep": self.engine.asleep(),
            "meta": { "n_ctx": n_ctx },
            "architecture": {
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            },
            "reasoning": self.reasoning_entry(),
        });
        if n_ctx > 0 {
            // The top-level field OpenAI-shaped clients read; an unknown context is left out.
            row["context_length"] = json!(n_ctx);
        }
        row
    }

    /// Python's `_think_close_tag()`: the dialect's reasoning close, stripped, or `</think>`.
    fn think_close_tag(&self) -> String {
        let tag = self.dialect.reasoning_close().trim();
        if tag.is_empty() {
            "</think>".to_string()
        } else {
            tag.to_string()
        }
    }

    /// Python's `think_close_id()`: the token id that closes a thinking block. `Err` when the tag encodes
    /// to nothing (Python's `ValueError`).
    pub fn think_close_id(&self) -> Result<u32, String> {
        let tag = self.think_close_tag();
        let ids = self.tok.encode(&tag, true, &[], &[]);
        if ids.is_empty() {
            return Err(format!("thinking_temperature: {tag} does not encode to any token"));
        }
        Ok(*ids.last().unwrap())
    }

    /// Python's `think_close_seq()`: the closing tag spelled as ordinary tokens.
    pub fn think_close_seq(&self) -> Vec<u32> {
        self.tok.encode(&self.think_close_tag(), false, &[], &[])
    }

    /// Python's `marks`: control token id -> the mark the Detokenizer writes for it. Cached on success;
    /// a marked control the tokenizer does not hold as one special token is an `Err` (Python's
    /// `ValueError`), recomputed on the next call as Python's is.
    pub fn marks(&mut self) -> Result<HashMap<u32, String>, String> {
        if let Some(marks) = &self.marks {
            return Ok(marks.clone());
        }
        let mut marks = HashMap::new();
        for tag in self.dialect.marked_controls() {
            let special = self.tok.encode(tag, true, &[], &[]);
            let plain = self.tok.encode(tag, false, &[], &[]);
            if special.len() != 1 || special == plain {
                return Err(format!(
                    "the tokenizer has no control token {tag}, which this model's replies are read by"
                ));
            }
            marks.insert(special[0], self.dialect.control_mark(tag));
        }
        self.marks = Some(marks.clone());
        Ok(marks)
    }

    /// Python's `stop_ids`: the token ids that end a reply.
    pub fn stop_ids(&mut self) -> HashSet<u32> {
        if let Some(ids) = &self.stop_ids {
            return ids.clone();
        }
        let mut set = HashSet::new();
        for text in self.dialect.stop_texts() {
            for token in self.tok.encode(text, true, &[], &[]) {
                set.insert(token);
            }
        }
        self.stop_ids = Some(set.clone());
        set
    }

    /// Python's `literals`: control texts that stay text inside a message.
    pub fn literals(&mut self) -> Vec<(String, String)> {
        if let Some(literals) = &self.literals {
            return literals.clone();
        }
        let controls = control_literals(&self.tok);
        let tags = self.dialect.literal_tags(&controls);
        self.literals = Some(tags.clone());
        tags
    }

    /// Python's `as_written`: `text` as the reply parser reads the model's tokens of it (control tokens
    /// as their marks). Text unchanged when there are no marks. `Err` when `marks` is (Python's raises).
    pub fn as_written(&mut self, text: &str) -> Result<String, String> {
        let marks = self.marks()?;
        if marks.is_empty() {
            return Ok(text.to_string());
        }
        let mut detok = Detokenizer::new(self.tok.clone(), marks);
        let mut out = String::new();
        for token in self.tok.encode(text, true, &[], &[]) {
            out.push_str(&detok.push(token));
        }
        Ok(out)
    }

    /// Python's `reasoning_budget(req, use_default=...)`: the request's thinking budget, the server's
    /// `reasoning_budget_tokens` as the default. Delegates to the pure [`reasoning_budget`].
    pub fn reasoning_budget(&self, req: &Value, use_default: bool) -> Result<Option<i64>, String> {
        reasoning_budget(req, self.reasoning_budget_tokens, use_default)
    }

    /// Python's `with_defaults(sampling)`. Delegates to the pure [`with_defaults`].
    pub fn with_defaults(&self, sampling: Option<&Value>) -> Value {
        with_defaults(sampling, &self.sampling_defaults)
    }

    /// Python's `answer_reserve(max_new)`. Delegates to the pure [`answer_reserve`].
    pub fn answer_reserve(&self, max_new: i64) -> i64 {
        answer_reserve(&self.answer_room, max_new)
    }

    /// Python's `wrap_up_text()`.
    pub fn wrap_up_text(&self) -> String {
        if self.reasoning_wrap_up_mode == "bare" {
            String::new()
        } else {
            self.dialect.reasoning_wrap_up().to_string()
        }
    }

    /// Python's `wrap_up_cost()`: the tokens of the wrap-up the server writes when thinking hits its budget.
    pub fn wrap_up_cost(&self) -> i64 {
        let wrap_up = self.wrap_up_text();
        if wrap_up.is_empty() {
            return 0;
        }
        let lead = self.dialect.answer_lead_for(None);
        self.tok.encode(&(wrap_up + &lead), true, &[], &[]).len() as i64
    }

    /// Python's `wrap_up_fits(max_new)`.
    pub fn wrap_up_fits(&self, max_new: i64) -> bool {
        max_new - self.answer_reserve(max_new) - self.wrap_up_cost() >= 1
    }

    /// Python's `answer_budget(req, max_new, budget)`. Delegates to the pure [`answer_budget`].
    pub fn answer_budget(
        &self,
        req: &Value,
        max_new: i64,
        budget: Option<i64>,
    ) -> Result<Option<i64>, String> {
        let reserve = self.answer_reserve(max_new);
        answer_budget(
            req,
            max_new,
            budget,
            reserve,
            self.wrap_up_fits(max_new),
            self.wrap_up_cost(),
            &self.answer_room.label(),
        )
    }

    /// Python's `load_totals(pricing_cli)`: read the saved lifetime counters + pricing on startup. CLI
    /// flags win: a pricing field is restored from the file only when the CLI did not set it.
    pub fn load_totals(&mut self, pricing_cli: Option<&HashSet<String>>) {
        let path = match &self.totals_path {
            Some(path) => path.clone(),
            None => return,
        };
        let saved = totals_load_file(&path);
        if saved.is_empty() {
            return;
        }
        {
            let _guard = self.status_lock.lock().unwrap();
            let mut live = self.totals.clone();
            live.insert("since".into(), serde_json::json!(self.totals_since as i64));
            live.insert("requests".into(), serde_json::json!(self.requests_done));
            totals_add_saved(&mut live, &saved);
            for key in ["prompt", "reused", "written", "prompt_ms", "decode_ms"] {
                if let Some(value) = live.get(key) {
                    self.totals.insert(key.to_string(), value.clone());
                }
            }
            if let Some(requests) = live.get("requests").and_then(Value::as_i64) {
                self.requests_done = requests;
            }
            if let Some(since) = live.get("since").and_then(Value::as_f64) {
                self.totals_since = since;
            }
        }
        let cli_set: HashSet<String> = pricing_cli.cloned().unwrap_or_default();
        let field_to_cli = [
            ("cost_input_per_million", "cost_in"),
            ("cost_output_per_million", "cost_out"),
            ("cost_cache_write_per_million", "cost_cache_write"),
            ("cost_cache_hit_per_million", "cost_cache_hit"),
        ];
        for (field, cli_name) in field_to_cli {
            if cli_set.contains(cli_name) {
                continue;
            }
            let file_val = match saved.get(field).and_then(Value::as_f64) {
                Some(value) => value,
                None => continue,
            };
            match field {
                "cost_input_per_million" => self.cost_input_per_million = file_val,
                "cost_output_per_million" => self.cost_output_per_million = file_val,
                "cost_cache_write_per_million" => self.cost_cache_write_per_million = Some(file_val),
                "cost_cache_hit_per_million" => self.cost_cache_hit_per_million = Some(file_val),
                _ => {}
            }
        }
    }

    /// Python's `_save_totals()`: write the lifetime counters after a request finishes. Call with
    /// `status_lock` held (the caller holds it; this takes it only for the totals map itself).
    pub fn save_totals(&mut self) {
        let path = match &self.totals_path {
            Some(path) => path.clone(),
            None => return,
        };
        if self.totals_broken {
            return;
        }
        let mut snap = self.totals.clone();
        snap.insert("since".into(), serde_json::json!(self.totals_since as i64));
        snap.insert("requests".into(), serde_json::json!(self.requests_done));
        totals_with_cost(
            &mut snap,
            self.cost_input_per_million,
            self.cost_output_per_million,
            self.cost_cache_write_per_million,
            self.cost_cache_hit_per_million,
        );
        // Save the raw cache rates, not the resolved ones: a None rate stays null in the file so it does
        // not override "same as input" on reload.
        snap.insert(
            "cost_cache_write_per_million".into(),
            self.cost_cache_write_per_million
                .map_or(Value::Null, |v| serde_json::json!(v)),
        );
        snap.insert(
            "cost_cache_hit_per_million".into(),
            self.cost_cache_hit_per_million
                .map_or(Value::Null, |v| serde_json::json!(v)),
        );
        match totals_write_file(&path, &snap) {
            Ok(()) => self.totals_warned = false,
            Err(e) => {
                // An open totals file can block replacement. Try again on the next request, never wait.
                self.totals_broken = e.kind() != std::io::ErrorKind::PermissionDenied;
                if self.totals_broken || !self.totals_warned {
                    self.totals_warned = true;
                    println!("[server] warning: could not write totals to {}: {e}", path.display());
                }
            }
        }
    }

    /// Python's `/api/pricing` (handler.py:707-731) over this service: the price updates applied
    /// under `status_lock` (a null price is Python's `None`, costing at zero —
    /// serve/totals.py:130-132), the totals file rewritten when one is configured
    /// (`if shown.totals_path`), and the totals body Python's `_json` answers — the window's
    /// counts with the prices and the computed cost folded in.
    pub fn set_pricing(&mut self, updates: &[(String, Option<f64>)]) -> Map<String, Value> {
        // The lock is cloned off `self` so the guard borrows a local, not the service: Python
        // holds `status_lock` across `_save_totals`, and `save_totals` takes `&mut self`
        // (`service_finish` clones the lock the same way).
        let lock = Arc::clone(&self.status_lock);
        let _guard = lock.lock().unwrap();
        for (field, value) in updates {
            match field.as_str() {
                // Python's `or 0`: a null price costs at zero.
                "cost_input_per_million" => self.cost_input_per_million = value.unwrap_or(0.0),
                "cost_output_per_million" => self.cost_output_per_million = value.unwrap_or(0.0),
                "cost_cache_write_per_million" => self.cost_cache_write_per_million = *value,
                "cost_cache_hit_per_million" => self.cost_cache_hit_per_million = *value,
                _ => {}
            }
        }
        self.save_totals();
        // Python: `{"since": int(totals_since), "requests": requests_done, **totals}` with
        // `totals_with_cost` folded in. The `int()` truncation is `as i64`'s.
        let mut totals = Map::new();
        totals.insert("since".to_string(), json!(self.totals_since as i64));
        totals.insert("requests".to_string(), json!(self.requests_done));
        for (key, value) in &self.totals {
            totals.insert(key.clone(), value.clone());
        }
        totals_with_cost(
            &mut totals,
            self.cost_input_per_million,
            self.cost_output_per_million,
            self.cost_cache_write_per_million,
            self.cost_cache_hit_per_million,
        );
        totals
    }

    /// Python's `/api/totals-reset` (handler.py:733-745) over this service: the totals file moved
    /// aside, the counts zeroed, the window restarted at now and the file rewritten; the answer
    /// names the file the old window went to, null when there was none. `Err` is the 400 for a
    /// service without a totals file (Python's `if not shown.totals_path`) or the file move's
    /// failure (Python's uncaught `OSError`).
    pub fn reset_totals(&mut self) -> Result<Value, TotalsResetError> {
        // Python reads `shown.totals_path` and refuses before any file work.
        let path = match &self.totals_path {
            None => return Err(TotalsResetError::NoFile),
            Some(path) => path.clone(),
        };
        // Python moves the file aside BEFORE taking `status_lock` (handler.py:739).
        let previous =
            totals_reset_file(&path).map_err(|e| TotalsResetError::Io(e.to_string()))?;
        // Cloned off `self` so the guard borrows a local, as in [`Self::set_pricing`].
        let lock = Arc::clone(&self.status_lock);
        let _guard = lock.lock().unwrap();
        // Python's fresh `svc.totals`, the same dict `__init__` starts with.
        let mut fresh = Map::new();
        fresh.insert("prompt".to_string(), json!(0));
        fresh.insert("reused".to_string(), json!(0));
        fresh.insert("written".to_string(), json!(0));
        fresh.insert("prompt_ms".to_string(), json!(0.0));
        fresh.insert("decode_ms".to_string(), json!(0.0));
        self.totals = fresh;
        self.requests_done = 0;
        // Python's `svc.totals_since = time.time()`, as the service's own window start is.
        self.totals_since = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        self.save_totals();
        // Python's `str(prev) if prev else None`.
        Ok(json!({
            "status": "reset",
            "previous": previous.map(|path| path.to_string_lossy().into_owned()),
        }))
    }
}

/// Python's `ServicePrompt`'s template-kwargs half (the pure decision methods). The render pipeline
/// (`render_text`/`render_prompt`/`effort_tiers`) lands with the template field (p4-router-service).
impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `ServicePrompt.thinking_on`: whether the reply may open a thinking block. A request's thinking
    /// off bans it, except on a template with its own `none` level (Inkling 2), where the level turns thinking
    /// down but the model still opens a short block. A forced tool call already prefilled with thinking off starts
    /// inside that call, not thinking.
    pub fn thinking_on(&self, kwargs: &Map<String, Value>, force: bool) -> bool {
        // Python's `kwargs.get("enable_thinking", True) is not False`: only the literal bool False bans thinking.
        let banned = matches!(kwargs.get("enable_thinking"), Some(Value::Bool(false)));
        if !banned {
            return true;
        }
        if force {
            return false;
        }
        self.dialect.none_effort()
    }

    /// Python's `ServicePrompt.minimal_off`: `minimal` as thinking off, for a template without that level.
    pub fn minimal_off(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        let minimal = kwargs.get("reasoning_effort").and_then(|v| v.as_str()) == Some("minimal");
        if !minimal || self.dialect.minimal_effort() {
            return kwargs.clone();
        }
        let mut out = Map::new();
        for (key, value) in kwargs {
            if key != "reasoning_effort" {
                out.insert(key.clone(), value.clone());
            }
        }
        out.insert("enable_thinking".into(), json!(false));
        out
    }

    /// Python's `ServicePrompt.thinking_kwargs`: the request's template kwargs, with the server's default effort
    /// when it names no effort and no thinking switch (a request's budget already named a level). An unknown
    /// server default is an `Err` (Python's `ValueError` from `effort_kwargs`).
    pub fn thinking_kwargs(&self, kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let kwargs = self.minimal_off(kwargs);
        if self.reasoning_effort.is_none()
            || kwargs.contains_key("reasoning_effort")
            || kwargs.contains_key("enable_thinking")
        {
            return Ok(kwargs);
        }
        let default = self.reasoning_effort.as_ref().unwrap();
        let mut out = kwargs;
        for (key, value) in effort_kwargs_to_map(&json!(default))? {
            out.insert(key, value);
        }
        Ok(out)
    }

    /// Python's `ServicePrompt.template_args`: the request's template kwargs as the model's template takes them —
    /// `minimal` as thinking off, the effort named as the dialect's own level, then the dialect's template kwargs.
    pub fn template_args(&self, kwargs: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let mut kwargs = self.minimal_off(kwargs);
        let effort = kwargs.get("reasoning_effort").cloned().unwrap_or(Value::Null);
        let names_an_effort = !(effort.is_null() || effort.as_str() == Some(""));
        if names_an_effort {
            let level = self.dialect.effort_level(&effort)?;
            kwargs.insert("reasoning_effort".into(), level);
        }
        Ok(self.dialect.template_kwargs(&kwargs))
    }
}

/// Python's `ServicePrompt`'s render pipeline: render and fit a prompt, and read the effort levels a model's
/// template supports. These need the model's template, set by [`ServiceCore::with_template`].
impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Attach the model's chat template (Python's `Service(template=...)`), and the server's effort-end switch.
    pub fn with_template(mut self, template: ChatTemplate, effort_end: bool) -> Self {
        self.template = Some(template);
        self.effort_end = effort_end;
        self
    }

    /// Attach the vision engine (Python's `Service(vision=...)`): the encoder that reads and encodes a
    /// request's images and videos. A server started with `--vision off` leaves it `None`, and a request
    /// carrying media is then refused (see [`ServiceCore::check_images`]).
    pub fn with_vision(mut self, vision: Arc<Mutex<Vision>>) -> Self {
        self.vision = Some(vision);
        self
    }

    /// Python's `ServicePrompt.render_prompt`: render the template. With `effort_end`, a non-default effort is
    /// rendered as the default up to the answer (same prefix, cache kept) and follows as a short system turn right
    /// before it.
    pub fn render_prompt(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<String, String> {
        let kwargs = self.template_args(kwargs)?;
        let effort = kwargs.get("reasoning_effort").cloned().unwrap_or(Value::Null);
        let off = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
        let default_effort = effort.is_null()
            || effort
                .as_str()
                .map(|s| s.is_empty() || s == "xhigh" || s == "high")
                .unwrap_or(false);
        let template = self
            .template
            .as_ref()
            .ok_or_else(|| "a template is required to render a prompt".to_string())?;
        let messages_value = Value::Array(messages.to_vec());
        let render = |add_generation_prompt: bool, kw: &Map<String, Value>| -> Result<String, String> {
            template
                .render(&messages_value, tools, add_generation_prompt, kw)
                .map_err(|e| e.message)
        };
        if !self.effort_end || self.dialect.effort_turn().is_empty() || (!off && default_effort) {
            return render(true, &kwargs);
        }
        // Render the default up to the answer, then the effort turn, then the answer.
        let base: Map<String, Value> = kwargs
            .iter()
            .filter(|(key, _)| key.as_str() != "reasoning_effort" && key.as_str() != "enable_thinking")
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let history = render(false, &base)?;
        let full = render(true, &kwargs)?;
        let mine = render(false, &kwargs)?;
        if !full.starts_with(&mine) {
            // A template that cannot be split: render as asked.
            return Ok(full);
        }
        let tail = if off {
            String::new()
        } else {
            let sentence = match effort.as_str() {
                Some(name) => effort_text(name).unwrap_or_else(|| effort_text("medium").unwrap()),
                None => effort_text("medium").unwrap(),
            };
            self.dialect.effort_turn().replace("{}", sentence)
        };
        Ok(format!("{}{}{}", history, tail, &full[mine.len()..]))
    }

    /// Python's `ServicePrompt.render_text`: (the prompt, the character spans where special-token text stays plain,
    /// the offsets where tokenizing starts afresh). A reply the request has begun follows the reply's header as
    /// plain text, tokenized afresh from its start.
    ///
    /// Deviation: Python's segmented-template path (`render_spans`) is left to a model's own encoder, which the
    /// shared [`ChatTemplate`] does not carry; the plain-text path is the one exercised here.
    pub fn render_text(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), String> {
        let thinking = self.thinking_on(kwargs, false);
        let (messages, lead) = continued_reply(messages, thinking);
        let literals = self.literals();
        let (marked, marked_tools, changed) = mark_think_literals(&messages, tools, &literals);
        let mut prompt = self.render_prompt(&marked, marked_tools.as_ref(), kwargs)?;
        let mut plain = if changed {
            let (unmarked, spans) = unmark_think_literals(&prompt, &literals);
            prompt = unmarked;
            spans
        } else {
            Vec::new()
        };
        let mut cuts: Vec<usize> = Vec::new();
        if lead.is_empty() {
            return Ok((prompt, plain, cuts));
        }
        // Python's lengths are character counts.
        let start = prompt.chars().count();
        prompt.push_str(&lead);
        plain.push((start, start + lead.chars().count()));
        if start != 0 {
            cuts.push(start);
        }
        Ok((prompt, plain, cuts))
    }

    /// Python's `ServicePrompt.encode_prompt`: the rendered, tokenized prompt (see [`ServiceCore::render_text`]).
    /// `videos`: the text standing for each video in prompt order, put in place of the template's marker before
    /// the prompt is tokenized, so its timestamps are tokenized with the text around them. `force`
    /// (frontend.forced_call): with thinking off, the forced call's opening ends the prompt, as a generation
    /// reads it.
    pub fn encode_prompt(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        videos: Option<&[String]>,
        force: Option<&str>,
    ) -> Result<Vec<u32>, String> {
        let kwargs = self.thinking_kwargs(kwargs)?;
        let (mut prompt, mut plain, mut cuts) = self.render_text(messages, tools, &kwargs)?;
        if let Some(videos) = videos {
            let (p, pl, cu) = splice_videos(self.dialect.video_marker(), &prompt, &plain, &cuts, videos)?;
            prompt = p;
            plain = pl;
            cuts = cu;
        }
        // Python's `if not plain and not cuts` takes the plain encode; empty spans make the two calls equivalent.
        let mut ids = self.tok.encode(&prompt, true, &plain, &cuts);
        // `force` with thinking off: the forced call's opening ends the prompt, after the no-think lead.
        if let Some(force) = force.filter(|f| !f.is_empty()) {
            if kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false) {
                let lead = self.dialect.nothink_lead();
                ids.extend(self.tok.encode(&format!("{lead}{force}"), true, &[], &[]));
            }
        }
        Ok(ids)
    }

    /// Python's `ServicePrompt._expand_images`: each image's pad expanded to one token per image row; a pad
    /// that does not follow the image's start token is message text, kept as the pad token's literal
    /// encoding. `counts` are the images' token counts in prompt order (Python's `counts`). More markers
    /// than images, or fewer, refuses, as does a prompt whose pad token does not encode.
    pub fn expand_images(&self, ids: &[u32], counts: &[i64]) -> Result<Vec<u32>, String> {
        let pad_text = self.dialect.image_pad();
        let pad = match self.tok.encode(pad_text, true, &[], &[]).first() {
            Some(&pad) => pad,
            None => return Err("the model's image token does not encode".to_string()),
        };
        // Python's `start = ...[0] if self.dialect.image_start else None`: no start token means every pad
        // is an image row.
        let start_text = self.dialect.image_start();
        let start = if start_text.is_empty() {
            None
        } else {
            self.tok.encode(start_text, true, &[], &[]).first().copied()
        };
        let literal = self.tok.encode(pad_text, false, &[], &[]);
        let mut out: Vec<u32> = Vec::with_capacity(ids.len());
        let mut k = 0usize;
        for (j, &t) in ids.iter().enumerate() {
            if t == pad && (start.is_none() || (j > 0 && start == Some(ids[j - 1]))) {
                if k == counts.len() {
                    return refuse_images("the prompt and its images do not match");
                }
                out.extend(self.dialect.image_ids(&self.tok, pad, counts[k] as usize));
                k += 1;
            } else if t == pad {
                out.extend(literal.iter().copied());
            } else {
                out.push(t);
            }
        }
        if k != counts.len() {
            return refuse_images("the prompt and its images do not match");
        }
        Ok(out)
    }

    // ─── the chat request's preparation (Python's `ServicePrompt.prepare`) ───────────────────

    /// A refused image or video, as `_refuse_images` raises it: the request's own 400.
    fn client_failure(message: String) -> PrepareFailure {
        PrepareFailure::Request(RequestError::Client(message))
    }

    /// Python's `ServicePrompt.prepare` (`service_prompt.py:240`): render and settle a chat request's
    /// prompt, returning the owned [`ChatPrepared`] — the prompt (text or ids), whether the reply may
    /// think, and the settled answer cap. A text-only prompt goes to the engine as text when the engine
    /// takes text (`_prepare_text`); otherwise — and for any request carrying media — the prompt is
    /// encoded to ids here (`_prompt_ids`) and the cap settled against the context (`_fit`).
    ///
    /// The embeddings file of a media request's images belongs to this request: it is cleared at the
    /// start and kept on success for [`ServiceCore::run`] to consume, and dropped when preparation
    /// fails, as Python's `except BaseException: self.drop_embeddings(); raise` does.
    pub fn prepare(&mut self, args: &ChatPrepareArgs) -> Result<ChatPrepared, PrepareFailure> {
        // Python's `self.embeddings.path = None`: a fresh file for this request, whatever the last left.
        *self.embeddings.borrow_mut() = None;
        // Python's `kwargs = self.thinking_kwargs(kwargs)`.
        let kwargs = self
            .thinking_kwargs(args.kwargs)
            .map_err(|e| Self::client_failure(e))?;
        // Python's `try: return self._prepare(...) except BaseException: self.drop_embeddings(); raise`.
        match self.prepare_dispatch(args.messages, args.tools, &kwargs, args.max_new, args.force) {
            Ok(prepared) => Ok(prepared),
            Err(failure) => {
                self.drop_embeddings();
                Err(failure)
            }
        }
    }

    /// Python's `ServicePrompt._prepare` (`service_prompt.py:298`): the text path when there is no media
    /// and the engine takes text, else the ids path (encode the prompt, then settle the cap).
    fn prepare_dispatch(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        max_new: i64,
        force: Option<&str>,
    ) -> Result<ChatPrepared, PrepareFailure> {
        let media = media_of(messages);
        if media.is_empty() && self.engine.takes_text() {
            return self.prepare_text(messages, tools, kwargs, max_new, force);
        }
        let ids = self.prompt_ids(messages, tools, kwargs, force, &media)?;
        self.fit(ids, kwargs, max_new, force)
    }

    /// Python's `ServicePrompt._prepare_text` (`service_prompt.py:260`): the engine tokenizes, so the
    /// rendered prompt is sent as it is and the engine settles its count. The cap is a cap (clip: cut to
    /// the room the context leaves) when it was left unset or the server fits caps.
    fn prepare_text(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        max_new: i64,
        force: Option<&str>,
    ) -> Result<ChatPrepared, PrepareFailure> {
        let (text, plain, cuts) = self
            .render_text(messages, tools, kwargs)
            .map_err(|e| Self::client_failure(e))?;
        // Python's `tail = self.dialect.nothink_lead + force if force and enable_thinking is False else
        // ""`: without thinking the forced opening ends the prompt, so the parser reads it as written.
        let force_set = force.is_some_and(|f| !f.is_empty());
        let thinking_off = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
        let tail = match force.filter(|f| !f.is_empty()) {
            Some(f) if thinking_off => format!("{}{}", self.dialect.nothink_lead(), f),
            _ => String::new(),
        };
        let ctx = self.context_or_starting()?;
        // Python's `unset = max_new is None or max_new <= 0`; unset takes the rest of the context.
        let unset = max_new <= 0;
        let max_new = if unset { ctx - CTX_SLACK } else { max_new };
        // Python's `clip=unset or self.fit_max_tokens`, and `asked_max_new` when `fit and not unset`.
        let clip = unset || self.fit_max_tokens;
        let asked = self.fit_max_tokens && !unset;
        // The prompt seam reads character offsets as `i64`; `render_text` states them as `usize`.
        let plain: Vec<(i64, i64)> = plain.into_iter().map(|(a, b)| (a as i64, b as i64)).collect();
        let cuts: Vec<i64> = cuts.into_iter().map(|c| c as i64).collect();
        Ok(ChatPrepared {
            prompt: ChatPrompt::Text {
                // Python's `PromptText(self.tok, text + tail, plain, tail, ...)`: the full text is the
                // rendered prompt with its tail; the tail rides separately for the unit to encode apart.
                text: format!("{text}{tail}"),
                plain,
                cuts,
                tail,
                clip,
                asked,
            },
            thinking: self.thinking_on(kwargs, force_set),
            max_new,
        })
    }

    /// Python's `ServicePrompt._prompt_ids` (`service_prompt.py:305`): the media path. The image and
    /// video gates run before any rendering, then the media is encoded, each video's marker spliced to
    /// its groups' text, the prompt rendered, and each image's pad expanded to its rows. A request
    /// carrying no media but an engine that takes ids just renders and encodes. Deviation: Python drops
    /// an unreadable image and retries (`_without_unreadable`); here a refused image is the 400.
    fn prompt_ids(
        &mut self,
        messages: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        force: Option<&str>,
        media: &[Value],
    ) -> Result<Vec<u32>, PrepareFailure> {
        let images: Vec<Value> = media
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("image"))
            .map(|m| m.get("source").cloned().unwrap_or(Value::Null))
            .collect();
        let videos: Vec<Value> = media
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("video"))
            .cloned()
            .collect();
        if !images.is_empty() {
            self.check_images(messages, &images).map_err(Self::client_failure)?;
        }
        if !videos.is_empty() {
            self.check_videos(&videos).map_err(Self::client_failure)?;
            // Python's `_prompt_ids`: when the vision encoder is in the engine (`--vision dynamic`), the
            // engine must be loaded so its encoder can answer the video state check.
            let in_engine = match &self.vision {
                Some(v) => v.lock().map(|g| g.in_engine).unwrap_or(false),
                None => false,
            };
            if in_engine {
                if !self.fifo.acquire_timeout(crate::service_load::LOAD_FIFO_TIMEOUT) {
                    return Err(Self::client_failure("waiting for the model's turn".to_string()));
                }
                let loaded = self.ensure_loaded();
                self.fifo.release();
                loaded.map_err(|e| {
                    PrepareFailure::Request(RequestError::Engine(e.message().to_string()))
                })?;
            }
            self.video_state_check().map_err(Self::client_failure)?;
        }
        if media.is_empty() {
            // An engine that takes ids with no media: render and encode, nothing to expand.
            return self
                .encode_prompt(messages, tools, kwargs, None, force)
                .map_err(Self::client_failure);
        }
        // Python's `_encode_media`: read and encode the media into this request's embeddings file.
        let (results, _ms) = self.encode_items(media).map_err(Self::client_failure)?;
        // Each video's marker becomes its groups' text before the prompt is tokenized.
        let spliced: Option<Vec<String>> = if videos.is_empty() {
            None
        } else {
            Some(
                results
                    .iter()
                    .filter_map(|r| match r {
                        crate::media_file::Rows::Video(video) => {
                            Some(self.dialect.video_text(&video.times, video.rows as usize))
                        }
                        crate::media_file::Rows::Image(_) => None,
                    })
                    .collect(),
            )
        };
        let mut ids = self
            .encode_prompt(messages, tools, kwargs, spliced.as_deref(), force)
            .map_err(Self::client_failure)?;
        if !images.is_empty() {
            let counts: Vec<i64> = results
                .iter()
                .filter_map(|r| match r {
                    crate::media_file::Rows::Image(tokens) => Some(*tokens),
                    crate::media_file::Rows::Video(_) => None,
                })
                .collect();
            ids = self.expand_images(&ids, &counts).map_err(Self::client_failure)?;
        }
        // Python prints the `images=... image_tokens=... media_ms=...` line here; the log line is the
        // service's, and no Rust test asserts it.
        Ok(ids)
    }

    /// Python's `ServicePrompt._fit` (`service_prompt.py:356`): the answer cap settled against the
    /// context. An unset cap takes the room the context leaves; an over-room cap is a 400 unless the
    /// server fits caps, in which case it is shortened to the room and the shortening logged.
    fn fit(
        &self,
        ids: Vec<u32>,
        kwargs: &Map<String, Value>,
        max_new: i64,
        force: Option<&str>,
    ) -> Result<ChatPrepared, PrepareFailure> {
        let ctx = self.context_or_starting()?;
        let n = ids.len() as i64;
        let room = ctx - CTX_SLACK - n;
        let unset = max_new <= 0;
        let max_new = if unset || (self.fit_max_tokens && room < 1) {
            if room < 1 {
                return Err(PrepareFailure::Request(RequestError::Overflow(room_error(n, ctx))));
            }
            room
        } else if max_new > room {
            if !self.fit_max_tokens {
                return Err(PrepareFailure::Request(RequestError::Overflow(overflow_error(
                    n, max_new, ctx,
                ))));
            }
            log_shortening(max_new, room, n, ctx);
            room.max(1)
        } else {
            max_new
        };
        Ok(ChatPrepared {
            prompt: ChatPrompt::Ids(ids),
            thinking: self.thinking_on(kwargs, force.is_some_and(|f| !f.is_empty())),
            max_new,
        })
    }

    /// Python's `ctx = self.engine.max_context; if ctx <= 0: ...` (`service_prompt.py:265`/`:358`): the
    /// context to plan with, or Python's `EngineStarting` when the engine has none yet — it is starting,
    /// or a failed restart left no known context.
    fn context_or_starting(&self) -> Result<i64, PrepareFailure> {
        const ENGINE_STARTING: &str = "the engine is starting (a minute or two); try again shortly";
        let ctx = self.engine.max_context();
        if ctx > 0 {
            return Ok(ctx as i64);
        }
        if self.engine.starting() {
            return Err(PrepareFailure::Starting(ENGINE_STARTING.to_string()));
        }
        let known = self.engine.known_ctx();
        if known > 0 {
            return Ok(known as i64);
        }
        Err(PrepareFailure::Starting(ENGINE_STARTING.to_string()))
    }

    /// Python's `RawRoutes._apply_template`: llama.cpp's /apply-template — the chat template rendered for
    /// the request's `messages` (and optional `tools`, `tool_choice`, `response_format`, `reasoning_effort`,
    /// `chat_template_kwargs`, ...), without generating or taking a slot. The rendered prompt is the answer.
    pub fn apply_template(&mut self, req: &Value) -> Result<String, String> {
        let (messages, tools, kw) = self.dialect.openai_to_messages(req)?;
        let tool_choice = req.get("tool_choice").unwrap_or(&Value::Null);
        // The dialect's own forced opening; forced_call's `opening` takes the name as text, empty where
        // Python's is None.
        let (tools, _force) = forced_call(
            tool_choice,
            tools.as_ref(),
            Some(&|name: &str| self.dialect.forced_opening(if name.is_empty() { None } else { Some(name) })),
        )?;
        let response_format = req.get("response_format");
        check_format(response_format)?;
        // `kw.update(dialect.format_kwargs(response_format))`, then the server's thinking defaults.
        let mut kwargs: Map<String, Value> = kw.as_object().cloned().unwrap_or_default();
        kwargs.extend(self.dialect.format_kwargs(response_format.unwrap_or(&Value::Null)));
        let kwargs = self.thinking_kwargs(&kwargs)?;
        let tools_value: Option<Value> = tools.map(Value::Array);
        let (prompt, _, _) = self.render_text(&messages, tools_value.as_ref(), &kwargs)?;
        Ok(prompt)
    }

    /// Python's `ServicePrompt._check_images`: refuse, before rendering, a request whose images cannot
    /// reach the prompt. The vision engine must exist (a server started `--vision off` reads no images),
    /// a system message cannot hold an image, and every image's source must be present (Python's
    /// `not all(images)` — a missing or empty source is the usage refusal).
    fn check_images(&self, messages: &[Value], images: &[Value]) -> Result<(), String> {
        if self.vision.is_none() {
            return refuse_images(
                "this server was started without image input (--vision), so it cannot read images",
            );
        }
        let system: Vec<Value> = messages
            .iter()
            .filter(|m| m.get("role").and_then(Value::as_str) == Some("system"))
            .cloned()
            .collect();
        if !crate::frontend::images_of(&system).is_empty() {
            return refuse_images("a system prompt cannot hold an image");
        }
        if !images.iter().all(crate::qwen4::is_truthy) {
            return refuse_images(crate::image_source::IMAGE.usage);
        }
        Ok(())
    }

    /// Python's `video_on`: a video is readable while image input is on, the model reads video,
    /// and the encoder found FFmpeg. The console's `/props` reports it as the `video` modality
    /// and the `basalt` capability.
    pub fn video_on(&self) -> bool {
        // Python: `return self.video_state() is not None` — no vision engine, no video.
        let Some(vision) = self.vision.as_ref() else {
            return false;
        };
        // A model whose dialect states no video pad reads no video.
        if self.dialect.video_pad().is_empty() {
            return false;
        }
        let vision = vision.lock().unwrap_or_else(|e| e.into_inner());
        // Python: `state.startswith("on")` — the encoder answers `"off ..."` when it found no
        // FFmpeg, which reads as not on.
        vision
            .video_state()
            .is_some_and(|state| state.starts_with("on"))
    }

    /// Python's `ServicePrompt._check_videos`: refuse, before anything is read, a request whose videos
    /// cannot reach the prompt. The vision engine must exist (a server started `--vision off` reads no
    /// videos), the model must read video, a system or tool message cannot hold a video, every video's
    /// source must be present, and a part's `fps` / `max_frames` sampling must be in range.
    fn check_videos(&self, videos: &[Value]) -> Result<(), String> {
        if self.vision.is_none() {
            return refuse_images(
                "this server was started without image input (--vision), so it cannot read videos",
            );
        }
        if self.dialect.video_pad().is_empty() {
            return refuse_images("this model reads no video");
        }
        for item in videos {
            let role = item.get("role").and_then(Value::as_str).unwrap_or("");
            if role == "system" {
                return refuse_images("a system prompt cannot hold a video");
            }
            if role == "tool" {
                return refuse_images("a tool result cannot hold a video");
            }
            // Python's `not item.get("source")`: a missing or empty source is the usage refusal.
            let has_source = item.get("source").map(crate::qwen4::is_truthy).unwrap_or(false);
            if !has_source {
                return refuse_images(crate::image_source::VIDEO.usage);
            }
            // Python's `fps, frames = item.get("fps"), item.get("max_frames")`, each refused when it is
            // present and not null but not the shape and range the encoder reads: a bool is never a
            // number, fps a number in (0, 60], max_frames a whole number from 4 to 768.
            if let Some(fps) = item.get("fps").filter(|v| !v.is_null()) {
                let bad = fps.is_boolean()
                    || !fps.is_number()
                    || !fps.as_f64().map(|v| v > 0.0 && v <= 60.0).unwrap_or(false);
                if bad {
                    return refuse_images(&format!(
                        "a video's fps must be a number above 0 and at most 60, not {}",
                        crate::qwen4::py_repr(fps)
                    ));
                }
            }
            if let Some(frames) = item.get("max_frames").filter(|v| !v.is_null()) {
                let bad = frames.is_boolean()
                    || !(frames.is_i64() || frames.is_u64())
                    || !frames.as_i64().map(|v| v >= 4 && v <= 768).unwrap_or(false);
                if bad {
                    return refuse_images(&format!(
                        "a video's max_frames must be a whole number from 4 to 768, not {}",
                        crate::qwen4::py_repr(frames)
                    ));
                }
            }
        }
        Ok(())
    }

    /// Python's `ServicePrompt._video_state_check`: refuse the video when the encoder process reads none
    /// (no FFmpeg found); the reason is its own. The encoder's video capability, or the default when it
    /// has not said (a sidecar whose engine has not run, so `video_state` is None).
    fn video_state_check(&self) -> Result<(), String> {
        // Python's `getattr(self.vision, "video_state", ...)() or "off ..."`: the encoder's video
        // capability, else the default. An empty state is Python's falsy "", so it takes the default too.
        let state = self
            .vision
            .as_ref()
            .and_then(|v| v.lock().ok().and_then(|g| g.video_state()))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "off its encoder has not said whether it reads video".to_string());
        if !state.starts_with("on") {
            // Python's `state[4:].strip()`: drop the state's on/off prefix, then trim.
            let reason: String = state.chars().skip(4).collect();
            return refuse_images(&format!("this server cannot read video: {}", reason.trim()));
        }
        Ok(())
    }

    /// Python's `RawRoutes._count_tokens` (the text half): Anthropic's token count — how many tokens the
    /// request's prompt encodes to, without generating a reply. The conversion mirrors the chat path's
    /// (`anthropic_to_messages` with the server's own thinking default and the dialect's late-system
    /// placement), then `forced_call` / `stop_strings` / `anthropic_format` exactly as the route does.
    /// The media half (`count_media_tokens`, which encodes images and videos through the vision engine)
    /// is not wired yet, so a request carrying media is refused.
    pub fn count_tokens(&mut self, req: &Value) -> Result<usize, String> {
        let (messages, tools, kw) =
            anthropic_to_messages(req, self.anthropic_think_unasked, self.dialect.late_system())?;
        let tool_list: Option<Vec<Value>> = tools.list.as_ref().and_then(|list| list.as_array().cloned());
        // The dialect's own forced opening; forced_call's `opening` takes the name as text, empty where
        // Python's is None. A tool choice the request cannot honour is the request's own 400.
        let (forced_tools, force) = forced_call(
            req.get("tool_choice").unwrap_or(&Value::Null),
            tool_list.as_ref(),
            Some(&|name: &str| self.dialect.forced_opening(if name.is_empty() { None } else { Some(name) })),
        )?;
        // The same 400 as the request itself.
        stop_strings(Some(req))?;
        // The schema the prompt states is counted too.
        let format = anthropic_format(req)?;
        let mut kwargs: Map<String, Value> = kw.as_object().cloned().unwrap_or_default();
        kwargs.extend(self.dialect.format_kwargs(format.as_ref().unwrap_or(&Value::Null)));
        // Python's `_prompt_ids` gates media before rendering: a request whose images cannot reach the
        // prompt is refused (no vision engine, a system image, an empty source), and a video likewise
        // (`_check_videos` for each, then `_video_state_check` once the engine has run). What follows the
        // gates is Python's `count_media_tokens`: the encode, the videos' spliced text, the prompt's
        // render and the images' pad expansion, counted even for an over-context prompt.
        let media = media_of(&messages);
        if !media.is_empty() {
            let images: Vec<Value> = media
                .iter()
                .filter(|m| m.get("type").and_then(Value::as_str) == Some("image"))
                .map(|m| m.get("source").cloned().unwrap_or(Value::Null))
                .collect();
            if !images.is_empty() {
                self.check_images(&messages, &images)?;
            }
            let videos: Vec<Value> = media
                .iter()
                .filter(|m| m.get("type").and_then(Value::as_str) == Some("video"))
                .cloned()
                .collect();
            if !videos.is_empty() {
                self.check_videos(&videos)?;
                // Python's `_prompt_ids`: when the vision encoder is in the engine (`--vision dynamic`),
                // the engine must be loaded so its encoder can answer the video state check.
                let in_engine = match &self.vision {
                    Some(v) => v.lock().map(|g| g.in_engine).unwrap_or(false),
                    None => false,
                };
                if in_engine {
                    if !self.fifo.acquire_timeout(crate::service_load::LOAD_FIFO_TIMEOUT) {
                        return Err("waiting for the model's turn".to_string());
                    }
                    let loaded = self.ensure_loaded();
                    self.fifo.release();
                    loaded.map_err(|e| e.message().to_string())?;
                }
                self.video_state_check()?;
            }
            let tools_value: Option<Value> = forced_tools.map(Value::Array);
            return self.count_media_tokens(
                &messages,
                &media,
                tools_value.as_ref(),
                &kwargs,
                force.as_deref(),
            );
        }
        let tools_value: Option<Value> = forced_tools.map(Value::Array);
        let ids = self.encode_prompt(&messages, tools_value.as_ref(), &kwargs, None, force.as_deref())?;
        Ok(ids.len())
    }

    /// Python's `drop_embeddings`: unlink this request's image embeddings file if it is still there. A run
    /// removes it at the end; a request whose client left before the run began ends here.
    fn drop_embeddings(&mut self) {
        let path = self.embeddings.borrow_mut().take();
        if let Some(path) = path {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Give `held` bytes back to the images-waiting budget (Python's `finally: self.images_waiting -= held`).
    fn release_images_waiting(&self, held: usize) {
        if let Ok(mut waiting) = self.images_waiting.lock() {
            *waiting = waiting.saturating_sub(held);
        }
    }

    /// Python's `ServicePrompt.count_media_tokens`: count even an over-context prompt. No generation will
    /// consume the embeddings. The gates (`_check_images`, `_check_videos`, `_video_state_check`) run before
    /// this, in [`ServiceCore::count_tokens`], as `_prompt_ids` runs them before `_encode_media`; what is
    /// left is the encode, the videos' spliced text, the prompt's render and the images' pad expansion,
    /// with the embeddings file dropped whatever happens (Python's `finally`).
    fn count_media_tokens(
        &mut self,
        messages: &[Value],
        media: &[Value],
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
        force: Option<&str>,
    ) -> Result<usize, String> {
        // Python's `self.embeddings.path = None`: a fresh file for this count, whatever the last request left.
        *self.embeddings.borrow_mut() = None;
        let image_count = media
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("image"))
            .count();
        let has_videos = media
            .iter()
            .any(|m| m.get("type").and_then(Value::as_str) == Some("video"));
        let result = (|| -> Result<usize, String> {
            let (results, _ms) = self.encode_items(media)?;
            // Each video's marker becomes its groups' text before the prompt is tokenized.
            let spliced: Option<Vec<String>> = if !has_videos {
                None
            } else {
                Some(
                    results
                        .iter()
                        .filter_map(|r| match r {
                            crate::media_file::Rows::Video(video) => {
                                Some(self.dialect.video_text(&video.times, video.rows as usize))
                            }
                            crate::media_file::Rows::Image(_) => None,
                        })
                        .collect(),
                )
            };
            let mut ids = self.encode_prompt(messages, tools, kwargs, spliced.as_deref(), force)?;
            if image_count > 0 {
                let counts: Vec<i64> = results
                    .iter()
                    .filter_map(|r| match r {
                        crate::media_file::Rows::Image(tokens) => Some(*tokens),
                        crate::media_file::Rows::Video(_) => None,
                    })
                    .collect();
                ids = self.expand_images(&ids, &counts)?;
            }
            Ok(ids.len())
        })();
        self.drop_embeddings();
        result
    }

    /// Python's `ServicePrompt._encode_items`: read the request's images and videos and encode them into one
    /// embeddings file (setting [`ServiceCore::embeddings`]'s path), in prompt order; return each item's
    /// result (an image's token count, a video's [`crate::media_file::VideoRows`]) and the milliseconds the
    /// encode took. The read happens before the fifo (a slow source must not hold the turn); the encode
    /// happens under it (the encoder and a running engine must not use the GPU together), with the
    /// images-waiting budget checked and released around both. A refusal is the `Err` for the caller to
    /// render.
    fn encode_items(&mut self, media: &[Value]) -> Result<(Vec<crate::media_file::Rows>, f64), String> {
        const POISONED: &str = "the vision encoder's lock is poisoned";
        let vision = match &self.vision {
            Some(v) => Arc::clone(v),
            None => {
                return Err(
                    "this server was started without image input (--vision), so it cannot read images"
                        .to_string(),
                )
            }
        };
        let image_sources: Vec<String> = media
            .iter()
            .filter(|m| m.get("type").and_then(Value::as_str) == Some("image"))
            .filter_map(|m| m.get("source").and_then(Value::as_str).map(str::to_string))
            .collect();
        let has_videos = media
            .iter()
            .any(|m| m.get("type").and_then(Value::as_str) == Some("video"));

        // Read the request's media before the fifo: a slow source must not hold the turn. Videos are read
        // one at a time and capped by VIDEO_REQUEST_BYTES. `held` is what the images-waiting budget
        // charges: each distinct image source once (Python dedupes the repeated objects `read` returns;
        // Rust's `read` clones, so dedupe by source) plus every video.
        let (datas, held): (Vec<Vec<u8>>, usize) = {
            let mut guard = vision.lock().map_err(|_| POISONED.to_string())?;
            let images = if image_sources.is_empty() {
                Vec::new()
            } else {
                guard.read(&image_sources, Some(&self.image_sources))?
            };
            let mut image_iter = images.into_iter();
            let mut placed: Vec<Vec<u8>> = Vec::with_capacity(media.len());
            let mut counted: HashSet<&str> = HashSet::new();
            let mut source_idx = 0usize;
            let mut video_bytes = 0usize;
            let mut held = 0usize;
            for item in media {
                if item.get("type").and_then(Value::as_str) == Some("image") {
                    let data = match image_iter.next() {
                        Some(data) => data,
                        None => return Err("an image place was not read".to_string()),
                    };
                    if let Some(source) = image_sources.get(source_idx) {
                        if counted.insert(source.as_str()) {
                            held += data.len();
                        }
                    }
                    source_idx += 1;
                    placed.push(data);
                } else {
                    let source = item.get("source").and_then(Value::as_str).unwrap_or("");
                    let data = guard.read_video(source, Some(&self.image_sources))?;
                    video_bytes += data.len();
                    held += data.len();
                    if video_bytes > crate::vision::VIDEO_REQUEST_BYTES {
                        return Err(format!(
                            "the request's videos are larger than {} MiB",
                            crate::vision::VIDEO_REQUEST_BYTES >> 20
                        ));
                    }
                    placed.push(data);
                }
            }
            (placed, held)
        };

        // Python's `images_waiting` budget: too many decoded images across every request is the model's
        // busy, not a queue behind an unbounded pile.
        {
            let mut waiting = self.images_waiting.lock().map_err(|_| POISONED.to_string())?;
            if *waiting + held > crate::vision::IMAGE_WAITING_BYTES {
                return Err("too many images are waiting to be encoded; try again shortly".to_string());
            }
            *waiting += held;
        }

        // Encode under the fifo: the encoder and a running engine must not use the GPU together. The budget
        // is returned whatever happens (Python's `finally`).
        if !self.fifo.acquire_timeout(crate::service_load::LOAD_FIFO_TIMEOUT) {
            self.release_images_waiting(held);
            return Err("waiting for the model's turn".to_string());
        }
        let outcome = (|| -> Result<(Vec<crate::media_file::Rows>, f64), String> {
            let mut guard = vision.lock().map_err(|_| POISONED.to_string())?;
            // Python's `if getattr(self.vision, "in_engine", False) or self._vision_down(): ensure_loaded()`.
            let in_engine = guard.in_engine;
            if in_engine || self.vision_down() {
                self.ensure_loaded().map_err(|e| e.message().to_string())?;
            }
            let started = std::time::Instant::now();
            let (combined, rows) = if has_videos {
                let video_max_tokens = self.video_max_tokens;
                let jobs: Vec<crate::vision::Job> = media
                    .iter()
                    .zip(datas.iter())
                    .map(|(item, data)| {
                        let kind = item.get("type").and_then(Value::as_str).unwrap_or("").to_string();
                        let opts = if kind == "image" {
                            None
                        } else {
                            let mut map: std::collections::BTreeMap<String, Value> =
                                std::collections::BTreeMap::new();
                            map.insert("max_tokens".to_string(), json!(video_max_tokens));
                            for key in ["fps", "max_frames"] {
                                if let Some(value) = item.get(key) {
                                    map.insert(key.to_string(), value.clone());
                                }
                            }
                            Some(map)
                        };
                        (kind, data.clone(), opts)
                    })
                    .collect();
                guard.encode_media(&jobs)?
            } else {
                guard.encode(&datas)?
            };
            *self.embeddings.borrow_mut() = Some(combined.path().to_string_lossy().to_string());
            let ms = started.elapsed().as_secs_f64() * 1000.0;
            Ok((rows, ms))
        })();
        self.fifo.release();
        self.release_images_waiting(held);
        outcome
    }

    /// Python's `effort_tiers`'s `request` closure: the kwargs a probe conversation renders with for a tier
    /// spelling, and the rendered prompt (`None`: the template refuses it).
    fn request_probe(&mut self, probe: &[Value], spelling: Option<&str>) -> (Map<String, Value>, Option<String>) {
        let base = match spelling {
            Some(spelling) => effort_kwargs_to_map(&json!(spelling)).unwrap_or_default(),
            None => Map::new(),
        };
        let kwargs = self.thinking_kwargs(&base).unwrap_or(base);
        match self.render_text(probe, None, &kwargs) {
            Ok((prompt, _, _)) => (kwargs, Some(prompt)),
            Err(_) => (kwargs, None),
        }
    }

    /// Python's `ServicePrompt.effort_tiers`: (the supported efforts, the default effort) of this model, read from
    /// what its template does with each. Every client tier and `none` takes the request's path on a probe
    /// conversation; tiers that render the same prompt are one level. The result is cached per server default.
    pub fn effort_tiers(&mut self) -> (Vec<String>, Option<String>) {
        if !self.dialect.caps().supports_reasoning_effort {
            return (vec!["none".to_string()], None);
        }
        if let Some((cached_key, cached)) = &self.effort_probe {
            if cached_key == &self.reasoning_effort {
                return cached.clone();
            }
        }
        let probe = vec![json!({"role": "user", "content": "hi"})];
        let mut levels: Vec<(String, String)> = Vec::new(); // rendered prompt -> level name, highest first
        for tier in EFFORT_TIERS {
            let (kwargs, rendered) = self.request_probe(&probe, Some(tier));
            let thinking_off = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
            let rendered = match (rendered, thinking_off) {
                (Some(rendered), false) => rendered,
                _ => continue,
            };
            let eff = kwargs.get("reasoning_effort").cloned().unwrap_or(Value::Null);
            let names_an_effort = !(eff.is_null() || eff.as_str() == Some(""));
            let native = if names_an_effort {
                self.dialect.effort_level(&eff).unwrap_or(Value::Null)
            } else {
                json!(tier)
            };
            let label = match native.as_str() {
                Some(name) if EFFORT_TIERS.contains(&name) => name.to_string(),
                _ => tier.to_string(),
            };
            if !levels.iter().any(|(seen, _)| seen == &rendered) {
                levels.push((rendered, label));
            }
        }
        let (kwargs, rendered) = self.request_probe(&probe, None);
        let thinking_off = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) == Some(false);
        let mut default = if thinking_off {
            Some("none".to_string())
        } else {
            rendered.as_ref().and_then(|r| levels.iter().find(|(seen, _)| seen == r).map(|(_, label)| label.clone()))
        };
        let (_, none_rendered) = self.request_probe(&probe, Some("none"));
        let none_same = self.dialect.none_effort()
            && none_rendered
                .as_ref()
                .map(|r| levels.iter().any(|(seen, _)| seen == r))
                .unwrap_or(false);
        if none_same && default.as_deref() == Some("none") {
            if let Some(rendered) = &none_rendered {
                if let Some((_, label)) = levels.iter().find(|(seen, _)| seen == rendered) {
                    default = Some(label.clone());
                }
            }
        }
        let mut supported: Vec<String> = levels.into_iter().map(|(_, label)| label).collect();
        if !none_same {
            supported.push("none".to_string());
        }
        let result = (supported, default);
        self.effort_probe = Some((self.reasoning_effort.clone(), result.clone()));
        result
    }

    /// Python's `ServicePrompt.supported_efforts`.
    pub fn supported_efforts(&mut self) -> Vec<String> {
        self.effort_tiers().0
    }

    /// Python's `ServicePrompt.default_effort`.
    pub fn default_effort(&mut self) -> Option<String> {
        self.effort_tiers().1
    }

    /// Python's `ServicePrompt.reasoning_entry`: the `reasoning` object of this model's row in /v1/models.
    pub fn reasoning_entry(&mut self) -> Map<String, Value> {
        let (supported, default) = self.effort_tiers();
        let mut out = Map::new();
        out.insert("supported_efforts".into(), json!(supported));
        out.insert(
            "default_effort".into(),
            match default {
                Some(default) => json!(default),
                None => Value::Null,
            },
        );
        out
    }
}

#[cfg(test)]
mod tests {
    // Mirrors the Python tests named in the module header.
    use super::*;
    use serde_json::json;

    /// A complete `<tool_call>` block the parser read as text — not needed here; the done-line tests below
    /// build their own figures. (Kept out: this module has no tool markup.)

    #[test]
    fn constants_match_the_python_module() {
        assert_eq!(REASONING_CLOSE, "\n</think>\n\n");
        assert_eq!(REASONING_WRAP_UP, "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n");
        assert_eq!(GREEDY_DROPS, ["presence_penalty", "frequency_penalty", "repetition_penalty", "penalty_last_n"]);
        assert_eq!(ANSWER_ROOM_MIN_CAP, 32);
        assert_eq!(ANSWER_RESERVE_MIN, 512);
        assert_eq!(WRAP_SOFT_MAX, 32);
        assert_eq!(QUOTE_CONTINUE_MAX, 8);
        assert_eq!(RATE_SAMPLES, 1024);
        assert_eq!(LOG_FIRST_LINES, 300);
        assert_eq!(LOG_MAX_LINES, 500);
        assert_eq!(REQUESTS_SHOWN, 12);
        assert_eq!(BEST_MIN_OUT, 256);
        assert_eq!(BEST_MIN_READ, 4096);
        assert_eq!(MIN_RATE_TOKENS, 16);
        assert_eq!(MIN_PP_RATE_TOKENS, 512);
        assert!(KV_GROW_ERR.starts_with("the KV pool had no room for this conversation"));
        assert_eq!(effort_text("low").unwrap(), "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.");
        assert_eq!(effort_text("medium").unwrap(), "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary elaboration.");
        assert_eq!(effort_text("high"), None);
    }

    #[test]
    fn slot_tag_names_the_slot() {
        assert_eq!(slot_tag(None), "s?");
        assert_eq!(slot_tag(Some(0)), "s1");
        assert_eq!(slot_tag(Some(1)), "s2");
    }

    #[test]
    fn refuse_images_carries_the_reason() {
        // Python's `_refuse_images`: the log line is the side effect; the `Err` is the ValueError.
        let err: Result<Value, String> = refuse_images("the prompt and its images do not match");
        assert_eq!(err.unwrap_err(), "the prompt and its images do not match");
    }

    #[test]
    fn outcome_carries_the_status_reason_and_fields() {
        let mut fields = Map::new();
        fields.insert("ram_free_mib".into(), Value::from(100));
        let outcome = Outcome::new("no ram", Some("the GPU state does not fit"), fields);
        assert_eq!(outcome, "no ram");
        assert_eq!(outcome.status, "no ram");
        assert_eq!(outcome.reason.as_deref(), Some("the GPU state does not fit"));
        assert_eq!(outcome.fields["ram_free_mib"], Value::from(100));
        assert_eq!(Outcome::new("busy", None, Map::new()).reason, None);
    }

    #[test]
    fn the_ram_refusal_names_the_numbers() {
        // test_parking.py::test_a_floor_refusal_names_the_floor + test_sleep.py's assertions.
        let refusal = RamShort::new(100, 3000, 3072, true);
        assert_eq!(
            refusal.to_string(),
            "RAM: 100 MiB free, 3000 MiB of GPU state to hold and the 3072 MiB floor to keep"
        );
        assert!(refusal.to_string().contains("MiB floor"));
        assert_eq!(refusal.fields()["ram_free_mib"], Value::from(100));
        assert_eq!(refusal.fields()["state_mib"], Value::from(3000));
        assert_eq!(refusal.fields()["keep_mib"], Value::from(3072));
        let plain = RamShort::new(100, 3000, 2048, false);
        assert_eq!(
            plain.to_string(),
            "RAM: 100 MiB free, 3000 MiB of GPU state to hold and 2048 MiB to keep"
        );
    }

    #[test]
    fn prompt_tokens_seen_counts_a_cancelled_read() {
        // test_load_progress.py::test_prompt_tokens_seen
        let mut last = RunStats::default();
        last.finish = Some("cancel".into());
        last.reused = Some(1000);
        last.prompt_read = Some(2000);
        assert_eq!(prompt_tokens_seen(98179, &last), 3000);

        last.finish = Some("stop".into());
        assert_eq!(prompt_tokens_seen(98179, &last), 98179); // read in full: all of it

        let older = RunStats { finish: Some("cancel".into()), reused: Some(0), ..Default::default() };
        assert_eq!(prompt_tokens_seen(98179, &older), 98179); // an older engine

        assert_eq!(prompt_tokens_seen(98179, &RunStats::default()), 98179); // no DONE at all
        assert_eq!(prompt_tokens_seen(10, &last_with_read(50, 1000)), 10); // never past the prompt
    }

    fn last_with_read(prompt_read: i64, reused: i64) -> RunStats {
        RunStats { finish: Some("cancel".into()), prompt_read: Some(prompt_read), reused: Some(reused), ..Default::default() }
    }

    #[test]
    fn spill_of_takes_the_expert_words_and_leaves_them_out() {
        // test_engine_events.py::test_spill_in_metrics
        let mut info = json!({"expert_slots": 9, "spill_experts": 320, "spill_total": 15360, "spill_bytes": 2751463424_i64})
            .as_object()
            .unwrap()
            .clone();
        let spill = spill_of(&mut info).unwrap();
        assert_eq!(spill["experts"], json!(320));
        assert_eq!(spill["total"], json!(15360));
        assert_eq!(spill["bytes"], json!(2751463424_i64));
        assert_eq!(info, json!({"expert_slots": 9}).as_object().unwrap().clone()); // the raw words leave the engine block

        let mut none = json!({"spill_experts": 0, "spill_total": 15360, "spill_bytes": 0})
            .as_object()
            .unwrap()
            .clone();
        assert!(spill_of(&mut none).is_none());

        let empty = Map::new();
        assert!(spill_of(&mut empty.clone()).is_none()); // an engine that reports no spill
    }

    #[test]
    fn done_line_leaves_the_fields_out_without_a_tally() {
        // test_done_line_tallies.py
        let line = done_line(Some(0), 10, 5, "stop", false, None, None, 0.0, None, None, None, None);
        assert!(line.starts_with("[server] s1 done  "));
        assert!(!line.contains("hit="));
        assert!(!line.contains("pcie="));

        let line = done_line(Some(1), 10, 5, "stop", false, None, None, 0.0, None, Some(0.5), Some(0.25), None);
        assert!(line.contains("hit=50.0%  pcie=25.0%"));
        assert!(line.starts_with("[server] s2 done  "));

        let line = done_line(Some(0), 10, 5, "stop", false, None, None, 0.0, None, Some(0.9), None, None);
        assert!(line.contains("hit=90.0%"));
        assert!(!line.contains("pcie="));

        let line = done_line(Some(0), 10, 5, "stop", false, None, None, 0.0, None, None, Some(0.25), None);
        assert!(line.contains("pcie=25.0%"));
        assert!(!line.contains("hit="));

        let line = done_line(Some(0), 10, 5, "stop", false, None, None, 0.0, None, None, None, Some(0.1));
        assert!(line.contains("ssd=10.0%"));
        assert!(!line.contains("hit="));
    }

    #[test]
    fn the_done_line_formats_every_figure() {
        // test_live_usage.py::test_done_line_formats
        let mut last = RunStats::default();
        last.prompt_ms = Some(1200.0);
        last.decode_ms = Some(8560.0);
        last.generated = Some(412);
        last.reused = Some(3700);
        last.drafts_offered = Some(100);
        last.drafts_accepted = Some(65);
        let tm = request_timings(3838, 412, &last, 0, 0).unwrap();
        // 138 newly read tokens: the time, no rate; drafts give acc and dl
        assert_eq!(
            done_line(Some(0), 3838, 412, "stop", false, Some(&tm), Some(1.3), 40.0, Some(2.9), Some(0.897), Some(0.393), None),
            "[server] s1 done  pp=3838/3700c 1.2s  tg=412 48.1t/s acc=65% dl=2.9  ttft=1.3s  end=stop  hit=89.7%  pcie=39.3%"
        );

        // 512 or more newly read tokens: the read rate, and no cache
        let mut last = RunStats::default();
        last.prompt_ms = Some(4000.0);
        last.decode_ms = Some(500.0);
        last.generated = Some(5);
        let tm = request_timings(2000, 5, &last, 0, 0).unwrap();
        assert_eq!(
            done_line(Some(2), 2000, 5, "length", false, Some(&tm), Some(4.1), 9.0, None, None, None, None),
            "[server] s3 done  pp=2000/0c 4.0s 500t/s  tg=5 10.0t/s  ttft=4.1s  end=length"
        );

        let mut last = RunStats::default();
        last.prompt_ms = Some(1000.0);
        last.decode_ms = Some(500.0);
        last.generated = Some(5);
        let tm = request_timings(512, 5, &last, 0, 0).unwrap();
        assert!(done_line(Some(0), 512, 5, "stop", false, Some(&tm), Some(1.0), 9.0, None, None, None, None).contains(" 1.0s 512t/s"));

        let mut last = RunStats::default();
        last.prompt_ms = Some(1000.0);
        last.decode_ms = Some(500.0);
        last.generated = Some(5);
        let tm = request_timings(511, 5, &last, 0, 0).unwrap();
        assert!(done_line(Some(0), 511, 5, "stop", false, Some(&tm), Some(1.0), 9.0, None, None, None, None).contains("pp=511/0c 1.0s  "));

        // no drafting: no acc, no dl; a cancel
        let mut last = RunStats::default();
        last.prompt_ms = Some(30.0);
        last.decode_ms = Some(200.0);
        last.generated = Some(10);
        last.reused = Some(3838);
        let tm = request_timings(3839, 10, &last, 0, 0).unwrap();
        assert_eq!(
            done_line(Some(0), 3839, 10, "cancel", true, Some(&tm), Some(0.2), 50.0, Some(3.0), None, None, None),
            "[server] s1 done  pp=3839/3838c 0.0s  tg=10 50.0t/s  ttft=0.2s  end=cancelled"
        );

        // no engine clock: the wall rate from 16 tokens, no prompt timing
        assert_eq!(
            done_line(Some(0), 100, 0, "stop", false, None, None, 0.0, None, None, None, None),
            "[server] s1 done  pp=100/0c  tg=0  end=stop"
        );
        assert_eq!(
            done_line(None, 100, 7, "error", false, None, Some(0.5), 21.0, None, None, None, None),
            "[server] s? done  pp=100/0c  tg=7  ttft=0.5s  end=error"
        );
        assert!(done_line(Some(0), 100, 20, "stop", false, None, Some(0.5), 21.0, None, None, None, None).contains("tg=20 21.0t/s"));
    }

    #[test]
    fn the_read_figures_come_from_the_runs_that_reported_them() {
        // test_net_read_ms.py::OneDone
        let mut state = crate::engine_stats::RunState::default();
        state.parse_done("DONE 4 20 40.0 30.0 stop 0 0 0 0 0 0 0 0.0 20 0 2 12.5", None, None);
        let t = request_timings(20, 4, &state.last, 0, 0).unwrap();
        assert_eq!(t.read_ms, Some(12.5));
        assert_eq!(t.read_per_second, Some(1600.0)); // 20 newly read tokens over 12.5 ms
        // the figures an existing consumer reads are as they were
        assert_eq!(t.prompt_ms, 40.0);
        assert_eq!(t.prompt_per_second, Some(500.0)); // 20 / 0.040 s

        state.parse_done("DONE 4 20 40.0 30.0 stop 0 0 12 0 0 0 0 0.0 8 0 2 10.0", None, None);
        let t = request_timings(20, 4, &state.last, 0, 0).unwrap();
        assert_eq!(t.cache_n, 12);
        assert_eq!(t.prompt_n, 8);
        assert_eq!(t.read_per_second, Some(800.0)); // the 8 read tokens, not the 20

        // test_net_read_ms.py::YieldedResumed — the merged request figures (the engine-side carry is
        // engine_stats' own; here the merged `last` is what request_timings reads).
        let mut last = RunStats::default();
        last.prompt_ms = Some(420.0);
        last.reused = Some(100);
        last.prompt_read = Some(350);
        last.read_ms = Some(330.0);
        last.read_n = Some(750);
        let t = request_timings(800, 3, &last, 0, 0).unwrap();
        assert_eq!(t.read_ms, Some(330.0));
        assert_eq!(t.prompt_n, 700);
        assert_eq!(t.read_per_second, Some(py_round(750.0 / 0.330, 1)));
    }

    #[test]
    fn windows_and_drafts_join_the_timings_only_when_reported() {
        let mut last = RunStats::default();
        last.prompt_ms = Some(100.0);
        last.decode_ms = Some(10.0);
        last.generated = Some(2);
        last.drafts_offered = Some(4);
        last.drafts_accepted = Some(1);
        let t = request_timings(10, 2, &last, 3, 6).unwrap();
        assert_eq!(t.decode_windows, Some((3, 6)));
        assert_eq!(t.draft_n, Some(4));
        assert_eq!(t.draft_n_accepted, Some(1));

        let t = request_timings(10, 2, &last, 0, 0).unwrap();
        assert_eq!(t.decode_windows, None);
    }

    #[test]
    fn the_effective_cap_follows_the_live_or_the_recorded_figures() {
        // test_resume_effective_cap.py's handoff computation, with the engine's pieces handed in directly.
        let pp = ProgressState { cap: Some(482), prompt: Some(7702), ..Default::default() };
        // Live: the progress state's cap is the pass's cap; the room is what is left of the cap.
        assert_eq!(pass_effective(None, &pp, 8192, 482, 482, 326, 326, true, false, true), (482, 156, false));

        // Recorded: the last run's effective cap wins over the progress state's.
        let fresh = RunStats { effective_cap: Some(200), effective_prompt: Some(100), ..Default::default() };
        let pp2 = ProgressState { cap: Some(482), ..Default::default() };
        let (pass_cap, room, hit) = pass_effective(Some(&fresh), &pp2, 0, 482, 482, 0, 0, false, false, false);
        assert_eq!((pass_cap, room, hit), (200, 200, false));

        // rest_of_ctx: the context's room past the slack and the effective prompt.
        let (pass_cap, room, _) = pass_effective(Some(&fresh), &pp2, 200, 482, 482, 0, 0, true, false, false);
        assert_eq!((pass_cap, room), (200, 92)); // 200 - 8 - 100 - 0

        // A drained pass whose last run ended on the cap has hit it.
        let drained = RunStats { finish: Some("length".into()), ..Default::default() };
        let (_, _, hit) = pass_effective(Some(&drained), &ProgressState::default(), 0, 482, 100, 50, 50, false, true, false);
        assert!(hit);

        // The room never goes negative.
        let (_, room, hit) = pass_effective(None, &ProgressState::default(), 0, 100, 40, 90, 90, false, false, false);
        assert_eq!((room, hit), (0, true));
    }

    #[test]
    fn the_reasoning_budget_reads_every_field_and_rejects_the_rest() {
        let req = json!({"reasoning_budget_tokens": 100, "thinking_budget_tokens": 200});
        assert_eq!(reasoning_budget(&req, 0, true).unwrap(), Some(100));

        let req = json!({"reasoning_budget_tokens": null, "thinking_budget_tokens": 7});
        assert_eq!(reasoning_budget(&req, 0, true).unwrap(), Some(7)); // a null field falls through

        let req = json!({"thinking": {"budget_tokens": 50}});
        assert_eq!(reasoning_budget(&req, 0, false).unwrap(), Some(50)); // Anthropic's

        assert_eq!(reasoning_budget(&json!({}), 300, true).unwrap(), Some(300)); // the default
        assert_eq!(reasoning_budget(&json!({}), 300, false).unwrap(), None);

        assert_eq!(reasoning_budget(&json!({"reasoning_budget_tokens": 0}), 0, true).unwrap(), None);
        assert_eq!(reasoning_budget(&json!({"reasoning_budget": -1}), 0, true).unwrap(), None); // llama.cpp's no-cap

        assert_eq!(reasoning_budget(&json!({"reasoning_budget_tokens": 64.0}), 0, true).unwrap(), Some(64)); // a whole float

        assert!(reasoning_budget(&json!({"reasoning_budget_tokens": 3.5}), 0, true).is_err());
        assert!(reasoning_budget(&json!({"reasoning_budget_tokens": "abc"}), 0, true).is_err());
        assert!(reasoning_budget(&json!({"reasoning_budget_tokens": true}), 0, true).is_err());
        let err = reasoning_budget(&json!({"reasoning_budget_tokens": "abc"}), 0, true).unwrap_err();
        assert_eq!(err, "reasoning_budget_tokens: expected a whole number (0 = none), not 'abc'");
    }

    #[test]
    fn the_defaults_fill_what_the_request_leaves_out() {
        let defaults: Map<String, Value> = json!({"temperature": 0.7, "top_p": 0.9, "presence_penalty": 0.1})
            .as_object()
            .unwrap()
            .clone();

        // A greedy request (temperature 0) takes no default penalty.
        let out = with_defaults(Some(&json!({"temperature": 0})), &defaults);
        assert_eq!(out, json!({"temperature": 0, "top_p": 0.9}));

        // None values in the request are ignored; the request's fields win, the rest of the defaults stay
        // (the penalty is only dropped for a greedy request).
        let out = with_defaults(Some(&json!({"temperature": 0.5, "top_p": null})), &defaults);
        assert_eq!(out, json!({"temperature": 0.5, "top_p": 0.9, "presence_penalty": 0.1}));

        // No defaults: the request as it is.
        assert_eq!(with_defaults(Some(&json!({"a": 1})), &Map::new()), json!({"a": 1}));

        // No request: the defaults alone (Python answers None; this answers Null).
        assert_eq!(with_defaults(None, &defaults), json!({"temperature": 0.7, "top_p": 0.9, "presence_penalty": 0.1}));
        assert_eq!(with_defaults(None, &Map::new()), Value::Null);
    }

    #[test]
    fn the_answer_reserve_splits_the_cap() {
        assert_eq!(answer_reserve(&AnswerRoom::Auto, 10), 0); // too small to split
        assert_eq!(answer_reserve(&AnswerRoom::Auto, 100), 50); // min(max(512, 25), 50)
        assert_eq!(answer_reserve(&AnswerRoom::Auto, 400), 200); // min(max(512, 100), 200)
        assert_eq!(answer_reserve(&AnswerRoom::Auto, 4000), 1000); // min(max(512, 1000), 2000)
        assert_eq!(answer_reserve(&AnswerRoom::Tokens(300), 1000), 300);
        assert_eq!(answer_reserve(&AnswerRoom::Tokens(2000), 1000), 999); // thinking keeps one token
        assert_eq!(answer_reserve(&AnswerRoom::Tokens(0), 1000), 0);
    }

    #[test]
    fn the_answer_budget_leaves_room_for_the_answer() {
        let room = AnswerRoom::Auto;
        let reserve = answer_reserve(&room, 4000); // 1000
        assert_eq!(reserve, 1000);

        // No reserve: the budget stands.
        assert_eq!(answer_budget(&json!({}), 100, Some(50), 0, false, 0, &room.label()).unwrap(), Some(50));

        // An explicit non-positive budget opts out.
        let req = json!({"reasoning_budget_tokens": 0});
        assert_eq!(answer_budget(&req, 4000, Some(3000), reserve, false, 0, &room.label()).unwrap(), Some(3000));

        // Without an explicit budget the room caps it.
        let req = json!({});
        assert_eq!(answer_budget(&req, 4000, Some(3500), reserve, false, 0, &room.label()).unwrap(), Some(3000));
        assert_eq!(answer_budget(&req, 4000, None, reserve, false, 0, &room.label()).unwrap(), Some(3000));

        // A smaller budget stands.
        assert_eq!(answer_budget(&req, 4000, Some(100), reserve, false, 0, &room.label()).unwrap(), Some(100));

        // The wrap-up comes out of the thinking's share when it fits.
        assert_eq!(answer_budget(&req, 4000, None, reserve, true, 100, &room.label()).unwrap(), Some(2900));
    }
}

#[cfg(test)]
mod service_core_state_tests {
    use super::*;
    use serde_json::json;

    // A scripted engine double. Python's MockEngine carries no `alive`, so `loaded()` is true for it;
    // the router tests' SwapEngine does, and this models both.
    struct FakeEngine {
        max_context: u64,
        alive: Option<bool>,
        model_path: Option<String>,
        /// Python's `engine.starting`: a restart is under way, so the engine has no context size yet.
        starting: bool,
        /// Python's `engine.takes_text`: the engine tokenizes a text prompt itself (INFO text_prompt).
        takes_text: bool,
    }
    impl EngineFacts for FakeEngine {
        fn max_context(&self) -> u64 {
            self.max_context
        }
        fn alive(&self) -> Option<bool> {
            self.alive
        }
        fn model_path(&self) -> Option<String> {
            self.model_path.clone()
        }
        fn starting(&self) -> bool {
            self.starting
        }
        fn takes_text(&self) -> bool {
            self.takes_text
        }
    }

    // Python's test_thinking_literals TagTokenizer: the byte tokenizer with the thinking and call markers
    // as control tokens, as Qwen's tokenizer has them.
    #[derive(Clone, Copy)]
    struct TagTokenizer;
    const TAG_SPECIALS: [&str; 11] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    impl CoreTokenizer for TagTokenizer {
        fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], _cuts: &[usize]) -> Vec<u32> {
            crate::text::byte_encode(text, parse_special, plain, &TAG_SPECIALS)
        }
    }
    impl ControlSource for TagTokenizer {
        fn control_literals(&self) -> Vec<String> {
            TAG_SPECIALS.iter().map(|s| s.to_string()).collect()
        }
    }
    impl DetokSource for TagTokenizer {
        const HAS_TOKEN_BYTES: bool = false;
        fn decode_all(&self, ids: &[u32]) -> String {
            let mut raw: Vec<u8> = Vec::new();
            for &t in ids {
                if t >= 256 {
                    if let Some(s) = TAG_SPECIALS.get((t - 256) as usize) {
                        raw.extend_from_slice(s.as_bytes());
                    }
                } else {
                    raw.push(t as u8);
                }
            }
            String::from_utf8_lossy(&raw).into_owned()
        }
    }

    fn qwen() -> Box<dyn Dialect + Send + Sync> {
        Box::new(crate::qwen::Qwen::new())
    }
    fn qwen4() -> Box<dyn Dialect + Send + Sync> {
        Box::new(crate::qwen4::Qwen4::new())
    }
    fn engine() -> Arc<dyn EngineFacts> {
        Arc::new(FakeEngine {
            max_context: 4096,
            alive: None,
            model_path: None,
            starting: false,
            takes_text: false,
        })
    }

    fn core() -> ServiceCore<ByteTokenizer> {
        ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None)
    }

    #[test]
    fn share_model_state_shares_the_status_lock_and_the_pool_gpus() {
        // Python's `Service.share_model_state` (serve/service.py:40-49): each side records its
        // own GPU as the pool's, and the replica takes the primary's status lock.
        let mut primary = core();
        let mut replica = core();
        primary.gpu_index = 3;
        replica.gpu_index = 7;
        assert_eq!(primary.pool_gpu, None);
        assert_eq!(replica.pool_gpu, None);
        replica.share_model_state(&mut primary);
        assert_eq!(replica.pool_gpu, Some(7));
        assert_eq!(primary.pool_gpu, Some(3));
        assert!(
            std::sync::Arc::ptr_eq(&replica.status_lock, &primary.status_lock),
            "the replica shares the primary's status lock"
        );
    }

    fn jmap(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    // ─── ServicePrompt: continued_reply ──────────────────────────────────────

    #[test]
    fn continued_reply_lifts_a_begun_assistant_reply() {
        let user = json!({"role": "user", "content": "hi"});
        let assistant = json!({"role": "assistant", "content": "三匹の猫が"});
        let (messages, lead) = continued_reply(&[user.clone(), assistant], false);
        assert_eq!(messages, vec![user]);
        assert_eq!(lead, "三匹の猫が");
    }

    #[test]
    fn continued_reply_joins_a_segmented_assistant_reply() {
        let user = json!({"role": "user", "content": "hi"});
        let segmented = json!({"role": "assistant",
            "content": [{"type": "text", "text": "三匹"}, {"type": "output_text", "text": "の猫"}]});
        let (messages, lead) = continued_reply(&[user, segmented], false);
        assert_eq!(messages.len(), 1);
        assert_eq!(lead, "三匹の猫");
    }

    #[test]
    fn continued_reply_leaves_calls_thinking_and_non_text_alone() {
        let user = json!({"role": "user", "content": "hi"});
        // thinking on: left alone
        let assistant = json!({"role": "assistant", "content": "begun"});
        let (messages, lead) = continued_reply(&[user.clone(), assistant], true);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // tool calls: not a begun reply
        let with_calls = json!({"role": "assistant", "content": "",
            "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]});
        let (messages, lead) = continued_reply(&[user.clone(), with_calls], false);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // a non-assistant last message: left alone
        let (messages, lead) = continued_reply(&[user.clone(), user.clone()], false);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // a non-text part: left alone
        let with_image = json!({"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": "x"}}]});
        let (messages, lead) = continued_reply(&[user.clone(), with_image], false);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // content that is not a string: left alone
        let numeric = json!({"role": "assistant", "content": 42});
        let (messages, lead) = continued_reply(&[user, numeric], false);
        assert_eq!(messages.len(), 2);
        assert_eq!(lead, "");
        // an empty conversation: left alone
        let (messages, lead) = continued_reply(&[], false);
        assert!(messages.is_empty());
        assert_eq!(lead, "");
    }

    // ─── ServicePrompt: the template-kwargs decision methods ────────────────

    #[test]
    fn thinking_on_follows_the_thinking_switch() {
        let core = core();
        assert!(core.thinking_on(&jmap(json!({})), false)); // no switch: thinking on
        assert!(core.thinking_on(&jmap(json!({"enable_thinking": true})), false));
        assert!(core.thinking_on(&jmap(json!({"enable_thinking": 0})), false)); // 0 is not the False literal
        assert!(!core.thinking_on(&jmap(json!({"enable_thinking": false})), true)); // off + a forced call
        assert!(!core.thinking_on(&jmap(json!({"enable_thinking": false})), false)); // Qwen has no none level
    }

    #[test]
    fn minimal_off_renames_minimal_to_thinking_off() {
        let core = core();
        let out = core.minimal_off(&jmap(json!({"reasoning_effort": "minimal"})));
        assert_eq!(out.get("enable_thinking"), Some(&json!(false)));
        assert!(!out.contains_key("reasoning_effort"));
        // another effort is left alone
        let keep = core.minimal_off(&jmap(json!({"reasoning_effort": "low"})));
        assert_eq!(keep.get("reasoning_effort"), Some(&json!("low")));
        assert!(!keep.contains_key("enable_thinking"));
    }

    #[test]
    fn thinking_kwargs_injects_the_server_default_effort() {
        let mut core = core();
        // no server default: nothing injected
        assert_eq!(core.thinking_kwargs(&jmap(json!({}))).unwrap(), jmap(json!({})));
        // a server default is injected when the request names no effort and no switch
        core.reasoning_effort = Some("low".to_string());
        assert_eq!(
            core.thinking_kwargs(&jmap(json!({}))).unwrap(),
            jmap(json!({"reasoning_effort": "low"}))
        );
        // a request naming an effort is left alone
        assert_eq!(
            core.thinking_kwargs(&jmap(json!({"reasoning_effort": "high"}))).unwrap(),
            jmap(json!({"reasoning_effort": "high"}))
        );
        // a request with a thinking switch is left alone
        assert_eq!(
            core.thinking_kwargs(&jmap(json!({"enable_thinking": false}))).unwrap(),
            jmap(json!({"enable_thinking": false}))
        );
    }

    #[test]
    fn template_args_renders_the_dialects_effort_level() {
        let core = core();
        // Qwen maps high to xhigh; low passes through
        assert_eq!(
            core.template_args(&jmap(json!({"reasoning_effort": "high"}))).unwrap(),
            jmap(json!({"reasoning_effort": "xhigh"}))
        );
        assert_eq!(
            core.template_args(&jmap(json!({"reasoning_effort": "low"}))).unwrap(),
            jmap(json!({"reasoning_effort": "low"}))
        );
        // minimal is thinking off for a template without that level
        assert_eq!(
            core.template_args(&jmap(json!({"reasoning_effort": "minimal"}))).unwrap(),
            jmap(json!({"enable_thinking": false}))
        );
        // no effort: passed through
        assert_eq!(core.template_args(&jmap(json!({}))).unwrap(), jmap(json!({})));
    }

    // ─── ServicePrompt: the render pipeline + effort tiers ──────────────────

    fn qwen_templated() -> ServiceCore<ByteTokenizer> {
        let template =
            ChatTemplate::new(include_str!("../../serve/chat_template.jinja")).expect("the qwen template compiles");
        ServiceCore::new(engine(), ByteTokenizer, qwen(), "qwen", None).with_template(template, false)
    }

    // Python's test_reasoning_effort.rendered: the prompt a request naming `spelling` renders.
    fn rendered_prompt(core: &mut ServiceCore<ByteTokenizer>, spelling: Option<&str>) -> String {
        let base = match spelling {
            Some(spelling) => effort_kwargs_to_map(&json!(spelling)).unwrap(),
            None => Map::new(),
        };
        let kwargs = core.thinking_kwargs(&base).unwrap();
        core.render_text(&[json!({"role": "user", "content": "hi"})], None, &kwargs).unwrap().0
    }

    // ─── ServicePrompt.encode_prompt + _splice_videos ────────────────────────

    #[test]
    fn encode_prompt_encodes_the_rendered_prompt() {
        let mut core = qwen_templated();
        let messages = [json!({"role": "user", "content": "hi"})];
        let kwargs = jmap(json!({}));
        let ids = core.encode_prompt(&messages, None, &kwargs, None, None).expect("the prompt encodes");
        // The ids are exactly the rendered prompt's: render_text, then encode the same spans.
        let rendered = core.thinking_kwargs(&kwargs).unwrap();
        let (prompt, plain, cuts) = core.render_text(&messages, None, &rendered).unwrap();
        let expected = CoreTokenizer::encode(&core.tok, &prompt, true, &plain, &cuts);
        assert_eq!(ids, expected);
        assert!(!ids.is_empty(), "a rendered prompt is never empty");
    }

    #[test]
    fn the_forced_opening_is_appended_only_with_thinking_off() {
        let mut core = qwen_templated();
        let messages = [json!({"role": "user", "content": "hi"})];
        let off = jmap(json!({"enable_thinking": false}));
        let on = jmap(json!({"enable_thinking": true}));
        let off_plain = core.encode_prompt(&messages, None, &off, None, None).unwrap();
        let off_forced = core.encode_prompt(&messages, None, &off, None, Some("<call>")).unwrap();
        let on_plain = core.encode_prompt(&messages, None, &on, None, None).unwrap();
        let on_forced = core.encode_prompt(&messages, None, &on, None, Some("<call>")).unwrap();
        // Thinking off: the forced opening extends the prompt. Thinking on: it is not appended.
        assert!(
            off_forced.len() > off_plain.len(),
            "the forced opening extends the prompt with thinking off"
        );
        assert_eq!(on_forced, on_plain, "the forced opening is not appended with thinking on");
    }

    #[test]
    fn splice_videos_replaces_the_marker_and_moves_the_spans() {
        let prompt = "hello<VID>world";
        let marker = "<VID>"; // character indices 5..=9
        let video = "abcdefg"; // 7 characters, 2 longer than the marker
        let (out, plain, cuts) =
            splice_videos(marker, prompt, &[(10, 15)], &[12], &[video.to_string()]).unwrap();
        assert_eq!(out, "helloabcdefgworld");
        let growth = video.chars().count() - marker.chars().count();
        assert_eq!(plain, vec![(10 + growth, 15 + growth)]);
        assert_eq!(cuts, vec![12 + growth]);
    }

    #[test]
    fn splice_videos_refuses_a_marker_count_that_does_not_match() {
        let err = splice_videos("<VID>", "<VID> and <VID>", &[], &[], &[String::from("v")]).unwrap_err();
        assert_eq!(err, "the prompt and its videos do not match");
    }

    #[test]
    fn a_marker_inside_a_plain_range_is_message_text_not_a_video() {
        // The only marker sits inside the plain span, so it is not a video's; with one video supplied and
        // no counted marker, the counts do not match and it is refused.
        let err = splice_videos("<VID>", "a<VID>b", &[(1, 5)], &[], &[String::from("v")]).unwrap_err();
        assert_eq!(err, "the prompt and its videos do not match");
    }

    #[test]
    fn apply_template_renders_the_chat_prompt() {
        let mut core = qwen_templated();
        let req = json!({"messages": [{"role": "user", "content": "hi"}]});
        let prompt = core.apply_template(&req).expect("the request renders");
        assert!(!prompt.is_empty(), "the rendered prompt is not empty");
        // The same as rendering the messages directly: no tools, no response_format (qwen's format_kwargs is empty).
        let (messages, _tools, kw) = core.dialect.openai_to_messages(&req).unwrap();
        let kw_map: Map<String, Value> = kw.as_object().cloned().unwrap_or_default();
        let kwargs = core.thinking_kwargs(&kw_map).unwrap();
        let expected = core.render_text(&messages, None, &kwargs).unwrap().0;
        assert_eq!(prompt, expected);
    }

    #[test]
    fn apply_template_refuses_a_tool_choice_the_request_cannot_honour() {
        let mut core = qwen_templated();
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"});
        let err = core.apply_template(&req).unwrap_err();
        assert!(err.contains("required needs at least one tool"), "got: {err}");
    }

    #[test]
    fn apply_template_refuses_a_bad_response_format() {
        let mut core = qwen_templated();
        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "bogus"},
        });
        let err = core.apply_template(&req).unwrap_err();
        assert!(err.contains("response_format.type"), "got: {err}");
    }

    // ─── RawRoutes._count_tokens (the text half) ────────────────────────────

    #[test]
    fn count_tokens_counts_a_text_prompt() {
        let mut core = qwen_templated();
        let count = core
            .count_tokens(&json!({"messages": [{"role": "user", "content": "hello there"}]}))
            .expect("a text request counts");
        assert!(count > 0, "the rendered prompt encodes to at least one token");
        // More text means more tokens: the byte tokenizer encodes every character.
        let longer = core
            .count_tokens(&json!({"messages": [{"role": "user", "content": "hello there friend"}]}))
            .expect("a text request counts");
        assert!(longer > count, "more text encodes to more tokens");
    }

    #[test]
    fn count_tokens_refuses_a_request_carrying_media() {
        // With a vision engine attached the image gate passes and the encode runs: the image is read
        // (its data: URL decodes to a PNG), but this build's encoder seam is the "no sidecar running"
        // shape — an empty answer — so the count is refused with the encoder's own reason rather than
        // silently undercounted.
        let mut core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let req = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
                ]
            }]
        });
        let err = core.count_tokens(&req).unwrap_err();
        assert!(
            err.contains("the vision encoder stopped"),
            "the refusal names the stopped encoder: {err}"
        );
    }

    #[test]
    fn count_tokens_counts_a_media_request() {
        // With an encoder that answers, a media request is encoded and counted: the image's pad
        // expands to the encoder's row count, so the count exceeds the same prompt's text-only tokens.
        // The encoder answers `OK 7 2 2 5` — an image of 7 rows, as the orchestration tests' sidecar does.
        let mut vision = Vision::new(false);
        vision.load_image = Box::new(|src, _allowed| Ok(src.as_bytes().to_vec()));
        vision.normalize = Box::new(|raw| Ok(raw.to_vec()));
        vision.enc = Box::new(|_img, out| {
            std::fs::write(out, b"sve").unwrap();
            Ok("OK 7 2 2 5".to_string())
        });
        let mut core = qwen_templated().with_vision(Arc::new(Mutex::new(vision)));
        let with_image = core
            .count_tokens(&json!({"messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
                ]
            }]}))
            .expect("a media request with a working encoder counts");
        let without = core
            .count_tokens(&json!({"messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "look"}]
            }]}))
            .expect("a text request counts");
        assert!(
            with_image > without,
            "the encoded image adds tokens: {with_image} vs {without}"
        );
    }

    #[test]
    fn count_tokens_refuses_media_without_a_vision_engine() {
        // A server started `--vision off` carries no vision engine, so the image gate refuses the
        // request before rendering, with the --vision reason (Python's `_check_images`).
        let mut core = qwen_templated();
        let req = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
                ]
            }]
        });
        let err = core.count_tokens(&req).unwrap_err();
        assert!(
            err.contains("started without image input (--vision)"),
            "the refusal names the missing vision engine: {err}"
        );
    }

    #[test]
    fn count_tokens_refuses_a_tool_choice_the_request_cannot_honour() {
        let mut core = qwen_templated();
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "tool_choice": "required"});
        let err = core.count_tokens(&req).unwrap_err();
        assert!(err.contains("required needs at least one tool"), "got: {err}");
    }

    // ─── ServicePrompt._expand_images ────────────────────────────

    #[test]
    fn expand_images_expands_a_pad_after_its_start() {
        let core = qwen_templated();
        // <|vision_start|> is 259 and <|image_pad|> is 260 for the byte tokenizer.
        let ids = vec![259u32, 260, 999];
        let out = core.expand_images(&ids, &[3]).expect("the pad matches its image");
        // The pad after the start becomes a run of three pads (the qwen image_ids default).
        assert_eq!(out, vec![259, 260, 260, 260, 999]);
    }

    #[test]
    fn expand_images_expands_each_image_in_order() {
        let core = qwen_templated();
        let ids = vec![259u32, 260, 259, 260];
        let out = core.expand_images(&ids, &[1, 2]).expect("each pad matches an image");
        assert_eq!(out, vec![259, 260, 259, 260, 260]);
    }

    #[test]
    fn expand_images_refuses_more_markers_than_images() {
        let core = qwen_templated();
        let ids = vec![259u32, 260, 259, 260];
        let err = core.expand_images(&ids, &[1]).unwrap_err();
        assert!(err.contains("the prompt and its images do not match"), "{err}");
    }

    #[test]
    fn expand_images_refuses_fewer_markers_than_images() {
        let core = qwen_templated();
        let ids = vec![259u32, 260];
        let err = core.expand_images(&ids, &[1, 2]).unwrap_err();
        assert!(err.contains("the prompt and its images do not match"), "{err}");
    }

    #[test]
    fn expand_images_keeps_a_pad_that_is_message_text() {
        let core = qwen_templated();
        // A pad that does not follow <|vision_start|> is literal text: the byte tokenizer's encoding of
        // "<|image_pad|>" without special parsing.
        let bt = ByteTokenizer;
        let literal = bt.encode("<|image_pad|>", false, &[]);
        let ids = vec![998u32, 260, 999];
        let out = core.expand_images(&ids, &[]).expect("no images, so no mismatch");
        let mut expected = vec![998u32];
        expected.extend(literal.iter().copied());
        expected.push(999);
        assert_eq!(out, expected);
    }

    // ─── ServicePrompt._check_images ────────────────────────────

    #[test]
    fn check_images_refuses_a_system_image() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let messages = vec![json!({"role": "system", "content": [
            {"type": "text", "text": "you are helpful"},
            {"type": "image", "source": "data:image/png;base64,AAA"}
        ]})];
        let images = vec![json!("data:image/png;base64,AAA")];
        let err = core.check_images(&messages, &images).unwrap_err();
        assert_eq!(err, "a system prompt cannot hold an image");
    }

    #[test]
    fn check_images_refuses_an_empty_source() {
        // Python's `not all(images)`: a missing or empty source is the usage refusal.
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let messages = vec![json!({"role": "user", "content": [
            {"type": "image", "source": ""}
        ]})];
        let images = vec![json!("")];
        let err = core.check_images(&messages, &images).unwrap_err();
        assert_eq!(err, crate::image_source::IMAGE.usage);
    }

    #[test]
    fn check_images_accepts_a_user_image_with_a_source() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let messages = vec![json!({"role": "user", "content": [
            {"type": "image", "source": "data:image/png;base64,AAA"}
        ]})];
        let images = vec![json!("data:image/png;base64,AAA")];
        core.check_images(&messages, &images).expect("the image can reach the prompt");
    }

    // ─── ServicePrompt._check_videos ────────────────────────────

    #[test]
    fn check_videos_refuses_without_a_vision_engine() {
        // Python's test_refusals: a server started `--vision off` carries no vision engine, so the video
        // gate refuses the request before anything is read.
        let core = qwen_templated();
        let videos = vec![json!({"role": "user", "type": "video", "source": "clip.mp4"})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(
            err,
            "this server was started without image input (--vision), so it cannot read videos"
        );
    }

    #[test]
    fn check_videos_refuses_a_model_that_reads_no_video() {
        // DeepSeek41 overrides no `video_pad`, so the model reads no video — Python's test_refusals uses
        // `DeepSeek41()` for exactly this refusal.
        let core = ServiceCore::new(
            engine(),
            ByteTokenizer,
            Box::new(crate::deepseek41::DeepSeek41::new()),
            "qwen",
            None,
        )
        .with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({"role": "user", "type": "video", "source": "clip.mp4"})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(err, "this model reads no video");
    }

    #[test]
    fn check_videos_refuses_a_system_video() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({"role": "system", "type": "video", "source": "clip.mp4"})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(err, "a system prompt cannot hold a video");
    }

    #[test]
    fn check_videos_refuses_a_tool_video() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({"role": "tool", "type": "video", "source": "clip.mp4"})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(err, "a tool result cannot hold a video");
    }

    #[test]
    fn check_videos_refuses_an_empty_source() {
        // Python's `not item.get("source")`: a missing or empty source is the usage refusal.
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({"role": "user", "type": "video", "source": ""})];
        let err = core.check_videos(&videos).unwrap_err();
        assert_eq!(err, crate::image_source::VIDEO.usage);
    }

    #[test]
    fn check_videos_refuses_an_out_of_range_fps() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        // Python's test_refusals: {"fps": 0}, {"fps": 61} and {"fps": "2"} are all refused.
        for bad in [json!(0), json!(61), json!("2")] {
            let videos =
                vec![json!({"role": "user", "type": "video", "source": "clip.mp4", "fps": bad})];
            let err = core.check_videos(&videos).unwrap_err();
            assert!(err.contains("fps"), "the refusal names fps: {err}");
        }
    }

    #[test]
    fn check_videos_refuses_an_out_of_range_max_frames() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        // Python's test_refusals: {"max_frames": 3}, {"max_frames": 769} and {"max_frames": 8.5}.
        for bad in [json!(3), json!(769), json!(8.5)] {
            let videos =
                vec![json!({"role": "user", "type": "video", "source": "clip.mp4", "max_frames": bad})];
            let err = core.check_videos(&videos).unwrap_err();
            assert!(err.contains("max_frames"), "the refusal names max_frames: {err}");
        }
    }

    #[test]
    fn check_videos_accepts_a_video_in_range() {
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let videos = vec![json!({
            "role": "user", "type": "video", "source": "clip.mp4", "fps": 1, "max_frames": 8
        })];
        core.check_videos(&videos).expect("the video can reach the prompt");
    }

    // ─── ServicePrompt._video_state_check ────────────────────────────

    /// A `VisionEngine` whose only job is to answer `video_state` — the engine's video capability, as
    /// `--vision dynamic` reads it from the engine's start lines.
    struct VideoOnEngine {
        state: &'static str,
    }

    impl crate::vision::VisionEngine for VideoOnEngine {
        fn encode_images(
            &mut self,
            _jobs: &[(std::path::PathBuf, std::path::PathBuf)],
            _register: bool,
        ) -> Result<Vec<String>, String> {
            Ok(Vec::new())
        }
        fn encode_video(
            &mut self,
            _video: &std::path::Path,
            _out: &std::path::Path,
            _words: &str,
        ) -> Result<String, String> {
            Ok(String::new())
        }
        fn video_state(&self) -> Option<String> {
            Some(self.state.to_string())
        }
    }

    #[test]
    fn video_state_check_refuses_when_the_encoder_has_not_said() {
        // A vision with no engine (the sidecar before it has run) has not said whether it reads video,
        // so Python's default "off ..." state refuses with its own reason.
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(Vision::new(false))));
        let err = core.video_state_check().unwrap_err();
        assert_eq!(
            err,
            "this server cannot read video: its encoder has not said whether it reads video"
        );
    }

    #[test]
    fn video_state_check_refuses_with_the_encoders_reason() {
        // Python's test_refusals: a state of "off no FFmpeg libraries found ..." refuses with "cannot
        // read video: no FFmpeg libraries found".
        let mut vision = Vision::engine(false);
        vision.attach(Box::new(VideoOnEngine {
            state: "off no FFmpeg libraries found (tried libavformat.so.62)",
        }));
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(vision)));
        let err = core.video_state_check().unwrap_err();
        assert_eq!(
            err,
            "this server cannot read video: no FFmpeg libraries found (tried libavformat.so.62)"
        );
    }

    #[test]
    fn video_state_check_accepts_when_the_encoder_reads_video() {
        let mut vision = Vision::engine(false);
        vision.attach(Box::new(VideoOnEngine { state: "on FFmpeg 8 (test)" }));
        let core = qwen_templated().with_vision(Arc::new(Mutex::new(vision)));
        core.video_state_check().expect("the encoder reads video");
    }

    #[test]
    fn effort_tiers_none_is_last_and_the_levels_are_distinct() {
        let mut core = qwen_templated();
        let tiers = core.supported_efforts();
        // Qwen can turn thinking off, so `none` is listed last.
        assert_eq!(tiers.last().map(String::as_str), Some("none"));
        let levels: Vec<String> = tiers.iter().filter(|t| t.as_str() != "none").cloned().collect();
        // each listed level renders a distinct prompt
        let rendered: Vec<String> = levels.iter().map(|t| rendered_prompt(&mut core, Some(t.as_str()))).collect();
        let distinct: std::collections::HashSet<String> = rendered.into_iter().collect();
        assert_eq!(distinct.len(), levels.len());
        // the listed levels are the client tiers, highest first
        let ordered: Vec<String> = EFFORT_TIERS
            .iter()
            .map(|t| t.to_string())
            .filter(|t| tiers.iter().any(|listed| listed == t))
            .collect();
        assert_eq!(ordered, levels);
        // minimal is listed only where the template has the level
        assert_eq!(tiers.contains(&"minimal".to_string()), core.dialect.minimal_effort());
    }

    #[test]
    fn the_default_effort_is_listed_and_renders_as_no_effort() {
        let mut core = qwen_templated();
        let default = core.default_effort().expect("qwen names a default effort");
        assert!(core.supported_efforts().contains(&default));
        if default != "none" {
            assert_eq!(rendered_prompt(&mut core, Some(&default)), rendered_prompt(&mut core, None));
        }
    }

    #[test]
    fn reasoning_entry_reports_the_effort_levels() {
        let mut core = qwen_templated();
        let tiers = core.supported_efforts();
        let default = core.default_effort();
        let entry = core.reasoning_entry();
        assert_eq!(entry.get("supported_efforts"), Some(&json!(tiers)));
        assert_eq!(entry.get("default_effort"), Some(&json!(default)));
    }

    #[test]
    fn construction_takes_the_python_defaults() {
        let core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "basalt", None);
        assert_eq!(core.model, "basalt");
        assert_eq!(core.video_max_tokens, 8192); // VIDEO_MAX_TOKENS
        assert!(core.grammar); // GRAMMAR_DEFAULT
        assert_eq!(core.reasoning_wrap_up_mode, "model");
        assert!(matches!(core.answer_room, AnswerRoom::Auto));
        assert_eq!(core.reasoning_budget_tokens, 0);
        assert_eq!(core.thinking_loop_tokens, 256);
        assert!(core.anthropic_think_unasked);
        assert_eq!(core.totals.get("prompt").unwrap().as_i64(), Some(0));
        assert!(core.totals_path.is_none());
        // loaded() is true: the engine (Python's MockEngine) has no `alive`.
        assert!(core.loaded());
    }

    #[test]
    fn served_names_adds_the_model_file_basename() {
        let eng: Arc<dyn EngineFacts> = Arc::new(FakeEngine {
            max_context: 4096,
            alive: None,
            model_path: Some("/models/some/where/qwen.gguf".to_string()),
            starting: false,
            takes_text: false,
        });
        let core = ServiceCore::new(eng, ByteTokenizer, qwen(), "mymodel", None);
        assert_eq!(core.served_names(), vec!["mymodel", "qwen.gguf"]);
    }

    #[test]
    fn loaded_follows_the_engine_alive() {
        let up: Arc<dyn EngineFacts> = Arc::new(FakeEngine {
            max_context: 4096,
            alive: Some(true),
            model_path: None,
            starting: false,
            takes_text: false,
        });
        let down: Arc<dyn EngineFacts> = Arc::new(FakeEngine {
            max_context: 4096,
            alive: Some(false),
            model_path: None,
            starting: false,
            takes_text: false,
        });
        assert!(ServiceCore::new(up, ByteTokenizer, qwen(), "m", None).loaded());
        assert!(!ServiceCore::new(down, ByteTokenizer, qwen(), "m", None).loaded());
    }

    #[test]
    fn marks_map_the_marked_controls_to_their_literal_marks() {
        let mut core = ServiceCore::new(engine(), TagTokenizer, qwen4(), "m", None);
        let marks = core.marks().unwrap();
        // Qwen4's marked_controls are <think> </think> <tool_call> </tool_call>, specials 7..=10.
        assert_eq!(marks.get(&263).map(String::as_str), Some("\u{F0E01}"));
        assert_eq!(marks.get(&264).map(String::as_str), Some("\u{F0E02}"));
        assert_eq!(marks.get(&265).map(String::as_str), Some("\u{F0E08}"));
        assert_eq!(marks.get(&266).map(String::as_str), Some("\u{F0E07}"));
        assert_eq!(marks.len(), 4);
    }

    #[test]
    fn a_marked_control_the_tokenizer_lacks_is_an_error() {
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen4(), "m", None);
        // ByteTokenizer carries no <think> special: it encodes to bytes, not one token.
        let err = core.marks().unwrap_err();
        assert!(err.contains("<think>"));
    }

    #[test]
    fn the_default_qwen_dialect_has_no_marks_and_qwen_stop_ids() {
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        assert!(core.marks().unwrap().is_empty());
        // as_written leaves the text alone when there are no marks.
        assert_eq!(core.as_written("hello").unwrap(), "hello");
        // Qwen's stop_texts are <|im_end|> and <|endoftext|>, ids 257 and 258.
        let im_end = ByteTokenizer.encode_simple("<|im_end|>", true)[0];
        let eot = ByteTokenizer.encode_simple("<|endoftext|>", true)[0];
        let stops = core.stop_ids();
        assert!(stops.contains(&im_end));
        assert!(stops.contains(&eot));
        assert_eq!(stops.len(), 2);
    }

    #[test]
    fn as_written_replaces_control_tokens_with_their_marks() {
        let mut core = ServiceCore::new(engine(), TagTokenizer, qwen4(), "m", None);
        // "hi" + </tool_call>: the bytes h,i then token 266, which the Detokenizer writes as its mark.
        assert_eq!(
            core.as_written("hi</tool_call>").unwrap(),
            format!("hi\u{F0E07}")
        );
    }

    #[test]
    fn budgets_use_the_server_state() {
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        // reasoning_budget: the server default when the request names none.
        core.reasoning_budget_tokens = 1000;
        assert_eq!(core.reasoning_budget(&json!({}), true).unwrap(), Some(1000));
        assert_eq!(core.reasoning_budget(&json!({}), false).unwrap(), None);
        assert_eq!(
            core.reasoning_budget(&json!({"reasoning_budget_tokens": 50}), true).unwrap(),
            Some(50)
        );
        // with_defaults: the request's sampling over the server's defaults.
        let mut defaults = Map::new();
        defaults.insert("temperature".into(), json!(0.7));
        core.sampling_defaults = defaults;
        let out = core.with_defaults(Some(&json!({"temperature": 0.1})));
        assert_eq!(out.get("temperature").unwrap().as_f64().unwrap(), 0.1);
        // answer_reserve reads the server's answer_room.
        core.answer_room = AnswerRoom::Tokens(200);
        assert_eq!(core.answer_reserve(4000), 200);
    }

    #[test]
    fn totals_save_and_load_round_trip() {
        let path = std::env::temp_dir().join(format!("basalt_sc_totals_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        core.totals_path = Some(path.clone());
        core.totals.insert("prompt".into(), json!(100));
        core.totals.insert("reused".into(), json!(20));
        core.requests_done = 3;
        core.cost_input_per_million = 2.5;
        core.save_totals();
        let mut loaded = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        loaded.totals_path = Some(path.clone());
        loaded.load_totals(None);
        assert_eq!(loaded.totals.get("prompt").unwrap().as_i64(), Some(100));
        assert_eq!(loaded.totals.get("reused").unwrap().as_i64(), Some(20));
        assert_eq!(loaded.requests_done, 3);
        assert_eq!(loaded.cost_input_per_million, 2.5);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_totals_lets_the_cli_win_over_the_file() {
        let path = std::env::temp_dir().join(format!("basalt_sc_pricing_{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut snap = Map::new();
        snap.insert("cost_input_per_million".into(), json!(9.0));
        snap.insert("prompt".into(), json!(5));
        snap.insert("requests".into(), json!(1));
        snap.insert("since".into(), json!(1000));
        totals_write_file(&path, &snap).unwrap();
        let mut core = ServiceCore::new(engine(), ByteTokenizer, qwen(), "m", None);
        core.totals_path = Some(path.clone());
        core.cost_input_per_million = 1.0; // the CLI set it
        let cli: HashSet<String> = ["cost_in".to_string()].into_iter().collect();
        core.load_totals(Some(&cli));
        // The CLI set cost_in, so the file's 9.0 does not override the CLI's 1.0; the counts still load.
        assert_eq!(core.cost_input_per_million, 1.0);
        assert_eq!(core.totals.get("prompt").unwrap().as_i64(), Some(5));
        let _ = std::fs::remove_file(&path);
    }

    // ─── ServicePrompt: prepare (Python's `ServicePrompt.prepare`, service_prompt.py:240) ───────

    /// The borrowed inputs of a plain text request's preparation: no tools, no forced opening.
    fn prepare_args<'a>(messages: &'a [Value], kwargs: &'a Map<String, Value>, max_new: i64) -> ChatPrepareArgs<'a> {
        ChatPrepareArgs {
            messages,
            tools: None,
            kwargs,
            max_new,
            force: None,
        }
    }

    #[test]
    fn prepare_refuses_a_cap_that_exceeds_the_context() {
        // Python's `_fit` (service_prompt.py:356): an over-room cap is a 400 — a ContextOverflow —
        // while `fit_max_tokens` is false, the server's default. The refusal carries the counts the
        // API-specific error messages need.
        let mut core = qwen_templated();
        assert!(!core.fit_max_tokens, "fit_max_tokens defaults to false");
        let messages = [json!({"role": "user", "content": "hi"})];
        let kwargs = jmap(json!({}));
        let failure = core
            .prepare(&prepare_args(&messages, &kwargs, 100_000))
            .expect_err("the cap exceeds the room the context leaves");
        match failure {
            PrepareFailure::Request(RequestError::Overflow(overflow)) => {
                assert_eq!(overflow.context, 4096, "the refusal names the context");
                assert_eq!(overflow.max_new, Some(100_000), "the refusal names the asked cap");
                assert!(overflow.prompt > 0, "the refusal names the prompt's token count");
            }
            PrepareFailure::Starting(text) => panic!("the engine is not starting: {text}"),
            PrepareFailure::Request(other) => panic!("not an overflow: {}", other.message()),
        }
    }

    #[test]
    fn prepare_reports_an_engine_that_is_starting() {
        // Python's `EngineStarting` (service_prompt.py:267): an engine with no context size yet is a
        // retryable 503, never a 400 — the request is fine, the engine is not ready to plan with it.
        let eng: Arc<dyn EngineFacts> = Arc::new(FakeEngine {
            max_context: 0,
            alive: None,
            model_path: None,
            starting: true,
            takes_text: false,
        });
        let template =
            ChatTemplate::new(include_str!("../../serve/chat_template.jinja")).expect("the template compiles");
        let mut core = ServiceCore::new(eng, ByteTokenizer, qwen(), "qwen", None).with_template(template, false);
        let messages = [json!({"role": "user", "content": "hi"})];
        let kwargs = jmap(json!({}));
        let failure = core
            .prepare(&prepare_args(&messages, &kwargs, 100))
            .expect_err("the engine has no context to plan with yet");
        match failure {
            PrepareFailure::Starting(text) => {
                assert!(text.contains("starting"), "the refusal says the engine is starting: {text}");
            }
            PrepareFailure::Request(other) => panic!("not a starting refusal: {}", other.message()),
        }
    }

    #[test]
    fn prepare_fits_an_over_room_cap_when_the_server_fits_caps() {
        // Python's `_fit` with `fit_max_tokens` on: the over-room cap is shortened to the room the
        // context leaves (and the shortening logged), not refused with a 400.
        let mut core = qwen_templated();
        core.fit_max_tokens = true;
        let messages = [json!({"role": "user", "content": "hi"})];
        let kwargs = jmap(json!({}));
        let prepared = core
            .prepare(&prepare_args(&messages, &kwargs, 100_000))
            .expect("the over-room cap is fitted, not refused");
        let n = match &prepared.prompt {
            ChatPrompt::Ids(ids) => ids.len() as i64,
            ChatPrompt::Text { text, .. } => panic!("the ids path returned a text prompt: {text}"),
        };
        assert_eq!(
            prepared.max_new,
            (4096 - CTX_SLACK - n).max(1),
            "the cap is the room the context leaves"
        );
        assert!(prepared.max_new < 100_000, "the cap was cut, not kept");
    }

    #[test]
    fn prepare_encodes_a_media_request_through_the_vision_encoder() {
        // The image's source rides as a base64 dict. The prepare path's converter (`image_source`,
        // applied by `parts_of` in frontend.rs) turns it into a `data:` URL string before
        // `encode_items` reads the source, so the media path encodes the image and its pad expands
        // to the encoder's row count — the ids come out longer than the same prompt's text-only ones.
        let mut vision = Vision::new(false);
        vision.load_image = Box::new(|src, _allowed| Ok(src.as_bytes().to_vec()));
        vision.normalize = Box::new(|raw| Ok(raw.to_vec()));
        vision.enc = Box::new(|_img, out| {
            std::fs::write(out, b"sve").unwrap();
            Ok("OK 7 2 2 5".to_string())
        });
        let mut core = qwen_templated().with_vision(Arc::new(Mutex::new(vision)));
        let kwargs = jmap(json!({}));
        // The request as the client sent it: the image's source a base64 dict. The converter
        // (`openai_to_messages` -> `parts_of` -> `image_source`) turns it into a `data:` URL string
        // before `encode_items` reads the source, as Python's handler converts before `prepare`.
        let req = json!({"messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
            ]
        }]});
        let (with_image, _tools, _kw) =
            crate::frontend::openai_to_messages(&req, false).expect("the request converts");
        let prepared = core
            .prepare(&prepare_args(&with_image, &kwargs, 0))
            .expect("the media request prepares");
        let (ids, max_new) = match &prepared.prompt {
            ChatPrompt::Ids(ids) => (ids.clone(), prepared.max_new),
            ChatPrompt::Text { text, .. } => panic!("the media path returned a text prompt: {text}"),
        };
        // The text-only baseline: the same request without the image part.
        let text_req = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "look"}]}]});
        let (text_only, _tools, _kw) =
            crate::frontend::openai_to_messages(&text_req, false).expect("the baseline converts");
        let plain = core
            .prepare(&prepare_args(&text_only, &kwargs, 0))
            .expect("the text request prepares");
        let base_n = match plain.prompt {
            ChatPrompt::Ids(ids) => ids.len(),
            ChatPrompt::Text { text, .. } => panic!("the text path returned a text prompt: {text}"),
        };
        assert!(
            ids.len() > base_n,
            "the encoded image expands its pad: {} vs {}",
            ids.len(),
            base_n
        );
        // The unset cap settled against the context (Python's `_fit`'s unset branch): the rest of it.
        assert_eq!(max_new, 4096 - CTX_SLACK - ids.len() as i64);
    }
}