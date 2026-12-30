#[allow(unused_imports)]
use super::*;

/// Python's `serve/service.py` module-level `DEBUG`, which server.py:591 sets from the launch's
/// `--debug` (`service.DEBUG = a.debug`). A launch switch the start writes once and the request
/// paths read, so it is atomic rather than a const; unset reads as Python's `False` default.
pub(crate) static DEBUG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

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
pub(super) fn py_or(a: Option<i64>, b: Option<i64>) -> Option<i64> {
    match a {
        Some(v) if v != 0 => Some(v),
        _ => b,
    }
}

/// Python's `{value!r}` for the ValueError's message: strings quoted, floats as repr, `True`/`False`/`None`.
pub(super) fn py_repr(v: &Value) -> String {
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
pub(super) fn find_chars(haystack: &[char], needle: &[char], start: usize) -> Option<usize> {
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
