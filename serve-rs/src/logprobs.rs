//! Token log probabilities: the OpenAI `logprobs` / `top_logprobs` request check, the engine's P-line
//! parser, the OpenAI entry shape, and the channel assignment of every generated token's entry.
//!
//! Mirrors `serve/api/logprobs.py`. The engine sends `P <id> <lp> [<id>:<lp> ...]` ahead of a pick's
//! `T` line (`BP <slot> ...` ahead of a slot's `BT` line); the process layer hands the pick on as a
//! [`PickToken`] carrying the parsed line; the service turns it into an entry in OpenAI's shape, with
//! the token's text and bytes from the tokenizer. Everything here is pure logic — no engine, no I/O —
//! so it is unit-tested against the behaviours pinned by `serve/tests/test_logprobs.py`.
//!
//! The handler stores the checked count of alternatives under [`REQUEST_KEY`]; the engine line is
//! assembled by the caller ([`crate::engine::sampling_keys`]).

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::tool_calls::{Event, EventKind};

/// The engine-side key of a request: the handler stores the checked count of alternatives there.
pub const REQUEST_KEY: &str = "_logprobs";
/// OpenAI's limit on `top_logprobs`, and the engine's.
pub const MAX_TOP: i64 = 20;

/// The alternatives a Chat Completions request asks for (0..=[`MAX_TOP`]), or `None` for no logprobs;
/// `Err` if bad. `top_logprobs` needs `logprobs: true`, as OpenAI has it.
///
/// Mirrors `checked` in `serve/api/logprobs.py`: `logprobs` must be a literal `true`/`false` when
/// present, `top_logprobs` a whole integer from 0 to 20 (a float or a bool is not one), and a
/// `top_logprobs` without `logprobs: true` is refused.
pub fn checked(logprobs: Option<&Value>, top_logprobs: Option<&Value>) -> Result<Option<i64>, String> {
    let on = match logprobs {
        None => None,
        Some(value) if value.is_boolean() => Some(value.as_bool().unwrap_or(false)),
        Some(_) => return Err("logprobs: expected true or false".to_string()),
    };
    let top = match top_logprobs {
        None => None,
        Some(value) => {
            // Python's `isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= MAX_TOP`:
            // a bool, a float, a string and an out-of-range number are all the same error.
            let integer = value
                .as_i64()
                .or_else(|| value.as_u64().and_then(|u| i64::try_from(u).ok()));
            match integer {
                Some(n) if (0..=MAX_TOP).contains(&n) && !value.is_boolean() => Some(n),
                _ => return Err(format!("top_logprobs: an integer from 0 to {MAX_TOP}")),
            }
        }
    };
    if top.is_some() && on != Some(true) {
        return Err("top_logprobs: requires logprobs to be true".to_string());
    }
    // `(top or 0) if on else None`: logprobs alone asks for zero alternatives, and a false or absent
    // `logprobs` asks for none at all.
    Ok(if on == Some(true) { Some(top.unwrap_or(0)) } else { None })
}

/// The engine protocol's ` logprobs=K`, or nothing. Mirrors `engine_key` in `serve/api/logprobs.py`.
pub fn engine_key(top: Option<i64>) -> String {
    match top {
        Some(k) if k >= 0 => format!(" logprobs={k}"),
        _ => String::new(),
    }
}

/// `<id> <lp> [<id>:<lp> ...]` (a P line after its tag, a BP line after its slot); `None` if malformed.
/// Mirrors `parse_line` in `serve/api/logprobs.py`: the pick's id and logprob, then the K likeliest
/// tokens as (id, logprob) pairs.
pub fn parse_line(fields: &[String]) -> Option<(i64, f64, Vec<(i64, f64)>)> {
    let mut alts = Vec::new();
    for field in fields.iter().skip(2) {
        // Python's `f.partition(":")`: a field without a colon leaves an empty value, which `float`
        // refuses — the whole line is malformed.
        let (id, value) = field.split_once(':')?;
        alts.push((id.parse().ok()?, value.parse().ok()?));
    }
    Some((fields.first()?.parse().ok()?, fields.get(1)?.parse().ok()?, alts))
}

/// A pick's id, with the engine's P line for it when the line is for this id.
///
/// Mirrors Python's `Token(int)` (an int subclass carrying `lp`): Rust has no int subclass, so the id
/// rides in a struct with the parsed line beside it.
#[derive(Debug, Clone, PartialEq)]
pub struct PickToken {
    /// The pick's token id.
    pub id: i64,
    /// The engine's P line for this id: (logprob, [(id, logprob), ...]).
    pub lp: Option<(f64, Vec<(i64, f64)>)>,
}

/// `tid` as a [`PickToken`] carrying its P line when the line is for this id, else the plain id.
/// Mirrors `token` in `serve/api/logprobs.py`.
pub fn token(tid: i64, parsed: Option<(i64, f64, Vec<(i64, f64)>)>) -> PickToken {
    match parsed {
        Some((line_id, lp, alts)) if line_id == tid => PickToken { id: tid, lp: Some((lp, alts)) },
        _ => PickToken { id: tid, lp: None },
    }
}

/// OpenAI's logprobs entry: the token's text, its logprob, its UTF-8 bytes, and the likeliest
/// alternatives (empty for the plain per-token entries the parser holds).
#[derive(Debug, Clone, PartialEq)]
pub struct LpEntry {
    /// The token's text (the raw bytes decoded with replacement, as Python's `errors="replace"`).
    pub token: String,
    /// The token's log probability.
    pub logprob: f64,
    /// The token's UTF-8 bytes.
    pub bytes: Vec<u8>,
    /// The likeliest alternatives, in the engine's order.
    pub top_logprobs: Vec<LpEntry>,
}

impl LpEntry {
    /// The entry as an OpenAI JSON object, in Python's key order (token, logprob, bytes,
    /// top_logprobs). The logprob goes in as a JSON number; the response assembly renders floats with
    /// Python's formatting ([`crate::qwen4::py_json_dump`]).
    pub fn to_json(&self) -> Value {
        let mut object = serde_json::Map::new();
        object.insert("token".to_string(), json!(self.token));
        object.insert("logprob".to_string(), json!(self.logprob));
        object.insert("bytes".to_string(), json!(self.bytes));
        object.insert(
            "top_logprobs".to_string(),
            json!(self.top_logprobs.iter().map(LpEntry::to_json).collect::<Vec<Value>>()),
        );
        Value::Object(object)
    }

    /// Parse an entry back from its OpenAI JSON shape — the collectors receive the entries as JSON
    /// inside their events and hand them to [`logprobs_part`] at the end. `None` when the object does
    /// not carry the entry's shape (an entry the engine or a test sent malformed).
    pub fn from_json(value: &Value) -> Option<LpEntry> {
        let object = value.as_object()?;
        Some(LpEntry {
            token: object.get("token")?.as_str()?.to_string(),
            logprob: object.get("logprob")?.as_f64()?,
            bytes: object
                .get("bytes")?
                .as_array()?
                .iter()
                .filter_map(Value::as_u64)
                .map(|byte| byte as u8)
                .collect(),
            top_logprobs: object
                .get("top_logprobs")
                .and_then(Value::as_array)
                .map(|alts| alts.iter().filter_map(LpEntry::from_json).collect())
                .unwrap_or_default(),
        })
    }
}

/// Parse a JSON array of entries, dropping the malformed ones.
pub fn entries_from_json(value: Option<&Value>) -> Vec<LpEntry> {
    value
        .and_then(Value::as_array)
        .map(|alts| alts.iter().filter_map(LpEntry::from_json).collect())
        .unwrap_or_default()
}

/// Build one entry from a token's raw bytes. Mirrors the `one` helper inside `entry` in
/// `serve/api/logprobs.py`.
fn one(bytes: &[u8], lp: f64) -> LpEntry {
    LpEntry {
        token: String::from_utf8_lossy(bytes).into_owned(),
        logprob: lp,
        bytes: bytes.to_vec(),
        top_logprobs: Vec::new(),
    }
}

/// OpenAI's logprobs entry for pick `t`: token text, logprob, UTF-8 bytes and the likeliest
/// alternatives. `bytes_of` reads a token's raw bytes from the tokenizer (Python's
/// `tok.token_bytes(tid)` when the tokenizer has it, else its decode). Mirrors `entry` in
/// `serve/api/logprobs.py`.
///
/// # Panics
/// When the pick carries no P line — the service only calls this for picks that do.
pub fn entry(bytes_of: &dyn Fn(i64) -> Vec<u8>, pick: &PickToken) -> LpEntry {
    let (lp, alts) = pick
        .lp
        .as_ref()
        .expect("entry: the pick carries no P line");
    let mut out = one(&bytes_of(pick.id), *lp);
    out.top_logprobs = alts.iter().map(|&(id, lp)| one(&bytes_of(id), lp)).collect();
    out
}

/// The `logprobs` object: the answer's tokens (OpenAI's `content`), then the thinking's and each tool
/// call's tokens when there are any. Mirrors `logprobs_part` in `serve/api/logprobs.py`; `tools` is
/// keyed by call index and emitted in index order (Python's `sorted(tools)`).
pub fn logprobs_part(
    content: &[LpEntry],
    reasoning: &[LpEntry],
    tools: &BTreeMap<usize, Vec<LpEntry>>,
) -> Value {
    let mut part = json!({ "content": content.iter().map(LpEntry::to_json).collect::<Vec<Value>>() });
    if !reasoning.is_empty() {
        part["reasoning_content"] =
            json!(reasoning.iter().map(LpEntry::to_json).collect::<Vec<Value>>());
    }
    if !tools.is_empty() {
        part["tool_calls"] = json!(tools
            .iter()
            .map(|(index, entries)| {
                json!({
                    "index": index,
                    "content": entries.iter().map(LpEntry::to_json).collect::<Vec<Value>>(),
                })
            })
            .collect::<Vec<Value>>());
    }
    part
}

/// The text channels a generated token's entry can belong to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// The thinking (`reasoning`).
    Reasoning,
    /// The answer (`content`).
    Content,
    /// Tool call `i` (`tool`).
    Tool,
}

/// The framing tokens that stay out of every text channel (the block openers/closers between them).
const BETWEEN_TOKENS: &[&str] = &[
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_tool_error|>",
    "<|content_invoke_tool_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
];

/// The parser states that frame a block (`between`, `header`).
const FRAMING_STATES: &[&str] = &["between", "header"];

fn is_framing(state: &str) -> bool {
    FRAMING_STATES.contains(&state)
}

fn is_between_token(token: &str) -> bool {
    BETWEEN_TOKENS.contains(&token)
}

fn shows_text(event: &Event) -> bool {
    !event.text.is_empty() || matches!(event.kind, EventKind::ToolStart | EventKind::ToolCall)
}

/// Which text each generated token's entry belongs to: the thinking (`reasoning`), the answer
/// (`content`) or tool call `i` (`tool`). A token the parser holds (part of a tag, a blank) waits for
/// the next event that shows text; the thinking's close, block framing tokens and the blank after
/// thinking are in neither text and are left out, so each channel's entries join to its text (a call's
/// entries are its tokens as the model wrote them, markup included). Mirrors `Channels` in
/// `serve/api/logprobs.py`.
#[derive(Debug)]
pub struct Channels {
    thinking: bool,
    /// Entries held back until the next event shows their text.
    pending: Vec<LpEntry>,
    /// Entries held while the parser reads a block header or between blocks.
    frame: Vec<LpEntry>,
    /// The number of tool calls the parser has completed.
    calls: usize,
    /// Whether the answer's text has been emitted (the blank before it is dropped).
    answered: bool,
    /// The last channel and call index emitted: (channel, call index when tool).
    last: Option<(Channel, Option<usize>)>,
}

impl Channels {
    /// Mirrors `Channels.__init__` in `serve/api/logprobs.py`.
    pub fn new(thinking: bool) -> Self {
        Self {
            thinking,
            pending: Vec::new(),
            frame: Vec::new(),
            calls: 0,
            answered: false,
            last: None,
        }
    }

    /// Drop held pieces of a split closing tag from pending; keep any earlier real text (e.g.
    /// whitespace). Mirrors `_drop_tag`.
    fn drop_tag(&mut self, entry: Option<&LpEntry>) {
        if let Some(entry) = entry {
            if entry.token.starts_with('<') {
                return;
            }
        }
        // From the back: the first pending entry holding a `<` starts the split tag.
        for index in (0..self.pending.len()).rev() {
            if self.pending[index].token.contains('<') {
                self.pending.truncate(index);
                return;
            }
        }
        self.pending.clear();
    }

    /// Pop and return trailing pending entries covering `tail_chars` characters (held back by
    /// `ToolMarkupHold`). Mirrors `drop_tail`.
    pub fn drop_tail(&mut self, tail_chars: usize) -> Vec<LpEntry> {
        if tail_chars == 0 || self.pending.is_empty() {
            return Vec::new();
        }
        let mut acc = 0usize;
        let mut cut_at = self.pending.len();
        while cut_at > 0 && acc < tail_chars {
            cut_at -= 1;
            acc += self.pending[cut_at].token.chars().count();
        }
        self.pending.split_off(cut_at)
    }

    /// Drop the held entries (Python's `lp_channels.pending.clear()`), as the markup retry's
    /// re-written tail and a stop string's tokens are not part of the answer.
    pub fn clear_pending(&mut self) {
        self.pending.clear();
    }

    /// Drop the entries held while the parser read a block header (Python's `lp_channels.frame.clear()`).
    pub fn clear_frame(&mut self) {
        self.frame.clear();
    }

    /// A token fed to the parser (`entry` `None`: one the server wrote itself), the parser's state
    /// before and after it and its events: the entries whose channel is now known, as
    /// (channel, entry, call index or `None`). Mirrors `Channels.token`.
    pub fn token(
        &mut self,
        entry: Option<LpEntry>,
        state0: &str,
        state1: &str,
        events: &[Event],
        held_chars: usize,
    ) -> Vec<(Channel, LpEntry, Option<usize>)> {
        let shows: Vec<&Event> = events.iter().filter(|ev| shows_text(ev)).collect();
        let mut entry = entry;
        let framing0 = is_framing(state0);
        let framing1 = is_framing(state1);

        if state0 == "reasoning" && state1 != "reasoning" {
            // The thinking's close: in neither text.
            entry = None;
            if !events
                .iter()
                .any(|ev| matches!(ev.kind, EventKind::Reasoning) && !ev.text.is_empty())
            {
                self.pending.clear(); // (held pieces of the tag)
            }
        } else if !framing0 && framing1 {
            if (state0 == "content" || state0 == "literal_call")
                && !events
                    .iter()
                    .any(|ev| matches!(ev.kind, EventKind::Content) && !ev.text.is_empty())
            {
                self.drop_tag(entry.as_ref());
            } else if state0 == "call" && entry.is_some() {
                self.drop_tag(entry.as_ref());
            }
            entry = None; // a block's close (or an unclosed block's next header)
        } else if framing0 {
            if !framing1 {
                if !shows.is_empty() && !self.frame.is_empty() {
                    self.pending.extend(self.frame.drain(..)); // a malformed/overlong header fell back to body text
                } else {
                    self.frame.clear(); // header/opener tokens before the block's body
                    if shows.is_empty()
                        && (state1 == "reasoning" || state1 == "content" || state0 == "header")
                    {
                        entry = None; // block/message opener tag
                    }
                }
            } else if shows.is_empty() {
                if let Some(entry) = &entry {
                    if !is_between_token(&entry.token) {
                        self.frame.push(entry.clone());
                    }
                }
                return Vec::new();
            } else if !self.frame.is_empty() {
                self.pending.extend(self.frame.drain(..));
            }
        }
        if entry
            .as_ref()
            .is_some_and(|entry| (framing0 || framing1) && is_between_token(&entry.token))
        {
            entry = None;
        }
        if let Some(entry) = entry {
            self.pending.push(entry);
        }
        if shows.is_empty() {
            return Vec::new();
        }
        let held = if held_chars != 0 {
            self.drop_tail(held_chars)
        } else {
            Vec::new()
        };
        let out = self.flush(shows[0].kind, None);
        self.pending = held;
        self.calls += events
            .iter()
            .filter(|ev| matches!(ev.kind, EventKind::ToolCall))
            .count();
        out
    }

    /// The parser's last events: the entries still waiting go with them, else with the last call or
    /// the answer. `dropped_call`: the parser ended inside a tool call and dropped it rather than
    /// reporting a call or text, so its buffered tokens do not belong to `content` or to an earlier
    /// completed call. Mirrors `Channels.finish`.
    pub fn finish(&mut self, events: &[Event], dropped_call: bool) -> Vec<(Channel, LpEntry, Option<usize>)> {
        let shows: Vec<&Event> = events.iter().filter(|ev| shows_text(ev)).collect();
        if let Some(first) = shows.first() {
            if !self.frame.is_empty() {
                self.pending.extend(self.frame.drain(..));
            }
            return self.flush(first.kind, None);
        }
        self.frame.clear();
        if dropped_call && self.last != Some((Channel::Tool, Some(self.calls))) {
            self.pending.clear();
            return Vec::new();
        }
        if self.pending.is_empty() {
            return Vec::new();
        }
        if let Some((Channel::Tool, index)) = self.last {
            // a call's closing markup after its event
            return self.flush(EventKind::ToolCall, index);
        }
        self.flush(EventKind::Content, None)
    }

    /// Move the pending entries to their channel and emit them. Mirrors `_flush`.
    fn flush(&mut self, kind: EventKind, index: Option<usize>) -> Vec<(Channel, LpEntry, Option<usize>)> {
        let channel = match kind {
            EventKind::Reasoning => Channel::Reasoning,
            EventKind::Content => Channel::Content,
            _ => Channel::Tool,
        };
        let mut index = index;
        if channel == Channel::Tool && index.is_none() {
            index = Some(self.calls);
        }
        let mut out = std::mem::take(&mut self.pending);
        if channel == Channel::Content && self.thinking && !self.answered {
            // the blank between the thinking and the answer
            let mut blank = 0;
            while blank < out.len() && out[blank].token.trim().is_empty() {
                blank += 1;
            }
            out.drain(..blank);
        }
        self.answered = self.answered || channel == Channel::Content;
        let last_index = if channel == Channel::Tool { index } else { None };
        self.last = Some((channel, last_index));
        out.into_iter().map(|entry| (channel, entry, last_index)).collect()
    }
}

#[cfg(test)]
#[path = "../test/test_logprobs.rs"]
mod tests;
