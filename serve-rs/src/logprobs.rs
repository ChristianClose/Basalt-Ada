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
mod tests {
    use super::*;

    /// The spec's `lp` helper: an entry for `token` with logprob -0.5 and no alternatives.
    fn lp(token: &str) -> LpEntry {
        LpEntry {
            token: token.to_string(),
            logprob: -0.5,
            bytes: token.as_bytes().to_vec(),
            top_logprobs: Vec::new(),
        }
    }

    // ---- checked / engine_key (Check.test_fields, Check.test_engine_key) ---------------

    #[test]
    fn the_request_check() {
        assert_eq!(checked(None, None), Ok(None));
        assert_eq!(checked(Some(&json!(false)), None), Ok(None));
        assert_eq!(checked(Some(&json!(true)), None), Ok(Some(0)));
        assert_eq!(
            checked(Some(&json!(true)), Some(&json!(20))),
            Ok(Some(20))
        );
        // A string `logprobs`, an out-of-range `top_logprobs`, a float, a bool, a `top_logprobs`
        // without `logprobs: true`, and a false `logprobs` with a `top_logprobs`.
        for bad in [
            json!({ "logprobs": "yes" }),
            json!({ "logprobs": true, "top_logprobs": 21 }),
            json!({ "logprobs": true, "top_logprobs": -1 }),
            json!({ "logprobs": true, "top_logprobs": 2.0 }),
            json!({ "logprobs": true, "top_logprobs": true }),
            json!({ "top_logprobs": 3 }),
            json!({ "logprobs": false, "top_logprobs": 3 }),
        ] {
            assert!(
                checked(bad.get("logprobs"), bad.get("top_logprobs")).is_err(),
                "{bad}"
            );
        }
        // The error messages, verbatim.
        assert_eq!(
            checked(Some(&json!("yes")), None).unwrap_err(),
            "logprobs: expected true or false"
        );
        assert_eq!(
            checked(Some(&json!(true)), Some(&json!(21))).unwrap_err(),
            "top_logprobs: an integer from 0 to 20"
        );
        assert_eq!(
            checked(Some(&json!(true)), Some(&json!(2.0))).unwrap_err(),
            "top_logprobs: an integer from 0 to 20"
        );
        assert_eq!(
            checked(None, Some(&json!(3))).unwrap_err(),
            "top_logprobs: requires logprobs to be true"
        );
    }

    #[test]
    fn the_engine_key() {
        assert_eq!(engine_key(None), "");
        assert_eq!(engine_key(Some(0)), " logprobs=0");
        assert_eq!(engine_key(Some(5)), " logprobs=5");
        // A negative count is not a key (the checked count never is one, but the guard is the port's).
        assert_eq!(engine_key(Some(-1)), "");
    }

    // ---- parse_line / token (Check.test_line_and_token) --------------------------------

    #[test]
    fn the_p_line_and_its_pick() {
        let fields: Vec<String> = "7 -0.5 7:-0.5 9:-1.25".split(' ').map(str::to_string).collect();
        let parsed = parse_line(&fields);
        assert_eq!(parsed, Some((7, -0.5, vec![(7, -0.5), (9, -1.25)])));
        // A line without a logprob, and a malformed alternative, are refused.
        assert_eq!(parse_line(&["7".to_string()]), None);
        assert_eq!(parse_line(&["7".to_string(), "x".to_string()]), None);
        let malformed: Vec<String> = "7 -0.5 zz:-0.5".split(' ').map(str::to_string).collect();
        assert_eq!(parse_line(&malformed), None);

        let pick = token(7, parsed.clone());
        assert_eq!(pick.id, 7);
        assert_eq!(pick.lp, Some((-0.5, vec![(7, -0.5), (9, -1.25)])));
        // A line for another id is not this pick's.
        assert_eq!(token(8, parsed).lp, None);
    }

    // ---- entry / logprobs_part ---------------------------------------------------------

    #[test]
    fn the_entry_shape() {
        let parsed = Some((7, -0.5, vec![(7, -0.5), (9, -1.25)]));
        let pick = token(7, parsed);
        let bytes_of = |id: i64| -> Vec<u8> { format!("<t{id}>").into_bytes() };
        let out = entry(&bytes_of, &pick);
        assert_eq!(out.token, "<t7>");
        assert_eq!(out.logprob, -0.5);
        assert_eq!(out.bytes, b"<t7>".to_vec());
        assert_eq!(out.top_logprobs.len(), 2);
        assert_eq!(out.top_logprobs[1].token, "<t9>");
        assert_eq!(out.top_logprobs[1].logprob, -1.25);
        // The JSON keeps Python's key order.
        let json = out.to_json();
        let keys: Vec<&String> = json.as_object().unwrap().keys().collect();
        assert_eq!(keys, vec!["token", "logprob", "bytes", "top_logprobs"]);
    }

    #[test]
    fn the_logprobs_object_orders_reasoning_and_calls() {
        let mut tools: BTreeMap<usize, Vec<LpEntry>> = BTreeMap::new();
        tools.insert(1, vec![lp("<call")]);
        tools.insert(0, vec![lp("<c"), lp(">")]);
        let part = logprobs_part(&[lp("Hi")], &[lp("hm")], &tools);
        assert_eq!(
            part["content"][0]["token"], "Hi"
        );
        assert_eq!(part["reasoning_content"][0]["token"], "hm");
        let calls = part["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["index"], 0);
        assert_eq!(calls[0]["content"][1]["token"], ">");
        assert_eq!(calls[1]["index"], 1);
        // Empty reasoning and tools leave the object with content alone.
        let bare = logprobs_part(&[lp("Hi")], &[], &BTreeMap::new());
        assert!(bare.get("reasoning_content").is_none());
        assert!(bare.get("tool_calls").is_none());
    }

    // ---- Channels (ChannelRules) -------------------------------------------------------

    /// The spec's `Event(kind, text)` / tool events.
    fn reasoning(text: &str) -> Event {
        Event::reasoning(text.to_string())
    }

    fn content(text: &str) -> Event {
        Event::content(text.to_string())
    }

    fn tool_event(kind: EventKind) -> Event {
        Event::with_call(kind, String::new(), None)
    }

    fn tokens(out: &[(Channel, LpEntry, Option<usize>)]) -> Vec<(Channel, String, Option<usize>)> {
        out.iter()
            .map(|(channel, entry, index)| (*channel, entry.token.clone(), *index))
            .collect()
    }

    #[test]
    fn thinking_answer_and_held_tokens() {
        // ChannelRules.test_thinking_answer_and_held_tokens
        let mut channels = Channels::new(true);
        let mut out = Vec::new();
        out.extend(channels.token(Some(lp("Let")), "reasoning", "reasoning", &[reasoning("Let")], 0));
        out.extend(channels.token(Some(lp("</th")), "reasoning", "reasoning", &[], 0)); // a held piece of the close
        out.extend(channels.token(Some(lp("ink>")), "reasoning", "content", &[], 0)); // the close: in neither text
        out.extend(channels.token(Some(lp("\n\n")), "content", "content", &[], 0)); // the blank after it: held
        out.extend(channels.token(Some(lp("Hi")), "content", "content", &[content("Hi")], 0));
        assert_eq!(
            tokens(&out),
            vec![(Channel::Reasoning, "Let".to_string(), None), (Channel::Content, "Hi".to_string(), None)]
        );
    }

    #[test]
    fn held_reasoning_text_goes_with_the_close() {
        // ChannelRules.test_held_reasoning_text_goes_with_the_close
        let mut channels = Channels::new(true);
        assert!(channels.token(Some(lp("\n")), "reasoning", "reasoning", &[], 0).is_empty());
        let out = channels.token(
            Some(lp("</think>")),
            "reasoning",
            "content",
            &[reasoning("\n")],
            0,
        );
        assert_eq!(
            tokens(&out),
            vec![(Channel::Reasoning, "\n".to_string(), None)]
        );
    }

    #[test]
    fn calls_and_their_markup() {
        // ChannelRules.test_calls_and_their_markup
        let mut channels = Channels::new(false);
        let mut out = Vec::new();
        out.extend(channels.token(Some(lp("\n\n")), "content", "content", &[], 0));
        out.extend(channels.token(Some(lp("<calls>")), "content", "call", &[], 0));
        out.extend(
            channels.token(Some(lp("<invoke read>")), "call", "call", &[tool_event(EventKind::ToolStart)], 0),
        );
        out.extend(
            channels.token(Some(lp("</invoke>")), "call", "call", &[tool_event(EventKind::ToolCall)], 0),
        );
        out.extend(channels.token(Some(lp("<invoke bash>")), "call", "call", &[], 0));
        out.extend(
            channels.token(Some(lp("</invoke>")), "call", "call", &[tool_event(EventKind::ToolCall)], 0),
        );
        out.extend(channels.token(Some(lp("</calls>")), "call", "content", &[], 0));
        out.extend(channels.finish(&[], false));
        assert_eq!(
            tokens(&out),
            vec![
                (Channel::Tool, "\n\n".to_string(), Some(0)),
                (Channel::Tool, "<calls>".to_string(), Some(0)),
                (Channel::Tool, "<invoke read>".to_string(), Some(0)),
                (Channel::Tool, "</invoke>".to_string(), Some(0)),
                (Channel::Tool, "<invoke bash>".to_string(), Some(1)),
                (Channel::Tool, "</invoke>".to_string(), Some(1)),
                (Channel::Tool, "</calls>".to_string(), Some(1)),
            ]
        );
    }

    #[test]
    fn written_by_the_server() {
        // ChannelRules.test_written_by_the_server: entry None is a token the server wrote itself.
        let mut channels = Channels::new(true);
        let mut out = channels.token(Some(lp("hm")), "reasoning", "reasoning", &[], 0);
        out.extend(channels.token(None, "reasoning", "content", &[reasoning("hm")], 0)); // the budget's close
        assert_eq!(
            tokens(&out),
            vec![(Channel::Reasoning, "hm".to_string(), None)]
        );
    }

    #[test]
    fn finish_after_unclosed_tool_start_keeps_call_index() {
        // ChannelRules.test_finish_after_unclosed_tool_start_keeps_call_index: call 0 opened
        // (tool_start) and cut off before tool_call: the index must stay 0, never -1.
        let mut channels = Channels::new(false);
        let mut out = Vec::new();
        out.extend(
            channels.token(Some(lp("<call")), "call", "call", &[tool_event(EventKind::ToolStart)], 0),
        );
        out.extend(channels.token(Some(lp("arg")), "call", "call", &[], 0));
        out.extend(channels.finish(&[], false));
        assert_eq!(
            tokens(&out),
            vec![
                (Channel::Tool, "<call".to_string(), Some(0)),
                (Channel::Tool, "arg".to_string(), Some(0)),
            ]
        );
        // Call 0 done, call 1 opened and cut off: pending tokens belong to call 1, not call 0.
        let mut channels2 = Channels::new(false);
        let mut out2 = Vec::new();
        out2.extend(
            channels2.token(Some(lp("<a")), "call", "call", &[tool_event(EventKind::ToolStart)], 0),
        );
        out2.extend(
            channels2.token(Some(lp("/>")), "call", "call", &[tool_event(EventKind::ToolCall)], 0),
        );
        out2.extend(
            channels2.token(Some(lp("<b")), "call", "call", &[tool_event(EventKind::ToolStart)], 0),
        );
        out2.extend(channels2.token(Some(lp("tail")), "call", "call", &[], 0));
        out2.extend(channels2.finish(&[], false));
        assert_eq!(
            tokens(&out2),
            vec![
                (Channel::Tool, "<a".to_string(), Some(0)),
                (Channel::Tool, "/>".to_string(), Some(0)),
                (Channel::Tool, "<b".to_string(), Some(1)),
                (Channel::Tool, "tail".to_string(), Some(1)),
            ]
        );
    }

    #[test]
    fn the_blank_between_thinking_and_answer_is_dropped() {
        // The `_flush` rule: with thinking on and the answer not yet emitted, leading blanks are the
        // blank between the thinking and the answer, and they stay out of the answer's entries. This
        // is the tail of ChannelRules.test_thinking_answer_and_held_tokens: the close leaves the held
        // pieces out, the blank after it is held, and the answer's flush drops the blank.
        let mut channels = Channels::new(true);
        channels.token(Some(lp("hm")), "reasoning", "reasoning", &[reasoning("hm")], 0);
        // The blank after the thinking's close: held, emits nothing.
        assert!(channels.token(Some(lp("\n")), "content", "content", &[], 0).is_empty());
        // The answer's flush drops the leading blank.
        let out = channels.token(Some(lp("Hi")), "content", "content", &[content("Hi")], 0);
        assert_eq!(
            tokens(&out),
            vec![(Channel::Content, "Hi".to_string(), None)]
        );
        // Once the answer has been emitted, a later blank is the answer's own text and stays.
        channels.token(Some(lp(" there")), "content", "content", &[], 0);
        let out = channels.token(Some(lp("\n")), "content", "content", &[content("\n")], 0);
        assert_eq!(tokens(&out), vec![(Channel::Content, " there".to_string(), None), (Channel::Content, "\n".to_string(), None)]);
    }

    #[test]
    fn framing_tokens_stay_out_of_the_text_channels() {
        // The inkling2/museglimmer rule, over the framing states and tokens directly (the full parser
        // drives arrive with the dialects in p5): a token the parser holds while the state is framing
        // waits in the frame, and a between-token is never kept.
        let mut channels = Channels::new(true);
        // A between-token fed while framing stays out (and emits nothing).
        assert!(channels.token(Some(lp("<|eom|>")), "between", "between", &[], 0).is_empty());
        assert!(channels.finish(&[], false).is_empty());
        // A header state holding a non-between token: it waits in the frame until the body shows.
        let mut channels = Channels::new(true);
        assert!(channels.token(Some(lp("<|content_")), "header", "header", &[], 0).is_empty());
        // The frame falls back to body text when the header token shows text.
        let out = channels.token(Some(lp("hm")), "header", "reasoning", &[reasoning("hm")], 0);
        assert_eq!(
            tokens(&out),
            vec![(Channel::Reasoning, "<|content_".to_string(), None), (Channel::Reasoning, "hm".to_string(), None)]
        );
        // A standalone EOT fed in header emits nothing (museglimmer test tail).
        let mut channels = Channels::new(true);
        assert!(channels.token(Some(lp("<|eot|>")), "header", "header", &[], 0).is_empty());
        assert!(channels.finish(&[], false).is_empty());
    }
}