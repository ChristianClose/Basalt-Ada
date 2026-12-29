//! The Anthropic Messages API: the event stream the SSE endpoint serves and the non-streaming
//! collection of it.
//!
//! Mirrors `serve/api/anthropic.py`. [`Emitter`] is the port of `anthropic_events`: it folds the
//! service's event stream — parser events, heartbeats, logprob entries and the engine's DONE facts —
//! into the Messages API's `message_start` / `content_block_*` / `message_delta` / `message_stop`
//! events. [`collect`] is the port of `anthropic_collect`: it folds that event stream back into the
//! single message object a non-streaming client gets.
//!
//! In the Python the service (`svc.run`) yields the `(kind, payload)` items; here the caller supplies
//! them as [`ServiceItem`]s and drives [`Emitter::feed`] — the service pipeline itself is p4. Basalt's
//! logprobs (the Messages API has none of its own) ride the deltas as an extra `logprobs` key; what no
//! delta takes rides the `message_delta`.
//!
//! Everything here is pure logic — no engine, no I/O — so it is unit-tested against the behaviours
//! pinned by `serve/tests/test_collectors_parity.py` and `serve/tests/test_logprobs.py`.

use std::collections::{BTreeMap, HashSet};
use std::convert::Infallible;
use std::sync::Arc;

use serde_json::{json, Value};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::config::checked_sampling;
use crate::engine::{build_gent_payload, DoneInfo, GenEvent, Sampling};
use crate::engine_lines::request_err;
use crate::errors::RequestError;
use crate::frontend::anthropic_to_messages;
use crate::grammar;
use crate::handler_body::{checked_max_tokens, BadBody};
use crate::handler_raw::resolve_model;
use crate::logprobs::{self, Channel, LpEntry};
use crate::openai::CTX_SLACK;
use crate::output_parser::OutputParser;
use crate::qwen4::{self, is_truthy, LATE_SYSTEM, Message, ReasoningEffort};
use crate::service_core;
use crate::service_run::debug_req;
use crate::structured;
use crate::text::stop_strings;
use crate::tokenizer::{Tokenizer, Utf8Tail};
use crate::tool_calls::{forced_call, Event, EventKind};
use crate::{AppState, ModelInfo};

/// One SSE event of the Messages API: its name (the SSE `event:` field) and its JSON object.
#[derive(Debug, Clone, PartialEq)]
pub struct AnthropicEvent {
    /// The event's name — always equal to the object's `type` member.
    pub name: String,
    /// The event's JSON object.
    pub value: Value,
}

impl AnthropicEvent {
    /// Build an event from its name and JSON object.
    pub fn new(name: &str, value: Value) -> Self {
        Self { name: name.to_string(), value }
    }
}

/// The engine's DONE facts the Messages emitter reads — the service's `done` payload. The service
/// pipeline (p4) maps the engine's DONE line onto this; `completion_tokens` is the engine's `generated`
/// count, `reused` the cached prompt tokens.
#[derive(Debug, Clone, Default)]
pub struct DoneFacts {
    /// The engine's finish: "stop", "length", "cancel", "error" or a disconnect.
    pub finish: String,
    /// The engine's generated-token count.
    pub completion_tokens: u64,
    /// The thinking tokens the engine counted (Python's `reasoning_tokens`, from `thinking_n`).
    #[allow(dead_code)] // staged: the service pipeline's extended DONE parse carries it to the
    // usage detail fields, which ride the monitor wiring.
    pub reasoning_tokens: u64,
    /// The cached prompt tokens (`reused`), capped at the prompt's length.
    pub reused: Option<u64>,
    /// The prompt's length in tokens (Python's `prompt_tokens`, `len(ids)`).
    #[allow(dead_code)] // staged: the emitter counts the prompt itself (its `input_tokens`);
    // the DONE figure feeds the monitor's usage detail, which rides the service wiring.
    pub prompt_tokens: u64,
    /// The stop sequence the reply ended on, when the request holds any.
    pub stop_sequence: Option<String>,
    /// llama.cpp's timings field: the speed its clients show.
    pub timings: Option<Value>,
    /// The server closed the thinking: the budget or a loop.
    pub reasoning_wrap_up: Option<Value>,
    /// The tool-markup retry's report — `{reason, chars, names}` — when a held tool markup forced a retry.
    #[allow(dead_code)] // staged: the tool-markup retry's report rides the service wiring, like `reasoning_tokens`.
    pub tool_markup_retry: Option<Value>,
    /// The reply the client got ends in markup that is no call — `{reason, chars, names}`.
    pub unread_tool_markup: Option<Value>,
}

/// One item of the service's event stream — the Rust counterpart of the `(kind, payload)` tuples
/// `Service.run` yields in Python.
pub enum ServiceItem {
    /// A parser event: reasoning text, answer text, or a tool call piece.
    Event(Event),
    /// A heartbeat.
    Ping,
    /// A logprob entry for a generated token: (channel, entry, call index when tool).
    Logprobs(Channel, LpEntry, Option<usize>),
    /// The engine's DONE facts: the stream ends here.
    Done(DoneFacts),
}

/// The logprob entries the emitter has collected but no delta has taken: the answer's, the thinking's
/// and each tool call's.
#[derive(Debug, Default)]
struct LpAccum {
    content: Vec<LpEntry>,
    reasoning: Vec<LpEntry>,
    tool: BTreeMap<usize, Vec<LpEntry>>,
}

/// The Messages API event emitter — the port of `anthropic_events` in `serve/api/anthropic.py`.
///
/// `model` is the served model's name, `input_tokens` the prompt's token count, `tokens_known` whether
/// the engine has counted the prompt (a text prompt the engine has not counted yet defers the
/// `message_start` until it has), `want_logprobs` whether the request asked for them, `stream` whether
/// the client streams (heartbeats go out only then), and `live_id` a pinned message id.
#[derive(Debug)]
pub struct Emitter {
    model: String,
    input_tokens: usize,
    tokens_known: bool,
    want_logprobs: bool,
    stream: bool,
    mid: String,
    /// Whether the `message_start` has gone out.
    started: bool,
    /// The content block being written: -1 before the first, then its index.
    index: i64,
    /// The open block's kind: "thinking", "text" or "tool_use"; `None` before the first.
    open_kind: Option<&'static str>,
    /// Whether any tool call was opened.
    used_tool: bool,
    /// The tool_use block being written: -1 before the first.
    calls: i64,
    lps: LpAccum,
    /// Calls sent piece by piece (a `tool_start` opened them), and those whose final `tool_call` came.
    streamed: HashSet<String>,
    finished: HashSet<String>,
}

impl Emitter {
    /// Mirrors the head of `anthropic_events`: the message id is the live one when there is one, else
    /// a fresh `msg_` id.
    pub fn new(
        model: &str,
        input_tokens: usize,
        tokens_known: bool,
        want_logprobs: bool,
        stream: bool,
        live_id: Option<&str>,
    ) -> Self {
        let mid = match live_id {
            Some(id) => id.to_string(),
            None => format!("msg_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]),
        };
        Self {
            model: model.to_string(),
            input_tokens,
            tokens_known,
            want_logprobs,
            stream,
            mid,
            started: false,
            index: -1,
            open_kind: None,
            used_tool: false,
            calls: -1,
            lps: LpAccum::default(),
            streamed: HashSet::new(),
            finished: HashSet::new(),
        }
    }

    /// Fold one service item into the stream's events. Mirrors the body of the `anthropic_events`
    /// loop: a `message_start` goes out before the first item (the ping's waits for the engine to have
    /// counted the prompt), then the item's own events.
    pub fn feed(&mut self, item: &ServiceItem) -> Vec<AnthropicEvent> {
        let mut out = Vec::new();
        match item {
            ServiceItem::Ping => {
                // A ping opens the stream only once the engine has counted the prompt.
                if !self.started && self.tokens_known {
                    self.started = true;
                    out.push(self.start_event());
                }
                if self.started && self.stream {
                    out.push(AnthropicEvent::new("ping", json!({ "type": "ping" })));
                }
            }
            ServiceItem::Event(ev) => {
                self.begin(&mut out);
                self.event(ev, &mut out);
            }
            ServiceItem::Logprobs(channel, entry, call) => {
                self.begin(&mut out);
                match channel {
                    Channel::Tool => {
                        // The call index always rides a tool entry; a bare one joins the current call.
                        let index = call.unwrap_or(self.calls.max(0) as usize);
                        self.lps.tool.entry(index).or_default().push(entry.clone());
                    }
                    Channel::Reasoning => self.lps.reasoning.push(entry.clone()),
                    Channel::Content => self.lps.content.push(entry.clone()),
                }
            }
            ServiceItem::Done(facts) => {
                self.begin(&mut out);
                self.done(facts, &mut out);
            }
        }
        out
    }

    /// The `message_start` that opens the stream, once.
    fn begin(&mut self, out: &mut Vec<AnthropicEvent>) {
        if !self.started {
            self.started = true;
            out.push(self.start_event());
        }
    }

    /// The opening event: the message shell with the prompt's token count.
    fn start_event(&self) -> AnthropicEvent {
        AnthropicEvent::new(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": self.mid,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": self.input_tokens, "output_tokens": 0 },
                },
            }),
        )
    }

    /// The `content_block_stop` closing the open block.
    fn close_event(&self) -> AnthropicEvent {
        AnthropicEvent::new(
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": self.index }),
        )
    }

    /// A `content_block_delta`, carrying the logprob entries of its tokens when the request asked.
    /// Mirrors the `delta` helper: a tool call's entries are popped for the current call; another
    /// channel's whole list rides and resets.
    fn delta_event(&mut self, delta: Value, channel: &str) -> AnthropicEvent {
        let mut value = json!({ "type": "content_block_delta", "index": self.index, "delta": delta });
        if self.want_logprobs {
            let entries = if channel == "tool" {
                self.lps.tool.remove(&(self.calls.max(0) as usize)).unwrap_or_default()
            } else if channel == "reasoning" {
                std::mem::take(&mut self.lps.reasoning)
            } else {
                std::mem::take(&mut self.lps.content)
            };
            value["logprobs"] = json!(entries.iter().map(LpEntry::to_json).collect::<Vec<Value>>());
        }
        AnthropicEvent::new("content_block_delta", value)
    }

    /// One parser event. Mirrors the `kind == "event"` branch of the loop.
    fn event(&mut self, ev: &Event, out: &mut Vec<AnthropicEvent>) {
        let call_id = ev.call.as_ref().map(|call| call.id.clone()).unwrap_or_default();
        match ev.kind {
            // A streamed argument piece: its logprobs ride the delta when asked.
            EventKind::ToolArgs => {
                let delta = json!({ "type": "input_json_delta", "partial_json": ev.text });
                out.push(self.delta_event(delta, "tool"));
            }
            EventKind::ToolCall => {
                if self.streamed.contains(&call_id) {
                    // The call was already sent piece by piece; its final event only closes it.
                    self.finished.insert(call_id);
                    return;
                }
                self.tool_use_block(ev, out);
            }
            EventKind::ToolStart => {
                self.streamed.insert(call_id);
                self.used_tool = true;
                self.tool_use_block(ev, out);
            }
            EventKind::Reasoning | EventKind::Content => {
                let want = if matches!(ev.kind, EventKind::Reasoning) { "thinking" } else { "text" };
                let text = &ev.text;
                if text.is_empty() {
                    return;
                }
                if self.open_kind != Some(want) {
                    if self.open_kind.is_some() {
                        out.push(self.close_event());
                    }
                    self.index += 1;
                    self.open_kind = Some(want);
                    let block = if want == "thinking" {
                        json!({ "type": "thinking", "thinking": "", "signature": "" })
                    } else {
                        json!({ "type": "text", "text": "" })
                    };
                    out.push(AnthropicEvent::new(
                        "content_block_start",
                        json!({ "type": "content_block_start", "index": self.index, "content_block": block }),
                    ));
                }
                let delta = if want == "thinking" {
                    json!({ "type": "thinking_delta", "thinking": text })
                } else {
                    json!({ "type": "text_delta", "text": text })
                };
                let channel = if want == "thinking" { "reasoning" } else { "content" };
                out.push(self.delta_event(delta, channel));
            }
        }
    }

    /// Open a `tool_use` block for a tool event. Mirrors the tool branch: the open block closes first,
    /// the block carries the call's id and name, and a bare `tool_call` serializes its arguments while
    /// a `tool_start`'s input follows as `tool_args` pieces.
    fn tool_use_block(&mut self, ev: &Event, out: &mut Vec<AnthropicEvent>) {
        if self.open_kind.is_some() {
            out.push(self.close_event());
        }
        self.index += 1;
        self.open_kind = Some("tool_use");
        let call = ev.call.as_ref();
        let block = json!({
            "type": "tool_use",
            "id": call.map_or("", |call| call.id.as_str()),
            "name": call.map_or("", |call| call.name.as_str()),
            "input": {},
        });
        self.calls += 1;
        out.push(AnthropicEvent::new(
            "content_block_start",
            json!({ "type": "content_block_start", "index": self.index, "content_block": block }),
        ));
        if !matches!(ev.kind, EventKind::ToolStart) {
            self.used_tool = true;
            let arguments = call.map(|call| call.arguments.clone()).unwrap_or_default();
            let delta = json!({
                "type": "input_json_delta",
                "partial_json": crate::qwen4::py_json_dump(&Value::Object(arguments)),
            });
            out.push(self.delta_event(delta, "tool"));
        }
    }

    /// The stream's end: close the open block, work out the stop reason, and emit the
    /// `message_delta` and `message_stop`. Mirrors the `else` (done) branch of the loop.
    fn done(&mut self, facts: &DoneFacts, out: &mut Vec<AnthropicEvent>) {
        if self.open_kind.is_some() {
            out.push(self.close_event());
        }
        // input_tokens excludes the cached part, which is cache_read_input_tokens.
        let stop = if facts.stop_sequence.is_some() {
            "stop_sequence"
        } else if self.used_tool && self.streamed.is_subset(&self.finished) && facts.finish == "stop" {
            "tool_use"
        } else {
            // cancel, error, disconnect: an end turn.
            match facts.finish.as_str() {
                "length" => "max_tokens",
                _ => "end_turn",
            }
        };
        let reused = facts.reused.unwrap_or(0).min(self.input_tokens as u64);
        let mut usage = json!({
            "input_tokens": self.input_tokens as u64 - reused,
            "cache_read_input_tokens": reused,
            "output_tokens": facts.completion_tokens,
        });
        if let Some(wrap_up) = facts.reasoning_wrap_up.as_ref().filter(|value| is_truthy(value)) {
            // the server closed the thinking: the budget or a loop
            usage["reasoning_wrap_up"] = wrap_up.clone();
        }
        let mut last = json!({
            "type": "message_delta",
            "delta": { "stop_reason": stop, "stop_sequence": facts.stop_sequence },
            "usage": usage,
        });
        if let Some(timings) = facts.timings.as_ref().filter(|value| is_truthy(value)) {
            // llama.cpp's field: the speed its clients show
            last["timings"] = timings.clone();
        }
        if self.want_logprobs {
            // entries no delta took (a call's closing markup)
            last["logprobs"] = logprobs::logprobs_part(&self.lps.content, &self.lps.reasoning, &self.lps.tool);
        }
        out.push(AnthropicEvent::new("message_delta", last));
        out.push(AnthropicEvent::new("message_stop", json!({ "type": "message_stop" })));
    }
}

/// The default message shell a stream without a `message_start` collects into — with the stop reason
/// the caller's `end_turn` decides.
fn default_message(stop_reason: Value) -> Value {
    json!({
        "id": "",
        "type": "message",
        "role": "assistant",
        "model": "",
        "content": [],
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": { "input_tokens": 0, "output_tokens": 0 },
    })
}

/// Append the held text pieces to the open block's `text`/`thinking` member. Mirrors
/// `flush_text_and_thinking` in `anthropic_collect`.
fn flush_parts(blocks: &mut [Value], text_parts: &mut Vec<String>, thinking_parts: &mut Vec<String>) {
    let Some(block) = blocks.last_mut() else { return };
    if !text_parts.is_empty() {
        let joined: String = text_parts.concat();
        append_member(block, "text", &joined);
        text_parts.clear();
    }
    if !thinking_parts.is_empty() {
        let joined: String = thinking_parts.concat();
        append_member(block, "thinking", &joined);
        thinking_parts.clear();
    }
}

/// Append text to a block's string member, creating it when the block does not carry one.
fn append_member(block: &mut Value, member: &str, text: &str) {
    let current = block.get(member).and_then(Value::as_str).unwrap_or("");
    block[member] = json!(format!("{current}{text}"));
}

/// Take a block's string member without reordering the survivors.
fn take_member(block: &mut Value, member: &str) -> String {
    block
        .as_object_mut()
        .and_then(|object| object.shift_remove(member))
        .and_then(|value| value.as_str().map(str::to_string))
        .unwrap_or_default()
}

/// The non-streaming collection of a Messages event stream — the port of `anthropic_collect` in
/// `serve/api/anthropic.py`. Tool-call argument pieces are parsed when their block closes; a call the
/// output ended inside (its JSON incomplete) is dropped rather than served half-built.
pub fn collect(events: &[AnthropicEvent]) -> Value {
    let mut msg: Option<Value> = None;
    let mut blocks: Vec<Value> = Vec::new();
    let mut text_parts: Vec<String> = Vec::new();
    let mut thinking_parts: Vec<String> = Vec::new();
    let mut json_parts: Vec<String> = Vec::new();
    let mut has_json = false;
    // Basalt's logprobs, when the request asked.
    let mut lps: Option<Vec<LpEntry>> = None;
    let mut lps_reasoning: Vec<LpEntry> = Vec::new();
    let mut lps_tools: BTreeMap<usize, Vec<LpEntry>> = BTreeMap::new();
    let mut tool_n: i64 = -1;

    for event in events {
        let value = &event.value;
        match event.name.as_str() {
            "content_block_delta" => {
                let delta = value.get("delta");
                let delta_type = delta.and_then(|delta| delta.get("type")).and_then(Value::as_str);
                let entries = value.get("logprobs");
                match delta_type {
                    Some("text_delta") => {
                        let text = delta.and_then(|delta| delta.get("text")).and_then(Value::as_str).unwrap_or("");
                        if !text.is_empty() {
                            text_parts.push(text.to_string());
                        }
                        // The answer's entries collect into the content list.
                        if entries.is_some() {
                            lps.get_or_insert_with(Vec::new).extend(logprobs::entries_from_json(entries));
                        }
                    }
                    Some("thinking_delta") => {
                        let text =
                            delta.and_then(|delta| delta.get("thinking")).and_then(Value::as_str).unwrap_or("");
                        if !text.is_empty() {
                            thinking_parts.push(text.to_string());
                        }
                        if entries.is_some() {
                            lps_reasoning.extend(logprobs::entries_from_json(entries));
                        }
                    }
                    // input_json_delta pieces: parsed when complete.
                    _ => {
                        has_json = true;
                        let piece =
                            delta.and_then(|delta| delta.get("partial_json")).and_then(Value::as_str).unwrap_or("");
                        if !piece.is_empty() {
                            json_parts.push(piece.to_string());
                        }
                        if entries.is_some() {
                            lps.get_or_insert_with(Vec::new);
                            lps_tools.entry(tool_n.max(0) as usize).or_default().extend(
                                logprobs::entries_from_json(entries),
                            );
                        }
                    }
                }
            }
            "content_block_stop" => {
                if !blocks.is_empty() {
                    if !text_parts.is_empty() || !thinking_parts.is_empty() {
                        flush_parts(&mut blocks, &mut text_parts, &mut thinking_parts);
                    }
                    let held_json = blocks.last().is_some_and(|block| block.get("_json").is_some());
                    if has_json || held_json {
                        // The raw JSON: the held pieces, or the ones a block start parked on the block.
                        let raw = if has_json {
                            let joined: String = json_parts.concat();
                            json_parts.clear();
                            has_json = false;
                            joined
                        } else {
                            take_member(blocks.last_mut().unwrap(), "_json")
                        };
                        let source = if raw.is_empty() { "{}" } else { raw.as_str() };
                        match serde_json::from_str::<Value>(source) {
                            Ok(parsed) => {
                                if let Some(block) = blocks.last_mut() {
                                    block["input"] = parsed;
                                }
                            }
                            // a call the output ended inside: it has no input to give
                            Err(_) => {
                                blocks.pop();
                            }
                        }
                    }
                }
            }
            "content_block_start" => {
                if !blocks.is_empty() {
                    if !text_parts.is_empty() || !thinking_parts.is_empty() {
                        flush_parts(&mut blocks, &mut text_parts, &mut thinking_parts);
                    }
                    if has_json {
                        let joined: String = json_parts.concat();
                        json_parts.clear();
                        has_json = false;
                        if let Some(block) = blocks.last_mut() {
                            block["_json"] = json!(joined);
                        }
                    }
                }
                let mut block = value.get("content_block").cloned().unwrap_or_else(|| json!({}));
                if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                    tool_n += 1;
                }
                if block.get("_json").is_some() {
                    has_json = true;
                    let parked = take_member(&mut block, "_json");
                    if !parked.is_empty() {
                        json_parts.push(parked);
                    }
                }
                blocks.push(block);
            }
            "message_start" => {
                msg = value.get("message").cloned();
            }
            "message_delta" => {
                if let Some(part) = value.get("logprobs") {
                    lps.get_or_insert_with(Vec::new).extend(logprobs::entries_from_json(part.get("content")));
                    let reasoning = part.get("reasoning_content");
                    if reasoning.and_then(Value::as_array).is_some_and(|entries| !entries.is_empty()) {
                        lps_reasoning.extend(logprobs::entries_from_json(reasoning));
                    }
                    if let Some(calls) = part.get("tool_calls").and_then(Value::as_array) {
                        if !calls.is_empty() {
                            for call in calls {
                                let index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                                lps_tools.entry(index).or_default().extend(
                                    logprobs::entries_from_json(call.get("content")),
                                );
                            }
                        }
                    }
                }
                let msg = msg.get_or_insert_with(|| default_message(Value::Null));
                msg["stop_reason"] =
                    value.pointer("/delta/stop_reason").cloned().unwrap_or(Value::Null);
                msg["stop_sequence"] =
                    value.pointer("/delta/stop_sequence").cloned().unwrap_or(Value::Null);
                // The usage update: existing members keep their place, new ones ride at the end.
                if let (Some(usage), Some(update)) = (msg.get_mut("usage"), value.get("usage")) {
                    if let (Some(usage), Some(update)) = (usage.as_object_mut(), update.as_object()) {
                        for (key, entry) in update {
                            usage.insert(key.clone(), entry.clone());
                        }
                    }
                }
                if let Some(timings) = value.get("timings").filter(|timings| is_truthy(timings)) {
                    msg["timings"] = timings.clone();
                }
            }
            // Anything else (a ping, a message_stop) rides through.
            _ => {}
        }
    }
    if !blocks.is_empty() {
        if !text_parts.is_empty() || !thinking_parts.is_empty() {
            flush_parts(&mut blocks, &mut text_parts, &mut thinking_parts);
        }
        let held_json = blocks.last().is_some_and(|block| block.get("_json").is_some());
        if has_json || held_json {
            blocks.pop();
        }
    }
    let mut msg = match msg {
        Some(msg) => msg,
        None => default_message(json!("end_turn")),
    };
    if msg.get("stop_reason") == Some(&Value::Null) || msg.get("stop_reason").is_none() {
        msg["stop_reason"] = json!("end_turn");
    }
    msg["content"] = json!(blocks);
    if let Some(lps) = lps {
        msg["logprobs"] = logprobs::logprobs_part(&lps, &lps_reasoning, &lps_tools);
    }
    msg
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logprobs::LpEntry;
    use crate::tool_calls::ToolCall;

    /// A logprob entry as the service delivers it: one token at the pinned logprob.
    fn lpe(token: &str) -> LpEntry {
        LpEntry {
            token: token.to_string(),
            logprob: -0.25,
            bytes: token.as_bytes().to_vec(),
            top_logprobs: vec![],
        }
    }

    /// The same entry as its OpenAI JSON shape, for expected values.
    fn lp(token: &str) -> Value {
        lpe(token).to_json()
    }

    fn call(name: &str, arguments: Value, id: &str) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments: arguments.as_object().cloned().unwrap_or_default(),
            id: id.to_string(),
        }
    }

    fn ev(name: &str, value: Value) -> AnthropicEvent {
        AnthropicEvent::new(name, value)
    }

    /// Serialize with the map's insertion order, the counterpart of Python's `_canonical`.
    fn canonical(value: &Value) -> String {
        serde_json::to_string(value).unwrap()
    }

    fn feed_all(emitter: &mut Emitter, items: &[ServiceItem]) -> Vec<AnthropicEvent> {
        let mut events = Vec::new();
        for item in items {
            events.extend(emitter.feed(item));
        }
        events
    }

    /// The opening `message_start` the collect edge cases build their streams on.
    fn msg_start(mid: &str) -> AnthropicEvent {
        ev(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": mid, "type": "message", "role": "assistant", "model": "m",
                    "content": [], "stop_reason": null, "stop_sequence": null,
                    "usage": { "input_tokens": 4, "output_tokens": 0 },
                },
            }),
        )
    }

    fn block_start(index: i64, block: Value) -> AnthropicEvent {
        ev("content_block_start", json!({ "type": "content_block_start", "index": index, "content_block": block }))
    }

    fn json_delta(index: i64, piece: &str) -> AnthropicEvent {
        ev(
            "content_block_delta",
            json!({
                "type": "content_block_delta", "index": index,
                "delta": { "type": "input_json_delta", "partial_json": piece },
            }),
        )
    }

    fn text_delta(index: i64, text: &str) -> AnthropicEvent {
        ev(
            "content_block_delta",
            json!({
                "type": "content_block_delta", "index": index,
                "delta": { "type": "text_delta", "text": text },
            }),
        )
    }

    fn thinking_delta(index: i64, text: &str) -> AnthropicEvent {
        ev(
            "content_block_delta",
            json!({
                "type": "content_block_delta", "index": index,
                "delta": { "type": "thinking_delta", "thinking": text },
            }),
        )
    }

    fn block_stop(index: i64) -> AnthropicEvent {
        ev("content_block_stop", json!({ "type": "content_block_stop", "index": index }))
    }

    /// `AnthropicEventsTests.test_multi_block_stream_events_and_key_order`: the block start/stop
    /// sequence and the exact key ordering of the block dicts, then the collected message.
    #[test]
    fn the_multi_block_stream_events_and_key_order() {
        let c0 = call("lookup", json!({ "q": "alpha" }), "call_0");
        let c1 = call("calc", json!({ "x": 1, "y": 2 }), "call_1");
        let items = vec![
            ServiceItem::Ping,
            ServiceItem::Logprobs(Channel::Reasoning, lpe("th"), None),
            ServiceItem::Event(Event::reasoning("th".into())),
            ServiceItem::Event(Event::reasoning(String::new())),
            ServiceItem::Logprobs(Channel::Reasoning, lpe("ink"), None),
            ServiceItem::Event(Event::reasoning("ink".into())),
            ServiceItem::Logprobs(Channel::Content, lpe("Hi"), None),
            ServiceItem::Event(Event::content("Hi".into())),
            ServiceItem::Event(Event::content(String::new())),
            ServiceItem::Logprobs(Channel::Content, lpe("!"), None),
            ServiceItem::Event(Event::content("!".into())),
            ServiceItem::Logprobs(Channel::Tool, lpe("{"), Some(0)),
            ServiceItem::Event(Event::with_call(EventKind::ToolStart, String::new(), Some(c0.clone()))),
            ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "{\"q\":".into(), Some(c0.clone()))),
            ServiceItem::Logprobs(Channel::Tool, lpe("}"), Some(0)),
            ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "\"alpha\"}".into(), Some(c0.clone()))),
            ServiceItem::Event(Event::with_call(EventKind::ToolCall, String::new(), Some(c0.clone()))),
            ServiceItem::Logprobs(Channel::Tool, lpe("c1"), Some(1)),
            ServiceItem::Event(Event::with_call(EventKind::ToolCall, String::new(), Some(c1.clone()))),
            ServiceItem::Logprobs(Channel::Tool, lpe("end"), Some(1)),
            ServiceItem::Done(DoneFacts {
                finish: "stop".into(),
                completion_tokens: 12,
                reused: Some(2),
                stop_sequence: None,
                timings: Some(json!({ "predicted_n": 12 })),
                reasoning_wrap_up: None,
                ..Default::default()
            }),
        ];
        let mut emitter = Emitter::new("test-model", 5, true, true, true, Some("msg_fixed"));
        let events = feed_all(&mut emitter, &items);

        // The block start/stop sequence and the exact key ordering of the block dicts.
        let starts: Vec<Value> = events
            .iter()
            .filter(|event| event.name == "content_block_start")
            .map(|event| event.value["content_block"].clone())
            .collect();
        let key_orders: Vec<Vec<&str>> = starts
            .iter()
            .map(|block| block.as_object().unwrap().keys().map(String::as_str).collect())
            .collect();
        assert_eq!(
            key_orders,
            vec![
                vec!["type", "thinking", "signature"],
                vec!["type", "text"],
                vec!["type", "id", "name", "input"],
                vec!["type", "id", "name", "input"],
            ]
        );
        let block_types: Vec<&str> =
            starts.iter().map(|block| block["type"].as_str().unwrap()).collect();
        assert_eq!(block_types, ["thinking", "text", "tool_use", "tool_use"]);

        let collected = collect(&events);
        let expected = json!({
            "id": "msg_fixed",
            "type": "message",
            "role": "assistant",
            "model": "test-model",
            "content": [
                { "type": "thinking", "thinking": "think", "signature": "" },
                { "type": "text", "text": "Hi!" },
                { "type": "tool_use", "id": "call_0", "name": "lookup", "input": { "q": "alpha" } },
                { "type": "tool_use", "id": "call_1", "name": "calc", "input": { "x": 1, "y": 2 } },
            ],
            "stop_reason": "tool_use",
            "stop_sequence": null,
            "usage": { "input_tokens": 3, "output_tokens": 12, "cache_read_input_tokens": 2 },
            "timings": { "predicted_n": 12 },
            "logprobs": {
                "content": [lp("Hi"), lp("!")],
                "reasoning_content": [lp("th"), lp("ink")],
                "tool_calls": [
                    { "index": 0, "content": [lp("{"), lp("}")] },
                    { "index": 1, "content": [lp("c1"), lp("end")] },
                ],
            },
        });
        assert_eq!(canonical(&collected), canonical(&expected));
    }

    /// `test_events_without_logprobs_and_stop_sequence`: no logprobs anywhere, and a stream that
    /// ended on a stop sequence reports it.
    #[test]
    fn events_without_logprobs_and_a_stop_sequence() {
        let items = vec![
            ServiceItem::Event(Event::reasoning("step".into())),
            ServiceItem::Event(Event::content("ans".into())),
            ServiceItem::Done(DoneFacts {
                finish: "stop".into(),
                completion_tokens: 3,
                reused: None,
                stop_sequence: Some("END".into()),
                timings: None,
                reasoning_wrap_up: None,
                ..Default::default()
            }),
        ];
        let mut emitter = Emitter::new("test-model", 2, true, false, true, Some("msg_seq"));
        let events = feed_all(&mut emitter, &items);
        for event in &events {
            assert!(event.value.get("logprobs").is_none(), "{} carried logprobs", event.name);
        }
        let collected = collect(&events);
        assert_eq!(collected["stop_reason"], json!("stop_sequence"));
        assert_eq!(collected["stop_sequence"], json!("END"));
        assert_eq!(
            collected["content"],
            json!([
                { "type": "thinking", "thinking": "step", "signature": "" },
                { "type": "text", "text": "ans" },
            ])
        );
    }

    /// A ping before the engine has counted the prompt opens nothing: the `message_start` waits for
    /// the first counted item.
    #[test]
    fn a_ping_before_the_prompt_is_counted_opens_nothing() {
        let mut emitter = Emitter::new("test-model", 5, false, false, true, Some("msg_late"));
        let pinged = feed_all(&mut emitter, &[ServiceItem::Ping]);
        assert!(pinged.is_empty());
        let opened = feed_all(&mut emitter, &[ServiceItem::Event(Event::content("hi".into()))]);
        assert_eq!(opened[0].name, "message_start");
        assert_eq!(opened[0].value["message"]["id"], json!("msg_late"));
    }

    /// `test_events_large_stream`: 40k events accumulate linearly into three blocks.
    #[test]
    fn the_large_stream_accumulates() {
        let total: usize = 40_000;
        let c0 = call("write", json!({ "data": "" }), "call_big");
        let mut items: Vec<ServiceItem> = Vec::new();
        for _ in 0..10_000 {
            items.push(ServiceItem::Event(Event::reasoning("r".into())));
        }
        for _ in 0..15_000 {
            items.push(ServiceItem::Event(Event::content("t".into())));
        }
        items.push(ServiceItem::Event(Event::with_call(EventKind::ToolStart, String::new(), Some(c0.clone()))));
        items.push(ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "{\"s\":\"".into(), Some(c0.clone()))));
        for _ in 0..total - 25_002 {
            items.push(ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "x".into(), Some(c0.clone()))));
        }
        items.push(ServiceItem::Event(Event::with_call(EventKind::ToolArgs, "\"}".into(), Some(c0.clone()))));
        items.push(ServiceItem::Event(Event::with_call(EventKind::ToolCall, String::new(), Some(c0.clone()))));
        items.push(ServiceItem::Done(DoneFacts {
            finish: "stop".into(),
            completion_tokens: total as u64,
            ..Default::default()
        }));

        let mut emitter = Emitter::new("test-model", 1, true, false, true, Some("msg_big"));
        let events = feed_all(&mut emitter, &items);
        let collected = collect(&events);
        let blocks = collected["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0]["thinking"], json!("r".repeat(10_000)));
        assert_eq!(blocks[1]["text"], json!("t".repeat(15_000)));
        assert_eq!(blocks[2]["input"], json!({ "s": "x".repeat(total - 25_002) }));
        assert_eq!(collected["stop_reason"], json!("tool_use"));
    }

    /// `test_partial_json_empty_invalid_and_unclosed`: an empty call parses as an empty object, a
    /// broken one is dropped, an unclosed-then-completed one is kept.
    #[test]
    fn partial_json_empty_invalid_and_unclosed() {
        let events = vec![
            msg_start("msg_1"),
            block_start(
                0,
                json!({ "type": "tool_use", "id": "t0", "name": "noop", "input": {} }),
            ),
            json_delta(0, ""),
            block_stop(0),
            block_start(
                1,
                json!({ "type": "tool_use", "id": "t1", "name": "bad", "input": {} }),
            ),
            json_delta(1, "{\"broken"),
            block_stop(1),
            block_start(
                2,
                json!({ "type": "tool_use", "id": "t2", "name": "ok", "input": {} }),
            ),
            json_delta(2, "{\"k\":"),
            json_delta(2, ""),
            json_delta(2, "\"v\"}"),
            block_stop(2),
            ev(
                "message_delta",
                json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": "end_turn", "stop_sequence": null },
                    "usage": { "output_tokens": 5 },
                }),
            ),
            ev("message_stop", json!({ "type": "message_stop" })),
        ];
        let msg = collect(&events);
        assert_eq!(
            canonical(&msg["content"]),
            canonical(&json!([
                { "type": "tool_use", "id": "t0", "name": "noop", "input": {} },
                { "type": "tool_use", "id": "t2", "name": "ok", "input": { "k": "v" } },
            ]))
        );
    }

    /// `test_empty_partial_json_without_stop_drops_block`: a call the output ended inside has no
    /// input to give, so the block is dropped rather than served half-built.
    #[test]
    fn empty_partial_json_without_stop_drops_block() {
        let events = vec![
            msg_start("msg_1"),
            block_start(
                0,
                json!({ "type": "tool_use", "id": "t0", "name": "f", "input": {} }),
            ),
            json_delta(0, ""),
        ];
        let msg = collect(&events);
        assert_eq!(msg["content"], json!([]));
        assert_eq!(msg["stop_reason"], json!("end_turn"));
    }

    /// `test_tool_block_without_deltas_kept_when_unclosed`: a call with no argument pieces at all
    /// keeps its empty input.
    #[test]
    fn a_tool_block_without_deltas_is_kept_when_unclosed() {
        let events = vec![
            msg_start("msg_1"),
            block_start(
                0,
                json!({ "type": "tool_use", "id": "t0", "name": "f", "input": {} }),
            ),
        ];
        let msg = collect(&events);
        assert_eq!(
            canonical(&msg["content"]),
            canonical(&json!([
                { "type": "tool_use", "id": "t0", "name": "f", "input": {} },
            ]))
        );
    }

    /// `test_unclosed_text_and_thinking_and_initial_values_preserved`: held pieces flush into the
    /// open block when the next block starts, and the block's own initial text is kept.
    #[test]
    fn unclosed_text_and_thinking_are_flushed() {
        let events = vec![
            msg_start("msg_1"),
            block_start(
                0,
                json!({ "type": "thinking", "thinking": "pre:", "signature": "sig1" }),
            ),
            thinking_delta(0, "a"),
            thinking_delta(0, ""),
            thinking_delta(0, "b"),
            // The next block starts without a content_block_stop on the previous one.
            block_start(1, json!({ "type": "text", "text": "hello " })),
            text_delta(1, "world"),
        ];
        let msg = collect(&events);
        assert_eq!(
            canonical(&msg["content"]),
            canonical(&json!([
                { "type": "thinking", "thinking": "pre:ab", "signature": "sig1" },
                { "type": "text", "text": "hello world" },
            ]))
        );
    }

    /// `test_message_delta_without_message_start_and_empty_logprobs`: a stream without a
    /// `message_start` collects into the default shell, and empty logprobs still produce the
    /// `logprobs` object.
    #[test]
    fn message_delta_without_message_start_and_empty_logprobs() {
        let mut json_event = json_delta(0, "{}");
        json_event.value["logprobs"] = json!([]);
        let events = vec![
            ev("ping", json!({ "type": "ping" })),
            block_start(
                0,
                json!({ "type": "tool_use", "id": "t0", "name": "f", "input": {} }),
            ),
            json_event,
            block_stop(0),
            ev(
                "message_delta",
                json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": "tool_use", "stop_sequence": null },
                    "usage": { "output_tokens": 1 },
                }),
            ),
        ];
        let msg = collect(&events);
        let expected = json!({
            "id": "",
            "type": "message",
            "role": "assistant",
            "model": "",
            "content": [{ "type": "tool_use", "id": "t0", "name": "f", "input": {} }],
            "stop_reason": "tool_use",
            "stop_sequence": null,
            "usage": { "input_tokens": 0, "output_tokens": 1 },
            "logprobs": { "content": [], "tool_calls": [{ "index": 0, "content": [] }] },
        });
        assert_eq!(canonical(&msg), canonical(&expected));
    }
}

// ---------------------------------------------------------------------------
// The /v1/messages route — the port of `ChatRoutes._anthropic` in `serve/handler_chat.py`
// (lines 264-315).
//
// The prepare phase resolves and validates the request — every 400 it can raise becomes the
// Anthropic error body the handler answers /v1/messages failures with — and the generation
// driver feeds the engine's tokens through the reply parser into the [`Emitter`], exactly as
// `anthropic_events` folds the service's items.
//
// Service-layer machinery the Python route rides on is staged, as it is for the other chat
// routes: the turn gate and the load (`_take_turn`/`svc.load`), the live request (`_open_live`,
// whose `msg_` id the emitter would pin), telemetry capture and primed replay, the SSE
// keep-alive beat, and the server's `--anthropic-think-unasked`, `--reasoning-budget`,
// `--more-samplers` and `--fit-max-tokens` settings. The prompt's token count reads as none
// until the engine's progress tracking lands, so `message_start` carries `input_tokens: 0`.
// ---------------------------------------------------------------------------

/// Anthropic's error body: `{"error": {"type", "message"}}` — the shape the handler answers
/// /v1/messages failures with (handler.py:851-875).
fn anthropic_error(status: u16, kind: &str, message: &str) -> Response {
    let body = json!({ "error": { "type": kind, "message": message } });
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
    (status, Json(body)).into_response()
}

/// A prepare failure as the handler maps a ValueError on /v1/messages (handler.py:857-863): a
/// 400 with the plain message.
fn client_error(message: &str) -> Response {
    anthropic_error(400, "invalid_request_error", message)
}

/// A body failure as the handler maps it (handler.py:851-856): the body's own status, and the
/// connection closes after it.
fn bad_body_error(error: &BadBody) -> Response {
    anthropic_error(error.status, "invalid_request_error", &error.message)
}

/// The engine's ERR text as the failure it classifies into (handler.py:857-875): a coded context
/// refusal becomes a 400 worded the way the Messages API words one (`ContextOverflow`'s
/// `anthropic_text`), the KV-pool refusal and a plain refusal 400s with the server's wording,
/// and the engine's own failure a 500.
fn engine_error(message: &str) -> (u16, &'static str, String) {
    match request_err(message, None) {
        RequestError::Overflow(overflow) => (400, "invalid_request_error", overflow.anthropic_text()),
        RequestError::KvRoom(text) | RequestError::Client(text) => (400, "invalid_request_error", text),
        RequestError::Engine(text) => (500, "server_error", text),
    }
}

/// The engine's DONE as the emitter's done facts. `reused`, `reasoning_tokens`, `stop_sequence`
/// and the retry reports ride the service pipeline's extended DONE parse, which the async
/// engine's DONE does not keep yet; they read as none today.
fn done_facts(info: &DoneInfo) -> DoneFacts {
    DoneFacts {
        finish: info.finish.clone(),
        completion_tokens: info.generated as u64,
        prompt_tokens: info.prompt_tokens as u64,
        ..Default::default()
    }
}

/// One SSE event of the Messages API: `event: <name>` plus the JSON object — Python's `send` in
/// `_anthropic` (handler_chat.py:301-302).
fn sse_event(event: &AnthropicEvent) -> SseEvent {
    SseEvent::default().event(&event.name).data(event.value.to_string())
}

/// The mid-stream error event: `{"type": "error", "error": {"type": "api_error", ...}}`
/// (handler_chat.py:308-314).
fn error_event(message: &str) -> AnthropicEvent {
    AnthropicEvent::new(
        "error",
        json!({ "type": "error", "error": { "type": "api_error", "message": message } }),
    )
}

/// Everything the generation driver needs, resolved and validated by the prepare phase.
struct PreparedAnthropic {
    /// The engine's GENT request line, payload included.
    payload: String,
    thinking_enabled: bool,
    /// The forced call's tools, for the parser to read their markup as calls.
    tools: Vec<Value>,
    /// The forced call's opening, for the parser to read as if the model had written it.
    parser_force: Option<String>,
    want_logprobs: bool,
    stream: bool,
}

/// `POST /v1/messages` — mirrors `ChatRoutes._anthropic` in `serve/handler_chat.py`.
pub async fn messages(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => return client_error(&format!("invalid request body: {error}")),
    };

    // The model resolves through the router exactly as handler.py:793-807's shared dispatch does: an
    // unknown name is a 404 in the Anthropic shape, and with one model loaded an unknown non-blank name
    // is still served by the only one (#456).
    let index = match resolve_model(&state, "/v1/messages", req.get("model")) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let model = state.models[index].clone();
    let engine = state.engines[index].clone();
    let tokenizer = Arc::clone(&state.tokenizers[index]);

    let prepared = match prepare_anthropic(&state, &model, engine.max_context(), &req) {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };
    let PreparedAnthropic {
        payload,
        thinking_enabled,
        tools,
        parser_force,
        want_logprobs,
        stream,
    } = prepared;

    let mut events = engine.generate(&payload);

    if !stream {
        // The blocking path (handler_chat.py lines 292-293): the whole generation through the
        // parser into the emitter, collected into the single message a non-streaming client gets.
        let mut tail = Utf8Tail::new();
        let mut parser = OutputParser::new(thinking_enabled, &tools, true);
        let mut em = Emitter::new(&model.name, 0, false, want_logprobs, false, None);
        let mut collected: Vec<AnthropicEvent> = Vec::new();
        // The forced opening feeds the parser as if the model had written it, as the service's
        // run does with `force`.
        if let Some(opening) = parser_force.as_deref() {
            for event in parser.feed(opening, false) {
                collected.extend(em.feed(&ServiceItem::Event(event)));
            }
        }
        let mut done: Option<DoneInfo> = None;
        let mut error: Option<String> = None;
        while let Some(event) = events.recv().await {
            match event {
                GenEvent::Token(id) => {
                    let text = tail.push(tokenizer.token_bytes(id));
                    if text.is_empty() {
                        continue;
                    }
                    for event in parser.feed(&text, false) {
                        collected.extend(em.feed(&ServiceItem::Event(event)));
                    }
                }
                GenEvent::Done(info) => {
                    done = Some(info);
                    break;
                }
                GenEvent::Err(message) => {
                    error = Some(message);
                    break;
                }
            }
        }
        let trailing = tail.flush();
        if !trailing.is_empty() {
            for event in parser.feed(&trailing, false) {
                collected.extend(em.feed(&ServiceItem::Event(event)));
            }
        }
        if let Some(message) = error {
            let (status, kind, message) = engine_error(&message);
            return anthropic_error(status, kind, &message);
        }
        if done.is_none() {
            // The engine ended the stream without a DONE: it died mid-request. Python's
            // `EngineDied` maps to a 503 with the death text (`self._died(e)`); the async
            // engine's channel close carries none yet, so the text is the server's own.
            return anthropic_error(503, "server_error", "the engine closed the stream");
        }
        let capped = done.as_ref().map(|info| info.finish == "length").unwrap_or(false);
        for event in parser.finish(capped) {
            collected.extend(em.feed(&ServiceItem::Event(event)));
        }
        if let Some(info) = done {
            collected.extend(em.feed(&ServiceItem::Done(done_facts(&info))));
        }
        (StatusCode::OK, Json(collect(&collected))).into_response()
    } else {
        messages_stream(
            events,
            tokenizer,
            thinking_enabled,
            tools,
            parser_force,
            want_logprobs,
            model.name.clone(),
        )
    }
}

/// The streaming path (handler_chat.py lines 294-315): the emitter's events go out as SSE
/// `event:` frames as the engine produces them, and a mid-stream failure becomes an `error`
/// event. The SSE keep-alive comment and the engine's death text ride the service wiring.
fn messages_stream(
    mut events: mpsc::UnboundedReceiver<GenEvent>,
    tokenizer: Arc<Tokenizer>,
    thinking_enabled: bool,
    tools: Vec<Value>,
    parser_force: Option<String>,
    want_logprobs: bool,
    model: String,
) -> Response {
    let (sender, receiver) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    tokio::spawn(async move {
        let mut tail = Utf8Tail::new();
        let mut parser = OutputParser::new(thinking_enabled, &tools, true);
        let mut em = Emitter::new(&model, 0, false, want_logprobs, true, None);
        if let Some(opening) = parser_force.as_ref() {
            for event in parser.feed(opening, false) {
                for event in em.feed(&ServiceItem::Event(event)) {
                    let _ = sender.send(Ok(sse_event(&event)));
                }
            }
        }
        let mut done: Option<DoneInfo> = None;
        let mut error: Option<String> = None;
        while let Some(event) = events.recv().await {
            match event {
                GenEvent::Token(id) => {
                    let text = tail.push(tokenizer.token_bytes(id));
                    if text.is_empty() {
                        continue;
                    }
                    for event in parser.feed(&text, false) {
                        for event in em.feed(&ServiceItem::Event(event)) {
                            let _ = sender.send(Ok(sse_event(&event)));
                        }
                    }
                }
                GenEvent::Done(info) => {
                    done = Some(info);
                    break;
                }
                GenEvent::Err(message) => {
                    error = Some(message);
                    break;
                }
            }
        }
        let trailing = tail.flush();
        if !trailing.is_empty() {
            for event in parser.feed(&trailing, false) {
                for event in em.feed(&ServiceItem::Event(event)) {
                    let _ = sender.send(Ok(sse_event(&event)));
                }
            }
        }
        if let Some(message) = error {
            // A mid-stream failure: an `error` event, worded as the route words one
            // (handler_chat.py:311-315 — a context refusal carries `anthropic_text`).
            let message = engine_error(&message).2;
            let _ = sender.send(Ok(sse_event(&error_event(&message))));
            return;
        }
        let capped = done.as_ref().map(|info| info.finish == "length").unwrap_or(false);
        for event in parser.finish(capped) {
            for event in em.feed(&ServiceItem::Event(event)) {
                let _ = sender.send(Ok(sse_event(&event)));
            }
        }
        if let Some(info) = done {
            for event in em.feed(&ServiceItem::Done(done_facts(&info))) {
                let _ = sender.send(Ok(sse_event(&event)));
            }
        }
    });

    Sse::new(UnboundedReceiverStream::new(receiver)).into_response()
}

/// The prepare phase — the port of `_anthropic`'s validation half (handler_chat.py lines
/// 265-286) with the service's `prepare` resolved inline, as the other chat routes do.
fn prepare_anthropic(
    state: &AppState,
    _model: &ModelInfo,
    max_context: u64,
    req: &Value,
) -> Result<PreparedAnthropic, Response> {
    // The request's messages, tools and template kwargs (line 265). The service's
    // `anthropic_think_unasked` setting (service_core.py:396, default True: a request that asks
    // nothing about thinking gets the template default) has no AppState counterpart yet, so it
    // reads as its default, true. The Qwen4 dialect's `late_system` is false, as
    // `qwen4::LATE_SYSTEM` reads.
    let (raw_messages, tools, kw) = match anthropic_to_messages(req, true, LATE_SYSTEM) {
        Ok(result) => result,
        Err(message) => return Err(client_error(&message)),
    };
    let tool_list: Option<Vec<Value>> = tools.list.as_ref().and_then(|list| list.as_array().cloned());

    // The forced call (line 266): a bad choice is a 400 with the plain message. The Qwen4
    // dialect's `forced_opening` is `forced_call`'s default opening.
    let (forced_tools, force) = match forced_call(
        req.get("tool_choice").unwrap_or(&Value::Null),
        tool_list.as_ref(),
        None,
    ) {
        Ok(result) => result,
        Err(message) => return Err(client_error(&message)),
    };

    // The token cap (line 267): 0 or -1 leaves it to the server, which answers with the rest of
    // the context.
    let asked = match checked_max_tokens(req, &["max_tokens"]) {
        Ok(asked) => asked,
        Err(error) => return Err(bad_body_error(&error)),
    };

    // The structured output (lines 268-269). The Qwen4 dialect's `format_kwargs` is empty, so
    // the kwargs the render path resolves (below) are all there is.
    let response_format = match structured::anthropic_format(req) {
        Ok(format) => format,
        Err(message) => return Err(client_error(&message)),
    };

    // `require_grammar` (lines 270-273): the refusal worded for the Messages API.
    if grammar::unenforced(state.grammar.enabled, response_format.as_ref()) {
        return Err(client_error(
            &"response_format json_schema and json_object (structured output) need grammar enabled \
              on this server; start it without --no-grammar, or send strict: true"
                .replace("response_format json_schema and json_object", "output_config.format json_schema"),
        ));
    }

    // The grammar (lines 274-275): `grammar_for` is gated on the server's `--grammar-engine`
    // setting, then the request's own grammar replaces the asks when it has one.
    let own = if state.grammar.engine {
        match grammar::grammar_spec(
            state.grammar.enabled,
            forced_tools.as_deref(),
            req.get("tool_choice"),
            req.get("tools"),
            response_format.as_ref(),
            true,
        ) {
            Ok(spec) => spec,
            Err(message) => return Err(client_error(&message)),
        }
    } else {
        None
    };
    let explicit = match grammar::request_grammar(
        req.get("grammar"),
        req.get("grammar_schema"),
        state.grammar.gbnf,
    ) {
        Ok(explicit) => explicit,
        Err(message) => return Err(client_error(&message)),
    };
    let has_tools = forced_tools.as_ref().map_or(false, |tools| !tools.is_empty());
    let grammar_spec = match grammar::explicit_grammar(explicit, own.as_ref(), has_tools) {
        Ok(spec) => spec,
        Err(message) => return Err(client_error(&message)),
    };

    // The budget and the sampling checks (lines 276-278). The server's own `--reasoning-budget`
    // default and `--more-samplers` flag have no AppState counterpart yet, so the budget
    // defaults to none and the samplers check rides the service wiring.
    if let Err(message) = service_core::reasoning_budget(req, 0, true) {
        return Err(client_error(&message));
    }
    if let Some(map) = req.as_object() {
        if let Err(message) = checked_sampling(map) {
            return Err(client_error(&message));
        }
    }

    // The logprobs ask (line 279) and the stop strings (line 280).
    let want_lp = match logprobs::checked(req.get("logprobs"), req.get("top_logprobs")) {
        Ok(value) => value,
        Err(message) => return Err(client_error(&message)),
    };
    let mut req = req.clone();
    req[logprobs::REQUEST_KEY] = want_lp.map_or(Value::Null, Value::from);
    if let Err(message) = stop_strings(Some(&req)) {
        return Err(client_error(&message));
    }

    // The template kwargs the converter resolved, with the service's `minimal_off`
    // (service_prompt.py:154-158 — Qwen4 has no `minimal` level, so minimal is thinking off),
    // the first half of `Service.thinking_kwargs`. Its second half (the server's default effort
    // when the request names neither an effort nor a thinking switch) has no AppState
    // counterpart yet and reads as none.
    let mut kwargs = qwen4::ThinkingKwargs {
        enable_thinking: kw.get("enable_thinking").and_then(Value::as_bool),
        reasoning_effort: kw.get("reasoning_effort").cloned(),
        preserve_reasoning: kw.get("preserve_reasoning").and_then(Value::as_bool),
    };
    if matches!(&kwargs.reasoning_effort, Some(Value::String(tier)) if tier == "minimal") {
        kwargs.reasoning_effort = None;
        kwargs.enable_thinking = Some(false);
    }
    let effort = match qwen4::thinking_effort(&kwargs) {
        Ok(effort) => effort,
        Err(message) => return Err(client_error(&message)),
    };

    // `thinking_on` (service_prompt.py:143-152): a request's thinking off bans the block,
    // except on a template with its own `none` level; a forced call prefilled with thinking off
    // starts the reply inside that call. The Qwen4 dialect's `none_effort` is false (the trait
    // default), so a request's thinking off bans the block whether forced or not — the same
    // `effort != Off` the sibling /v1/responses route resolves it to.
    let thinking_enabled = effort != ReasoningEffort::Off;

    let mut messages: Vec<Message> = Vec::with_capacity(raw_messages.len());
    for value in &raw_messages {
        match Message::from_value(value) {
            Ok(message) => messages.push(message),
            Err(message) => return Err(client_error(&message)),
        }
    }
    // `preserve_reasoning: false` empties the thinking of the assistant turns before the last
    // user turn, as the render path does.
    if kwargs.preserve_reasoning == Some(false) {
        qwen4::drop_history_reasoning(&mut messages);
    }

    let (mut prompt, plain, cuts) = match qwen4::render_spans(
        &messages,
        forced_tools.as_deref(),
        true,
        kwargs.enable_thinking,
        Some(effort),
    ) {
        Ok(rendered) => rendered,
        Err(message) => return Err(client_error(&message)),
    };

    // Without thinking the reply cannot open a thinking block, so the forced opening ends the
    // prompt and the parser reads it as if the model had written it (service_prompt.py:264).
    // The Qwen4 dialect's `nothink_lead` is empty.
    let forced_now = force.is_some() && !thinking_enabled;
    if forced_now {
        if let Some(opening) = force.as_deref() {
            prompt.push_str(opening);
        }
    }

    // The cap settles against the context (service_prompt.py:272-275): an unset cap is the rest
    // of the context, and `clip` cuts to the room it leaves. The server's `--fit-max-tokens`
    // setting has no AppState counterpart yet, so an asked cap rides as asked.
    let unset = asked <= 0;
    let max_new = if unset {
        max_context.saturating_sub(CTX_SLACK) as u32
    } else {
        asked as u32
    };

    // Python's `_debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))`
    // (line 286). The prompt's token count is the engine's to report — the tokenizer's encode
    // side is not ported yet (p3) — so it reads as none here.
    debug_req(
        "anthropic",
        &req,
        &raw_messages,
        forced_tools.as_deref(),
        max_new as i64,
        thinking_enabled,
        0,
    );

    // The sampling, as the other chat routes build it. The Messages path checks no logit bias,
    // so none rides.
    let sampling = Sampling {
        temperature: req.get("temperature").and_then(Value::as_f64),
        top_p: req.get("top_p").and_then(Value::as_f64),
        top_k: req.get("top_k").and_then(Value::as_i64),
        min_p: req.get("min_p").and_then(Value::as_f64),
        repetition_penalty: req.get("repetition_penalty").and_then(Value::as_f64),
        frequency_penalty: req.get("frequency_penalty").and_then(Value::as_f64),
        presence_penalty: req.get("presence_penalty").and_then(Value::as_f64),
        seed: req.get("seed").and_then(Value::as_i64),
        grammar: grammar_spec,
        // `gprompt` — the prompt's token count before a forced opening — needs the tokenizer's
        // encode side, which is not ported yet (p3); the forced-opening + grammar case runs
        // without it, as the other chat paths do.
        gprompt: None,
        logit_bias: None,
        logprobs: want_lp,
        ..Default::default()
    };
    let payload = match build_gent_payload(max_new, &sampling, &prompt, &plain, &cuts, unset) {
        Ok(payload) => payload,
        Err(message) => return Err(client_error(&message)),
    };

    let stream = req.get("stream").map_or(false, |value| is_truthy(value));

    Ok(PreparedAnthropic {
        payload,
        thinking_enabled,
        tools: forced_tools.unwrap_or_default(),
        parser_force: if forced_now { force } else { None },
        want_logprobs: want_lp.is_some(),
        stream,
    })
}

// ---------------------------------------------------------------------------
// The /v1/messages route's prepare phase — the port of `ChatRoutes._anthropic`'s
// validation half (serve/handler_chat.py:264-286). The Python tests that drive
// /v1/messages over HTTP (serve/tests/test_collectors_parity.py pins the emitter,
// which already has its own parity tests above) are matched here at the prepare
// phase, the same way responses.rs's route_tests pin its own.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod route_tests {
    use super::*;

    fn app_state(grammar: crate::GrammarOptions) -> Arc<AppState> {
        Arc::new(AppState {
            models: vec![crate::ModelInfo {
                name: "m".into(),
                max_context: 4096,
            }],
            engines: vec![],
            tokenizers: vec![],
            router: crate::router::Router::new(Vec::new(), crate::router::RouterConfig::default())
                .expect("an empty router builds"),
            grammar,
            api_key: String::new(),
            cors_origins: Vec::new(),
            host_names: Vec::new(),
            logs: Arc::new(crate::logbuf::LogBuffer::new()),
            ui_state: std::sync::OnceLock::new(),
            config_text: None,
            settings_view: None,
        })
    }

    fn state() -> Arc<AppState> {
        app_state(crate::GrammarOptions::default())
    }

    /// The response as its status and parsed body.
    async fn split(response: Response) -> (StatusCode, Value) {
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn the_anthropic_error_body_has_the_handler_shape() {
        // handler.py answers /v1/messages failures with {"error": {"type", "message"}}.
        let (status, body) = split(client_error("something went wrong")).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["message"], "something went wrong");
    }

    #[test]
    fn the_prepare_phase_builds_a_payload() {
        let state = state();
        let model = state.models[0].clone();
        // An explicit cap rides the GENT line as the request's own.
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 7});
        let prepared = prepare_anthropic(&state, &model, 4096, &req).expect("prepare");
        assert!(
            prepared.payload.starts_with("GENT 7 "),
            "payload: {}",
            prepared.payload
        );
        assert!(!prepared.stream);
        // Without a cap the request leaves it to the server: the rest of the context, clipped.
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        let prepared = prepare_anthropic(&state, &model, 4096, &req).expect("prepare");
        assert!(
            prepared.payload.starts_with("GENT 4088 clip=1 "),
            "payload: {}",
            prepared.payload
        );
    }

    #[tokio::test]
    async fn a_bad_tool_choice_is_a_400() {
        let state = state();
        let model = state.models[0].clone();
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                         "tools": [{"type": "function", "name": "lookup", "parameters": {}}],
                         "tool_choice": {"type": "function", "name": "missing"}});
        let response = match prepare_anthropic(&state, &model, 4096, &req) {
            Ok(_) => panic!("an unknown tool_choice should be refused"),
            Err(response) => response,
        };
        let (status, body) = split(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].as_str().unwrap().contains("tool_choice"));
    }

    #[test]
    fn thinking_follows_the_thinking_switch() {
        let state = state();
        let model = state.models[0].clone();
        // A request that turns thinking on thinks; one that turns it off does not.
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                         "thinking": {"type": "enabled"}});
        let prepared = prepare_anthropic(&state, &model, 4096, &req).expect("prepare");
        assert!(prepared.thinking_enabled);
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                         "thinking": {"type": "disabled"}});
        let prepared = prepare_anthropic(&state, &model, 4096, &req).expect("prepare");
        assert!(!prepared.thinking_enabled);
    }

    #[tokio::test]
    async fn structured_output_without_grammar_is_refused_in_anthropic_words() {
        // `--no-grammar`: a JSON response format the engine would not enforce is refused, worded
        // for the Messages API (handler_chat.py:270-273).
        let state = app_state(crate::GrammarOptions {
            enabled: false,
            gbnf: false,
            engine: true,
        });
        let model = state.models[0].clone();
        let req = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                         "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}});
        let response = match prepare_anthropic(&state, &model, 4096, &req) {
            Ok(_) => panic!("a JSON format without grammar should be refused"),
            Err(response) => response,
        };
        let (status, body) = split(response).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("output_config.format json_schema"),
            "{}",
            body["error"]["message"]
        );
    }

    #[test]
    fn engine_errors_map_to_their_status() {
        // A coded context refusal is a 400 in the Messages API's wording; the engine's own
        // failure a 500 (handler.py:857-875).
        let (status, kind, message) =
            engine_error("context_overflow prompt=100 context=4096 max_new=200: the prompt is too long");
        assert_eq!(status, 400);
        assert_eq!(kind, "invalid_request_error");
        assert!(message.contains("exceed context limit"), "{message}");
        let (status, kind, message) = engine_error("the engine died unexpectedly");
        assert_eq!(status, 500);
        assert_eq!(kind, "server_error");
        assert_eq!(message, "the engine died unexpectedly");
    }
}
