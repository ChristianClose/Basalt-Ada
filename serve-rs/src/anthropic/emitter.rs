#[allow(unused_imports)]
use super::*;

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
    Done(Box<DoneFacts>),
}

/// The logprob entries the emitter has collected but no delta has taken: the answer's, the thinking's
/// and each tool call's.
#[derive(Debug, Default)]
pub(super) struct LpAccum {
    pub(super) content: Vec<LpEntry>,
    pub(super) reasoning: Vec<LpEntry>,
    pub(super) tool: BTreeMap<usize, Vec<LpEntry>>,
}

/// The Messages API event emitter — the port of `anthropic_events` in `serve/api/anthropic.py`.
///
/// `model` is the served model's name, `input_tokens` the prompt's token count, `tokens_known` whether
/// the engine has counted the prompt (a text prompt the engine has not counted yet defers the
/// `message_start` until it has), `want_logprobs` whether the request asked for them, `stream` whether
/// the client streams (heartbeats go out only then), and `live_id` a pinned message id.
#[derive(Debug)]
pub struct Emitter {
    pub(super) model: String,
    pub(super) input_tokens: usize,
    pub(super) tokens_known: bool,
    pub(super) want_logprobs: bool,
    pub(super) stream: bool,
    pub(super) mid: String,
    /// Whether the `message_start` has gone out.
    pub(super) started: bool,
    /// The content block being written: -1 before the first, then its index.
    pub(super) index: i64,
    /// The open block's kind: "thinking", "text" or "tool_use"; `None` before the first.
    pub(super) open_kind: Option<&'static str>,
    /// Whether any tool call was opened.
    pub(super) used_tool: bool,
    /// The tool_use block being written: -1 before the first.
    pub(super) calls: i64,
    pub(super) lps: LpAccum,
    /// Calls sent piece by piece (a `tool_start` opened them), and those whose final `tool_call` came.
    pub(super) streamed: HashSet<String>,
    pub(super) finished: HashSet<String>,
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
    pub(super) fn begin(&mut self, out: &mut Vec<AnthropicEvent>) {
        if !self.started {
            self.started = true;
            out.push(self.start_event());
        }
    }

    /// The opening event: the message shell with the prompt's token count.
    pub(super) fn start_event(&self) -> AnthropicEvent {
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
    pub(super) fn close_event(&self) -> AnthropicEvent {
        AnthropicEvent::new(
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": self.index }),
        )
    }

    /// A `content_block_delta`, carrying the logprob entries of its tokens when the request asked.
    /// Mirrors the `delta` helper: a tool call's entries are popped for the current call; another
    /// channel's whole list rides and resets.
    pub(super) fn delta_event(&mut self, delta: Value, channel: &str) -> AnthropicEvent {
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
    pub(super) fn event(&mut self, ev: &Event, out: &mut Vec<AnthropicEvent>) {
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
    pub(super) fn tool_use_block(&mut self, ev: &Event, out: &mut Vec<AnthropicEvent>) {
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
    pub(super) fn done(&mut self, facts: &DoneFacts, out: &mut Vec<AnthropicEvent>) {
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
