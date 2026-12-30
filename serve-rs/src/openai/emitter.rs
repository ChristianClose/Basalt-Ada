#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The service-item emitter — the port of serve/api/openai.py's `openai_chunks` and
// `openai_collect`, over the service's [`ServiceItem`]s. The chat route feeds the run's
// items in; the non-streaming route collects the same chunks into one completion.
// ---------------------------------------------------------------------------

/// One wire output of the OpenAI emitter: an SSE `data:` payload (a `chat.completion.chunk`,
/// or the usage-only chunk an `include_usage` stream ends with), or the SSE keep-alive comment
/// `: keep-alive\n\n`.
#[derive(Debug, PartialEq)]
pub enum Wire {
    /// An SSE `data:` payload — a `chat.completion.chunk`.
    Data(Value),
    /// The SSE keep-alive comment. Python's handler writes `b": keep-alive\n\n"` when the chunk
    /// generator yields `None` — a quiet beat, every `KEEPALIVE_S` seconds of
    /// serve/service_core.py; the service's [`ServiceItem::Ping`] is that beat. A non-streaming
    /// collector drops it, as Python's `openai_collect` drops the `None` pings.
    KeepAlive,
}

/// The OpenAI emitter: folds a chat run's [`ServiceItem`]s into OpenAI chunks while the run
/// streams. [`collect_completion`] folds the same chunks into the non-streaming
/// `chat.completion`. Mirrors `openai_chunks` in serve/api/openai.py: the intro chunk, the
/// reasoning/content/tool-call deltas, the logprobs riding the next chunk that carries content
/// or a finish reason, the finish chunk with the usage totals, and the usage-only chunk under
/// `include_usage`.
pub struct Emitter {
    pub(super) id: String,
    pub(super) created: i64,
    pub(super) model: String,
    pub(super) include_usage: bool,
    pub(super) want_logprobs: bool,
    pub(super) streamer: ToolStreamer,
    /// Tokens' logprobs no chunk has taken yet: the answer's, the thinking's, and each tool
    /// call's by index (Python's `lps`, `lps_reasoning`, `lps_tools`).
    pub(super) lps: Vec<logprobs::LpEntry>,
    pub(super) lps_reasoning: Vec<logprobs::LpEntry>,
    pub(super) lps_tools: BTreeMap<usize, Vec<logprobs::LpEntry>>,
    /// The prompt-read figures a `prompt_progress` chunk carries, read on demand (Python's
    /// `progress_chunk` over `svc.prompt_progress`); None when the request did not ask for
    /// progress. Set by [`Emitter::enable_progress`]. `Send`: the non-streaming collector moves
    /// the emitter to the blocking pool.
    pub(super) progress: Option<Box<dyn Fn() -> Option<PromptProgressView> + Send>>,
    /// The prompt is still being read (Python's `reading`): the first item that is not a ping ends
    /// it. True only once progress is enabled.
    pub(super) reading: bool,
    /// The last `prompt_progress` sent, so an unchanged read is not sent twice (Python's `sent`).
    pub(super) sent: Option<PromptProgressView>,
}

impl Emitter {
    /// The emitter of one reply: `id` the response id the live request is registered under (Python
    /// registers the chat completion under the same id it yields), `model` the served name,
    /// `include_usage` the request's `stream_options.include_usage`, `want_logprobs` the request's
    /// checked logprobs ask.
    pub fn new(id: &str, model: &str, include_usage: bool, want_logprobs: bool) -> Self {
        Self {
            id: id.to_string(),
            created: unix_now(),
            model: model.to_string(),
            include_usage,
            want_logprobs,
            streamer: ToolStreamer::new(),
            lps: Vec::new(),
            lps_reasoning: Vec::new(),
            lps_tools: BTreeMap::new(),
            progress: None,
            reading: false,
            sent: None,
        }
    }

    /// Ask for prompt-progress chunks (llama.cpp's `return_progress`, serve/api/openai.py:80-117):
    /// from now on, every ping while the prompt is still read — and once more as the first answer
    /// lands — carries a `prompt_progress` chunk. `read` pulls the figures (Python's
    /// `svc.prompt_progress(n_prompt)`); the run's own thread calls it, so it must not take the
    /// core's lock.
    pub fn enable_progress(&mut self, read: Box<dyn Fn() -> Option<PromptProgressView> + Send>) {
        self.progress = Some(read);
        self.reading = true; // the prompt is being read until the first answer
    }

    /// Python's `progress_chunk` (serve/api/openai.py:83-97): a chunk with an empty assistant delta
    /// carrying `prompt_progress`; None when it says nothing new. `complete`: the read is over, so
    /// the processed count is the whole prompt.
    pub(super) fn progress_chunk(&mut self, complete: bool) -> Option<Wire> {
        let mut p = match self.progress.as_ref() {
            Some(read) => read()?,
            None => return None,
        };
        // A final read that already went out complete is not repeated, and a read that says nothing
        // new is not sent (Python's `sent`).
        if complete && p.processed == p.total && self.sent == Some(p) {
            return None;
        }
        if complete {
            p.processed = p.total;
        }
        if self.sent == Some(p) {
            return None;
        }
        self.sent = Some(p);
        let mut chunk = self.chunk(json!({ "role": "assistant", "content": null }), None, false);
        chunk["prompt_progress"] = json!({
            "total": p.total,
            "cache": p.cache,
            "processed": p.processed,
            "time_ms": p.time_ms,
        });
        Some(Wire::Data(chunk))
    }

    /// The chunk that introduces the assistant turn. Python's `openai_chunks` yields it before
    /// the run's first item, so the handler sends it before it starts the run.
    pub fn start(&mut self) -> Wire {
        Wire::Data(self.chunk(json!({ "role": "assistant", "content": "" }), None, false))
    }

    /// Fold one service item into the wire outputs — the body of Python's `openai_chunks` loop.
    pub fn feed(&mut self, item: &ServiceItem) -> Vec<Wire> {
        let mut out = Vec::new();
        // Python's `if reading and kind != "ping"` (serve/api/openai.py:107-111): the first item
        // that is not a ping ends the prompt read, so a final `prompt_progress` — the whole prompt
        // processed — goes out before that item's own chunk.
        let is_ping = matches!(item, ServiceItem::Ping);
        if self.reading && !is_ping {
            self.reading = false;
            if let Some(wire) = self.progress_chunk(true) {
                out.push(wire);
            }
        }
        match item {
            ServiceItem::Event(event) => match self.streamer.on_event(event) {
                Some(StreamDelta::Reasoning(text)) => {
                    out.push(Wire::Data(self.chunk(json!({ "reasoning_content": text }), None, false)));
                }
                Some(StreamDelta::Content(text)) => {
                    out.push(Wire::Data(self.chunk(json!({ "content": text }), None, false)));
                }
                Some(StreamDelta::ToolCalls(calls)) => {
                    out.push(Wire::Data(self.chunk(json!({ "tool_calls": calls }), None, false)));
                }
                None => {}
            },
            // Logprobs wait for the next chunk that carries content or a finish reason.
            ServiceItem::Logprobs(channel, entry, index) => {
                let slot = match index {
                    Some(i) => *i,
                    None => 0,
                };
                match channel {
                    logprobs::Channel::Content => self.lps.push(entry.clone()),
                    logprobs::Channel::Reasoning => self.lps_reasoning.push(entry.clone()),
                    logprobs::Channel::Tool => self
                        .lps_tools
                        .entry(slot)
                        .or_default()
                        .push(entry.clone()),
                }
            }
            ServiceItem::Ping => {
                // Python's ping branch (serve/api/openai.py:112-117): while the prompt is still
                // read, a ping carries the read's progress; a quiet beat is the keep-alive.
                if self.reading {
                    match self.progress_chunk(false) {
                        Some(wire) => out.push(wire),
                        None => out.push(Wire::KeepAlive),
                    }
                } else {
                    out.push(Wire::KeepAlive);
                }
            }
            ServiceItem::Done(facts) => {
                // Tokens whose text a stop string or the end held back ride an empty chunk
                // first (Python's `if lps or lps_reasoning or lps_tools: yield chunk({})`).
                if !self.lps.is_empty()
                    || !self.lps_reasoning.is_empty()
                    || !self.lps_tools.is_empty()
                {
                    out.push(Wire::Data(self.chunk(json!({}), None, false)));
                }
                let finish = self.streamer.finish_reason(&facts.finish);
                let prompt = facts.prompt_tokens;
                let completion = facts.completion_tokens;
                let mut details = json!({ "reasoning_tokens": facts.reasoning_tokens });
                if let Some(wrap_up) = &facts.reasoning_wrap_up {
                    details["reasoning_wrap_up"] = wrap_up.clone();
                }
                // Python's usage dict, serve/api/openai.py's done branch: the counts, the cache
                // reuse, and the reasoning tokens the completion spent thinking.
                let usage = json!({
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt.saturating_add(completion),
                    "prompt_tokens_details": { "cached_tokens": facts.reused.unwrap_or(0).min(prompt) },
                    "completion_tokens_details": details,
                });
                let mut last = final_chunk_value(
                    &self.id,
                    self.created,
                    &self.model,
                    &finish,
                    if self.include_usage {
                        Value::Null
                    } else {
                        usage.clone()
                    },
                );
                if let Some(timings) = &facts.timings {
                    // llama.cpp's field, verbatim: the speed its clients show.
                    last["timings"] = timings.clone();
                }
                out.push(Wire::Data(last));
                if self.include_usage {
                    // OpenAI's shape: the counts in a chunk of their own.
                    out.push(Wire::Data(usage_chunk_value(
                        &self.id,
                        self.created,
                        &self.model,
                        &usage,
                    )));
                }
            }
        }
        out
    }

    /// One `chat.completion.chunk` — the port of Python's `chunk` closure: the logprobs no
    /// chunk has taken ride this one when it carries content or a finish reason, unless it is a
    /// heartbeat (Python's `if want_logprobs and not heartbeat and (lps or ... or delta content
    /// or finish)`).
    pub(super) fn chunk(&mut self, delta: Value, finish: Option<&str>, heartbeat: bool) -> Value {
        let mut choice = json!({ "index": 0, "delta": delta, "finish_reason": finish });
        let pending = !self.lps.is_empty()
            || !self.lps_reasoning.is_empty()
            || !self.lps_tools.is_empty();
        let has_content = delta
            .get("content")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        if self.want_logprobs && !heartbeat && (pending || has_content || finish.is_some()) {
            choice["logprobs"] = logprobs::logprobs_part(&self.lps, &self.lps_reasoning, &self.lps_tools);
            self.lps.clear();
            self.lps_reasoning.clear();
            self.lps_tools.clear();
        }
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [choice],
        })
    }
}

/// Collect the emitter's chunks into the non-streaming `chat.completion` — the port of
/// `openai_collect` in serve/api/openai.py: keep-alives are dropped, the content and the
/// thinking are joined, the tool-call pieces are merged by index, a call the output ended inside
/// is dropped unless the reply finished on tool calls, and the usage rides the finish chunk's.
pub fn collect_completion(wires: &[Wire]) -> Value {
    let mut content = String::new();
    let mut reasoning = String::new();
    // Each tool call's index: its id, the name pieces, the argument pieces, merged as they arrive.
    let mut by_index: BTreeMap<usize, (Option<String>, Vec<String>, Vec<String>)> = BTreeMap::new();
    let mut last: Option<&Value> = None;
    // The last chunk that carries a choice: Python's `openai_collect` reads the finish reason off
    // the last chunk's choice and the usage off the last chunk, and the usage-only chunk that ends
    // an `include_usage` stream carries no choice — so the two are tracked apart.
    let mut finished: Option<&Value> = None;
    let mut lps: Option<Vec<logprobs::LpEntry>> = None;
    let mut lps_reasoning: Vec<logprobs::LpEntry> = Vec::new();
    let mut lps_tools: BTreeMap<usize, Vec<logprobs::LpEntry>> = BTreeMap::new();
    for wire in wires {
        let Wire::Data(chunk) = wire else { continue };
        let Some(ch) = chunk
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        else {
            // The usage-only chunk that ends an `include_usage` stream carries no delta.
            last = Some(chunk);
            continue;
        };
        finished = Some(chunk);
        if let Some(part) = ch.get("logprobs") {
            if lps.is_none() {
                lps = Some(Vec::new());
            }
            if let Some(entries) = part.get("content") {
                lps.get_or_insert_with(Vec::new)
                    .extend(logprobs::entries_from_json(Some(entries)));
            }
            if let Some(entries) = part.get("reasoning_content") {
                lps_reasoning.extend(logprobs::entries_from_json(Some(entries)));
            }
            if let Some(tools) = part.get("tool_calls").and_then(Value::as_array) {
                for t in tools {
                    let index = t.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if let Some(entries) = t.get("content") {
                        lps_tools
                            .entry(index)
                            .or_default()
                            .extend(logprobs::entries_from_json(Some(entries)));
                    }
                }
            }
        }
        if let Some(delta) = ch.get("delta") {
            if let Some(text) = delta.get("content").and_then(Value::as_str) {
                content.push_str(text);
            }
            if let Some(text) = delta.get("reasoning_content").and_then(Value::as_str) {
                reasoning.push_str(text);
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    // Streamed calls arrive in pieces: merge them by index.
                    let idx = tc
                        .get("index")
                        .and_then(Value::as_u64)
                        .map(|i| i as usize)
                        .unwrap_or(by_index.len());
                    let entry = by_index.entry(idx).or_insert((None, Vec::new(), Vec::new()));
                    if let Some(id) = tc.get("id").and_then(Value::as_str) {
                        entry.0 = Some(id.to_string());
                    }
                    if let Some(function) = tc.get("function") {
                        if let Some(name) = function.get("name").and_then(Value::as_str) {
                            entry.1.push(name.to_string());
                        }
                        if let Some(args) = function.get("arguments").and_then(Value::as_str) {
                            entry.2.push(args.to_string());
                        }
                    }
                }
            }
        }
        last = Some(chunk);
    }
    let mut calls: Vec<Value> = Vec::new();
    for (_, (id, names, args)) in &by_index {
        calls.push(json!({
            "id": id,
            "type": "function",
            "function": { "name": names.concat(), "arguments": args.concat() },
        }));
    }
    let finish = finished
        .and_then(|chunk| chunk.pointer("/choices/0/finish_reason"))
        .and_then(Value::as_str)
        .filter(|reason| !reason.is_empty())
        .unwrap_or("stop")
        .to_string();
    if finish != "tool_calls" && !calls.is_empty() {
        // A call the output ended inside: not a call the client can run.
        calls.retain(|call| {
            call.pointer("/function/arguments")
                .and_then(Value::as_str)
                .is_some_and(is_json)
        });
    }
    let mut message = json!({
        "role": "assistant",
        "content": if content.is_empty() { Value::Null } else { Value::String(content) },
    });
    if !reasoning.is_empty() {
        message["reasoning_content"] = Value::String(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    let usage = last
        .and_then(|chunk| chunk.get("usage"))
        .cloned()
        .unwrap_or_else(|| json!({ "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 }));
    let mut out = json!({
        "id": last
            .and_then(|chunk| chunk.get("id"))
            .and_then(Value::as_str)
            .unwrap_or(""),
        "object": "chat.completion",
        "created": last
            .and_then(|chunk| chunk.get("created"))
            .and_then(Value::as_i64)
            .unwrap_or(0),
        "model": last
            .and_then(|chunk| chunk.get("model"))
            .and_then(Value::as_str)
            .unwrap_or(""),
        "choices": [{ "index": 0, "message": message, "finish_reason": finish }],
        "usage": usage,
    });
    if let Some(part) = lps.as_ref().map(|entries| {
        logprobs::logprobs_part(entries, &lps_reasoning, &lps_tools)
    }) {
        out["choices"][0]["logprobs"] = part;
    }
    if let Some(timings) = last
        .and_then(|chunk| chunk.get("timings"))
        .filter(|t| !t.is_null())
    {
        out["timings"] = timings.clone();
    }
    out
}
