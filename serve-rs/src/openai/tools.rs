#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// stable_tool_order: cross-request tool-order stability (serve/frontend.py)
// ---------------------------------------------------------------------------

/// The most tool-name orders remembered for prefix stability. Python's `_TOOL_ORDERS_MAX`.
pub(super) const TOOL_ORDERS_MAX: usize = 64;

/// The orders of tool names seen, least recently used first — the Rust form of frontend.py's
/// module-level `_TOOL_ORDERS`, so a client that lists the same tools in another order keeps the
/// prompt prefix instead of re-reading the whole conversation.
pub struct ToolOrderCache {
    pub(super) orders: VecDeque<Vec<String>>,
    pub(super) max: usize,
}

impl ToolOrderCache {
    pub const fn new(max: usize) -> Self {
        ToolOrderCache { orders: VecDeque::new(), max }
    }
}

/// The process-wide cache of tool-name orders, mirroring frontend.py's `_TOOL_ORDERS` global.
pub(super) static TOOL_ORDERS: Mutex<ToolOrderCache> = Mutex::new(ToolOrderCache::new(TOOL_ORDERS_MAX));

/// The name a tool is ordered by, as `stable_tool_order`'s `name_of` (`lambda t: t["name"]`).
pub(super) fn tool_name(tool: &Value) -> String {
    tool.get("name").and_then(Value::as_str).unwrap_or("").to_string()
}

/// `stable_tool_order` over the process-wide cache, as `request_tools` in `api/responses.py` calls
/// it (the chat handler locks the same cache inline).
pub fn stable_tool_order_global(tools: &[Value]) -> Vec<Value> {
    let mut orders = TOOL_ORDERS.lock().unwrap_or_else(|e| e.into_inner());
    stable_tool_order(&mut orders, tools)
}

/// Puts `tools` in the order their names were first seen, so a client that lists the same tools in
/// another order keeps the prompt prefix (the template renders tools before the system prompt, so
/// one swap re-reads the whole conversation). The closest remembered order that shares at least
/// half the names decides: its tools keep its order and tools it lacks follow in the order sent,
/// which moves the prefix back the least. A tool set with no such relative, a single tool, or
/// duplicate names is left as sent. Mirrors `stable_tool_order` in `serve/frontend.py`.
pub fn stable_tool_order(cache: &mut ToolOrderCache, tools: &[Value]) -> Vec<Value> {
    /// Fewer tools than this are never reordered — there is nothing to stabilise.
    const MIN_TOOLS: usize = 2;
    if tools.len() < MIN_TOOLS {
        return tools.to_vec();
    }
    let names: Vec<String> = tools.iter().map(tool_name).collect();
    let have: HashSet<String> = names.iter().cloned().collect();
    if have.len() != names.len() {
        return tools.to_vec(); // duplicate names: left as sent
    }
    // The closest remembered order wins; iterating most-recent-first means ties go to the newest.
    let mut best: Option<usize> = None;
    let mut shared = 0;
    for (idx, order) in cache.orders.iter().enumerate().rev() {
        let n = order.iter().filter(|name| have.contains(*name)).count();
        if n > shared {
            best = Some(idx);
            shared = n;
        }
    }
    // A relative must share at least half the names, else the order sent is kept.
    let result: Vec<String> = if best.is_none() || shared * 2 < names.len() {
        names.clone()
    } else {
        let order = &cache.orders[best.expect("a best order was found")];
        let known: HashSet<String> = order.iter().cloned().collect();
        let mut reordered: Vec<String> = order.iter().filter(|n| have.contains(*n)).cloned().collect();
        reordered.extend(names.iter().filter(|n| !known.contains(*n)).cloned());
        reordered
    };
    // Move the winning order to the most-recent end and evict the oldest beyond the cap.
    cache.orders.retain(|o| o != &result);
    cache.orders.push_back(result.clone());
    while cache.orders.len() > cache.max {
        cache.orders.pop_front();
    }
    if result == names {
        return tools.to_vec();
    }
    let pos: HashMap<String, usize> = result.iter().enumerate().map(|(k, n)| (n.clone(), k)).collect();
    let mut sorted = tools.to_vec();
    sorted.sort_by(|a, b| {
        pos.get(&tool_name(a))
            .unwrap_or(&usize::MAX)
            .cmp(pos.get(&tool_name(b)).unwrap_or(&usize::MAX))
    });
    sorted
}

/// Restore each run of consecutive `tool` messages to the call order of the assistant immediately before
/// it, matched by `tool_call_id == tool_calls[].id`. A run is reordered only when the two id lists form a
/// complete, unambiguous, duplicate-free bijection: a length mismatch, a missing/empty/non-string id, a
/// duplicate id, or two different id sets leave the run exactly as received. Mirrors
/// `_order_chat_tool_results` in `serve/frontend.py`; its `_call_id` bookkeeping is unnecessary here
/// because the raw request already carries `tool_call_id`/`id`, which the converter reads.
///
/// The chat route's conversion (`frontend::openai_to_messages`) carries its own copy; the handler no
/// longer calls it directly, so it is exercised by this module's tests only.
#[allow(dead_code)]
pub fn order_chat_tool_results(messages: &[Value]) -> Vec<Value> {
    /// Sort key for a result whose id is not in the bijection; unreachable once the bijection check
    /// passes, but it keeps the sort key total.
    const UNRANKED: usize = usize::MAX;
    let mut out = messages.to_vec();
    let role_is = |m: &Value, role: &str| m.get("role").and_then(Value::as_str) == Some(role);
    let mut i = 0;
    while i < out.len() {
        if !role_is(&out[i], "tool") {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < out.len() && role_is(&out[j], "tool") {
            j += 1;
        }
        // The ids the preceding assistant offered; empty when it is not an assistant or has no calls.
        let offered: Vec<Option<String>> = if i > 0 && role_is(&out[i - 1], "assistant") {
            out[i - 1]
                .get("tool_calls")
                .and_then(Value::as_array)
                .map(|calls| {
                    calls
                        .iter()
                        .map(|c| c.get("id").and_then(Value::as_str).map(str::to_string))
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let returned: Vec<Option<String>> = out[i..j]
            .iter()
            .map(|m| m.get("tool_call_id").and_then(Value::as_str).map(str::to_string))
            .collect();
        let usable = |cid: &Option<String>| cid.as_deref().map(|s| !s.is_empty()).unwrap_or(false);
        if offered.len() == returned.len()
            && offered.iter().all(|c| usable(c))
            && returned.iter().all(|r| usable(r))
        {
            let offered_ids: HashSet<&str> = offered.iter().filter_map(|c| c.as_deref()).collect();
            let returned_ids: HashSet<&str> = returned.iter().filter_map(|r| r.as_deref()).collect();
            if offered_ids.len() == offered.len()
                && returned_ids.len() == returned.len()
                && offered_ids == returned_ids
            {
                let rank: HashMap<&str, usize> = offered
                    .iter()
                    .enumerate()
                    .filter_map(|(n, c)| c.as_deref().map(|s| (s, n)))
                    .collect();
                let mut run: Vec<Value> = out[i..j].to_vec();
                run.sort_by_key(|m| {
                    m.get("tool_call_id")
                        .and_then(Value::as_str)
                        .and_then(|cid| rank.get(cid).copied())
                        .unwrap_or(UNRANKED)
                });
                out[i..j].clone_from_slice(&run);
            }
        }
        i = j;
    }
    out
}

/// Whether `text` is a complete JSON document. Mirrors `_is_json` in `serve/api/openai.py`.
pub fn is_json(text: &str) -> bool {
    serde_json::from_str::<Value>(text).is_ok()
}

/// The arguments of a parsed call, JSON-encoded the way `json.dumps(..., ensure_ascii=False)` does.
pub(super) fn call_arguments(call: &ToolCall) -> String {
    qwen4::py_json_dump(&Value::Object(call.arguments.clone()))
}

/// The pieces of a blocking (non-streaming) reply, as `openai_collect` produces them.
///
/// The non-streaming chat route now collects through [`collect_completion`] over the emitter's
/// chunks; this is exercised by this module's tests only.
#[allow(dead_code)]
#[derive(Debug)]
pub struct ReplyParts {
    /// The concatenated `reasoning_content`.
    pub reasoning: String,
    /// The concatenated `content`.
    pub content: String,
    /// The complete `tool_calls` entries: `{id, type, function: {name, arguments}}`, in call order.
    pub tool_calls: Vec<Value>,
    /// The OpenAI `finish_reason`.
    pub finish: String,
}

/// Consume the parser's events into the pieces of a blocking reply. With `stream_tools` off the parser
/// emits whole `ToolCall` events; each becomes one complete `tool_calls` entry. The finish reason is
/// `tool_calls` exactly when at least one call came and the engine stopped cleanly; a call whose arguments
/// are not complete JSON is dropped unless the finish says `tool_calls` (mirrors `openai_collect`).
#[allow(dead_code)] // exercised by this module's tests; the handler collects through `collect_completion`.
pub fn collect_reply(events: &[OutEvent], engine_finish: &str) -> ReplyParts {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    for event in events {
        match event.kind {
            EventKind::Reasoning => reasoning.push_str(&event.text),
            EventKind::Content => content.push_str(&event.text),
            EventKind::ToolCall => {
                if let Some(call) = &event.call {
                    tool_calls.push(json!({
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call_arguments(call),
                        },
                    }));
                }
            }
            // `stream_tools` is off on this path, so the parser emits neither of these.
            EventKind::ToolStart | EventKind::ToolArgs => {}
        }
    }
    let finish = if !tool_calls.is_empty() && engine_finish == "stop" {
        "tool_calls".to_string()
    } else {
        finish_reason(engine_finish).to_string()
    };
    if finish != "tool_calls" {
        tool_calls.retain(|call| {
            call["function"]["arguments"].as_str().map(is_json).unwrap_or(false)
        });
    }
    ReplyParts { reasoning, content, tool_calls, finish }
}

/// The delta of one `chat.completion.chunk`, as `openai_chunks` emits it while streaming.
#[derive(Debug, PartialEq)]
pub enum StreamDelta {
    /// A `reasoning_content` piece.
    Reasoning(String),
    /// A `content` piece.
    Content(String),
    /// A `tool_calls` array: one partial or whole call entry, each carrying its `index`.
    ToolCalls(Value),
}

/// Tracks which tool calls have been sent piece by piece while streaming, mirroring the `streamed`,
/// `finished` and `calls` state of `openai_chunks` in `serve/api/openai.py`.
#[derive(Default)]
pub struct ToolStreamer {
    /// The index the next call takes (counts every call that was opened or completed whole).
    pub(super) next_index: usize,
    /// Call id -> index, for the calls sent piece by piece.
    pub(super) streamed: HashMap<String, usize>,
    /// The calls whose final `tool_call` arrived.
    pub(super) finished: HashSet<String>,
}

impl ToolStreamer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Consume one parser event and return the chunk delta it produces, if any. A `tool_call` that only
    /// completes an already-streamed call produces nothing; empty reasoning/content produce nothing.
    pub fn on_event(&mut self, event: &OutEvent) -> Option<StreamDelta> {
        match event.kind {
            EventKind::Reasoning => {
                if event.text.is_empty() {
                    None
                } else {
                    Some(StreamDelta::Reasoning(event.text.clone()))
                }
            }
            EventKind::Content => {
                if event.text.is_empty() {
                    None
                } else {
                    Some(StreamDelta::Content(event.text.clone()))
                }
            }
            EventKind::ToolStart => {
                let call = event.call.as_ref()?;
                let index = self.next_index;
                self.next_index += 1;
                self.streamed.insert(call.id.clone(), index);
                Some(StreamDelta::ToolCalls(json!([{
                    "index": index,
                    "id": call.id,
                    "type": "function",
                    "function": { "name": call.name, "arguments": "" },
                }])))
            }
            EventKind::ToolArgs => {
                let call = event.call.as_ref()?;
                let index = *self.streamed.get(&call.id)?;
                Some(StreamDelta::ToolCalls(json!([{
                    "index": index,
                    "function": { "arguments": event.text },
                }])))
            }
            EventKind::ToolCall => {
                let call = event.call.as_ref()?;
                if self.streamed.contains_key(&call.id) {
                    self.finished.insert(call.id.clone());
                    None
                } else {
                    let index = self.next_index;
                    self.next_index += 1;
                    Some(StreamDelta::ToolCalls(json!([{
                        "index": index,
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call_arguments(call),
                        },
                    }])))
                }
            }
        }
    }

    /// The finish reason of a streamed reply: `tool_calls` exactly when every call that was opened piece
    /// by piece also delivered its final `tool_call`, and the engine stopped cleanly.
    pub fn finish_reason(&self, engine_finish: &str) -> String {
        let whole = self.next_index > 0 && self.streamed.keys().all(|id| self.finished.contains(id));
        if whole && engine_finish == "stop" {
            "tool_calls".to_string()
        } else {
            finish_reason(engine_finish).to_string()
        }
    }
}
