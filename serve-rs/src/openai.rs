//! The OpenAI-compatible `/v1/chat/completions` endpoint.
//!
//! This is the Rust counterpart of `serve/handler_chat.py`'s `_openai` + `serve/api/openai.py`. The
//! path a request takes (Python's order, handler_chat.py:33-77):
//!
//! 1. parse and validate the request (`ChatRequest`, `checked_max_tokens`, `n == 1`, the stream
//!    options);
//! 2. convert it (`frontend::openai_to_messages`), resolve `tool_choice` (`forced_call`), and
//!    settle the grammar, the stops and the logprobs ask;
//! 3. take the model's turn and load it (the raw routes' pattern: `router.service_for` →
//!    `router.join` → `unit.load`);
//! 4. prepare the prompt on the granted replica (`RouterUnit::prepare` — the service renders the
//!    model's own chat template and settles the cap) and run it (`RouterUnit::run`);
//! 5. emit the run's [`ServiceItem`]s as OpenAI chunks (`Emitter`) — a stream of
//!    `chat.completion.chunk`s (SSE) or one collected `chat.completion` (`collect_completion`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::anthropic::ServiceItem;
use crate::engine::finish_reason;
use crate::engine_control::WakeEvent;
use crate::grammar;
use crate::handler_raw::{
    client_request_id_from, pin_session_from, render_raw_failure, resolve_model,
    server_failure_response, session_id_from, unknown_model_response, blocking, TurnGuard,
    run_unless_dropped, wait_for_turn_async,
};
use crate::live::LiveRequest;
use crate::logit_bias;
use crate::logprobs;
use crate::qwen4;
#[cfg(test)]
use crate::qwen4::THINK_CLOSE;
use crate::router::{JoinOpts, Router, RouterUnit};
use crate::service_run::{ChatPrepareArgs, ChatPrompt, ChatRunArgs, PrepareFailure, ServiceFlow};
use crate::service_status::PromptProgressView;
use crate::structured;
use crate::tool_calls::{forced_call, Event as OutEvent, EventKind, ToolCall};
use crate::{AppState, ModelInfo};

/// The engine rejects `prompt + max_new + CTX_SLACK > context`; the slack leaves room for the engine's own
/// bookkeeping. Mirrors `CTX_SLACK` in `serve/prompt.py`.
#[allow(dead_code)] // duplicate of errors::CTX_SLACK; the old responses.rs was its last user.
pub(crate) const CTX_SLACK: u64 = 8;
/// How many hex characters of a UUIDv4 form the completion id (`chatcmpl-<24 hex>`), matching
/// `uuid.uuid4().hex[:24]` in `serve/api/openai.py`.
const COMPLETION_ID_HEX_LEN: usize = 24;
/// The SSE sentinel that ends a stream.
const STREAM_DONE: &str = "[DONE]";

// ---------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------

/// A `/v1/chat/completions` request. Unknown fields are ignored, as OpenAI clients send vendor extensions;
/// `messages` and `tools` are kept raw because Python's `openai_to_messages` accepts double-encoded JSON
/// strings for them (`_object_list` decodes them) and validates each entry.
///
/// The sampler fields (temperature, top_p, …) are read off the raw request by
/// [`crate::handler_raw::sampling_from_raw`], as Python's `checked_sampling(req)` reads them off
/// `req`; the typed fields exist to validate the request's shape and to document the wire format.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    /// The request's `messages`; absent or null is an empty list, exactly as `req.get("messages")`
    /// treats it in `serve/frontend.py`.
    #[serde(default)]
    pub messages: Option<Value>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub n: Option<i64>,
    /// The request's `stream_options`, kept raw: `checked_stream_options` validates it and the
    /// handler reads `include_usage` from it, mirroring `req.get("stream_options")` in
    /// `serve/handler_chat.py`.
    #[serde(default)]
    pub stream_options: Option<Value>,
    /// The request's `return_progress` (llama.cpp's prompt-read reporting), kept raw because
    /// `checked_return_progress` validates it as a plain boolean.
    #[serde(default)]
    pub return_progress: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<i64>,
    #[serde(default)]
    pub max_completion_tokens: Option<i64>,
    #[serde(default)]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub min_p: Option<f64>,
    #[serde(default)]
    pub presence_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    pub seed: Option<i64>,
    /// The request's thinking controls, kept raw because `openai_to_messages` in `serve/frontend.py`
    /// accepts several spellings of each and validates them itself: `reasoning_effort` is a level
    /// name or a whole number, `reasoning_budget` is llama.cpp's token budget, `enable_thinking` is
    /// the top-level switch, and `reasoning` is the Responses-style `{"effort", "enabled"}` object.
    #[serde(default)]
    pub reasoning_effort: Option<Value>,
    #[serde(default)]
    pub reasoning_budget: Option<Value>,
    #[serde(default)]
    pub enable_thinking: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    // Basalt extensions beyond the OpenAI schema.
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub repetition_penalty: Option<f64>,
    /// The request's tools; absent or null is no tools, exactly as `req.get("tools")` treats it in
    /// `serve/frontend.py`. Kept raw: a double-encoded JSON string is accepted and `_tool_list` validates.
    #[serde(default)]
    pub tools: Option<Value>,
    /// OpenAI `tool_choice`: `"auto"` / `"none"` / `"required"` or a named-tool object. [`forced_call`]
    /// resolves it into the tools to offer and the opening of the call the reply must make.
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// OpenAI `response_format`: `{"type": "json_object"}` or
    /// `{"type": "json_schema", "json_schema": {...}}`. [`structured::check_format`] validates it and
    /// the grammar module turns it into the engine's grammar.
    #[serde(default)]
    pub response_format: Option<Value>,
    /// OpenAI `logit_bias`: a {token id: bias} map added to the logits before sampling.
    #[serde(default)]
    pub logit_bias: Option<Value>,
    /// OpenAI `logprobs`: `true` attaches the per-token log probabilities to the reply.
    #[serde(default)]
    pub logprobs: Option<Value>,
    /// OpenAI `top_logprobs`: how many likeliest alternatives per token (0..=20); needs `logprobs`.
    #[serde(default)]
    pub top_logprobs: Option<Value>,
    /// OpenAI `parallel_tool_calls`: false limits a reply to one tool call, and the engine's grammar
    /// spec then says `"parallel": false`.
    #[serde(default)]
    pub parallel_tool_calls: Option<Value>,
    /// OpenAI `stop`: a string or a list of strings that end the reply. [`crate::text::stop_strings`]
    /// validates it; the valid ones ride the sampling, and the run's `StopMatcher` cuts the answer
    /// at them (Python's `stop_strings(req)` in handler_chat.py, serve/service.py:98).
    #[serde(default)]
    pub stop: Option<Value>,
    /// Anthropic's `stop_sequences`: the same stops under the other route's name; Python's
    /// `stop_strings` reads it when `stop` is absent (serve/util/text.py:113).
    #[serde(default)]
    pub stop_sequences: Option<Value>,
    /// The request's own `grammar` (GBNF text) or `grammar_schema` (a JSON schema), held in place of
    /// what its response format asks for; only with the server's `--gbnf-grammar on`.
    #[serde(default)]
    pub grammar: Option<Value>,
    #[serde(default)]
    pub grammar_schema: Option<Value>,
}

/// Validate and pick the completion cap, mirroring `_checked_max_tokens` in `serve/handler_body.py`: each
/// key must be an integer >= -1, and the first non-zero value wins. `0` (or all keys absent) means "the rest
/// of the context", which the caller turns into the remaining room.
pub fn checked_max_tokens(completion: Option<i64>, tokens: Option<i64>) -> Result<i64, String> {
    let mut picked = 0;
    for (name, value) in [("max_completion_tokens", completion), ("max_tokens", tokens)] {
        if let Some(v) = value {
            if v < -1 {
                return Err(format!("{name}: expected an integer >= -1, not {v}"));
            }
            if picked == 0 && v != 0 {
                picked = v;
            }
        }
    }
    Ok(picked)
}

/// This server answers one choice per request (the engine generates one sequence), so anything but `n == 1`
/// is a 400. Mirrors `checked_n` in `serve/api/openai.py`.
pub fn checked_n(n: Option<i64>) -> Result<(), String> {
    match n {
        None | Some(1) => Ok(()),
        Some(other) => Err(format!("n: only 1 choice per request, not {other}")),
    }
}

/// `stream_options.include_usage`: true when the stream ends with OpenAI's usage-only chunk. A request that
/// does not stream has no stream to end and is answered as if the flag were absent, as OpenAI ignores it
/// without one. Other stream_options keys are ignored; the `Err` (a 400 before streaming) is for a value
/// that is not an object or a boolean. Mirrors `checked_stream_options` in `serve/api/openai.py`.
pub fn checked_stream_options(options: Option<&Value>, stream: Option<bool>) -> Result<bool, String> {
    let options = match options {
        None => return Ok(false),
        Some(Value::Object(map)) => map,
        Some(_) => return Err("stream_options: expected an object".to_string()),
    };
    let usage = match options.get("include_usage") {
        None | Some(Value::Null) => return Ok(false),
        Some(Value::Bool(usage)) => *usage,
        Some(_) => return Err("stream_options.include_usage: expected a boolean".to_string()),
    };
    Ok(usage && stream.unwrap_or(false))
}

/// llama.cpp's `return_progress`: true sends `prompt_progress` with the chunks of the prompt read; the
/// `Err` (a 400 before streaming) is for anything but a boolean. Mirrors `checked_return_progress` in
/// `serve/api/openai.py`. The prompt-progress chunks ride the service layer's progress reporting
/// (`RouterUnit::prompt_progress` over the engine's `prompt_progress`), which the streaming handler
/// emits on every ping while the prompt is read and once as the first answer lands.
pub fn checked_return_progress(value: Option<&Value>, stream: Option<bool>) -> Result<bool, String> {
    match value {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(flag)) => Ok(*flag && stream.unwrap_or(false)),
        Some(other) => Err(format!(
            "return_progress: expected a boolean, not {}",
            qwen4::py_repr(other)
        )),
    }
}

/// The index of the model a request names, or the first loaded model when it names none. `None` when it names
/// a model that is not loaded (or nothing is loaded).
pub fn select_model_index(models: &[ModelInfo], requested: Option<&str>) -> Option<usize> {
    match requested {
        Some(name) => models.iter().position(|model| model.name == name),
        None => models.first().map(|_| 0),
    }
}

// ---------------------------------------------------------------------------
// The thinking/content split
// ---------------------------------------------------------------------------

/// Floor a byte index down to the nearest UTF-8 character boundary, so a buffer can be split without
/// cutting a multi-byte character in half.
#[cfg(test)] // exercised by the unit tests; the wired paths parse with OutputParser
fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// Split a fully-decoded reply into `(reasoning, content)`, for the blocking path. Mirrors the Python
/// `OutputParser` with `thinking` set: everything before `` is reasoning, everything after is content, and
/// the newlines immediately after the close are not part of the answer. With thinking off the whole reply is
/// content; with thinking on and no close tag the whole reply is reasoning (the cap fell inside it).
#[cfg(test)] // exercised by the unit tests; the wired paths parse with OutputParser
pub fn split_thinking(text: &str, thinking_enabled: bool) -> (String, String) {
    if !thinking_enabled {
        return (String::new(), text.to_string());
    }
    match text.find(THINK_CLOSE) {
        Some(close_at) => {
            let reasoning = text[..close_at].to_string();
            let content = text[close_at + THINK_CLOSE.len()..]
                .trim_start_matches(['\n', '\r'])
                .to_string();
            (reasoning, content)
        }
        None => (text.to_string(), String::new()),
    }
}

/// Incremental counterpart of [`split_thinking`] for the streaming path: feed decoded text deltas, get
/// `(reasoning_delta, content_delta)` back, holding a trailing partial `` until it completes so a split
/// tag is never emitted as answer text. Mirrors `OutputParser`'s "a split tag is held until complete"
/// behaviour, narrowed to the thinking/content split (tool calls arrive with M2).
#[cfg(test)] // exercised by the unit tests; the wired paths parse with OutputParser
pub struct ThinkingSplitter {
    thinking_enabled: bool,
    /// Text held back: a possible partial `` at the end, or newlines still being trimmed.
    buffer: String,
    /// Whether the reply has passed `` (from here everything is content).
    in_content: bool,
    /// Whether newlines are still being trimmed off the start of the content.
    lead: bool,
}

#[cfg(test)] // exercised by the unit tests; the wired paths parse with OutputParser
impl ThinkingSplitter {
    pub fn new(thinking_enabled: bool) -> Self {
        ThinkingSplitter {
            thinking_enabled,
            buffer: String::new(),
            in_content: !thinking_enabled,
            lead: thinking_enabled,
        }
    }

    /// Trim the newlines off the start of the content while the lead trim is still active. Once real text
    /// has passed, later deltas are returned untouched.
    fn trim_lead(&mut self, text: &str) -> String {
        if !self.lead {
            return text.to_string();
        }
        let trimmed = text.trim_start_matches(['\n', '\r']);
        if !trimmed.is_empty() {
            self.lead = false;
        }
        trimmed.to_string()
    }

    /// Feed one decoded delta; returns the `(reasoning, content)` pieces that are now safe to emit.
    pub fn push(&mut self, delta: &str) -> (String, String) {
        if !self.thinking_enabled {
            return (String::new(), delta.to_string());
        }
        self.buffer.push_str(delta);

        if self.in_content {
            let held = std::mem::take(&mut self.buffer);
            let content = self.trim_lead(&held);
            return (String::new(), content);
        }

        if let Some(close_at) = self.buffer.find(THINK_CLOSE) {
            let reasoning = self.buffer[..close_at].to_string();
            let rest: String = self.buffer[close_at + THINK_CLOSE.len()..].to_string();
            self.buffer.clear();
            self.in_content = true;
            let content = self.trim_lead(&rest);
            return (reasoning, content);
        }

        // No close tag yet: emit the reasoning, holding back the last few characters in case they are the
        // start of a `` that the next delta will complete.
        let hold = (THINK_CLOSE.len() - 1).min(self.buffer.len());
        let emit_end = floor_char_boundary(&self.buffer, self.buffer.len() - hold);
        let reasoning: String = self.buffer.drain(..emit_end).collect();
        (reasoning, String::new())
    }

    /// End of stream: emit whatever the splitter still holds. Text held during the reasoning phase is
    /// reasoning; text held during the content phase is content.
    pub fn flush(&mut self) -> (String, String) {
        let held = std::mem::take(&mut self.buffer);
        if held.is_empty() {
            return (String::new(), String::new());
        }
        if self.in_content {
            let content = self.trim_lead(&held);
            (String::new(), content)
        } else {
            (held, String::new())
        }
    }
}

// ---------------------------------------------------------------------------
// Tool-call wiring (M2): parser events -> OpenAI chunks
// ---------------------------------------------------------------------------

/// The request's tools as the bare `{name, parameters}` functions the parser and the chat encoder expect,
/// with the request-side validation of `_tool_list` in `serve/frontend.py` (OpenAI "function" wrapper):
/// a list of tool objects, each with a non-empty name, an MCP `inputSchema` renamed to `parameters`, and a
/// `parameters` (or `parameters.properties`) object when present. Absent, null or a falsy value is no tools.
///
/// The chat route's conversion (`frontend::openai_to_messages`) carries its own copy of this; the
/// handler no longer calls it directly, so it is exercised by this module's tests only.
#[allow(dead_code)]
pub fn bare_tools(tools: Option<&Value>) -> Result<Vec<Value>, String> {
    /// The shape string Python's error messages name, for the OpenAI wrapper.
    const SHAPE: &str = "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}";
    let listed = match tools {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(t) if !qwen4::is_truthy(t) => return Ok(Vec::new()),
        Some(t) => t,
    };
    // A bad list shape is reported as the whole field being wrong, as `_tool_list` re-raises it.
    let wrapped = qwen4::object_list(Some(listed), "tools")
        .map_err(|_| format!("tools must be a list of tool objects, each {SHAPE}"))?;
    let mut functions = Vec::with_capacity(wrapped.len());
    for (i, entry) in wrapped.into_iter().enumerate() {
        // `fn = t.get("function", t) if t.get("type") == "function" else t`: the nested function object
        // for a wrapper entry, the entry itself otherwise.
        let nested = entry.get("type").and_then(Value::as_str) == Some("function");
        let mut fn_obj = if nested {
            entry.get("function").cloned().unwrap_or_else(|| entry.clone())
        } else {
            entry.clone()
        };
        let name = match fn_obj.get("name").and_then(Value::as_str) {
            Some(name) if !name.is_empty() => name.to_string(),
            _ => return Err(format!("tools[{i}] has no name: each tool must be {SHAPE}")),
        };
        // MCP tools/list entries can arrive alongside native definitions: normalise "inputSchema" to
        // "parameters" before validating, so the parser and the encoder see the same schema.
        if fn_obj.get("inputSchema").is_some() && fn_obj.get("parameters").is_none() {
            if let Some(obj) = fn_obj.as_object_mut() {
                if let Some((_, schema)) = obj.remove_entry("inputSchema") {
                    obj.insert("parameters".to_string(), schema);
                }
            }
        }
        validate_tool_schema(i, &name, fn_obj.get("parameters"))?;
        // Unwrap like `openai_to_messages`: the bare function object is what ships.
        functions.push(fn_obj);
    }
    Ok(functions)
}

/// A tool's `parameters` must be an object when present, and its `properties` too — mirroring the schema
/// checks of `_tool_list` in `serve/frontend.py`.
#[allow(dead_code)] // reached only through `bare_tools`, which the handler no longer calls.
fn validate_tool_schema(index: usize, name: &str, schema: Option<&Value>) -> Result<(), String> {
    const KEY: &str = "parameters";
    if let Some(schema) = schema.filter(|s| !s.is_null()) {
        if !schema.is_object() {
            return Err(format!(
                "tools[{index}] ({name}): \"{KEY}\" must be an object (the JSON schema of its parameters), not {}",
                py_type_name(schema)
            ));
        }
        if let Some(properties) = schema.get("properties").filter(|p| !p.is_null()) {
            if !properties.is_object() {
                return Err(format!(
                    "tools[{index}] ({name}): \"{KEY}.properties\" must be an object, not {}",
                    py_type_name(properties)
                ));
            }
        }
    }
    Ok(())
}

/// A JSON value's Python `type(...).__name__`, for the error texts of `_tool_list`.
#[allow(dead_code)] // reached only through `validate_tool_schema`.
fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_i64() || n.is_u64() => "int",
        Value::Number(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

// ---------------------------------------------------------------------------
// stable_tool_order: cross-request tool-order stability (serve/frontend.py)
// ---------------------------------------------------------------------------

/// The most tool-name orders remembered for prefix stability. Python's `_TOOL_ORDERS_MAX`.
const TOOL_ORDERS_MAX: usize = 64;

/// The orders of tool names seen, least recently used first — the Rust form of frontend.py's
/// module-level `_TOOL_ORDERS`, so a client that lists the same tools in another order keeps the
/// prompt prefix instead of re-reading the whole conversation.
pub struct ToolOrderCache {
    orders: Vec<Vec<String>>,
    max: usize,
}

impl ToolOrderCache {
    pub const fn new(max: usize) -> Self {
        ToolOrderCache { orders: Vec::new(), max }
    }
}

/// The process-wide cache of tool-name orders, mirroring frontend.py's `_TOOL_ORDERS` global.
static TOOL_ORDERS: Mutex<ToolOrderCache> = Mutex::new(ToolOrderCache::new(TOOL_ORDERS_MAX));

/// The name a tool is ordered by, as `stable_tool_order`'s `name_of` (`lambda t: t["name"]`).
fn tool_name(tool: &Value) -> String {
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
    cache.orders.push(result.clone());
    while cache.orders.len() > cache.max {
        cache.orders.remove(0);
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
fn call_arguments(call: &ToolCall) -> String {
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
    next_index: usize,
    /// Call id -> index, for the calls sent piece by piece.
    streamed: HashMap<String, usize>,
    /// The calls whose final `tool_call` arrived.
    finished: HashSet<String>,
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

// ---------------------------------------------------------------------------
// The handler
// ---------------------------------------------------------------------------

/// `POST /v1/chat/completions`.
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // The request as the client sent it — the converter and the sampling checks read it the way
    // Python's `req` does — and as the typed request the checks name their fields from.
    let request_value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let request: ChatRequest = match serde_json::from_value(request_value.clone()) {
        Ok(request) => request,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };

    // The model resolves through the router exactly as the raw routes do (handler_raw.rs's
    // `completions`): the index for the state's facts, then the unit the router serves it under.
    let model_value = request
        .model
        .as_deref()
        .map(|name| Value::String(name.to_string()));
    let index = match resolve_model(&state, "/v1/chat/completions", model_value.as_ref()) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let unit = match state.router.service_for(Some(state.models[index].name.as_str())) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/v1/chat/completions", model_value.as_ref()),
    };

    // Python's `_openai` (handler_chat.py:33-77), in its order. The conversion is the port of
    // `openai_to_messages`: the tool results restored to their assistant's call order, the tools in
    // their stable order, the thinking controls resolved into the template kwargs.
    let (messages, tools, kwargs) =
        match crate::frontend::openai_to_messages(&request_value, qwen4::LATE_SYSTEM) {
            Ok(converted) => converted,
            Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
        };
    // `tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)`:
    // a bad choice is a 400 before streaming.
    let tool_list: Option<Vec<Value>> = tools.as_ref().and_then(Value::as_array).cloned();
    let (forced_tools, force) = match forced_call(
        request.tool_choice.as_ref().unwrap_or(&Value::Null),
        tool_list.as_ref(),
        Some(&|name: &str| unit.forced_opening(if name.is_empty() { None } else { Some(name) })),
    ) {
        Ok(result) => result,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // `check_format(req.get("response_format"))` and `require_grammar(...)`: the format's shape and
    // the server's willingness to enforce it.
    if let Err(message) = structured::check_format(request.response_format.as_ref()) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }
    if grammar::unenforced(state.grammar.enabled, request.response_format.as_ref()) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "response_format json_schema and json_object (structured output) need grammar enabled \
             on this server; start it without --no-grammar, or send strict: true",
        );
    }
    // `kw.update(self.svc.dialect.format_kwargs(req.get("response_format")))`: the format kwargs the
    // model's dialect adds to the request's template kwargs.
    let mut kw: Map<String, Value> = kwargs.as_object().cloned().unwrap_or_default();
    kw.extend(unit.format_kwargs(request.response_format.as_ref()));

    // The sampling map: the request's sampler keys, checked (`checked_sampling`) and refused for a
    // sampler `--more-samplers` did not turn on — the raw routes' `sampling_from_raw`
    // (handler_raw.rs:180), reading the serving model's own flag.
    // Python's chat route reads `checked_sampling(req)` + `svc.require_more_samplers(req)`
    // (handler_chat.py:39/44); `require_more_samplers` reads `self.more_samplers` off the
    // service the request takes (service_load.py:334-338).
    let mut sampling = match crate::handler_raw::sampling_from_raw(&request_value, false, unit.more_samplers()) {
        Ok(sampling) => sampling,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // `checked_n(req)`: one choice per request.
    if let Err(message) = checked_n(request.n) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }
    // `include_usage = checked_stream_options(req)`: the stream's usage shape.
    let include_usage =
        match checked_stream_options(request.stream_options.as_ref(), request.stream) {
            Ok(include_usage) => include_usage,
            Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
        };
    // `checked_return_progress(req)`: llama.cpp's `return_progress` — a 400 on a non-boolean, and
    // when true (with a stream) the prompt read is reported as `prompt_progress` chunks
    // (serve/api/openai.py:80). The stream reads them off the unit's engine below.
    let return_progress =
        match checked_return_progress(request.return_progress.as_ref(), request.stream) {
            Ok(value) => value,
            Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
        };
    // `max_new = _checked_max_tokens(req, "max_completion_tokens", "max_tokens")`: 0 or -1 is the
    // rest of the context, which the service's prepare settles (its `_fit`).
    let requested = match checked_max_tokens(request.max_completion_tokens, request.max_tokens) {
        Ok(value) => value,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // The grammar: the request's own when it has one, else the grammar its tools and response
    // format ask for (Python's `req[GRAMMAR_KEY] = self._explicit_grammar(req, self.svc.grammar_for(
    // ...), tools)`, handler_chat.py:47-49).
    let parallel = request
        .parallel_tool_calls
        .as_ref()
        .map_or(true, |value| value != &Value::Bool(false));
    let own = match grammar::grammar_spec(
        state.grammar.enabled,
        forced_tools.as_deref(),
        request.tool_choice.as_ref(),
        request.tools.as_ref(),
        request.response_format.as_ref(),
        parallel,
    ) {
        Ok(spec) => spec,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    let explicit = match grammar::request_grammar(
        request.grammar.as_ref(),
        request.grammar_schema.as_ref(),
        state.grammar.gbnf,
    ) {
        Ok(explicit) => explicit,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    let has_tools = forced_tools.as_ref().map_or(false, |tools| !tools.is_empty());
    let grammar = match grammar::explicit_grammar(explicit, own.as_ref(), has_tools) {
        Ok(grammar) => grammar,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // An engine that does not understand the grammar key gets the request without one — Python's
    // `grammar_engine` false path serves the request as free text rather than refusing it.
    let grammar = if state.grammar.engine { grammar } else { None };
    // `stop_strings(req)`: a bad stop is a 400 before the run starts; the valid ones ride the
    // sampling, and the run's StopMatcher cuts the answer at them (serve/service.py:98).
    if let Err(message) = crate::text::stop_strings(Some(&request_value)) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }
    if let Some(stop) = request.stop.as_ref().filter(|value| !value.is_null()) {
        sampling.insert("stop".to_string(), stop.clone());
    } else if let Some(seq) = request.stop_sequences.as_ref().filter(|value| !value.is_null()) {
        sampling.insert("stop_sequences".to_string(), seq.clone());
    }
    // The budget keys the service's run reads off its sampling map (service_run.rs:1015): Python's
    // `req` carries them natively; the sampling map is this port's `req`.
    for key in ["reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"] {
        if let Some(value) = request_value.get(key).filter(|value| !value.is_null()) {
            sampling.insert(key.to_string(), value.clone());
        }
    }
    // `req[LOGPROBS_KEY] = checked_logprobs(req)`: the alternatives count the engine sends a `P`
    // line for, or none.
    let logprobs = match logprobs::checked(request.logprobs.as_ref(), request.top_logprobs.as_ref()) {
        Ok(count) => count,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    if let Some(count) = logprobs {
        sampling.insert(logprobs::REQUEST_KEY.to_string(), json!(count));
    }

    // Register the request under its response id (Python's `_open_live`), take the model's turn —
    // which may wait for a swap — and load it (Python's `_take_turn` + `self.svc.load()`). The turn
    // guard leaves it and closes the live entry when the handler returns (Python's `_end_request`).
    let id = completion_id();
    let session = session_id_from(&headers, &request_value, &state.session_headers);
    let live = state.router.live_open(
        &id,
        session.as_deref(),
        client_request_id_from(&headers).as_deref(),
    );
    let mut guard = TurnGuard {
        router: Arc::clone(&state.router),
        turn: None,
        live: Arc::clone(&live),
    };
    let turn = state.router.join(
        &unit,
        &JoinOpts {
            // Python's `generation=live is not None`; the live entry is always open here.
            generation: true,
            session: live.session(),
            prefix: &chat_pool_prefix(&state.router, &unit, &live, &messages),
            forced: force.is_some(),
            request_id: Some(live.id()),
        },
    );
    guard.turn = Some(Arc::clone(&turn));
    // The queue wait, the load, the prepare and the non-streaming run are synchronous and can
    // block for a long time: `blocking` keeps them from pinning a tokio worker.
    if let Err(failure) = wait_for_turn_async(&state.router, &turn).await {
        return server_failure_response(&failure, state.router.stopping());
    }
    // The granted replica (Python's `self.svc = self.turn.replica`): a pool selection may replace
    // the service the model resolved to.
    let unit = turn.replica();
    if let Err(failure) = blocking(|| unit.load()) {
        return server_failure_response(&failure, state.router.stopping());
    }
    // `req[BIAS_KEY] = checked_bias(req, self.svc.engine)`: after the load, as Python's order has
    // it. The facts come off the **granted replica** (`unit`, re-read above from `turn.replica()`),
    // which is what Python's `self.svc.engine` is — not off the server's engine for the configured
    // entry, which on a pool is a different card with its own vocab and batch.
    let info = unit.engine_info();
    let bias = match logit_bias::checked(request.logit_bias.as_ref(), info.as_ref(), unit.batch()) {
        Ok(bias) => bias,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    sampling.insert(logit_bias::REQUEST_KEY.to_string(), json!(bias));
    if let Some(spec) = grammar {
        sampling.insert(grammar::REQUEST_KEY.to_string(), spec);
    }

    // `ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force, ...)`:
    // render and settle the prompt on the granted replica — the service renders the model's own
    // chat template (the old handler's hardcoded `qwen4::render_spans` is gone). Python's
    // `EngineStarting` is a 503 the client can retry; the request's own refusals are the 400s, and
    // the engine's own failure the 500, as [`RequestError`] classifies them. Python's
    // ContextOverflow (serve/prompt.py:17) is a ValueError — a client error, a 400.
    let prepare_tools = forced_tools
        .as_ref()
        .map(|tools| Value::Array(tools.clone()));
    let prepare_result = blocking(|| {
        unit.prepare(&ChatPrepareArgs {
            messages: &messages,
            tools: prepare_tools.as_ref(),
            kwargs: &kw,
            max_new: requested,
            force: force.as_deref(),
        })
    });
    let prepared = match prepare_result {
        Ok(prepared) => prepared,
        Err(PrepareFailure::Starting(message)) => {
            return error_response(StatusCode::SERVICE_UNAVAILABLE, &message)
        }
        Err(PrepareFailure::Request(request_error)) => {
            let status = if request_error.is_engine() {
                StatusCode::INTERNAL_SERVER_ERROR
            } else {
                StatusCode::BAD_REQUEST
            };
            return error_response(status, request_error.message());
        }
    };

    // Python's `svc.prompt_progress(len(ids))` (serve/api/openai.py:95): the token count stands in
    // for the total when the engine has stated only the cached prefix. A text prompt is tokenised
    // by the service during the run, so its count is not known here and the engine's total is used.
    let n_prompt = match &prepared.prompt {
        ChatPrompt::Ids(ids) => Some(ids.len() as i64),
        ChatPrompt::Text { .. } => None,
    };

    // `cancel = self._client_cancel()`: the run's wake event. The client-disconnect wiring is
    // deferred with the raw path's (handler_raw.rs's `wait_for_turn` note).
    let cancel = Arc::new(WakeEvent::new());
    let args = ChatRunArgs {
        prompt: prepared.prompt,
        thinking: prepared.thinking,
        // Python passes the forced tools to the run; the parser reads them off it.
        tools: forced_tools,
        max_new: prepared.max_new,
        sampling: Some(sampling),
        cancel: Arc::clone(&cancel),
        force,
        session,
        live: Some(Arc::clone(&live)),
        // Python's `stream_tools=bool(req.get("stream"))` (serve/api/openai.py:106).
        stream_tools: request.stream.unwrap_or(false),
        pin_session: pin_session_from(&headers),
    };

    if request.stream.unwrap_or(false) {
        stream_chat(
            unit,
            guard,
            args,
            id,
            state.models[index].name.clone(),
            include_usage,
            logprobs.is_some(),
            return_progress,
            n_prompt,
        )
    } else {
        // Python's `openai_collect(chunks)`: the same chunks, collected into one completion.
        let mut emitter = Emitter::new(
            &id,
            &state.models[index].name,
            include_usage,
            logprobs.is_some(),
        );
        let mut wires = vec![emitter.start()];
        // The run goes to the blocking pool and owns everything it touches, the turn guard
        // included: a client that leaves drops this future, which sets `cancel` and ends the run,
        // and the turn is held until the run has really ended.
        let ran = run_unless_dropped(&cancel, move || {
            let _guard = guard;
            let result = unit.run(args, &mut |item| {
                wires.extend(emitter.feed(&item));
                ServiceFlow::Continue
            });
            (result, wires)
        })
        .await;
        let (result, wires) = match ran {
            Ok(outcome) => outcome,
            Err(failure) => return server_failure_response(&failure, state.router.stopping()),
        };
        if let Err(failure) = result {
            return render_raw_failure(&failure);
        }
        Json(collect_completion(&wires)).into_response()
    }
}

/// The streaming answer: the run goes to a worker thread — the unit is `Send + Sync` — forwarding
/// the emitter's wires as they are made, Python's `openai_chunks` generator feeding the SSE loop
/// (handler_chat.py:66-77). The turn guard rides the thread: the turn is left and the live entry
/// closed when the run ends, as Python's `_end_request` runs when the SSE loop completes. A client
/// that leaves winds the run down (`ServiceFlow::Stop`, Python's `GeneratorExit`); an engine that
/// dies or an `ERR` that lands after the stream started rides an error chunk, and the `[DONE]`
/// follows from the stream's tail either way.
fn stream_chat(
    unit: Arc<dyn RouterUnit>,
    guard: TurnGuard,
    args: ChatRunArgs,
    id: String,
    model: String,
    include_usage: bool,
    want_logprobs: bool,
    return_progress: bool,
    n_prompt: Option<i64>,
) -> Response {
    let (sender, receiver) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let tx = sender.clone();
    // The client-disconnect wire (handoff 5.3): the SSE body below carries this run's cancel, so a
    // client that leaves — even while the request is still queued at the service level — sets it,
    // and the turn wait gives the place up instead of holding it until the first token.
    let cancel = Arc::clone(&args.cancel);
    std::thread::spawn(move || {
        let _guard = guard;
        let mut emitter = Emitter::new(&id, &model, include_usage, want_logprobs);
        // llama.cpp's `return_progress`: the emitter reads the prompt-read figures off the unit's
        // engine on every ping while the prompt is read and once as the first answer lands. The
        // read is a direct engine call, never through the core's lock (which this run holds).
        if return_progress {
            let progress_unit = Arc::clone(&unit);
            emitter.enable_progress(Box::new(move || progress_unit.prompt_progress(n_prompt)));
        }
        let _ = tx.send(Ok(wire_event(emitter.start())));
        let result = unit.run(args, &mut |item| {
            for wire in emitter.feed(&item) {
                if tx.send(Ok(wire_event(wire))).is_err() {
                    return ServiceFlow::Stop;
                }
            }
            ServiceFlow::Continue
        });
        if let Err(failure) = result {
            let _ = tx.send(Ok(Event::default().data(
                json!({ "error": { "message": failure.message(), "type": "server_error" } })
                    .to_string(),
            )));
        }
        // Python's `openai_chunks` ends the stream with the `[DONE]` line (handler_chat.py:77).
        let _ = tx.send(Ok(Event::default().data(STREAM_DONE)));
    });
    Sse::new(crate::handler_raw::CancelOnStream::new(
        UnboundedReceiverStream::new(receiver),
        &cancel,
    ))
    .into_response()
}

/// One wire as the SSE event that carries it: a data chunk, or the keep-alive comment. Python's
/// handler writes `b": keep-alive\n\n"` when the chunk generator yields `None`
/// (handler_chat.py:70); axum's `comment` writes the same bytes.
fn wire_event(wire: Wire) -> Event {
    match wire {
        Wire::Data(value) => Event::default().data(value.to_string()),
        Wire::KeepAlive => Event::default().comment("keep-alive"),
    }
}

/// The prompt head a pooled model's chat turn carries (Python's `_take_turn`'s messages branch,
/// handler.py:258-267): `"chat\n"` then each message's JSON — sorted keys, as Python's
/// `json.dumps(message, sort_keys=True)` — up to `POOL_PREFIX_CHARS`, each message on its own line
/// so adding turns preserves the earlier prefix. Only for a pooled model whose request names no
/// session.
fn chat_pool_prefix(
    router: &Router,
    unit: &Arc<dyn RouterUnit>,
    live: &LiveRequest,
    messages: &[Value],
) -> String {
    if live.session().is_some() || !router.is_pooled(unit) {
        return String::new();
    }
    let mut chunks: Vec<String> = vec!["chat\n".to_string()];
    let mut remaining =
        crate::router::POOL_PREFIX_CHARS as isize - chunks[0].chars().count() as isize;
    for message in messages {
        let text = serde_json::to_string(&sort_keys(message)).unwrap_or_default();
        let head: String = text.chars().take(remaining.max(0) as usize).collect();
        let chunk = format!("{head}\n");
        remaining -= chunk.chars().count() as isize;
        chunks.push(chunk);
        if remaining <= 0 {
            break;
        }
    }
    chunks.concat()
}

/// A value with its object keys sorted, as Python's `json.dumps(..., sort_keys=True)` does (the
/// crate's `Map` keeps insertion order).
fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| (key.clone(), sort_keys(value)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

/// The finish chunk: the empty delta, the finish reason, and the usage totals (or `null` when the
/// counts ride a chunk of their own under `include_usage`). Mirrors the done branch's `chunk` call
/// in `openai_chunks` (serve/api/openai.py).
fn final_chunk_value(id: &str, created: i64, model: &str, finish: &str, usage: Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish,
        }],
        "usage": usage,
    })
}

/// The usage-only chunk that ends a stream when `stream_options.include_usage` asked for it: OpenAI's
/// shape puts the counts in a chunk of their own, with no choices. Mirrors the trailing yield of
/// `openai_chunks` in `serve/api/openai.py`.
fn usage_chunk_value(id: &str, created: i64, model: &str, usage: &Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage,
    })
}

/// A `chatcmpl-<24 hex>` completion id, matching `serve/api/openai.py`.
fn completion_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("chatcmpl-{}", &hex[..COMPLETION_ID_HEX_LEN])
}

/// The current Unix time in whole seconds.
fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// An OpenAI-shaped error body.
pub(crate) fn error_response(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
            }
        })),
    )
        .into_response()
}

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
    id: String,
    created: i64,
    model: String,
    include_usage: bool,
    want_logprobs: bool,
    streamer: ToolStreamer,
    /// Tokens' logprobs no chunk has taken yet: the answer's, the thinking's, and each tool
    /// call's by index (Python's `lps`, `lps_reasoning`, `lps_tools`).
    lps: Vec<logprobs::LpEntry>,
    lps_reasoning: Vec<logprobs::LpEntry>,
    lps_tools: BTreeMap<usize, Vec<logprobs::LpEntry>>,
    /// The prompt-read figures a `prompt_progress` chunk carries, read on demand (Python's
    /// `progress_chunk` over `svc.prompt_progress`); None when the request did not ask for
    /// progress. Set by [`Emitter::enable_progress`]. `Send`: the non-streaming collector moves
    /// the emitter to the blocking pool.
    progress: Option<Box<dyn Fn() -> Option<PromptProgressView> + Send>>,
    /// The prompt is still being read (Python's `reading`): the first item that is not a ping ends
    /// it. True only once progress is enabled.
    reading: bool,
    /// The last `prompt_progress` sent, so an unchanged read is not sent twice (Python's `sent`).
    sent: Option<PromptProgressView>,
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
    fn progress_chunk(&mut self, complete: bool) -> Option<Wire> {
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
    fn chunk(&mut self, delta: Value, finish: Option<&str>, heartbeat: bool) -> Value {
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

#[cfg(test)]
mod tests {
    use super::*;
    // The prompt-read counter the progress tests move their source through.
    use std::sync::atomic::{AtomicI64, Ordering};
    // The done line's facts: only the tests name the type (the emitter matches the item).
    use crate::anthropic::DoneFacts;
    // The thinking-effort levels and the reply parser: the tests name them; the wired handler
    // reaches them through the service layer.
    use crate::output_parser::OutputParser;
    use crate::qwen4::ReasoningEffort;

    #[test]
    fn the_request_carries_the_stop_fields() {
        // Python's `stop_strings(req)` reads `stop` / `stop_sequences` off the request
        // (serve/util/text.py:113); the handler validates them and rides the valid ones on the
        // sampling, where the run's StopMatcher cuts the answer at them.
        let req: ChatRequest = serde_json::from_value(json!({
            "model": "m",
            "messages": [],
            "stop": ["\n\n"],
            "stop_sequences": ["END"],
        }))
        .unwrap();
        assert_eq!(req.stop, Some(json!(["\n\n"])));
        assert_eq!(req.stop_sequences, Some(json!(["END"])));
        // Absent stops are no stops: the handler leaves the sampling without a `stop` key.
        let req: ChatRequest = serde_json::from_value(json!({ "model": "m", "messages": [] })).unwrap();
        assert_eq!(req.stop, None);
        assert_eq!(req.stop_sequences, None);
    }

    #[test]
    fn checked_max_tokens_picks_the_first_non_zero() {
        assert_eq!(checked_max_tokens(None, None).unwrap(), 0);
        assert_eq!(checked_max_tokens(None, Some(100)).unwrap(), 100);
        assert_eq!(checked_max_tokens(Some(50), Some(100)).unwrap(), 50);
        // 0 means "rest of context", never picked.
        assert_eq!(checked_max_tokens(Some(0), Some(0)).unwrap(), 0);
        assert!(checked_max_tokens(None, Some(-5)).is_err());
    }

    #[test]
    fn checked_n_rejects_anything_but_one() {
        assert!(checked_n(None).is_ok());
        assert!(checked_n(Some(1)).is_ok());
        assert!(checked_n(Some(2)).is_err());
    }

    #[test]
    fn checked_stream_options_rejects_a_non_object_and_a_non_boolean() {
        // Mirrors test_openai_surface.py::test_bad_stream_options_is_a_400: the three bad bodies.
        let list = json!([]);
        assert_eq!(
            checked_stream_options(Some(&list), Some(true)).unwrap_err(),
            "stream_options: expected an object"
        );
        for options in [json!({"include_usage": "yes"}), json!({"include_usage": 1})] {
            assert_eq!(
                checked_stream_options(Some(&options), Some(true)).unwrap_err(),
                "stream_options.include_usage: expected a boolean"
            );
        }
    }

    #[test]
    fn checked_stream_options_needs_the_flag_and_a_stream() {
        // Absent, empty, null and false all read as absent.
        assert!(!checked_stream_options(None, Some(true)).unwrap());
        assert!(!checked_stream_options(Some(&json!({})), Some(true)).unwrap());
        assert!(!checked_stream_options(Some(&json!({"include_usage": null})), Some(true)).unwrap());
        assert!(!checked_stream_options(Some(&json!({"include_usage": false})), Some(true)).unwrap());
        // OpenAI ignores the flag without a stream to end (test_include_usage_does_not_change_a_non_streaming_reply).
        assert!(!checked_stream_options(Some(&json!({"include_usage": true})), None).unwrap());
        assert!(!checked_stream_options(Some(&json!({"include_usage": true})), Some(false)).unwrap());
        // The flag with a stream ends it with the usage-only chunk.
        assert!(checked_stream_options(Some(&json!({"include_usage": true})), Some(true)).unwrap());
        // Other stream_options keys are ignored.
        assert!(checked_stream_options(
            Some(&json!({"include_usage": true, "other": [1, 2]})),
            Some(true)
        )
        .unwrap());
    }

    #[test]
    fn checked_return_progress_rejects_a_non_boolean_and_needs_a_stream() {
        assert!(!checked_return_progress(None, Some(true)).unwrap());
        assert!(!checked_return_progress(Some(&json!(null)), Some(true)).unwrap());
        // The 400 names the value Python-repr style, as `checked_return_progress` does.
        assert_eq!(
            checked_return_progress(Some(&json!(1)), Some(true)).unwrap_err(),
            "return_progress: expected a boolean, not 1"
        );
        assert_eq!(
            checked_return_progress(Some(&json!("yes")), None).unwrap_err(),
            "return_progress: expected a boolean, not 'yes'"
        );
        // The flag only counts with a stream to report on.
        assert!(!checked_return_progress(Some(&json!(true)), None).unwrap());
        assert!(!checked_return_progress(Some(&json!(true)), Some(false)).unwrap());
        assert!(checked_return_progress(Some(&json!(true)), Some(true)).unwrap());
        assert!(!checked_return_progress(Some(&json!(false)), Some(true)).unwrap());
    }

    #[test]
    fn the_usage_shapes_follow_the_flag() {
        // Mirrors test_openai_surface.py's stream_options tests at the chunk level: without the flag
        // the counts ride the finish chunk; with it the finish chunk carries `usage: null` and the
        // counts ride a chunk of their own with no choices.
        let usage = json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5});

        let finish = final_chunk_value("cid", 7, "basalt", "stop", usage.clone());
        assert_eq!(finish["usage"], usage);
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");

        let finish = final_chunk_value("cid", 7, "basalt", "stop", Value::Null);
        assert!(finish["usage"].is_null());
        assert_eq!(finish["choices"][0]["finish_reason"], "stop");

        let last = usage_chunk_value("cid", 7, "basalt", &usage);
        assert_eq!(last["choices"], json!([]));
        assert_eq!(last["usage"], usage);
        assert_eq!(last["object"], "chat.completion.chunk");
        assert_eq!(last["usage"]["total_tokens"], 5);
    }

    /// The thinking controls a request may carry, as `openai_to_messages` reads them.
    fn thinking_req<'a>(
        reasoning_budget: Option<&'a Value>,
        reasoning_effort: Option<&'a Value>,
        reasoning: Option<&'a Value>,
        enable_thinking: Option<&'a Value>,
        chat_template_kwargs: Option<&'a Value>,
    ) -> qwen4::ThinkingRequest<'a> {
        qwen4::ThinkingRequest {
            reasoning_budget,
            reasoning_effort,
            reasoning,
            enable_thinking,
            chat_template_kwargs,
        }
    }

    #[test]
    fn reasoning_effort_labels_resolve_to_the_qwen4_levels() {
        // The client spellings and the levels the Qwen4 encoder takes, end to end.
        let cases = [
            ("xhigh", ReasoningEffort::XHigh),
            ("max", ReasoningEffort::XHigh),
            ("maximum", ReasoningEffort::XHigh),
            ("high", ReasoningEffort::High),
            ("medium", ReasoningEffort::High), // medium runs as the model's own high
            ("low", ReasoningEffort::Low),
            ("minimal", ReasoningEffort::Off), // qwen4 has no minimal level: thinking off
            ("off", ReasoningEffort::Off),
            ("none", ReasoningEffort::Off),
            ("disabled", ReasoningEffort::Off),
            ("no_think", ReasoningEffort::Off),
        ];
        for (label, want) in cases {
            let value = json!(label);
            let kwargs = qwen4::thinking_kwargs(&thinking_req(None, Some(&value), None, None, None)).unwrap();
            assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), want, "{label}");
        }
        // An unknown spelling is a 400 naming the value Python-repr style.
        let turbo = json!("turbo");
        let kwargs = qwen4::thinking_kwargs(&thinking_req(None, Some(&turbo), None, None, None));
        assert_eq!(
            kwargs.unwrap_err(),
            "unknown reasoning effort 'turbo': use none, low, medium, high or max"
        );
    }

    #[test]
    fn reasoning_budget_and_off_switches_collapse_to_off_or_a_level() {
        // llama.cpp's reasoning_budget: 0 is off, -1 is the highest, N is a token budget.
        let zero = json!(0);
        let kwargs = qwen4::thinking_kwargs(&thinking_req(Some(&zero), None, None, None, None)).unwrap();
        assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::Off);
        let neg = json!(-1);
        let kwargs = qwen4::thinking_kwargs(&thinking_req(Some(&neg), None, None, None, None)).unwrap();
        assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::XHigh);
        let budget = json!(500);
        let kwargs = qwen4::thinking_kwargs(&thinking_req(Some(&budget), None, None, None, None)).unwrap();
        assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::Low);
        // A non-whole-number budget is a 400.
        let lots = json!("lots");
        let err = qwen4::thinking_kwargs(&thinking_req(Some(&lots), None, None, None, None)).unwrap_err();
        assert!(err.starts_with("reasoning_budget: expected a whole number"), "{err}");
        // The top-level and chat_template_kwargs switches turn thinking off.
        let off = json!(false);
        let kwargs = qwen4::thinking_kwargs(&thinking_req(None, None, None, Some(&off), None)).unwrap();
        assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::Off);
        let switch = json!({"enable_thinking": false});
        let kwargs = qwen4::thinking_kwargs(&thinking_req(None, None, None, None, Some(&switch))).unwrap();
        assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::Off);
    }

    #[test]
    fn model_selection_matches_by_name_or_defaults_to_the_first() {
        let models = vec![
            ModelInfo { name: "qwen4".into() },
            ModelInfo { name: "other".into() },
        ];
        assert_eq!(select_model_index(&models, Some("other")), Some(1));
        assert_eq!(select_model_index(&models, None), Some(0));
        assert_eq!(select_model_index(&models, Some("missing")), None);
        assert_eq!(select_model_index(&[], None), None);
    }

    #[test]
    fn split_thinking_separates_reasoning_from_content() {
        let (reasoning, content) = split_thinking("think this\n</think>\nthe answer", true);
        assert_eq!(reasoning, "think this\n");
        assert_eq!(content, "the answer"); // the newlines after the close are trimmed
    }

    #[test]
    fn split_thinking_without_a_close_tag_is_all_reasoning() {
        let (reasoning, content) = split_thinking("still thinking", true);
        assert_eq!(reasoning, "still thinking");
        assert_eq!(content, "");
    }

    #[test]
    fn split_thinking_with_thinking_off_is_all_content() {
        let (reasoning, content) = split_thinking("just the answer", false);
        assert_eq!(reasoning, "");
        assert_eq!(content, "just the answer");
    }

    #[test]
    fn splitter_emits_reasoning_then_content_across_one_delta() {
        let mut splitter = ThinkingSplitter::new(true);
        let (reasoning, content) = splitter.push("reasoning</think>answer");
        assert_eq!(reasoning, "reasoning");
        assert_eq!(content, "answer");
        assert_eq!(splitter.flush(), (String::new(), String::new()));
    }

    #[test]
    fn splitter_holds_a_close_tag_split_across_deltas() {
        let mut splitter = ThinkingSplitter::new(true);
        // "reasoning</th" holds its last 7 characters (a possible partial tag), so only "reason" is safe.
        let (reasoning, content) = splitter.push("reasoning</th");
        assert_eq!(reasoning, "reason");
        assert_eq!(content, "");
        // The next delta completes the tag; the held "ing" is reasoning and "answer" is content.
        let (reasoning, content) = splitter.push("ink>answer");
        assert_eq!(reasoning, "ing");
        assert_eq!(content, "answer");
    }

    #[test]
    fn splitter_trims_newlines_after_the_close_tag() {
        let mut splitter = ThinkingSplitter::new(true);
        let (reasoning, content) = splitter.push("r</think>\n\n");
        assert_eq!(reasoning, "r");
        assert_eq!(content, ""); // the newlines are not the answer's
        let (reasoning, content) = splitter.push("answer");
        assert_eq!(reasoning, "");
        assert_eq!(content, "answer");
    }

    #[test]
    fn splitter_with_thinking_off_passes_everything_through() {
        let mut splitter = ThinkingSplitter::new(false);
        let (reasoning, content) = splitter.push("the answer");
        assert_eq!(reasoning, "");
        assert_eq!(content, "the answer");
        assert_eq!(splitter.flush(), (String::new(), String::new()));
    }

    #[test]
    fn splitter_flushes_an_unfinished_close_tag_as_reasoning() {
        let mut splitter = ThinkingSplitter::new(true);
        let (first, _content) = splitter.push("thinking</th");
        assert_eq!(first, "think"); // the last 7 characters are held as a possible partial tag
        let (reasoning, content) = splitter.flush();
        assert_eq!(reasoning, "ing</th"); // the held partial tag is reasoning, not answer text
        assert_eq!(content, "");
    }

    #[test]
    fn floor_char_boundary_lands_on_a_character_start() {
        assert_eq!(floor_char_boundary("abc", 3), 3);
        // "中" is 3 bytes (E4 B8 AD); flooring mid-character steps back to its start.
        let text = "中";
        assert_eq!(floor_char_boundary(text, 2), 0);
        assert_eq!(floor_char_boundary(text, 3), 3);
    }

    #[test]
    fn completion_id_has_the_openai_shape() {
        let id = completion_id();
        assert!(id.starts_with("chatcmpl-"));
        assert_eq!(id.len(), "chatcmpl-".len() + COMPLETION_ID_HEX_LEN);
    }

    // ── M2: tool-call wiring ─────────────────────────────────────────────────────────────

    fn call(name: &str, arguments: Value, id: &str) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments: arguments.as_object().unwrap().clone(),
            id: id.to_string(),
        }
    }

    #[test]
    fn bare_tools_unwraps_openai_wrappers_and_passes_bare_through() {
        let nested = json!([
            {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}},
            {"name": "plain", "parameters": {}},
        ]);
        let bare = bare_tools(Some(&nested)).unwrap();
        assert_eq!(bare[0], json!({"name": "bash", "parameters": {"type": "object"}}));
        assert_eq!(bare[1], json!({"name": "plain", "parameters": {}}));
        // Absent, null and a falsy value are no tools, as `req.get("tools")` treats them.
        assert!(bare_tools(None).unwrap().is_empty());
        assert!(bare_tools(Some(&Value::Null)).unwrap().is_empty());
        assert!(bare_tools(Some(&json!([]))).unwrap().is_empty());
        assert!(bare_tools(Some(&json!(""))).unwrap().is_empty());
    }

    #[test]
    fn bare_tools_rejects_malformed_tool_lists() {
        // The shapes the Python suite rejects, each naming "tools" in the error.
        for tools in [
            json!("auto"),
            json!(["get_weather"]),
            json!([{"description": "no name"}]),
            json!({"name": "x"}),
            json!([{"type": "function", "function": "get_weather"}]),
            json!([{"type": "function", "function": {"name": ""}}]),
        ] {
            let err = bare_tools(Some(&tools)).unwrap_err();
            assert!(err.contains("tools"), "{err}");
        }
        // A double-encoded JSON string is decoded and accepted, as `_object_list` does.
        let encoded = json!(json!([{"name": "f", "parameters": {}}]).to_string());
        assert_eq!(bare_tools(Some(&encoded)).unwrap(), vec![json!({"name": "f", "parameters": {}})]);
    }

    #[test]
    fn bare_tools_validates_tool_schemas() {
        // A schema that is not an object names the tool and its index.
        for parameters in [json!("x"), json!(["a"]), json!(5)] {
            let err = bare_tools(Some(&json!(
                [{"type": "function", "function": {"name": "f", "parameters": parameters}}]
            )))
            .unwrap_err();
            assert!(err.contains("tools[0] (f)"), "{err}");
            assert!(err.contains("must be an object"), "{err}");
        }
        let err = bare_tools(Some(&json!([{"name": "f", "parameters": {"properties": ["a"]}}]))).unwrap_err();
        assert!(err.contains("tools[0] (f)"), "{err}");
        assert!(err.contains("\"parameters.properties\" must be an object"), "{err}");
        // Absent, null and empty schemas go on unchanged.
        let tools = json!([{"name": "f"}, {"name": "g", "parameters": null}]);
        assert_eq!(bare_tools(Some(&tools)).unwrap(), vec![json!({"name": "f"}), json!({"name": "g", "parameters": null})]);
    }

    #[test]
    fn bare_tools_renames_mcp_input_schema() {
        // An MCP tools/list entry carries "inputSchema"; it becomes "parameters" before validation, and
        // a non-object schema there is still a 400.
        let schema = json!({"type": "object", "properties": {"path": {"type": "string"}}});
        let tools = json!([{"name": "fs", "inputSchema": schema}]);
        let bare = bare_tools(Some(&tools)).unwrap();
        let mut expected = json!({"name": "fs"});
        expected.as_object_mut().unwrap().insert("parameters".to_string(), schema);
        assert_eq!(bare[0], expected);
        let err = bare_tools(Some(&json!([{"name": "fs", "inputSchema": "bad"}]))).unwrap_err();
        assert!(err.contains("tools[0] (fs)"), "{err}");
        // An entry carrying both keeps its "parameters".
        let both = json!([{"name": "f", "inputSchema": {"a": 1}, "parameters": {"b": 2}}]);
        assert_eq!(bare_tools(Some(&both)).unwrap(), vec![json!({"name": "f", "inputSchema": {"a": 1}, "parameters": {"b": 2}})]);
    }

    /// A two-call assistant turn followed by its results in reverse order — the shape
    /// `serve/tests/test_chat_tool_results.py` sends.
    fn reversed_results() -> Value {
        json!([
            {"role": "user", "content": "Read a.txt and b.txt."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_a", "type": "function",
                 "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}},
                {"id": "call_b", "type": "function",
                 "function": {"name": "read_file", "arguments": "{\"path\": \"b.txt\"}"}}]},
            {"role": "tool", "tool_call_id": "call_b", "content": "RESULT_FROM_B"},
            {"role": "tool", "tool_call_id": "call_a", "content": "RESULT_FROM_A"},
        ])
    }

    fn tool_contents(messages: &[Value]) -> Vec<String> {
        messages
            .iter()
            .filter(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
            .map(|m| m["content"].as_str().unwrap_or_default().to_string())
            .collect()
    }

    #[test]
    fn order_chat_tool_results_restores_the_call_order() {
        let ordered = order_chat_tool_results(reversed_results().as_array().unwrap());
        assert_eq!(tool_contents(&ordered), ["RESULT_FROM_A", "RESULT_FROM_B"]);
        // The rest of the conversation is untouched.
        assert_eq!(ordered[0], json!({"role": "user", "content": "Read a.txt and b.txt."}));
    }

    #[test]
    fn order_chat_tool_results_leaves_ambiguous_runs_as_received() {
        // An id no call offered: the id sets differ, so the run stays.
        let mut messages = reversed_results();
        messages[2]["tool_call_id"] = json!("call_unknown");
        let ordered = order_chat_tool_results(messages.as_array().unwrap());
        assert_eq!(tool_contents(&ordered), ["RESULT_FROM_B", "RESULT_FROM_A"]);

        // A duplicate id: the results are not duplicate-free, so the run stays.
        let mut messages = reversed_results();
        messages[2]["tool_call_id"] = json!("call_a");
        let ordered = order_chat_tool_results(messages.as_array().unwrap());
        assert_eq!(tool_contents(&ordered), ["RESULT_FROM_B", "RESULT_FROM_A"]);

        // A length mismatch: an extra result with no call stays the run untouched.
        let mut messages = reversed_results();
        messages
            .as_array_mut()
            .unwrap()
            .push(json!({"role": "tool", "tool_call_id": "call_c", "content": "RESULT_FROM_C"}));
        let ordered = order_chat_tool_results(messages.as_array().unwrap());
        assert_eq!(
            tool_contents(&ordered),
            ["RESULT_FROM_B", "RESULT_FROM_A", "RESULT_FROM_C"]
        );
    }

    #[test]
    fn order_chat_tool_results_scopes_each_run_to_its_own_assistant() {
        // A user message between the assistant and the run breaks the pairing: the run stays.
        let mut messages = reversed_results();
        messages
            .as_array_mut()
            .unwrap()
            .insert(2, json!({"role": "user", "content": "are you there?"}));
        let ordered = order_chat_tool_results(messages.as_array().unwrap());
        assert_eq!(tool_contents(&ordered), ["RESULT_FROM_B", "RESULT_FROM_A"]);

        // Two runs: each is restored against its own assistant turn.
        let mut twice = reversed_results();
        let second: Vec<Value> = reversed_results().as_array().unwrap()[1..].to_vec();
        twice.as_array_mut().unwrap().extend(second);
        let ordered = order_chat_tool_results(twice.as_array().unwrap());
        assert_eq!(
            tool_contents(&ordered),
            ["RESULT_FROM_A", "RESULT_FROM_B", "RESULT_FROM_A", "RESULT_FROM_B"]
        );
    }

    #[test]
    fn is_json_detects_complete_documents() {
        assert!(is_json("{\"a\": 1}"));
        assert!(is_json("[]"));
        assert!(!is_json("{\"a\":"));
        assert!(!is_json(""));
    }

    #[test]
    fn collect_reply_builds_reasoning_content_and_tool_calls() {
        let events = vec![
            OutEvent::reasoning("plan ".into()),
            OutEvent::reasoning("now".into()),
            OutEvent::content("hi ".into()),
            OutEvent::with_call(
                EventKind::ToolCall,
                String::new(),
                Some(call("bash", json!({"command": "ls"}), "call_0")),
            ),
        ];
        let parts = collect_reply(&events, "stop");
        assert_eq!(parts.reasoning, "plan now");
        assert_eq!(parts.content, "hi ");
        assert_eq!(parts.finish, "tool_calls");
        assert_eq!(parts.tool_calls, vec![json!({
            "id": "call_0",
            "type": "function",
            "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"},
        })]);
    }

    #[test]
    fn collect_reply_without_calls_keeps_the_engine_finish() {
        let events = vec![OutEvent::content("hello".into())];
        let parts = collect_reply(&events, "stop");
        assert_eq!(parts.finish, "stop");
        assert!(parts.tool_calls.is_empty());
        assert_eq!(parts.content, "hello");
    }

    #[test]
    fn forced_named_call_completes_from_the_continuation() {
        // Mirrors test_forced_without_thinking_ends_the_prompt with a named tool: the prompt ends with
        // the forced opening, and the model continues the call. The parser reads the opening as if the
        // model had written it, so the continuation parses as that one call.
        let tools = vec![json!({
            "name": "search",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        })];
        let mut parser = OutputParser::new(false, &tools, false);
        let mut events = parser.feed("<tool_call>\n<function=search>\n", false);
        events.extend(parser.feed("<parameter=q>\n2+2\n</parameter>\n</function>\n</tool_call>", false));
        events.extend(parser.finish(false));
        let parts = collect_reply(&events, "stop");
        assert_eq!(parts.finish, "tool_calls");
        assert_eq!(parts.tool_calls.len(), 1);
        let entry = &parts.tool_calls[0];
        assert_eq!(entry["function"]["name"], "search");
        assert_eq!(entry["function"]["arguments"], "{\"q\": \"2+2\"}");
        assert!(entry["id"].as_str().unwrap().starts_with("call_"));
    }

    #[test]
    fn forced_required_call_lets_the_model_choose_the_tool() {
        // Mirrors test_forced_without_thinking_ends_the_prompt with tool_choice=required and several
        // tools: the opening is just the call start, and the model picks the tool and completes it.
        let tools = vec![
            json!({"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}),
            json!({"name": "bash", "parameters": {"type": "object"}}),
        ];
        let mut parser = OutputParser::new(false, &tools, false);
        let mut events = parser.feed("<tool_call>\n", false);
        events.extend(
            parser.feed(
                "<function=search>\n<parameter=q>\nweather\n</parameter>\n</function>\n</tool_call>",
                false,
            ),
        );
        events.extend(parser.finish(false));
        let parts = collect_reply(&events, "stop");
        assert_eq!(parts.finish, "tool_calls");
        assert_eq!(parts.tool_calls.len(), 1);
        assert_eq!(parts.tool_calls[0]["function"]["name"], "search");
        assert_eq!(parts.tool_calls[0]["function"]["arguments"], "{\"q\": \"weather\"}");
    }

    #[test]
    fn collect_reply_with_a_call_but_a_capped_finish_is_not_tool_calls() {
        let events = vec![OutEvent::with_call(
            EventKind::ToolCall,
            String::new(),
            Some(call("bash", json!({"command": "ls"}), "call_0")),
        )];
        let parts = collect_reply(&events, "length");
        assert_eq!(parts.finish, "length");
        // The arguments are whole JSON, so the call survives the filter.
        assert_eq!(parts.tool_calls.len(), 1);
    }

    #[test]
    fn tool_streamer_emits_the_opening_then_argument_pieces() {
        let mut streamer = ToolStreamer::new();
        let c0 = call("lookup", json!({"q": "alpha"}), "call_0");

        let start = OutEvent::with_call(EventKind::ToolStart, String::new(), Some(c0.clone()));
        assert_eq!(
            streamer.on_event(&start),
            Some(StreamDelta::ToolCalls(json!([{
                "index": 0,
                "id": "call_0",
                "type": "function",
                "function": {"name": "lookup", "arguments": ""},
            }]))),
        );

        let args = OutEvent::with_call(EventKind::ToolArgs, "{\"q\":".into(), Some(c0.clone()));
        assert_eq!(
            streamer.on_event(&args),
            Some(StreamDelta::ToolCalls(json!([{"index": 0, "function": {"arguments": "{\"q\":"}}]))),
        );

        // The final tool_call only completes the streamed call: no chunk, and the finish becomes tool_calls.
        let done = OutEvent::with_call(EventKind::ToolCall, String::new(), Some(c0));
        assert_eq!(streamer.on_event(&done), None);
        assert_eq!(streamer.finish_reason("stop"), "tool_calls");
    }

    #[test]
    fn tool_streamer_a_cut_off_call_is_not_tool_calls() {
        let mut streamer = ToolStreamer::new();
        let c0 = call("lookup", json!({"q": "alpha"}), "call_0");
        let start = OutEvent::with_call(EventKind::ToolStart, String::new(), Some(c0));
        streamer.on_event(&start);
        // No final tool_call arrived: the call was cut off.
        assert_eq!(streamer.finish_reason("stop"), "stop");
    }

    #[test]
    fn tool_streamer_passes_reasoning_and_content_and_skips_empty_text() {
        let mut streamer = ToolStreamer::new();
        assert_eq!(
            streamer.on_event(&OutEvent::reasoning("th".into())),
            Some(StreamDelta::Reasoning("th".into()))
        );
        assert_eq!(
            streamer.on_event(&OutEvent::content("Hi".into())),
            Some(StreamDelta::Content("Hi".into()))
        );
        assert_eq!(streamer.on_event(&OutEvent::reasoning(String::new())), None);
        assert_eq!(streamer.finish_reason("stop"), "stop");
    }

    #[test]
    fn tool_streamer_indices_increase_across_whole_calls() {
        let mut streamer = ToolStreamer::new();
        let c0 = call("first", json!({"a": 1}), "call_0");
        let c1 = call("second", json!({"b": 2}), "call_1");
        // Whole calls (never streamed): each takes the next index.
        let whole0 = OutEvent::with_call(EventKind::ToolCall, String::new(), Some(c0));
        let whole1 = OutEvent::with_call(EventKind::ToolCall, String::new(), Some(c1));
        match streamer.on_event(&whole0) {
            Some(StreamDelta::ToolCalls(arr)) => assert_eq!(arr[0]["index"], 0),
            _ => panic!("expected a tool_calls delta"),
        }
        match streamer.on_event(&whole1) {
            Some(StreamDelta::ToolCalls(arr)) => assert_eq!(arr[0]["index"], 1),
            _ => panic!("expected a tool_calls delta"),
        }
    }

    // ---- stable_tool_order (serve/frontend.py): cross-request tool-order stability ----

    fn tool_named(name: &str) -> Value {
        json!({"name": name, "description": format!("does {name}")})
    }

    fn tool_names(tools: &[Value]) -> Vec<String> {
        tools.iter().map(tool_name).collect()
    }

    fn want(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    #[test]
    fn first_sight_is_as_sent_and_a_known_order_is_restored() {
        // Mirrors test_first_sight_is_as_sent and test_reordered_list_renders_identical_prompt.
        let mut cache = ToolOrderCache::new(TOOL_ORDERS_MAX);
        let names = want(&["read", "write", "edit", "bash", "grep"]);
        // First sight: the cache is empty, so the order sent is kept.
        let first: Vec<Value> = names.iter().map(|n| tool_named(n)).collect();
        assert_eq!(tool_names(&stable_tool_order(&mut cache, &first)), names);
        // A reversed list is put back into the order now remembered.
        let reversed: Vec<Value> = names.iter().rev().map(|n| tool_named(n)).collect();
        assert_eq!(tool_names(&stable_tool_order(&mut cache, &reversed)), names);
        // So is another permutation of the same set.
        let rotated: Vec<Value> = names[2..].iter().chain(names[..2].iter()).map(|n| tool_named(n)).collect();
        assert_eq!(tool_names(&stable_tool_order(&mut cache, &rotated)), names);
    }

    #[test]
    fn an_added_tool_follows_the_known_order() {
        // Mirrors test_added_tool_follows_the_known_order: the known tools keep their order and the
        // new one follows.
        let mut cache = ToolOrderCache::new(TOOL_ORDERS_MAX);
        let base: Vec<Value> = ["a", "b", "c"].iter().copied().map(tool_named).collect();
        stable_tool_order(&mut cache, &base);
        let mixed = vec![tool_named("c"), tool_named("a"), tool_named("d"), tool_named("b")];
        assert_eq!(tool_names(&stable_tool_order(&mut cache, &mixed)), want(&["a", "b", "c", "d"]));
    }

    #[test]
    fn a_removed_tool_keeps_the_order_of_the_rest() {
        // Mirrors test_removed_tool_keeps_the_order.
        let mut cache = ToolOrderCache::new(TOOL_ORDERS_MAX);
        let base: Vec<Value> = ["a", "b", "c", "d"].iter().copied().map(tool_named).collect();
        stable_tool_order(&mut cache, &base);
        let subset = vec![tool_named("d"), tool_named("a"), tool_named("c")];
        assert_eq!(tool_names(&stable_tool_order(&mut cache, &subset)), want(&["a", "c", "d"]));
    }

    #[test]
    fn unrelated_duplicate_and_single_lists_are_left_alone() {
        // Mirrors test_unrelated_set_and_odd_lists_are_left_alone.
        let mut cache = ToolOrderCache::new(TOOL_ORDERS_MAX);
        let base: Vec<Value> = ["a", "b", "c"].iter().copied().map(tool_named).collect();
        stable_tool_order(&mut cache, &base);
        // An unrelated set shares no names (fewer than half), so it is left as sent.
        let other = vec![tool_named("p3"), tool_named("p1"), tool_named("p2")];
        assert_eq!(tool_names(&stable_tool_order(&mut cache, &other)), want(&["p3", "p1", "p2"]));
        // Duplicate names are left as sent.
        let dup = vec![tool_named("d"), tool_named("d")];
        assert_eq!(tool_names(&stable_tool_order(&mut cache, &dup)), want(&["d", "d"]));
        // A single tool is left as sent.
        let one = vec![tool_named("solo")];
        assert_eq!(tool_names(&stable_tool_order(&mut cache, &one)), want(&["solo"]));
    }

    #[test]
    fn the_cache_evicts_the_least_recent_order_beyond_its_cap() {
        // A cache capped at two forgets the oldest order once a third arrives.
        let mut cache = ToolOrderCache::new(2);
        for group in [["a", "b"], ["c", "d"], ["e", "f"]] {
            let tools: Vec<Value> = group.iter().copied().map(tool_named).collect();
            stable_tool_order(&mut cache, &tools);
        }
        // Only the two most recent orders are remembered, so "a","b" is gone: a list of just a and b
        // is left as sent rather than restored to a forgotten order.
        let ab = vec![tool_named("b"), tool_named("a")];
        assert_eq!(tool_names(&stable_tool_order(&mut cache, &ab)), want(&["b", "a"]));
    }

    // -- the service-item emitter (the port of serve/api/openai.py) ----------

    fn done_facts(finish: &str) -> DoneFacts {
        DoneFacts {
            finish: finish.to_string(),
            completion_tokens: 7,
            reasoning_tokens: 3,
            reused: Some(2),
            prompt_tokens: 11,
            stop_sequence: None,
            timings: None,
            reasoning_wrap_up: None,
            tool_markup_retry: None,
            unread_tool_markup: None,
        }
    }

    #[test]
    fn the_emitter_folds_a_run_into_openai_chunks() {
        let mut emitter = Emitter::new("x", "m", false, false);
        let intro = emitter.start();
        let Wire::Data(chunk) = &intro else {
            panic!("the intro is a chunk")
        };
        assert_eq!(chunk["object"], json!("chat.completion.chunk"));
        assert_eq!(
            chunk["choices"][0]["delta"],
            json!({ "role": "assistant", "content": "" })
        );
        assert_eq!(chunk["choices"][0]["finish_reason"], Value::Null);

        let folded = emitter.feed(&ServiceItem::Event(OutEvent::content("hello".to_string())));
        assert_eq!(folded.len(), 1);
        let Wire::Data(chunk) = &folded[0] else {
            panic!("a content delta is a chunk")
        };
        assert_eq!(chunk["choices"][0]["delta"], json!({ "content": "hello" }));

        let folded = emitter.feed(&ServiceItem::Event(OutEvent::reasoning("hmm".to_string())));
        let Wire::Data(chunk) = &folded[0] else {
            panic!("a reasoning delta is a chunk")
        };
        assert_eq!(
            chunk["choices"][0]["delta"],
            json!({ "reasoning_content": "hmm" })
        );

        // The ping is the keep-alive beat: Python's handler writes the SSE comment when the
        // chunk generator goes quiet; the service's Ping is that quiet beat.
        assert_eq!(emitter.feed(&ServiceItem::Ping), vec![Wire::KeepAlive]);

        // The done line: the finish reason and the usage totals, the reasoning tokens included.
        let folded = emitter.feed(&ServiceItem::Done(done_facts("stop")));
        assert_eq!(folded.len(), 1);
        let Wire::Data(last) = &folded[0] else {
            panic!("the finish is a chunk")
        };
        assert_eq!(last["choices"][0]["finish_reason"], json!("stop"));
        assert_eq!(
            last["usage"],
            json!({
                "prompt_tokens": 11,
                "completion_tokens": 7,
                "total_tokens": 18,
                "prompt_tokens_details": { "cached_tokens": 2 },
                "completion_tokens_details": { "reasoning_tokens": 3 },
            })
        );
        assert!(last.get("timings").is_none());
    }

    /// The prompt-read figures a `return_progress` stream reports, as the engine states them: a
    /// prompt of `total` tokens, `cache` of them cached, `processed` read so far. The counter is
    /// the read's own progress, so a test can move the read forward and back.
    fn progress_source(
        processed: Arc<AtomicI64>,
    ) -> Box<dyn Fn() -> Option<PromptProgressView> + Send> {
        Box::new(move || {
            Some(PromptProgressView {
                total: 8,
                cache: 2,
                processed: processed.load(Ordering::SeqCst),
                time_ms: 12,
            })
        })
    }

    #[test]
    fn a_prompt_progress_stream_reports_the_read_until_the_answer_lands() {
        // Mirrors the `return_progress` behaviour of `openai_chunks` (serve/api/openai.py:80-117):
        // while the prompt is read every ping carries the read's figures, a read that has not
        // moved is not reported twice, and the first answer lands one final complete read of its
        // own ahead of its chunk.
        let processed = Arc::new(AtomicI64::new(4));
        let mut emitter = Emitter::new("x", "m", false, false);
        emitter.start();
        emitter.enable_progress(progress_source(Arc::clone(&processed)));

        // A ping while the prompt is read carries the figures, in place of a quiet keep-alive.
        let folded = emitter.feed(&ServiceItem::Ping);
        assert_eq!(folded.len(), 1);
        let Wire::Data(chunk) = &folded[0] else {
            panic!("a progress ping is a chunk")
        };
        // Python's `progress_chunk`: an empty assistant delta carrying `prompt_progress`.
        assert_eq!(
            chunk["choices"][0]["delta"],
            json!({ "role": "assistant", "content": null })
        );
        assert_eq!(
            chunk["prompt_progress"],
            json!({ "total": 8, "cache": 2, "processed": 4, "time_ms": 12 })
        );

        // The read has not moved: its figures are not sent twice (Python's `sent`), so the ping
        // is the quiet beat again.
        assert_eq!(emitter.feed(&ServiceItem::Ping), vec![Wire::KeepAlive]);

        // The read moves on, and the next ping reports it.
        processed.store(6, Ordering::SeqCst);
        let folded = emitter.feed(&ServiceItem::Ping);
        let Wire::Data(chunk) = &folded[0] else {
            panic!("a moved read is reported")
        };
        assert_eq!(chunk["prompt_progress"]["processed"], json!(6));

        // The first answer ends the read, so a final `prompt_progress` — the whole prompt
        // processed — goes out AHEAD of the answer's own chunk.
        let folded = emitter.feed(&ServiceItem::Event(OutEvent::content("hi".to_string())));
        assert_eq!(folded.len(), 2, "the final read rides ahead of the answer");
        let Wire::Data(final_read) = &folded[0] else {
            panic!("the final read is a chunk")
        };
        assert_eq!(
            final_read["prompt_progress"],
            json!({ "total": 8, "cache": 2, "processed": 8, "time_ms": 12 })
        );
        let Wire::Data(answer) = &folded[1] else {
            panic!("the answer is a chunk")
        };
        assert_eq!(answer["choices"][0]["delta"], json!({ "content": "hi" }));

        // The read is over: later pings are quiet beats, with no figures of their own.
        processed.store(8, Ordering::SeqCst);
        assert_eq!(emitter.feed(&ServiceItem::Ping), vec![Wire::KeepAlive]);
    }

    #[test]
    fn a_stream_that_did_not_ask_for_progress_never_reports_it() {
        // `return_progress` off: the ping is the quiet beat, and the answer is not preceded by a
        // read it never asked for (Python's `reading = progress`, serve/api/openai.py:100).
        let mut emitter = Emitter::new("x", "m", false, false);
        emitter.start();
        assert_eq!(emitter.feed(&ServiceItem::Ping), vec![Wire::KeepAlive]);
        let folded = emitter.feed(&ServiceItem::Event(OutEvent::content("hi".to_string())));
        assert_eq!(folded.len(), 1);
        let Wire::Data(chunk) = &folded[0] else {
            panic!("the answer is a chunk")
        };
        assert_eq!(chunk["choices"][0]["delta"], json!({ "content": "hi" }));
        assert!(chunk.get("prompt_progress").is_none());
    }

    #[test]
    fn include_usage_moves_the_counts_to_their_own_chunk() {
        let mut emitter = Emitter::new("x", "m", true, false);
        emitter.start();
        let folded = emitter.feed(&ServiceItem::Done(done_facts("length")));
        // The finish chunk carries no counts; the counts ride a chunk of their own.
        assert_eq!(folded.len(), 2);
        let Wire::Data(last) = &folded[0] else {
            panic!("the finish is a chunk")
        };
        assert_eq!(last["choices"][0]["finish_reason"], json!("length"));
        assert_eq!(last["usage"], Value::Null);
        let Wire::Data(usage) = &folded[1] else {
            panic!("the counts ride a chunk")
        };
        assert_eq!(usage["object"], json!("chat.completion.chunk"));
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["completion_tokens"], json!(7));
        assert_eq!(usage["usage"]["completion_tokens_details"]["reasoning_tokens"], json!(3));
    }

    #[test]
    fn streamed_tool_calls_finish_on_tool_calls() {
        let mut emitter = Emitter::new("x", "m", false, false);
        emitter.start();
        // A streamed tool call: its opening, then an argument piece, then the whole call.
        let opening = ToolCall {
            name: "get_weather".to_string(),
            arguments: Default::default(),
            id: "call_1".to_string(),
        };
        let folded = emitter.feed(&ServiceItem::Event(OutEvent::with_call(
            EventKind::ToolStart,
            String::new(),
            Some(opening),
        )));
        assert_eq!(folded.len(), 1);
        let Wire::Data(chunk) = &folded[0] else {
            panic!("a tool opening is a chunk")
        };
        assert_eq!(
            chunk["choices"][0]["delta"]["tool_calls"][0]["id"],
            json!("call_1")
        );
        assert_eq!(
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            json!("get_weather")
        );

        let piece = ToolCall {
            name: String::new(),
            arguments: Default::default(),
            id: "call_1".to_string(),
        };
        let folded = emitter.feed(&ServiceItem::Event(OutEvent::with_call(
            EventKind::ToolArgs,
            "{\"q\":".to_string(),
            Some(piece),
        )));
        let Wire::Data(chunk) = &folded[0] else {
            panic!("an argument piece is a chunk")
        };
        assert_eq!(
            chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
            json!("{\"q\":")
        );

        // The whole call does not stream again: the streamer already emitted its pieces.
        let whole = ToolCall {
            name: "get_weather".to_string(),
            arguments: serde_json::Map::from_iter([("q".to_string(), json!("Oslo"))]),
            id: "call_1".to_string(),
        };
        let folded = emitter.feed(&ServiceItem::Event(OutEvent::with_call(
            EventKind::ToolCall,
            String::new(),
            Some(whole),
        )));
        assert!(folded.is_empty());

        // The finish: the streamer emitted tool calls and the engine stopped, so the reply
        // finished on tool calls — ToolStreamer::finish_reason, as the old direct path did.
        let folded = emitter.feed(&ServiceItem::Done(done_facts("stop")));
        let Wire::Data(last) = &folded[0] else {
            panic!("the finish is a chunk")
        };
        assert_eq!(last["choices"][0]["finish_reason"], json!("tool_calls"));
    }

    #[test]
    fn collect_builds_the_non_streaming_reply() {
        let mut emitter = Emitter::new("x", "m", false, false);
        let mut wires = vec![emitter.start()];
        wires.extend(emitter.feed(&ServiceItem::Event(OutEvent::content("hel".to_string()))));
        wires.extend(emitter.feed(&ServiceItem::Event(OutEvent::content("lo".to_string()))));
        wires.extend(emitter.feed(&ServiceItem::Event(OutEvent::reasoning("th".to_string()))));
        // A keep-alive on the way: the collector drops it, as Python's openai_collect does.
        wires.push(Wire::KeepAlive);
        wires.extend(emitter.feed(&ServiceItem::Done(done_facts("stop"))));
        let out = collect_completion(&wires);
        assert_eq!(out["object"], json!("chat.completion"));
        assert_eq!(out["choices"][0]["message"]["content"], json!("hello"));
        assert_eq!(out["choices"][0]["message"]["reasoning_content"], json!("th"));
        assert_eq!(out["choices"][0]["finish_reason"], json!("stop"));
        assert_eq!(out["usage"]["completion_tokens"], json!(7));
        assert_eq!(out["usage"]["prompt_tokens"], json!(11));
        assert_eq!(out["usage"]["total_tokens"], json!(18));
    }

    #[test]
    fn collect_merges_tool_calls_and_drops_an_unfinished_one() {
        let piece = |delta: Value| {
            Wire::Data(json!({
                "id": "x",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{ "index": 0, "delta": delta, "finish_reason": null }],
            }))
        };
        let wires = vec![
            piece(json!({ "tool_calls": [{ "index": 0, "id": "c1", "type": "function",
                "function": { "name": "f", "arguments": "" } }] })),
            piece(json!({ "tool_calls": [{ "index": 0,
                "function": { "arguments": "{\"a\": 1}" } }] })),
            // A second call the output ends inside: its arguments never close.
            piece(json!({ "tool_calls": [{ "index": 1, "id": "c2", "type": "function",
                "function": { "name": "g", "arguments": "{\"b\":" } }] })),
            Wire::Data(json!({
                "id": "x",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "m",
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3 },
            })),
        ];
        let out = collect_completion(&wires);
        let calls = out["choices"][0]["message"]["tool_calls"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        // The whole call survives; the one the output ended inside is dropped.
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], json!("c1"));
        assert_eq!(calls[0]["function"]["name"], json!("f"));
        assert_eq!(calls[0]["function"]["arguments"], json!("{\"a\": 1}"));
        assert_eq!(out["usage"]["total_tokens"], json!(3));
    }

    // -- the wired route, end to end -----------------------------------------

    /// A scripted engine that replays one reply and records every prompt it is handed. Only
    /// `max_context` and `generate` are stated; every other fact
    /// [`crate::service_core::EngineFacts`] defaults. This is the double that lets the **route**
    /// be driven without spawning an engine — the reason no test of `chat_completions` existed
    /// until its engine facts moved off `AppState::engines` onto the granted replica.
    struct RouteReplayEngine {
        reply: Vec<u32>,
        prompts: Mutex<Vec<Vec<u32>>>,
        /// The start-up `INFO` facts the engine states, or `None` for an engine that states none.
        /// The route's logit-bias check reads these off the granted replica.
        info: Option<Map<String, Value>>,
    }

    impl crate::service_core::EngineFacts for RouteReplayEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn info(&self) -> Option<Map<String, Value>> {
            self.info.clone()
        }
        fn generate(
            &self,
            pass: &mut crate::service_core::EnginePass<'_>,
            emit: &mut dyn FnMut(crate::engine_solo::SoloYield) -> crate::engine_solo::SoloFlow,
        ) -> Result<(), crate::engine_solo::SoloFailure> {
            use crate::engine_solo::{SoloFlow, SoloYield};
            // Record the prompt, as `service_unit.rs`'s double does.
            let ids: Vec<u32> = match &mut pass.prompt {
                crate::service_core::PassPrompt::Ids(v) => v.to_vec(),
                crate::service_core::PassPrompt::Text(pt) => pt.ids(),
            };
            self.prompts.lock().unwrap().push(ids);
            for &token in self.reply.iter() {
                let yielded = SoloYield::Token(logprobs::PickToken {
                    id: token as i64,
                    lp: None,
                });
                if emit(yielded) == SoloFlow::Stop {
                    return Ok(());
                }
            }
            Ok(())
        }
    }

    /// The reply's tokens: the script's text plus the turn's end, as the service's doubles script
    /// them (`IM_END` is what ends a turn).
    fn scripted_reply(text: &str) -> Vec<u32> {
        let tok = crate::text::ByteTokenizer;
        let mut ids = tok.encode_simple(text, true);
        ids.extend_from_slice(&tok.encode_simple(qwen4::IM_END, true));
        ids
    }

    /// The route's state over one scripted model. The router serves a real
    /// [`crate::service_unit::ServiceUnit`] whose engine replays a reply; `engines` and
    /// `tokenizers` stay empty because the route reads its engine facts off the granted replica
    /// and its tokenizer lives in the service.
    fn routed_state(reply: Vec<u32>) -> Arc<AppState> {
        routed_state_stating(None, reply)
    }

    /// [`routed_state`] with an engine that states the given start-up `INFO` facts.
    fn routed_state_stating(
        info: Option<Map<String, Value>>,
        reply: Vec<u32>,
    ) -> Arc<AppState> {
        let engine = Arc::new(RouteReplayEngine {
            reply,
            prompts: Mutex::new(Vec::new()),
            info,
        });
        let template = crate::chat_template::ChatTemplate::new(include_str!(
            "../../serve/chat_template.jinja"
        ))
        .expect("the qwen template compiles");
        let core = crate::service_core::ServiceCore::new(
            engine,
            crate::text::ByteTokenizer,
            Box::new(crate::qwen::Qwen::new()),
            "m",
            None,
        )
        .with_template(template, false);
        let unit = Arc::new(crate::service_unit::ServiceUnit::new(core, None))
            as Arc<dyn RouterUnit>;
        let router = Router::new(vec![unit], crate::router::RouterConfig::default())
            .expect("a router over one service builds");
        Arc::new(AppState {
            logs: Arc::new(crate::logbuf::LogBuffer::new()),
            ui_state: std::sync::OnceLock::new(),
            models: vec![ModelInfo {
                name: "m".to_string(),
            }],
            engines: Arc::new(std::sync::Mutex::new(Vec::new())),
            tokenizers: Vec::new(),
            router,
            grammar: super::super::GrammarOptions::default(),
            api_key: String::new(),
            cors_origins: Vec::new(),
            host_names: Vec::new(),
            session_headers: Vec::new(),
            config_text: None,
            settings_view: None,
            health_loading_503: false,
        })
    }

    /// The route's answer as a JSON value, whatever its status.
    async fn answer_json(response: Response) -> (u16, Value) {
        let status = response.status().as_u16();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the body reads");
        let value: Value = serde_json::from_slice(&bytes).expect("the body is JSON");
        (status, value)
    }

    /// **The chat route answers a real completion.** Every test in this module until now drove a
    /// pure helper — a validator, a splitter, the emitter — so nothing proved the wired handler
    /// turns a request into an OpenAI completion at all. This drives `chat_completions` itself:
    /// the model resolves through the router, the turn is joined and granted, the prompt is
    /// prepared on the replica, the run replays a reply, and the answer is a 200 carrying the
    /// reply's text and its usage.
    #[tokio::test]
    async fn the_chat_route_answers_a_completion_end_to_end() {
        let state = routed_state(scripted_reply("hello from the engine"));
        let body = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
        });
        let (status, out) = answer_json(
            chat_completions(
                State(state.clone()),
                HeaderMap::new(),
                Bytes::from(body.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::OK.as_u16(),
            "a well-formed request over a live model is a 200; got {out}"
        );
        let choice = &out["choices"][0];
        assert_eq!(
            choice["message"]["content"],
            json!("hello from the engine"),
            "the reply's text reached the client; got {out}"
        );
        assert_eq!(choice["finish_reason"], json!("stop"));
        assert_eq!(out["model"], json!("m"));
        // The usage counts the prompt and the reply, as Python's `usage` does.
        assert!(
            out["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0,
            "the reply's tokens are counted; got {out}"
        );
        assert!(
            out["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0,
            "the prompt is counted; got {out}"
        );
        assert_eq!(
            out["usage"]["total_tokens"],
            json!(
                out["usage"]["prompt_tokens"].as_u64().unwrap_or(0)
                    + out["usage"]["completion_tokens"].as_u64().unwrap_or(0)
            )
        );
    }

    /// The same route over a **streaming** request: the reply goes out as `content` deltas and
    /// the stream ends with the done frame. The non-streaming test above cannot cover this — the
    /// two paths build their answer separately (`stream_chat` versus the collected emitter).
    #[tokio::test]
    async fn the_chat_route_streams_a_completion_end_to_end() {
        let state = routed_state(scripted_reply("streamed from the engine"));
        let body = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true,
        });
        let response = chat_completions(
            State(state.clone()),
            HeaderMap::new(),
            Bytes::from(body.to_string()),
        )
        .await;
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "a streaming request is a 200 SSE answer"
        );
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("the stream reads");
        let text = String::from_utf8_lossy(&bytes).into_owned();
        assert!(
            text.contains("data: [DONE]"),
            "the stream ends with its done frame; got {text:?}"
        );
        // The reply goes out one token per frame, so the text is only visible joined: every
        // `content` delta concatenated is the answer (the `reasoning_content` deltas before it are
        // the model's thinking, which Python's stream carries the same way).
        let mut answer = String::new();
        let mut saw_finish = false;
        for line in text.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                continue;
            }
            let frame: Value = serde_json::from_str(payload).expect("a frame is JSON");
            if let Some(content) = frame["choices"][0]["delta"]["content"].as_str() {
                answer.push_str(content);
            }
            if frame["choices"][0]["finish_reason"].is_string() {
                saw_finish = true;
            }
        }
        assert_eq!(
            answer, "streamed from the engine",
            "the content deltas join into the reply"
        );
        assert!(saw_finish, "a frame carries the finish reason");
    }

    /// **The logit-bias check reads the granted replica's engine.** Python is
    /// `checked(req, self.svc.engine)` — the replica the turn resolved to. This asks for a bias
    /// from an engine that states `context` (so the check runs) but no `logit_bias` vocab (so this
    /// build cannot apply it), which is the one refusal that can only happen when the replica's
    /// own facts are consulted: an engine stating nothing at all leaves the check unstarted, and
    /// the same request would be a 200. Reading the server's engine list instead — or nothing —
    /// turns this into a 200.
    #[tokio::test]
    async fn the_chat_route_checks_a_logit_bias_against_the_granted_replica() {
        let mut facts = Map::new();
        facts.insert("context".to_string(), json!("4096"));
        let state = routed_state_stating(Some(facts), scripted_reply("checked"));
        let body = json!({
            "model": "m",
            "messages": [{ "role": "user", "content": "hi" }],
            "logit_bias": { "7": -1.5 },
        });
        let (status, out) = answer_json(
            chat_completions(
                State(state),
                HeaderMap::new(),
                Bytes::from(body.to_string()),
            )
            .await,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST.as_u16(),
            "a bias this engine build cannot apply is refused; got {out}"
        );
        assert!(
            out["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("logit_bias"),
            "the refusal names the bias; got {out}"
        );
    }
}