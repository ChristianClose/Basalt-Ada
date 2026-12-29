//! The OpenAI-compatible `/v1/chat/completions` endpoint.
//!
//! This is the Rust counterpart of `serve/handler_chat.py` + `serve/api/openai.py` + the reply parse of
//! `serve/output_parser.py`. The M2 milestone adds tool calls; grammar and logprobs remain. The path a
//! request takes:
//!
//! 1. parse and validate the request (`ChatRequest`, `checked_max_tokens`, `n == 1`);
//! 2. resolve the thinking controls and render the Qwen4 prompt (`qwen4::render_spans`);
//! 3. build the engine's GENT line (`engine::build_gent_payload`);
//! 4. drive the engine (`engine::Engine::generate`) and decode the tokens (`tokenizer`);
//! 5. parse the reply with the [`OutputParser`] into reasoning/content/tool-call events;
//! 6. answer with an OpenAI `chat.completion` (blocking) or a stream of `chat.completion.chunk`s (SSE).
//!
//! The thinking/content split mirrors the Python `OutputParser`: the prompt is pre-filled with the opening
//! `` so the model writes its reasoning first and closes it with ``; everything before that close is
//! `reasoning_content`, everything after is `content`, and the newlines immediately after the close are not
//! part of the answer.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::anthropic::ServiceItem;
use crate::engine::{build_gent_payload, finish_reason, DoneInfo, GenEvent, Sampling};
use crate::grammar;
use crate::handler_raw::resolve_model;
use crate::logit_bias;
use crate::logprobs;
use crate::output_parser::OutputParser;
use crate::qwen4::{self, Message, ReasoningEffort};
#[cfg(test)]
use crate::qwen4::THINK_CLOSE;
use crate::structured;
use crate::tokenizer::{Tokenizer, Utf8Tail};
use crate::tool_calls::{forced_call, Event as OutEvent, EventKind, ToolCall};
use crate::{AppState, ModelInfo};

/// The engine rejects `prompt + max_new + CTX_SLACK > context`; the slack leaves room for the engine's own
/// bookkeeping. Mirrors `CTX_SLACK` in `serve/prompt.py`.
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
/// `serve/api/openai.py`. The prompt-progress chunks themselves ride the service layer's progress
/// reporting (`svc.prompt_progress`), which the async engine path does not carry yet (p4-handler); until
/// then this validates the flag and the handler answers as if it were absent.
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
/// because the raw request already carries `tool_call_id`/`id`, which [`Message::from_value`] reads.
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
pub async fn chat_completions(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let request: ChatRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => return error_response(StatusCode::BAD_REQUEST, &format!("invalid request body: {error}")),
    };

    if let Err(message) = checked_n(request.n) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }

    // The stream_options / return_progress 400 group, mirroring handler_chat.py:41-43 — both are raised
    // before any engine call. `include_usage` decides the stream's usage shape (a chunk of its own
    // versus usage riding the finish chunk); `return_progress` is validated here and answered as
    // absent until the service layer's progress chunks land (p4-handler).
    let include_usage = match checked_stream_options(request.stream_options.as_ref(), request.stream) {
        Ok(include_usage) => include_usage,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    if let Err(message) = checked_return_progress(request.return_progress.as_ref(), request.stream) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }

    // The model resolves through the router exactly as handler.py:793-807's shared dispatch does. The
    // typed request's model is wrapped back into a Value so the resolution reads an absent model the way
    // Python's `req.get("model")` does (a non-string name serde has already refused above); an unknown
    // name is a 404 in the responses shape, and with one model loaded an unknown non-blank name is still
    // served by the only one (#456).
    let model_value = request
        .model
        .as_deref()
        .map(|name| Value::String(name.to_string()));
    let index = match resolve_model(&state, "/v1/chat/completions", model_value.as_ref()) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let model = &state.models[index];
    let engine = state.engines[index].clone();
    let tokenizer = Arc::clone(&state.tokenizers[index]);

    // Decode `messages` — a double-encoded JSON string is accepted, as in `_object_list` — then restore
    // out-of-order tool results to their assistant's call order, mirroring `openai_to_messages` in
    // `serve/frontend.py`, which reorders first and converts second.
    let raw_messages = match qwen4::object_list(request.messages.as_ref(), "messages") {
        Ok(messages) => messages,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    let ordered = order_chat_tool_results(&raw_messages);
    let mut messages = Vec::with_capacity(ordered.len());
    for value in &ordered {
        match Message::from_value(value) {
            Ok(message) => messages.push(message),
            Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
        }
    }
    if messages.is_empty() {
        return error_response(StatusCode::BAD_REQUEST, "messages: at least one message is required");
    }
    // System messages after the first are sent as the user's in their place — Qwen4's template takes
    // a system turn only first (mirroring `place_late_system` in `openai_to_messages`).
    let mut messages = qwen4::place_late_system(messages, qwen4::LATE_SYSTEM);

    // The request's tools as bare functions, with the request-side validation of `_tool_list`; then
    // resolve `tool_choice` into the tools to offer and the opening of the call the reply must make —
    // mirroring handler_chat.py. `"none"` offers no tools; an invalid choice or tool list is a 400
    // raised before any engine call.
    let bare = match bare_tools(request.tools.as_ref()) {
        Ok(bare) => bare,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // Keep the prompt prefix stable across requests that list the same tools in another order,
    // mirroring `stable_tool_order` in `openai_to_messages`.
    let bare = {
        let mut orders = TOOL_ORDERS.lock().unwrap_or_else(|e| e.into_inner());
        stable_tool_order(&mut orders, &bare)
    };
    let (forced_tools, force) =
        match forced_call(request.tool_choice.as_ref().unwrap_or(&Value::Null), Some(&bare), None) {
            Ok(result) => result,
            Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
        };

    // Resolve the thinking controls, mirroring the kwargs chain of `openai_to_messages` in
    // `serve/frontend.py` (reasoning_budget, the effort fields, the off switches and their
    // precedence) plus the Qwen4 encoder's own level mapping. The resolved effort is passed back to
    // the encoder, which resolves it to the same value, and this gives the reply split its
    // `thinking_enabled`.
    let thinking = qwen4::ThinkingRequest {
        reasoning_budget: request.reasoning_budget.as_ref(),
        reasoning_effort: request.reasoning_effort.as_ref(),
        reasoning: request.reasoning.as_ref(),
        enable_thinking: request.enable_thinking.as_ref(),
        chat_template_kwargs: request.chat_template_kwargs.as_ref(),
    };
    let kwargs = match qwen4::thinking_kwargs(&thinking) {
        Ok(kwargs) => kwargs,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    let effort = match qwen4::thinking_effort(&kwargs) {
        Ok(effort) => effort,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    let thinking_enabled = effort != ReasoningEffort::Off;

    // `preserve_reasoning: false` empties the thinking of the assistant turns before the last user
    // turn, as the encoder's `normalize_messages` does: a tool or system message does not begin a
    // new user task, and with no user turn all the reasoning is retained rather than guessing a
    // history boundary.
    if kwargs.preserve_reasoning == Some(false) {
        qwen4::drop_history_reasoning(&mut messages);
    }

    let (mut prompt, plain, cuts) =
        match qwen4::render_spans(&messages, forced_tools.as_deref(), true, None, Some(effort)) {
            Ok(rendered) => rendered,
            Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
        };

    // Without thinking the reply cannot open a thinking block, so the forced opening ends the prompt and
    // the parser reads it as if the model had written it. With thinking on, the multi-pass continuation
    // writes it where the thinking ended instead (p4); the choice is still validated above.
    let forced_now = force.is_some() && !thinking_enabled;
    if forced_now {
        if let Some(opening) = force.as_deref() {
            prompt.push_str(opening);
        }
    }

    let requested = match checked_max_tokens(request.max_completion_tokens, request.max_tokens) {
        Ok(value) => value,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    let max_new = if requested > 0 {
        requested as u32
    } else {
        engine.max_context().saturating_sub(CTX_SLACK) as u32
    };
    // When the client left the cap to the server, the text may clip to the room that remains.
    let clip = requested == 0;

    // The response format and the grammar, mirroring handler_chat.py: `check_format` validates the
    // format's shape (line 36, before the engine loads), `require_grammar` refuses a JSON format the
    // server would not enforce rather than silently serving it as free text, then the request's
    // grammar is resolved — its own `grammar` / `grammar_schema` when it has one, else the grammar
    // its tools and response format ask for (`grammar_for`, line 45). Every one of these is a 400
    // raised before any engine call.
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
    // Python's `req.get("parallel_tool_calls") is not False`: only the literal false turns
    // parallelism off, and the spec then says `"parallel": false`.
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
    // `grammar_engine` false path serves the request as free text rather than refusing it. The
    // engine-flag probe that decides this lands with the start-up work (p6); the server always
    // starts its engine with `--grammar on` today, so this holds.
    let grammar = if state.grammar.engine { grammar } else { None };

    // The request's logprobs ask: the alternatives count the engine sends a `P` line for, or none.
    // `checked_logprobs` in handler_chat.py runs at line 51, before the engine loads and before the
    // logit-bias check (line 54).
    let logprobs = match logprobs::checked(request.logprobs.as_ref(), request.top_logprobs.as_ref()) {
        Ok(count) => count,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };

    // The request's logit bias, refused when this engine cannot apply it — `checked_bias` in
    // handler_chat.py runs after the engine loads (line 54), because the engine reports its
    // vocabulary size and its slot-bias support in its INFO facts.
    let info = engine.info();
    let bias = match logit_bias::checked(
        request.logit_bias.as_ref(),
        Some(&info),
        engine.batch(),
    ) {
        Ok(bias) => bias,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };

    let sampling = Sampling {
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        min_p: request.min_p,
        repetition_penalty: request.repetition_penalty,
        frequency_penalty: request.frequency_penalty,
        presence_penalty: request.presence_penalty,
        seed: request.seed,
        // The grammar the request resolved to, and the logit bias its engine checked: both go into
        // the GENT header as `gram=` / `gp=` / `logit_bias=` keys.
        grammar,
        // `gprompt` — the prompt's token count before a forced opening — needs the tokenizer's encode
        // side, which is not ported yet (p3); the forced-opening + grammar case runs without it.
        gprompt: None,
        logit_bias: Some(bias),
        logprobs,
        ..Default::default()
    };

    let payload = match build_gent_payload(max_new, &sampling, &prompt, &plain, &cuts, clip) {
        Ok(payload) => payload,
        // The GENT header keys must stay on one line; a line break or a NUL would have cut the
        // header short. Python raises the ValueError here.
        Err(message) => return error_response(StatusCode::BAD_GATEWAY, &message),
    };
    let mut events = engine.generate(&payload);

    let completion_id = completion_id();
    let created = unix_now();
    let model_name = model.name.clone();
    let parser_tools = forced_tools.unwrap_or_default();
    let parser_force = if forced_now { force } else { None };

    if request.stream.unwrap_or(false) {
        stream_response(
            events,
            tokenizer,
            thinking_enabled,
            parser_tools,
            parser_force,
            completion_id,
            created,
            model_name,
            include_usage,
        )
    } else {
        let (token_ids, done, error) = collect(&mut events).await;
        match error {
            Some(message) => error_response(StatusCode::BAD_GATEWAY, &message),
            None => blocking_response(
                &tokenizer,
                &token_ids,
                &done.unwrap_or_default(),
                thinking_enabled,
                &parser_tools,
                parser_force.as_deref(),
                completion_id,
                created,
                model_name,
            ),
        }
    }
}

/// Drive the engine to completion, returning the generated token ids, its DONE figures, or the error that
/// ended it.
async fn collect(
    events: &mut mpsc::UnboundedReceiver<GenEvent>,
) -> (Vec<u32>, Option<DoneInfo>, Option<String>) {
    let mut token_ids = Vec::new();
    while let Some(event) = events.recv().await {
        match event {
            GenEvent::Token(id) => token_ids.push(id),
            GenEvent::Done(done) => return (token_ids, Some(done), None),
            GenEvent::Err(message) => return (token_ids, None, Some(message)),
        }
    }
    (
        token_ids,
        None,
        Some("the engine closed the reply without finishing it".to_string()),
    )
}

/// Assemble the non-streaming OpenAI `chat.completion`.
fn blocking_response(
    tokenizer: &Tokenizer,
    token_ids: &[u32],
    done: &DoneInfo,
    thinking_enabled: bool,
    tools: &[Value],
    force: Option<&str>,
    completion_id: String,
    created: i64,
    model: String,
) -> Response {
    let text = tokenizer.decode(token_ids);
    let capped = done.finish == "length";
    let mut parser = OutputParser::new(thinking_enabled, tools, false);
    let mut events = Vec::new();
    // The forced call's opening ends the prompt; the parser reads it as if the model had written it,
    // so the reply's continuation parses as that one call.
    if let Some(opening) = force {
        events.extend(parser.feed(opening, false));
    }
    events.extend(parser.feed(&text, false));
    events.extend(parser.finish(capped));
    let parts = collect_reply(&events, &done.finish);

    let mut message = json!({
        "role": "assistant",
        "content": if parts.content.is_empty() { Value::Null } else { Value::String(parts.content) },
    });
    if !parts.reasoning.is_empty() {
        message["reasoning_content"] = Value::String(parts.reasoning);
    }
    if !parts.tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(parts.tool_calls);
    }

    let completion_tokens = if done.generated > 0 {
        done.generated
    } else {
        token_ids.len() as u32
    };
    let usage = json!({
        "prompt_tokens": done.prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": done.prompt_tokens.saturating_add(completion_tokens),
    });

    Json(json!({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": parts.finish,
        }],
        "usage": usage,
    }))
    .into_response()
}

/// Build the streaming SSE response: forward reasoning/content/tool-call deltas as they decode, then a
/// final chunk carrying the finish reason and usage, then `[DONE]`.
fn stream_response(
    mut events: mpsc::UnboundedReceiver<GenEvent>,
    tokenizer: Arc<Tokenizer>,
    thinking_enabled: bool,
    tools: Vec<Value>,
    force: Option<String>,
    completion_id: String,
    created: i64,
    model: String,
    include_usage: bool,
) -> Response {
    let (sender, receiver) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        // OpenAI's first chunk introduces the assistant turn.
        let _ = sender.send(Ok(stream_chunk(
            &completion_id,
            created,
            &model,
            json!({ "role": "assistant", "content": "" }),
        )));

        let mut tail = Utf8Tail::new();
        let mut parser = OutputParser::new(thinking_enabled, &tools, true);
        let mut streamer = ToolStreamer::new();
        // The forced call's opening ends the prompt; the parser reads it as if the model had written it,
        // so the reply's continuation parses as that one call.
        if let Some(opening) = force.as_ref() {
            let parsed = parser.feed(opening, false);
            emit_parser_events(&sender, &mut streamer, &completion_id, created, &model, &parsed);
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
                    let parsed = parser.feed(&text, false);
                    emit_parser_events(&sender, &mut streamer, &completion_id, created, &model, &parsed);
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

        // Decode any held-back partial multi-byte character, then flush the parser.
        let trailing = tail.flush();
        if !trailing.is_empty() {
            let parsed = parser.feed(&trailing, false);
            emit_parser_events(&sender, &mut streamer, &completion_id, created, &model, &parsed);
        }
        let capped = done.as_ref().map(|info| info.finish == "length").unwrap_or(false);
        let parsed = parser.finish(capped);
        emit_parser_events(&sender, &mut streamer, &completion_id, created, &model, &parsed);

        if let Some(info) = done {
            // Python's usage also carries `prompt_tokens_details.cached_tokens` (from the done's `reused`)
            // and `completion_tokens_details.reasoning_tokens`; the async engine's DONE parse keeps only
            // the headline figures (the trailing fields are monitoring-only in `engine.rs`), so the
            // details ride with the extended DONE parse / service layer (p4-handler).
            let usage = json!({
                "prompt_tokens": info.prompt_tokens,
                "completion_tokens": info.generated,
                "total_tokens": info.prompt_tokens.saturating_add(info.generated),
            });
            let finish = streamer.finish_reason(&info.finish);
            if include_usage {
                // OpenAI's shape with `stream_options.include_usage`: the finish chunk carries the
                // reason with `usage: null`, and the counts ride a chunk of their own with no
                // choices (mirrors `openai_chunks` in `serve/api/openai.py`).
                let _ = sender.send(Ok(final_chunk(
                    &completion_id,
                    created,
                    &model,
                    &finish,
                    Value::Null,
                )));
                let _ = sender.send(Ok(usage_chunk(&completion_id, created, &model, &usage)));
            } else {
                let _ = sender.send(Ok(final_chunk(
                    &completion_id,
                    created,
                    &model,
                    &finish,
                    usage,
                )));
            }
        } else {
            let message = error.unwrap_or_else(|| "the engine closed the stream".to_string());
            let _ = sender.send(Ok(Event::default().data(
                json!({ "error": { "message": message, "type": "server_error" } }).to_string(),
            )));
        }
        let _ = sender.send(Ok(Event::default().data(STREAM_DONE)));
    });

    Sse::new(UnboundedReceiverStream::new(receiver)).into_response()
}

/// Send the parser's events through the streamer as chunk deltas.
fn emit_parser_events(
    sender: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    streamer: &mut ToolStreamer,
    completion_id: &str,
    created: i64,
    model: &str,
    events: &[OutEvent],
) {
    for event in events {
        match streamer.on_event(event) {
            Some(StreamDelta::Reasoning(text)) => {
                send_delta(sender, completion_id, created, model, "reasoning_content", &text);
            }
            Some(StreamDelta::Content(text)) => {
                send_delta(sender, completion_id, created, model, "content", &text);
            }
            Some(StreamDelta::ToolCalls(calls)) => {
                let _ =
                    sender.send(Ok(stream_chunk(completion_id, created, model, json!({ "tool_calls": calls }))));
            }
            None => {}
        }
    }
}

/// Send one delta chunk (reasoning_content or content) when the text is non-empty.
fn send_delta(
    sender: &mpsc::UnboundedSender<Result<Event, Infallible>>,
    completion_id: &str,
    created: i64,
    model: &str,
    field: &str,
    text: &str,
) {
    if text.is_empty() {
        return;
    }
    let _ = sender.send(Ok(stream_chunk(
        completion_id,
        created,
        model,
        json!({ field: text }),
    )));
}

/// One `chat.completion.chunk` SSE event carrying a delta. The finish reason rides the final chunk, built
/// by [`final_chunk`], so this never carries one.
fn stream_chunk(id: &str, created: i64, model: &str, delta: Value) -> Event {
    let chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": Value::Null,
        }],
    });
    Event::default().data(chunk.to_string())
}

/// The final SSE chunk: an empty delta, the finish reason, and the `usage` key — the counts, or
/// `Value::Null` when `stream_options.include_usage` moved them to [`usage_chunk`]. Python's
/// `openai_chunks` sets `last["usage"]` in both modes, so the key is always present.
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

fn final_chunk(id: &str, created: i64, model: &str, finish: &str, usage: Value) -> Event {
    Event::default().data(final_chunk_value(id, created, model, finish, usage).to_string())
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

fn usage_chunk(id: &str, created: i64, model: &str, usage: &Value) -> Event {
    Event::default().data(usage_chunk_value(id, created, model, usage).to_string())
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
#[allow(dead_code)] // staged: the chat rewire wires the handler to these in the next commit.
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
#[allow(dead_code)] // staged: the chat rewire wires the handler to this in the next commit.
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
}

#[allow(dead_code)] // staged: the chat rewire wires the handler to this in the next commit.
impl Emitter {
    /// The emitter of one reply: `model` the served name, `include_usage` the request's
    /// `stream_options.include_usage`, `want_logprobs` the request's checked logprobs ask.
    pub fn new(model: &str, include_usage: bool, want_logprobs: bool) -> Self {
        Self {
            id: completion_id(),
            created: unix_now(),
            model: model.to_string(),
            include_usage,
            want_logprobs,
            streamer: ToolStreamer::new(),
            lps: Vec::new(),
            lps_reasoning: Vec::new(),
            lps_tools: BTreeMap::new(),
        }
    }

    /// The chunk that introduces the assistant turn. Python's `openai_chunks` yields it before
    /// the run's first item, so the handler sends it before it starts the run.
    pub fn start(&mut self) -> Wire {
        Wire::Data(self.chunk(json!({ "role": "assistant", "content": "" }), None, false))
    }

    /// Fold one service item into the wire outputs — the body of Python's `openai_chunks` loop.
    pub fn feed(&mut self, item: &ServiceItem) -> Vec<Wire> {
        match item {
            ServiceItem::Event(event) => match self.streamer.on_event(event) {
                Some(StreamDelta::Reasoning(text)) => {
                    vec![Wire::Data(self.chunk(json!({ "reasoning_content": text }), None, false))]
                }
                Some(StreamDelta::Content(text)) => {
                    vec![Wire::Data(self.chunk(json!({ "content": text }), None, false))]
                }
                Some(StreamDelta::ToolCalls(calls)) => {
                    vec![Wire::Data(self.chunk(json!({ "tool_calls": calls }), None, false))]
                }
                None => Vec::new(),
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
                Vec::new()
            }
            ServiceItem::Ping => vec![Wire::KeepAlive],
            ServiceItem::Done(facts) => {
                let mut out = Vec::new();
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
                let mut last = self.chunk(json!({}), Some(finish.as_str()), false);
                last["usage"] = if self.include_usage { Value::Null } else { usage.clone() };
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
                out
            }
        }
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
#[allow(dead_code)] // staged: the chat rewire wires the handler to this in the next commit.
pub fn collect_completion(wires: &[Wire]) -> Value {
    let mut content = String::new();
    let mut reasoning = String::new();
    // Each tool call's index: its id, the name pieces, the argument pieces, merged as they arrive.
    let mut by_index: BTreeMap<usize, (Option<String>, Vec<String>, Vec<String>)> = BTreeMap::new();
    let mut last: Option<&Value> = None;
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
    let finish = last
        .and_then(|chunk| chunk.pointer("/choices/0/finish_reason"))
        .and_then(Value::as_str)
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
    // The done line's facts: only the tests name the type (the emitter matches the item).
    use crate::anthropic::DoneFacts;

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
            ModelInfo { name: "qwen4".into(), max_context: 1 },
            ModelInfo { name: "other".into(), max_context: 2 },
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
        let mut emitter = Emitter::new("m", false, false);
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

    #[test]
    fn include_usage_moves_the_counts_to_their_own_chunk() {
        let mut emitter = Emitter::new("m", true, false);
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
        let mut emitter = Emitter::new("m", false, false);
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
        let mut emitter = Emitter::new("m", false, false);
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
}