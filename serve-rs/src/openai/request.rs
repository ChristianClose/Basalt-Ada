#[allow(unused_imports)]
use super::*;

pub(crate) const CTX_SLACK: u64 = 8;
/// How many hex characters of a UUIDv4 form the completion id (`chatcmpl-<24 hex>`), matching
/// `uuid.uuid4().hex[:24]` in `serve/api/openai.py`.
pub(super) const COMPLETION_ID_HEX_LEN: usize = 24;
/// The SSE sentinel that ends a stream.
pub(super) const STREAM_DONE: &str = "[DONE]";

// ---------------------------------------------------------------------------
// Request parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
pub(super) struct ChatMeta {
    #[serde(default)]
    pub(super) model: Option<String>,
    #[serde(default)]
    pub(super) stream: Option<bool>,
    #[serde(default)]
    pub(super) n: Option<i64>,
    #[serde(default)]
    pub(super) stream_options: Option<Value>,
    #[serde(default)]
    pub(super) return_progress: Option<Value>,
    #[serde(default)]
    pub(super) max_tokens: Option<i64>,
    #[serde(default)]
    pub(super) max_completion_tokens: Option<i64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) temperature: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) top_p: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) min_p: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) presence_penalty: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) frequency_penalty: Option<f64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) seed: Option<i64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) top_k: Option<i64>,
    #[serde(default)]
    #[allow(dead_code)]
    pub(super) repetition_penalty: Option<f64>,
    #[serde(default)]
    pub(super) tools: Option<Value>,
    #[serde(default)]
    pub(super) tool_choice: Option<Value>,
    #[serde(default)]
    pub(super) parallel_tool_calls: Option<Value>,
    #[serde(default)]
    pub(super) response_format: Option<Value>,
    #[serde(default)]
    pub(super) grammar: Option<Value>,
    #[serde(default)]
    pub(super) grammar_schema: Option<Value>,
    #[serde(default)]
    pub(super) stop: Option<Value>,
    #[serde(default)]
    pub(super) stop_sequences: Option<Value>,
    #[serde(default)]
    pub(super) logprobs: Option<Value>,
    #[serde(default)]
    pub(super) top_logprobs: Option<Value>,
    #[serde(default)]
    pub(super) logit_bias: Option<Value>,
}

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
pub(super) fn floor_char_boundary(text: &str, mut index: usize) -> usize {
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
    pub(super) thinking_enabled: bool,
    /// Text held back: a possible partial `` at the end, or newlines still being trimmed.
    pub(super) buffer: String,
    /// Whether the reply has passed `` (from here everything is content).
    pub(super) in_content: bool,
    /// Whether newlines are still being trimmed off the start of the content.
    pub(super) lead: bool,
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
    pub(super) fn trim_lead(&mut self, text: &str) -> String {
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
pub(super) fn validate_tool_schema(index: usize, name: &str, schema: Option<&Value>) -> Result<(), String> {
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
pub(super) fn py_type_name(value: &Value) -> &'static str {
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
