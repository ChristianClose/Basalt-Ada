//! The server's API as one OpenAPI 3.1 document, and the /docs and /redoc pages that render it.
//!
//! Mirrors `serve/api/openapi.py`. The document is written to the routes the server answers;
//! `serve/tests/test_openapi.py` holds the set of paths and operations it must cover, so a route
//! added without a word here fails the drift check (mirrored below against
//! [`crate::handler_routes::POST_ONLY_PATHS`]). A request's schema says what a client may send; the
//! fields Basalt adds beyond OpenAI's own are described in each request's text and kept by
//! `additionalProperties`, where the model takes them. The pages load Swagger UI and ReDoc from a
//! CDN and ask them for `openapi.json` by a relative URL, so a server behind a proxy prefix serves
//! all three; the spec itself is answered by this process.
//!
//! Everything here is pure: `spec` builds the document as a JSON value, `docs_page` the HTML. The
//! `/openapi.json`, `/docs` and `/redoc` routes in `main.rs` serve them; the engine's build version
//! `spec`'s `version` argument carries lands with the Router.

use serde_json::{json, Value};

/// The OpenAPI version this document is written in.
pub const OPENAPI: &str = "3.1.0";

/// Why the server closed the thinking itself; absent when it ended on its own.
fn wrap_up() -> Value {
    json!({
        "type": "string",
        "enum": ["budget", "loop"],
        "description": "why the server closed the thinking: the token budget, or a repeated token or code block"
    })
}

/// A `$ref` to a component schema.
fn schema_ref(name: &str) -> Value {
    json!({ "$ref": format!("#/components/schemas/{name}") })
}

/// The error response a route documents: the refusal, in the format of the route.
fn err() -> Value {
    json!({
        "description": "the refusal, in the format of the route",
        "content": {"application/json": {"schema": schema_ref("Error")}}
    })
}

/// The component schemas: what a client may send and what the server answers.
fn schemas() -> Value {
    let text_part = json!({
        "type": "object",
        "properties": {"type": {"type": "string"}, "text": {"type": "string"}},
        "required": ["type"]
    });
    let image_part = json!({
        "type": "object",
        "properties": {
            "type": {"type": "string"},
            "image_url": {"oneOf": [
                {"type": "string"},
                {"type": "object", "properties": {"url": {"type": "string"}, "detail": {"type": "string"}}}
            ]}
        },
        "required": ["type", "image_url"]
    });
    json!({
        "Error": {"type": "object", "properties": {"error": {"type": "object", "properties": {
            "message": {"type": "string"}, "type": {"type": "string"}, "param": {"type": "string"},
            "code": {"type": "string"}}}}},
        "Usage": {"type": "object", "properties": {
            "prompt_tokens": {"type": "integer"}, "completion_tokens": {"type": "integer"},
            "total_tokens": {"type": "integer"},
            "prompt_tokens_details": {"type": "object", "properties": {"cached_tokens": {"type": "integer"}}},
            // /v1/responses reports the same counts under its own names
            "completion_tokens_details": {"type": "object", "properties": {
                "reasoning_tokens": {"type": "integer"}, "reasoning_wrap_up": wrap_up()}},
            "output_tokens_details": {"type": "object", "properties": {
                "reasoning_tokens": {"type": "integer"}, "reasoning_wrap_up": wrap_up()}}}},
        "TextPart": text_part.clone(),
        "ImagePart": image_part.clone(),
        // anyOf, not oneOf: a text part matches the text variant and the permissive object alike, and
        // oneOf would refuse it for matching twice
        "ContentPart": {"anyOf": [text_part, image_part, {"type": "object", "properties": {
            "type": {"type": "string"},
            "video_url": {"oneOf": [{"type": "string"},
                                    {"type": "object", "properties": {"url": {"type": "string"}}}]},
            "file_data": {"type": "string"}, "file_url": {"type": "string"}}}]},
        "ChatMessage": {"type": "object", "properties": {
            "role": {"type": "string", "enum": ["system", "developer", "user", "assistant", "tool"]},
            "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": schema_ref("ContentPart")},
                                  {"type": "null"}]},
            "name": {"type": "string"}, "tool_call_id": {"type": "string"},
            "tool_calls": {"type": "array", "items": {"type": "object"}},
            "reasoning_content": {"type": "string"}}, "required": ["role"]},
        "Tool": {"type": "object", "properties": {
            "type": {"type": "string", "enum": ["function", "custom"]},
            "name": {"type": "string"}, "description": {"type": "string"},
            "parameters": {"type": "object"}, "strict": {"type": "boolean"},
            "format": {"type": "object"}}, "required": ["type", "name"]},
        // Chat Completions names a function tool's shape inside "function"; Responses and the custom
        // tools name it on the tool itself
        "ChatTool": {"anyOf": [
            {"type": "object", "properties": {
                "type": {"const": "function"},
                "function": {"type": "object", "properties": {
                    "name": {"type": "string"}, "description": {"type": "string"},
                    "parameters": {"type": "object"}, "strict": {"type": "boolean"}},
                    "required": ["name"]}},
                "required": ["type", "function"]},
            {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["function", "custom"]},
                "name": {"type": "string"}, "description": {"type": "string"},
                "parameters": {"type": "object"}, "strict": {"type": "boolean"},
                "format": {"type": "object"}},
                "required": ["name"]}],
            "additionalProperties": true},
        "CompletionRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "prompt": {"oneOf": [{"type": "string"},
                                 {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 1}],
                       "description": "the raw prompt the model continues: a string, or a list of exactly one"},
            "suffix": {"type": "string", "description": "the text the model reads after the prompt"},
            "echo": {"type": "boolean"},
            "stream": {"type": "boolean"},
            "stream_options": {"type": "object"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number"}, "penalty_last_n": {"type": "integer"},
            "logprobs": {"type": "boolean"}, "top_logprobs": {"type": "integer", "maximum": 20},
            "grammar": {"type": "string"}, "grammar_schema": {"type": "object"}},
            "required": ["prompt"], "additionalProperties": true},
        "ChatRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "the loaded model's alias; one model loaded: any name"},
            "messages": {"type": "array", "items": schema_ref("ChatMessage")},
            "stream": {"type": "boolean", "description": "the reply as server-sent events: one `chat.completion.chunk` per step, a final `usage` chunk under `stream_options`"},
            "stream_options": {"type": "object", "properties": {"include_usage": {"type": "boolean"}}},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "min_p": {"type": "number"}, "seed": {"type": "integer"},
            "max_tokens": {"type": "integer"}, "max_completion_tokens": {"type": "integer"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
            "presence_penalty": {"type": "number"}, "frequency_penalty": {"type": "number"},
            "repetition_penalty": {"type": "number", "description": "Basalt's own: the multiplier on the last `penalty_last_n` tokens' picks"},
            "penalty_last_n": {"type": "integer", "description": "Basalt's own: the window `repetition_penalty` reads"},
            "logprobs": {"type": "boolean"}, "top_logprobs": {"type": "integer", "maximum": 20},
            "tools": {"type": "array", "items": schema_ref("ChatTool")},
            "tool_choice": {"description": "\"auto\", \"none\", \"required\", one tool, or `{\"type\": \"allowed_tools\", \"mode\": ..., \"tools\": [...]}`"},
            "parallel_tool_calls": {"type": "boolean"},
            "response_format": {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["text", "json_object", "json_schema"]},
                "json_schema": {"type": "object"}},
                "description": "`json_object` and `json_schema` are held to their schema by the engine's grammar"},
            "reasoning_effort": {"type": "string", "description": "the model's effort tiers, highest first in `/v1/models`' `reasoning.supported_efforts`; `none` or `minimal` leaves thinking off"},
            "reasoning_budget_tokens": {"type": "integer", "description": "Thinking token limit. Omit to use the server settings. An explicit value of zero or less removes the thinking limit and opts out of the answer reserve."},
            "thinking": {"type": "boolean", "description": "Basalt's own: the thinking switch a request names"},
            "thinking_temperature": {"type": "number", "description": "Basalt's own: the thinking block's sampling"},
            "session_id": {"type": "string", "description": "Basalt's own: the conversation the request continues"},
            "enable_thinking": {"type": "boolean", "description": "llama.cpp's name for `thinking`"}},
            "required": ["messages"], "additionalProperties": true},
        "ChatCompletion": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"type": "string"}, "created": {"type": "integer"},
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object", "properties": {
                "index": {"type": "integer"},
                "message": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "usage": schema_ref("Usage")}},
        "ChatChunk": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"type": "string"}, "created": {"type": "integer"},
            "model": {"type": "string"},
            "choices": {"type": "array", "items": {"type": "object", "properties": {
                "index": {"type": "integer"},
                "delta": {"type": "object", "properties": {
                    "role": {"type": "string"}, "content": {"type": ["string", "null"]},
                    "tool_calls": {"type": "array"}, "reasoning_content": {"type": ["string", "null"]}}},
                "finish_reason": {"type": ["string", "null"]}}}},
            "usage": schema_ref("Usage")}},
        "ResponsesInputItem": {"oneOf": [
            {"type": "object", "properties": {"type": {"const": "message"}, "role": {"type": "string"},
                                              "content": {"oneOf": [{"type": "string"},
                                                                    {"type": "array", "items": schema_ref("ContentPart")}]}}},
            {"type": "object", "properties": {"type": {"const": "reasoning"}, "summary": {"type": "array"},
                                              "content": {"type": "array"}}},
            {"type": "object", "properties": {"type": {"const": "function_call"}, "call_id": {"type": "string"},
                                              "name": {"type": "string"}, "arguments": {"type": "string"}}},
            {"type": "object", "properties": {"type": {"const": "function_call_output"}, "call_id": {"type": "string"},
                                              "output": {}}}]},
        "ResponsesRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "input": {"oneOf": [{"type": "string"}, {"type": "array", "items": schema_ref("ResponsesInputItem")}]},
            "instructions": {"type": "string"},
            "stream": {"type": "boolean", "description": "the reply as server-sent events of typed `response.*` events; a reasoning item's thinking rides one channel: `reasoning_summary_text` when `reasoning.summary` asks for a summary, else `reasoning_text`"},
            "stream_options": {"type": "object"},
            "tools": {"type": "array", "items": schema_ref("Tool")},
            "tool_choice": {"description": "as on Chat Completions"},
            "reasoning": {"type": "object", "properties": {
                "effort": {"description": "the model's effort tiers; `none` leaves thinking off"},
                "summary": {"type": ["string", "null"], "enum": ["auto", "concise", "detailed", "none", null], "description": "`auto`, `concise` or `detailed` sends the thinking only on the summary channel (the item's `summary`, the `response.reasoning_summary_*` events), the raw thinking whatever the level; omitted, `null` or `none` sends it only as `reasoning_text` (the item's `content`, the `response.reasoning_text.*` events)"}}},
            "text": {"type": "object", "properties": {"format": {"type": "object"}}},
            "max_output_tokens": {"type": "integer"},
            "include": {"type": "array", "items": {"type": "string"},
                        "description": "`message.output_text.logprobs` and `reasoning.encrypted_content`"},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "seed": {"type": "integer"},
            "store": {"type": "boolean", "description": "the server keeps nothing: a `store: true` is answered and not retrievable"},
            "parallel_tool_calls": {"type": "boolean"},
            "previous_response_id": {"type": "string", "description": "refused: the server is stateless, send the whole conversation"},
            "background": {"type": "boolean", "description": "refused: use `stream` or wait for the answer"}},
            "required": ["input"], "additionalProperties": true},
        "ResponseObject": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"const": "response"}, "created_at": {"type": "integer"},
            "status": {"type": "string", "enum": ["completed", "failed", "in_progress"]},
            "error": {"type": ["object", "null"]}, "incomplete_details": {"type": ["object", "null"]},
            "model": {"type": "string"}, "output": {"type": "array", "items": {"type": "object"}},
            "usage": schema_ref("Usage"), "store": {"type": "boolean"}}},
        "MessagesBlock": {"oneOf": [
            {"type": "object", "properties": {"type": {"const": "text"}, "text": {"type": "string"}}},
            {"type": "object", "properties": {"type": {"const": "thinking"}, "thinking": {"type": "string"},
                                              "signature": {"type": "string"}}},
            {"type": "object", "properties": {"type": {"const": "tool_use"}, "id": {"type": "string"},
                                              "name": {"type": "string"}, "input": {"type": "object"}}},
            {"type": "object", "properties": {"type": {"const": "tool_result"}, "tool_use_id": {"type": "string"},
                                              "content": {}}}]},
        "MessagesRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "messages": {"type": "array", "items": {"type": "object", "properties": {
                "role": {"type": "string", "enum": ["user", "assistant"]},
                "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": schema_ref("MessagesBlock")}]}}},
                "required": ["role"]},
            "max_tokens": {"type": "integer"},
            "stream": {"type": "boolean", "description": "server-sent events of Anthropic's `message_*` events"},
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}},
            "temperature": {"type": "number"}, "top_p": {"type": "number"}, "top_k": {"type": "integer"},
            "stop_sequences": {"type": "array", "items": {"type": "string"}}},
            "required": ["model", "messages", "max_tokens"], "additionalProperties": true},
        "CountTokensRequest": {"type": "object", "properties": {
            "model": {"type": "string"},
            "messages": {"type": "array", "items": {"type": "object", "properties": {
                "role": {"type": "string", "enum": ["user", "assistant"]},
                "content": {"oneOf": [{"type": "string"}, {"type": "array", "items": schema_ref("MessagesBlock")}]}}},
                "required": ["role"]},
            "system": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "object"}}]},
            "tools": {"type": "array", "items": {"type": "object"}},
            "tool_choice": {"type": "object"},
            "thinking": {"type": "object", "properties": {"type": {"type": "string", "enum": ["enabled", "disabled"]},
                                                          "budget_tokens": {"type": "integer"}}}},
            "required": ["model", "messages"], "additionalProperties": true},
        "CountTokensResponse": {"type": "object", "properties": {"input_tokens": {"type": "integer"}}},
        "MessagesResponse": {"type": "object", "properties": {
            "id": {"type": "string"}, "type": {"const": "message"}, "role": {"const": "assistant"},
            "content": {"type": "array", "items": schema_ref("MessagesBlock")},
            "stop_reason": {"type": ["string", "null"]},
            "stop_sequence": {"type": ["string", "null"]},
            "usage": {"type": "object", "properties": {"input_tokens": {"type": "integer"},
                                                       "output_tokens": {"type": "integer"},
                                                       "reasoning_wrap_up": wrap_up()}}}},
        "Model": {"type": "object", "properties": {
            "id": {"type": "string"}, "object": {"const": "model"}, "created": {"type": "integer"},
            "owned_by": {"type": "string"}, "context_length": {"type": "integer"},
            "reasoning": {"type": "object", "properties": {
                "supported_efforts": {"type": "array", "items": {"type": "string"}},
                "default_effort": {"type": ["string", "null"], "description": "the level a request naming no effort gets, one of supported_efforts; null for a model with no effort levels"}}}}},
        "ModelList": {"type": "object", "properties": {
            "object": {"const": "list"}, "data": {"type": "array", "items": schema_ref("Model")},
            "models": {"type": "array", "items": schema_ref("Model")}}},
        "TokenizeRequest": {"type": "object", "properties": {
            "content": {"type": "string"},
            "parse_special": {"type": "boolean", "description": "special-token text read as its token (the default)"}},
            "required": ["content"]},
        "Tokens": {"type": "object", "properties": {"tokens": {"type": "array", "items": {"type": "integer"}}}},
        "DetokenizeRequest": {"type": "object", "properties": {
            "tokens": {"type": "array", "items": {"type": "integer"}}}, "required": ["tokens"]},
        "KoboldRequest": {"type": "object", "properties": {
            "prompt": {"type": "string"}, "token_count": {"type": "integer"}, "template": {"type": "string"},
            "stop": {"oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}},
            "additionalProperties": true},
        "ControlRequest": {"type": "object", "properties": {
            "model": {"type": "string", "description": "the model the control names; one loaded: any name"}},
            "additionalProperties": true},
        "PauseRequest": {"type": "object", "properties": {
            "unload": {"type": "boolean",
                       "description": "unload loaded models too. Retry if busy while a request runs or waits"}},
            "additionalProperties": false},
        "Health": {"type": "object", "properties": {
            "status": {"type": "string"}, "model": {"type": "string"}, "max_context": {"type": "integer"},
            "images": {"type": "boolean"}, "api_key": {"type": "boolean"}, "loaded": {"type": "boolean"},
            "loading": {"type": "boolean"}, "percent": {"type": ["number", "null"]},
            "progress": {"type": ["number", "null"]}, "message": {"type": ["string", "null"]}}}
    })
}

/// One documented POST operation: the server's default responses (200/400/401).
fn post(tag: &str, op: &str, desc: &str, req: &str) -> Value {
    post_extra(tag, op, desc, req, None)
}

/// One documented POST operation whose responses — or other fields — differ from the default:
/// `extra` replaces them, as Python's `out.update(extra)` does.
fn post_extra(tag: &str, op: &str, desc: &str, req: &str, extra: Option<Value>) -> Value {
    let mut out = json!({
        "tags": [tag],
        "summary": desc,
        "operationId": op,
        "requestBody": {"required": true, "content": {"application/json": {"schema": schema_ref(req)}}},
        "responses": {"200": {"description": "the answer"}, "400": err(), "401": err()}
    });
    if let (Some(map), Some(obj)) = (out.as_object_mut(), extra.as_ref().and_then(Value::as_object)) {
        for (key, value) in obj {
            map.insert(key.clone(), value.clone());
        }
    }
    out
}

/// The routes the server answers, each with its operations. This is the set the drift check holds
/// against: a route added here without a word in the document — or a document entry for a route the
/// server does not answer — fails the test.
fn paths() -> Value {
    json!({
        "/v1/chat/completions": {"post": post_extra(
            "Chat", "createChatCompletion", "one answer, streamed or not", "ChatRequest",
            Some(json!({"responses": {
                "200": {"description": "the completion, or `text/event-stream` chunks under `stream`",
                        "content": {"application/json": {"schema": schema_ref("ChatCompletion")},
                                    "text/event-stream": {"schema": schema_ref("ChatChunk")}}},
                "400": err(), "401": err()}})))},
        "/v1/completions": {"post": post("Chat", "createCompletion", "the raw completion path", "CompletionRequest")},
        "/v1/messages": {"post": post_extra("Messages", "createMessage", "one answer, streamed or not", "MessagesRequest",
                                      Some(json!({"responses": {
                                          "200": {"description": "the message, or `text/event-stream` events under `stream`",
                                                  "content": {"application/json": {"schema": schema_ref("MessagesResponse")},
                                                              "text/event-stream": {"schema": {"type": "string"}}}},
                                          "400": err(), "401": err()}})))},
        "/v1/messages/count_tokens": {"post": post_extra(
            "Messages", "countTokens", "the prompt's token count", "CountTokensRequest",
            Some(json!({"responses": {
                "200": {"description": "the token count",
                        "content": {"application/json": {"schema": schema_ref("CountTokensResponse")}}},
                "400": err(), "401": err()}})))},
        "/v1/responses": {"post": post_extra("Responses", "createResponse", "one stateless response, streamed or not",
                                       "ResponsesRequest",
                                       Some(json!({"responses": {
                                           "200": {"description": "the response object, or `text/event-stream` events under `stream`",
                                                   "content": {"application/json": {"schema": schema_ref("ResponseObject")},
                                                               "text/event-stream": {"schema": {"type": "string"}}}},
                                           "400": err(), "401": err()}})))},
        "/v1/models": {"get": {"tags": ["Models"], "summary": "the loaded models", "operationId": "listModels",
                               "responses": {"200": {"description": "the list",
                                                     "content": {"application/json": {"schema": schema_ref("ModelList")}}},
                                             "401": err()}}},
        "/v1/models/{model}": {"get": {"tags": ["Models"], "summary": "one loaded model", "operationId": "getModel",
                                       "parameters": [{"name": "model", "in": "path", "required": true,
                                                       "schema": {"type": "string"}}],
                                       "responses": {"200": {"description": "the model",
                                                             "content": {"application/json": {"schema": schema_ref("Model")}}},
                                                     "401": err(), "404": err()}}},
        "/tokenize": {"post": post_extra("Tokenization", "tokenize", "the model's token ids for a text", "TokenizeRequest",
                                   Some(json!({"responses": {
                                       "200": {"description": "the token ids",
                                               "content": {"application/json": {"schema": schema_ref("Tokens")}}},
                                       "400": err(), "401": err()}})))},
        "/detokenize": {"post": post("Tokenization", "detokenize", "the text of token ids", "DetokenizeRequest")},
        "/health": {"get": {"tags": ["Server"], "summary": "the server's health", "operationId": "health",
                            "security": [],
                            "responses": {"200": {"description": "ok, or the load in progress",
                                                  "content": {"application/json": {"schema": schema_ref("Health")}}},
                                          "503": err()}}},
        "/metrics": {"get": {"tags": ["Server"], "summary": "the engine's figures, or Prometheus text under `Accept` or `?format=prometheus`",
                             "operationId": "metrics",
                             "parameters": [
                                 {"name": "model", "in": "query", "schema": {"type": "string"}},
                                 {"name": "format", "in": "query", "schema": {"type": "string", "enum": ["prometheus"]}}],
                             "responses": {"200": {"description": "the figures"}, "401": err(), "404": err()}}},
        "/props": {"get": {"tags": ["Server"], "summary": "llama.cpp's server properties", "operationId": "props",
                           "responses": {"200": {"description": "the properties"}, "404": err(), "503": err()}}},
        "/slots": {"get": {"tags": ["Server"], "summary": "the request slots' rows", "operationId": "slots",
                           "responses": {"200": {"description": "the rows"}}}},
        "/status": {"get": {"tags": ["Server"], "summary": "the newest request's state and rate", "operationId": "status",
                            "responses": {"200": {"description": "the state"}, "401": err()}}},
        "/v1/status": {"get": {"tags": ["Server"], "summary": "the loaded models, queue and engine status",
                               "operationId": "v1Status",
                               "responses": {"200": {"description": "the status"}, "401": err()}}},
        "/v1/load": {"post": post("Control", "loadModel", "load a model ahead of a request", "ControlRequest")},
        "/v1/unload": {"post": post("Control", "unloadModel", "unload a model", "ControlRequest")},
        "/sleep": {"post": post("Control", "sleep", "put the server or a model to sleep", "ControlRequest")},
        "/wake": {"post": post("Control", "wake", "wake the server or a model", "ControlRequest")},
        "/pause": {"post": post_extra("Control", "pause", "pause the server: new requests are refused with 503 and Retry-After until POST /wake", "PauseRequest",
                                Some(json!({"requestBody": {"required": false,
                                                 "content": {"application/json": {"schema": schema_ref("PauseRequest")}}}})))},
        "/v1/vram": {"post": post("Control", "setVramReserve", "resize the VRAM reserve", "ControlRequest")},
        "/v1/trace": {"post": post("Control", "traceDump", "write the flight recorder's dump", "ControlRequest")},
        "/v1/cache/clear": {"post": post("Control", "clearCache", "empty the conversation cache", "ControlRequest")},
        "/v1/answer_now": {"post": post("Control", "answerNow", "end a running reply's thinking and answer",
                                        "ControlRequest")},
        "/api/v1/generate": {"post": post("Compat", "koboldGenerate", "llama.cpp's generate", "KoboldRequest")},
        "/api/extra/generate/stream": {"post": post(
            "Compat", "koboldGenerateStream", "llama.cpp's streamed generate", "KoboldRequest")},
        "/api/extra/tokencount": {"post": post("Compat", "koboldTokenCount", "the token count of a text",
                                               "KoboldRequest")},
        "/apply-template": {"post": post("Compat", "applyTemplate", "render the chat template without generating",
                                         "ChatRequest")}
    })
}

/// The document. `version` is the engine's build when the server knows one, else None (the document
/// then reports the release version "0").
pub fn spec(version: Option<&str>) -> Value {
    let version = version.filter(|v| !v.is_empty()).unwrap_or("0");
    let tags: Vec<Value> = ["Chat", "Messages", "Responses", "Models", "Tokenization", "Server", "Control", "Compat"]
        .iter()
        .map(|tag| json!({"name": tag}))
        .collect();
    json!({
        "openapi": OPENAPI,
        "info": {"title": "Basalt", "version": version,
                 "summary": "a local inference engine for NVIDIA Ada Lovelace: one OpenAI-shaped server, three APIs",
                 "license": {"name": "MIT"}},
        // the document's own place: a proxy prefix keeps every API call under it
        "servers": [{"url": "./"}],
        "security": [{"bearerAuth": []}, {"apiKey": []}],
        "tags": tags,
        "paths": paths(),
        "components": {"schemas": schemas(), "securitySchemes": {
            "bearerAuth": {"type": "http", "scheme": "bearer", "description": "`--api-key KEY`"},
            "apiKey": {"type": "apiKey", "in": "header", "name": "x-api-key", "description": "`--api-key KEY`"}}}
    })
}

/// The /docs and /redoc pages' shell: the title, the CDN head, the UI's element and the CDN tail.
const DOCS_TEMPLATE: &str = "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n\
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n\
<title>Basalt API — __TITLE__</title>\n__HEAD__\n</head>\n<body>\n\
<div id=\"__DOM__\"></div>\n__TAIL__\n</body>\n</html>\n";

/// The /docs and /redoc pages: the UI from a CDN, the spec by a relative URL. A server behind a
/// proxy prefix keeps working — the page asks for `openapi.json` relative to its own address.
pub fn docs_page(kind: &str) -> String {
    let spec_url = format!("location.pathname.endsWith(\"{kind}/\") ? \"../openapi.json\" : \"openapi.json\"");
    let (title, head, dom, tail): (&str, &str, &str, String) = if kind == "/docs" {
        (
            "Swagger UI",
            "<link rel=\"stylesheet\" href=\"https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css\" \
             integrity=\"sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc\" \
             crossorigin=\"anonymous\">",
            "swagger",
            format!(
                "<script src=\"https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js\" \
                 integrity=\"sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+\" \
                 crossorigin=\"anonymous\"></script>\n\
                 <script>SwaggerUIBundle({{url: {spec_url}, dom_id: \"#swagger\"}});</script>"
            ),
        )
    } else {
        (
            "ReDoc",
            "",
            "redoc",
            format!(
                "<script src=\"https://unpkg.com/redoc@2.5.4/bundles/redoc.standalone.js\" \
                 integrity=\"sha384-w447zOpYfw/1Tv/5AK9NfHTlQIqE3RVR6KY62jCyy9zNDgO64cMwGGP1Fj0zJVf5\" \
                 crossorigin=\"anonymous\"></script>\n\
                 <script>Redoc.init({spec_url}, {{scrollingLimit: 600}}, \
                 document.getElementById(\"redoc\"));</script>"
            ),
        )
    };
    DOCS_TEMPLATE
        .replace("__TITLE__", title)
        .replace("__HEAD__", head)
        .replace("__DOM__", dom)
        .replace("__TAIL__", &tail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Every `$ref` to a component schema in the document, in the order they appear.
    fn collect_refs(node: &Value, seen: &mut Vec<String>) {
        match node {
            Value::Object(map) => {
                if let Some(Value::String(r)) = map.get("$ref") {
                    if r.starts_with("#/components/schemas/") {
                        seen.push(r.clone());
                    }
                }
                for value in map.values() {
                    collect_refs(value, seen);
                }
            }
            Value::Array(items) => {
                for value in items {
                    collect_refs(value, seen);
                }
            }
            _ => {}
        }
    }

    /// The document is a whole OpenAPI 3.1 document: its version, the release version when the
    /// engine's build is unknown, the proxy-prefix server, and every `$ref` it names resolving to a
    /// schema it carries.
    #[test]
    fn the_document_is_a_whole_openapi_one() {
        let s = spec(Some("1.2.3"));
        assert_eq!(s["openapi"], "3.1.0");
        assert_eq!(s["info"]["version"], "1.2.3");
        assert_eq!(spec(None)["info"]["version"], "0"); // the release version is the engine's
        assert_eq!(s["servers"], json!([{"url": "./"}]));
        let mut seen = Vec::new();
        collect_refs(&s, &mut seen);
        assert!(!seen.is_empty());
        for r in &seen {
            let name = r.rsplit('/').next().unwrap();
            assert!(s["components"]["schemas"][name].is_object(), "unresolved {r}");
        }
    }

    /// The drift check: the document's paths are exactly the routes the server answers — its POST
    /// routes plus the model list, the server's own figures and the controls. A route added without
    /// a word in the document fails this, and so does a document entry for a route it does not answer.
    #[test]
    fn the_spec_covers_the_routes() {
        let covered: HashSet<&str> = crate::handler_routes::POST_ONLY_PATHS
            .iter()
            .copied()
            .chain([
                "/v1/models", "/v1/models/{model}", "/health", "/metrics", "/props", "/slots", "/status",
                "/v1/status", "/v1/load", "/v1/unload", "/sleep", "/wake", "/pause", "/v1/vram", "/v1/trace",
                "/v1/cache/clear", "/v1/answer_now", "/apply-template",
            ])
            .collect();
        let s = spec(None);
        let documented: HashSet<&str> = s["paths"]
            .as_object()
            .expect("paths is an object")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(documented, covered);

        // Every operation names itself and says what it answers.
        for (path, ops) in s["paths"].as_object().unwrap() {
            for (method, op) in ops.as_object().unwrap() {
                assert!(op.get("operationId").is_some(), "{method} {path}");
                assert!(op.get("responses").is_some(), "{method} {path}");
            }
        }
        assert!(s["paths"]["/v1/chat/completions"]["post"].is_object());
        assert!(s["paths"]["/v1/models"]["get"].is_object());
    }

    /// The pages render the spec by a relative URL, so a proxy prefix keeps working: they name
    /// `openapi.json`, carry the UI's marker, and never hard-code an address.
    #[test]
    fn the_pages_render_the_spec_by_a_relative_url() {
        for (kind, marker) in [("/docs", "swagger-ui-bundle"), ("/redoc", "redoc.standalone")] {
            let html = docs_page(kind);
            assert!(html.contains("openapi.json"));
            assert!(html.contains(marker));
            assert!(!html.contains("http://127.0.0.1"));
        }
    }

    /// The pages pin their CDN assets: an unpkg URL with a version, an SRI integrity hash and
    /// `crossorigin`. /docs pins two (the stylesheet and the bundle), /redoc one.
    #[test]
    fn the_pages_pin_cdn_assets_with_sri() {
        let docs = docs_page("/docs");
        assert!(docs.contains("https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui.css"));
        assert!(docs.contains("https://unpkg.com/swagger-ui-dist@5.36.0/swagger-ui-bundle.js"));
        assert!(docs.contains(
            "integrity=\"sha384-z/AtSaOHGn5MJ5auAHXUypohywlIWLBZo1jeGmhdpVIbCnFhxAH92cwdV41oyINc\""
        ));
        assert!(docs.contains(
            "integrity=\"sha384-fUpRgC19yPykTqzdrUbdAg8NTiu16NEKf9U12J+IJWCg8/1mEI8f2+PEIz60Wyd+\""
        ));
        assert_eq!(docs.matches("crossorigin=\"anonymous\"").count(), 2);

        let redoc = docs_page("/redoc");
        assert!(redoc.contains("https://unpkg.com/redoc@2.5.4/bundles/redoc.standalone.js"));
        assert!(redoc.contains(
            "integrity=\"sha384-w447zOpYfw/1Tv/5AK9NfHTlQIqE3RVR6KY62jCyy9zNDgO64cMwGGP1Fj0zJVf5\""
        ));
        assert_eq!(redoc.matches("crossorigin=\"anonymous\"").count(), 1);
    }

    /// The reasoning budget has no request default: sending zero would opt out of the answer reserve.
    #[test]
    fn chat_reasoning_budget_has_no_request_default() {
        let chat = &spec(None)["components"]["schemas"]["ChatRequest"];
        let budget = &chat["properties"]["reasoning_budget_tokens"];
        assert_eq!(budget["type"], "integer");
        assert!(chat["required"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v != "reasoning_budget_tokens"));
        assert!(budget.get("default").is_none());
    }

    /// The schemas hold what the server accepts: a text part matches ContentPart's branches with an
    /// `anyOf` (an `oneOf` would refuse it for matching twice), a completion names its prompt, a
    /// chat tool names its function inside "function", and the documented payloads point at the
    /// right request schemas.
    #[test]
    fn the_schemas_hold_what_the_server_accepts() {
        let s = spec(None);
        let schemas = &s["components"]["schemas"];
        assert!(schemas["ContentPart"].get("anyOf").is_some());
        assert!(schemas["ContentPart"].get("oneOf").is_none());
        assert_eq!(schemas["ContentPart"]["anyOf"][0], schemas["TextPart"]);
        let body = |path: &str| {
            s["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
                .as_str()
                .unwrap()
                .rsplit('/')
                .next()
                .unwrap()
                .to_string()
        };
        assert_eq!(body("/v1/chat/completions"), "ChatRequest");
        assert_eq!(body("/v1/completions"), "CompletionRequest");
        assert_eq!(
            schemas["ChatRequest"]["properties"]["tools"]["items"]["$ref"]
                .as_str()
                .unwrap()
                .rsplit('/')
                .next()
                .unwrap(),
            "ChatTool"
        );
        let chat_tool = &schemas["ChatTool"]["anyOf"];
        let nested = &chat_tool[0];
        let flat = &chat_tool[1];
        assert_eq!(nested["required"], json!(["type", "function"]));
        assert_eq!(nested["properties"]["function"]["required"], json!(["name"]));
        assert_eq!(flat["required"], json!(["name"]));
        assert_eq!(
            schemas["CompletionRequest"]["properties"]["prompt"]["oneOf"][1]["minItems"],
            1
        );
        assert_eq!(
            schemas["CompletionRequest"]["properties"]["prompt"]["oneOf"][1]["maxItems"],
            1
        );
        let content_types: Vec<&str> = schemas["ChatMessage"]["properties"]["content"]["oneOf"]
            .as_array()
            .unwrap()
            .iter()
            .map(|branch| branch["type"].as_str().unwrap())
            .collect();
        assert!(content_types.contains(&"null"));
        assert_eq!(body("/v1/messages/count_tokens"), "CountTokensRequest");
        assert!(schemas["CountTokensRequest"]["required"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v != "max_tokens"));
        assert_eq!(s["paths"]["/health"]["get"]["security"], json!([]));
        assert_eq!(
            s["paths"]["/tokenize"]["post"]["responses"]["200"]["content"]["application/json"]["schema"]["$ref"],
            "#/components/schemas/Tokens"
        );
    }
}