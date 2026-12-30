//! The model dialect registry and the `Dialect` base class — `serve/models/__init__.py` plus the literal-tag
//! machinery of `serve/frontend.py` (`THINK_TAGS`/`VISION_TAGS`/`TOOL_LITERAL_TAGS`/`LITERAL_TAGS`,
//! `THINK_MARKS`, `CONTROL_MARK0`, `literal_tags`) that the base class's `control_mark`/`literal_tags` lean on.
//!
//! Python→Rust correspondence:
//! - Python's class attributes are read through the instance (`dialect.reasoning_close`), and the server holds one
//!   dialect chosen by architecture — in Rust that is a trait object, where associated constants cannot be read.
//!   Each attribute is therefore a trait METHOD with the base class's default as its body; a concrete dialect
//!   overrides the methods it differs on. `caps` becomes a [`Caps`] struct (its five keys as fields), whose
//!   `Default` is the base class's all-false dict.
//! - `literal_tags` returns Python's `dict[str, str]` sorted longest-first; the faithful counterpart is a
//!   `Vec<(String, String)>` in that order (the tag-matchers consume it as an ordered pair list). A repeated
//!   control collapses like Python's dict comprehension: one entry, the LAST mark wins.
//! - `control_mark`'s Python `frontend.LITERAL_TAGS[tag]` raises `KeyError` on an unknown tag; the Rust default
//!   `panic!`s (an uncaught KeyError, i.e. a wiring bug, not a request error).
//! - `effort_level`'s `ValueError` becomes `Err(String)`; its `isinstance(level, int)` guard also catches JSON
//!   bools, because Python's `isinstance(True, int)` is true.
//!
//! LANDED: `dialect_for(arch, template, protocol)` returns all ten architectures' dialects, and each
//! concrete dialect carries `template()`, `parser()` and `parser_for_prompt()` as INHERENT methods
//! (Python's base raises `NotImplementedError` for them). The `Dialect` TRAIT now also carries `parser`
//! and `parser_for_prompt` — defaulted to the base `OutputParser` and overridden per dialect — over the
//! `Parser` trait in `output_parser.rs`, so a `Box<dyn Dialect>` can produce a reply parser for the
//! service layer (`run`).
//!
//! DEFERRED (documented, not lost):
//! - the `Dialect` TRAIT does not carry `template` yet: its Rust counterpart must return one common type
//!   for the family (a `Template` trait over `ChatTemplate`/`Qwen4Template`), which the service layer
//!   introduces so a `Box<dyn Dialect>` can produce a renderer.
//! - `openai_to_messages` is a DEFAULTED seam: the Python base's only implementation delegates to
//!   `frontend.openai_to_messages(req, self.late_system)`, so the Rust base does the same (the tools list is
//!   bridged from the converter's `Option<Value>` to `Option<Vec<Value>>`). A concrete dialect whose template
//!   needs a different conversion overrides it the way Python's `super()`-wrapping override does.
#![allow(dead_code)] // TODO(p4-router-service): the concrete dialects (Qwen/Qwen4) implement the trait but
// have no production caller until the service layer picks one via `dialect_for` and drives it; the tests
// below and crate::qwen's dialect_tests exercise them meanwhile.

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::output_parser::{OutputParser, Parser};
use crate::prompt::PromptText;

// ------------------------------------------------------------- the chat-protocol registry

/// The pack's gguf_kv key naming the protocol its chat is written in.
pub const CHAT_PROTOCOL_KEY: &str = "tokenizer.chat_protocol";

/// A pre-tokenizer only one chat protocol's models use → that protocol.
pub const PROTOCOL_PRETOKENIZERS: &[(&str, &str)] = &[("qwen4", "qwen4")];

/// The protocol a pack's chat is written in, from its gguf_kv: `CHAT_PROTOCOL_KEY`, else the one its pre-tokenizer
/// implies (a pack converted without the key: Qwen4's tokenizer is only Qwen4's). Python's `kv.get(KEY) or
/// PROTOCOL_PRETOKENIZERS.get(kv.get("tokenizer.ggml.pre"))` — an absent or empty-string key falls through to the
/// pre-tokenizer lookup, and an unknown or absent pre-tokenizer is no protocol.
pub fn chat_protocol(kv: &Map<String, Value>) -> Option<String> {
    if let Some(found) = kv.get(CHAT_PROTOCOL_KEY).and_then(|v| v.as_str()) {
        if !found.is_empty() {
            return Some(found.to_string());
        }
    }
    let pre = kv.get("tokenizer.ggml.pre")?.as_str()?;
    PROTOCOL_PRETOKENIZERS
        .iter()
        .find(|(name, _)| *name == pre)
        .map(|(_, protocol)| (*protocol).to_string())
}

/// Python's `dialect_for`: the dialect of a model file's architecture. `None` (no file: the mock
/// engine) is the plain chat-template one. Qwen4's and Qwen3.5's are both architecture `qwen4exp`:
/// the pack's chat `protocol` (its metadata, `CHAT_PROTOCOL_KEY`) says Qwen4's, else the model's own
/// chat `template` does by what it writes.
pub fn dialect_for(
    arch: Option<&str>,
    template: Option<&str>,
    protocol: Option<&str>,
) -> Result<Box<dyn Dialect + Send + Sync>, String> {
    match arch {
        // Python's `arch == "deepseek41"`: the DeepSeek 4.1 dialect
        Some("deepseek41") => Ok(Box::new(crate::deepseek41::DeepSeek41::new())),
        Some("qwen4exp") | Some("qwen35") | Some("qwen35moe") | None => {
            let is_qwen4 = protocol == Some(crate::qwen4::QWEN4_PROTOCOL)
                || template
                    .map(crate::qwen4::is_qwen4_template)
                    .unwrap_or(false);
            if is_qwen4 {
                Ok(Box::new(crate::qwen4::Qwen4::new()))
            } else {
                Ok(Box::new(crate::qwen::Qwen::new()))
            }
        }
        // the pack's meta.arch is `glm5next`, its gguf_kv general.architecture (what the server
        // reads) `glm5-next`; both name the same dialect
        Some("glm5next") | Some("glm5-next") => Ok(Box::new(crate::glm5next::Glm5Next::new())),
        // Python's `arch in ("hy4flash", "hy_v4_flash")` — both name the same dialect
        Some("hy4flash") | Some("hy_v4_flash") => Ok(Box::new(crate::hy4flash::Hy4Flash::new())),
        // Python's `arch == "ernie55"`: the ERNIE 5.5 Flash dialect, a pure-Python renderer
        Some("ernie55") => Ok(Box::new(crate::ernie55::Ernie55::new())),
        // Python's `arch == "mistral5"`: the v15 instruct tokenizer's own prompt format
        Some("mistral5") => Ok(Box::new(crate::mistral5::Mistral5::new())),
        // Python's `arch == "gemma4"`: the Gemma 4 dialect
        Some("gemma4") => Ok(Box::new(crate::gemma4::Gemma4::new())),
        // Python's `arch == "museglimmer"`: the Muse Glimmer dialect
        Some("museglimmer") => Ok(Box::new(crate::museglimmer::MuseGlimmer::new())),
        // Python's `arch == "inkling2"`: the Inkling 2 dialect
        Some("inkling2") => Ok(Box::new(crate::inkling2::Inkling2::new())),
        other => Err(format!(
            "no dialect for architecture {:?}",
            other.unwrap_or("<none>")
        )),
    }
}

/// The pack section holding the model's exported chat template. Python's `tokenizer_files` reads
/// `files["chat_template.jinja"]` from the pack's `tokenizer/` sections, so the section is named under
/// that prefix.
pub(crate) const CHAT_TEMPLATE_SECTION: &str = "tokenizer/chat_template.jinja";

/// Python's server.py dialect selection (server.py:464-467): a model's architecture and chat protocol come
/// from the pack's `meta`, and its chat template is the pack's exported one — the bundled
/// `serve/chat_template.jinja` when the pack carries none — and the three go to [`dialect_for`].
pub fn dialect_for_pack(
    mf: &crate::model_file::ModelFile,
) -> Result<Box<dyn Dialect + Send + Sync>, String> {
    let facts = mf.chat_facts()?;
    let template = match mf.read_str(CHAT_TEMPLATE_SECTION) {
        Ok(template) => template,
        // Python: the model's exported template, else the bundled one.
        Err(_) => std::fs::read_to_string(
            crate::config::root()
                .join("serve")
                .join("chat_template.jinja"),
        )
        .map_err(|e| {
            format!("the pack carries no chat template and the bundled one will not read: {e}")
        })?,
    };
    dialect_for(
        facts.arch.as_deref(),
        Some(template.as_str()),
        facts.chat_protocol.as_deref(),
    )
}

// ------------------------------------------------------------- the literal tags (frontend.py:263-282)

/// Literal think tags in message text must stay plain text, but the tokenizer would turn them into special
/// tokens. Before rendering they are swapped for these private-use marks and encoded as ordinary text.
pub const THINK_TAGS: &[(&str, char)] = &[("<think>", '\u{F0E01}'), ("</think>", '\u{F0E02}')];

/// Vision markers are special only where the template writes them for an image item.
pub const VISION_TAGS: &[(&str, char)] = &[
    ("<|vision_start|>", '\u{F0E03}'),
    ("<|image_pad|>", '\u{F0E04}'),
    ("<|vision_end|>", '\u{F0E05}'),
    ("<|video_pad|>", '\u{F0E06}'),
];

/// The tool-call tags are special tokens the tokenizer matches in any text; a quoted one would hand the model the
/// real marker. An assistant message keeps its own, since a client replaying raw call text sends the tokens the
/// model wrote.
pub const TOOL_LITERAL_TAGS: &[(&str, char)] = &[
    ("</tool_call>", '\u{F0E07}'),
    ("<tool_call>", '\u{F0E08}'),
    ("<tool_response>", '\u{F0E09}'),
    ("</tool_response>", '\u{F0E0A}'),
];

/// `{**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}` — in that order.
pub const LITERAL_TAGS: &[(&str, char)] = &[
    ("<think>", '\u{F0E01}'),
    ("</think>", '\u{F0E02}'),
    ("<|vision_start|>", '\u{F0E03}'),
    ("<|image_pad|>", '\u{F0E04}'),
    ("<|vision_end|>", '\u{F0E05}'),
    ("<|video_pad|>", '\u{F0E06}'),
    ("</tool_call>", '\u{F0E07}'),
    ("<tool_call>", '\u{F0E08}'),
    ("<tool_response>", '\u{F0E09}'),
    ("</tool_response>", '\u{F0E0A}'),
];

/// `THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}` — the inverse lookup.
pub fn think_mark(mark: char) -> Option<&'static str> {
    LITERAL_TAGS.iter().find(|(_, m)| *m == mark).map(|(tag, _)| *tag)
}

/// Control-token marks start here.
pub const CONTROL_MARK0: u32 = 0xF0E10;

/// `LITERAL_TAGS`'s mark for `tag`, `None` when the tag is not a literal tag (Python's `LITERAL_TAGS[tag]` would
/// raise `KeyError`).
pub fn literal_mark(tag: &str) -> Option<char> {
    LITERAL_TAGS.iter().find(|(t, _)| *t == tag).map(|(_, m)| *m)
}

/// `LITERAL_TAGS` plus a mark for each control token's text in `controls`, longest first like the tokenizer.
/// Python's `dict(sorted(tags.items(), key=lambda t: -len(t[0])))`: a stable sort by descending tag length, so
/// equal-length tags keep their relative order (the literal tags first, then the controls in first-seen order).
pub fn literal_tags(controls: &[String]) -> Vec<(String, String)> {
    let mut tags: Vec<(String, String)> = LITERAL_TAGS
        .iter()
        .map(|(tag, mark)| ((*tag).to_string(), mark.to_string()))
        .collect();
    // A control that is already a literal tag keeps its literal mark and spends no control mark; a repeated
    // control collapses to one entry with the LAST mark (Python's dict comprehension), while the enumerate index
    // still advances for every occurrence.
    let mut control_marks: IndexMap<String, String> = IndexMap::new();
    for (k, control) in controls
        .iter()
        .filter(|c| !LITERAL_TAGS.iter().any(|(t, _)| *t == c.as_str()))
        .enumerate()
    {
        let mark = char::from_u32(CONTROL_MARK0 + k as u32)
            .expect("control marks stay inside the private-use plane");
        control_marks.insert(control.clone(), mark.to_string());
    }
    tags.extend(control_marks);
    tags.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    tags
}

// ------------------------------------------------------------- the Dialect base class

/// What the model's template does with a conversation, as llama.cpp's /props `chat_template_caps` names it.
/// The console's `/props` reports these as that object, so the field names are the `/props` keys,
/// in the order Python's dict literal states — `serde::Serialize` is what makes them the wire names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
pub struct Caps {
    pub supports_tool_calls: bool,
    pub supports_parallel_tool_calls: bool,
    pub supports_reasoning_effort: bool,
    pub supports_system_role: bool,
    pub supports_preserve_reasoning: bool,
}

/// One model's chat dialect: how its prompt is rendered, its output parsed and its turn ended. The server picks
/// one from the model file's architecture (`dialect_for`, ported with the concrete dialects); every method with a
/// body here is the Python base class's default, overridable per dialect.
pub trait Dialect {
    // ---- configuration (the base class's attributes; see the module doc for why these are methods) ----

    fn name(&self) -> &'static str {
        ""
    }
    /// `template()` reads the supplied Jinja source.
    fn uses_template_source(&self) -> bool {
        true
    }
    /// Texts that end the model's turn.
    fn stop_texts(&self) -> &'static [&'static str] {
        &[]
    }
    /// Closes thinking the model left open, or that repeats one token.
    fn reasoning_close(&self) -> &'static str {
        ""
    }
    /// Closes thinking that reached its budget: a short wrap-up, then the close.
    fn reasoning_wrap_up(&self) -> &'static str {
        ""
    }
    /// Opens the next block after reasoning_close when no tool call is forced.
    fn answer_lead(&self) -> &'static str {
        ""
    }
    /// Token text banned via logit_bias after a forced close so thinking cannot reopen.
    fn reasoning_ban(&self) -> &'static str {
        ""
    }
    /// A named tool_choice ends the reply after its one call.
    fn forced_call_ends_reply(&self) -> bool {
        false
    }
    /// Text between a no-thinking prompt and a forced call's opening.
    fn nothink_lead(&self) -> &'static str {
        ""
    }
    /// Newlines the model writes between its thinking and a call.
    fn call_newlines(&self) -> usize {
        2
    }
    /// The prompt token that stands for one row of an image's embeddings.
    fn image_pad(&self) -> &'static str {
        "<|image_pad|>"
    }
    /// The token an image's pad run follows ("" : every pad is an image row).
    fn image_start(&self) -> &'static str {
        "<|vision_start|>"
    }
    /// The prompt token for one row of a video group ("" : the model reads no video).
    fn video_pad(&self) -> &'static str {
        ""
    }
    /// What the template writes for a video, replaced by [`Dialect::video_text`].
    fn video_marker(&self) -> &'static str {
        ""
    }
    /// One video's merged tokens when --video-max-tokens is not given (0: the server's).
    fn video_max_tokens(&self) -> usize {
        0
    }
    /// The image encoder always lives in the engine (only --vision dynamic).
    fn in_engine_vision(&self) -> bool {
        false
    }
    /// Metadata for encoders stored with the text tensors instead of vision/mmproj.
    fn vision_layers_key(&self) -> &'static str {
        ""
    }
    /// A trailing turn that states the reasoning effort ("{}" for its text).
    fn effort_turn(&self) -> &'static str {
        ""
    }
    /// Control tokens the reply parser reads by id, as the Detokenizer's marks.
    fn marked_controls(&self) -> &'static [&'static str] {
        &[]
    }
    /// Its thinking is a block of its reply: the grammar is told when it is off.
    fn thinks_in_blocks(&self) -> bool {
        false
    }
    /// A reply of messages: a forced call after an open text message first closes it.
    fn closes_message_for_call(&self) -> bool {
        false
    }
    /// Thinking off: a request's grammar is told, so its think tag never opens.
    fn grammar_bans_thinking(&self) -> bool {
        false
    }
    /// The template has a `minimal` level (else minimal is thinking off).
    fn minimal_effort(&self) -> bool {
        false
    }
    /// The template has a `none` level that still opens a short thinking block.
    fn none_effort(&self) -> bool {
        false
    }
    /// A system message after the first keeps its role (else it is sent as the user's).
    fn late_system(&self) -> bool {
        false
    }
    /// The parser's finish() takes `capped`: the token cap ended the output.
    fn capped_finish(&self) -> bool {
        false
    }
    fn caps(&self) -> Caps {
        Caps::default()
    }

    // ---- behaviour with base implementations ----

    /// What opens the answer after a forced thinking close (`answer_lead` by default; may vary with `tools`).
    fn answer_lead_for(&self, tools: Option<&[Value]>) -> String {
        let _ = tools;
        self.answer_lead().to_string()
    }

    /// The mark the Detokenizer writes for `tag`, one of `marked_controls`. Python's `LITERAL_TAGS[tag]` raises
    /// `KeyError` on an unknown tag; this panics, the counterpart of an uncaught one.
    fn control_mark(&self, tag: &str) -> String {
        literal_mark(tag)
            .map(|mark| mark.to_string())
            .unwrap_or_else(|| panic!("control_mark: {tag} is not a literal tag"))
    }

    /// The frontend's template kwargs as this model's template names them: `preserve_reasoning` (keep earlier
    /// turns' thinking in the prompt) becomes the template's own switch. The renamed key is appended last, as
    /// Python's `out.pop` + re-insert does.
    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        if !kwargs.contains_key("preserve_reasoning") {
            return kwargs.clone();
        }
        let mut out = kwargs.clone();
        if let Some(value) = out.shift_remove("preserve_reasoning") {
            out.insert("preserve_thinking".to_string(), value);
        }
        out
    }

    /// Template kwargs for a request's JSON response format (the chat path's shape; None for text): none, unless
    /// the model's prompt states the schema.
    fn format_kwargs(&self, response_format: &Value) -> Map<String, Value> {
        let _ = response_format;
        Map::new()
    }

    /// The frontend's reasoning level (low, medium, high, max or a number) as this model's template takes it:
    /// high and max become `xhigh`, everything else passes through — except an int (or a JSON bool, which Python's
    /// `isinstance(True, int)` admits), which raises.
    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        let is_int = level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some();
        if is_int {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                crate::qwen4::py_repr(level)
            ));
        }
        Ok(match level {
            Value::String(text) if text == "high" || text == "max" => Value::String("xhigh".to_string()),
            other => other.clone(),
        })
    }

    /// The prompt ids for one picture in place of its pad: by default its run of `rows` pads. The tokenizer
    /// is the service's encode view ([`crate::service_core::EncodeView`]), so a caller holding any
    /// `CoreTokenizer` — not only the concrete [`crate::tokenizer::Tokenizer`] — can expand its images.
    fn image_ids(&self, tok: &dyn crate::service_core::EncodeView, pad: u32, rows: usize) -> Vec<u32> {
        let _ = tok;
        vec![pad; rows]
    }

    /// Parse Chat Completions input for both generation and /apply-template: (messages, tools or None, template
    /// kwargs). The Python base's only implementation delegates to `frontend.openai_to_messages(req,
    /// self.late_system)`, so this does the same — the converter's tools list (`Option<Value>`) is bridged to
    /// `Option<Vec<Value>>`. A concrete dialect whose template needs a different conversion overrides it.
    fn openai_to_messages(&self, req: &Value) -> Result<(Vec<Value>, Option<Vec<Value>>, Value), String> {
        let (messages, tools, kwargs) = crate::frontend::openai_to_messages(req, self.late_system())?;
        let tools = tools.map(|v| v.as_array().cloned().unwrap_or_default());
        Ok((messages, tools, kwargs))
    }

    // ---- the reply parser (Python's `dialect.parser` / `dialect.parser_for_prompt`) ----

    /// The incremental reply parser for this model (Python's `dialect.parser(...)`). The default is the
    /// base [`OutputParser`]; the concrete dialects override it with their own parser type (Qwen4's,
    /// Glm's, …), which all implement [`Parser`]. `tools` is the offered tool schema list (each carrying a
    /// `name`); `None` where the request offers none.
    fn parser(&self, thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Box<dyn Parser> {
        Box::new(OutputParser::new(thinking, tools.unwrap_or(&[]), stream_tools))
    }

    /// Python's `dialect.parser_for_prompt(...)`: the parser for one rendered prompt. The default is
    /// [`Dialect::parser`]; gemma4 and museglimmer override it (they read the prompt and the grammar to decide
    /// whether a reply already opened its thinking, or whether it is a JSON answer).
    ///
    /// Python deviation: gemma4's `parser_for_prompt` also handles a raw ids prompt (it encodes `HEAD` and
    /// compares the ids' tail); the Rust gemma4 parser takes a [`PromptText`], so only the PromptText case
    /// rides along here.
    fn parser_for_prompt(
        &self,
        prompt: &PromptText,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        grammar: Option<&Value>,
    ) -> Box<dyn Parser> {
        let _ = (prompt, grammar);
        Dialect::parser(self, thinking, tools, stream_tools)
    }

    // ---- required (the base raises NotImplementedError, or every dialect overrides it) ----

    /// Texts that stay plain text inside a message, with the private-use mark standing for each while the prompt
    /// is rendered.
    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)>;

    /// The prompt text for a video in place of video_marker: per two-frame group its time (seconds) and its run of
    /// `rows` video pads.
    fn video_text(&self, times: &[f64], rows: usize) -> String;

    /// The text that opens a call to tool `name` (None: any tool), for a forced tool choice.
    fn forced_opening(&self, name: Option<&str>) -> String;
}

#[cfg(test)]
#[path = "../test/test_dialect.rs"]
mod tests;
