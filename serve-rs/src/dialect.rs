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
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// The three required methods, trivially implemented — the concrete dialects replace these bodies.
    /// `openai_to_messages` is no longer stubbed: it is a defaulted method (it delegates to the frontend
    /// converter), so the fixtures inherit the real base behaviour.
    macro_rules! required_for_test {
        () => {
            fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
                super::literal_tags(controls)
            }
            fn video_text(&self, times: &[f64], rows: usize) -> String {
                let _ = (times, rows);
                String::new()
            }
            fn forced_opening(&self, name: Option<&str>) -> String {
                let _ = name;
                String::new()
            }
        };
    }

    /// A dialect that overrides nothing: every method must answer with the base class's default.
    struct Fixture;
    impl Dialect for Fixture {
        required_for_test!();
    }

    /// A dialect that overrides a few configuration values: the rest still come from the base.
    struct Overridden;
    impl Dialect for Overridden {
        required_for_test!();
        fn name(&self) -> &'static str {
            "overridden"
        }
        fn reasoning_close(&self) -> &'static str {
            "</think>"
        }
        fn marked_controls(&self) -> &'static [&'static str] {
            &["<think>", "</think>"]
        }
    }

    fn kv(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect()
    }

    // ---- chat_protocol ----

    #[test]
    fn the_pack_key_names_the_protocol() {
        let kv = kv(&[("tokenizer.chat_protocol", Value::String("qwen4".into()))]);
        assert_eq!(chat_protocol(&kv).as_deref(), Some("qwen4"));
    }

    #[test]
    fn without_the_key_the_pretokenizer_says() {
        let kv = kv(&[("tokenizer.ggml.pre", Value::String("qwen4".into()))]);
        assert_eq!(chat_protocol(&kv).as_deref(), Some("qwen4"));
    }

    #[test]
    fn an_unknown_or_absent_pretokenizer_is_no_protocol() {
        let kv = kv(&[("tokenizer.ggml.pre", Value::String("qwen35".into()))]);
        assert_eq!(chat_protocol(&kv), None);
        assert_eq!(chat_protocol(&Map::new()), None);
    }

    #[test]
    fn an_empty_key_falls_through_to_the_pretokenizer() {
        // Python's `or`: an empty-string key is falsy.
        let kv = kv(&[
            ("tokenizer.chat_protocol", Value::String(String::new())),
            ("tokenizer.ggml.pre", Value::String("qwen4".into())),
        ]);
        assert_eq!(chat_protocol(&kv).as_deref(), Some("qwen4"));
    }

    // ---- the literal tags ----

    #[test]
    fn literal_tags_are_the_ten_marks_longest_first() {
        let tags = literal_tags(&[]);
        assert_eq!(tags.len(), LITERAL_TAGS.len());
        let lengths: Vec<usize> = tags.iter().map(|(tag, _)| tag.len()).collect();
        let mut sorted = lengths.clone();
        sorted.sort_by(|a, b| b.cmp(a));
        assert_eq!(lengths, sorted, "longest first, like the tokenizer");
        assert!(tags.contains(&(
            "<think>".to_string(),
            "\u{F0E01}".to_string()
        )));
        assert!(tags.contains(&(
            "</tool_response>".to_string(),
            "\u{F0E0A}".to_string()
        )));
    }

    #[test]
    fn controls_are_marked_from_f0e10_in_order() {
        let tags = literal_tags(&["<|im_end|>".to_string(), "<|extra|>".to_string()]);
        assert!(tags.contains(&("<|im_end|>".to_string(), "\u{F0E10}".to_string())));
        assert!(tags.contains(&("<|extra|>".to_string(), "\u{F0E11}".to_string())));
        assert_eq!(tags.len(), 12);
    }

    #[test]
    fn a_control_that_is_already_a_literal_tag_keeps_its_mark() {
        // <|image_pad|> is a vision tag: no control mark is spent on it, so the next control takes F0E10.
        let tags = literal_tags(&["<|image_pad|>".to_string(), "<|im_end|>".to_string()]);
        assert!(tags.contains(&("<|image_pad|>".to_string(), "\u{F0E04}".to_string())));
        assert!(tags.contains(&("<|im_end|>".to_string(), "\u{F0E10}".to_string())));
        assert_eq!(tags.len(), 11);
    }

    #[test]
    fn a_repeated_control_collapses_to_one_entry_with_the_last_mark() {
        // Python's dict comprehension: one key, the last mark wins, but the enumerate index still advances.
        let tags = literal_tags(&[
            "<|x|>".to_string(),
            "<|y|>".to_string(),
            "<|x|>".to_string(),
        ]);
        let x_marks: Vec<&String> = tags
            .iter()
            .filter(|(tag, _)| tag == "<|x|>")
            .map(|(_, mark)| mark)
            .collect();
        assert_eq!(x_marks.len(), 1);
        assert_eq!(x_marks[0], "\u{F0E12}", "the third occurrence's mark");
        assert_eq!(tags.len(), 12, "ten literal tags + two distinct controls");
    }

    #[test]
    fn literal_marks_look_up_both_ways() {
        assert_eq!(literal_mark("<think>"), Some('\u{F0E01}'));
        assert_eq!(literal_mark("<tool_call>"), Some('\u{F0E08}'));
        assert_eq!(literal_mark("<|nope|>"), None);
        assert_eq!(think_mark('\u{F0E05}'), Some("<|vision_end|>"));
        assert_eq!(think_mark('\u{F0E10}'), None);
    }

    // ---- the base Dialect ----

    #[test]
    fn the_base_defaults_are_the_bases_class_attributes() {
        let d = Fixture;
        assert_eq!(d.name(), "");
        assert!(d.uses_template_source());
        assert!(d.stop_texts().is_empty());
        assert_eq!(d.reasoning_close(), "");
        assert_eq!(d.reasoning_wrap_up(), "");
        assert_eq!(d.answer_lead(), "");
        assert_eq!(d.reasoning_ban(), "");
        assert!(!d.forced_call_ends_reply());
        assert_eq!(d.nothink_lead(), "");
        assert_eq!(d.call_newlines(), 2);
        assert_eq!(d.image_pad(), "<|image_pad|>");
        assert_eq!(d.image_start(), "<|vision_start|>");
        assert_eq!(d.video_pad(), "");
        assert_eq!(d.video_marker(), "");
        assert_eq!(d.video_max_tokens(), 0);
        assert!(!d.in_engine_vision());
        assert_eq!(d.vision_layers_key(), "");
        assert_eq!(d.effort_turn(), "");
        assert!(d.marked_controls().is_empty());
        assert!(!d.thinks_in_blocks());
        assert!(!d.closes_message_for_call());
        assert!(!d.grammar_bans_thinking());
        assert!(!d.minimal_effort());
        assert!(!d.none_effort());
        assert!(!d.late_system());
        assert!(!d.capped_finish());
        assert_eq!(d.caps(), Caps::default());
        assert!(!d.caps().supports_tool_calls);
        assert!(!d.caps().supports_parallel_tool_calls);
        assert!(!d.caps().supports_reasoning_effort);
        assert!(!d.caps().supports_system_role);
        assert!(!d.caps().supports_preserve_reasoning);
    }

    #[test]
    fn a_dialect_overrides_only_what_it_differs_on() {
        let d = Overridden;
        assert_eq!(d.name(), "overridden");
        assert_eq!(d.reasoning_close(), "</think>");
        assert_eq!(d.marked_controls(), &["<think>", "</think>"]);
        // everything else still answers with the base default
        assert_eq!(d.image_pad(), "<|image_pad|>");
        assert_eq!(d.call_newlines(), 2);
        assert_eq!(d.control_mark("<think>"), "\u{F0E01}");
        assert_eq!(d.control_mark("</think>"), "\u{F0E02}");
    }

    #[test]
    fn answer_lead_for_is_the_answer_lead() {
        let d = Fixture;
        assert_eq!(d.answer_lead_for(None), "");
        assert_eq!(d.answer_lead_for(Some(&[])), "");
    }

    #[test]
    fn control_mark_renders_literal_marks_and_panics_otherwise() {
        let d = Fixture;
        assert_eq!(d.control_mark("<|vision_end|>"), "\u{F0E05}");
        let result = std::panic::catch_unwind(|| Fixture.control_mark("<|nope|>"));
        assert!(result.is_err(), "Python's LITERAL_TAGS[tag] raises KeyError");
    }

    #[test]
    fn template_kwargs_rename_preserve_reasoning_last() {
        let d = Fixture;
        let kwargs = kv(&[
            ("preserve_reasoning", Value::Bool(true)),
            ("keep", Value::Number(1.into())),
        ]);
        let out = d.template_kwargs(&kwargs);
        assert_eq!(out.get("preserve_thinking"), Some(&Value::Bool(true)));
        assert!(!out.contains_key("preserve_reasoning"));
        assert_eq!(out.get("keep"), Some(&Value::Number(1.into())));
        let keys: Vec<&str> = out.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["keep", "preserve_thinking"], "the renamed key is appended");
        // without the key it passes through untouched
        let plain = kv(&[("a", Value::Bool(false))]);
        assert_eq!(d.template_kwargs(&plain), plain);
    }

    #[test]
    fn format_kwargs_is_empty_by_default() {
        let d = Fixture;
        assert!(d.format_kwargs(&Value::Null).is_empty());
        let response = Value::Object(kv(&[("type", Value::String("json_schema".into()))]));
        assert!(d.format_kwargs(&response).is_empty());
    }

    #[test]
    fn effort_level_maps_high_and_max_to_xhigh() {
        let d = Fixture;
        for level in ["high", "max"] {
            assert_eq!(
                d.effort_level(&Value::String(level.into())).unwrap(),
                Value::String("xhigh".into()),
                "{level} becomes xhigh"
            );
        }
        for level in ["none", "minimal", "low", "medium"] {
            assert_eq!(
                d.effort_level(&Value::String(level.into())).unwrap(),
                Value::String(level.into()),
                "{level} passes through"
            );
        }
    }

    #[test]
    fn effort_level_rejects_ints_and_bools_like_python() {
        let d = Fixture;
        let err = d.effort_level(&Value::Number(5.into())).unwrap_err();
        assert_eq!(err, "unknown reasoning effort 5: use none, low, medium, high or max");
        // Python's isinstance(True, int) is true, so a bool raises too — repr'd as Python prints it.
        let err = d.effort_level(&Value::Bool(true)).unwrap_err();
        assert_eq!(err, "unknown reasoning effort True: use none, low, medium, high or max");
        // a float is not an int: it passes through unchanged
        let float = serde_json::from_str::<Value>("1.5").unwrap();
        assert_eq!(d.effort_level(&float).unwrap(), float);
    }

    #[test]
    fn image_ids_are_a_run_of_pads() {
        let mut vocab = HashMap::new();
        vocab.insert("a".to_string(), 0u32);
        let tok =
            crate::tokenizer::Tokenizer::from_full(vocab, vec![1], &[], "qwen35").expect("builds");
        let d = Fixture;
        assert_eq!(d.image_ids(&tok, 7, 3), vec![7, 7, 7]);
        assert_eq!(d.image_ids(&tok, 7, 0), Vec::<u32>::new());
    }

    #[test]
    fn the_base_openai_to_messages_delegates_to_the_frontend_converter() {
        let d = Fixture;
        let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
        let (messages, tools, kwargs) = d.openai_to_messages(&req).unwrap();
        let (expected_messages, expected_tools, expected_kwargs) =
            crate::frontend::openai_to_messages(&req, d.late_system()).unwrap();
        assert_eq!(messages, expected_messages);
        assert_eq!(tools, expected_tools.map(|v| v.as_array().cloned().unwrap_or_default()));
        assert_eq!(kwargs, expected_kwargs);

        // a request with tools returns the unwrapped tools as a list
        let req = serde_json::json!({"messages": [{"role": "user", "content": "hi"}],
                                     "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]});
        let (_, tools, _) = d.openai_to_messages(&req).unwrap();
        let tools = tools.unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["name"], serde_json::json!("f"));
    }

    /// The `Dialect::parser` wiring: every architecture's dialect produces its own reply parser, with
    /// Python's `isinstance(parser, OutputParser)` (`is_base`) and the parser's own initial state. Qwen and
    /// Qwen4 subclass OutputParser (`is_base` true); the other eight are standalone. The initial state is
    /// each parser's own constructor's: most open in "reasoning" when thinking, but Mistral5 ignores the
    /// thinking flag (starts "content"), Glimmer starts in "header", and Inkling2 in "between".
    #[test]
    fn every_dialect_produces_its_own_parser() {
        // (arch, protocol, is_base, state when thinking, state when plain).
        let cases: &[(&str, Option<&str>, bool, &str, &str)] = &[
            ("qwen35", None, true, "reasoning", "content"),
            ("qwen4exp", Some(crate::qwen4::QWEN4_PROTOCOL), true, "reasoning", "content"),
            ("glm5next", None, false, "reasoning", "content"),
            ("deepseek41", None, false, "reasoning", "content"),
            ("ernie55", None, false, "reasoning", "content"),
            ("gemma4", None, false, "reasoning", "content"),
            ("hy4flash", None, false, "reasoning", "content"),
            ("mistral5", None, false, "content", "content"),
            ("museglimmer", None, false, "header", "header"),
            ("inkling2", None, false, "between", "between"),
        ];
        for &(arch, protocol, base, thinking_state, plain_state) in cases {
            let dialect = dialect_for(Some(arch), None, protocol).unwrap();
            let thinking = dialect.parser(true, None, true);
            assert_eq!(thinking.is_base(), base, "{arch} is_base");
            assert_eq!(thinking.state(), thinking_state, "{arch} thinking state");
            assert_eq!(thinking.buf(), "", "{arch} initial buf");
            let plain = dialect.parser(false, None, true);
            assert_eq!(plain.state(), plain_state, "{arch} plain state");
            assert_eq!(plain.buf(), "", "{arch} initial buf");
        }
    }
}