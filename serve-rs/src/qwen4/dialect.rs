#[allow(unused_imports)]
use super::*;

/// Python's `QWEN4_PROTOCOL`: the value of the pack's `CHAT_PROTOCOL_KEY` that says its chat is
/// written in Qwen4's protocol.
pub const QWEN4_PROTOCOL: &str = "qwen4";

/// Python's `Qwen4Template`: renders messages with Qwen4's own encoder (it has no Jinja template),
/// taking the keyword arguments of that Jinja template: `enable_thinking`, `reasoning_effort`
/// (xhigh, high, low, off) and `preserve_thinking`. A request the encoder refuses is a 400.
pub struct Qwen4Template;

impl Qwen4Template {
    /// Python's `Qwen4Template.source`.
    pub const SOURCE: &'static str = "qwen4 encoder (serve/models/qwen4_encoding.py)";

    /// Python's `Qwen4Template.render`: the prompt alone (the first element of `render_spans`).
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Result<String, TemplateRequestError> {
        self.render_spans(
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
        )
        .map(|(prompt, _, _)| prompt)
    }

    /// Python's `Qwen4Template.render_spans`: `(prompt, plain, cuts)` — the encoder's segments
    /// joined, the character spans of its data segments (their control-token text is text) and the
    /// offsets between segments. Delegates to the [`render_spans`] bridge above.
    pub fn render_spans(
        &self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), TemplateRequestError> {
        render_spans(
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
        )
        .map_err(|message| TemplateRequestError { message })
    }
}

/// Python's `Qwen4`: `Qwen4-35B-A3B` — the same tool calls as Qwen3.5, thinking written compactly,
/// the effort in the system turn (xhigh, high, low or off) and the tool results in their own role.
///
/// In Python this subclasses `Qwen`; here it COMPOSES a [`crate::qwen::Qwen`] and delegates the
/// behaviour it inherits to it, the counterpart of Python's `super()` calls.
pub struct Qwen4 {
    pub(super) base: crate::qwen::Qwen,
}

impl Qwen4 {
    pub fn new() -> Self {
        Self {
            base: crate::qwen::Qwen::new(),
        }
    }

    /// Python's `Qwen4.template`: the model's own encoder has no Jinja source, so the supplied
    /// template is ignored.
    pub fn template(&self, _source: &str) -> Qwen4Template {
        Qwen4Template
    }

    /// Python's `Qwen4.parser`: the reference parser that reads the reply by control token.
    pub fn parser(&self, thinking: bool, tools: &[Value], stream_tools: bool) -> Qwen4Parser {
        Qwen4Parser::new(thinking, tools, stream_tools)
    }

    /// Python's `Qwen4.parser_for_prompt`: the parser starts where the prompt left off, so this is
    /// just [`Qwen4::parser`].
    pub fn parser_for_prompt(
        &self,
        prompt: &str,
        tokenizer: &crate::tokenizer::Tokenizer,
        thinking: bool,
        tools: &[Value],
        stream_tools: bool,
    ) -> Qwen4Parser {
        let _ = (prompt, tokenizer);
        self.parser(thinking, tools, stream_tools)
    }
}

impl Dialect for Qwen4 {
    /// Python's `Qwen4.parser`: the Qwen4 reply parser (an `OutputParser` subclass, so `is_base`).
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Qwen4Parser::new(thinking, tools.unwrap_or(&[]), stream_tools))
    }

    fn name(&self) -> &'static str {
        "qwen4"
    }

    fn uses_template_source(&self) -> bool {
        false
    }

    fn reasoning_close(&self) -> &'static str {
        "</think>"
    }

    fn reasoning_wrap_up(&self) -> &'static str {
        "\n\nI have thought about this long enough; time to give my answer.</think>"
    }

    fn effort_turn(&self) -> &'static str {
        ""
    }

    fn marked_controls(&self) -> &'static [&'static str] {
        &MARKED
    }

    fn video_max_tokens(&self) -> usize {
        // the video processor's own budget (video_preprocessor_config.json's longest_edge)
        12288
    }

    // ---- inherited from Qwen (Python's `super()`), delegated to the composed base ----

    fn stop_texts(&self) -> &'static [&'static str] {
        self.base.stop_texts()
    }

    fn video_pad(&self) -> &'static str {
        self.base.video_pad()
    }

    fn video_marker(&self) -> &'static str {
        self.base.video_marker()
    }

    fn grammar_bans_thinking(&self) -> bool {
        self.base.grammar_bans_thinking()
    }

    fn caps(&self) -> Caps {
        self.base.caps()
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        self.base.forced_opening(name)
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        self.base.literal_tags(controls)
    }

    // ---- Qwen4's own ----

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        // Qwen4's processor replaces only the marker's pad, so the template's own start and end
        // stay around the groups.
        format!(
            "<|vision_start|>{}<|vision_end|>",
            self.base.video_text(times, rows)
        )
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the encoder takes it: it knows xhigh, high and low, so medium is
        // high, its default.
        if level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some() {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(match level {
            Value::String(text) => match text.as_str() {
                "max" | "xhigh" => Value::String("xhigh".to_string()),
                "high" | "medium" => Value::String("high".to_string()),
                "low" => Value::String("low".to_string()),
                other => Value::String(other.to_string()),
            },
            other => other.clone(),
        })
    }
}

/// Python's `is_qwen4_template`: a template that writes thinking off as `<think></think>` (Qwen3.5's
/// writes it with newlines) is Qwen4's. A template that cannot render this is not Qwen4's either.
pub fn is_qwen4_template(source: &str) -> bool {
    let Ok(template) = ChatTemplate::new(source) else {
        return false;
    };
    let messages = serde_json::json!([ { "role": "user", "content": "x" } ]);
    let mut kwargs = serde_json::Map::new();
    kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
    let Ok(prompt) = template.render(&messages, None, true, &kwargs) else {
        return false;
    };
    prompt.ends_with("<think></think>")
}

// ─── Qwen4Parser (serve/models/qwen4.py) ─────────────────────────────────────────────

use crate::output_parser::{OutputParser, Parser, ParserState};
use crate::tool_calls::{hold_back, Event};

/// The control tokens the Qwen4 reference parser splits a reply on, read by id as the
/// Detokenizer's marks (Python's `MARKED`).
pub(super) const MARKED: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// `MARK[tag]` — the mark of a marked control token.
pub(super) fn mark_of(tag: &str) -> String {
    crate::dialect::literal_mark(tag)
        .map(|mark| mark.to_string())
        .unwrap_or_else(|| panic!("MARK: {tag} is not a literal tag"))
}

/// `TAG_OF[mark]` — the tag a control-token mark stands for.
pub(super) fn tag_of_mark(mark: &str) -> String {
    mark.chars()
        .next()
        .and_then(crate::dialect::think_mark)
        .unwrap_or(mark)
        .to_string()
}

/// `(mark, JSON-escaped mark, tag)` for every marked control — Python's `_MARK_PAIRS`. Every mark is a
/// non-ASCII private-use code point whose JSON escape starts with `\u`, so a plain ASCII token
/// without `\u` needs no replacement scan.
pub(super) static MARK_PAIRS: std::sync::LazyLock<Vec<(String, String, &'static str)>> =
    std::sync::LazyLock::new(|| {
        MARKED
            .iter()
            .map(|&tag| {
                let mark = mark_of(tag);
                let escaped = crate::output_parser::json_str_inner(&mark);
                (mark, escaped, tag)
            })
            .collect()
    });

/// Python's `_as_text` (serve/models/qwen4.py): `v` (a string, the JSON of one, or a call's
/// arguments) with each control mark back as its tag's text. Distinct from this module's
/// encoder-side [`as_text`] (a value as text), the port of qwen4_encoding.py's `_as_text`.
pub(super) fn restore_marks(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(restore_marks_str(s)),
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, x)| (restore_marks_str(k), restore_marks(x)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(restore_marks).collect()),
        other => other.clone(),
    }
}

/// The string half of [`restore_marks`]: the raw, JSON-escaped and both mark forms are each restored.
pub(super) fn restore_marks_str(v: &str) -> String {
    let pairs = &MARK_PAIRS;
    let mut out = v.to_string();
    if v.is_ascii() {
        if !v.contains("\\u") {
            return out;
        }
        for (_, escaped, tag) in pairs.iter() {
            if out.contains(escaped.as_str()) {
                out = out.replace(escaped.as_str(), tag);
            }
        }
    } else if !v.contains("\\u") {
        for (mark, _, tag) in pairs.iter() {
            if out.contains(mark.as_str()) {
                out = out.replace(mark.as_str(), tag);
            }
        }
    } else {
        for (mark, escaped, tag) in pairs.iter() {
            if out.contains(mark.as_str()) {
                out = out.replace(mark.as_str(), tag);
            }
            if out.contains(escaped.as_str()) {
                out = out.replace(escaped.as_str(), tag);
            }
        }
    }
    out
}

/// Python's `_event_text`: the event as the client reads it — a control token the reply holds as
/// text (a `<tool_call>` inside the thinking, a call that does not parse) is its tag's text.
pub(super) fn event_text(e: &mut Event) {
    if let Some(call) = &mut e.call {
        call.name = restore_marks_str(&call.name);
        let old = std::mem::take(&mut call.arguments);
        call.arguments = old
            .into_iter()
            .map(|(k, x)| (restore_marks_str(&k), restore_marks(&x)))
            .collect();
    }
    if !e.text.is_empty() {
        e.text = restore_marks_str(&e.text);
    }
}

/// The Qwen4 reply parser: a port of `serve/models/qwen4.py`'s `Qwen4Parser`. The reply as the
/// model's reference parser reads it, by control token: reasoning ends at the `</think>` token, the
/// answer and the text before a call are taken as written, and a call opens at the `<tool_call>`
/// token and ends at the next `</tool_call>` token. The same characters written as ordinary text are
/// text (a bare `<function=` too). Fed the Detokenizer's marks for those tokens.
///
/// Python expresses the subclass with `Qwen4Parser(frontend.OutputParser)`; Rust has no inheritance,
/// so the base's per-instance tag fields are set here and its one virtual method (`_hold`, the
/// orphan-close hold) is installed as a [`hold_hook`](OutputParser::hold_hook) the base consults.
pub struct Qwen4Parser {
    pub(super) base: OutputParser,
    /// `self.buf` starts with a call of the thinking whose close has not arrived.
    pub(super) holding: bool,
    /// The token cap ended the output: what would have followed a held call is unknown.
    pub(super) capped: bool,
    /// An orphan closing sequence after prose, only when the final tag is an actual control token.
    pub(super) orphan: String,
}

impl crate::output_parser::ReplyParserState for Qwen4Parser {
    fn state(&self) -> &'static str {
        match self.base.state {
            crate::output_parser::ParserState::Reasoning => "reasoning",
            crate::output_parser::ParserState::Content => "content",
            crate::output_parser::ParserState::Call => "call",
        }
    }
}

impl Qwen4Parser {
    /// A parser for a reply. `thinking`: the reply opens in the reasoning channel. `tools`: the
    /// offered tool schemas (each carrying its `name`). `stream_tools`: report a call's pieces as
    /// they are written.
    pub fn new(thinking: bool, tools: &[Value], stream_tools: bool) -> Self {
        let mut base = OutputParser::new(thinking, tools, stream_tools);
        // Python's class attributes: Qwen4 reads the tags as the Detokenizer's control marks.
        base.think_close = mark_of("</think>");
        base.call_open = mark_of("<tool_call>");
        base.call_close = mark_of("</tool_call>");
        base.trim_newlines = false;
        base.by_id = true;
        // Python's `_hold` is a virtual method Qwen4Parser overrides: an orphan closing sequence
        // after prose is held (its close has not arrived), and a partial opener or orphan is held
        // back so it is not mistaken for text.
        let orphan = format!("\n</parameter>\n</function>\n{}", base.call_close);
        let hook_orphan = orphan.clone();
        base.hold_hook = Some(Box::new(move |p: &OutputParser, text: &str, tags: &[&str]| -> usize {
            if !p.schemas.is_empty() && tags.len() == 1 && tags[0] == p.call_open.as_str() {
                let trimmed = text.trim_end_matches(|c| c == '\r' || c == '\n');
                if trimmed.ends_with(hook_orphan.as_str()) {
                    return hook_orphan.len() + text.len() - trimmed.len();
                }
                let mut extended: Vec<&str> = tags.to_vec();
                extended.push(hook_orphan.as_str());
                hold_back(text, extended.as_slice())
            } else {
                hold_back(text, tags)
            }
        }));
        Self {
            base,
            holding: false,
            capped: false,
            orphan,
        }
    }

    /// Feed the model's text delta; return the events it completes. `final_: true` on the last
    /// delta resolves every held tag.
    pub fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        // No tools are offered: keep native call openers as plain text in the active channel.
        let replaced;
        let delta = if self.base.schemas.is_empty() && delta.contains(self.base.call_open.as_str()) {
            let tag = tag_of_mark(&self.base.call_open);
            replaced = delta.replace(self.base.call_open.as_str(), &tag);
            replaced.as_str()
        } else {
            delta
        };
        if self.holding && !final_ && !delta.contains(self.base.call_close.as_str()) {
            self.base.call_parts.push(delta.to_string());
            return Vec::new();
        }
        self.holding = false;
        let mut out = if self.base.state == ParserState::Reasoning {
            self.feed_thinking(delta, final_)
        } else {
            self.base.feed(delta, final_)
        };
        out.iter_mut().for_each(event_text);
        out
    }

    /// End of generation: flush what is held. An orphan closing sequence after prose is dropped;
    /// an announced-but-unwritten call is left as content. `capped`: the token cap ended the output.
    pub fn finish(&mut self, capped: bool) -> Vec<Event> {
        self.capped = capped;
        self.base.flush_call_parts();
        if !self.base.schemas.is_empty()
            && !self.base.tracker.in_code(true)
            && !self.base.think_open
        {
            let buf = self.base.buf.clone();
            let trimmed = buf.trim_end_matches(|c| c == '\r' || c == '\n');
            if self.base.state == ParserState::Content && trimmed == self.orphan.as_str() {
                self.base.buf = String::new();
            } else if self.base.state == ParserState::Call
                && buf.trim().is_empty()
                && self.base.scall.is_none()
            {
                self.base.state = ParserState::Content;
                self.base.buf = String::new();
            }
        }
        let mut out = self.base.finish(capped);
        out.iter_mut().for_each(event_text);
        out
    }

    /// The base parser's thinking, given a call only once what follows it says the thinking ends
    /// there (Python's `_feed_thinking`). A call token the model writes inside its thinking, at the
    /// start of a line and outside code, is a call too when the thinking ends on it; a call the
    /// thinking goes on after is one the model was considering — thinking text.
    pub(super) fn feed_thinking(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        self.base.flush_call_parts();
        let mut text = std::mem::take(&mut self.base.buf);
        text.push_str(delta);
        self.base.buf = String::new();
        let mut out: Vec<Event> = Vec::new();
        loop {
            let at = text.find(self.base.call_open.as_str());
            let end = text.find(self.base.think_close.as_str());
            // Python: `if at < 0 or 0 <= end < at:` — no call opener, or the think close comes first.
            let feed_whole = match (at, end) {
                (None, _) => true,
                (Some(a), Some(e)) => e < a,
                (Some(_), None) => false,
            };
            if feed_whole {
                let mut more = self.base.feed(&text, final_);
                out.append(&mut more);
                return out;
            }
            let a = at.unwrap();
            // Python: `out += super().feed(text[:at])` — the thinking before the call opener.
            let mut more = self.base.feed(&text[..a], false);
            out.append(&mut more);
            text = text[a..].to_string();
            // A mention: the base parser reads the tag as text (a typed line or open code).
            if !self.base.tracker.line().trim().is_empty() || self.base.tracker.in_code(true) {
                let open = self.base.call_open.clone();
                let mut more = self.base.feed(&open, false);
                out.append(&mut more);
                text = text[open.len()..].to_string();
                continue;
            }
            // Scan the calls the thinking holds, until one is followed by something other than
            // whitespace, another call, or the think close.
            let mut stop = 0usize;
            let mut rest = text.clone();
            while rest.starts_with(self.base.call_open.as_str()) {
                let close = text[stop..]
                    .find(self.base.call_close.as_str())
                    .map(|p| stop + p);
                let c = match close {
                    None => {
                        if final_ {
                            // Cut inside a call: the base parser settles it.
                            let mut more = self.base.feed(&text, true);
                            out.append(&mut more);
                            return out;
                        }
                        self.base.buf = text.clone();
                        self.holding = true;
                        return out;
                    }
                    Some(c) => c,
                };
                stop = c + self.base.call_close.len();
                rest = text[stop..].trim_start().to_string();
            }
            if rest.is_empty() && !final_ {
                self.base.buf = text.clone();
                return out;
            }
            if rest.starts_with(self.base.think_close.as_str()) || (rest.is_empty() && !self.capped) {
                let mut more = self.base.feed(&text, final_);
                out.append(&mut more);
                return out;
            }
            // The thinking ends on this call: it is a real call, and the text before it is reasoning.
            let evt = self.base.reasoning(&text[..stop]);
            out.push(evt);
            text = text[stop..].to_string();
        }
    }
}

/// Python's `Qwen4Parser` subclasses `OutputParser` (`isinstance(parser, OutputParser)` is true),
/// so `is_base` is true. Its `ReplyParserState` already lives above (delegating to `base`).
impl Parser for Qwen4Parser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // The inherent `feed`'s `final_` flag: a live stream feed is never final. Inherent methods
        // shadow trait methods of the same name, so this is the inherent two-argument `feed`.
        self.feed(delta, false)
    }
    fn finish(&mut self, capped: bool) -> Vec<Event> {
        self.finish(capped)
    }
    fn buf(&self) -> &str {
        &self.base.buf
    }
    fn is_base(&self) -> bool {
        // Python: `isinstance(Qwen4Parser(...), OutputParser)` — it is a subclass.
        true
    }
    fn ends_in_quote(&self) -> bool {
        // Qwen4Parser inherits OutputParser's tracker (Python's subclass), so the quote check
        // reads the base's tracker.
        crate::output_parser::ends_in_a_quote(&self.base.tracker)
    }
}
