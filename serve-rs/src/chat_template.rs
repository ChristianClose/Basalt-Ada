//! The model's chat template, rendered the way Hugging Face's `apply_chat_template` does.
//!
//! Python (`serve/frontend.py`'s `ChatTemplate`) renders the model's Jinja template with
//! `jinja2.sandbox.ImmutableSandboxedEnvironment` (`trim_blocks` + `lstrip_blocks`, the `loopcontrols`
//! extension, a `{% generation %}` block extension, a `tojson` filter bound to
//! `json.dumps(..., ensure_ascii=False)` and a `raise_exception` global). The Rust counterpart is
//! `minijinja` (a Jinja2-compatible engine) with the `loop_controls` feature: `tojson` is a faithful
//! `json.dumps` — its `ensure_ascii`, `indent`, `separators` and `sort_keys` keyword arguments are all
//! honoured — and `raise_exception` is a function that fails the render with a
//! [`TemplateRequestError`].
//!
//! Python→Rust correspondence:
//! - Python's `TemplateRequestError(TemplateError, ValueError)` → [`TemplateRequestError`], a
//!   `std::error::Error` whose message becomes the client's 400 body (Python's ValueError is a 400).
//! - The message/tool/kwargs values cross into the template as `serde_json::Value`s (the frontend
//!   converter's output) and minijinja deserializes them with key order preserved (the `preserve_order`
//!   feature), matching Python's ordered dicts.
//! - Python's `{% generation %}` block extension (it renders its body as-is) has no minijinja equivalent (no custom
//!   block-tag API), so [`re_express_generation`] re-writes each `{% generation %}`/`{% endgeneration %}` as an
//!   always-true `if`/`endif`, carrying the whitespace-control markers across; the body then renders unchanged, as in
//!   Python. The museglimmer template is the one user.
#![allow(dead_code)] // TODO(p5-dialects + p4-router-service): the concrete dialects and the service render through it.

use std::sync::Arc;
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value as MjValue};
use serde_json::{Map, Value};

/// The template refused the messages; the client gets a 400 with this message (Python's
/// `TemplateRequestError`, a `ValueError`).
#[derive(Debug)]
pub struct TemplateRequestError {
    pub message: String,
}

impl std::fmt::Display for TemplateRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TemplateRequestError {}

struct ChatTemplateInner {
    env: Environment<'static>,
    /// The template's Jinja source (Python's `ChatTemplate.source`): what the console's `/props`
    /// reports as the model's `chat_template`.
    source: String,
}

/// The model's chat template. Python's `ChatTemplate`.
#[derive(Clone)]
pub struct ChatTemplate(Arc<ChatTemplateInner>);

/// Python's `tojson` filter (serve/frontend.py:64):
/// `json.dumps(x, ensure_ascii=…, indent=…, separators=…, sort_keys=…)`. Each keyword argument is
/// read with Python's own default and the dump reproduces `json.dumps` exactly — its
/// `ensure_ascii` escaping, `indent` pretty-printing, `separators` and `sort_keys`. A keyword this
/// filter does not know is a render error, the way Python's `TypeError` would be.
fn tojson(value: MjValue, kwargs: Kwargs) -> Result<String, Error> {
    let json = serde_json::to_value(&value).unwrap_or(Value::Null);
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    let indent_kwarg: Option<MjValue> = kwargs.get("indent")?;
    let separators: Option<MjValue> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    let indent = indent_kwarg.and_then(|v| v.as_i64());

    // Python's default separators are `(', ', ': ')` with no indent and `(',', ': ')` with one.
    let (item_sep, key_sep) = match separators {
        Some(value) => {
            let mut items = value.try_iter().map_err(|_| invalid_separators())?;
            let item = items.next().and_then(|v| v.as_str().map(String::from));
            let key = items.next().and_then(|v| v.as_str().map(String::from));
            match (item, key) {
                (Some(item), Some(key)) => (item, key),
                _ => return Err(invalid_separators()),
            }
        }
        None => (
            if indent.is_some() { "," } else { ", " }.to_string(),
            ": ".to_string(),
        ),
    };

    let mut out = String::new();
    dumps_into(
        &mut out,
        &json,
        ensure_ascii.unwrap_or(false),
        indent,
        &item_sep,
        &key_sep,
        sort_keys.unwrap_or(false),
        0,
    );
    Ok(out)
}

fn invalid_separators() -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        "tojson(separators=…) needs an (item, key) pair of strings",
    )
}

/// `json.dumps`'s writer: `indent` is None for the compact form or the spaces per level, and the
/// separators and `sort_keys` are Python's already-resolved values.
fn dumps_into(
    out: &mut String,
    value: &Value,
    ensure_ascii: bool,
    indent: Option<i64>,
    item_sep: &str,
    key_sep: &str,
    sort_keys: bool,
    level: usize,
) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => out.push_str(&dumps_string(s, ensure_ascii)),
        Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (at, item) in items.iter().enumerate() {
                if at > 0 {
                    out.push_str(item_sep);
                }
                out.push_str(&break_line(indent, level + 1));
                dumps_into(out, item, ensure_ascii, indent, item_sep, key_sep, sort_keys, level + 1);
            }
            out.push_str(&break_line(indent, level));
            out.push(']');
        }
        Value::Object(obj) => {
            if obj.is_empty() {
                out.push_str("{}");
                return;
            }
            let mut entries: Vec<(&String, &Value)> = obj.iter().collect();
            if sort_keys {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (at, (k, v)) in entries.iter().enumerate() {
                if at > 0 {
                    out.push_str(item_sep);
                }
                out.push_str(&break_line(indent, level + 1));
                out.push_str(&dumps_string(k, ensure_ascii));
                out.push_str(key_sep);
                dumps_into(out, v, ensure_ascii, indent, item_sep, key_sep, sort_keys, level + 1);
            }
            out.push_str(&break_line(indent, level));
            out.push('}');
        }
    }
}

/// The newline and indentation before an item at `level`; nothing in the compact form.
fn break_line(indent: Option<i64>, level: usize) -> String {
    match indent {
        Some(width) if width > 0 => format!("\n{}", " ".repeat((width * level as i64) as usize)),
        Some(_) => "\n".to_string(),
        None => String::new(),
    }
}

/// A JSON string. Without `ensure_ascii` the non-ASCII stays UTF-8 — serde_json's escaping, which
/// is what `qwen4::py_json_dump` already produces and the request ground truth pins. With it, every
/// code point outside printable ASCII becomes `\uXXXX` (a surrogate pair above the BMP), exactly
/// Python's `ensure_ascii=True`.
fn dumps_string(s: &str, ensure_ascii: bool) -> String {
    if !ensure_ascii {
        return serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""));
    }
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        let cp = c as u32;
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ if cp < 0x20 || cp > 0x7e => {
                if cp <= 0xFFFF {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    let x = cp - 0x10000;
                    out.push_str(&format!(
                        "\\u{:04x}\\u{:04x}",
                        0xD800 + (x >> 10),
                        0xDC00 + (x & 0x3FF)
                    ));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Python's `json.dumps(value, ensure_ascii=False, sort_keys=sort_keys)` in the compact form: ernie55's
/// renderer writes its tool list and non-string tool-call argument values with it.
pub fn py_json_dumps(value: &Value, sort_keys: bool) -> String {
    let mut out = String::new();
    // json.dumps with no indent: the default separators are `", "` between items and `": "` after keys.
    dumps_into(&mut out, value, false, None, ", ", ": ", sort_keys, 0);
    out
}

/// Recover the message a failed render carried, from a minijinja error. `raise_exception` puts the
/// refusal message in the error's detail; minijinja keeps it when the function error propagates.
fn request_error(e: minijinja::Error) -> TemplateRequestError {
    if let Some(detail) = e.detail() {
        return TemplateRequestError { message: detail.to_string() };
    }
    TemplateRequestError { message: e.to_string() }
}

/// Re-express transformers' `{% generation %}` block (which renders its body as-is; it only marks tokens for training
/// masks) as an always-true `if`/`endif`, carrying each tag's whitespace-control markers (`{%-` / `-%}`) across so the
/// body renders exactly as Python's block extension does. minijinja has no custom block-tag API to register instead.
fn re_express_generation(source: &str) -> String {
    static OPEN: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\{(%-?)\s*generation\s*(-?)%\}").unwrap()
    });
    static CLOSE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"\{(%-?)\s*endgeneration\s*(-?)%\}").unwrap()
    });
    let opened = OPEN.replace_all(source, |c: &regex::Captures| {
        format!("{}{} if true {}{}", "{", &c[1], &c[2], "%}")
    });
    CLOSE
        .replace_all(&opened, |c: &regex::Captures| {
            format!("{}{} endif {}{}", "{", &c[1], &c[2], "%}")
        })
        .into_owned()
}

impl ChatTemplate {
    /// Python's `ChatTemplate.from_file`.
    pub fn from_file(path: &str) -> Result<Self, TemplateRequestError> {
        let source = std::fs::read_to_string(path)
            .map_err(|e| TemplateRequestError { message: e.to_string() })?;
        Self::new(&source)
    }

    /// Python's `ChatTemplate.__init__`: the sandboxed environment with the template's settings.
    pub fn new(source: &str) -> Result<Self, TemplateRequestError> {
        let mut env = Environment::new();
        // trim_blocks + lstrip_blocks live in minijinja's SyntaxConfig, not on the environment.
        let syntax = env
            .syntax()
            .to_builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(request_error)?;
        env.set_syntax(syntax);
        env.add_filter("tojson", tojson);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<(), Error> {
                // There is no custom ErrorKind, but the detail is what carries the message.
                Err(Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        // Jinja2 exposes Python's string and dict methods; minijinja only has the matching
        // filters. The templates call `content.startswith(...)` / `content.endswith(...)`
        // (chat_template.jinja's tool_response detection), `content.split(sep)` /
        // `content.strip()` / `some_dict.items()` (glm5next_chat_template.jinja) and
        // `message.get('field')` (gemma4_chat_template.jinja reads each message's optional fields
        // through dict.get), so route each method to its filter or equivalent — anything else
        // falls through to minijinja's normal "unknown method" error, like Python's AttributeError.
        env.set_unknown_method_callback(|state, value, method, args| {
            match (value.kind(), method) {
                (ValueKind::String, "startswith") | (ValueKind::String, "endswith") => {
                    if let (Some(text), Some(arg)) =
                        (value.as_str(), args.first().and_then(|v| v.as_str()))
                    {
                        let hit = if method == "startswith" {
                            text.starts_with(arg)
                        } else {
                            text.ends_with(arg)
                        };
                        return Ok(MjValue::from(hit));
                    }
                }
                (ValueKind::String, "strip") => {
                    // Python's str.strip(): no argument trims whitespace, an argument trims that
                    // set of characters from both ends.
                    if let Some(text) = value.as_str() {
                        let trimmed = match args.first().and_then(|v| v.as_str()) {
                            Some(chars) => text.trim_matches(|c: char| chars.contains(c)),
                            None => text.trim(),
                        };
                        return Ok(MjValue::from(trimmed));
                    }
                }
                (ValueKind::String, "split") => {
                    // Python's str.split(sep): the `split` filter is the same literal split and
                    // materialises a sequence, so the template's [0] / [-1] indexing works.
                    let mut filter_args = vec![value.clone()];
                    if let Some(arg) = args.first() {
                        filter_args.push(arg.clone());
                    }
                    return state.apply_filter("split", &filter_args);
                }
                (ValueKind::Map, "items") => {
                    // Python's dict.items(): the `items` filter yields the (key, value) pairs.
                    return state.apply_filter("items", std::slice::from_ref(&value));
                }
                (ValueKind::Map, "get") => {
                    // Python's dict.get(key[, default]): the value stored under `key`, or
                    // `default` when the key is absent (Python's None with no default). Message
                    // values arrive as JSON, so a stored value is never minijinja's Undefined —
                    // a JSON null deserialises to None — hence get_item's Undefined means the key
                    // is absent, and both an absent key and a null value then yield Python's None.
                    let key = match args.first() {
                        Some(key) => key,
                        None => {
                            return Err(Error::new(
                                ErrorKind::InvalidOperation,
                                "dict.get() needs a key",
                            ))
                        }
                    };
                    return match value.get_item(key).ok().filter(|v| !v.is_undefined()) {
                        Some(found) => Ok(found),
                        None => match args.get(1) {
                            Some(default) => Ok(default.clone()),
                            None => Ok(MjValue::from(())),
                        },
                    };
                }
                (ValueKind::String, "format") => {
                    // Python's str.format(*args): each `{}` takes the next argument in turn
                    // (auto-numbering); `{{` and `}}` are literal braces. The repo's templates
                    // use only the bare `{}` form (one token-suffix argument — hy4flash's
                    // `'<｜hy_start{}｜>'.format(HYTK)`); minijinja's `format` filter is
                    // printf-style, so this is implemented here rather than delegated.
                    if let Some(fmt) = value.as_str() {
                        let mut out = String::with_capacity(fmt.len());
                        let mut it = fmt.char_indices().peekable();
                        let mut next = 0usize;
                        while let Some((_, c)) = it.next() {
                            match (c, it.peek().map(|&(_, d)| d)) {
                                ('{', Some('{')) => {
                                    it.next();
                                    out.push('{');
                                }
                                ('}', Some('}')) => {
                                    it.next();
                                    out.push('}');
                                }
                                ('{', Some('}')) => {
                                    it.next();
                                    let arg = args
                                        .get(next)
                                        .and_then(|v| v.as_str())
                                        .unwrap_or_default();
                                    next += 1;
                                    out.push_str(arg);
                                }
                                _ => out.push(c),
                            }
                        }
                        return Ok(MjValue::from(out));
                    }
                }
                _ => {}
            }
            Err(Error::from(ErrorKind::UnknownMethod))
        });
        env.add_template_owned("chat".to_string(), re_express_generation(source))
            .map_err(request_error)?;
        Ok(Self(Arc::new(ChatTemplateInner {
            env,
            source: source.to_string(),
        })))
    }

    /// The template's source text (Python's `ChatTemplate.source`), which the console's `/props`
    /// reports as the model's `chat_template`.
    pub fn source(&self) -> &str {
        &self.0.source
    }

    /// Python's `ChatTemplate.render`: `(messages, tools, add_generation_prompt, **kwargs)`.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        self.render_inner(MessagesRef::Val(messages), tools, add_generation_prompt, kwargs)
    }

    /// Like [`ChatTemplate::render`], borrowing a `&[Value]` slice directly without cloning into `Value::Array`.
    pub fn render_slice(
        &self,
        messages: &[Value],
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        self.render_inner(MessagesRef::Slice(messages), tools, add_generation_prompt, kwargs)
    }

    fn render_inner(
        &self,
        messages: MessagesRef<'_>,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        struct SliceDe<'a>(&'a [Value]);
        impl<'de> serde::Deserializer<'de> for SliceDe<'de> {
            type Error = serde_json::Error;
            fn deserialize_any<V: serde::de::Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, Self::Error> {
                visitor.visit_seq(serde::de::value::SeqDeserializer::new(self.0.iter()))
            }
            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }
        struct CtxMap<'a> {
            step: usize,
            messages: MessagesRef<'a>,
            tools: &'a Value,
            add_generation_prompt: bool,
            kwargs: serde_json::map::Iter<'a>,
            cur_val: Option<&'a Value>,
        }
        impl<'de> serde::de::MapAccess<'de> for CtxMap<'de> {
            type Error = serde_json::Error;
            fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: K,
            ) -> Result<Option<K::Value>, Self::Error> {
                use serde::de::IntoDeserializer;
                let key = match self.step {
                    0 => {
                        self.step = 1;
                        self.cur_val = None;
                        "messages"
                    }
                    1 => {
                        self.step = 2;
                        self.cur_val = Some(self.tools);
                        "tools"
                    }
                    2 => {
                        self.step = 3;
                        self.cur_val = None;
                        "add_generation_prompt"
                    }
                    _ => match self.kwargs.next() {
                        Some((k, v)) => {
                            self.cur_val = Some(v);
                            k.as_str()
                        }
                        None => return Ok(None),
                    },
                };
                seed.deserialize(key.into_deserializer()).map(Some)
            }
            fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
                &mut self,
                seed: V,
            ) -> Result<V::Value, Self::Error> {
                use serde::de::IntoDeserializer;
                if self.step == 1 {
                    return match self.messages {
                        MessagesRef::Val(v) => seed.deserialize(v),
                        MessagesRef::Slice(s) => seed.deserialize(SliceDe(s)),
                    };
                }
                match self.cur_val.take() {
                    Some(v) => seed.deserialize(v),
                    None => seed.deserialize(self.add_generation_prompt.into_deserializer()),
                }
            }
        }
        struct CtxDe<'a> {
            messages: MessagesRef<'a>,
            tools: &'a Value,
            add_generation_prompt: bool,
            kwargs: &'a Map<String, Value>,
        }
        impl<'de> serde::Deserializer<'de> for CtxDe<'de> {
            type Error = serde_json::Error;
            fn deserialize_any<V: serde::de::Visitor<'de>>(
                self,
                visitor: V,
            ) -> Result<V::Value, Self::Error> {
                visitor.visit_map(CtxMap {
                    step: 0,
                    messages: self.messages,
                    tools: self.tools,
                    add_generation_prompt: self.add_generation_prompt,
                    kwargs: self.kwargs.iter(),
                    cur_val: None,
                })
            }
            serde::forward_to_deserialize_any! {
                bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
                bytes byte_buf option unit unit_struct newtype_struct seq tuple
                tuple_struct map struct enum identifier ignored_any
            }
        }
        let null = Value::Null;
        let ctx = <MjValue as serde::Deserialize>::deserialize(CtxDe {
            messages,
            tools: tools.unwrap_or(&null),
            add_generation_prompt,
            kwargs,
        })
        .map_err(|e| TemplateRequestError {
            message: format!("the context does not convert: {e}"),
        })?;
        let template = self
            .0
            .env
            .get_template("chat")
            .map_err(request_error)?;
        template.render(ctx).map_err(request_error)
    }
}

#[derive(Copy, Clone)]
enum MessagesRef<'a> {
    Val(&'a Value),
    Slice(&'a [Value]),
}

#[cfg(test)]
#[path = "../test/test_chat_template.rs"]
mod tests;
