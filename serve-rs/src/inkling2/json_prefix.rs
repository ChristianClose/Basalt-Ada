#[allow(unused_imports)]
use super::*;

pub const HEADER: &str = "<|message_model|>";
pub const THINK: &str = "<|content_thinking|>";
pub const TEXT: &str = "<|content_text|>";
pub const TOOL_ERROR: &str = "<|content_tool_error|>";
pub const TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const END: &str = "<|end_message|>";
pub const END_TURN: &str = "<|content_model_end_sampling|>";
pub const IMAGE: &str = "<|content_image|>";
pub const IMAGE_PAD: &str = "<|unused_200054|>";

/// The dialect's own tokens: specials of its tokenizer and the literal tags it marks while a message renders.
pub const OWN_TOKENS: [&str; 16] = [
    "<|endoftext|>",
    "<|message_user|>",
    HEADER,
    "<|message_system|>",
    "<|message_tool|>",
    TEXT,
    IMAGE,
    END_TURN,
    THINK,
    END,
    TOOL_ERROR,
    "<|content_xml|>",
    "<|begin_of_text|>",
    TOOL_JSON,
    TOOL_TEXT,
    IMAGE_PAD,
];

/// The marks of the dialect's own tokens while a message is rendered.
pub const MARK0: u32 = 0xF2400;
/// The highest reasoning effort the template takes.
pub const MAX_EFFORT: f64 = 0.99;

/// A call object's own name, first key: `_NAME`. Python's `re.match` anchors at the start, so this is `^`-anchored.
pub(super) static NAME_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r#"^\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")"#).expect("compiles")
});
/// The `"args":` key of a call object: `_ARGS` (a search, not anchored).
pub(super) static ARGS_RE: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#""args"\s*:"#).expect("compiles"));

// ─── JsonPrefix (serve/output_parser.py:12-135) ──────────────────────────────────────────────────────────────────

/// The state of a [`JsonPrefix`] as it reads a JSON value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum JsonState {
    Value,
    FirstKey,
    FirstValue,
    Key,
    Colon,
    After,
    Str,
    Escape,
    Unicode,
    Word,
    End,
    Bad,
}

/// A JSON value read as it streams. `safe` is the byte offset of the longest prefix read so far that text appended
/// after it closes into valid JSON without inventing a key or a value, and `closer` is that text. A dangling key,
/// colon or comma and a number or literal not yet ended are not such points. The value's own end is the last point.
pub struct JsonPrefix {
    pub(super) stack: Vec<u8>, // the open containers, b'{' or b'['
    pub(super) state: JsonState,
    pub(super) key: bool,
    pub(super) word: String,
    pub(super) hex: u32,
    pub(super) pos: usize,
    /// The byte offset of the safe point.
    pub safe: usize,
    /// The text that closes the value at `safe`.
    pub closer: String,
}

pub(super) fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'+' | b'-')
}

impl JsonPrefix {
    pub fn new() -> Self {
        Self {
            stack: Vec::new(),
            state: JsonState::Value,
            key: false,
            word: String::new(),
            hex: 0,
            pos: 0,
            safe: 0,
            closer: String::new(),
        }
    }

    pub(super) fn mark(&mut self, at: usize, open_string: bool) {
        self.safe = at;
        let mut closer = String::new();
        if open_string {
            closer.push('"');
        }
        for &c in self.stack.iter().rev() {
            closer.push(if c == b'{' { '}' } else { ']' });
        }
        self.closer = closer;
    }

    pub(super) fn after_value(&mut self, at: usize) {
        self.state = if self.stack.is_empty() {
            JsonState::End
        } else {
            JsonState::After
        };
        self.mark(at, false);
    }

    /// Read `text` (the bytes fed since the last call); updates `safe`/`closer`.
    pub fn feed(&mut self, text: &str) {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let base = self.pos;
        let mut i = 0usize;
        self.pos += n;
        while i < n && self.state != JsonState::End && self.state != JsonState::Bad {
            let c = bytes[i];
            match self.state {
                JsonState::Str => {
                    let mut j = i;
                    while j < n && bytes[j] != b'"' && bytes[j] != b'\\' {
                        j += 1;
                    }
                    if j > i {
                        i = j;
                        if !self.key {
                            self.mark(base + i, true);
                        }
                    } else if c == b'"' {
                        i += 1;
                        if self.key {
                            self.state = JsonState::Colon;
                        } else {
                            self.after_value(base + i);
                        }
                    } else {
                        self.state = JsonState::Escape;
                        i += 1;
                    }
                }
                JsonState::Escape => {
                    i += 1;
                    if c == b'u' {
                        self.state = JsonState::Unicode;
                        self.hex = 0;
                    } else if !matches!(c, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                        self.state = JsonState::Bad;
                    } else {
                        self.state = JsonState::Str;
                        if !self.key {
                            self.mark(base + i, true);
                        }
                    }
                }
                JsonState::Unicode => {
                    if !c.is_ascii_hexdigit() {
                        self.state = JsonState::Bad;
                    } else {
                        i += 1;
                        self.hex += 1;
                        if self.hex == 4 {
                            self.state = JsonState::Str;
                            if !self.key {
                                self.mark(base + i, true);
                            }
                        }
                    }
                }
                JsonState::Word => {
                    let mut j = i;
                    while j < n && is_word_byte(bytes[j]) {
                        j += 1;
                    }
                    self.word.push_str(&text[i..j]);
                    i = j;
                    if i < n {
                        if serde_json::from_str::<Value>(&self.word).is_ok() {
                            self.after_value(base + i);
                        } else {
                            self.state = JsonState::Bad;
                        }
                    }
                }
                _ => {
                    // whitespace, then the structural states (value/first_value/first_key/key/colon/after)
                    if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
                        i += 1;
                        continue;
                    }
                    match self.state {
                        JsonState::Value | JsonState::FirstValue => {
                            if self.state == JsonState::FirstValue && c == b']' {
                                self.stack.pop();
                                self.after_value(base + i + 1);
                            } else if c == b'{' || c == b'[' {
                                self.stack.push(c);
                                self.state = if c == b'{' {
                                    JsonState::FirstKey
                                } else {
                                    JsonState::FirstValue
                                };
                                self.mark(base + i + 1, false);
                            } else if c == b'"' {
                                self.state = JsonState::Str;
                                self.key = false;
                                self.mark(base + i + 1, true);
                            } else if matches!(c, b'-' | b'0'..=b'9' | b't' | b'f' | b'n') {
                                self.state = JsonState::Word;
                                self.word.clear();
                                continue;
                            } else {
                                self.state = JsonState::Bad;
                            }
                            i += 1;
                        }
                        JsonState::FirstKey | JsonState::Key => {
                            if self.state == JsonState::FirstKey && c == b'}' {
                                self.stack.pop();
                                self.after_value(base + i + 1);
                            } else if c == b'"' {
                                self.state = JsonState::Str;
                                self.key = true;
                            } else {
                                self.state = JsonState::Bad;
                            }
                            i += 1;
                        }
                        JsonState::Colon => {
                            self.state = if c == b':' { JsonState::Value } else { JsonState::Bad };
                            i += 1;
                        }
                        _ => {
                            // after a value
                            let top = *self.stack.last().unwrap_or(&b'{');
                            if c == b',' {
                                self.state = if top == b'{' {
                                    JsonState::Key
                                } else {
                                    JsonState::Value
                                };
                            } else if c == (if top == b'{' { b'}' } else { b']' }) {
                                self.stack.pop();
                                self.after_value(base + i + 1);
                            } else {
                                self.state = JsonState::Bad;
                            }
                            i += 1;
                        }
                    }
                }
            }
        }
    }
}

// ─── the block structure of the model's text (_Blocks, serve/models/inkling2.py:35-274) ─────────────────────────
