//! Tokenizer helpers: stop strings, the byte tokenizer, and the streaming detokenizer.
//!
//! Mirrors `serve/util/text.py`. This module ports `StopMatcher` (cuts a stream at the first stop
//! string, holding back only a tail that could still start one), `stop_strings`,
//! `valid_think_close`/`valid_think_close_seq`, `ByteTokenizer` (the no-pack test tokenizer) and
//! `Detokenizer` (constant-time incremental decode over an incremental UTF-8 decoder).
//! `control_literals` is blocked on the tokenizer's unported encode side (`tools/tokenizer.py`'s
//! BPE merges: `control_tokens`/`special_tokens`/`encode`).
#![allow(dead_code)] // TODO(p4-handler): service.py / service_raw.py / handler_chat.py are the consumers.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde_json::Value;
use crate::tokenizer::{Tokenizer, Utf8Tail};

/// OpenAI's `stop` limit. Python's `OPENAI_MAX_STOP`.
pub const OPENAI_MAX_STOP: usize = 4;

/// The request's stop strings (OpenAI `stop` or Anthropic `stop_sequences`), empties dropped. Python's
/// `stop_strings`. The `Err` message is what the handler turns into a 400. `stop` wins over
/// `stop_sequences` when both are present; a JSON null counts as absent.
pub fn stop_strings(req: Option<&Value>) -> Result<Vec<String>, String> {
    let req = match req {
        Some(v) => v,
        None => return Ok(vec![]),
    };
    if let Some(stop_val) = req.get("stop").filter(|v| !v.is_null()) {
        // A bare string is a one-element list.
        if let Some(s) = stop_val.as_str() {
            return Ok(if s.is_empty() { vec![] } else { vec![s.to_string()] });
        }
        let arr = match stop_val.as_array() {
            Some(a) => a,
            None => return Err("stop must be a string or a list of strings".to_string()),
        };
        if !arr.iter().all(|x| x.is_string()) {
            return Err("stop must be a string or a list of strings".to_string());
        }
        if arr.len() > OPENAI_MAX_STOP {
            return Err(format!("stop takes at most {OPENAI_MAX_STOP} strings"));
        }
        return Ok(nonempty_strings(arr));
    }
    if let Some(seq_val) = req.get("stop_sequences").filter(|v| !v.is_null()) {
        let arr = match seq_val.as_array() {
            Some(a) => a,
            None => return Err("stop_sequences must be a list of strings".to_string()),
        };
        if !arr.iter().all(|x| x.is_string()) {
            return Err("stop_sequences must be a list of strings".to_string());
        }
        return Ok(nonempty_strings(arr));
    }
    Ok(vec![])
}

/// The string entries of `vals`, empties dropped.
fn nonempty_strings(vals: &[Value]) -> Vec<String> {
    vals.iter()
        .filter_map(|x| x.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

/// The engine stores the closing token IDs as int32_t. Python's `THINK_CLOSE_MAX`.
pub const THINK_CLOSE_MAX: i64 = (1 << 31) - 1;

/// True when `value` is a whole number in `-1..=THINK_CLOSE_MAX`. Python's `valid_think_close`. A JSON
/// bool is not a number here, so it is excluded just as Python's `not isinstance(value, bool)` excludes
/// a Python bool.
pub fn valid_think_close(value: &Value) -> bool {
    let n = match value.as_f64() {
        Some(f) => f,
        None => return false,
    };
    n >= -1.0 && n <= THINK_CLOSE_MAX as f64 && n == n.trunc()
}

/// True when `value` is 1 to 4 comma-separated token ids, each 1 to 10 digits and at most
/// `THINK_CLOSE_MAX`. Python's `valid_think_close_seq` (its `re.fullmatch` is reproduced by the split
/// and per-group checks).
pub fn valid_think_close_seq(value: &Value) -> bool {
    let s = match value.as_str() {
        Some(s) => s,
        None => return false,
    };
    let parts: Vec<&str> = s.split(',').collect();
    if parts.is_empty() || parts.len() > 4 {
        return false;
    }
    for p in &parts {
        if p.is_empty() || p.len() > 10 || !p.chars().all(|c| c.is_ascii_digit()) {
            return false;
        }
        let tok = match p.parse::<i64>() {
            Ok(tok) => tok,
            Err(_) => return false,
        };
        if tok > THINK_CLOSE_MAX {
            return false;
        }
    }
    true
}

/// Cuts text at the first stop string, holding back only a tail that could start one. Python's
/// `StopMatcher`.
///
/// A match is the earliest position at which any stop occurs; on a tie the first stop in order wins. The
/// hold-back is the longest proper prefix of any stop that the buffered text ends with, so a stop split
/// across chunks is still caught.
pub struct StopMatcher {
    /// The unique stops, in order.
    stops: Vec<String>,
    /// Text held back because it could start a stop.
    held: String,
    /// The stop string that was hit, once one is.
    hit: Option<String>,
    /// Proper prefixes of the stops, bucketed by their last character, longest first.
    prefixes: HashMap<char, Vec<String>>,
}

impl StopMatcher {
    /// A matcher for `stops`. Duplicates are dropped (first occurrence kept). Python's `StopMatcher.__init__`.
    pub fn new<S: AsRef<str>>(stops: &[S]) -> Self {
        let mut seen = HashSet::new();
        let mut unique: Vec<String> = Vec::new();
        for s in stops {
            let s = s.as_ref().to_string();
            if seen.insert(s.clone()) {
                unique.push(s);
            }
        }
        let mut buckets: HashMap<char, BTreeSet<String>> = HashMap::new();
        for s in &unique {
            let chars: Vec<char> = s.chars().collect();
            for k in 1..chars.len() {
                let p: String = chars[..k].iter().collect();
                let last = chars[k - 1];
                buckets.entry(last).or_default().insert(p);
            }
        }
        let prefixes: HashMap<char, Vec<String>> = buckets
            .into_iter()
            .map(|(ch, set)| {
                let mut v: Vec<String> = set.into_iter().collect();
                v.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()));
                (ch, v)
            })
            .collect();
        Self {
            stops: unique,
            held: String::new(),
            hit: None,
            prefixes,
        }
    }

    /// The stop string that was hit, or None. Python's `StopMatcher.hit`.
    pub fn hit(&self) -> Option<&str> {
        self.hit.as_deref()
    }

    /// Return the text safe to send; after a match `hit` is the stop string and nothing more comes. Python's
    /// `StopMatcher.push`.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let mut buf = std::mem::take(&mut self.held);
        buf.push_str(text);
        // The earliest stop occurrence; on a tie the first stop in order wins.
        let mut first: Option<(usize, usize)> = None; // (byte index, stop index)
        for (idx, s) in self.stops.iter().enumerate() {
            if let Some(i) = buf.find(s.as_str()) {
                match first {
                    None => first = Some((i, idx)),
                    Some((fi, _)) if i < fi => first = Some((i, idx)),
                    _ => {}
                }
            }
        }
        if let Some((start, idx)) = first {
            self.held = String::new();
            self.hit = Some(self.stops[idx].clone());
            return buf[..start].to_string();
        }
        // Hold back the longest tail that could start a stop.
        if !buf.is_empty() {
            if let Some(last) = buf.chars().next_back() {
                if let Some(bucket) = self.prefixes.get(&last) {
                    for p in bucket {
                        if buf.ends_with(p.as_str()) {
                            let cut = buf.len() - p.len();
                            self.held = buf[cut..].to_string();
                            return buf[..cut].to_string();
                        }
                    }
                }
            }
        }
        self.held = String::new();
        buf
    }

    /// Release whatever is held back. Python's `StopMatcher.flush`.
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// The text held back because it could start a stop (Python's `StopMatcher.held`).
    pub fn held(&self) -> &str {
        &self.held
    }
}

/// A tiny stand-in tokenizer for tests without a model pack: one id per UTF-8 byte, specials as ids
/// >= 256. Python's `ByteTokenizer`.
#[derive(Clone, Copy)]
pub struct ByteTokenizer;

/// One id per UTF-8 byte; a special becomes the id `256 + k` when it is parsed (`parse_special`) and its
/// position is not inside a `plain` range, otherwise the character's UTF-8 bytes. `specials` are the special
/// tokens; special `k` is the id `256 + k`. Shared by [`ByteTokenizer`] and a dialect's test tokenizer (a byte
/// tokenizer with the dialect's own specials). Python's `ByteTokenizer.encode`.
pub fn byte_encode(text: &str, parse_special: bool, plain: &[(usize, usize)], specials: &[&str]) -> Vec<u32> {
    let chars: Vec<char> = text.chars().collect();
    let mut out: Vec<u32> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let mut matched = false;
        if parse_special {
            for (k, s) in specials.iter().enumerate() {
                let s_chars: Vec<char> = s.chars().collect();
                if chars[i..].starts_with(&s_chars[..])
                    && !plain.iter().any(|&(a, b)| a <= i && i < b)
                {
                    out.push(256 + k as u32);
                    i += s_chars.len();
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            let mut buf = [0u8; 4];
            let encoded = chars[i].encode_utf8(&mut buf);
            for &b in encoded.as_bytes() {
                out.push(b as u32);
            }
            i += 1;
        }
    }
    out
}

impl ByteTokenizer {
    /// The special tokens; special `k` is the id `256 + k`. Python's `ByteTokenizer.SPECIALS`.
    pub const SPECIALS: [&'static str; 7] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
    ];

    /// Specials matched even without `parse_special`. Python's `ByteTokenizer.ALWAYS` (empty here).
    pub const ALWAYS: [&'static str; 0] = [];

    /// The control tokens: the specials that are not in `ALWAYS`. Python's `ByteTokenizer.control_tokens`.
    pub fn control_tokens(&self) -> Vec<&'static str> {
        Self::SPECIALS
            .iter()
            .copied()
            .filter(|s| !Self::ALWAYS.contains(s))
            .collect()
    }

    /// Encodes `text`: one id per UTF-8 byte; a special becomes the id `256 + k` when it is parsed
    /// (`parse_special`, or the special is in `ALWAYS`) and its position is not inside a `plain` range.
    /// `plain` lists `(start, end)` character-index ranges in which specials stay literal text.
    /// Python's `ByteTokenizer.encode`; the tokenizer interface's `cuts` argument changes nothing for
    /// the byte tokenizer, so it is not taken.
    pub fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)]) -> Vec<u32> {
        // `ALWAYS` is empty, so the only gate is `parse_special`; the loop lives in `byte_encode` so a
        // dialect's test tokenizer can reuse it with its own specials.
        byte_encode(text, parse_special, plain, &Self::SPECIALS)
    }

    /// `encode` with no `plain` ranges.
    pub fn encode_simple(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.encode(text, parse_special, &[])
    }

    /// Decodes `ids`: an id >= 256 is the UTF-8 of the special `t - 256`, an id < 256 is the single
    /// byte `t`; the concatenation is UTF-8 decoded with invalid bytes replaced. Python's
    /// `ByteTokenizer.decode`.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut raw: Vec<u8> = Vec::new();
        for &t in ids {
            if t >= 256 {
                if let Some(s) = Self::SPECIALS.get((t - 256) as usize) {
                    raw.extend_from_slice(s.as_bytes());
                }
            } else {
                raw.push(t as u8);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

/// The tokenizer seam `Detokenizer` needs. Python duck-types it: a tokenizer that has `token_bytes`
/// takes the incremental UTF-8 path, one that does not takes the whole-decode path.
pub trait DetokSource {
    /// True when the source exposes per-token bytes, selecting the incremental path. Python's
    /// `hasattr(tok, "token_bytes")`.
    const HAS_TOKEN_BYTES: bool;

    /// The whole decode of a run of ids. Python's `tok.decode`.
    fn decode_all(&self, ids: &[u32]) -> String;

    /// The bytes of one token, when the source exposes them. Python's `tok.token_bytes`.
    fn token_bytes_at(&self, _id: u32) -> Option<&[u8]> {
        None
    }
}

impl DetokSource for Tokenizer {
    const HAS_TOKEN_BYTES: bool = true;

    fn decode_all(&self, ids: &[u32]) -> String {
        self.decode(ids)
    }

    fn token_bytes_at(&self, id: u32) -> Option<&[u8]> {
        Some(self.token_bytes(id))
    }
}

impl DetokSource for ByteTokenizer {
    const HAS_TOKEN_BYTES: bool = false;

    fn decode_all(&self, ids: &[u32]) -> String {
        self.decode(ids)
    }
    // No `token_bytes`: the whole-decode path, matching Python's ByteTokenizer.
}

/// The tokenizer seam `control_literals` needs. Python duck-types it with `getattr(tok, "control_tokens",
/// None)`: a tokenizer that carries a `control_tokens` attribute returns it verbatim; one that does not
/// computes the special tokens whose `parse_special` changes the encoding — the type-3 CONTROL literals
/// (the type-4 USER_DEFINED ones match with or without `parse_special`, so they drop out). Python's
/// `control_literals`.
pub trait ControlSource {
    /// The control-token literals: the special tokens a parser must recognise as tokens. Python's
    /// `control_literals(tok)`.
    fn control_literals(&self) -> Vec<String>;
}

/// The tokenizer's control tokens — Python's `control_literals(tok)` free function. The trait dispatch
/// stands in for Python's `getattr(tok, "control_tokens", None)` duck typing.
pub fn control_literals<T: ControlSource>(tok: &T) -> Vec<String> {
    tok.control_literals()
}

impl ControlSource for ByteTokenizer {
    fn control_literals(&self) -> Vec<String> {
        // Python: `named = getattr(tok, "control_tokens", None); return list(named)`. ByteTokenizer.ALWAYS
        // is empty, so every special is a control token.
        self.control_tokens().into_iter().map(|s| s.to_owned()).collect()
    }
}

/// Constant-time incremental decode: token bytes go through an incremental UTF-8 decoder that holds a
/// split multi-byte character. A source without `token_bytes` re-decodes instead. `marks` (id -> text)
/// writes a control token as a mark of its own, so a parser tells the token from ordinary text that
/// spells it. Python's `Detokenizer`.
pub struct Detokenizer<T: DetokSource> {
    tok: T,
    /// The incremental decoder, when the source has token bytes; None routes to the whole-decode path.
    tail: Option<Utf8Tail>,
    /// The whole-decode path's accumulated ids.
    ids: Vec<u32>,
    /// The whole-decode path's count of characters already emitted.
    sent: usize,
    /// Control token id -> the mark the Detokenizer writes for it.
    marks: HashMap<u32, String>,
}

impl<T: DetokSource> Detokenizer<T> {
    /// A detokenizer for `tok`. Python's `Detokenizer.__init__`.
    pub fn new(tok: T, marks: HashMap<u32, String>) -> Self {
        let tail = if T::HAS_TOKEN_BYTES {
            Some(Utf8Tail::new())
        } else {
            None
        };
        Self {
            tok,
            tail,
            ids: Vec::new(),
            sent: 0,
            marks,
        }
    }

    /// A character is split across the tokens so far: its first bytes are held. Python's `pending`.
    pub fn pending(&self) -> bool {
        match &self.tail {
            Some(tail) => tail.held(),
            None => self.tok.decode_all(&self.ids).ends_with('\u{FFFD}'),
        }
    }

    /// Push token `t`, returning the text that just became complete. Python's `push`.
    pub fn push(&mut self, t: u32) -> String {
        let mark = self.marks.get(&t).cloned();
        let incremental = self.tail.is_some();
        if let Some(mark) = mark {
            // A split character before it is cut there.
            if incremental {
                let mut out = self.tail.as_mut().expect("incremental").flush();
                out.push_str(&mark);
                out
            } else {
                let held = self.release_held();
                format!("{held}{mark}")
            }
        } else if incremental {
            let bytes = self.tok.token_bytes_at(t).unwrap_or(&[]);
            self.tail.as_mut().expect("incremental").push(bytes)
        } else {
            self.ids.push(t);
            let text = self.tok.decode_all(&self.ids);
            if text.ends_with('\u{FFFD}') {
                return String::new(); // an incomplete tail: wait for more tokens
            }
            self.take_delta(&text)
        }
    }

    /// The decoded text from `sent` on, updating `sent`. Python's whole-decode delta.
    fn take_delta(&mut self, text: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        let delta: String = chars[self.sent..].iter().collect();
        self.sent = chars.len();
        delta
    }

    /// The whole decode from `sent` on, resetting the accumulator. Python's whole-decode mark cut.
    fn release_held(&mut self) -> String {
        let text = self.tok.decode_all(&self.ids);
        let chars: Vec<char> = text.chars().collect();
        let held: String = chars[self.sent..].iter().collect();
        self.ids.clear();
        self.sent = 0;
        held
    }
}

#[cfg(test)]
#[path = "../test/test_text.rs"]
mod tests;
