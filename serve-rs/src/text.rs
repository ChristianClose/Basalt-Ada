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
mod tests {
    use super::*;
    use serde_json::json;

    /// The straightforward linear-scan reference. Python's `_ref_stop_run`.
    fn ref_stop_run(stops: &[&str], chunks: &[&str]) -> (Vec<String>, String, Option<String>) {
        let mut held = String::new();
        let mut hit: Option<String> = None;
        let mut out: Vec<String> = Vec::new();
        for text in chunks {
            if hit.is_some() {
                out.push(String::new());
                continue;
            }
            let buf: String = if !held.is_empty() {
                format!("{held}{text}")
            } else {
                text.to_string()
            };
            let mut first: Option<(usize, &str)> = None;
            for s in stops {
                if let Some(i) = buf.find(s) {
                    match first {
                        None => first = Some((i, s)),
                        Some((fi, _)) if i < fi => first = Some((i, s)),
                        _ => {}
                    }
                }
            }
            if let Some((start, s)) = first {
                held = String::new();
                hit = Some(s.to_string());
                out.push(buf[..start].to_string());
                continue;
            }
            let buf_chars: Vec<char> = buf.chars().collect();
            let mut keep = 0usize;
            for s in stops {
                let s_chars: Vec<char> = s.chars().collect();
                let max_k = (s_chars.len() - 1).min(buf_chars.len());
                let mut k = max_k;
                while k > keep {
                    let prefix: String = s_chars[..k].iter().collect();
                    if buf.ends_with(&prefix) {
                        keep = k;
                        break;
                    }
                    k -= 1;
                }
            }
            if keep > 0 {
                let cut = buf_chars.len() - keep;
                held = buf_chars[cut..].iter().collect();
                out.push(buf_chars[..cut].iter().collect());
            } else {
                held = String::new();
                out.push(buf);
            }
        }
        (out, std::mem::take(&mut held), hit)
    }

    fn check(stops: &[&str], chunks: &[&str]) {
        let mut m = StopMatcher::new(stops);
        let got: Vec<String> = chunks.iter().map(|c| m.push(c)).collect();
        let got_flush = m.flush();
        let got_hit = m.hit().map(|s| s.to_string());
        let (ref_out, ref_flush, ref_hit) = ref_stop_run(stops, chunks);
        let hit_some = got_hit.is_some();
        assert_eq!((got, got_flush, got_hit), (ref_out, ref_flush, ref_hit), "stops={stops:?} chunks={chunks:?}");
        assert_eq!(m.flush(), "");
        if hit_some {
            assert_eq!(m.push("trailing"), "");
        }
    }

    #[test]
    fn matcher_holds_back_only_a_possible_prefix() {
        let mut m = StopMatcher::new(&["</s>"]);
        assert_eq!(m.push("a <"), "a ");
        assert_eq!(m.push("b"), "<b");
        assert_eq!(m.push("c </"), "c ");
        assert_eq!(m.push("s> d"), "");
        assert_eq!(m.hit(), Some("</s>"));
        assert_eq!(m.push("more"), "");
    }

    #[test]
    fn overlapping_and_tie_breaking() {
        let stop_sets: Vec<Vec<&str>> = vec![
            vec![],
            vec!["a"],
            vec!["a", "ab"],
            vec!["ab", "a"],
            vec!["ab", "abc"],
            vec!["abc", "ab"],
            vec!["b", "ab"],
            vec!["ab", "b"],
            vec!["aba", "bab"],
            vec!["abcd", "bcde"],
            vec!["ab", "ab", "abc"],
            vec![".*", "[a]+", "(x)?", r"\n", "^$", "a|b"],
            vec!["\n", "\n\n", "\n\nUser:"],
        ];
        let texts = [
            "",
            "xabc",
            "xab",
            "ababa",
            "babab",
            "xabcdy",
            "xbcdey",
            "pre.*post",
            "pre[a]+post",
            "pre(x)?post",
            r"pre\npost",
            "pre^$post",
            "prea|bpost",
            "line1\nline2\n\nUser: hi",
            "no stop matches here at all",
        ];
        for stops in &stop_sets {
            for text in texts {
                for width in [1usize, 2, 3, text.chars().count().max(1)] {
                    let chunks: Vec<String> = if text.is_empty() {
                        vec![String::new()]
                    } else {
                        text.chars()
                            .collect::<Vec<char>>()
                            .chunks(width)
                            .map(|c| c.iter().collect())
                            .collect()
                    };
                    let refs: Vec<&str> = chunks.iter().map(|c| c.as_str()).collect();
                    check(stops, &refs);
                    let mut padded = vec![""];
                    padded.extend(refs.iter());
                    padded.push("");
                    check(stops, &padded);
                }
            }
        }
    }

    /// A small deterministic RNG (the crate has no `rand`).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn randomized_parity() {
        let alphabet: Vec<char> = "abcde\n<>/ ".chars().collect();
        let mut rng = Rng(17);
        for _ in 0..80 {
            let n_stops = 1 + rng.below(10);
            let mut stops: Vec<String> = Vec::new();
            for _ in 0..n_stops {
                let k = 1 + rng.below(6);
                let s: String = (0..k).map(|_| alphabet[rng.below(alphabet.len() as u64) as usize]).collect();
                stops.push(s);
            }
            let n = rng.below(81);
            let text: String = (0..n).map(|_| alphabet[rng.below(alphabet.len() as u64) as usize]).collect();
            let mut chunks: Vec<String> = Vec::new();
            let mut pos = 0usize;
            while pos < text.len() {
                let step = rng.below(6) as usize;
                let a = &text.as_bytes()[pos..pos + step.min(text.len() - pos)];
                chunks.push(String::from_utf8_lossy(a).to_string());
                pos += step;
            }
            let stop_refs: Vec<&str> = stops.iter().map(|s| s.as_str()).collect();
            let chunk_refs: Vec<&str> = chunks.iter().map(|c| c.as_str()).collect();
            check(&stop_refs, &chunk_refs);
        }
    }

    #[test]
    fn stop_strings_extracts_and_drops_empties() {
        let req = json!({"stop": "END"});
        assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["END"]);
        let req = json!({"stop": ["a", "b"]});
        assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["a", "b"]);
        let req = json!({"stop": ["a", "", "b"]});
        assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["a", "b"]);
        let req = json!({"stop": ""});
        assert_eq!(stop_strings(Some(&req)).unwrap(), Vec::<String>::new());
        let req = json!({"stop_sequences": ["END", ""]});
        assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["END"]);
    }

    #[test]
    fn stop_strings_bad_values() {
        let req = json!({"stop": 5});
        assert_eq!(
            stop_strings(Some(&req)).unwrap_err(),
            "stop must be a string or a list of strings"
        );
        let req = json!({"stop": ["a", "b", "c", "d", "e"]});
        assert_eq!(stop_strings(Some(&req)).unwrap_err(), "stop takes at most 4 strings");
        let req = json!({"stop_sequences": "END"});
        assert_eq!(
            stop_strings(Some(&req)).unwrap_err(),
            "stop_sequences must be a list of strings"
        );
        let req = json!({"stop_sequences": [1]});
        assert_eq!(
            stop_strings(Some(&req)).unwrap_err(),
            "stop_sequences must be a list of strings"
        );
    }

    #[test]
    fn stop_strings_absent_and_precedence() {
        assert_eq!(stop_strings(None).unwrap(), Vec::<String>::new());
        let req = json!({});
        assert_eq!(stop_strings(Some(&req)).unwrap(), Vec::<String>::new());
        let req = json!({"stop": null});
        assert_eq!(stop_strings(Some(&req)).unwrap(), Vec::<String>::new());
        // "stop" wins over "stop_sequences" when both are present.
        let req = json!({"stop": ["a"], "stop_sequences": ["b"]});
        assert_eq!(stop_strings(Some(&req)).unwrap(), vec!["a"]);
    }

    #[test]
    fn valid_think_close_range() {
        assert!(valid_think_close(&json!(-1)));
        assert!(valid_think_close(&json!(0)));
        assert!(valid_think_close(&json!(2147483647)));
        assert!(valid_think_close(&json!(2.0)));
        assert!(!valid_think_close(&json!(-2)));
        assert!(!valid_think_close(&json!(2147483648i64)));
        assert!(!valid_think_close(&json!(2.5)));
        assert!(!valid_think_close(&json!(true)));
        assert!(!valid_think_close(&json!("5")));
        assert!(!valid_think_close(&json!(null)));
    }

    #[test]
    fn valid_think_close_seq_format() {
        assert!(valid_think_close_seq(&json!("5")));
        assert!(valid_think_close_seq(&json!("007")));
        assert!(valid_think_close_seq(&json!("1,2,3,4")));
        assert!(valid_think_close_seq(&json!("2147483647")));
        assert!(!valid_think_close_seq(&json!("1,2,3,4,5"))); // five groups
        assert!(!valid_think_close_seq(&json!("12345678901"))); // eleven digits
        assert!(!valid_think_close_seq(&json!("1,,2"))); // empty group
        assert!(!valid_think_close_seq(&json!("1,"))); // trailing comma
        assert!(!valid_think_close_seq(&json!("abc")));
        assert!(!valid_think_close_seq(&json!("2147483648"))); // above the max
        assert!(!valid_think_close_seq(&json!(5))); // not a string
        assert!(!valid_think_close_seq(&json!("")));
    }

    // ---------------------------------------------------------- ByteTokenizer

    /// Builds a token string from raw bytes via the byte alphabet (the inverse of `unicode_to_byte`),
    /// so a test vocabulary does not depend on source-file encoding.
    fn token_of(bytes: &[u32]) -> String {
        bytes
            .iter()
            .map(|&b| match b {
                0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => char::from_u32(b).unwrap(),
                0x00..=0x20 => char::from_u32(b + 0x100).unwrap(),
                0x7F..=0xA0 => char::from_u32(b + 0xA2).unwrap(),
                0xAD => '\u{143}',
                _ => unreachable!(),
            })
            .collect()
    }

    #[test]
    fn byte_tokenizer_is_one_id_per_byte() {
        let bt = ByteTokenizer;
        assert_eq!(bt.encode_simple("ab", false), vec![b'a' as u32, b'b' as u32]);
        // 中 is U+4E2D = E4 B8 AD.
        assert_eq!(bt.encode_simple("中", false), vec![0xE4, 0xB8, 0xAD]);
    }

    #[test]
    fn byte_tokenizer_specials_need_parse_special() {
        let bt = ByteTokenizer;
        // <|im_start|> is special 0 -> id 256.
        assert_eq!(bt.encode_simple("<|im_start|>", true)[0], 256);
        // Without parse_special it is the literal bytes.
        let expected: Vec<u32> = "<|im_start|>".bytes().map(|b| b as u32).collect();
        assert_eq!(bt.encode_simple("<|im_start|>", false), expected);
    }

    #[test]
    fn byte_tokenizer_plain_ranges_keep_specials_literal() {
        let bt = ByteTokenizer;
        // The special at character index 0 sits inside the plain range (0, 12): literal bytes.
        let ids = bt.encode("<|im_start|>x", true, &[(0, 12)]);
        assert_eq!(bt.decode(&ids), "<|im_start|>x");
        // Outside the plain range it is parsed.
        let ids = bt.encode("x<|im_start|>", true, &[(0, 1)]);
        assert_eq!(ids.last(), Some(&256u32));
    }

    #[test]
    fn byte_tokenizer_round_trips_text_and_specials() {
        let bt = ByteTokenizer;
        let text = "Grüße aus Zürich! 你好，世界 🌊";
        let ids = bt.encode_simple(text, false);
        assert_eq!(bt.decode(&ids), text);
        // A special decodes from its id.
        assert_eq!(bt.decode(&[256, 257]), "<|im_start|><|im_end|>");
    }

    #[test]
    fn byte_tokenizer_control_tokens_are_the_specials() {
        let bt = ByteTokenizer;
        assert_eq!(bt.control_tokens(), ByteTokenizer::SPECIALS.to_vec());
    }

    #[test]
    fn byte_tokenizer_control_literals_are_the_specials() {
        // Mirrors test_server.py:558 — ByteTokenizer names its control tokens through the same
        // `control_literals` entry point the real tokenizer uses (Python's `control_tokens` attribute path).
        let bt = ByteTokenizer;
        assert_eq!(
            control_literals(&bt),
            ByteTokenizer::SPECIALS
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        );
    }

    // ---------------------------------------------------------- Detokenizer

    #[test]
    fn detokenizer_incremental_holds_a_split_character() {
        // Token 0 = bytes E4 B8 (the first two bytes of 中), token 1 = byte AD (stored as U+0143).
        let mut vocab = HashMap::new();
        vocab.insert(token_of(&[0xE4, 0xB8]), 0u32);
        vocab.insert(token_of(&[0xAD]), 1u32);
        let tk = Tokenizer::from_vocab(vocab, vec![1u8, 1]);
        assert_eq!(tk.decode(&[0, 1]), "中");

        let mut d = Detokenizer::new(tk, HashMap::new());
        assert!(!d.pending());
        assert_eq!(d.push(0), ""); // E4 B8 is incomplete: held back
        assert!(d.pending());
        assert_eq!(d.push(1), "中"); // the third byte completes it
        assert!(!d.pending());
    }

    #[test]
    fn detokenizer_incremental_path_matches_the_whole_redecode() {
        // A vocabulary with multi-byte characters split across tokens, streamed against a whole re-decode.
        let mut vocab = HashMap::new();
        vocab.insert("ok".to_string(), 0u32);
        vocab.insert(token_of(&[0xE4, 0xB8]), 1u32); // 中 first two bytes
        vocab.insert(token_of(&[0xAD]), 2u32); // 中 third byte
        vocab.insert(token_of(&[0xF0, 0x9F, 0x8C]), 3u32); // 🌊 first three bytes
        vocab.insert(token_of(&[0x8A]), 4u32); // 🌊 fourth byte
        let tk = Tokenizer::from_vocab(vocab, vec![1u8, 1, 1, 1, 1]);

        let ids = [0u32, 1, 2, 3, 4];
        let whole = tk.decode(&ids);
        assert_eq!(whole, "ok中🌊");

        let mut d = Detokenizer::new(tk, HashMap::new());
        let mut out = String::new();
        for &t in &ids {
            out.push_str(&d.push(t));
        }
        assert_eq!(out, whole);
    }

    #[test]
    fn detokenizer_whole_decode_path_matches_for_a_byte_tokenizer() {
        // ByteTokenizer has no token_bytes, so the Detokenizer re-decodes; the stream must still match.
        let bt = ByteTokenizer;
        let text = "Grüße aus Zürich! 你好，世界 🌊";
        let ids = bt.encode_simple(text, false);
        let mut d = Detokenizer::new(bt, HashMap::new());
        let mut out = String::new();
        for &t in &ids {
            out.push_str(&d.push(t));
        }
        assert_eq!(out, text);
        assert_eq!(out, bt.decode(&ids));
    }

    #[test]
    fn detokenizer_writes_a_mark_for_a_control_token() {
        let mut vocab = HashMap::new();
        vocab.insert("ok".to_string(), 0u32);
        vocab.insert("X".to_string(), 1u32); // the control token; its bytes are replaced by the mark
        let tk = Tokenizer::from_vocab(vocab, vec![1u8, 3]);
        let mut marks = HashMap::new();
        marks.insert(1u32, "!".to_string());

        let mut d = Detokenizer::new(tk, marks);
        assert_eq!(d.push(0), "ok");
        assert_eq!(d.push(1), "!"); // the mark stands in for the control token
    }

    #[test]
    fn detokenizer_a_mark_cuts_a_split_character_there() {
        // A split character before the mark is flushed (lossy) and the mark follows.
        let mut vocab = HashMap::new();
        vocab.insert(token_of(&[0xE4, 0xB8]), 0u32); // 中 first two bytes (held)
        vocab.insert("X".to_string(), 1u32); // the control token
        let tk = Tokenizer::from_vocab(vocab, vec![1u8, 3]);
        let mut marks = HashMap::new();
        marks.insert(1u32, "!".to_string());

        let mut d = Detokenizer::new(tk, marks);
        assert_eq!(d.push(0), ""); // E4 B8 held back
        assert!(d.pending());
        // The mark flushes the held bytes (one replacement for the incomplete sequence) + the mark.
        assert_eq!(d.push(1), "\u{FFFD}!");
    }
}