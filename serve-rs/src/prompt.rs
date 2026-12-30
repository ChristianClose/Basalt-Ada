//! `serve/prompt.py` port: a prompt sent to the engine as text (GENT), which the engine
//! tokenizes instead of the server.
//!
//! `PromptText` stands where the id list used to: `len()` is the token count once the engine has
//! said `PT` (before that an estimate, good for a status line only), `ids()` tokenizes for the
//! paths that need the ids (engines that take ids), and the byte spans/cuts say which byte spans of
//! the rendered text are verbatim client text and where tokenization may resume across them.
//!
//! The error half of `prompt.py` (`ContextOverflow`, `room_error`, `overflow_error`,
//! `kv_room_error`, `CTX_SLACK`, `split_err`) already lives in [`crate::errors`]; this module is
//! the `PromptText` class and its helpers. `primed` (the streaming replay that waits for the
//! engine's count before a stream's headers go out) lands with the streaming handler
//! (p4-handler / p2-raw-routes), which owns the event stream it wraps.
#![allow(dead_code)] // TODO(p4-engine-run): process_solo.py drives this.

use crate::errors::{self, ContextOverflow};

/// Sampling key: the prompt's token count where the reply this request continues begins.
pub const REPLY_KEY: &str = "_reply";
/// An id continuation keeps the text prompt's permission to clip to the remaining room.
pub const CLIP_KEY: &str = "_clip";

/// The tokenizer seam: [`PromptText::ids`] needs `tok.encode(text, parse_special, plain, cuts)`.
///
/// Mirrors the `encode` the model tokenizers expose — `serve/service_prompt.py` calls it with
/// `parse_special=True` and, for a segmented prompt, `plain`/`cuts`. The real model tokenizer will
/// implement this when its `encode` is ported; the tests use a byte-level stand-in (a copy of
/// `serve/util/text.py`'s `ByteTokenizer`). `plain` and `cuts` are character offsets, as the
/// tokenizer reads them; they may be negative or reversed (slice-bound normalization, see
/// [`PromptText::byte_spans`]).
pub trait PromptTokenizer {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(i64, i64)], cuts: &[i64]) -> Vec<u32>;
}

/// A prompt sent to the engine as text: the engine tokenizes it (GENT) instead of the server.
pub struct PromptText {
    tok: Box<dyn PromptTokenizer>,
    /// What the engine tokenizes: the rendered prompt, then `tail`.
    pub text: String,
    /// `text` without its `tail`: the part `plain`/`cuts` describe.
    pub body: String,
    /// The forced opening of a call, encoded on its own like the engine does.
    pub tail: String,
    /// Character spans of `body` where special-token text stays text.
    pub plain: Vec<(i64, i64)>,
    /// Character offsets of `body` where tokenizing starts afresh (an encoder's segments).
    pub cuts: Vec<i64>,
    /// max_new is a cap: cut to the room the context leaves.
    pub clip: bool,
    /// Prompt tokens, from the engine's PT line.
    pub n: Option<i64>,
    /// The answer cap the engine settled on.
    pub max_new: Option<i64>,
    /// An explicit cap eligible for fitting, for the shortening log.
    pub asked_max_new: Option<i64>,
    ids_cache: Option<Vec<u32>>,
}

impl PromptText {
    /// Mirrors `PromptText.__init__`: `body` is `text` without its `tail` (a character slice, so a
    /// non-ASCII `tail` is removed by characters, not bytes).
    pub fn new(
        tok: Box<dyn PromptTokenizer>,
        text: String,
        plain: Vec<(i64, i64)>,
        tail: String,
        clip: bool,
        cuts: Vec<i64>,
    ) -> Self {
        let body = if tail.is_empty() {
            text.clone()
        } else {
            let keep = text.chars().count().saturating_sub(tail.chars().count());
            text.chars().take(keep).collect()
        };
        PromptText {
            tok,
            text,
            body,
            tail,
            plain,
            cuts,
            clip,
            n: None,
            max_new: None,
            asked_max_new: None,
            ids_cache: None,
        }
    }

    /// The prompt's token ids: `body` tokenized (with `plain`/`cuts` when either is present), then
    /// `tail` encoded on its own. Cached — a second call returns the same ids — and `n` is set to
    /// their count. Mirrors `PromptText.ids`.
    pub fn ids(&mut self) -> Vec<u32> {
        if let Some(cached) = self.ids_cache.clone() {
            return cached;
        }
        let mut ids = if !self.plain.is_empty() || !self.cuts.is_empty() {
            self.tok.encode(&self.body, true, &self.plain, &self.cuts)
        } else {
            self.tok.encode(&self.body, true, &[], &[])
        };
        if !self.tail.is_empty() {
            ids.extend(self.tok.encode(&self.tail, true, &[], &[]));
        }
        self.n = Some(ids.len() as i64);
        self.ids_cache = Some(ids.clone());
        ids
    }

    /// The token count: `n` once the engine has counted it, else a display estimate (a quarter of
    /// the text's characters, at least one). Mirrors `PromptText.__len__`.
    pub fn len(&self) -> i64 {
        match self.n {
            Some(n) => n,
            None => (self.text.chars().count() / 4).max(1) as i64,
        }
    }

    /// Whether the token count is known. Mirrors `tokens_known` for a text prompt; a prompt that is
    /// not text needs no wait, which the caller's prompt enum decides.
    pub fn tokens_known(&self) -> bool {
        self.n.is_some()
    }

    /// `self.ids() + other`: the id list the paths that extend it get. Mirrors `PromptText.__add__`.
    pub fn add_ids(&mut self, other: &[u32]) -> Vec<u32> {
        let mut ids = self.ids();
        ids.extend_from_slice(other);
        ids
    }

    /// Python slice-bound normalization of a character offset: clamp into `[0, n]`, a negative
    /// counting back from the end. Mirrors the `norm` mapping in `PromptText._byte_offsets`.
    fn normalize_point(&self, p: i64) -> usize {
        let n = self.body.chars().count() as i64;
        if p >= 0 && p <= n {
            p as usize
        } else if p > n {
            n as usize
        } else {
            (n + p).max(0) as usize
        }
    }

    /// The byte offset of the `char_pos`-th character of `body` (== `char_pos` for ASCII, the
    /// number of bytes in the first `char_pos` characters otherwise).
    fn char_to_byte(&self, char_pos: usize) -> usize {
        if self.body.is_ascii() {
            return char_pos;
        }
        self.body
            .char_indices()
            .nth(char_pos)
            .map(|(byte, _)| byte)
            .unwrap_or(self.body.len())
    }

    /// Character offsets of the body (normalized like slice bounds) mapped to their byte offsets in
    /// the UTF-8 text, one per input point, in order. Mirrors `PromptText._byte_offsets`.
    fn byte_offsets(&self, points: &[i64]) -> Vec<usize> {
        let normalized: Vec<usize> = points.iter().map(|&p| self.normalize_point(p)).collect();
        if self.body.is_ascii() {
            return normalized;
        }
        normalized.iter().map(|&c| self.char_to_byte(c)).collect()
    }

    /// The plain spans as byte offsets into the UTF-8 text. Mirrors `PromptText.byte_spans`.
    pub fn byte_spans(&self) -> Vec<(usize, usize)> {
        if self.plain.is_empty() {
            return Vec::new();
        }
        let points: Vec<i64> = self.plain.iter().flat_map(|&(a, b)| [a, b]).collect();
        let at = self.byte_offsets(&points);
        self.plain
            .iter()
            .enumerate()
            .map(|(i, _)| (at[i * 2], at[i * 2 + 1]))
            .collect()
    }

    /// The cuts as ascending byte offsets into the UTF-8 text. Mirrors `PromptText.byte_cuts`.
    pub fn byte_cuts(&self) -> Vec<usize> {
        let mut at = self.byte_offsets(&self.cuts);
        at.sort_unstable();
        at.dedup();
        at
    }

    /// The ` plain=a:b,...` and ` cut=c,...` words of the engine's PROMPT and GENT lines (empty when
    /// there are none). Mirrors `PromptText.header_words`.
    pub fn header_words(&self) -> String {
        let spans = self.byte_spans();
        let cuts = self.byte_cuts();
        let mut out = String::new();
        if !spans.is_empty() {
            let words: Vec<String> = spans.iter().map(|(a, b)| format!("{a}:{b}")).collect();
            out.push_str(&format!(" plain={}", words.join(",")));
        }
        if !cuts.is_empty() {
            let words: Vec<String> = cuts.iter().map(|c| c.to_string()).collect();
            out.push_str(&format!(" cut={}", words.join(",")));
        }
        out
    }

    /// Record the engine's counted prompt: `n` tokens and the answer cap it settled on. An explicit
    /// cap eligible for fitting logs the shortening when the engine cut it to the room. Mirrors
    /// `PromptText.set_counted`.
    pub fn set_counted(&mut self, n: i64, max_new: i64, ctx: Option<i64>) {
        self.n = Some(n);
        self.max_new = Some(max_new);
        if let (Some(asked), Some(ctx)) = (self.asked_max_new, ctx) {
            let room = ctx - errors::CTX_SLACK - n;
            // Python's chained `0 < max_new == room < asked`.
            if max_new > 0 && max_new == room && room < asked {
                log_shortening(asked, max_new, n, ctx);
            }
            self.asked_max_new = None;
        }
    }

    /// The answer cap for a prompt of `n` tokens counted by the engine, as the engine itself settles
    /// a text prompt: cut to the room the context leaves when clipping, else a context refusal when
    /// it does not fit. Mirrors `PromptText.settle`.
    pub fn settle(&mut self, n: i64, max_new: i64, ctx: i64) -> Result<i64, ContextOverflow> {
        let room = ctx - errors::CTX_SLACK - n;
        let max_new = if self.clip {
            if room < 1 {
                return Err(errors::room_error(n, ctx));
            }
            max_new.min(room)
        } else if max_new > room {
            return Err(errors::overflow_error(n, max_new, ctx));
        } else {
            max_new
        };
        self.set_counted(n, max_new, Some(ctx));
        Ok(max_new)
    }

    /// (ids, max_new) for an engine that takes ids: the answer cap the engine would have settled on.
    /// Mirrors `PromptText.resolve`.
    pub fn resolve(&mut self, max_new: i64, ctx: i64) -> Result<(Vec<u32>, i64), ContextOverflow> {
        let ids = self.ids();
        let n = ids.len() as i64;
        let max_new = self.settle(n, max_new, ctx)?;
        Ok((ids, max_new))
    }

    /// The engine's ERR text in the server's words, as the id path would have raised it: a coded
    /// context error (the engine's own fields) becomes the API's message, any other error is shown
    /// as the engine worded it. Records the prompt's token count. Mirrors `PromptText.explain`.
    pub fn explain(&mut self, err: &str) -> String {
        let (code, fields, message) = errors::split_err(err);
        let code = code.as_deref().unwrap_or("");
        let has = |name: &str| fields.iter().any(|(key, _)| key == name);
        let field =
            |name: &str| fields.iter().find(|(key, _)| key == name).map(|(_, value)| *value);

        if code == "context_overflow" && !has("slot") && has("prompt") && has("max_new") && has("context")
        {
            let (prompt, max_new, context) = (
                field("prompt").unwrap_or_default(),
                field("max_new").unwrap_or_default(),
                field("context").unwrap_or_default(),
            );
            self.n = Some(prompt);
            return errors::overflow_error(prompt, max_new, context).message;
        }
        if code == "context_no_room" && has("prompt") && has("context") {
            let (prompt, context) = (field("prompt").unwrap_or_default(), field("context").unwrap_or_default());
            self.n = Some(prompt);
            return errors::room_error(prompt, context).message;
        }
        if code == "context_kv_room" && has("prompt") {
            self.n = Some(field("prompt").unwrap_or_default());
            return errors::kv_room_error(&message).message().to_string();
        }
        message
    }
}

/// The shortening line as a pure string — the loggable half of `log_shortening`.
pub fn shortening_message(asked: i64, cap: i64, n: i64, ctx: i64) -> String {
    format!(
        "[server] max_tokens {asked} shortened to {cap}: the prompt ({n} tokens) leaves that much of the context ({ctx})"
    )
}

/// Note that an explicit answer cap was shortened to the room the context leaves. Mirrors
/// `log_shortening` (Python prints it to stdout).
pub fn log_shortening(asked: i64, cap: i64, n: i64, ctx: i64) {
    println!("{}", shortening_message(asked, cap, n, ctx));
}

#[cfg(test)]
#[path = "../test/test_prompt.rs"]
mod tests;
