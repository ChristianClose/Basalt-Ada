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
mod tests {
    use super::*;

    /// `serve/util/text.py`'s `ByteTokenizer`: one id per UTF-8 byte, specials as ids >= 256. A cut
    /// changes nothing; a special whose position falls inside a plain span stays text.
    struct ByteTokenizer;

    const SPECIALS: [&str; 7] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|video_pad|>",
    ];

    impl PromptTokenizer for ByteTokenizer {
        fn encode(&self, text: &str, parse_special: bool, plain: &[(i64, i64)], _cuts: &[i64]) -> Vec<u32> {
            let chars: Vec<char> = text.chars().collect();
            let mut out: Vec<u32> = Vec::new();
            let mut i = 0;
            while i < chars.len() {
                let mut matched = false;
                for (k, special) in SPECIALS.iter().enumerate() {
                    let special_chars: Vec<char> = special.chars().collect();
                    let at_i = chars[i..].starts_with(&special_chars[..]);
                    let in_plain = plain.iter().any(|&(a, b)| a <= i as i64 && (i as i64) < b);
                    if parse_special && at_i && !in_plain {
                        out.push(256 + k as u32);
                        i += special_chars.len();
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    let mut buf = [0u8; 4];
                    for byte in chars[i].encode_utf8(&mut buf).as_bytes() {
                        out.push(*byte as u32);
                    }
                    i += 1;
                }
            }
            out
        }
    }

    fn prompt(text: &str, plain: Vec<(i64, i64)>) -> PromptText {
        PromptText::new(
            Box::new(ByteTokenizer),
            text.to_string(),
            plain,
            String::new(),
            false,
            Vec::new(),
        )
    }

    // -- byte_spans ---------------------------------------------------------

    #[test]
    fn no_plain_spans_give_no_byte_spans() {
        assert_eq!(prompt("hello", vec![]).byte_spans(), Vec::<(usize, usize)>::new());
    }

    /// The expected byte span of a character pair (a, b): the UTF-8 byte length of the first `a` and
    /// `b` characters, with Python slice-bound normalization (negatives count back from the end,
    /// beyond-the-end clamps). Computed independently of the implementation's `char_to_byte`.
    fn expected_spans(body: &str, plain: &[(i64, i64)]) -> Vec<(usize, usize)> {
        let chars: Vec<char> = body.chars().collect();
        let n = chars.len() as i64;
        let norm = |p: i64| -> usize {
            if p >= 0 && p <= n {
                p as usize
            } else if p > n {
                n as usize
            } else {
                (n + p).max(0) as usize
            }
        };
        let bytes_to = |p: usize| chars[..p].iter().map(|c| c.len_utf8()).sum();
        plain
            .iter()
            .map(|&(a, b)| (bytes_to(norm(a)), bytes_to(norm(b))))
            .collect()
    }

    #[test]
    fn byte_spans_handles_ascii_non_ascii_unsorted_overlapping_and_edge_indices() {
        // Mirrors test_text_prompt.py's byte_spans cases.
        let cases: Vec<(&str, Vec<(i64, i64)>)> = vec![
            (
                "plain ascii <think> and </think> text",
                vec![(12, 19), (24, 32), (0, 0), (19, 12), (10, 26), (-4, 100), (-100, -1), (32, 24)],
            ),
            (
                "héllo 你好 🚀 <think> wörld </think> 終わり",
                vec![(18, 11), (0, 1), (11, 18), (6, 12), (25, 33), (25, 33), (10, 10), (-5, 200), (-999, 3), (34, 37)],
            ),
            ("🚀🚀🚀🚀🚀", vec![(15, 20), (0, 5), (3, 12), (10, 10), (-3, -1)]),
        ];
        for (body, plain) in cases {
            let got = prompt(body, plain.clone()).byte_spans();
            assert_eq!(got, expected_spans(body, &plain), "body: {body:?}");
        }
    }

    #[test]
    fn the_multibyte_prompt_spans_match_the_python_server() {
        // test_text_prompt.py's GENT case: "héllo <think> world\n<|im_end|>" with a plain span
        // around <think>. "héllo " is 6 characters but 7 UTF-8 bytes, so the character span 6..13
        // is bytes 7..14.
        let text = "héllo <think> world\n<|im_end|>";
        let start = text
            .find("<think>")
            .map(|byte| text[..byte].chars().count())
            .unwrap() as i64;
        assert_eq!(start, 6);
        let p = prompt(text, vec![(start, start + 7)]);
        assert_eq!(p.byte_spans(), vec![(7, 14)]);
        assert_eq!(p.header_words(), " plain=7:14");
    }

    // -- ids / tail / add / len --------------------------------------------

    #[test]
    fn ids_and_the_forced_opening_are_tokenized_like_the_id_path() {
        // Mirrors test_text_prompt.py's ids/tail/add/len case.
        let body = "x<|im_start|>y";
        let tail = "<|im_end|>z";
        let tok = ByteTokenizer;
        let mut expected = tok.encode(body, true, &[], &[]);
        expected.extend(tok.encode(tail, true, &[], &[]));

        let mut p = PromptText::new(
            Box::new(ByteTokenizer),
            format!("{body}{tail}"),
            vec![],
            tail.to_string(),
            false,
            vec![],
        );
        assert_eq!(p.ids(), expected);
        let mut extended = expected.clone();
        extended.push(1);
        assert_eq!(p.add_ids(&[1]), extended);
        assert_eq!(p.len(), expected.len() as i64);
        assert!(p.tokens_known());
    }

    #[test]
    fn a_special_inside_a_plain_span_stays_text() {
        let tok = ByteTokenizer;
        // "<|im_start|>" at character 0; a plain span covering it keeps it text (its bytes), while
        // the bare path reads it as one special id (256).
        let plain_ids = tok.encode("<|im_start|>x", true, &[(0, 11)], &[]);
        let bare_ids = tok.encode("<|im_start|>x", true, &[], &[]);
        assert_ne!(plain_ids, bare_ids);
        assert_eq!(bare_ids[0], 256);
        assert_eq!(plain_ids[0], b'<' as u32);
    }

    // -- settle / clip / shortening ----------------------------------------

    #[test]
    fn clip_cuts_the_cap_to_the_room_and_logs_the_shortening() {
        // Mirrors test_text_prompt.py's clip case: "a b c" counts as 3 tokens, room = 4096 - 8 - 3.
        let mut p = prompt("a b c", vec![]);
        p.clip = true;
        p.asked_max_new = Some(100000);
        let settled = p.settle(3, 100000, 4096).unwrap();
        assert_eq!(settled, 4096 - 8 - 3);
        assert_eq!(p.max_new, Some(4085));
        assert_eq!(p.n, Some(3));
        assert_eq!(
            shortening_message(100000, 4085, 3, 4096),
            "[server] max_tokens 100000 shortened to 4085: the prompt (3 tokens) leaves that much of the context (4096)"
        );
    }

    #[test]
    fn a_prompt_that_does_not_fit_is_refused() {
        // Non-clip: max_new over the room is an overflow refusal.
        let mut p = prompt("hi", vec![]);
        let err = p.settle(4090, 16, 4096).unwrap_err();
        assert!(
            err.message
                .starts_with("request exceeds the context window: prompt (4090 tokens) + max tokens (16)"),
            "{}",
            err.message
        );
        // Clip with no room at all is a room refusal.
        let mut p = prompt("hi", vec![]);
        p.clip = true;
        let err = p.settle(4090, 16, 4096).unwrap_err();
        assert!(
            err.message
                .starts_with("request exceeds the context window: prompt (4090 tokens) leaves no room"),
            "{}",
            err.message
        );
    }

    #[test]
    fn resolve_returns_the_ids_and_the_settled_cap() {
        let mut p = prompt("hi", vec![]);
        p.clip = true;
        let (ids, cap) = p.resolve(100000, 4096).unwrap();
        // "hi" is 2 bytes = 2 ids; room = 4096 - 8 - 2 = 4086.
        assert_eq!(ids, vec![b'h' as u32, b'i' as u32]);
        assert_eq!(cap, 4086);
        assert_eq!(p.n, Some(2));
    }

    // -- explain ------------------------------------------------------------

    #[test]
    fn a_coded_context_error_comes_back_in_the_servers_words() {
        let mut p = prompt("hi", vec![]);
        let explained = p.explain(
            "context_overflow prompt=4001 max_new=16 context=4096: prompt (4001 tokens) + max_new (16) exceeds the context (4096)",
        );
        assert!(explained.contains("request exceeds the context window"));
        assert!(explained.contains("prompt (4001 tokens) + max tokens (16)"));
        assert_eq!(p.n, Some(4001));

        let mut p = prompt("hi", vec![]);
        let explained = p.explain(
            "context_no_room prompt=4090 context=4096: prompt (4090 tokens) leaves no room to answer in the context (4096)",
        );
        assert!(explained.contains("prompt (4090 tokens) leaves no room"));
        assert_eq!(p.n, Some(4090));

        let mut p = prompt("hi", vec![]);
        let explained = p.explain("context_kv_room prompt=100: the KV pool has no room");
        assert_eq!(
            explained,
            "request exceeds the context window: the KV pool has no room; requests are never truncated"
        );
        assert_eq!(p.n, Some(100));
    }

    #[test]
    fn an_uncoded_error_is_shown_as_the_engine_worded_it() {
        let mut p = prompt("hi", vec![]);
        assert_eq!(p.explain("ppl: text only"), "ppl: text only");
        assert_eq!(p.n, None);
    }

    // -- header_words -------------------------------------------------------

    #[test]
    fn header_words_carry_the_plain_and_cut_words() {
        let mut p = prompt("hello world", vec![(6, 11)]);
        p.cuts = vec![5, 0]; // unsorted: byte_cuts sorts and dedups
        assert_eq!(p.header_words(), " plain=6:11 cut=0,5");
    }
}