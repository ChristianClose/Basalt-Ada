//! The batch-protocol codec: pure construction and parsing of the engine's batch and prompt-read
//! protocol lines.
//!
//! These are the line-level helpers the batched run (`EngineBatch.generate_batched`, `process_batch.py`)
//! and the `EngineSlots` IO methods (`process_slots.py`) build on, ported ahead of the IO machinery so
//! the protocol itself is pinned and testable without a live engine:
//!
//! * `_hold_prompt` — the `PROMPT`/`PROMPTI` payload and the engine's `PROMPT <handle> <n>` /
//!   `PROMPT ERR <msg>` reply.
//! * `_meet` — the engine's `PMATCH <handle> <match:held[:turn]> ...` reply.
//! * `_note_live` / `_note_read` — the `PL <position> <total> <ms> <tok/s>` read line.
//! * `_note_resume` — the `RESUME <reused> [<prompt> <cap>]` line.
//! * `generate_batched`'s `ref()` (where a `GEN` line keeps its ids) and `gen_keys()` (the grammar's
//!   prompt-end marker on a continued run).
//!
//! TODO(p4-engine-slots): wired by the `EngineSlots` IO half and `EngineBatch.generate_batched` (not
//! yet ported); `#![allow(dead_code)]` until then.

#![allow(dead_code)] // TODO(p4-engine-slots): wired by the EngineSlots IO half + generate_batched

use std::collections::HashSet;

use crate::engine_slots::is_digit_word;

/// The `PROMPT` payload handing the engine a text prompt: `PROMPT <byte-len><header-words>\n<body>`
/// (Python `_hold_prompt`, the `PromptText` branch). `header_words` is the ` plain=a:b,... cut=c,...`
/// suffix `PromptText.header_words()` produces (empty when the prompt has no plain spans or cuts);
/// `<byte-len>` is the UTF-8 byte length of `body`.
pub fn prompt_payload(body: &str, header_words: &str) -> String {
    format!("PROMPT {}{}\n{}", body.len(), header_words, body)
}

/// The `PROMPTI` payload handing the engine an id prompt (a picture's request, a continued one):
/// `PROMPTI[ img] <comma-separated ids>\n` (Python `_hold_prompt`, the ids branch). `img` marks a
/// prompt whose embeddings should be kept.
pub fn prompt_ids_payload(ids: &[i64], embeddings: bool) -> String {
    let img = if embeddings { " img" } else { "" };
    let joined: Vec<String> = ids.iter().map(|token| token.to_string()).collect();
    format!("PROMPTI{} {}\n", img, joined.join(","))
}

/// The engine's answer to a held prompt.
#[derive(Clone, Debug, PartialEq)]
pub enum PromptReply {
    /// `PROMPT <handle> <n>` — the prompt is held as `handle` and counts `n` tokens.
    Held { handle: i64, tokens: i64 },
    /// `PROMPT ERR <msg>` — the engine refused the prompt; `msg` feeds `request_err`.
    Refused(String),
    /// A reply that is neither — Python raises `EngineError` (the reply was not understood).
    BadReply,
}

/// Parse the engine's reply to a held prompt (Python `_hold_prompt`'s reply handling). The message of
/// a `PROMPT ERR` reply is everything after the literal `PROMPT ERR ` prefix, trimmed, exactly as
/// Python slices `line[len("PROMPT ERR "):]`.
pub fn parse_prompt_reply(line: &str) -> PromptReply {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.get(1) == Some(&"ERR") {
        let rest = line.get("PROMPT ERR ".len()..).unwrap_or("");
        return PromptReply::Refused(rest.trim().to_string());
    }
    match (
        fields.get(1).and_then(|v| v.parse().ok()),
        fields.get(2).and_then(|v| v.parse().ok()),
    ) {
        (Some(handle), Some(tokens)) => PromptReply::Held { handle, tokens },
        _ => PromptReply::BadReply,
    }
}

/// What the engine's `PMATCH` reply says about each slot.
#[derive(Clone, Debug, PartialEq)]
pub struct PmatchMatch {
    /// Per slot: the tokens of the held prompt that slot's idle conversation covers.
    pub meet: Vec<usize>,
    /// The slots whose latest turn this prompt keeps (a `:turn` marker on their word).
    pub turns: HashSet<usize>,
    /// Per slot: what the engine says the idle slot holds. The caller applies this to `slot_held`
    /// only for slots that are not busy (Python `_meet`'s `if not self.slot_busy[b]` guard).
    pub held: Vec<usize>,
}

/// The engine's answer to a `PMATCH`.
#[derive(Clone, Debug, PartialEq)]
pub enum PmatchReply {
    /// `PMATCH <handle> <match:held[:turn]> ...` — one word per slot, up to `batch` of them.
    Matched(PmatchMatch),
    /// `ERR <msg>` — the engine refused; `msg` feeds `request_err`.
    Refused(String),
    /// A malformed reply — Python raises `EngineError` (a word is not `int:int` pairs).
    BadReply,
}

/// Parse the engine's `PMATCH` reply (Python `_meet`). Words are taken from field 2 up to `batch`
/// words; a short reply leaves the remaining slots at zero, as Python's `[0] * self.batch` does. A
/// word `"<match>:<held>"` optionally carries a `":turn"` suffix marking the slot's latest turn.
pub fn parse_pmatch_reply(line: &str, batch: usize) -> PmatchReply {
    if let Some(rest) = line.strip_prefix("ERR") {
        return PmatchReply::Refused(rest.trim().to_string());
    }
    let fields: Vec<&str> = line.split_whitespace().collect();
    let mut meet = vec![0usize; batch];
    let mut held = vec![0usize; batch];
    let mut turns = HashSet::new();
    for (b, word) in fields.iter().skip(2).take(batch).enumerate() {
        let (base, is_turn) = match word.strip_suffix(":turn") {
            Some(stripped) => (stripped, true),
            None => (*word, false),
        };
        let mut parts = base.split(':');
        let parsed = match (parts.next(), parts.next()) {
            (Some(m), Some(h)) => match (m.parse::<usize>(), h.parse::<usize>()) {
                (Ok(m), Ok(h)) => Some((m, h)),
                _ => None,
            },
            _ => None,
        };
        match parsed {
            Some((m, h)) => {
                meet[b] = m;
                held[b] = h;
                if is_turn {
                    turns.insert(b);
                }
            }
            None => return PmatchReply::BadReply,
        }
    }
    PmatchReply::Matched(PmatchMatch { meet, turns, held })
}

/// A prompt-read progress line (`PL`): the display's position and speed inside a chunk (Python
/// `_note_live` on top of `_note_read`). `position`/`total` are the chunk progress; `ms` is the read
/// time so far and `tok_s` the instantaneous speed, each absent when the engine omits it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveProgress {
    pub position: i64,
    pub total: i64,
    pub ms: Option<f64>,
    pub tok_s: Option<f64>,
}

/// Parse a `PL <position> <total> <ms> <tok/s>` line (Python `_note_live`). It is a progress line
/// only when it carries at least five fields and both counts are digits; `ms` and `tok/s` are
/// optional floats (Python's `try/except` around `float(f[3])` / `float(f[4])`).
pub fn parse_live_line(line: &str) -> Option<LiveProgress> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 5 || !is_digit_word(fields[1]) || !is_digit_word(fields[2]) {
        return None;
    }
    Some(LiveProgress {
        position: fields[1].parse().ok()?,
        total: fields[2].parse().ok()?,
        ms: fields.get(3).and_then(|v| v.parse().ok()),
        tok_s: fields.get(4).and_then(|v| v.parse().ok()),
    })
}

/// A `RESUME <reused> [<prompt> <cap>]` line: reused prefix tokens and, when both are positive, the
/// post-respell effective prompt length and cap (Python `_note_resume`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResumeFacts {
    pub cache: i64,
    pub prompt: Option<i64>,
    pub cap: Option<i64>,
}

/// Parse a `RESUME` line (Python `_note_resume`). `cache` is the reused count; `prompt`/`cap` are
/// recorded only when the line carries both and both are positive.
pub fn parse_resume_line(line: &str) -> Option<ResumeFacts> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    let cache = fields.get(1).and_then(|v| v.parse().ok())?;
    let mut prompt = None;
    let mut cap = None;
    if fields.len() >= 4 {
        if let (Some(p), Some(c)) = (
            fields.get(2).and_then(|v| v.parse().ok()),
            fields.get(3).and_then(|v| v.parse().ok()),
        ) {
            if p > 0 && c > 0 {
                prompt = Some(p);
                cap = Some(c);
            }
        }
    }
    Some(ResumeFacts { cache, prompt, cap })
}

/// Where a `GEN` line keeps its ids: `#<handle>` plus the tokens an earlier run of this request
/// generated (`+#tok,#tok`, Python `generate_batched`'s `ref()`).
pub fn gen_ref(handle: i64, extra: &[i64]) -> String {
    if extra.is_empty() {
        format!("#{handle}")
    } else {
        let tokens: Vec<String> = extra.iter().map(|token| token.to_string()).collect();
        format!("#{handle}+{}", tokens.join(","))
    }
}

/// The sampling keys a run is sent with, adding the grammar's prompt-end marker when this run
/// continues after tokens were generated (Python `generate_batched`'s `gen_keys()`): ` gprompt=<n>`
/// only when the keys carry a grammar, the run has generated `out`, and no ` gprompt=` is there yet.
pub fn gen_keys_with_gprompt(keys: &str, has_generated: bool, n: usize) -> String {
    if has_generated && keys.contains(" grammar=") && !keys.contains(" gprompt=") {
        format!("{} gprompt={}", keys, n)
    } else {
        keys.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_prompt_is_handed_over_with_its_byte_length_and_header() {
        assert_eq!(
            prompt_payload("hello", ""),
            "PROMPT 5\nhello"
        );
        assert_eq!(
            prompt_payload("hello", " plain=0:5"),
            "PROMPT 5 plain=0:5\nhello"
        );
        // The byte length counts UTF-8 bytes, not characters.
        assert_eq!(prompt_payload("héllo", ""), "PROMPT 6\nhéllo");
    }

    #[test]
    fn an_id_prompt_is_handed_over_as_comma_separated_ids() {
        assert_eq!(prompt_ids_payload(&[1, 2, 3], false), "PROMPTI 1,2,3\n");
        assert_eq!(prompt_ids_payload(&[7], true), "PROMPTI img 7\n");
        assert_eq!(prompt_ids_payload(&[], false), "PROMPTI \n");
    }

    #[test]
    fn a_held_prompt_reply_carries_the_handle_and_its_token_count() {
        assert_eq!(
            parse_prompt_reply("PROMPT 1 128"),
            PromptReply::Held { handle: 1, tokens: 128 }
        );
        assert_eq!(
            parse_prompt_reply("PROMPT ERR context overflow"),
            PromptReply::Refused("context overflow".to_string())
        );
        assert_eq!(parse_prompt_reply("PROMPT x 128"), PromptReply::BadReply);
        assert_eq!(parse_prompt_reply("PROMPT 1"), PromptReply::BadReply);
    }

    #[test]
    fn a_pmatch_reply_reports_what_each_slot_covers() {
        // The engine_slots.rs fixture shape: one slot covering a long prefix, the rest empty.
        assert_eq!(
            parse_pmatch_reply("PMATCH 1 584157:585600 0:0 0:0", 3),
            PmatchReply::Matched(PmatchMatch {
                meet: vec![584157, 0, 0],
                turns: HashSet::new(),
                held: vec![585600, 0, 0],
            })
        );
        // A `:turn` marker marks the slot's latest turn.
        let matched = parse_pmatch_reply("PMATCH 2 10:20:turn 0:0", 2);
        match matched {
            PmatchReply::Matched(m) => {
                assert_eq!(m.meet, vec![10, 0]);
                assert_eq!(m.held, vec![20, 0]);
                assert_eq!(m.turns, [0].into_iter().collect());
            }
            other => panic!("expected a match, got {other:?}"),
        }
        // A short reply leaves the remaining slots at zero; a malformed word is a bad reply.
        assert_eq!(
            parse_pmatch_reply("PMATCH 1 5:5", 3),
            PmatchReply::Matched(PmatchMatch {
                meet: vec![5, 0, 0],
                turns: HashSet::new(),
                held: vec![5, 0, 0],
            })
        );
        assert_eq!(parse_pmatch_reply("PMATCH 1 junk", 2), PmatchReply::BadReply);
        assert_eq!(
            parse_pmatch_reply("ERR no such prompt", 2),
            PmatchReply::Refused("no such prompt".to_string())
        );
    }

    #[test]
    fn a_pl_line_reports_the_read_position_and_speed() {
        assert_eq!(
            parse_live_line("PL 10 100 5.0 20.0"),
            Some(LiveProgress {
                position: 10,
                total: 100,
                ms: Some(5.0),
                tok_s: Some(20.0),
            })
        );
        // Too few fields, or a non-digit count: not a progress line.
        assert_eq!(parse_live_line("PL 10 100"), None);
        assert_eq!(parse_live_line("PL 10 100 5.0"), None); // four fields: no speed slot at all
        assert_eq!(parse_live_line("PL x 100 5.0 20.0"), None);
        // The speed field is present but unparseable: the read still counts, the speed reads as absent.
        assert_eq!(
            parse_live_line("PL 10 100 5.0 xyz"),
            Some(LiveProgress {
                position: 10,
                total: 100,
                ms: Some(5.0),
                tok_s: None,
            })
        );
    }

    #[test]
    fn a_resume_line_reports_the_reused_prefix_and_effective_prompt() {
        assert_eq!(parse_resume_line("RESUME 42"), Some(ResumeFacts { cache: 42, prompt: None, cap: None }));
        assert_eq!(
            parse_resume_line("RESUME 42 100 200"),
            Some(ResumeFacts { cache: 42, prompt: Some(100), cap: Some(200) })
        );
        // An effective prompt or cap of zero is not recorded.
        assert_eq!(
            parse_resume_line("RESUME 42 0 200"),
            Some(ResumeFacts { cache: 42, prompt: None, cap: None })
        );
        assert_eq!(parse_resume_line("RESUME"), None);
    }

    #[test]
    fn a_gen_line_refers_to_its_prompt_by_handle_and_earlier_tokens() {
        assert_eq!(gen_ref(5, &[]), "#5");
        assert_eq!(gen_ref(5, &[11, 22]), "#5+11,22");
    }

    #[test]
    fn a_continued_run_tells_the_grammar_where_the_prompt_ends() {
        // Every sampling key carries a leading space, so a grammar key reads as " grammar=...".
        let keys = " temperature=0.5 grammar=json schema=x";
        assert_eq!(
            gen_keys_with_gprompt(keys, true, 42),
            " temperature=0.5 grammar=json schema=x gprompt=42"
        );
        // No grammar, or already marked, or nothing generated yet: the keys stand as they are.
        assert_eq!(gen_keys_with_gprompt(" temperature=0.5", true, 42), " temperature=0.5");
        assert_eq!(
            gen_keys_with_gprompt(" grammar=json gprompt=7", true, 42),
            " grammar=json gprompt=7"
        );
        assert_eq!(gen_keys_with_gprompt(keys, false, 42), keys);
    }
}