#[allow(unused_imports)]
use super::*;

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
