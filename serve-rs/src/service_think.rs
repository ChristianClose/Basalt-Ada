//! The thinking of a reply: the loop watch, a pass's sampling, and the cap a text prompt settles.
//!
//! Faithful Rust port of `phase_sampling`, `ThinkWatch`, and `ServiceThink`'s `_settle_text_cap` and
//! `_ban_reasoning`. `_continuation` — the close that ends a thinking block — lands with the parser-state
//! seam it needs: the reply parsers (`Qwen4Parser`/`GlimmerParser`/`Inkling2`) have no shared
//! `state`/`message_prefix` trait yet.
//!
//! Python tests these only through `Service.run` (there is no direct unit test); these mirrors pin the
//! behaviour the source specifies, and `service.py`'s generation loop is the integration authority.
#![allow(dead_code)] // staged module: `Service.run` that consumes these is not ported yet.

use crate::deepseek41_encoding::py_truthy;
use crate::errors::{overflow_error, ContextOverflow, CTX_SLACK};
use crate::logit_bias::REQUEST_KEY;
use crate::output_parser::ReplyParserState;
use crate::prompt::PromptText;
use crate::service_core::{CoreTokenizer, ServiceCore};
use crate::text::{ControlSource, DetokSource};
use serde_json::{json, Map, Value};

/// Python's `service_think.phase_sampling`: a pass's sampling and whether it runs at the thinking temperature.
/// A request may run its thinking block at `thinking_temperature` and its answer at `temperature`. A pass that
/// starts inside the block samples at the thinking temperature and keeps the closing tag with it; the tag also
/// ends the pass, so the next one starts in the answer phase and takes the answer temperature.
///
/// Returns `(the pass's sampling, whether this pass runs inside the thinking block)`. The sampling is `None` when
/// there was none to render (`service.py`'s `pass_sampling or {}`).
pub fn phase_sampling(
    sampling: Option<&Map<String, Value>>,
    thinking: bool,
    in_thinking: bool,
) -> (Option<Map<String, Value>>, bool) {
    let think_t = sampling.and_then(|s| s.get("thinking_temperature"));
    // Python's `isinstance(think_t, (int, float)) and not isinstance(think_t, bool)`: a JSON bool is a separate
    // variant here, so `is_number` already excludes it.
    let numeric = think_t.is_some_and(|v| v.is_number());
    let phase_thinking = numeric
        && think_t
            .and_then(|v| v.as_f64())
            .is_some_and(|f| f >= 0.0)
        && thinking
        && in_thinking;
    if phase_thinking {
        let mut out = sampling.map(|s| s.clone()).unwrap_or_default();
        if let Some(t) = think_t {
            out.insert("temperature".into(), json!(t.as_f64().unwrap_or(0.0)));
        }
        return (Some(out), true);
    }
    // Not the thinking phase: drop the thinking-only keys so the GEN line does not carry a half-pair.
    if let Some(s) = sampling {
        if s.contains_key("thinking_temperature") || s.contains_key("think_close") {
            let out: Map<String, Value> = s
                .iter()
                .filter(|(key, _)| {
                    key.as_str() != "thinking_temperature"
                        && key.as_str() != "think_close"
                        && key.as_str() != "think_close_seq"
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect();
            return (Some(out), false);
        }
    }
    (sampling.map(|s| s.clone()), false)
}

/// Python's `service_think.ThinkWatch`: reads a reply's thinking for a loop — one token repeated, or code blocks
/// piling up.
#[derive(Default)]
pub struct ThinkWatch {
    /// The token the thinking is repeating, and how often in a row.
    run_id: Option<u32>,
    run_n: u32,
    /// ``` fences counted across token boundaries in reasoning, and the trailing backticks held over.
    fences: usize,
    carry: String,
}

impl ThinkWatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Python's `ThinkWatch.token`: one generated token, read while the parser is (or is not) inside the thinking.
    pub fn token(&mut self, t: u32, reasoning: bool) {
        if reasoning {
            self.run_n = if self.run_id == Some(t) {
                self.run_n + 1
            } else {
                1
            };
            self.run_id = Some(t);
        } else {
            self.run_n = 0;
        }
    }

    /// Python's `ThinkWatch.stagnated`: why the thinking has stalled on code blocks (`""` when it has not) after
    /// this piece of text.
    pub fn stagnated(&mut self, piece: &str, reasoning: bool, max_codeblocks: usize) -> String {
        if !reasoning {
            self.reset_fences();
        } else if max_codeblocks != 0 && !piece.is_empty() {
            let mut scan = std::mem::take(&mut self.carry);
            scan.push_str(piece);
            let mut pos = 0;
            loop {
                match scan[pos..].find("```") {
                    Some(idx) => {
                        self.fences += 1;
                        pos += idx + 3;
                    }
                    None => break,
                }
            }
            let rem = &scan[pos..];
            // Python's `rem[-2:] if rem.endswith("`") else ""`: the last two CHARACTERS.
            self.carry = if rem.ends_with('`') {
                rem.chars().rev().take(2).collect::<String>().chars().rev().collect()
            } else {
                String::new()
            };
            if self.fences / 2 >= max_codeblocks && self.fences % 2 == 0 {
                return format!("completed {} code blocks", self.fences / 2);
            }
        }
        String::new()
    }

    /// Python's `ThinkWatch.reset_fences`.
    pub fn reset_fences(&mut self) {
        self.fences = 0;
        self.carry = String::new();
    }

    /// How many times the looped token repeated (Python's `watch.run_n`).
    pub fn run_n(&self) -> u32 {
        self.run_n
    }
}

/// Python's `ServiceThink._continuation` keyword arguments (its signature is keyword-only). The
/// reply's parser is handed in as a [`ReplyParserState`] so the continuation reads its state the
/// way Python reads `parser.state`; `message_prefix` defaults to `None` for parsers without
/// messages, so only museglimmer-like dialects ever read a prefix.
pub struct ContinuationArgs<'a> {
    /// The turn ended inside the thinking block (Python's `ended_thinking`).
    pub ended_thinking: bool,
    /// The thinking is being wrapped up: budget, loop, or an answer-now ask (Python's `wrap`).
    pub wrap: bool,
    /// The pass stopped at a split tag or character; nothing is emitted (Python's `resumed`).
    pub resumed: bool,
    /// The answer ended inside a quote; the marker continues it as text (Python's `quoted`).
    pub quoted: bool,
    /// The forced call's opening, when a call is forced (Python's `force`). `None` or empty reads
    /// as "no force" throughout, matching Python's `and force` / `force or lead`.
    pub force: Option<String>,
    /// The room left in the context for the answer (Python's `room_left`).
    pub room_left: i64,
    /// The reply's parser (Python's `parser`).
    pub parser: &'a dyn ReplyParserState,
    /// The prompt's tail (Python's `tail`).
    pub tail: &'a str,
    /// The prompt's token count (Python's `n`).
    pub n: i64,
    /// The thinking's token count when the budget ended it; printed (Python's `thought`).
    pub thought: i64,
    /// The thinking's token count; printed (Python's `thinking_n`).
    pub thinking_n: i64,
    /// The thinking looped, repeating one token (Python's `looped`).
    pub looped: bool,
    /// An answer-now ask closes the thinking (Python's `asked`).
    pub asked: bool,
    /// The thinking reopened after an answer or call (Python's `reopened`).
    pub reopened: bool,
    /// The loop's stated reason; printed (Python's `loop_reason`).
    pub loop_reason: Option<String>,
    /// How many times the looped token repeated; printed (Python's `run_n`).
    pub run_n: i64,
    /// The quoted marker, encoded as text (Python's `marker`).
    pub marker: &'a str,
    /// Overrides the dialect's answer lead (Python's `answer_lead`).
    pub answer_lead: Option<&'a str>,
}

/// What a pass that stopped early goes on with (Python's `(extra, close_n, force, stop)`).
pub struct ContinuationEnd {
    /// The token ids to append to the prompt (Python's `extra`).
    pub extra: Vec<u32>,
    /// The ids that close the thinking (Python's `close_n`).
    pub close_n: usize,
    /// What is left to force (Python's `force`); `None` once the close carries it or the pass ended.
    pub force: Option<String>,
    /// "stop" or "room" when the continuation leaves no room to answer, else `None` (Python's `stop`).
    pub stop: Option<&'static str>,
}

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `ServiceThink._settle_text_cap`: the engine settles a text prompt's output cap before
    /// its first token. It answers with the cap of this pass: only a number below what the pass asked
    /// for is a clip (the context's room), and it lowers the total. A pass capped by the thinking
    /// budget comes back as the budget and must not replace the client's cap. Returns
    /// `(max_new, cap, budget, budget_ready)`, or the [`ContextOverflow`] Python's
    /// `raise overflow_error(...)` raises when the whole cap does not fit.
    pub fn settle_text_cap(
        &self,
        ids: &PromptText,
        thinking: bool,
        max_new: i64,
        cap: i64,
        n_pass0: i64,
        budget: Option<i64>,
        budget_ready: bool,
        budget_asked: Option<i64>,
    ) -> Result<(i64, i64, Option<i64>, bool), ContextOverflow> {
        // Python's `ctx = self.engine.max_context or getattr(self.engine, "known_ctx", 0)`.
        let stated = self.engine.max_context();
        let ctx = (if stated != 0 { stated } else { self.engine.known_ctx() }) as i64;
        // Python reads `ids.n` as a plain int: the caller's guard (`ids.n is not None` in
        // `service.py`) means it is the engine's count of this prompt. A `None` would raise
        // TypeError in Python; the 0 here is the stand-in and never reaches the arithmetic.
        let n = ids.n.unwrap_or(0);

        // The engine checked this pass's cap, which a thinking budget may have lowered: the whole
        // cap must fit before a token goes out, as an id prompt's does.
        if !ids.clip && ctx > 0 && n + CTX_SLACK + max_new > ctx {
            return Err(overflow_error(n, max_new, ctx));
        }
        let mut max_new = max_new;
        let mut cap = cap;
        let mut budget = budget;
        let mut budget_ready = budget_ready;
        // Python's `if ids.max_new and ids.max_new < cap`: a set, non-zero cap below this pass's.
        if let Some(engine_cap) = ids.max_new.filter(|v| *v != 0) {
            if engine_cap < cap {
                max_new = max_new.min(n_pass0 + engine_cap);
                cap = engine_cap;
                if thinking && budget_ready {
                    // A budget set from the cap the engine cut goes back to the asked budget.
                    budget = budget_asked;
                    budget_ready = false;
                }
            }
        }
        // When pass 1 was capped by the thinking budget (cap < room), ids.max_new came back
        // unclipped and max_new stayed at ctx - CTX_SLACK; lower it to the actual room left after
        // ids.n so a wrap-up continuation pass does not overflow the context (#595). Python re-reads
        // the engine figures here; they cannot change inside one call, so the value above is used.
        if ids.clip {
            let room = ctx - CTX_SLACK - n;
            if room >= 1 {
                max_new = max_new.min(n_pass0 + room);
            }
        }
        Ok((max_new, cap, budget, budget_ready))
    }

    /// Python's `ServiceThink._ban_reasoning`: keeps the answer phase after a forced close by banning
    /// the thinking header for this turn. The engine must state the capability first — a batch engine
    /// states both `slot_bias` and `logit_bias`; a solo engine that stated a `context` without a
    /// truthy `logit_bias` cannot take a bias. The ban ids join the request's own bias under
    /// [`REQUEST_KEY`] at `-100.0`; the other sampling keys ride along.
    ///
    /// Deviation: Python's bias dict is int-keyed; a JSON object holds string keys only, so ban ids
    /// go in as their decimal text — `logit_bias`'s normalizer parses them back.
    pub fn ban_reasoning(&self, sampling: Option<&Map<String, Value>>) -> Option<Map<String, Value>> {
        // Python's `if self.dialect.reasoning_ban:` — an empty ban bans nothing.
        let ban = self.dialect.reasoning_ban();
        if ban.is_empty() {
            return sampling.map(|s| s.clone());
        }
        // Python's `info = getattr(self.engine, "info", None)` and its capability gate. A missing
        // key reads `None` (falsy) in Python, so a key must be present AND truthy.
        let info = self.engine.info();
        let allowed = if self.engine.batch() != 0 {
            info.as_ref().is_some_and(|m| {
                m.get("slot_bias").is_some_and(|v| py_truthy(v))
                    && m.get("logit_bias").is_some_and(|v| py_truthy(v))
            })
        } else {
            !(info.as_ref().is_some_and(|m| {
                m.contains_key("context") && !m.get("logit_bias").is_some_and(|v| py_truthy(v))
            }))
        };
        if !allowed {
            return sampling.map(|s| s.clone());
        }
        let ban_ids = self.tok.encode(ban, true, &[], &[]);
        if ban_ids.is_empty() {
            return sampling.map(|s| s.clone());
        }
        // Python's `bias = dict(sampling.get(BIAS_KEY) or {})`: the request's own bias, copied.
        let mut bias = match sampling.and_then(|s| s.get(REQUEST_KEY)) {
            Some(Value::Object(object)) => object.clone(),
            _ => Map::new(),
        };
        for token_id in ban_ids {
            bias.insert(token_id.to_string(), json!(-100.0));
        }
        // Python's `sampling = {**sampling, BIAS_KEY: bias}`.
        let mut out = sampling.map(|s| s.clone()).unwrap_or_default();
        out.insert(REQUEST_KEY.into(), Value::Object(bias));
        Some(out)
    }

    /// Python's `ServiceThink._continuation`: the token ids a pass that stopped early goes on
    /// with — the thinking closed (the turn ended in it, the budget or a loop or an answer-now
    /// ask wrapped it up), nothing (the pass stopped at a split tag or character), a quoted marker,
    /// or the forced call's opening. The next prompt extends this one, so the engine keeps its
    /// prefix.
    ///
    /// Deviations: a `None` force where Python would pass `None` into `encode`/`+` (a TypeError)
    /// encodes the empty text instead — the call site only reaches those sites with a real force.
    /// Python's `print(..., flush=True)` becomes `println!`.
    pub fn continuation(&self, args: ContinuationArgs<'_>) -> ContinuationEnd {
        let mut close_n = 0usize;
        // Python's `lead = self.dialect.answer_lead if answer_lead is None else answer_lead`.
        let lead = args.answer_lead.unwrap_or_else(|| self.dialect.answer_lead());
        let mut force = args.force;
        let extra: Vec<u32> = if args.ended_thinking {
            let e = if (self.dialect.thinks_in_blocks() || self.dialect.closes_message_for_call())
                && force.as_deref().is_some_and(|f| !f.is_empty())
            {
                let close_ids = self.tok.encode(self.dialect.reasoning_close(), true, &[], &[]);
                close_n = close_ids.len();
                let mut e = close_ids;
                e.extend(self.tok.encode(force.as_deref().unwrap_or(""), true, &[], &[]));
                e
            } else {
                // Python's `reasoning_close + (force or lead)`.
                let ft = force.as_deref().filter(|f| !f.is_empty()).unwrap_or(lead);
                self.tok.encode(&format!("{}{}", self.dialect.reasoning_close(), ft), true, &[], &[])
            };
            force = None;
            if (args.room_left - e.len() as i64) < 1 {
                return ContinuationEnd { extra: e, close_n, force, stop: Some("stop") };
            }
            println!("[server] the model ended while thinking, closing it for an answer");
            e
        } else if args.wrap {
            let close: String = if args.looped || args.asked {
                self.dialect.reasoning_close().to_string()
            } else {
                let w = self.wrap_up_text();
                if w.is_empty() {
                    self.dialect.reasoning_close().to_string()
                } else {
                    w
                }
            };
            // Python's `closing(text)` nested function: with a force on a block-structured or
            // message-closing dialect the close ids stand alone and the force follows them;
            // otherwise the force (or the lead) is written as text after the close.
            let closing = |text: &str| -> (Vec<u32>, usize, Vec<u32>) {
                if (self.dialect.thinks_in_blocks() || self.dialect.closes_message_for_call())
                    && force.as_deref().is_some_and(|f| !f.is_empty())
                {
                    let ids = self.tok.encode(text, true, &[], &[]);
                    let len = ids.len();
                    let mut e = ids.clone();
                    e.extend(self.tok.encode(force.as_deref().unwrap_or(""), true, &[], &[]));
                    (ids, len, e)
                } else {
                    let ft = force.as_deref().filter(|f| !f.is_empty()).unwrap_or(lead);
                    (Vec::new(), 0, self.tok.encode(&format!("{text}{ft}"), true, &[], &[]))
                }
            };
            let (_, cn, mut e) = closing(&close);
            close_n = cn;
            if close != self.dialect.reasoning_close()
                && ((args.room_left - e.len() as i64) < 1 || !self.wrap_up_fits(args.n + args.room_left))
            {
                // the wrap-up must not cost the answer its room: a small cap closes the thinking plainly
                let (_, cn2, e2) = closing(self.dialect.reasoning_close());
                close_n = cn2;
                e = e2;
            }
            force = None;
            if (args.room_left - e.len() as i64) < 1 {
                return ContinuationEnd { extra: e, close_n, force, stop: Some("room") };
            }
            if args.asked {
                println!("[server] answer now: closing the thinking after {} tokens", args.thinking_n);
            } else if args.looped {
                let reason = match args.loop_reason.as_deref().filter(|r| !r.is_empty()) {
                    Some(r) => r.to_string(),
                    None => format!("repeated one token {} times", args.run_n),
                };
                println!("[server] thinking {reason}, ending it");
            } else if args.reopened {
                println!(
                    "[server] thinking reopened after {} tokens with no answer or call, closing it and forcing a call",
                    args.thinking_n
                );
            } else {
                println!("[server] thinking budget reached ({} tokens), wrapping up", args.thought);
            }
            e
        } else if args.resumed {
            Vec::new()
        } else if args.quoted {
            // the marker as text, so the prompt does not hand the model its own turn-end token
            let e = self.tok.encode(args.marker, false, &[], &[]);
            if (args.room_left - e.len() as i64) < 1 {
                return ContinuationEnd { extra: e, close_n, force, stop: Some("stop") };
            }
            println!("[server] the answer ended inside a quote, continuing after {}", args.marker);
            e
        } else {
            // the thinking closed itself: the call opens after the blank line the template puts
            // before a call (or after closing an open block on a block-structured dialect)
            let mut cn = 0usize;
            let e;
            if (self.dialect.thinks_in_blocks() || self.dialect.closes_message_for_call())
                && args.parser.state() == "content"
            {
                let close_ids = self.tok.encode(self.dialect.reasoning_close(), true, &[], &[]);
                cn = close_ids.len();
                let mut v = close_ids;
                v.extend(self.tok.encode(force.as_deref().unwrap_or(""), true, &[], &[]));
                e = v;
            } else if self.dialect.closes_message_for_call() && args.parser.state() == "header" {
                let prefix = args.parser.message_prefix();
                let close_ids = match prefix.as_deref().filter(|p| !p.is_empty()) {
                    Some(p) => self.tok.encode(p, true, &[], &[]),
                    None => Vec::new(),
                };
                cn = close_ids.len();
                let mut v = close_ids;
                v.extend(self.tok.encode(force.as_deref().unwrap_or(""), true, &[], &[]));
                e = v;
            } else {
                // Python's `"\n" * max(0, call_newlines - trailing) + force`; a None force is the
                // documented TypeError stand-in (empty text).
                let trailing = args.tail.len() - args.tail.trim_end_matches('\n').len();
                let blanks = self.dialect.call_newlines().saturating_sub(trailing);
                let ft = force.as_deref().filter(|f| !f.is_empty()).unwrap_or("");
                e = self.tok.encode(&format!("{}{}", "\n".repeat(blanks), ft), true, &[], &[]);
            }
            close_n = cn;
            force = None;
            if (args.room_left - e.len() as i64) < 1 {
                return ContinuationEnd { extra: e, close_n, force, stop: Some("room") };
            }
            e
        };
        ContinuationEnd { extra, close_n, force, stop: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect::Dialect;
    use crate::museglimmer::{GlimmerParser, M_MESSAGE, MuseGlimmer};
    use crate::prompt::PromptTokenizer;
    use crate::qwen4::Qwen4;
    use crate::service_core::EngineFacts;
    use crate::text::ByteTokenizer;
    use serde_json::json;
    use std::sync::Arc;

    fn sampling(v: serde_json::Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    // ─── phase_sampling ──────────────────────────────────────────────────────

    #[test]
    fn the_thinking_phase_runs_at_the_thinking_temperature() {
        let s = sampling(json!({"temperature": 0.6, "thinking_temperature": 0.9}));
        let (pass, phase) = phase_sampling(Some(&s), true, true);
        assert!(phase);
        let pass = pass.unwrap();
        assert_eq!(pass.get("temperature"), Some(&json!(0.9)));
        assert_eq!(pass.get("thinking_temperature"), Some(&json!(0.9))); // kept with the closing tag
    }

    #[test]
    fn a_negative_or_non_numeric_temperature_is_not_the_phase_and_strips_the_keys() {
        // negative: numeric but below zero
        let s = sampling(json!({"temperature": 0.6, "thinking_temperature": -1, "think_close": 100,
                                "think_close_seq": "623,411"}));
        let (pass, phase) = phase_sampling(Some(&s), true, true);
        assert!(!phase);
        assert_eq!(pass.unwrap(), sampling(json!({"temperature": 0.6})));
        // a JSON bool is not a number (Python's `not isinstance(think_t, bool)`)
        let s = sampling(json!({"thinking_temperature": true, "think_close": 5}));
        let (pass, phase) = phase_sampling(Some(&s), true, true);
        assert!(!phase);
        assert_eq!(pass.unwrap(), sampling(json!({})));
    }

    #[test]
    fn outside_the_thinking_phase_the_answer_sampling_is_kept() {
        // thinking on but not inside the block
        let s = sampling(json!({"temperature": 0.6, "thinking_temperature": 0.9}));
        let (pass, phase) = phase_sampling(Some(&s), true, false);
        assert!(!phase);
        assert_eq!(pass.unwrap(), sampling(json!({"temperature": 0.6})));
        // a bare think_close (no thinking_temperature) is still stripped
        let s = sampling(json!({"temperature": 0.7, "think_close": 100}));
        let (pass, phase) = phase_sampling(Some(&s), false, false);
        assert!(!phase);
        assert_eq!(pass.unwrap(), sampling(json!({"temperature": 0.7})));
    }

    #[test]
    fn sampling_without_thinking_keys_is_returned_unchanged() {
        let s = sampling(json!({"temperature": 0.7}));
        let (pass, phase) = phase_sampling(Some(&s), true, true);
        assert!(!phase);
        assert_eq!(pass.unwrap(), s);
        // no sampling at all
        let (pass, phase) = phase_sampling(None, true, true);
        assert!(!phase);
        assert!(pass.is_none());
    }

    // ─── ThinkWatch ──────────────────────────────────────────────────────────

    #[test]
    fn a_repeated_token_is_counted_as_a_run() {
        let mut watch = ThinkWatch::new();
        watch.token(5, true);
        watch.token(5, true);
        watch.token(5, true);
        assert_eq!((watch.run_id, watch.run_n), (Some(5), 3));
        watch.token(6, true); // a different token restarts the run
        assert_eq!((watch.run_id, watch.run_n), (Some(6), 1));
        watch.token(6, false); // outside the thinking, the run resets
        assert_eq!(watch.run_n, 0);
    }

    #[test]
    fn completed_code_blocks_are_reported_once_the_pair_count_is_reached() {
        let mut watch = ThinkWatch::new();
        assert_eq!(watch.stagnated("```", true, 1), ""); // one fence: not a completed block
        assert_eq!(watch.stagnated("```", true, 1), "completed 1 code blocks"); // two: one block
    }

    #[test]
    fn a_fence_across_a_token_boundary_is_still_counted() {
        let mut watch = ThinkWatch::new();
        // the trailing "``" is carried over, then the next token's leading "`" closes the fence
        assert_eq!(watch.stagnated("x``", true, 2), "");
        assert_eq!(watch.carry, "``");
        assert_eq!(watch.stagnated("`y", true, 2), ""); // forms "```" -> one fence, not a block
        assert_eq!(watch.fences, 1);
    }

    #[test]
    fn leaving_the_thinking_resets_the_fences() {
        let mut watch = ThinkWatch::new();
        watch.stagnated("```", true, 1);
        assert_eq!(watch.fences, 1);
        assert_eq!(watch.stagnated("anything", false, 1), "");
        assert_eq!(watch.fences, 0);
        assert!(watch.carry.is_empty());
    }

    // ─── ServiceThink._settle_text_cap / _ban_reasoning ─────────────────────

    /// A scripted engine's context figures (Python's `max_context or known_ctx`).
    struct CapEngine {
        max_context: u64,
        known_ctx: u64,
    }
    impl EngineFacts for CapEngine {
        fn max_context(&self) -> u64 {
            self.max_context
        }
        fn known_ctx(&self) -> u64 {
            self.known_ctx
        }
    }

    /// The engine's slot count and `info` facts the reasoning ban gates on.
    struct BanEngine {
        batch: u64,
        info: Option<Map<String, Value>>,
    }
    impl EngineFacts for BanEngine {
        fn max_context(&self) -> u64 {
            0
        }
        fn batch(&self) -> u64 {
            self.batch
        }
        fn info(&self) -> Option<Map<String, Value>> {
            self.info.clone()
        }
    }

    /// A dialect whose thinking header is banneable (the default `reasoning_ban` is empty). The
    /// three required methods are never called by the settle or the ban; they stand in blankly.
    struct BanDialect;
    impl Dialect for BanDialect {
        fn reasoning_ban(&self) -> &'static str {
            "<think>"
        }
        fn literal_tags(&self, _controls: &[String]) -> Vec<(String, String)> {
            Vec::new()
        }
        fn video_text(&self, _times: &[f64], _rows: usize) -> String {
            String::new()
        }
        fn forced_opening(&self, _name: Option<&str>) -> String {
            String::new()
        }
    }

    /// A prompt tokenizer the settle never calls; the prompt's `n`/`max_new` are set directly.
    struct NoTokenizer;
    impl PromptTokenizer for NoTokenizer {
        fn encode(&self, _text: &str, _parse_special: bool, _plain: &[(i64, i64)], _cuts: &[i64]) -> Vec<u32> {
            Vec::new()
        }
    }

    fn cap_core(max_context: u64, known_ctx: u64) -> ServiceCore<ByteTokenizer> {
        let eng: Arc<dyn EngineFacts> = Arc::new(CapEngine { max_context, known_ctx });
        ServiceCore::new(eng, ByteTokenizer, Box::new(Qwen4::new()), "m", None)
    }

    fn ban_core(batch: u64, info: Option<Map<String, Value>>) -> ServiceCore<ByteTokenizer> {
        let eng: Arc<dyn EngineFacts> = Arc::new(BanEngine { batch, info });
        ServiceCore::new(eng, ByteTokenizer, Box::new(BanDialect), "m", None)
    }

    fn prompt(clip: bool, n: Option<i64>, max_new: Option<i64>) -> PromptText {
        let mut ids =
            PromptText::new(Box::new(NoTokenizer), String::new(), Vec::new(), String::new(), clip, Vec::new());
        ids.n = n;
        ids.max_new = max_new;
        ids
    }

    #[test]
    fn a_cap_that_does_not_fit_the_context_overflows() {
        // n=50 + CTX_SLACK(8) + max_new=60 = 118 > ctx=100, on an unclipped prompt.
        let core = cap_core(100, 0);
        let ids = prompt(false, Some(50), None);
        let err = core
            .settle_text_cap(&ids, false, 60, 100, 0, None, false, None)
            .unwrap_err();
        assert_eq!((err.prompt, err.context, err.max_new), (50, 100, Some(60)));
    }

    #[test]
    fn a_cap_that_fits_is_returned_unchanged() {
        // n=50 + 8 + 40 = 98 <= 100: nothing moves, the budget is not ready to be touched.
        let core = cap_core(100, 0);
        let ids = prompt(false, Some(50), None);
        let (max_new, cap, budget, ready) = core
            .settle_text_cap(&ids, false, 40, 100, 0, Some(7), true, Some(9))
            .unwrap();
        assert_eq!((max_new, cap, budget, ready), (40, 100, Some(7), true));
    }

    #[test]
    fn the_engine_cap_cuts_the_total_and_sends_the_budget_back() {
        // ids.max_new=20 < cap=100: max_new = min(50, n_pass0 10 + 20) = 30, cap = 20, and a
        // budget set from the cap the engine cut returns to the asked budget.
        let core = cap_core(1000, 0);
        let ids = prompt(false, Some(50), Some(20));
        let (max_new, cap, budget, ready) = core
            .settle_text_cap(&ids, true, 50, 100, 10, Some(5), true, Some(7))
            .unwrap();
        assert_eq!((max_new, cap, budget, ready), (30, 20, Some(7), false));
    }

    #[test]
    fn a_budget_that_is_not_ready_stays_put_under_the_engine_cap() {
        let core = cap_core(1000, 0);
        let ids = prompt(false, Some(50), Some(20));
        let (max_new, cap, budget, ready) = core
            .settle_text_cap(&ids, true, 50, 100, 10, Some(5), false, Some(7))
            .unwrap();
        assert_eq!((max_new, cap, budget, ready), (30, 20, Some(5), false));
    }

    #[test]
    fn a_zero_or_higher_engine_cap_is_not_a_clip() {
        let core = cap_core(1000, 0);
        // ids.max_new == 0 is Python-falsy: no cut, no budget swap.
        let ids = prompt(false, Some(50), Some(0));
        let (max_new, cap, budget, ready) = core
            .settle_text_cap(&ids, true, 50, 100, 10, Some(5), true, Some(7))
            .unwrap();
        assert_eq!((max_new, cap, budget, ready), (50, 100, Some(5), true));
        // ids.max_new at or above cap: no cut either.
        let ids = prompt(false, Some(50), Some(100));
        let (max_new, cap, budget, ready) = core
            .settle_text_cap(&ids, true, 50, 100, 10, Some(5), true, Some(7))
            .unwrap();
        assert_eq!((max_new, cap, budget, ready), (50, 100, Some(5), true));
    }

    #[test]
    fn a_clipped_prompt_is_cut_to_the_room_the_context_leaves() {
        // ctx=100, n=50: room = 100 - 8 - 50 = 42; max_new = min(100, n_pass0 10 + 42) = 52.
        // The unclipped overflow check does not run for a clipped prompt.
        let core = cap_core(100, 0);
        let ids = prompt(true, Some(50), None);
        let (max_new, ..) = core
            .settle_text_cap(&ids, false, 100, 100, 10, None, false, None)
            .unwrap();
        assert_eq!(max_new, 52);
    }

    #[test]
    fn a_clipped_prompt_with_no_room_is_left_alone() {
        // ctx=100, n=95: room = -3, so nothing is cut.
        let core = cap_core(100, 0);
        let ids = prompt(true, Some(95), None);
        let (max_new, ..) = core
            .settle_text_cap(&ids, false, 100, 100, 10, None, false, None)
            .unwrap();
        assert_eq!(max_new, 100);
    }

    #[test]
    fn the_known_context_stands_in_when_the_engine_states_no_max_context() {
        // max_context=0 -> ctx = known_ctx = 200; n=50 + 8 + 100 = 158 <= 200 fits.
        let core = cap_core(0, 200);
        let ids = prompt(false, Some(50), None);
        let (max_new, ..) = core
            .settle_text_cap(&ids, false, 100, 100, 0, None, false, None)
            .unwrap();
        assert_eq!(max_new, 100);
    }

    #[test]
    fn a_solo_engine_without_capability_facts_takes_the_ban() {
        // No info at all: Python's `not (isinstance(info, dict) and ...)` is `not False`, so the
        // ban is allowed and joins an empty bias.
        let core = ban_core(0, None);
        let out = core.ban_reasoning(Some(&Map::new())).unwrap();
        let bias = out.get(REQUEST_KEY).and_then(|v| v.as_object()).unwrap();
        // The ban code encodes through the `CoreTokenizer` bound; UFCS pins the same method here
        // (the concrete `ByteTokenizer`'s inherent `encode` takes a `plain` argument and would
        // shadow the trait method).
        let expected = CoreTokenizer::encode(&core.tok, "<think>", true, &[], &[]);
        assert!(!expected.is_empty());
        for id in &expected {
            assert_eq!(bias.get(&id.to_string()), Some(&json!(-100.0)));
        }
    }

    #[test]
    fn a_solo_engine_that_stated_a_context_without_a_logit_bias_cannot_take_one() {
        // "context" present, "logit_bias" missing (falsy): not allowed, sampling rides through.
        let mut info = Map::new();
        info.insert("context".into(), json!(4096));
        let core = ban_core(0, Some(info));
        let s = sampling(json!({"temperature": 0.6}));
        assert_eq!(core.ban_reasoning(Some(&s)).unwrap(), s);
    }

    #[test]
    fn a_solo_engine_that_stated_a_logit_bias_takes_the_ban() {
        let mut info = Map::new();
        info.insert("context".into(), json!(4096));
        info.insert("logit_bias".into(), json!(151936));
        let core = ban_core(0, Some(info));
        let out = core.ban_reasoning(Some(&sampling(json!({"temperature": 0.6})))).unwrap();
        assert_eq!(out.get("temperature"), Some(&json!(0.6)));
        assert!(out.get(REQUEST_KEY).and_then(|v| v.as_object()).is_some());
    }

    #[test]
    fn a_batch_engine_must_state_both_slot_and_logit_bias() {
        let mut both = Map::new();
        both.insert("slot_bias".into(), json!(4));
        both.insert("logit_bias".into(), json!(151936));
        let core = ban_core(4, Some(both));
        assert!(core.ban_reasoning(Some(&Map::new())).unwrap().contains_key(REQUEST_KEY));

        // slot_bias stated but 0 (falsy): not allowed.
        let mut half = Map::new();
        half.insert("slot_bias".into(), json!(0));
        half.insert("logit_bias".into(), json!(151936));
        let core = ban_core(4, Some(half));
        let s = Map::new();
        assert_eq!(core.ban_reasoning(Some(&s)).unwrap(), s);

        // No info at all on a batch engine: not allowed.
        let core = ban_core(4, None);
        assert_eq!(core.ban_reasoning(Some(&s)).unwrap(), s);
    }

    #[test]
    fn the_request_s_own_bias_rides_along_with_the_ban() {
        let core = ban_core(0, None);
        let mut s = Map::new();
        s.insert(REQUEST_KEY.into(), json!({"5": 1.0}));
        s.insert("temperature".into(), json!(0.6));
        let out = core.ban_reasoning(Some(&s)).unwrap();
        let bias = out.get(REQUEST_KEY).and_then(|v| v.as_object()).unwrap();
        assert_eq!(bias.get("5"), Some(&json!(1.0))); // the request's own entry survives
        for id in &CoreTokenizer::encode(&core.tok, "<think>", true, &[], &[]) {
            assert_eq!(bias.get(&id.to_string()), Some(&json!(-100.0)));
        }
        assert_eq!(out.get("temperature"), Some(&json!(0.6)));
    }

    #[test]
    fn a_dialect_without_a_ban_leaves_the_sampling_alone() {
        // Qwen4's default reasoning_ban is empty: nothing is banned, sampling rides through.
        let core = cap_core(0, 0);
        let s = sampling(json!({"temperature": 0.6}));
        assert_eq!(core.ban_reasoning(Some(&s)).unwrap(), s);
        assert!(core.ban_reasoning(None).is_none());
    }

    // ─── ServiceThink._continuation ──────────────────────────────────────────

    /// A parser whose state and message prefix the test scripts (Python's `parser`).
    struct ScriptParser {
        state: &'static str,
        prefix: Option<String>,
    }
    impl ReplyParserState for ScriptParser {
        fn state(&self) -> &'static str {
            self.state
        }
        fn message_prefix(&self) -> Option<String> {
            self.prefix.clone()
        }
    }

    /// A dialect that closes its message for a call (Python's `closes_message_for_call`) with its
    /// own reasoning close. The three required methods are never called by the continuation.
    struct CloseDialect;
    impl Dialect for CloseDialect {
        fn reasoning_close(&self) -> &'static str {
            "<|close|>"
        }
        fn closes_message_for_call(&self) -> bool {
            true
        }
        fn literal_tags(&self, _controls: &[String]) -> Vec<(String, String)> {
            Vec::new()
        }
        fn video_text(&self, _times: &[f64], _rows: usize) -> String {
            String::new()
        }
        fn forced_opening(&self, _name: Option<&str>) -> String {
            String::new()
        }
    }

    fn cont_core(dialect: Box<dyn Dialect + Send + Sync>) -> ServiceCore<ByteTokenizer> {
        let eng: Arc<dyn EngineFacts> = Arc::new(CapEngine { max_context: 0, known_ctx: 0 });
        ServiceCore::new(eng, ByteTokenizer, dialect, "m", None)
    }

    /// Python's `_continuation` keyword arguments, every early-stop flag off and there is room to
    /// answer: the test turns on the one branch it checks.
    fn cont_args<'a>(
        parser: &'a dyn ReplyParserState,
        force: Option<String>,
        room_left: i64,
    ) -> ContinuationArgs<'a> {
        ContinuationArgs {
            ended_thinking: false,
            wrap: false,
            resumed: false,
            quoted: false,
            force,
            room_left,
            parser,
            tail: "",
            n: 0,
            thought: 0,
            thinking_n: 0,
            looped: false,
            asked: false,
            reopened: false,
            loop_reason: None,
            run_n: 0,
            marker: "",
            answer_lead: None,
        }
    }

    #[test]
    fn an_open_commentary_message_is_closed_before_the_forced_call() {
        // Mirrors test_museglimmer_dialect.py::ForcedCall: a forced call after the model opened a
        // commentary message closes the message first, so the call is a message of its own.
        let tools = vec![json!({"name": "get_weather"})];
        let mut parser = GlimmerParser::new(true, Some(&tools), true);
        parser.feed(&format!(" to=commentary{M_MESSAGE}Checking."));
        assert_eq!(parser.state(), "content"); // the open commentary message is content
        let core = cont_core(Box::new(MuseGlimmer::new()));
        let force = core.dialect.forced_opening(Some("get_weather"));
        // Room is generous: the real tokenizer byte-encodes the close and the forced opening, so
        // Python's 100 (paired with its fake one-token-per-text tokenizer) would read as "room".
        let args = cont_args(&parser, Some(force.clone()), 100_000);
        let end = core.continuation(args);
        // The close carries the message end; the forced call's opening follows it.
        let close_ids = CoreTokenizer::encode(&core.tok, core.dialect.reasoning_close(), true, &[], &[]);
        assert_eq!(end.close_n, close_ids.len());
        let want: Vec<u32> =
            [close_ids.clone(), CoreTokenizer::encode(&core.tok, &force, true, &[], &[])].concat();
        assert_eq!(end.extra, want);
        assert_eq!((end.stop, end.force), (None, None));
    }

    #[test]
    fn a_thinking_that_ended_closes_it_for_an_answer() {
        let core = cont_core(Box::new(CloseDialect));
        let parser = ScriptParser { state: "reasoning", prefix: None };
        let mut args = cont_args(&parser, Some("<call>".to_string()), 100);
        args.ended_thinking = true;
        let end = core.continuation(args);
        let close_ids = CoreTokenizer::encode(&core.tok, "<|close|>", true, &[], &[]);
        assert_eq!(end.close_n, close_ids.len());
        let want = [close_ids, CoreTokenizer::encode(&core.tok, "<call>", true, &[], &[])].concat();
        assert_eq!(end.extra, want);
        assert_eq!((end.stop, end.force), (None, None));
    }

    #[test]
    fn a_forced_call_with_no_room_stops() {
        let core = cont_core(Box::new(CloseDialect));
        let parser = ScriptParser { state: "reasoning", prefix: None };
        let mut args = cont_args(&parser, Some("<call>".to_string()), 1);
        args.ended_thinking = true;
        let end = core.continuation(args);
        assert_eq!(end.stop, Some("stop"));
        assert_eq!(end.force, None);
    }

    #[test]
    fn the_header_branch_closes_with_the_message_prefix() {
        let core = cont_core(Box::new(CloseDialect));
        let parser = ScriptParser { state: "header", prefix: Some("<prefix>".to_string()) };
        let mut args = cont_args(&parser, Some("<call>".to_string()), 100);
        let end = core.continuation(args);
        let prefix_ids = CoreTokenizer::encode(&core.tok, "<prefix>", true, &[], &[]);
        assert_eq!(end.close_n, prefix_ids.len());
        let want = [prefix_ids, CoreTokenizer::encode(&core.tok, "<call>", true, &[], &[])].concat();
        assert_eq!(end.extra, want);
        assert_eq!((end.stop, end.force), (None, None));
    }

    #[test]
    fn a_plain_dialect_opens_the_call_after_blank_lines() {
        // Qwen4: neither thinks_in_blocks nor closes_message_for_call; call_newlines defaults to 2.
        let core = cont_core(Box::new(Qwen4::new()));
        let parser = ScriptParser { state: "content", prefix: None };
        let mut args = cont_args(&parser, Some("<call>".to_string()), 100);
        args.tail = "\n";
        let end = core.continuation(args);
        // tail ends in one newline: call_newlines(2) - 1 = one blank line, then the forced opening.
        let want = CoreTokenizer::encode(&core.tok, "\n<call>", true, &[], &[]);
        assert_eq!(end.extra, want);
        assert_eq!((end.close_n, end.stop, end.force), (0, None, None));
    }

    #[test]
    fn a_quoted_marker_continues_the_answer_as_text() {
        let core = cont_core(Box::new(Qwen4::new()));
        let parser = ScriptParser { state: "content", prefix: None };
        let mut args = cont_args(&parser, None, 100);
        args.quoted = true;
        args.marker = "\"quote\"";
        let end = core.continuation(args);
        // The marker as text (parse_special=False): the prompt does not hand the model its turn-end.
        let want = CoreTokenizer::encode(&core.tok, "\"quote\"", false, &[], &[]);
        assert_eq!(end.extra, want);
        assert_eq!((end.close_n, end.stop, end.force), (0, None, None));
    }

    #[test]
    fn a_resumed_pass_emits_nothing_and_keeps_the_force() {
        let core = cont_core(Box::new(Qwen4::new()));
        let parser = ScriptParser { state: "content", prefix: None };
        let mut args = cont_args(&parser, Some("FORCE".to_string()), 100);
        args.resumed = true;
        let end = core.continuation(args);
        assert!(end.extra.is_empty());
        assert_eq!((end.close_n, end.stop), (0, None));
        // force is NOT cleared on the resumed branch (Python returns it unchanged).
        assert_eq!(end.force.as_deref(), Some("FORCE"));
    }

    #[test]
    fn a_loop_closes_the_thinking_with_the_plain_close() {
        let core = cont_core(Box::new(CloseDialect));
        let parser = ScriptParser { state: "reasoning", prefix: None };
        let mut args = cont_args(&parser, Some("<call>".to_string()), 100);
        args.wrap = true;
        args.looped = true;
        args.run_n = 3;
        let end = core.continuation(args);
        // looped: the plain reasoning_close, and the forced opening after it.
        let close_ids = CoreTokenizer::encode(&core.tok, "<|close|>", true, &[], &[]);
        assert_eq!(end.close_n, close_ids.len());
        let want = [close_ids, CoreTokenizer::encode(&core.tok, "<call>", true, &[], &[])].concat();
        assert_eq!(end.extra, want);
        assert_eq!((end.stop, end.force), (None, None));
    }
}