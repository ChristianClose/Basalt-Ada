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
#[path = "../test/test_service_think.rs"]
mod tests;
