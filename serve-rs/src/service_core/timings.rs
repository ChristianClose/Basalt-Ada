#[allow(unused_imports)]
use super::*;

/// A request's `timings` in llama.cpp's names (Python's `request_timings` result dict). The `Option`s model
/// both "key absent" and "key present but None" exactly as the Python dict does: `read_ms`/`read_per_second`
/// are absent unless the engine reported a read time; `decode_windows` absent without windows; the draft
/// counts absent without `drafts_offered`; `prompt_per_token_ms`/`prompt_per_second`/`predicted_*` are
/// always keys, with `None` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Timings {
    pub cache_n: i64,
    pub prompt_n: i64,
    pub prompt_ms: f64,
    pub prompt_per_token_ms: Option<f64>,
    pub prompt_per_second: Option<f64>,
    pub predicted_n: i64,
    pub predicted_ms: f64,
    pub predicted_per_token_ms: Option<f64>,
    pub predicted_per_second: Option<f64>,
    pub read_ms: Option<f64>,
    pub read_per_second: Option<f64>,
    /// (decode_windows, decode_window_tokens).
    pub decode_windows: Option<(i64, i64)>,
    pub draft_n: Option<i64>,
    pub draft_n_accepted: Option<i64>,
}

/// A request's `timings` in llama.cpp's names from the engine's DONE figures; `None` without an engine
/// clock (Python's `request_timings`). `windows`/`window_tokens` are the request's window tallies (0: none).
pub fn request_timings(prompt_tokens: i64, generated: i64, last: &RunStats, windows: i64, window_tokens: i64) -> Option<Timings> {
    let prompt_ms = last.prompt_ms?; // Python: `if last.get("prompt_ms") is None: return None`
    let cache_n = last.reused.unwrap_or(0);
    let prompt_n = (prompt_tokens - cache_n).max(0);
    let decode_ms = last.decode_ms.unwrap_or(0.0);
    // The engine's count gives the rate (Python's `int(last.get("generated") or generated)`).
    let decoded = last.generated.filter(|g| *g != 0).unwrap_or(generated);
    let read_ms = last.read_ms;
    // The rate's numerator: the tokens read by exactly the runs whose times sum into read_ms — the merged
    // request figure (`read_n`), or, in a line no merge touched, the last run's own `prompt_read`, which
    // pairs with its own `read_ms`.
    let read_n = last.read_n.unwrap_or_else(|| last.prompt_read.unwrap_or(0));
    Some(Timings {
        cache_n,
        prompt_n,
        prompt_ms: py_round(prompt_ms, 1),
        prompt_per_token_ms: if prompt_n != 0 { Some(py_round(prompt_ms / prompt_n as f64, 3)) } else { None },
        prompt_per_second: if prompt_n != 0 && prompt_ms > 0.0 {
            Some(py_round(prompt_n as f64 / (prompt_ms / 1000.0), 1))
        } else {
            None
        },
        predicted_n: generated,
        predicted_ms: py_round(decode_ms, 1),
        predicted_per_token_ms: if decoded != 0 { Some(py_round(decode_ms / decoded as f64, 3)) } else { None },
        predicted_per_second: if decoded != 0 && decode_ms > 0.0 {
            Some(py_round(decoded as f64 / (decode_ms / 1000.0), 1))
        } else {
            None
        },
        // The net read only when the engine reported it, over the tokens those same runs read (never the reused ones).
        read_ms: read_ms.map(|ms| py_round(ms, 1)),
        read_per_second: read_ms.and_then(|ms| {
            if read_n != 0 && ms > 0.0 {
                Some(py_round(read_n as f64 / (ms / 1000.0), 1))
            } else {
                None
            }
        }),
        decode_windows: if windows != 0 { Some((windows, window_tokens)) } else { None },
        // Draft counts only when reported.
        draft_n: last.drafts_offered,
        draft_n_accepted: last.drafts_accepted,
    })
}

/// The request's closing log line: slot, prompt (total, cached, read time, read rate), reply (count, rate,
/// drafts accepted, tokens per window), time to the first token, end, expert cache hit and PCIe share.
/// `timings` is `request_timings`'s answer; `None` when the engine gave no clock (Python's `done_line`).
#[allow(clippy::too_many_arguments)]
pub fn done_line(
    slot: Option<usize>,
    prompt_total: i64,
    generated: i64,
    finish: &str,
    cancelled: bool,
    timings: Option<&Timings>,
    ttft: Option<f64>,
    wall_rate: f64,
    dl: Option<f64>,
    hit: Option<f64>,
    pcie: Option<f64>,
    ssd: Option<f64>,
) -> String {
    let t = timings;
    // The cached figure an absent timings dict reports as 0 (Python's `t.get('cache_n') or 0` on `{}`).
    let cache_n = t.map(|t| t.cache_n).unwrap_or(0);
    let mut pp = format!("pp={prompt_total}/{cache_n}c");
    if let Some(t) = t {
        pp += &format!(" {:.1}s", t.prompt_ms / 1000.0);
        if t.prompt_n >= MIN_PP_RATE_TOKENS && t.prompt_per_second.map_or(false, |r| r != 0.0) {
            pp += &format!(" {:.0}t/s", t.prompt_per_second.unwrap_or(0.0));
        }
    }
    // The rate: the engine's predicted rate, else the wall rate once the reply is big enough to mean it.
    let rate = t
        .and_then(|t| t.predicted_per_second)
        .filter(|r| *r != 0.0)
        .unwrap_or_else(|| if generated >= MIN_RATE_TOKENS { wall_rate } else { 0.0 });
    let mut tg = format!("tg={generated}");
    if generated != 0 && rate != 0.0 {
        tg += &format!(" {rate:.1}t/s");
    }
    if let Some(draft_n) = t.and_then(|t| t.draft_n).filter(|n| *n != 0) {
        let accepted = t.and_then(|t| t.draft_n_accepted).unwrap_or(0);
        tg += &format!(" acc={:.0}%", accepted as f64 / draft_n as f64 * 100.0);
        if let Some(dl) = dl {
            tg += &format!(" dl={dl:.1}");
        }
    }
    let mut groups = vec![pp, tg];
    if let Some(ttft) = ttft {
        groups.push(format!("ttft={ttft:.1}s"));
    }
    groups.push(format!(
        "end={}",
        if cancelled || finish == "cancel" { "cancelled" } else { finish }
    ));
    if let Some(hit) = hit {
        groups.push(format!("hit={:.1}%", hit * 100.0));
    }
    if let Some(pcie) = pcie {
        groups.push(format!("pcie={:.1}%", pcie * 100.0));
    }
    if let Some(ssd) = ssd {
        groups.push(format!("ssd={:.1}%", ssd * 100.0));
    }
    format!("[server] {} done  {}", slot_tag(slot), groups.join("  "))
}

// ─── The pass's effective cap and remaining room ─────────────────────────────

/// Effective pass cap, remaining physical room, and whether the pass reached its cap (Python's
/// `pass_effective`). `fresh_last` is the engine's `last` when this pass rebound it (Python's
/// `run_last is not pass_last0`; the caller compares `RunState::last_gen`), `pp` is the engine's
/// `prompt_progress()`, `ctx_now` the engine's `max_context or known_ctx`.
#[allow(clippy::too_many_arguments)]
pub fn pass_effective(
    fresh_last: Option<&RunStats>,
    pp: &ProgressState,
    ctx_now: i64,
    cap: i64,
    max_new: i64,
    n: i64,
    seg_len: i64,
    rest_of_ctx: bool,
    drained: bool,
    live: bool,
) -> (i64, i64, bool) {
    let last_cap = fresh_last.and_then(|l| l.effective_cap);
    let last_prompt = fresh_last.and_then(|l| l.effective_prompt);
    // The live figures come first while a pass runs; the recorded ones otherwise.
    let eff_cap = if live { py_or(pp.cap, last_cap) } else { py_or(last_cap, pp.cap) };
    let eff_prompt = if live { py_or(pp.prompt, last_prompt) } else { py_or(last_prompt, pp.prompt) };
    let pass_cap = match eff_cap {
        Some(v) if v > 0 => cap.min(v),
        _ => cap,
    };
    let mut room_left = max_new - n;
    if pass_cap < cap {
        room_left = room_left.min(pass_cap - seg_len);
    }
    if rest_of_ctx && eff_prompt.map_or(false, |v| v != 0) && ctx_now > 0 {
        room_left = room_left.min(ctx_now - CTX_SLACK - eff_prompt.unwrap_or(0) - seg_len);
    }
    let room_left = room_left.max(0);
    let hit_cap = room_left == 0
        || (drained && fresh_last.map_or(false, |l| l.finish.as_deref() == Some("length")));
    (pass_cap, room_left, hit_cap)
}

// ─── The budgets ─────────────────────────────────────────────────────────────

/// The answer reserve when thinking: `"auto"` or a fixed token count (0: none) (Python's `answer_room`).
#[derive(Debug, Clone, PartialEq)]
pub enum AnswerRoom {
    Auto,
    Tokens(i64),
}

impl AnswerRoom {
    /// The label the server's log line prints for this setting.
    pub fn label(&self) -> String {
        match self {
            AnswerRoom::Auto => "auto".to_string(),
            AnswerRoom::Tokens(n) => n.to_string(),
        }
    }
}

/// The request's thinking budget in tokens, or `None` (0 or less: none); `Err` for a non-integer
/// (Python's `reasoning_budget`). Several fields: `reasoning_budget_tokens`, `thinking_budget_tokens`,
/// llama.cpp's `reasoning_budget` (-1: no cap; 0 also turns thinking off), then Anthropic's
/// `thinking.budget_tokens`. `default_budget` is the server's `reasoning_budget_tokens`.
pub fn reasoning_budget(req: &Value, default_budget: i64, use_default: bool) -> Result<Option<i64>, String> {
    let get = |key: &str| req.get(key).filter(|v| !v.is_null());
    let mut value = get("reasoning_budget_tokens")
        .or_else(|| get("thinking_budget_tokens"))
        .or_else(|| get("reasoning_budget"));
    if value.is_none() {
        // Anthropic's, which also names a level by its size.
        if let Some(thinking) = req.get("thinking").filter(|v| v.is_object()) {
            value = thinking.get("budget_tokens").filter(|v| !v.is_null());
        }
    }
    let value = match value {
        Some(v) => v.clone(),
        None => {
            if !use_default {
                return Ok(None);
            }
            Value::from(default_budget)
        }
    };
    // A float that names a whole number is that number (Python's `value.is_integer()`).
    let as_whole = match &value {
        Value::Bool(_) => None, // Python's `isinstance(value, bool)` guard rejects bools first.
        Value::Number(n) => n.as_i64().or_else(|| {
            n.as_f64()
                .filter(|f| f.is_finite() && f.fract() == 0.0)
                .map(|f| f as i64)
        }),
        _ => None,
    };
    match as_whole {
        Some(v) => Ok(if v > 0 { Some(v) } else { None }),
        None => Err(format!(
            "reasoning_budget_tokens: expected a whole number (0 = none), not {}",
            py_repr(&value)
        )),
    }
}

/// The request's sampling with the server's defaults in the fields it leaves out. A greedy request
/// (temperature 0) takes no default penalty: its own penalties stay, a preset's would still move its
/// argmax (Python's `with_defaults`). `None` sampling answers `Value::Null` (Python's `None`).
pub fn with_defaults(sampling: Option<&Value>, sampling_defaults: &Map<String, Value>) -> Value {
    if sampling_defaults.is_empty() {
        return sampling.cloned().unwrap_or(Value::Null);
    }
    let mut req_values = Map::new();
    if let Some(Value::Object(obj)) = sampling {
        for (k, v) in obj {
            if !v.is_null() {
                req_values.insert(k.clone(), v.clone());
            }
        }
    }
    let mut defaults = sampling_defaults.clone();
    let greedy = req_values
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map_or(false, |t| t == 0.0);
    if greedy {
        for key in GREEDY_DROPS {
            defaults.remove(key);
        }
    }
    let mut out = defaults;
    out.extend(req_values);
    Value::Object(out)
}

/// The tokens of a thinking reply's cap `max_new` kept for its answer (0: none) (Python's `answer_reserve`).
pub fn answer_reserve(room: &AnswerRoom, max_new: i64) -> i64 {
    match room {
        AnswerRoom::Auto => {
            if max_new < ANSWER_ROOM_MIN_CAP {
                return 0;
            }
            // Thinking leaves the answer max(512, cap // 4) tokens, at most half the cap.
            ANSWER_RESERVE_MIN
                .max(max_new.div_euclid(4))
                .min(max_new.div_euclid(2))
        }
        AnswerRoom::Tokens(n) => {
            if *n > 0 {
                (*n).min(max_new - 1) // thinking keeps at least one token
            } else {
                0
            }
        }
    }
}

/// Limit thinking to leave answer space; an explicit non-positive request budget opts out. The wrap-up
/// written at the limit is the thinking's: it comes out of the thinking's share, so the answer keeps its
/// whole reserve (Python's `answer_budget`). `reserve`/`wrap_up_fits`/`wrap_up_cost` are the service's
/// computed answers (its tokenizer and dialect decide the last two); `room_label` is the answer-room
/// setting as the log line prints it.
pub fn answer_budget(
    req: &Value,
    max_new: i64,
    budget: Option<i64>,
    reserve: i64,
    wrap_up_fits: bool,
    wrap_up_cost: i64,
    room_label: &str,
) -> Result<Option<i64>, String> {
    if reserve == 0 {
        return Ok(budget);
    }
    let request_budget = reasoning_budget(req, 0, false)?;
    // An explicit field (even 0: opt out) with no positive budget means the request chose its own.
    let explicit = ["reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"]
        .iter()
        .any(|k| req.get(*k).map_or(false, |v| !v.is_null()))
        || req
            .get("thinking")
            .map_or(false, |t| t.is_object() && t.get("budget_tokens").map_or(false, |v| !v.is_null()));
    if explicit && request_budget.is_none() {
        return Ok(budget);
    }
    let mut room = max_new - reserve;
    if wrap_up_fits {
        room -= wrap_up_cost;
    }
    if budget.map_or(true, |b| b > room) {
        println!("[server] thinking budget {room} tokens, output cap {max_new} (answer-room {room_label})");
        return Ok(Some(room));
    }
    Ok(budget)
}

// ─── Stateful ServiceCore (Python's `service_core.ServiceCore` class) ─────────
//
// The service's state: what it is built with, the loaded model's properties, the saved totals, the
// budgets. The other service mixins (ServicePrompt, ServiceTurn, ServiceLoad, ...) read and write these
// fields and land with the router/service port; this is the foundation they compose on. Python's
// `ServiceCore` is a mixin composed into `Service` (nine bases share one `self`); in Rust the state is
// one struct and the mixins become further `impl` blocks once ported.
//
// Python duck-types the engine, the tokenizer and the template off `self`. The seams here:
// - the engine is read through [`EngineFacts`] (its `getattr` defaults become trait defaults);
// - the tokenizer is [`CoreTokenizer`] (Python's `tok.encode(text, parse_special=...)`);
// - the dialect is a `Box<dyn Dialect>`, chosen by `dialect_for` exactly as Python's is.
// The cached model properties (`marks`/`stop_ids`/`literals`) take `&mut self` because Python relies on
// the GIL for their lazy caching; the composing `Service` will hold this behind interior mutability.
//
// Deviations, all noted at the site: `model_entry` (needs ServicePrompt's `reasoning_entry`/`video_on`),
// the `Monitor`, the `template`/`vision` fields and the runtime state (FIFO, VRAM queue, live requests,
// history, rate windows, Prometheus stats) land with the router/service port.
