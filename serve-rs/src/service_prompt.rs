//! Service's prompt work: the PURE half of `serve/service_prompt.py` — [`continued_reply`] — plus
//! the `ServicePrompt` status/progress cluster (`_note`, `live_line`, `_progress`) that the request
//! loop drives while a reply is generating.
//!
//! The rest of the `ServicePrompt` class (`template_args`, `effort_tiers`, `render_text`/
//! `encode_prompt` and their media, fit helpers) lives in `service_core.rs` and lands with the
//! service port (p4-router-service); its tests render through a dialect's service, so they need
//! the `Service` and follow with it.
//!
//! Python's tests are the authority; the mirrors:
//! - `test_continued_reply.py::test_text_parts_are_joined` -> [`continued_reply`]
//! - `test_continued_reply.py::test_thinking_on_a_call_or_a_user_turn_last_render_as_they_are`,
//!   the pure half -> [`continued_reply`]
//!
//! Deviations from Python, documented at the site:
//! - `str()` of a content part's text: strings, bools and numbers carry Python's forms; a float
//!   that is whole answers `5.0`, and a container answers its JSON form rather than Python's repr
//!   (an edge no test reaches).
#![allow(dead_code)] // staged module: the ServicePrompt class that consumes this is not ported yet.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use crate::service_core::{
    py_round, slot_tag, CoreTokenizer, ServiceCore, LIVE_EVERY_S, LIVE_MIN_S, RATE_SAMPLES,
    READ_PRINT_EVERY,
};
use crate::service_finish::{now, RequestStatus};
use crate::service_status::{rate_of, LiveStatus};
use crate::text::{ControlSource, DetokSource};
use crate::tool_calls::{Event, EventKind};

/// Python's truthiness of a `Value`: null, empty containers, empty strings and zero are falsy.
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map_or(true, |f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
    }
}

/// Python's `str(value)`: strings as they are, `True`/`False`, and numbers in Python's forms — a
/// whole float answers `5.0`. A container answers its JSON form (Python's repr differs in quotes;
/// an edge no test reaches).
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Null => "None".to_string(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else {
                let f = n.as_f64().unwrap_or(0.0);
                if f.fract() == 0.0 && f.abs() < 1e16 {
                    format!("{f:.1}")
                } else {
                    format!("{f}")
                }
            }
        }
        other => other.to_string(),
    }
}

/// `continued_reply` in `serve/service_prompt.py`: (the messages to render, the begun reply): a
/// conversation that ends with the assistant's own text, no calls in it, with thinking off, asks
/// the model to go on writing that reply (llama.cpp's prefill), so the last message is no turn of
/// its own but the start of the reply after its header. Anything else renders as it is, with no
/// begun reply. Thinking on is left alone: the reply's header opens the thinking, and a begun
/// answer has no place before it.
pub fn continued_reply(messages: &[Value], thinking: bool) -> (Vec<Value>, String) {
    let unchanged = || (messages.to_vec(), String::new());
    if messages.is_empty() || thinking {
        return unchanged();
    }
    let last = &messages[messages.len() - 1];
    let last_obj = match last.as_object() {
        Some(obj) => obj,
        None => return unchanged(),
    };
    if last_obj.get("role").and_then(Value::as_str) != Some("assistant") {
        return unchanged();
    }
    // Python's `last.get("tool_calls")`: an empty list is falsy, so a call-less assistant still continues.
    if last_obj.get("tool_calls").is_some_and(py_truthy) {
        return unchanged();
    }
    let content = last_obj.get("content").cloned().unwrap_or(Value::Null);
    let content = match &content {
        Value::Array(parts) => {
            // Every part is a text part: one whose type is not text, output_text or absent leaves the conversation as it is. Python's `p.get("type") in ("text", "output_text", None)` compares the raw value, so a number is no absent type.
            let texts_ok = parts.iter().all(|p| {
                p.as_object().is_some_and(|part| {
                    let ty = part.get("type");
                    matches!(ty, None | Some(Value::Null))
                        || ty.and_then(Value::as_str).is_some_and(|s| s == "text" || s == "output_text")
                })
            });
            if !texts_ok {
                return unchanged();
            }
            // Python's `str(p.get("text") or "")`: a falsy text contributes nothing.
            let joined = parts
                .iter()
                .map(|p| {
                    let text = p.get("text").cloned().unwrap_or(Value::Null);
                    if py_truthy(&text) {
                        py_str(&text)
                    } else {
                        String::new()
                    }
                })
                .collect::<String>();
            Value::String(joined)
        }
        other => other.clone(),
    };
    // A content that is neither text nor parts of text leaves the conversation as it is.
    let content = match content {
        Value::String(s) => s,
        _ => return unchanged(),
    };
    (messages[..messages.len() - 1].to_vec(), content)
}

// ═══ the status/progress cluster (serve/service_prompt.py: `_note`, `live_line`, `_progress`) ═══
//
// The request loop drives these while a reply is generating: [`ServiceCore::note`] records a
// request's progress as its tokens arrive, [`ServiceCore::live_line`] renders the one combined line
// for every running request, and [`ServiceCore::progress`] prints the prompt-read / live line at the
// right moment. They were the last blockers for `Service.run`.
//
// Python reaches each engine figure as `getattr(engine, ...)` and skips it when the engine does not
// carry it; the [`EngineFacts`](crate::service_core::EngineFacts) seams default to "not reported",
// so a mock engine leaves these silent. Documented deviations: `print(flush=True)` -> `println!`;
// Python's `deque(maxlen=RATE_SAMPLES)` auto-trim is a manual trim on push; `st.get("started", now)`
// reads an unset (0.0) start as `now`; a Python content part's absent `max_tokens` prints "None"
// where the `i64` status prints its 0 default (start_request always sets it, so no test reaches it).

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Python's `ServicePrompt._note`: record a request's progress as its tokens arrive. `n` is the
    /// tokens generated; `evs` the parser's events; `st`/`rate` the request's own status and rate
    /// window (`None`: the service's own).
    pub fn note(
        &mut self,
        n: i64,
        evs: &[Event],
        st: Option<&Arc<Mutex<RequestStatus>>>,
        rate: Option<&Arc<Mutex<VecDeque<(f64, i64)>>>>,
    ) {
        // Python holds `status_lock` across the whole of `_note`.
        let guard = self.status_lock.clone();
        let _hold = guard.lock().unwrap();
        // `s = self.status if st is None else st`; the rate window likewise.
        let target: Arc<Mutex<RequestStatus>> = match st {
            Some(s) => s.clone(),
            None => self.status.clone(),
        };
        let window: Arc<Mutex<VecDeque<(f64, i64)>>> = match rate {
            Some(r) => r.clone(),
            None => self.rate.clone(),
        };
        {
            let mut s = target.lock().unwrap();
            s.generated = n;
            // `run_windows = getattr(self.engine, "window_stats", None); if run_windows is not None:`
            // the run in progress — its windows are known at its end.
            if let Some((windows, tokens)) = self.engine.window_stats() {
                s.run_windows = windows;
                s.run_tokens = tokens;
            }
            if s.first_token.is_none() {
                s.first_token = Some(now());
                // `pp = (progress() or {}) if callable(progress) else {}` — an engine that reports no
                // progress leaves every figure absent.
                let pp = self.engine.prompt_progress().unwrap_or_default();
                // The read time as the engine's last progress line has it; its DONE line gives the
                // exact one later.
                if let Some(ms) = pp.ms {
                    s.prompt_ms = Some(py_round(ms, 1));
                }
                // The reused prefix as the engine's RESUME line said it, until its DONE line gives it.
                if s.reused.is_none() {
                    if let Some(cache) = pp.cache {
                        let base = if s.prompt_tokens != 0 { s.prompt_tokens } else { cache };
                        s.reused = Some(cache.min(base));
                    }
                }
            }
        }
        // `(self.rate if rate is None else rate).append((time.time(), n))` — the window trims where
        // Python's `deque(maxlen=RATE_SAMPLES)` would.
        {
            let mut w = window.lock().unwrap();
            w.push_back((now(), n));
            while w.len() > RATE_SAMPLES {
                w.pop_front();
            }
        }
        // The events set the phase/tool and extend the tail.
        let mut s = target.lock().unwrap();
        for ev in evs {
            match ev.kind {
                EventKind::Reasoning => s.phase = "thinking".to_string(),
                EventKind::Content => s.phase = "answering".to_string(),
                EventKind::ToolStart => {
                    let name = ev.call.as_ref().map(|c| c.name.clone()).unwrap_or_default();
                    s.phase = format!("writing a tool call: {name}");
                    s.tool = ev.call.as_ref().map(|c| c.name.clone());
                }
                EventKind::ToolCall => s.phase = "tool call complete".to_string(),
                EventKind::ToolArgs => {}
            }
            // `s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]` — Python slices by
            // character, so the tail is trimmed by characters, not bytes.
            let combined: Vec<char> = s.tail.chars().chain(ev.text.chars()).collect();
            let start = combined.len().saturating_sub(600);
            s.tail = combined[start..].iter().copied().collect();
        }
    }

    /// Python's `ServicePrompt.live_line`: one line for every request that is generating; `None`
    /// when none is. `now`: the clock the rates are read at.
    pub fn live_line(&mut self, now: f64) -> Option<String> {
        // `reqs = list(self.live_reqs.values()) or ([(self.status, list(self.rate))] if busy else [])`
        let mut items: Vec<(f64, Arc<Mutex<RequestStatus>>, Arc<Mutex<VecDeque<(f64, i64)>>>)> =
            self.live_reqs
                .iter()
                .map(|e| {
                    let started = e.status.lock().unwrap().started;
                    (started, e.status.clone(), e.rate.clone())
                })
                .collect();
        if items.is_empty() {
            let busy = self.status.lock().unwrap().busy;
            if busy {
                let started = self.status.lock().unwrap().started;
                items.push((started, self.status.clone(), self.rate.clone()));
            }
        }
        // The rows are built under `status_lock` (Python's `with self.status_lock:`), the requests
        // sorted by their start times.
        let mut rows: Vec<(i64, RequestStatus, VecDeque<(f64, i64)>)> = {
            let guard = self.status_lock.clone();
            let _hold = guard.lock().unwrap();
            items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let mut rows: Vec<(i64, RequestStatus, VecDeque<(f64, i64)>)> = Vec::new();
            for (_started, st, rate) in &items {
                let (busy, first_token) = {
                    let s = st.lock().unwrap();
                    (s.busy, s.first_token)
                };
                if !busy || first_token.is_none() {
                    continue;
                }
                let slot = self.slot_of(st);
                let snapshot = st.lock().unwrap().clone();
                let samples = rate.lock().unwrap().clone();
                rows.push((
                    match slot {
                        Some(s) => s as i64,
                        None => -1,
                    },
                    snapshot,
                    samples,
                ));
            }
            rows
        };
        if rows.is_empty() {
            return None;
        }
        // `for slot, st, rate in sorted(rows, key=lambda r: r[0]):` — the formatting runs outside the
        // lock (Python leaves `with self.status_lock:` before it).
        rows.sort_by_key(|r| r.0);
        let mut parts: Vec<String> = Vec::new();
        let mut total: Option<f64> = Some(0.0);
        for (slot, st, rate) in &rows {
            let seen = now - st.first_token.unwrap_or(now);
            // The same last-RATE_WINDOW_S definition as the header's live.tok_s, not the mean since
            // the first token: too soon after the first token for a rate, until LIVE_MIN_S has passed.
            let rate_val = if seen >= LIVE_MIN_S {
                let ls = LiveStatus {
                    busy: st.busy,
                    first_token: st.first_token,
                    generated: st.generated,
                };
                // The rate window reads as one ordered slice (Python's `list(rate)`); the deque may
                // wrap, so it is collected into a contiguous vector.
                let samples: Vec<(f64, i64)> = rate.iter().copied().collect();
                Some(rate_of(&ls, &samples, now))
            } else {
                None
            };
            // A partial sum would understate throughput while another slot warms up.
            total = match (total, rate_val) {
                (Some(t), Some(r)) => Some(t + r),
                _ => None,
            };
            let slot_arg = if *slot < 0 { None } else { Some(*slot as usize) };
            let rate_str = match rate_val {
                Some(r) => format!(" {:.1}t/s", r),
                None => String::new(),
            };
            parts.push(format!(
                "{} tg={}/{}{}",
                slot_tag(slot_arg),
                st.generated,
                st.max_tokens,
                rate_str
            ));
        }
        let speed = match total {
            Some(t) => format!("{t:.0}t/s"),
            None => "--".to_string(),
        };
        Some(format!("[server] live | {} | total {speed}", parts.join(" | ")))
    }

    /// Python's `ServicePrompt._progress`: print progress while a request runs — its prompt read,
    /// then the shared live line. Returns the clock to print from next (`last_print` when nothing is
    /// due). `every`: the seconds between live lines for a request already generating. `st`: the
    /// request's own status (`None`: the service's own).
    pub fn progress(
        &mut self,
        last_print: f64,
        every: f64,
        st: Option<&Arc<Mutex<RequestStatus>>>,
    ) -> f64 {
        let now_t = now();
        // `s = self.status if st is None else st`; the field that decides whether anything is due is a
        // plain read (Python's fast path takes no lock and copies nothing).
        let target: Arc<Mutex<RequestStatus>> = match st {
            Some(s) => s.clone(),
            None => self.status.clone(),
        };
        let first_token = target.lock().unwrap().first_token;
        let due_after = if first_token.is_none() { READ_PRINT_EVERY } else { every };
        if now_t - last_print < due_after {
            return last_print;
        }
        if first_token.is_none() {
            // The prompt-read line: the engine's read figure, else the status's prompt tokens.
            let (slot, prompt_tokens, started) = {
                let guard = self.status_lock.clone();
                let _hold = guard.lock().unwrap();
                let cur = target.clone();
                let slot = self.slot_of(&cur);
                let s = cur.lock().unwrap();
                (slot, s.prompt_tokens, s.started)
            };
            // `pr = getattr(self.engine, "progress", None)` — (position, prompt tokens); a reused
            // prefix counts as read.
            let pr = self.engine.progress();
            let (done, has_total) = match pr {
                Some((pos, total)) if total != 0 => (format!("{pos}/{total}"), true),
                _ => (format!("{prompt_tokens}"), false),
            };
            // The engine's average over the tokens it read for this request (a reused prefix is not in
            // it).
            let speed = if has_total {
                match self.engine.prefill_tok_s_mean() {
                    Some(pp) if pp > 0.0 => format!(" {pp:.0}t/s"),
                    _ => String::new(),
                }
            } else {
                String::new()
            };
            // `cur.get("started", now)` — an unset start reads as now.
            let started_at = if started != 0.0 { started } else { now_t };
            println!(
                "[server] {} read  pp={done}{speed} {:.0}s",
                slot_tag(slot),
                now_t - started_at
            );
        } else {
            // The shared live line, at most one per LIVE_EVERY_S whichever request is first.
            let due = {
                let guard = self.live_lock.clone();
                let _hold = guard.lock().unwrap();
                let due = now_t - self.live_at >= LIVE_EVERY_S;
                if due {
                    self.live_at = now_t;
                }
                due
            };
            if due {
                if let Some(line) = self.live_line(now_t) {
                    println!("{line}");
                }
            }
        }
        now_t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn user() -> Value {
        json!({"role": "user", "content": "hi"})
    }

    fn begun() -> Value {
        json!({"role": "assistant", "content": "三匹の猫が"})
    }

    /// test_continued_reply.py::test_text_parts_are_joined.
    #[test]
    fn text_parts_are_joined() {
        let (messages, lead) = continued_reply(
            &[
                user(),
                json!({"role": "assistant", "content": [
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "b"}
                ]}),
            ],
            false,
        );
        assert_eq!(messages, vec![user()]);
        assert_eq!(lead, "ab");
    }

    /// test_continued_reply.py::test_thinking_on_a_call_or_a_user_turn_last_render_as_they_are,
    /// the pure half: a begun reply with thinking on, a call, an image part or a user turn last
    /// render as they are.
    #[test]
    fn thinking_on_a_call_or_a_user_turn_last_render_as_they_are() {
        let cases: Vec<(Vec<Value>, bool)> = vec![
            (vec![user(), begun()], true),
            (
                vec![
                    user(),
                    json!({"role": "assistant", "content": "x", "tool_calls": [{"id": "c"}]}),
                ],
                false,
            ),
            (
                vec![user(), json!({"role": "assistant", "content": [{"type": "image_url"}]})],
                false,
            ),
            (vec![begun(), user()], false),
        ];
        for (messages, thinking) in cases {
            let (left, lead) = continued_reply(&messages, thinking);
            assert_eq!(left, messages, "the conversation renders as it is");
            assert_eq!(lead, "", "and there is no begun reply");
        }
    }

    /// The empty conversation and the non-message last leave it as it is.
    #[test]
    fn nothing_to_continue_renders_as_it_is() {
        let (left, lead) = continued_reply(&[], false);
        assert!(left.is_empty());
        assert!(lead.is_empty());
        let (left, lead) = continued_reply(&[json!("hi")], false);
        assert_eq!(left, vec![json!("hi")]);
        assert!(lead.is_empty());
        // a null content is no text
        let (left, lead) = continued_reply(&[user(), json!({"role": "assistant"})], false);
        assert_eq!(left.len(), 2);
        assert!(lead.is_empty());
        // a number content is no text either
        let (left, lead) = continued_reply(&[user(), json!({"role": "assistant", "content": 5})], false);
        assert_eq!(left.len(), 2);
        assert!(lead.is_empty());
        // a part whose type is a number is no text part: Python's `in` compares the raw value
        let (left, lead) = continued_reply(
            &[user(), json!({"role": "assistant", "content": [{"type": 5, "text": "a"}]})],
            false,
        );
        assert_eq!(left.len(), 2);
        assert!(lead.is_empty());
    }

    /// An empty begun reply is the header alone: the conversation without the last message, and
    /// nothing begun. An empty `tool_calls` is no call, and an absent part type is a text part.
    #[test]
    fn an_empty_begun_reply_is_the_header_alone() {
        let (left, lead) = continued_reply(&[user(), json!({"role": "assistant", "content": ""})], false);
        assert_eq!(left, vec![user()]);
        assert!(lead.is_empty());
        let (left, lead) = continued_reply(
            &[user(), json!({"role": "assistant", "content": "x", "tool_calls": []})],
            false,
        );
        assert_eq!(left, vec![user()]);
        assert_eq!(lead, "x", "an empty tool_calls list is no call");
        let (left, lead) = continued_reply(
            &[user(), json!({"role": "assistant", "content": [{"text": "a"}, {"type": null, "text": "b"}]})],
            false,
        );
        assert_eq!(left, vec![user()]);
        assert_eq!(lead, "ab", "an absent or null type is a text part");
        // a falsy text contributes nothing
        let (left, lead) = continued_reply(
            &[user(), json!({"role": "assistant", "content": [{"type": "text", "text": ""}, {"type": "text"}]})],
            false,
        );
        assert_eq!(left, vec![user()]);
        assert!(lead.is_empty());
    }

    /// test_continued_reply.py::test_markup_in_the_begun_reply_stays_text, the pure half: markup in
    /// the begun reply is text — it comes back as it was written.
    #[test]
    fn markup_in_the_begun_reply_is_text() {
        let (left, lead) = continued_reply(
            &[user(), json!({"role": "assistant", "content": "a<turn|>b"})],
            false,
        );
        assert_eq!(left, vec![user()]);
        assert_eq!(lead, "a<turn|>b");
    }

    // ─── the status/progress cluster (serve/service_prompt.py: `_note`, `live_line`, `_progress`) ───

    use crate::engine_stats::ProgressState;
    use crate::qwen::Qwen;
    use crate::service_core::EngineFacts;
    use crate::text::ByteTokenizer;
    use crate::tool_calls::ToolCall;
    use serde_json::Map;

    /// A scripted engine for the status/progress cluster: the four live-progress figures are set per
    /// test; it reports none of them by default, mirroring Python's `getattr(engine, ..., None)`.
    struct ProgressEngine {
        batch: u64,
        window_stats: Option<(i64, i64)>,
        prompt_progress: Option<ProgressState>,
        progress: Option<(i64, i64)>,
        prefill: Option<f64>,
    }
    impl EngineFacts for ProgressEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn batch(&self) -> u64 {
            self.batch
        }
        fn window_stats(&self) -> Option<(i64, i64)> {
            self.window_stats
        }
        fn prompt_progress(&self) -> Option<ProgressState> {
            self.prompt_progress.clone()
        }
        fn progress(&self) -> Option<(i64, i64)> {
            self.progress
        }
        fn prefill_tok_s_mean(&self) -> Option<f64> {
            self.prefill
        }
    }

    fn core_with(eng: ProgressEngine) -> ServiceCore<ByteTokenizer> {
        let engine_fact: Arc<dyn EngineFacts> = Arc::new(eng);
        ServiceCore::new(engine_fact, ByteTokenizer, Box::new(Qwen::new()), "m", None)
    }

    fn default_engine() -> ProgressEngine {
        ProgressEngine { batch: 1, window_stats: None, prompt_progress: None, progress: None, prefill: None }
    }

    /// `_note`: the generated count and the first-token time land on the request's own status, and
    /// the rate window takes one sample.
    #[test]
    fn note_records_generated_and_first_token() {
        let mut core = core_with(default_engine());
        let st = Arc::new(Mutex::new(RequestStatus::default()));
        let rate: Arc<Mutex<VecDeque<(f64, i64)>>> = Arc::new(Mutex::new(VecDeque::new()));
        core.note(5, &[], Some(&st), Some(&rate));
        {
            let s = st.lock().unwrap();
            assert_eq!(s.generated, 5);
            assert!(s.first_token.is_some());
        }
        let w = rate.lock().unwrap();
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].1, 5);
    }

    /// `_note`: the engine's window figures and its prompt-read state (read time, reused prefix) land
    /// on the status.
    #[test]
    fn note_reads_the_engine_windows_and_progress() {
        let mut core = core_with(ProgressEngine {
            batch: 1,
            window_stats: Some((3, 50)),
            prompt_progress: Some(ProgressState { ms: Some(12.34), cache: Some(7), ..Default::default() }),
            progress: None,
            prefill: None,
        });
        core.status.lock().unwrap().prompt_tokens = 100;
        core.note(1, &[], None, None);
        let s = core.status.lock().unwrap();
        assert_eq!(s.run_windows, 3);
        assert_eq!(s.run_tokens, 50);
        assert_eq!(s.prompt_ms, Some(py_round(12.34, 1)));
        // min(cache, prompt_tokens) = min(7, 100) = 7.
        assert_eq!(s.reused, Some(7));
    }

    /// `_note`: each event kind sets the phase, and a tool start also names the tool.
    #[test]
    fn note_sets_the_phase_from_events() {
        let mut core = core_with(default_engine());
        core.note(1, &[Event::reasoning("x".into())], None, None);
        assert_eq!(core.status.lock().unwrap().phase, "thinking");
        core.note(2, &[Event::content("y".into())], None, None);
        assert_eq!(core.status.lock().unwrap().phase, "answering");
        let call = ToolCall { name: "get_weather".into(), arguments: Map::new(), id: "c".into() };
        let ev = Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone()));
        core.note(3, &[ev], None, None);
        {
            let s = core.status.lock().unwrap();
            assert_eq!(s.phase, "writing a tool call: get_weather");
            assert_eq!(s.tool.as_deref(), Some("get_weather"));
        }
        let ev = Event::with_call(EventKind::ToolCall, String::new(), Some(call));
        core.note(4, &[ev], None, None);
        assert_eq!(core.status.lock().unwrap().phase, "tool call complete");
    }

    /// `_note`: the tail accumulates the events' text and keeps only its last 600 characters.
    #[test]
    fn note_extends_and_trims_the_tail() {
        let mut core = core_with(default_engine());
        core.note(1, &[Event::content("ab".into()), Event::content("cd".into())], None, None);
        assert_eq!(core.status.lock().unwrap().tail, "abcd");
        let long = "x".repeat(700);
        core.note(2, &[Event::content(long)], None, None);
        let tail = core.status.lock().unwrap().tail.clone();
        assert_eq!(tail.chars().count(), 600);
        assert_eq!(tail, "x".repeat(600));
    }

    /// `live_line`: nothing is generating, so there is no line.
    #[test]
    fn live_line_none_when_nothing_runs() {
        let mut core = core_with(default_engine());
        assert!(core.live_line(1000.0).is_none());
    }

    /// `live_line`: a running request renders as its slot tag, its token counts and its rate, and the
    /// total is the sum of the rates.
    #[test]
    fn live_line_formats_a_running_request() {
        let mut core = core_with(default_engine());
        let now = 1000.0;
        {
            let mut s = core.status.lock().unwrap();
            s.busy = true;
            s.started = now - 1.0;
            s.first_token = Some(now - 1.0);
            s.generated = 10;
            s.max_tokens = 100;
            s.slot = Some(0);
        }
        {
            let mut w = core.rate.lock().unwrap();
            w.push_back((now - 1.0, 0));
            w.push_back((now, 10));
        }
        let line = core.live_line(now).unwrap();
        // 10 tokens over 1.0s is 10.0 t/s; slot 0 renders as "s1".
        assert!(
            line.starts_with("[server] live | s1 tg=10/100 10.0t/s | total 10t/s"),
            "line: {line}"
        );
    }

    /// `live_line`: too soon after the first token for a rate, the request shows no rate and the total
    /// stays unknown.
    #[test]
    fn live_line_has_no_rate_before_live_min_s() {
        let mut core = core_with(default_engine());
        let now = 1000.0;
        {
            let mut s = core.status.lock().unwrap();
            s.busy = true;
            s.started = now - 0.2;
            s.first_token = Some(now - 0.2);
            s.generated = 3;
            s.max_tokens = 100;
            s.slot = Some(0);
        }
        let line = core.live_line(now).unwrap();
        assert!(line.contains("tg=3/100"), "line: {line}");
        assert!(!line.contains("t/s"), "line: {line}");
        assert!(line.ends_with("| total --"), "line: {line}");
    }

    /// `_progress`: nothing is due, so it takes no lock and returns the clock it was given.
    #[test]
    fn progress_returns_last_print_when_not_due() {
        let mut core = core_with(default_engine());
        core.status.lock().unwrap().first_token = Some(now());
        let last = now() - 1.0;
        // `every` is far off, so nothing is due whatever the clock reads.
        assert_eq!(core.progress(last, 1000.0, None), last);
    }

    /// `_progress`: a request already generating updates the shared live clock and prints the live
    /// line.
    #[test]
    fn progress_prints_the_live_line_when_generating() {
        let mut core = core_with(default_engine());
        let last = now() - 100.0;
        {
            let mut s = core.status.lock().unwrap();
            s.busy = true;
            s.started = now() - 5.0;
            s.first_token = Some(now() - 5.0);
            s.generated = 5;
            s.max_tokens = 100;
            s.slot = Some(0);
        }
        let before = core.live_at;
        let returned = core.progress(last, 1.0, None);
        assert!(core.live_at > before, "live_at stayed at {}", core.live_at);
        assert!(returned > last);
    }

    /// `_progress`: a request with no first token yet prints its prompt read — the engine's read
    /// figure — and takes the slot it is given.
    #[test]
    fn progress_reads_the_prompt_when_no_token_yet() {
        let mut core = core_with(ProgressEngine {
            batch: 1,
            window_stats: None,
            prompt_progress: None,
            progress: Some((5, 10)),
            prefill: Some(20.0),
        });
        let last = now() - 100.0;
        {
            let mut s = core.status.lock().unwrap();
            s.busy = true;
            s.prompt_tokens = 10;
            s.started = now() - 2.0;
        }
        let returned = core.progress(last, 1.0, None);
        // The read branch assigns the request its slot.
        assert!(core.status.lock().unwrap().slot.is_some());
        assert!(returned > last);
    }
}