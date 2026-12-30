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
