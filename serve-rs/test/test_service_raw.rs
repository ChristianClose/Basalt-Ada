use super::*;
use crate::prompt::{PromptText, PromptTokenizer};
use crate::qwen::Qwen;
use crate::qwen4::IM_END;
use crate::text::ByteTokenizer;
use serde_json::json;

/// serve/tests/test_raw_api.py's SCRIPT / STOP / BEFORE.
const SCRIPT: &str = "Once upon a time, in a village STOP BY THE WELL, there lived a cat.";
const STOP: &str = "STOP BY THE WELL";
const BEFORE: &str = "Once upon a time, in a village ";

/// A scripted engine mirroring serve/engine/mock.py's `MockEngine` under test_raw_api.py's
/// `ResidentEngine`: it replays the script (the tokenised reply plus the end token) as the
/// token stream and records every prompt and sampling dict it is handed (Python's `asked()`).
struct RawReplayEngine {
    max_context: u64,
    script: Vec<u32>,
    prompts: Mutex<Vec<Vec<u32>>>,
    samplings: Mutex<Vec<Option<Value>>>,
}

impl EngineFacts for RawReplayEngine {
    fn max_context(&self) -> u64 {
        self.max_context
    }

    fn generate(
        &self,
        pass: &mut EnginePass<'_>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        // Record the prompt (Python's `Rec.generate` appends `list(ids)`).
        let ids: Vec<u32> = match &mut pass.prompt {
            PassPrompt::Ids(v) => v.to_vec(),
            PassPrompt::Text(pt) => pt.ids(),
        };
        self.prompts.lock().unwrap().push(ids);
        // Record the sampling the request carried (Python's `asked()`).
        self.samplings
            .lock()
            .unwrap()
            .push(pass.sampling.map(|m| Value::Object(m.clone())));
        let cap = pass.cap.max(0) as usize;
        let cancel = pass.cancel;
        for &tok in self.script.iter().take(cap) {
            if cancel.is_set() {
                return Ok(());
            }
            if emit(SoloYield::Token(PickToken { id: tok as i64, lp: None })) == SoloFlow::Stop {
                return Ok(());
            }
        }
        Ok(())
    }
}

/// What one raw run produced: the engine's prompts, the samplings it saw, and every item in
/// emission order.
struct RunLog {
    prompts: Vec<Vec<u32>>,
    samplings: Vec<Option<Value>>,
    items: Vec<RawItem>,
}

impl RunLog {
    /// The streamed text (Python's `"".join(chunk["choices"][0]["text"] for chunk in events)`).
    fn text(&self) -> String {
        self.items
            .iter()
            .filter_map(|i| match i {
                RawItem::Piece(p) => Some(p.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The done line (Python's `events[-1]`).
    fn done(&self) -> &RawDone {
        self.items
            .iter()
            .rev()
            .find_map(|i| match i {
                RawItem::Done(d) => Some(d),
                _ => None,
            })
            .expect("the run emits a done line")
    }
}

/// Python's `RawApi.completion` at the run level: run one raw request against the scripted
/// engine and collect everything it produced.
fn run(script: &str, max_new: i64, sampling: Option<Value>) -> RunLog {
    let tok = ByteTokenizer;
    let prompt = tok.encode_simple("Tell me a story.", true);
    let mut script_ids = tok.encode_simple(script, true);
    script_ids.extend_from_slice(&tok.encode_simple(IM_END, true));
    let engine = Arc::new(RawReplayEngine {
        max_context: 200000,
        script: script_ids,
        prompts: Mutex::new(Vec::new()),
        samplings: Mutex::new(Vec::new()),
    });
    let facts: Arc<dyn EngineFacts> = engine.clone();
    let mut svc = ServiceCore::new(facts, tok, Box::new(Qwen::new()), "basalt", None);
    let cancel = Arc::new(WakeEvent::new());
    let req = RawRequest {
        ids: ReqPrompt::Ids(prompt),
        max_new,
        sampling: sampling.as_ref(),
        cancel: &cancel,
        session: None,
        live: None,
        pin_session: false,
    };
    let mut items: Vec<RawItem> = Vec::new();
    let _ = svc.run_raw(req, &mut |item| {
        items.push(item);
        ServiceFlow::Continue
    });
    let prompts = engine.prompts.lock().unwrap().clone();
    let samplings = engine.samplings.lock().unwrap().clone();
    RunLog {
        prompts,
        samplings,
        items,
    }
}

/// Mirrors test_raw_api.py::Completions::test_the_text_the_finish_and_the_usage: the whole
/// script comes out — the raw path applies no template — the end token ends it with "stop",
/// and the usage counts.
#[test]
fn the_text_the_finish_and_the_usage() {
    let tok = ByteTokenizer;
    let log = run(SCRIPT, 256, None);
    assert_eq!(log.prompts.len(), 1, "the raw path is single-pass");
    assert_eq!(
        tok.decode(&log.prompts[0]),
        "Tell me a story.",
        "the prompt reaches the engine as sent — no template"
    );
    assert_eq!(log.text(), SCRIPT, "the model's words are the client's words");
    let done = log.done();
    assert_eq!(done.finish, "stop", "the end token ends the reply");
    assert_eq!(
        done.completion_tokens,
        tok.encode_simple(SCRIPT, true).len() as i64,
        "the end token is not counted"
    );
    assert!(done.prompt_tokens > 0);
    assert_eq!(done.prompt_tokens, log.prompts[0].len() as i64);
    assert_eq!(done.stop_sequence, None, "no stop string was asked");
    assert_eq!(done.reused, 0, "the scripted engine reports no reuse");
}

/// Mirrors test_raw_api.py::Completions::test_max_tokens_cuts_the_completion.
#[test]
fn max_tokens_cuts_the_completion() {
    let log = run(SCRIPT, 3, None);
    assert_eq!(log.text(), &SCRIPT[..3], "the cap cuts the reply");
    let done = log.done();
    assert_eq!(done.finish, "length", "the cap ends the reply, not a stop");
    assert_eq!(done.completion_tokens, 3);
}

/// Mirrors test_raw_api.py::Completions::test_a_stop_string_ends_the_completion_and_is_left_out:
/// a bare string, a one-element list and a list with a dead entry all behave the same.
#[test]
fn a_stop_string_ends_the_completion_and_is_left_out() {
    for stop in vec![json!(STOP), json!([STOP]), json!(["nothing here", STOP])] {
        let log = run(SCRIPT, 256, Some(json!({"stop": stop})));
        let text = log.text();
        assert_eq!(text, BEFORE, "the stop string is cut from the text");
        assert!(!text.contains(STOP), "the stop string is left out");
        let done = log.done();
        assert_eq!(done.finish, "stop");
        assert_eq!(done.stop_sequence.as_deref(), Some(STOP));
    }
}

/// Mirrors test_raw_api.py::Completions::test_a_stop_the_completion_never_reaches_leaves_it_whole.
#[test]
fn a_stop_the_completion_never_reaches_leaves_it_whole() {
    let log = run(SCRIPT, 256, Some(json!({"stop": "NO SUCH STRING"})));
    assert_eq!(log.text(), SCRIPT, "the whole script comes through");
    let done = log.done();
    assert_eq!(done.finish, "stop", "the end token still ends it");
    assert_eq!(done.stop_sequence, None, "the stop string never arrived");
}

/// Mirrors test_raw_api.py::Completions::test_a_completion_that_ends_on_the_start_of_a_stop_string_keeps_that_text:
/// text that could still begin the stop string is kept, held tail flushed, never reported as a stop.
#[test]
fn a_completion_that_ends_on_the_start_of_a_stop_string_keeps_that_text() {
    // The reply ends on "cat." — the start of the stop string "cat. The end" never completes.
    let log = run(SCRIPT, 256, Some(json!({"stop": "cat. The end"})));
    assert_eq!(log.text(), SCRIPT, "the held tail is flushed, not lost");
    assert_eq!(log.done().stop_sequence, None);
    // The cap cuts the reply inside the stop string's start: the held text is kept too.
    let log = run(SCRIPT, 4, Some(json!({"stop": "Once more"})));
    assert_eq!(log.text(), &SCRIPT[..4]);
    assert_eq!(log.done().stop_sequence, None);
    assert_eq!(log.done().finish, "length");
}

/// Mirrors test_raw_api.py::Completions::test_the_stream_is_the_completion_in_chunks_then_done:
/// the reply streams as pieces and the done line comes last.
#[test]
fn the_stream_is_the_completion_in_chunks_then_done() {
    let log = run(SCRIPT, 256, None);
    assert!(!log.items.is_empty(), "the reply streams");
    assert!(
        matches!(log.items.last(), Some(RawItem::Done(_))),
        "the done line is last"
    );
    assert_eq!(log.text(), SCRIPT, "the chunks are the completion");
    assert_eq!(log.done().finish, "stop");
}

/// Mirrors test_raw_api.py::Completions::test_logit_bias_reaches_the_engine: the request's
/// sampling rides to the engine (the server defaults fill the gaps, as on the chat path).
#[test]
fn the_request_sampling_reaches_the_engine() {
    let log = run(
        SCRIPT,
        1,
        Some(json!({"logit_bias": {"7": -100}, "temperature": 0.4})),
    );
    let sampled = log
        .samplings
        .last()
        .cloned()
        .flatten()
        .expect("the engine saw a sampling");
    assert_eq!(
        sampled
            .get("logit_bias")
            .and_then(|v| v.get("7"))
            .and_then(Value::as_i64),
        Some(-100),
        "the logit bias reached the engine"
    );
    assert_eq!(
        sampled.get("temperature").and_then(Value::as_f64),
        Some(0.4),
        "the temperature reached the engine"
    );
}

/// Mirrors test_raw_gates.py's cancel-done at the run level: a request cancelled before its
/// turn reports cancel with no tokens, and the engine is never asked.
#[test]
fn a_cancelled_request_reports_cancel_with_no_tokens() {
    let tok = ByteTokenizer;
    let prompt = tok.encode_simple("Tell me a story.", true);
    let mut script_ids = tok.encode_simple(SCRIPT, true);
    script_ids.extend_from_slice(&tok.encode_simple(IM_END, true));
    let engine = Arc::new(RawReplayEngine {
        max_context: 200000,
        script: script_ids,
        prompts: Mutex::new(Vec::new()),
        samplings: Mutex::new(Vec::new()),
    });
    let facts: Arc<dyn EngineFacts> = engine.clone();
    let mut svc = ServiceCore::new(facts, tok, Box::new(Qwen::new()), "basalt", None);
    let cancel = Arc::new(WakeEvent::new());
    cancel.set();
    let req = RawRequest {
        ids: ReqPrompt::Ids(prompt),
        max_new: 256,
        sampling: None,
        cancel: &cancel,
        session: None,
        live: None,
        pin_session: false,
    };
    let mut items: Vec<RawItem> = Vec::new();
    let _ = svc.run_raw(req, &mut |item| {
        items.push(item);
        ServiceFlow::Continue
    });
    let dones: Vec<&RawDone> = items
        .iter()
        .filter_map(|i| match i {
            RawItem::Done(d) => Some(d),
            _ => None,
        })
        .collect();
    assert_eq!(dones.len(), 1, "exactly one done line");
    assert_eq!(dones[0].finish, "cancel");
    assert_eq!(dones[0].completion_tokens, 0);
    assert!(
        items.iter().all(|i| !matches!(i, RawItem::Piece(_))),
        "no reply was streamed"
    );
    assert_eq!(
        engine.prompts.lock().unwrap().len(),
        0,
        "the engine was never asked"
    );
}

/// A byte tokenizer for the PromptText test: one id per byte, no specials.
struct PlainTok;

impl PromptTokenizer for PlainTok {
    fn encode(&self, text: &str, _parse_special: bool, _plain: &[(i64, i64)], _cuts: &[i64]) -> Vec<u32> {
        text.bytes().map(|b| b as u32).collect()
    }
}

/// The raw path's text prompt: the PromptText rides to the engine, and the max_new the engine
/// settled on caps the answer (service_raw.py:120-121) — here the cap cuts the reply that the
/// 256-token default would have run to its end.
#[test]
fn a_text_prompt_caps_the_answer_from_the_settled_max_new() {
    let tok = ByteTokenizer;
    let mut script_ids = tok.encode_simple(SCRIPT, true);
    script_ids.extend_from_slice(&tok.encode_simple(IM_END, true));
    let engine = Arc::new(RawReplayEngine {
        max_context: 200000,
        script: script_ids,
        prompts: Mutex::new(Vec::new()),
        samplings: Mutex::new(Vec::new()),
    });
    let facts: Arc<dyn EngineFacts> = engine.clone();
    let mut svc = ServiceCore::new(facts, tok, Box::new(Qwen::new()), "basalt", None);
    let cancel = Arc::new(WakeEvent::new());
    let mut pt = PromptText::new(
        Box::new(PlainTok),
        "Tell me a story.".to_string(),
        vec![],
        String::new(),
        false,
        vec![],
    );
    pt.max_new = Some(3); // what the engine settles on the room the prompt leaves
    let req = RawRequest {
        ids: ReqPrompt::Text(&mut pt),
        max_new: 256,
        sampling: None,
        cancel: &cancel,
        session: None,
        live: None,
        pin_session: false,
    };
    let mut items: Vec<RawItem> = Vec::new();
    let _ = svc.run_raw(req, &mut |item| {
        items.push(item);
        ServiceFlow::Continue
    });
    let text: String = items
        .iter()
        .filter_map(|i| match i {
            RawItem::Piece(p) => Some(p.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, &SCRIPT[..3], "the settled max_new capped the answer");
    let done = items
        .iter()
        .rev()
        .find_map(|i| match i {
            RawItem::Done(d) => Some(d),
            _ => None,
        })
        .expect("the run emits a done line");
    assert_eq!(done.finish, "length");
    // The prompt reached the engine as the text it encodes.
    let prompts = engine.prompts.lock().unwrap();
    assert_eq!(tok.decode(&prompts[0]), "Tell me a story.");
}
