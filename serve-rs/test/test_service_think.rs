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
    let args = cont_args(&parser, Some("<call>".to_string()), 100);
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
