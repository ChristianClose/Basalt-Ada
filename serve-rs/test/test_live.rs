use super::*;
use serde_json::json;

#[test]
fn queued_request_takes_it_and_newest_of_session_is_named() {
    let live = LiveRequests::new();
    let old = live.open("chatcmpl-1", Some("s"), None);
    let new = live.open("chatcmpl-2", Some("s"), None);
    let resp = live.answer_now(None, Some("s")).expect("accepted");
    assert_eq!(resp["object"], "answer_now");
    assert_eq!(resp["request_id"], "chatcmpl-2");
    assert_eq!(resp["state"], "queued");
    assert!(new.answer_now_is_set());
    assert!(!old.answer_now_is_set());
}

#[test]
fn finished_ids_are_remembered_and_bounded() {
    let live = LiveRequests::new();
    for k in 0..(FINISHED_KEPT + 5) {
        let req = live.open(&format!("r{k}"), None, None);
        live.close(&req);
    }
    let e = live.answer_now(Some("r0"), None).expect_err("r0 was evicted");
    assert_eq!(e.status, 404);
    assert_eq!(e.code, "unknown_request");
    let e = live
        .answer_now(Some(&format!("r{}", FINISHED_KEPT)), None)
        .expect_err("r1024 is remembered");
    assert_eq!(e.status, 409);
    assert_eq!(e.code, "not_thinking");
    assert_eq!(e.state.as_deref(), Some("finished"));
    assert_eq!(live.live_count(), 0);
}

#[test]
fn a_stale_close_does_not_evict_a_reopened_id() {
    let live = LiveRequests::new();
    let first = live.open("dup", None, None);
    let second = live.open("dup", None, None); // same id: replaces `first` in live
    live.close(&first); // first is no longer the stored one, so second stays
    assert_eq!(live.live_count(), 1);
    live.close(&second);
    assert_eq!(live.live_count(), 0);
}

#[test]
fn answer_now_without_a_target_is_a_400() {
    let live = LiveRequests::new();
    let e = live.answer_now(None, None).expect_err("no target");
    assert_eq!(e.status, 400);
    assert_eq!(e.code, "no_target");
    let e = live.answer_now(Some(""), Some("")).expect_err("empty ids are no target");
    assert_eq!(e.status, 400);
}

#[test]
fn unknown_request_and_session_are_404s() {
    let live = LiveRequests::new();
    let e = live.answer_now(Some("nope"), None).expect_err("unknown request");
    assert_eq!(e.status, 404);
    assert_eq!(e.code, "unknown_request");
    let e = live.answer_now(None, Some("nobody")).expect_err("unknown session");
    assert_eq!(e.status, 404);
    assert_eq!(e.code, "unknown_session");
}

#[test]
fn client_id_lookup_finds_the_newest_match() {
    let live = LiveRequests::new();
    let a = live.open("srv-a", None, Some("client-1"));
    let b = live.open("srv-b", None, Some("client-1"));
    let resp = live.answer_now(Some("client-1"), None).expect("accepted");
    assert_eq!(resp["request_id"], "srv-b");
    assert!(b.answer_now_is_set());
    assert!(!a.answer_now_is_set());
}

#[test]
fn answering_request_is_refused_as_already_answering() {
    let live = LiveRequests::new();
    let req = live.open("r", None, None);
    req.set_state(LiveState::Answering);
    let e = live.answer_now(Some("r"), None).expect_err("answering");
    assert_eq!(e.status, 409);
    assert_eq!(e.code, "not_thinking");
    assert_eq!(e.state.as_deref(), Some("answering"));
    assert!(e.message.contains("already answering"));
}

#[test]
fn thinking_off_request_is_refused() {
    let live = LiveRequests::new();
    let req = live.open("r", None, None);
    req.set_state(LiveState::Thinking);
    req.set_thinking(false);
    let e = live.answer_now(Some("r"), None).expect_err("thinking off");
    assert_eq!(e.status, 409);
    assert_eq!(e.code, "not_thinking");
    assert_eq!(e.state.as_deref(), Some("thinking"));
    assert!(e.message.contains("thinking off"));
}

#[test]
fn queued_prompt_thinking_requests_are_accepted() {
    for state in [LiveState::Queued, LiveState::Prompt, LiveState::Thinking] {
        let live = LiveRequests::new();
        let req = live.open("r", None, None);
        req.set_state(state);
        req.set_thinking(true);
        let resp = live.answer_now(Some("r"), None).expect("accepted");
        assert_eq!(resp["object"], "answer_now");
        assert_eq!(resp["request_id"], "r");
        assert_eq!(resp["state"], state.as_str());
        assert!(req.answer_now_is_set());
    }
}

#[test]
fn request_fields_only_expose_id_and_state() {
    let live = LiveRequests::new();
    let req = live.open("chatcmpl-9", Some("s"), Some("c"));
    req.set_state(LiveState::Thinking);
    let fields = request_fields(Some(&*req));
    assert_eq!(fields["request_id"], "chatcmpl-9");
    assert_eq!(fields["request_state"], "thinking");
    assert!(fields.get("session").is_none());
    assert!(fields.get("client_id").is_none());
    assert_eq!(request_fields(None), json!({}));
}

#[test]
fn refused_body_shape() {
    let not_found = AnswerNowRefused::new(404, "unknown_request", "nope", None);
    assert_eq!(
        not_found.body(),
        json!({
            "error": { "type": "not_found_error", "code": "unknown_request", "message": "nope" }
        })
    );
    let busy = AnswerNowRefused::new(409, "not_thinking", "busy", Some("finished"));
    assert_eq!(
        busy.body(),
        json!({
            "error": { "type": "invalid_request_error", "code": "not_thinking", "message": "busy", "state": "finished" }
        })
    );
    assert_eq!(busy.to_string(), "busy");
}
