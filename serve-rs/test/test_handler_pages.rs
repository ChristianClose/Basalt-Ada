use super::*;

/// logs.py's `stream_logs` query, strictly. Mirrors the Python validation: the defaults, the
/// 1..500 limit window, the non-negative `after`, and a blank value reading as the empty string
/// `int()` rejects (not as an absent key).
#[test]
fn the_stream_query_is_validated_strictly() {
    // No query: the defaults — no `after`, limit 300, no instance.
    assert_eq!(log_stream_query(None).unwrap(), (None, 300, None));
    assert_eq!(log_stream_query(Some("")).unwrap(), (None, 300, None));
    // `after` present moves the limit default to 500.
    assert_eq!(log_stream_query(Some("after=7")).unwrap(), (Some(7), 500, None));
    // `instance` is kept, blank included.
    assert_eq!(log_stream_query(Some("instance=abc")).unwrap(), (None, 300, Some("abc".to_string())));
    assert_eq!(log_stream_query(Some("instance=")).unwrap(), (None, 300, Some("".to_string())));
    // An explicit limit is honoured inside 1..500.
    assert_eq!(log_stream_query(Some("limit=42")).unwrap(), (None, 42, None));
    // Out-of-window limits are refused.
    assert_eq!(log_stream_query(Some("limit=0")).unwrap_err(), "after must be non-negative; limit must be 1..500");
    assert_eq!(log_stream_query(Some("limit=501")).unwrap_err(), "after must be non-negative; limit must be 1..500");
    // A negative, blank or unparseable `after` is refused; so is a blank limit.
    assert_eq!(log_stream_query(Some("after=-1")).unwrap_err(), "after must be non-negative; limit must be 1..500");
    assert_eq!(log_stream_query(Some("after=")).unwrap_err(), "after must be non-negative; limit must be 1..500");
    assert_eq!(log_stream_query(Some("after=xyz")).unwrap_err(), "after must be non-negative; limit must be 1..500");
    assert_eq!(log_stream_query(Some("limit=")).unwrap_err(), "after must be non-negative; limit must be 1..500");
    // The first value of a repeated key wins.
    assert_eq!(log_stream_query(Some("after=3&after=9")).unwrap(), (Some(3), 500, None));
}

/// test_model_name.py::Base.assert_name_404 / assert_no_name_404: the 404 for a name that
/// serves nothing, or no name, in the shape of the API called.
#[test]
fn an_unknown_model_is_a_404_in_the_shape_of_the_api_called() {
    // Anthropic family: its own error shape, for a named and for a missing model.
    assert_eq!(
        unknown_model_body("/v1/messages", Some("  ")),
        json!({"type": "error", "error": {"type": "not_found_error", "message": "model:   "}})
    );
    assert_eq!(
        unknown_model_body("/v1/messages/count_tokens", Some("gpt-x")),
        json!({"type": "error", "error": {"type": "not_found_error", "message": "model: gpt-x"}})
    );
    assert_eq!(
        unknown_model_body("/v1/messages", None),
        json!({"type": "error", "error": {"type": "not_found_error", "message": "model: required"}})
    );
    // Every other API: the OpenAI error shape, param "model", code model_not_found.
    for path in ["/v1/chat/completions", "/v1/completions", "/v1/responses"] {
        assert_eq!(
            unknown_model_body(path, Some("gpt-x")),
            json!({"error": {"message": "The model 'gpt-x' does not exist",
                             "type": "invalid_request_error", "param": "model",
                             "code": "model_not_found"}}),
            "{path}"
        );
        assert_eq!(
            unknown_model_body(path, None),
            json!({"error": {"message": "model is required", "type": "invalid_request_error",
                             "param": "model", "code": "model_not_found"}}),
            "{path}"
        );
    }
}

/// test_model_name.py's retrieve: GET /v1/models/{id} for a name with no row answers OpenAI's
/// 404, whose param is null — a different shape from the POST lookup above.
#[test]
fn a_missing_model_row_is_openais_404() {
    assert_eq!(
        model_row_missing("gpt-x"),
        json!({"error": {"type": "invalid_request_error", "param": null,
                         "message": "The model 'gpt-x' does not exist",
                         "code": "model_not_found"}})
    );
}

/// handler_pages.py's `_logs` window query: `after` defaults to None, `limit` to 300 with no
/// after and 500 with one, both clamped to 0..=500; a non-number falls back to the default.
#[test]
fn the_logs_window_query_is_read_leniently() {
    // No query at all: no after, the first-page limit.
    assert_eq!(log_window(None), (None, LOG_FIRST_LINES as i64));
    assert_eq!(log_window(Some("")), (None, LOG_FIRST_LINES as i64));
    // A window: after is kept, the limit defaults to the full page.
    assert_eq!(log_window(Some("after=123")), (Some(123), LOG_MAX_LINES as i64));
    // A negative after clamps to 0; a non-number after is dropped.
    assert_eq!(log_window(Some("after=-5")), (Some(0), LOG_MAX_LINES as i64));
    assert_eq!(log_window(Some("after=abc")), (None, LOG_FIRST_LINES as i64));
    // An explicit limit is clamped to 0..=500 and a non-number falls back to the default.
    assert_eq!(log_window(Some("limit=42")), (None, 42));
    assert_eq!(log_window(Some("limit=1000")), (None, LOG_MAX_LINES as i64));
    assert_eq!(log_window(Some("limit=-3")), (None, 0));
    assert_eq!(log_window(Some("limit=xyz")), (None, LOG_FIRST_LINES as i64));
    // With an after, the default limit is the full page, not the first page.
    assert_eq!(log_window(Some("after=7&limit=xyz")), (Some(7), LOG_MAX_LINES as i64));
    // Blanks are dropped (parse_qs without keep_blank_values), so they read as absent.
    assert_eq!(log_window(Some("after=&limit=")), (None, LOG_FIRST_LINES as i64));
}

/// handler_pages.py's `_control_body` Content-Length gate: an absent header reads as 0, a
/// non-number is refused, and one outside 0..=64 KiB (negatives included) is refused.
#[test]
fn the_control_body_length_is_gated() {
    assert_eq!(control_body_length(None), Ok(0));
    assert_eq!(control_body_length(Some("0")), Ok(0));
    assert_eq!(control_body_length(Some("4096")), Ok(4096));
    assert_eq!(control_body_length(Some(&CONTROL_BODY_MAX.to_string())), Ok(CONTROL_BODY_MAX));
    // Python's int grammar: surrounding whitespace and a leading + are accepted.
    assert_eq!(control_body_length(Some(" 12 ")), Ok(12));
    assert_eq!(control_body_length(Some("+12")), Ok(12));
    // Refusals.
    assert_eq!(control_body_length(Some("abc")), Err(ControlBodyError::Invalid));
    assert_eq!(control_body_length(Some("")), Err(ControlBodyError::Invalid));
    assert_eq!(control_body_length(Some("-1")), Err(ControlBodyError::TooLarge));
    assert_eq!(
        control_body_length(Some(&(CONTROL_BODY_MAX + 1).to_string())),
        Err(ControlBodyError::TooLarge)
    );
}

#[test]
fn the_control_body_limit_is_64_kib() {
    assert_eq!(CONTROL_BODY_MAX, 65_536);
    assert_eq!(CAPABILITIES, ["answer_now", "logprobs", "documents"]);
}
