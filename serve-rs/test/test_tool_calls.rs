use super::*;
use serde_json::json;

#[test]
fn call_id_has_python_shape() {
    let id = generate_call_id();
    assert!(id.starts_with("call_"));
    assert_eq!(id.len(), CALL_ID_HEX_LEN + "call_".len());
}

#[test]
fn full_close_end_finds_the_trailing_call_close() {
    let text = "x</parameter>\n</function>\n</tool_call>tail";
    let at = text.find(PARAM_END).unwrap();
    let end = full_close_end(text, at, CALL_END).unwrap();
    assert!(end > at && end <= text.len());
}

#[test]
fn full_close_end_returns_none_without_the_call_close() {
    let text = "x</parameter>\n</function> and more";
    let at = text.find(PARAM_END).unwrap();
    assert!(full_close_end(text, at, CALL_END).is_none());
}

#[test]
fn closes_again_yes_when_another_whole_close_precedes() {
    let rest = "</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=x>\n<parameter=a>b</parameter>\n</function>\n</tool_call>";
    assert_eq!(closes_again(rest, false, CALL_END, CALL_START), ClosesAgain::Yes);
}

#[test]
fn closes_again_tri_state_on_empty() {
    assert_eq!(closes_again("", true, CALL_END, CALL_START), ClosesAgain::No);
    assert_eq!(closes_again("", false, CALL_END, CALL_START), ClosesAgain::Undecided);
}

#[test]
fn param_end_finds_a_plain_structural_close() {
    // With the full close present but no trailing output, a non-final scan stays pending;
    // final=True resolves it to the </parameter> position.
    let text = "value</parameter>\n</function>\n</tool_call>";
    assert_eq!(param_end(text, false, None), CLOSE_PENDING);
    assert_eq!(param_end(text, true, None), 5);
}

#[test]
fn param_end_pending_until_the_call_close_arrives() {
    let text = "value</parameter>\n</function>";
    assert_eq!(param_end(text, false, None), CLOSE_PENDING);
    assert_eq!(param_end(text, true, None), 5);
}

#[test]
fn param_end_none_when_no_close_at_all() {
    assert_eq!(param_end("just text", false, None), CLOSE_NONE);
}

#[test]
fn call_end_non_call_format_ends_at_first_call_close() {
    let text = "some prose </tool_call> rest";
    assert_eq!(call_end(text, false), Some(text.find(CALL_END).unwrap()));
}

#[test]
fn call_end_full_call_body() {
    let body = "<function=get_weather>\n<parameter=city>Boston</parameter>\n</function>\n</tool_call>";
    // A final scan resolves the call body to its </tool_call>.
    let end = call_end(body, true).unwrap();
    assert_eq!(&body[end..], CALL_END);
}

#[test]
fn tool_choice_string_shapes() {
    assert_eq!(tool_choice_of(&json!("auto")).unwrap(), (ToolChoiceKind::Auto, None));
    assert_eq!(tool_choice_of(&json!("none")).unwrap(), (ToolChoiceKind::None, None));
    assert_eq!(tool_choice_of(&json!("required")).unwrap(), (ToolChoiceKind::Required, None));
}

#[test]
fn tool_choice_null_is_auto() {
    assert_eq!(tool_choice_of(&json!(null)).unwrap(), (ToolChoiceKind::Auto, None));
}

#[test]
fn tool_choice_openai_named() {
    let choice = json!({"type": "function", "function": {"name": "get_weather"}});
    assert_eq!(tool_choice_of(&choice).unwrap(), (ToolChoiceKind::Named, Some("get_weather".to_string())));
}

#[test]
fn tool_choice_anthropic_any_is_required() {
    assert_eq!(tool_choice_of(&json!({"type": "any"})).unwrap(), (ToolChoiceKind::Required, None));
}

#[test]
fn tool_choice_anthropic_tool_named() {
    let choice = json!({"type": "tool", "name": "search"});
    assert_eq!(tool_choice_of(&choice).unwrap(), (ToolChoiceKind::Named, Some("search".to_string())));
}

#[test]
fn tool_choice_unknown_is_an_error() {
    assert!(tool_choice_of(&json!("bogus")).is_err());
    assert!(tool_choice_of(&json!({"type": "weird"})).is_err());
}

#[test]
fn forced_call_none_offers_no_tools() {
    let tools = vec![json!({"name": "a"})];
    let (offered, opening) = forced_call(&json!("none"), Some(&tools), None).unwrap();
    assert!(offered.is_none() && opening.is_none());
}

#[test]
fn forced_call_auto_offers_tools_no_opening() {
    let tools = vec![json!({"name": "a"})];
    let (offered, opening) = forced_call(&json!("auto"), Some(&tools), None).unwrap();
    assert_eq!(offered, Some(tools));
    assert!(opening.is_none());
}

#[test]
fn forced_call_required_names_the_only_tool() {
    let tools = vec![json!({"name": "solo"})];
    let (_, opening) = forced_call(&json!("required"), Some(&tools), None).unwrap();
    assert_eq!(opening, Some("<tool_call>\n<function=solo>\n".to_string()));
}

#[test]
fn forced_call_required_needs_a_tool() {
    assert!(forced_call(&json!("required"), Some(&vec![]), None).is_err());
}

#[test]
fn forced_call_named_must_exist_in_the_request() {
    let tools = vec![json!({"name": "a"})];
    assert!(forced_call(&json!({"type": "tool", "name": "missing"}), Some(&tools), None).is_err());
}

#[test]
fn text_kinds_string_type() {
    assert_eq!(text_kinds(Some(&json!({"type": "string"}))), (true, false));
}

#[test]
fn text_kinds_string_null_type_list() {
    assert_eq!(text_kinds(Some(&json!({"type": ["string", "null"]}))), (true, true));
}

#[test]
fn text_kinds_number_type() {
    assert_eq!(text_kinds(Some(&json!({"type": "number"}))), (false, false));
}

#[test]
fn text_kinds_all_string_enum() {
    assert_eq!(text_kinds(Some(&json!({"enum": ["a", "b"]}))), (true, false));
}

#[test]
fn text_kinds_mixed_enum_is_not_text() {
    assert_eq!(text_kinds(Some(&json!({"enum": ["a", 1]}))), (false, false));
}

#[test]
fn text_kinds_none_schema() {
    assert_eq!(text_kinds(None), (false, false));
}

#[test]
fn decode_param_keeps_string_schema_text() {
    assert_eq!(decode_param("hello", Some(&json!({"type": "string"}))), json!("hello"));
}

#[test]
fn decode_param_null_for_nullable_text() {
    assert_eq!(decode_param("null", Some(&json!({"type": ["string", "null"]}))), json!(null));
}

#[test]
fn decode_param_json_decodes_non_string() {
    assert_eq!(decode_param("42", Some(&json!({"type": "number"}))), json!(42));
    assert_eq!(decode_param("{\"a\": 1}", Some(&json!({"type": "object"}))), json!({"a": 1}));
}

#[test]
fn decode_param_unparseable_stays_text() {
    assert_eq!(decode_param("not json", Some(&json!({"type": "number"}))), json!("not json"));
}

#[test]
fn parse_tool_call_single_string_param() {
    let body = "<function=get_weather>\n<parameter=city>\nBoston\n</parameter>\n</function>";
    let call = parse_tool_call(body, None).unwrap();
    assert_eq!(call.name, "get_weather");
    assert_eq!(call.arguments.get("city"), Some(&json!("Boston")));
}

#[test]
fn parse_tool_call_typed_number_param() {
    let schema = json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}});
    let body = "<function=f>\n<parameter=n>\n42\n</parameter>\n</function>";
    let call = parse_tool_call(body, Some(&schema)).unwrap();
    assert_eq!(call.arguments.get("n"), Some(&json!(42)));
}

#[test]
fn parse_tool_call_malformed_is_an_error() {
    assert!(parse_tool_call("no function tag", None).is_err());
}

#[test]
fn hold_back_holds_a_partial_tag_suffix() {
    let tags = [THINK_END, CALL_END, FUNC_END];
    assert_eq!(hold_back("answer</tool_cal", &tags), 10);
    assert_eq!(hold_back("answer", &tags), 0);
    assert_eq!(hold_back("answer</tool_call>", &tags), 0);
}

#[test]
fn hold_prefixes_groups_by_last_char_longest_first() {
    // "<aa>" has proper prefixes "<", "<a", "<aa"; the two ending in 'a' group together, longest first.
    let prefixes = hold_prefixes(&["<aa>"]);
    let a_bucket = prefixes.get(&'a').unwrap();
    assert_eq!(a_bucket, &vec!["<aa".to_string(), "<a".to_string()]);
}
