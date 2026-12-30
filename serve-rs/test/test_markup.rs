// Mirrors serve/tests/test_tool_markup_retry.py — the `Tail` and `Hold` classes. The `Retry` class needs
// Service (p4-router-service) and is not ported yet.
use super::*;

/// A complete `<tool_call>` block the parser read as text (Python's `CALL`).
const CALL: &str = "<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n</tool_call>";
/// The live stray-markup shape: a bare fence, a nested ```python block, its closer, one more fence, then a real
/// call at the start of a line (Python's `STRAY`, minus the `CALL` it ends with).
const STRAY_HEAD: &str =
    "the reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nso the call is read.\n\n";

fn stray() -> String {
    format!("{STRAY_HEAD}{CALL}")
}

#[test]
fn what_a_text_ends_in() {
    let cases: Vec<(String, Option<(usize, &'static str)>)> = vec![
        (CALL.to_string(), Some((0, "unreadable"))),
        (format!("answer\n\n{CALL}"), Some((8, "unreadable"))),
        (format!("answer\n\n{CALL}\nmore"), None),
        ("answer\n\n<tool_call>\n<function=bash>\n".to_string(), Some((8, "cut_off"))),
        (stray(), Some((83, "unreadable"))), // four fence marks: even, so not "fence"
        (format!("x\n```\n{CALL}"), Some((6, "fence"))), // one fence mark: the reply left a fence open
    ];
    for (text, want) in &cases {
        assert_eq!(&dead_markup_tail(text), want, "text: {:?}", &text[..text.len().min(34)]);
    }
    assert_eq!(markup_names(&stray()), vec!["bash".to_string()]);
}

#[test]
fn the_note_says_why() {
    let names: Vec<String> = ["nosuch"].iter().map(|s| s.to_string()).collect();
    let declared: Vec<String> = ["bash", "read"].iter().map(|s| s.to_string()).collect();
    for reason in ["rejected", "fence", "cut_off", "unreadable"] {
        let note = tool_retry_note(reason, &names, &declared);
        assert!(note.contains("bash, read"), "{reason}");
        assert!(note.contains("<function=TOOL_NAME>"), "{reason}");
    }
    assert!(tool_retry_note("rejected", &names, &["bash".to_string()]).contains("`nosuch`"));
}

#[test]
fn an_opener_at_a_line_start_is_held_until_the_reply_goes_on() {
    let mut hold = ToolMarkupHold::new(true);
    assert_eq!(
        hold.push(vec![Event::content("a `x` b\n".to_string())]),
        vec![Event::content("a `x` b\n".to_string())]
    );
    assert_eq!(hold.push(vec![Event::content(CALL.to_string())]), Vec::new()); // held: the reply may be writing a call
    assert_eq!(hold.text(), CALL);
}

#[test]
fn a_fenced_example_is_not_held() {
    let mut hold = ToolMarkupHold::new(true);
    let out = hold.push(vec![Event::content(format!("example:\n```xml\n{CALL}\n```\nDone."))]);
    assert!(hold.held.is_empty());
    let joined: String = out.iter().map(|e| e.text.clone()).collect();
    assert!(joined.contains(CALL));
}

#[test]
fn an_unarmed_hold_sends_everything() {
    let mut hold = ToolMarkupHold::new(false);
    assert_eq!(hold.push(vec![Event::content(CALL.to_string())]).len(), 1);
    assert!(hold.held.is_empty());
}
