use super::*;

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[test]
fn reads_the_last_whole_number() {
    assert_eq!(
        flag_int(&words(&["--max-context", "8192", "--max-context", "16384"]), "--max-context"),
        Some(16384)
    );
}

#[test]
fn absent_flag_or_missing_value_is_none() {
    assert_eq!(flag_int(&words(&[]), "--max-context"), None);
    assert_eq!(flag_int(&words(&["--max-context"]), "--max-context"), None);
}

#[test]
fn value_that_is_not_an_integer_is_none_not_an_exception() {
    // `--max-context 8k` used to end the server in a traceback before the engine could name
    // the flag.
    for bad in ["8k", "abc", "1.5", ""] {
        assert_eq!(flag_int(&words(&["--max-context", bad]), "--max-context"), None, "{bad}");
        assert_eq!(flag_value(&words(&["--max-context", bad]), "--max-context"), Some(bad));
    }
}

#[test]
fn zero_is_a_value_and_still_wins() {
    assert_eq!(flag_int(&words(&["--max-context", "0"]), "--max-context"), Some(0));
}

#[test]
fn flag_value_reads_the_word_after_the_last_flag() {
    assert_eq!(
        flag_value(&words(&["--a", "1", "--b", "two"]), "--b"),
        Some("two")
    );
    assert_eq!(flag_value(&words(&["--a", "1"]), "--missing"), None);
}

#[test]
fn py_int_follows_python_int_grammar() {
    assert_eq!(py_int(" 10 "), Some(10));
    assert_eq!(py_int("+10"), Some(10));
    assert_eq!(py_int("-10"), Some(-10));
    assert_eq!(py_int("1_000"), Some(1000));
    assert_eq!(py_int("1__0"), None);
    assert_eq!(py_int("_10"), None);
    assert_eq!(py_int("10_"), None);
    assert_eq!(py_int(""), None);
    assert_eq!(py_int("-"), None);
    assert_eq!(py_int("+"), None);
    assert_eq!(py_int("+-10"), None);
    assert_eq!(py_int("-1a"), None);
    assert_eq!(py_int("-9223372036854775808"), Some(i64::MIN));
}

#[test]
fn the_python_error_text_is_re_raised_unchanged() {
    assert_eq!(py_int_error("8k"), "invalid literal for int() with base 10: '8k'");
}
