//! Reading engine flags from a list of command-line words.
//!
//! Mirrors `serve/engine/flags.py`: the engine's own parser lets a later flag win, so the last
//! occurrence is the one that counts; a value that is not an integer is left for the engine to
//! refuse by name (the server must not stop on it first).
#![allow(dead_code)] // TODO(p4-engine-mgmt): consumers (process.py start-up) land with p4-engine-run.

/// The index of the last `flag` in `words` (the engine's parser lets a later one win), or None.
pub fn flag_index(words: &[String], flag: &str) -> Option<usize> {
    words.iter().rposition(|word| word == flag)
}

/// The word after the last `flag`; None when absent or when no word follows.
pub fn flag_value<'a>(words: &'a [String], flag: &str) -> Option<&'a str> {
    let index = flag_index(words, flag)?;
    words.get(index + 1).map(String::as_str)
}

/// The whole number after the last `flag`; None when absent or when the word is not one (`8k`):
/// the engine refuses that value by name, so the server must not stop on it first.
pub fn flag_int(words: &[String], flag: &str) -> Option<i64> {
    py_int(flag_value(words, flag)?)
}

/// Python's `int(text)` over the domain the engine's flags reach: optional surrounding
/// whitespace, one optional sign, and ASCII digits with single underscores between digits
/// (`1_000`). Python also accepts Unicode digits; the engine's argv is ASCII, so it does not.
pub(crate) fn py_int(text: &str) -> Option<i64> {
    let text = text.trim();
    let (negative, text) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    // An underscore may sit between digits only: not leading, not trailing, never doubled.
    let mut digits = String::with_capacity(text.len());
    let mut previous_digit = false;
    for c in text.chars() {
        if c == '_' {
            if !previous_digit {
                return None;
            }
            previous_digit = false;
        } else if c.is_ascii_digit() {
            digits.push(c);
            previous_digit = true;
        } else {
            return None;
        }
    }
    if digits.is_empty() || !previous_digit {
        return None;
    }
    let mut signed = String::with_capacity(digits.len() + 1);
    if negative {
        signed.push('-');
    }
    signed.push_str(&digits);
    signed.parse().ok()
}

/// Python's `ValueError` text for `int(text)`, re-raised unchanged by the callers that surface it.
/// Python uses `repr(text)` here (which switches quote characters around an embedded quote); the
/// engine's flag values are plain words, so a single pair of quotes is faithful for them.
pub(crate) fn py_int_error(text: &str) -> String {
    format!("invalid literal for int() with base 10: '{text}'")
}

#[cfg(test)]
mod tests {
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
}