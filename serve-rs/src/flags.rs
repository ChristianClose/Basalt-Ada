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
#[path = "../test/test_flags.rs"]
mod tests;
