//! OpenAI `logit_bias`: a {token id: bias} map added to the logits before sampling, checked before any streaming.
//!
//! Port of `serve/api/logit_bias.py`. `normalize` parses and validates the request's map; `engine_key`
//! renders the engine protocol's ` logit_bias=id:value,...` (sorted by id, biases with Python's `.9g`
//! formatting); `checked` refuses a bias this engine build cannot apply. Everything here is pure logic
//! — no engine, no I/O — so it is unit-tested against the behaviours pinned by
//! `serve/tests/test_logit_bias.py`. The handler stores the checked map under [`REQUEST_KEY`]; the
//! engine line is assembled by the caller.
//!
//! The bias map is a `BTreeMap<i64, f64>`: integer ids (so `engine_key`'s "only integer ids are
//! forwarded" rule is enforced by the type, not a runtime check) ordered by id, which is exactly the
//! `sorted(bias.items())` order the engine protocol uses.

use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

use crate::engine_lines::int_fact;

/// The engine-side key of a request; the handler stores the checked map there, so only Chat Completions sets it.
pub const REQUEST_KEY: &str = "_logit_bias";

/// The largest token id the engine accepts (`2**31 - 1` in the Python).
const TOKEN_ID_MAX: i64 = (1i64 << 31) - 1;
/// The smallest allowed bias; `-100` bans the token.
const BIAS_MIN: f64 = -100.0;
/// The largest allowed bias.
const BIAS_MAX: f64 = 100.0;
/// Significant digits in the engine wire format (Python's `:.9g`).
const G_PRECISION: i32 = 9;

/// The request's `logit_bias` as {token id: bias}; the `Err` is the `ValueError` message naming the
/// problem. Biases are -100..100 (-100 bans the token); an empty or absent map is no bias.
///
/// Mirrors `normalize` in `serve/api/logit_bias.py`. Token ids are JSON object keys, so they are
/// always strings here; a key is a token id only when it is one or more ASCII digits.
pub fn normalize(value: Option<&Value>, vocab_size: Option<i64>) -> Result<BTreeMap<i64, f64>, String> {
    let Some(value) = value else {
        return Ok(BTreeMap::new());
    };
    let Some(obj) = value.as_object() else {
        return Err("logit_bias: expected an object mapping token ids to biases".to_string());
    };
    let mut out: BTreeMap<i64, f64> = BTreeMap::new();
    for (key, bias) in obj {
        // `re.fullmatch(r"[0-9]+", str(key))`: one or more ASCII digits, the whole string.
        if !is_all_ascii_digits(key) {
            return Err(format!(
                "logit_bias: {} is not a token id (a non-negative whole number)",
                py_str_repr(key)
            ));
        }
        let token: i64 = match key.parse::<i64>() {
            Ok(token) => token,
            Err(_) => {
                // Far more digits than i64 holds — necessarily past TOKEN_ID_MAX. The digits are the token.
                let digits = key.trim_start_matches('0');
                let digits = if digits.is_empty() { "0" } else { digits };
                return Err(format!("logit_bias: token id {digits} is outside the model's vocabulary"));
            }
        };
        if token > TOKEN_ID_MAX || vocab_size.map_or(false, |vs| token >= vs) {
            return Err(format!("logit_bias: token id {token} is outside the model's vocabulary"));
        }
        if out.contains_key(&token) {
            return Err(format!("logit_bias: token id {token} appears twice"));
        }
        // `isinstance(bias, bool) or not isinstance(bias, (int, float)) or not -100 <= bias <= 100 or not isfinite`:
        // a bool, a non-number, an out-of-range number and a non-finite number all give the same message, and
        // `as_f64` is None for every one of those (JSON carries no NaN/inf), so one guard covers them.
        let bias = match bias.as_f64() {
            Some(b) if b.is_finite() && b >= BIAS_MIN && b <= BIAS_MAX => b,
            _ => {
                return Err(format!(
                    "logit_bias: the bias of token {token} must be a number from -100 to 100"
                ))
            }
        };
        out.insert(token, bias);
    }
    // A map that bans every token leaves the sampler nothing to choose.
    if let Some(vs) = vocab_size {
        let banned = out.values().filter(|b| **b == BIAS_MIN).count();
        if banned >= vs as usize {
            return Err("logit_bias: it bans every token".to_string());
        }
    }
    Ok(out)
}

/// The engine protocol's ` logit_bias=id:value,...` (sorted by id), or nothing for an empty/absent map.
///
/// Mirrors `engine_key` in `serve/api/logit_bias.py`. The `BTreeMap<i64, f64>` only ever holds the
/// integer ids `normalize` produces, in id order, so the Python's "a request body's string keys are
/// never forwarded" guard is structural here: a raw body map is a `Value`, not this type.
pub fn engine_key(bias: Option<&BTreeMap<i64, f64>>) -> String {
    let Some(bias) = bias.filter(|b| !b.is_empty()) else {
        return String::new();
    };
    let pairs: Vec<String> = bias
        .iter()
        .map(|(token, bias)| format!("{token}:{}", format_g(*bias)))
        .collect();
    format!(" logit_bias={}", pairs.join(","))
}

/// The request's bias, refused when this engine cannot apply it.
///
/// Mirrors `checked` in `serve/api/logit_bias.py`. The engine reports its vocabulary size as the
/// `logit_bias` member of its INFO facts (an engine that has not started carries no `context` fact:
/// not judged). `info` is the engine's INFO facts as the protocol delivers them — every value a string
/// — and `batch` its slot count; the caller reads both off the engine. Python's `info_facts` types a
/// fact as an integer when its text is all digits, so [`int_fact`] applies that typing here: a fact
/// counts as the integer it looks like exactly when Python would have stored it as one.
pub fn checked(
    logit_bias: Option<&Value>,
    info: Option<&HashMap<String, String>>,
    batch: usize,
) -> Result<BTreeMap<i64, f64>, String> {
    // `started = isinstance(info, dict) and "context" in info`
    let started = info.map_or(false, |info| info.contains_key("context"));
    // `vocab = info.get("logit_bias") if started else None`; `known = isinstance(vocab, int) and vocab > 1`
    let vocab_size = if started {
        info.and_then(|info| info.get("logit_bias"))
            .and_then(|value| int_fact(value))
            .filter(|v| *v > 1)
    } else {
        None
    };
    let known = vocab_size.is_some();

    let bias = normalize(logit_bias, vocab_size)?;
    if !bias.is_empty() && started && !known {
        return Err("logit_bias: this engine build cannot apply token biases".to_string());
    }
    // `if bias and engine.batch and not (isinstance(info, dict) and info.get("slot_bias"))`: Python
    // truthiness — an integer fact is truthy when not 0, a string fact when not empty.
    let slot_bias_ok = info.map_or(false, |info| match info.get("slot_bias") {
        Some(value) => match int_fact(value) {
            Some(number) => number != 0,
            None => !value.is_empty(),
        },
        None => false,
    });
    if !bias.is_empty() && batch > 0 && !slot_bias_ok {
        return Err("logit_bias: not supported beside other slots on this model".to_string());
    }
    Ok(bias)
}

/// One or more ASCII digits, the whole string (Python's `re.fullmatch(r"[0-9]+", ...)`).
fn is_all_ascii_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// Python's `repr` of a string: single quotes, escaping backslash, quote and the control characters.
fn py_str_repr(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out.push('\'');
    out
}

/// Python's `f"{value:.9g}"`: at most [`G_PRECISION`] significant digits. Scientific notation (a
/// signed exponent of at least two digits, `e+10` / `e-05`) when the decimal exponent is `< -4` or
/// `>= 9`; otherwise fixed notation. Trailing zeros — and a point left bare — are removed.
fn format_g(value: f64) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() { "-0".to_string() } else { "0".to_string() };
    }
    // Round to G_PRECISION significant digits first (Rust's `{:.*e}`), so a carry
    // (9.9999999995 -> 10) shows up in the exponent we then classify on.
    let sci = format!("{:.*e}", (G_PRECISION - 1) as usize, value);
    let (mantissa, exp) = sci.split_once('e').expect("Rust's {:e} always writes an exponent");
    let exp10: i32 = exp.parse().expect("Rust's {:e} exponent is an integer");
    let mantissa = trim_trailing_zeros(mantissa);
    if exp10 < -4 || exp10 >= G_PRECISION {
        let sign = if exp10 < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exp10.abs())
    } else {
        let decimals = (G_PRECISION - 1 - exp10).max(0) as usize;
        let mut s = format!("{:.*}", decimals, value);
        trim_trailing_zeros_in_place(&mut s);
        s
    }
}

fn trim_trailing_zeros(s: &str) -> String {
    let t = s.trim_end_matches('0');
    if t.ends_with('.') {
        t.trim_end_matches('.').to_string()
    } else {
        t.to_string()
    }
}

fn trim_trailing_zeros_in_place(s: &mut String) {
    if s.contains('.') {
        let t = s.trim_end_matches('0');
        *s = if t.ends_with('.') {
            t.trim_end_matches('.').to_string()
        } else {
            t.to_string()
        };
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn expected(pairs: &[(i64, f64)]) -> BTreeMap<i64, f64> {
        pairs.iter().map(|&(token, bias)| (token, bias)).collect()
    }

    /// The engine's INFO facts as the protocol delivers them: every value a string.
    fn info(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs.iter().map(|&(k, v)| (k.to_string(), v.to_string())).collect()
    }

    // ---- normalize -----------------------------------------------------------

    #[test]
    fn a_map_of_ids_to_biases() {
        let got = normalize(Some(&json!({ "7": -100, "9": 2.5, "11": 1 })), Some(20)).unwrap();
        assert_eq!(got, expected(&[(7, -100.0), (9, 2.5), (11, 1.0)]));
        // An empty or absent map is no bias.
        assert!(normalize(None, Some(20)).unwrap().is_empty());
        assert!(normalize(Some(&json!({})), Some(20)).unwrap().is_empty());
    }

    #[test]
    fn bad_values_are_named() {
        // Mirrors test_bad_values_are_named (the JSON-representable cases; a JSON number cannot be
        // NaN/inf, and a JSON object key is always a string, so those Python-only shapes do not occur).
        let bad: Vec<(Value, &str)> = vec![
            (json!(true), "expected an object"),
            (json!(1), "expected an object"),
            (json!("x"), "expected an object"),
            (json!([[1, 2]]), "expected an object"),
            (json!({ "-1": 0 }), "is not a token id"),
            (json!({ "1.5": 0 }), "is not a token id"),
            (json!({ "a": 0 }), "is not a token id"),
            (json!({ "20": 0 }), "outside the model's vocabulary"),
            (json!({ "1": 101 }), "must be a number from -100 to 100"),
            (json!({ "1": -101 }), "must be a number from -100 to 100"),
            (json!({ "1": true }), "must be a number from -100 to 100"),
            (json!({ "1": "5" }), "must be a number from -100 to 100"),
            (json!({ "1": null }), "must be a number from -100 to 100"),
            (json!({ "1": 0, "01": 3 }), "appears twice"),
            (json!({ "99999999999": 0 }), "outside the model's vocabulary"),
        ];
        for (value, want) in bad {
            let err = normalize(Some(&value), Some(20)).expect_err("must be rejected");
            assert!(err.contains("logit_bias"), "names logit_bias: {err}");
            assert!(err.contains(want), "for {value}: {err}");
        }
    }

    #[test]
    fn a_token_id_is_rendered_with_python_repr() {
        // `{key!r}` in the message is Python's repr of the offending key.
        let err = normalize(Some(&json!({ "a": 0 })), Some(20)).unwrap_err();
        assert_eq!(err, "logit_bias: 'a' is not a token id (a non-negative whole number)");
    }

    #[test]
    fn banning_the_whole_vocabulary_is_refused() {
        // Mirrors test_banning_the_whole_vocabulary_is_refused.
        let mut all = serde_json::Map::new();
        for i in 0..10 {
            all.insert(i.to_string(), json!(-100));
        }
        let err = normalize(Some(&Value::Object(all)), Some(10)).unwrap_err();
        assert!(err.contains("every token"), "{err}");
        let mut nine = serde_json::Map::new();
        for i in 0..9 {
            nine.insert(i.to_string(), json!(-100));
        }
        assert_eq!(normalize(Some(&Value::Object(nine)), Some(10)).unwrap().len(), 9);
    }

    // ---- engine_key ----------------------------------------------------------

    #[test]
    fn engine_key_is_sorted_and_uses_nine_significant_digits() {
        // Mirrors test_engine_key.
        let bias = normalize(Some(&json!({ "9": 2.5, "7": -100 })), Some(20)).unwrap();
        assert_eq!(engine_key(Some(&bias)), " logit_bias=7:-100,9:2.5");
        let bias = normalize(Some(&json!({ "7": -99.99999 })), None).unwrap();
        assert_eq!(engine_key(Some(&bias)), " logit_bias=7:-99.99999");
        assert_eq!(engine_key(None), "");
        assert_eq!(engine_key(Some(&BTreeMap::new())), "");
        // A request body's own string keys are never forwarded: the handler stores the normalised
        // (integer-keyed) map, so engine_key only ever sees integer ids.
    }

    #[test]
    fn format_g_matches_python() {
        assert_eq!(format_g(-100.0), "-100");
        assert_eq!(format_g(100.0), "100");
        assert_eq!(format_g(2.5), "2.5");
        assert_eq!(format_g(-99.99999), "-99.99999");
        assert_eq!(format_g(0.0), "0");
        assert_eq!(format_g(1.0), "1");
        assert_eq!(format_g(0.0001), "0.0001");
        // Scientific notation past the fixed-notation window.
        assert_eq!(format_g(1e-5), "1e-05");
        assert_eq!(format_g(1e10), "1e+10");
    }

    // ---- checked -------------------------------------------------------------

    #[test]
    fn engine_support_is_judged_from_the_engine_info() {
        // Mirrors test_engine_support. The engine's INFO facts arrive as strings (the protocol's
        // `INFO k=v` words); `checked` applies Python's `info_facts` typing to them.
        let req_bias = json!({ "5": 1 });
        let started = info(&[("context", "4096"), ("logit_bias", "10")]);
        assert_eq!(checked(Some(&req_bias), Some(&started), 0).unwrap(), expected(&[(5, 1.0)]));
        // A token outside the engine's vocabulary.
        assert!(
            checked(Some(&json!({ "10": 1 })), Some(&started), 0)
                .unwrap_err()
                .contains("outside the model's vocabulary")
        );
        // Started, but the engine build reports no logit_bias support.
        let no_support = info(&[("context", "4096")]);
        assert!(
            checked(Some(&req_bias), Some(&no_support), 0)
                .unwrap_err()
                .contains("cannot apply")
        );
        // A `logit_bias` fact that is not an integer is no support either.
        let not_an_int = info(&[("context", "4096"), ("logit_bias", "ten")]);
        assert!(
            checked(Some(&req_bias), Some(&not_an_int), 0)
                .unwrap_err()
                .contains("cannot apply")
        );
        // Batching without slot_bias support.
        assert!(checked(Some(&req_bias), Some(&started), 1).unwrap_err().contains("beside other slots"));
        assert!(checked(Some(&req_bias), Some(&started), 2).unwrap_err().contains("beside other slots"));
        // Batching with slot_bias is fine.
        let slotted = info(&[("context", "4096"), ("logit_bias", "10"), ("slot_bias", "1")]);
        assert_eq!(checked(Some(&req_bias), Some(&slotted), 1).unwrap(), expected(&[(5, 1.0)]));
        assert_eq!(checked(Some(&req_bias), Some(&slotted), 2).unwrap().len(), 1);
        // A slot_bias of 0 is no support (Python falsiness of 0).
        let zero_slots = info(&[("context", "4096"), ("logit_bias", "10"), ("slot_bias", "0")]);
        assert!(checked(Some(&req_bias), Some(&zero_slots), 1).unwrap_err().contains("beside other slots"));
        // Not started (no `context`): not judged, so the bias passes through unbounded.
        assert_eq!(
            checked(Some(&req_bias), Some(&info(&[("version", "1")])), 0).unwrap(),
            expected(&[(5, 1.0)])
        );
        assert_eq!(checked(Some(&req_bias), None, 0).unwrap(), expected(&[(5, 1.0)]));
        // No bias: nothing to judge, even beside other slots.
        assert!(checked(None, Some(&info(&[("context", "1")])), 2).unwrap().is_empty());
    }
}