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
