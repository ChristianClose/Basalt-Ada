use super::*;
use serde_json::json;

/// handler.py:709-721's validation as a pure decision: absent fields stay out of the updates,
/// nulls pass through as None, numbers pass through as figures, and a bool, a non-number,
/// a non-finite or a negative one is the request's fault with Python's own words.
#[test]
fn the_pricing_updates_follow_the_validation() {
    // Absent fields: no updates at all.
    assert_eq!(pricing_updates(&json!({})).unwrap(), Vec::new());
    // Numbers in the table's order, with nulls kept as None.
    let updates = pricing_updates(&json!({
        "cost_cache_hit_per_million": null,
        "cost_input_per_million": 3.0,
        "cost_output_per_million": 0,
    }))
    .unwrap();
    assert_eq!(
        updates,
        vec![
            ("cost_input_per_million".to_string(), Some(3.0)),
            ("cost_output_per_million".to_string(), Some(0.0)),
            ("cost_cache_hit_per_million".to_string(), None),
        ]
    );
    // The refusals, each in Python's words.
    assert_eq!(
        pricing_updates(&json!({ "cost_input_per_million": "3" })).unwrap_err(),
        "cost_input_per_million: a number or null"
    );
    assert_eq!(
        pricing_updates(&json!({ "cost_input_per_million": true })).unwrap_err(),
        "cost_input_per_million: a number or null"
    );
    assert_eq!(
        pricing_updates(&json!({ "cost_input_per_million": [1] })).unwrap_err(),
        "cost_input_per_million: a number or null"
    );
    assert_eq!(
        pricing_updates(&json!({ "cost_output_per_million": -1.5 })).unwrap_err(),
        "cost_output_per_million: a non-negative number or null"
    );
}

/// `_salty_change`'s field check (handler_pages.py:190-196): the keys a propose or a save may
/// carry — `revision` only for a save — and Python's truthiness for `remove`
/// (`req.get("remove") or False`, then `isinstance(remove, bool)`).
#[test]
fn the_salty_fields_follow_the_validation() {
    const SHAPE: &str =
        "send {\"target\": BLOCK, \"changes\": {KEY: VALUE}}, or {\"target\": BLOCK, \"remove\": true}";
    // The known keys pass; a save alone carries `revision`.
    assert_eq!(salty_fields(&json!({ "target": "server" }), false), Ok(false));
    assert_eq!(salty_fields(&json!({ "target": "server", "revision": "r" }), true), Ok(false));
    // A propose with `revision`, or either with a key the route does not know: Python's words.
    assert_eq!(
        salty_fields(&json!({ "target": "server", "revision": "r" }), false),
        Err(SHAPE.to_string())
    );
    assert_eq!(
        salty_fields(&json!({ "target": "server", "extra": 1 }), true),
        Err(SHAPE.to_string())
    );
    // Python's `or False`: the falsy values read as false ...
    for falsy in [json!(null), json!(false), json!(0), json!(0.0), json!(""), json!([]), json!({})] {
        assert_eq!(
            salty_fields(&json!({ "remove": falsy }), false),
            Ok(false),
            "{falsy} reads as false"
        );
    }
    // ... and a truthy one must be a bool.
    assert_eq!(salty_fields(&json!({ "remove": true }), false), Ok(true));
    for truthy in [json!(5), json!("yes"), json!([1]), json!({ "a": 1 })] {
        assert_eq!(
            salty_fields(&json!({ "remove": truthy }), false),
            Err("remove: true or false".to_string()),
            "{truthy} is not a bool"
        );
    }
}
