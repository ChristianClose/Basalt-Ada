use super::*;

/// Python's `config._num`: a JSON number, booleans excluded; a float must be finite.
pub(crate) fn num(v: &Value) -> bool {
    match v {
        Value::Bool(_) => false,
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                true
            } else {
                n.as_f64().is_some_and(f64::is_finite)
            }
        }
        _ => false,
    }
}

/// Python's `config._whole`: a JSON number holding a whole value, booleans excluded.
pub(super) fn whole(v: &Value) -> bool {
    match v {
        Value::Bool(_) => false,
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                true
            } else {
                n.as_f64().is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
        }
        _ => false,
    }
}

/// The number behind a value already known to be [`num`], for the range comparisons below.
pub(super) fn num_f64(v: &Value) -> Option<f64> {
    if num(v) {
        v.as_f64()
    } else {
        None
    }
}

/// The engine's penalty window holds at most this many tokens. Python's `config.PENALTY_WINDOW_MAX`
/// (src/program/serve/state.hpp, kPenaltyWindowCap).
pub const PENALTY_WINDOW_MAX: i64 = 4096;

pub(super) fn num_ge0(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| f >= 0.0)
}
pub(super) fn num_0_lt_1(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| f > 0.0 && f <= 1.0)
}
pub(super) fn num_0_to_1(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| (0.0..=1.0).contains(&f))
}
pub(super) fn num_pos(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| f > 0.0)
}
pub(super) fn num_0_to_half(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| f >= 0.0 && f <= 0.5)
}
pub(super) fn whole_ge_m1(v: &Value) -> bool {
    whole(v) && v.as_f64().is_some_and(|f| f >= -1.0)
}
pub(super) fn whole_0_to_pen(v: &Value) -> bool {
    whole(v) && v.as_f64().is_some_and(|f| f >= 0.0 && f <= PENALTY_WINDOW_MAX as f64)
}
pub(super) fn whole_seed(v: &Value) -> bool {
    if !whole(v) {
        return false;
    }
    // Every integer JSON value fits -2^63..2^64; a float holding a whole number is compared as a number.
    if v.is_i64() || v.is_u64() {
        return true;
    }
    v.as_f64()
        .is_some_and(|f| f >= -((1u64 << 63) as f64) && f < ((1u64 << 63) as f64) * 2.0)
}

/// One `config.SAMPLING_KEYS` entry: the request key, its converter, its range test and what the refusal names.
pub struct SamplingKey {
    pub key: &'static str,
    pub convert: fn(&Value) -> Value,
    pub ok: fn(&Value) -> bool,
    pub expected: &'static str,
}

/// Python's `float` converter for a sampling key that has passed its check.
pub(super) fn convert_float(v: &Value) -> Value {
    Value::from(v.as_f64().unwrap_or(0.0))
}
/// Python's `int` converter: truncate toward zero, keeping the widest integer the value needs.
pub(super) fn convert_int(v: &Value) -> Value {
    if let Some(i) = v.as_i64() {
        return Value::from(i);
    }
    if let Some(u) = v.as_u64() {
        return Value::from(u);
    }
    Value::from(v.as_f64().unwrap_or(0.0) as i64)
}

/// Python's `config.SAMPLING_KEYS`, in insertion order — the first key out of range is the one a refusal names.
/// The model file, the launch options and every request share it; the `convert` half normalizes a value that has
/// passed its check to the type the engine's sampling code expects.
pub const SAMPLING_KEYS: &[SamplingKey] = &[
    SamplingKey { key: "temperature", convert: convert_float, ok: num_ge0, expected: "a number >= 0 (0 = greedy)" },
    SamplingKey { key: "top_p", convert: convert_float, ok: num_0_lt_1, expected: "0 < top_p <= 1" },
    SamplingKey { key: "min_p", convert: convert_float, ok: num_0_to_1, expected: "0 <= min_p <= 1" },
    SamplingKey {
        key: "top_k",
        convert: convert_int,
        ok: whole_ge_m1,
        expected: "an integer >= -1 (0 or -1 = off: every token)",
    },
    SamplingKey { key: "presence_penalty", convert: convert_float, ok: num, expected: "a number" },
    SamplingKey { key: "frequency_penalty", convert: convert_float, ok: num, expected: "a number" },
    SamplingKey { key: "repetition_penalty", convert: convert_float, ok: num_pos, expected: "a number > 0 (1 = off)" },
    SamplingKey {
        key: "penalty_last_n",
        convert: convert_int,
        ok: whole_0_to_pen,
        expected: "an integer 0..4096 (the engine's penalty window)",
    },
    SamplingKey { key: "seed", convert: convert_int, ok: whole_seed, expected: "an integer" },
    SamplingKey { key: "tfs", convert: convert_float, ok: num_0_to_1, expected: "a number 0..1 (0 or 1 = off)" },
    SamplingKey { key: "typical", convert: convert_float, ok: num_0_to_1, expected: "a number 0..1 (0 or 1 = off)" },
    SamplingKey { key: "top_a", convert: convert_float, ok: num_0_to_1, expected: "a number 0..1 (0 = off)" },
    SamplingKey { key: "xtc_threshold", convert: convert_float, ok: num_0_to_half, expected: "a number 0..0.5" },
    SamplingKey { key: "xtc_probability", convert: convert_float, ok: num_0_to_1, expected: "a number 0..1 (0 = off)" },
    SamplingKey { key: "dynatemp_min", convert: convert_float, ok: num_ge0, expected: "a number >= 0" },
    SamplingKey { key: "dynatemp_max", convert: convert_float, ok: num_ge0, expected: "a number >= 0" },
    SamplingKey { key: "dynatemp_exponent", convert: convert_float, ok: num_ge0, expected: "a number >= 0" },
    SamplingKey {
        key: "smoothing_factor",
        convert: convert_float,
        ok: num_ge0,
        expected: "a number >= 0 (0 = off)",
    },
    SamplingKey { key: "smoothing_curve", convert: convert_float, ok: num, expected: "a number" },
    SamplingKey {
        key: "thinking_temperature",
        convert: convert_float,
        ok: num_ge0,
        expected: "a number >= 0 (the thinking block's temperature; temperature applies after </think>)",
    },
];

/// Python's `config.SAMPLING_NAMES`: the console's short names for a few keys; the rest print under their own name.
#[allow(dead_code)] // staged: the sampling-config feature rides the config-console wiring; these shorten the keys it prints.
pub const SAMPLING_NAMES: [(&str, &str); 5] = [
    ("temperature", "temp"),
    ("presence_penalty", "pres"),
    ("frequency_penalty", "freq"),
    ("repetition_penalty", "rep"),
    ("thinking_temperature", "think_temp"),
];

/// Python's `config.SAMPLING_OFF`: the value each key holds when it changes nothing, so the startup line leaves it out.
#[allow(dead_code)] // staged: the sampling-config feature rides the config-console wiring; these are the no-op values it leaves out.
pub const SAMPLING_OFF: [(&str, f64); 5] = [
    ("min_p", 0.0),
    ("presence_penalty", 0.0),
    ("frequency_penalty", 0.0),
    ("repetition_penalty", 1.0),
    ("top_k", -1.0),
];

/// Python's `config.checked_sampling`: a request's sampling fields against [`SAMPLING_KEYS`] (the model file's
/// rules), plus the per-key special checks. A field left out or null takes the defaults; a value is never changed —
/// what passes reaches the engine as sent. `Err` carries the message the 400 names.
pub fn checked_sampling(req: &Map<String, Value>) -> Result<(), String> {
    for spec in SAMPLING_KEYS {
        if let Some(value) = req.get(spec.key) {
            if !value.is_null() && !(spec.ok)(value) {
                return Err(format!("{}: expected {}, not {}", spec.key, spec.expected, py_repr(value)));
            }
        }
    }
    if let Some(tc) = req.get("think_close") {
        if !tc.is_null() && !valid_think_close(tc) {
            return Err(format!("think_close: expected an integer -1..{THINK_CLOSE_MAX}, not {}", py_repr(tc)));
        }
    }
    if let Some(tcs) = req.get("think_close_seq") {
        if !tcs.is_null() && !valid_think_close_seq(tcs) {
            return Err(format!(
                "think_close_seq: expected 1 to 4 comma-separated token ids 0..{THINK_CLOSE_MAX}, not {}",
                py_repr(tcs)
            ));
        }
    }
    if let Some(rd) = req.get("relaxed_drafting") {
        // `rd is not None and rd is not False and not (_num(rd) and 0 <= rd <= 1)`
        let is_false = rd.as_bool() == Some(false);
        if !rd.is_null() && !is_false && !(num(rd) && rd.as_f64().is_some_and(|f| f >= 0.0 && f <= 1.0)) {
            return Err(format!("relaxed_drafting: expected false or a number 0..1, not {}", py_repr(rd)));
        }
    }
    if let Some(sf) = req.get("script_filter") {
        if !sf.is_null() && !sf.as_str().is_some_and(|s| matches!(s, "off" | "auto" | "ban-cjk" | "ban-latin")) {
            return Err(format!(
                "script_filter: expected 'off', 'auto', 'ban-cjk' or 'ban-latin', not {}",
                py_repr(sf)
            ));
        }
    }
    if let Some(m) = req.get("mirostat") {
        if !m.is_null() && num(m) && m.as_f64().is_some_and(|f| f > 0.0) {
            return Err(
                "mirostat: not supported (its state spans the reply, which the speculative windows cannot \
                 follow); use top_k/top_p/min_p or the horde list filters"
                    .to_string(),
            );
        }
    }
    if let Some(order) = req.get("samplers_order") {
        if !order.is_null() {
            // koboldcpp's KCPP_SAMPLER_* enum (top_k=0, top_a=1, top_p=2, tfs=3, typ=4, temp=5, rep_pen=6) or names
            let kcpp = ["top_k", "top_a", "top_p", "tfs", "typical", "temp", "rep_pen"];
            let default = ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"];
            let names: Option<Vec<String>> = order.as_array().and_then(|arr| {
                let idx = |v: &Value| -> Option<usize> {
                    v.as_i64().and_then(|n| if (0..=6).contains(&n) { Some(n as usize) } else { None })
                };
                match arr.iter().map(idx).collect::<Option<Vec<_>>>() {
                    Some(idxs) => Some(idxs.iter().map(|&i| kcpp[i].to_string()).collect()),
                    None if arr.iter().all(|v| v.is_string()) => Some(
                        arr.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect(),
                    ),
                    None => None,
                }
            });
            let is_default = match &names {
                Some(n) => {
                    n.len() == default.len() && n.iter().zip(default.iter()).all(|(a, b)| a.as_str() == *b)
                }
                None => false,
            };
            if !is_default {
                return Err(
                    "samplers_order: only the default order (koboldcpp's [6,0,1,3,4,2,5] = rep_pen,top_k,top_a,\
                     tfs,typical,top_p,temp) is supported; the engine's chain is fixed"
                        .to_string(),
                );
            }
        }
    }
    if let Some(slope) = req.get("rep_pen_slope") {
        if num(slope) && !slope.as_f64().is_some_and(|f| f == 0.0 || f == 1.0) {
            // Python prints the warning and carries on; it is not a refusal.
            println!(
                "[server] warning: rep_pen_slope is ignored (the engine's repetition penalty has no slope)"
            );
        }
    }
    Ok(())
}

/// One `config.MORE_SAMPLERS` entry: the sampler `--more-samplers on` lets a request set, and the value that
/// switches it on. `None` = `dynatemp_min`, which is on when it differs from `dynatemp_max`.
pub struct MoreSampler {
    pub key: &'static str,
    pub on: Option<fn(Option<&Value>) -> bool>,
}

pub(super) fn more_num_0_lt_1(v: Option<&Value>) -> bool {
    v.is_some_and(|v| num(v) && v.as_f64().is_some_and(|f| f > 0.0 && f < 1.0))
}
pub(super) fn more_num_pos(v: Option<&Value>) -> bool {
    v.is_some_and(|v| num(v) && v.as_f64().is_some_and(|f| f > 0.0))
}

/// Python's `config.MORE_SAMPLERS`, in order.
pub const MORE_SAMPLERS: &[MoreSampler] = &[
    MoreSampler { key: "tfs", on: Some(more_num_0_lt_1) },
    MoreSampler { key: "typical", on: Some(more_num_0_lt_1) },
    MoreSampler { key: "top_a", on: Some(more_num_pos) },
    MoreSampler { key: "xtc_probability", on: Some(more_num_pos) },
    MoreSampler { key: "dynatemp_min", on: None },
    MoreSampler { key: "smoothing_factor", on: Some(more_num_pos) },
];

/// Python's `config.more_samplers_on`: the [`MORE_SAMPLERS`] names the request (or a defaults dict) switches on,
/// in table order; `[]` when none.
pub fn more_samplers_on(req: &Map<String, Value>) -> Vec<String> {
    let mut on: Vec<String> = MORE_SAMPLERS
        .iter()
        .filter(|s| s.on.is_some_and(|ok| ok(req.get(s.key))))
        .map(|s| s.key.to_string())
        .collect();
    let lo = req.get("dynatemp_min");
    let hi = req.get("dynatemp_max");
    if lo.is_some_and(|v| num(v))
        && hi.is_some_and(|v| num(v))
        && lo.unwrap().as_f64() != hi.unwrap().as_f64()
        && !on.iter().any(|k| k == "dynatemp_min")
    {
        let pos = MORE_SAMPLERS.iter().position(|s| s.key == "dynatemp_min").unwrap_or(0);
        // Python's `list.insert` appends when the index is past the end; `Vec::insert` panics instead.
        on.insert(pos.min(on.len()), "dynatemp_min".to_string());
    }
    on
}

/// The number behind a defaults entry, or `default` when the key is absent or not a number. Python's
/// `defaults.get(key, default)` over a dict the config and launch options only ever fill with numbers.
#[allow(dead_code)] // staged: the sampling-config feature rides the config-console wiring; this reads its defaults.
pub(super) fn num_default(map: &Map<String, Value>, key: &str, default: f64) -> f64 {
    map.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}

/// Python's `config.unfiltered_penalty`: the effective defaults ask for a repetition penalty with nothing else
/// filtering (a temperature above greedy, an open top-k, top_p 1 and min_p 0).
pub fn unfiltered_penalty(defaults: &Map<String, Value>) -> bool {
    num_default(defaults, "repetition_penalty", 1.0) > 1.0
        && num_default(defaults, "penalty_last_n", 64.0) > 0.0
        && num_default(defaults, "temperature", 1.0) > 0.0
        && num_default(defaults, "top_k", 0.0) <= 0.0
        && num_default(defaults, "top_p", 1.0) == 1.0
        && num_default(defaults, "min_p", 0.0) == 0.0
}

/// Python's `config.sampling_items`: the effective sampling defaults as startup items, leaving out those that change
/// nothing. Each key prints under its console short name ([`SAMPLING_NAMES`]) or its own.
pub fn sampling_items(effective: &Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for (key, value) in effective {
        let off = SAMPLING_OFF.iter().any(|(name, want)| name == key && value.as_f64() == Some(*want));
        let top_k_zero = key == "top_k" && value.as_f64() == Some(0.0);
        if off || top_k_zero {
            continue;
        }
        let name = SAMPLING_NAMES
            .iter()
            .find(|(full, _)| full == key)
            .map(|(_, short)| *short)
            .unwrap_or(key.as_str());
        out.push(format!("{name}={}", py_repr(value)));
    }
    out
}

/// Python's `config.sampling_defaults_from_config`: the model file's sampling defaults (its `sampling` block) —
/// defaults for fields a request omits. A bad value refuses to start; unknown keys are named and ignored. `Err` is
/// the message the start aborts on (Python's `SystemExit`).
#[allow(dead_code)] // staged: the entry-map form the launch-option port calls once the --temperature-class flags exist; the start reads the block it carries directly.
pub fn sampling_defaults_from_config(cfg: &Map<String, Value>) -> Result<Map<String, Value>, String> {
    match cfg.get("sampling").and_then(|v| v.as_object()) {
        Some(items) => sampling_defaults_of(items),
        None => Ok(Map::new()),
    }
}

/// The same check over a model entry's `sampling` block on its own. `ConfiguredModel` carries the
/// block rather than the whole entry, so the start reads its defaults through this (Python's
/// `sampling_defaults_from_config(cfg)` at server.py:404, whose `cfg` is the entry).
pub fn sampling_defaults_of(items: &Map<String, Value>) -> Result<Map<String, Value>, String> {
    let mut out = Map::new();
    for (key, value) in items {
        // `value is None or (key == "top_k" and value == 0)`: a top_k of 0 means no cut, so it is left out.
        if value.is_null() || (key == "top_k" && value.as_f64() == Some(0.0)) {
            continue;
        }
        if let Some(spec) = SAMPLING_KEYS.iter().find(|s| s.key == key.as_str()) {
            if !(spec.ok)(value) {
                return Err(format!("[server] error: sampling.{key}={}: expected {}", py_repr(value), spec.expected));
            }
            out.insert(key.clone(), (spec.convert)(value));
        } else if key == "experimental_speed_projection" {
            if !value.is_boolean() {
                return Err(format!(
                    "[server] error: sampling.{key}={}: expected true or false (the default for requests that \
                     leave it out, when the engine has the vector)",
                    py_repr(value)
                ));
            }
            out.insert(key.clone(), value.clone());
        } else {
            println!("[server] warning: sampling.{key} is not a known key, ignored");
        }
    }
    Ok(out)
}

// ─── startup-line helpers (serve/config.py) ─────────────────────────────────
//
// The pure string builders of a model's startup line. `engine_item`/`start_items`/`engine_groups` come with the
// flag-table port (they read the console labels from data/flags.toml).

/// Python's `config.model_line`: a model's startup line — its name padded to the column of the longest name, then its
/// items. A name longer than `width` is kept whole; trailing whitespace is dropped.
pub fn model_line(name: &str, width: usize, items: &[String]) -> String {
    // Python's `{name:<{width}}` pads by character count, not bytes.
    let name_chars = name.chars().count();
    let padded = if name_chars < width {
        format!("{}{}", name, " ".repeat(width - name_chars))
    } else {
        name.to_string()
    };
    // Python's trailing `.rstrip()` drops the padding when there are no items.
    format!("[server] {padded} {}", items.join(" "))
        .trim_end()
        .to_string()
}

/// Python's `config.slots_text`: the startup slot line — the slots and the context each one can reach (the KV pool) or
/// holds (`--kv-pool full`). `requested` appends a note when it asked for more slots than there are.
#[allow(dead_code)] // staged: the server's startup banner prints the slot line with this.
pub fn slots_text(slots: i64, per_slot: i64, kv_pool: &str, requested: Option<i64>) -> String {
    let reach = if kv_pool == "full" { "" } else { "up to " };
    let mut line = format!("slots {slots} \u{d7} {reach}{per_slot} ctx");
    // Python's `if requested and requested > slots`: a zero or absent request says nothing.
    if let Some(req) = requested {
        if req != 0 && req > slots {
            line += &format!(" (requested --max-running {req}, check KV capacity with --kv-pool {kv_pool})");
        }
    }
    line
}

/// Python's `config.with_spec`: a model's items with `verify-window=N` the window the engine will run (its --gpu-plan
/// answer) in place of the flag as given, and `requested-spec=M` when an explicit --spec differs from it. `None` spec
/// is an engine with no answer: the items are left exactly as they are.
pub fn with_spec(items: &[String], spec: Option<i64>) -> Vec<String> {
    let spec = match spec {
        Some(spec) => spec,
        None => return items.to_vec(),
    };
    // the last "spec=" item's value, if any (Python's `next(... for x in reversed(items) ...)`)
    let requested: Option<&str> = items
        .iter()
        .rev()
        .find(|x| x.starts_with("spec="))
        .and_then(|x| x.split_once('='))
        .map(|(_, value)| value);
    let mut kept: Vec<String> = items.iter().filter(|x| !x.starts_with("spec=")).cloned().collect();
    kept.push(format!("verify-window={spec}"));
    // Python's `if not requested`: an empty value is as good as none.
    let requested = match requested {
        Some(value) if !value.is_empty() => value,
        _ => return kept,
    };
    // a --spec that is not a number counts as differing (Python's `except ValueError: differs = True`)
    let differs = requested.parse::<i64>().map_or(true, |n| n != spec);
    if differs {
        let mut out = kept;
        out.push(format!("requested-spec={requested}"));
        out
    } else {
        kept
    }
}

/// Python's `config.shared_line`: the items every model shares, with the idle sleep when all of several models sleep
/// after the same time; and whether it took the sleep (the models then do not say it each). The sleeps are the
/// `--idle-sleep` seconds, which data/flags.toml (:627) types as float, printed under Python's `:g` general format.
pub fn shared_line(shared: &[String], sleeps: &[Option<f64>]) -> (String, bool) {
    // `s = {x or 0 for x in sleeps}`: a missing or zero sleep collapses to 0. Python's set compares
    // by equality, so the values are collected and compared that way (f64 is not Ord).
    let values: Vec<f64> = sleeps.iter().map(|x| x.unwrap_or(0.0)).collect();
    let sleep = sleeps.len() > 1
        && values.iter().all(|v| *v == values[0])
        && values.first().is_some_and(|v| *v > 0.0);
    let mut parts: Vec<String> = shared.to_vec();
    if sleep {
        if let Some(value) = values.first() {
            parts.push(format!("sleep={}s", py_g(*value)));
        }
    }
    (parts.join(" "), sleep)
}

/// Python's `:g` general format for the sleep seconds: up to six significant digits with the trailing zeros
/// dropped, and the exponent form (`1e+06`) outside that. A whole number of seconds prints bare, which is the
/// case every real `--idle-sleep` lands in.
pub(super) fn py_g(value: f64) -> String {
    // A whole number within the range prints bare: `300.0:g` is "300".
    if value == value.trunc() && value.abs() < 1e6 {
        return format!("{}", value as i64);
    }
    let exponent = value.abs().log10().floor() as i32;
    if exponent < -4 || exponent >= 6 {
        // Six significant digits in exponent form; Python drops the mantissa's trailing zeros.
        let mantissa = value / 10f64.powi(exponent);
        let rounded = (mantissa * 1e5).round() / 1e5;
        return format!(
            "{}e{}{:02}",
            rounded,
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        );
    }
    // Fixed notation with the exponent's worth of decimals dropped, as `:g` does.
    let decimals = (5 - exponent).max(0) as usize;
    let text = format!("{:.*}", decimals, value);
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}




