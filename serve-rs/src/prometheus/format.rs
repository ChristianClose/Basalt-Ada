#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Content negotiation
// ---------------------------------------------------------------------------

/// True when the request asks for Prometheus text format via `?format=prometheus` or an Accept
/// header. Mirrors `wants_prometheus` in `prometheus.py`.
pub fn wants_prometheus(accept: Option<&str>, query_format: Option<&str>) -> bool {
    let qf = query_format.unwrap_or("").to_lowercase();
    if qf == "prometheus" || qf == "prom" || qf == "openmetrics" {
        return true;
    }
    let accept = match accept {
        Some(a) => a,
        None => return false,
    };
    let mut best_prom = -1.0f64;
    let mut best_json = -1.0f64;
    for part in accept.split(',') {
        let items: Vec<&str> = part
            .split(';')
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();
        if items.is_empty() {
            continue;
        }
        let mime = items[0].to_lowercase();
        let mut q = 1.0f64;
        for param in &items[1..] {
            if let Some(rest) = param.to_lowercase().strip_prefix("q=") {
                // Python's `float(param[2:])`, a ValueError becoming 0.0. Rust's parser also takes
                // "inf"/"nan", as Python's does; it is stricter about a leading sign on "inf".
                q = rest.trim().parse::<f64>().unwrap_or(0.0);
            }
        }
        if q <= 0.0 {
            continue;
        }
        if mime == "text/plain" || mime == "application/openmetrics-text" {
            best_prom = best_prom.max(q);
        } else if mime == "application/json" {
            best_json = best_json.max(q);
        }
    }
    best_prom > 0.0 && best_prom >= best_json
}

// ---------------------------------------------------------------------------
// The text-format builders
// ---------------------------------------------------------------------------

/// Escapes a label value for the text format: backslash, quote and newline.
pub(super) fn esc(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Renders a label list, or the empty string for none.
pub(super) fn labels(pairs: &[(String, String)]) -> String {
    if pairs.is_empty() {
        return String::new();
    }
    let mut out = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(k);
        out.push_str("=\"");
        out.push_str(&esc(v));
        out.push_str("\"");
    }
    out.push('}');
    out
}

/// A sample value: an integer or a float, rendered the way Prometheus wants.
#[derive(Clone, Copy, Debug)]
pub enum PromValue {
    Int(i64),
    Float(f64),
}

/// Mirrors `_num` in `prometheus.py`.
///
/// Deviation: Python's `repr(float)` switches to scientific notation at |x| >= 1e16 or < 1e-4, and
/// Rust's `Display` never does; both are valid samples, and the rendered figures stay in the plain
/// range. Python's `isinstance(v, bool)` branch has no Rust counterpart — a bool reaches this as an
/// [`PromValue::Int`], which renders "1"/"0" the same way.
pub(super) fn num(v: &PromValue) -> String {
    match v {
        PromValue::Int(i) => i.to_string(),
        PromValue::Float(f) => {
            if f.is_nan() {
                "NaN".to_string()
            } else if f.is_infinite() {
                if *f > 0.0 {
                    "+Inf".to_string()
                } else {
                    "-Inf".to_string()
                }
            } else if *f == 0.0 {
                "0".to_string()
            } else {
                format!("{}", f)
            }
        }
    }
}

/// Collects samples by metric family so each `# HELP` / `# TYPE` is emitted exactly once. Mirrors
/// `_Builder` in `prometheus.py`; the family order is the insertion order, as Python's `_order` is.
#[derive(Debug, Default)]
pub(super) struct Builder {
    pub(super) families: IndexMap<String, Family>,
}

#[derive(Debug)]
pub(super) struct Family {
    pub(super) kind: String,
    pub(super) help: String,
    pub(super) lines: Vec<String>,
}

impl Builder {
    pub(super) fn add(
        &mut self,
        name: &str,
        kind: &str,
        help_text: &str,
        pairs: &[(String, String)],
        value: PromValue,
    ) {
        let family = self.families.entry(name.to_string()).or_insert_with(|| Family {
            kind: kind.to_string(),
            help: help_text.to_string(),
            lines: Vec::new(),
        });
        family
            .lines
            .push(format!("{}{} {}", name, labels(pairs), num(&value)));
    }

    pub(super) fn add_histogram(
        &mut self,
        name: &str,
        help_text: &str,
        pairs: &[(String, String)],
        snap: &HistSnap,
    ) {
        let family = self
            .families
            .entry(name.to_string())
            .or_insert_with(|| Family {
                kind: "histogram".to_string(),
                help: help_text.to_string(),
                lines: Vec::new(),
            });
        for (i, &bound) in snap.buckets.iter().enumerate() {
            let mut l = pairs.to_vec();
            l.push(("le".to_string(), num(&PromValue::Float(bound))));
            family
                .lines
                .push(format!("{}_bucket{} {}", name, labels(&l), snap.counts[i]));
        }
        let mut l = pairs.to_vec();
        l.push(("le".to_string(), "+Inf".to_string()));
        let inf_count = *snap.counts.last().unwrap_or(&0);
        family
            .lines
            .push(format!("{}_bucket{} {}", name, labels(&l), inf_count));
        family.lines.push(format!(
            "{}_sum{} {}",
            name,
            labels(pairs),
            num(&PromValue::Float(snap.sum))
        ));
        family.lines.push(format!(
            "{}_count{} {}",
            name,
            labels(pairs),
            snap.count
        ));
    }

    pub(super) fn render(&self) -> String {
        let mut out: Vec<String> = Vec::new();
        for (name, family) in &self.families {
            out.push(format!("# HELP {} {}", name, family.help));
            out.push(format!("# TYPE {} {}", name, family.kind));
            out.extend(family.lines.iter().cloned());
        }
        let mut text = out.join("\n");
        text.push('\n');
        text
    }
}

// ---------------------------------------------------------------------------
// Value readers over a metrics dict
// ---------------------------------------------------------------------------

pub(super) fn obj<'a>(v: &'a Value, key: &str) -> Option<&'a Map<String, Value>> {
    v.get(key).and_then(Value::as_object)
}

/// The same over a map already in hand.
pub(super) fn obj_map<'a>(v: &'a Map<String, Value>, key: &str) -> Option<&'a Map<String, Value>> {
    v.get(key).and_then(Value::as_object)
}

/// Python's `int(m.get(key) or default)`: a missing or null figure is the default, a number is
/// truncated toward zero.
pub(super) fn int_or(m: &Map<String, Value>, key: &str, default: i64) -> i64 {
    match m.get(key) {
        Some(Value::Number(n)) => n
            .as_i64()
            .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
        _ => default,
    }
}

/// Python's `float(m.get(key) or default)`.
pub(super) fn float_or(m: &Map<String, Value>, key: &str, default: f64) -> f64 {
    match m.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        _ => default,
    }
}

/// Python's `int(x)` over a present figure: a number truncates toward zero, anything else is absent.
pub(super) fn int_val(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => Some(
            n.as_i64()
                .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
        ),
        _ => None,
    }
}

/// Python's `type(x) is int`: a JSON integer only — a float or a bool does not count.
pub(super) fn strict_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) if n.is_i64() || n.is_u64() => {
            n.as_i64().or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok()))
        }
        _ => None,
    }
}

/// A figure present and not null, as its own integer.
pub(super) fn int_field(m: &Map<String, Value>, key: &str) -> Option<PromValue> {
    m.get(key).filter(|v| !v.is_null()).and_then(int_val).map(PromValue::Int)
}

/// The model label list every per-model metric carries.
pub(super) fn model_labels(model: &str) -> Vec<(String, String)> {
    vec![("model_name".to_string(), model.to_string())]
}

/// `base` with one more label appended.
pub(super) fn with_label(base: &[(String, String)], k: &str, v: &str) -> Vec<(String, String)> {
    let mut out = base.to_vec();
    out.push((k.to_string(), v.to_string()));
    out
}

// ---------------------------------------------------------------------------
// render_prometheus
