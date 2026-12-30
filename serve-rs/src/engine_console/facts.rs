#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The engine facts (console.py's norm_bus / parse_cards / parse_peer_slots /
// parse_l3 / engine_facts / hardware_view).
// ---------------------------------------------------------------------------

/// A PCI address as domain:bus:device.function in plain hex, so NVML's and CUDA's spellings compare
/// equal (console.py's `norm_bus`). Anything that is not `<hex>:<hex>:<hex>.<0-7>` normalises to "".
pub fn norm_bus(bus: &str) -> String {
    // Python: `re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-7])", str(bus or "").strip())`
    let s = bus.trim();
    let mut it = s.split(':');
    let (Some(dom), Some(b), Some(dev)) = (it.next(), it.next(), it.next()) else {
        return String::new();
    };
    if it.next().is_some() {
        return String::new();
    }
    let Some((func, function)) = dev.split_once('.') else {
        return String::new();
    };
    let hex_ok = |x: &str| !x.is_empty() && x.chars().all(|c| c.is_ascii_hexdigit());
    if !hex_ok(dom) || !hex_ok(b) || !hex_ok(func) {
        return String::new();
    }
    // The function is a single digit 0-7 (Python's `([0-7])`).
    let mut fc = function.chars();
    let ok = match (fc.next(), fc.next()) {
        (Some(c), None) => c.is_ascii_digit() && c <= '7',
        _ => false,
    };
    if !ok {
        return String::new();
    }
    let d = i64::from_str_radix(dom, 16).unwrap_or(0);
    let bb = i64::from_str_radix(b, 16).unwrap_or(0);
    let f = i64::from_str_radix(func, 16).unwrap_or(0);
    format!("{}:{}:{}.{}", d, bb, f, function)
}

/// One card's facts (console.py's `parse_cards` entry).
#[derive(Debug, Clone, PartialEq)]
pub struct CardFacts {
    pub expert_slots: i64,
    pub h2d_gbps: Option<f64>,
    /// The expert bytes (`int(f[3]) << 20`).
    pub experts: i64,
    /// The KV bytes (`int(f[4]) << 20`), null when the engine does not say.
    pub kv: Option<i64>,
    /// The peer placement folded onto this card by `engine_facts` (console.py's `peer_slots`).
    pub peer_slots: Option<PeerSlots>,
}

/// The peer tiers' slot state and cumulative promotion-refill skips at the request boundary
/// (console.py's `parse_peer_slots` entry).
#[derive(Debug, Clone, PartialEq)]
pub struct PeerSlots {
    pub allocated: i64,
    pub mapped: i64,
    pub in_flight: i64,
    pub loaned: i64,
    pub unaccounted: i64,
    /// The five skip reasons, in wire order (`no_source_mapping`, `source_in_flight`,
    /// `destination_mapped`, `missing_host_copy`, `destination_in_flight`).
    pub skipped_refills: IndexMap<String, i64>,
}

impl PeerSlots {
    /// The JSON the page's hardware view carries (console.py's `parse_peer_slots` entry shape).
    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("allocated".to_string(), json!(self.allocated));
        m.insert("mapped".to_string(), json!(self.mapped));
        m.insert("in_flight".to_string(), json!(self.in_flight));
        m.insert("loaned".to_string(), json!(self.loaned));
        m.insert("unaccounted".to_string(), json!(self.unaccounted));
        m.insert("skipped_refills".to_string(), json!(self.skipped_refills));
        Value::Object(m)
    }
}

/// The skip reasons, in wire order (console.py's `parse_peer_slots`).
pub(super) const REFILL_REASONS: [&str; 5] = [
    "no_source_mapping",
    "source_in_flight",
    "destination_mapped",
    "missing_host_copy",
    "destination_in_flight",
];

/// INFO `cards=<bus>/<expert slots>/<GB/s or ->/<expert MiB>/<KV MiB or ->>;...` as
/// `{bus: CardFacts}` (console.py's `parse_cards`; experts and kv in bytes; kv null when the engine
/// does not say). A malformed entry is skipped.
pub fn parse_cards(words: &str) -> IndexMap<String, CardFacts> {
    let mut out = IndexMap::new();
    for part in words.split(';') {
        let f: Vec<&str> = part.split('/').collect();
        if f.len() != 5 {
            continue;
        }
        let expert_slots = match parse_py_int(f[1]) {
            Some(v) => v,
            None => continue,
        };
        let h2d_gbps = if f[2] == "-" {
            None
        } else {
            match parse_py_float(f[2]) {
                Some(v) => Some(v),
                None => continue,
            }
        };
        let experts = match parse_py_int(f[3]) {
            Some(v) => v,
            None => continue,
        };
        let kv = if f[4] == "-" {
            None
        } else {
            match parse_py_int(f[4]) {
                Some(v) => Some(v << 20),
                None => continue,
            }
        };
        out.insert(
            norm_bus(f[0]),
            CardFacts {
                expert_slots,
                h2d_gbps,
                experts: experts << 20,
                kv,
                peer_slots: None,
            },
        );
    }
    out
}

/// The peer tiers' slot state and cumulative promotion-refill skips (console.py's
/// `parse_peer_slots`): `<bus>/<allocated>/<mapped>/<in_flight>/<loaned>/<5 skip counts>/<unaccounted>;...`.
/// An entry whose first nine words are not decimal digits, or whose last is not (an optional `-`
/// prefix aside), is skipped.
pub fn parse_peer_slots(words: &str) -> IndexMap<String, PeerSlots> {
    let mut out = IndexMap::new();
    for part in words.split(';') {
        let fields: Vec<&str> = part.split('/').collect();
        if fields.is_empty() {
            continue;
        }
        let bus = fields[0];
        let rest = &fields[1..];
        if bus.is_empty() || rest.len() != 10 {
            continue;
        }
        // Python: `all(v.isdecimal() for v in fields[:-1])` and
        // `fields[-1].removeprefix("-").isdecimal()`.
        if !rest[..9]
            .iter()
            .all(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
        {
            continue;
        }
        let last = rest[9].strip_prefix('-').unwrap_or(rest[9]);
        if last.is_empty() || !last.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let values: Option<Vec<i64>> = rest.iter().map(|v| parse_py_int(v)).collect();
        let Some(values) = values else { continue };
        let mut skipped = IndexMap::new();
        for (name, &v) in REFILL_REASONS.iter().zip(&values[4..9]) {
            skipped.insert(name.to_string(), v);
        }
        out.insert(
            norm_bus(bus),
            PeerSlots {
                allocated: values[0],
                mapped: values[1],
                in_flight: values[2],
                loaned: values[3],
                unaccounted: values[9],
                skipped_refills: skipped,
            },
        );
    }
    out
}

/// INFO `cpu_l3=0-7,16-23;8-15,24-31` as the logical processors of each L3 cache (console.py's
/// `parse_l3`).
pub fn parse_l3(words: &str) -> Vec<Vec<i64>> {
    let mut groups = Vec::new();
    for part in words.split(';') {
        let mut g = Vec::new();
        for r in part.split(',') {
            let (lo, hi) = match r.split_once('-') {
                Some((lo, hi)) => (lo, Some(hi)),
                None => (r, None),
            };
            let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
            if !digits(lo) {
                continue;
            }
            if let Some(h) = hi {
                if !digits(h) {
                    continue;
                }
            }
            let lo_v: i64 = lo.parse().unwrap_or(0);
            let hi_v: i64 = match hi {
                Some(h) if !h.is_empty() => h.parse().unwrap_or(lo_v),
                _ => lo_v,
            };
            g.extend(lo_v..=hi_v);
        }
        if !g.is_empty() {
            groups.push(g);
        }
    }
    groups
}

/// Takes the per-card and CPU words out of the engine's INFO facts; with cards, the engine's expert
/// slots are their sum, the one count every view shows (console.py's `engine_facts`). `info` is
/// mutated exactly as Python's does: `cards`, `peer_slots` and `cpu_l3` are popped, and `expert_slots`
/// is derived from the card table when the engine reported one.
pub fn engine_facts(
    info: &mut Map<String, Value>,
) -> (IndexMap<String, CardFacts>, Vec<Vec<i64>>) {
    let word = |info: &mut Map<String, Value>, key: &str| {
        info.remove(key).map(|v| match v {
            Value::String(s) => s,
            other => other.to_string(),
        })
    };
    let mut cards = parse_cards(&word(info, "cards").unwrap_or_default());
    for (bus, slots) in parse_peer_slots(&word(info, "peer_slots").unwrap_or_default()) {
        if let Some(card) = cards.get_mut(&bus) {
            card.peer_slots = Some(slots);
        }
    }
    let l3 = parse_l3(&word(info, "cpu_l3").unwrap_or_default());
    if !cards.is_empty() {
        let total: i64 = cards.values().map(|c| c.expert_slots).sum();
        info.insert("expert_slots".to_string(), json!(total));
    }
    (cards, l3)
}

/// An int fact from the info block (Python's `int(info.get(name) or 0)`).
pub(crate) fn fact_int(info: &Map<String, Value>, name: &str) -> i64 {
    match info.get(name) {
        None => 0,
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0),
        Some(Value::String(s)) => {
            if s.is_empty() {
                0
            } else {
                parse_py_int(s).unwrap_or(0)
            }
        }
        Some(Value::Bool(b)) => i64::from(*b),
        _ => 0,
    }
}

/// A bool fact from the info block (Python's truthiness check on `info.get(name)`).
#[allow(dead_code)] // staged: the engine console reads boolean facts from the info block with this.
pub(crate) fn fact_bool(info: &Map<String, Value>, name: &str) -> bool {
    match info.get(name) {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Null) => false,
    }
}

/// The sampler's reading with what needs the engine (console.py's `hardware_view`): each card's
/// experts, measured link and VRAM split, the load of each L3 group of processors (a CCD), and used
/// RAM split into the engine's expert tier and the rest. `now` is the telemetry's `now` block (copied,
/// never mutated in place); `static_` the `static` block (its `gpus` map index to bus); `info` the
/// engine's facts (read for `ram_experts_mib`).
pub fn hardware_view(
    now: &Value,
    static_: &Value,
    info: &Map<String, Value>,
    cards: &IndexMap<String, CardFacts>,
    l3: &[Vec<i64>],
) -> Value {
    let mut hw = now.as_object().cloned().unwrap_or_default();
    // The index -> normalised bus map from the static block's gpus.
    let mut bus_map: HashMap<i64, String> = HashMap::new();
    if let Some(gpus) = static_.get("gpus").and_then(|g| g.as_array()) {
        for g in gpus {
            if let (Some(idx), Some(bus)) = (g.get("index").and_then(|v| v.as_i64()), g.get("bus")) {
                bus_map.insert(idx, norm_bus(bus.as_str().unwrap_or("")));
            }
        }
    }
    // Each GPU reading gains the card's figures.
    let mut gpus_out = Vec::new();
    if let Some(gpus) = hw.get("gpus").and_then(|g| g.as_array()).cloned() {
        for g in gpus {
            let mut gpu = g.as_object().cloned().unwrap_or_default();
            let card = g
                .get("index")
                .and_then(|v| v.as_i64())
                .and_then(|idx| bus_map.get(&idx))
                .and_then(|bus| cards.get(bus));
            let used = g.get("mem_used").and_then(|v| v.as_i64());
            let mut parts: Option<Value> = None;
            if let (Some(c), Some(used)) = (card, used) {
                let kv = c.kv.unwrap_or(0);
                let mut pm = Map::new();
                pm.insert("experts".to_string(), json!(c.experts));
                pm.insert("kv".to_string(), match c.kv {
                    None => json!(null),
                    Some(v) => json!(v),
                });
                pm.insert("other".to_string(), json!((used - c.experts - kv).max(0)));
                parts = Some(Value::Object(pm));
            }
            gpu.insert(
                "expert_slots".to_string(),
                match card {
                    Some(c) => json!(c.expert_slots),
                    None => json!(null),
                },
            );
            gpu.insert(
                "h2d_gbps".to_string(),
                match card.and_then(|c| c.h2d_gbps) {
                    Some(v) => json!(v),
                    None => json!(null),
                },
            );
            gpu.insert("vram_parts".to_string(), parts.unwrap_or(json!(null)));
            if let Some(ps) = card.and_then(|c| c.peer_slots.as_ref()) {
                gpu.insert("peer_slots".to_string(), ps.to_json());
            }
            gpus_out.push(Value::Object(gpu));
        }
    }
    hw.insert("gpus".to_string(), json!(gpus_out));
    // The load of each L3 group of processors (a CCD).
    let cores = hw.remove("cpu_cores");
    hw.insert("cpu_ccd".to_string(), json!(null));
    if let Some(cores_arr) = cores.and_then(|c| c.as_array().cloned()) {
        if !cores_arr.is_empty() && l3.len() > 1 {
            let mut ccd = Vec::new();
            for group in l3 {
                let vals: Vec<f64> = group
                    .iter()
                    .filter_map(|&i| {
                        let idx = i as usize;
                        if idx < cores_arr.len() {
                            cores_arr.get(idx).and_then(|v| v.as_f64())
                        } else {
                            None
                        }
                    })
                    .collect();
                if vals.is_empty() {
                    ccd.push(json!(null));
                } else {
                    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                    ccd.push(json!(py_round(mean, 1)));
                }
            }
            hw.insert("cpu_ccd".to_string(), json!(ccd));
        }
    }
    // Used RAM split into the engine's expert tier and the rest.
    let cached = hw.remove("ram_cached");
    let used = hw.get("ram_used").and_then(|v| v.as_i64());
    hw.insert("ram_parts".to_string(), json!(null));
    if let (Some(cached_v), Some(used_v)) = (cached.and_then(|c| c.as_i64()), used) {
        let experts = used_v.min(fact_int(info, "ram_experts_mib") << 20);
        let mut pm = Map::new();
        pm.insert("experts".to_string(), json!(experts));
        pm.insert("page_cache".to_string(), json!(cached_v));
        pm.insert("other".to_string(), json!(used_v - experts));
        hw.insert("ram_parts".to_string(), Value::Object(pm));
    }
    Value::Object(hw)
}

// ---------------------------------------------------------------------------
// Mirror tests: serve/tests/test_console_lines.py (`Lines` + `Hardware`).
// ---------------------------------------------------------------------------
