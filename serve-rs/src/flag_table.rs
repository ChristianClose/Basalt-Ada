//! Port of `serve/flag_table.py` — the flag table, `data/flags.toml`: every flag and config key of `basalt`,
//! `basalt-bench` and the server, declared once.
//!
//! This is the table's run-time reader: `load` (the TOML parse), `spelling`, `facts`, `risky`, `by_hand`,
//! `takes_value` and `help_blocks`. It feeds the engine's parser rows, the server's argument parser and config
//! checks, and the config file's schema (tools/flags/gen.py writes those from it).
//!
//! DEVIATIONS / NOTES: Python's `load` is `@functools.cache`d over a `Path`; here the parsed table is a
//! `OnceLock` and `load_from` takes the text so tests can feed a fixture. Python's entries are plain dicts; here an
//! entry is a `toml::Value` (its `flag`/`help`/`doc` tables reached through accessors), so `facts` returns
//! `Option<&Toml>` where Python returns `{}` for an entry without a `flag` table — callers treat `None` as the empty
//! table. `help_blocks` returns a typed `HelpBlock` rather than a list of dicts.
//!
//! NO DIRECT PYTHON TEST: the table itself has no `test_flag_table.py` of its own — `flag_table` is
//! exercised through `tools/test_flag_table.py` (which tests `tools/flags/table.py`'s `problems` over the
//! loaded table) and `test_config.py` / `test_config_schema.py` / `test_config_edit.py`. The tests below
//! derive from the Python source's documented behaviour, per the crate's convention for untested modules.

#![allow(dead_code)] // staged module: the config CLI half that consumes it is not ported yet.

use std::collections::BTreeMap;
use std::sync::{LazyLock, OnceLock};
use regex::Regex;
use toml::Value as Toml;

/// The programs, in the table's order, as `flag_table.SECTIONS`.
pub const SECTIONS: [&str; 4] = ["engine", "server", "bench", "launcher"];

/// A flag takes a path or an address, as `flag_table.PATH_OR_ACCESS`.
static PATH_OR_ACCESS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"FILE|PATH|DIR|HOST|ORIGIN|URL|^P$").unwrap());
/// The name says who may use the server or is a diagnostic, as `flag_table.RISKY_NAME`.
static RISKY_NAME: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(^|-)(exe|bin|dir|file|host|port|fd|key|origin|remote|debug|diag|dump|trace|mock|log)(-|$)").unwrap()
});

/// `{section: {key: entry}}` — the parsed table.
pub type Table = BTreeMap<String, BTreeMap<String, Toml>>;

static TABLE: OnceLock<Table> = OnceLock::new();

/// One field of a TOML table, `None` when absent or not a table.
fn field<'a>(value: &'a Toml, key: &str) -> Option<&'a Toml> {
    value.as_table().and_then(|t| t.get(key))
}

/// Whether a TOML value is Python-truthy (used by `problems`' forward check).
pub(crate) fn truthy(value: &Toml) -> bool {
    match value {
        Toml::Boolean(b) => *b,
        Toml::Integer(i) => *i != 0,
        Toml::Float(f) => *f != 0.0,
        Toml::String(s) => !s.is_empty(),
        Toml::Array(a) => !a.is_empty(),
        Toml::Table(t) => !t.is_empty(),
        Toml::Datetime(_) => true,
    }
}

// ===========================================================================
// tools/flags/table.py: what makes `data/flags.toml` a valid table.
// ===========================================================================

/// `table.ENTRY_KEYS`: the cells an entry may hold.
const ENTRY_KEYS: [&str; 5] = ["flag", "help", "help_in", "doc", "doc_in"];
/// `table.DOC_KEYS`: the cells of an entry's docs table.
const DOC_KEYS: [&str; 5] = ["where", "binary", "type", "default", "text"];
/// `table.FORMS`: the value forms a flag may take.
const FORMS: [&str; 3] = ["list", "optional", "two"];
/// `table.SCOPES`: where a server option's key may sit in the config file (sorted, as the messages print them).
const SCOPES: [&str; 4] = ["command-line", "entry", "model-entry", "server"];
/// `table.ACTIONS`: a server flag's action (sorted).
const ACTIONS: [&str; 4] = ["append", "on-off", "optional", "switch"];

/// The value kinds each program's parser converts, as `table.TYPES`; an entry without a value is a switch.
fn types_for(section: &str) -> &'static [&'static str] {
    match section {
        "engine" => &["string", "int", "i64", "f64", "count", "choice", "custom"],
        "bench" => &["string", "int", "choice", "custom"],
        "launcher" => &["string"],
        _ => &[
            "int", "float", "lower", "sampling", "running-count", "kv-pool", "vision", "image-url-host", "budget",
            "answer-room", "cost", "video-tokens",
        ],
    }
}

/// The facts a program's flag table may hold, as `table.FLAG_KEYS`.
fn flag_keys_for(section: &str) -> &'static [&'static str] {
    match section {
        "engine" => &[
            "value", "form", "eq", "parts", "type", "choices", "limit", "min", "min_models", "default", "error", "area",
            "models", "except", "label", "short", "command", "by_hand",
        ],
        "bench" => &["value", "form", "eq", "type", "choices", "default", "error", "forward", "section"],
        "launcher" => &["value", "eq", "type", "path", "forward"],
        _ => &[
            "value", "type", "action", "const", "choices", "max", "default", "default_none", "scope", "path", "hidden",
            "forward", "by_hand",
        ],
    }
}

/// A key as the flag without its dashes: `-t` or lower-case `a-z0-9` words and dashes.
static KEY_SHAPE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:-[a-zA-Z]|[a-z0-9][a-z0-9-]*)$").unwrap());
/// `{name}` inside a help text, as `problems`' help check reads it.
static BRACE_NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\{(\w+)\}").unwrap());
/// `table.built_in_models`' read of cmake/models.cmake. Test-only: it reads the source checkout, which a
/// deployed binary does not have.
#[cfg(test)]
static BUILTIN_MODELS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^set\(BASALT_BUILTIN_MODELS (.*)\)$").unwrap());

/// A TOML value as Python's `repr()` prints it, for the `problems` texts that name a default.
fn toml_repr(value: &Toml) -> String {
    match value {
        Toml::String(s) => crate::qwen4::py_repr(&serde_json::Value::String(s.clone())),
        Toml::Integer(i) => i.to_string(),
        Toml::Boolean(b) => (if *b { "True" } else { "False" }).to_string(),
        Toml::Float(f) => {
            if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 {
                format!("{f:.1}")
            } else {
                format!("{f}")
            }
        }
        other => other.to_string(),
    }
}

/// The models a build can contain, from cmake/models.cmake. `built_in_models` in `table.py`. Test-only (reads
/// the source checkout via the compile-time manifest dir, which only means something where it was built).
#[cfg(test)]
pub fn built_in_models() -> Vec<String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../cmake/models.cmake");
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    match BUILTIN_MODELS.captures(&text) {
        Some(caps) => caps[1].split_whitespace().map(str::to_string).collect(),
        None => Vec::new(),
    }
}

/// What makes `data/flags.toml` a valid table: names every entry that breaks a rule. `problems` in `table.py`.
pub fn problems(table: &Table, models: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for section in table.keys() {
        if !SECTIONS.contains(&section.as_str()) {
            out.push(format!("[{section}]: not a program ({})", SECTIONS.join(", ")));
        }
    }
    for section in SECTIONS {
        let entries = match table.get(section) {
            Some(entries) => entries,
            None => continue,
        };
        for (key, entry) in entries {
            let here = format!("[{section}.{key}]");
            if !KEY_SHAPE.is_match(key) {
                out.push(format!("{here}: the key is the flag without its dashes, in lower case"));
            }
            let entry_table = entry.as_table();
            let mut unknown: Vec<&String> = entry_table
                .map_or_else(Vec::new, |t| t.keys().filter(|k| !ENTRY_KEYS.contains(&k.as_str())).collect());
            unknown.sort();
            for k in unknown {
                out.push(format!("{here}: unknown key {k}"));
            }
            let empty = Toml::Table(Default::default());
            let flag = facts(entry).unwrap_or(&empty);
            let mut unknown_flag: Vec<&String> = flag
                .as_table()
                .map_or_else(Vec::new, |t| {
                    t.keys().filter(|k| !flag_keys_for(section).contains(&k.as_str())).collect()
                })
                .into_iter()
                .collect();
            unknown_flag.sort();
            for k in unknown_flag {
                out.push(format!("{here}: flag.{k} is not a fact of a {section} flag"));
            }
            let kind = flag.get("type").and_then(|t| t.as_str());
            if flag.get("value").is_some() {
                if section != "server" && kind.is_none() {
                    out.push(format!("{here}: a flag with a value needs a type"));
                }
            } else if kind.is_some() && section != "server" {
                // the server's value is its metavar; argparse needs none
                out.push(format!("{here}: a switch has no type"));
            }
            if let Some(kind) = kind {
                let allowed = types_for(section);
                if !allowed.contains(&kind) {
                    let mut sorted = allowed.to_vec();
                    sorted.sort();
                    out.push(format!("{here}: type {kind} is not one of {}", sorted.join(", ")));
                }
            }
            if kind == Some("choice") {
                let choices = flag.get("choices");
                let names_choices = choices
                    .and_then(|c| c.as_array())
                    .map_or(false, |a| !a.is_empty());
                if !names_choices || flag.get("error").is_none() {
                    out.push(format!("{here}: a choice names its choices and the error text of another value"));
                } else if let Some(default) = flag.get("default") {
                    let in_choices = choices
                        .and_then(|c| c.as_array())
                        .map_or(false, |a| a.iter().any(|c| c == default));
                    if !in_choices && default.as_str() != Some("") {
                        out.push(format!("{here}: the default {} is not one of its choices", toml_repr(default)));
                    }
                }
            }
            if kind == Some("count") {
                let limit = flag.get("limit").and_then(|l| l.as_str());
                if limit != Some("i32") && limit != Some("mib") {
                    out.push(format!("{here}: a count names its limit, i32 or mib"));
                }
            }
            if flag.get("form").is_some() {
                let ok = flag
                    .get("form")
                    .and_then(|f| f.as_str())
                    .map_or(false, |f| FORMS.contains(&f));
                if !ok {
                    out.push(format!("{here}: form is {}", FORMS.join(" or ")));
                }
            }
            if flag.get("form").and_then(|f| f.as_str()) == Some("two") {
                let parts = flag.get("parts").and_then(|p| p.as_array());
                if parts.map_or(true, |a| a.len() != 2) {
                    out.push(format!("{here}: a flag of two values names its parts"));
                }
            }
            for list_key in ["models", "except", "min_models"] {
                if let Some(items) = flag.get(list_key).and_then(|m| m.as_array()) {
                    for item in items {
                        let name = item.as_str().unwrap_or("");
                        if !models.iter().any(|m| m == name) {
                            out.push(format!(
                                "{here}: {list_key} names {name}, which cmake/models.cmake does not build"
                            ));
                        }
                    }
                }
            }
            if flag.get("models").is_some() && flag.get("except").is_some() {
                out.push(format!("{here}: models and except do not go together"));
            }
            if let Some(by_hand) = flag.get("by_hand") {
                if !by_hand.is_bool() {
                    out.push(format!("{here}: by_hand is true or false"));
                }
            }
            if (section == "engine" || section == "server") && flag.get("by_hand").is_none() && risky(key, entry) {
                out.push(format!(
                    "{here}: it takes a path or an address, says who may use the server or is a diagnostic: set by_hand, \
true unless the console's Salty may change it"
                ));
            }
            if flag.get("scope").is_some() {
                let ok = flag
                    .get("scope")
                    .and_then(|s| s.as_str())
                    .map_or(false, |s| SCOPES.contains(&s));
                if !ok {
                    out.push(format!("{here}: scope is one of {}", SCOPES.join(", ")));
                }
            }
            if flag.get("action").is_some() {
                let ok = flag
                    .get("action")
                    .and_then(|a| a.as_str())
                    .map_or(false, |a| ACTIONS.contains(&a));
                if !ok {
                    out.push(format!("{here}: action is one of {}", ACTIONS.join(", ")));
                }
            }
            for block in help_blocks(key, entry) {
                for caps in BRACE_NAME.captures_iter(&block.text) {
                    let name = &caps[1];
                    if (name == "default" || name == "min" || name == "max") && flag.get(name).is_none() {
                        out.push(format!("{here}: the help says {{{name}}} and the entry has none"));
                    }
                }
                let word = spelling(key);
                if !block.usage.starts_with(&word) {
                    out.push(format!(
                        "{here}: the usage {} does not start with {word}",
                        crate::qwen4::py_repr(&serde_json::Value::String(block.usage.clone()))
                    ));
                }
            }
            let entry_table = entry.as_table();
            for (ref_key, text) in [("help_in", "help"), ("doc_in", "doc")] {
                if let Some(named) = entry.get(ref_key) {
                    let target_name = named.as_str().unwrap_or("");
                    let target = entries.get(target_name);
                    let has_text = target
                        .map_or(false, |t| t.as_table().map_or(false, |t| t.contains_key(text)));
                    if target.is_none() || !has_text {
                        out.push(format!("{here}: {ref_key} names {target_name}, which has no {text}"));
                    }
                    if entry_table.map_or(false, |t| t.contains_key(text)) {
                        out.push(format!("{here}: {ref_key} and {text} do not go together"));
                    }
                }
            }
            if let Some(doc) = entry.get("doc").and_then(|d| d.as_table()) {
                let mut unknown_doc: Vec<&String> =
                    doc.keys().filter(|k| !DOC_KEYS.contains(&k.as_str())).collect();
                unknown_doc.sort();
                for k in unknown_doc {
                    out.push(format!("{here}: doc.{k} is not a cell of the docs tables"));
                }
            }
        }
    }
    // a name two programs take is handed on to the engine's flag or is another option: the entry says which
    for (section, target) in [("server", "engine"), ("bench", "engine"), ("launcher", "server")] {
        if let Some(entries) = table.get(section) {
            for (key, entry) in entries {
                let forwarded = facts(entry)
                    .and_then(|f| f.get("forward"))
                    .map(truthy)
                    .unwrap_or(false);
                let has_target = table.get(target).map_or(false, |t| t.contains_key(key));
                if forwarded && !has_target {
                    out.push(format!("[{section}.{key}]: forward, and the {target} has no --{key}"));
                }
            }
        }
    }
    out
}

/// The file's contents as `{section: {key: entry}}`. `load_from` in `flag_table.py`'s `load`.
pub fn load_from(text: &str) -> Result<Table, String> {
    let doc: Toml = toml::from_str(text).map_err(|e| e.to_string())?;
    let top = doc.as_table().ok_or_else(|| "the flag table is not a table".to_string())?;
    let mut out: Table = BTreeMap::new();
    for (section, sec_value) in top.iter() {
        let sec_table = sec_value
            .as_table()
            .ok_or_else(|| format!("section {section} is not a table"))?;
        let mut sec: BTreeMap<String, Toml> = BTreeMap::new();
        for (key, entry) in sec_table.iter() {
            sec.insert(key.clone(), entry.clone());
        }
        out.insert(section.clone(), sec);
    }
    Ok(out)
}

/// `data/flags.toml`, embedded at build time so the binary does not need the source checkout at run time.
const FLAGS_TOML: &str = include_str!("../../data/flags.toml");

/// The table, parsed once from the embedded `data/flags.toml`. `load` in `flag_table.py`.
pub fn load() -> &'static Table {
    TABLE.get_or_init(|| {
        load_from(FLAGS_TOML).unwrap_or_else(|e| panic!("cannot read the embedded data/flags.toml: {e}"))
    })
}

/// The flag as typed: `--max-new` for the key `max-new`; a short option's key is the option itself (`-t`).
/// `spelling` in `flag_table.py`.
pub fn spelling(key: &str) -> String {
    if key.starts_with('-') {
        key.to_string()
    } else {
        format!("--{key}")
    }
}

/// An entry's `flag` table; `None` for one without it (a switch every model takes). `facts` in `flag_table.py`
/// (which returns `{}` for such an entry).
pub fn facts(entry: &Toml) -> Option<&Toml> {
    field(entry, "flag")
}

/// One field of an entry's `flag` table.
fn flag_field<'a>(entry: &'a Toml, key: &str) -> Option<&'a Toml> {
    facts(entry).and_then(|f| field(f, key))
}

/// Whether only a person editing the file may change the flag; a risky one the table does not mark is.
/// `by_hand` in `flag_table.py`.
pub fn by_hand(key: &str, entry: &Toml) -> bool {
    match flag_field(entry, "by_hand") {
        Some(v) => truthy(v),
        None => risky(key, entry),
    }
}

/// Whether a flag takes a value at all. `takes_value` in `flag_table.py`.
pub fn takes_value(entry: &Toml) -> bool {
    flag_field(entry, "value").is_some()
}

/// Whether a flag takes a path or an address, or by its name says who may use the server or is a diagnostic.
/// `risky` in `flag_table.py`.
pub fn risky(key: &str, entry: &Toml) -> bool {
    let path_takes = flag_field(entry, "path").map(truthy).unwrap_or(false);
    let value = flag_field(entry, "value").and_then(|v| v.as_str()).unwrap_or("");
    path_takes || PATH_OR_ACCESS.is_match(value) || RISKY_NAME.is_match(key)
}

/// One `--help` block: `{usage, text[, pad]}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HelpBlock {
    pub usage: String,
    pub text: String,
    pub pad: Option<String>,
}

/// The entry's help as blocks: a plain string is one block under `--key VALUE`; a list is the blocks themselves.
/// `help_blocks` in `flag_table.py`.
pub fn help_blocks(key: &str, entry: &Toml) -> Vec<HelpBlock> {
    let help = match field(entry, "help") {
        None => return Vec::new(),
        Some(h) => h,
    };
    if let Some(text) = help.as_str() {
        let value = flag_field(entry, "value").and_then(|v| v.as_str()).unwrap_or("");
        let usage = if value.is_empty() {
            spelling(key)
        } else {
            format!("{} {value}", spelling(key))
        };
        return vec![HelpBlock {
            usage,
            text: text.to_string(),
            pad: None,
        }];
    }
    match help.as_array() {
        None => Vec::new(),
        Some(blocks) => blocks
            .iter()
            .map(|b| HelpBlock {
                usage: field(b, "usage").and_then(|u| u.as_str()).unwrap_or("").to_string(),
                text: field(b, "text").and_then(|u| u.as_str()).unwrap_or("").to_string(),
                pad: field(b, "pad").and_then(|p| p.as_str()).map(str::to_string),
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(toml_text: &str) -> Toml {
        toml::from_str(toml_text).unwrap()
    }

    // spelling
    #[test]
    fn spelling_adds_dashes_but_keeps_a_short_option() {
        assert_eq!(spelling("max-new"), "--max-new");
        assert_eq!(spelling("-t"), "-t");
    }

    // facts / takes_value
    #[test]
    fn facts_is_the_flag_table_and_takes_value_reads_it() {
        let e = entry("flag = {value = \"N\", type = \"int\"}\n");
        assert!(facts(&e).is_some());
        assert!(takes_value(&e));
        // a switch: no flag table at all, no value
        let switch = entry("help = \"a switch\"\n");
        assert!(facts(&switch).is_none());
        assert!(!takes_value(&switch));
    }

    // risky — three ways a flag is risky (source: flag_table.risky)
    #[test]
    fn a_path_flag_is_risky() {
        // `path = true`
        let e = entry("flag = {scope = \"model-entry\", path = true}\n");
        assert!(risky("model", &e));
    }

    #[test]
    fn a_value_that_names_a_path_or_a_bare_p_is_risky() {
        let file = entry("flag = {value = \"FILE\"}\n");
        assert!(risky("tokens-file", &file)); // FILE matches, and so does the "-file" in the name
        let bare_p = entry("flag = {value = \"P\"}\n");
        assert!(risky("expert-profile", &bare_p)); // ^P$
        let host = entry("flag = {value = \"HOST[:PORT]\"}\n");
        assert!(risky("image-url-host", &host));
    }

    #[test]
    fn a_ordinary_flag_is_not_risky() {
        let e = entry("flag = {value = \"N\", type = \"int\"}\n");
        assert!(!risky("max-new", &e));
        assert!(!risky("vision-cache-mib", &entry("flag = {value = \"MIB\"}\n")));
        // "mock-engine" IS risky: its name carries "mock", a diagnostic word
        assert!(RISKY_NAME.is_match("mock-engine"));
        assert!(risky("mock-engine", &entry("help = \"a switch\"\n")));
    }

    // by_hand — the explicit value wins, a risky unmarked flag is by hand
    #[test]
    fn by_hand_honours_an_explicit_value() {
        // model: path = true (risky) but by_hand = false
        let model = entry("flag = {scope = \"model-entry\", path = true, by_hand = false}\n");
        assert!(risky("model", &model));
        assert!(!by_hand("model", &model));
        // mock-engine: by_hand = true
        let mock = entry("flag = {action = \"switch\", by_hand = true}\n");
        assert!(by_hand("mock-engine", &mock));
    }

    #[test]
    fn by_hand_falls_back_to_risky() {
        // no by_hand, but the name is risky ("...-file")
        let e = entry("flag = {value = \"PATH\"}\n");
        assert!(by_hand("tokens-file", &e));
        // no by_hand, not risky
        let plain = entry("flag = {value = \"N\"}\n");
        assert!(!by_hand("max-new", &plain));
    }

    // help_blocks — a string is one block under "--key VALUE"; a list is the blocks
    #[test]
    fn a_string_help_is_one_block_under_the_flag_and_its_value() {
        let e = entry("flag = {value = \"N\"}\nhelp = \"the most slots\"\n");
        let blocks = help_blocks("max-running", &e);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].usage, "--max-running N");
        assert_eq!(blocks[0].text, "the most slots");
        assert_eq!(blocks[0].pad, None);
    }

    #[test]
    fn a_switch_help_is_one_block_under_just_the_flag() {
        let e = entry("help = \"a switch\"\n");
        let blocks = help_blocks("mock-engine", &e);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].usage, "--mock-engine");
    }

    #[test]
    fn a_list_help_is_the_blocks_themselves() {
        let e = entry("help = [\n  {usage = \"--kv FORMAT\", text = \"first\"},\n  {usage = \"--kv N\", text = \"second\"}\n]\n");
        let blocks = help_blocks("kv", &e);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].usage, "--kv FORMAT");
        assert_eq!(blocks[1].text, "second");
    }

    #[test]
    fn no_help_is_no_blocks() {
        let e = entry("flag = {value = \"N\"}\n");
        assert!(help_blocks("max-running", &e).is_empty());
    }

    // load_from + the real table
    #[test]
    fn load_from_reads_sections_and_entries() {
        let text = "[server]\nmock-engine.flag = {action = \"switch\", by_hand = true}\nmock-engine.help = \"run a scripted engine\"\n";
        let table = load_from(text).unwrap();
        let sec = table.get("server").expect("server section");
        let e = sec.get("mock-engine").expect("mock-engine");
        assert!(by_hand("mock-engine", e));
        assert_eq!(help_blocks("mock-engine", e)[0].usage, "--mock-engine");
    }

    #[test]
    fn the_real_table_loads_and_the_server_section_has_the_known_flags() {
        let table = load();
        let server = table.get("server").expect("server section");
        // `model` is a real server flag: path = true, by_hand = false
        let model = server.get("model").expect("model entry");
        assert!(risky("model", model));
        assert!(!by_hand("model", model));
        // model's flag table has no `value`, so takes_value is false even though it takes a path
        assert!(facts(model).is_some());
        assert!(!takes_value(model));
        // the four sections are present
        for section in SECTIONS {
            assert!(table.contains_key(section), "section {section}");
        }
    }

    // tools/flags/table.py: problems + built_in_models — the test authority is
    // tools/test_flag_table.py (FlagTable::test_a_broken_entry_is_named and the validity half of
    // test_the_table_is_valid_and_its_files_are_written).
    #[test]
    fn a_broken_entry_is_named() {
        let models: Vec<String> = ["one", "two"].iter().map(|s| s.to_string()).collect();
        let cases = [
            (
                "a flag with a value needs a type",
                "[engine]\nx.flag = {value = \"N\"}\n",
            ),
            (
                "type str is not one of",
                "[engine]\nx.flag = {value = \"N\", type = \"str\"}\n",
            ),
            ("models names three", "[engine]\nx.flag = {models = [\"three\"]}\n"),
            (
                "a choice names its choices",
                "[engine]\nx.flag = {value = \"M\", type = \"choice\"}\n",
            ),
            (
                "the help says {default}",
                "[engine]\nx.flag = {value = \"N\", type = \"int\"}\nx.help = \"n (default {default})\"\n",
            ),
            ("help_in names y", "[engine]\nx.help_in = \"y\"\n"),
            (
                "forward, and the engine has no --x",
                "[server]\nx.flag = {forward = true}\n",
            ),
            ("not a program", "[cli]\n"),
        ];
        for (why, text) in cases {
            let table = load_from(text).unwrap();
            let found = problems(&table, &models);
            assert!(
                found.iter().any(|line| line.contains(why)),
                "{why:?} not named in {found:?}"
            );
        }
    }

    #[test]
    fn the_real_table_has_no_problems() {
        assert_eq!(problems(load(), &built_in_models()), Vec::<String>::new());
    }
}