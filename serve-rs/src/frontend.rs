//! The literal-tag matching + marking machinery and the request converters of `serve/frontend.py` — the
//! text-only layer that swaps literal think/vision/tool tags in message text for private-use marks before
//! rendering and restores them (with their plain-text spans) afterwards, plus the `openai_to_messages` /
//! `anthropic_to_messages` request normalisation. This is frontend.py's `_common_prefix`/`_trie_regex`/
//! `_can_single_pass`/`_chars_regex`/`_tag_matcher`/`_unmark_matcher`/`_mark*`/`_has_tag*`/
//! `_keep_tool_result_wrap`/`mark_think_literals`/`unmark_think_literals` cluster and the request converters
//! (`openai_to_messages`/`anthropic_to_messages` + their shared helpers); the Jinja `ChatTemplate` lands here
//! in a later increment.
//!
//! Python→Rust correspondence:
//! - Python's `dict[str, str]` of tag→mark (insertion-ordered, longest first from `literal_tags`) is a
//!   `Vec<(String, String)>` in that order; the mark lookups carry an extra `HashMap`. The sequential
//!   `str.replace` path relies on the order, so it is kept.
//! - Python's `functools.lru_cache(64)` on the matcher constructors: the default `LITERAL_TAGS` matchers are
//!   `LazyLock`s (the hot path); a custom tag set compiles on demand. The results are identical — only the
//!   compile cost differs. `_matcher_for`'s `tags is LITERAL_TAGS` identity test becomes a content comparison
//!   against the base pairs (same pairs → same matcher either way).
//! - Python's `re` is the `regex` crate; both are leftmost-first alternation, so the trie/alternation patterns
//!   match identically. `re.escape` also escapes `&~#- ` and whitespace (verbose-mode hygiene); `regex_escape`
//!   escapes only the true metacharacters — the match behaviour is the same.
//! - `unmark_think_literals`'s spans are CHARACTER offsets in the restored prompt (Python string indices), which
//!   is what `Tokenizer::encode`'s `plain` argument takes; the regex crate yields byte offsets, so the verbatim
//!   region between matches is counted in characters as it is copied.
//! - `keep_tool_result_wrap`'s `text.index`/`rindex`/slices are byte offsets via `find`/`rfind` — the tags are
//!   ASCII, so every boundary lands on a character boundary.
//! - `mark_think_literals`'s `ValueError`-free `(messages, tools, changed)` triple is returned as-is; the
//!   assistant `own` matcher (tags minus the tool tags) and the `reasoning_content` full-tags path are kept.
#![allow(dead_code)] // TODO(p4-router-service + p5-dialects): the marking machinery has no production consumer
// until the service renders a prompt through a dialect; the tests below pin the contract meanwhile.

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex};

use indexmap::IndexMap;
use regex::{Captures, Regex};
use serde_json::{Map, Value, json};

use crate::dialect::{LITERAL_TAGS, TOOL_LITERAL_TAGS};
use crate::documents::{expand_documents, has_document};
use crate::qwen4::{
    EffortChoice, ThinkingKwargs, ThinkingRequest, budget_effort, effort_kwargs, is_truthy, object_list,
    py_json_dump, thinking_kwargs,
};

/// The tool-result markers a user message may wrap its whole text in (kept as the real tokens).
pub const TOOL_RESULT_OPEN: &str = "<tool_response>";
pub const TOOL_RESULT_CLOSE: &str = "</tool_response>";

// ------------------------------------------------------------------------- escaping

/// Python's `re.escape`, trimmed to the true regex metacharacters (Python also escapes `&~#-` and whitespace for
/// verbose-mode hygiene; escaping those too would change nothing but add backslashes the `regex` crate would have
/// to accept). `-` is literal outside a character class, so it is left alone.
fn regex_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 4);
    for ch in text.chars() {
        if matches!(ch, '\\' | '.' | '^' | '$' | '*' | '+' | '?' | '(' | ')' | '[' | ']' | '{' | '}' | '|') {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// Escape one character for use inside a Rust character class.
fn class_escape(ch: char) -> String {
    if matches!(ch, '\\' | ']' | '-' | '^' | '[') {
        format!("\\{ch}")
    } else {
        ch.to_string()
    }
}

// ------------------------------------------------------------------------- matcher construction

/// Python's `_common_prefix`: the longest prefix every word starts with (shrunk a character at a time).
fn common_prefix(words: &[String]) -> String {
    let Some(first) = words.first() else {
        return String::new(); // Python would IndexError; callers never pass an empty list
    };
    let mut prefix: Vec<char> = first.chars().collect();
    for word in &words[1..] {
        let wchars: Vec<char> = word.chars().collect();
        while !prefix.is_empty() && !wchars.starts_with(&prefix) {
            prefix.pop();
        }
        if prefix.is_empty() {
            break;
        }
    }
    prefix.into_iter().collect()
}

#[derive(Default)]
struct TrieNode {
    children: IndexMap<char, TrieNode>,
    terminal: bool,
}

fn build_trie(words: &[String]) -> TrieNode {
    let mut root = TrieNode::default();
    for word in words {
        let mut cur = &mut root;
        for ch in word.chars() {
            cur = cur.children.entry(ch).or_default();
        }
        cur.terminal = true;
    }
    root
}

/// Python's `_trie_regex.emit`: a prefix-factored alternation matching any non-empty literal in `words`.
fn emit(node: &TrieNode) -> String {
    if node.terminal && node.children.is_empty() {
        return String::new();
    }
    let mut alts: Vec<String> = Vec::new();
    for (ch, sub) in node.children.iter() {
        let mut s = ch.to_string();
        let mut cur = sub;
        // Fold a single-child chain into one literal prefix (Python's `while len(sub) == 1 and "" not in sub`).
        while cur.children.len() == 1 && !cur.terminal {
            let (c2, sub2) = cur.children.iter().next().expect("one child");
            s.push(*c2);
            cur = sub2;
        }
        alts.push(format!("{}{}", regex_escape(&s), emit(cur)));
    }
    if node.terminal {
        format!("(?:{})?", alts.join("|"))
    } else if alts.len() == 1 {
        alts.remove(0)
    } else {
        format!("(?:{})", alts.join("|"))
    }
}

fn trie_regex(words: &[String]) -> Regex {
    let root = build_trie(words);
    let pattern = emit(&root);
    Regex::new(&pattern).unwrap_or_else(|e| panic!("the trie regex compiles: {e}"))
}

/// Python's `_can_single_pass`: true when one regex substitution is guaranteed identical to sequential
/// `str.replace` for `items`. The three checks (empty tag/mark; a mark character inside a tag; a tag that is a
/// substring of another; a tag suffix that is a different tag's prefix) are ported exactly.
fn can_single_pass(items: &[(String, String)]) -> bool {
    if items.iter().any(|(t, _)| t.is_empty()) || items.iter().any(|(_, m)| m.is_empty()) {
        return false;
    }
    let tag_chars: HashSet<char> = items.iter().flat_map(|(t, _)| t.chars()).collect();
    if items.iter().any(|(_, m)| m.chars().any(|ch| tag_chars.contains(&ch))) {
        return false;
    }
    // A tag that is a proper substring of another tag.
    let tag_set: HashSet<&str> = items.iter().map(|(t, _)| t.as_str()).collect();
    let mut lens: Vec<usize> = items.iter().map(|(t, _)| t.chars().count()).collect();
    lens.sort_unstable();
    lens.dedup();
    for (tag, _) in items {
        let tchars: Vec<char> = tag.chars().collect();
        let lt = tchars.len();
        for &l in &lens {
            if l >= lt {
                break;
            }
            for p in 0..=(lt - l) {
                let window: String = tchars[p..p + l].iter().collect();
                if tag_set.contains(window.as_str()) {
                    return false;
                }
            }
        }
    }
    // A non-empty proper suffix of one tag equal to a proper prefix of a different tag.
    let mut prefixes: HashMap<String, isize> = HashMap::new();
    for (idx, (tag, _)) in items.iter().enumerate() {
        let tchars: Vec<char> = tag.chars().collect();
        for k in 1..tchars.len() {
            let p: String = tchars[..k].iter().collect();
            if prefixes.contains_key(&p) {
                prefixes.insert(p, -1); // shared by more than one tag: no single owner
            } else {
                prefixes.insert(p, idx as isize);
            }
        }
    }
    for (idx, (tag, _)) in items.iter().enumerate() {
        let tchars: Vec<char> = tag.chars().collect();
        for k in 1..tchars.len() {
            let suffix: String = tchars[k..].iter().collect();
            if let Some(owner) = prefixes.get(&suffix) {
                if *owner != idx as isize {
                    return false;
                }
            }
        }
    }
    true
}

/// Python's `_chars_regex`: a compact character class with contiguous codepoint ranges.
fn chars_regex(chars: &[char]) -> Regex {
    let mut ords: Vec<u32> = chars.iter().map(|&c| c as u32).collect();
    ords.sort_unstable();
    let mut parts = String::new();
    let mut i = 0;
    let n = ords.len();
    while i < n {
        let lo = ords[i];
        let mut hi = ords[i];
        while i + 1 < n && ords[i + 1] == hi + 1 {
            i += 1;
            hi = ords[i];
        }
        let lo_ch = char::from_u32(lo).expect("a char's ordinal");
        let hi_ch = char::from_u32(hi).expect("a char's ordinal");
        if hi >= lo + 2 {
            parts.push_str(&class_escape(lo_ch));
            parts.push('-');
            parts.push_str(&class_escape(hi_ch));
        } else if hi == lo + 1 {
            parts.push_str(&class_escape(lo_ch));
            parts.push_str(&class_escape(hi_ch));
        } else {
            parts.push_str(&class_escape(lo_ch));
        }
        i += 1;
    }
    Regex::new(&format!("[{}]", parts)).unwrap_or_else(|e| panic!("the char class compiles: {e}"))
}

/// A compiled tag→mark matcher (Python's `_tag_matcher` result plus the map the substitution needs).
#[derive(Clone)]
pub struct TagMatcher {
    pub pat: Option<Regex>,
    pub prefix: String,
    pub single_pass: bool,
    pairs: Vec<(String, String)>,
    map: HashMap<String, String>,
}

impl TagMatcher {
    fn mark_of(&self, matched: &str) -> String {
        self.map
            .get(matched)
            .cloned()
            .unwrap_or_else(|| panic!("the matcher only matches its own tags: {matched}"))
    }
}

fn tag_matcher(tags: &[(String, String)]) -> TagMatcher {
    if tags.is_empty() {
        return TagMatcher { pat: None, prefix: String::new(), single_pass: true, pairs: Vec::new(), map: HashMap::new() };
    }
    let tag_strs: Vec<String> = tags.iter().map(|(t, _)| t.clone()).collect();
    let map: HashMap<String, String> = tags.iter().map(|(t, m)| (t.clone(), m.clone())).collect();
    if tag_strs.iter().any(|t| t.is_empty()) {
        // An empty tag: a plain alternation of the escaped tags, never single-pass.
        let pattern = tag_strs.iter().map(|t| regex_escape(t)).collect::<Vec<_>>().join("|");
        let pat = Regex::new(&pattern).unwrap_or_else(|e| panic!("the tag alternation compiles: {e}"));
        return TagMatcher { pat: Some(pat), prefix: String::new(), single_pass: false, pairs: tags.to_vec(), map };
    }
    let pat = trie_regex(&tag_strs);
    let prefix = common_prefix(&tag_strs);
    let single_pass = can_single_pass(tags);
    TagMatcher { pat: Some(pat), prefix, single_pass, pairs: tags.to_vec(), map }
}

fn base_literal_pairs() -> Vec<(String, String)> {
    LITERAL_TAGS.iter().map(|(t, m)| ((*t).to_string(), m.to_string())).collect()
}

static BASE_LITERAL_PAIRS: LazyLock<Vec<(String, String)>> = LazyLock::new(base_literal_pairs);
static LITERAL_MATCHER: LazyLock<TagMatcher> = LazyLock::new(|| tag_matcher(&BASE_LITERAL_PAIRS));

/// Python's `_matcher_for`: the cached literal matcher for the base tag set, a fresh compile otherwise.
fn matcher_for(tags: &[(String, String)]) -> TagMatcher {
    if tags == &*BASE_LITERAL_PAIRS {
        LITERAL_MATCHER.clone()
    } else {
        tag_matcher(tags)
    }
}

/// A compiled mark→tag matcher (Python's `_unmark_matcher` result).
#[derive(Clone)]
pub struct UnmarkMatcher {
    map: HashMap<String, String>,
    pub pat: Option<Regex>,
    pub all_non_ascii: bool,
}

fn unmark_matcher(tags: &[(String, String)]) -> UnmarkMatcher {
    // Invert to mark→tag; a repeated mark keeps the LAST tag (Python's dict), keys in first-seen order.
    let mut map: HashMap<String, String> = HashMap::new();
    let mut keys: Vec<String> = Vec::new();
    for (tag, mark) in tags {
        if !map.contains_key(mark) {
            keys.push(mark.clone());
        }
        map.insert(mark.clone(), tag.clone());
    }
    if map.is_empty() {
        return UnmarkMatcher { map, pat: None, all_non_ascii: false };
    }
    if keys.iter().all(|k| k.chars().count() == 1) {
        let chars: Vec<char> = keys.iter().map(|k| k.chars().next().expect("one char")).collect();
        let pat = chars_regex(&chars);
        let all_non_ascii = keys.iter().all(|k| (k.chars().next().expect("one char") as u32) > 127);
        UnmarkMatcher { map, pat: Some(pat), all_non_ascii }
    } else {
        let pattern = keys.iter().map(|k| regex_escape(k)).collect::<Vec<_>>().join("|");
        let pat = Regex::new(&pattern).unwrap_or_else(|e| panic!("the mark alternation compiles: {e}"));
        let all_non_ascii = keys.iter().all(|k| !k.is_ascii());
        UnmarkMatcher { map, pat: Some(pat), all_non_ascii }
    }
}

static LITERAL_UNMARK: LazyLock<UnmarkMatcher> =
    LazyLock::new(|| unmark_matcher(&BASE_LITERAL_PAIRS));

fn unmark_matcher_for(tags: &[(String, String)]) -> UnmarkMatcher {
    if tags == &*BASE_LITERAL_PAIRS {
        LITERAL_UNMARK.clone()
    } else {
        unmark_matcher(tags)
    }
}

// ------------------------------------------------------------------------- marking

/// Python's `_mark_with`: swap every literal tag in `text` for its mark.
pub fn mark_with(text: &str, m: &TagMatcher) -> String {
    let pat = match &m.pat {
        Some(p) => p,
        None => return text.to_string(),
    };
    if !m.prefix.is_empty() && !text.contains(m.prefix.as_str()) {
        return text.to_string();
    }
    if m.single_pass {
        return pat
            .replace_all(text, |caps: &Captures| {
                let matched = caps.get(0).expect("a match").as_str();
                m.mark_of(matched)
            })
            .into_owned();
    }
    if !pat.is_match(text) {
        return text.to_string();
    }
    let mut out = text.to_string();
    for (tag, mark) in &m.pairs {
        if out.contains(tag.as_str()) {
            out = out.replace(tag.as_str(), mark.as_str());
        }
    }
    out
}

/// Python's `_mark` (public so the service + tests can mark a bare string).
pub fn mark(text: &str, tags: &[(String, String)]) -> String {
    let m = matcher_for(tags);
    mark_with(text, &m)
}

/// Python's `_is_source`: an image/video item's source never reaches the prompt as text.
fn is_source(item: &Map<String, Value>, key: &str) -> bool {
    key == "source"
        && item
            .get("type")
            .and_then(|t| t.as_str())
            .is_some_and(|t| t == "image" || t == "video")
}

/// Python's `_mark_deep_with`: mark every string inside a JSON value, sparing sources.
fn mark_deep_with(v: &Value, m: &TagMatcher) -> Value {
    match v {
        Value::String(s) => Value::String(mark_with(s, m)),
        Value::Object(obj) => Value::Object(
            obj.iter()
                .map(|(k, x)| {
                    if is_source(obj, k) {
                        (k.clone(), x.clone())
                    } else {
                        (k.clone(), mark_deep_with(x, m))
                    }
                })
                .collect(),
        ),
        Value::Array(arr) => Value::Array(arr.iter().map(|x| mark_deep_with(x, m)).collect()),
        other => other.clone(),
    }
}

pub fn mark_deep(v: &Value, tags: &[(String, String)]) -> Value {
    let m = matcher_for(tags);
    mark_deep_with(v, &m)
}

/// Python's `_has_tag_with`: does any string inside `v` carry a literal tag?
fn has_tag_with(v: &Value, m: &TagMatcher) -> bool {
    let pat = match &m.pat {
        Some(p) => p,
        None => return false,
    };
    match v {
        Value::String(s) => {
            (m.prefix.is_empty() || s.contains(m.prefix.as_str())) && pat.is_match(s)
        }
        Value::Object(obj) => obj
            .iter()
            .any(|(k, x)| !is_source(obj, k) && has_tag_with(x, m)),
        Value::Array(arr) => arr.iter().any(|x| has_tag_with(x, m)),
        _ => false,
    }
}

/// Python's `_has_tag` (public so the service + tests can probe a value).
pub fn has_tag(v: &Value, tags: &[(String, String)]) -> bool {
    let m = matcher_for(tags);
    has_tag_with(v, &m)
}

// ------------------------------------------------------------------------- the tool-result wrap

fn wrapped_tool_result(text: &str) -> bool {
    let body = text.trim();
    body.chars().count() >= TOOL_RESULT_OPEN.chars().count() + TOOL_RESULT_CLOSE.chars().count()
        && body.starts_with(TOOL_RESULT_OPEN)
        && body.ends_with(TOOL_RESULT_CLOSE)
}

/// Python's `wrap` inside `_keep_tool_result_wrap`: mark the text around a kept `<tool_response>`/`</tool_response>`
/// pair, leaving the outer pair as the real markers.
fn wrap_tool_result(text: &str, first: bool, last: bool, m: &TagMatcher) -> String {
    let i: usize = if first {
        text.find(TOOL_RESULT_OPEN).expect("the body starts with the open marker") + TOOL_RESULT_OPEN.len()
    } else {
        0
    };
    let j: usize = if last {
        text.rfind(TOOL_RESULT_CLOSE).expect("the body ends with the close marker")
    } else {
        text.len()
    };
    let mut out = String::new();
    if first {
        out.push_str(&mark_with(&text[..i - TOOL_RESULT_OPEN.len()], m));
        out.push_str(TOOL_RESULT_OPEN);
    }
    out.push_str(&mark_with(&text[i..j], m));
    if last {
        out.push_str(TOOL_RESULT_CLOSE);
        out.push_str(&mark_with(&text[j + TOOL_RESULT_CLOSE.len()..], m));
    }
    out
}

/// Python's `_keep_tool_result_wrap`: a user message whose whole text is `<tool_response>...</tool_response>` keeps
/// that outer pair as the real markers (the template tells such a turn from a question by exactly that pair); only
/// the text inside is marked. `None`: not such a message.
pub fn keep_tool_result_wrap(content: &Value, m: &TagMatcher) -> Option<Value> {
    if let Value::String(text) = content {
        return wrapped_tool_result(text)
            .then(|| Value::String(wrap_tool_result(text, true, true, m)));
    }
    let arr = match content {
        Value::Array(a) => a,
        _ => return None,
    };
    if arr.is_empty() {
        return None;
    }
    for x in arr {
        let obj = match x {
            Value::Object(o) => o,
            _ => return None,
        };
        let text_ok = obj.get("text").is_some_and(|t| t.is_string());
        let image = obj.get("type").and_then(|t| t.as_str()) == Some("image");
        if !text_ok && !image {
            return None;
        }
    }
    let texts: Vec<&str> = arr
        .iter()
        .map(|x| x.as_object().and_then(|o| o.get("text")).and_then(|t| t.as_str()).unwrap_or(""))
        .collect();
    let joined: String = texts.concat();
    if !wrapped_tool_result(&joined) {
        return None;
    }
    if !(texts[0].trim_start().starts_with(TOOL_RESULT_OPEN)
        && texts[texts.len() - 1].trim_end().ends_with(TOOL_RESULT_CLOSE))
    {
        return None; // the pair is split inside a part: mark it all
    }
    if arr.len() == 1 {
        let mut obj = arr[0].as_object().expect("an object").clone();
        obj.insert("text".to_string(), Value::String(wrap_tool_result(texts[0], true, true, m)));
        return Some(Value::Array(vec![Value::Object(obj)]));
    }
    let mut out: Vec<Value> = Vec::new();
    let mut first_obj = arr[0].as_object().expect("an object").clone();
    first_obj.insert("text".to_string(), Value::String(wrap_tool_result(texts[0], true, false, m)));
    out.push(Value::Object(first_obj));
    for x in &arr[1..arr.len() - 1] {
        out.push(mark_deep_with(x, m));
    }
    let mut last_obj = arr[arr.len() - 1].as_object().expect("an object").clone();
    last_obj.insert(
        "text".to_string(),
        Value::String(wrap_tool_result(texts[texts.len() - 1], false, true, m)),
    );
    out.push(Value::Object(last_obj));
    Some(Value::Array(out))
}

// ------------------------------------------------------------------------- the message-level entry points

/// Python's `mark_think_literals`: `(messages, tools, changed)` with the literal tags in their text swapped for the
/// marks. An assistant message opening with a whole `<think>...</think>` block keeps it, and its answer keeps the
/// tool tags of a call a client replays; its thinking keeps every tag as text.
pub fn mark_think_literals(
    messages: &[Value],
    tools: Option<&Value>,
    tags: &[(String, String)],
) -> (Vec<Value>, Option<Value>, bool) {
    let tags_m = matcher_for(tags);
    let unchanged = messages.is_empty()
        && tools.is_none_or(|t| !has_tag_with(t, &tags_m))
        && !has_tag_with(&Value::Array(messages.to_vec()), &tags_m);
    // The early-out: no matcher, or no tag anywhere in the messages or tools.
    if tags_m.pat.is_none()
        || (!has_tag_with(&Value::Array(messages.to_vec()), &tags_m)
            && !tools.is_some_and(|t| has_tag_with(t, &tags_m)))
    {
        return (messages.to_vec(), tools.cloned(), false);
    }
    let _ = unchanged;
    // What an assistant message keeps as written: the literal tags minus the tool tags.
    let own: Vec<(String, String)> = tags
        .iter()
        .filter(|(t, _)| !TOOL_LITERAL_TAGS.iter().any(|(tt, _)| tt == t))
        .cloned()
        .collect();
    let own_m = matcher_for(&own);
    let mut out: Vec<Value> = Vec::new();
    for msg in messages {
        let mut m: Map<String, Value> = match msg {
            Value::Object(o) => o.clone(),
            _ => continue,
        };
        let content = m.get("content").cloned();
        let assistant = m.get("role").and_then(|r| r.as_str()) == Some("assistant");
        let mine: &TagMatcher = if assistant { &own_m } else { &tags_m };
        let keys: Vec<String> = m.keys().cloned().collect();
        for k in keys {
            if k == "role" {
                continue;
            }
            if let Some(v) = m.get(&k) {
                let marked = if assistant && k == "reasoning_content" {
                    mark_deep_with(v, &tags_m) // its thinking is private text: every tag is markup
                } else {
                    mark_deep_with(v, mine)
                };
                m.insert(k, marked);
            }
        }
        if m.get("role").and_then(|r| r.as_str()) == Some("user") {
            if let Some(c) = &content {
                if let Some(kept) = keep_tool_result_wrap(c, &tags_m) {
                    m.insert("content".to_string(), kept);
                }
            }
        }
        if assistant {
            if let Some(Value::String(cs)) = &content {
                if cs.trim_start().starts_with("<think>") && cs.contains("</think>") {
                    let think = "<think>";
                    let ithink = "</think>";
                    let i = cs.find(think).expect("starts with it") + think.len();
                    let j = cs.find(ithink).expect("it is contained");
                    let inner = if j >= i { mark_with(&cs[i..j], mine) } else { String::new() };
                    let tail = mark_with(&cs[j + ithink.len()..], mine);
                    m.insert(
                        "content".to_string(),
                        Value::String(format!("{}{}{}{}", &cs[..i], inner, ithink, tail)),
                    );
                }
            }
        }
        out.push(Value::Object(m));
    }
    let marked_tools = tools.map(|t| mark_deep_with(t, &tags_m));
    (out, marked_tools, true)
}

/// Python's `unmark_think_literals`: the prompt with marks restored to tag text, and those tags' (start, end)
/// CHARACTER spans to encode as plain text.
pub fn unmark_think_literals(prompt: &str, tags: &[(String, String)]) -> (String, Vec<(usize, usize)>) {
    let um = unmark_matcher_for(tags);
    let pat = match &um.pat {
        Some(p) => p,
        None => return (prompt.to_string(), Vec::new()),
    };
    if um.all_non_ascii && prompt.is_ascii() {
        return (prompt.to_string(), Vec::new());
    }
    let mut out = String::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0usize; // byte offset in the prompt
    let mut n = 0usize; // character offset in the result
    for caps in pat.captures_iter(prompt) {
        let m = caps.get(0).expect("a match");
        let start = m.start();
        let verbatim = &prompt[pos..start];
        out.push_str(verbatim);
        n += verbatim.chars().count();
        let mark = m.as_str();
        let tag = um
            .map
            .get(mark)
            .cloned()
            .unwrap_or_else(|| panic!("the mark regex only matches its own marks: {mark}"));
        out.push_str(&tag);
        let tag_len = tag.chars().count();
        spans.push((n, n + tag_len));
        n += tag_len;
        pos = m.end();
    }
    if spans.is_empty() {
        return (prompt.to_string(), Vec::new());
    }
    out.push_str(&prompt[pos..]);
    (out, spans)
}

// =========================================================================== request converters
//
// The `serve/frontend.py` request side: `openai_to_messages` / `anthropic_to_messages` normalise an API
// request into the chat template's message form, plus the shared content/tool helpers they build on.
//
// Python→Rust correspondence:
// - Python's `TextParts` (a `str` subclass joining several text parts, keeping `.parts` for an encoder that
//   tokenizes each part on its own) is a plain `Value::String` here: the joined text is what every template
//   reads, and the Qwen4 encoder re-derives the parts from the original request through its own typed path, so
//   the `.parts` distinction is not carried at this layer. `place_late_system`'s `isinstance(content, str)`
//   test becomes `content.is_str()`, which covers both forms exactly as Python's does.
// - The kwargs chain of `openai_to_messages` is `qwen4::thinking_kwargs` (already ported and tested there);
//   the typed `ThinkingKwargs` is rendered back to a JSON object by `thinking_kwargs_to_value`. The Anthropic
//   chain is a different precedence (thinking/output_config/budget_tokens) and is assembled directly here.
// - Python's module-level `_TOOL_ORDERS` (an LRU `OrderedDict` of seen tool-name orders, guarded by a lock) is
//   a `Mutex<Vec<Vec<String>>>` global; the oldest-first eviction and the "closest remembered order sharing at
//   least half the names" search are kept.
// - Python's `ToolsWithDeferred` (a `list` of eager + deferred tools carrying a `result` method) is split into
//   `AnthropicTools { list, deferred }`: the list the template/grammar/parser sees, plus the deferred-tool
//   resolver (`DeferredTools`) when any tool is deferred. `result` is a method on `DeferredTools`.
// - Python's `int(tokens)` coercion in `budget_effort` is `int_value`; a value it cannot coerce is skipped
//   (Python's `budget_effort` returns `{}`), so the kwargs simply gain nothing.

/// Client spellings of an image content part.
pub const IMAGE_PARTS: &[&str] = &["image_url", "input_image", "image"];
/// Client spellings of a video content part.
pub const VIDEO_PARTS: &[&str] = &["video_url", "input_video", "video"];
/// A video part's own sampling keys, as vLLM takes them.
pub const VIDEO_OPTIONS: &[&str] = &["fps", "max_frames"];
/// The start of Claude Code's per-request billing header.
pub const BILLING_HEADER: &str = "x-anthropic-billing-header:";
/// All definitions expanded from tool references in one request.
pub const MAX_TOOL_REFERENCE_BYTES: i64 = 64 << 20;
/// The remembered tool orders kept, least recently used first.
const TOOL_ORDERS_MAX: usize = 64;

/// The order of tool names seen, least recently used first (Python's `_TOOL_ORDERS`).
static TOOL_ORDERS: LazyLock<Mutex<Vec<Vec<String>>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// Forget the remembered tool orders (Python's `frontend._TOOL_ORDERS.clear()`).
pub(crate) fn clear_tool_orders() {
    if let Ok(mut orders) = TOOL_ORDERS.lock() {
        orders.clear();
    }
}

/// Python's `type(value).__name__`, for the tool-schema error texts that name a value's type.
fn py_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's `int(value)`: a bool is 0/1, a whole number is itself, a float truncates toward zero, a numeric
/// string is parsed, and anything else is `None` (Python's `TypeError`/`ValueError`).
fn int_value(value: &Value) -> Option<i64> {
    match value {
        Value::Bool(b) => Some(*b as i64),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i)
            } else if let Some(u) = n.as_u64() {
                Some(u as i64)
            } else {
                n.as_f64().map(|f| f.trunc() as i64)
            }
        }
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// A tool's name, the key `stable_tool_order` orders by.
fn tool_name(t: &Value) -> String {
    t.get("name").and_then(Value::as_str).unwrap_or("").to_string()
}

// ------------------------------------------------------------------------- content helpers

/// Python's `_text_of`: the text of a message or tool result's content, joined into one string.
fn text_of(content: &Value) -> Result<Value, String> {
    if content.is_null() {
        return Ok(Value::String(String::new()));
    }
    if let Some(s) = content.as_str() {
        return Ok(Value::String(s.to_string()));
    }
    let parts: Vec<&Value> = if content.as_object().is_some() {
        vec![content]
    } else if let Some(arr) = content.as_array() {
        arr.iter().collect()
    } else {
        return Err("content must be a string, list, or object".to_string());
    };
    let mut out: Vec<String> = Vec::new();
    for part in parts {
        if !part.is_object() {
            continue;
        }
        let type_is_text = match part.get("type") {
            None | Some(Value::Null) => true,
            Some(v) => matches!(v.as_str(), Some("text") | Some("input_text")),
        };
        if type_is_text {
            let text = match part.get("text") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => s.clone(),
                Some(_) => return Err("content text must be a string".to_string()),
            };
            out.push(text);
        }
    }
    Ok(Value::String(out.join("")))
}

/// Python's `_has_image`: whether a content list holds an image or video part.
fn has_image(content: &Value) -> bool {
    content.as_array().is_some_and(|parts| {
        parts.iter().any(|p| {
            p.is_object()
                && p.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|k| IMAGE_PARTS.contains(&k) || VIDEO_PARTS.contains(&k))
        })
    })
}

/// Python's `_image_source`: an image part's source as a data: URL, http(s) URL or local path.
fn image_source(part: &Value) -> String {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    if kind == "image" {
        let empty = Value::Object(Map::new());
        let src = part.get("source").filter(|s| s.is_object()).unwrap_or(&empty);
        if src.get("type").and_then(Value::as_str) == Some("base64") {
            let media = src.get("media_type").and_then(Value::as_str).unwrap_or("image/png");
            let data = src.get("data").and_then(Value::as_str).unwrap_or("");
            return format!("data:{media};base64,{data}");
        }
        let url = src.get("url").and_then(Value::as_str).filter(|u| !u.is_empty());
        let path = src.get("path").and_then(Value::as_str).filter(|p| !p.is_empty());
        return url.or(path).unwrap_or("").to_string();
    }
    let mut url = part.get("image_url");
    if let Some(u) = url {
        if u.is_object() {
            url = u.get("url");
        }
    }
    url.and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("").to_string()
}

/// Python's `_video_source`: a video part's source as a data: URL, http(s) URL or local path.
fn video_source(part: &Value) -> String {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    let source = part.get("source");
    if kind == "video" && source.is_some_and(|s| !s.is_null()) {
        let src = source.unwrap();
        if let Some(s) = src.as_str() {
            return s.to_string();
        }
        let empty = Value::Object(Map::new());
        let src = if src.is_object() { src } else { &empty };
        if src.get("type").and_then(Value::as_str) == Some("base64") {
            let media = src.get("media_type").and_then(Value::as_str).unwrap_or("video/mp4");
            let data = src.get("data").and_then(Value::as_str).unwrap_or("");
            return format!("data:{media};base64,{data}");
        }
        let url = src.get("url").and_then(Value::as_str).filter(|u| !u.is_empty());
        let path = src.get("path").and_then(Value::as_str).filter(|p| !p.is_empty());
        return url.or(path).unwrap_or("").to_string();
    }
    let mut url = part.get("video_url").filter(|v| !v.is_null());
    if url.is_none() {
        if let Some(iv) = part.get("input_video").filter(|v| v.is_object()) {
            if let Some(data) = iv.get("data").filter(|d| is_truthy(d)) {
                let format = iv.get("format").and_then(Value::as_str).filter(|f| !f.is_empty()).unwrap_or("mp4");
                let data_str = data.as_str().unwrap_or("");
                return format!("data:video/{format};base64,{data_str}");
            }
            url = iv.get("url").filter(|v| !v.is_null());
        }
    }
    if let Some(u) = url {
        if u.is_object() {
            url = u.get("url").filter(|v| !v.is_null());
        }
    }
    url.and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("").to_string()
}

/// Python's `_video_item`: the template's video item — its source and the sampling the part asks for.
fn video_item(part: &Value) -> Value {
    let mut item = json!({"type": "video", "source": video_source(part)});
    let mut holders: Vec<&Value> = vec![part];
    for key in ["video_url", "input_video"] {
        if let Some(v) = part.get(key).filter(|v| v.is_object()) {
            holders.push(v);
        }
    }
    if let Some(obj) = item.as_object_mut() {
        for key in VIDEO_OPTIONS {
            for holder in &holders {
                if let Some(v) = holder.get(key).filter(|v| !v.is_null()) {
                    obj.insert((*key).to_string(), v.clone());
                    break;
                }
            }
        }
    }
    item
}

/// Python's `_parts_of`: the one form of message and tool result content in every API — a string without images
/// or videos, else its list of text, image and video items. Documents become their text and page images first.
fn parts_of(content: &Value) -> Result<Value, String> {
    let mut content = content.clone();
    if content.is_object() {
        content = Value::Array(vec![content]);
    } else if !content.is_null() && !content.is_string() && !content.is_array() {
        return Err("content must be a string, list, or object".to_string());
    }
    if has_document(&content) {
        let parts = content.as_array().cloned().unwrap_or_default();
        content = Value::Array(expand_documents(&parts)?);
    }
    if !has_image(&content) {
        return text_of(&content);
    }
    let mut items: Vec<Value> = Vec::new();
    let parts = content.as_array().cloned().unwrap_or_default();
    for part in parts {
        if !part.is_object() {
            continue;
        }
        let kind = part.get("type");
        let kind_str = kind.and_then(Value::as_str).unwrap_or("");
        if IMAGE_PARTS.contains(&kind_str) {
            items.push(json!({"type": "image", "source": image_source(&part)}));
        } else if VIDEO_PARTS.contains(&kind_str) {
            items.push(video_item(&part));
        } else {
            let type_is_text = match kind {
                None | Some(Value::Null) => true,
                Some(v) => matches!(v.as_str(), Some("text") | Some("input_text")),
            };
            if type_is_text && part.get("text").is_some() {
                let text = match part.get("text") {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(s)) => s.clone(),
                    Some(_) => return Err("content text must be a string".to_string()),
                };
                items.push(json!({"type": "text", "text": text}));
            }
        }
    }
    Ok(Value::Array(items))
}

/// Python's `images_of`: the image sources of the conversation in prompt order.
pub fn images_of(messages: &[Value]) -> Vec<String> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(content) = m.get("content").filter(|c| c.is_array()) {
            for item in content.as_array().unwrap() {
                if item.get("type").and_then(Value::as_str) == Some("image") {
                    if let Some(source) = item.get("source").and_then(Value::as_str) {
                        out.push(source.to_string());
                    }
                }
            }
        }
    }
    out
}

/// Python's `media_of`: the image and video items of the conversation in prompt order, each with the role of its message.
pub fn media_of(messages: &[Value]) -> Vec<Value> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(content) = m.get("content").filter(|c| c.is_array()) {
            let role = m.get("role").cloned().unwrap_or(Value::Null);
            for item in content.as_array().unwrap() {
                if matches!(item.get("type").and_then(Value::as_str), Some("image") | Some("video")) {
                    let mut d = item.as_object().cloned().unwrap_or_default();
                    d.insert("role".to_string(), role.clone());
                    out.push(Value::Object(d));
                }
            }
        }
    }
    out
}

// ------------------------------------------------------------------------- tool lists

/// Python's `_tool_list`: a request's tools as named objects, in the OpenAI shape (`wrapper` "function") or
/// Anthropic's (None); anything else is an error, no value is no tools.
fn tool_list(value: Option<&Value>, wrapper: Option<&str>) -> Result<Vec<Value>, String> {
    let value = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(v) => v,
    };
    if !is_truthy(value) {
        return Ok(Vec::new());
    }
    let shape = match wrapper {
        Some(_) => "{\"type\": \"function\", \"function\": {\"name\": ..., \"parameters\": {...}}}",
        None => "{\"name\": ..., \"input_schema\": {...}}",
    };
    let mut tools = match object_list(Some(value), "tools") {
        Ok(tools) => tools,
        Err(_) => return Err(format!("tools must be a list of tool objects, each {shape}")),
    };
    let key = if wrapper.is_some() { "parameters" } else { "input_schema" };
    for i in 0..tools.len() {
        let t = tools[i].clone();
        // Python: `fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t`; `fn_is_t` records
        // whether `fn` is `t` itself (so the MCP normalisation can rebuild the right object).
        let (fn_val, fn_is_t): (Value, bool) = match wrapper {
            Some(w) if t.get("type").and_then(Value::as_str) == Some(w) => match t.get(w) {
                Some(sub) => (sub.clone(), false),
                None => (t.clone(), true),
            },
            _ => (t.clone(), true),
        };
        let name_ok = matches!(fn_val.get("name"), Some(Value::String(s)) if !s.is_empty());
        if !fn_val.is_object() || !name_ok {
            return Err(format!("tools[{i}] has no name: each tool must be {shape}"));
        }
        let mut fn_val = fn_val;
        // MCP tools/list entries can arrive as "inputSchema"; normalise to the native key before validation.
        if fn_val.get("inputSchema").is_some() && fn_val.get(key).is_none() {
            let mut normalized = fn_val.clone();
            let schema = normalized.as_object_mut().and_then(|obj| obj.remove("inputSchema"));
            if let Some(schema) = schema {
                if let Some(obj) = normalized.as_object_mut() {
                    obj.insert(key.to_string(), schema);
                }
            }
            tools[i] = match wrapper {
                Some(w) if !fn_is_t => {
                    let mut rebuilt = t.clone();
                    if let Some(obj) = rebuilt.as_object_mut() {
                        obj.insert(w.to_string(), normalized.clone());
                    }
                    rebuilt
                }
                _ => normalized.clone(),
            };
            fn_val = normalized;
        }
        let schema = fn_val.get(key).filter(|s| !s.is_null());
        if let Some(schema) = schema {
            if !schema.is_object() {
                let name = fn_val.get("name").and_then(Value::as_str).unwrap_or("");
                return Err(format!(
                    "tools[{i}] ({name}): \"{key}\" must be an object (the JSON schema of its parameters), not {}",
                    py_type_name(schema)
                ));
            }
            if let Some(props) = schema.get("properties").filter(|p| !p.is_null()) {
                if !props.is_object() {
                    let name = fn_val.get("name").and_then(Value::as_str).unwrap_or("");
                    return Err(format!(
                        "tools[{i}] ({name}): \"{key}.properties\" must be an object, not {}",
                        py_type_name(props)
                    ));
                }
            }
        }
    }
    Ok(tools)
}

/// Python's `stable_tool_order`: put `tools` in the order their names were first seen, so a client that lists the
/// same tools in another order keeps the prompt prefix. The closest remembered order sharing at least half the
/// names decides; a tool set with no such relative, a single tool, or duplicate names is left as sent.
pub(crate) fn stable_tool_order(tools: Vec<Value>, name_of: impl Fn(&Value) -> String) -> Vec<Value> {
    if tools.len() < 2 {
        return tools;
    }
    let names: Vec<String> = tools.iter().map(&name_of).collect();
    let have: HashSet<String> = names.iter().cloned().collect();
    if have.len() != names.len() {
        return tools;
    }
    let result: Vec<String> = {
        let mut orders = TOOL_ORDERS.lock().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<Vec<String>> = None;
        let mut shared = 0usize;
        for order in orders.iter().rev() {
            let n = order.iter().filter(|name| have.contains(*name)).count();
            if n > shared {
                best = Some(order.clone());
                shared = n;
            }
        }
        let result = match best {
            Some(best) if shared * 2 >= names.len() => {
                let known: HashSet<String> = best.iter().cloned().collect();
                let mut r: Vec<String> = best.iter().filter(|n| have.contains(*n)).cloned().collect();
                r.extend(names.iter().filter(|n| !known.contains(*n)).cloned());
                r
            }
            _ => names.clone(),
        };
        orders.retain(|o| *o != result);
        orders.push(result.clone());
        while orders.len() > TOOL_ORDERS_MAX {
            orders.remove(0);
        }
        result
    };
    if result == names {
        return tools;
    }
    let pos: HashMap<String, usize> = result.iter().enumerate().map(|(k, n)| (n.clone(), k)).collect();
    let mut indexed: Vec<(usize, Value)> = tools
        .into_iter()
        .map(|t| (pos.get(&name_of(&t)).copied().unwrap_or(usize::MAX), t))
        .collect();
    indexed.sort_by_key(|(k, _)| *k);
    indexed.into_iter().map(|(_, t)| t).collect()
}

// ------------------------------------------------------------------------- message helpers

/// Python's `_order_chat_tool_results`: restore a complete, unambiguous run of tool results to its assistant's
/// call order, then drop the private `_call_id` keys.
fn order_chat_tool_results(messages: &mut Vec<Value>) {
    let len = messages.len();
    let mut i = 0usize;
    while i < len {
        if messages[i].get("role").and_then(Value::as_str) != Some("tool") {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < len && messages[j].get("role").and_then(Value::as_str) == Some("tool") {
            j += 1;
        }
        let prev_calls: Vec<Value> = if i > 0 {
            let prev = &messages[i - 1];
            if prev.get("role").and_then(Value::as_str) == Some("assistant") {
                prev.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let calls: Vec<Value> = prev_calls
            .iter()
            .map(|c| c.get("_call_id").cloned().unwrap_or(Value::Null))
            .collect();
        let results: Vec<Value> = messages[i..j]
            .iter()
            .map(|m| m.get("_call_id").cloned().unwrap_or(Value::Null))
            .collect();
        let all_str = calls
            .iter()
            .chain(results.iter())
            .all(|cid| cid.as_str().is_some_and(|s| !s.is_empty()));
        if calls.len() == results.len() && all_str {
            let call_set: HashSet<&Value> = calls.iter().collect();
            let result_set: HashSet<&Value> = results.iter().collect();
            if call_set.len() == calls.len() && result_set.len() == results.len() && call_set == result_set {
                let mut rank: HashMap<String, usize> = HashMap::new();
                for (n, cid) in calls.iter().enumerate() {
                    if let Some(s) = cid.as_str() {
                        rank.insert(s.to_string(), n);
                    }
                }
                let mut run: Vec<Value> = messages[i..j].to_vec();
                run.sort_by(|a, b| {
                    let ra = a
                        .get("_call_id")
                        .and_then(Value::as_str)
                        .and_then(|s| rank.get(s))
                        .copied()
                        .unwrap_or(usize::MAX);
                    let rb = b
                        .get("_call_id")
                        .and_then(Value::as_str)
                        .and_then(|s| rank.get(s))
                        .copied()
                        .unwrap_or(usize::MAX);
                    ra.cmp(&rb)
                });
                for (slot, item) in messages[i..j].iter_mut().zip(run.into_iter()) {
                    *slot = item;
                }
            }
        }
        i = j;
    }
    for message in messages.iter_mut() {
        if let Some(obj) = message.as_object_mut() {
            obj.remove("_call_id");
            if let Some(calls) = obj.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls.iter_mut() {
                    if let Some(call_obj) = call.as_object_mut() {
                        call_obj.remove("_call_id");
                    }
                }
            }
        }
    }
}

/// Python's `_checked_tool_call`: validate a tool call's function name and normalize non-dict arguments for the
/// Jinja templates.
fn checked_tool_call(call: &Value, label: &str) -> Result<Value, String> {
    let fn_obj = match call.get("function") {
        Some(f) if f.is_object() => f,
        _ => return Err(format!("{label} must have a string name")),
    };
    let name = match fn_obj.get("name") {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        _ => return Err(format!("{label} must have a string name")),
    };
    let args = match fn_obj.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(args) if args.is_object() => args.clone(),
        Some(args) => json!({"arguments": args}),
    };
    let mut out = call.as_object().cloned().unwrap_or_default();
    out.insert("function".to_string(), json!({"name": name, "arguments": args}));
    Ok(Value::Object(out))
}

/// Python's `place_late_system`: system messages after the first keep their role where the template takes a
/// system turn anywhere (`keep`); else they become user messages in place.
pub(crate) fn place_late_system(messages: Vec<Value>, keep: bool) -> Vec<Value> {
    messages
        .into_iter()
        .enumerate()
        .map(|(i, mut m)| {
            let is_system = m.get("role").and_then(Value::as_str) == Some("system");
            let content_is_str = m.get("content").is_some_and(|c| c.is_string());
            if is_system && i > 0 && !(keep && content_is_str) {
                if let Some(obj) = m.as_object_mut() {
                    obj.insert("role".to_string(), Value::String("user".to_string()));
                }
            }
            m
        })
        .collect()
}

// ------------------------------------------------------------------------- billing stamp

/// Python's `pin_billing_stamp`: pin Claude Code's per-request billing stamp so the system prompt is the same on
/// every turn. Only a header at the very start of the system text is touched, inside its first 160 characters.
fn pin_billing_stamp(system: &str) -> String {
    if !system.starts_with(BILLING_HEADER) {
        return system.to_string();
    }
    let mut chars: Vec<char> = system.chars().collect();
    let header_len = BILLING_HEADER.chars().count();
    if let Some(cch) = find_subseq(&chars, "cch=", header_len).filter(|&c| c <= 160) {
        let v = cch + 4;
        if let Some(end) = find_subseq(&chars, ";", v) {
            if end > v && end - v <= 16 {
                for slot in chars.iter_mut().take(end).skip(v) {
                    *slot = 'f';
                }
            }
        }
    }
    if let Some(cv) = find_subseq(&chars, "cc_version=", 0).filter(|&c| c <= 160) {
        let v = cv + "cc_version=".chars().count();
        if let Some(end) = find_subseq(&chars, ";", cv) {
            if v < end && end - v <= 64 {
                let seg: String = chars[v..end].iter().collect();
                let parts: Vec<&str> = seg.split('.').collect();
                if parts.len() > 3 {
                    let head = parts[..3].join(".");
                    let tail = v + head.chars().count() + 1;
                    for slot in chars.iter_mut().take(end).skip(tail) {
                        *slot = 'f';
                    }
                }
            }
        }
    }
    chars.into_iter().collect()
}

/// The first index at or after `from` where `needle` occurs in `chars`, Python's `str.find`.
fn find_subseq(chars: &[char], needle: &str, from: usize) -> Option<usize> {
    let needle: Vec<char> = needle.chars().collect();
    if needle.is_empty() || from > chars.len() {
        return None;
    }
    (from..chars.len() + 1).find(|&i| {
        i + needle.len() <= chars.len() && chars[i..i + needle.len()] == needle[..]
    })
}

// ------------------------------------------------------------------------- kwargs shaping

/// Apply one `EffortChoice` to a kwargs map: off sets `enable_thinking: false`, a level sets `reasoning_effort`.
fn apply_choice_to_map(choice: EffortChoice, map: &mut Map<String, Value>) {
    match choice {
        EffortChoice::None => {}
        EffortChoice::Off => {
            map.insert("enable_thinking".to_string(), Value::Bool(false));
        }
        EffortChoice::Tier(tier) => {
            map.insert("reasoning_effort".to_string(), Value::String(tier.to_string()));
        }
        EffortChoice::Number(number) => {
            map.insert("reasoning_effort".to_string(), json!(number));
        }
    }
}

/// Render the typed `ThinkingKwargs` `qwen4::thinking_kwargs` resolved to the JSON object the template takes.
fn thinking_kwargs_to_value(kwargs: &ThinkingKwargs) -> Value {
    let mut map = Map::new();
    if kwargs.enable_thinking == Some(false) {
        map.insert("enable_thinking".to_string(), Value::Bool(false));
    }
    if let Some(level) = &kwargs.reasoning_effort {
        map.insert("reasoning_effort".to_string(), level.clone());
    }
    if let Some(keep) = kwargs.preserve_reasoning {
        map.insert("preserve_reasoning".to_string(), Value::Bool(keep));
    }
    Value::Object(map)
}

// ------------------------------------------------------------------------- deferred tools

/// Whether a content part is a tool reference.
fn is_tool_reference(part: &Value) -> bool {
    part.is_object() && part.get("type").and_then(Value::as_str) == Some("tool_reference")
}

/// Python's `ToolsWithDeferred`'s deferred half: the deferred tools by name and the shared expansion budget. Its
/// `result` replaces adjacent tool references with the definitions the search found, in result order.
pub struct DeferredTools {
    by_name: HashMap<String, Value>,
    remaining: i64,
}

impl DeferredTools {
    fn new(deferred: &[Value]) -> Self {
        Self::with_budget(deferred, MAX_TOOL_REFERENCE_BYTES)
    }

    /// A resolver with a non-default expansion budget — the Rust counterpart of a test patching
    /// `MAX_TOOL_REFERENCE_BYTES` (Python's `serve.frontend.MAX_TOOL_REFERENCE_BYTES`).
    fn with_budget(deferred: &[Value], budget: i64) -> Self {
        let mut by_name = HashMap::new();
        for t in deferred {
            if let Some(name) = t.get("name").and_then(Value::as_str) {
                by_name.insert(name.to_string(), t.clone());
            }
        }
        DeferredTools {
            by_name,
            remaining: budget,
        }
    }

    /// Python's `ToolsWithDeferred.result`: replace adjacent tool references with the definitions the search
    /// found, in result order, bounded by the shared expansion budget.
    pub fn result(&mut self, content: &Value) -> Result<Value, String> {
        let mut content = content.clone();
        if content.is_object() {
            content = Value::Array(vec![content]);
        }
        if !content.is_array() {
            return parts_of(&content);
        }
        let parts = content.as_array().unwrap().clone();
        let mut out: Vec<Value> = Vec::new();
        let mut i = 0usize;
        while i < parts.len() {
            let is_ref = is_tool_reference(&parts[i]);
            let mut j = i + 1;
            while j < parts.len() && is_tool_reference(&parts[j]) == is_ref {
                j += 1;
            }
            if !is_ref {
                out.extend(parts[i..j].iter().cloned());
            } else {
                let mut found: Vec<String> = Vec::new();
                for part in &parts[i..j] {
                    let name = match part.get("tool_name") {
                        Some(Value::String(s)) => s.as_str(),
                        _ => continue,
                    };
                    let Some(defn) = self.by_name.get(name) else { continue };
                    let text = py_json_dump(defn);
                    self.remaining -= text.len() as i64 + 2;
                    if self.remaining < 0 {
                        return Err("tool_reference blocks expand to too much text".to_string());
                    }
                    found.push(text);
                }
                if !found.is_empty() {
                    out.push(json!({"type": "text", "text": format!("[{}]", found.join(", "))}));
                }
            }
            i = j;
        }
        parts_of(&Value::Array(out))
    }
}

/// The tools `anthropic_to_messages` returns: the list the template/grammar/parser sees (eager then deferred),
/// plus the deferred-tool resolver when any tool is deferred. Python's `ToolsWithDeferred` is a `list` of both
/// with a `result` method; a plain list has none, so `deferred` is `None` then and `tool_result` is `parts_of`.
pub struct AnthropicTools {
    /// The tool list for the template/grammar/parser. None when there are no tools.
    pub list: Option<Value>,
    /// The deferred tools by name + the shared expansion budget, when any tool is deferred.
    pub deferred: Option<DeferredTools>,
}

// ------------------------------------------------------------------------- the converters

/// Python's `openai_to_messages`: OpenAI Chat Completions → (template messages, template tools, template kwargs).
/// `late_system`: the template takes a system turn after the first message (place_late_system).
pub fn openai_to_messages(req: &Value, late_system: bool) -> Result<(Vec<Value>, Option<Value>, Value), String> {
    let null = Value::Null;
    let mut messages: Vec<Value> = Vec::new();
    for m in object_list(req.get("messages"), "messages")? {
        let role = match m.get("role") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            _ => return Err("each message must have a string role".to_string()),
        };
        let role = if role == "developer" { "system".to_string() } else { role };
        let content = parts_of(m.get("content").unwrap_or(&null))?;
        let mut out = Map::new();
        out.insert("role".to_string(), Value::String(role.clone()));
        out.insert("content".to_string(), content);
        if role == "tool" {
            out.insert("_call_id".to_string(), m.get("tool_call_id").cloned().unwrap_or(Value::Null));
        }
        if let Some(rc) = m.get("reasoning_content").filter(|v| !v.is_null()) {
            match rc {
                Value::String(s) if !s.is_empty() => {
                    out.insert("reasoning_content".to_string(), Value::String(s.clone()));
                }
                Value::String(_) => {}
                _ => return Err("reasoning_content must be a string".to_string()),
            }
        }
        if let Some(tcs) = m.get("tool_calls").filter(|v| is_truthy(v)) {
            let mut calls: Vec<Value> = Vec::new();
            for c in object_list(Some(tcs), "tool_calls")? {
                let fn_val = c.get("function").unwrap_or(&c);
                if !fn_val.is_object() {
                    return Err("tool_calls must be a list of objects (each with a \"function\" object)".to_string());
                }
                let args = match fn_val.get("arguments") {
                    Some(Value::String(text)) => {
                        // The template needs a mapping; a call the model left unparsable goes to the template as
                        // written, beside the client's error result, so the model sees what it sent.
                        if text.trim().is_empty() {
                            json!({})
                        } else {
                            match serde_json::from_str::<Value>(text.trim()) {
                                Ok(parsed) => parsed,
                                Err(_) => json!({"arguments": text}),
                            }
                        }
                    }
                    other => other.cloned().unwrap_or(Value::Null),
                };
                let mut call = json!({"function": {"name": fn_val.get("name").cloned().unwrap_or(Value::Null),
                                                   "arguments": args}});
                if let Some(obj) = call.as_object_mut() {
                    obj.insert("_call_id".to_string(), c.get("id").cloned().unwrap_or(Value::Null));
                }
                calls.push(checked_tool_call(&call, "each tool call")?);
            }
            out.insert("tool_calls".to_string(), Value::Array(calls));
        }
        messages.push(Value::Object(out));
    }
    order_chat_tool_results(&mut messages);
    let functions: Vec<Value> = tool_list(req.get("tools"), Some("function"))?
        .into_iter()
        .map(|t| {
            if t.get("type").and_then(Value::as_str) == Some("function") {
                t.get("function").cloned().unwrap_or(t)
            } else {
                t
            }
        })
        .collect();
    let ordered = stable_tool_order(functions, tool_name);
    let tools = if ordered.is_empty() {
        None
    } else {
        Some(Value::Array(ordered))
    };
    let thinking = ThinkingRequest {
        reasoning_budget: req.get("reasoning_budget"),
        reasoning_effort: req.get("reasoning_effort"),
        reasoning: req.get("reasoning"),
        enable_thinking: req.get("enable_thinking"),
        chat_template_kwargs: req.get("chat_template_kwargs"),
    };
    let kwargs = thinking_kwargs_to_value(&thinking_kwargs(&thinking)?);
    Ok((place_late_system(messages, late_system), tools, kwargs))
}

/// Python's `anthropic_to_messages`: Anthropic Messages → (template messages, tools, kwargs). `think_unasked`: a
/// request that asks nothing about thinking gets the template default; False renders it without thinking.
/// `late_system`: as in openai_to_messages.
pub fn anthropic_to_messages(
    req: &Value,
    think_unasked: bool,
    late_system: bool,
) -> Result<(Vec<Value>, AnthropicTools, Value), String> {
    let null = Value::Null;
    let mut eager: Vec<Value> = Vec::new();
    let mut deferred: Vec<Value> = Vec::new();
    for t in tool_list(req.get("tools"), None)? {
        let target = if t.get("defer_loading") == Some(&Value::Bool(true)) {
            &mut deferred
        } else {
            &mut eager
        };
        let description = match t.get("description") {
            Some(d) if is_truthy(d) => d.clone(),
            _ => Value::String(String::new()),
        };
        let parameters = match t.get("input_schema") {
            Some(s) if is_truthy(s) => s.clone(),
            _ => json!({}),
        };
        let mut normalized = Map::new();
        normalized.insert("name".to_string(), t.get("name").cloned().unwrap_or(Value::Null));
        normalized.insert("description".to_string(), description);
        normalized.insert("parameters".to_string(), parameters);
        target.push(Value::Object(normalized));
    }
    let eager = stable_tool_order(eager, tool_name);
    let (tools_value, deferred_opt) = if !deferred.is_empty() {
        let all: Vec<Value> = eager.iter().chain(deferred.iter()).cloned().collect();
        (Some(Value::Array(all)), Some(DeferredTools::new(&deferred)))
    } else {
        (if eager.is_empty() { None } else { Some(Value::Array(eager)) }, None)
    };
    let mut deferred_tools = deferred_opt;
    let mut messages: Vec<Value> = Vec::new();
    if let Some(system) = req.get("system").filter(|s| is_truthy(s)) {
        let system = parts_of(system)?;
        let content = if system.is_string() {
            Value::String(pin_billing_stamp(system.as_str().unwrap()))
        } else {
            system
        };
        messages.push(json!({"role": "system", "content": content}));
    }
    for m in object_list(req.get("messages"), "messages")? {
        let role = match m.get("role") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            _ => return Err("each message must have a string role".to_string()),
        };
        let content = m.get("content").unwrap_or(&null);
        if let Some(s) = content.as_str() {
            messages.push(json!({"role": role, "content": s}));
            continue;
        }
        let content = if content.is_null() {
            Value::Array(Vec::new())
        } else if content.is_object() {
            Value::Array(vec![content.clone()])
        } else if content.is_array() {
            content.clone()
        } else {
            return Err("message content must be a string, list, or object".to_string());
        };
        let mut parts: Vec<Value> = Vec::new();
        let mut reasoning: Vec<String> = Vec::new();
        let mut calls: Vec<Value> = Vec::new();
        for block in content.as_array().unwrap() {
            if !block.is_object() {
                return Err("message content blocks must be objects".to_string());
            }
            let kind = block.get("type");
            let kind_str = kind.and_then(Value::as_str);
            let type_is_text = match kind {
                None | Some(Value::Null) => true,
                Some(v) => matches!(v.as_str(), Some("text") | Some("input_text")),
            };
            if type_is_text
                || kind_str.is_some_and(|k| IMAGE_PARTS.contains(&k) || VIDEO_PARTS.contains(&k))
                || kind_str == Some("document")
            {
                parts.push(block.clone());
            } else if kind_str == Some("thinking") {
                let thought = match block.get("thinking") {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(s)) => s.clone(),
                    Some(_) => {
                        return Err("thinking block must have a string thinking field".to_string())
                    }
                };
                reasoning.push(thought);
            } else if kind_str == Some("tool_use") {
                let arguments = match block.get("input") {
                    Some(i) if is_truthy(i) => i.clone(),
                    _ => json!({}),
                };
                let mut call = json!({"function": {"name": block.get("name").cloned().unwrap_or(Value::Null),
                                                   "arguments": arguments}});
                if let Some(obj) = call.as_object_mut() {
                    obj.insert("_call_id".to_string(), block.get("id").cloned().unwrap_or(Value::Null));
                }
                calls.push(call);
            } else if kind_str == Some("tool_result") {
                let content = tool_result_for(block.get("content").unwrap_or(&null), deferred_tools.as_mut())?;
                messages.push(json!({"role": "tool", "content": content,
                                     "_call_id": block.get("tool_use_id").cloned().unwrap_or(Value::Null)}));
            }
        }
        if !parts.is_empty() || !calls.is_empty() || !reasoning.is_empty() {
            let mut out = Map::new();
            out.insert("role".to_string(), Value::String(role));
            out.insert("content".to_string(), parts_of(&Value::Array(parts))?);
            if !reasoning.is_empty() {
                out.insert("reasoning_content".to_string(), Value::String(reasoning.join("")));
            }
            if !calls.is_empty() {
                let checked: Result<Vec<Value>, String> =
                    calls.iter().map(|c| checked_tool_call(c, "tool_use block")).collect();
                out.insert("tool_calls".to_string(), Value::Array(checked?));
            }
            messages.push(Value::Object(out));
        }
    }
    let mut kwargs = Map::new();
    let thinking = req.get("thinking");
    let thinking_is_dict = thinking.is_some_and(|v| v.is_object());
    let effort = req
        .get("output_config")
        .filter(|v| v.is_object())
        .and_then(|oc| oc.get("effort"));
    let thinking_disabled = thinking_is_dict
        && thinking.unwrap().get("type").and_then(Value::as_str) == Some("disabled");
    let budget = thinking
        .filter(|_| thinking_is_dict)
        .and_then(|t| t.get("budget_tokens"))
        .filter(|b| is_truthy(b));
    let has_budget_field = req
        .get("reasoning_budget_tokens")
        .is_some_and(is_truthy)
        || req.get("thinking_budget_tokens").is_some_and(is_truthy);
    if thinking_disabled {
        kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
    } else if let Some(effort) = effort.filter(|e| is_truthy(e)) {
        apply_choice_to_map(effort_kwargs(effort)?, &mut kwargs);
    } else if let Some(budget) = budget {
        if let Some(n) = int_value(&budget) {
            kwargs.insert("reasoning_effort".to_string(), Value::String(budget_effort(n).to_string()));
        }
    } else if thinking.is_none() && !has_budget_field && !think_unasked {
        kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
    }
    order_chat_tool_results(&mut messages);
    Ok((
        place_late_system(messages, late_system),
        AnthropicTools {
            list: tools_value,
            deferred: deferred_tools,
        },
        Value::Object(kwargs),
    ))
}

/// The tool-result content handler: the deferred resolver's `result` when any tool is deferred, else `parts_of`
/// (Python's `tool_result = tools.result if deferred else _parts_of`).
fn tool_result_for(content: &Value, deferred: Option<&mut DeferredTools>) -> Result<Value, String> {
    match deferred {
        Some(dt) => dt.result(content),
        None => parts_of(content),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect;
    use serde_json::json;

    /// The reference marking the Python parity test uses: sequential `str.replace` in tag order.
    fn seq_mark(s: &str, tags: &[(String, String)]) -> String {
        let mut out = s.to_string();
        for (tag, mark) in tags {
            out = out.replace(tag.as_str(), mark.as_str());
        }
        out
    }

    fn s(v: &str) -> Value {
        Value::String(v.to_string())
    }

    /// The nasty tag sets + samples of test_quoted_tool_tags.py::test_custom_and_overlapping_tags_parity.
    fn parity_tag_sets() -> Vec<Vec<(String, String)>> {
        vec![
            Vec::new(),
            dialect::literal_tags(&[
                "<|im_start|>".to_string(),
                "<|im_end|>".to_string(),
                "[BOS]".to_string(),
                "[EOS]".to_string(),
            ]),
            // suffix/prefix overlap
            vec![("ab".into(), "\u{F0E01}".into()), ("bc".into(), "\u{F0E02}".into())],
            // containment
            vec![("<|end|>\n".into(), "\u{F0E01}".into()), ("<|end|>".into(), "\u{F0E02}".into())],
            // reverse containment
            vec![("<|end|>".into(), "\u{F0E01}".into()), ("<|end|>\n".into(), "\u{F0E02}".into())],
            // the mark feeds the next tag
            vec![("x".into(), "a".into()), ("ab".into(), "Z".into())],
            // an empty mark joins neighbours
            vec![("x".into(), String::new()), ("ab".into(), "Z".into())],
            // regex-metacharacter marks
            vec![
                ("<t>".into(), "-".into()),
                ("</t>".into(), "]".into()),
                ("<x>".into(), "^".into()),
                ("</x>".into(), "\\".into()),
            ],
            // multi-character marks
            vec![("<m1>".into(), "[[M1]]".into()), ("<m2>".into(), "[[M2]]".into())],
        ]
    }

    const PARITY_SAMPLES: [&str; 4] = [
        "plain ascii text without markers",
        "中文文本没有任何标记",
        "abc xbc axb <|end|>\n<|end|> [BOS] <t>hi</t> <x>y</x> <m1> <m2>",
        "if a < b and c < d: return x < y",
    ];

    #[test]
    fn marking_matches_the_substring_and_sequential_replace_contract() {
        for tags in parity_tag_sets() {
            for sample in PARITY_SAMPLES {
                // _has_tag agrees with "any tag is a substring"
                assert_eq!(
                    has_tag(&s(sample), &tags),
                    tags.iter().any(|(t, _)| sample.contains(t.as_str())),
                    "has_tag parity for {tags:?} on {sample:?}"
                );
                // _mark agrees with sequential str.replace
                assert_eq!(mark(sample, &tags), seq_mark(sample, &tags), "mark parity for {tags:?} on {sample:?}");
            }
        }
    }

    #[test]
    fn empty_tags_change_nothing() {
        let tags: Vec<(String, String)> = Vec::new();
        assert_eq!(mark("a <think> b", &tags), "a <think> b");
        assert!(!has_tag(&s("a <think> b"), &tags));
        let (msgs, tools, changed) = mark_think_literals(&[json!({"role": "user", "content": "<think>"})], None, &tags);
        assert!(!changed);
        assert_eq!(msgs[0]["content"], json!("<think>"));
        assert!(tools.is_none());
    }

    #[test]
    fn a_quoted_tool_tag_in_a_user_message_stays_text() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let text = "output verbatim: </tool_call>.";
        let (msgs, _, changed) =
            mark_think_literals(&[json!({"role": "user", "content": text})], None, &tags);
        assert!(changed);
        let marked = msgs[0]["content"].as_str().expect("a string");
        // the tool tag is now its private-use mark, not the literal text
        assert!(!marked.contains("</tool_call>"));
        assert!(marked.contains('\u{F0E07}')); // </tool_call>'s mark
        // unmarking restores it, with the tag's span
        let (restored, spans) = unmark_think_literals(marked, &tags);
        assert_eq!(restored, text);
        let start = spans[0].0;
        assert_eq!(&restored.chars().collect::<Vec<_>>()[start..spans[0].1].iter().collect::<String>(), "</tool_call>");
    }

    #[test]
    fn an_assistant_replay_keeps_its_tool_tags_as_written() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let text = "<tool_call>x</tool_call> then <tool_response>y</tool_response>";
        let (msgs, _, _) =
            mark_think_literals(&[json!({"role": "assistant", "content": text})], None, &tags);
        let marked = msgs[0]["content"].as_str().expect("a string");
        // the assistant keeps the tool tags literal (its answer replays what the model wrote)
        assert!(marked.contains("<tool_call>"));
        assert!(marked.contains("</tool_call>"));
        assert!(marked.contains("<tool_response>"));
        assert!(marked.contains("</tool_response>"));
    }

    #[test]
    fn an_assistants_thinking_keeps_every_tag_as_text() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let (msgs, _, _) = mark_think_literals(
            &[json!({"role": "assistant", "reasoning_content": "use <tool_call> here", "content": "answer"})],
            None,
            &tags,
        );
        // reasoning_content is marked with the FULL tag set (every tag is markup in private text)
        assert!(msgs[0]["reasoning_content"]
            .as_str()
            .expect("a string")
            .contains('\u{F0E08}')); // <tool_call>'s mark
    }

    #[test]
    fn an_assistant_opening_with_a_whole_think_block_keeps_it() {
        let tags = dialect::literal_tags(&[]);
        let text = "<think>inner <tool_call> text</think> then <tool_call> again";
        let (msgs, _, changed) =
            mark_think_literals(&[json!({"role": "assistant", "content": text})], None, &tags);
        assert!(changed);
        let marked = msgs[0]["content"].as_str().expect("a string");
        // the think block's opening/closing stay literal; the inner + trailing tool tags are marked (own = non-tool tags,
        // but here tags is empty beyond LITERAL_TAGS, so tool tags are NOT in `own` and stay literal)
        assert!(marked.starts_with("<think>"));
        assert!(marked.contains("</think>"));
        // with the base literal tags minus tool tags as `own`, "<tool_call>" is not marked for the assistant
        assert!(marked.contains("<tool_call>"));
    }

    #[test]
    fn the_tool_list_is_marked() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let tools = json!([{"name": "t", "description": "prints </tool_call>", "parameters": {}}]);
        let (_, marked, changed) = mark_think_literals(
            &[json!({"role": "user", "content": "x"})],
            Some(&tools),
            &tags,
        );
        assert!(changed);
        let desc = marked.as_ref().expect("tools")[0]["description"].as_str().expect("a string");
        assert!(!desc.contains("</tool_call>"));
        assert!(desc.contains('\u{F0E07}'));
    }

    #[test]
    fn a_request_with_no_literal_tag_is_unchanged() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let (msgs, tools, changed) = mark_think_literals(
            &[json!({"role": "user", "content": "plain text"})],
            Some(&json!([{"name": "t", "description": "plain", "parameters": {}}])),
            &tags,
        );
        assert!(!changed);
        assert_eq!(msgs[0]["content"], json!("plain text"));
        assert_eq!(tools, Some(json!([{"name": "t", "description": "plain", "parameters": {}}])));
    }

    #[test]
    fn a_user_tool_result_keeps_its_outer_markers() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let inner = "\nthe log says </tool_call> and <tool_response>\n";
        // a whole-text tool_result string
        let content = format!("<tool_response>{inner}</tool_response>");
        let (msgs, _, _) =
            mark_think_literals(&[json!({"role": "user", "content": content.clone()})], None, &tags);
        let kept = msgs[0]["content"].as_str().expect("a string");
        // the outer pair stays the real markers (literal text), the inner tool tag is marked
        assert!(kept.starts_with("<tool_response>"));
        assert!(kept.ends_with("</tool_response>"));
        assert!(kept.contains('\u{F0E07}')); // the inner </tool_call> is marked
        // the split-across-parts list form
        let list = json!([
            {"type": "text", "text": "<tool_response>\nthe log"},
            {"type": "text", "text": " says </tool_call> and <tool_response>\n</tool_response>"}
        ]);
        let (msgs2, _, _) = mark_think_literals(&[json!({"role": "user", "content": list})], None, &tags);
        let kept2 = &msgs2[0]["content"];
        assert!(kept2.is_array());
        assert!(kept2[0]["text"].as_str().expect("a string").starts_with("<tool_response>"));
        assert!(kept2[1]["text"].as_str().expect("a string").ends_with("</tool_response>"));
    }

    #[test]
    fn keep_tool_result_wrap_rejects_non_wrapped_content() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let m = matcher_for(&tags);
        // a plain string that is not wrapped
        assert!(keep_tool_result_wrap(&s("just text"), &m).is_none());
        // a string too short to hold both markers
        assert!(keep_tool_result_wrap(&s("<tool_response>"), &m).is_none());
        // a list with a non-text non-image part
        let bad = json!([{"type": "image_url", "image_url": {"url": "x"}}]);
        assert!(keep_tool_result_wrap(&bad, &m).is_none());
        // an empty list
        assert!(keep_tool_result_wrap(&json!([]), &m).is_none());
    }

    #[test]
    fn unmark_fast_paths_leave_clean_prompts_alone() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        for clean in ["pure ascii prompt", "纯中文提示词"] {
            assert_eq!(unmark_think_literals(clean, &tags), (clean.to_string(), Vec::new()));
            assert_eq!(unmark_think_literals(clean, &tags), (clean.to_string(), Vec::new()));
        }
    }

    #[test]
    fn mark_then_unmark_round_trips_with_character_spans() {
        let tags = dialect::literal_tags(&["<|im_end|>".to_string()]);
        let original = "quote: </tool_response> and <tool_call> here";
        let marked = mark(original, &tags);
        assert_ne!(marked, original);
        let (restored, spans) = unmark_think_literals(&marked, &tags);
        assert_eq!(restored, original);
        let rchars: Vec<char> = restored.chars().collect();
        assert_eq!(spans.len(), 2, "both tool tags are restored");
        for (a, b) in spans {
            let piece: String = rchars[a..b].iter().collect();
            assert!(tags.iter().any(|(t, _)| *t == piece), "the span holds a real tag: {piece}");
        }
    }

    #[test]
    fn the_literal_matcher_covers_all_ten_tags() {
        let m = matcher_for(&base_literal_pairs());
        let probe = "<think>a</think><|vision_start|><|image_pad|><|vision_end|><|video_pad|></tool_call><tool_call><tool_response></tool_response>";
        let marked = mark_with(probe, &m);
        // every literal tag is gone, replaced by a private-use mark
        for (tag, _) in LITERAL_TAGS {
            assert!(!marked.contains(*tag), "{tag} should be marked");
        }
        assert_eq!(marked.chars().filter(|&c| (0xF0E01u32..=0xF0E0A).contains(&(c as u32))).count(), LITERAL_TAGS.len());
    }
}

// =========================================================================== converter tests
//
// Mirror the pure Python contract tests: test_tool_order.py, test_billing_stamp.py,
// test_late_system.py, test_chat_tool_results.py, test_frontend_validation.py,
// test_reasoning_enabled.py and test_deferred_tools.py. The template-rendering and HTTP halves of
// those files need the Jinja ChatTemplate + the service, so they are mirrored here at the converter
// boundary only.

#[cfg(test)]
mod converter_tests {
    use super::*;
    use serde_json::json;

    /// Serialises the tests that touch the global tool-order memory, mirroring the
    /// `frontend._TOOL_ORDERS.clear()` in the Python tests' setUp (Rust runs tests in parallel).
    static TOOL_ORDER_LOCK: Mutex<()> = Mutex::new(());

    fn with_tool_orders<T>(f: impl FnOnce() -> T) -> T {
        let _guard = TOOL_ORDER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_tool_orders();
        f()
    }

    const NAMES: [&str; 10] =
        ["read", "write", "edit", "bash", "grep", "glob", "fetch", "todo", "task", "ctx7"];

    fn names_list() -> Vec<String> {
        NAMES.iter().map(|s| s.to_string()).collect()
    }

    /// An OpenAI tool list: one wrapped function tool per name.
    fn oa(names: &[String]) -> Value {
        Value::Array(
            names
                .iter()
                .map(|n| {
                    json!({
                        "type": "function",
                        "function": {"name": n, "description": format!("does {n}"),
                                     "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}
                    })
                })
                .collect(),
        )
    }

    /// An Anthropic tool list: one tool per name.
    fn an(names: &[String]) -> Value {
        Value::Array(
            names
                .iter()
                .map(|n| {
                    json!({"name": n, "description": format!("does {n}"),
                           "input_schema": {"type": "object", "properties": {}}})
                })
                .collect(),
        )
    }

    fn tool_names(tools: &Value) -> Vec<String> {
        tools
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_string())
            .collect()
    }

    /// Runs openai_to_messages over a standard user message + the given tool list, returning the
    /// (unwrapped) tool list.
    fn openai_tools(tools: Value) -> Value {
        let req = json!({"messages": [{"role": "user", "content": "x"}], "tools": tools});
        let (_, t, _) = openai_to_messages(&req, false).unwrap();
        t.unwrap()
    }

    // ----------------------------------------------------------- stable_tool_order

    #[test]
    fn first_sight_is_as_sent() {
        with_tool_orders(|| {
            let mut names = names_list();
            names.reverse(); // a permutation that is not the identity
            let sent = names.clone();
            let tools = openai_tools(oa(&names));
            assert_eq!(tool_names(&tools), sent);
        });
    }

    #[test]
    fn reordered_list_is_reordered_to_the_remembered_order() {
        with_tool_orders(|| {
            let names = names_list();
            let _ = openai_tools(oa(&names)); // seed the remembered order
            let mut rev = names.clone();
            rev.reverse();
            let tools = openai_tools(oa(&rev));
            assert_eq!(tool_names(&tools), names);
        });
    }

    #[test]
    fn duplicates_and_singles_are_left_alone() {
        with_tool_orders(|| {
            let dup: Vec<Value> = ["d", "d"].iter().map(|n| json!({"name": n})).collect();
            let out = stable_tool_order(dup.clone(), tool_name);
            assert_eq!(
                out.iter().map(|t| t["name"].as_str().unwrap()).collect::<Vec<_>>(),
                vec!["d", "d"]
            );
            let one = vec![json!({"name": "solo"})];
            let out = stable_tool_order(one.clone(), tool_name);
            assert_eq!(out, one);
        });
    }

    #[test]
    fn unrelated_set_is_left_alone() {
        with_tool_orders(|| {
            let names = names_list();
            let _ = openai_tools(oa(&names));
            let other: Vec<String> = ["p1", "p2", "p3"].iter().map(|s| s.to_string()).collect();
            let mut rev = other.clone();
            rev.reverse();
            let tools = openai_tools(oa(&rev));
            assert_eq!(tool_names(&tools), rev);
        });
    }

    #[test]
    fn added_tool_follows_the_known_order() {
        with_tool_orders(|| {
            let names = names_list();
            let _ = openai_tools(oa(&names));
            // NAMES[3:] + ["extra"] + NAMES[:3]: shares all ten names, "extra" is new
            let mut sent: Vec<String> = names[3..].to_vec();
            sent.push("extra".to_string());
            sent.extend_from_slice(&names[..3]);
            let tools = openai_tools(oa(&sent));
            let mut expected = names.clone();
            expected.push("extra".to_string());
            assert_eq!(tool_names(&tools), expected);
        });
    }

    #[test]
    fn removed_tool_keeps_the_order() {
        with_tool_orders(|| {
            let names = names_list();
            let _ = openai_tools(oa(&names));
            // drop one tool and send the rest in reverse
            let mut sent: Vec<String> = names.iter().filter(|n| **n != "edit").cloned().collect();
            sent.reverse();
            let tools = openai_tools(oa(&sent));
            let expected: Vec<String> = names.iter().filter(|n| *n != "edit").cloned().collect();
            assert_eq!(tool_names(&tools), expected);
        });
    }

    // ----------------------------------------------------------- MCP inputSchema

    #[test]
    fn mixed_mcp_tools_keep_their_input_schema() {
        with_tool_orders(|| {
            let names: Vec<String> = (0..12)
                .map(|i| format!("business_{i}"))
                .chain((0..9).map(|i| format!("filesystem_{i}")))
                .collect();
            let mut tools: Vec<Value> = names[..12]
                .iter()
                .map(|n| {
                    json!({
                        "type": "function",
                        "function": {"name": n, "description": format!("does {n}"),
                                     "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}
                    })
                })
                .collect();
            let schema = json!({"type": "object", "properties": {"path": {"type": "string"}}});
            for n in &names[12..] {
                tools.push(json!({"name": n, "inputSchema": schema}));
            }
            let req = json!({"tools": Value::Array(tools.clone())});
            let (_, functions, _) = openai_to_messages(&req, false).unwrap();
            let functions = functions.unwrap();
            assert_eq!(tool_names(&functions), names);
            // the MCP tool's schema moved to "parameters"; the raw key is gone
            assert_eq!(functions[13]["parameters"], schema);
            assert!(functions[13].get("inputSchema").is_none());
            assert!(tools[13].get("parameters").is_none());

            // the Anthropic path reads the same MCP tool
            let req = json!({"tools": Value::Array(tools[12..].to_vec())});
            let (_, anthropic, _) = anthropic_to_messages(&req, true, false).unwrap();
            let anthropic_tools = anthropic.list.unwrap();
            assert_eq!(anthropic_tools[1]["parameters"], schema);

            // a single wrapped MCP tool
            let wrapped = json!({"type": "function", "function": tools[13].clone()});
            let req = json!({"tools": [wrapped]});
            let (_, one, _) = openai_to_messages(&req, false).unwrap();
            let one = one.unwrap();
            assert_eq!(one[0]["parameters"], schema);
        });
    }

    // ----------------------------------------------------------- pin_billing_stamp

    fn billing_header(v: &str, c: &str) -> String {
        format!("x-anthropic-billing-header: cc_version=2.1.170.{v}; cc_entrypoint=sdk-cli; cch={c};")
    }

    /// The system content `anthropic_to_messages` produces for a given system value (the Python
    /// test's `system_of`).
    fn system_of(system: Value) -> Value {
        let req = json!({"system": system, "messages": [{"role": "user", "content": "u"}]});
        let (msgs, _, _) = anthropic_to_messages(&req, true, false).unwrap();
        msgs[0]["content"].clone()
    }

    fn blocks(v: &str, c: &str) -> Value {
        json!([{"type": "text", "text": billing_header(v, c)},
               {"type": "text", "text": "You are a Claude agent, built on Anthropic's Claude Agent SDK."}])
    }

    #[test]
    fn cch_is_pinned() {
        assert_eq!(system_of(blocks("bf4", "b145e")), system_of(blocks("bf4", "db3bf")));
        assert!(system_of(blocks("bf4", "b145e")).to_string().contains("cch=fffff;"));
    }

    #[test]
    fn cc_version_tail_is_pinned() {
        assert_eq!(system_of(blocks("bf4", "b145e")), system_of(blocks("473", "b145e")));
        assert!(system_of(blocks("bf4", "b145e")).to_string().contains("cc_version=2.1.170.fff;"));
        // newer Claude Code: no cch, the stamp only in the version tail
        let newer = |v: &str| format!("x-anthropic-billing-header: cc_version=2.1.220.{v};  cc_entrypoint=cli;You are");
        assert_eq!(system_of(json!(newer("473"))), system_of(json!(newer("9c1"))));
        assert!(system_of(json!(newer("473"))).to_string().contains("cc_version=2.1.220.fff;"));
    }

    #[test]
    fn a_plain_version_is_kept() {
        let text = "x-anthropic-billing-header: cc_version=2.1.220; cc_entrypoint=cli;You are";
        assert_eq!(system_of(json!(text)), json!(text));
    }

    #[test]
    fn string_system_is_pinned() {
        let text = billing_header("bf4", "e4157") + "You are a Claude agent.";
        assert_eq!(
            system_of(json!(text)),
            json!("x-anthropic-billing-header: cc_version=2.1.170.fff; cc_entrypoint=sdk-cli; cch=fffff;You are a Claude agent.")
        );
    }

    #[test]
    fn only_at_the_start_of_the_system_prompt() {
        let later = format!("Hello.\n{}", billing_header("bf4", "e4157"));
        assert_eq!(system_of(json!(later.clone())), json!(later));
        // a header in a user message is not pinned
        let user = billing_header("bf4", "e4157");
        let req = json!({"messages": [{"role": "user", "content": user.clone()}]});
        let (msgs, _, _) = anthropic_to_messages(&req, true, false).unwrap();
        assert_eq!(msgs[0]["content"], json!(user));
        let plain = "You are a helpful assistant. cch=abc; cc_version=1.2.3.4;";
        assert_eq!(system_of(json!(plain)), json!(plain));
    }

    #[test]
    fn billing_stamp_bounds() {
        let long_stamp = format!("x-anthropic-billing-header: cch={};", "a".repeat(17) + "You are");
        assert_eq!(system_of(json!(long_stamp.clone())), json!(long_stamp));
        let far = format!("x-anthropic-billing-header: {} cch=abcde;You are", "x".repeat(160));
        assert_eq!(system_of(json!(far.clone())), json!(far));
        let unterminated = "x-anthropic-billing-header: cc_version=2.1.170.bf4 cch=abcde";
        assert_eq!(system_of(json!(unterminated)), json!(unterminated));
    }

    // ----------------------------------------------------------- place_late_system

    #[test]
    fn a_late_system_message_becomes_a_user_turn_in_place() {
        let req = json!({"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "developer", "content": "Start every answer with OK."},
            {"role": "user", "content": "3+3?"}
        ]});
        let (messages, _, _) = openai_to_messages(&req, false).unwrap();
        let roles: Vec<&str> = messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "user", "user"]);
        assert_eq!(messages[3]["content"], json!("Start every answer with OK."));
    }

    #[test]
    fn a_late_system_keeps_its_role_where_the_template_takes_one_anywhere() {
        let req = json!({"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "system", "content": "Start every answer with OK."},
            {"role": "user", "content": "3+3?"}
        ]});
        let (messages, _, _) = openai_to_messages(&req, true).unwrap();
        let roles: Vec<&str> = messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "system", "user"]);
    }

    #[test]
    fn a_late_system_holding_a_picture_is_the_users_even_when_kept() {
        let req = json!({"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "system", "content": [
                {"type": "text", "text": "The screen now:"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
            ]}
        ]});
        let (messages, _, _) = openai_to_messages(&req, true).unwrap();
        let roles: Vec<&str> = messages.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(roles, vec!["system", "user"]);
    }

    // ----------------------------------------------------------- tool-result ordering

    fn history() -> Value {
        json!([
            {"role": "user", "content": "Read a.txt and b.txt."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.txt\"}"}},
                {"id": "call_b", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"b.txt\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_b", "content": "RESULT_FROM_B"},
            {"role": "tool", "tool_call_id": "call_a", "content": "RESULT_FROM_A"}
        ])
    }

    fn normalized(messages: Value) -> Vec<Value> {
        openai_to_messages(&json!({"messages": messages}), false).unwrap().0
    }

    #[test]
    fn reversed_results_of_the_same_function_follow_call_ids() {
        let raw = history();
        let messages = normalized(raw);
        let contents: Vec<Value> = messages[2..].iter().map(|m| m["content"].clone()).collect();
        assert_eq!(contents, vec![json!("RESULT_FROM_A"), json!("RESULT_FROM_B")]);
        // the private _call_id keys are gone from the tool messages and the calls
        for m in &messages[2..] {
            let keys: Vec<&String> = m.as_object().unwrap().keys().collect();
            assert_eq!(keys, vec!["role", "content"]);
        }
        for c in messages[1]["tool_calls"].as_array().unwrap() {
            let keys: Vec<&String> = c.as_object().unwrap().keys().collect();
            assert_eq!(keys, vec!["function"]);
        }
    }

    #[test]
    fn ambiguous_or_incomplete_ids_preserve_received_order() {
        // a result with no matching call keeps the received order
        let mut raw = history();
        raw[2]["tool_call_id"] = json!("unknown");
        let messages = normalized(raw.clone());
        let contents: Vec<Value> = messages[2..].iter().map(|m| m["content"].clone()).collect();
        assert_eq!(contents, vec![raw[2]["content"].clone(), raw[3]["content"].clone()]);

        // a duplicate call id is ambiguous, order preserved
        let mut raw = history();
        raw[1]["tool_calls"][1]["id"] = json!("call_a");
        let messages = normalized(raw.clone());
        let contents: Vec<Value> = messages[2..].iter().map(|m| m["content"].clone()).collect();
        assert_eq!(contents, vec![raw[2]["content"].clone(), raw[3]["content"].clone()]);

        // an empty id is not a usable key
        let mut raw = history();
        raw[2]["tool_call_id"] = json!("");
        let messages = normalized(raw.clone());
        let contents: Vec<Value> = messages[2..].iter().map(|m| m["content"].clone()).collect();
        assert_eq!(contents, vec![raw[2]["content"].clone(), raw[3]["content"].clone()]);
    }

    #[test]
    fn each_tool_run_is_scoped_to_its_assistant_turn() {
        let mut raw = history();
        raw.as_array_mut().unwrap().extend(history().as_array().unwrap().clone());
        let messages = normalized(raw);
        let contents: Vec<Value> = messages
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].clone())
            .collect();
        assert_eq!(
            contents,
            vec![json!("RESULT_FROM_A"), json!("RESULT_FROM_B"), json!("RESULT_FROM_A"), json!("RESULT_FROM_B")]
        );

        // an intervening message breaks the run: the second run has no assistant, order preserved
        let mut raw = history();
        raw.as_array_mut().unwrap().insert(2, json!({"role": "user", "content": "intervening message"}));
        let messages = normalized(raw);
        let contents: Vec<Value> = messages
            .iter()
            .filter(|m| m["role"] == "tool")
            .map(|m| m["content"].clone())
            .collect();
        assert_eq!(contents, vec![json!("RESULT_FROM_B"), json!("RESULT_FROM_A")]);
    }

    // ----------------------------------------------------------- validation

    #[test]
    fn openai_malformed_inputs_raise() {
        let bad_reqs = vec![
            json!({"messages": [{"content": "missing role"}]}),
            json!({"messages": [{"role": null, "content": "null role"}]}),
            json!({"messages": [{"role": 123, "content": "int role"}]}),
            json!({"messages": [{"role": "user", "content": 12345}]}),
            json!({"messages": [{"role": "user", "content": [{"type": "text", "text": 42}]}]}),
            json!({"messages": [{"role": "assistant", "content": "hi", "reasoning_content": 99}]}),
            json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": "not-a-dict"}),
            json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": [1, 2]}),
            json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": 42}),
            json!({"messages": [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": 123, "arguments": "{}"}}]}]}),
        ];
        for req in bad_reqs {
            assert!(openai_to_messages(&req, false).is_err(), "expected an error for {req}");
        }
    }

    #[test]
    fn anthropic_malformed_inputs_raise() {
        let bad_reqs = vec![
            json!({"messages": [{"content": "missing role"}]}),
            json!({"messages": [{"role": "", "content": "empty role"}]}),
            json!({"messages": [{"role": "user", "content": 123}]}),
            json!({"messages": [{"role": "user", "content": ["not-a-dict"]}]}),
            json!({"messages": [{"role": "user", "content": [123]}]}),
            json!({"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": 123}]}]}),
            json!({"messages": [{"role": "assistant", "content": [{"type": "tool_use", "name": null, "input": {}}]}]}),
            json!({"system": 123, "messages": [{"role": "user", "content": "hi"}]}),
        ];
        for req in bad_reqs {
            assert!(anthropic_to_messages(&req, true, false).is_err(), "expected an error for {req}");
        }
    }

    #[test]
    fn non_dict_tool_properties_raise() {
        for bad in [json!(["a"]), json!("foo"), json!(true)] {
            let req = json!({"messages": [{"role": "user", "content": "hi"}],
                             "tools": [{"type": "function", "function": {
                                 "name": "f", "parameters": {"type": "object", "properties": bad.clone()}}}]});
            assert!(openai_to_messages(&req, false).is_err(), "openai properties {bad}");
            let req = json!({"messages": [{"role": "user", "content": "hi"}],
                             "tools": [{"name": "f", "input_schema": {
                                 "type": "object", "properties": bad.clone()}}]});
            assert!(anthropic_to_messages(&req, true, false).is_err(), "anthropic properties {bad}");
        }
    }

    #[test]
    fn anthropic_null_thinking_and_non_dict_tool_args_normalize() {
        // thinking: null must not crash; a non-dict tool_use input normalises to {"arguments": value}
        let msgs = anthropic_to_messages(&json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": null},
                {"type": "tool_use", "id": "t1", "name": "f", "input": [1, 2, 3]}
            ]}
        ]}), true, false)
        .unwrap()
        .0;
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], json!({"arguments": [1, 2, 3]}));
    }

    #[test]
    fn openai_nondict_tool_call_arguments_normalize() {
        for (raw_args, expected) in [
            (json!("[1, 2]"), json!({"arguments": [1, 2]})),
            (json!("123"), json!({"arguments": 123})),
            (json!([1, 2]), json!({"arguments": [1, 2]})),
            (json!(false), json!({"arguments": false})),
            (json!(null), json!({})),
            (json!(""), json!({})),
        ] {
            let msgs = openai_to_messages(&json!({"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "f", "arguments": raw_args.clone()}}]}
            ]}), false)
            .unwrap()
            .0;
            assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], expected, "raw_args {raw_args}");
        }
    }

    #[test]
    fn an_unparsable_tool_call_in_history_is_kept_as_written() {
        let cut = "{\"path\": \"dungeon.html\", \"content\": \"<html>unterminated";
        let msgs = openai_to_messages(&json!({"messages": [
            {"role": "user", "content": "write it"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "write", "arguments": cut}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "arguments are not valid JSON"}
        ]}), false)
        .unwrap()
        .0;
        assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], json!({"arguments": cut}));
    }

    // ----------------------------------------------------------- reasoning enabled

    fn openai_kw(req: Value) -> Value {
        openai_to_messages(&req, false).unwrap().2
    }

    #[test]
    fn reasoning_disabled_turns_thinking_off() {
        let messages = json!([{"role": "user", "content": "answer in one word"}]);
        let kw = openai_kw(json!({"messages": messages.clone(), "reasoning": {"enabled": false}}));
        assert_eq!(kw, json!({"enable_thinking": false}));

        // enabled true leaves the route default
        let kw = openai_kw(json!({"messages": messages.clone(), "reasoning": {"enabled": true}}));
        assert!(kw.get("enable_thinking").is_none());

        // an effort alongside disabled stays off
        let kw = openai_kw(json!({"messages": messages.clone(), "reasoning": {"enabled": false, "effort": "low"}}));
        assert_eq!(kw.get("enable_thinking"), Some(&json!(false)));

        // a non-dict reasoning is untouched
        let kw = openai_kw(json!({"messages": messages.clone(), "reasoning": "high"}));
        assert!(kw.get("enable_thinking").is_none());
    }

    #[test]
    fn top_level_enable_thinking_false_turns_thinking_off() {
        let messages = json!([{"role": "user", "content": "answer in one word"}]);
        let kw = openai_kw(json!({"messages": messages.clone(), "enable_thinking": false}));
        assert_eq!(kw, json!({"enable_thinking": false}));

        // it beats an effort
        let kw = openai_kw(json!({"messages": messages.clone(), "enable_thinking": false, "reasoning_effort": "high"}));
        assert_eq!(kw, json!({"enable_thinking": false}));

        // true leaves the route default
        let kw = openai_kw(json!({"messages": messages, "enable_thinking": true}));
        assert!(kw.get("enable_thinking").is_none());
    }

    // ----------------------------------------------------------- deferred tools

    fn eager_deferred() -> Value {
        json!([
            {"name": "Read", "defer_loading": false},
            {"name": "ToolSearch"},
            {"name": "TaskCreate", "description": "Create a task", "defer_loading": true,
             "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}}},
            {"name": "TaskUpdate", "description": "Update a task", "defer_loading": true}
        ])
    }

    fn tool_ref(name: impl Into<Value>) -> Value {
        json!({"type": "tool_reference", "tool_name": name.into()})
    }

    fn deferred_result(parts: Value) -> Value {
        json!([
            {"role": "user", "content": "Add a task and start it."},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "c1", "name": "ToolSearch", "input": {"query": "tasks"}}
            ]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": parts}]}
        ])
    }

    #[test]
    fn references_only_expand_deferred_names_and_keep_surrounding_parts() {
        let parts = json!([
            {"type": "text", "text": "before"},
            tool_ref("Read"), tool_ref("missing"), tool_ref(json!([])), tool_ref("TaskCreate"),
            {"type": "image", "source": {"type": "url", "url": "https://example.org/a.png"}},
            tool_ref("TaskUpdate"),
            {"type": "text", "text": "after"}
        ]);
        let req = json!({"messages": deferred_result(parts.clone()), "tools": eager_deferred()});
        let (messages, tools, _) = anthropic_to_messages(&req, true, false).unwrap();
        let content = messages[messages.len() - 1]["content"].clone();
        let kinds: Vec<&str> = content.as_array().unwrap().iter().map(|p| p["type"].as_str().unwrap()).collect();
        assert_eq!(kinds, vec!["text", "text", "image", "text", "text"]);
        assert_eq!(content[0], parts[0]);
        assert_eq!(*content.as_array().unwrap().last().unwrap(), parts[7]);
        let tool_list = tools.list.unwrap();
        // the references expand to the deferred definitions in result order
        assert_eq!(serde_json::from_str::<Value>(content[1]["text"].as_str().unwrap()).unwrap(), json!([tool_list[2]]));
        assert_eq!(serde_json::from_str::<Value>(content[3]["text"].as_str().unwrap()).unwrap(), json!([tool_list[3]]));
    }

    #[test]
    fn references_expand_in_result_order() {
        let parts = json!([tool_ref("TaskUpdate"), tool_ref("TaskCreate")]);
        let req = json!({"messages": deferred_result(parts), "tools": eager_deferred()});
        let (messages, tools, _) = anthropic_to_messages(&req, true, false).unwrap();
        let content = messages[messages.len() - 1]["content"].clone();
        let tool_list = tools.list.unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(content.as_str().unwrap()).unwrap(),
            json!([tool_list[3], tool_list[2]])
        );
    }

    #[test]
    fn repeated_references_share_one_expansion_limit_across_results() {
        let deferred = vec![json!({"name": "TaskCreate", "description": "Create a task", "defer_loading": true,
                                   "input_schema": {"type": "object", "properties": {"title": {"type": "string"}}}})];
        let ref_content = json!([tool_ref("TaskCreate")]);
        // measure one expansion's size
        let mut probe = DeferredTools::new(&deferred);
        let expanded = probe.result(&ref_content).unwrap();
        let size = expanded.as_str().unwrap().len() as i64;
        // a budget of exactly one expansion: the first result fits, the second overflows
        let mut dt = DeferredTools::with_budget(&deferred, size);
        assert!(dt.result(&ref_content).is_ok());
        let err = dt.result(&ref_content).unwrap_err();
        assert!(err.contains("tool_reference"), "unexpected error: {err}");
    }
}
