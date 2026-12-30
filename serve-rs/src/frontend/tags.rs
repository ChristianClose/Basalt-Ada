#[allow(unused_imports)]
use super::*;

pub const TOOL_RESULT_OPEN: &str = "<tool_response>";
pub const TOOL_RESULT_CLOSE: &str = "</tool_response>";

// ------------------------------------------------------------------------- escaping

/// Python's `re.escape`, trimmed to the true regex metacharacters (Python also escapes `&~#-` and whitespace for
/// verbose-mode hygiene; escaping those too would change nothing but add backslashes the `regex` crate would have
/// to accept). `-` is literal outside a character class, so it is left alone.
pub(super) fn regex_escape(text: &str) -> String {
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
pub(super) fn class_escape(ch: char) -> String {
    if matches!(ch, '\\' | ']' | '-' | '^' | '[') {
        format!("\\{ch}")
    } else {
        ch.to_string()
    }
}

// ------------------------------------------------------------------------- matcher construction

/// Python's `_common_prefix`: the longest prefix every word starts with (shrunk a character at a time).
pub(super) fn common_prefix(words: &[String]) -> String {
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
pub(super) struct TrieNode {
    pub(super) children: IndexMap<char, TrieNode>,
    pub(super) terminal: bool,
}

pub(super) fn build_trie(words: &[String]) -> TrieNode {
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
pub(super) fn emit(node: &TrieNode) -> String {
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

pub(super) fn trie_regex(words: &[String]) -> Regex {
    let root = build_trie(words);
    let pattern = emit(&root);
    Regex::new(&pattern).unwrap_or_else(|e| panic!("the trie regex compiles: {e}"))
}

/// Python's `_can_single_pass`: true when one regex substitution is guaranteed identical to sequential
/// `str.replace` for `items`. The three checks (empty tag/mark; a mark character inside a tag; a tag that is a
/// substring of another; a tag suffix that is a different tag's prefix) are ported exactly.
pub(super) fn can_single_pass(items: &[(String, String)]) -> bool {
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
pub(super) fn chars_regex(chars: &[char]) -> Regex {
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
    pub(super) pairs: Vec<(String, String)>,
    pub(super) map: HashMap<String, String>,
}

impl TagMatcher {
    pub(super) fn mark_of(&self, matched: &str) -> String {
        self.map
            .get(matched)
            .cloned()
            .unwrap_or_else(|| panic!("the matcher only matches its own tags: {matched}"))
    }
}

pub(super) fn tag_matcher(tags: &[(String, String)]) -> TagMatcher {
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

pub(super) fn base_literal_pairs() -> Vec<(String, String)> {
    LITERAL_TAGS.iter().map(|(t, m)| ((*t).to_string(), m.to_string())).collect()
}

pub(super) const MATCHER_CACHE_CAP: usize = 64;

pub(super) static BASE_LITERAL_PAIRS: LazyLock<Vec<(String, String)>> = LazyLock::new(base_literal_pairs);
pub(super) static LITERAL_MATCHER: LazyLock<Arc<TagMatcher>> =
    LazyLock::new(|| Arc::new(tag_matcher(&BASE_LITERAL_PAIRS)));
pub(super) static TAG_MATCHER_CACHE: LazyLock<RwLock<HashMap<Vec<(String, String)>, Arc<TagMatcher>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Python's `_matcher_for`: cached `Arc<TagMatcher>` for both the base tag set and custom dialect
/// tag tables, avoiding per-request trie regex compilation and cloning.
pub(super) fn matcher_for(tags: &[(String, String)]) -> Arc<TagMatcher> {
    if tags == &*BASE_LITERAL_PAIRS {
        return Arc::clone(&LITERAL_MATCHER);
    }
    {
        let cache = TAG_MATCHER_CACHE.read().unwrap_or_else(|p| p.into_inner());
        if let Some(hit) = cache.get(tags) {
            return Arc::clone(hit);
        }
    }
    let compiled = Arc::new(tag_matcher(tags));
    let mut cache = TAG_MATCHER_CACHE.write().unwrap_or_else(|p| p.into_inner());
    if let Some(hit) = cache.get(tags) {
        return Arc::clone(hit);
    }
    if cache.len() >= MATCHER_CACHE_CAP {
        cache.clear();
    }
    cache.insert(tags.to_vec(), Arc::clone(&compiled));
    compiled
}

/// A compiled mark→tag matcher (Python's `_unmark_matcher` result).
#[derive(Clone)]
pub struct UnmarkMatcher {
    pub(super) map: HashMap<String, String>,
    pub pat: Option<Regex>,
    pub all_non_ascii: bool,
}

pub(super) fn unmark_matcher(tags: &[(String, String)]) -> UnmarkMatcher {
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

pub(super) static LITERAL_UNMARK: LazyLock<Arc<UnmarkMatcher>> =
    LazyLock::new(|| Arc::new(unmark_matcher(&BASE_LITERAL_PAIRS)));
pub(super) static UNMARK_MATCHER_CACHE: LazyLock<RwLock<HashMap<Vec<(String, String)>, Arc<UnmarkMatcher>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

pub(super) fn unmark_matcher_for(tags: &[(String, String)]) -> Arc<UnmarkMatcher> {
    if tags == &*BASE_LITERAL_PAIRS {
        return Arc::clone(&LITERAL_UNMARK);
    }
    {
        let cache = UNMARK_MATCHER_CACHE.read().unwrap_or_else(|p| p.into_inner());
        if let Some(hit) = cache.get(tags) {
            return Arc::clone(hit);
        }
    }
    let compiled = Arc::new(unmark_matcher(tags));
    let mut cache = UNMARK_MATCHER_CACHE.write().unwrap_or_else(|p| p.into_inner());
    if let Some(hit) = cache.get(tags) {
        return Arc::clone(hit);
    }
    if cache.len() >= MATCHER_CACHE_CAP {
        cache.clear();
    }
    cache.insert(tags.to_vec(), Arc::clone(&compiled));
    compiled
}

