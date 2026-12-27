//! Port of `serve/docs_api.py` — the `docs/` tree as a read-only API for the console chat's tools: a section index, a
//! search over it and a page or section read. The directory is `ROOT/docs` (`config::root()/docs`); `community`, `img`
//! and `assets` are web-only and never listed.
//!
//! Search is forgiving: filler words are dropped, a word matches its plural and `-ing`/`-ed` forms, and a section needs
//! only one of the words. Sections rank by BM25: a word found in most sections weighs little, a rare one a lot, a
//! heading or file-name hit counts extra, and `changelog`/`architecture`/`precision`/`ci` pages rank after every other
//! hit.
//!
//! Deviations from Python (documented per the project convention):
//! * `DocsError(status, message)` becomes a plain struct; the handler turns `status` into the HTTP code.
//! * `threading.Lock` -> `std::sync::Mutex`; the cached index is an `Arc` so `load` hands out a cheap clone instead of
//!   borrowing through the guard (Python returns the tuple out from under the lock).
//! * `Path.read_text(errors="replace")` -> `fs::read` + `String::from_utf8_lossy` (same U+FFFD substitution); a file
//!   that cannot be read yields empty text instead of raising (the walk already proved it is a file).
//! * `Path.resolve()` (non-strict) -> `canonicalize` with a lexical `..`/`.` normalisation fallback for paths that do
//!   not exist yet; `(base / path)` honours an absolute `path` exactly as Python's `/` does.
//! * `heapq.nsmallest(TOP, scored)` -> a stable `sort_by` on the same tuple then `truncate(TOP)` (the sort key,
//!   including the section index tiebreak, is identical, so the chosen top-N is identical).
//! The routes that serve `INDEX` — handler.py's `_salty` `/api/docs/search` and `/api/docs/read` —
//! are wired live in `main.rs` (`docs_search`/`docs_read`); the settings view that shares `_salty`
//! (`/api/salty/config`) lands with the server's start-up state.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::SystemTime;

use regex::Regex;

/// Sections a search returns.
pub const TOP: usize = 8;
/// Characters of each snippet.
pub const SNIPPET: usize = 300;
/// Characters of one read before truncation.
pub const READ_CAP: usize = 16000;
/// Web-only directories, never listed.
pub const SKIP: [&str; 3] = ["community", "img", "assets"];
/// Pages that rank after every other hit.
pub const LOW: [&str; 4] = ["changelog/", "architecture/", "precision/", "ci/"];

const HAY: u32 = 1;
const FILE: u32 = 2;
/// Heading and file-name hit weights by bitmask.
const BONUS: [u32; 4] = [0, 6, 3, 9];

/// Filler words dropped from a query (all kept if nothing else is left).
const STOP: [&str; 41] = [
    "a", "an", "and", "are", "as", "at", "be", "can", "could", "do", "does", "for", "from", "how", "i", "in", "is",
    "it", "me", "my", "of", "on", "or", "should", "the", "this", "to", "what", "whats", "when", "where", "which",
    "who", "why", "will", "with", "you", "your", "about", "tell", "explain",
];

static HEADING_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$").unwrap());
static FENCE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[ \t]*(```|~~~)").unwrap());
static TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\w-]+").unwrap());
static WS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
static SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w-]+").unwrap());

/// A docs error carrying its HTTP status. Python's `DocsError(status, message)`.
#[derive(Debug, Clone, PartialEq)]
pub struct DocsError {
    pub status: u16,
    pub message: String,
}

impl DocsError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        DocsError {
            status,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for DocsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for DocsError {}

/// The words of a query, lower-cased and stemmed, filler words dropped (all of them kept if nothing else is left). A
/// flag like `gpu-mode` stays one word.
pub fn query_terms(query: &str) -> Vec<String> {
    let lower = query.to_lowercase();
    let words: Vec<String> = SPLIT_RE
        .split(&lower)
        .filter(|w| !w.trim_matches('-').is_empty())
        .map(|w| w.to_string())
        .collect();
    let filtered: Vec<String> = words
        .iter()
        .filter(|w| !STOP.contains(&w.as_str()))
        .cloned()
        .collect();
    let kept: Vec<String> = if filtered.is_empty() { words } else { filtered };
    // stem, then dedupe keeping first occurrence (Python's dict.fromkeys)
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for w in &kept {
        let s = stem(w);
        if seen.insert(s.clone()) {
            out.push(s);
        }
    }
    out
}

/// Strip a crude plural / progressive / past-tense suffix, keeping at least four characters of stem.
fn stem(w: &str) -> String {
    for suf in ["ing", "ies", "es", "ed", "s"] {
        if w.ends_with(suf) && w.chars().count() - suf.chars().count() >= 4 {
            return w[..w.len() - suf.len()].to_string();
        }
    }
    w.to_string()
}

/// One heading's section: `level` 0 is text before the first heading, `start`..`end` are line indices.
#[derive(Clone, Debug, PartialEq)]
pub struct Section {
    pub level: usize,
    pub heading: String,
    pub body: String,
    pub start: usize,
    pub end: usize,
}

/// Every heading's section. The body runs to the next heading of any level; `start` to `end` (lines) to the next of
/// the same or a higher one. Text before the first heading is level 0. Headings inside fenced code are not headings.
pub fn split_sections(text: &str) -> Vec<Section> {
    let norm = text.replace("\r\n", "\n");
    let lines: Vec<&str> = norm.split('\n').collect();
    // (line index, level, heading); the level-0 preamble is always the first mark.
    let mut marks: Vec<(usize, usize, String)> = vec![(0, 0, String::new())];
    let mut fence: Option<String> = None;
    for (i, line) in lines.iter().enumerate() {
        if let Some(cap) = FENCE_RE.captures(line) {
            let marker = cap.get(1).unwrap().as_str().to_string();
            if fence.as_deref() == Some(marker.as_str()) {
                fence = None; // closing the same fence
            } else if fence.is_none() {
                fence = Some(marker); // opening; a different open fence keeps the current one
            }
            continue;
        }
        if fence.is_none() {
            if let Some(cap) = HEADING_RE.captures(line) {
                let level = cap.get(1).unwrap().as_str().len(); // number of '#'
                let heading = cap.get(2).unwrap().as_str().trim().to_string();
                marks.push((i, level, heading));
            }
        }
    }
    let mut out: Vec<Section> = Vec::new();
    for (n, &(i, level, ref heading)) in marks.iter().enumerate() {
        let nxt = if n + 1 < marks.len() {
            marks[n + 1].0
        } else {
            lines.len()
        };
        // end: the next mark of the same or a higher level, else the end of the file.
        let end = if level != 0 {
            marks[n + 1..]
                .iter()
                .find(|&&(_, lv, _)| lv <= level)
                .map(|&(j, _, _)| j)
                .unwrap_or(lines.len())
        } else {
            nxt
        };
        let body_start = i + if level != 0 { 1 } else { 0 };
        let body = lines[body_start..nxt].join("\n");
        out.push(Section {
            level,
            heading: heading.clone(),
            body: body.trim().to_string(),
            start: i,
            end,
        });
    }
    // drop an empty preamble and any empty bodyless heading
    out.retain(|s| s.level != 0 || !s.body.is_empty());
    out
}

/// A short window of `body` around the first matched term, trimmed to word boundaries.
fn snippet(body: &str, terms: &[String]) -> String {
    let flat_str = WS_RE.replace_all(body, " ").trim().to_string();
    let low_str = flat_str.to_lowercase();
    let mut at: Option<usize> = None;
    for t in terms {
        if let Some(byte_pos) = low_str.find(t.as_str()) {
            let char_pos = low_str[..byte_pos].chars().count();
            at = Some(at.map_or(char_pos, |m: usize| m.min(char_pos)));
        }
    }
    let at = at.unwrap_or(0);
    let flat: Vec<char> = flat_str.chars().collect();
    let mut start = at.saturating_sub(SNIPPET / 3);
    if start > 0 {
        // back up to the start of the word (Python's flat.rfind(" ", 0, start) + 1)
        start = flat[..start].iter().rposition(|&c| c == ' ').map_or(0, |p| p + 1);
    }
    let end = (start + SNIPPET).min(flat.len());
    let cut: String = flat[start..end].iter().collect();
    let mut out = String::new();
    if start > 0 {
        out.push_str("...");
    }
    out.push_str(&cut);
    if start + SNIPPET < flat.len() {
        out.push_str("...");
    }
    out
}

/// Read a file as UTF-8, replacing invalid sequences (Python's `errors="replace"`). Unreadable -> empty.
fn read_text_lossy(path: &Path) -> String {
    std::fs::read(path)
        .map(|bytes| String::from_utf8_lossy(&bytes).to_string())
        .unwrap_or_default()
}

/// `Path.resolve()` without the strictness: canonicalise when the path exists, otherwise normalise `.`/`..` lexically.
fn resolve_lenient(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| lexical_normalize(p))
}

fn lexical_normalize(p: &Path) -> PathBuf {
    let mut comps: Vec<String> = Vec::new();
    let mut absolute = false;
    for comp in p.components() {
        match comp {
            Component::RootDir => absolute = true,
            Component::CurDir => {}
            Component::ParentDir => {
                match comps.last() {
                    Some(last) if last != ".." => {
                        comps.pop();
                    }
                    _ => {
                        if !absolute {
                            comps.push("..".to_string());
                        }
                        // an absolute path cannot climb above the root
                    }
                }
            }
            Component::Normal(s) => comps.push(s.to_string_lossy().to_string()),
            Component::Prefix(_) => {}
        }
    }
    let joined = comps.join("/");
    if absolute {
        PathBuf::from(format!("/{}", joined))
    } else {
        PathBuf::from(joined)
    }
}

/// The `.md` files under `base` as `(relative path, absolute path, mtime nanos)`, depth-first sorted by name, with the
/// web-only `SKIP` directories omitted at the top level.
fn files(base: &Path) -> Vec<(String, PathBuf, i64)> {
    let mut out = Vec::new();
    walk(base, String::new(), true, &mut out);
    out
}

fn walk(dir: &Path, prefix: String, top: bool, out: &mut Vec<(String, PathBuf, i64)>) {
    let rd = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return,
    };
    let mut entries: Vec<std::fs::DirEntry> = rd.filter_map(|e| e.ok()).collect();
    entries.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    for e in entries {
        let name = e.file_name().to_string_lossy().to_string();
        let path = e.path();
        // is_dir WITHOUT following symlinks (Python's e.is_dir(follow_symlinks=False))
        let is_dir_nofollow = std::fs::symlink_metadata(&path).map(|m| m.is_dir()).unwrap_or(false);
        if is_dir_nofollow {
            if top && SKIP.contains(&name.as_str()) {
                continue;
            }
            let mut child_prefix = prefix.clone();
            child_prefix.push_str(&name);
            child_prefix.push('/');
            walk(&path, child_prefix, false, out);
        } else if name.ends_with(".md") {
            // is_file() FOLLOWS symlinks (Python's e.is_file())
            if let Ok(m) = std::fs::metadata(&path) {
                if m.is_file() {
                    let mtime = m
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                        .map(|d| d.as_nanos() as i64)
                        .unwrap_or(0);
                    out.push((format!("{}{}", prefix, name), path, mtime));
                }
            }
        }
    }
}

/// One indexed section.
#[derive(Clone, Debug)]
pub struct SectionInfo {
    pub path: String,
    pub heading: String,
    pub body: String,
}

/// The built BM25 index: sections, the sorted vocabulary, per-term postings `(section, text_tf, flags)`, the length
/// norms and the per-section changelog flag.
pub struct IndexData {
    pub sections: Vec<SectionInfo>,
    pub vocab: Vec<String>,
    pub postings: Vec<Vec<(usize, u64, u32)>>,
    pub norm: Vec<f64>,
    pub changelog: Vec<bool>,
}

fn build_index(file_list: &[(String, PathBuf, i64)]) -> IndexData {
    let mut sections: Vec<SectionInfo> = Vec::new();
    let mut word_counts: Vec<usize> = Vec::new();
    let mut changelog: Vec<bool> = Vec::new();
    let mut raw_postings: BTreeMap<String, Vec<(usize, u64, u32)>> = BTreeMap::new();
    for (rel, path, _) in file_list {
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let mut title = stem.clone();
        let is_cl = rel.starts_with("changelog/");
        let rel_lower = rel.to_lowercase();
        let file_toks: HashSet<String> = TOKEN_RE
            .find_iter(&rel_lower)
            .map(|m| m.as_str().to_string())
            .collect();
        let text = read_text_lossy(path);
        for s in split_sections(&text) {
            if s.level == 1 && title == stem {
                title = s.heading.clone();
            }
            let heading = if s.heading.is_empty() {
                title.clone()
            } else {
                s.heading.clone()
            };
            let body = s.body.clone();
            let idx = sections.len();
            sections.push(SectionInfo {
                path: rel.clone(),
                heading: heading.clone(),
                body: body.clone(),
            });
            word_counts.push(body.split_whitespace().count() + 1);
            changelog.push(is_cl);
            let body_lower = body.to_lowercase();
            let mut text_counts: HashMap<String, u64> = HashMap::new();
            for m in TOKEN_RE.find_iter(&body_lower) {
                *text_counts.entry(m.as_str().to_string()).or_insert(0) += 1;
            }
            let heading_lower = heading.to_lowercase();
            let hay_toks: HashSet<String> = TOKEN_RE
                .find_iter(&heading_lower)
                .map(|m| m.as_str().to_string())
                .collect();
            for (tok, cnt) in &text_counts {
                let fl = (if hay_toks.contains(tok) { HAY } else { 0 })
                    | (if file_toks.contains(tok) { FILE } else { 0 });
                raw_postings.entry(tok.clone()).or_default().push((idx, *cnt, fl));
            }
            for tok in &hay_toks {
                if !text_counts.contains_key(tok) {
                    let fl = HAY | (if file_toks.contains(tok) { FILE } else { 0 });
                    raw_postings.entry(tok.clone()).or_default().push((idx, 0, fl));
                }
            }
            for tok in &file_toks {
                if !text_counts.contains_key(tok) && !hay_toks.contains(tok) {
                    raw_postings.entry(tok.clone()).or_default().push((idx, 0, FILE));
                }
            }
        }
    }
    let n = sections.len();
    let norm: Vec<f64> = if n == 0 {
        Vec::new()
    } else {
        let avg = word_counts.iter().sum::<usize>() as f64 / n as f64;
        word_counts
            .iter()
            .map(|&w| 1.2 * (0.7 + 0.3 * w as f64 / avg))
            .collect()
    };
    let vocab: Vec<String> = raw_postings.keys().cloned().collect();
    let postings: Vec<Vec<(usize, u64, u32)>> = raw_postings.values().cloned().collect();
    IndexData {
        sections,
        vocab,
        postings,
        norm,
        changelog,
    }
}

/// A search hit: where it is and a snippet. The fields serialise to the dict Python's `search`
/// returns, in its key order (path, heading, snippet).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct SearchHit {
    pub path: String,
    pub heading: String,
    pub snippet: String,
}

/// The result of one read. The fields serialise to the dict Python's `read` returns, in its key
/// order (path, section, content, truncated); `section` is `null` for a whole page, as `section or
/// None` is there.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ReadResult {
    pub path: String,
    pub section: Option<String>,
    pub content: String,
    pub truncated: bool,
}

struct IndexState {
    stamp: Option<Vec<(PathBuf, i64)>>,
    index: Option<Arc<IndexData>>,
}

/// The docs index: builds the BM25 index on first use and rebuilds it when the file set or an mtime changes.
pub struct DocsIndex {
    base: PathBuf,
    state: Mutex<IndexState>,
}

impl DocsIndex {
    /// `base` is `config::root()/docs` when `None` (Python's `DOCS`).
    pub fn new(base: Option<PathBuf>) -> Self {
        let base = base.unwrap_or_else(|| crate::config::root().join("docs"));
        DocsIndex {
            base,
            state: Mutex::new(IndexState {
                stamp: None,
                index: None,
            }),
        }
    }

    pub fn available(&self) -> bool {
        self.base.is_dir()
    }

    /// The built index, rebuilt when the stamp (file set + mtimes) changed. Returns a cheap `Arc` clone.
    fn load(&self) -> Result<Arc<IndexData>, DocsError> {
        if !self.available() {
            return Err(DocsError::new(503, "docs not found"));
        }
        let file_list = files(&self.base);
        let stamp: Vec<(PathBuf, i64)> = file_list.iter().map(|(_, p, m)| (p.clone(), *m)).collect();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.stamp.as_ref() != Some(&stamp) {
            let index = Arc::new(build_index(&file_list));
            state.index = Some(Arc::clone(&index));
            state.stamp = Some(stamp);
        }
        Ok(Arc::clone(state.index.as_ref().unwrap()))
    }

    /// BM25 search. An empty query is a 400; no sections or no matches is an empty list.
    pub fn search(&self, query: &str) -> Result<Vec<SearchHit>, DocsError> {
        let terms = query_terms(query);
        if terms.is_empty() {
            return Err(DocsError::new(400, "q is empty: give words to search for"));
        }
        let index = self.load()?;
        let n = index.sections.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let n_vocab = index.vocab.len();
        let mut scores: HashMap<usize, f64> = HashMap::new();
        for t in &terms {
            // lo = bisect_left(vocab, t)
            let lo = index.vocab.partition_point(|x| x < t);
            if lo == n_vocab || !index.vocab[lo].starts_with(t) {
                continue;
            }
            // upper = t with its last character incremented: the exclusive end of t's inflection range
            let upper = {
                let mut chars: Vec<char> = t.chars().collect();
                let last = chars.pop().unwrap();
                let next = char::from_u32(last as u32 + 1).unwrap_or(char::MAX);
                chars.push(next);
                chars.into_iter().collect::<String>()
            };
            let hi = index.vocab.partition_point(|x| x < &upper);
            // a word that continues the term with "_" is another identifier (basalt_kv_refused_total), not an inflection
            let t_char_len = t.chars().count();
            let ks: Vec<usize> = (lo..hi)
                .filter(|&k| index.vocab[k].chars().nth(t_char_len) != Some('_'))
                .collect();
            if ks.is_empty() {
                continue;
            }
            if ks.len() == 1 {
                let plist = &index.postings[ks[0]];
                let df = plist.len();
                let idf_t = (1.0 + (n as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln();
                for &(idx, text_tf, fl) in plist {
                    let tf = text_tf as f64 + BONUS[fl as usize] as f64;
                    let contrib = idf_t * tf * 2.2 / (tf + index.norm[idx]);
                    *scores.entry(idx).or_insert(0.0) += contrib;
                }
            } else {
                let mut term_text: HashMap<usize, u64> = HashMap::new();
                let mut term_flags: HashMap<usize, u32> = HashMap::new();
                for &k in &ks {
                    for &(idx, text_tf, fl) in &index.postings[k] {
                        *term_text.entry(idx).or_insert(0) += text_tf;
                        if fl != 0 {
                            *term_flags.entry(idx).or_insert(0) |= fl;
                        }
                    }
                }
                let df = term_text.len();
                let idf_t = (1.0 + (n as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln();
                for (&idx, &text_tf) in &term_text {
                    let tf = text_tf as f64 + BONUS[term_flags.get(&idx).copied().unwrap_or(0) as usize] as f64;
                    let contrib = idf_t * tf * 2.2 / (tf + index.norm[idx]);
                    *scores.entry(idx).or_insert(0.0) += contrib;
                }
            }
        }
        if scores.is_empty() {
            return Ok(Vec::new());
        }
        // rank key: (low-page flag, -score with changelogs halved, path, heading, section index)
        let mut scored: Vec<(bool, f64, String, String, usize)> = scores
            .iter()
            .map(|(&idx, &score)| {
                let low = LOW.iter().any(|p| index.sections[idx].path.starts_with(p));
                let eff = if index.changelog[idx] { score * 0.5 } else { score };
                (
                    low,
                    -eff,
                    index.sections[idx].path.clone(),
                    index.sections[idx].heading.clone(),
                    idx,
                )
            })
            .collect();
        scored.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .then(a.2.cmp(&b.2))
                .then(a.3.cmp(&b.3))
                .then(a.4.cmp(&b.4))
        });
        scored.truncate(TOP);
        Ok(scored
            .iter()
            .map(|&(_, _, _, _, idx)| SearchHit {
                path: index.sections[idx].path.clone(),
                heading: index.sections[idx].heading.clone(),
                snippet: snippet(&index.sections[idx].body, &terms),
            })
            .collect())
    }

    /// Read one page, or one section of it. `section` matches a heading case-insensitively, ignoring any leading `#`.
    pub fn read(&self, path: &str, section: Option<&str>) -> Result<ReadResult, DocsError> {
        if !self.available() {
            return Err(DocsError::new(503, "docs not found"));
        }
        let bad = || DocsError::new(400, "path must be a .md file under docs/");
        let base = resolve_lenient(&self.base);
        if path.is_empty() || path.contains('\0') || !path.ends_with(".md") {
            return Err(bad());
        }
        // (base / path): an absolute path replaces the base, exactly as Python's `/` does.
        let joined = if Path::new(path).is_absolute() {
            PathBuf::from(path)
        } else {
            base.join(path)
        };
        let target = resolve_lenient(&joined);
        if !target.starts_with(&base) {
            return Err(bad());
        }
        let is_file = std::fs::metadata(&target).map(|m| m.is_file()).unwrap_or(false);
        if !is_file {
            return Err(bad());
        }
        let rel_path = target.strip_prefix(&base).map_err(|_| bad())?;
        let rel_str = rel_path.to_string_lossy().to_string();
        let first = rel_path
            .components()
            .next()
            .and_then(|c| c.as_os_str().to_str())
            .unwrap_or("");
        if SKIP.contains(&first) {
            return Err(bad());
        }
        let mut text = read_text_lossy(&target).replace("\r\n", "\n");
        let section_out = section.map(|s| s.to_string()).filter(|s| !s.is_empty());
        if let Some(section) = section_out.as_deref() {
            let lines: Vec<&str> = text.split('\n').collect();
            let want = section.trim().trim_start_matches('#').trim().to_lowercase();
            let secs = split_sections(&text);
            let heads: Vec<&Section> = secs.iter().filter(|s| s.level != 0).collect();
            let hit = match heads.iter().find(|s| s.heading.to_lowercase() == want) {
                Some(h) => *h,
                None => {
                    let names: Vec<String> = heads.iter().take(40).map(|s| s.heading.clone()).collect();
                    return Err(DocsError::new(
                        404,
                        format!("no section '{}' in {}; its headings: {}", section, rel_str, names.join("; ")),
                    ));
                }
            };
            text = lines[hit.start..hit.end].join("\n").trim().to_string();
        }
        let truncated = text.chars().count() > READ_CAP;
        if truncated {
            let head: String = text.chars().take(READ_CAP).collect();
            text = format!(
                "{}\n\n[truncated at {} characters; ask for a section to read the rest]",
                head, READ_CAP
            );
        }
        Ok(ReadResult {
            path: rel_str,
            section: section_out,
            content: text,
            truncated,
        })
    }
}

/// The process-wide index over the real `docs/` tree (Python's `INDEX = DocsIndex()`).
pub static INDEX: LazyLock<DocsIndex> = LazyLock::new(|| DocsIndex::new(None));

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::io::Write;
    use std::time::{Duration, UNIX_EPOCH};

    const DOC: &str = "# Title\nintro words\n\n## Alpha\nalpha body zebra\n\n### Deep\ndeep body\n\n## Beta\nbeta body\n\n```\n# not a heading\n```\n";

    /// A fresh temp directory, unique per call so parallel tests do not collide.
    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("docs_api_{}_{}_{}", std::process::id(), nanos, name));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_file(path: &Path, content: &str) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        File::create(path).unwrap().write_all(content.as_bytes()).unwrap();
    }

    /// Bump a file's mtime by `secs`, the way the tests force a stamp change (Python's os.utime).
    fn bump_mtime(path: &Path, secs: u64) {
        let cur = std::fs::metadata(path).unwrap().modified().unwrap();
        let times = std::fs::FileTimes::new().set_modified(cur + Duration::from_secs(secs));
        File::options().write(true).open(path).unwrap().set_times(times).unwrap();
    }

    /// Count non-overlapping occurrences of `term` in `hay` matching Python's `(?<![\w-])term(?!_)`: not preceded by a
    /// word character or hyphen, and not followed by `_`. The `regex` crate has no look-around, so this is explicit.
    fn count_term(hay: &str, term: &str) -> usize {
        let hay_chars: Vec<char> = hay.chars().collect();
        let term_chars: Vec<char> = term.chars().collect();
        if term_chars.is_empty() || hay_chars.len() < term_chars.len() {
            return 0;
        }
        let mut count = 0;
        let mut i = 0;
        while i + term_chars.len() <= hay_chars.len() {
            if hay_chars[i..i + term_chars.len()] == term_chars[..] {
                let prev = if i == 0 { None } else { Some(hay_chars[i - 1]) };
                let preceded_ok =
                    prev.map_or(true, |c| !(c.is_alphanumeric() || c == '_' || c == '-'));
                let next = hay_chars.get(i + term_chars.len()).copied();
                let followed_ok = next.map_or(true, |c| c != '_');
                if preceded_ok && followed_ok {
                    count += 1;
                    i += term_chars.len();
                    continue;
                }
            }
            i += 1;
        }
        count
    }

    /// Brute-force regex BM25 reference (Python's `_reference_search`), used to prove the postings-based search agrees.
    /// Sections are gathered with the same `files` walk so section order matches the index under test.
    #[derive(Clone)]
    struct RefSection {
        path: String,
        heading: String,
        body: String,
        hay: String,
        text: String,
        file: String,
        words: usize,
    }

    fn reference_search(base: &Path, query: &str) -> Result<Vec<SearchHit>, DocsError> {
        let terms = query_terms(query);
        if terms.is_empty() {
            return Err(DocsError::new(400, "q is empty: give words to search for"));
        }
        let mut sections: Vec<RefSection> = Vec::new();
        for (rel, path, _) in files(base) {
            let stem = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            let mut title = stem.clone();
            let text = read_text_lossy(&path);
            for s in split_sections(&text) {
                if s.level == 1 && title == stem {
                    title = s.heading.clone();
                }
                let heading = if s.heading.is_empty() {
                    title.clone()
                } else {
                    s.heading.clone()
                };
                sections.push(RefSection {
                    path: rel.clone(),
                    heading: heading.clone(),
                    body: s.body.clone(),
                    hay: heading.to_lowercase(),
                    text: s.body.to_lowercase(),
                    file: rel.to_lowercase(),
                    words: s.body.split_whitespace().count() + 1,
                });
            }
        }
        let n = sections.len();
        let avg = sections.iter().map(|s| s.words as f64).sum::<f64>() / n.max(1) as f64;
        let idf: Vec<f64> = terms
            .iter()
            .map(|t| {
                let df = sections
                    .iter()
                    .filter(|s| {
                        count_term(&s.hay, t) > 0 || count_term(&s.text, t) > 0 || count_term(&s.file, t) > 0
                    })
                    .count();
                (1.0 + (n as f64 - df as f64 + 0.5) / (df as f64 + 0.5)).ln()
            })
            .collect();
        let mut scored: Vec<(bool, f64, String, String, RefSection)> = Vec::new();
        for s in &sections {
            let mut score = 0.0f64;
            for (ti, t) in terms.iter().enumerate() {
                let tf = count_term(&s.text, t)
                    + 6 * (count_term(&s.hay, t) > 0) as usize
                    + 3 * (count_term(&s.file, t) > 0) as usize;
                if tf == 0 {
                    continue;
                }
                score += idf[ti] * tf as f64 * 2.2
                    / (tf as f64 + 1.2 * (0.7 + 0.3 * s.words as f64 / avg));
            }
            if s.path.starts_with("changelog/") {
                score *= 0.5;
            }
            if score != 0.0 {
                let low = LOW.iter().any(|p| s.path.starts_with(p));
                scored.push((low, -score, s.path.clone(), s.heading.clone(), s.clone()));
            }
        }
        scored.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                .then(a.2.cmp(&b.2))
                .then(a.3.cmp(&b.3))
        });
        scored.truncate(TOP);
        Ok(scored
            .iter()
            .map(|(_, _, _, _, s)| SearchHit {
                path: s.path.clone(),
                heading: s.heading.clone(),
                snippet: snippet(&s.body, &terms),
            })
            .collect())
    }

    /// The `Index.setUp` tree: a.md (DOC), sub/b.md, community/c.md, and a link.md symlink escaping the tree.
    fn setup_index_tree(root: &Path) -> PathBuf {
        let base = root.join("docs");
        std::fs::create_dir_all(base.join("community")).unwrap();
        std::fs::create_dir_all(base.join("sub")).unwrap();
        write_file(&base.join("a.md"), DOC);
        write_file(&base.join("sub/b.md"), "# Other\n\nzebra zebra\n");
        write_file(&base.join("community/c.md"), "# Hidden\nzebra\n");
        write_file(&root.join("secret.md"), "# Secret\n");
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join("secret.md"), base.join("link.md")).unwrap();
        base
    }

    mod sections {
        use super::*;

        #[test]
        fn test_split_and_fences() {
            let s = split_sections(DOC);
            let headings: Vec<&str> = s.iter().map(|x| x.heading.as_str()).collect();
            assert_eq!(headings, ["Title", "Alpha", "Deep", "Beta"]);
            let levels: Vec<usize> = s.iter().map(|x| x.level).collect();
            assert_eq!(levels, [1, 2, 3, 2]);
            assert!(s[3].body.contains("not a heading"));
        }
    }

    mod index {
        use super::*;

        #[test]
        fn test_search_ranks_by_words_matched_and_heading_weight() {
            let root = temp_dir("rank");
            let base = setup_index_tree(&root);
            let idx = DocsIndex::new(Some(base.clone()));
            let r = idx.search("alpha zebra").unwrap();
            assert_eq!((r[0].path.as_str(), r[0].heading.as_str()), ("a.md", "Alpha"));
            assert!(r
                .iter()
                .any(|x| x.path == "sub/b.md" && x.heading == "Other"));
            assert_eq!(idx.search("ZEBRA").unwrap(), idx.search("zebra").unwrap());
            assert!(!idx
                .search("zebra")
                .unwrap()
                .iter()
                .any(|x| x.path == "community/c.md"));
            assert_eq!(idx.search("alpha").unwrap()[0].heading, "Alpha");
            let e = idx.search("  ").unwrap_err();
            assert_eq!(e.status, 400);
            let _ = std::fs::remove_dir_all(&root);
        }

        #[test]
        fn test_forgiving_query() {
            assert_eq!(
                query_terms("What is the zebras overview?"),
                ["zebra", "overview"]
            );
            assert_eq!(query_terms("what is"), ["what", "is"]);
            assert_eq!(query_terms("gpu-mode peer"), ["gpu-mode", "peer"]);
            let root = temp_dir("forgive");
            let base = setup_index_tree(&root);
            let idx = DocsIndex::new(Some(base));
            assert_eq!(idx.search("whats a zebras").unwrap()[0].path, "sub/b.md");
            let _ = std::fs::remove_dir_all(&root);
        }

        #[test]
        fn test_index_follows_mtime() {
            let root = temp_dir("mtime");
            let base = setup_index_tree(&root);
            let idx = DocsIndex::new(Some(base.clone()));
            assert!(idx.search("gamma").unwrap().is_empty());
            let p = base.join("a.md");
            write_file(&p, &(DOC.to_string() + "\n## Gamma\nwords\n"));
            bump_mtime(&p, 5);
            assert_eq!(idx.search("gamma").unwrap()[0].heading, "Gamma");
            let _ = std::fs::remove_dir_all(&root);
        }

        #[test]
        fn test_read_page_and_section() {
            let root = temp_dir("read");
            let base = setup_index_tree(&root);
            let idx = DocsIndex::new(Some(base));
            assert_eq!(idx.read("a.md", None).unwrap().content, DOC);
            let r = idx.read("a.md", Some("alpha")).unwrap().content;
            assert!(r.starts_with("## Alpha") && r.contains("### Deep") && r.contains("deep body") && !r.contains("Beta"));
            assert_eq!(idx.read("a.md", Some("## DEEP")).unwrap().content.trim(), "### Deep\ndeep body");
            let e = idx.read("a.md", Some("nope")).unwrap_err();
            assert_eq!(e.status, 404);
            let _ = std::fs::remove_dir_all(&root);
        }

        #[test]
        fn test_read_refuses() {
            let root = temp_dir("refuse");
            let base = setup_index_tree(&root);
            let idx = DocsIndex::new(Some(base));
            for bad in [
                "../secret.md",
                "/etc/passwd",
                "a.txt",
                "",
                "link.md",
                "sub/../../secret.md",
                "community/c.md",
                "nope.md",
                "a.md\0.md",
            ] {
                let e = idx.read(bad, None).unwrap_err();
                assert_eq!(e.status, 400, "path {:?} should be refused with 400, got {}", bad, e.status);
            }
            let _ = std::fs::remove_dir_all(&root);
        }

        #[test]
        fn test_read_cap() {
            let root = temp_dir("cap");
            let base = setup_index_tree(&root);
            write_file(&base.join("big.md"), &("# Big\n".to_string() + &"x".repeat(40000)));
            let idx = DocsIndex::new(Some(base));
            let r = idx.read("big.md", None).unwrap();
            assert!(r.truncated);
            assert!(r.content.chars().count() < READ_CAP + 200);
            assert!(r.content.contains("truncated"));
            let _ = std::fs::remove_dir_all(&root);
        }

        #[test]
        fn test_missing_docs() {
            let root = temp_dir("missing");
            let gone = DocsIndex::new(Some(root.join("nope")));
            for e in [gone.search("x").unwrap_err(), gone.read("a.md", None).unwrap_err()] {
                assert_eq!(e.status, 503);
                assert_eq!(e.message, "docs not found");
            }
            let _ = std::fs::remove_dir_all(&root);
        }

        #[test]
        fn test_empty_docs_dir() {
            let root = temp_dir("empty");
            let empty = root.join("empty_docs");
            std::fs::create_dir_all(empty.join("community")).unwrap();
            write_file(&empty.join("community/ignored.md"), "# Ignored\nalpha\n");
            let idx = DocsIndex::new(Some(empty));
            assert!(idx.search("alpha").unwrap().is_empty());
            assert_eq!(idx.search("---").unwrap_err().status, 400);
            let _ = std::fs::remove_dir_all(&root);
        }

        #[test]
        fn test_bm25_equivalence_and_invalidation() {
            let root = temp_dir("equiv");
            let r = &root;
            for sub in ["community", "img", "assets", "changelog", "sub/community", "sub/changelog", "dir.md"] {
                std::fs::create_dir_all(r.join(sub)).unwrap();
            }
            write_file(&r.join("community/skip.md"), "# Skip\npeer caching --gpu-mode\n");
            write_file(&r.join("img/skip.md"), "# Skip\npeer\n");
            write_file(&r.join("assets/skip.md"), "# Skip\npeer\n");
            write_file(&r.join("community.md"), "# Community guide\npeer guide for community runs\n");
            write_file(&r.join("sub/community/nested.md"), "# Nested\npeer nested community note\n");
            write_file(&r.join("dir.md/inside.md"), "# Inside\ninside directory ending with md\n");
            write_file(
                &r.join("cache-guide.md"),
                "# Caching Options\ncaches cacheable cached --gpu-mode ---gpu-mode disk_kv_in_files _disk_kv\n\n\
                 ## BareHeading\n\n\
                 ## Duplicate\nalpha beta\n\n\
                 ## Duplicate\nalpha gamma\n",
            );
            write_file(
                &r.join("peer-mode.md"),
                "# Peer to Peer\nuse --gpu-mode peer and gpu-mode tensor with ple-io\n",
            );
            write_file(&r.join("changelog/0.7.0.md"), "# 0.7.0\npeer caching --gpu-mode disk_kv_in_files\n");
            write_file(&r.join("sub/changelog/note.md"), "# Sublog\npeer caching\n");

            let idx = DocsIndex::new(Some(r.to_path_buf()));
            let queries = [
                "peer",
                "gpu-mode",
                "--gpu-mode",
                "gpu-mode peer",
                "ple-io",
                "disk_kv",
                "disk_kv_in_files",
                "caching",
                "caches",
                "cach",
                "bareheading",
                "alpha",
                "community",
                "inside",
                "what is",
                "peer caching --gpu-mode",
                "nonexistent_term",
            ];
            for q in queries {
                assert_eq!(idx.search(q).unwrap(), reference_search(r, q).unwrap(), "initial phase, q={:?}", q);
            }

            // Add a new file.
            let added = r.join("added.md");
            write_file(&added, "# Added\nquantum_token caching peer\n");
            for q in ["quantum_token", "caching", "peer"] {
                assert_eq!(idx.search(q).unwrap(), reference_search(r, q).unwrap(), "add phase, q={:?}", q);
            }

            // Edit an existing file (bump the mtime so the stamp changes).
            write_file(&added, "# Added Updated\nrevised_token caching\n");
            bump_mtime(&added, 5);
            for q in ["quantum_token", "revised_token", "caching"] {
                assert_eq!(idx.search(q).unwrap(), reference_search(r, q).unwrap(), "edit phase, q={:?}", q);
            }

            // Delete the file.
            std::fs::remove_file(&added).unwrap();
            for q in ["revised_token", "caching", "peer"] {
                assert_eq!(idx.search(q).unwrap(), reference_search(r, q).unwrap(), "delete phase, q={:?}", q);
            }
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    mod real_docs {
        use super::*;

        #[test]
        fn test_ranking() {
            let top = |q: &str| -> Vec<(String, String)> {
                INDEX
                    .search(q)
                    .unwrap()
                    .into_iter()
                    .map(|x| (x.path, x.heading))
                    .collect()
            };
            assert!(top("peer").contains(&("configuration/gpus.md".to_string(), "Peer mode".to_string())));
            let t = top("gpu-mode peer");
            assert!(t.iter().take(3).any(|(p, _)| p == "configuration/gpus.md"));
            assert_eq!(top("kv cache fp8")[0], ("configuration/index.md".to_string(), "Context and KV cache".to_string()));
            assert_eq!(top("max-running")[0], ("configuration/index.md".to_string(), "Slots".to_string()));
            for q in ["what is Basalt", "whats basalt", "who founded basalt"] {
                assert_eq!(top(q)[0].0, "about.md", "q={:?}", q);
            }
            assert!(INDEX.search("kv").unwrap().iter().all(|x| x.snippet.chars().count() <= 310));
            assert!(!["peer", "kv", "run"].iter().any(|q| top(q).iter().any(|(p, _)| p.starts_with("community/") || p.starts_with("img/") || p.starts_with("assets/"))));
        }

        #[test]
        fn test_questions_find_their_section() {
            let asked = [
                ("Which model should I run on my card?", "models/qwen4-35b-a3b.md", "Memory and cards"),
                ("How can I tell when the model has finished loading?", "running.md", "Start-up"),
                ("Which KV format should I use for Qwen4-35B-A3B?", "models/qwen4-35b-a3b.md", "KV cache formats"),
                ("How do I turn speculative drafting off?", "configuration/index.md", "Drafting"),
                ("What settings should I use for a low-VRAM card?", "configuration/examples.md", "A low-VRAM card"),
                ("Is my decode speed normal or is something slow?", "models/", "Speed"),
            ];
            for (q, path, heading) in asked {
                let found: Vec<(String, String)> = INDEX
                    .search(q)
                    .unwrap()
                    .into_iter()
                    .map(|x| (x.path, x.heading))
                    .collect();
                if path.ends_with('/') {
                    assert!(
                        found.iter().any(|(p, h)| p.starts_with(path) && p.ends_with(".md") && h == heading),
                        "q={:?} found={:?}",
                        q,
                        found
                    );
                } else {
                    assert!(
                        found.contains(&(path.to_string(), heading.to_string())),
                        "q={:?} found={:?}",
                        q,
                        found
                    );
                }
            }
        }

        #[test]
        fn test_low_pages_rank_last() {
            let hits: Vec<bool> = INDEX
                .search("kv cache")
                .unwrap()
                .iter()
                .map(|x| LOW.iter().any(|p| x.path.starts_with(p)))
                .collect();
            let mut sorted = hits.clone();
            sorted.sort();
            assert_eq!(hits, sorted);
        }

        #[test]
        fn test_equivalence_with_reference() {
            let docs = crate::config::root().join("docs");
            let idx = DocsIndex::new(Some(docs.clone()));
            let queries = [
                "peer",
                "gpu-mode peer",
                "--kv fp8",
                "kv cache fp8",
                "max-running",
                "what is Basalt",
                "what is",
                "disk_kv_in_files",
                "ple-io",
                "changelog 0.7",
                "caching",
                "a",
                "nonexistentxyzzy",
            ];
            for q in queries {
                assert_eq!(idx.search(q).unwrap(), reference_search(&docs, q).unwrap(), "q={:?}", q);
            }
        }
    }
}