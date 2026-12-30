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
#[path = "../test/test_docs_api.rs"]
mod tests;
