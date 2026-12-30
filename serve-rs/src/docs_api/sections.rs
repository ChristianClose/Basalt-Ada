#[allow(unused_imports)]
use super::*;

pub const TOP: usize = 8;
/// Characters of each snippet.
pub const SNIPPET: usize = 300;
/// Characters of one read before truncation.
pub const READ_CAP: usize = 16000;
/// Web-only directories, never listed.
pub const SKIP: [&str; 3] = ["community", "img", "assets"];
/// Pages that rank after every other hit.
pub const LOW: [&str; 4] = ["changelog/", "architecture/", "precision/", "ci/"];

pub(super) const HAY: u32 = 1;
pub(super) const FILE: u32 = 2;
/// Heading and file-name hit weights by bitmask.
pub(super) const BONUS: [u32; 4] = [0, 6, 3, 9];

/// Filler words dropped from a query (all kept if nothing else is left).
pub(super) const STOP: [&str; 41] = [
    "a", "an", "and", "are", "as", "at", "be", "can", "could", "do", "does", "for", "from", "how", "i", "in", "is",
    "it", "me", "my", "of", "on", "or", "should", "the", "this", "to", "what", "whats", "when", "where", "which",
    "who", "why", "will", "with", "you", "your", "about", "tell", "explain",
];

pub(super) static HEADING_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$").unwrap());
pub(super) static FENCE_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^[ \t]*(```|~~~)").unwrap());
pub(super) static TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[\w-]+").unwrap());
pub(super) static WS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\s+").unwrap());
pub(super) static SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^\w-]+").unwrap());

/// A docs error carrying its HTTP status. Python's `DocsError(status, message)`.
#[derive(Debug, Clone, PartialEq)]
pub struct DocsError {
    pub status: u16,
    pub message: String,
}

impl DocsError {
    pub(super) fn new(status: u16, message: impl Into<String>) -> Self {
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
pub(super) fn stem(w: &str) -> String {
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
pub(super) fn snippet(body: &str, terms: &[String]) -> String {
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
pub(super) fn read_text_lossy(path: &Path) -> String {
    std::fs::read(path)
        .map(|bytes| String::from_utf8_lossy(&bytes).to_string())
        .unwrap_or_default()
}

/// `Path.resolve()` without the strictness: canonicalise when the path exists, otherwise normalise `.`/`..` lexically.
pub(super) fn resolve_lenient(p: &Path) -> PathBuf {
    p.canonicalize().unwrap_or_else(|_| lexical_normalize(p))
}

pub(super) fn lexical_normalize(p: &Path) -> PathBuf {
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
pub(super) fn files(base: &Path) -> Vec<(String, PathBuf, i64)> {
    let mut out = Vec::new();
    walk(base, String::new(), true, &mut out);
    out
}

pub(super) fn walk(dir: &Path, prefix: String, top: bool, out: &mut Vec<(String, PathBuf, i64)>) {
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
