#[allow(unused_imports)]
use super::*;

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

pub(super) fn build_index(file_list: &[(String, PathBuf, i64)]) -> IndexData {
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

pub(super) struct IndexState {
    pub(super) stamp: Option<Vec<(PathBuf, i64)>>,
    pub(super) index: Option<Arc<IndexData>>,
}

/// The docs index: builds the BM25 index on first use and rebuilds it when the file set or an mtime changes.
pub struct DocsIndex {
    pub(super) base: PathBuf,
    pub(super) state: Mutex<IndexState>,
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
    pub(super) fn load(&self) -> Result<Arc<IndexData>, DocsError> {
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
