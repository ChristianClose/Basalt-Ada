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
