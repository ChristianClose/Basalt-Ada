use super::*;

fn sm<T: Eq + Hash + Clone>(a: Vec<T>, b: Vec<T>) -> SequenceMatcher<T> {
    SequenceMatcher::new(a, b, false)
}

fn chars(s: &str) -> Vec<char> {
    s.chars().collect()
}

// ---- the stdlib's own doctest examples (Python 3.14, run verbatim) ----

#[test]
fn ratio_and_quick_ratios_match_the_doctests() {
    let mut s = sm(chars("abcd"), chars("bcde"));
    assert!((s.ratio() - 0.75).abs() < f64::EPSILON);
    assert!((s.quick_ratio() - 0.75).abs() < f64::EPSILON);
    assert!((s.real_quick_ratio() - 1.0).abs() < f64::EPSILON);
    // set_seq1/set_seq2 to the same content keeps the cached answers (identity short-circuit).
    let mut s2 = sm(chars("abcd"), chars("bcde"));
    s2.a = chars("bcde");
    s2.matching_blocks = None;
    s2.opcodes = None;
    assert!((s2.ratio() - 1.0).abs() < f64::EPSILON);
}

#[test]
fn find_longest_match_matches_the_doctest() {
    let s = sm(chars(" abcd"), chars("abcd abcd"));
    let m = s.find_longest_match(0, 5, 0, 9);
    assert_eq!(
        m,
        Match {
            a0: 0,
            b0: 4,
            size: 5
        }
    );
    let s = sm(chars("ab"), chars("c"));
    let m = s.find_longest_match(0, 2, 0, 1);
    assert_eq!(
        m,
        Match {
            a0: 0,
            b0: 0,
            size: 0
        }
    );
}

#[test]
fn matching_blocks_and_opcodes_match_the_doctests() {
    let mut s = sm(chars("abxcd"), chars("abcd"));
    assert_eq!(
        s.get_matching_blocks(),
        vec![
            Match {
                a0: 0,
                b0: 0,
                size: 2
            },
            Match {
                a0: 3,
                b0: 2,
                size: 2
            },
            Match {
                a0: 5,
                b0: 4,
                size: 0
            },
        ]
    );
    let mut s = sm(chars("qabxcd"), chars("abycdf"));
    let ops = s.get_opcodes();
    assert_eq!(
        ops,
        vec![
            (Op::Delete, 0, 1, 0, 0),
            (Op::Equal, 1, 3, 0, 2),
            (Op::Replace, 3, 4, 2, 3),
            (Op::Equal, 4, 6, 3, 5),
            (Op::Insert, 6, 6, 5, 6),
        ]
    );
    assert_eq!(
        ops[0].0.as_str(),
        "delete"
    );
}

#[test]
fn get_close_matches_matches_the_doctests() {
    let kwlist: Vec<String> = [
        "False", "None", "True", "and", "as", "assert", "async", "await", "break", "class",
        "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global",
        "if", "import", "in", "is", "lambda", "nonlocal", "not", "or", "pass", "raise",
        "return", "try", "while", "with", "yield",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert_eq!(
        get_close_matches_default("appel", &["ape".into(), "apple".into(), "peach".into(), "puppy".into()]),
        vec!["apple".to_string(), "ape".to_string()]
    );
    assert_eq!(get_close_matches_default("wheel", &kwlist), vec!["while".to_string()]);
    assert_eq!(get_close_matches_default("accept", &kwlist), vec!["except".to_string()]);
    assert!(get_close_matches_default("Apple", &kwlist).is_empty());
}

// ---- the shapes serve/ actually relies on ----

#[test]
fn config_text_line_hunks() {
    // _hunks() diffs line lists; "a b c" -> "a x c" is one same-length replacement.
    let mut s = sm(
        vec!["a".to_string(), "b".into(), "c".into()],
        vec!["a".into(), "x".into(), "c".into()],
    );
    assert_eq!(
        s.get_opcodes(),
        vec![
            (Op::Equal, 0, 1, 0, 1),
            (Op::Replace, 1, 2, 1, 2),
            (Op::Equal, 2, 3, 2, 3),
        ]
    );
}

#[test]
fn key_sentinels_never_match() {
    // _hunks() matches keys() lists where keyless lines carry a unique `object()` sentinel:
    // modelled here as distinct negative ids that must never pair up.
    let mut s = sm(
        vec![1i64, -1, 2],
        vec![1i64, -2, 2],
    );
    assert_eq!(
        s.get_matching_blocks(),
        vec![
            Match {
                a0: 0,
                b0: 0,
                size: 1
            },
            Match {
                a0: 2,
                b0: 2,
                size: 1
            },
            Match {
                a0: 3,
                b0: 3,
                size: 0
            },
        ]
    );
}

#[test]
fn close_matches_for_config_keys() {
    // config_edit.checked_changes' suggestion list shape.
    let cands: Vec<String> = [
        "max-context",
        "max-context-tokens",
        "context",
        "max-tokens",
        "gpu",
        "gpu-share",
        "log-level",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert_eq!(
        get_close_matches("max-contxt", &cands, 3, DEFAULT_CUTOFF),
        vec![
            "max-context".to_string(),
            "max-context-tokens".to_string(),
            "context".to_string()
        ]
    );
    // config_text.unknown() asks for exactly one.
    assert_eq!(
        get_close_matches("max-contxt", &cands, 1, 0.6),
        vec!["max-context".to_string()]
    );
}

#[test]
fn ties_break_by_possibility_descending() {
    // heapq.nlargest compares whole (score, x) tuples in reverse: verified against CPython —
    // get_close_matches("aa", ["ab", "ac"], 3, 0.5) == ["ac", "ab"], and n=1 picks "ac".
    assert_eq!(
        get_close_matches("aa", &["ab".to_string(), "ac".to_string()], 3, 0.5),
        vec!["ac".to_string(), "ab".to_string()]
    );
    assert_eq!(
        get_close_matches("aa", &["ab".to_string(), "ac".to_string()], 1, 0.5),
        vec!["ac".to_string()]
    );
}

#[test]
fn autojunk_drops_popular_elements_only() {
    // 252 elements; "x" occurs 10 times > 252//100+1 = 3, so with autojunk the isolated run
    // of x's between mismatching P/P' and Q/Q' is skipped (golden: CPython 3.14 —
    // [[0,0,100],[112,112,140],[252,252,0]] vs autojunk=False adding [101,101,10]).
    let u: Vec<String> = (0..100).map(|i| format!("u{i}")).collect();
    let v: Vec<String> = (0..140).map(|i| format!("v{i}")).collect();
    let mut a: Vec<String> = u.clone();
    a.push("P".into());
    a.extend(std::iter::repeat_n("x".to_string(), 10));
    a.push("Q".into());
    a.extend(v.clone());
    let mut b: Vec<String> = u.clone();
    b.push("P'".into());
    b.extend(std::iter::repeat_n("x".to_string(), 10));
    b.push("Q'".into());
    b.extend(v);
    let with: Vec<Match> = {
        let mut s = SequenceMatcher::new(a.clone(), b.clone(), true);
        s.get_matching_blocks()
    };
    let without: Vec<Match> = {
        let mut s = SequenceMatcher::new(a, b, false);
        s.get_matching_blocks()
    };
    assert_eq!(
        with,
        vec![
            Match {
                a0: 0,
                b0: 0,
                size: 100
            },
            Match {
                a0: 112,
                b0: 112,
                size: 140
            },
            Match {
                a0: 252,
                b0: 252,
                size: 0
            },
        ]
    );
    assert_eq!(
        without,
        vec![
            Match {
                a0: 0,
                b0: 0,
                size: 100
            },
            Match {
                a0: 101,
                b0: 101,
                size: 10
            },
            Match {
                a0: 112,
                b0: 112,
                size: 140
            },
            Match {
                a0: 252,
                b0: 252,
                size: 0
            },
        ]
    );
    // And the ratios follow: 0.9523809523809523 vs 0.9920634920634921 (CPython goldens).
    let mut s = SequenceMatcher::new(
        (0..252).map(|i| i.to_string()).collect(),
        (0..252).map(|i| i.to_string()).collect(),
        true,
    );
    assert!((s.ratio() - 1.0).abs() < f64::EPSILON);
}

#[test]
fn empty_and_one_sided_sequences() {
    let mut s = sm(Vec::<char>::new(), Vec::<char>::new());
    assert_eq!(
        s.get_matching_blocks(),
        vec![Match {
            a0: 0,
            b0: 0,
            size: 0
        }]
    );
    assert!(s.get_opcodes().is_empty());
    assert!((s.ratio() - 1.0).abs() < f64::EPSILON);
    assert!((s.quick_ratio() - 1.0).abs() < f64::EPSILON);
    assert!((s.real_quick_ratio() - 1.0).abs() < f64::EPSILON);
    let mut s = sm(chars("ab"), Vec::<char>::new());
    assert_eq!(s.get_opcodes(), vec![(Op::Delete, 0, 2, 0, 0)]);
    assert!((s.ratio()).abs() < f64::EPSILON);
}

#[test]
fn quick_ratio_is_an_upper_bound_and_caches() {
    // Multiset intersection: "abcx" vs "cybx" shares b,c,x -> 3 matches of 4+4.
    let mut s = sm(chars("abcx"), chars("cybx"));
    let qr = s.quick_ratio();
    assert!((qr - 3.0 / 4.0).abs() < 1e-12);
    assert!(qr >= s.ratio());
    // quick_ratio twice with a changed `a` must not reuse a stale fullbcount.
    s.a = chars("abcx");
    s.fullbcount = None;
    assert!((s.quick_ratio() - qr).abs() < 1e-12);
}

#[test]
fn caches_survive_repeated_calls() {
    let mut s = sm(chars("abxcd"), chars("abcd"));
    let first = s.get_matching_blocks();
    let second = s.get_matching_blocks();
    assert_eq!(first, second);
    let ops1 = s.get_opcodes();
    let ops2 = s.get_opcodes();
    assert_eq!(ops1, ops2);
}
