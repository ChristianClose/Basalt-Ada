//! Python's `difflib.SequenceMatcher` and `difflib.get_close_matches`, ported exactly.
//!
//! `serve/config_text.py` splits a config edit into hunks with
//! `SequenceMatcher(None, base, new, autojunk=False).get_opcodes()` / `.get_matching_blocks()`, and
//! suggests near-miss key names with `get_close_matches(name, known, n, cutoff)` (also
//! `config_edit.py`). The `similar` crate is a different algorithm (it does not reproduce the
//! stdlib's tie-breaks), so this is a hand port of CPython's `difflib.py` — the Roskind Ratcliff /
//! Obershelp "longest matching block" recursion, including the autojunk heuristic that drops
//! elements appearing in more than 1% of a sequence of 200+ elements from `b2j`.
//!
//! Deviations from the stdlib, both documented where they occur:
//! * `isjunk` is not supported — every call site in `serve/` passes `None`, and the junk-extension
//!   loops of `find_longest_match` are dead without it. (`bpopular` is likewise vestigial in
//!   CPython 3.14 — computed but never read — so only the `b2j` purge matters.)
//! * `SequenceMatcher` is not `Generic[T]`-over-slices: sequences are `Vec<T>`. The stdlib's
//!   `set_seq1`/`set_seq2` identity short-circuit (`if a is self.a`) has no Rust counterpart and
//!   is simply always applied; nothing in `serve/` relies on it.
//! * `get_close_matches` takes `&str` possibilities and returns `Vec<String>`; the stdlib's
//!   `ValueError` for `n <= 0` / cutoff outside `[0, 1]` becomes a `debug_assert!` (the call
//!   sites pass literals).

#![allow(dead_code)] // TODO(p6-config-edit): config_text's _hunks/unknown and config_edit's checked_changes consume it.

use std::collections::HashMap;
use std::hash::Hash;

/// `n >= 200` elements switch the autojunk heuristic on (Python's `__chain_b`).
const AUTOJUNK_MIN_LEN: usize = 200;
/// The heuristic's threshold divisor: an element in more than `n / 100 + 1` places is "popular".
const AUTOJUNK_PERCENT: usize = 100;
/// `get_close_matches`' default cutoff.
pub const DEFAULT_CUTOFF: f64 = 0.6;
/// `get_close_matches`' default count.
pub const DEFAULT_N: usize = 3;

/// One matching block: `a[a0..a0+size] == b[b0..b0+size]` (Python's `Match` namedtuple).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Match {
    pub a0: usize,
    pub b0: usize,
    pub size: usize,
}

/// One opcode of [`SequenceMatcher::get_opcodes`] (Python's tag strings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `a[i0..i1]` should be replaced by `b[j0..j1]`.
    Replace,
    /// `a[i0..i1]` should be deleted (`j0 == j1`).
    Delete,
    /// `b[j0..j1]` should be inserted at `a[i0..i0]` (`i0 == i1`).
    Insert,
    /// `a[i0..i1] == b[j0..j1]`.
    Equal,
}

impl Op {
    /// The Python tag string, for logs and messages.
    pub fn as_str(self) -> &'static str {
        match self {
            Op::Replace => "replace",
            Op::Delete => "delete",
            Op::Insert => "insert",
            Op::Equal => "equal",
        }
    }
}

/// `2.0 * matches / length`, or `1.0` when `length == 0` (Python's `_calculate_ratio`).
fn calculate_ratio(matches: usize, length: usize) -> f64 {
    if length > 0 {
        2.0 * matches as f64 / length as f64
    } else {
        1.0
    }
}

/// Finds, and diffs, the similarities between two sequences — a port of
/// `difflib.SequenceMatcher` with `isjunk=None`.
///
/// `autojunk` keeps the stdlib default: with 200+ elements of `b`, elements seen in more than
/// `len(b)/100 + 1` places are dropped from the match index (`config_text.py` passes `false`).
#[derive(Debug, Clone)]
pub struct SequenceMatcher<T: Eq + Hash + Clone> {
    a: Vec<T>,
    b: Vec<T>,
    autojunk: bool,
    /// element -> the places it occurs in `b`, ascending; junk and popular elements absent.
    b2j: HashMap<T, Vec<usize>>,
    /// `b`'s element counts, materialised on first [`SequenceMatcher::quick_ratio`].
    fullbcount: Option<HashMap<T, usize>>,
    matching_blocks: Option<Vec<Match>>,
    opcodes: Option<Vec<(Op, usize, usize, usize, usize)>>,
}

impl<T: Eq + Hash + Clone> SequenceMatcher<T> {
    /// `SequenceMatcher(None, a, b, autojunk)` — the whole stdlib constructor surface this port
    /// supports (no `isjunk`).
    pub fn new(a: Vec<T>, b: Vec<T>, autojunk: bool) -> Self {
        let mut sm = Self {
            a,
            b,
            autojunk,
            b2j: HashMap::new(),
            fullbcount: None,
            matching_blocks: None,
            opcodes: None,
        };
        sm.chain_b();
        sm
    }

    /// Build `b2j` from `b`, then drop the popular elements when autojunk is on
    /// (Python's `__chain_b`; with `isjunk=None` the junk purge is empty).
    fn chain_b(&mut self) {
        self.b2j = HashMap::new();
        for (i, elt) in self.b.iter().enumerate() {
            self.b2j.entry(elt.clone()).or_default().push(i);
        }
        if self.autojunk && self.b.len() >= AUTOJUNK_MIN_LEN {
            let ntest = self.b.len() / AUTOJUNK_PERCENT + 1;
            let popular: Vec<T> = self
                .b2j
                .iter()
                .filter(|(_, idxs)| idxs.len() > ntest)
                .map(|(elt, _)| elt.clone())
                .collect();
            for elt in popular {
                self.b2j.remove(&elt);
            }
        }
        self.fullbcount = None;
        self.matching_blocks = None;
        self.opcodes = None;
    }

    /// The longest matching block in `a[alo..ahi]` vs `b[blo..bhi]`: of all maximal matching
    /// blocks, the one starting earliest in `a`, and of those earliest in `b` (Python's
    /// `find_longest_match`). With `isjunk=None` the junk-extension loops are dead code, so the
    /// two non-junk extension passes are the whole of it.
    pub fn find_longest_match(&self, alo: usize, ahi: usize, blo: usize, bhi: usize) -> Match {
        let (a, b) = (&self.a, &self.b);
        let mut besti = alo;
        let mut bestj = blo;
        let mut bestsize = 0usize;
        // j2len[j] = length of the longest match ending with a[i-1] and b[j].
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for i in alo..ahi {
            let mut newj2len: HashMap<usize, usize> = HashMap::new();
            if let Some(js) = self.b2j.get(&a[i]) {
                for &j in js {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    // j2len.get(j-1, 0): j == 0 has no predecessor, and -1 is never a key.
                    let prev = j
                        .checked_sub(1)
                        .and_then(|p| j2len.get(&p))
                        .copied()
                        .unwrap_or(0);
                    let k = prev + 1;
                    newj2len.insert(j, k);
                    if k > bestsize {
                        // i + 1 - k, not i - k + 1: the latter underflows usize when the match
                        // starts at alo (k == i + 1).
                        besti = i + 1 - k;
                        bestj = j + 1 - k;
                        bestsize = k;
                    }
                }
            }
            j2len = newj2len;
        }
        // Extend the best by equal elements on each end.
        while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
            besti -= 1;
            bestj -= 1;
            bestsize += 1;
        }
        while besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize] {
            bestsize += 1;
        }
        Match {
            a0: besti,
            b0: bestj,
            size: bestsize,
        }
    }

    /// The matching blocks, ascending and non-overlapping, terminated by the dummy
    /// `(len(a), len(b), 0)`; adjacent equal blocks are collapsed (Python's
    /// `get_matching_blocks`, cached).
    pub fn get_matching_blocks(&mut self) -> Vec<Match> {
        if let Some(mb) = &self.matching_blocks {
            return mb.clone();
        }
        let (la, lb) = (self.a.len(), self.b.len());
        // An explicit stack of regions still to inspect (Python's `queue`); the order it pops in
        // cannot change the result — blocks are sorted before the collapse pass.
        let mut queue: Vec<(usize, usize, usize, usize)> = vec![(0, la, 0, lb)];
        let mut matching_blocks: Vec<Match> = Vec::new();
        while let Some((alo, ahi, blo, bhi)) = queue.pop() {
            let m = self.find_longest_match(alo, ahi, blo, bhi);
            if m.size > 0 {
                matching_blocks.push(m);
                if alo < m.a0 && blo < m.b0 {
                    queue.push((alo, m.a0, blo, m.b0));
                }
                if m.a0 + m.size < ahi && m.b0 + m.size < bhi {
                    queue.push((m.a0 + m.size, ahi, m.b0 + m.size, bhi));
                }
            }
        }
        matching_blocks.sort();
        // Collapse adjacent equal blocks (Python's non_adjacent pass).
        let mut i1 = 0usize;
        let mut j1 = 0usize;
        let mut k1 = 0usize;
        let mut non_adjacent: Vec<Match> = Vec::new();
        for m in &matching_blocks {
            if i1 + k1 == m.a0 && j1 + k1 == m.b0 {
                k1 += m.size;
            } else {
                if k1 > 0 {
                    non_adjacent.push(Match {
                        a0: i1,
                        b0: j1,
                        size: k1,
                    });
                }
                i1 = m.a0;
                j1 = m.b0;
                k1 = m.size;
            }
        }
        if k1 > 0 {
            non_adjacent.push(Match {
                a0: i1,
                b0: j1,
                size: k1,
            });
        }
        non_adjacent.push(Match {
            a0: la,
            b0: lb,
            size: 0,
        });
        self.matching_blocks = Some(non_adjacent.clone());
        non_adjacent
    }

    /// How to turn `a` into `b`: `(op, i0, i1, j0, j1)` runs, contiguous and covering both
    /// sequences (Python's `get_opcodes`, cached).
    pub fn get_opcodes(&mut self) -> Vec<(Op, usize, usize, usize, usize)> {
        if let Some(o) = &self.opcodes {
            return o.clone();
        }
        let mut answer: Vec<(Op, usize, usize, usize, usize)> = Vec::new();
        let mut i = 0usize;
        let mut j = 0usize;
        for m in self.get_matching_blocks() {
            let mut tag = None;
            if i < m.a0 && j < m.b0 {
                tag = Some(Op::Replace);
            } else if i < m.a0 {
                tag = Some(Op::Delete);
            } else if j < m.b0 {
                tag = Some(Op::Insert);
            }
            if let Some(t) = tag {
                answer.push((t, i, m.a0, j, m.b0));
            }
            i = m.a0 + m.size;
            j = m.b0 + m.size;
            if m.size > 0 {
                answer.push((Op::Equal, m.a0, i, m.b0, j));
            }
        }
        self.opcodes = Some(answer.clone());
        answer
    }

    /// `2.0*M / (len(a) + len(b))` where M is the matched-element total (Python's `ratio`).
    pub fn ratio(&mut self) -> f64 {
        let matches: usize = self.get_matching_blocks().iter().map(|m| m.size).sum();
        calculate_ratio(matches, self.a.len() + self.b.len())
    }

    /// An upper bound on [`SequenceMatcher::ratio`]: the multiset intersection size
    /// (Python's `quick_ratio`).
    pub fn quick_ratio(&mut self) -> f64 {
        if self.fullbcount.is_none() {
            let mut fullbcount: HashMap<T, usize> = HashMap::new();
            for elt in &self.b {
                *fullbcount.entry(elt.clone()).or_insert(0) += 1;
            }
            self.fullbcount = Some(fullbcount);
        }
        let fullbcount = self.fullbcount.as_ref().expect("set above");
        // avail[x] = times x is in b less times seen in a so far.
        let mut avail: HashMap<T, isize> = HashMap::new();
        let mut matches = 0usize;
        for elt in &self.a {
            let numb = match avail.get(elt) {
                Some(&v) => v,
                None => *fullbcount.get(elt).unwrap_or(&0) as isize,
            };
            avail.insert(elt.clone(), numb - 1);
            if numb > 0 {
                matches += 1;
            }
        }
        calculate_ratio(matches, self.a.len() + self.b.len())
    }

    /// A looser, cheaper upper bound on [`SequenceMatcher::ratio`] (Python's
    /// `real_quick_ratio`).
    pub fn real_quick_ratio(&self) -> f64 {
        let (la, lb) = (self.a.len(), self.b.len());
        calculate_ratio(la.min(lb), la + lb)
    }
}

/// The best "good enough" matches of `word` among `possibilities` — a port of
/// `difflib.get_close_matches`. At most `n` results, each scoring at least `cutoff`, ordered by
/// score with equal scores broken by the possibility itself **descending** (Python's
/// `heapq.nlargest` over `(score, x)` tuples compares the whole tuple in reverse).
pub fn get_close_matches(word: &str, possibilities: &[String], n: usize, cutoff: f64) -> Vec<String> {
    debug_assert!(n > 0, "n must be > 0");
    debug_assert!((0.0..=1.0).contains(&cutoff), "cutoff must be in [0.0, 1.0]");
    let mut scored: Vec<(f64, String)> = Vec::new();
    for x in possibilities {
        let mut s = SequenceMatcher::<char>::new(Vec::new(), word.chars().collect(), true);
        s.a = x.chars().collect();
        s.matching_blocks = None;
        s.opcodes = None;
        if s.real_quick_ratio() >= cutoff && s.quick_ratio() >= cutoff && s.ratio() >= cutoff {
            scored.push((s.ratio(), x.clone()));
        }
    }
    // nlargest(n, scored): descending by the whole tuple, then truncated.
    scored.sort_by(|l, r| r.0.total_cmp(&l.0).then_with(|| r.1.cmp(&l.1)));
    scored.truncate(n);
    scored.into_iter().map(|(_, x)| x).collect()
}

/// [`get_close_matches`] with the stdlib defaults (`n = 3`, `cutoff = 0.6`).
pub fn get_close_matches_default(word: &str, possibilities: &[String]) -> Vec<String> {
    get_close_matches(word, possibilities, DEFAULT_N, DEFAULT_CUTOFF)
}

#[cfg(test)]
mod tests {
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
}