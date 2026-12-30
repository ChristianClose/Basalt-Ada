#[allow(unused_imports)]
use super::*;

/// The GPT-2 byte encoder's forward map: the byte-alphabet character for one byte. The inverse of
/// `unicode_to_byte`. Bytes 0x21..=0x7E, 0xA1..=0xAC and 0xAE..=0xFF map to themselves; the other 68
/// (0x00..=0x20, 0x7F..=0xA0, 0xAD) map onto U+0100..=U+0143 in order. Python's `bytes_to_unicode`.
pub fn byte_to_unicode(b: u8) -> char {
    match b {
        0x00..=0x20 => char::from_u32(b as u32 + 0x100).unwrap(),
        0x7F..=0xA0 => char::from_u32(b as u32 + 0xA2).unwrap(),
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => char::from_u32(b as u32).unwrap(),
        0xAD => '\u{143}',
    }
}

/// The merge-rank table the BPE functions look pairs up in — Python's `self.ranks`, a
/// `{(left, right): rank}` dict. Interned: every symbol that occurs as a merge-pair component
/// gets a u32 id and a pair is keyed by the two ids packed into a u64, so a lookup is two hash
/// reads and zero allocations. The `HashMap<(String, String), usize>` form this replaced
/// allocated two Strings per lookup, which `bpe_scan`'s O(n^2) scan turned into ~2n^2 per word.
///
/// Interning only the pair components is sufficient: a merge names both of its symbols, so a
/// pair whose symbol never occurs in the table cannot be a merge either, and a failed lookup is
/// exactly Python's `dict.get` miss.
#[derive(Clone)]
pub struct MergeRanks {
    /// symbol -> interned id.
    pub(super) sym_ids: HashMap<String, u32>,
    /// (left_id << 32 | right_id) -> rank.
    pub(super) pairs: HashMap<u64, usize>,
}

impl MergeRanks {
    /// Interns `pairs` — each `(left, right)` — in rank order: a pair's rank is its position in
    /// the iterator. The merge table is read in order and ranked by line, as Python's is.
    pub fn interned(pairs: impl IntoIterator<Item = (String, String)>) -> Self {
        let mut sym_ids: HashMap<String, u32> = HashMap::new();
        let mut pair_ranks: HashMap<u64, usize> = HashMap::new();
        let mut next_id: u32 = 0;
        for (rank, (left, right)) in pairs.into_iter().enumerate() {
            let left_id = *sym_ids.entry(left).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            let right_id = *sym_ids.entry(right).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            pair_ranks.insert((left_id as u64) << 32 | right_id as u64, rank);
        }
        Self {
            sym_ids,
            pairs: pair_ranks,
        }
    }

    /// The rank of the merge pair `(left, right)`, or `None` — Python's
    /// `self.ranks.get((left, right))`.
    #[inline]
    pub fn rank(&self, left: &str, right: &str) -> Option<usize> {
        let left_id = *self.sym_ids.get(left)?;
        let right_id = *self.sym_ids.get(right)?;
        self.pairs
            .get(&((left_id as u64) << 32 | right_id as u64))
            .copied()
    }
}

/// A heap entry for `bpe_heap`: a candidate merge keyed (rank, position, left, right), ordered so the
/// lowest rank (then position, then the strings) pops first — Python's `heapq` tuple order.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct HeapItem {
    pub(super) rank: usize,
    pub(super) pos: usize,
    pub(super) left: String,
    pub(super) right: String,
}

/// The scan BPE: merge `word` (already byte-mapped to single-symbol characters) by lowest rank first, not
/// left to right; a tie keeps the leftmost pair. Python's `Tokenizer._bpe` (the scan half; the real encoder
/// sends long words to `bpe_heap` via `HEAP_MIN`).
pub fn bpe_scan(word: &str, ranks: &MergeRanks) -> Vec<String> {
    let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
    while parts.len() > 1 {
        let mut best: Option<usize> = None;
        let mut best_rank = usize::MAX;
        for i in 0..parts.len() - 1 {
            if let Some(r) = ranks.rank(&parts[i], &parts[i + 1]) {
                if r < best_rank {
                    best = Some(i);
                    best_rank = r;
                }
            }
        }
        match best {
            Some(b) => {
                let merged = format!("{}{}", parts[b], parts[b + 1]);
                parts.splice(b..b + 2, [merged]);
            }
            None => break,
        }
    }
    parts
}

/// `bpe_scan`'s result in O(n log n): a linked list of symbols (nxt/prv) and a heap of ranked pairs keyed
/// (rank, position); stale pairs (a symbol has merged since) are skipped on pop. Python's
/// `Tokenizer._bpe_heap`.
pub fn bpe_heap(word: &str, ranks: &MergeRanks) -> Vec<String> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let chars: Vec<String> = word.chars().map(|c| c.to_string()).collect();
    let n = chars.len();
    if n <= 1 {
        return chars;
    }
    let mut parts: Vec<Option<String>> = chars.into_iter().map(Some).collect();
    let mut nxt: Vec<i64> = (1..n).map(|i| i as i64).collect();
    nxt.push(-1);
    let mut prv: Vec<i64> = (0..n).map(|i| i as i64 - 1).collect();

    let mut heap: BinaryHeap<Reverse<HeapItem>> = BinaryHeap::new();
    for i in 0..n - 1 {
        if let (Some(l), Some(r)) = (parts[i].as_deref(), parts[i + 1].as_deref()) {
            if let Some(rk) = ranks.rank(l, r) {
                heap.push(Reverse(HeapItem {
                    rank: rk,
                    pos: i,
                    left: l.to_string(),
                    right: r.to_string(),
                }));
            }
        }
    }

    while let Some(Reverse(HeapItem { pos: i, left, right, .. })) = heap.pop() {
        let j = nxt[i];
        let stale = parts[i].as_deref() != Some(left.as_str())
            || j < 0
            || parts[j as usize].as_deref() != Some(right.as_str());
        if stale {
            continue;
        }
        let merged = format!("{}{}", left, right);
        parts[i] = Some(merged.clone());
        parts[j as usize] = None;
        let k = nxt[j as usize];
        nxt[i] = k;
        if k >= 0 {
            prv[k as usize] = i as i64;
            if let Some(pk) = parts[k as usize].as_deref() {
                if let Some(rk) = ranks.rank(&merged, pk) {
                    heap.push(Reverse(HeapItem {
                        rank: rk,
                        pos: i,
                        left: merged.clone(),
                        right: pk.to_string(),
                    }));
                }
            }
        }
        let p = prv[i];
        if p >= 0 {
            if let Some(pp) = parts[p as usize].as_deref() {
                if let Some(rk) = ranks.rank(pp, &merged) {
                    heap.push(Reverse(HeapItem {
                        rank: rk,
                        pos: p as usize,
                        left: pp.to_string(),
                        right: merged.clone(),
                    }));
                }
            }
        }
    }
    parts.into_iter().flatten().collect()
}

/// `_bpe`'s HEAP_MIN dispatch: a word longer than `HEAP_MIN` symbols merges via the heap, a shorter one via
/// the scan. Python's `Tokenizer._bpe` entry point.
pub fn bpe_word(word: &str, ranks: &MergeRanks) -> Vec<String> {
    if word.chars().count() > HEAP_MIN {
        bpe_heap(word, ranks)
    } else {
        bpe_scan(word, ranks)
    }
}

/// The scan BPE over a slice of pre-split symbols — the SentencePiece byte-fallback path, where the symbols are
/// byte-fallback tokens rather than single byte-alphabet characters. Scan-only: Python dispatches above
/// `HEAP_MIN` to the heap, but the two produce the same symbols (`bpe_scan_and_heap_agree`), so this differs
/// only in speed for very long pieces.
pub fn bpe_symbols(symbols: &[String], ranks: &MergeRanks) -> Vec<String> {
    let mut parts: Vec<String> = symbols.to_vec();
    while parts.len() > 1 {
        let mut best: Option<usize> = None;
        let mut best_rank = usize::MAX;
        for i in 0..parts.len() - 1 {
            if let Some(r) = ranks.rank(&parts[i], &parts[i + 1]) {
                if r < best_rank {
                    best = Some(i);
                    best_rank = r;
                }
            }
        }
        match best {
            Some(b) => {
                let merged = format!("{}{}", parts[b], parts[b + 1]);
                parts.splice(b..b + 2, [merged]);
            }
            None => break,
        }
    }
    parts
}

/// A byte-alphabet-spelled token that is one whole UTF-8 character. Python's `_one_character`; a token whose
/// bytes are not valid UTF-8 is not a one-character entry (Python's `except UnicodeDecodeError: return False`).
pub(super) fn one_character(spelled: &str) -> bool {
    if spelled.is_empty() {
        return false;
    }
    let mut raw = Vec::with_capacity(spelled.len());
    for ch in spelled.chars() {
        match unicode_to_byte(ch as u32) {
            Some(b) => raw.push(b),
            None => return false,
        }
    }
    std::str::from_utf8(&raw)
        .map(|s| s.chars().count() == 1)
        .unwrap_or(false)
}

/// Python's `Tokenizer._alt`: escape each literal, sort longest-first (so a longer literal cannot be shadowed
/// by a shorter prefix — the regex engine is leftmost-first, like Python's) and join with `|`. Ties sort
/// lexicographically for a deterministic alternation; two distinct literals of equal length can never both
/// match at one position, so the tie order cannot change a result. `None` for an empty list.
pub(super) fn build_alt(literals: &[String]) -> Result<Option<Regex>, String> {
    if literals.is_empty() {
        return Ok(None);
    }
    let mut sorted: Vec<&String> = literals.iter().collect();
    sorted.sort_by(|a, b| {
        b.chars()
            .count()
            .cmp(&a.chars().count())
            .then_with(|| a.cmp(b))
    });
    let parts: Vec<String> = sorted.iter().map(|s| regex::escape(s)).collect();
    Regex::new(&parts.join("|")).map(Some).map_err(|e| format!("special-token alternation: {e}"))
}
