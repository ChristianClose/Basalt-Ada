#[allow(unused_imports)]
use super::*;

pub(super) const UNINTERNED: u32 = u32::MAX;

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
/// or merge result gets a u32 id and a pair maps `(left_id << 32 | right_id)` to `(rank, merged_id)`,
/// so both scan and heap BPE run on `u32` IDs with zero String allocations in the merge loop.
#[derive(Clone)]
pub struct MergeRanks {
    /// symbol -> interned id.
    pub(super) sym_ids: HashMap<String, u32>,
    /// interned id -> symbol text.
    pub(super) id_syms: Vec<String>,
    /// (left_id << 32 | right_id) -> (rank, merged_id).
    pub(super) pairs: HashMap<u64, (usize, u32)>,
}

impl MergeRanks {
    /// Interns `pairs` — each `(left, right)` — in rank order: a pair's rank is its position in
    /// the iterator. The merge table is read in order and ranked by line, as Python's is.
    pub fn interned(pairs: impl IntoIterator<Item = (String, String)>) -> Self {
        let mut sym_ids: HashMap<String, u32> = HashMap::new();
        let mut id_syms: Vec<String> = Vec::new();
        let mut pair_ranks: HashMap<u64, (usize, u32)> = HashMap::new();
        let mut intern = |sym: String| -> u32 {
            if let Some(&id) = sym_ids.get(&sym) {
                return id;
            }
            let id = id_syms.len() as u32;
            id_syms.push(sym.clone());
            sym_ids.insert(sym, id);
            id
        };
        for (rank, (left, right)) in pairs.into_iter().enumerate() {
            let mut merged = String::with_capacity(left.len() + right.len());
            merged.push_str(&left);
            merged.push_str(&right);
            let left_id = intern(left);
            let right_id = intern(right);
            let merged_id = intern(merged);
            pair_ranks.insert((left_id as u64) << 32 | right_id as u64, (rank, merged_id));
        }
        Self {
            sym_ids,
            id_syms,
            pairs: pair_ranks,
        }
    }

    #[inline]
    pub(super) fn sym_id(&self, s: &str) -> u32 {
        self.sym_ids.get(s).copied().unwrap_or(UNINTERNED)
    }

    #[inline]
    pub(super) fn rank_ids(&self, left_id: u32, right_id: u32) -> Option<(usize, u32)> {
        if left_id == UNINTERNED || right_id == UNINTERNED {
            return None;
        }
        self.pairs
            .get(&((left_id as u64) << 32 | right_id as u64))
            .copied()
    }

    /// The rank of the merge pair `(left, right)`, or `None` — Python's
    /// `self.ranks.get((left, right))`.
    #[inline]
    pub fn rank(&self, left: &str, right: &str) -> Option<usize> {
        let left_id = *self.sym_ids.get(left)?;
        let right_id = *self.sym_ids.get(right)?;
        self.pairs
            .get(&((left_id as u64) << 32 | right_id as u64))
            .map(|&(rank, _)| rank)
    }
}

/// Zero-String heap entry for `bpe_heap_slices`: `(rank, pos)` is a strict total order on active merges.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct HeapItemId {
    pub(super) rank: usize,
    pub(super) pos: usize,
    pub(super) left_id: u32,
    pub(super) right_id: u32,
    pub(super) merged_id: u32,
}

/// Scan BPE over string slices, operating purely on `(sym_id, raw_slice_idx)` pairs.
pub(super) fn bpe_scan_ids<'a>(slices: &[&'a str], ranks: &MergeRanks) -> Vec<(u32, usize)> {
    let mut parts: Vec<(u32, usize)> = slices
        .iter()
        .enumerate()
        .map(|(i, s)| (ranks.sym_id(s), i))
        .collect();
    while parts.len() > 1 {
        let mut best: Option<(usize, u32)> = None;
        let mut best_rank = usize::MAX;
        for i in 0..parts.len() - 1 {
            if let Some((r, merged_id)) = ranks.rank_ids(parts[i].0, parts[i + 1].0) {
                if r < best_rank {
                    best = Some((i, merged_id));
                    best_rank = r;
                }
            }
        }
        match best {
            Some((b, merged_id)) => {
                parts[b].0 = merged_id;
                parts.remove(b + 1);
            }
            None => break,
        }
    }
    parts
}

/// Heap BPE over string slices in O(n log n) with zero String allocations in the merge loop.
pub(super) fn bpe_heap_ids<'a>(slices: &[&'a str], ranks: &MergeRanks) -> Vec<(u32, usize)> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let n = slices.len();
    if n == 0 {
        return Vec::new();
    }
    let mut parts: Vec<(u32, usize)> = slices
        .iter()
        .enumerate()
        .map(|(i, s)| (ranks.sym_id(s), i))
        .collect();
    if n == 1 {
        return parts;
    }
    let mut alive: Vec<bool> = vec![true; n];
    let mut nxt: Vec<i64> = (1..n).map(|i| i as i64).collect();
    nxt.push(-1);
    let mut prv: Vec<i64> = (0..n).map(|i| i as i64 - 1).collect();

    let mut heap: BinaryHeap<Reverse<HeapItemId>> = BinaryHeap::new();
    for i in 0..n - 1 {
        if let Some((rk, merged_id)) = ranks.rank_ids(parts[i].0, parts[i + 1].0) {
            heap.push(Reverse(HeapItemId {
                rank: rk,
                pos: i,
                left_id: parts[i].0,
                right_id: parts[i + 1].0,
                merged_id,
            }));
        }
    }

    while let Some(Reverse(HeapItemId {
        pos: i,
        left_id,
        right_id,
        merged_id,
        ..
    })) = heap.pop()
    {
        let j = nxt[i];
        let stale = !alive[i]
            || parts[i].0 != left_id
            || j < 0
            || !alive[j as usize]
            || parts[j as usize].0 != right_id;
        if stale {
            continue;
        }
        parts[i].0 = merged_id;
        alive[j as usize] = false;
        let k = nxt[j as usize];
        nxt[i] = k;
        if k >= 0 {
            prv[k as usize] = i as i64;
            let rk_id = parts[k as usize].0;
            if let Some((rk, next_merged)) = ranks.rank_ids(merged_id, rk_id) {
                heap.push(Reverse(HeapItemId {
                    rank: rk,
                    pos: i,
                    left_id: merged_id,
                    right_id: rk_id,
                    merged_id: next_merged,
                }));
            }
        }
        let p = prv[i];
        if p >= 0 {
            let pp_id = parts[p as usize].0;
            if let Some((rk, prev_merged)) = ranks.rank_ids(pp_id, merged_id) {
                heap.push(Reverse(HeapItemId {
                    rank: rk,
                    pos: p as usize,
                    left_id: pp_id,
                    right_id: merged_id,
                    merged_id: prev_merged,
                }));
            }
        }
    }
    let mut out = Vec::with_capacity(parts.len());
    let mut cur = 0i64;
    while cur >= 0 {
        let idx = cur as usize;
        if alive[idx] {
            out.push(parts[idx]);
        }
        cur = nxt[idx];
    }
    out
}

#[inline]
pub(super) fn materialize_parts(
    parts: Vec<(u32, usize)>,
    slices: &[&str],
    ranks: &MergeRanks,
) -> Vec<String> {
    parts
        .into_iter()
        .map(|(id, idx)| {
            if id != UNINTERNED {
                ranks.id_syms[id as usize].clone()
            } else {
                slices[idx].to_string()
            }
        })
        .collect()
}

pub(super) fn char_slices(word: &str) -> Vec<&str> {
    let mut slices = Vec::with_capacity(word.len());
    let mut it = word.char_indices().peekable();
    while let Some((start, _)) = it.next() {
        let end = it.peek().map_or(word.len(), |&(next, _)| next);
        slices.push(&word[start..end]);
    }
    slices
}

/// The scan BPE: merge `word` (already byte-mapped to single-symbol characters) by lowest rank first, not
/// left to right; a tie keeps the leftmost pair. Python's `Tokenizer._bpe` (the scan half; the real encoder
/// sends long words to `bpe_heap` via `HEAP_MIN`).
pub fn bpe_scan(word: &str, ranks: &MergeRanks) -> Vec<String> {
    let slices = char_slices(word);
    let parts = bpe_scan_ids(&slices, ranks);
    materialize_parts(parts, &slices, ranks)
}

/// `bpe_scan`'s result in O(n log n): a linked list of symbols (nxt/prv) and a heap of ranked pairs keyed
/// `(rank, position)`; stale pairs (a symbol has merged since) are skipped on pop. Python's
/// `Tokenizer._bpe_heap`.
pub fn bpe_heap(word: &str, ranks: &MergeRanks) -> Vec<String> {
    let slices = char_slices(word);
    let parts = bpe_heap_ids(&slices, ranks);
    materialize_parts(parts, &slices, ranks)
}

/// `_bpe`'s HEAP_MIN dispatch: a word longer than `HEAP_MIN` symbols merges via the heap, a shorter one via
/// the scan. Python's `Tokenizer._bpe` entry point.
pub fn bpe_word(word: &str, ranks: &MergeRanks) -> Vec<String> {
    let slices = char_slices(word);
    let parts = if slices.len() > HEAP_MIN {
        bpe_heap_ids(&slices, ranks)
    } else {
        bpe_scan_ids(&slices, ranks)
    };
    materialize_parts(parts, &slices, ranks)
}

/// BPE over a slice of pre-split symbols — the SentencePiece byte-fallback path, dispatching above `HEAP_MIN`
/// to `bpe_heap_ids` so long Gemma4 / SentencePiece prompts run in O(n log n) instead of O(n^2).
pub fn bpe_symbols(symbols: &[String], ranks: &MergeRanks) -> Vec<String> {
    let slices: Vec<&str> = symbols.iter().map(String::as_str).collect();
    let parts = if slices.len() > HEAP_MIN {
        bpe_heap_ids(&slices, ranks)
    } else {
        bpe_scan_ids(&slices, ranks)
    };
    materialize_parts(parts, &slices, ranks)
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
