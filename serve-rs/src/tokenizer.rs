//! The byte-level BPE tokenizer's decode side.
//!
//! Mirrors `tools/tokenizer.py`. The vocabulary is stored byte-alphabet style: each token
//! string holds the GPT-2 "byte alphabet" characters (byte 0x20 is `Ġ` U+0120, byte 0x0A is
//! `Ċ` U+010A, and so on), so decoding maps every character back to its byte and UTF-8
//! decodes the concatenation. A multi-byte character can be split across tokens, which is
//! why the whole reply is decoded in one pass (`decode`) or through a tail buffer that
//! holds back an incomplete trailing sequence (`Utf8Tail`, for streaming).
//!
//! Token types (from `tokenizer/token_type.json`): 1 = normal, 3 = CONTROL, 4 =
//! USER_DEFINED, 5 = PAD. Only specials fall back to their literal text when a character is
//! outside the byte alphabet; for this vocabulary every control token is plain ASCII, so
//! they decode through the normal path.

#![allow(dead_code)] // TODO: the encode side (PreTokenizer + Encoder + the special-token alternations) is ported but has no consumer yet — text.py's `control_literals`, the /tokenize + /token-count routes (p2-raw-routes) and Sampling.gprompt (p3) drive it; until then the whole encode path is dead code.

use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use fancy_regex::Regex as FancyRegex;
use regex::Regex;

use crate::model_file::ModelFile;

/// token_type marking a CONTROL token (``, `<|im_start|>`, ...).
const TYPE_CONTROL: u8 = 3;
/// token_type marking a USER_DEFINED token.
const TYPE_USER_DEFINED: u8 = 4;
/// token_type marking a SentencePiece byte-fallback token (`<0xNN>`: that byte). Python's `TYPE_BYTE`.
const TYPE_BYTE: u8 = 6;

/// Path of the vocabulary section inside the pack.
const SECTION_VOCAB: &str = "tokenizer/vocab.json";
/// Path of the token-type section inside the pack.
const SECTION_TOKEN_TYPES: &str = "tokenizer/token_type.json";
/// Path of the merge table inside the pack.
const SECTION_MERGES: &str = "tokenizer/merges.txt";
/// Path of the tokenizer config (its `pre` name) inside the pack.
const SECTION_TOKENIZER_JSON: &str = "tokenizer/tokenizer.json";

/// Words longer than this many symbols merge via the heap, not the scan. Python's `HEAP_MIN`.
const HEAP_MIN: usize = 64;
/// The piece-id cache holds at most this many pieces and at most this many characters per piece (at most four
/// byte tokens per character). Python's `PIECE_CACHE_MAX` / `PIECE_CACHE_CHARS`.
const PIECE_CACHE_MAX: usize = 200_000;
const PIECE_CACHE_CHARS: usize = 128;

/// Maps one byte-alphabet character back to the byte it stands for.
///
/// The byte alphabet keeps bytes 0x21..=0x7E, 0xA1..=0xAC and 0xAE..=0xFF as themselves and
/// re-maps the remaining 68 bytes (0x00..=0x20, 0x7F..=0xA0, 0xAD) onto U+0100..=U+0143 in
/// order, so the inverse is a handful of range checks — no table, no hash.
pub fn unicode_to_byte(ch: u32) -> Option<u8> {
    match ch {
        0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF => Some(ch as u8),
        0x100..=0x120 => Some((ch - 0x100) as u8), // U+0100..U+0120 -> 0x00..0x20
        0x121..=0x142 => Some((ch - 0xA2) as u8),  // U+0121..U+0142 -> 0x7F..0xA0
        0x143 => Some(0xAD),
        _ => None,
    }
}

/// The raw bytes of one token string.
///
/// Every character must be in the byte alphabet; a special whose text carries a character
/// outside it (none in this vocabulary) falls back to its literal UTF-8, matching
/// `Tokenizer.token_bytes`.
fn token_to_bytes(token: &str, is_special: bool) -> Vec<u8> {
    let mut raw = Vec::with_capacity(token.len());
    for ch in token.chars() {
        match unicode_to_byte(ch as u32) {
            Some(b) => raw.push(b),
            None => {
                if is_special {
                    return token.as_bytes().to_vec();
                }
                // Outside the byte alphabet and not special: keep the literal so a stray
                // character degrades to text instead of aborting a whole generation.
                return token.as_bytes().to_vec();
            }
        }
    }
    raw
}

/// A loaded vocabulary: every token's bytes, precomputed and laid out in one contiguous
/// buffer so decoding is a sequence of memcpy plus a single UTF-8 decode.
///
/// `Clone` shares the loaded state (the `Arc`-ed compiled regexes); the `ServiceCore`'s `CoreTokenizer`
/// bound requires it, and a clone is how a model's tokenizer is handed to its service.
#[derive(Clone)]
pub struct Tokenizer {
    /// Concatenated bytes of every token; token `i` is `bytes[starts[i]..starts[i+1]]`.
    bytes: Vec<u8>,
    /// Start offset of each token, one past the end; `starts.len() == vocab_size + 1`.
    starts: Vec<u32>,
    /// The encode half (merge table + pre-tokenizer + special-token alternations). `None` for the decode-only
    /// tokenizer `from_vocab` builds; Python's `Tokenizer` carries both halves in one object.
    encoder: Option<Encoder>,
}

impl Tokenizer {
    /// Loads the tokenizer (decode + encode) from a pack's `tokenizer/` sections.
    pub fn from_pack(mf: &ModelFile) -> Result<Self, String> {
        let vocab_text = mf.read_str(SECTION_VOCAB)?;
        let vocab: HashMap<String, u32> =
            serde_json::from_str(&vocab_text).map_err(|e| format!("{}: {}", SECTION_VOCAB, e))?;
        let types_text = mf.read_str(SECTION_TOKEN_TYPES)?;
        let token_types: Vec<u8> =
            serde_json::from_str(&types_text).map_err(|e| format!("{}: {}", SECTION_TOKEN_TYPES, e))?;
        let merges_text = mf.read_str(SECTION_MERGES)?;
        let merges: Vec<String> = merges_text.lines().map(str::to_string).collect();
        // The `pre` name lives in the tokenizer config; default to qwen35 when absent (Python's `.get(pre, "qwen35")`).
        let pre = if mf.has(SECTION_TOKENIZER_JSON) {
            let cfg_text = mf.read_str(SECTION_TOKENIZER_JSON)?;
            let cfg: serde_json::Value =
                serde_json::from_str(&cfg_text).map_err(|e| format!("{}: {}", SECTION_TOKENIZER_JSON, e))?;
            cfg.get("pre")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("qwen35")
                .to_string()
        } else {
            "qwen35".to_string()
        };
        Self::from_full(vocab, token_types, &merges, &pre)
    }

    /// Builds the decode buffers — every token's bytes, precomputed and laid out in one contiguous buffer —
    /// from an already-parsed vocabulary ({token: id}) and types.
    fn decode_buffers(vocab: &HashMap<String, u32>, token_types: &[u8]) -> (Vec<u8>, Vec<u32>) {
        let vocab_size = vocab.values().copied().max().map_or(0, |m| m as usize + 1);

        // Precompute each token's bytes once, indexed by id.
        let mut per_id: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
        for (token, &id) in vocab {
            let is_special = token_types
                .get(id as usize)
                .map_or(false, |t| *t == TYPE_CONTROL || *t == TYPE_USER_DEFINED);
            per_id[id as usize] = token_to_bytes(token, is_special);
        }

        // Flatten into one buffer with a start-offset index.
        let total: usize = per_id.iter().map(|v| v.len()).sum();
        let mut bytes = Vec::with_capacity(total);
        let mut starts = Vec::with_capacity(vocab_size + 1);
        starts.push(0u32);
        for token in per_id {
            bytes.extend_from_slice(&token);
            starts.push(bytes.len() as u32);
        }
        (bytes, starts)
    }

    /// Builds a DECODE-ONLY tokenizer (no encoder) from an already-parsed vocabulary and types — the convenience
    /// constructor the decode tests use. Python's `Tokenizer` always carries an encoder; pass merges via
    /// `from_full` for one.
    pub fn from_vocab(vocab: HashMap<String, u32>, token_types: Vec<u8>) -> Self {
        let (bytes, starts) = Self::decode_buffers(&vocab, &token_types);
        Tokenizer {
            bytes,
            starts,
            encoder: None,
        }
    }

    /// Builds the FULL tokenizer — decode plus the encoder — from a vocabulary, the merge table, the token types
    /// and the `pre` name. Python's `Tokenizer` constructor carries both halves.
    pub fn from_full(
        vocab: HashMap<String, u32>,
        token_types: Vec<u8>,
        merges: &[String],
        pre: &str,
    ) -> Result<Self, String> {
        let (bytes, starts) = Self::decode_buffers(&vocab, &token_types);
        let encoder = Encoder::new(&vocab, merges, &token_types, pre)?;
        Ok(Tokenizer {
            bytes,
            starts,
            encoder: Some(encoder),
        })
    }

    /// The bytes of one token.
    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let start = self.starts.get(id as usize).copied().unwrap_or(0) as usize;
        let end = self.starts.get(id as usize + 1).copied().unwrap_or(start as u32) as usize;
        &self.bytes[start..end]
    }

    /// Decodes a run of token ids to text, replacing invalid UTF-8 (matching Python's
    /// `errors="replace"`).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            buf.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// The number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.starts.len() - 1
    }

    /// Tokenizes `text` (Python's `Tokenizer.encode`). `parse_special` governs only type-3 CONTROL literals;
    /// type-4 USER_DEFINED ones always match. `plain`: (start, end) CHARACTER spans kept as ordinary text; `cuts`:
    /// CHARACTER offsets where pre-tokenizing starts afresh. Errors when the tokenizer was built without a merge
    /// table (`from_vocab`).
    pub fn encode(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
        cuts: &[usize],
    ) -> Result<Vec<u32>, String> {
        self.encoder
            .as_ref()
            .ok_or("tokenizer has no encoder; build it with from_pack/from_full")?
            .encode(text, parse_special, plain, cuts)
    }
}

impl crate::text::ControlSource for Tokenizer {
    fn control_literals(&self) -> Vec<String> {
        // Python: `[s for s in tok.special_tokens if s and tok.encode(s, parse_special=False) !=
        // tok.encode(s, parse_special=True)]`. `special_tokens` is the type 3+4 map; walk it in id order
        // (Python's dict insertion order is ascending id) and keep the literals whose `parse_special`
        // changes the encoding — the type-3 CONTROL tokens (type-4 USER_DEFINED ones match either way and
        // drop out). A tokenizer built without a merge table has no special tokens to read.
        let mut specials: Vec<(u32, String)> = match &self.encoder {
            Some(e) => e.special_tokens.iter().map(|(t, &i)| (i, t.clone())).collect(),
            None => return Vec::new(),
        };
        specials.sort_by_key(|&(i, _)| i);
        let mut out = Vec::new();
        for (_, token) in specials {
            if token.is_empty() {
                continue; // Python's `if s`
            }
            let plain = self.encode(&token, false, &[], &[]).ok();
            let parsed = self.encode(&token, true, &[], &[]).ok();
            if plain != parsed {
                out.push(token);
            }
        }
        out
    }
}

/// The service's encode view of the real tokenizer: Python's `tok.encode(text, parse_special=...)` with the
/// plain/cuts spans empty (the service prompt carries neither). A tokenizer built without a merge table
/// encodes to nothing rather than raising — the trait's `Vec` return has no error channel (Python raises).
impl crate::service_core::CoreTokenizer for Tokenizer {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], cuts: &[usize]) -> Vec<u32> {
        self.encode(text, parse_special, plain, cuts).unwrap_or_default()
    }
}

/// The raw path's encode view of the real tokenizer: a raw prompt's [`PromptText`]
/// ([`crate::prompt::PromptText`]) holds a boxed [`PromptTokenizer`]
/// ([`crate::prompt::PromptTokenizer`]), and the service builds that `PromptText` from its own
/// tokenizer, so the real tokenizer implements the prompt seam as well. The `plain`/`cuts` character
/// spans are empty for a raw prompt (a raw prompt carries no template segmentation), so the `i64`
/// offsets narrow to the `usize` the service encode takes; a tokenizer built without a merge table
/// encodes to nothing rather than raising, exactly as on the service seam above.
impl crate::prompt::PromptTokenizer for Tokenizer {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(i64, i64)], cuts: &[i64]) -> Vec<u32> {
        use crate::service_core::CoreTokenizer;
        let plain: Vec<(usize, usize)> = plain.iter().map(|&(a, b)| (a as usize, b as usize)).collect();
        let cuts: Vec<usize> = cuts.iter().map(|&c| c as usize).collect();
        CoreTokenizer::encode(self, text, parse_special, &plain, &cuts)
    }
}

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
    sym_ids: HashMap<String, u32>,
    /// (left_id << 32 | right_id) -> rank.
    pairs: HashMap<u64, usize>,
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
struct HeapItem {
    rank: usize,
    pos: usize,
    left: String,
    right: String,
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
fn one_character(spelled: &str) -> bool {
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
fn build_alt(literals: &[String]) -> Result<Option<Regex>, String> {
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

// ------------------------------------------------------------------ the pre-tokenizer

/// The pre-tokenizer pattern sets, transcribed from llama.cpp and the checkpoints' own tokenizer.json and
/// applied exactly as Python's `tools/tokenizer.py` applies them. `QWEN35_PATTERN` (the default for
/// `qwen35`/`qwen4`) keeps `\p{M}` in the letter class and out of the punctuation class — the QWEN3
/// difference; without that a combining mark is swallowed into the next punctuation run. The JOYAI and
/// ERNIE55 regexes apply in turn, each splitting the pieces the previous left, text a regex does not match
/// staying a piece for the next; the ERNIE55/MISTRAL5 digit runs are right-aligned in threes. The
/// alternatives use look-around (`\s+(?!\S)`), which the plain `regex` crate lacks, so these compile with
/// `fancy-regex`. Python's `QWEN35_PATTERN`/`JOYAI_PATTERNS`/`ERNIE55_PATTERNS`/`INKLING2_PATTERNS`/
/// `GLM4_PATTERNS`/`MISTRAL5_PATTERNS`.
pub const QWEN35_PATTERN: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
pub const JOYAI_PATTERNS: [&str; 3] = ["\\p{N}{1,3}", "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+", "[!\\\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"];
pub const ERNIE55_PATTERNS: [&str; 3] = ["\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))", "[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+", "[!\\\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"];
pub const INKLING2_PATTERNS: [&str; 1] = ["[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"];
pub const GLM4_PATTERNS: [&str; 1] = ["(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"];
pub const MISTRAL5_PATTERNS: [&str; 1] = ["[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"];

/// pre names whose checkpoint sets Hugging Face BPE's `ignore_merges`: a piece that is a vocabulary
/// entry is that token (llama.cpp sets ignore_merges for the same pre-types). Python's `IGNORE_MERGES`.
pub const IGNORE_MERGES: [&str; 8] =
    ["inkling2", "gpt-4o", "glm4", "glm5", "qwen4", "mistral5", "tekken", "museglimmer"];

/// pre names the engine runs as SentencePiece-style BPE. Python's `SENTENCEPIECE`.
pub const SENTENCEPIECE_PRE: [&str; 1] = ["gemma4"];

/// gemma4's pattern is added to PRE_PATTERNS after the dict literal. Python's `PRE_PATTERNS["gemma4"]`.
const GEMMA4_PATTERNS: [&str; 1] = ["(?s).+"];
/// The default a `pre` name with no entry falls back to. Python's `PRE_PATTERNS.get(pre, [QWEN35_PATTERN])`.
const QWEN35_DEFAULT: [&str; 1] = [QWEN35_PATTERN];

/// True when `pre` names an ignore_merges pre-tokenizer. Python's `pre in IGNORE_MERGES`.
pub fn ignores_merges(pre: &str) -> bool {
    IGNORE_MERGES.contains(&pre)
}

/// True when `pre` names a SentencePiece-style pre-tokenizer. Python's `pre in SENTENCEPIECE`.
pub fn is_sentencepiece(pre: &str) -> bool {
    SENTENCEPIECE_PRE.contains(&pre)
}

/// The pattern set a `pre` name selects. Python's `PRE_PATTERNS.get(pre, [QWEN35_PATTERN])`, including
/// the `gemma4` entry appended after the dict literal.
pub fn pre_patterns(pre: &str) -> &'static [&'static str] {
    match pre {
        "joyai-llm" | "hy_v4" => &JOYAI_PATTERNS,
        "ernie55" => &ERNIE55_PATTERNS,
        "mistral5" | "tekken" => &MISTRAL5_PATTERNS,
        "inkling2" | "gpt-4o" | "museglimmer" => &INKLING2_PATTERNS,
        "glm4" | "glm5" => &GLM4_PATTERNS,
        "gemma4" => &GEMMA4_PATTERNS,
        _ => &QWEN35_DEFAULT,
    }
}

/// The compiled pre-tokenizer patterns for one `pre` name, or an explicit pattern list as a pack's
/// tokenizer.json ships. `split` is Python's `Tokenizer._split`.
#[derive(Clone)]
pub struct PreTokenizer {
    res: Vec<FancyRegex>,
}

impl PreTokenizer {
    /// Compiles the pattern set a `pre` name selects (Python's `PRE_PATTERNS.get(pre, [QWEN35_PATTERN])`).
    pub fn for_pre(pre: &str) -> Result<Self, String> {
        Self::from_patterns(pre_patterns(pre))
    }

    /// Compiles an explicit pattern list — the `pre_patterns`/`pre_pattern` a pack ships, so a port cannot
    /// lose the `\p{M}` classes by re-deriving them.
    pub fn from_patterns(patterns: &[&str]) -> Result<Self, String> {
        let mut res = Vec::with_capacity(patterns.len());
        for p in patterns {
            res.push(FancyRegex::new(p).map_err(|e| format!("pre-tokenizer pattern {p:?}: {e}"))?);
        }
        Ok(Self { res })
    }

    /// Python's `Tokenizer._split`: the pieces `text` breaks into. One pattern uses findall — none of the
    /// single-pattern sets capture, so every match is the whole piece; several patterns apply in turn, each
    /// splitting the pieces the previous left, with text a regex does not match staying a piece for the next.
    /// A pattern error degrades to leaving the rest of that piece as a gap rather than aborting.
    pub fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        if self.res.len() == 1 {
            return self.res[0]
                .find_iter(text)
                .filter_map(|m| m.ok())
                .map(|m| m.as_str())
                .collect();
        }
        let mut pieces: Vec<&'a str> = vec![text];
        for rx in &self.res {
            let mut nxt: Vec<&'a str> = Vec::new();
            for p in pieces.iter().copied() {
                let mut pos = 0;
                for m in rx.find_iter(p) {
                    let m = match m {
                        Ok(m) => m,
                        Err(_) => break,
                    };
                    if m.start() > pos {
                        nxt.push(&p[pos..m.start()]);
                    }
                    if m.end() > m.start() {
                        nxt.push(m.as_str());
                    }
                    pos = m.end();
                }
                if pos < p.len() {
                    nxt.push(&p[pos..]);
                }
            }
            pieces = nxt;
        }
        pieces
    }
}

// ------------------------------------------------------------------ the encoder

/// The encode half of the tokenizer: the merge table, the special-token alternations and the pre-tokenizer,
/// turning text into token ids. Python's `Tokenizer` encode side (`encode` / `_encode_matching` / `_encode_run` /
/// `_encode_plain` / `_spm_symbols` / `_bpe` / `_alt`); the decode half lives on `Tokenizer`.
///
/// `Clone` (manual, below) shares the compiled state; the two regex alternations are `Arc`-ed because
/// `regex::Regex` is not `Clone`, and the `CoreTokenizer` bound the `ServiceCore`'s tokenizer needs
/// requires `Clone`.
pub struct Encoder {
    /// token -> id.
    ids: HashMap<String, u32>,
    /// merge pair -> rank, interned so the BPE hot path allocates nothing per lookup.
    ranks: MergeRanks,
    /// type 3/4 token -> id.
    special_tokens: HashMap<String, u32>,
    /// The type-4 (USER_DEFINED) alternation — matches with or without parse_special.
    always_re: Option<Arc<Regex>>,
    /// The type 3+4 (CONTROL + USER_DEFINED) alternation — matches only with parse_special.
    special_re: Option<Arc<Regex>>,
    /// Python's `self.ignore_merges` (`pre in IGNORE_MERGES`): a piece that is a whole vocabulary entry is
    /// that token, not BPE-ed.
    ignore_merges: bool,
    /// Python's `self.sentencepiece` (`pre in SENTENCEPIECE`).
    sentencepiece: bool,
    /// SentencePiece byte fallback: byte -> its fallback token.
    byte_tokens: HashMap<u8, String>,
    /// SentencePiece one-character entries (byte-alphabet spellings).
    chars: HashSet<String>,
    pre_tok: PreTokenizer,
    /// piece -> ids, bounded (Python's `_piece_ids`). A `Mutex` (not `RefCell`) because the `Tokenizer` is shared
    /// across threads; it stands in for Python's GIL-guarded dict.
    piece_cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl Clone for Encoder {
    /// Clones the compiled state. The piece cache starts empty: it is a per-encoder memoisation, `Mutex` is
    /// not `Clone`, and a clone need not inherit the original's cached entries.
    fn clone(&self) -> Self {
        Self {
            ids: self.ids.clone(),
            ranks: self.ranks.clone(),
            special_tokens: self.special_tokens.clone(),
            always_re: self.always_re.clone(),
            special_re: self.special_re.clone(),
            ignore_merges: self.ignore_merges,
            sentencepiece: self.sentencepiece,
            byte_tokens: self.byte_tokens.clone(),
            chars: self.chars.clone(),
            pre_tok: self.pre_tok.clone(),
            piece_cache: Mutex::new(HashMap::new()),
        }
    }
}

impl Encoder {
    /// Builds the encoder from a vocabulary ({token: id}), the merge table, the token types and the `pre` name.
    /// Python's `Tokenizer.__init__`. A merge that is not a pair or names a token outside the vocabulary is an
    /// error — it would silently change ids otherwise.
    pub fn new(
        vocab: &HashMap<String, u32>,
        merges: &[String],
        token_types: &[u8],
        pre: &str,
    ) -> Result<Self, String> {
        let ids = vocab.clone();
        // The merge table in rank order (rank = line number), then interned: `MergeRanks` keys
        // pairs by symbol ids so the BPE hot path allocates nothing per lookup.
        let mut merge_pairs: Vec<(String, String)> = Vec::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            let mut parts = m.split(' ');
            let (left, right) = match (parts.next(), parts.next(), parts.next()) {
                (Some(l), Some(r), None) => (l, r),
                _ => return Err(format!("merge {i} is not a pair: {m:?}")),
            };
            if !ids.contains_key(left) || !ids.contains_key(right) {
                return Err(format!("merge {i} names a token outside the vocabulary: {m:?}"));
            }
            merge_pairs.push((left.to_string(), right.to_string()));
        }
        let ranks = MergeRanks::interned(merge_pairs);

        let pre_tok = PreTokenizer::for_pre(pre)?;
        let ignore_merges = ignores_merges(pre);
        let sentencepiece = is_sentencepiece(pre);

        let mut byte_tokens: HashMap<u8, String> = HashMap::new();
        let mut chars: HashSet<String> = HashSet::new();
        if sentencepiece {
            for (token, &id) in vocab {
                if token_types.get(id as usize).copied() == Some(TYPE_BYTE) {
                    let hex = token
                        .get(3..5)
                        .ok_or_else(|| format!("byte-fallback token {token:?} lacks an <0xNN> body"))?;
                    let b = u8::from_str_radix(hex, 16)
                        .map_err(|e| format!("byte-fallback token {token:?}: {e}"))?;
                    byte_tokens.insert(b, token.clone());
                }
            }
            if byte_tokens.len() != 256 {
                return Err(
                    "a SentencePiece vocabulary needs a byte-fallback token for every byte".to_string()
                );
            }
            for (token, &id) in vocab {
                let qualifies = if token_types.is_empty() {
                    true
                } else {
                    let ty = token_types.get(id as usize).copied().unwrap_or(0);
                    ty != TYPE_CONTROL && ty != TYPE_USER_DEFINED && ty != TYPE_BYTE
                };
                if qualifies && one_character(token) {
                    chars.insert(token.clone());
                }
            }
        }

        // Literals matched directly instead of through BPE: type 4 (USER_DEFINED) always matches, type 3
        // (CONTROL) only when parse_special is set. Python's `special_tokens` / `always` / `_always_re` /
        // `_special_re`.
        let mut special_tokens: HashMap<String, u32> = HashMap::new();
        for (token, &id) in vocab {
            let ty = token_types.get(id as usize).copied().unwrap_or(0);
            if ty == TYPE_CONTROL || ty == TYPE_USER_DEFINED {
                special_tokens.insert(token.clone(), id);
            }
        }
        let always: Vec<String> = special_tokens
            .iter()
            .filter(|&(_, &i)| token_types.get(i as usize).copied() == Some(TYPE_USER_DEFINED))
            .map(|(t, _)| t.clone())
            .collect();
        let always_re = build_alt(&always)?.map(Arc::new);
        let special_literals: Vec<String> = special_tokens.keys().cloned().collect();
        let special_re = build_alt(&special_literals)?.map(Arc::new);

        Ok(Self {
            ids,
            ranks,
            special_tokens,
            always_re,
            special_re,
            ignore_merges,
            sentencepiece,
            byte_tokens,
            chars,
            pre_tok,
            piece_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Python's `Tokenizer.encode`: `parse_special` governs only type-3 CONTROL literals; type-4 USER_DEFINED
    /// ones always match. `plain`: (start, end) CHARACTER spans that stay ordinary text even where they spell a
    /// literal. `cuts`: CHARACTER offsets where pre-tokenizing starts afresh, as if the text on each side were
    /// tokenized on its own (an encoder's segments).
    pub fn encode(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
        cuts: &[usize],
    ) -> Result<Vec<u32>, String> {
        let pat = if parse_special {
            self.special_re.as_deref()
        } else {
            self.always_re.as_deref()
        };
        self.encode_matching(text, pat, plain, cuts)
    }

    /// Python's `Tokenizer._encode_matching`: emit literal `pat` matches as single tokens and BPE the rest. The
    /// split is on raw text; matches inside a `plain` span are left to the text around them; the text between two
    /// `cuts` is pre-tokenized on its own. Python's character offsets for `plain`/`cuts` are converted to Rust
    /// byte offsets here so the `text[a..b]` slicing stays exact.
    fn encode_matching(
        &self,
        text: &str,
        pat: Option<&Regex>,
        plain: &[(usize, usize)],
        cuts: &[usize],
    ) -> Result<Vec<u32>, String> {
        // character offset -> byte offset: bounds[k] is the byte offset of character k, bounds[n_chars] is len.
        let bounds: Vec<usize> = text
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(text.len()))
            .collect();
        let n_chars = text.chars().count();
        let char_to_byte = |k: usize| bounds[k.min(n_chars)];

        let mut cuts_b: Vec<usize> = cuts.iter().map(|&k| char_to_byte(k)).collect();
        cuts_b.sort();

        // Merge the plain spans (Python's overlapping-span merge), in byte offsets.
        let mut spans: Vec<(usize, usize)> = Vec::new();
        let mut filtered: Vec<(usize, usize)> =
            plain.iter().filter(|&&(a, b)| a < b).copied().collect();
        filtered.sort();
        for (a, b) in filtered {
            let (a, b) = (char_to_byte(a), char_to_byte(b));
            if let Some(last) = spans.last_mut() {
                if a <= last.1 {
                    if b > last.1 {
                        last.1 = b;
                    }
                    continue;
                }
            }
            spans.push((a, b));
        }

        let pat = match pat {
            Some(p) => p,
            None => return self.encode_run(text, 0, text.len(), &cuts_b),
        };

        let n_spans = spans.len();
        let mut j = 0usize;
        let mut out: Vec<u32> = Vec::new();
        let mut pos = 0usize;
        for m in pat.find_iter(text) {
            let (start, end) = (m.start(), m.end());
            if n_spans > 0 {
                while j < n_spans && spans[j].1 <= start {
                    j += 1;
                }
                if j < n_spans && spans[j].0 <= start {
                    continue;
                }
            }
            if start > pos {
                out.extend(self.encode_run(text, pos, start, &cuts_b)?);
            }
            let id = self
                .special_tokens
                .get(m.as_str())
                .copied()
                .ok_or_else(|| format!("special-token match {:?} is not in the special table", m.as_str()))?;
            out.push(id);
            pos = end;
        }
        if pos < text.len() {
            out.extend(self.encode_run(text, pos, text.len(), &cuts_b)?);
        }
        Ok(out)
    }

    /// Python's `Tokenizer._encode_run`: `text[a:b]` BPE-d, pre-tokenized afresh at each of the sorted `cuts`
    /// (byte offsets) strictly inside it.
    fn encode_run(&self, text: &str, a: usize, b: usize, cuts: &[usize]) -> Result<Vec<u32>, String> {
        let mut out: Vec<u32> = Vec::new();
        let mut a = a;
        for &c in cuts {
            if c <= a {
                continue; // bisect_right(cuts, a)
            }
            if c >= b {
                break; // bisect_left(cuts, b)
            }
            out.extend(self.encode_plain(&text[a..c])?);
            a = c;
        }
        out.extend(self.encode_plain(&text[a..b])?);
        Ok(out)
    }

    /// Python's `Tokenizer._encode_plain`: BPE each pre-tokenized piece, reusing a repeated piece's ids from the
    /// bounded cache instead of merging again (the same ids, since a piece's ids depend on the piece alone).
    fn encode_plain(&self, text: &str) -> Result<Vec<u32>, String> {
        let mut out: Vec<u32> = Vec::new();
        for piece in self.pre_tok.split(text) {
            let cached = self
                .piece_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(piece)
                .cloned();
            let got = match cached {
                Some(g) => g,
                None => {
                    let got = self.piece_ids(piece)?;
                    if piece.chars().count() <= PIECE_CACHE_CHARS {
                        let mut cache = self
                            .piece_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        if cache.len() < PIECE_CACHE_MAX {
                            cache.insert(piece.to_string(), got.clone());
                        }
                    }
                    got
                }
            };
            out.extend(got);
        }
        Ok(out)
    }

    /// The ids for one pre-tokenized piece — the cache-miss half of `encode_plain`.
    fn piece_ids(&self, piece: &str) -> Result<Vec<u32>, String> {
        let mut got: Vec<u32> = Vec::new();
        if self.sentencepiece {
            for tok in bpe_symbols(&self.spm_symbols(piece), &self.ranks) {
                got.push(self.lookup(&tok)?);
            }
            return Ok(got);
        }
        let mapped: String = piece.bytes().map(byte_to_unicode).collect();
        let whole = if self.ignore_merges {
            self.ids.get(&mapped).copied()
        } else {
            None
        };
        if let Some(w) = whole {
            if !self.special_tokens.contains_key(&mapped) {
                got.push(w);
            }
        }
        if got.is_empty() {
            for tok in bpe_word(&mapped, &self.ranks) {
                got.push(self.lookup(&tok)?);
            }
        }
        Ok(got)
    }

    /// Python's `Tokenizer._spm_symbols`: the SentencePiece byte-fallback symbols for one piece — the `▁` (U+2581)
    /// space symbol becomes a space, each character's bytes are spelled in the byte alphabet, and a spelled
    /// character that is a one-character vocabulary entry stands alone while any other byte falls back to its
    /// `<0xNN>` token.
    fn spm_symbols(&self, piece: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for ch in piece.chars() {
            let c = if ch == '\u{2581}' { ' ' } else { ch };
            let mut buf = [0u8; 4];
            let raw = c.encode_utf8(&mut buf).as_bytes();
            let spelled: String = raw.iter().map(|&b| byte_to_unicode(b)).collect();
            if self.chars.contains(&spelled) {
                out.push(spelled);
            } else {
                for &b in raw {
                    // Every byte has a fallback token (the 256-entry check in `new`), so this is total.
                    if let Some(t) = self.byte_tokens.get(&b) {
                        out.push(t.clone());
                    }
                }
            }
        }
        out
    }

    /// The id for one BPE-produced symbol, or the vocabulary-miss error Python's `self.ids[tok]` raises.
    fn lookup(&self, tok: &str) -> Result<u32, String> {
        self.ids
            .get(tok)
            .copied()
            .ok_or_else(|| format!("BPE produced a token outside the vocabulary: {tok:?}"))
    }
}

/// Incremental decoder for streaming: appends token bytes and returns only the text that is
/// now complete, holding back a trailing partial multi-byte sequence until it completes.
pub struct Utf8Tail {
    pending: Vec<u8>,
}

impl Utf8Tail {
    pub fn new() -> Self {
        Utf8Tail { pending: Vec::new() }
    }

    /// Appends a token's bytes and returns the text that just became complete.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        self.drain()
    }

    /// Decodes everything still held back; call once at end of stream.
    pub fn flush(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }

    /// True while an incomplete trailing sequence is held back. Python's truthiness of
    /// `incremental_decoder.getstate()[0]`, which backs `Detokenizer.pending`'s incremental path.
    pub fn held(&self) -> bool {
        !self.pending.is_empty()
    }

    fn drain(&mut self) -> String {
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let text = s.to_string();
                self.pending.clear();
                text
            }
            Err(e) => {
                // `valid_up_to` is where the trailing incomplete sequence begins; keep it.
                let valid = e.valid_up_to();
                let text = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                text
            }
        }
    }
}

/// A `System` allocator wrapper that counts allocations on the current thread while enabled.
/// Test-build only (`#[cfg(test)]`): the release binary keeps `System` untouched. It exists so
/// `rank_lookups_do_not_allocate_strings` can prove the BPE hot path stopped allocating per
/// rank lookup.
#[cfg(test)]
mod counting_alloc {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static ENABLED: Cell<bool> = const { Cell::new(false) };
        static COUNT: Cell<usize> = const { Cell::new(0) };
    }

    pub struct CountingAlloc;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if ENABLED.with(|e| e.get()) {
                COUNT.with(|c| c.set(c.get() + 1));
            }
            System.alloc(layout)
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            System.dealloc(ptr, layout);
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            if ENABLED.with(|e| e.get()) {
                COUNT.with(|c| c.set(c.get() + 1));
            }
            System.realloc(ptr, layout, new_size)
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            if ENABLED.with(|e| e.get()) {
                COUNT.with(|c| c.set(c.get() + 1));
            }
            System.alloc_zeroed(layout)
        }
    }

    /// Starts counting on this thread, resetting the count to zero.
    pub fn enable() {
        ENABLED.with(|e| e.set(true));
        COUNT.with(|c| c.set(0));
    }

    /// Stops counting and returns the allocations made since `enable`.
    pub fn count_and_disable() -> usize {
        ENABLED.with(|e| e.set(false));
        COUNT.with(|c| c.get())
    }
}

#[cfg(test)]
#[global_allocator]
static ALLOC: counting_alloc::CountingAlloc = counting_alloc::CountingAlloc;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_alphabet_inverse_is_exact() {
        // Printable ASCII maps to itself.
        assert_eq!(unicode_to_byte(b'A' as u32), Some(b'A'));
        assert_eq!(unicode_to_byte(b'~' as u32), Some(b'~'));
        // The re-mapped control bytes.
        assert_eq!(unicode_to_byte(0x120), Some(0x20)); // Ġ -> space
        assert_eq!(unicode_to_byte(0x10A), Some(0x0A)); // Ċ -> newline
        assert_eq!(unicode_to_byte(0x100), Some(0x00));
        assert_eq!(unicode_to_byte(0x143), Some(0xAD));
        // Characters outside the byte alphabet.
        assert_eq!(unicode_to_byte(0x144), None);
        assert_eq!(unicode_to_byte(0x20), None); // a literal space is NOT in the alphabet
    }

    #[test]
    fn decodes_a_synthetic_vocabulary() {
        let mut vocab = HashMap::new();
        vocab.insert("hello".to_string(), 0u32);
        vocab.insert("Ġworld".to_string(), 1u32); // Ġ = space
        vocab.insert("<think>".to_string(), 2u32);
        let types = vec![1u8, 1, TYPE_CONTROL];
        let tk = Tokenizer::from_vocab(vocab, types);

        assert_eq!(tk.decode(&[0, 1]), "hello world");
        assert_eq!(tk.decode(&[2]), "<think>");
        assert_eq!(tk.decode(&[0, 1, 2]), "hello world<think>");
        assert_eq!(tk.vocab_size(), 3);
    }

    #[test]
    fn splits_a_multibyte_character_across_tokens() {
        // "中" is U+4E2D = bytes E4 B8 AD; store it as two tokens split mid-character.
        // Build the token strings from explicit code points so the test does not depend on
        // source-file encoding. Bytes 0xE4 and 0xB8 are kept verbatim (U+00E4, U+00B8); byte
        // 0xAD is one of the re-mapped bytes, so it is stored as U+0143.
        let to_token = |bytes: &[u32]| -> String {
            bytes.iter().map(|&c| char::from_u32(c).unwrap()).collect()
        };
        let mut vocab = HashMap::new();
        vocab.insert(to_token(&[0xE4, 0xB8]), 0u32);
        vocab.insert(to_token(&[0x143]), 1u32);
        let tk = Tokenizer::from_vocab(vocab, vec![1, 1]);
        assert_eq!(tk.decode(&[0, 1]), "中");

        // Streaming: the first token leaves an incomplete tail; the second completes it.
        let mut tail = Utf8Tail::new();
        assert_eq!(tail.push(tk.token_bytes(0)), ""); // E4 B8 is incomplete
        assert_eq!(tail.push(tk.token_bytes(1)), "中"); // the third byte completes it
        assert_eq!(tail.flush(), "");
    }

    #[test]
    fn utf8_tail_decodes_complete_text_and_holds_an_incomplete_tail() {
        let mut tail = Utf8Tail::new();
        assert_eq!(tail.push(b"A"), "A");
        assert_eq!(tail.push(&[0xE4, 0xB8]), ""); // first two bytes of 中, held back
        assert_eq!(tail.push(&[0xAD]), "中"); // the third byte completes it
        assert_eq!(tail.flush(), "");
    }

    /// Loads the real pack (path from `BASALT_TEST_PACK`) and decodes its control tokens.
    /// Run with: `BASALT_TEST_PACK=/path/to/pack.basalt cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn decodes_real_pack_control_tokens() {
        let path = std::env::var("BASALT_TEST_PACK").expect("set BASALT_TEST_PACK to a .basalt pack");
        let mf = ModelFile::open(std::path::Path::new(&path)).unwrap();
        let tk = Tokenizer::from_pack(&mf).unwrap();
        assert!(tk.vocab_size() > 200_000, "vocab looks too small: {}", tk.vocab_size());

        // <think> = 248068, </think> = 248069 in the Qwen4 pack.
        assert_eq!(tk.decode(&[248068]), "<think>");
        assert_eq!(tk.decode(&[248069]), "</think>");

        // A space-led word: look the id up in the pack's own vocabulary, then decode it back.
        let vocab: HashMap<String, u32> =
            serde_json::from_str(&mf.read_str("tokenizer/vocab.json").unwrap()).unwrap();
        let the_id = *vocab.get("Ġthe").expect("the pack has no 'Ġthe' token");
        assert_eq!(tk.decode(&[the_id]), " the");
    }

    #[test]
    fn byte_to_unicode_inverts_unicode_to_byte() {
        for b in 0u32..256 {
            let ch = byte_to_unicode(b as u8);
            assert_eq!(unicode_to_byte(ch as u32), Some(b as u8), "byte {b}");
        }
        assert_eq!(byte_to_unicode(0x41), 'A');
        assert_eq!(byte_to_unicode(0x20), '\u{120}'); // space -> Ġ
        assert_eq!(byte_to_unicode(0x0A), '\u{10A}'); // newline -> Ċ
        assert_eq!(byte_to_unicode(0xAD), '\u{143}');
    }

    fn test_ranks() -> MergeRanks {
        MergeRanks::interned([
            ("a".to_string(), "b".to_string()),
            ("ab".to_string(), "c".to_string()),
            ("x".to_string(), "y".to_string()),
        ])
    }

    #[test]
    fn bpe_scan_and_heap_agree() {
        let ranks = test_ranks();
        for word in ["", "a", "abc", "ab", "abcabc", "abxy", "xyz", "abcabcxyz", "aabbcc", "qqq"] {
            assert_eq!(bpe_scan(word, &ranks), bpe_heap(word, &ranks), "word {word:?}");
        }
    }

    #[test]
    fn bpe_merges_the_lowest_rank_first() {
        let ranks = test_ranks();
        // "abc": (a,b) rank 0 merges before (ab,c) rank 1 -> one symbol.
        assert_eq!(bpe_scan("abc", &ranks), vec!["abc".to_string()]);
        // "abx": (a,b) merges; (ab,x) has no rank -> ["ab", "x"].
        assert_eq!(bpe_scan("abx", &ranks), vec!["ab".to_string(), "x".to_string()]);
        // "xy": (x,y) rank 2 -> ["xy"].
        assert_eq!(bpe_scan("xy", &ranks), vec!["xy".to_string()]);
        // No merge applies -> the characters stand.
        assert_eq!(bpe_scan("az", &ranks), vec!["a".to_string(), "z".to_string()]);
    }

    #[test]
    fn bpe_ties_keep_the_leftmost_pair() {
        let ranks = MergeRanks::interned([
            ("a".to_string(), "b".to_string()),
            ("c".to_string(), "d".to_string()),
        ]);
        // "abcd": both (a,b) and (c,d) have rank 0; the leftmost merges first, then (c,d).
        assert_eq!(bpe_scan("abcd", &ranks), vec!["ab".to_string(), "cd".to_string()]);
        assert_eq!(bpe_heap("abcd", &ranks), vec!["ab".to_string(), "cd".to_string()]);
    }

    /// The rank lookups in the BPE hot path must not allocate. The old
    /// `HashMap<(String, String), usize>` table forced two `String`s per lookup, and
    /// `bpe_scan`'s scan makes that O(n^2) per word: a 200-symbol word with no merges
    /// allocated ~599 times (200 symbols + 2 per lookup). The interned rank table looks
    /// pairs up by id, so the only allocations are the n symbol strings themselves.
    #[test]
    fn rank_lookups_do_not_allocate_strings() {
        let ranks = test_ranks();
        let word = "q".repeat(200); // 'q' is in no merge pair, so every lookup misses
        counting_alloc::enable();
        let out = bpe_scan(&word, &ranks);
        let allocs = counting_alloc::count_and_disable();
        assert_eq!(out.len(), 200);
        // 200 symbol strings + the parts Vec and at most a few growth steps.
        assert!(
            allocs <= 208,
            "bpe_scan allocated {allocs} times for a 200-symbol word with no merges; the per-lookup Strings alone used to add 398"
        );
    }

    /// The same guarantee for the heap path, whose setup loop looks up every adjacent pair.
    #[test]
    fn rank_lookups_do_not_allocate_strings_on_the_heap_path() {
        let ranks = test_ranks();
        let word = "q".repeat(200); // above HEAP_MIN, so bpe_word takes the heap path
        counting_alloc::enable();
        let out = bpe_word(&word, &ranks);
        let allocs = counting_alloc::count_and_disable();
        assert_eq!(out.len(), 200);
        // 200 symbol strings + the parts/nxt/prv vectors and their growth.
        assert!(
            allocs <= 216,
            "bpe_heap allocated {allocs} times for a 200-symbol word with no merges; the per-lookup Strings alone used to add 398"
        );
    }

    /// Throughput of the heap BPE over a 200-symbol chain where every intermediate merge is
    /// ranked (199 merge steps collapse it to one symbol). Run:
    /// `cargo test -- --ignored --nocapture bpe_heap_throughput`. Prints ns per merge step
    /// so the interned rank table can be compared against the
    /// `HashMap<(String, String), usize>` table it replaced.
    #[test]
    #[ignore]
    fn bpe_heap_throughput() {
        let alphabet: Vec<char> = (0x100..0x100 + 200).map(|c| char::from_u32(c).unwrap()).collect();
        // rank i merges the i-symbol prefix with the next symbol: the chain collapses to one.
        let mut merge_pairs: Vec<(String, String)> = Vec::new();
        let mut prefix = alphabet[0].to_string();
        for i in 1..alphabet.len() {
            merge_pairs.push((prefix.clone(), alphabet[i].to_string()));
            prefix.push(alphabet[i]);
        }
        let ranks = MergeRanks::interned(merge_pairs);
        let word: String = alphabet.iter().collect();
        let iters = 2_000;
        let start = std::time::Instant::now();
        let mut len = 0;
        for _ in 0..iters {
            len = bpe_heap(&word, &ranks).len();
        }
        let elapsed = start.elapsed();
        assert_eq!(len, 1);
        let per_iter = elapsed.as_nanos() as f64 / iters as f64;
        println!(
            "bpe_heap: {per_iter:.0} ns/word, {:.1} ns per merge step ({iters} iters)",
            per_iter / 199.0
        );
    }
}

#[cfg(test)]
mod pretok_tests {
    use super::*;

    fn corpus() -> Vec<String> {
    vec![
        "".to_string(),
        "Hello, world!".to_string(),
        "  leading and trailing  ".to_string(),
        "a\u{a}\u{a}\u{a}b".to_string(),
        "def f(x):\u{a}\u{9}return x  # comment\u{a}".to_string(),
        "\u{4f60}\u{597d}\u{ff0c}\u{4e16}\u{754c}".to_string(),
        "\u{645}\u{631}\u{62d}\u{628}\u{627}".to_string(),
        "\u{1f600}\u{1f680}\u{1f1fa}\u{1f1f8}".to_string(),
        "e\u{301}\u{301} combining".to_string(),
        "\u{0}\u{1}\u{7f} control".to_string(),
        "1234567890".to_string(),
        "MixedCASE_and-dashes".to_string(),
        "\u{d}\u{a}\u{d}\u{a}".to_string(),
        "it's we're I'll they'd".to_string(),
        "x".repeat(500),
        "<|im_start|>system\u{a}You are an agent.<|im_end|>\u{a}<|im_start|>user\u{a}read a.py<|im_end|>\u{a}".to_string(),
        "<|im_start|>assistant\u{a}<think>\u{a}I should read the file.\u{a}</think>\u{a}<tool_call>\u{a}<function=read>\u{a}<parameter=path>a.py</parameter>\u{a}</function>\u{a}</tool_call><|im_end|>\u{a}".to_string(),
        "<tool_response>\u{a}{\"ok\": true, \"lines\": [1, 2, 3]}\u{a}</tool_response>".to_string(),
        "int main(int argc, char** argv) {\u{a}    for (int i = 0; i < argc; ++i) printf(\"%s\\n\", argv[i]);\u{a}}\u{a}".to_string(),
    ]
}

    fn qwen_texts() -> Vec<String> {
    let mut v: Vec<String> = corpus().into_iter().filter(|t| !t.contains('<') && !t.contains('\0')).collect();
    v.push("The quick brown fox, hello world.".to_string());
    v.push("hello hello  world\u{a}\u{a}Hello".to_string());
    v.push("tokenizer tokenization tokenizers".to_string());
    v.push("x = a + b * 2".to_string());
    v
}

    fn pt(pre: &str) -> PreTokenizer {
        PreTokenizer::for_pre(pre).expect("the pattern set compiles")
    }

    #[test]
    fn glm4_split() {
        let tk = pt("glm4");
        assert!(ignores_merges("glm4"));
        assert_eq!(tk.split("1234567890"), vec!["123", "456", "789", "0"]);
        assert_eq!(tk.split("it's here"), vec!["it", "'s", " here"]);
        assert_eq!(tk.split("  blank  "), vec![" ", " blank", "  "]);
    }

    #[test]
    fn glm5_is_the_same_pre_tokenizer() {
        let (g4, g5) = (pt("glm4"), pt("glm5"));
        assert!(ignores_merges("glm5"));
        for t in corpus() {
            assert_eq!(g4.split(&t), g5.split(&t), "{t:?}");
        }
    }

    #[test]
    fn tekken_matches_mistral5() {
        let (m5, tk) = (pt("mistral5"), pt("tekken"));
        assert!(ignores_merges("tekken"));
        let extra = ["100.86.208.53", "2026-12-19", "1234567890", "it's here", "  blank  "];
        for t in corpus().into_iter().chain(extra.iter().map(|s| s.to_string())) {
            assert_eq!(m5.split(&t), tk.split(&t), "{t:?}");
        }
        assert_eq!(tk.split("100.86.208.53"), vec!["100", ".", "86", ".", "208", ".", "53"]);
        assert_eq!(tk.split("2026-12-19"), vec!["2", "026", "-", "12", "-", "19"]);
    }

    #[test]
    fn gpt4o_matches_inkling2() {
        let (ink, g4o) = (pt("inkling2"), pt("gpt-4o"));
        assert!(ignores_merges("gpt-4o"));
        let extra = ["100.86.208.53", "2026-12-19", "1234567890", "it's here", "  blank  "];
        for t in corpus().into_iter().chain(extra.iter().map(|s| s.to_string())) {
            assert_eq!(ink.split(&t), g4o.split(&t), "{t:?}");
        }
    }

    #[test]
    fn ernie55_split() {
        let tk = pt("ernie55");
        assert!(!ignores_merges("ernie55"));
        let cases: Vec<(&str, Vec<&str>)> = vec![
            ("", vec![]),
            ("7", vec!["7"]),
            ("123", vec!["123"]),
            ("1234", vec!["1", "234"]),
            ("12345", vec!["12", "345"]),
            ("123456", vec!["123", "456"]),
            ("1234567", vec!["1", "234", "567"]),
            ("ERNIE 5.5 has 280000 params", vec!["ERNIE", " ", "5", ".", "5", " has", " ", "280", "000", " params"]),
            ("Hello\u{4e16}\u{754c}12345!", vec!["Hello", "\u{4e16}\u{754c}", "12", "345", "!"]),
            ("foo.bar", vec!["foo", ".bar"]),
            ("\u{30c6}\u{30b9}\u{30c8}12345", vec!["\u{30c6}\u{30b9}\u{30c8}", "12", "345"]),
        ];
        for (text, want) in cases {
            assert_eq!(tk.split(text), want, "{text:?}");
        }
    }

    #[test]
    fn qwen4_split_is_qwen35s() {
        let (q4, q35) = (pt("qwen4"), pt("qwen35"));
        assert!(ignores_merges("qwen4") && !ignores_merges("qwen35"));
        for s in qwen_texts() {
            assert_eq!(q4.split(&s), q35.split(&s), "{s:?}");
        }
    }

    #[test]
    fn every_pre_tokenizer_covers_the_corpus() {
        for pre in ["qwen35", "qwen4", "glm4", "glm5", "mistral5", "tekken", "inkling2", "gpt-4o",
                    "joyai-llm", "hy_v4", "ernie55", "gemma4", "museglimmer", "unknown-pre"] {
            let tk = pt(pre);
            for t in corpus() {
                assert_eq!(tk.split(&t).concat(), t, "{pre}: {t:?}");
            }
        }
    }
}

#[cfg(test)]
mod encode_tests {
    use super::*;

    /// A small coherent tokenizer: the single characters a/b/c/u/< >, the merge `a b` -> `ab`, the whole
    /// entry `abc` (reachable only through ignore_merges, never through a merge), the specials `<u>`
    /// (type 4, USER_DEFINED) and `<c>` (type 3, CONTROL), and `Ã©` (id 10) — the byte-alphabet spelling
    /// of the two-byte character `é`, so a cut can land on a non-ASCII boundary.
    ///
    /// id: 0=a 1=b 2=ab 3=c 4=u 5=< 6=> 7=<u>(t4) 8=<c>(t3) 9=abc 10=Ã© ; merges: ["a b"].
    fn test_tokenizer(pre: &str) -> Tokenizer {
        let tokens = ["a", "b", "ab", "c", "u", "<", ">", "<u>", "<c>", "abc", "\u{c3}\u{a9}"];
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.to_string(), i as u32);
        }
        let merges = vec!["a b".to_string()];
        let token_types = vec![1u8, 1, 1, 1, 1, 1, 1, 4, 3, 1, 1];
        Tokenizer::from_full(vocab, token_types, &merges, pre).expect("the test tokenizer builds")
    }

    #[test]
    fn the_service_view_encodes_and_clones() {
        use crate::service_core::CoreTokenizer;
        let tk = test_tokenizer("qwen35");
        // The service's encode view delegates to the plain encode (empty plain/cuts spans).
        let ids = CoreTokenizer::encode(&tk, "abc", false, &[], &[]);
        assert!(!ids.is_empty());
        assert_eq!(tk.decode(&ids), "abc");
        // The CoreTokenizer bound is Clone + Send + Sync: a clone shares the compiled state and encodes alike.
        let clone = tk.clone();
        assert_eq!(CoreTokenizer::encode(&clone, "abc", false, &[], &[]), ids);
        fn assert_service_tokenizer<T: Clone + Send + Sync>() {}
        assert_service_tokenizer::<Tokenizer>();
    }

    #[test]
    fn the_service_view_of_a_decode_only_tokenizer_encodes_to_nothing() {
        use crate::service_core::CoreTokenizer;
        let mut vocab = HashMap::new();
        vocab.insert("hello".to_string(), 0u32);
        let tk = Tokenizer::from_vocab(vocab, vec![1u8]);
        // No encoder: the service view defaults to an empty encoding rather than raising.
        assert!(CoreTokenizer::encode(&tk, "hello", false, &[], &[]).is_empty());
    }

    #[test]
    fn round_trip() {
        for pre in ["qwen35", "qwen4"] {
            let tk = test_tokenizer(pre);
            for s in ["a", "b", "ab", "c", "abc", "cab", "bac", "abcabc", "aabb", "abcabcabc"] {
                let ids = tk.encode(s, false, &[], &[]).expect("encodes");
                assert_eq!(tk.decode(&ids), s, "{pre}: {s:?}");
            }
        }
    }

    #[test]
    fn merge_produces_the_merged_token() {
        // "ab" merges a+b through the rank; the id is the merged token, on both the BPE and ignore_merges paths.
        assert_eq!(test_tokenizer("qwen35").encode("ab", false, &[], &[]).unwrap(), vec![2u32]);
        assert_eq!(test_tokenizer("qwen4").encode("ab", false, &[], &[]).unwrap(), vec![2u32]);
    }

    #[test]
    fn ignore_merges_uses_a_whole_entry() {
        // "abc" is a whole vocabulary entry that no merge produces: qwen4 (ignore_merges) takes it directly...
        let q4 = test_tokenizer("qwen4");
        assert_eq!(q4.encode("abc", false, &[], &[]).unwrap(), vec![9u32]);
        // ...while qwen35 BPE-merges it to ab+c. Both round-trip.
        let q35 = test_tokenizer("qwen35");
        assert_eq!(q35.encode("abc", false, &[], &[]).unwrap(), vec![2u32, 3u32]);
        assert_eq!(q4.decode(&q4.encode("abc", false, &[], &[]).unwrap()), "abc");
        assert_eq!(q35.decode(&q35.encode("abc", false, &[], &[]).unwrap()), "abc");
    }

    #[test]
    fn specials_are_single_ids() {
        let tk = test_tokenizer("qwen35");
        // type 4 (<u>) always matches; type 3 (<c>) matches only with parse_special.
        assert_eq!(tk.encode("a<u>", false, &[], &[]).unwrap(), vec![0u32, 7u32]);
        assert_eq!(tk.encode("a<u>", true, &[], &[]).unwrap(), vec![0u32, 7u32]);
        assert_eq!(tk.encode("a<c>", true, &[], &[]).unwrap(), vec![0u32, 8u32]);
        // without parse_special, <c> is ordinary text (BPE-ed to < c >), and still round-trips.
        assert_eq!(tk.encode("a<c>", false, &[], &[]).unwrap(), vec![0u32, 5u32, 3u32, 6u32]);
        let ids = tk.encode("a<c><u>b", true, &[], &[]).unwrap();
        assert_eq!(tk.decode(&ids), "a<c><u>b");
    }

    #[test]
    fn cuts_pre_tokenize_each_side() {
        let tk = test_tokenizer("qwen35");
        // A cut between the a and b stops the merge: each side encodes on its own.
        assert_eq!(tk.encode("ab", false, &[], &[1]).unwrap(), vec![0u32, 1u32]);
        // With no cut the pair merges.
        assert_eq!(tk.encode("ab", false, &[], &[]).unwrap(), vec![2u32]);
        // A cut still round-trips a longer text.
        let ids = tk.encode("abcabc", false, &[], &[3]).unwrap();
        assert_eq!(tk.decode(&ids), "abcabc");
    }

    #[test]
    fn plain_span_keeps_a_literal_as_text() {
        let tk = test_tokenizer("qwen35");
        let no_plain = tk.encode("a<u>", true, &[], &[]).unwrap();
        let with_plain = tk.encode("a<u>", true, &[(1, 3)], &[]).unwrap();
        assert_eq!(no_plain, vec![0u32, 7u32]);
        // The plain span covers <u>, so it BPE-ed as text (< u >) instead of the special.
        assert_eq!(with_plain, vec![0u32, 5u32, 4u32, 6u32]);
        assert_eq!(tk.decode(&with_plain), "a<u>");
    }

    #[test]
    fn repeated_encoding_is_stable() {
        // The piece cache must not change the ids: the same text encodes the same way twice.
        let tk = test_tokenizer("qwen35");
        let first = tk.encode("abcabcabc", false, &[], &[]).unwrap();
        let second = tk.encode("abcabcabc", false, &[], &[]).unwrap();
        assert_eq!(first, second);
        assert_eq!(tk.decode(&first), "abcabcabc");
    }

    #[test]
    fn encode_without_an_encoder_errors() {
        let mut vocab: HashMap<String, u32> = HashMap::new();
        vocab.insert("a".to_string(), 0);
        let tk = Tokenizer::from_vocab(vocab, vec![1u8]);
        assert!(tk.encode("a", false, &[], &[]).is_err());
    }

    #[test]
    fn multibyte_cut_offsets_are_byte_exact() {
        // "é" is two UTF-8 bytes; a cut at CHARACTER offset 1 must land on BYTE offset 2, splitting "é" from "a".
        let tk = test_tokenizer("qwen4");
        let ids = tk.encode("\u{e9}a", false, &[], &[1]).unwrap();
        assert_eq!(ids, vec![10u32, 0u32]);
        assert_eq!(tk.decode(&ids), "\u{e9}a");
    }

    #[test]
    fn control_literals_are_the_type3_tokens() {
        // Mirrors test_server.py::test_the_real_tokenizer_names_its_control_tokens: a vocabulary of the 256
        // byte tokens plus <think>/</think> (type 4) and <|im_end|> (type 3). Only the type-3 literal is a
        // control token — the type-4 ones encode identically with or without parse_special, so they drop out.
        let mut tokens: Vec<String> = (0u32..256).map(|b| byte_to_unicode(b as u8).to_string()).collect();
        tokens.push("<think>".to_string());
        tokens.push("</think>".to_string());
        tokens.push("<|im_end|>".to_string());
        let mut types = vec![1u8; 256];
        types.extend([TYPE_USER_DEFINED, TYPE_USER_DEFINED, TYPE_CONTROL]);
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, t) in tokens.iter().enumerate() {
            vocab.insert(t.clone(), i as u32);
        }
        let tk = Tokenizer::from_full(vocab, types, &[], "qwen35").expect("builds");
        assert_eq!(crate::text::control_literals(&tk), vec!["<|im_end|>".to_string()]);
    }
}
