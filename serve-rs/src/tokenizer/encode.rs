#[allow(unused_imports)]
use super::*;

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
    pub(super) ids: HashMap<String, u32>,
    /// merge pair -> rank, interned so the BPE hot path allocates nothing per lookup.
    pub(super) ranks: MergeRanks,
    /// type 3/4 token -> id.
    pub(super) special_tokens: HashMap<String, u32>,
    /// The type-4 (USER_DEFINED) alternation — matches with or without parse_special.
    pub(super) always_re: Option<Arc<Regex>>,
    /// The type 3+4 (CONTROL + USER_DEFINED) alternation — matches only with parse_special.
    pub(super) special_re: Option<Arc<Regex>>,
    /// Python's `self.ignore_merges` (`pre in IGNORE_MERGES`): a piece that is a whole vocabulary entry is
    /// that token, not BPE-ed.
    pub(super) ignore_merges: bool,
    /// Python's `self.sentencepiece` (`pre in SENTENCEPIECE`).
    pub(super) sentencepiece: bool,
    /// SentencePiece byte fallback: byte -> its fallback token.
    pub(super) byte_tokens: HashMap<u8, String>,
    /// SentencePiece one-character entries (byte-alphabet spellings).
    pub(super) chars: HashSet<String>,
    pub(super) pre_tok: PreTokenizer,
    /// piece -> ids, bounded (Python's `_piece_ids`). A `Mutex` (not `RefCell`) because the `Tokenizer` is shared
    /// across threads; it stands in for Python's GIL-guarded dict.
    pub(super) piece_cache: Mutex<HashMap<String, Vec<u32>>>,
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
    pub(super) fn encode_matching(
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
    pub(super) fn encode_run(&self, text: &str, a: usize, b: usize, cuts: &[usize]) -> Result<Vec<u32>, String> {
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
    pub(super) fn encode_plain(&self, text: &str) -> Result<Vec<u32>, String> {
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
    pub(super) fn piece_ids(&self, piece: &str) -> Result<Vec<u32>, String> {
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
    pub(super) fn spm_symbols(&self, piece: &str) -> Vec<String> {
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
    pub(super) fn lookup(&self, tok: &str) -> Result<u32, String> {
        self.ids
            .get(tok)
            .copied()
            .ok_or_else(|| format!("BPE produced a token outside the vocabulary: {tok:?}"))
    }
}

/// Incremental decoder for streaming: appends token bytes and returns only the text that is
/// now complete, holding back a trailing partial multi-byte sequence until it completes.
pub struct Utf8Tail {
    pub(super) pending: Vec<u8>,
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

    pub(super) fn drain(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        // SAFETY: `from_utf8` guarantees `self.pending[..valid]` is valid UTF-8.
                        out.push_str(unsafe { std::str::from_utf8_unchecked(&self.pending[..valid]) });
                    }
                    match e.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid + bad_len);
                        }
                        None => {
                            // `valid_up_to` is where the trailing incomplete sequence begins; keep it.
                            self.pending.drain(..valid);
                            break;
                        }
                    }
                }
            }
        }
        out
    }
}
