#[allow(unused_imports)]
use super::*;

pub(super) const TYPE_CONTROL: u8 = 3;
/// token_type marking a USER_DEFINED token.
pub(super) const TYPE_USER_DEFINED: u8 = 4;
/// token_type marking a SentencePiece byte-fallback token (`<0xNN>`: that byte). Python's `TYPE_BYTE`.
pub(super) const TYPE_BYTE: u8 = 6;

/// Path of the vocabulary section inside the pack.
pub(super) const SECTION_VOCAB: &str = "tokenizer/vocab.json";
/// Path of the token-type section inside the pack.
pub(super) const SECTION_TOKEN_TYPES: &str = "tokenizer/token_type.json";
/// Path of the merge table inside the pack.
pub(super) const SECTION_MERGES: &str = "tokenizer/merges.txt";
/// Path of the tokenizer config (its `pre` name) inside the pack.
pub(super) const SECTION_TOKENIZER_JSON: &str = "tokenizer/tokenizer.json";

/// Words longer than this many symbols merge via the heap, not the scan. Python's `HEAP_MIN`.
pub(super) const HEAP_MIN: usize = 64;
/// The piece-id cache holds at most this many pieces and at most this many characters per piece (at most four
/// byte tokens per character). Python's `PIECE_CACHE_MAX` / `PIECE_CACHE_CHARS`.
pub(super) const PIECE_CACHE_MAX: usize = 200_000;
pub(super) const PIECE_CACHE_CHARS: usize = 128;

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
pub(super) fn token_to_bytes(token: &str, is_special: bool) -> Vec<u8> {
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
    pub(super) bytes: Vec<u8>,
    /// Start offset of each token, one past the end; `starts.len() == vocab_size + 1`.
    pub(super) starts: Vec<u32>,
    /// The encode half (merge table + pre-tokenizer + special-token alternations). `None` for the decode-only
    /// tokenizer `from_vocab` builds; Python's `Tokenizer` carries both halves in one object.
    pub(super) encoder: Option<Encoder>,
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
    pub(super) fn decode_buffers(vocab: &HashMap<String, u32>, token_types: &[u8]) -> (Vec<u8>, Vec<u32>) {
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
