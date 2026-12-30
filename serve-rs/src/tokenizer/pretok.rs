#[allow(unused_imports)]
use super::*;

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
pub(super) const GEMMA4_PATTERNS: [&str; 1] = ["(?s).+"];
/// The default a `pre` name with no entry falls back to. Python's `PRE_PATTERNS.get(pre, [QWEN35_PATTERN])`.
pub(super) const QWEN35_DEFAULT: [&str; 1] = [QWEN35_PATTERN];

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
    pub(super) res: Vec<FancyRegex>,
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
