#[allow(unused_imports)]
use super::*;

/// The dots that stand for a secret's value (`config_text.DOTS`): eight bullets, saying nothing.
pub const DOTS: &str = "••••••••";

pub(super) type HmacSha256 = Hmac<Sha256>;

/// The per-process salt the dots are keyed with (`config_text.SALT = os.urandom(16)`).
pub(super) static SALT: OnceLock<[u8; 16]> = OnceLock::new();

pub(super) fn salt() -> &'static [u8; 16] {
    SALT.get_or_init(|| {
        let mut bytes = [0u8; 16];
        getrandom::getrandom(&mut bytes).expect("random bytes for the config-text salt");
        bytes
    })
}

/// `_dots` in `serve/config_text.py`: the dots that stand for a value — always the same ones for a
/// value, which say nothing about it. `DOTS` plus the first six hex digits of an HMAC-SHA256.
pub(super) fn dots(value: &str) -> String {
    let mut mac = <HmacSha256 as Mac>::new_from_slice(salt()).expect("HMAC takes a key of any size");
    mac.update(value.as_bytes());
    let digest = mac.finalize().into_bytes();
    let hex: String = digest.iter().copied().take(3).map(|byte| format!("{byte:02x}")).collect();
    format!("{DOTS}{hex}")
}

/// `_hides` in `serve/config_text.py`: whether a key may hold a secret. The Python is
/// `secret_name(key) and config_name(key) not in ENGINE_FLAGS`; `secret_name` already exempts the
/// engine's flags, so the second clause is redundant and this is exactly `secret_name`.
pub(super) fn hides(key: &str) -> bool {
    secret_name(key)
}

/// A key and its value — a string, a list or a bare word (`config_text.PAIR`). Group 1 is the
/// `"key": ` prefix, group 2 the key's inner text, group 3 the value.
pub(super) static PAIR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"("((?:[^"\\\n]|\\.)*)"\s*:\s*)("(?:[^"\\\n]|\\.)+"|\[[^\]]*\]|[^\s,"\[\]{}/]+)"#).unwrap()
});

/// `hide` in `serve/config_text.py`: `text` with its secret values as dots, and the values as
/// written. A value under another key stays as the dots (a check refuses them there).
pub fn hide(text: &str) -> (String, Vec<String>) {
    let mut values: Vec<String> = Vec::new();
    let mut out = String::with_capacity(text.len());
    let mut copied = 0usize;
    for caps in PAIR.captures_iter(text) {
        let whole = caps.get(0).expect("a PAIR match has a whole match");
        let prefix = caps.get(1).map_or("", |m| m.as_str());
        let key = caps.get(2).map_or("", |m| m.as_str());
        let value = caps.get(3).map_or("", |m| m.as_str());
        out.push_str(&text[copied..whole.start()]);
        if hides(key) {
            values.push(value.to_string());
            out.push_str(&format!("{prefix}\"{}\"", dots(value)));
        } else {
            out.push_str(whole.as_str());
        }
        copied = whole.end();
    }
    out.push_str(&text[copied..]);
    (out, values)
}

/// `unhide` in `serve/config_text.py`: `text` with the values of `values` in place of their dots.
/// Only under a key that hides its value — anywhere else the dots stay, and a check refuses them,
/// or a move to another key would show the value.
pub fn unhide(text: &str, values: &[String]) -> String {
    let mut of: HashMap<String, String> = HashMap::with_capacity(values.len());
    for value in values {
        of.insert(format!("\"{}\"", dots(value)), value.clone());
    }
    let mut out = String::with_capacity(text.len());
    let mut copied = 0usize;
    for caps in PAIR.captures_iter(text) {
        let whole = caps.get(0).expect("a PAIR match has a whole match");
        let prefix = caps.get(1).map_or("", |m| m.as_str());
        let key = caps.get(2).map_or("", |m| m.as_str());
        let value = caps.get(3).map_or("", |m| m.as_str());
        out.push_str(&text[copied..whole.start()]);
        match of.get(value) {
            Some(original) if hides(key) => {
                out.push_str(prefix);
                out.push_str(original);
            }
            _ => out.push_str(whole.as_str()),
        }
        copied = whole.end();
    }
    out.push_str(&text[copied..]);
    out
}

/// `bare` in `serve/config_text.py`: `text` without its comments, and without the lines that held
/// nothing else.
pub fn bare(text: &str) -> String {
    let stripped = crate::config_json::without_comments(text);
    text.split('\n')
        .zip(stripped.split('\n'))
        .filter(|(a, b)| !b.trim().is_empty() || a.trim().is_empty())
        .map(|(_a, b)| b.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The tokens `commas` looks at: a quoted string, one structural punctuation, or a bare word.
pub(super) static COMMA_TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#""(?:[^"\\\n]|\\.)*"|[{}\[\]:,]|[^\s"{}\[\]:,]+"#).unwrap()
});

/// A token after which no comma belongs: an opener, a colon, or a comma already there.
pub(super) fn is_left_separator(token: &str) -> bool {
    matches!(token, "{" | "[" | ":" | ",")
}

/// A token before which no comma belongs: a closer, a colon, or a comma already there.
pub(super) fn is_right_separator(token: &str) -> bool {
    matches!(token, "}" | "]" | ":" | ",")
}

/// `commas` in `serve/config_text.py`: `text` with a comma between two members of a block and none
/// after the last — lines of two versions beside each other bring one too many or too few.
pub fn commas(text: &str) -> String {
    let stripped = crate::config_json::without_comments(text);
    // (character offset of the match's start, of its end, the token) of the previous match.
    let mut before: Option<(usize, usize, String)> = None;
    let mut fixes: Vec<(usize, usize, &'static str)> = Vec::new();
    for m in COMMA_TOKEN.find_iter(&stripped) {
        let token = m.as_str().to_string();
        let start = stripped[..m.start()].chars().count();
        let end = stripped[..m.end()].chars().count();
        if let Some((b_start, b_end, before_token)) = &before {
            if before_token == "," && (token == "}" || token == "]") {
                // A comma right before a closer is one too many: drop it.
                fixes.push((*b_start, *b_end, ""));
            } else if !is_left_separator(before_token) && !is_right_separator(&token) {
                // Two members beside each other with no comma between: put one.
                fixes.push((*b_end, *b_end, ","));
            }
        }
        before = Some((start, end, token));
    }
    let mut chars: Vec<char> = text.chars().collect();
    for (start, stop, replacement) in fixes.into_iter().rev() {
        chars.splice(start..stop, replacement.chars());
    }
    chars.into_iter().collect()
}

/// `_reads` in `serve/config_text.py`: whether `text` is a JSON object (comments aside).
pub fn reads(text: &str) -> bool {
    let stripped = crate::config_json::without_comments(text);
    matches!(serde_json::from_str::<Value>(&stripped), Ok(Value::Object(_)))
}

