#[allow(unused_imports)]
use super::*;

/// The token suffix the Hugging Face release's template names.
pub const OFFICIAL_SUFFIX: &str = ":opensource";

/// The marks of the dialect's own tokens while a message is rendered (`literal_tags`).
pub(super) const MARK0: u32 = 0xF2100;

/// Python's `SUFFIX`: the template's HYTK variable assignment, capturing the suffix in group 2. The closing quote
/// must match the opening one (the `\1` backreference `fancy-regex` carries and the `regex` crate does not).
pub(super) static SUFFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"\{%-?\s*set\s+HYTK\s*=\s*(['"])(.*?)\1"#).expect("the HYTK suffix pattern compiles")
});

/// Python's `suffix_of`: the token suffix a template names (its HYTK variable). A template without one is not a
/// Hy4-flash template.
pub fn suffix_of(source: &str) -> Result<String, String> {
    let captures = SUFFIX
        .captures(source)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "this chat template has no HYTK token suffix: not a Hy4-flash template".to_string())?;
    Ok(captures
        .get(2)
        .map(|m| m.as_str().to_string())
        .unwrap_or_default())
}

/// Python's `_encode_str(s)[1:-1]`: the JSON-escaped content of `s` (non-ASCII kept as-is, control characters as
/// `\uXXXX`, quotes and backslashes escaped) without the surrounding quotes. `py_json_dump` is
/// `json.dumps(s, ensure_ascii=False)`, i.e. `encode_basestring(s)`, so stripping its quotes is exact.
pub(super) fn encode_str_inner(text: &str) -> String {
    let encoded = py_json_dump(&Value::String(text.to_string()));
    encoded[1..encoded.len() - 1].to_string()
}

// ---------------------------------------------------------------- the token set

/// Python's `Tags`: the template's special tokens for one suffix. The `｜` is U+FF5C and the `▁` is U+2581.
#[derive(Debug, Clone)]
pub struct Tags {
    pub suffix: String,
    pub start: String,
    pub middle: String,
    pub end: String,
    pub image_start: String,
    pub image_pad: String,
    pub image_end: String,
    pub video_start: String,
    pub video_pad: String,
    pub video_end: String,
    pub reasoning_mode: String,
    pub think: String,
    pub think_end: String,
    pub calls: String,
    pub calls_end: String,
    pub call: String,
    pub call_end: String,
    pub key: String,
    pub key_end: String,
    pub value: String,
    pub value_end: String,
    pub response: String,
    pub response_end: String,
}

impl Tags {
    /// Python's `Tags.__init__`: every token is the template's notation for `suffix`.
    pub fn new(suffix: &str) -> Self {
        Self {
            suffix: suffix.to_string(),
            start: format!("<｜hy_start{suffix}｜>"),
            middle: format!("<｜hy_middle{suffix}｜>"),
            end: format!("<｜hy_end{suffix}｜>"),
            image_start: format!("<｜hy_image▁start{suffix}｜>"),
            image_pad: format!("<｜hy_image▁pad{suffix}｜>"),
            image_end: format!("<｜hy_image▁end{suffix}｜>"),
            video_start: format!("<｜hy_video▁start{suffix}｜>"),
            video_pad: format!("<｜hy_video▁pad{suffix}｜>"),
            video_end: format!("<｜hy_video▁end{suffix}｜>"),
            reasoning_mode: format!("<｜reasoning_mode{suffix}｜>"),
            think: format!("<think{suffix}>"),
            think_end: format!("</think{suffix}>"),
            calls: format!("<tool_calls{suffix}>"),
            calls_end: format!("</tool_calls{suffix}>"),
            call: format!("<tool_call{suffix}>"),
            call_end: format!("</tool_call{suffix}>"),
            key: format!("<arg_key{suffix}>"),
            key_end: format!("</arg_key{suffix}>"),
            value: format!("<arg_value{suffix}>"),
            value_end: format!("</arg_value{suffix}>"),
            response: format!("<tool_response{suffix}>"),
            response_end: format!("</tool_response{suffix}>"),
        }
    }

    /// Python's `Tags.all()`: every token notation (the suffix itself is not a token), in the order the attributes
    /// are set — the order `literal_tags` spends control marks in.
    pub fn all(&self) -> Vec<&str> {
        vec![
            &self.start,
            &self.middle,
            &self.end,
            &self.image_start,
            &self.image_pad,
            &self.image_end,
            &self.video_start,
            &self.video_pad,
            &self.video_end,
            &self.reasoning_mode,
            &self.think,
            &self.think_end,
            &self.calls,
            &self.calls_end,
            &self.call,
            &self.call_end,
            &self.key,
            &self.key_end,
            &self.value,
            &self.value_end,
            &self.response,
            &self.response_end,
        ]
    }
}
